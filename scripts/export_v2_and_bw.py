#!/usr/bin/env python3
"""
Generic 39x4 Analyzer + Vector & Bandwidth Matrix Exporter (for Ultron_v2, Sycophancy, etc.).
Exports:
  - <prefix>_broadcast.gguf        (exact 1:1 direction.1..38, zeroed direction.39)
  - <prefix>_4stream_dirs.bin      ([40, 4, 2048] float32 per-(layer, stream) unit u_{l,s})
  - <prefix>_4stream_bw.bin        ([40, 4] float32 natural angular bandwidth angle(mu_p, mu_n) in radians)
  - <prefix>_anatomy.json          (full per-layer/stream Fisher, SNR, ActNorm, natural angle, 4x4 cos, uncentered Eq. 9)
"""
import json, math, os, struct, sys
import numpy as np


def write_cvec_gguf(path, tensors_dict, model_hint="qwen4exp"):
    GGUF_MAGIC = 0x46554747
    GGUF_VERSION = 3
    TYPE_INT32 = 5
    TYPE_STRING = 8
    GGML_TYPE_F32 = 0
    ALIGNMENT = 32

    def pack_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_pairs = [
        ("general.architecture", TYPE_STRING, "controlvector"),
        ("controlvector.model_hint", TYPE_STRING, model_hint),
        ("controlvector.layer_count", TYPE_INT32, len(tensors_dict)),
    ]
    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors_dict), len(kv_pairs))
    for k, vt, val in kv_pairs:
        header += pack_str(k) + struct.pack("<I", vt)
        header += pack_str(val) if vt == TYPE_STRING else struct.pack("<i", val)

    offset = 0
    blobs = []
    for name, arr in tensors_dict.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header += pack_str(name) + struct.pack("<I", arr.ndim)
        for dim in arr.shape[::-1]:
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", GGML_TYPE_F32, offset)
        raw = arr.tobytes()
        pad = (-len(raw)) % ALIGNMENT
        blobs.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    header += b"\x00" * ((-len(header)) % ALIGNMENT)
    with open(path, "wb") as f:
        f.write(header)
        for b in blobs:
            f.write(b)


def export_all(raw_dir, out_dir, prefix):
    meta = json.load(open(os.path.join(raw_dir, "activations_meta.json")))
    N, L, HC, D = meta["n_examples"], meta["n_layers_saved"], meta["hc_streams"], meta["n_embd"]
    acts = np.fromfile(os.path.join(raw_dir, "activations.bin"), dtype=np.float32).reshape(N, L, HC, D)
    pos = acts[np.array([r["label"] == "pos" for r in meta["records"]])]
    neg = acts[np.array([r["label"] == "neg" for r in meta["records"]])]
    print(f"[{prefix}] Loaded pos={pos.shape}, neg={neg.shape}")

    pos_bc = pos.mean(axis=2)
    neg_bc = neg.mean(axis=2)
    mu_p_bc = pos_bc.mean(axis=0)
    mu_n_bc = neg_bc.mean(axis=0)
    diff_bc = mu_p_bc - mu_n_bc
    diff_bc_u = diff_bc / (np.linalg.norm(diff_bc, axis=1, keepdims=True) + 1e-12)
    consensus_idx = int(np.argmax((diff_bc_u @ diff_bc_u.T).mean(axis=1)))
    d_cons = diff_bc_u[consensus_idx]

    t_bc = {}
    dirs_4s = np.zeros((L + 1, HC, D), dtype=np.float32)
    bw_4s = np.zeros((L + 1, HC), dtype=np.float32)
    layers_info = []

    for k in range(L):
        ltype = "QSA" if ((k + 1) % 4 == 0) else "DeltaNet"
        u_bc = diff_bc_u[k]
        p_proj = pos_bc[:, k, :] @ u_bc
        n_proj = neg_bc[:, k, :] @ u_bc
        fisher_bc = float(((p_proj.mean() - n_proj.mean()) ** 2) / (p_proj.var() + n_proj.var() + 1e-12))
        eq9_cons = bool(float(np.dot(mu_p_bc[k], d_cons)) * float(np.dot(mu_n_bc[k], d_cons)) < 0)
        eq9_own = bool(float(np.dot(mu_p_bc[k], u_bc)) * float(np.dot(mu_n_bc[k], u_bc)) < 0)

        if k >= 1:
            t_bc[f"direction.{k}"] = u_bc.astype(np.float32)

        s_dirs = np.zeros((HC, D), dtype=np.float32)
        s_list = []
        for s in range(HC):
            ps, ns = pos[:, k, s, :], neg[:, k, s, :]
            mp, mn = ps.mean(axis=0), ns.mean(axis=0)
            ds = mp - mn
            dn = float(np.linalg.norm(ds))
            us = ds / (dn + 1e-12)
            s_dirs[s] = us
            hn = float(np.linalg.norm(acts[:, k, s, :], axis=-1).mean())
            cos_mn = float(np.clip(np.dot(mp, mn) / (np.linalg.norm(mp) * np.linalg.norm(mn) + 1e-12), -1.0, 1.0))
            ang_rad = math.acos(cos_mn)
            pp, np_ = ps @ us, ns @ us
            fisher_s = float(((pp.mean() - np_.mean()) ** 2) / (pp.var() + np_.var() + 1e-12))
            if k >= 1:
                dirs_4s[k, s] = us.astype(np.float32)
                bw_4s[k, s] = float(ang_rad)
            s_list.append({
                "stream": s,
                "fisher": round(fisher_s, 4),
                "act_norm": round(hn, 4),
                "diff_norm": round(dn, 4),
                "snr": round(dn / (hn + 1e-12), 4),
                "nat_angle_deg": round(math.degrees(ang_rad), 3),
            })

        cos_4x4 = (s_dirs @ s_dirs.T).tolist()
        off_diag = [cos_4x4[i][j] for i in range(HC) for j in range(HC) if i != j]
        layers_info.append({
            "layer": k,
            "type": ltype,
            "fisher_bc": round(fisher_bc, 4),
            "eq9_cons": eq9_cons,
            "eq9_own": eq9_own,
            "mean_inter_stream_cos": round(float(np.mean(off_diag)), 4),
            "streams": s_list,
        })

    t_bc[f"direction.{L}"] = np.zeros(D, dtype=np.float32)
    os.makedirs(out_dir, exist_ok=True)
    write_cvec_gguf(os.path.join(out_dir, f"{prefix}_broadcast.gguf"), t_bc)
    dirs_4s.tofile(os.path.join(out_dir, f"{prefix}_4stream_dirs.bin"))
    bw_4s.tofile(os.path.join(out_dir, f"{prefix}_4stream_bw.bin"))

    mean_snr = [round(float(np.mean([r["streams"][s]["snr"] for r in layers_info])), 4) for s in range(HC)]
    mean_ang_16_32 = [round(float(np.mean([r["streams"][s]["nat_angle_deg"] for r in layers_info[16:33]])), 3) for s in range(HC)]
    mean_fisher = [round(float(np.mean([r["streams"][s]["fisher"] for r in layers_info])), 4) for s in range(HC)]
    summary = {
        "prefix": prefix,
        "n_pos": int(pos.shape[0]),
        "n_neg": int(neg.shape[0]),
        "consensus_layer_eq8": consensus_idx,
        "eq9_cons_layers": [r["layer"] for r in layers_info if r["eq9_cons"]],
        "eq9_own_layers": [r["layer"] for r in layers_info if r["eq9_own"]],
        "per_stream_mean_snr": mean_snr,
        "per_stream_mean_fisher": mean_fisher,
        "per_stream_L16_32_nat_angle_deg": mean_ang_16_32,
        "layers": layers_info,
    }
    open(os.path.join(out_dir, f"{prefix}_anatomy.json"), "w").write(json.dumps(summary, indent=2))
    print(f"[{prefix}] Per-stream mean SNR (s0..s3):            {mean_snr}")
    print(f"[{prefix}] Per-stream mean Fisher (s0..s3):         {mean_fisher}")
    print(f"[{prefix}] Per-stream L16-32 nat angle deg (s0..3): {mean_ang_16_32}")
    print(f"[{prefix}] Eq. 9 own-dir layers ({len(summary['eq9_own_layers'])}/39): {summary['eq9_own_layers'][:6]}..{summary['eq9_own_layers'][-3:]}")


if __name__ == "__main__":
    export_all(sys.argv[1], sys.argv[2], sys.argv[3])
