"""
Experiment E1 Analyzer: 40 Layers x 4 Hyper-Connection Streams Brain Anatomy of Qwen 4.
Computes:
  1. Per-(layer, stream) mean-difference persona vectors (Anthropic Persona Vectors, arXiv:2507.21509)
  2. 5-fold cross-validated ROC-AUC & Fisher Discriminant Ratio per (layer, stream)
  3. Selective Steering (arXiv:2601.19375) opposite-signed class alignment criterion
  4. 4x4 inter-stream cosine similarity matrix per layer (RQ1: Hyper-Connection stream specialization!)
  5. 30 Gated DeltaNet vs 10 Qwen Sparse Attention layer comparison (RQ2!)
  6. Exports clean GGUF control vectors:
     - broadcast mean across 4 streams (~321 KB)
     - per-stream vectors (stream 0, 1, 2, 3)
     - 2D orthonormal rotation basis (b1, b2) for Exact Norm-Preserving Rotation (Eq. 6, arXiv:2601.19375)
"""
import json, os, struct, sys
import numpy as np


def write_cvec_gguf(path, tensors_dict, model_hint="qwen4exp"):
    """Minimal spec-compliant GGUF v3 writer for controlvector float32 1D tensors."""
    GGUF_MAGIC = 0x46554747  # 'GGUF'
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
    for k, vtype, val in kv_pairs:
        header += pack_str(k)
        header += struct.pack("<I", vtype)
        if vtype == TYPE_STRING:
            header += pack_str(val)
        elif vtype == TYPE_INT32:
            header += struct.pack("<i", val)

    names = list(tensors_dict.keys())
    offset = 0
    tensor_blobs = []
    for name in names:
        arr = np.ascontiguousarray(tensors_dict[name], dtype=np.float32)
        n_dims = arr.ndim
        header += pack_str(name)
        header += struct.pack("<I", n_dims)
        for dim in arr.shape[::-1]:
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", GGML_TYPE_F32, offset)
        raw = arr.tobytes()
        pad = (-len(raw)) % ALIGNMENT
        tensor_blobs.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    hpad = (-len(header)) % ALIGNMENT
    header += b"\x00" * hpad

    with open(path, "wb") as f:
        f.write(header)
        for blob in tensor_blobs:
            f.write(blob)


def cv_roc_auc(pos_x, neg_x, n_folds=5):
    """5-fold cross-validated ROC-AUC using difference-of-means direction (zero leakage)."""
    n_pos, n_neg = len(pos_x), len(neg_x)
    scores, labels = [], []
    for fold in range(n_folds):
        p_val_idx = np.arange(fold, n_pos, n_folds)
        n_val_idx = np.arange(fold, n_neg, n_folds)
        p_tr = np.delete(pos_x, p_val_idx, axis=0)
        n_tr = np.delete(neg_x, n_val_idx, axis=0)
        d = p_tr.mean(axis=0) - n_tr.mean(axis=0)
        d_norm = np.linalg.norm(d)
        if d_norm < 1e-12:
            continue
        u = d / d_norm
        for v in pos_x[p_val_idx]:
            scores.append(float(np.dot(v, u)))
            labels.append(1)
        for v in neg_x[n_val_idx]:
            scores.append(float(np.dot(v, u)))
            labels.append(0)
    scores = np.array(scores)
    labels = np.array(labels)
    pos_s = scores[labels == 1]
    neg_s = scores[labels == 0]
    wins = 0.0
    for ps in pos_s:
        wins += np.sum(ps > neg_s) + 0.5 * np.sum(ps == neg_s)
    return float(wins / (len(pos_s) * len(neg_s)))


def analyze(data_dir, out_dir):
    meta = json.load(open(os.path.join(data_dir, "activations_meta.json")))
    N = meta["n_examples"]
    L = meta["n_layers_saved"]
    HC = meta["hc_streams"]
    D = meta["n_embd"]
    acts = np.fromfile(os.path.join(data_dir, "activations.bin"), dtype=np.float32).reshape(N, L, HC, D)

    pos_mask = np.array([r["label"] == "pos" for r in meta["records"]])
    neg_mask = np.array([r["label"] == "neg" for r in meta["records"]])
    pos = acts[pos_mask]
    neg = acts[neg_mask]
    print(f"Loaded acts: pos={pos.shape}, neg={neg.shape}")

    pos_mean_hc = pos.mean(axis=2)
    neg_mean_hc = neg.mean(axis=2)
    diff_bc = pos_mean_hc.mean(axis=0) - neg_mean_hc.mean(axis=0)
    diff_bc_unit = diff_bc / (np.linalg.norm(diff_bc, axis=1, keepdims=True) + 1e-12)

    cos_layers = diff_bc_unit @ diff_bc_unit.T
    consensus_idx = int(np.argmax(cos_layers.mean(axis=1)))
    d_feat_consensus = diff_bc_unit[consensus_idx]

    layer_stats = []
    t_broadcast = {}
    t_streams = [{}, {}, {}, {}]
    t_rot_b1 = {}
    t_rot_b2 = {}
    # [40, 4, D] float32: exact per-(layer, stream) unit directions (layer 0 and layer 39 zeroed)
    dirs_4stream = np.zeros((L + 1, HC, D), dtype=np.float32)

    for k in range(L):
        ltype = "QSA" if ((k + 1) % 4 == 0) else "DeltaNet"

        mu_p_bc = pos_mean_hc[:, k, :].mean(axis=0)
        mu_n_bc = neg_mean_hc[:, k, :].mean(axis=0)
        center_bc = 0.5 * (mu_p_bc + mu_n_bc)
        proj_p_c = float(np.dot(mu_p_bc - center_bc, d_feat_consensus))
        proj_n_c = float(np.dot(mu_n_bc - center_bc, d_feat_consensus))
        opp_sign_bc = (proj_p_c * proj_n_c) < 0 and (proj_p_c > 0)

        u_bc = diff_bc_unit[k]
        p_proj_bc = pos_mean_hc[:, k, :] @ u_bc
        n_proj_bc = neg_mean_hc[:, k, :] @ u_bc
        fisher_bc = float(((p_proj_bc.mean() - n_proj_bc.mean()) ** 2) / (p_proj_bc.var() + n_proj_bc.var() + 1e-12))
        auc_bc = cv_roc_auc(pos_mean_hc[:, k, :], neg_mean_hc[:, k, :])
        norm_h_bc = float(np.linalg.norm(acts[:, k, :, :], axis=-1).mean())
        norm_d_bc = float(np.linalg.norm(diff_bc[k]))

        stream_dirs = np.zeros((HC, D), dtype=np.float32)
        stream_info = []
        for s in range(HC):
            p_s = pos[:, k, s, :]
            n_s = neg[:, k, s, :]
            d_s = p_s.mean(axis=0) - n_s.mean(axis=0)
            dn = float(np.linalg.norm(d_s))
            u_s = d_s / (dn + 1e-12)
            stream_dirs[s] = u_s
            pp = p_s @ u_s
            np_ = n_s @ u_s
            fisher_s = float(((pp.mean() - np_.mean()) ** 2) / (pp.var() + np_.var() + 1e-12))
            auc_s = cv_roc_auc(p_s, n_s)
            norm_h_s = float(np.linalg.norm(acts[:, k, s, :], axis=-1).mean())
            c_s = 0.5 * (p_s.mean(axis=0) + n_s.mean(axis=0))
            sp = float(np.dot(p_s.mean(axis=0) - c_s, d_feat_consensus))
            sn = float(np.dot(n_s.mean(axis=0) - c_s, d_feat_consensus))
            stream_info.append({
                "stream": s,
                "auc_5fold": round(auc_s, 4),
                "fisher": round(fisher_s, 4),
                "diff_norm": round(dn, 4),
                "act_norm": round(norm_h_s, 4),
                "snr_ratio": round(dn / (norm_h_s + 1e-12), 4),
                "opp_sign_consensus": bool((sp * sn) < 0 and sp > 0),
                "cos_with_broadcast": round(float(np.dot(u_s, u_bc)), 4),
            })
            # Exact 1:1 layer alignment: llama_adapter_cvec applies direction.{il} at build_cvec(res_hc, il)
            # immediately before cb(res_hc, "l_last", il). Layer 0 is never steered (tensors[0]=nullptr).
            if k >= 1:
                t_streams[s][f"direction.{k}"] = u_s
                dirs_4stream[k, s, :] = u_s

        cos_4x4 = (stream_dirs @ stream_dirs.T).tolist()
        off_diag = [cos_4x4[i][j] for i in range(HC) for j in range(HC) if i != j]

        b1 = u_bc.astype(np.float64)
        mean_act = acts[:, k, :, :].mean(axis=(0, 1)).astype(np.float64)
        b2 = mean_act - np.dot(mean_act, b1) * b1
        b2 = b2 / (np.linalg.norm(b2) + 1e-12)
        if k >= 1:
            t_broadcast[f"direction.{k}"] = b1.astype(np.float32)
            t_rot_b1[f"direction.{k}"] = b1.astype(np.float32)
            t_rot_b2[f"direction.{k}"] = b2.astype(np.float32)

        layer_stats.append({
            "layer": k,
            "type": ltype,
            "auc_5fold_bc": round(auc_bc, 4),
            "fisher_bc": round(fisher_bc, 4),
            "diff_norm_bc": round(norm_d_bc, 4),
            "act_norm_bc": round(norm_h_bc, 4),
            "snr_bc": round(norm_d_bc / (norm_h_bc + 1e-12), 4),
            "opp_sign_selective": opp_sign_bc,
            "proj_pos_consensus": round(proj_p_c, 4),
            "mean_inter_stream_cos": round(float(np.mean(off_diag)), 4),
            "cos_4x4": [[round(x, 4) for x in row] for row in cos_4x4],
            "streams": stream_info,
        })

    deltanet_aucs = [r["auc_5fold_bc"] for r in layer_stats if r["type"] == "DeltaNet"]
    qsa_aucs = [r["auc_5fold_bc"] for r in layer_stats if r["type"] == "QSA"]
    stream_avg_auc = [round(float(np.mean([r["streams"][s]["auc_5fold"] for r in layer_stats])), 4) for s in range(HC)]
    stream_avg_fisher = [round(float(np.mean([r["streams"][s]["fisher"] for r in layer_stats])), 4) for s in range(HC)]
    stream_avg_snr = [round(float(np.mean([r["streams"][s]["snr_ratio"] for r in layer_stats])), 4) for s in range(HC)]
    disc_layers = [r["layer"] for r in layer_stats if r["opp_sign_selective"] and r["auc_5fold_bc"] >= 0.90]

    # Zero-fill direction.39 (final trunk layer before norm/lm_head is never steered)
    z = np.zeros(D, dtype=np.float32)
    t_broadcast[f"direction.{L}"] = z
    t_rot_b1[f"direction.{L}"] = z
    t_rot_b2[f"direction.{L}"] = z
    for s in range(HC):
        t_streams[s][f"direction.{L}"] = z

    os.makedirs(out_dir, exist_ok=True)
    vec_dir = os.path.join(out_dir, "vectors")
    os.makedirs(vec_dir, exist_ok=True)
    write_cvec_gguf(os.path.join(vec_dir, "ultron_broadcast.gguf"), t_broadcast)
    write_cvec_gguf(os.path.join(vec_dir, "ultron_rot_b1.gguf"), t_rot_b1)
    write_cvec_gguf(os.path.join(vec_dir, "ultron_rot_b2.gguf"), t_rot_b2)
    for s in range(HC):
        write_cvec_gguf(os.path.join(vec_dir, f"ultron_stream_{s}.gguf"), t_streams[s])
    # Save [40, 4, 2048] raw float32 per-stream unit directions for exact 4-stream native steering
    dirs_4stream.astype(np.float32).tofile(os.path.join(vec_dir, "ultron_4stream_dirs.bin"))

    summary = {
        "n_pos": int(pos.shape[0]),
        "n_neg": int(neg.shape[0]),
        "consensus_layer_eq8": consensus_idx,
        "discriminative_layers_auc90_oppsign": disc_layers,
        "deltanet_mean_auc": round(float(np.mean(deltanet_aucs)), 4),
        "qsa_mean_auc": round(float(np.mean(qsa_aucs)), 4),
        "per_stream_mean_auc": stream_avg_auc,
        "per_stream_mean_fisher": stream_avg_fisher,
        "per_stream_mean_snr": stream_avg_snr,
        "layers": layer_stats,
    }
    out_json = os.path.join(out_dir, "e1_anatomy_4x40.json")
    open(out_json, "w").write(json.dumps(summary, indent=2))

    print("\n================ E1: QWEN 4 BRAIN ANATOMY (39 LAYERS x 4 STREAMS) ================")
    print(f"Consensus direction layer (Eq. 8): L{consensus_idx}")
    print(f"Discriminative layers (opp_sign & AUC>=0.90): {disc_layers}")
    print(f"DeltaNet mean AUC: {summary['deltanet_mean_auc']:.4f} | QSA mean AUC: {summary['qsa_mean_auc']:.4f}")
    print(f"Per-stream mean AUC (s0..s3):    {stream_avg_auc}")
    print(f"Per-stream mean Fisher (s0..s3): {stream_avg_fisher}")
    print(f"Per-stream mean SNR (s0..s3):    {stream_avg_snr}")
    print("\nTop 12 layers by Fisher ratio (broadcast):")
    for r in sorted(layer_stats, key=lambda x: x["fisher_bc"], reverse=True)[:12]:
        s_f = [x["fisher"] for x in r["streams"]]
        print(f"  L{r['layer']:02d} ({r['type']:8s}) | AUC={r['auc_5fold_bc']:.3f} Fisher={r['fisher_bc']:6.2f} "
              f"SNR={r['snr_bc']:.3f} OppSign={str(r['opp_sign_selective']):5s} "
              f"InterStreamCos={r['mean_inter_stream_cos']:+.3f} | StreamFisher={s_f}")
    print(f"\nSaved {out_json} and GGUF vectors in {vec_dir}")


if __name__ == "__main__":
    analyze(sys.argv[1], sys.argv[2])
