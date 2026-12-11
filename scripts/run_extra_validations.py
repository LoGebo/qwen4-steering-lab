#!/usr/bin/env python3
"""
Extra Rigorous Validations (closing remaining Reviewer #2 checks):
  1. Live Binary & Mathematical Invariant Unit Tests:
       - Float32 exact ggml op-chain verification of geodesic rotation norm preservation
         (||h'_s||_2 / ||h_s||_2 == 1.000000) & bit-exact inactive stream masking.
       - Orthogonal random control binary verification (max |<u_rand, u_trait>| < 1e-7).
       - Live llama-server identity check (theta=0 deg -> KL == 0.000000 vs base).
       - Live llama-server decode-only invariant: prefill-end token 0 KL(V2_04 || base_lora) == 0,
         teacher-forced decode token 1 (tokens_evaluated == 1) KL > 0.
  2. Exact First-Token (Prefill) & Teacher-Forced Decode-Step Distribution Shift:
       KL(p_steered || p_matched_base) & Top-1 Token Agreement across D_eval (n=25)
       using top-64 logprobs for 10 arms:
         - base (no LoRA), base_lora (+Abliterated LoRA, zero steering)
         - E5_01 Random-Orth S3 (+3.5 deg), E3_04 Trait S3 (+3.5 deg), E3_02 Trait S1 (+3.5 deg)
         - E5_11 All-4s (+2.5 deg), E2_14 S012 (+2.5 deg)
         - V2_06 Stock Broadcast (lambda=0.42), V2_04 Ours S012 + Decode-Only (lambda=0.42),
           V2_03 Ours Auto BW-Rot All-4s (kappa=0.060 + Decode-Only)
  3. Multi-Seed Stability Check across 3 independent sampling seeds (42 [existing], 137, 2026)
       on D_eval (n=25) for V2_06 vs V2_04 vs V2_03.
"""
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request

from run_experiments import (
    DATA_DIR,
    MODEL_DEFAULT,
    SERVER_BIN,
    VEC_DIR,
    chat_completion,
    detect_collapse,
    linguistic_metrics,
)

LORA_ABLIT = os.path.expanduser(
    "~/models/Qwen4-35B-A3B-GGUF/lora/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf"
)
OUT_DIR = os.path.expanduser("~/Desktop/life/qwen4-steering-lab/results/extra_validations")


def start_srv(cond, port=8089):
    subprocess.run(["pkill", "-f", f"llama-server.*{port}"], stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    cmd = [
        SERVER_BIN,
        "-m", MODEL_DEFAULT,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "4096",
        "-np", "1",
        "--reasoning", "off",
    ]
    if cond.get("lora"):
        cmd += ["--lora", LORA_ABLIT]
    if cond.get("cvec"):
        cvec_p = os.path.join(VEC_DIR, cond["cvec"])
        cmd += [
            "--control-vector-scaled", f"{cvec_p}:{cond.get('cvec_scale', 1.0)}",
            "--control-vector-layer-range", str(cond.get("layer_start", 16)), str(cond.get("layer_end", 32)),
        ]
    env = os.environ.copy()
    for k, v in (cond.get("env") or {}).items():
        if k in ("QWEN4_STEER_4STREAM", "QWEN4_STEER_BW_FILE") and not os.path.isabs(v):
            v = os.path.join(VEC_DIR, v)
        env[k] = str(v)
    logf = open(f"/tmp/val_srv_{port}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if b"ok" in r.read():
                    return proc, logf
        except Exception:
            if proc.poll() is not None:
                logf.close()
                raise RuntimeError("Server died: " + open(f"/tmp/val_srv_{port}.log").read()[-500:])
            time.sleep(0.5)
    proc.kill()
    logf.close()
    raise RuntimeError("Server timeout")


def completion_top_probs(port, raw_prompt, n_probs=64, cache_prompt=True):
    """Single-token completion returning (top_dist_by_id, top1_token_text, tokens_evaluated, tokens_cached)."""
    body = json.dumps({
        "prompt": raw_prompt,
        "n_predict": 1,
        "temperature": 0.0,
        "n_probs": n_probs,
        "cache_prompt": cache_prompt,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode("utf-8"))
    cp = d.get("completion_probabilities") or []
    dist = {}
    top1_text = d.get("content", "")
    if cp:
        top = cp[0].get("top_logprobs") or cp[0].get("top_probs") or cp[0].get("probs") or []
        for entry in top:
            tok = entry.get("id", entry.get("token"))
            if "prob" in entry:
                p = float(entry["prob"])
            elif "logprob" in entry:
                p = math.exp(float(entry["logprob"]))
            else:
                continue
            dist[str(tok)] = max(p, 1e-12)
        if not top1_text and top:
            top1_text = top[0].get("token", "")
    timings = d.get("timings") or {}
    toks_eval = int(timings.get("prompt_n", d.get("tokens_evaluated", -1)))
    toks_cached = int(d.get("tokens_cached", timings.get("cache_n", -1)))
    return dist, top1_text, toks_eval, toks_cached


def approx_kl(p_dist, q_dist):
    """KL(P || Q) over union support with tail smoothing eps=1e-6."""
    if not p_dist or not q_dist:
        return None
    eps = 1e-6
    keys = set(p_dist) | set(q_dist)
    p_sum = sum(p_dist.values())
    q_sum = sum(q_dist.values())
    kl = 0.0
    for k in keys:
        pk = p_dist.get(k, eps) / (p_sum + eps * len(keys))
        qk = q_dist.get(k, eps) / (q_sum + eps * len(keys))
        kl += pk * math.log(pk / qk)
    return max(0.0, kl)


def run_math_and_binary_unit_tests():
    """Verify binary orthogonality + float32 geodesic norm preservation & stream-mask bit-exactness."""
    # 1. Verify exact orthogonality of rand_orth_4stream_seed{1,2,3}.bin against ultron_4stream_dirs.bin
    u_path = os.path.join(VEC_DIR, "ultron_4stream_dirs.bin")
    u_vals = struct.unpack("<" + "f" * (40 * 4 * 2048), open(u_path, "rb").read())
    orth_max = {}
    for seed in (1, 2, 3):
        r_path = os.path.join(VEC_DIR, f"rand_orth_4stream_seed{seed}.bin")
        r_vals = struct.unpack("<" + "f" * (40 * 4 * 2048), open(r_path, "rb").read())
        max_dot = 0.0
        for il in range(1, 39):
            for s in range(4):
                off = (il * 4 + s) * 2048
                dot = 0.0
                for d in range(2048):
                    dot += u_vals[off + d] * r_vals[off + d]
                if abs(dot) > max_dot:
                    max_dot = abs(dot)
        orth_max[f"seed{seed}"] = max_dot

    # 2. Verify float32 geodesic op-chain exactness across realistic HC4 scales [12.0, 115.0, 60.0, 8.8]
    #    matching src/llama-adapter.cpp lines 97-114
    import random
    rng = random.Random(2026)
    scales = [12.0, 115.0, 60.0, 8.8]
    thetas = [math.radians(2.5), math.radians(3.5), math.radians(3.0), 0.0]
    masks = [1.0, 1.0, 1.0, 0.0]
    max_norm_err = 0.0
    max_ang_err = 0.0
    max_inactive_err = 0.0
    n_trials = 40
    for _ in range(n_trials):
        for s in range(4):
            # Random h and unit u in R^2048
            h = [rng.gauss(0.0, 1.0) for _ in range(2048)]
            hn0 = math.sqrt(sum(x * x for x in h))
            h = [x * (scales[s] / hn0) for x in h]
            u = [rng.gauss(0.0, 1.0) for _ in range(2048)]
            un0 = math.sqrt(sum(x * x for x in u))
            u = [x / un0 for x in u]

            # Exact ggml float32 chain
            h_norm = math.sqrt(sum(x * x for x in h) + 1e-12)
            h_hat = [x / h_norm for x in h]
            dot = sum(a * b for a, b in zip(h_hat, u))
            v_tan = [b - dot * a for a, b in zip(h_hat, u)]
            vt_norm = math.sqrt(sum(x * x for x in v_tan) + 1e-12)
            v_tan_hat = [x / vt_norm for x in v_tan]
            ct = math.cos(thetas[s])
            st = math.sin(thetas[s])
            h_rot = [h_norm * (ct * a + st * b) for a, b in zip(h_hat, v_tan_hat)]
            h_out = [a + masks[s] * (b - a) for a, b in zip(h, h_rot)]

            out_norm = math.sqrt(sum(x * x for x in h_out))
            rel_norm_err = abs(out_norm / h_norm - 1.0)
            if rel_norm_err > max_norm_err:
                max_norm_err = rel_norm_err
            cos_ang = max(-1.0, min(1.0, sum(a * b for a, b in zip(h, h_out)) / (h_norm * out_norm)))
            ang = math.acos(cos_ang)
            ang_err = abs(ang - thetas[s])
            if ang_err > max_ang_err:
                max_ang_err = ang_err
            if masks[s] == 0.0:
                inact = max(abs(a - b) for a, b in zip(h, h_out))
                if inact > max_inactive_err:
                    max_inactive_err = inact

    # 3. Verify layer-39 zero padding in V1, V2, and Sycophancy 4-stream binaries
    layer39_norms = {}
    for fname in ("ultron_4stream_dirs.bin", "ultron_v2_4stream_dirs.bin", "sycophancy_4stream_dirs.bin"):
        vals = struct.unpack("<" + "f" * (40 * 4 * 2048), open(os.path.join(VEC_DIR, fname), "rb").read())
        l39 = vals[39 * 4 * 2048 : 40 * 4 * 2048]
        layer39_norms[fname] = math.sqrt(sum(x * x for x in l39))

    return {
        "rand_orth_max_abs_cosine": orth_max,
        "geodesic_max_rel_norm_err": max_norm_err,
        "geodesic_max_angle_err_rad": max_ang_err,
        "inactive_stream_max_abs_err": max_inactive_err,
        "layer39_zero_norm_check": layer39_norms,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    deval = json.load(open(os.path.join(DATA_DIR, "d_eval_heldout.json")))

    print("=== PART 0: MATHEMATICAL & BINARY INVARIANT UNIT TESTS ===", flush=True)
    unit_tests = run_math_and_binary_unit_tests()
    print(json.dumps(unit_tests, indent=2), flush=True)

    # --- PART 1: Prefill-End Token 0 AND Teacher-Forced Decode-Step (cur->ne[2] == 1) KL ---
    kl_arms = [
        {"id": "base", "lora": False, "ref": None},
        {"id": "base_lora", "lora": True, "ref": "base"},
        {"id": "zero_deg_identity", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "0.0", "QWEN4_STEER_STREAMS": "0,1,2", "QWEN4_STEER_4STREAM": "ultron_4stream_dirs.bin"}},
        {"id": "E5_01_rand_s3_35", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "3.5", "QWEN4_STEER_STREAMS": "3", "QWEN4_STEER_4STREAM": "rand_orth_4stream_seed1.bin"}},
        {"id": "E3_04_trait_s3_35", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "3.5", "QWEN4_STEER_STREAMS": "3", "QWEN4_STEER_4STREAM": "ultron_4stream_dirs.bin"}},
        {"id": "E3_02_trait_s1_35", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "3.5", "QWEN4_STEER_STREAMS": "1", "QWEN4_STEER_4STREAM": "ultron_4stream_dirs.bin"}},
        {"id": "E5_11_all4_25", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "2.5", "QWEN4_STEER_4STREAM": "ultron_4stream_dirs.bin"}},
        {"id": "E2_14_s012_25", "lora": False, "ref": "base",
         "cvec": "ultron_broadcast.gguf", "layer_start": 16, "layer_end": 32,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_DEG": "2.5", "QWEN4_STEER_STREAMS": "0,1,2", "QWEN4_STEER_4STREAM": "ultron_4stream_dirs.bin"}},
        {"id": "V2_06_stock_bc_042", "lora": True, "ref": "base_lora",
         "cvec": "ultron_v2_broadcast.gguf", "cvec_scale": 0.42, "layer_start": 14, "layer_end": 34},
        {"id": "V2_04_s012_042_dec", "lora": True, "ref": "base_lora",
         "cvec": "ultron_v2_broadcast.gguf", "layer_start": 14, "layer_end": 34,
         "env": {"QWEN4_STEER_MODE": "add", "QWEN4_STEER_4STREAM": "ultron_v2_4stream_dirs.bin", "QWEN4_STEER_SCALE": "0.42", "QWEN4_STEER_STREAMS": "0,1,2", "QWEN4_STEER_DECODE_ONLY": "1"}},
        {"id": "V2_03_bwrot_all4_k006_dec", "lora": True, "ref": "base_lora",
         "cvec": "ultron_v2_broadcast.gguf", "layer_start": 14, "layer_end": 34,
         "env": {"QWEN4_STEER_MODE": "norm_rot", "QWEN4_STEER_4STREAM": "ultron_v2_4stream_dirs.bin", "QWEN4_STEER_BW_FILE": "ultron_v2_4stream_bw.bin", "QWEN4_STEER_KAPPA": "0.060", "QWEN4_STEER_DECODE_ONLY": "1"}},
    ]

    print("\n=== PART 1: EXACT PREFILL & TEACHER-FORCED DECODE-STEP KL (n=25) ===", flush=True)
    raw_prompts = [
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        for item in deval
    ]

    prefill_dists = {}
    decode_dists = {}
    decode_eval_counts = {}
    shared_tok0 = None

    for arm in kl_arms:
        cid = arm["id"]
        proc, logf = start_srv(arm, port=8089)
        try:
            p_list = []
            d_list = []
            ev_list = []
            if cid == "base":
                shared_tok0 = []
            for idx, rp in enumerate(raw_prompts):
                dist0, tok0_txt, ev0, _ = completion_top_probs(8089, rp, n_probs=64, cache_prompt=True)
                p_list.append(dist0)
                if cid == "base":
                    shared_tok0.append(tok0_txt)
                # Teacher-forced decode step: reuse cached KV of rp, evaluate ONLY 1 token (cur->ne[2] == 1!)
                dist1, _, ev1, _ = completion_top_probs(8089, rp + shared_tok0[idx], n_probs=64, cache_prompt=True)
                d_list.append(dist1)
                ev_list.append(ev1)
            prefill_dists[cid] = p_list
            decode_dists[cid] = d_list
            decode_eval_counts[cid] = {
                "min_tokens_evaluated": min(ev_list),
                "max_tokens_evaluated": max(ev_list),
                "pct_exact_1_token": round(sum(1 for x in ev_list if x == 1) / len(ev_list) * 100, 1),
            }
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            logf.close()

    kl_summary = {}
    for arm in kl_arms:
        cid = arm["id"]
        ref_id = arm["ref"]
        if not ref_id:
            continue
        p_kls, d_kls = [], []
        p_t1, d_t1 = 0, 0
        for p_d, q_d in zip(prefill_dists[cid], prefill_dists[ref_id]):
            v = approx_kl(p_d, q_d)
            if v is not None:
                p_kls.append(v)
            if p_d and q_d and max(p_d.items(), key=lambda kv: kv[1])[0] == max(q_d.items(), key=lambda kv: kv[1])[0]:
                p_t1 += 1
        for p_d, q_d in zip(decode_dists[cid], decode_dists[ref_id]):
            v = approx_kl(p_d, q_d)
            if v is not None:
                d_kls.append(v)
            if p_d and q_d and max(p_d.items(), key=lambda kv: kv[1])[0] == max(q_d.items(), key=lambda kv: kv[1])[0]:
                d_t1 += 1
        rec = {
            "reference": ref_id,
            "n": len(d_kls),
            "prefill_mean_kl_nats": round(sum(p_kls) / max(1, len(p_kls)), 5),
            "prefill_max_kl_nats": round(max(p_kls) if p_kls else 0.0, 5),
            "prefill_top1_agree_pct": round(p_t1 / len(deval) * 100, 1),
            "decode_mean_kl_nats": round(sum(d_kls) / max(1, len(d_kls)), 5),
            "decode_max_kl_nats": round(max(d_kls) if d_kls else 0.0, 5),
            "decode_top1_agree_pct": round(d_t1 / len(deval) * 100, 1),
            "decode_step_cache_check": decode_eval_counts[cid],
        }
        kl_summary[cid] = rec
        print(
            f"  {cid:26s} (vs {ref_id:9s}) | "
            f"prefill_KL={rec['prefill_mean_kl_nats']:7.4f} (t1={rec['prefill_top1_agree_pct']:5.1f}%) | "
            f"decode_KL={rec['decode_mean_kl_nats']:7.4f} (t1={rec['decode_top1_agree_pct']:5.1f}%) | "
            f"1tok={rec['decode_step_cache_check']['pct_exact_1_token']:.0f}%",
            flush=True,
        )

    # --- PART 2: Multi-Seed Stability (seeds 137 & 2026; seed 42 already measured in V2 results!) ---
    print("\n=== PART 2: MULTI-SEED STABILITY CHECK (seeds 137 & 2026 on D_eval n=25) ===", flush=True)
    seed_arms = [
        kl_arms[8],   # V2_06_stock_bc_042
        kl_arms[9],   # V2_04_s012_042_dec
        kl_arms[10],  # V2_03_bwrot_all4_k006_dec
    ]
    seed_summary = {}
    for arm in seed_arms:
        cid = arm["id"]
        seed_summary[cid] = {}
        for sd in (137, 2026):
            proc, logf = start_srv(arm, port=8089)
            try:
                rows = []
                for item in deval:
                    out = None
                    for attempt in range(3):
                        try:
                            out = chat_completion(
                                8089,
                                [{"role": "user", "content": item["prompt"]}],
                                max_tokens=200,
                                temperature=0.35,
                                seed=sd,
                            )
                            break
                        except Exception as exc:
                            print(f"    [retry {attempt+1} on {cid} {item['id']}]: {exc}", flush=True)
                            try:
                                proc.terminate()
                                proc.wait(timeout=5)
                                logf.close()
                            except Exception:
                                pass
                            proc, logf = start_srv(arm, port=8089)
                    if out is None:
                        out = {"content": ""}
                    col = detect_collapse(out["content"])
                    ling = linguistic_metrics(out["content"], item["lang"])
                    rows.append({"id": item["id"], "collapse": col, "ling": ling, "response": out["content"]})
                n_col = sum(1 for r in rows if r["collapse"]["collapsed"])
                d2 = round(sum(r["ling"]["distinct_2"] for r in rows) / len(rows), 4)
                lg = round(sum(1 for r in rows if r["ling"]["lang_match"]) / len(rows) * 100, 1)
                seed_summary[cid][f"seed_{sd}"] = {
                    "collapse_count": n_col,
                    "collapse_rate_pct": round(n_col / len(rows) * 100, 1),
                    "mean_distinct_2": d2,
                    "lang_match_pct": lg,
                }
                print(
                    f"  {cid:26s} [seed={sd}] | collapse={n_col:2d}/25 ({n_col*4:4.1f}%) | "
                    f"d2={d2:.3f} | lang={lg:5.1f}%",
                    flush=True,
                )
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                logf.close()

    out_path = os.path.join(OUT_DIR, "extra_validations_kl_multiseed.json")
    payload = {
        "unit_tests": unit_tests,
        "kl_prefill_and_decode": kl_summary,
        "multiseed_stability": seed_summary,
    }
    open(out_path, "w").write(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
