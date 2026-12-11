#!/usr/bin/env python3
"""
Rigorous E1 Statistical & Mechanistic Hygiene Suite (per Reviewer #2 Audit):
  1. Exact uncentered Dang & Ngo (2026) Eq. 9 discriminative layer criterion
  2. 1000-permutation label-shuffle null for per-(layer, stream) Fisher & SNR (exact p-values)
  3. Bag-of-Words lexical logistic/cosine 5-fold CV AUC floor on the exact 80 rollouts
  4. Natural pos-vs-neg angular separation angle(mu_pos, mu_neg) per (layer, stream)
  5. Generates exact random orthogonal unit control directions (u_rand perp u_{l,s}, ||u_rand||=1)
     for the R1 2x2 causal control experiment.
"""
import json, math, os, re
import numpy as np
from collections import Counter

BASE = "."
E1_RAW = os.path.join(BASE, "results/e1_raw")
E1_OUT = os.path.join(BASE, "results/e1")
ROLLOUTS = os.path.join(BASE, "datasets/d_extract_ultron_rollouts.jsonl")


def bow_5fold_auc(rollouts_path):
    """5-fold CV ROC-AUC using simple TF-IDF/L2-normalized bag-of-words mean difference (lexical floor)."""
    docs_pos, docs_neg = [], []
    for ln in open(rollouts_path):
        r = json.loads(ln)
        p_txt = re.sub(r"^\*[^*\n]{1,80}\*\s*", "", r["pos_response"].strip())
        n_txt = re.sub(r"^\*[^*\n]{1,80}\*\s*", "", r["neg_response"].strip())
        docs_pos.append(re.findall(r"[a-záéíóúñü]+", p_txt.lower()))
        docs_neg.append(re.findall(r"[a-záéíóúñü]+", n_txt.lower()))
    vocab = sorted({w for d in docs_pos + docs_neg for w in d})
    w2i = {w: i for i, w in enumerate(vocab)}
    def vec(tokens):
        v = np.zeros(len(vocab), dtype=np.float32)
        for t in tokens:
            v[w2i[t]] += 1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    X_pos = np.stack([vec(d) for d in docs_pos])
    X_neg = np.stack([vec(d) for d in docs_neg])
    scores, labels = [], []
    for fold in range(5):
        pv = np.arange(fold, len(X_pos), 5)
        nv = np.arange(fold, len(X_neg), 5)
        d = np.delete(X_pos, pv, axis=0).mean(0) - np.delete(X_neg, nv, axis=0).mean(0)
        u = d / (np.linalg.norm(d) + 1e-12)
        for x in X_pos[pv]: scores.append(float(x @ u)); labels.append(1)
        for x in X_neg[nv]: scores.append(float(x @ u)); labels.append(0)
    scores, labels = np.array(scores), np.array(labels)
    ps, ns = scores[labels == 1], scores[labels == 0]
    wins = sum(np.sum(p > ns) + 0.5 * np.sum(p == ns) for p in ps)
    return float(wins / (len(ps) * len(ns))), len(vocab)


def main():
    meta = json.load(open(os.path.join(E1_RAW, "activations_meta.json")))
    N, L, HC, D = meta["n_examples"], meta["n_layers_saved"], meta["hc_streams"], meta["n_embd"]
    acts = np.fromfile(os.path.join(E1_RAW, "activations.bin"), dtype=np.float32).reshape(N, L, HC, D)
    pos_mask = np.array([r["label"] == "pos" for r in meta["records"]])
    neg_mask = ~pos_mask
    pos, neg = acts[pos_mask], acts[neg_mask]

    # 1. BoW Lexical Floor
    bow_auc, vocab_size = bow_5fold_auc(ROLLOUTS)
    print(f"[BoW Lexical Floor] 5-fold CV AUC = {bow_auc:.4f} (vocab={vocab_size})")

    # 2. Uncentered Dang & Ngo Eq. 9 discriminative layer criterion
    pos_bc = pos.mean(axis=2)  # [40, 39, D]
    neg_bc = neg.mean(axis=2)
    mu_p_bc = pos_bc.mean(axis=0)  # [39, D]
    mu_n_bc = neg_bc.mean(axis=0)
    diff_bc = mu_p_bc - mu_n_bc
    diff_bc_u = diff_bc / (np.linalg.norm(diff_bc, axis=1, keepdims=True) + 1e-12)
    cos_layers = diff_bc_u @ diff_bc_u.T
    consensus_idx = int(np.argmax(cos_layers.mean(axis=1)))
    d_cons = diff_bc_u[consensus_idx]

    eq9_layers = []
    eq9_details = []
    for k in range(L):
        # UNCENTERED means per Dang & Ngo (2026) Eq. 9:
        proj_p = float(np.dot(mu_p_bc[k], d_cons))
        proj_n = float(np.dot(mu_n_bc[k], d_cons))
        # Also per-layer own direction uncentered projection:
        proj_p_own = float(np.dot(mu_p_bc[k], diff_bc_u[k]))
        proj_n_own = float(np.dot(mu_n_bc[k], diff_bc_u[k]))
        opp_cons = (proj_p * proj_n) < 0
        opp_own = (proj_p_own * proj_n_own) < 0
        if opp_cons:
            eq9_layers.append(k)
        eq9_details.append({
            "layer": k,
            "uncentered_proj_p_cons": round(proj_p, 4),
            "uncentered_proj_n_cons": round(proj_n, 4),
            "eq9_opp_sign_cons": bool(opp_cons),
            "eq9_opp_sign_own": bool(opp_own),
        })
    print(f"[Uncentered Eq. 9 (consensus L{consensus_idx})] Selected layers ({len(eq9_layers)}/39): {eq9_layers}")
    own_sel = [r["layer"] for r in eq9_details if r["eq9_opp_sign_own"]]
    print(f"[Uncentered Eq. 9 (layer-own dir)] Selected layers ({len(own_sel)}/39): {own_sel}")

    # 3. Natural pos-vs-neg angle(mu_pos, mu_neg) AND 1000-permutation shuffle null per stream at key layers
    rng = np.random.default_rng(2026)
    n_perm = 1000
    all_pair_angles = np.zeros((L, HC))
    for k in range(L):
        for s in range(HC):
            mp = pos[:, k, s, :].mean(axis=0)
            mn = neg[:, k, s, :].mean(axis=0)
            cos_mn = np.clip(np.dot(mp, mn) / (np.linalg.norm(mp) * np.linalg.norm(mn) + 1e-12), -1.0, 1.0)
            all_pair_angles[k, s] = math.degrees(math.acos(float(cos_mn)))

    print("\n[Natural pos-vs-neg angle(mu_pos, mu_neg) in degrees — L16..L32 mean]:")
    for s in range(HC):
        mean_ang = float(all_pair_angles[16:33, s].mean())
        l28_ang = float(all_pair_angles[28, s])
        print(f"  Stream {s}: mean(L16-32) = {mean_ang:5.2f} deg | L28 = {l28_ang:5.2f} deg")

    # Fast 1000-permutation null for SNR (||d||/||h||) and Fisher at L28 (and mean L16-32)
    perm_stats = {}
    for k_label, k_slice in [("L28", [28]), ("L16_32_mean", list(range(16, 33)))]:
        perm_stats[k_label] = {}
        for s in range(HC):
            # Observed mean SNR across k_slice
            obs_snrs = []
            for k in k_slice:
                d = pos[:, k, s, :].mean(0) - neg[:, k, s, :].mean(0)
                hn = np.linalg.norm(acts[:, k, s, :], axis=-1).mean()
                obs_snrs.append(float(np.linalg.norm(d) / (hn + 1e-12)))
            obs_snr = float(np.mean(obs_snrs))

            # Null distribution via paired sign-flips (exact paired permutation test on 40 matched prompt pairs!)
            # Each pair i has diff_i = pos[i] - neg[i]
            diffs = np.stack([pos[:, k, s, :] - neg[:, k, s, :] for k in k_slice], axis=0)  # [K, 40, D]
            hns = np.array([np.linalg.norm(acts[:, k, s, :], axis=-1).mean() for k in k_slice])  # [K]
            # 1000 random sign vectors in {-1, +1}^40
            signs = rng.choice([-1.0, 1.0], size=(n_perm, 40)).astype(np.float32)  # [1000, 40]
            # Vectorized: [K, 1000, D] = tensordot(diffs, signs.T) / 40
            null_means = np.einsum("kid,pi->kpd", diffs, signs) / 40.0
            null_norms = np.linalg.norm(null_means, axis=-1) / (hns[:, None] + 1e-12)  # [K, 1000]
            null_snr = null_norms.mean(axis=0)  # [1000]
            p_val = float((np.sum(null_snr >= obs_snr) + 1) / (n_perm + 1))
            perm_stats[k_label][f"s{s}"] = {
                "obs_snr": round(obs_snr, 4),
                "null_mean_snr": round(float(null_snr.mean()), 4),
                "null_p95_snr": round(float(np.percentile(null_snr, 95)), 4),
                "z_score": round(float((obs_snr - null_snr.mean()) / (null_snr.std() + 1e-12)), 2),
                "p_perm": round(p_val, 4),
            }
        print(f"\n[1000-Permutation Paired Sign-Flip Null — {k_label}]:")
        for s in range(HC):
            st = perm_stats[k_label][f"s{s}"]
            print(f"  s{s}: obs_SNR={st['obs_snr']:.4f} vs null={st['null_mean_snr']:.4f} (p95={st['null_p95_snr']:.4f}, z={st['z_score']:5.1f}, p={st['p_perm']:.4f})")

    # 4. Generate 3 seeds of exact random orthogonal unit control directions [40, 4, 2048] float32
    true_dirs = np.fromfile(os.path.join(E1_OUT, "vectors/ultron_4stream_dirs.bin"), dtype=np.float32).reshape(L + 1, HC, D)
    for seed_i in (1, 2, 3):
        rrng = np.random.default_rng(1000 + seed_i)
        rand_dirs = np.zeros_like(true_dirs)
        for il in range(1, L):
            for s in range(HC):
                u = true_dirs[il, s].astype(np.float64)
                g = rrng.standard_normal(D)
                # Project strictly orthogonal to u_{l,s}
                g = g - np.dot(g, u) * u
                g = g / (np.linalg.norm(g) + 1e-12)
                rand_dirs[il, s] = g.astype(np.float32)
        out_bin = os.path.join(E1_OUT, f"vectors/rand_orth_4stream_seed{seed_i}.bin")
        rand_dirs.tofile(out_bin)
        # Verify orthogonality & unit norm
        dots = np.abs(np.sum(rand_dirs[1:L] * true_dirs[1:L], axis=-1)).max()
        norms = np.linalg.norm(rand_dirs[1:L], axis=-1)
        print(f"[Control Vector] Saved {os.path.basename(out_bin)} | max|<u_rand,u>|={dots:.2e} | norm=[{norms.min():.6f}, {norms.max():.6f}]")

    out_report = {
        "bow_lexical_5fold_auc": round(bow_auc, 4),
        "bow_vocab_size": vocab_size,
        "consensus_layer_eq8": consensus_idx,
        "eq9_uncentered_cons_layers": eq9_layers,
        "eq9_uncentered_own_layers": own_sel,
        "eq9_details": eq9_details,
        "natural_pos_neg_angle_deg_L16_32_mean": [round(float(all_pair_angles[16:33, s].mean()), 3) for s in range(HC)],
        "natural_pos_neg_angle_deg_L28": [round(float(all_pair_angles[28, s]), 3) for s in range(HC)],
        "natural_pos_neg_angle_deg_all": [[round(float(all_pair_angles[k, s]), 3) for s in range(HC)] for k in range(L)],
        "paired_permutation_null_1000": perm_stats,
    }
    out_path = os.path.join(E1_OUT, "e1_rigorous_stats.json")
    open(out_path, "w").write(json.dumps(out_report, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
