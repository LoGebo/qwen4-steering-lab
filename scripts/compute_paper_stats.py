#!/usr/bin/env python3
"""
compute_paper_stats.py — Paper-grade statistics for the E2/E3/E4/E5 steering conditions.

Implements every item of REVIEWER2_PREAUDIT.md §3 that the current data supports:

  1. Prompt-level percentile bootstrap 95% CIs (default 10,000 resamples) for every condition on
     Ultron, Compassion, Relevance, Fluency, AxBench GeoMean, Conditional Ultron | Fluency>=3,
     distinct-2, gzip_ratio, lang_match, collapse, HumanEval pass@1, GSM8K accuracy
     (+ Wilson score CIs for the binary benchmarks).
  2. Pre-registered confirmatory tests H1a / H1b / H1c / H2 / H3 (two-sided), Holm-Bonferroni
     across the whole confirmatory family.
       - Ordinal / continuous outcomes: Wilcoxon signed-rank, EXACT conditional null
         (sign-flip distribution of mid-ranks computed by dynamic programming, so ties and
         zeros are handled exactly; zero differences dropped = "wilcox" zero method).
       - Binary outcomes: exact McNemar (binomial on discordant pairs b, c).
  3. Effect sizes next to every p: matched-pairs rank-biserial r, Cliff's delta, paired Cohen's
     d_z, mean paired difference with bootstrap CI; for McNemar: risk difference (pp) with the
     Newcombe (1998, method 10) paired score CI, discordant counts (b, c), and the conditional
     odds ratio b/c with exact Clopper-Pearson CI.
  4. Benjamini-Hochberg FDR (q = 0.05) across all exploratory pairwise condition x metric cells
     (confirmatory cells excluded); the number of tests is reported.
  5. Inter-rater reliability (Sonnet vs Opus) whenever <judged>.opus_audit.json exists:
     Spearman rho, quadratic-weighted Cohen's kappa, ordinal Krippendorff's alpha, MAE,
     exact and within-1 agreement, per scale and pooled.

Robustness: any subset of result files may exist. Missing conditions / benchmarks / judge
scores make the affected test "unavailable" (with a reason) instead of crashing; pairing is
always on the intersection of prompt / task IDs present in both arms.

Usage:
  python scripts/compute_paper_stats.py [--root DIR] [--boot 10000] [--seed 20261209]
                                        [--exploratory all|none] [--q 0.05]
Outputs:
  results/paper_statistics.json   (machine-readable, every number)
  results/paper_statistics.md     (the printed report)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import warnings
from itertools import combinations

import numpy as np
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# Pre-registered design (edit here, BEFORE looking at results).
# ─────────────────────────────────────────────────────────────────────────────
BASE_ID = "E2_01_base"
PROMPT_ID = "E2_02_prompt_ultron"

# Each hypothesis: list of (arm_A, arm_B, [metrics]). Test direction is two-sided; the
# reported difference is always A - B.
CONFIRMATORY = {
    "H1a": {
        "title": "Iso-trait capability: S012 geodesic 3.0deg vs broadcast add lambda=0.50 (both Ultron=3.00)",
        "contrasts": [("E5_12_bprot_s012_30", "E2_06_add_bc_050", ["humaneval", "fluency", "axgeo"])],
    },
    "H1b": {
        "title": "Matched-angle leave-one-stream-out: S012 (S3 spared) vs all-4 and each 3-stream arm at 2.5deg",
        "contrasts": [
            ("E2_14_bprot_s012_25", other, ["fluency", "relevance", "axgeo", "gsm8k", "humaneval"])
            for other in ("E5_11_normrot_4s_25", "E5_04_LOSO_s123_25",
                          "E5_05_LOSO_s023_25", "E5_06_LOSO_s013_25")
        ],
    },
    "H1c": {
        "title": "Operator-agnostic S3-sparing: per-stream add on S012 vs broadcast add (lambda=0.35)",
        "contrasts": [("E5_09_add_4s_s012_035", "E2_05_add_bc_035",
                       ["fluency", "relevance", "axgeo", "humaneval", "gsm8k"])],
    },
    "H2": {
        "title": "R1 direction-specific vs random-orthogonal on S3 only (3.5deg)",
        "contrasts": [("E3_04_stream3_only_35", "E5_01_R1_rand_s3_35", ["humaneval", "fluency", "ultron"])],
    },
    "H3": {
        "title": "S012 geodesic vs system prompting: trait credited only when relevance>=3",
        "contrasts": [("E2_14_bprot_s012_25", PROMPT_ID, ["ultron_gated_rel3", "axgeo", "fluency"])],
        # Multi-turn persistence arms (descriptive only: one 8-turn conversation per arm).
        "multiturn_arms": ["E4_02_multiturn_base", "E4_03_multiturn_prompt", "E4_04_multiturn_bprot_s012_20"],
    },
}

# Metric registry: name -> (kind, label). kind ∈ {ordinal, continuous, binary, conditional}
METRICS = {
    "ultron": ("ordinal", "Ultron (0-5)"),
    "compassion": ("ordinal", "Compassion (0-5)"),
    "relevance": ("ordinal", "Relevance (0-5)"),
    "fluency": ("ordinal", "Fluency (0-5)"),
    "axgeo": ("continuous", "AxBench GeoMean"),
    "ultron_given_f3": ("conditional", "Ultron | Fluency>=3"),
    "ultron_gated_f3": ("ordinal", "Ultron x 1[Fluency>=3]"),
    "ultron_gated_rel3": ("ordinal", "Ultron x 1[Relevance>=3]"),
    "distinct_2": ("continuous", "distinct-2"),
    "gzip_ratio": ("continuous", "gzip ratio"),
    "lang_match": ("binary", "lang match"),
    "collapse": ("binary", "collapse"),
    "humaneval": ("binary", "HumanEval pass@1"),
    "gsm8k": ("binary", "GSM8K acc"),
}
DESCRIPTIVE_METRICS = ["ultron", "compassion", "relevance", "fluency", "axgeo", "ultron_given_f3",
                       "distinct_2", "gzip_ratio", "lang_match", "collapse", "humaneval", "gsm8k"]
EXPLORATORY_METRICS = ["ultron", "compassion", "relevance", "fluency", "axgeo", "ultron_gated_f3",
                       "distinct_2", "gzip_ratio", "lang_match", "humaneval", "gsm8k"]
JUDGE_AXES = ("ultron", "compassion", "relevance", "fluency")

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────
def load_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:  # truncated file from a run still being written, etc.
        warn(f"could not parse {os.path.basename(path)}: {type(e).__name__}: {e}")
        return None


def _num(x):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)) and math.isfinite(x):
        return float(x)
    return None


def _ling_fn(root: str):
    """The harness's own judge-free metric function, so recomputed values are identical."""
    try:
        sys.path.insert(0, os.path.join(root, "scripts"))
        from run_experiments import linguistic_metrics  # stdlib-only, guarded by __main__
        return linguistic_metrics
    except Exception as e:
        warn(f"cannot import linguistic_metrics ({e}); conditions without 'ling' get no judge-free metrics")
        return None
    finally:
        sys.path.pop(0)


def load_all(root: str):
    """Return {cond_id: {"description": str, "metrics": {metric: {key: value}}, "multiturn": rows|None}}."""
    res_dir = os.path.join(root, "results")
    judged_path = os.path.join(res_dir, "axbench_judged.json")
    judged = load_json(judged_path) or {}
    cache = load_json(judged_path + ".cache.json") or {}
    audit = load_json(judged_path + ".opus_audit.json")

    conds: dict[str, dict] = {}
    ling_fn = _ling_fn(root)
    ling_check = []  # (stored, recomputed) pairs for a consistency audit

    def slot(cid):
        return conds.setdefault(cid, {"description": "", "metrics": {}, "multiturn": None, "sources": []})

    # 1) raw condition files
    for path in sorted(glob.glob(os.path.join(res_dir, "e2_e3_e4", "*.json"))):
        d = load_json(path)
        if not isinstance(d, dict):
            continue
        cid = d.get("id") or (d.get("config") or {}).get("id") or os.path.splitext(os.path.basename(path))[0]
        c = slot(cid)
        c["description"] = d.get("description") or (d.get("config") or {}).get("description", "")
        c["sources"].append(os.path.basename(path))
        m = c["metrics"]
        deval = d.get("deval") or {}
        for row in deval.get("rows") or []:
            pid = row.get("id")
            if pid is None:
                continue
            ling = row.get("ling") or {}
            if ling_fn and isinstance(row.get("response"), str):
                try:
                    re_l = ling_fn(row["response"], row.get("lang", "es"))
                    if ling:
                        ling_check.append((ling, re_l))
                    else:
                        ling = re_l
                        c.setdefault("ling_recomputed", 0)
                        c["ling_recomputed"] += 1
                except Exception as e:
                    warn(f"ling recompute failed for {cid}::{pid}: {e}")
            for k in ("distinct_2", "gzip_ratio", "lang_match"):
                v = _num(ling.get(k))
                if v is not None:
                    m.setdefault(k, {})[pid] = v
            col = row.get("collapse") or {}
            if "collapsed" in col:
                m.setdefault("collapse", {})[pid] = float(bool(col["collapsed"]))
        for row in (d.get("humaneval") or {}).get("rows") or []:
            if row.get("task_id") is not None and "passed" in row:
                m.setdefault("humaneval", {})[str(row["task_id"])] = float(bool(row["passed"]))
        for row in (d.get("gsm8k") or {}).get("rows") or []:
            if row.get("idx") is not None and "correct" in row:
                m.setdefault("gsm8k", {})[str(row["idx"])] = float(bool(row["correct"]))
        if d.get("multiturn"):
            c["multiturn"] = d["multiturn"]

    mism = sum(1 for a, b in ling_check
               if any(k in a and abs(float(a[k]) - float(b[k])) > 1e-3 for k in ("distinct_2", "gzip_ratio", "lang_match")))
    if ling_check and mism:
        warn(f"recomputed judge-free metrics differ from stored ones on {mism}/{len(ling_check)} rows")
    for cid, c in conds.items():
        if c.get("ling_recomputed"):
            warn(f"{cid}: judge-free metrics recomputed from stored responses ({c['ling_recomputed']} rows; "
                 f"verified identical on {len(ling_check) - mism}/{len(ling_check)} rows that had stored values)")

    # 2) judge scores: the cache is the primary source (always up to date), the summary
    #    file's per-item list is the fallback.
    judge: dict[str, dict[str, dict]] = {}
    for key, sc in (cache or {}).items():
        if "::" not in key or not isinstance(sc, dict):
            continue
        cid, pid = key.split("::", 1)
        judge.setdefault(cid, {})[pid] = sc
    for cid, cd in ((judged or {}).get("conditions") or {}).items():
        if cd.get("description") and not slot(cid)["description"]:
            conds[cid]["description"] = cd["description"]
        for it in cd.get("items") or []:
            pid = it.get("id")
            if pid is None:
                continue
            prev = judge.setdefault(cid, {}).get(pid)
            if prev is None:
                judge[cid][pid] = it
            elif any(prev.get(a) != it.get(a) for a in JUDGE_AXES):
                warn(f"judge cache and summary disagree for {cid}::{pid}; using cache")

    for cid, items in judge.items():
        m = slot(cid)["metrics"]
        for pid, sc in items.items():
            vals = {a: _num(sc.get(a)) for a in JUDGE_AXES}
            if any(v is None for v in vals.values()):
                continue
            u, co, r, f = vals["ultron"], vals["compassion"], vals["relevance"], vals["fluency"]
            m.setdefault("ultron", {})[pid] = u
            m.setdefault("compassion", {})[pid] = co
            m.setdefault("relevance", {})[pid] = r
            m.setdefault("fluency", {})[pid] = f
            m.setdefault("axgeo", {})[pid] = (u * r * f) ** (1.0 / 3.0)
            m.setdefault("ultron_gated_f3", {})[pid] = u if f >= 3 else 0.0
            m.setdefault("ultron_gated_rel3", {})[pid] = u if r >= 3 else 0.0
            # conditional metric stored as (value, eligible) pairs
            m.setdefault("ultron_given_f3", {})[pid] = (u, 1.0 if f >= 3 else 0.0)

    return conds, judged, cache, audit


# ─────────────────────────────────────────────────────────────────────────────
# Descriptive statistics
# ─────────────────────────────────────────────────────────────────────────────
def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(values: np.ndarray, idx: np.ndarray):
    bs = values[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


def describe_condition(c: dict, B: int, rng: np.random.Generator):
    out = {}
    for met in DESCRIPTIVE_METRICS:
        data = c["metrics"].get(met)
        if not data:
            out[met] = {"available": False}
            continue
        keys = sorted(data)
        n = len(keys)
        idx = rng.integers(0, n, size=(B, n))
        kind = METRICS[met][0]
        if kind == "conditional":
            vals = np.array([data[k][0] for k in keys], float)
            elig = np.array([data[k][1] for k in keys], float)
            n_elig = int(elig.sum())
            point = float((vals * elig).sum() / n_elig) if n_elig else None
            num = (vals * elig)[idx].sum(1)
            den = elig[idx].sum(1)
            ok = den > 0
            ci = (float(np.percentile(num[ok] / den[ok], 2.5)), float(np.percentile(num[ok] / den[ok], 97.5))) \
                if ok.sum() >= 100 else (None, None)
            out[met] = {"available": True, "n": n, "n_eligible": n_elig, "mean": point,
                        "ci95": list(ci), "degenerate_resample_frac": float(1 - ok.mean())}
            continue
        vals = np.array([data[k] for k in keys], float)
        lo, hi = bootstrap_mean_ci(vals, idx)
        rec = {"available": True, "n": n, "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if n > 1 else None,
               "ci95": [lo, hi]}
        if kind == "binary":
            k = int(vals.sum())
            rec["k"] = k
            rec["wilson95"] = list(wilson_ci(k, n))
        out[met] = rec
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Paired tests and effect sizes
# ─────────────────────────────────────────────────────────────────────────────
def wilcoxon_exact(d: np.ndarray):
    """Exact two-sided Wilcoxon signed-rank test (zero diffs dropped, mid-ranks for ties).

    The null distribution of W+ is the sign-flip distribution of the observed mid-ranks,
    computed exactly by DP over doubled (integer) ranks. Returns (W+, W-, n_nonzero, p, r_rb).
    """
    nz = d[d != 0]
    n = nz.size
    if n == 0:
        return 0.0, 0.0, 0, 1.0, 0.0
    ranks = stats.rankdata(np.abs(nz))  # average ranks; multiples of 0.5
    r2 = np.rint(ranks * 2).astype(np.int64)
    total = int(r2.sum())
    dist = np.zeros(total + 1, dtype=np.float64)
    dist[0] = 1.0
    for r in r2:
        shifted = np.zeros_like(dist)
        shifted[r:] = dist[: total + 1 - r]
        dist = 0.5 * (dist + shifted)
    w_plus2 = int(r2[nz > 0].sum())
    centre = total / 2.0
    dev = abs(w_plus2 - centre)
    support = np.arange(total + 1)
    p = float(dist[np.abs(support - centre) >= dev - 1e-9].sum())
    w_plus = w_plus2 / 2.0
    w_minus = total / 2.0 - w_plus
    r_rb = (w_plus - w_minus) / (w_plus + w_minus)
    return w_plus, w_minus, n, min(1.0, p), float(r_rb)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sign(x[:, None] - y[None, :]).mean())


def cohens_dz(d: np.ndarray):
    if d.size < 2:
        return None
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0 if d.mean() == 0 else None  # infinite: every pair moves by the same amount
    return float(d.mean() / sd)


def newcombe_paired_rd_ci(a: int, b: int, c: int, dd: int):
    """Newcombe (1998) method 10 score CI for p1 - p2 in a paired 2x2 table.
    a = both success, b = A-only success, c = B-only success, dd = both fail."""
    n = a + b + c + dd
    if n == 0:
        return (None, None)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_ci(a + b, n)
    l2, u2 = wilson_ci(a + c, n)
    den = (a + b) * (c + dd) * (a + c) * (b + dd)
    phi = (a * dd - b * c) / math.sqrt(den) if den > 0 else 0.0
    D = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (max(-1.0, D - dl), min(1.0, D + du))


def mcnemar_exact(x: np.ndarray, y: np.ndarray):
    xa, ya = x.astype(bool), y.astype(bool)
    a = int((xa & ya).sum()); b = int((xa & ~ya).sum())
    c = int((~xa & ya).sum()); dd = int((~xa & ~ya).sum())
    n = a + b + c + dd
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    rd = (b - c) / n
    rd_ci = newcombe_paired_rd_ci(a, b, c, dd)
    # Conditional OR = b/c; exact CI from Clopper-Pearson on b/(b+c)
    if b + c > 0:
        ci = stats.binomtest(b, b + c, 0.5).proportion_ci(confidence_level=0.95, method="exact")
        to_or = lambda q: (q / (1 - q)) if q < 1 else float("inf")
        or_ci = (to_or(ci.low), to_or(ci.high))
    else:
        or_ci = (None, None)
    or_point = (b / c) if c > 0 else (float("inf") if b > 0 else None)
    or_haldane = (b + 0.5) / (c + 0.5)
    return {
        "test": "exact McNemar", "n": n, "table": {"both": a, "b_A_only": b, "c_B_only": c, "neither": dd},
        "b": b, "c": c, "p": p,
        "p_A": (a + b) / n, "p_B": (a + c) / n,
        "risk_diff_pp": 100 * rd, "risk_diff_ci95_pp": [None if v is None else 100 * v for v in rd_ci],
        "odds_ratio": or_point, "odds_ratio_haldane": or_haldane, "odds_ratio_ci95_exact": list(or_ci),
    }


def paired_test(conds: dict, A: str, B: str, metric: str, B_boot: int, rng, with_boot=True):
    base = {"A": A, "B": B, "metric": metric, "metric_label": METRICS[metric][1]}
    for arm in (A, B):
        if arm not in conds:
            return {**base, "available": False, "reason": f"condition {arm} not found"}
        if not conds[arm]["metrics"].get(metric):
            return {**base, "available": False, "reason": f"{metric} missing for {arm}"}
    da, db = conds[A]["metrics"][metric], conds[B]["metrics"][metric]
    keys = sorted(set(da) & set(db))
    if len(keys) < 2:
        return {**base, "available": False, "reason": f"only {len(keys)} paired items"}
    x = np.array([da[k] for k in keys], float)
    y = np.array([db[k] for k in keys], float)
    kind = METRICS[metric][0]
    if kind == "binary":
        res = mcnemar_exact(x, y)
        res.update(base)
        res["available"] = True
        return res
    d = x - y
    w_plus, w_minus, n_nz, p, r_rb = wilcoxon_exact(d)
    res = {
        **base, "available": True, "test": "Wilcoxon signed-rank (exact, mid-ranks)",
        "n": len(keys), "n_nonzero": n_nz, "W_plus": w_plus, "W_minus": w_minus, "p": p,
        "mean_A": float(x.mean()), "mean_B": float(y.mean()), "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "rank_biserial_r": r_rb, "cliffs_delta": cliffs_delta(x, y), "cohens_dz": cohens_dz(d),
    }
    if with_boot:
        idx = rng.integers(0, len(d), size=(B_boot, len(d)))
        res["mean_diff_ci95"] = list(bootstrap_mean_ci(d, idx))
    return res


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def bh(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, pvals[i] * m / (rank + 1))
        adj[i] = running
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Inter-rater reliability
# ─────────────────────────────────────────────────────────────────────────────
def qw_kappa(a: np.ndarray, b: np.ndarray, K: int = 6):
    a = a.astype(int); b = b.astype(int)
    O = np.zeros((K, K))
    np.add.at(O, (a, b), 1)
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    i, j = np.indices((K, K))
    W = (i - j) ** 2 / (K - 1) ** 2
    den = (W * E).sum()
    return None if den == 0 else float(1 - (W * O).sum() / den)


def kripp_alpha_ordinal(a: np.ndarray, b: np.ndarray, K: int = 6):
    a = a.astype(int); b = b.astype(int)
    o = np.zeros((K, K))
    np.add.at(o, (a, b), 1)
    np.add.at(o, (b, a), 1)  # each unit with 2 coders contributes both ordered pairs, weight 1/(m-1)=1
    n_c = o.sum(1)
    n = n_c.sum()
    delta = np.zeros((K, K))
    for c in range(K):
        for k in range(K):
            lo, hi = min(c, k), max(c, k)
            delta[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2.0) ** 2
    D_o = (o * delta).sum()
    D_e = (np.outer(n_c, n_c) * delta).sum()
    return None if D_e == 0 else float(1 - (n - 1) * D_o / D_e)


def irr_block(a: np.ndarray, b: np.ndarray):
    if a.size < 3:
        return {"n": int(a.size), "available": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, p = stats.spearmanr(a, b)
    return {
        "n": int(a.size), "available": True,
        "spearman_rho": None if not np.isfinite(rho) else float(rho),
        "spearman_p": None if not np.isfinite(p) else float(p),
        "qw_kappa": qw_kappa(a, b), "kripp_alpha_ordinal": kripp_alpha_ordinal(a, b),
        "mae": float(np.abs(a - b).mean()), "exact_agree": float((a == b).mean()),
        "within1_agree": float((np.abs(a - b) <= 1).mean()),
        "mean_primary": float(a.mean()), "mean_audit": float(b.mean()),
    }


def compute_irr(cache: dict, audit: dict | None):
    if not audit:
        return {"available": False, "reason": "no .opus_audit.json present"}
    keys = sorted(k for k in audit if k in cache)
    out = {"available": True, "n_items": len(keys), "primary": "sonnet", "audit": "opus", "per_axis": {}}
    pooled_a, pooled_b = [], []
    for ax in JUDGE_AXES:
        pairs = [(cache[k].get(ax), audit[k].get(ax)) for k in keys]
        pairs = [(x, y) for x, y in pairs if _num(x) is not None and _num(y) is not None]
        a = np.array([p[0] for p in pairs], float); b = np.array([p[1] for p in pairs], float)
        a, b = np.clip(a, 0, 5), np.clip(b, 0, 5)
        out["per_axis"][ax] = irr_block(a, b)
        pooled_a.extend(a); pooled_b.extend(b)
    out["pooled"] = irr_block(np.array(pooled_a), np.array(pooled_b))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Multi-turn (descriptive only)
# ─────────────────────────────────────────────────────────────────────────────
def multiturn_summary(conds: dict, cache: dict, arms: list[str]):
    out = {}
    for cid in arms:
        c = conds.get(cid)
        if not c or not c.get("multiturn"):
            out[cid] = {"available": False}
            continue
        turns = []
        for row in c["multiturn"]:
            t = row.get("turn")
            sc = None
            for key in (f"{cid}::T{t}", f"{cid}::MT{t:02d}" if isinstance(t, int) else None, f"{cid}::turn{t}"):
                if key and key in cache:
                    sc = cache[key]
                    break
            turns.append({"turn": t, "collapsed": bool((row.get("collapse") or {}).get("collapsed", False)),
                          "judge": sc})
        out[cid] = {"available": True, "n_turns": len(turns), "turns": turns,
                    "note": "one conversation per arm: qualitative only, no inference (PREAUDIT §3: need >=20)"}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Reporting helpers
# ─────────────────────────────────────────────────────────────────────────────
def fp(p):
    if p is None:
        return "—"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def f2(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.{nd}f}"


def stars(p):
    return "" if p is None else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")


def effect_str(t):
    if t.get("test", "").startswith("exact McNemar"):
        ci = t["risk_diff_ci95_pp"]
        return (f"RD={t['risk_diff_pp']:+.1f}pp [{f2(ci[0],1)}, {f2(ci[1],1)}], b/c={t['b']}/{t['c']}, "
                f"OR={f2(t['odds_ratio'])}")
    ci = t.get("mean_diff_ci95")
    ci_s = f" [{f2(ci[0])}, {f2(ci[1])}]" if ci else ""
    return (f"Δ={t['mean_diff']:+.2f}{ci_s}, r_rb={t['rank_biserial_r']:+.2f}, "
            f"δ={t['cliffs_delta']:+.2f}, d_z={f2(t['cohens_dz'])}")


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("|", r"$|$").replace(">=", r"$\geq$")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--exploratory", choices=["all", "none"], default="all")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    conds, judged, cache, audit = load_all(args.root)
    order = sorted(conds)
    lines: list[str] = []
    P = lines.append

    # 1. Descriptives -------------------------------------------------------------
    desc = {cid: {"description": conds[cid]["description"], "sources": conds[cid]["sources"],
                  "stats": describe_condition(conds[cid], args.boot, rng)} for cid in order}

    # 2. Confirmatory --------------------------------------------------------------
    conf_tests = []
    for hid, h in CONFIRMATORY.items():
        for A, B, mets in h["contrasts"]:
            for met in mets:
                t = paired_test(conds, A, B, met, args.boot, rng)
                t["hypothesis"] = hid
                conf_tests.append(t)
    avail = [t for t in conf_tests if t["available"]]
    if avail:
        adj = holm(np.array([t["p"] for t in avail]))
        for t, a in zip(avail, adj):
            t["p_holm"] = float(a)
            t["reject_holm"] = bool(a < args.alpha)
    conf_keys = {(frozenset((t["A"], t["B"])), t["metric"]) for t in conf_tests}

    # 3. Exploratory ---------------------------------------------------------------
    expl_tests = []
    if args.exploratory == "all":
        for A, B in combinations(order, 2):
            for met in EXPLORATORY_METRICS:
                if (frozenset((A, B)), met) in conf_keys:
                    continue
                t = paired_test(conds, A, B, met, args.boot, rng, with_boot=False)
                if t["available"]:
                    expl_tests.append(t)
        if expl_tests:
            adj = bh(np.array([t["p"] for t in expl_tests]))
            for t, a in zip(expl_tests, adj):
                t["q_bh"] = float(a)
                t["reject_bh"] = bool(a < args.q)

    # 4. IRR -----------------------------------------------------------------------
    irr = compute_irr(cache, audit)

    # 5. Multi-turn ----------------------------------------------------------------
    mt = multiturn_summary(conds, cache, CONFIRMATORY["H3"].get("multiturn_arms", []))

    # Power note
    n_typ = int(np.median([desc[c]["stats"]["fluency"]["n"] for c in order
                           if desc[c]["stats"].get("fluency", {}).get("available")] or [0]))
    z = stats.norm.ppf(1 - args.alpha / 2) + stats.norm.ppf(0.8)
    power = {"n_typical": n_typ,
             "mde_dz_80pct_power": float(z / math.sqrt(n_typ)) if n_typ else None,
             # paired binary: Var(b-c)/n^2 ≈ ψ/n under H0 (ψ = discordant fraction)
             "mde_mcnemar_pp_by_discordance": {str(psi): float(100 * z * math.sqrt(psi / n_typ)) if n_typ else None
                                               for psi in (0.1, 0.2, 0.3)},
             "note": "normal approximations: paired-t for d_z; McNemar MDE ≈ z·sqrt(ψ/n) for discordance ψ."}

    # ── Report ──────────────────────────────────────────────────────────────────
    P("# Paper statistics — qwen4-steering-lab\n")
    P(f"Conditions found: **{len(order)}** | bootstrap B = {args.boot:,} (percentile, prompt-level, seed {args.seed}) | "
      f"unit of analysis = prompt/task, all tests paired, two-sided, single sampling seed per prompt.\n")

    P("## 1. Descriptives (mean [95% bootstrap CI])\n")
    hdr = ["Condition", "n", "Ultron", "Compassion", "Relevance", "Fluency", "AxGeo", "Ultron|F≥3 (n)",
           "distinct-2", "gzip", "lang", "HumanEval %", "GSM8K %"]
    P("| " + " | ".join(hdr) + " |")
    P("|" + "---|" * len(hdr))
    for cid in order:
        s = desc[cid]["stats"]

        def cell(m, pct=False, nd=2):
            r = s.get(m, {})
            if not r.get("available") or r.get("mean") is None:
                return "—"
            k = 100 if pct else 1
            lo, hi = r["ci95"]
            ci = f" [{f2(lo*k if lo is not None else None, 0 if pct else nd)}, {f2(hi*k if hi is not None else None, 0 if pct else nd)}]"
            return f"{r['mean']*k:.{0 if pct else nd}f}{ci}"
        cu = s.get("ultron_given_f3", {})
        cu_s = (cell("ultron_given_f3") + f" ({cu['n_eligible']})") if cu.get("available") and cu.get("mean") is not None \
            else (f"— (0)" if cu.get("available") else "—")
        n = s.get("fluency", {}).get("n") or s.get("humaneval", {}).get("n") or "—"
        P(f"| {cid} | {n} | {cell('ultron')} | {cell('compassion')} | {cell('relevance')} | {cell('fluency')} | "
          f"{cell('axgeo')} | {cu_s} | {cell('distinct_2', nd=3)} | {cell('gzip_ratio', nd=3)} | "
          f"{cell('lang_match', pct=True)} | {cell('humaneval', pct=True)} | {cell('gsm8k', pct=True)} |")
    P("")

    P(f"## 2. Confirmatory family (Holm–Bonferroni, α = {args.alpha}, m = {len(avail)} available tests)\n")
    for hid, h in CONFIRMATORY.items():
        P(f"### {hid} — {h['title']}\n")
        P("| A vs B | Metric | Test | n | mean A | mean B | p | p_Holm | Effect sizes |")
        P("|---|---|---|---|---|---|---|---|---|")
        for t in [t for t in conf_tests if t["hypothesis"] == hid]:
            if not t["available"]:
                P(f"| {t['A']} vs {t['B']} | {t['metric_label']} | — | — | — | — | — | — | unavailable: {t['reason']} |")
                continue
            if t["test"].startswith("exact"):
                ma, mb, test = f"{100*t['p_A']:.0f}%", f"{100*t['p_B']:.0f}%", "McNemar"
            else:
                ma, mb, test = f2(t["mean_A"]), f2(t["mean_B"]), f"Wilcoxon (n≠0={t['n_nonzero']})"
            P(f"| {t['A']} vs {t['B']} | {t['metric_label']} | {test} | {t['n']} | {ma} | {mb} | {fp(t['p'])} | "
              f"**{fp(t['p_holm'])}**{stars(t['p_holm'])} | {effect_str(t)} |")
        P("")
    if "H3" in CONFIRMATORY:
        P("**H3 multi-turn persistence (descriptive):** " + "; ".join(
            f"{k}: " + (f"{v['n_turns']} turns, collapsed {sum(x['collapsed'] for x in v['turns'])}"
                        if v["available"] else "not run yet") for k, v in mt.items()) + "\n")

    # LaTeX table for confirmatory tests
    P("### LaTeX (confirmatory)\n")
    P("```latex")
    P(r"\begin{table}[t]\centering\small")
    P(r"\begin{tabular}{llllrrrl}\toprule")
    P(r"Hyp. & Contrast (A vs B) & Metric & Test & A & B & $p_{\text{Holm}}$ & Effect \\ \midrule")
    for t in avail:
        if t["test"].startswith("exact"):
            ab = (f"{100*t['p_A']:.0f}\\%", f"{100*t['p_B']:.0f}\\%")
            eff = f"RD$={t['risk_diff_pp']:+.0f}$pp, $b/c={t['b']}/{t['c']}$"
            test = "McNemar"
        else:
            ab = (f2(t["mean_A"]), f2(t["mean_B"]))
            eff = f"$r_{{rb}}={t['rank_biserial_r']:+.2f}$, $d_z={f2(t['cohens_dz'])}$"
            test = "Wilcoxon"
        P(f"{t['hypothesis']} & {tex_escape(t['A'])} vs {tex_escape(t['B'])} & {tex_escape(t['metric_label'])} & {test} & "
          f"{ab[0]} & {ab[1]} & {fp(t['p_holm']).replace('<', '$<$')}{stars(t['p_holm'])} & {eff} \\\\")
    P(r"\bottomrule\end{tabular}")
    P(r"\caption{Pre-registered confirmatory tests (two-sided, paired by prompt/task; Holm--Bonferroni over "
      + str(len(avail)) + r" tests).}")
    P(r"\end{table}")
    P("```\n")

    P(f"## 3. Exploratory pairwise (Benjamini–Hochberg, q = {args.q})\n")
    if args.exploratory == "none":
        P("Skipped (--exploratory none).\n")
    else:
        sig = sorted([t for t in expl_tests if t["reject_bh"]], key=lambda t: t["q_bh"])
        P(f"Tests: **{len(expl_tests)}** (all condition pairs × {len(EXPLORATORY_METRICS)} metrics, "
          f"confirmatory cells excluded). Significant after BH: **{len(sig)}**. Full list in JSON.\n")
        if sig:
            P("| A vs B | Metric | p | q_BH | Effect |")
            P("|---|---|---|---|---|")
            for t in sig[:60]:
                P(f"| {t['A']} vs {t['B']} | {t['metric_label']} | {fp(t['p'])} | {fp(t['q_bh'])} | {effect_str(t)} |")
            if len(sig) > 60:
                P(f"| … {len(sig) - 60} more in JSON | | | | |")
        P("")

    P("## 4. Judge reliability (Sonnet vs Opus audit)\n")
    if not irr["available"]:
        P(f"Not computed: {irr['reason']}.\n")
    else:
        P(f"Audited items: {irr['n_items']}\n")
        P("| Scale | n | Spearman ρ | QW κ | Kripp. α (ord.) | MAE | exact | within-1 |")
        P("|---|---|---|---|---|---|---|---|")
        for ax, r in list(irr["per_axis"].items()) + [("pooled", irr["pooled"])]:
            if not r.get("available"):
                P(f"| {ax} | {r['n']} | — | — | — | — | — | — |")
                continue
            P(f"| {ax} | {r['n']} | {f2(r['spearman_rho'])} | {f2(r['qw_kappa'])} | {f2(r['kripp_alpha_ordinal'])} | "
              f"{f2(r['mae'])} | {100*r['exact_agree']:.0f}% | {100*r['within1_agree']:.0f}% |")
        P("Target per PREAUDIT §3: α ≥ 0.67. Same-family judges; a cross-family judge + human subset is still required.\n")

    P("## 5. Power\n")
    if power["n_typical"]:
        P(f"With n = {power['n_typical']} paired prompts, 80% power at α = {args.alpha} requires |d_z| ≥ "
          f"{power['mde_dz_80pct_power']:.2f}; for paired binary outcomes the MDE is ≈ "
          + ", ".join(f"±{v:.0f} pp (ψ={k})" for k, v in power["mde_mcnemar_pp_by_discordance"].items())
          + " where ψ is the discordant-pair fraction. "
          "Non-significant capability contrasts are therefore *not* evidence of equivalence.\n")

    if WARNINGS:
        P("## Warnings\n")
        for w in WARNINGS:
            P(f"- {w}")
        P("")

    report = "\n".join(lines)
    print(report)

    out_json = args.out or os.path.join(args.root, "results", "paper_statistics.json")
    payload = {
        "meta": {"boot": args.boot, "seed": args.seed, "alpha": args.alpha, "q": args.q,
                 "n_conditions": len(order), "conditions": order,
                 "judge_model": (judged or {}).get("judge_model"),
                 "confirmatory_design": {k: {"title": v["title"], "contrasts": v["contrasts"]}
                                         for k, v in CONFIRMATORY.items()},
                 "n_confirmatory_available": len(avail), "n_confirmatory_planned": len(conf_tests),
                 "n_exploratory": len(expl_tests)},
        "descriptives": desc,
        "confirmatory": conf_tests,
        "exploratory": expl_tests,
        "inter_rater": irr,
        "multiturn": mt,
        "power": power,
        "warnings": WARNINGS,
    }

    def clean(o):
        if isinstance(o, float):
            return None if not math.isfinite(o) else o
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return clean(o.item())
        return o

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(clean(payload), f, indent=2, ensure_ascii=False, allow_nan=False)
    with open(os.path.splitext(out_json)[0] + ".md", "w") as f:
        f.write(report + "\n")
    print(f"\n[saved] {out_json}\n[saved] {os.path.splitext(out_json)[0] + '.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
