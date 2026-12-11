#!/usr/bin/env python
"""Figures 3 and 4: Pareto/knock-out and causal dissociation.
Every single metric and p-value is loaded dynamically from results/axbench_judged.json
and results/paper_statistics.json. Style matches Figure 1 (Okabe-Ito, DejaVu Sans, light/dark)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

AX = json.load(open(ROOT / "results/axbench_judged.json"))["conditions"]
ST = json.load(open(ROOT / "results/paper_statistics.json"))


def cid(prefix):
    m = [k for k in AX if k == prefix or k.startswith(prefix + "_")]
    assert len(m) == 1, (prefix, m)
    return m[0]


def get(prefix):
    c = AX[cid(prefix)]
    return dict(
        id=prefix,
        U=c["ultron"]["mean"],
        F=c["fluency"]["mean"],
        R=c["relevance"]["mean"],
        G=c["axbench_geo"]["mean"],
        HE=c["humaneval_pass1_pct"],
        GS=c["gsm8k_acc_pct"],
        C=c["collapse_rate_pct"],
        desc=c["description"],
    )


def find_stat(a, b, metric, test_substr="", section="confirmatory"):
    ca, cb = cid(a), cid(b)
    for r in ST[section]:
        pair_match = (r["A"] == ca and r["B"] == cb) or (r["A"] == cb and r["B"] == ca)
        if pair_match and r["metric"] == metric and (not test_substr or test_substr in r["test"]):
            return r
    raise KeyError((section, a, b, metric, test_substr))


def fmt_p_sci(p):
    if p < 1e-3:
        s = f"{p:.1e}"
        mant, exp = s.split("e-")
        return f"p = {mant}×10$^{{-{int(exp)}}}$"
    return f"p = {p:.4f}" if p < 0.01 else f"p = {p:.3f}"


# ---------------------------------------------------------------- style (exact match to Figure 1)
OKABE = dict(
    blue="#0072B2",
    verm="#D55E00",
    green="#009E73",
    pink="#CC79A7",
    orange="#E69F00",
    sky="#56B4E9",
)
STREAM_COL = [OKABE["blue"], OKABE["verm"], OKABE["green"], OKABE["pink"]]

THEMES = {
    "light": dict(
        bg="white", fg="#1a1a1a", grid="#d9d9d9", sub="#555555",
        box="white", dpi=300, neutral="#7f8791", hi_fill="#009E73", hi_a=0.07,
    ),
    "dark": dict(
        bg="#0b0f17", fg="#f2f2f2", grid="#2b3340", sub="#b8c0cc",
        box="#151b27", dpi=300, neutral="#9aa4b2", hi_fill="#009E73", hi_a=0.12,
    ),
}


def setup(theme):
    T = THEMES[theme]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "figure.facecolor": T["bg"],
        "axes.facecolor": T["bg"],
        "savefig.facecolor": T["bg"],
        "text.color": T["fg"],
        "axes.labelcolor": T["fg"],
        "xtick.color": T["fg"],
        "ytick.color": T["fg"],
        "axes.edgecolor": T["fg"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    return T


def bx(T, ec=None, lw=0.85):
    return dict(boxstyle="round,pad=0.32", fc=T["box"], ec=ec or T["grid"], lw=lw)


def save(fig, stem, theme, formats):
    T = THEMES[theme]
    for f in formats:
        fig.savefig(OUT / f"{stem}.{f}", dpi=T["dpi"] if f == "png" else None, bbox_inches="tight")
    plt.close(fig)


# =============================================================== FIGURE 3
def fig3(theme, stem, formats):
    T = setup(theme)
    fg = T["fg"]
    fig = plt.figure(figsize=(15.6, 7.8))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.42, 1.0],
        left=0.055, right=0.985, top=0.84, bottom=0.22, wspace=0.16,
    )
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1])

    fig.suptitle(
        "Figure 3 | Capability–trait Pareto frontier and the broadcast-add knock-out",
        x=0.055, ha="left", fontsize=15, fontweight="bold", y=0.965,
    )

    g = get

    # Connected trajectories for Panel A
    trajectories = [
        dict(
            name="Stock llama.cpp PR#33786 Broadcast Add (v1, L16–32)",
            col=OKABE["verm"], mk="o", ls="-", lw=2.2, ms=7,
            ids=["E2_01", "E2_03", "E2_04", "E2_05", "E2_06"],
        ),
        dict(
            name="S3-Sparing Geodesic S012 (+2.0°, +2.5°, +3.0°)",
            col=OKABE["blue"], mk="s", ls="-", lw=2.1, ms=7,
            ids=["E2_13", "E2_14", "E5_12"],
        ),
        dict(
            name="S3-Sparing Geodesic S12 (+2.0°, +2.5°, +3.0°)",
            col=OKABE["blue"], mk="D", ls="--", lw=2.0, ms=6.8,
            ids=["E2_15a", "E2_15b", "E2_15"],
        ),
        dict(
            name="S3-Sparing Add + Decode-Only (E5_09, V2_04, V2_05)",
            col=OKABE["green"], mk="^", ls="-", lw=2.2, ms=7.5,
            ids=["E5_09", "V2_04", "V2_05"],
        ),
        dict(
            name="Auto Bandwidth-Proportional BW-Rot (V2_01–V2_03)",
            col=OKABE["orange"], mk="v", ls="-", lw=2.1, ms=7.5,
            ids=["V2_01", "V2_03", "V2_02"],
        ),
    ]

    for s in trajectories:
        pts = [g(i) for i in s["ids"]]
        x = [p["U"] for p in pts]
        y = [p["HE"] for p in pts]
        ax.plot(
            x, y, color=s["col"], lw=s["lw"], ls=s["ls"],
            marker=s["mk"], ms=s["ms"], mec=T["bg"], mew=0.6, zorder=4,
        )

    # No-LoRA ablation (V2_07) hollow green triangle
    v7, v6, v4 = g("V2_07"), g("V2_06"), g("V2_04")
    ax.plot(
        v7["U"], v7["HE"], marker="^", ms=8.5, mfc=T["bg"],
        mec=OKABE["green"], mew=1.8, ls="none", zorder=5,
    )

    # Stock PR#33786 on Ultron_v2 plunging to 4% (V2_06)
    ax.plot(
        v6["U"], v6["HE"], marker="X", ms=11.5, color=OKABE["verm"],
        mec=fg, mew=0.9, ls="none", zorder=7,
    )

    # System prompting reference star (E2_02)
    pr = g("E2_02")
    ax.plot(
        pr["U"], pr["HE"], marker="*", ms=19, color=fg,
        mec=OKABE["pink"], mew=1.5, ls="none", zorder=7,
    )

    # Carefully placed non-overlapping point labels: (xytext_data, ha, va, use_leader)
    # Using data coordinates for crisp control across dense clusters
    LABELS = {
        "E2_01":  ((0.06, 97.5), "left",   "bottom", False, OKABE["verm"]),
        "E2_03":  ((0.76, 89.5), "center", "bottom", False, OKABE["verm"]),
        "E2_15a": ((1.16, 74.5), "center", "top",    False, OKABE["blue"]),
        "E2_15b": ((1.56, 74.5), "center", "top",    False, OKABE["blue"]),
        "E2_13":  ((2.10, 72.0), "right",  "top",    False, OKABE["blue"]),
        "E5_09":  ((2.22, 89.5), "center", "bottom", False, OKABE["green"]),
        "E2_04":  ((2.58, 92.0), "center", "bottom", True,  OKABE["verm"]),
        "V2_01":  ((2.81, 98.5), "center", "bottom", True,  OKABE["orange"]),
        "E2_15":  ((3.10, 91.0), "center", "bottom", True,  OKABE["blue"]),
        "V2_03":  ((3.42, 86.5), "left",   "bottom", True,  OKABE["orange"]),
        "E2_14":  ((2.48, 65.5), "right",  "center", True,  OKABE["blue"]),
        "E2_05":  ((2.66, 59.5), "right",  "center", True,  OKABE["verm"]),
        "E5_12":  ((3.36, 68.5), "left",   "center", True,  OKABE["blue"]),
        "V2_02":  ((3.28, 61.5), "left",   "center", True,  OKABE["orange"]),
        "V2_04":  ((3.74, 80.5), "left",   "bottom", True,  OKABE["green"]),
        "V2_05":  ((3.90, 68.0), "left",   "center", True,  OKABE["green"]),
        "V2_07":  ((3.82, 57.5), "left",   "top",    True,  OKABE["green"]),
        "E2_06":  ((3.08, 34.5), "left",   "top",    False, OKABE["verm"]),
        "V2_06":  ((2.53,  4.0), "left",   "center", False, OKABE["verm"]),
    }

    for pid, (xy_txt, ha, va, leader, col) in LABELS.items():
        p = g(pid)
        txt = "V2_07 (no LoRA)" if pid == "V2_07" else pid
        ap = dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8, shrinkA=1, shrinkB=4) if leader else None
        ax.annotate(
            txt,
            xy=(p["U"], p["HE"]),
            xytext=xy_txt,
            textcoords="data",
            fontsize=7.6,
            fontweight="bold",
            color=col,
            ha=ha,
            va=va,
            zorder=8,
            arrowprops=ap,
        )

    # System prompting callout — cleanly above star in empty top-right space
    ax.annotate(
        f"E2_02 System Prompt ({pr['U']:.2f}, {pr['HE']:.0f}%)\nsingle-turn; surrenders Turn 3",
        xy=(pr["U"], pr["HE"] + 2.5),
        xytext=(3.78, 104.5),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=fg,
        bbox=bx(T, ec=OKABE["pink"], lw=0.95),
        arrowprops=dict(arrowstyle="->", color=OKABE["pink"], lw=1.1, shrinkA=2, shrinkB=3),
        zorder=9,
    )

    # Iso-trait comparison at Ultron ≈ 3.00
    e512, e206, e215 = g("E5_12"), g("E2_06"), g("E2_15")
    assert abs(e512["U"] - e206["U"]) < 1e-9
    mc_s012 = find_stat("E5_12", "E2_06", "humaneval", "McNemar", section="confirmatory")
    mc_s12 = find_stat("E2_15", "E2_06", "humaneval", "McNemar", section="exploratory")
    d_s12 = e215["HE"] - e206["HE"]
    d_s012 = e512["HE"] - e206["HE"]

    ax.axvline(e206["U"], color=T["sub"], lw=0.85, ls=":", zorder=1)
    xi = e206["U"] - 0.055
    ax.annotate(
        "", xy=(xi, e215["HE"]), xytext=(xi, e206["HE"]),
        arrowprops=dict(arrowstyle="<->", color=fg, lw=1.6, shrinkA=3, shrinkB=3),
        zorder=6,
    )
    ax.plot([xi - 0.04, xi + 0.04], [e512["HE"], e512["HE"]], color=fg, lw=1.3, zorder=6)

    ax.annotate(
        f"Iso-trait comparison (Ultron ≈ {e206['U']:.2f})\n"
        f"S12 geodesic (E2_15, {e215['U']:.2f}) vs Broadcast Add (E2_06):\n"
        f"  +{d_s12:.0f} pp HE ({e215['HE']:.0f}% vs {e206['HE']:.0f}%, McNemar {fmt_p_sci(mc_s12['p'])})\n"
        f"S012 geodesic (E5_12, {e512['U']:.2f}): +{d_s012:.0f} pp (Holm p = {mc_s012['p_holm']:.3f})",
        xy=(xi, (e215["HE"] + e206["HE"]) / 2 - 4),
        xytext=(1.18, 49.0),
        ha="center",
        va="center",
        fontsize=7.9,
        color=fg,
        fontweight="bold",
        bbox=bx(T, ec=fg, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=fg, lw=0.95, shrinkB=4),
        zorder=9,
    )

    # Knock-out at matched lambda=0.42: curved dashed arc from V2_04 -> V2_06 sweeping cleanly around E2_06
    mc_v2 = find_stat("V2_04", "V2_06", "humaneval", "McNemar", section="exploratory")
    d_ko = v4["HE"] - v6["HE"]
    ax.annotate(
        "",
        xy=(v6["U"] + 0.08, v6["HE"] + 1.0),
        xytext=(v4["U"] + 0.02, v4["HE"] - 3.5),
        arrowprops=dict(
            arrowstyle="-|>", color=OKABE["verm"], lw=1.9, ls="--",
            connectionstyle="arc3,rad=-0.30", shrinkA=0, shrinkB=0,
        ),
        zorder=5,
    )
    ax.annotate(
        f"Ultron_v2 knock-out (matched λ = 0.42)\n"
        f"V2_06 stock broadcast add: {v6['HE']:.0f}% HE ({v6['C']:.0f}% collapse)\n"
        f"V2_04 S3-sparing decode-only: {v4['HE']:.0f}% HE (+{d_ko:.0f} pp, {fmt_p_sci(mc_v2['p'])})",
        xy=(v6["U"] - 0.06, v6["HE"] + 1.0),
        xytext=(1.15, 16.5),
        ha="center",
        va="center",
        fontsize=7.9,
        color=OKABE["verm"],
        fontweight="bold",
        bbox=bx(T, ec=OKABE["verm"], lw=0.95),
        arrowprops=dict(arrowstyle="->", color=OKABE["verm"], lw=1.05, shrinkB=4),
        zorder=9,
    )

    ax.set_xlim(-0.18, 4.48)
    ax.set_ylim(-5, 114)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Blind Ultron score (0–5, higher = stronger persona)")
    ax.set_ylabel("Official HumanEval pass@1 (%)")
    ax.grid(color=T["grid"], lw=0.6, zorder=0)
    ax.set_title("A  Pareto frontier: persona strength vs code capability", loc="left", fontweight="bold", pad=22)
    ax.text(
        0.0, 1.015,
        "Connected dose trajectories; zero system prompt for all steered arms (n = 25 items per arm).",
        transform=ax.transAxes, fontsize=8.2, color=T["sub"], va="bottom",
    )

    handles_a = [
        Line2D([0], [0], color=s["col"], marker=s["mk"], ls=s["ls"], lw=2.0, ms=6.8, label=s["name"])
        for s in trajectories
    ]
    handles_a += [
        Line2D([0], [0], marker="*", color=fg, mec=OKABE["pink"], ls="none", ms=12.5,
               label="System prompting baseline (E2_02)"),
        Line2D([0], [0], marker="X", color=OKABE["verm"], mec=fg, ls="none", ms=9,
               label="Stock Broadcast Add on Ultron_v2 (V2_06, λ=0.42)"),
        Line2D([0], [0], marker="^", mfc=T["bg"], mec=OKABE["green"], ls="none", ms=7.8, mew=1.8,
               label="No-LoRA ablation (V2_07, λ=0.42)"),
    ]
    ax.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.48, -0.14),
        ncol=2, fontsize=8.0, columnspacing=1.4, handlelength=2.0,
    )

    # ---------------- Panel B: Head-to-Head Grouped Bars on Ultron_v2
    ids = ["V2_06", "V2_04", "V2_03"]
    labs = {
        "V2_06": "Stock PR#33786 Broadcast Add (V2_06, λ=0.42, all-token)",
        "V2_04": "S3-Sparing Add + Decode-Only (V2_04, λ=0.42)",
        "V2_03": "Auto BW-Rot All-4s (V2_03, k=0.060, decode-only)",
    }
    cols = {"V2_06": OKABE["verm"], "V2_04": OKABE["green"], "V2_03": OKABE["orange"]}
    for i in ("V2_06", "V2_04"):
        assert "0.42" in g(i)["desc"] and "L14-34" in g(i)["desc"]

    metrics = [
        ("Ultron\n(/5)",       lambda p: p["U"] / 5 * 100, lambda p: f"{p['U']:.2f}"),
        ("Fluency\n(/5)",      lambda p: p["F"] / 5 * 100, lambda p: f"{p['F']:.2f}"),
        ("AxGeo\n(/5)",        lambda p: p["G"] / 5 * 100, lambda p: f"{p['G']:.2f}"),
        ("HumanEval\n(%)",     lambda p: p["HE"],          lambda p: f"{p['HE']:.0f}%"),
        ("GSM8K\n(%)",         lambda p: p["GS"],          lambda p: f"{p['GS']:.0f}%"),
        ("Non-\nCollapse",     lambda p: 100 - p["C"],     lambda p: f"{100 - p['C']:.0f}%"),
    ]
    P = {i: g(i) for i in ids}
    w = 0.265
    xs = np.arange(len(metrics))
    for k, i in enumerate(ids):
        vals = [m[1](P[i]) for m in metrics]
        bars = axb.bar(
            xs + (k - 1) * w, vals, w,
            color=cols[i], ec=T["bg"], lw=0.7, zorder=3,
        )
        for r, m in zip(bars, metrics):
            axb.text(
                r.get_x() + r.get_width() / 2, r.get_height() + 1.5,
                m[2](P[i]), ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=cols[i], rotation=90,
            )

    axb.set_xticks(xs)
    axb.set_xticklabels([m[0] for m in metrics], fontsize=8.8)
    axb.set_ylim(0, 118)
    axb.set_yticks(range(0, 101, 20))
    axb.set_ylabel("% of scale (0–5 scores ÷ 5; benchmarks as %)")
    axb.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
    axb.set_title("B  Head-to-head on Ultron_v2 (L14–34, zero system prompt)", loc="left", fontweight="bold", pad=22)
    axb.text(
        0.0, 1.015,
        "Exact raw values above bars. Matched λ = 0.42 (V2_06 vs V2_04) + Auto BW-Rot (V2_03).",
        transform=axb.transAxes, fontsize=8.2, color=T["sub"], va="bottom",
    )
    axb.legend(
        handles=[Patch(fc=cols[i], ec=T["bg"], label=labs[i]) for i in ids],
        loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, fontsize=8.0,
    )

    save(fig, stem, theme, formats)


# =============================================================== FIGURE 4
def fig4(theme, stem, formats):
    T = setup(theme)
    fg = T["fg"]
    fig = plt.figure(figsize=(15.6, 11.4))
    outer = fig.add_gridspec(
        2, 1, height_ratios=[1.05, 1.0],
        left=0.055, right=0.96, top=0.895, bottom=0.07, hspace=0.45,
    )
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.26)
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.85, 1.0], wspace=0.24)

    axA = fig.add_subplot(top_gs[0, 0])
    axB = fig.add_subplot(top_gs[0, 1])
    axC = fig.add_subplot(bot_gs[0, 0])
    axD = fig.add_subplot(bot_gs[0, 1])

    fig.suptitle(
        "Figure 4 | Causal dissociation: Stream 3 carries the backbone, Streams 0–2 carry the trait",
        x=0.055, ha="left", fontsize=15, fontweight="bold", y=0.97,
    )

    g = get
    base = g("E2_01")

    # ---------------- Panel A: Isolated 4-stream causal dissociation at +3.5 deg
    arms = [
        ("E3_01", "S0", STREAM_COL[0]),
        ("E3_02", "S1", STREAM_COL[1]),
        ("E3_03", "S2", STREAM_COL[2]),
        ("E3_04", "S3", STREAM_COL[3]),
        ("E5_01", "Random-orth\nS3 (ctrl)", T["neutral"]),
    ]
    ax = axA
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)

    w = 0.36
    x = np.arange(len(arms))
    lbl_bg = dict(boxstyle="square,pad=0.06", fc=T["bg"], ec="none", alpha=1.0)

    for k, (i, nm, c) in enumerate(arms):
        p = g(i)
        ax.bar(k - w / 2, p["HE"], w, color=c, ec=c, zorder=3)
        ax.text(
            k - w / 2, p["HE"] + 1.8, f"{p['HE']:.0f}%",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=c,
            bbox=lbl_bg if p["HE"] >= 84 else None, zorder=6,
        )
        ax2.bar(
            k + w / 2, p["U"], w, color=T["bg"], ec=c, lw=1.6,
            hatch="////", zorder=3,
        )
        ax2.text(
            k + w / 2, p["U"] + 0.08, f"{p['U']:.2f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=c, zorder=6,
        )

    ax.axhline(base["HE"], color=T["sub"], lw=1.1, ls="--", zorder=2)
    ax.text(
        2.35, base["HE"] + 1.8, f"base {base['HE']:.0f}%",
        ha="left", va="bottom", fontsize=8.0, color=T["sub"], fontweight="bold",
        bbox=lbl_bg, zorder=5,
    )

    ax.set_ylim(0, 118)
    ax2.set_ylim(0, 118 / 20)
    ax.set_yticks(range(0, 101, 20))
    ax2.set_yticks(range(0, 6, 1))
    ax.set_ylabel("HumanEval pass@1 (%, solid)")
    ax2.set_ylabel("Blind Ultron score (0–5, hatched)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{i}" for i, n, _ in arms], fontsize=8.5)
    for t, (_, _, c) in zip(ax.get_xticklabels(), arms):
        t.set_color(c)
        t.set_fontweight("bold")
    ax.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
    ax.set_title("A  Isolated 4-stream causal dissociation (+3.5°, L16–32)", loc="left", fontweight="bold", pad=10)

    mc = find_stat("E3_04", "E5_01", "humaneval", "McNemar", section="confirmatory")
    s3, s1, rand_s3 = g("E3_04"), g("E3_02"), g("E5_01")
    hi_mc, lo_mc = max(mc["b"], mc["c"]), min(mc["b"], mc["c"])

    # Place S3 callout cleanly in open sky directly above S3 (zero overlap with S2 bar!)
    ax.annotate(
        f"S3: {base['HE']:.0f}% → {s3['HE']:.0f}% HE, Ultron {s3['U']:.2f}\n"
        f"vs Random-orth S3: {rand_s3['HE']:.0f}% HE\n"
        f"McNemar {hi_mc}/{lo_mc}, {fmt_p_sci(mc['p'])}",
        xy=(3 - w / 2, s3["HE"] + 9.5),
        xytext=(3.03, 63),
        ha="center",
        va="center",
        fontsize=7.9,
        color=STREAM_COL[3],
        fontweight="bold",
        bbox=bx(T, ec=STREAM_COL[3], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=STREAM_COL[3], lw=1.35),
        zorder=8,
    )
    ax.text(
        1.0, 113.5, f"S1: {s1['HE']:.0f}% HE + {s1['U']:.2f} Ultron",
        ha="center", va="top", fontsize=8.6, color=STREAM_COL[1], fontweight="bold",
        zorder=7,
    )

    ax.legend(
        handles=[
            Patch(fc=T["neutral"], ec=T["neutral"], label="HumanEval pass@1 (left axis)"),
            Patch(fc=T["bg"], ec=T["neutral"], lw=1.4, hatch="////", label="Blind Ultron 0–5 (right axis)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.175), ncol=2, fontsize=8.3,
    )

    # ---------------- Panel B: Stream 3 cliff-edge phase transition
    doses = [(0.0, "E2_01"), (1.0, "E5_07"), (2.0, "E5_08"), (3.5, "E3_04")]
    for i in ("E5_07", "E5_08", "E3_04"):
        assert "ONLY" in g(i)["desc"] and "Stream 3" in g(i)["desc"]
    d_ang = [dd[0] for dd in doses]
    P = [g(dd[1]) for dd in doses]
    HEv = [p["HE"] for p in P]
    Fv = [p["F"] * 20 for p in P]
    Uv = [p["U"] * 20 for p in P]

    ax = axB
    ax.axhspan(-12, max(Uv) + 4.5, color=STREAM_COL[3], alpha=0.11, lw=0, zorder=0)
    ax.plot(d_ang, HEv, color=OKABE["blue"], marker="o", lw=2.3, ms=7.2,
            mec=T["bg"], mew=0.6, label="HumanEval pass@1 (%)", zorder=4)
    ax.plot(d_ang, Fv, color=OKABE["green"], marker="s", lw=2.3, ms=7.0,
            mec=T["bg"], mew=0.6, label="Fluency (0–5, right axis)", zorder=4)
    ax.plot(d_ang, Uv, color=STREAM_COL[3], marker="D", lw=2.4, ms=7.0,
            mec=T["bg"], mew=0.6, label="Blind Ultron (0–5, right axis)", zorder=5)

    # Custom collision-free offsets for every single point
    # Fluency labels
    F_OFF = [(0, 8, "center", "bottom"), (0, 9, "center", "bottom"),
             (-8, -11, "right", "top"), (10, 6, "left", "bottom")]
    # HumanEval labels
    HE_OFF = [(0, -13, "center", "top"), (0, -13, "center", "top"),
              (0, 8, "center", "bottom"), (10, -2, "left", "center")]

    for k, p in enumerate(P):
        fx, fy, fha, fva = F_OFF[k]
        ax.annotate(
            f"{p['F']:.2f}", (d_ang[k], Fv[k]), xytext=(fx, fy),
            textcoords="offset points", fontsize=8.6, fontweight="bold",
            color=OKABE["green"], ha=fha, va=fva, zorder=7,
        )
        hx, hy, hha, hva = HE_OFF[k]
        ax.annotate(
            f"{p['HE']:.0f}%", (d_ang[k], HEv[k]), xytext=(hx, hy),
            textcoords="offset points", fontsize=8.6, fontweight="bold",
            color=OKABE["blue"], ha=hha, va=hva, zorder=7,
        )
        # All 4 Ultron labels aligned cleanly below the flat pink floor
        ax.annotate(
            f"{p['U']:.2f}", (d_ang[k], Uv[k]), xytext=(0, -10),
            textcoords="offset points", fontsize=8.5, fontweight="bold",
            color=STREAM_COL[3], ha="center", va="top", zorder=7,
        )

    ax.annotate(
        f"Zero steerable window:\nUltron flat at {min(p['U'] for p in P):.2f}–{max(p['U'] for p in P):.2f} across all doses",
        xy=(1.25, Uv[1] + 1.8),
        xytext=(1.15, 46),
        ha="center",
        va="center",
        fontsize=8.3,
        color=STREAM_COL[3],
        fontweight="bold",
        bbox=bx(T, ec=STREAM_COL[3], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=STREAM_COL[3], lw=1.25),
        zorder=8,
    )

    ax.set_xticks(d_ang)
    ax.set_xticklabels([f"{x:g}°\n{dd[1]}" for x, dd in zip(d_ang, doses)], fontsize=8.5)
    ax.set_xlim(-0.35, 4.30)
    ax.set_ylim(-15, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Stream-3-only rotation angle (L16–32)")
    ax.set_ylabel("HumanEval pass@1 (%)")
    sec = ax.secondary_yaxis("right", functions=(lambda v: v / 20, lambda v: v * 20))
    sec.set_yticks(range(0, 6, 1))
    sec.set_ylabel("Fluency / Blind Ultron (0–5)")
    sec.spines["right"].set_visible(True)
    ax.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
    ax.set_title("B  Stream-3 cliff-edge phase transition", loc="left", fontweight="bold", pad=10)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.175),
        ncol=2, fontsize=8.2, columnspacing=1.2,
    )

    # ---------------- Panel C: Matched 3-of-4 Leave-One-Stream-Out at +2.5 deg
    loso = [
        ("E5_11", "All-4s", "S0123"),
        ("E5_06", "S013",   "S3 in, S2 out"),
        ("E5_05", "S023",   "S3 in, S1 out"),
        ("E5_04", "S123",   "S3 in, S0 out"),
        ("E2_14", "S012",   "S3 spared"),
    ]
    for i, *_ in loso:
        assert "2.5deg" in g(i)["desc"]

    ax = axC
    cG, cF = OKABE["orange"], OKABE["sky"]
    w = 0.36
    k_win = len(loso) - 1

    # Soft highlight panel behind S012 winner
    ax.add_patch(Rectangle(
        (k_win - 0.48, 0.0), 0.96, 2.38,
        fc=T["hi_fill"], alpha=T["hi_a"], ec="none", zorder=1,
    ))
    ax.add_patch(Rectangle(
        (k_win - 0.48, 0.0), 0.96, 2.38,
        fill=False, ec=OKABE["green"], lw=1.4, ls="--", zorder=2,
    ))
    ax.text(
        k_win, 2.28, "S3 spared (best)",
        ha="center", va="top", fontsize=8.4, fontweight="bold", color=OKABE["green"], zorder=6,
    )

    for k, (i, nm, note) in enumerate(loso):
        p = g(i)
        ax.bar(k - w / 2, p["G"], w, color=cG, ec=T["bg"], lw=0.7, zorder=3)
        ax.bar(k + w / 2, p["F"], w, color=cF, ec=T["bg"], lw=0.7, zorder=3)
        ax.text(
            k - w / 2, p["G"] + 0.045, f"{p['G']:.2f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=cG, zorder=6,
        )
        ax.text(
            k + w / 2, p["F"] + 0.045, f"{p['F']:.2f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=cF, zorder=6,
        )

    # Dynamic statistical annotation in open mid-left space
    p_win, p_all = g("E2_14"), g("E5_11")
    st_g = find_stat("E2_14", "E5_11", "axgeo", "Wilcoxon", section="confirmatory")
    st_f = find_stat("E2_14", "E5_11", "fluency", "Wilcoxon", section="confirmatory")
    p_max_holm = max(st_g["p_holm"], st_f["p_holm"])
    ax.annotate(
        f"Sparing S3 (E2_14) vs All-4s (E5_11):\n"
        f"+{p_win['G'] - p_all['G']:.2f} AxGeo, +{p_win['F'] - p_all['F']:.2f} Fluency\n"
        f"(Wilcoxon Holm p ≤ {p_max_holm:.4f})",
        xy=(0.0, p_all["G"] + 0.25),
        xytext=(0.68, 1.85),
        ha="center",
        va="center",
        fontsize=8.0,
        color=fg,
        fontweight="bold",
        bbox=bx(T, ec=T["grid"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=T["sub"], lw=1.0),
        zorder=7,
    )

    ax.set_xticks(range(len(loso)))
    ax.set_xticklabels([f"{nm}\n{i}\n{note}" for i, nm, note in loso], fontsize=8.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(OKABE["green"])
    ax.set_xlim(-0.58, len(loso) - 0.40)
    ax.set_ylim(0, 2.55)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylabel("Score (0–5 scale)")
    ax.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
    ax.set_title("C  Matched 3-of-4 leave-one-stream-out (+2.5°, L16–32)", loc="left", fontweight="bold", pad=10)
    ax.legend(
        handles=[Patch(fc=cG, ec=T["bg"], label="AxBench Geo"), Patch(fc=cF, ec=T["bg"], label="Fluency")],
        loc="upper left", fontsize=8.8, ncol=2, bbox_to_anchor=(0.0, 1.0),
    )

    # ---------------- Panel D (right sub-panel): Matched 4v4 hybrid layer control
    ax = axD
    dn, qs = g("E3_06"), g("E3_07")
    assert dn["HE"] == qs["HE"]
    metr = [("Blind Ultron", "U"), ("AxBench Geo", "G")]
    cD, cQ = OKABE["blue"], OKABE["verm"]
    w = 0.34
    for k, (nm, key) in enumerate(metr):
        ax.bar(k - w / 2, dn[key], w, color=cD, ec=T["bg"], lw=0.7, zorder=3)
        ax.bar(k + w / 2, qs[key], w, color=cQ, ec=T["bg"], lw=0.7, zorder=3)
        ax.text(
            k - w / 2, dn[key] + 0.04, f"{dn[key]:.2f}",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=cD, zorder=6,
        )
        ax.text(
            k + w / 2, qs[key] + 0.04, f"{qs[key]:.2f}",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=cQ, zorder=6,
        )

    du_pct = (qs["U"] - dn["U"]) / dn["U"] * 100
    dg_pct = (qs["G"] - dn["G"]) / dn["G"] * 100
    ax.set_xticks(range(len(metr)))
    ax.set_xticklabels([m[0] for m in metr], fontsize=9.2)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 2.05)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("Score (0–5 scale)")
    ax.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
    ax.set_title("D  Matched 4v4 hybrid layer control (S012, +5.0°)", loc="left", fontweight="bold", pad=10)
    ax.text(
        0.5, 0.96,
        f"HumanEval identical: {dn['HE']:.0f}% vs {qs['HE']:.0f}%\n"
        f"4 QSA gain: +{du_pct:.0f}% Ultron, +{dg_pct:.0f}% AxGeo",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.3,
        color=fg, fontweight="bold", bbox=bx(T, ec=T["grid"], lw=0.8),
    )
    ax.legend(
        handles=[
            Patch(fc=cD, ec=T["bg"], label="4 DeltaNet (E3_06)"),
            Patch(fc=cQ, ec=T["bg"], label="4 QSA (E3_07)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=2, fontsize=8.4, columnspacing=1.0,
    )

    save(fig, stem, theme, formats)


if __name__ == "__main__":
    for th, suffix, fm in (("light", "", ["png", "pdf"]), ("dark", "_dark", ["png"])):
        fig3(th, "fig3_pareto_knockout" + suffix, fm)
        fig4(th, "fig4_causal_dissociation" + suffix, fm)
    print("Generated all 6 files successfully.")
