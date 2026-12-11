#!/usr/bin/env python
"""Figure 2: weight-level mechanism of the HC4 streams + natural trait angular gap (E1).
Every number comes from results/e1/qwen4_hc_weights.json and results/e1/e1_rigorous_stats.json,
except the LM-head constant below (read from GGUF)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
W = json.load(open(ROOT / "results/e1/qwen4_hc_weights.json"))
R = json.load(open(ROOT / "results/e1/e1_rigorous_stats.json"))

# Verified main LM-head read gain: GGUF output_hc_norm.weight, per-stream RMS (s0..s3).
OUTPUT_HC_NORM_RMS = [4.3319, 2.3193, 3.3214, 4.3357]

STREAM_COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # Okabe-Ito, identical to Figure 1

LAY = W["layers"]
assert [l["layer"] for l in LAY] == list(range(40))
FFN = np.array([l["ffn_norm_rms"] for l in LAY])                      # (40,4)
ATTN_INJ0 = np.array(LAY[0]["attn_inject_row_l2"])
FFN_RMS0 = FFN[0]
MTP = np.array([row[0] for row in W["head_norms"]["blk.40.nextn.hc_head_norm.weight"]])  # RMS (col 0)
ANG = np.array(R["natural_pos_neg_angle_deg_all"])                    # (39,4)
ANG_MEAN = np.array(R["natural_pos_neg_angle_deg_L16_32_mean"])
PERM = R["paired_permutation_null_1000"]
CONS, OWN = R["eq9_uncentered_cons_layers"], R["eq9_uncentered_own_layers"]
assert np.allclose(ANG[16:33].mean(0), ANG_MEAN, atol=1e-2)
z28 = [PERM["L28"][f"s{s}"]["z_score"] for s in range(4)]
p28 = {PERM["L28"][f"s{s}"]["p_perm"] for s in range(4)}
assert p28 == {0.001}

late = FFN[26:40]
s3_top = int((late.argmax(1) == 3).sum())
s1_late_mean, s3_late_mean = late[:, 1].mean(), late[:, 3].mean()

THEMES = {
    "light": dict(bg="white", fg="#1a1a1a", grid="#d9d9d9", sub="#555555", band="#f0c040", band_a=0.16, box="white"),
    "dark": dict(bg="#0b0f17", fg="#f2f2f2", grid="#2b3340", sub="#b8c0cc", band="#ffd34d", band_a=0.14, box="#151b27"),
}


def draw(theme, stem, formats):
    T = THEMES[theme]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "axes.labelsize": 11, "axes.titlesize": 12, "figure.facecolor": T["bg"], "axes.facecolor": T["bg"],
        "savefig.facecolor": T["bg"], "text.color": T["fg"], "axes.labelcolor": T["fg"],
        "xtick.color": T["fg"], "ytick.color": T["fg"], "axes.edgecolor": T["fg"],
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
    })
    box = dict(boxstyle="round,pad=0.3", fc=T["box"], ec=T["grid"], lw=0.8)
    fig = plt.figure(figsize=(14, 12))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.05, 1, 1.05], left=0.07, right=0.97, top=0.87, bottom=0.06,
                             hspace=0.42)
    fig.suptitle("Figure 2 | Hyper-connection weight mechanism and the natural trait angular gap (E1)",
                 x=0.07, ha="left", fontsize=15, fontweight="bold", y=0.99)

    # ---------- Panel A: 4 mini bar charts, each with its own y scale ----------
    inner = outer[0].subgridspec(1, 4, wspace=0.38)
    specs = [
        ("L00 Attn write gate", "hc_attn_down_inject row L2", ATTN_INJ0),
        ("L00 FFN read gain", "hc_ffn_norm RMS", FFN_RMS0),
        ("Main LM-head read gain", "output_hc_norm RMS (GGUF)", np.array(OUTPUT_HC_NORM_RMS)),
        ("MTP-head read gain", "nextn.hc_head_norm RMS", MTP),
    ]
    notes = [
        f"s3 is {ATTN_INJ0[:3].min()/ATTN_INJ0[3]:.1f}–{ATTN_INJ0[:3].max()/ATTN_INJ0[3]:.1f}× smaller\nthan s0–s2 "
        f"({ATTN_INJ0[:3].min():.2f}–{ATTN_INJ0[:3].max():.2f} vs {ATTN_INJ0[3]:.3f})",
        f"s3 is {FFN_RMS0[3]/FFN_RMS0[:3].max():.1f}–{FFN_RMS0[3]/FFN_RMS0[:3].min():.1f}× larger\nthan s0–s2 "
        f"({FFN_RMS0[:3].min():.2f}–{FFN_RMS0[:3].max():.2f} vs {FFN_RMS0[3]:.2f})",
        f"s3 {OUTPUT_HC_NORM_RMS[3]:.2f} vs s1 {OUTPUT_HC_NORM_RMS[1]:.2f}\n({OUTPUT_HC_NORM_RMS[3]/OUTPUT_HC_NORM_RMS[1]:.2f}×)",
        f"s3 {MTP[3]:.2f} vs s1 {MTP[1]:.2f}\n({MTP[3]/MTP[1]:.2f}×)",
    ]
    axes_a = []
    for k, (title, sub, vals) in enumerate(specs):
        ax = fig.add_subplot(inner[0, k]); axes_a.append(ax)
        bars = ax.bar(range(4), vals, color=STREAM_COL, width=0.72, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + vals.max() * 0.02, f"{v:.3g}" if v >= 1 else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, vals.max() * 1.62)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"s{i}" for i in range(4)])
        for t, c in zip(ax.get_xticklabels(), STREAM_COL):
            t.set_color(c); t.set_fontweight("bold")
        ax.grid(axis="y", color=T["grid"], lw=0.6, zorder=0)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=18)
        ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=T["sub"])
        ax.text(0.5, 0.97, notes[k], transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
                color=STREAM_COL[3], fontweight="bold")
    axes_a[0].set_ylabel("value (own scale per panel)")
    fig.text(0.07, 0.93, "A  Weight-level stream specialization at the model boundaries (exact GGUF weights)",
             fontsize=12, fontweight="bold", ha="left", va="bottom")

    # ---------- Panel B ----------
    ax = fig.add_subplot(outer[1])
    layers = np.arange(40)
    ax.axvspan(25.5, 39.5, color=T["band"], alpha=T["band_a"], lw=0, zorder=0)
    for s in range(4):
        ax.plot(layers, FFN[:, s], color=STREAM_COL[s], lw=3.0 if s in (1, 3) else 1.8, marker="o", ms=3,
                label=f"Stream {s}", zorder=3)
    ax.set_xlim(-0.8, 39.8); ax.set_xticks(layers[::2]); ax.set_xticklabels([f"L{i:02d}" for i in layers[::2]], fontsize=8)
    ax.set_ylabel("hc_ffn_norm RMS (read gain)")
    ax.grid(axis="y", color=T["grid"], lw=0.6)
    ax.set_title("B  Layer-by-layer FFN read-gain trajectory", loc="left", fontweight="bold", pad=8)
    ax.set_ylim(0, 3.35)
    ax.annotate(f"L26–L39 (synthesis): s3 is the top stream in {s3_top}/14 layers;\n"
                f"mean read gain s3 {s3_late_mean:.2f} vs s1 {s1_late_mean:.2f}",
                xy=(31, FFN[31, 3]), xytext=(25.5, 3.0), fontsize=9, fontweight="bold",
                color=STREAM_COL[3], ha="center", va="center", bbox=box,
                arrowprops=dict(arrowstyle="->", color=STREAM_COL[3], lw=1.2))
    ax.annotate(f"L39 output layer: s3 {FFN[39,3]:.2f} (max) vs s1 {FFN[39,1]:.2f} (min)", xy=(39, FFN[39, 1]),
                xytext=(38.6, FFN[39, 1] - 0.55), fontsize=8.5, fontweight="bold", color=STREAM_COL[1],
                ha="right", va="top", bbox=box)
    ax.annotate(f"L00: s3 {FFN[0,3]:.2f} vs s0–s2 {FFN[0,:3].min():.2f}–{FFN[0,:3].max():.2f}", xy=(0, FFN[0, 3]),
                xytext=(2.2, FFN[0, 3] + 0.3), fontsize=8.5, color=STREAM_COL[3], fontweight="bold", va="center", bbox=box)
    ax.legend(ncol=4, loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 1.0))

    # ---------- Panel C ----------
    innerC = outer[2].subgridspec(1, 2, width_ratios=[3.3, 1], wspace=0.14)
    ax = fig.add_subplot(innerC[0, 0])
    nl = ANG.shape[0]; ll = np.arange(nl)
    ax.axvspan(own_lo := OWN[0] - 0.5, nl - 0.5, color=T["band"], alpha=T["band_a"], lw=0, zorder=0)
    ax.axvline(CONS[0] - 0.5, color=T["fg"], lw=1.2, ls="--", zorder=1)
    ax.axvline(OWN[0] - 0.5, color=T["fg"], lw=1.2, ls=":", zorder=1)
    for s in range(4):
        ax.plot(ll, ANG[:, s], color=STREAM_COL[s], lw=3.0 if s == 3 else 1.8, marker="o", ms=3,
                label=f"Stream {s}", zorder=3)
        ax.hlines(ANG_MEAN[s], 16, 32, color=STREAM_COL[s], lw=1.2, ls="--", zorder=2)
    ax.set_xlim(-0.8, nl - 0.2); ax.set_xticks(ll[::2]); ax.set_xticklabels([f"L{i:02d}" for i in ll[::2]], fontsize=8)
    ax.set_ylim(0, 56)
    ax.set_xlabel("Layer"); ax.set_ylabel(r"angle($\mu_{pos},\mu_{neg}$)  [deg]")
    ax.grid(axis="y", color=T["grid"], lw=0.6)
    ax.set_title("C  Natural trait angular gap per stream (pos vs neg class means)", loc="left", fontweight="bold", pad=8)
    ymax = ax.get_ylim()[1]
    ax.text(nl - 0.6, ymax * 0.99, f"-- Eq. 9 consensus selection: L{CONS[0]:02d}..L{CONS[-1]}", fontsize=8.5, va="top", ha="right")
    ax.text(nl - 0.6, ymax * 0.925, f"··· Eq. 9 own-dir selection: L{OWN[0]:02d}..L{OWN[-1]} (shaded)", fontsize=8.5, va="top", ha="right")
    ax.text(16.2, ANG_MEAN[3] + 3.5, f"s3 L16–32 mean {ANG_MEAN[3]:.1f}°", fontsize=9, fontweight="bold",
            color=STREAM_COL[3], va="bottom", ha="left", bbox=box)
    ax.legend(ncol=2, loc="upper left", fontsize=8.5, bbox_to_anchor=(0.0, 1.0))
    # inset: permutation null
    ins = fig.add_subplot(innerC[0, 1])
    ins.set_facecolor(T["bg"])
    for s in range(4):
        d = PERM["L28"][f"s{s}"]
        ins.bar(s, d["obs_snr"], color=STREAM_COL[s], width=0.7, zorder=3)
        ins.plot([s - 0.35, s + 0.35], [d["null_p95_snr"]] * 2, color=T["fg"], lw=1.4, zorder=4)
        ins.text(s, d["obs_snr"] + 0.015, f"z={d['z_score']:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ins.set_xticks(range(4)); ins.set_xticklabels([f"s{i}" for i in range(4)], fontsize=8)
    for t, c in zip(ins.get_xticklabels(), STREAM_COL):
        t.set_color(c); t.set_fontweight("bold")
    ins.set_ylim(0, max(PERM["L28"][f"s{s}"]["obs_snr"] for s in range(4)) * 1.3)
    ins.tick_params(labelsize=7.5); ins.set_ylabel("SNR", fontsize=8)
    ins.set_title(f"C inset: 1000-perm paired sign-flip null (L28)\nz = {min(z28):.1f}–{max(z28):.1f}, p = {sorted(p28)[0]}\n"
                  "bar = observed SNR, line = null p95", fontsize=8, pad=6)
    for sp in ("top", "right"): ins.spines[sp].set_visible(False)
    ins.grid(axis="y", color=T["grid"], lw=0.5)
    fig.text(0.97, 0.012, f"Lexical BoW 5-fold AUC floor = {R['bow_lexical_5fold_auc']} (vocab {R['bow_vocab_size']}); "
             f"Eq. 8 consensus layer = L{R['consensus_layer_eq8']}", ha="right", fontsize=8.5, color=T["sub"])

    for fmt in formats:
        fig.savefig(OUT / f"{stem}.{fmt}", dpi=300 if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)


draw("light", "fig2_hc_mechanism", ["png", "pdf"])
draw("dark", "fig2_hc_mechanism_dark", ["png"])
print("ok", s3_top, z28)
