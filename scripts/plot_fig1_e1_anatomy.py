#!/usr/bin/env python
"""Figure 1: anatomy of the 4 hyper-connection streams (E1). Every number comes from the JSON."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/e1/e1_anatomy_4x40.json"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

d = json.load(open(DATA))
L = d["layers"]
n = len(L)
layers = np.array([l["layer"] for l in L])
qsa = [l["layer"] for l in L if l["type"] != "DeltaNet"]
H = np.array([[s["act_norm"] for s in l["streams"]] for l in L])      # ||h||
SNR = np.array([[s["snr_ratio"] for s in l["streams"]] for l in L])   # ||d||/||h||
FISH = np.array([l["fisher_bc"] for l in L])
cos_mean = np.array([l["mean_inter_stream_cos"] for l in L])
PEAK = int(layers[FISH.argmax()])
C = np.array(L[PEAK]["cos_4x4"])
off = C[~np.eye(4, dtype=bool)]
ang = np.degrees(np.arccos(off))
ratio = H.max(1) / H.min(1)
snr_gap = SNR[:, :3].mean() / SNR[:, 3].mean()
snr_gap_peak = SNR[PEAK, :3].mean() / SNR[PEAK, 3]
fish_hi = layers[FISH >= 0.95 * FISH.max()]
s3_lo, s3_hi = H[14:36, 3].min(), H[14:36, 3].max()
s1_lo, s1_hi = H[:, 1].min(), H[:, 1].max()
s2_prev, s2_jump = H[23, 2], H[24, 2]

STREAM_COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # Okabe-Ito; s3 = reddish purple accent

THEMES = {
    "light": dict(bg="white", fg="#1a1a1a", grid="#d9d9d9", qsa="#f0c040", qsa_a=0.13, sub="#555555",
                  cmap=["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"], cell_txt=("#1a1a1a", "white"),
                  cos_cmap=["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"], box="white", dpi=300),
    "dark": dict(bg="#0b0f17", fg="#f2f2f2", grid="#2b3340", qsa="#ffd34d", qsa_a=0.14, sub="#b8c0cc",
                 cmap=["#0b0f17", "#1b3a5c", "#2a7fb8", "#7fd0ff", "#ffffff"], cell_txt=("white", "#0b0f17"),
                 cos_cmap=["#0b0f17", "#4a1d3d", "#b5326b", "#ff8a5c", "#ffe08a"], box="#151b27", dpi=300),
}


def draw(theme, stem, formats):
    T = THEMES[theme]
    dark = theme == "dark"
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "figure.facecolor": T["bg"], "axes.facecolor": T["bg"], "savefig.facecolor": T["bg"],
        "text.color": T["fg"], "axes.labelcolor": T["fg"], "xtick.color": T["fg"], "ytick.color": T["fg"],
        "axes.edgecolor": T["fg"], "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "legend.frameon": False,
    })
    fig = plt.figure(figsize=(14, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.55, 1],
                          left=0.07, right=0.97, top=0.92, bottom=0.07, hspace=0.3, wspace=0.22)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    fig.suptitle("Figure 1 | Anatomy of the four hyper-connection streams (HC4)", x=0.07, ha="left",
                 fontsize=15, fontweight="bold", y=0.975)

    # ---------- Panel A ----------
    ax = axA
    for q in qsa:
        ax.axvspan(q - 0.5, q + 0.5, color=T["qsa"], alpha=T["qsa_a"], lw=0, zorder=0)
    for s in range(4):
        lw = 3.0 if s == 3 else 2.0
        ax.plot(layers, H[:, s], color=STREAM_COL[s], lw=lw, marker="o", ms=3, label=f"Stream {s}", zorder=3,
                ls="-" if s != 3 else "-")
    ax.set_yscale("log")
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_ylim(0.08, 260)
    ax.set_xticks(layers[::2]); ax.set_xticklabels([f"L{i:02d}" for i in layers[::2]], rotation=0, fontsize=8)
    ax.set_ylabel(r"$\|h_{\ell,s}\|_2$  (log scale)")
    ax.grid(axis="y", color=T["grid"], lw=0.6, which="major")
    ax.set_title("A  Residual-norm stratification across streams", loc="left", fontweight="bold", pad=8)
    box = dict(boxstyle="round,pad=0.3", fc=T["box"], ec=T["grid"], lw=0.8)
    # plateau of stream 3
    ax.plot([14, 35], [s3_hi * 1.18] * 2, color=STREAM_COL[3], lw=1)
    ax.annotate(f"Stream 3 backbone plateau\n{s3_lo:.1f}–{s3_hi:.1f} over L14–L35", xy=(14, s3_hi * 1.18),
                xytext=(7.5, 24), color=STREAM_COL[3], ha="center", va="center", fontsize=9, fontweight="bold",
                bbox=box, arrowprops=dict(arrowstyle="->", color=STREAM_COL[3], lw=1.2))
    # stream 1 rise
    ax.annotate(f"Stream 1: {s1_lo:.2f} → {s1_hi:.1f}\n(≈{s1_hi/s1_lo:,.0f}× rise, L00→L{layers[H[:,1].argmax()]:02d})",
                xy=(layers[H[:, 1].argmax()], s1_hi), xytext=(29.5, 150), color=STREAM_COL[1], fontsize=9,
                fontweight="bold", ha="center", va="bottom", bbox=box,
                arrowprops=dict(arrowstyle="-", color=STREAM_COL[1], lw=1))
    # stream 2 awakening
    ax.annotate(f"Stream 2 awakens at L24\n{s2_prev:.1f} → {s2_jump:.1f}", xy=(24, s2_jump), xytext=(17.5, 38),
                color=STREAM_COL[2], fontsize=9, fontweight="bold", ha="center", bbox=box,
                arrowprops=dict(arrowstyle="->", color=STREAM_COL[2], lw=1.2))
    # spread at peak layer
    ax.annotate("", xy=(PEAK, H[PEAK].max()), xytext=(PEAK, H[PEAK].min()),
                arrowprops=dict(arrowstyle="<->", color=T["fg"], lw=1.2))
    ax.annotate(f"L{PEAK}: max/min = {ratio[PEAK]:.1f}×  (L00: {ratio[0]:.1f}×)", xy=(PEAK, 0.9),
                xytext=(PEAK - 0.8, 0.9), fontsize=8.5, color=T["fg"], ha="right", va="center", bbox=box)
    h, lab = ax.get_legend_handles_labels()
    h.append(Rectangle((0, 0), 1, 1, color=T["qsa"], alpha=0.35)); lab.append("QSA layers (3,7,…,35); rest DeltaNet")
    ax.legend(h, lab, ncol=5, loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 1.0), handlelength=1.6)

    # ---------- Panel B ----------
    ax = axB
    cmap = LinearSegmentedColormap.from_list("snr", T["cmap"])
    im = ax.imshow(SNR.T, aspect="auto", cmap=cmap, origin="upper", interpolation="nearest",
                   extent=[-0.5, n - 0.5, 3.5, -0.5], vmin=0, vmax=SNR.max())
    ax.set_yticks(range(4)); ax.set_yticklabels([f"s{i}" for i in range(4)])
    for t, c in zip(ax.get_yticklabels(), STREAM_COL):
        t.set_color(c); t.set_fontweight("bold")
    ax.set_xticks(layers[::2]); ax.set_xticklabels([f"L{i:02d}" for i in layers[::2]], rotation=90, fontsize=8)
    ax.set_xlabel("Layer"); ax.set_ylabel("Stream")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.add_patch(Rectangle((fish_hi.min() - 0.5, -0.5), fish_hi.max() - fish_hi.min() + 1, 4, fill=False,
                           ec=T["fg"], lw=1.6, ls="--"))
    ax.add_patch(Rectangle((-0.5, 2.5), n, 1, fill=False, ec=STREAM_COL[3], lw=2.2))
    ax.set_title("B  Persona SNR  $\\|d_{\\ell,s}\\|/\\|h_{\\ell,s}\\|$ per stream × layer", loc="left",
                 fontweight="bold", pad=22)
    ax.text(0.0, 1.03, f"dashed: Fisher ≥ 95% of max (L{fish_hi.min()}–L{fish_hi.max()}); L{PEAK} peak Fisher = {FISH.max():.1f}",
            transform=ax.transAxes, fontsize=8.5, color=T["sub"], va="bottom")
    ax.text(0.2, 3.0, f"s3 deficit: mean SNR {SNR[:,3].mean():.3f} vs {SNR[:,:3].mean():.3f} (s0–s2) = {snr_gap:.1f}× lower\nat L{PEAK}: {SNR[PEAK,3]:.3f}, {snr_gap_peak:.1f}× lower",
            fontsize=8.5, color=STREAM_COL[3], fontweight="bold", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc=T["bg"], ec=STREAM_COL[3], lw=0.8, alpha=0.92))
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label(r"SNR $\|d\|/\|h\|$"); cb.outline.set_visible(False)

    # ---------- Panel C ----------
    ax = axC
    ccmap = LinearSegmentedColormap.from_list("cos", T["cos_cmap"])
    ax.imshow(C, cmap=ccmap, vmin=0, vmax=1, aspect="equal")
    for i in range(4):
        for j in range(4):
            v = C[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=12, fontweight="bold",
                    color=T["cell_txt"][1] if v > 0.55 and not dark else (T["cell_txt"][0] if not dark else
                    (T["cell_txt"][1] if v > 0.6 else T["cell_txt"][0])))
            if i != j:
                ax.text(j, i + 0.3, f"{np.degrees(np.arccos(v)):.0f}°", ha="center", va="center", fontsize=8.5,
                        color=T["cell_txt"][1] if (v > 0.55 and not dark) or (dark and v > 0.6) else T["cell_txt"][0])
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([f"s{i}" for i in range(4)]); ax.set_yticklabels([f"s{i}" for i in range(4)])
    for lbls in (ax.get_xticklabels(), ax.get_yticklabels()):
        for t, c in zip(lbls, STREAM_COL):
            t.set_color(c); t.set_fontweight("bold")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"C  Inter-stream cosine at peak layer L{PEAK}", loc="left", fontweight="bold", pad=8)
    ax.set_xlabel(f"mean off-diagonal cos = {off.mean():+.3f}  (≈{np.degrees(np.arccos(off.mean())):.0f}°)\n"
                  f"pairs span {ang.min():.0f}°–{ang.max():.0f}° (cos {off.min():+.3f} to {off.max():+.3f})\n"
                  f"layer-wise mean cos: {cos_mean.min():+.2f} to {cos_mean.max():+.2f}, "
                  f"average {cos_mean.mean():+.3f} over {n} layers", fontsize=9, color=T["sub"], labelpad=10)

    for fmt in formats:
        fig.savefig(OUT / f"{stem}.{fmt}", dpi=T["dpi"] if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)


draw("light", "fig1_hc4_anatomy", ["png", "pdf"])
draw("dark", "fig1_hc4_anatomy_dark", ["png"])
print("ok")
