# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""Fig.1 candidate: empirical motivation curve (evidence quality over training).

Noisy-label detection AUC per epoch under 50% IDN (5 seeds, mean +- std):
  - NLC   : neighbor-based evidence, peaks early then degrades as the model
            memorizes corrupted labels;
  - TMNR  : uncertainty-based evidence;
  - GALA  : anchor-based evidence, stays reliable throughout training.
"""
import json
import os
import numpy as np
import matplotlib as mpl
from matplotlib import font_manager

for font_path in (
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bolditalic.otf",
):
    font_manager.fontManager.addfont(font_path)

mpl.rcParams.update({
    "font.family": "TeX Gyre Termes",
    "font.serif": ["TeX Gyre Termes"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "path",
})

import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(SCRIPT_DIR)
DATA = os.environ.get("GALA_CURVE_JSON", os.path.join(CODE_ROOT, "mechanism_curves_gala_050.json"))
OUT_DIR = os.environ.get("GALA_FIG1_OUT", SCRIPT_DIR)

C = {
    "GALA": "#2D6291",
    "NLC": "#A34F3E",
    "TMNR": "#4F7655",
}
LABEL = {"GALA": "GALA (anchor evidence, ours)",
         "NLC": "NLC (neighbor evidence)",
         "TMNR": "TMNR (uncertainty evidence)"}


def curve(d, ds, method):
    seeds = d[ds][method]
    arr = np.array([seeds[s]["det_auc"] for s in seeds], dtype=float)
    return arr  # (n_seeds, n_epochs), leading NaNs during warm-up


def save_figure(fig, fname):
    """Export outlined vector text to avoid Type 3 and Identity-H fonts."""
    import cairosvg

    base = f"{OUT_DIR}/{fname}"
    svg_path = base + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    cairosvg.svg2pdf(url=svg_path, write_to=base + ".pdf")


def plot_one(d, ds, fname, annotate=True):
    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    for m in ["NLC", "TMNR", "GALA"]:
        arr = curve(d, ds, m)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        ep = np.arange(1, arr.shape[1] + 1)
        ok = ~np.isnan(mean)
        ax.plot(ep[ok], mean[ok], color=C[m], lw=1.4, label=LABEL[m],
                zorder=3 if m == "GALA" else 2)
        ax.fill_between(ep[ok], (mean - std)[ok], (mean + std)[ok],
                        color=C[m], alpha=0.15, lw=0, zorder=1)

    if annotate:
        nlc = np.nanmean(curve(d, ds, "NLC"), axis=0)
        ax.annotate("degrades with\nmemorization",
                    xy=(43, nlc[42]), xytext=(30, 0.545),
                    fontsize=7.5, color=C["NLC"], ha="center",
                    arrowprops=dict(arrowstyle="->", color=C["NLC"],
                                    lw=0.7, shrinkB=3))
        gala = np.nanmean(curve(d, ds, "GALA"), axis=0)
        ax.text(60, np.nanmax(gala) + 0.018, "stays reliable",
                fontsize=7.5, color=C["GALA"], ha="center")

    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Noisy-label detection AUC", fontsize=9)
    ax.set_xlim(0, 101)
    ax.tick_params(labelsize=8)
    ax.grid(True, color="#E5E5E5", lw=0.5, zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.2, loc="lower right", frameon=True,
              framealpha=0.9, edgecolor="#CCCCCC", borderpad=0.4,
              handlelength=1.6, labelspacing=0.35)
    fig.tight_layout(pad=0.3)
    save_figure(fig, fname)
    plt.close(fig)
    print("saved", fname)


def plot_two_panel(d, fname):
    fig, axes = plt.subplots(1, 2, figsize=(3.42, 1.72), sharey=True)
    for ax, ds, title in [(axes[0], "Mfeat", "(a) Mfeat"),
                          (axes[1], "LandUse_21", "(b) LandUse-21")]:
        for m in ["NLC", "TMNR", "GALA"]:
            arr = curve(d, ds, m)
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
            ep = np.arange(1, arr.shape[1] + 1)
            ok = ~np.isnan(mean)
            ax.plot(ep[ok], mean[ok], color=C[m], lw=1.2,
                    label=LABEL[m] if ds == "Mfeat" else None,
                    zorder=3 if m == "GALA" else 2)
            ax.fill_between(ep[ok], (mean - std)[ok], (mean + std)[ok],
                            color=C[m], alpha=0.15, lw=0, zorder=1)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_xlim(0, 101)
        ax.set_ylim(0.44, 1.01)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#E5E5E5", lw=0.5, zorder=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Detection AUC", fontsize=8)
    fig.legend(loc="lower center", ncol=3, fontsize=6.4, frameon=False,
               bbox_to_anchor=(0.54, -0.015), handlelength=1.4,
               columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    save_figure(fig, fname)
    plt.close(fig)
    print("saved", fname)


# Produce the final single-panel motivation figure.
def plot_single(d, ds, fname):
    """Single-panel NLC-vs-GALA comparison, conventional academic styling."""
    fig, ax = plt.subplots(figsize=(3.3, 2.15))

    for m, lab in [("NLC", "NLC"), ("GALA", "GALA")]:
        arr = curve(d, ds, m)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        ep = np.arange(1, arr.shape[1] + 1)
        ok = ~np.isnan(mean)
        ax.plot(
            ep[ok],
            mean[ok],
            color=C[m],
            lw=1.6,
            linestyle="-" if m == "GALA" else (0, (5, 2.5)),
            label=lab,
            zorder=3,
        )
        ax.fill_between(ep[ok], (mean - std)[ok], (mean + std)[ok],
                        color=C[m], alpha=0.16, lw=0, zorder=1)

    ax.axvline(20, color="#9A9EA1", lw=0.8, ls=(0, (4, 3)))

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Detection AUC", fontsize=11)
    ax.set_xlim(0, 101)
    ax.set_ylim(0.55, 1.0)
    ax.tick_params(labelsize=10.5)
    ax.legend(fontsize=10.5, loc="center right", bbox_to_anchor=(0.98, 0.53),
              frameon=False, handlelength=2.0, handletextpad=0.55,
              labelspacing=0.35)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save_figure(fig, fname)
    plt.close(fig)
    print("saved", fname)


d = json.load(open(DATA))
plot_one(d, "Mfeat", "fig1_evidence_mfeat")
plot_one(d, "LandUse_21", "fig1_evidence_landuse")
plot_two_panel(d, "fig1_evidence_2panel")
plot_single(d, "Mfeat", "fig1_evidence_single")
