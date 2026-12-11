# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Plot 2x3 eta sensitivity figure for GALA (Appendix).

Six panels, one per dataset. Each panel shows accuracy vs. the correction
budget eta under 30% and 50% IDN, with mean +/- std shading over five seeds.
The oracle setting (eta = true noise rate) is marked with a filled marker.

Data sources:
  eta_robustness_results.json        (Leaves, LandUse_21)
  eta_robustness_results_part2.json  (Scene, Mfeat, Digit4k, BBC)
"""
import json
import os

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "eta_sensitivity_figures")

RESULT_FILES = [
    "eta_robustness_results.json",
    "eta_robustness_results_part2.json",
]

DATASETS = [
    ("Scene", "Scene15"),
    ("LandUse_21", "LandUse21"),
    ("Leaves", "Leaves100"),
    ("Mfeat", "Mfeat"),
    ("Digit4k", "Digit4k"),
    ("BBC", "BBC"),
]

# (true-noise key, legend label, color) — palette consistent with main text
NOISES = [
    ("0.30", "30% IDN", "#EE7733"),
    ("0.50", "50% IDN", "#CC3311"),
]


def configure_matplotlib():
    for font_path in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
    ):
        if os.path.exists(font_path):
            font_manager.fontManager.addfont(font_path)

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "svg.fonttype": "path",
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "legend.fancybox": False,
        }
    )


def save_figure(fig, base):
    import cairosvg

    svg_path = base + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    cairosvg.svg2pdf(url=svg_path, write_to=base + ".pdf")


def load_results():
    merged = {}
    for name in RESULT_FILES:
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        for ds, levels in data.items():
            merged.setdefault(ds, {}).update(levels)
    return merged


# Draw one dataset panel from five-run mean and standard deviation.
def draw_panel(ax, ds_data, dataset_name, panel_label, show_ylabel):
    for nr_key, label, color in NOISES:
        if nr_key not in ds_data:
            continue
        etas = sorted(ds_data[nr_key].keys(), key=float)
        x = np.array([float(e) for e in etas])
        means = np.array([ds_data[nr_key][e]["mean"] for e in etas])
        stds = np.array([ds_data[nr_key][e]["std"] for e in etas])

        ax.plot(x, means, linewidth=1.25, color=color, linestyle="-",
                label=label, zorder=3)
        ax.fill_between(x, means - stds, means + stds, color=color,
                        alpha=0.18, linewidth=0, zorder=2)

        # Oracle point: eta equals the true noise rate
        oracle = float(nr_key)
        oracle_key = f"{oracle:.2f}"
        if oracle_key in ds_data[nr_key]:
            ax.plot([oracle], [ds_data[nr_key][oracle_key]["mean"]],
                    marker="o", markersize=3.5, color=color,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=4)

    ax.set_xlabel(r"$\eta$", fontsize=10, labelpad=1)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xticklabels(["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7"],
                       fontsize=9)
    ax.tick_params(axis="y", labelsize=9, width=0.8, length=3, pad=2)
    ax.tick_params(axis="x", labelsize=9, width=0.8, length=3, pad=2)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.5, alpha=0.7)
    ax.text(0.5, -0.34, f"({panel_label}) {dataset_name}",
            transform=ax.transAxes, ha="center", va="top", fontsize=10)
    if show_ylabel:
        ax.set_ylabel("ACC (%)", fontsize=10, labelpad=3)

    for spine in ax.spines.values():
        spine.set_color("#666666")
        spine.set_linewidth(0.8)


def main():
    configure_matplotlib()
    os.makedirs(OUT_DIR, exist_ok=True)

    import matplotlib.pyplot as plt

    results = load_results()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.4))
    letters = list("abcdef")

    for i, (ds_key, ds_name) in enumerate(DATASETS):
        ax = axes[i // 3, i % 3]
        if ds_key not in results:
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color="#999999")
            ax.text(0.5, -0.34, f"({letters[i]}) {ds_name}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=10)
            continue
        draw_panel(ax, results[ds_key], ds_name, letters[i],
                   show_ylabel=(i % 3 == 0))
        ax.legend(loc="lower left", fontsize=8.5, frameon=False,
                  handlelength=0.85, handletextpad=0.20,
                  labelspacing=0.0, borderaxespad=0.1)

    fig.subplots_adjust(left=0.085, right=0.995, top=0.97, bottom=0.185,
                        wspace=0.34, hspace=0.62)
    base = os.path.join(OUT_DIR, "eta_sensitivity_2x3")
    save_figure(fig, base)
    plt.close(fig)
    print(f"Saved {base}.pdf")


if __name__ == "__main__":
    main()
