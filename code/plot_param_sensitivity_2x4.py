# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Plot 2x4 parameter sensitivity figure for GALA.

Rows are datasets (Leaves100, LandUse21) and columns are hyperparameters
(alpha, mu, lambda_1, lambda_2). Each panel reports accuracy under
0%, 30%, and 50% IDN noise with mean +/- std shading.
"""
import json
import os

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager


ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "param_sensitivity_figures")

PARAM_FILES = {
    r"$\alpha$": ("param_sensitivity_alpha.json", "alpha", 0.5),
    r"$\mu$": ("param_sensitivity_mu.json", "mu", 0.9),
    r"$\lambda_1$": ("param_sensitivity_lam1.json", "lam1", 0.5),
    r"$\lambda_2$": ("param_sensitivity_lam2.json", "lam2", 0.5),
}
DATASETS = [("Leaves", "Leaves100"), ("LandUse_21", "LandUse21")]
NOISES = [("0.5", "50%"), ("0.3", "30%"), ("0.0", "0%")]
COLORS = {
    "0.0": "#2D6291",
    "0.3": "#4F7655",
    "0.5": "#A34F3E",
}
LINESTYLES = {
    "0.0": "-",
    "0.3": (0, (5, 2.5)),
    "0.5": (0, (1.5, 2.0)),
}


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


def load_param_data(file_name, key):
    with open(os.path.join(ROOT, file_name)) as f:
        return json.load(f)[key]


# Draw one panel of the parameter-sensitivity figure.
def draw_panel(ax, data, dataset_key, dataset_name, param_symbol, panel_label, show_ylabel):
    values = sorted(data[dataset_key]["0.0"].keys(), key=float)
    x = np.array([float(v) for v in values], dtype=float)

    for noise_key, noise_label in NOISES:
        means = np.array([data[dataset_key][noise_key][v]["mean"] for v in values], dtype=float)
        stds = np.array([data[dataset_key][noise_key][v]["std"] for v in values], dtype=float)
        color = COLORS[noise_key]
        ax.plot(
            x,
            means,
            linewidth=1.3,
            color=color,
            linestyle=LINESTYLES[noise_key],
            label=noise_label,
            zorder=3,
        )
        ax.fill_between(x, means - stds, means + stds, color=color, alpha=0.15, linewidth=0, zorder=2)

    ax.set_xlabel(param_symbol, fontsize=10, labelpad=1)
    ax.set_xticks(x)
    ax.set_xticklabels([format_tick(v) for v in x], fontsize=9)
    ax.tick_params(axis="y", labelsize=9, width=0.8, length=3, pad=2)
    ax.tick_params(axis="x", labelsize=9, width=0.8, length=3, pad=2)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.5, alpha=0.7)
    ax.text(
        0.5,
        -0.36,
        f"({panel_label}) {dataset_name}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )
    if show_ylabel:
        ax.set_ylabel("Accuracy (%)", fontsize=10, labelpad=3)
    else:
        ax.set_ylabel("")

    for spine in ax.spines.values():
        spine.set_color("#666666")
        spine.set_linewidth(0.8)


def format_tick(value):
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    return f"{value:g}"


def main():
    configure_matplotlib()
    os.makedirs(OUT_DIR, exist_ok=True)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.25), constrained_layout=False)
    letters = list("abcdefgh")

    for row, (dataset_key, dataset_name) in enumerate(DATASETS):
        for col, (param_symbol, (file_name, json_key, default_value)) in enumerate(PARAM_FILES.items()):
            ax = axes[row, col]
            data = load_param_data(file_name, json_key)
            draw_panel(
                ax,
                data,
                dataset_key,
                dataset_name,
                param_symbol,
                letters[row * 4 + col],
                show_ylabel=(col == 0),
            )
            if dataset_key == "Leaves":
                ax.set_ylim(82, 101)
            else:
                ax.set_ylim(40, 82)
                ax.set_yticks([50, 60, 70, 80])

    for ax in axes.ravel():
        ax.legend(
            loc="lower left",
            fontsize=9,
            frameon=False,
            handlelength=1.25,
            handletextpad=0.20,
            labelspacing=0.0,
            borderaxespad=0.1,
        )

    fig.subplots_adjust(left=0.09, right=0.995, top=0.97, bottom=0.20, wspace=0.38, hspace=0.66)
    base = os.path.join(OUT_DIR, "param_sensitivity_2x4")
    save_figure(fig, base)
    plt.close(fig)
    print(f"Saved {base}.pdf")


if __name__ == "__main__":
    main()
