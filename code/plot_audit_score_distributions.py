# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Plot clean/noisy audit-score separation from saved mechanism raw scores.

Each dataset is rendered as an individual paper-style histogram:
  - Clean samples: blue
  - Noisy samples: red
  - x-axis: Audit score
  - y-axis: Empirical pdf

The script also saves a six-dataset preview grid for quick screening.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np


DATASET_ORDER = ["Leaves", "Mfeat", "Scene", "Digit4k", "LandUse_21", "BBC"]
MAIN_FOUR_ORDER = ["Scene", "Mfeat", "Leaves", "LandUse_21"]
DISPLAY_DATASET_NAMES = {
    "Scene": "Scene15",
    "Mfeat": "Mfeat",
    "Leaves": "Leaves100",
    "LandUse_21": "LandUse21",
    "Digit4k": "Digit4k",
    "BBC": "BBC",
}


# Load saved per-seed scores without retraining.
def load_dataset_scores(raw_dir):
    grouped = defaultdict(list)
    for name in sorted(os.listdir(raw_dir)):
        if not name.endswith("_best.npz"):
            continue
        dataset = name.rsplit("_seed", 1)[0]
        path = os.path.join(raw_dir, name)
        data = np.load(path)
        grouped[dataset].append(
            {
                "path": path,
                "scores": data["full_scores"].astype(np.float64),
                "noise_mask": data["noise_mask"].astype(bool),
            }
        )
    return grouped


def pooled_arrays(items):
    scores = np.concatenate([x["scores"] for x in items])
    noise_mask = np.concatenate([x["noise_mask"] for x in items])
    return scores, noise_mask


def summarize(scores, noise_mask):
    clean = scores[~noise_mask]
    noisy = scores[noise_mask]
    return {
        "n": int(scores.size),
        "n_clean": int(clean.size),
        "n_noisy": int(noisy.size),
        "clean_mean": float(clean.mean()) if clean.size else None,
        "noisy_mean": float(noisy.mean()) if noisy.size else None,
        "gap": float(noisy.mean() - clean.mean()) if clean.size and noisy.size else None,
        "score_min": float(scores.min()) if scores.size else None,
        "score_max": float(scores.max()) if scores.size else None,
    }


def configure_matplotlib():
    import matplotlib as mpl
    from matplotlib import font_manager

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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Convert text to paths in SVG; the final paper PDF is generated
            # from this SVG to avoid Type 3 and Identity-H fonts.
            "svg.fonttype": "path",
            "font.size": 10,
            "axes.linewidth": 1.0,
            "axes.grid": False,
            "legend.frameon": True,
            "legend.fancybox": False,
        }
    )


def save_figure(fig, base):
    """Save a 600-dpi preview and an outlined vector PDF."""
    import cairosvg

    svg_path = base + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    cairosvg.svg2pdf(url=svg_path, write_to=base + ".pdf")


def plot_one(
    ax,
    scores,
    noise_mask,
    dataset,
    bins,
    show_legend=False,
    show_title=True,
    label_size=16,
    tick_size=13,
    title_size=15,
    legend_size=14,
):
    clean = scores[~noise_mask]
    noisy = scores[noise_mask]
    clean_color = "#2D6291"
    noisy_color = "#A34F3E"

    ax.hist(
        clean,
        bins=bins,
        range=(0.0, 1.0),
        density=True,
        color=clean_color,
        alpha=0.58,
        label="Clean",
        edgecolor=clean_color,
        linewidth=0.5,
    )
    ax.hist(
        clean,
        bins=bins,
        range=(0.0, 1.0),
        density=True,
        color=clean_color,
        label="_nolegend_",
        histtype="step",
        linewidth=1.1,
        linestyle="-",
    )
    ax.hist(
        noisy,
        bins=bins,
        range=(0.0, 1.0),
        density=True,
        color=noisy_color,
        alpha=0.58,
        label="Noisy",
        edgecolor=noisy_color,
        linewidth=0.5,
    )
    ax.hist(
        noisy,
        bins=bins,
        range=(0.0, 1.0),
        density=True,
        color=noisy_color,
        label="_nolegend_",
        histtype="step",
        linewidth=1.1,
        linestyle=(0, (5, 2.5)),
    )
    ax.set_xlim(0.0, 1.0)
    if show_legend:
        # extra headroom so the in-panel legend never overlaps the bars
        ax.set_ylim(0.0, ax.get_ylim()[1] * 1.24)
    ax.set_xlabel(r"Audit score $s$", fontsize=label_size, labelpad=5)
    ax.set_ylabel("Density", fontsize=label_size, labelpad=5)
    if show_title:
        ax.set_title(dataset, fontsize=title_size, pad=4)
    ax.tick_params(axis="both", which="major", labelsize=tick_size, width=1.0, length=4, pad=4)
    if show_legend:
        leg = ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 0.98),
            ncol=1,
            fontsize=legend_size,
            borderaxespad=0.1,
            borderpad=0.12,
            handlelength=1.0,
            handletextpad=0.25,
            labelspacing=0.05,
            frameon=True,
        )
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor("#cccccc")
        leg.get_frame().set_linewidth(0.6)
        leg.get_frame().set_alpha(0.95)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)


def save_individual(grouped, out_dir, bins):
    import matplotlib.pyplot as plt

    summary = {}
    for dataset in DATASET_ORDER:
        if dataset not in grouped:
            continue
        scores, noise_mask = pooled_arrays(grouped[dataset])
        summary[dataset] = {
            "num_seed_files": len(grouped[dataset]),
            "files": [x["path"] for x in grouped[dataset]],
            **summarize(scores, noise_mask),
        }

        fig, ax = plt.subplots(figsize=(3.45, 2.75), constrained_layout=False)
        plot_one(ax, scores, noise_mask, dataset, bins=bins, show_legend=True, show_title=False)
        fig.subplots_adjust(left=0.18, right=0.97, bottom=0.20, top=0.96)
        base = os.path.join(out_dir, f"audit_score_distribution_{dataset}")
        save_figure(fig, base)
        plt.close(fig)
    return summary


def save_grid(grouped, out_dir, bins):
    import matplotlib.pyplot as plt

    datasets = [d for d in DATASET_ORDER if d in grouped]
    if not datasets:
        return
    ncols = 3
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.75 * ncols, 2.25 * nrows), constrained_layout=False)
    axes = np.atleast_1d(axes).ravel()

    for i, dataset in enumerate(datasets):
        scores, noise_mask = pooled_arrays(grouped[dataset])
        plot_one(
            axes[i],
            scores,
            noise_mask,
            dataset,
            bins=bins,
            show_legend=False,
            show_title=False,
            label_size=10,
            tick_size=9,
            title_size=10,
            legend_size=10,
        )
        axes[i].text(
            0.5,
            -0.32,
            f"({chr(ord('a') + i)}) {DISPLAY_DATASET_NAMES.get(dataset, dataset)}",
            transform=axes[i].transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )
    for ax in axes[len(datasets) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        fontsize=11,
        frameon=True,
        bbox_to_anchor=(0.5, 1.005),
        handlelength=1.8,
        columnspacing=1.2,
    )
    leg = fig.legends[0]
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#cccccc")
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_alpha(0.95)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.13, wspace=0.28, hspace=0.58)
    base = os.path.join(out_dir, "audit_score_distribution_grid")
    save_figure(fig, base)
    plt.close(fig)


# Produce the four-dataset audit-score figure in the main paper.
def save_main_four(grouped, out_dir, bins):
    import matplotlib.pyplot as plt

    datasets = [d for d in MAIN_FOUR_ORDER if d in grouped]
    if not datasets:
        return

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), constrained_layout=False)
    axes = axes.ravel()

    for i, dataset in enumerate(datasets):
        scores, noise_mask = pooled_arrays(grouped[dataset])
        plot_one(
            axes[i],
            scores,
            noise_mask,
            dataset,
            bins=bins,
            show_legend=True,
            show_title=False,
            label_size=10,
            tick_size=10,
            title_size=12,
            legend_size=9.3,
        )
        if i > 0:
            axes[i].set_ylabel("")
        axes[i].text(
            0.5,
            -0.38,
            f"({chr(ord('a') + i)}) {DISPLAY_DATASET_NAMES.get(dataset, dataset)}",
            transform=axes[i].transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )

    for ax in axes[len(datasets) :]:
        ax.axis("off")

    fig.subplots_adjust(left=0.07, right=0.995, top=0.97, bottom=0.32, wspace=0.28)
    base = os.path.join(out_dir, "audit_score_distribution_main4")
    save_figure(fig, base)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="mechanism_analysis_raw")
    parser.add_argument("--save_dir", type=str, default="audit_score_distributions")
    parser.add_argument("--bins", type=int, default=40)
    args = parser.parse_args()

    raw_dir = os.path.abspath(args.raw_dir)
    save_dir = os.path.abspath(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    configure_matplotlib()

    grouped = load_dataset_scores(raw_dir)
    summary = save_individual(grouped, save_dir, args.bins)
    save_grid(grouped, save_dir, args.bins)
    save_main_four(grouped, save_dir, args.bins)
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved audit-score distributions to {save_dir}")
    for dataset, info in summary.items():
        gap = info["gap"]
        print(
            f"{dataset:10s} seeds={info['num_seed_files']} "
            f"clean_mean={info['clean_mean']:.4f} noisy_mean={info['noisy_mean']:.4f} gap={gap:.4f}"
        )


if __name__ == "__main__":
    main()
