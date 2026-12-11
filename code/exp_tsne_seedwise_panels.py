# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Seed-wise five-panel t-SNE visualization for representation analysis.

Each dataset/seed produces one paper-style figure:
  (a) ECML (0.5 noise)
  (b) TMNR (0.5 noise)
  (c) NLC (0.5 noise)
  (d) Ours (0.5 noise)
  (e) Ours (0 noise)

The figure is qualitative. Quantitative representation metrics are
aggregated over seeds in summary_mean_std.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from matplotlib import font_manager
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from exp_representation_analysis import (
    compute_metrics,
    load_data,
    set_seed,
    split_indices,
    train_gala,
    train_nlc,
    train_rcml,
    train_tmnr,
)


PANEL_ORDER = ["ECML", "TMNR", "NLC", "GALA", "GALA_CLEAN"]
DISPLAY_NAMES = {
    "ECML": "ECML (50% IDN)",
    "TMNR": "TMNR (50% IDN)",
    "NLC": "NLC (50% IDN)",
    "GALA": "GALA (50% IDN)",
    "GALA_CLEAN": "GALA (0% IDN)",
}


def choose_font():
    for font_path in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
    ):
        if os.path.exists(font_path):
            font_manager.fontManager.addfont(font_path)
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "Times", "Tinos", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"):
        if name in available:
            return name
    return "serif"


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


def remap_labels(labels, selected_classes):
    remap = {int(c): i for i, c in enumerate(selected_classes)}
    mask = np.isin(labels, selected_classes)
    labels_vis = np.array([remap[int(y)] for y in labels[mask]], dtype=np.int64)
    return mask, labels_vis


def select_classes(labels, max_classes):
    unique = np.unique(labels)
    return unique[: min(max_classes, len(unique))]


def run_tsne(emb, seed, perplexity, early_exaggeration, metric, max_iter):
    emb = StandardScaler().fit_transform(emb)
    n_comp = min(50, emb.shape[0] - 1, emb.shape[1])
    if n_comp >= 2 and emb.shape[1] > n_comp:
        emb = PCA(n_components=n_comp, random_state=seed).fit_transform(emb)
    perp = min(perplexity, max(2, emb.shape[0] - 1))
    reducer = TSNE(
        n_components=2,
        perplexity=perp,
        learning_rate="auto",
        init="pca",
        metric=metric,
        early_exaggeration=early_exaggeration,
        random_state=seed,
        max_iter=max_iter,
    )
    return reducer.fit_transform(emb)


# Render the five-panel representation comparison.
def plot_panels(dataset, seed, coords, labels_by_method, out_dir, font_name):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", font_name, "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "path",
        "font.size": 10,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    })
    palette = [
        "#2D6291", "#4F7655", "#A34F3E", "#6F5A91", "#765D2A",
        "#884C6A", "#3F6F85", "#6B5E51", "#555555", "#345F46",
    ]
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"]
    fig, axes = plt.subplots(1, len(PANEL_ORDER), figsize=(7.0, 1.50), constrained_layout=False)
    if len(PANEL_ORDER) == 1:
        axes = [axes]

    for i, (ax, method) in enumerate(zip(axes, PANEL_ORDER)):
        xy = coords[method]
        labels = labels_by_method[method]
        for cls in np.unique(labels):
            idx = labels == cls
            ax.scatter(
                xy[idx, 0],
                xy[idx, 1],
                s=4.0 if len(labels) > 600 else 7.0,
                alpha=0.90,
                color=palette[int(cls) % len(palette)],
                marker=markers[int(cls) % len(markers)],
                linewidths=0,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#555555")
            spine.set_linewidth(0.55)
        ax.text(
            0.5,
            -0.16,
            f"({chr(ord('a') + i)}) {DISPLAY_NAMES[method]}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )

    fig.subplots_adjust(left=0.012, right=0.998, top=0.98, bottom=0.27, wspace=0.10)
    base = os.path.join(out_dir, f"tsne_{dataset}_seed{seed}")
    svg_path = base + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    import cairosvg
    cairosvg.svg2pdf(url=svg_path, write_to=base + ".pdf")
    plt.close(fig)


def train_or_load(method, dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, out_dir):
    cache_path = os.path.join(out_dir, f"{method}_noise{noise_ratio:.2f}_test_embedding.npz")
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        return cached["embeddings"], cached["labels"], cached["pred"], float(cached["acc"])

    if method == "ECML":
        emb, labels, pred, acc = train_rcml(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, "test")
    elif method == "TMNR":
        emb, labels, pred, acc = train_tmnr(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, "test")
    elif method == "NLC":
        emb, labels, pred, acc = train_nlc(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, "test")
    elif method == "GALA":
        emb, labels, pred, acc = train_gala(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, "test")
    else:
        raise ValueError(f"Unknown method: {method}")

    np.savez_compressed(
        cache_path,
        embeddings=emb.astype(np.float32),
        labels=labels.astype(np.int64),
        pred=pred.astype(np.int64),
        acc=np.array(acc, dtype=np.float32),
    )
    return emb, labels, pred, acc


def aggregate_summaries(summary_by_seed):
    grouped = {}
    for dataset, seeds in summary_by_seed.items():
        grouped[dataset] = {}
        for seed_info in seeds.values():
            for method, metrics in seed_info["metrics"].items():
                grouped[dataset].setdefault(method, {})
                for key, value in metrics.items():
                    if value is None:
                        continue
                    grouped[dataset][method].setdefault(key, []).append(float(value))

    out = {}
    for dataset, methods in grouped.items():
        out[dataset] = {}
        for method, values in methods.items():
            out[dataset][method] = {}
            for key, arr in values.items():
                arr_np = np.array(arr, dtype=float)
                out[dataset][method][key] = {
                    "mean": float(arr_np.mean()),
                    "std": float(arr_np.std(ddof=0)),
                    "n": int(arr_np.size),
                }
    return out


def build_selection_report(summary_by_seed, summary_mean_std):
    report = {}
    for dataset, seeds in summary_by_seed.items():
        gala_values = []
        for seed, seed_info in seeds.items():
            sil = seed_info["metrics"].get("GALA", {}).get("silhouette")
            if sil is not None:
                gala_values.append((int(seed), float(sil)))
        if not gala_values:
            continue
        mean_sil = summary_mean_std.get(dataset, {}).get("GALA", {}).get("silhouette", {}).get("mean")
        best_seed, best_sil = max(gala_values, key=lambda x: x[1])
        if mean_sil is None:
            representative_seed, representative_sil = best_seed, best_sil
        else:
            representative_seed, representative_sil = min(gala_values, key=lambda x: abs(x[1] - mean_sil))
        report[dataset] = {
            "best_ours_seed_by_silhouette": best_seed,
            "best_ours_silhouette": best_sil,
            "representative_seed_by_ours_silhouette": representative_seed,
            "representative_ours_silhouette": representative_sil,
            "note": "Use the representative seed for conservative reporting; inspect all generated figures before choosing the final paper panel.",
        }
    return report


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=json_default)


def run_one(dataset, seed, args, device, save_dir, font_name):
    set_seed(seed)
    x, y_true, _ = load_data(dataset, args.noise_ratio)
    train_idx, test_idx = split_indices(x[0].shape[0])

    seed_dir = os.path.join(save_dir, dataset, f"seed{seed}")
    os.makedirs(seed_dir, exist_ok=True)

    embeddings_raw = {}
    labels_raw = {}
    preds_raw = {}
    accs = {}

    for method in ("ECML", "TMNR", "NLC", "GALA"):
        start = time.time()
        emb, labels, pred, acc = train_or_load(
            method, dataset, seed, args.noise_ratio, args.epochs, device, args.batch_size, train_idx, test_idx, seed_dir
        )
        embeddings_raw[method] = emb
        labels_raw[method] = labels
        preds_raw[method] = pred
        accs[method] = acc
        print(f"    {method:10s} noise={args.noise_ratio:.2f} acc={acc:.2f}% ({time.time() - start:.0f}s)", flush=True)

    start = time.time()
    emb, labels, pred, acc = train_or_load(
        "GALA", dataset, seed, 0.0, args.epochs, device, args.batch_size, train_idx, test_idx, seed_dir
    )
    embeddings_raw["GALA_CLEAN"] = emb
    labels_raw["GALA_CLEAN"] = labels
    preds_raw["GALA_CLEAN"] = pred
    accs["GALA_CLEAN"] = acc
    print(f"    {'GALA_CLEAN':10s} noise=0.00 acc={acc:.2f}% ({time.time() - start:.0f}s)", flush=True)

    selected_classes = select_classes(labels_raw["GALA"], args.max_classes)
    embeddings_vis = {}
    labels_vis_by_method = {}
    preds_vis = {}
    metrics = {}

    for method in PANEL_ORDER:
        mask, labels_vis = remap_labels(labels_raw[method], selected_classes)
        embeddings_vis[method] = embeddings_raw[method][mask].astype(np.float32)
        labels_vis_by_method[method] = labels_vis.astype(np.int64)
        preds_vis[method] = preds_raw[method][mask].astype(np.int64)
        metrics[method] = {"acc": accs[method], **compute_metrics(embeddings_vis[method], labels_vis)}

    coords = {}
    for method in PANEL_ORDER:
        coords[method] = run_tsne(
            embeddings_vis[method],
            seed=args.tsne_seed if args.tsne_seed is not None else seed,
            perplexity=args.perplexity,
            early_exaggeration=args.early_exaggeration,
            metric=args.metric,
            max_iter=args.tsne_iter,
        ).astype(np.float32)

    np.savez_compressed(
        os.path.join(seed_dir, "embeddings.npz"),
        selected_classes=selected_classes.astype(np.int64),
        **{f"{m}_embeddings": embeddings_vis[m] for m in PANEL_ORDER},
        **{f"{m}_labels": labels_vis_by_method[m] for m in PANEL_ORDER},
        **{f"{m}_pred": preds_vis[m] for m in PANEL_ORDER},
    )
    np.savez_compressed(
        os.path.join(seed_dir, "coords.npz"),
        **{f"{m}_xy": coords[m] for m in PANEL_ORDER},
        **{f"{m}_labels": labels_vis_by_method[m] for m in PANEL_ORDER},
    )

    plot_panels(dataset, seed, coords, labels_vis_by_method, seed_dir, font_name)

    seed_summary = {
        "dataset": dataset,
        "seed": seed,
        "selected_classes": selected_classes.tolist(),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "vis_size": int(len(labels_vis_by_method["GALA"])),
        "tsne": {
            "perplexity": args.perplexity,
            "early_exaggeration": args.early_exaggeration,
            "metric": args.metric,
            "max_iter": args.tsne_iter,
        },
        "metrics": metrics,
    }
    save_json(os.path.join(seed_dir, "metrics.json"), seed_summary)
    return seed_summary


def replot_existing(datasets, seeds, save_dir, font_name):
    count = 0
    for dataset in datasets:
        for seed in seeds:
            seed_dir = os.path.join(save_dir, dataset, f"seed{seed}")
            coords_path = os.path.join(seed_dir, "coords.npz")
            if not os.path.exists(coords_path):
                continue
            data = np.load(coords_path)
            coords = {m: data[f"{m}_xy"] for m in PANEL_ORDER}
            labels_by_method = {m: data[f"{m}_labels"] for m in PANEL_ORDER}
            plot_panels(dataset, seed, coords, labels_by_method, seed_dir, font_name)
            count += 1
    print(f"Replotted {count} existing t-SNE panel(s) with font: {font_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="Leaves,Mfeat,Digit4k")
    parser.add_argument("--seeds", type=str, default="2024,2025,2026,2027,2028")
    parser.add_argument("--noise_ratio", type=float, default=0.50)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_classes", type=int, default=10)
    parser.add_argument("--perplexity", type=float, default=15.0)
    parser.add_argument("--early_exaggeration", type=float, default=18.0)
    parser.add_argument("--metric", type=str, choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--tsne_iter", type=int, default=2000)
    parser.add_argument("--tsne_seed", type=int, default=None)
    parser.add_argument("--save_dir", type=str, default="tsne_seedwise_panels")
    parser.add_argument("--replot_only", action="store_true", help="Only redraw figures from existing coords.npz files.")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    save_dir = os.path.abspath(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    font_name = choose_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.replot_only:
        replot_existing(datasets, seeds, save_dir, font_name)
        return

    summary_by_seed = {}
    summary_path = os.path.join(save_dir, "summary_by_seed.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary_by_seed = json.load(f)

    print("=" * 72)
    print("Seed-wise t-SNE panels")
    print(f"Datasets: {datasets}")
    print(f"Seeds: {seeds}")
    print(f"Device: {device} | Font: {font_name}")
    print(f"t-SNE: perplexity={args.perplexity}, exaggeration={args.early_exaggeration}, metric={args.metric}")
    print("=" * 72)

    for dataset in datasets:
        summary_by_seed.setdefault(dataset, {})
        for seed in seeds:
            print(f"\nDataset={dataset} | seed={seed}", flush=True)
            seed_summary = run_one(dataset, seed, args, device, save_dir, font_name)
            summary_by_seed[dataset][str(seed)] = seed_summary
            summary_mean_std = aggregate_summaries(summary_by_seed)
            selection_report = build_selection_report(summary_by_seed, summary_mean_std)
            save_json(summary_path, summary_by_seed)
            save_json(os.path.join(save_dir, "summary_mean_std.json"), summary_mean_std)
            save_json(os.path.join(save_dir, "selection_report.json"), selection_report)

    print(f"\nDone. Saved to {save_dir}")


if __name__ == "__main__":
    main()
