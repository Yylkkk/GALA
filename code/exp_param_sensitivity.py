# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Parameter sensitivity experiment — strictly aligned with ProtoAC main.py protocol.

Reuses main.py data loading, preprocessing, and train_pgnr (same as comparison exps):
  - StandardScaler, int(N*0.8) split via set_seed + np.random.shuffle
  - Seeds 2024-2028, IDN noise, best-val accuracy with checkpoint reload
  - Default: epochs=150, warm=20, batch=128, lr per dataset, tau=0.1, T_ramp=30

Sweeps one parameter at a time (others at default):
  alpha  -> score_alpha
  mu     -> proto_mu
  lam1   -> lam_scl
  lam2   -> lam_pcl

Parallel (2 tmux windows):
  python -u exp_param_sensitivity.py --param alpha --param mu --gpu 0   # not supported, use shell chain
  bash run_param_sensitivity_parallel.sh  # 2-window: alpha+mu | lam1+lam2
"""
import os
import sys
import json
import argparse
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import (
    set_seed,
    import_and_load_data,
    preprocess_data,
    train_pgnr,
    LR_MAP,
)


DATASETS = ["Leaves", "LandUse_21"]
NOISE_RATES = [0.00, 0.30, 0.50]
SEEDS = [2024, 2025, 2026, 2027, 2028]
NOISE_TYPE = "IDN"

DEFAULT = {
    'alpha': 0.5,
    'mu': 0.9,
    'lam1': 0.5,
    'lam2': 0.5,
}

# One-at-a-time grids for alpha, momentum, and two loss weights.
SWEEPS = {
    'alpha': [0.0, 0.25, 0.5, 0.75, 1.0],
    'mu':    [0.5, 0.6, 0.7, 0.8, 0.9],
    'lam1':  [0.1, 0.3, 0.5, 0.7, 1.0],
    'lam2':  [0.1, 0.3, 0.5, 0.7, 1.0],
}
PARAM_CHOICES = list(SWEEPS.keys())

PARAM_TO_ARG = {
    'alpha': 'score_alpha',
    'mu': 'proto_mu',
    'lam1': 'lam_scl',
    'lam2': 'lam_pcl',
}


def get_data_root():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "NLC-main", "dataset", "dataset_NLC_AAAI2024",
    )


def get_device(gpu=None):
    import torch
    if gpu is not None and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_train_args(dataset, noise_ratio, overrides):
    """Namespace matching main.py defaults + sensitivity overrides."""
    kwargs = dict(DEFAULT)
    kwargs.update(overrides)
    return SimpleNamespace(
        dataset=dataset,
        noise_type=NOISE_TYPE,
        noise_ratio=noise_ratio,
        epochs=150,
        warm_epoch=20,
        batch_size=128,
        n_z=128,
        lr=LR_MAP.get(dataset, 0.001),
        tau=0.1,
        lam_scl=kwargs['lam1'],
        lam_pcl=kwargs['lam2'],
        T_ramp=30.0,
        proto_mu=kwargs['mu'],
        score_alpha=kwargs['alpha'],
        patience=30,
        quiet=True,
        num_class=None,
    )


def partial_result_path(param_name, output_dir=None):
    out_dir = output_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(out_dir, f"param_sensitivity_{param_name}.json")


def merged_result_path(output_dir=None):
    out_dir = output_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(out_dir, "param_sensitivity_results.json")


def serialize_results(results):
    serializable = {}
    for pn in results:
        serializable[pn] = {}
        for ds in results[pn]:
            serializable[pn][ds] = {}
            for nr in results[pn][ds]:
                serializable[pn][ds][str(nr)] = {}
                for val in results[pn][ds][nr]:
                    entry = results[pn][ds][nr][val]
                    serializable[pn][ds][str(nr)][str(val)] = {
                        'mean': entry['mean'], 'std': entry['std'],
                    }
    return serializable


def save_results(results, save_path):
    with open(save_path, 'w') as f:
        json.dump(serialize_results(results), f, indent=2)
    print(f"Results saved to {save_path}", flush=True)


def noise_label(nr):
    return f"{int(nr * 100)}%"


def print_summary(results, param_names):
    print(f"\n{'='*70}", flush=True)
    print("PARAMETER SENSITIVITY SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    for param_name in param_names:
        param_values = SWEEPS[param_name]
        print(f"\n--- {param_name} ---", flush=True)
        header = f"{'Dataset':<12} {'Noise':<6} " + "".join(f"{str(v):<8}" for v in param_values)
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for ds in DATASETS:
            for nr in NOISE_RATES:
                row = f"{ds:<12} {noise_label(nr):<6} "
                for val in param_values:
                    m = results[param_name][ds][nr][val]['mean']
                    row += f"{m:<8.2f}"
                print(row, flush=True)


def run_single(dataset, noise_ratio, seed, overrides, device):
    set_seed(seed)
    data_path = os.path.join(get_data_root(), dataset)
    X, Y_true, Y_noisy = import_and_load_data(data_path, NOISE_TYPE, noise_ratio)
    (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
     n_input, num_classes) = preprocess_data(X, Y_noisy, Y_true, train_ratio=0.8)

    set_seed(seed)
    train_args = build_train_args(dataset, noise_ratio, overrides)
    return train_pgnr(
        mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
        n_input, num_classes, device, train_args,
    )


# Run every dataset/noise/seed cell for one selected parameter.
def sweep_one_param(param_name, device, output_dir=None):
    param_values = SWEEPS[param_name]
    results = {param_name: {}}
    total_runs = len(param_values) * len(DATASETS) * len(NOISE_RATES) * len(SEEDS)
    done = 0

    print(f"Sweeping: {param_name} in {param_values}", flush=True)
    print(f"Protocol: main.py train_pgnr | Seeds: {SEEDS}", flush=True)
    print(f"Runs for this param: {total_runs} | Device: {device}", flush=True)
    print("=" * 70, flush=True)

    for ds in DATASETS:
        results[param_name][ds] = {}
        for nr in NOISE_RATES:
            results[param_name][ds][nr] = {}
            for val in param_values:
                overrides = dict(DEFAULT)
                overrides[param_name] = val
                accs = []
                for seed in SEEDS:
                    acc = run_single(ds, nr, seed, overrides, device)
                    accs.append(acc)
                    done += 1
                    print(f"    seed={seed} acc={acc:.2f}%", flush=True)

                mean_acc = float(np.mean(accs))
                std_acc = float(np.std(accs))
                results[param_name][ds][nr][val] = {
                    'mean': mean_acc, 'std': std_acc, 'all': accs,
                }
                print(
                    f"  {param_name}={val:<5} | {ds:<12} | noise={noise_label(nr):<4} | "
                    f"acc={mean_acc:.2f}±{std_acc:.2f}  [{done}/{total_runs}]",
                    flush=True,
                )
                save_results(results, partial_result_path(param_name, output_dir))

    print_summary(results, [param_name])
    return results


def merge_partial_results(output_dir=None):
    merged = {}
    missing = []
    for param_name in PARAM_CHOICES:
        path = partial_result_path(param_name, output_dir)
        if not os.path.exists(path):
            missing.append(param_name)
            continue
        with open(path) as f:
            merged[param_name] = json.load(f)[param_name]

    if missing:
        print(f"Missing partial results for: {', '.join(missing)}", flush=True)
        if not merged:
            return None

    save_path = merged_result_path(output_dir)
    with open(save_path, 'w') as f:
        json.dump(merged, f, indent=2)
    print(f"Merged results saved to {save_path}", flush=True)
    return merged


def parse_args():
    parser = argparse.ArgumentParser(
        description="ProtoAC parameter sensitivity (aligned with main.py)",
    )
    parser.add_argument(
        '--param', choices=PARAM_CHOICES + ['all'], default='all',
        help='Sweep one parameter or all sequentially',
    )
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--merge', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(__file__))

    if args.merge:
        merge_partial_results(output_dir)
        return

    device = get_device(args.gpu)
    param_names = PARAM_CHOICES if args.param == 'all' else [args.param]

    all_results = {}
    for param_name in param_names:
        print(f"\n{'#'*70}", flush=True)
        print(f"  Sweeping: {param_name}", flush=True)
        print(f"{'#'*70}", flush=True)
        all_results.update(sweep_one_param(param_name, device, output_dir))

    if args.param == 'all':
        save_results(all_results, merged_result_path(output_dir))
        print_summary(all_results, PARAM_CHOICES)


if __name__ == "__main__":
    main()
