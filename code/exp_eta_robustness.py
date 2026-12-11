# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Eta robustness experiment — strictly aligned with ProtoAC main.py protocol.

Decouples η (percentile threshold used in training) from the TRUE noise rate:
data is loaded at the true noise rate, while train_args.noise_ratio = η.
Oracle point (η == true noise rate) must reproduce main-table numbers.

Protocol (identical to exp_param_sensitivity.py / main.py):
  - set_seed -> import_and_load_data -> preprocess_data (full-data scaler,
    zero-column removal, int(N*0.8) split)
  - set_seed again before training
  - epochs=150, warm=20, batch=128, lr per LR_MAP, tau=0.1,
    lam1=lam2=0.5, T_ramp=30, mu=0.9, alpha=0.5, patience=30
  - best-val checkpoint from epoch 0 (same as main table for Leaves/LandUse)

NOTE: train_pgnr disables detection/correction when noise_ratio < 0.1,
so η=0.0 at true 0% noise is exactly the main-table configuration.
"""
import os
import sys
import json
import argparse
import time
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
SEEDS = [2024, 2025, 2026, 2027, 2028]
NOISE_TYPE = "IDN"

# true noise rate -> eta values to sweep (oracle = true rate itself)
# Correction-budget grids used by the supplementary robustness table.
ETA_VALUES = {
    0.00: [0.0, 0.1, 0.2, 0.3, 0.5],
    0.30: [0.1, 0.2, 0.3, 0.4, 0.5],
    0.50: [0.3, 0.4, 0.5, 0.6, 0.7],
}
TRUE_NOISE_RATES = list(ETA_VALUES.keys())


def get_data_root():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "NLC-main", "dataset", "dataset_NLC_AAAI2024",
    )


def build_train_args(dataset, eta):
    """Namespace matching main.py defaults; noise_ratio carries η, not true rate."""
    return SimpleNamespace(
        dataset=dataset,
        noise_type=NOISE_TYPE,
        noise_ratio=eta,
        epochs=150,
        warm_epoch=20,
        batch_size=128,
        n_z=128,
        lr=LR_MAP.get(dataset, 0.001),
        tau=0.1,
        lam_scl=0.5,
        lam_pcl=0.5,
        T_ramp=30.0,
        proto_mu=0.9,
        score_alpha=0.5,
        patience=30,
        quiet=True,
        num_class=None,
    )


# Run one dataset/noise/budget/seed cell.
def run_single(dataset, true_nr, eta, seed, device):
    set_seed(seed)
    data_path = os.path.join(get_data_root(), dataset)
    X, Y_true, Y_noisy = import_and_load_data(data_path, NOISE_TYPE, true_nr)
    (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
     n_input, num_classes) = preprocess_data(X, Y_noisy, Y_true, train_ratio=0.8)

    set_seed(seed)
    train_args = build_train_args(dataset, eta)
    return train_pgnr(
        mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
        n_input, num_classes, device, train_args,
    )


def result_path(output_dir=None, filename="eta_robustness_results.json"):
    out_dir = output_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(out_dir, filename)


def save_results(results, path):
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="GALA eta robustness (aligned with main.py)")
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--datasets', default=','.join(DATASETS),
                        help='Comma-separated dataset names')
    parser.add_argument('--true-rates', default='0.00,0.30,0.50',
                        help='Comma-separated true noise rates (keys of ETA_VALUES)')
    parser.add_argument('--output-file', default='eta_robustness_results.json')
    cli = parser.parse_args()

    datasets = [d.strip() for d in cli.datasets.split(',') if d.strip()]
    true_rates = [float(r) for r in cli.true_rates.split(',')]
    for r in true_rates:
        assert r in ETA_VALUES, f"true rate {r} has no eta grid defined"

    import torch
    if cli.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{cli.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = result_path(cli.output_dir, cli.output_file)
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming from {out_path}", flush=True)
    total = len(datasets) * sum(len(ETA_VALUES[r]) for r in true_rates) * len(SEEDS)
    done = 0
    t0 = time.time()

    print(f"Eta robustness | datasets={datasets} | true_nr={true_rates}", flush=True)
    print(f"Protocol: main.py train_pgnr (best-val from epoch 0) | Seeds: {SEEDS}", flush=True)
    print(f"Total runs: {total} | Device: {device}", flush=True)
    print("=" * 78, flush=True)

    for ds in datasets:
        results.setdefault(ds, {})
        for true_nr in true_rates:
            nr_key = f"{true_nr:.2f}"
            results[ds].setdefault(nr_key, {})
            for eta in ETA_VALUES[true_nr]:
                eta_key = f"{eta:.2f}"
                prev = results[ds][nr_key].get(eta_key)
                if prev is not None and len(prev.get('all', [])) == len(SEEDS):
                    done += len(SEEDS)
                    print(f"  [Skip] {ds} true_nr={nr_key} eta={eta_key} already complete.", flush=True)
                    continue
                accs = []
                for seed in SEEDS:
                    acc = run_single(ds, true_nr, eta, seed, device)
                    accs.append(acc)
                    done += 1
                    elapsed = time.time() - t0
                    rem = elapsed / done * (total - done)
                    print(f"  [{done:3d}/{total}] {ds:<12} | true_nr={true_nr:.2f} "
                          f"eta={eta:.2f} | seed={seed} | acc={acc:.2f}% "
                          f"| ETA: {rem/60:.0f}min", flush=True)

                mark = "  <-- oracle" if abs(eta - true_nr) < 1e-9 else ""
                results[ds][nr_key][eta_key] = {
                    'mean': float(np.mean(accs)),
                    'std': float(np.std(accs)),
                    'all': accs,
                }
                print(f"  => {ds} true_nr={true_nr:.2f} eta={eta:.2f}: "
                      f"{np.mean(accs):.2f}±{np.std(accs):.2f}{mark}", flush=True)
                save_results(results, out_path)

    print(f"\nResults saved to {out_path}", flush=True)

    print("\n" + "=" * 78, flush=True)
    print(" ETA ROBUSTNESS SUMMARY", flush=True)
    print("=" * 78, flush=True)
    for ds in datasets:
        for true_nr in true_rates:
            nr_key = f"{true_nr:.2f}"
            print(f"\n{ds} | True noise = {true_nr:.0%}", flush=True)
            print(f"  {'η':>6} | Acc", flush=True)
            print(f"  {'-'*6}-+-{'-'*18}", flush=True)
            for eta in ETA_VALUES[true_nr]:
                r = results[ds][nr_key][f"{eta:.2f}"]
                marker = "  <-- oracle" if abs(eta - true_nr) < 1e-9 else ""
                print(f"  {eta:>6.2f} | {r['mean']:.2f}±{r['std']:.2f}{marker}", flush=True)
    print("\nDONE eta_robustness", flush=True)


if __name__ == '__main__':
    main()
