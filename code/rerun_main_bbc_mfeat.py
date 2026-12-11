# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Rerun GALA main-table results for BBC and Mfeat (all 6 noise rates, 5 seeds)
with the post-warmup checkpoint-selection protocol.

Rationale: at high noise on these two datasets the global-best checkpoint
falls inside the shared warmup trajectory (see diag_bbc.py), so the reported
number does not reflect the robust phase. The other four datasets verified
post-warmup best epochs at 50% noise (worst case) and need no rerun.

Output: main_rerun_bbc_mfeat.json + RESULT lines in stdout.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import (set_seed, import_and_load_data, preprocess_data, train_pgnr)


# Reproduce the post-warm-up checkpoint protocol for BBC and Mfeat.
def make_args(noise_ratio):
    return argparse.Namespace(
        epochs=150, warm_epoch=20, batch_size=128, n_z=128,
        lr=0.001, tau=0.1, lam_scl=0.5, lam_pcl=0.5, T_ramp=30.0,
        proto_mu=0.9, patience=30, noise_ratio=noise_ratio,
        quiet=True, select_after_warmup=True,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "NLC-main", "dataset", "dataset_NLC_AAAI2024")

    datasets = ['BBC', 'Mfeat']
    noise_ratios = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    seeds = [2024, 2025, 2026, 2027, 2028]

    save_path = os.path.join(os.path.dirname(__file__), 'main_rerun_bbc_mfeat.json')
    results = {}
    if os.path.exists(save_path):
        with open(save_path) as f:
            results = json.load(f)

    total = len(datasets) * len(noise_ratios) * len(seeds)
    done = 0
    t0 = time.time()
    print(f"GALA main rerun (select_after_warmup) | {total} runs | device={device}",
          flush=True)

    for ds in datasets:
        results.setdefault(ds, {})
        data_path = os.path.join(data_root, ds)
        for nr in noise_ratios:
            key = f"{nr:.2f}"
            if key in results[ds] and len(results[ds][key].get('all', [])) == len(seeds):
                done += len(seeds)
                print(f"[Skip] {ds} nr={key} already complete.", flush=True)
                continue

            accs, best_epochs = [], []
            for seed in seeds:
                set_seed(seed)
                X, Y_true, Y_noisy = import_and_load_data(data_path, "IDN", nr)
                (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
                 n_input, num_classes) = preprocess_data(X, Y_noisy, Y_true)

                args = make_args(nr)
                set_seed(seed)
                acc, info = train_pgnr(
                    mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
                    n_input, num_classes, device, args, return_info=True)
                accs.append(acc)
                best_epochs.append(info['best_epoch'])
                done += 1
                eta = (time.time() - t0) / done * (total - done)
                print(f"[{done:3d}/{total}] {ds} nr={key} seed={seed} | "
                      f"acc={acc:.2f}% | best_epoch={info['best_epoch']} | "
                      f"ETA {eta/60:.0f}min", flush=True)

            results[ds][key] = {
                'mean': float(np.mean(accs)),
                'std': float(np.std(accs)),
                'all': accs,
                'best_epochs': best_epochs,
            }
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"RESULT|GALA|{ds}|{key}|{np.mean(accs):.2f}|{np.std(accs):.2f}",
                  flush=True)

    print("\n=== Summary (vs old main table) ===")
    old = {
        'BBC':   {'0.00': 98.10, '0.10': 96.35, '0.20': 94.01,
                  '0.30': 87.45, '0.40': 82.19, '0.50': 71.09},
        'Mfeat': {'0.00': 99.35, '0.10': 98.70, '0.20': 98.25,
                  '0.30': 97.85, '0.40': 96.70, '0.50': 92.15},
    }
    for ds in datasets:
        for nr in noise_ratios:
            key = f"{nr:.2f}"
            if key in results[ds]:
                m = results[ds][key]['mean']
                print(f"  {ds} nr={key}: {m:.2f} (old {old[ds][key]:.2f}, "
                      f"delta {m - old[ds][key]:+.2f}) "
                      f"best_epochs={results[ds][key]['best_epochs']}")
    print("ALL MAIN RERUNS DONE")


if __name__ == "__main__":
    main()
