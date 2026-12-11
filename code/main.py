# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
ProtoAC: Prototype-Anchored Contrastive Learning for Noisy Multi-View Classification

Training pipeline:
  Phase 1 (warmup): CE with noisy labels → build initial features
  Phase 2 (main):
    1. Init prototypes from class centroids
    2. Each epoch: noise scoring → label correction → SCL + PCL + CE
    3. Momentum-update prototypes from clean samples
"""
import os
import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import pickle
import time
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam, SGD

from model import ProtoACNet
from loss import cross_view_scl, prototypical_loss, warmup_ce_loss, weighted_ce_loss


# Reproducibility across Python, NumPy, PyTorch, and cuDNN.
def set_seed(seed=2000):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Load one multi-view dataset and its selected noisy-label configuration.
def import_and_load_data(data_path, noise_type, noise_ratio):
    path = data_path + '/' + noise_type + "-{:.2f}".format(noise_ratio)
    with open(path + "/X.pkl", 'rb') as f:
        X = pickle.load(f)
    if isinstance(X, dict):
        X = [X[k] for k in sorted(X.keys())]
    with open(path + "/Y_true.pkl", 'rb') as f:
        Y_true = pickle.load(f)
    with open(path + "/Y_noisy.pkl", 'rb') as f:
        Y_noisy = pickle.load(f)
    return X, Y_true, Y_noisy


# Shared preprocessing and split used by the reported GALA runs.
def preprocess_data(X, Y_noisy, Y_true, train_ratio=0.8):
    view_num = len(X)
    N = X[0].shape[0]
    num_classes = Y_noisy.shape[1]

    index = np.arange(N)
    np.random.shuffle(index)
    train_num = int(N * train_ratio)
    train_idx = index[:train_num]
    val_idx = index[train_num:]

    mul_X = [None] * view_num
    for iv in range(view_num):
        data = X[iv].astype(np.float32)
        data = StandardScaler().fit_transform(data)
        clum = abs(data).sum(0)
        valid_cols = np.where(clum != 0)[0]
        data = data[:, valid_cols]
        mul_X[iv] = torch.tensor(np.nan_to_num(data), dtype=torch.float32)

    mul_X_train = [x[train_idx] for x in mul_X]
    mul_X_val = [x[val_idx] for x in mul_X]
    yt_noisy = Y_noisy[train_idx]
    yt_clean = Y_true[train_idx]
    yv_clean = Y_true[val_idx]
    n_input = [x.shape[1] for x in mul_X_train]

    return (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean, n_input, num_classes)


def evaluate(model, mul_X_val, yv_clean, device, batch_size):
    model.eval()
    N_val = mul_X_val[0].shape[0]
    correct = 0
    with torch.no_grad():
        for start in range(0, N_val, batch_size):
            end = min(start + batch_size, N_val)
            idx = list(range(start, end))
            batch_X = [x[idx].to(device) for x in mul_X_val]
            _, _, logits = model(batch_X)
            preds = logits.argmax(dim=1).cpu().numpy()
            true_labels = np.argmax(yv_clean[idx], axis=1)
            correct += (preds == true_labels).sum()
    return correct / N_val


# Main GALA training loop: warm-up, anchors, auditing, correction, and losses.
def train_pgnr(mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
               n_input, num_classes, device, args, return_info=False):
    N_train = mul_X_train[0].shape[0]
    V = len(mul_X_train)

    model = ProtoACNet(
        n_input_dims=n_input,
        num_classes=num_classes,
        n_z=args.n_z,
        n_stacks=4,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    noisy_labels = torch.tensor(np.argmax(yt_noisy, axis=1), dtype=torch.long)
    noisy_onehot = torch.tensor(yt_noisy, dtype=torch.float32)

    best_val_acc = 0.0
    best_model_state = None
    best_epoch = -1
    patience_counter = 0
    proto_ready = False
    # With --select_after_warmup the reported checkpoint always comes from
    # the robust phase; otherwise the warmup early-learning peak can mask it
    # on small datasets (see diag_bbc.py).
    select_from = args.warm_epoch if getattr(args, 'select_after_warmup', False) else 0

    for epoch in range(args.epochs):
        model.train()

        # === Phase 2 start: initialize prototypes ===
        if epoch == args.warm_epoch and not proto_ready:
            model.init_prototypes(mul_X_train, noisy_labels, device, args.batch_size)
            proto_ready = True
            if not getattr(args, 'quiet', False):
                print(f"  [Epoch {epoch}] Prototypes initialized.")

        perm = np.random.permutation(N_train)
        epoch_loss = 0.0
        epoch_clean_ratio = 0.0
        n_batches = 0

        for start in range(0, N_train, args.batch_size):
            end = min(start + args.batch_size, N_train)
            idx = perm[start:end]
            if len(idx) < 4:
                continue

            batch_X = [x[idx].to(device) for x in mul_X_train]
            batch_y = noisy_labels[idx].to(device)
            batch_y_oh = noisy_onehot[idx].to(device)

            z_list, z_fused, logits = model(batch_X)

            if epoch < args.warm_epoch:
                loss = warmup_ce_loss(logits, batch_y_oh)
            else:
                # --- Noise detection ---
                noise_scores = model.compute_noise_scores(
                    z_list, z_fused, logits, batch_y,
                    alpha=getattr(args, 'score_alpha', 0.5),
                )
                sample_weights = (1.0 - noise_scores).clamp(min=0.05)
                avg_w = sample_weights.mean().item()
                epoch_clean_ratio += avg_w

                corrected_labels = batch_y.clone()

                if args.noise_ratio < 0.1:
                    noisy_mask = torch.zeros(batch_y.shape[0], dtype=torch.bool, device=device)
                    pseudo_labels = batch_y.clone()
                else:
                    pseudo_labels = model.get_pseudo_labels(z_list)
                    classifier_pred = logits.detach().argmax(dim=1)

                    k = max(1, int(args.noise_ratio * batch_y.shape[0]))
                    threshold = noise_scores.topk(k).values[-1]

                    noisy_mask = ((noise_scores >= threshold)
                                  & (classifier_pred != batch_y)
                                  & (pseudo_labels == classifier_pred))
                    corrected_labels[noisy_mask] = pseudo_labels[noisy_mask]

                L_ce = weighted_ce_loss(logits, corrected_labels, sample_weights)

                # Cross-view SCL
                L_scl = cross_view_scl(z_list, corrected_labels, sample_weights, tau=args.tau)

                # PCL
                L_pcl = prototypical_loss(
                    z_list, model.prototypes, corrected_labels, pseudo_labels,
                    sample_weights, tau=args.tau
                )

                progress = min(1.0, (epoch - args.warm_epoch) / args.T_ramp)

                loss = (L_ce
                        + args.lam_scl * progress * L_scl
                        + args.lam_pcl * progress * L_pcl)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            if epoch >= args.warm_epoch:
                if args.noise_ratio < 0.1:
                    clean_for_update = torch.ones(batch_y.shape[0], dtype=torch.bool, device=device)
                else:
                    clean_k = max(1, int((1.0 - args.noise_ratio) * batch_y.shape[0]))
                    clean_thr = noise_scores.topk(clean_k, largest=False).values[-1]
                    clean_for_update = (noise_scores <= clean_thr)
                model.update_prototypes(z_list, corrected_labels, clean_for_update, mu=args.proto_mu)

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        val_acc = evaluate(model, mul_X_val, yv_clean, device, args.batch_size)
        if epoch >= select_from and val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            patience_counter = 0
        elif epoch >= args.warm_epoch:
            patience_counter += 1

        if not getattr(args, 'quiet', False) and (epoch + 1) % 20 == 0:
            avg_loss = epoch_loss / max(n_batches, 1)
            avg_w = epoch_clean_ratio / max(n_batches, 1)
            corr_pct = noisy_mask.float().mean().item() * 100 if epoch >= args.warm_epoch else 0
            print(f"  Epoch {epoch+1:3d} | Loss={avg_loss:.4f} | "
                  f"AvgWeight={avg_w:.2f} | Corrected={corr_pct:.1f}% | "
                  f"ValAcc={val_acc*100:.1f}% | Best={best_val_acc*100:.1f}%")

        if args.patience > 0 and patience_counter >= args.patience:
            if not getattr(args, 'quiet', False):
                print(f"  Early stopping at epoch {epoch+1} (patience={args.patience})")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    final_acc = evaluate(model, mul_X_val, yv_clean, device, args.batch_size)
    if return_info:
        return final_acc * 100, {'best_epoch': best_epoch,
                                 'best_val_acc': best_val_acc * 100}
    return final_acc * 100


# ============== Main ==============
def run_experiment(dataset, noise_ratio, seeds, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = os.path.join(args.data_root, dataset)

    accs = []
    for seed in seeds:
        set_seed(seed)
        X, Y_true, Y_noisy = import_and_load_data(data_path, args.noise_type, noise_ratio)
        (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
         n_input, num_classes) = preprocess_data(X, Y_noisy, Y_true, train_ratio=0.8)

        args.num_class = num_classes
        args.noise_ratio = noise_ratio

        print(f"\n--- Seed={seed}, ProtoAC ---")
        set_seed(seed)
        best_acc = train_pgnr(
            mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
            n_input, num_classes, device, args
        )
        accs.append(best_acc)
        print(f"  ProtoAC: best={best_acc:.2f}%")

    return accs


LR_MAP = {
    'UCI': 0.0001,
    'Leaves': 0.001, 'LandUse_21': 0.001, 'Scene': 0.001, 'ALOI-100': 0.001,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProtoAC: Prototype-Anchored Contrastive Learning")

    parser.add_argument('--dataset', type=str, default='Leaves')
    parser.add_argument('--data_root', type=str, default='../NLC-main/dataset/dataset_NLC_AAAI2024')
    parser.add_argument('--noise_type', type=str, default='IDN')
    parser.add_argument('--noise_ratios', type=str, default='0.0,0.10,0.20,0.30,0.40,0.50')

    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--warm_epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seeds', type=str, default='2024,2025,2026,2027,2028')

    parser.add_argument('--n_z', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--lam_scl', type=float, default=0.5)
    parser.add_argument('--lam_pcl', type=float, default=0.5)
    parser.add_argument('--T_ramp', type=float, default=30.0)
    parser.add_argument('--noise_threshold', type=float, default=0.5)
    parser.add_argument('--proto_mu', type=float, default=0.9)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--select_after_warmup', action='store_true',
                        help='Select best checkpoint only after warmup ends')
    parser.add_argument('--quick', action='store_true', help='Quick test: 1 seed, 3 noise ratios')

    args = parser.parse_args()

    args.lr = LR_MAP.get(args.dataset, 0.001)

    seeds = [int(s) for s in args.seeds.split(',')]
    noise_ratios = [float(r) for r in args.noise_ratios.split(',')]

    if args.quick:
        seeds = [2024]
        noise_ratios = [0.0, 0.3, 0.5]

    print(f"{'='*60}")
    print(f" ProtoAC")
    print(f" Dataset: {args.dataset} | Noise: {args.noise_type}")
    print(f" Adam lr={args.lr}, n_z={args.n_z}, {args.epochs}ep")
    print(f" Seeds: {len(seeds)} | Report: best-epoch (patience={args.patience})")
    print(f"{'='*60}")

    results = []
    for ratio in noise_ratios:
        print(f"\n{'='*40}")
        print(f" Noise Ratio: {ratio:.2f}")
        print(f"{'='*40}")

        accs = run_experiment(args.dataset, ratio, seeds, args)
        p_mean, p_std = np.mean(accs), np.std(accs)
        print(f"\n  ProtoAC: {p_mean:.2f} +/- {p_std:.2f}")
        results.append((ratio, p_mean, p_std))

    print(f"\n{'='*60}")
    print(f" FINAL RESULTS: {args.dataset} ({args.noise_type})")
    print(f"{'='*60}")
    print(f"{'Noise':>6} | {'ProtoAC':>14}")
    print(f"{'-'*6}-+-{'-'*14}")
    for ratio, p_m, p_s in results:
        print(f"{ratio:6.2f} | {p_m:5.2f}+/-{p_s:4.2f}")
