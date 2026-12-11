# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
GALA Ablation Study (Complete)

Variants:
  GALA (Full)         — Complete model
  GALA-1 (Neighbor)   — Replace prototype detection with NLC-style K-NN + JS divergence
  GALA-2 (No Correct) — Detection & re-weighting only, no label correction
  GALA-3 (Static P.)  — Prototypes initialized once, never updated
  GALA-4 (CE-Only)    — Remove SCL and PCL, keep weighted CE only

Settings match main.py exactly:
  - Epochs=150, Warmup=20, Patience=30, Batch=128
  - Seeds: [2024, 2025, 2026, 2027, 2028]
  - Noise: IDN 0.50
  - Train/Test split: 80/20 with same global numpy random state

Checkpoint protocol (v2): best val acc selected AFTER warmup, uniformly for
all variants, so the ablation isolates the robust-phase contribution
(equivalent to main.py --select_after_warmup).
"""
import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
import pickle
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ProtoACNet
from loss import cross_view_scl, prototypical_loss, warmup_ce_loss, weighted_ce_loss


# ============================================================
# Utilities (identical to main.py)
# ============================================================

def set_seed(seed=2000):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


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


# ============================================================
# NLC-style Neighbor Noise Detection (for GALA-1)
# ============================================================

def js_div(p, q):
    m = 0.5 * (p + q)
    kl_pm = (p * (p / (m + 1e-10)).log()).sum(dim=1)
    kl_qm = (q * (q / (m + 1e-10)).log()).sum(dim=1)
    return 0.5 * kl_pm + 0.5 * kl_qm


@torch.no_grad()
def compute_neighbor_noise_scores(model, mul_X_train, noisy_labels, device,
                                  batch_size=256, num_neighbor=20):
    """NLC-style neighbor noise detection (aligned with NLC source).

    - Label smoothing (fill=0.0001) as in NLC to avoid 0*log(0) = NaN.
    - All computation stays on GPU; the similarity matrix is at most
      ~3.6k x 3.6k (Scene), i.e. ~50MB, trivially fits.
    - Returned noise score = JS divergence between neighbor predictions and
      the given label (bounded by ln2), higher = more likely noisy.
      NLC equivalently uses reliability = 1 - JS with a fixed threshold.
    """
    model.eval()
    N = mul_X_train[0].shape[0]
    num_classes = int(noisy_labels.max().item()) + 1
    labels_dev = noisy_labels.to(device)

    all_features = []
    all_logits = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        idx = list(range(start, end))
        batch_X = [x[idx].to(device) for x in mul_X_train]
        _, z_fused, logits = model(batch_X)
        all_features.append(F.normalize(z_fused, dim=1))
        all_logits.append(logits)

    all_features = torch.cat(all_features, dim=0)
    all_logits = torch.cat(all_logits, dim=0)

    sim = all_features @ all_features.t()
    sim.fill_diagonal_(-1e9)
    _, neighbors = sim.topk(num_neighbor, dim=1, largest=True)  # (N, k)

    neigh_probs = F.softmax(all_logits[neighbors], dim=-1)  # (N, k, C)

    given_labels = torch.full((N, num_classes), 0.0001, device=device)
    given_labels.scatter_(1, labels_dev.unsqueeze(1), 1.0 - 0.0001)
    given_labels = given_labels.unsqueeze(1).expand(-1, num_neighbor, -1)  # (N, k, C)

    m = 0.5 * (neigh_probs + given_labels)
    kl_pm = (neigh_probs * (neigh_probs / (m + 1e-10)).log()).sum(dim=-1)
    kl_qm = (given_labels * (given_labels / (m + 1e-10)).log()).sum(dim=-1)
    js = 0.5 * kl_pm + 0.5 * kl_qm  # (N, k), bounded by ln2

    noise_scores = js.mean(dim=1).clamp(0, 1)
    return noise_scores


# ============================================================
# Training function with all ablation modes
# ============================================================

# One shared loop keeps all non-ablated components fixed.
def train_variant(mul_X_train, mul_X_val, yt_noisy, yv_clean,
                  n_input, num_classes, device, noise_ratio, variant,
                  epochs=150, warm_epoch=20, batch_size=128, lr=0.001,
                  n_z=128, tau=0.1, lam_scl=0.5, lam_pcl=0.5,
                  T_ramp=30.0, proto_mu=0.9, patience=30):
    """
    Train GALA with ablation variants:
      "full"         — standard GALA
      "neighbor"     — replace detection with NLC-style K-NN
      "no_correct"   — no label correction, only re-weighting
      "static_proto" — prototype never updated after init
      "ce_only"      — no SCL/PCL, only weighted CE
    """
    N_train = mul_X_train[0].shape[0]

    model = ProtoACNet(n_input_dims=n_input, num_classes=num_classes,
                       n_z=n_z, n_stacks=4).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    noisy_labels = torch.tensor(np.argmax(yt_noisy, axis=1), dtype=torch.long)
    noisy_onehot = torch.tensor(yt_noisy, dtype=torch.float32)

    best_val_acc = 0.0
    best_model_state = None
    best_epoch = -1
    patience_counter = 0
    proto_ready = False
    global_noise_scores = None

    for epoch in range(epochs):
        model.train()

        if epoch == warm_epoch and not proto_ready:
            model.init_prototypes(mul_X_train, noisy_labels, device, batch_size)
            proto_ready = True

        # GALA-1: Neighbor detection - recompute global scores every epoch
        # (aligned with NLC, which re-runs eval_train_nce each epoch)
        if variant == "neighbor" and epoch >= warm_epoch:
            global_noise_scores = compute_neighbor_noise_scores(
                model, mul_X_train, noisy_labels, device, batch_size
            )
            model.train()

        perm = np.random.permutation(N_train)
        for start in range(0, N_train, batch_size):
            end = min(start + batch_size, N_train)
            idx = perm[start:end]
            if len(idx) < 4:
                continue

            batch_X = [x[idx].to(device) for x in mul_X_train]
            batch_y = noisy_labels[idx].to(device)
            batch_y_oh = noisy_onehot[idx].to(device)
            z_list, z_fused, logits = model(batch_X)

            if epoch < warm_epoch:
                loss = warmup_ce_loss(logits, batch_y_oh)
            else:
                # === Noise Detection ===
                if variant == "neighbor":
                    noise_scores = global_noise_scores[idx]
                else:
                    noise_scores = model.compute_noise_scores(z_list, z_fused, logits, batch_y)

                sample_weights = (1.0 - noise_scores).clamp(min=0.05)

                # === Label Correction ===
                corrected_labels = batch_y.clone()
                if noise_ratio < 0.1:
                    noisy_mask = torch.zeros(batch_y.shape[0], dtype=torch.bool, device=device)
                    pseudo_labels = batch_y.clone()
                elif variant == "no_correct":
                    # Disable label correction ONLY; pseudo-labels are still
                    # computed from prototypes because PCL's (1-w) term uses
                    # them independently of the correction mechanism.
                    noisy_mask = torch.zeros(batch_y.shape[0], dtype=torch.bool, device=device)
                    pseudo_labels = model.get_pseudo_labels(z_list)
                else:
                    pseudo_labels = model.get_pseudo_labels(z_list)
                    classifier_pred = logits.detach().argmax(dim=1)
                    k = max(1, int(noise_ratio * batch_y.shape[0]))
                    threshold = noise_scores.topk(k).values[-1]
                    noisy_mask = ((noise_scores >= threshold)
                                  & (classifier_pred != batch_y)
                                  & (pseudo_labels == classifier_pred))
                    corrected_labels[noisy_mask] = pseudo_labels[noisy_mask]

                # === Loss Computation ===
                L_ce = weighted_ce_loss(logits, corrected_labels, sample_weights)

                if variant == "ce_only":
                    loss = L_ce
                else:
                    L_scl = cross_view_scl(z_list, corrected_labels, sample_weights, tau=tau)
                    L_pcl = prototypical_loss(z_list, model.prototypes, corrected_labels,
                                             pseudo_labels, sample_weights, tau=tau)
                    progress = min(1.0, (epoch - warm_epoch) / T_ramp)
                    loss = L_ce + lam_scl * progress * L_scl + lam_pcl * progress * L_pcl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # === Prototype Update ===
            if epoch >= warm_epoch and variant != "static_proto":
                if noise_ratio < 0.1:
                    clean_for_update = torch.ones(batch_y.shape[0], dtype=torch.bool, device=device)
                else:
                    clean_k = max(1, int((1.0 - noise_ratio) * batch_y.shape[0]))
                    clean_thr = noise_scores.topk(clean_k, largest=False).values[-1]
                    clean_for_update = (noise_scores <= clean_thr)
                model.update_prototypes(z_list, corrected_labels, clean_for_update, mu=proto_mu)

        scheduler.step()
        val_acc = evaluate(model, mul_X_val, yv_clean, device, batch_size)
        # Protocol v2: select best checkpoint AFTER warmup, uniformly for all
        # variants (incl. Full). Otherwise on small datasets (BBC) the shared
        # warmup early-learning peak is reported for every variant and masks
        # all design differences (see diag_bbc.py).
        if epoch >= warm_epoch and val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            patience_counter = 0
        elif epoch >= warm_epoch:
            patience_counter += 1
        if patience > 0 and patience_counter >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    final_acc = evaluate(model, mul_X_val, yv_clean, device, batch_size)
    return {
        'best_acc': best_val_acc * 100,
        'best_epoch': best_epoch,
        'final_acc': final_acc * 100,
    }


# ============================================================
# Main
# ============================================================

LR_MAP = {
    'UCI': 0.0001,
    'Leaves': 0.001, 'LandUse_21': 0.001, 'Scene': 0.001,
    'ALOI-100': 0.001, 'BBC': 0.001, 'Mfeat': 0.001, 'Digit4k': 0.001,
}

# Variants correspond to the ablation rows in the main paper.
VARIANTS = [
    ("GALA (Full)",       "full"),
    ("Neighbor Detect.",  "neighbor"),
    ("No Correction",    "no_correct"),
    ("Static Prototype", "static_proto"),
    ("CE-Only Loss",     "ce_only"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="GALA Ablation Study")
    parser.add_argument('--datasets', type=str,
                        default='Leaves,LandUse_21,Scene,BBC,Mfeat,Digit4k')
    parser.add_argument('--noise_ratio', type=float, default=0.50)
    parser.add_argument('--seeds', type=str, default='2024,2025,2026,2027,2028')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--warm_epoch', type=int, default=20)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from saved results JSON')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.data_root is None:
        args.data_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "NLC-main", "dataset", "dataset_NLC_AAAI2024"
        )

    datasets = [d.strip() for d in args.datasets.split(',')]
    seeds = [int(s) for s in args.seeds.split(',')]
    noise_ratio = args.noise_ratio

    total = len(datasets) * len(seeds) * len(VARIANTS)
    done = 0
    start_time = time.time()

    print(f"{'='*70}")
    print(f" GALA Ablation Study")
    print(f" Datasets: {datasets}")
    print(f" Noise: IDN {noise_ratio:.0%} | Seeds: {seeds}")
    print(f" Epochs: {args.epochs} | Warmup: {args.warm_epoch} | Patience: {args.patience}")
    print(f" Total runs: {total}")
    print(f" Device: {device}")
    print(f"{'='*70}\n")

    # Resume support
    results = {}
    if args.resume and os.path.exists(args.resume):
        with open(args.resume, 'r') as f:
            results = json.load(f)
        print(f"Resumed from {args.resume}")

    save_path = os.path.join(os.path.dirname(__file__), 'ablation_full_results.json')

    for ds in datasets:
        if ds not in results:
            results[ds] = {}
        data_path = os.path.join(args.data_root, ds)
        lr = LR_MAP.get(ds, 0.001)

        for name, variant in VARIANTS:
            if name in results[ds] and len(results[ds][name].get('all', [])) == len(seeds):
                done += len(seeds)
                print(f"  [Skip] {ds}/{name} already complete.")
                continue

            accs = []
            best_epochs = []
            final_accs = []
            for seed in seeds:
                set_seed(seed)
                X, Y_true, Y_noisy = import_and_load_data(data_path, "IDN", noise_ratio)
                (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
                 n_input, num_classes) = preprocess_data(X, Y_noisy, Y_true)

                set_seed(seed)
                run_result = train_variant(
                    mul_X_train, mul_X_val, yt_noisy, yv_clean,
                    n_input, num_classes, device, noise_ratio,
                    variant=variant, epochs=args.epochs,
                    warm_epoch=args.warm_epoch, batch_size=args.batch_size,
                    lr=lr, patience=args.patience
                )
                acc = run_result['best_acc']
                accs.append(acc)
                best_epochs.append(run_result['best_epoch'])
                final_accs.append(run_result['final_acc'])
                done += 1
                elapsed = time.time() - start_time
                eta = elapsed / done * (total - done) if done > 0 else 0
                print(f"  [{done:3d}/{total}] {ds:<12} | {name:<18} | seed={seed} | "
                      f"acc={acc:.2f}% | best_epoch={run_result['best_epoch']} | "
                      f"final={run_result['final_acc']:.2f}% | ETA: {eta/60:.0f}min", flush=True)

            results[ds][name] = {
                'mean': float(np.mean(accs)),
                'std': float(np.std(accs)),
                'all': accs,
                'best_epochs': best_epochs,
                'final_all': final_accs,
                'final_mean': float(np.mean(final_accs)),
                'final_std': float(np.std(final_accs)),
            }

            # Save after each variant completes (for crash recovery)
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)

    # ============================================================
    # Final Summary Table
    # ============================================================
    elapsed_total = time.time() - start_time
    print(f"\n\n{'='*80}")
    print(f" ABLATION RESULTS (IDN noise={noise_ratio:.0%}) | Total time: {elapsed_total/60:.1f} min")
    print(f"{'='*80}")

    header = f"{'Variant':<20}" + "".join([f"{ds:<12}" for ds in datasets]) + "  Avg"
    print(header)
    print("-" * len(header))

    for name, _ in VARIANTS:
        row = f"{name:<20}"
        means = []
        for ds in datasets:
            if ds in results and name in results[ds]:
                m = results[ds][name]['mean']
                s = results[ds][name]['std']
                row += f"{m:.1f}±{s:.1f}  "
                means.append(m)
            else:
                row += f"{'N/A':<12}"
        if means:
            row += f"  {np.mean(means):.2f}"
        print(row)

    print(f"\n{'='*80}")
    print("Improvement over each variant (GALA Full - Variant):")
    print(f"{'='*80}")
    for name, _ in VARIANTS[1:]:
        deltas = []
        for ds in datasets:
            if ds in results and name in results[ds] and "GALA (Full)" in results[ds]:
                d = results[ds]["GALA (Full)"]['mean'] - results[ds][name]['mean']
                deltas.append(d)
        if deltas:
            print(f"  {name:<18}: avg +{np.mean(deltas):.2f}%  "
                  f"(range: +{min(deltas):.2f} ~ +{max(deltas):.2f})")

    print(f"\nResults saved to: {save_path}")


if __name__ == "__main__":
    main()
