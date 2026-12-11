# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Mechanism Analysis — Noise Score Separability + Label Purification Dynamics.

Only GALA Full.  Per-epoch metrics:
  - Detection AUC (Full / Proto-only / Cls-only)
  - Working Label Purity
  - Correction Precision
  - Val Acc

Saves JSON for tables + raw scores (npz) at best epoch for future plotting.
"""
import os, sys, json, random, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ProtoACNet
from loss import cross_view_scl, prototypical_loss, warmup_ce_loss, weighted_ce_loss


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data(data_root, dataset, noise_ratio):
    path = os.path.join(data_root, dataset, f'IDN-{noise_ratio:.2f}')
    with open(os.path.join(path, 'X.pkl'), 'rb') as f:
        X = pickle.load(f)
    if isinstance(X, dict):
        X = [X[k] for k in sorted(X.keys())]
    with open(os.path.join(path, 'Y_true.pkl'), 'rb') as f:
        Y_true = pickle.load(f)
    with open(os.path.join(path, 'Y_noisy.pkl'), 'rb') as f:
        Y_noisy = pickle.load(f)
    return X, Y_true, Y_noisy


def preprocess(X, Y_noisy, Y_true, train_ratio=0.8):
    V = len(X)
    N = X[0].shape[0]
    num_classes = Y_noisy.shape[1]
    idx = np.arange(N)
    np.random.shuffle(idx)
    tr = int(N * train_ratio)
    train_idx, val_idx = idx[:tr], idx[tr:]

    mul_X = []
    for v in range(V):
        d = X[v].astype(np.float32)
        d = StandardScaler().fit_transform(d)
        valid = np.where(abs(d).sum(0) != 0)[0]
        d = d[:, valid]
        mul_X.append(torch.tensor(np.nan_to_num(d), dtype=torch.float32))

    mul_train = [x[train_idx] for x in mul_X]
    mul_val = [x[val_idx] for x in mul_X]
    n_input = [x.shape[1] for x in mul_train]
    return (mul_train, mul_val,
            Y_noisy[train_idx], Y_true[train_idx], Y_true[val_idx],
            n_input, num_classes)


def evaluate(model, mul_val, yv_clean, device, bs=256):
    model.eval()
    N = mul_val[0].shape[0]
    correct = 0
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(s + bs, N)
            bX = [x[s:e].to(device) for x in mul_val]
            _, _, logits = model(bX)
            preds = logits.argmax(1).cpu().numpy()
            correct += (preds == np.argmax(yv_clean[s:e], axis=1)).sum()
    return correct / N


@torch.no_grad()
def compute_all_scores(model, mul_train, noisy_labels, device, bs=256):
    """Compute Full/Proto/Cls noise scores for all training samples."""
    model.eval()
    N = mul_train[0].shape[0]
    V = model.num_views
    all_full, all_proto, all_cls = [], [], []

    for s in range(0, N, bs):
        e = min(s + bs, N)
        bX = [x[s:e].to(device) for x in mul_train]
        by = noisy_labels[s:e].to(device)
        z_list, z_fused, logits = model(bX)
        B = by.shape[0]

        per_view = torch.zeros(B, V, device=device)
        for v in range(V):
            z_norm = F.normalize(z_list[v].detach(), dim=1)
            sim = z_norm @ model.prototypes[v].t()
            d_own = 1.0 - sim[torch.arange(B), by]
            sim_m = sim.clone()
            sim_m[torch.arange(B), by] = -1e9
            d_near = 1.0 - sim_m.max(dim=1).values
            per_view[:, v] = d_own / (d_own + d_near + 1e-8)
        proto_score = per_view.mean(dim=1)

        probs = F.softmax(logits.detach(), dim=1)
        cls_score = 1.0 - probs[torch.arange(B), by]

        full_score = 0.5 * proto_score + 0.5 * cls_score

        all_full.append(full_score.cpu())
        all_proto.append(proto_score.cpu())
        all_cls.append(cls_score.cpu())

    model.train()
    return (torch.cat(all_full).numpy(),
            torch.cat(all_proto).numpy(),
            torch.cat(all_cls).numpy())


# Export per-sample audit scores and label-quality diagnostics.
def run_one(seed, dataset, data_root, device, noise_ratio=0.5, epochs=100,
            warm_epoch=20, batch_size=128, lr=0.001, n_z=128, tau=0.1,
            lam_scl=0.5, lam_pcl=0.5, T_ramp=30.0, proto_mu=0.9):
    set_seed(seed)
    X, Y_true, Y_noisy = load_data(data_root, dataset, noise_ratio)
    (mul_train, mul_val, yt_noisy, yt_clean, yv_clean,
     n_input, num_classes) = preprocess(X, Y_noisy, Y_true)

    set_seed(seed)
    N = mul_train[0].shape[0]
    noisy_labels = torch.tensor(np.argmax(yt_noisy, axis=1), dtype=torch.long)
    true_labels = torch.tensor(np.argmax(yt_clean, axis=1), dtype=torch.long)
    noise_mask = (noisy_labels != true_labels).numpy()
    noisy_onehot = torch.tensor(yt_noisy, dtype=torch.float32)

    working_labels = noisy_labels.clone()

    model = ProtoACNet(n_input_dims=n_input, num_classes=num_classes,
                       n_z=n_z, n_stacks=4).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5)

    proto_ready = False
    best_val_acc = 0.0
    best_epoch = -1
    best_raw = None
    epoch_records = []

    for epoch in range(epochs):
        model.train()
        if epoch == warm_epoch and not proto_ready:
            model.init_prototypes(mul_train, noisy_labels, device, batch_size)
            proto_ready = True

        perm = np.random.permutation(N)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            idx = perm[s:e]
            if len(idx) < 4:
                continue
            bX = [x[idx].to(device) for x in mul_train]
            by = noisy_labels[idx].to(device)
            by_oh = noisy_onehot[idx].to(device)
            z_list, z_fused, logits = model(bX)

            if epoch < warm_epoch:
                loss = warmup_ce_loss(logits, by_oh)
            else:
                scores = model.compute_noise_scores(z_list, z_fused, logits, by)
                weights = (1.0 - scores).clamp(min=0.05)
                corrected = by.clone()
                pseudo = model.get_pseudo_labels(z_list)
                cls_pred = logits.detach().argmax(1)
                k = max(1, int(noise_ratio * by.shape[0]))
                thr = scores.topk(k).values[-1]
                mask = ((scores >= thr) & (cls_pred != by) & (pseudo == cls_pred))
                corrected[mask] = pseudo[mask]

                working_labels[idx[mask.cpu()]] = pseudo[mask].cpu()

                L_ce = weighted_ce_loss(logits, corrected, weights)
                L_scl = cross_view_scl(z_list, corrected, weights, tau=tau)
                L_pcl = prototypical_loss(z_list, model.prototypes,
                                          corrected, pseudo, weights, tau=tau)
                prog = min(1.0, (epoch - warm_epoch) / T_ramp)
                loss = L_ce + lam_scl * prog * L_scl + lam_pcl * prog * L_pcl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            if epoch >= warm_epoch and noise_ratio >= 0.1:
                ck = max(1, int((1.0 - noise_ratio) * by.shape[0]))
                cthr = scores.topk(ck, largest=False).values[-1]
                clean_up = (scores <= cthr)
                model.update_prototypes(z_list, corrected, clean_up, mu=proto_mu)

        scheduler.step()

        # --- Per-epoch diagnostics ---
        rec = {'epoch': epoch + 1}

        val_acc = evaluate(model, mul_val, yv_clean, device, batch_size)
        rec['val_acc'] = round(val_acc * 100, 2)

        # Cls-only AUC always available
        model.eval()
        cls_scores_all = []
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                bX = [x[s:e].to(device) for x in mul_train]
                by = noisy_labels[s:e].to(device)
                _, _, logits = model(bX)
                probs = F.softmax(logits.detach(), dim=1)
                cls_s = 1.0 - probs[torch.arange(by.shape[0]), by]
                cls_scores_all.append(cls_s.cpu().numpy())
        model.train()
        cls_scores_np = np.concatenate(cls_scores_all)
        rec['auc_cls'] = round(float(roc_auc_score(noise_mask, cls_scores_np)), 4)

        if proto_ready:
            full_s, proto_s, _ = compute_all_scores(
                model, mul_train, noisy_labels, device, batch_size)
            rec['auc_full'] = round(float(roc_auc_score(noise_mask, full_s)), 4)
            rec['auc_proto'] = round(float(roc_auc_score(noise_mask, proto_s)), 4)
            rec['gap_full'] = round(
                float(full_s[noise_mask].mean() - full_s[~noise_mask].mean()), 4)
        else:
            rec['auc_full'] = None
            rec['auc_proto'] = None
            rec['gap_full'] = None

        # Working label purity
        wl = working_labels.numpy()
        tl = true_labels.numpy()
        purity = (wl == tl).mean()
        rec['purity'] = round(float(purity), 4)

        # Correction precision
        changed = (wl != noisy_labels.numpy())
        n_changed = int(changed.sum())
        if n_changed > 0:
            n_right = int((wl[changed] == tl[changed]).sum())
            rec['corr_precision'] = round(n_right / n_changed, 4)
            rec['n_corrected'] = n_changed
        else:
            rec['corr_precision'] = None
            rec['n_corrected'] = 0

        epoch_records.append(rec)

        # Track best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            if proto_ready:
                best_raw = {
                    'full_scores': full_s,
                    'proto_scores': proto_s,
                    'cls_scores': cls_scores_np,
                }

    result = {
        'epochs': epoch_records,
        'best_epoch': best_epoch,
        'best_val_acc': round(best_val_acc * 100, 2),
        'true_labels': true_labels.numpy().tolist(),
        'noisy_labels': noisy_labels.numpy().tolist(),
        'noise_mask': noise_mask.tolist(),
    }
    return result, best_raw


# ===================================================================
DATASETS = ['Leaves', 'Mfeat', 'LandUse_21', 'Scene', 'BBC', 'Digit4k']
SEEDS = [2024, 2025, 2026, 2027, 2028]
LR_MAP = {'UCI': 0.0001, 'Leaves': 0.001, 'Mfeat': 0.001,
           'LandUse_21': 0.001, 'Scene': 0.001, 'BBC': 0.001,
           'Digit4k': 0.001, 'ALOI-100': 0.001}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default=','.join(DATASETS))
    parser.add_argument('--seeds', type=str,
                        default=','.join(str(s) for s in SEEDS))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--noise_ratio', type=float, default=0.50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--data_root', type=str,
                        default='../NLC-main/dataset/dataset_NLC_AAAI2024')
    parser.add_argument('--resume', type=str, default=None)
    pa = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets = [d.strip() for d in pa.datasets.split(',')]
    seeds = [int(s) for s in pa.seeds.split(',')]
    total = len(datasets) * len(seeds)
    done = 0
    t0_all = time.time()

    save_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(save_dir, 'mechanism_analysis_results.json')
    raw_dir = os.path.join(save_dir, 'mechanism_analysis_raw')
    os.makedirs(raw_dir, exist_ok=True)

    results = {}
    if pa.resume and os.path.exists(pa.resume):
        with open(pa.resume) as f:
            results = json.load(f)
        print(f"Resumed from {pa.resume}")

    print(f"{'='*70}")
    print(f" Mechanism Analysis")
    print(f" Datasets: {datasets}")
    print(f" Seeds: {seeds} | Epochs: {pa.epochs} | Noise: {pa.noise_ratio}")
    print(f" Device: {device} | Total runs: {total}")
    print(f"{'='*70}\n")

    for ds in datasets:
        if ds not in results:
            results[ds] = {}
        for seed in seeds:
            sk = str(seed)
            if sk in results[ds]:
                done += 1
                print(f"  [Skip] {ds}/seed={seed}")
                continue

            t0 = time.time()
            lr = LR_MAP.get(ds, 0.001)
            res, best_raw = run_one(
                seed, ds, pa.data_root, device,
                noise_ratio=pa.noise_ratio, epochs=pa.epochs,
                batch_size=pa.batch_size, lr=lr)

            # Save raw scores
            if best_raw is not None:
                np.savez_compressed(
                    os.path.join(raw_dir, f'{ds}_seed{seed}_best.npz'),
                    full_scores=best_raw['full_scores'],
                    proto_scores=best_raw['proto_scores'],
                    cls_scores=best_raw['cls_scores'],
                    noise_mask=np.array(res['noise_mask']),
                    true_labels=np.array(res['true_labels']),
                    noisy_labels=np.array(res['noisy_labels']))

            # Keep JSON light: remove large arrays
            res_light = {k: v for k, v in res.items()
                         if k not in ('true_labels', 'noisy_labels', 'noise_mask')}
            results[ds][sk] = res_light

            done += 1
            elapsed = time.time() - t0_all
            eta = elapsed / done * (total - done) if done > 0 else 0
            ep = res['epochs'][-1]
            auc_str = f"{ep.get('auc_full','N/A')}"
            print(f"  [{done:3d}/{total}] {ds:<12} seed={seed} | "
                  f"AUC={auc_str} Purity={ep['purity']:.2f} "
                  f"ValAcc={ep['val_acc']:.1f}% | "
                  f"{time.time()-t0:.0f}s | ETA: {eta/60:.0f}min", flush=True)

            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)

    elapsed_total = time.time() - t0_all
    print(f"\n{'='*70}")
    print(f" Done! {elapsed_total/60:.1f} min | Saved: {save_path}")
    print(f"{'='*70}")

    plot_results(results, datasets, save_dir)


# ===================================================================
def plot_results(results, datasets, save_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_ds = len(datasets)
    cols = min(n_ds, 3)
    rows = (n_ds + cols - 1) // cols

    # --- Figure 1: Detection AUC ---
    fig1, axes1 = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), squeeze=False)
    fig1.suptitle('Noise Score Detection AUC @ 50% IDN', fontsize=14, fontweight='bold')

    for i, ds in enumerate(datasets):
        ax = axes1[i // cols, i % cols]
        if ds not in results:
            continue
        seeds_data = results[ds]
        seeds_list = sorted(seeds_data.keys())
        n_ep = len(seeds_data[seeds_list[0]]['epochs'])
        epochs_arr = np.arange(1, n_ep + 1)

        for key, label, color, ls in [
            ('auc_full',  'Full (proto+cls)', '#2171b5', '-'),
            ('auc_proto', 'Proto-only',       '#e6550d', '--'),
            ('auc_cls',   'Cls-only',         '#31a354', ':'),
        ]:
            all_vals = []
            for s in seeds_list:
                vals = [ep.get(key) for ep in seeds_data[s]['epochs']]
                vals = [v if v is not None else np.nan for v in vals]
                all_vals.append(vals)
            arr = np.array(all_vals)
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
            valid = ~np.isnan(mean)
            ax.plot(epochs_arr[valid], mean[valid], color=color, lw=2, ls=ls, label=label)
            ax.fill_between(epochs_arr[valid],
                            (mean-std)[valid], (mean+std)[valid],
                            color=color, alpha=0.12)

        ax.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.5, label='Random')
        ax.axvline(20, color='red', ls='--', lw=0.8, alpha=0.5)
        ax.set_title(ds, fontsize=12)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Detection AUC')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.4, 1.02)

    for j in range(i + 1, rows * cols):
        axes1[j // cols, j % cols].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = os.path.join(save_dir, 'mechanism_auc_curves.png')
    plt.savefig(p1, dpi=150)
    plt.close()
    print(f"  Saved {p1}")

    # --- Figure 2: Purification Dynamics ---
    fig2, axes2 = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), squeeze=False)
    fig2.suptitle('Label Purification Dynamics @ 50% IDN', fontsize=14, fontweight='bold')

    for i, ds in enumerate(datasets):
        ax = axes2[i // cols, i % cols]
        if ds not in results:
            continue
        seeds_data = results[ds]
        seeds_list = sorted(seeds_data.keys())
        n_ep = len(seeds_data[seeds_list[0]]['epochs'])
        epochs_arr = np.arange(1, n_ep + 1)

        for key, label, color, ls in [
            ('auc_full', 'Detection AUC',     '#2171b5', '-'),
            ('purity',   'Label Purity',       '#e6550d', '-'),
            ('val_acc',  'Val Acc / 100',      '#31a354', '-'),
        ]:
            all_vals = []
            for s in seeds_list:
                vals = [ep.get(key) for ep in seeds_data[s]['epochs']]
                vals = [v if v is not None else np.nan for v in vals]
                if key == 'val_acc':
                    vals = [v / 100 if not np.isnan(v) else np.nan for v in vals]
                all_vals.append(vals)
            arr = np.array(all_vals)
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
            valid = ~np.isnan(mean)
            ax.plot(epochs_arr[valid], mean[valid], color=color, lw=2, ls=ls, label=label)
            ax.fill_between(epochs_arr[valid],
                            (mean-std)[valid], (mean+std)[valid],
                            color=color, alpha=0.12)

        ax.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.5, label='Initial purity')
        ax.axvline(20, color='red', ls='--', lw=0.8, alpha=0.5)
        ax.set_title(ds, fontsize=12)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value (0-1)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.3, 1.02)

    for j in range(i + 1, rows * cols):
        axes2[j // cols, j % cols].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p2 = os.path.join(save_dir, 'mechanism_purification_dynamics.png')
    plt.savefig(p2, dpi=150)
    plt.close()
    print(f"  Saved {p2}")


if __name__ == '__main__':
    main()
