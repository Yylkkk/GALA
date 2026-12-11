# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Mechanism Quality Curves — Detection AUC / Correction / Val Acc per epoch.

Three methods (each with its own official code):
  GALA (ours)  — prototype-based hybrid noise score
  NLC          — KNN + JS divergence reliability
  TMNR         — per-sample noise transition matrix

Datasets: Leaves, Mfeat, LandUse_21   |  Noise: IDN 50%  |  100 epochs
Seeds: [2024, 2025, 2026, 2027, 2028]

Output: mechanism_curves_results.json  +  mechanism_curves_{dataset}.png
"""
import os
import sys
import json
import math
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------
def set_seed(seed=2000):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_data_root():
    return os.path.join(ROOT, "NLC-main", "dataset", "dataset_NLC_AAAI2024")


# ===================================================================
#  GALA
# ===================================================================
sys.path.insert(0, os.path.join(ROOT, "ProtoAC"))
from model import ProtoACNet
from loss import cross_view_scl, prototypical_loss, warmup_ce_loss, weighted_ce_loss


def _load_data_gala(data_path, noise_ratio):
    import pickle
    path = data_path + '/IDN-{:.2f}'.format(noise_ratio)
    with open(path + "/X.pkl", 'rb') as f:
        X = pickle.load(f)
    if isinstance(X, dict):
        X = [X[k] for k in sorted(X.keys())]
    with open(path + "/Y_true.pkl", 'rb') as f:
        Y_true = pickle.load(f)
    with open(path + "/Y_noisy.pkl", 'rb') as f:
        Y_noisy = pickle.load(f)
    return X, Y_true, Y_noisy


def _preprocess_gala(X, Y_noisy, Y_true, train_ratio=0.8):
    view_num = len(X)
    N = X[0].shape[0]
    num_classes = Y_noisy.shape[1]
    index = np.arange(N)
    np.random.shuffle(index)
    train_num = int(N * train_ratio)
    train_idx, val_idx = index[:train_num], index[train_num:]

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
    return mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean, n_input, num_classes


def _evaluate(model, mul_X_val, yv_clean, device, batch_size):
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


@torch.no_grad()
def _gala_full_diag(model, mul_X_train, noisy_labels, noise_mask, device,
                    batch_size=256):
    model.eval()
    N = mul_X_train[0].shape[0]
    scores = torch.zeros(N)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        idx = list(range(start, end))
        batch_X = [x[idx].to(device) for x in mul_X_train]
        batch_y = noisy_labels[idx].to(device)
        z_list, z_fused, logits = model(batch_X)
        scores[start:end] = model.compute_noise_scores(
            z_list, z_fused, logits, batch_y).cpu()
    model.train()
    s_np = scores.numpy()
    nm_np = noise_mask.numpy()
    auc = roc_auc_score(nm_np, s_np)
    return {
        'det_auc': float(auc),
        'score_clean_mean': float(scores[~noise_mask].mean()),
        'score_noisy_mean': float(scores[noise_mask].mean()),
    }


# Record epoch-wise GALA detection evidence for the motivation figure.
def run_gala(seed, data_path, device, noise_ratio=0.5, epochs=100,
             warm_epoch=20, batch_size=128, lr=0.001, n_z=128, tau=0.1,
             lam_scl=0.5, lam_pcl=0.5, T_ramp=30.0, proto_mu=0.9):
    set_seed(seed)
    X, Y_true, Y_noisy = _load_data_gala(data_path, noise_ratio)
    (mul_X_train, mul_X_val, yt_noisy, yt_clean, yv_clean,
     n_input, num_classes) = _preprocess_gala(X, Y_noisy, Y_true)

    set_seed(seed)
    N_train = mul_X_train[0].shape[0]
    noisy_labels = torch.tensor(np.argmax(yt_noisy, axis=1), dtype=torch.long)
    true_labels = torch.tensor(np.argmax(yt_clean, axis=1), dtype=torch.long)
    noise_mask = (noisy_labels != true_labels)
    noisy_onehot = torch.tensor(yt_noisy, dtype=torch.float32)

    model = ProtoACNet(n_input_dims=n_input, num_classes=num_classes,
                       n_z=n_z, n_stacks=4).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5)

    hist = {'val_acc': [], 'det_auc': [], 'n_corrected': [],
            'correction_acc': [], 'score_clean_mean': [], 'score_noisy_mean': []}

    proto_ready = False
    for epoch in range(epochs):
        model.train()
        if epoch == warm_epoch and not proto_ready:
            model.init_prototypes(mul_X_train, noisy_labels, device, batch_size)
            proto_ready = True

        n_corr_epoch = 0
        n_corr_right = 0

        perm = np.random.permutation(N_train)
        for start in range(0, N_train, batch_size):
            end = min(start + batch_size, N_train)
            idx = perm[start:end]
            if len(idx) < 4:
                continue
            batch_X = [x[idx].to(device) for x in mul_X_train]
            batch_y = noisy_labels[idx].to(device)
            batch_y_true = true_labels[idx].to(device)
            batch_y_oh = noisy_onehot[idx].to(device)
            z_list, z_fused, logits = model(batch_X)

            if epoch < warm_epoch:
                loss = warmup_ce_loss(logits, batch_y_oh)
            else:
                noise_scores = model.compute_noise_scores(
                    z_list, z_fused, logits, batch_y)
                sample_weights = (1.0 - noise_scores).clamp(min=0.05)
                corrected_labels = batch_y.clone()
                pseudo_labels = model.get_pseudo_labels(z_list)
                classifier_pred = logits.detach().argmax(dim=1)
                k = max(1, int(noise_ratio * batch_y.shape[0]))
                threshold = noise_scores.topk(k).values[-1]
                noisy_mask_b = ((noise_scores >= threshold)
                                & (classifier_pred != batch_y)
                                & (pseudo_labels == classifier_pred))
                corrected_labels[noisy_mask_b] = pseudo_labels[noisy_mask_b]

                n_corr_epoch += int(noisy_mask_b.sum().item())
                n_corr_right += int((pseudo_labels[noisy_mask_b]
                                     == batch_y_true[noisy_mask_b]).sum().item())

                L_ce = weighted_ce_loss(logits, corrected_labels, sample_weights)
                L_scl = cross_view_scl(z_list, corrected_labels,
                                       sample_weights, tau=tau)
                L_pcl = prototypical_loss(z_list, model.prototypes,
                                          corrected_labels, pseudo_labels,
                                          sample_weights, tau=tau)
                progress = min(1.0, (epoch - warm_epoch) / T_ramp)
                loss = L_ce + lam_scl * progress * L_scl + lam_pcl * progress * L_pcl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            if epoch >= warm_epoch:
                clean_k = max(1, int((1.0 - noise_ratio) * batch_y.shape[0]))
                clean_thr = noise_scores.topk(clean_k, largest=False).values[-1]
                clean_for_update = (noise_scores <= clean_thr)
                model.update_prototypes(z_list, corrected_labels,
                                        clean_for_update, mu=proto_mu)

        scheduler.step()
        val_acc = _evaluate(model, mul_X_val, yv_clean, device, batch_size)
        hist['val_acc'].append(float(val_acc * 100))
        hist['n_corrected'].append(n_corr_epoch)
        hist['correction_acc'].append(
            n_corr_right / n_corr_epoch if n_corr_epoch > 0 else None)

        if epoch >= warm_epoch:
            diag = _gala_full_diag(model, mul_X_train, noisy_labels,
                                   noise_mask, device)
            hist['det_auc'].append(diag['det_auc'])
            hist['score_clean_mean'].append(diag['score_clean_mean'])
            hist['score_noisy_mean'].append(diag['score_noisy_mean'])
        else:
            hist['det_auc'].append(None)
            hist['score_clean_mean'].append(None)
            hist['score_noisy_mean'].append(None)

    return hist


# ===================================================================
#  NLC (official code) — import via importlib to avoid name collisions
# ===================================================================
NLC_ROOT = os.path.join(ROOT, "NLC-main")

import importlib.util as _ilu

def _load_module(name, filepath):
    spec = _ilu.spec_from_file_location(name, filepath)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _load_nlc_modules():
    """Load NLC modules with NLC_ROOT at front of sys.path so internal
    imports (from loss import Loss, from model import ...) resolve correctly."""
    _saved_path = sys.path[:]
    _saved_modules = {k: v for k, v in sys.modules.items()
                      if k in ('loss', 'model', 'utils')}
    for k in ('loss', 'model', 'utils'):
        sys.modules.pop(k, None)

    sys.path.insert(0, NLC_ROOT)
    try:
        import loss as _nlc_loss
        import model as _nlc_model
        import utils as _nlc_utils
        return _nlc_model, _nlc_utils, _nlc_loss
    finally:
        sys.path[:] = _saved_path
        for k in ('loss', 'model', 'utils'):
            sys.modules.pop(k, None)
        sys.modules.update(_saved_modules)

_nlc_model_mod, _nlc_utils_mod, _nlc_loss_mod = _load_nlc_modules()

NLC_DICNet     = _nlc_model_mod.DICNet
eval_train_nce = _nlc_utils_mod.eval_train_nce
nlc_train      = _nlc_utils_mod.train
nlc_test       = _nlc_utils_mod.test
NLC_Loss       = _nlc_loss_mod.Loss


def _preprocess_nlc(X, Y_noisy, Y_true, args):
    """NLC-style preprocessing (mirrors NLC-main/main.py exactly)."""
    view_num = len(X)
    N = X[0].shape[0]
    label = Y_noisy
    label_clean = Y_true
    Ndata, args.Nlabel = label.shape
    args.N_z = args.Nlabel

    folds_data = np.ones((N, view_num))
    indexstart = list(range(N))
    random.shuffle(indexstart)
    folds_sample_index = np.array([indexstart])

    indexperm = folds_sample_index
    train_num = math.ceil(Ndata * 0.8)
    train_index = indexperm[0, :train_num] - 1
    val_num = Ndata - train_num
    val_index = indexperm[0, train_num:train_num + val_num] - 1

    WE = folds_data
    mul_X = [None] * view_num
    for iv in range(view_num):
        mul_X[iv] = np.copy(X[iv]).astype(np.float32)
        WEiv = WE[:, iv]
        ind_1 = np.where(WEiv == 1)[0]
        mul_X[iv][ind_1, :] = StandardScaler().fit_transform(mul_X[iv][ind_1, :])
        clum = abs(mul_X[iv]).sum(0)
        ind_11 = np.where(clum != 0)[0]
        mul_X[iv] = torch.Tensor(np.nan_to_num(mul_X[iv][:, ind_11]))

    WE = torch.Tensor(WE)
    mul_X_train = [xiv[train_index] for xiv in mul_X]
    mul_X_val = [xiv[val_index] for xiv in mul_X]
    WE_val = WE[val_index]
    args.n_input = [xiv.shape[1] for xiv in mul_X]

    yt_noisy = np.copy(label[train_index])
    yv_label = np.copy(label[val_index])
    yt_clean = np.copy(label_clean[train_index])
    yv_clean = np.copy(label_clean[val_index])

    return (mul_X_train, mul_X_val, WE, WE_val,
            yt_noisy, yv_label, yt_clean, yv_clean, args)


def run_nlc(seed, data_path, device, noise_ratio=0.5, epochs=100,
            warm_epoch=20, batch_size=128, dataset_name="Leaves"):
    import pickle
    set_seed(seed)

    path = data_path + '/IDN-{:.2f}'.format(noise_ratio)
    with open(path + "/X.pkl", 'rb') as f:
        X = pickle.load(f)
    with open(path + "/Y_true.pkl", 'rb') as f:
        Y_true = pickle.load(f)
    with open(path + "/Y_noisy.pkl", 'rb') as f:
        Y_noisy = pickle.load(f)

    class Args:
        pass
    args = Args()
    args.batch_size = batch_size
    args.epochs = epochs
    args.warm_epoch = warm_epoch
    args.AE_shuffle = True
    args.alpha = 0.7
    args.momentumkl = 0.9
    args.num_neighbor = 20
    args.threshold_sver = 0.45
    args.threshold_scor = 0.6
    args.knn_threshold = 0
    args.high_scor = 0.95
    args.correct = True
    args.mixup = True
    args.beta = 0.01 if dataset_name == "Caltech101" else 0.1
    # NLC official: lrkl=0.05 for Leaves/Scene/LandUse_21/ALOI
    if dataset_name in ("Leaves", "Scene", "LandUse_21", "ALOI-100", "BBC"):
        args.lrkl = 0.05
        args.lrkl1 = 0.001
    else:
        args.lrkl = 0.001
        args.lrkl1 = 0.001

    (mul_X_train, mul_X_val, WE, WE_val,
     yt_noisy, yv_label, yt_clean, yv_clean, args) = _preprocess_nlc(
        X, Y_noisy, Y_true, args)

    num_classes = args.Nlabel
    args.num_class = num_classes
    N_train = mul_X_train[0].shape[0]

    noisy_labels_int = np.argmax(yt_noisy, axis=1)
    true_labels_int = np.argmax(yt_clean, axis=1)
    noise_mask_np = (noisy_labels_int != true_labels_int)

    loss_fn = lambda pred, target, model: (
        nn.CrossEntropyLoss(reduction='mean')(pred, target)
        + 0.01 * sum(torch.sum(p ** 2) for p in model.parameters()))
    loss_model = NLC_Loss(args.alpha, device)

    model = NLC_DICNet(n_stacks=4, n_input=args.n_input,
                       n_z=args.N_z, Nlabel=args.Nlabel).to(device)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0.0)

    optimizer = SGD(model.parameters(), lr=args.lrkl, momentum=args.momentumkl)
    optimizer1 = SGD(model.parameters(), lr=args.lrkl1, momentum=args.momentumkl)

    yt_label_correct = yt_noisy.copy()

    hist = {'val_acc': [], 'det_auc': [], 'n_corrected': [],
            'correction_acc': [], 'score_clean_mean': [], 'score_noisy_mean': []}

    for epoch in range(epochs):
        model.train()
        index_array = np.arange(N_train)
        if args.AE_shuffle:
            np.random.shuffle(index_array)

        noisy_label_cur = np.argmax(yt_label_correct, axis=1)
        n_corr = 0
        n_corr_right = 0

        if epoch < warm_epoch:
            nlc_train(epoch, mul_X_train, yt_clean, yt_label_correct, args,
                      model, device, optimizer, loss_model, loss_fn, WE,
                      index_array)
            hist['det_auc'].append(None)
            hist['score_clean_mean'].append(None)
            hist['score_noisy_mean'].append(None)
            hist['n_corrected'].append(0)
            hist['correction_acc'].append(None)
        else:
            prob, calibrated_labels, pseudo_noise_ratio = eval_train_nce(
                model, device, mul_X_train, WE,
                np.argmax(yt_label_correct, axis=1),
                args.batch_size, args.num_class, args, args.num_neighbor)

            sver_scores = 1.0 - prob
            auc = roc_auc_score(noise_mask_np, sver_scores)
            hist['det_auc'].append(float(auc))
            hist['score_clean_mean'].append(
                float(sver_scores[~noise_mask_np].mean()))
            hist['score_noisy_mean'].append(
                float(sver_scores[noise_mask_np].mean()))

            if args.correct:
                old_labels = np.argmax(yt_label_correct, axis=1)
                calibrated_labels_np = np.array(calibrated_labels)
                changed = (old_labels != calibrated_labels_np)
                n_corr = int(changed.sum())
                n_corr_right = int(
                    (calibrated_labels_np[changed] == true_labels_int[changed]).sum())

                calibrated_labels_t = torch.tensor(calibrated_labels_np)
                given_labels = torch.full(
                    size=(N_train, num_classes), fill_value=0, dtype=float)
                given_labels.scatter_(
                    dim=1, index=torch.unsqueeze(calibrated_labels_t, dim=1),
                    value=1.0)
                yt_label_correct = given_labels.numpy()

            hist['n_corrected'].append(n_corr)
            hist['correction_acc'].append(
                n_corr_right / n_corr if n_corr > 0 else None)

            nlc_train(epoch, mul_X_train, yt_clean, yt_label_correct, args,
                      model, device, optimizer1, loss_model, loss_fn, WE,
                      index_array)

        val_loss, val_acc = nlc_test(
            epoch, mul_X_val, yv_clean, yv_label, args,
            model, device, optimizer, loss_model, loss_fn, WE_val, index_array)
        hist['val_acc'].append(float(val_acc * 100))

    return hist


# ===================================================================
#  TMNR (official code) — import via importlib to avoid name collisions
# ===================================================================
TMNR_ROOT = os.path.join(ROOT, "TMNR-main")

def _load_tmnr_modules():
    _saved_path = sys.path[:]
    _saved_modules = {k: v for k, v in sys.modules.items()
                      if k in ('loss', 'model', 'data')}
    for k in ('loss', 'model', 'data'):
        sys.modules.pop(k, None)

    sys.path.insert(0, TMNR_ROOT)
    try:
        import model as _tmnr_model
        import data as _tmnr_data
        return _tmnr_model, _tmnr_data
    finally:
        sys.path[:] = _saved_path
        for k in ('loss', 'model', 'data'):
            sys.modules.pop(k, None)
        sys.modules.update(_saved_modules)

_tmnr_model_mod, _tmnr_data_mod = _load_tmnr_modules()

TMNR = _tmnr_model_mod.TMNR
MultiViewDataset = _tmnr_data_mod.MultiViewDataset


def run_tmnr(seed, data_path, device, noise_ratio=0.5, epochs=100,
             batch_size=128, dataset_name="Leaves"):
    import pickle
    from torch.utils.data import DataLoader, Subset

    set_seed(seed)

    path = data_path + '/IDN-{:.2f}'.format(noise_ratio)
    with open(path + "/X.pkl", 'rb') as f:
        X = pickle.load(f)
    with open(path + "/Y_true.pkl", 'rb') as f:
        Y_true = pickle.load(f)
    with open(path + "/Y_noisy.pkl", 'rb') as f:
        Y_noisy = pickle.load(f)

    views = len(X)
    dims = [[X[v].shape[1]] for v in range(views)]
    classes_num = Y_noisy.shape[1]
    samples_num = Y_noisy.shape[0]
    Y_noisy_int = np.argmax(Y_noisy, axis=1)
    Y_true_int = np.argmax(Y_true, axis=1)

    index = np.arange(samples_num)
    np.random.shuffle(index)
    train_index = index[:int(samples_num * 0.8)]
    test_index = index[int(samples_num * 0.8):]
    N_train = len(train_index)

    noise_mask_train = (Y_noisy_int[train_index] != Y_true_int[train_index])
    true_labels_train = Y_true_int[train_index]

    ds = MultiViewDataset(dataset_name, X, Y_noisy, Y_true)
    train_dataset = Subset(ds, train_index)
    test_dataset = Subset(ds, test_index)
    bs = batch_size if samples_num >= 500 else 64
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_index),
                             shuffle=False)

    k = 5
    lamb = 0.01
    gamma = 10000
    lr = 0.001
    lambda_epochs = epochs

    similarity_matrix = torch.zeros(views, samples_num, samples_num).to(device)
    for v in range(views):
        Xv = torch.Tensor(X[v]).to(device)
        dist_sq = torch.cdist(Xv, Xv, p=2) ** 2
        similarity_matrix[v] = torch.exp(-dist_sq / 2)

    nearest_indices = torch.zeros(
        (views, samples_num, k), dtype=torch.long, device=device)
    Y_noisy_dev = torch.Tensor(Y_noisy_int).to(device)
    for i in range(views):
        for j in range(samples_num):
            sorted_idx = torch.argsort(
                similarity_matrix[i][j], descending=True)
            same_label = sorted_idx[Y_noisy_dev[sorted_idx] == Y_noisy_int[j]]
            if k + 1 <= same_label.shape[0]:
                nearest_indices[i, j, :k] = same_label[1:k + 1]
            else:
                n_same = same_label.shape[0]
                nearest_indices[i, j, :n_same - 1] = same_label[1:]
                nearest_indices[i, j, n_same - 1:] = same_label[-1]

    model = TMNR(classes_num, views, dims, samples_num, lambda_epochs,
                 similarity_matrix, nearest_indices)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model.to(device)

    hist = {'val_acc': [], 'det_auc': [], 'n_corrected': [],
            'correction_acc': [], 'score_clean_mean': [], 'score_noisy_mean': []}

    noisy_labels_train_prev = Y_noisy_int[train_index].copy()

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_Y, indexes, clean_Y in train_loader:
            batch_Y = batch_Y.long().to(device)
            for v_num in range(len(batch_X)):
                batch_X[v_num] = batch_X[v_num].to(device)
            evidences, evidence_a, loss = model(
                batch_X, batch_Y, indexes, epoch, lamb, gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            t = model.matrixes.detach()
            t = torch.clamp(t, min=0)
            normalized = t / t.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                model.matrixes.data = normalized
            del evidences, evidence_a
            torch.cuda.empty_cache()

        # --- Diagnostics: noise score from transition matrix ---
        with torch.no_grad():
            train_idx_t = torch.tensor(train_index, dtype=torch.long,
                                       device=device)
            noisy_labels_t = torch.tensor(
                Y_noisy_int[train_index], dtype=torch.long, device=device)
            noise_scores = torch.zeros(N_train, device=device)
            for v in range(views):
                mat_v = model.matrixes[v][train_idx_t]  # (N_train, K, K)
                diag_vals = mat_v[
                    torch.arange(N_train, device=device),
                    noisy_labels_t, noisy_labels_t]
                noise_scores += (1.0 - diag_vals)
            noise_scores /= views
            noise_scores_np = noise_scores.cpu().numpy()

        auc = roc_auc_score(noise_mask_train, noise_scores_np)
        hist['det_auc'].append(float(auc))
        hist['score_clean_mean'].append(
            float(noise_scores_np[~noise_mask_train].mean()))
        hist['score_noisy_mean'].append(
            float(noise_scores_np[noise_mask_train].mean()))

        # --- Correction tracking via transition matrix implicit relabeling ---
        with torch.no_grad():
            combined_evidence = torch.zeros(N_train, classes_num, device=device)
            model.eval()
            for batch_X, batch_Y, indexes, clean_Y in train_loader:
                for v_num in range(len(batch_X)):
                    batch_X[v_num] = batch_X[v_num].to(device)
                batch_Y = batch_Y.long().to(device)
                evid, evidence_a, _ = model(batch_X, batch_Y, indexes, 0)
                mask_idx = []
                for ii, gi in enumerate(indexes):
                    pos = np.where(train_index == gi.item())[0]
                    if len(pos) > 0:
                        mask_idx.append((ii, pos[0]))
                for ii, ti in mask_idx:
                    combined_evidence[ti] = evidence_a[ii]
                del evid, evidence_a
                torch.cuda.empty_cache()
            model.train()
            predicted_labels = combined_evidence.argmax(dim=1).cpu().numpy()

        changed = (predicted_labels != Y_noisy_int[train_index])
        n_corr = int(changed.sum())
        n_corr_right = int(
            (predicted_labels[changed] == true_labels_train[changed]).sum())
        hist['n_corrected'].append(n_corr)
        hist['correction_acc'].append(
            n_corr_right / n_corr if n_corr > 0 else None)

        # --- Val accuracy ---
        model.eval()
        correct, total = 0, 0
        for batch_X, batch_Y, indexes, clean_Y in test_loader:
            for v_num in range(len(batch_X)):
                batch_X[v_num] = batch_X[v_num].to(device)
            total += batch_Y.size(0)
            with torch.no_grad():
                batch_Y = batch_Y.long().to(device)
                clean_Y = clean_Y.to(device)
                _, evidence_a, _ = model(batch_X, batch_Y, indexes, 0)
                predicted = torch.argmax(evidence_a, dim=1)
                clean_Y_ind = torch.argmax(clean_Y, dim=1)
                correct += (predicted == clean_Y_ind).sum().item()
        hist['val_acc'].append(float(correct / total * 100))
        model.train()

    return hist


# ===================================================================
#  Main
# ===================================================================
DATASETS = ["Leaves", "Mfeat", "LandUse_21"]
SEEDS = [2024, 2025, 2026, 2027, 2028]
METHODS = ["GALA", "NLC", "TMNR"]
GALA_LR = {"Leaves": 0.001, "Mfeat": 0.001, "LandUse_21": 0.001}


def main():
    parser = argparse.ArgumentParser(description="Mechanism Quality Curves")
    parser.add_argument('--datasets', type=str, default=','.join(DATASETS))
    parser.add_argument('--methods', type=str, default=','.join(METHODS))
    parser.add_argument('--seeds', type=str,
                        default=','.join(str(s) for s in SEEDS))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--noise_ratio', type=float, default=0.50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--output', type=str, default='mechanism_curves_results.json')
    pargs = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = get_data_root()
    datasets = [d.strip() for d in pargs.datasets.split(',')]
    methods = [m.strip() for m in pargs.methods.split(',')]
    seeds = [int(s) for s in pargs.seeds.split(',')]

    total = len(datasets) * len(methods) * len(seeds)
    done = 0
    start_time = time.time()

    print(f"{'='*70}")
    print(f" Mechanism Quality Curves")
    print(f" Datasets: {datasets}  |  Methods: {methods}")
    print(f" Noise: IDN {pargs.noise_ratio:.0%}  |  Seeds: {seeds}")
    print(f" Epochs: {pargs.epochs}  |  Total runs: {total}")
    print(f" Device: {device}")
    print(f"{'='*70}\n")

    save_path = os.path.join(os.path.dirname(__file__), pargs.output)

    results = {}
    if pargs.resume and os.path.exists(pargs.resume):
        with open(pargs.resume, 'r') as f:
            results = json.load(f)
        print(f"Resumed from {pargs.resume}")

    for ds in datasets:
        if ds not in results:
            results[ds] = {}
        data_path = os.path.join(data_root, ds)

        for method in methods:
            if method not in results[ds]:
                results[ds][method] = {}

            for seed in seeds:
                seed_key = str(seed)
                if seed_key in results[ds][method]:
                    done += 1
                    print(f"  [Skip] {ds}/{method}/seed={seed}")
                    continue

                t0 = time.time()
                if method == "GALA":
                    hist = run_gala(seed, data_path, device,
                                   noise_ratio=pargs.noise_ratio,
                                   epochs=pargs.epochs,
                                   batch_size=pargs.batch_size,
                                   lr=GALA_LR.get(ds, 0.001))
                elif method == "NLC":
                    hist = run_nlc(seed, data_path, device,
                                  noise_ratio=pargs.noise_ratio,
                                  epochs=pargs.epochs,
                                  batch_size=pargs.batch_size,
                                  dataset_name=ds)
                elif method == "TMNR":
                    hist = run_tmnr(seed, data_path, device,
                                   noise_ratio=pargs.noise_ratio,
                                   epochs=pargs.epochs,
                                   batch_size=pargs.batch_size,
                                   dataset_name=ds)
                else:
                    raise ValueError(f"Unknown method: {method}")

                results[ds][method][seed_key] = hist
                done += 1
                elapsed = time.time() - start_time
                eta = elapsed / done * (total - done) if done > 0 else 0
                run_time = time.time() - t0

                final_auc = [a for a in hist['det_auc'] if a is not None]
                auc_str = f"{final_auc[-1]:.3f}" if final_auc else "N/A"
                print(f"  [{done:3d}/{total}] {ds:<12} | {method:<6} | "
                      f"seed={seed} | AUC={auc_str} | "
                      f"ValAcc={hist['val_acc'][-1]:.1f}% | "
                      f"{run_time:.0f}s | ETA: {eta/60:.0f}min",
                      flush=True)

                with open(save_path, 'w') as f:
                    json.dump(results, f, indent=2)

    elapsed_total = time.time() - start_time
    print(f"\n{'='*70}")
    print(f" Done! Total time: {elapsed_total/60:.1f} min")
    print(f" Results saved to: {save_path}")
    print(f"{'='*70}")

    plot_results(results, datasets, save_dir=os.path.dirname(__file__))


# ===================================================================
#  Plotting
# ===================================================================
def plot_results(results, datasets, save_dir='.'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'GALA': '#2171b5', 'NLC': '#e6550d', 'TMNR': '#31a354'}

    for ds in datasets:
        if ds not in results:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f'{ds} @ 50% IDN — Mechanism Quality Curves',
                     fontsize=14, fontweight='bold')

        methods_present = [m for m in METHODS if m in results[ds]]

        for method in methods_present:
            seed_data = results[ds][method]
            seeds_list = sorted(seed_data.keys())
            n_epochs = len(seed_data[seeds_list[0]]['val_acc'])
            epochs = np.arange(1, n_epochs + 1)
            color = colors.get(method, 'gray')

            for ax_idx, (key, ylabel, title) in enumerate([
                ('det_auc', 'AUC', 'Detection AUC'),
                ('correction_acc', 'Accuracy', 'Correction Accuracy'),
                ('n_corrected', '# Corrected', 'Corrected Labels per Epoch'),
                ('val_acc', 'Accuracy (%)', 'Validation Accuracy'),
            ]):
                ax = axes[ax_idx // 2, ax_idx % 2]
                all_vals = []
                for s in seeds_list:
                    vals = [v if v is not None else np.nan
                            for v in seed_data[s][key]]
                    all_vals.append(vals)
                arr = np.array(all_vals)
                mean = np.nanmean(arr, axis=0)
                std = np.nanstd(arr, axis=0)

                ax.plot(epochs, mean, color=color, lw=2.2, label=method)
                valid = ~np.isnan(mean)
                ax.fill_between(epochs[valid],
                                (mean - std)[valid], (mean + std)[valid],
                                color=color, alpha=0.15)

        for ax_idx, (key, ylabel, title) in enumerate([
            ('det_auc', 'AUC', 'Detection AUC'),
            ('correction_acc', 'Accuracy', 'Correction Accuracy'),
            ('n_corrected', '# Corrected', 'Corrected Labels per Epoch'),
            ('val_acc', 'Accuracy (%)', 'Validation Accuracy'),
        ]):
            ax = axes[ax_idx // 2, ax_idx % 2]
            ax.set_title(title, fontsize=12)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.axvline(20, color='red', ls='--', lw=1, alpha=0.6,
                       label='Warmup end' if ax_idx == 0 else '')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        png = os.path.join(save_dir, f'mechanism_curves_{ds}.png')
        plt.savefig(png, dpi=150)
        plt.close()
        print(f"  Saved {png}")


if __name__ == "__main__":
    main()
