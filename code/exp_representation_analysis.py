# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Representation-space analysis for GALA, NLC and TMNR.

The script trains each method on 50% IDN and saves test-set representations:
  - GALA: fused embedding z
  - NLC: fusion_z from DICNet
  - TMNR: aggregated evidence vector (decision representation)

It then draws publication-style t-SNE panels and a compact quantitative table.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO_ROOT = os.path.join(ROOT, "ProtoAC")
NLC_ROOT = os.path.join(ROOT, "NLC-main")
TMNR_ROOT = os.path.join(ROOT, "TMNR-main")
RCML_ROOT = os.path.join(ROOT, "RCML-main")
DATA_ROOT = os.path.join(NLC_ROOT, "dataset", "dataset_NLC_AAAI2024")

sys.path.insert(0, PROTO_ROOT)
from model import ProtoACNet
from loss import cross_view_scl, prototypical_loss, warmup_ce_loss, weighted_ce_loss


def set_seed(seed=2024):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data(dataset, noise_ratio):
    import pickle

    path = os.path.join(DATA_ROOT, dataset, f"IDN-{noise_ratio:.2f}")
    with open(os.path.join(path, "X.pkl"), "rb") as f:
        x = pickle.load(f)
    if isinstance(x, dict):
        x = [x[k] for k in sorted(x.keys())]
    with open(os.path.join(path, "Y_true.pkl"), "rb") as f:
        y_true = pickle.load(f)
    with open(os.path.join(path, "Y_noisy.pkl"), "rb") as f:
        y_noisy = pickle.load(f)
    return x, y_true, y_noisy


def split_indices(n, train_ratio=0.8):
    index = np.arange(n)
    np.random.shuffle(index)
    train_num = int(n * train_ratio)
    return index[:train_num], index[train_num:]


# Apply GALA preprocessing before representation extraction.
def preprocess_gala(x, y_noisy, y_true, train_idx, test_idx):
    mul_x = []
    for view in x:
        data = view.astype(np.float32)
        data = StandardScaler().fit_transform(data)
        valid = np.where(np.abs(data).sum(0) != 0)[0]
        data = data[:, valid]
        mul_x.append(torch.tensor(np.nan_to_num(data), dtype=torch.float32))
    return (
        [v[train_idx] for v in mul_x],
        [v[test_idx] for v in mul_x],
        y_noisy[train_idx],
        y_true[train_idx],
        y_true[test_idx],
        [v[train_idx].shape[1] for v in mul_x],
        y_noisy.shape[1],
    )


@torch.no_grad()
def extract_gala_embeddings(model, mul_x, labels_onehot, device, batch_size):
    model.eval()
    embeddings, preds = [], []
    for start in range(0, mul_x[0].shape[0], batch_size):
        end = min(start + batch_size, mul_x[0].shape[0])
        batch_x = [v[start:end].to(device) for v in mul_x]
        _, z_fused, logits = model(batch_x)
        embeddings.append(z_fused.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    y_true = np.argmax(labels_onehot, axis=1)
    return np.concatenate(embeddings), np.concatenate(preds), y_true


def train_gala(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, embed_scope="test"):
    set_seed(seed)
    x, y_true, y_noisy = load_data(dataset, noise_ratio)
    (
        mul_train,
        mul_test,
        yt_noisy,
        yt_clean,
        ytest_clean,
        n_input,
        num_classes,
    ) = preprocess_gala(x, y_noisy, y_true, train_idx, test_idx)

    noisy_labels = torch.tensor(np.argmax(yt_noisy, axis=1), dtype=torch.long)
    noisy_onehot = torch.tensor(yt_noisy, dtype=torch.float32)
    model = ProtoACNet(n_input_dims=n_input, num_classes=num_classes, n_z=128, n_stacks=4).to(device)
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    proto_ready = False
    warm_epoch = 20
    noise_ratio = float(noise_ratio)

    for epoch in range(epochs):
        model.train()
        if epoch == warm_epoch and not proto_ready:
            model.init_prototypes(mul_train, noisy_labels, device, batch_size)
            proto_ready = True

        perm = np.random.permutation(mul_train[0].shape[0])
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            batch_x = [v[idx].to(device) for v in mul_train]
            batch_y = noisy_labels[idx].to(device)
            batch_y_oh = noisy_onehot[idx].to(device)
            z_list, z_fused, logits = model(batch_x)

            if epoch < warm_epoch:
                loss = warmup_ce_loss(logits, batch_y_oh)
            else:
                scores = model.compute_noise_scores(z_list, z_fused, logits, batch_y)
                weights = (1.0 - scores).clamp(min=0.05)
                corrected = batch_y.clone()
                pseudo = model.get_pseudo_labels(z_list)
                cls_pred = logits.detach().argmax(1)
                k = max(1, int(noise_ratio * batch_y.shape[0]))
                threshold = scores.topk(k).values[-1]
                mask = (scores >= threshold) & (cls_pred != batch_y) & (pseudo == cls_pred)
                corrected[mask] = pseudo[mask]

                loss_ce = weighted_ce_loss(logits, corrected, weights)
                loss_scl = cross_view_scl(z_list, corrected, weights, tau=0.1)
                loss_pcl = prototypical_loss(z_list, model.prototypes, corrected, pseudo, weights, tau=0.1)
                progress = min(1.0, (epoch - warm_epoch) / 30.0)
                loss = loss_ce + 0.5 * progress * loss_scl + 0.5 * progress * loss_pcl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            if epoch >= warm_epoch:
                clean_k = max(1, int((1.0 - noise_ratio) * batch_y.shape[0]))
                clean_threshold = scores.topk(clean_k, largest=False).values[-1]
                model.update_prototypes(z_list, corrected, scores <= clean_threshold, mu=0.9)
        scheduler.step()

    test_emb, test_pred, test_labels = extract_gala_embeddings(model, mul_test, ytest_clean, device, batch_size)
    test_acc = float((test_pred == test_labels).mean() * 100)
    if embed_scope == "all":
        mul_all = [torch.cat([tr, te], dim=0) for tr, te in zip(mul_train, mul_test)]
        y_all = np.concatenate([yt_clean, ytest_clean], axis=0)
        emb, pred, labels = extract_gala_embeddings(model, mul_all, y_all, device, batch_size)
    else:
        emb, pred, labels = test_emb, test_pred, test_labels
    return emb, labels, pred, test_acc


def load_nlc_modules():
    saved_path = sys.path[:]
    saved_modules = {k: v for k, v in sys.modules.items() if k in ("loss", "model", "utils")}
    for k in ("loss", "model", "utils"):
        sys.modules.pop(k, None)
    sys.path.insert(0, NLC_ROOT)
    try:
        import loss as nlc_loss
        import model as nlc_model
        import utils as nlc_utils
        return nlc_model, nlc_utils, nlc_loss
    finally:
        sys.path[:] = saved_path
        for k in ("loss", "model", "utils"):
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


NLC_MODEL, NLC_UTILS, NLC_LOSS = load_nlc_modules()


def preprocess_nlc(x, y_noisy, y_true, train_idx, test_idx, args):
    if isinstance(x, dict):
        x = [x[k] for k in sorted(x.keys())]
    view_num = len(x)
    mul_x = []
    args.n_input = []
    for view in x:
        data = view.astype(np.float32)
        data = StandardScaler().fit_transform(data)
        valid = np.where(np.abs(data).sum(0) != 0)[0]
        data = np.nan_to_num(data[:, valid])
        mul_x.append(torch.tensor(data, dtype=torch.float32))
        args.n_input.append(data.shape[1])
    args.view_num = view_num
    args.Nlabel = y_noisy.shape[1]
    args.num_class = args.Nlabel
    args.N_z = args.Nlabel
    we = np.ones((x[0].shape[0], view_num), dtype=np.float32)
    return (
        [v[train_idx] for v in mul_x],
        [v[test_idx] for v in mul_x],
        torch.tensor(we[train_idx], dtype=torch.float32),
        torch.tensor(we[test_idx], dtype=torch.float32),
        y_noisy[train_idx],
        y_noisy[test_idx],
        y_true[train_idx],
        y_true[test_idx],
        args,
    )


@torch.no_grad()
def extract_nlc_embeddings(model, mul_x, we, labels_onehot, device, batch_size):
    model.eval()
    embeddings, preds = [], []
    for start in range(0, mul_x[0].shape[0], batch_size):
        end = min(start + batch_size, mul_x[0].shape[0])
        batch_x = [v[start:end].to(device) for v in mul_x]
        batch_we = we[start:end].to(device)
        _, logits, z, _ = model(batch_x, batch_we)
        embeddings.append(z.cpu().numpy())
        preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    labels = np.argmax(labels_onehot, axis=1)
    return np.concatenate(embeddings), np.concatenate(preds), labels


def train_nlc(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, embed_scope="test"):
    set_seed(seed)
    x, y_true, y_noisy = load_data(dataset, noise_ratio)

    class Args:
        pass

    args = Args()
    args.batch_size = batch_size
    args.epochs = epochs
    args.warm_epoch = 20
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
    args.beta = 0.1
    args.lrkl = 0.05 if dataset in ("Leaves", "Scene", "LandUse_21", "ALOI-100", "BBC") else 0.001
    args.lrkl1 = 0.001

    (
        mul_train,
        mul_test,
        we_train,
        we_test,
        yt_noisy,
        ytest_noisy,
        yt_clean,
        ytest_clean,
        args,
    ) = preprocess_nlc(x, y_noisy, y_true, train_idx, test_idx, args)

    model = NLC_MODEL.DICNet(n_stacks=4, n_input=args.n_input, n_z=args.N_z, Nlabel=args.Nlabel).to(device)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0.0)

    loss_model = NLC_LOSS.Loss(args.alpha, device)
    loss_fn = lambda pred, target, model_: (
        nn.CrossEntropyLoss(reduction="mean")(pred, target)
        + 0.01 * sum(torch.sum(p**2) for p in model_.parameters())
    )
    optimizer = SGD(model.parameters(), lr=args.lrkl, momentum=args.momentumkl)
    optimizer1 = SGD(model.parameters(), lr=args.lrkl1, momentum=args.momentumkl)
    yt_label_correct = yt_noisy.copy()

    for epoch in range(epochs):
        index_array = np.arange(len(train_idx))
        if args.AE_shuffle:
            np.random.shuffle(index_array)
        if epoch < args.warm_epoch:
            NLC_UTILS.train(epoch, mul_train, yt_clean, yt_label_correct, args, model, device, optimizer, loss_model, loss_fn, we_train, index_array)
        else:
            _, calibrated_labels, _ = NLC_UTILS.eval_train_nce(
                model,
                device,
                mul_train,
                we_train,
                np.argmax(yt_label_correct, axis=1),
                args.batch_size,
                args.Nlabel,
                args,
                args.num_neighbor,
            )
            calibrated_labels = np.asarray(calibrated_labels)
            yt_label_correct = np.eye(args.Nlabel)[calibrated_labels]
            NLC_UTILS.train(epoch, mul_train, yt_clean, yt_label_correct, args, model, device, optimizer1, loss_model, loss_fn, we_train, index_array)

    test_emb, test_pred, test_labels = extract_nlc_embeddings(model, mul_test, we_test, ytest_clean, device, batch_size)
    test_acc = float((test_pred == test_labels).mean() * 100)
    if embed_scope == "all":
        mul_all = [torch.cat([tr, te], dim=0) for tr, te in zip(mul_train, mul_test)]
        we_all = torch.cat([we_train, we_test], dim=0)
        y_all = np.concatenate([yt_clean, ytest_clean], axis=0)
        emb, pred, labels = extract_nlc_embeddings(model, mul_all, we_all, y_all, device, batch_size)
    else:
        emb, pred, labels = test_emb, test_pred, test_labels
    return emb, labels, pred, test_acc


def load_tmnr_modules():
    saved_path = sys.path[:]
    saved_modules = {k: v for k, v in sys.modules.items() if k in ("loss", "model", "data")}
    for k in ("loss", "model", "data"):
        sys.modules.pop(k, None)
    sys.path.insert(0, TMNR_ROOT)
    try:
        import model as tmnr_model
        import data as tmnr_data
        return tmnr_model, tmnr_data
    finally:
        sys.path[:] = saved_path
        for k in ("loss", "model", "data"):
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


TMNR_MODEL, TMNR_DATA = load_tmnr_modules()


def load_rcml_modules():
    saved_path = sys.path[:]
    saved_modules = {k: v for k, v in sys.modules.items() if k in ("loss_function", "model", "data")}
    for k in ("loss_function", "model", "data"):
        sys.modules.pop(k, None)
    sys.path.insert(0, RCML_ROOT)
    try:
        import model as rcml_model
        import loss_function as rcml_loss
        return rcml_model, rcml_loss
    finally:
        sys.path[:] = saved_path
        for k in ("loss_function", "model", "data"):
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


RCML_MODEL, RCML_LOSS = load_rcml_modules()


class SimpleMultiViewDataset(torch.utils.data.Dataset):
    def __init__(self, x_views, y_int):
        self.x = [v.astype(np.float32) for v in x_views]
        self.y = y_int.astype(np.int64)

    def __getitem__(self, index):
        return {v: self.x[v][index] for v in range(len(self.x))}, self.y[index], index

    def __len__(self):
        return len(self.y)


def preprocess_rcml(x):
    out = []
    dims = []
    for view in x:
        data = view.astype(np.float32)
        data = StandardScaler().fit_transform(data)
        valid = np.where(np.abs(data).sum(0) != 0)[0]
        data = np.nan_to_num(data[:, valid])
        out.append(data)
        dims.append([data.shape[1]])
    return out, np.array(dims)


def train_rcml(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, embed_scope="test"):
    set_seed(seed)
    x, y_true, y_noisy = load_data(dataset, noise_ratio)
    x_proc, dims = preprocess_rcml(x)
    y_noisy_int = np.argmax(y_noisy, axis=1)
    y_true_int = np.argmax(y_true, axis=1)
    num_classes = y_noisy.shape[1]
    ds = SimpleMultiViewDataset(x_proc, y_noisy_int)
    train_loader = DataLoader(Subset(ds, train_idx), batch_size=batch_size, shuffle=True)
    eval_indices = np.arange(len(y_noisy_int)) if embed_scope == "all" else test_idx
    eval_loader = DataLoader(Subset(ds, eval_indices), batch_size=batch_size, shuffle=False)

    model = RCML_MODEL.RCML(len(x_proc), dims, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5)
    annealing_step = 50
    gamma = 1.0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y, indexes in train_loader:
            for v in range(len(batch_x)):
                batch_x[v] = batch_x[v].to(device)
            batch_y = batch_y.to(device)
            evidences, evidence_a = model(batch_x)
            loss = RCML_LOSS.get_loss(
                evidences, evidence_a, batch_y, epoch, num_classes, annealing_step, gamma, device
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    embeddings, preds, labels = [], [], []
    with torch.no_grad():
        for batch_x, batch_y, indexes in eval_loader:
            for v in range(len(batch_x)):
                batch_x[v] = batch_x[v].to(device)
            _, evidence_a = model(batch_x)
            embeddings.append(evidence_a.cpu().numpy())
            preds.append(evidence_a.argmax(dim=1).cpu().numpy())
            labels.append(y_true_int[indexes.numpy()])
    emb = np.concatenate(embeddings)
    pred = np.concatenate(preds)
    labels = np.concatenate(labels)

    # Accuracy is always reported on the held-out test split.
    test_loader = DataLoader(Subset(ds, test_idx), batch_size=batch_size, shuffle=False)
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch_x, batch_y, indexes in test_loader:
            for v in range(len(batch_x)):
                batch_x[v] = batch_x[v].to(device)
            _, evidence_a = model(batch_x)
            test_preds.append(evidence_a.argmax(dim=1).cpu().numpy())
            test_labels.append(y_true_int[indexes.numpy()])
    test_acc = float((np.concatenate(test_preds) == np.concatenate(test_labels)).mean() * 100)
    return emb, labels, pred, test_acc


def train_tmnr(dataset, seed, noise_ratio, epochs, device, batch_size, train_idx, test_idx, embed_scope="test"):
    set_seed(seed)
    x, y_true, y_noisy = load_data(dataset, noise_ratio)
    views = len(x)
    classes_num = y_noisy.shape[1]
    samples_num = y_noisy.shape[0]
    y_noisy_int = np.argmax(y_noisy, axis=1)
    # TMNR's dataset wrapper expects an object with ``shape[0]`` for the
    # number of views; an object array preserves variable view dimensions.
    x_for_dataset = np.empty(views, dtype=object)
    for v in range(views):
        x_for_dataset[v] = x[v]
    ds = TMNR_DATA.MultiViewDataset(dataset, x_for_dataset, y_noisy, y_true)
    train_dataset = Subset(ds, train_idx)
    test_dataset = Subset(ds, test_idx)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_idx), shuffle=False)

    similarity_matrix = torch.zeros(views, samples_num, samples_num).to(device)
    for v in range(views):
        xv = torch.tensor(x[v], dtype=torch.float32, device=device)
        similarity_matrix[v] = torch.exp(-(torch.cdist(xv, xv, p=2) ** 2) / 2)
    nearest_indices = torch.zeros((views, samples_num, 5), dtype=torch.long, device=device)
    y_noisy_dev = torch.tensor(y_noisy_int, device=device)
    for v in range(views):
        for i in range(samples_num):
            sorted_idx = torch.argsort(similarity_matrix[v][i], descending=True)
            same = sorted_idx[y_noisy_dev[sorted_idx] == y_noisy_int[i]]
            if same.shape[0] > 5:
                nearest_indices[v, i] = same[1:6]
            else:
                fill = same[1:] if same.shape[0] > 1 else same
                nearest_indices[v, i, : len(fill)] = fill
                nearest_indices[v, i, len(fill) :] = same[-1]

    dims = [[x[v].shape[1]] for v in range(views)]
    model = TMNR_MODEL.TMNR(classes_num, views, dims, samples_num, epochs, similarity_matrix, nearest_indices).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y, indexes, clean_y in loader:
            batch_y = batch_y.long().to(device)
            for v in range(len(batch_x)):
                batch_x[v] = batch_x[v].to(device)
            _, _, loss = model(batch_x, batch_y, indexes, epoch, 0.01, 10000)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                t = torch.clamp(model.matrixes.detach(), min=0)
                model.matrixes.data = t / t.sum(dim=-1, keepdim=True)

    def extract_from_loader(loader):
        model.eval()
        embeddings, preds, labels = [], [], []
        with torch.no_grad():
            for batch_x, batch_y, indexes, clean_y in loader:
                batch_y = batch_y.long().to(device)
                for v in range(len(batch_x)):
                    batch_x[v] = batch_x[v].to(device)
                _, evidence_a, _ = model(batch_x, batch_y, indexes, 0)
                embeddings.append(evidence_a.cpu().numpy())
                preds.append(torch.argmax(evidence_a, dim=1).cpu().numpy())
                labels.append(np.argmax(clean_y.numpy(), axis=1))
        emb = np.concatenate(embeddings)
        pred = np.concatenate(preds)
        labels = np.concatenate(labels)
        return emb, pred, labels

    test_emb, test_pred, test_labels = extract_from_loader(test_loader)
    test_acc = float((test_pred == test_labels).mean() * 100)
    if embed_scope == "all":
        all_indices = np.concatenate([train_idx, test_idx])
        all_loader = DataLoader(Subset(ds, all_indices), batch_size=batch_size, shuffle=False)
        emb, pred, labels = extract_from_loader(all_loader)
    else:
        emb, pred, labels = test_emb, test_pred, test_labels
    return emb, labels, pred, test_acc


def select_classes(labels, max_classes):
    unique = np.unique(labels)
    keep = unique[: min(max_classes, len(unique))]
    mask = np.isin(labels, keep)
    remap = {c: i for i, c in enumerate(keep)}
    return mask, np.array([remap[y] for y in labels[mask]]), keep


def distance_metrics(emb, labels, max_pairs=20000, seed=2024):
    rng = np.random.default_rng(seed)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    n = len(labels)
    i = rng.integers(0, n, size=max_pairs)
    j = rng.integers(0, n, size=max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    dist = 1.0 - np.sum(emb[i] * emb[j], axis=1)
    same = labels[i] == labels[j]
    intra = dist[same]
    inter = dist[~same]
    return {
        "intra": float(intra.mean()) if len(intra) else None,
        "inter": float(inter.mean()) if len(inter) else None,
        "gap": float(inter.mean() - intra.mean()) if len(intra) and len(inter) else None,
    }


def compute_metrics(emb, labels):
    out = {}
    if len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
        out["silhouette"] = float(silhouette_score(emb, labels, metric="cosine"))
        out["davies_bouldin"] = float(davies_bouldin_score(emb, labels))
    else:
        out["silhouette"] = None
        out["davies_bouldin"] = None
    out.update(distance_metrics(emb, labels))
    return out


def make_tsne(embeddings_by_method, labels_by_method, random_state=2024):
    coords = {}
    for method, emb in embeddings_by_method.items():
        n = emb.shape[0]
        perp = min(30, max(5, (n - 1) // 3))
        reducer = TSNE(
            n_components=2,
            perplexity=perp,
            learning_rate="auto",
            init="pca",
            metric="cosine",
            random_state=random_state,
        )
        coords[method] = reducer.fit_transform(emb)
    return coords


def make_umap(embeddings_by_method, labels_by_method, random_state=2024):
    import umap

    coords = {}
    for method, emb in embeddings_by_method.items():
        n_neighbors = min(30, max(10, emb.shape[0] // 40))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.12,
            metric="cosine",
            random_state=random_state,
        )
        coords[method] = reducer.fit_transform(emb)
    return coords


def plot_dataset(dataset, methods, coords, labels_by_method, accs, metrics, save_dir):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
        }
    )

    palette = [
        "#4C78A8",
        "#F58518",
        "#54A24B",
        "#E45756",
        "#72B7B2",
        "#B279A2",
        "#FF9DA6",
        "#9D755D",
        "#BAB0AC",
        "#7F7F7F",
    ]
    fig, axes = plt.subplots(1, len(methods), figsize=(2.35 * len(methods), 2.25), constrained_layout=True)
    if len(methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, methods):
        xy = coords[method]
        labels = labels_by_method[method]
        for c in np.unique(labels):
            idx = labels == c
            ax.scatter(
                xy[idx, 0],
                xy[idx, 1],
                s=8,
                alpha=0.82,
                color=palette[int(c) % len(palette)],
                linewidths=0,
            )
        sil = metrics[method]["silhouette"]
        sil_text = "NA" if sil is None else f"{sil:.2f}"
        ax.set_title(f"{method}\nAcc={accs[method]:.1f}%, Sil={sil_text}", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(f"{dataset} representation space under 50% IDN", y=1.08, fontweight="bold")
    base = os.path.join(save_dir, f"representation_{dataset}")
    fig.savefig(base + ".svg", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_dual(dataset, methods, coords_by_kind, labels_by_method, accs, metrics, save_dir):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.55,
        "legend.frameon": False,
    })

    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    kinds = ["t-SNE", "UMAP"]
    fig, axes = plt.subplots(
        2,
        len(methods),
        figsize=(1.72 * len(methods), 3.15),
        constrained_layout=False,
    )
    panel_id = 0
    for r, kind in enumerate(kinds):
        for c, method in enumerate(methods):
            ax = axes[r, c]
            xy = coords_by_kind[kind][method]
            labels = labels_by_method[method]
            for cls in np.unique(labels):
                idx = labels == cls
                ax.scatter(
                    xy[idx, 0], xy[idx, 1],
                    s=2.8 if len(labels) > 1500 else 5.0,
                    alpha=0.82,
                    color=palette[int(cls) % len(palette)],
                    linewidths=0,
                )
            if c == 0:
                ax.text(
                    -0.12, 0.5, kind, transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=8, fontweight="bold"
                )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#555555")
                spine.set_linewidth(0.55)
            letter = chr(ord("a") + panel_id)
            display_method = "Ours" if method == "GALA" else method
            ax.text(
                0.5, -0.12,
                f"({letter}) {display_method} ({kind})",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
            )
            panel_id += 1
    fig.subplots_adjust(left=0.045, right=0.995, top=0.98, bottom=0.12, wspace=0.08, hspace=0.28)
    base = os.path.join(save_dir, f"representation_{dataset}_tsne_umap")
    fig.savefig(base + ".svg", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_tsne_row(dataset, methods, coords, labels_by_method, save_dir):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.55,
        "legend.frameon": False,
    })
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    fig, axes = plt.subplots(1, len(methods), figsize=(1.78 * len(methods), 1.35), constrained_layout=False)
    if len(methods) == 1:
        axes = [axes]
    for i, (ax, method) in enumerate(zip(axes, methods)):
        display_method = "Ours" if method == "GALA" else method
        xy = coords[method]
        labels = labels_by_method[method]
        for cls in np.unique(labels):
            idx = labels == cls
            ax.scatter(
                xy[idx, 0], xy[idx, 1],
                s=2.6 if len(labels) > 1500 else 5.0,
                alpha=0.84,
                color=palette[int(cls) % len(palette)],
                linewidths=0,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#555555")
            spine.set_linewidth(0.55)
        ax.text(
            0.5, -0.16,
            f"({chr(ord('a') + i)}) {display_method} (0.5 noise)",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
        )
    fig.subplots_adjust(left=0.02, right=0.995, top=0.98, bottom=0.24, wspace=0.09)
    base = os.path.join(save_dir, f"representation_{dataset}_tsne_row")
    fig.savefig(base + ".svg", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="Leaves,Digit4k")
    parser.add_argument("--methods", type=str, default="NLC,TMNR,GALA")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--noise_ratio", type=float, default=0.50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_classes", type=int, default=10)
    parser.add_argument("--embed_scope", type=str, choices=["test", "all"], default="test")
    parser.add_argument("--save_dir", type=str, default="representation_analysis")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    save_dir = os.path.abspath(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    summary = {}

    print("=" * 72)
    print("Representation Analysis")
    print(f"Datasets: {datasets}")
    print(f"Methods: {methods} | Epochs: {args.epochs} | Device: {device}")
    print("=" * 72)

    for dataset in datasets:
        print(f"\nDataset: {dataset}")
        set_seed(args.seed)
        x, y_true, _ = load_data(dataset, args.noise_ratio)
        train_idx, test_idx = split_indices(x[0].shape[0])
        embeddings = {}
        labels_by_method = {}
        preds = {}
        accs = {}
        metrics = {}

        for method in methods:
            start = time.time()
            cache_path = os.path.join(
                save_dir,
                f"{dataset}_{method}_noise{args.noise_ratio:.2f}_seed{args.seed}_{args.embed_scope}.npz",
            )
            if os.path.exists(cache_path):
                print(f"  Loading cached {method}...", flush=True)
                cached = np.load(cache_path, allow_pickle=False)
                emb = cached["embeddings"]
                labels = cached["labels"]
                pred = cached["pred"]
                emb_vis = cached["embeddings_vis"]
                labels_vis = cached["labels_vis"]
                pred_vis = pred[np.isin(labels, cached["selected_classes"])]
                classes = cached["selected_classes"]
                acc = float((pred == labels).mean() * 100)
            else:
                print(f"  Training {method}...", flush=True)
                if method == "GALA":
                    emb, labels, pred, acc = train_gala(
                        dataset, args.seed, args.noise_ratio, args.epochs,
                        device, args.batch_size, train_idx, test_idx, args.embed_scope)
                elif method == "NLC":
                    emb, labels, pred, acc = train_nlc(
                        dataset, args.seed, args.noise_ratio, args.epochs,
                        device, args.batch_size, train_idx, test_idx, args.embed_scope)
                elif method == "TMNR":
                    emb, labels, pred, acc = train_tmnr(
                        dataset, args.seed, args.noise_ratio, args.epochs,
                        device, args.batch_size, train_idx, test_idx, args.embed_scope)
                elif method in ("ECML", "RCML"):
                    emb, labels, pred, acc = train_rcml(
                        dataset, args.seed, args.noise_ratio, args.epochs,
                        device, args.batch_size, train_idx, test_idx, args.embed_scope)
                else:
                    raise ValueError(method)

                mask, labels_vis, classes = select_classes(labels, args.max_classes)
                emb_vis = emb[mask]
                pred_vis = pred[mask]
                np.savez_compressed(
                    cache_path,
                    embeddings=emb.astype(np.float32),
                    labels=labels.astype(np.int64),
                    pred=pred.astype(np.int64),
                    embeddings_vis=emb_vis.astype(np.float32),
                    labels_vis=labels_vis.astype(np.int64),
                    selected_classes=classes.astype(np.int64),
                )
            embeddings[method] = emb_vis.astype(np.float32)
            labels_by_method[method] = labels_vis.astype(np.int64)
            preds[method] = pred_vis.astype(np.int64)
            accs[method] = acc
            metrics[method] = compute_metrics(emb_vis, labels_vis)
            print(f"    acc={acc:.2f}% | sil={metrics[method]['silhouette']} | {time.time()-start:.0f}s", flush=True)

        tsne_coords = make_tsne(embeddings, labels_by_method, random_state=args.seed)
        umap_coords = make_umap(embeddings, labels_by_method, random_state=args.seed)
        plot_dataset(dataset, methods, tsne_coords, labels_by_method, accs, metrics, save_dir)
        plot_dataset_dual(
            dataset,
            methods,
            {"t-SNE": tsne_coords, "UMAP": umap_coords},
            labels_by_method,
            accs,
            metrics,
            save_dir,
        )
        plot_dataset_tsne_row(dataset, methods, tsne_coords, labels_by_method, save_dir)
        summary[dataset] = {
            method: {"acc": accs[method], **metrics[method]} for method in methods
        }
        with open(os.path.join(save_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\nDone. Saved to {save_dir}")


if __name__ == "__main__":
    main()
