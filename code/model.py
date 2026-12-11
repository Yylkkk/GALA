# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Prototype-Guided Noise-Robust Multi-View Contrastive Learning (PGNR-MCL)

Architecture:
- V independent encoders (per-view)
- Weighted fusion to shared representation z
- One shared classifier
- Per-view momentum prototypes for noise detection + contrastive learning
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# Independent representation encoder for one view.
class ViewEncoder(nn.Module):
    def __init__(self, n_dim, n_z=128, n_stacks=4):
        super().__init__()
        dims = []
        for i in range(n_stacks - 2):
            dims.append(min(max(int(round(n_dim * 0.8)), 16), 512))
        dims.append(1500)

        layers = []
        in_d = n_dim
        for d in dims:
            layers.append(nn.Linear(in_d, d))
            layers.append(nn.BatchNorm1d(d))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            in_d = d
        layers.append(nn.Linear(in_d, n_z))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ProtoACNet(nn.Module):
    """
    Simple multi-view network:
    - V encoders → per-view z_v
    - Weighted fusion → z
    - One shared classifier
    - Per-view prototypes (buffers, momentum-updated)
    """
    def __init__(self, n_input_dims, num_classes, n_z=128, n_stacks=4):
        super().__init__()
        self.num_views = len(n_input_dims)
        self.num_classes = num_classes
        self.n_z = n_z

        self.encoders = nn.ModuleList([
            ViewEncoder(d, n_z, n_stacks) for d in n_input_dims
        ])
        self.classifier = nn.Linear(n_z, num_classes)

        # Per-view prototypes: (V, K, n_z), momentum-updated
        self.register_buffer(
            'prototypes', torch.zeros(self.num_views, num_classes, n_z)
        )
        self.register_buffer('proto_initialized', torch.tensor(False))

    def forward(self, mul_X):
        """
        Returns:
            z_list: per-view features [(B, n_z)] * V
            z_fused: fused feature (B, n_z)
            logits: classification logits (B, K)
        """
        z_list = []
        for v in range(self.num_views):
            z_v = self.encoders[v](mul_X[v])
            z_list.append(z_v)

        z_fused = torch.stack(z_list, dim=0).mean(dim=0)
        logits = self.classifier(z_fused)
        return z_list, z_fused, logits

    @torch.no_grad()
    # Global anchor initialization after warm-up.
    def init_prototypes(self, mul_X_train, labels, device, batch_size=256):
        """Initialize prototypes from all training data."""
        self.eval()
        N = mul_X_train[0].shape[0]
        V = self.num_views
        K = self.num_classes

        sums = torch.zeros(V, K, self.n_z, device=device)
        counts = torch.zeros(V, K, device=device)

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            idx = list(range(start, end))
            batch_X = [x[idx].to(device) for x in mul_X_train]
            batch_y = labels[idx].to(device)

            z_list = []
            for v in range(V):
                z_v = self.encoders[v](batch_X[v])
                z_list.append(z_v)

            for v in range(V):
                z_norm = F.normalize(z_list[v], dim=1)
                for c in range(K):
                    mask = (batch_y == c)
                    if mask.sum() > 0:
                        sums[v, c] += z_norm[mask].sum(dim=0)
                        counts[v, c] += mask.sum()

        for v in range(V):
            for c in range(K):
                if counts[v, c] > 0:
                    self.prototypes[v, c] = F.normalize(
                        sums[v, c] / counts[v, c], dim=0
                    )
        self.proto_initialized.fill_(True)
        self.train()

    @torch.no_grad()
    # No-gradient momentum update using low-risk samples.
    def update_prototypes(self, z_list, labels, clean_mask, mu=0.9):
        """Momentum-update prototypes from clean samples only."""
        for v in range(self.num_views):
            z_norm = F.normalize(z_list[v].detach(), dim=1)
            for c in range(self.num_classes):
                mask = (labels == c) & clean_mask
                if mask.sum() == 0:
                    continue
                mean_z = z_norm[mask].mean(dim=0)
                updated = mu * self.prototypes[v, c] + (1 - mu) * mean_z
                self.prototypes[v, c] = F.normalize(updated, dim=0)

    @torch.no_grad()
    # Cross-view anchor evidence fused with classifier confidence.
    def compute_noise_scores(self, z_list, z_fused, logits, labels, alpha=0.5):
        """
        Hybrid noise score combining prototype distance and classifier confidence.

        Two signals:
        1. Prototype score: ratio of distance to own vs nearest other prototype
        2. Classifier score: 1 - softmax(logits)[assigned_label]

        Final score = alpha * proto_score + (1-alpha) * classifier_score
        Cross-view consensus: average per-view proto scores.

        Returns: (B,) noise scores.
        """
        B = z_list[0].shape[0]
        V = self.num_views

        # --- Signal 1: Prototype-based ---
        per_view_scores = torch.zeros(B, V, device=z_list[0].device)
        for v in range(V):
            z_norm = F.normalize(z_list[v].detach(), dim=1)
            sim = z_norm @ self.prototypes[v].t()

            d_own = 1.0 - sim[torch.arange(B), labels]
            sim_masked = sim.clone()
            sim_masked[torch.arange(B), labels] = -1e9
            d_nearest = 1.0 - sim_masked.max(dim=1).values

            score = d_own / (d_own + d_nearest + 1e-8)
            per_view_scores[:, v] = score

        proto_score = per_view_scores.mean(dim=1)

        # --- Signal 2: Classifier confidence ---
        probs = F.softmax(logits.detach(), dim=1)
        classifier_score = 1.0 - probs[torch.arange(B), labels]

        # --- Combine ---
        noise_scores = alpha * proto_score + (1 - alpha) * classifier_score

        return noise_scores

    def predict(self, mul_X):
        _, _, logits = self.forward(mul_X)
        return logits.argmax(dim=1)

    @torch.no_grad()
    def get_pseudo_labels(self, z_list):
        """Nearest prototype as pseudo-label (using fused similarity)."""
        V = self.num_views
        B = z_list[0].shape[0]
        total_sim = torch.zeros(B, self.num_classes, device=z_list[0].device)
        for v in range(V):
            z_norm = F.normalize(z_list[v].detach(), dim=1)
            total_sim += z_norm @ self.prototypes[v].t()
        return total_sim.argmax(dim=1)
