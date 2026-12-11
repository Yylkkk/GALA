# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""
Loss functions for PGNR-MCL (v2: soft weighting).

Changes from v1:
- cross_view_scl now uses soft sample weights instead of hard clean_mask
- prototypical_loss uses soft weighting
- Added weighted_ce_loss for noise-aware classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# Weighted supervised contrastive term.
def cross_view_scl(z_list, labels, weights, tau=0.1):
    """
    Cross-view Supervised Contrastive Loss with soft sample weights.

    Args:
        z_list: [(B, d)] * V — per-view features
        labels: (B,) integer labels
        weights: (B,) soft weights in [0, 1] (higher = cleaner)
        tau: temperature
    """
    V = len(z_list)
    B = z_list[0].shape[0]
    if B < 2:
        return z_list[0].new_zeros(())

    feats = []
    labs = []
    ws = []
    for v in range(V):
        z_v = F.normalize(z_list[v], dim=1)
        feats.append(z_v)
        labs.append(labels)
        ws.append(weights)

    feats = torch.cat(feats, dim=0)  # (V*B, d)
    labs = torch.cat(labs, dim=0)    # (V*B,)
    ws = torch.cat(ws, dim=0)       # (V*B,)
    N = feats.shape[0]

    sim = (feats @ feats.t()) / tau
    pos_mask = labs.unsqueeze(0).eq(labs.unsqueeze(1)).float()
    pos_mask.fill_diagonal_(0.0)

    # Remove same-view same-sample self-pairs (vectorized)
    idx_range = torch.arange(B, device=feats.device)
    for v in range(V):
        offset = v * B
        pos_mask[offset + idx_range, offset + idx_range] = 0.0

    logits_mask = torch.ones_like(sim)
    logits_mask.fill_diagonal_(0.0)

    log_prob = sim - torch.logsumexp(
        sim + torch.log(logits_mask + 1e-8), dim=1, keepdim=True
    )

    pos_per_anchor = pos_mask.sum(dim=1).clamp(min=1.0)
    loss = -(pos_mask * log_prob).sum(dim=1) / pos_per_anchor

    valid = pos_mask.sum(dim=1) > 0
    if valid.sum() == 0:
        return feats.new_zeros(())

    weighted_loss = (loss * ws)[valid]
    return weighted_loss.sum() / ws[valid].sum().clamp(min=1e-8)


# Anchor-based contrastive term with adaptive targets.
def prototypical_loss(z_list, prototypes, labels, pseudo_labels,
                      weights, tau=0.1):
    """
    Prototypical Contrastive Loss with soft weighting.
    Uses soft blend: effective label = weight * original + (1-weight) * pseudo.
    Actually computes two losses and blends them by weight.
    """
    V = len(z_list)
    B = z_list[0].shape[0]
    total_loss = z_list[0].new_zeros(())

    for v in range(V):
        z_norm = F.normalize(z_list[v], dim=1)
        logits = (z_norm @ prototypes[v].t()) / tau

        loss_orig = F.cross_entropy(logits, labels, reduction='none')
        loss_pseudo = F.cross_entropy(logits, pseudo_labels, reduction='none')

        blended = weights * loss_orig + (1.0 - weights) * loss_pseudo
        total_loss = total_loss + blended.mean()

    return total_loss / V


# Reliability-weighted classification term.
def weighted_ce_loss(logits, labels, weights):
    """CE loss with per-sample weighting."""
    loss_per_sample = F.cross_entropy(logits, labels, reduction='none')
    return (loss_per_sample * weights).sum() / weights.sum().clamp(min=1e-8)


def warmup_ce_loss(logits, noisy_labels_onehot):
    target = noisy_labels_onehot.argmax(dim=1)
    return F.cross_entropy(logits, target)
