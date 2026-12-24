"""Custom PyTorch loss functions for S1-S4 knowledge distillation experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def manual_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy loss directly from logits and integer class targets."""
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return nll.mean()


def manual_kl_divergence(target_probs: torch.Tensor, student_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Compute batch-mean KL(target_probs || softmax(student_logits / T))."""
    log_q = F.log_softmax(student_logits / temperature, dim=-1)
    safe_p = target_probs.clamp_min(1e-12)
    log_p = torch.log(safe_p)
    kl_per_class = torch.where(
        target_probs > 0,
        target_probs * (log_p - log_q),
        torch.zeros_like(target_probs),
    )
    return kl_per_class.sum(dim=-1).mean()


def average_non_top_probs(probs: torch.Tensor) -> torch.Tensor:
    """Replace all non-top probabilities in each row with their uniform average."""
    num_classes = probs.size(-1)
    top_idx = torch.argmax(probs, dim=-1, keepdim=True)
    top_mask = torch.zeros_like(probs).scatter_(1, top_idx, 1.0)
    top_prob = probs.gather(1, top_idx)
    avg_other = (1.0 - top_prob) / float(num_classes - 1)
    return top_mask * top_prob + (1.0 - top_mask) * avg_other


def compute_student_loss(
    mode: str,
    student_logits: torch.Tensor,
    gold_labels: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    temperature: float = 1.0,
    alpha: float = 0.5,
    scale_kl_by_t2: bool = True,
) -> torch.Tensor:
    """Compute S1, S2, S3, or S4 student training loss.

    Args:
        mode: One of {"S1", "S2", "S3", "S4"}.
        student_logits: Student raw logits of shape (B, C).
        gold_labels: Ground-truth class indices of shape (B,).
        teacher_logits: Teacher raw logits of shape (B, C); required for S2, S3, S4.
        temperature: Softmax temperature T > 0 (used for S3 and S4).
        alpha: Weight on gold CE (0.5 by default, with 1 - alpha on teacher term).
        scale_kl_by_t2: Whether to multiply the KL term by T^2.
    """
    ce_gold = manual_cross_entropy(student_logits, gold_labels)
    if mode == "S1":
        return ce_gold

    if teacher_logits is None:
        raise ValueError(f"teacher_logits is required for mode={mode}")

    teacher_logits = teacher_logits.detach()

    if mode == "S2":
        teacher_top = torch.argmax(teacher_logits, dim=-1)
        ce_teacher = manual_cross_entropy(student_logits, teacher_top)
        return alpha * ce_gold + (1.0 - alpha) * ce_teacher

    if mode in {"S3", "S4"}:
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        if mode == "S4":
            teacher_probs = average_non_top_probs(teacher_probs)
        kl = manual_kl_divergence(teacher_probs, student_logits, temperature)
        t2_scale = (temperature ** 2) if scale_kl_by_t2 else 1.0
        return alpha * ce_gold + (1.0 - alpha) * t2_scale * kl

    raise ValueError(f"Unknown student mode: {mode}")
