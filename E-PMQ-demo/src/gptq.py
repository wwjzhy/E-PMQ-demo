"""
Calibration / weight quantization helpers wired into ``epmq_solver``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .task_configs import load_task_dataset


def gptq_quantize_weight_int4(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPTQ with per-row-per-group scales matching PackedInt4Linear."""

    W = weight.clone().float()
    out_f, cols = W.shape
    qmax = 2 ** (bits - 1) - 1

    H = hessian.float()
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    damp = 0.01 * H.diagonal().mean()
    H.diagonal().add_(damp)

    try:
        Hinv = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except torch.linalg.LinAlgError:
        Hinv = torch.linalg.cholesky(
            H + 1e-5 * torch.eye(cols, device=H.device), upper=False
        )
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

    n_groups = (cols + group_size - 1) // group_size
    q_int = torch.zeros(out_f, cols, dtype=torch.long, device=W.device)
    scales = torch.zeros(out_f, n_groups, device=W.device)

    for col_start in range(0, cols, block_size):
        col_end = min(col_start + block_size, cols)
        W_block = W[:, col_start:col_end].clone()
        err_block = torch.zeros_like(W_block)
        Hinv_block = Hinv[col_start:col_end, col_start:col_end]

        for j in range(col_end - col_start):
            w_col = W_block[:, j]
            d = Hinv_block[j, j]
            col_idx = col_start + j
            g = col_idx // group_size

            if col_idx == g * group_size:
                ge = min((g + 1) * group_size, cols)
                scales[:, g] = (
                    W[:, col_idx:ge].abs().amax(dim=1).clamp(min=1e-8) / qmax
                )

            s = scales[:, g]
            q_int_col = torch.clamp(torch.round(w_col / s), -qmax - 1, qmax)
            q_col = q_int_col * s

            q_int[:, col_idx] = q_int_col.long()

            err = (w_col - q_col) / d
            err_block[:, j] = err
            W_block[:, j:] -= err.unsqueeze(1) * Hinv_block[j, j:].unsqueeze(0)

        W[:, col_end:] -= err_block @ Hinv[col_start:col_end, col_end:]

    return q_int, scales


def _prepare_calibration_data(
    processor,
    task_name: str,
    n_samples: int = 128,
    batch_size: int = 32,
    cache_dir: Optional[str] = None,
) -> torch.Tensor:
    """Load calibration images and return a (N, C, H, W) pixel_values tensor."""
    dataset = load_task_dataset(task_name, split="train", cache_dir=cache_dir)
    subset = dataset.select(range(min(n_samples, len(dataset))))

    parts: List[torch.Tensor] = []
    for i in range(0, len(subset), batch_size):
        batch = subset[i : i + batch_size]
        px = processor(images=batch["image"], return_tensors="pt")
        parts.append(px["pixel_values"])

    return torch.cat(parts, dim=0)


@torch.no_grad()
def _get_initial_hidden_states(
    vision_model: nn.Module,
    pixel_values: torch.Tensor,
    batch_size: int = 32,
) -> torch.Tensor:
    """Run pixel_values through embeddings + pre_layrnorm."""

    device = next(vision_model.parameters()).device
    parts: List[torch.Tensor] = []

    for i in range(0, pixel_values.shape[0], batch_size):
        pv = pixel_values[i : i + batch_size].to(device)
        h = vision_model.embeddings(pv)
        h = vision_model.pre_layrnorm(h)
        parts.append(h.cpu().float())

    return torch.cat(parts, dim=0)


@torch.no_grad()
def _compute_proj_input(
    vision_model: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """CLS token features after vision post_layernorm (CPU float32)."""
    device = next(vision_model.post_layernorm.parameters()).device
    cls_tokens = hidden_states[:, 0, :].to(device)
    return vision_model.post_layernorm(cls_tokens).cpu().float()
