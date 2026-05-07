#!/usr/bin/env python3
"""
Toy E-PMQ-style linear ridge solve + symmetric grouped fake-int quant (CPU only).

Demonstrates the same ridge structure as ``epmq_solver._solve_W_eff``.
Quantization is a minimal symmetric int4 fake-quant (no extra repo files).

Usage (from repo root — this folder):

  python demo/toy_epmq_linear.py
"""

from __future__ import annotations

import torch


def ridge_solve_weight_eff(
    h_q: torch.Tensor,
    rhs: torch.Tensor,
    w_merged: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """(H_q + λ I) W^T = rhs + λ W_merged^T, same structure as ``_solve_W_eff``."""
    d = h_q.shape[0]
    trace = torch.trace(h_q)
    lam = max(float(alpha), 0.0) * trace / max(d, 1)
    lam = float(max(lam, 1e-8))
    a = h_q + lam * torch.eye(d, dtype=h_q.dtype, device=h_q.device)
    b = rhs + lam * w_merged.T.contiguous()
    wt = torch.linalg.solve(a, b)
    return wt.T.contiguous()


def fake_quant_int4_groups(w: torch.Tensor, *, group_size: int) -> torch.Tensor:
    """Symmetric int4 fake-quant along input dimension with contiguous groups."""
    out_f, in_f = w.shape
    assert in_f % group_size == 0, "in_features must divide group_size"
    n_groups = in_f // group_size
    w_flat = w.reshape(out_f, n_groups, group_size)
    scales = w_flat.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = (w_flat / scales).round().clamp(-8, 7)
    return (q * scales).reshape_as(w)


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    dtype = torch.float32

    d_in, d_out = 64, 32
    n_per_task = 128
    tasks = ["a", "b"]
    beta = 0.5
    alpha = 0.01
    group_size = 32
    assert d_in % group_size == 0

    w_merged = torch.randn(d_out, d_in, device=device, dtype=dtype)
    w_experts = {t: torch.randn(d_out, d_in, device=device, dtype=dtype) for t in tasks}

    h_sum = torch.zeros(d_in, d_in, dtype=dtype, device=device)
    rhs_sum = torch.zeros(d_in, d_out, dtype=dtype, device=device)
    n_total = 0

    for task in tasks:
        w_e = w_experts[task]
        x_e = torch.randn(n_per_task, d_in, device=device, dtype=dtype)
        # Synthetic "merged" activations correlated with experts (not from a real forward pass).
        x_m = 0.9 * x_e + 0.1 * torch.randn(n_per_task, d_in, device=device, dtype=dtype)

        target = beta * x_m + (1.0 - beta) * x_e
        h_sum = h_sum + (x_m.T @ x_m)
        rhs_sum = rhs_sum + (x_m.T @ target) @ w_e.T
        n_total += n_per_task

    h_mean = h_sum / float(max(n_total, 1))
    rhs_mean = rhs_sum / float(max(n_total, 1))

    w_eff = ridge_solve_weight_eff(h_mean, rhs_mean, w_merged, alpha=alpha)
    w_q = fake_quant_int4_groups(w_eff, group_size=group_size)

    err_eff = torch.norm(w_eff - w_merged) / torch.norm(w_merged)
    err_q = torch.norm(w_eff - w_q) / torch.norm(w_eff)

    print("Toy E-PMQ linear ridge + fake-int4 quant")
    print(f"  d_in x d_out: {d_in} x {d_out}, tasks={tasks}, beta={beta}, alpha={alpha}")
    print(f"  group_size={group_size}")
    print(f"  ||W_eff - W_merged||_F / ||W_merged||_F = {float(err_eff):.4f}")
    print(f"  ||W_q - W_eff||_F / ||W_eff||_F     = {float(err_q):.4f}")
    print("OK")


if __name__ == "__main__":
    main()
