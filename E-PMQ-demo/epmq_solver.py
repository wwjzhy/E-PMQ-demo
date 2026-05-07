# pyright: reportMissingImports=false
"""
Sequential GPTQ on a merged CLIP vision encoder with a feature-matching ridge target.

Calibration collects **all** ``nn.Linear`` inputs in each encoder block in one
forward pass per (layer, task, stream) via hooks, then runs layer-wise GPTQ in
fixed order.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from src.clip_utils import load_finetuned_clip
from src.gptq import (
    _compute_proj_input,
    _get_initial_hidden_states,
    _prepare_calibration_data,
    gptq_quantize_weight_int4,
)
from src.packed_linear import PackedInt4Linear, PackedInt8Linear

ExpertModules = Dict[str, Dict[str, nn.Module]]


def build_expert_module_table(
    tasks: List[str],
    cache_dir: Optional[str] = None,
    model_type: Optional[str] = None,
) -> ExpertModules:
    """Load per-task expert vision modules once and keep only what the solver needs."""
    table: ExpertModules = {}
    for task in tasks:
        print(f"  Loading expert model: {task} ...")
        expert, _ = load_finetuned_clip(
            task,
            device="cpu",
            cache_dir=cache_dir,
            model_type=model_type,
        )
        expert = expert.cpu().float()
        expert.eval()
        table[task] = {
            "vision_model": expert.vision_model,
            "visual_projection": expert.visual_projection,
        }
        del expert
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return table


def _resolve_named_child(root: nn.Module, dotted_name: str) -> nn.Module:
    mod = root
    for part in dotted_name.split("."):
        mod = getattr(mod, part)
    return mod


def _solve_W_eff(
    H_q: torch.Tensor,
    rhs: torch.Tensor,
    lam: float,
    w_merged: torch.Tensor,
) -> torch.Tensor:
    """Solve ``(H_q + λ I) W^T = rhs + λ W_merged^T``."""
    d = H_q.shape[0]
    A = H_q + float(lam) * torch.eye(d, device=H_q.device, dtype=H_q.dtype)
    B = rhs + float(lam) * w_merged.T.contiguous()
    wt = torch.linalg.solve(A, B)
    return wt.T.contiguous()


def _effective_lambda(H_q: torch.Tensor, alpha: float) -> float:
    """Return ``λ = (alpha / d) Tr(H_q)`` with a tiny numerical floor."""
    d = H_q.shape[0]
    lam = max(float(alpha), 0.0) * float(H_q.trace().item()) / float(d)
    if lam == 0.0:
        lam = 1e-8
    return lam


def _build_regularized_curvature(H_q: torch.Tensor, alpha: float) -> torch.Tensor:
    lam = _effective_lambda(H_q, alpha)
    eye = torch.eye(H_q.shape[0], device=H_q.device, dtype=H_q.dtype)
    return H_q + lam * eye


def _forward_order_linear_subnames(
    block: nn.Module,
    hidden_states: torch.Tensor,
    batch_size: int,
) -> List[str]:
    """Return linear submodules in the order they execute during a forward pass."""
    device = next(block.parameters()).device
    recorded = set()
    order: List[str] = []
    hooks = []

    for name, mod in block.named_modules():
        if not isinstance(mod, nn.Linear):
            continue

        def _make_hook(sn: str):
            def hook_fn(_mod, _inp, _out):
                if sn not in recorded:
                    recorded.add(sn)
                    order.append(sn)

            return hook_fn

        hooks.append(mod.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        n = min(int(hidden_states.shape[0]), int(batch_size))
        if n < 1:
            for h in hooks:
                h.remove()
            return []
        hs = hidden_states[:n].to(device)
        _call_block_compat(block, hs)

    for h in hooks:
        h.remove()
    return order


def _call_block_compat(block: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Support both older and newer transformers CLIPEncoderLayer signatures."""
    try:
        out = block(hidden_states, None)
    except TypeError:
        out = block(hidden_states, None, None)
    if isinstance(out, tuple):
        return out[0]
    return out


@torch.no_grad()
def _forward_block_compat(
    block: nn.Module,
    hidden_states: torch.Tensor,
    batch_size: int = 32,
) -> torch.Tensor:
    """Forward through a CLIPEncoderLayer and return CPU float32 outputs."""
    device = next(block.parameters()).device
    parts = []

    for i in range(0, hidden_states.shape[0], batch_size):
        hs = hidden_states[i : i + batch_size].to(device)
        out = _call_block_compat(block, hs)
        parts.append(out.cpu().float())

    return torch.cat(parts, dim=0)


def _collect_block_inputs_all_linears(
    block: nn.Module,
    hidden_states: torch.Tensor,
    *,
    batch_size: int,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """One forward pass over ``hidden_states`` through ``block``; collect every
    ``nn.Linear`` input and uniform per-token weights (all ones).

    Returns ``subname -> {"x", "token_w"}`` with tensors suitable for the
    ridge / GPTQ accumulation on each Linear.
    """
    device = next(block.parameters()).device
    buckets_x: Dict[str, List[torch.Tensor]] = {}
    buckets_w: Dict[str, List[torch.Tensor]] = {}
    hooks = []

    for name, mod in block.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        buckets_x[name] = []
        buckets_w[name] = []

        def _make_hook(sn: str):
            def hook_fn(_m, inp, _out):
                x_raw = inp[0].detach().float().cpu()
                token_w = torch.ones(
                    x_raw.shape[:-1], device=x_raw.device, dtype=x_raw.dtype,
                ).float().cpu()
                buckets_x[sn].append(x_raw.reshape(-1, x_raw.shape[-1]))
                buckets_w[sn].append(token_w.reshape(-1))

            return hook_fn

        hooks.append(mod.register_forward_hook(_make_hook(name)))

    try:
        with torch.no_grad():
            for i in range(0, hidden_states.shape[0], batch_size):
                batch = hidden_states[i : i + batch_size].to(device)
                _call_block_compat(block, batch)
    finally:
        for h in hooks:
            h.remove()

    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, xs in buckets_x.items():
        if not xs:
            continue
        out[name] = {
            "x": torch.cat(xs, dim=0),
            "token_w": torch.cat(buckets_w[name], dim=0),
        }
    return out


def _replace_linear_with_quantized(
    parent: nn.Module,
    child_name: str,
    qw: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    bits: int,
) -> None:
    child = getattr(parent, child_name)
    if not isinstance(child, nn.Linear):
        return
    bias = child.bias.data if child.bias is not None else None
    if bits == 4:
        packed = PackedInt4Linear.from_pre_quantized(
            qw, scales, bias=bias, group_size=group_size,
        )
    elif bits in (3, 6, 8):
        packed = PackedInt8Linear.from_pre_quantized(
            qw, scales, bias=bias, group_size=group_size, bits=bits,
        )
    else:
        raise ValueError(f"bits must be one of 3, 4, 6, or 8, got {bits}")
    setattr(parent, child_name, packed)


def quantize_merged_model_epmq(
    model: nn.Module,
    processor,
    expert_modules: ExpertModules,
    tasks: List[str],
    n_samples: int = 256,
    batch_size: int = 32,
    alpha: float = 1.0,
    beta: float = 0.5,
    group_size: int = 128,
    bits: int = 4,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    """Sequential GPTQ on merged CLIP vision with merged-block activation capture."""
    if int(bits) not in (3, 4, 6, 8):
        raise ValueError(f"bits must be one of 3, 4, 6, or 8, got {bits}")
    bits = int(bits)
    beta = min(max(float(beta), 0.0), 1.0)

    model_q = copy.deepcopy(model).cpu().float()
    model_q.eval()
    vision_q = model_q.vision_model
    layers_q = vision_q.encoder.layers
    n_layers = len(layers_q)

    pixel_by_task: Dict[str, torch.Tensor] = {}
    for task in tasks:
        pixel_by_task[task] = _prepare_calibration_data(
            processor,
            task,
            n_samples=n_samples,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )

    hidden_q_by_task: Dict[str, torch.Tensor] = {}
    hidden_i_by_task: Dict[str, torch.Tensor] = {}
    for task in tasks:
        hidden_q_by_task[task] = _get_initial_hidden_states(
            vision_q,
            pixel_by_task[task],
            batch_size=batch_size,
        )
        hidden_i_by_task[task] = _get_initial_hidden_states(
            expert_modules[task]["vision_model"],
            pixel_by_task[task],
            batch_size=batch_size,
        )
    del pixel_by_task

    for idx in range(n_layers):
        block_q = layers_q[idx]
        probe_hs = hidden_q_by_task[tasks[0]]
        linear_order = _forward_order_linear_subnames(
            block_q,
            probe_hs,
            batch_size=batch_size,
        )

        per_task_q: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        per_task_i: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        for task in tasks:
            expert_block = expert_modules[task]["vision_model"].encoder.layers[idx]
            per_task_q[task] = _collect_block_inputs_all_linears(
                block_q,
                hidden_q_by_task[task],
                batch_size=batch_size,
            )
            per_task_i[task] = _collect_block_inputs_all_linears(
                expert_block,
                hidden_i_by_task[task],
                batch_size=batch_size,
            )

        for subname in linear_order:
            parts = subname.split(".")
            parent_q = block_q
            for part in parts[:-1]:
                parent_q = getattr(parent_q, part)
            child_q = getattr(parent_q, parts[-1])
            if not isinstance(child_q, nn.Linear):
                continue

            full_name = f"vision_model.encoder.layers.{idx}.{subname}"
            w_merged = child_q.weight.data.float().clone().cpu()

            H_q_sum = None
            rhs_sum = None
            for task in tasks:
                expert_block = expert_modules[task]["vision_model"].encoder.layers[idx]
                q_payload = per_task_q[task].get(subname)
                i_payload = per_task_i[task].get(subname)
                if not q_payload or not i_payload:
                    continue

                X_q = q_payload["x"].float()
                X_i = i_payload["x"].float()
                token_w = q_payload["token_w"].float()
                if X_q.shape != X_i.shape:
                    raise ValueError(
                        f"Feature shape mismatch for task={task!r}, layer={full_name!r}: "
                        f"X_q={tuple(X_q.shape)} vs X_i={tuple(X_i.shape)}"
                    )
                if X_q.shape[0] == 0:
                    continue

                weighted_X_q = X_q * token_w.unsqueeze(-1)
                T_i = beta * X_q + (1.0 - beta) * X_i
                weighted_T_i = T_i * token_w.unsqueeze(-1)

                H_i = X_q.T @ weighted_X_q
                cross_i = X_q.T @ weighted_T_i
                W_i = _resolve_named_child(expert_block, subname).weight.data.float().cpu()
                rhs_i = cross_i @ W_i.T

                if H_q_sum is None:
                    H_q_sum = H_i
                    rhs_sum = rhs_i
                else:
                    H_q_sum = H_q_sum + H_i
                    rhs_sum = rhs_sum + rhs_i

            if H_q_sum is None or rhs_sum is None:
                continue

            H_q_sum = H_q_sum.cpu()
            rhs_sum = rhs_sum.cpu()
            lam_eff = _effective_lambda(H_q_sum, alpha)
            H_reg = _build_regularized_curvature(H_q_sum, alpha)
            w_eff = _solve_W_eff(H_q_sum, rhs_sum, lam_eff, w_merged)

            qw, scales = gptq_quantize_weight_int4(
                w_eff,
                H_reg,
                bits=bits,
                group_size=group_size,
            )
            _replace_linear_with_quantized(
                parent_q,
                parts[-1],
                qw,
                scales,
                group_size,
                bits,
            )

        new_hidden_q: Dict[str, torch.Tensor] = {}
        new_hidden_i: Dict[str, torch.Tensor] = {}
        for task in tasks:
            expert_block = expert_modules[task]["vision_model"].encoder.layers[idx]
            new_hidden_q[task] = _forward_block_compat(
                block_q,
                hidden_q_by_task[task],
                batch_size=batch_size,
            )
            new_hidden_i[task] = _forward_block_compat(
                expert_block,
                hidden_i_by_task[task],
                batch_size=batch_size,
            )
        hidden_q_by_task = new_hidden_q
        hidden_i_by_task = new_hidden_i

    proj_q = model_q.visual_projection
    if isinstance(proj_q, nn.Linear):
        w_merged = proj_q.weight.data.float().clone().cpu()
        H_q_sum = None
        rhs_sum = None
        for task in tasks:
            X_q = _compute_proj_input(vision_q, hidden_q_by_task[task]).reshape(
                -1, proj_q.in_features,
            ).float()
            X_i = _compute_proj_input(
                expert_modules[task]["vision_model"],
                hidden_i_by_task[task],
            ).reshape(-1, proj_q.in_features).float()
            if X_q.shape != X_i.shape:
                raise ValueError(
                    f"Projection feature shape mismatch for task={task!r}: "
                    f"X_q={tuple(X_q.shape)} vs X_i={tuple(X_i.shape)}"
                )
            if X_q.shape[0] == 0:
                continue

            T_i = beta * X_q + (1.0 - beta) * X_i
            H_i = X_q.T @ X_q
            cross_i = X_q.T @ T_i
            W_i = expert_modules[task]["visual_projection"].weight.data.float().cpu()
            rhs_i = cross_i @ W_i.T

            if H_q_sum is None:
                H_q_sum = H_i
                rhs_sum = rhs_i
            else:
                H_q_sum = H_q_sum + H_i
                rhs_sum = rhs_sum + rhs_i

        if H_q_sum is not None and rhs_sum is not None:
            H_q_sum = H_q_sum.cpu()
            rhs_sum = rhs_sum.cpu()
            lam_eff = _effective_lambda(H_q_sum, alpha)
            H_reg = _build_regularized_curvature(H_q_sum, alpha)
            w_eff = _solve_W_eff(H_q_sum, rhs_sum, lam_eff, w_merged)

            qw, scales = gptq_quantize_weight_int4(
                w_eff,
                H_reg,
                bits=bits,
                group_size=group_size,
            )
            if bits == 4:
                model_q.visual_projection = PackedInt4Linear.from_pre_quantized(
                    qw,
                    scales,
                    bias=proj_q.bias.data if proj_q.bias is not None else None,
                    group_size=group_size,
                )
            else:
                model_q.visual_projection = PackedInt8Linear.from_pre_quantized(
                    qw,
                    scales,
                    bias=proj_q.bias.data if proj_q.bias is not None else None,
                    group_size=group_size,
                    bits=bits,
                )

    return model_q
