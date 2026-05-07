#!/usr/bin/env python3
"""
E-PMQ: sequential GPTQ on merged CLIP vision with per-block activation capture
(one forward per layer/task/stream for all Linear inputs in the block).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

CURRENT_DIR = os.path.dirname(__file__)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from epmq_solver import (  # noqa: E402
    build_expert_module_table,
    quantize_merged_model_epmq,
)
from src.clip_utils import load_clip_model  # noqa: E402
from src.eval_utils import evaluate_all_tasks  # noqa: E402
from src.quant_utils import get_model_size_mb  # noqa: E402
from src.task_configs import (  # noqa: E402
    get_task_names,
    normalize_clip_backbone,
    resolve_task_names,
)


def infer_backbone_from_path(model_path: str) -> str:
    probe = model_path.lower()
    if "patch16" in probe or "b-16" in probe or "b16" in probe:
        return "clip-vit-b-16"
    if "patch14" in probe or "l-14" in probe or "l14" in probe:
        return "clip-vit-l-14"
    return "clip-vit-b-32"


def load_merged_model(
    merged_model_path: str,
    *,
    model_type: str,
    device: str = "cpu",
    cache_dir=None,
):
    from transformers import CLIPModel, CLIPVisionModel

    model, processor = load_clip_model(
        device="cpu",
        cache_dir=cache_dir,
        model_type=model_type,
    )

    try:
        merged_vision = CLIPVisionModel.from_pretrained(
            merged_model_path, cache_dir=cache_dir,
        )
        model.vision_model.load_state_dict(merged_vision.vision_model.state_dict())
        print(f"  Loaded merged vision (CLIPVisionModel) from {merged_model_path}")
    except Exception:
        try:
            merged_clip = CLIPModel.from_pretrained(
                merged_model_path, cache_dir=cache_dir,
            )
            model.vision_model.load_state_dict(merged_clip.vision_model.state_dict())
            print(f"  Loaded merged vision (CLIPModel) from {merged_model_path}")
        except Exception:
            sd_path = os.path.join(merged_model_path, "pytorch_model.bin")
            if not os.path.exists(sd_path):
                sd_path = os.path.join(merged_model_path, "model.safetensors")
            sd = torch.load(sd_path, map_location="cpu", weights_only=True)
            model.vision_model.load_state_dict(sd)
            print(f"  Loaded merged vision (state_dict) from {sd_path}")

    model = model.to(device)
    model.eval()
    return model, processor


def main():
    p = argparse.ArgumentParser(
        description="E-PMQ: sequential GPTQ + feature-matching target (merged capture)",
    )
    p.add_argument("--merged_model", required=True, help="Merged vision checkpoint path")
    p.add_argument(
        "--alpha",
        "--lambda_reg",
        dest="alpha",
        type=float,
        default=1.0,
        help="Alpha in λ = (alpha / d) Tr(Σ_i X_q^T X_q) (default: 1)",
    )
    p.add_argument("--n_calibration", type=int, default=256, help="Calib samples per task")
    p.add_argument("--calib_batch_size", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=128, help="Eval batch size")
    p.add_argument(
        "--beta",
        "--target_interp",
        dest="beta",
        type=float,
        default=0.5,
        help="Beta in T_i = beta * X_q + (1 - beta) * X_i (default: 0.5)",
    )
    p.add_argument("--group_size", type=int, default=128)
    p.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[3, 4, 6, 8],
        help="Weight quantization: 3, 4, 6, or 8 bits (default: 4)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--output", default=None, help="JSON path for accuracies")
    p.add_argument(
        "--task-set",
        "--task_set",
        dest="task_set",
        default="TA8",
        help="Task family: TA8, TALL14, or TALL20 (default: TA8)",
    )
    p.add_argument("--tasks", nargs="+", default=None, help="Subset of tasks (default: all 8)")
    p.add_argument(
        "--backbone",
        default="auto",
        help="CLIP backbone: auto, clip-vit-b-16, clip-vit-b-32, or clip-vit-l-14",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Run quantization only; skip 8-dataset accuracy eval (much faster sweeps).",
    )
    args = p.parse_args()

    tasks = resolve_task_names(args.tasks) if args.tasks else get_task_names(args.task_set)
    backbone = (
        infer_backbone_from_path(args.merged_model)
        if args.backbone == "auto"
        else normalize_clip_backbone(args.backbone)
    )

    print("\n" + "=" * 60)
    print("  E-PMQ — sequential GPTQ + feature target (merged capture)")
    print(f"  merged_model:   {args.merged_model}")
    print(f"  backbone:       {backbone}")
    print(f"  alpha:          {args.alpha}")
    print(f"  beta:           {args.beta}")
    print(f"  bits:           {args.bits}")
    print(f"  n_calibration:  {args.n_calibration} / task")
    print(f"  tasks:          {tasks}")
    print("=" * 60 + "\n")

    t_wall0 = time.perf_counter()

    print("Loading merged model ...")
    t0 = time.perf_counter()
    model, processor = load_merged_model(
        args.merged_model,
        model_type=backbone,
        device="cpu",
        cache_dir=args.cache_dir,
    )
    t_load_merged = time.perf_counter() - t0
    print(f"  size (FP32): {get_model_size_mb(model):.1f} MB\n")

    print("Loading per-task expert vision modules ...")
    t0 = time.perf_counter()
    expert_modules = build_expert_module_table(
        tasks,
        cache_dir=args.cache_dir,
        model_type=backbone,
    )
    t_load_experts = time.perf_counter() - t0

    print("\nQuantizing (sequential, quant-aware activations) ...")
    t0 = time.perf_counter()
    model_q = quantize_merged_model_epmq(
        model,
        processor,
        expert_modules,
        tasks,
        n_samples=args.n_calibration,
        batch_size=args.calib_batch_size,
        alpha=args.alpha,
        beta=args.beta,
        group_size=args.group_size,
        bits=args.bits,
        cache_dir=args.cache_dir,
    )
    t_quant = time.perf_counter() - t0
    del expert_modules
    print(f"  size (INT{args.bits} vision): {get_model_size_mb(model_q):.1f} MB\n")

    model_q = model_q.to(args.device)
    t_eval = 0.0
    if args.skip_eval:
        print("Evaluating ... skipped (--skip-eval)\n")
        results = {"average": None, "_eval_skipped": True}
    else:
        print("Evaluating ...")
        t0 = time.perf_counter()
        results = evaluate_all_tasks(
            model_q,
            processor,
            device=args.device,
            batch_size=args.batch_size,
            cache_dir=args.cache_dir,
            tasks=tasks,
        )
        t_eval = time.perf_counter() - t0

    t_total = time.perf_counter() - t_wall0
    timing_s = {
        "load_merged": round(t_load_merged, 2),
        "load_experts": round(t_load_experts, 2),
        "quantize": round(t_quant, 2),
        "eval": round(t_eval, 2) if not args.skip_eval else None,
        "total": round(t_total, 2),
    }
    print("")
    print("── Phase timing (this process) ──")
    print(f"  load merged:   {timing_s['load_merged']:>10.1f} s")
    print(f"  load experts:  {timing_s['load_experts']:>10.1f} s")
    print(f"  quantize:      {timing_s['quantize']:>10.1f} s")
    if args.skip_eval:
        print(f"  eval:                skipped")
    else:
        print(f"  eval:          {timing_s['eval']:>10.1f} s")
    print(f"  total:         {timing_s['total']:>10.1f} s")
    print(
        "  (bash timing.csv is wall clock incl. tee; Python total may differ slightly.)\n",
    )

    payload = {
        "solver": "epmq",
        "merged_model": args.merged_model,
        "backbone": backbone,
        "alpha": args.alpha,
        "beta": args.beta,
        "bits": args.bits,
        "n_calibration": args.n_calibration,
        "tasks": tasks,
        "timing_s": timing_s,
        "results": {k: v for k, v in results.items()},
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
