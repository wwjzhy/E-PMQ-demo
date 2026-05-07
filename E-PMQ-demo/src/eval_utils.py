"""
Evaluation utilities for CLIP zero-shot image classification.
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .task_configs import TA8_EVAL_TASK_ORDER, build_task_configs, load_task_dataset, resolve_task_name
from .clip_utils import build_zero_shot_classifier, get_classnames, _extract_image_features


def evaluate_task(
    model,
    processor,
    task_name,
    device="cuda",
    batch_size=128,
    cache_dir=None,
    num_workers=4,
):
    """Evaluate a CLIP model on a specific task. Returns accuracy (0-100)."""
    task_cfg = build_task_configs()[resolve_task_name(task_name)]
    classnames = get_classnames(task_name, cache_dir=cache_dir)
    templates = task_cfg["templates"]

    classifier_weights = build_zero_shot_classifier(
        model, processor, classnames, templates, device=device
    )

    dataset = load_task_dataset(task_name, split="test", cache_dir=cache_dir)

    correct = 0
    total = 0
    n_batches = (len(dataset) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(dataset), batch_size), total=n_batches, desc=f"Eval {task_name}"):
        batch = dataset[i : i + batch_size]
        images = batch["image"]
        labels = torch.tensor(batch["label"], device=device)

        pixel_inputs = processor(images=images, return_tensors="pt")
        pixel_values = pixel_inputs["pixel_values"].to(device)

        with torch.no_grad():
            image_features = _extract_image_features(model, pixel_values=pixel_values)
            image_features = F.normalize(image_features, dim=-1)

        logits = 100.0 * image_features.float() @ classifier_weights.T.float()
        preds = logits.argmax(dim=-1)

        correct += (preds == labels).sum().item()
        total += len(labels)

    accuracy = 100.0 * correct / total
    return accuracy


def evaluate_all_tasks(model, processor, device="cuda", batch_size=128, cache_dir=None, tasks=None):
    """Evaluate on all (or selected) tasks. Returns dict of {task: accuracy}."""
    if tasks is None:
        tasks = list(TA8_EVAL_TASK_ORDER)

    results = {}
    for task_name in tqdm(tasks, desc="Evaluate tasks"):
        acc = evaluate_task(
            model, processor, task_name,
            device=device, batch_size=batch_size, cache_dir=cache_dir,
        )
        results[task_name] = acc
        print(f"  {task_name}: {acc:.2f}%")

    avg = sum(results.values()) / len(results)
    results["average"] = avg
    print(f"  Average: {avg:.2f}%")
    return results
