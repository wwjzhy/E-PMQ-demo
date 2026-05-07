"""
CLIP model utilities: loading, vision encoder swapping, classifier building.
"""

import os

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor, CLIPVisionModel
from tqdm import tqdm

from .task_configs import (
    build_task_configs,
    get_clip_base_model,
    load_task_dataset,
    normalize_clip_backbone,
    resolve_task_name,
)


def load_clip_model(
    model_name=None,
    device="cuda",
    dtype=torch.float32,
    cache_dir=None,
    model_type=None,
):
    backbone = normalize_clip_backbone(model_type)
    base_model = get_clip_base_model(backbone)
    resolved_model_name = model_name or base_model
    model = CLIPModel.from_pretrained(
        resolved_model_name,
        cache_dir=cache_dir,
        torch_dtype=dtype,
    )
    processor = CLIPProcessor.from_pretrained(base_model, cache_dir=cache_dir)
    model = model.to(device)
    model.eval()
    return model, processor


def load_finetuned_clip(
    task_name,
    device="cuda",
    dtype=torch.float32,
    cache_dir=None,
    model_type=None,
):
    """Load CLIP model with fine-tuned vision encoder for a specific task."""
    backbone = normalize_clip_backbone(model_type)
    tasks = build_task_configs(backbone)
    task_cfg = tasks[resolve_task_name(task_name)]
    model, processor = load_clip_model(
        model_name=get_clip_base_model(backbone),
        device=device,
        dtype=dtype,
        cache_dir=cache_dir,
        model_type=backbone,
    )
    finetuned_vision = CLIPVisionModel.from_pretrained(
        task_cfg["finetuned_model"],
        cache_dir=cache_dir,
        torch_dtype=dtype,
    )
    model.vision_model.load_state_dict(finetuned_vision.vision_model.state_dict())
    model = model.to(device)
    model.eval()
    return model, processor


def get_classnames(task_name, cache_dir=None):
    """Get class names for a task. Uses hardcoded names if available, otherwise loads from dataset."""
    task_cfg = build_task_configs()[resolve_task_name(task_name)]
    if task_cfg["classnames"] is not None:
        return task_cfg["classnames"]

    dataset = load_task_dataset(task_name, split="test", cache_dir=cache_dir)
    names = dataset.features["label"].names
    cleaned = [name.replace("_", " ") for name in names]
    return cleaned


def _extract_text_features(model, **kwargs):
    """Extract projected text features via text_model + text_projection.

    Bypasses get_text_features() which can return non-tensor objects in some
    transformers versions.
    """
    text_outputs = model.text_model(**kwargs)
    pooled_output = text_outputs[1]
    return model.text_projection(pooled_output)


def _extract_image_features(model, **kwargs):
    """Extract projected image features via vision_model + visual_projection.

    Bypasses get_image_features() which can return non-tensor objects in some
    transformers versions.
    """
    vision_outputs = model.vision_model(**kwargs)
    pooled_output = vision_outputs[1]
    return model.visual_projection(pooled_output)


def build_zero_shot_classifier(model, processor, classnames, templates, device="cuda"):
    """Build zero-shot classification weights from text templates.

    Returns a (num_classes, embed_dim) tensor of normalized text embeddings.
    """
    all_weights = []
    with torch.no_grad():
        for classname in tqdm(classnames, desc="Building classifier", leave=False):
            texts = [t.format(classname) for t in templates]
            inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
            text_features = _extract_text_features(model, **inputs)
            text_features = F.normalize(text_features, dim=-1)
            class_embedding = text_features.mean(dim=0)
            class_embedding = F.normalize(class_embedding, dim=-1)
            all_weights.append(class_embedding)
    return torch.stack(all_weights, dim=0)


def get_vision_state_dict(model_name_or_path, cache_dir=None):
    """Extract the vision encoder state dict from a model path (CLIPVisionModel or CLIPModel)."""
    try:
        vision_model = CLIPVisionModel.from_pretrained(model_name_or_path, cache_dir=cache_dir)
        return vision_model.vision_model.state_dict()
    except Exception:
        clip_model = CLIPModel.from_pretrained(model_name_or_path, cache_dir=cache_dir)
        return clip_model.vision_model.state_dict()
