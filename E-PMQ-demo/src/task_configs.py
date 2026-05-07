"""
Task configurations for the E-PMQ CLIP demo.

This file now mirrors the broader TA8/TALL14/TALL20 task families used by the
FusionBench CLIP model pools while keeping the default behaviour compatible
with the existing 8-task experiments.
"""

from __future__ import annotations

import os
from copy import deepcopy


# Optional local snapshots: if CLIP_DATASETS_ROOT is set, mirrored datasets can resolve from disk first.
DATASETS_ROOT = os.environ.get("CLIP_DATASETS_ROOT", "")
DEFAULT_CLIP_BACKBONE = "clip-vit-b-32"


def clip_hf_namespace() -> str:
    """HF user/org id hosting mirrored datasets and FusionBench-style fine-tuned CLIP repos.

    For supplementary / double-blind code: avoid hardcoding a recognizable Hub username here.
    Set ``CLIP_HF_NAMESPACE`` (preferred) or ``CLIP_FINETUNED_ORG`` (legacy compat) instead.
    """
    ns = (
        os.environ.get("CLIP_HF_NAMESPACE", "").strip()
        or os.environ.get("CLIP_FINETUNED_ORG", "").strip()
    )
    if not ns:
        raise RuntimeError(
            "Set CLIP_HF_NAMESPACE (recommended) or CLIP_FINETUNED_ORG to the Hugging Face user/org "
            "that hosts the dataset mirrors and fine-tuned CLIP checkpoints expected by this code. "
            "See README in this repository.",
        )
    return ns


CLIP_BACKBONES = {
    "clip-vit-b-16": {
        "base_model": "openai/clip-vit-base-patch16",
        "model_prefix": "clip-vit-base-patch16",
    },
    "clip-vit-b-32": {
        "base_model": "openai/clip-vit-base-patch32",
        "model_prefix": "clip-vit-base-patch32",
    },
    "clip-vit-l-14": {
        "base_model": "openai/clip-vit-large-patch14",
        "model_prefix": "clip-vit-large-patch14",
    },
}

CLIP_BACKBONE_ALIASES = {
    "b16": "clip-vit-b-16",
    "clip-b16": "clip-vit-b-16",
    "clip-vit-b-16": "clip-vit-b-16",
    "clip_vit_b_16": "clip-vit-b-16",
    "clip-vit-base-patch16": "clip-vit-b-16",
    "clip-vit-base-patch-16": "clip-vit-b-16",
    "b32": "clip-vit-b-32",
    "clip-b32": "clip-vit-b-32",
    "clip-vit-b-32": "clip-vit-b-32",
    "clip_vit_b_32": "clip-vit-b-32",
    "clip-vit-base-patch32": "clip-vit-b-32",
    "clip-vit-base-patch-32": "clip-vit-b-32",
    "l14": "clip-vit-l-14",
    "clip-l14": "clip-vit-l-14",
    "clip-vit-l-14": "clip-vit-l-14",
    "clip_vit_l_14": "clip-vit-l-14",
    "clip-vit-large-patch14": "clip-vit-l-14",
    "clip-vit-large-patch-14": "clip-vit-l-14",
}

TASK_SET_DEFINITIONS = {
    "TA8": [
        "sun397",
        "stanford-cars",
        "resisc45",
        "eurosat",
        "svhn",
        "gtsrb",
        "mnist",
        "dtd",
    ],
    "TALL14": [
        "sun397",
        "stanford-cars",
        "resisc45",
        "eurosat",
        "svhn",
        "gtsrb",
        "mnist",
        "dtd",
        "oxford_flowers102",
        "pcam",
        "fer2013",
        "oxford-iiit-pet",
        "stl10",
        "cifar100",
    ],
    "TALL20": [
        "sun397",
        "stanford-cars",
        "resisc45",
        "eurosat",
        "svhn",
        "gtsrb",
        "mnist",
        "dtd",
        "oxford_flowers102",
        "pcam",
        "fer2013",
        "oxford-iiit-pet",
        "stl10",
        "cifar100",
        "cifar10",
        "food101",
        "fashion_mnist",
        "emnist_letters",
        "kmnist",
        "rendered-sst2",
    ],
}

TASK_SET_ALIASES = {
    "8": "TA8",
    "ta8": "TA8",
    "tall8": "TA8",
    "14": "TALL14",
    "tall14": "TALL14",
    "20": "TALL20",
    "tall20": "TALL20",
}

TASK_NAME_ALIASES = {
    "stanford_cars": "stanford-cars",
    "stanford-cars": "stanford-cars",
    "oxford_iiit_pet": "oxford-iiit-pet",
    "oxford-iiit-pet": "oxford-iiit-pet",
    "rendered_sst2": "rendered-sst2",
    "rendered-sst2": "rendered-sst2",
}


def _dataset_candidates(*paths: str) -> list[str]:
    return [p for p in paths if p and os.path.exists(p)]


TASK_SPECS = {
    "sun397": {
        "dataset_candidates": [],
        "hub_dataset_repo": "sun397",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "sun397",
        "templates": ["a photo of a {}.", "a photo of the {}."],
        "classnames": None,
    },
    "stanford-cars": {
        "dataset_candidates": [],
        "hub_dataset_repo": "stanford_cars",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "stanford-cars",
        "templates": [
            "a photo of a {}.",
            "a photo of the {}.",
            "a photo of my {}.",
            "i love my {}!",
            "a photo of my dirty {}.",
            "a photo of my clean {}.",
            "a photo of my new {}.",
            "a photo of my old {}.",
        ],
        "classnames": None,
    },
    "resisc45": {
        "dataset_candidates": [],
        "hub_dataset_repo": "resisc45",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "resisc45",
        "templates": [
            "satellite imagery of {}.",
            "aerial imagery of {}.",
            "satellite photo of {}.",
            "aerial photo of {}.",
            "satellite view of {}.",
            "aerial view of {}.",
            "satellite imagery of a {}.",
            "aerial imagery of a {}.",
            "satellite photo of a {}.",
            "aerial photo of a {}.",
            "satellite view of a {}.",
            "aerial view of a {}.",
        ],
        "classnames": None,
    },
    "eurosat": {
        "dataset_candidates": [],
        "hub_dataset_repo": "eurosat",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "eurosat",
        "templates": [
            "a centered satellite photo of {}.",
            "a centered satellite photo of a {}.",
            "a centered satellite photo of the {}.",
        ],
        "classnames": [
            "annual crop land",
            "forest",
            "brushland or herbaceous vegetation land",
            "highway or road",
            "industrial buildings or commercial buildings",
            "pasture land",
            "permanent crop land",
            "residential buildings or homes or apartments",
            "river",
            "sea or lake",
        ],
    },
    "svhn": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/ufldl-stanford/svhn" if DATASETS_ROOT else "",
        ),
        "dataset_path": "svhn",
        "dataset_config": "cropped_digits",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "svhn",
        "templates": ['a photo of the number: "{}".'],
        "classnames": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    },
    "gtsrb": {
        "dataset_candidates": [],
        "hub_dataset_repo": "gtsrb",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "gtsrb",
        "templates": [
            'a zoomed in photo of a "{}" traffic sign.',
            'a centered photo of a "{}" traffic sign.',
            'a close up photo of a "{}" traffic sign.',
        ],
        "classnames": [
            "red and white circle 20 kph speed limit",
            "red and white circle 30 kph speed limit",
            "red and white circle 50 kph speed limit",
            "red and white circle 60 kph speed limit",
            "red and white circle 70 kph speed limit",
            "red and white circle 80 kph speed limit",
            "end of red and white circle 80 kph speed limit",
            "red and white circle 100 kph speed limit",
            "red and white circle 120 kph speed limit",
            "red and white diamond no passing",
            "red and white diamond no passing for heavy vehicles",
            "red and white triangle right of way at next intersection",
            "white and yellow diamond priority road",
            "red and white upside down triangle yield",
            "octagonal red and white stop",
            "empty red and white circle",
            "red and white circle no heavy vehicles",
            "red circle white background no entry",
            "red and white triangle with exclamation mark warning",
            "red and white triangle with left curve warning",
            "red and white triangle with right curve warning",
            "red and white triangle with double curve warning",
            "red and white triangle with bumpy road warning",
            "red and white triangle with slippery road warning",
            "red and white triangle road narrows on right warning",
            "red and white triangle with construction warning",
            "red and white triangle with traffic light warning",
            "red and white triangle with pedestrian warning",
            "red and white triangle with children warning",
            "red and white triangle with bicycle warning",
            "red and white triangle with ice or snow warning",
            "red and white triangle with wild animal warning",
            "white circle with gray strike through no speed limit",
            "blue circle with white right turn arrow mandatory",
            "blue circle with white left turn arrow mandatory",
            "blue circle with white forward arrow mandatory",
            "blue circle with white forward or right turn arrow mandatory",
            "blue circle with white forward or left turn arrow mandatory",
            "blue circle with white keep right arrow mandatory",
            "blue circle with white keep left arrow mandatory",
            "blue circle with white roundabout mandatory",
            "white circle with gray strike through end of no passing",
            "white circle with gray strike through end of no passing for heavy vehicles",
        ],
    },
    "mnist": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/ylecun/mnist" if DATASETS_ROOT else "",
        ),
        "dataset_path": "mnist",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "mnist",
        "templates": ['a photo of the number: "{}".'],
        "classnames": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    },
    "dtd": {
        "dataset_candidates": [],
        "hub_dataset_repo": "dtd",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "dtd",
        "templates": [
            "{} texture.",
            "{} pattern.",
            "{} thing.",
            "{} object.",
            "a photo of a {} texture.",
            "a photo of a {} pattern.",
            "a photo of a {} thing.",
            "a photo of a {} object.",
        ],
        "classnames": None,
    },
    "oxford_flowers102": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/dpdl-benchmark/oxford_flowers102" if DATASETS_ROOT else "",
        ),
        "dataset_path": "dpdl-benchmark/oxford_flowers102",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "oxford_flowers102",
        "templates": [
            "a photo of a {}, a type of flower.",
            "a close-up photo of a {}, a type of flower.",
        ],
        "classnames": None,
    },
    "pcam": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/1aurent/PatchCamelyon" if DATASETS_ROOT else "",
        ),
        "dataset_path": "1aurent/PatchCamelyon",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "pcam",
        "templates": [
            "a pathology slide patch of {}.",
            "a histopathology image showing {}.",
        ],
        "classnames": [
            "normal lymph node tissue",
            "lymph node tissue with metastatic tumor",
        ],
    },
    "fer2013": {
        "dataset_loader": "fer2013",
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/clip-benchmark/wds_fer2013" if DATASETS_ROOT else "",
        ),
        "dataset_path": "clip-benchmark/wds_fer2013",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "fer2013",
        "templates": [
            "a face showing {}.",
            "a facial expression of {}.",
        ],
        "classnames": [
            "angry",
            "disgust",
            "fear",
            "happy",
            "sad",
            "surprise",
            "neutral",
        ],
    },
    "oxford-iiit-pet": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/timm/oxford-iiit-pet" if DATASETS_ROOT else "",
        ),
        "dataset_path": "timm/oxford-iiit-pet",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "oxford-iiit-pet",
        "templates": [
            "a photo of a {}, a type of pet.",
            "a photo of the pet breed {}.",
        ],
        "classnames": None,
    },
    "stl10": {
        "dataset_candidates": [],
        "hub_dataset_repo": "stl10",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "stl10",
        "templates": ["a photo of a {}.", "a photo of the {}."],
        "classnames": None,
    },
    "cifar100": {
        "dataset_candidates": [],
        "hub_dataset_repo": "cifar100",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "cifar100",
        "templates": ["a photo of a {}.", "a blurry photo of a {}."],
        "classnames": None,
    },
    "cifar10": {
        "dataset_candidates": [],
        "hub_dataset_repo": "cifar10",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "cifar10",
        "templates": ["a photo of a {}.", "a blurry photo of a {}."],
        "classnames": None,
    },
    "food101": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/ethz/food101" if DATASETS_ROOT else "",
        ),
        "dataset_path": "ethz/food101",
        "train_split": "train",
        "test_split": "validation",
        "model_suffix": "food101",
        "templates": [
            "a photo of {}, a type of food.",
            "a dish of {}.",
        ],
        "classnames": None,
    },
    "fashion_mnist": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/zalando-datasets/fashion_mnist" if DATASETS_ROOT else "",
        ),
        "dataset_path": "zalando-datasets/fashion_mnist",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "fashion_mnist",
        "templates": ["a photo of a {}.", "an image of {}."],
        "classnames": [
            "t-shirt or top",
            "trouser",
            "pullover",
            "dress",
            "coat",
            "sandal",
            "shirt",
            "sneaker",
            "bag",
            "ankle boot",
        ],
    },
    "emnist_letters": {
        "dataset_candidates": [],
        "hub_dataset_repo": "emnist_letters",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "emnist_letters",
        "templates": ['a handwritten letter "{}".'],
        "classnames": None,
    },
    "kmnist": {
        "dataset_candidates": [],
        "hub_dataset_repo": "kmnist",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "kmnist",
        "templates": ['a handwritten Japanese character "{}".'],
        "classnames": None,
    },
    "rendered-sst2": {
        "dataset_candidates": _dataset_candidates(
            f"{DATASETS_ROOT}/nateraw/rendered-sst2" if DATASETS_ROOT else "",
        ),
        "dataset_path": "nateraw/rendered-sst2",
        "train_split": "train",
        "test_split": "test",
        "model_suffix": "rendered-sst2",
        "templates": [
            'a rendered sentence with {} sentiment.',
            'an image of text expressing {} sentiment.',
        ],
        "classnames": ["negative", "positive"],
    },
}


def normalize_clip_backbone(model_type: str | None = None) -> str:
    if model_type is None:
        return DEFAULT_CLIP_BACKBONE
    key = model_type.strip().lower().replace("_", "-")
    normalized = CLIP_BACKBONE_ALIASES.get(key, key)
    if normalized not in CLIP_BACKBONES:
        supported = ", ".join(sorted(CLIP_BACKBONES))
        raise ValueError(
            f"Unsupported CLIP backbone: {model_type!r}. Supported: {supported}",
        )
    return normalized


def normalize_task_set(task_set: str | None = None) -> str:
    if task_set is None:
        return "TA8"
    key = task_set.strip().lower().replace("_", "")
    normalized = TASK_SET_ALIASES.get(key, task_set.upper())
    if normalized not in TASK_SET_DEFINITIONS:
        supported = ", ".join(TASK_SET_DEFINITIONS)
        raise ValueError(f"Unsupported task set: {task_set!r}. Supported: {supported}")
    return normalized


def resolve_task_name(task_name: str) -> str:
    key = task_name.strip()
    if key in TASK_SPECS:
        return key
    normalized = TASK_NAME_ALIASES.get(key, TASK_NAME_ALIASES.get(key.lower(), key))
    if normalized not in TASK_SPECS:
        supported = ", ".join(sorted(TASK_SPECS))
        raise KeyError(f"Unsupported task: {task_name!r}. Supported: {supported}")
    return normalized


def resolve_task_names(task_names: list[str]) -> list[str]:
    return [resolve_task_name(task_name) for task_name in task_names]


def get_task_names(task_set: str | None = None) -> list[str]:
    return list(TASK_SET_DEFINITIONS[normalize_task_set(task_set)])


def get_clip_backbone_config(model_type: str | None = None) -> dict[str, str]:
    return deepcopy(CLIP_BACKBONES[normalize_clip_backbone(model_type)])


def get_clip_base_model(model_type: str | None = None) -> str:
    return get_clip_backbone_config(model_type)["base_model"]


def _resolve_dataset_path(task_cfg: dict) -> str:
    hub_repo = task_cfg.get("hub_dataset_repo")
    if DATASETS_ROOT and hub_repo:
        mirror = f"{DATASETS_ROOT}/{clip_hf_namespace()}/{hub_repo}"
        if os.path.exists(mirror):
            return mirror
    for candidate in task_cfg.get("dataset_candidates", []):
        if candidate and os.path.exists(candidate):
            return candidate
    if hub_repo is not None:
        return f"{clip_hf_namespace()}/{hub_repo}"
    return task_cfg["dataset_path"]


def load_task_dataset(task_name: str, split: str, cache_dir=None):
    from datasets import load_dataset

    canonical_task = resolve_task_name(task_name)
    task_cfg = TASK_SPECS[canonical_task]
    split_name = task_cfg[f"{split}_split"]
    loader = task_cfg.get("dataset_loader", "hf")

    if loader == "fer2013":
        dataset = load_dataset(
            _resolve_dataset_path(task_cfg),
            split=split_name,
            cache_dir=cache_dir,
        )
        columns = set(dataset.column_names)
        if "__key__" in columns:
            dataset = dataset.remove_columns(["__key__"])
        if "__url__" in columns:
            dataset = dataset.remove_columns(["__url__"])
        if "jpg" in dataset.column_names:
            dataset = dataset.rename_column("jpg", "image")
        if "cls" in dataset.column_names:
            dataset = dataset.rename_column("cls", "label")
        return dataset

    return load_dataset(
        _resolve_dataset_path(task_cfg),
        task_cfg.get("dataset_config"),
        split=split_name,
        cache_dir=cache_dir,
    )


def build_task_configs(model_type: str | None = None) -> dict[str, dict]:
    backbone = get_clip_backbone_config(model_type)
    org = clip_hf_namespace()
    tasks = deepcopy(TASK_SPECS)
    for task_name, task_cfg in tasks.items():
        task_cfg["finetuned_model"] = (
            f"{org}/{backbone['model_prefix']}_{task_cfg['model_suffix']}"
        )
        task_cfg["clip_backbone"] = normalize_clip_backbone(model_type)
    return tasks


TA8_EVAL_TASK_ORDER = get_task_names("TA8")
