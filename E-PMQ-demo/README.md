# E-PMQ (CLIP demo package)

This package contains the **E-PMQ CLIP pipeline** (`alpha_calib_eval.py` + `epmq_solver.py`).

## Minimal demo (CPU, PyTorch only)

Install:

```bash
pip install -r requirements-demo.txt
```

Run an example:

```bash
python demo/toy_epmq_linear.py
```

## Full E-PMQ CLIP run

### Hugging Face namespace (double-blind / supplementary)

Fine-tuned CLIP vision encoders and several image-classification mirrors are loaded from the Hub as:

`{CLIP_HF_NAMESPACE}/<repo>` (for example `{CLIP_HF_NAMESPACE}/sun397`).

Set this **once per machine** before running the CLIP pipeline (not needed for the CPU demo):

```bash
export CLIP_HF_NAMESPACE="<hf_user_or_org>"
# legacy alias, same effect if CLIP_HF_NAMESPACE is unset:
# export CLIP_FINETUNED_ORG="<hf_user_or_org>"
```

Optional local mirrors: if `CLIP_DATASETS_ROOT` points at a directory tree of the form
`$CLIP_DATASETS_ROOT/$CLIP_HF_NAMESPACE/<dataset_repo>`, those paths are preferred when they exist.

Requires PyTorch + Hugging Face `transformers` + `datasets`, merged CLIP checkpoints, and network access to download Hub models unless fully cached/offline mirrored.

Evaluate the configured merged-model matrix via:

```bash
bash scripts/run_alpha_eval.sh --list-models
bash scripts/run_alpha_eval.sh
```

Merged checkpoint roots live in `scripts/experiment_registry_eval.sh` (`REGISTRY_*` environment overrides).

## Files

- `alpha_calib_eval.py`: E-PMQ calibration, quantization, and evaluation entry point.
- `epmq_solver.py`: E-PMQ solver implementation.
- `src/`: CLIP utilities, GPTQ internals used inside E-PMQ, and packed Linear layers.
