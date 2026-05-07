#!/bin/bash
# ============================================================
# Batch-run E-PMQ over an experiment grid:
# task set × merge strategy × backbone.
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESULTS_ROOT="${PROJECT_DIR}/results"
mkdir -p "$RESULTS_ROOT"

source "${SCRIPT_DIR}/experiment_registry_eval.sh"

N_CALIBRATIONS=(256)
ALPHAS=(0.01)
BETAS=(1.0)

BATCH_SIZE=128
CALIB_BATCH_SIZE=32
GROUP_SIZE=128
QUANT_BITS=4
DEVICE="cuda"
CACHE_DIR="${CACHE_DIR:-${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}}"

DRY_RUN=false
SKIP_EVAL=false
STRICT_MODELS=false
LIST_MODELS=false
FILTER_MODEL=""
FILTER_ALPHA=""
FILTER_NCAL=""
FILTER_BETA=""
FILTER_TASK_SET=""
FILTER_BACKBONE=""
FILTER_MERGE_METHOD=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --skip-eval) SKIP_EVAL=true; shift ;;
        --strict-models) STRICT_MODELS=true; shift ;;
        --list-models) LIST_MODELS=true; shift ;;
        --model) FILTER_MODEL="$2"; shift 2 ;;
        --alpha|--lambda|--lambda_reg) FILTER_ALPHA="$2"; shift 2 ;;
        --n-calibration|--n_calibration) FILTER_NCAL="$2"; shift 2 ;;
        --beta|--target-interp|--target_interp) FILTER_BETA="$2"; shift 2 ;;
        --merge-method|--merge_method)
            FILTER_MERGE_METHOD=$(normalize_merge_method "$2") || {
                echo "Unsupported merge method: $2" >&2
                exit 1
            }
            shift 2
            ;;
        --task-set|--task_set)
            FILTER_TASK_SET=$(normalize_task_set "$2") || {
                echo "Unsupported task set: $2" >&2
                exit 1
            }
            shift 2
            ;;
        --backbone)
            FILTER_BACKBONE=$(normalize_backbone_family "$2") || {
                echo "Unsupported backbone: $2" >&2
                exit 1
            }
            shift 2
            ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --calib-batch-size) CALIB_BATCH_SIZE="$2"; shift 2 ;;
        --group-size) GROUP_SIZE="$2"; shift 2 ;;
        --bits) QUANT_BITS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if $LIST_MODELS; then
    print_registry_table
    exit 0
fi

if [[ "$QUANT_BITS" != "3" && "$QUANT_BITS" != "4" && "$QUANT_BITS" != "6" && "$QUANT_BITS" != "8" ]]; then
    echo "error: --bits must be one of 3, 4, 6, or 8, got: $QUANT_BITS" >&2
    exit 1
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${RESULTS_ROOT}/exp_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

SUMMARY_CSV="${OUTPUT_DIR}/summary.csv"
SUMMARY_HEADER="model,label,merge_method,task_set,task_count,backbone,solver,n_calibration,quant_method,aggregation,calibration_schedule,alpha,beta,bits,task,accuracy"
echo "$SUMMARY_HEADER" > "$SUMMARY_CSV"

fmt_duration() {
    local sec=$1
    if (( sec >= 3600 )); then
        printf '%dh %dm %ds' $((sec / 3600)) $(((sec % 3600) / 60)) $((sec % 60))
    elif (( sec >= 60 )); then
        printf '%dm %ds' $((sec / 60)) $((sec % 60))
    else
        printf '%ds' "$sec"
    fi
}

TIMING_CSV="${OUTPUT_DIR}/timing.csv"
echo "idx,tag,seconds" > "$TIMING_CSV"

RUN_SPECS=()
MISSING_MODELS=()

for merge_method in "${MERGE_METHODS[@]}"; do
    [[ -n "$FILTER_MERGE_METHOD" && "$merge_method" != "$FILTER_MERGE_METHOD" ]] && continue
    for backbone_family in "${BACKBONE_FAMILIES[@]}"; do
        [[ -n "$FILTER_BACKBONE" && "$backbone_family" != "$FILTER_BACKBONE" ]] && continue
        for task_set in "${TASK_SETS[@]}"; do
            [[ -n "$FILTER_TASK_SET" && "$task_set" != "$FILTER_TASK_SET" ]] && continue
            model_key=$(model_key_for_spec "$merge_method" "$backbone_family" "$task_set")
            [[ -n "$FILTER_MODEL" && "$model_key" != "$FILTER_MODEL" ]] && continue

            if ! model_path=$(resolve_merged_model_path "$merge_method" "$backbone_family" "$task_set"); then
                MISSING_MODELS+=("${model_key}")
                if $STRICT_MODELS; then
                    echo "Missing merged model for ${model_key}" >&2
                    exit 1
                fi
                continue
            fi

            for ncal in "${N_CALIBRATIONS[@]}"; do
                [[ -n "$FILTER_NCAL" && "$ncal" != "$FILTER_NCAL" ]] && continue
                for alpha in "${ALPHAS[@]}"; do
                    [[ -n "$FILTER_ALPHA" && "$alpha" != "$FILTER_ALPHA" ]] && continue
                    for beta in "${BETAS[@]}"; do
                        [[ -n "$FILTER_BETA" && "$beta" != "$FILTER_BETA" ]] && continue
                        RUN_SPECS+=("${model_key}|${merge_method}|${backbone_family}|${task_set}|${model_path}|${ncal}|${alpha}|${beta}")
                    done
                done
            done
        done
    done
done

TOTAL=${#RUN_SPECS[@]}
DONE=0

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║      E-PMQ — GPTQ + feature target (merged capture)          ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  task_sets:    ${FILTER_TASK_SET:-${TASK_SETS[*]}}"
echo "║  merge:        ${FILTER_MERGE_METHOD:-${MERGE_METHODS[*]}}"
echo "║  backbones:    ${FILTER_BACKBONE:-${BACKBONE_FAMILIES[*]}}"
echo "║  n_cal:        ${N_CALIBRATIONS[*]}"
echo "║  alpha:        ${ALPHAS[*]}"
echo "║  beta:         ${BETAS[*]}"
echo "║  bits:         ${QUANT_BITS}  (4=INT4, 8=INT8)"
echo "║  group_size:   ${GROUP_SIZE}"
echo "║  Total runs:   ${TOTAL}"
echo "║  skip_eval:    ${SKIP_EVAL}"
echo "║  Output:       ${OUTPUT_DIR}"
echo "╚══════════════════════════════════════════════════════════════╝"
if (( ${#MISSING_MODELS[@]} > 0 )); then
    echo "Skipping missing merged models: ${MISSING_MODELS[*]}"
fi
echo ""

if (( TOTAL == 0 )); then
    echo "No runs matched the current filters."
    exit 0
fi

BATCH_START_TS=$(date +%s)

run_one() {
    local model_key="$1"
    local merge_method="$2"
    local backbone_family="$3"
    local task_set="$4"
    local model_path="$5"
    local ncal="$6"
    local alpha="$7"
    local beta="$8"

    local model_label
    local resolved_backbone
    local task_count

    model_label=$(model_label_for_spec "$merge_method" "$backbone_family" "$task_set")
    resolved_backbone=$(backbone_cli_for_family "$backbone_family")
    task_count=$(task_count_for_set "$task_set")

    DONE=$((DONE + 1))
    local ALPHA_TAG="${alpha//./p}"
    local BETA_TAG="${beta//./p}"
    local TAG="${model_key}_alpha_cal${ncal}_q${QUANT_BITS}_a${ALPHA_TAG}_b${BETA_TAG}"
    local OUT_JSON="${OUTPUT_DIR}/${TAG}.json"

    echo "════════════════════════════════════════════════════════════"
    echo "[${DONE}/${TOTAL}] ${TAG}"
    echo "  label:        ${model_label}"
    echo "  merged_model: ${model_path}"
    echo "  merge_method: ${merge_method}"
    echo "  task_set:     ${task_set} (${task_count} tasks)"
    echo "  backbone:     ${resolved_backbone}"
    echo "  alpha:        ${alpha}  beta: ${beta}  bits: ${QUANT_BITS}"
    echo "════════════════════════════════════════════════════════════"

    CMD=(
        python "${PROJECT_DIR}/alpha_calib_eval.py"
        --merged_model "$model_path"
        --task-set "$task_set"
        --alpha "$alpha"
        --n_calibration "$ncal"
        --beta "$beta"
        --calib_batch_size "$CALIB_BATCH_SIZE"
        --batch_size "$BATCH_SIZE"
        --group_size "$GROUP_SIZE"
        --bits "$QUANT_BITS"
        --backbone "$resolved_backbone"
        --device "$DEVICE"
        --cache_dir "$CACHE_DIR"
        --output "$OUT_JSON"
    )
    if $SKIP_EVAL; then
        CMD+=(--skip-eval)
    fi

    if $DRY_RUN; then
        echo "  [DRY] ${CMD[*]}"
        echo ""
        return
    fi

    local _t0 _t1 _elapsed
    _t0=$(date +%s)
    "${CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/${TAG}.log"
    _t1=$(date +%s)
    _elapsed=$((_t1 - _t0))
    echo "  Wall time: ${_elapsed}s ($(fmt_duration "${_elapsed}"))"
    echo "${DONE},${TAG},${_elapsed}" >> "$TIMING_CSV"

    if [[ -f "$OUT_JSON" ]]; then
        python3 -c "
import json
with open('${OUT_JSON}', encoding='utf-8') as f:
    payload = json.load(f)
res = payload.get('results', payload)
bits = int(payload.get('bits', ${QUANT_BITS}) or ${QUANT_BITS})
for task, acc in res.items():
    if task == 'average':
        continue
    print(
        f'${model_key},${model_label},${merge_method},${task_set},${task_count},${resolved_backbone},epmq,${ncal},,,,'
        f'${alpha},${beta},{bits},{task},{acc}'
    )
avg = res.get('average', '')
print(
    f'${model_key},${model_label},${merge_method},${task_set},${task_count},${resolved_backbone},epmq,${ncal},,,,'
    f'${alpha},${beta},{bits},average,{avg}'
)
" >> "$SUMMARY_CSV"
    fi

    echo ""
}

for spec in "${RUN_SPECS[@]}"; do
    IFS='|' read -r model_key merge_method backbone_family task_set model_path ncal alpha beta <<< "$spec"
    run_one "$model_key" "$merge_method" "$backbone_family" "$task_set" "$model_path" "$ncal" "$alpha" "$beta"
done

BATCH_END_TS=$(date +%s)
BATCH_ELAPSED=$((BATCH_END_TS - BATCH_START_TS))

echo ""
echo "── Timing ──"
echo "  Batch wall time: ${BATCH_ELAPSED}s ($(fmt_duration "${BATCH_ELAPSED}"))"
echo "total,ALL,${BATCH_ELAPSED}" >> "$TIMING_CSV"
echo ""

if $DRY_RUN; then
    echo "(dry run — no results)"
    exit 0
fi

python3 - "$SUMMARY_CSV" << 'PYEOF'
import csv
import sys
from collections import defaultdict

summary_path = sys.argv[1]
groups = defaultdict(dict)

with open(summary_path, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get("solver") != "epmq":
            continue
        key = (
            row["model"],
            row["merge_method"],
            row["task_set"],
            row["backbone"],
            row["n_calibration"],
            row["alpha"],
            row["beta"],
            row.get("bits") or "",
        )
        try:
            groups[key][row["task"]] = float(row["accuracy"])
        except (ValueError, KeyError):
            pass

if not groups:
    print("No results to summarise.")
    sys.exit(0)

header = (
    f"{'Model':<14} {'Merge':<8} {'Tasks':<8} {'Backbone':<14} "
    f"{'n_cal':>5} {'bits':>4} {'alpha':>8} {'beta':>7} {'Avg':>7}"
)
print(header)
print("-" * len(header))

def sort_key(item):
    model, merge_method, task_set, backbone, ncal, alpha, beta, bits = item[0]
    b = int(bits) if str(bits).isdigit() else 0
    return (model, merge_method, task_set, backbone, int(ncal), b, float(alpha), float(beta))

for (model, merge_method, task_set, backbone, ncal, alpha, beta, bits), tasks in sorted(groups.items(), key=sort_key):
    avg = tasks.get("average", 0)
    print(
        f"{model:<14} {merge_method:<8} {task_set:<8} {backbone:<14} "
        f"{ncal:>5} {str(bits):>4} {alpha:>8} {beta:>7} {avg:>6.2f}%"
    )

print()
print(f"Summary CSV: {summary_path}")
PYEOF

echo ""
echo "Output directory: ${OUTPUT_DIR}"
echo "Timing CSV:       ${TIMING_CSV}"
echo "Done."
