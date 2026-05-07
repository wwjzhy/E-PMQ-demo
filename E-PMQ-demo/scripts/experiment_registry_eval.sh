#!/bin/bash

REGISTRY_PRIMARY_ROOT="${REGISTRY_PRIMARY_ROOT:-CHANGE_ME_PRIMARY_MERGED_MODEL_ROOT}"
REGISTRY_SECONDARY_ROOT="${REGISTRY_SECONDARY_ROOT:-CHANGE_ME_SECONDARY_MERGED_MODEL_ROOT}"

TASK_SETS=(TA8 TALL14 TALL20)
BACKBONE_FAMILIES=(b32)
# BACKBONE_FAMILIES=(l14)
MERGE_METHODS=(ta ties)

declare -A TASK_SET_COUNTS=(
    [TA8]=8
    [TALL14]=14
    [TALL20]=20
)

declare -A TASK_SET_LABELS=(
    [TA8]="TA8"
    [TALL14]="TALL14"
    [TALL20]="TALL20"
)

declare -A BACKBONE_CLI=(
    [b32]="clip-vit-b-32"
    [l14]="clip-vit-l-14"
)

declare -A BACKBONE_LABELS=(
    [b32]="CLIP B/32"
    [l14]="CLIP L/14"
)

declare -A MERGE_METHOD_LABELS=(
    [avg]="Simple Merge"
    [ta]="Task Arithmetic"
    [ties]="TIES"
    [wudi]="WUDI"
)

declare -A MERGED_MODEL_CANDIDATES

MERGED_MODEL_CANDIDATES["avg|b32|TA8"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-B32-8;${REGISTRY_PRIMARY_ROOT}/avg-B32-8"
MERGED_MODEL_CANDIDATES["avg|b32|TALL14"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-B32-14;${REGISTRY_PRIMARY_ROOT}/avg-B32"
MERGED_MODEL_CANDIDATES["avg|b32|TALL20"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-B32-20;${REGISTRY_PRIMARY_ROOT}/avg-B32-20"
MERGED_MODEL_CANDIDATES["avg|l14|TA8"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-L14-8;${REGISTRY_PRIMARY_ROOT}/avg-L14-8"
MERGED_MODEL_CANDIDATES["avg|l14|TALL14"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-L14-14;${REGISTRY_PRIMARY_ROOT}/avg-L14-14"
MERGED_MODEL_CANDIDATES["avg|l14|TALL20"]="${REGISTRY_SECONDARY_ROOT}/avg/avg-L14-20;${REGISTRY_PRIMARY_ROOT}/avg-L14-20"

MERGED_MODEL_CANDIDATES["ta|b32|TA8"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-B32-8;${REGISTRY_PRIMARY_ROOT}/ta-B32-8"
MERGED_MODEL_CANDIDATES["ta|b32|TALL14"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-B32-14;${REGISTRY_PRIMARY_ROOT}/ta-B32"
MERGED_MODEL_CANDIDATES["ta|b32|TALL20"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-B32-20;${REGISTRY_PRIMARY_ROOT}/ta-B32-20"
MERGED_MODEL_CANDIDATES["ta|l14|TA8"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-L14-8;${REGISTRY_PRIMARY_ROOT}/ta-L14-8"
MERGED_MODEL_CANDIDATES["ta|l14|TALL14"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-L14-14;${REGISTRY_PRIMARY_ROOT}/ta-L14-14"
MERGED_MODEL_CANDIDATES["ta|l14|TALL20"]="${REGISTRY_SECONDARY_ROOT}/ta/ta-L14-20;${REGISTRY_PRIMARY_ROOT}/ta-L14-20"

MERGED_MODEL_CANDIDATES["ta_surgery|b32|TA8"]="${REGISTRY_PRIMARY_ROOT}/ta-surgeryv1-B32-8"

MERGED_MODEL_CANDIDATES["ties|b32|TA8"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-B32-8;${REGISTRY_PRIMARY_ROOT}/ties-0.3-B32-8;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-B32-8"
MERGED_MODEL_CANDIDATES["ties|b32|TALL14"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-B32-14;${REGISTRY_PRIMARY_ROOT}/ties-0.3-B32;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-B32-14"
MERGED_MODEL_CANDIDATES["ties|b32|TALL20"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-B32-20;${REGISTRY_PRIMARY_ROOT}/ties-0.3-B32-20;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-B32-20"
MERGED_MODEL_CANDIDATES["ties|l14|TA8"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-L14-8;${REGISTRY_PRIMARY_ROOT}/ties-0.3-L14-8;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-L14-8"
MERGED_MODEL_CANDIDATES["ties|l14|TALL14"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-L14-14;${REGISTRY_PRIMARY_ROOT}/ties-0.3-L14;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-L14-14"
MERGED_MODEL_CANDIDATES["ties|l14|TALL20"]="${REGISTRY_SECONDARY_ROOT}/ties/ties-L14-20;${REGISTRY_PRIMARY_ROOT}/ties-0.3-L14-20;${REGISTRY_SECONDARY_ROOT}/ties/ties-0.3-L14-20"

MERGED_MODEL_CANDIDATES["wudi|b32|TA8"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-B32-8"
MERGED_MODEL_CANDIDATES["wudi|b32|TALL14"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-B32-14"
MERGED_MODEL_CANDIDATES["wudi|b32|TALL20"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-B32-20"
MERGED_MODEL_CANDIDATES["wudi|l14|TA8"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-L14-8"
MERGED_MODEL_CANDIDATES["wudi|l14|TALL14"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-L14-14"
MERGED_MODEL_CANDIDATES["wudi|l14|TALL20"]="${REGISTRY_SECONDARY_ROOT}/wudi/wudi-L14-20"

normalize_task_set() {
    local raw="${1:-TA8}"
    local key
    key=$(echo "$raw" | tr '[:lower:]' '[:upper:]' | tr -d '_-')
    case "$key" in
        8|TA8|TALL8) echo "TA8" ;;
        14|TALL14) echo "TALL14" ;;
        20|TALL20) echo "TALL20" ;;
        *) return 1 ;;
    esac
}

normalize_backbone_family() {
    local raw="${1:-b32}"
    local key
    key=$(echo "$raw" | tr '[:upper:]' '[:lower:]' | tr '_' '-')
    case "$key" in
        b32|clip-vit-b-32|clip-vit-base-patch32|clip-b32) echo "b32" ;;
        l14|clip-vit-l-14|clip-vit-large-patch14|clip-l14) echo "l14" ;;
        *) return 1 ;;
    esac
}

normalize_merge_method() {
    local raw="$1"
    local key
    key=$(echo "$raw" | tr '[:upper:]' '[:lower:]' | tr '_' '-')
    case "$key" in
        avg|average|simple|simple-merge|simple-averaging) echo "avg" ;;
        ta-surgery|ta-surg|surgery) echo "ta_surgery" ;;
        ta|task-arithmetic|taskarithmetic) echo "ta" ;;
        ties) echo "ties" ;;
        wudi) echo "wudi" ;;
        *) return 1 ;;
    esac
}

task_count_for_set() {
    echo "${TASK_SET_COUNTS[$1]}"
}

backbone_cli_for_family() {
    echo "${BACKBONE_CLI[$1]}"
}

model_key_for_spec() {
    local method="$1"
    local backbone="$2"
    local task_set="$3"
    local count
    count=$(task_count_for_set "$task_set")
    echo "${method}_${backbone}_${count}"
}

model_label_for_spec() {
    local method="$1"
    local backbone="$2"
    local task_set="$3"
    local count
    count=$(task_count_for_set "$task_set")
    echo "${MERGE_METHOD_LABELS[$method]} ${BACKBONE_LABELS[$backbone]} ${count}-task"
}

resolve_merged_model_path() {
    local method="$1"
    local backbone="$2"
    local task_set="$3"
    local key="${method}|${backbone}|${task_set}"
    local candidates="${MERGED_MODEL_CANDIDATES[$key]}"
    local path

    IFS=';' read -r -a path_list <<< "$candidates"
    for path in "${path_list[@]}"; do
        if [[ -n "$path" && -d "$path" ]]; then
            echo "$path"
            return 0
        fi
    done
    return 1
}

print_registry_table() {
    local method backbone task_set model_key model_path
    printf "%-14s %-8s %-8s %s\n" "model_key" "method" "backbone" "path"
    printf "%-14s %-8s %-8s %s\n" "---------" "------" "--------" "----"
    for method in "${MERGE_METHODS[@]}"; do
        for backbone in "${BACKBONE_FAMILIES[@]}"; do
            for task_set in "${TASK_SETS[@]}"; do
                model_key=$(model_key_for_spec "$method" "$backbone" "$task_set")
                if model_path=$(resolve_merged_model_path "$method" "$backbone" "$task_set"); then
                    printf "%-14s %-8s %-8s %s\n" "$model_key" "$method" "$backbone" "$model_path"
                else
                    printf "%-14s %-8s %-8s %s\n" "$model_key" "$method" "$backbone" "[missing]"
                fi
            done
        done
    done
}
