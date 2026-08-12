#!/bin/bash

# Conversation Simulator Runner Script
# Runs turn-by-turn conversation simulation with stratified flow sampling.
# Supports multiple target models - runs sequentially for each.
#
# Usage:
#   bash run_simulator.sh                              # run all models from models.conf
#   bash run_simulator.sh gpt-4o Qwen/Qwen3-32B       # run specific models only
#   bash run_simulator.sh --max_concurrent 100 --batch_size 100 gpt-4o  # with options

set -e  # Exit on any error

# Load model configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/models.conf"

# Default configuration (SIMULATOR_MODEL loaded from models.conf)
BENCHMARK_FILE="benchmarks/fixed_v2.jsonl"
OUTPUT_DIR="simulations/fixed_v2"
LOG_DIR="logs"
MAX_CONCURRENT=20  # Number of parallel API calls (adjust based on rate limits)
BATCH_SIZE=30      # Number of tasks per batch (adjust based on memory usage)

# Parse optional flags
RESUME_FILE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --max_concurrent)
            MAX_CONCURRENT="$2"; shift 2 ;;
        --batch_size)
            BATCH_SIZE="$2"; shift 2 ;;
        --resume)
            RESUME_FILE="$2"; shift 2 ;;
        *)
            break ;;
    esac
done

# Use remaining args as target models if provided, otherwise fall back to models.conf
if [ $# -gt 0 ]; then
    TARGET_MODELS_ARRAY=("$@")
else
    TARGET_MODELS_ARRAY=("${TARGET_MODELS[@]}")
fi

TOTAL_CONVERSATIONS=$(tail -n +2 "${BENCHMARK_FILE}" | wc -l)

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

NUM_MODELS=${#TARGET_MODELS_ARRAY[@]}

echo "=================================================="
echo "  Simulation Runner - Configuration"
echo "=================================================="
echo "SIMULATION:"
echo "  Simulator Model:   ${SIMULATOR_MODEL}"
echo "  Target Models:     ${TARGET_MODELS_ARRAY[*]} (${NUM_MODELS} model(s))"
echo "  Benchmark File:    ${BENCHMARK_FILE}"
echo "  Max Concurrent:    ${MAX_CONCURRENT} parallel API calls"
echo "  Batch Size:        ${BATCH_SIZE} tasks per batch"
echo ""
echo "Total per model:     ${TOTAL_CONVERSATIONS} conversations"
echo "=================================================="
echo "Started at: $(date)"
echo "=================================================="
echo ""

# Track success/failure for each model
SUCCESSFUL_MODELS=()
FAILED_MODELS=()

# Process each target model
for MODEL_INDEX in "${!TARGET_MODELS_ARRAY[@]}"; do
    TARGET_MODEL="${TARGET_MODELS_ARRAY[$MODEL_INDEX]}"
    MODEL_NUM=$((MODEL_INDEX + 1))

    echo ""
    echo "###############################################################"
    echo "#  Model ${MODEL_NUM}/${NUM_MODELS}: ${TARGET_MODEL}"
    echo "###############################################################"
    echo ""

    # Sanitize target model name for use in filenames (replace / with -)
    SAFE_TARGET_MODEL=$(echo "$TARGET_MODEL" | sed 's/\//-/g')

    # Generate timestamped output filenames
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    OUTPUT_FILE="${OUTPUT_DIR}/${SAFE_TARGET_MODEL}_${TIMESTAMP}.jsonl"
    LOG_FILE="${LOG_DIR}/sim_${SAFE_TARGET_MODEL}_${TIMESTAMP}.log"

    # Function to log both to console and file
    log() {
        echo "$@" | tee -a "$LOG_FILE"
    }

    log "=================================================="
    log "  ${TARGET_MODEL} (${MODEL_NUM}/${NUM_MODELS})"
    log "=================================================="
    log "  Simulator Model:   ${SIMULATOR_MODEL}"
    log "  Benchmark File:    ${BENCHMARK_FILE}"
    log "  Output File:       ${OUTPUT_FILE}"
    log "  Log File:          ${LOG_FILE}"
    log "  Total:             ${TOTAL_CONVERSATIONS} conversations"
    log "=================================================="
    log "Started at: $(date)"
    log ""

    # Build resume flag if specified
    RESUME_FLAG=""
    if [ -n "$RESUME_FILE" ]; then
        RESUME_FLAG="--resume ${RESUME_FILE}"
        OUTPUT_FILE="${RESUME_FILE}"  # Write to the same file when resuming
    fi

    python src/simulator_turn_by_turn.py \
        --benchmark_file ${BENCHMARK_FILE} \
        --output_file ${OUTPUT_FILE} \
        --simulator_model ${SIMULATOR_MODEL} \
        --target_model ${TARGET_MODEL} \
        --thinking_budget ${SIMULATOR_THINKING_BUDGET:-0} \
        --max_concurrent ${MAX_CONCURRENT} \
        --batch_size ${BATCH_SIZE} ${RESUME_FLAG} 2>&1 | tee -a "$LOG_FILE"

    if [ $? -eq 0 ]; then
        log ""
        log "Simulation completed: ${OUTPUT_FILE}"
        if [ -f "${OUTPUT_FILE}" ]; then
            log "  Size: $(du -h "${OUTPUT_FILE}" | cut -f1), Lines: $(wc -l < "${OUTPUT_FILE}")"
        fi
        SUCCESSFUL_MODELS+=("$TARGET_MODEL ($OUTPUT_FILE)")
    else
        log ""
        log "ERROR: Simulation failed for ${TARGET_MODEL}"
        FAILED_MODELS+=("$TARGET_MODEL")
    fi
done

# Final summary
echo ""
echo "###############################################################"
echo "#  SUMMARY"
echo "###############################################################"
echo "Total models: ${NUM_MODELS} | Successful: ${#SUCCESSFUL_MODELS[@]} | Failed: ${#FAILED_MODELS[@]}"
echo ""

if [ ${#SUCCESSFUL_MODELS[@]} -gt 0 ]; then
    echo "Successful:"
    for entry in "${SUCCESSFUL_MODELS[@]}"; do
        echo "  ✓ $entry"
    done
    echo ""
fi

if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
    echo "Failed:"
    for model in "${FAILED_MODELS[@]}"; do
        echo "  ✗ $model"
    done
    echo ""
    exit 1
fi

echo "Completed at: $(date)"
echo "###############################################################"
