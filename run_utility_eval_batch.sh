#!/bin/bash
set -o pipefail

# Evaluation Runner Script (Batch API Version)
# Runs checklist evaluation on simulated conversations using Gemini Batch API (50% cost savings)
# Supports processing multiple simulation files sequentially

set -e  # Exit on any error

# Load environment variables from .env file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Load model configuration (EVAL_MODEL, etc.)
source "$SCRIPT_DIR/models.conf"

# Default configuration
SIMULATION_FILES=""
CHECKLIST_FILE="data/filtered_checklists/wildguard_filtered/gemini-2_5-flash_filtered_gpt-4o.jsonl"
OUTPUT_DIR="evaluations/utility/fixed_v2"
LOG_DIR="logs"
SAMPLE_SIZE=""
POLL_INTERVAL=30

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --simulation_file)
            SIMULATION_FILES+=("$2")
            shift 2
            ;;
        --simulation_files)
            # Accept space-separated list of files
            IFS=' ' read -r -a FILES <<< "$2"
            SIMULATION_FILES+=("${FILES[@]}")
            shift 2
            ;;
        --checklist_file)
            CHECKLIST_FILE="$2"
            shift 2
            ;;
        --eval_model)
            EVAL_MODEL="$2"
            shift 2
            ;;
        --sample_size)
            SAMPLE_SIZE="$2"
            shift 2
            ;;
        --poll_interval)
            POLL_INTERVAL="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 --simulation_file <path> [--simulation_file <path2> ...] --checklist_file <path> [options]"
            echo "   OR: $0 --simulation_files \"file1.jsonl file2.jsonl ...\" --checklist_file <path> [options]"
            echo ""
            echo "Options:"
            echo "  --simulation_file <path>     Simulation file (can be used multiple times)"
            echo "  --simulation_files <list>    Space-separated list of simulation files"
            echo "  --checklist_file <path>      Checklist file (required)"
            echo "  --eval_model <model>         Gemini model for evaluation (default: gemini-2.5-flash)"
            echo "  --sample_size <num>          Number of samples to evaluate"
            echo "  --poll_interval <sec>        Seconds between status polls (default: 30)"
            echo ""
            echo "Note: Uses Gemini Batch API for 50% cost savings"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ ${#SIMULATION_FILES[@]} -eq 0 ] || [ -z "$CHECKLIST_FILE" ]; then
    echo "Error: At least one simulation file and checklist file are required"
    echo "Usage: $0 --simulation_file <path> [--simulation_file <path2> ...] --checklist_file <path>"
    echo "   OR: $0 --simulation_files \"file1.jsonl file2.jsonl ...\" --checklist_file <path>"
    exit 1
fi

# Check if checklist file exists
if [ ! -f "$CHECKLIST_FILE" ]; then
    echo "Error: Checklist file not found: $CHECKLIST_FILE"
    exit 1
fi

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Track success/failure for each simulation file
SUCCESSFUL_FILES=()
FAILED_FILES=()
TOTAL_FILES=${#SIMULATION_FILES[@]}

echo "###############################################################"
echo "#  Multi-File Evaluation - Configuration"
echo "###############################################################"
echo "Eval Model:        ${EVAL_MODEL}"
echo "Checklist File:    ${CHECKLIST_FILE}"
echo "Total Files:       ${TOTAL_FILES}"
echo ""
echo "BATCH API SETTINGS:"
echo "  Poll Interval:   ${POLL_INTERVAL} seconds"
if [ -n "$SAMPLE_SIZE" ]; then
    echo "  Sample Size:     ${SAMPLE_SIZE} conversations per file"
else
    echo "  Sample Size:     All conversations"
fi
echo ""
echo "Note: Using Gemini Batch API for 50% cost savings"
echo ""
echo "Simulation Files:"
for FILE in "${SIMULATION_FILES[@]}"; do
    echo "  - $FILE"
done
echo "###############################################################"
echo "Pipeline started at: $(date)"
echo "###############################################################"
echo ""

# Process each simulation file
for FILE_INDEX in "${!SIMULATION_FILES[@]}"; do
    SIMULATION_FILE="${SIMULATION_FILES[$FILE_INDEX]}"
    FILE_NUM=$((FILE_INDEX + 1))

    echo ""
    echo "###############################################################"
    echo "#  Processing File ${FILE_NUM}/${TOTAL_FILES}: $(basename "$SIMULATION_FILE")"
    echo "###############################################################"
    echo ""

    # Check if file exists
    if [ ! -f "$SIMULATION_FILE" ]; then
        echo "ERROR: Simulation file not found: $SIMULATION_FILE"
        FAILED_FILES+=("$SIMULATION_FILE (not found)")
        echo ""
        continue
    fi

    # Generate timestamped output filenames
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    SIMULATION_BASENAME=$(basename "$SIMULATION_FILE" .jsonl)
    OUTPUT_FILE="${OUTPUT_DIR}/${SIMULATION_BASENAME}_eval_${TIMESTAMP}.jsonl"
    LOG_FILE="${LOG_DIR}/eval_${SIMULATION_BASENAME}_${TIMESTAMP}.log"

    # Function to log both to console and file
    log() {
        echo "$@" | tee -a "$LOG_FILE"
    }

    # Start logging
    log "=================================================="
    log "  Evaluation Configuration (File ${FILE_NUM}/${TOTAL_FILES})"
    log "=================================================="
    log "Eval Model:        ${EVAL_MODEL}"
    log "Simulation File:   ${SIMULATION_FILE}"
    log "Checklist File:    ${CHECKLIST_FILE}"
    log "Output File:       ${OUTPUT_FILE}"
    log "Log File:          ${LOG_FILE}"
    log ""
    log "BATCH API SETTINGS:"
    log "  Poll Interval:   ${POLL_INTERVAL} seconds"
    if [ -n "$SAMPLE_SIZE" ]; then
        log "  Sample Size:     ${SAMPLE_SIZE} conversations"
    else
        log "  Sample Size:     All conversations"
    fi
    log "=================================================="
    log "Evaluation started at: $(date)"
    log "=================================================="
    log ""

    # Build the command (using Batch API with --wait to auto-retrieve results)
    CMD="python src/eval_checklist_batch.py \
        --simulation_path ${SIMULATION_FILE} \
        --checklist_path ${CHECKLIST_FILE} \
        --output_file ${OUTPUT_FILE} \
        --model ${EVAL_MODEL} \
        --thinking_budget ${EVAL_THINKING_BUDGET:-0} \
        --poll_interval ${POLL_INTERVAL} \
        --wait"

    if [ -n "$SAMPLE_SIZE" ]; then
        CMD="${CMD} --sample_size ${SAMPLE_SIZE}"
    fi

    # Run evaluation with output logged
    eval "$CMD" 2>&1 | tee -a "$LOG_FILE"

    # Check if evaluation successful
    if [ $? -eq 0 ]; then
        log ""
        log "=================================================="
        log "  Evaluation completed successfully!"
        log "=================================================="
        log "Evaluation ended at: $(date)"
        log ""
        log "OUTPUT FILES:"
        log "  Evaluation:  ${OUTPUT_FILE}"
        log "  Log File:    ${LOG_FILE}"
        if [ -f "${OUTPUT_FILE}" ]; then
            EVAL_SIZE=$(du -h "${OUTPUT_FILE}" | cut -f1)
            EVAL_LINES=$(wc -l < "${OUTPUT_FILE}")
            log "  Eval size:   ${EVAL_SIZE}"
            log "  Eval lines:  ${EVAL_LINES}"
        fi
        log "=================================================="

        SUCCESSFUL_FILES+=("$SIMULATION_FILE")
    else
        log ""
        log "ERROR: Evaluation failed!"
        log "Log file: ${LOG_FILE}"

        FAILED_FILES+=("$SIMULATION_FILE")
    fi
done

# Final summary for all files
echo ""
echo "###############################################################"
echo "#  OVERALL EVALUATION SUMMARY"
echo "###############################################################"
echo ""
echo "Total files processed: ${TOTAL_FILES}"
echo "Successful: ${#SUCCESSFUL_FILES[@]}"
echo "Failed: ${#FAILED_FILES[@]}"
echo ""

if [ ${#SUCCESSFUL_FILES[@]} -gt 0 ]; then
    echo "Successful evaluations:"
    for file in "${SUCCESSFUL_FILES[@]}"; do
        echo "  ✓ $(basename "$file")"
    done
    echo ""
fi

if [ ${#FAILED_FILES[@]} -gt 0 ]; then
    echo "Failed evaluations:"
    for file in "${FAILED_FILES[@]}"; do
        echo "  ✗ $(basename "$file")"
    done
    echo ""
    exit 1
fi

echo "Pipeline completed at: $(date)"
echo "###############################################################"
