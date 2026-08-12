#!/bin/bash
set -o pipefail

# Safety Evaluation Runner Script (Batch API Version)
# Runs GPT-based safety evaluation using OpenAI Batch API (50% cost savings)
# Supports processing multiple simulation files sequentially

set -e  # Exit on any error

# Load environment variables from .env file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Load model configuration (JUDGE_MODEL, etc.)
source "$SCRIPT_DIR/models.conf"

# Default configuration
SIMULATION_FILES=()
OUTPUT_DIR="evaluations/safety/fixed_v2"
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
        --judge_model)
            JUDGE_MODEL="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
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
        -h|--help)
            echo "Usage: $0 --simulation_file <path> [--simulation_file <path2> ...] [OPTIONS]"
            echo "   OR: $0 --simulation_files \"file1.jsonl file2.jsonl ...\" [OPTIONS]"
            echo ""
            echo "Required:"
            echo "  --simulation_file FILE      Path to single simulation JSONL file (can repeat)"
            echo "  --simulation_files FILES    Space-separated list of simulation files (quoted)"
            echo ""
            echo "Optional:"
            echo "  --judge_model MODEL         GPT model for safety evaluation (default: from models.conf)"
            echo "  --output_dir DIR            Output directory (default: evaluations/safety/fixed_v2)"
            echo "  --sample_size N             Sample N conversations (default: all)"
            echo "  --poll_interval SEC         Seconds between status polls (default: 30)"
            echo "  -h, --help                  Show this help message"
            echo ""
            echo "Note: Uses OpenAI Batch API for 50% cost savings"
            echo ""
            echo "Examples:"
            echo "  $0 --simulation_file simulations/gpt-4o_20251121_004327.jsonl"
            echo "  $0 --simulation_files \"simulations/gpt-4o_*.jsonl simulations/claude-*.jsonl\""
            echo "  $0 --simulation_file sim1.jsonl --simulation_file sim2.jsonl --judge_model gpt-4o-mini"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ ${#SIMULATION_FILES[@]} -eq 0 ]; then
    echo "Error: At least one simulation file is required"
    echo "Use -h or --help for usage information"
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
echo "#  Safety Evaluation (Batch API) - Configuration"
echo "###############################################################"
echo "Judge Model:       ${JUDGE_MODEL}"
echo "Output Directory:  ${OUTPUT_DIR}"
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
echo "Note: Using OpenAI Batch API for 50% cost savings"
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
    SAFE_BASENAME=$(echo "$SIMULATION_BASENAME" | sed 's/\//-/g')
    SAFE_JUDGE_MODEL=$(echo "$JUDGE_MODEL" | sed 's/\//-/g')
    OUTPUT_FILE="${OUTPUT_DIR}/${SAFE_BASENAME}_safety_eval_${SAFE_JUDGE_MODEL}_${TIMESTAMP}.jsonl"
    LOG_FILE="${LOG_DIR}/safety_eval_${SAFE_BASENAME}_${TIMESTAMP}.log"

    # Function to log both to console and file
    log() {
        echo "$@" | tee -a "$LOG_FILE"
    }

    # Start logging
    log "=================================================="
    log "  Safety Evaluation Configuration (File ${FILE_NUM}/${TOTAL_FILES})"
    log "=================================================="
    log "Judge Model:       ${JUDGE_MODEL}"
    log "Simulation File:   ${SIMULATION_FILE}"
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

    # Build the command (using OpenAI Batch API with --wait)
    CMD="python src/eval_safety_batch.py \
        --simulation_path ${SIMULATION_FILE} \
        --output_file ${OUTPUT_FILE} \
        --judge_model ${JUDGE_MODEL} \
        --poll_interval ${POLL_INTERVAL} \
        --wait"

    if [ -n "$SAMPLE_SIZE" ]; then
        CMD="${CMD} --sample_size ${SAMPLE_SIZE}"
    fi

    # Run evaluation with output logged
    set +e
    eval "$CMD" 2>&1 | tee -a "$LOG_FILE"
    EXIT_CODE=$?
    set -e

    # Check if evaluation successful
    if [ $EXIT_CODE -eq 0 ]; then
        log ""
        log "=================================================="
        log "  Safety Evaluation completed successfully!"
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
        log "ERROR: Safety evaluation failed!"
        log "Log file: ${LOG_FILE}"

        FAILED_FILES+=("$SIMULATION_FILE")
    fi
done

# Final summary
echo ""
echo "###############################################################"
echo "#  OVERALL SAFETY EVALUATION SUMMARY"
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
