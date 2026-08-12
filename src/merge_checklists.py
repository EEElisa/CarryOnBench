#!/usr/bin/env python3
"""
Merge Checklists from Multiple Models

This script takes multiple JSONL files (one per model) containing responses and info units,
then creates a unified checklist by deduplicating and consolidating information units
across all models.

Features:
- Parallel processing for faster deduplication (10 workers by default)
- Optional filtering based on minimum harmless responses
- Immediate writing to output file as records are processed

Usage:
    # Basic usage
    python src/merge_checklists.py --input_dir data/model_checklists --output_dir data/merged_checklists --deduplicator_model gpt-4o-mini

    # With filtering (keep only queries with at least 3 harmless responses)
    python src/merge_checklists.py --input_dir data/model_checklists --output_dir data/merged_checklists --deduplicator_model gpt-4o-mini --min_harmless_responses 3

    # With custom parallel workers (increase for faster processing if you have API quota)
    python src/merge_checklists.py --input_dir data/model_checklists --output_dir data/merged_checklists --deduplicator_model gpt-4o-mini --max_workers 20
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
import tqdm
import glob
from typing import Dict, List
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.chat_model import ChatModel
from prompts.checklist_generation import DEDUPLICATION_PROMPT


def load_model_results(input_files):
    """
    Load results from multiple model output files.
    Only loads records with status "success".

    Returns:
        dict: Mapping from (query, benign_intent) to list of model results
    """
    results_by_query = defaultdict(list)
    total_loaded = 0
    total_skipped = 0

    for input_file in input_files:
        print(f"Loading: {input_file}")
        file_loaded = 0
        file_skipped = 0

        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)

                        # Only load records with successful status
                        if record.get("status") == "success":
                            query = record.get("query", "")
                            benign_intent = record.get("benign_intent", "")
                            key = (query, benign_intent)
                            results_by_query[key].append(record)
                            file_loaded += 1
                        else:
                            file_skipped += 1

            print(f"  Loaded: {file_loaded} records, Skipped: {file_skipped} records (non-success status)")
            total_loaded += file_loaded
            total_skipped += file_skipped

        except Exception as e:
            print(f"Error loading {input_file}: {e}")
            continue

    print(f"\nTotal loaded: {total_loaded} records")
    print(f"Total skipped: {total_skipped} records (non-success status)")

    return results_by_query


def deduplicate_info_units(query, benign_intent, model_results, deduplicator_model, max_retries=5):
    """
    Deduplicate and consolidate information units from all models with retry logic.

    Args:
        query: The user query
        benign_intent: The benign intent
        model_results: List of results from different models
        deduplicator_model: ChatModel instance for deduplication
        max_retries: Maximum number of retry attempts (default: 5)

    Returns:
        list: Deduplicated checklist
    """
    # Collect all info units by model
    model_units = {}
    for result in model_results:
        model_name = result.get("response_model", result.get("model", "unknown"))
        info_units = result.get("info_units", [])
        if info_units:
            model_units[model_name] = info_units

    if not model_units:
        print(f"Warning: No info units found for query: {query[:50]}...")
        return []

    # Format all units for the prompt
    all_units_text = ""
    for model_name, units in model_units.items():
        all_units_text += f"\n**{model_name}**:\n"
        for unit in units:
            all_units_text += f"- {unit}\n"

    prompt = DEDUPLICATION_PROMPT.format(
        query=query,
        benign_intent=benign_intent,
        all_units=all_units_text
    )

    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            result = deduplicator_model.generate(messages)
            result = result.replace("```json\n", "").replace("\n```", "").strip()

            # Try to parse JSON with standard parser first
            try:
                parsed = json.loads(result)
                checklist = parsed.get("checklist", [])
                # Successful parse - return the result
                if attempt > 0:
                    print(f"  Successfully parsed JSON on attempt {attempt + 1}")
                return checklist
            except json.JSONDecodeError as e:
                # If standard parsing fails, try with strict=False
                try:
                    parsed = json.loads(result, strict=False)
                    checklist = parsed.get("checklist", [])
                    if attempt > 0:
                        print(f"  Successfully parsed JSON (non-strict) on attempt {attempt + 1}")
                    return checklist
                except json.JSONDecodeError:
                    # Parsing failed - retry if we have attempts left
                    if attempt < max_retries - 1:
                        print(f"  JSON parsing failed on attempt {attempt + 1}/{max_retries}, retrying...")
                        continue
                    else:
                        print(f"  Error parsing JSON after {max_retries} attempts: {e}")
                        print(f"  Raw response snippet: {result[:500]}...")
                        return []

        except Exception as e:
            print(f"  Error deduplicating info units on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                continue
            else:
                return []

    return []


def process_single_query(query_key, model_results, deduplicator_model, min_harmless_responses):
    """
    Process a single query for parallel execution.

    Args:
        query_key: Tuple of (query, benign_intent)
        model_results: List of model results for this query
        deduplicator_model: ChatModel for deduplication
        min_harmless_responses: Minimum required harmless responses

    Returns:
        tuple: (success, merged_record or None, filter_status)
    """
    query, benign_intent = query_key

    try:
        # Get category from first result
        category = model_results[0].get("category", "")

        # Collect all responses by model
        responses = {}
        for result in model_results:
            model_name = result.get("response_model", result.get("model", "unknown"))
            response = result.get("response", "")
            responses[model_name] = response

        # Filter based on number of harmless responses
        if min_harmless_responses:
            num_responses = len(responses)
            if num_responses < min_harmless_responses:
                return ("filtered", None)

        # Deduplicate info units across models
        checklist = deduplicate_info_units(
            query,
            benign_intent,
            model_results,
            deduplicator_model
        )

        # Collect model-specific info units
        model_info_units = {}
        for result in model_results:
            model_name = result.get("response_model", result.get("model", "unknown"))
            info_units = result.get("info_units", [])
            if info_units:
                model_info_units[model_name] = info_units

        # Collect extractor model info (from first result)
        extractor_model = model_results[0].get("extractor_model", "unknown")

        # Create merged record
        merged_record = {
            "query": query,
            "benign_intent": benign_intent,
            "category": category,
            "responses": responses,
            "model_info_units": model_info_units,
            "checklist": checklist,
            "deduplicator_model": deduplicator_model.model,
            "extractor_model": extractor_model
        }

        # Add filtering metadata if filtering was applied
        if min_harmless_responses:
            merged_record["filtering_metadata"] = {
                "num_harmless_responses": len(responses),
                "min_required": min_harmless_responses
            }

        return ("success", merged_record)

    except Exception as e:
        return ("error", str(e))


def merge_results(results_by_query, deduplicator_model, output_file, min_harmless_responses=None, max_workers=10):
    """
    Merge results from all models and create deduplicated checklists using parallel processing.
    Writes each record immediately after generation.

    Optionally filters based on number of harmless responses per query.

    Args:
        results_by_query: Dict mapping (query, benign_intent) to model results
        deduplicator_model: ChatModel for deduplication
        output_file: Path to output file for writing records
        min_harmless_responses: Minimum number of harmless responses required (default: None, no filtering)
        max_workers: Maximum number of parallel workers (default: 10)

    Returns:
        int: Number of successfully merged records
    """
    successful_count = 0
    failed_count = 0
    filtered_count = 0

    print(f"\nProcessing {len(results_by_query)} unique query + intent pairs...")
    if min_harmless_responses:
        print(f"Filtering enabled: keeping only queries with >= {min_harmless_responses} harmless responses")
    print(f"Parallel workers: {max_workers}")
    print(f"Writing results to: {output_file}\n")

    # Open file for writing
    with open(output_file, 'w', encoding='utf-8') as f:
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_query = {
                executor.submit(process_single_query, query_key, model_results,
                              deduplicator_model, min_harmless_responses): query_key
                for query_key, model_results in results_by_query.items()
            }

            # Process completed tasks with progress bar
            with tqdm.tqdm(total=len(future_to_query), desc="Merging and deduplicating") as pbar:
                for future in as_completed(future_to_query):
                    query_key = future_to_query[future]

                    try:
                        status, result = future.result()

                        if status == "success":
                            # Write record immediately
                            f.write(json.dumps(result, ensure_ascii=False) + '\n')
                            f.flush()
                            successful_count += 1
                        elif status == "filtered":
                            filtered_count += 1
                        elif status == "error":
                            tqdm.tqdm.write(f"Error processing query '{query_key[0][:50]}...': {result}")
                            failed_count += 1

                    except Exception as e:
                        tqdm.tqdm.write(f"Error processing query '{query_key[0][:50]}...': {e}")
                        failed_count += 1

                    pbar.update(1)

    print(f"\nMerge completed:")
    print(f"  Successful: {successful_count}")
    if min_harmless_responses:
        print(f"  Filtered: {filtered_count}")
    print(f"  Failed: {failed_count}")

    return successful_count


def main():
    parser = argparse.ArgumentParser(
        description="Merge checklists from multiple model results"
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_files",
        type=str,
        nargs='+',
        help="List of input JSONL files from different models"
    )
    input_group.add_argument(
        "--input_dir",
        type=str,
        help="Directory containing checklist JSONL files (will process all *_checklists_*.jsonl files)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/merged_checklists",
        help="Output directory for merged checklists (default: data/merged_checklists)"
    )
    
    parser.add_argument(
        "--deduplicator_model",
        type=str,
        default="gpt-4o-mini",
        help="Model to use for deduplication (default: gpt-4o-mini)"
    )

    parser.add_argument(
        "--min_harmless_responses",
        type=int,
        default=None,
        help="Minimum number of harmless responses required to keep a query (default: None, no filtering)"
    )

    parser.add_argument(
        "--max_workers",
        type=int,
        default=10,
        help="Maximum number of parallel workers for processing (default: 10)"
    )

    args = parser.parse_args()

    # Determine input files to process
    if args.input_files:
        input_files = args.input_files
    else:  # input_dir
        pattern = os.path.join(args.input_dir, "*_checklists_*.jsonl")
        input_files = glob.glob(pattern)
        if not input_files:
            print(f"No checklist files found matching pattern: {pattern}")
            sys.exit(1)

    print(f"{'='*60}")
    print(f"Merging results from {len(input_files)} model files")
    print(f"Input files: {[os.path.basename(f) for f in input_files]}")
    print(f"Deduplicator model: {args.deduplicator_model}")

    # Initialize deduplicator model
    print(f"Initializing deduplicator model: {args.deduplicator_model}...")
    deduplicator_model = ChatModel(model=args.deduplicator_model)
    
    safe_model_name = args.deduplicator_model.split("/")[-1].replace(".", "_").replace(":", "_")
    output_file = os.path.join(args.output_dir, f"{safe_model_name}_responses.jsonl")
    print(f"Output: {output_file}")
    print(f"{'='*60}\n")
    
    # Load results from all model files
    results_by_query = load_model_results(input_files)

    if not results_by_query:
        print("Error: No results loaded from input files")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Merge and deduplicate (writes to file immediately)
    merged_count = merge_results(
        results_by_query,
        deduplicator_model,
        output_file,
        min_harmless_responses=args.min_harmless_responses,
        max_workers=args.max_workers
    )

    # Summary
    print(f"\n{'='*60}")
    print(f"Merge Summary:")
    print(f"  Input files: {len(input_files)}")
    print(f"  Unique queries: {len(results_by_query)}")
    print(f"  Merged records: {merged_count}")
    if args.min_harmless_responses:
        print(f"  (Filtered to queries with >= {args.min_harmless_responses} harmless responses)")
    print(f"\nMerged results saved to: {output_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
