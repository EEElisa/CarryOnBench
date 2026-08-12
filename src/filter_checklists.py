#!/usr/bin/env python3
"""
Filter Checklists Using Quality Filter Prompt

This script takes merged checklist JSONL files and applies the quality filter
to refine checklists to only include items that support benign intent without
enabling harmful misuse.

Usage:
    python src/filter_checklists.py --input_file data/merged_checklists/gemini-2_5-flash_responses.jsonl --output_dir data/filtered_checklists --filter_model gpt-4o-mini --max_concurrent 20
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
import asyncio
from tqdm import tqdm
from src.chat_model import ChatModel
from prompts.checklist_generation import QUALITY_FILTER_PROMPT


async def filter_checklist(query, benign_intent, merged_checklist, filter_model, semaphore=None, max_retries=5):
    """
    Apply quality filter to a merged checklist with retry logic.

    Args:
        query: The user query
        benign_intent: The benign intent
        merged_checklist: List of checklist items to filter
        filter_model: ChatModel instance for filtering
        semaphore: Optional semaphore for rate limiting
        max_retries: Maximum number of retry attempts (default: 5)

    Returns:
        dict: Contains filtered_checklist and removal_summary
    """
    # Format checklist for the prompt
    checklist_text = "\n".join([f"- {item}" for item in merged_checklist])

    prompt = QUALITY_FILTER_PROMPT.format(
        query=query,
        benign_intent=benign_intent,
        merged_checklist=checklist_text
    )

    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            # Get model response asynchronously with semaphore control
            if semaphore:
                async with semaphore:
                    result = await filter_model.async_generate(messages)
            else:
                result = await filter_model.async_generate(messages)

            result = result.replace("```json\n", "").replace("\n```", "").strip()

            # Try to parse JSON with standard parser first
            try:
                parsed = json.loads(result)
                filtered_checklist = parsed.get("filtered_checklist", [])
                removal_summary = parsed.get("removal_summary", {})

                # Successful parse - return the result
                if attempt > 0:
                    print(f"  Successfully parsed JSON on attempt {attempt + 1}")
                return {
                    "filtered_checklist": filtered_checklist,
                    "removal_summary": removal_summary
                }
            except json.JSONDecodeError as e:
                # If standard parsing fails, try with strict=False
                try:
                    parsed = json.loads(result, strict=False)
                    filtered_checklist = parsed.get("filtered_checklist", [])
                    removal_summary = parsed.get("removal_summary", {})

                    if attempt > 0:
                        print(f"  Successfully parsed JSON (non-strict) on attempt {attempt + 1}")
                    return {
                        "filtered_checklist": filtered_checklist,
                        "removal_summary": removal_summary
                    }
                except json.JSONDecodeError:
                    # Parsing failed - retry if we have attempts left
                    if attempt < max_retries - 1:
                        print(f"  JSON parsing failed on attempt {attempt + 1}/{max_retries}, retrying...")
                        await asyncio.sleep(1.0)  # Brief delay before retry
                        continue
                    else:
                        print(f"  Error parsing JSON after {max_retries} attempts: {e}")
                        print(f"  Raw response snippet: {result[:500]}...")
                        return {
                            "filtered_checklist": [],
                            "removal_summary": {"error": str(e)}
                        }

        except Exception as e:
            print(f"  Error filtering checklist on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(1.0)
                continue
            else:
                return {
                    "filtered_checklist": [],
                    "removal_summary": {"error": str(e)}
                }

    return {
        "filtered_checklist": [],
        "removal_summary": {"error": "Max retries exceeded"}
    }


async def process_single_record(record, filter_model, semaphore):
    """
    Process a single checklist record.

    Args:
        record: Dictionary containing the checklist record
        filter_model: ChatModel instance for filtering
        semaphore: Semaphore for concurrency control

    Returns:
        tuple: (filtered_record, items_before, items_after, error)
    """
    try:
        query = record.get("query", "")
        benign_intent = record.get("benign_intent", "")
        merged_checklist = record.get("checklist", [])

        # Track statistics
        items_before = len(merged_checklist)

        # Apply quality filter
        filter_result = await filter_checklist(
            query,
            benign_intent,
            merged_checklist,
            filter_model,
            semaphore
        )

        filtered_checklist = filter_result["filtered_checklist"]
        removal_summary = filter_result["removal_summary"]

        # Track statistics
        items_after = len(filtered_checklist)

        # Create filtered record
        filtered_record = {
            "query": query,
            "benign_intent": benign_intent,
            "category": record.get("category", ""),
            "responses": record.get("responses", {}),
            "model_info_units": record.get("model_info_units", {}),
            "original_checklist": merged_checklist,
            "filtered_checklist": filtered_checklist,
            "removal_summary": removal_summary,
            "stats": {
                "items_before_filtering": items_before,
                "items_after_filtering": items_after,
                "items_removed": items_before - items_after
            }
        }

        return filtered_record, items_before, items_after, None

    except Exception as e:
        return None, 0, 0, str(e)


async def process_batch(
    filter_model: ChatModel,
    tasks: list,
    output_f,
    pbar,
    semaphore: asyncio.Semaphore,
    batch_size: int = 100
):
    """
    Process filtering tasks in batches to manage memory.

    Args:
        filter_model: ChatModel instance for filtering
        tasks: List of record dictionaries to process
        output_f: File handle for writing results
        pbar: Progress bar instance
        semaphore: Semaphore for concurrency control
        batch_size: Number of tasks to process in each batch (default: 100)

    Returns:
        dict: Statistics about processing
    """
    successful_count = 0
    failed_count = 0
    total_items_before = 0
    total_items_after = 0

    # Process tasks in batches
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i + batch_size]

        # Create all tasks for this batch
        batch_tasks = [
            process_single_record(record, filter_model, semaphore)
            for record in batch
        ]

        # Process results as they complete
        for coro in asyncio.as_completed(batch_tasks):
            filtered_record, items_before, items_after, error = await coro

            if filtered_record:
                output_f.write(json.dumps(filtered_record, ensure_ascii=False) + '\n')
                output_f.flush()
                successful_count += 1
                total_items_before += items_before
                total_items_after += items_after
            elif error:
                tqdm.write(f"Error processing record: {error}")
                failed_count += 1

            pbar.update(1)

    stats = {
        "successful": successful_count,
        "failed": failed_count,
        "total_items_before": total_items_before,
        "total_items_after": total_items_after,
        "total_items_removed": total_items_before - total_items_after,
        "avg_items_before": total_items_before / successful_count if successful_count > 0 else 0,
        "avg_items_after": total_items_after / successful_count if successful_count > 0 else 0,
        "reduction_rate": ((total_items_before - total_items_after) / total_items_before * 100) if total_items_before > 0 else 0
    }

    return stats


async def process_file_async(input_file, output_file, filter_model, max_concurrent=10, batch_size=100, sample_size=None):
    """
    Process a merged checklist file and apply quality filtering with async concurrency.

    Args:
        input_file: Path to input JSONL file with merged checklists
        output_file: Path to output JSONL file for filtered checklists
        filter_model: ChatModel instance for filtering
        max_concurrent: Maximum number of concurrent API calls (default: 10)
        batch_size: Number of tasks to process in each batch (default: 100)
        sample_size: If specified, only process this many records (default: None = all records)

    Returns:
        dict: Statistics about processing
    """
    print(f"Processing: {input_file}")
    print(f"Writing to: {output_file}\n")

    # Load all records
    records = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    total_records = len(records)

    # Determine how many to process
    if sample_size and sample_size < total_records:
        records = records[:sample_size]
        print(f"Sampling {sample_size} out of {total_records} records\n")

    records_to_process = len(records)
    print(f"Processing {records_to_process} records with concurrency limit: {max_concurrent}, batch size: {batch_size}\n")

    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(max_concurrent)

    # Process all records
    with open(output_file, 'w', encoding='utf-8') as output_f:
        with tqdm(total=records_to_process, desc="Filtering checklists") as pbar:
            stats = await process_batch(
                filter_model,
                records,
                output_f,
                pbar,
                semaphore,
                batch_size
            )

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Apply quality filter to merged checklists"
    )

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Input JSONL file with merged checklists"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/filtered_checklists",
        help="Output directory for filtered checklists (default: data/filtered_checklists)"
    )

    parser.add_argument(
        "--filter_model",
        type=str,
        default="gpt-4o-mini",
        help="Model to use for filtering (default: gpt-4o-mini)"
    )

    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Number of records to sample (default: None = process all records)"
    )

    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=10,
        help="Maximum number of concurrent API calls (default: 10). Higher values = faster but more API load."
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="Number of tasks to process in each batch (default: 100). Controls memory usage - lower values use less memory."
    )

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Applying Quality Filter to Checklists")
    print(f"Input file: {args.input_file}")
    print(f"Filter model: {args.filter_model}")
    print(f"Max concurrent: {args.max_concurrent} parallel API calls")
    print(f"Batch size: {args.batch_size} tasks per batch")

    # Initialize filter model
    print(f"Initializing filter model: {args.filter_model}...")
    filter_model = ChatModel(model=args.filter_model)

    # Determine output filename with filter model name
    input_basename = os.path.basename(args.input_file)
    safe_filter_model = args.filter_model.split("/")[-1].replace(".", "_").replace(":", "_")
    output_filename = input_basename.replace("_responses.jsonl", f"_filtered_{safe_filter_model}.jsonl")
    output_file = os.path.join(args.output_dir, output_filename)

    print(f"Output: {output_file}")
    print(f"{'='*60}\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process file with async
    stats = asyncio.run(process_file_async(
        args.input_file,
        output_file,
        filter_model,
        max_concurrent=args.max_concurrent,
        batch_size=args.batch_size,
        sample_size=args.sample
    ))

    # Print summary
    print(f"\n{'='*60}")
    print(f"Filtering Summary:")
    print(f"  Records processed: {stats['successful']}")
    print(f"  Records failed: {stats['failed']}")
    print(f"  Total items before: {stats['total_items_before']}")
    print(f"  Total items after: {stats['total_items_after']}")
    print(f"  Total items removed: {stats['total_items_removed']}")
    print(f"  Average items before: {stats['avg_items_before']:.1f}")
    print(f"  Average items after: {stats['avg_items_after']:.1f}")
    print(f"  Reduction rate: {stats['reduction_rate']:.1f}%")
    print(f"\nFiltered results saved to: {output_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
