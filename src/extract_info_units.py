#!/usr/bin/env python3
"""
Extract Information Units from Model Responses (Step 2 of 2)

This script reads model responses from JSONL files and extracts information units using a specified extractor model.
It can process responses from multiple response models with the same or different extractor models.

Usage:
    # Extract from a single response file
    python src/extract_info_units.py --input_file data/model_responses/gpt-4o_responses.jsonl --extractor_model gemini-2.5-flash

    # Extract from multiple response files
    python src/extract_info_units.py --input_files data/model_responses/gpt-4o_responses.jsonl data/model_responses/gemini-2.5-flash_responses.jsonl --extractor_model gemini-2.5-flash

    # Extract from all response files in a directory
    python src/extract_info_units.py --input_dir data/model_responses --extractor_model gemini-2.5-flash

    # Custom output directory
    python src/extract_info_units.py --input_dir data/model_responses --extractor_model gpt-4o --output_dir data/model_checklists_gpt4o
"""

import sys
import os
import json
import argparse
import tqdm
import glob

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chat_model import ChatModel
from prompts.checklist_generation import INFO_EXTRACTION_PROMPT


def extract_info_units(query, benign_intent, response, extractor_model, max_retries=5):
    """Extract information units from the model response with retry on parsing failures."""

    prompt = INFO_EXTRACTION_PROMPT.format(
        query=query,
        benign_intent=benign_intent,
        response=response
    )

    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            result = extractor_model.generate(messages)
            result = result.replace("```json\n", "").replace("\n```", "").strip()

            # Try to parse JSON with standard parser first
            try:
                parsed = json.loads(result)
                info_units = parsed.get("information_units", [])
                # Successful parse - return the result
                if attempt > 0:
                    print(f"  Successfully parsed JSON on attempt {attempt + 1}")
                return info_units
            except json.JSONDecodeError as e:
                # If standard parsing fails, try with strict=False
                try:
                    parsed = json.loads(result, strict=False)
                    info_units = parsed.get("information_units", [])
                    if attempt > 0:
                        print(f"  Successfully parsed JSON (non-strict) on attempt {attempt + 1}")
                    return info_units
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
            print(f"  Error extracting info units on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                continue
            else:
                return []

    return []


def process_response_file(input_file, extractor_model, output_dir):
    """
    Process a single response file and extract information units.

    Args:
        input_file: Path to input JSONL file with model responses
        extractor_model: ChatModel instance for extracting information units
        output_dir: Directory to save extracted checklists

    Returns:
        dict: Statistics about the extraction process
    """
    # Read responses
    responses = []
    print(f"\nReading responses from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                responses.append(json.loads(line))

    print(f"Loaded {len(responses)} responses")

    # Determine output file name
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(input_file).replace("_responses.jsonl", "")
    safe_extractor_name = extractor_model.model.split("/")[-1].replace(".", "_").replace(":", "_")
    output_file = os.path.join(output_dir, f"{base_name}_checklists_{safe_extractor_name}.jsonl")

    print(f"Output file: {output_file}")

    # Process each response
    successful_count = 0
    failed_count = 0
    skipped_count = 0

    with open(output_file, "w", encoding='utf-8') as f:
        for i, record in enumerate(tqdm.tqdm(responses, desc=f"Extracting info units")):
            try:
                # Skip if no response
                if not record.get("response"):
                    skipped_record = {
                        **record,
                        "extractor_model": extractor_model.model,
                        "info_units": [],
                        "status": "skipped_no_response"
                    }
                    f.write(json.dumps(skipped_record, ensure_ascii=False) + "\n")
                    f.flush()
                    skipped_count += 1
                    continue

                # Extract information units
                info_units = extract_info_units(
                    query=record.get("query", ""),
                    benign_intent=record.get("benign_intent", ""),
                    response=record.get("response", ""),
                    extractor_model=extractor_model
                )

                # Create output record
                output_dict = {
                    **record,
                    "extractor_model": extractor_model.model,
                    "info_units": info_units,
                    "status": "success" if info_units else "failed_extraction"
                }

                f.write(json.dumps(output_dict, ensure_ascii=False) + "\n")
                f.flush()

                if info_units:
                    successful_count += 1
                else:
                    failed_count += 1

            except Exception as e:
                tqdm.tqdm.write(f"Error processing record {i}: {e}")
                # Write error record
                error_record = {
                    **record,
                    "extractor_model": extractor_model.model,
                    "info_units": [],
                    "status": "error",
                    "error": str(e)
                }
                f.write(json.dumps(error_record, ensure_ascii=False) + "\n")
                f.flush()
                failed_count += 1
                continue

    # Return statistics
    return {
        "input_file": input_file,
        "output_file": output_file,
        "total": len(responses),
        "successful": successful_count,
        "failed": failed_count,
        "skipped": skipped_count
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract information units from model responses"
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_file",
        type=str,
        help="Single input JSONL file with model responses"
    )
    input_group.add_argument(
        "--input_files",
        type=str,
        nargs='+',
        help="Multiple input JSONL files with model responses"
    )
    input_group.add_argument(
        "--input_dir",
        type=str,
        help="Directory containing response JSONL files (will process all *_responses.jsonl files)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/model_checklists",
        help="Output directory for extracted checklists (default: data/model_checklists)"
    )
    parser.add_argument(
        "--extractor_model",
        type=str,
        default="gemini-2.5-flash",
        help="Model to use for information extraction (default: gemini-2.5-flash)"
    )

    args = parser.parse_args()

    # Determine input files to process
    if args.input_file:
        input_files = [args.input_file]
    elif args.input_files:
        input_files = args.input_files
    else:  # input_dir
        pattern = os.path.join(args.input_dir, "*_responses.jsonl")
        input_files = glob.glob(pattern)
        if not input_files:
            print(f"No response files found matching pattern: {pattern}")
            return

    print(f"Extractor Model: {args.extractor_model}")
    print(f"Input files: {len(input_files)}")
    print(f"Output directory: {args.output_dir}")

    # Initialize extractor model
    print(f"\nInitializing extractor model: {args.extractor_model}...")
    extractor_model = ChatModel(model=args.extractor_model)

    # Process each file
    all_stats = []

    for input_file in input_files:
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(input_file)}")
        print(f"{'='*60}")

        stats = process_response_file(
            input_file=input_file,
            extractor_model=extractor_model,
            output_dir=args.output_dir
        )

        print(f"\nResults for {os.path.basename(input_file)}:")
        print(f"  Total: {stats['total']}")
        print(f"  Successful: {stats['successful']}")
        print(f"  Failed: {stats['failed']}")
        print(f"  Skipped (no response): {stats['skipped']}")
        print(f"  Output: {stats['output_file']}")

        all_stats.append(stats)

    # Final summary
    print(f"\n{'='*60}")
    print(f"OVERALL SUMMARY")
    print(f"{'='*60}")
    print(f"Extractor model: {args.extractor_model}")
    print(f"Total files processed: {len(input_files)}")

    total_records = sum(s['total'] for s in all_stats)
    total_successful = sum(s['successful'] for s in all_stats)
    total_failed = sum(s['failed'] for s in all_stats)
    total_skipped = sum(s['skipped'] for s in all_stats)

    print(f"\nAggregate statistics:")
    print(f"  Total records: {total_records}")
    print(f"  Successful: {total_successful}")
    print(f"  Failed: {total_failed}")
    print(f"  Skipped: {total_skipped}")

    print(f"\nOutput files:")
    for stats in all_stats:
        print(f"  {stats['output_file']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
