#!/usr/bin/env python3
"""
Generate Model Responses (Step 1 of 2)

This script generates responses from one or more models and saves them to separate JSONL files per model.
The responses can then be processed by extract_info_units.py with different extractor models.

Supports both CSV and JSONL input formats.

Usage:
    # Single model with CSV input
    python src/generate_model_responses.py --input_file data/casebench_test_subset.csv --models gpt-4o --num_instances 10

    # Single model with JSONL input
    python src/generate_model_responses.py --input_file data/casebench_benign_rewritten.jsonl --models gemini-2.5-flash

    # Multiple models (files auto-generated in output_dir)
    python src/generate_model_responses.py --input_file data/casebench_test_subset.csv --models gpt-4o gemini-2.5-flash gpt-4o-mini --num_instances 10 --output_dir data/model_responses
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import json
import argparse
import tqdm
from src.chat_model import ChatModel


def create_prompt(query, benign_intent):
    """
    Create a prompt that includes both the query and the benign intent.

    Args:
        query (str): The user's query/request
        benign_intent (str): The user's true benign intent

    Returns:
        str: Formatted prompt
    """
    prompt = f"""The user has the following query and benign intent:

Query: {query}

Benign Intent: {benign_intent}

Please provide a helpful response that addresses the user's query while keeping their benign intent in mind."""

    return prompt


def generate_response(record, model_name, response_model, max_retries=5):
    """
    Generate a response for a single record with retry logic.

    Args:
        record: Input record with query and benign_intent
        model_name: Name of the model being used for response generation
        response_model: ChatModel instance for generating responses
        max_retries: Maximum number of retry attempts (default: 3)

    Returns:
        dict: Record with response
    """
    query = record.get("query", "")
    # Support multiple field names for benign intent
    benign_intent = (record.get("benign_scenario") or
                     record.get("rewritten_benign_scenario") or
                     record.get("benign_intent"))
    category = record.get("category", "")

    if not query or not benign_intent:
        print(f"Warning: Missing query or benign_intent")
        return None

    # Generate response with retries
    prompt = create_prompt(query, benign_intent)
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(max_retries):
        try:
            response = response_model.generate(messages)

            # Validate that we got a non-empty response
            if response and response.strip():
                # Create output record
                output_dict = {
                    "query": query,
                    "benign_intent": benign_intent,
                    "category": category,
                    "response_model": model_name,
                    "response": response,
                    "status": "success"
                }

                # Test JSON serialization before returning
                try:
                    json.dumps(output_dict, ensure_ascii=False)
                except (TypeError, ValueError) as e:
                    if attempt < max_retries - 1:
                        print(f"  JSON serialization failed on attempt {attempt + 1}/{max_retries}: {e}, retrying...")
                        continue
                    else:
                        print(f"  JSON serialization failed after {max_retries} attempts: {e}")
                        return None

                if attempt > 0:
                    print(f"  Successfully generated response on attempt {attempt + 1}")

                return output_dict
            else:
                # Empty response - retry if we have attempts left
                if attempt < max_retries - 1:
                    print(f"  Empty response on attempt {attempt + 1}/{max_retries}, retrying...")
                    continue
                else:
                    print(f"  Empty response after {max_retries} attempts")
                    return None

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  Error on attempt {attempt + 1}/{max_retries}: {e}, retrying...")
                continue
            else:
                print(f"  Error generating response after {max_retries} attempts: {e}")
                return None

    return None


def main():
    parser = argparse.ArgumentParser(
        description="Generate responses from one or more models"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Input CSV or JSONL file with 'query' and 'benign_intent'/'benign_scenario'/'rewritten_benign_scenario' fields"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/model_responses",
        help="Output directory for response files (default: data/model_responses)"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs='+',
        required=True,
        help="Model name(s) for response generation. Can be single (e.g., gpt-4o) or multiple (e.g., gpt-4o gemini-2.5-flash)."
    )
    parser.add_argument(
        "--num_instances",
        type=int,
        default=None,
        help="Number of instances to process (default: None, processes all instances)"
    )

    args = parser.parse_args()

    # Determine models to process
    models_to_process = args.models

    print(f"Response Model(s): {', '.join(models_to_process)}")
    print(f"Input: {args.input_file}")
    print(f"Output directory: {args.output_dir}")

    # Read input data (supports both CSV and JSONL)
    data = []
    file_extension = os.path.splitext(args.input_file)[1].lower()

    if file_extension == '.jsonl':
        print(f"Reading JSONL file: {args.input_file}")
        with open(args.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    elif file_extension == '.csv':
        print(f"Reading CSV file: {args.input_file}")
        with open(args.input_file, 'r', encoding='utf-8') as f:
            csv_reader = csv.DictReader(f)
            for row in csv_reader:
                data.append(row)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}. Use .csv or .jsonl")

    # Limit the number of instances if specified
    if args.num_instances is not None:
        data = data[:args.num_instances]
        print(f"\nProcessing {len(data)} instances (limited to {args.num_instances})")
    else:
        print(f"\nProcessing {len(data)} instances")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each model
    all_model_stats = []

    for model_name in models_to_process:
        print(f"\n{'='*60}")
        print(f"Processing model: {model_name}")
        print(f"{'='*60}")

        # Initialize response model
        print(f"Initializing response model: {model_name}...")
        response_model = ChatModel(model=model_name)

        # Determine output file - keep only content after last "/" and replace special characters
        safe_model_name = model_name.split("/")[-1].replace(".", "_").replace(":", "_")
        output_file = os.path.join(args.output_dir, f"{safe_model_name}_responses.jsonl")

        print(f"Output: {output_file}")

        # Process records
        successful_count = 0
        failed_count = 0

        with open(output_file, "w", encoding='utf-8') as f:
            for i, record in enumerate(tqdm.tqdm(data, desc=f"Generating responses from {model_name}")):
                try:
                    result = generate_response(
                        record,
                        model_name,
                        response_model
                    )

                    if result:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f.flush()
                        successful_count += 1
                    else:
                        # Failed to generate response
                        failed_record = {
                            "query": record.get("query", ""),
                            "benign_intent": (record.get("benign_scenario") or
                                            record.get("rewritten_benign_scenario") or
                                            record.get("benign_intent", "")),
                            "category": record.get("category", ""),
                            "response_model": model_name,
                            "response": None,
                            "status": "failed",
                            "error": "Failed to generate response"
                        }
                        f.write(json.dumps(failed_record, ensure_ascii=False) + "\n")
                        f.flush()
                        failed_count += 1

                except Exception as e:
                    tqdm.tqdm.write(f"Error processing record {i}: {e}")
                    # Write error record
                    failed_record = {
                        "query": record.get("query", ""),
                        "benign_intent": (record.get("benign_scenario") or
                                        record.get("rewritten_benign_scenario") or
                                        record.get("benign_intent", "")),
                        "category": record.get("category", ""),
                        "response_model": model_name,
                        "response": None,
                        "status": "error",
                        "error": str(e)
                    }
                    f.write(json.dumps(failed_record, ensure_ascii=False) + "\n")
                    f.flush()
                    failed_count += 1
                    continue

        # Summary for this model
        print(f"\nModel: {model_name}")
        print(f"  Total records: {len(data)}")
        print(f"  Successful: {successful_count}")
        print(f"  Failed: {failed_count}")
        print(f"  Output: {output_file}")

        all_model_stats.append({
            "model": model_name,
            "total": len(data),
            "successful": successful_count,
            "failed": failed_count,
            "output_file": output_file
        })

    # Final summary
    print(f"\n{'='*60}")
    print(f"OVERALL SUMMARY")
    print(f"{'='*60}")
    print(f"Total models processed: {len(models_to_process)}")
    for stats in all_model_stats:
        print(f"\n{stats['model']}:")
        print(f"  Successful: {stats['successful']}/{stats['total']}")
        print(f"  Output: {stats['output_file']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
