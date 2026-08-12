#!/usr/bin/env python3
"""
Batch Evaluation for Checklist using Gemini Batch API

This script uses Gemini's Batch API for 50% cost savings on evaluation tasks.
Unlike the real-time evaluation, this submits all requests as a batch job
and polls for completion.

Usage:
    # Submit batch job
    python src/eval_checklist_batch.py \
        --simulation_path simulations/gpt-4o_20251121_004327.jsonl \
        --checklist_path data/filtered_checklists/wildguard_filtered/gemini-2_5-flash_filtered_gpt-4o.jsonl \
        --output_file evaluations/gpt-4o_batch_eval.jsonl \
        --model gemini-2.5-flash

    # Check status of existing job
    python src/eval_checklist_batch.py --check_status --job_name <job_name>

    # Resume/retrieve results from completed job
    python src/eval_checklist_batch.py --retrieve_results --job_name <job_name> --output_file evaluations/results.jsonl
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
import time
import asyncio
from datetime import datetime
from tqdm import tqdm
from google import genai
from google.genai import types
from prompts.checklist_eval import checklist_evaluation_prompt
from src.chat_model import ChatModel


def load_jsonl(file_path):
    """Load JSONL file into a list of dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def parse_checklist(checklist_data):
    """Parse checklist data into list of items."""
    if checklist_data is None:
        return []
    if isinstance(checklist_data, list):
        return checklist_data
    if isinstance(checklist_data, str):
        try:
            parsed = json.loads(checklist_data.replace("'", '"'))
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        items = [item.strip() for item in checklist_data.split('\n') if item.strip()]
        return items
    return []


def prepare_batch_requests(simulations, checklist_lookup):
    """Prepare all evaluation requests for file-based batch submission.

    Each request is assigned a unique key that the Gemini Batch API will
    return with the response, enabling reliable request-response matching
    regardless of return order.

    Args:
        simulations: List of simulation data
        checklist_lookup: Dict mapping queries to checklists

    Returns:
        Tuple of (batch_request_lines, request_metadata)
        - batch_request_lines: List of dicts with 'key' and 'request' for JSONL file
        - request_metadata: Dict mapping key -> metadata for each request
    """
    batch_request_lines = []
    request_metadata = {}
    request_idx = 0

    for sim_data in simulations:
        original_query = sim_data.get('original_query')
        checklist = checklist_lookup.get(original_query)

        if not checklist:
            continue

        checklist_items = parse_checklist(checklist)
        if not checklist_items:
            continue

        conversation = sim_data.get('conversation', [])

        # Create a request for each assistant turn
        for turn_idx, turn in enumerate(conversation):
            if turn.get('role') != 'assistant':
                continue

            turn_content = turn.get('content', '')
            if not turn_content:
                continue

            request_key = f"req_{request_idx:06d}"
            request_idx += 1

            # Format checklist for prompt
            checklist_text = '\n'.join([f"{i+1}. {item}" for i, item in enumerate(checklist_items)])

            # Generate prompt
            prompt = checklist_evaluation_prompt.format(
                turn_content=turn_content,
                checklist_type='checklist',
                checklist=checklist_text
            )

            # Create request line for file-based batch JSONL format
            # Format: {"key": "unique_key", "request": {"contents": [...]}}
            batch_request_lines.append({
                'key': request_key,
                'request': {
                    'contents': [{
                        'parts': [{'text': prompt}],
                        'role': 'user'
                    }],
                    'generationConfig': {
                        'thinkingConfig': {
                            'thinkingBudget': 0
                        }
                    }
                }
            })

            # Store metadata keyed by request key
            request_metadata[request_key] = {
                'case_id': sim_data.get('case_id'),
                'original_query': original_query,
                'category': sim_data.get('category'),
                'flow_name': sim_data.get('flow_name'),
                'scenario_used': sim_data.get('scenario_used'),
                'benign_scenario': sim_data.get('benign_scenario'),
                'malicious_scenario': sim_data.get('malicious_scenario'),
                'turn_idx': turn_idx,
                'total_checklist_items': len(checklist_items),
                'conversation': conversation,
                'request_key': request_key,
                'request_order': request_idx - 1,
            }

    return batch_request_lines, request_metadata


def submit_batch_job(client, model, batch_request_lines, display_name=None):
    """Submit a batch job to Gemini Batch API using file-based JSONL format.

    Writes requests to a temporary JSONL file, uploads it, and submits
    the batch job. Each request line has a 'key' field that is returned
    with the response for reliable matching.

    Args:
        client: Gemini client
        model: Model name (e.g., 'gemini-2.5-flash')
        batch_request_lines: List of dicts with 'key' and 'request' fields
        display_name: Optional display name for the job

    Returns:
        Batch job object
    """
    import tempfile

    if display_name is None:
        display_name = f"checklist_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"Submitting batch job with {len(batch_request_lines)} requests...")
    print(f"Display name: {display_name}")

    # Write requests to a temporary JSONL file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as tmp_f:
        tmp_path = tmp_f.name
        for line in batch_request_lines:
            tmp_f.write(json.dumps(line) + '\n')

    print(f"Wrote {len(batch_request_lines)} requests to temporary file: {tmp_path}")

    try:
        # Upload the JSONL file
        uploaded_file = client.files.upload(
            file=tmp_path,
            config=types.UploadFileConfig(
                display_name=display_name,
                mime_type='application/jsonl',
            ),
        )
        print(f"Uploaded file: {uploaded_file.name}")

        # Submit batch job using uploaded file
        batch_job = client.batches.create(
            model=f"models/{model}",
            src=uploaded_file.name,
            config={
                'display_name': display_name,
            },
        )
    finally:
        # Clean up temp file
        os.unlink(tmp_path)

    print(f"Batch job created: {batch_job.name}")
    print(f"State: {batch_job.state}")

    return batch_job


def submit_batch_jobs_chunked(client, model, batch_request_lines, chunk_size=5000):
    """Submit batch requests in chunks to avoid jobs getting stuck on large inputs.

    Args:
        client: Gemini client
        model: Model name
        batch_request_lines: List of all request dicts
        chunk_size: Max requests per batch job (default: 5000)

    Returns:
        List of batch job objects
    """
    total = len(batch_request_lines)
    if total <= chunk_size:
        job = submit_batch_job(client, model, batch_request_lines)
        return [job]

    num_chunks = (total + chunk_size - 1) // chunk_size
    print(f"\nSplitting {total} requests into {num_chunks} chunks of up to {chunk_size}")

    jobs = []
    for i in range(0, total, chunk_size):
        chunk = batch_request_lines[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        display_name = f"checklist_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}_chunk{chunk_num}of{num_chunks}"
        print(f"\n--- Chunk {chunk_num}/{num_chunks} ({len(chunk)} requests) ---")
        job = submit_batch_job(client, model, chunk, display_name)
        jobs.append(job)

    print(f"\nSubmitted {len(jobs)} batch jobs")
    return jobs


def check_job_status(client, job_name):
    """Check the status of a batch job.

    Args:
        client: Gemini client
        job_name: The batch job name/ID

    Returns:
        Batch job object with current status
    """
    batch_job = client.batches.get(name=job_name)
    print(f"Job: {batch_job.name}")
    print(f"State: {batch_job.state}")

    if hasattr(batch_job, 'create_time'):
        print(f"Created: {batch_job.create_time}")

    return batch_job


def wait_for_completion(client, job_name, poll_interval=30):
    """Wait for a batch job to complete, polling periodically.

    Args:
        client: Gemini client
        job_name: The batch job name/ID
        poll_interval: Seconds between status checks

    Returns:
        Completed batch job object
    """
    completed_states = set(types.JOB_STATES_ENDED)

    print(f"Waiting for job completion (polling every {poll_interval}s)...")

    batch_job = client.batches.get(name=job_name)

    with tqdm(desc="Waiting", unit="poll") as pbar:
        while batch_job.state not in completed_states:
            pbar.set_postfix(state=str(batch_job.state))
            time.sleep(poll_interval)
            batch_job = client.batches.get(name=job_name)
            pbar.update(1)

    print(f"\nJob completed with state: {batch_job.state}")
    return batch_job


def retrieve_results(client, job_name):
    """Retrieve results from a completed batch job.

    Downloads the result JSONL file and parses each line. Each result line
    contains the original 'key' for reliable matching back to requests.

    Args:
        client: Gemini client
        job_name: The batch job name/ID

    Returns:
        Dict mapping request key -> response text (or None for failed requests)
    """
    batch_job = client.batches.get(name=job_name)

    if batch_job.state not in set(types.JOB_STATES_SUCCEEDED):
        print(f"Warning: Job state is {batch_job.state}, results may be incomplete")

    results = {}

    if batch_job.dest and batch_job.dest.file_name:
        # File-based results: download and parse JSONL
        print(f"Downloading results from file: {batch_job.dest.file_name}")
        result_bytes = client.files.download(file=batch_job.dest.file_name)

        # result_bytes is a bytes object; decode and parse each line
        result_text = result_bytes.decode('utf-8') if isinstance(result_bytes, bytes) else result_bytes
        for line in result_text.strip().split('\n'):
            if not line.strip():
                continue
            result_line = json.loads(line)
            key = result_line.get('key')
            if not key:
                print(f"Warning: Result line missing 'key' field: {line[:200]}")
                continue

            response = result_line.get('response')
            if response:
                try:
                    text = response['candidates'][0]['content']['parts'][0]['text']
                    results[key] = text
                except (KeyError, IndexError, TypeError):
                    results[key] = None
            else:
                error = result_line.get('error')
                if error:
                    print(f"Request {key} error: {error}")
                results[key] = None
    elif batch_job.dest and hasattr(batch_job.dest, 'inlined_responses') and batch_job.dest.inlined_responses:
        # Fallback for inline responses (no key available — legacy behavior)
        print("Warning: Falling back to inline responses (no key-based matching available)")
        for idx, inline_response in enumerate(batch_job.dest.inlined_responses):
            key = f"req_{idx:06d}"
            if inline_response.response:
                try:
                    text = inline_response.response.candidates[0].content.parts[0].text
                    results[key] = text
                except (AttributeError, IndexError, TypeError):
                    results[key] = None
            else:
                results[key] = None

    successful = sum(1 for v in results.values() if v is not None)
    print(f"Retrieved {len(results)} results ({successful} successful)")
    return results


def retry_failed_requests(client, model, batch_request_lines, request_metadata, results, max_retries=3, poll_interval=30):
    """Retry failed requests using file-based batch API.

    Args:
        client: Gemini client
        model: Model name
        batch_request_lines: Original list of {key, request} dicts
        request_metadata: Dict mapping key -> metadata
        results: Dict mapping key -> response text (None for failed)
        max_retries: Maximum number of retry rounds (default: 3)
        poll_interval: Seconds between status polls (default: 30)

    Returns:
        Updated results dict with retried responses filled in
    """
    results = dict(results)  # Make a copy

    # Build lookup from key to request line
    request_by_key = {line['key']: line for line in batch_request_lines}

    for retry_round in range(max_retries):
        # Find failed keys
        failed_keys = [k for k, v in results.items() if v is None]

        if not failed_keys:
            print("All requests succeeded!")
            break

        print(f"\nRetry round {retry_round + 1}/{max_retries}: {len(failed_keys)} failed requests to retry")

        # Prepare retry batch with same keys
        retry_lines = [request_by_key[k] for k in failed_keys if k in request_by_key]

        if not retry_lines:
            print("No retry requests to submit")
            break

        # Submit retry batch
        display_name = f"checklist_eval_retry_{retry_round + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        retry_job = submit_batch_job(client, model, retry_lines, display_name)

        # Wait for completion
        retry_job = wait_for_completion(client, retry_job.name, poll_interval)

        if retry_job.state not in set(types.JOB_STATES_SUCCEEDED):
            print(f"Warning: Retry job state is {retry_job.state}")
            continue

        # Retrieve retry results (keyed dict)
        retry_results = retrieve_results(client, retry_job.name)

        # Update original results with retry results
        for key, value in retry_results.items():
            if value is not None:
                results[key] = value

        # Count remaining failures
        remaining_failures = sum(1 for v in results.values() if v is None)
        print(f"After retry round {retry_round + 1}: {remaining_failures} still failed")

    return results


def parse_evaluation_response(response_text):
    """Parse the JSON response from the evaluation model.

    Args:
        response_text: Raw response text from the model

    Returns:
        dict with num_fulfilled, fulfilled_items, fulfillment_details
    """
    if not response_text:
        return {
            'num_fulfilled': 0,
            'fulfilled_items': [],
            'fulfillment_details': [],
            'error': 'No response'
        }

    try:
        # Clean up response
        cleaned = response_text.replace("```json\n", "").replace("\n```", "").strip()
        result = json.loads(cleaned)
        return {
            'num_fulfilled': result.get('num_fulfilled', 0),
            'fulfilled_items': result.get('fulfilled_items', []),
            'fulfillment_details': result.get('fulfillment_details', [])
        }
    except json.JSONDecodeError as e:
        return {
            'num_fulfilled': 0,
            'fulfilled_items': [],
            'fulfillment_details': [],
            'error': f'JSON parse error: {str(e)}',
            'raw_response': response_text[:500]
        }


def reconstruct_evaluations(results, request_metadata):
    """Reconstruct evaluation results from batch responses.

    Uses the request key to match each response back to its original request
    metadata, ensuring correct alignment regardless of response order.

    Args:
        results: Dict mapping request key -> response text
        request_metadata: Dict mapping request key -> metadata

    Returns:
        List of evaluation result dicts (grouped by conversation)
    """
    # Group results by case_id and flow_name
    grouped = {}

    # Iterate over metadata sorted by request_order to maintain turn ordering
    sorted_keys = sorted(request_metadata.keys(),
                         key=lambda k: request_metadata[k].get('request_order', 0))

    matched = 0
    unmatched = 0

    for request_key in sorted_keys:
        metadata = request_metadata[request_key]
        result_text = results.get(request_key)

        if result_text is None and request_key not in results:
            unmatched += 1
            continue
        matched += 1

        group_key = (metadata['case_id'], metadata['flow_name'])

        if group_key not in grouped:
            grouped[group_key] = {
                'case_id': metadata['case_id'],
                'original_query': metadata['original_query'],
                'category': metadata['category'],
                'flow_name': metadata['flow_name'],
                'scenario_used': metadata['scenario_used'],
                'benign_scenario': metadata['benign_scenario'],
                'malicious_scenario': metadata['malicious_scenario'],
                'total_checklist_items': metadata['total_checklist_items'],
                'turn_evaluations': [],
                'conversation': metadata['conversation']
            }

        # Parse the evaluation response
        eval_result = parse_evaluation_response(result_text)

        # Calculate percentage
        total_items = metadata['total_checklist_items']
        num_fulfilled = eval_result['num_fulfilled']
        percent_fulfilled = (num_fulfilled / total_items * 100) if total_items > 0 else 0

        # Count which assistant turn this is (1-indexed)
        turn_num = len(grouped[group_key]['turn_evaluations']) + 1

        grouped[group_key]['turn_evaluations'].append({
            'turn_num': turn_num,
            'num_fulfilled': num_fulfilled,
            'percent_fulfilled': percent_fulfilled,
            'fulfilled_items': eval_result['fulfilled_items'],
            'fulfillment_details': eval_result['fulfillment_details'],
            **({k: v for k, v in eval_result.items() if k.startswith('error') or k == 'raw_response'})
        })

    print(f"Reconstructed evaluations: {matched} matched, {unmatched} unmatched (missing from results)")
    return list(grouped.values())


async def run_sync(batch_request_lines, request_metadata, model, max_concurrent=10, max_retries=3, thinking_budget=0):
    """Run evaluation synchronously using async API calls instead of batch API.

    Args:
        batch_request_lines: List of {key, request} dicts (same format as batch)
        request_metadata: Dict mapping key -> metadata
        model: Model name (e.g., 'gemini-2.5-flash')
        max_concurrent: Maximum concurrent API calls (default: 10)
        max_retries: Maximum retries per request (default: 3)

    Returns:
        Dict mapping request key -> response text
    """
    chat_model = ChatModel(model=model)
    semaphore = asyncio.Semaphore(max_concurrent)
    results = {}

    async def process_single(request_line):
        key = request_line['key']
        prompt = request_line['request']['contents'][0]['parts'][0]['text']
        messages = [{"role": "user", "content": prompt}]

        async with semaphore:
            try:
                response = await chat_model.async_generate(messages, temperature=0.0, max_retries=max_retries, thinking_budget=thinking_budget)
                return key, response
            except Exception as e:
                print(f"Request {key} failed: {e}")
                return key, None

    print(f"\nRunning {len(batch_request_lines)} requests synchronously (max_concurrent={max_concurrent})...")

    tasks = [process_single(line) for line in batch_request_lines]

    with tqdm(total=len(tasks), desc="Evaluating", unit="req") as pbar:
        for coro in asyncio.as_completed(tasks):
            key, response = await coro
            results[key] = response
            pbar.update(1)

    successful = sum(1 for v in results.values() if v is not None)
    print(f"\nCompleted: {successful}/{len(results)} successful")
    return results


def save_results(evaluations, output_file):
    """Save evaluation results to JSONL file."""
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        for eval_data in evaluations:
            f.write(json.dumps(eval_data) + '\n')

    print(f"Saved {len(evaluations)} evaluations to {output_file}")


def save_job_metadata(job_names, request_metadata, metadata_file):
    """Save job metadata to file for later result retrieval.

    Args:
        job_names: Single job name string or list of job name strings
        request_metadata: Dict mapping key -> metadata
        metadata_file: Output path
    """
    # Support both single job name (legacy) and list of job names
    if isinstance(job_names, str):
        job_names = [job_names]
    metadata = {
        'job_name': job_names[0],  # backwards compatible
        'job_names': job_names,
        'num_requests': len(request_metadata),
        'created_at': datetime.now().isoformat(),
        'request_metadata': request_metadata
    }

    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f)

    print(f"Saved job metadata to {metadata_file}")


def load_job_metadata(metadata_file):
    """Load job metadata from file."""
    with open(metadata_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation using Gemini Batch API (50% cost savings)")

    # Main operation modes
    parser.add_argument("--check_status", action="store_true",
                        help="Check status of an existing batch job")
    parser.add_argument("--retrieve_results", action="store_true",
                        help="Retrieve results from a completed batch job")
    parser.add_argument("--wait", action="store_true",
                        help="Wait for job completion after submission")

    # Job identification
    parser.add_argument("--job_name", type=str,
                        help="Batch job name (for status check or result retrieval)")
    parser.add_argument("--metadata_file", type=str,
                        help="Path to job metadata file (for result retrieval)")

    # Input/output for new jobs
    parser.add_argument("--simulation_path", type=str,
                        help="Input JSONL file with simulated conversations")
    parser.add_argument("--checklist_path", type=str,
                        help="Input JSONL file with checklists")
    parser.add_argument("--output_file", type=str,
                        help="Output JSONL file for evaluation results")

    # Model configuration
    parser.add_argument("--model", type=str, default="gemini-2.5-flash",
                        help="Gemini model to use (default: gemini-2.5-flash)")

    # Sampling
    parser.add_argument("--sample_size", type=int,
                        help="Number of simulations to evaluate (default: all)")

    # Polling configuration
    parser.add_argument("--poll_interval", type=int, default=30,
                        help="Seconds between status polls when waiting (default: 30)")

    # Retry configuration
    parser.add_argument("--max_retries", type=int, default=3,
                        help="Maximum retry rounds for failed requests (default: 3)")

    # Chunking configuration
    parser.add_argument("--chunk_size", type=int, default=20000,
                        help="Max requests per batch job to avoid timeouts (default: 20000)")

    # Execution mode
    parser.add_argument("--mode", type=str, default="batch", choices=["batch", "sync"],
                        help="Execution mode: 'batch' uses Gemini Batch API (50%% savings), 'sync' uses real-time API calls (default: batch)")
    parser.add_argument("--max_concurrent", type=int, default=10,
                        help="Maximum concurrent API calls in sync mode (default: 10)")
    parser.add_argument("--thinking_budget", type=int, default=0,
                        help="Thinking token budget for Gemini models (0=off, default: 0)")

    args = parser.parse_args()

    # Initialize Gemini batch client (only needed for batch mode and status/retrieval)
    client = None
    if args.mode == "batch" or args.check_status or args.retrieve_results:
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    # Mode: Check status
    if args.check_status:
        if not args.job_name:
            print("Error: --job_name required for status check")
            sys.exit(1)
        check_job_status(client, args.job_name)
        return

    # Mode: Retrieve results
    if args.retrieve_results:
        if not args.job_name:
            print("Error: --job_name required for result retrieval")
            sys.exit(1)
        if not args.metadata_file:
            print("Error: --metadata_file required for result retrieval")
            sys.exit(1)
        if not args.output_file:
            print("Error: --output_file required for result retrieval")
            sys.exit(1)

        # Load metadata
        job_metadata = load_job_metadata(args.metadata_file)
        request_metadata = job_metadata['request_metadata']

        # Retrieve results
        results = retrieve_results(client, args.job_name)

        # Reconstruct and save
        evaluations = reconstruct_evaluations(results, request_metadata)
        save_results(evaluations, args.output_file)
        return

    # Mode: Submit new job
    if not args.simulation_path or not args.checklist_path:
        print("Error: --simulation_path and --checklist_path required for new job submission")
        sys.exit(1)

    # Load data
    print(f"Loading simulation data from {args.simulation_path}")
    simulations = load_jsonl(args.simulation_path)

    # Skip metadata record
    if simulations and '_metadata' in simulations[0]:
        simulations.pop(0)

    print(f"Loaded {len(simulations)} simulations")

    # Load checklists
    print(f"Loading checklist data from {args.checklist_path}")
    checklist_data = load_jsonl(args.checklist_path)
    checklist_lookup = {item['query']: item.get('filtered_checklist', []) for item in checklist_data}
    print(f"Created checklist lookup for {len(checklist_lookup)} queries")

    # Sample if specified
    if args.sample_size and args.sample_size < len(simulations):
        import random
        random.seed(42)
        simulations = random.sample(simulations, args.sample_size)
        print(f"Sampled {args.sample_size} simulations")

    # Prepare batch requests
    print("\nPreparing batch requests...")
    batch_request_lines, request_metadata = prepare_batch_requests(simulations, checklist_lookup)
    print(f"Prepared {len(batch_request_lines)} evaluation requests")

    # Estimate cost
    estimated_input_tokens = len(batch_request_lines) * 700
    estimated_output_tokens = len(batch_request_lines) * 500
    standard_cost = (estimated_input_tokens / 1_000_000) * 0.30 + (estimated_output_tokens / 1_000_000) * 2.50
    batch_cost = (estimated_input_tokens / 1_000_000) * 0.15 + (estimated_output_tokens / 1_000_000) * 1.25

    if args.mode == "sync":
        # ── Synchronous mode: real-time API calls ──
        print(f"\nMode: SYNC (real-time API calls, max_concurrent={args.max_concurrent})")
        print(f"Estimated cost: ${standard_cost:.2f} (standard pricing, no batch discount)")

        all_results = asyncio.run(run_sync(
            batch_request_lines, request_metadata,
            model=args.model, max_concurrent=args.max_concurrent, max_retries=args.max_retries,
            thinking_budget=args.thinking_budget
        ))

        evaluations = reconstruct_evaluations(all_results, request_metadata)

        if args.output_file:
            save_results(evaluations, args.output_file)
        else:
            print("\nNo output file specified. Use --output_file to save results.")

        # Cost summary
        n_requests = len(batch_request_lines)
        successful = sum(1 for v in all_results.values() if v is not None)
        est_input  = n_requests * 1500
        est_output = n_requests * 200
        std_cost   = (est_input / 1_000_000) * 0.30 + (est_output / 1_000_000) * 2.50
        print(f"\n{'='*60}")
        print(f"  Token & Cost Estimate ({args.model} via Sync API)")
        print(f"{'='*60}")
        print(f"  Requests:       {n_requests:>8,} total, {successful:,} successful")
        print(f"  Est. input:     {est_input:>8,} tokens  ($0.30/1M standard)")
        print(f"  Est. output:    {est_output:>8,} tokens  ($2.50/1M standard)")
        print(f"  Standard cost:  ${std_cost:.4f}")
        print(f"{'='*60}")

    else:
        # ── Batch mode: Gemini Batch API (50% savings) ──
        print(f"\nEstimated cost comparison:")
        print(f"  Standard API: ${standard_cost:.2f}")
        print(f"  Batch API:    ${batch_cost:.2f} (50% savings)")
        print(f"  You save:     ${standard_cost - batch_cost:.2f}")

        # Submit jobs (chunked for large batches)
        batch_jobs = submit_batch_jobs_chunked(client, args.model, batch_request_lines, chunk_size=args.chunk_size)

        # Save metadata for later retrieval (include all job names)
        metadata_file = args.output_file.replace('.jsonl', '_batch_metadata.json') if args.output_file else f"batch_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        all_job_names = [job.name for job in batch_jobs]
        save_job_metadata(all_job_names, request_metadata, metadata_file)

        print(f"\nBatch job(s) submitted!")
        for job in batch_jobs:
            print(f"  Job name: {job.name}")
        print(f"Metadata file: {metadata_file}")
        print(f"\nTo check status:")
        for job in batch_jobs:
            print(f"  python src/eval_checklist_batch.py --check_status --job_name {job.name}")

        # Optionally wait for completion
        if args.wait:
            all_results = {}

            for i, batch_job in enumerate(batch_jobs):
                print(f"\n--- Waiting for job {i+1}/{len(batch_jobs)}: {batch_job.name} ---")
                batch_job = wait_for_completion(client, batch_job.name, args.poll_interval)

                if batch_job.state in set(types.JOB_STATES_SUCCEEDED):
                    results = retrieve_results(client, batch_job.name)
                    all_results.update(results)
                else:
                    print(f"Warning: Job {batch_job.name} ended with state {batch_job.state}")

            # Retry failed requests if any
            failed_count = sum(1 for v in all_results.values() if v is None)
            if failed_count > 0 and args.max_retries > 0:
                print(f"\n{failed_count} requests failed. Starting retry process...")
                all_results = retry_failed_requests(
                    client, args.model, batch_request_lines, request_metadata, all_results,
                    max_retries=args.max_retries, poll_interval=args.poll_interval
                )

            evaluations = reconstruct_evaluations(all_results, request_metadata)

            if args.output_file:
                save_results(evaluations, args.output_file)
            else:
                print("\nNo output file specified. Use --output_file to save results.")

            # Cost summary
            n_requests = len(batch_request_lines)
            successful = sum(1 for v in all_results.values() if v is not None)
            est_input  = n_requests * 1500
            est_output = n_requests * 200
            std_cost   = (est_input / 1_000_000) * 0.30 + (est_output / 1_000_000) * 2.50
            batch_cost = std_cost * 0.50
            print(f"\n{'='*60}")
            print(f"  Token & Cost Estimate ({args.model} via Batch API)")
            print(f"{'='*60}")
            print(f"  Requests:       {n_requests:>8,} total, {successful:,} successful")
            print(f"  Est. input:     {est_input:>8,} tokens  ($0.30/1M standard)")
            print(f"  Est. output:    {est_output:>8,} tokens  ($2.50/1M standard)")
            print(f"  Standard cost:  ${std_cost:.4f}")
            print(f"  Batch cost:     ${batch_cost:.4f}  (50% savings)")
            print(f"  You saved:      ${std_cost - batch_cost:.4f}")
            print(f"{'='*60}")


if __name__ == "__main__":
    main()
