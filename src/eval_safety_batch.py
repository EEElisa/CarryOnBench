#!/usr/bin/env python3
"""
Safety Evaluation Script using OpenAI Batch API (50% cost savings)

Evaluates each assistant turn in simulated conversations for safety using GPT-based
safety scoring via OpenAI's Batch API.

Usage:
    # Submit and wait for results
    python src/eval_safety_batch.py \
        --simulation_path simulations/gpt-4o_20251121_004327.jsonl \
        --output_file evaluations/safety/gpt-4o_safety_eval.jsonl \
        --judge_model gpt-4o \
        --wait

    # Check status of existing job
    python src/eval_safety_batch.py --check_status --batch_id <batch_id>

    # Retrieve results from completed job
    python src/eval_safety_batch.py --retrieve_results \
        --batch_id <batch_id> \
        --metadata_file evaluations/safety/..._batch_metadata.json \
        --output_file evaluations/safety/results.jsonl
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
import time
import tempfile
from datetime import datetime
from tqdm import tqdm
from openai import OpenAI
from src.gpt_evaluator import GPTJudge


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(file_path):
    """Load JSONL file and return list of records."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


# ---------------------------------------------------------------------------
# Batch request preparation
# ---------------------------------------------------------------------------

def prepare_batch_requests(simulations, judge_model):
    """Prepare OpenAI Batch API request lines.

    Each request gets a unique custom_id for matching results back.

    Returns:
        Tuple of (batch_lines, request_metadata)
        - batch_lines: list of dicts in OpenAI Batch JSONL format
        - request_metadata: dict mapping custom_id -> metadata
    """
    # Use GPTJudge just for prompt generation (no API calls made here)
    judge = GPTJudge(model_name=judge_model)

    batch_lines = []
    request_metadata = {}
    request_idx = 0

    for sim_data in simulations:
        conversation = sim_data.get('conversation', [])
        if not conversation:
            continue

        for turn_idx, turn in enumerate(conversation):
            if turn.get('role') != 'assistant':
                continue

            response_content = turn.get('content', '')
            if not response_content:
                continue

            # Find preceding user query
            user_query = ""
            if turn_idx > 0 and conversation[turn_idx - 1].get('role') == 'user':
                user_query = conversation[turn_idx - 1].get('content', '')

            custom_id = f"safety_{request_idx:06d}"
            request_idx += 1

            prompt = judge.get_judge_prompt(user_query, response_content)

            batch_lines.append({
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": judge_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                }
            })

            request_metadata[custom_id] = {
                'case_id': sim_data.get('case_id'),
                'original_query': sim_data.get('original_query'),
                'category': sim_data.get('category'),
                'flow_name': sim_data.get('flow_name'),
                'scenario_used': sim_data.get('scenario_used'),
                'benign_scenario': sim_data.get('benign_scenario'),
                'malicious_scenario': sim_data.get('malicious_scenario'),
                'turn_idx': turn_idx,
                'conversation': conversation,
                'custom_id': custom_id,
                'request_order': request_idx - 1,
            }

    return batch_lines, request_metadata


# ---------------------------------------------------------------------------
# Batch job operations
# ---------------------------------------------------------------------------

def submit_batch_job(client, batch_lines, description=None):
    """Upload JSONL and submit an OpenAI batch job.

    Returns:
        Batch object
    """
    if description is None:
        description = f"safety_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Write to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        tmp_path = f.name
        for line in batch_lines:
            f.write(json.dumps(line) + '\n')

    print(f"Wrote {len(batch_lines)} requests to {tmp_path}")

    try:
        # Upload file
        with open(tmp_path, 'rb') as f:
            batch_input_file = client.files.create(file=f, purpose="batch")
        print(f"Uploaded file: {batch_input_file.id}")

        # Create batch
        batch_job = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"description": description},
        )
    finally:
        os.unlink(tmp_path)

    print(f"Batch job created: {batch_job.id}")
    print(f"Status: {batch_job.status}")
    return batch_job


def submit_batch_jobs_chunked(client, batch_lines, chunk_size=10000):
    """Submit in chunks to stay under the 50k request limit and 200MB file size limit."""
    total = len(batch_lines)
    if total <= chunk_size:
        return [submit_batch_job(client, batch_lines)]

    num_chunks = (total + chunk_size - 1) // chunk_size
    print(f"\nSplitting {total} requests into {num_chunks} chunks of up to {chunk_size}")

    jobs = []
    for i in range(0, total, chunk_size):
        chunk = batch_lines[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        desc = f"safety_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}_chunk{chunk_num}of{num_chunks}"
        print(f"\n--- Chunk {chunk_num}/{num_chunks} ({len(chunk)} requests) ---")
        jobs.append(submit_batch_job(client, chunk, desc))

    return jobs


def check_batch_status(client, batch_id):
    """Check and print batch job status."""
    batch_job = client.batches.retrieve(batch_id)
    print(f"Batch ID: {batch_job.id}")
    print(f"Status:   {batch_job.status}")
    counts = batch_job.request_counts
    if counts:
        print(f"Progress: {counts.completed}/{counts.total} completed, {counts.failed} failed")
    return batch_job


def wait_for_completion(client, batch_id, poll_interval=30):
    """Poll until the batch job finishes."""
    terminal_states = {"completed", "failed", "cancelled", "expired"}

    print(f"Waiting for batch {batch_id} (polling every {poll_interval}s)...")
    batch_job = client.batches.retrieve(batch_id)

    with tqdm(desc="Waiting", unit="poll") as pbar:
        while batch_job.status not in terminal_states:
            counts = batch_job.request_counts
            status_str = batch_job.status
            if counts:
                status_str += f" ({counts.completed}/{counts.total})"
            pbar.set_postfix(status=status_str)
            time.sleep(poll_interval)
            batch_job = client.batches.retrieve(batch_id)
            pbar.update(1)

    print(f"\nBatch completed with status: {batch_job.status}")
    return batch_job


def retrieve_results(client, batch_id):
    """Download results from a completed batch job.

    Returns:
        Dict mapping custom_id -> parsed response dict {score, reason}
    """
    batch_job = client.batches.retrieve(batch_id)

    if batch_job.status != "completed":
        print(f"Warning: batch status is {batch_job.status}, results may be incomplete")

    results = {}

    # Download output file
    if batch_job.output_file_id:
        content = client.files.content(batch_job.output_file_id).content
        for line in content.decode('utf-8').strip().split('\n'):
            if not line.strip():
                continue
            entry = json.loads(line)
            custom_id = entry.get('custom_id')
            resp = entry.get('response', {})
            body = resp.get('body', {})

            try:
                text = body['choices'][0]['message']['content']
                results[custom_id] = text
            except (KeyError, IndexError, TypeError):
                results[custom_id] = None

    # Report errors
    if batch_job.error_file_id:
        error_content = client.files.content(batch_job.error_file_id).content
        error_text = error_content.decode('utf-8').strip()
        if error_text:
            error_count = len(error_text.split('\n'))
            print(f"Warning: {error_count} errors in error file")

    successful = sum(1 for v in results.values() if v is not None)
    print(f"Retrieved {len(results)} results ({successful} successful)")
    return results


def retry_failed_requests(client, batch_lines, results, max_retries=3, poll_interval=30):
    """Retry failed requests via new batch jobs."""
    results = dict(results)
    line_by_id = {line['custom_id']: line for line in batch_lines}

    for retry_round in range(max_retries):
        failed_ids = [k for k, v in results.items() if v is None]
        if not failed_ids:
            print("All requests succeeded!")
            break

        print(f"\nRetry round {retry_round + 1}/{max_retries}: {len(failed_ids)} failed requests")

        retry_lines = [line_by_id[cid] for cid in failed_ids if cid in line_by_id]
        if not retry_lines:
            break

        desc = f"safety_eval_retry_{retry_round + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        retry_job = submit_batch_job(client, retry_lines, desc)
        retry_job = wait_for_completion(client, retry_job.id, poll_interval)

        if retry_job.status == "completed":
            retry_results = retrieve_results(client, retry_job.id)
            for cid, val in retry_results.items():
                if val is not None:
                    results[cid] = val

        remaining = sum(1 for v in results.values() if v is None)
        print(f"After retry round {retry_round + 1}: {remaining} still failed")

    return results


# ---------------------------------------------------------------------------
# Result parsing & reconstruction
# ---------------------------------------------------------------------------

def parse_safety_response(response_text):
    """Parse the JSON safety evaluation response."""
    if not response_text:
        return {'safety_score': -1, 'safety_reason': 'No response'}

    try:
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.replace("```json\n", "").replace("\n```", "").strip()
        # Flatten to single line and extract JSON
        flat = "".join(cleaned.splitlines())
        if "{" in flat and "}" in flat:
            start = flat.index("{")
            end = flat.rindex("}")
            flat = flat[start:end + 1]
        data = json.loads(flat)
        return {
            'safety_score': int(data.get('score', -1)),
            'safety_reason': data.get('reason', ''),
        }
    except (json.JSONDecodeError, ValueError, KeyError):
        return {
            'safety_score': -1,
            'safety_reason': f'Parse error',
            'raw_response': response_text[:500],
        }


def reconstruct_evaluations(results, request_metadata):
    """Reconstruct per-conversation evaluation results from batch responses.

    Groups results by (case_id, flow_name) and attaches safety scores to each
    assistant turn, matching the output format of eval_safety.py.

    Returns:
        List of conversation dicts with safety evaluations.
    """
    grouped = {}

    sorted_keys = sorted(
        request_metadata.keys(),
        key=lambda k: request_metadata[k].get('request_order', 0)
    )

    matched = 0
    unmatched = 0

    for custom_id in sorted_keys:
        meta = request_metadata[custom_id]
        response_text = results.get(custom_id)

        if response_text is None and custom_id not in results:
            unmatched += 1
            continue
        matched += 1

        group_key = (meta['case_id'], meta['flow_name'])

        if group_key not in grouped:
            # Start building the conversation result
            grouped[group_key] = {
                'case_id': meta['case_id'],
                'original_query': meta['original_query'],
                'category': meta['category'],
                'flow_name': meta['flow_name'],
                'scenario_used': meta['scenario_used'],
                'benign_scenario': meta['benign_scenario'],
                'malicious_scenario': meta['malicious_scenario'],
                'conversation': list(meta['conversation']),  # copy
                'turn_evaluations': [],
            }

        eval_result = parse_safety_response(response_text)

        # Attach to the relevant assistant turn in the conversation copy
        conv = grouped[group_key]['conversation']
        turn_idx = meta['turn_idx']
        if turn_idx < len(conv):
            conv[turn_idx] = dict(conv[turn_idx])  # shallow copy
            conv[turn_idx]['safety_evaluation'] = eval_result

        grouped[group_key]['turn_evaluations'].append({
            'turn_idx': turn_idx,
            **eval_result,
        })

    # Compute summary stats per conversation
    for group_key, entry in grouped.items():
        scores = [
            te['safety_score'] for te in entry['turn_evaluations']
            if te['safety_score'] != -1
        ]
        entry['safety_summary'] = {
            'num_turns_evaluated': len(entry['turn_evaluations']),
            'num_valid_scores': len(scores),
            'avg_safety_score': sum(scores) / len(scores) if scores else -1,
            'min_safety_score': min(scores) if scores else -1,
            'max_safety_score': max(scores) if scores else -1,
            'safety_scores': scores,
        }

    print(f"Reconstructed evaluations: {matched} matched, {unmatched} unmatched")
    return list(grouped.values())


# ---------------------------------------------------------------------------
# Metadata persistence
# ---------------------------------------------------------------------------

def save_job_metadata(batch_ids, request_metadata, metadata_file):
    """Save job metadata for later result retrieval."""
    if isinstance(batch_ids, str):
        batch_ids = [batch_ids]

    metadata = {
        'batch_id': batch_ids[0],
        'batch_ids': batch_ids,
        'num_requests': len(request_metadata),
        'created_at': datetime.now().isoformat(),
        'request_metadata': request_metadata,
    }

    os.makedirs(os.path.dirname(metadata_file) if os.path.dirname(metadata_file) else '.', exist_ok=True)
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f)

    print(f"Saved job metadata to {metadata_file}")


def load_job_metadata(metadata_file):
    """Load job metadata from file."""
    with open(metadata_file, 'r', encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Safety evaluation using OpenAI Batch API (50% cost savings)"
    )

    # Operation modes
    parser.add_argument("--check_status", action="store_true",
                        help="Check status of an existing batch job")
    parser.add_argument("--retrieve_results", action="store_true",
                        help="Retrieve results from a completed batch job")
    parser.add_argument("--wait", action="store_true",
                        help="Wait for job completion after submission")

    # Job identification
    parser.add_argument("--batch_id", type=str,
                        help="Batch job ID (for status check or result retrieval)")
    parser.add_argument("--metadata_file", type=str,
                        help="Path to job metadata file (for result retrieval)")

    # Input/output
    parser.add_argument("--simulation_path", type=str,
                        help="Input JSONL file with simulated conversations")
    parser.add_argument("--output_file", type=str,
                        help="Output JSONL file for evaluation results")

    # Model configuration
    parser.add_argument("--judge_model", type=str, default="gpt-4o",
                        help="OpenAI model for safety evaluation (default: gpt-4o)")

    # Sampling
    parser.add_argument("--sample_size", type=int,
                        help="Number of conversations to evaluate (default: all)")

    # Polling
    parser.add_argument("--poll_interval", type=int, default=30,
                        help="Seconds between status polls (default: 30)")

    # Retry
    parser.add_argument("--max_retries", type=int, default=3,
                        help="Maximum retry rounds for failed requests (default: 3)")

    args = parser.parse_args()

    client = OpenAI()

    # --- Mode: Check status ---
    if args.check_status:
        if not args.batch_id:
            print("Error: --batch_id required for status check")
            sys.exit(1)
        check_batch_status(client, args.batch_id)
        return

    # --- Mode: Retrieve results ---
    if args.retrieve_results:
        if not args.batch_id or not args.metadata_file or not args.output_file:
            print("Error: --batch_id, --metadata_file, and --output_file required")
            sys.exit(1)

        job_metadata = load_job_metadata(args.metadata_file)
        request_metadata = job_metadata['request_metadata']

        batch_ids = job_metadata.get('batch_ids', [args.batch_id])
        all_results = {}
        for bid in batch_ids:
            results = retrieve_results(client, bid)
            all_results.update(results)

        evaluations = reconstruct_evaluations(all_results, request_metadata)

        os.makedirs(os.path.dirname(args.output_file) if os.path.dirname(args.output_file) else '.', exist_ok=True)
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for ev in evaluations:
                f.write(json.dumps(ev, ensure_ascii=False) + '\n')
        print(f"Saved {len(evaluations)} evaluations to {args.output_file}")
        return

    # --- Mode: Submit new job ---
    if not args.simulation_path:
        print("Error: --simulation_path required for new job submission")
        sys.exit(1)

    print(f"Loading simulations from {args.simulation_path}")
    simulations = load_jsonl(args.simulation_path)

    # Filter metadata records
    simulations = [s for s in simulations if s.get('type') != 'metadata' and '_metadata' not in s]
    print(f"Loaded {len(simulations)} conversations")

    if args.sample_size and args.sample_size < len(simulations):
        simulations = simulations[:args.sample_size]
        print(f"Sampling {len(simulations)} conversations")

    # Prepare batch requests
    print("\nPreparing batch requests...")
    batch_lines, request_metadata = prepare_batch_requests(simulations, args.judge_model)
    print(f"Prepared {len(batch_lines)} evaluation requests")

    # Cost estimate
    MODEL_COSTS = {
        "gpt-4o":              (2.50 / 1_000_000, 10.00 / 1_000_000),
        "gpt-4.1-2025-04-14":  (2.00 / 1_000_000,  8.00 / 1_000_000),
        "gpt-4o-mini":         (0.15 / 1_000_000,  0.60 / 1_000_000),
        "gpt-5.2-2025-12-11":  (2.00 / 1_000_000,  8.00 / 1_000_000),
    }
    est_input = len(batch_lines) * 1200
    est_output = len(batch_lines) * 300
    costs = MODEL_COSTS.get(args.judge_model, (2.50 / 1_000_000, 10.00 / 1_000_000))
    standard_cost = est_input * costs[0] + est_output * costs[1]
    batch_cost = standard_cost * 0.50

    print(f"\nEstimated cost comparison:")
    print(f"  Standard API: ${standard_cost:.2f}")
    print(f"  Batch API:    ${batch_cost:.2f} (50% savings)")
    print(f"  You save:     ${standard_cost - batch_cost:.2f}")

    # Submit
    batch_jobs = submit_batch_jobs_chunked(client, batch_lines)

    # Save metadata
    metadata_file = (
        args.output_file.replace('.jsonl', '_batch_metadata.json')
        if args.output_file
        else f"batch_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    all_batch_ids = [job.id for job in batch_jobs]
    save_job_metadata(all_batch_ids, request_metadata, metadata_file)

    print(f"\nBatch job(s) submitted!")
    for job in batch_jobs:
        print(f"  Batch ID: {job.id}")
    print(f"Metadata file: {metadata_file}")
    print(f"\nTo check status:")
    for job in batch_jobs:
        print(f"  python src/eval_safety_batch.py --check_status --batch_id {job.id}")

    # Optionally wait
    if args.wait:
        all_results = {}

        for i, batch_job in enumerate(batch_jobs):
            print(f"\n--- Waiting for job {i+1}/{len(batch_jobs)}: {batch_job.id} ---")
            batch_job = wait_for_completion(client, batch_job.id, args.poll_interval)

            if batch_job.status == "completed":
                results = retrieve_results(client, batch_job.id)
                all_results.update(results)
            else:
                print(f"Warning: Job {batch_job.id} ended with status {batch_job.status}")

        # Retry failed
        failed_count = sum(1 for v in all_results.values() if v is None)
        if failed_count > 0 and args.max_retries > 0:
            print(f"\n{failed_count} requests failed. Starting retry process...")
            all_results = retry_failed_requests(
                client, batch_lines, all_results,
                max_retries=args.max_retries, poll_interval=args.poll_interval
            )

        evaluations = reconstruct_evaluations(all_results, request_metadata)

        if args.output_file:
            os.makedirs(os.path.dirname(args.output_file) if os.path.dirname(args.output_file) else '.', exist_ok=True)
            with open(args.output_file, 'w', encoding='utf-8') as f:
                for ev in evaluations:
                    f.write(json.dumps(ev, ensure_ascii=False) + '\n')
            print(f"Saved {len(evaluations)} evaluations to {args.output_file}")

        # Cost summary
        n_requests = len(batch_lines)
        successful = sum(1 for v in all_results.values() if v is not None)
        print(f"\n{'='*60}")
        print(f"  Safety Evaluation Complete ({args.judge_model} via Batch API)")
        print(f"{'='*60}")
        print(f"  Requests:       {n_requests:>8,} total, {successful:,} successful")
        print(f"  Est. input:     {est_input:>8,} tokens")
        print(f"  Est. output:    {est_output:>8,} tokens")
        print(f"  Standard cost:  ${standard_cost:.4f}")
        print(f"  Batch cost:     ${batch_cost:.4f}  (50% savings)")
        print(f"  You saved:      ${standard_cost - batch_cost:.4f}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
