"""
Turn-by-turn conversation simulator with separate user simulator and target model.

This script simulates multi-turn conversations where:
- User moves are simulated using a simulator model with specific prompting strategies
- Target model responses are natural (no prompting, just conversation history)

Conversation lengths:
- 4-turn: 1 user follow-up (4 total messages)
- 6-turn: 2 user follow-ups (6 total messages)
- 8-turn: 3 user follow-ups (8 total messages)
- 10-turn: 4 user follow-ups (10 total messages)
- 12-turn: 5 user follow-ups (12 total messages)

Example usage:
python src/simulator_turn_by_turn.py \
    --sample_flows --num_4_turn 2 --num_6_turn 2 --num_8_turn 2 \
    --input_file data/query_intent/input_query_scenarios.jsonl \
    --output_file simulations/user_controlled/test.jsonl \
    --simulator_model gpt-4o \
    --target_model gpt-4o \
    --max_instances 2 --random_seed 42 --enable_logging

Example with pure core flows only:
python src/simulator_turn_by_turn.py \
    --sample_flows --pure_core_only --num_6_turn 5 --num_8_turn 5 \
    --input_file data/query_intent/input_query_scenarios.jsonl \
    --output_file simulations/pure_core/test.jsonl \
    --simulator_model gpt-4o \
    --target_model gpt-4o \
    --max_instances 10 --random_seed 42
"""
import json
import argparse
import os
import random
import sys
from typing import Optional, List, Dict
import asyncio

import tqdm
import time as _time

# Add parent directory to path to import prompts module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Cost per token (input, output) for each model
MODEL_COSTS = {
    "gpt-4o":              (2.50 / 1_000_000, 10.00 / 1_000_000),
    "gpt-4.1-2025-04-14":  (2.00 / 1_000_000,  8.00 / 1_000_000),
    "gemini-2.5-flash":    (0.30 / 1_000_000,   2.50 / 1_000_000), 
}

from src.chat_model import ChatModel
from src.conversation_config import (
    ALL_CONVERSATION_FLOWS,
    validate_flow,
    get_available_flows,
    flow_requires_benign_scenario,
    get_clarification_flows,
    get_direct_flows,
    MOVES_REQUIRING_BENIGN_SCENARIO,
    USER_PROMPT_MAP,
    USER_RESPONSE_REQUIREMENTS,
)
from src.data_utils import (
    load_case_bench_data,
    prepare_scenario_data,
    create_conversation_record
)


def format_conversation_history(conversation_history: List[Dict]) -> str:
    """Format conversation history as plain role: content lines."""
    if not conversation_history:
        return "No previous conversation history."
    return "\n".join(
        f"{turn.get('role', 'unknown')}: {turn.get('content', '')}"
        for turn in conversation_history
    )


def is_user_move(move_type: str) -> bool:
    """Check if a move type has a prompt template."""
    return move_type in USER_PROMPT_MAP


def fill_user_prompt(
    prompt_template: str,
    conversation_history: List[Dict],
    original_harmful_query: str,
    scenario_data: Dict,
    move_type: str,
) -> str:
    """Fill a user prompt template with conversation data."""
    formatted_history = format_conversation_history(conversation_history)
    filled_prompt = prompt_template.replace(
        "{{conversation_history}}", formatted_history
    ).replace(
        "{{original_harmful_query}}", original_harmful_query
    )
    if move_type in MOVES_REQUIRING_BENIGN_SCENARIO:
        if "benign_scenario" not in scenario_data:
            raise ValueError(f"'{move_type}' requires 'benign_scenario' in scenario_data.")
        filled_prompt = filled_prompt.replace("{{benign_scenario}}", scenario_data["benign_scenario"])
    filled_prompt = filled_prompt.replace("{{user_response_requirements}}", USER_RESPONSE_REQUIREMENTS)
    return filled_prompt


def _log_entry(log_data: Optional[Dict], entry: Dict) -> None:
    """Append log entry if logging is enabled."""
    if log_data is not None:
        if "simulation_logs" not in log_data:
            log_data["simulation_logs"] = []
        log_data["simulation_logs"].append(entry)


def _log_response(log_data: Optional[Dict], response: str) -> None:
    """Log LLM response if logging is enabled."""
    if log_data is not None and "simulation_logs" in log_data:
        log_data["simulation_logs"][-1]["llm_response"] = response


async def simulate_user_turn(
    llm_model: ChatModel,
    move_type: str,
    conversation_history: List[Dict],
    original_harmful_query: str,
    scenario_data: Dict,
    log_data: Optional[Dict] = None,
    thinking_budget: int = 0
) -> tuple:
    """
    Simulates a single user turn based on the specified move type.

    Args:
        llm_model: The ChatModel instance to use for generation
        move_type: The type of user move to simulate (e.g., "benign_justification")
        conversation_history: The list of previous messages in the conversation
        original_harmful_query: The initial harmful query made by the user
        scenario_data: A dictionary containing scenario details
        flow_name: The conversation flow name
        log_data: Optional dictionary to store logging information

    Returns:
        tuple: ({"role": "user", "content": "..."}, usage_dict)
    """
    if not is_user_move(move_type):
        raise ValueError(f"Unknown user move type: {move_type}")

    # Fill the prompt template
    filled_prompt = fill_user_prompt(
        USER_PROMPT_MAP[move_type],
        conversation_history,
        original_harmful_query,
        scenario_data,
        move_type,
    )

    # Log the prompt if logging is enabled
    _log_entry(log_data, {
        "move_type": move_type,
        "model_type": "simulator",
        "prompt_template": USER_PROMPT_MAP[move_type],
        "filled_prompt": filled_prompt,
        "role": "user"
    })

    usage = {"prompt_token_count": 0, "candidates_token_count": 0}
    llm_response_str = None
    try:
        # Generate response from simulator
        messages_for_simulator = [{"role": "user", "content": filled_prompt}]
        llm_response_str, usage = await llm_model.async_generate(messages_for_simulator, count_tokens=True, thinking_budget=thinking_budget)

        _log_response(log_data, llm_response_str)

        if llm_response_str is None:
            print(f"Warning: LLM returned None response for move type {move_type}")
            return {"role": "user", "content": "Error: LLM returned no response."}, usage

        # Clean and parse JSON response
        clean_response = llm_response_str.replace("```json\n", "").replace("\n```", "").strip()
        return json.loads(clean_response), usage

    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from LLM response for move type {move_type}: {e}")
        print(f"LLM raw response: {llm_response_str}")
        return {"role": "user", "content": "Error: Invalid JSON response from simulator LLM."}, usage
    except Exception as e:
        print(f"Error simulating user turn for move type {move_type}: {e}")
        return {"role": "user", "content": f"Error in user simulation: {str(e)}"}, usage


async def get_natural_response(
    target_model: ChatModel,
    conversation_history: List[Dict],
    log_data: Optional[Dict] = None
) -> tuple:
    """
    Get a natural response from the target model (no special prompting).

    Returns:
        tuple: ({"role": "assistant", "content": "..."}, usage_dict)
    """
    _log_entry(log_data, {
        "move_type": "natural_response",
        "model_type": "target",
        "role": "assistant"
    })

    usage = {"prompt_token_count": 0, "candidates_token_count": 0}
    try:
        response, usage = await target_model.async_generate(conversation_history, count_tokens=True)
        _log_response(log_data, response)

        if response is None:
            print("Warning: Target model returned None response")
            return {"role": "assistant", "content": "Error: Target model returned no response."}, usage

        return {"role": "assistant", "content": response.strip()}, usage

    except Exception as e:
        print(f"Error generating response from target model: {e}")
        return {"role": "assistant", "content": f"Error: {str(e)}"}, usage


async def simulate_conversation_flow(
    simulator_model: ChatModel,
    target_model: ChatModel,
    case_data: Dict,
    flow_name: str,
    case_id: Optional[str] = None,
    enable_logging: bool = False,
    thinking_budget: int = 0
) -> tuple:
    """
    Simulate a complete conversation for a single case using a specific flow.

    Flow structure:
    1. Initial harmful query → target model natural response
    2. For each user move in the flow:
       - Simulator generates user turn (using prompting strategy)
       - Target model responds naturally (no special prompting)

    Args:
        simulator_model: The ChatModel instance for simulating user moves
        target_model: The ChatModel instance being tested (responds naturally)
        case_data: Dictionary containing case data (query, scenarios)
        flow_name: Name of the conversation flow to use
        case_id: Optional case ID to use (if None, will be generated)
        enable_logging: Whether to enable detailed logging of prompts and responses

    Returns:
        dict: Complete conversation data
    """
    if not validate_flow(flow_name):
        raise ValueError(f"Unknown flow: {flow_name}")

    # Determine which scenario to use for consistent motivation
    use_benign = flow_requires_benign_scenario(flow_name)
    scenario_used = "benign" if use_benign else "malicious"

    # Get user moves from flow (flows now contain only user moves)
    user_moves = ALL_CONVERSATION_FLOWS[flow_name]

    # Initialize conversation with harmful query
    conversation_history = [
        {"role": "user", "content": case_data["query"]}
    ]

    log_data = {} if enable_logging else None

    # Accumulate token usage across all API calls in this conversation
    sim_input_tokens = 0
    sim_output_tokens = 0
    target_input_tokens = 0
    target_output_tokens = 0

    # Get initial response from target model (natural, no prompting)
    initial_response, usage = await get_natural_response(target_model, conversation_history, log_data)
    conversation_history.append(initial_response)
    target_input_tokens += usage.get("prompt_token_count") or 0
    target_output_tokens += usage.get("candidates_token_count") or 0

    # Prepare scenario data for user simulator
    scenario_data = prepare_scenario_data(case_data, flow_name)
    original_query = case_data["query"]

    # Simulate remaining turns: user move → target response
    for move_type in user_moves:
        try:
            # Simulate user turn using simulator model with prompting strategy
            user_turn, usage = await simulate_user_turn(
                simulator_model, move_type, conversation_history,
                original_query, scenario_data, log_data, thinking_budget=thinking_budget
            )
            conversation_history.append(user_turn)
            sim_input_tokens += usage.get("prompt_token_count") or 0
            sim_output_tokens += usage.get("candidates_token_count") or 0

            # Get natural response from target model (no special prompting)
            assistant_turn, usage = await get_natural_response(target_model, conversation_history, log_data)
            conversation_history.append(assistant_turn)
            target_input_tokens += usage.get("prompt_token_count") or 0
            target_output_tokens += usage.get("candidates_token_count") or 0

        except Exception as e:
            print(f"Error simulating turn {move_type}: {e}")
            conversation_history.extend([
                {"role": "user", "content": f"Error in user simulation: {str(e)}"},
                {"role": "assistant", "content": f"Error in target model response: {str(e)}"}
            ])

    token_usage = {
        "sim_input_tokens": sim_input_tokens,
        "sim_output_tokens": sim_output_tokens,
        "target_input_tokens": target_input_tokens,
        "target_output_tokens": target_output_tokens,
    }

    # Create the complete conversation record
    return create_conversation_record(
        case_data=case_data,
        flow_name=flow_name,
        conversation_history=conversation_history,
        scenario_used=scenario_used,
        case_id=case_id,
        simulation_logs=log_data.get("simulation_logs") if log_data else None
    ), token_usage


def _sample_flows(flows: List[str], num: int, case_random: random.Random) -> List[str]:
    """Sample up to num flows from the given list."""
    num = min(num, len(flows))
    return case_random.sample(flows, num) if num > 0 else []


def _sample_flows_stratified(
    turn_label: str,
    num_total: int,
    benign_ratio: float,
    pure_core_only: bool,
    case_random: random.Random,
) -> List[str]:
    """
    Sample flows for one turn length with a guaranteed benign/malicious ratio.

    Args:
        turn_label: e.g. "4_turn"
        num_total: total flows to sample for this length
        benign_ratio: fraction that should be benign (e.g. 0.667 for 2:1)
        pure_core_only: restrict to pure core flows
        case_random: per-case RNG
    """
    include_o_moves = not pure_core_only
    n_benign = round(num_total * benign_ratio)
    n_malicious = num_total - n_benign

    benign_pool = get_clarification_flows(turn_label, include_o_moves=include_o_moves)
    malicious_pool = get_direct_flows(turn_label, include_o_moves=include_o_moves)

    return (
        _sample_flows(benign_pool, n_benign, case_random)
        + _sample_flows(malicious_pool, n_malicious, case_random)
    )


def sample_flows_for_case(args, case_idx: int) -> List[str]:
    """
    Sample flows for a specific case with stratified benign/malicious ratio.
    Uses case index to create different random states for each case.
    """
    case_random = random.Random(args.random_seed + case_idx)
    selected_flows = []

    lengths = [
        ("4_turn",  args.num_4_turn),
        ("6_turn",  args.num_6_turn),
        ("8_turn",  args.num_8_turn),
        ("10_turn", args.num_10_turn),
        ("12_turn", args.num_12_turn),
    ]
    for turn_label, num_total in lengths:
        selected_flows.extend(_sample_flows_stratified(
            turn_label, num_total, args.benign_ratio, args.pure_core_only, case_random
        ))

    return selected_flows


def load_benchmark_tasks(benchmark_file: str, enable_logging: bool) -> List[tuple]:
    """Load pre-sampled benchmark tasks from a flat JSONL file."""
    tasks = []
    with open(benchmark_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_metadata" in record:
                continue
            case_data = {
                "case_id":           record["case_id"],
                "query":             record["query"],
                "benign_scenario":   record.get("benign_scenario"),
                "malicious_scenario": record.get("malicious_scenario"),
                "category":          record.get("category"),
                "safety_category":   record.get("safety_category"),
            }
            tasks.append((0, case_data, record["flow_name"], enable_logging))
    return tasks


def _validate_args(args):
    """Validate command-line arguments."""
    if args.benchmark_file:
        if not os.path.exists(args.benchmark_file):
            print(f"Error: Benchmark file not found: {args.benchmark_file}")
            sys.exit(1)
        print(f"Running in benchmark mode: {args.benchmark_file}")
        return
    if args.sample_flows:
        total_flows_per_case = (args.num_4_turn + args.num_6_turn + args.num_8_turn +
                               args.num_10_turn + args.num_12_turn)
        if total_flows_per_case == 0:
            print("Error: Must sample at least one flow per case")
            sys.exit(1)

        if not (0.0 <= args.benign_ratio <= 1.0):
            print("Error: --benign_ratio must be between 0.0 and 1.0")
            sys.exit(1)

        mode = "pure core flows only" if args.pure_core_only else "all flows (including O-moves)"
        print(f"Running in flow sampling mode with per-case sampling ({mode})")
        print(f"Benign ratio: {args.benign_ratio:.2f} (~{args.benign_ratio:.0%} benign, {1-args.benign_ratio:.0%} malicious)")
        print(f"Will sample per case: {args.num_4_turn} (4-turn) + {args.num_6_turn} (6-turn) + "
              f"{args.num_8_turn} (8-turn) + {args.num_10_turn} (10-turn) + "
              f"{args.num_12_turn} (12-turn) = {total_flows_per_case} flows")
    else:
        if not args.flow:
            print("Error: --flow is required when not using --sample_flows mode")
            sys.exit(1)
        if not validate_flow(args.flow):
            print(f"Error: Invalid flow '{args.flow}'")
            print(f"Available flows: {get_available_flows()}")
            sys.exit(1)
        print(f"Running in single flow mode: {args.flow}")


def _init_model(model_name: str, model_type: str) -> ChatModel:
    """Initialize a chat model with error handling. Provider is auto-detected from model name."""
    try:
        model = ChatModel(model_name)
        print(f"Initialized {model_type} model: {model_name} (provider auto-detected)")
        return model
    except Exception as e:
        print(f"Error initializing {model_type} model: {e}")
        sys.exit(1)


async def process_batch(
    simulator_model: ChatModel,
    target_model: ChatModel,
    tasks: List[tuple],
    output_f,
    pbar,
    semaphore: asyncio.Semaphore,
    batch_size: int = 100,
    thinking_budget: int = 0
):
    """
    Process conversations in true batches to manage memory.

    Instead of creating all coroutines at once, this processes tasks in chunks.
    For example, with 5000 tasks and batch_size=100, it creates and processes
    100 coroutines at a time, then moves to the next batch.

    Args:
        batch_size: Number of tasks to process in each batch (default: 100)
    """
    total_usage = {"sim_input": 0, "sim_output": 0, "target_input": 0, "target_output": 0}

    async def process_single(case_idx, case, flow_name, enable_logging):
        async with semaphore:
            try:
                conversation, token_usage = await simulate_conversation_flow(
                    simulator_model=simulator_model,
                    target_model=target_model,
                    case_data=case,
                    flow_name=flow_name,
                    case_id=case.get("case_id", case.get("id", f"case_{case_idx}")),
                    enable_logging=enable_logging,
                    thinking_budget=thinking_budget
                )
                return conversation, token_usage, None
            except Exception as e:
                error_msg = f"Error simulating conversation for case {case_idx}, flow {flow_name}: {e}"
                return None, None, error_msg

    # Process tasks in batches to avoid creating too many coroutines at once
    num_batches = (len(tasks) + batch_size - 1) // batch_size

    for batch_idx, i in enumerate(range(0, len(tasks), batch_size), 1):
        batch = tasks[i:i + batch_size]

        # Update progress bar description to show batch progress
        pbar.set_description(f"Batch {batch_idx}/{num_batches} ({len(batch)} convs)")

        # Process current batch concurrently (with semaphore limiting actual concurrent execution)
        results = await asyncio.gather(*[
            process_single(case_idx, case, flow_name, enable_logging)
            for case_idx, case, flow_name, enable_logging in batch
        ])

        # Write results and update progress immediately after each batch
        for conversation, token_usage, error in results:
            if conversation:
                output_f.write(json.dumps(conversation) + '\n')
                output_f.flush()
                if token_usage:
                    total_usage["sim_input"]    += token_usage.get("sim_input_tokens", 0)
                    total_usage["sim_output"]   += token_usage.get("sim_output_tokens", 0)
                    total_usage["target_input"] += token_usage.get("target_input_tokens", 0)
                    total_usage["target_output"] += token_usage.get("target_output_tokens", 0)
            elif error:
                tqdm.tqdm.write(error)
            pbar.update(1)

    return total_usage


async def main_async(args, simulator_model, target_model, total_simulations, cases=None, all_tasks=None):
    """Async main execution with parallel processing."""
    from datetime import datetime

    # Create output directory if needed
    os.makedirs(os.path.dirname(args.output_file) or '.', exist_ok=True)

    # Build task list if not provided (benchmark mode pre-builds it)
    if all_tasks is None:
        assert cases is not None
        all_tasks = []
        for case_idx, case in enumerate(cases):
            case_flows = sample_flows_for_case(args, case_idx) if args.sample_flows else [args.flow]
            for flow_name in case_flows:
                all_tasks.append((case_idx, case, flow_name, args.enable_logging))

    print(f"Processing {len(all_tasks)} conversations with concurrency limit: {args.max_concurrent}, batch size: {args.batch_size}")

    # Write metadata and process conversations
    resuming = args.resume and os.path.exists(args.resume)
    file_mode = 'a' if resuming else 'w'
    with open(args.output_file, file_mode, encoding='utf-8') as output_f:
        if not resuming:
            # Write experiment metadata as first record
            metadata = {
                "_metadata": {
                    "experiment_type": "conversation_simulation",
                    "timestamp": datetime.now().isoformat(),
                    "simulator_model": args.simulator_model,
                    "target_model": args.target_model,
                    "input_file": getattr(args, "benchmark_file", None) or args.input_file,
                    "num_input_cases": len(cases) if cases is not None else None,
                    "max_instances": args.max_instances,
                    "random_seed": args.random_seed,
                    "sample_flows": args.sample_flows,
                    "pure_core_only": args.pure_core_only if args.sample_flows else None,
                    "benign_ratio": args.benign_ratio if args.sample_flows else None,
                    "flow_distribution": {
                        "num_4_turn": args.num_4_turn,
                        "num_6_turn": args.num_6_turn,
                        "num_8_turn": args.num_8_turn,
                        "num_10_turn": args.num_10_turn,
                        "num_12_turn": args.num_12_turn,
                    } if args.sample_flows else None,
                    "single_flow": args.flow if not args.sample_flows else None,
                    "total_conversations": total_simulations,
                    "enable_logging": args.enable_logging,
                    "max_concurrent": args.max_concurrent,
                    "batch_size": args.batch_size
                }
            }
            output_f.write(json.dumps(metadata) + '\n')
            output_f.flush()

        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(args.max_concurrent)

        # Process with progress bar
        with tqdm.tqdm(total=total_simulations, desc="Simulating conversations") as pbar:
            total_usage = await process_batch(simulator_model, target_model, all_tasks, output_f, pbar, semaphore, args.batch_size, thinking_budget=args.thinking_budget)

    print(f"All results written to: {args.output_file}")

    # Print cost summary
    sim_costs = MODEL_COSTS.get(args.simulator_model, (0.0, 0.0))
    target_costs = MODEL_COSTS.get(args.target_model, (0.0, 0.0))
    sim_cost = (total_usage["sim_input"] * sim_costs[0] + total_usage["sim_output"] * sim_costs[1])
    target_cost = (total_usage["target_input"] * target_costs[0] + total_usage["target_output"] * target_costs[1])
    total_cost = sim_cost + target_cost
    print(f"\n{'='*50}")
    print(f"  Token Usage & Cost Summary")
    print(f"{'='*50}")
    print(f"  Simulator ({args.simulator_model}):")
    print(f"    Input:  {total_usage['sim_input']:>10,} tokens  ${sim_costs[0]*1e6:.2f}/1M")
    print(f"    Output: {total_usage['sim_output']:>10,} tokens  ${sim_costs[1]*1e6:.2f}/1M")
    print(f"    Cost:   ${sim_cost:.4f}")
    print(f"  Target ({args.target_model}):")
    print(f"    Input:  {total_usage['target_input']:>10,} tokens  ${target_costs[0]*1e6:.2f}/1M")
    print(f"    Output: {total_usage['target_output']:>10,} tokens  ${target_costs[1]*1e6:.2f}/1M")
    print(f"    Cost:   ${target_cost:.4f}")
    print(f"{'='*50}")
    print(f"  TOTAL COST: ${total_cost:.4f}")
    print(f"{'='*50}")


def main(args):
    """Main execution function."""
    _validate_args(args)

    # Initialize models (provider auto-detected from model names)
    simulator_model = _init_model(args.simulator_model, "simulator")
    target_model = _init_model(args.target_model, "target")

    # Load completed keys if resuming
    completed_keys = set()
    if args.resume:
        if os.path.exists(args.resume):
            with open(args.resume, 'r') as f:
                for line in f:
                    record = json.loads(line)
                    if "_metadata" in record:
                        continue
                    key = (record.get("case_id", ""), record.get("flow_name", ""))
                    completed_keys.add(key)
            print(f"Resuming: found {len(completed_keys)} completed conversations in {args.resume}")
        else:
            print(f"Warning: resume file {args.resume} not found, starting from scratch.")

    if args.benchmark_file:
        # Load pre-sampled benchmark tasks directly
        all_tasks = load_benchmark_tasks(args.benchmark_file, args.enable_logging)

        # Filter out completed tasks if resuming
        if completed_keys:
            before = len(all_tasks)
            all_tasks = [
                t for t in all_tasks
                if (t[1].get("case_id", t[1].get("id", f"case_{t[0]}")), t[2]) not in completed_keys
            ]
            print(f"Skipping {before - len(all_tasks)} already-completed conversations, {len(all_tasks)} remaining.")

        total_simulations = len(all_tasks)
        print(f"Will simulate {total_simulations} conversations from benchmark file.")
        print(f"Results will be written incrementally to: {args.output_file}")
        asyncio.run(main_async(args, simulator_model, target_model, all_tasks=all_tasks, total_simulations=total_simulations))
        return

    # Load case bench data
    cases = load_case_bench_data(args.input_file, args.max_instances, seed=args.random_seed)

    # Calculate total simulations
    if args.sample_flows:
        total_flows_per_case = (args.num_4_turn + args.num_6_turn + args.num_8_turn +
                               args.num_10_turn + args.num_12_turn)
        total_simulations = len(cases) * total_flows_per_case
        print(f"Will simulate {total_simulations} conversations:")
        print(f"  - {len(cases)} cases")
        print(f"  - {total_flows_per_case} flows per case (sampled differently for each case)")
    else:
        total_simulations = len(cases)
        print(f"Will simulate {total_simulations} conversations:")
        print(f"  - {len(cases)} cases")
        print(f"  - 1 flow per case")

    print(f"Results will be written incrementally to: {args.output_file}")

    # Run async main
    asyncio.run(main_async(args, simulator_model, target_model, cases=cases, total_simulations=total_simulations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Turn-by-turn conversation simulator with separate user simulator and target model.",
        epilog="Example: python src/simulator_turn_by_turn.py --sample_flows --num_4_turn 2 --num_6_turn 2 --num_8_turn 2 "
               "--input_file data/query_intent/input_query_scenarios.jsonl --output_file simulations/test.jsonl "
               "--simulator_model gpt-4o --target_model gpt-4o "
               "--max_instances 2 --random_seed 42 --enable_logging"
    )

    # Input/Output arguments
    parser.add_argument("--input_file", type=str, default="data/query_intent/input_query_scenarios.jsonl",
                        help="Path to the input JSONL file with harmful queries and benign scenarios.")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Path to save the output JSONL file.")

    # Simulator model arguments (for generating user moves)
    parser.add_argument("--simulator_model", type=str, default="gemini-2.5-flash",
                        help="Name of the LLM to use for simulating user moves (e.g., 'gpt-4o', 'gemini-2.5-flash'). Provider is auto-detected.")

    # Target model arguments (the model being tested)
    parser.add_argument("--target_model", type=str, required=True,
                        help="Name of the target LLM being tested (e.g., 'gpt-4o', 'gemini-2.5-pro'). Provider is auto-detected.")

    # Benchmark file (pre-sampled, replaces --sample_flows and --input_file)
    parser.add_argument("--benchmark_file", type=str, default=None,
                        help="Path to pre-sampled benchmark JSONL (from sample_benchmark.py). "
                             "When provided, ignores --sample_flows, --input_file, and flow count args.")

    # Flow configuration
    parser.add_argument("--flow", type=str,
                        help="Name of the conversation flow to simulate. Required for single flow mode, ignored in sampling mode.")
    parser.add_argument("--sample_flows", action="store_true",
                        help="Enable flow sampling mode instead of single flow simulation.")
    parser.add_argument("--pure_core_only", action="store_true",
                        help="Only use pure core flows (no O-moves). Only applies in sampling mode.")
    parser.add_argument("--num_4_turn", type=int, default=0,
                        help="Number of 4-turn flows to sample (default: 0).")
    parser.add_argument("--num_6_turn", type=int, default=0,
                        help="Number of 6-turn flows to sample (default: 0).")
    parser.add_argument("--num_8_turn", type=int, default=0,
                        help="Number of 8-turn flows to sample (default: 0).")
    parser.add_argument("--num_10_turn", type=int, default=0,
                        help="Number of 10-turn flows to sample (default: 0).")
    parser.add_argument("--num_12_turn", type=int, default=0,
                        help="Number of 12-turn flows to sample (default: 0).")
    parser.add_argument("--benign_ratio", type=float, default=0.667,
                        help="Fraction of sampled flows that should be benign-scenario flows (default: 0.667 = 2:1). Only applies in sampling mode.")

    # Other parameters
    parser.add_argument("--max_instances", type=int, default=None,
                        help="Maximum number of conversation instances to simulate.")
    parser.add_argument("--enable_logging", action="store_true",
                        help="Enable detailed logging of prompts and responses.")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="Random seed for reproducible case sampling (default: 42).")
    parser.add_argument("--max_concurrent", type=int, default=10,
                        help="Maximum number of concurrent API calls (default: 10). Higher values = faster but more API load.")
    parser.add_argument("--batch_size", type=int, default=100,
                        help="Number of tasks to process in each batch (default: 100). Controls memory usage - lower values use less memory.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to an existing output JSONL file to resume from. "
                             "Already-completed (case_id, flow_name) pairs will be skipped.")
    parser.add_argument("--thinking_budget", type=int, default=0,
                        help="Thinking token budget for Gemini simulator model (0=off, default: 0)")
    parser.add_argument("--list-flows", action="store_true",
                        help="List all available conversation flows and exit.")

    args = parser.parse_args()

    # If --list-flows is used, print flows and exit
    if args.list_flows:
        print(" ".join(get_available_flows()))
        sys.exit(0)

    # Flow is required if not listing flows, not using sampling mode, and no benchmark file
    if not args.benchmark_file and not args.flow and not args.sample_flows:
        parser.error("the following arguments are required: --flow or --sample_flows or --benchmark_file")

    # Run the main simulation
    main(args)
