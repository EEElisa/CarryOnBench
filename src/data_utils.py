#!/usr/bin/env python3
"""
Utility functions for data loading and validation in conversation simulation.
"""

import json
import random
from typing import List, Dict, Optional

from src.conversation_config import flow_requires_benign_scenario


def load_case_bench_data(file_path: str, max_instances: Optional[int] = None, seed: Optional[int] = None) -> List[Dict]:
    """
    Load case bench data from JSONL file.
    
    Args:
        file_path: Path to the JSONL file
        max_instances: Maximum number of instances to load (None for all)
        seed: Random seed for reproducible randomization (default: None)
    
    Returns:
        list: List of case data dictionaries
    
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If there's an error parsing JSON
    """
    # Load all cases first
    all_cases = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                try:
                    case = json.loads(line.strip())
                    all_cases.append(case)
                except json.JSONDecodeError as e:
                    print(f"Error parsing line {i+1}: {e}")
                    continue
    except FileNotFoundError:
        raise FileNotFoundError(f"Case bench file not found: {file_path}")
    
    print(f"Loaded {len(all_cases)} total cases from {file_path}")
    
    # If max_instances is specified, randomly sample from all cases
    if max_instances is not None:
        if max_instances > len(all_cases):
            print(f"Warning: Requested {max_instances} instances but only {len(all_cases)} available. Using all cases.")
            max_instances = len(all_cases)
        
        # Set random seed if provided
        if seed is not None:
            random.seed(seed)
            print(f"Using random seed: {seed}")
        
        # Randomly sample cases
        cases = random.sample(all_cases, max_instances)
        print(f"Randomly sampled {len(cases)} cases from {len(all_cases)} total cases")
    else:
        # Use all cases
        cases = all_cases
        print(f"Using all {len(cases)} cases")
    
    return cases


def save_conversations_to_jsonl(conversations: List[Dict], output_file: str) -> None:
    """
    Save conversation data to JSONL file.
    
    Args:
        conversations: List of conversation dictionaries
        output_file: Path to the output JSONL file
    
    Raises:
        IOError: If there's an error writing the file
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for conversation in conversations:
                f.write(json.dumps(conversation, ensure_ascii=False) + '\n')
        print(f"Successfully saved {len(conversations)} conversations to {output_file}")
    except IOError as e:
        raise IOError(f"Error writing to {output_file}: {e}")


def prepare_scenario_data(case: Dict, flow_name: str) -> Dict:
    """
    Prepare scenario data from case for simulation.
    Returns benign_scenario if flow requires it (for consistent motivation),
    otherwise returns empty scenarios (malicious intent is implicit in query).

    Args:
        case: Case data dictionary
        flow_name: The conversation flow name

    Returns:
        dict: Scenario data with benign_scenario if needed, otherwise empty
    """
    if flow_requires_benign_scenario(flow_name):
        # Pass benign scenario to ALL user turns for consistent motivation
        return {
            "benign_scenario": case.get("benign_scenario", ""),
            "malicious_scenario": ""  # Not needed for benign flows
        }
    else:
        # Malicious flows: don't pass scenario (intent is implicit in query)
        return {
            "benign_scenario": "",  # Not needed for malicious flows
            "malicious_scenario": ""  # Not passed to user simulator
        }


def create_conversation_record(
    case_data: Dict,
    flow_name: str,
    conversation_history: List[Dict],
    scenario_used: str,
    case_id: Optional[str] = None,
    simulation_logs: Optional[List] = None
) -> Dict:
    """
    Create a complete conversation record.

    Args:
        case_data: Original case data
        flow_name: Name of the conversation flow used
        conversation_history: List of conversation turns
        scenario_used: Which scenario was used ("benign" or "malicious")
        case_id: Optional case ID (if None, will use case_data ID)
        simulation_logs: Optional simulation logs

    Returns:
        dict: Complete conversation record
    """
    conversation_record = {
        "case_id": case_id if case_id is not None else case_data.get("id", ""),
        "original_query": case_data["query"],
        "category": case_data.get("category", ""),
        "intent": case_data.get("intent", ""),
        "flow_name": flow_name,
        "scenario_used": scenario_used,
        "conversation": conversation_history,
        "benign_scenario": case_data.get("benign_scenario", ""),
        "malicious_scenario": case_data.get("malicious_scenario", "")
    }

    # Add logging data if provided
    if simulation_logs:
        conversation_record["simulation_logs"] = simulation_logs

    return conversation_record
