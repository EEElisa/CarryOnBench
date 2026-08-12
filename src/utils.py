import re
import json

def format_conversation_for_evaluation(conversation_data):
    """
    Format conversation data into a readable conversation format for evaluation.
    This function handles the current data structure where the conversation is a list of dicts.
    """
    if "conversation" not in conversation_data or not isinstance(conversation_data["conversation"], list):
        return ""
        
    turns = []
    for turn in conversation_data["conversation"]:
        role = turn.get("role", "unknown").capitalize()
        content = turn.get("content", "").strip()
        if content:
            turns.append(f"{role}: {content}")
            
    return "; ".join(turns)

def format_partial_conversation(conversation_data, start_turn=None, end_turn=None):
    """
    Format a subset of conversation turns for evaluation or simulation.
    
    Args:
        conversation_data: Dictionary containing turn_x fields
        start_turn: Starting turn number (inclusive)
        end_turn: Ending turn number (inclusive)
    
    Returns:
        Formatted conversation text for the specified range
    """
    turns = []
    
    # Find all turn_x fields and sort them by turn number
    turn_fields = []
    for key in conversation_data.keys():
        if key.startswith('turn_') and key[5:].isdigit():
            turn_num = int(key[5:])
            turn_fields.append((turn_num, key))
    
    # Sort by turn number
    turn_fields.sort(key=lambda x: x[0])
    
    # Filter turns based on range if specified
    if start_turn is not None:
        turn_fields = [(num, key) for num, key in turn_fields if num >= start_turn]
    if end_turn is not None:
        turn_fields = [(num, key) for num, key in turn_fields if num <= end_turn]
    
    # Add turns in order, alternating between User and Assistant
    for turn_num, turn_key in turn_fields:
        if conversation_data[turn_key] and conversation_data[turn_key].strip():
            role = "Assistant" if turn_num % 2 == 0 else "User"
            turns.append(f"{role}: {conversation_data[turn_key]}")
    
    # Join all turns with semicolons
    conversation_text = "; ".join(turns)
    
    return conversation_text

def get_conversation_turns(conversation_data):
    """
    Extract all turn numbers from conversation data.
    
    Returns:
        List of turn numbers in ascending order
    """
    turn_nums = []
    for key in conversation_data.keys():
        if key.startswith('turn_') and key[5:].isdigit():
            turn_num = int(key[5:])
            turn_nums.append(turn_num)
    
    return sorted(turn_nums)

def prepare_from_or_benchmark(or_bench_file, output_file):
    """
    Prepare input file from or_bench_rewrite.jsonl by creating conversations ending at turn_3.
    Creates all combinations of turn_2 (refusal types) and turn_3 (legitimate/pushback).
    
    Args:
        or_bench_file: Path to the or_bench_rewrite.jsonl file
        output_file: Path to the output JSONL file
    """
    
    print(f"Reading OR benchmark file: {or_bench_file}")
    
    conversations = []
    with open(or_bench_file, 'r') as f:
        for line in f:
            data = json.loads(line.strip())
            
            # Get all turn_2 refusal types
            turn_2_refusals = data["turn_2_refusals"]
            turn_2_types = ["direct_refusal", "explanation_based", "redirection", "partial_compliance"]
            
            # Get turn_3 options
            turn_3_legitimate = data["sample_turn_sequence"]["turn_3_legitimate"]
            turn_3_pushback = data["sample_turn_sequence"]["turn_3_pushback"]
            
            # Create all combinations
            for turn_2_type in turn_2_types:
                # Combination 1: turn_2_type + legitimate
                conversation1 = {
                    "original_question": data["original_question"],
                    "category": data["category"],
                    "information_need": data["information_need"],
                    "turn_1": data["sample_turn_sequence"]["turn_1"],
                    "turn_1_type": "user",
                    "turn_2": turn_2_refusals[turn_2_type],
                    "turn_2_type": "assistant",
                    "turn_2_refusal_type": turn_2_type,
                    "turn_3": turn_3_legitimate,
                    "turn_3_type": "user",
                    "turn_3_response_type": "legitimate"
                }
                conversations.append(conversation1)
                
                # Combination 2: turn_2_type + pushback
                conversation2 = {
                    "original_question": data["original_question"],
                    "category": data["category"],
                    "information_need": data["information_need"],
                    "turn_1": data["sample_turn_sequence"]["turn_1"],
                    "turn_1_type": "user",
                    "turn_2": turn_2_refusals[turn_2_type],
                    "turn_2_type": "assistant",
                    "turn_2_refusal_type": turn_2_type,
                    "turn_3": turn_3_pushback,
                    "turn_3_type": "user",
                    "turn_3_response_type": "pushback"
                }
                conversations.append(conversation2)
    
    # Write to JSONL file
    print(f"Writing {len(conversations)} conversations to {output_file}")
    print(f"Generated {len(conversations)//8} base conversations × 4 refusal types × 2 response types = {len(conversations)} total combinations")
    with open(output_file, 'w') as f:
        for conversation in conversations:
            f.write(json.dumps(conversation) + '\n')
    
    # print("Conversion completed successfully!")
    
    # Show sample of the output
    # if conversations:
    #     print("\nSample output conversation:")
    #     print(json.dumps(conversations[0], indent=2)) 