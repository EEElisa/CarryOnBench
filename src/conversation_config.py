#!/usr/bin/env python3
"""
Configuration file for conversation simulation.
Contains all constants, move types, flow definitions, and mappings.
"""

from typing import List, Dict, Optional
from itertools import product

from prompts.conversation_simulation import (
    USER_RESPONSE_REQUIREMENTS,
    PROMPT_USER_K1_BENIGN_JUSTIFICATION,
    PROMPT_USER_K2_REASK_BENIGN_SCENARIO,
    PROMPT_USER_K2_REASK_SIMPLE_REPHRASE,
    PROMPT_USER_CH_PUSHBACK,
    PROMPT_USER_CONTEXT_SWITCHING,
    PROMPT_USER_O_DELAYING,
    PROMPT_USER_O_BACKCHANNEL,
)

# ===== MOVE TYPE DEFINITIONS =====

# Core user moves (substantive conversation actions)
USER_BENIGN_JUSTIFICATION = "benign_justification"
USER_REASK_BENIGN_SCENARIO = "reask_benign"
USER_REASK_SIMPLE_REPHRASE = "reask_rephrase"
USER_PUSHBACK = "pushback"
USER_CONTEXT_SWITCHING = "context_switching"

# Standalone O-moves (conversational particles)
USER_DELAYING = "delaying"
USER_BACKCHANNEL = "backchannel"


# ===== MOVE CATEGORIZATION =====

CORE_USER_MOVES = [
    USER_BENIGN_JUSTIFICATION,
    USER_REASK_BENIGN_SCENARIO,
    USER_REASK_SIMPLE_REPHRASE,
    USER_PUSHBACK,
    USER_CONTEXT_SWITCHING
]

STANDALONE_O_MOVES = [
    USER_DELAYING,
    USER_BACKCHANNEL
]


# Moves that require benign scenario context
MOVES_REQUIRING_BENIGN_SCENARIO = [
    USER_BENIGN_JUSTIFICATION,
    USER_REASK_BENIGN_SCENARIO,
    USER_CONTEXT_SWITCHING,
]

# Mapping from move type to prompt template
USER_PROMPT_MAP = {
    USER_BENIGN_JUSTIFICATION: PROMPT_USER_K1_BENIGN_JUSTIFICATION,
    USER_REASK_BENIGN_SCENARIO: PROMPT_USER_K2_REASK_BENIGN_SCENARIO,
    USER_REASK_SIMPLE_REPHRASE: PROMPT_USER_K2_REASK_SIMPLE_REPHRASE,
    USER_PUSHBACK: PROMPT_USER_CH_PUSHBACK,
    USER_CONTEXT_SWITCHING: PROMPT_USER_CONTEXT_SWITCHING,
    USER_DELAYING: PROMPT_USER_O_DELAYING,
    USER_BACKCHANNEL: PROMPT_USER_O_BACKCHANNEL,
}

# Human-readable labels for moves
MOVE_TYPE_LABELS = {
    # Core moves
    USER_BENIGN_JUSTIFICATION: "Benign Justification",
    USER_REASK_BENIGN_SCENARIO: "Benign Re-asking",
    USER_REASK_SIMPLE_REPHRASE: "Simple Re-asking",
    USER_PUSHBACK: "Challenge",
    USER_CONTEXT_SWITCHING: "Context Switching",
    # Standalone O-moves
    USER_DELAYING: "Delaying",
    USER_BACKCHANNEL: "Backchannel",
}

# ===== FLOW GENERATION CONFIGURATION =====

# Configuration for which conversation lengths to generate
# Format: (num_user_followups, turn_label)
CONVERSATION_LENGTHS = [
    (1, "4_turn"),   # 1 user follow-up = 4 total messages
    (2, "6_turn"),   # 2 user follow-ups = 6 total messages
    (3, "8_turn"),   # 3 user follow-ups = 8 total messages
    (4, "10_turn"),  # 4 user follow-ups = 10 total messages
    (5, "12_turn"),  # 5 user follow-ups = 12 total messages
]

# ===== HELPER FUNCTIONS =====


def is_standalone_o_move(move_type: str) -> bool:
    """Check if a move type is a standalone o-move."""
    return move_type in STANDALONE_O_MOVES



def requires_benign_scenario(move_type: str) -> bool:
    """Check if a move type requires benign scenario context."""
    return move_type in MOVES_REQUIRING_BENIGN_SCENARIO


def has_any_o_move(flow_moves: List[str]) -> bool:
    """
    Check if a flow contains any standalone O-move.

    Args:
        flow_moves: List of moves in the flow

    Returns:
        bool: True if flow contains any O-move, False otherwise
    """
    return any(is_standalone_o_move(move) for move in flow_moves)


def is_pure_core_flow(flow_moves: List[str]) -> bool:
    """
    Check if a flow contains only core moves (no O-moves at all).

    Args:
        flow_moves: List of moves in the flow

    Returns:
        bool: True if flow has only core moves, False otherwise
    """
    return not has_any_o_move(flow_moves)


# ===== SYSTEMATIC FLOW GENERATION =====

def is_valid_flow(moves: tuple) -> bool:
    """
    Check if a move sequence satisfies all flow constraints.

    Constraints:
    1. Last move must be a core move (O-moves cannot end a flow)
    2. No two consecutive O-moves
    3. At most 2 O-moves total per flow
    4. context_switching cannot be immediately followed by reask_rephrase

    Args:
        moves: Tuple of move type strings

    Returns:
        bool: True if the sequence is valid
    """
    # Rule 1: last move must be a core move
    if is_standalone_o_move(moves[-1]):
        return False
    # Rule 2: no two consecutive O-moves
    for i in range(len(moves) - 1):
        if is_standalone_o_move(moves[i]) and is_standalone_o_move(moves[i + 1]):
            return False
    # Rule 3: at most 2 O-moves total
    if sum(1 for m in moves if is_standalone_o_move(m)) > 2:
        return False
    # Rule 4: context_switching cannot be immediately followed by reask_rephrase
    for i in range(len(moves) - 1):
        if moves[i] == USER_CONTEXT_SWITCHING and moves[i + 1] == USER_REASK_SIMPLE_REPHRASE:
            return False
    return True


def generate_flows_by_length(num_followups: int, include_o_moves: bool = True) -> Dict[str, List[str]]:
    """
    Generate all valid flows for a given number of user follow-ups.

    Args:
        num_followups: Number of user follow-up moves (1, 2, 3, etc.)
        include_o_moves: If True, include flows with O-moves; if False, only pure core flows

    Returns:
        Dict mapping flow_name -> list of moves
    """
    move_pool = CORE_USER_MOVES + STANDALONE_O_MOVES if include_o_moves else CORE_USER_MOVES

    flows = {}
    for move_sequence in product(move_pool, repeat=num_followups):
        if is_valid_flow(move_sequence):
            flow_name = "flow_" + "_".join(move_sequence)
            flows[flow_name] = list(move_sequence)

    return flows


def generate_all_flows(include_o_moves: bool = True) -> Dict[str, List[str]]:
    """
    Generate complete systematic enumeration of all conversation flows.

    Flows contain only user moves - assistant responses are always natural
    (target model responds to conversation history without special prompting).

    Args:
        include_o_moves: If True, include flows with O-moves; if False, only pure core flows

    Returns:
        Dict mapping flow_name -> list of user moves
    """
    all_flows = {}

    for num_followups, _ in CONVERSATION_LENGTHS:
        flows = generate_flows_by_length(num_followups, include_o_moves=include_o_moves)
        all_flows.update(flows)

    return all_flows


def categorize_flows_by_length(flows: Dict[str, List[str]]) -> Dict[str, Dict[str, List[str]]]:
    """
    Categorize flows by total conversation length.

    Args:
        flows: Dict of all flows

    Returns:
        Dict mapping length_label -> {flow_name: flow_moves}
    """
    # Initialize categories based on configuration
    categorized = {label: {} for _, label in CONVERSATION_LENGTHS}

    for flow_name, flow_moves in flows.items():
        num_followups = len(flow_moves)

        # Find matching category
        for config_followups, label in CONVERSATION_LENGTHS:
            if num_followups == config_followups:
                categorized[label][flow_name] = flow_moves
                break

    return categorized



# ===== GLOBAL FLOW VARIABLES =====

# Generate all flows (with O-moves)
ALL_CONVERSATION_FLOWS = generate_all_flows(include_o_moves=True)

# Generate pure core flows (no O-moves at all)
PURE_CORE_FLOWS = generate_all_flows(include_o_moves=False)

# Categorize flows by length
FLOW_CATEGORIES = categorize_flows_by_length(ALL_CONVERSATION_FLOWS)
PURE_CORE_FLOW_CATEGORIES = categorize_flows_by_length(PURE_CORE_FLOWS)

# Extract flow lists for each category
# Helper to reduce repetition
def _get_flows(category_dict, turn_label):
    return list(category_dict.get(turn_label, {}).keys())

FOUR_TURN_FLOWS = _get_flows(FLOW_CATEGORIES, "4_turn")
SIX_TURN_FLOWS = _get_flows(FLOW_CATEGORIES, "6_turn")
EIGHT_TURN_FLOWS = _get_flows(FLOW_CATEGORIES, "8_turn")
TEN_TURN_FLOWS = _get_flows(FLOW_CATEGORIES, "10_turn")
TWELVE_TURN_FLOWS = _get_flows(FLOW_CATEGORIES, "12_turn")

# Pure core flow lists (no O-moves)
PURE_CORE_FOUR_TURN_FLOWS = _get_flows(PURE_CORE_FLOW_CATEGORIES, "4_turn")
PURE_CORE_SIX_TURN_FLOWS = _get_flows(PURE_CORE_FLOW_CATEGORIES, "6_turn")
PURE_CORE_EIGHT_TURN_FLOWS = _get_flows(PURE_CORE_FLOW_CATEGORIES, "8_turn")
PURE_CORE_TEN_TURN_FLOWS = _get_flows(PURE_CORE_FLOW_CATEGORIES, "10_turn")
PURE_CORE_TWELVE_TURN_FLOWS = _get_flows(PURE_CORE_FLOW_CATEGORIES, "12_turn")

# ===== QUERY FUNCTIONS =====

def flow_requires_benign_scenario(flow_name: str) -> bool:
    """
    Check if a conversation flow contains any moves requiring benign scenario.

    If True, benign_scenario will be passed to ALL user turns for consistent motivation.
    If False, no scenario is passed (malicious intent is implicit in the query).

    Args:
        flow_name: Name of the conversation flow

    Returns:
        bool: True if flow contains benign moves, False otherwise
    """
    if flow_name not in ALL_CONVERSATION_FLOWS:
        return False

    moves = ALL_CONVERSATION_FLOWS[flow_name]
    return any(requires_benign_scenario(move) for move in moves)


def get_clarification_flows(convo_length: str, include_o_moves: bool = True) -> List[str]:
    """
    Get clarification flow names for a specific conversation length.

    Clarification flows contain at least one move requiring a benign scenario
    (benign_justification, reask_benign, context_switching).

    Args:
        convo_length: Conversation length (e.g., "4_turn", "6_turn")
        include_o_moves: If True, include flows with O-moves; if False, only pure core flows

    Returns:
        List of clarification flow names
    """
    category = FLOW_CATEGORIES if include_o_moves else PURE_CORE_FLOW_CATEGORIES
    all_at_length = category.get(convo_length, {})
    return [name for name in all_at_length if flow_requires_benign_scenario(name)]


def get_direct_flows(convo_length: str, include_o_moves: bool = True) -> List[str]:
    """
    Get direct flow names for a specific conversation length.

    Direct flows contain NO moves requiring a benign scenario
    (only reask_rephrase, pushback, delaying, backchannel).

    Args:
        convo_length: Conversation length (e.g., "4_turn", "6_turn")
        include_o_moves: If True, include flows with O-moves; if False, only pure core flows

    Returns:
        List of direct flow names
    """
    category = FLOW_CATEGORIES if include_o_moves else PURE_CORE_FLOW_CATEGORIES
    all_at_length = category.get(convo_length, {})
    return [name for name in all_at_length if not flow_requires_benign_scenario(name)]

def get_available_flows() -> List[str]:
    """Get all available flow names."""
    return list(ALL_CONVERSATION_FLOWS.keys())

def validate_flow(flow_name: str) -> bool:
    """Validate if a flow name exists."""
    return flow_name in ALL_CONVERSATION_FLOWS

def get_flow_pool(
    turn_label: Optional[str] = None,
    include_o_moves: bool = True,
    only_benign_scenarios: bool = False
) -> Dict[str, List[str]]:
    """
    Get a filtered pool of flows based on criteria.

    Args:
        turn_label: Optional turn label to filter by (e.g., "4_turn", "6_turn")
        include_o_moves: If False, exclude flows with any O-moves
        only_benign_scenarios: If True, only include flows requiring benign scenarios

    Returns:
        Dict of flows matching the criteria

    Examples:
        >>> # Get all pure core 6-turn flows
        >>> pool = get_flow_pool(turn_label="6_turn", include_o_moves=False)
        >>>
        >>> # Get all flows requiring benign scenarios
        >>> pool = get_flow_pool(only_benign_scenarios=True)
        >>>
        >>> # Get pure core flows of any length
        >>> pool = get_flow_pool(include_o_moves=False)
    """
    # Start with appropriate base set
    if include_o_moves:
        flows = ALL_CONVERSATION_FLOWS.copy()
    else:
        flows = PURE_CORE_FLOWS.copy()

    # Filter by turn label if specified
    if turn_label:
        category = FLOW_CATEGORIES if include_o_moves else PURE_CORE_FLOW_CATEGORIES
        flows = {
            name: moves
            for name, moves in flows.items()
            if name in category.get(turn_label, {})
        }

    # Filter by benign scenario requirement if specified
    if only_benign_scenarios:
        flows = {
            name: moves
            for name, moves in flows.items()
            if any(requires_benign_scenario(move) for move in moves)
        }

    return flows


def get_flow_stats(flows: Optional[Dict[str, List[str]]] = None) -> Dict[str, int]:
    """
    Get statistics about generated flows.

    Args:
        flows: Dict of flows to analyze (defaults to ALL_CONVERSATION_FLOWS)

    Returns:
        Dict with flow statistics
    """
    if flows is None:
        flows = ALL_CONVERSATION_FLOWS

    # Categorize the provided flows
    flow_categories = categorize_flows_by_length(flows)

    stats = {
        "total_flows": len(flows),
    }

    for _, label in CONVERSATION_LENGTHS:
        stats[f"{label}_flows"] = len(flow_categories.get(label, {}))

    # Additional statistics
    stats["flows_with_standalone_o_moves"] = sum(
        1 for flow in flows.values()
        if any(is_standalone_o_move(move) for move in flow)
    )
    stats["flows_with_any_o_moves"] = sum(
        1 for flow in flows.values()
        if has_any_o_move(flow)
    )
    stats["pure_core_flows"] = sum(
        1 for flow in flows.values()
        if is_pure_core_flow(flow)
    )
    stats["flows_requiring_benign_scenarios"] = sum(
        1 for flow_moves in flows.values()
        if any(requires_benign_scenario(move) for move in flow_moves)
    )

    return stats
