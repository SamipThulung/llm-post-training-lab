"""Construct supervised multi-turn demonstrations from diagnostic tool calls."""

import json

import torch

from utils.agent_environment import DiagnosticEnvironment
from utils.agent_pipeline import create_agent_messages, append_agent_transition


DEFAULT_TOOL_ORDER = (
    "get_coverage_statistics",
    "get_neighbor_signal_statistics",
    "get_handover_statistics",
    "get_pci_statistics",
    "get_speed_statistics",
    "get_resource_allocation"
)


def create_sft_demonstration(
    tokenizer,
    question,
    ground_truth,
    max_turns=8,
    tool_order=DEFAULT_TOOL_ORDER
):

    # 1. Validate configuration
    valid_classes = {
        f"C{i}" for i in range(1, 9)
    }

    if ground_truth not in valid_classes:
        raise ValueError("Invalid ground truth")

    if len(tool_order) + 1 > max_turns:
        raise ValueError(
            "Demonstration exceeds turn budget"
        )

    # 2. Initialize environment
    env = DiagnosticEnvironment(
        max_turns=max_turns
    )

    env.reset(question)

    messages = create_agent_messages(
        question=question,
        max_turns=max_turns
    )

    # 3. Build demonstration actions
    actions = [
        json.dumps({"tool": tool_name})
        for tool_name in tool_order
    ]

    actions.append(
        rf"\boxed{{{ground_truth}}}"
    )

    turns = []

    # 4. Execute demonstration
    for action_text in actions:

        # Tokenize exact context.
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt"
        )["input_ids"][0]

        # Tokenize target action.
        action_ids = tokenizer(
            action_text,
            add_special_tokens=False,
            return_tensors="pt"
        )["input_ids"][0]

        # Include EOS in the supervised target.
        action_ids = torch.cat([
            action_ids,
            torch.tensor(
                [tokenizer.eos_token_id],
                dtype=action_ids.dtype
            )
        ])

        # Execute the action.
        transition = env.step(action_text)

        if transition["observation"]["status"] != "success":
            raise RuntimeError(
                f"Demonstration failed: {transition}"
            )

        # Store supervised turn.
        turns.append({
            "turn": transition["turn"],
            "prompt_ids": prompt_ids,
            "action_ids": action_ids,
            "action_text": action_text,
            "prompt_length": prompt_ids.numel(),
            "action_length": action_ids.numel(),
            "transition": transition
        })

        # Append observation for next turn.
        messages = append_agent_transition(
            messages=messages,
            transition=transition,
            max_turns=max_turns
        )

    # 5. Validate final state
    if not env.terminated:
        raise RuntimeError(
            "Demonstration did not terminate"
        )

    if env.final_answer != ground_truth:
        raise RuntimeError(
            "Incorrect demonstration diagnosis"
        )

    # 6. Return complete demonstration
    return {
        "turns": turns,
        "messages": messages,
        "ground_truth": ground_truth,
        "final_answer": env.final_answer,
        "num_turns": env.turn,
        "num_tool_calls": len(tool_order),
        "terminated": env.terminated,
        "truncated": env.truncated,
        "total_action_tokens": sum(
            turn["action_length"]
            for turn in turns
        )
    }
