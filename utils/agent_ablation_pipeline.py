"""Mask numerical observations for agent ablation studies."""

from copy import deepcopy

import torch

from utils.agent_environment import DiagnosticEnvironment
from utils.agent_pipeline import (
    create_agent_messages,
    generate_agent_action,
    append_agent_transition,
)


def mask_numeric_observation(value):

    # Keep booleans unchanged (bool subclasses int).
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return None

    if isinstance(value, dict):

        return {
            key: mask_numeric_observation(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            mask_numeric_observation(item)
            for item in value
        ]

    return value


def mask_transition_observation(transition):

    masked_transition = deepcopy(transition)

    observation = masked_transition["observation"]

    if (
        observation["status"] == "success"
        and not masked_transition["terminated"]
        and "observation" in observation
    ):

        observation["observation"] = (
            mask_numeric_observation(
                observation["observation"]
            )
        )

    return masked_transition


@torch.no_grad()
def generate_masked_trajectory(
    model,
    tokenizer,
    question,
    max_turns=8,
    max_new_tokens=64
):

    model.eval()

    env = DiagnosticEnvironment(
        max_turns=max_turns
    )

    env.reset(question)

    messages = create_agent_messages(
        question=question,
        max_turns=max_turns
    )

    turns = []

    while not env.done:

        generation = generate_agent_action(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

        transition = env.step(
            generation["action_text"]
        )

        # Mask model-facing observations only.
        masked_transition = (
            mask_transition_observation(
                transition
            )
        )

        turns.append({
            "turn": transition["turn"],
            **generation,
            "transition": transition,
            "masked_transition": masked_transition
        })

        messages = append_agent_transition(
            messages=messages,
            transition=masked_transition,
            max_turns=max_turns
        )

    num_tool_calls = sum(
        turn["transition"]["observation"]["status"]
        == "success"
        and not turn["transition"]["terminated"]

        for turn in turns
    )

    num_invalid_actions = sum(
        turn["transition"]["observation"]["status"]
        == "error"

        for turn in turns
    )

    total_action_tokens = sum(
        turn["action_length"]
        for turn in turns
    )

    return {
        "turns": turns,
        "messages": messages,
        "final_answer": env.final_answer,
        "terminated": env.terminated,
        "truncated": env.truncated,
        "num_turns": env.turn,
        "num_tool_calls": num_tool_calls,
        "num_invalid_actions": num_invalid_actions,
        "total_action_tokens": total_action_tokens
    }
