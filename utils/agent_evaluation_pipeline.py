"""Evaluate agent trajectories and diagnostic performance."""

import time

import torch
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import f1_score

from utils.agent_pipeline import generate_agent_trajectory


@torch.no_grad()
def evaluate_agent(
    model,
    tokenizer,
    df,
    max_turns=8,
    max_new_tokens=64,
    trajectory_generator=None
):
    if trajectory_generator is None:
        trajectory_generator = generate_agent_trajectory

    model.eval()

    records = []

    start_time = time.perf_counter()

    # 1. Generate independent trajectories
    for sample in tqdm(
        df.itertuples(index=False),
        total=len(df),
        desc="Agent evaluation"
    ):

        trajectory = trajectory_generator(
            model=model,
            tokenizer=tokenizer,
            question=sample.question,
            max_turns=max_turns,
            max_new_tokens=max_new_tokens
        )

        # 2. Extract successful tool calls
        called_tools = [
            turn["transition"]["observation"]["tool"]

            for turn in trajectory["turns"]

            if (
                turn["transition"]["observation"]["status"]
                == "success"

                and not turn["transition"]["terminated"]
            )
        ]

        unique_tools = set(called_tools)

        # 3. Extract diagnostic outcome
        prediction = trajectory["final_answer"]

        correct = (
            trajectory["terminated"]
            and prediction == sample.answer
        )

        # 4. Store episode-level metrics
        records.append({
            "ground_truth": sample.answer,
            "prediction": prediction,
            "correct": correct,

            "terminated": trajectory["terminated"],
            "truncated": trajectory["truncated"],

            "num_turns": trajectory["num_turns"],

            "num_tool_calls": trajectory["num_tool_calls"],

            "num_unique_tools": len(unique_tools),

            "num_repeated_tools": (
                len(called_tools) - len(unique_tools)
            ),

            "used_tools": len(called_tools) > 0,

            "used_all_tools": len(unique_tools) == 6,

            "num_invalid_actions": (
                trajectory["num_invalid_actions"]
            ),

            "total_action_tokens": (
                trajectory["total_action_tokens"]
            ),

            "called_tools": called_tools
        })

    results_df = pd.DataFrame(records)

    if results_df.empty:
        raise ValueError("Empty evaluation dataset")

    # 5. Calculate classification metrics
    labels = [
        f"C{i}" for i in range(1, 9)
    ]

    predictions = results_df["prediction"].fillna(
        "INVALID"
    )

    macro_f1 = f1_score(
        results_df["ground_truth"],
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    # 6. Aggregate evaluation metrics
    metrics = {
        "num_samples": len(results_df),

        "diagnostic_accuracy": (
            results_df["correct"].mean()
        ),

        "macro_f1": macro_f1,

        "termination_rate": (
            results_df["terminated"].mean()
        ),

        "truncation_rate": (
            results_df["truncated"].mean()
        ),

        "tool_usage_rate": (
            results_df["used_tools"].mean()
        ),

        "all_tools_rate": (
            results_df["used_all_tools"].mean()
        ),

        "mean_tool_calls": (
            results_df["num_tool_calls"].mean()
        ),

        "mean_unique_tools": (
            results_df["num_unique_tools"].mean()
        ),

        "mean_repeated_tools": (
            results_df["num_repeated_tools"].mean()
        ),

        "invalid_action_rate": (
            results_df["num_invalid_actions"].sum()
            / results_df["num_turns"].sum()
        ),

        "mean_turns": (
            results_df["num_turns"].mean()
        ),

        "mean_action_tokens": (
            results_df["total_action_tokens"].mean()
        ),

        "evaluation_time_seconds": (
            time.perf_counter() - start_time
        )
    }

    return metrics, results_df
