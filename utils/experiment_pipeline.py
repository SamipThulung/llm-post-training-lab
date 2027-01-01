"""Run and checkpoint a single-turn GRPO pilot."""

import json
import time
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from utils.rl_pipeline import train_grpo_step
from utils.checkpoint_pipeline import save_rl_checkpoint
from utils.evaluation_pipeline import evaluate_grpo_checkpoint


def run_grpo_pilot(
    model,
    tokenizer,
    pilot_df,
    val_df,
    optimizer,
    training_config,
    checkpoint_root,
    results_root,
    training_history=None,
    scheduler=None
):

    checkpoint_root = Path(checkpoint_root)
    results_root = Path(results_root)

    total_steps = training_config["total_steps"]

    prompt_batch_size = (
        training_config["prompt_batch_size"]
    )

    checkpoint_interval = (
        training_config["checkpoint_interval"]
    )

    evaluation_interval = (
        training_config["evaluation_interval"]
    )

    if min(
        total_steps,
        prompt_batch_size,
        checkpoint_interval,
        evaluation_interval
    ) < 1:

        raise ValueError(
            "Steps, batch size and intervals must be positive"
        )

    if training_config["policy_updates_per_rollout"] != 1:

        raise ValueError(
            "This controller supports one update per rollout"
        )

    if model.active_adapter != "default":

        raise RuntimeError(
            "Current policy must be active"
        )


    # 1. Initialize training history
    if training_history is None:

        training_history = pd.DataFrame()

    else:

        training_history = training_history.copy()

    records = training_history.to_dict("records")

    if len(records) == 0:

        global_step = 0
        processed_prompts = 0
        processed_responses = 0

        if len(optimizer.state) != 0:

            raise RuntimeError(
                "Fresh experiment requires a fresh optimizer"
            )

    else:

        global_step = int(
            records[-1]["global_step"]
        )

        processed_prompts = int(
            records[-1]["processed_prompts"]
        )

        processed_responses = int(
            records[-1]["processed_responses"]
        )

    if not 0 <= global_step <= total_steps:

        raise ValueError("Invalid starting step")

    if not 0 <= processed_prompts <= len(pilot_df):

        raise ValueError("Invalid prompt offset")

    remaining_steps = total_steps - global_step

    remaining_prompts = (
        len(pilot_df) - processed_prompts
    )

    if remaining_steps * prompt_batch_size > remaining_prompts:

        raise ValueError(
            "Insufficient prompts for requested updates"
        )


    # 2. Load evaluation history
    evaluation_history_path = (
        results_root / "evaluation_history.csv"
    )

    evaluation_history = pd.read_csv(
        evaluation_history_path
    )

    if 0 not in evaluation_history["global_step"].values:

        raise RuntimeError(
            "Step 0 baseline evaluation is missing"
        )

    if evaluation_history["global_step"].duplicated().any():

        raise RuntimeError(
            "Duplicate evaluation steps"
        )

    if evaluation_history["global_step"].max() > global_step:

        raise RuntimeError(
            "Evaluation history is ahead of restored policy"
        )


    # 3. Define evaluation helper
    def evaluate_step(step):

        nonlocal evaluation_history

        step_dir = (
            results_root / f"step_{step:06d}"
        )

        if (step_dir / "COMPLETE").is_file():

            with open(step_dir / "metrics.json") as f:

                eval_metrics = json.load(f)

        else:

            eval_metrics = evaluate_grpo_checkpoint(
                model=model,
                tokenizer=tokenizer,
                df=val_df,
                global_step=step,
                results_root=results_root,
                batch_size=4,
                max_new_tokens=(
                    training_config["max_new_tokens"]
                )
            )

        if int(eval_metrics["global_step"]) != step:

            raise RuntimeError(
                "Evaluation step mismatch"
            )

        if step not in evaluation_history["global_step"].values:

            evaluation_history = pd.concat(
                [
                    evaluation_history,
                    pd.DataFrame([eval_metrics])
                ],
                ignore_index=True
            )

        evaluation_history = (
            evaluation_history
            .sort_values("global_step")
            .reset_index(drop=True)
        )

        evaluation_history.to_csv(
            evaluation_history_path,
            index=False
        )

        return eval_metrics


    # 4. Recover missing evaluation after resume
    if global_step > 0:

        evaluation_due = (
            global_step % evaluation_interval == 0
            or global_step == total_steps
        )

        if evaluation_due:

            evaluate_step(global_step)


    # 5. Training loop
    start_time = time.perf_counter()

    progress = tqdm(
        range(global_step + 1, total_steps + 1),
        total=total_steps,
        initial=global_step,
        desc="GRPO pilot"
    )

    for step in progress:

        start = processed_prompts

        end = start + prompt_batch_size

        samples = (
            pilot_df.iloc[start:end]
            .to_dict("records")
        )

        step_metrics = train_grpo_step(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            optimizer=optimizer,
            group_size=training_config["group_size"],
            max_new_tokens=(
                training_config["max_new_tokens"]
            ),
            response_microbatch_size=(
                training_config["response_microbatch_size"]
            ),
            epsilon=training_config["epsilon"],
            beta=training_config["beta"],
            max_grad_norm=(
                training_config["max_grad_norm"]
            ),
            scheduler=scheduler
        )

        processed_prompts += step_metrics["num_prompts"]

        processed_responses += (
            step_metrics["num_responses"]
        )

        step_metrics.update({
            "global_step": step,
            "processed_prompts": processed_prompts,
            "processed_responses": processed_responses
        })

        records.append(step_metrics)

        history_df = pd.DataFrame(records)


        # 6. Running training metrics
        response_counts = history_df["num_responses"]

        prompt_counts = history_df["num_prompts"]

        running_reward = (
            history_df["mean_reward"]
            * response_counts
        ).sum() / response_counts.sum()

        running_accuracy = (
            history_df["diagnostic_accuracy"]
            * response_counts
        ).sum() / response_counts.sum()

        running_mixed_fraction = (
            history_df["mixed_reward_fraction"]
            * prompt_counts
        ).sum() / prompt_counts.sum()

        records[-1].update({
            "running_reward": float(running_reward),
            "running_accuracy": float(running_accuracy),
            "running_mixed_fraction": float(
                running_mixed_fraction
            )
        })

        history_df = pd.DataFrame(records)

        progress.set_postfix({
            "reward": f"{running_reward:.3f}",
            "acc": f"{running_accuracy:.3f}",
            "mixed": f"{running_mixed_fraction:.2f}",
            "KL": f"{step_metrics['mean_kl']:.5f}"
        })


        # 7. Save training history
        history_df.to_csv(
            results_root / "training_history.csv",
            index=False
        )


        # 8. Save checkpoint
        checkpoint_due = (
            step % checkpoint_interval == 0
            or step == total_steps
        )

        if checkpoint_due:

            checkpoint_dir = (
                checkpoint_root / f"step_{step:06d}"
            )

            save_rl_checkpoint(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                checkpoint_dir=checkpoint_dir,
                global_step=step,
                training_config=training_config,
                training_history=history_df,
                scheduler=scheduler
            )

            tqdm.write(
                f"Checkpoint saved: {checkpoint_dir}"
            )


        # 9. Periodic evaluation
        evaluation_due = (
            step % evaluation_interval == 0
            or step == total_steps
        )

        if evaluation_due:

            eval_metrics = evaluate_step(step)

            tqdm.write(
                f"Step {step} | "
                f"Val accuracy: "
                f"{eval_metrics['diagnostic_accuracy']:.4f} | "
                f"Macro F1: "
                f"{eval_metrics['macro_f1']:.4f}"
            )


    # 10. Return experiment results
    elapsed_time = time.perf_counter() - start_time

    return {
        "training_history": pd.DataFrame(records),
        "evaluation_history": evaluation_history,
        "elapsed_time": elapsed_time
    }
