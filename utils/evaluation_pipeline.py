"""Single-turn generation, class-probability scoring and evaluation artifacts."""

import time
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm

from utils.data_pipeline import format_grpo_sample, tokenize_batch, collate_fn
from utils.generation import model_generate, create_completion_mask
from utils.reward_pipeline import (
    extract_diagnostic_answer,
    extract_answer,
    format_checker,
    reward_fn,
)
from utils.metrics import compute_evaluation_metrics
from utils.rl_pipeline import preserve_rng_state
from utils.model_pipeline import compute_sft_metrics


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    df,
    batch_size=4,
    max_new_tokens=512
):

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if len(df) == 0:
        raise ValueError("Evaluation dataset is empty")

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")

    previous_training_mode = model.training
    previous_padding_side = tokenizer.padding_side

    records = []

    start_time = time.perf_counter()

    try:

        model.eval()
        tokenizer.padding_side = "left"

        for start in tqdm(
            range(0, len(df), batch_size),
            desc="Evaluation"
        ):

            end = min(start + batch_size, len(df))

            samples = df.iloc[start:end].to_dict("records")

            formatted_samples = [
                format_grpo_sample(sample)
                for sample in samples
            ]

            prompts = [
                sample["prompt"]
                for sample in formatted_samples
            ]

            answers = [
                sample["answer"]
                for sample in formatted_samples
            ]

            batch = tokenize_batch(
                prompts,
                tokenizer,
                add_generation_prompt=True
            )

            _, completion_ids, responses = model_generate(
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )

            completion_mask = create_completion_mask(
                completion_ids,
                model.generation_config.eos_token_id
            ).bool()

            completion_lengths = (
                completion_mask.sum(dim=-1)
                .cpu()
                .tolist()
            )

            assert len(responses) == len(answers)

            for i, (response, ground_truth) in enumerate(
                zip(responses, answers)
            ):

                diagnostic_prediction = (
                    extract_diagnostic_answer(response)
                )

                strict_prediction = extract_answer(response)

                format_valid = bool(
                    format_checker(response)
                )

                length = completion_lengths[i]

                records.append({
                    "sample_index": start + i,
                    "ground_truth": ground_truth,
                    "response": response,
                    "diagnostic_prediction": diagnostic_prediction,
                    "strict_prediction": strict_prediction,
                    "diagnostic_correct": (
                        diagnostic_prediction == ground_truth
                    ),
                    "strict_correct": (
                        strict_prediction == ground_truth
                    ),
                    "format_valid": format_valid,
                    "reward": reward_fn(
                        response,
                        ground_truth
                    ),
                    "completion_length": length,
                    "reached_token_limit": (
                        length == max_new_tokens
                    )
                })

    finally:

        tokenizer.padding_side = previous_padding_side
        model.train(previous_training_mode)

    elapsed_time = time.perf_counter() - start_time

    results = pd.DataFrame(records)

    metrics = {
        "num_samples": len(results),
        "diagnostic_accuracy": float(
            results["diagnostic_correct"].mean()
        ),
        "strict_accuracy": float(
            results["strict_correct"].mean()
        ),
        "format_accuracy": float(
            results["format_valid"].mean()
        ),
        "mean_reward": float(
            results["reward"].mean()
        ),
        "mean_completion_length": float(
            results["completion_length"].mean()
        ),
        "token_limit_fraction": float(
            results["reached_token_limit"].mean()
        ),
        "elapsed_time": elapsed_time
    }

    return metrics, results


def save_evaluation_results(
    metrics,
    results,
    class_results,
    results_dir
):

    results_dir = Path(results_dir)

    results_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # 1. Save aggregate metrics
    with open(
        results_dir / "metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4,
            allow_nan=False
        )

    # 2. Save individual predictions
    results.to_csv(
        results_dir / "predictions.csv",
        index=False
    )

    # 3. Save class-level metrics
    class_results["per_class_metrics"].to_csv(
        results_dir / "per_class_metrics.csv",
        index=False
    )

    # 4. Save confusion matrix
    class_results["confusion_matrix"].to_csv(
        results_dir / "confusion_matrix.csv",
        index=True
    )

    # 5. Save prediction distribution
    class_results["prediction_distribution"].to_csv(
        results_dir / "prediction_distribution.csv",
        index=False
    )

    # 6. Mark successful completion
    (results_dir / "COMPLETE").touch()

    return results_dir


def evaluate_grpo_checkpoint(
    model,
    tokenizer,
    df,
    global_step,
    results_root,
    batch_size=4,
    max_new_tokens=512
):

    if model.active_adapter != "default":
        raise RuntimeError(
            "Current policy must be active during evaluation"
        )

    results_dir = (
        Path(results_root)
        / f"step_{global_step:06d}"
    )

    if results_dir.exists():
        raise FileExistsError(results_dir)

    device = next(model.parameters()).device

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(device)

    # 1. Evaluate without disturbing training RNG
    with preserve_rng_state():

        metrics, results = evaluate(
            model=model,
            tokenizer=tokenizer,
            df=df,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens
        )

        class_results = compute_evaluation_metrics(
            results
        )

    # 2. Combine aggregate metrics
    metrics.update(
        class_results["metrics"]
    )

    metrics["global_step"] = int(global_step)

    if device.type == "cuda":

        metrics["peak_gpu_memory_gib"] = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

    # 3. Save evaluation artifacts
    save_evaluation_results(
        metrics=metrics,
        results=results,
        class_results=class_results,
        results_dir=results_dir
    )

    return metrics


@torch.no_grad()
def evaluate_class_probabilities(
    model,
    tokenizer,
    df,
    class_token_ids
):

    device = next(model.parameters()).device

    previous_training_mode = model.training
    previous_padding_side = tokenizer.padding_side

    records = []

    try:

        model.eval()
        tokenizer.padding_side = "right"

        for sample_index, row in tqdm(
            df.iterrows(),
            total=len(df),
            desc="Evaluating class probabilities"
        ):

            # 1. Prepare sample
            sample = row.to_dict()

            ground_truth = sample["answer"]

            batch = collate_fn(
                [sample],
                tokenizer
            )

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }


            # 2. Model forward pass
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False
            )


            # 3. Compute diagnostics
            metrics = compute_sft_metrics(
                outputs.logits,
                batch["labels"],
                class_token_ids,
                return_diagnostics=True
            )

            del outputs

            diagnostics = metrics["diagnostics"]


            # 4. Extract class information
            target_index = diagnostics[
                "target_indices"
            ][0]

            predicted_index = diagnostics[
                "predicted_indices"
            ][0]

            target_class = f"C{target_index + 1}"

            predicted_class = f"C{predicted_index + 1}"

            if target_class != ground_truth:

                raise ValueError(
                    f"Target mismatch at sample {sample_index}: "
                    f"{target_class} != {ground_truth}"
                )


            # 5. Store scalar metrics
            record = {
                "sample_index": sample_index,

                "ground_truth": ground_truth,

                "predicted_class": predicted_class,

                "full_prediction_token_id": (
                    metrics["predicted_ids"][0]
                ),

                "teacher_forced_correct": bool(
                    metrics["teacher_forced_accuracy"]
                ),

                "restricted_correct": bool(
                    metrics["restricted_accuracy"]
                ),

                "sft_loss": metrics["sft_loss"],

                "format_loss": metrics["format_loss"],

                "full_correct_class_probability": (
                    metrics["class_probability"]
                )
            }


            for key, values in diagnostics.items():

                if key not in [
                    "class_logits",
                    "full_class_probs",
                    "restricted_probs"
                ]:

                    record[key] = values[0]


            # 6. Store all eight class distributions
            for class_index in range(len(class_token_ids)):

                class_name = f"C{class_index + 1}"

                record[f"logit_{class_name}"] = (
                    diagnostics["class_logits"]
                    [0][class_index]
                )

                record[f"full_prob_{class_name}"] = (
                    diagnostics["full_class_probs"]
                    [0][class_index]
                )

                record[f"restricted_prob_{class_name}"] = (
                    diagnostics["restricted_probs"]
                    [0][class_index]
                )


            records.append(record)

            del batch


    finally:

        tokenizer.padding_side = previous_padding_side

        model.train(previous_training_mode)


    return pd.DataFrame(records)
