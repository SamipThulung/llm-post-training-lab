"""Evaluate restricted class logits and teacher–student agreement."""

import time

import torch
import torch.nn.functional as F
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from utils.distillation_pipeline import get_diagnostic_logits, temperature_softmax
from utils.distillation_data_pipeline import distillation_collate_fn


@torch.no_grad()
def evaluate_distillation(
    model,
    dataset,
    diagnostic_token_ids,
    pad_token_id,
    batch_size=4,
    temperature=2.0,
    show_progress=True
):

    if not dataset:
        raise ValueError("Empty evaluation dataset")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    start_time = time.perf_counter()

    model.eval()

    records = []

    # 1. Evaluate batches
    for start in tqdm(
        range(0, len(dataset), batch_size),
        desc="Distillation evaluation",
        disable=not show_progress
    ):

        samples = dataset[start:start + batch_size]

        batch = distillation_collate_fn(
            samples,
            pad_token_id=pad_token_id
        )

        # [B, 8]
        student_logits = get_diagnostic_logits(
            model,
            batch,
            diagnostic_token_ids
        )

        teacher_logits = batch["teacher_logits"].to(
            student_logits.device
        )

        labels = batch["labels"].to(
            student_logits.device
        )

        # 2. Per-sample hard loss: [B]
        hard_losses = F.cross_entropy(
            student_logits,
            labels,
            reduction="none"
        )

        # 3. Temperature-scaled distributions
        teacher_soft_probs = temperature_softmax(
            teacher_logits,
            temperature=temperature
        )

        student_soft_log_probs = F.log_softmax(
            student_logits / temperature,
            dim=-1
        )

        # [B, 8] -> [B]
        kd_losses = F.kl_div(
            student_soft_log_probs,
            teacher_soft_probs,
            reduction="none"
        ).sum(dim=-1) * temperature ** 2

        # 4. Ordinary probabilities at T=1
        student_probs = F.softmax(
            student_logits,
            dim=-1
        )

        teacher_probs = F.softmax(
            teacher_logits,
            dim=-1
        )

        student_confidence, predictions = (
            student_probs.max(dim=-1)
        )

        teacher_confidence, teacher_predictions = (
            teacher_probs.max(dim=-1)
        )

        # 5. Save per-sample results
        for i in range(len(samples)):

            target = labels[i].item()

            prediction = predictions[i].item()

            teacher_prediction = (
                teacher_predictions[i].item()
            )

            records.append({
                "sample_index": start + i,

                "ground_truth": f"C{target + 1}",

                "prediction": f"C{prediction + 1}",

                "teacher_prediction": (
                    f"C{teacher_prediction + 1}"
                ),

                "correct": prediction == target,

                "teacher_correct": (
                    teacher_prediction == target
                ),

                "teacher_agreement": (
                    prediction == teacher_prediction
                ),

                "hard_loss": hard_losses[i].item(),

                "kd_loss": kd_losses[i].item(),

                "student_confidence": (
                    student_confidence[i].item()
                ),

                "teacher_confidence": (
                    teacher_confidence[i].item()
                ),

                "student_probabilities": (
                    student_probs[i].tolist()
                ),

                "teacher_probabilities": (
                    teacher_probs[i].tolist()
                ),

                "prompt_length": (
                    samples[i]["prompt_length"]
                )
            })

    # 6. Aggregate results
    results_df = pd.DataFrame(records)

    classes = [f"C{i}" for i in range(1, 9)]

    metrics = {
        "num_samples": len(results_df),

        "diagnostic_accuracy": accuracy_score(
            results_df["ground_truth"],
            results_df["prediction"]
        ),

        "macro_f1": f1_score(
            results_df["ground_truth"],
            results_df["prediction"],
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "teacher_accuracy": (
            results_df["teacher_correct"].mean()
        ),

        "teacher_agreement": (
            results_df["teacher_agreement"].mean()
        ),

        "hard_loss": results_df["hard_loss"].mean(),

        "kd_loss": results_df["kd_loss"].mean(),

        "student_confidence": (
            results_df["student_confidence"].mean()
        ),

        "teacher_confidence": (
            results_df["teacher_confidence"].mean()
        ),

        "dominant_prediction_fraction": (
            results_df["prediction"]
            .value_counts(normalize=True)
            .max()
        ),

        "unique_predictions": (
            results_df["prediction"].nunique()
        ),

        "mean_prompt_length": (
            results_df["prompt_length"].mean()
        ),

        "temperature": temperature,

        "evaluation_time_seconds": (
            time.perf_counter() - start_time
        )
    }

    # 7. Confusion matrix
    matrix = confusion_matrix(
        results_df["ground_truth"],
        results_df["prediction"],
        labels=classes
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    )

    confusion_df.index.name = "ground_truth"
    confusion_df.columns.name = "prediction"

    return metrics, results_df, confusion_df
