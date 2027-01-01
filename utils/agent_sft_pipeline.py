"""Completion-only supervised training over agent demonstrations."""

import time
import random

import torch
import pandas as pd
from tqdm.auto import tqdm

from utils.agent_pipeline import get_action_log_probs


def agent_sft_backward(
    model,
    demonstration,
    loss_scale=1.0
):

    turns = demonstration["turns"]

    total_action_tokens = sum(
        turn["action_ids"].numel()
        for turn in turns
    )

    if total_action_tokens == 0:
        raise ValueError("Empty demonstration")

    accumulated_loss = 0.0

    tool_nll_sum = 0.0
    tool_tokens = 0

    diagnosis_nll_sum = 0.0
    diagnosis_tokens = 0

    for turn in turns:

        # 1. Compute action token log probabilities
        action_log_probs = get_action_log_probs(
            model=model,
            prompt_ids=turn["prompt_ids"],
            action_ids=turn["action_ids"]
        )

        # [A_t]
        # 2. Calculate negative log likelihood
        action_nll = -action_log_probs.sum()

        # Scalar
        turn_loss = (
            action_nll / total_action_tokens
        )

        scaled_loss = turn_loss * loss_scale

        if not torch.isfinite(scaled_loss):
            raise FloatingPointError(
                "Non-finite agent SFT loss"
            )

        # 3. Accumulate gradients
        scaled_loss.backward()

        accumulated_loss += turn_loss.item()

        # 4. Record tool/diagnosis losses
        num_tokens = action_log_probs.numel()

        if turn["transition"]["terminated"]:

            diagnosis_nll_sum += action_nll.item()
            diagnosis_tokens += num_tokens

        else:

            tool_nll_sum += action_nll.item()
            tool_tokens += num_tokens

        del action_log_probs
        del action_nll
        del turn_loss
        del scaled_loss

    return {
        "loss": accumulated_loss,

        "tool_loss": (
            tool_nll_sum / max(tool_tokens, 1)
        ),

        "diagnosis_loss": (
            diagnosis_nll_sum / max(diagnosis_tokens, 1)
        ),

        "num_turns": len(turns),
        "total_action_tokens": total_action_tokens,
        "tool_tokens": tool_tokens,
        "diagnosis_tokens": diagnosis_tokens
    }


def agent_sft_train_step(
    model,
    demonstrations,
    optimizer,
    max_grad_norm=1.0,
    scheduler=None
):

    B = len(demonstrations)

    if B == 0:
        raise ValueError("Empty demonstration batch")

    start_time = time.perf_counter()

    # 1. Prepare model and optimizer
    model.train()

    optimizer.zero_grad(set_to_none=True)

    # 2. Accumulate gradients across demonstrations
    batch_metrics = []

    for demonstration in demonstrations:

        metrics = agent_sft_backward(
            model=model,
            demonstration=demonstration,
            loss_scale=1.0 / B
        )

        batch_metrics.append(metrics)

    # 3. Collect trainable parameters
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    # 4. Clip accumulated gradients
    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=max_grad_norm,
        error_if_nonfinite=True
    )

    # 5. Update parameters
    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    # 6. Clear gradients
    optimizer.zero_grad(set_to_none=True)

    # 7. Aggregate metrics
    total_tokens = sum(
        m["total_action_tokens"]
        for m in batch_metrics
    )

    tool_tokens = sum(
        m["tool_tokens"]
        for m in batch_metrics
    )

    diagnosis_tokens = sum(
        m["diagnosis_tokens"]
        for m in batch_metrics
    )

    tool_nll_sum = sum(
        m["tool_loss"] * m["tool_tokens"]
        for m in batch_metrics
    )

    diagnosis_nll_sum = sum(
        m["diagnosis_loss"] * m["diagnosis_tokens"]
        for m in batch_metrics
    )

    return {
        "loss": sum(
            m["loss"] for m in batch_metrics
        ) / B,

        "tool_loss": (
            tool_nll_sum / max(tool_tokens, 1)
        ),

        "diagnosis_loss": (
            diagnosis_nll_sum
            / max(diagnosis_tokens, 1)
        ),

        "grad_norm": grad_norm.item(),

        "gradient_clipped": (
            grad_norm.item() > max_grad_norm
        ),

        "num_demonstrations": B,

        "num_turns": sum(
            m["num_turns"]
            for m in batch_metrics
        ),

        "total_action_tokens": total_tokens,

        "tool_tokens": tool_tokens,

        "diagnosis_tokens": diagnosis_tokens,

        "learning_rate": optimizer.param_groups[0]["lr"],

        "step_time": (
            time.perf_counter() - start_time
        )
    }


def train_agent_sft_epoch(
    model,
    demonstrations,
    optimizer,
    demonstration_batch_size=2,
    max_grad_norm=1.0,
    scheduler=None,
    seed=42,
    checkpoint_callback=None
):

    if demonstration_batch_size < 1:
        raise ValueError("Invalid batch size")

    if len(demonstrations) == 0:
        raise ValueError("Empty demonstration dataset")

    # 1. Shuffle demonstration indices
    indices = list(range(len(demonstrations)))

    rng = random.Random(seed)

    rng.shuffle(indices)

    history = []

    processed_demonstrations = 0

    processed_action_tokens = 0

    # 2. Initialize progress bar
    progress = tqdm(
        range(
            0,
            len(indices),
            demonstration_batch_size
        ),
        desc="Agent SFT"
    )

    # 3. Iterate over demonstration batches
    for step, start in enumerate(progress, start=1):

        batch_indices = indices[
            start:start + demonstration_batch_size
        ]

        batch = [
            demonstrations[i]
            for i in batch_indices
        ]

        # 4. Optimizer update
        metrics = agent_sft_train_step(
            model=model,
            demonstrations=batch,
            optimizer=optimizer,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler
        )

        processed_demonstrations += (
            metrics["num_demonstrations"]
        )

        processed_action_tokens += (
            metrics["total_action_tokens"]
        )

        # 5. Record training history
        record = {
            "step": step,
            "processed_demonstrations": (
                processed_demonstrations
            ),
            "processed_action_tokens": (
                processed_action_tokens
            ),
            **metrics
        }

        history.append(record)

        progress.set_postfix({
            "loss": f"{metrics['loss']:.4f}",
            "tool": f"{metrics['tool_loss']:.4f}",
            "diag": f"{metrics['diagnosis_loss']:.4f}",
            "grad": f"{metrics['grad_norm']:.3f}"
        })

        # 6. Optional checkpoint
        if checkpoint_callback is not None:

            checkpoint_callback(
                model=model,
                optimizer=optimizer,
                record=record,
                history=history
            )

    return pd.DataFrame(history)
