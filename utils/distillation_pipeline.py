"""Hard/KD objectives, diagnostic logits, training and checkpoint utilities."""

import time
import random

import torch
import torch.nn.functional as F
import pandas as pd
from tqdm.auto import tqdm
from peft import load_peft_weights, set_peft_model_state_dict

from utils.distillation_data_pipeline import distillation_collate_fn


def temperature_softmax(logits, temperature=1.0):

    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    scaled_logits = logits.float() / temperature

    probabilities = F.softmax(
        scaled_logits,
        dim=-1
    )

    return probabilities

def distillation_kl_loss(
    student_logits,
    teacher_logits,
    temperature=2.0
):

    if temperature <= 0:
        raise ValueError(
            "Temperature must be positive"
        )

    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Student and teacher shapes must match"
        )

    if student_logits.ndim != 2:
        raise ValueError(
            "Expected logits of shape [B, C]"
        )

    # Frozen teacher distribution
    teacher_probs = temperature_softmax(
        teacher_logits.detach(),
        temperature=temperature
    )

    # Differentiable student log probabilities
    student_log_probs = F.log_softmax(
        student_logits.float() / temperature,
        dim=-1
    )

    # KL(teacher || student)
    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="batchmean"
    )

    return kl * temperature ** 2

def distillation_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature=2.0,
    alpha=0.5
):

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            "Alpha must be between 0 and 1"
        )

    # Ground-truth classification loss
    hard_loss = F.cross_entropy(
        student_logits.float(),
        labels
    )

    # Teacher distribution matching
    kd_loss = distillation_kl_loss(
        student_logits,
        teacher_logits,
        temperature=temperature
    )

    # Combined objective
    total_loss = (
        (1.0 - alpha) * hard_loss
        + alpha * kd_loss
    )

    return {
        "loss": total_loss,
        "hard_loss": hard_loss,
        "kd_loss": kd_loss
    }
def get_diagnostic_logits(
    model,
    batch,
    diagnostic_token_ids
):

    if len(diagnostic_token_ids) != 8:
        raise ValueError(
            "Expected eight diagnostic token IDs"
        )

    if len(set(diagnostic_token_ids)) != 8:
        raise ValueError(
            "Diagnostic token IDs must be unique"
        )

    device = model.get_input_embeddings().weight.device

    input_ids = batch["input_ids"].to(device)

    attention_mask = batch["attention_mask"].to(device)

    position_ids = batch["position_ids"].to(device)

    # Require valid final tokens
    if not (attention_mask[:, -1] == 1).all():
        raise ValueError(
            "Final sequence positions must not be padded"
        )

    # Compute final-position logits
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        logits_to_keep=1
    )

    # [B, 1, V] -> [B, V]
    last_logits = outputs.logits[:, -1, :]

    # Select C1–C8 digit indices
    token_ids = torch.as_tensor(
        diagnostic_token_ids,
        dtype=torch.long,
        device=last_logits.device
    )

    # [B, V] -> [B, 8]
    diagnostic_logits = last_logits.index_select(
        dim=-1,
        index=token_ids
    )

    return diagnostic_logits.float()


def distillation_train_step(
    model,
    batch,
    optimizer,
    diagnostic_token_ids,
    temperature=2.0,
    alpha=0.5,
    max_grad_norm=1.0,
    scheduler=None
):

    start_time = time.perf_counter()

    model.train()

    optimizer.zero_grad(set_to_none=True)

    # 1. Student forward pass
    student_logits = get_diagnostic_logits(
        model,
        batch,
        diagnostic_token_ids
    )

    # 2. Move targets to device
    teacher_logits = batch["teacher_logits"].to(
        student_logits.device
    )

    labels = batch["labels"].to(
        student_logits.device
    )

    # 3. Compute combined objective
    result = distillation_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        temperature=temperature,
        alpha=alpha
    )

    loss = result["loss"]

    if not torch.isfinite(loss):
        raise FloatingPointError(
            "Non-finite distillation loss"
        )

    # 4. Backward pass
    loss.backward()

    # 5. Gradient clipping
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=max_grad_norm,
        error_if_nonfinite=True
    )

    # 6. Compute pre-update metrics
    with torch.no_grad():

        predictions = student_logits.argmax(dim=-1)

        teacher_predictions = teacher_logits.argmax(
            dim=-1
        )

        accuracy = (
            predictions == labels
        ).float().mean().item()

        teacher_accuracy = (
            teacher_predictions == labels
        ).float().mean().item()

        teacher_agreement = (
            predictions == teacher_predictions
        ).float().mean().item()

        student_confidence = (
            F.softmax(student_logits, dim=-1)
            .max(dim=-1)
            .values
            .mean()
            .item()
        )

    learning_rate = optimizer.param_groups[0]["lr"]

    # 7. Update parameters
    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    return {
        "loss": loss.item(),
        "hard_loss": result["hard_loss"].item(),
        "kd_loss": result["kd_loss"].item(),
        "accuracy": accuracy,
        "teacher_accuracy": teacher_accuracy,
        "teacher_agreement": teacher_agreement,
        "student_confidence": student_confidence,
        "grad_norm": grad_norm.item(),
        "gradient_clipped": (
            grad_norm.item() > max_grad_norm
        ),
        "num_samples": labels.numel(),
        "num_input_tokens": (
            batch["attention_mask"].sum().item()
        ),
        "learning_rate": learning_rate,
        "step_time": time.perf_counter() - start_time
    }


def train_distillation_epoch(
    model,
    dataset,
    optimizer,
    diagnostic_token_ids,
    pad_token_id,
    batch_size=4,
    temperature=2.0,
    alpha=0.5,
    max_grad_norm=1.0,
    scheduler=None,
    seed=42,
    max_steps=None,
    checkpoint_callback=None,
    show_progress=True,
    start_step=0
):
    import random
    import pandas as pd

    from tqdm.auto import tqdm
    from .distillation_data_pipeline import (
        distillation_collate_fn
    )

    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    # 1. Restore sample order
    indices = list(range(len(dataset)))

    rng = random.Random(seed)
    rng.shuffle(indices)

    batch_starts = list(
        range(0, len(indices), batch_size)
    )

    total_steps = len(batch_starts)

    # 2. Validate resume position
    if not 0 <= start_step <= total_steps:
        raise ValueError("Invalid start_step")

    if max_steps is not None and max_steps < 0:
        raise ValueError("Invalid max_steps")

    # 3. Restore counters
    processed_samples = min(
        start_step * batch_size,
        len(dataset)
    )

    processed_tokens = sum(
        dataset[index]["input_ids"].numel()

        for index in indices[:processed_samples]
    )

    # 4. Select remaining batches
    remaining_starts = batch_starts[start_step:]

    if max_steps is not None:

        remaining_starts = remaining_starts[:max_steps]

    history = []

    progress = tqdm(
        remaining_starts,
        desc="Distillation training",
        initial=start_step,
        total=start_step + len(remaining_starts),
        disable=not show_progress
    )

    # 5. Training loop
    for step, start in enumerate(
        progress,
        start=start_step + 1
    ):

        sample_indices = indices[
            start:start + batch_size
        ]

        samples = [
            dataset[index]
            for index in sample_indices
        ]

        batch = distillation_collate_fn(
            samples,
            pad_token_id=pad_token_id
        )

        metrics = distillation_train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            diagnostic_token_ids=diagnostic_token_ids,
            temperature=temperature,
            alpha=alpha,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler
        )

        processed_samples += metrics["num_samples"]

        processed_tokens += metrics["num_input_tokens"]

        record = {
            "step": step,
            "sample_indices": sample_indices,
            "processed_samples": processed_samples,
            "processed_tokens": processed_tokens,
            "alpha": alpha,
            "temperature": temperature,
            **metrics
        }

        history.append(record)

        progress.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            hard=f"{metrics['hard_loss']:.4f}",
            kd=f"{metrics['kd_loss']:.4f}",
            acc=f"{metrics['accuracy']:.3f}"
        )

        if checkpoint_callback is not None:

            checkpoint_callback(
                model,
                optimizer,
                record
            )

    return pd.DataFrame(history)

def save_distillation_checkpoint(
    model,
    optimizer,
    checkpoint_dir,
    training_state
):
    import random
    import numpy as np
    import torch

    from pathlib import Path

    checkpoint_dir = Path(checkpoint_dir)

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save LoRA adapter
    model.save_pretrained(
        checkpoint_dir / "adapter"
    )

    # Save training state
    state = {
        "optimizer": optimizer.state_dict(),

        "training_state": training_state,

        "python_rng_state": random.getstate(),

        "numpy_rng_state": np.random.get_state(),

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }

    torch.save(
        state,
        checkpoint_dir / "training_state.pt"
    )

def load_distillation_checkpoint(
    model,
    optimizer,
    checkpoint_dir
):
    import random
    import numpy as np
    import torch

    from pathlib import Path

    from peft import (
        load_peft_weights,
        set_peft_model_state_dict
    )

    checkpoint_dir = Path(checkpoint_dir)

    # Restore adapter
    adapter_weights = load_peft_weights(
        str(checkpoint_dir / "adapter"),
        device="cpu"
    )

    result = set_peft_model_state_dict(
        model,
        adapter_weights,
        adapter_name="default"
    )

    assert len(result.unexpected_keys) == 0

    # Restore training state
    state = torch.load(
        checkpoint_dir / "training_state.pt",
        map_location="cpu",
        weights_only=False
    )

    optimizer.load_state_dict(
        state["optimizer"]
    )

    # Restore RNG states
    random.setstate(
        state["python_rng_state"]
    )

    np.random.set_state(
        state["numpy_rng_state"]
    )

    torch.set_rng_state(
        state["torch_rng_state"]
    )

    if state["cuda_rng_state"] is not None:

        torch.cuda.set_rng_state_all(
            state["cuda_rng_state"]
        )

    model.zero_grad(set_to_none=True)

    return state["training_state"]

def distillation_accumulated_train_step(
    model,
    microbatches,
    optimizer,
    diagnostic_token_ids,
    temperature=2.0,
    alpha=0.5,
    max_grad_norm=1.0,
    scheduler=None
):
    import time
    import torch

    start_time = time.perf_counter()

    if not microbatches:
        raise ValueError("No microbatches provided")

    total_samples = sum(
        batch["labels"].numel()
        for batch in microbatches
    )

    if total_samples == 0:
        raise ValueError("No training samples")

    model.train()

    optimizer.zero_grad(set_to_none=True)

    totals = {
        "loss": 0.0,
        "hard_loss": 0.0,
        "kd_loss": 0.0,
        "accuracy": 0.0,
        "teacher_accuracy": 0.0,
        "teacher_agreement": 0.0,
        "student_confidence": 0.0
    }

    total_tokens = 0

    # 1. Accumulate gradients
    for batch in microbatches:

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

        num_samples = labels.numel()

        result = distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            temperature=temperature,
            alpha=alpha
        )

        loss = result["loss"]

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Non-finite loss")

        # Weight each microbatch by sample count
        loss_scale = num_samples / total_samples

        scaled_loss = loss * loss_scale

        scaled_loss.backward()

        # 2. Accumulate detached metrics
        with torch.no_grad():

            predictions = student_logits.argmax(dim=-1)

            teacher_predictions = teacher_logits.argmax(
                dim=-1
            )

            student_probs = torch.softmax(
                student_logits.float(),
                dim=-1
            )

            metrics = {
                "loss": loss.item(),

                "hard_loss": result["hard_loss"].item(),

                "kd_loss": result["kd_loss"].item(),

                "accuracy": (
                    predictions == labels
                ).float().mean().item(),

                "teacher_accuracy": (
                    teacher_predictions == labels
                ).float().mean().item(),

                "teacher_agreement": (
                    predictions == teacher_predictions
                ).float().mean().item(),

                "student_confidence": (
                    student_probs.max(dim=-1)
                    .values.mean().item()
                )
            }

            for key, value in metrics.items():

                totals[key] += value * loss_scale

            total_tokens += int(
                batch["attention_mask"].sum().item()
            )

    # 3. Clip accumulated gradient once
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=max_grad_norm,
        error_if_nonfinite=True
    )

    learning_rate = optimizer.param_groups[0]["lr"]

    # 4. Optimizer update
    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    return {
        **totals,

        "grad_norm": grad_norm.item(),

        "gradient_clipped": (
            grad_norm.item() > max_grad_norm
        ),

        "num_samples": total_samples,

        "num_microbatches": len(microbatches),

        "num_input_tokens": total_tokens,

        "learning_rate": learning_rate,

        "step_time": time.perf_counter() - start_time
    }

def train_distillation_accumulated_epoch(
    model,
    dataset,
    optimizer,
    diagnostic_token_ids,
    pad_token_id,
    microbatch_size=4,
    accumulation_steps=4,
    temperature=2.0,
    alpha=0.5,
    max_grad_norm=1.0,
    scheduler=None,
    seed=45,
    start_step=0,
    max_steps=None,
    checkpoint_callback=None,
    show_progress=True
):
    import random
    import pandas as pd

    from tqdm.auto import tqdm

    from .distillation_data_pipeline import (
        distillation_collate_fn
    )

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    if microbatch_size <= 0 or accumulation_steps <= 0:
        raise ValueError("Invalid batch configuration")

    effective_batch_size = (
        microbatch_size * accumulation_steps
    )

    # 1. Deterministic sample ordering
    indices = list(range(len(dataset)))

    random.Random(seed).shuffle(indices)

    batch_starts = list(
        range(
            0,
            len(indices),
            effective_batch_size
        )
    )

    total_steps = len(batch_starts)

    if not 0 <= start_step <= total_steps:
        raise ValueError("Invalid start_step")

    if max_steps is not None and max_steps < 0:
        raise ValueError("Invalid max_steps")

    # 2. Restore cumulative counters
    processed_samples = min(
        start_step * effective_batch_size,
        len(dataset)
    )

    processed_tokens = sum(
        dataset[index]["input_ids"].numel()

        for index in indices[:processed_samples]
    )

    remaining_starts = batch_starts[start_step:]

    if max_steps is not None:

        remaining_starts = remaining_starts[:max_steps]

    history = []

    progress = tqdm(
        remaining_starts,
        initial=start_step,
        total=start_step + len(remaining_starts),
        desc="Accumulated distillation",
        disable=not show_progress
    )

    # 3. Effective batch loop
    for step, start in enumerate(
        progress,
        start=start_step + 1
    ):

        sample_indices = indices[
            start:start + effective_batch_size
        ]

        # Split effective batch into microbatches
        microbatches = []

        for offset in range(
            0,
            len(sample_indices),
            microbatch_size
        ):

            microbatch_indices = sample_indices[
                offset:offset + microbatch_size
            ]

            samples = [
                dataset[index]
                for index in microbatch_indices
            ]

            microbatch = distillation_collate_fn(
                samples,
                pad_token_id=pad_token_id
            )

            microbatches.append(microbatch)

        # 4. One accumulated update
        metrics = distillation_accumulated_train_step(
            model=model,
            microbatches=microbatches,
            optimizer=optimizer,
            diagnostic_token_ids=diagnostic_token_ids,
            temperature=temperature,
            alpha=alpha,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler
        )

        processed_samples += metrics["num_samples"]

        processed_tokens += metrics["num_input_tokens"]

        record = {
            "step": step,
            "sample_indices": sample_indices,
            "processed_samples": processed_samples,
            "processed_tokens": processed_tokens,
            "alpha": alpha,
            "temperature": temperature,
            **metrics
        }

        history.append(record)

        progress.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            hard=f"{metrics['hard_loss']:.4f}",
            kd=f"{metrics['kd_loss']:.4f}",
            acc=f"{metrics['accuracy']:.3f}",
            grad=f"{metrics['grad_norm']:.3f}"
        )

        if checkpoint_callback is not None:

            checkpoint_callback(
                model,
                optimizer,
                record
            )

    return pd.DataFrame(history)


@torch.no_grad()
def load_adapter_checkpoint(model, checkpoint_path):

    adapter_state = load_peft_weights(
        str(checkpoint_path),
        device="cpu"
    )

    result = set_peft_model_state_dict(
        model,
        adapter_state,
        adapter_name="default"
    )

    assert not result.unexpected_keys, (
        result.unexpected_keys
    )

    model.zero_grad(set_to_none=True)

    model.eval()

    return model
