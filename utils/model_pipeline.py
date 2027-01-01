"""LoRA policy activation, SFT, GRPO/SAPO objectives and checkpoint utilities."""

from pathlib import Path
import random
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
import pandas as pd
import numpy as np

from utils.math_utils import compute_prob_ratio, compute_kl
from utils.data_pipeline import collate_fn, format_grpo_sample, tokenize_batch
from utils.generation import model_generate, create_completion_mask
from utils.reward_pipeline import (
    reward_fn,
    extract_diagnostic_answer,
    format_checker,
    extract_answer,
)


def activate_policy(
    model,
    adapter_name,
    trainable=False
):

    if adapter_name not in model.peft_config:

        raise ValueError(
            f"Unknown adapter: {adapter_name}"
        )

    if adapter_name == "reference" and trainable:

        raise ValueError(
            "Reference policy must remain frozen."
        )

    model.set_adapter(adapter_name)

    for name, param in model.named_parameters():

        is_active_lora = (
            "lora_" in name
            and f".{adapter_name}." in name
        )

        param.requires_grad_(
            trainable and is_active_lora
        )

    return model


@contextmanager
def reference_policy_context(
    model,
    current_adapter="default",
    reference_adapter="reference"
):

    previous_training_mode = model.training

    try:

        activate_policy(
            model,
            adapter_name=reference_adapter,
            trainable=False
        )

        model.eval()

        with torch.no_grad():

            yield model

    finally:

        activate_policy(
            model,
            adapter_name=current_adapter,
            trainable=True
        )

        model.train(previous_training_mode)


def grpo_loss_fn(
    current_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    completion_mask,
    epsilon=0.2,
    beta=0.04):


    # 1. Probability ratio [B, G, T]
    ratio = compute_prob_ratio(
        current_log_probs,
        old_log_probs
    )

    # 2. Clipped ratio
    clipped_ratio = torch.clamp(
        ratio,
        1 - epsilon,
        1 + epsilon
    )

    # 3. Broadcast response advantages [B, G, 1]
    advantages = advantages.detach().unsqueeze(-1)

    # 4. Policy objective
    objective = torch.minimum(
        ratio * advantages,
        clipped_ratio * advantages
    )

    # 5. KL regularization
    kl = compute_kl(
        current_log_probs,
        ref_log_probs
    )

    # 6. Token-level loss
    token_loss = -objective + beta * kl

    # 7. Masked token mean [B, G]
    response_loss = (
        (token_loss * completion_mask).sum(dim=-1)
        / completion_mask.sum(dim=-1).clamp(min=1)
    )

    # 8. Average over responses and prompts
    loss = response_loss.mean()

    return loss

def soft_gate(ratio, tau):

    # ratio: [B, G, T]
    # tau: scalar or [B, G, 1]
    x = tau * (ratio - 1)
    # Center gate at ratio = 1.
    gate = torch.sigmoid(x)
    # Unit derivative at ratio = 1.
    soft_ratio = (4 / tau) * gate
    return soft_ratio

def sapo_loss_function(
    current_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    completion_mask,
    tau_pos=1.0,
    tau_neg=1.05,
    beta=0.04
):

    # B: prompts, G: responses per prompt, T: completion length.
    # 1. Probability ratio [B, G, T]
    ratio = compute_prob_ratio(
        current_log_probs,
        old_log_probs
    )
    # 2. Broadcast advantages [B, G, 1]
    advantages = advantages.detach().unsqueeze(-1)
        # 3. Select temperature by advantage sign
    tau = torch.where(
        advantages > 0,
        tau_pos,
        tau_neg
    )
        # 4. Apply soft gate
    soft_ratio = soft_gate(ratio, tau)
    # 5. Policy objective
    objective = soft_ratio * advantages
    # 6. KL regularization
    kl = compute_kl(
        current_log_probs,
        ref_log_probs
    )
    # 7. Token-level loss
    token_loss = -objective + beta * kl
    # 8. Masked token mean [B, G]
    response_loss = (
        (token_loss * completion_mask).sum(dim=-1)
        / completion_mask.sum(dim=-1).clamp(min=1)
    )
        # 9. Average over responses and prompts
    loss = response_loss.mean()

    return loss

def sft_loss_fn(logits, labels):

    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]

    # Select only supervised positions.
    valid_mask = shifted_labels != -100

    valid_logits = shifted_logits[valid_mask]
    valid_labels = shifted_labels[valid_mask]

    if valid_labels.numel() == 0:
        raise ValueError("No supervised tokens found.")

    loss = F.cross_entropy(
        valid_logits.float(),
        valid_labels
    )

    return loss

def configure_lora(model):

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ]
    )

    model = get_peft_model(model, config)

    return model

@torch.no_grad()
def compute_sft_metrics(
    logits,
    labels,
    class_token_ids,
    return_diagnostics=False
):

    B = labels.shape[0]
    V = logits.shape[-1]

    # 1. Causal shifting
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]


    # 2. Select supervised tokens
    valid_mask = shifted_labels != -100

    # Require seven supervised answer tokens.
    if not (valid_mask.sum(dim=-1) == 7).all():

        raise ValueError(
            "Expected 7 supervised tokens per sample."
        )

    valid_logits = shifted_logits[valid_mask]
    valid_labels = shifted_labels[valid_mask]


    # 3. Compute individual token losses
    token_losses = F.cross_entropy(
        valid_logits.float(),
        valid_labels,
        reduction="none"
    )

    # Reshape by sample.
    token_losses = token_losses.reshape(B, 7)

    valid_logits = valid_logits.reshape(B, 7, V)
    valid_labels = valid_labels.reshape(B, 7)


    # 4. Separate diagnosis and format losses
    class_losses = token_losses[:, 4]

    format_losses = token_losses[
        :, [0, 1, 2, 3, 5, 6]
    ]

    # Correct diagnosis probability over full vocabulary.
    class_probs = torch.exp(-class_losses)


    # 5. Extract diagnosis logits and targets
    class_logits = valid_logits[:, 4, :]
    class_targets = valid_labels[:, 4]

    # Full-vocabulary predictions.
    predicted_ids = class_logits.argmax(dim=-1)

    class_token_ids = torch.as_tensor(
        class_token_ids,
        device=logits.device,
        dtype=torch.long
    )

    # Restricted C1-C8 logits.
    restricted_logits = class_logits[
        :, class_token_ids
    ]

    restricted_indices = restricted_logits.argmax(
        dim=-1
    )

    restricted_ids = class_token_ids[
        restricted_indices
    ]


    # 6. Original sft metrics
    metrics = {
        "sft_loss": token_losses.mean().item(),

        "class_loss": class_losses.mean().item(),

        "format_loss": format_losses.mean().item(),

        "class_probability": class_probs.mean().item(),

        "teacher_forced_accuracy": (
            predicted_ids == class_targets
        ).float().mean().item(),

        "restricted_accuracy": (
            restricted_ids == class_targets
        ).float().mean().item(),

        "predicted_ids": predicted_ids.tolist(),

        "restricted_ids": restricted_ids.tolist(),

        "target_ids": class_targets.tolist(),

        "token_losses": token_losses.tolist()
    }

    if not return_diagnostics:
        return metrics


    # 7. Full-vocabulary probabilities
    full_log_probs = F.log_softmax(
        class_logits.float(),
        dim=-1
    )

    full_class_probs = (
        full_log_probs[:, class_token_ids].exp()
    )

    class_probability_mass = full_class_probs.sum(
        dim=-1
    )


    # 8. Restricted class probabilities
    restricted_logits = restricted_logits.float()

    restricted_log_probs = F.log_softmax(
        restricted_logits,
        dim=-1
    )

    restricted_probs = restricted_log_probs.exp()


    # 9. Target class indices
    target_mask = (
        class_targets.unsqueeze(-1)
        == class_token_ids.unsqueeze(0)
    )

    if not (target_mask.sum(dim=-1) == 1).all():

        raise ValueError(
            "Invalid target class token."
        )

    target_indices = target_mask.long().argmax(
        dim=-1
    )

    batch_indices = torch.arange(
        B,
        device=logits.device
    )


    # 10. Correct-class probability and cross-entropy
    correct_class_probability = restricted_probs[
        batch_indices,
        target_indices
    ]

    restricted_ce = -restricted_log_probs[
        batch_indices,
        target_indices
    ]


    # 11. Correct-class rank
    sorted_indices = torch.argsort(
        restricted_logits,
        dim=-1,
        descending=True,
        stable=True
    )

    correct_class_rank = (
        sorted_indices
        == target_indices.unsqueeze(-1)
    ).long().argmax(dim=-1) + 1


    # 12. Class entropy
    class_entropy = -(
        restricted_probs
        * restricted_log_probs
    ).sum(dim=-1)


    # 13. Logit margin
    competitor_logits = restricted_logits.clone()

    # Mask the target when finding the strongest competitor.
    competitor_logits[
        batch_indices,
        target_indices
    ] = -torch.inf

    correct_logits = restricted_logits[
        batch_indices,
        target_indices
    ]

    strongest_competitor_logits = (
        competitor_logits.max(dim=-1).values
    )

    logit_margin = (
        correct_logits
        - strongest_competitor_logits
    )


    # 14. Store per-sample diagnostics
    metrics["diagnostics"] = {

        "class_logits": (
            restricted_logits.tolist()
        ),

        "full_class_probs": (
            full_class_probs.tolist()
        ),

        "restricted_probs": (
            restricted_probs.tolist()
        ),

        "target_indices": (
            target_indices.tolist()
        ),

        "predicted_indices": (
            restricted_indices.tolist()
        ),

        "correct_class_probability": (
            correct_class_probability.tolist()
        ),

        "restricted_cross_entropy": (
            restricted_ce.tolist()
        ),

        "full_cross_entropy": (
            class_losses.tolist()
        ),

        "class_probability_mass": (
            class_probability_mass.tolist()
        ),

        "correct_class_rank": (
            correct_class_rank.tolist()
        ),

        "class_entropy": (
            class_entropy.tolist()
        ),

        "logit_margin": (
            logit_margin.tolist()
        ),

        "top_1_correct": (
            correct_class_rank <= 1
        ).tolist(),

        "top_2_correct": (
            correct_class_rank <= 2
        ).tolist(),

        "top_3_correct": (
            correct_class_rank <= 3
        ).tolist()
    }

    return metrics

@torch.no_grad()
def evaluate_sft_metrics(
    model,
    tokenizer,
    df,
    class_token_ids
):

    model.eval()

    device = next(model.parameters()).device

    results = []

    for sample in df.to_dict("records"):

        batch = collate_fn(
            [sample],
            tokenizer
        )

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False
        )

        metrics = compute_sft_metrics(
            outputs.logits,
            batch["labels"],
            class_token_ids
        )

        results.append({
            "ground_truth": sample["answer"],

            "sft_loss": metrics["sft_loss"],

            "class_loss": metrics["class_loss"],

            "format_loss": metrics["format_loss"],

            "class_probability": metrics["class_probability"],

            "teacher_forced_accuracy":
                metrics["teacher_forced_accuracy"],

            "restricted_accuracy":
                metrics["restricted_accuracy"],

            "predicted_token": tokenizer.decode(
                metrics["predicted_ids"]
            ),

            "restricted_prediction": "C" + tokenizer.decode(
                metrics["restricted_ids"]
            )
        })

        del outputs

    return pd.DataFrame(results)

def configure_optimizer(model, lr=2e-4):

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )

    return optimizer

def sft_forward(model, batch):

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False
    )

    logits = outputs.logits

    loss = sft_loss_fn(
        logits,
        batch["labels"]
    )

    return loss

def sft_train_step(
    model,
    batch,
    optimizer,
    max_grad_norm=1.0
):

    model.train()

    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    loss = sft_forward(model, batch)

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite SFT loss.")

    # Backward pass
    loss.backward()

    # Gradient clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        max_norm=max_grad_norm,
        error_if_nonfinite=True
    )

    # Parameter update
    optimizer.step()

    return {
        "loss": loss.item(),
        "grad_norm": grad_norm.item()
    }

def train_sft_epoch(
    model,
    tokenizer,
    df,
    optimizer,
    seed=42,
    max_grad_norm=1.0,
    accumulation_steps=8,
    scheduler=None
):

    if accumulation_steps < 1:
        raise ValueError(
            "accumulation_steps must be at least 1."
        )

    model.train()

    device = next(model.parameters()).device

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    shuffled_df = df.sample(
        frac=1.0,
        random_state=seed
    )

    samples = shuffled_df.to_dict("records")

    results = []

    for start in range(
        0,
        len(samples),
        accumulation_steps
    ):

        group = samples[
            start:start + accumulation_steps
        ]

        group_size = len(group)

        optimizer.zero_grad(set_to_none=True)

        group_loss = 0.0

        for sample in group:

            batch = collate_fn(
                [sample],
                tokenizer
            )

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            loss = sft_forward(model, batch)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite SFT loss."
                )

            group_loss += loss.item()

            scaled_loss = loss / group_size

            scaled_loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_params,
            max_norm=max_grad_norm,
            error_if_nonfinite=True
        )

        # Learning rate used for this update
        lr_used = optimizer.param_groups[0]["lr"]

        optimizer.step()

        # Advance scheduler
        if scheduler is not None:
            scheduler.step()

        # Learning rate for the next update
        next_lr = optimizer.param_groups[0]["lr"]

        results.append({
            "optimizer_step": len(results) + 1,
            "group_size": group_size,
            "loss": group_loss / group_size,
            "grad_norm": grad_norm.item(),
            "learning_rate": lr_used,
            "next_learning_rate": next_lr
        })

    return pd.DataFrame(results)


def save_sft_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    checkpoint_dir,
    epoch,
    global_step,
    training_config
):

    checkpoint_dir = Path(checkpoint_dir)

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save LoRA adapter
    model.save_pretrained(checkpoint_dir)

    # Save tokenizer
    tokenizer.save_pretrained(checkpoint_dir)

    # Save training state
    training_state = {
        "epoch": epoch,
        "global_step": global_step,

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "training_config": training_config,

        "python_rng_state":
            random.getstate(),

        "numpy_rng_state":
            np.random.get_state(),

        "torch_rng_state":
            torch.get_rng_state(),

        "cuda_rng_state":
            torch.cuda.get_rng_state_all()
    }

    torch.save(
        training_state,
        checkpoint_dir / "training_state.pt"
    )

    return checkpoint_dir


def load_sft_checkpoint(
    model,
    optimizer,
    scheduler,
    checkpoint_dir
):

    checkpoint_dir = Path(checkpoint_dir)

    # 1. Load training state
    training_state = torch.load(
        checkpoint_dir / "training_state.pt",
        map_location="cpu",
        weights_only=False
    )

    # 2. Load LoRA adapter weights
    adapter_weights = load_peft_weights(
        str(checkpoint_dir),
        device="cpu"
    )

    set_peft_model_state_dict(
        model,
        adapter_weights,
        adapter_name="default"
    )

    # 3. Restore optimizer
    optimizer.load_state_dict(
        training_state["optimizer_state_dict"]
    )

    # 4. Restore scheduler
    scheduler.load_state_dict(
        training_state["scheduler_state_dict"]
    )

    # 5. Restore random states
    random.setstate(
        training_state["python_rng_state"]
    )

    np.random.set_state(
        training_state["numpy_rng_state"]
    )

    torch.set_rng_state(
        training_state["torch_rng_state"]
    )

    torch.cuda.set_rng_state_all(
        training_state["cuda_rng_state"]
    )

    # 6. Restore training progress
    return {
        "epoch": training_state["epoch"],
        "global_step": training_state["global_step"],
        "training_config": training_state["training_config"]
    }
def evaluate(
    model,
    tokenizer,
    df,
    batch_size=4,
    max_new_tokens=512
):

    model.eval()

    results = []

    eos_token_ids = model.generation_config.eos_token_id

    # Iterate through the dataset
    for start in range(0, len(df), batch_size):

        batch_df = df.iloc[start:start + batch_size]

        samples = [
            format_grpo_sample(row)
            for _, row in batch_df.iterrows()
        ]

        prompts = [s["prompt"] for s in samples]
        answers = [s["answer"] for s in samples]

        # Tokenize
        batch = tokenize_batch(
            prompts,
            tokenizer,
            add_generation_prompt=True,
        )

        # Generate
        output_ids, completion_ids, responses = model_generate(
            model,
            tokenizer,
            batch,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

        # Completion mask
        completion_mask = create_completion_mask(
            completion_ids,
            eos_token_ids
        )

        completion_lengths = completion_mask.sum(dim=-1)

        # Detect EOS
        eos_ids = torch.tensor(
            eos_token_ids,
            device=completion_ids.device
        )

        has_eos = torch.isin(
            completion_ids,
            eos_ids
        ).any(dim=-1)

        # Evaluate individual responses
        for i, response in enumerate(responses):

            ground_truth = answers[i]

            diagnostic_answer = extract_diagnostic_answer(
                response
            )

            strict_answer = extract_answer(response)

            results.append({
                "ground_truth": ground_truth,
                "predicted_answer": diagnostic_answer,
                "response": response,

                "diagnostic_correct": int(
                    diagnostic_answer == ground_truth
                ),

                "strict_correct": int(
                    strict_answer == ground_truth
                ),

                "format_valid": int(
                    format_checker(response)
                ),

                "reward": reward_fn(
                    response,
                    ground_truth
                ),

                "completion_length": int(
                    completion_lengths[i].item()
                ),

                "truncated": int(
                    not has_eos[i].item()
                    and completion_lengths[i].item()
                    >= max_new_tokens
                )
            })

        print(
            f"Evaluated {len(results)}/{len(df)} samples"
        )

    results_df = pd.DataFrame(results)

    # Aggregate metrics
    metrics = {
        "num_samples": len(results_df),

        "diagnostic_accuracy":
            results_df["diagnostic_correct"].mean(),

        "strict_accuracy":
            results_df["strict_correct"].mean(),

        "format_accuracy":
            results_df["format_valid"].mean(),

        "mean_reward":
            results_df["reward"].mean(),

        "mean_completion_length":
            results_df["completion_length"].mean(),

        "truncation_rate":
            results_df["truncated"].mean()
    }

    return metrics, results_df
