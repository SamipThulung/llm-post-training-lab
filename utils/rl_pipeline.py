import torch

from utils.data_pipeline import (
    format_grpo_sample,
    tokenize_batch
)

from utils.generation import (
    generate_group,
    create_completion_mask,
    get_completion_log_probs
)


from utils.math_utils import compute_advantages


from utils.model_pipeline import (
    grpo_loss_fn,
    compute_prob_ratio,
    compute_kl,
    reference_policy_context,
    sapo_loss_function,
    activate_policy
)

import time

from utils.reward_pipeline import (
    extract_diagnostic_answer,
    extract_answer,
    format_checker,
    reward_fn
)
import pandas as pd

from tqdm.auto import tqdm

import random
import numpy as np

from contextlib import contextmanager


@contextmanager
def preserve_rng_state():

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()

    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )

    try:

        yield

    finally:

        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)

        if cuda_state is not None:

            torch.cuda.set_rng_state_all(cuda_state)

@torch.no_grad()
def prepare_rollout_batch(
    model,
    tokenizer,
    samples,
    group_size=8,
    max_new_tokens=512
):

    # 1. Activate current policy
    activate_policy(
        model,
        adapter_name="default",
        trainable=True
    )

    model.eval()

    device = next(model.parameters()).device

    # 2. Format raw dataset samples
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

    # 3. Tokenize prompts
    batch = tokenize_batch(
        prompts,
        tokenizer,
        add_generation_prompt=True
    )

    B, P = batch["input_ids"].shape

    G = group_size

    # 4. Generate rollout group
    (
        expanded_batch,
        output_ids,
        completion_ids,
        grouped_responses
    ) = generate_group(
        model=model,
        tokenizer=tokenizer,
        batch=batch,
        group_size=G,
        max_new_tokens=max_new_tokens
    )

    T = completion_ids.shape[-1]

    # 5. Move tensors to policy device
    expanded_batch = {
        key: value.to(device)
        for key, value in expanded_batch.items()
    }

    output_ids = output_ids.to(device)

    completion_ids = completion_ids.to(device)

    # 6. Create completion mask
    completion_mask = create_completion_mask(
        completion_ids,
        model.generation_config.eos_token_id
    ).bool()

    # 7. Calculate rewards
    rewards = torch.tensor(
        [
            [
                reward_fn(response, answer)
                for response in responses
            ]
            for responses, answer in zip(
                grouped_responses,
                answers
            )
        ],
        dtype=torch.float32,
        device=device
    )

    # [B, G]
    # 8. Calculate group-relative advantages
    advantages = compute_advantages(rewards)

    # [B, G]
    # 9. Return rollout data
    return {
        "prompts": prompts,
        "answers": answers,
        "expanded_batch": expanded_batch,
        "output_ids": output_ids,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "grouped_responses": grouped_responses,
        "rewards": rewards,
        "advantages": advantages,
        "B": B,
        "G": G,
        "P": P,
        "T": T
    }

@torch.no_grad()
def compute_rollout_log_probs(
    model,
    rollout,
    response_microbatch_size=1
):

    B = rollout["B"]
    G = rollout["G"]
    T = rollout["T"]

    if response_microbatch_size < 1:
        raise ValueError(
            "response_microbatch_size must be positive"
        )

    output_ids = rollout["output_ids"]

    prompt_attention_mask = (
        rollout["expanded_batch"]["attention_mask"]
    )

    completion_mask = rollout["completion_mask"]

    log_prob_list = []

    # Iterate through flattened responses.
    for start in range(
        0,
        B * G,
        response_microbatch_size
    ):

        end = min(
            start + response_microbatch_size,
            B * G
        )

        log_probs = get_completion_log_probs(
            model=model,
            output_ids=output_ids[start:end],
            prompt_attention_mask=(
                prompt_attention_mask[start:end]
            ),
            completion_mask=completion_mask[start:end]
        )

        # [microbatch_size, T]
        log_prob_list.append(log_probs.detach())

    # [B*G, T]
    flat_log_probs = torch.cat(
        log_prob_list,
        dim=0
    )

    # [B, G, T]
    grouped_log_probs = flat_log_probs.reshape(
        B, G, T
    )

    return grouped_log_probs

@torch.no_grad()
def prepare_policy_log_probs(
    model,
    rollout,
    response_microbatch_size=1
):

    # 1. Activate the current policy
    activate_policy(
        model,
        adapter_name="default",
        trainable=True
    )

    model.eval()

    # 2. Snapshot old-policy log-probs
    old_log_probs = compute_rollout_log_probs(
        model=model,
        rollout=rollout,
        response_microbatch_size=(
            response_microbatch_size
        )
    )

    # 3. Score responses with frozen reference
    with reference_policy_context(model):

        reference_log_probs = compute_rollout_log_probs(
            model=model,
            rollout=rollout,
            response_microbatch_size=(
                response_microbatch_size
            )
        )

    # Context exit restores the current adapter.
    return {
        "old_log_probs": old_log_probs,
        "reference_log_probs": reference_log_probs
    }

def grpo_backward(
    model,
    rollout,
    policy_log_probs,
    response_microbatch_size=1,
    epsilon=0.2,
    beta=0.04,
    algorithm="grpo",
    tau_pos=1.0,
    tau_neg=1.05
):
    if algorithm not in ("grpo", "sapo"):
        raise ValueError(f"Unknown algorithm: {algorithm}")

    if algorithm == "sapo" and not (
        0 < tau_pos <= tau_neg
    ):
        raise ValueError(
            "SAPO requires 0 < tau_pos <= tau_neg"
        )

    # 1. Extract dimensions
    B = rollout["B"]
    G = rollout["G"]
    T = rollout["T"]

    N = B * G

    if response_microbatch_size < 1:
        raise ValueError(
            "response_microbatch_size must be positive"
        )

    # 2. Activate current adapter
    activate_policy(
        model,
        adapter_name="default",
        trainable=True
    )

    model.eval()

    # 3. Flatten rollout tensors
    output_ids = rollout["output_ids"]

    prompt_attention_mask = (
        rollout["expanded_batch"]["attention_mask"]
    )

    completion_mask = rollout["completion_mask"]

    # 4. Flatten policy snapshots
    flat_old = policy_log_probs[
        "old_log_probs"
    ].detach().reshape(N, T)

    flat_ref = policy_log_probs[
        "reference_log_probs"
    ].detach().reshape(N, T)

    flat_advantages = rollout[
        "advantages"
    ].detach().reshape(N)

    # 5. Initialize metrics
    accumulated_loss = 0.0

    ratio_list = []

    kl_list = []

    current_log_prob_list = []

    # 6. Iterate over response microbatches
    for start in range(
        0,
        N,
        response_microbatch_size
    ):

        end = min(
            start + response_microbatch_size,
            N
        )

        M = end - start

        # 7. Differentiable current policy forward
        current_lp = get_completion_log_probs(
            model=model,
            output_ids=output_ids[start:end],
            prompt_attention_mask=(
                prompt_attention_mask[start:end]
            ),
            completion_mask=completion_mask[start:end]
        )

        # current_lp: [M, T]
        old_lp = flat_old[start:end]

        ref_lp = flat_ref[start:end]

        adv = flat_advantages[start:end]

        mask = completion_mask[start:end]

        # 8. Compute selected policy loss
        loss_inputs = {
            "current_log_probs": current_lp.unsqueeze(0),
            "old_log_probs": old_lp.unsqueeze(0),
            "ref_log_probs": ref_lp.unsqueeze(0),
            "advantages": adv.unsqueeze(0),
            "completion_mask": mask.unsqueeze(0),
            "beta": beta
        }

        if algorithm == "grpo":

            microbatch_loss = grpo_loss_fn(
                **loss_inputs,
                epsilon=epsilon
            )

        else:

            microbatch_loss = sapo_loss_function(
                **loss_inputs,
                tau_pos=tau_pos,
                tau_neg=tau_neg
            )

        # 9. Weight by microbatch size
        scaled_loss = microbatch_loss * (M / N)

        if not torch.isfinite(scaled_loss):
            raise FloatingPointError(
                "Non-finite GRPO loss"
            )

        # 10. Accumulate gradients
        scaled_loss.backward()

        accumulated_loss += scaled_loss.item()

        # 11. Record detached metrics
        with torch.no_grad():

            ratio = compute_prob_ratio(
                current_lp,
                old_lp
            )

            kl = compute_kl(
                current_lp,
                ref_lp
            )

            ratio_list.append(ratio.detach())

            kl_list.append(kl.detach())

            current_log_prob_list.append(
                current_lp.detach()
            )

        # 12. Release microbatch graph
        del current_lp
        del microbatch_loss
        del scaled_loss

    # 13. Restore [B, G, T] shapes
    current_log_probs = torch.cat(
        current_log_prob_list,
        dim=0
    ).reshape(B, G, T)

    ratios = torch.cat(
        ratio_list,
        dim=0
    ).reshape(B, G, T)

    kl_values = torch.cat(
        kl_list,
        dim=0
    ).reshape(B, G, T)

    return {
        "loss": accumulated_loss,
        "current_log_probs": current_log_probs,
        "ratios": ratios,
        "kl_values": kl_values
    }

def train_grpo_step(
    model,
    tokenizer,
    samples,
    optimizer,
    group_size=8,
    max_new_tokens=512,
    response_microbatch_size=1,
    epsilon=0.2,
    beta=0.04,
    max_grad_norm=1.0,
    scheduler=None,
    policy_updates_per_rollout=1,
    return_update_history=False,
    algorithm="grpo",
    tau_pos=1.0,
    tau_neg=1.05
):

    start_time = time.perf_counter()
    if (
        not isinstance(policy_updates_per_rollout, int)
        or policy_updates_per_rollout < 1
    ):
        raise ValueError(
            "policy_updates_per_rollout must be a positive integer."
        )

    # 1. Clear gradients
    optimizer.zero_grad(set_to_none=True)

    learning_rate = optimizer.param_groups[0]["lr"]

    # 2. Generate rollout
    rollout = prepare_rollout_batch(
        model=model,
        tokenizer=tokenizer,
        samples=samples,
        group_size=group_size,
        max_new_tokens=max_new_tokens
    )

    # 3. Snapshot old/reference log-probs
    policy_log_probs = prepare_policy_log_probs(
        model=model,
        rollout=rollout,
        response_microbatch_size=(
            response_microbatch_size
        )
    )


    # 4. Collect trainable parameters
    trainable_params = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    B = rollout["B"]
    G = rollout["G"]
    T = rollout["T"]

    mask = rollout["completion_mask"].reshape(
        B, G, T
    ).bool()

    advantages = rollout["advantages"].unsqueeze(-1)

    update_history = []

    # 5. Reuse rollout for policy updates
    for update_idx in range(policy_updates_per_rollout):

        update_start_time = time.perf_counter()

        update_lr = optimizer.param_groups[0]["lr"]

        optimizer.zero_grad(set_to_none=True)

        # Recompute current policy and gradients
        backward_results = grpo_backward(
            model=model,
            rollout=rollout,
            policy_log_probs=policy_log_probs,
            response_microbatch_size=response_microbatch_size,
            epsilon=epsilon,
            beta=beta,
            algorithm=algorithm,
            tau_pos=tau_pos,
            tau_neg=tau_neg
        )

        # Clip accumulated gradients.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_params,
            max_norm=max_grad_norm,
            error_if_nonfinite=True
        )

        # Update current policy.
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        optimizer.zero_grad(set_to_none=True)

        # Record update metrics
        with torch.no_grad():

            ratios = backward_results["ratios"]

            kl_values = backward_results["kl_values"]

            valid_ratios = ratios[mask]

            valid_kl = kl_values[mask]

            outside_clip = (
                (ratios < 1.0 - epsilon)
                | (ratios > 1.0 + epsilon)
            )

            active_clip = (
                (
                    (ratios > 1.0 + epsilon)
                    & (advantages > 0)
                )
                |
                (
                    (ratios < 1.0 - epsilon)
                    & (advantages < 0)
                )
            )
            if algorithm == "sapo":
                tau = torch.where(
                    advantages > 0,
                    tau_pos,
                    tau_neg
                )

                sigmoid_values = torch.sigmoid(
                    tau * (ratios - 1)
                )

                gate_derivative = (
                    4 * sigmoid_values * (1 - sigmoid_values)
                )

                mean_gate_derivative = (
                    gate_derivative[mask].mean().item()
                )

                min_gate_derivative = (
                    gate_derivative[mask].min().item()
                )

            else:

                mean_gate_derivative = None
                min_gate_derivative = None

            update_history.append({
                "policy_update": update_idx + 1,

                "loss": backward_results["loss"],

                "mean_ratio": valid_ratios.mean().item(),

                "min_ratio": valid_ratios.min().item(),

                "max_ratio": valid_ratios.max().item(),

                "mean_kl": valid_kl.mean().item(),

                "grad_norm": grad_norm.item(),

                "learning_rate": update_lr,

                "next_learning_rate":
                    optimizer.param_groups[0]["lr"],

                "update_time":
                    time.perf_counter() - update_start_time,
                "algorithm": algorithm,
                "clip_fraction":
                    outside_clip[mask].float().mean().item(),

                "active_clip_fraction": (
                    active_clip[mask].float().mean().item()
                    if algorithm == "grpo"
                    else None
                ),

                "mean_gate_derivative": mean_gate_derivative,

                "min_gate_derivative": min_gate_derivative,
            })

    # 6. Aggregate rollout metrics
    with torch.no_grad():

        B = rollout["B"]
        G = rollout["G"]
        T = rollout["T"]

        rewards = rollout["rewards"]

        mask = rollout["completion_mask"].reshape(
            B, G, T
        ).bool()

        ratios = backward_results["ratios"]

        kl_values = backward_results["kl_values"]

        valid_ratios = ratios[mask]

        valid_kl = kl_values[mask]

        diagnostic_correct = torch.tensor(
            [
                [
                    extract_diagnostic_answer(response)
                    == answer
                    for response in responses
                ]
                for responses, answer in zip(
                    rollout["grouped_responses"],
                    rollout["answers"]
                )
            ],
            dtype=torch.bool
        )

        strict_correct = torch.tensor(
            [
                [
                    extract_answer(response) == answer
                    for response in responses
                ]
                for responses, answer in zip(
                    rollout["grouped_responses"],
                    rollout["answers"]
                )
            ],
            dtype=torch.bool
        )

        format_valid = torch.tensor(
            [
                [
                    format_checker(response)
                    for response in responses
                ]
                for responses in rollout[
                    "grouped_responses"
                ]
            ],
            dtype=torch.bool
        )

        mixed_reward_groups = (
            rewards.amax(dim=-1)
            != rewards.amin(dim=-1)
        )

        outside_clip = (
            (valid_ratios < 1.0 - epsilon)
            | (valid_ratios > 1.0 + epsilon)
        )

        completion_lengths = mask.sum(dim=-1)

        metrics = {
            "loss": backward_results["loss"],

            "mean_reward":
                rewards.mean().item(),

            "reward_std":
                rewards.std(
                    dim=-1,
                    unbiased=False
                ).mean().item(),

            "diagnostic_accuracy":
                diagnostic_correct.float().mean().item(),

            "strict_accuracy":
                strict_correct.float().mean().item(),

            "format_accuracy":
                format_valid.float().mean().item(),

            "pass_at_g":
                diagnostic_correct.any(
                    dim=-1
                ).float().mean().item(),

            "mixed_reward_fraction":
                mixed_reward_groups.float().mean().item(),

            "mean_kl":
                valid_kl.mean().item(),

            "mean_ratio":
                valid_ratios.mean().item(),

            "min_ratio":
                valid_ratios.min().item(),

            "max_ratio":
                valid_ratios.max().item(),

            "clip_fraction":
                outside_clip.float().mean().item(),

            "grad_norm":
                grad_norm.item(),

            "mean_completion_length":
                completion_lengths.float().mean().item(),

            "max_completion_length":
                completion_lengths.max().item(),

            "learning_rate":
                learning_rate,

            "next_learning_rate":
                optimizer.param_groups[0]["lr"],

            "num_prompts": B,

            "num_responses": B * G,

            "step_time":
                time.perf_counter() - start_time,
            "algorithm": algorithm,

            "policy_updates_per_rollout":
                policy_updates_per_rollout,

            "num_optimizer_updates":
                len(update_history),

            "active_clip_fraction":
                update_history[-1]["active_clip_fraction"],

            "mean_gate_derivative":
                update_history[-1]["mean_gate_derivative"],

            "min_gate_derivative":
                update_history[-1]["min_gate_derivative"],

            "mean_update_loss":
                sum(
                    update["loss"]
                    for update in update_history
                ) / len(update_history),
        }

    if return_update_history:
        return metrics, update_history

    return metrics

def train_grpo_epoch(
    model,
    tokenizer,
    df,
    optimizer,
    prompt_batch_size=1,
    group_size=8,
    max_new_tokens=512,
    response_microbatch_size=1,
    epsilon=0.2,
    beta=0.04,
    max_grad_norm=1.0,
    scheduler=None,
    seed=42,
    max_steps=None,
    policy_updates_per_rollout=1,
    algorithm="grpo",
    tau_pos=1.0,
    tau_neg=1.05,
    return_update_history=False
):

    if prompt_batch_size < 1:
        raise ValueError(
            "prompt_batch_size must be positive"
        )

    if max_steps is not None and max_steps < 1:
        raise ValueError(
            "max_steps must be positive"
        )

    if len(df) == 0:
        raise ValueError("Training dataset is empty")

    # 1. Shuffle training prompts
    shuffled_df = df.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    # 2. Count rollout steps
    total_steps = (
        len(shuffled_df)
        + prompt_batch_size - 1
    ) // prompt_batch_size

    if max_steps is not None:

        total_steps = min(
            total_steps,
            max_steps
        )

    # 3. Initialize training history
    history = []
    policy_update_history = []

    optimizer_step = 0

    processed_prompts = 0

    processed_responses = 0

    cumulative_reward = 0.0

    cumulative_correct = 0.0

    cumulative_mixed_groups = 0.0

    progress_bar = tqdm(
        range(total_steps),
        desc=f"{algorithm.upper()} training")

    # 4. Iterate through prompt batches
    for step in progress_bar:

        start = step * prompt_batch_size

        end = min(
            start + prompt_batch_size,
            len(shuffled_df)
        )

        samples = shuffled_df.iloc[
            start:end
        ].to_dict("records")


        # 5. Optimize on one rollout
        metrics, update_history = train_grpo_step(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            optimizer=optimizer,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            response_microbatch_size=response_microbatch_size,
            epsilon=epsilon,
            beta=beta,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler,
            policy_updates_per_rollout=policy_updates_per_rollout,
            return_update_history=True,
            algorithm=algorithm,
            tau_pos=tau_pos,
            tau_neg=tau_neg
        )

        # Record individual optimizer updates.
        for update in update_history:

            optimizer_step += 1

            policy_update_history.append({
                **update,
                "rollout_step": step + 1,
                "optimizer_step": optimizer_step
            })

        # 6. Update cumulative statistics
        num_prompts = metrics["num_prompts"]

        num_responses = metrics["num_responses"]

        processed_prompts += num_prompts

        processed_responses += num_responses

        cumulative_reward += (
            metrics["mean_reward"]
            * num_responses
        )

        cumulative_correct += (
            metrics["diagnostic_accuracy"]
            * num_responses
        )

        cumulative_mixed_groups += (
            metrics["mixed_reward_fraction"]
            * num_prompts
        )

        # 7. Calculate running metrics
        running_reward = (
            cumulative_reward
            / processed_responses
        )

        running_accuracy = (
            cumulative_correct
            / processed_responses
        )

        running_mixed_fraction = (
            cumulative_mixed_groups
            / processed_prompts
        )

        # 8. Store step history
        metrics.update({

            "rollout_step": step + 1,

            "optimizer_step": optimizer_step,

            "algorithm": algorithm,

            "processed_prompts":
                processed_prompts,

            "processed_responses":
                processed_responses,

            "running_reward":
                running_reward,

            "running_accuracy":
                running_accuracy,

            "running_mixed_reward_fraction":
                running_mixed_fraction
        })

        history.append(metrics)

        # 9. Update progress bar
        progress_bar.set_postfix({

            "reward":
                f"{running_reward:.3f}",

            "acc":
                f"{running_accuracy:.3f}",

            "mixed":
                f"{running_mixed_fraction:.3f}",

            "kl":
                f"{metrics['mean_kl']:.4f}",

            "grad":
                f"{metrics['grad_norm']:.3f}"
        })

    history_df = pd.DataFrame(history)

    if return_update_history:

        return (
            history_df,
            pd.DataFrame(policy_update_history)
        )

    return history_df

