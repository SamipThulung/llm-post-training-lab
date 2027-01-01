"""Multi-turn trajectory rollouts, policy log probabilities and GRPO updates."""

import time

import torch
import pandas as pd
from tqdm.auto import tqdm

from utils.agent_pipeline import generate_agent_trajectory, get_action_log_probs
from utils.agent_reward_pipeline import compute_trajectory_reward
from utils.model_pipeline import grpo_loss_fn
from utils.math_utils import compute_prob_ratio, compute_kl


@torch.no_grad()
def generate_trajectory_group(
    model,
    tokenizer,
    question,
    ground_truth,
    group_size=4,
    max_turns=8,
    max_new_tokens=64,
    temperature=1.0,
    eps=1e-8
):

    if group_size < 2:
        raise ValueError("Group size must be at least 2")

    model.eval()

    start_time = time.perf_counter()

    trajectories = []
    reward_records = []

    # 1. Generate independent episodes
    for _ in range(group_size):

        trajectory = generate_agent_trajectory(
            model=model,
            tokenizer=tokenizer,
            question=question,
            max_turns=max_turns,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature
        )

        # 2. Calculate terminal reward
        reward_record = compute_trajectory_reward(
            trajectory=trajectory,
            ground_truth=ground_truth
        )

        trajectories.append(trajectory)
        reward_records.append(reward_record)

    # 3. Convert rewards to tensor
    rewards = torch.tensor(
        [
            record["reward"]
            for record in reward_records
        ],
        dtype=torch.float32
    )

    # 4. Calculate group-relative advantages
    reward_mean = rewards.mean()

    reward_std = rewards.std(unbiased=False)

    advantages = (
        rewards - reward_mean
    ) / (
        reward_std + eps
    )

    return {
        "trajectories": trajectories,
        "reward_records": reward_records,
        "rewards": rewards,
        "advantages": advantages,
        "mean_reward": reward_mean.item(),
        "reward_std": reward_std.item(),
        "mixed_reward_group": reward_std.item() > 0,
        "group_size": group_size,
        "rollout_time": time.perf_counter() - start_time
    }


@torch.no_grad()
def compute_trajectory_log_probs(
    model,
    trajectory
):

    trajectory_log_probs = []

    for turn in trajectory["turns"]:

        action_log_probs = get_action_log_probs(
            model=model,
            prompt_ids=turn["prompt_ids"],
            action_ids=turn["action_ids"]
        )

        trajectory_log_probs.append(
            action_log_probs.detach().cpu()
        )

    return trajectory_log_probs
@torch.no_grad()
def compute_group_log_probs(
    model,
    trajectories
):

    model.eval()

    return [
        compute_trajectory_log_probs(
            model=model,
            trajectory=trajectory
        )
        for trajectory in trajectories
    ]
@torch.no_grad()
def prepare_agent_rollout_log_probs(
    model,
    rollout
):

    start_time = time.perf_counter()

    model.eval()

    try:

        # Old policy: current adapter before optimization
        model.set_adapter("default")

        old_log_probs = compute_group_log_probs(
            model=model,
            trajectories=rollout["trajectories"]
        )

        # Frozen reference policy
        model.set_adapter("reference")

        ref_log_probs = compute_group_log_probs(
            model=model,
            trajectories=rollout["trajectories"]
        )

    finally:

        # Restore the trainable policy
        model.set_adapter("default")

        for name, parameter in model.named_parameters():

            if ".reference." in name:

                parameter.requires_grad_(False)

    rollout["old_log_probs"] = old_log_probs

    rollout["ref_log_probs"] = ref_log_probs

    rollout["log_prob_time"] = (
        time.perf_counter() - start_time
    )

    return rollout


def agent_grpo_backward(
    model,
    rollout,
    epsilon=0.2,
    beta=0.04
):

    model.eval()

    G = rollout["group_size"]

    accumulated_loss = 0.0

    ratio_values = []
    kl_values = []
    active_clip_values = []

    total_action_tokens = 0
    total_turns = 0

    # 1. Iterate through trajectories
    for g, trajectory in enumerate(
        rollout["trajectories"]
    ):

        N = trajectory["total_action_tokens"]

        if N <= 0:
            raise ValueError("Empty trajectory")

        advantage = rollout["advantages"][g]

        # 2. Iterate through actions
        for k, turn in enumerate(
            trajectory["turns"]
        ):

            # Score actions with gradients
            current_lp = get_action_log_probs(
                model=model,
                prompt_ids=turn["prompt_ids"],
                action_ids=turn["action_ids"]
            )

            device = current_lp.device

            old_lp = rollout["old_log_probs"][g][k].to(
                device
            )

            ref_lp = rollout["ref_log_probs"][g][k].to(
                device
            )

            A = current_lp.numel()

            assert current_lp.shape == old_lp.shape
            assert current_lp.shape == ref_lp.shape

            # 3. Adapt shapes for existing GRPO loss
            current_lp_3d = current_lp.view(1, 1, A)

            old_lp_3d = old_lp.view(1, 1, A)

            ref_lp_3d = ref_lp.view(1, 1, A)

            advantage_2d = advantage.to(device).view(1, 1)

            completion_mask = torch.ones_like(
                current_lp_3d
            )

            # 4. Compute action loss
            turn_loss = grpo_loss_fn(
                current_log_probs=current_lp_3d,
                old_log_probs=old_lp_3d,
                ref_log_probs=ref_lp_3d,
                advantages=advantage_2d,
                completion_mask=completion_mask,
                epsilon=epsilon,
                beta=beta
            )

            # 5. Normalize by trajectory and action-token counts
            loss_scale = A / (G * N)

            scaled_loss = turn_loss * loss_scale

            if not torch.isfinite(scaled_loss):
                raise FloatingPointError(
                    "Non-finite agent GRPO loss"
                )

            # 6. Backward
            scaled_loss.backward()

            accumulated_loss += scaled_loss.item()

            # 7. Collect detached diagnostics
            with torch.no_grad():

                ratio = compute_prob_ratio(
                    current_lp.detach(),
                    old_lp
                )

                kl = compute_kl(
                    current_lp.detach(),
                    ref_lp
                )

                active_clip = (
                    (
                        (advantage.item() > 0)
                        & (ratio > 1 + epsilon)
                    )
                    |
                    (
                        (advantage.item() < 0)
                        & (ratio < 1 - epsilon)
                    )
                )

                ratio_values.append(
                    ratio.cpu()
                )

                kl_values.append(
                    kl.cpu()
                )

                active_clip_values.append(
                    active_clip.cpu()
                )

            total_action_tokens += A
            total_turns += 1

            del (
                current_lp,
                current_lp_3d,
                turn_loss,
                scaled_loss
            )

    # 8. Aggregate diagnostics
    ratios = torch.cat(ratio_values)

    kls = torch.cat(kl_values)

    active_clips = torch.cat(active_clip_values)

    outside_clip = (
        (ratios < 1 - epsilon)
        |
        (ratios > 1 + epsilon)
    )

    return {
        "loss": accumulated_loss,

        "mean_ratio": ratios.mean().item(),
        "min_ratio": ratios.min().item(),
        "max_ratio": ratios.max().item(),

        "mean_kl": kls.mean().item(),
        "max_kl": kls.max().item(),

        "outside_clip_fraction": (
            outside_clip.float().mean().item()
        ),

        "active_clip_fraction": (
            active_clips.float().mean().item()
        ),

        "total_action_tokens": total_action_tokens,
        "total_turns": total_turns,
        "group_size": G
    }

def train_agent_grpo_step(
    model,
    tokenizer,
    question,
    ground_truth,
    optimizer,
    group_size=4,
    max_turns=8,
    max_new_tokens=64,
    temperature=1.0,
    epsilon=0.2,
    beta=0.04,
    max_grad_norm=1.0,
    policy_updates_per_rollout=2,
    scheduler=None,
    rollout=None
):

    if policy_updates_per_rollout < 1:
        raise ValueError("Invalid number of policy updates")

    start_time = time.perf_counter()

    model.set_adapter("default")
    model.eval()

    # 1. Generate rollout and snapshot policies
    if rollout is None:

        rollout = generate_trajectory_group(
            model=model,
            tokenizer=tokenizer,
            question=question,
            ground_truth=ground_truth,
            group_size=group_size,
            max_turns=max_turns,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        rollout = prepare_agent_rollout_log_probs(
            model=model,
            rollout=rollout
        )

    # 2. Identify trainable parameters
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    update_history = []

    # 3. Multiple updates on the same rollout
    for update in range(policy_updates_per_rollout):

        update_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        metrics = agent_grpo_backward(
            model=model,
            rollout=rollout,
            epsilon=epsilon,
            beta=beta
        )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=max_grad_norm,
            error_if_nonfinite=True
        )

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        optimizer.zero_grad(set_to_none=True)

        update_history.append({
            "policy_update": update + 1,
            **metrics,
            "grad_norm": grad_norm.item(),
            "gradient_clipped": (
                grad_norm.item() > max_grad_norm
            ),
            "learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),
            "update_time": (
                time.perf_counter() - update_start
            )
        })

    # 4. Aggregate rollout metrics
    trajectories = rollout["trajectories"]
    reward_records = rollout["reward_records"]

    G = len(trajectories)

    accuracy = sum(
        record["correct"]
        for record in reward_records
    ) / G

    valid_rate = sum(
        record["valid"]
        for record in reward_records
    ) / G

    mean_turns = sum(
        trajectory["num_turns"]
        for trajectory in trajectories
    ) / G

    mean_tool_calls = sum(
        trajectory["num_tool_calls"]
        for trajectory in trajectories
    ) / G

    mean_action_tokens = sum(
        trajectory["total_action_tokens"]
        for trajectory in trajectories
    ) / G

    total_invalid_actions = sum(
        trajectory["num_invalid_actions"]
        for trajectory in trajectories
    )

    total_turns = sum(
        trajectory["num_turns"]
        for trajectory in trajectories
    )

    truncation_rate = sum(
        trajectory["truncated"]
        for trajectory in trajectories
    ) / G

    tool_usage_rate = sum(
        trajectory["num_tool_calls"] > 0
        for trajectory in trajectories
    ) / G

    summary = {
        "group_size": G,

        "mean_reward": rollout["mean_reward"],
        "reward_std": rollout["reward_std"],

        "mixed_reward_group": (
            rollout["mixed_reward_group"]
        ),

        "accuracy": accuracy,
        "valid_rate": valid_rate,
        "pass_at_g": float(accuracy > 0),

        "mean_turns": mean_turns,
        "mean_tool_calls": mean_tool_calls,
        "mean_action_tokens": mean_action_tokens,

        "tool_usage_rate": tool_usage_rate,
        "truncation_rate": truncation_rate,

        "invalid_action_rate": (
            total_invalid_actions / max(total_turns, 1)
        ),

        "mean_loss": sum(
            record["loss"]
            for record in update_history
        ) / len(update_history),

        "mean_kl": sum(
            record["mean_kl"]
            for record in update_history
        ) / len(update_history),

        "max_kl": max(
            record["max_kl"]
            for record in update_history
        ),

        "mean_grad_norm": sum(
            record["grad_norm"]
            for record in update_history
        ) / len(update_history),

        "max_grad_norm": max(
            record["grad_norm"]
            for record in update_history
        ),

        "mean_active_clip_fraction": sum(
            record["active_clip_fraction"]
            for record in update_history
        ) / len(update_history),

        "num_optimizer_updates": len(update_history),

        "rollout_time": rollout["rollout_time"],
        "log_prob_time": rollout["log_prob_time"],

        "optimization_time": sum(
            record["update_time"]
            for record in update_history
        ),

        "step_time": time.perf_counter() - start_time
    }

    return summary, update_history


def train_agent_grpo_epoch(
    model,
    tokenizer,
    df,
    optimizer,
    group_size=4,
    max_turns=8,
    max_new_tokens=64,
    temperature=1.0,
    epsilon=0.2,
    beta=0.04,
    max_grad_norm=1.0,
    policy_updates_per_rollout=2,
    scheduler=None,
    seed=42,
    checkpoint_callback=None
):

    if len(df) == 0:
        raise ValueError("Empty training dataset")

    shuffled_df = (
        df.sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )

    history = []
    policy_update_history = []

    total_optimizer_updates = 0
    total_generated_trajectories = 0

    progress = tqdm(
        shuffled_df.itertuples(index=False),
        total=len(shuffled_df),
        desc="Agentic GRPO"
    )

    for step, sample in enumerate(
        progress,
        start=1
    ):

        metrics, update_history = (
            train_agent_grpo_step(
                model=model,
                tokenizer=tokenizer,
                question=sample.question,
                ground_truth=sample.answer,
                optimizer=optimizer,
                group_size=group_size,
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                epsilon=epsilon,
                beta=beta,
                max_grad_norm=max_grad_norm,
                policy_updates_per_rollout=(
                    policy_updates_per_rollout
                ),
                scheduler=scheduler
            )
        )

        total_optimizer_updates += (
            metrics["num_optimizer_updates"]
        )

        total_generated_trajectories += (
            metrics["group_size"]
        )

        record = {
            "step": step,
            "ground_truth": sample.answer,
            "total_optimizer_updates": (
                total_optimizer_updates
            ),
            "total_generated_trajectories": (
                total_generated_trajectories
            ),
            **metrics
        }

        history.append(record)

        for update_record in update_history:

            policy_update_history.append({
                "rollout_step": step,
                "ground_truth": sample.answer,
                **update_record
            })

        history_df = pd.DataFrame(history)

        progress.set_postfix({
            "reward": (
                f"{history_df['mean_reward'].mean():.3f}"
            ),
            "acc": (
                f"{history_df['accuracy'].mean():.3f}"
            ),
            "mixed": (
                f"{history_df['mixed_reward_group'].mean():.3f}"
            ),
            "tools": (
                f"{history_df['mean_tool_calls'].mean():.2f}"
            ),
            "kl": f"{metrics['mean_kl']:.5f}"
        })

        if checkpoint_callback is not None:

            checkpoint_callback(
                model=model,
                optimizer=optimizer,
                record=record,
                history=history,
                policy_update_history=policy_update_history
            )

    return (
        pd.DataFrame(history),
        pd.DataFrame(policy_update_history)
    )
