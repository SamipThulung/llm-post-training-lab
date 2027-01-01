"""Terminal diagnosis and action-format rewards for agent episodes."""


def compute_trajectory_reward(
    trajectory,
    ground_truth
):

    if ground_truth not in {
        f"C{i}" for i in range(1, 9)
    }:
        raise ValueError("Invalid ground truth")

    prediction = trajectory["final_answer"]

    valid = (
        trajectory["terminated"]
        and not trajectory["truncated"]
        and prediction in {
            f"C{i}" for i in range(1, 9)
        }
    )

    correct = (
        valid
        and prediction == ground_truth
    )

    format_reward = 0.1 if valid else 0.0

    diagnostic_reward = 1.0 if correct else 0.0

    total_reward = (
        format_reward
        + diagnostic_reward
    )

    return {
        "reward": total_reward,
        "format_reward": format_reward,
        "diagnostic_reward": diagnostic_reward,
        "correct": correct,
        "valid": valid
    }
