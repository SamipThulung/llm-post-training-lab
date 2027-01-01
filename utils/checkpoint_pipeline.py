"""Save and restore RL adapters, optimizer state and training position."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights

from utils.model_pipeline import activate_policy


def save_rl_checkpoint(
    model,
    tokenizer,
    optimizer,
    checkpoint_dir,
    global_step,
    training_config,
    training_history,
    scheduler=None
):

    checkpoint_dir = Path(checkpoint_dir)

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # 1. Verify checkpoint boundary
    if model.active_adapter != "default":

        raise RuntimeError(
            "Current policy must be active"
        )

    if any(
        param.grad is not None
        for param in model.parameters()
    ):

        raise RuntimeError(
            "Checkpoint requires cleared gradients"
        )

    # 2. Save only the current policy adapter
    model.save_pretrained(
        str(checkpoint_dir),
        selected_adapters=["default"],
        safe_serialization=True
    )

    # 3. Save tokenizer
    tokenizer.save_pretrained(
        str(checkpoint_dir)
    )

    # 4. Save optimizer and training state
    training_state = {

        "global_step": global_step,

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),

        "training_config":
            training_config,

        "python_rng_state":
            random.getstate(),

        "numpy_rng_state":
            np.random.get_state(),

        "torch_rng_state":
            torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }

    torch.save(
        training_state,
        checkpoint_dir / "training_state.pt"
    )

    # 5. Save configuration
    with open(
        checkpoint_dir / "training_config.json",
        "w"
    ) as f:

        json.dump(
            training_config,
            f,
            indent=4
        )

    # 6. Save training history
    training_history.to_csv(
        checkpoint_dir / "training_history.csv",
        index=False
    )

    # 7. Mark checkpoint complete
    (checkpoint_dir / "COMPLETE").touch()

    return checkpoint_dir

def load_rl_checkpoint(
    model,
    optimizer,
    checkpoint_dir,
    scheduler=None
):

    checkpoint_dir = Path(checkpoint_dir)

    # 1. Verify checkpoint completeness
    if not (checkpoint_dir / "COMPLETE").is_file():

        raise RuntimeError(
            f"Incomplete checkpoint: {checkpoint_dir}"
        )

    # 2. Load training state
    # Only load trusted checkpoints.
    training_state = torch.load(
        checkpoint_dir / "training_state.pt",
        map_location="cpu",
        weights_only=False
    )

    training_config = training_state[
        "training_config"
    ]

    # 3. Validate model configuration
    expected_model_name = training_config[
        "model_name"
    ]

    actual_model_name = (
        model.peft_config["default"]
        .base_model_name_or_path
    )

    if expected_model_name != actual_model_name:

        raise ValueError(
            "Base model does not match checkpoint"
        )

    if "reference" not in model.peft_config:

        raise RuntimeError(
            "Reference adapter is not loaded"
        )

    # 4. Verify the reference adapter
    reference_weights = load_peft_weights(
        training_config["reference_checkpoint"],
        device="cpu"
    )

    live_reference_weights = (
        get_peft_model_state_dict(
            model,
            adapter_name="reference"
        )
    )

    if (
        reference_weights.keys()
        != live_reference_weights.keys()
    ):

        raise RuntimeError(
            "Reference adapter keys do not match"
        )

    for name, expected_tensor in (
        reference_weights.items()
    ):

        actual_tensor = (
            live_reference_weights[name]
            .detach()
            .cpu()
        )

        if not torch.equal(
            expected_tensor,
            actual_tensor
        ):

            raise RuntimeError(
                f"Reference adapter mismatch: {name}"
            )

    # 5. Validate scheduler compatibility
    scheduler_state = training_state[
        "scheduler_state_dict"
    ]

    if (
        (scheduler is None)
        != (scheduler_state is None)
    ):

        raise ValueError(
            "Scheduler configuration mismatch"
        )

    # 6. Restore current adapter
    current_weights = load_peft_weights(
        str(checkpoint_dir),
        device="cpu"
    )

    live_current_weights = (
        get_peft_model_state_dict(
            model,
            adapter_name="default"
        )
    )

    if (
        current_weights.keys()
        != live_current_weights.keys()
    ):

        raise RuntimeError(
            "Current adapter keys do not match"
        )

    for name, tensor in current_weights.items():

        if (
            tensor.shape
            != live_current_weights[name].shape
        ):

            raise RuntimeError(
                f"Adapter shape mismatch: {name}"
            )

    model.zero_grad(set_to_none=True)

    set_peft_model_state_dict(
        model,
        current_weights,
        adapter_name="default"
    )

    activate_policy(
        model,
        adapter_name="default",
        trainable=True
    )

    model.eval()

    # 7. Restore optimizer state
    optimizer.load_state_dict(
        training_state["optimizer_state_dict"]
    )

    # 8. Restore scheduler state
    if scheduler is not None:

        scheduler.load_state_dict(
            scheduler_state
        )

    # 9. Restore training history
    training_history = pd.read_csv(
        checkpoint_dir / "training_history.csv"
    )

    # 10. Restore RNG states last
    random.setstate(
        training_state["python_rng_state"]
    )

    np.random.set_state(
        training_state["numpy_rng_state"]
    )

    torch.set_rng_state(
        training_state["torch_rng_state"]
    )

    if (
        torch.cuda.is_available()
        and training_state["cuda_rng_state"]
        is not None
    ):

        torch.cuda.set_rng_state_all(
            training_state["cuda_rng_state"]
        )

    return {
        "global_step":
            training_state["global_step"],

        "training_config":
            training_config,

        "training_history":
            training_history
    }
