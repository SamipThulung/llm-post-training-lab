"""Shared dataset, model, prompt and training defaults."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = os.environ.get(
    "TELELOGS_DATASET_PATH", str(PROJECT_ROOT / "data/raw/telelogs")
)
DATASET_ID = "netop/TeleLogs"
DATASET_REVISION = "05c6eb6ead151ff90ee3746c2bbc87a83ce3c471"
SEED = 42

SYSTEM_PROMPT = r"""
            You are an expert in 5G wireless network optimization.
            
            Identify the most likely root cause using the provided
            drive-test data and engineering parameters.
            
            Rules:
            - Select exactly one cause from C1 to C8.
            - Provide at most 3 concise sentences of reasoning.
            - Do not repeat the input data.
            - Do not analyze every possible cause individually.
            - End with exactly \boxed{Cx}, replacing Cx with
              the selected cause.
            - Do not write anything after the boxed answer.
            """

MODEL_NAME = "Qwen/Qwen3-1.7B"
BATCH_SIZE = 4
VAL_SIZE = 0.1

LEARNING_RATE = 2e-4
MAX_GRAD_NORM = 1.0

MICROBATCH_SIZE = 1
ACCUMULATION_STEPS = 8