"""Cache the exact TeleLogs dataset revision for the raw-input notebooks.

Run from the repository root: python -m scripts.prepare_dataset
Authenticate with Hugging Face separately; no credentials are stored here.
"""
import argparse
from pathlib import Path
from configs.config import DATASET_ID, DATASET_PATH, DATASET_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(DATASET_PATH))
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")

    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    expected = {"train": 2400, "test": 864}
    for split, size in expected.items():
        if split not in dataset or len(dataset[split]) != size:
            raise ValueError(f"Unexpected {split} size for pinned dataset revision")
        if not {"question", "answer"}.issubset(dataset[split].column_names):
            raise ValueError(f"Missing expected columns in {split}")

    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output))
    print(f"Saved {DATASET_ID}@{DATASET_REVISION} to {output}")
    print("Train: 2400; official test: 864")


if __name__ == "__main__":
    main()
