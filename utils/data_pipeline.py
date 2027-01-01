"""Dataset loading, splitting, parsing, prompt construction and SFT labels."""

import io

from sklearn.model_selection import train_test_split
import pandas as pd

from configs.config import SYSTEM_PROMPT


def split_data(
    train_df,
    val_size=0.1,
    seed=42):

    train_split, val_split = train_test_split(
        train_df,
        test_size=val_size,
        random_state=seed,
        stratify=train_df["answer"]
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    return train_split, val_split

def load_data(path):
    """Load the previously downloaded dataset from local storage."""
    from datasets import load_from_disk

    dataset = load_from_disk(path)
    train, test = dataset["train"], dataset["test"]
    train_df, test_df = train.to_pandas(), test.to_pandas()
    return train_df, test_df

def format_prompt(sample):
    formatted_prompt = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": sample["question"]},
        {
            "role": "assistant",
            "content": rf"\boxed{{{sample['answer']}}}"}]
    return formatted_prompt

def format_grpo_sample(sample):
    formatted_prompt = {
        "prompt": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": sample["question"]}],
        "answer": sample["answer"]}
    return formatted_prompt

def tokenize_batch(prompts, tokenizer, add_generation_prompt=True):

    tokenizer.padding_side = (
        "left" if add_generation_prompt else "right"
    )

    tokens = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        padding=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True
    )
    return tokens

def parse_question(question):

    drive_marker = "User plane drive test data as follows"

    engineering_marker = (
        "Engeneering parameters data as follows"
    )

    # Separate instructions from measurements.
    instructions, remaining = question.split(
        drive_marker,
        maxsplit=1
    )

    # Separate the two tables.
    drive_text, engineering_text = remaining.split(
        engineering_marker,
        maxsplit=1
    )

    # Remove surrounding punctuation.
    drive_text = drive_text.strip("：: \n\r")
    engineering_text = engineering_text.strip("：: \n\r")

    # Convert text into DataFrames.
    drive_df = pd.read_csv(
        io.StringIO(drive_text),
        sep="|",
        na_values=["-"]
    )

    engineering_df = pd.read_csv(
        io.StringIO(engineering_text),
        sep="|",
        na_values=["-"],
        dtype={"gNodeB ID": str}
    )

    # Remove whitespace from column names.
    drive_df.columns = drive_df.columns.str.strip()

    engineering_df.columns = (
        engineering_df.columns.str.strip()
    )

    return {
        "instructions": instructions.strip(),
        "drive_test": drive_df,
        "engineering": engineering_df
    }

def create_sft_labels(
    input_ids,
    attention_mask,
    prompt_lengths,
    eos_token_id
):

    labels = input_ids.clone()

    B, L = input_ids.shape

    for i in range(B):

        P = int(prompt_lengths[i])

        # Ignore system, user and assistant prefix.
        labels[i, :P] = -100

        # Find the assistant termination token.
        eos_positions = (
            input_ids[i, P:] == eos_token_id
        ).nonzero(as_tuple=True)[0]

        if len(eos_positions) > 0:

            eos_position = P + eos_positions[0].item()

            # Keep EOS but ignore everything after it.
            labels[i, eos_position + 1:] = -100

    # Ignore padding.
    labels[attention_mask == 0] = -100

    return labels

def collate_fn(samples, tokenizer):

    full_messages = [
        format_prompt(sample)
        for sample in samples
    ]

    prompt_messages = [
        messages[:-1]
        for messages in full_messages
    ]

    # Tokenize generation prompts.
    prompt_batch = tokenize_batch(
        prompt_messages,
        tokenizer,
        add_generation_prompt=True
    )

    prompt_lengths = prompt_batch[
        "attention_mask"
    ].sum(dim=-1)

    # Tokenize complete conversations.
    full_batch = tokenize_batch(
        full_messages,
        tokenizer,
        add_generation_prompt=False
    )

    # Verify prompt boundaries.
    for i, P in enumerate(prompt_lengths):

        P = P.item()

        prompt_ids = prompt_batch["input_ids"][i][
            prompt_batch["attention_mask"][i].bool()
        ]

        full_prefix = full_batch["input_ids"][i, :P]

        if not prompt_ids.equal(full_prefix):
            raise ValueError(
                f"Prompt prefix mismatch for sample {i}"
            )

    # Mask non-target tokens
    labels = create_sft_labels(
        input_ids=full_batch["input_ids"],
        attention_mask=full_batch["attention_mask"],
        prompt_lengths=prompt_lengths,
        eos_token_id=tokenizer.eos_token_id
    )

    full_batch["labels"] = labels

    return full_batch

def create_balanced_subset(
    df,
    samples_per_class=1,
    seed=42
):

    subset = (
        df.groupby("answer", group_keys=False)
        .sample(
            n=samples_per_class,
            random_state=seed
        )
        .sort_values("answer")
        .reset_index(drop=True)
    )

    return subset
