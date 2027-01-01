"""Structured feature text, diagnostic-token inputs and padded batches."""

import math

import torch
from tqdm.auto import tqdm


STRUCTURED_SYSTEM_PROMPT = """
You are a 5G network root cause analysis specialist.

Analyze the provided numerical diagnostic evidence
and select exactly one root cause.

Diagnostic classes:

C1: Excessive serving-cell downtilt causing weak
    far-end coverage.

C2: Serving-cell overshooting with coverage
    distance exceeding 1 km.

C3: A neighboring cell provides higher throughput.

C4: Severe overlapping coverage between
    non-colocated co-frequency neighboring cells.

C5: Frequent handovers.

C6: Interference associated with serving and
    neighboring PCI values having the same modulo 30.

C7: Vehicle speed exceeding 40 km/h.

C8: Insufficient scheduled resource blocks,
    with average scheduled RB below 160.

Missing numerical values are represented as N/A.

Select exactly one diagnostic class.

Return only the answer in the format \\boxed{Cx},
where x is a digit from 1 to 8.
""".strip()


def format_structured_features(features):

    grouped_features = {}

    for feature_name, value in features.items():

        group, name = feature_name.split(
            "__",
            maxsplit=1
        )

        if group not in grouped_features:
            grouped_features[group] = []

        if value is None or math.isnan(float(value)):
            formatted_value = "N/A"

        elif not math.isfinite(float(value)):
            raise ValueError(
                f"Non-finite feature: {feature_name}"
            )

        else:
            formatted_value = f"{float(value):.10g}"

        grouped_features[group].append(
            f"{name}: {formatted_value}"
        )

    sections = []

    for group, lines in grouped_features.items():

        section = (
            f"[{group.upper()}]\n"
            + "\n".join(lines)
        )

        sections.append(section)

    return "\n\n".join(sections)


def create_distillation_sample(
    tokenizer,
    features,
    teacher_logits,
    ground_truth
):

    classes = [f"C{i}" for i in range(1, 9)]

    if ground_truth not in classes:
        raise ValueError(
            f"Invalid diagnosis: {ground_truth}"
        )

    # 1. Serialize numerical features
    structured_text = format_structured_features(
        features
    )

    # 2. Construct chat messages
    messages = [
        {
            "role": "system",
            "content": STRUCTURED_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                "Analyze the following 5G network "
                "diagnostic evidence.\n\n"
                + structured_text
            )
        }
    ]

    # 3. Apply Qwen chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 4. Append fixed answer prefix
    prompt += r"\boxed{C"

    # 5. Tokenize complete input
    input_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
        return_tensors="pt"
    ).squeeze(0)

    # 6. Prepare teacher supervision
    teacher_logits = torch.as_tensor(
        teacher_logits,
        dtype=torch.float32
    ).detach()

    if teacher_logits.shape != (8,):
        raise ValueError(
            "Expected eight teacher logits"
        )

    if not torch.isfinite(teacher_logits).all():
        raise ValueError(
            "Non-finite teacher logits"
        )

    # 7. Map label to class index
    label = classes.index(ground_truth)

    return {
        "input_ids": input_ids,
        "teacher_logits": teacher_logits,
        "label": label,
        "prompt_length": input_ids.numel()
    }

def distillation_collate_fn(
    samples,
    pad_token_id
):

    if not samples:
        raise ValueError("Empty batch")

    batch_size = len(samples)

    max_length = max(
        sample["input_ids"].numel()
        for sample in samples
    )

    # Initialize padded tensors
    input_ids = torch.full(
        (batch_size, max_length),
        fill_value=pad_token_id,
        dtype=torch.long
    )

    attention_mask = torch.zeros(
        (batch_size, max_length),
        dtype=torch.long
    )

    # Left-pad each sample
    for i, sample in enumerate(samples):

        ids = sample["input_ids"]

        length = ids.numel()

        input_ids[i, -length:] = ids

        attention_mask[i, -length:] = 1

    # Logical token positions
    position_ids = (
        attention_mask.cumsum(dim=-1) - 1
    )

    position_ids.masked_fill_(
        attention_mask == 0,
        0
    )

    # Teacher supervision
    teacher_logits = torch.stack([
        sample["teacher_logits"]
        for sample in samples
    ])

    # Ground-truth supervision
    labels = torch.tensor(
        [
            sample["label"]
            for sample in samples
        ],
        dtype=torch.long
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "teacher_logits": teacher_logits,
        "labels": labels
    }


def create_distillation_dataset(
    tokenizer,
    features_df,
    teacher_logits,
    labels,
    show_progress=True
):

    num_samples = len(features_df)

    if teacher_logits.shape != (num_samples, 8):
        raise ValueError(
            "Teacher logits must have shape [N, 8]"
        )

    if len(labels) != num_samples:
        raise ValueError(
            "Feature and label counts must match"
        )

    labels = list(labels)

    samples = []

    for i in tqdm(
        range(num_samples),
        desc="Preparing distillation dataset",
        disable=not show_progress
    ):

        sample = create_distillation_sample(
            tokenizer=tokenizer,
            features=features_df.iloc[i].to_dict(),
            teacher_logits=teacher_logits[i],
            ground_truth=labels[i]
        )

        samples.append(sample)

    return samples
