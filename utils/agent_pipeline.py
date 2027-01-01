"""Agent prompts, generation, trajectory contexts and action log probabilities."""

import json

import torch
import torch.nn.functional as F

from utils.agent_environment import DiagnosticEnvironment


def create_agent_system_prompt(max_turns=8):

    return r"""
You are a 5G network diagnostic agent.

Your task is to identify the root cause of low downlink
throughput using drive-test data, engineering parameters,
and diagnostic tools.

Available tools:

1. get_resource_allocation
   Calculates resource block allocation statistics,
   including allocation during low-throughput measurements.

2. get_speed_statistics
   Calculates vehicle speed statistics, including speed
   during low-throughput measurements.

3. get_handover_statistics
   Calculates serving PCI changes and associated
   throughput statistics.

4. get_pci_statistics
   Calculates PCI modulo-30 matches, neighboring signal
   strengths, and associated throughput statistics.

5. get_coverage_statistics
   Calculates serving-cell distances, mechanical downtilt,
   and coverage-related signal statistics.

6. get_neighbor_signal_statistics
   Compares serving and neighboring signal measurements
   and calculates geographical separation statistics.

At each turn, choose exactly one of the following actions:

ACTION 1: Call a diagnostic tool.

Output a JSON object containing only the tool name.

Example:
{"tool": "get_coverage_statistics"}

The environment will return the tool observation.

ACTION 2: Submit your final diagnosis.

Output exactly one boxed diagnostic class from C1 to C8.

Example:
\boxed{C2}

A final diagnosis terminates the episode.

Use tool observations together with the original data.
Do not assume that a single statistic proves a root cause.
Do not invent tool observations.

Do not output explanations, markdown code fences,
multiple tool calls, or additional text.

You have a maximum of MAX_TURNS actions, including
your final diagnosis.

Submit your final diagnosis before the action budget
is exhausted.
""".strip().replace("MAX_TURNS", str(max_turns))

def create_agent_messages(
    question,
    max_turns=8
    ):

    return [
        {
            "role": "system",
            "content": create_agent_system_prompt(
                max_turns=max_turns
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]


@torch.no_grad()
def generate_agent_action(
    model,
    tokenizer,
    messages,
    max_new_tokens=64,
    do_sample=False,
    temperature=1.0
):

    model.eval()

    device = model.get_input_embeddings().weight.device

    # 1. Tokenize current agent state
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(device)

    attention_mask = encoded["attention_mask"].to(device)

    prompt_length = input_ids.shape[-1]

    # 2. Prepare generation configuration
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True
    }

    if do_sample:

        generation_kwargs.update({
            "temperature": temperature,
            "top_p": 1.0,
            "top_k": 0
        })

    # 3. Generate one action
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **generation_kwargs
    )

    # 4. Extract generated tokens
    action_ids = output_ids[
        0, prompt_length:
    ]

    action_text = tokenizer.decode(
        action_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    ).strip()

    # 5. Check generation termination
    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    ended_with_eos = (
        action_ids.numel() > 0
        and action_ids[-1].item() in eos_ids
    )

    # 6. Return action and exact token sequences
    return {
        "action_text": action_text,
        "prompt_ids": input_ids[0].detach().cpu(),
        "action_ids": action_ids.detach().cpu(),
        "prompt_length": prompt_length,
        "action_length": action_ids.numel(),
        "ended_with_eos": ended_with_eos,
        "hit_token_limit": (
            action_ids.numel() == max_new_tokens
            and not ended_with_eos
        )
    }


def append_agent_transition(
    messages,
    transition,
    max_turns=8
):

    updated_messages = [
        message.copy()
        for message in messages
    ]

    # 1. Append the model-generated action
    updated_messages.append({
        "role": "assistant",
        "content": transition["action"]
    })

    # 2. Stop on terminal state
    if transition["done"]:
        return updated_messages

    # 3. Construct environment observation
    observation = {
        "source": "diagnostic_environment",
        "turn": transition["turn"],
        "remaining_actions": (
            max_turns - transition["turn"]
        ),
        "result": transition["observation"]
    }

    observation_text = (
        "ENVIRONMENT OBSERVATION:\n"
        + json.dumps(
            observation,
            allow_nan=False,
            separators=(",", ":")
        )
        + "\nChoose your next action."
    )

    # 4. Append observation as context
    updated_messages.append({
        "role": "user",
        "content": observation_text
    })

    return updated_messages


def generate_agent_trajectory(
    model,
    tokenizer,
    question,
    max_turns=8,
    max_new_tokens=64,
    do_sample=False,
    temperature=1.0
):

    # 1. Reset environment
    env = DiagnosticEnvironment(
        max_turns=max_turns
    )

    env.reset(question)

    messages = create_agent_messages(
        question=question,
        max_turns=max_turns
    )

    turns = []

    # 2. Run interaction loop
    while not env.done:

        # Generate action from current state.
        generation = generate_agent_action(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature
        )

        # Execute action in environment.
        transition = env.step(
            generation["action_text"]
        )

        # Store exact prompt/action IDs.
        turn_record = {
            "turn": transition["turn"],
            **generation,
            "transition": transition
        }

        turns.append(turn_record)

        # Update conversation for next action.
        messages = append_agent_transition(
            messages=messages,
            transition=transition,
            max_turns=max_turns
        )

    # 3. Calculate trajectory statistics
    num_tool_calls = sum(
        turn["transition"]["observation"]["status"] == "success"
        and not turn["transition"]["terminated"]
        for turn in turns
    )

    num_invalid_actions = sum(
        turn["transition"]["observation"]["status"] == "error"
        for turn in turns
    )

    total_action_tokens = sum(
        turn["action_length"]
        for turn in turns
    )

    # 4. Return complete trajectory
    return {
        "turns": turns,
        "messages": messages,
        "final_answer": env.final_answer,
        "terminated": env.terminated,
        "truncated": env.truncated,
        "num_turns": env.turn,
        "num_tool_calls": num_tool_calls,
        "num_invalid_actions": num_invalid_actions,
        "total_action_tokens": total_action_tokens
    }


def get_action_log_probs(
    model,
    prompt_ids,
    action_ids
):

    if prompt_ids.ndim != 1:
        raise ValueError("prompt_ids must be 1D")

    if action_ids.ndim != 1:
        raise ValueError("action_ids must be 1D")

    P = prompt_ids.numel()
    A = action_ids.numel()

    if P == 0 or A == 0:
        raise ValueError(
            "Prompt and action must not be empty"
        )

    device = model.get_input_embeddings().weight.device

    # 1. Reconstruct exact generation sequence
    input_ids = torch.cat([
        prompt_ids,
        action_ids
    ]).unsqueeze(0).to(device)

    # [1, P + A]
    attention_mask = torch.ones_like(
        input_ids
    )

    # [1, P + A]
    # 2. Forward pass
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False
    )

    logits = outputs.logits

    # [1, P + A, V]
    # 3. Select action logits (causal shift)
    action_logits = logits[
        :, P - 1:P + A - 1, :
    ]

    # [1, A, V]
    # 4. Convert logits into log probabilities
    log_probs = F.log_softmax(
        action_logits.float(),
        dim=-1
    )

    # [1, A, V]
    # 5. Gather target action log-probs
    targets = action_ids.to(device).view(
        1, A, 1
    )

    # [1, A, 1]
    selected_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=targets
    )

    # [1, A, 1]
    return selected_log_probs.squeeze(0).squeeze(-1)

    # [A]
