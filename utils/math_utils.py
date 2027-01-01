"""Token likelihood, group-relative advantage, probability ratio and KL utilities."""

import torch
import torch.nn.functional as F


def compute_log_probs(logits, input_ids):
    '''
    return individual token log probability. 
    '''
    shifted_logits = logits[:, :-1, :]
    shifted_ids = input_ids[:, 1:]

    log_probs = F.log_softmax(
        shifted_logits.float(),
        dim=-1
    )

    # Gather log-probs of target tokens.
    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=shifted_ids.unsqueeze(-1)).squeeze(-1)

    return token_log_probs

def compute_prob_ratio(current_log_probs, old_log_probs):
    '''
    returns the ratio from new_probs to old probs
    '''
    ratio = torch.exp(
        current_log_probs - old_log_probs.detach()
    )
    return ratio

def compute_advantages(rewards, eps=1e-8):

    rewards = rewards.float()

    mean = rewards.mean(
        dim=-1,
        keepdim=True
    )

    std = rewards.std(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    advantages = (rewards - mean) / (std + eps)

    # Zero the advantage for constant-reward groups.
    constant_group = (
        rewards.amax(dim=-1, keepdim=True)
        == rewards.amin(dim=-1, keepdim=True)
    )

    advantages = torch.where(
        constant_group,
        torch.zeros_like(advantages),
        advantages
    )

    return advantages

def compute_kl(current_log_probs, ref_log_probs):

    # log(Q/P)
    log_ratio = (
        ref_log_probs.detach() - current_log_probs
    )

    # Q/P - log(Q/P) - 1
    kl = torch.expm1(log_ratio) - log_ratio

    return kl
