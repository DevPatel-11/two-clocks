"""Greedy token choice with the tie rule the contract requires."""
import torch


def lowest_argmax(logits):
    """Return the lowest ID among the largest logits.

    torch.argmax does not say which index it returns on a tie, and FP16 logits
    tie often enough for that to matter.
    """
    ids = torch.arange(logits.shape[-1], device=logits.device)
    token = int(torch.where(logits == logits.max(), ids, logits.shape[-1]).min())
    if token == logits.shape[-1]:
        raise FloatingPointError("logits contain NaN")
    return token
