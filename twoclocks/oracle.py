"""Reference output: each request alone, 128-token prefill chunks, greedy."""
import torch
from transformers import DynamicCache

from .greedy import lowest_argmax


@torch.inference_mode()
def oracle_tokens(target, device, request, chunk=128):
    cache = DynamicCache()
    pending = torch.tensor([request["prompt_ids"]], device=device)
    tokens = []
    while len(tokens) < request["output_tokens"]:
        for piece in pending.split(chunk, dim=1):
            logits = target(input_ids=piece, past_key_values=cache, use_cache=True,
                            logits_to_keep=1).logits
        tokens.append(lowest_argmax(logits[0, -1]))
        pending = torch.tensor([[tokens[-1]]], device=device)
    return tokens


def first_mismatch(expected, actual):
    """Index of the first differing token, or None when the lists are equal."""
    if expected == actual:
        return None
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            return i
    return min(len(expected), len(actual))
