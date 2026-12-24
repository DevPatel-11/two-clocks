"""Target-only baseline, as defined in the problem statement.

Requests are admitted FIFO up to max_active. Each step decodes one token for
every request that was already decoding, in admission order, then runs one
128-token prefill chunk for the oldest request still in prefill. Every forward
holds one request.
"""
from collections import deque

import torch
from transformers import DynamicCache

from .greedy import lowest_argmax

CHUNK = 128


class _Active:
    def __init__(self, request):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.remaining = request["output_tokens"]
        self.cache = DynamicCache()
        self.prefilled = 0
        self.last = None

    @property
    def decoding(self):
        return self.prefilled == len(self.prompt)


class BaselineEngine:
    def __init__(self, context):
        self.target = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.queue = deque()
        self.active = []

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(_Active(self.queue.popleft()))

        # Both choices are made before any forward, so a request that finishes
        # its prefill in this step starts decoding in the next one.
        decoding = [r for r in self.active if r.decoding]
        prefilling = next((r for r in self.active if not r.decoding), None)

        for request in decoding:
            self._commit(request, self._forward(request, [request.last]), emit)

        if prefilling is not None:
            chunk = prefilling.prompt[prefilling.prefilled:prefilling.prefilled + CHUNK]
            logits = self._forward(prefilling, chunk)
            prefilling.prefilled += len(chunk)
            if prefilling.decoding:
                self._commit(prefilling, logits, emit)

        self.active = [r for r in self.active if r.remaining]

    def _forward(self, request, ids):
        out = self.target(input_ids=torch.tensor([ids], device=self.device),
                          past_key_values=request.cache, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1]

    def _commit(self, request, logits, emit):
        request.last = lowest_argmax(logits)  # reading the int waits for the GPU
        request.remaining -= 1
        emit(request.id, request.last)
