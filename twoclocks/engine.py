"""Deadline scheduler over the lean model.

Every decoding stream has a deadline: its last commit plus a gap target. While
all deadlines can still be met, the spare time goes to prefill, a few layers at
a time. With no prefill left, spare time goes to the stream closest to
finishing, because that frees a slot for the queue.
"""
import time
from collections import deque

import torch

from .lean import CHUNK, LeanModel, State

GAP_TARGET_MS = 100.0
# With many streams the target is out of reach. Then allow this multiple of the
# time one decode of every stream takes, so prefill always keeps a share.
OVERLOAD = 1.2

_models = {}


def shared_model(context):
    """Weights views, buffers and graphs are immutable between replays, so keep them."""
    key = id(context.target)
    if key not in _models:
        # Keeping the target alive stops Python from reusing its id.
        _models[key] = (context.target, LeanModel(context.target, context.device))
    model = _models[key][1]
    model.forget()  # no request state survives from an earlier replay
    return model


class Costs:
    """Running averages of what a decode and a prefill layer take, in ms."""
    decode_ms, layer_ms = 20.0, 3.0

    def update(self, name, sample):
        setattr(self, name, 0.8 * getattr(self, name) + 0.2 * sample)


class Request:
    def __init__(self, request):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.remaining = request["output_tokens"]
        self.state = self.chunk = self.last = None
        self.committed_at = 0.0

    @property
    def decoding(self):
        return self.last is not None


class Engine:
    def __init__(self, context, model=None):
        self.model = model or shared_model(context)
        self.max_active = context.max_active
        self.queue, self.active = deque(), []
        self.costs = Costs()

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(Request(r) for r in arrivals)
        while self.queue and len(self.active) < self.max_active:
            request = self.queue.popleft()
            # The last token is never fed back, so it needs no cache slot.
            request.state = State(self.model, len(request.prompt) + request.remaining - 1)
            self.active.append(request)
        self.schedule(emit)
        self.active = [r for r in self.active if r.remaining]

    def schedule(self, emit):
        streams = sorted((r for r in self.active if r.decoding), key=lambda r: r.committed_at)
        prefilling = next((r for r in self.active if not r.decoding), None)
        if not streams:
            self.prefill(prefilling, self.model.layer_count, emit)
            return
        slack = self.slack_ms(streams)
        if prefilling is not None:
            layers = int(slack / self.costs.layer_ms)
            if layers >= 1:
                self.prefill(prefilling, layers, emit)
            else:
                self.decode(streams[0], emit)
        elif self.queue and slack >= self.costs.decode_ms:
            self.decode(min(streams, key=lambda r: r.remaining), emit)
        else:
            self.decode(streams[0], emit)

    def slack_ms(self, streams):
        """Time that can go to other work with every stream still on time."""
        decode = self.costs.decode_ms
        target = max(GAP_TARGET_MS, OVERLOAD * decode * len(streams))
        now = _now_ms()
        return min(r.committed_at + target - now - (i + 1) * decode for i, r in enumerate(streams))

    def prefill(self, request, layers, emit):
        start = _now_ms()
        if request.chunk is None:
            at = request.state.length
            request.chunk = self.model.begin(request.state, request.prompt[at:at + CHUNK],
                                             final=at + CHUNK >= len(request.prompt))
        before = request.chunk.layer
        done = self.model.advance(request.chunk, layers)
        ran = request.chunk.layer - before
        if done:
            if request.state.length == len(request.prompt):
                self.commit(request, self.model.first_token(request.chunk), emit)
            request.chunk = None
        self.model.wait()
        self.costs.update("layer_ms", (_now_ms() - start) / ran)

    def decode(self, request, emit):
        start = _now_ms()
        self.commit(request, self.model.decode(request.state, request.last), emit)
        self.costs.update("decode_ms", _now_ms() - start)

    def commit(self, request, token, emit):
        request.last = token
        request.remaining -= 1
        emit(request.id, token)
        request.committed_at = _now_ms()


class BaselineOrderEngine(Engine):
    """Ablation: the same model code, with the baseline's fixed order instead."""

    def schedule(self, emit):
        streams = [r for r in self.active if r.decoding]
        prefilling = next((r for r in self.active if not r.decoding), None)
        for request in streams:
            self.decode(request, emit)
        if prefilling is not None:
            self.prefill(prefilling, self.model.layer_count, emit)


def _now_ms():
    return time.perf_counter() * 1000.0
