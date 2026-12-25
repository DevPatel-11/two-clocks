"""Deadline scheduler with chunk reuse over the lean model.

Every decoding stream has a deadline: its last commit plus a gap target. While
all deadlines can still be met, the spare time goes to prefill, a few layers at
a time. With no prefill left, spare time goes to the stream closest to
finishing, because that frees a slot for the queue. Queued requests with short
outputs are admitted a little early for the same reason.

A prefill chunk is a pure function of the prompt up to its end. When an earlier
request in the same replay had the same tokens from the start through that
chunk, its cache entries are copied instead of computed, which keeps every bit.
"""
import time
from collections import deque

import torch

from .lean import CHUNK, LeanModel, State

GAP_TARGET_MS = 100.0
# With many streams the target is out of reach. Then allow this multiple of the
# time one decode of every stream takes, so prefill always keeps a share.
OVERLOAD = 1.2
# Each output token counts like this much later arrival when picking from the
# queue. Budgets are at most 64, so nobody is passed by more than 630 ms of arrivals.
TOKEN_WAIT_MS = 10.0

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


class ChunkCache:
    """Finished prefill chunks of this replay, keyed by the whole prompt so far."""

    def __init__(self):
        self.entries = {}  # prompt prefix -> [cache entries, next token or None]
        self.hits = self.misses = 0

    def lookup(self, prefix, final):
        entry = self.entries.get(prefix)
        # A final chunk also needs the token that follows it.
        if entry is None or (final and entry[1] is None):
            self.misses += 1
            return None
        self.hits += 1
        return entry

    def add(self, prefix, saved, token):
        self.entries[prefix] = [saved, token]


class Request:
    def __init__(self, request):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.remaining = request["output_tokens"]
        self.arrival_ms = request["arrival_ms"]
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
        self.chunks = ChunkCache()

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(Request(r) for r in arrivals)
        while self.queue and len(self.active) < self.max_active:
            request = self.next_queued()
            # The last token is never fed back, so it needs no cache slot.
            request.state = State(self.model, len(request.prompt) + request.remaining - 1)
            self.active.append(request)
        if not self.active:
            return
        self.schedule(emit)
        self.active = [r for r in self.active if r.remaining]

    def next_queued(self):
        request = min(self.queue, key=lambda r: r.arrival_ms + TOKEN_WAIT_MS * r.remaining)
        self.queue.remove(request)
        return request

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

    def reuse(self, request, emit):
        """Copy every chunk an earlier request already computed."""
        while not request.decoding:
            end = min(request.state.length + CHUNK, len(request.prompt))
            final = end == len(request.prompt)
            entry = self.chunks.lookup(tuple(request.prompt[:end]), final)
            if entry is None:
                return
            self.model.restore(request.state, entry[0])
            if final:
                self.commit(request, entry[1], emit)

    def prefill(self, request, layers, emit):
        if request.chunk is None:
            self.reuse(request, emit)
            if request.decoding:
                return
        start = _now_ms()
        at = request.state.length
        end = min(at + CHUNK, len(request.prompt))
        final = end == len(request.prompt)
        if request.chunk is None:
            request.chunk = self.model.begin(request.state, request.prompt[at:end], final)
        before = request.chunk.layer
        done = self.model.advance(request.chunk, layers)
        ran = request.chunk.layer - before
        if done:
            token = self.model.first_token(request.chunk) if final else None
            if final:
                self.commit(request, token, emit)
            self.chunks.add(tuple(request.prompt[:end]), self.model.snapshot(request.state, at, end), token)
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
    """Ablation: same model code and chunk reuse, with the baseline's fixed order."""

    def next_queued(self):
        return self.queue.popleft()

    def schedule(self, emit):
        streams = [r for r in self.active if r.decoding]
        prefilling = next((r for r in self.active if not r.decoding), None)
        for request in streams:
            self.decode(request, emit)
        if prefilling is not None:
            self.prefill(prefilling, self.model.layer_count, emit)


def _now_ms():
    return time.perf_counter() * 1000.0
