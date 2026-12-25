"""Qwen2 forward passes that are cheaper to launch but keep the same bits.

Every pass runs the reference's tensor operations on the reference's shapes, one
request at a time, so its FP16 results are bit-identical (tools/probe.py checks
this). Attention goes through Transformers' own SDPA wrapper, because the
wrapper's arguments decide which kernel PyTorch picks.

Launching about a thousand small kernels from Python takes longer than running
them. Only attention depends on the cache length, so everything between two
attention calls is captured once as a CUDA graph and replayed for every request
and position. A Stage holds those graphs for one input length: one stage for
decode, and one for every prefill chunk length from 1 to 128. Padding a short
chunk to 128 would need fewer stages, but other shapes can give other bits.

A prefill chunk can stop after any layer and resume later.
"""
import gc
import math

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MAX_POSITIONS = 768 + 64
CHUNK = 128


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class State:
    """KV cache of one request: [layer, key/value, 1, heads, position, dim]."""

    def __init__(self, model, capacity):
        self.kv = torch.empty(model.layer_count, 2, 1, model.kv_heads, capacity, model.head_dim,
                              dtype=model.dtype, device=model.device)
        self.length = 0


class Chunk:
    """One prefill chunk in flight. `layer` is the next layer to run."""

    def __init__(self, state, n, final, mask, stage):
        self.state, self.final, self.mask, self.stage = state, final, mask, stage
        self.start, self.end = state.length, state.length + n
        self.layer = 0


class Stage:
    """Fixed buffers and graphs for forwards of exactly n tokens.

    `home` is a stage for more tokens whose large buffers and graph memory are
    used here too. Only one chunk may then be in flight across all of them.
    """

    def __init__(self, model, n, home=None):
        self.model, self.n, self.home = model, n, home or self
        make = lambda *shape: torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.tokens = torch.zeros(1, n, dtype=torch.long, device=model.device)
        self.positions = torch.zeros(n, dtype=torch.long, device=model.device)
        self.cos, self.sin = make(1, 1, n, model.head_dim), make(1, 1, n, model.head_dim)
        # The start of a larger buffer, laid out like a new tensor of this shape.
        big = lambda name, *shape: (getattr(home, name).view(-1)[:math.prod(shape)].view(shape) if home
                                    else make(*shape))
        self.residual, self.attended = (big(name, 1, n, model.hidden) for name in ("residual", "attended"))
        self.query = big("query", 1, model.heads, n, model.head_dim)
        self.out_token = torch.zeros((), dtype=torch.long, device=model.device)
        # Graphs have fixed addresses, so the running request's cache is copied here.
        self.allocate_cache()
        self.resident = None

        pieces = range(model.layer_count + 1)
        if model.device != "cuda":
            self.pieces = [lambda i=i: self._piece(i) for i in pieces]
            return
        for i in pieces:
            self._piece(i)  # warm up before capture
        torch.cuda.synchronize()
        # Pieces talk only through the tensors above, which live outside the pool,
        # so sharing the pool cannot overwrite anything a later piece needs.
        self.pool = home.pool if home else torch.cuda.graph_pool_handle()
        self.pieces = []
        for i in pieces:
            graph = torch.cuda.CUDAGraph()
            # torch.cuda.graph() would also collect garbage before every capture,
            # which takes most of the build time. LeanModel does it once instead.
            with torch.cuda.stream(model.capture_stream):
                graph.capture_begin(pool=self.pool)
                self._piece(i)
                graph.capture_end()
            self.pieces.append(graph.replay)
        for replay in self.pieces:
            replay()  # the first launch of a graph is slower
        torch.cuda.synchronize()

    def _piece(self, i):
        """Everything after attention i-1 and before attention i."""
        model = self.model
        if i == 0:
            self.cos.copy_(model.cos.index_select(2, self.positions))
            self.sin.copy_(model.sin.index_select(2, self.positions))
            x = model.embed(self.tokens)
        else:
            x = model.finish(i - 1, self.residual, self.attention_output())
        if i == model.layer_count:
            self.out_token.copy_(model.next_token(x))
            return
        q, k, v = model.project(i, x, self.cos, self.sin)
        self.save(i, q, k, v)
        self.residual.copy_(x)

    # How this stage keeps its cache and runs attention

    def allocate_cache(self):
        self.kv = State(self.model, MAX_POSITIONS).kv if self.home is self else self.home.kv

    def save(self, i, q, k, v):
        self.kv[i, 0].index_copy_(2, self.positions, k)
        self.kv[i, 1].index_copy_(2, self.positions, v)
        self.query.copy_(q)

    def attention_output(self):
        return self.attended

    def load(self, state):
        if self.home.resident is not state:
            n = state.length
            self.kv[..., :n, :].copy_(state.kv[..., :n, :])
            self.home.resident = state

    def store(self, state, start, end):
        state.kv[..., start:end, :].copy_(self.kv[..., start:end, :])
        state.length = end

    def attend_all(self, end):
        """Return attend(i) for one single-token pass over a cache of `end` tokens."""
        return lambda i: self.attend(i, end, None)

    def attend(self, i, end, mask):
        self.attended.copy_(self.model.attend(i, self.query, self.kv, end, mask))


class FastDecodeStage(Stage):
    """Single-token stage with most of attention moved into the graphs.

    For one unmasked token with grouped KV heads, PyTorch uses its "math"
    attention: cast to FP32, scale, repeat the KV heads, multiply, softmax,
    multiply, cast back. Only the last two multiplies and the softmax depend on
    the cache length. The cache here is therefore stored already cast, scaled
    and repeated, and those three kernels are all that runs outside the graphs.
    `matches_reference` checks the bits before this stage is used.
    """

    def __init__(self, model):
        super().__init__(model, 1)

    def allocate_cache(self):
        m = self.model
        make = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=m.device)
        self.repeats = m.heads // m.kv_heads
        self.scale = math.sqrt(m.layers[0].self_attn.scaling)  # applied to both q and k
        self.keys = make(m.layer_count, m.heads, MAX_POSITIONS, m.head_dim)
        self.values = make(m.layer_count, m.heads, MAX_POSITIONS, m.head_dim)
        self.wide_query, self.wide_output = make(m.heads, 1, m.head_dim), make(m.heads, 1, m.head_dim)
        self.new_kv = State(m, 1).kv  # this token's entries, as the request stores them

    def widen(self, x):
        """[..., kv_heads, n, dim] to FP32 with every head repeated."""
        return x.float().repeat_interleave(self.repeats, dim=-3)

    def save(self, i, q, k, v):
        self.new_kv[i, 0].copy_(k)
        self.new_kv[i, 1].copy_(v)
        self.keys[i].index_copy_(1, self.positions, self.widen(k[0]) * self.scale)
        self.values[i].index_copy_(1, self.positions, self.widen(v[0]))
        self.wide_query.copy_(q[0].float() * self.scale)

    def attention_output(self):
        return self.wide_output.to(self.model.dtype).view(1, 1, -1)

    def load(self, state):
        if self.resident is not state:
            n = state.length
            self.keys[:, :, :n].copy_(self.widen(state.kv[:, 0, 0, :, :n]) * self.scale)
            self.values[:, :, :n].copy_(self.widen(state.kv[:, 1, 0, :, :n]))
            self.resident = state

    def store(self, state, start, end):
        state.kv[..., start:end, :].copy_(self.new_kv)
        state.length = end

    def attend_all(self, end):
        keys = self.keys[:, :, :end].transpose(2, 3).unbind(0)
        values = self.values[:, :, :end].unbind(0)

        def attend(i):
            weights = torch.softmax(torch.bmm(self.wide_query, keys[i]), dim=-1)
            torch.bmm(weights, values[i], out=self.wide_output)
        return attend

    def matches_reference(self):
        """Compare with Transformers' attention, bit for bit, on random inputs."""
        m = self.model
        noise = torch.Generator(m.device).manual_seed(0)
        state = State(m, MAX_POSITIONS)
        state.kv.normal_(generator=noise).mul_(4)
        for end in (1, 2, 3, 17, 128, 129, 300, 511, MAX_POSITIONS):
            q = torch.empty(1, m.heads, 1, m.head_dim, dtype=m.dtype, device=m.device).normal_(generator=noise).mul_(4)
            state.length, self.resident = end, None
            self.load(state)
            self.wide_query.copy_(q[0].float() * self.scale)
            attend = self.attend_all(end)
            for i in (0, m.layer_count - 1):
                attend(i)
                if not torch.equal(self.attention_output(), m.attend(i, q, state.kv, end, None)):
                    return False
        self.resident = None
        return True


class LeanModel:
    @torch.inference_mode()
    def __init__(self, target, device):
        config = target.config
        self.embed, self.norm, self.head = target.model.embed_tokens, target.model.norm, target.lm_head
        self.layers = list(target.model.layers)
        self.layer_count = len(self.layers)
        self.device, self.dtype = device, target.lm_head.weight.dtype
        self.hidden = config.hidden_size
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.heads
        self.ids = torch.arange(config.vocab_size, device=device)
        probe = torch.empty(1, dtype=self.dtype, device=device)
        cos, sin = target.model.rotary_emb(probe, torch.arange(MAX_POSITIONS, device=device)[None])
        self.cos, self.sin = cos[:, None], sin[:, None]
        self.capture_stream = torch.cuda.Stream() if device == "cuda" else None
        # Freeing an old CUDA object during a capture is an error, so clean up
        # first and keep the garbage collector off until every graph is built.
        gc.collect()
        collecting = gc.isenabled()
        gc.disable()
        try:
            self.build_stages()
        finally:
            if collecting:
                gc.enable()

    def build_stages(self):
        self.full = Stage(self, CHUNK)
        self.stages = [Stage(self, n, self.full) for n in range(1, CHUNK)] + [self.full]  # by length - 1
        self.single = FastDecodeStage(self) if self.device == "cuda" else None
        self.fast_attention = self.single is not None and self.single.matches_reference()
        if not self.fast_attention:
            self.single = Stage(self, 1)

    def forget(self):
        """Drop every reference to request state."""
        self.single.resident = self.full.resident = None

    # The parts of a layer, shared by graphs and direct passes

    def project(self, i, x, cos, sin):
        attn, n = self.layers[i].self_attn, x.shape[1]
        h = self.layers[i].input_layernorm(x)
        q = attn.q_proj(h).view(1, n, self.heads, self.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v

    def attend(self, i, q, kv, end, mask):
        attn = self.layers[i].self_attn
        out, _ = sdpa_attention_forward(attn, q, kv[i, 0, :, :, :end], kv[i, 1, :, :, :end], mask,
                                        scaling=attn.scaling)
        return out.reshape(1, q.shape[2], -1)

    def finish(self, i, x, attended):
        layer = self.layers[i]
        x = x + layer.self_attn.o_proj(attended)
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def next_token(self, x):
        """Lowest ID among the largest next-token logits; vocab_size means NaN."""
        logits = self.head(self.norm(x)[:, -1:])[0, -1]
        return torch.where(logits == logits.max(), self.ids, len(self.ids)).min()

    def _read(self, token):
        token = int(token)  # waits for the GPU
        if token == len(self.ids):
            raise FloatingPointError("logits contain NaN")
        return token

    # Prefill

    def begin(self, state, ids, final=True):
        """Start a chunk. Only the final chunk of a prompt can give a token."""
        n, start = len(ids), state.length
        # Same choice as Transformers: no mask for a first chunk or a single token.
        # Its wrapper then sets is_causal for the first chunk.
        mask = None
        if start and n > 1:
            mask = torch.ones(n, start + n, dtype=torch.bool, device=self.device).tril(start)[None, None]
        stage = self.stages[n - 1]
        stage.load(state)
        stage.tokens.copy_(torch.tensor([ids], device=self.device))
        stage.positions.copy_(torch.arange(start, start + n, device=self.device))
        return Chunk(state, n, final, mask, stage)

    def advance(self, chunk, layers):
        """Run up to `layers` more layers. Returns True when the chunk is finished."""
        stage = chunk.stage
        for i in range(chunk.layer, min(chunk.layer + layers, self.layer_count)):
            stage.pieces[i]()
            # After the last layer's keys and values, only a next token needs more work.
            if chunk.final or i + 1 < self.layer_count:
                stage.attend(i, chunk.end, chunk.mask)
            chunk.layer = i + 1
        if chunk.layer < self.layer_count:
            return False
        if chunk.final:
            stage.pieces[-1]()
        stage.store(chunk.state, chunk.start, chunk.end)
        return True

    def first_token(self, chunk):
        return self._read(chunk.stage.out_token)

    def snapshot(self, state, start, end):
        return state.kv[..., start:end, :].clone()

    def restore(self, state, saved):
        """Append saved cache entries that directly follow what `state` holds."""
        end = state.length + saved.shape[-2]
        state.kv[..., state.length:end, :].copy_(saved)
        state.length = end
        if self.full.resident is state:
            self.full.resident = None  # its working copy lacks the new entries

    def wait(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    # Decode

    def decode(self, state, token):
        """Feed one committed token and return the next one."""
        stage, n = self.single, state.length
        stage.load(state)
        stage.tokens.fill_(token)
        stage.positions.fill_(n)
        attend = stage.attend_all(n + 1)
        for i in range(self.layer_count):
            stage.pieces[i]()
            attend(i)
        stage.pieces[-1]()
        stage.store(state, n, n + 1)
        return self._read(stage.out_token)
