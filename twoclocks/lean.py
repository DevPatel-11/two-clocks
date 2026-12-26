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
import weakref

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

    def forget(self):
        self.resident = None

    def attend_all(self, end):
        """Return attend(i) for one single-token pass over a cache of `end` tokens."""
        return lambda i: self.attend(i, end, None)

    def attend(self, i, end, mask):
        self.attended.copy_(self.model.attend(i, self.query, self.kv, end, mask))


class FastDecodeStage(Stage):
    """Single-token stage: same bits, about half the kernels, no cache copies.

    Attention. For one unmasked token with grouped KV heads, PyTorch uses its
    "math" attention: cast to FP32, scale, repeat the KV heads, multiply,
    softmax, multiply, cast back. Only the last two multiplies and the softmax
    depend on the cache length. Each running request therefore keeps its cache
    already cast, scaled and repeated in a slot, and only new entries are added.
    Attention runs outside the graphs, so it can read any slot.

    Between attentions. K with V, and gate with up, are multiplied as one stacked
    matrix. Q stays apart: stacking it makes cuBLAS pick a kernel that rounds
    differently. Casts are folded into the operation that needs them.

    `matches_reference` checks all of this bit for bit before the stage is used.
    """
    SLOTS = 8  # requests that can be active at once

    def __init__(self, model, stack=True):
        self.stack = stack
        super().__init__(model, 1)

    def allocate_cache(self):
        m = self.model
        self.repeats = m.heads // m.kv_heads
        wide = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=m.device)
        self.slots = [wide(m.layer_count, 2, m.kv_heads, self.repeats, MAX_POSITIONS, m.head_dim)
                      for _ in range(self.SLOTS)]
        self.owners, self.filled = [lambda: None] * self.SLOTS, [0] * self.SLOTS
        self.clock, self.used = 0, [0] * self.SLOTS
        self.wide_query, self.wide_output = wide(m.heads, 1, m.head_dim), wide(m.heads, 1, m.head_dim)
        # This token's rotated Q and K and its V, by layer: [layer, Q heads + K heads + V heads, dim].
        self.new = torch.zeros(m.layer_count, m.heads + 2 * m.kv_heads, m.head_dim, dtype=m.dtype, device=m.device)
        self.new_kv = self.new[:, m.heads:].view(m.layer_count, 2, m.kv_heads, 1, 1, m.head_dim)

        # FP32 tensors, not numbers: they make PyTorch compute in FP32 without a separate cast.
        scale = math.sqrt(m.layers[0].self_attn.scaling)  # applied to both Q and K
        self.query_scale = torch.tensor([scale], device=m.device)
        self.kv_scale = torch.tensor([scale, 1.0], device=m.device).view(2, 1, 1, 1, 1).expand(2, 1, self.repeats, 1, 1)
        self.zero = torch.zeros(1, device=m.device)
        half = m.head_dim // 2
        self.sign = torch.ones(m.head_dim, dtype=m.dtype, device=m.device)
        self.sign[:half] = -1

        if self.stack:
            attention, mlp = [x.self_attn for x in m.layers], [x.mlp for x in m.layers]
            self.kv_weights = [torch.cat((a.k_proj.weight, a.v_proj.weight)).t() for a in attention]
            self.kv_biases = [torch.cat((a.k_proj.bias, a.v_proj.bias)) for a in attention]
            self.gate_up_weights = [torch.cat((x.gate_proj.weight, x.up_proj.weight)).t() for x in mlp]

    # Between attentions. Hidden states are [1, hidden] here.

    def _piece(self, i):
        m = self.model
        if i == 0:
            self.cos.copy_(m.cos.index_select(2, self.positions))
            self.sin.copy_(m.sin.index_select(2, self.positions) * self.sign)
            self.residual.copy_(m.embed(self.tokens))
        else:
            self.finish(i - 1, self.residual[0], self.wide_output.to(m.dtype).view(1, -1))
        if i == m.layer_count:
            self.out_token.copy_(m.next_token(self.residual))
        else:
            self.project(i, self.residual[0])

    def norm(self, layer, x):
        """Qwen2RMSNorm. Squares of FP16 numbers are exact in FP32."""
        mean = torch.addcmul(self.zero, x, x).mean(-1, keepdim=True)
        scaled = torch.mul(x, torch.rsqrt(mean + layer.variance_epsilon), out=torch.empty_like(x))
        return layer.weight * scaled

    def project(self, i, x):
        m, new = self.model, self.new[i]
        h = self.norm(m.layers[i].input_layernorm, x)
        attn = m.layers[i].self_attn
        parts = [(layer.weight.t(), layer.bias) for layer in (attn.q_proj, attn.k_proj, attn.v_proj)]
        if self.stack:
            parts[1:] = [(self.kv_weights[i], self.kv_biases[i])]
        outputs = new.view(1, -1).split([weight.shape[1] for weight, _ in parts], dim=-1)
        for (weight, bias), out in zip(parts, outputs):
            # addmm, as in the reference: adding the bias separately would round twice.
            torch.addmm(bias, h, weight, out=out)
        # Rotate Q and K together. The sign of _rotate_half is already in self.sin.
        qk, half = new[:m.heads + m.kv_heads], m.head_dim // 2
        swapped = torch.cat((qk[:, half:], qk[:, :half]), dim=-1)
        torch.add(qk * self.cos[0, 0], swapped * self.sin[0, 0], out=qk)
        torch.mul(new[:m.heads, None], self.query_scale, out=self.wide_query)

    def finish(self, i, x, attended):
        layer, mlp = self.model.layers[i], self.model.layers[i].mlp
        x = x + torch.mm(attended, layer.self_attn.o_proj.weight.t())
        h = self.norm(layer.post_attention_layernorm, x)
        if self.stack:
            gate, up = torch.mm(h, self.gate_up_weights[i]).chunk(2, dim=-1)
        else:
            gate, up = torch.mm(h, mlp.gate_proj.weight.t()), torch.mm(h, mlp.up_proj.weight.t())
        torch.add(x, torch.mm(mlp.act_fn(gate) * up, mlp.down_proj.weight.t()), out=self.residual[0])

    # Cache slots

    def load(self, state):
        """Give `state` a slot and fill in what it lacks."""
        owners = [owner() for owner in self.owners]
        if state in owners:
            slot = owners.index(state)
        else:
            free = [i for i, owner in enumerate(owners) if owner is None]
            slot = free[0] if free else min(range(self.SLOTS), key=lambda i: self.used[i])
            self.owners[slot], self.filled[slot] = weakref.ref(state), 0
        self.clock += 1
        self.used[slot] = self.clock
        start, end = self.filled[slot], state.length
        if start < end:
            entries = state.kv[:, :, 0, :, None, start:end]
            torch.mul(entries, self.kv_scale, out=self.slots[slot][..., start:end, :])
        self.resident = slot

    def store(self, state, start, end):
        state.kv[..., start:end, :].copy_(self.new_kv.view(state.kv[..., start:end, :].shape))
        state.length = self.filled[self.resident] = end

    def forget(self):
        self.owners, self.resident = [lambda: None] * self.SLOTS, None

    def attend_all(self, end):
        m = self.model
        slot = self.slots[self.resident]
        newest = slot[..., end - 1:end, :].unbind(0)
        entries = self.new_kv.unbind(0)
        heads = slot[..., :end, :].reshape(m.layer_count, 2, m.heads, end, m.head_dim)
        keys, values = heads[:, 0].transpose(2, 3).unbind(0), heads[:, 1].unbind(0)

        def attend(i):
            torch.mul(entries[i], self.kv_scale, out=newest[i])
            weights = torch.softmax(torch.bmm(self.wide_query, keys[i]), dim=-1)
            torch.bmm(weights, values[i], out=self.wide_output)
        return attend

    def matches_reference(self):
        """Compare whole decodes with the plain one-token stage, bit for bit, on random caches."""
        m = self.model
        noise = torch.Generator(m.device).manual_seed(0)
        start = State(m, MAX_POSITIONS)
        start.kv.normal_(generator=noise).mul_(4)
        for n in (1, 2, 3, 17, 127, 128, 300, 511, MAX_POSITIONS - 1):
            token = 7 * n % len(m.ids)
            plain, fast = State(m, n + 1), State(m, n + 1)
            for state in (plain, fast):
                state.kv.copy_(start.kv[..., :n + 1, :])
                state.length = n
            chunk = m.begin(plain, [token])
            m.advance(chunk, m.layer_count)
            m.run_single(self, fast, token)
            if not torch.equal(plain.kv, fast.kv) or m.first_token(chunk) != m._read(self.out_token):
                return False
        # The cache shows every layer's output except the last one's.
        for _ in range(8):
            x, attended = (torch.empty(1, 1, m.hidden, dtype=m.dtype, device=m.device).normal_(generator=noise)
                           for _ in range(2))
            self.finish(m.layer_count - 1, x[0], attended[0])
            if not torch.equal(self.residual, m.finish(m.layer_count - 1, x, attended)):
                return False
        self.forget()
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
        # The fastest decode that passes its own check on this GPU and model.
        self.decode_kind, self.single = "plain", None
        for kind, stack in (("stacked", True), ("fast", False)) if self.device == "cuda" else ():
            stage = FastDecodeStage(self, stack)
            if stage.matches_reference():
                self.decode_kind, self.single = kind, stage
                break
        if self.single is None:
            self.single = Stage(self, 1)

    def forget(self):
        """Drop every reference to request state."""
        self.single.forget()
        self.full.forget()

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
        self.run_single(self.single, state, token)
        return self._read(self.single.out_token)

    def run_single(self, stage, state, token):
        n = state.length
        stage.load(state)
        stage.tokens.fill_(token)
        stage.positions.fill_(n)
        attend = stage.attend_all(n + 1)
        for i in range(self.layer_count):
            stage.pieces[i]()
            attend(i)
        stage.pieces[-1]()
        stage.store(state, n, n + 1)
