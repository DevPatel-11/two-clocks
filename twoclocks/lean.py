"""Qwen2 forward passes that are cheaper to launch but keep the same bits.

Every pass runs the reference's tensor operations on the reference's shapes, one
request at a time, so its FP16 results are bit-identical (tools/probe.py checks
this). Attention goes through Transformers' own SDPA wrapper, because the
wrapper's arguments decide which kernel PyTorch picks.

Launching about a thousand small kernels from Python takes longer than running
them. Only attention depends on the cache length, so everything between two
attention calls is captured once as a CUDA graph and replayed for every request
and position. A Stage holds those graphs for one input length: 1 for decode and
128 for full prefill chunks. Shorter last chunks run without graphs.

A prefill chunk can stop after any layer and resume later.
"""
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

    def __init__(self, state, n, final, mask, hidden):
        self.state, self.final, self.mask, self.hidden = state, final, mask, hidden
        self.start, self.end = state.length, state.length + n
        self.layer = 0


class Stage:
    """Fixed buffers and graphs for forwards of exactly n tokens."""

    def __init__(self, model, n):
        self.model, self.n = model, n
        make = lambda *shape: torch.zeros(shape, dtype=model.dtype, device=model.device)
        self.tokens = torch.zeros(1, n, dtype=torch.long, device=model.device)
        self.positions = torch.zeros(n, dtype=torch.long, device=model.device)
        self.cos, self.sin = make(1, 1, n, model.head_dim), make(1, 1, n, model.head_dim)
        self.residual, self.attended = make(1, n, model.hidden), make(1, n, model.hidden)
        self.query = make(1, model.heads, n, model.head_dim)
        self.out_token = torch.zeros((), dtype=torch.long, device=model.device)
        # Graphs have fixed addresses, so the running request's cache is copied here.
        self.kv = State(model, MAX_POSITIONS).kv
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
        pool = torch.cuda.graph_pool_handle()
        self.pieces = []
        for i in pieces:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                self._piece(i)
            self.pieces.append(graph.replay)

    def _piece(self, i):
        """Everything after attention i-1 and before attention i."""
        model = self.model
        if i == 0:
            self.cos.copy_(model.cos.index_select(2, self.positions))
            self.sin.copy_(model.sin.index_select(2, self.positions))
            x = model.embed(self.tokens)
        else:
            x = model.finish(i - 1, self.residual, self.attended)
        if i == model.layer_count:
            self.out_token.copy_(model.next_token(x))
            return
        q, k, v = model.project(i, x, self.cos, self.sin)
        self.kv[i, 0].index_copy_(2, self.positions, k)
        self.kv[i, 1].index_copy_(2, self.positions, v)
        self.query.copy_(q)
        self.residual.copy_(x)

    def load(self, state):
        if self.resident is not state:
            n = state.length
            self.kv[..., :n, :].copy_(state.kv[..., :n, :])
            self.resident = state

    def store(self, state, start, end):
        state.kv[..., start:end, :].copy_(self.kv[..., start:end, :])
        state.length = end

    def attend(self, i, end, mask):
        self.attended.copy_(self.model.attend(i, self.query, self.kv, end, mask))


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
        self.single, self.full = Stage(self, 1), Stage(self, CHUNK)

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
        tokens = torch.tensor([ids], device=self.device)
        if n != CHUNK:
            return Chunk(state, n, final, mask, self.embed(tokens))
        self.full.load(state)
        self.full.tokens.copy_(tokens)
        self.full.positions.copy_(torch.arange(start, start + n, device=self.device))
        return Chunk(state, n, final, mask, None)

    def advance(self, chunk, layers):
        """Run up to `layers` more layers. Returns True when the chunk is finished."""
        step = self._staged_layer if chunk.hidden is None else self._direct_layer
        for i in range(chunk.layer, min(chunk.layer + layers, self.layer_count)):
            step(chunk, i)
            chunk.layer = i + 1
        if chunk.layer < self.layer_count:
            return False
        if chunk.hidden is None:
            if chunk.final:
                self.full.pieces[-1]()
            self.full.store(chunk.state, chunk.start, chunk.end)
        chunk.state.length = chunk.end
        return True

    def _staged_layer(self, chunk, i):
        self.full.pieces[i]()
        # After the last layer's keys and values, only a next token needs more work.
        if chunk.final or i + 1 < self.layer_count:
            self.full.attend(i, chunk.end, chunk.mask)

    def _direct_layer(self, chunk, i):
        kv, span = chunk.state.kv, slice(chunk.start, chunk.end)
        q, k, v = self.project(i, chunk.hidden, self.cos[:, :, span], self.sin[:, :, span])
        kv[i, 0, :, :, span] = k
        kv[i, 1, :, :, span] = v
        chunk.hidden = self.finish(i, chunk.hidden, self.attend(i, q, kv, chunk.end, chunk.mask))

    def first_token(self, chunk):
        return self._read(self.full.out_token if chunk.hidden is None else self.next_token(chunk.hidden))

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
        for i in range(self.layer_count):
            stage.pieces[i]()
            stage.attend(i, n + 1, None)
        stage.pieces[-1]()
        stage.store(state, n, n + 1)
        return self._read(stage.out_token)
