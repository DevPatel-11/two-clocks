"""Qwen2 forward passes that are cheaper to launch but keep the same bits.

Every pass runs the reference's tensor operations on the reference's shapes, one
request at a time, so its FP16 results are bit-identical (tools/probe.py checks
this). Attention goes through Transformers' own SDPA wrapper, because the
wrapper's arguments decide which kernel PyTorch picks.

Decode: launching about a thousand small kernels from Python takes longer than
running them. Only attention depends on the cache length, so everything between
two attention calls is captured once as a CUDA graph and replayed for every
request and position. That is one graph per layer plus one.

Prefill: a chunk can stop after any layer and resume later.
"""
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MAX_POSITIONS = 768 + 64


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class State:
    """KV cache of one request: [layer, key/value, 1, heads, position, dim]."""

    def __init__(self, model, capacity):
        self.kv = torch.empty(model.layer_count, 2, 1, model.kv_heads, capacity, model.head_dim,
                              dtype=model.dtype, device=model.device)
        self.length = 0


class PrefillChunk:
    """One chunk in flight. `layer` is the next layer to run."""

    def __init__(self, state, hidden, mask):
        self.state, self.hidden, self.mask = state, hidden, mask
        self.layer = 0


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
        self._build_decode()

    # Shared pieces

    def _project(self, i, x, cos, sin):
        attn, n = self.layers[i].self_attn, x.shape[1]
        h = self.layers[i].input_layernorm(x)
        q = attn.q_proj(h).view(1, n, self.heads, self.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v

    def _attend(self, i, q, kv, end, mask):
        attn = self.layers[i].self_attn
        out, _ = sdpa_attention_forward(attn, q, kv[i, 0, :, :, :end], kv[i, 1, :, :, :end], mask,
                                        scaling=attn.scaling)
        return out.reshape(1, q.shape[2], -1)

    def _finish(self, i, x, attended):
        layer = self.layers[i]
        x = x + layer.self_attn.o_proj(attended)
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def _token(self, hidden):
        """Lowest ID among the largest next-token logits; vocab_size means NaN."""
        logits = self.head(self.norm(hidden)[:, -1:])[0, -1]
        return torch.where(logits == logits.max(), self.ids, len(self.ids)).min()

    def _read(self, token):
        token = int(token)  # waits for the GPU
        if token == len(self.ids):
            raise FloatingPointError("logits contain NaN")
        return token

    # Prefill

    def begin(self, state, ids):
        n, start = len(ids), state.length
        hidden = self.embed(torch.tensor([ids], device=self.device))
        # Same choice as Transformers: no mask for a first chunk or a single token.
        # Its wrapper then sets is_causal for the first chunk.
        mask = None
        if start and n > 1:
            mask = torch.ones(n, start + n, dtype=torch.bool, device=self.device).tril(start)[None, None]
        return PrefillChunk(state, hidden, mask)

    def advance(self, chunk, layers):
        """Run up to `layers` more layers. Returns True when the chunk is finished."""
        state, start = chunk.state, chunk.state.length
        end = start + chunk.hidden.shape[1]
        cos, sin = self.cos[:, :, start:end], self.sin[:, :, start:end]
        for i in range(chunk.layer, min(chunk.layer + layers, self.layer_count)):
            q, k, v = self._project(i, chunk.hidden, cos, sin)
            state.kv[i, 0, :, :, start:end] = k
            state.kv[i, 1, :, :, start:end] = v
            chunk.hidden = self._finish(i, chunk.hidden, self._attend(i, q, state.kv, end, chunk.mask))
            chunk.layer = i + 1
        if chunk.layer < self.layer_count:
            return False
        state.length = end
        return True

    def first_token(self, chunk):
        return self._read(self._token(chunk.hidden))

    def wait(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    # Decode

    def _build_decode(self):
        make = lambda *shape: torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.in_token = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.in_position = torch.zeros(1, dtype=torch.long, device=self.device)
        self.out_token = torch.zeros((), dtype=torch.long, device=self.device)
        self.d_cos, self.d_sin = make(1, 1, 1, self.head_dim), make(1, 1, 1, self.head_dim)
        self.d_residual, self.d_attended = make(1, 1, self.hidden), make(1, 1, self.hidden)
        self.d_query = make(1, self.heads, 1, self.head_dim)
        # Graphs have fixed addresses, so the decoding request's cache is copied here.
        self.working = State(self, MAX_POSITIONS)
        self.resident = None

        pieces = range(self.layer_count + 1)
        if self.device != "cuda":
            self.pieces = [lambda i=i: self._piece(i) for i in pieces]
            return
        for i in pieces:
            self._piece(i)  # warm up before capture
        torch.cuda.synchronize()
        # Pieces talk only through the tensors above, which live outside the pool,
        # so sharing the pool cannot overwrite anything a later piece needs.
        pool = torch.cuda.graph_pool_handle()
        self.graphs = []
        for i in pieces:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                self._piece(i)
            self.graphs.append(graph)
        self.pieces = [g.replay for g in self.graphs]

    def _piece(self, i):
        """Everything after attention i-1 and before attention i."""
        if i == 0:
            self.d_cos.copy_(self.cos.index_select(2, self.in_position))
            self.d_sin.copy_(self.sin.index_select(2, self.in_position))
            x = self.embed(self.in_token)
        else:
            x = self._finish(i - 1, self.d_residual, self.d_attended)
        if i == self.layer_count:
            self.out_token.copy_(self._token(x))
            return
        q, k, v = self._project(i, x, self.d_cos, self.d_sin)
        self.working.kv[i, 0].index_copy_(2, self.in_position, k)
        self.working.kv[i, 1].index_copy_(2, self.in_position, v)
        self.d_query.copy_(q)
        self.d_residual.copy_(x)

    def decode(self, state, token):
        """Feed one committed token and return the next one."""
        n, kv = state.length, self.working.kv
        if self.resident is not state:
            kv[..., :n, :].copy_(state.kv[..., :n, :])
            self.resident = state
        self.in_token.fill_(token)
        self.in_position.fill_(n)
        for i in range(self.layer_count):
            self.pieces[i]()
            self.d_attended.copy_(self._attend(i, self.d_query, kv, n + 1, None))
        self.pieces[-1]()
        state.kv[..., n:n + 1, :].copy_(kv[..., n:n + 1, :])
        state.length = n + 1
        return self._read(self.out_token)
