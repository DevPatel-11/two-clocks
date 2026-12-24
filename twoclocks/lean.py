"""Qwen2 forward passes without the Transformers per-call overhead.

Each pass runs the same tensor operations on the same shapes as the reference,
so its FP16 results should be bit-identical (tools/probe.py checks this).
Two things change: the KV cache is preallocated, and a prefill chunk can stop
after any layer and resume later.
"""
import torch
import torch.nn.functional as F

CHUNK = 128


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class State:
    """KV cache of one request. `length` counts tokens present in every layer."""

    def __init__(self, model, capacity):
        shape = (1, model.kv_heads, capacity, model.head_dim)
        make = lambda: torch.empty(shape, dtype=model.dtype, device=model.device)
        self.keys = [make() for _ in model.layers]
        self.values = [make() for _ in model.layers]
        self.length = 0


class PrefillChunk:
    """One chunk in flight: `layer` is the next layer to run."""

    def __init__(self, state, hidden, mask, causal):
        self.state, self.hidden, self.mask, self.causal = state, hidden, mask, causal
        self.layer = 0


class LeanModel:
    def __init__(self, target, device, max_positions=768 + 64):
        config = target.config
        self.embed, self.norm, self.head = target.model.embed_tokens, target.model.norm, target.lm_head
        self.layers = list(target.model.layers)
        self.device, self.dtype = device, target.lm_head.weight.dtype
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.heads
        self.repeat = self.heads // self.kv_heads
        with torch.inference_mode():
            probe = torch.empty(1, dtype=self.dtype, device=device)
            cos, sin = target.model.rotary_emb(probe, torch.arange(max_positions, device=device)[None])
        self.cos, self.sin = cos[:, None], sin[:, None]

    def _attention(self, attn, i, state, q, k, v, start, mask, causal):
        """q, k, v: projected inputs [1, n, features] of one request."""
        n = q.shape[1]
        q = q.view(1, n, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(1, n, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.cos[:, :, start:start + n], self.sin[:, :, start:start + n]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        end = start + n
        state.keys[i][:, :, start:end] = k
        state.values[i][:, :, start:end] = v
        k, v = self._repeat(state.keys[i][:, :, :end]), self._repeat(state.values[i][:, :, :end])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return out.transpose(1, 2).reshape(1, n, -1)

    def _repeat(self, x):
        b, h, n, d = x.shape
        return x[:, :, None].expand(b, h, self.repeat, n, d).reshape(b, h * self.repeat, n, d)

    def _layer(self, i, x, states, starts, mask=None, causal=False):
        """x is [requests, n, hidden]. Attention runs per request, the rest together."""
        layer = self.layers[i]
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        q, k, v = attn.q_proj(h), attn.k_proj(h), attn.v_proj(h)
        out = [self._attention(attn, i, s, q[j:j + 1], k[j:j + 1], v[j:j + 1], starts[j], mask, causal)
               for j, s in enumerate(states)]
        x = x + attn.o_proj(out[0] if len(out) == 1 else torch.cat(out))
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def begin(self, state, ids):
        n, start = len(ids), state.length
        hidden = self.embed(torch.tensor([ids], device=self.device))
        # Same choice as Transformers: no mask for a first chunk or a single token.
        mask = None
        if start and n > 1:
            mask = torch.ones(n, start + n, dtype=torch.bool, device=self.device).tril(start)[None, None]
        return PrefillChunk(state, hidden, mask, causal=not start and n > 1)

    def advance(self, chunk, layers):
        """Run up to `layers` more layers. Returns True when the chunk is finished."""
        stop = min(chunk.layer + layers, len(self.layers))
        for i in range(chunk.layer, stop):
            chunk.hidden = self._layer(i, chunk.hidden, [chunk.state], [chunk.state.length],
                                       chunk.mask, chunk.causal)
        chunk.layer = stop
        if stop < len(self.layers):
            return False
        chunk.state.length += chunk.hidden.shape[1]
        return True

    def logits(self, hidden):
        """Next-token logits [requests, vocab] from the final layer's output."""
        return self.head(self.norm(hidden)[:, -1:])[:, -1]

    def decode(self, states, tokens):
        """One token for each request, sharing every matrix product."""
        x = self.embed(torch.tensor(tokens, device=self.device)[:, None])
        starts = [s.length for s in states]
        for i in range(len(self.layers)):
            x = self._layer(i, x, states, starts)
        for s in states:
            s.length += 1
        return self.logits(x)
