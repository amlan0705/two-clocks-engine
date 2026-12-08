"""Fast decode path that keeps the reference numerics.

The reference one-token decode spends most of its time in Python and kernel
launches, not on the GPU. This runner executes the same operations as the
Hugging Face Qwen2 forward, in the same order and on the same shapes, but
replays the dense parts of every layer from CUDA graphs:

  pre      embed_tokens + rotary cos/sin                  (graph)
  layer.A  input_layernorm, q/k/v projections, RoPE       (graph)
  attn     DynamicCache.update + the model's SDPA call    (eager, per request)
  layer.B  o_proj, residual, post_attention_layernorm,
           MLP, residual                                  (graph)
  final    norm, lm_head, argmax                          (graph)

Attention stays eager because the KV length changes every token; it calls the
very same `DynamicCache.update` and attention interface that the model uses,
with the same mask, so its kernels and inputs match the reference.

`batch` is the number of requests decoded together. batch=1 keeps every GEMM at
M=1, exactly like the reference. batch>1 shares the dense layers across
requests (M=batch) while attention stays per request; that changes GEMM shapes
and must pass bench/exactness.py before it is used for scored runs.
"""
from __future__ import annotations

from typing import Callable

import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2 import modeling_qwen2 as mq

from .hf_ops import to_device_async


class _Piece:
    """A function over static buffers, replayed from a CUDA graph when available."""

    def __init__(self, fn: Callable[[], object], graph: bool, pool=None):
        self.fn = fn
        self.graph = None
        self.out = None
        if graph:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.out = fn()
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self.out = fn()
            self.graph = g

    def __call__(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self.out = self.fn()
        return self.out


class DecodeRunner:
    def __init__(self, model, batch: int, use_graphs: bool | None = None, pool=None):
        self.model = model
        self.batch = batch
        cfg = model.config
        self.cfg = cfg
        dev = next(model.parameters()).device
        self.device = dev
        dtype = model.model.embed_tokens.weight.dtype
        self.dtype = dtype
        if use_graphs is None:
            use_graphs = dev.type == "cuda"
        self.use_graphs = use_graphs
        core = model.model
        self.layers = list(core.layers[: cfg.num_hidden_layers])
        self.layer_types = list(cfg.layer_types)
        first_attn = self.layers[0].self_attn
        self.head_dim = first_attn.head_dim
        self.attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(cfg._attn_implementation, mq.eager_attention_forward)
        hidden = cfg.hidden_size

        # Static inputs and carried state.
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros((batch, 1), dtype=torch.long, device=dev)
        self.x = torch.zeros((batch, 1, hidden), dtype=dtype, device=dev)
        n_heads = cfg.num_attention_heads
        self.ao = torch.zeros((batch, 1, n_heads * self.head_dim), dtype=dtype, device=dev)
        self._mask_probe = torch.zeros((1, 1, hidden), dtype=dtype, device=dev)
        self._no_masks = {t: None for t in set(cfg.layer_types)}

        if use_graphs and pool is None:
            pool = torch.cuda.graph_pool_handle()

        with torch.no_grad():
            self.pre = _Piece(self._pre_fn, use_graphs, pool)
            self.attn_in = []
            self.attn_out = []
            for layer in self.layers:
                self.attn_in.append(_Piece(self._make_a(layer), use_graphs, pool))
                self.attn_out.append(_Piece(self._make_b(layer), use_graphs, pool))
            self.final = _Piece(self._final_fn, use_graphs, pool)

    # ----- graph bodies (mirror modeling_qwen2 line by line) -----
    def _pre_fn(self):
        emb = self.model.model.embed_tokens(self.ids)
        self.x.copy_(emb)
        cos, sin = self.model.model.rotary_emb(self.x, self.pos)
        return cos, sin

    def _make_a(self, layer):
        attn = layer.self_attn

        def fn():
            hidden_states = layer.input_layernorm(self.x)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)
            q = attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = self.pre.out
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            return q, k, v

        return fn

    def _make_b(self, layer):
        attn = layer.self_attn

        def fn():
            hidden_states = attn.o_proj(self.ao)
            hidden_states = self.x + hidden_states
            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states
            self.x.copy_(hidden_states)
            return None

        return fn

    def _final_fn(self):
        h = self.model.model.norm(self.x)
        logits = self.model.lm_head(h)
        tok = torch.argmax(logits[:, -1, :], dim=-1)
        return logits, tok

    # ----- per-step entry point -----
    def _masks(self, cache, pos_t):
        kw = dict(config=self.cfg, inputs_embeds=self._mask_probe, attention_mask=None,
                  past_key_values=cache, position_ids=pos_t)
        masks = {"full_attention": create_causal_mask(**kw)}
        if "sliding_attention" in self.layer_types:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**kw)
        return masks

    @torch.no_grad()
    def step(self, tokens: list[torch.Tensor], caches: list) -> torch.Tensor:
        """Decode one token for each request. `tokens[i]` is the last committed token
        (device tensor, shape [] or [1]); `caches[i]` its DynamicCache. Returns a
        device tensor of next tokens, shape [batch]."""
        n = len(tokens)
        assert n == self.batch, (n, self.batch)
        positions = [c.get_seq_length() for c in caches]
        self.ids.copy_(torch.stack([t.reshape(()) for t in tokens]).view(n, 1))
        self.pos.copy_(to_device_async(torch.tensor(positions, dtype=torch.long).view(n, 1), self.device))
        # Masks are built before the cache is updated, as in Qwen2Model.forward.
        # For a one-token query without padding the builder returns None (SDPA
        # needs no mask). Once a request has shown that, it cannot change as
        # its cache grows, so later steps skip the builder and the host-to-
        # device copy of its position tensor.
        masks = []
        for c, p in zip(caches, positions):
            if getattr(c, "_tce_decode_mask_none", False):
                masks.append(self._no_masks)
                continue
            m = self._masks(c, to_device_async(torch.tensor([[p]], dtype=torch.long), self.device))
            if all(v is None for v in m.values()):
                c._tce_decode_mask_none = True
            masks.append(m)
        self.pre()
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            q, k, v = self.attn_in[li]()
            ltype = self.layer_types[li]
            for i, cache in enumerate(caches):
                keys, values = cache.update(k[i:i + 1], v[i:i + 1], li)
                out, _ = self.attn_fn(attn, q[i:i + 1], keys, values, masks[i][ltype],
                                      dropout=0.0, scaling=attn.scaling,
                                      sliding_window=attn.sliding_window)
                self.ao[i:i + 1].copy_(out.reshape(1, 1, -1))
            self.attn_out[li]()
        _, tok = self.final()
        return tok

    def last_logits(self) -> torch.Tensor:
        """Logits of the most recent step, shape [batch, vocab] (debug and exactness checks)."""
        return self.final.out[0][:, -1, :]


_RUNNERS: dict = {}


def get_runner(model, batch: int) -> DecodeRunner:
    """Runners hold only immutable weights and static buffers, so they are reused
    across replays (the brief allows keeping compiled code in the worker)."""
    key = (id(model), batch)
    r = _RUNNERS.get(key)
    if r is None:
        r = DecodeRunner(model, batch)
        _RUNNERS[key] = r
    return r
