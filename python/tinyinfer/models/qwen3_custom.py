"""Qwen3 with the ops from tinyinfer.ops (custom CUDA kernels) and a preallocated KV cache.
qwen3_ref.py stays pure PyTorch and remains the oracle."""
from __future__ import annotations

import contextlib

import torch

from ..layers.mlp import DenseMLP
from . import qwen3_ref
from .qwen3_ref import Qwen3Ref


class Qwen3Custom(Qwen3Ref):
    """Same weights, same math, but the ops listed in TORCH_OPS come from `ops`, and the
    KV cache is preallocated (max_len tokens) instead of grown with torch.cat.

    qwen3_ref looks up rmsnorm and apply_rope as module globals at call time, so we
    point those names at our ops for the duration of forward() and restore them after.
    The MLP, projections, cache update and sampling are methods, so they are overridden.
    """

    def __init__(self, cfg, weights, ops: dict, max_len: int = 4096):
        super().__init__(cfg, weights)
        self.ops = ops
        self.max_len = min(max_len, cfg.max_position_embeddings)
        self._rope = None   # (cos, sin) for the current forward; positions are the same in every layer

    @contextlib.contextmanager
    def _patched(self):
        saved = (qwen3_ref.rmsnorm, qwen3_ref.apply_rope)
        qwen3_ref.rmsnorm, qwen3_ref.apply_rope = self.ops["rmsnorm"], self.ops["rope"]
        try:
            yield
        finally:
            qwen3_ref.rmsnorm, qwen3_ref.apply_rope = saved

    def forward(self, *args, **kwargs):
        self._rope = None   # the cos/sin tables depend only on positions: build them once per forward, not per layer
        with self._patched():
            return super().forward(*args, **kwargs)

    def _mlp(self, i: int, h: torch.Tensor):
        w, p = self.w, f"model.layers.{i}.mlp."
        mlp = DenseMLP(w[p + "gate_proj.weight"], w[p + "up_proj.weight"], w[p + "down_proj.weight"],
                       linear=self._linear, swiglu=self.ops["swiglu"])
        return mlp(h)

    def _linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        single_row = x.numel() == x.shape[-1]  # decode: one token
        return self.ops["gemv" if single_row else "gemm"](x, weight)

    def _update_cache(self, i: int, k: torch.Tensor, v: torch.Tensor, cache: dict):
        """Preallocated KV cache. cache[i] holds views of the filled part, so its length
        still tells forward() the next position. The full buffers live in the same dict,
        so two generations never share them."""
        past = cache[i][0].shape[0] if i in cache else 0
        end = past + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"KV cache full: need {end} tokens, max_len is {self.max_len}")
        if ("buf", i) not in cache:
            cache["buf", i] = tuple(t.new_empty((self.max_len, *t.shape[1:])) for t in (k, v))
        kbuf, vbuf = cache["buf", i]
        self.ops["kv_write"](kbuf, k, past)
        self.ops["kv_write"](vbuf, v, past)
        cache[i] = (kbuf[:end], vbuf[:end])
        return cache[i]

    def _sample(self, logits: torch.Tensor) -> int:
        return int(self.ops["argmax"](logits))

    def _attention(self, i: int, h: torch.Tensor, positions: torch.Tensor, cache: dict | None):
        """Same as Qwen3Ref._attention up to the cache update; the GQA/mask/softmax/PV block is the
        `attention` op (S == 1 -> decode kernel, S > 1 -> prefill kernel). Keeps the reference's
        _attention as the oracle."""
        c, w = self.cfg, self.w
        p = f"model.layers.{i}.self_attn."
        S = h.shape[0]
        q = self._linear(h, w[p + "q_proj.weight"]).view(S, c.num_attention_heads, c.head_dim)
        k = self._linear(h, w[p + "k_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)
        v = self._linear(h, w[p + "v_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)
        q = self.ops["rmsnorm"](q, w[p + "q_norm.weight"], c.rms_norm_eps)
        k = self.ops["rmsnorm"](k, w[p + "k_norm.weight"], c.rms_norm_eps)
        if self._rope is None:
            self._rope = qwen3_ref.rope_cos_sin(positions, c.head_dim, c.rope_theta)
        cos, sin = self._rope
        q, k = self.ops["rope"](q, cos, sin), self.ops["rope"](k, cos, sin)
        if cache is not None:
            k, v = self._update_cache(i, k, v, cache)
        out = self.ops["attention"](q, k, v).reshape(S, c.num_attention_heads * c.head_dim)
        return self._linear(out, w[p + "o_proj.weight"])
