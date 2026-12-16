"""Pure-PyTorch reference forward for Qwen3 (dense). No custom kernels, no HF model classes.

This is the spec and the debugger: slow and simple on purpose. Weights are read straight
from the .safetensors files.

    model = Qwen3Ref.from_pretrained("models/Qwen3-1.7B")
    logits, hidden = model.forward(input_ids, return_hidden=True)   # full-sequence, no cache
    tokens = model.generate(input_ids, max_new_tokens=32)           # greedy, with KV cache
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import torch
from safetensors import safe_open


@dataclass
class Qwen3Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    tie_word_embeddings: bool
    max_position_embeddings: int

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "Qwen3Config":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        return cls(
            hidden_size=c["hidden_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
            intermediate_size=c["intermediate_size"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta") or c["rope_parameters"]["rope_theta"],  # transformers 5 nests it
            vocab_size=c["vocab_size"],
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            max_position_embeddings=c["max_position_embeddings"],
        )


def load_weights(model_dir: str, device="cuda", dtype=torch.float16) -> dict[str, torch.Tensor]:
    w = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                w[k] = f.get_tensor(k).to(device=device, dtype=dtype)
    return w


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x * rsqrt(mean(x^2) + eps) * weight, computed in fp32, cast back to x.dtype."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float):
    """cos/sin tables [seq, head_dim/2] in fp32. freq_i = theta^(-2i/head_dim)."""
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    ang = positions.float()[:, None] * inv_freq[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half layout. x: [seq, heads, head_dim]. Math in fp32, cast back."""
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class Qwen3Ref:
    def __init__(self, cfg: Qwen3Config, weights: dict[str, torch.Tensor]):
        self.cfg = cfg
        self.w = weights
        self.lm_head = weights["model.embed_tokens.weight"] if cfg.tie_word_embeddings or "lm_head.weight" not in weights \
            else weights["lm_head.weight"]

    @classmethod
    def from_pretrained(cls, model_dir: str, device="cuda", dtype=torch.float16) -> "Qwen3Ref":
        return cls(Qwen3Config.from_pretrained(model_dir), load_weights(model_dir, device, dtype))

    def _linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """x [..., K] @ weight[N, K].T -> [..., N]. Every projection goes through here so a
        subclass can swap in a custom GEMM."""
        return x @ weight.T

    def _update_cache(self, i: int, k: torch.Tensor, v: torch.Tensor, cache: dict):
        """Append this call's k, v to layer i's cache and return the full [total_len, kv_heads,
        head_dim] tensors. Simple growing cache; a subclass can swap in a preallocated one."""
        if i in cache:
            k = torch.cat([cache[i][0], k], dim=0)
            v = torch.cat([cache[i][1], v], dim=0)
        cache[i] = (k, v)
        return k, v

    def _sample(self, logits: torch.Tensor) -> int:
        """Greedy pick from one row of logits."""
        return int(logits.argmax())

    def _attention(self, i: int, h: torch.Tensor, positions: torch.Tensor, cache: dict | None):
        c, w = self.cfg, self.w
        p = f"model.layers.{i}.self_attn."
        S = h.shape[0]
        q = self._linear(h, w[p + "q_proj.weight"]).view(S, c.num_attention_heads, c.head_dim)
        k = self._linear(h, w[p + "k_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)
        v = self._linear(h, w[p + "v_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)

        # QK-norm: RMSNorm over head_dim per head, before RoPE.
        q = rmsnorm(q, w[p + "q_norm.weight"], c.rms_norm_eps)
        k = rmsnorm(k, w[p + "k_norm.weight"], c.rms_norm_eps)

        cos, sin = rope_cos_sin(positions, c.head_dim, c.rope_theta)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            k, v = self._update_cache(i, k, v, cache)

        T = k.shape[0]
        group = c.num_attention_heads // c.num_key_value_heads
        k = k.repeat_interleave(group, dim=1)  # GQA: [T, heads, head_dim]
        v = v.repeat_interleave(group, dim=1)

        # [heads, S, T] scores; softmax in fp32.
        scores = torch.einsum("shd,thd->hst", q.float(), k.float()) / (c.head_dim ** 0.5)
        # Query s sits at absolute position T - S + s; it may attend to keys t <= that.
        qpos = torch.arange(T - S, T, device=h.device)[:, None]
        kpos = torch.arange(T, device=h.device)[None, :]
        scores = scores.masked_fill(kpos > qpos, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.einsum("hst,thd->shd", probs, v).reshape(S, c.num_attention_heads * c.head_dim)
        return self._linear(out, w[p + "o_proj.weight"])

    def _mlp(self, i: int, h: torch.Tensor):
        w, p = self.w, f"model.layers.{i}.mlp."
        gate = self._linear(h, w[p + "gate_proj.weight"])
        up = self._linear(h, w[p + "up_proj.weight"])
        return self._linear(torch.nn.functional.silu(gate) * up, w[p + "down_proj.weight"])

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor | None = None,
                cache: dict | None = None, return_hidden: bool = False, last_only: bool = False):
        """input_ids: [seq] (single sequence). Returns logits [seq, vocab] (and, if asked,
        a dict with the residual stream after the embedding and after each layer, plus the
        per-layer max |x| for the fp16 range check).

        Note on comparing to HF: HF's hidden_states[0] is the embeddings, hidden_states[1..L-1]
        are the layer outputs, and the LAST entry is already passed through the final norm.
        Here hidden["layers"][L-1] is the raw layer output; apply the final norm to compare."""
        c, w = self.cfg, self.w
        S = input_ids.shape[0]
        if positions is None:
            start = cache[0][0].shape[0] if cache and 0 in cache else 0
            positions = torch.arange(start, start + S, device=input_ids.device)

        x = w["model.embed_tokens.weight"][input_ids]
        hidden = {"embed": x, "layers": [], "absmax": []}
        for i in range(c.num_hidden_layers):
            p = f"model.layers.{i}."
            h = rmsnorm(x, w[p + "input_layernorm.weight"], c.rms_norm_eps)
            x = x + self._attention(i, h, positions, cache)
            h = rmsnorm(x, w[p + "post_attention_layernorm.weight"], c.rms_norm_eps)
            x = x + self._mlp(i, h)
            if return_hidden:
                hidden["layers"].append(x)
                hidden["absmax"].append(x.abs().max().item())

        if last_only:  # generation only needs the last position: skip the lm_head on the rest
            x = x[-1:]
        x = rmsnorm(x, w["model.norm.weight"], c.rms_norm_eps)
        logits = self._linear(x, self.lm_head)
        return (logits, hidden) if return_hidden else logits

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32, eos_id: int | None = None) -> list[int]:
        """Greedy decoding with a simple KV cache: prefill once, then one token per step."""
        cache: dict = {}
        out: list[int] = []
        logits = self.forward(input_ids, cache=cache)
        for _ in range(max_new_tokens):
            nxt = self._sample(logits[-1])
            out.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
            logits = self.forward(torch.tensor([nxt], device=input_ids.device), cache=cache)
        return out


def main():
    import argparse
    import time

    from transformers import AutoTokenizer  # tokenizer only; the model is ours

    ap = argparse.ArgumentParser(description="Run the pure-PyTorch Qwen3 reference.")
    ap.add_argument("model_dir", help="directory with config.json, *.safetensors, tokenizer files")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = Qwen3Ref.from_pretrained(args.model_dir, device=args.device)
    ids = torch.tensor(tok(args.prompt)["input_ids"], device=args.device)
    print(f"prompt tokens: {ids.tolist()}")

    # fp16 range check: residual-stream max |x| per layer (fp16 overflows at 65504).
    logits, hidden = model.forward(ids, return_hidden=True)
    print(f"layer absmax: min={min(hidden['absmax']):.1f} max={max(hidden['absmax']):.1f} "
          f"(last layer {hidden['absmax'][-1]:.1f}); fp16 limit 65504")
    print(f"logits finite: {bool(torch.isfinite(logits).all())}")

    t0 = time.time()
    new = model.generate(ids, max_new_tokens=args.max_new_tokens, eos_id=tok.eos_token_id)
    dt = time.time() - t0
    print(f"generated ids: {new}")
    print(f"output: {args.prompt}{tok.decode(new)}")
    print(f"{len(new) / dt:.1f} tok/s (reference, unoptimized)")


if __name__ == "__main__":
    main()
