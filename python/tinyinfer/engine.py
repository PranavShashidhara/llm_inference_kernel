"""Batch-1 greedy text generation on the custom kernels.

    cd python
    python -m tinyinfer.engine --model ../models/Qwen3-1.7B --prompt "Hello" --max-tokens 64
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import torch

from .models.qwen3_custom import Qwen3Custom
from .models.qwen3_ref import Qwen3Config, load_weights
from .ops import TORCH_OPS, build_ops


@dataclass
class Result:
    tokens: list[int]      # generated ids, including the EOS token if one was produced
    prompt_tokens: int
    prefill_s: float       # prompt in -> first token out
    decode_s: float        # the remaining len(tokens) - 1 tokens
    finish_reason: str     # "eos" or "length"

    @property
    def decode_tok_s(self) -> float:
        return (len(self.tokens) - 1) / self.decode_s if len(self.tokens) > 1 else 0.0


def read_eos_ids(model_dir: str) -> set[int]:
    """Qwen3 lists its stop tokens in generation_config.json (an int or a list)."""
    ids: set[int] = set()
    for name in ("config.json", "generation_config.json"):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            with open(path) as f:
                eos = json.load(f).get("eos_token_id")
            if eos is not None:
                ids.update(eos if isinstance(eos, list) else [eos])
    return ids


class Engine:
    def __init__(self, model: Qwen3Custom, eos_ids: set[int] | None = None):
        self.model = model
        self.eos_ids = eos_ids or set()
        self.device = model.lm_head.device

    @classmethod
    def from_pretrained(cls, model_dir: str, device: str = "cuda", max_len: int = 4096,
                        ops: dict | None = None) -> "Engine":
        if ops is None:
            ops = build_ops() if device.startswith("cuda") else dict(TORCH_OPS)
        model = Qwen3Custom(Qwen3Config.from_pretrained(model_dir), load_weights(model_dir, device),
                            ops, max_len=max_len)
        return cls(model, read_eos_ids(model_dir))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 64, ignore_eos: bool = False,
                 on_token=None) -> Result:
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("need a non-empty prompt and max_new_tokens >= 1")
        # the last generated token is never fed back, so it needs no cache slot
        need = len(prompt_ids) + max_new_tokens - 1
        if need > self.model.max_len:
            raise ValueError(f"prompt + output needs {need} cache slots, max_len is {self.model.max_len}")

        cache: dict = {}
        tokens: list[int] = []
        reason = "length"
        self._sync()
        t0 = time.perf_counter()
        ids = torch.tensor(prompt_ids, device=self.device)
        logits = self.model.forward(ids, cache=cache, last_only=True)
        t_first = t0
        while True:
            tok = self.model._sample(logits[-1])
            tokens.append(tok)
            if len(tokens) == 1:
                self._sync()
                t_first = time.perf_counter()
            if on_token:
                on_token(tok)
            if not ignore_eos and tok in self.eos_ids:
                reason = "eos"
                break
            if len(tokens) == max_new_tokens:
                break
            logits = self.model.forward(torch.tensor([tok], device=self.device), cache=cache, last_only=True)
        self._sync()
        return Result(tokens, len(prompt_ids), t_first - t0, time.perf_counter() - t_first, reason)


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description="Generate text with tinyinfer (greedy, batch 1).")
    ap.add_argument("--model", required=True, help="directory with config.json, *.safetensors, tokenizer")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=4096, help="KV cache capacity in tokens")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt in the model's chat template")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.chat:
        text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                       add_generation_prompt=True)
    else:
        text = args.prompt
    engine = Engine.from_pretrained(args.model, device=args.device, max_len=args.max_len)
    r = engine.generate(tok(text)["input_ids"], max_new_tokens=args.max_tokens)
    print(tok.decode(r.tokens, skip_special_tokens=True))
    print(f"\n{r.prompt_tokens} prompt tokens, {len(r.tokens)} generated (stopped: {r.finish_reason})")
    print(f"prefill (first token): {r.prefill_s * 1e3:.1f} ms; decode: {r.decode_tok_s:.1f} tok/s")


if __name__ == "__main__":
    main()
