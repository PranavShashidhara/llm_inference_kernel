"""Accuracy eval: perplexity on a fixed text set plus a small multiple-choice subset.

    python bench/accuracy_eval.py --model models/Qwen3-1.7B --backends hf ref engine

Defaults download WikiText-2 (test) and ARC-Easy (test) through `datasets`. For offline use pass
--text-file (plain text) and --mc-file (JSONL: {"question": str, "choices": [str], "answer": int}).
Exits non-zero if a backend's perplexity or accuracy is further from the first backend than allowed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))


def perplexity(logits_fn, ids: list[int], window: int, device: str) -> float:
    """Non-overlapping windows; every token except each window's first is scored once."""
    total, count = 0.0, 0
    for start in range(0, len(ids), window):
        chunk = torch.tensor(ids[start:start + window], device=device)
        if chunk.numel() < 2:
            break
        logits = logits_fn(chunk)[:-1].float()
        total += F.cross_entropy(logits, chunk[1:], reduction="sum").item()
        count += chunk.numel() - 1
    return math.exp(total / count)


def mc_accuracy(logits_fn, items: list[tuple[list[int], list[list[int]], int]], device: str) -> float:
    """items: (context ids, ids of each choice, correct index). Picks the choice with the highest
    mean token log-probability after the context."""
    correct = 0
    for context, choices, answer in items:
        scores = []
        for choice in choices:
            ids = torch.tensor(context + choice, device=device)
            logp = F.log_softmax(logits_fn(ids)[len(context) - 1:-1].float(), dim=-1)
            scores.append(logp.gather(1, ids[len(context):, None]).mean().item())
        correct += max(range(len(scores)), key=scores.__getitem__) == answer
    return correct / len(items)


def load_text(path: str | None) -> str:
    if path:
        with open(path) as f:
            return f.read()
    from datasets import load_dataset

    return "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])


def load_mc(path: str | None, n: int) -> list[dict]:
    if path:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()][:n]
    from datasets import load_dataset

    rows = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(n))
    return [{"question": r["question"], "choices": r["choices"]["text"],
             "answer": r["choices"]["label"].index(r["answerKey"])} for r in rows]


def make_backend(name: str, model_dir: str, device: str):
    """Returns ids [S] -> logits [S, V]."""
    if name == "hf":
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float16, attn_implementation="eager").to(device).eval()
        return lambda ids: hf(ids[None], use_cache=False).logits[0]
    if name == "ref":
        from tinyinfer.models.qwen3_ref import Qwen3Ref

        return Qwen3Ref.from_pretrained(model_dir, device=device).forward
    from tinyinfer.engine import Engine

    return Engine.from_pretrained(model_dir, device=device).model.forward


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backends", nargs="+", default=["hf", "engine"], choices=["hf", "ref", "engine"],
                    help="the first one is the baseline the others are compared with")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text-file")
    ap.add_argument("--mc-file")
    ap.add_argument("--max-tokens", type=int, default=8192, help="tokens of text used for perplexity")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--mc-samples", type=int, default=100)
    ap.add_argument("--max-ppl-rel-diff", type=float, default=0.01)
    ap.add_argument("--max-acc-diff", type=float, default=0.02)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    text_ids = tok(load_text(args.text_file), add_special_tokens=False)["input_ids"][:args.max_tokens]

    def encode(s):
        return tok(s, add_special_tokens=False)["input_ids"]

    items = [(encode(f"Question: {r['question']}\nAnswer:"), [encode(" " + c) for c in r["choices"]], r["answer"])
             for r in load_mc(args.mc_file, args.mc_samples)]

    results = {}
    for name in args.backends:
        with torch.no_grad():
            fn = make_backend(name, args.model, args.device)
            results[name] = (perplexity(fn, text_ids, args.window, args.device),
                             mc_accuracy(fn, items, args.device))
        del fn  # one model on the GPU at a time
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"{name:7s} perplexity {results[name][0]:.4f} ({len(text_ids)} tokens)   "
              f"accuracy {results[name][1]:.3f} ({len(items)} questions)")

    base_ppl, base_acc = results[args.backends[0]]
    ok = all(abs(p - base_ppl) / base_ppl <= args.max_ppl_rel_diff and abs(a - base_acc) <= args.max_acc_diff
             for p, a in results.values())
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
