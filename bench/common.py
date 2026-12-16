"""Shared workload, timing method and result record, so every backend is measured the same way.

For each prompt length: fixed random token ids, greedy, EOS ignored.
  ttft   = time to generate exactly 1 token
  decode = (time to generate N tokens - ttft) / (N - 1)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import statistics
import subprocess
import sys
import time


def parse_args(description: str, extra=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", required=True, help="local model directory")
    ap.add_argument("--prompt-lens", type=int, nargs="+", default=[32, 512, 2048])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="bench/results.jsonl", help="one JSON line is appended per prompt length")
    if extra:
        extra(ap)
    args = ap.parse_args()
    if args.max_tokens < 2:
        ap.error("--max-tokens must be at least 2 to measure decode")
    return args


def _cmd(*argv: str) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict:
    import torch

    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "gpu_driver": _cmd("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "commit": _cmd("git", "-C", os.path.dirname(os.path.abspath(__file__)), "describe", "--always", "--dirty"),
        "command": " ".join(sys.argv),
    }


def run(args: argparse.Namespace, backend: str, vocab_size: int, generate, extra: dict | None = None) -> None:
    """generate(ids, n) must produce exactly n greedy tokens and return only once they exist."""
    env = environment()
    for plen in args.prompt_lens:
        rng = random.Random(plen)
        ids = [rng.randrange(min(1000, vocab_size // 2), min(vocab_size, 100000)) for _ in range(plen)]

        def timed(n: int) -> float:
            t0 = time.perf_counter()
            generate(ids, n)
            return time.perf_counter() - t0

        timed(1), timed(args.max_tokens)  # warmup: JIT, allocator, graph capture
        ttft = statistics.median(timed(1) for _ in range(args.runs))
        total = statistics.median(timed(args.max_tokens) for _ in range(args.runs))
        row = {"backend": backend, "prompt_len": plen, "max_tokens": args.max_tokens, "batch": 1,
               "ttft_ms": ttft * 1e3, "decode_tok_s": (args.max_tokens - 1) / (total - ttft),
               "runs": args.runs, **(extra or {}), **env}
        print(f"{backend:7s} prompt={plen:5d}  ttft {row['ttft_ms']:8.1f} ms   decode {row['decode_tok_s']:7.1f} tok/s")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
