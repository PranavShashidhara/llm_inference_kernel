"""M0: the pure-PyTorch reference (qwen3_ref) vs the Hugging Face implementation, plus the fp16 range check.

Run from the project root or python/:
    PYTHONPATH=python python tests/test_hf_parity.py models/Qwen3-1.7B

What it checks, per prompt:
  1. Logits at every position: relative L2 error and max|diff| vs HF.
  2. Top-1 agreement. A position only counts as a mismatch when HF's top-2 logit gap is larger than
     --tie-margin; flips inside a near tie are fp16 noise, not bugs.
  3. Per-layer hidden states vs HF (HF's last hidden state is post-final-norm, so we compare that
     one after applying the final norm).
  4. Greedy generation: first divergence index and the top-2 gap there.
  5. fp16 range: max |x| of the residual stream after every layer vs fp16 max (65504).
HF is loaded in fp16 with eager attention so it is as close as possible to the reference's math.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
from tinyinfer.models.qwen3_ref import Qwen3Ref, rmsnorm  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Explain GPUs in one sentence.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In 1969, humans first landed on the Moon. The mission was called Apollo 11, and its crew consisted of",
]
FP16_MAX = 65504.0


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--tie-margin", type=float, default=0.1,
                    help="HF top-2 logit gap below which a top-1 flip is treated as a tie")
    ap.add_argument("--logit-rel-l2", type=float, default=2e-2, help="fail threshold on logits relative L2")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    hf = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.float16, attn_implementation="eager").to(args.device).eval()
    ref = Qwen3Ref.from_pretrained(args.model_dir, device=args.device)
    L = ref.cfg.num_hidden_layers

    ok = True
    worst_absmax = torch.zeros(L)
    for prompt in PROMPTS:
        ids = torch.tensor(tok(prompt)["input_ids"], device=args.device)
        with torch.no_grad():
            hf_out = hf(ids[None], output_hidden_states=True)
        hf_logits = hf_out.logits[0]
        my_logits, hidden = ref.forward(ids, return_hidden=True)

        # 1. logits
        r = rel_l2(my_logits, hf_logits)
        d = (my_logits.float() - hf_logits.float()).abs().max().item()

        # 2. top-1 agreement outside ties
        top2 = hf_logits.float().topk(2, dim=-1).values
        gap = top2[:, 0] - top2[:, 1]
        flips = (my_logits.argmax(-1) != hf_logits.argmax(-1))
        bad = flips & (gap > args.tie_margin)
        n_bad = int(bad.sum())

        # 3. hidden states: HF hidden_states[i+1] is layer i's output, except the last (post-norm)
        worst_h = 0.0
        for i in range(L):
            mine = hidden["layers"][i]
            if i == L - 1:
                mine = rmsnorm(mine, ref.w["model.norm.weight"], ref.cfg.rms_norm_eps)
            worst_h = max(worst_h, rel_l2(mine, hf_out.hidden_states[i + 1][0]))

        # 4. greedy generation (HF's own generate, same prompt)
        with torch.no_grad():
            hf_gen = hf.generate(ids[None], max_new_tokens=args.gen_tokens, do_sample=False)[0, ids.numel():].tolist()
        my_gen = ref.generate(ids, max_new_tokens=args.gen_tokens)
        div = next((j for j, (a, b) in enumerate(zip(my_gen, hf_gen)) if a != b), None)

        # 5. range
        worst_absmax = torch.maximum(worst_absmax, torch.tensor(hidden["absmax"]))

        passed = r < args.logit_rel_l2 and n_bad == 0
        ok = ok and passed
        print(f"{prompt[:40]!r:44s} logits relL2={r:.2e} max|diff|={d:.2e}  "
              f"top1 flips={int(flips.sum())} (outside tie: {n_bad})  worst layer relL2={worst_h:.2e}  "
              f"gen {'identical' if div is None else f'diverges at token {div}'}  {'ok' if passed else 'FAIL'}")
        if div is not None:
            print(f"    ref {my_gen[div:div + 4]}  hf {hf_gen[div:div + 4]}  (generation flips are informational, not a failure)")

    peak, layer = worst_absmax.max().item(), int(worst_absmax.argmax())
    print(f"\nfp16 range: peak |x| = {peak:.1f} at layer {layer}  ({100 * peak / FP16_MAX:.1f}% of {FP16_MAX:.0f})")
    top = worst_absmax.topk(min(5, L))
    print("  largest layers:", ", ".join(f"L{int(i)}={v:.0f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
    if peak > 0.5 * FP16_MAX:
        print("  WARNING: within 2x of fp16 overflow; long prompts may produce inf/nan")
        ok = False
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
