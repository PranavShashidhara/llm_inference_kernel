"""Full model: custom kernels vs the PyTorch reference, layer by layer and in greedy generation.

    python tests/check_custom.py models/Qwen3-1.7B [--use rmsnorm,rope]
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
from tinyinfer.models.qwen3_custom import Qwen3Custom  # noqa: E402
from tinyinfer.models.qwen3_ref import Qwen3Ref  # noqa: E402
from tinyinfer.ops import TORCH_OPS, build_ops  # noqa: E402


def compare(ref: Qwen3Ref, custom: Qwen3Custom, input_ids: torch.Tensor,
            rel_tol: float = 1e-2) -> bool:
    """Run both models on input_ids and report the first layer whose output diverges.

    Uses relative L2 error ||a-b|| / ||b|| per layer instead of elementwise allclose: in fp16
    a 1-ulp flip on a large activation is normal and grows with depth, so an elementwise
    tolerance fails on noise. A real kernel bug shows up as a large error from the first
    layer that uses it. For a sharper test of one kernel, use tests/test_rmsnorm.py.
    """
    lr, hr = ref.forward(input_ids, return_hidden=True)
    lc, hc = custom.forward(input_ids, return_hidden=True)

    ok = True
    for i, (a, b) in enumerate(zip(hr["layers"], hc["layers"])):
        a, b = a.float(), b.float()
        rel = ((a - b).norm() / a.norm()).item()
        good = rel < rel_tol
        print(f"layer {i:2d}  max|diff|={(a - b).abs().max().item():.3e}  rel L2={rel:.3e}  "
              f"{'ok' if good else 'DIVERGED'}")
        if not good:
            print(f"first divergence at layer {i}: check the kernels used in that layer")
            ok = False
            break

    same_tokens = bool((lr.argmax(-1) == lc.argmax(-1)).all())
    print(f"logits max|diff|={(lr.float() - lc.float()).abs().max().item():.3e}, "
          f"argmax identical: {same_tokens}")
    return ok and same_tokens


@torch.no_grad()
def _decode_logits(model, ids: torch.Tensor, forced: list[int]) -> torch.Tensor:
    """Logits for the token after `ids + forced`, computed the way generation does: prefill `ids`,
    then feed `forced` one token at a time through the KV cache (so the decode kernels are used)."""
    cache: dict = {}
    logits = model.forward(ids, cache=cache)
    for t in forced:
        logits = model.forward(torch.tensor([t], device=ids.device), cache=cache)
    return logits[-1].float()


def explain_divergence(ref, custom, ids, want, got, tok, tie_margin: float) -> bool:
    """Feed both models the SAME tokens (the reference's) up to the first differing position and
    compare logits there. Returns True if the flip is a near tie (reference top-2 gap <= tie_margin)."""
    j = next(i for i, (a, b) in enumerate(zip(want, got)) if a != b)
    lr, lc = _decode_logits(ref, ids, want[:j]), _decode_logits(custom, ids, want[:j])
    top = lr.topk(2)
    gap = (top.values[0] - top.values[1]).item()
    print(f"  first divergence at generated token {j}: ref {tok.decode([want[j]])!r} vs custom {tok.decode([got[j]])!r}")
    print(f"  same inputs through the decode path: logits max|diff|={(lr - lc).abs().max().item():.3e}, "
          f"ref top-2 gap={gap:.3e} ({tok.decode([int(top.indices[0])])!r} vs {tok.decode([int(top.indices[1])])!r}), "
          f"custom picks {tok.decode([int(lc.argmax())])!r}")
    tie = gap <= tie_margin
    print(f"  -> {'near tie: fp16 noise flipped it' if tie else 'NOT a near tie: suspect a kernel in the decode path'}")
    return tie


def main():
    from transformers import AutoTokenizer  # tokenizer only

    ap = argparse.ArgumentParser(description="Compare custom-kernel Qwen3 against the PyTorch reference.")
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--use", default=None, help="comma-separated ops to take from kernels (default: all available)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=16, help="tokens for the generation check")
    ap.add_argument("--tie-margin", type=float, default=0.1,
                    help="a generation flip counts as fp16 noise if the reference's top-2 logit gap is below this")
    ap.add_argument("--gemm-variant", type=int, default=0, choices=[0, 1],
                    help="GEMM kernel: 0 = WMMA (default), 1 = ldmatrix + mma.sync (needs the gemm op from csrc/)")
    args = ap.parse_args()

    use = set(args.use.split(",")) if args.use else None
    print("op backends:")
    ops = build_ops(use)
    if args.gemm_variant and ops["gemm"] is not TORCH_OPS["gemm"]:
        base_gemm, variant = ops["gemm"], args.gemm_variant
        ops["gemm"] = lambda x, w: base_gemm(x, w, variant)
        print(f"gemm variant {variant}")

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ref = Qwen3Ref.from_pretrained(args.model_dir, device=args.device)
    custom = Qwen3Custom(ref.cfg, ref.w, ops)  # shares weights, no second copy on the GPU
    ids = torch.tensor(tok(args.prompt)["input_ids"], device=args.device)

    ok = compare(ref, custom, ids)

    # compare() is a single full-sequence pass. Generation also exercises gemv, kv_write
    # and argmax (greedy tokens can differ on a near tie in fp16).
    want = ref.generate(ids, max_new_tokens=args.max_new_tokens)
    got = custom.generate(ids, max_new_tokens=args.max_new_tokens)
    print(f"prompt: {args.prompt}")
    print(f"custom output: {tok.decode(got)}")
    print(f"greedy generation identical: {got == want}")
    if got != want:
        print(f"  ref    {want}\n  custom {got}")
        ok = ok and explain_divergence(ref, custom, ids, want, got, tok, args.tie_margin)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
