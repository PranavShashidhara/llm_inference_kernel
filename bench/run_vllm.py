"""Baseline: vLLM offline engine, fp16.  python bench/run_vllm.py --model models/Qwen3-1.7B

vLLM's support for Turing (compute capability 7.5) is partial. Pass whatever it needs through
--llm-arg key=value; every setting used is written into the result record.
"""
import json
import os

import common


def main():
    args = common.parse_args(__doc__, lambda ap: ap.add_argument(
        "--llm-arg", action="append", default=[], metavar="KEY=VALUE",
        help="extra vllm.LLM() argument, VALUE parsed as JSON when possible"))
    import vllm

    # prefix caching off: the same prompt is sent repeatedly
    settings = {"dtype": "float16", "enable_prefix_caching": False,
                "max_model_len": max(args.prompt_lens) + args.max_tokens}
    for item in args.llm_arg:
        key, value = item.split("=", 1)
        try:
            settings[key] = json.loads(value)
        except json.JSONDecodeError:
            settings[key] = value
    llm = vllm.LLM(model=args.model, **settings)
    with open(os.path.join(args.model, "config.json")) as f:
        vocab_size = json.load(f)["vocab_size"]

    def generate(ids, n):
        params = vllm.SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        assert len(out[0].outputs[0].token_ids) == n

    common.run(args, "vllm", vocab_size, generate, {"vllm": vllm.__version__, "llm_args": settings})


if __name__ == "__main__":
    main()
