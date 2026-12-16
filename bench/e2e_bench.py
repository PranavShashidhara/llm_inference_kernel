"""tinyinfer end to end.  python bench/e2e_bench.py --model models/Qwen3-1.7B"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
import common  # noqa: E402
from tinyinfer.engine import Engine  # noqa: E402


def main():
    args = common.parse_args(__doc__, lambda ap: ap.add_argument("--device", default="cuda"))
    max_len = max(args.prompt_lens) + args.max_tokens
    engine = Engine.from_pretrained(args.model, device=args.device, max_len=max_len)
    common.run(args, "engine", engine.model.cfg.vocab_size,
               lambda ids, n: engine.generate(ids, max_new_tokens=n, ignore_eos=True))


if __name__ == "__main__":
    main()
