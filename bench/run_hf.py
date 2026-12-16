"""Baseline: Hugging Face eager, fp16.  python bench/run_hf.py --model models/Qwen3-1.7B"""
import common
import torch


def main():
    args = common.parse_args(__doc__, lambda ap: ap.add_argument("--device", default="cuda"))
    import transformers
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager").to(args.device).eval()
    model.generation_config.eos_token_id = None  # fixed output length, like the engine run
    model.generation_config.pad_token_id = 0

    @torch.no_grad()
    def generate(ids, n):
        x = torch.tensor([ids], device=args.device)
        out = model.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                             min_new_tokens=n, max_new_tokens=n)
        assert out.shape[1] - x.shape[1] == n
        out.cpu()  # waits for the GPU

    common.run(args, "hf", model.config.vocab_size, generate,
               {"transformers": transformers.__version__, "attention": "eager"})


if __name__ == "__main__":
    main()
