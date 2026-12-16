"""Engine tests on a tiny random Qwen3 with the PyTorch ops (no GPU, no downloads).

    pytest tests/test_engine.py
"""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
from tinyinfer.engine import Engine, read_eos_ids  # noqa: E402
from tinyinfer.models.qwen3_custom import Qwen3Custom  # noqa: E402
from tinyinfer.models.qwen3_ref import Qwen3Config, Qwen3Ref  # noqa: E402
from tinyinfer.ops import TORCH_OPS  # noqa: E402

PROMPT = [3, 14, 15, 9, 2, 6]


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, intermediate_size=64, rms_norm_eps=1e-6, rope_theta=1e4, vocab_size=64,
                      tie_word_embeddings=True, max_position_embeddings=128)
    w = {"model.embed_tokens.weight": torch.randn(64, 32), "model.norm.weight": torch.ones(32)}
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[p + name + ".weight"] = torch.ones(32)
        for name, shape in [("q_proj", (32, 32)), ("k_proj", (16, 32)), ("v_proj", (16, 32)), ("o_proj", (32, 32))]:
            w[p + f"self_attn.{name}.weight"] = torch.randn(shape) * 0.2
        w[p + "self_attn.q_norm.weight"] = w[p + "self_attn.k_norm.weight"] = torch.ones(8)
        for name, shape in [("gate_proj", (64, 32)), ("up_proj", (64, 32)), ("down_proj", (32, 64))]:
            w[p + f"mlp.{name}.weight"] = torch.randn(shape) * 0.2
    return Qwen3Ref(cfg, w), Qwen3Custom(cfg, w, dict(TORCH_OPS), max_len=32)


def test_matches_reference_generation(models):
    ref, custom = models
    r = Engine(custom).generate(PROMPT, max_new_tokens=12)
    assert r.tokens == ref.generate(torch.tensor(PROMPT), max_new_tokens=12)
    assert (r.prompt_tokens, r.finish_reason) == (len(PROMPT), "length")
    assert r.prefill_s > 0 and r.decode_tok_s > 0


def test_stops_at_eos_unless_ignored(models):
    _, custom = models
    free = Engine(custom).generate(PROMPT, max_new_tokens=8).tokens
    eos = free[2]
    stop = free.index(eos) + 1
    r = Engine(custom, {eos}).generate(PROMPT, max_new_tokens=8)
    assert (r.tokens, r.finish_reason) == (free[:stop], "eos")
    assert Engine(custom, {eos}).generate(PROMPT, max_new_tokens=8, ignore_eos=True).tokens == free


def test_streams_tokens(models):
    seen = []
    r = Engine(models[1]).generate(PROMPT, max_new_tokens=4, on_token=seen.append)
    assert seen == r.tokens


def test_cache_capacity(models):
    _, custom = models
    engine = Engine(custom)
    assert len(engine.generate(PROMPT, max_new_tokens=32 - len(PROMPT) + 1).tokens) == 27  # exactly full
    with pytest.raises(ValueError):
        engine.generate(PROMPT, max_new_tokens=32 - len(PROMPT) + 2)
    with pytest.raises(ValueError):
        engine.generate([], max_new_tokens=1)


def test_last_only_matches_full_logits(models):
    ref, _ = models
    ids = torch.tensor(PROMPT)
    torch.testing.assert_close(ref.forward(ids, last_only=True), ref.forward(ids)[-1:])


def test_read_eos_ids(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [2, 3]}))
    assert read_eos_ids(str(tmp_path)) == {1, 2, 3}
