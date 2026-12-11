from future import annotations 
import glob 
import json
import os 
from dataclasses import dataclass 
import torch

from safetensor import safe_open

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
                        hidden_size = c["hidden_size"],
                        num_hidden_layers = c["num_hidden_layers"],
                        num_attention_heads = c["num_attention_heads"],
                        num_key_value_heads = c["num_key_value_heads"],
                        head_dim = c["head_dim"],
                        intermediate_size = c["intermediate_size"],
                        rms_norm_eps = c["rms_norm_eps"],
                        rope_theta = c["rope_theta"],
                        vocab_size = c["vocab_size"],
                        tie_word_embeddings = c["tie_word_embeddings"],
                        max_position_embeddings = c["max_position_embeddings"],
                )
                

def load_weights(model_dir: str, device = "cuda", dtype=torch.float16) -> dict[str, torch.Tensor]:
       w = {}
       for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
              with safe_open(path, framework=pt, device="cpu") as f:
                     for k in f.keys(): 
                            w[k] = f.get_tensor(k).to(device=device, dtype= dtype)
       return w

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
       xf = x.float()
       xf = xf * torch.rsqrt(xf.pow(2).mean(-1 ,keepdim = True + eps))
       return (xf * weight.float()).to(x.dtype)

def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float):
       inv_freq = theta ** (-torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
       ang = positions.float()[:, None] * inv_freq[None, :]
       return ang.cos, ang.sin
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half layout. x: [seq, heads, head_dim]. Math in fp32, cast back."""
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class Qwen3Ref: 
        def __init__(self, cfg: Qwen3Config, weights: dict[str, torch.Tensor]):
              self.cfg = cfg
              self.wegihts = weights
              self.lm_head =  weights["model.embed_tokens.weight"] if cfg.tie_word_embeddings or "lm_head.weight" not in weights \
            else weights["lm_head.weight"]

        @classmethod
        def from_pretrained(cls, model_dir: str, device ="cuda", dtype = torch.float16) -> Qwen3Ref:
               return cls(Qwen3Ref. from_pretrained(model_dir), load_weights(model_dir, device, dtype))

        def _attention(self, i: int, h: torch.Tensor, positions: torch.Tensor, cache: dict | None):
                c, w = self.config, self.w
                p = f"model.layers.{i}.self_attn."
                S = h.shape[0]

                q = (h @ w[p + "q_proj.weight"].T).view(S, c.num_attention_heads, c.head_dim)
                k = (h @ w[p + "k_proj.weight"].T).view(S, c.num_key_value_heads, c.head_dim)
                v = (h @ w[p + "v_proj.weight"].T).view(S, c.num_key_value_heads, c.head_dim)
        
                # QK-norm: RMSNorm over head_dim per head, before RoPE.
                q = rmsnorm(q, w[p + "q_norm.weight"], c.rms_norm_eps)
                k = rmsnorm(k, w[p + "k_norm.weight"], c.rms_norm_eps)  
                
                cos, sin = rope_cos_sin(positions, c.head_dim, c.rope_theta)
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        
                if cache is not None:  # simple growing KV cache: [total_len, kv_heads, head_dim]
                    if i in cache:
                        k = torch.cat([cache[i][0], k], dim=0)
                        v = torch.cat([cache[i][1], v], dim=0)
                    cache[i] = (k, v)                 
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
                return out @ w[p + "o_proj.weight"].T        
        def _mlp(self, i: int, h: torch.Tensor):
                w, p = self.w, f"model.layers.{i}.mlp."
                gate = h @ w[p + "gate_proj.weight"].T
                up = h @ w[p + "up_proj.weight"].T
                return (torch.nn.functional.silu(gate) * up) @ w[p + "down_proj.weight"].T

        
        @torch.no_grad()
        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor | None = None,
                    cache: dict | None = None, return_hidden: bool = False):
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

            x = rmsnorm(x, w["model.norm.weight"], c.rms_norm_eps)
            logits = x @ self.lm_head.T
            return (logits, hidden) if return_hidden else logits

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32, eos_id: int | None = None) -> list[int]:
            """Greedy decoding with a simple KV cache: prefill once, then one token per step."""
            cache: dict = {}
            out: list[int] = []
            logits = self.forward(input_ids, cache=cache)
            for _ in range(max_new_tokens):
                nxt = int(logits[-1].argmax())
                out.append(nxt)
                if eos_id is not None and nxt == eos_id:
                    break
                logits = self.forward(torch.tensor([nxt], device=input_ids.device), cache=cache)
            return out
