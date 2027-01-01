"""Qwen3 dense 模型的精简手写实现：GQA、Q/K RMSNorm、RoPE、SwiGLU 和 KV cache。

配置、tokenizer 和生成配置直接用 Transformers；模型前向、权重加载和生成循环手写。

在 my_vllm 目录下：
    python reference/qwen3_clean.py --prompt "法国的首都是哪里？"
    python reference/qwen3_clean.py --raw --prompt "The capital of France is"
    python reference/qwen3_clean.py --verify
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen3-0.6B"
KVCache = list[tuple[torch.Tensor, torch.Tensor] | None]  # 每层 (k, v)：[B, kv_heads, S, head_dim]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rope(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim)
    freqs = positions.float()[:, None] * inv_freq[None, :]  # [T, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # 前后两半共享同一组频率
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim  # 0.6B 为 128，不等于 hidden_size / num_heads
        q_dim = config.num_attention_heads * self.head_dim
        kv_dim = config.num_key_value_heads * self.head_dim
        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, q_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.o_proj = nn.Linear(q_dim, config.hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x, cos, sin, mask, past):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, -1, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), (k, v)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, mask, past):
        h, kv = self.self_attn(self.input_layernorm(x), cos, sin, mask, past)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # 子模块名与 checkpoint 一致（model.layers.0.self_attn.q_proj.weight ...），才能直接 load_state_dict。
        self.model = nn.ModuleDict({
            "embed_tokens": nn.Embedding(config.vocab_size, config.hidden_size),
            "layers": nn.ModuleList(DecoderLayer(config) for _ in range(config.num_hidden_layers)),
            "norm": RMSNorm(config.hidden_size, config.rms_norm_eps),
        })
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """返回 [B, T, vocab] logits；传入 cache 时原地更新每层的 (k, v)。"""
        T = input_ids.size(1)
        start = cache[0][0].size(2) if cache and cache[0] is not None else 0
        positions = torch.arange(start, start + T, device=input_ids.device)
        x = self.model.embed_tokens(input_ids)
        cos, sin = rope(positions, self.config.head_dim, self.config.rope_theta, x.dtype)
        # 第 i 个新 token 能看到历史 start 个 token 和自身之前的新 token。
        mask = torch.ones(T, start + T, dtype=torch.bool, device=x.device).tril(start)
        for i, layer in enumerate(self.model.layers):
            x, kv = layer(x, cos, sin, mask, cache[i] if cache is not None else None)
            if cache is not None:
                cache[i] = kv
        return self.lm_head(self.model.norm(x))


def load_model(path: Path, device: torch.device, dtype: torch.dtype) -> Qwen3ForCausalLM:
    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):  # 只建结构不分配内存，省掉一次随机初始化
        model = Qwen3ForCausalLM(config)
    state = {k: v.to(dtype) for k, v in load_file(path / "model.safetensors", device=str(device)).items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    return model.eval()


def encode(tokenizer, prompt: str, chat: bool) -> torch.Tensor:
    if chat:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    return tokenizer(prompt, return_tensors="pt").input_ids


@torch.inference_mode()
def generate(model, input_ids, max_new_tokens: int, eos_ids: list[int], temperature: float = 0.0) -> list[int]:
    cache: KVCache = [None] * model.config.num_hidden_layers
    tokens, step_input = [], input_ids  # 第一步 prefill 整个 prompt，之后每步只送 1 个新 token
    for _ in range(max_new_tokens):
        logits = model(step_input, cache)[:, -1].float()
        if temperature > 0:
            next_id = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
        else:
            next_id = logits.argmax(-1, keepdim=True)
        tokens.append(next_id.item())
        if tokens[-1] in eos_ids:
            break
        step_input = next_id
    return tokens


@torch.inference_mode()
def verify(model, tokenizer, path: Path, eos_ids: list[int]) -> None:
    from transformers import AutoModelForCausalLM

    device = model.lm_head.weight.device
    ref = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager")
    ref = ref.to(device).eval()
    for prompt, chat in [("The capital of France is", False), ("请只用一句话回答：法国的首都是哪里？", True)]:
        ids = encode(tokenizer, prompt, chat).to(device)
        full = model(ids)
        torch.testing.assert_close(full, ref(ids).logits, atol=2e-4, rtol=2e-4)

        cache: KVCache = [None] * model.config.num_hidden_layers
        model(ids[:, :-1], cache)
        torch.testing.assert_close(model(ids[:, -1:], cache), full[:, -1:], atol=2e-4, rtol=2e-4)

        ours = generate(model, ids, 32, eos_ids)
        theirs = ref.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, eos_token_id=eos_ids,
            do_sample=False, temperature=None, top_p=None, top_k=None,
        )[0, ids.size(1):].tolist()
        assert ours == theirs, (ours, theirs)
        print(f"PASS {prompt!r} -> {tokenizer.decode(ours, skip_special_tokens=True)!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--prompt", default="请用一句话介绍自己。")
    parser.add_argument("--raw", action="store_true", help="直接续写，不套聊天模板")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 为 greedy")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--verify", action="store_true", help="FP32 下与 HF 实现逐 logits 对齐")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.verify else getattr(torch, args.dtype)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos_ids = GenerationConfig.from_pretrained(args.model).eos_token_id
    model = load_model(args.model, device, dtype)

    if args.verify:
        verify(model, tokenizer, args.model, eos_ids)
        return
    ids = encode(tokenizer, args.prompt, chat=not args.raw).to(device)
    tokens = generate(model, ids, args.max_new_tokens, eos_ids, args.temperature)
    print(tokenizer.decode(tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
