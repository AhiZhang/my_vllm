"""沿用 mine/decoder_only.py 类划分的真实 Qwen3 教学版，原文件保持不变。

本版每步完整重算，便于先理解接入权重所需的结构变化。
配置、RMSNorm、RoPE、attention、MLP、权重加载和采样均在本文件实现。
不依赖其他项目 Python 文件；Transformers 只用于官方 tokenizer，不调用 HF 模型 forward。

WSL（在 my_vllm 目录下）：
    python reference/decoder_only_qwen3.py --text "请只用一句话回答：法国的首都是哪里？"
    python reference/decoder_only_qwen3.py --text "The capital of France is" --raw --trace
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen3-0.6B"


def trace_tensor(name: str, tensor: torch.Tensor, enabled: bool) -> None:
    if enabled:
        print(f"  {name:<34} {tuple(tensor.shape)} {tensor.dtype}")


@dataclass
class ModelConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    bos_token_id: int = 151643
    eos_token_id: int = 151645

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.hidden_size, self.intermediate_size,
                 self.num_hidden_layers, self.num_attention_heads,
                 self.num_key_value_heads, self.head_dim, self.max_position_embeddings)
        if any(size <= 0 for size in sizes):
            raise ValueError("模型维度、层数、词表和上下文长度必须为正数")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Q head 数须能被 KV head 数整除，head_dim 须为偶数")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta 必须为有限正数")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps 必须为有限正数")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout 必须在 [0, 1) 内")

    @classmethod
    def from_dict(cls, values: dict) -> ModelConfig:
        if values.get("model_type", "qwen3") != "qwen3" or values.get("hidden_act", "silu") != "silu":
            raise ValueError("本实现只支持使用 SiLU 的 dense Qwen3")
        if values.get("rope_scaling") is not None or values.get("use_sliding_window", False):
            raise ValueError("本版只实现默认 RoPE 和完整因果注意力")
        if any(kind != "full_attention" for kind in values.get("layer_types", [])):
            raise ValueError("暂不支持滑窗或混合 attention 层")
        names = {field.name for field in fields(cls)}
        return cls(**{name: value for name, value in values.items() if name in names})


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Qwen3 RoPE 旋转前后两半维度；频率和三角函数保持 FP32。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head_dim, self.theta = config.head_dim, config.rope_theta
        self.register_buffer("inv_freq", torch.empty(config.head_dim // 2), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        indices = torch.arange(0, self.head_dim, 2, device=self.inv_freq.device, dtype=torch.float32)
        self.inv_freq = 1.0 / (self.theta ** (indices / self.head_dim))

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=positions.device.type, enabled=False):
            frequencies = (self.inv_freq[None, :, None].float()
                           @ positions[:, None, :].float()).transpose(1, 2)
            angles = torch.cat((frequencies, frequencies), dim=-1)
            return angles.cos().to(dtype)[:, None], angles.sin().to(dtype)[:, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Tokenizer:
    """使用 checkpoint 自带词表和聊天模板，不手动追加旧字节词表的 BOS。"""

    def __init__(self, model_dir: str | Path):
        from transformers import AutoTokenizer

        self.backend = AutoTokenizer.from_pretrained(
            Path(model_dir), local_files_only=True, trust_remote_code=False)

    def encode(self, text: str, *, raw: bool = False, thinking: bool = False) -> list[int]:
        if raw:
            ids = self.backend.encode(text, add_special_tokens=False)
        else:
            ids = self.backend.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=True,
                add_generation_prompt=True, enable_thinking=thinking)
        if not ids:
            raise ValueError("raw 模式的输入文本不能为空")
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return self.backend.decode(token_ids, skip_special_tokens=True)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        # Qwen3-0.6B: hidden=1024, Q=16*128=2048, K/V=8*128=1024。
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.out_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                future_mask: torch.Tensor, trace: bool = False) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, length, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # 先 Q/K RMSNorm，再旋转；不旋转 V。
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        for name, tensor in (("Q after norm / RoPE", q), ("K after norm / RoPE", k), ("V", v)):
            trace_tensor(name, tensor, trace)
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(future_mask, torch.finfo(scores.dtype).min)
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        context = (probabilities @ v).transpose(1, 2).contiguous()
        context = context.reshape(batch, length, self.num_heads * self.head_dim)
        output = self.out_proj(context)
        trace_tensor("attention output", output, trace)
        return output


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, trace: bool = False) -> torch.Tensor:
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        trace_tensor("SwiGLU hidden", x, trace)
        return self.down_proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, future_mask, trace=False):
        # 原基础版的 Pre-RMSNorm + 两条残差结构可以保留。
        x = x + self.attention(self.attention_norm(x), cos, sin, future_mask, trace)
        x = x + self.mlp(self.mlp_norm(x), trace)
        return x


def checkpoint_name_to_local(name: str) -> str:
    """官方参数路径 -> 当前学习版路径；只重命名，不变换权重数值。"""
    return (name.replace("model.embed_tokens.", "token_embedding.")
            .replace("model.layers.", "blocks.")
            .replace(".self_attn.", ".attention.")
            .replace(".o_proj.", ".out_proj.")
            .replace(".input_layernorm.", ".attention_norm.")
            .replace(".post_attention_layernorm.", ".mlp_norm.")
            .replace("model.norm.", "final_norm."))


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        # 移除可学习的位置 embedding，RoPE 作用在每层 Q/K 上。
        self.rotary_emb = RotaryEmbedding(config)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_hidden_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @classmethod
    @torch.no_grad()
    def from_pretrained(cls, model_dir: str | Path, device: str | torch.device = "cpu",
                        dtype: torch.dtype = torch.float32) -> DecoderOnlyTransformer:
        """直接读取官方 safetensors，映射到本类参数并严格检查，不构建其他模型。"""
        from safetensors import safe_open

        model_dir = Path(model_dir).expanduser().resolve()
        config = ModelConfig.from_dict(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            names = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
        else:
            names = ["model.safetensors"]
        if any(Path(name).name != name for name in names):
            raise ValueError("权重分片必须位于模型目录中")
        with torch.device("meta"):
            model = cls(config).to(dtype=dtype)
        model.to_empty(device=torch.device(device))
        # to_empty 可能打破参数对象共享，需要重新绑定，并重建非持久的 RoPE buffer。
        if config.tie_word_embeddings:
            model.lm_head.weight = model.token_embedding.weight
        model.rotary_emb.reset_parameters()
        parameters = dict(model.named_parameters(remove_duplicate=False))
        found = {}
        for filename in names:
            path = model_dir / filename
            with safe_open(str(path), framework="pt", device="cpu") as weights:
                for checkpoint_name in weights.keys():
                    name = checkpoint_name_to_local(checkpoint_name)
                    if name not in parameters or name in found:
                        raise ValueError(f"未知或重复的权重参数：{checkpoint_name}")
                    tensor = weights.get_tensor(checkpoint_name)
                    if tensor.shape != parameters[name].shape or not tensor.is_floating_point():
                        raise ValueError(f"权重形状或类型不匹配：{checkpoint_name}")
                    found[name] = (path, checkpoint_name)
                    if not (config.tie_word_embeddings and name == "lm_head.weight"):
                        parameters[name].copy_(tensor)
        optional = {"lm_head.weight"} if config.tie_word_embeddings else set()
        missing = set(parameters) - set(found) - optional
        if missing:
            raise ValueError(f"缺失权重：{sorted(missing)}")
        if config.tie_word_embeddings and "lm_head.weight" in found:
            head_path, head_name = found["lm_head.weight"]
            embed_path, embed_name = found["token_embedding.weight"]
            with safe_open(str(head_path), framework="pt", device="cpu") as head_file:
                with safe_open(str(embed_path), framework="pt", device="cpu") as embed_file:
                    head, embed = head_file.get_tensor(head_name), embed_file.get_tensor(embed_name)
                    for start in range(0, config.vocab_size, 4096):
                        if not torch.equal(head[start:start + 4096], embed[start:start + 4096]):
                            raise ValueError("共享的 LM head 与 token embedding 权重不一致")
        return model.eval()

    def forward(self, input_ids: torch.Tensor, trace: bool = False,
                logits_to_keep: int = 0) -> torch.Tensor:
        """输入无 padding 的 [B,T]；默认返回全部位置 [B,T,V]。"""
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or min(input_ids.shape) < 1:
            raise ValueError("input_ids 必须为非空 [B,T] torch.long 张量")
        if input_ids.size(1) > self.config.max_position_embeddings or logits_to_keep < 0:
            raise ValueError("输入长度超出上下文范围或 logits_to_keep 无效")
        x = self.token_embedding(input_ids)
        trace_tensor("token embeddings", x, trace)
        positions = torch.arange(input_ids.size(1), device=input_ids.device)[None]
        cos, sin = self.rotary_emb(positions, x.dtype)
        future_mask = torch.ones(input_ids.size(1), input_ids.size(1),
                                 dtype=torch.bool, device=input_ids.device).triu(1)
        for index, block in enumerate(self.blocks):
            # 28 层同结构；trace 展示首层，避免重复输出。
            x = block(x, cos, sin, future_mask, trace and index == 0)
        x = self.final_norm(x)
        logits = self.lm_head(x[:, -logits_to_keep:])
        trace_tensor("logits", logits, trace)
        return logits


def sample_next_token(logits: torch.Tensor, temperature: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须为有限非负数")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    scores = logits.float()
    limits = torch.finfo(torch.float32)
    if not limits.tiny <= temperature <= limits.max:
        scores = scores.double()
    scores = scores - scores.amax(dim=-1, keepdim=True)
    return torch.multinomial((scores / temperature).softmax(-1), 1, generator=generator)


def load_eos_ids(model_dir: str | Path, config: ModelConfig) -> list[int]:
    path = Path(model_dir) / "generation_config.json"
    values = (json.loads(path.read_text(encoding="utf-8")).get("eos_token_id", config.eos_token_id)
              if path.is_file() else config.eos_token_id)
    values = [values] if isinstance(values, int) else values
    if not isinstance(values, list) or not values or any(
            not isinstance(value, int) or not 0 <= value < config.vocab_size for value in values):
        raise ValueError("无效的 EOS token IDs")
    return values


@torch.inference_mode()
def generate(model: DecoderOnlyTransformer, input_ids: torch.Tensor,
             max_new_tokens: int = 64, eos_token_ids: list[int] | None = None,
             temperature: float = 0.0, seed: int | None = None, trace: bool = False) -> torch.Tensor:
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.dtype != torch.long:
        raise ValueError("generate 只支持无 padding 的单请求 [1,T] torch.long 输入")
    if not 1 <= input_ids.size(1) <= model.config.max_position_embeddings or max_new_tokens < 0:
        raise ValueError("输入长度或 max_new_tokens 无效")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须为有限非负数")
    eos = set(eos_token_ids if eos_token_ids is not None else [model.config.eos_token_id])
    rng = torch.Generator(device=input_ids.device).manual_seed(seed) if seed is not None else None
    was_training = model.training
    model.eval()
    output = input_ids.clone()
    try:
        for step in range(max_new_tokens):
            if output.size(1) >= model.config.max_position_embeddings:
                break
            logits = model(output, trace=trace and step == 0, logits_to_keep=1)
            token = sample_next_token(logits[:, -1], temperature, rng)
            if trace:
                print(f"step={step + 1} input_tokens={output.size(1)} next_id={token.item()}")
            output = torch.cat((output, token), dim=1)
            if token.item() in eos:
                break
        return output
    finally:
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--text", "--prompt", default="请只用一句话回答：法国的首都是哪里？")
    parser.add_argument("--max_new_tokens", "--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--raw", action="store_true", help="直接补全文本，不套官方聊天模板")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--temperature", "--t", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("生成长度须非负，温度须为有限非负数")
    args.model = args.model.expanduser().resolve()
    if not (args.model / "config.json").is_file():
        parser.error("本地模型不存在；请用 --model 指定含 config.json 和 safetensors 权重的目录")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = "cuda" if device == "gpu" else device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请使用 --device cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    torch.set_num_threads(2)
    tokenizer = Tokenizer(args.model)
    token_ids = tokenizer.encode(args.text, raw=args.raw, thinking=args.thinking)
    model = DecoderOnlyTransformer.from_pretrained(args.model, device, dtype)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    output = generate(model, input_ids, args.max_new_tokens,
                      load_eos_ids(args.model, model.config), args.temperature, args.seed, args.trace)
    new_tokens = output[0, input_ids.size(1):].tolist()
    print(f"Model: {args.model}; device: {device}; dtype: {dtype}")
    print(f"Prompt tokens: {len(token_ids)}; new tokens: {len(new_tokens)}")
    print(tokenizer.decode(new_tokens))


if __name__ == "__main__":
    main()
