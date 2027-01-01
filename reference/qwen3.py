"""独立手写 Qwen3 推理：GQA、Q/K RMSNorm、RoPE、SwiGLU、权重加载和 KV cache。

不导入其他学习模型，也不调用 Hugging Face 的模型 forward / generate。
Transformers 仅用于官方 tokenizer，以及 verify 子命令中的参考模型。
支持默认 RoPE 的 dense Qwen3；暂不支持 padding、滑窗、量化和多卡。

在 my_vllm 目录下：
    python reference/qwen3.py download
    python reference/qwen3.py verify
    python reference/qwen3.py generate --prompt "请用一句话介绍自己。"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen3-0.6B"
KVCache = tuple[torch.Tensor, torch.Tensor]  # [B, num_kv_heads, cached_tokens, head_dim]


def trace_tensor(name: str, tensor: torch.Tensor, enabled: bool) -> None:
    if enabled:
        print(f"  {name:<34} {tuple(tensor.shape)} {tensor.dtype}")


@dataclass
class Qwen3Config:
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
            raise ValueError("模型维度、层数、词表和上下文长度必须为正数。")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Q head 数须能被 KV head 数整除，RoPE head_dim 须为偶数。")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_theta 和 rms_norm_eps 必须为有效正数。")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout 必须在 [0, 1) 内。")

    @classmethod
    def from_dict(cls, values: dict) -> Qwen3Config:
        if values.get("model_type", "qwen3") != "qwen3":
            raise ValueError("本实现只支持 dense Qwen3。")
        if values.get("hidden_act", "silu") != "silu":
            raise ValueError("本实现的 SwiGLU 使用 SiLU。")
        if values.get("rope_scaling") is not None or values.get("use_sliding_window", False):
            raise ValueError("本版只实现默认 RoPE 和完整因果注意力。")
        if any(kind != "full_attention" for kind in values.get("layer_types", [])):
            raise ValueError("暂不支持滑窗或混合 attention 层。")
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
    """旋转维度的前后两半；不是将相邻的偶数/奇数维互相旋转。"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.head_dim, self.theta = config.head_dim, config.rope_theta
        self.register_buffer("inv_freq", torch.empty(config.head_dim // 2), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        indices = torch.arange(0, self.head_dim, 2, device=self.inv_freq.device, dtype=torch.float32)
        self.inv_freq = 1.0 / (self.theta ** (indices / self.head_dim))

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [1,T]；频率和三角函数用 FP32 计算，再转换到模型精度。
        with torch.autocast(device_type=positions.device.type, enabled=False):
            frequencies = (self.inv_freq[None, :, None].float()
                           @ positions[:, None, :].float()).transpose(1, 2)
            angles = torch.cat((frequencies, frequencies), dim=-1)
            return angles.cos().to(dtype)[:, None], angles.sin().to(dtype)[:, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim  # 0.6B 是 128，不是 hidden_size / num_heads。
        self.groups = self.num_heads // self.num_kv_heads
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                blocked: torch.Tensor, past: KVCache | None, use_cache: bool,
                trace: bool = False) -> tuple[torch.Tensor, KVCache | None]:
        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, length, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        if past is not None:
            if past[0].dtype != k.dtype or past[1].dtype != v.dtype:
                raise ValueError("历史缓存与本次计算精度不同，请重建缓存。")
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        # 缓存只存 8 个 KV heads；为显式计算 GQA，临时扩展为 16 个 heads。
        present = (k, v) if use_cache else None
        trace_tensor("Q after Q-norm / RoPE", q, trace)
        trace_tensor("K after K-norm / RoPE + cache", k, trace)
        trace_tensor("V + cache", v, trace)
        repeated_k = k.repeat_interleave(self.groups, dim=1)
        repeated_v = v.repeat_interleave(self.groups, dim=1)
        scores = (q @ repeated_k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)
        context = (probabilities @ repeated_v).transpose(1, 2).contiguous()
        output = self.o_proj(context.reshape(batch, length, self.num_heads * self.head_dim))
        trace_tensor("attention output", output, trace)
        return output, present


class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, cos, sin, blocked, past, use_cache, trace=False):
        attended, present = self.self_attn(self.input_layernorm(x), cos, sin, blocked, past, use_cache, trace)
        x = x + attended
        x = x + self.mlp(self.post_attention_layernorm(x))
        trace_tensor("layer output after SwiGLU + residual", x, trace)
        return x, present


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)

    def forward(self, ids, positions, blocked, past, use_cache, trace=False):
        hidden = self.embed_tokens(ids)  # 没有可学习 position embedding，也不缩放 token embedding。
        trace_tensor("token embedding", hidden, trace)
        cos, sin = self.rotary_emb(positions, hidden.dtype)
        present = []
        for index, layer in enumerate(self.layers):
            hidden, layer_cache = layer(hidden, cos, sin, blocked,
                                        past[index] if past is not None else None,
                                        use_cache, trace and index == 0)
            if use_cache:
                present.append(layer_cache)
        return self.norm(hidden), present


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.tie_weights()

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, *, past_key_values: list[KVCache] | None = None,
                use_cache: bool = False, logits_to_keep: int = 0, trace: bool = False
                ) -> torch.Tensor | tuple[torch.Tensor, list[KVCache]]:
        """默认返回 [B,T,V]；缓存模式返回 (logits, 每层旋转后的 K / 原始 V)。

        只接受无 padding 的等长序列。复用缓存时只传尚未处理的新 token；
        一个 cache 只属于同一批请求，换提示、权重或设备后应从 None 开始。
        """
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or min(input_ids.shape) < 1:
            raise ValueError("input_ids 必须是非空 [B,T] torch.long 张量。")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep 必须非负；0 表示所有位置。")
        if past_key_values is not None and not use_cache:
            raise ValueError("提供历史 KV 时必须启用 use_cache。")
        if use_cache and self.training:
            raise ValueError("KV cache 用于推理，请先 model.eval()。")
        past_length = 0
        if past_key_values is not None:
            if len(past_key_values) != self.config.num_hidden_layers:
                raise ValueError("缓存层数不匹配。")
            for index, (key, value) in enumerate(past_key_values):
                if key.ndim != 4:
                    raise ValueError("每层缓存必须是四维 K/V。")
                if index == 0:
                    past_length = key.size(2)
                expected = (input_ids.size(0), self.config.num_key_value_heads,
                            past_length, self.config.head_dim)
                if key.shape != expected or value.shape != expected:
                    raise ValueError("缓存 batch、KV heads、长度或 head_dim 不匹配。")
                if key.device != input_ids.device or value.device != input_ids.device:
                    raise ValueError("缓存与输入设备不同。")
        total_length = past_length + input_ids.size(1)
        if total_length > self.config.max_position_embeddings:
            raise ValueError("历史加新输入超过模型最大上下文。")
        positions = torch.arange(past_length, total_length, device=input_ids.device)[None]
        key_positions = torch.arange(total_length, device=input_ids.device)
        blocked = key_positions[None, None, None, :] > positions[:, None, :, None]
        hidden, present = self.model(input_ids, positions, blocked, past_key_values, use_cache, trace)
        # 生成时只投影最后一个位置，避免为整个 prompt 计算大词表 logits。
        logits = self.lm_head(hidden[:, -logits_to_keep:, :])
        trace_tensor("LM head logits", logits, trace)
        return (logits, present) if use_cache else logits

    @classmethod
    @torch.no_grad()
    def from_pretrained(cls, directory: str | Path, device: str | torch.device = "cpu",
                        dtype: torch.dtype = torch.float32) -> Qwen3ForCausalLM:
        """按 safetensors 参数名和形状严格加载；不调用 HF 模型加载器。"""
        from safetensors import safe_open

        directory = Path(directory).expanduser().resolve()
        config = Qwen3Config.from_dict(json.loads((directory / "config.json").read_text()))
        index_path = directory / "model.safetensors.index.json"
        if index_path.is_file():
            names = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
        else:
            names = ["model.safetensors"]
        if any(Path(name).name != name for name in names):
            raise ValueError("权重分片必须位于模型目录中。")
        # meta 上构建后分配目标精度，避免先在 CPU 随机初始化完整的 0.6B 模型。
        with torch.device("meta"):
            model = cls(config).to(dtype=dtype)
        model.to_empty(device=torch.device(device))
        model.tie_weights()  # to_empty / dtype 转换后重新确认 embedding 与 LM head 共享。
        model.model.rotary_emb.reset_parameters()
        parameters = dict(model.named_parameters(remove_duplicate=False))
        found = {}
        for filename in names:
            path = directory / filename
            with safe_open(str(path), framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if name in found or name not in parameters:
                        raise ValueError(f"重复或未知的权重参数：{name}")
                    tensor = weights.get_tensor(name)
                    if tensor.shape != parameters[name].shape or not tensor.is_floating_point():
                        raise ValueError(f"权重形状或类型不匹配：{name}")
                    found[name] = path
                    if not (config.tie_word_embeddings and name == "lm_head.weight"):
                        parameters[name].copy_(tensor)
        optional = {"lm_head.weight"} if config.tie_word_embeddings else set()
        missing = set(parameters) - set(found) - optional
        if missing:
            raise ValueError(f"缺失权重：{sorted(missing)}")
        if config.tie_word_embeddings and "lm_head.weight" in found:
            # 有的 checkpoint 同时保存共享权重的两个副本，不能静默覆盖不一致的数据。
            with safe_open(str(found["lm_head.weight"]), framework="pt", device="cpu") as head_file:
                with safe_open(str(found["model.embed_tokens.weight"]), framework="pt", device="cpu") as embed_file:
                    head, embed = head_file.get_tensor("lm_head.weight"), embed_file.get_tensor("model.embed_tokens.weight")
                    for start in range(0, config.vocab_size, 4096):
                        if not torch.equal(head[start:start + 4096], embed[start:start + 4096]):
                            raise ValueError("tie_word_embeddings=True，但 LM head 与 embedding 权重不一致。")
        return model.eval()


def sample_next_token(logits: torch.Tensor, temperature: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是有限非负数；0 表示 greedy。")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    scores = logits.float()
    limits = torch.finfo(torch.float32)
    if not limits.tiny <= temperature <= limits.max:
        scores = scores.double()
    scores = scores - scores.amax(dim=-1, keepdim=True)
    return torch.multinomial((scores / temperature).softmax(-1), 1, generator=generator)


@torch.inference_mode()
def generate(model: Qwen3ForCausalLM, input_ids: torch.Tensor, max_new_tokens: int = 128,
             eos_token_ids: list[int] | None = None, temperature: float = 0.0,
             seed: int | None = None, use_cache: bool = True, trace: bool = False) -> torch.Tensor:
    """单请求生成；返回 prompt + completion。显式缓存变量在每次调用中从 None 开始。"""
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.dtype != torch.long:
        raise ValueError("生成只支持无 padding 的单请求 [1,T]。")
    if not 1 <= input_ids.size(1) <= model.config.max_position_embeddings or max_new_tokens < 0:
        raise ValueError("输入长度或 max_new_tokens 无效。")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是有限非负数。")
    eos = set(eos_token_ids if eos_token_ids is not None else [model.config.eos_token_id])
    rng = torch.Generator(device=input_ids.device).manual_seed(seed) if seed is not None else None
    was_training = model.training
    model.eval()
    output, cache = input_ids.clone(), None
    try:
        for step in range(max_new_tokens):
            if output.size(1) >= model.config.max_position_embeddings:
                break
            current = output[:, -1:] if cache is not None else output
            if use_cache:
                logits, cache = model(current, past_key_values=cache, use_cache=True,
                                      logits_to_keep=1, trace=trace and step < 2)
            else:
                logits = model(current, logits_to_keep=1, trace=trace and step == 0)
            token = sample_next_token(logits[:, -1], temperature, rng)
            output = torch.cat((output, token), dim=1)
            if trace:
                cached = cache[0][0].size(2) if cache is not None else 0
                print(f"step={step + 1} input_tokens={current.size(1)} cached_tokens={cached} next_id={token.item()}")
            if token.item() in eos:
                break
        return output
    finally:
        model.train(was_training)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(directory: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=directory, max_workers=2,
                      allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                                      "tokenizer.json", "tokenizer_config.json", "vocab.json",
                                      "merges.txt", "LICENSE", "README.md"])
    digest = file_sha256(directory / "model.safetensors")
    if digest != WEIGHTS_SHA256:
        raise ValueError("官方权重 SHA-256 不匹配。")
    print(f"Downloaded {MODEL_ID} revision={REVISION}\nModel directory: {directory}\nSHA256: {digest}")


def load_tokenizer(directory: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)


def encode_prompt(tokenizer, prompt: str, device: torch.device,
                  raw: bool = False, thinking: bool = False) -> torch.Tensor:
    if raw:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    else:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=thinking)
    if not ids:
        raise ValueError("tokenizer 得到了空输入；raw 模式下请提供非空提示。")
    return torch.tensor([ids], dtype=torch.long, device=device)


def load_eos_ids(directory: Path, config: Qwen3Config) -> list[int]:
    path = directory / "generation_config.json"
    values = json.loads(path.read_text()).get("eos_token_id", config.eos_token_id) if path.is_file() else config.eos_token_id
    values = [values] if isinstance(values, int) else values
    if not isinstance(values, list) or not values or any(
            not isinstance(value, int) or not 0 <= value < config.vocab_size for value in values):
        raise ValueError("无效的 EOS token IDs。")
    return values


@torch.inference_mode()
def verify(directory: Path, device: torch.device, dtype: torch.dtype,
           max_new_tokens: int = 24) -> dict:
    """先全位置 prefill logits 对齐，再验证增量 logits 和三条 greedy 生成路径。"""
    from transformers import AutoModelForCausalLM
    import transformers

    if max_new_tokens < 2:
        raise ValueError("缓存生成验证至少需要 2 个新 token。")
    torch.set_float32_matmul_precision("highest")
    print(f"Loading handwritten model ({dtype}, {device}) ...", flush=True)
    own = Qwen3ForCausalLM.from_pretrained(directory, device, dtype)
    tokenizer = load_tokenizer(directory)
    eos_ids = load_eos_ids(directory, own.config)
    print("Loading Hugging Face reference (eager attention) ...", flush=True)
    reference = AutoModelForCausalLM.from_pretrained(
        directory, dtype=dtype, attn_implementation="eager",
        local_files_only=True, trust_remote_code=False).to(device).eval()
    atol, rtol = (2e-4, 2e-4) if dtype == torch.float32 else (0.03, 0.01)

    def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise AssertionError("logits 中出现了非有限值。")
        delta = (actual.float() - expected.float()).abs()
        return {"max_abs_error": delta.max().item(), "mean_abs_error": delta.mean().item(),
                "argmax_match_fraction": (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()}

    def compare(actual: torch.Tensor, expected: torch.Tensor) -> dict:
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)
        return metrics(actual, expected)

    cases = [
        ("raw_english", "The capital of France is", True),
        ("raw_chinese", "人工智能可以帮助我们", True),
        ("chat_no_thinking", "请只用一句话回答：法国的首都是哪里？", False),
    ]
    inputs = [(name, encode_prompt(tokenizer, text, device, raw)) for name, text, raw in cases]
    prefill_results = []
    # 阶段一：全部通过后才进入缓存检查；不是仅比较最终生成的文本。
    for name, ids in inputs:
        expected = reference(input_ids=ids, use_cache=False).logits
        actual = own(ids)
        measured = compare(actual, expected)
        if actual[:, -1].argmax(-1).item() != expected[:, -1].argmax(-1).item():
            raise AssertionError(f"{name}: 最后一个位置 argmax 不一致。")
        prefill_results.append({"case": name, "tokens": ids.size(1), **measured})
        print(f"PASS prefill {name}: {measured}", flush=True)
        del actual, expected

    # 阶段二：用相同后续 token 比较 HF / 手写缓存 / 手写完整重算的 logits。
    ids = inputs[-1][1]
    actual, cache = own(ids, use_cache=True, logits_to_keep=1)
    expected = reference(input_ids=ids, use_cache=True, logits_to_keep=1)
    context, decode_results = ids, []
    for step in range(6):
        token = expected.logits[:, -1].argmax(-1, keepdim=True)
        context = torch.cat((context, token), dim=1)
        actual, cache = own(token, past_key_values=cache, use_cache=True)
        expected = reference(input_ids=token, past_key_values=expected.past_key_values,
                             use_cache=True, logits_to_keep=1)
        cached_metrics = compare(actual, expected.logits)
        full = own(context, logits_to_keep=1)
        hf_full = reference(input_ids=context, use_cache=False, logits_to_keep=1).logits
        full_vs_hf = compare(full, hf_full)
        # BF16 的单 token GEMM 与整段 GEMM 会有舍入差异：
        # 两条路径各自必须匹配 HF；FP32 还额外强制缓存 / 完整重算彼此接近。
        full_metrics = compare(actual, full) if dtype == torch.float32 else metrics(actual, full)
        if any(key.shape != (1, own.config.num_key_value_heads, context.size(1), own.config.head_dim)
               for key, value in cache):
            raise AssertionError("缓存没有使用紧凑的 KV heads 或长度不正确。")
        decode_results.append({"step": step + 1, "cached_tokens": context.size(1),
                               "versus_hf": cached_metrics, "full_versus_hf_full": full_vs_hf,
                               "versus_full": full_metrics})
    print("PASS cached decode: 6 incremental logits comparisons, compact KV heads", flush=True)
    del actual, expected, cache, full, hf_full

    # 阶段三：直接比较生成 token IDs，记录模型实际收到的输入长度。
    generation_results = []
    for name, ids in inputs:
        input_lengths = []
        hook = own.register_forward_pre_hook(lambda module, args: input_lengths.append(args[0].size(1)))
        try:
            cached_ids = generate(own, ids, max_new_tokens, eos_ids, use_cache=True)
        finally:
            hook.remove()
        full_ids = generate(own, ids, max_new_tokens, eos_ids, use_cache=False)
        # 必须作为显式 kwargs：HF 会用模型默认值回填 GenerationConfig 的全局默认值。
        hf_ids = reference.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            temperature=None, top_k=None, top_p=None, use_cache=True,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, pad_token_id=eos_ids[-1])
        if not torch.equal(cached_ids, full_ids):
            if dtype == torch.float32:
                raise AssertionError(f"{name}: FP32 手写缓存与完整重算的生成 token IDs 不一致。")
        if not torch.equal(cached_ids, hf_ids):
            raise AssertionError(f"{name}: 手写缓存与 HF greedy 的生成 token IDs 不一致。")
        if dtype != torch.float32:
            hf_full_ids = reference.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                temperature=None, top_k=None, top_p=None, use_cache=False,
                max_new_tokens=max_new_tokens, eos_token_id=eos_ids, pad_token_id=eos_ids[-1])
            if not torch.equal(full_ids, hf_full_ids):
                raise AssertionError(f"{name}: 手写无缓存与 HF 无缓存生成的 token IDs 不一致。")
        if not input_lengths or input_lengths != [ids.size(1)] + [1] * (len(input_lengths) - 1):
            raise AssertionError("生成没有在 prefill 后切换为单 token 输入。")
        new_ids = cached_ids[0, ids.size(1):].tolist()
        generation_results.append({
            "case": name, "new_tokens": len(new_ids), "ended_with_eos": bool(new_ids and new_ids[-1] in eos_ids),
            "input_lengths": input_lengths, "token_ids": new_ids,
            "cached_and_full_token_ids_equal": torch.equal(cached_ids, full_ids),
            "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        })
        print(f"PASS generation {name}: {generation_results[-1]['text']!r}", flush=True)
    report = {
        "passed": True, "model_directory": str(directory), "dtype": str(dtype), "device": str(device),
        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
        "reference_attention": "eager", "atol": atol, "rtol": rtol,
        "cross_path_policy": "FP32 requires cache/full agreement; BF16 matches each HF path separately",
        "parameters": sum(parameter.numel() for parameter in own.parameters()),
        "tied_embeddings": own.lm_head.weight is own.model.embed_tokens.weight,
        "prefill": prefill_results, "cached_decode": decode_results, "generation": generation_results,
    }
    digest = file_sha256(directory / "model.safetensors") if (directory / "model.safetensors").is_file() else None
    report["weights_sha256"] = digest
    report["official_revision"] = REVISION if digest == WEIGHTS_SHA256 else None
    del reference, own
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    downloading = commands.add_parser("download", help="下载固定官方版本并校验 SHA-256")
    downloading.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
    inference = commands.add_parser("generate", help="仅运行手写模型；默认非思考聊天模板")
    checking = commands.add_parser("verify", help="先对齐 HF logits，再检查缓存生成")
    for command in (inference, checking):
        command.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--dtype", choices=("auto", "float32", "bfloat16"),
                             default="float32" if command is checking else "auto")
    inference.add_argument("--prompt", default="请用一句话介绍自己。")
    inference.add_argument("--raw", action="store_true", help="直接补全文本，不套聊天模板")
    inference.add_argument("--thinking", action="store_true", help="开启官方思考模板")
    inference.add_argument("--max-new-tokens", type=int, default=128)
    inference.add_argument("--temperature", "--t", "-t", type=float, default=0.0)
    inference.add_argument("--seed", type=int)
    inference.add_argument("--no-kv-cache", dest="use_cache", action="store_false")
    inference.add_argument("--trace", action="store_true", help="打印首层结构、prefill 和单 token decode")
    checking.add_argument("--max-new-tokens", type=int, default=24)
    checking.add_argument("--report", type=Path, help="可选：保存验证结果 JSON")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.model = args.model.expanduser().resolve()
    if args.command == "download":
        download_model(args.model)
        return
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用。")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" or (
        args.dtype == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    if not (args.model / "config.json").is_file():
        parser.error(f"模型尚未下载到 {args.model}；请先执行 download 子命令。")
    if args.command == "verify":
        report = verify(args.model, device, dtype, args.max_new_tokens)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.max_new_tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("新 token 上限须非负，温度须为有限非负数。")
    tokenizer = load_tokenizer(args.model)
    ids = encode_prompt(tokenizer, args.prompt, device, args.raw, args.thinking)
    model = Qwen3ForCausalLM.from_pretrained(args.model, device, dtype)
    eos_ids = load_eos_ids(args.model, model.config)
    print(f"Model: {args.model}\nDevice: {device}; dtype: {dtype}; KV cache: {args.use_cache}")
    print(f"Prompt tokens: {ids.size(1)}; temperature: {args.temperature}; thinking: {args.thinking and not args.raw}")
    started = time.perf_counter()
    output = generate(model, ids, args.max_new_tokens, eos_ids, args.temperature, args.seed, args.use_cache, args.trace)
    if device.type == "cuda":
        torch.cuda.synchronize()
    generated = output[0, ids.size(1):].tolist()
    print(f"New tokens: {len(generated)}; ended with EOS: {bool(generated and generated[-1] in eos_ids)}")
    print(f"Generation seconds: {time.perf_counter() - started:.3f}")
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
