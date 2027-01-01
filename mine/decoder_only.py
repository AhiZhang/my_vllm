"""独立手写 Decoder-only Transformer：随机权重用于验证计算和生成流程。"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
from torch import nn

def trace_tensor(name: str, tensor: torch.Tensor, enabled: bool) -> None:
    if enabled:
        print(f"{name}: {tuple(tensor.shape)}")

class Tokenizer:
    eos_id = 256
    bos_id = 257
    vocab_size = 258

    def encode(self, text: str) -> list[int]:
        return [self.bos_id, *text.encode("utf-8")]

    def decode(self, token_ids: list[int]) -> str:
        content = []
        for token_id in token_ids:
            if token_id in (self.bos_id, self.eos_id):
                continue
            if not 0 <= token_id < 256:
                raise ValueError("不存在的token ID")

            content.append(token_id)

        return bytes(content).decode("utf-8", errors="replace")

@dataclass
class ModelConfig:
    vocab_size: int = Tokenizer.vocab_size
    hidden_size: int = 128
    num_heads: int = 4
    num_layers: int = 2
    intermediate_size: int = 512
    max_seq_size: int = 256
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.hidden_size, self.num_heads,
                 self.num_layers, self.intermediate_size, self.max_seq_size)
        if any(size <= 0 for size in sizes):
            raise ValueError("词表、层数、head 数和各个维度必须为正数")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size 必须被 num_heads 整除")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps 必须为有限正数")

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)

        return (x_float * inv_rms).to(x.dtype) * self.weight

class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_prog = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, trace: bool = False) -> torch.Tensor:
        batch, length, hidden = x.shape

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))

        for name, tensor in (("Q", q), ("K", k), ("V", v)):
            trace_tensor(name, tensor, trace)

        scores = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim))

        future_mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future_mask, float("-inf"))
        probabilities = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        trace_tensor("masked attention scores", scores, trace)
        trace_tensor("attention probabilities", probabilities, trace)
        context = probabilities @ v
        trace_tensor("attention context", context, trace)
        context = context.transpose(1, 2).contiguous().reshape(batch, length, hidden)

        output = self.out_prog(context)
        trace_tensor("attention output", output, trace)
        return output

class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.activation = nn.GELU()
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, trace: bool = False) -> torch.Tensor:
        x = self.activation(self.up_proj(x))
        trace_tensor("MLP hidden", x, trace)

        x = self.down_proj(x)
        trace_tensor("MLP output", x, trace)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, trace: bool = False) -> torch.Tensor:
        normalized = self.attention_norm(x)
        trace_tensor("attention RMSNorm", normalized, trace)

        x = x + self.attention(normalized, trace=trace)
        trace_tensor("attention residual", x, trace)

        normalized = self.mlp_norm(x)
        trace_tensor("MLP RMSNorm", normalized, trace)

        x = x + self.mlp(normalized, trace=trace)
        trace_tensor("MLP residual", x, trace)

        return x

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_seq_size, config.hidden_size)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, trace: bool = False) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids 必须为 [B, T] 的 torch.long 张量")
        if input_ids.size(0) == 0 or not 1 <= input_ids.size(1) <= self.config.max_seq_size:
            raise ValueError(f"需要非空 batch，且输入长度在 1..{self.config.max_seq_size} 之间")
        trace_tensor("input ids", input_ids, trace)

        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        position_embeddings = self.position_embedding(positions)
        trace_tensor("position embeddings", position_embeddings, trace)

        token_embeddings = self.token_embedding(input_ids)
        trace_tensor("token embeddings", token_embeddings, trace)

        x = token_embeddings + position_embeddings

        for index, block in enumerate(self.blocks):
            trace_tensor(f"transformer block {index}", x, trace)
            x = block(x, trace=trace)

        x = self.final_norm(x)
        trace_tensor("final RMSNorm", x, trace)

        logits = self.lm_head(x)
        trace_tensor("logits", logits, trace)

        return logits

@torch.inference_mode()
def generate(
    model: DecoderOnlyTransformer,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    eos_token_id: int | None = Tokenizer.eos_id,
    trace: bool = False
) -> torch.Tensor:
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.dtype != torch.long:
        raise ValueError("generate 只接受 [1, T] 的 torch.long 输入")
    if not 1 <= input_ids.size(1) <= model.config.max_seq_size:
        raise ValueError("输入长度超出模型支持的上下文范围")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能为负数")
    model.eval()
    generated = input_ids.clone()
    for step in range(max_new_tokens):
        # 位置 embedding 的下标只能在 0..max_seq_size-1 内。
        if generated.size(1) >= model.config.max_seq_size:
            break

        logits = model(generated, trace=trace and step == 0)
        last_logits = logits[:, -1, :]
        next_token = last_logits.argmax(dim=-1, keepdim=True)
        generated = torch.cat((generated, next_token), dim=1)

        token_id = next_token.item()
        if trace:
            print(f"Step {step + 1:02d}: next_token_id={token_id}, sequence_length={generated.size(1)}")
        if eos_token_id is not None and token_id == eos_token_id:
            break

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="Please introduce yourself")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20050508)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()

    if args.max_new_tokens < 0 or args.max_seq_len <= 0:
        parser.error("max_new_tokens 必须非负，max_seq_len 必须为正数")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device in ("gpu", "cuda"):
        if torch.cuda.is_available():
            device = "cuda"
        else:
            print("CUDA 不可用, 将使用CPU")
            device = "cpu"

    tokenizer = Tokenizer()
    token_ids = tokenizer.encode(args.text)
    if len(token_ids) > args.max_seq_len:
        parser.error(f"输入共{len(token_ids)}个 token, 超过max_seq_len设定的{args.max_seq_len}")

    torch.manual_seed(args.seed)

    config = ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_size=args.max_seq_len)

    model = DecoderOnlyTransformer(config).to(device)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input text: {args.text!r}")
    print(f"Input token IDs: {token_ids}")
    output_ids = generate(model, input_ids, args.max_new_tokens, tokenizer.eos_id, trace=args.trace)
    output_tokens = output_ids[0].tolist()
    new_tokens = output_tokens[len(token_ids):]
    print(f"Generated token IDs: {new_tokens}")
    print(f"Generated token count: {len(new_tokens)}")
    if new_tokens and new_tokens[-1] == tokenizer.eos_id:
        reason = "EOS"
    elif len(output_tokens) >= config.max_seq_size:
        reason = "max_seq_size"
    else:
        reason = "max_new_tokens"
    print(f"Stop reason: {reason}")
    print(f"Output text: {tokenizer.decode(output_tokens)!r}")


if __name__ == "__main__":
    main()
