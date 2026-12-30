"""全上下文重算的基线模型，参数名与 reference 的 checkpoint 一致。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from reference.decoder_only import MLP, ModelConfig, RMSNorm


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        width = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = width // self.num_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape

        def heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        # 本阶段 Q、K、V 的时间轴都从位置 0 开始，可以直接使用下三角因果掩码。
        context = F.scaled_dot_product_attention(
            heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)),
            is_causal=True,
        )
        return self.out_proj(context.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


def validate_input(ids: torch.Tensor, max_seq_len: int) -> None:
    if ids.ndim != 2 or ids.dtype != torch.long:
        raise ValueError("输入必须是形状 [B, T] 的 torch.long 张量。")
    if ids.size(0) == 0 or not 1 <= ids.size(1) <= max_seq_len:
        raise ValueError(f"batch 不能为空，序列长度必须在 1..{max_seq_len} 之间。")


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, *, last_only: bool = False) -> torch.Tensor:
        """返回 [B, T, V]。生成时仅对最后一个位置做词表投影，返回 [B, 1, V]。"""
        validate_input(ids, self.config.max_seq_len)
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        if last_only:
            x = x[:, -1:]
        return self.lm_head(self.final_norm(x))
