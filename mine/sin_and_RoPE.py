import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def sin_pos_embedding(max_len: int, output_dim: int, device, dtype=torch.float32):
    """返回 [1, 1, max_len, output_dim] 的编码，靠广播避免复制。"""
    assert output_dim % 2 == 0
    position = torch.arange(0, max_len, dtype=dtype, device=device).unsqueeze(-1)   # [L, 1]
    ids      = torch.arange(0, output_dim // 2, dtype=dtype, device=device)         # [d/2]
    theta    = torch.pow(10000.0, -2 * ids / output_dim)                            # [d/2]
    freqs    = position * theta                                                     # [L, d/2]
    emb      = torch.stack([torch.sin(freqs), torch.cos(freqs)], dim=-1)            # [L, d/2, 2]
    return emb.reshape(1, 1, max_len, output_dim)                                   # [1,1,L,d]

