"""从项目根目录运行 python -m engine.generate --help。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from reference.decoder_only import ByteTokenizer, ModelConfig
from reference.train import CharacterTokenizer, sample_next_token, tokenizer_from_spec

from .model import Decoder, validate_input


def load_checkpoint(path: Path, device: torch.device) -> tuple[Decoder, ByteTokenizer | CharacterTokenizer]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    tokenizer = tokenizer_from_spec(checkpoint["tokenizer"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("模型和 tokenizer 的词表大小不一致。")
    model = Decoder(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), tokenizer


@torch.inference_mode()
def generate(
    model: Decoder,
    ids: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    seed: int | None = None,
    banned_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """单请求生成，返回 prompt 和新 token。每轮重算整个前缀。"""
    limit = model.config.max_seq_len
    validate_input(ids, limit)
    if ids.size(0) != 1:
        raise ValueError("生成仅支持单请求。")
    if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("生成长度和温度必须非负且有限。")
    vocab_size = model.config.vocab_size
    if any(i < 0 or i >= vocab_size for i in banned_ids) or len(set(banned_ids)) >= vocab_size:
        raise ValueError("禁用的 token 必须在词表内，且至少保留一个可选 token。")

    rng = None
    if seed is not None and temperature > 0:
        rng = torch.Generator(device=ids.device).manual_seed(seed)
    output = ids.clone()
    for _ in range(min(max_new_tokens, limit - ids.size(1))):
        logits = model(output, last_only=True)[:, -1, :]
        if banned_ids:
            logits[:, list(banned_ids)] = -torch.inf
        token = sample_next_token(logits, temperature, generator=rng)
        output = torch.cat((output, token), dim=1)
        if eos_token_id is not None and token.item() == eos_token_id:
            break
    return output


def generate_text(
    model: Decoder,
    tokenizer: ByteTokenizer | CharacterTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    seed: int | None = None,
) -> str:
    encoded = tokenizer.encode(prompt)
    banned = ()
    if isinstance(tokenizer, CharacterTokenizer):
        if tokenizer.unk_token_id in encoded:
            raise ValueError("提示包含字符词表外的字符，请检查繁简体。")
        banned = (tokenizer.bos_token_id, tokenizer.unk_token_id)
    ids = torch.tensor([encoded], dtype=torch.long, device=model.token_embedding.weight.device)
    output = generate(model, ids, max_new_tokens=max_new_tokens, temperature=temperature,
                      seed=seed, eos_token_id=tokenizer.eos_token_id, banned_ids=banned)
    return tokenizer.decode(output[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="基于已有 checkpoint 的全上下文生成")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", "--t", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用。")
    try:
        model, tokenizer = load_checkpoint(args.checkpoint, torch.device(args.device))
        print(generate_text(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature, seed=args.seed))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
