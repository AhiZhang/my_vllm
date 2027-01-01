# 手写 Transformer 学习代码

```text
my_vllm/
├── engine/                    # 推理引擎第一阶段：SDPA、全前缀重算、对照测试
│   ├── model.py
│   ├── generate.py
│   ├── test_baseline.py
│   └── README.md
├── reference/                 # Codex 的 Decoder-only 参考实现
│   ├── decoder_only.py       # 基础学习版：无 KV cache，逐步 greedy 生成
│   ├── decoder_only_kv_cache.py  # 独立缓存版：保留 prefill / 单 token decode
│   ├── qwen3.py              # 独立手写 Qwen3：真实权重 / HF 对齐 / 缓存生成
│   ├── qwen3_clean.py        # 精简版 Qwen3：SDPA、KV cache，含 HF 对齐命令
│   ├── decoder_only_qwen3.py # 沿用学习版类划分的 Qwen3，逐步完整重算
│   ├── QWEN3.md              # Qwen3-0.6B 的使用与验证说明
│   ├── DECODER_ONLY_QWEN3.md # 从学习版到 Qwen3 的逐项结构改动
│   ├── train.py              # 训练 / 续训 / 加载已有权重生成
│   ├── prepare_poetry.py     # 唐诗语料准备
│   ├── TRAINING.md
│   └── POETRY_TRAINING.md
├── original_transformer/      # 论文结构的 Encoder–Decoder Transformer
│   └── transformer.py        # 正弦 PE、Post-LN、交叉注意力、decoder KV cache
├── mine/                      # 你自己的手写实现
│   ├── decoder_only.py       # 无缓存 Decoder-only，随机权重演示
│   ├── qwen_3.py             # Qwen3 练习（进行中）：RMSNorm、RoPE
│   └── sin_and_RoPE.py       # 正弦位置编码练习
├── data/                      # 已有公共语料，路径不变
└── runs/                      # 已有 checkpoint 和训练记录，路径不变
```

以下命令在 WSL 中执行：

```bash
source ~/.venvs/nanovllm-ref/bin/activate
cd /mnt/e/ai_infra/my_vllm
```

## 推理引擎基线

`engine/` 加载现有 checkpoint，每轮重算完整前缀，并与参考实现对照：

```bash
python -m unittest -v engine.test_baseline
python -m engine.generate --checkpoint runs/tinyshakespeare/best.pt --prompt 'ROMEO:' --max-new-tokens 32
```

详见 [engine/README.md](engine/README.md)。

## 手写引擎运行真实 Qwen3-0.6B

```bash
python reference/qwen3.py generate --prompt "请只用一句话回答：法国的首都是哪里？"
python reference/qwen3.py verify --report runs/qwen3/verification-fp32.json
```

Qwen3 的结构、safetensors 权重加载和 KV cache 均在独立的 `reference/qwen3.py` 中实现。官方 tokenizer 用于文本编码；Hugging Face 模型仅由 `verify` 子命令用来对齐结果，不参与手写引擎的生成。

权重默认放在 Git 仓库外的 `E:\ai_infra\models\Qwen3-0.6B`；首次准备可运行 `python reference/qwen3.py download`。基础版、缓存版和 `mine/` 中的学习代码继续独立保留。详见 [QWEN3.md](reference/QWEN3.md)。

沿用你当前类划分的真实权重版本为 [decoder_only_qwen3.py](reference/decoder_only_qwen3.py)，逐项结构改动见 [DECODER_ONLY_QWEN3.md](reference/DECODER_ONLY_QWEN3.md)。

## Decoder-only：加载已有模型

```bash
python reference/train.py generate \
  --checkpoint runs/tinyshakespeare/best.pt \
  --prompt 'ROMEO:' --t 0.8 --seed 42 --max-new-tokens 64

python reference/train.py generate \
  --checkpoint runs/tang-poetry/best.pt \
  --prompt '春' --t 0.8 --seed 42 --max-new-tokens 64
```

两种 tokenizer 都由 checkpoint 自动恢复。KV cache 默认开启，添加 `--no-kv-cache` 可对照每轮重算完整上下文的路径，添加 `--trace` 可看到 prefill、首次 decode 和缓存长度。已有权重无需重新训练。

基础学习版 `decoder_only.py` 独立实现 Tokenizer、Embedding、RMSNorm、因果注意力、GELU MLP 和逐步 greedy 生成。每轮重算完整上下文，`forward()` 只返回 logits，不接收或返回 KV cache。后续推理优化保存在独立文件中。

查看基础版随机小模型的计算过程：

```bash
python reference/decoder_only.py --text hello --max-new-tokens 4 --trace
```

查看独立缓存版的计算过程：

```bash
python reference/decoder_only_kv_cache.py --text hello --max-new-tokens 4 --trace
```

`train.py` 显式导入 `decoder_only_kv_cache.py`，训练、温度采样和已有 checkpoint 的加载方式保持不变。两个模型的参数名、形状和词表相同，可以加载同一份权重。你自己的学习实现在 `mine/decoder_only.py`，不参与训练。

训练和续训命令见 [TRAINING.md](reference/TRAINING.md)，唐诗模型见 [POETRY_TRAINING.md](reference/POETRY_TRAINING.md)。

## 原版 Encoder–Decoder Transformer

```bash
python original_transformer/transformer.py --trace
python original_transformer/transformer.py --demo-train-steps 300 --text hello
```

`--preset base` 使用论文的层数和隐藏维度；词表仍是教学用的 UTF-8 字节词表。`--t 0.8` 开启温度采样；默认 `t=0` 为 greedy。默认随机权重没有翻译能力，四句对训练演示只用于验证流程，权重不保存。这里也可以使用 `--no-kv-cache` 关闭缓存。

## KV cache 的阅读要点

- **Prefill**：Decoder-only 一次处理整个 prompt，得到每层 `[B, H, prompt_tokens, Dh]` 的 K/V。
- **Decode**：每轮只处理上轮生成的一个 token。新 Q 关注历史与当前的 K/V；新 K/V 追加到历史末尾。
- **位置偏移**：新 token 的位置从缓存长度开始，因果 mask 也按绝对位置构造，支持一次追加多个 token。
- **Encoder–Decoder**：encoder 对整段源文本只计算一次；decoder 每层还缓存由 encoder memory 投影得到的固定 cross-attention K/V。
- **隔离请求**：cache 显式传入、显式返回。新请求从 `None` 开始，换源文本、batch 或模型权重后也要重建缓存。

模型的默认训练 forward 仍返回完整 logits，缓存仅供 `eval()` 下的推理使用。缓存不是可训练参数，不写入 checkpoint。本版用 `torch.cat` 追加 K/V，便于阅读，会复制历史缓存；尚未实现预分配缓存、PagedAttention 或连续批处理。

Decoder-only 缓存版底层调用示例（模型需先加载权重并 `eval()`）：

```python
from reference.decoder_only_kv_cache import DecoderOnlyTransformer, ModelConfig

# model 为上述缓存类的实例，prompt_ids 为输入 token 张量。
with torch.inference_mode():
    logits, cache = model(prompt_ids, use_cache=True)
    next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
    logits, cache = model(next_id, past_key_values=cache, use_cache=True)
```

Encoder–Decoder 对应先 `memory = model.encode(source_ids)`，然后调用 `model.decode(target_ids, memory, source_mask, use_cache=True)`；后续只传新的目标 token 和返回的 `cache`。
