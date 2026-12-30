# 第一阶段 · Decoder-only 推理基线

从项目根目录执行，使用带有 PyTorch 2.6 或更新版本的 Python 环境。测试和生成都不需要训练或下载模型。

```bash
python -m unittest -v engine.test_baseline
python -m engine.generate --checkpoint runs/tinyshakespeare/best.pt --prompt 'ROMEO:' --max-new-tokens 32
python -m engine.generate --checkpoint runs/tang-poetry/best.pt --prompt '春' --t 0.8 --seed 42 --max-new-tokens 32
```

默认在 CPU 上贪心生成。指定 `--device cuda` 使用 GPU。正温度启用随机采样，`--seed` 控制采样。字符模型会拒绝词表外的提示，并禁止生成 BOS 和 UNK。

## 计算路径

- `model.py` 复用参考版的配置、RMSNorm 和 MLP，独立组装 Transformer 层，用 PyTorch 的 scaled dot product attention 实现因果注意力。参数名与参考模型一致，可以严格加载相同权重。
- `Decoder(ids)` 接受形状为 `[B, T]` 的等长整型序列（torch.long），返回 `[B, T, V]`。没有 padding mask。
- `generate.py` 复用参考版的分词器和采样函数。单请求每轮重算完整前缀，只投影末位置的词表 logits。遇到 EOS、达到生成上限或填满上下文即停止，BOS 也占一个位置。此版本不使用 KV cache。
- `test_baseline.py` 用同一组参数对照参考版的显式注意力、逐步贪心结果及两份 best.pt 的短文本。浮点运算顺序可能影响末位，因此 logits 按容差比较，贪心结果要求完全相同。

只运行无需 checkpoint 的小模型测试可用 `python -m unittest -v engine.test_baseline.DecoderTests`。整个目录不依赖 `mine/`。
