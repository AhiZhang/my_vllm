# 独立手写 Qwen3-0.6B

实现文件为 [qwen3.py](qwen3.py)。Qwen3 前向计算、分组查询注意力、位置编码、权重加载和缓存生成均手写；Transformers 只提供官方 tokenizer，以及验证命令中的参考模型。

原有 `decoder_only.py`、`decoder_only_kv_cache.py`、`mine/decoder_only_mine.py` 继续保留。Qwen3 不导入这三份代码，不使用此前英文或唐诗训练出的权重。

## 环境与权重

在 WSL 中使用已有环境，所有示例从 `my_vllm` 目录执行：

```bash
source ~/.venvs/nanovllm-ref/bin/activate
cd /mnt/e/ai_infra/my_vllm
```

实现使用当前环境的 PyTorch、safetensors、Transformers 和 huggingface_hub，无需安装新的推理框架。

模型来自 [Qwen 官方 Qwen3-0.6B 仓库](https://huggingface.co/Qwen/Qwen3-0.6B)，固定 revision：

```text
c1899de289a04d12100db370d81485cdf75e47ca
```

首次准备或重新下载：

```bash
HF_HUB_DISABLE_XET=1 python reference/qwen3.py download
```

默认目录为 `E:\ai_infra\models\Qwen3-0.6B`，对应 WSL 的 `/mnt/e/ai_infra/models/Qwen3-0.6B`，不在 `my_vllm` Git 仓库中。包含官方配置、tokenizer、权重和许可证。`model.safetensors` 约 1.50 GB，官方 SHA-256：

```text
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
```

`download` 会校验该哈希；也可通过各命令的 `--model /path/to/model` 指定本地目录。

## 与基础学习模型的结构差异

按[官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json)，该 checkpoint 使用 28 层、hidden_size=1024、intermediate_size=3072、16 个 Q heads、8 个 KV heads、head_dim=128：

- Token embedding 直接输入各层，不使用可学习位置 embedding。
- 每层先做 RMSNorm，再经过注意力和残差；第二个 RMSNorm 后接 SwiGLU MLP 和残差。
- Q/K 分别在每个 head 的最后一维做 RMSNorm，然后应用 RoPE。
- Q 的投影维度是 `16 * 128 = 2048`，与 hidden_size 不同，不能简单用 `hidden_size // num_heads` 推导 head_dim。
- RoPE 的 theta 为 1,000,000，旋转维度的前后两半，位置随历史缓存长度递增。
- GQA 缓存只存 8 个 KV heads；显式 attention 计算时临时重复到 16 个 heads。
- MLP 为 `down_proj(silu(gate_proj(x)) * up_proj(x))`。
- 最后做 RMSNorm，LM head 和 token embedding 共享同一个参数。

权重加载器按与官方 checkpoint 相同的参数路径逐项检查名称、形状和缺失项；支持单文件和 safetensors 分片。使用 meta device 构建后分配目标精度，逐 tensor 载入，避免先随机初始化完整模型。若文件同时保存了共享权重的两个副本，还会检查两者相等。

## 先对齐 logits，再验证缓存

```bash
python reference/qwen3.py verify \
  --device cuda --dtype float32 \
  --report runs/qwen3/verification-fp32.json
```

验证使用同一官方 checkpoint、同一 tokenizer、同一批 token IDs，以及 Hugging Face 的 eager attention。FP32 使用 `atol=2e-4, rtol=2e-4`，不只检查最终文本：

1. 比较英文原始文本、中文原始文本、非思考聊天模板三种输入的**所有位置、整个词表**的 logits。
2. 上一步全部通过后，再比较 6 轮单 token decode 的 logits：手写缓存路径对照 HF 缓存路径，以及手写完整重算路径。
3. 对比手写缓存生成、手写无缓存生成、HF greedy 生成的完整 token IDs，并记录每次实际输入长度，确认 prefill 后每次只传一个新 token。
4. 报告 checkpoint 哈希、运行精度、框架版本、数值误差和实际生成内容。只有完整验证通过才写入报告。

`verify` 默认 FP32；`generate` 在支持 BF16 的 CUDA GPU 上默认 BF16，CPU 默认 FP32。可显式传入 `--dtype bfloat16` 验证默认运行精度。

BF16 下，整段矩阵计算与单 token 矩阵计算会产生不同的舍入结果。因此 BF16 验证分别要求“手写缓存对齐 HF 缓存”和“手写完整重算对齐 HF 完整重算”，另外记录跨路径的差异；FP32 仍强制三条生成路径的 token IDs 一致。低精度下不能将缓存与完整重算的数值差异直接当成结构实现错误。

## 本机验收记录（2026-11-07）

在 RTX 4060 Laptop、PyTorch 2.9.1+cu128、Transformers 4.57.3 上使用真实官方权重验证：

- FP32 三种输入的全位置 logits 对照 HF，最大绝对误差 `6.7711e-5`，所有位置 argmax 一致。
- FP32 6 轮缓存 decode 对照 HF，最大绝对误差 `2.8610e-5`；对照手写完整重算最大误差 `3.1948e-5`。
- FP32 三组生成的 token IDs 在手写缓存、手写无缓存和 HF greedy 之间完全一致。
- BF16 的全位置 logits、缓存 decode 和完整重算分别对照 HF 对应路径均逐值一致；三组生成也与 HF 对应路径一致。
- BF16 缓存与完整重算的 logits 最大差异为 `0.53125`，本次三个用例的生成 token IDs 仍一致；不代表其他提示也一定逐 token 一致。
- 聊天提示“请只用一句话回答：法国的首都是哪里？”生成“法国的首都是巴黎。”，然后在第 7 个新 token 遇到 EOS。

完整结果见 [FP32 报告](../runs/qwen3/verification-fp32.json) 和 [BF16 报告](../runs/qwen3/verification-bf16.json)。临时微型检查还验证了非标准 head_dim、分片加载、共享权重恢复、缺失参数拒绝、分块 prefill、温度采样复现和上下文长度上限，未留下评估代码文件。

## 生成文本

默认使用官方聊天模板并关闭 thinking，便于先观察直接回答；默认 `t=0` 是用于对齐的 greedy：

```bash
python reference/qwen3.py generate \
  --prompt "请只用一句话回答：法国的首都是哪里？"
```

原始文本补全：

```bash
python reference/qwen3.py generate \
  --raw --prompt "The capital of France is" --max-new-tokens 32
```

保留可调温度，`t>0` 从 `softmax(logits/t)` 抽样：

```bash
python reference/qwen3.py generate \
  --prompt "请用一句话解释 KV cache。" --t 0.7 --seed 42
```

`--trace` 打印首层的 Q/K/V 和前两轮计算形状，同时显示每轮输入和缓存长度。`--no-kv-cache` 关闭缓存，便于对照；`--dtype float32` 可使用与默认验证一致的精度。

`--thinking` 会启用官方思考模板。当前教学采样器只提供 greedy 和温度抽样，没有实现官方完整的 Top-k / Top-p 配方；生成质量也受采样参数和长度上限影响。[官方模型说明](https://huggingface.co/Qwen/Qwen3-0.6B#best-practices)

## 当前范围

- 默认 RoPE、dense Qwen3、单设备、无 padding 的单请求生成；前向允许无 padding 的等长 batch。
- 手写显式 attention；KV cache 为逐层张量，通过参数传入和返回，调用之间不保存全局历史。
- 采用 `torch.cat` 追加缓存，尚未实现预分配、分页缓存、连续批处理或 CUDA Graph。
- 支持 FP32 / BF16；没有量化、滑窗、RoPE scaling 或超长上下文显存调度。
- 生成在 EOS（读取官方 generation_config）、新 token 上限或配置的上下文上限处停止。
- 配置的最大位置长度不是本教学实现已验证可在 8 GB 显存中运行的长度；显式 attention 的 prefill 内存随输入长度平方增长。
