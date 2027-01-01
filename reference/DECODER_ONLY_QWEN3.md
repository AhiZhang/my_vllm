# 从你的 Decoder-only 实现接入 Qwen3-0.6B

新版本：[decoder_only_qwen3.py](decoder_only_qwen3.py)。你的 [mine/decoder_only.py](../mine/decoder_only.py) 保持不变。

模型确定为 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，使用之前已下载的本地权重。本版沿用你的 Tokenizer、CausalSelfAttention、MLP、TransformerBlock、DecoderOnlyTransformer、generate 的划分，生成时逐步完整重算，便于对照学习。原有 [qwen3.py](qwen3.py) 继续提供 KV cache 版本。

本版是独立单文件，不导入 qwen3.py 或其他项目 Python 文件。ModelConfig、RMSNorm、RoPE、注意力、MLP、权重加载、EOS 处理和温度采样都在本文件定义。第三方依赖为 PyTorch、safetensors 和用于官方 tokenizer 的 Transformers。

## 可以保留的部分

RMSNorm 的公式、Pre-Norm 残差结构、因果掩码的含义、最后一层 RMSNorm、最后位置 logits 选下一个 token，以及 EOS / 长度上限的生成循环都可以保留。

## 接入权重需要改哪些部分

1. **Tokenizer 与输入格式**：用 checkpoint 自带 tokenizer 和聊天模板，替换 UTF-8 字节词表；不再手动追加原来的 BOS=257。EOS 从该模型的 generation_config.json 读取。
2. **配置**：读取官方 config.json。Qwen3-0.6B 是 28 层、hidden_size=1024、intermediate_size=3072、vocab_size=151936。模型词表维度按 config，而不是根据自定义字节词表或 tokenizer 长度猜测。[官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json)
3. **位置编码**：移除可学习的 position_embedding，不再把它加到 token embedding 上；改为对每一层的 Q/K 应用 RoPE，V 不旋转。
4. **注意力维度和 GQA**：16 个 Q heads、8 个 KV heads、head_dim=128。Q 投影输出是 2048，K/V 投影输出是 1024，合并后的 context 是 2048，再投影回 hidden_size=1024。不能继续使用 hidden_size // num_heads 推导 head_dim，也不能让 Q/K/V 固定输出相同维度。
5. **Q/K 归一化**：在每个 head 的最后一维分别做 RMSNorm，然后应用 RoPE；这是 block 开头的 RMSNorm 之外新增的操作。
6. **MLP**：由两层 GELU MLP 改为三层投影的 SwiGLU：`down_proj(silu(gate_proj(x)) * up_proj(x))`。
7. **共享权重**：配置中的 tie_word_embeddings=true，LM head 与 token embedding 需要绑定同一个参数。
8. **严格加载权重**：官方参数路径与当前学习版不同，要明确映射并检查名称、形状和缺失项。本文件的 checkpoint_name_to_local() 映射例如 model.layers.0.self_attn.q_proj.weight → blocks.0.attention.q_proj.weight，from_pretrained() 直接读取 safetensors 并严格检查。

本文件的 from_pretrained() 直接在 meta device 构建当前模型，再分配目标精度并逐项载入参数，不构建另一套模型。支持单文件与分片 safetensors，拒绝未知、重复、缺失或形状不匹配的参数；共享权重若存在两个副本，也会检查两者相等。attention、MLP、block 和 forward 均在本文件中实现，没有调用 Hugging Face 的模型 forward。

KV cache 属于后续推理优化，不是让预训练权重产生正确 logits 的前提。本版先保留你熟悉的完整重算流程；需要缓存时可继续使用原有 qwen3.py。

## 运行

```bash
source ~/.venvs/nanovllm-ref/bin/activate
cd /mnt/e/ai_infra/my_vllm

python reference/decoder_only_qwen3.py \
  --text "请只用一句话回答：法国的首都是哪里？" \
  --max_new_tokens 32 --trace
```

默认 FP32、自动选择 CUDA / CPU，使用官方非思考聊天模板。沿用你的 --text 和 --max_new_tokens 参数，同时支持 --prompt 和 --max-new-tokens 别名。

也可以只复制这一个 Python 文件到其他目录，显式指定权重目录即可运行：

```bash
python /your/path/decoder_only_qwen3.py \
  --model /mnt/e/ai_infra/models/Qwen3-0.6B \
  --text "请只用一句话回答：法国的首都是哪里？"
```

直接补全文本：

```bash
python reference/decoder_only_qwen3.py \
  --text "The capital of France is" --raw --max_new_tokens 16
```

可调温度：

```bash
python reference/decoder_only_qwen3.py \
  --text "请用一句话解释 KV cache。" --t 0.7 --seed 42
```

--t 0 为 greedy；--dtype bfloat16 可减少权重显存占用。输入较长时，本教学版显式 attention 的 prefill 内存会随长度平方增长；配置允许的位置长度不等于已验证的显存容量。

## 验证

独立单文件的验证结果保存在 [decoder-only-qwen3-standalone-verification.json](../runs/qwen3/decoder-only-qwen3-standalone-verification.json)。检查将本文件单独复制到临时目录，移除项目搜索路径并禁止导入项目模块，再验证真实模型与 Hugging Face 的误差、生成 token 及独立命令行。报告同时记录源码 SHA-256。

在当前 RTX 4060 Laptop 上，三种输入的 FP32 全位置 logits 最大绝对误差为 `6.7711e-5`，BF16 全位置 logits 与 HF 逐值一致。三组完整重算式 greedy 生成的 token IDs 在两种精度下分别与 HF 对应路径一致；聊天示例生成“法国的首都是巴黎。”后遇到 EOS。微型检查还覆盖了非标准 head_dim、因果掩码、温度复现和长度上限。

原版完整缓存引擎的运行和验证说明仍见 [QWEN3.md](QWEN3.md)。
