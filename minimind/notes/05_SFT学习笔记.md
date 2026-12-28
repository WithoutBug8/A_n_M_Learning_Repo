# SFT（有监督微调）学习笔记

> **一句话记住 SFT 的核心**：
> 把**“只会续写的基座模型（Base Model）”**变成**“能听懂指令的对话模型（Instruct / Chat Model）”**。
>
> **实现它的两把钥匙**：
> 1. 用**固定对话模板（Chat Template）**明确标出“哪一部分是问题，哪一部分是回答”；
> 2. 用 **Prompt Masking + Loss Masking** 把提问部分在算 Loss 时“遮住”，**只计算回答部分的 Loss**！

---

## 一、从“宫保鸡丁怎么做”看懂 Pretrain vs. SFT

假设我们有这样一条经典的指令微调数据：

```json
{"instruction": "宫保鸡丁怎么做？", "output": "先把鸡肉切丁..."}
```

同样一段文字，**Pretrain（预训练）**和 **SFT（有监督微调）**的喂法与学法截然不同：

- **Pretrain**：直接把整个句子（问题和回答混在一起，甚至根本没有问答结构）原封不动扔进去，让模型从头到尾每个字都去猜下一个字。
  - 结果：模型学到了“鸡肉切丁、花生米、干辣椒”这些世界知识，但它只是个**续写机器**，根本分不清“谁在问、谁该答”。你问它“宫保鸡丁怎么做？”，它可能会续写“鱼香肉丝怎么做？麻婆豆腐怎么做？”。
- **SFT**：通过结构化格式**明确表明哪一部分是问题（`instruction` / `user`），哪一部分是回答（`output` / `assistant`）**，并且只监督模型把“回答”部分答好。
  - 结果：模型不再把用户输入当成“待续写的作文开头”，而是学会了**看懂问题 → 按助手身份给出完整回答 → 说完主动停下来**。

| 对比维度 | Pretrain（预训练） | SFT（有监督微调） |
| :--- | :--- | :--- |
| **核心目的** | 填充世界知识、学习语言规律 | 激活已有知识、学会听懂指令与对话 |
| **数据形态** | 无结构海量纯文本 `{"text": "..."}` | 明确区分问/答的指令或对话数据 |
| **结构意识** | 不分问题与回答，整句一起学续写 | 明确标明角色边界（System / User / Assistant） |
| **Loss 计算范围** | 整段有效文本全算 Loss（仅忽略 `PAD`） | **遮住问题部分，只计算回答部分（含 `EOS`）的 Loss** |
| **产物能力** | Base 模型（博学但不会聊天） | Instruct / Chat 模型（听懂指令、正常对话） |

---

## 二、实现效果：为什么上线聊天时模型就“听懂人话”了？

SFT 生效的本质，是一套**“训练与推理格式严格对齐”的条件反射机制**：

```text
用户输入内容（"宫保鸡丁怎么做？"）
   │
   ▼  1. 后端代码自动套壳：填充到固定模板里（类似 "instruction": xxx / ChatML 格式）
"<|im_start|>user\n宫保鸡丁怎么做？<|im_end|>\n<|im_start|>assistant\n"
   │
   ▼  2. 模型在 SFT 阶段见过成千上万次这种格式，看到 "<|im_start|>assistant\n" 就触发“回答模式”
模型顺着模板往下续写："先把鸡肉切丁，加入料酒、淀粉腌制 15 分钟……"
   │
   ▼  3. 模型输出学会的结束符 "<|im_end|>"，推理循环检测到 EOS 立即停止生成
返回给用户一段干净、正常的回答！
```

### 对照 MiniMind 的真实 Chat Template（见 [tokenizer_config.json](../model/tokenizer_config.json)）

虽然概念上常写成 `{"instruction": ..., "output": ...}`（Alpaca 单轮格式），但现代大模型（包括 MiniMind、Qwen 等）为了原生支持**多轮对话、System 提示词、工具调用和思考过程**，实战中都采用 **ChatML 对话模板**：

- **训练时**（`add_generation_prompt=False`，包含完整问答）：
  ```text
  <|im_start|>user
  宫保鸡丁怎么做？<|im_end|>
  <|im_start|>assistant
  先把鸡肉切丁...<|im_end|>
  ```
- **推理时**（`add_generation_prompt=True`，把回答留空，末尾拼上“请你开始答”的引导头）：
  ```text
  <|im_start|>user
  宫保鸡丁怎么做？<|im_end|>
  <|im_start|>assistant
  █  ← 模型从这里开始逐字自回归生成，直到吐出 <|im_end|> 结束！
  ```

> **直觉顿悟**：从底层数学上看，SFT 模型推理时依然是在做 **Next-Token Prediction（猜下一个词）**！只不过因为 SFT 训练把“看到 `assistant\n` 就认真答题、答完吐 `<|im_end|>`”刻进了权重里，所以“续写”就自然表现成了“听懂指令的对话”。

---

## 三、SFT 最核心的两步操作：Prompt Masking & Loss Masking

在训练 SFT 时，最关键的工程操作就是这两步：

1. **添加 Prompt Masking**：在标签（`labels`）里**遮住指令/问题部分**（置为 `-100`）；
2. **计算 Loss Masking**：交叉熵损失自动跳过被遮住的位置，**只计算回答（`output` / `assistant`）部分的 Loss**。

直观地看，就是把问题涂黑不算分，只把 Loss 的箭头指在回答上：

```text
原始样本：  {"instruction": "宫保鸡丁怎么做？",  "output": "先把鸡肉切丁...<EOS>"}
            ├──────────────┬──────────────┤   ├──────────────┬──────────────┤
            │  Prompt Masking（填 -100）   │   │   保留真实 Token ID 计算 Loss │
            │  ████ 遮住，不参与梯度更新 ████ │   │             ↓               │
            └─────────────────────────────┘   │           Loss              │
                                              └─────────────────────────────┘
```

### ⚠️ 新手必避的大坑：“遮住指令部分” ≠ Attention 看不见！

很多初学者看到“遮住指令部分（Prompt Masking）”，会误以为模型连问题都看不见——**千万别搞混两个 Mask！**

| 概念 | 在哪个阶段起作用 | 问题部分（`user`）怎么处理 | 回答部分（`assistant`）怎么处理 | `PAD` 填充符怎么处理 |
| :--- | :--- | :--- | :--- | :--- |
| **`attention_mask`** | **前向传播（Attention 层）** | **`1`（必须能看见！）** 否则模型不知道你在问啥 | **`1`（可见，受因果掩码约束）** | **`0`（彻底屏蔽）** |
| **`labels`（Loss Masking）** | **计算 Loss（反向传播）** | **`-100`（遮住，不算 Loss）** | **真实 Token ID（算 Loss，含 `EOS`！）** | **`-100`（忽略）** |

一句话总结：**问题部分在“读题”时（前向传播）全都能看见，只是在“打分改错”时（算 Loss）不算分！**

### 为什么要只算回答部分的 Loss？（3 个硬核原因）

1. **不学没用的“复述提问”**：我们的目标是让模型学会“怎么答”，而不是让模型花权重去背“用户可能会问什么问题”。
2. **防止长 Prompt 稀释回答的梯度**：想象一条“总结一篇 2000 字文章，输出 50 字摘要”的数据。如果整条序列全算 Loss，**97.5% 的 Loss 都在拟合那 2000 字原文**，真正该学的 50 字摘要几乎被淹没，模型根本学不会总结！
3. **精准训练“回答内容 + 停止时机”**：回答末尾的结束标记 **`<|im_end|>`（EOS）也必须保留在 Loss 里**，否则模型只学会了怎么说，没学会什么时候闭嘴，聊天时会一直喋喋不休停不下来。

---

## 四、对照 MiniMind 源码：看懂 `SFTDataset` 完整流水线

打开本项目 [lm_dataset.py](../dataset/lm_dataset.py) 中的 `SFTDataset`，上面讲的所有概念都在代码里一一对应：

```python
# 1. 预先 tokenize 定位锚点：找到每段 assistant 回复的起点和终点
self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
```

每条样本经过 `__getitem__` 的 **5 步处理**：

1. **随机注入 System Prompt（`pre_processing_chat`）**：若首条不是 `system`，以 `20%` 概率随机插入一条中/英文系统提示词，让模型同时泛化“有/无 system prompt”两种场景。
2. **渲染对话模板（`create_chat_prompt`）**：调用 `tokenizer.apply_chat_template(..., add_generation_prompt=False)`，把 `conversations` 渲染成标准 ChatML 字符串（同时兼容 Function Calling 的 `tools` 字段）。
3. **清理空思考块（`post_processing_chat`）**：95% 概率删除多余的 `<think>\n\n</think>\n\n`，防止模型学到“无意义空思考”的坏习惯。
4. **Tokenize 与右侧 Padding**：截断到 `max_length`，不足部分补 `pad_token_id`，并同步构造 `attention_mask = (input_ids != pad_token_id).long()`。
5. **生成稀疏标签（`generate_labels` —— 核心 Loss Masking！）**：
   - 先把 `labels` 全部初始化为 **`-100`**（默认全部遮住）；
   - 用滑动窗口扫一遍 `input_ids`，每找到一次 `bos_id`（`<|im_start|>assistant\n`），就向后扫描直到匹配 `eos_id`（`<|im_end|>\n`）；
   - **只把 `[start, end + len(eos_id))` 这一段回复内容（包含结尾 EOS）的 `labels` 填回真实 Token ID**；
   - 继续往后扫描，因此**天然支持多轮对话**（第 1 轮答、第 2 轮答、第 3 轮答都会算 Loss，中间穿插的每一轮 `user` 提问全部被 `-100` 遮住！）。

### 多轮对话 Loss Masking 直观示例

```text
Token 序列：  <|im_start|>user\n 你好 <|im_end|>\n <|im_start|>assistant\n 你好！有什么可以帮你？ <|im_end|>\n <|im_start|>user\n 宫保鸡丁怎么做？ <|im_end|>\n <|im_start|>assistant\n 先把鸡肉切丁... <|im_end|>\n <PAD> <PAD>
labels 取值：    -100      -100  -100    -100           -100               [真实ID...算Loss]        [算Loss]          -100      -100      -100       -100            -100              [真实ID...算Loss]   [算Loss]   -100  -100
```

> 可以把 `lm_dataset.py` 里 `SFTDataset.__getitem__` 注释掉的那段 `# === 调试打印 ===` 打开跑一条样本，肉眼对照 `X ---> Y label=...`，瞬间就能把“错位预测 + `-100` 掩码”彻底看通透！

---

## 五、SFT 实战中的 4 条避坑经验

1. **数据质量 >> 数据数量**：
   - Pretrain 靠海量语料堆知识，SFT 靠精选数据塑行为。如果 SFT 数据里混入大量错别字、胡言乱语、逻辑混乱或格式不统一的回答，模型很快就会学坏。
2. **学习率要比 Pretrain 小得多**：
   - Pretrain 往往用 `5e-4` 级别大步学知识；SFT 通常用 `1e-5 ~ 5e-5` 级别小步精调，防止步子太大把 Pretrain 存下来的知识直接“洗白”（灾难性遗忘）。
3. **训练 Epoch 不宜过多**：
   - 一般 `1 ~ 3` 个 Epoch 即可。Epoch 太多模型会死背 SFT 训练集，虽然训练 Loss 掉得很低，但一问训练集外的问题就变傻、回答僵硬重复。
4. **模板必须训练/推理 100% 一致**：
   - 训练时用什么特殊 Token（`<|im_start|>`、换行符 `\n`、`<think>` 标签），推理时必须用**一模一样的 `apply_chat_template`**。哪怕少了一个换行符，小参数模型（如 MiniMind）的回答质量都可能明显掉点！
