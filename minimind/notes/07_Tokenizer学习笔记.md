# Tokenizer 学习笔记

**从零训练模型可以复用现成的 Tokenizer。** 在 MiniMind 上做第一次预训练，先沿用项目自带的分词器，随机初始化模型权重。若要继续训练已有模型，优先加载该检查点配套的分词器。

## 一、词表已经有了，还需要 Tokenizer 做什么？

假设词表里同时有「喜」「欢」「喜欢」。字典能查到这三项的编号，但拿到「我喜欢打篮球」时，还需要决定把「喜欢」切成几块。

| 组件 | 做什么 | 以本项目为例 |
|---|---|---|
| Token | 分词得到的一个单位 | 「喜欢」可以是一个 Token |
| Vocabulary（词表） | 记录 Token 和整数 ID 的对应关系 | 「喜欢」对应 3045 |
| Tokenizer（分词器） | 按规则切分、编码，也能把 ID 序列解码为文本 | `encode`、`decode` |
| Embedding（词嵌入层） | 按 ID 取出可训练的浮点向量 | 取权重矩阵第 3045 行 |

回看 [Assignment 00](../../Transformer/Assignments/00_python.ipynb)，`text.split()` 决定在哪儿切，`table.get(...)` 负责查编号。两步合起来就是一个简单的编码器。MiniMind 用字节级 BPE 处理没有空格的中文。

## 二、用本地分词器实测

在 `minimind/` 目录下运行。只读取 [tokenizer.json](../model/tokenizer.json)，无需加载模型权重。

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_file("model/tokenizer.json")
print(tok.get_vocab_size())  # 6400，含特殊 Token

for text in ["鸡你太美", "唱跳篮球", "我喜欢打篮球"]:
    ids = tok.encode(text, add_special_tokens=False).ids
    print(text, ids, len(ids))
    assert tok.decode(ids) == text
```

| 原文 | Token ID | 序列长度 T |
|---|---|---:|
| 鸡你太美 | `[4437, 441, 2179, 1279]` | 4 |
| 唱跳篮球 | `[1719, 145, 4724, 2613, 142, 1143]` | 6 |
| 我喜欢打篮球 | `[463, 3045, 1642, 2613, 142, 1143]` | 6 |

同样是四个汉字，前两句的 Token 数不同。**输入变化会影响 T，词表大小 V 仍为 6400。** 具体 ID 取决于分词器版本。

```python
print(tok.decode([3045]))       # 喜欢
print(tok.decode([2613, 142]))  # 篮
```

字节级分词允许一个 Token 只覆盖某个汉字的一部分字节。单独解码这些片段可能出现 `�`，应把完整 ID 序列一起解码。

## 三、BPE 怎么学会切分？

用汉字简化演示。假设语料只有「我喜欢篮球」「他喜欢足球」「喜欢音乐」，相邻的「喜 + 欢」出现 3 次。

1. 统计相邻单位对的频率，优先合并高频对，例如「喜 + 欢 → 喜欢」。
2. 将新单位加入词表，记录合并顺序，重新统计相邻对。
3. 重复直到达到目标词表大小或没有可合并的候选。编码新文本时沿用学好的规则。

实际的 Byte-level BPE 从字节表示出发。训练 BPE 主要靠频率统计。训练 Transformer 则通过反向传播学习权重。陌生词可以继续拆成更小的单位，正常推理不会临时扩充词表。详见 [Hugging Face BPE 教程](https://huggingface.co/learn/llm-course/en/chapter6/5)。

## 四、从 Token ID 到下一个词的预测

以「鸡你太美」为例，假设 `max_length=8`。[特殊符号配置](../model/tokenizer_config.json) 中 BOS 为 `<|im_start|>`（1），EOS 为 `<|im_end|>`（2），PAD 为 `<|endoftext|>`（0）。

```text
位置              0     1    2     3     4    5     6     7
内容             BOS    鸡   你    太    美   EOS   PAD   PAD
input_ids         1  4437  441  2179  1279   2     0     0
labels            1  4437  441  2179  1279   2  -100  -100
attention_mask    1     1    1     1     1   1     0     0
```

[PretrainDataset](../dataset/lm_dataset.py#L81) 读取每条记录的 `text`，预留两个位置添加 BOS 和 EOS，再右侧补齐。`-100` 是损失函数忽略的标签值，不能当成 Token ID 查 Embedding。

[模型的 forward](../model/model.py#L719) 在计算交叉熵前完成错位：

```python
shift_logits = logits[..., :-1, :]  # [B, T-1, V]，去掉最后位置的预测
shift_labels = labels[..., 1:]      # [B, T-1]，去掉第一个标签
```

这样读到「鸡」的位置就用「你」作正确答案，读到「美」的位置预测 EOS。和 [Assignment 01](../../Transformer/Assignments/01_tensor.ipynb) 手动切出 inputs、targets 的目标相同。**MiniMind 已在模型内错位，数据集里不要再移一次。**

| 阶段 | Shape | 含义 |
|---|---|---|
| Token ID | [B, T] | 每个位置一个编号 |
| Embedding 和 Transformer 输出 | [B, T, D] | 每个位置 D 个特征 |
| LM Head 输出 logits | [B, T, V] | 每个位置给 V 个候选 Token 打分 |

这里的 V 表示词表大小。注意力 Q、K、V 中的 V 是 Value 张量，参与注意力加权求和。

[本项目模型](../model/model.py#L687) 默认 D = 512、V = 6400。Embedding 和 LM Head 共享权重，共有 `6400 × 512 = 3,276,800` 个权重。若改用 10 万词表，仅这张表就需要 5120 万个参数。选型时应同时看词表占用和相同语料编码后的长度。

## 五、复用还是自己训练？

| 场景 | 建议 |
|---|---|
| 从零训练小模型 | 可以直接复用 MiniMind 的分词器。加载分词器不会加载模型权重。 |
| 继续预训练、SFT、LoRA | 使用原检查点配套的分词器。即使词表大小相同，同一个 ID 也可能代表不同文本。 |
| 新语言或特殊领域从零训练 | 先用代表性语料比较候选分词器的 Token 数、截断比例和解码结果。切分过碎时再考虑自训。 |

**复用案例**　Hugging Face 训练 SmolLM3 时，对比目标语言上的分词效率与词表开销，最终采用 Llama 3 的分词器。见 [Smol Training Playbook 的 Tokenizer 选型](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook/blob/126a052d89d2d7c4b4edb9093f821eb4461c4443/app/src/content/article.mdx#L431)。

**自训案例**　初代 DeepSeek LLM 使用约 24 GB 多语言语料训练分词器，得到 100,000 个普通 Token，另加 15 个特殊 Token。24 GB 指分词器训练样本量。见 [DeepSeek LLM 技术报告](https://arxiv.org/pdf/2401.02954#page=5)。

复用其他模型的分词器时可以只加载 Tokenizer：

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
print(len(tokenizer))  # 包括新增 Token
print(tokenizer.encode("我喜欢打篮球", add_special_tokens=False))
```

上例首次运行需要联网。替换 MiniMind 分词器时，核对模型词表维度能覆盖全部 ID，检查 BOS、EOS、PAD 和对话模板，重新编码旧数据。保存模型时一起保存对应分词器及配置。

## 六、公开语料怎么选？

| 来源 | 适合做什么 |
|---|---|
| [MiniMind 数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main) | 预训练先看 `pretrain_t2t_mini.jsonl`，对话微调再看 SFT 文件。 |
| [中文 Wikipedia](https://huggingface.co/datasets/0xDing/wikipedia-cn-20230720-filtered) | 练习中文分词和语料清洗。正文在 `completion` 字段。 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 抽样比较多语言网页文本的分词效率。 |

[本地训练脚本](../trainer/train_pretrain.py#L216) 默认读取 `dataset/pretrain_hq.jsonl`。下载其他版本后用 `--data_path` 指定文件，并确认每行有 `text` 字段，例如 `{"text": "我喜欢打篮球"}`。文件名相近也要先检查字段。公开可下载不代表允许任意用途，使用前核对数据集及上游来源的许可。
