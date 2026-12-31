# 用 PyTorch 手写 Transformer

从 [00 · 把句子变成整数列表](00_python.ipynb) 开始。第一天可以只做三个 Python 热身。打印一个词、写一个函数、循环处理一个列表，全部通过后再试词表。

## 打开第一课

如果 VS Code 已有能导入 torch 的 Jupyter 内核，直接选它。否则，在项目根目录的终端用以下命令创建独立环境。首次安装需要联网，CPU 即可。

```bash
cd Transformer/Assignments
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch ipykernel
```

用装有 Python 和 Jupyter 扩展的 VS Code 打开 00_python.ipynb，在右上角选择本目录的 .venv/bin/python。第一格会打印 PyTorch 版本。若提示找不到 torch，先确认所选内核和安装位置一致。

## 练习顺序

| Notebook | 本课要完成的事 | 对应原笔记编号 |
| --- | --- | --- |
| [00_python](00_python.ipynb) | 把句子变成整数列表 | 1 |
| [01_tensor](01_tensor.ipynb) | 张量、矩阵乘法和梯度 | 3, 9 |
| [02_input](02_input.ipynb) | 查词表，给每个位置加坐标 | 1, 2 |
| [03_attention](03_attention.ipynb) | 从一次点积到带掩码的注意力 | 3, 5, 9 |
| [04_heads](04_heads.ipynb) | 拆头、合头与交叉注意力 | 4, 10 |
| [05_encoder](05_encoder.ipynb) | 手写 LayerNorm、FFN 和编码器层 | 6, 7 |
| [06_transformer](06_transformer.ipynb) | 解码器与完整 Transformer | 8, 10, 5 |
| [07_train](07_train.ipynb) | 让模型记住四对中英句子 | 9, 8 |
| [08_generate](08_generate.ipynb) | 从 BOS 开始逐词生成 | 8, 9, 10 |

## 每一课怎么做

1. 先看对应笔记的图和手算，暂时跳过笔记末尾的代码。运行示范格前，先猜输出的数值或形状。
2. 每道题先运行上面的例子，试着改一个输入，观察输出。接着在「轮到你」下方照着手敲，保留中文注释，把 pass 换成自己的实现。pass 是空操作，保留它常会让函数返回 None。下一格的 assert 类似单元测试，torch.testing.assert_close 允许浮点误差。
3. 自测失败时先打印 shape 和一行样本。重启内核后从头运行，排除遗留变量的影响。
4. 各课独立运行。后续课程自带前置组件，想用自己的实现时，把同名函数或类复制过去。第 06 课完成后，试着从空白格重写 forward，再对照架构图讲每根箭头。

## 读形状时用这张表

| 位置 | 形状 | 怎么读 |
| --- | --- | --- |
| 源句与目标输入 | B×S、B×T | B 句，源长 S，目标长 T |
| 目标词向量 | B×T×D | 每个位置 D 个特征 |
| 拆头后的目标 Q | B×H×T×K | H 个头，每头 K=D/H 维 |
| 交叉注意力权重 | B×H×T×S | 每个目标位置看哪些源词 |
| 输出 logits | B×T×V | 每个目标位置给 V 个候选词打分 |

教学版使用正余弦位置编码、Post-LN 和可堆叠的 Encoder–Decoder。默认每侧一层、两头、宽度 16，省略 dropout，位置表最多 64 个位置。输入采用右侧补齐，每句至少有一个有效词。四对样本用来验证训练与推理流程，无法据此判断真实翻译水平。
