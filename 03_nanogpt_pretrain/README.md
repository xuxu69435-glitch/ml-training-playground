# 03 - 纯 PyTorch 从零手搓大模型 nanoGPT（预训练全流程）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/03_nanogpt_pretrain/colab_run.ipynb)

本项目参考 Andrej Karpathy 经典教学仓库 [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（MIT License），**完全不使用任何黑盒大模型训练框架**，用不到 260 行纯 PyTorch 代码从零手写完整 GPT（Decoder-only Transformer），完整复现从 **Tokenization → 词嵌入 → 多头因果自注意力（`Q, K, V` + FlashAttention）→ 残差连接 → 预测下一个词 Loss → 梯度累积与 `bf16` 混合精度预训练 → 自回归文本生成** 的现代大模型底层全链路。

---

## 一、无缝衔接项目 01：大模型训练到底和 ResNet 有何不同？

| 维度 | 项目 01：ResNet-18 图像分类 | 项目 03：nanoGPT 大语言模型 |
| :--- | :--- | :--- |
| **输入矩阵** | `[B, 3, 32, 32]` 像素亮度矩阵 | `[B, T]` 文本 Token 编号 → 查表变成 `[B, T, C]` 语义向量矩阵 |
| **核心计算积木** | `Conv2d`（3×3 小放大镜扫局部像素）+ 残差相加 | **`CausalSelfAttention`**（每个词用 `Q, K, V` 向前面所有词打分汇总信息）+ 残差相加 |
| **监督标签 `y`** | 人工标注的类别（猫/狗） | **无需人工标注！** 直接把原文右移 1 位作为标签（让模型靠前文猜“下一个词”） |
| **输出矩阵** | `[B, 10]`（10 个类别打分） | `[B, T, vocab_size]`（每个位置对整个词表的打分，如 65 个字符或 50,257 个词） |
| **训练循环** | 5 步训练循环 + `FP16` | **一模一样的 5 步训练循环** + `BF16` + 梯度累积 + 梯度裁剪 + Warmup 余弦退火 |
| **核心指标** | `Loss` & `Accuracy` | **`Val Loss`** & **`Perplexity`（困惑度 `exp(Loss)`，越小越流畅）** & **`tok/s`** |

---

## 二、核心代码结构

- [model.py](./model.py)：纯 PyTorch 手写 `CausalSelfAttention`、`MLP`、`Block` 与 `GPT`（支持 FlashAttention 加速与 `return_attns=True` 导出注意力热力图）。
- [prepare_data.py](./prepare_data.py)：支持两套语料——极简字符级 `shakespeare_char`（65 字符）与真实 OpenAI GPT-2 BPE 词表 `tinystories_bpe`（50,257 词），支持按 `--cpu-cores` 多核并行分词存为高速 `memmap uint16` 文件。
- [train.py](./train.py)：完整手写大模型预训练引擎，支持自由调节 `--cpu-cores`（同时控制 `DataLoader` 进程数与 PyTorch CPU 线程）、`bf16`、`--compile`（`torch.compile` 软件超频）、梯度累积与中途文本进化采样。
- [visualize.py](./visualize.py)：绘制因果自注意力下三角热力图、多实验 Loss/Perplexity 对比图与文本进化展示。

---

## 三、快速运行

### 方式 1：Google Colab（推荐，支持可视化滑块自由调节 CPU 核心数）
点击顶部 **Open in Colab** 徽章，按顺序运行 [colab_run.ipynb](./colab_run.ipynb)：
- 在 **Step 0** 拖动 `CPU_CORES` 滑块即可自由设定使用的 CPU 核心数（设 `0` 则自动使用 `总核数 - 4`）。
- **Step 2** 先做 X 光透视，把文字 → Token ID → 错位标签 `(x, y)` → 因果掩码全打印看透再开训！

### 方式 2：命令行运行（示例均使用 `--cpu-cores 8`，可按需自由修改）

```bash
# 1. 准备数据（莎士比亚字符级 & TinyStories 真实 BPE 词表）
python 03_nanogpt_pretrain/prepare_data.py --dataset shakespeare_char --cpu-cores 8
python 03_nanogpt_pretrain/prepare_data.py --dataset tinystories_bpe --cpu-cores 8 --max-train-stories 120000

# 2. Part A：莎士比亚字符级 GPT 3 组原理对照实验
python 03_nanogpt_pretrain/train.py --exp-name shakespeare_small     --dataset shakespeare_char --preset small --block-size 256 --max-iters 2000 --cpu-cores 8 --compile
python 03_nanogpt_pretrain/train.py --exp-name shakespeare_tiny      --dataset shakespeare_char --preset tiny  --block-size 256 --max-iters 2000 --cpu-cores 8 --compile
python 03_nanogpt_pretrain/train.py --exp-name shakespeare_short_ctx --dataset shakespeare_char --preset small --block-size 64  --max-iters 2000 --cpu-cores 8 --compile

# 3. Part B：真实 GPT-2 BPE 词表故事大模型预训练 (~51M 参数)
python 03_nanogpt_pretrain/train.py --exp-name tinystories_gpt50m --dataset tinystories_bpe --preset medium --block-size 256 --batch-size 64 --grad-accum-steps 2 --max-iters 2000 --cpu-cores 8 --compile
```

---

## 四、实验记录与对照结果

> 完成 Colab 实验后，将 4 组实验的真实 Loss、Perplexity、吞吐速度与注意力热力图回填到此处。

| 实验名称 | 数据集 | 参数量 | 结构 (L/H/C) | 上下文 T | Best Val Loss | Best PPL | 吞吐速度 | CPU核心 | 耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `shakespeare_small` | `shakespeare_char` | 10.74M | L6/H6/C384 | 256 | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `shakespeare_tiny` | `shakespeare_char` | 0.44M | L2/H2/C128 | 256 | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `shakespeare_short_ctx` | `shakespeare_char` | 10.67M | L6/H6/C384 | 64 | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `tinystories_gpt50m` | `tinystories_bpe` | ~51.1M | L8/H8/C512 | 256 | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |

---

## 五、复现观察与踩坑笔记

- *(实验完成后记录：字符级 vs 真实 BPE 词表的本质差异、Scaling Law 规模缩放对比、上下文窗口 `64 vs 256` 影响、`temperature` 采样温度体验等。)*

---

## Reference & Credits

- Original Repo: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (MIT License)
- Papers:
  - Vaswani et al., *Attention Is All You Need* (NeurIPS 2017)
  - Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, OpenAI 2019)
  - Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023)
