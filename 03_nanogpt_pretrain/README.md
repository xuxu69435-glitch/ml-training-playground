# 03 - 纯 PyTorch 从零手搓大模型 nanoGPT（预训练全流程）

[![Open In Colab (EN)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/03_nanogpt_pretrain/colab_run.ipynb)
[![Open In Colab (中文)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/03_nanogpt_pretrain/colab_chinese.ipynb)

本项目参考 Andrej Karpathy 经典教学仓库 [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（MIT License），**100% 纯 PyTorch 从零手写、零黑盒训练框架**，用不到 260 行核心模型代码完整复现了与 GPT-2 同源的 Decoder-only Transformer 预训练全链路，并支持通过 `--cpu-cores`（Colab 可视化滑块）自由调节多核分词与数据加载的 CPU 核心数量。

> **核心复现成果**（NVIDIA L4、`BF16` + `torch.compile` + 自定义 `10/12` CPU 核心）：
> - **字符级莎士比亚 GPT (`10.75M`)**：仅耗时 **2.4 分钟**即达到 **`Best Val Loss = 1.4718`（`PPL = 4.36`）**，追平 Karpathy 原仓经典基线；
> - **真实 GPT-2 BPE 词表故事大模型 (`51.06M`)**：10 核 2 秒切完 2,652 万 Token，仅 **15.1 分钟**（处理 6,554 万 Token）即将困惑度从纯随机 **`57,223.88`** 压缩至 **`6.43`**（`Val Loss = 1.8612`，几乎零过拟合），能写出结构完整的原创英文童话故事；
> - **独立中文汉字级 GPT (`27.87M`)**：流式拉取 12 万篇 `pretrain_t2t_mini.jsonl`（5,002 常用汉字表），12.9 分钟处理 9,830 万汉字（`Val Loss = 3.4544` / `PPL = 31.64`），实测了 `『我爱猫猫』` Top-10 概率大转盘、清晰汉字坐标轴注意力热力图，并直观暴露了**预训练数据拼接跳戏**与**小模型幻觉**的真实机理！

---

## 一、实验结果与对照分析

全部 5 组实验统一运行在 **NVIDIA L4 (24GB, 12 vCPU)**、手动配置 **`CPU_CORES = 10`**、`BF16` 混合精度、`torch.compile=True`、`seed=42`：

| 实验名称 | 数据集 | 参数量 | 结构 (L/H/C) | 上下文 T | 处理 Token | Best Val Loss | Best PPL | 吞吐速度 | 耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shakespeare_small`** | `shakespeare_char` (65) | 10.75M | L6/H6/C384 | 256 | 32.77M | **1.4718** *(Step 1600)* | **4.36** | 228,606 tok/s | 143s (2.4m) | 1.58 GB |
| `shakespeare_short_ctx` | `shakespeare_char` (65) | 10.67M | L6/H6/C384 | 64 | 8.19M | 1.5410 *(Step 2000)* | 4.67 | 159,534 tok/s | 51s (0.9m) | 0.52 GB |
| `shakespeare_tiny` | `shakespeare_char` (65) | 0.43M | L2/H2/C128 | 256 | 32.77M | 1.8425 *(Step 2000)* | 6.31 | 1,057,344 tok/s | 31s (0.5m) | 0.24 GB |
| **`tinystories_gpt50m`** | `tinystories_bpe` (50,304) | **51.06M** | L8/H8/C512 | 256 | **65.54M** | **1.8612** *(Step 2000)* | **6.43** | 72,402 tok/s | 905s (15.1m) | 8.62 GB |
| **`chinese_gpt28m`** | `chinese_hq_char` (5,002) | 27.87M | L8/H8/C512 | 256 | **98.30M** | 3.4544 *(Step 2700)* | 31.64 | 126,739 tok/s | 776s (12.9m) | 3.40 GB |

### 1. Part A：莎士比亚三组对照实验（Scaling Law 与上下文窗口）
![Shakespeare Ablation Comparison](./assets/shakespeare_comparison.png)

### 2. Part B：51M 真实 GPT-2 BPE 故事模型预训练曲线（零过拟合）
![TinyStories 51M Curves](./assets/tinystories_gpt50m_curves.png)

### 3. Part C：28M 中文汉字级 GPT 预训练曲线与全汉字注意力热力图
![Chinese 28M Curves](./assets/chinese_gpt28m_curves.png)

**中文汉字级（`chinese_gpt28m`，输入 `"我爱猫猫，它最喜欢吃小鱼！"`）**：`Layer 7 - Head 0` 中读到 `吃` 时回看主语 `猫`、读到 `鱼` 时回看动词 `吃`；`Head 1` 精准锁定句首 `我` 与逗号分句锚点 `，`。
![Chinese Attention Heatmap](./assets/chinese_attention_heatmap.png)

### 4. X 光透视英文 GPT 大脑：因果自注意力热力图

**字符级（`shakespeare_small`，输入 `"ROMEO:\nO, speak again!"`）**：右上角严格纯黑（防偷看未来词）；`Layer 5 - Head 3` 在读到 `again` 末尾 `n` 时跨越 14 个字符死盯句首感叹词 `'O'` 以预测感叹号 `!`；`Head 1` 自动学会追踪行首 `R`（Attention Sink）。
![Shakespeare Attention Heatmap](./assets/shakespeare_attention_heatmap.png)

**词级（`tinystories_gpt50m`，输入 `"Once upon a time, a little robot wanted to fly."`）**：`Layer 7 - Head 0` 中动词 `wanted / to / fly` 全部亮起橙色回指主语 `little robot`。
![TinyStories Word-Level Attention Heatmap](./assets/tinystories_attention_heatmap.png)

---

## 二、真实生成进化记录（从火星乱码到流畅童话故事）

### 1. `tinystories_gpt50m` 训练过程进化（Prompt: `"Once upon a time, a little robot "`）
- **Step 0 (`Val Loss: 10.95 | PPL: 57,223`)**：
  > `Once upon a time, a little robot  AM WarsYeah Destroyer rebuilt Historically youth ----- inherited Round Conor staying Journalists Uncommon antibiotics...`
- **Step 1000 (`Val Loss: 2.07 | PPL: 7.90`)**：
  > `Once upon a time, a little robot \n One day, the robot found a big, soft ball. The robot was very happy. It wanted to throw it with its beep. So, the robot moved it faster and faster...`
- **Step 2000 (`Val Loss: 1.86 | PPL: 6.43`)**：
  > `Once upon a time, a little robot lived in a big city. The robot was very happy and loved to play with the other children. One day, the robot saw the other side of the city...`

### 2. 温度参数（`Temperature`）实测对比
Prompt: `"Once upon a time, a curious little cat found a shiny blue key in the garden."`
- **`T = 0.3`（保守稳定）**：情节规整但句式偏重复，完结后精准输出 `<|endoftext|>` 切入下一篇故事。
- **`T = 0.8`（黄金平衡）**：*“The cat wanted to unlock it... a kind little girl came... She took the key and unlocked the door... The girl and the cat walked together in the garden... The end.`<|endoftext|>`”* —— 起承转合自然完整！
- **`T = 1.3`（高温放飞）**：脑洞大开但出现角色名漂移（`Lily` 窜成 `Anna`）与魔幻句（*“When her mommy arrived back into the tree, she saw that the food smelled terrible.”*）。

### 3. 中文 28M 实测：概率大转盘验证 & 真实“跳戏/幻觉”案例分析
- **输入 `『我爱猫猫』` 的下一字 Top-5 实测概率大转盘**：`『。』(33.54%)`、`『，』(27.16%)`、`『咪』(10.58%)`、`『！』(4.56%)`、`『的』(4.06%)` —— Top-10 全部是自然合理的中文衔接字，零乱码！
- **为什么中文续写会“聊着小猫突然跳去教人做 200℃ 巧克力蛋糕”并把《无间道》编成美国探险片？**
  1. **数据分布决定输出习惯（Garbage In, Garbage Out）**：`pretrain_t2t_mini.jsonl` 本身由大量短问答拼接而成，去除对话边界标记后，纯预训练续写模型学到了“写两句就换一个新问题自问自答”的规律；
  2. **28M 规模与经典幻觉（Hallucination）**：参数量仅为 Qwen-7B 的 `1/250`，虽在 12.9 分钟内学会了流畅中文文法、列 1-2-3-4 烘焙步骤与“面粉/鸡蛋/牛奶/200℃”等高频常识，但远远装不下《无间道》的具体事实剧情，被迫胡编凑句；
  3. **这也直接印证了 SFT 监督微调（项目 04）与大底座 LoRA 微调（项目 05）的核心价值**：预训练只是让模型学会“往后接龙”；要让模型真正听懂人类提问并在回答结束时停住，需要 **SFT 对话微调**！

---

## 三、复现洞察与核心笔记

1. **为什么“预测下一个词”就能逼出语法与逻辑？**
   - 语言模型无法靠死记硬背应付未见过的验证集；为了压低交叉熵扣分（Loss），它被迫逐层学出字母频率 → 单词拼写 → 剧本格式 → 长距离语法依赖（如 `Head 3` 盯住句首 `'O'` 预测感叹号）。
2. **为什么语言模型 Val Loss 不会降到 `0.00`？**
   - 人类语言天然存在多种合理续写（例如 `"我爱猫猫"` 后接 `"，"`、`"的"`、`"吃"` 均合理），因此 `PPL = 4.36 ~ 6.43` 直观表示模型已将数万词表压缩到平均只需在 4~6 个最合理候选中转盘抽样。
3. **Scaling Law 与 Context Window 实证**：
   - 同样 `T=256`，参数量从 `0.43M` 提升至 `10.75M`（25×），Val Loss 从 `1.8425` 骤降至 `1.4718`（文本从频频拼错词进化到标准莎士比亚古英语）；
   - 同样 `10.7M` 参数，将上下文窗口从 `256` 截断为 `64`，Val Loss 立刻恶化至 `1.5410`。
4. **工程性能要点**：
   - **`--cpu-cores` 自由调节**：10 核 CPU 并行运行 OpenAI `tiktoken` GPT-2 BPE 分词，仅 **2 秒**即完成 12 万篇故事（2,652 万 Token）预处理；
   - **`BF16` + `torch.compile` + FlashAttention**：L4 上字符级模型峰值吞吐达 `338K tok/s`（迷你版 `3.26M tok/s`），51M 词表模型达 `83K tok/s` 且显存仅 `8.62 GB`。

---

## 四、核心文件与快速运行

- [model.py](./model.py)：纯 PyTorch 手写 `CausalSelfAttention`、`MLP`、`Block`、`GPT` 及自回归 `generate()`。
- [prepare_data.py](./prepare_data.py)：支持 `shakespeare_char` 与 `tinystories_bpe` 多核并行分词与 `memmap uint16` 落盘。
- [train.py](./train.py)：纯手写现代 LLM 预训练循环（支持 `--cpu-cores`、梯度累积、`BF16`、梯度裁剪、Warmup Cosine LR、`--compile`）。
- [visualize.py](./visualize.py)：注意力热力图、多实验对比曲线与进化样本可视化。

```bash
# 示例：使用 10 核 CPU 准备数据并预训练 51M 故事大模型
python 03_nanogpt_pretrain/prepare_data.py --dataset tinystories_bpe --cpu-cores 10 --max-train-stories 120000
python 03_nanogpt_pretrain/train.py --exp-name tinystories_gpt50m --dataset tinystories_bpe --preset medium \
    --block-size 256 --batch-size 64 --grad-accum-steps 2 --max-iters 2000 --cpu-cores 10 --compile
```

---

## Reference & Credits

- Original Repo: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (MIT License)
- Papers: Vaswani et al. (*Attention Is All You Need*, 2017); Radford et al. (*GPT-2*, 2019); Eldan & Li (*TinyStories*, 2023)
