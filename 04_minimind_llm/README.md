# 04 · MiniMind 中文小模型全流程手搓（Pretrain → SFT → DPO）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/04_minimind_llm/colab_run.ipynb)

本目录从零用 **纯 PyTorch（零黑盒训练框架）** 复现并升级了经典开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的核心思想：用约 **28.6M 参数**、专属 **6,400 中文 BPE 分词器**，在一张 Colab L4 / A100 显卡上完整走通现代大语言模型诞生的**全部三个阶段**：

1. **Stage 1 · Pretrain（预训练）**：在中文语料上学习词块续写，先学会中文语法与常识；
2. **Stage 2 · SFT（指令微调）**：引入 ChatML 对话模板与 **`-100` 助手掩码（Loss Masking）**，让模型只对回答和停嘴符 `<|im_end|>` 算分，彻底治好“自言自语、答非所问、胡乱跳戏”；
3. **Stage 3 · DPO（直接偏好对齐）**：同时运行「徒弟模型 Policy」和「冻结导师模型 Ref」，用核心 3 行公式拉高好回答（`chosen`）概率、压低差回答（`rejected`）概率，让回答更符合人类审美。

---

## 一、相比项目 03（GPT-2），本次架构完成了哪些现代升级？

现代开源主流大模型（Llama-3 / Qwen-2.5 / DeepSeek / Gemma）已经告别了 2019 年的 GPT-2 结构，本项目的 [`model.py`](./model.py)（仅 ~290 行）完整手写了以下 **4 大现代核心组件**：

| 演进维度 | 项目 03 (`nanoGPT` / GPT-2) | 项目 04 (`MiniMind` / 现代架构) | 一句话通俗好处 |
| :--- | :--- | :--- | :--- |
| **分词方式** | 中文单字切分（或英文 GPT-2 BPE） | **自训专属 6,400 中文 BPE 分词器** | 常用词（如“人工智能”、“小猫”）直接合体为 1 个 token，同样 512 窗口读的内容翻倍！ |
| **归一化层** | `LayerNorm` | **`RMSNorm`** | 省去减均值步骤，计算更快、数值更稳 |
| **位置编码** | 查固定位置表 `wpe` | **`RoPE`（旋转位置编码）** | 把 Q/K 按位置角度旋转，天然编码词与词的“相对距离” |
| **前馈网络** | 普通两层 MLP + GELU | **`SwiGLU`** 门控前馈网络 | 多了一道 `SiLU(gate)` 信息阀门，同参数下理解力更强 |
| **注意力机制** | 多头注意力 `MHA` (H=KV) | **分组查询注意力 `GQA` (8 Q 共享 2 KV)** | 4 个提问头共享 1 组记忆头，推理显存暴降 4 倍 |

---

## 二、为什么需要「预训练 → SFT → DPO」三部曲？

| 阶段 | 代码文件 | 数据长什么样？ | 模型学到什么？ | 形象比喻 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 · Pretrain** | [`train_pretrain.py`](./train_pretrain.py) | 连续中文百科/文章语料 | 预测下一个词块（全序列算 Loss） | **通读十万本书的书呆子**：会说人话，但问一句能自说自话扯到做蛋糕 |
| **Stage 2 · SFT** | [`train_sft.py`](./train_sft.py) | `<\|im_start\|>user\n...<\|im_end\|>\n<\|im_start\|>assistant\n...<\|im_end\|>` | **用户提问全标 `-100` 忽略**，只算助手回答 + `<\|im_end\|>` 的 Loss | **参加客服岗前培训**：知道人家问什么答什么，答完立刻闭嘴 |
| **Stage 3 · DPO** | [`train_dpo.py`](./train_dpo.py) | 同一个问题的 `(好回答 chosen, 差回答 rejected)` | 对比可训练 Policy 与冻结 Ref，拉大好/差回答的隐式奖励差 | **名师一对一点评打分**：既变礼貌贴心，又被老导师拉住不至于忘本 |

---

## 三、目录结构

```text
04_minimind_llm/
├── model.py              # 28.6M 现代架构（RMSNorm + RoPE + SwiGLU + GQA + -100 ignore_index）
├── prepare_data.py       # 流式拉取三阶段中文数据 + 多核现训 6,400 中文 BPE 分词器
├── train_pretrain.py     # Stage 1：中文预训练（BF16 + torch.compile + 自定义 --cpu-cores）
├── train_sft.py          # Stage 2：ChatML 指令微调（手写 -100 Loss 掩码，零黑盒）
├── train_dpo.py          # Stage 3：纯 PyTorch DPO 偏好对齐（Policy vs Frozen Ref）
├── visualize.py          # 三阶段同题拷问对比 + 全景训练看板绘制
├── colab_run.ipynb       # Google Colab 一键全流程实战 Notebook（含可视化 CPU 核数滑块）
├── assets/               # 训练曲线与三阶段看板 PNG
└── results/              # 轻量 JSON 指标与三阶段问答快照
```

---

## 四、快速运行（全部支持自由调节 `--cpu-cores`）

> 所有脚本均支持 `--cpu-cores N` 参数（设为 `0` 时自动使用「总核心数 - 4」）；在 Colab 中直接拖动 Step 0 的 `CPU_CORES` 滑块即可。

```bash
# 0. 准备三阶段中文数据并现训专属 6,400 中文 BPE 分词器
python prepare_data.py --cpu-cores 10

# 1. Stage 1：预训练中文底座模型
python train_pretrain.py --max-iters 2000 --batch-size 32 --grad-accum-steps 2 --compile --cpu-cores 10

# 2. Stage 2：指令微调 SFT（在底座上接力训练）
python train_sft.py --init-from checkpoints/minimind_pretrain_best.pt --epochs 2 --batch-size 32 --grad-accum-steps 2 --compile --cpu-cores 10

# 3. Stage 3：DPO 偏好对齐（在 SFT 权重上接力训练）
python train_dpo.py --init-from checkpoints/minimind_sft_best.pt --epochs 2 --batch-size 16 --grad-accum-steps 2 --cpu-cores 10
```

---

## 五、三阶段实验结果记录（Colab 运行后回填）

| 阶段 | 实验名 | 核心目标 | 关键验证指标 | CPU核心 | 耗时 | 峰值显存 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Stage 1 · Pretrain | `minimind_pretrain` | 中文 BPE 续写底座 | *待 Colab 运行后回填* | - | - | - |
| Stage 2 · SFT | `minimind_sft` | ChatML + `-100` 问答微调 | *待 Colab 运行后回填* | - | - | - |
| Stage 3 · DPO | `minimind_dpo` | 人类好/差偏好对齐 | *待 Colab 运行后回填* | - | - | - |

---

## 六、参考与开源致谢

- 核心架构设计、三阶段训练范式与中文开源数据集参考自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0 License）及 Hugging Face 公开数据集 [jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
- 本目录全部代码（模型、分词器构建、预训练、SFT 掩码、DPO 对齐、可视化）均为面向原理教学独立从零编写的纯 PyTorch 实现。
