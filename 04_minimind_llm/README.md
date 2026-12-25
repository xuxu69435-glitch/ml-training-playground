# 04 · MiniMind 中文小模型全流程手搓（Pretrain → SFT → DPO）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/04_minimind_llm/colab_run.ipynb)

本目录从零用 **纯 PyTorch（零黑盒训练框架）** 复现并升级了经典开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的核心思想：用 **25.83M 参数**（权重共享后精确参数量 `25,829,888`）、专属 **6,400 中文 BPE 分词器**，在单张 Colab **G4（NVIDIA RTX PRO 6000 Blackwell 96GB）** 上仅用 **4.6 分钟** 完整走通了现代大语言模型诞生的**全部三个阶段**：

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

## 五、三阶段实验结果记录（Colab G4 · RTX PRO 6000 Blackwell 实测）

> 硬件环境：**NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM)** + **40 CPU Cores**，BF16 混合精度 + `torch.compile`，**三阶段全流程纯训练总耗时仅 277.3 秒（约 4.6 分钟）**。

| 阶段 | 实验名 | 训练规模 / 步数 | 关键验证指标 | 吞吐 / 峰值显存 | CPU核心 | 耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1 · Pretrain** | `minimind_pretrain` | `5,000` 步 (`163.84M` tokens) | Train Loss `2.3827` / Best Val Loss **`5.2070`** | `861,160 tok/s` / `3.56 GB` | 40 | `190.3s` |
| **Stage 2 · SFT** | `minimind_sft` | `2` epochs (`1,184` 步, `-100` 掩码) | Val SFT Loss `3.4068` → **`2.2853`** | `3.66 GB` | 40 | `46.5s` |
| **Stage 3 · DPO** | `minimind_dpo` | `2` epochs (`390` 步, `beta=0.1`) | Val Loss `0.6931` → **`0.5701`** / 偏好胜率 **`71.4%`** (Margin `+0.69`) | `5.79 GB` | 40 | `40.5s` |

### 三阶段全景训练看板

![MiniMind 三阶段全景训练看板](./assets/minimind_3stage_dashboard.png)

<details>
<summary>点击展开查看各阶段独立详细曲线（Pretrain / SFT / DPO）</summary>

#### Stage 1 · Pretrain 曲线
![Pretrain Curves](./assets/minimind_pretrain_curves.png)

#### Stage 2 · SFT 曲线
![SFT Curves](./assets/minimind_sft_curves.png)

#### Stage 3 · DPO 曲线
![DPO Curves](./assets/minimind_dpo_curves.png)

</details>

### 三阶段同台中文问答对比（节选，完整记录见 [`results/three_stage_samples.json`](./results/three_stage_samples.json)）

**测试问题：`如何保持健康的生活习惯？`**

- **Stage 1 · Pretrain（纯续写底座）**：答完几句后立刻**精神分裂跳戏**到下一道完全无关的指令：
  > 首先，您可以尝试做一些运动，例如散步、跑步或者打篮球……最后，记得保持良好的生活习惯，不要让压力过大或太过负担。**生成一个关于夏天的段落。夏天是一个充满热情的季节，人们可以享受到阳光、沙滩、游泳和冰淇淋……**
- **Stage 2 · SFT（ChatML + `-100` 掩码微调）**：彻底治好跳戏，能严格按 Markdown 分点作答：
  > 保持健康的生活习惯，可以从以下几个方面入手：  
  > 1. **均衡饮食**：确保摄入足够的蔬菜、水果、全谷物和蛋白质……  
  > 2. **充足睡眠**：保证每晚7-9小时的高质量睡眠……  
  > 3. **适量运动**：每天至少30分钟进行有氧运动，如散步、跑步、瑜伽等……
- **Stage 3 · DPO（偏好对齐）**：验证集上对“好回答 > 差回答”的判别胜率从随机 `50.0%` 提升至 **`71.4%`**（峰值 `72.0%`），奖励差持续拉大至 `+0.69`。

### 实验复盘与核心工程洞察

1. **SFT `-100` 掩码的立竿见影效果**：Pretrain 阶段模型在回答“感冒了应该注意什么”时会直接跳戏成讲程序员笑话和英文翻译；经过仅 46 秒的 ChatML + `-100` 掩码微调后，模型彻底锁定「回答用户问题」角色，不再乱接无关指令。
2. **Pretrain 阶段 Train Loss (`2.38`) 与 Val Loss (`5.21`) 存在差距的原因**：`pretrain_t2t_mini.jsonl` 原始文件按语料来源顺序排列，切分 98% / 2% 前未全局打乱（Shuffle），导致末尾 2% 验证集存在明显分布偏移（Domain Shift）；而在分布一致的 SFT 与 DPO 验证集上，Train/Val 曲线贴合收敛非常健康。
3. **数据蒸馏印记（Distillation Imprint）**：由于开源 SFT/DPO 数据包含大量 Qwen 生成的合成对话，哪怕 100% 从零随机初始化训练的 25.83M 小模型，在自我介绍时也会自然说出“我是 Qwen，阿里云开发的 AI 助手”——直观印证了 **“模型吃进什么数据，就会长出什么灵魂”**。
4. **为什么 25.83M 仍与现代商用 AI / 专业领域模型差距巨大？**
   - 代码骨架和三阶段流程已经与现代主流 LLM 完全对齐，但参数量（25.83M vs 7B~671B）与预训练数据量（164M vs 18T+ tokens）相差数个数量级，且喂的是通用杂烩语料，因此仍会出现小模型典型逻辑幻觉（如“减少睡眠时间让身体恢复健康”、“一只名叫小老鼠的小猫”）。
   - 这直接指向 **第五站（`05_llm_lora_grpo`）** 的真实工业落地路线：**站在开源强通用基座（7B/8B）肩膀上，用 LoRA 做垂直专业领域微调 + 用 GRPO 强化学习激发慢思考推理**！

---

## 六、参考与开源致谢

- 核心架构设计、三阶段训练范式与中文开源数据集参考自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0 License）及 Hugging Face 公开数据集 [jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
- 本目录全部代码（模型、分词器构建、预训练、SFT 掩码、DPO 对齐、可视化）均为面向原理教学独立从零编写的纯 PyTorch 实现。
