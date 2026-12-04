# 01 - 纯 PyTorch 手写 ResNet-18 训练 CIFAR-10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/01_pytorch_cifar10/colab_run.ipynb)

本项目参考经典开源仓库 [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)（MIT License）进行从零重构，目标是**不使用任何高级训练框架封装**，用最干净的纯 PyTorch 代码彻底吃透深度学习模型训练的核心流程，并通过 5 组严格控制变量的对照实验建立算法调参与系统性能排查直觉。

> **核心复现成果**：使用纯 PyTorch 手写 ResNet-18（11.17M）+ 余弦退火学习率 + 混合精度 AMP，仅用 **100 Epochs（NVIDIA L4 耗时 17.5 分钟）**即在 CIFAR-10 测试集达到 **`94.78%`** 准确率（超越原仓库 README 标称的 ResNet-18 基线 `93.02%`）。

---

## 一、实验结果与对照分析

全部 5 组实验统一运行在 **NVIDIA L4 (24GB, 12 vCPU)**、固定随机种子 `seed=42`、`batch_size=128`、开启 FP16 混合精度（`--amp`）：

| 实验名称 | 模型 | 参数量 | 数据增强 | 优化器 / 调度器 | Epochs | Final Train Acc | Best Val Acc | Final Val Loss | 耗时 (L4) | 峰值显存 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet18_sgd_100ep`** | ResNet-18 | 11.17M | ✅ | SGD (0.1) + Cosine | 100 | 99.98% | **94.78%** *(Ep 97)* | **0.1999** | 1049.5s (17.5m) | 1.75 GB |
| `resnet18_adamw_50ep` | ResNet-18 | 11.17M | ✅ | AdamW (1e-3) + Cosine | 50 | 99.93% | **93.07%** *(Ep 45)* | 0.3888 | 573.5s (9.6m) | 1.80 GB |
| `resnet18_quick20` | ResNet-18 | 11.17M | ✅ | SGD (0.1) + Cosine | 20 | 96.98% | **91.94%** *(Ep 20)* | 0.2521 | 228.7s (3.8m) | 1.76 GB |
| `resnet18_no_aug_50ep` | ResNet-18 | 11.17M | ❌ | SGD (0.1) + Cosine | 50 | 100.00% | **87.28%** *(Ep 47)* | 0.4150 | 537.3s (9.0m) | 1.75 GB |
| `simple_cnn_50ep` | SimpleCNN | 0.62M | ✅ | SGD (0.1) + Cosine | 50 | 88.64% | **86.71%** *(Ep 50)* | 0.3938 | 512.6s (8.5m) | 0.20 GB |

### 1. 五组实验验证集曲线同框对比
![Experiments Comparison](./assets/experiments_comparison.png)

### 2. 最优基线训练全过程（`resnet18_sgd_100ep`，Val Acc `94.78%`）
![ResNet-18 100 Epochs Curves](./assets/resnet18_sgd_100ep_curves.png)

### 3. 测试集随机抽样预测可视化
![CIFAR-10 Predictions Sample](./assets/predictions_sample.png)

---

## 二、核心原理速查

### 1. PyTorch 标准 5 步训练循环
在 [train.py](./train.py) 的 `train_one_epoch` 中，每个 Batch 严格执行以下 5 步：

```python
optimizer.zero_grad(set_to_none=True)  # 1. 清空上一步残留梯度（PyTorch 默认累加梯度）
outputs = model(inputs)                # 2. 前向传播，[B, 3, 32, 32] -> [B, 10] logits
loss = criterion(outputs, targets)     # 3. 计算交叉熵损失（CrossEntropyLoss）
loss.backward()                        # 4. 反向传播，Autograd 一次性算出全部参数的 .grad
optimizer.step()                       # 5. 优化器沿负梯度方向同步微调全部参数
```

### 2. CIFAR-10 版 ResNet-18 的关键设计
详见 [model.py](./model.py)：
- **残差连接（Shortcut）**：`out = F.relu(F(x) + shortcut(x))`，为深层网络提供梯度回传高速通道，解决深层退化问题。
- **适配 `32x32` 小图**：去掉了 ImageNet 版本开头的 `7x7 stride=2` 卷积和 `MaxPool`，改用 `3x3 stride=1` 卷积，避免浅层过早丢失空间分辨率。
- **特征图逐级提炼规律**：空间分辨率逐级压缩（`32×32 → 16×16 → 8×8 → 4×4 → 1×1`），通道语义逐级丰富（`3 → 64 → 128 → 256 → 512`），最后通过 `(10, 512)` 线性权重矩阵输出 10 类打分。

---

## 三、复现洞察与工程踩坑笔记

1. **亲眼实证「过拟合 vs 欠拟合」**：
   - **过拟合（`resnet18_no_aug_50ep`）**：关闭 `RandomCrop + RandomHorizontalFlip` 后，模型从第 32 轮起把 5 万张训练图背到了 **`Train Acc = 100.00%`**，但测试集暴跌至 **`87.28%`**（比开增强低了整整 **7.5 个百分点**，`Val Loss` 翻倍至 `0.4150`）。
   - **欠拟合（`simple_cnn_50ep`）**：仅有 3 层无残差连接、0.62M 参数的小模型没有明显过拟合（Train `88.64%` vs Val `86.71%`），纯粹受限于模型容量天花板。
2. **Cosine Annealing LR 的“先抑后扬”效应**：
   - 在 `100ep` 实验中，第 50 轮时 `Val Acc` 仅约 `89%`（反而不如 `quick20` 第 20 轮的 `91.94%`），原因是第 50 轮时 `LR` 仍高达 `0.05`（而 `quick20` 第 20 轮已降至 `0.0006`）。
   - 前期保持较高学习率有助于跳出较浅的局部极小值；第 75 轮后当 `LR` 平滑降至 `0.015 → 0.0004` 时，曲线锯齿瞬间抚平，验证精度从 `89%` 一举冲破 **`94.78%`**。
3. **SGD + Momentum vs AdamW 的视觉训练差异**：
   - `AdamW`（蓝线）前 20 轮收敛极快、曲线非常平滑，但 20 轮后 `Val Loss` 轻度回升（最终 `0.3888` / `93.07%`）；
   - `SGD + Momentum`（红线）前期震荡明显、慢热，但后期泛化精度天花板更高（`0.1999` / `94.78%`）。
4. **用 `nvtop` + `top` 定位 DataLoader CPU 瓶颈**：
   - 跑 `ResNet-18` 时 L4 显卡 `GPU-Util` 达 **94%**、功耗跑满 **`71 / 72 W`**（尽管显存仅占 1.75 GB / 22.5 GB）；
   - 跑轻量 `SimpleCNN` 时 `GPU-Util` 降至 **9%**、`32W`，每轮仍耗时 `10.2s`；用 `top` 排查发现 12 核机器上仅启用了 2 个 `pt_data_worker`（均跑满 `97%~101%` CPU），主进程处于 `S`（Sleeping）等待状态。
   - **已优化**：[train.py](./train.py) 现已升级为默认按 CPU 核数自适应最高 **8 核心**（`min(8, os.cpu_count() or 2)`）并启用 `persistent_workers=True`。
5. **CIFAR-10 官方源偶发限速修复**：
   - `torchvision` 默认的多伦多大学服务器（`cs.toronto.edu`）偶发限速至 `~100 kB/s`（下载需近 30 分钟）；
   - **已优化**：[train.py](./train.py) 现内置带官方 MD5 校验的高速镜像优先下载逻辑，镜像异常时自动回退官方源。

---

## 四、快速运行

### 方式 1：Google Colab（推荐）
直接点击顶部 **Open in Colab** 徽章，按顺序运行 [colab_run.ipynb](./colab_run.ipynb) 即可复现全套流程（内置矩阵 X 光透视与卷积特征图可视化）。

### 方式 2：命令行运行

```bash
# 1. 快速验证流程（20 epochs，L4 约 3.8 分钟，~91.9%）
python 01_pytorch_cifar10/train.py --exp-name resnet18_quick20 --epochs 20 --amp

# 2. 完整基线复现（100 epochs，L4 约 17.5 分钟，~94.8%）
python 01_pytorch_cifar10/train.py --exp-name resnet18_sgd_100ep --epochs 100 --amp

# 3. 对照实验 A：关闭数据增强（观察过拟合）
python 01_pytorch_cifar10/train.py --exp-name resnet18_no_aug_50ep --epochs 50 --no-augment --amp

# 4. 对照实验 B：极简 3 层 CNN（对比残差连接与模型容量）
python 01_pytorch_cifar10/train.py --exp-name simple_cnn_50ep --model simple_cnn --epochs 50 --amp

# 5. 对照实验 C：对比 AdamW 优化器
python 01_pytorch_cifar10/train.py --exp-name resnet18_adamw_50ep --optimizer adamw --lr 1e-3 --epochs 50 --amp
```

---

## Reference & Credits

- Original Repo: [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) (MIT License)
- Paper: Kaiming He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016)
