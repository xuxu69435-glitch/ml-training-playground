# 01 - 纯 PyTorch 手写 ResNet-18 训练 CIFAR-10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/01_pytorch_cifar10/colab_run.ipynb)

本项目参考经典开源仓库 [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)（MIT License）进行从零重构，目标是**不使用任何高级训练框架封装**，用最干净的纯 PyTorch 代码彻底吃透深度学习模型训练的核心流程，并通过对照实验建立工程调参直觉。

---

## 一、核心原理速查

### 1. PyTorch 标准 5 步训练循环
在 [train.py](./train.py) 的 `train_one_epoch` 中，每个 Batch 都严格执行以下 5 步：

```python
optimizer.zero_grad(set_to_none=True)  # 1. 清空上一步残留梯度（否则 PyTorch 会累加梯度）
outputs = model(inputs)                # 2. 前向传播，输出未归一化分数 logits
loss = criterion(outputs, targets)     # 3. 计算交叉熵损失（CrossEntropyLoss）
loss.backward()                        # 4. 反向传播，Autograd 自动计算每个参数的 .grad
optimizer.step()                       # 5. 优化器沿负梯度方向更新模型权重
```

### 2. CIFAR-10 版 ResNet-18 的关键设计
详见 [model.py](./model.py)：
- **残差连接（Shortcut）**：`out = F.relu(F(x) + shortcut(x))`，让梯度能够绕过卷积层直接回传，解决深层网络退化问题。
- **适配 `32x32` 小图**：去掉了 ImageNet 版本开头的 `7x7 stride=2` 卷积和 `MaxPool`，改用 `3x3 stride=1` 卷积，防止浅层就损失过多空间分辨率。

---

## 二、快速运行

### 方式 1：Google Colab（推荐）
直接点击页面顶部的 **Open in Colab** 徽章，按顺序运行 [colab_run.ipynb](./colab_run.ipynb) 即可完成：
1. GPU 环境检测与 Google Drive 挂载；
2. 15 行代码直观体验 PyTorch `Tensor` 与 `Autograd`；
3. 快速验证跑通（20 epochs）与完整复现（100 epochs）；
4. 过拟合对照实验、曲线对比与测试集推理可视化。

### 方式 2：命令行运行

```bash
# 1. 快速验证流程（20 epochs，T4 约 2 分钟）
python 01_pytorch_cifar10/train.py --exp-name resnet18_quick20 --epochs 20 --amp

# 2. 完整基线复现（100 epochs，冲刺 93%~95% 验证准确率）
python 01_pytorch_cifar10/train.py --exp-name resnet18_sgd_100ep --epochs 100 --amp

# 3. 对照实验 A：关闭数据增强，亲眼观察过拟合现象
python 01_pytorch_cifar10/train.py --exp-name resnet18_no_aug_50ep --epochs 50 --no-augment --amp

# 4. 对照实验 B：对比极简 3 层 CNN（无残差连接）
python 01_pytorch_cifar10/train.py --exp-name simple_cnn_50ep --model simple_cnn --epochs 50 --amp

# 5. 对照实验 C：对比 AdamW 优化器
python 01_pytorch_cifar10/train.py --exp-name resnet18_adamw_50ep --optimizer adamw --lr 1e-3 --epochs 50 --amp
```

---

## 三、实验记录与对照结果

> 完成 Colab 实验后，将每次运行的真实指标和曲线图回填到此处。

| 实验名称 | 模型 | 参数量 | 数据增强 | 优化器 / 调度器 | Epochs | Best Val Acc | 耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `resnet18_quick20` | ResNet-18 | 11.17M | ✅ | SGD (0.1) + Cosine | 20 | *待填入* | *待填入* | *待填入* |
| `resnet18_sgd_100ep` | ResNet-18 | 11.17M | ✅ | SGD (0.1) + Cosine | 100 | *待填入* | *待填入* | *待填入* |
| `resnet18_no_aug_50ep` | ResNet-18 | 11.17M | ❌ | SGD (0.1) + Cosine | 50 | *待填入* | *待填入* | *待填入* |
| `simple_cnn_50ep` | SimpleCNN | 0.62M | ✅ | SGD (0.1) + Cosine | 50 | *待填入* | *待填入* | *待填入* |
| `resnet18_adamw_50ep` | ResNet-18 | 11.17M | ✅ | AdamW (1e-3) + Cosine | 50 | *待填入* | *待填入* | *待填入* |

---

## 四、复现观察与踩坑笔记

- *(实验完成后记录：例如关闭数据增强后 Train Acc 与 Val Acc 何时开始分叉？SGD 与 AdamW 在 CIFAR-10 上收敛速度与泛化精度有何差异？)*

---

## Reference & Credits

- Original Repo: [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) (MIT License)
- Paper: Kaiming He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016)
