# 02 - YOLO 目标检测微调与对照实验（YOLO11 vs YOLO26）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_run.ipynb)

本项目基于开源工业级视觉框架 [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0 License），在真实多目标场景数据集 **African Wildlife**（1,504 张野生动物照片：水牛 `buffalo`、大象 `elephant`、犀牛 `rhino`、斑马 `zebra`，划分 `1,052 train / 225 val / 227 test`）上完成目标检测微调与 4 组严格控制变量的对照实验。

> **核心复现成果**：使用最新一代原生 NMS-Free 端到端架构 **YOLO26** 微调 30 Epochs（NVIDIA L4 + **8 核心 DataLoader**，仅耗时 **3.6~5.9 分钟**），在未见过的独立 `test` 集上取得 **`mAP@50 = 97.70%`**、**`mAP@50-95 = 84.82%`**；其中 **`yolo26n`（仅 2.54M 参数、1.74ms 推理）** 以 1/4 参数量达成 `84.57%` mAP@50-95，超越同体量 `yolo11n`（`83.32%`），且比从零训练（`58.10%`）高出整整 **+26.47%**！

---

## 一、实验结果与对照分析

全部 4 组实验统一运行在 **NVIDIA L4 (24GB, 12 vCPU)**、**`num_workers=8`**、`imgsz=640`、`batch_size=32`、`epochs=30`、`seed=42`，并在完全独立的 `test` 集（227 张图）上评测最终指标：

| 实验名称 | 模型 | 参数量 | 预训练 | Test mAP@50 | Test mAP@50-95 | Precision / Recall | 推理 + 后处理 | 训练耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yolo26s_pretrained`** | `yolo26s.pt` | 9.95M | ✅ | **97.70%** | **84.82%** | 96.95% / 94.41% | 3.57ms + 0.83ms | 354s (5.9m) | 8.50 GB |
| **`yolo26n_pretrained`** | `yolo26n.pt` | **2.54M** | ✅ | **97.63%** | **84.57%** | 98.29% / 94.20% | **1.74ms** + 0.85ms | 218s (3.6m) | 4.67 GB |
| `yolo11n_pretrained` | `yolo11n.pt` | 2.61M | ✅ | **97.71%** | 83.32% | 98.29% / 93.11% | 1.89ms + 0.85ms | 193s (3.2m) | 4.11 GB |
| `yolo11n_scratch` | `yolo11n.yaml` | 2.59M | ❌ | 82.63% | 58.10% | 83.21% / 70.37% | 1.73ms + 0.87ms | 184s (3.1m) | 4.04 GB |

### 按类别严格定位精度（Test `mAP@50-95`）

| 实验名称 | `buffalo` (水牛) | `elephant` (大象) | `rhino` (犀牛) | `zebra` (斑马) | 平均 `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`yolo26s_pretrained`** | **86.97%** | 80.96% | **92.75%** | 78.60% | **84.82%** |
| **`yolo26n_pretrained`** | 86.71% | 80.62% | 90.67% | **80.29%** | **84.57%** |
| `yolo11n_pretrained` | 84.83% | **81.35%** | 89.85% | 77.25% | 83.32% |
| `yolo11n_scratch` | 66.60% | 51.16% | 66.57% | 48.05% | 58.10% |

### 1. 四组实验验证集曲线同框对比
![Experiments Comparison](./assets/experiments_comparison.png)

### 2. 数据集真实标注样例（YOLO 格式框）
![Dataset Samples](./assets/dataset_samples.png)

### 3. 最优模型独立测试集预测效果（`yolo26s_pretrained_best.pt`）
![Test Set Predictions](./assets/predictions_grid.png)

### 4. 最优模型归一化混淆矩阵
![Confusion Matrix](./assets/yolo26s_pretrained_confusion_matrix.png)

---

## 二、掀开 YOLO 引擎盖：从图像分类到目标检测

| 维度 | 项目 01：CIFAR-10 图像分类 | 项目 02：YOLO 目标检测 |
| :--- | :--- | :--- |
| **输入矩阵** | `[B, 3, 32, 32]` 小图 | `[B, 3, 640, 640]` 高清多目标大图 |
| **网络结构差异** | `avgpool` 将整图压成 1 个向量 `[B, 512]` | **保留 3 层空间网格（FPN）**：`80×80` + `40×40` + `20×20` = **8,400 个“哨兵格子”** |
| **模型输出** | `[B, 10]`（整张图只猜 1 个类） | 8,400 个格子各自汇报 `[4个框坐标 + 4类打分]`，筛选出多个 `[x1, y1, x2, y2, conf, cls]` |
| **核心损失** | 单一交叉熵分类损失（`CrossEntropy`） | **复合损失**：框位置回归损失（`box_loss`）+ 类别损失（`cls_loss`） |
| **核心指标** | `Accuracy` | **`IoU`**（框交并比）、**`Precision / Recall`**、**`mAP@50` & `mAP@50-95`** |

### `model.train()` 底层依然是项目 01 的 5 步训练循环
Ultralytics 将数据加载（Mosaic 增强）、标签分配、损失计算与评测封装进了 `model.train()`，底层核心逻辑本质依然是：
`zero_grad()` → 前向传播输出 8,400 个格子的预测框与类别 → 算 `box_loss + cls_loss` → `loss.backward()` → `optimizer.step()`。

---

## 三、复现洞察与工程笔记

1. **迁移学习的震撼差距（+25.22% mAP@50-95）**：
   - 在仅 1,052 张训练图的小数据集上，完全相同的 `YOLO11n` 跑 30 轮：加载 COCO 预训练权重首轮起步 mAP@50 就达 ~64%，最终 `Test mAP@50-95 = 83.32%`；而纯随机从零训练前 3 轮几乎为 0%，最终仅 `58.10%`（Recall 仅 70.37%，漏检近 30%，复杂纹理的 `zebra` 与 `elephant` 均暴跌约 30%）。
2. **两代架构实测对比（YOLO26 vs YOLO11）**：
   - 同为 Nano 级体量，`yolo26n` 参数量甚至比 `yolo11n` **更少**（`2.54M` vs `2.61M`）、单图推理更快（`1.74ms` vs `1.89ms`），却在严格定位指标 `Test mAP@50-95` 上反超 **`+1.25%`**（`84.57%` vs `83.32%`），其中最难类别 `zebra` 提升 **`+3.04%`**；
   - 从对比曲线还能看出：`yolo26n / yolo26s` 在前 5 轮的收敛稳定性明显优于 `yolo11n`（没有出现第 3 轮大幅下跌震荡）。
3. **模型缩放的性价比权衡（Nano vs Small）**：
   - `yolo26s` 参数量增至 **3.9×**（`9.95M` vs `2.54M`）、显存近乎翻倍（`8.50 GB` vs `4.67 GB`）、推理延迟翻倍（`3.57ms` vs `1.74ms`），在 4 类中小数据集上仅带来 `+0.25%` 的 mAP@50-95 增益（`84.82%` vs `84.57%`）。实际边缘部署中 `yolo26n` 性价比极高。
4. **8 核心 DataLoader 实战提速**：
   - 沿用项目 01 总结的 8 核自适应配置（`num_workers=8`），在 12 核 L4 上即使跑 `640×640` 高分辨率图像与 Mosaic 增强，每组 30 轮实验也仅需 **3~6 分钟**。

---

## 四、快速运行

### 方式 1：Google Colab（推荐）
- **基础 4 组对照实验（African Wildlife，L4 ~10 分钟）**：点击顶部 **Open in Colab** 打开 [colab_run.ipynb](./colab_run.ipynb)
- **进阶大规模重型权重实验（VisDrone 航拍小目标 & PASCAL VOC，A100 / H100）**：
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_large_scale.ipynb) ([colab_large_scale.ipynb](./colab_large_scale.ipynb))

### 方式 2：命令行运行

```bash
python 02_yolo_custom_detect/train.py --exp-name yolo11n_pretrained --model yolo11n.pt --epochs 30
python 02_yolo_custom_detect/train.py --exp-name yolo11n_scratch    --model yolo11n.yaml --epochs 30
python 02_yolo_custom_detect/train.py --exp-name yolo26n_pretrained --model yolo26n.pt --epochs 30
python 02_yolo_custom_detect/train.py --exp-name yolo26s_pretrained --model yolo26s.pt --epochs 30
```

---

## Reference & Credits

- Original Repo: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0 License)
- Dataset: Ultralytics `african-wildlife` Object Detection Benchmark (1,504 images, 4 classes)
