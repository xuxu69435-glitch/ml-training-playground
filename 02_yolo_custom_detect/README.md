# 02 - YOLO 目标检测微调与对照实验（YOLO11 vs YOLO26）

[![Open In Colab (Basic)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_run.ipynb)
[![Open In Colab (A100 Large-Scale)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_large_scale.ipynb)

本项目基于开源工业级视觉框架 [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0 License），分两阶段完成从**轻量消融实验**到 **A100 80GB 超高分辨率重型权重实战**的完整探索：
1. **Part A（基础消融，African Wildlife，1,504 张图 / 4 类）**：在 NVIDIA L4 上完成预训练 vs 从零训练、YOLO11 vs YOLO26、Nano vs Small 的 4 组严格控制变量对照实验；
2. **Part B（A100 重型实战，VisDrone 无人机密集小目标 & PASCAL VOC 20 类大样本）**：在 NVIDIA A100-SXM4-80GB 上验证 **`640 → 1280 → 2560` 渐进式超高清分辨率接力微调**与 **2.1 万张通用大样本训练**。

> **核心复现成果**：
> - **African Wildlife（独立 Test 集）**：端到端架构 **YOLO26s** 微调 30 轮取得 **`mAP@50 = 97.70%`**、**`mAP@50-95 = 84.82%`**；轻量 `yolo26n`（2.54M 参数、1.74ms 推理）超越 `yolo11n` 且比从零训练高出 **+26.47%** `mAP@50-95`。
> - **VisDrone2019-DET 密集航拍小目标（平均 70.7 目标/图）**：通过 **`YOLO26x @ 1280` 主训 → `YOLO26x @ 2560` 15 轮超高清接力精调**，验证集冲上 **`mAP@50 = 65.80%`** / **`mAP@50-95 = 42.60%`**（其中 `car` 单类 `mAP@50` 高达 **91.5%**），跨场景独立 `test-dev`（1,610 张图）达 **`53.22% / 32.21%`**，相比 `yolo26n @ 640` 基线（`25.84% / 14.13%`）实现**翻倍跨越**！
> - **PASCAL VOC（16,551 训练 + 4,952 测试 / 20 类）**：**`YOLO26l @ 640`** 在独立 `test` 集上取得 **`mAP@50 = 88.60%`**、**`mAP@50-95 = 70.11%`**，单图推理仅 **`2.15ms`**！

---

## 一、Part A：基础对照实验（African Wildlife，NVIDIA L4）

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

## 二、Part B：A100 80GB 大规模重型实战（VisDrone 航拍小目标 & PASCAL VOC）

全部重型实验运行在 **NVIDIA A100-SXM4-80GB**（`num_workers=8`，开启 AMP 混合精度、余弦学习率退火 `--cos-lr` 与收尾关闭 Mosaic `--close-mosaic`）：

| 实验名称 | 数据集 | 模型 | 参数量 | 分辨率 / Batch | 实际训练轮数 | Val `mAP@50` / `mAP@50-95` | **Test `mAP@50`** | **Test `mAP@50-95`** | Test `P` / `R` | 推理 + 后处理 | 训练耗时 | 峰值显存 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `visdrone_yolo26n_640` | VisDrone | `yolo26n.pt` | 2.54M | 640 / 64 | 50 轮 | 31.23% / 17.26% | 25.84% | 14.13% | 37.72% / 29.34% | 0.38ms + 1.37ms | 1351s (22.5m) | 15.93 GB |
| `visdrone_yolo26x_1280_100ep` | VisDrone | `yolo26x.pt` | 58.83M | 1280 / 12 | 52 轮 *(早停)* | 61.22% / 38.45% | 49.55% | 29.67% | 60.04% / 50.04% | 12.01ms + 1.16ms | 13487s (3.75h) | 57.31 GB |
| **`visdrone_yolo26x_2560_ft15ep`** | **VisDrone** | **`1280_best.pt` 接力** | **58.83M** | **2560 / 2** | **15 轮** | **65.80% / 42.60%** | **53.22%** | **32.21%** | **62.79% / 53.54%** | 54.60ms + 1.55ms | 18178s (5.05h) | 43.25 GB |
| **`voc_yolo26l_640`** | **PASCAL VOC** | **`yolo26l.pt`** | **26.21M** | **640 / 64** | **21 轮 *(早停)*** | 88.58% / 70.11% | **88.60%** | **70.11%** | **83.52% / 81.92%** | **2.15ms + 0.85ms** | 2443s (40.7m) | 40.05 GB |

### 1. VisDrone 三阶梯演进曲线对比（`n@640` → `x@1280` → `x@2560`）
![VisDrone Comparison](./assets/visdrone_comparison.png)

### 2. VisDrone 超高清 `2560` 模型密集小目标检测效果（单图最高检出 96 个目标）
![VisDrone Predictions](./assets/visdrone_predictions.png)

### 3. VisDrone `2560` 精调曲线与归一化混淆矩阵
![VisDrone 2560 Curves](./assets/visdrone_yolo26x_2560_ft15ep_curves.png)
![VisDrone 2560 Confusion Matrix](./assets/visdrone_yolo26x_2560_ft15ep_confusion_matrix.png)

### 4. PASCAL VOC（20 类生活场景，4,952 张独立测试图）检测效果与训练曲线
![VOC Predictions](./assets/voc_predictions.png)
![VOC Curves](./assets/voc_yolo26l_640_curves.png)

---

## 三、掀开 YOLO 引擎盖：从图像分类到目标检测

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

## 四、复现洞察与工程笔记

1. **迁移学习的震撼差距（+25.22% mAP@50-95）**：
   - 在仅 1,052 张训练图的小数据集上，完全相同的 `YOLO11n` 跑 30 轮：加载 COCO 预训练权重首轮起步 mAP@50 就达 ~64%，最终 `Test mAP@50-95 = 83.32%`；而纯随机从零训练前 3 轮几乎为 0%，最终仅 `58.10%`（Recall 仅 70.37%，漏检近 30%，复杂纹理的 `zebra` 与 `elephant` 均暴跌约 30%）。
2. **两代架构实测对比（YOLO26 vs YOLO11）**：
   - 同为 Nano 级体量，`yolo26n` 参数量甚至比 `yolo11n` **更少**（`2.54M` vs `2.61M`）、单图推理更快（`1.74ms` vs `1.89ms`），却在严格定位指标 `Test mAP@50-95` 上反超 **`+1.25%`**（`84.57%` vs `83.32%`），其中最难类别 `zebra` 提升 **`+3.04%`**；
   - 从对比曲线还能看出：`yolo26n / yolo26s` 在前 5 轮的收敛稳定性明显优于 `yolo11n`（没有出现第 3 轮大幅下跌震荡）。
3. **模型缩放的性价比权衡（Nano vs Small）**：
   - `yolo26s` 参数量增至 **3.9×**（`9.95M` vs `2.54M`）、显存近乎翻倍（`8.50 GB` vs `4.67 GB`）、推理延迟翻倍（`3.57ms` vs `1.74ms`），在 4 类中小数据集上仅带来 `+0.25%` 的 mAP@50-95 增益（`84.82%` vs `84.57%`）。实际边缘部署中 `yolo26n` 性价比极高。
4. **8 核心 DataLoader 实战提速**：
   - 沿用项目 01 总结的 8 核自适应配置（`num_workers=8`），在 12 核 L4 上即使跑 `640×640` 高分辨率图像与 Mosaic 增强，每组 30 轮实验也仅需 **3~6 分钟**。
5. **渐进式超高清分辨率接力（`640 → 1280 → 2560`）攻克无人机密集小目标**：
   - 在平均每张图 **70.7 个目标** 的 VisDrone2019-DET 上，`yolo26n @ 640` 因高空目标下采样后像素丢失，验证集 `mAP@50` 仅 `31.23%`（Test-Dev `25.84%`）；
   - 先用 `yolo26x @ 1280`（`batch=12`）做主训练，在第 27~28 轮达峰并由 `--patience 25` 在第 52 轮精准早停（省下后 48 轮约 3.5 小时 A100 算力），将验证集 `mAP@50` 直接翻倍拉升至 **`61.22%`**；
   - 再以 `1280_best.pt` 为起点切换至 **`2560×2560` 超高清分辨率**精调 15 轮（最后 5 轮 `--close-mosaic 5` 关闭拼接在原图精修定位），仅需 15 轮即二次跃升至 **`Val mAP@50 = 65.80%` / `mAP@50-95 = 42.60%`**（独立 Test-Dev 达 `53.22% / 32.21%`），相比直接从头训 `2560` 节省了 70% 以上算力。
6. **像素尺度对 `mAP@50-95` 物理天花板的决定性影响**：
   - 在目标占画面主体的 African Wildlife 和 PASCAL VOC 上，`mAP@50-95` 分别达到 **`84.82%`** 和 **`70.11%`**；而在高空航拍的 VisDrone 上，远处行人/非机动车仅 `8×12` 像素，预测框或人工标注仅偏离 **1 个像素** 就会使 `IoU` 跌至 `~65.8%`（在 `IoU ≥ 0.70` 档位全判为 0），这直观解释了密集微小目标数据集 `mAP@50-95` 全球极限均在 `45%~48%` 附近的数学根源。

---

## 五、快速运行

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
- Datasets:
  - Ultralytics `african-wildlife` Object Detection Benchmark (1,504 images, 4 classes)
  - `VisDrone2019-DET` Drone Aerial Dense Small-Object Benchmark (6,471 train / 548 val / 1,610 test-dev, 10 classes)
  - `PASCAL VOC 2007+2012` Object Detection Benchmark (16,551 train / 4,952 test, 20 classes)
