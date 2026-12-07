# 02 - YOLO 目标检测微调与对照实验（YOLO11 vs YOLO26）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_run.ipynb)

本项目基于开源工业级视觉框架 [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0 License），在真实多目标场景数据集 **African Wildlife**（1,504 张野生动物照片：水牛 `buffalo`、大象 `elephant`、犀牛 `rhino`、斑马 `zebra`）上开展目标检测微调与 4 组严格控制变量的对照实验。

---

## 一、从项目 01（分类）到项目 02（目标检测）的核心跨越

| 维度 | 项目 01：CIFAR-10 图像分类 | 项目 02：YOLO 目标检测 |
| :--- | :--- | :--- |
| **输入矩阵** | `[B, 3, 32, 32]` 小图 | `[B, 3, 640, 640]` 高清多目标大图 |
| **模型输出** | `[B, 10]`（整张图只猜 **1 个类别**） | 每个检测目标输出 `[x1, y1, x2, y2, conf, cls]`（一张图同时框出 **多个目标 + 精确位置**） |
| **标签格式** | 单个整数（如 `3 = cat`） | 每张图对应一个 `.txt`，每行一个框：`class_id x_center y_center width height`（归一化到 `0~1`） |
| **核心损失** | 单一交叉熵分类损失（`CrossEntropy`） | **复合损失**：框位置回归损失（`box_loss`）+ 类别损失（`cls_loss`） |
| **核心指标** | `Accuracy`（认对百分比） | **`IoU`（框重叠度）**、**`Precision / Recall`**、**`mAP@50` & `mAP@50-95`** |
| **训练范式** | 纯随机权重从零训练 | **预训练迁移学习（Transfer Learning）**：站在 COCO 预训练权重肩膀上微调 |

### 核心指标大白话速查
- **IoU（交并比）**：`预测框与真实框的交集面积 ÷ 两者的并集面积`。范围 `0~1`，`IoU = 1.0` 代表完美重合。
- **mAP@50**：只要预测框和真实框的 `IoU ≥ 0.50` 就算“框对”，综合所有类别的精确率/召回率曲线面积。
- **mAP@50-95**：从 `IoU = 0.50` 一直严苛考到 `0.95`（步长 `0.05`）的平均分——**真正检验框得准不准的硬指标**。
- **YOLO11 vs YOLO26**：
  - **YOLO11**：传统检测头，同一物体会预测出多个重叠候选框，推理后需要 **NMS（非极大值抑制）** 去除重复框。
  - **YOLO26**：Ultralytics 新一代原生 **NMS-Free 端到端**架构（移除 DFL 分布头 + 双头端到端设计），推理无需 NMS 后处理，部署更轻量。

---

## 二、快速运行

### 方式 1：Google Colab（推荐，L4 全套 4 组实验约 10 分钟）
点击顶部 **Open in Colab** 徽章，按顺序运行 [colab_run.ipynb](./colab_run.ipynb) 即可完成：
1. X 光透视真实图片标签矩阵与开箱预训练模型原始输出；
2. 4 组对照实验（预训练 vs 从零训练、YOLO11 vs YOLO26、Nano vs Small）；
3. 自动生成对比曲线、测试集检测预测图并打包下载轻量成果。

### 方式 2：命令行运行（默认自动适配最高 8 核心 DataLoader）

```bash
# 实验 1：YOLO11n 预训练微调（迁移学习基线）
python 02_yolo_custom_detect/train.py --exp-name yolo11n_pretrained --model yolo11n.pt --epochs 30

# 实验 2：YOLO11n 从零随机训练（不加载预训练权重，震撼对比迁移学习的价值）
python 02_yolo_custom_detect/train.py --exp-name yolo11n_scratch --model yolo11n.yaml --epochs 30

# 实验 3：YOLO26n 预训练微调（新一代 NMS-Free 端到端架构对比）
python 02_yolo_custom_detect/train.py --exp-name yolo26n_pretrained --model yolo26n.pt --epochs 30

# 实验 4：YOLO26s 预训练微调（模型体量缩放：Nano vs Small）
python 02_yolo_custom_detect/train.py --exp-name yolo26s_pretrained --model yolo26s.pt --epochs 30
```

---

## 三、实验记录与对照结果

> 完成 Colab 实验后，将 4 组在独立 `test` 集上的真实指标和对比图回填到此处。

| 实验名称 | 模型 | 参数量 | 预训练 | Test mAP@50 | Test mAP@50-95 | P / R | 推理 + 后处理 | 训练耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n_pretrained` | `yolo11n.pt` | *待填入* | ✅ | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `yolo11n_scratch` | `yolo11n.yaml` | *待填入* | ❌ | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `yolo26n_pretrained` | `yolo26n.pt` | *待填入* | ✅ | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |
| `yolo26s_pretrained` | `yolo26s.pt` | *待填入* | ✅ | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* | *待填入* |

---

## 四、复现观察与踩坑笔记

- *(实验完成后记录：预训练 vs 从零训练在 1,052 张小数据集上 mAP 差距有多大？YOLO26 相比 YOLO11 在精度和 `postprocess` 后处理延迟上有何真实差异？)*

---

## Reference & Credits

- Original Repo: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0 License)
- Dataset: Ultralytics `african-wildlife` Object Detection Benchmark (1,504 images, 4 classes)
