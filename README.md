# ML Training Playground

系统学习深度学习与大模型训练原理、动手复现经典 GitHub 开源项目的实战仓库。

所有实验采用 **「本地工程化整理 + Google Colab GPU 训练 + 实验指标与可视化回填」** 的工作流，力求每个项目做到**代码可读、步骤可复现、有对照实验记录**。

---

## 学习路线与复现进度

| 编号 | 阶段 | 项目主题 | 参考开源项目 | 状态 | Colab 一键运行 |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 01 | PyTorch 基础 & CV | [CIFAR-10 手写 ResNet-18 训练与对照实验](./01_pytorch_cifar10) | [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) | ✅ 已完成 (`94.78%`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/01_pytorch_cifar10/colab_run.ipynb) |
| 02 | 经典 CV 框架 | [YOLO 自定义目标检测微调（YOLO11 vs YOLO26 & A100 重型实战）](./02_yolo_custom_detect) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ 已完成 (`Wildlife 97.70%` / `VOC 88.60%` / `VisDrone Val 65.80%`) | [![Basic](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_run.ipynb) [![A100](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/02_yolo_custom_detect/colab_large_scale.ipynb) |
| 03 | 大模型从零预训练 | [nanoGPT 从零手搓与预训练（莎士比亚 + TinyStories 51M + 中文 28M）](./03_nanogpt_pretrain) | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | ✅ 已完成 (`EN 51M PPL 6.43` / `ZH 28M`) | [![EN](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/03_nanogpt_pretrain/colab_run.ipynb) [![中文](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/03_nanogpt_pretrain/colab_chinese.ipynb) |
| 04 | 中文小模型全流程 | [MiniMind 中文对话模型全流程（Pretrain → SFT → DPO）](./04_minimind_llm) | [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | ✅ 已完成 (`SFT Loss 2.29` / `DPO 71.4%`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuxu69435-glitch/ml-training-playground/blob/main/04_minimind_llm/colab_run.ipynb) |
| 05 | LLM 微调与强化学习 | LoRA SFT & GRPO 推理强化学习 | [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) / [Unsloth](https://github.com/unslothai/unsloth) | ⏳ 计划中 | - |

---

## 仓库目录规范

```text
ml-training-playground/
├── .gitignore                 # 严格屏蔽数据集、模型权重(.pt/.pth/.safetensors)和大型日志
├── README.md                  # 总导航与学习路线图
└── 01_pytorch_cifar10/        # 每个复现项目独立成目录
    ├── README.md              # 原理笔记、运行方式、实验指标表、踩坑记录
    ├── model.py               # 核心模型定义（带中文原理解析注释）
    ├── train.py               # 干净模块化的纯 PyTorch 训练脚本
    ├── colab_run.ipynb        # Colab 一键复现与实验可视化 Notebook
    └── assets/                # Loss / Accuracy 曲线与推理结果图（轻量 PNG）
```

---

## 复现工程准则

1. **代码与大文件分离**：GitHub 仅保存代码、配置、文档和轻量可视化图片；数据集和 Checkpoint 权重统一保存在本地或 Google Drive（公开权重托管至 Hugging Face Hub）。
2. **尊重开源归属**：每个子项目都在对应 `README.md` 中清晰标注参考仓库及开源协议，不直接照搬整仓。
3. **坚持对照实验**：每个项目至少完成 1 组基线复现 + 1 组对比实验（如超参数、优化器、学习率调度、正则化或结构对比），用曲线和数据验证直觉。
