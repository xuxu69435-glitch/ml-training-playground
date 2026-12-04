"""
CIFAR-10 纯 PyTorch 标准训练脚本（参考 kuangliu/pytorch-cifar 重构与增强）

设计目标：
1. 完整呈现工业界最标准的 PyTorch 5 步训练循环，无黑盒封装，适合从零吃透训练原理；
2. 支持灵活的命令行参数，便于在 Colab 上做对照实验（模型、数据增强、优化器、学习率调度、混合精度 AMP）；
3. 自动保存最优权重（可指向 Google Drive）、记录训练历史 JSON、绘制训练曲线 PNG 供 GitHub 归档。
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.datasets.utils import download_and_extract_archive
import torchvision.transforms as transforms

from model import build_model, count_parameters

# CIFAR-10 数据集官方统计均值与标准差（用于图像归一化，加快收敛）
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR10_MIRROR_URL = "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_CLASSES = (
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def ensure_cifar10_downloaded(data_dir: Path) -> None:
    """
    优先使用高速镜像下载 CIFAR-10（同官方 MD5 校验），
    避开多伦多大学主站偶发 100kB/s 限速问题；若镜像不可用则自动回退 torchvision 默认下载。
    """
    if (data_dir / "cifar-10-batches-py").exists():
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        print("Downloading CIFAR-10 from fast mirror...")
        download_and_extract_archive(
            CIFAR10_MIRROR_URL,
            download_root=str(data_dir),
            filename="cifar-10-python.tar.gz",
            md5=CIFAR10_MD5,
        )
    except Exception as exc:
        print(f"Fast mirror unavailable ({exc}), falling back to official torchvision URL...")


def set_seed(seed: int) -> None:
    """固定随机种子，尽量提升实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    augment: bool,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
    """构建 CIFAR-10 训练集与测试集 DataLoader。"""
    if augment:
        # 训练集数据增强：随机四周填充 4 像素再裁剪回 32x32 + 随机水平翻转
        # 作用：人为增加样本多样性，显著减轻过拟合
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    # 注意：测试集/验证集绝对不能做随机增强，只做确定性的转 Tensor 和归一化！
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    ensure_cifar10_downloaded(data_dir)
    train_set = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=test_transform
    )

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,  # 每个 epoch 打乱样本顺序，避免模型记住顺序
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    return train_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    """
    执行单个 Epoch 的训练。
    核心就是深度学习最经典的 5 步训练循环：
      1. 清空梯度 -> 2. 前向传播 -> 3. 计算 Loss -> 4. 反向传播 -> 5. 更新参数
    """
    model.train()  # 切换为训练模式（启用 Dropout，BatchNorm 使用当前 batch 统计量）
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        # 将数据和标签从 CPU 内存搬运到 GPU 显存
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # 第 1 步：清空上一步残留的梯度（PyTorch 默认会累加梯度，不清空会出错）
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            # 混合精度训练（FP16 + FP32）：省显存、提速（在大模型训练中几乎是标配）
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(inputs)          # 第 2 步：前向传播
                loss = criterion(outputs, targets)  # 第 3 步：计算损失
            scaler.scale(loss).backward()        # 第 4 步：缩放后反向传播
            scaler.step(optimizer)               # 第 5 步：更新参数
            scaler.update()
        else:
            outputs = model(inputs)              # 第 2 步：前向传播，输出 [B, 10] logits
            loss = criterion(outputs, targets)   # 第 3 步：交叉熵损失
            loss.backward()                      # 第 4 步：Autograd 自动求导，计算每个参数的 .grad
            optimizer.step()                     # 第 5 步：优化器根据梯度更新参数

        # 统计指标（用 .item() 脱离计算图，防止显存泄漏）
        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    在测试/验证集上评估模型。
    关键要点：
    - model.eval(): 关闭 Dropout，BatchNorm 改用训练期间积累的全局均值/方差；
    - @torch.no_grad(): 禁止构建计算图，大幅节省显存并加速推理。
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


def save_curves(history: dict, output_path: Path, title: str) -> None:
    """绘制 Loss、Accuracy 与 Learning Rate 曲线并保存为 PNG。"""
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. Loss 曲线（用于判断是否收敛、是否过拟合）
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["test_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Accuracy 曲线
    axes[1].plot(epochs, history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["test_acc"], label="Val Acc", linewidth=2)
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Learning Rate 曲线
    axes[2].plot(epochs, history["lr"], color="tab:green", linewidth=2)
    axes[2].set_title("Learning Rate Schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Pure PyTorch CIFAR-10 Training")

    parser.add_argument("--exp-name", type=str, default="resnet18_baseline", help="实验名称（用于保存文件命名）")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "simple_cnn"])
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数（快速验证建议 20，完整复现建议 100~200）")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    parser.add_argument("--lr", type=float, default=None, help="初始学习率（不填则自动按优化器选用默认值：SGD=0.1, AdamW=1e-3）")
    parser.add_argument("--weight-decay", type=float, default=None, help="权重衰减（默认 SGD=5e-4, AdamW=1e-2）")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "none"])
    parser.add_argument("--no-augment", action="store_true", help="关闭训练集数据增强（用于观察过拟合对照实验）")
    parser.add_argument("--amp", action="store_true", help="开启 CUDA 混合精度训练 (FP16)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader 进程数（默认自动按 CPU 核数适配，最高 8 核，例如 12 核 L4/A100 自动使用 8 核）",
    )
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--save-dir", type=Path, default=project_root / "checkpoints", help="权重保存目录（Colab 建议指向 Google Drive）")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results", help="轻量指标 JSON 保存目录")
    parser.add_argument("--assets-dir", type=Path, default=project_root / "assets", help="训练曲线 PNG 保存目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # 按优化器设置合理的默认学习率与权重衰减
    lr = args.lr if args.lr is not None else (0.1 if args.optimizer == "sgd" else 1e-3)
    weight_decay = (
        args.weight_decay
        if args.weight_decay is not None
        else (5e-4 if args.optimizer == "sgd" else 1e-2)
    )
    use_amp = args.amp and device.type == "cuda"
    augment = not args.no_augment
    cpu_cores = os.cpu_count() or 2
    num_workers = args.num_workers if args.num_workers is not None else min(8, cpu_cores)

    print("=" * 72)
    print(f"Experiment : {args.exp_name}")
    print(f"Device     : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Model      : {args.model} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print(f"Optimizer  : {args.optimizer} (lr={lr}, wd={weight_decay}) | Scheduler: {args.scheduler}")
    print(f"Augment    : {augment} | AMP: {use_amp} | Workers: {num_workers}/{cpu_cores} | Seed: {args.seed}")
    print("=" * 72)

    train_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=num_workers,
        augment=augment,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.model, num_classes=10).to(device)
    num_params = count_parameters(model)
    print(f"Trainable Parameters: {num_params:,} ({num_params / 1e6:.2f}M)\n")

    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    scheduler = (
        optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler == "cosine"
        else None
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "config": {
            "exp_name": args.exp_name,
            "model": args.model,
            "params": num_params,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": args.optimizer,
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": args.scheduler,
            "augment": augment,
            "amp": use_amp,
            "num_workers": num_workers,
            "seed": args.seed,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        },
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "lr": [],
        "epoch_sec": [],
        "best_acc": 0.0,
        "best_epoch": 0,
    }

    best_acc = 0.0
    best_ckpt_path = args.save_dir / f"{args.exp_name}_best.pth"
    start_all = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, use_amp=use_amp, scaler=scaler
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - t0
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["test_loss"].append(round(test_loss, 4))
        history["test_acc"].append(round(test_acc, 2))
        history["lr"].append(round(current_lr, 6))
        history["epoch_sec"].append(round(elapsed, 2))

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            history["best_acc"] = round(best_acc, 2)
            history["best_epoch"] = epoch
            torch.save(
                {
                    "model_name": args.model,
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "model_state_dict": model.state_dict(),
                    "config": history["config"],
                },
                best_ckpt_path,
            )
            marker = "  <-- Best!"

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] | "
            f"LR: {current_lr:.5f} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:6.2f}% | "
            f"Val Loss: {test_loss:.4f} Acc: {test_acc:6.2f}% | "
            f"{elapsed:.1f}s{marker}"
        )

    total_sec = time.perf_counter() - start_all
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    )
    history["total_sec"] = round(total_sec, 1)
    history["peak_vram_gb"] = round(peak_vram_gb, 2)

    # 保存实验指标 JSON（轻量，适合提交到 GitHub）
    metrics_path = args.results_dir / f"{args.exp_name}_history.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # 保存训练曲线图 PNG（轻量，适合嵌入 README 展示）
    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_curves(
        history,
        curve_path,
        title=f"{args.exp_name} (Best Val Acc: {best_acc:.2f}% @ Epoch {history['best_epoch']})",
    )

    print("\n" + "=" * 72)
    print(f"Training Complete in {total_sec:.1f}s ({total_sec / 60:.1f} min)")
    print(f"Best Val Accuracy : {best_acc:.2f}% (Epoch {history['best_epoch']})")
    if device.type == "cuda":
        print(f"Peak GPU VRAM     : {peak_vram_gb:.2f} GB")
    print(f"Best Checkpoint   : {best_ckpt_path}")
    print(f"Metrics JSON      : {metrics_path}")
    print(f"Curve Image       : {curve_path}")
    print("=" * 72)


if __name__ == "__main__":
    matplotlib.use("Agg")  # 命令行无 GUI 环境下安全保存图片（不干扰 Notebook 导入时的 inline 显示）
    main()
