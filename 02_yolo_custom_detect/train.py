"""
YOLO 自定义目标检测微调与对照实验脚本（基于 ultralytics/ultralytics）

设计目标：
1. 统一训练接口，支持在 african-wildlife 等数据集上做严格控制变量的对照实验：
   - 预训练迁移学习 (.pt) vs 纯随机权重从零训练 (.yaml)
   - 传统 NMS 架构 (YOLO11) vs 原生 NMS-Free 端到端架构 (YOLO26)
   - 不同模型体量缩放 (Nano vs Small)
2. 默认按 CPU 核数自适应最高 8 核心 DataLoader（12 核 L4/A100 自动跑满 8 核，2 核 T4 自动降为 2 核）；
3. 自动备份最优权重 best.pt 到 Google Drive，并导出轻量 JSON 指标与训练曲线图供 GitHub 归档。
"""

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import matplotlib
import torch
from ultralytics import YOLO


def parse_results_csv(csv_path: Path) -> dict[str, list[float]]:
    """解析 Ultralytics 生成的 results.csv（自动去除列名空格，兼容 YOLO11 与 YOLO26）。"""
    history: dict[str, list[float]] = {
        "epoch": [],
        "train_box_loss": [],
        "train_cls_loss": [],
        "val_box_loss": [],
        "val_cls_loss": [],
        "precision": [],
        "recall": [],
        "mAP50": [],
        "mAP50_95": [],
    }
    if not csv_path.exists():
        return history

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {k.strip(): v.strip() for k, v in row.items() if k is not None}

            def get_float(key: str, default: float = 0.0) -> float:
                val = clean.get(key, "")
                try:
                    return float(val)
                except ValueError:
                    return default

            history["epoch"].append(int(get_float("epoch")))
            history["train_box_loss"].append(round(get_float("train/box_loss"), 4))
            history["train_cls_loss"].append(round(get_float("train/cls_loss"), 4))
            history["val_box_loss"].append(round(get_float("val/box_loss"), 4))
            history["val_cls_loss"].append(round(get_float("val/cls_loss"), 4))
            history["precision"].append(round(get_float("metrics/precision(B)") * 100, 2))
            history["recall"].append(round(get_float("metrics/recall(B)") * 100, 2))
            history["mAP50"].append(round(get_float("metrics/mAP50(B)") * 100, 2))
            history["mAP50_95"].append(round(get_float("metrics/mAP50-95(B)") * 100, 2))
    return history


def save_run_curves(summary: dict, output_path: Path) -> None:
    """绘制单组实验的 Loss、mAP 与 Precision/Recall 曲线。"""
    import matplotlib.pyplot as plt

    h = summary["history"]
    epochs = h["epoch"]
    if not epochs:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. Box & Cls Loss
    axes[0].plot(epochs, h["train_box_loss"], label="Train Box Loss", linewidth=2)
    axes[0].plot(epochs, h["val_box_loss"], label="Val Box Loss", linewidth=2)
    axes[0].plot(epochs, h["train_cls_loss"], label="Train Cls Loss", linestyle="--", linewidth=1.6)
    axes[0].plot(epochs, h["val_cls_loss"], label="Val Cls Loss", linestyle="--", linewidth=1.6)
    axes[0].set_title("Detection Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. mAP@50 & mAP@50-95
    axes[1].plot(epochs, h["mAP50"], label="Val mAP@50", linewidth=2)
    axes[1].plot(epochs, h["mAP50_95"], label="Val mAP@50-95", linewidth=2)
    axes[1].set_title("Validation mAP (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Precision & Recall
    axes[2].plot(epochs, h["precision"], label="Precision", linewidth=2)
    axes[2].plot(epochs, h["recall"], label="Recall", linewidth=2)
    axes[2].set_title("Precision & Recall (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score (%)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    cfg = summary["config"]
    test_m = summary["test_metrics"]
    fig.suptitle(
        f"{cfg['exp_name']} | Test mAP@50: {test_m['mAP50']:.2f}% | Test mAP@50-95: {test_m['mAP50_95']:.2f}%",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Ultralytics YOLO Fine-Tuning & Ablation Script")

    parser.add_argument("--exp-name", type=str, default="yolo26n_pretrained", help="实验名称")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="模型权重或结构配置（如 yolo11n.pt, yolo26n.pt, yolo26s.pt, yolo26m.pt, yolo26l.pt, yolo26x.pt）",
    )
    parser.add_argument("--data", type=str, default="african-wildlife.yaml", help="数据集 YAML 配置（如 african-wildlife.yaml, VisDrone.yaml, VOC.yaml）")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像边长（标准 640；航拍密集小目标建议 960 或 1280）")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch Size（传 -1 可开启 AutoBatch 自动适配显存）")
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率")
    parser.add_argument("--cos-lr", action="store_true", help="开启余弦学习率退火（大模型/长周期推荐）")
    parser.add_argument("--close-mosaic", type=int, default=10, help="最后 N 轮关闭 Mosaic 拼接增强，提升定位精收尾")
    parser.add_argument("--patience", type=int, default=20, help="验证集指标连续 N 轮无提升则早停（0 表示禁用）")
    parser.add_argument("--cache", type=str, default="none", choices=["none", "disk", "ram"], help="数据集缓存模式（大模型建议 none 或 disk）")
    parser.add_argument("--save-period", type=int, default=-1, help="每隔 N 轮额外保存一个 epoch 快照（-1 表示只存 best/last）")
    parser.add_argument("--resume", type=Path, default=None, help="断点续训：传入上次中断的 last.pt 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader 核心数（默认按 CPU 核数自适应，最高 8 核）",
    )
    parser.add_argument("--runs-dir", type=Path, default=project_root / "runs", help="Ultralytics 临时输出目录")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=project_root / "checkpoints",
        help="最优权重备份目录（Colab 建议指向 Google Drive）",
    )
    parser.add_argument("--results-dir", type=Path, default=project_root / "results", help="轻量 JSON 指标目录")
    parser.add_argument("--assets-dir", type=Path, default=project_root / "assets", help="训练曲线 PNG 目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cpu_cores = os.cpu_count() or 2
    num_workers = args.num_workers if args.num_workers is not None else min(8, cpu_cores)
    is_pretrained = args.model.endswith(".pt")

    cache_opt: bool | str = False if args.cache == "none" else args.cache

    print("=" * 72)
    print(f"Experiment : {args.exp_name}")
    print(f"Device     : {gpu_name} | Workers: {num_workers}/{cpu_cores}")
    print(f"Model      : {args.model} (Pretrained={is_pretrained}) | Resume={args.resume}")
    print(f"Dataset    : {args.data} | imgsz={args.imgsz} | epochs={args.epochs} | batch={args.batch_size}")
    print(f"Schedule   : lr0={args.lr0} | cos_lr={args.cos_lr} | close_mosaic={args.close_mosaic} | cache={args.cache}")
    print("=" * 72)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    if args.resume is not None and args.resume.exists():
        print(f"Resuming training from checkpoint: {args.resume}\n")
        model = YOLO(str(args.resume))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        num_params = sum(p.numel() for p in model.model.parameters())
        print(f"Model Parameters: {num_params:,} ({num_params / 1e6:.2f}M)\n")
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch_size,
            lr0=args.lr0,
            cos_lr=args.cos_lr,
            close_mosaic=args.close_mosaic,
            patience=args.patience,
            cache=cache_opt,
            save_period=args.save_period,
            device=device,
            workers=num_workers,
            pretrained=is_pretrained,
            seed=args.seed,
            amp=torch.cuda.is_available(),
            project=str(args.runs_dir),
            name=args.exp_name,
            exist_ok=True,
            plots=True,
        )
    train_sec = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    run_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", args.runs_dir / args.exp_name))
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    # 备份最优权重与最后权重到指定持久化目录（例如 Google Drive）
    args.save_dir.mkdir(parents=True, exist_ok=True)
    backup_ckpt = args.save_dir / f"{args.exp_name}_best.pt"
    shutil.copy2(best_pt, backup_ckpt)
    last_pt = run_dir / "weights" / "last.pt"
    if last_pt.exists():
        shutil.copy2(last_pt, args.save_dir / f"{args.exp_name}_last.pt")

    history = parse_results_csv(run_dir / "results.csv")
    best_val_map50 = max(history["mAP50"]) if history["mAP50"] else 0.0
    best_val_map50_95 = max(history["mAP50_95"]) if history["mAP50_95"] else 0.0

    # 使用最优权重在独立 test 集上做最终无偏评估（若无标注 test 集则自动回退到 val 集）
    print(f"\nEvaluating best checkpoint on TEST split: {best_pt}")
    best_model = YOLO(str(best_pt))
    num_params = sum(p.numel() for p in best_model.model.parameters())
    val_batch = args.batch_size if args.batch_size > 0 else 16
    eval_split = "test"
    try:
        test_res = best_model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=val_batch,
            workers=num_workers,
            device=device,
            split="test",
            plots=False,
        )
        if float(test_res.box.map50) <= 0.0 and best_val_map50 > 0.0:
            raise RuntimeError("Test split has no ground-truth labels (mAP50=0).")
    except Exception as exc:
        print(f"Test split unavailable ({exc}), falling back to val split...")
        eval_split = "val"
        test_res = best_model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=val_batch,
            workers=num_workers,
            device=device,
            split="val",
            plots=False,
        )

    # 统计每个类别的 AP50-95
    names = best_model.names
    per_class_ap = {}
    if hasattr(test_res.box, "maps") and test_res.box.maps is not None:
        for idx, ap in enumerate(test_res.box.maps):
            cls_name = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
            per_class_ap[cls_name] = round(float(ap) * 100, 2)

    speed = getattr(test_res, "speed", {}) or {}
    summary = {
        "config": {
            "exp_name": args.exp_name,
            "model": args.model,
            "pretrained": is_pretrained,
            "params": num_params,
            "data": args.data,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch_size": args.batch_size,
            "lr0": args.lr0,
            "num_workers": num_workers,
            "seed": args.seed,
            "gpu": gpu_name,
        },
        "train_sec": round(train_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "best_val_mAP50": round(best_val_map50, 2),
        "best_val_mAP50_95": round(best_val_map50_95, 2),
        "eval_split": eval_split,
        "test_metrics": {
            "precision": round(float(test_res.box.mp) * 100, 2),
            "recall": round(float(test_res.box.mr) * 100, 2),
            "mAP50": round(float(test_res.box.map50) * 100, 2),
            "mAP50_95": round(float(test_res.box.map) * 100, 2),
            "per_class_mAP50_95": per_class_ap,
        },
        "speed_ms": {
            "preprocess": round(float(speed.get("preprocess", 0.0)), 2),
            "inference": round(float(speed.get("inference", 0.0)), 2),
            "postprocess": round(float(speed.get("postprocess", 0.0)), 2),
        },
        "history": history,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.results_dir / f"{args.exp_name}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_run_curves(summary, curve_path)

    # 若 Ultralytics 生成了归一化混淆矩阵，也一并复制到 assets 方便展示
    cm_src = run_dir / "confusion_matrix_normalized.png"
    if cm_src.exists():
        shutil.copy2(cm_src, args.assets_dir / f"{args.exp_name}_confusion_matrix.png")

    print("\n" + "=" * 72)
    print(f"Training Complete in {train_sec:.1f}s ({train_sec / 60:.1f} min)")
    print(f"Test ({eval_split}) mAP@50     : {summary['test_metrics']['mAP50']:.2f}%")
    print(f"Test ({eval_split}) mAP@50-95  : {summary['test_metrics']['mAP50_95']:.2f}%")
    print(
        f"Speed (ms/img)     : infer={summary['speed_ms']['inference']:.2f}ms, "
        f"postprocess={summary['speed_ms']['postprocess']:.2f}ms"
    )
    print(f"Peak GPU VRAM      : {peak_vram_gb:.2f} GB")
    print(f"Backup Checkpoint  : {backup_ckpt}")
    print(f"Summary JSON       : {summary_path}")
    print(f"Curve Image        : {curve_path}")
    print("=" * 72)


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
