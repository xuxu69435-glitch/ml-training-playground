"""
YOLO 项目可视化与结果汇总辅助工具

提供 3 个核心可视化函数，供 Colab Notebook 直接调用，生成可直接放进 GitHub README 的轻量图表：
1. plot_dataset_samples : 画出真实图片 + YOLO 标注框（直观理解 YOLO 的 txt 标注格式）
2. plot_comparison      : 读取 results/*_summary.json，画出多组实验 mAP/Loss 对比图并打印 Markdown 表格
3. plot_predictions_grid: 加载最优权重，在测试集图片上画出检测框、类别与置信度
"""

import json
import random
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

CLASS_NAMES = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}
CLASS_COLORS = {0: "#e63946", 1: "#2a9d8f", 2: "#f4a261", 3: "#457b9d"}


def find_african_wildlife_root(auto_download: bool = True) -> Path:
    """自动定位（必要时自动下载）Ultralytics 的 african-wildlife 数据集目录。"""
    if auto_download:
        try:
            from ultralytics.data.utils import check_det_dataset

            info = check_det_dataset("african-wildlife.yaml")
            root = Path(info["path"])
            if (root / "images" / "train").exists():
                return root
        except Exception:
            pass

    candidates = [
        Path("/content/datasets/african-wildlife"),
        Path("/content/ml-training-playground/02_yolo_custom_detect/datasets/african-wildlife"),
        Path("datasets/african-wildlife"),
    ]
    for p in candidates:
        if (p / "images" / "train").exists():
            return p
    raise FileNotFoundError("未找到 african-wildlife 数据集，请检查网络连接或手动触发下载！")


def _list_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def plot_dataset_samples(
    output_path: Path = Path("assets/dataset_samples.png"),
    num_samples: int = 6,
    seed: int = 42,
) -> Path:
    """随机抽取带标注的训练集图片，画出真实边界框并打印第 1 张图的原始 YOLO 标签文件。"""
    root = find_african_wildlife_root()
    img_files = _list_images(root / "images" / "train")
    random.seed(seed)
    chosen = random.sample(img_files, min(num_samples, len(img_files)))

    # 打印第 1 张图片对应的 .txt 标注文件，直观看懂 YOLO 标签矩阵
    first_label = root / "labels" / "train" / f"{chosen[0].stem}.txt"
    print(f"示例图片: {chosen[0].name}")
    print(f"对应 YOLO 标签文件 ({first_label.name}) 原文 [class_id  x_center  y_center  width  height]:")
    print(first_label.read_text(encoding="utf-8").strip())

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, img_path in zip(axes.flat, chosen):
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        ax.imshow(img)

        label_path = root / "labels" / "train" / f"{img_path.stem}.txt"
        count = 0
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:])
                # 将归一化相对坐标 [0~1] 还原为像素左上角 (x1, y1) 与宽高
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                rect = patches.Rectangle(
                    (x1, y1),
                    bw * w,
                    bh * h,
                    linewidth=2.2,
                    edgecolor=CLASS_COLORS.get(cls_id, "yellow"),
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    x1,
                    max(y1 - 6, 8),
                    CLASS_NAMES.get(cls_id, str(cls_id)),
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(facecolor=CLASS_COLORS.get(cls_id, "black"), alpha=0.8, pad=1.5),
                )
                count += 1
        ax.set_title(f"{img_path.name} ({count} objects)", fontsize=9)
        ax.axis("off")

    fig.suptitle("African Wildlife Dataset - Ground Truth YOLO Labels", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_comparison(
    results_dir: Path = Path("results"),
    output_path: Path = Path("assets/experiments_comparison.png"),
    pattern: str = "*_summary.json",
    title: str = "YOLO Ablation Study on African Wildlife (640x640)",
) -> Path:
    """汇总匹配 pattern 的 *_summary.json，生成多实验同框对比图并打印 README Markdown 表格。"""
    files = sorted(results_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"在 {results_dir} 未找到匹配 {pattern} 的实验 summary JSON！")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    rows = []

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        cfg = data["config"]
        tm = data["test_metrics"]
        sp = data["speed_ms"]
        h = data["history"]
        ep = h["epoch"]
        split_tag = data.get("eval_split", "test")

        label = f"{cfg['exp_name']} ({split_tag} {tm['mAP50']:.1f}%)"
        axes[0].plot(ep, h["mAP50"], linewidth=2.2, label=label)
        axes[1].plot(ep, h["mAP50_95"], linewidth=2.2, label=label)
        axes[2].plot(ep, h["val_box_loss"], linewidth=2.2, label=label)

        rows.append(
            f"| `{cfg['exp_name']}` | `{cfg['model']}` | {cfg['params']/1e6:.2f}M | {cfg['imgsz']} | "
            f"**{tm['mAP50']:.2f}%** | **{tm['mAP50_95']:.2f}%** | "
            f"{tm['precision']:.1f}% / {tm['recall']:.1f}% | "
            f"{sp['inference']:.2f}ms + {sp['postprocess']:.2f}ms | {data['train_sec']:.0f}s | {data['peak_vram_gb']:.2f} GB |"
        )

    axes[0].set_title("Validation mAP@50 (%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("mAP@50 (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation mAP@50-95 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@50-95 (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Validation Box Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Box Loss")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("可直接复制回 README.md 的 Markdown 实验表格：\n")
    print(
        "| 实验名称 | 模型 | 参数量 | 分辨率 | mAP@50 | mAP@50-95 | "
        "P / R | 推理 + 后处理 | 训练耗时 | 峰值显存 |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in rows:
        print(row)
    return output_path


def collect_dataset_images(data_yaml: str, prefer_split: str = "val") -> list[Path]:
    """通用数据集图片收集器：兼容目录、路径列表及 .txt 索引（适用于 VisDrone / VOC / 自定义 YAML）。"""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset(data_yaml)
    entries = info.get(prefer_split) or info.get("val") or info.get("train")
    if entries is None:
        raise FileNotFoundError(f"无法从 {data_yaml} 解析图片路径")

    if not isinstance(entries, list):
        entries = [entries]

    images: list[Path] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for item in entries:
        p = Path(item)
        if p.is_dir():
            images.extend(_list_images(p))
        elif p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                img_p = Path(line.strip())
                if img_p.exists() and img_p.suffix.lower() in exts:
                    images.append(img_p)
        elif p.is_file() and p.suffix.lower() in exts:
            images.append(p)
    return sorted(set(images))


def plot_any_dataset_predictions(
    ckpt_path: Path,
    data_yaml: str,
    output_path: Path,
    imgsz: int = 640,
    num_samples: int = 6,
    conf: float = 0.25,
    seed: int = 42,
    line_width: int = 2,
    show_labels: bool = True,
) -> Path:
    """加载任意训练好的 YOLO 权重，在指定数据集验证/测试图上绘制检测结果网格。"""
    img_files = collect_dataset_images(data_yaml, prefer_split="val")
    if not img_files:
        raise FileNotFoundError(f"在 {data_yaml} 中未找到任何验证集图片！")

    random.seed(seed)
    chosen = random.sample(img_files, min(num_samples, len(img_files)))

    model = YOLO(str(ckpt_path))
    results = model.predict([str(p) for p in chosen], imgsz=imgsz, conf=conf, verbose=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, res, img_path in zip(axes.flat, results, chosen):
        plotted_bgr = res.plot(line_width=line_width, labels=show_labels, font_size=10)
        plotted_rgb = plotted_bgr[:, :, ::-1]
        ax.imshow(plotted_rgb)
        ax.set_title(f"{img_path.name} | detected: {len(res.boxes)}", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"Predictions on {data_yaml} ({ckpt_path.name}, imgsz={imgsz}, conf>={conf})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_predictions_grid(
    ckpt_path: Path,
    output_path: Path = Path("assets/predictions_grid.png"),
    num_samples: int = 6,
    conf: float = 0.25,
    seed: int = 42,
) -> Path:
    """加载训练好的最优权重，在独立 test 集随机抽取 6 张图片并绘制检测结果网格。"""
    root = find_african_wildlife_root()
    test_dir = root / "images" / "test"
    if not test_dir.exists():
        test_dir = root / "images" / "val"
    img_files = _list_images(test_dir)
    random.seed(seed)
    chosen = random.sample(img_files, min(num_samples, len(img_files)))

    model = YOLO(str(ckpt_path))
    results = model.predict([str(p) for p in chosen], conf=conf, verbose=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    for ax, res, img_path in zip(axes.flat, results, chosen):
        # res.plot() 返回 BGR 格式的 numpy 数组，转为 RGB 显示
        plotted_bgr = res.plot(line_width=2, font_size=12)
        plotted_rgb = plotted_bgr[:, :, ::-1]
        ax.imshow(plotted_rgb)
        ax.set_title(f"{img_path.name} | detected: {len(res.boxes)}", fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Test Set Predictions ({ckpt_path.name}, conf>={conf})", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
