"""
nanoGPT 原理 X 光透视与实验对比可视化工具

提供 3 个最直观的可视化函数：
1. plot_attention_heatmap : 画出真实 Causal Self-Attention 下三角注意力热力图（看清每个词盯着谁！）
2. plot_comparison        : 将多组实验的 Val Loss / Perplexity 画在同一张对比图并打印 README 表格
3. show_evolution_samples : 打印模型从 Step 0 纯乱码 -> 最终流畅文本的进化对比
"""

import json
import math
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import torch

from model import GPT, GPTConfig
from train import TokenizerWrapper


def configure_cjk_font() -> str | None:
    """自动注册并启用中文字体，防止热力图坐标轴上的汉字显示成方块 □□□。"""
    font_dirs = [Path("/usr/share/fonts"), Path("C:/Windows/Fonts")]
    for root in font_dirs:
        if not root.exists():
            continue
        for pat in ["*NotoSansCJK*.ttc", "*NotoSansCJK*.otf", "*wqy*.ttc", "*simhei*.ttf", "*msyh*.ttc"]:
            for fp in root.rglob(pat):
                try:
                    fm.fontManager.addfont(str(fp))
                except Exception:
                    pass

    available = {f.name for f in fm.fontManager.ttflist}
    preferred = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Arial Unicode MS",
    ]
    for name in preferred:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def load_gpt_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[GPT, TokenizerWrapper, dict]:
    """从保存的 .pt 权重中恢复 GPT 模型与对应分词器。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["model_config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tokenizer = TokenizerWrapper(ckpt["meta"])
    return model, tokenizer, ckpt


@torch.no_grad()
def plot_attention_heatmap(
    ckpt_path: Path,
    text: str,
    layer_idx: int = -1,
    output_path: Path = Path("assets/attention_heatmap.png"),
) -> Path:
    """
    X 光透视 GPT 大脑：画出指定层前 4 个注意力头的 [T, T] 因果注意力热力图。
    你会亲眼看到严格的下三角结构（右上角全黑 = 0，绝对偷看不了未来的词！）。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cjk_font()
    model, tokenizer, _ = load_gpt_checkpoint(ckpt_path, device)

    ids = tokenizer.encode(text)[:24]  # 最多取 24 个 token，保证坐标轴文字清晰可读
    x = torch.tensor([ids], dtype=torch.long, device=device)
    _, _, attns = model(x, return_attns=True)

    layer_attn = attns[layer_idx][0].cpu()  # [n_head, T, T]
    num_show = min(4, layer_attn.shape[0])
    labels = [repr(tokenizer.decode([tid]))[1:-1] for tid in ids]

    fig, axes = plt.subplots(1, num_show, figsize=(4.2 * num_show, 4.3))
    if num_show == 1:
        axes = [axes]

    actual_layer = layer_idx if layer_idx >= 0 else len(attns) + layer_idx
    for h in range(num_show):
        ax = axes[h]
        im = ax.imshow(layer_attn[h].numpy(), cmap="magma", vmin=0.0, vmax=float(layer_attn[h].max()))
        ax.set_title(f"Layer {actual_layer} - Head {h}", fontsize=10)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Attended Past Tokens (Key)")
        if h == 0:
            ax.set_ylabel("Current Token (Query)")

    fig.suptitle(f"Causal Self-Attention Weights ({ckpt_path.name})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_comparison(
    results_dir: Path = Path("results"),
    pattern: str = "*_history.json",
    output_path: Path = Path("assets/experiments_comparison.png"),
    title: str = "nanoGPT Pretraining Ablation Comparison",
) -> Path:
    """读取多组实验 JSON，绘制 Val Loss 与 Perplexity 同框对比图并打印 README 表格。"""
    files = sorted(results_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"在 {results_dir} 中未找到匹配 {pattern} 的实验记录！")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    rows = []

    for fp in files:
        h = json.loads(fp.read_text(encoding="utf-8"))
        cfg = h["config"]
        steps = h["eval_steps"]
        val_loss = h["val_loss"]
        val_ppl = [min(math.exp(v), 500.0) for v in val_loss]

        label = f"{cfg['exp_name']} ({cfg['params']/1e6:.1f}M, best {h['best_val_loss']:.3f})"
        axes[0].plot(steps, val_loss, linewidth=2.2, label=label)
        axes[1].plot(steps, val_ppl, linewidth=2.2, label=label)

        rows.append(
            f"| `{cfg['exp_name']}` | `{cfg['dataset']}` | {cfg['params']/1e6:.2f}M | "
            f"L{cfg['n_layer']}/H{cfg['n_head']}/C{cfg['n_embd']} | {cfg['block_size']} | "
            f"**{h['best_val_loss']:.4f}** | **{h['best_val_ppl']:.2f}** | "
            f"{h.get('avg_tokens_per_sec', 0):,.0f} tok/s | {cfg.get('cpu_cores', '-')} | "
            f"{h.get('total_sec', 0):.0f}s | {h.get('peak_vram_gb', 0):.2f} GB |"
        )

    axes[0].set_title("Validation Cross-Entropy Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Val Loss (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Perplexity (exp(Loss))")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Perplexity (lower is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("可直接复制回 README.md 的 Markdown 实验表格：\n")
    print(
        "| 实验名称 | 数据集 | 参数量 | 结构 (L/H/C) | 上下文 T | Best Val Loss | "
        "Best PPL | 吞吐速度 | CPU核心 | 耗时 | 峰值显存 |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in rows:
        print(row)
    return output_path


def show_evolution_samples(history_json: Path) -> None:
    """打印单个实验从第 0 步纯乱码到训练结束的文本进化过程。"""
    h = json.loads(history_json.read_text(encoding="utf-8"))
    print(f"=== 文本生成进化过程: {h['config']['exp_name']} ===")
    for item in h.get("samples", []):
        print(f"\n--- Step {item['step']} (Val Loss: {item['val_loss']}) ---")
        print(item["text"])
