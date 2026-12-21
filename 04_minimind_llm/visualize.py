"""
MiniMind 三阶段（Pretrain -> SFT -> DPO）进化可视化与中文对话同台对比工具

提供 3 个核心功能：
1. chat_reply             : 单轮 / 多轮中文对话推理（支持 <|im_end|> 自动停嘴）
2. compare_three_stages   : 用同一批中文问题同时拷问 Stage 1 / Stage 2 / Stage 3 三个模型，
                            亲眼见证“胡乱续写 -> 礼貌问答且懂闭嘴 -> 偏好对齐更像人”的蜕变！
3. plot_3stage_dashboard  : 生成三阶段全景训练看板图 + 打印可直接贴回 README 的 Markdown 实验表。
"""

import json
import math
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import torch

from model import MiniMindConfig, MiniMindLM
from prepare_data import IM_END_ID, load_bpe_tokenizer
from train_sft import build_chat_prompt_ids


def configure_cjk_font() -> str | None:
    """自动注册并启用中文字体，防止图表中文显示为方块 □□□。"""
    for root in [Path("/usr/share/fonts"), Path("C:/Windows/Fonts")]:
        if not root.exists():
            continue
        for pat in ["*NotoSansCJK*.ttc", "*NotoSansCJK*.otf", "*wqy*.ttc", "*simhei*.ttf", "*msyh*.ttc"]:
            for fp in root.rglob(pat):
                try:
                    fm.fontManager.addfont(str(fp))
                except Exception:
                    pass

    available = {f.name for f in fm.fontManager.ttflist}
    for name in [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Arial Unicode MS",
    ]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def load_minimind_checkpoint(
    ckpt_path: Path, tokenizer_path: Path, device: torch.device
) -> tuple[MiniMindLM, object, dict]:
    """从 .pt 权重恢复 MiniMindLM 模型与专属 6,400 中文 BPE 分词器。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = MiniMindConfig(**ckpt["model_config"])
    model = MiniMindLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tokenizer = load_bpe_tokenizer(tokenizer_path)
    return model, tokenizer, ckpt


@torch.no_grad()
def chat_reply(
    model: MiniMindLM,
    tokenizer,
    messages_or_text: str | list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.65,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
    use_chatml: bool = True,
) -> tuple[str, bool]:
    """
    执行中文对话生成：
    - use_chatml=True : 包裹 <|im_start|>user...<|im_end|><|im_start|>assistant\n（用于 SFT / DPO 模型）
    - use_chatml=False: 直接喂原始问题文本，看 Stage 1 预训练底座如何纯续写
    """
    if use_chatml:
        prompt_ids = build_chat_prompt_ids(tokenizer, messages_or_text)
        eos_id = IM_END_ID
    else:
        raw_text = messages_or_text if isinstance(messages_or_text, str) else messages_or_text[-1]["content"]
        prompt_ids = tokenizer.encode(raw_text).ids
        eos_id = None

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=eos_id,
        repetition_penalty=repetition_penalty,
    )
    new_ids = out[0, len(prompt_ids) :].tolist()
    stopped = eos_id is not None and (eos_id in new_ids)
    if stopped:
        new_ids = new_ids[: new_ids.index(eos_id)]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return reply, stopped


def compare_three_stages(
    pretrain_ckpt: Path,
    sft_ckpt: Path,
    dpo_ckpt: Path,
    tokenizer_path: Path,
    prompts: list[str],
    temperature: float = 0.65,
    max_new_tokens: int = 140,
    save_json: Path | None = Path("results/three_stage_samples.json"),
) -> list[dict]:
    """用同一组中文问题同时测试 Pretrain / SFT / DPO 三个阶段模型，直观展示蜕变过程。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_bpe_tokenizer(tokenizer_path)

    stages: list[tuple[str, Path, bool]] = [
        ("Stage 1 · Pretrain (纯续写)", pretrain_ckpt, False),
        ("Stage 2 · SFT (指令微调)", sft_ckpt, True),
        ("Stage 3 · DPO (偏好对齐)", dpo_ckpt, True),
    ]
    loaded: list[tuple[str, MiniMindLM, bool]] = []
    for label, path, use_chat in stages:
        if path.exists():
            m, _, _ = load_minimind_checkpoint(path, tokenizer_path, device)
            loaded.append((label, m, use_chat))
        else:
            print(f"[跳过] 未找到权重：{path}")

    records: list[dict] = []
    for i, q in enumerate(prompts, 1):
        print("\n" + "=" * 78)
        print(f"测试问题 {i}：{q}")
        print("=" * 78)
        entry: dict = {"question": q, "answers": {}}
        for label, model, use_chat in loaded:
            torch.manual_seed(42)
            ans, stopped = chat_reply(
                model,
                tokenizer,
                q,
                device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_chatml=use_chat,
            )
            status = "正常停嘴 <|im_end|>" if stopped else ("纯续写无停嘴符" if not use_chat else "达长度上限")
            print(f"\n【{label}】({status})")
            print(ans)
            entry["answers"][label] = {"reply": ans, "stopped_by_eos": stopped}
        records.append(entry)

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def plot_3stage_dashboard(
    results_dir: Path = Path("results"),
    output_path: Path = Path("assets/minimind_3stage_dashboard.png"),
) -> Path | None:
    """绘制 Pretrain -> SFT -> DPO 三阶段全景训练看板，并打印可直接复制的 Markdown 实验表。"""
    configure_cjk_font()
    p_path = results_dir / "minimind_pretrain_history.json"
    s_path = results_dir / "minimind_sft_history.json"
    d_path = results_dir / "minimind_dpo_history.json"

    histories = {}
    for key, fp in [("pretrain", p_path), ("sft", s_path), ("dpo", d_path)]:
        if fp.exists():
            histories[key] = json.loads(fp.read_text(encoding="utf-8"))

    if not histories:
        print(f"在 {results_dir} 中未找到三阶段 *_history.json 文件。")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel 1: Pretrain
    ax = axes[0]
    if "pretrain" in histories:
        h = histories["pretrain"]
        ax.plot(h["steps"], h["train_loss"], label="Train Loss", linewidth=1.8)
        ax.plot(h["steps"], h["val_loss"], label="Val Loss", linewidth=1.8)
        ax.set_title(f"Stage 1: Pretrain\nBest Val Loss {h['best_val_loss']:.3f} (PPL {h['best_val_ppl']:.2f})")
        ax.legend()
    else:
        ax.set_title("Stage 1: Pretrain (未运行)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)

    # Panel 2: SFT
    ax = axes[1]
    if "sft" in histories:
        h = histories["sft"]
        ax.plot(h["steps"], h["train_loss"], label="Train SFT Loss", linewidth=1.8)
        ax.plot(h["steps"], h["val_loss"], label="Val SFT Loss", linewidth=1.8)
        ax.set_title(f"Stage 2: SFT (-100 Mask)\nBest Val Loss {h['best_val_loss']:.3f}")
        ax.legend()
    else:
        ax.set_title("Stage 2: SFT (未运行)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Assistant-Only Loss")
    ax.grid(True, alpha=0.3)

    # Panel 3: DPO
    ax = axes[2]
    if "dpo" in histories:
        h = histories["dpo"]
        ax.plot(h["steps"], [a * 100 for a in h["train_acc"]], label="Train Pref Win Rate", linewidth=1.8)
        ax.plot(h["steps"], [a * 100 for a in h["val_acc"]], label="Val Pref Win Rate", linewidth=1.8)
        ax.axhline(50.0, color="gray", linestyle="--", alpha=0.6, label="Random 50%")
        ax.set_ylim(0, 102)
        ax.set_title(f"Stage 3: DPO Alignment\nBest Win Rate {h['best_val_acc']*100:.1f}% (Loss {h['best_val_loss']:.3f})")
        ax.legend()
    else:
        ax.set_title("Stage 3: DPO (未运行)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Preference Accuracy (%)")
    ax.grid(True, alpha=0.3)

    fig.suptitle("MiniMind 28.6M Chinese LLM Full Training Pipeline (Pretrain → SFT → DPO)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("\n可直接复制回 04_minimind_llm/README.md 的 Markdown 三阶段实验汇总表：\n")
    print("| 阶段 | 实验名 | 核心目标 | 关键验证指标 | CPU核心 | 耗时 | 峰值显存 |")
    print("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    if "pretrain" in histories:
        h = histories["pretrain"]
        print(
            f"| Stage 1 · Pretrain | `{h['exp_name']}` | 中文 BPE 续写底座 | "
            f"Val Loss **{h['best_val_loss']:.4f}** (PPL **{h['best_val_ppl']:.2f}**) | "
            f"{h['cpu_cores']} | {h['total_time_sec']:.0f}s | {h['peak_vram_gb']:.2f} GB |"
        )
    if "sft" in histories:
        h = histories["sft"]
        print(
            f"| Stage 2 · SFT | `{h['exp_name']}` | ChatML + `-100` 问答微调 | "
            f"Val SFT Loss **{h['best_val_loss']:.4f}** | "
            f"{h['cpu_cores']} | {h['total_time_sec']:.0f}s | {h['peak_vram_gb']:.2f} GB |"
        )
    if "dpo" in histories:
        h = histories["dpo"]
        print(
            f"| Stage 3 · DPO | `{h['exp_name']}` | 人类好/差偏好对齐 | "
            f"Win Rate **{h['best_val_acc']*100:.1f}%** (Loss **{h['best_val_loss']:.4f}**) | "
            f"{h['cpu_cores']} | {h['total_time_sec']:.0f}s | {h['peak_vram_gb']:.2f} GB |"
        )
    return output_path
