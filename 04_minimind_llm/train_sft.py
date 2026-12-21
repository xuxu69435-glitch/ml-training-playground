"""
阶段 2：MiniMind 纯 PyTorch 指令微调脚本（SFT — Supervised Fine-Tuning，零黑盒）

核心揭秘（为什么这一步能把“自言自语的复读机”变成“会听问题、答完会闭嘴的 AI 助手”？）：
1. ChatML 对话模板：
     <|im_start|>user\n{用户提问}<|im_end|>\n
     <|im_start|>assistant\n{助手回答}<|im_end|>\n
2. 「-100 只算回答 Loss 掩码」：
   - 用户提问部分、角色标签、右侧 padding 在标签 y 中全部设为 -100（CrossEntropyLoss 自动忽略！）
   - 只对助手回答的每一个词 + 结尾停嘴符 <|im_end|> 算扣分！
   - 于是模型只学「看到问题后该如何作答」，并且在答完最后一字时主动吐出 <|im_end|> 闭嘴！
"""

import argparse
from dataclasses import asdict
import json
import math
import os
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import MiniMindConfig, MiniMindLM
from prepare_data import IM_END_ID, IM_START_ID, PAD_ID, load_bpe_tokenizer, resolve_cpu_cores


def build_chat_prompt_ids(tokenizer, messages_or_text: str | list[dict[str, str]]) -> list[int]:
    """
    构造推理用的 ChatML 提问前缀 token 序列：
      <|im_start|>user\n{问题}<|im_end|>\n<|im_start|>assistant\n
    模型看到最后一个 '\n' 时，就会顺着吐出助手回答，直到吐出 <|im_end|> 自动停止。
    """
    if isinstance(messages_or_text, str):
        messages = [{"role": "user", "content": messages_or_text}]
    else:
        messages = messages_or_text

    user_header = [IM_START_ID] + tokenizer.encode("user\n").ids
    asst_header = [IM_START_ID] + tokenizer.encode("assistant\n").ids
    nl_ids = tokenizer.encode("\n").ids
    turn_tail = [IM_END_ID] + nl_ids

    ids: list[int] = []
    for msg in messages:
        role = msg["role"]
        content_ids = tokenizer.encode(msg["content"]).ids
        if role == "user":
            ids.extend(user_header)
            ids.extend(content_ids)
            ids.extend(turn_tail)
        elif role == "assistant":
            ids.extend(asst_header)
            ids.extend(content_ids)
            ids.extend(turn_tail)
    # 末尾接上 assistant 开场白，准备让模型接话！
    ids.extend(asst_header)
    return ids


def encode_chatml_dialogue(
    tokenizer,
    messages: list[dict[str, str]],
    max_seq_len: int,
    user_header: list[int] | None = None,
    asst_header: list[int] | None = None,
    nl_ids: list[int] | None = None,
) -> tuple[list[int], list[int], int]:
    """
    将一条完整多轮对话编码为未填充的 (x, y, valid_target_count)：
    - x = tokens[:-1]
    - y = tokens[1:]，其中非 assistant 回答位置全部置为 -100！
    - assistant 回答正文 + 结尾 <|im_end|> 保留真实 token ID（让模型学会什么时候闭嘴！）
    """
    if user_header is None:
        user_header = [IM_START_ID] + tokenizer.encode("user\n").ids
    if asst_header is None:
        asst_header = [IM_START_ID] + tokenizer.encode("assistant\n").ids
    if nl_ids is None:
        nl_ids = tokenizer.encode("\n").ids
    turn_tail = [IM_END_ID] + nl_ids

    tokens: list[int] = []
    loss_mask: list[bool] = []

    for msg in messages:
        role = msg["role"]
        content_ids = tokenizer.encode(msg["content"]).ids
        if role == "user":
            part = user_header + content_ids + turn_tail
            tokens.extend(part)
            loss_mask.extend([False] * len(part))
        elif role == "assistant":
            # 角色头不计入 Loss
            tokens.extend(asst_header)
            loss_mask.extend([False] * len(asst_header))
            # 助手回答内容 + 停嘴符 <|im_end|> 计入 Loss！
            body = content_ids + [IM_END_ID]
            tokens.extend(body)
            loss_mask.extend([True] * len(body))
            # 停嘴符后面的换行符不计入 Loss
            tokens.extend(nl_ids)
            loss_mask.extend([False] * len(nl_ids))

    # 截断到 max_seq_len + 1，保证右移 1 位后的 x/y 长度都不超过 max_seq_len
    tokens = tokens[: max_seq_len + 1]
    loss_mask = loss_mask[: max_seq_len + 1]
    if len(tokens) < 2:
        return [], [], 0

    x = tokens[:-1]
    y = [tid if keep else -100 for tid, keep in zip(tokens[1:], loss_mask[1:])]
    valid_targets = sum(1 for v in y if v != -100)
    return x, y, valid_targets


class SFTDataset(Dataset):
    """在主进程提前用 Rust 分词器编码并过滤无效样本，避免多进程 fork 锁冲突与全 -100 NaN。"""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int, min_loss_tokens: int = 4):
        self.max_seq_len = max_seq_len
        self.samples: list[tuple[list[int], list[int]]] = []

        user_header = [IM_START_ID] + tokenizer.encode("user\n").ids
        asst_header = [IM_START_ID] + tokenizer.encode("assistant\n").ids
        nl_ids = tokenizer.encode("\n").ids

        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                conv = row.get("conversations") or []
                x, y, valid = encode_chatml_dialogue(
                    tokenizer,
                    conv,
                    max_seq_len=max_seq_len,
                    user_header=user_header,
                    asst_header=asst_header,
                    nl_ids=nl_ids,
                )
                if valid >= min_loss_tokens:
                    self.samples.append((x, y))
                else:
                    skipped += 1
        print(f"[SFTDataset] {jsonl_path.name}: kept {len(self.samples):,} dialogues (skipped {skipped:,})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_list, y_list = self.samples[index]
        x = torch.full((self.max_seq_len,), PAD_ID, dtype=torch.long)
        y = torch.full((self.max_seq_len,), -100, dtype=torch.long)
        n = len(x_list)
        x[:n] = torch.tensor(x_list, dtype=torch.long)
        y[:n] = torch.tensor(y_list, dtype=torch.long)
        return x, y


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_sft(
    model: MiniMindLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_batches: int = 40,
) -> float:
    model.eval()
    losses: list[float] = []
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype if amp_dtype is not None else torch.float32,
            enabled=amp_dtype is not None,
        ):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def generate_chat_reply(
    model: MiniMindLM,
    tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
) -> str:
    prompt_ids = build_chat_prompt_ids(tokenizer, question)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=40,
        eos_token_id=IM_END_ID,
        repetition_penalty=1.15,
    )
    new_ids = out[0, len(prompt_ids) :].tolist()
    stopped = IM_END_ID in new_ids
    if stopped:
        new_ids = new_ids[: new_ids.index(IM_END_ID)]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    tag = " [正常停嘴 <|im_end|>]" if stopped else " [达长度上限]"
    return reply + tag


def save_curves(history: dict, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = history["steps"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    lrs = history["lr"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].plot(steps, train_loss, label="Train SFT Loss (Assistant Only)", linewidth=1.8)
    axes[0].plot(steps, val_loss, label="Val SFT Loss (Assistant Only)", linewidth=1.8)
    axes[0].set_title("Stage 2 SFT Loss (Masked -100 on User Prompt)")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, lrs, color="tab:green", linewidth=1.8)
    axes[1].set_title("SFT Learning Rate Schedule")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Learning Rate")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"{history['exp_name']} | Best Val SFT Loss: {history['best_val_loss']:.4f} "
        f"(Step {history['best_step']})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Stage 2: MiniMind Chinese SFT (ChatML + -100 Masking)")
    parser.add_argument("--exp-name", type=str, default="minimind_sft")
    parser.add_argument("--init-from", type=Path, required=True, help="阶段 1 预训练最优权重路径 (.pt)")
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=150)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-cores", type=int, default=0, help="用户自定义 CPU 核心数（0 表示自动）")
    parser.add_argument("--save-dir", type=Path, default=project_root / "checkpoints")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    parser.add_argument("--assets-dir", type=Path, default=project_root / "assets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    total_cpus = os.cpu_count() or 2
    cpu_cores = resolve_cpu_cores(args.cpu_cores if args.cpu_cores > 0 else None)
    os.environ["OMP_NUM_THREADS"] = str(cpu_cores)
    os.environ["MKL_NUM_THREADS"] = str(cpu_cores)
    torch.set_num_threads(cpu_cores)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 加载阶段 1 Pretrain 权重与模型结构配置
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    config = MiniMindConfig(**ckpt["model_config"])
    raw_model = MiniMindLM(config).to(device)
    raw_model.load_state_dict(ckpt["model_state_dict"])
    meta = ckpt.get("meta") or json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))

    tokenizer = load_bpe_tokenizer(args.data_dir / "tokenizer.json")

    # 在主进程完成 SFT 编码（速度极快且彻底避免 fork 锁冲突）
    train_ds = SFTDataset(args.data_dir / "sft_train.jsonl", tokenizer, max_seq_len=config.max_seq_len)
    val_ds = SFTDataset(args.data_dir / "sft_val.jsonl", tokenizer, max_seq_len=config.max_seq_len)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    num_workers = cpu_cores if device.type == "cuda" else min(2, cpu_cores)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=device.type == "cuda" and num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, num_workers),
        pin_memory=device.type == "cuda",
    )

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))
    optimizer = raw_model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.95), device.type)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    prec_str = "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")
    print("=" * 78)
    print(f"[Stage 2: SFT] Experiment : {args.exp_name}")
    print(f"Init From   : {args.init_from.name} (Stage 1 Best Val Loss: {ckpt.get('best_val_loss', 'N/A')})")
    print(f"Device      : {gpu_name} | Precision: {prec_str} | Compile: {args.compile}")
    print(f"CPU Cores   : {cpu_cores}/{total_cpus} (DataLoader workers={num_workers}, threads={cpu_cores})")
    print(f"Dataset     : train={len(train_ds):,} dialogues | val={len(val_ds):,} dialogues | T={config.max_seq_len}")
    print(f"Training    : epochs={args.epochs} | total_steps={total_steps} | batch={args.batch_size} x accum={args.grad_accum_steps} | lr={args.lr}")
    print("=" * 78)

    model: torch.nn.Module = raw_model
    if args.compile and hasattr(torch, "compile"):
        print("Compiling MiniMindLM for SFT...")
        model = torch.compile(raw_model)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.save_dir / f"{args.exp_name}_best.pt"

    history: dict = {
        "stage": "sft",
        "exp_name": args.exp_name,
        "init_from": str(args.init_from.name),
        "device": gpu_name,
        "precision": prec_str,
        "cpu_cores": cpu_cores,
        "model_config": asdict(config),
        "num_params": raw_model.count_parameters(),
        "steps": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "samples": [],
    }

    # Step 0 基线评估（看刚做完预训练的模型在对话任务上的初始 Loss 与表现）
    init_val_loss = evaluate_sft(raw_model, val_loader, device, amp_dtype)
    print(f"Step [0000/{total_steps:04d}] | Init Val SFT Loss (before SFT): {init_val_loss:.4f}", flush=True)
    print(f"   [SFT前试问] 你好，请介绍一下你自己 -> {generate_chat_reply(raw_model, tokenizer, '你好，请介绍一下你自己', device, max_new_tokens=60)}", flush=True)

    history["steps"].append(0)
    history["train_loss"].append(round(init_val_loss, 4))
    history["val_loss"].append(round(init_val_loss, 4))
    history["lr"].append(0.0)

    best_val_loss = float("inf")
    best_step = 0
    global_step = 0
    running_loss = 0.0
    running_count = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype if amp_dtype is not None else torch.float32,
                enabled=amp_dtype is not None,
            ):
                _, loss = model(x, y)
                scaled_loss = loss / args.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(loss.item())
            running_count += 1
            accum_counter += 1

            if accum_counter == args.grad_accum_steps:
                global_step += 1
                lr = get_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                if args.grad_clip > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0

                if global_step % args.eval_interval == 0 or global_step == total_steps:
                    avg_train_loss = running_loss / max(1, running_count)
                    running_loss = 0.0
                    running_count = 0
                    val_loss = evaluate_sft(raw_model, val_loader, device, amp_dtype)

                    history["steps"].append(global_step)
                    history["train_loss"].append(round(avg_train_loss, 4))
                    history["val_loss"].append(round(val_loss, 4))
                    history["lr"].append(round(lr, 7))

                    marker = ""
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = global_step
                        marker = "  <-- Best!"
                        torch.save(
                            {
                                "stage": "sft",
                                "exp_name": args.exp_name,
                                "step": global_step,
                                "best_val_loss": best_val_loss,
                                "model_config": asdict(config),
                                "model_state_dict": raw_model.state_dict(),
                                "meta": meta,
                            },
                            best_ckpt_path,
                        )

                    print(
                        f"Epoch {epoch}/{args.epochs} | Step [{global_step:04d}/{total_steps:04d}] | "
                        f"LR: {lr:.6f} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}{marker}",
                        flush=True,
                    )

                    if global_step in (args.eval_interval, total_steps // 2, total_steps):
                        q = "感冒了应该注意什么？"
                        ans = generate_chat_reply(raw_model, tokenizer, q, device, max_new_tokens=96)
                        history["samples"].append({"step": global_step, "question": q, "answer": ans})
                        print(f"   [对话抽测 @ step {global_step}] 问：{q}\n   答：{ans}", flush=True)

    total_time = time.perf_counter() - t_start
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    history["best_val_loss"] = round(best_val_loss, 4)
    history["best_step"] = best_step
    history["total_time_sec"] = round(total_time, 1)
    history["peak_vram_gb"] = round(peak_vram, 2)

    json_path = args.results_dir / f"{args.exp_name}_history.json"
    json_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_curves(history, curve_path)

    print("\n" + "=" * 78)
    print(f"Stage 2 SFT Complete in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best Val SFT Loss : {best_val_loss:.4f} (Step {best_step})")
    print(f"Peak GPU VRAM     : {peak_vram:.2f} GB")
    print(f"Best Checkpoint   : {best_ckpt_path}")
    print(f"Metrics JSON      : {json_path}")
    print(f"Curve Image       : {curve_path}")
    print("=" * 78)


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
