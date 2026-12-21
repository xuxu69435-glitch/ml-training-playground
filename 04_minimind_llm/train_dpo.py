"""
阶段 3：MiniMind 纯 PyTorch 人类偏好对齐脚本（DPO — Direct Preference Optimization，零黑盒）

核心原理（真正只有 3 行数学公式，彻底看穿现代大模型的“对齐/驯化”秘密）：
  同时加载两份一模一样的 Stage 2 SFT 模型：
  - policy_model（正在训练的“徒弟”）
  - ref_model   （彻底冻结参数的“老导师”，防止徒弟为了讨好分数把语文忘光）

  给它们看同一个问题的一对回答：(好回答 chosen, 差回答 rejected)，分别算回答部分的总对数概率：
    chosen_rewards   = beta * (policy_chosen_logp   - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    dpo_loss         = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

  直观效果：
  - 拉高好回答相对导师的概率，压低差回答相对导师的概率；
  - 实时监控 Preference Accuracy（模型觉得“好回答 > 差回答”的比例），亲眼看着它从 ~50% 涨到 ~75%+！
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import MiniMindConfig, MiniMindLM
from prepare_data import IM_START_ID, PAD_ID, load_bpe_tokenizer, resolve_cpu_cores
from train_sft import encode_chatml_dialogue, generate_chat_reply, get_lr, set_seed


class DPODataset(Dataset):
    """提前在主进程将 (prompt, chosen, rejected) 编码为成对 (x_c, y_c, x_r, y_r)。"""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int, min_loss_tokens: int = 2):
        self.max_seq_len = max_seq_len
        self.pairs: list[tuple[list[int], list[int], list[int], list[int]]] = []

        user_header = [IM_START_ID] + tokenizer.encode("user\n").ids
        asst_header = [IM_START_ID] + tokenizer.encode("assistant\n").ids
        nl_ids = tokenizer.encode("\n").ids

        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt_msgs = row["prompt"]
                chosen_msgs = prompt_msgs + [{"role": "assistant", "content": row["chosen"]}]
                rejected_msgs = prompt_msgs + [{"role": "assistant", "content": row["rejected"]}]

                xc, yc, vc = encode_chatml_dialogue(
                    tokenizer, chosen_msgs, max_seq_len, user_header, asst_header, nl_ids
                )
                xr, yr, vr = encode_chatml_dialogue(
                    tokenizer, rejected_msgs, max_seq_len, user_header, asst_header, nl_ids
                )
                if vc >= min_loss_tokens and vr >= min_loss_tokens:
                    self.pairs.append((xc, yc, xr, yr))
                else:
                    skipped += 1
        print(f"[DPODataset] {jsonl_path.name}: kept {len(self.pairs):,} pairs (skipped {skipped:,})")

    def __len__(self) -> int:
        return len(self.pairs)

    def _pad(self, x_list: list[int], y_list: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.full((self.max_seq_len,), PAD_ID, dtype=torch.long)
        y = torch.full((self.max_seq_len,), -100, dtype=torch.long)
        n = len(x_list)
        x[:n] = torch.tensor(x_list, dtype=torch.long)
        y[:n] = torch.tensor(y_list, dtype=torch.long)
        return x, y

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xc, yc, xr, yr = self.pairs[index]
        xc_t, yc_t = self._pad(xc, yc)
        xr_t, yr_t = self._pad(xr, yr)
        return xc_t, yc_t, xr_t, yr_t


def compute_assistant_logprobs(
    model: MiniMindLM, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """
    计算每条样本中「助手回答部分（y != -100）」的序列总对数概率 log P(answer | prompt)。
    在 float32 下做 log_softmax 以保证 DPO 差值精度不丢！
    """
    logits, _ = model(x)  # [B, T, V]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = y != -100
    safe_y = y.clamp(min=0)
    token_logps = log_probs.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)  # [B, T]
    return (token_logps * mask).sum(dim=-1)  # [B]


def compute_dpo_batch_loss(
    policy_model: MiniMindLM,
    ref_model: MiniMindLM,
    xc: torch.Tensor,
    yc: torch.Tensor,
    xr: torch.Tensor,
    yr: torch.Tensor,
    beta: float,
    amp_dtype: torch.dtype | None,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    """一次拼接前向同时计算 chosen + rejected 的 DPO Loss、偏好胜率与奖励差。"""
    bsz = xc.size(0)
    x_all = torch.cat([xc, xr], dim=0)  # [2B, T]
    y_all = torch.cat([yc, yr], dim=0)  # [2B, T]

    with torch.amp.autocast(
        device_type=device.type,
        dtype=amp_dtype if amp_dtype is not None else torch.float32,
        enabled=amp_dtype is not None,
    ):
        policy_all_logps = compute_assistant_logprobs(policy_model, x_all, y_all)
        with torch.no_grad():
            ref_all_logps = compute_assistant_logprobs(ref_model, x_all, y_all)

    pi_chosen, pi_rejected = policy_all_logps[:bsz], policy_all_logps[bsz:]
    ref_chosen, ref_rejected = ref_all_logps[:bsz], ref_all_logps[bsz:]

    # ══════ DPO 最核心的 3 行公式 ══════
    chosen_rewards = beta * (pi_chosen - ref_chosen)
    rejected_rewards = beta * (pi_rejected - ref_rejected)
    margin = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margin).mean()
    # ══════════════════════════════════

    reward_acc = float((margin > 0).float().mean().item())
    avg_margin = float(margin.mean().item())
    return loss, reward_acc, avg_margin


@torch.no_grad()
def evaluate_dpo(
    policy_model: MiniMindLM,
    ref_model: MiniMindLM,
    val_loader: DataLoader,
    beta: float,
    amp_dtype: torch.dtype | None,
    device: torch.device,
) -> tuple[float, float, float]:
    policy_model.eval()
    losses, accs, margins = [], [], []
    for xc, yc, xr, yr in val_loader:
        xc = xc.to(device, non_blocking=True)
        yc = yc.to(device, non_blocking=True)
        xr = xr.to(device, non_blocking=True)
        yr = yr.to(device, non_blocking=True)
        loss, acc, margin = compute_dpo_batch_loss(
            policy_model, ref_model, xc, yc, xr, yr, beta, amp_dtype, device
        )
        losses.append(float(loss.item()))
        accs.append(acc)
        margins.append(margin)
    policy_model.train()
    return float(np.mean(losses)), float(np.mean(accs)), float(np.mean(margins))


def save_curves(history: dict, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = history["steps"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].plot(steps, history["train_loss"], label="Train DPO Loss", linewidth=1.8)
    axes[0].plot(steps, history["val_loss"], label="Val DPO Loss", linewidth=1.8)
    axes[0].axhline(math.log(2.0), color="gray", linestyle="--", alpha=0.6, label="Random (ln2=0.693)")
    axes[0].set_title("Stage 3 DPO Loss")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("DPO Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, [a * 100 for a in history["train_acc"]], label="Train Pref Acc (%)", linewidth=1.8)
    axes[1].plot(steps, [a * 100 for a in history["val_acc"]], label="Val Pref Acc (%)", linewidth=1.8)
    axes[1].axhline(50.0, color="gray", linestyle="--", alpha=0.6)
    axes[1].set_title("Preference Win Rate (Chosen > Rejected)")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, history["val_margin"], color="tab:purple", linewidth=1.8, label="Val Reward Margin")
    axes[2].axhline(0.0, color="gray", linestyle="--", alpha=0.6)
    axes[2].set_title("Implicit Reward Margin (Chosen - Rejected)")
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("Margin")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"{history['exp_name']} (beta={history['beta']}) | "
        f"Best Val Loss: {history['best_val_loss']:.4f} | Best Pref Acc: {history['best_val_acc']*100:.1f}%",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Stage 3: MiniMind Pure PyTorch DPO Alignment")
    parser.add_argument("--exp-name", type=str, default="minimind_dpo")
    parser.add_argument("--init-from", type=Path, required=True, help="阶段 2 SFT 最优权重路径 (.pt)")
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5, help="DPO 必须用很小的学习率以防遗忘对话能力")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO 温度系数（越小越贴近参考模型）")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=50)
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

    # 加载两份完全相同的 SFT 模型：一份可训练 (policy)，一份彻底冻结 (ref)
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    config = MiniMindConfig(**ckpt["model_config"])
    meta = ckpt.get("meta") or json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))

    policy_model = MiniMindLM(config).to(device)
    policy_model.load_state_dict(ckpt["model_state_dict"])

    ref_model = MiniMindLM(config).to(device)
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    tokenizer = load_bpe_tokenizer(args.data_dir / "tokenizer.json")
    train_ds = DPODataset(args.data_dir / "dpo_train.jsonl", tokenizer, max_seq_len=config.max_seq_len)
    val_ds = DPODataset(args.data_dir / "dpo_val.jsonl", tokenizer, max_seq_len=config.max_seq_len)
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
    warmup_steps = max(5, int(total_steps * args.warmup_ratio))
    optimizer = policy_model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.95), device.type)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    prec_str = "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")
    print("=" * 78)
    print(f"[Stage 3: DPO] Experiment : {args.exp_name}")
    print(f"Init From   : {args.init_from.name} (Policy + Frozen Ref)")
    print(f"Device      : {gpu_name} | Precision: {prec_str} | Beta: {args.beta}")
    print(f"CPU Cores   : {cpu_cores}/{total_cpus} (DataLoader workers={num_workers}, threads={cpu_cores})")
    print(f"Dataset     : train={len(train_ds):,} pairs | val={len(val_ds):,} pairs | T={config.max_seq_len}")
    print(f"Training    : epochs={args.epochs} | total_steps={total_steps} | batch={args.batch_size} x accum={args.grad_accum_steps} | lr={args.lr}")
    print("=" * 78)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.save_dir / f"{args.exp_name}_best.pt"

    history: dict = {
        "stage": "dpo",
        "exp_name": args.exp_name,
        "init_from": str(args.init_from.name),
        "device": gpu_name,
        "precision": prec_str,
        "cpu_cores": cpu_cores,
        "beta": args.beta,
        "model_config": asdict(config),
        "num_params": policy_model.count_parameters(),
        "steps": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_margin": [],
        "lr": [],
    }

    init_loss, init_acc, init_margin = evaluate_dpo(policy_model, ref_model, val_loader, args.beta, amp_dtype, device)
    print(
        f"Step [0000/{total_steps:04d}] | Init Val DPO Loss: {init_loss:.4f} (ln2=0.6931) | "
        f"Margin: {init_margin:+.3f}",
        flush=True,
    )
    history["steps"].append(0)
    history["train_loss"].append(round(init_loss, 4))
    history["val_loss"].append(round(init_loss, 4))
    history["train_acc"].append(0.5)
    history["val_acc"].append(0.5)
    history["val_margin"].append(round(init_margin, 4))
    history["lr"].append(0.0)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_step = 0
    global_step = 0
    run_loss, run_acc, run_cnt = 0.0, 0.0, 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        policy_model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0

        for xc, yc, xr, yr in train_loader:
            xc = xc.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            xr = xr.to(device, non_blocking=True)
            yr = yr.to(device, non_blocking=True)

            loss, acc, _ = compute_dpo_batch_loss(
                policy_model, ref_model, xc, yc, xr, yr, args.beta, amp_dtype, device
            )
            scaled_loss = loss / args.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            run_loss += float(loss.item())
            run_acc += acc
            run_cnt += 1
            accum_counter += 1

            if accum_counter == args.grad_accum_steps:
                global_step += 1
                lr = get_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                if args.grad_clip > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0

                if global_step % args.eval_interval == 0 or global_step == total_steps:
                    avg_t_loss = run_loss / max(1, run_cnt)
                    avg_t_acc = run_acc / max(1, run_cnt)
                    run_loss, run_acc, run_cnt = 0.0, 0.0, 0

                    val_loss, val_acc, val_margin = evaluate_dpo(
                        policy_model, ref_model, val_loader, args.beta, amp_dtype, device
                    )
                    history["steps"].append(global_step)
                    history["train_loss"].append(round(avg_t_loss, 4))
                    history["val_loss"].append(round(val_loss, 4))
                    history["train_acc"].append(round(avg_t_acc, 4))
                    history["val_acc"].append(round(val_acc, 4))
                    history["val_margin"].append(round(val_margin, 4))
                    history["lr"].append(round(lr, 8))

                    marker = ""
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_val_acc = val_acc
                        best_step = global_step
                        marker = "  <-- Best!"
                        torch.save(
                            {
                                "stage": "dpo",
                                "exp_name": args.exp_name,
                                "step": global_step,
                                "best_val_loss": best_val_loss,
                                "best_val_acc": best_val_acc,
                                "model_config": asdict(config),
                                "model_state_dict": policy_model.state_dict(),
                                "meta": meta,
                            },
                            best_ckpt_path,
                        )

                    print(
                        f"Epoch {epoch}/{args.epochs} | Step [{global_step:04d}/{total_steps:04d}] | "
                        f"LR: {lr:.2e} | Train Loss: {avg_t_loss:.4f} (Acc {avg_t_acc*100:4.1f}%) | "
                        f"Val Loss: {val_loss:.4f} (Acc {val_acc*100:4.1f}%, Margin {val_margin:+.2f}){marker}",
                        flush=True,
                    )

                    if global_step == total_steps:
                        q = "感冒了应该注意什么？"
                        ans = generate_chat_reply(policy_model, tokenizer, q, device, max_new_tokens=110)
                        print(f"   [DPO 后抽测] 问：{q}\n   答：{ans}", flush=True)

    total_time = time.perf_counter() - t_start
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    history["best_val_loss"] = round(best_val_loss, 4)
    history["best_val_acc"] = round(best_val_acc, 4)
    history["best_step"] = best_step
    history["total_time_sec"] = round(total_time, 1)
    history["peak_vram_gb"] = round(peak_vram, 2)

    json_path = args.results_dir / f"{args.exp_name}_history.json"
    json_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_curves(history, curve_path)

    print("\n" + "=" * 78)
    print(f"Stage 3 DPO Complete in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best Val DPO Loss : {best_val_loss:.4f} | Best Pref Win Rate: {best_val_acc*100:.1f}% (Step {best_step})")
    print(f"Peak GPU VRAM     : {peak_vram:.2f} GB")
    print(f"Best Checkpoint   : {best_ckpt_path}")
    print(f"Metrics JSON      : {json_path}")
    print(f"Curve Image       : {curve_path}")
    print("=" * 78)


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
