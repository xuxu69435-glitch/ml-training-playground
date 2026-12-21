"""
阶段 1：MiniMind 纯 PyTorch 中文预训练脚本（Pretrain，零黑盒）

职责：
  把随机初始化的 28.6M 现代中文大模型（RMSNorm + RoPE + SwiGLU + GQA），
  放到 6,400 专属中文 BPE 预训练语料上做「海量文章续写」（预测下一个中文词块），
  让它先掌握汉字语法、成语搭配和基础常识，产出 Stage 1 底座权重 minimind_pretrain_best.pt。

支持通过 --cpu-cores 自由控制 CPU 核心调用数（同步作用于 DataLoader 与 PyTorch 线程）。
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
from prepare_data import IM_END_ID, load_bpe_tokenizer, resolve_cpu_cores


class MemmapTokenDataset(Dataset):
    """
    基于 numpy.memmap 的零拷贝预训练数据集：
    每次随机截取一段长度 max_seq_len + 1 的连续 token：
      x = tokens[i   : i + max_seq_len]
      y = tokens[i+1 : i + max_seq_len + 1]
    """

    def __init__(self, bin_path: Path, max_seq_len: int, num_samples: int):
        self.bin_path = str(bin_path)
        self.max_seq_len = max_seq_len
        self.num_samples = num_samples
        self._data: np.memmap | None = None
        probe = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.total_tokens = len(probe)
        del probe
        if self.total_tokens <= max_seq_len + 1:
            raise ValueError(f"语料长度 {self.total_tokens} 小于上下文长度 {max_seq_len + 1}！")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        # 用 torch.randint 确保多进程 DataLoader 每个 worker 拥有独立随机种子
        ix = int(torch.randint(0, self.total_tokens - self.max_seq_len - 1, (1,)).item())
        chunk = np.asarray(self._data[ix : ix + self.max_seq_len + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_iters: int, warmup_iters: int, max_lr: float, min_lr: float) -> float:
    """线性预热（Warmup）+ 余弦衰减（Cosine Decay）。"""
    if step < warmup_iters:
        return max_lr * (step + 1) / max(1, warmup_iters)
    if step >= max_iters:
        return min_lr
    ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: MiniMindLM,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    eval_iters: int,
) -> float:
    model.eval()
    losses: list[float] = []
    it = iter(loader)
    for _ in range(eval_iters):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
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
def sample_preview(
    model: MiniMindLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
) -> str:
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [IM_END_ID]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        eos_token_id=None,
        repetition_penalty=1.15,
    )
    text = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
    return text.replace("\n", " ")[:180]


def save_curves(history: dict, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = history["steps"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    train_ppl = [math.exp(min(v, 20.0)) for v in train_loss]
    val_ppl = [math.exp(min(v, 20.0)) for v in val_loss]
    lrs = history["lr"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].plot(steps, train_loss, label="Train Loss", linewidth=1.8)
    axes[0].plot(steps, val_loss, label="Val Loss", linewidth=1.8)
    axes[0].set_title("Stage 1 Pretrain Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, train_ppl, label="Train PPL", linewidth=1.8)
    axes[1].plot(steps, val_ppl, label="Val PPL", linewidth=1.8)
    axes[1].set_title("Perplexity (exp(Loss), lower is better)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_ylim(bottom=1.0, top=min(max(val_ppl) * 1.1, 300.0))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, lrs, color="tab:green", linewidth=1.8)
    axes[2].set_title("Warmup + Cosine LR Schedule")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Learning Rate")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"{history['exp_name']} ({history['num_params']/1e6:.2f}M) | "
        f"Best Val Loss: {history['best_val_loss']:.4f} (PPL: {history['best_val_ppl']:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Stage 1: MiniMind Chinese LLM Pretraining")
    parser.add_argument("--exp-name", type=str, default="minimind_pretrain")
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-kv-head", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=512)
    parser.add_argument("--intermediate-size", type=int, default=1408)
    parser.add_argument("--dropout", type=float, default=0.05)

    parser.add_argument("--max-iters", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-iters", type=int, default=150)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=25)
    parser.add_argument("--sample-prompt", type=str, default="人工智能是一种")

    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 加速训练")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-cores", type=int, default=0, help="用户自定义 CPU 核心数（0 表示自动）")
    parser.add_argument("--save-dir", type=Path, default=project_root / "checkpoints")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    parser.add_argument("--assets-dir", type=Path, default=project_root / "assets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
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

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    tok_path = args.data_dir / "tokenizer.json"
    tokenizer = load_bpe_tokenizer(tok_path)

    config = MiniMindConfig(
        vocab_size=int(meta["vocab_size"]),
        max_seq_len=args.max_seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        intermediate_size=args.intermediate_size,
        dropout=args.dropout,
    )
    raw_model = MiniMindLM(config).to(device)
    num_params = raw_model.count_parameters()
    optimizer = raw_model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.95), device.type)

    # 构造无限流式风格的 memmap DataLoader
    micro_steps_total = (args.max_iters + 5) * args.grad_accum_steps
    train_ds = MemmapTokenDataset(
        args.data_dir / "pretrain_train.bin",
        max_seq_len=args.max_seq_len,
        num_samples=micro_steps_total * args.batch_size + 4096,
    )
    val_ds = MemmapTokenDataset(
        args.data_dir / "pretrain_val.bin",
        max_seq_len=args.max_seq_len,
        num_samples=max(args.eval_iters * args.batch_size * 4, 2048),
    )

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": cpu_cores if device.type == "cuda" else min(2, cpu_cores),
        "pin_memory": device.type == "cuda",
        "persistent_workers": device.type == "cuda" and cpu_cores > 0,
    }
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(val_ds, **{**loader_kwargs, "num_workers": min(4, loader_kwargs["num_workers"])})

    tokens_per_step = args.batch_size * args.grad_accum_steps * args.max_seq_len
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    prec_str = "bf16" if amp_dtype == torch.bfloat16 else ("fp16" if amp_dtype == torch.float16 else "fp32")

    print("=" * 78)
    print(f"[Stage 1: Pretrain] Experiment : {args.exp_name}")
    print(f"Device      : {gpu_name} | Precision: {prec_str} | Compile: {args.compile}")
    print(f"CPU Cores   : {cpu_cores}/{total_cpus} (DataLoader workers={loader_kwargs['num_workers']}, threads={cpu_cores})")
    print(f"Architecture: L={config.n_layer}, H={config.n_head}, KV={config.n_kv_head}, C={config.n_embd}, FFN={config.intermediate_size}, T={config.max_seq_len}")
    print(f"Params      : {num_params:,} ({num_params/1e6:.2f}M) | Vocab={config.vocab_size:,} Chinese BPE")
    print(f"Training    : max_iters={args.max_iters} | batch={args.batch_size} x accum={args.grad_accum_steps} = {tokens_per_step:,} tok/step")
    print("=" * 78)

    model: torch.nn.Module = raw_model
    if args.compile and hasattr(torch, "compile"):
        print("Compiling MiniMindLM with torch.compile() (first step warms up ~20s)...")
        model = torch.compile(raw_model)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.save_dir / f"{args.exp_name}_best.pt"

    history: dict = {
        "stage": "pretrain",
        "exp_name": args.exp_name,
        "device": gpu_name,
        "precision": prec_str,
        "cpu_cores": cpu_cores,
        "model_config": asdict(config),
        "num_params": num_params,
        "tokens_per_step": tokens_per_step,
        "steps": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "samples": [],
    }

    best_val_loss = float("inf")
    best_step = 0
    train_iter = iter(train_loader)
    t_start = time.perf_counter()
    t_last = t_start
    last_eval_step = 0

    for step in range(args.max_iters + 1):
        lr = get_lr(step, args.max_iters, args.warmup_iters, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % args.eval_interval == 0 or step == args.max_iters:
            train_loss = estimate_loss(raw_model, train_loader, device, amp_dtype, args.eval_iters)
            val_loss = estimate_loss(raw_model, val_loader, device, amp_dtype, args.eval_iters)
            val_ppl = math.exp(min(val_loss, 20.0))

            now = time.perf_counter()
            dt = max(now - t_last, 1e-6)
            tok_s = ((step - last_eval_step) * tokens_per_step) / dt if step > 0 else 0.0
            t_last = now
            last_eval_step = step

            history["steps"].append(step)
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["lr"].append(round(lr, 7))

            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                marker = "  <-- Best!"
                torch.save(
                    {
                        "stage": "pretrain",
                        "exp_name": args.exp_name,
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "best_val_ppl": val_ppl,
                        "model_config": asdict(config),
                        "model_state_dict": raw_model.state_dict(),
                        "meta": meta,
                    },
                    best_ckpt_path,
                )

            print(
                f"Step [{step:04d}/{args.max_iters:04d}] | LR: {lr:.6f} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} (PPL: {val_ppl:6.2f}) | "
                f"{tok_s:8,.0f} tok/s{marker}",
                flush=True,
            )

            if step in (0, args.eval_interval, args.max_iters // 2, args.max_iters):
                sample = sample_preview(raw_model, tokenizer, args.sample_prompt, device)
                history["samples"].append({"step": step, "text": sample})
                print(f"   [续写快照 @ step {step}] {sample}", flush=True)

        if step == args.max_iters:
            break

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype if amp_dtype is not None else torch.float32,
                enabled=amp_dtype is not None,
            ):
                _, loss = model(x, y)
                loss = loss / args.grad_accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if args.grad_clip > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    total_time = time.perf_counter() - t_start
    total_tokens = args.max_iters * tokens_per_step
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    history["best_val_loss"] = round(best_val_loss, 4)
    history["best_val_ppl"] = round(math.exp(min(best_val_loss, 20.0)), 2)
    history["best_step"] = best_step
    history["total_tokens"] = total_tokens
    history["avg_tokens_per_sec"] = round(total_tokens / max(total_time, 1e-6), 1)
    history["total_time_sec"] = round(total_time, 1)
    history["peak_vram_gb"] = round(peak_vram, 2)

    json_path = args.results_dir / f"{args.exp_name}_history.json"
    json_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_curves(history, curve_path)

    print("\n" + "=" * 78)
    print(f"Stage 1 Pretrain Complete in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best Val Loss   : {best_val_loss:.4f} | Best PPL: {history['best_val_ppl']:.2f} (Step {best_step})")
    print(f"Tokens Processed: {total_tokens:,} ({total_tokens/1e6:.2f}M) | Avg: {history['avg_tokens_per_sec']:,.0f} tok/s")
    print(f"Peak GPU VRAM   : {peak_vram:.2f} GB")
    print(f"Best Checkpoint : {best_ckpt_path}")
    print(f"Metrics JSON    : {json_path}")
    print(f"Curve Image     : {curve_path}")
    print("=" * 78)


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
