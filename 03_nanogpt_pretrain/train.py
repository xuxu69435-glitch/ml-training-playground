"""
纯 PyTorch nanoGPT 预训练脚本（零黑盒封装，完整呈现现代 LLM 预训练工程核心）

核心特性：
1. 完整手写现代大模型预训练循环：
   Warmup + Cosine LR -> 梯度累积 (Gradient Accumulation) -> BF16/FP16 混合精度 -> 梯度裁剪 -> AdamW 更新；
2. 完全支持由用户通过 --cpu-cores 自由调节 CPU 核心调用数量（同步控制 DataLoader workers 与 PyTorch 线程）；
3. 训练中途定时生成文本快照，亲眼记录模型如何从“纯乱码”一步步进化到“流畅写剧本/写故事”；
4. 自动备份最优权重到 Google Drive，自动输出轻量 JSON 指标与 Loss/Perplexity 曲线 PNG 供 GitHub 归档。
"""

import argparse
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

from model import GPT, GPTConfig, MODEL_PRESETS


class TokenizerWrapper:
    """统一封装字符级 (char) 与 OpenAI GPT-2 BPE (tiktoken) 编解码器。"""

    def __init__(self, meta: dict):
        self.kind = meta["tokenizer"]
        self.vocab_size = int(meta["vocab_size"])
        if self.kind == "char":
            self.stoi = meta["stoi"]
            self.itos = {int(k): v for k, v in meta["itos"].items()}
            self._enc = None
        elif self.kind == "gpt2":
            import tiktoken

            self._enc = tiktoken.get_encoding("gpt2")
        else:
            raise ValueError(f"Unsupported tokenizer: {self.kind}")

    def encode(self, text: str) -> list[int]:
        if self.kind == "char":
            unk_id = self.stoi.get("<UNK>")
            if unk_id is not None:
                return [self.stoi.get(c, unk_id) for c in text]
            return [self.stoi[c] for c in text if c in self.stoi]
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        if self.kind == "char":
            parts = []
            for i in ids:
                tok = self.itos.get(i, "")
                if tok == "<EOT>":
                    parts.append("\n---\n")
                else:
                    parts.append(tok)
            return "".join(parts)
        valid = [i for i in ids if i < self._enc.n_vocab]
        return self._enc.decode(valid)


class MemmapTokenDataset(Dataset):
    """
    基于 numpy.memmap 的零拷贝大语料数据集：
    每次随机截取一段长度 block_size+1 的连续 token：
      输入 x = tokens[i   : i + block_size]
      标签 y = tokens[i+1 : i + block_size + 1]   (即“预测下一个词”!)
    """

    def __init__(self, bin_path: Path, block_size: int, num_samples: int, dtype: str = "uint16"):
        self.bin_path = str(bin_path)
        self.block_size = block_size
        self.num_samples = num_samples
        self.np_dtype = np.uint16 if dtype == "uint16" else np.int32
        self._data: np.memmap | None = None
        # 先探测总长度后立刻释放句柄，避免多进程 worker pickle 问题
        probe = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        self.total_tokens = len(probe)
        del probe
        if self.total_tokens <= block_size + 1:
            raise ValueError(f"语料长度 {self.total_tokens} 小于上下文窗口 {block_size + 1}！")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        # 使用 torch.randint 而非标准库 random：PyTorch 多进程 DataLoader 会自动给每个 worker 分配独立随机种子
        ix = int(torch.randint(0, self.total_tokens - self.block_size - 1, (1,)).item())
        chunk = np.asarray(self._data[ix : ix + self.block_size + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def resolve_cpu_cores(requested: int | None) -> int:
    total = os.cpu_count() or 2
    if requested is not None and requested > 0:
        return min(requested, total)
    return min(16, max(2, total - 4))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_iters: int, warmup_iters: int, max_lr: float, min_lr: float) -> float:
    """大模型预训练标配学习率调度：线性预热（Warmup）+ 余弦衰减（Cosine Decay）。"""
    if step < warmup_iters:
        return max_lr * (step + 1) / max(1, warmup_iters)
    if step >= max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_bin: Path,
    val_bin: Path,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    """在训练集和验证集上随机采样 eval_iters 批数据，平稳估算平均 Loss。"""
    model.eval()
    out = {}
    for split, path in [("train", train_bin), ("val", val_bin)]:
        data = np.memmap(path, dtype=np.uint16, mode="r")
        losses = []
        max_start = len(data) - block_size - 2
        for _ in range(eval_iters):
            starts = np.random.randint(0, max_start, size=(batch_size,))
            x = torch.stack([torch.from_numpy(np.asarray(data[i : i + block_size], dtype=np.int64)) for i in starts])
            y = torch.stack(
                [torch.from_numpy(np.asarray(data[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in starts]
            )
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out


def sample_text(
    model: GPT,
    tokenizer: TokenizerWrapper,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out_ids = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)[0].tolist()
    return tokenizer.decode(out_ids)


def save_curves(history: dict, output_path: Path) -> None:
    """绘制 Train/Val Loss、Perplexity（困惑度）与 Learning Rate 曲线。"""
    import matplotlib.pyplot as plt

    steps = history["eval_steps"]
    if not steps:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # 1. Cross-Entropy Loss
    axes[0].plot(steps, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(steps, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Next-Token Cross-Entropy Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Perplexity = exp(Loss)（语言模型核心直觉指标：等价于“平均每一步在多少个词里犹豫”）
    train_ppl = [min(math.exp(v), 500.0) for v in history["train_loss"]]
    val_ppl = [min(math.exp(v), 500.0) for v in history["val_loss"]]
    axes[1].plot(steps, train_ppl, label="Train PPL", linewidth=2)
    axes[1].plot(steps, val_ppl, label="Val PPL", linewidth=2)
    axes[1].set_title("Perplexity (exp(Loss), lower is better)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Learning Rate Schedule
    axes[2].plot(steps, history["lr"], color="tab:green", linewidth=2)
    axes[2].set_title("Warmup + Cosine LR Schedule")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, alpha=0.3)

    cfg = history["config"]
    fig.suptitle(
        f"{cfg['exp_name']} ({cfg['params']/1e6:.2f}M) | Best Val Loss: {history['best_val_loss']:.4f} "
        f"(PPL: {history['best_val_ppl']:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Pure PyTorch nanoGPT Pretraining")

    parser.add_argument("--exp-name", type=str, default="shakespeare_small", help="实验名称")
    parser.add_argument(
        "--dataset",
        type=str,
        default="shakespeare_char",
        choices=["shakespeare_char", "tinystories_bpe", "chinese_hq_char"],
    )
    parser.add_argument("--data-root", type=Path, default=project_root / "data")
    parser.add_argument("--preset", type=str, default="small", choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--block-size", type=int, default=256, help="上下文窗口长度 T")
    parser.add_argument("--batch-size", type=int, default=64, help="单次前向 micro-batch 大小")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="梯度累积步数（等效大 batch = batch * accum）")
    parser.add_argument("--max-iters", type=int, default=2000, help="总参数更新步数")
    parser.add_argument("--eval-interval", type=int, default=200, help="每隔多少步评估一次验证集并采样生成文本")
    parser.add_argument("--eval-iters", type=int, default=40, help="每次评估采样多少批")
    parser.add_argument("--lr", type=float, default=6e-4, help="峰值学习率")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="余弦衰减最低学习率")
    parser.add_argument("--warmup-iters", type=int, default=100, help="线性预热步数")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪上限（防大模型 Loss 爆炸）")
    parser.add_argument("--dropout", type=float, default=None, help="覆盖预设 dropout")
    parser.add_argument("--compile", action="store_true", help="启用 torch.compile 算子融合加速（软件超频）")
    parser.add_argument(
        "--cpu-cores",
        type=int,
        default=0,
        help="由你自由指定调用的 CPU 核心数（同步控制 DataLoader workers 与 PyTorch 线程；0 表示自动总核数-4）",
    )
    parser.add_argument("--prompt", type=str, default=None, help="训练中途打印进化样本的提示词")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=project_root / "checkpoints", help="权重保存目录（建议 Google Drive）")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results")
    parser.add_argument("--assets-dir", type=Path, default=project_root / "assets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # 1. CPU 核心配置：严格尊重用户通过 --cpu-cores 指定的数量
    total_cpus = os.cpu_count() or 2
    cpu_cores = resolve_cpu_cores(args.cpu_cores if args.cpu_cores > 0 else None)
    os.environ["OMP_NUM_THREADS"] = str(cpu_cores)
    os.environ["MKL_NUM_THREADS"] = str(cpu_cores)
    torch.set_num_threads(cpu_cores)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # 现代 GPU（L4 / A100 / H100）优先用 BF16（数值范围同 FP32，不需要 GradScaler 且永不溢出！）
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            precision_name = "bf16"
        else:
            amp_dtype = torch.float16
            precision_name = "fp16"
    else:
        amp_dtype = None
        precision_name = "fp32"

    # 2. 读取数据集元信息
    data_dir = args.data_root / args.dataset
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"未找到预处理数据 {meta_path}，请先运行: python prepare_data.py --dataset {args.dataset} --cpu-cores {cpu_cores}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tokenizer = TokenizerWrapper(meta)
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"

    # 3. 构建 GPT 模型
    preset_kwargs = dict(MODEL_PRESETS[args.preset])
    if args.dropout is not None:
        preset_kwargs["dropout"] = args.dropout
    config = GPTConfig(
        block_size=args.block_size,
        vocab_size=meta["vocab_size"],
        **preset_kwargs,
    )
    raw_model = GPT(config).to(device)
    num_params = raw_model.count_parameters()

    tokens_per_iter = args.batch_size * args.block_size * args.grad_accum_steps
    default_prompts = {
        "shakespeare_char": "ROMEO:\n",
        "tinystories_bpe": "Once upon a time, a little robot ",
        "chinese_hq_char": "从前有一只可爱的小猫，",
    }
    sample_prompt = args.prompt if args.prompt is not None else default_prompts.get(args.dataset, "")

    print("=" * 76)
    print(f"Experiment : {args.exp_name}")
    print(f"Device     : {gpu_name} | Precision: {precision_name} | Compile: {args.compile}")
    print(f"CPU Cores  : {cpu_cores}/{total_cpus} (DataLoader workers={cpu_cores}, torch_threads={cpu_cores})")
    print(f"Dataset    : {args.dataset} (vocab={config.vocab_size:,}, train={meta['train_tokens']:,} tok)")
    print(
        f"Model      : preset={args.preset} | L={config.n_layer}, H={config.n_head}, C={config.n_embd} | "
        f"T={config.block_size} | Params={num_params:,} ({num_params/1e6:.2f}M)"
    )
    print(
        f"Training   : max_iters={args.max_iters} | batch={args.batch_size} x accum={args.grad_accum_steps} "
        f"= {tokens_per_iter:,} tokens/step | lr={args.lr} -> {args.min_lr}"
    )
    print("=" * 76)

    # 4. 构建多核异步 DataLoader（用你指定的 cpu_cores 个 worker 提前切好 token 序列喂给 GPU）
    total_micro_batches = args.max_iters * args.grad_accum_steps + 16
    train_ds = MemmapTokenDataset(
        bin_path=train_bin,
        block_size=args.block_size,
        num_samples=total_micro_batches * args.batch_size,
        dtype=meta.get("dtype", "uint16"),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=cpu_cores,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cpu_cores > 0),
        drop_last=True,
    )
    data_iter = iter(train_loader)

    # 5. 优化器 & 可选 torch.compile 加速
    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.lr,
        betas=(0.9, 0.95),
        device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda") if (amp_dtype == torch.float16) else None

    model = raw_model
    if args.compile and device.type == "cuda":
        print("Compiling GPT with torch.compile() (first step takes ~20s warmup)...")
        model = torch.compile(raw_model)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "config": {
            "exp_name": args.exp_name,
            "dataset": args.dataset,
            "preset": args.preset,
            "params": num_params,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "block_size": config.block_size,
            "vocab_size": config.vocab_size,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "tokens_per_step": tokens_per_iter,
            "max_iters": args.max_iters,
            "lr": args.lr,
            "precision": precision_name,
            "compile": args.compile,
            "cpu_cores": cpu_cores,
            "gpu": gpu_name,
            "seed": args.seed,
        },
        "eval_steps": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "tokens_per_sec": [],
        "samples": [],
        "best_val_loss": float("inf"),
        "best_val_ppl": float("inf"),
        "best_step": 0,
    }

    best_ckpt_path = args.save_dir / f"{args.exp_name}_best.pt"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    t_interval = t_start
    steps_since_eval = 0

    # 记录第 0 步（纯随机旋钮）时的评估与胡言乱语样本，用来做前后进化对比！
    model.train()
    for step in range(args.max_iters + 1):
        # 更新当前步学习率（Warmup + Cosine Decay）
        lr = get_lr(step, args.max_iters, args.warmup_iters, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # 定期评估验证集 Loss、保存最优权重、并生成一段文本看模型进化！
        if step % args.eval_interval == 0 or step == args.max_iters:
            now = time.perf_counter()
            dt = max(now - t_interval, 1e-6)
            tok_sec = (steps_since_eval * tokens_per_iter) / dt if steps_since_eval > 0 else 0.0

            losses = estimate_loss(
                raw_model,
                train_bin,
                val_bin,
                args.block_size,
                args.batch_size,
                args.eval_iters,
                device,
                amp_dtype,
            )
            val_ppl = math.exp(min(losses["val"], 20.0))

            history["eval_steps"].append(step)
            history["train_loss"].append(round(losses["train"], 4))
            history["val_loss"].append(round(losses["val"], 4))
            history["lr"].append(round(lr, 6))
            history["tokens_per_sec"].append(round(tok_sec, 0))

            marker = ""
            if losses["val"] < history["best_val_loss"]:
                history["best_val_loss"] = round(losses["val"], 4)
                history["best_val_ppl"] = round(val_ppl, 2)
                history["best_step"] = step
                torch.save(
                    {
                        "model_state_dict": raw_model.state_dict(),
                        "model_config": vars(config),
                        "meta": meta,
                        "step": step,
                        "best_val_loss": losses["val"],
                    },
                    best_ckpt_path,
                )
                marker = "  <-- Best!"

            print(
                f"Step [{step:04d}/{args.max_iters:04d}] | LR: {lr:.6f} | "
                f"Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} (PPL: {val_ppl:6.2f}) | "
                f"{tok_sec:8,.0f} tok/s{marker}"
            )

            # 在 0 步、中途关键节点和最后一步采样一段文字，见证从乱码到流畅语言的奇迹！
            if step in {0, args.eval_interval, args.max_iters // 2, args.max_iters}:
                gen = sample_text(raw_model, tokenizer, sample_prompt, device, max_new_tokens=140)
                history["samples"].append({"step": step, "val_loss": round(losses["val"], 4), "text": gen})
                preview = gen.replace("\n", " \\n ")[:180]
                print(f"   [Sample @ step {step}] {preview}...")

            t_interval = time.perf_counter()
            steps_since_eval = 0

        if step == args.max_iters:
            break

        # =====================================================================
        # 标准大模型 5 步训练循环（外加梯度累积 + 梯度裁剪）
        # =====================================================================
        optimizer.zero_grad(set_to_none=True)  # 第 1 步：清空梯度

        for micro_step in range(args.grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(x, y)               # 第 2 & 3 步：前向传播 + Next-Token Loss
                    loss = loss / args.grad_accum_steps  # 梯度累积必须均分 Loss！
            else:
                _, loss = model(x, y)
                loss = loss / args.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()           # 第 4 步：反向传播（累加梯度）
            else:
                loss.backward()

        # 梯度裁剪：防止极端语料 batch 导致梯度爆炸把模型训崩
        if args.grad_clip > 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)

        # 第 5 步：更新全部参数
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        steps_since_eval += 1

    total_sec = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    total_tokens_seen = args.max_iters * tokens_per_iter
    avg_tok_sec = total_tokens_seen / max(total_sec, 1e-6)

    history["total_sec"] = round(total_sec, 1)
    history["peak_vram_gb"] = round(peak_vram_gb, 2)
    history["total_tokens_seen"] = int(total_tokens_seen)
    history["avg_tokens_per_sec"] = round(avg_tok_sec, 0)

    metrics_path = args.results_dir / f"{args.exp_name}_history.json"
    metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

    curve_path = args.assets_dir / f"{args.exp_name}_curves.png"
    save_curves(history, curve_path)

    print("\n" + "=" * 76)
    print(f"Pretraining Complete in {total_sec:.1f}s ({total_sec / 60:.1f} min)")
    print(f"Best Val Loss      : {history['best_val_loss']:.4f} | Best Perplexity: {history['best_val_ppl']:.2f} (Step {history['best_step']})")
    print(f"Tokens Processed   : {total_tokens_seen:,} ({total_tokens_seen/1e6:.2f}M) | Avg Speed: {avg_tok_sec:,.0f} tok/s")
    if device.type == "cuda":
        print(f"Peak GPU VRAM      : {peak_vram_gb:.2f} GB")
    print(f"Best Checkpoint    : {best_ckpt_path}")
    print(f"Metrics JSON       : {metrics_path}")
    print(f"Curve Image        : {curve_path}")
    print("=" * 76)


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
