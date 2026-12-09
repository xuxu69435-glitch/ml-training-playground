"""
nanoGPT 数据准备与并行分词脚本（支持用户自由调节 CPU 核心数）

支持两套经典预训练数据集：
1. shakespeare_char : Tiny Shakespeare（1.1 MB，65 个字符词表，1 秒下载，最适合零基础吃透原理）
2. tinystories_bpe  : Hugging Face roneneldan/TinyStories + 真实 OpenAI GPT-2 BPE 词表 (50,257 tokens)，
                      使用多核 CPU 并行分词并存成 memmap uint16 二进制文件（与真实工业级 LLM 预训练完全同款）
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

SHAKESPEARE_URLS = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://huggingface.co/datasets/karpathy/tiny_shakespeare/resolve/main/input.txt",
]


def resolve_cpu_cores(requested: int | None) -> int:
    """解析 CPU 核心数：用户明确指定则严格按用户设置，否则默认预留 4 核（最低 2 核、最高 16 核）。"""
    total = os.cpu_count() or 2
    if requested is not None and requested > 0:
        return min(requested, total)
    return min(16, max(2, total - 4))


def prepare_shakespeare_char(out_dir: Path) -> None:
    """下载并构建字符级 Tiny Shakespeare 训练集/验证集（90% / 10% 切分）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "input.txt"

    if not txt_path.exists():
        downloaded = False
        for url in SHAKESPEARE_URLS:
            try:
                print(f"Downloading Tiny Shakespeare from {url} ...")
                urllib.request.urlretrieve(url, txt_path)
                downloaded = True
                break
            except Exception as exc:
                print(f"Mirror failed ({exc}), trying next...")
        if not downloaded:
            raise RuntimeError("Tiny Shakespeare 下载失败，请检查网络连接！")

    text = txt_path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {str(i): ch for i, ch in enumerate(chars)}

    data = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = len(data)
    train_ids = data[: int(n * 0.9)]
    val_ids = data[int(n * 0.9) :]

    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")

    meta = {
        "dataset": "shakespeare_char",
        "tokenizer": "char",
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "stoi": stoi,
        "itos": itos,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 68)
    print("Dataset Ready : shakespeare_char")
    print(f"Total chars   : {n:,} | Vocab size: {vocab_size}")
    print(f"Train tokens  : {len(train_ids):,} | Val tokens: {len(val_ids):,}")
    print(f"Saved to      : {out_dir}")
    print("=" * 68)


def prepare_tinystories_bpe(
    out_dir: Path,
    cpu_cores: int,
    max_train_stories: int = 120000,
    max_val_stories: int = 2500,
) -> None:
    """使用多核 CPU 并行运行 OpenAI GPT-2 BPE 分词器，将 TinyStories 压成高速 uint16 二进制语料。"""
    import tiktoken
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot_id = enc.eot_token  # 50256: <|endoftext|>

    print(f"Loading TinyStories (train={max_train_stories:,}, val={max_val_stories:,}) with {cpu_cores} CPU cores...")
    train_ds = load_dataset("roneneldan/TinyStories", split=f"train[:{max_train_stories}]")
    val_ds = load_dataset("roneneldan/TinyStories", split=f"validation[:{max_val_stories}]")

    def tokenize_batch(batch: dict) -> dict:
        local_enc = tiktoken.get_encoding("gpt2")
        all_ids = [local_enc.encode_ordinary(t) + [local_enc.eot_token] for t in batch["text"]]
        return {"ids": all_ids, "len": [len(x) for x in all_ids]}

    stats = {}
    for split_name, ds in [("train", train_ds), ("val", val_ds)]:
        tokenized = ds.map(
            tokenize_batch,
            batched=True,
            batch_size=1000,
            num_proc=cpu_cores,
            remove_columns=ds.column_names,
            desc=f"Tokenizing {split_name} ({cpu_cores} cores)",
        )
        total_len = int(sum(tokenized["len"]))
        bin_path = out_dir / f"{split_name}.bin"
        arr = np.memmap(bin_path, dtype=np.uint16, mode="w+", shape=(total_len,))

        idx = 0
        # 分批写入 memmap，避免一次性把全部列表转大数组爆内存
        shard_batches = min(64, max(1, len(tokenized)))
        for b_idx in range(shard_batches):
            shard = tokenized.shard(num_shards=shard_batches, index=b_idx, contiguous=True)
            flat = [tok for seq in shard["ids"] for tok in seq]
            if not flat:
                continue
            arr[idx : idx + len(flat)] = np.asarray(flat, dtype=np.uint16)
            idx += len(flat)
        arr.flush()
        del arr
        stats[f"{split_name}_tokens"] = total_len

    meta = {
        "dataset": "tinystories_bpe",
        "tokenizer": "gpt2",
        "vocab_size": 50304,  # GPT-2 原词表 50257，向上补齐到 64 的倍数方便 Tensor Core 对齐加速
        "raw_vocab_size": enc.n_vocab,
        "eot_token": eot_id,
        "dtype": "uint16",
        "train_tokens": stats["train_tokens"],
        "val_tokens": stats["val_tokens"],
        "cpu_cores_used": cpu_cores,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 68)
    print("Dataset Ready : tinystories_bpe (GPT-2 BPE)")
    print(f"CPU Cores Used: {cpu_cores}")
    print(f"Train tokens  : {stats['train_tokens']:,} ({stats['train_tokens']/1e6:.2f}M)")
    print(f"Val tokens    : {stats['val_tokens']:,} ({stats['val_tokens']/1e6:.2f}M)")
    print(f"Saved to      : {out_dir}")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare binary token datasets for nanoGPT")
    parser.add_argument(
        "--dataset",
        type=str,
        default="shakespeare_char",
        choices=["shakespeare_char", "tinystories_bpe"],
    )
    parser.add_argument("--data-root", type=Path, default=project_root / "data")
    parser.add_argument(
        "--cpu-cores",
        type=int,
        default=0,
        help="自由指定使用的 CPU 核心数（0 表示自动按『总核数-4』设置）",
    )
    parser.add_argument("--max-train-stories", type=int, default=120000, help="TinyStories 训练集故事条数")
    parser.add_argument("--max-val-stories", type=int, default=2500, help="TinyStories 验证集故事条数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cpu_cores = resolve_cpu_cores(args.cpu_cores if args.cpu_cores > 0 else None)
    out_dir = args.data_root / args.dataset

    if args.dataset == "shakespeare_char":
        prepare_shakespeare_char(out_dir)
    else:
        prepare_tinystories_bpe(
            out_dir=out_dir,
            cpu_cores=cpu_cores,
            max_train_stories=args.max_train_stories,
            max_val_stories=args.max_val_stories,
        )


if __name__ == "__main__":
    main()
