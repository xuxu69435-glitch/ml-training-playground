"""
MiniMind 中文三阶段数据准备与专属 6,400 词表 BPE 分词器训练脚本

支持由用户通过 --cpu-cores 自由指定调用的 CPU 核心数，一站式完成：
1. 流式拉取 jingyaogong/minimind_dataset 三套官方中文数据（含自动兜底）：
   - Pretrain : pretrain_t2t_mini.jsonl
   - SFT      : sft_t2t.jsonl (过滤纯文本多轮高质量问答)
   - DPO      : dpo.jsonl (成对好回答 chosen vs 差回答 rejected)
2. 用 Rust 加速的 Hugging Face tokenizers 库现训一个专属中文 6,400 词表 BPE 分词器
   （内置特殊对话控制符: 0=<pad>, 1=<|im_start|>, 2=<|im_end|>, 3=<unk>）
3. 多核并行编码预训练集为高速 memmap uint16，并落盘清洗后的 SFT / DPO JSONL 文件。
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
from pathlib import Path

import numpy as np

SPECIAL_TOKENS = ["<pad>", "<|im_start|>", "<|im_end|>", "<unk>"]
PAD_ID, IM_START_ID, IM_END_ID, UNK_ID = 0, 1, 2, 3
RAW_TAG_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<s>|</s>")


def resolve_cpu_cores(requested: int | None) -> int:
    total = os.cpu_count() or 2
    if requested is not None and requested > 0:
        return min(requested, total)
    return min(16, max(2, total - 4))


def load_bpe_tokenizer(tokenizer_path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_path))


def _encode_pretrain_chunk(args: tuple[list[str], str]) -> list[int]:
    texts, tok_path = args
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    ids: list[int] = []
    for enc in tok.encode_batch(texts):
        if enc.ids:
            ids.extend(enc.ids)
            ids.append(IM_END_ID)
    return ids


def stream_pretrain_docs(max_docs: int) -> list[str]:
    """流式获取中文预训练语料，主源为 MiniMind pretrain_t2t_mini.jsonl，兜底中文维基百科。"""
    from datasets import load_dataset

    docs: list[str] = []
    for fname in ["pretrain_t2t_mini.jsonl", "pretrain_t2t.jsonl"]:
        if docs:
            break
        try:
            print(f"[Pretrain] Streaming jingyaogong/minimind_dataset/{fname} ({max_docs:,} docs)...")
            ds = load_dataset(
                "jingyaogong/minimind_dataset",
                data_files=fname,
                split="train",
                streaming=True,
            )
            for row in ds:
                raw = row.get("text") or row.get("content") or ""
                if not isinstance(raw, str):
                    continue
                cleaned = RAW_TAG_RE.sub("", raw).strip()
                if len(cleaned) >= 20:
                    docs.append(cleaned)
                    if len(docs) >= max_docs:
                        break
        except Exception as exc:
            print(f"[Pretrain] {fname} failed ({type(exc).__name__}), trying fallback...")

    if not docs:
        print("[Pretrain] Fallback to wikimedia/wikipedia (20231101.zh)...")
        ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
        for row in ds:
            cleaned = (row.get("text") or "").strip()
            if len(cleaned) >= 40:
                docs.append(cleaned[:1200])
                if len(docs) >= max_docs:
                    break

    if not docs:
        raise RuntimeError("未能获取到预训练中文语料！")
    print(f"[Pretrain] Loaded {len(docs):,} documents.")
    return docs


def _clean_dialogue(conv: list) -> list[dict[str, str]]:
    """只保留干净的 user / assistant 纯文本多轮对话（跳过含复杂 tool_calls 的样本）。"""
    cleaned: list[dict[str, str]] = []
    for msg in conv:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role not in ("user", "assistant"):
            continue
        if msg.get("tool_calls"):
            return []
        content = msg.get("content") or ""
        if not isinstance(content, str):
            continue
        content = RAW_TAG_RE.sub("", content).strip()
        if not content:
            continue
        # 过滤过长或纯空轮次，保证小模型在 max_seq_len=512 内学得透
        if len(content) > 600:
            return []
        cleaned.append({"role": role, "content": content})

    # 确保成对出现且以 user 开始、包含有效 assistant 回答
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    if len(cleaned) < 2:
        return []
    # 检查严格交替
    for i in range(len(cleaned) - 1):
        if cleaned[i]["role"] == cleaned[i + 1]["role"]:
            return []
    return cleaned


def stream_sft_dialogues(max_samples: int) -> list[list[dict[str, str]]]:
    """流式拉取干净的中文 SFT 对话数据。"""
    from datasets import load_dataset

    dialogues: list[list[dict[str, str]]] = []
    for fname in ["sft_t2t.jsonl", "sft_mini_512.jsonl", "sft_512.jsonl"]:
        if dialogues:
            break
        try:
            print(f"[SFT] Streaming jingyaogong/minimind_dataset/{fname} ({max_samples:,} dialogues)...")
            ds = load_dataset(
                "jingyaogong/minimind_dataset",
                data_files=fname,
                split="train",
                streaming=True,
            )
            for row in ds:
                conv = row.get("conversations") or row.get("messages") or []
                cleaned = _clean_dialogue(conv)
                if cleaned:
                    dialogues.append(cleaned)
                    if len(dialogues) >= max_samples:
                        break
        except Exception as exc:
            print(f"[SFT] {fname} failed ({type(exc).__name__}), trying next...")

    if not dialogues:
        raise RuntimeError("未能获取到 SFT 对话数据！")
    print(f"[SFT] Loaded {len(dialogues):,} clean Chinese dialogues.")
    return dialogues


def stream_dpo_pairs(max_pairs: int) -> list[dict]:
    """流式拉取 DPO 偏好对齐数据（成对 chosen 好回答 vs rejected 差回答）。"""
    from datasets import load_dataset

    pairs: list[dict] = []
    print(f"[DPO] Streaming jingyaogong/minimind_dataset/dpo.jsonl ({max_pairs:,} pairs)...")
    ds = load_dataset(
        "jingyaogong/minimind_dataset",
        data_files="dpo.jsonl",
        split="train",
        streaming=True,
    )
    for row in ds:
        chosen = _clean_dialogue(row.get("chosen") or [])
        rejected = _clean_dialogue(row.get("rejected") or [])
        if not chosen or not rejected:
            continue
        # 确保是同一个用户问题对应一好一坏两个回答
        if chosen[0]["content"] != rejected[0]["content"]:
            continue
        if chosen[-1]["content"] == rejected[-1]["content"]:
            continue
        pairs.append({"prompt": chosen[:-1], "chosen": chosen[-1]["content"], "rejected": rejected[-1]["content"]})
        if len(pairs) >= max_pairs:
            break

    if not pairs:
        raise RuntimeError("未能获取到 DPO 偏好对齐数据！")
    print(f"[DPO] Loaded {len(pairs):,} clean preference pairs.")
    return pairs


def train_chinese_bpe_tokenizer(
    corpus_texts: list[str], out_path: Path, vocab_size: int = 6400, cpu_cores: int = 8
) -> None:
    """使用 Rust 引擎在中文语料上现训专属 ByteLevel BPE 分词器（6,400 词表，几秒完成）。"""
    os.environ["RAYON_NUM_THREADS"] = str(cpu_cores)
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    print(f"[Tokenizer] Training {vocab_size}-vocab Chinese BPE tokenizer with {cpu_cores} CPU threads...")
    tokenizer.train_from_iterator(corpus_texts, trainer=trainer, length=len(corpus_texts))
    tokenizer.save(str(out_path))
    print(f"[Tokenizer] Saved to {out_path} (actual vocab={tokenizer.get_vocab_size()})")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare MiniMind 3-stage Chinese datasets & BPE tokenizer")
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--vocab-size", type=int, default=6400, help="专属中文 BPE 词表大小")
    parser.add_argument("--pretrain-docs", type=int, default=150000, help="预训练中文文档数（约 40M~50M tokens）")
    parser.add_argument("--sft-samples", type=int, default=40000, help="SFT 中文对话条数")
    parser.add_argument("--dpo-pairs", type=int, default=8000, help="DPO 好/差回答偏好对数")
    parser.add_argument(
        "--cpu-cores",
        type=int,
        default=0,
        help="由你自由指定的 CPU 核心调用数（0 表示自动『总核数-4』）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cpu_cores = resolve_cpu_cores(args.cpu_cores if args.cpu_cores > 0 else None)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.data_dir / "tokenizer.json"

    # 1. 拉取三阶段中文数据
    pretrain_docs = stream_pretrain_docs(args.pretrain_docs)
    sft_dialogues = stream_sft_dialogues(args.sft_samples)
    dpo_pairs = stream_dpo_pairs(args.dpo_pairs)

    # 2. 用预训练 + SFT 混合语料现训专属中文 6,400 BPE 分词器
    bpe_corpus = pretrain_docs[:60000] + [
        m["content"] for dlg in sft_dialogues[:20000] for m in dlg
    ]
    train_chinese_bpe_tokenizer(bpe_corpus, tok_path, vocab_size=args.vocab_size, cpu_cores=cpu_cores)

    # 3. 多核并行编码预训练集并保存为高速 memmap uint16
    print(f"[Pretrain] Encoding {len(pretrain_docs):,} docs with {cpu_cores} CPU cores...")
    n_chunks = max(1, cpu_cores * 2)
    chunk_sz = (len(pretrain_docs) + n_chunks - 1) // n_chunks
    chunks = [pretrain_docs[i : i + chunk_sz] for i in range(0, len(pretrain_docs), chunk_sz)]

    encoded_parts: list[list[int]] = []
    if cpu_cores > 1 and len(chunks) > 1:
        tasks = [(c, str(tok_path)) for c in chunks]
        with ProcessPoolExecutor(max_workers=cpu_cores) as ex:
            for part in ex.map(_encode_pretrain_chunk, tasks):
                encoded_parts.append(part)
    else:
        encoded_parts.append(_encode_pretrain_chunk((pretrain_docs, str(tok_path))))

    total_tokens = sum(len(p) for p in encoded_parts)
    arr = np.empty(total_tokens, dtype=np.uint16)
    pos = 0
    for part in encoded_parts:
        sub = np.asarray(part, dtype=np.uint16)
        arr[pos : pos + len(sub)] = sub
        pos += len(sub)

    split_pt = int(total_tokens * 0.98)
    arr[:split_pt].tofile(args.data_dir / "pretrain_train.bin")
    arr[split_pt:].tofile(args.data_dir / "pretrain_val.bin")

    # 4. 划分并保存 SFT / DPO JSONL（95% 训练 / 5% 验证）
    sft_cut = int(len(sft_dialogues) * 0.95)
    with open(args.data_dir / "sft_train.jsonl", "w", encoding="utf-8") as f:
        for dlg in sft_dialogues[:sft_cut]:
            f.write(json.dumps({"conversations": dlg}, ensure_ascii=False) + "\n")
    with open(args.data_dir / "sft_val.jsonl", "w", encoding="utf-8") as f:
        for dlg in sft_dialogues[sft_cut:]:
            f.write(json.dumps({"conversations": dlg}, ensure_ascii=False) + "\n")

    dpo_cut = int(len(dpo_pairs) * 0.92)
    with open(args.data_dir / "dpo_train.jsonl", "w", encoding="utf-8") as f:
        for item in dpo_pairs[:dpo_cut]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(args.data_dir / "dpo_val.jsonl", "w", encoding="utf-8") as f:
        for item in dpo_pairs[dpo_cut:]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    tok = load_bpe_tokenizer(tok_path)
    meta = {
        "vocab_size": tok.get_vocab_size(),
        "special_tokens": {
            "pad": PAD_ID,
            "im_start": IM_START_ID,
            "im_end": IM_END_ID,
            "unk": UNK_ID,
        },
        "pretrain_train_tokens": int(split_pt),
        "pretrain_val_tokens": int(total_tokens - split_pt),
        "sft_train_samples": sft_cut,
        "sft_val_samples": len(sft_dialogues) - sft_cut,
        "dpo_train_pairs": dpo_cut,
        "dpo_val_pairs": len(dpo_pairs) - dpo_cut,
        "cpu_cores_used": cpu_cores,
    }
    (args.data_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"All 3-Stage Chinese Datasets Ready! (CPU cores used: {cpu_cores})")
    print(f"Tokenizer     : {tok_path} (vocab={meta['vocab_size']:,})")
    print(f"Pretrain      : train={meta['pretrain_train_tokens']:,} tok | val={meta['pretrain_val_tokens']:,} tok")
    print(f"SFT Dialogues : train={meta['sft_train_samples']:,} | val={meta['sft_val_samples']:,}")
    print(f"DPO Pairs     : train={meta['dpo_train_pairs']:,} | val={meta['dpo_val_pairs']:,}")
    print("=" * 72)


if __name__ == "__main__":
    main()
