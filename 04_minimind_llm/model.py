"""
纯 PyTorch 从零手写现代中文小模型 MiniMind（参考 jingyaogong/minimind 与 Llama-3 / Qwen-2.5 架构）

相比项目 03 (2019 年 GPT-2 架构) 的 4 大现代架构升级（零黑盒，仅 ~250 行）：
1. LayerNorm   -> RMSNorm      : 省去减均值步骤，更快更稳
2. 固定位置表  -> RoPE         : 旋转位置编码，将 Q/K 按位置角度旋转，天然编码“相对距离”
3. 普通 MLP    -> SwiGLU       : 门控前馈网络 down(SiLU(gate(x)) * up(x))，表达力更强
4. 多头 MHA    -> GQA          : 分组查询注意力（如 8 个 Q 头共享 2 组 K/V），推理 KV 显存降 4 倍
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniMindConfig:
    vocab_size: int = 6400        # 专属中文 BPE 词表大小（含 <pad>, <|im_start|>, <|im_end|>, <unk>）
    max_seq_len: int = 512        # 上下文长度（中文 BPE 下 512 tokens ≈ 700~900 汉字！）
    n_layer: int = 8              # Transformer Block 层数
    n_head: int = 8               # Query 注意力头数
    n_kv_head: int = 2            # Key/Value 头数（GQA：每 4 个 Q 头共享 1 组 K/V）
    n_embd: int = 512             # 隐藏层维度 C
    intermediate_size: int = 1408 # SwiGLU 隐藏维度（约 8/3 * n_embd，对齐 64 倍数加速）
    dropout: float = 0.05
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    """
    均方根归一化（Root Mean Square LayerNorm）：
    相比传统 LayerNorm 省去了减均值步骤，只做缩放：x / sqrt(mean(x^2) + eps) * weight。
    几乎所有现代大模型（Llama / Qwen / DeepSeek / Gemma）均已采用 RMSNorm。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope_cos_sin(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    预先计算 RoPE（旋转位置编码）的 cos 与 sin 表（纯实数实现，完美兼容 BF16 与 torch.compile）。
    核心直觉：把向量的每对坐标 (x1, x2) 按座位号 t 旋转不同角度；
    于是两个字的 Q 和 K 做点积时，只取决于它们的相对距离 (t1 - t2)！
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)  # [T, head_dim / 2]
    emb = torch.cat((freqs, freqs), dim=-1)   # [T, head_dim]
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]  # [1, 1, T, head_dim]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 RoPE 旋转应用到 Q [B, H, T, d] 和 K [B, H_kv, T, d] 上。"""
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA 展开：将 [B, n_kv_head, T, d] 复制为 [B, n_kv_head * n_rep, T, d] 以对齐 Q 的头数。"""
    if n_rep == 1:
        return x
    B, n_kv, T, d = x.shape
    return x[:, :, None, :, :].expand(B, n_kv, n_rep, T, d).reshape(B, n_kv * n_rep, T, d)


class GroupedQueryAttention(nn.Module):
    """现代分组查询注意力（GQA + RoPE + FlashAttention）。"""

    def __init__(self, config: MiniMindConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_head * self.head_dim, config.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)       # [B, H, T, d]
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)    # [B, H_kv, T, d]
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)    # [B, H_kv, T, d]

        # 注入旋转位置编码 RoPE（只在 Q 和 K 上旋转，V 保持纯语义内容）
        q, k = apply_rope(q, k, cos, sin)

        # 将 K/V 按组复制以匹配 Q 的头数
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(y))


class SwiGLU(nn.Module):
    """
    现代门控前馈网络（SwiGLU）：
      gate_proj(x) 经过 SiLU 充当“信息阀门”，与 up_proj(x) 逐元素相乘后再由 down_proj 压回 C 维。
    """

    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """单层现代 Transformer 积木：Pre-RMSNorm + GQA(RoPE) + SwiGLU + 残差高速公路。"""

    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniMindLM(nn.Module):
    """
    现代中文对话小模型（约 28.6M 参数，完全兼容 Pretrain / SFT / DPO 三阶段训练）。
    注意：targets 中值为 -100 的位置会自动被 CrossEntropyLoss 忽略（SFT 阶段用来屏蔽用户提问和 padding！）。
    """

    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重共享（输入词表与输出分类头共享同一份 [6400, 512] 矩阵）
        self.tok_embeddings.weight = self.lm_head.weight

        # 预计算 RoPE cos/sin 表（不作为可训练参数）
        cos, sin = precompute_rope_cos_sin(
            config.max_seq_len, config.n_embd // config.n_head, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("o_proj.weight") or pn.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        assert T <= self.config.max_seq_len, f"输入长度 {T} 超出最大上下文 {self.config.max_seq_len}"

        x = self.drop(self.tok_embeddings(idx))  # [B, T, C]
        cos = self.rope_cos[:, :, :T, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(dtype=x.dtype)

        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)

        logits = self.lm_head(x)  # [B, T, vocab_size]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,  # SFT 阶段的核心：-100 位置（用户提问与填充）完全不算扣分！
            )
        return logits, loss

    def configure_optimizers(
        self, weight_decay: float, learning_rate: float, betas: tuple[float, float], device_type: str
    ) -> torch.optim.AdamW:
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=(device_type == "cuda"))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        eos_token_id: int | None = 2,
        repetition_penalty: float = 1.15,
    ) -> torch.Tensor:
        """
        支持「停嘴符自动结束 (eos_token_id)」与「重复惩罚 (repetition_penalty)」的现代自回归生成：
        - 一旦模型吐出 <|im_end|> (id=2)，立刻停止生成，彻底治好胡乱跳戏！
        - repetition_penalty > 1.0 会轻微压低已经说过的词的分数，有效减轻“金融、金融”式复读！
        """
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]  # [B, V]

            # 重复惩罚：压低近期已出现过的 token 分数，减少车轱辘复读
            if repetition_penalty != 1.0:
                recent = idx_cond[:, -64:]
                for b in range(idx.size(0)):
                    seen = torch.unique(recent[b])
                    scores = next_logits[b, seen]
                    next_logits[b, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            next_logits = next_logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)

            if eos_token_id is not None and idx.size(0) == 1 and next_id.item() == eos_token_id:
                break

        if was_training:
            self.train()
        return idx


if __name__ == "__main__":
    cfg = MiniMindConfig()
    net = MiniMindLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    y[:, :10] = -100  # 模拟 SFT 屏蔽前 10 个提问 token
    logits, loss = net(x, y)
    print(f"MiniMindLM params: {net.count_parameters():,} ({net.count_parameters()/1e6:.2f}M)")
    print(f"logits: {tuple(logits.shape)} | masked SFT loss: {loss.item():.4f}")
