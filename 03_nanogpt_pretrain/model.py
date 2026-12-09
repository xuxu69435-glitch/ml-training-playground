"""
纯 PyTorch 从零手写 GPT 语言模型（参考 karpathy/nanoGPT 重构与中文深度注释）

设计目标：
1. 零黑盒框架：仅用不到 260 行纯 PyTorch 完整实现与 GPT-2 同源的 Decoder-only Transformer；
2. 逐行标注张量形状 [B, T, C]（Batch 批大小, Time 序列长度, Channel 嵌入维度），配合 X 光透视；
3. 训练时默认调用 PyTorch 2.x FlashAttention 极速计算，透视时支持返回真实的 [B, H, T, T] 注意力权重矩阵画热力图。
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    block_size: int = 256      # 最大上下文窗口长度 T（模型一次最多往前看多少个 token）
    vocab_size: int = 65       # 词表大小（字符级莎士比亚=65；GPT-2 BPE=50304 向上对齐 64 倍数加速）
    n_layer: int = 6           # Transformer Block 堆叠层数
    n_head: int = 6            # 多头注意力头数（必须整除 n_embd）
    n_embd: int = 384          # 每个 token 的嵌入向量维度 C
    dropout: float = 0.1       # Dropout 比例（防过拟合）
    bias: bool = False         # Linear 与 LayerNorm 是否带偏置（False 略快且现代 LLM 如 Llama/GPT 常用）


# 预设模型规格（方便做 Scaling Law 模型缩放对照实验）
MODEL_PRESETS: dict[str, dict] = {
    "tiny":      dict(n_layer=2,  n_head=2,  n_embd=128, dropout=0.1),  # ~0.4M (char) / ~6.9M (bpe)
    "small":     dict(n_layer=6,  n_head=6,  n_embd=384, dropout=0.15), # ~10.7M (char) / ~30M (bpe)
    "medium":    dict(n_layer=8,  n_head=8,  n_embd=512, dropout=0.1),  # ~25M (char) / ~51M (bpe)
    "gpt2_124m": dict(n_layer=12, n_head=12, n_embd=768, dropout=0.0),  # ~124M (标准 GPT-2 Small 体量)
}


class CausalSelfAttention(nn.Module):
    """
    多头因果自注意力（Multi-Head Causal Self-Attention）—— 大模型真正的核心引擎！

    大白话理解 Q, K, V：
    - Q (Query, 查询) : 当前这个词在问“我需要找什么样的上下文线索？”
    - K (Key,   键)   : 序列里每个词举牌子说明“我身上有什么信息特征”
    - V (Value, 值)   : 每个词真正携带的内容
    - Attention(Q, K, V) = softmax( (Q @ K^T) / sqrt(d) + 因果掩码 ) @ V
    - 因果掩码（Causal Mask）是一个下三角矩阵：确保第 t 个词只能看到第 0..t 个词，绝对偷看不了后面的“未来词”！
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # 一次性用大矩阵乘法同时算出 Q, K, V（比写 3 个 Linear 更快）
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 把多头结果拼接后再做一次线性融合投影
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 预先注册好下三角因果掩码（不作为可训练参数更新，但随模型自动搬运到 GPU）
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape  # [Batch, 序列长度 T, 嵌入维度 C]

        # 1. 一次投影并拆成 Q, K, V，每个形状都是 [B, T, C]
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # 2. 拆分成多头：[B, T, n_head, head_dim] -> 转置为 [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attn_weights = None
        if not return_attn and hasattr(F, "scaled_dot_product_attention"):
            # 训练与正常推理：调用 PyTorch 2.x 底层融合 FlashAttention，速度提升 ~2x 且大幅省显存
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # 显式手写注意力公式（便于原理教学与可视化热力图）
            # [B, H, T, d] @ [B, H, d, T] -> [B, H, T, T]
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            # 把上三角（未来位置）设为 -inf，经过 Softmax 后权重严格变成 0！
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            if return_attn:
                attn_weights = att.detach()
            att = self.attn_dropout(att)
            y = att @ v  # [B, H, T, T] @ [B, H, T, d] -> [B, H, T, d]

        # 3. 把多头重新拼回 [B, T, C]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, attn_weights


class MLP(nn.Module):
    """
    Transformer 前馈网络（Feed-Forward Network）：
    注意力层负责“词与词之间互相沟通交换信息”；
    MLP 层负责每个词拿到上下文信息后，独自做非线性深度思考与知识检索（维度先升 4 倍再压回）。
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)    # [B, T, C] -> [B, T, 4C]
        x = self.gelu(x)    # 平滑非线性激活函数
        x = self.c_proj(x)  # [B, T, 4C] -> [B, T, C]
        return self.dropout(x)


class Block(nn.Module):
    """
    单个 Transformer Decoder 积木块（Pre-LayerNorm 结构）：

        x = x + Attention(LayerNorm(x))   # 残差连接！和项目 01 ResNet-18 一模一样的梯度高速公路
        x = x + MLP(LayerNorm(x))
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_weights = self.attn(self.ln_1(x), return_attn=return_attn)
        x = x + attn_out            # 残差相加 1
        x = x + self.mlp(self.ln_2(x))  # 残差相加 2
        return x, attn_weights


class GPT(nn.Module):
    """
    完整的纯 PyTorch GPT 预训练语言模型。

    张量变形全过程：
      输入 token IDs: [B, T] (整数)
      词嵌入 + 位置嵌入: [B, T, C] (浮点特征矩阵)
      经过 N 层 Transformer Block: [B, T, C]
      最终 LayerNorm + lm_head: [B, T, vocab_size] (每个位置预测下一个词的打分 logits)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # 词表查表矩阵 [vocab_size, C]
                wpe=nn.Embedding(config.block_size, config.n_embd),  # 位置查表矩阵 [block_size, C]
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        # 输出分类头：把 C 维语义向量投影回 vocab_size 个词的打分
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight Tying（权重共享）：输入查表矩阵 wte 与输出分类头 lm_head 共用同一份权重，大幅省参数且提升效果
        self.transformer.wte.weight = self.lm_head.weight

        # 按 GPT-2 论文规范初始化权重
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, non_embedding: bool = False) -> int:
        """统计可训练参数总量（可选是否扣除位置嵌入）。"""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attns: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        device = idx.device
        B, T = idx.shape
        assert T <= self.config.block_size, f"输入序列长度 {T} 超过了上下文窗口 {self.config.block_size}"

        pos = torch.arange(0, T, dtype=torch.long, device=device)  # [T]
        tok_emb = self.transformer.wte(idx)  # [B, T, C]
        pos_emb = self.transformer.wpe(pos)  # [T, C]（自动广播加到每个 batch）
        x = self.transformer.drop(tok_emb + pos_emb)

        attns: list[torch.Tensor] = []
        for block in self.transformer.h:
            x, attn_w = block(x, return_attn=return_attns)
            if return_attns and attn_w is not None:
                attns.append(attn_w)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # 训练模式：对所有 T 个位置都算出 logits，与右移 1 位的 targets 算交叉熵损失
            logits = self.lm_head(x)  # [B, T, vocab_size]
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        else:
            # 推理生成模式：只需要最后一个位置 [-1] 的 logits 来猜下一个词，节省大量算力
            logits = self.lm_head(x[:, [-1], :])  # [B, 1, vocab_size]
            loss = None

        if return_attns:
            return logits, loss, attns
        return logits, loss

    def configure_optimizers(
        self, weight_decay: float, learning_rate: float, betas: tuple[float, float], device_type: str
    ) -> torch.optim.AdamW:
        """
        大模型标准优化器分组策略：
        - 2D 权重矩阵（Linear / Embedding）施加 weight_decay 正则化；
        - 1D 参数（LayerNorm / Bias）不施加 weight_decay，避免破坏归一化尺度。
        """
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        # CUDA 环境下开启 fused=True，把参数更新融合成单个 CUDA 核函数提速
        use_fused = device_type == "cuda"
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> torch.Tensor:
        """
        自回归生成（Autoregressive Generation）：
        一个 token 接一个 token 往后吐——每次把刚猜出来的新词拼到尾巴上，再喂回模型猜下一个！
        - temperature < 1.0 : 更保守、更确定；
        - temperature > 1.0 : 更有创意、但也更容易胡说八道；
        - top_k             : 只保留概率最高的前 K 个候选词参与抽样，屏蔽离谱长尾词。
        """
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            # 若长度超出上下文窗口，只截取最近的 block_size 个 token
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)  # [B, vocab_size]

            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # 按概率分布采样下一个 token
            idx = torch.cat((idx, idx_next), dim=1)

        if was_training:
            self.train()
        return idx


if __name__ == "__main__":
    # 快速自检：验证张量形状与参数量
    cfg = GPTConfig(block_size=256, vocab_size=65, **MODEL_PRESETS["small"])
    net = GPT(cfg)
    dummy_x = torch.randint(0, 65, (2, 32))
    dummy_y = torch.randint(0, 65, (2, 32))
    logits, loss, attns = net(dummy_x, dummy_y, return_attns=True)
    print(f"GPT small params: {net.count_parameters():,} ({net.count_parameters()/1e6:.2f}M)")
    print(f"logits: {tuple(logits.shape)} | loss: {loss.item():.4f} | attn[0]: {tuple(attns[0].shape)}")
