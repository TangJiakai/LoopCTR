"""LoopCTR: Looped Transformer for Click-Through Rate Prediction.

Sandwich architecture:
  1. Entry Block (unique params): heterogeneous feature projection + grouped self-attention
  2. Loop Block (shared params): iterated L times with weight sharing
  3. Exit Block (unique params): cross-attention + task tower

Key components:
  - MoE on attention V/O projections and FFN sub-layers
  - Hyper-Connected Residuals (HCR) replacing standard residual connections
  - Heterogeneous feature projection with Q-Former compression for long sequences
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.feature_config import DatasetFeatureConfig
from src.models.feature_tokenizer import FeatureTokenizer


# ---------------------------------------------------------------------------
# MoE load balancing loss (Switch Transformer style)
# ---------------------------------------------------------------------------

class _RouterBalance:
    """Collect routing losses for one training forward, including shared calls."""

    def __init__(self, mode: str):
        if mode not in ("masked", "paper"):
            raise ValueError(f"Unknown moe_balance_mode: {mode!r}. Expected 'masked' or 'paper'.")
        self.mode = mode
        self.losses: Dict[nn.Linear, torch.Tensor] = {}
        self.counts: Dict[nn.Linear, torch.Tensor] = {}

    def add(
        self,
        router: nn.Linear,
        logits: torch.Tensor,
        indices: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
    ) -> None:
        experts = logits.size(-1)
        if self.mode == "paper":
            # Original training objective: last call per router, including padding.
            probs = F.softmax(logits, dim=-1).reshape(-1, experts).mean(0)
            freq = torch.bincount(indices.reshape(-1), minlength=experts).float()
            freq = freq / freq.sum().clamp_min(1)
            self.losses[router] = experts * (freq * probs).sum()
            return

        if padding_mask is None:
            valid = logits.new_ones(logits.shape[:-1], dtype=torch.float32)
        else:
            valid = (~padding_mask).float()
            logits = logits.masked_fill(padding_mask.unsqueeze(-1), 0)

        # f_e counts assignments (N * k), while p_e averages over N tokens.
        # Keep reductions in float32 under mixed precision, including empty groups.
        n = valid.sum()
        weights = valid.unsqueeze(-1)
        counts = valid.new_zeros(experts)
        counts.scatter_add_(0, indices.reshape(-1), weights.expand_as(indices).reshape(-1))
        freq = counts / (n.clamp_min(1) * indices.size(-1))
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        prob_sum = (probs * weights).reshape(-1, experts).sum(0)

        # N * L_bal for this call. Average within each shared router so adding
        # loops does not implicitly increase the regularization coefficient.
        weighted_loss = experts * (freq * prob_sum).sum()
        self.losses[router] = self.losses.get(router, 0) + weighted_loss
        self.counts[router] = self.counts.get(router, 0) + n

    def total(self, model: nn.Module) -> torch.Tensor:
        if self.mode == "paper":
            # Match the original module traversal order, including summation.
            return sum(self.losses[m] for m in model.modules() if m in self.losses)
        return sum(loss / self.counts[r].clamp_min(1) for r, loss in self.losses.items())


# ---------------------------------------------------------------------------
# MoE: shared by both FFN-MoE and Attention V/O-MoE
# ---------------------------------------------------------------------------

class MoELayer(nn.Module):
    """Mixture of Experts layer with top-k routing.

    Each expert is a small FFN. A router selects top-k experts per token.
    Supports optional iteration-aware routing via an iteration embedding.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # Router: input -> num_experts logits
        self.router = nn.Linear(input_dim, num_experts, bias=False)

        # Expert FFNs: input_dim -> hidden_dim -> output_dim
        self.expert_w1 = nn.Parameter(torch.empty(num_experts, input_dim, hidden_dim))
        self.expert_w2 = nn.Parameter(torch.empty(num_experts, hidden_dim, output_dim))
        self.expert_b1 = nn.Parameter(torch.zeros(num_experts, hidden_dim))
        self.expert_b2 = nn.Parameter(torch.zeros(num_experts, output_dim))

        self.dropout = nn.Dropout(dropout)

        self._init_params()

    def _init_params(self):
        for i in range(self.num_experts):
            nn.init.xavier_uniform_(self.expert_w1[i])
            nn.init.xavier_uniform_(self.expert_w2[i])

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, L, input_dim) or (B, input_dim)
            padding_mask: True for positions excluded from the auxiliary loss
            balance: collector for this forward pass, if requested

        Returns:
            output: same shape as x but last dim = output_dim
        """
        orig_shape = x.shape
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, D)
            if padding_mask is not None:
                padding_mask = padding_mask.reshape(-1, 1)

        B, L, D = x.shape

        # Router logits: (B, L, num_experts)
        router_logits = self.router(x)
        # Top-k selection
        topk_vals, topk_idx = torch.topk(router_logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)  # (B, L, top_k)

        if balance is not None:
            balance.add(self.router, router_logits, topk_idx, padding_mask)

        # Compute all expert outputs at once using einsum
        # x: (B, L, D), expert_w1: (E, D, H) -> (B, L, E, H)
        h = torch.einsum("bld,edh->bleh", x, self.expert_w1) + self.expert_b1
        h = F.silu(h)
        h = self.dropout(h)
        # h: (B, L, E, H), expert_w2: (E, H, O) -> (B, L, E, O)
        expert_out = torch.einsum("bleh,eho->bleo", h, self.expert_w2) + self.expert_b2

        # Gather selected experts: (B, L, top_k, O)
        topk_idx_expanded = topk_idx.unsqueeze(-1).expand(-1, -1, -1, expert_out.size(-1))
        selected = torch.gather(expert_out, 2, topk_idx_expanded)

        # Weighted sum: (B, L, O)
        output = (selected * topk_weights.unsqueeze(-1)).sum(dim=2)

        if len(orig_shape) == 2:
            output = output.squeeze(1)

        return output


# ---------------------------------------------------------------------------
# MoE-Attention: Q/K standard, V/O via MoE
# ---------------------------------------------------------------------------

class MoEAttention(nn.Module):
    """Multi-head attention with MoE on V and O projections.

    Q and K use standard linear projections. V and O projections use MoE
    routing. Both V-MoE and O-MoE route based on the **original input x**
    (i.e. the same routing decisions), but transform different tensors:
      - V-MoE: transforms x → value vectors
      - O-MoE: transforms attention output using routing decided by x
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_experts: int = 4,
        top_k: int = 2,
        d_attn: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        # Standard Q, K projections
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)

        # Shared router for V and O (routing based on input x)
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.num_experts = num_experts
        self.top_k = top_k

        # V expert weights: d_model -> d_attn -> d_model
        self.v_expert_w1 = nn.Parameter(torch.empty(num_experts, d_model, d_attn))
        self.v_expert_w2 = nn.Parameter(torch.empty(num_experts, d_attn, d_model))
        self.v_expert_b1 = nn.Parameter(torch.zeros(num_experts, d_attn))
        self.v_expert_b2 = nn.Parameter(torch.zeros(num_experts, d_model))

        # O expert weights: d_model -> d_attn -> d_model
        self.o_expert_w1 = nn.Parameter(torch.empty(num_experts, d_model, d_attn))
        self.o_expert_w2 = nn.Parameter(torch.empty(num_experts, d_attn, d_model))
        self.o_expert_b1 = nn.Parameter(torch.zeros(num_experts, d_attn))
        self.o_expert_b2 = nn.Parameter(torch.zeros(num_experts, d_model))

        self.attn_dropout = nn.Dropout(dropout)

        self._init_expert_params()

    def _init_expert_params(self):
        for w in [self.v_expert_w1, self.v_expert_w2,
                  self.o_expert_w1, self.o_expert_w2]:
            for i in range(self.num_experts):
                nn.init.xavier_uniform_(w[i])

    def _apply_moe(
        self,
        data: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
    ) -> torch.Tensor:
        """Apply MoE transform to data using pre-computed routing."""
        # data: (B, L, D)
        # Compute all expert outputs
        h = torch.einsum("bld,edh->bleh", data, w1) + b1        # (B, L, E, H)
        h = F.silu(h)
        expert_out = torch.einsum("bleh,eho->bleo", h, w2) + b2  # (B, L, E, O)

        # Gather selected experts
        topk_idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, -1, expert_out.size(-1))
        selected = torch.gather(expert_out, 2, topk_idx_exp)     # (B, L, top_k, O)

        # Weighted sum
        return (selected * topk_weights.unsqueeze(-1)).sum(dim=2)  # (B, L, O)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Self-attention with MoE V/O (both routed by x).

        Args:
            x: (B, L, d_model)
            key_padding_mask: (B, L), True for positions to IGNORE
            attn_mask: (L, L), True for positions to BLOCK

        Returns:
            (B, L, d_model)
        """
        B, L, _ = x.shape

        # Shared routing decision based on input x
        router_logits = self.router(x)                              # (B, L, E)
        topk_vals, topk_idx = torch.topk(router_logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)                # (B, L, top_k)

        if balance is not None:
            balance.add(self.router, router_logits, topk_idx, key_padding_mask)

        # Q, K: standard linear
        q = self.w_q(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        # V: MoE transform of x, routed by x
        v = self._apply_moe(x, topk_idx, topk_weights,
                            self.v_expert_w1, self.v_expert_b1,
                            self.v_expert_w2, self.v_expert_b2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"),
            )
        attn = F.softmax(attn, dim=-1)
        # NaN guard: all-masked rows produce NaN after softmax → replace with 0
        attn = attn.nan_to_num(0.0)
        attn = self.attn_dropout(attn)

        # Attend
        out = torch.matmul(attn, v)                                # (B, H, L, d_h)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)

        # O: MoE transform of attention output, routed by x (same routing)
        out = self._apply_moe(out, topk_idx, topk_weights,
                              self.o_expert_w1, self.o_expert_b1,
                              self.o_expert_w2, self.o_expert_b2)
        return out


# ---------------------------------------------------------------------------
# Hyper Connection (without Sinkhorn)
# ---------------------------------------------------------------------------

class HyperConnection(nn.Module):
    """Hyper-Connected Residual (HCR), based on Zhu et al., arXiv:2409.19606.

    Replaces standard residual ``y = x + F(x)`` with multi-stream routing.

    Hidden state is expanded into *n* parallel streams. Each sublayer is
    wrapped by a connection with:

    Width connection (before sublayer):
      static_h: (n, n+1) matrix — col 0 is h_pre (A_m), cols 1..n is h_res (A_r)
      dynamic: alpha_pre * tanh(norm(residuals) @ phi_alpha) + static_h
      → produces branch_input (from h_pre col) and mixed residuals (from h_res cols)

    Depth connection (after sublayer):
      h_post: alpha_post * tanh(norm(residuals) @ phi_beta) + static_h_post
      → residuals += branch_output ⊗ h_post

    Init recovers standard residual: h_pre = one-hot, h_res = I, h_post = 1.
    phi_fused init to 0, alpha scales init to 1e-2.
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int = 2,
        layer_idx: int = 0,
        alpha_init_scale: float = 1e-2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        n = n_streams

        self.norm = nn.RMSNorm(d_model, eps=1e-6)

        # phi_fused: (d_model, n+1+1) → alpha_out (n+1) + beta_out (1)
        # init to 0 so dynamic part starts at 0
        self.phi_fused = nn.Parameter(torch.zeros(d_model, n + 2))

        # alpha_pre, alpha_post: learnable scales for dynamic components
        self.alpha_pre = nn.Parameter(torch.tensor(alpha_init_scale))
        self.alpha_post = nn.Parameter(torch.tensor(alpha_init_scale))

        # static_h: (n, n+1) — col 0 = h_pre (A_m), cols 1..n = h_res (A_r)
        # h_pre: one-hot selecting stream (layer_idx % n)
        # h_res: identity matrix
        init_residual_index = layer_idx % n
        init_h_pre = torch.zeros(n, 1)
        init_h_pre[init_residual_index, 0] = 1.0
        init_h_res = torch.eye(n)
        self.static_h = nn.Parameter(torch.cat([init_h_pre, init_h_res], dim=1))

        # static_h_post (B weights): (n,), init to 1
        self.static_h_post = nn.Parameter(torch.ones(n))

    def width_connection(
        self, residuals: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute branch input and mix residual streams.

        Args:
            residuals: (B, L, n, d) — multi-stream state

        Returns:
            branch_input: (B, L, d) — input to sublayer
            residuals: (B, L, n, d) — mixed residual streams
            h_post: (B, L, n) — depth-connection weights for later
        """
        n = self.n_streams

        # Dynamic part: norm each stream independently, then project
        # norm applied per-stream: (B, L, n, d) → norm on last dim per token per stream
        normed = self.norm(residuals)  # RMSNorm on last dim, works on (B,L,n,d)

        # fused projection: (B, L, n, d) @ (d, n+2) → (B, L, n, n+2)
        fused_output = normed @ self.phi_fused  # (B, L, n, n+2)

        # Split: alpha_out (n+1 cols) for h_pre+h_res, beta_out (1 col) for h_post
        alpha_out = fused_output[..., :n + 1]  # (B, L, n, n+1)
        beta_out = fused_output[..., n + 1]    # (B, L, n)

        # h = alpha_pre * tanh(alpha_out) + static_h
        # h: (B, L, n, n+1), static_h: (n, n+1) broadcast
        h = self.alpha_pre * torch.tanh(alpha_out) + self.static_h

        # h_post = alpha_post * tanh(beta_out) + static_h_post
        # h_post: (B, L, n), static_h_post: (n,) broadcast
        h_post = self.alpha_post * torch.tanh(beta_out) + self.static_h_post

        # mix_h = einsum(h, residuals, '... s t, ... s d -> ... t d')
        # h: (B, L, n, n+1), residuals: (B, L, n, d) → mix_h: (B, L, n+1, d)
        mix_h = torch.einsum("blst,blsd->bltd", h, residuals)

        # Split: col 0 = branch_input, cols 1..n = updated residuals
        branch_input = mix_h[..., 0, :]   # (B, L, d)
        residuals = mix_h[..., 1:, :]     # (B, L, n, d)

        return branch_input, residuals, h_post

    def depth_connection(
        self,
        branch_output: torch.Tensor,
        residuals: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """Distribute sublayer output back to streams.

        Args:
            branch_output: (B, L, d) — sublayer output
            residuals: (B, L, n, d) — mixed residual streams
            h_post: (B, L, n) — distribution weights

        Returns:
            residuals: (B, L, n, d) — updated streams
        """
        # einsum(branch_output, h_post, 'b ... d, b ... s -> b ... s d')
        output = torch.einsum("bld,bls->blsd", branch_output, h_post)
        return residuals + output


# ---------------------------------------------------------------------------
# Q-Former: sequence compression for long sequences
# ---------------------------------------------------------------------------

class QFormerCompressor(nn.Module):
    """Q-Former-style sequence compressor for long behavior sequences.

    Uses learnable query vectors to attend over the full sequence via
    cross-attention, producing a fixed number of compressed tokens.
    """

    def __init__(
        self,
        d_model: int,
        num_queries: int = 16,
        n_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(
            torch.empty(num_queries, d_model).normal_(std=0.02)
        )

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "cross_attn": nn.MultiheadAttention(
                    d_model, n_heads, dropout=dropout, batch_first=True
                ),
                "norm1": nn.RMSNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model),
                    nn.Dropout(dropout),
                ),
                "norm2": nn.RMSNorm(d_model),
            }))

    def forward(
        self,
        seq: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compress a long sequence into num_queries tokens.

        Args:
            seq: (B, L, d) sequence embeddings
            seq_mask: (B, L) True for valid positions

        Returns:
            compressed: (B, num_queries, d)
            compressed_mask: (B, num_queries), False for empty histories
        """
        B = seq.size(0)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, Q, d)

        # Avoid an all-masked softmax on empty rows. Discard their outputs below.
        has_history = seq_mask.any(dim=1, keepdim=True)
        kpm = ~seq_mask & has_history

        for layer in self.layers:
            # Cross-attention: queries attend to sequence
            q_normed = layer["norm1"](q)
            q_attn, _ = layer["cross_attn"](q_normed, seq, seq, key_padding_mask=kpm)
            q = q + q_attn

            # FFN
            q = q + layer["ffn"](layer["norm2"](q))

        compressed_mask = has_history.expand(-1, self.num_queries)
        return q.masked_fill(~compressed_mask.unsqueeze(-1), 0), compressed_mask


# ---------------------------------------------------------------------------
# LoopCTR Embedding: heterogeneous feature projection
# ---------------------------------------------------------------------------

class LoopCTREmbedding(nn.Module):
    """Embedding layer for LoopCTR with heterogeneous feature projection.

    Group-specific projections:
      - Global features: each field gets its own linear transform (per-field)
      - Sequence features: each sequence group gets its own linear transform,
        shared across positions within that group

    Sequence handling:
      - Short sequences (max_len <= threshold): kept as token-level embeddings
      - Long sequences (max_len > threshold): compressed via Q-Former
    """

    def __init__(
        self,
        feature_config: DatasetFeatureConfig,
        embed_dim: int,
        long_seq_threshold: int = 200,
        qformer_num_queries: int = 16,
        qformer_n_heads: int = 4,
        qformer_num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc = feature_config
        self.embed_dim = embed_dim
        self.long_seq_threshold = long_seq_threshold

        # Base tokenizer (embedding tables only, no stream combination)
        self.tokenizer = FeatureTokenizer(feature_config, embed_dim)

        # --- Identify semantic groups + long vs short for sequence handling ---
        self._semantic_groups = feature_config.seq_semantic_groups()

        # Long groups: compress via Q-Former
        self._long_groups: set = set()
        self.qformer_compressors = nn.ModuleDict()
        for group_name, max_len, _ in self._semantic_groups:
            if max_len >= long_seq_threshold:
                self._long_groups.add(group_name)
                self.qformer_compressors[group_name] = QFormerCompressor(
                    d_model=embed_dim,
                    num_queries=qformer_num_queries,
                    n_heads=qformer_n_heads,
                    num_layers=qformer_num_layers,
                    dropout=dropout,
                )

        # --- Per-field projection for global features (heterogeneous → unified) ---
        num_global = (
            len(feature_config.sparse_features)
            + len(feature_config.dense_features)
            + len(feature_config.multihot_features)
        )
        self.global_projections = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(num_global)
        ])

        # --- Per-group projection for sequence groups ---
        self.seq_group_projections = nn.ModuleDict()
        for group_name, _, _ in self._semantic_groups:
            self.seq_group_projections[group_name] = nn.Linear(embed_dim, embed_dim)

        # --- Shared <bos>/<eos> special tokens for sequence groups ---
        self.seq_bos = nn.Parameter(torch.empty(1, 1, embed_dim).normal_(std=0.02))
        self.seq_eos = nn.Parameter(torch.empty(1, 1, embed_dim).normal_(std=0.02))

    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Embed all features with heterogeneous feature projection.

        Returns:
            global_emb: (B, F_global, d) — per-field projected
            seq_groups: list of (B, T_i, d) — one per sequence group
            seq_group_masks: list of (B, T_i) — masks for each group
        """
        tok = self.tokenizer(batch)

        # --- 1. Global features: per-field projection ---
        # global_emb: (B, F, d) — apply independent linear per field
        global_emb = tok.global_emb
        projected_fields = []
        for i in range(global_emb.size(1)):
            projected_fields.append(self.global_projections[i](global_emb[:, i, :]).unsqueeze(1))
        global_emb = torch.cat(projected_fields, dim=1)  # (B, F, d)

        # --- 2. Sequence features: merge same-group, per-group projection, then Q-Former if long ---
        tok = tok.merge_by_group(self.fc)

        seq_groups: List[torch.Tensor] = []
        seq_group_masks: List[torch.Tensor] = []

        for stream, mask, name in zip(tok.seq_streams, tok.seq_masks, tok.seq_names):
            # Per-group projection (shared across positions within group)
            if name in self.seq_group_projections:
                stream = self.seq_group_projections[name](stream)
            if name in self._long_groups:
                compressed, comp_mask = self.qformer_compressors[name](stream, mask)
                seq_groups.append(compressed)
                seq_group_masks.append(comp_mask)
            else:
                seq_groups.append(stream)
                seq_group_masks.append(mask)

        if not seq_groups:
            B = global_emb.size(0)
            device = global_emb.device
            seq_groups.append(torch.zeros(B, 1, self.embed_dim, device=device))
            seq_group_masks.append(torch.ones(B, 1, dtype=torch.bool, device=device))

        # --- 4. Wrap each sequence group with shared <bos>/<eos> ---
        # bos/eos are only valid when the sequence itself is non-empty
        B = global_emb.size(0)
        bos = self.seq_bos.expand(B, -1, -1)  # (B, 1, d)
        eos = self.seq_eos.expand(B, -1, -1)  # (B, 1, d)

        for i in range(len(seq_groups)):
            # (B,) — True if this sample has at least one valid seq token
            has_valid = seq_group_masks[i].any(dim=1, keepdim=True)  # (B, 1)
            seq_groups[i] = torch.cat([bos, seq_groups[i], eos], dim=1)
            seq_group_masks[i] = torch.cat(
                [has_valid, seq_group_masks[i], has_valid], dim=1
            )

        return global_emb, seq_groups, seq_group_masks


# ---------------------------------------------------------------------------
# Transformer Block with MoE-Attention + MoE-FFN
# ---------------------------------------------------------------------------

class LoopTransformerBlock(nn.Module):
    """Single Transformer block with MoE-Attention + MoE-FFN.

    Residual connections are replaced by Hyper-Connected Residuals (one per sublayer).
    The block operates on multi-stream state H (B, L, n, d) throughout:
      H → [HC_attn: mix→norm→attn→distribute] → [HC_ffn: mix→norm→ffn→distribute] → H'

    Pre-norm architecture. Designed to be called multiple times with shared weights.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 256,
        d_attn: int = 64,
        num_experts: int = 4,
        top_k: int = 2,
        n_streams: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # HCR for attention sublayer
        self.hc_attn = HyperConnection(d_model, n_streams, layer_idx=0)
        self.attn = MoEAttention(
            d_model=d_model, n_heads=n_heads,
            num_experts=num_experts, top_k=top_k,
            d_attn=d_attn, dropout=dropout,
        )

        # HCR for FFN sublayer
        self.hc_ffn = HyperConnection(d_model, n_streams, layer_idx=1)
        self.ffn_moe = MoELayer(
            input_dim=d_model, output_dim=d_model, hidden_dim=d_ff,
            num_experts=num_experts, top_k=top_k, dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        H: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Forward pass on multi-stream state.

        Args:
            H: (B, L, n, d) — multi-stream hidden state
            key_padding_mask: (B, L), True for positions to ignore
            attn_mask: (L, L), True for positions to BLOCK

        Returns:
            H: (B, L, n, d) — updated multi-stream state
        """
        # --- Attention sublayer via HCR ---
        branch_in, H_res, h_post = self.hc_attn.width_connection(H)
        attn_out = self.attn(
            branch_in, key_padding_mask=key_padding_mask, attn_mask=attn_mask, balance=balance,
        )
        attn_out = self.dropout(attn_out)
        H = self.hc_attn.depth_connection(attn_out, H_res, h_post)

        # --- FFN sublayer via HCR ---
        branch_in, H_res, h_post = self.hc_ffn.width_connection(H)
        ffn_out = self.ffn_moe(branch_in, padding_mask=key_padding_mask, balance=balance)
        ffn_out = self.dropout(ffn_out)
        H = self.hc_ffn.depth_connection(ffn_out, H_res, h_post)

        return H


# ---------------------------------------------------------------------------
# MoE Cross-Attention (for Exit block: global queries, sequence K/V)
# ---------------------------------------------------------------------------

class MoECrossAttention(nn.Module):
    """Cross-attention with MoE on V and O projections.

    Q comes from one set of tokens, K/V from another.
    Q/K use standard linear. V-MoE routes by kv_tokens, O-MoE routes by
    q_tokens (same principle: routing is based on the input to that projection).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_experts: int = 4,
        top_k: int = 2,
        d_attn: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)

        # V-MoE: routes by kv_tokens
        self.v_moe = MoELayer(
            input_dim=d_model, output_dim=d_model, hidden_dim=d_attn,
            num_experts=num_experts, top_k=top_k, dropout=dropout,
        )
        # O-MoE: routes by q_tokens
        self.o_moe = MoELayer(
            input_dim=d_model, output_dim=d_model, hidden_dim=d_attn,
            num_experts=num_experts, top_k=top_k, dropout=dropout,
        )
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_tokens: torch.Tensor,
        kv_tokens: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
        q_padding_mask: Optional[torch.Tensor] = None,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Cross-attention.

        Args:
            q_tokens: (B, Lq, d)
            kv_tokens: (B, Lkv, d)
            kv_padding_mask: (B, Lkv), True = ignore
            q_padding_mask: (B, Lq), True for bypassed Exit queries
            balance: collector for this forward pass, if requested

        Returns:
            (B, Lq, d)
        """
        B, Lq, _ = q_tokens.shape
        Lkv = kv_tokens.size(1)

        q = self.w_q(q_tokens).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(kv_tokens).view(B, Lkv, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_moe(kv_tokens, padding_mask=kv_padding_mask, balance=balance)
        v = v.view(B, Lkv, self.n_heads, self.d_head).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if kv_padding_mask is not None:
            attn = attn.masked_fill(
                kv_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )
        attn = F.softmax(attn, dim=-1)
        attn = attn.nan_to_num(0.0)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)

        # O-MoE: routing based on q_tokens, transforming attention output
        # Use q_tokens for routing, but transform `out`
        router_logits = self.o_moe.router(q_tokens)
        topk_vals, topk_idx = torch.topk(router_logits, self.o_moe.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)

        if balance is not None:
            balance.add(self.o_moe.router, router_logits, topk_idx, q_padding_mask)

        h = torch.einsum("bld,edh->bleh", out, self.o_moe.expert_w1) + self.o_moe.expert_b1
        h = F.silu(h)
        expert_out = torch.einsum("bleh,eho->bleo", h, self.o_moe.expert_w2) + self.o_moe.expert_b2
        topk_idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, -1, expert_out.size(-1))
        selected = torch.gather(expert_out, 2, topk_idx_exp)
        out = (selected * topk_weights.unsqueeze(-1)).sum(dim=2)

        return out


class ExitCrossAttentionBlock(nn.Module):
    """Exit block: global features cross-attend to sequence features.

    Pre-norm cross-attention + MoE-FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 256,
        d_attn: int = 64,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm_q = nn.RMSNorm(d_model)
        self.norm_kv = nn.RMSNorm(d_model)
        self.cross_attn = MoECrossAttention(
            d_model=d_model, n_heads=n_heads,
            num_experts=num_experts, top_k=top_k,
            d_attn=d_attn, dropout=dropout,
        )

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn_moe = MoELayer(
            input_dim=d_model, output_dim=d_model, hidden_dim=d_ff,
            num_experts=num_experts, top_k=top_k, dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_tokens: torch.Tensor,
        kv_tokens: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
        q_padding_mask: Optional[torch.Tensor] = None,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            q_tokens: (B, Lq, d) — global features
            kv_tokens: (B, Lkv, d) — sequence features
            kv_padding_mask: (B, Lkv), True = ignore
            q_padding_mask: (B, Lq), True for bypassed Exit queries
            balance: collector for this forward pass, if requested

        Returns:
            (B, Lq, d) — updated global features
        """
        # Cross-attention with pre-norm
        q_norm = self.norm_q(q_tokens)
        kv_norm = self.norm_kv(kv_tokens)
        attn_out = self.cross_attn(
            q_norm, kv_norm, kv_padding_mask=kv_padding_mask,
            q_padding_mask=q_padding_mask, balance=balance,
        )
        q_tokens = q_tokens + self.dropout(attn_out)

        # FFN with pre-norm
        ffn_out = self.ffn_moe(self.norm2(q_tokens), padding_mask=q_padding_mask, balance=balance)
        q_tokens = q_tokens + self.dropout(ffn_out)

        return q_tokens


# ---------------------------------------------------------------------------
# LoopCTR Model
# ---------------------------------------------------------------------------

class LoopCTR(nn.Module):
    """LoopCTR: Looped Transformer for CTR prediction.

    Sandwich architecture:
      - Entry Block: heterogeneous feature projection + grouped self-attention
      - Loop Block: asymmetric attention over sequence and global tokens (shared params, L iterations)
      - Exit Block: cross-attention (global as Q, sequences as K/V) + task tower

    Training returns one logit tensor per exit. Evaluation returns the final exit.
    """

    def __init__(
        self,
        feature_config: DatasetFeatureConfig,
        embed_dim: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        d_attn: int = 64,
        num_experts: int = 4,
        top_k: int = 2,
        loop_count: int = 2,
        n_streams: int = 2,
        dropout: float = 0.1,
        # Q-Former compression
        long_seq_threshold: int = 200,
        qformer_num_queries: int = 16,
        qformer_n_heads: int = 4,
        qformer_num_layers: int = 1,
        # Prediction head
        head_hidden_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.loop_count = loop_count

        if head_hidden_dims is None:
            head_hidden_dims = [128, 64]

        # --- Embedding with heterogeneous feature projection ---
        self.embedding = LoopCTREmbedding(
            feature_config=feature_config,
            embed_dim=embed_dim,
            long_seq_threshold=long_seq_threshold,
            qformer_num_queries=qformer_num_queries,
            qformer_n_heads=qformer_n_heads,
            qformer_num_layers=qformer_num_layers,
            dropout=dropout,
        )

        self.n_streams = n_streams

        # --- Entry block: independent self-attention per group ---
        self.entry_block = LoopTransformerBlock(
            d_model=embed_dim, n_heads=n_heads, d_ff=d_ff, d_attn=d_attn,
            num_experts=num_experts, top_k=top_k,
            n_streams=n_streams, dropout=dropout,
        )

        # --- Loop block: shared params, T iterations ---
        self.loop_block = LoopTransformerBlock(
            d_model=embed_dim, n_heads=n_heads, d_ff=d_ff, d_attn=d_attn,
            num_experts=num_experts, top_k=top_k,
            n_streams=n_streams, dropout=dropout,
        )

        # --- Exit block: cross-attention (global Q, seq K/V) ---
        self.exit_block = ExitCrossAttentionBlock(
            d_model=embed_dim, n_heads=n_heads, d_ff=d_ff, d_attn=d_attn,
            num_experts=num_experts, top_k=top_k, dropout=dropout,
        )

        # --- Output: pool global tokens → MLP ---
        num_global = (
            len(feature_config.sparse_features)
            + len(feature_config.dense_features)
            + len(feature_config.multihot_features)
        )
        layers = []
        in_dim = num_global * embed_dim
        for h_dim in head_hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.output_layer = nn.Sequential(*layers)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.Embedding):
            if not module.weight.requires_grad:
                return  # skip frozen pretrained embeddings
            nn.init.xavier_normal_(module.weight)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        balance_mode: Optional[str] = None,
    ) -> torch.Tensor | List[torch.Tensor] | Tuple[List[torch.Tensor], torch.Tensor]:
        """Forward pass.

        Args:
            batch: dict from CTRCollator
            balance_mode: request the training auxiliary loss ("masked" or "paper")

        Returns:
            Training returns L+1 logits tensors, or (logits, auxiliary loss)
            when requested. Evaluation always returns the final logits tensor.
        """
        balance = _RouterBalance(balance_mode) if self.training and balance_mode is not None else None
        # 1. Embedding → global + separate seq groups
        global_emb, seq_groups, seq_group_masks = self.embedding(batch)
        # global_emb: (B, F_global, d)
        # seq_groups: list of (B, T_i, d)
        # seq_group_masks: list of (B, T_i)

        B = global_emb.size(0)
        num_global = global_emb.size(1)

        # 2. Expand to multi-stream & concatenate
        def _expand(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(-2).expand(-1, -1, self.n_streams, -1).clone()

        global_mask = torch.ones(B, num_global, dtype=torch.bool, device=global_emb.device)
        all_masks = seq_group_masks + [global_mask]

        # 3. Entry block: independent self-attention per group, then concatenate
        all_H = []
        for s_emb, s_mask in zip(seq_groups, seq_group_masks):
            s_H = self.entry_block(_expand(s_emb), key_padding_mask=~s_mask, balance=balance)
            all_H.append(s_H)
        global_H = self.entry_block(_expand(global_emb), balance=balance)  # global: no padding
        all_H.append(global_H)
        H = torch.cat(all_H, dim=1)                   # (B, L_total, n, d)

        mask = torch.cat(all_masks, dim=1)                  # (B, L_total)
        pad_mask = ~mask

        # 4. Build structural mask for loop block
        #    Layout: [seq..., global]. Seq tokens have full attention among
        #    themselves. Global tokens have full attention + can see all seq.
        #    Seq tokens CANNOT see global tokens.
        L_total = mask.size(1)
        num_seq = L_total - num_global
        loop_mask = torch.zeros(L_total, L_total, dtype=torch.bool, device=global_emb.device)
        if num_seq > 0:
            # Block seq rows from attending to global columns
            loop_mask[:num_seq, num_seq:] = True

        # 5. Multi-exit: collect logits at step 0 (entry only) + each loop iteration
        #    Training: returns List[(B,)] with T+1 entries (step 0..T)
        #    Eval: returns (B,) logits from the final iteration only
        all_logits: List[torch.Tensor] = []
        if self.training:
            # Step 0: entry → exit, no loop
            all_logits.append(
                self._exit_and_predict(H, mask, pad_mask, num_global, balance=balance)
            )

        for _ in range(self.loop_count):
            H = self.loop_block(H, key_padding_mask=pad_mask, attn_mask=loop_mask, balance=balance)
            if self.training:
                all_logits.append(
                    self._exit_and_predict(H, mask, pad_mask, num_global, balance=balance)
                )

        if self.training:
            if balance is not None:
                return all_logits, balance.total(self)
            return all_logits
        return self._exit_and_predict(H, mask, pad_mask, num_global)

    def _exit_and_predict(
        self,
        H: torch.Tensor,
        mask: torch.Tensor,
        pad_mask: torch.Tensor,
        num_global: int,
        balance: Optional[_RouterBalance] = None,
    ) -> torch.Tensor:
        """Run exit block (cross-attention) + prediction head.

        Does NOT modify H (safe to call at each loop iteration).

        Args:
            H: (B, L_total, n, d) — multi-stream state
            mask: (B, L_total) — True = valid
            pad_mask: (B, L_total) — True = ignore (inverted mask)
            num_global: number of global feature tokens

        Returns:
            logits: (B,)
        """
        x = H.sum(dim=-2)  # (B, L_total, d) — collapse streams
        global_out = x[:, -num_global:, :]
        seq_out = x[:, :-num_global, :]
        seq_mask_all = mask[:, :-num_global]
        seq_has_valid = seq_mask_all.any(dim=1)
        # Rows that bypass Exit have no active queries for its O and FFN routers.
        q_padding_mask = (~seq_has_valid[:, None]).expand(-1, num_global) if balance is not None else None
        exit_out = self.exit_block(
            global_out, seq_out, kv_padding_mask=pad_mask[:, :-num_global],
            q_padding_mask=q_padding_mask, balance=balance,
        )
        global_out = torch.where(
            seq_has_valid[:, None, None], exit_out, global_out
        )

        # Pool global tokens → MLP
        B = global_out.size(0)
        pooled = global_out.reshape(B, -1)               # (B, num_global * d)
        return self.output_layer(pooled).squeeze(-1)

    @torch.no_grad()
    def predict_all_loops(
        self, batch: Dict[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        """Inference with logits at every loop depth (step 0..T).

        Used for oracle analysis. Returns T+1 logits tensors.
        """
        global_emb, seq_groups, seq_group_masks = self.embedding(batch)
        B = global_emb.size(0)
        num_global = global_emb.size(1)

        def _expand(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(-2).expand(-1, -1, self.n_streams, -1).clone()

        global_mask = torch.ones(B, num_global, dtype=torch.bool, device=global_emb.device)
        all_masks = seq_group_masks + [global_mask]

        all_H = []
        for s_emb, s_mask in zip(seq_groups, seq_group_masks):
            all_H.append(self.entry_block(_expand(s_emb), key_padding_mask=~s_mask))
        all_H.append(self.entry_block(_expand(global_emb)))
        H = torch.cat(all_H, dim=1)

        mask = torch.cat(all_masks, dim=1)
        pad_mask = ~mask

        # Structural mask for loop block
        L_total = mask.size(1)
        num_seq = L_total - num_global
        loop_mask = torch.zeros(L_total, L_total, dtype=torch.bool, device=global_emb.device)
        if num_seq > 0:
            loop_mask[:num_seq, num_seq:] = True

        all_logits = [self._exit_and_predict(H, mask, pad_mask, num_global)]
        for _ in range(self.loop_count):
            H = self.loop_block(H, key_padding_mask=pad_mask, attn_mask=loop_mask)
            all_logits.append(self._exit_and_predict(H, mask, pad_mask, num_global))

        return all_logits  # List[(B,)], T+1 entries

