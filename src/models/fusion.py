"""
src/models/fusion.py
─────────────────────
Bidirectional cross-attention fusion of WSI and RNA-seq representations.

THE PROBLEM IT SOLVES:
    We have two 512-dim vectors:
        slide_repr  — what the tissue looks like (from WSIEncoder)
        rna_repr    — what the tumour is doing molecularly (from RNAEncoder)

    Simple fusion options and why they're worse:
        concatenate → [1024-dim] → MLP  : loses interaction between modalities
        add / average               : forces both to live in the same space
        cross-attention             : lets each modality query the other ✓

    Cross-attention lets the model ask:
        WSI  → RNA: "given this tissue morphology, which pathways explain it?"
        RNA  → WSI: "given this molecular profile, which patches express it?"

    This interaction is what makes multimodal fusion better than either alone.

ARCHITECTURE:
    Round 1 — WSI attends to RNA pathway tokens:
        Q = slide_repr  (1 token)
        K = V = rna_tokens  (50 pathway tokens)
        → wsi_ctx  (1 × 512)   WSI updated with RNA context

    Round 2 — RNA attends to WSI:
        Q = rna_repr  (1 token)
        K = V = wsi_token  (1 token, the slide repr)
        → rna_ctx  (1 × 512)   RNA updated with WSI context

    Final — concatenate + project:
        [wsi_ctx, rna_ctx] → Linear(1024, 512) → fused (512,)

Reference: Inspired by SurvPath (Chen et al., CVPR 2024)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CrossAttentionBlock(nn.Module):
    """
    Single cross-attention block with residual connection and feed-forward network.

    Standard transformer block except Q comes from modality A
    while K and V come from modality B.

    Parameters
    ----------
    embed_dim : int   Model dimension (512)
    n_heads   : int   Number of attention heads (8)
    ff_dim    : int   Feed-forward inner dimension (1024)
    dropout   : float
    """

    def __init__(
        self,
        embed_dim: int = 512,
        n_heads: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # PyTorch's MultiheadAttention handles Q, K, V projections internally
        self.cross_attn = nn.MultiheadAttention(
            embed_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,  # (B, seq, dim) instead of (seq, B, dim)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        # Feed-forward network — same as standard transformer FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        """
        Parameters
        ----------
        query   : (B, Nq, embed_dim)  or (B, embed_dim) — queries from modality A
        context : (B, Nk, embed_dim)  or (B, embed_dim) — keys/values from modality B

        Returns
        -------
        out : same shape as query input
        """
        # Handle 2D input — unsqueeze to (B, 1, embed_dim) for attention
        squeeze = query.dim() == 2
        if squeeze:
            query = query.unsqueeze(1)  # (B, 1, D)
        if context.dim() == 2:
            context = context.unsqueeze(1)  # (B, 1, D)

        # Cross-attention: Q from query, K and V from context
        attn_out, _ = self.cross_attn(query, context, context)  # (B, Nq, D)

        # Residual + LayerNorm
        query = self.norm1(query + self.dropout(attn_out))

        # Feed-forward + residual
        query = self.norm2(query + self.dropout(self.ffn(query)))

        # Squeeze back to 2D if input was 2D
        if squeeze:
            query = query.squeeze(1)  # (B, D)

        return query


class MultimodalFusion(nn.Module):
    """
    Bidirectional cross-attention fusion of WSI and RNA representations.

    Parameters
    ----------
    embed_dim : int   Must match WSIEncoder and RNAEncoder hidden_dim (512)
    n_heads   : int   Attention heads (8)
    n_layers  : int   Number of cross-attention rounds (2)
    ff_dim    : int   FFN inner dim (1024)
    dropout   : float
    """

    def __init__(
        self,
        embed_dim: int = 512,
        n_heads: int = 8,
        n_layers: int = 2,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # WSI attends to RNA pathway tokens — n_layers rounds
        self.wsi_to_rna = nn.ModuleList(
            [
                CrossAttentionBlock(embed_dim, n_heads, ff_dim, dropout)
                for _ in range(n_layers)
            ]
        )

        # RNA attends to WSI slide token — n_layers rounds
        self.rna_to_wsi = nn.ModuleList(
            [
                CrossAttentionBlock(embed_dim, n_heads, ff_dim, dropout)
                for _ in range(n_layers)
            ]
        )

        # Project concatenated [wsi_ctx, rna_ctx] back to embed_dim
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(
        self,
        slide_repr: Tensor,  # (B, embed_dim)       from WSIEncoder
        rna_repr: Tensor,  # (B, embed_dim)        from RNAEncoder
        rna_tokens: Tensor,  # (B, 50, embed_dim)    per-pathway tokens
    ) -> Tensor:
        """
        Parameters
        ----------
        slide_repr  : (B, embed_dim)
        rna_repr    : (B, embed_dim)
        rna_tokens  : (B, n_pathways, embed_dim)

        Returns
        -------
        fused : (B, embed_dim)  Joint multimodal representation
        """
        # ── Round 1: WSI queries RNA pathways ────────────────────────────────
        # "Given what I see in the tissue, which pathways are relevant?"
        # Q = slide_repr (1 token), K/V = rna_tokens (50 tokens)
        wsi_ctx = slide_repr
        for layer in self.wsi_to_rna:
            wsi_ctx = layer(wsi_ctx, rna_tokens)  # (B, embed_dim)

        # ── Round 2: RNA queries WSI ──────────────────────────────────────────
        # "Given my molecular profile, which tissue features matter?"
        # Q = rna_repr (1 token), K/V = wsi_ctx (1 token)
        rna_ctx = rna_repr
        for layer in self.rna_to_wsi:
            rna_ctx = layer(rna_ctx, wsi_ctx)  # (B, embed_dim)

        # ── Combine: concatenate both contextualised representations ──────────
        fused = torch.cat([wsi_ctx, rna_ctx], dim=-1)  # (B, embed_dim * 2)
        fused = self.out_proj(fused)  # (B, embed_dim)

        return fused


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running MultimodalFusion smoke test ...")

    B = 4
    embed_dim = 512
    n_pathways = 50

    slide_repr = torch.randn(B, embed_dim)
    rna_repr = torch.randn(B, embed_dim)
    rna_tokens = torch.randn(B, n_pathways, embed_dim)

    fusion = MultimodalFusion(
        embed_dim=embed_dim,
        n_heads=8,
        n_layers=2,
        ff_dim=1024,
    )

    n_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print(f"  MultimodalFusion parameters: {n_params:,}")

    fused = fusion(slide_repr, rna_repr, rna_tokens)

    assert fused.shape == (
        B,
        embed_dim,
    ), f"Expected ({B}, {embed_dim}), got {fused.shape}"

    # Verify gradients flow back through both branches
    slide_repr_g = torch.randn(B, embed_dim, requires_grad=True)
    rna_repr_g = torch.randn(B, embed_dim, requires_grad=True)
    rna_tokens_g = torch.randn(B, n_pathways, embed_dim, requires_grad=True)

    fused_g = fusion(slide_repr_g, rna_repr_g, rna_tokens_g)
    fused_g.mean().backward()

    assert slide_repr_g.grad is not None, "No gradient to slide_repr"
    assert rna_repr_g.grad is not None, "No gradient to rna_repr"
    assert rna_tokens_g.grad is not None, "No gradient to rna_tokens"
    print("  Gradient flow: WSI ✓  RNA repr ✓  RNA tokens ✓")

    print(f"\n  fused shape: {fused.shape}")
    print("\nMultimodalFusion smoke test PASSED ✓")
