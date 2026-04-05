"""
src/models/wsi_encoder.py
──────────────────────────
Attention-Based Multiple Instance Learning (ABMIL) encoder for WSI patch embeddings.

THE PROBLEM IT SOLVES:
    A tissue slide is cut into ~3,000 patches. Each patch is a 1024-dim vector
    from UNI2. But not all patches are equally important — most are healthy tissue,
    only a few contain the cancerous regions that actually predict survival.

    ABMIL learns to assign a high attention weight to informative patches
    and a low weight to uninformative ones, then takes a weighted sum.
    The attention weights are also our XAI signal — we can visualise which
    tissue regions drove the prediction.

ARCHITECTURE:
    patches (N × 1024)
        → patch projection  (N × 512)    linear + ReLU + dropout
        → gated attention   (N × 1)      softmax weights per patch
        → weighted sum      (512,)       slide representation
        → output projection (512,)       final slide vector

Reference: Ilse et al., "Attention-based Deep MIL", ICML 2018
           https://arxiv.org/abs/1802.04712
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GatedAttentionPool(nn.Module):
    """
    Gated attention pooling over a bag of patch embeddings.

    Computes a scalar attention score per patch using two parallel gates
    (tanh and sigmoid), then returns the weighted sum of patches.

    WHY GATED? The sigmoid gate acts as a filter — it can suppress patches
    entirely (output near 0) even if the tanh gate finds them "interesting".
    This makes the model more selective than vanilla attention.

    Formula:
        a_i = W · (tanh(V · h_i) ⊙ sigmoid(U · h_i))   (scalar per patch)
        A   = softmax(a)                                  (normalised weights)
        z   = Σ_i A_i · h_i                              (weighted sum)

    Parameters
    ----------
    input_dim    : int    Patch feature dim (after projection), e.g. 512
    attention_dim: int    Internal bottleneck dim, e.g. 256
    dropout      : float  Applied to attention logits
    """

    def __init__(
        self,
        input_dim: int = 512,
        attention_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        # Two parallel linear layers — no bias (standard ABMIL formulation)
        self.V = nn.Linear(input_dim, attention_dim, bias=False)  # tanh gate
        self.U = nn.Linear(input_dim, attention_dim, bias=False)  # sigmoid gate
        self.W = nn.Linear(attention_dim, 1, bias=False)  # scoring
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: Tensor,  # (B, N, input_dim)
        mask: Tensor | None = None,  # (B, N)  True=real patch, False=padding
    ) -> tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        h    : (B, N, input_dim)  Projected patch features
        mask : (B, N)             Padding mask — True for real patches

        Returns
        -------
        z      : (B, input_dim)  Slide representation (weighted sum)
        attn_w : (B, N)          Attention weights (sums to 1, use for XAI)
        """
        # Compute gated attention logits
        # tanh(V·h) ⊙ sigmoid(U·h) — element-wise product of two gates
        gate = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))  # (B, N, attention_dim)
        gate = self.dropout(gate)

        a = self.W(gate)  # (B, N, 1)  raw attention logits

        # Mask padding patches before softmax — set their logits to -inf
        if mask is not None:
            a = a.masked_fill(~mask.unsqueeze(-1), float("-inf"))

        # Softmax over the N patches → attention weights sum to 1
        attn_w = torch.softmax(a, dim=1)  # (B, N, 1)

        # Weighted sum of patch features
        z = (attn_w * h).sum(dim=1)  # (B, input_dim)

        return z, attn_w.squeeze(-1)  # (B, input_dim), (B, N)


class WSIEncoder(nn.Module):
    """
    Full WSI encoder: project patches → ABMIL attention pooling → slide vector.

    Parameters
    ----------
    input_dim    : int    UNI2 patch embedding dim (1024)
    hidden_dim   : int    Slide representation dim (512)
    attention_dim: int    ABMIL bottleneck (256)
    dropout      : float
    """

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 512,
        attention_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        # Project UNI2 1024-dim patches down to hidden_dim
        self.patch_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Attention pooling: N patches → 1 slide vector
        self.attn_pool = GatedAttentionPool(hidden_dim, attention_dim, dropout)

        # Final projection after pooling
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        patches: Tensor,  # (B, N, 1024)
        mask: Tensor | None = None,  # (B, N)  True=real patch
    ) -> tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        patches : (B, N, 1024)  UNI2 patch embeddings
        mask    : (B, N)        Padding mask (True = real patch)

        Returns
        -------
        slide_repr   : (B, hidden_dim)  Slide-level feature vector
        attn_weights : (B, N)           Per-patch attention weights for XAI
        """
        # Project each patch from 1024 → hidden_dim
        h = self.patch_proj(patches)  # (B, N, hidden_dim)

        # Attention pooling: N patches → 1 vector
        z, attn_w = self.attn_pool(h, mask)  # (B, hidden_dim), (B, N)

        # Final projection
        slide_repr = self.out_proj(z)  # (B, hidden_dim)

        return slide_repr, attn_w


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running WSIEncoder smoke test ...")

    B = 2  # 2 patients in batch
    N = 500  # 500 patches per slide
    D = 1024  # UNI2 embedding dim

    patches = torch.randn(B, N, D)

    # Simulate padding: patient 0 has 500 real patches, patient 1 has 300
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[1, 300:] = False  # last 200 are padding for patient 1

    encoder = WSIEncoder(input_dim=D, hidden_dim=512, attention_dim=256)

    # Count parameters
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  WSIEncoder parameters: {n_params:,}")

    slide_repr, attn_w = encoder(patches, mask)

    # Shape checks
    assert slide_repr.shape == (
        B,
        512,
    ), f"Expected slide_repr (2, 512), got {slide_repr.shape}"
    assert attn_w.shape == (B, N), f"Expected attn_w (2, 500), got {attn_w.shape}"

    # Attention weights should sum to ~1 for real patches
    # (padding patches get -inf before softmax → ~0 weight)
    attn_sum_0 = attn_w[0].sum().item()
    attn_sum_1 = attn_w[1, :300].sum().item()  # only real patches
    print(
        f"  Attention sum patient 0 (500 real patches): {attn_sum_0:.4f}  (should be ~1.0)"
    )
    print(
        f"  Attention sum patient 1 (300 real patches): {attn_sum_1:.4f}  (should be ~1.0)"
    )

    # Padding patches should have near-zero attention
    pad_attn = attn_w[1, 300:].max().item()
    print(f"  Max attention on padding patches: {pad_attn:.6f}  (should be ~0.0)")

    assert abs(attn_sum_0 - 1.0) < 1e-4, "Attention weights don't sum to 1"
    assert abs(attn_sum_1 - 1.0) < 1e-4, "Real patch attention doesn't sum to 1"
    assert pad_attn < 1e-4, "Padding patches have non-zero attention"

    print(f"\n  slide_repr  shape : {slide_repr.shape}")
    print(f"  attn_weights shape: {attn_w.shape}")
    print("\nWSIEncoder smoke test PASSED ✓")
