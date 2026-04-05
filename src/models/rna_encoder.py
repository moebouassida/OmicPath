"""
src/models/rna_encoder.py
──────────────────────────
MLP encoder for RNA-seq Cancer Hallmark pathway activity vectors.

THE PROBLEM IT SOLVES:
    We have 50 pathway scores per patient — normalised floats representing
    how active each cancer hallmark pathway is in the tumour.

    We need to turn these into:
    1. A single 512-dim vector (for fusion with the WSI branch)
    2. 50 individual 512-dim "pathway tokens" (so the cross-attention
       fusion can ask "which specific pathway drove this prediction?")

WHY TOKENS INSTEAD OF JUST A FLAT VECTOR?
    If we just flattened 50 scores → MLP → 512, the fusion module gets
    one blob of RNA information. It can't distinguish between "this prediction
    was driven by P53 pathway" vs "this prediction was driven by MYC targets".

    By keeping 50 separate tokens, the cross-attention can attend to individual
    pathways — giving us pathway-level interpretability for free.

ARCHITECTURE:
    activity (B, 50)
        → PathwayEmbedding: each scalar → 128-dim token  →  (B, 50, 128)
        → MLP per token: 128 → 512                        →  (B, 50, 512)
        → global mean pool                                →  (B, 512)
        → LayerNorm                                        →  (B, 512)

    Returns BOTH:
        rna_repr   (B, 512)       — pooled, for residual connections
        rna_tokens (B, 50, 512)   — individual pathway tokens, for cross-attention
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class PathwayEmbedding(nn.Module):
    """
    Project each pathway's scalar activity score into a dense token vector.

    Think of it like word embeddings in NLP — except instead of a word ID,
    each "word" is a pathway, and its "embedding" is scaled by how active
    that pathway is in this patient.

    Each pathway gets its own learned embedding vector (like a signature).
    We scale it by the patient's activity score for that pathway.

    So:
        pathway_token_i = activity_i × learned_embedding_i

    A patient with high P53 pathway activity gets a strong P53 token.
    A patient with low P53 activity gets a weak P53 token.

    Parameters
    ----------
    n_pathways       : int  Number of Hallmark pathways (50)
    pathway_embed_dim: int  Per-pathway token dimension (128)
    """

    def __init__(
        self,
        n_pathways: int = 50,
        pathway_embed_dim: int = 128,
    ) -> None:
        super().__init__()

        # One learned embedding vector per pathway — shape (50, 128)
        # Initialised from N(0, 0.02) — same as transformer token embeddings
        self.pathway_embed = nn.Parameter(
            torch.randn(n_pathways, pathway_embed_dim) * 0.02
        )

        # Learnable per-pathway scaling — allows model to up/downweight pathways
        self.scale = nn.Parameter(torch.ones(n_pathways))

    def forward(self, activity: Tensor) -> Tensor:
        """
        Parameters
        ----------
        activity : (B, n_pathways)  Normalised pathway activity scores

        Returns
        -------
        tokens : (B, n_pathways, pathway_embed_dim)
        """
        # Scale activity by learned per-pathway weights
        scaled = activity * self.scale.unsqueeze(0)  # (B, 50)

        # Outer product: each patient's scaled activity × each pathway's embedding
        # scaled[:, :, None]      → (B, 50, 1)
        # self.pathway_embed[None] → (1, 50, 128)
        tokens = scaled.unsqueeze(-1) * self.pathway_embed.unsqueeze(0)  # (B, 50, 128)

        return tokens


class RNAEncoder(nn.Module):
    """
    Full RNA-seq encoder: pathway embedding → MLP → global mean pool.

    Parameters
    ----------
    n_pathways       : int   Number of Cancer Hallmark pathways (50)
    pathway_embed_dim: int   Per-pathway token dim (128)
    hidden_dim       : int   Output representation dim — must match WSIEncoder (512)
    dropout          : float
    """

    def __init__(
        self,
        n_pathways: int = 50,
        pathway_embed_dim: int = 128,
        hidden_dim: int = 512,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        self.pathway_embed = PathwayEmbedding(n_pathways, pathway_embed_dim)

        # MLP applied independently to each pathway token
        # pathway_embed_dim (128) → hidden_dim (512)
        self.mlp = nn.Sequential(
            nn.LayerNorm(pathway_embed_dim),
            nn.Linear(pathway_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Final normalisation on pooled representation
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, activity: Tensor) -> tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        activity : (B, 50)  Normalised pathway activity scores

        Returns
        -------
        rna_repr   : (B, hidden_dim)        Pooled RNA representation
        rna_tokens : (B, n_pathways, hidden_dim)  Per-pathway tokens for cross-attention
        """
        # Embed: scalar per pathway → dense token per pathway
        tokens = self.pathway_embed(activity)  # (B, 50, 128)

        # MLP: expand each token to hidden_dim
        tokens = self.mlp(tokens)  # (B, 50, 512)

        # Global mean pool across pathways → single RNA vector
        rna_repr = self.out_norm(tokens.mean(dim=1))  # (B, 512)

        return rna_repr, tokens


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running RNAEncoder smoke test ...")

    B = 4  # 4 patients
    encoder = RNAEncoder(n_pathways=50, pathway_embed_dim=128, hidden_dim=512)

    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  RNAEncoder parameters: {n_params:,}")

    # Fake pathway activity — same shape as pathway_activity.csv rows
    activity = torch.randn(B, 50)

    rna_repr, rna_tokens = encoder(activity)

    # Shape checks
    assert rna_repr.shape == (B, 512), f"Expected (4, 512),     got {rna_repr.shape}"
    assert rna_tokens.shape == (
        B,
        50,
        512,
    ), f"Expected (4, 50, 512), got {rna_tokens.shape}"

    # rna_repr should be the mean of rna_tokens (after LayerNorm)
    # Not exactly equal due to LayerNorm, but should be close in direction
    print(f"  rna_repr   shape : {rna_repr.shape}")
    print(f"  rna_tokens shape : {rna_tokens.shape}")

    # Verify gradients flow (important for the explainer's gradient × activation)
    activity_grad = torch.randn(B, 50, requires_grad=True)
    repr_grad, tokens_grad = encoder(activity_grad)
    repr_grad.mean().backward()
    assert activity_grad.grad is not None, "Gradients not flowing to activity input"
    print("  Gradient flow check: PASSED ✓")
    print(f"  Gradient shape: {activity_grad.grad.shape}  (should be (4, 50))")

    print("\nRNAEncoder smoke test PASSED ✓")
