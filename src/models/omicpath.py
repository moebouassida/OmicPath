"""
src/models/omicpath.py
───────────────────────
Full OmicPath model: WSI encoder + RNA encoder + fusion + 3 prediction heads.

This is the top-level module. It wires together everything we've built:
    WSIEncoder       → slide_repr (512,) + attention weights
    RNAEncoder       → rna_repr (512,) + rna_tokens (50, 512)
    MultimodalFusion → fused (512,)
    SurvivalHead     → risk score (scalar)
    ClassificationHead × 2 → PAM50 (5-class) + TP53 (binary)

The three heads share the same fused representation — this is multitask
learning. The survival signal helps the classification heads learn better
representations, and vice versa.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .wsi_encoder import WSIEncoder
from .rna_encoder import RNAEncoder
from .fusion import MultimodalFusion


@dataclass
class OmicPathOutput:
    """All model outputs in one typed container."""

    survival_risk: Tensor  # (B, 1)   log-hazard score — higher = worse prognosis
    pam50_logits: Tensor  # (B, 5)   raw logits for PAM50 subtype
    tp53_logits: Tensor  # (B, 2)   raw logits for TP53 mutation status
    attn_weights: Tensor  # (B, N)   per-patch attention weights for XAI
    fused_repr: Tensor  # (B, 512) joint representation (for explainer)


class SurvivalHead(nn.Module):
    """
    Cox proportional hazards risk head.

    Outputs a scalar log-hazard score. Higher = higher predicted risk of death.
    This is NOT a probability — it's a relative ranking used by the Cox loss.

    Architecture: LayerNorm → Linear → GELU → Dropout → Linear(1)
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)  # (B, 1)


class ClassificationHead(nn.Module):
    """
    Shared head for PAM50 (5-class) and TP53 (2-class) classification.

    Architecture: LayerNorm → Linear → GELU → Dropout → Linear(n_classes)
    """

    def __init__(
        self,
        embed_dim: int = 512,
        n_classes: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)  # (B, n_classes)


class OmicPath(nn.Module):
    """
    Full multimodal model for cancer survival prediction.

    Parameters
    ----------
    See from_config() for the full parameter list — in practice you always
    instantiate via OmicPath.from_config(cfg["model"]).
    """

    def __init__(
        self,
        # WSI encoder
        wsi_input_dim: int = 1536,
        wsi_hidden_dim: int = 512,
        wsi_attention_dim: int = 256,
        wsi_dropout: float = 0.25,
        # RNA encoder
        rna_n_pathways: int = 50,
        rna_pathway_dim: int = 128,
        rna_hidden_dim: int = 512,
        rna_dropout: float = 0.25,
        # Fusion
        fusion_embed_dim: int = 512,
        fusion_n_heads: int = 8,
        fusion_n_layers: int = 2,
        fusion_ff_dim: int = 1024,
        fusion_dropout: float = 0.1,
        # Heads
        survival_dim: int = 256,
        pam50_classes: int = 5,
        tp53_classes: int = 2,
        head_dropout: float = 0.25,
    ) -> None:
        super().__init__()

        assert wsi_hidden_dim == rna_hidden_dim == fusion_embed_dim, (
            f"WSI ({wsi_hidden_dim}), RNA ({rna_hidden_dim}), "
            f"and fusion ({fusion_embed_dim}) dims must all match."
        )

        self.wsi_encoder = WSIEncoder(
            input_dim=wsi_input_dim,
            hidden_dim=wsi_hidden_dim,
            attention_dim=wsi_attention_dim,
            dropout=wsi_dropout,
        )
        self.rna_encoder = RNAEncoder(
            n_pathways=rna_n_pathways,
            pathway_embed_dim=rna_pathway_dim,
            hidden_dim=rna_hidden_dim,
            dropout=rna_dropout,
        )
        self.fusion = MultimodalFusion(
            embed_dim=fusion_embed_dim,
            n_heads=fusion_n_heads,
            n_layers=fusion_n_layers,
            ff_dim=fusion_ff_dim,
            dropout=fusion_dropout,
        )
        self.survival_head = SurvivalHead(
            embed_dim=fusion_embed_dim,
            hidden_dim=survival_dim,
            dropout=head_dropout,
        )
        self.pam50_head = ClassificationHead(
            embed_dim=fusion_embed_dim,
            n_classes=pam50_classes,
            dropout=head_dropout,
        )
        self.tp53_head = ClassificationHead(
            embed_dim=fusion_embed_dim,
            n_classes=tp53_classes,
            dropout=head_dropout,
        )

    @classmethod
    def from_config(cls, cfg: dict) -> "OmicPath":
        """
        Instantiate from the 'model' section of config.yaml.

        Usage:
            import yaml
            cfg   = yaml.safe_load(open("config/config.yaml"))
            model = OmicPath.from_config(cfg["model"])
        """
        m = cfg
        return cls(
            wsi_input_dim=m["wsi"]["input_dim"],
            wsi_hidden_dim=m["wsi"]["hidden_dim"],
            wsi_attention_dim=m["wsi"]["attention_dim"],
            wsi_dropout=m["wsi"]["dropout"],
            rna_n_pathways=m["rna"]["n_pathways"],
            rna_pathway_dim=m["rna"]["pathway_embed_dim"],
            rna_hidden_dim=m["rna"]["hidden_dim"],
            rna_dropout=m["rna"]["dropout"],
            fusion_embed_dim=m["fusion"]["embed_dim"],
            fusion_n_heads=m["fusion"]["n_heads"],
            fusion_n_layers=m["fusion"]["n_layers"],
            fusion_ff_dim=m["fusion"]["ff_dim"],
            fusion_dropout=m["fusion"]["dropout"],
            survival_dim=m["heads"]["survival_dim"],
            pam50_classes=m["heads"]["pam50_classes"],
            tp53_classes=m["heads"]["tp53_classes"],
        )

    def forward(
        self,
        wsi_features: Tensor,  # (B, N, 1024)
        rna_features: Tensor,  # (B, 50)
        wsi_mask: Tensor | None = None,  # (B, N)
    ) -> OmicPathOutput:
        """
        Full forward pass through all encoders, fusion, and heads.

        Parameters
        ----------
        wsi_features : (B, N, 1024)  UNI2 patch embeddings
        rna_features : (B, 50)       Normalised pathway activity scores
        wsi_mask     : (B, N)        True = real patch, False = padding

        Returns
        -------
        OmicPathOutput with survival_risk, pam50_logits, tp53_logits,
                            attn_weights, fused_repr
        """
        # ── Encode each modality ──────────────────────────────────────────────
        slide_repr, attn_weights = self.wsi_encoder(wsi_features, wsi_mask)
        # slide_repr   : (B, 512)
        # attn_weights : (B, N)

        rna_repr, rna_tokens = self.rna_encoder(rna_features)
        # rna_repr   : (B, 512)
        # rna_tokens : (B, 50, 512)

        # ── Fuse modalities ───────────────────────────────────────────────────
        fused = self.fusion(slide_repr, rna_repr, rna_tokens)
        # fused : (B, 512)

        # ── Predict ───────────────────────────────────────────────────────────
        return OmicPathOutput(
            survival_risk=self.survival_head(fused),  # (B, 1)
            pam50_logits=self.pam50_head(fused),  # (B, 5)
            tp53_logits=self.tp53_head(fused),  # (B, 2)
            attn_weights=attn_weights,  # (B, N)
            fused_repr=fused,  # (B, 512)
        )

    def count_parameters(self) -> dict[str, int]:
        """Return parameter counts per module and total."""
        modules = {
            "wsi_encoder": self.wsi_encoder,
            "rna_encoder": self.rna_encoder,
            "fusion": self.fusion,
            "survival_head": self.survival_head,
            "pam50_head": self.pam50_head,
            "tp53_head": self.tp53_head,
        }
        counts = {
            name: sum(p.numel() for p in mod.parameters() if p.requires_grad)
            for name, mod in modules.items()
        }
        counts["total"] = sum(counts.values())
        return counts


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running OmicPath full model smoke test ...")

    B, N, D = 2, 400, 1024

    model = OmicPath()

    # Parameter breakdown
    counts = model.count_parameters()
    print("\n  Parameter breakdown:")
    for name, count in counts.items():
        if name != "total":
            print(f"    {name:<20} {count:>10,}")
    print(f"    {'total':<20} {counts['total']:>10,}")

    # Forward pass
    wsi = torch.randn(B, N, D)
    rna = torch.randn(B, 50)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[0, 350:] = False  # patient 0 has 350 real patches

    out = model(wsi, rna, mask)

    # Shape checks
    assert out.survival_risk.shape == (
        B,
        1,
    ), f"survival_risk: {out.survival_risk.shape}"
    assert out.pam50_logits.shape == (B, 5), f"pam50_logits: {out.pam50_logits.shape}"
    assert out.tp53_logits.shape == (B, 2), f"tp53_logits: {out.tp53_logits.shape}"
    assert out.attn_weights.shape == (B, N), f"attn_weights: {out.attn_weights.shape}"
    assert out.fused_repr.shape == (B, 512), f"fused_repr: {out.fused_repr.shape}"

    # Gradient flow — all the way from loss back to inputs
    loss = out.survival_risk.mean() + out.pam50_logits.mean() + out.tp53_logits.mean()
    loss.backward()
    print("\n  Gradient flow: PASSED ✓")

    print("\n  Output shapes:")
    print(f"    survival_risk : {out.survival_risk.shape}")
    print(f"    pam50_logits  : {out.pam50_logits.shape}")
    print(f"    tp53_logits   : {out.tp53_logits.shape}")
    print(f"    attn_weights  : {out.attn_weights.shape}")
    print(f"    fused_repr    : {out.fused_repr.shape}")
    print("\nOmicPath smoke test PASSED ✓")
