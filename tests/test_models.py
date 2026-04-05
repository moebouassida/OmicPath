"""
tests/test_models.py
─────────────────────
Tests for all model components.
"""
import pytest
import torch


class TestWSIEncoder:
    def test_output_shape(self, device, model_cfg):
        from src.models.wsi_encoder import WSIEncoder
        enc     = WSIEncoder(**model_cfg["wsi"]).to(device)
        patches = torch.randn(2, 256, 1536).to(device)
        mask    = torch.ones(2, 256, dtype=torch.bool).to(device)
        out, attn = enc(patches, mask)
        assert out.shape  == (2, 512),  f"Expected (2,512) got {out.shape}"
        assert attn.shape == (2, 256),  f"Expected (2,256) got {attn.shape}"

    def test_attention_sums_to_one(self, device, model_cfg):
        from src.models.wsi_encoder import WSIEncoder
        enc     = WSIEncoder(**model_cfg["wsi"]).to(device)
        patches = torch.randn(2, 128, 1536).to(device)
        mask    = torch.ones(2, 128, dtype=torch.bool).to(device)
        _, attn = enc(patches, mask)
        sums    = attn.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(2).to(device), atol=1e-4), \
            f"Attention weights don't sum to 1: {sums}"

    def test_masked_patches_ignored(self, device, model_cfg):
        from src.models.wsi_encoder import WSIEncoder
        enc     = WSIEncoder(**model_cfg["wsi"]).to(device)
        patches = torch.randn(1, 100, 1536).to(device)
        # Only first 50 patches are real
        mask         = torch.zeros(1, 100, dtype=torch.bool).to(device)
        mask[0, :50] = True
        _, attn = enc(patches, mask)
        # Masked patches should have ~0 attention
        assert attn[0, 50:].sum().item() < 1e-3, "Masked patches have non-zero attention"

    def test_variable_patch_counts(self, device, model_cfg):
        from src.models.wsi_encoder import WSIEncoder
        enc = WSIEncoder(**model_cfg["wsi"]).to(device)
        for n in [64, 256, 512, 1024]:
            patches = torch.randn(1, n, 1536).to(device)
            mask    = torch.ones(1, n, dtype=torch.bool).to(device)
            out, _  = enc(patches, mask)
            assert out.shape == (1, 512)

    def test_no_nan_in_output(self, device, model_cfg):
        from src.models.wsi_encoder import WSIEncoder
        enc     = WSIEncoder(**model_cfg["wsi"]).to(device)
        patches = torch.randn(4, 256, 1536).to(device)
        mask    = torch.ones(4, 256, dtype=torch.bool).to(device)
        out, _  = enc(patches, mask)
        assert not torch.isnan(out).any(), "NaN in WSIEncoder output"


class TestRNAEncoder:
    def test_output_shape(self, device, model_cfg):
        from src.models.rna_encoder import RNAEncoder
        enc  = RNAEncoder(**model_cfg["rna"]).to(device)
        rna  = torch.randn(2, 50).to(device)
        repr_, tokens = enc(rna)
        assert repr_.shape  == (2, 512),     f"Expected (2,512) got {repr_.shape}"
        assert tokens.shape == (2, 50, 512), f"Expected (2,50,512) got {tokens.shape}"

    def test_no_nan_in_output(self, device, model_cfg):
        from src.models.rna_encoder import RNAEncoder
        enc    = RNAEncoder(**model_cfg["rna"]).to(device)
        rna    = torch.randn(4, 50).to(device)
        repr_, tokens = enc(rna)
        assert not torch.isnan(repr_).any()
        assert not torch.isnan(tokens).any()

    def test_zero_input(self, device, model_cfg):
        from src.models.rna_encoder import RNAEncoder
        enc   = RNAEncoder(**model_cfg["rna"]).to(device)
        rna   = torch.zeros(2, 50).to(device)
        repr_, _ = enc(rna)
        assert not torch.isnan(repr_).any(), "NaN with zero RNA input"


class TestFusion:
    def test_output_shape(self, device, model_cfg):
        from src.models.fusion import MultimodalFusion
        fusion    = MultimodalFusion(**model_cfg["fusion"]).to(device)
        wsi_repr  = torch.randn(2, 512).to(device)
        rna_repr  = torch.randn(2, 512).to(device)
        rna_tokens= torch.randn(2, 50, 512).to(device)
        out       = fusion(wsi_repr, rna_repr, rna_tokens)
        assert out.shape == (2, 512)

    def test_no_nan(self, device, model_cfg):
        from src.models.fusion import MultimodalFusion
        fusion     = MultimodalFusion(**model_cfg["fusion"]).to(device)
        wsi_repr   = torch.randn(4, 512).to(device)
        rna_repr   = torch.randn(4, 512).to(device)
        rna_tokens = torch.randn(4, 50, 512).to(device)
        out        = fusion(wsi_repr, rna_repr, rna_tokens)
        assert not torch.isnan(out).any()


class TestOmicPath:
    def test_output_shapes(self, model, device, wsi_batch, rna_batch):
        patches, mask = wsi_batch
        rna           = rna_batch
        with torch.no_grad():
            out = model(patches, rna, mask)
        assert out.survival_risk.shape == (patches.shape[0], 1)
        assert out.pam50_logits.shape  == (patches.shape[0], 5)
        assert out.tp53_logits.shape   == (patches.shape[0], 2)

    def test_no_nan(self, model, device, wsi_batch, rna_batch):
        patches, mask = wsi_batch
        with torch.no_grad():
            out = model(patches, rna_batch, mask)
        assert not torch.isnan(out.survival_risk).any()
        assert not torch.isnan(out.pam50_logits).any()
        assert not torch.isnan(out.tp53_logits).any()

    def test_from_config(self, model_cfg, device):
        from src.models import OmicPath
        model = OmicPath.from_config(model_cfg)
        assert model is not None
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 1_000_000, f"Model too small: {n_params} params"

    def test_eval_mode_deterministic(self, model_cfg, device, wsi_batch, rna_batch):
        """Same input in eval mode should always give same output."""
        from src.models import OmicPath
        m       = OmicPath.from_config(model_cfg).to(device)
        m.eval()
        patches, mask = wsi_batch
        with torch.no_grad():
            out1 = m(patches, rna_batch, mask)
            out2 = m(patches, rna_batch, mask)
        assert torch.allclose(out1.survival_risk, out2.survival_risk, atol=1e-6),             "Eval mode not deterministic"

    def test_pam50_probabilities_sum_to_one(self, model, device, wsi_batch, rna_batch):
        patches, mask = wsi_batch
        with torch.no_grad():
            out   = model(patches, rna_batch, mask)
        probs = torch.softmax(out.pam50_logits, dim=-1)
        sums  = probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_batch_size_one(self, model, device, model_cfg):
        patches = torch.randn(1, 128, 1536).to(device)
        mask    = torch.ones(1, 128, dtype=torch.bool).to(device)
        rna     = torch.randn(1, 50).to(device)
        with torch.no_grad():
            out = model(patches, rna, mask)
        assert out.survival_risk.shape == (1, 1)