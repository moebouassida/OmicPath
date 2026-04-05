"""
tests/test_predict.py
──────────────────────
Tests for single-patient inference pipeline.
"""
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


@pytest.fixture
def fake_h5(tmp_path):
    """Create a minimal valid .h5 file."""
    import h5py
    path = tmp_path / "test_patient.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("features",
                         data=np.random.randn(300, 1536).astype(np.float32))
    return path


@pytest.fixture
def fake_rna_csv(tmp_path):
    """Create a minimal pathway CSV."""
    import pandas as pd
    from src.explainer import HALLMARK_PATHWAYS
    df   = pd.DataFrame({"pathway_name": HALLMARK_PATHWAYS,
                          "score": np.random.randn(50)})
    path = tmp_path / "pathways.csv"
    df.to_csv(path, index=False)
    return path


class TestLoadWSIFeatures:
    def test_output_shape(self, fake_h5, device):
        from src.predict import load_wsi_features
        patches, mask, _ = load_wsi_features(fake_h5, max_patches=256, device=device)
        assert patches.shape == (1, 256, 1536)
        assert mask.shape    == (1, 256)

    def test_padding_when_fewer_patches(self, fake_h5, device):
        """300 patches in file, requesting 512 → should pad."""
        from src.predict import load_wsi_features
        patches, mask, _ = load_wsi_features(fake_h5, max_patches=512, device=device)
        assert patches.shape == (1, 512, 1536)
        # First 300 patches are real
        assert mask[0, :300].all()
        assert not mask[0, 300:].any()

    def test_truncation_when_more_patches(self, fake_h5, device):
        """300 patches in file, requesting 128 → should truncate."""
        from src.predict import load_wsi_features
        patches, mask, _ = load_wsi_features(fake_h5, max_patches=128, device=device)
        assert patches.shape == (1, 128, 1536)
        assert mask.all()   # all patches are real (truncated)

    def test_mask_dtype(self, fake_h5, device):
        from src.predict import load_wsi_features
        _, mask, _ = load_wsi_features(fake_h5, max_patches=256, device=device)
        assert mask.dtype == torch.bool


class TestPredict:
    def test_predict_returns_all_keys(self, model, fake_h5, device):
        from src.predict import predict
        result = predict(
            model       = model,
            wsi_path    = fake_h5,
            rna_path    = None,
            patient_id  = "TEST-001",
            max_patches = 128,
            device      = device,
            rna_tensor  = torch.randn(1, 50).to(device),
        )
        for key in ["patient_id", "risk_score", "pam50_subtype",
                    "pam50_probs", "tp53_mutated", "tp53_prob", "n_patches"]:
            assert key in result, f"Missing key: {key}"

    def test_predict_pam50_is_valid(self, model, fake_h5, device):
        from src.predict import predict
        valid_subtypes = {"Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"}
        result = predict(
            model       = model,
            wsi_path    = fake_h5,
            rna_path    = None,
            patient_id  = "TEST-001",
            max_patches = 128,
            device      = device,
            rna_tensor  = torch.randn(1, 50).to(device),
        )
        assert result["pam50_subtype"] in valid_subtypes

    def test_predict_pam50_probs_sum_to_one(self, model, fake_h5, device):
        from src.predict import predict
        result = predict(
            model       = model,
            wsi_path    = fake_h5,
            rna_path    = None,
            patient_id  = "TEST-001",
            max_patches = 128,
            device      = device,
            rna_tensor  = torch.randn(1, 50).to(device),
        )
        total = sum(result["pam50_probs"].values())
        assert abs(total - 1.0) < 1e-3

    def test_predict_tp53_prob_in_range(self, model, fake_h5, device):
        from src.predict import predict
        result = predict(
            model       = model,
            wsi_path    = fake_h5,
            rna_path    = None,
            patient_id  = "TEST-001",
            max_patches = 128,
            device      = device,
            rna_tensor  = torch.randn(1, 50).to(device),
        )
        assert 0.0 <= result["tp53_prob"] <= 1.0

    def test_predict_patient_id_preserved(self, model, fake_h5, device):
        from src.predict import predict
        result = predict(
            model       = model,
            wsi_path    = fake_h5,
            rna_path    = None,
            patient_id  = "TCGA-XX-1234",
            max_patches = 128,
            device      = device,
            rna_tensor  = torch.randn(1, 50).to(device),
        )
        assert result["patient_id"] == "TCGA-XX-1234"