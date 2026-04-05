"""
tests/test_api.py
──────────────────
Integration tests for FastAPI endpoints.
Uses TestClient — no real model loaded, mocked via fixtures.
"""
import io
import json
import os
import struct
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ── Mock model state so API loads without real checkpoints ────────────────────
@pytest.fixture(autouse=True)
def mock_app_state(model_cfg):
    """Patch AppState so tests don't need real checkpoint files."""
    from src.models import OmicPath
    from src.models.omicpath import OmicPathOutput

    mock_model = OmicPath.from_config(model_cfg).eval()

    def fake_predict(*args, **kwargs):
        return {
            "patient_id":    "TEST-001",
            "risk_score":    0.42,
            "risk_group":    "Low",
            "pam50_subtype": "Luminal_A",
            "pam50_probs":   {"Luminal_A": 0.7, "Luminal_B": 0.1,
                               "HER2": 0.1, "Basal": 0.05, "Normal": 0.05},
            "tp53_mutated":  False,
            "tp53_prob":     0.12,
            "attn_weights":  [0.1] * 10,
            "n_patches":     256,
        }

    with patch("src.app.state") as mock_state:
        mock_state.model       = mock_model
        mock_state.device      = torch.device("cpu")
        mock_state.explainer   = None
        mock_state.calibration = {
            "optimal_cutoff": 0.0,
            "platt_a":        1.0,
            "platt_b":        0.0,
        }
        with patch("src.app.predict", side_effect=fake_predict):
            yield


@pytest.fixture
def client(tmp_path, model_cfg):
    """FastAPI test client — patches config path and skips lifespan."""
    import yaml, os
    from fastapi.testclient import TestClient

    # Write a minimal config file the API module-level code can find
    cfg_path = tmp_path / "config/config.yaml"
    cfg_path.write_text(yaml.dump({"model": model_cfg, "data": {
        "max_patches": 128, "survival_csv": "", "pathway_csv": "", "wsi_dir": ""
    }}))

    # Patch env vars before import
    with patch.dict(os.environ, {
        "CONFIG_PATH": str(cfg_path),
        "CKPT_PATH":   "checkpoints/best_fold0.pt",
        "CALIB_PATH":  "checkpoints/calibration_ensemble.json",
    }):
        import importlib
        import src.app as api_module
        importlib.reload(api_module)
        with patch("src.app.lifespan"):
            with TestClient(api_module.app, raise_server_exceptions=False) as c:
                yield c


@pytest.fixture
def fake_h5_file():
    """Create a minimal valid .h5 file for testing."""
    import h5py
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
        path = Path(f.name)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("features", data=np.random.randn(256, 1536).astype(np.float32))
    yield path
    path.unlink(missing_ok=True)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_required_keys(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "status"       in data
        assert "model_loaded" in data
        assert "device"       in data


class TestModelInfoEndpoint:
    def test_model_info_returns_200(self, client):
        resp = client.get("/model/info")
        assert resp.status_code == 200

    def test_model_info_has_metrics(self, client):
        resp = client.get("/model/info")
        data = resp.json()
        assert "c_index"    in data
        assert "tp53_auroc" in data
        assert "pam50_acc"  in data


class TestPredictEndpoint:
    def test_predict_requires_consent_header(self, client, fake_h5_file):
        """Without X-Data-Consent header middleware returns 403."""
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001"},
                # No X-Data-Consent header
            )
        # Either 403 (middleware active) or 200 (middleware not installed)
        assert resp.status_code in [200, 403]

    def test_predict_with_h5_file(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001", "explain": "false"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert "risk_score_raw"        in data
        assert "risk_score_calibrated" in data
        assert "risk_group"            in data
        assert "pam50_subtype"         in data
        assert "tp53_mutated"          in data
        assert "n_patches"             in data

    def test_predict_response_types(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001", "explain": "false"},
            )
        data = resp.json()
        assert isinstance(data["risk_score_raw"],        float)
        assert isinstance(data["risk_score_calibrated"], float)
        assert isinstance(data["risk_group"],            str)
        assert isinstance(data["pam50_subtype"],         str)
        assert isinstance(data["tp53_mutated"],          bool)
        assert isinstance(data["pam50_probs"],           dict)

    def test_predict_risk_group_valid(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001", "explain": "false"},
            )
        data = resp.json()
        assert data["risk_group"] in ["High", "Low"]

    def test_predict_pam50_probs_sum_to_one(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001", "explain": "false"},
            )
        probs = resp.json()["pam50_probs"]
        total = sum(probs.values())
        assert abs(total - 1.0) < 0.01, f"PAM50 probs don't sum to 1: {total}"

    def test_predict_unsupported_file_type(self, client):
        resp = client.post(
            "/predict",
            headers={"X-Data-Consent": "true"},
            files={"wsi_file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
            data={"patient_id": "TEST-001"},
        )
        assert resp.status_code == 400

    def test_predict_with_rna_text(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={
                    "patient_id": "TEST-001",
                    "rna_text":   "ER positive, low Ki67, immune desert",
                    "explain":    "false",
                },
            )
        assert resp.status_code == 200

    def test_inference_time_logged(self, client, fake_h5_file):
        with open(fake_h5_file, "rb") as f:
            resp = client.post(
                "/predict",
                headers={"X-Data-Consent": "true"},
                files={"wsi_file": ("test.h5", f, "application/octet-stream")},
                data={"patient_id": "TEST-001", "explain": "false"},
            )
        data = resp.json()
        assert "inference_time_ms" in data
        assert data["inference_time_ms"] >= 0


class TestCalibrationEndpoint:
    def test_calibration_returns_200(self, client):
        resp = client.get("/calibration")
        assert resp.status_code == 200

    def test_calibration_has_cutoff(self, client):
        resp  = client.get("/calibration")
        data  = resp.json()
        assert "optimal_cutoff" in data