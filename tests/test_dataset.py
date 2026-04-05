"""
tests/test_dataset.py
──────────────────────
Tests for dataset and dataloader utilities.
"""
import numpy as np
import tempfile
from pathlib import Path

import pytest
import torch
import pandas as pd


@pytest.fixture(scope="module")
def dummy_data_dir(tmp_path_factory):
    """
    Create minimal dummy data:
        - survival.csv
        - pathway_activity.csv
        - wsi_features/*.h5
    """
    import h5py
    root = tmp_path_factory.mktemp("data")

    # survival.csv
    n = 40
    pids = [f"PATIENT-{i:03d}" for i in range(n)]
    df_surv = pd.DataFrame({
        "submitter_id":  pids,
        "os_time_days":  np.random.randint(100, 3000, n).astype(float),
        "os_event":      np.random.randint(0, 2, n).astype(float),
        "pam50_subtype": np.random.choice(
            ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"], n),
        "tp53_mutation": np.random.randint(0, 2, n),
    })
    surv_path = root / "survival.csv"
    df_surv.to_csv(surv_path, index=False)

    # pathway_activity.csv
    pathway_cols = [f"HALLMARK_PATHWAY_{i}" for i in range(50)]
    df_rna = pd.DataFrame(
        np.random.randn(n, 50),
        columns=pathway_cols,
        index=pd.Index(pids, name="submitter_id"),
    )
    rna_path = root / "pathway_activity.csv"
    df_rna.to_csv(rna_path)

    # wsi_features/*.h5
    wsi_dir = root / "wsi_features"
    wsi_dir.mkdir()
    for pid in pids:
        n_patches = np.random.randint(50, 200)
        with h5py.File(wsi_dir / f"{pid}.h5", "w") as f:
            f.create_dataset("features",
                             data=np.random.randn(n_patches, 1536).astype(np.float32))

    return root, surv_path, rna_path, wsi_dir


class TestOmicPathDataset:
    def test_dataset_loads(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds = OmicPathDataset(
            survival_csv = str(surv),
            pathway_csv  = str(rna),
            wsi_dir      = str(wsi),
            max_patches  = 128,
        )
        assert len(ds) > 0

    def test_item_keys(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds   = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        item = ds[0]
        for key in ["wsi_features", "wsi_mask", "rna_features",
                    "os_time", "os_event", "pam50_label", "tp53_label", "patient_id"]:
            assert key in item, f"Missing key: {key}"

    def test_item_shapes(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds   = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        item = ds[0]
        assert item["wsi_features"].shape == (128, 1536)
        assert item["wsi_mask"].shape     == (128,)
        assert item["rna_features"].shape == (50,)

    def test_item_types(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds   = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        item = ds[0]
        assert item["wsi_features"].dtype == torch.float32
        assert item["rna_features"].dtype == torch.float32
        assert item["wsi_mask"].dtype     == torch.bool
        assert isinstance(item["patient_id"], str)

    def test_no_nan_in_features(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        for i in range(min(5, len(ds))):
            item = ds[i]
            assert not torch.isnan(item["wsi_features"]).any()
            assert not torch.isnan(item["rna_features"]).any()

    def test_pam50_label_in_range(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        for i in range(len(ds)):
            label = ds[i]["pam50_label"].item()
            assert -1 <= label <= 4, f"Invalid PAM50 label: {label}"

    def test_tp53_label_binary(self, dummy_data_dir):
        from src.dataset import OmicPathDataset
        root, surv, rna, wsi = dummy_data_dir
        ds = OmicPathDataset(str(surv), str(rna), str(wsi), max_patches=128)
        for i in range(len(ds)):
            label = ds[i]["tp53_label"].item()
            assert label in [-1, 0, 1], f"Invalid TP53 label: {label}"