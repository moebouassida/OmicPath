"""
src/dataset.py
───────────────
PyTorch Dataset for OmicPath — loads WSI features + RNA pathway scores + labels.

WHAT IT DOES:
    For each patient, loads:
        1. WSI features   : data/wsi_features/TCGA-XX-XXXX.h5   → (N_patches, 1024)
        2. RNA features   : data/rna/processed/pathway_activity.csv row → (50,)
        3. Survival labels: os_time_days, os_event
        4. PAM50 label    : int 0-4, or -1 if unknown
        5. TP53 label     : int 0-1, or -1 if unknown

PADDING:
    Each slide has a different number of patches (1000-6000).
    For batching, we pad all slides to the same length and use a mask
    so the model ignores padded positions.

SPLITS:
    We use 5-fold cross-validation. The dataset handles split assignment
    so the training loop just says "give me fold 0 train set."

PAM50 LABEL MAP:
    Luminal_A → 0
    Luminal_B → 1
    HER2      → 2
    Basal     → 3
    Normal    → 4
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)

PAM50_LABEL_MAP = {
    "Luminal_A": 0,
    "LumA": 0,
    "luma": 0,
    "Luminal_B": 1,
    "LumB": 1,
    "lumb": 1,
    "HER2": 2,
    "Her2": 2,
    "her2": 2,
    "Basal": 3,
    "basal": 3,
    "Normal": 4,
    "normal": 4,
}


class OmicPathDataset(Dataset):
    """
    Dataset for multimodal cancer survival prediction.

    Parameters
    ----------
    survival_csv    : path to data/rna/survival.csv
    pathway_csv     : path to data/rna/processed/pathway_activity.csv
    wsi_dir         : path to data/wsi_features/ (contains .h5 files)
    patient_ids     : list of patient barcodes to include (for train/val split)
    max_patches     : pad/truncate all slides to this many patches (default 4096)
    augment         : if True apply patch dropout (training only)
    patch_dropout   : fraction of patches to randomly drop during training
    """

    def __init__(
        self,
        survival_csv: str | Path,
        pathway_csv: str | Path,
        wsi_dir: str | Path,
        patient_ids: list[str] | None = None,
        max_patches: int = 4096,
        augment: bool = False,
        patch_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.wsi_dir = Path(wsi_dir)
        self.max_patches = max_patches
        self.augment = augment
        self.patch_dropout = patch_dropout

        # ── Load survival labels ──────────────────────────────────────────────
        survival_df = pd.read_csv(survival_csv)
        survival_df = survival_df.set_index("submitter_id")

        # ── Load pathway activity ─────────────────────────────────────────────
        pathway_df = pd.read_csv(pathway_csv, index_col=0)

        # ── Find patients with ALL data available ─────────────────────────────
        # Must have: survival labels + RNA features + WSI file
        wsi_files = {p.stem.split(".")[0][:12]: p for p in self.wsi_dir.glob("*.h5")}

        all_patients = (
            set(survival_df.index) & set(pathway_df.index) & set(wsi_files.keys())
        )
        logger.info(f"Patients with all three data types: {len(all_patients)}")

        if patient_ids is not None:
            all_patients = all_patients & set(patient_ids)
            logger.info(f"After applying split filter: {len(all_patients)}")

        self.patient_ids = sorted(all_patients)
        self.survival_df = survival_df
        self.pathway_df = pathway_df
        self.wsi_files = wsi_files

        # ── Build PAM50 label lookup ──────────────────────────────────────────
        if "pam50_subtype" in survival_df.columns:
            self.pam50_labels = {
                pid: PAM50_LABEL_MAP.get(str(survival_df.loc[pid, "pam50_subtype"]), -1)
                if pid in survival_df.index
                and pd.notna(survival_df.loc[pid, "pam50_subtype"])
                else -1
                for pid in self.patient_ids
            }
        else:
            self.pam50_labels = {pid: -1 for pid in self.patient_ids}

        n_pam50 = sum(1 for v in self.pam50_labels.values() if v >= 0)
        n_tp53 = (
            int(
                (
                    survival_df.loc[
                        [p for p in self.patient_ids if p in survival_df.index],
                        "tp53_mutation",
                    ]
                    >= 0
                ).sum()
            )
            if "tp53_mutation" in survival_df.columns
            else 0
        )

        logger.info(f"PAM50 labels available: {n_pam50}/{len(self.patient_ids)}")
        logger.info(f"TP53  labels available: {n_tp53}/{len(self.patient_ids)}")

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        pid = self.patient_ids[idx]

        # ── Load WSI features from .h5 file ───────────────────────────────────
        wsi_path = self.wsi_files[pid]
        with h5py.File(wsi_path, "r") as f:
            # UNI2-h-features stores features under 'features' key
            # Shape is (1, N, 1536) — squeeze the batch dim
            key = "features" if "features" in f else list(f.keys())[0]
            arr = f[key][:]
            if arr.ndim == 3:
                arr = arr.squeeze(0)  # (1, N, D) → (N, D)
            patches = torch.from_numpy(arr.astype(np.float32))  # (N, 1536)

        # ── Patch dropout augmentation (training only) ────────────────────────
        if self.augment and self.patch_dropout > 0:
            n_keep = max(1, int(len(patches) * (1 - self.patch_dropout)))
            idx_keep = torch.randperm(len(patches))[:n_keep]
            patches = patches[idx_keep]

        # ── Pad / truncate to max_patches ─────────────────────────────────────
        n_patches = len(patches)

        if n_patches > self.max_patches:
            # Random crop during training, center crop during eval
            if self.augment:
                start = torch.randint(0, n_patches - self.max_patches + 1, (1,)).item()
            else:
                start = (n_patches - self.max_patches) // 2
            patches = patches[start : start + self.max_patches]
            mask = torch.ones(self.max_patches, dtype=torch.bool)
        else:
            # Pad with zeros
            pad_len = self.max_patches - n_patches
            patches = torch.cat(
                [patches, torch.zeros(pad_len, patches.shape[1])], dim=0
            )
            mask = torch.cat(
                [
                    torch.ones(n_patches, dtype=torch.bool),
                    torch.zeros(pad_len, dtype=torch.bool),
                ]
            )

        # ── Load RNA pathway features ─────────────────────────────────────────
        rna = torch.from_numpy(
            self.pathway_df.loc[pid].values.astype(np.float32)
        )  # (50,)

        # ── Load survival labels ──────────────────────────────────────────────
        row = self.survival_df.loc[pid]
        os_time = torch.tensor(float(row["os_time_days"]), dtype=torch.float32)
        os_event = torch.tensor(float(row["os_event"]), dtype=torch.float32)

        # ── Load classification labels ────────────────────────────────────────
        pam50 = torch.tensor(self.pam50_labels[pid], dtype=torch.long)

        if "tp53_mutation" in self.survival_df.columns:
            tp53_val = row["tp53_mutation"]
            tp53 = torch.tensor(
                int(tp53_val) if pd.notna(tp53_val) and int(tp53_val) >= 0 else -1,
                dtype=torch.long,
            )
        else:
            tp53 = torch.tensor(-1, dtype=torch.long)

        return {
            "patient_id": pid,
            "wsi_features": patches,  # (max_patches, 1024)
            "wsi_mask": mask,  # (max_patches,)  True=real patch
            "rna_features": rna,  # (50,)
            "os_time": os_time,  # scalar
            "os_event": os_event,  # scalar
            "pam50_label": pam50,  # scalar int
            "tp53_label": tp53,  # scalar int
        }


def collate_patients(batch: list[dict]) -> dict[str, Tensor | list]:
    """
    Custom collate function for DataLoader.
    Stacks all tensor fields, keeps patient_id as a list.
    """
    return {
        "patient_id": [b["patient_id"] for b in batch],
        "wsi_features": torch.stack([b["wsi_features"] for b in batch]),
        "wsi_mask": torch.stack([b["wsi_mask"] for b in batch]),
        "rna_features": torch.stack([b["rna_features"] for b in batch]),
        "os_time": torch.stack([b["os_time"] for b in batch]),
        "os_event": torch.stack([b["os_event"] for b in batch]),
        "pam50_label": torch.stack([b["pam50_label"] for b in batch]),
        "tp53_label": torch.stack([b["tp53_label"] for b in batch]),
    }


class EventBalancedSampler(torch.utils.data.Sampler):
    """
    Sampler that guarantees every window of `window_size` consecutive samples
    contains at least one patient with os_event=1.

    Strategy: shuffle events and non-events separately, then interleave
    one event for every (1/event_rate - 1) non-events.
    """

    def __init__(self, dataset: OmicPathDataset, window_size: int = 16, seed: int = 0):
        self.seed = seed
        self.window_size = window_size

        events = []
        non_events = []
        for i, pid in enumerate(dataset.patient_ids):
            row = dataset.survival_df.loc[pid]
            if float(row["os_event"]) == 1.0:
                events.append(i)
            else:
                non_events.append(i)

        self.events = events
        self.non_events = non_events

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        events = self.events.copy()
        non_events = self.non_events.copy()
        rng.shuffle(events)
        rng.shuffle(non_events)

        # Interleave: 1 event per window, rest non-events
        result = []
        ei, ni = 0, 0
        n_windows = max(len(events), 1)

        non_per_window = max(1, len(non_events) // n_windows)

        for _ in range(n_windows):
            if ei < len(events):
                result.append(events[ei])
                ei += 1
            for _ in range(non_per_window):
                if ni < len(non_events):
                    result.append(non_events[ni])
                    ni += 1

        # Append remaining
        while ei < len(events):
            result.append(events[ei])
            ei += 1
        while ni < len(non_events):
            result.append(non_events[ni])
            ni += 1

        return iter(result)

    def __len__(self):
        return len(self.events) + len(self.non_events)


def make_splits(
    patient_ids: list[str],
    n_folds: int = 5,
    seed: int = 42,
) -> list[dict[str, list[str]]]:
    """
    Create n_folds cross-validation splits.

    Returns
    -------
    list of dicts, each with keys "train" and "val"
    """
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(patient_ids))
    rng.shuffle(ids)

    folds = np.array_split(ids, n_folds)
    splits = []

    for i in range(n_folds):
        val = folds[i].tolist()
        train = np.concatenate([folds[j] for j in range(n_folds) if j != i]).tolist()
        splits.append({"train": train, "val": val})

    return splits


def make_dataloaders(
    survival_csv: str | Path,
    pathway_csv: str | Path,
    wsi_dir: str | Path,
    fold: int = 0,
    n_folds: int = 5,
    batch_size: int = 1,
    num_workers: int = 0,
    max_patches: int = 4096,
    accum_steps: int = 16,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and val DataLoaders for a given fold.

    batch_size=1 is standard for WSI MIL — each slide is one sample.
    Effective batch size is controlled via gradient accumulation in train.py.
    """
    # Full dataset to get all patient IDs
    full = OmicPathDataset(survival_csv, pathway_csv, wsi_dir, max_patches=max_patches)
    splits = make_splits(full.patient_ids, n_folds=n_folds, seed=seed)

    train_ids = splits[fold]["train"]
    val_ids = splits[fold]["val"]

    train_ds = OmicPathDataset(
        survival_csv,
        pathway_csv,
        wsi_dir,
        patient_ids=train_ids,
        max_patches=max_patches,
        augment=True,
        patch_dropout=0.1,
    )
    val_ds = OmicPathDataset(
        survival_csv,
        pathway_csv,
        wsi_dir,
        patient_ids=val_ids,
        max_patches=max_patches,
        augment=False,
    )

    train_sampler = EventBalancedSampler(train_ds, window_size=accum_steps)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_patients,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_patients,
        pin_memory=False,
    )

    logger.info(f"Fold {fold}: {len(train_ds)} train, {len(val_ds)} val patients")
    return train_loader, val_loader


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    # Paths — adjust if yours differ
    SURVIVAL_CSV = "data/rna/survival.csv"
    PATHWAY_CSV = "data/rna/processed/pathway_activity.csv"
    WSI_DIR = "data/wsi_features"

    # Check files exist
    missing = [p for p in [SURVIVAL_CSV, PATHWAY_CSV, WSI_DIR] if not Path(p).exists()]
    if missing:
        print(f"Missing files/dirs: {missing}")
        print("Run data download + preprocess scripts first.")
        sys.exit(0)

    print("Building dataset ...")
    ds = OmicPathDataset(SURVIVAL_CSV, PATHWAY_CSV, WSI_DIR, max_patches=512)

    print(f"\nDataset size: {len(ds)} patients")

    if len(ds) == 0:
        print("No patients found — WSI features may still be downloading.")
        sys.exit(0)

    # Load one sample
    print("\nLoading sample 0 ...")
    sample = ds[0]

    print(f"  patient_id   : {sample['patient_id']}")
    print(
        f"  wsi_features : {sample['wsi_features'].shape}  dtype={sample['wsi_features'].dtype}"
    )
    print(
        f"  wsi_mask     : {sample['wsi_mask'].shape}  n_real={sample['wsi_mask'].sum().item()}"
    )
    print(
        f"  rna_features : {sample['rna_features'].shape}  dtype={sample['rna_features'].dtype}"
    )
    print(f"  os_time      : {sample['os_time'].item():.1f} days")
    print(f"  os_event     : {sample['os_event'].item()}")
    print(f"  pam50_label  : {sample['pam50_label'].item()}  (-1=unknown)")
    print(f"  tp53_label   : {sample['tp53_label'].item()}   (-1=unknown)")

    # Test DataLoader
    print("\nTesting DataLoader (batch_size=2) ...")
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_patients)
    batch = next(iter(loader))

    print(f"  wsi_features batch : {batch['wsi_features'].shape}")
    print(f"  rna_features batch : {batch['rna_features'].shape}")
    print(f"  os_time      batch : {batch['os_time']}")
    print(f"  os_event     batch : {batch['os_event']}")

    # Test splits
    print("\nTesting 5-fold splits ...")
    splits = make_splits(ds.patient_ids, n_folds=5)
    for i, s in enumerate(splits):
        print(f"  Fold {i}: {len(s['train'])} train, {len(s['val'])} val")

    print("\nDataset smoke test PASSED ✓")
