"""
src/predict.py
───────────────
Single-patient inference. Loads a trained checkpoint and runs prediction
on one patient given their WSI .h5 file and RNA pathway scores.

Used by:
    - src/api.py      (FastAPI endpoint)
    - hf_spaces_app.py (Gradio demo)
    - Clinical deployment

USAGE:
    python -m src.predict \\
        --wsi_path data/wsi_features/TCGA-3C-AALI.h5 \\
        --rna_path data/rna/processed/pathway_activity.csv \\
        --patient_id TCGA-3C-AALI \\
        --ckpt_path checkpoints/best_fold0.pt \\
        --config config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from .models import OmicPath

logger = logging.getLogger(__name__)

PAM50_NAMES = ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(ckpt_path: str | Path, cfg: dict, device: torch.device) -> OmicPath:
    """Load trained OmicPath model from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = OmicPath.from_config(cfg["model"]).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state"].items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    logger.info(f"Loaded model from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")
    return model


def load_wsi_features(
    wsi_path: str | Path,
    max_patches: int = 4096,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    """
    Load WSI patch features from .h5 file.

    Returns
    -------
    patches : (1, max_patches, D)
    mask    : (1, max_patches)  True=real patch
    coords  : (N, 4) numpy array [x, y, w, h] or None
    """
    with h5py.File(wsi_path, "r") as f:
        key = "features" if "features" in f else list(f.keys())[0]
        arr = f[key][:]
        if arr.ndim == 3:
            arr = arr.squeeze(0)
        coords = f["coords"][:] if "coords" in f else None
        patches = torch.from_numpy(arr.astype(np.float32))

    n_patches = len(patches)

    if n_patches > max_patches:
        start = (n_patches - max_patches) // 2
        patches = patches[start : start + max_patches]
        coords = coords[start : start + max_patches] if coords is not None else None
        mask = torch.ones(max_patches, dtype=torch.bool)
    else:
        pad_len = max_patches - n_patches
        patches = torch.cat([patches, torch.zeros(pad_len, patches.shape[1])], dim=0)
        mask = torch.cat(
            [
                torch.ones(n_patches, dtype=torch.bool),
                torch.zeros(pad_len, dtype=torch.bool),
            ]
        )

    return patches.unsqueeze(0).to(device), mask.unsqueeze(0).to(device), coords


def load_rna_features(
    rna_path: str | Path,
    patient_id: str,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Load normalised pathway activity scores for one patient.

    Returns
    -------
    rna : (1, 50)
    """
    import pandas as pd

    df = pd.read_csv(rna_path, index_col=0)
    pid = patient_id[:12]

    if pid not in df.index:
        raise ValueError(f"Patient {pid} not found in {rna_path}")

    rna = torch.from_numpy(df.loc[pid].values.astype(np.float32))
    return rna.unsqueeze(0).to(device)


@torch.no_grad()
def predict(
    model: OmicPath,
    wsi_path: str | Path,
    rna_path: str | Path | None,
    patient_id: str,
    max_patches: int = 4096,
    device: torch.device = torch.device("cpu"),
    rna_tensor: torch.Tensor | None = None,
) -> dict:
    """
    Run inference for one patient.

    Returns
    -------
    dict with:
        patient_id     : str
        risk_score     : float  (higher = worse prognosis)
        risk_group     : "High" | "Low"  (relative to training median — set externally)
        pam50_subtype  : str
        pam50_probs    : dict {subtype: probability}
        tp53_mutated   : bool
        tp53_prob      : float
        attn_weights   : list[float]  (top patches by attention)
        n_patches      : int
    """
    patches, mask, coords = load_wsi_features(wsi_path, max_patches, device)
    if rna_tensor is not None:
        rna = rna_tensor.to(device)
    elif rna_path is not None:
        rna = load_rna_features(rna_path, patient_id, device)
    else:
        rna = torch.zeros(1, 50, device=device)

    out = model(patches, rna, mask)

    risk_score = out.survival_risk.squeeze().item()
    pam50_probs = torch.softmax(out.pam50_logits, dim=-1).squeeze()
    pam50_idx = pam50_probs.argmax().item()
    tp53_probs = torch.softmax(out.tp53_logits, dim=-1).squeeze()
    attn = (
        out.attn_weights.squeeze().cpu().tolist()
        if out.attn_weights is not None
        else []
    )

    return {
        "patient_id": patient_id,
        "risk_score": round(risk_score, 4),
        "risk_group": "Unknown",
        "pam50_subtype": PAM50_NAMES[pam50_idx],
        "pam50_probs": {
            name: round(pam50_probs[i].item(), 4) for i, name in enumerate(PAM50_NAMES)
        },
        "tp53_mutated": bool(tp53_probs[1].item() >= 0.5),
        "tp53_prob": round(tp53_probs[1].item(), 4),
        "attn_weights": attn,  # all weights for XAI heatmap
        "attn_top20": sorted(attn, reverse=True)[:20],
        "coords": coords,  # (N,4) numpy array or None
        "n_patches": int(mask.squeeze().sum().item()),
    }


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    model = load_model(args.ckpt_path, cfg, device)

    result = predict(
        model=model,
        wsi_path=args.wsi_path,
        rna_path=args.rna_path,
        patient_id=args.patient_id,
        max_patches=cfg["data"]["max_patches"],
        device=device,
    )

    print("\n" + "=" * 50)
    print(f"PREDICTION — {result['patient_id']}")
    print("=" * 50)
    print(f"  Risk score    : {result['risk_score']:.4f}")
    print(f"  PAM50 subtype : {result['pam50_subtype']}")
    print("  PAM50 probs   :")
    for k, v in result["pam50_probs"].items():
        print(f"      {k:<12} {v:.3f}")
    print(
        f"  TP53 mutated  : {result['tp53_mutated']} (prob={result['tp53_prob']:.3f})"
    )
    print(f"  Patches used  : {result['n_patches']}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OmicPath single-patient inference")
    parser.add_argument("--wsi_path", required=True)
    parser.add_argument("--rna_path", default="data/rna/processed/pathway_activity.csv")
    parser.add_argument("--patient_id", required=True)
    parser.add_argument("--ckpt_path", default="checkpoints/best_fold0.pt")
    parser.add_argument("--config", default="config/config.yaml")
    main(parser.parse_args())
