"""
src/validator.py
─────────────────
Shared validation logic used by both train.py (per-epoch) and evaluate.py (full analysis).

Exports:
    validate()  — one pass over a DataLoader, returns metrics dict + raw predictions
"""

from __future__ import annotations

import logging

import torch
from torch.amp import autocast
from tqdm import tqdm

from .losses import MultiTaskLoss
from .metrics import compute_all_metrics
from .models import OmicPath

logger = logging.getLogger(__name__)


@torch.no_grad()
def validate(
    model: OmicPath,
    loader: torch.utils.data.DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
    desc: str = "  val  ",
) -> dict:
    """
    Full pass over a DataLoader.

    Returns
    -------
    dict with keys:
        loss, survival/c_index, pam50/accuracy, pam50/macro_f1,
        pam50/f1_*, tp53/auroc
        _risk_scores   : (N,1) float tensor
        _pam50_logits  : (N,5) float tensor
        _tp53_logits   : (N,2) float tensor
        _os_time       : (N,)  float tensor
        _os_event      : (N,)  float tensor
        _pam50_labels  : (N,)  long tensor
        _tp53_labels   : (N,)  long tensor
        _patient_ids   : list[str]
    """
    model.eval()

    all_risk = []
    all_time = []
    all_event = []
    all_pam50_logits = []
    all_tp53_logits = []
    all_pam50_labels = []
    all_tp53_labels = []
    all_patient_ids = []
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc=desc, leave=False):
        wsi = batch["wsi_features"].to(device)
        mask = batch["wsi_mask"].to(device)
        rna = batch["rna_features"].to(device)
        time = batch["os_time"].to(device)
        event = batch["os_event"].to(device)
        pam50 = batch["pam50_label"].to(device)
        tp53 = batch["tp53_label"].to(device)

        with autocast("cuda"):
            out = model(wsi, rna, mask)
            losses = criterion(
                out.survival_risk,
                out.pam50_logits,
                out.tp53_logits,
                time,
                event,
                pam50,
                tp53,
            )

        all_risk.append(out.survival_risk.cpu())
        all_time.append(time.cpu())
        all_event.append(event.cpu())
        all_pam50_logits.append(out.pam50_logits.cpu())
        all_tp53_logits.append(out.tp53_logits.cpu())
        all_pam50_labels.append(pam50.cpu())
        all_tp53_labels.append(tp53.cpu())
        all_patient_ids.extend(batch["patient_id"])
        total_loss += losses["total"].item()
        n_batches += 1

    risk_scores = torch.cat(all_risk)
    pam50_logits = torch.cat(all_pam50_logits)
    tp53_logits = torch.cat(all_tp53_logits)
    os_time = torch.cat(all_time)
    os_event = torch.cat(all_event)
    pam50_labels = torch.cat(all_pam50_labels)
    tp53_labels = torch.cat(all_tp53_labels)

    metrics = compute_all_metrics(
        survival_risk=risk_scores,
        pam50_logits=pam50_logits,
        tp53_logits=tp53_logits,
        os_time=os_time,
        os_event=os_event,
        pam50_labels=pam50_labels,
        tp53_labels=tp53_labels,
    )

    metrics["loss"] = total_loss / max(n_batches, 1)
    metrics["_risk_scores"] = risk_scores
    metrics["_pam50_logits"] = pam50_logits
    metrics["_tp53_logits"] = tp53_logits
    metrics["_os_time"] = os_time
    metrics["_os_event"] = os_event
    metrics["_pam50_labels"] = pam50_labels
    metrics["_tp53_labels"] = tp53_labels
    metrics["_patient_ids"] = all_patient_ids

    return metrics
