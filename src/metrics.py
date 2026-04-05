"""
src/metrics.py
───────────────
Evaluation metrics for OmicPath.

THREE METRICS:
    1. concordance_index  — survival ranking quality (primary metric)
    2. auroc              — binary classification quality (TP53)
    3. multiclass_metrics — accuracy + per-class F1 (PAM50)

WHY THESE METRICS?

    C-index (concordance index):
        The fraction of all patient pairs where the model correctly ranked
        who died first. 0.5 = random, 1.0 = perfect, ≥0.68 = our target.
        Standard metric for survival models in clinical research.

    AUROC:
        Area Under the ROC Curve. For TP53 binary classification.
        0.5 = random, 1.0 = perfect. Threshold-independent — measures
        ranking quality across all possible decision thresholds.

    F1 / Accuracy:
        For PAM50 5-class classification. F1 handles class imbalance
        better than accuracy (Basal has far fewer samples than Luminal A).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def concordance_index(
    risk: Tensor | np.ndarray,
    time: Tensor | np.ndarray,
    event: Tensor | np.ndarray,
) -> float:
    """
    Compute the concordance index (C-index) for survival predictions.

    For every pair of patients (i, j) where patient i died before patient j
    (and patient i actually had an event — not censored):
        → concordant   if risk_i > risk_j  (model correctly ranked i as higher risk)
        → discordant   if risk_i < risk_j  (model got it wrong)
        → tied         if risk_i == risk_j (model couldn't distinguish)

    C-index = concordant pairs / (concordant + discordant pairs)

    Censored patients (event=0) can only appear as j (the longer-surviving patient)
    — we never know if they would have died before an uncensored patient.

    Parameters
    ----------
    risk  : (N,)  Predicted risk scores (higher = worse prognosis)
    time  : (N,)  Survival times
    event : (N,)  1=died, 0=censored

    Returns
    -------
    float  C-index in [0, 1]
    """
    # Convert to numpy for easier handling
    if isinstance(risk, Tensor):
        risk = risk.detach().cpu().numpy()
    if isinstance(time, Tensor):
        time = time.detach().cpu().numpy()
    if isinstance(event, Tensor):
        event = event.detach().cpu().numpy()

    risk = np.asarray(risk, dtype=float).ravel()
    time = np.asarray(time, dtype=float).ravel()
    event = np.asarray(event, dtype=float).ravel()

    concordant = 0
    discordant = 0
    tied_risk = 0

    n = len(risk)

    # O(N²) loop — fine for eval set size (~200 patients)
    for i in range(n):
        if event[i] == 0:
            # Censored patient — can't be the "earlier" death in a pair
            continue

        for j in range(n):
            if i == j:
                continue

            # We need patient i to have died strictly before patient j
            # (or patient j censored at a later time)
            if time[j] <= time[i]:
                continue

            # This is a comparable pair — i died before j's last observation
            if risk[i] > risk[j]:
                concordant += 1
            elif risk[i] < risk[j]:
                discordant += 1
            else:
                tied_risk += 1

    total = concordant + discordant + tied_risk
    if total == 0:
        return 0.5  # no comparable pairs — return random baseline

    return (concordant + 0.5 * tied_risk) / total


def auroc(
    logits: Tensor | np.ndarray,
    labels: Tensor | np.ndarray,
    ignore_index: int = -1,
) -> float:
    """
    Compute AUROC for binary classification (TP53 mutation).

    Parameters
    ----------
    logits       : (N, 2)  Raw model outputs
    labels       : (N,)    True labels (0 or 1), -1 = unknown (ignored)
    ignore_index : int     Label value to ignore

    Returns
    -------
    float  AUROC in [0, 1], or 0.5 if no valid labels
    """
    if isinstance(logits, Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(labels, Tensor):
        labels = labels.detach().cpu().numpy()

    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=float).ravel()

    # Mask out unknown labels
    mask = labels != ignore_index
    labels = labels[mask]
    logits = logits[mask]

    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.5  # can't compute AUROC with one class

    # Convert logits to probability of class 1
    # softmax: prob_1 = exp(logit_1) / (exp(logit_0) + exp(logit_1))
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    scores = probs[:, 1]  # probability of being mutated

    # Compute AUROC as area under ROC curve
    # Equivalent to P(score_positive > score_negative) — same as C-index for binary
    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort by score descending
    order = np.argsort(scores)[::-1]
    labels_sorted = labels[order]

    # Count concordant pairs
    tp_cumsum = np.cumsum(labels_sorted == 1)
    fp_cumsum = np.cumsum(labels_sorted == 0)

    tpr = tp_cumsum / n_pos
    fpr = fp_cumsum / n_neg

    # AUC via trapezoidal rule
    auc = np.trapezoid(tpr, fpr)
    return float(abs(auc))  # abs handles numerical sign issues


def multiclass_metrics(
    logits: Tensor | np.ndarray,
    labels: Tensor | np.ndarray,
    class_names: list[str] | None = None,
    ignore_index: int = -1,
) -> dict[str, float]:
    """
    Compute accuracy and macro F1 for PAM50 5-class classification.

    Parameters
    ----------
    logits       : (N, 5)   Raw model outputs
    labels       : (N,)     True class indices (0-4), -1 = unknown
    class_names  : list     Optional class names for per-class F1
    ignore_index : int      Label value to ignore

    Returns
    -------
    dict with keys: accuracy, macro_f1, and per-class f1s
    """
    if isinstance(logits, Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(labels, Tensor):
        labels = labels.detach().cpu().numpy()

    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=int).ravel()

    # Mask unknown labels
    mask = labels != ignore_index
    labels = labels[mask]
    logits = logits[mask]

    if len(labels) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    preds = logits.argmax(axis=1)

    # Accuracy
    accuracy = (preds == labels).mean()

    # Per-class F1
    n_classes = logits.shape[1]
    f1_scores = []

    for c in range(n_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_scores.append(float(f1))

    macro_f1 = float(np.mean(f1_scores))

    result = {
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
    }

    # Add per-class F1s
    names = class_names or [str(i) for i in range(n_classes)]
    for name, f1 in zip(names, f1_scores):
        result[f"f1_{name}"] = f1

    return result


def compute_all_metrics(
    survival_risk: Tensor,
    pam50_logits: Tensor,
    tp53_logits: Tensor,
    os_time: Tensor,
    os_event: Tensor,
    pam50_labels: Tensor,
    tp53_labels: Tensor,
) -> dict[str, float]:
    """
    Compute all metrics in one call. Used in the validation loop.

    Returns
    -------
    dict with all metric values, prefixed by task
    """
    PAM50_NAMES = ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"]

    metrics = {}

    # Survival
    metrics["survival/c_index"] = concordance_index(
        survival_risk.squeeze(-1), os_time, os_event
    )

    # PAM50
    pam50 = multiclass_metrics(pam50_logits, pam50_labels, PAM50_NAMES)
    for k, v in pam50.items():
        metrics[f"pam50/{k}"] = v

    # TP53
    metrics["tp53/auroc"] = auroc(tp53_logits, tp53_labels)

    return metrics


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running metrics smoke test ...")

    N = 100

    # ── C-index ───────────────────────────────────────────────────────────────
    # Perfect model: risk score = negative survival time
    time = torch.randint(100, 3000, (N,)).float()
    event = torch.bernoulli(torch.full((N,), 0.3))
    risk_perfect = -time  # perfectly ranked
    risk_random = torch.randn(N)
    risk_reversed = time  # perfectly wrong

    ci_perfect = concordance_index(risk_perfect, time, event)
    ci_random = concordance_index(risk_random, time, event)
    ci_reversed = concordance_index(risk_reversed, time, event)

    print(f"\n  C-index (perfect ranking) : {ci_perfect:.4f}  (should be ~1.0)")
    print(f"  C-index (random)          : {ci_random:.4f}  (should be ~0.5)")
    print(f"  C-index (reversed)        : {ci_reversed:.4f}  (should be ~0.0)")

    assert ci_perfect > 0.95, f"Perfect C-index should be >0.95, got {ci_perfect}"
    assert 0.3 < ci_random < 0.7, f"Random C-index should be ~0.5, got {ci_random}"
    assert ci_reversed < 0.1, f"Reversed C-index should be <0.1, got {ci_reversed}"

    # ── AUROC ─────────────────────────────────────────────────────────────────
    labels_tp53 = torch.randint(0, 2, (N,))
    logits_perfect = torch.zeros(N, 2)
    logits_perfect[torch.arange(N), labels_tp53] = 10.0  # confident and correct

    auc_perfect = auroc(logits_perfect, labels_tp53)
    auc_random = auroc(torch.randn(N, 2), labels_tp53)

    print(f"\n  AUROC (perfect) : {auc_perfect:.4f}  (should be ~1.0)")
    print(f"  AUROC (random)  : {auc_random:.4f}  (should be ~0.5)")

    assert auc_perfect > 0.95, f"Perfect AUROC should be >0.95, got {auc_perfect}"

    # Unknown labels handled
    labels_unknown = torch.full((N,), -1, dtype=torch.long)
    auc_unknown = auroc(torch.randn(N, 2), labels_unknown)
    print(f"  AUROC (all unknown) : {auc_unknown:.4f}  (should be 0.5)")

    # ── PAM50 multiclass ──────────────────────────────────────────────────────
    labels_pam50 = torch.randint(0, 5, (N,))
    logits_pam50_perfect = torch.zeros(N, 5)
    logits_pam50_perfect[torch.arange(N), labels_pam50] = 10.0

    m_perfect = multiclass_metrics(logits_pam50_perfect, labels_pam50)
    m_random = multiclass_metrics(torch.randn(N, 5), labels_pam50)

    print(
        f"\n  PAM50 accuracy (perfect) : {m_perfect['accuracy']:.4f}  (should be 1.0)"
    )
    print(f"  PAM50 accuracy (random)  : {m_random['accuracy']:.4f}  (should be ~0.2)")
    print(f"  PAM50 macro F1 (perfect) : {m_perfect['macro_f1']:.4f}  (should be ~1.0)")

    assert m_perfect["accuracy"] == 1.0
    assert m_perfect["macro_f1"] > 0.95

    # ── compute_all_metrics ───────────────────────────────────────────────────
    all_m = compute_all_metrics(
        survival_risk=torch.randn(N, 1),
        pam50_logits=torch.randn(N, 5),
        tp53_logits=torch.randn(N, 2),
        os_time=time,
        os_event=event,
        pam50_labels=labels_pam50,
        tp53_labels=labels_tp53,
    )
    print(f"\n  All metrics keys: {list(all_m.keys())}")
    assert "survival/c_index" in all_m
    assert "pam50/accuracy" in all_m
    assert "tp53/auroc" in all_m

    print("\nMetrics smoke test PASSED ✓")
