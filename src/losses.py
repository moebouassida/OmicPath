"""
src/losses.py
──────────────
Loss functions for OmicPath multitask learning.

THREE LOSSES:
    1. CoxPHLoss      — survival prediction (continuous time-to-event)
    2. CrossEntropyLoss — PAM50 subtype classification (5-class)
    3. CrossEntropyLoss — TP53 mutation classification (binary)

    Combined as: L = w1*Cox + w2*PAM50 + w3*TP53
    Weights from config.yaml: survival=1.0, pam50=0.5, tp53=0.3

WHAT IS THE COX LOSS?
    Standard cross-entropy won't work for survival because:
        - We don't know WHEN patients will die — just whether they
          died during the study (event=1) or were still alive (event=0, censored)
        - Censored patients still give us information: "they survived AT LEAST
          this long" — we can't just ignore them

    The Cox partial likelihood solves this. The key insight:
        At the moment patient i dies, what is the probability that
        it was patient i who died, given the set of patients still alive?

        P(i dies | risk set) = exp(risk_i) / sum(exp(risk_j) for j in risk set)

    We want this probability to be high for the patient who actually died.
    Maximising this = minimising its negative log = our loss.

    The Breslow approximation handles tied death times (multiple patients
    dying on the same day) which is common in clinical data.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CoxPHLoss(nn.Module):
    """
    Cox Proportional Hazards loss using the Breslow approximation.

    Handles:
        - Censored observations (event=0 means "still alive at last follow-up")
        - Tied event times (multiple deaths on same day)
        - Numerical stability via log-sum-exp trick

    Parameters
    ----------
    l2_reg : float   L2 regularisation on risk scores (prevents score explosion)
    eps    : float   Small constant for numerical stability
    """

    def __init__(self, l2_reg: float = 1e-4, eps: float = 1e-7) -> None:
        super().__init__()
        self.l2_reg = l2_reg
        self.eps = eps

    def forward(
        self,
        risk: Tensor,  # (B, 1) or (B,)  log-hazard scores
        time: Tensor,  # (B,)             survival times in days
        event: Tensor,  # (B,)             1=died, 0=censored
    ) -> Tensor:
        """
        Compute negative Cox partial log-likelihood.

        Step by step:
            1. Sort patients by survival time (descending)
            2. For each death event, compute log P(this patient dies | risk set)
            3. Sum over all death events → log likelihood
            4. Return negative (we minimise, so flip sign)

        Parameters
        ----------
        risk  : (B,)  Predicted log-hazard scores (higher = worse prognosis)
        time  : (B,)  Survival time in days
        event : (B,)  1 if patient died, 0 if censored

        Returns
        -------
        Scalar loss
        """
        risk = risk.squeeze(
            -1
        ).float()  # (B,) — must be float32, logcumsumexp not in fp16
        event = event.float()

        # Need at least one event to compute loss
        if event.sum() == 0:
            return torch.tensor(0.0, requires_grad=True, device=risk.device)

        # ── Sort by survival time descending ─────────────────────────────────
        # This is required for the Breslow approximation.
        # After sorting, the risk set for patient i is patients i, i+1, ..., B-1
        # (everyone with equal or longer survival time)
        order = torch.argsort(time, descending=True)
        risk = risk[order]
        event = event[order]

        # ── Log-sum-exp trick for numerical stability ─────────────────────────
        # Instead of sum(exp(risk_j)), compute log(sum(exp(risk_j)))
        # using the identity: log(sum(exp(x))) = max(x) + log(sum(exp(x - max(x))))
        # This prevents overflow when risk scores are large
        log_cumsum_exp = torch.logcumsumexp(risk, dim=0)

        # ── Cox partial log-likelihood ────────────────────────────────────────
        # For each patient i who died (event=1):
        #   log P(i | risk set) = risk_i - log(sum(exp(risk_j), j in risk set))
        #                       = risk_i - log_cumsum_exp[i]
        #
        # Sum only over patients who actually died (event=1)
        log_likelihood = (risk - log_cumsum_exp) * event
        loss = -log_likelihood.sum() / (event.sum() + self.eps)

        # ── L2 regularisation ─────────────────────────────────────────────────
        # Prevents risk scores from growing arbitrarily large
        l2 = self.l2_reg * (risk**2).mean()

        return loss + l2


class MultiTaskLoss(nn.Module):
    """
    Weighted combination of Cox survival loss + PAM50 + TP53 cross-entropy.

    Labels of -1 are treated as "unknown" and masked out of the loss.
    This handles:
        - Missing PAM50 labels (we haven't downloaded them yet)
        - Missing TP53 labels (before mutation file is downloaded)
        - Class imbalance via optional class weights

    Parameters
    ----------
    survival_weight : float   Weight for Cox loss (default 1.0)
    pam50_weight    : float   Weight for PAM50 CE loss (default 0.5)
    tp53_weight     : float   Weight for TP53 CE loss (default 0.3)
    l2_reg          : float   Cox L2 regularisation
    """

    PAM50_CLASSES = ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"]
    TP53_CLASSES = ["wildtype", "mutated"]

    def __init__(
        self,
        survival_weight: float = 1.0,
        pam50_weight: float = 0.5,
        tp53_weight: float = 0.3,
        l2_reg: float = 1e-4,
    ) -> None:
        super().__init__()
        self.survival_weight = survival_weight
        self.pam50_weight = pam50_weight
        self.tp53_weight = tp53_weight

        self.cox_loss = CoxPHLoss(l2_reg=l2_reg)

        # ignore_index=-1 automatically skips unknown labels
        self.pam50_ce = nn.CrossEntropyLoss(ignore_index=-1)
        self.tp53_ce = nn.CrossEntropyLoss(ignore_index=-1)

    def forward(
        self,
        survival_risk: Tensor,  # (B, 1)
        pam50_logits: Tensor,  # (B, 5)
        tp53_logits: Tensor,  # (B, 2)
        os_time: Tensor,  # (B,)
        os_event: Tensor,  # (B,)
        pam50_labels: Tensor,  # (B,)  int, -1 = unknown
        tp53_labels: Tensor,  # (B,)  int, -1 = unknown
    ) -> dict[str, Tensor]:
        """
        Compute all losses and return a dict for logging.

        Returns
        -------
        dict with keys: total, survival, pam50, tp53
        """
        # Survival loss — always computed (we always have OS labels)
        survival_loss = self.cox_loss(survival_risk, os_time, os_event)

        # Classification losses — -1 labels masked by ignore_index
        # If ALL labels are -1, CE returns nan — replace with 0
        pam50_loss = self.pam50_ce(pam50_logits, pam50_labels)
        tp53_loss = self.tp53_ce(tp53_logits, tp53_labels)
        if torch.isnan(pam50_loss):
            pam50_loss = torch.tensor(0.0, device=pam50_logits.device)
        if torch.isnan(tp53_loss):
            tp53_loss = torch.tensor(0.0, device=tp53_logits.device)

        # Weighted sum
        total = (
            self.survival_weight * survival_loss
            + self.pam50_weight * pam50_loss
            + self.tp53_weight * tp53_loss
        )

        return {
            "total": total,
            "survival": survival_loss,
            "pam50": pam50_loss,
            "tp53": tp53_loss,
        }


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running losses smoke test ...")
    torch = __import__("torch")

    B = 8

    # ── CoxPH Loss ────────────────────────────────────────────────────────────
    cox = CoxPHLoss()

    risk = torch.randn(B, 1)
    time = torch.randint(100, 3000, (B,)).float()
    event = torch.bernoulli(torch.full((B,), 0.3))  # ~30% events

    loss_cox = cox(risk, time, event)
    assert loss_cox.shape == torch.Size(
        []
    ), f"Cox loss should be scalar, got {loss_cox.shape}"
    assert not torch.isnan(loss_cox), "Cox loss is NaN"
    assert not torch.isinf(loss_cox), "Cox loss is Inf"
    print(f"  CoxPH loss: {loss_cox.item():.4f}  ✓")

    # Edge case: all censored (no events) — should return 0
    loss_all_censored = cox(risk, time, torch.zeros(B))
    assert loss_all_censored.item() == 0.0, "All-censored loss should be 0"
    print(f"  All-censored edge case: {loss_all_censored.item():.4f}  ✓")

    # Gradient flows back to risk scores — use fresh event with at least one death
    event_with_deaths = torch.bernoulli(torch.full((B,), 0.5)).clamp(min=0)
    event_with_deaths[0] = 1.0  # guarantee at least one event
    risk_g = torch.randn(B, 1, requires_grad=True)
    loss_g = cox(risk_g, time, event_with_deaths)
    loss_g.backward()
    assert risk_g.grad is not None, "No gradient to risk scores"
    print("  CoxPH gradient flow: ✓")

    # ── MultiTask Loss ────────────────────────────────────────────────────────
    mt_loss = MultiTaskLoss(survival_weight=1.0, pam50_weight=0.5, tp53_weight=0.3)

    survival_risk = torch.randn(B, 1)
    pam50_logits = torch.randn(B, 5)
    tp53_logits = torch.randn(B, 2)
    os_time = torch.randint(100, 3000, (B,)).float()
    os_event = torch.bernoulli(torch.full((B,), 0.3))
    pam50_labels = torch.randint(0, 5, (B,))
    tp53_labels = torch.randint(0, 2, (B,))

    losses = mt_loss(
        survival_risk,
        pam50_logits,
        tp53_logits,
        os_time,
        os_event,
        pam50_labels,
        tp53_labels,
    )

    for k, v in losses.items():
        assert not torch.isnan(v), f"{k} loss is NaN"
        print(f"  {k:<12} loss: {v.item():.4f}  ✓")

    # Test with unknown labels (-1)
    pam50_unknown = torch.full((B,), -1, dtype=torch.long)
    tp53_unknown = torch.full((B,), -1, dtype=torch.long)
    losses_unknown = mt_loss(
        survival_risk,
        pam50_logits,
        tp53_logits,
        os_time,
        os_event,
        pam50_unknown,
        tp53_unknown,
    )
    assert not torch.isnan(losses_unknown["total"]), "Loss is NaN with unknown labels"
    print("\n  Unknown labels (-1) handled correctly: ✓")
    print(f"  Total loss with all unknown labels: {losses_unknown['total'].item():.4f}")

    print("\nLosses smoke test PASSED ✓")
