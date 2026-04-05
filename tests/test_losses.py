"""
tests/test_losses.py
─────────────────────
Tests for survival and multitask losses.
"""
import pytest
import torch


class TestCoxPHLoss:
    def test_returns_scalar(self):
        from src.losses import CoxPHLoss
        loss_fn = CoxPHLoss()
        risk    = torch.randn(8, 1)
        times   = torch.randint(100, 3000, (8,)).float()
        events  = torch.ones(8)
        loss    = loss_fn(risk, times, events)
        assert loss.ndim == 0, "CoxPH loss should be scalar"

    def test_zero_when_no_events(self):
        from src.losses import CoxPHLoss
        loss_fn = CoxPHLoss()
        risk    = torch.randn(8, 1)
        times   = torch.randint(100, 3000, (8,)).float()
        events  = torch.zeros(8)   # no events
        loss    = loss_fn(risk, times, events)
        assert loss.item() == 0.0, "Loss should be 0 with no events"

    def test_lower_risk_for_longer_survivors(self):
        """Model that ranks correctly should have lower Cox loss than random."""
        from src.losses import CoxPHLoss
        import numpy as np
        torch.manual_seed(0)
        loss_fn = CoxPHLoss()
        times   = torch.tensor([100., 200., 300., 400., 500., 600., 700., 800.])
        events  = torch.ones(8)
        # Perfect ranking: shorter survival → higher risk score
        # times are [100..800], so patient with time=100 should have highest risk
        good_risk = torch.tensor([[7.], [5.], [3.], [1.], [-1.], [-3.], [-5.], [-7.]])
        # Random ranking
        random_losses = []
        for _ in range(20):
            rand_risk = torch.randn(8, 1)
            random_losses.append(loss_fn(rand_risk, times, events).item())
        good_loss   = loss_fn(good_risk, times, events).item()
        mean_random = float(np.mean(random_losses))
        assert good_loss < mean_random, \
            f"Good ranking ({good_loss:.4f}) should beat random mean ({mean_random:.4f})"

    def test_gradients_flow(self):
        from src.losses import CoxPHLoss
        loss_fn = CoxPHLoss()
        risk    = torch.randn(8, 1, requires_grad=True)
        times   = torch.randint(100, 3000, (8,)).float()
        events  = torch.tensor([1., 0., 1., 0., 1., 0., 1., 0.])
        loss    = loss_fn(risk, times, events)
        loss.backward()
        assert risk.grad is not None
        assert not torch.isnan(risk.grad).any()

    def test_no_nan_with_tied_times(self):
        from src.losses import CoxPHLoss
        loss_fn = CoxPHLoss()
        risk    = torch.randn(8, 1)
        times   = torch.tensor([100., 100., 200., 200., 300., 300., 400., 400.])
        events  = torch.ones(8)
        loss    = loss_fn(risk, times, events)
        assert not torch.isnan(loss), "NaN with tied event times"


class TestMultiTaskLoss:
    def test_all_keys_present(self, wsi_batch, rna_batch,
                               survival_batch, pam50_batch, tp53_batch,
                               model, device):
        from src.losses import MultiTaskLoss
        patches, mask   = wsi_batch
        times, events   = survival_batch
        with torch.no_grad():
            out = model(patches, rna_batch, mask)
        criterion = MultiTaskLoss()
        losses    = criterion(
            out.survival_risk, out.pam50_logits, out.tp53_logits,
            times, events, pam50_batch, tp53_batch,
        )
        for key in ["total", "survival", "pam50", "tp53"]:
            assert key in losses, f"Missing key: {key}"

    def test_total_is_weighted_sum(self, wsi_batch, rna_batch,
                                    survival_batch, pam50_batch, tp53_batch,
                                    model, device):
        from src.losses import MultiTaskLoss
        patches, mask = wsi_batch
        times, events = survival_batch
        with torch.no_grad():
            out = model(patches, rna_batch, mask)
        criterion = MultiTaskLoss(survival_weight=1.0, pam50_weight=0.5, tp53_weight=0.3)
        losses    = criterion(
            out.survival_risk, out.pam50_logits, out.tp53_logits,
            times, events, pam50_batch, tp53_batch,
        )
        expected = (1.0 * losses["survival"] +
                    0.5 * losses["pam50"]    +
                    0.3 * losses["tp53"])
        assert torch.allclose(losses["total"], expected, atol=1e-5)

    def test_custom_weights(self):
        from src.losses import MultiTaskLoss
        criterion = MultiTaskLoss(survival_weight=2.0, pam50_weight=1.0, tp53_weight=0.5)
        assert criterion.survival_weight == 2.0
        assert criterion.pam50_weight    == 1.0
        assert criterion.tp53_weight     == 0.5

    def test_no_nan_in_losses(self, wsi_batch, rna_batch,
                               survival_batch, pam50_batch, tp53_batch,
                               model, device):
        from src.losses import MultiTaskLoss
        patches, mask = wsi_batch
        times, events = survival_batch
        with torch.no_grad():
            out = model(patches, rna_batch, mask)
        criterion = MultiTaskLoss()
        losses    = criterion(
            out.survival_risk, out.pam50_logits, out.tp53_logits,
            times, events, pam50_batch, tp53_batch,
        )
        for k, v in losses.items():
            assert not torch.isnan(v), f"NaN in {k} loss"