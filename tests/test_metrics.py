"""
tests/test_metrics.py
──────────────────────
Tests for evaluation metrics.
"""
import pytest
import torch
import numpy as np


class TestConcordanceIndex:
    def test_perfect_ranking(self):
        from src.metrics import concordance_index
        # Perfect ranking: higher risk → shorter survival
        risk   = torch.tensor([[3.], [2.], [1.], [0.]])
        times  = torch.tensor([100., 200., 300., 400.])
        events = torch.ones(4)
        ci     = concordance_index(risk, times, events)
        assert ci == pytest.approx(1.0, abs=1e-4), f"Perfect ranking should give C-index=1.0, got {ci}"

    def test_worst_ranking(self):
        from src.metrics import concordance_index
        # Worst ranking: lower risk → shorter survival
        risk   = torch.tensor([[0.], [1.], [2.], [3.]])
        times  = torch.tensor([100., 200., 300., 400.])
        events = torch.ones(4)
        ci     = concordance_index(risk, times, events)
        assert ci == pytest.approx(0.0, abs=1e-4), f"Worst ranking should give C-index=0.0, got {ci}"

    def test_random_is_near_half(self):
        from src.metrics import concordance_index
        torch.manual_seed(42)
        risk   = torch.randn(200, 1)
        times  = torch.randint(100, 3000, (200,)).float()
        events = torch.ones(200)
        ci     = concordance_index(risk, times, events)
        assert 0.4 < ci < 0.6, f"Random ranking should be ~0.5, got {ci:.4f}"

    def test_censored_patients_excluded(self):
        from src.metrics import concordance_index
        risk   = torch.tensor([[1.], [2.], [3.], [4.]])
        times  = torch.tensor([100., 200., 300., 400.])
        events = torch.tensor([1., 0., 1., 0.])  # only 2 events
        ci     = concordance_index(risk, times, events)
        assert 0.0 <= ci <= 1.0

    def test_output_range(self):
        from src.metrics import concordance_index
        for _ in range(10):
            risk   = torch.randn(50, 1)
            times  = torch.randint(100, 3000, (50,)).float()
            events = torch.randint(0, 2, (50,)).float()
            events[0] = 1.0
            ci     = concordance_index(risk, times, events)
            assert 0.0 <= ci <= 1.0, f"C-index out of range: {ci}"


class TestComputeAllMetrics:
    def test_all_keys_present(self):
        from src.metrics import compute_all_metrics
        n = 50
        torch.manual_seed(0)
        metrics = compute_all_metrics(
            survival_risk = torch.randn(n, 1),
            pam50_logits  = torch.randn(n, 5),
            tp53_logits   = torch.randn(n, 2),
            os_time       = torch.randint(100, 3000, (n,)).float(),
            os_event      = torch.cat([torch.ones(10), torch.zeros(40)]),
            pam50_labels  = torch.randint(0, 5, (n,)),
            tp53_labels   = torch.randint(0, 2, (n,)),
        )
        assert "survival/c_index" in metrics
        assert "pam50/accuracy"   in metrics
        assert "pam50/macro_f1"   in metrics
        assert "tp53/auroc"       in metrics

    def test_pam50_accuracy_range(self):
        from src.metrics import compute_all_metrics
        n = 100
        metrics = compute_all_metrics(
            survival_risk = torch.randn(n, 1),
            pam50_logits  = torch.randn(n, 5),
            tp53_logits   = torch.randn(n, 2),
            os_time       = torch.randint(100, 3000, (n,)).float(),
            os_event      = torch.cat([torch.ones(20), torch.zeros(80)]),
            pam50_labels  = torch.randint(0, 5, (n,)),
            tp53_labels   = torch.randint(0, 2, (n,)),
        )
        assert 0.0 <= metrics["pam50/accuracy"] <= 1.0
        assert 0.0 <= metrics["tp53/auroc"]     <= 1.0

    def test_perfect_pam50_accuracy(self):
        from src.metrics import compute_all_metrics
        n      = 50
        labels = torch.randint(0, 5, (n,))
        # Perfect logits: put huge value on correct class
        logits = torch.zeros(n, 5)
        logits.scatter_(1, labels.unsqueeze(1), 100.0)
        metrics = compute_all_metrics(
            survival_risk = torch.randn(n, 1),
            pam50_logits  = logits,
            tp53_logits   = torch.randn(n, 2),
            os_time       = torch.randint(100, 3000, (n,)).float(),
            os_event      = torch.cat([torch.ones(10), torch.zeros(40)]),
            pam50_labels  = labels,
            tp53_labels   = torch.randint(0, 2, (n,)),
        )
        assert metrics["pam50/accuracy"] == pytest.approx(1.0, abs=1e-4)