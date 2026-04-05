"""
src/calibrate.py
─────────────────
Post-training calibration.

WHAT IT DOES:
    1. Loads all val predictions from evaluate.py CSVs
    2. Fits a Platt scaling sigmoid on risk scores → calibrated probabilities
    3. Finds the optimal risk cutoff (maximises log-rank p-value)
    4. Saves calibration parameters to checkpoints/calibration.json
    5. Plots calibration curve before/after

These calibration parameters are then used by predict.py and api.py
to convert raw risk scores into interpretable risk groups and probabilities.

USAGE:
    python -m src.calibrate --config config.yaml
    python -m src.calibrate --all_folds --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)

CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
CONFIG_PATH = "config/config.yaml"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def platt_scale(
    risk_scores: np.ndarray,
    os_event: np.ndarray,
    os_time: np.ndarray,
    cutoff_days: int = 365 * 5,
) -> tuple[float, float]:
    """
    Fit Platt scaling: sigmoid(a * risk + b) → P(death within cutoff_days).
    Returns (a, b) parameters.
    """
    # Binary label: died within cutoff
    labels = ((os_event == 1) & (os_time <= cutoff_days)).astype(float)

    # Simple logistic regression via gradient descent
    a = nn.Parameter(torch.tensor(1.0))
    b = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.LBFGS([a, b], lr=0.1, max_iter=200)

    x = torch.tensor(risk_scores, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    def closure():
        opt.zero_grad()
        logit = a * x + b
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
        loss.backward()
        return loss

    opt.step(closure)

    return a.item(), b.item()


def find_optimal_cutoff(
    risk_scores: np.ndarray,
    os_time: np.ndarray,
    os_event: np.ndarray,
    n_thresholds: int = 50,
) -> float:
    """
    Find risk score threshold that maximises log-rank test statistic
    between high and low risk groups.
    """
    thresholds = np.percentile(risk_scores, np.linspace(20, 80, n_thresholds))
    best_stat = -np.inf
    best_thresh = np.median(risk_scores)

    for thr in thresholds:
        high = risk_scores >= thr
        low = ~high
        if high.sum() < 5 or low.sum() < 5:
            continue

        # Manual log-rank statistic
        stat = _logrank_stat(os_time, os_event, high)
        if stat > best_stat:
            best_stat = stat
            best_thresh = thr

    logger.info(f"  Optimal cutoff: {best_thresh:.4f} (log-rank stat={best_stat:.3f})")
    return float(best_thresh)


def _logrank_stat(time, event, group):
    """Simple log-rank test statistic (no scipy needed)."""
    unique_times = np.unique(time[event == 1])
    obs, var = 0.0, 0.0

    for t in unique_times:
        at_risk_1 = ((time >= t) & group).sum()
        at_risk_0 = ((time >= t) & ~group).sum()
        n = at_risk_1 + at_risk_0
        if n == 0:
            continue
        events_t = (event == 1) & (time == t)
        d = events_t.sum()
        d1 = (events_t & group).sum()
        e1 = d * at_risk_1 / n
        v1 = d * at_risk_1 * at_risk_0 / (n * n) if n > 1 else 0
        obs += d1 - e1
        var += v1

    return obs / np.sqrt(max(var, 1e-8))


def calibrate_fold(
    fold: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    """Load fold predictions and compute calibration parameters."""

    pred_csv = Path(args.results_dir) / f"fold{fold}" / "patient_predictions.csv"
    if not pred_csv.exists():
        logger.error(f"Predictions not found: {pred_csv}")
        logger.error("Run `python -m src.evaluate --all_folds` first.")
        return {}

    df = pd.read_csv(pred_csv)
    logger.info(f"\nFold {fold}: {len(df)} patients")

    risk = df["risk_score"].values
    time = df["os_time_days"].values
    event = df["os_event"].values

    # Population stats
    median_risk = float(np.median(risk))
    mean_risk = float(np.mean(risk))
    std_risk = float(np.std(risk))

    # Platt scaling
    a, b = platt_scale(risk, event, time)
    logger.info(f"  Platt scaling: a={a:.4f}, b={b:.4f}")

    # Optimal cutoff
    cutoff = find_optimal_cutoff(risk, time, event)

    # 5-year mortality rate in high vs low group
    high = risk >= cutoff
    died_5y = (event == 1) & (time <= 365 * 5)
    high_5y = died_5y[high].mean() if high.sum() > 0 else 0
    low_5y = died_5y[~high].mean() if (~high).sum() > 0 else 0
    logger.info(f"  5-year mortality: high={high_5y:.1%}, low={low_5y:.1%}")

    params = {
        "fold": fold,
        "median_risk": median_risk,
        "mean_risk": mean_risk,
        "std_risk": std_risk,
        "platt_a": a,
        "platt_b": b,
        "optimal_cutoff": cutoff,
        "high_risk_5yr_mortality": float(high_5y),
        "low_risk_5yr_mortality": float(low_5y),
    }

    # Before/after calibration plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fold_dir = output_dir / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # Raw risk histogram
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(
            risk[event == 0], bins=30, alpha=0.7, label="Censored", color="#3498db"
        )
        axes[0].hist(
            risk[event == 1], bins=30, alpha=0.7, label="Deceased", color="#e74c3c"
        )
        axes[0].axvline(
            cutoff, color="black", linestyle="--", label=f"Cutoff={cutoff:.3f}"
        )
        axes[0].set_xlabel("Risk score")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Risk Score Distribution")
        axes[0].legend()

        # Calibrated probability
        calib_probs = torch.sigmoid(torch.tensor(a * risk + b)).numpy()
        axes[1].hist(
            calib_probs[event == 0],
            bins=30,
            alpha=0.7,
            label="Censored",
            color="#3498db",
        )
        axes[1].hist(
            calib_probs[event == 1],
            bins=30,
            alpha=0.7,
            label="Deceased",
            color="#e74c3c",
        )
        axes[1].set_xlabel("Calibrated 5-year mortality probability")
        axes[1].set_title("Calibrated Probability Distribution")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(fold_dir / "calibration_distribution.png", dpi=150)
        plt.close(fig)
        logger.info(
            f"  Saved calibration distribution → {fold_dir}/calibration_distribution.png"
        )
    except Exception as e:
        logger.warning(f"Calibration plot failed: {e}")

    return params


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    output_dir = Path(args.results_dir)
    ckpt_dir = Path(args.ckpt_dir)
    folds = list(range(args.n_folds)) if args.all_folds else [args.fold]

    all_params = []
    for fold in folds:
        params = calibrate_fold(fold, args, output_dir)
        if params:
            all_params.append(params)

    if not all_params:
        return

    # Save per-fold params
    cal_path = ckpt_dir / "calibration.json"
    with open(cal_path, "w") as f:
        json.dump(all_params, f, indent=2)
    logger.info(f"\nSaved calibration params → {cal_path}")

    # Ensemble: average Platt params across folds
    if len(all_params) > 1:
        ensemble = {
            "type": "ensemble_mean",
            "n_folds": len(all_params),
            "median_risk": float(np.mean([p["median_risk"] for p in all_params])),
            "platt_a": float(np.mean([p["platt_a"] for p in all_params])),
            "platt_b": float(np.mean([p["platt_b"] for p in all_params])),
            "optimal_cutoff": float(np.mean([p["optimal_cutoff"] for p in all_params])),
        }
        ensemble_path = ckpt_dir / "calibration_ensemble.json"
        with open(ensemble_path, "w") as f:
            json.dump(ensemble, f, indent=2)
        logger.info(f"Saved ensemble calibration → {ensemble_path}")
        logger.info(
            f"\nEnsemble: cutoff={ensemble['optimal_cutoff']:.4f} "
            f"platt_a={ensemble['platt_a']:.4f} "
            f"platt_b={ensemble['platt_b']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate OmicPath risk scores")
    parser.add_argument("--results_dir", default=RESULTS_DIR)
    parser.add_argument("--ckpt_dir", default=CKPT_DIR)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--all_folds", action="store_true")
    main(parser.parse_args())
