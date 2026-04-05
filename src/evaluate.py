"""
src/evaluate.py
────────────────
Full post-training evaluation. Loads a trained checkpoint and runs:

    1. Per-fold metrics  — C-index, AUROC, F1
    2. Kaplan-Meier plot — high vs low risk groups
    3. Confusion matrix  — PAM50 subtype classification
    4. ROC curve         — TP53 mutation detection
    5. Risk score distribution — per PAM50 subtype
    6. Calibration plot  — predicted risk vs observed survival
    7. Patient-level CSV — risk scores + predictions for every val patient
    8. WandB logging     — all plots + tables (optional)

USAGE:
    # Evaluate best checkpoint for fold 0:
    python -m src.evaluate --fold 0 --config config/config.yaml

    # Evaluate all folds and aggregate:
    python -m src.evaluate --all_folds --config config/config.yaml --wandb

    # Save outputs to custom dir:
    python -m src.evaluate --fold 0 --config config/config.yaml --output_dir results/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import wandb

from .dataset import make_dataloaders
from .losses import MultiTaskLoss
from .models import OmicPath
from .validator import validate

logger = logging.getLogger(__name__)

CKPT_DIR = "checkpoints"
CONFIG_PATH = "config/config.yaml"
OUTPUT_DIR = "results"
SURVIVAL_CSV = "data/rna/survival.csv"
PATHWAY_CSV = "data/rna/processed/pathway_activity.csv"
WSI_DIR = "data/wsi_features"

PAM50_NAMES = ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Plot helpers ──────────────────────────────────────────────────────────────


def plot_kaplan_meier(
    risk, time, event, output_path: Path, title: str = "Kaplan-Meier"
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    risk = np.array(risk)
    time = np.array(time)
    event = np.array(event)
    median = np.median(risk)

    def km_curve(t, e):
        order = np.argsort(t)
        t, e = t[order], e[order]
        surv = [1.0]
        times = [0.0]
        at_risk = len(t)
        for i in range(len(t)):
            if e[i] == 1:
                surv.append(surv[-1] * (1 - 1 / at_risk))
                times.append(t[i])
            at_risk -= 1
        return np.array(times), np.array(surv)

    high = risk >= median
    low = ~high

    fig, ax = plt.subplots(figsize=(8, 6))
    for mask, label, color in [
        (high, "High risk", "#e74c3c"),
        (low, "Low risk", "#2ecc71"),
    ]:
        if mask.sum() > 0:
            t_km, s_km = km_curve(time[mask], event[mask])
            ax.step(
                t_km / 365,
                s_km,
                where="post",
                label=f"{label} (n={mask.sum()})",
                color=color,
                linewidth=2.5,
            )

    # Log-rank p-value
    try:
        from lifelines.statistics import logrank_test

        result = logrank_test(time[high], time[low], event[high], event[low])
        pval = result.p_value
        ax.text(
            0.98,
            0.98,
            f"Log-rank p={pval:.3e}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )
    except ImportError:
        pass

    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Survival probability", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"  Saved KM plot → {output_path}")
    return fig


def plot_confusion_matrix(pam50_logits, pam50_labels, output_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = pam50_labels >= 0
    preds = pam50_logits[mask].argmax(dim=1).numpy()
    truth = pam50_labels[mask].numpy()
    n = len(PAM50_NAMES)

    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(truth, preds):
        cm[t, p] += 1

    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{cm[i,j]}\n({cm_norm[i,j]:.0%})",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if cm_norm[i, j] > 0.5 else "black",
            )

    ax.set_xticks(range(n))
    ax.set_xticklabels(PAM50_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(PAM50_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("PAM50 Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"  Saved confusion matrix → {output_path}")
    return fig


def plot_roc_curve(tp53_logits, tp53_labels, output_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = tp53_labels >= 0
    scores = torch.softmax(tp53_logits[mask], dim=-1)[:, 1].numpy()
    labels = tp53_labels[mask].numpy()

    thresholds = np.linspace(0, 1, 200)
    fprs, tprs = [], []
    for thr in thresholds:
        preds = (scores >= thr).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        fprs.append(fp / max(fp + tn, 1))
        tprs.append(tp / max(tp + fn, 1))

    fprs = np.array(fprs[::-1])
    tprs = np.array(tprs[::-1])
    auc = np.trapezoid(tprs, fprs)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fprs, tprs, color="#3498db", linewidth=2.5, label=f"TP53 (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — TP53 Mutation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"  Saved ROC curve → {output_path}")
    return fig


def plot_risk_by_subtype(risk_scores, pam50_labels, output_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    risk = risk_scores.squeeze().numpy()
    labels = pam50_labels.numpy()
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6", "#f39c12"]

    fig, ax = plt.subplots(figsize=(9, 5))
    data, names_present = [], []
    for i, name in enumerate(PAM50_NAMES):
        vals = risk[labels == i]
        if len(vals) > 0:
            data.append(vals)
            names_present.append(name)

    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticklabels(names_present, rotation=20, ha="right")
    ax.set_ylabel("Predicted risk score")
    ax.set_title("Risk Score Distribution by PAM50 Subtype")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"  Saved risk-by-subtype → {output_path}")
    return fig


def plot_calibration(
    risk_scores, os_time, os_event, output_path: Path, n_bins: int = 5
):
    """
    Calibration plot: split patients into n_bins risk groups,
    plot predicted mean risk vs observed 5-year mortality rate.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    risk = risk_scores.squeeze().numpy()
    time = os_time.numpy()
    event = os_event.numpy()
    cutoff = 365 * 5  # 5-year

    bins = np.array_split(np.argsort(risk), n_bins)
    mean_risks = []
    obs_rates = []

    for idx in bins:
        mean_risks.append(risk[idx].mean())
        # Observed mortality within 5 years
        died_5yr = ((event[idx] == 1) & (time[idx] <= cutoff)).sum()
        obs_rates.append(died_5yr / max(len(idx), 1))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(mean_risks, obs_rates, s=100, color="#e74c3c", zorder=5)
    ax.plot(mean_risks, obs_rates, color="#e74c3c", alpha=0.5)

    # Perfect calibration line
    lo, hi = min(mean_risks), max(mean_risks)
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.4, label="Perfect calibration")

    ax.set_xlabel("Mean predicted risk score")
    ax.set_ylabel("Observed 5-year mortality rate")
    ax.set_title("Risk Calibration (5-year)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"  Saved calibration plot → {output_path}")
    return fig


# ── Main evaluation ───────────────────────────────────────────────────────────


def evaluate_fold(
    fold: int,
    cfg: dict,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    run: object = None,
) -> dict:
    fold_dir = output_dir / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"EVALUATING FOLD {fold}")
    logger.info(f"{'='*60}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    ckpt_path = Path(args.ckpt_dir) / f"best_fold{fold}.pt"
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        return {}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    logger.info(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = OmicPath.from_config(cfg["model"]).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state"].items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    # ── Data ──────────────────────────────────────────────────────────────────
    _, val_loader = make_dataloaders(
        survival_csv=args.survival_csv,
        pathway_csv=args.pathway_csv,
        wsi_dir=args.wsi_dir,
        fold=fold,
        n_folds=args.n_folds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_patches=cfg["data"]["max_patches"],
    )

    criterion = MultiTaskLoss(
        survival_weight=cfg["training"]["loss_weights"]["survival"],
        pam50_weight=cfg["training"]["loss_weights"]["pam50"],
        tp53_weight=cfg["training"]["loss_weights"]["tp53"],
    )

    # ── Run validation ─────────────────────────────────────────────────────────
    logger.info("Running inference on val set ...")
    results = validate(model, val_loader, criterion, device, desc="  eval ")

    risk = results["_risk_scores"]
    time = results["_os_time"]
    event = results["_os_event"]
    p_logit = results["_pam50_logits"]
    t_logit = results["_tp53_logits"]
    p_label = results["_pam50_labels"]
    t_label = results["_tp53_labels"]
    pids = results["_patient_ids"]

    # Print metrics
    logger.info("\n  Metrics:")
    logger.info(f"    C-index      : {results['survival/c_index']:.4f}")
    logger.info(f"    PAM50 acc    : {results.get('pam50/accuracy', 0):.4f}")
    logger.info(f"    PAM50 F1     : {results.get('pam50/macro_f1', 0):.4f}")
    logger.info(f"    TP53 AUROC   : {results.get('tp53/auroc', 0):.4f}")

    # ── 1. Kaplan-Meier ────────────────────────────────────────────────────────
    plot_kaplan_meier(
        risk.squeeze().numpy(),
        time.numpy(),
        event.numpy(),
        fold_dir / "kaplan_meier.png",
        title=f"Kaplan-Meier — Fold {fold} (C-index={results['survival/c_index']:.3f})",
    )

    # ── 2. Confusion matrix ────────────────────────────────────────────────────
    plot_confusion_matrix(p_logit, p_label, fold_dir / "confusion_matrix.png")

    # ── 3. ROC curve ──────────────────────────────────────────────────────────
    plot_roc_curve(t_logit, t_label, fold_dir / "roc_tp53.png")

    # ── 4. Risk by subtype ─────────────────────────────────────────────────────
    plot_risk_by_subtype(risk, p_label, fold_dir / "risk_by_subtype.png")

    # ── 5. Calibration ────────────────────────────────────────────────────────
    plot_calibration(risk, time, event, fold_dir / "calibration.png")

    # ── 6. Patient-level CSV ──────────────────────────────────────────────────
    pam50_preds = p_logit.argmax(dim=1).numpy()
    tp53_preds = torch.softmax(t_logit, dim=-1)[:, 1].numpy()
    pam50_names = [
        PAM50_NAMES[i] if p_label[j] >= 0 else "Unknown"
        for j, i in enumerate(p_label.numpy())
    ]
    pam50_pred_names = [PAM50_NAMES[i] for i in pam50_preds]

    patient_df = pd.DataFrame(
        {
            "patient_id": pids,
            "risk_score": risk.squeeze().numpy(),
            "risk_group": [
                "High" if r >= np.median(risk.numpy()) else "Low"
                for r in risk.squeeze().numpy()
            ],
            "os_time_days": time.numpy(),
            "os_event": event.numpy().astype(int),
            "pam50_true": pam50_names,
            "pam50_pred": pam50_pred_names,
            "tp53_prob": tp53_preds,
            "tp53_pred": (tp53_preds >= 0.5).astype(int),
            "tp53_true": t_label.numpy(),
        }
    )
    csv_path = fold_dir / "patient_predictions.csv"
    patient_df.to_csv(csv_path, index=False)
    logger.info(f"  Saved patient predictions → {csv_path}")

    # ── 7. WandB logging ──────────────────────────────────────────────────────
    if run is not None:
        import matplotlib.pyplot as plt

        wandb.log(
            {
                f"eval_fold{fold}/c_index": results["survival/c_index"],
                f"eval_fold{fold}/pam50_acc": results.get("pam50/accuracy", 0),
                f"eval_fold{fold}/pam50_f1": results.get("pam50/macro_f1", 0),
                f"eval_fold{fold}/tp53_auroc": results.get("tp53/auroc", 0),
                f"eval_fold{fold}/kaplan_meier": wandb.Image(
                    str(fold_dir / "kaplan_meier.png")
                ),
                f"eval_fold{fold}/confusion_mat": wandb.Image(
                    str(fold_dir / "confusion_matrix.png")
                ),
                f"eval_fold{fold}/roc_tp53": wandb.Image(
                    str(fold_dir / "roc_tp53.png")
                ),
                f"eval_fold{fold}/risk_subtype": wandb.Image(
                    str(fold_dir / "risk_by_subtype.png")
                ),
                f"eval_fold{fold}/calibration": wandb.Image(
                    str(fold_dir / "calibration.png")
                ),
                f"eval_fold{fold}/predictions": wandb.Table(dataframe=patient_df),
            }
        )

    clean = {k: v for k, v in results.items() if not k.startswith("_")}
    return clean


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run = None
    if args.wandb:
        run = wandb.init(
            project=args.wandb_project, name="evaluation", group=args.wandb_group
        )

    folds = list(range(args.n_folds)) if args.all_folds else [args.fold]
    all_metrics = []

    for fold in folds:
        metrics = evaluate_fold(fold, cfg, args, device, output_dir, run)
        all_metrics.append(metrics)

    # ── Aggregate across folds ────────────────────────────────────────────────
    if len(all_metrics) > 1:
        c_indices = [m.get("survival/c_index", 0) for m in all_metrics]
        pam50_accs = [m.get("pam50/accuracy", 0) for m in all_metrics]
        tp53_aucs = [m.get("tp53/auroc", 0) for m in all_metrics]

        logger.info(f"\n{'='*60}")
        logger.info(f"AGGREGATE RESULTS ({len(folds)}-FOLD)")
        logger.info(f"  C-index  : {np.mean(c_indices):.4f} ± {np.std(c_indices):.4f}")
        logger.info(
            f"  PAM50-acc: {np.mean(pam50_accs):.4f} ± {np.std(pam50_accs):.4f}"
        )
        logger.info(f"  TP53-AUC : {np.mean(tp53_aucs):.4f} ± {np.std(tp53_aucs):.4f}")
        logger.info(f"{'='*60}")

        summary = pd.DataFrame(
            {
                "fold": folds,
                "c_index": c_indices,
                "pam50_acc": pam50_accs,
                "tp53_auc": tp53_aucs,
            }
        )
        summary.loc["mean"] = summary.mean()
        summary.loc["std"] = summary.std()
        summary_path = output_dir / "cv_summary.csv"
        summary.to_csv(summary_path)
        logger.info(f"Saved CV summary → {summary_path}")

        if run is not None:
            wandb.summary.update(
                {
                    "mean_c_index": float(np.mean(c_indices)),
                    "std_c_index": float(np.std(c_indices)),
                    "mean_pam50_acc": float(np.mean(pam50_accs)),
                    "mean_tp53_auc": float(np.mean(tp53_aucs)),
                }
            )

    if run is not None:
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OmicPath checkpoints")

    parser.add_argument("--survival_csv", default=SURVIVAL_CSV)
    parser.add_argument("--pathway_csv", default=PATHWAY_CSV)
    parser.add_argument("--wsi_dir", default=WSI_DIR)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--ckpt_dir", default=CKPT_DIR)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--all_folds", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", default="omicpath")
    parser.add_argument("--wandb_group", default="brca-cv")

    main(parser.parse_args())
