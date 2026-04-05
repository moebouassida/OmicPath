"""
src/train.py
─────────────
Training loop for OmicPath. Validation is handled by src/validator.py.
Full post-training analysis is in src/evaluate.py.

USAGE:
    # Smoke test (2 epochs, fold 0):
    python -m src.train --fold 0 --epochs 2 --accumulation_steps 16 --config config/config.yaml

    # Full local run with WandB:
    python -m src.train --fold 0 --epochs 50 --accumulation_steps 16 --config config/config.yaml --wandb

    # Resume after crash:
    python -m src.train --fold 0 --epochs 50 --accumulation_steps 16 --config config/config.yaml --wandb --resume

    # Full 5-fold CV (Kaggle T4):
    python -m src.train --all_folds --epochs 50 --accumulation_steps 16 --config config/config.yaml --wandb --compile
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
import wandb
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from .dataset import make_dataloaders
from .losses import MultiTaskLoss
from .models import OmicPath
from .validator import validate

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed fixed: {seed}")


SURVIVAL_CSV = "data/rna/survival.csv"
PATHWAY_CSV = "data/rna/processed/pathway_activity.csv"
WSI_DIR = "data/wsi_features"
CONFIG_PATH = "config/config/config.yaml"
CKPT_DIR = "checkpoints"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_scheduler(
    optimizer, warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.01
):
    """Linear warmup then cosine annealing."""

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: OmicPath,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: MultiTaskLoss,
    scaler: GradScaler,
    device: torch.device,
    accum_steps: int,
) -> dict[str, float]:
    """
    One full pass over training set.
    Accumulates accum_steps patients before computing Cox loss + stepping.
    """
    model.train()
    optimizer.zero_grad()

    total_losses = {"total": 0.0, "survival": 0.0, "pam50": 0.0, "tp53": 0.0}
    total_grad_norm = 0.0
    n_windows = 0

    window_risk = []
    window_time = []
    window_event = []
    window_pam50 = []
    window_tp53 = []
    window_pam50_logits = []
    window_tp53_logits = []

    for step, batch in enumerate(tqdm(loader, desc="  train", leave=False)):
        wsi = batch["wsi_features"].to(device)
        mask = batch["wsi_mask"].to(device)
        rna = batch["rna_features"].to(device)

        with autocast("cuda"):
            out = model(wsi, rna, mask)

        # Accumulate on CPU to save VRAM
        window_risk.append(out.survival_risk.cpu())
        window_pam50_logits.append(out.pam50_logits.cpu())
        window_tp53_logits.append(out.tp53_logits.cpu())
        window_time.append(batch["os_time"])
        window_event.append(batch["os_event"])
        window_pam50.append(batch["pam50_label"])
        window_tp53.append(batch["tp53_label"])

        is_last = (step + 1) == len(loader)
        is_full = len(window_risk) == accum_steps

        if is_full or is_last:
            with autocast("cuda"):
                losses = criterion(
                    torch.cat(window_risk).to(device),
                    torch.cat(window_pam50_logits).to(device),
                    torch.cat(window_tp53_logits).to(device),
                    torch.cat(window_time).to(device),
                    torch.cat(window_event).to(device),
                    torch.cat(window_pam50).to(device),
                    torch.cat(window_tp53).to(device),
                )

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            total_grad_norm += grad_norm.item()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            for k in total_losses:
                total_losses[k] += losses[k].item()
            n_windows += 1

            window_risk.clear()
            window_time.clear()
            window_event.clear()
            window_pam50.clear()
            window_tp53.clear()
            window_pam50_logits.clear()
            window_tp53_logits.clear()

    result = {k: v / max(n_windows, 1) for k, v in total_losses.items()}
    result["grad_norm"] = total_grad_norm / max(n_windows, 1)
    return result


def train_fold(
    fold: int,
    cfg: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    logger.info(f"\n{'='*60}")
    logger.info(f"FOLD {fold + 1} / {args.n_folds}")
    logger.info(f"{'='*60}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = make_dataloaders(
        survival_csv=args.survival_csv,
        pathway_csv=args.pathway_csv,
        wsi_dir=args.wsi_dir,
        fold=fold,
        n_folds=args.n_folds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_patches=cfg["data"]["max_patches"],
        accum_steps=args.accumulation_steps,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = OmicPath.from_config(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    if args.compile:
        try:
            model = torch.compile(model)
            logger.info("torch.compile ✓")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}")

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = get_scheduler(optimizer, args.warmup_epochs, args.epochs)
    criterion = MultiTaskLoss(
        survival_weight=cfg["training"]["loss_weights"]["survival"],
        pam50_weight=cfg["training"]["loss_weights"]["pam50"],
        tp53_weight=cfg["training"]["loss_weights"]["tp53"],
    )
    scaler = GradScaler("cuda", enabled=cfg["training"]["mixed_precision"])

    # ── Checkpointing ─────────────────────────────────────────────────────────
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"best_fold{fold}.pt"
    latest_ckpt = ckpt_dir / f"latest_fold{fold}.pt"

    best_cindex = 0.0
    patience_left = args.patience
    best_metrics = {}
    start_epoch = 1

    # ── Resume ────────────────────────────────────────────────────────────────
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device)
        state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state"].items()}
        model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_cindex = ckpt["best_cindex"]
        patience_left = ckpt["patience_left"]
        logger.info(
            f"Resumed from epoch {ckpt['epoch']} (best C-index={best_cindex:.4f})"
        )

    # ── WandB ─────────────────────────────────────────────────────────────────
    run = None
    if args.wandb:
        run = wandb.init(
            project=args.wandb_project,
            name=f"fold{fold}",
            group=args.wandb_group,
            resume="allow" if args.resume else None,
            config={
                "fold": fold,
                "n_folds": args.n_folds,
                "epochs": args.epochs,
                "warmup_epochs": args.warmup_epochs,
                "batch_size": args.batch_size,
                "accumulation_steps": args.accumulation_steps,
                "max_patches": cfg["data"]["max_patches"],
                "lr": cfg["training"]["lr"],
                "weight_decay": cfg["training"]["weight_decay"],
                "loss_weights": cfg["training"]["loss_weights"],
                "n_params": n_params,
                "compile": args.compile,
            },
            reinit=True,
        )
        wandb.watch(model, log="gradients", log_freq=50)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        lr = scheduler.get_last_lr()[0]
        logger.info(f"\nEpoch {epoch}/{args.epochs}  lr={lr:.2e}")

        train_losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            args.accumulation_steps,
        )
        val_results = validate(model, val_loader, criterion, device)
        scheduler.step()

        c_index = val_results["survival/c_index"]
        pam50_acc = val_results.get("pam50/accuracy", 0)
        pam50_f1 = val_results.get("pam50/macro_f1", 0)
        tp53_auc = val_results.get("tp53/auroc", 0)
        grad_norm = train_losses.pop("grad_norm", 0.0)
        gpu_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0

        logger.info(
            f"  train: loss={train_losses['total']:.4f} "
            f"surv={train_losses['survival']:.3f} "
            f"pam50={train_losses['pam50']:.3f} "
            f"tp53={train_losses['tp53']:.3f} "
            f"grad={grad_norm:.3f}"
        )
        logger.info(
            f"  val:   loss={val_results['loss']:.4f} "
            f"C-index={c_index:.4f} "
            f"PAM50-acc={pam50_acc:.3f} "
            f"TP53-AUC={tp53_auc:.3f} "
            f"GPU={gpu_mb:.0f}MB"
        )

        # ── WandB logging ──────────────────────────────────────────────────────
        if run is not None:
            log_dict = {
                "epoch": epoch,
                "lr": lr,
                "train/loss": train_losses["total"],
                "train/survival": train_losses["survival"],
                "train/pam50": train_losses["pam50"],
                "train/tp53": train_losses["tp53"],
                "train/grad_norm": grad_norm,
                "val/loss": val_results["loss"],
                "val/c_index": c_index,
                "val/pam50_acc": pam50_acc,
                "val/pam50_f1": pam50_f1,
                "val/tp53_auroc": tp53_auc,
                "gpu/memory_mb": gpu_mb,
                "patience_left": patience_left,
                **{
                    f"val/{k.replace('/', '_')}": v
                    for k, v in val_results.items()
                    if k.startswith("pam50/f1_")
                },
            }
            wandb.log(log_dict, step=epoch)

        # ── Save latest (resume support) ───────────────────────────────────────
        clean = {k: v for k, v in val_results.items() if not k.startswith("_")}
        torch.save(
            {
                "epoch": epoch,
                "fold": fold,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "val_metrics": clean,
                "best_cindex": best_cindex,
                "patience_left": patience_left,
                "cfg": cfg,
            },
            latest_ckpt,
        )

        # ── Save best ──────────────────────────────────────────────────────────
        if c_index > best_cindex:
            best_cindex = c_index
            best_metrics = clean
            patience_left = args.patience
            torch.save(
                {
                    "epoch": epoch,
                    "fold": fold,
                    "model_state": model.state_dict(),
                    "val_metrics": clean,
                    "cfg": cfg,
                },
                best_ckpt,
            )
            logger.info(f"  ✓ New best C-index: {best_cindex:.4f} → {best_ckpt}")
            if run is not None:
                wandb.summary.update(
                    {
                        "best_c_index": best_cindex,
                        "best_epoch": epoch,
                        "best_pam50_acc": pam50_acc,
                        "best_tp53_auroc": tp53_auc,
                    }
                )
        else:
            patience_left -= 1
            logger.info(f"  No improvement. Patience: {patience_left}/{args.patience}")
            if patience_left == 0:
                logger.info("  Early stopping.")
                break

    logger.info(f"\nFold {fold} best C-index: {best_cindex:.4f}")

    if run is not None:
        artifact = wandb.Artifact(
            f"omicpath-fold{fold}",
            type="model",
            description=f"C-index={best_cindex:.4f}",
        )
        artifact.add_file(str(best_ckpt))
        run.log_artifact(artifact)
        run.finish()

    return best_metrics


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    set_seed(args.seed)
    set_seed(args.seed)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU:  {torch.cuda.get_device_name(0)}")
        logger.info(
            f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )

    cfg = load_config(args.config)
    if args.max_patches is not None:
        cfg["data"]["max_patches"] = args.max_patches
        logger.info(f"max_patches overridden to {args.max_patches}")
    folds = list(range(args.n_folds)) if args.all_folds else [args.fold]
    all_metrics = []

    for fold in folds:
        metrics = train_fold(fold, cfg, args, device)
        all_metrics.append(metrics)

    if len(all_metrics) > 1:
        c_indices = [m.get("survival/c_index", 0) for m in all_metrics]
        pam50_accs = [m.get("pam50/accuracy", 0) for m in all_metrics]
        tp53_aucs = [m.get("tp53/auroc", 0) for m in all_metrics]
        logger.info(f"\n{'='*60}")
        logger.info("5-FOLD CV RESULTS")
        logger.info(f"  C-index  : {np.mean(c_indices):.4f} ± {np.std(c_indices):.4f}")
        logger.info(
            f"  PAM50-acc: {np.mean(pam50_accs):.4f} ± {np.std(pam50_accs):.4f}"
        )
        logger.info(f"  TP53-AUC : {np.mean(tp53_aucs):.4f} ± {np.std(tp53_aucs):.4f}")
        logger.info(f"{'='*60}")

        if args.wandb:
            summary_run = wandb.init(
                project=args.wandb_project, name="cv_summary", group=args.wandb_group
            )
            for i, (c, p, t) in enumerate(zip(c_indices, pam50_accs, tp53_aucs)):
                wandb.log({"fold": i, "c_index": c, "pam50_acc": p, "tp53_auc": t})
            wandb.summary.update(
                {
                    "mean_c_index": float(np.mean(c_indices)),
                    "std_c_index": float(np.std(c_indices)),
                    "mean_pam50_acc": float(np.mean(pam50_accs)),
                    "mean_tp53_auc": float(np.mean(tp53_aucs)),
                }
            )
            summary_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train OmicPath")

    parser.add_argument("--survival_csv", default=SURVIVAL_CSV)
    parser.add_argument("--pathway_csv", default=PATHWAY_CSV)
    parser.add_argument("--wsi_dir", default=WSI_DIR)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--ckpt_dir", default=CKPT_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accumulation_steps", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--all_folds", action="store_true")
    parser.add_argument(
        "--max_patches",
        type=int,
        default=None,
        help="Override config max_patches (2048 local, 4096 Kaggle)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb_project", default="omicpath")
    parser.add_argument("--wandb_group", default="brca-cv")

    main(parser.parse_args())
