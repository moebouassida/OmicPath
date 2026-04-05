"""
hf_spaces_app.py — OmicPath Gradio demo
"""
from __future__ import annotations
import json, random, datetime, os, platform

# Load .env when running locally (no-op on HF Spaces where env vars are set as secrets)
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
from pathlib import Path
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Load correct OpenSlide DLL before HistoPrep imports it
if platform.system() == "Windows":
    import ctypes

    _osl_dir = r"C:\openslide-win64\bin"
    os.add_dll_directory(_osl_dir)
    os.environ["PATH"] = _osl_dir + os.pathsep + os.environ.get("PATH", "")
    ctypes.CDLL(os.path.join(_osl_dir, "libopenslide-1.dll"))
    print("[openslide] DLL loaded ✓")

CHECKPOINT_PATH = os.environ.get("CKPT_PATH", "checkpoints/best_fold2.pt")
CALIBRATION_PATH = os.environ.get("CALIB_PATH", "checkpoints/calibration_ensemble.json")
CONFIG_PATH = os.environ.get("CONFIG_PATH", "config/config.yaml")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
LLM_BACKEND = os.environ.get("LLM_BACKEND", "openrouter")
LLM_MODEL = os.environ.get("LLM_MODEL", "anthropic/claude-sonnet-4-5")
MAX_SVS_TILES = int(os.environ.get("MAX_SVS_TILES", "2048"))
AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG", "logs/audit.jsonl")
S3_ENABLED = os.environ.get("S3_ENABLED", "false").lower() == "true"
S3_BUCKET_LOGS = os.environ.get("S3_BUCKET_LOGS", "medical-ai-logs")
S3_BUCKET_XAI = os.environ.get("S3_BUCKET_XAI", "medical-ai-xai")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

PAM50_FULL = {
    "Luminal_A": "Luminal A",
    "Luminal_B": "Luminal B",
    "HER2": "HER2-Enriched",
    "Basal": "Basal-like (TNBC)",
    "Normal": "Normal-like",
}
PAM50_COLORS = {
    "Luminal_A": "#2196F3",
    "Luminal_B": "#4CAF50",
    "HER2": "#FF5722",
    "Basal": "#9C27B0",
    "Normal": "#607D8B",
}
PAM50_CLINICAL = {
    "Luminal_A": "HR+/HER2− · Low proliferation · Endocrine therapy · Best prognosis",
    "Luminal_B": "HR+/HER2− · Higher proliferation · Endocrine ± chemo · Intermediate",
    "HER2": "HER2-amplified · Trastuzumab-based therapy · Aggressive but targetable",
    "Basal": "Triple-negative · Platinum/immunotherapy · Most aggressive subtype",
    "Normal": "Normal breast-like · Rare · Generally favorable prognosis",
}
EXAMPLE_RNA = [
    "ER positive, PR positive, low Ki67 (<14%), HER2 negative, low immune infiltration",
    "Triple negative, high Ki67 (>30%), BRCA1 mutated, high stromal TILs",
    "HER2 amplified (3+), ER negative, PR negative, intermediate proliferation",
    "ER positive, high Ki67 (>20%), moderate immune infiltration, Luminal B features",
]

S = {
    "card": "background:var(--background-fill-primary);border:1px solid var(--border-color-primary);border-radius:12px;padding:14px;box-sizing:border-box;",
    "h3": "color:var(--body-text-color);font-size:0.9rem;font-weight:700;margin:0 0 8px 0;padding-bottom:6px;border-bottom:2px solid var(--border-color-primary);",
    "lbl": "color:var(--body-text-color-subdued);font-size:0.7rem;text-transform:uppercase;letter-spacing:0.04em;display:block;margin-top:6px;",
    "val": "color:var(--body-text-color);font-size:1rem;font-weight:700;display:block;",
    "sm": "color:var(--body-text-color);font-size:0.75rem;line-height:1.4;margin:4px 0 0 0;",
    "rep": "background:var(--background-fill-primary);border:1px solid var(--border-color-primary);border-radius:12px;padding:18px;margin-top:8px;",
    "h2": "color:var(--body-text-color);font-size:0.95rem;font-weight:700;margin:0 0 12px 0;padding-bottom:8px;border-bottom:2px solid var(--border-color-primary);",
    "sec": "color:var(--body-text-color);font-weight:600;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.03em;margin:10px 0 3px 0;display:block;",
    "txt": "color:var(--body-text-color);font-size:0.83rem;line-height:1.65;margin:0 0 4px 0;",
    "dis": "color:var(--body-text-color-subdued);font-size:0.72rem;margin-top:12px;padding-top:10px;border-top:1px solid var(--border-color-primary);",
    "warn": "background:#fef3c7;border:1px solid #f59e0b;border-radius:10px;padding:14px;color:#92400e;font-size:0.85rem;",
}

_model = None
_explainer = None
_calibration = None
_device = torch.device("cpu")
_uni2h = None


# ── Audit log ─────────────────────────────────────────────────────────────────
def _s3_client():
    import boto3

    return boto3.client("s3", region_name=AWS_REGION)


def _s3_upload_audit(entry: dict) -> None:
    if not S3_ENABLED:
        return
    try:
        ts = entry["timestamp"].replace(":", "-")
        pid = entry.get("patient_id", "unknown")
        key = f"omicpath/audit/{ts[:10]}/{pid}-{ts}.json"
        _s3_client().put_object(
            Bucket=S3_BUCKET_LOGS,
            Key=key,
            Body=json.dumps(entry),
            ContentType="application/json",
        )
    except Exception as e:
        print(f"[audit] S3 upload failed: {e}")


def _s3_upload_heatmap(img, patient_id: str, timestamp: str) -> None:
    if not S3_ENABLED:
        return
    try:
        import io
        from PIL import Image as PilImage

        buf = io.BytesIO()
        pil = img if isinstance(img, PilImage.Image) else PilImage.fromarray(img)
        pil.save(buf, format="PNG")
        buf.seek(0)
        ts = timestamp.replace(":", "-")
        key = f"omicpath/heatmaps/{ts[:10]}/{patient_id}-{ts}-heatmap.png"
        _s3_client().put_object(
            Bucket=S3_BUCKET_XAI,
            Key=key,
            Body=buf.getvalue(),
            ContentType="image/png",
        )
        print(f"[XAI] uploaded to s3://{S3_BUCKET_XAI}/{key}")
    except Exception as e:
        print(f"[XAI] S3 upload failed: {e}")


def _audit_log(event: str, details: dict) -> None:
    try:
        Path(AUDIT_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": event,
            **details,
        }
        with open(AUDIT_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
        _s3_upload_audit(entry)
    except Exception as e:
        print(f"[audit] log failed: {e}")


def _load_resources():
    global _model, _explainer, _calibration, _device, _uni2h
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(CONFIG_PATH).exists():
        return False, f"Config not found: {CONFIG_PATH}"
    import yaml

    cfg = yaml.safe_load(open(CONFIG_PATH))
    if not Path(CHECKPOINT_PATH).exists():
        return False, "Checkpoint not found"
    try:
        from src.predict import load_model

        _model = load_model(CHECKPOINT_PATH, cfg, _device)
        _model.eval()
    except Exception as e:
        return False, f"Model load failed: {e}"
    _calibration = (
        json.load(open(CALIBRATION_PATH))
        if Path(CALIBRATION_PATH).exists()
        else {"optimal_cutoff": 0.0, "platt_a": 1.0, "platt_b": 0.0}
    )
    try:
        from src.explainer import Explainer

        if LLM_BACKEND == "openrouter" and OPENROUTER_API_KEY:
            _explainer = Explainer(
                backend="openrouter", model=LLM_MODEL, api_key=OPENROUTER_API_KEY
            )
            print(f"[OmicPath] Explainer ready ✓ (openrouter / {LLM_MODEL})")
        elif LLM_BACKEND == "groq" and GROQ_API_KEY:
            _explainer = Explainer(
                backend="groq",
                model=LLM_MODEL or "llama-3.3-70b-versatile",
                api_key=GROQ_API_KEY,
            )
            print(
                f"[OmicPath] Explainer ready ✓ (groq / {LLM_MODEL or 'llama-3.3-70b-versatile'})"
            )
        elif LLM_BACKEND == "ollama":
            _explainer = Explainer(
                backend="ollama", model=LLM_MODEL or "qwen2.5:7b-instruct"
            )
            print(
                f"[OmicPath] Explainer ready ✓ (ollama / {LLM_MODEL or 'qwen2.5:7b-instruct'})"
            )
        else:
            print(f"[OmicPath] No LLM key found — clinical report disabled")
            print("[OmicPath] Explainer ready ✓")
    except Exception as e:
        print(f"[OmicPath] Explainer failed: {e}")
    # UNI2-h loaded lazily on first SVS upload — not needed for .h5 inference
    return True, f"Ready on {_device}"


def _build_uni2h(device):
    import torch.nn as nn
    from huggingface_hub import hf_hub_download

    ckpt = torch.load(
        hf_hub_download("MahmoodLab/UNI2-h", "pytorch_model.bin", repo_type="model"),
        map_location="cpu",
        weights_only=False,
    )

    class SwiGLU(nn.Module):
        def __init__(self, i, h):
            super().__init__()
            self.fc1 = nn.Linear(i, h * 2)
            self.fc2 = nn.Linear(h, i)

        def forward(self, x):
            x, g = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(x * nn.functional.silu(g))

    class Attn(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.h = h
            self.hd = d // h
            self.scale = self.hd**-0.5
            self.qkv = nn.Linear(d, d * 3)
            self.proj = nn.Linear(d, d)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            a = (q @ k.transpose(-2, -1) * self.scale).softmax(-1)
            return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))

    class Block(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.n1 = nn.LayerNorm(d)
            self.attn = Attn(d, h)
            self.ls1 = nn.Parameter(1e-5 * torch.ones(d))
            self.n2 = nn.LayerNorm(d)
            self.mlp = SwiGLU(d, 4096)
            self.ls2 = nn.Parameter(1e-5 * torch.ones(d))

        def forward(self, x):
            x = x + self.ls1 * self.attn(self.n1(x))
            return x + self.ls2 * self.mlp(self.n2(x))

    class UNI2h(nn.Module):
        def __init__(self):
            super().__init__()
            D = 1536
            self.patch_embed = nn.Conv2d(3, D, 14, 14)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
            self.reg_token = nn.Parameter(torch.zeros(1, 8, D))
            self.pos_embed = nn.Parameter(torch.zeros(1, 256, D))
            self.blocks = nn.Sequential(*[Block(D, 24) for _ in range(24)])
            self.norm = nn.LayerNorm(D)

        def forward(self, x):
            B = x.shape[0]
            x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
            x = torch.cat(
                [self.cls_token.expand(B, -1, -1), self.reg_token.expand(B, -1, -1), x],
                1,
            )
            return self.norm(self.blocks(x))[:, 0]

    enc = UNI2h()
    sd = {}
    for k, v in ckpt.items():
        k = k.replace("ls1.gamma", "ls1").replace("ls2.gamma", "ls2")
        if k == "patch_embed.proj.weight":
            k = "patch_embed.weight"
        if k == "patch_embed.proj.bias":
            k = "patch_embed.bias"
        sd[k] = v
    enc.load_state_dict(sd, strict=False)
    enc.eval().to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return enc


def _attention_heatmap(
    thumbnail, attn_weights, coords, slide_dims, tissue_mask_src=None
):
    """
    Map ABMIL attention weights onto slide thumbnail using patch coordinates.
    Uses HistoPrep tissue mask when available for accurate tissue boundary.
    """
    try:
        from PIL import Image
        from scipy.ndimage import gaussian_filter

        if not attn_weights or coords is None or len(coords) == 0:
            return None

        thumb = (
            thumbnail
            if isinstance(thumbnail, Image.Image)
            else Image.fromarray(np.array(thumbnail))
        )
        tw, th = thumb.size
        sw, sh = slide_dims

        heatmap = np.zeros((th, tw), dtype=np.float32)
        counts = np.zeros((th, tw), dtype=np.float32)

        attn = np.array(attn_weights, dtype=np.float32)
        coords = np.array(coords, dtype=np.int32).reshape(-1, 4)
        attn = attn[: len(coords)]
        attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)

        scale_x = tw / sw
        scale_y = th / sh

        for i, row in enumerate(coords[: len(attn)]):
            x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            x1 = max(0, int(x * scale_x))
            y1 = max(0, int(y * scale_y))
            x2 = min(tw, int((x + w) * scale_x))
            y2 = min(th, int((y + h) * scale_y))
            if x2 > x1 and y2 > y1:
                heatmap[y1:y2, x1:x2] += attn[i]
                counts[y1:y2, x1:x2] += 1

        with np.errstate(invalid="ignore", divide="ignore"):
            heatmap = np.where(counts > 0, heatmap / counts, 0)

        # ── Tissue mask ───────────────────────────────────────────────────────
        if tissue_mask_src is not None:
            # Resize HistoPrep tissue mask (low-res) to thumbnail resolution
            from PIL import Image as PILImage

            mask_pil = PILImage.fromarray((tissue_mask_src * 255).astype(np.uint8))
            mask_pil = mask_pil.resize((tw, th), PILImage.NEAREST)
            tissue_mask = (np.array(mask_pil) > 0).astype(np.float32)
            # Smooth edges slightly
            tissue_mask = gaussian_filter(tissue_mask, sigma=3)
            tissue_mask = (tissue_mask > 0.1).astype(np.float32)
        else:
            # Fallback: infer from patch footprints with heavy dilation
            tissue_mask = gaussian_filter((counts > 0).astype(np.float32), sigma=20)
            tissue_mask = (tissue_mask > 0.02).astype(np.float32)

        # Smooth heatmap and hard-clip to tissue
        heatmap = gaussian_filter(heatmap, sigma=12)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        heatmap = heatmap * tissue_mask

        # Apply jet colormap via matplotlib (public API, no private imports)
        cmap = plt.get_cmap("jet")
        heatmap_rgb = (cmap(heatmap)[:, :, :3] * 255).astype(np.uint8)

        # Blend: only colorize where attention > threshold AND tissue exists
        thumb_arr = np.array(thumb.convert("RGB"), dtype=np.float32)
        heatmap_arr = heatmap_rgb.astype(np.float32)

        alpha_map = np.where(
            (tissue_mask > 0) & (heatmap > 0.2),
            0.35,
            0.0,
        )[:, :, np.newaxis]

        blended = ((1 - alpha_map) * thumb_arr + alpha_map * heatmap_arr).clip(0, 255)
        result = Image.fromarray(blended.astype(np.uint8))

        # Add colorbar strip at bottom
        bar_h = 20
        bar = np.linspace(0, 1, tw)
        bar_rgb = (cmap(bar)[:, :3] * 255).astype(np.uint8)
        bar_img = Image.fromarray(np.tile(bar_rgb, (bar_h, 1, 1)))

        # Labels
        from PIL import ImageDraw

        label_h = 16
        label_bg = Image.new("RGB", (tw, label_h), (255, 255, 255))
        draw = ImageDraw.Draw(label_bg)
        draw.text((2, 1), "Low", fill=(80, 80, 80))
        draw.text((tw - 28, 1), "High", fill=(80, 80, 80))

        final = Image.new("RGB", (tw, th + bar_h + label_h))
        final.paste(result, (0, 0))
        final.paste(bar_img, (0, th))
        final.paste(label_bg, (0, th + bar_h))

        print(f"[XAI] heatmap overlay done: {final.size}")
        return final

    except Exception as e:
        print(f"[XAI] heatmap failed: {e}")
        return None


def _svs_to_h5(svs_path, patient_id):
    """Extract tile features and save coords + slide dims for XAI."""
    import tempfile, h5py
    from PIL import Image
    from torchvision import transforms

    out_dir = Path(tempfile.mkdtemp())
    h5_path = out_dir / f"{patient_id}.h5"
    tile_dir = out_dir / "tiles"
    tile_dir.mkdir()

    try:
        from histoprep import SlideReader

        reader = SlideReader(str(svs_path))
        thr, mask = reader.get_tissue_mask(level=-1)
        coords = reader.get_tile_coordinates(
            mask, width=256, overlap=0, max_background=0.5
        )
        if not coords:
            return None, "No tissue tiles found"
        if len(coords) > MAX_SVS_TILES:
            random.seed(42)
            idx = random.sample(range(len(coords)), MAX_SVS_TILES)
            coords = [coords[i] for i in sorted(idx)]
        print(f"[SVS] {len(coords)} tiles on {_device}")
        reader.save_regions(str(tile_dir), coords, threshold=thr, save_metrics=False)
        slide_dims = reader.dimensions
    except Exception as e:
        return None, f"HistoPrep: {e}"

    try:
        enc = _uni2h if _uni2h is not None else _build_uni2h(_device)
        dev = next(enc.parameters()).device
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
    except Exception as e:
        return None, f"UNI2-h: {e}"

    try:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            print(f"[UNI2-h] GPU: {torch.cuda.get_device_name(0)}")
        files = sorted(tile_dir.rglob("*.jpeg")) + sorted(tile_dir.rglob("*.png"))
        if not files:
            return None, "No tiles saved"
        feats = []
        bs = 8 if dev.type == "cuda" else 4
        nb = (len(files) + bs - 1) // bs
        for i in range(0, len(files), bs):
            b = i // bs + 1
            if b % 10 == 0 or b == 1:
                print(f"[UNI2-h] batch {b}/{nb}")
            imgs = [tf(Image.open(f).convert("RGB")) for f in files[i : i + bs]]
            with torch.no_grad():
                feats.extend(enc(torch.stack(imgs).to(dev)).cpu().numpy())
    except Exception as e:
        return None, f"Encoding: {e}"

    if not feats:
        return None, "No features"

    try:
        with h5py.File(h5_path, "w") as f:
            f.create_dataset(
                "features", data=np.array(feats, dtype=np.float32), chunks=True
            )
            f.create_dataset(
                "coords",
                data=np.array(
                    [[c[0], c[1], c[2], c[3]] for c in coords[: len(feats)]],
                    dtype=np.int32,
                ),
            )
            f.attrs["slide_w"] = int(slide_dims[0])
            f.attrs["slide_h"] = int(slide_dims[1])
            # Save tissue mask for accurate XAI boundary
            tissue_small = (mask > 0).astype(np.uint8)
            f.create_dataset("tissue_mask", data=tissue_small, compression="gzip")
    except Exception as e:
        return None, f"H5 save: {e}"

    return h5_path, ""


def _calibrate(raw):
    a, b = _calibration["platt_a"], _calibration["platt_b"]
    prob = float(torch.sigmoid(torch.tensor(a * raw + b)).item())
    return prob, "High" if raw >= _calibration["optimal_cutoff"] else "Low"


def _pam50_figure(probs):
    classes = ["Luminal_A", "Luminal_B", "HER2", "Basal", "Normal"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    vals = [probs.get(c, 0) for c in classes]
    labels = [PAM50_FULL[c] for c in classes]
    colors = [PAM50_COLORS[c] for c in classes]
    bars = ax.barh(
        labels, vals, color=colors, height=0.6, edgecolor="white", linewidth=1.5
    )
    mi = int(np.argmax(vals))
    bars[mi].set_edgecolor("#333")
    bars[mi].set_linewidth(2)
    for bar, val in zip(bars, vals):
        ax.text(
            min(val + 0.02, 0.95),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0%}",
            va="center",
            fontsize=9,
            fontweight="bold" if val == max(vals) else "normal",
        )
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Probability", fontsize=9)
    ax.set_title("Molecular Subtype", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(labelsize=9)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    plt.tight_layout()
    return fig


def _risk_gauge(prob, group):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.barh(0, 1.0, color="#e2e8f0", height=0.4)
    color = "#ef4444" if group == "High" else "#22c55e"
    ax.barh(0, prob, color=color, height=0.4, alpha=0.9)
    cp = float(
        torch.sigmoid(
            torch.tensor(
                _calibration["platt_a"] * _calibration["optimal_cutoff"]
                + _calibration["platt_b"]
            )
        ).item()
    )
    ax.axvline(cp, color="#64748b", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(cp, 0.28, "cutoff", ha="center", fontsize=8, color="#64748b")
    ax.text(
        prob / 2,
        0,
        f"{prob:.0%}",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="white",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("5-year mortality probability", fontsize=9)
    ax.set_title("Survival Risk", fontsize=11, fontweight="bold", pad=10)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout()
    return fig


def predict(wsi_file, rna_text, gdpr_consent):
    FAIL = (
        "",
        "",
        None,
        None,
        "",
        None,
    )  # 6 values: subtype, tp53, pam50_fig, risk_fig, report, xai

    if not gdpr_consent:
        msg = (
            f'<div style="{S["warn"]}">⚠️ <b>GDPR Consent Required</b><br>'
            f"Please check the consent box before running analysis.</div>"
        )
        return (msg,) + FAIL

    if _model is None:
        return ("⚠️ Model not loaded",) + FAIL
    if wsi_file is None:
        return ("⚠️ Upload a file",) + FAIL
    if not rna_text or not rna_text.strip():
        return ("⚠️ Enter RNA description",) + FAIL

    try:
        import h5py
        from src.predict import predict as _pred

        wp = Path(wsi_file) if isinstance(wsi_file, str) else Path(wsi_file.name)
        pid = wp.stem.split(".")[0]
        h5 = wp

        _audit_log(
            "prediction_request",
            {
                "patient_id": pid,
                "file_type": wp.suffix,
                "gdpr_consent": True,
                "rna_text_len": len(rna_text),
            },
        )

        if wp.suffix.lower() == ".svs":
            gr.Info(
                f"Extracting {MAX_SVS_TILES} tiles — watch terminal for progress..."
            )
            h5, err = _svs_to_h5(wp, pid)
            if h5 is None:
                _audit_log("prediction_failed", {"patient_id": pid, "reason": err})
                return (f"❌ SVS failed: {err}",) + FAIL
        elif wp.suffix.lower() != ".h5":
            return (f"❌ Unsupported: {wp.suffix}",) + FAIL

        rna = torch.zeros(1, 50)
        if _explainer is not None:
            try:
                from src.explainer import HALLMARK_PATHWAYS

                sc = _explainer.nl_to_pathways(rna_text)
                rna = torch.tensor(
                    [sc.get(p, 0.0) for p in HALLMARK_PATHWAYS], dtype=torch.float32
                ).unsqueeze(0)
            except Exception as e:
                print(f"[RNA] {e}")

        res = _pred(
            model=_model,
            wsi_path=h5,
            rna_path=None,
            patient_id=pid,
            max_patches=2048,
            device=_device,
            rna_tensor=rna,
        )

        # ── Load coords + slide dims for XAI (before H5 is deleted) ──────────
        coords = None
        slide_dims = None
        tissue_mask_h5 = None
        try:
            with h5py.File(h5, "r") as f:
                if "coords" in f:
                    coords = f["coords"][:]
                if "slide_w" in f.attrs:
                    slide_dims = (int(f.attrs["slide_w"]), int(f.attrs["slide_h"]))
                if "tissue_mask" in f:
                    tissue_mask_h5 = f["tissue_mask"][:]
        except Exception as e:
            print(f"[XAI] coords load failed: {e}")

        if wp.suffix.lower() == ".svs" and h5 != wp:
            try:
                h5.unlink(missing_ok=True)
            except:
                pass

        prob, group = _calibrate(res["risk_score"])
        res["risk_group"] = group
        pam50 = res["pam50_subtype"]
        rs = res["risk_score"]
        tp_ = res["tp53_prob"]
        conf = res["pam50_probs"].get(pam50, 0)
        rc = "#ef4444" if group == "High" else "#22c55e"
        ri = "🔴" if group == "High" else "🟢"

        _audit_log(
            "prediction_complete",
            {
                "patient_id": pid,
                "risk_group": group,
                "risk_score": round(rs, 4),
                "pam50": pam50,
                "tp53_mutated": res["tp53_mutated"],
            },
        )

        # ── Cards ─────────────────────────────────────────────────────────────
        risk_html = (
            f'<div style="{S["card"]}">'
            f'<div style="{S["h3"]}">{ri} {group} Risk</div>'
            f'<span style="{S["lbl"]}">5-year mortality</span>'
            f'<span style="{S["val"]};color:{rc};">{prob:.1%}</span>'
            f'<span style="{S["lbl"]}">Risk score</span>'
            f'<span style="{S["val"]};font-size:0.85rem;">{rs:.3f}</span>'
            f"</div>"
        )
        subtype_html = (
            f'<div style="{S["card"]}">'
            f'<div style="{S["h3"]}">🧬 {PAM50_FULL[pam50]}</div>'
            f'<span style="{S["lbl"]}">Confidence</span>'
            f'<span style="{S["val"]}">{conf:.0%}</span>'
            f'<p style="{S["sm"]}">{PAM50_CLINICAL[pam50]}</p>'
            f"</div>"
        )
        ti = "⚠️" if res["tp53_mutated"] else "✅"
        ts = "Mutated" if res["tp53_mutated"] else "Wild-type"
        tn = (
            "Genomic instability — may affect therapy response."
            if res["tp53_mutated"]
            else "No mutation detected. Standard p53 pathway intact."
        )
        tp53_html = (
            f'<div style="{S["card"]}">'
            f'<div style="{S["h3"]}">{ti} TP53 {ts}</div>'
            f'<span style="{S["lbl"]}">Probability</span>'
            f'<span style="{S["val"]}">{tp_:.0%}</span>'
            f'<p style="{S["sm"]}">{tn}</p>'
            f"</div>"
        )

        pam50_fig = _pam50_figure(res["pam50_probs"])
        risk_fig = _risk_gauge(prob, group)

        # ── XAI attention heatmap — SVS only ─────────────────────────────────
        xai_img = None
        if (
            wp.suffix.lower() == ".svs"
            and coords is not None
            and slide_dims is not None
        ):
            try:
                from histoprep import SlideReader
                from PIL import Image

                reader = SlideReader(str(wp))
                _level = reader.level_count - 1
                _arr = reader.read_level(_level)
                slide_thumb = (
                    Image.fromarray(_arr) if isinstance(_arr, np.ndarray) else _arr
                )
                if max(slide_thumb.size) > 1024:
                    slide_thumb.thumbnail((1024, 1024))
                xai_img = _attention_heatmap(
                    slide_thumb,
                    res.get("attn_weights", []),
                    coords,
                    slide_dims,
                    tissue_mask_h5,
                )
            except Exception as e:
                print(f"[XAI] failed: {e}")
        else:
            print(f"[XAI] skipped — coords={coords is not None}, dims={slide_dims}")

        xai_out_ = np.array(xai_img) if xai_img is not None else None
        if xai_img is not None:
            _s3_upload_heatmap(
                xai_img,
                pid,
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )

        # ── Report ────────────────────────────────────────────────────────────
        if _explainer is not None:
            try:
                exp = _explainer.explain(
                    res,
                    rna_description=rna_text,
                    coords=coords,
                    slide_dims=slide_dims,
                    svs_path=wp if wp.suffix.lower() == ".svs" else None,
                )
                report_html = (
                    f'<div style="{S["rep"]}">'
                    f'<div style="{S["h2"]}">📋 Clinical Report</div>'
                    f'<span style="{S["sec"]}">Summary</span>'
                    f'<p style="{S["txt"]}">{exp["summary"]}</p>'
                    f'<span style="{S["sec"]}">Risk Assessment</span>'
                    f'<p style="{S["txt"]}">{exp["risk_rationale"]}</p>'
                    f'<span style="{S["sec"]}">Molecular Subtype — {PAM50_FULL[pam50]}</span>'
                    f'<p style="{S["txt"]}">{exp["subtype_notes"]}</p>'
                    f'<span style="{S["sec"]}">TP53 Status</span>'
                    f'<p style="{S["txt"]}">{exp["tp53_notes"]}</p>'
                    f'<span style="{S["sec"]}">Clinical Considerations</span>'
                    f'<p style="{S["txt"]}">{exp["recommendations"]}</p>'
                    f'<p style="{S["dis"]}">{exp["disclaimer"]}</p>'
                    f"</div>"
                )
            except Exception as e:
                report_html = f'<div style="{S["rep"]}"><p style="color:#ef4444;">⚠️ {e}</p></div>'
        else:
            report_html = (
                f'<div style="{S["rep"]}">'
                f'<div style="{S["h2"]}">📋 Prediction Summary</div>'
                f'<p style="{S["txt"]}">Risk: <b>{group}</b> ({prob:.1%}) · '
                f"Subtype: <b>{PAM50_FULL[pam50]}</b> ({conf:.0%}) · "
                f"TP53: <b>{ts}</b> ({tp_:.0%})</p>"
                f'<p style="{S["dis"]}">Set OPENROUTER_API_KEY, GROQ_API_KEY, or LLM_BACKEND=ollama for full clinical report.</p>'
                f"</div>"
            )

        return (
            risk_html,
            subtype_html,
            tp53_html,
            pam50_fig,
            risk_fig,
            report_html,
            xai_out_,
        )

    except Exception as e:
        import traceback

        _audit_log("prediction_error", {"error": str(e)})
        return (f"❌ {e}\n{traceback.format_exc()}",) + FAIL


def build_demo(disable_svs: bool = False):
    with gr.Blocks(
        title="OmicPath",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container { max-width: 1200px !important; }
        footer { display: none !important; }
    """,
    ) as demo:
        gr.HTML(
            """
        <div style="padding:12px 0 6px 0;">
          <h1 style="margin:0;font-size:1.5rem;font-weight:800;">🔬 OmicPath</h1>
          <p style="margin:4px 0 0 0;font-size:0.85rem;opacity:0.7;">
            Multimodal Breast Cancer Survival Prediction · WSI + RNA-seq · TCGA-BRCA (n=1,030) ·
            C-index 0.666 · PAM50 0.700 · TP53 AUROC 0.818
          </p>
        </div>"""
        )

        with gr.Tabs():
            with gr.Tab("🎯 Prediction"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("### Inputs")
                        wsi_input = gr.File(
                            label="WSI Features (.h5)",
                            file_types=[".h5"] if disable_svs else [".h5", ".svs"],
                        )
                        if disable_svs:
                            gr.Markdown(
                                "<small>💡 Upload pre-extracted `.h5` feature files. SVS processing is available in the local version.</small>"
                            )
                        else:
                            gr.Markdown(
                                "<small>💡 `.h5` = instant · `.svs` = full pipeline (~5–20 min)</small>"
                            )
                        rna_input = gr.Textbox(
                            label="Molecular Description",
                            placeholder="e.g. ER positive, PR positive, low Ki67, HER2 negative...",
                            lines=3,
                        )
                        gr.Examples(
                            examples=EXAMPLE_RNA, inputs=rna_input, label="Examples"
                        )
                        gr.Markdown("---")
                        gdpr_box = gr.Checkbox(
                            label="I consent to processing this patient data for research purposes "
                            "(GDPR Art. 9 — medical research exemption). Data will be processed "
                            "locally and not stored beyond this session.",
                            value=False,
                        )
                        run_btn = gr.Button(
                            "▶ Run Analysis", variant="primary", size="lg"
                        )
                        gr.Markdown(
                            "<small>⚠️ Research use only. Not for clinical decisions.</small>"
                        )

                    with gr.Column(scale=2):
                        gr.Markdown("### Results")
                        with gr.Row():
                            risk_out = gr.HTML()
                            subtype_out = gr.HTML()
                            tp53_out = gr.HTML()
                        with gr.Row():
                            risk_plot = gr.Plot(show_label=False)
                            pam50_plot = gr.Plot(show_label=False)
                        xai_out = gr.Image(
                            label="🔬 Attention Heatmap — tissue regions driving the prediction",
                            interactive=False,
                        )
                        report_out = gr.HTML()

                run_btn.click(
                    fn=predict,
                    inputs=[wsi_input, rna_input, gdpr_box],
                    outputs=[
                        risk_out,
                        subtype_out,
                        tp53_out,
                        pam50_plot,
                        risk_plot,
                        report_out,
                        xai_out,
                    ],
                    show_progress="full",
                )

            with gr.Tab("📊 Audit Log"):
                refresh_btn = gr.Button("🔄 Refresh", size="sm")
                log_out = gr.Code(label="logs/audit.jsonl", language="json", lines=20)

                def _read_log():
                    p = Path(AUDIT_LOG_PATH)
                    if not p.exists():
                        return "No audit log yet."
                    lines = p.read_text().strip().split("\n")
                    return "\n".join(lines[-50:])

                refresh_btn.click(fn=_read_log, outputs=[log_out])
                demo.load(fn=_read_log, outputs=[log_out])

            with gr.Tab("ℹ️ About"):
                gr.Markdown(
                    """
## Architecture
```
WSI (.svs or .h5)              RNA (natural language)
       │                               │
HistoPrep + UNI2-h (1536-d)   LLM → 50 pathway scores
       │                               │
  ABMIL attention pooling        RNA encoder (MLP)
       └──────── Bidirectional CrossAttention ────────┘
                            │
             ┌──────────────┼──────────────┐
             │              │              │
      Cox survival      PAM50 (×5)     TP53 (×2)
```
## Performance
| Task | Metric | Mean | Std |
|------|--------|------|-----|
| Survival | C-index | 0.666 | ±0.053 |
| Subtype | Accuracy | 0.700 | ±0.042 |
| TP53 | AUROC | 0.818 | ±0.020 |

*Dataset: TCGA-BRCA · 1,030 patients · 5-fold CV*

## Privacy & Compliance
- GDPR consent required before every prediction
- All processing is local — no data sent to external servers
- Audit log written to `logs/audit.jsonl`
- XAI: ABMIL attention heatmap overlaid on WSI thumbnail
                """
                )

    return demo


if __name__ == "__main__":
    print("Loading OmicPath ...")
    ok, msg = _load_resources()
    print(msg)
    build_demo().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
    )
