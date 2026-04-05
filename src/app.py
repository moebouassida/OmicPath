"""
src/app.py
───────────
OmicPath FastAPI inference server.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from .explainer import Explainer
from .models import OmicPath
from .predict import load_model, load_wsi_features, predict

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "omicpath_requests_total",
    "Total prediction requests",
    ["endpoint", "status"],
)
INFERENCE_DURATION = Histogram(
    "omicpath_inference_duration_seconds",
    "Model inference duration",
    ["endpoint"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = os.environ.get("CONFIG_PATH", "config/config.yaml")
CKPT_PATH = os.environ.get("CKPT_PATH", "checkpoints/best_fold2.pt")
CALIBRATION_PATH = os.environ.get("CALIB_PATH", "checkpoints/calibration_ensemble.json")
LLM_BACKEND = os.environ.get("LLM_BACKEND", "openrouter")
LLM_MODEL = os.environ.get("LLM_MODEL", "anthropic/claude-sonnet-4-5")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MAX_PATCHES = int(os.environ.get("MAX_PATCHES", "2048"))
MAX_SVS_TILES = int(os.environ.get("MAX_SVS_TILES", "2048"))
AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", "logs/audit.jsonl")
S3_ENABLED = os.environ.get("S3_ENABLED", "false").lower() == "true"
S3_BUCKET = os.environ.get("S3_BUCKET_LOGS", "medical-ai-logs")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")


def _audit_log(event: str, details: dict) -> None:
    try:
        path = Path(AUDIT_LOG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": event,
            **details,
        }
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        if S3_ENABLED:
            try:
                import boto3

                s3 = boto3.client("s3", region_name=AWS_REGION)
                ts = entry["timestamp"].replace(":", "-")
                pid = details.get("patient_id", "unknown")
                s3.put_object(
                    Bucket=S3_BUCKET,
                    Key=f"omicpath/audit/{ts[:10]}/{pid}-{ts}.json",
                    Body=json.dumps(entry),
                    ContentType="application/json",
                )
            except Exception as s3_err:
                logger.warning(f"S3 audit upload failed: {s3_err}")
    except Exception as e:
        logger.warning(f"Audit log failed: {e}")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_calibration(path: str) -> dict:
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    logger.warning(f"Calibration file not found: {path} — using defaults")
    return {"optimal_cutoff": 0.0, "platt_a": 1.0, "platt_b": 0.0}


def calibrate_risk(raw_score: float, calib: dict) -> tuple[float, str]:
    a = calib.get("platt_a", 1.0)
    b = calib.get("platt_b", 0.0)
    cutoff = calib.get("optimal_cutoff", 0.0)
    prob = float(torch.sigmoid(torch.tensor(a * raw_score + b)).item())
    group = "High" if raw_score >= cutoff else "Low"
    return prob, group


# ── App state ─────────────────────────────────────────────────────────────────
class AppState:
    model: OmicPath = None
    explainer: Explainer = None
    cfg: dict = None
    calibration: dict = None
    device: torch.device = None
    uni2h: object = None  # cached UNI2-h encoder


state = AppState()


# ── UNI2-h builder ────────────────────────────────────────────────────────────
def _build_uni2h(device):
    """Build UNI2-h encoder once at startup and cache in state.uni2h."""
    import torch.nn as nn
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(
        repo_id="MahmoodLab/UNI2-h", filename="pytorch_model.bin", repo_type="model"
    )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)

    class SwiGLU(nn.Module):
        def __init__(self, in_f, h):
            super().__init__()
            self.fc1 = nn.Linear(in_f, h * 2)
            self.fc2 = nn.Linear(h, in_f)

        def forward(self, x):
            x, g = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(x * nn.functional.silu(g))

    class Attn(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.h, self.hd = heads, dim // heads
            self.scale = self.hd**-0.5
            self.qkv = nn.Linear(dim, dim * 3)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            a = (q @ k.transpose(-2, -1) * self.scale).softmax(-1)
            return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))

    class Block(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.n1 = nn.LayerNorm(dim)
            self.attn = Attn(dim, heads)
            self.ls1 = nn.Parameter(1e-5 * torch.ones(dim))
            self.n2 = nn.LayerNorm(dim)
            self.mlp = SwiGLU(dim, 4096)
            self.ls2 = nn.Parameter(1e-5 * torch.ones(dim))

        def forward(self, x):
            x = x + self.ls1 * self.attn(self.n1(x))
            x = x + self.ls2 * self.mlp(self.n2(x))
            return x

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


# ── SVS pipeline ──────────────────────────────────────────────────────────────
async def _svs_to_h5(svs_path: Path, patient_id: str) -> Path:
    import asyncio

    loop = asyncio.get_event_loop()
    h5_path, err = await loop.run_in_executor(
        None, _svs_to_h5_sync, svs_path, patient_id
    )
    if h5_path is None:
        raise HTTPException(500, f"SVS processing failed: {err}")
    return h5_path


def _svs_to_h5_sync(svs_path, patient_id):
    import openslide_bin

    openslide_bin._load_openslide()
    import tempfile
    import h5py
    from PIL import Image

    out_dir = Path(tempfile.mkdtemp())
    h5_path = out_dir / f"{patient_id}.h5"
    tile_dir = out_dir / "tiles"
    tile_dir.mkdir()

    # Step 1: HistoPrep tile extraction
    try:
        from histoprep import SlideReader

        reader = SlideReader(str(svs_path))
        threshold, tissue_mask = reader.get_tissue_mask(level=-1)
        tile_coordinates = reader.get_tile_coordinates(
            tissue_mask,
            width=256,
            overlap=0,
            max_background=0.5,
        )
        if len(tile_coordinates) == 0:
            return None, "No tissue tiles found in slide"

        if len(tile_coordinates) > MAX_SVS_TILES:
            import random

            random.seed(42)
            indices = random.sample(range(len(tile_coordinates)), MAX_SVS_TILES)
            tile_coordinates = [tile_coordinates[i] for i in sorted(indices)]

        print(f"[SVS] Processing {len(tile_coordinates)} tiles")
        reader.save_regions(
            str(tile_dir), tile_coordinates, threshold=threshold, save_metrics=False
        )
    except Exception as e:
        return None, f"HistoPrep extraction failed: {e}"

    # Step 2: Get cached UNI2-h encoder
    try:
        from torchvision import transforms

        encoder = state.uni2h
        if encoder is None:
            encoder = _build_uni2h(
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
        device = next(encoder.parameters()).device
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    except Exception as e:
        return None, f"UNI2-h encoder unavailable: {e}"

    # Step 3: Encode tiles
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            print(f"[UNI2-h] Using GPU: {torch.cuda.get_device_name(0)}")

        tile_files = sorted(tile_dir.rglob("*.jpeg")) + sorted(tile_dir.rglob("*.png"))
        if not tile_files:
            return None, "No tile images saved by HistoPrep"

        features = []
        batch_size = 8 if device.type == "cuda" else 4
        n_batches = (len(tile_files) + batch_size - 1) // batch_size

        for i in range(0, len(tile_files), batch_size):
            batch_num = i // batch_size + 1
            if batch_num % 10 == 0 or batch_num == 1:
                print(
                    f"[UNI2-h] batch {batch_num}/{n_batches} ({len(features)} features so far)"
                )
            batch_tensors = [
                transform(Image.open(tf).convert("RGB"))
                for tf in tile_files[i : i + batch_size]
            ]
            batch = torch.stack(batch_tensors).to(device)
            with torch.no_grad():
                feats = encoder(batch).cpu().numpy()
            features.extend(feats)

    except Exception as e:
        return None, f"Tile encoding failed: {e}"

    if not features:
        return None, "No features extracted"

    # Step 4: Save to .h5
    try:
        with h5py.File(h5_path, "w") as f:
            f.create_dataset(
                "features", data=np.array(features, dtype=np.float32), chunks=True
            )
            coords_arr = np.array(
                [[c[0], c[1], c[2], c[3]] for c in tile_coordinates[: len(features)]],
                dtype=np.int32,
            )
            f.create_dataset("coords", data=coords_arr)
            dims = reader.dimensions  # (width, height) at level 0
            f.attrs["slide_w"] = int(dims[0])
            f.attrs["slide_h"] = int(dims[1])
    except Exception as e:
        return None, f"Failed to save .h5: {e}"

    return h5_path, ""


# ── RNA features ──────────────────────────────────────────────────────────────
async def _get_rna_features(rna_text: str, patient_id: str) -> tuple:
    """Convert natural language RNA description → pathway score tensor."""
    if state.explainer is not None:
        try:
            from .explainer import HALLMARK_PATHWAYS

            scores = state.explainer.nl_to_pathways(rna_text)
            values = [scores.get(p, 0.0) for p in HALLMARK_PATHWAYS]
            rna_tensor = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
            return rna_tensor, rna_text
        except Exception as e:
            logger.warning(f"RNA NL→pathway conversion failed: {e} — using zeros")

    # Fallback: zero tensor
    return torch.zeros(1, 50), rna_text


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading OmicPath model ...")
    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state.cfg = load_config(CONFIG_PATH)
    state.model = load_model(CKPT_PATH, state.cfg, state.device)
    state.calibration = load_calibration(CALIBRATION_PATH)

    logger.info(f"Loading LLM explainer ({LLM_BACKEND}) ...")
    try:
        state.explainer = Explainer(
            backend=LLM_BACKEND,
            model=LLM_MODEL,
            api_key=OPENROUTER_API_KEY,
        )
        if state.explainer.health_check():
            logger.info("LLM explainer ready ✓")
        else:
            logger.warning("LLM explainer health check failed")
    except Exception as e:
        logger.warning(f"LLM explainer failed: {e}")
        state.explainer = None

    try:
        state.uni2h = _build_uni2h(state.device)
        logger.info("UNI2-h encoder cached ✓")
    except Exception as e:
        logger.warning(f"UNI2-h preload failed: {e}")

    logger.info(f"OmicPath API ready on {state.device} ✓")
    yield
    logger.info("Shutting down ...")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="OmicPath API",
    description="Multimodal breast cancer survival prediction — WSI + RNA",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# medical-middleware
try:
    from medical_middleware import setup_middleware
    from medical_middleware.config import MiddlewareConfig

    mw_cfg = MiddlewareConfig(
        app_name="omicpath",
        require_consent_header=False,
        consent_required_paths=[],
        rate_limit_predict="10/minute",
        rate_limit_default="30/minute",
        audit_log_path="logs/audit.jsonl",
        data_retention_seconds=86400,
        csp_policy=(
            "default-src 'self' https://cdn.jsdelivr.net https://fastapi.tiangolo.com; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "img-src 'self' data: https://fastapi.tiangolo.com;"
        ),
    )
    setup_middleware(app, mw_cfg)
    logger.info("medical-middleware loaded ✓")
    MIDDLEWARE_LOADED = True
except Exception as e:
    logger.warning(f"medical-middleware not loaded: {e}")
    MIDDLEWARE_LOADED = False


# ── Response model ────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    patient_id: str
    risk_score_raw: float
    risk_score_calibrated: float
    risk_group: str
    risk_group_note: str
    pam50_subtype: str
    pam50_probs: dict[str, float]
    tp53_mutated: bool
    tp53_prob: float
    n_patches: int
    explanation: dict | None
    inference_time_ms: float
    model_version: str = "OmicPath-v1.0"


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/metrics", include_in_schema=False)
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "uni2h_loaded": state.uni2h is not None,
        "llm_available": state.explainer is not None,
        "device": str(state.device),
    }


@app.get("/model/info")
async def model_info():
    if state.model is None:
        raise HTTPException(503, "Model not loaded")
    n_params = sum(p.numel() for p in state.model.parameters())
    return {
        "name": "OmicPath",
        "parameters": n_params,
        "tasks": ["survival_risk", "pam50_subtype", "tp53_mutation"],
        "dataset": "TCGA-BRCA (1030 patients)",
        "c_index": "0.666 ± 0.053 (5-fold CV)",
        "tp53_auroc": "0.818 ± 0.020 (5-fold CV)",
        "pam50_acc": "0.700 ± 0.042 (5-fold CV)",
    }


@app.get("/calibration")
async def calibration():
    return state.calibration


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(
    request: Request,
    wsi_file: UploadFile = File(..., description=".h5 features or .svs raw slide"),
    rna_text: str = Form(..., description="Molecular description"),
    explain: bool = Form(True, description="Generate LLM clinical explanation"),
):
    if state.model is None:
        raise HTTPException(503, "Model not loaded")

    t_start = time.time()
    patient_id = Path(wsi_file.filename).stem.split(".")[0]
    suffix = Path(wsi_file.filename).suffix.lower()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await wsi_file.read())
        tmp_wsi_path = Path(tmp.name)

    try:
        if suffix == ".svs":
            h5_path = await _svs_to_h5(tmp_wsi_path, patient_id)
        elif suffix == ".h5":
            h5_path = tmp_wsi_path
        else:
            raise HTTPException(
                400, f"Unsupported file type: {suffix}. Use .h5 or .svs"
            )

        rna_tensor, rna_description = await _get_rna_features(rna_text, patient_id)

        t_infer = time.time()
        result = predict(
            model=state.model,
            wsi_path=h5_path,
            rna_path=None,
            patient_id=patient_id,
            max_patches=MAX_PATCHES,
            device=state.device,
            rna_tensor=rna_tensor,
        )
        infer_duration = time.time() - t_infer
        INFERENCE_DURATION.labels(endpoint="/predict").observe(infer_duration)
        REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()

        calib_prob, risk_group = calibrate_risk(result["risk_score"], state.calibration)
        _audit_log(
            "prediction_complete",
            {
                "patient_id": patient_id,
                "risk_group": risk_group,
                "risk_score": round(result["risk_score"], 4),
                "pam50": result["pam50_subtype"],
                "tp53_mutated": result["tp53_mutated"],
                "inference_ms": round(infer_duration * 1000, 1),
            },
        )
        result["risk_group"] = risk_group

        explanation = None
        if explain and state.explainer is not None:
            try:
                explanation = state.explainer.explain(
                    prediction=result,
                    rna_description=rna_description,
                )
            except Exception as e:
                logger.warning(f"Explanation failed: {e}")

        return PredictionResponse(
            patient_id=patient_id,
            risk_score_raw=result["risk_score"],
            risk_score_calibrated=calib_prob,
            risk_group=risk_group,
            risk_group_note=(
                f"{'Higher' if risk_group == 'High' else 'Lower'} risk of mortality "
                f"within 5 years based on population cutoff"
            ),
            pam50_subtype=result["pam50_subtype"],
            pam50_probs=result["pam50_probs"],
            tp53_mutated=result["tp53_mutated"],
            tp53_prob=result["tp53_prob"],
            n_patches=result["n_patches"],
            explanation=explanation,
            inference_time_ms=round((time.time() - t_start) * 1000, 1),
        )

    except HTTPException:
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        raise
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        raise HTTPException(500, str(e)) from e
    finally:
        tmp_wsi_path.unlink(missing_ok=True)
        if suffix == ".svs" and "h5_path" in locals():
            try:
                h5_path.unlink(missing_ok=True)
            except Exception:
                pass


# ── Audit endpoints ───────────────────────────────────────────────────────────
@app.get("/audit")
async def get_audit(n: int = 50):
    path = Path(AUDIT_LOG_PATH)
    if not path.exists():
        return []
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries[-n:]


@app.delete("/audit/{request_id}")
async def delete_audit(request_id: str):
    path = Path(AUDIT_LOG_PATH)
    if not path.exists():
        raise HTTPException(404, "Audit log not found")
    kept, removed = [], 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if (
                    entry.get("patient_id") == request_id
                    or entry.get("request_id") == request_id
                ):
                    removed += 1
                else:
                    kept.append(line)
            except json.JSONDecodeError:
                kept.append(line)
    with open(path, "w") as f:
        f.write("\n".join(kept) + ("\n" if kept else ""))
    if removed == 0:
        raise HTTPException(404, f"No entries found for id: {request_id}")
    return {"deleted": removed, "id": request_id}
