"""
data/preprocess_rna.py
───────────────────────
Preprocess TCGA-BRCA STAR counts → 50 Hallmark pathway activity scores.

Pipeline:
    TCGA-BRCA.star_counts.tsv   (ENSEMBL IDs × samples)
        → strip ENSEMBL version suffixes
        → map ENSEMBL → gene symbol via gencode probe map
        → transpose to (samples × genes)
        → trim sample IDs to 12-char TCGA barcodes
        → filter to Hallmark pathway genes (MSigDB .gmt)
        → mean expression per pathway → (samples × 50)
        → log1p transform
        → StandardScaler (zero mean, unit variance)
        → save pathway_activity.csv + scaler.pkl

Usage:
    # Download probe map first (needed for ENSEMBL→symbol mapping):
    # https://gdc-hub.s3.us-east-1.amazonaws.com/download/gencode.v36.annotation.gtf.gene.probemap

    python data/preprocess_rna.py \
        --counts_path   data/rna/TCGA-BRCA.star_counts.tsv \
        --probemap_path data/rna/gencode.v36.annotation.gtf.gene.probemap \
        --gmt_path      data/rna/h.all.v2023.2.Hs.symbols.gmt \
        --survival_path data/rna/survival.csv \
        --output_dir    data/rna/processed
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logger = logging.getLogger(__name__)

PROBEMAP_URL = (
    "https://gdc-hub.s3.us-east-1.amazonaws.com/download/"
    "gencode.v36.annotation.gtf.gene.probemap"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


# ── Step 1: Download probe map if missing ────────────────────────────────────
def download_probemap(dest: Path) -> None:
    """Download the gencode v36 probe map from Xena (ENSEMBL → gene symbol)."""
    logger.info(f"Downloading probe map → {dest.name} ...")
    response = requests.get(PROBEMAP_URL, stream=True, timeout=120, headers=HEADERS)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=dest.name, total=total, unit="B", unit_scale=True, unit_divisor=1024
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
    logger.info(f"  Saved {dest.stat().st_size / 1e6:.1f} MB")


# ── Step 2: Load probe map ────────────────────────────────────────────────────
def load_probemap(probemap_path: Path) -> dict[str, str]:
    """
    Load gencode probe map → dict mapping ENSEMBL base ID → gene symbol.

    Probe map columns: id | gene | transcript | chromsome | chromStart | chromEnd | strand
    'id' = ENSEMBL with version (ENSG00000000003.15)
    'gene' = symbol (TSPAN6)
    """
    logger.info(f"Loading probe map from {probemap_path.name} ...")
    df = pd.read_csv(probemap_path, sep="\t")
    logger.info(f"  Probe map shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")

    # Strip version from ENSEMBL ID
    df["base_id"] = df["id"].str.split(".").str[0]

    # Build dict: ENSG00000000003 → TSPAN6
    ensembl_to_symbol = dict(zip(df["base_id"], df["gene"]))
    logger.info(f"  Mapped {len(ensembl_to_symbol):,} ENSEMBL IDs → gene symbols")
    return ensembl_to_symbol


# ── Step 3: Load + map RNA matrix ─────────────────────────────────────────────
def load_rna_matrix(
    counts_path: Path,
    ensembl_to_symbol: dict[str, str],
    patient_ids: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load STAR counts, map ENSEMBL → symbol, transpose to (samples × genes).

    Parameters
    ----------
    counts_path       : Path to TCGA-BRCA.star_counts.tsv
    ensembl_to_symbol : dict from load_probemap()
    patient_ids       : if provided, filter to only these 12-char barcodes

    Returns
    -------
    pd.DataFrame  shape (n_samples, n_genes), index=12-char barcode, cols=symbols
    """
    logger.info(f"Loading RNA counts from {counts_path.name} ...")
    logger.info("  (This may take 30-60s for the 750MB file)")

    df = pd.read_csv(counts_path, sep="\t", index_col=0)
    logger.info(f"  Raw shape (genes x samples): {df.shape}")

    # Strip ENSEMBL version: ENSG00000000003.15 → ENSG00000000003
    df.index = df.index.str.split(".").str[0]

    # Map to gene symbols — drop rows with no mapping
    df["symbol"] = df.index.map(ensembl_to_symbol)
    n_unmapped = df["symbol"].isna().sum()
    logger.info(f"  Unmapped ENSEMBL IDs: {n_unmapped:,} (will be dropped)")
    df = df.dropna(subset=["symbol"])

    # Aggregate duplicate symbols by mean (some genes map to multiple ENSEMBL IDs)
    df = df.groupby("symbol").mean()
    logger.info(f"  After symbol mapping: {df.shape[0]:,} unique gene symbols")

    # Transpose: rows=samples, cols=genes
    df = df.T

    # Trim sample IDs to 12-char TCGA barcode
    df.index = df.index.str[:12]
    df = df[~df.index.duplicated(keep="first")]

    # Filter to patients we have survival labels for
    if patient_ids is not None:
        before = len(df)
        df = df[df.index.isin(patient_ids)]
        logger.info(f"  Filtered to {len(df)} patients with survival labels "
                    f"(dropped {before - len(df)})")

    logger.info(f"  Final RNA matrix: {df.shape[0]} patients x {df.shape[1]} genes")
    return df


# ── Step 4: Parse GMT file ────────────────────────────────────────────────────
def parse_gmt(gmt_path: Path) -> dict[str, list[str]]:
    """
    Parse MSigDB .gmt file → dict mapping pathway name → [gene symbols].

    GMT format (tab-separated):
        HALLMARK_APOPTOSIS  <url>  GENE1  GENE2  ...
    """
    logger.info(f"Parsing GMT file: {gmt_path.name} ...")
    pathways: dict[str, list[str]] = {}

    for line in gmt_path.read_text().strip().splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        name  = parts[0]
        genes = [g.strip() for g in parts[2:] if g.strip()]
        pathways[name] = genes

    logger.info(f"  Loaded {len(pathways)} pathways")
    return pathways


# ── Step 5: Compute pathway activity ─────────────────────────────────────────
def compute_pathway_activity(
    rna_df:   pd.DataFrame,
    pathways: dict[str, list[str]],
) -> pd.DataFrame:
    """
    Collapse per-gene expression into per-pathway activity scores.

    For each pathway, takes the mean expression of its genes that are
    present in the RNA matrix. Pathways with zero overlap are set to 0.

    Parameters
    ----------
    rna_df   : (n_samples, n_genes)   gene expression matrix
    pathways : dict pathway_name → [gene_symbol, ...]

    Returns
    -------
    pd.DataFrame  shape (n_samples, n_pathways)
    """
    logger.info(f"Computing pathway activity for {len(pathways)} pathways ...")
    activity = {}
    coverage = {}

    for name, genes in pathways.items():
        # Find genes present in our RNA matrix
        present = [g for g in genes if g in rna_df.columns]
        coverage[name] = len(present)

        if len(present) == 0:
            logger.warning(f"  No genes found for pathway {name}")
            activity[name] = pd.Series(0.0, index=rna_df.index)
        else:
            activity[name] = rna_df[present].mean(axis=1)

    activity_df = pd.DataFrame(activity)
    activity_df.index.name = "submitter_id"

    # Log coverage stats
    coverage_vals = list(coverage.values())
    logger.info(f"  Gene coverage per pathway: "
                f"min={min(coverage_vals)}, "
                f"median={int(np.median(coverage_vals))}, "
                f"max={max(coverage_vals)}")
    low_coverage = [k for k, v in coverage.items() if v < 10]
    if low_coverage:
        logger.warning(f"  {len(low_coverage)} pathways with <10 genes: {low_coverage}")

    logger.info(f"  Pathway activity matrix: {activity_df.shape}")
    return activity_df


# ── Step 6: Normalise ─────────────────────────────────────────────────────────
def normalise(
    pathway_df: pd.DataFrame,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Apply log1p then StandardScaler.

    Parameters
    ----------
    pathway_df : (n_samples, n_pathways)
    scaler     : if None, fit a new scaler; else transform only (for inference)

    Returns
    -------
    (normalised_df, fitted_scaler)
    """
    logger.info("Normalising (log1p + StandardScaler) ...")

    # log1p — handles zero-expression pathways gracefully
    log_df = np.log1p(pathway_df)

    if scaler is None:
        scaler = StandardScaler()
        normed = scaler.fit_transform(log_df)
    else:
        normed = scaler.transform(log_df)

    normed_df = pd.DataFrame(
        normed,
        index=pathway_df.index,
        columns=pathway_df.columns,
    )

    logger.info(f"  Mean after scaling: {normed_df.values.mean():.4f} (should be ~0)")
    logger.info(f"  Std  after scaling: {normed_df.values.std():.4f}  (should be ~1)")
    return normed_df, scaler


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args: argparse.Namespace) -> None:
    output_dir   = Path(args.output_dir)
    counts_path  = Path(args.counts_path)
    gmt_path     = Path(args.gmt_path)
    survival_path = Path(args.survival_path)
    probemap_path = Path(args.probemap_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Download probe map if missing ─────────────────────────────────────────
    if not probemap_path.exists():
        logger.info(f"Probe map not found at {probemap_path} — downloading ...")
        download_probemap(probemap_path)
    else:
        logger.info(f"[SKIP] Probe map already exists: {probemap_path.name}")

    # ── Load patient IDs from survival.csv ───────────────────────────────────
    logger.info(f"Loading survival labels from {survival_path.name} ...")
    survival_df = pd.read_csv(survival_path)
    patient_ids = survival_df["submitter_id"].tolist()
    logger.info(f"  {len(patient_ids)} patients with survival labels")

    # ── Load probe map ────────────────────────────────────────────────────────
    ensembl_to_symbol = load_probemap(probemap_path)

    # ── Load RNA matrix ───────────────────────────────────────────────────────
    rna_df = load_rna_matrix(counts_path, ensembl_to_symbol, patient_ids)

    # ── Parse Hallmark gene sets ──────────────────────────────────────────────
    pathways = parse_gmt(gmt_path)

    # ── Compute pathway activity ──────────────────────────────────────────────
    activity_df = compute_pathway_activity(rna_df, pathways)

    # ── Align with survival patients (some may be missing RNA) ────────────────
    common = [p for p in patient_ids if p in activity_df.index]
    missing_rna = len(patient_ids) - len(common)
    if missing_rna > 0:
        logger.warning(f"  {missing_rna} patients in survival.csv have no RNA data")
    activity_df = activity_df.loc[common]

    # ── Normalise ─────────────────────────────────────────────────────────────
    normed_df, scaler = normalise(activity_df)

    # ── Save outputs ──────────────────────────────────────────────────────────
    # 1. Normalised pathway activity CSV (used by dataset.py)
    csv_out = output_dir / "pathway_activity.csv"
    normed_df.to_csv(csv_out)
    logger.info(f"Saved pathway_activity.csv → {csv_out}  {normed_df.shape}")

    # 2. Raw (un-normalised) activity — useful for exploration
    raw_out = output_dir / "pathway_activity_raw.csv"
    activity_df.to_csv(raw_out)
    logger.info(f"Saved pathway_activity_raw.csv → {raw_out}")

    # 3. Scaler — needed at inference time to normalise new patients
    scaler_out = output_dir / "scaler.pkl"
    with open(scaler_out, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"Saved scaler.pkl → {scaler_out}")

    # 4. Pathway names list — order matters for RNA encoder
    names_out = output_dir / "pathway_names.txt"
    names_out.write_text("\n".join(normed_df.columns.tolist()))
    logger.info(f"Saved pathway_names.txt → {names_out}")

    # ── Final summary ─────────────────────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("Preprocessing complete ✓")
    logger.info(f"  Patients with RNA + survival : {len(normed_df)}")
    logger.info(f"  Pathways                     : {normed_df.shape[1]}")
    logger.info(f"  Output dir                   : {output_dir}")
    logger.info("="*50)
    logger.info(f"\nPathway activity preview:\n{normed_df.iloc[:3, :5].to_string()}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Preprocess TCGA-BRCA RNA-seq → Hallmark pathway activity"
    )
    parser.add_argument("--counts_path",   default="data/rna/TCGA-BRCA.star_counts.tsv")
    parser.add_argument("--probemap_path", default="data/rna/gencode.v36.annotation.gtf.gene.probemap")
    parser.add_argument("--gmt_path",      default="data/rna/h.all.v2023.2.Hs.symbols.gmt")
    parser.add_argument("--survival_path", default="data/rna/survival.csv")
    parser.add_argument("--output_dir",    default="data/rna/processed")
    main(parser.parse_args())