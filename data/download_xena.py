"""
data/download_xena.py
──────────────────────
Download TCGA-BRCA RNA-seq and clinical data from the UCSC Xena GDC hub.

No registration required. Files are served directly via HTTPS.

Usage:
    python data/download_xena.py --output_dir data/rna
    python data/download_xena.py --output_dir data/rna --skip_mutation
    python data/download_xena.py --output_dir data/rna --parse_only
"""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Exact URLs from Xena dataset pages ───────────────────────────────────────
XENA_DATASETS = {
    # STAR counts log2(count+1), 1226 samples, updated 05-20-2024
    "rna_counts": "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BRCA.star_counts.tsv.gz",
    # Clinical/phenotype, 1255 samples, updated 09-07-2024
    "phenotype":  "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BRCA.clinical.tsv.gz",
    # TCGA Clinical Data Resource (CDR) — Liu et al. 2018 Cell
    # Contains PAM50 labels for BRCA. Downloaded from NCI GDC publications.
    "pam50":      "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
    # MC3 somatic mutations pan-cancer (includes TP53), ~500MB
    "mutation":   "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/mc3.v0.2.8.PUBLIC.xena.gz",
}

# Spoof a browser User-Agent — S3 buckets block Python's default agent
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


def download_with_progress(url: str, dest: Path) -> None:
    """Stream-download with tqdm progress bar."""
    logger.info(f"  URL: {url}")
    response = requests.get(url, stream=True, timeout=120, headers=HEADERS)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=dest.name,
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def decompress_gz(gz_path: Path, out_path: Path) -> None:
    """Decompress a .gz file to out_path."""
    logger.info(f"Decompressing {gz_path.name} ...")
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    logger.info(f"  -> {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")


def load_rna_matrix(tsv_path: Path) -> pd.DataFrame:
    """
    Load Xena STAR counts matrix and transpose to (samples x genes).
    Trims sample IDs to 12-char TCGA barcodes.

    Returns
    -------
    pd.DataFrame  shape (n_samples, n_genes), index = 12-char TCGA barcode
    """
    logger.info(f"Loading RNA matrix from {tsv_path.name} ...")
    df = pd.read_csv(tsv_path, sep="\t", index_col=0)
    logger.info(f"  Raw shape (genes x samples): {df.shape}")

    # Xena format: rows=genes, cols=samples -> transpose
    df = df.T

    # "TCGA-A2-A0T2-01A-..." -> "TCGA-A2-A0T2"
    df.index = df.index.str[:12]

    # Some patients have multiple samples — keep first occurrence
    n_before = len(df)
    df = df[~df.index.duplicated(keep="first")]
    if len(df) < n_before:
        logger.info(f"  Dropped {n_before - len(df)} duplicate barcodes")

    logger.info(f"  Final RNA matrix: {df.shape[0]} patients x {df.shape[1]} genes")
    return df


def extract_survival_from_clinical(clinical_path: Path) -> pd.DataFrame:
    """
    Extract OS time, OS event, and PAM50 subtype from the GDC clinical TSV.

    The clinical.tsv has different column names than the old GDC_phenotype.tsv.
    We print all columns so you can verify mappings if something changes.

    Returns
    -------
    pd.DataFrame  columns: submitter_id | os_time_days | os_event | pam50_subtype
    """
    logger.info(f"Extracting survival labels from {clinical_path.name} ...")
    df = pd.read_csv(clinical_path, sep="\t", low_memory=False)
    logger.info(f"  Shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")

    # Actual GDC clinical.tsv column names (confirmed from file inspection)
    rename_map = {
        "submitter_id":                    "submitter_id",
        "vital_status.demographic":        "vital_status",
        "days_to_death.demographic":       "days_to_death",
        "days_to_last_follow_up.diagnoses":"days_to_last_follow_up",
        "paper_BRCA_Subtype_PAM50":        "pam50_subtype",   # may not be present
    }

    cols_present = {k: v for k, v in rename_map.items() if k in df.columns}
    missing = set(rename_map) - set(cols_present)
    if missing:
        logger.warning(f"  Missing columns: {missing}")

    df = df[list(cols_present.keys())].rename(columns=cols_present).copy()

    # Drop duplicate submitter IDs (one row per sample in clinical file)
    df["submitter_id"] = df["submitter_id"].str[:12]
    df = df[~df["submitter_id"].duplicated(keep="first")]

    # vital_status.demographic: "Dead" -> event=1, "Alive" -> event=0
    if "vital_status" in df.columns:
        df["os_event"] = (df["vital_status"].str.strip().str.lower() == "dead").astype(int)
        df["os_time_days"] = df.apply(
            lambda r: r["days_to_death"] if r["os_event"] == 1
                      else r.get("days_to_last_follow_up"),
            axis=1,
        )
    else:
        logger.error("  vital_status column not found")
        raise ValueError("Survival columns missing from clinical file")

    # Drop rows where OS time is missing or negative
    before = len(df)
    df = df.dropna(subset=["os_time_days"])
    df = df[df["os_time_days"] > 0]
    logger.info(f"  Dropped {before - len(df)} rows with missing/invalid OS time")

    df["os_time_days"] = df["os_time_days"].astype(float)
    df["os_event"]     = df["os_event"].astype(int)

    # Keep only needed columns
    keep = ["submitter_id", "os_time_days", "os_event"]
    if "pam50_subtype" in df.columns:
        keep.append("pam50_subtype")
    else:
        logger.warning("  PAM50 column not in clinical file — will be absent from survival.csv")

    df = df[keep].reset_index(drop=True)

    logger.info(f"  {len(df)} patients | {df['os_event'].sum()} events "
                f"({df['os_event'].mean():.1%} event rate)")
    return df



def extract_pam50(pam50_path: Path, patient_ids: list[str]) -> pd.Series:
    """
    Extract PAM50 labels from TCGA Clinical Data Resource (CDR) file.
    Liu et al. 2018 Cell — the recommended clinical file for TCGA PanCan Atlas.

    Returns
    -------
    pd.Series  index=submitter_id (12-char), values=str subtype or NaN
    """
    logger.info(f"Extracting PAM50 labels from {pam50_path.name} ...")
    df = pd.read_csv(pam50_path, sep="\t", low_memory=False)
    logger.info(f"  Shape: {df.shape}")
    logger.info(f"  First 15 columns: {list(df.columns)[:15]}")

    # Find patient ID column
    id_col = next(
        (c for c in df.columns if c.lower() in
         ("bcr_patient_barcode", "submitter_id", "patient", "case_id")),
        None
    )
    # Find PAM50 column
    pam50_col = next(
        (c for c in df.columns if "PAM50" in c or "pam50" in c.lower()
         or ("subtype" in c.lower() and "breast" in c.lower())),
        None
    )

    if id_col is None or pam50_col is None:
        logger.warning("  Could not find ID or PAM50 column in CDR file.")
        logger.warning(f"  ID candidates  : {[c for c in df.columns if any(x in c.lower() for x in ('patient','barcode','id'))]}")
        logger.warning(f"  PAM50 candidates: {[c for c in df.columns if any(x in c.lower() for x in ('pam','subtype','molecular'))]}")
        return pd.Series(dtype=str)

    logger.info(f"  ID col: '{id_col}'  |  PAM50 col: '{pam50_col}'")

    df = df[[id_col, pam50_col]].copy()
    df[id_col] = df[id_col].astype(str).str[:12]
    df = df[~df[id_col].duplicated(keep="first")]
    df = df[df[id_col].isin(patient_ids)]
    df = df.rename(columns={id_col: "submitter_id", pam50_col: "pam50_subtype"})
    df = df.set_index("submitter_id")

    pam50_series = df["pam50_subtype"].reindex(patient_ids)
    pam50_series.index.name = "submitter_id"
    pam50_series.name = "pam50_subtype"

    logger.info(f"  Labelled: {pam50_series.notna().sum()}/{len(patient_ids)} patients")
    logger.info(f"  Distribution:\n{pam50_series.dropna().value_counts().to_string()}")
    return pam50_series

def extract_tp53_from_mutation(mutation_path: Path, patient_ids: list[str]) -> pd.Series:
    """
    Extract TP53 binary mutation status from MC3 file.
    Reads in 100k-row chunks to handle the ~500MB file without OOM.

    Returns
    -------
    pd.Series  index=submitter_id (12-char), values=0/1
    """
    logger.info(f"Extracting TP53 status from {mutation_path.name} (chunked read) ...")
    tp53_patients: set[str] = set()

    for chunk in pd.read_csv(mutation_path, sep="\t", chunksize=100_000):
        gene_col = next(
            (c for c in chunk.columns if c.lower() in ("gene", "hugo_symbol")), None
        )
        sample_col = next(
            (c for c in chunk.columns if c.lower() in
             ("sample", "sampleid", "tumor_sample_barcode")), None
        )

        if gene_col is None or sample_col is None:
            logger.warning(f"  Unexpected columns: {list(chunk.columns)[:10]}")
            break

        tp53_chunk = chunk[chunk[gene_col] == "TP53"]
        tp53_patients.update(tp53_chunk[sample_col].str[:12].tolist())

    tp53_series = pd.Series(
        {pid: int(pid in tp53_patients) for pid in patient_ids},
        name="tp53_mutation",
    )
    tp53_series.index.name = "submitter_id"

    n = tp53_series.sum()
    logger.info(f"  TP53 mutated: {n}/{len(patient_ids)} ({n/max(len(patient_ids),1):.1%})")
    return tp53_series


def main(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Download + decompress ─────────────────────────────────────────────────
    if not args.parse_only:
        datasets = {k: v for k, v in XENA_DATASETS.items()
                    if not (args.skip_mutation and k == "mutation")}

        for name, url in datasets.items():
            gz_path  = output_dir / Path(url).name
            tsv_path = gz_path.with_suffix("")   # strip .gz

            if tsv_path.exists():
                logger.info(f"[SKIP] {tsv_path.name} already exists")
                continue

            logger.info(f"Downloading {name} ...")
            download_with_progress(url, gz_path)
            # CDR file from GDC API is plain TSV (not gzipped) despite .gz extension
            if name == "pam50":
                import shutil as _shutil
                _shutil.move(str(gz_path), str(tsv_path))
                logger.info(f"  -> {tsv_path.name}")
            else:
                decompress_gz(gz_path, tsv_path)
                gz_path.unlink()

        logger.info("Downloads complete ✓")

    # ── Parse survival labels ─────────────────────────────────────────────────
    # Try new clinical.tsv first, fall back to old GDC_phenotype.tsv
    clinical_path   = output_dir / "TCGA-BRCA.clinical.tsv"
    phenotype_path  = output_dir / "TCGA-BRCA.GDC_phenotype.tsv"

    if clinical_path.exists():
        survival_df = extract_survival_from_clinical(clinical_path)
    elif phenotype_path.exists():
        logger.info("Using legacy GDC_phenotype.tsv ...")
        survival_df = extract_survival_from_clinical(phenotype_path)
    else:
        logger.error("No clinical/phenotype file found in output_dir. Run without --parse_only first.")
        return

    # ── PAM50 subtype labels ─────────────────────────────────────────────────
    pam50_path = output_dir / "TCGA_phenotype_denseDataOnlyDownload.tsv"
    if pam50_path.exists() and "pam50_subtype" not in survival_df.columns:
        pam50 = extract_pam50(pam50_path, survival_df["submitter_id"].tolist())
        if not pam50.empty:
            survival_df = survival_df.merge(
                pam50.reset_index(), on="submitter_id", how="left"
            )
            logger.info(f"  PAM50 added: {survival_df['pam50_subtype'].notna().sum()} patients labelled")
        else:
            logger.warning("  PAM50 extraction returned empty — check CDR file format")
            survival_df["pam50_subtype"] = None
    elif "pam50_subtype" in survival_df.columns:
        logger.info("  PAM50 already in clinical file")
    else:
        logger.warning("  PAM50 file not downloaded yet — run without --skip_mutation flag or wait")
        survival_df["pam50_subtype"] = None

    # ── TP53 mutation status ──────────────────────────────────────────────────
    mutation_path = output_dir / "mc3.v0.2.8.PUBLIC.xena"
    if mutation_path.exists():
        tp53 = extract_tp53_from_mutation(
            mutation_path, survival_df["submitter_id"].tolist()
        )
        survival_df = survival_df.merge(tp53.reset_index(), on="submitter_id", how="left")
        survival_df["tp53_mutation"] = survival_df["tp53_mutation"].fillna(0).astype(int)
    else:
        logger.warning("Mutation file not found — tp53_mutation set to -1 (unknown)")
        survival_df["tp53_mutation"] = -1

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = output_dir / "survival.csv"
    survival_df.to_csv(out_path, index=False)
    logger.info(f"\nSaved -> {out_path}  ({len(survival_df)} patients)")
    logger.info(f"\nPreview:\n{survival_df.head().to_string()}\n")
    logger.info("download_xena.py complete ✓")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Download TCGA-BRCA data from UCSC Xena")
    parser.add_argument("--output_dir",    default="data/rna")
    parser.add_argument("--skip_mutation", action="store_true",
                        help="Skip the 500MB MC3 mutation file")
    parser.add_argument("--parse_only",    action="store_true",
                        help="Skip download, just parse already-downloaded files")
    parser.add_argument("--skip_pam50",   action="store_true",
                        help="Skip PAM50 phenotype file download")
    main(parser.parse_args())