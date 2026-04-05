"""
data/download_tcga.py
─────────────────────
Download TCGA-BRCA clinical data and survival labels from the NIH GDC portal.

Usage:
    python data/download_tcga.py --output_dir data/clinical

Requirements:
    pip install requests tqdm pandas

GDC API docs: https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── GDC endpoints ────────────────────────────────────────────────────────────
GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT  = "https://api.gdc.cancer.gov/data"
GDC_CASES_ENDPOINT = "https://api.gdc.cancer.gov/cases"

# ── TCGA-BRCA filters ────────────────────────────────────────────────────────
BRCA_CLINICAL_FILTERS = {
    "op": "and",
    "content": [
        {"op": "=", "content": {"field": "cases.project.project_id",   "value": "TCGA-BRCA"}},
        {"op": "=", "content": {"field": "data_type",                  "value": "Clinical Supplement"}},
        {"op": "=", "content": {"field": "data_format",                "value": "BCR XML"}},
    ],
}


def fetch_case_survival(output_dir: Path, max_cases: int = 2000) -> pd.DataFrame:
    """
    Query GDC for TCGA-BRCA case-level survival data (OS time + event).

    Returns a DataFrame with columns:
        submitter_id | os_time_days | os_event | pam50_subtype | tp53_mutation

    Parameters
    ----------
    output_dir : Path
        Directory to save the raw and processed CSVs.
    max_cases : int
        Maximum number of cases to fetch (API pagination).

    Returns
    -------
    pd.DataFrame
    """
    # TODO: implement GDC cases API query
    # Hint: POST to GDC_CASES_ENDPOINT with filters, fields, size, from
    # Fields needed:
    #   - submitter_id
    #   - demographic.vital_status
    #   - demographic.days_to_death
    #   - diagnoses.days_to_last_follow_up
    raise NotImplementedError


def parse_survival_from_clinical_xml(xml_dir: Path) -> pd.DataFrame:
    """
    Parse BCR XML clinical supplements into a survival DataFrame.

    Alternative to API query — useful if you download the clinical bundle
    from the GDC Data Portal UI.

    Parameters
    ----------
    xml_dir : Path
        Directory containing .xml files downloaded from GDC.

    Returns
    -------
    pd.DataFrame
        Same schema as fetch_case_survival().
    """
    # TODO: parse XML files using xml.etree.ElementTree
    # Key tags: <os_status>, <days_to_death>, <days_to_last_followup>
    raise NotImplementedError


def download_file(file_id: str, output_path: Path) -> None:
    """Download a single GDC file by UUID."""
    # TODO: POST to GDC_DATA_ENDPOINT with file_id, stream to disk
    raise NotImplementedError


def main(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching TCGA-BRCA survival labels from GDC...")
    df = fetch_case_survival(output_dir, max_cases=args.max_cases)

    out_path = output_dir / "survival.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df)} patients → {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Download TCGA-BRCA clinical data from GDC")
    parser.add_argument("--output_dir", default="data/clinical")
    parser.add_argument("--max_cases",  type=int, default=2000)
    main(parser.parse_args())
