"""
data/download_wsi.py
─────────────────────
Download TCGA-BRCA UNI2 WSI features with resume support.

Usage:
    python data/download_wsi.py --token hf_xxxx
    python data/download_wsi.py --token hf_xxxx --output_dir D:/omicpath/wsi_features
"""

import argparse
import tarfile
import requests
from pathlib import Path
from tqdm import tqdm

BASE_URL = "https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main"

FILES = [
    "TCGA/TCGA-BRCA_OTHERS.tar.gz",
]


def download_with_resume(url: str, dest: Path, token: str) -> None:
    """Download with byte-range resume support."""
    headers = {"Authorization": f"Bearer {token}"}

    # Check existing file size for resume
    existing = dest.stat().st_size if dest.exists() else 0
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"  Resuming from {existing / 1e9:.2f} GB ...")

    response = requests.get(url, headers=headers, stream=True, timeout=60)

    # 416 = range not satisfiable = file already complete
    if response.status_code == 416:
        print(f"  Already fully downloaded.")
        return

    response.raise_for_status()

    total = int(response.headers.get("content-length", 0)) + existing
    mode  = "ab" if existing > 0 else "wb"

    with open(dest, mode) as f, tqdm(
        desc=dest.name,
        total=total,
        initial=existing,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def main(args):
    out = Path(args.output_dir)
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for f in FILES:
        name     = Path(f).name
        url      = f"{BASE_URL}/{f}"
        tar_path = tmp / name

        print(f"\n{'='*60}")
        print(f"Downloading {name} ...")
        print(f"{'='*60}")

        download_with_resume(url, tar_path, args.token)

        print(f"Extracting {name} → {out} ...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(out)
        print(f"Extraction complete.")

        print(f"Deleting tar ...")
        tar_path.unlink()
        print(f"Deleted. ✓")

    # Flatten all .h5 files into output_dir root
    print("\nFlattening directory structure ...")
    h5_files = [f for f in out.rglob("*.h5") if f.parent != out]
    for f in h5_files:
        dest = out / f.name
        if not dest.exists():
            f.rename(dest)

    total = len(list(out.glob("*.h5")))
    print(f"Done — {total} .h5 files in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--token",      required=True)
    parser.add_argument("--output_dir", default="data/wsi_features")
    main(parser.parse_args())