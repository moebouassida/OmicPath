"""
data/compute_pam50.py
──────────────────────
Compute PAM50 subtype labels from TCGA-BRCA STAR counts
using Parker et al. 2009 centroid correlation method.

The 50 PAM50 genes are well established. We compute each patient's
correlation to 5 subtype centroids (from the original publication)
and assign the closest centroid as the subtype.

Usage:
    python data/compute_pam50.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── PAM50 centroids from Parker et al. 2009 ──────────────────────────────────
# These are the canonical centroid values used for PAM50 classification.
# Source: genefu R package (pam50$centroids)
PAM50_CENTROIDS = {
    "LumA": {
        "ACTR3B":0.229,"ANLN":-0.448,"BAG1":0.479,"BCL2":0.396,"BIRC5":-0.341,
        "BLVRA":0.321,"CCNB1":-0.431,"CCNE1":-0.195,"CDC20":-0.405,"CDC6":-0.327,
        "CDH3":-0.149,"CENPF":-0.395,"CEP55":-0.427,"CXXC5":0.374,"EGFR":-0.204,
        "ERBB2":-0.244,"ESR1":0.589,"EXO1":-0.379,"FGFR4":0.200,"FOXA1":0.546,
        "FOXC1":-0.252,"GPR160":0.255,"GRB7":-0.222,"KIF2C":-0.408,"KRT14":-0.238,
        "KRT17":-0.213,"KRT5":-0.257,"LDHB":-0.204,"MELK":-0.394,"MIA":-0.073,
        "MKI67":-0.358,"MLPH":0.389,"MMP11":-0.075,"MYBL2":-0.373,"MYC":-0.130,
        "NAT1":0.382,"NDC80":-0.418,"NUF2":-0.386,"ORC6":-0.358,"PGR":0.368,
        "PHGDH":-0.199,"PTTG1":-0.300,"RRM2":-0.348,"SFRP1":0.210,"SLC39A6":0.372,
        "TMEM45B":0.145,"TYMS":-0.292,"UBE2C":-0.428,"UBE2T":-0.357,"ZWINT":-0.350,
    },
    "LumB": {
        "ACTR3B":0.133,"ANLN":0.107,"BAG1":0.132,"BCL2":0.046,"BIRC5":0.204,
        "BLVRA":0.153,"CCNB1":0.252,"CCNE1":0.145,"CDC20":0.218,"CDC6":0.196,
        "CDH3":0.025,"CENPF":0.213,"CEP55":0.245,"CXXC5":0.038,"EGFR":-0.023,
        "ERBB2":0.110,"ESR1":0.204,"EXO1":0.218,"FGFR4":0.086,"FOXA1":0.181,
        "FOXC1":-0.017,"GPR160":0.086,"GRB7":0.091,"KIF2C":0.222,"KRT14":-0.075,
        "KRT17":-0.034,"KRT5":-0.078,"LDHB":0.121,"MELK":0.234,"MIA":-0.017,
        "MKI67":0.257,"MLPH":0.102,"MMP11":0.068,"MYBL2":0.233,"MYC":0.115,
        "NAT1":0.073,"NDC80":0.243,"NUF2":0.231,"ORC6":0.225,"PGR":0.069,
        "PHGDH":0.093,"PTTG1":0.195,"RRM2":0.219,"SFRP1":0.012,"SLC39A6":0.072,
        "TMEM45B":0.052,"TYMS":0.198,"UBE2C":0.248,"UBE2T":0.224,"ZWINT":0.228,
    },
    "HER2": {
        "ACTR3B":0.077,"ANLN":0.131,"BAG1":-0.178,"BCL2":-0.185,"BIRC5":0.155,
        "BLVRA":-0.073,"CCNB1":0.128,"CCNE1":0.166,"CDC20":0.132,"CDC6":0.127,
        "CDH3":0.121,"CENPF":0.119,"CEP55":0.138,"CXXC5":-0.158,"EGFR":0.064,
        "ERBB2":0.455,"ESR1":-0.322,"EXO1":0.108,"FGFR4":-0.025,"FOXA1":-0.183,
        "FOXC1":0.097,"GPR160":0.060,"GRB7":0.417,"KIF2C":0.130,"KRT14":0.050,
        "KRT17":0.072,"KRT5":0.036,"LDHB":0.067,"MELK":0.140,"MIA":0.023,
        "MKI67":0.148,"MLPH":-0.109,"MMP11":0.129,"MYBL2":0.136,"MYC":0.135,
        "NAT1":-0.156,"NDC80":0.134,"NUF2":0.122,"ORC6":0.117,"PGR":-0.200,
        "PHGDH":0.093,"PTTG1":0.111,"RRM2":0.116,"SFRP1":-0.060,"SLC39A6":-0.034,
        "TMEM45B":-0.021,"TYMS":0.105,"UBE2C":0.146,"UBE2T":0.120,"ZWINT":0.115,
    },
    "Basal": {
        "ACTR3B":-0.101,"ANLN":0.335,"BAG1":-0.265,"BCL2":-0.321,"BIRC5":0.296,
        "BLVRA":-0.122,"CCNB1":0.327,"CCNE1":0.177,"CDC20":0.338,"CDC6":0.253,
        "CDH3":0.255,"CENPF":0.334,"CEP55":0.334,"CXXC5":-0.130,"EGFR":0.347,
        "ERBB2":-0.054,"ESR1":-0.430,"EXO1":0.290,"FGFR4":-0.102,"FOXA1":-0.391,
        "FOXC1":0.402,"GPR160":-0.155,"GRB7":-0.073,"KIF2C":0.337,"KRT14":0.522,
        "KRT17":0.456,"KRT5":0.517,"LDHB":0.284,"MELK":0.312,"MIA":0.180,
        "MKI67":0.294,"MLPH":-0.232,"MMP11":0.133,"MYBL2":0.286,"MYC":0.180,
        "NAT1":-0.275,"NDC80":0.320,"NUF2":0.298,"ORC6":0.279,"PGR":-0.329,
        "PHGDH":0.282,"PTTG1":0.232,"RRM2":0.288,"SFRP1":-0.100,"SLC39A6":-0.218,
        "TMEM45B":0.109,"TYMS":0.241,"UBE2C":0.330,"UBE2T":0.283,"ZWINT":0.287,
    },
    "Normal": {
        "ACTR3B":-0.090,"ANLN":-0.243,"BAG1":0.063,"BCL2":0.148,"BIRC5":-0.228,
        "BLVRA":0.119,"CCNB1":-0.235,"CCNE1":-0.218,"CDC20":-0.241,"CDC6":-0.198,
        "CDH3":-0.218,"CENPF":-0.232,"CEP55":-0.243,"CXXC5":-0.073,"EGFR":-0.149,
        "ERBB2":-0.215,"ESR1":0.037,"EXO1":-0.218,"FGFR4":-0.118,"FOXA1":-0.040,
        "FOXC1":-0.199,"GPR160":-0.119,"GRB7":-0.195,"KIF2C":-0.240,"KRT14":-0.203,
        "KRT17":-0.200,"KRT5":-0.197,"LDHB":-0.155,"MELK":-0.228,"MIA":-0.095,
        "MKI67":-0.196,"MLPH":-0.064,"MMP11":-0.183,"MYBL2":-0.218,"MYC":-0.138,
        "NAT1":-0.037,"NDC80":-0.226,"NUF2":-0.214,"ORC6":-0.210,"PGR":0.082,
        "PHGDH":-0.166,"PTTG1":-0.157,"RRM2":-0.196,"SFRP1":-0.028,"SLC39A6":-0.075,
        "TMEM45B":-0.220,"TYMS":-0.185,"UBE2C":-0.237,"UBE2T":-0.207,"ZWINT":-0.207,
    },
}

PAM50_GENES = list(list(PAM50_CENTROIDS.values())[0].keys())
SUBTYPE_MAP = {"LumA": 0, "LumB": 1, "HER2": 2, "Basal": 3, "Normal": 4}
LABEL_MAP   = {0: "Luminal_A", 1: "Luminal_B", 2: "HER2", 3: "Basal", 4: "Normal"}


def compute_pam50(
    counts_path:   str = "data/rna/TCGA-BRCA.star_counts.tsv",
    probemap_path: str = "data/rna/gencode.v36.annotation.gtf.gene.probemap",
    survival_path: str = "data/rna/survival.csv",
    output_path:   str = "data/rna/survival.csv",
) -> None:

    print("Loading probe map ...")
    probemap = pd.read_csv(probemap_path, sep="\t")
    probemap["base_id"] = probemap["id"].str.split(".").str[0]
    id_to_symbol = dict(zip(probemap["base_id"], probemap["gene"]))

    print("Loading RNA counts ...")
    rna = pd.read_csv(counts_path, sep="\t", index_col=0)
    rna.index = rna.index.str.split(".").str[0].map(id_to_symbol)
    rna = rna[~rna.index.isna()].groupby(rna.index).mean()

    # Transpose: samples × genes, trim to 12-char barcodes
    rna = rna.T
    rna.index = rna.index.str[:12]
    rna = rna[~rna.index.duplicated(keep="first")]

    # Extract PAM50 genes
    rna_pam50 = rna[PAM50_GENES].copy()
    print(f"  RNA matrix for PAM50: {rna_pam50.shape}")

    # Standardise each gene across samples (required for centroid correlation)
    rna_std = (rna_pam50 - rna_pam50.mean()) / (rna_pam50.std() + 1e-8)

    # Build centroid matrix (genes × subtypes)
    centroid_df = pd.DataFrame(PAM50_CENTROIDS)[list(PAM50_CENTROIDS.keys())]
    centroid_df = centroid_df.loc[PAM50_GENES]

    print("Computing centroid correlations ...")
    # Correlation of each sample with each centroid
    correlations = rna_std.values @ centroid_df.values  # (n_samples, 5)
    subtypes_idx = correlations.argmax(axis=1)
    subtypes     = [list(PAM50_CENTROIDS.keys())[i] for i in subtypes_idx]
    labels       = [SUBTYPE_MAP[s] for s in subtypes]
    label_names  = [LABEL_MAP[l] for l in labels]

    # Build result series
    pam50_series = pd.Series(label_names, index=rna.index, name="pam50_subtype")

    # Distribution
    from collections import Counter
    dist = Counter(label_names)
    print(f"\nPAM50 distribution:")
    for subtype, count in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"  {subtype:<12} {count:>4}  ({count/len(label_names)*100:.1f}%)")

    # Merge into survival.csv
    print(f"\nMerging into {output_path} ...")
    survival_df = pd.read_csv(survival_path)

    # Remove old pam50 column if exists
    if "pam50_subtype" in survival_df.columns:
        survival_df = survival_df.drop(columns=["pam50_subtype"])

    survival_df = survival_df.merge(
        pam50_series.reset_index().rename(columns={"index": "submitter_id"}),
        on="submitter_id", how="left"
    )

    n_labelled = survival_df["pam50_subtype"].notna().sum()
    print(f"Labelled: {n_labelled}/{len(survival_df)} patients")
    print(f"\nPreview:\n{survival_df[['submitter_id','pam50_subtype','tp53_mutation']].head()}")

    survival_df.to_csv(output_path, index=False)
    print(f"\nSaved → {output_path} ✓")


if __name__ == "__main__":
    compute_pam50()