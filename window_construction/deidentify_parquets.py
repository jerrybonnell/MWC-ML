import argparse
import hashlib
import os
import glob
import pandas as pd
import numpy as np


def build_crosswalk(parquet_files):
    all_mrns = set()
    for f in parquet_files:
        df = pd.read_parquet(f, columns=["MRN"])
        all_mrns.update(df["MRN"].astype(str).unique())
    
    all_mrns = sorted(all_mrns) 
    rng = np.random.default_rng(seed=2025)
    # shuffle so pseudo-IDs aren't ordered by MRN
    indices = rng.permutation(len(all_mrns))
    
    crosswalk = pd.DataFrame({
        "MRN": all_mrns,
        "pseudo_id": [f"PID_{idx:06d}" for idx in indices],
    })
    return crosswalk


def deidentify_file(filepath, crosswalk_map, output_dir):
    """Replace MRN column and write to output directory."""
    df = pd.read_parquet(filepath)
    
    if "MRN" not in df.columns:
        print(f"  SKIP (no MRN column): {filepath}")
        return
    
    df["MRN"] = df["MRN"].astype(str).map(crosswalk_map)
    
    unmapped = df["MRN"].isna().sum()
    if unmapped > 0:
        print(f"  WARNING: {unmapped} unmapped MRNs in {filepath}")
    
    out_path = os.path.join(output_dir, os.path.basename(filepath))
    df.to_parquet(out_path, index=False)
    print(f"  Wrote {out_path} ({len(df):,} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True,
                        help="Directory with original parquet files")
    parser.add_argument("--output_dir", required=True,
                        help="Directory for de-identified output")
    parser.add_argument("--crosswalk_path", default="mrn_crosswalk.csv",
                        help="Where to save the MRN↔pseudo-ID mapping (keep secure)")
    parser.add_argument("--pattern", default="*.parquet",
                        help="Glob pattern for input files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not parquet_files:
        print(f"No files matching {args.pattern} in {args.input_dir}")
        return

    print(f"Found {len(parquet_files)} parquet files")

    print("Building MRN crosswalk...")
    crosswalk = build_crosswalk(parquet_files)
    crosswalk.to_csv(args.crosswalk_path, index=False)
    print(f"Crosswalk saved to {args.crosswalk_path} ({len(crosswalk):,} patients)")

    crosswalk_map = dict(zip(crosswalk["MRN"], crosswalk["pseudo_id"]))

    for f in parquet_files:
        deidentify_file(f, crosswalk_map, args.output_dir)


if __name__ == "__main__":
    main()