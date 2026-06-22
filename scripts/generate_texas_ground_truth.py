"""
Generate ground truth compliance labels for the Texas 2023 NBI dataset.

The Texas file is in CSV/delimited format (different from DE's fixed-width).
This script reads it directly with pandas and computes the same compliance
labels used for the Delaware evaluation.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger


def load_texas_csv(filepath: str | Path) -> pd.DataFrame:
    """Load Texas NBI CSV file with FHWA delimited format."""
    filepath = Path(filepath)
    logger.info(f"Loading Texas NBI CSV: {filepath.name}")

    df = pd.read_csv(filepath, dtype=str, low_memory=False)

    # Map FHWA column names to our internal names
    column_map = {
        "STATE_CODE_001": "state_code",
        "STRUCTURE_NUMBER_008": "structure_number",
        "COUNTY_CODE_003": "county_code",
        "FEATURES_DESC_006A": "facility_carried",
        "LAT_016": "latitude",
        "LONG_017": "longitude",
        "FUNCTIONAL_CLASS_026": "functional_class",
        "YEAR_BUILT_027": "year_built",
        "TRAFFIC_LANES_ON_028A": "lanes_on",
        "ADT_029": "adt",
        "DESIGN_LOAD_031": "design_load",
        "OPEN_CLOSED_POSTED_041": "open_posted_closed",
        "DECK_COND_058": "deck_cond",
        "SUPERSTRUCTURE_COND_059": "superstructure_cond",
        "SUBSTRUCTURE_COND_060": "substructure_cond",
        "CULVERT_COND_062": "culvert_cond",
        "STRUCTURAL_EVAL_067": "structural_eval",
        "DECK_GEOMETRY_EVAL_068": "deck_geometry",
        "POSTING_EVAL_070": "bridge_posting",
        "SCOUR_CRITICAL_113": "scour_critical",
        "BRIDGE_CONDITION": "bridge_condition",
        "LOWEST_RATING": "lowest_rating",
    }

    # Only keep columns that exist in the file
    existing_cols = {k: v for k, v in column_map.items() if k in df.columns}
    df = df[list(existing_cols.keys())].rename(columns=existing_cols)

    # Strip whitespace
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()

    # Clean structure numbers (remove quotes)
    df["structure_number"] = df["structure_number"].str.strip("'\"")

    logger.info(f"Loaded {len(df)} bridge records from {filepath.name}")
    return df


def compute_compliance_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract ground-truth compliance labels directly from InfoBridge columns
    (BRIDGE_CONDITION and LOWEST_RATING) to avoid circular evaluation.
    """
    # map BRIDGE_CONDITION 'P' -> Structurally Deficient (True)
    df["is_structurally_deficient"] = df["bridge_condition"] == "P"

    # map BRIDGE_CONDITION to condition categories
    df["condition_category"] = df["bridge_condition"].map({
        "G": "Good",
        "F": "Fair",
        "P": "Poor"
    }).fillna("Unknown")

    # use LOWEST_RATING directly
    df["min_condition_rating"] = pd.to_numeric(df["lowest_rating"], errors="coerce")

    # Scour critical: Item 113 ≤ 3
    df["is_scour_critical"] = df["scour_critical"].apply(
        lambda x: int(str(x).strip()) <= 3 if pd.notna(x) and str(x).strip().isdigit() else False
    )

    logger.info(
        f"Compliance labels extracted from InfoBridge: "
        f"{df['is_structurally_deficient'].sum()} SD bridges, "
        f"{df['is_scour_critical'].sum()} scour-critical, "
        f"out of {len(df)} total"
    )

    return df


def main():
    tx_file = project_root / "data/nbi/tx23.txt"
    output_path = project_root / "data/ground_truth/tx23_ground_truth.csv"

    if not tx_file.exists():
        logger.error(f"Texas NBI file not found: {tx_file}")
        sys.exit(1)

    # Load and compute
    df = load_texas_csv(tx_file)
    df = compute_compliance_labels(df)

    # Save ground truth
    gt_cols = [
        "state_code", "structure_number", "deck_cond", "superstructure_cond",
        "substructure_cond", "culvert_cond", "scour_critical",
        "min_condition_rating", "is_structurally_deficient",
        "is_scour_critical", "condition_category",
    ]
    gt_df = df[[c for c in gt_cols if c in df.columns]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gt_df.to_csv(output_path, index=False)

    logger.info(f"Ground truth saved to {output_path} ({len(gt_df)} records)")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("TEXAS 2023 NBI GROUND TRUTH SUMMARY")
    print("=" * 60)
    print(f"Total bridges:              {len(df)}")
    print(f"Structurally Deficient:     {df['is_structurally_deficient'].sum()} "
          f"({df['is_structurally_deficient'].mean()*100:.1f}%)")
    print(f"Scour Critical:             {df['is_scour_critical'].sum()} "
          f"({df['is_scour_critical'].mean()*100:.1f}%)")
    print(f"\nCondition Distribution:")
    print(df["condition_category"].value_counts().to_string())
    print("=" * 60)


if __name__ == "__main__":
    main()
