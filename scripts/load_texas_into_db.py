import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.database import DatabaseManager

def parse_lat_lon(value, negate=False):
    if not value or pd.isna(value) or str(value).strip() in ("", "0", "00000000"):
        return None
    try:
        val = float(value)
        degrees = int(val / 1_000_000)
        minutes = int((val % 1_000_000) / 10_000)
        seconds = (val % 10_000) / 100
        decimal = degrees + minutes / 60 + seconds / 3600
        return -decimal if negate else decimal
    except (ValueError, TypeError):
        return None

def main():
    print("Initializing Database Manager...")
    db = DatabaseManager()
    
    tx_file = project_root / "data/nbi/tx23.txt"
    if not tx_file.exists():
        print(f"Texas NBI file not found at: {tx_file}")
        return

    print(f"Loading Texas NBI data from {tx_file}...")
    df = pd.read_csv(tx_file, dtype=str, low_memory=False)
    
    print("Mapping columns...")
    column_map = {
        "STATE_CODE_001": "state_code",
        "STRUCTURE_NUMBER_008": "structure_number",
        "FACILITY_CARRIED_007": "facility_carried",
        "COUNTY_CODE_003": "county_code",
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
        "CHANNEL_COND_061": "channel_cond",
        "CULVERT_COND_062": "culvert_cond",
        "STRUCTURAL_EVAL_067": "structural_eval",
        "DECK_GEOMETRY_EVAL_068": "deck_geometry",
        "UNDCLRENCE_EVAL_069": "underclearance",
        "POSTING_EVAL_070": "bridge_posting",
        "WATERWAY_EVAL_071": "waterway_adequacy",
        "APPR_ROAD_EVAL_072": "approach_alignment",
        "RAILINGS_036A": "bridge_railings",
        "TRANSITIONS_036B": "transitions",
        "APPR_RAIL_036C": "approach_guardrail",
        "APPR_RAIL_END_036D": "approach_guardrail_ends",
        "DATE_OF_INSPECT_090": "inspection_date",
        "SCOUR_CRITICAL_113": "scour_critical",
        "FRACTURE_092A": "fracture_critical",
    }
    
    # Rename and select
    df_mapped = df[list(column_map.keys())].rename(columns=column_map)
    
    # Clean whitespace and truncate VARCHAR(1) columns
    varchar1_cols = [
        "deck_cond", "superstructure_cond", "substructure_cond", "channel_cond", "culvert_cond",
        "structural_eval", "deck_geometry", "underclearance", "bridge_posting", "waterway_adequacy",
        "approach_alignment", "bridge_railings", "transitions", "approach_guardrail", "approach_guardrail_ends",
        "open_posted_closed", "scour_critical", "fracture_critical"
    ]
    
    print("Cleaning values and formatting types...")
    for col in df_mapped.columns:
        if col in varchar1_cols:
            df_mapped[col] = df_mapped[col].apply(
                lambda x: str(x).strip()[0] if pd.notna(x) and str(x).strip() not in ("", "nan") else None
            )
        else:
            df_mapped[col] = df_mapped[col].apply(
                lambda x: str(x).strip() if pd.notna(x) and str(x).strip() not in ("", "nan") else None
            )
    
    # Clean structure number
    df_mapped["structure_number"] = df_mapped["structure_number"].str.strip("'\"")
    
    # Data conversions
    df_mapped["year_built"] = pd.to_numeric(df_mapped["year_built"], errors="coerce")
    df_mapped["lanes_on"] = pd.to_numeric(df_mapped["lanes_on"], errors="coerce")
    df_mapped["adt"] = pd.to_numeric(df_mapped["adt"], errors="coerce")
    
    # Coordinates mapping (the values in CSV are already DDMMSS.SS format)
    df_mapped["latitude"] = df_mapped["latitude"].apply(parse_lat_lon)
    df_mapped["longitude"] = df_mapped["longitude"].apply(parse_lat_lon, negate=True)
    
    df_mapped["data_year"] = 2023
    df_mapped["state_name"] = "Texas"
    df_mapped["sufficiency_rating"] = None
    
    required_cols = [
        "state_code", "structure_number", "facility_carried", "county_code", "latitude", "longitude",
        "functional_class", "year_built", "lanes_on", "adt", "design_load", "open_posted_closed",
        "deck_cond", "superstructure_cond", "substructure_cond", "channel_cond", "culvert_cond",
        "structural_eval", "deck_geometry", "underclearance", "bridge_posting", "waterway_adequacy",
        "approach_alignment", "bridge_railings", "transitions", "approach_guardrail", "approach_guardrail_ends",
        "inspection_date", "scour_critical", "fracture_critical", "sufficiency_rating", "data_year", "state_name"
    ]
    
    # Make sure all columns are present and ordered
    for col in required_cols:
        if col not in df_mapped.columns:
            df_mapped[col] = None
            
    df_to_insert = df_mapped[required_cols].astype(object)
    df_to_insert = df_to_insert.where(pd.notna(df_to_insert), None)
    
    # Check if Texas bridges already exist
    with db.conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM nbi_bridges WHERE state_code = '48' OR state_code = '480';")
        existing_tx_count = cur.fetchone()[0]
        
    if existing_tx_count > 0:
        print(f"Texas bridges already exist in database ({existing_tx_count} records). Deleting them first...")
        with db.conn.cursor() as cur:
            cur.execute("DELETE FROM nbi_bridges WHERE state_code = '48' OR state_code = '480';")
            db.conn.commit()
            
    print(f"Inserting {len(df_to_insert)} Texas bridge records into nbi_bridges...")
    inserted = db.insert_bridges(df_to_insert)
    print(f"Successfully loaded {inserted} Texas bridges into database!")

if __name__ == "__main__":
    main()
