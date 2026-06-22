import os
import sys
from pathlib import Path
import pandas as pd
from loguru import logger

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.database import DatabaseManager

def main():
    logger.info("Initializing Database Manager...")
    db = DatabaseManager()
    
    # We will select 50 edge cases from the database.
    # Group 1: Borderline condition with culvert = N (15 bridges)
    # Group 2: Posting discrepancy (open_posted_closed = 'P' but bridge_posting = '5') (15 bridges)
    # Group 3: Borderline scour critical (scour_critical = '3' or '4') (10 bridges)
    # Group 4: Mixed high/low ratings (e.g. deck = 8, sub = 4) (10 bridges)
    
    edge_cases = []
    
    # 1. Borderline condition with culvert = N (15 bridges)
    query_g1 = """
        SELECT state_code, structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, scour_critical, open_posted_closed, bridge_posting
        FROM nbi_bridges
        WHERE culvert_cond = 'N' AND (deck_cond IN ('4', '5') OR superstructure_cond IN ('4', '5') OR substructure_cond IN ('4', '5'))
        LIMIT 15
    """
    g1_bridges = db.query_bridges(query_g1)
    for b in g1_bridges:
        b["group"] = "borderline_culvert_N"
        edge_cases.append(b)
        
    # 2. Posting discrepancy (15 bridges)
    query_g2 = """
        SELECT state_code, structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, scour_critical, open_posted_closed, bridge_posting
        FROM nbi_bridges
        WHERE open_posted_closed = 'P' AND bridge_posting = '5'
        LIMIT 15
    """
    g2_bridges = db.query_bridges(query_g2)
    for b in g2_bridges:
        b["group"] = "posting_discrepancy"
        edge_cases.append(b)
        
    # 3. Borderline scour critical (10 bridges)
    query_g3 = """
        SELECT state_code, structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, scour_critical, open_posted_closed, bridge_posting
        FROM nbi_bridges
        WHERE scour_critical IN ('3', '4')
        LIMIT 10
    """
    g3_bridges = db.query_bridges(query_g3)
    for b in g3_bridges:
        b["group"] = "borderline_scour"
        edge_cases.append(b)
        
    # 4. Mixed high/low ratings (10 bridges)
    query_g4 = """
        SELECT state_code, structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, scour_critical, open_posted_closed, bridge_posting
        FROM nbi_bridges
        WHERE deck_cond IN ('7', '8', '9') AND superstructure_cond IN ('7', '8', '9') AND substructure_cond = '4'
        LIMIT 10
    """
    g4_bridges = db.query_bridges(query_g4)
    for b in g4_bridges:
        b["group"] = "mixed_ratings"
        edge_cases.append(b)
        
    df = pd.DataFrame(edge_cases)
    
    # Calculate ground truth compliance labels
    def get_min_cond(row):
        ratings = []
        for col in ["deck_cond", "superstructure_cond", "substructure_cond", "culvert_cond"]:
            val = row.get(col)
            if val and val not in ("N", "", " ", "nan", "None"):
                try:
                    ratings.append(int(val))
                except ValueError:
                    pass
        return min(ratings) if ratings else None
        
    df["min_condition_rating"] = df.apply(get_min_cond, axis=1)
    df["is_structurally_deficient"] = df["min_condition_rating"].apply(lambda x: x <= 4 if x is not None else False)
    
    df["is_scour_critical"] = df["scour_critical"].apply(
        lambda x: int(str(x).strip()) <= 3 if pd.notna(x) and str(x).strip().isdigit() else False
    )
    
    df["condition_category"] = df["min_condition_rating"].apply(
        lambda x: "Poor" if x is not None and x <= 4 else ("Good" if x is not None and x >= 7 else "Fair")
    )
    
    output_path = project_root / "data/ground_truth/edge_cases.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logger.info(f"Edge case benchmark dataset saved to {output_path} ({len(df)} records)")
    print(f"Total edge case bridges: {len(df)}")
    print(df["group"].value_counts())

if __name__ == "__main__":
    main()
