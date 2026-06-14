"""
National Bridge Inventory (NBI) Data Loader

Parses the FHWA NBI fixed-width ASCII data files and loads
bridge records into PostgreSQL for the compliance agent's
SQL query tool.

Handles:
- Fixed-width column parsing per FHWA Record Format spec
- Data type conversion and validation
- Ground truth compliance label generation
- Batch loading into PostgreSQL
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from loguru import logger


# ===================================================
# NBI Fixed-Width Column Specifications
# Based on FHWA Record Format for NBI ASCII files.
# Format: (start_col, end_col, field_name, dtype)
# Column positions are 1-indexed in the spec.
# ===================================================
NBI_COLUMNS = [
    (1, 3, "state_code", str),
    (4, 18, "structure_number", str),
    (19, 20, "record_type", str),
    (21, 23, "route_prefix", str),
    (24, 28, "service_level", str),
    (29, 34, "route_number", str),
    (35, 36, "direction", str),
    (37, 37, "highway_district", str),
    (38, 40, "county_code", str),
    (41, 45, "place_code", str),
    (46, 63, "features_intersected", str),
    (64, 64, "critical_facility", str),
    (65, 88, "facility_carried", str),
    (89, 96, "location", str),
    (97, 106, "min_vert_clearance", str),
    (107, 107, "kilometerpoint", str),
    (108, 108, "base_highway_network", str),
    (109, 117, "lrs_inventory_route", str),
    (118, 123, "subroute_number", str),
    (124, 131, "latitude", str),
    (132, 140, "longitude", str),
    (141, 141, "bypass_detour_length", str),
    (142, 142, "toll", str),
    (143, 146, "maintenance_responsibility", str),
    (147, 148, "owner", str),
    (149, 149, "functional_class", str),
    (150, 153, "year_built", str),
    (154, 155, "lanes_on", str),
    (156, 157, "lanes_under", str),
    (158, 163, "adt", str),
    (164, 167, "adt_year", str),
    (168, 168, "design_load", str),
    (169, 169, "approach_width", str),
    (170, 170, "bridge_median", str),
    (171, 171, "skew", str),
    (172, 172, "structure_flared", str),
    (173, 173, "bridge_railings", str),
    (174, 174, "transitions", str),
    (175, 175, "approach_guardrail", str),
    (176, 176, "approach_guardrail_ends", str),
    (177, 177, "historical_significance", str),
    (178, 178, "navigation_control", str),
    (179, 184, "navigation_vert_clearance", str),
    (185, 191, "navigation_horiz_clearance", str),
    (192, 192, "open_posted_closed", str),
    (193, 195, "service_on_bridge", str),
    (196, 198, "service_under_bridge", str),
    (199, 201, "structure_kind", str),
    (202, 203, "structure_type", str),
    (204, 205, "approach_kind", str),
    (206, 207, "approach_type", str),
    (208, 212, "main_spans", str),
    (213, 218, "main_span_length", str),
    (219, 222, "approach_spans", str),
    (223, 228, "max_span_length", str),
    (229, 234, "structure_length", str),
    (235, 238, "left_curb_width", str),
    (239, 242, "right_curb_width", str),
    (243, 248, "bridge_roadway_width", str),
    (249, 252, "deck_width", str),
    (253, 253, "vert_clearance_over", str),
    (254, 258, "vert_clearance_under_ref", str),
    (259, 262, "vert_clearance_under", str),
    (263, 266, "lat_clearance_under_ref", str),
    (267, 270, "lat_clearance_under", str),
    (271, 271, "deck_cond", str),
    (272, 272, "superstructure_cond", str),
    (273, 273, "substructure_cond", str),
    (274, 274, "channel_cond", str),
    (275, 275, "culvert_cond", str),
    (276, 276, "operating_rating_method", str),
    (277, 280, "operating_rating", str),
    (281, 281, "inventory_rating_method", str),
    (282, 285, "inventory_rating", str),
    (286, 286, "structural_eval", str),
    (287, 287, "deck_geometry", str),
    (288, 288, "underclearance_eval", str),
    (289, 289, "bridge_posting", str),
    (290, 290, "waterway_adequacy", str),
    (291, 291, "approach_alignment", str),
    (292, 295, "type_of_work", str),
    (296, 296, "work_done_by", str),
    (297, 303, "length_of_improvement", str),
    (304, 307, "inspection_date", str),
    (308, 308, "designated_inspection_freq", str),
    (309, 309, "fracture_critical", str),
    (310, 312, "fracture_critical_date", str),
    (313, 313, "underwater_inspection", str),
    (314, 316, "underwater_date", str),
    (317, 317, "other_special_inspection", str),
    (318, 320, "other_special_date", str),
    (321, 321, "fracture_critical_bridge", str),
    (322, 325, "year_reconstructed", str),
    (326, 329, "deck_structure_type", str),
    (330, 330, "wearing_surface_type", str),
    (331, 331, "membrane_type", str),
    (332, 332, "deck_protection", str),
    (333, 336, "average_daily_truck_traffic", str),
    (337, 337, "national_network", str),
    (338, 338, "pier_protection", str),
    (339, 352, "nbis_bridge_length", str),
    (353, 353, "scour_critical", str),
    (354, 357, "future_adt", str),
    (358, 361, "future_adt_year", str),
    (362, 365, "min_nav_clearance", str),
    (366, 366, "federal_lands_highway", str),
    (367, 367, "year_of_future_adt", str),
    # Sufficiency rating is typically at the end
]

# Simplified column mapping for the fields we actually need
REQUIRED_FIELDS = {
    "state_code": (1, 3),
    "structure_number": (4, 18),
    "county_code": (38, 40),
    "facility_carried": (65, 88),
    "latitude": (124, 131),
    "longitude": (132, 140),
    "functional_class": (149, 149),
    "year_built": (150, 153),
    "lanes_on": (154, 155),
    "adt": (158, 163),
    "design_load": (168, 168),
    "open_posted_closed": (192, 192),
    "deck_cond": (271, 271),
    "superstructure_cond": (272, 272),
    "substructure_cond": (273, 273),
    "channel_cond": (274, 274),
    "culvert_cond": (275, 275),
    "structural_eval": (286, 286),
    "deck_geometry": (287, 287),
    "underclearance": (288, 288),
    "bridge_posting": (289, 289),
    "waterway_adequacy": (290, 290),
    "approach_alignment": (291, 291),
    "inspection_date": (304, 307),
    "fracture_critical": (309, 309),
    "scour_critical": (353, 353),
    "bridge_railings": (173, 173),
    "transitions": (174, 174),
    "approach_guardrail": (175, 175),
    "approach_guardrail_ends": (176, 176),
}


class NBILoader:
    """
    Loads and processes National Bridge Inventory data.

    Handles:
    1. Parsing fixed-width ASCII NBI files
    2. Data cleaning and type conversion
    3. Computing ground-truth compliance labels
    4. Loading into PostgreSQL
    """

    # State FIPS codes mapping
    STATE_NAMES = {
        "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas",
        "06": "California", "08": "Colorado", "09": "Connecticut",
        "10": "Delaware", "11": "District of Columbia", "12": "Florida",
        "13": "Georgia", "15": "Hawaii", "16": "Idaho", "17": "Illinois",
        "18": "Indiana", "19": "Iowa", "20": "Kansas", "21": "Kentucky",
        "22": "Louisiana", "23": "Maine", "24": "Maryland",
        "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
        "28": "Mississippi", "29": "Missouri", "30": "Montana",
        "31": "Nebraska", "32": "Nevada", "33": "New Hampshire",
        "34": "New Jersey", "35": "New Mexico", "36": "New York",
        "37": "North Carolina", "38": "North Dakota", "39": "Ohio",
        "40": "Oklahoma", "41": "Oregon", "42": "Pennsylvania",
        "44": "Rhode Island", "45": "South Carolina", "46": "South Dakota",
        "47": "Tennessee", "48": "Texas", "49": "Utah", "50": "Vermont",
        "51": "Virginia", "53": "Washington", "54": "West Virginia",
        "55": "Wisconsin", "56": "Wyoming", "72": "Puerto Rico",
    }

    def __init__(self):
        pass

    def load_file(self, filepath: str | Path, data_year: Optional[int] = None) -> pd.DataFrame:
        """
        Parse an NBI fixed-width ASCII file into a DataFrame.

        Args:
            filepath: Path to the NBI ASCII file (e.g., DE24.txt for Delaware 2024).
            data_year: Year of the data (extracted from filename if not provided).

        Returns:
            DataFrame with cleaned bridge records.
        """
        filepath = Path(filepath)
        logger.info(f"Loading NBI file: {filepath.name}")

        # Build column spec for pandas fixed-width reader
        colspecs = []
        colnames = []
        for field_name, (start, end) in REQUIRED_FIELDS.items():
            colspecs.append((start - 1, end))  # pandas uses 0-indexed
            colnames.append(field_name)

        # Read fixed-width file
        df = pd.read_fwf(
            filepath,
            colspecs=colspecs,
            names=colnames,
            dtype=str,
            encoding="latin-1",
        )

        # Clean whitespace
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].str.strip()

        # Infer data year from filename if not provided
        if data_year is None:
            # Filename pattern: XX24.txt where XX is state abbreviation
            import re
            year_match = re.search(r"(\d{2})\.txt$", filepath.name)
            if year_match:
                year_suffix = int(year_match.group(1))
                data_year = 2000 + year_suffix if year_suffix < 50 else 1900 + year_suffix

        df["data_year"] = data_year

        # Map state codes to names
        df["state_name"] = df["state_code"].map(self.STATE_NAMES)

        # Type conversions
        df = self._convert_types(df)

        logger.info(f"Loaded {len(df)} bridge records from {filepath.name}")
        return df

    def _convert_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert string fields to appropriate types."""
        # Numeric conversions (with error handling for non-numeric codes)
        numeric_fields = ["year_built", "lanes_on", "adt"]
        for field in numeric_fields:
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors="coerce")

        # Latitude/longitude conversion (stored as DDMMSS.SS format)
        if "latitude" in df.columns:
            df["latitude"] = df["latitude"].apply(self._parse_lat_lon)
        if "longitude" in df.columns:
            df["longitude"] = df["longitude"].apply(self._parse_lat_lon, negate=True)

        return df

    @staticmethod
    def _parse_lat_lon(value: str, negate: bool = False) -> Optional[float]:
        """
        Parse NBI lat/lon format (DDMMSS.SS as integer string) to decimal degrees.
        """
        if not value or value.strip() in ("", "0", "00000000"):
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

    def compute_compliance_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute ground-truth compliance labels from NBI condition ratings.

        Adds columns:
        - is_structurally_deficient: bool
        - is_scour_critical: bool
        - condition_category: "Good" / "Fair" / "Poor"
        - min_condition_rating: int
        """
        def safe_min_condition(row):
            """Get minimum condition rating across deck/super/sub/culvert."""
            ratings = []
            for col in ["deck_cond", "superstructure_cond", "substructure_cond", "culvert_cond"]:
                val = row.get(col)
                if val and val not in ("N", "", " "):
                    try:
                        ratings.append(int(val))
                    except ValueError:
                        pass
            return min(ratings) if ratings else None

        df["min_condition_rating"] = df.apply(safe_min_condition, axis=1)

        # Structurally Deficient: any condition rating ≤ 4
        df["is_structurally_deficient"] = df["min_condition_rating"].apply(
            lambda x: x <= 4 if x is not None else False
        )

        # Condition category
        df["condition_category"] = df["min_condition_rating"].apply(
            lambda x: (
                "Poor" if x is not None and x <= 4
                else "Good" if x is not None and x >= 7
                else "Fair" if x is not None
                else "Unknown"
            )
        )

        # Scour critical: Item 113 ≤ 3
        df["is_scour_critical"] = df["scour_critical"].apply(
            lambda x: int(x) <= 3 if isinstance(x, str) and x.isdigit() else False
        )

        logger.info(
            f"Compliance labels computed: "
            f"{df['is_structurally_deficient'].sum()} SD bridges, "
            f"{df['is_scour_critical'].sum()} scour-critical bridges, "
            f"out of {len(df)} total"
        )

        return df

    def save_ground_truth(self, df: pd.DataFrame, output_path: str | Path):
        """Save ground truth labels for evaluation."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        gt_cols = [
            "state_code", "structure_number", "deck_cond", "superstructure_cond",
            "substructure_cond", "culvert_cond", "scour_critical",
            "min_condition_rating", "is_structurally_deficient",
            "is_scour_critical", "condition_category",
        ]
        gt_df = df[[c for c in gt_cols if c in df.columns]]
        gt_df.to_csv(output_path, index=False)
        logger.info(f"Ground truth saved to {output_path} ({len(gt_df)} records)")

    def summary_statistics(self, df: pd.DataFrame) -> Dict:
        """Generate summary statistics for the loaded NBI data."""
        stats = {
            "total_bridges": len(df),
            "states": df["state_name"].nunique() if "state_name" in df.columns else 0,
            "year_range": f"{df['year_built'].min():.0f}–{df['year_built'].max():.0f}" if "year_built" in df.columns else "N/A",
            "structurally_deficient": int(df["is_structurally_deficient"].sum()) if "is_structurally_deficient" in df.columns else "N/A",
            "sd_percentage": f"{df['is_structurally_deficient'].mean() * 100:.1f}%" if "is_structurally_deficient" in df.columns else "N/A",
            "condition_distribution": df["condition_category"].value_counts().to_dict() if "condition_category" in df.columns else {},
            "avg_adt": f"{df['adt'].mean():,.0f}" if "adt" in df.columns else "N/A",
        }
        return stats
