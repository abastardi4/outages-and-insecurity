"""Canonical constants, Figshare v4 manifest, and study configuration."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DATA_REF_DIR = DATA_DIR / "reference"
DATA_PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# Figshare EAGLE-I v4 manifest: year -> (figshare_file_id, md5, customer_count_col)
EAGLE_I_V4_MANIFEST: dict[int, tuple[int, str, str]] = {
    2019: (42547885, "0ff77af0106486eb7bdc6c5051bd916a", "customers_out"),
    2020: (42547894, "3b1e76e7ff0445da2b9a2fe4819c0e88", "customers_out"),
    2021: (42547891, "b5a5912be793ca22dddcc73ca2c3379d", "customers_out"),
    2022: (42547897, "0cd04f23ac90ec4ec20ce3a63dcfa25a", "customers_out"),
    2023: (44574907, "4ef3f9290884b4151a43333d28f67369", "sum"),
    2024: (53581661, "13183facf56c196c061a238303c87973", "customers_out"),
    2025: (62164877, "cd2feb1282a42fb048cb6885398bc1cc", "customers_out"),
}

# Supplementary ORNL EAGLE-I v4 files: name -> (figshare_file_id, md5)
EAGLE_I_SUPP_MANIFEST: dict[str, tuple[int, str]] = {
    "MCC.csv": (42547708, "7e30d47d44cae46b3342cdabf7c84b7f"),
    "coverage_history.csv": (42547714, "33ef0c8549a95bcc1ef52b61c2463271"),
    "DQI.csv": (42547705, "fca42544e0c3ee4a191985d1c6c19bc4"),
}

FOOD_URL = (
    "https://www.countyhealthrankings.org/sites/default/files/media/document/"
    "analytic_supplement_20260325%5B1%5D.csv"
)
CHR_MARCH_2026_SHA256 = (
    "ba5a8f9565b65afcf103c721f7b0603525ec9fa661d390a1fee229fd1ac1aa91"
)

# Regular monthly SNAP issuance schedule (single statewide date per state)
SNAP_ISSUE_DAY: dict[str, int] = {"NH": 5, "RI": 1, "VT": 1}
STATE_FIPS_PREFIX: dict[str, str] = {"NH": "33", "RI": "44", "VT": "50"}
STUDY_TZ = "America/New_York"
DEFAULT_ANCHOR_HOUR = 6  # 6:00 a.m. Eastern (common study clock)

# USDA FY 2022 Table B.16: 7-day redemption shares (motivating context only)
USDA_7DAY_REDEMPTION_PCT: dict[str, float] = {
    "NH": 46.4,
    "RI": 44.8,
    "VT": 58.4,
    "US": 56.3,
}

# Two-year chronological study window (Oct 2023 - Sep 2025; post-COVID emergency allotments)
SHORT_START_CYCLE = "2023-10"
SHORT_END_CYCLE = "2025-09"
SHORT_TRAIN_END = "2024-08"  # Excludes 2023-10 (Essex VT missing) and 2024-09 (buffer)
SHORT_TEST_START = "2024-10"

# Backward-compatible aliases
BASELINE_START_CYCLE = SHORT_START_CYCLE
BASELINE_END_CYCLE = SHORT_END_CYCLE
BASELINE_TRAIN_END = SHORT_TRAIN_END
BASELINE_TEST_START = SHORT_TEST_START

# Six-year longitudinal study window (Oct 2019 - Sep 2025)
EXTENDED_START_CYCLE = "2019-10"
EXTENDED_END_CYCLE = "2025-09"

PALETTE = {
    "navy": "#183452",
    "teal": "#00796B",
    "orange": "#B94D22",
    "gold": "#C98A1B",
    "purple": "#5E4B8B",
    "slate": "#53677D",
    "light_gray": "#BACAD6",
    "grid_gray": "#D5DFE7",
}
