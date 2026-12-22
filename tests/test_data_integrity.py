"""Data integrity, missingness preservation, strict JSON, and Python 3.10+ notebook tests."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from snap_outage.config import DATA_PROC_DIR, DATA_REF_DIR, REPO_ROOT, RESULTS_DIR
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import audit_peaks_above_mcc, compare_weeks, load_weeks


@pytest.mark.parametrize(
    "filename,expected_cycles",
    [
        ("county_weeks_2023_2025.csv", 24),
        ("county_weeks_2023_2025_midnight.csv", 24),
        ("county_weeks_2019_2025.csv", 72),
        ("county_weeks_2019_2025_midnight.csv", 72),
    ],
)
def test_panel_invariants(filename: str, expected_cycles: int) -> None:
    df = load_weeks(DATA_PROC_DIR / filename)
    assert df["fips"].nunique() == 29
    assert df["cycle"].nunique() == expected_cycles
    assert len(df) == 29 * expected_cycles * 4
    assert not df.duplicated(["fips", "cycle", "week"]).any()
    assert df["week_n"].between(0, 672).all()
    assert df["first72_n"].between(0, 288).all()
    assert df["day1_n"].between(0, 96).all()
    assert (df["week_n"] >= df["first72_n"]).all()
    # Unreported weeks must remain NaN (never imputed as zero); recorded readings stay numeric
    assert df.loc[df["week_n"] == 0, "week_ch"].isna().all()
    assert df.loc[df["week_n"] > 0, "week_ch"].notna().all()
    assert (df["week_ch"].dropna() >= 0).all()
    # Exact 168 elapsed UTC hours between consecutive weeks within every county-cycle
    starts = pd.to_datetime(df["start_utc"], utc=True)
    for (_, _), grp in df.assign(ts=starts).groupby(["fips", "cycle"]):
        diffs = grp.sort_values("week")["ts"].diff().dropna()
        assert (diffs == pd.Timedelta(hours=168)).all()


def test_february_2021_caledonia_missing_record_preserved() -> None:
    df = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    row = df[(df["fips"] == "50005") & (df["cycle"] == "2021-02") & (df["week"] == 1)]
    assert len(row) == 1
    rec = row.iloc[0]
    assert int(rec["week_n"]) == 0
    assert int(rec["blank_rows"]) == 1
    assert pd.isna(rec["week_ch"])
    assert not bool(rec["matched4"])


def test_full_vs_matched_snapshot_counts_and_audits() -> None:
    w2 = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    w6 = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    ref = load_reference_counties()

    assert int(w2["week_n"].sum()) == 418_373
    assert int(w2.loc[w2["matched4"], "week_n"].sum()) == 416_959
    assert int(w6["week_n"].sum()) == 1_173_130
    assert int(w6.loc[w6["matched4"], "week_n"].sum()) == 1_167_769
    assert int(((w6["matched4"]) & (w6["week_n"] == 1)).sum()) == 18
    assert len(compare_weeks(w6)) == 2045

    peaks = audit_peaks_above_mcc(w6, ref)
    assert len(peaks) == 9
    assert (peaks["week_peak"] > peaks["customers_modeled"]).all()

    storm_audit = pd.read_csv(DATA_REF_DIR / "storm_week_slot_audit.csv", dtype={"fips": str})
    prov = storm_audit[(storm_audit["fips"] == "44007") & (storm_audit["cycle"] == "2025-07")]
    assert len(prov) == 1
    p = prov.iloc[0]
    assert int(p["numeric_slots"]) == 488
    assert int(p["blank_slots"]) == 39
    assert int(p["absent_slots"]) == 145
    assert int(p["longest_absent_slots"]) == 44
    assert int(p["longest_blank_slots"]) == 39
    assert int(p["longest_repeated_peak_slots"]) == 15
    assert float(p["peak_ch_share_pct"]) == pytest.approx(42.2490, abs=1e-3)


def test_strict_json_and_csv_agreement() -> None:
    summary_path = RESULTS_DIR / "summary.json"
    raw = summary_path.read_text(encoding="utf-8")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {token}")

    data = json.loads(raw, parse_constant=_reject_constant)
    assert data["solver"]["solver"] == "gurobi"
    assert "provenance" in data and "input_sha256" in data["provenance"]

    # Oracle inapplicable win counts must be JSON null (None), never NaN
    oracle_row = next(r for r in data["rolling_5yr_abs"] if r["rule"] == "Ex-post Oracle")
    assert oracle_row["years_co_best"] is None
    assert oracle_row["years_outright_best"] is None
    assert oracle_row["years_split_credit"] is None

    # Cross-check JSON vs committed CSV
    csv_abs = pd.read_csv(RESULTS_DIR / "rolling_5yr_summary_abs.csv").set_index("rule")
    for rec in data["rolling_5yr_abs"]:
        assert rec["pooled_coverage_pct"] == pytest.approx(
            float(csv_abs.loc[rec["rule"], "pooled_coverage_pct"]), rel=1e-10
        )
        assert rec["n_scored"] == int(csv_abs.loc[rec["rule"], "n_scored"])


def test_notebook_python_310_311_compatible_syntax() -> None:
    nb_path = REPO_ROOT / "notebooks" / "SNAP_Outage_Study.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                seg = ast.get_source_segment(src, node) or ""
                m = re.match(r"^[fFrRbBuU]+('''|\"\"\"|'|\")", seg)
                if not m:
                    continue
                quote = m.group(1)
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        expr_seg = ast.get_source_segment(src, val.value) or ""
                        assert "\\" not in expr_seg, f"cell_{idx}: backslash in f-string expr"
                        if len(quote) == 1:
                            assert quote not in expr_seg, (
                                f"cell_{idx}: reused quote {quote!r} inside f-string expr"
                            )
