"""Data integrity, missingness preservation, strict JSON, provenance, and Py3.10+ notebook tests."""

from __future__ import annotations

import ast
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from snap_outage.cli import validate_reference_panel_agreement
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
    assert df.loc[df["week_n"] == 0, "week_ch"].isna().all()
    assert df.loc[df["week_n"] > 0, "week_ch"].notna().all()
    assert (df["week_ch"].dropna() >= 0).all()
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


def test_common_date_panel_matches_state_schedule_and_reference_agreement() -> None:
    ref = load_reference_counties()
    w2 = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    w6 = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    validate_reference_panel_agreement(ref, w2, w6)

    bad_ref = ref.copy()
    bad_ref.loc[0, "food_pct"] = 99.9
    with pytest.raises(ValueError, match="food_pct mismatch"):
        validate_reference_panel_agreement(bad_ref, w2, w6)

    cd = pd.read_csv(DATA_PROC_DIR / "common_date_windows_2019_2025.csv", dtype={"fips": str})
    cd["fips"] = cd["fips"].str.zfill(5)
    cd_s = cd.sort_values(["fips", "cycle"]).reset_index(drop=True)
    p_w1 = w6[w6["week"] == 1][["fips", "cycle", "week_ch"]].sort_values(["fips", "cycle"]).reset_index(drop=True)
    np.testing.assert_allclose(
        cd_s["state_schedule_w1_ch"].to_numpy(dtype=float),
        p_w1["week_ch"].to_numpy(dtype=float),
        atol=0.0,
        rtol=0.0,
        equal_nan=True,
    )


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
    assert len(storm_audit) == 13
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


def test_strict_json_provenance_all_13_storms_and_csv_agreement() -> None:
    summary_path = RESULTS_DIR / "summary.json"
    raw = summary_path.read_text(encoding="utf-8")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {token}")

    data = json.loads(raw, parse_constant=_reject_constant)
    assert data["solver"]["solver"] == "gurobi"
    prov = data["provenance"]
    assert isinstance(prov["source_sha256"], str) and len(prov["source_sha256"]) == 64
    hashes = prov["input_sha256"]
    assert "storm_week_slot_audit.csv" in hashes
    assert "common_date_windows_2019_2025.csv" in hashes
    for fname, expected in hashes.items():
        found = list((REPO_ROOT / "data").glob(f"*/{fname}"))
        assert len(found) == 1
        assert hashlib.sha256(found[0].read_bytes()).hexdigest() == expected

    # All 13 storm audit rows must be present in summary.json including Providence Jul 2025
    storms = data["storm_week_slot_audit"]
    assert len(storms) == 13
    prov_rows = [r for r in storms if str(r["fips"]) == "44007" and r["cycle"] == "2025-07"]
    assert len(prov_rows) == 1
    assert int(prov_rows[0]["numeric_slots"]) == 488
    assert int(prov_rows[0]["blank_slots"]) == 39
    assert int(prov_rows[0]["absent_slots"]) == 145
    assert int(prov_rows[0]["longest_absent_slots"]) == 44

    # Oracle inapplicable win counts must be JSON null (None), never NaN
    oracle_row = next(r for r in data["rolling_5yr_abs"] if r["rule"] == "Ex-post Oracle")
    assert oracle_row["years_co_best"] is None
    assert oracle_row["years_outright_best"] is None
    assert oracle_row["years_split_credit"] is None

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
