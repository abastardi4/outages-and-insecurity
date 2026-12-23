"""Data preparation pipeline for EAGLE-I v4, County Health Rankings, and ORNL supplements.

Supports:
1. --rebuild-reference: Downloads and checksum-verifies ORNL MCC.csv, coverage_history.csv,
   DQI.csv, and March 2026 County Health Rankings food insecurity data into data/reference/.
2. --stream: Streams annual EAGLE-I v4 CSVs directly from Figshare over HTTPS (requires
   curl), verifies every published MD5 checksum on the fly, and writes compact NH/RI/VT
   county-week panels without retaining multi-GB raw CSVs.
3. --local-dir / --cached-gz-dir: Rebuilds panels from local raw or filtered files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from snap_outage.config import (
    CHR_MARCH_2026_SHA256,
    DATA_DIR,
    DATA_PROC_DIR,
    DATA_REF_DIR,
    DEFAULT_ANCHOR_HOUR,
    EAGLE_I_SUPP_MANIFEST,
    EAGLE_I_V4_MANIFEST,
    EXTENDED_END_CYCLE,
    EXTENDED_START_CYCLE,
    FOOD_URL,
    SHORT_END_CYCLE,
    SHORT_START_CYCLE,
    SNAP_ISSUE_DAY,
    STUDY_TZ,
)

KEYS = ["fips", "cycle", "week"]
TARGET_PREFIXES = ("33", "44", "50")


def _file_digest(path: Path, algo: str = "md5") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _download_with_curl(url: str, dest: Path, label: str) -> None:
    """Download a public file atomically via curl with clear failure diagnostics."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    proc = subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "-o", str(part), url],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download failed for {label} ({url}): exit={proc.returncode}, stderr={proc.stderr.strip()}"
        )
    part.replace(dest)


def load_reference_counties(
    ref_path: Path | None = None, data_dir: Path | None = None
) -> pd.DataFrame:
    """Load the 29 NH/RI/VT counties with CHR 2023 food insecurity and 2022 ORNL MCC."""
    if ref_path is not None:
        path = ref_path
    else:
        base = data_dir if data_dir is not None else DATA_DIR
        path = base / "reference" / "county_food_insecurity.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"County reference table not found at {path}. "
            "Pass --data-dir pointing to the repository data/ directory."
        )
    df = pd.read_csv(path, dtype={"fips": str})
    df["fips"] = df["fips"].str.zfill(5)
    if len(df) != 29 or df["fips"].nunique() != 29:
        raise ValueError(f"Expected 29 unique county rows in {path}, found {len(df)}")
    return df


def build_reference_from_raw(food_csv: Path, mcc_csv: Path) -> pd.DataFrame:
    """Build the 29-county reference table directly from raw CHR and MCC CSVs."""
    food = pd.read_csv(
        food_csv,
        usecols=["fipscode", "state", "county", "v139_rawvalue"],
        dtype=str,
        encoding="latin1",
    ).rename(columns={"fipscode": "fips"})
    food = food[food["fips"].str.fullmatch(r"(33|44|50)\d{3}", na=False)].copy()
    food["food_pct"] = (pd.to_numeric(food["v139_rawvalue"]) * 100).round(1)
    state_pct = food[food["fips"].str.endswith("000")].set_index("state")["food_pct"]
    food = food[~food["fips"].str.endswith("000")].copy()
    food["state_food_pct"] = food["state"].map(state_pct)
    food["above_state"] = food["food_pct"] > food["state_food_pct"]
    food["issue_day"] = food["state"].map(SNAP_ISSUE_DAY)
    food["county"] = food["county"].str.removesuffix(" County")

    mcc = pd.read_csv(mcc_csv, dtype={"County_FIPS": str})
    mcc["fips"] = mcc["County_FIPS"].str.zfill(5)
    mcc = mcc.rename(columns={"Customers": "customers_modeled"})[
        ["fips", "customers_modeled"]
    ]
    merged = food.merge(mcc, on="fips", how="left", validate="one_to_one")
    if len(merged) != 29 or merged["food_pct"].isna().any() or merged["customers_modeled"].isna().any():
        raise ValueError("Incomplete reference merge between CHR food insecurity and MCC.csv")
    cols = [
        "fips",
        "state",
        "county",
        "food_pct",
        "state_food_pct",
        "above_state",
        "issue_day",
        "customers_modeled",
    ]
    return merged[cols].sort_values("fips").reset_index(drop=True)


def rebuild_reference_tables(ref_dir: Path | None = None) -> dict[str, str]:
    """Download and verify CHR, MCC, coverage_history, and DQI into data/reference/."""
    target_ref = ref_dir or DATA_REF_DIR
    target_ref.mkdir(parents=True, exist_ok=True)
    tmp = target_ref / "_raw_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    try:
        for fname, (fid, expected_md5) in EAGLE_I_SUPP_MANIFEST.items():
            url = f"https://ndownloader.figshare.com/files/{fid}"
            dest = tmp / fname
            _download_with_curl(url, dest, fname)
            actual_md5 = _file_digest(dest, "md5")
            if actual_md5 != expected_md5:
                raise ValueError(
                    f"MD5 mismatch for {fname}: got {actual_md5}, expected {expected_md5}"
                )
            digests[fname] = actual_md5

        food_raw = tmp / "food_full.csv"
        _download_with_curl(FOOD_URL, food_raw, "CHR March 2026 supplement")
        food_sha = _file_digest(food_raw, "sha256")
        if food_sha != CHR_MARCH_2026_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for CHR March 2026 supplement: "
                f"got {food_sha}, expected {CHR_MARCH_2026_SHA256}"
            )
        digests["food_full.csv_sha256"] = food_sha

        county_df = build_reference_from_raw(food_raw, tmp / "MCC.csv")
        county_df.to_csv(target_ref / "county_food_insecurity.csv", index=False)

        cov = pd.read_csv(tmp / "coverage_history.csv")
        cov[cov["state"].isin(["NH", "RI", "VT"])].to_csv(
            target_ref / "eagle_i_coverage_nh_ri_vt.csv", index=False
        )

        dqi = pd.read_csv(tmp / "DQI.csv")
        dqi[dqi["fema"] == 1].to_csv(target_ref / "eagle_i_dqi_fema1.csv", index=False)

        (target_ref / "reference_provenance.json").write_text(
            json.dumps(digests, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    finally:
        for f in tmp.glob("*"):
            f.unlink(missing_ok=True)
        tmp.rmdir()

    return digests


def stream_extract_eagle_year(year: int, out_dir: Path) -> Path:
    """Stream one EAGLE-I v4 CSV from Figshare via curl, verify MD5, save NH/RI/VT gzip."""
    if year not in EAGLE_I_V4_MANIFEST:
        raise ValueError(f"Unsupported EAGLE-I year {year}; valid years: {sorted(EAGLE_I_V4_MANIFEST)}")
    fid, expected_md5, out_col = EAGLE_I_V4_MANIFEST[year]
    url = f"https://ndownloader.figshare.com/files/{fid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"nh_ri_vt_{year}.csv.gz"
    part = dest.with_suffix(".gz.part")

    proc = subprocess.Popen(
        ["curl", "-fsSL", "--retry", "3", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.stdout is None:
        raise RuntimeError(f"Failed to open stdout stream for EAGLE-I {year} ({url})")
    md5 = hashlib.md5()
    kept = 0
    try:
        with gzip.open(part, "wt", encoding="utf-8", newline="") as gz:
            writer = csv.writer(gz)
            writer.writerow(["fips", "out", "run_start_time"])
            header_line = proc.stdout.readline()
            if not header_line:
                raise RuntimeError(f"Empty response streaming EAGLE-I {year} ({url})")
            md5.update(header_line)
            cols = [
                c.strip().lstrip("\ufeff")
                for c in header_line.decode("utf-8").split(",")
            ]
            i_fips = cols.index("fips_code")
            i_out = cols.index(out_col)
            i_time = cols.index("run_start_time")

            buf = b""
            while True:
                chunk = proc.stdout.read(2**20)
                if not chunk:
                    break
                md5.update(chunk)
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for raw_line in lines:
                    if raw_line and raw_line[:2] in (b"33", b"44", b"50"):
                        parts = raw_line.rstrip(b"\r").decode("utf-8").split(",")
                        fips = parts[i_fips]
                        if len(fips) == 5 and fips[:2] in TARGET_PREFIXES:
                            writer.writerow([fips, parts[i_out], parts[i_time]])
                            kept += 1
            if buf and buf[:2] in (b"33", b"44", b"50"):
                parts = buf.rstrip(b"\r").decode("utf-8").split(",")
                fips = parts[i_fips]
                if len(fips) == 5 and fips[:2] in TARGET_PREFIXES:
                    writer.writerow([fips, parts[i_out], parts[i_time]])
                    kept += 1
    except Exception:
        proc.kill()
        proc.wait()
        part.unlink(missing_ok=True)
        raise

    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Streaming download failed for EAGLE-I {year} ({url}): exit={rc}, stderr={stderr_txt}"
        )
    actual_md5 = md5.hexdigest()
    if actual_md5 != expected_md5:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 mismatch for EAGLE-I {year} ({url}): got {actual_md5}, expected {expected_md5}"
        )
    part.replace(dest)
    print(f"Verified EAGLE-I {year} (MD5={actual_md5}): kept {kept:,} rows -> {dest.name}")
    return dest


def read_local_eagle_csvs(local_dir: Path, years: Iterable[int], fips_set: set[str]) -> pd.DataFrame:
    """Read locally stored raw EAGLE-I CSVs (2019.csv..2025.csv) with MD5 verification."""
    parts = []
    for year in years:
        _, expected_md5, out_col = EAGLE_I_V4_MANIFEST[year]
        path = local_dir / f"{year}.csv"
        if not path.exists():
            alt = local_dir / f"eaglei_outages_{year}.csv"
            path = alt if alt.exists() else path
        if not path.exists():
            raise FileNotFoundError(f"Missing EAGLE-I CSV for {year} in {local_dir}")
        actual_md5 = _file_digest(path, "md5")
        if actual_md5 != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {path.name}: got {actual_md5}, expected {expected_md5}"
            )
        for chunk in pd.read_csv(
            path,
            usecols=["fips_code", "run_start_time", out_col],
            dtype={"fips_code": str},
            chunksize=300_000,
        ):
            chosen = chunk[chunk["fips_code"].isin(fips_set)].copy()
            if len(chosen):
                parts.append(chosen.rename(columns={"fips_code": "fips", out_col: "out"}))
    return pd.concat(parts, ignore_index=True)


def read_cached_gz(gz_dir: Path, years: Iterable[int]) -> pd.DataFrame:
    """Read pre-extracted NH/RI/VT gzipped CSVs."""
    frames = []
    for year in years:
        path = gz_dir / f"nh_ri_vt_{year}.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing filtered extract {path}")
        frames.append(pd.read_csv(path, dtype={"fips": str}))
    return pd.concat(frames, ignore_index=True)


def audit_influential_storm_weeks(
    records: pd.DataFrame,
    panel: pd.DataFrame,
    top_n: int = 15,
    anchor: int = DEFAULT_ANCHOR_HOUR,
) -> pd.DataFrame:
    """Compute quarter-hour slot completeness and repeated-peak diagnostics for top W1 storm weeks."""
    w1_all = panel[panel["week"] == 1].dropna(subset=["week_ch"])
    top_w1 = w1_all.nlargest(top_n, "week_ch")
    # Always include Providence July 2025 (focal FY2025 reversal storm) alongside top_n events
    focal = w1_all[(w1_all["fips"] == "44007") & (w1_all["cycle"] == "2025-07")]
    w1 = (
        pd.concat([top_w1, focal], ignore_index=True)
        .drop_duplicates(subset=["fips", "cycle"])
        .sort_values("week_ch", ascending=False)
    )
    raw = records.copy()
    raw["fips"] = raw["fips"].astype(str).str.zfill(5)
    raw["ts"] = pd.to_datetime(raw["run_start_time"], utc=True).dt.floor("15min")
    raw["out"] = pd.to_numeric(raw["out"], errors="coerce")

    rows = []
    for rec in w1.itertuples():
        start = pd.Timestamp(rec.start_utc)
        slots = pd.date_range(start, periods=672, freq="15min", tz="UTC")
        sub = raw[(raw["fips"] == rec.fips) & (raw["ts"] >= start) & (raw["ts"] < start + pd.Timedelta(hours=168))]
        s = sub.set_index("ts")["out"].sort_index()
        z = s.reindex(slots)
        in_index = slots.isin(s.index)
        absent_mask = ~in_index
        blank_mask = in_index & z.isna()
        numeric_mask = z.notna()
        peak_val = float(z.max()) if numeric_mask.any() else np.nan
        peak_mask = numeric_mask & (z == peak_val)

        def _longest_run(mask_arr: np.ndarray) -> int:
            best = cur = 0
            for v in mask_arr:
                if v:
                    cur += 1
                    if cur > best:
                        best = cur
                else:
                    cur = 0
            return best

        # Identify readings immediately bracketing the longest absent and blank runs
        def _bracket_values(mask_arr: np.ndarray) -> tuple[float, float]:
            best_len = best_s = best_e = 0
            cur_len = cur_s = 0
            for idx, v in enumerate(mask_arr):
                if v:
                    if cur_len == 0:
                        cur_s = idx
                    cur_len += 1
                    if cur_len > best_len:
                        best_len, best_s, best_e = cur_len, cur_s, idx
                else:
                    cur_len = 0
            if best_len == 0:
                return np.nan, np.nan
            before = z.iloc[:best_s].dropna()
            after = z.iloc[best_e + 1 :].dropna()
            return (
                float(before.iloc[-1]) if len(before) else np.nan,
                float(after.iloc[0]) if len(after) else np.nan,
            )

        abs_arr = np.asarray(absent_mask, dtype=bool)
        blk_arr = np.asarray(blank_mask, dtype=bool)
        pk_arr = np.asarray(peak_mask, dtype=bool)
        abs_before, abs_after = _bracket_values(abs_arr)
        blk_before, blk_after = _bracket_values(blk_arr)
        peak_slots = int(pk_arr.sum())
        peak_ch = float(peak_slots * peak_val * 0.25) if np.isfinite(peak_val) else np.nan

        rows.append(
            {
                "fips": rec.fips,
                "state": rec.state,
                "county": rec.county,
                "cycle": rec.cycle,
                "week_ch": float(rec.week_ch),
                "week_peak": peak_val,
                "numeric_slots": int(numeric_mask.sum()),
                "blank_slots": int(blk_arr.sum()),
                "absent_slots": int(abs_arr.sum()),
                "longest_absent_slots": _longest_run(abs_arr),
                "longest_absent_hours": _longest_run(abs_arr) * 0.25,
                "absent_run_before_count": abs_before,
                "absent_run_after_count": abs_after,
                "longest_blank_slots": _longest_run(blk_arr),
                "longest_blank_hours": _longest_run(blk_arr) * 0.25,
                "blank_run_before_count": blk_before,
                "blank_run_after_count": blk_after,
                "longest_repeated_peak_slots": _longest_run(pk_arr),
                "peak_slots_total": peak_slots,
                "peak_ch_share_pct": (100.0 * peak_ch / float(rec.week_ch)) if rec.week_ch > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_weeks(
    food: pd.DataFrame,
    records: pd.DataFrame,
    start_cycle: str = SHORT_START_CYCLE,
    end_cycle: str = SHORT_END_CYCLE,
    anchor: int = DEFAULT_ANCHOR_HOUR,
) -> pd.DataFrame:
    """Aggregate 15-minute EAGLE-I observations into 28-day SNAP-relative county-weeks."""
    cycles = pd.date_range(f"{start_cycle}-01", f"{end_cycle}-01", freq="MS")
    raw = records.copy()
    raw["fips"] = raw["fips"].astype(str).str.zfill(5)
    raw = raw[raw["fips"].isin(set(food["fips"]))].copy()
    raw["time"] = pd.to_datetime(raw["run_start_time"], utc=True, errors="raise")
    raw["out"] = pd.to_numeric(raw["out"], errors="raise")
    raw["state"] = raw["fips"].map(food.set_index("fips")["state"])

    rows = []
    grid_rows = []
    for state, day in SNAP_ISSUE_DAY.items():
        starts = (
            (cycles + pd.Timedelta(days=day - 1, hours=anchor))
            .tz_localize(STUDY_TZ)
            .tz_convert("UTC")
        )
        r = raw.loc[raw["state"] == state].copy()
        idx = starts.searchsorted(r["time"], side="right") - 1
        valid_idx = idx >= 0
        r = r.loc[valid_idx].copy()
        idx = idx[valid_idx]
        r["cycle"] = cycles.strftime("%Y-%m").take(idx)
        elapsed = r["time"] - starts.take(idx)
        in_window = (elapsed >= pd.Timedelta(0)) & (elapsed < pd.Timedelta(days=28))
        r = r.loc[in_window].copy()

        # Documented EAGLE-I scraper jitter: 4 timestamps in Nov 2020 & Mar 2023 fired 1 min late
        # (:16/:31/:46 instead of :15/:30/:45) with zero slot collisions.
        floored = r["time"].dt.floor("15min")
        jitter = r["time"] - floored
        if not (jitter <= pd.Timedelta(minutes=1)).all():
            raise ValueError(f"Unexpected timestamp jitter > 1 min in {state}: max={jitter.max()}")
        r["time"] = floored
        if r.duplicated(["fips", "time"]).any():
            raise ValueError(f"Duplicate (fips, 15min slot) in {state} after snapping <=1min jitter")
        if not (r["out"].dropna() >= 0).all():
            raise ValueError(f"Negative outage count encountered in {state}")

        elapsed = r["time"] - starts.take(idx[in_window.to_numpy()])
        slots = elapsed // pd.Timedelta(minutes=15)
        r["week"] = 1 + slots // 672
        r["within_week"] = slots % 672
        rows.append(r)

        for fips in food.loc[food["state"] == state, "fips"]:
            for month, start in zip(cycles.strftime("%Y-%m"), starts):
                for w in range(1, 5):
                    grid_rows.append(
                        (fips, month, w, (start + pd.Timedelta(days=(w - 1) * 7)).isoformat())
                    )

    allrows = pd.concat(rows, ignore_index=True)
    grid = pd.DataFrame(grid_rows, columns=KEYS + ["start_utc"]).set_index(KEYS)
    grid["blank_rows"] = (
        allrows["out"].isna().groupby([allrows[k] for k in KEYS]).sum()
    )
    valid = allrows.loc[allrows["out"].notna()].copy()

    for name, mask in {
        "week": valid["within_week"] < 672,
        "first72": valid["within_week"] < 288,
        "day1": valid["within_week"] < 96,
        "days2_7": valid["within_week"] >= 96,
    }.items():
        groups = valid.loc[mask].groupby(KEYS)["out"]
        grid[f"{name}_n"] = groups.size()
        grid[f"{name}_ch"] = groups.sum() * 0.25

    grid["day1_peak"] = valid.loc[valid["within_week"] < 96].groupby(KEYS)["out"].max()
    grid["day1_last_hour_ch"] = (
        valid.loc[valid["within_week"].between(92, 95)].groupby(KEYS)["out"].sum() * 0.25
    )
    grid["week_peak"] = valid.groupby(KEYS)["out"].max()

    for col in ["blank_rows", "week_n", "first72_n", "day1_n", "days2_7_n"]:
        grid[col] = grid[col].fillna(0).astype(int)

    grid["matched4"] = grid["week_n"].gt(0).groupby(level=[0, 1]).transform("all")
    grid["matched72"] = grid["first72_n"].gt(0).groupby(level=[0, 1]).transform("all")

    expected_rows = len(food) * len(cycles) * 4
    if len(grid) != expected_rows or grid["week_n"].max() > 672 or grid["week_n"].sum() != len(valid):
        raise ValueError(f"Panel integrity failure: rows={len(grid)} vs expected={expected_rows}")

    food_cols = ["fips", "state", "county", "food_pct", "state_food_pct", "issue_day"]
    panel = food[food_cols].merge(grid.reset_index(), on="fips", validate="one_to_many")
    return panel.sort_values(KEYS).reset_index(drop=True)


def build_common_date_windows(
    food: pd.DataFrame,
    records: pd.DataFrame,
    panel_6yr: pd.DataFrame,
    start_cycle: str = EXTENDED_START_CYCLE,
    end_cycle: str = EXTENDED_END_CYCLE,
    anchor: int = DEFAULT_ANCHOR_HOUR,
) -> pd.DataFrame:
    """Build 168-hour first-week customer-hours for common-day-1, state-SNAP, and common-day-5 calendars.

    Verifies that the state-specific schedule column matches `panel_6yr` week-1 values bit-for-bit
    (including NaNs) so common-date negative controls use exact quarter-hour consistency.
    """
    cycles = pd.date_range(f"{start_cycle}-01", f"{end_cycle}-01", freq="MS")
    cycle_strs = cycles.strftime("%Y-%m").tolist()
    fips_all = sorted(food["fips"].astype(str).unique())
    issue_map = food.set_index("fips")["issue_day"].astype(int).to_dict()

    raw = records.copy()
    raw["fips"] = raw["fips"].astype(str).str.zfill(5)
    raw = raw[raw["fips"].isin(set(fips_all))].copy()
    raw["ts"] = pd.to_datetime(raw["run_start_time"], utc=True, errors="raise").dt.floor("15min")
    raw["out"] = pd.to_numeric(raw["out"], errors="raise")
    valid = raw.dropna(subset=["out"]).sort_values(["fips", "ts"])
    if valid.duplicated(["fips", "ts"]).any():
        raise ValueError("Duplicate (fips, 15min slot) in common-date window builder")

    arrays: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
    for fips, grp in valid.groupby("fips"):
        arrays[str(fips)] = (
            pd.DatetimeIndex(grp["ts"]),
            np.r_[0.0, grp["out"].to_numpy(dtype=float).cumsum()],
        )

    def _sum_168h(fips: str, starts_utc: pd.DatetimeIndex) -> np.ndarray:
        if fips not in arrays:
            return np.full(len(starts_utc), np.nan)
        ts_idx, csum = arrays[fips]
        a = ts_idx.searchsorted(starts_utc)
        b = ts_idx.searchsorted(starts_utc + pd.Timedelta(hours=168))
        return np.where(b > a, (csum[b] - csum[a]) * 0.25, np.nan)

    starts_day1 = (
        (cycles + pd.Timedelta(hours=anchor)).tz_localize(STUDY_TZ).tz_convert("UTC")
    )
    starts_day5 = (
        (cycles + pd.Timedelta(days=4, hours=anchor)).tz_localize(STUDY_TZ).tz_convert("UTC")
    )

    rows = []
    for fips in fips_all:
        s_day1 = _sum_168h(fips, starts_day1)
        s_day5 = _sum_168h(fips, starts_day5)
        s_state = s_day5 if issue_map[fips] == 5 else s_day1
        for cyc, v_state, v1, v5 in zip(cycle_strs, s_state, s_day1, s_day5):
            rows.append(
                {
                    "fips": fips,
                    "cycle": cyc,
                    "state_schedule_w1_ch": float(v_state) if np.isfinite(v_state) else np.nan,
                    "common_day_1_w1_ch": float(v1) if np.isfinite(v1) else np.nan,
                    "common_day_5_w1_ch": float(v5) if np.isfinite(v5) else np.nan,
                }
            )

    out_df = pd.DataFrame(rows).sort_values(["fips", "cycle"]).reset_index(drop=True)
    # Cross-check exact equality against panel_6yr week 1
    p_w1 = (
        panel_6yr[panel_6yr["week"] == 1][["fips", "cycle", "week_ch"]]
        .sort_values(["fips", "cycle"])
        .reset_index(drop=True)
    )
    np.testing.assert_allclose(
        out_df["state_schedule_w1_ch"].to_numpy(dtype=float),
        p_w1["week_ch"].to_numpy(dtype=float),
        atol=0.0,
        rtol=0.0,
        equal_nan=True,
    )
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-reference", action="store_true", help="Rebuild CHR/MCC/coverage/DQI reference tables")
    parser.add_argument("--stream", action="store_true", help="Stream EAGLE-I from Figshare v4 via curl")
    parser.add_argument("--local-dir", type=Path, help="Directory with local raw EAGLE-I CSVs")
    parser.add_argument("--cached-gz-dir", type=Path, help="Directory with pre-extracted nh_ri_vt_*.csv.gz")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Target data/ directory")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--also-midnight", action="store_true", help="Also build anchor=0 midnight panels")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    ref_dir = args.data_dir / "reference"
    proc_dir = args.data_dir / "processed"

    if args.rebuild_reference:
        digests = rebuild_reference_tables(ref_dir)
        print("Rebuilt reference tables:", digests)
        if not (args.stream or args.local_dir or args.cached_gz_dir):
            return

    if (args.start_year, args.end_year) not in {(2023, 2025), (2019, 2025)}:
        raise SystemExit(
            f"Unsupported year range {args.start_year}..{args.end_year}. "
            "Use --start-year 2023 --end-year 2025 or --start-year 2019 --end-year 2025."
        )

    food = load_reference_counties(data_dir=args.data_dir)
    years = list(range(args.start_year, args.end_year + 1))

    if args.cached_gz_dir is not None:
        records = read_cached_gz(args.cached_gz_dir, years)
    elif args.local_dir is not None:
        records = read_local_eagle_csvs(args.local_dir, years, set(food["fips"]))
    elif args.stream:
        tmp_dir = proc_dir / "_stream_cache"
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(lambda y: stream_extract_eagle_year(y, tmp_dir), years))
        records = read_cached_gz(tmp_dir, years)
    else:
        raise SystemExit("Provide one of --rebuild-reference, --stream, --local-dir, or --cached-gz-dir")

    proc_dir.mkdir(parents=True, exist_ok=True)
    if args.start_year <= 2023 and args.end_year >= 2025:
        p2 = build_weeks(food, records, SHORT_START_CYCLE, SHORT_END_CYCLE, anchor=6)
        p2.to_csv(proc_dir / "county_weeks_2023_2025.csv", index=False)
        print(
            f"Saved county_weeks_2023_2025.csv: {len(p2):,} rows, "
            f"{p2['week_n'].sum():,} snapshots, {int(p2['matched4'].sum() // 4)} matched cycles"
        )
        if args.also_midnight:
            p2_0 = build_weeks(food, records, SHORT_START_CYCLE, SHORT_END_CYCLE, anchor=0)
            p2_0.to_csv(proc_dir / "county_weeks_2023_2025_midnight.csv", index=False)
            print("Saved county_weeks_2023_2025_midnight.csv")

    if args.start_year <= 2019 and args.end_year >= 2025:
        p6 = build_weeks(food, records, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE, anchor=6)
        p6.to_csv(proc_dir / "county_weeks_2019_2025.csv", index=False)
        print(
            f"Saved county_weeks_2019_2025.csv: {len(p6):,} rows, "
            f"{p6['week_n'].sum():,} snapshots, {int(p6['matched4'].sum() // 4)} matched cycles"
        )
        # Emit slot-level storm quality audit for top 12 W1 events + focal Providence Jul 2025
        audit = audit_influential_storm_weeks(records, p6, top_n=12, anchor=6)
        audit.to_csv(ref_dir / "storm_week_slot_audit.csv", index=False)
        print(f"Saved {ref_dir / 'storm_week_slot_audit.csv'} ({len(audit)} W1 storm weeks)")
        common_dt = build_common_date_windows(
            food, records, p6, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE, anchor=6
        )
        common_dt.to_csv(proc_dir / "common_date_windows_2019_2025.csv", index=False)
        print(f"Saved {proc_dir / 'common_date_windows_2019_2025.csv'} ({len(common_dt):,} rows)")
        if args.also_midnight:
            p6_0 = build_weeks(food, records, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE, anchor=0)
            p6_0.to_csv(proc_dir / "county_weeks_2019_2025_midnight.csv", index=False)
            print("Saved county_weeks_2019_2025_midnight.csv")


if __name__ == "__main__":
    main()
