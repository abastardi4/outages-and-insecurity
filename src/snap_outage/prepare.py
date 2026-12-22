"""Reproducible data preparation pipeline for EAGLE-I + County Health Rankings.

Supports two ingestion modes:
1. --stream: Streams annual EAGLE-I v4 CSVs directly from Figshare over HTTPS,
   verifies every published Figshare MD5 checksum on the fly, filters NH/RI/VT
   rows in memory, and avoids storing multi-GB raw CSV files on disk.
2. --local-dir: Reads locally downloaded annual EAGLE-I CSVs (2019.csv..2025.csv)
   and verifies Figshare MD5 checksums before aggregating.

All weekly windows follow the exact 28-day SNAP-relative clock:
- Cycle starts at `anchor` a.m. Eastern on the state's regular issuance day
  (5th for NH, 1st for RI and VT).
- Each week is exactly 168 elapsed UTC hours (DST-safe).
- Unreported timestamps are NEVER imputed as zero.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import subprocess
from pathlib import Path
from typing import Iterable

import pandas as pd

from snap_outage.config import (
    BASELINE_END_CYCLE,
    BASELINE_START_CYCLE,
    DATA_PROC_DIR,
    DATA_REF_DIR,
    DEFAULT_ANCHOR_HOUR,
    EAGLE_I_V4_MANIFEST,
    EXTENDED_END_CYCLE,
    EXTENDED_START_CYCLE,
    FOOD_URL,
    MCC_MD5,
    MCC_URL,
    SNAP_ISSUE_DAY,
    STUDY_TZ,
)

KEYS = ["fips", "cycle", "week"]
TARGET_PREFIXES = ("33", "44", "50")


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference_counties(ref_path: Path | None = None) -> pd.DataFrame:
    """Load the 29 NH/RI/VT counties with CHR 2023 food insecurity and ORNL MCC."""
    path = ref_path or (DATA_REF_DIR / "county_food_insecurity.csv")
    df = pd.read_csv(path, dtype={"fips": str})
    df["fips"] = df["fips"].str.zfill(5)
    assert len(df) == 29 and df["fips"].nunique() == 29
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
    assert len(merged) == 29 and merged["food_pct"].notna().all()
    assert merged["customers_modeled"].notna().all()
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


def stream_extract_eagle_year(year: int, out_dir: Path) -> Path:
    """Stream one EAGLE-I v4 CSV from Figshare, verify MD5, and save NH/RI/VT gzip."""
    fid, expected_md5, out_col = EAGLE_I_V4_MANIFEST[year]
    url = f"https://ndownloader.figshare.com/files/{fid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"nh_ri_vt_{year}.csv.gz"
    part = dest.with_suffix(".gz.part")

    proc = subprocess.Popen(
        ["curl", "-sL", "--retry", "3", url],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    md5 = hashlib.md5()
    kept = 0
    with gzip.open(part, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.writer(gz)
        writer.writerow(["fips", "out", "run_start_time"])
        header_line = proc.stdout.readline()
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

    rc = proc.wait()
    if rc != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"curl failed for EAGLE-I {year} with exit code {rc}")
    actual_md5 = md5.hexdigest()
    if actual_md5 != expected_md5:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"MD5 mismatch for {year}: got {actual_md5}, expected {expected_md5}"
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
        actual_md5 = _md5_file(path)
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
        frames.append(pd.read_csv(path, dtype={"fips": str}))
    return pd.concat(frames, ignore_index=True)


def build_weeks(
    food: pd.DataFrame,
    records: pd.DataFrame,
    start_cycle: str = BASELINE_START_CYCLE,
    end_cycle: str = BASELINE_END_CYCLE,
    anchor: int = DEFAULT_ANCHOR_HOUR,
) -> pd.DataFrame:
    """Aggregate 15-minute EAGLE-I observations into 28-day SNAP-relative county-weeks.

    Matches the exact clock and missingness handling of the baseline study:
    - Cycle starts at `anchor`:00 local time (America/New_York) on state issue day.
    - Weeks 1..4 are exact 168-hour elapsed UTC intervals (672 quarter-hours).
    - Missing timestamps are never imputed as zero.
    """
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
        elapsed = elapsed.loc[r.index]

        # Documented EAGLE-I scraper jitter: 4 timestamps in 2020 & Mar 2023 fired 1 min late
        # (:16/:31/:46 instead of :15/:30/:45) with zero slot collisions. Enforce <= 1 min jitter
        # and snap to the 15-minute slot cleanly; verify zero collisions afterwards.
        floored = r["time"].dt.floor("15min")
        jitter = r["time"] - floored
        assert (jitter <= pd.Timedelta(minutes=1)).all(), (
            f"Unexpected timestamp jitter > 1 min in {state}: max={jitter.max()}"
        )
        r["time"] = floored
        assert not r.duplicated(["fips", "time"]).any(), (
            f"Duplicate (fips, 15min slot) in {state} after snapping <=1min jitter"
        )
        assert (r["out"].dropna() >= 0).all(), "Negative outage count encountered"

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
    assert len(grid) == expected_rows, f"Expected {expected_rows} rows, got {len(grid)}"
    assert grid["week_n"].max() <= 672
    assert grid["week_n"].sum() == len(valid)

    food_cols = ["fips", "state", "county", "food_pct", "state_food_pct", "issue_day"]
    panel = food[food_cols].merge(grid.reset_index(), on="fips", validate="one_to_many")
    return panel.sort_values(KEYS).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="Stream EAGLE-I from Figshare v4")
    parser.add_argument("--local-dir", type=Path, help="Directory with local raw EAGLE-I CSVs")
    parser.add_argument("--cached-gz-dir", type=Path, help="Directory with pre-extracted nh_ri_vt_*.csv.gz")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--also-midnight", action="store_true", help="Also build anchor=0 midnight panel")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    food = load_reference_counties()
    years = list(range(args.start_year, args.end_year + 1))

    if args.cached_gz_dir is not None:
        records = read_cached_gz(args.cached_gz_dir, years)
    elif args.local_dir is not None:
        records = read_local_eagle_csvs(args.local_dir, years, set(food["fips"]))
    elif args.stream:
        tmp_dir = DATA_PROC_DIR / "_stream_cache"
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(lambda y: stream_extract_eagle_year(y, tmp_dir), years))
        records = read_cached_gz(tmp_dir, years)
    else:
        raise SystemExit("Provide one of --stream, --local-dir, or --cached-gz-dir")

    DATA_PROC_DIR.mkdir(parents=True, exist_ok=True)
    if args.start_year <= 2023 and args.end_year >= 2025:
        p2 = build_weeks(food, records, BASELINE_START_CYCLE, BASELINE_END_CYCLE, anchor=6)
        p2.to_csv(DATA_PROC_DIR / "county_weeks_2023_2025.csv", index=False)
        print(
            f"Saved county_weeks_2023_2025.csv: {len(p2):,} rows, "
            f"{p2['week_n'].sum():,} snapshots, {int(p2['matched4'].sum() // 4)} matched cycles"
        )

    if args.start_year <= 2019 and args.end_year >= 2025:
        p6 = build_weeks(food, records, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE, anchor=6)
        p6.to_csv(DATA_PROC_DIR / "county_weeks_2019_2025.csv", index=False)
        print(
            f"Saved county_weeks_2019_2025.csv: {len(p6):,} rows, "
            f"{p6['week_n'].sum():,} snapshots, {int(p6['matched4'].sum() // 4)} matched cycles"
        )
        if args.also_midnight:
            p6_0 = build_weeks(food, records, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE, anchor=0)
            p6_0.to_csv(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv", index=False)
            p2_0 = build_weeks(food, records, BASELINE_START_CYCLE, BASELINE_END_CYCLE, anchor=0)
            p2_0.to_csv(DATA_PROC_DIR / "county_weeks_2023_2025_midnight.csv", index=False)
            print("Saved midnight-anchor (anchor=0) sensitivity panels.")


if __name__ == "__main__":
    main()
