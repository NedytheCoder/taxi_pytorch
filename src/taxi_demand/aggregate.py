"""Aggregate NYC yellow taxi trips into hourly pickup counts per borough.

Demand is defined as pickups: each trip is attributed to the borough of its
PULocationID and to the hour its pickup timestamp falls in.

Note this reads the *raw* parquet files rather than the cleaned csv files that
parquet_to_csv.py produces. Those csv files are cleaned with trip-level IQR
bounds (trip_distance <= 7.1 miles, trip_minutes <= 31.4 minutes), which are
right for modelling fares and speeds but wrong for counting demand: long trips
are not outliers of demand, they *are* most of the outer-borough demand. In
2023-06 those bounds remove 93% of Queens pickups, nearly all of them JFK and
LaGuardia airport runs. build_exclusion_report() and the eda notebook quantify
this against both sources.
"""

import argparse
import os
import sys
from glob import glob

import pandas as pd

# parquet_to_csv.py sits at the repo root rather than inside this package, so
# make the root importable when this module is run from a notebook subfolder.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from parquet_to_csv import load_raw, period_from_filename  # noqa: E402

ZONE_LOOKUP_PATH = "csv/taxi_zone_lookup.csv"

# TLC timestamps are naive local wall clock in this zone.
TZ = "America/New_York"

# The pickup time and location are what demand is counted from. passenger_count
# is read too, not as a feature but as a recording-health signal: see
# OUTAGE_NULL_SHARE below.
DEMAND_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "passenger_count"]

# Share of an hour's trips with a null passenger_count above which the hour is
# treated as a TLC recording outage rather than as real demand. During an outage
# the TLC logs a trickle of trips with every optional field null: 100% null over
# the 2022-09-17 window against a 4% baseline, and a 99th percentile of 34%
# across all 17,542 hours, so 0.9 sits in a wide empty gap rather than on a
# judgement call. Two windows cross it, 112 hours in all.
OUTAGE_NULL_SHARE = 0.9

# The four boroughs carrying enough yellow taxi volume to forecast.
MODELLED_BOROUGHS = ["Manhattan", "Queens", "Brooklyn", "Bronx"]

# Everything else, and why it is left out. These reasons are reported rather
# than applied silently: build_exclusion_report() writes the evidence for each
# one over the full 24 months, and the eda notebook shows it.
EXCLUSION_REASONS = {
    "Staten Island": "degenerate: near-constant zero, a handful of pickups a month",
    "EWR": "degenerate, and Newark airport is not a NYC borough",
    "Unknown": "zone 264, no geography recorded",
    "N/A": "zone 265 'Outside of NYC', no geography recorded",
}


def load_borough_map(path=ZONE_LOOKUP_PATH):
    """Map LocationID -> borough name.

    Zone 265 ('Outside of NYC') carries the literal string 'N/A' as its
    borough, which pandas reads as a null, so it is restored here. Every
    PULocationID in the trip files falls inside the lookup's 1-265 range, so
    the mapping never produces a null of its own.
    """
    lookup = pd.read_csv(path)
    return lookup.set_index("LocationID")["Borough"].fillna("N/A")


def counts_by_hour(trips, year, month, borough_map):
    """Count pickups per borough per hour for one month of trips.

    Returns (counts, quality): counts is indexed by hour with one column per
    borough seen in the data, and quality carries that hour's trip total and its
    share of null passenger_count. Boroughs are not filtered here; the caller
    decides what to keep.

    Pickups dated outside the month the file is named for are dropped. The raw
    files carry a small number of these, with timestamps as far off as 2001 and
    2026, and they would otherwise open spurious holes in the hourly index. The
    cleaned files have already had them removed, so there the filter is a no-op.
    """
    pickups = trips["tpep_pickup_datetime"].astype("datetime64[ns]")
    in_month = (pickups.dt.year == year) & (pickups.dt.month == month)

    hours = pickups[in_month].dt.floor("h")
    counts = pd.DataFrame(
        {"hour": hours, "borough": trips.loc[in_month, "PULocationID"].map(borough_map)}
    )
    quality = pd.DataFrame(
        {"hour": hours, "is_null": trips.loc[in_month, "passenger_count"].isna()}
    )
    return (
        counts.groupby(["hour", "borough"]).size().unstack("borough", fill_value=0).sort_index(),
        quality.groupby("hour")["is_null"].agg(trips="size", null_share="mean"),
    )


def hourly_counts_for_parquet(path, borough_map):
    """Count one month of raw trips, straight from the TLC parquet file."""
    year, month = period_from_filename(path)
    return counts_by_hour(load_raw(path, columns=DEMAND_COLUMNS), year, month, borough_map)


def hourly_counts_for_csv(path, borough_map):
    """Count one month of *cleaned* trips, from a parquet_to_csv.py output file.

    Only for the raw-versus-cleaned comparison; these counts are not what the
    models train on, for the reason in the module docstring.

    The pyarrow engine reads the two columns needed in about half a second per
    file and hands back the timestamps already typed, against roughly nine
    seconds to parse them by hand. Two columns of one month is about 40 MB, so
    the file is read whole rather than in chunks.
    """
    year, month = period_from_filename(path)
    trips = pd.read_csv(path, usecols=DEMAND_COLUMNS, engine="pyarrow")
    return counts_by_hour(trips, year, month, borough_map)


# Where each source lives and how a month of it is read.
SOURCES = {
    "parquet": ("parquet", "yellow_tripdata_*.parquet", hourly_counts_for_parquet),
    "csv": ("csv", "yellow_tripdata_*.csv", hourly_counts_for_csv),
}

# The series each source produces. Only the raw one feeds the models.
OUTPUT_NAMES = {"parquet": "hourly_demand_raw.csv", "csv": "hourly_demand_cleaned.csv"}


def build_exclusion_report(hourly, modelled=MODELLED_BOROUGHS, reasons=EXCLUSION_REASONS):
    """Summarise every borough so the modelling choice can be checked.

    One row per borough with its total pickups, share of all pickups, mean
    pickups per hour, the share of hours in which it recorded none, and whether
    it is modelled or excluded.
    """
    report = pd.DataFrame(
        {
            "total_pickups": hourly.sum(),
            "share_of_pickups": hourly.sum() / hourly.to_numpy().sum(),
            "mean_per_hour": hourly.mean(),
            "zero_hour_share": (hourly == 0).mean(),
            "max_per_hour": hourly.max(),
        }
    )
    report["decision"] = ["modelled" if b in modelled else "excluded" for b in report.index]
    report["reason"] = [
        "" if b in modelled else reasons.get(b, "not a NYC borough") for b in report.index
    ]
    return report.sort_values("total_pickups", ascending=False).round(
        {"share_of_pickups": 5, "mean_per_hour": 3, "zero_hour_share": 4}
    )


def dst_artifact_hours(hours):
    """Split a naive hourly index into the two kinds of daylight saving artefact.

    TLC timestamps are naive local wall clock, so a continuous hourly range over
    New York time is not a continuous range of real hours:

        nonexistent  the clocks jump 01:59 -> 03:00 each March, so 02:00 never
                     happens and no trip can be stamped with it. Reindexing
                     opens a hole here that is an artefact of the calendar, not
                     missing data.
        ambiguous    the clocks fall back 01:59 -> 01:00 each November, so 01:00
                     happens twice and two real hours of trips are squashed into
                     one bucket, roughly doubling it.

    Localising twice isolates them: fixing the ambiguous side leaves only
    nonexistent hours as NaT, and fixing the nonexistent side leaves only
    ambiguous ones.
    """
    nonexistent = hours[hours.tz_localize(TZ, nonexistent="NaT", ambiguous=False).isna()]
    ambiguous = hours[hours.tz_localize(TZ, nonexistent="shift_forward", ambiguous="NaT").isna()]
    return nonexistent, ambiguous


def collect_hourly_counts(source="parquet", input_dir=None, pattern=None, zone_lookup=ZONE_LOOKUP_PATH):
    """Count pickups per borough per hour across every month of a source.

    source is 'parquet' for the raw TLC files, which is what the models train
    on, or 'csv' for the trip-level cleaned files, which exist here only so the
    two can be compared.

    Returns (hourly, quality), the per-borough counts and the per-hour recording
    health that outage_hours() reads. Every borough is kept, so the same frame
    feeds both build_exclusion_report() and finalise_series(). Files are read one
    at a time and only for the three columns needed, so this stays well inside
    memory.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {sorted(SOURCES)}, got {source!r}")
    default_dir, default_pattern, read_month = SOURCES[source]

    paths = sorted(glob(os.path.join(input_dir or default_dir, pattern or default_pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern or default_pattern} in {input_dir or default_dir}/")

    borough_map = load_borough_map(zone_lookup)
    counts, quality = [], []
    for position, path in enumerate(paths, start=1):
        month_counts, month_quality = read_month(path, borough_map)
        counts.append(month_counts)
        quality.append(month_quality)
        print(f"[{position}/{len(paths)}] {os.path.basename(path)}")

    return (
        pd.concat(counts).fillna(0).astype("int64").sort_index(),
        pd.concat(quality).sort_index(),
    )


def outage_hours(quality, threshold=OUTAGE_NULL_SHARE):
    """Hours the TLC barely recorded, which are not hours of low demand.

    Twice in this period the TLC's feed degraded for days at a time, logging a
    few percent of the usual trips with every optional field left null. The
    counts that survive look like a collapse in demand -- Manhattan falls from
    5,175 pickups in an hour to 167 -- but New York did not stop hailing cabs.

    Detection keys on the null share rather than on the counts themselves, so a
    genuinely quiet hour, a blizzard say, is never mistaken for an outage.
    """
    return quality.index[quality["null_share"] > threshold]


def describe_outages(hours):
    """Summarise flagged hours as contiguous windows, one row each."""
    if len(hours) == 0:
        return pd.DataFrame(columns=["start", "end", "hours"])
    runs = (hours.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    return pd.DataFrame(
        [
            {"start": grp.index[0], "end": grp.index[-1], "hours": len(grp)}
            for _, grp in hours.to_series().groupby(runs)
        ]
    )


def finalise_series(hourly, outages=None, boroughs=MODELLED_BOROUGHS):
    """Select the modelled boroughs and put them on a gapless hourly index.

    The index is extended to cover every hour of every month present, so the
    result is a strictly regular series that windowing can rely on. Hours that
    open up are then either:

        a spring forward hour, filled by interpolating its neighbours, since
        pretending the demand was zero would teach the models a dip that never
        happened;
        a genuine gap with no trips recorded, filled with zero.

    Both, along with the doubled autumn hours, are flagged in is_dst_artifact so
    they can be held out of test metrics rather than silently scored.

    outages, from outage_hours(), marks hours whose counts are a recording
    failure rather than demand. They are flagged in is_outage and left at their
    recorded values: nothing is invented to paper over them, and the dataset
    drops any window that overlaps one instead.
    """
    series = hourly.reindex(columns=boroughs, fill_value=0)

    start = series.index.min().to_period("M").start_time
    end = series.index.max().to_period("M").end_time.floor("h")
    full_hours = pd.date_range(start, end, freq="h", name="hour")

    nonexistent, ambiguous = dst_artifact_hours(full_hours)
    series = series.reindex(full_hours)

    missing = series.isna().all(axis=1)
    spring_forward = missing & series.index.isin(nonexistent)
    genuine_gaps = missing & ~series.index.isin(nonexistent)

    series.loc[spring_forward] = series.interpolate(method="linear").loc[spring_forward]
    series = series.fillna(0).round().astype("int64")
    series["is_dst_artifact"] = series.index.isin(nonexistent) | series.index.isin(ambiguous)
    series["is_outage"] = series.index.isin(outages if outages is not None else [])

    print(f"{len(series):,} hours from {start} to {end}")
    print(f"  spring forward hours interpolated: {spring_forward.sum()} {list(full_hours[spring_forward])}")
    print(f"  autumn doubled hours flagged:      {len(ambiguous)} {list(ambiguous)}")
    print(f"  genuine gaps filled with zero:     {genuine_gaps.sum()}")
    print(f"  recording outage hours flagged:    {int(series['is_outage'].sum())}")
    for window in describe_outages(full_hours[series["is_outage"]]).itertuples():
        print(f"    {window.start} -> {window.end}  ({window.hours}h)")
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="parquet", choices=sorted(SOURCES),
                        help="raw TLC parquet (what the models use) or the trip-level cleaned csv")
    parser.add_argument("--input-dir", default=None, help="override the folder holding the input files")
    parser.add_argument("--pattern", default=None, help="override the glob for the input files")
    parser.add_argument("--zone-lookup", default=ZONE_LOOKUP_PATH, help="taxi zone lookup csv")
    parser.add_argument("--out-dir", default="data", help="folder to write the series and report into")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    hourly, quality = collect_hourly_counts(args.source, args.input_dir, args.pattern, args.zone_lookup)

    # An outage is a property of how the TLC recorded the month, so it is
    # detected once on the raw files and reused for the cleaned series. Cleaning
    # drops null passenger_count rows outright, so the cleaned files cannot
    # reveal an outage on their own -- they show it as a clean, plausible zero.
    outage_path = os.path.join(args.out_dir, "outage_windows.csv")
    if args.source == "parquet":
        outages = outage_hours(quality)
        describe_outages(outages).to_csv(outage_path, index=False)
    elif os.path.exists(outage_path):
        windows = pd.read_csv(outage_path, parse_dates=["start", "end"])
        outages = pd.DatetimeIndex(
            [h for w in windows.itertuples() for h in pd.date_range(w.start, w.end, freq="h")]
        )
    else:
        print(f"{outage_path} not found; run --source parquet first to flag outages")
        outages = pd.DatetimeIndex([])

    # The report justifies which boroughs are modelled, so it describes the raw
    # demand the models see rather than what trip-level cleaning left behind.
    if args.source == "parquet":
        report_path = os.path.join(args.out_dir, "borough_exclusion_report.csv")
        build_exclusion_report(hourly).to_csv(report_path)
        print(f"\nExclusion report -> {report_path}")

    if args.source == "parquet":
        # Every borough, including the excluded ones, so the eda notebook can
        # show the series behind the exclusion decision instead of only its
        # summary statistics.
        all_path = os.path.join(args.out_dir, "hourly_demand_all_boroughs.csv")
        finalise_series(hourly, outages, boroughs=list(hourly.columns)).to_csv(all_path)
        print(f"All boroughs -> {all_path}")

    series_path = os.path.join(args.out_dir, OUTPUT_NAMES[args.source])
    finalise_series(hourly, outages).to_csv(series_path)
    print(f"Hourly demand ({args.source}) -> {series_path}")


if __name__ == "__main__":
    main()
