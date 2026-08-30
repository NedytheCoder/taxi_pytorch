"""Batch cleaning of NYC yellow taxi parquet files into per-month csv files.

This is the exploratory Task 1 pipeline lifted into a reusable function and
applied to every parquet file in the input folder.

The filters are order dependent: each IQR bound is computed on the frame that
the preceding filters have already reduced, so reordering the steps silently
changes the bounds. Do not resequence clean_trips().

Two passes are used:

    Pass 1  derives the three IQR upper bounds (trip_distance, trip_minutes,
            speed_mph) once, from a stratified sample of every file, so that
            all months are cleaned against the same cutoffs.
    Pass 2  streams the files one at a time, applies those fixed bounds, and
            writes csv/<stem>.csv per month.

Usage:
    python parquet_to_csv.py                        # global bounds (default)
    python parquet_to_csv.py --bounds-mode per-file # each month its own bounds
    python parquet_to_csv.py --pattern 'yellow_tripdata_2022-07.parquet'
"""

import argparse
import gc
import os
import re
from glob import glob

import pandas as pd

# Columns the cleaning decisions depend on. Pass 1 reads only these.
BOUND_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "fare_amount",
    "total_amount",
    "passenger_count",
]

# Columns every input file must provide once the schema is normalised.
REQUIRED_COLUMNS = {
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "airport_fee",
}

FILENAME_PATTERN = re.compile(r"yellow_tripdata_(\d{4})-(\d{2})")


def upper_bound(series):
    """Robust quantile upper bound: Q3 + 1.5 * IQR."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return Q3 + 1.5 * IQR


def period_from_filename(path):
    """Extract the (year, month) the file is supposed to cover from its name."""
    match = FILENAME_PATTERN.search(os.path.basename(path))
    if match is None:
        raise ValueError(
            f"Cannot read a year and month from {os.path.basename(path)}; "
            "expected a name like yellow_tripdata_2022-07.parquet"
        )
    return int(match.group(1)), int(match.group(2))


def load_raw(path, columns=None):
    """Read a parquet file and normalise the schema differences between years.

    From 2023-02 onward the TLC renamed airport_fee to Airport_fee. The arrow
    types also drift (VendorID int64 -> int32, passenger_count double -> int64)
    but pandas normalises those on read, so only the rename needs handling.
    """
    raw_data = pd.read_parquet(path, columns=columns)

    if "Airport_fee" in raw_data.columns:
        raw_data = raw_data.rename(columns={"Airport_fee": "airport_fee"})

    if columns is None:
        missing = REQUIRED_COLUMNS - set(raw_data.columns)
        if missing:
            raise ValueError(
                f"{os.path.basename(path)} is missing expected columns: "
                f"{sorted(missing)}"
            )

    return raw_data


def clean_trips(raw_data, year, month, bounds=None):
    """Apply the Task 1 cleaning pipeline to one month of trips.

    Args:
        raw_data: the raw trip table, schema already normalised by load_raw().
        year, month: the period the file is supposed to cover. Rows with pickup
            timestamps outside it are dropped; the raw files contain pickups
            dated as far off as 2001 and 2026.
        bounds: optional dict with keys trip_distance, trip_minutes and
            speed_mph holding precomputed upper bounds. When omitted, each
            bound is computed from this frame (the notebook's behaviour).

    Returns:
        (cleaned_data, bounds_used)
    """
    # Creating a copy of the raw parquet data to preserve the original data
    cleaned_data = raw_data.copy()

    # Converting the datetime columns from datetime64[us] to datetime64[ns]
    cleaned_data["tpep_pickup_datetime"] = cleaned_data["tpep_pickup_datetime"].astype("datetime64[ns]")
    cleaned_data["tpep_dropoff_datetime"] = cleaned_data["tpep_dropoff_datetime"].astype("datetime64[ns]")

    # Removing trips where pickup time is not strictly before dropoff time.
    cleaned_data = cleaned_data[cleaned_data["tpep_dropoff_datetime"] > cleaned_data["tpep_pickup_datetime"]]

    # Removing of trips with non-positive distance
    cleaned_data = cleaned_data[cleaned_data["trip_distance"] > 0]

    # Removing extreme distance outliers
    distance_bound = (
        bounds["trip_distance"] if bounds else upper_bound(cleaned_data["trip_distance"])
    )
    cleaned_data = cleaned_data[cleaned_data["trip_distance"] <= distance_bound]

    # Removing negative fares and total amounts
    cleaned_data = cleaned_data[(cleaned_data["fare_amount"] > 0) & (cleaned_data["total_amount"] > 0)]

    # Removing impossible passenger count. This also drops the rows where the
    # TLC left passenger_count null, since between() is False for NaN, and in
    # these files the nulls co-occur across RatecodeID, store_and_fwd_flag,
    # congestion_surcharge and airport_fee.
    cleaned_data = cleaned_data[cleaned_data["passenger_count"].between(1, 8)]

    # Calculating trip duration in minutes
    cleaned_data["trip_minutes"] = (cleaned_data["tpep_dropoff_datetime"] - cleaned_data["tpep_pickup_datetime"]).dt.total_seconds() / 60

    # Removal of extreme minutes outliers
    minutes_bound = (
        bounds["trip_minutes"] if bounds else upper_bound(cleaned_data["trip_minutes"])
    )
    cleaned_data = cleaned_data[cleaned_data["trip_minutes"] <= minutes_bound]

    # Calculating speed in miles per hour
    cleaned_data["speed_mph"] = (cleaned_data["trip_distance"] / cleaned_data["trip_minutes"]) * 60

    # Removing extreme speed outliers
    speed_bound = (
        bounds["speed_mph"] if bounds else upper_bound(cleaned_data["speed_mph"])
    )
    cleaned_data = cleaned_data[cleaned_data["speed_mph"] <= speed_bound]

    # Converting the pick up date to datetime format
    cleaned_data["pickup_datetime"] = cleaned_data["tpep_pickup_datetime"].astype("datetime64[ns]")

    # Converting the pick up date to the date format
    cleaned_data["pickup_date"] = cleaned_data["pickup_datetime"].dt.date

    # Removing pickup dates that aren't strictly within the file's own month
    cleaned_data = cleaned_data[(cleaned_data["pickup_datetime"].dt.year == year) & (cleaned_data["pickup_datetime"].dt.month == month)]

    # Converting the pick up date to the respective hour
    cleaned_data["pickup_hour"] = cleaned_data["tpep_pickup_datetime"].dt.hour

    # Resetting the index after all the row removals
    cleaned_data = cleaned_data.reset_index(drop=True)

    bounds_used = {
        "trip_distance": distance_bound,
        "trip_minutes": minutes_bound,
        "speed_mph": speed_bound,
    }
    return cleaned_data, bounds_used


def derive_global_bounds(paths, sample_per_file=250_000, seed=25252211):
    """Pass 1: compute one set of IQR bounds from a sample of every file.

    Sampling keeps this inside memory. Exact quantiles over all 78M rows would
    need roughly 4 GB of columns held at once; a pooled sample of a few million
    rows puts the same bounds within a rounding error of that.

    The bounds are still derived sequentially, in the same order clean_trips()
    applies them, because each one depends on the rows the previous filters
    left behind.
    """
    samples = []
    for path in paths:
        raw_sample = load_raw(path, columns=BOUND_COLUMNS)
        take = min(sample_per_file, len(raw_sample))
        samples.append(raw_sample.sample(n=take, random_state=seed))

        del raw_sample
        gc.collect()

    pooled = pd.concat(samples, ignore_index=True)
    del samples
    gc.collect()

    print(f"Deriving bounds from a pooled sample of {len(pooled):,} rows")

    pooled["tpep_pickup_datetime"] = pooled["tpep_pickup_datetime"].astype("datetime64[ns]")
    pooled["tpep_dropoff_datetime"] = pooled["tpep_dropoff_datetime"].astype("datetime64[ns]")

    pooled = pooled[pooled["tpep_dropoff_datetime"] > pooled["tpep_pickup_datetime"]]
    pooled = pooled[pooled["trip_distance"] > 0]

    distance_bound = upper_bound(pooled["trip_distance"])
    pooled = pooled[pooled["trip_distance"] <= distance_bound]

    pooled = pooled[(pooled["fare_amount"] > 0) & (pooled["total_amount"] > 0)]
    pooled = pooled[pooled["passenger_count"].between(1, 8)]

    pooled["trip_minutes"] = (pooled["tpep_dropoff_datetime"] - pooled["tpep_pickup_datetime"]).dt.total_seconds() / 60

    minutes_bound = upper_bound(pooled["trip_minutes"])
    pooled = pooled[pooled["trip_minutes"] <= minutes_bound]

    pooled["speed_mph"] = (pooled["trip_distance"] / pooled["trip_minutes"]) * 60
    speed_bound = upper_bound(pooled["speed_mph"])

    del pooled
    gc.collect()

    bounds = {
        "trip_distance": distance_bound,
        "trip_minutes": minutes_bound,
        "speed_mph": speed_bound,
    }
    print(
        "Global bounds -> "
        f"trip_distance <= {distance_bound:.3f} miles, "
        f"trip_minutes <= {minutes_bound:.3f} min, "
        f"speed_mph <= {speed_bound:.3f} mph"
    )
    return bounds


def convert_parquet_to_csv(
    input_dir="parquet",
    output_dir="csv",
    pattern="yellow_tripdata_*.parquet",
    bounds_mode="global",
    sample_per_file=250_000,
    seed=25252211,
    overwrite=False,
    manifest_name="cleaning_manifest.csv",
):
    """Clean every parquet file in input_dir and write one csv per month.

    Files are processed one at a time and released before the next is read, so
    peak memory stays at roughly one month of trips rather than all 24.

    Returns the manifest as a DataFrame: one row per file with the row counts,
    the percentage dropped, and the bounds that were actually applied.
    """
    paths = sorted(glob(os.path.join(input_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern} in {input_dir}/")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Found {len(paths)} parquet file(s) in {input_dir}/")

    bounds = None
    if bounds_mode == "global":
        bounds = derive_global_bounds(paths, sample_per_file=sample_per_file, seed=seed)
    elif bounds_mode != "per-file":
        raise ValueError(f"bounds_mode must be 'global' or 'per-file', got {bounds_mode!r}")

    manifest_rows = []
    for position, path in enumerate(paths, start=1):
        stem = os.path.splitext(os.path.basename(path))[0]
        output_path = os.path.join(output_dir, f"{stem}.csv")
        label = f"[{position}/{len(paths)}] {stem}"

        # Skipping work already done, so an interrupted run can be resumed
        if os.path.exists(output_path) and not overwrite:
            print(f"{label}: skipped, {output_path} already exists")
            continue

        # One bad file should not abort the whole batch
        try:
            year, month = period_from_filename(path)
            raw_data = load_raw(path)
            rows_in = len(raw_data)

            cleaned_data, bounds_used = clean_trips(raw_data, year, month, bounds=bounds)

            del raw_data
            gc.collect()

            rows_out = len(cleaned_data)
            cleaned_data.to_csv(output_path, index=False)

            percent_dropped = (rows_in - rows_out) / rows_in * 100
            manifest_rows.append(
                {
                    "file": os.path.basename(path),
                    "output": output_path,
                    "year": year,
                    "month": month,
                    "rows_in": rows_in,
                    "rows_out": rows_out,
                    "percent_dropped": round(percent_dropped, 3),
                    "trip_distance_bound": round(bounds_used["trip_distance"], 3),
                    "trip_minutes_bound": round(bounds_used["trip_minutes"], 3),
                    "speed_mph_bound": round(bounds_used["speed_mph"], 3),
                    "status": "ok",
                }
            )
            print(
                f"{label}: {rows_in:,} -> {rows_out:,} rows "
                f"({percent_dropped:.2f}% dropped) -> {output_path}"
            )

            del cleaned_data
            gc.collect()

        except Exception as error:
            manifest_rows.append(
                {
                    "file": os.path.basename(path),
                    "output": output_path,
                    "status": f"failed: {error}",
                }
            )
            print(f"{label}: FAILED - {error}")

    manifest = pd.DataFrame(manifest_rows)
    if not manifest.empty:
        manifest_path = os.path.join(output_dir, manifest_name)
        manifest.to_csv(manifest_path, index=False)
        print(f"\nManifest written to {manifest_path}")

        failures = manifest[manifest["status"] != "ok"]
        if not failures.empty:
            print(f"{len(failures)} file(s) failed; see the manifest for details")

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="parquet", help="folder holding the parquet files")
    parser.add_argument("--output-dir", default="csv", help="folder to write the csv files into")
    parser.add_argument("--pattern", default="yellow_tripdata_*.parquet", help="glob for the input files")
    parser.add_argument(
        "--bounds-mode",
        default="global",
        choices=["global", "per-file"],
        help="derive the IQR bounds once across all files, or separately per file",
    )
    parser.add_argument("--sample-per-file", type=int, default=250_000, help="rows sampled per file in pass 1")
    parser.add_argument("--seed", type=int, default=25252211, help="random seed for the pass 1 sample")
    parser.add_argument("--overwrite", action="store_true", help="rewrite csv files that already exist")
    args = parser.parse_args()

    convert_parquet_to_csv(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        pattern=args.pattern,
        bounds_mode=args.bounds_mode,
        sample_per_file=args.sample_per_file,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
