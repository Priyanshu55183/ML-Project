import pandas as pd
from glob import glob
import os

# ==============================================================
# PART 2 — make_dataset.py
# PURPOSE: Read raw accelerometer + gyroscope CSV files from the
#          MetaMotion sensor, extract metadata from filenames,
#          merge the two sensors into one DataFrame, resample to
#          a common frequency, and export a clean pickle file.
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Define the path to raw data
# --------------------------------------------------------------
# All raw CSV files from the MetaMotion sensor live here.
# Using a relative path so the project is portable across machines.
DATA_PATH = "../../data/raw/MetaMotion/"

# glob() returns a list of ALL file paths matching the pattern.
# "*.csv" means — give me every CSV file in that folder.
files = glob(DATA_PATH + "*.csv")

print(f"Total CSV files found: {len(files)}")
# Expected: ~200+ files (acc + gyro for each participant-exercise-set combo)


# --------------------------------------------------------------
# STEP 2: Understand the filename structure
# --------------------------------------------------------------
# Each filename encodes 3 pieces of metadata we need:
#
#   A  -  bench  -  heavy2  -  rpe8  _MetaWear_2019-01-11T16...Accelerometer...csv
#   |       |          |
#   |       |          └── category  → "heavy" or "medium"
#   |       └──────────── label      → exercise name e.g. "bench", "squat"
#   └──────────────────── participant → "A", "B", "C", "D", "E"
#
# We split the filename on "-" to pull out these three fields.


# --------------------------------------------------------------
# STEP 3: Core function — read all files and build two DataFrames
# --------------------------------------------------------------
# We keep accelerometer and gyroscope data SEPARATE at this stage
# because they run at different sampling rates:
#   Accelerometer → 12.5 Hz  (one reading every 80ms)
#   Gyroscope     → 25.0 Hz  (one reading every 40ms)
# Merging before resampling would create NaN-heavy rows.

def read_data_from_files(files):
    """
    Reads all MetaMotion CSV files, extracts participant/label/category
    from the filename, and returns two DataFrames:
      - acc_df  : all accelerometer readings
      - gyr_df  : all gyroscope readings

    Each row is tagged with participant, label, category, and a set number
    (set = one continuous recording session for one exercise).
    """

    acc_df = pd.DataFrame()   # will hold all accelerometer data
    gyr_df = pd.DataFrame()   # will hold all gyroscope data

    acc_set = 1   # unique ID counter for each accelerometer recording
    gyr_set = 1   # unique ID counter for each gyroscope recording

    for f in files:

        # --- Extract metadata from filename ---
        # f looks like: "../../data/raw/MetaMotion/A-bench-heavy2-rpe8_MetaWear_...csv"

        participant = f.split("-")[0].replace(DATA_PATH, "")
        # Split on "-" → ["...MetaMotion/A", "bench", "heavy2", "rpe8_MetaWear_..."]
        # Index [0] → "...MetaMotion/A"
        # Replace the path prefix → "A"

        label = f.split("-")[1]
        # Index [1] → "bench" (the exercise name)

        category = f.split("-")[2].rstrip("123").rstrip("_MetaWear_2019")
        # Index [2] → "heavy2"
        # rstrip("123") removes trailing digits → "heavy"
        # rstrip("_MetaWear_2019") cleans any leftover suffix

        # --- Read the CSV into a DataFrame ---
        df = pd.read_csv(f)

        # --- Tag every row with its metadata ---
        df["participant"] = participant
        df["label"]       = label
        df["category"]    = category

        # --- Route into the correct collector DataFrame ---
        if "Accelerometer" in f:
            df["set"] = acc_set   # tag with set number
            acc_set  += 1         # increment for next file
            acc_df    = pd.concat([acc_df, df])

        if "Gyroscope" in f:
            df["set"] = gyr_set
            gyr_set  += 1
            gyr_df    = pd.concat([gyr_df, df])

    # ----------------------------------------------------------
    # STEP 4: Set a proper DateTime index
    # ----------------------------------------------------------
    # The sensor stores timestamps as "epoch (ms)" — milliseconds
    # since Jan 1 1970 (Unix time). We convert to a real datetime
    # so we can resample by time windows later.

    acc_df.index = pd.to_datetime(acc_df["epoch (ms)"], unit="ms")
    gyr_df.index = pd.to_datetime(gyr_df["epoch (ms)"], unit="ms")

    # ----------------------------------------------------------
    # STEP 5: Drop columns we no longer need
    # ----------------------------------------------------------
    # After indexing by datetime, the raw time columns are redundant.
    # Keeping them wastes memory and causes confusion.

    columns_to_drop = ["epoch (ms)", "time (01:00)", "elapsed (s)"]

    for col in columns_to_drop:
        if col in acc_df.columns:
            del acc_df[col]
        if col in gyr_df.columns:
            del gyr_df[col]

    return acc_df, gyr_df


# --------------------------------------------------------------
# STEP 6: Run the function
# --------------------------------------------------------------
acc_df, gyr_df = read_data_from_files(files)

print("Accelerometer DataFrame shape:", acc_df.shape)
print("Gyroscope DataFrame shape    :", gyr_df.shape)
print("\nAcc columns :", acc_df.columns.tolist())
print("Gyr columns :", gyr_df.columns.tolist())


# --------------------------------------------------------------
# STEP 7: Merge accelerometer + gyroscope into one DataFrame
# --------------------------------------------------------------
# acc_df has columns: x, y, z, participant, label, category, set
# gyr_df has columns: x, y, z, participant, label, category, set
#
# We take only the first 3 columns (x, y, z) from acc_df, and
# join on the datetime index with gyr_df (which carries the metadata).
# axis=1 means we join COLUMN-WISE (side by side, not stacked).

data_merged = pd.concat([acc_df.iloc[:, :3], gyr_df], axis=1)

# Rename all columns clearly so we know which sensor each came from
data_merged.columns = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "participant",
    "label",
    "category",
    "set",
]

print("\nMerged DataFrame shape:", data_merged.shape)
print(data_merged.head())


# --------------------------------------------------------------
# STEP 8: Resample to a common frequency (200ms windows)
# --------------------------------------------------------------
# Problem: acc runs at 12.5Hz, gyro at 25Hz → timestamps don't align.
# Solution: resample BOTH to a 200ms window (5Hz) by taking the MEAN
#           of all readings that fall within each 200ms bucket.
#
# For categorical columns (participant, label, category, set) we use
# "last" — take the last value in each 200ms window (they're all the
# same within one set anyway, so any aggregation works).

sampling_config = {
    "acc_x":       "mean",
    "acc_y":       "mean",
    "acc_z":       "mean",
    "gyr_x":       "mean",
    "gyr_y":       "mean",
    "gyr_z":       "mean",
    "participant": "last",
    "label":       "last",
    "category":    "last",
    "set":         "last",
}

# WHY split by day first?
# resample() on a multi-day DataFrame creates empty 200ms buckets
# for the gaps between days (e.g. overnight). Splitting by day and
# resampling each day separately prevents those ghost rows.

days = [g for _, g in data_merged.groupby(pd.Grouper(freq="D"))]

data_resampled = pd.concat([
    df.resample(rule="200ms").apply(sampling_config).dropna()
    for df in days
])

# "set" was resampled as float (mean of floats) — cast back to int
data_resampled["set"] = data_resampled["set"].astype("int")

print("\nResampled DataFrame shape:", data_resampled.shape)
print(data_resampled.dtypes)


# --------------------------------------------------------------
# STEP 9: Export as pickle
# --------------------------------------------------------------
# Why pickle and not CSV?
# 1. Pickle preserves the DatetimeIndex exactly — no re-parsing needed.
# 2. Pickle preserves dtypes (int, float, category) — no type inference.
# 3. Much faster to read back than a large CSV.
#
# Downside: not human-readable. That's fine — this is an interim file
# only used by the next stage of our pipeline.

output_path = "../../data/interim/01_data_processed.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
data_resampled.to_pickle(output_path)

print(f"\n✅ Data exported to: {output_path}")
print(f"   Shape: {data_resampled.shape}")
print(f"   Date range: {data_resampled.index.min()} → {data_resampled.index.max()}")