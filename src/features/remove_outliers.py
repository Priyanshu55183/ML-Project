import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import chi2
from sklearn.neighbors import LocalOutlierFactor
import os

# ==============================================================
# PART 4 — remove_outliers.py
# PURPOSE: Detect and remove outliers from the sensor data using
#          two complementary methods:
#            1. Chauvenet's Criterion  — statistical, per-column
#            2. Local Outlier Factor   — density-based, multi-column
#
# WHY REMOVE OUTLIERS?
#   Sensor data is noisy. The MetaMotion sensor occasionally
#   records garbage values — spikes, dropouts, calibration errors.
#   If we feed these into our model, it learns the wrong patterns.
#   Outlier removal is about PROTECTING the model from bad data.
#
# WHY TWO METHODS?
#   No single method is perfect:
#   - Chauvenet's works column by column — good for isolated spikes
#   - LOF works across all columns simultaneously — catches subtle
#     combinations of values that are individually normal but
#     collectively anomalous (e.g. acc_x=0.5 is fine, gyr_z=0.5
#     is fine, but BOTH at the same time during a squat is weird)
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Setup
# --------------------------------------------------------------
mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

PLOTS_DIR = "../../reports/figures/"
os.makedirs(PLOTS_DIR, exist_ok=True)

df = pd.read_pickle("../../data/interim/01_data_processed.pkl")

# These are the 6 columns we care about — the raw sensor readings.
# We never apply outlier detection to metadata columns like label/participant.
SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]

print("Dataset shape:", df.shape)
print("Sensor columns:", SENSOR_COLS)


# --------------------------------------------------------------
# STEP 2: Visualize the raw distributions BEFORE outlier removal
# --------------------------------------------------------------
# Before removing anything, plot box plots per exercise per column.
# This gives us a visual baseline — we can see how many extreme
# values exist and where they come from.
#
# Box plot anatomy reminder:
#   - Box = 25th to 75th percentile (the "middle 50%")
#   - Line inside box = median
#   - Whiskers = 1.5 × IQR beyond the box
#   - Dots beyond whiskers = potential outliers

fig, axes = plt.subplots(nrows=1, ncols=len(SENSOR_COLS), figsize=(20, 5))

for i, col in enumerate(SENSOR_COLS):
    df.boxplot(column=col, by="label", ax=axes[i])
    axes[i].set_title(col)
    axes[i].set_xlabel("Exercise")

plt.suptitle("Sensor Value Distributions by Exercise (BEFORE Outlier Removal)")
plt.tight_layout()
plt.savefig(PLOTS_DIR + "07_boxplots_before_outlier_removal.png")
plt.show()


# ==============================================================
# METHOD 1: CHAUVENET'S CRITERION
# ==============================================================
# CONCEPT:
#   Chauvenet's criterion asks: "Given that we have N data points
#   drawn from a normal distribution, what is the probability of
#   observing a value as extreme as this one?"
#
#   If that probability is so low that we'd expect fewer than 0.5
#   such observations in our entire dataset, we flag it as an outlier.
#
# FORMULA:
#   1. Compute mean (μ) and standard deviation (σ) of the column
#   2. Compute z-score for each point: z = |x - μ| / σ
#   3. Compute the probability of seeing a z-score this extreme
#      using the normal CDF: p = 2 × (1 - Φ(|z|))
#      where Φ is the standard normal CDF
#   4. If p × N < 0.5  →  flag as outlier
#      (i.e. we'd expect fewer than 0.5 occurrences of this value)
#
# WHY PER COLUMN?
#   Each sensor axis has its own distribution and scale. We compute
#   mean and std separately for each column to be fair to each axis.
#
# WHY PER EXERCISE LABEL?
#   A value of acc_y = 3g might be normal during a deadlift but
#   an outlier during a rest period. Computing stats globally would
#   miss this context. We group by label first.
# ==============================================================

def chauvenet_criterion(dataset, col):
    """
    Marks rows as outliers using Chauvenet's criterion for a single column.

    Args:
        dataset : DataFrame — the full dataset
        col     : str       — the column to check

    Returns:
        DataFrame with a new boolean column f"{col}_outlier"
        True  = outlier  (should be removed)
        False = normal   (keep)
    """
    # Work on a copy — never mutate the original
    dataset = dataset.copy()
    dataset[col + "_outlier"] = False   # default: not an outlier

    # Apply criterion separately within each exercise label
    # so each exercise's own distribution is used as the reference
    for label in dataset["label"].unique():

        # Get the subset for this exercise
        label_mask = dataset["label"] == label
        values = dataset.loc[label_mask, col]

        n   = len(values)           # number of observations
        mu  = values.mean()         # mean of this column for this exercise
        std = values.std()          # standard deviation

        if std == 0:
            # All values are identical — no outliers possible
            continue

        # Z-score: how many standard deviations from the mean?
        z_scores = np.abs((values - mu) / std)

        # Probability of seeing a z-score this extreme under a normal distribution
        # scipy.stats.norm.cdf(z) = Φ(z) — the cumulative normal probability
        # 2 × (1 - Φ(|z|)) gives the two-tailed probability
        from scipy.stats import norm
        probabilities = 2 * (1 - norm.cdf(z_scores))

        # Chauvenet's rule: flag if expected occurrences < 0.5
        # Expected occurrences = probability × sample size
        outlier_mask = probabilities * n < 0.5

        # Write the boolean flags back into the main dataset
        dataset.loc[label_mask, col + "_outlier"] = outlier_mask.values

    return dataset


# --------------------------------------------------------------
# STEP 3: Apply Chauvenet's to all sensor columns
# --------------------------------------------------------------
# We run the criterion column by column and accumulate the results.
# A row is only removed if it is flagged as an outlier in ANY column
# (we use OR logic — one bad axis is enough to discard the reading).

outlier_free_df = df.copy()

for col in SENSOR_COLS:
    outlier_free_df = chauvenet_criterion(outlier_free_df, col)

# How many outliers did we find per column?
for col in SENSOR_COLS:
    n_outliers = outlier_free_df[col + "_outlier"].sum()
    pct = 100 * n_outliers / len(outlier_free_df)
    print(f"{col}: {n_outliers} outliers ({pct:.2f}%)")


# --------------------------------------------------------------
# STEP 4: Replace outlier values with NaN (don't drop rows yet)
# --------------------------------------------------------------
# WHY NaN instead of dropping the row?
#   Because a row might be an outlier in acc_x but perfectly fine
#   in all other columns. Dropping the whole row throws away good
#   data. Instead we NaN out only the bad value in the bad column.
#   Downstream steps (e.g. interpolation, resampling) can fill NaNs.

for col in SENSOR_COLS:
    outlier_col = col + "_outlier"
    outlier_free_df.loc[outlier_free_df[outlier_col] == True, col] = np.nan
    # Drop the helper boolean column — we don't need it downstream
    outlier_free_df.drop(columns=[outlier_col], inplace=True)

print("\nNaN counts after Chauvenet removal:")
print(outlier_free_df[SENSOR_COLS].isna().sum())


# --------------------------------------------------------------
# STEP 5: Visualize the effect — before vs after (one column)
# --------------------------------------------------------------
# Pick bench press, acc_y as our example and plot the raw signal
# alongside the cleaned signal to see what was removed.

label_example = "bench"
col_example   = "acc_y"

raw      = df[df["label"] == label_example][col_example]
cleaned  = outlier_free_df[outlier_free_df["label"] == label_example][col_example]

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(20, 8), sharex=True)

axes[0].plot(raw.reset_index(drop=True), color="tomato", label="Raw (with outliers)", linewidth=0.8)
axes[0].set_title("BEFORE — Bench Press acc_y")
axes[0].set_ylabel("Acceleration (g)")
axes[0].legend()

axes[1].plot(cleaned.reset_index(drop=True), color="steelblue", label="After Chauvenet", linewidth=0.8)
axes[1].set_title("AFTER Chauvenet's Criterion — Bench Press acc_y")
axes[1].set_ylabel("Acceleration (g)")
axes[1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR + "08_chauvenet_before_after.png")
plt.show()


# ==============================================================
# METHOD 2: LOCAL OUTLIER FACTOR (LOF)
# ==============================================================
# CONCEPT:
#   LOF is a density-based method. Instead of looking at a single
#   column, it looks at ALL sensor columns simultaneously.
#
#   The core idea:
#   - For each point, find its K nearest neighbours in the
#     6-dimensional sensor space (acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z)
#   - Measure how dense the neighbourhood around that point is
#   - Compare it to the density of its neighbours' neighbourhoods
#   - If a point lives in a much LESS dense region than its neighbours,
#     it is an outlier
#
#   LOF score:
#     ~1.0  → point is in a region as dense as its neighbours (normal)
#     >> 1.0 → point is in a sparse region compared to its neighbours (outlier)
#
# WHY LOF AFTER CHAUVENET?
#   Chauvenet catches univariate outliers (one column at a time).
#   LOF catches multivariate outliers — combinations of values that
#   are individually normal but collectively anomalous.
#
# PARAMETER: n_neighbors=20
#   The number of neighbours to consider. Too small = noisy results.
#   Too large = misses local structure. 20 is a solid default for
#   sensor data of this size.
# ==============================================================

def apply_lof(dataset, sensor_cols, n_neighbors=20):
    """
    Applies Local Outlier Factor across all sensor columns simultaneously.
    Flags outliers by setting their sensor values to NaN.

    Args:
        dataset     : DataFrame
        sensor_cols : list of column names to use for LOF
        n_neighbors : int — K for the KNN search inside LOF

    Returns:
        DataFrame with outlier sensor values replaced by NaN
    """
    dataset = dataset.copy()

    # LOF needs a clean numeric matrix — drop rows with NaN first
    # (NaNs from Chauvenet step would break the distance calculation)
    valid_mask = dataset[sensor_cols].notna().all(axis=1)
    X = dataset.loc[valid_mask, sensor_cols].values

    # Fit LOF — contamination="auto" lets sklearn estimate the proportion
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination="auto")
    labels = lof.fit_predict(X)
    # fit_predict returns: +1 = inlier,  -1 = outlier

    # Map the predictions back to the original DataFrame index
    outlier_indices = dataset.loc[valid_mask].index[labels == -1]

    print(f"\nLOF detected {len(outlier_indices)} multivariate outliers "
          f"({100 * len(outlier_indices) / len(dataset):.2f}%)")

    # Replace outlier values with NaN across ALL sensor columns
    dataset.loc[outlier_indices, sensor_cols] = np.nan

    return dataset, outlier_indices


outlier_free_df, lof_outlier_indices = apply_lof(outlier_free_df, SENSOR_COLS)

print("\nNaN counts after LOF removal:")
print(outlier_free_df[SENSOR_COLS].isna().sum())


# --------------------------------------------------------------
# STEP 6: Visualize LOF effect — before vs after
# --------------------------------------------------------------

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(20, 8), sharex=True)

# Use the Chauvenet-cleaned data as "before LOF" baseline
before_lof = df[df["label"] == label_example][col_example]
after_lof  = outlier_free_df[outlier_free_df["label"] == label_example][col_example]

axes[0].plot(before_lof.reset_index(drop=True), color="darkorange",
             label="After Chauvenet (before LOF)", linewidth=0.8)
axes[0].set_title("BEFORE LOF — Bench Press acc_y")
axes[0].set_ylabel("Acceleration (g)")
axes[0].legend()

axes[1].plot(after_lof.reset_index(drop=True), color="steelblue",
             label="After LOF", linewidth=0.8)
axes[1].set_title("AFTER LOF — Bench Press acc_y")
axes[1].set_ylabel("Acceleration (g)")
axes[1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR + "09_lof_before_after.png")
plt.show()


# --------------------------------------------------------------
# STEP 7: Final box plots AFTER outlier removal
# --------------------------------------------------------------
# Compare to the box plots we made at the start (Step 2).
# The tails should be shorter, and extreme dots should be gone.

fig, axes = plt.subplots(nrows=1, ncols=len(SENSOR_COLS), figsize=(20, 5))

for i, col in enumerate(SENSOR_COLS):
    outlier_free_df.boxplot(column=col, by="label", ax=axes[i])
    axes[i].set_title(col)
    axes[i].set_xlabel("Exercise")

plt.suptitle("Sensor Value Distributions by Exercise (AFTER Outlier Removal)")
plt.tight_layout()
plt.savefig(PLOTS_DIR + "10_boxplots_after_outlier_removal.png")
plt.show()


# --------------------------------------------------------------
# STEP 8: Export the cleaned dataset
# --------------------------------------------------------------
# We export with NaNs intact — we do NOT drop rows here.
# The feature engineering step (Part 5) will handle NaNs via
# interpolation. Keeping rows means we preserve the time index.

output_path = "../../data/interim/02_outliers_removed.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
outlier_free_df.to_pickle(output_path)

print(f"\n✅ Cleaned data exported to: {output_path}")
print(f"   Shape             : {outlier_free_df.shape}")
print(f"   Total NaNs        : {outlier_free_df[SENSOR_COLS].isna().sum().sum()}")
print(f"   % data retained   : {100 * outlier_free_df[SENSOR_COLS].notna().mean().mean():.1f}%")