import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.signal import butter, filtfilt, find_peaks
import os

# ==============================================================
# PART 7 — count_reps.py
# PURPOSE: Count the number of repetitions performed in each
#          exercise set using a custom peak-detection algorithm.
#
# THE CORE IDEA:
#   Every barbell repetition creates a periodic pattern in the
#   sensor signal. One complete rep = one full oscillation.
#   If we smooth the signal and find the peaks, each peak = one rep.
#
# WHY A CUSTOM ALGORITHM (not a pre-built one)?
#   Off-the-shelf step counters are tuned for walking/running.
#   Barbell exercises are slower, more deliberate, and vary a lot
#   between exercises. We need exercise-specific tuning.
#
# THE PIPELINE:
#   Raw signal
#     → Low-pass filter (smooth out noise)
#     → Select best axis (most signal, least noise)
#     → find_peaks() with exercise-specific parameters
#     → Count peaks = count reps
#     → Compare to ground truth → evaluate accuracy
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Setup & Load
# --------------------------------------------------------------
mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

PLOTS_DIR = "../../reports/figures/"
os.makedirs(PLOTS_DIR, exist_ok=True)

df = pd.read_pickle("../../data/interim/03_features_engineered.pkl")

print("Dataset shape:", df.shape)
print("Exercises    :", df["label"].unique())
print("Sets         :", df["set"].nunique())


# --------------------------------------------------------------
# STEP 2: Ground truth — how many reps should there be?
# --------------------------------------------------------------
# The dataset uses two categories:
#   "heavy" sets → 5 reps per set  (heavier weight, fewer reps)
#   "medium" sets → 10 reps per set (lighter weight, more reps)
#
# We also know the study used these exact rep counts, so we can
# use this as our ground truth to evaluate the algorithm.

GROUND_TRUTH_REPS = {
    "bench"    : {"heavy": 5, "medium": 10},
    "squat"    : {"heavy": 5, "medium": 10},
    "deadlift" : {"heavy": 5, "medium": 10},
    "ohp"      : {"heavy": 5, "medium": 10},
    "row"      : {"heavy": 5, "medium": 10},
}

print("\nGround truth reps per set:")
for exercise, cats in GROUND_TRUTH_REPS.items():
    print(f"  {exercise:<12}: heavy={cats['heavy']}, medium={cats['medium']}")


# ==============================================================
# STEP 3: The Low-Pass Filter (same as Part 5)
# ==============================================================
# We re-apply the Butterworth filter here because the rep counter
# needs a VERY SMOOTH signal — even smoother than what we used
# for feature engineering.
#
# KEY DIFFERENCE FROM PART 5:
#   In Part 5 we used cutoff=1.2Hz to preserve exercise detail.
#   Here we use EXERCISE-SPECIFIC cutoffs because:
#   - Deadlift is slow → lower cutoff (0.4Hz) → smoother
#   - Bench press is faster → higher cutoff (0.8Hz) → more detail
#
#   If the cutoff is too LOW:  peaks merge → undercounts reps
#   If the cutoff is too HIGH: noise creates false peaks → overcounts
#
# This exercise-specific tuning is the "custom" part of our algorithm.
# ==============================================================

# Exercise-specific low-pass filter cutoff frequencies (Hz)
# Tuned empirically by inspecting the signal for each exercise
EXERCISE_CUTOFFS = {
    "bench"    : 0.8,   # ~0.8 reps/sec — moderate speed
    "squat"    : 0.6,   # ~0.6 reps/sec — slower, heavier
    "deadlift" : 0.4,   # ~0.4 reps/sec — slowest movement
    "ohp"      : 0.8,   # similar to bench press
    "row"      : 0.8,   # moderate speed
}

# Best axis for peak detection per exercise
# Chosen by inspecting which axis shows the clearest rep pattern
# (highest amplitude oscillation with lowest noise)
EXERCISE_BEST_AXIS = {
    "bench"    : "acc_y",   # vertical barbell movement
    "squat"    : "acc_y",   # vertical body+bar movement
    "deadlift" : "acc_y",   # vertical pull
    "ohp"      : "acc_y",   # vertical press overhead
    "row"      : "gyr_x",   # rotational pull — gyro captures it better
}

def butterworth_lowpass(data, cutoff, fs=5.0, order=4):
    """
    Zero-phase Butterworth low-pass filter.
    (Same as Part 5 — see there for full explanation)
    """
    nyquist       = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a          = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, data)


# ==============================================================
# STEP 4: Peak Detection — the heart of the algorithm
# ==============================================================
# scipy.signal.find_peaks() finds local maxima in a 1D signal.
#
# KEY PARAMETERS we tune per exercise:
#
#   height    : minimum peak height — filters out tiny noise bumps
#               Set to the mean of the signal (peaks must be above average)
#
#   distance  : minimum NUMBER OF SAMPLES between two valid peaks
#               This prevents double-counting one rep as two.
#               e.g. distance=20 at 5Hz = minimum 4 seconds between peaks
#               Too small → noise peaks counted
#               Too large → real peaks merged/missed
#
#   prominence: how much a peak stands out from surrounding signal
#               Prevents counting shoulders of a peak as separate peaks
#
# The correct distance value = (sampling_rate / expected_reps_per_second)
# For a deadlift at 0.4 reps/sec at 5Hz: distance = 5/0.4 = 12.5 → 12
# ==============================================================

# Minimum samples between peaks — derived from expected rep tempo
# distance = sampling_rate / expected_rep_frequency
EXERCISE_PEAK_DISTANCE = {
    "bench"    : int(5 / 0.8),   # = 6 samples (1.2 seconds between peaks)
    "squat"    : int(5 / 0.6),   # = 8 samples (1.6 seconds)
    "deadlift" : int(5 / 0.4),   # = 12 samples (2.4 seconds)
    "ohp"      : int(5 / 0.8),   # = 6 samples
    "row"      : int(5 / 0.8),   # = 6 samples
}


def count_reps_for_set(set_data, label, visualize=False, set_id=None):
    """
    Count repetitions for a single exercise set.

    Args:
        set_data  : DataFrame — rows for one set (one recording session)
        label     : str       — exercise name (e.g. "bench")
        visualize : bool      — whether to plot the signal + peaks
        set_id    : int       — set number (for plot title)

    Returns:
        int — number of detected repetitions
    """
    # Get exercise-specific parameters
    cutoff    = EXERCISE_CUTOFFS.get(label, 0.8)
    best_axis = EXERCISE_BEST_AXIS.get(label, "acc_y")
    distance  = EXERCISE_PEAK_DISTANCE.get(label, 6)

    # Extract the raw signal for the best axis
    raw_signal = set_data[best_axis].values

    if len(raw_signal) < 10:
        # Not enough data points to detect peaks reliably
        return 0

    # Apply low-pass filter to smooth the signal
    filtered_signal = butterworth_lowpass(raw_signal, cutoff=cutoff)

    # Detect peaks
    # height=mean ensures we only count peaks above the average value
    # prominence=0.1 filters out tiny local bumps
    peaks, peak_properties = find_peaks(
        filtered_signal,
        height=np.mean(filtered_signal),
        distance=distance,
        prominence=0.1,
    )

    n_reps = len(peaks)

    if visualize:
        fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(20, 8), sharex=True)

        # Top: raw signal
        axes[0].plot(raw_signal, color="tomato", alpha=0.7, linewidth=1, label="Raw Signal")
        axes[0].set_title(f"Set {set_id} — {label.upper()} — Raw {best_axis}")
        axes[0].set_ylabel("Sensor Value")
        axes[0].legend()

        # Bottom: filtered signal with detected peaks marked
        axes[1].plot(filtered_signal, color="steelblue", linewidth=2, label="Filtered Signal")
        axes[1].plot(
            peaks,
            filtered_signal[peaks],
            "v",                       # downward triangle marker
            color="tomato",
            markersize=12,
            label=f"Detected Peaks = {n_reps} reps",
            zorder=5,
        )
        axes[1].axhline(
            y=np.mean(filtered_signal),
            color="gray", linestyle="--", alpha=0.5, label="Mean (height threshold)"
        )
        axes[1].set_title(f"Filtered Signal — {cutoff}Hz cutoff | {n_reps} reps detected")
        axes[1].set_xlabel("Sample (200ms each)")
        axes[1].set_ylabel("Sensor Value")
        axes[1].legend()

        plt.suptitle(
            f"Rep Counter — Set {set_id} | Exercise: {label} | "
            f"Axis: {best_axis} | Reps: {n_reps}",
            fontsize=13
        )
        plt.tight_layout()
        plt.savefig(PLOTS_DIR + f"19_rep_count_set_{set_id}_{label}.png")
        plt.show()

    return n_reps


# --------------------------------------------------------------
# STEP 5: Run on all sets and collect results
# --------------------------------------------------------------
# Loop through every unique set in the dataset, count reps,
# compare to ground truth, and record the error.

results = []

# Visualize a sample of one set per exercise
visualized_labels = set()

for set_id in df["set"].unique():

    set_data = df[df["set"] == set_id]
    label    = set_data["label"].iloc[0]
    category = set_data["category"].iloc[0]

    # Should we visualize this set?
    # Only visualize the first occurrence of each exercise label
    should_visualize = label not in visualized_labels
    if should_visualize:
        visualized_labels.add(label)

    # Count reps
    detected_reps = count_reps_for_set(
        set_data,
        label,
        visualize=should_visualize,
        set_id=set_id,
    )

    # Ground truth
    true_reps = GROUND_TRUTH_REPS[label][category]

    # Error metrics
    error     = detected_reps - true_reps          # signed error (over/under)
    abs_error = abs(error)                          # absolute error
    pct_error = abs_error / true_reps * 100         # percentage error

    results.append({
        "set"           : set_id,
        "label"         : label,
        "category"      : category,
        "true_reps"     : true_reps,
        "detected_reps" : detected_reps,
        "error"         : error,
        "abs_error"     : abs_error,
        "pct_error"     : pct_error,
    })

results_df = pd.DataFrame(results)

print("\n" + "="*60)
print("REP COUNTING RESULTS")
print("="*60)
print(results_df.to_string(index=False))


# --------------------------------------------------------------
# STEP 6: Evaluate accuracy
# --------------------------------------------------------------
# We evaluate the rep counter using three metrics:
#
# 1. Mean Absolute Error (MAE):
#    Average |detected - true| across all sets.
#    "On average, we're off by X reps per set."
#
# 2. Mean Absolute Percentage Error (MAPE):
#    Average percentage error.
#    "On average, we're off by X% per set."
#
# 3. Exact match rate:
#    % of sets where detected == true (perfect count).
#    The strictest metric.

mae         = results_df["abs_error"].mean()
mape        = results_df["pct_error"].mean()
exact_match = (results_df["error"] == 0).mean() * 100

print(f"\n{'='*60}")
print("EVALUATION SUMMARY")
print(f"{'='*60}")
print(f"Mean Absolute Error (MAE)    : {mae:.2f} reps")
print(f"Mean Abs % Error (MAPE)      : {mape:.1f}%")
print(f"Exact Match Rate             : {exact_match:.1f}%")

# Per-exercise breakdown
print("\nPer-Exercise MAE:")
per_exercise = results_df.groupby("label")["abs_error"].mean()
for exercise, err in per_exercise.items():
    print(f"  {exercise:<12}: {err:.2f} reps average error")


# --------------------------------------------------------------
# STEP 7: Visualize — predicted vs true reps per exercise
# --------------------------------------------------------------
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 7))

# Left: Scatter — predicted vs true (perfect = diagonal line)
axes[0].scatter(
    results_df["true_reps"],
    results_df["detected_reps"],
    c=results_df["label"].astype("category").cat.codes,
    cmap="tab10", alpha=0.7, s=60, edgecolors="white"
)
max_reps = results_df[["true_reps", "detected_reps"]].max().max() + 2
axes[0].plot([0, max_reps], [0, max_reps], "k--", alpha=0.5, label="Perfect prediction")
axes[0].set_title("Predicted vs True Reps")
axes[0].set_xlabel("True Reps")
axes[0].set_ylabel("Detected Reps")
axes[0].legend()

# Right: Box plot of errors per exercise
results_df.boxplot(column="error", by="label", ax=axes[1])
axes[1].axhline(y=0, color="tomato", linestyle="--", alpha=0.7, label="Zero error")
axes[1].set_title("Rep Count Error Distribution by Exercise")
axes[1].set_xlabel("Exercise")
axes[1].set_ylabel("Error (Detected - True)")
plt.suptitle("")
plt.tight_layout()
plt.savefig(PLOTS_DIR + "20_rep_counting_evaluation.png")
plt.show()

# WHAT TO LOOK FOR:
# - Scatter plot: points close to the diagonal = accurate counter
# - Box plot: boxes centered near 0 = unbiased
#             Boxes above 0 = consistently overcounting
#             Boxes below 0 = consistently undercounting


# --------------------------------------------------------------
# STEP 8: Over/under counting analysis
# --------------------------------------------------------------
# Does the algorithm systematically overcount or undercount?
# This tells us which direction to tune our parameters.

overcount  = (results_df["error"] > 0).sum()
undercount = (results_df["error"] < 0).sum()
exact      = (results_df["error"] == 0).sum()

print(f"\nOvercounting  (detected > true): {overcount} sets")
print(f"Undercounting (detected < true): {undercount} sets")
print(f"Exact count   (detected = true): {exact} sets")

if overcount > undercount:
    print("\n⚠️  Tendency to OVERCOUNT → increase 'distance' parameter or lower cutoff")
elif undercount > overcount:
    print("\n⚠️  Tendency to UNDERCOUNT → decrease 'distance' parameter or raise cutoff")
else:
    print("\n✅  No systematic bias — algorithm is well-calibrated")


# --------------------------------------------------------------
# STEP 9: Export results
# --------------------------------------------------------------
output_path = "../../data/final/04_rep_counting_results.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
results_df.to_pickle(output_path)

print(f"\n✅ Results exported to: {output_path}")
print(f"\n🏁 Pipeline complete!")
print(f"   • Exercises classified with ML model (Part 6)")
print(f"   • Repetitions counted with custom algorithm (Part 7)")
print(f"   • MAE: {mae:.2f} reps | MAPE: {mape:.1f}% | Exact Match: {exact_match:.1f}%")