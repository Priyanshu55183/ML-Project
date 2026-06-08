import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

# ==============================================================
# PART 5 — build_features.py
# PURPOSE: Transform the cleaned raw sensor data into a rich
#          feature set that a machine learning model can use.
#
# WHY FEATURE ENGINEERING?
#   Raw acc_x, acc_y, acc_z values at a single timestamp tell us
#   almost nothing on their own. "acc_y = 0.3g" — is that a squat
#   going down? A bench press at the top? A deadlift at rest?
#   We can't tell from one number.
#
#   But if we know: "the DOMINANT FREQUENCY of acc_y over the last
#   2.5 seconds is 0.8Hz AND the PCA component 1 is 1.2" — now we
#   have meaningful, discriminative information.
#
# FEATURES WE BUILD:
#   1. Interpolation         — fill NaNs left by outlier removal
#   2. Low-Pass Filter       — remove high-frequency noise
#   3. Time-domain features  — mean, std, rolling statistics
#   4. Frequency features    — FFT to extract dominant frequencies
#   5. PCA components        — reduce 6 axes to fewer components
#   6. K-Means clustering    — unsupervised exercise grouping
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Setup & Load
# --------------------------------------------------------------
mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

PLOTS_DIR = "../../reports/figures/"
os.makedirs(PLOTS_DIR, exist_ok=True)

df = pd.read_pickle("../../data/interim/02_outliers_removed.pkl")

SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]

print("Loaded shape:", df.shape)
print("NaN counts before interpolation:")
print(df[SENSOR_COLS].isna().sum())


# ==============================================================
# FEATURE 1: INTERPOLATION — Fill NaNs from outlier removal
# ==============================================================
# WHY INTERPOLATE?
#   We replaced outlier values with NaN in Part 4. Most ML models
#   cannot handle NaN inputs — they either crash or silently produce
#   wrong results.
#
# WHY LINEAR INTERPOLATION (not mean/median imputation)?
#   Our data is a TIME SERIES. If acc_y goes 0.3, NaN, 0.5, it's
#   almost certainly 0.4 in between — the signal is continuous.
#   Linear interpolation uses the surrounding time context to make
#   a physically sensible estimate. Mean imputation would just
#   paste the global average regardless of what's happening locally.
#
# METHOD: interpolate(method="linear")
#   Fills NaN by drawing a straight line between the last valid
#   value before and the first valid value after the gap.
#   limit_direction="both" handles NaNs at the start/end of the series.

df_interpolated = df.copy()
df_interpolated[SENSOR_COLS] = df_interpolated[SENSOR_COLS].interpolate(
    method="linear", limit_direction="both"
)

print("\nNaN counts after interpolation:")
print(df_interpolated[SENSOR_COLS].isna().sum())
# Should be all zeros


# ==============================================================
# FEATURE 2: LOW-PASS BUTTERWORTH FILTER
# ==============================================================
# WHY FILTER?
#   Sensor data contains two types of signal:
#     - LOW FREQUENCY  (< ~5Hz) : the actual exercise movement
#     - HIGH FREQUENCY (> ~5Hz) : sensor noise, vibration, electrical
#
#   We want the movement signal. The noise is irrelevant and will
#   confuse the model. A low-pass filter lets low frequencies through
#   and blocks high frequencies.
#
# WHY BUTTERWORTH specifically?
#   Butterworth is "maximally flat" — it passes frequencies below the
#   cutoff with virtually no distortion, and suppresses above the
#   cutoff smoothly. No ripple in the passband. Perfect for sensor data
#   where we want to preserve the shape of the movement waveform.
#
# PARAMETERS:
#   - order=4       : steepness of the cutoff. Higher order = sharper
#                     rolloff but more phase distortion. 4 is a
#                     standard balance.
#   - cutoff=1.2Hz  : human barbell movements happen at 0.3–1.2Hz
#                     (a fast squat = ~1 rep/sec). We cut at 1.2Hz
#                     to preserve the fastest realistic movement.
#   - fs=5Hz        : our sampling rate after the 200ms resampling
#                     (1000ms / 200ms = 5 samples per second)
#
# filtfilt() applies the filter TWICE — once forward, once backward.
# This cancels out any phase shift, so the filtered signal is
# perfectly time-aligned with the original.
# ==============================================================

def butterworth_lowpass(data, cutoff=1.2, fs=5.0, order=4):
    """
    Apply a zero-phase Butterworth low-pass filter to a 1D array.

    Args:
        data   : array-like  — the raw sensor signal
        cutoff : float       — cutoff frequency in Hz
        fs     : float       — sampling frequency in Hz
        order  : int         — filter order (steepness)

    Returns:
        numpy array — the filtered signal
    """
    # Nyquist frequency = half the sampling rate
    # We normalize the cutoff relative to Nyquist (range 0–1)
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist   # e.g. 1.2 / 2.5 = 0.48

    # Design the filter — get numerator (b) and denominator (a) coefficients
    b, a = butter(order, normal_cutoff, btype="low", analog=False)

    # Apply filter forward + backward to remove phase shift
    filtered = filtfilt(b, a, data)
    return filtered


# Apply to all sensor columns
df_filtered = df_interpolated.copy()

for col in SENSOR_COLS:
    df_filtered[col + "_filtered"] = butterworth_lowpass(df_filtered[col].values)

# Visualize: raw vs filtered for bench press acc_y
bench_df = df_filtered[df_filtered["label"] == "bench"].iloc[:200]

fig, ax = plt.subplots(figsize=(20, 5))
ax.plot(bench_df["acc_y"].values, label="Raw", color="tomato", alpha=0.6, linewidth=1)
ax.plot(bench_df["acc_y_filtered"].values, label="Filtered (Butterworth 1.2Hz)", color="steelblue", linewidth=2)
ax.set_title("Bench Press acc_y — Raw vs Low-Pass Filtered")
ax.set_xlabel("Sample")
ax.set_ylabel("Acceleration (g)")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR + "11_lowpass_filter_comparison.png")
plt.show()

# WHAT TO NOTICE:
# The filtered signal (blue) is a smooth version of the raw (red).
# High-frequency jitter is gone. The underlying rep pattern
# (one smooth wave per repetition) is now clearly visible.


# ==============================================================
# FEATURE 3: TIME-DOMAIN STATISTICAL FEATURES (Rolling Window)
# ==============================================================
# WHY ROLLING STATISTICS?
#   A single timestamp value tells us the sensor reading RIGHT NOW.
#   A rolling mean/std over the past N samples tells us the PATTERN
#   over a time window — much more useful for classifying movements
#   that happen over multiple seconds.
#
# WINDOW SIZE = 5 (5 × 200ms = 1 second):
#   One second captures roughly one full rep for most exercises.
#   It's a natural "feature window" for barbell movements.
#
# FEATURES ADDED:
#   - rolling_mean : average value over the window (captures magnitude)
#   - rolling_std  : variability over the window (captures dynamics)
# ==============================================================

WINDOW_SIZE = 5   # 5 samples × 200ms = 1 second

for col in SENSOR_COLS:
    df_filtered[col + "_roll_mean"] = (
        df_filtered[col].rolling(window=WINDOW_SIZE, min_periods=1).mean()
    )
    df_filtered[col + "_roll_std"] = (
        df_filtered[col].rolling(window=WINDOW_SIZE, min_periods=1).std().fillna(0)
    )

print("\nColumns after time-domain features:", df_filtered.shape[1])


# ==============================================================
# FEATURE 4: FREQUENCY-DOMAIN FEATURES (FFT)
# ==============================================================
# WHY FREQUENCY FEATURES?
#   The same exercise done at different speeds looks different in
#   the time domain but has the SAME dominant frequency.
#   Frequency features make the model speed-invariant.
#
# HOW FFT WORKS:
#   Fast Fourier Transform decomposes a time-series signal into
#   its constituent sine waves. The output tells us:
#     "This signal is composed of: 0.5Hz at amplitude 2.1,
#      0.8Hz at amplitude 3.4, 1.1Hz at amplitude 0.9, ..."
#
#   The frequency with the HIGHEST amplitude = dominant frequency.
#   That dominant frequency is our feature — it represents the
#   "tempo" of the exercise movement.
#
# APPROACH: sliding window FFT
#   We compute FFT over a fixed-length window (ws=14 samples = 2.8s)
#   and slide it across the signal. This gives a frequency feature
#   at every timestamp, not just at the end of the recording.
#
#   ws=14 is chosen because:
#   - Long enough to resolve frequencies down to 1/2.8s ≈ 0.36Hz
#     (slow deadlift tempo) without aliasing
#   - Short enough to capture local changes in movement tempo
# ==============================================================

def compute_dominant_frequency(signal, fs=5.0):
    """
    Compute the dominant frequency of a signal using FFT.

    Args:
        signal : array-like — time-series values
        fs     : float      — sampling frequency in Hz

    Returns:
        float — the frequency (Hz) with the highest FFT magnitude
    """
    n = len(signal)
    if n < 2:
        return 0.0

    # Compute FFT magnitudes — take absolute value of complex output
    fft_magnitudes = np.abs(fft(signal))

    # Corresponding frequency bins for each FFT output
    freqs = fftfreq(n, d=1.0 / fs)

    # Only look at POSITIVE frequencies (FFT output is symmetric)
    positive_freq_mask = freqs > 0
    positive_freqs     = freqs[positive_freq_mask]
    positive_mags      = fft_magnitudes[positive_freq_mask]

    if len(positive_mags) == 0:
        return 0.0

    # Return the frequency at maximum magnitude
    dominant_freq = positive_freqs[np.argmax(positive_mags)]
    return dominant_freq


# Apply sliding window FFT to each sensor column
FREQ_WINDOW = 14   # 14 samples × 200ms = 2.8 seconds

for col in SENSOR_COLS:
    dominant_freqs = []

    for i in range(len(df_filtered)):
        # Take a window ending at index i (look-back window)
        start = max(0, i - FREQ_WINDOW + 1)
        window_signal = df_filtered[col].iloc[start : i + 1].values
        dominant_freqs.append(compute_dominant_frequency(window_signal))

    df_filtered[col + "_freq"] = dominant_freqs

print("Columns after frequency features:", df_filtered.shape[1])

# Visualize dominant frequency per exercise for acc_y
fig, ax = plt.subplots(figsize=(20, 5))
for label in df_filtered["label"].unique():
    label_freqs = df_filtered[df_filtered["label"] == label]["acc_y_freq"]
    ax.hist(label_freqs, alpha=0.5, label=label, bins=30)

ax.set_title("Distribution of Dominant Frequency (acc_y) by Exercise")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Count")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR + "12_dominant_frequency_distribution.png")
plt.show()

# WHAT TO NOTICE:
# Different exercises cluster at different frequencies.
# Bench press ≈ 0.7–1.0Hz, deadlift ≈ 0.4–0.6Hz (slower), etc.
# This separation is exactly what makes frequency a powerful feature.


# ==============================================================
# FEATURE 5: PCA — Principal Component Analysis
# ==============================================================
# WHY PCA?
#   We have 6 sensor axes: acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z.
#   Many of these are CORRELATED — when the barbell moves in acc_y,
#   it often also moves in acc_z. Having correlated features:
#     1. Wastes model capacity (two features saying the same thing)
#     2. Can cause multicollinearity problems in linear models
#
#   PCA finds NEW axes (principal components) that:
#     - Are uncorrelated with each other (orthogonal)
#     - Are ordered by how much variance they explain
#     - Can represent most of the signal in fewer dimensions
#
# HOW IT WORKS:
#   PCA computes the eigenvectors of the covariance matrix of our
#   6-column sensor data. Each eigenvector is a "principal component"
#   — a linear combination of the 6 original axes.
#   The eigenvalues tell us how much variance each component captures.
#
# WE KEEP 3 COMPONENTS:
#   Typically the first 3 PCA components explain 90%+ of the variance
#   in IMU data. The rest is mostly noise.
#
# IMPORTANT: We StandardScale BEFORE PCA.
#   Accelerometer values are in g (0–3g range).
#   Gyroscope values are in deg/s (0–500 range).
#   Without scaling, PCA would be dominated by gyroscope simply
#   because its numbers are bigger — not because it's more important.
# ==============================================================

N_COMPONENTS = 3

# Scale the 6 sensor columns to zero mean, unit variance
scaler = StandardScaler()
sensor_values_scaled = scaler.fit_transform(df_filtered[SENSOR_COLS])

# Fit PCA
pca = PCA(n_components=N_COMPONENTS)
pca_components = pca.fit_transform(sensor_values_scaled)

# Add to DataFrame
for i in range(N_COMPONENTS):
    df_filtered[f"pca_{i+1}"] = pca_components[:, i]

# How much variance does each component explain?
explained = pca.explained_variance_ratio_
for i, var in enumerate(explained):
    print(f"PCA component {i+1}: {var * 100:.1f}% of variance explained")
print(f"Total explained: {sum(explained) * 100:.1f}%")

# Visualize PCA component 1 vs 2 coloured by exercise label
fig, ax = plt.subplots(figsize=(10, 8))
for label in df_filtered["label"].unique():
    mask = df_filtered["label"] == label
    ax.scatter(
        df_filtered.loc[mask, "pca_1"],
        df_filtered.loc[mask, "pca_2"],
        label=label, alpha=0.3, s=5
    )
ax.set_title("PCA Component 1 vs 2 — Coloured by Exercise")
ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR + "13_pca_scatter.png")
plt.show()

# WHAT TO NOTICE:
# If exercises form distinct clusters in PCA space, it means
# the sensor data genuinely separates exercises — a great sign
# that our classifier will work well.


# ==============================================================
# FEATURE 6: K-MEANS CLUSTERING
# ==============================================================
# WHY CLUSTERING?
#   This is our UNSUPERVISED validation step. We let the algorithm
#   discover groupings in the data WITHOUT telling it the labels.
#   If K-Means with k=5 finds 5 clusters that align with our 5
#   exercises, it confirms the data has real, learnable structure.
#
#   The cluster assignment itself also becomes a FEATURE — a learned
#   categorical feature that the supervised classifier can use.
#
# WHY K=5?
#   We have 5 exercises. We set k=5 so each cluster should ideally
#   correspond to one exercise. In practice some overlap is expected.
#
# WHY ON PCA COMPONENTS (not raw sensor)?
#   PCA components are uncorrelated and low-dimensional — perfect
#   for KMeans which uses Euclidean distance. High-dimensional,
#   correlated features make KMeans less effective (curse of
#   dimensionality).
#
# HOW TO CHOOSE K IN GENERAL? The Elbow Method:
#   Run KMeans for k=1..10, plot the inertia (within-cluster sum
#   of squared distances). The "elbow" where inertia stops dropping
#   steeply is the optimal k. Here we know k=5 from domain knowledge.
# ==============================================================

K = 5   # 5 exercises

kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(df_filtered[["pca_1", "pca_2", "pca_3"]])

df_filtered["cluster"] = cluster_labels

# Visualize clusters vs true labels side by side
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 8))

# Left: K-Means clusters (unsupervised — no labels used)
scatter = axes[0].scatter(
    df_filtered["pca_1"], df_filtered["pca_2"],
    c=df_filtered["cluster"], cmap="tab10", alpha=0.3, s=5
)
axes[0].set_title("K-Means Clusters (Unsupervised)")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
plt.colorbar(scatter, ax=axes[0], label="Cluster")

# Right: True exercise labels (supervised ground truth)
label_map = {label: i for i, label in enumerate(df_filtered["label"].unique())}
true_labels_numeric = df_filtered["label"].map(label_map)

scatter2 = axes[1].scatter(
    df_filtered["pca_1"], df_filtered["pca_2"],
    c=true_labels_numeric, cmap="tab10", alpha=0.3, s=5
)
axes[1].set_title("True Exercise Labels")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
plt.colorbar(scatter2, ax=axes[1], label="Exercise")

plt.suptitle("K-Means Clusters vs True Labels in PCA Space", fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR + "14_kmeans_vs_true_labels.png")
plt.show()

# WHAT TO NOTICE:
# If the cluster plot (left) looks similar to the label plot (right),
# K-Means has independently discovered the same groupings as the
# ground-truth labels — strong evidence that the features are good.


# --------------------------------------------------------------
# STEP 2: Assemble the final feature set
# --------------------------------------------------------------
# Collect ALL features we've built into one clean DataFrame.
# This is what gets fed to the classifier in Part 6.

feature_cols = (
    SENSOR_COLS                                              # raw (interpolated)
    + [c + "_filtered"  for c in SENSOR_COLS]               # low-pass filtered
    + [c + "_roll_mean" for c in SENSOR_COLS]               # rolling mean
    + [c + "_roll_std"  for c in SENSOR_COLS]               # rolling std
    + [c + "_freq"      for c in SENSOR_COLS]               # dominant frequency
    + [f"pca_{i+1}"     for i in range(N_COMPONENTS)]       # PCA components
    + ["cluster"]                                            # K-Means cluster
    + ["label", "participant", "category", "set"]           # metadata
)

df_features = df_filtered[feature_cols].copy()

print(f"\nFinal feature DataFrame shape: {df_features.shape}")
print(f"Number of features (excl. metadata): {len(feature_cols) - 4}")
print("\nFeature columns:")
for col in feature_cols:
    print(f"  {col}")


# --------------------------------------------------------------
# STEP 3: Export
# --------------------------------------------------------------
output_path = "../../data/interim/03_features_engineered.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df_features.to_pickle(output_path)

print(f"\n✅ Feature dataset exported to: {output_path}")
print(f"   Shape: {df_features.shape}")