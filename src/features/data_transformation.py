import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==============================================================
# DataTransformation.py
# PURPOSE: A reusable class that wraps all signal processing
#          operations used across the pipeline into one place.
#
# WHY A SEPARATE CLASS?
#   In build_features.py we defined butterworth_lowpass(),
#   compute_dominant_frequency() etc. as standalone functions.
#   That works for a single script, but when you have multiple
#   files (build_features.py, count_reps.py, train_model.py)
#   all needing the same operations, you end up copy-pasting
#   the same functions everywhere.
#
#   A class solves this by:
#   1. Single source of truth — fix a bug once, fixed everywhere
#   2. Stateful operations — PCA and Scaler need to be FITTED
#      on training data and then APPLIED to test data. A class
#      can hold the fitted object as an attribute between calls.
#   3. Clean API — DataTransformation(df).apply_lowpass("acc_y")
#      is much more readable than butterworth_lowpass(df["acc_y"].values, 1.2, 5.0, 4)
#
# HOW IT'S USED:
#   from DataTransformation import DataTransformation
#   dt = DataTransformation(df)
#   df_filtered  = dt.apply_lowpass_filter(col="acc_y", cutoff=1.2)
#   df_pca       = dt.apply_pca(cols=SENSOR_COLS, n_components=3)
#   df_freq      = dt.compute_frequency_features(cols=SENSOR_COLS)
#   df_clustered = dt.compute_temporal_abstraction(cols=SENSOR_COLS, ws=5)
# ==============================================================


class DataTransformation:
    """
    A stateful transformation class for IMU sensor DataFrames.

    Wraps all signal processing steps used in the fitness tracker
    pipeline: low-pass filtering, PCA, FFT frequency extraction,
    and rolling temporal abstraction.

    Attributes:
        df      : the working DataFrame (modified in-place by each method)
        fs      : sampling frequency in Hz (default 5Hz = 200ms windows)
        pca     : fitted PCA object (available after apply_pca())
        scaler  : fitted StandardScaler (available after apply_pca())
    """

    def __init__(self, df: pd.DataFrame, fs: float = 5.0):
        """
        Args:
            df : pd.DataFrame — the sensor DataFrame to transform.
                 Must have a DatetimeIndex and sensor columns.
            fs : float — sampling frequency in Hz.
                 Default 5.0Hz matches our 200ms resampling from Part 2.
        """
        # Store a copy so we never mutate the caller's original DataFrame
        self.df     = df.copy()
        self.fs     = fs
        self.pca    = None    # populated after apply_pca()
        self.scaler = None    # populated after apply_pca()


    # ==============================================================
    # METHOD 1: LOW-PASS BUTTERWORTH FILTER
    # ==============================================================
    # Removes high-frequency noise from sensor signal.
    # Keeps only the low-frequency exercise movement component.
    #
    # PARAMETERS:
    #   col    : which column to filter (e.g. "acc_y")
    #   cutoff : frequency cutoff in Hz — everything above this is removed
    #   order  : filter steepness — higher = sharper cutoff, more phase risk
    #
    # RETURNS: self (for method chaining — see example at bottom)
    # ==============================================================

    def apply_lowpass_filter(
        self,
        col: str,
        cutoff: float = 1.2,
        order: int = 4,
    ) -> "DataTransformation":
        """
        Apply a zero-phase Butterworth low-pass filter to one column.
        Adds a new column: {col}_filtered.

        Args:
            col    : column name to filter
            cutoff : cutoff frequency in Hz (default 1.2Hz)
            order  : filter order (default 4)

        Returns:
            self — enables method chaining
        """
        # Normalize cutoff to Nyquist frequency (0–1 range)
        nyquist       = 0.5 * self.fs
        normal_cutoff = cutoff / nyquist

        # Design filter coefficients
        b, a = butter(order, normal_cutoff, btype="low", analog=False)

        # filtfilt: apply forward + backward to eliminate phase shift
        # Phase shift would time-displace the filtered signal vs raw —
        # bad for rep counting where timing matters
        signal   = self.df[col].values
        filtered = filtfilt(b, a, signal)

        self.df[col + "_filtered"] = filtered

        return self   # enables: dt.apply_lowpass_filter("acc_x").apply_lowpass_filter("acc_y")


    def apply_lowpass_filter_all(
        self,
        cols: list,
        cutoff: float = 1.2,
        order: int = 4,
    ) -> "DataTransformation":
        """
        Convenience method: apply low-pass filter to multiple columns at once.

        Args:
            cols   : list of column names
            cutoff : cutoff frequency in Hz
            order  : filter order

        Returns:
            self
        """
        for col in cols:
            self.apply_lowpass_filter(col, cutoff=cutoff, order=order)
        return self


    # ==============================================================
    # METHOD 2: PCA — Principal Component Analysis
    # ==============================================================
    # Reduces 6 correlated sensor axes to N uncorrelated components.
    #
    # WHY STATEFUL?
    #   PCA must be FITTED on training data only. If we fit on all data
    #   (including test), test data influences the transformation —
    #   data leakage. By storing the fitted PCA as self.pca, we can:
    #     dt.apply_pca(train_cols)    → fits PCA on training data
    #     dt.transform_pca(test_cols) → applies same fitted PCA to test
    #
    # WHY SCALE FIRST?
    #   Accelerometer: values in g (small)
    #   Gyroscope: values in deg/s (large)
    #   PCA maximizes variance — large-scale features dominate unfairly.
    #   StandardScaler brings all features to mean=0, std=1.
    # ==============================================================

    def apply_pca(
        self,
        cols: list,
        n_components: int = 3,
        prefix: str = "pca_",
    ) -> "DataTransformation":
        """
        Fit and apply PCA to the specified columns.
        Adds new columns: pca_1, pca_2, ... pca_n.

        Args:
            cols         : list of column names to use as input to PCA
            n_components : number of principal components to keep
            prefix       : column name prefix for output components

        Returns:
            self
        """
        # Scale to unit variance before PCA
        self.scaler = StandardScaler()
        X_scaled    = self.scaler.fit_transform(self.df[cols])

        # Fit PCA
        self.pca    = PCA(n_components=n_components)
        X_pca       = self.pca.fit_transform(X_scaled)

        # Add components as new columns
        for i in range(n_components):
            self.df[f"{prefix}{i + 1}"] = X_pca[:, i]

        # Report explained variance — useful for deciding n_components
        explained = self.pca.explained_variance_ratio_
        total     = sum(explained) * 100
        print(f"PCA: {n_components} components explain {total:.1f}% of variance")
        for i, var in enumerate(explained):
            print(f"  PC{i+1}: {var*100:.1f}%")

        return self


    def transform_pca(
        self,
        cols: list,
        prefix: str = "pca_",
    ) -> "DataTransformation":
        """
        Apply a PREVIOUSLY FITTED PCA to new data (e.g. test set).
        Must call apply_pca() first to fit the PCA and scaler.

        Args:
            cols   : same column list used when fitting
            prefix : same prefix used when fitting

        Returns:
            self
        """
        if self.pca is None or self.scaler is None:
            raise RuntimeError(
                "PCA not yet fitted. Call apply_pca() on training data first."
            )

        X_scaled = self.scaler.transform(self.df[cols])   # transform, not fit_transform
        X_pca    = self.pca.transform(X_scaled)

        n_components = X_pca.shape[1]
        for i in range(n_components):
            self.df[f"{prefix}{i + 1}"] = X_pca[:, i]

        return self


    # ==============================================================
    # METHOD 3: FREQUENCY FEATURES via FFT
    # ==============================================================
    # Extracts the dominant frequency of each sensor column using
    # a sliding window Fast Fourier Transform.
    #
    # CONCEPT:
    #   FFT decomposes a time window into constituent sine waves.
    #   The frequency with the highest amplitude = dominant frequency.
    #   This captures the "tempo" of the exercise — how fast the
    #   person is moving the barbell, regardless of signal amplitude.
    #
    # SLIDING WINDOW:
    #   We compute FFT over a window of `window_size` samples ending
    #   at each timestamp. This gives a frequency feature at every
    #   point in time, not just at the end of a set.
    #
    # WHY THIS IS POWERFUL:
    #   Two people doing bench press at different speeds look different
    #   in the time domain. But both have the SAME dominant frequency.
    #   Frequency features make the classifier speed-invariant.
    # ==============================================================

    def compute_frequency_features(
        self,
        cols: list,
        window_size: int = 14,
    ) -> "DataTransformation":
        """
        Compute dominant FFT frequency for each column using a sliding window.
        Adds new columns: {col}_freq for each col in cols.

        Args:
            cols        : list of sensor column names
            window_size : number of samples per FFT window
                          14 samples × 200ms = 2.8 seconds

        Returns:
            self
        """
        for col in cols:
            dominant_freqs = []

            for i in range(len(self.df)):
                # Lookback window ending at current index
                start  = max(0, i - window_size + 1)
                window = self.df[col].iloc[start : i + 1].values

                freq = self._dominant_frequency(window)
                dominant_freqs.append(freq)

            self.df[col + "_freq"] = dominant_freqs

        return self


    def _dominant_frequency(self, signal: np.ndarray) -> float:
        """
        Private helper: compute the dominant frequency of a signal chunk.

        Args:
            signal : 1D numpy array of sensor values

        Returns:
            float — dominant frequency in Hz
        """
        n = len(signal)
        if n < 2:
            return 0.0

        # FFT returns complex numbers — take absolute value for magnitude
        magnitudes = np.abs(fft(signal))

        # Frequency axis: fftfreq gives the frequency for each FFT bin
        # d = 1/fs = time per sample = 0.2 seconds
        freqs = fftfreq(n, d=1.0 / self.fs)

        # Only consider positive frequencies (FFT output is symmetric)
        pos_mask = freqs > 0
        if not pos_mask.any():
            return 0.0

        pos_freqs = freqs[pos_mask]
        pos_mags  = magnitudes[pos_mask]

        return float(pos_freqs[np.argmax(pos_mags)])


    # ==============================================================
    # METHOD 4: TEMPORAL ABSTRACTION — Rolling Statistics
    # ==============================================================
    # Computes rolling mean and std over a time window.
    #
    # WHY ROLLING STATS?
    #   A single sensor reading tells us the value RIGHT NOW.
    #   Rolling mean tells us the AVERAGE over the past N samples —
    #   captures the magnitude of the movement.
    #   Rolling std tells us the VARIABILITY — captures dynamics.
    #
    #   Together they encode: "for the past 1 second, the sensor
    #   averaged 0.4g with a standard deviation of 0.2g" — far more
    #   informative than a single instantaneous reading.
    #
    # min_periods=1:
    #   At the start of a recording, we don't have a full window yet.
    #   min_periods=1 computes stats on however many samples are
    #   available rather than producing NaN for the first window_size rows.
    # ==============================================================

    def compute_temporal_abstraction(
        self,
        cols: list,
        window_size: int = 5,
    ) -> "DataTransformation":
        """
        Compute rolling mean and std for each column.
        Adds columns: {col}_roll_mean and {col}_roll_std.

        Args:
            cols        : list of sensor column names
            window_size : rolling window in samples
                          5 samples × 200ms = 1 second

        Returns:
            self
        """
        for col in cols:
            self.df[col + "_roll_mean"] = (
                self.df[col]
                .rolling(window=window_size, min_periods=1)
                .mean()
            )
            self.df[col + "_roll_std"] = (
                self.df[col]
                .rolling(window=window_size, min_periods=1)
                .std()
                .fillna(0)   # std of a single value is NaN → replace with 0
            )

        return self


    # ==============================================================
    # METHOD 5: INTERPOLATION — Fill NaNs from outlier removal
    # ==============================================================
    # Replaces NaN values (left by outlier removal in Part 4) with
    # linearly interpolated values using surrounding valid readings.
    #
    # WHY LINEAR (not mean)?
    #   Sensor data is a continuous physical signal.
    #   If acc_y goes [0.3, NaN, 0.5], the physically correct
    #   estimate is 0.4 — not the global mean of 1.1.
    #   Linear interpolation honours the signal's continuity.
    # ==============================================================

    def interpolate_missing(
        self,
        cols: list = None,
        method: str = "linear",
    ) -> "DataTransformation":
        """
        Fill NaN values using interpolation.

        Args:
            cols   : columns to interpolate (default: all numeric columns)
            method : interpolation method (default: "linear")

        Returns:
            self
        """
        if cols is None:
            cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        self.df[cols] = self.df[cols].interpolate(
            method=method,
            limit_direction="both",   # handles NaNs at start and end
        )

        remaining_nans = self.df[cols].isna().sum().sum()
        if remaining_nans > 0:
            print(f"⚠️  {remaining_nans} NaNs remain after interpolation")
        else:
            print("✅ All NaNs filled successfully")

        return self


    # ==============================================================
    # METHOD 6: GET RESULT
    # ==============================================================

    def get_df(self) -> pd.DataFrame:
        """
        Return the transformed DataFrame.
        Call this at the end of a method chain.

        Returns:
            pd.DataFrame — the fully transformed dataset
        """
        return self.df.copy()


    def get_feature_columns(self, exclude: list = None) -> list:
        """
        Return all numeric feature column names, optionally
        excluding metadata columns like label, participant, set.

        Args:
            exclude : list of column names to exclude

        Returns:
            list of column names
        """
        if exclude is None:
            exclude = ["label", "participant", "category", "set", "cluster"]

        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c not in exclude]


# ==============================================================
# USAGE EXAMPLE — how build_features.py uses this class
# ==============================================================
#
#   from DataTransformation import DataTransformation
#
#   SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
#
#   dt = DataTransformation(df, fs=5.0)
#
#   # Method chaining — each method returns self
#   df_transformed = (
#       dt
#       .interpolate_missing(cols=SENSOR_COLS)
#       .apply_lowpass_filter_all(cols=SENSOR_COLS, cutoff=1.2)
#       .compute_temporal_abstraction(cols=SENSOR_COLS, window_size=5)
#       .compute_frequency_features(cols=SENSOR_COLS, window_size=14)
#       .apply_pca(cols=SENSOR_COLS, n_components=3)
#       .get_df()
#   )
#
#   print(df_transformed.shape)
#   print(df_transformed.columns.tolist())
#
# ==============================================================


if __name__ == "__main__":
    # Quick smoke test — run this file directly to verify it works
    import os

    pkl_path = "../../data/interim/02_outliers_removed.pkl"

    if not os.path.exists(pkl_path):
        print(f"❌ File not found: {pkl_path}")
        print("   Run remove_outliers.py first to generate this file.")
    else:
        df = pd.read_pickle(pkl_path)
        SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]

        print("Running DataTransformation smoke test...")
        print(f"Input shape: {df.shape}")

        dt = DataTransformation(df, fs=5.0)

        df_out = (
            dt
            .interpolate_missing(cols=SENSOR_COLS)
            .apply_lowpass_filter_all(cols=SENSOR_COLS, cutoff=1.2)
            .compute_temporal_abstraction(cols=SENSOR_COLS, window_size=5)
            .compute_frequency_features(cols=SENSOR_COLS, window_size=14)
            .apply_pca(cols=SENSOR_COLS, n_components=3)
            .get_df()
        )

        print(f"\nOutput shape : {df_out.shape}")
        print(f"New columns  : {[c for c in df_out.columns if c not in df.columns]}")
        print("\n✅ DataTransformation smoke test passed!")