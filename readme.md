# 🏋️ Fitness Tracker — Barbell Exercise Classifier & Rep Counter

An end-to-end machine learning pipeline that classifies barbell exercises
and counts repetitions from raw IMU (accelerometer + gyroscope) sensor data
collected via the MetaMotion wearable sensor.

---

## 📌 Project Overview

| | |
|---|---|
| **Goal** | Automatically identify which barbell exercise is being performed and count repetitions |
| **Sensor** | MetaMotion IMU (accelerometer @ 12.5Hz + gyroscope @ 25Hz) |
| **Exercises** | Bench Press, Squat, Deadlift, Overhead Press, Barbell Row |
| **Participants** | 5 (A, B, C, D, E) |
| **Categories** | Heavy (5 reps) and Medium (10 reps) per set |
| **Models** | Naive Bayes, SVM, Random Forest, Neural Network |

---

## 🗂️ Project Structure

```
fitness-tracker/
│
├── data/
│   ├── raw/
│   │   └── MetaMotion/          ← raw CSV files from sensor (~200+ files)
│   ├── interim/
│   │   ├── 01_data_processed.pkl       ← merged + resampled
│   │   ├── 02_outliers_removed.pkl     ← after Chauvenet + LOF
│   │   └── 03_features_engineered.pkl  ← full feature set
│   └── final/
│       └── 04_rep_counting_results.pkl ← rep counter evaluation
│
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   └── make_dataset.py       ← Part 2: raw CSV → clean pickle
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualize.py          ← Part 3: time-series plots
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── remove_outliers.py    ← Part 4: Chauvenet + LOF
│   │   ├── build_features.py     ← Part 5: FFT, PCA, rolling stats
│   │   └── DataTransformation.py ← reusable signal processing class
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_model.py        ← Part 6: train + compare models
│   │   └── LearningAlgorithms.py ← reusable ML class
│   │
│   └── counting/
│       ├── __init__.py
│       └── count_reps.py         ← Part 7: peak detection rep counter
│
├── models/
│   ├── best_model.pkl            ← saved best classifier
│   └── label_encoder.pkl         ← saved LabelEncoder
│
├── reports/
│   └── figures/                  ← all exported plots (PNG)
│
├── requirements.txt
├── setup_project.py              ← creates folder structure
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/fitness-tracker.git
cd fitness-tracker
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up folder structure
```bash
python setup_project.py
```

### 5. Add raw data
Place all MetaMotion CSV files in:
```
data/raw/MetaMotion/
```

---

## 🚀 Running the Pipeline

Run each script in order. Each step reads from the previous step's output.

```bash
# Part 2 — Read raw CSVs, merge sensors, resample, export pickle
python src/data/make_dataset.py

# Part 3 — Visualize time-series data, export plots
python src/visualization/visualize.py

# Part 4 — Remove outliers (Chauvenet + LOF), export cleaned pickle
python src/features/remove_outliers.py

# Part 5 — Engineer features (filter, FFT, PCA, clustering)
python src/features/build_features.py

# Part 6 — Train and compare all ML models
python src/models/train_model.py

# Part 7 — Count reps using custom peak detection algorithm
python src/counting/count_reps.py
```

---

## 🔬 Pipeline Architecture

```
Raw CSVs (200+ files, two sensors, five exercises)
           │
           ▼
  ┌─────────────────┐
  │  make_dataset   │  Merge acc+gyro, resample 200ms, DatetimeIndex
  └────────┬────────┘
           │  01_data_processed.pkl
           ▼
  ┌─────────────────┐
  │   visualize     │  Time-series plots per exercise, axis, participant
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │remove_outliers  │  Chauvenet criterion (per column)
  │                 │  Local Outlier Factor (multivariate)
  └────────┬────────┘
           │  02_outliers_removed.pkl
           ▼
  ┌─────────────────┐
  │ build_features  │  Interpolation → Low-pass filter → Rolling stats
  │                 │  → FFT frequency → PCA → K-Means cluster
  └────────┬────────┘
           │  03_features_engineered.pkl (30+ features)
           ▼
  ┌─────────────────┐
  │  train_model    │  Split by SET (not row) to prevent leakage
  │                 │  Naive Bayes | SVM | Random Forest | Neural Net
  │                 │  Evaluate: accuracy + confusion matrix + CV
  └────────┬────────┘
           │  best_model.pkl
           ▼
  ┌─────────────────┐
  │   count_reps    │  Butterworth filter → find_peaks()
  │                 │  Exercise-specific cutoff + distance params
  │                 │  Evaluate: MAE, MAPE, exact match rate
  └─────────────────┘
```

---

## 🤖 Models & Results

| Model | Description | Scaling Required |
|---|---|---|
| **Naive Bayes** | Probabilistic baseline, assumes feature independence | ❌ |
| **SVM (RBF)** | Maximum-margin classifier, non-linear boundaries | ✅ (Pipeline) |
| **Random Forest** | 100-tree ensemble, robust to noise, feature importance | ❌ |
| **Neural Network** | MLP with 3 hidden layers, Dropout + BatchNorm | ✅ (Pipeline) |

> Random Forest and SVM typically achieve the highest accuracy on IMU classification tasks.
> Cross-validation (5-fold stratified) is used for robust accuracy estimation.

---

## 📐 Feature Engineering

| Feature Group | Method | Columns Added |
|---|---|---|
| Raw sensor | Interpolation | 6 |
| Low-pass filtered | Butterworth (1.2Hz, order=4) | 6 |
| Rolling mean | Window=5 (1 second) | 6 |
| Rolling std | Window=5 (1 second) | 6 |
| Dominant frequency | Sliding FFT (window=14, 2.8s) | 6 |
| PCA components | StandardScale + PCA | 3 |
| Cluster assignment | K-Means (k=5) on PCA space | 1 |
| **Total** | | **34 features** |

---

## 🔢 Rep Counting Algorithm

```
Filtered signal (exercise-specific Butterworth cutoff)
           │
           ▼
     find_peaks()
       height   = mean(signal)     ← only count above-average peaks
       distance = fs / tempo_hz    ← min samples between peaks
       prominence = 0.1            ← peaks must stand out clearly
           │
           ▼
    n_peaks = number of reps
```

**Exercise-specific parameters:**

| Exercise | Cutoff (Hz) | Best Axis | Min Distance |
|---|---|---|---|
| Bench Press | 0.8 | acc_y | 6 samples |
| Squat | 0.6 | acc_y | 8 samples |
| Deadlift | 0.4 | acc_y | 12 samples |
| Overhead Press | 0.8 | acc_y | 6 samples |
| Barbell Row | 0.8 | gyr_x | 6 samples |

---

## 📊 Key Design Decisions

### 1. Split by SET not by ROW (prevents data leakage)
Rows within one recording set are temporally correlated.
Random row splitting would let the model "see" nearly identical rows
in both train and test — inflating accuracy. Splitting by set ensures
completely unseen sessions are used for evaluation.

### 2. NaN over row-dropping (for outliers)
Outlier removal replaces bad values with NaN rather than dropping rows.
This preserves the time continuity of the signal for downstream
interpolation and filtering.

### 3. Per-label outlier detection
Chauvenet's criterion computes mean/std separately within each exercise
label. A high acc_y during deadlift is normal — the same value during
rest is an outlier. Global statistics would miss this context.

### 4. Resampling by day before concatenating
Resampling a multi-day DataFrame directly creates empty 200ms buckets
for overnight gaps. Splitting by day and resampling each separately
prevents ghost NaN rows in the output.

---

## 📦 Reusable Classes

### `DataTransformation`
```python
from src.features.DataTransformation import DataTransformation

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
```

### `ClassificationAlgorithms`
```python
from src.models.LearningAlgorithms import ClassificationAlgorithms

ca = ClassificationAlgorithms(random_state=42)
rf = ca.train_random_forest(X_train, y_train, feature_names=FEATURE_COLS)
ca.evaluate(rf, X_test, y_test, "Random Forest", class_names=le.classes_)
ca.cross_validate(rf, X, y, model_name="Random Forest")
ca.compare_all_results()
ca.save_best_model()
```

---

## 🧰 Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core language |
| Pandas | 2.2.1 | Time-series DataFrames |
| NumPy | 1.26.4 | Array math, FFT |
| SciPy | 1.13.0 | Butterworth filter, FFT, stats |
| Scikit-learn | 1.4.2 | ML models, PCA, KMeans, CV |
| TensorFlow | 2.16.1 | Neural network (Keras) |
| Matplotlib | 3.8.4 | Plots and visualizations |
| Seaborn | 0.13.2 | Statistical visualizations |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

Built as a quantified-self ML project demonstrating an end-to-end
sensor data pipeline from raw IMU readings to a deployed exercise
classifier and repetition counter.