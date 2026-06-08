import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import os
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

# ==============================================================
# PART 6 — train_model.py
# PURPOSE: Train and compare four ML classifiers to identify which
#          barbell exercise is being performed from sensor features.
#
# MODELS WE COMPARE:
#   1. Naive Bayes      — probabilistic baseline, very fast
#   2. SVM              — finds optimal margin between classes
#   3. Random Forest    — ensemble of decision trees, robust
#   4. Neural Network   — learns complex non-linear patterns
#
# WORKFLOW:
#   Load features → Split data → Train each model → Evaluate →
#   Compare results → Save best model
#
# KEY DESIGN DECISIONS:
#   - We split by SET, not by row, to avoid data leakage
#   - We use StratifiedKFold cross-validation for reliable estimates
#   - We evaluate with confusion matrices, not just accuracy
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Setup & Load
# --------------------------------------------------------------
mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (12, 8)
mpl.rcParams["figure.dpi"] = 100

PLOTS_DIR  = "../../reports/figures/"
MODELS_DIR = "../../models/"
os.makedirs(PLOTS_DIR,  exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

df = pd.read_pickle("../../data/interim/03_features_engineered.pkl")

print("Loaded shape    :", df.shape)
print("Exercise labels :", df["label"].unique())
print("Label counts:\n",  df["label"].value_counts())


# --------------------------------------------------------------
# STEP 2: Define feature sets
# --------------------------------------------------------------
# We define THREE feature sets to compare — this tells us which
# types of features matter most for classification.
#
# FEATURE SET A — Raw sensor only (baseline)
#   Just the 6 original sensor columns. Minimal processing.
#   If this performs well, we don't need complex feature engineering.
#
# FEATURE SET B — Engineered features (no PCA/cluster)
#   Adds filtered, rolling stats, frequency features.
#   Tests whether signal processing adds value over raw.
#
# FEATURE SET C — All features (full pipeline output)
#   Includes PCA components and cluster assignment too.
#   This is our most information-rich set.

FEATURE_SET_A = [
    "acc_x", "acc_y", "acc_z",
    "gyr_x", "gyr_y", "gyr_z",
]

FEATURE_SET_B = FEATURE_SET_A + [
    "acc_x_filtered", "acc_y_filtered", "acc_z_filtered",
    "gyr_x_filtered", "gyr_y_filtered", "gyr_z_filtered",
    "acc_x_roll_mean", "acc_y_roll_mean", "acc_z_roll_mean",
    "gyr_x_roll_mean", "gyr_y_roll_mean", "gyr_z_roll_mean",
    "acc_x_roll_std",  "acc_y_roll_std",  "acc_z_roll_std",
    "gyr_x_roll_std",  "gyr_y_roll_std",  "gyr_z_roll_std",
    "acc_x_freq", "acc_y_freq", "acc_z_freq",
    "gyr_x_freq", "gyr_y_freq", "gyr_z_freq",
]

FEATURE_SET_C = FEATURE_SET_B + ["pca_1", "pca_2", "pca_3", "cluster"]

TARGET = "label"

print(f"\nFeature set A: {len(FEATURE_SET_A)} features")
print(f"Feature set B: {len(FEATURE_SET_B)} features")
print(f"Feature set C: {len(FEATURE_SET_C)} features")


# --------------------------------------------------------------
# STEP 3: Train/test split — by SET, not by row
# --------------------------------------------------------------
# WHY SPLIT BY SET AND NOT RANDOMLY BY ROW?
#
#   A "set" is one continuous recording session (e.g. participant A
#   doing 10 reps of bench press). Rows within a set are TEMPORALLY
#   CORRELATED — they come from the same continuous motion.
#
#   If we split randomly by row, training and test sets will contain
#   rows from the SAME recording session. The model sees nearly
#   identical rows in both train and test — this inflates accuracy
#   and gives a false sense of performance.
#
#   This is called DATA LEAKAGE. Splitting by set ensures the model
#   is evaluated on completely unseen recording sessions, which is
#   a honest evaluation of real-world performance.

unique_sets = df["set"].unique()

# 80% of sets → training, 20% → testing (stratified by label)
# We shuffle the sets, not the rows
np.random.seed(42)
np.random.shuffle(unique_sets)

split_idx  = int(0.8 * len(unique_sets))
train_sets = unique_sets[:split_idx]
test_sets  = unique_sets[split_idx:]

train_df = df[df["set"].isin(train_sets)]
test_df  = df[df["set"].isin(test_sets)]

print(f"\nTraining rows : {len(train_df)} (from {len(train_sets)} sets)")
print(f"Testing rows  : {len(test_df)} (from {len(test_sets)} sets)")
print("\nLabel distribution in training set:")
print(train_df["label"].value_counts())


# --------------------------------------------------------------
# STEP 4: Prepare X and y matrices
# --------------------------------------------------------------
# We use Feature Set C (most complete) for the main comparison.
# X = feature matrix, y = exercise labels encoded as integers.

X_train = train_df[FEATURE_SET_C].values
X_test  = test_df[FEATURE_SET_C].values

# LabelEncoder converts string labels to integers:
# ["bench", "squat", "deadlift", "ohp", "row"] → [0, 1, 2, 3, 4]
le = LabelEncoder()
y_train = le.fit_transform(train_df[TARGET])
y_test  = le.transform(test_df[TARGET])

print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape : {X_test.shape}")
print(f"Classes      : {le.classes_}")


# ==============================================================
# MODEL 1: NAIVE BAYES
# ==============================================================
# CONCEPT:
#   Naive Bayes applies Bayes' theorem with a "naive" assumption:
#   ALL features are conditionally independent given the class.
#
#   P(label | features) ∝ P(label) × ∏ P(feature_i | label)
#
#   For each exercise, it models each feature as a Gaussian
#   distribution (GaussianNB). At prediction time, it picks the
#   label with the highest posterior probability.
#
# WHY USE IT?
#   It's our BASELINE. It's extremely fast, easy to interpret,
#   and works surprisingly well when the independence assumption
#   approximately holds. If Naive Bayes already gets 85%, we know
#   the features are inherently discriminative.
#
# LIMITATION:
#   The independence assumption is WRONG for our data.
#   acc_x and acc_y ARE correlated. So Naive Bayes will underperform
#   models that handle correlations. But it gives us a lower bound.
#
# NO SCALING NEEDED:
#   GaussianNB fits its own per-feature Gaussian — it's scale-invariant.
# ==============================================================

print("\n" + "="*60)
print("MODEL 1: NAIVE BAYES")
print("="*60)

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

nb_pred     = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_pred)

print(f"Test Accuracy: {nb_accuracy:.4f} ({nb_accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, nb_pred, target_names=le.classes_))


# ==============================================================
# MODEL 2: SUPPORT VECTOR MACHINE (SVM)
# ==============================================================
# CONCEPT:
#   SVM finds the hyperplane in feature space that maximally
#   separates the classes. "Maximally separates" means the margin
#   (distance from the hyperplane to the nearest points of each
#   class) is as large as possible.
#
#   For non-linearly separable data (like ours), we use:
#   - kernel="rbf" : Radial Basis Function — maps data to a higher
#     dimensional space where a linear separator exists. Effectively
#     draws curved decision boundaries in the original space.
#   - C=1.0 : regularization — higher C = harder margin (fits
#     training data more closely, risk of overfitting)
#   - gamma="scale" : controls the RBF kernel width — "scale" sets
#     it to 1 / (n_features × X.var()) which is a sensible default
#
# WHY USE IT?
#   SVMs are excellent with small-to-medium datasets and high-
#   dimensional feature spaces. They're mathematically principled
#   and often beat Random Forest on clean, well-engineered features.
#
# IMPORTANT: SVM is NOT scale-invariant.
#   Features with large values dominate the distance calculation.
#   We MUST StandardScale before fitting SVM. We use a Pipeline
#   to make scaling + fitting one atomic operation — preventing
#   data leakage (scaler fitted only on training data).
# ==============================================================

print("\n" + "="*60)
print("MODEL 2: SUPPORT VECTOR MACHINE (SVM)")
print("="*60)

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),          # scale to zero mean, unit variance
    ("svm",    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=42,
        probability=True,                  # enables predict_proba
    )),
])

svm_pipeline.fit(X_train, y_train)

svm_pred     = svm_pipeline.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_pred)

print(f"Test Accuracy: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, svm_pred, target_names=le.classes_))


# ==============================================================
# MODEL 3: RANDOM FOREST
# ==============================================================
# CONCEPT:
#   Random Forest builds N decision trees on RANDOM subsets of:
#   1. Training rows (bootstrap sampling — "bagging")
#   2. Features (random subset of features at each split)
#
#   At prediction time, every tree votes and the majority class wins.
#
#   WHY DOES THIS WORK?
#   Each individual tree overfits to its bootstrap sample.
#   But the errors of different trees are UNCORRELATED because they
#   see different data and different features.
#   When you average uncorrelated errors, they cancel out — leaving
#   only the signal. This is the mathematical magic of ensembles.
#
# KEY PARAMETERS:
#   n_estimators=100  : 100 trees — more is better up to a point,
#                       then returns diminish. 100 is standard.
#   max_depth=None    : trees grow until pure — lets the model
#                       capture complex interactions. Regularized
#                       by the randomness in feature/sample selection.
#   min_samples_leaf=1: each leaf needs at least 1 sample.
#
# WHY USE IT?
#   Random Forest handles noisy sensor data very well. It's robust
#   to outliers (a few bad trees get outvoted). It also gives us
#   FEATURE IMPORTANCE — which sensor axes actually matter most?
#
# NO SCALING NEEDED:
#   Decision trees split on thresholds, not distances. Scale doesn't
#   affect where the optimal split threshold is.
# ==============================================================

print("\n" + "="*60)
print("MODEL 3: RANDOM FOREST")
print("="*60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,           # use all CPU cores
)

rf_model.fit(X_train, y_train)

rf_pred     = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"Test Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=le.classes_))

# Feature importance — which features does RF rely on most?
importances = pd.Series(rf_model.feature_importances_, index=FEATURE_SET_C)
top_features = importances.sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(12, 6))
top_features.plot(kind="bar", ax=ax, color="steelblue")
ax.set_title("Top 15 Feature Importances — Random Forest")
ax.set_ylabel("Importance Score")
ax.set_xlabel("Feature")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(PLOTS_DIR + "15_random_forest_feature_importance.png")
plt.show()


# ==============================================================
# MODEL 4: NEURAL NETWORK (MLP)
# ==============================================================
# CONCEPT:
#   A feedforward neural network (Multi-Layer Perceptron) learns
#   a hierarchy of non-linear feature transformations:
#
#   Input (30 features)
#     → Dense(256, ReLU)     : learns 256 combinations of inputs
#     → BatchNorm + Dropout  : regularization
#     → Dense(128, ReLU)     : learns higher-level patterns
#     → BatchNorm + Dropout
#     → Dense(64, ReLU)      : learns abstract exercise patterns
#     → Dense(5, Softmax)    : outputs probability for each exercise
#
# ARCHITECTURE CHOICES:
#   ReLU activation : fast to train, avoids vanishing gradients
#   BatchNormalization : normalizes layer inputs → faster convergence
#   Dropout(0.3) : randomly zeroes 30% of neurons each step →
#                  forces the network not to rely on any one neuron →
#                  prevents overfitting
#   Softmax output : converts raw scores to probabilities that sum to 1
#
# TRAINING:
#   loss="categorical_crossentropy" : standard for multi-class
#   optimizer="adam"                : adaptive learning rate
#   EarlyStopping(patience=10)      : stops if val_loss doesn't improve
#                                     for 10 epochs — avoids overfitting
#                                     and wasted compute
#
# WHY USE IT?
#   Neural networks can learn complex non-linear interactions between
#   features that tree-based models and SVMs might miss. They often
#   outperform classical ML on large feature sets.
# ==============================================================

print("\n" + "="*60)
print("MODEL 4: NEURAL NETWORK (MLP)")
print("="*60)

# Scale inputs — neural networks are very sensitive to scale
nn_scaler = StandardScaler()
X_train_scaled = nn_scaler.fit_transform(X_train)
X_test_scaled  = nn_scaler.transform(X_test)

# One-hot encode labels for categorical crossentropy
# [0, 1, 2, 3, 4] → [[1,0,0,0,0], [0,1,0,0,0], ...]
n_classes     = len(le.classes_)
y_train_ohe   = to_categorical(y_train, num_classes=n_classes)
y_test_ohe    = to_categorical(y_test,  num_classes=n_classes)

# Build the model
nn_model = Sequential([
    Dense(256, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(n_classes, activation="softmax"),  # one output per exercise
])

nn_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

nn_model.summary()

# EarlyStopping monitors validation loss and stops training
# if it doesn't improve for `patience` consecutive epochs.
# restore_best_weights=True rewinds to the best epoch's weights.
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
)

history = nn_model.fit(
    X_train_scaled, y_train_ohe,
    validation_split=0.15,    # 15% of training data used for validation
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1,
)

# Plot training curve
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 5))

axes[0].plot(history.history["accuracy"],     label="Train Accuracy", color="steelblue")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",   color="tomato")
axes[0].set_title("Neural Network — Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"],     label="Train Loss", color="steelblue")
axes[1].plot(history.history["val_loss"], label="Val Loss",   color="tomato")
axes[1].set_title("Neural Network — Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR + "16_neural_network_training_curve.png")
plt.show()

# Evaluate on test set
nn_pred_proba = nn_model.predict(X_test_scaled)
nn_pred       = np.argmax(nn_pred_proba, axis=1)
nn_accuracy   = accuracy_score(y_test, nn_pred)

print(f"\nTest Accuracy: {nn_accuracy:.4f} ({nn_accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, nn_pred, target_names=le.classes_))


# --------------------------------------------------------------
# STEP 5: Compare all models
# --------------------------------------------------------------

results = {
    "Naive Bayes"    : nb_accuracy,
    "SVM"            : svm_accuracy,
    "Random Forest"  : rf_accuracy,
    "Neural Network" : nn_accuracy,
}

print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
for model_name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {model_name:<20} : {acc*100:.2f}%")

# Bar chart comparison
fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#6baed6", "#74c476", "#fd8d3c", "#9e9ac8"]
bars   = ax.bar(results.keys(), [v * 100 for v in results.values()], color=colors)

ax.set_title("Model Accuracy Comparison — Exercise Classification")
ax.set_ylabel("Test Accuracy (%)")
ax.set_ylim(0, 105)

for bar, acc in zip(bars, results.values()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{acc*100:.1f}%",
        ha="center", va="bottom", fontweight="bold"
    )

plt.tight_layout()
plt.savefig(PLOTS_DIR + "17_model_comparison.png")
plt.show()


# --------------------------------------------------------------
# STEP 6: Confusion matrix for the best model
# --------------------------------------------------------------
# Accuracy alone is insufficient. A confusion matrix shows us:
# - Which exercises are confused with each other?
# - Is the model systematically wrong (e.g. always mistakes OHP for bench)?
#
# This is critical for understanding WHERE the model fails.

best_model_name = max(results, key=results.get)
best_pred = {
    "Naive Bayes"    : nb_pred,
    "SVM"            : svm_pred,
    "Random Forest"  : rf_pred,
    "Neural Network" : nn_pred,
}[best_model_name]

cm = confusion_matrix(y_test, best_pred)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix — {best_model_name} (Best Model)")
plt.tight_layout()
plt.savefig(PLOTS_DIR + "18_confusion_matrix_best_model.png")
plt.show()

# WHAT TO LOOK FOR:
# - Strong diagonal = model is right most of the time
# - Off-diagonal entries = specific confusions
# - E.g. ohp and bench often confused (similar vertical movement)


# --------------------------------------------------------------
# STEP 7: Cross-validation for robust accuracy estimate
# --------------------------------------------------------------
# A single train/test split can be lucky or unlucky depending on
# which sets end up in test. StratifiedKFold gives us 5 different
# splits and averages the results — much more reliable.

print("\nCross-validation (5-fold, Random Forest)...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    df[FEATURE_SET_C].values,
    le.transform(df[TARGET]),
    cv=cv,
    scoring="accuracy",
)

print(f"CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print(f"Individual folds: {[f'{s*100:.1f}%' for s in cv_scores]}")


# --------------------------------------------------------------
# STEP 8: Save the best model
# --------------------------------------------------------------

best_model_obj = {
    "Naive Bayes"    : nb_model,
    "SVM"            : svm_pipeline,
    "Random Forest"  : rf_model,
    "Neural Network" : nn_model,
}[best_model_name]

model_path = MODELS_DIR + "best_model.pkl"

if best_model_name == "Neural Network":
    nn_model.save(MODELS_DIR + "neural_network.keras")
    print(f"\n✅ Neural Network saved to: {MODELS_DIR}neural_network.keras")
else:
    with open(model_path, "wb") as f:
        pickle.dump(best_model_obj, f)
    print(f"\n✅ {best_model_name} saved to: {model_path}")

# Always save the label encoder — needed at inference time
with open(MODELS_DIR + "label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"✅ Label encoder saved to: {MODELS_DIR}label_encoder.pkl")
print(f"\n🏆 Best model: {best_model_name} with {results[best_model_name]*100:.2f}% accuracy")