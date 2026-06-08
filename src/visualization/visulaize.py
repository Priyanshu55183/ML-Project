import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import os

# ==============================================================
# PART 3 — visualize.py
# PURPOSE: Load the cleaned dataset and create a series of plots
#          to visually understand the sensor signal patterns for
#          each exercise, participant, and sensor axis.
#
# WHY VISUALIZE FIRST?
#   Before building any model, you must understand your data.
#   Visualization answers:
#     - Do different exercises look different in the signal?
#     - Are there obvious outliers or sensor glitches?
#     - Which axis (x, y, z) carries the most information?
#     - Do heavy vs medium sets look different?
#     - Do participants perform exercises differently?
# ==============================================================


# --------------------------------------------------------------
# STEP 1: Global plot settings
# --------------------------------------------------------------
# These settings apply to ALL plots in this file.
# Setting them once here keeps every plot consistent in style.

mpl.style.use("seaborn-v0_8-deep")   # clean background, good contrast
mpl.rcParams["figure.figsize"] = (20, 5)   # wide figures — good for time series
mpl.rcParams["figure.dpi"] = 100

# Output folder for saving plots
PLOTS_DIR = "../../reports/figures/"
os.makedirs(PLOTS_DIR, exist_ok=True)


# --------------------------------------------------------------
# STEP 2: Load the processed data
# --------------------------------------------------------------
# We load the pickle we created in make_dataset.py.
# The DatetimeIndex is preserved — essential for time series plotting.

df = pd.read_pickle("../../data/interim/01_data_processed.pkl")

print("Dataset shape    :", df.shape)
print("Columns          :", df.columns.tolist())
print("Exercises (labels):", df["label"].unique())
print("Participants     :", df["participant"].unique())
print("Categories       :", df["category"].unique())
print("Date range       :", df.index.min(), "→", df.index.max())


# --------------------------------------------------------------
# STEP 3: Plot a single set — the simplest possible look
# --------------------------------------------------------------
# A "set" is one continuous recording session (e.g. participant A
# doing 10 reps of bench press). Set 1 is the first recorded session.
#
# WHY: Before anything complex, just LOOK at the raw signal.
#      This tells us: is the data sensible? Can we see repetitions?

set_df = df[df["set"] == 1]

fig, ax = plt.subplots()
ax.plot(set_df["acc_y"], label="acc_y", color="steelblue")
ax.set_title(f"Set 1 — {set_df['label'].iloc[0]} ({set_df['participant'].iloc[0]}) — Accelerometer Y")
ax.set_xlabel("Time")
ax.set_ylabel("Acceleration (g)")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR + "01_single_set_acc_y.png")
plt.show()

# WHAT TO NOTICE:
# Each "bump" or oscillation in the signal = one repetition.
# The acc_y axis typically shows the clearest rep pattern for
# vertical movements like bench press and squat.


# --------------------------------------------------------------
# STEP 4: Plot all exercises — one label at a time
# --------------------------------------------------------------
# Now we loop over every unique exercise and plot acc_y for one
# representative set per exercise.
#
# WHY: We want to visually confirm that each exercise has a
#      DISTINCT signal pattern — this is the core assumption of
#      our classification model.

labels = df["label"].unique()

for label in labels:
    label_df = df[df["label"] == label]
    
    fig, ax = plt.subplots()
    ax.plot(label_df[:100]["acc_y"], label=label, color="steelblue")
    ax.set_title(f"Exercise: {label} — Accelerometer Y (first 100 samples)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Acceleration (g)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR + f"02_exercise_{label}_acc_y.png")
    plt.show()

# WHAT TO NOTICE:
# - Bench press → rhythmic horizontal oscillations
# - Squat       → large amplitude vertical movement
# - Deadlift    → asymmetric: slow pull up, fast drop
# - OHP         → similar to bench but smaller amplitude
# - Row         → strong horizontal pull pattern


# --------------------------------------------------------------
# STEP 5: Compare medium vs heavy sets for the same exercise
# --------------------------------------------------------------
# "Category" tells us whether the participant used a heavy or
# medium weight for that set.
#
# WHY: If heavy and medium sets look different, category is a
#      useful feature. If they look the same, the model might
#      struggle to distinguish them — we flag this early.

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 5))

# Pick bench press as our example exercise
bench_medium = df[(df["label"] == "bench") & (df["category"] == "medium")]
bench_heavy  = df[(df["label"] == "bench") & (df["category"] == "heavy")]

axes[0].plot(bench_medium[:100]["acc_y"], color="steelblue")
axes[0].set_title("Bench Press — Medium Weight")
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Acceleration (g)")

axes[1].plot(bench_heavy[:100]["acc_y"], color="tomato")
axes[1].set_title("Bench Press — Heavy Weight")
axes[1].set_xlabel("Time")
axes[1].set_ylabel("Acceleration (g)")

plt.suptitle("Medium vs Heavy — Bench Press Accelerometer Y", fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR + "03_medium_vs_heavy_bench.png")
plt.show()

# WHAT TO NOTICE:
# Heavy sets tend to have: lower frequency (slower reps),
# higher amplitude (more effort = more acceleration),
# more irregular timing between reps (fatigue effect).


# --------------------------------------------------------------
# STEP 6: Compare participants doing the same exercise
# --------------------------------------------------------------
# Five different people did the same exercises. Do their signals
# look similar, or does technique vary a lot between people?
#
# WHY: If signals are very person-specific, we might need to
#      train per-person models. If they're similar, one global
#      model generalises well across all participants.

participants = df["participant"].unique()
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(20, 10))
axes = axes.flatten()

for i, participant in enumerate(participants):
    p_df = df[(df["participant"] == participant) & (df["label"] == "bench")]
    axes[i].plot(p_df[:100]["acc_y"], color="steelblue")
    axes[i].set_title(f"Participant {participant} — Bench Press")
    axes[i].set_xlabel("Time")
    axes[i].set_ylabel("Acceleration (g)")

# Hide any extra subplot if participants < 6
for j in range(len(participants), len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Bench Press Acc_Y — All Participants", fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR + "04_all_participants_bench.png")
plt.show()


# --------------------------------------------------------------
# STEP 7: Plot all three axes for one set
# --------------------------------------------------------------
# So far we've only looked at acc_y. But the sensor records
# x, y, and z simultaneously. Each axis captures a different
# dimension of the barbell movement.
#
# WHY: This helps us understand WHICH axes carry useful signal
#      for which exercises — informs feature selection later.

set_df = df[df["set"] == 1]

fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(20, 10), sharex=True)

axes[0].plot(set_df["acc_x"], color="steelblue", label="acc_x")
axes[0].set_ylabel("acc_x (g)")
axes[0].legend(loc="upper right")

axes[1].plot(set_df["acc_y"], color="tomato", label="acc_y")
axes[1].set_ylabel("acc_y (g)")
axes[1].legend(loc="upper right")

axes[2].plot(set_df["acc_z"], color="mediumseagreen", label="acc_z")
axes[2].set_ylabel("acc_z (g)")
axes[2].set_xlabel("Time")
axes[2].legend(loc="upper right")

plt.suptitle(f"All Accelerometer Axes — Set 1 ({set_df['label'].iloc[0]})", fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR + "05_all_acc_axes_set1.png")
plt.show()


# --------------------------------------------------------------
# STEP 8: Loop over all exercise + sensor combinations and export
# --------------------------------------------------------------
# This is the production-grade export loop. For EVERY combination
# of (exercise label × sensor type), we create a 3-axis subplot
# and save it to disk.
#
# WHY: This gives us a complete visual library we can reference
#      throughout the project — useful for the final report too.

sensors = {
    "acc": ["acc_x", "acc_y", "acc_z"],
    "gyr": ["gyr_x", "gyr_y", "gyr_z"],
}

colors = {
    "acc_x": "steelblue",  "acc_y": "tomato",       "acc_z": "mediumseagreen",
    "gyr_x": "purple",     "gyr_y": "darkorange",   "gyr_z": "teal",
}

for label in labels:
    for sensor_name, sensor_cols in sensors.items():

        label_df = df[df["label"] == label]

        fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(20, 10), sharex=True)

        for i, col in enumerate(sensor_cols):
            axes[i].plot(label_df[:200][col], color=colors[col], label=col)
            axes[i].set_ylabel(col)
            axes[i].legend(loc="upper right")

        axes[2].set_xlabel("Time")
        plt.suptitle(f"{label.capitalize()} — {sensor_name.upper()} (x, y, z)", fontsize=14)
        plt.tight_layout()

        filename = f"06_{label}_{sensor_name}_all_axes.png"
        plt.savefig(PLOTS_DIR + filename)
        plt.close()   # close to free memory — important in loops

        print(f"Saved: {filename}")

print("\n✅ All plots exported to:", PLOTS_DIR)