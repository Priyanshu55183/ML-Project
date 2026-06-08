import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ==============================================================
# LearningAlgorithms.py
# PURPOSE: A reusable ML class that wraps all four classifiers
#          (Naive Bayes, SVM, Random Forest, Neural Network) with
#          a consistent API for training, evaluation, comparison,
#          hyperparameter tuning, and model persistence.
#
# WHY A SEPARATE CLASS?
#   train_model.py runs the models once in a linear script.
#   But in a real project you'll want to:
#     - Re-run just one model with new hyperparameters
#     - Compare feature sets A vs B vs C across all models
#     - Run cross-validation on any model with one line
#     - Save/load the best model without copy-pasting pickle code
#
#   A class with a consistent interface makes all of this trivial.
#   Every model method follows the same signature:
#     .train_<model>(X_train, y_train) → fitted model
#     .evaluate(model, X_test, y_test) → metrics dict
#
# HOW IT'S USED:
#   from LearningAlgorithms import ClassificationAlgorithms
#   ca = ClassificationAlgorithms()
#   rf = ca.train_random_forest(X_train, y_train)
#   metrics = ca.evaluate(rf, X_test, y_test, class_names=le.classes_)
#   ca.compare_all(X_train, y_train, X_test, y_test)
# ==============================================================


class ClassificationAlgorithms:
    """
    A wrapper class for training, evaluating, and comparing
    multiple classification algorithms on sensor feature data.

    Maintains a results registry so you can compare all models
    at the end with a single call to .compare_all_results().
    """

    def __init__(self, random_state: int = 42):
        """
        Args:
            random_state : int — seed for reproducibility across all models
        """
        self.random_state = random_state
        self.results      = {}   # registry: model_name → metrics dict
        self.models       = {}   # registry: model_name → fitted model object


    # ==============================================================
    # MODEL 1: NAIVE BAYES
    # ==============================================================
    # Probabilistic classifier based on Bayes' theorem.
    # Assumes all features are conditionally independent — the
    # "naive" assumption. Wrong for sensor data (acc_x and acc_y
    # ARE correlated), but fast and interpretable.
    #
    # GaussianNB models each feature as a Gaussian distribution
    # per class. At prediction time: picks the class with the
    # highest posterior probability P(class | features).
    #
    # var_smoothing:
    #   Adds a small constant to variances for numerical stability.
    #   Prevents division by zero if a feature has near-zero variance
    #   in one class (e.g. all squat acc_z values are ~1.0g).
    #   Default 1e-9 is fine for sensor data.
    # ==============================================================

    def train_naive_bayes(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        var_smoothing: float = 1e-9,
    ) -> GaussianNB:
        """
        Train a Gaussian Naive Bayes classifier.

        Args:
            X_train       : feature matrix (n_samples, n_features)
            y_train       : integer class labels (n_samples,)
            var_smoothing : variance smoothing for numerical stability

        Returns:
            fitted GaussianNB model
        """
        model = GaussianNB(var_smoothing=var_smoothing)
        model.fit(X_train, y_train)

        self.models["Naive Bayes"] = model
        print("✅ Naive Bayes trained")
        return model


    # ==============================================================
    # MODEL 2: SUPPORT VECTOR MACHINE
    # ==============================================================
    # Finds the maximum-margin hyperplane between classes.
    # With kernel="rbf", draws curved (non-linear) decision boundaries
    # by implicitly mapping data to a higher-dimensional space.
    #
    # KEY: Wrapped in a Pipeline with StandardScaler.
    # SVM uses Euclidean distance — it is NOT scale-invariant.
    # Without scaling, large-magnitude gyroscope features dominate
    # over small-magnitude accelerometer features unfairly.
    #
    # Pipeline ensures the scaler is ONLY fitted on training data.
    # If we scaled before splitting, test statistics would leak
    # into the scaler — data leakage.
    #
    # PARAMETERS:
    #   C     : regularization. High C = hard margin (fits training
    #           data closely, overfitting risk). Low C = soft margin
    #           (more misclassification allowed, better generalization).
    #   gamma : RBF kernel width. "scale" = 1/(n_features × X.var())
    #           — a robust data-driven default.
    # ==============================================================

    def train_svm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str = "scale",
    ) -> Pipeline:
        """
        Train an SVM classifier wrapped in a scaling Pipeline.

        Args:
            X_train : feature matrix
            y_train : integer class labels
            kernel  : SVM kernel type ("rbf", "linear", "poly")
            C       : regularization parameter
            gamma   : RBF kernel coefficient

        Returns:
            fitted sklearn Pipeline (scaler + SVM)
        """
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel=kernel,
                C=C,
                gamma=gamma,
                probability=True,      # needed for predict_proba()
                random_state=self.random_state,
            )),
        ])
        model.fit(X_train, y_train)

        self.models["SVM"] = model
        print(f"✅ SVM trained (kernel={kernel}, C={C})")
        return model


    # ==============================================================
    # MODEL 3: RANDOM FOREST
    # ==============================================================
    # Ensemble of N decision trees, each trained on a random
    # bootstrap sample with a random subset of features at each split.
    #
    # WHY IT WORKS — BIAS-VARIANCE DECOMPOSITION:
    #   Each tree has LOW BIAS (fits training data well) but HIGH
    #   VARIANCE (different trees give different predictions).
    #   Averaging N trees with UNCORRELATED errors reduces variance
    #   without increasing bias. Result: lower generalization error.
    #
    # FEATURE IMPORTANCE:
    #   RF gives us importance scores for free — how much each
    #   feature reduced impurity (Gini/entropy) on average across
    #   all trees. This is why RF is our go-to for understanding
    #   which sensor axes matter most.
    #
    # n_jobs=-1 : use all available CPU cores for parallel tree training.
    # ==============================================================

    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_estimators: int = 100,
        max_depth=None,
        min_samples_leaf: int = 1,
        feature_names: list = None,
    ) -> RandomForestClassifier:
        """
        Train a Random Forest classifier.

        Args:
            X_train          : feature matrix
            y_train          : integer class labels
            n_estimators     : number of trees (more = better up to a point)
            max_depth        : max tree depth (None = fully grown)
            min_samples_leaf : minimum samples per leaf node
            feature_names    : optional list for feature importance plot

        Returns:
            fitted RandomForestClassifier
        """
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        self.models["Random Forest"] = model

        # Print feature importances if names are provided
        if feature_names is not None:
            importances = pd.Series(
                model.feature_importances_, index=feature_names
            ).sort_values(ascending=False)

            print("\nTop 10 Feature Importances:")
            for feat, imp in importances.head(10).items():
                bar = "█" * int(imp * 100)
                print(f"  {feat:<30} {imp:.4f} {bar}")

        print(f"\n✅ Random Forest trained ({n_estimators} trees)")
        return model


    # ==============================================================
    # MODEL 4: NEURAL NETWORK (sklearn MLP)
    # ==============================================================
    # Multi-Layer Perceptron — a feedforward neural network.
    # We use sklearn's MLPClassifier here instead of Keras/TensorFlow
    # so that the entire pipeline uses a consistent sklearn API.
    # This makes cross-validation, GridSearch, and Pipeline integration
    # trivial — they all work out of the box with sklearn estimators.
    #
    # ARCHITECTURE:
    #   hidden_layer_sizes=(256, 128, 64) means:
    #     Input → 256 neurons → 128 neurons → 64 neurons → Output
    #   Three hidden layers with decreasing sizes — a funnel that
    #   progressively compresses the feature space.
    #
    # activation="relu":
    #   ReLU (Rectified Linear Unit) = max(0, x)
    #   Fast to train, avoids vanishing gradient problem that
    #   plagues sigmoid/tanh in deep networks.
    #
    # early_stopping=True:
    #   Monitors validation loss. Stops training when it stops
    #   improving (patience=10 epochs). Prevents overfitting.
    #
    # NOTE: MLPClassifier does its own internal scaling, but we
    # still StandardScale externally for consistency with SVM.
    # ==============================================================

    def train_neural_network(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        hidden_layer_sizes: tuple = (256, 128, 64),
        activation: str = "relu",
        max_iter: int = 500,
        learning_rate_init: float = 0.001,
    ) -> Pipeline:
        """
        Train a Multi-Layer Perceptron (sklearn) in a scaling Pipeline.

        Args:
            X_train             : feature matrix
            y_train             : integer class labels
            hidden_layer_sizes  : tuple of neurons per hidden layer
            activation          : activation function ("relu", "tanh")
            max_iter            : maximum training epochs
            learning_rate_init  : initial learning rate for Adam optimizer

        Returns:
            fitted Pipeline (scaler + MLP)
        """
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation=activation,
                solver="adam",
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=10,       # patience = 10 epochs
                random_state=self.random_state,
                verbose=False,
            )),
        ])
        model.fit(X_train, y_train)

        n_iter = model.named_steps["mlp"].n_iter_
        print(f"✅ Neural Network trained ({n_iter} epochs, "
              f"architecture={hidden_layer_sizes})")
        self.models["Neural Network"] = model
        return model


    # ==============================================================
    # EVALUATION — consistent metrics for any model
    # ==============================================================
    # Every model gets evaluated the same way:
    #   1. Accuracy — overall % correct
    #   2. Classification report — precision, recall, F1 per class
    #   3. Confusion matrix — where exactly does the model fail?
    #
    # WHY ALL THREE?
    #   Accuracy alone is misleading with imbalanced classes.
    #   Classification report shows per-class performance.
    #   Confusion matrix shows WHICH classes are confused with WHICH —
    #   essential for understanding systematic errors.
    # ==============================================================

    def evaluate(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "Model",
        class_names: list = None,
        plot_confusion: bool = True,
        plots_dir: str = "../../reports/figures/",
    ) -> dict:
        """
        Evaluate a trained model and store results in self.results.

        Args:
            model          : any fitted sklearn estimator or Pipeline
            X_test         : test feature matrix
            y_test         : true integer labels
            model_name     : name string for display and registry key
            class_names    : list of class name strings for the report
            plot_confusion : whether to plot and save confusion matrix
            plots_dir      : directory to save the confusion matrix plot

        Returns:
            dict with keys: accuracy, report, confusion_matrix
        """
        y_pred   = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report   = classification_report(
            y_test, y_pred,
            target_names=class_names,
            output_dict=True,
        )
        cm = confusion_matrix(y_test, y_pred)

        print(f"\n{'='*55}")
        print(f"  {model_name} — Test Accuracy: {accuracy*100:.2f}%")
        print(f"{'='*55}")
        print(classification_report(y_test, y_pred, target_names=class_names))

        if plot_confusion:
            os.makedirs(plots_dir, exist_ok=True)
            fig, ax = plt.subplots(figsize=(10, 8))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=class_names,
            )
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"Confusion Matrix — {model_name}")
            plt.tight_layout()
            safe_name = model_name.lower().replace(" ", "_")
            plt.savefig(f"{plots_dir}cm_{safe_name}.png")
            plt.close()
            print(f"   Confusion matrix saved → cm_{safe_name}.png")

        # Store in results registry for later comparison
        metrics = {
            "accuracy"         : accuracy,
            "report"           : report,
            "confusion_matrix" : cm,
            "y_pred"           : y_pred,
        }
        self.results[model_name] = metrics
        return metrics


    # ==============================================================
    # CROSS-VALIDATION — reliable accuracy estimate
    # ==============================================================
    # A single train/test split can be lucky or unlucky.
    # StratifiedKFold runs n_splits different splits, preserving
    # class proportions in each fold, and averages the results.
    #
    # WHY STRATIFIED?
    #   If we have 5 exercises and use plain KFold, one fold might
    #   accidentally contain no deadlift examples — completely unfair
    #   evaluation. Stratified ensures each fold has the same class
    #   distribution as the full dataset.
    #
    # RETURNS mean ± std:
    #   Mean tells us typical performance.
    #   Std tells us stability — high std = model is sensitive to
    #   which data ends up in test, suggests need for more data.
    # ==============================================================

    def cross_validate(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str = "Model",
        n_splits: int = 5,
        scoring: str = "accuracy",
    ) -> dict:
        """
        Run stratified k-fold cross-validation on any sklearn model.

        Args:
            model      : sklearn estimator or Pipeline (unfitted)
            X          : full feature matrix
            y          : full label array
            model_name : name for display
            n_splits   : number of CV folds (default 5)
            scoring    : metric to optimize (default "accuracy")

        Returns:
            dict with keys: mean, std, scores
        """
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

        print(f"\nCross-Validation — {model_name} ({n_splits}-fold {scoring})")
        print(f"  Scores : {[f'{s*100:.1f}%' for s in scores]}")
        print(f"  Mean   : {scores.mean()*100:.2f}%")
        print(f"  Std    : {scores.std()*100:.2f}%")

        return {
            "mean"  : scores.mean(),
            "std"   : scores.std(),
            "scores": scores,
        }


    # ==============================================================
    # HYPERPARAMETER TUNING — GridSearchCV
    # ==============================================================
    # Systematically tries every combination of hyperparameters
    # and returns the best combination found by cross-validation.
    #
    # WHY GRID SEARCH?
    #   Hyperparameters like SVM's C or RF's n_estimators cannot be
    #   learned from data — they must be set before training.
    #   Grid search automates the try-every-combination approach
    #   so we don't have to guess or manually loop.
    #
    # WARNING: Grid search is EXPENSIVE.
    #   If param_grid has 12 combinations and cv=5, that's 60 fits.
    #   Keep the grid small for large datasets.
    # ==============================================================

    def tune_hyperparameters(
        self,
        model,
        param_grid: dict,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_name: str = "Model",
        cv: int = 5,
        scoring: str = "accuracy",
    ):
        """
        Run GridSearchCV to find the best hyperparameters.

        Args:
            model      : unfitted sklearn estimator or Pipeline
            param_grid : dict of parameter names → list of values to try
            X_train    : training feature matrix
            y_train    : training labels
            model_name : name for display
            cv         : number of CV folds
            scoring    : metric to optimize

        Returns:
            best fitted estimator (ready to call .predict() on)
        """
        print(f"\nGrid Search — {model_name}")
        print(f"  Parameter grid: {param_grid}")
        print(f"  Total fits: {cv} × {np.prod([len(v) for v in param_grid.values()])}")

        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1,
        )
        grid_search.fit(X_train, y_train)

        print(f"\n  Best params   : {grid_search.best_params_}")
        print(f"  Best CV score : {grid_search.best_score_*100:.2f}%")

        return grid_search.best_estimator_


    # ==============================================================
    # COMPARE ALL MODELS — summary table + bar chart
    # ==============================================================
    # After running evaluate() on each model, call this to get a
    # ranked summary of all models in one table and chart.
    # ==============================================================

    def compare_all_results(
        self,
        plots_dir: str = "../../reports/figures/",
    ) -> pd.DataFrame:
        """
        Print and plot a comparison of all evaluated models.
        Requires evaluate() to have been called for each model first.

        Args:
            plots_dir : directory to save the bar chart

        Returns:
            pd.DataFrame — ranked results table
        """
        if not self.results:
            print("No results yet. Run evaluate() for each model first.")
            return pd.DataFrame()

        # Build summary table
        rows = []
        for name, metrics in self.results.items():
            report = metrics["report"]
            rows.append({
                "Model"          : name,
                "Accuracy"       : metrics["accuracy"],
                "Macro F1"       : report["macro avg"]["f1-score"],
                "Weighted F1"    : report["weighted avg"]["f1-score"],
            })

        summary_df = (
            pd.DataFrame(rows)
            .sort_values("Accuracy", ascending=False)
            .reset_index(drop=True)
        )

        print("\n" + "=" * 55)
        print("  MODEL COMPARISON SUMMARY")
        print("=" * 55)
        print(summary_df.to_string(index=False))
        print(f"\n🏆 Best model: {summary_df.iloc[0]['Model']} "
              f"({summary_df.iloc[0]['Accuracy']*100:.2f}%)")

        # Bar chart
        os.makedirs(plots_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ["#2ecc71", "#3498db", "#e67e22", "#9b59b6",
                  "#e74c3c", "#1abc9c", "#f39c12"]

        bars = ax.bar(
            summary_df["Model"],
            summary_df["Accuracy"] * 100,
            color=colors[:len(summary_df)],
            edgecolor="white",
            linewidth=1.2,
        )
        ax.set_title("Model Accuracy Comparison", fontsize=14)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(0, 108)

        for bar, acc in zip(bars, summary_df["Accuracy"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{acc*100:.1f}%",
                ha="center", va="bottom", fontweight="bold", fontsize=11,
            )

        plt.tight_layout()
        plt.savefig(f"{plots_dir}model_comparison.png")
        plt.close()
        print(f"\n   Bar chart saved → {plots_dir}model_comparison.png")

        return summary_df


    # ==============================================================
    # SAVE & LOAD — model persistence
    # ==============================================================

    def save_model(
        self,
        model,
        model_name: str,
        models_dir: str = "../../models/",
    ) -> str:
        """
        Save a fitted model to disk as a pickle file.

        Args:
            model      : any fitted sklearn estimator
            model_name : used as the filename
            models_dir : directory to save to

        Returns:
            str — full path where the model was saved
        """
        os.makedirs(models_dir, exist_ok=True)
        safe_name = model_name.lower().replace(" ", "_")
        path      = os.path.join(models_dir, f"{safe_name}.pkl")

        with open(path, "wb") as f:
            pickle.dump(model, f)

        print(f"✅ Model saved → {path}")
        return path


    @staticmethod
    def load_model(path: str):
        """
        Load a previously saved model from a pickle file.

        Args:
            path : full path to the .pkl file

        Returns:
            the loaded sklearn estimator
        """
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"✅ Model loaded ← {path}")
        return model


    def save_best_model(self, models_dir: str = "../../models/") -> str:
        """
        Save whichever model currently has the highest accuracy.
        Requires evaluate() to have been called for each model.

        Returns:
            str — path to the saved model
        """
        if not self.results:
            raise RuntimeError("No evaluated results. Run evaluate() first.")

        best_name = max(self.results, key=lambda k: self.results[k]["accuracy"])
        best_model = self.models[best_name]

        print(f"\nSaving best model: {best_name} "
              f"({self.results[best_name]['accuracy']*100:.2f}%)")

        return self.save_model(best_model, best_name, models_dir)


# ==============================================================
# USAGE EXAMPLE
# ==============================================================
#
#   from LearningAlgorithms import ClassificationAlgorithms
#
#   ca = ClassificationAlgorithms(random_state=42)
#
#   # Train all models
#   nb = ca.train_naive_bayes(X_train, y_train)
#   sv = ca.train_svm(X_train, y_train, C=1.0)
#   rf = ca.train_random_forest(X_train, y_train, n_estimators=100,
#                                feature_names=FEATURE_COLS)
#   nn = ca.train_neural_network(X_train, y_train)
#
#   # Evaluate all models
#   ca.evaluate(nb, X_test, y_test, "Naive Bayes",   class_names=le.classes_)
#   ca.evaluate(sv, X_test, y_test, "SVM",            class_names=le.classes_)
#   ca.evaluate(rf, X_test, y_test, "Random Forest",  class_names=le.classes_)
#   ca.evaluate(nn, X_test, y_test, "Neural Network", class_names=le.classes_)
#
#   # Compare and save best
#   summary = ca.compare_all_results()
#   ca.save_best_model()
#
#   # Cross-validate best model
#   ca.cross_validate(
#       RandomForestClassifier(n_estimators=100),
#       X, y, model_name="Random Forest"
#   )
#
#   # Hyperparameter tuning example for SVM
#   param_grid = {"svm__C": [0.1, 1.0, 10.0], "svm__kernel": ["rbf", "linear"]}
#   best_svm = ca.tune_hyperparameters(
#       Pipeline([("scaler", StandardScaler()), ("svm", SVC())]),
#       param_grid, X_train, y_train, model_name="SVM"
#   )
# ==============================================================


if __name__ == "__main__":
    # Smoke test with synthetic data
    from sklearn.datasets import make_classification

    print("Running LearningAlgorithms smoke test with synthetic data...")

    X, y = make_classification(
        n_samples=500, n_features=20, n_classes=5,
        n_informative=15, random_state=42,
    )

    split    = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    classes = [f"exercise_{i}" for i in range(5)]

    ca = ClassificationAlgorithms(random_state=42)

    nb = ca.train_naive_bayes(X_train, y_train)
    sv = ca.train_svm(X_train, y_train)
    rf = ca.train_random_forest(X_train, y_train, feature_names=[f"f{i}" for i in range(20)])
    nn = ca.train_neural_network(X_train, y_train, hidden_layer_sizes=(64, 32))

    ca.evaluate(nb, X_test, y_test, "Naive Bayes",   class_names=classes, plot_confusion=False)
    ca.evaluate(sv, X_test, y_test, "SVM",            class_names=classes, plot_confusion=False)
    ca.evaluate(rf, X_test, y_test, "Random Forest",  class_names=classes, plot_confusion=False)
    ca.evaluate(nn, X_test, y_test, "Neural Network", class_names=classes, plot_confusion=False)

    summary = ca.compare_all_results(plots_dir="/tmp/")
    print("\n✅ LearningAlgorithms smoke test passed!")