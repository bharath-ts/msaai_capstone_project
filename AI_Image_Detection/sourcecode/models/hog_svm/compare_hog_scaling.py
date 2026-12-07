
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
)

METADATA_PATH = DATA_DIR / "sample_metadata.csv"

FEATURE_DIR = (
    PROJECT_ROOT
    / "results"
    / "hog_svm"
    / "features"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "hog_svm_scaling"
)

MODEL_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOT_DIR = OUTPUT_DIR / "plots"

for directory in [
    MODEL_DIR,
    METRICS_DIR,
    PLOT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

CANDIDATES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]

BASELINE_C = 0.01

RANDOM_STATE = 42
MAX_ITER = 20000

SPLITS = [
    "train",
    "validation",
    "test"
]

CLASS_NAMES = [
    "Real",
    "AI-generated"
]


# ============================================================
# 3. LOAD DATASET METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    metadata = pd.read_csv(METADATA_PATH)

    required_columns = [
        "image_id",
        "label",
        "generator",
        "split"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    if metadata["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate image IDs found in metadata."
        )

    if metadata[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in required metadata columns."
        )

    if not set(metadata["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected label values. Expected labels 0 and 1."
        )

    if not set(metadata["split"].unique()).issubset(
        set(SPLITS)
    ):
        raise ValueError(
            "Unexpected dataset split found."
        )

    print("\nDataset metadata loaded.")
    print("Total images:", len(metadata))

    print("\nSplit distribution:")
    print(metadata["split"].value_counts())

    print("\nClass distribution:")
    print(metadata["label"].value_counts().sort_index())

    return metadata


# ============================================================
# 4. LOAD EXISTING HOG FEATURE ARRAYS
# ============================================================

def load_feature_arrays():

    arrays = {}

    for split in SPLITS:

        feature_path = (
            FEATURE_DIR
            / f"hog_features_{split}.npy"
        )

        manifest_path = (
            FEATURE_DIR
            / f"hog_manifest_{split}.csv"
        )

        if not feature_path.exists():
            raise FileNotFoundError(
                f"HOG feature file missing: {feature_path}"
            )

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"HOG manifest missing: {manifest_path}"
            )

        X = np.load(
            feature_path,
            allow_pickle=False
        )

        manifest = pd.read_csv(manifest_path)

        if X.ndim != 2:
            raise ValueError(
                f"{split}: HOG features must be a 2D array."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{split}: NaN or infinite HOG values found."
            )

        if len(X) != len(manifest):
            raise ValueError(
                f"{split}: Feature and manifest row counts differ."
            )

        arrays[split] = {
            "X": X,
            "manifest": manifest
        }

        print(
            f"\nLoaded {split} HOG features: {X.shape}"
        )

    return arrays


# ============================================================
# 5. VERIFY FEATURE / METADATA ALIGNMENT
# ============================================================

def prepare_partitions(metadata, arrays):

    partitions = {}

    for split in SPLITS:

        split_df = (
            metadata.loc[
                metadata["split"] == split
            ]
            .reset_index(drop=True)
        )

        manifest = (
            arrays[split]["manifest"]
            .reset_index(drop=True)
        )

        X = arrays[split]["X"]

        if "image_id" not in manifest.columns:
            raise ValueError(
                f"{split}: image_id missing from HOG manifest."
            )

        metadata_ids = (
            split_df["image_id"]
            .astype(str)
            .to_numpy()
        )

        manifest_ids = (
            manifest["image_id"]
            .astype(str)
            .to_numpy()
        )

        if not np.array_equal(
            metadata_ids,
            manifest_ids
        ):
            raise ValueError(
                f"{split}: Metadata and HOG feature "
                "image IDs are not in the same order."
            )

        y = split_df["label"].to_numpy(dtype=int)

        partitions[split] = {
            "X": X.astype(
                np.float32,
                copy=False
            ),
            "y": y,
            "metadata": split_df
        }

        print(
            f"\nVerified {split}: "
            f"{len(split_df)} samples"
        )

    return partitions


# ============================================================
# 6. MODEL CREATION
# ============================================================

def create_scaled_model(C):

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "svm",
            LinearSVC(
                C=C,
                class_weight="balanced",
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE
            )
        )
    ])


def create_unscaled_model(C):

    return LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE
    )


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_score
):

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),

        "precision_ai": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "recall_ai": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "recall_real": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )
        ),

        "f1_ai": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_score
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                y_score
            )
        )
    }


# ============================================================
# 8. VALIDATION-BASED SCALED MODEL SELECTION
# ============================================================

def select_scaled_model(
    X_train,
    y_train,
    X_val,
    y_val
):

    validation_results = []

    best_C = None
    best_score = -1.0

    print("\nStarting StandardScaler + LinearSVC selection.")

    for C in CANDIDATES:

        print(
            f"\nTraining scaled LinearSVC with C={C}"
        )

        model = create_scaled_model(C)

        model.fit(
            X_train,
            y_train
        )

        val_pred = model.predict(X_val)

        val_score = model.decision_function(
            X_val
        )

        metrics = calculate_metrics(
            y_val,
            val_pred,
            val_score
        )

        validation_results.append({
            "C": C,
            **metrics
        })

        print(
            f"Validation macro F1: "
            f"{metrics['macro_f1']:.6f}"
        )

        if metrics["macro_f1"] > best_score:

            best_score = metrics["macro_f1"]
            best_C = C

    results_df = pd.DataFrame(
        validation_results
    )

    results_df.to_csv(
        METRICS_DIR
        / "scaled_validation_results.csv",
        index=False
    )

    print("\nSelected scaled-model C:", best_C)

    print(
        "Best validation macro F1:",
        best_score
    )

    return best_C, results_df


# ============================================================
# 9. GENERATOR-WISE EVALUATION
# ============================================================

def calculate_generator_metrics(
    test_df,
    y_test,
    y_pred
):

    generator_results = []

    for generator_name in sorted(
        test_df["generator"].dropna().unique()
    ):

        mask = (
            test_df["generator"].to_numpy()
            == generator_name
        )

        generator_true = y_test[mask]
        generator_pred = y_pred[mask]

        generator_results.append({

            "generator": generator_name,

            "samples": int(
                mask.sum()
            ),

            "accuracy": float(
                accuracy_score(
                    generator_true,
                    generator_pred
                )
            ),

            "precision_ai": float(
                precision_score(
                    generator_true,
                    generator_pred,
                    pos_label=1,
                    zero_division=0
                )
            ),

            "recall_ai": float(
                recall_score(
                    generator_true,
                    generator_pred,
                    pos_label=1,
                    zero_division=0
                )
            ),

            "recall_real": float(
                recall_score(
                    generator_true,
                    generator_pred,
                    pos_label=0,
                    zero_division=0
                )
            ),

            "f1_ai": float(
                f1_score(
                    generator_true,
                    generator_pred,
                    pos_label=1,
                    zero_division=0
                )
            )
        })

    return pd.DataFrame(
        generator_results
    )


# ============================================================
# 10. SAVE CONFUSION MATRIX PLOT
# ============================================================

def save_confusion_matrix_plot(cm):

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        cm,
        interpolation="nearest"
    )

    ax.set_title(
        "Scaled HOG + Linear SVM Confusion Matrix"
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "scaled_confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 11. SAVE ROC CURVE
# ============================================================

def save_roc_curve(
    y_test,
    y_score,
    roc_auc
):

    fpr, tpr, _ = roc_curve(
        y_test,
        y_score
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax.set_xlabel(
        "False Positive Rate"
    )

    ax.set_ylabel(
        "True Positive Rate"
    )

    ax.set_title(
        "Scaled HOG + Linear SVM ROC Curve"
    )

    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "scaled_roc_curve.png",
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

def evaluate_final_model(
    model,
    X_test,
    y_test,
    test_df,
    training_samples,
    best_C
):

    y_pred = model.predict(
        X_test
    )

    y_score = model.decision_function(
        X_test
    )

    metrics = calculate_metrics(
        y_test,
        y_pred,
        y_score
    )

    metrics["best_C"] = float(best_C)

    metrics["training_samples"] = int(
        training_samples
    )

    metrics["test_samples"] = int(
        len(y_test)
    )

    print(
        "\nFINAL TEST RESULTS - SCALED HOG + SVM"
    )

    print("-" * 55)

    for name, value in metrics.items():

        print(
            f"{name}: {value}"
        )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(
        report
    ).transpose().to_csv(
        METRICS_DIR
        / "scaled_classification_report.csv"
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    confusion_df = pd.DataFrame(
        cm,
        index=[
            "Actual_Real",
            "Actual_AI"
        ],
        columns=[
            "Predicted_Real",
            "Predicted_AI"
        ]
    )

    confusion_df.to_csv(
        METRICS_DIR
        / "scaled_confusion_matrix.csv"
    )

    save_confusion_matrix_plot(cm)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions = test_df[
        [
            "image_id",
            "generator",
            "label"
        ]
    ].copy()

    predictions["predicted_label"] = y_pred

    predictions["decision_score"] = y_score

    predictions.to_csv(
        METRICS_DIR
        / "scaled_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Generator-wise metrics
    # --------------------------------------------------------

    generator_metrics = calculate_generator_metrics(
        test_df,
        y_test,
        y_pred
    )

    generator_metrics.to_csv(
        METRICS_DIR
        / "scaled_generator_wise_metrics.csv",
        index=False
    )

    print("\nGenerator-wise test metrics:")

    print(
        generator_metrics.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save test metrics
    # --------------------------------------------------------

    with open(
        METRICS_DIR
        / "scaled_test_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # ROC curve
    # --------------------------------------------------------

    save_roc_curve(
        y_test,
        y_score,
        metrics["roc_auc"]
    )

    return metrics


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print(
        "HOG FEATURE SCALING COMPARISON"
    )

    print("=" * 70)

    # Load metadata
    metadata = load_metadata()

    # Load existing cached HOG features
    arrays = load_feature_arrays()

    # Verify alignment
    partitions = prepare_partitions(
        metadata,
        arrays
    )

    X_train = partitions["train"]["X"]
    y_train = partitions["train"]["y"]

    X_val = partitions["validation"]["X"]
    y_val = partitions["validation"]["y"]

    X_test = partitions["test"]["X"]
    y_test = partitions["test"]["y"]

    test_df = partitions["test"]["metadata"]

    print("\nFeature matrix shapes:")

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # --------------------------------------------------------
    # Evaluate original unscaled baseline on validation data
    # --------------------------------------------------------

    print(
        "\nEvaluating unscaled baseline on validation data."
    )

    baseline_model = create_unscaled_model(
        BASELINE_C
    )

    baseline_model.fit(
        X_train,
        y_train
    )

    baseline_val_pred = baseline_model.predict(
        X_val
    )

    baseline_val_score = baseline_model.decision_function(
        X_val
    )

    baseline_val_metrics = calculate_metrics(
        y_val,
        baseline_val_pred,
        baseline_val_score
    )

    print(
        "Unscaled validation macro F1:",
        baseline_val_metrics["macro_f1"]
    )

    # --------------------------------------------------------
    # Select scaled model using validation macro F1
    # --------------------------------------------------------

    best_C, validation_results = select_scaled_model(
        X_train,
        y_train,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # Retrain selected model on train + validation
    # --------------------------------------------------------

    print(
        "\nRetraining scaled model using train + validation."
    )

    X_train_val = np.concatenate(
        [
            X_train,
            X_val
        ],
        axis=0
    )

    y_train_val = np.concatenate(
        [
            y_train,
            y_val
        ],
        axis=0
    )

    final_model = create_scaled_model(
        best_C
    )

    final_model.fit(
        X_train_val,
        y_train_val
    )

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    scaled_test_metrics = evaluate_final_model(
        model=final_model,
        X_test=X_test,
        y_test=y_test,
        test_df=test_df,
        training_samples=len(y_train_val),
        best_C=best_C
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / "hog_scaled_linear_svm.joblib"
    )

    joblib.dump(
        final_model,
        model_path
    )

    # --------------------------------------------------------
    # Save validation model comparison
    # --------------------------------------------------------

    comparison_df = pd.DataFrame([

        {
            "model": "Unscaled HOG + LinearSVC",
            "C": BASELINE_C,
            **baseline_val_metrics
        },

        {
            "model": "StandardScaler + LinearSVC",
            "C": best_C,
            **{
                key: float(
                    validation_results.loc[
                        validation_results["C"] == best_C,
                        key
                    ].iloc[0]
                )
                for key in [
                    "accuracy",
                    "precision_ai",
                    "recall_ai",
                    "recall_real",
                    "f1_ai",
                    "macro_f1",
                    "roc_auc",
                    "average_precision"
                ]
            }
        }

    ])

    comparison_df.to_csv(
        METRICS_DIR
        / "validation_model_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    configuration = {

        "experiment": "HOG feature scaling comparison",

        "baseline_model": "LinearSVC",

        "comparison_model": (
            "StandardScaler + LinearSVC"
        ),

        "baseline_C": BASELINE_C,

        "scaled_model_best_C": best_C,

        "C_candidates": CANDIDATES,

        "class_weight": "balanced",

        "max_iter": MAX_ITER,

        "random_state": RANDOM_STATE,

        "feature_dimensions": int(
            X_train.shape[1]
        ),

        "training_samples": int(
            len(y_train_val)
        ),

        "test_samples": int(
            len(y_test)
        ),

        "scaler_fit": (
            "Training data only during validation; "
            "train + validation for final model"
        ),

        "model_selection_metric": "validation_macro_f1",

        "test_used_for_model_selection": False
    }

    with open(
        METRICS_DIR
        / "scaling_experiment_configuration.json",
        "w"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "HOG FEATURE SCALING EXPERIMENT COMPLETED"
    )

    print("=" * 70)

    print("\nUnscaled validation macro F1:")

    print(
        baseline_val_metrics["macro_f1"]
    )

    print("\nScaled validation macro F1:")

    print(
        validation_results.loc[
            validation_results["C"] == best_C,
            "macro_f1"
        ].iloc[0]
    )

    print("\nScaled test macro F1:")

    print(
        scaled_test_metrics["macro_f1"]
    )

    print("\nSaved model:")

    print(model_path)

    print("\nResults directory:")

    print(OUTPUT_DIR)


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
