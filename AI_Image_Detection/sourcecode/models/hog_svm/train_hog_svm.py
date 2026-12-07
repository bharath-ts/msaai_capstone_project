
"""
Experiment 1: HOG + Linear SVM baseline
Project: AI-generated image detection

Dataset:
    data/processed/sampled_10k/sample_metadata.csv
    data/processed/sampled_10k/images/

Labels:
    0 = Real
    1 = AI-generated

Existing splits are preserved:
    train / validation / test
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"D:\Masters\C10_AAI_590_Capstone Project\AIImageDetection"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "sample_metadata.csv"
)

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "images"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "hog_svm"
)

FEATURE_DIR = OUTPUT_DIR / "features"
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"

for directory in [OUTPUT_DIR, FEATURE_DIR, MODEL_DIR, PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# HOG configuration
IMAGE_SIZE = (128, 128)
ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)

# Linear SVM hyperparameter candidates
C_VALUES = [0.01, 0.1, 1.0, 10.0]

RANDOM_STATE = 42

LABEL_NAMES = {
    0: "Real",
    1: "AI-generated"
}


# ============================================================
# 2. LOAD EXISTING DATASET METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    df = pd.read_csv(METADATA_PATH)

    required_columns = [
        "image_id",
        "label",
        "split",
        "generator"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required metadata columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise"
    ).astype(int)

    df["split"] = df["split"].astype(str).str.lower()

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1.")

    expected_splits = {"train", "validation", "test"}

    if not expected_splits.issubset(set(df["split"].unique())):
        raise ValueError(
            f"Expected splits {expected_splits}, "
            f"found {set(df['split'].unique())}"
        )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found.")

    print("\nDataset metadata loaded.")
    print("Total images:", len(df))
    print("\nSplit distribution:")
    print(df["split"].value_counts())

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    return df


# ============================================================
# 3. RESOLVE IMAGE PATHS
# ============================================================

def build_image_path_map():

    image_path_map = {}

    for image_path in IMAGE_DIR.rglob("*"):

        if image_path.is_file() and image_path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".bmp", ".webp"
        }:

            image_path_map.setdefault(
                image_path.stem,
                image_path
            )

    return image_path_map


def resolve_image_path(row, image_path_map):

    # Reuse a path column if the existing metadata has one.
    path_columns = [
        "image_path",
        "file_path",
        "filepath",
        "relative_path",
        "path"
    ]

    for column in path_columns:

        if column in row.index and pd.notna(row[column]):

            candidate = Path(str(row[column]))

            if candidate.is_absolute() and candidate.exists():
                return candidate

            candidate_from_project = PROJECT_ROOT / candidate

            if candidate_from_project.exists():
                return candidate_from_project

            candidate_from_images = IMAGE_DIR / candidate

            if candidate_from_images.exists():
                return candidate_from_images

    # Otherwise, match the image using its image_id.
    image_id = Path(str(row["image_id"])).stem

    if image_id in image_path_map:
        return image_path_map[image_id]

    raise FileNotFoundError(
        f"Could not locate image for image_id: {image_id}"
    )


# ============================================================
# 4. HOG FEATURE EXTRACTION
# ============================================================

def extract_hog_features(image_path):

    with Image.open(image_path) as image:

        gray_image = image.convert("L")

        gray_image = gray_image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(
            gray_image,
            dtype=np.uint8
        )

    hog_features = hog(
        image_array,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True
    )

    return hog_features.astype(np.float32)


def extract_split_features(split_df, split_name, image_path_map):

    feature_file = (
        FEATURE_DIR / f"hog_features_{split_name}.npy"
    )

    manifest_file = (
        FEATURE_DIR / f"hog_manifest_{split_name}.csv"
    )

    current_manifest = split_df[
        ["image_id", "label", "generator", "split"]
    ].reset_index(drop=True)

    # Reuse cached features only if image order and labels match.
    if feature_file.exists() and manifest_file.exists():

        cached_manifest = pd.read_csv(manifest_file)

        if current_manifest.equals(cached_manifest):

            print(
                f"\nUsing existing HOG features for {split_name}."
            )

            return np.load(feature_file)

        print(
            f"\nCached manifest differs for {split_name}. "
            "Re-extracting features."
        )

    print(
        f"\nExtracting HOG features for {split_name}: "
        f"{len(split_df)} images"
    )

    features = []

    for index, (_, row) in enumerate(split_df.iterrows(), start=1):

        image_path = resolve_image_path(
            row,
            image_path_map
        )

        feature_vector = extract_hog_features(
            image_path
        )

        features.append(feature_vector)

        if index % 250 == 0 or index == len(split_df):
            print(
                f"{split_name}: {index}/{len(split_df)} images processed"
            )

    X = np.asarray(features, dtype=np.float32)

    np.save(feature_file, X)
    current_manifest.to_csv(
        manifest_file,
        index=False
    )

    print(
        f"Saved {split_name} HOG features: {X.shape}"
    )

    return X


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_score):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_score)
        ),
        "average_precision": float(
            average_precision_score(y_true, y_score)
        )
    }


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)
    print("HOG + LINEAR SVM BASELINE")
    print("=" * 65)

    # Load existing metadata.
    df = load_metadata()

    # Preserve the existing split assignments.
    train_df = (
        df[df["split"] == "train"]
        .reset_index(drop=True)
    )

    val_df = (
        df[df["split"] == "validation"]
        .reset_index(drop=True)
    )

    test_df = (
        df[df["split"] == "test"]
        .reset_index(drop=True)
    )

    print("\nPartition sizes:")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    # Resolve image files once.
    image_path_map = build_image_path_map()

    print(
        "\nImages discovered in image directory:",
        len(image_path_map)
    )

    # Extract or reuse cached HOG features.
    X_train = extract_split_features(
        train_df, "train", image_path_map
    )

    X_val = extract_split_features(
        val_df, "validation", image_path_map
    )

    X_test = extract_split_features(
        test_df, "test", image_path_map
    )

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    print("\nFeature matrix shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    # --------------------------------------------------------
    # 6.1 Hyperparameter selection using validation data
    # --------------------------------------------------------

    validation_results = []

    best_model = None
    best_C = None
    best_macro_f1 = -1.0

    print("\nStarting SVM hyperparameter selection.")

    for C in C_VALUES:

        print(f"\nTraining LinearSVC with C={C}")

        svm_model = LinearSVC(
            C=C,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=10000,
            dual="auto"
        )

        svm_model.fit(
            X_train,
            y_train
        )

        val_predictions = svm_model.predict(X_val)

        val_scores = svm_model.decision_function(X_val)

        val_metrics = calculate_metrics(
            y_val,
            val_predictions,
            val_scores
        )

        val_metrics["C"] = C

        validation_results.append(
            val_metrics
        )

        print(
            f"Validation macro F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:

            best_macro_f1 = val_metrics["macro_f1"]
            best_C = C
            best_model = svm_model

    validation_results_df = pd.DataFrame(
        validation_results
    )

    validation_results_df.to_csv(
        OUTPUT_DIR / "validation_hyperparameter_results.csv",
        index=False
    )

    print("\nBest C:", best_C)
    print("Best validation macro F1:", best_macro_f1)

    # --------------------------------------------------------
    # 6.2 Retrain using train + validation
    # --------------------------------------------------------

    print("\nRetraining selected model using train + validation.")

    X_train_val = np.concatenate(
        [X_train, X_val],
        axis=0
    )

    y_train_val = np.concatenate(
        [y_train, y_val],
        axis=0
    )

    final_model = LinearSVC(
        C=best_C,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=10000,
        dual="auto"
    )

    final_model.fit(
        X_train_val,
        y_train_val
    )

    # --------------------------------------------------------
    # 6.3 Final test evaluation
    # --------------------------------------------------------

    print("\nEvaluating final model on untouched test data.")

    y_test_pred = final_model.predict(X_test)

    y_test_score = final_model.decision_function(X_test)

    test_metrics = calculate_metrics(
        y_test,
        y_test_pred,
        y_test_score
    )

    test_metrics["best_C"] = best_C
    test_metrics["training_samples"] = len(y_train_val)
    test_metrics["test_samples"] = len(y_test)

    print("\nFINAL TEST METRICS")
    print("-" * 45)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    # Save test metrics.
    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_metrics,
            file,
            indent=4
        )

    # Classification report.
    report = classification_report(
        y_test,
        y_test_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            labels=[0, 1],
            target_names=["Real", "AI-generated"],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 6.4 Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=[0, 1]
    )

    pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"]
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "AI-generated"]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("HOG + Linear SVM - Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 6.5 ROC curve
    # --------------------------------------------------------

    RocCurveDisplay.from_predictions(
        y_test,
        y_test_score,
        name="HOG + Linear SVM"
    )

    plt.title("HOG + Linear SVM - Test ROC Curve")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "roc_curve.png",
        dpi=300
    )

    plt.close()
    print("\n--- GENERATOR METRIC ALIGNMENT CHECK ---")

    print("test_df shape:", test_df.shape)
    print("y_test shape:", y_test.shape)
    print("y_test_pred shape:", y_test_pred.shape)
    print("y_test_score shape:", y_test_score.shape)

    print("\nLabel distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nPrediction distribution:")
    print(pd.Series(y_test_pred).value_counts().sort_index())

    print("\nReal image predictions:")
    real_mask = test_df["generator"].to_numpy() == "real"

    print("Real samples:", real_mask.sum())
    print("Actual labels:", np.unique(y_test[real_mask],
                                    return_counts=True))
    print("Predicted labels:", np.unique(y_test_pred[real_mask],
                                        return_counts=True))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_test_pred))
        # --------------------------------------------------------
        # 6.6 Generator-wise performance
        # --------------------------------------------------------

    generator_results = []

    assert len(test_df) == len(y_test)
    assert len(y_test) == len(y_test_pred)
    assert len(y_test) == len(y_test_score)

    for generator_name in sorted(
        test_df["generator"].dropna().unique()
    ):

        mask = (
            test_df["generator"].to_numpy()
            == generator_name
        )

        generator_y_true = y_test[mask]
        generator_y_pred = y_test_pred[mask]

        generator_results.append({

            "generator": generator_name,
            "samples": int(mask.sum()),

            "accuracy": accuracy_score(
                generator_y_true,
                generator_y_pred
            ),

            "precision_ai": precision_score(
                generator_y_true,
                generator_y_pred,
                pos_label=1,
                zero_division=0
            ),

            "recall_ai": recall_score(
                generator_y_true,
                generator_y_pred,
                pos_label=1,
                zero_division=0
            ),

            "f1_ai": f1_score(
                generator_y_true,
                generator_y_pred,
                pos_label=1,
                zero_division=0
            ),

            "recall_real": recall_score(
                generator_y_true,
                generator_y_pred,
                pos_label=0,
                zero_division=0
            )
        })

    generator_metrics_df = pd.DataFrame(generator_results)

    generator_metrics_df.to_csv(
        OUTPUT_DIR / "generator_wise_test_metrics.csv",
        index=False
    )

    print("\nGenerator-wise metrics:")
    print(generator_metrics_df.to_string(index=False))
    # --------------------------------------------------------
    # 6.7 Save individual predictions
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({
        "image_id": test_df["image_id"].to_numpy(),
        "generator": test_df["generator"].to_numpy(),
        "y_true": y_test,
        "y_pred": y_test_pred,
        "decision_score": y_test_score
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 6.8 Save final model and configuration
    # --------------------------------------------------------

    joblib.dump(
        final_model,
        MODEL_DIR / "hog_linear_svm.joblib"
    )

    configuration = {
        "model": "LinearSVC",
        "feature_extractor": "HOG",
        "image_size": IMAGE_SIZE,
        "orientations": ORIENTATIONS,
        "pixels_per_cell": PIXELS_PER_CELL,
        "cells_per_block": CELLS_PER_BLOCK,
        "block_norm": "L2-Hys",
        "class_weight": "balanced",
        "best_C": best_C,
        "random_state": RANDOM_STATE,
        "label_mapping": LABEL_NAMES,
        "selected_metric": "validation_macro_f1"
    }

    with open(
        OUTPUT_DIR / "model_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print("\nExperiment completed successfully.")

    print("\nResults saved under:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
