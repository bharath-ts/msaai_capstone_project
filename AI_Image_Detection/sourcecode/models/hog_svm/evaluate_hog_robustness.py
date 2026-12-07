from pathlib import Path
from io import BytesIO
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image, ImageEnhance, ImageFilter
from skimage.feature import hog

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"
IMAGE_DIR = DATA_DIR / "images"

MODEL_PATH = (
    PROJECT_ROOT / "results" / "hog_svm" / "models"
    / "hog_linear_svm.joblib"
)
BASELINE_PREDICTIONS_PATH = (
    PROJECT_ROOT / "results" / "hog_svm" / "test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "hog_svm_robustness"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOT_DIR = OUTPUT_DIR / "plots"

for directory in (METRICS_DIR, PLOT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. HOG CONFIGURATION
# Must remain identical to train_hog_svm.py
# ============================================================

IMAGE_SIZE = (128, 128)
ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
BLOCK_NORM = "L2-Hys"
TRANSFORM_SQRT = True
EXPECTED_FEATURES = 8100

CLASS_NAMES = ["Real", "AI-generated"]

# ============================================================
# 3. TRANSFORMATION CONFIGURATION
# ============================================================

JPEG_QUALITIES = [90, 70, 50]
RESIZE_SIZES = [256]
BLUR_RADII = [1.0, 2.0]
BRIGHTNESS_FACTORS = [0.8, 1.2]
CONTRAST_FACTORS = [0.8, 1.2]

# Baseline parity tolerances. The predictions should be exact;
# scores are allowed a very small floating-point tolerance.
SCORE_ATOL = 1e-6
SCORE_RTOL = 1e-6


# ============================================================
# 4. LOAD TEST METADATA
# ============================================================

def load_test_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    metadata = pd.read_csv(METADATA_PATH)

    required = ["image_id", "label", "generator", "split", "image_path"]
    missing = [column for column in required if column not in metadata.columns]
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")

    if metadata["image_id"].isna().any():
        raise ValueError("Missing image_id values in metadata.")
    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found in metadata.")

    test_df = (
        metadata.loc[metadata["split"].astype(str).str.lower() == "test"]
        .copy()
        .reset_index(drop=True)
    )

    if len(test_df) != 1498:
        raise ValueError(
            f"Expected 1498 test images, found {len(test_df)}. "
            "Check the metadata file and test split."
        )

    if test_df["image_path"].isna().any():
        raise ValueError("Missing image_path values in test metadata.")
    if test_df["label"].isna().any():
        raise ValueError("Missing labels in test metadata.")

    test_df["label"] = test_df["label"].astype(int)
    if not set(test_df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be encoded as 0=Real and 1=AI-generated.")

    print("\nTest metadata loaded.")
    print(f"Test samples: {len(test_df)}")
    print("\nClass distribution:")
    print(test_df["label"].value_counts().sort_index())
    print("\nGenerator distribution:")
    print(test_df["generator"].value_counts())

    return test_df


# ============================================================
# 5. RESOLVE AND LOAD IMAGE PATHS
# ============================================================

def resolve_image_path(image_path):
    path = Path(str(image_path))
    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([
            PROJECT_ROOT / path,
            DATA_DIR / path,
            IMAGE_DIR / path,
            IMAGE_DIR / path.name,
        ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    matches = list(IMAGE_DIR.rglob(path.name))
    if len(matches) == 1:
        return matches[0]

    raise FileNotFoundError(
        f"Could not uniquely resolve image path: {image_path}. "
        f"Filename matches found: {len(matches)}"
    )


def load_original_image(image_path):
    resolved_path = resolve_image_path(image_path)
    with Image.open(resolved_path) as image:
        return image.convert("RGB").copy()


# ============================================================
# 6. IMAGE TRANSFORMATIONS
# ============================================================

def transform_original(image):
    return image.copy()


def transform_jpeg(image, quality):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def transform_resize(image, target_size):
    return image.resize(
        (target_size, target_size),
        Image.Resampling.BICUBIC,
    )


def transform_blur(image, radius):
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def transform_brightness(image, factor):
    return ImageEnhance.Brightness(image).enhance(factor)


def transform_contrast(image, factor):
    return ImageEnhance.Contrast(image).enhance(factor)


# ============================================================
# 7. EXTRACT HOG FEATURES
# Must match training preprocessing:
# grayscale -> 128x128 LANCZOS -> HOG -> transform_sqrt=True
# ============================================================

def extract_hog_features(image_input):
    if isinstance(image_input, Image.Image):
        image = image_input.convert("L")
    else:
        with Image.open(image_input) as opened_image:
            image = opened_image.convert("L")

    gray_image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )

    image_array = np.asarray(gray_image, dtype=np.uint8)

    features = hog(
        image_array,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm=BLOCK_NORM,
        transform_sqrt=TRANSFORM_SQRT,
        feature_vector=True,
    )

    return features.astype(np.float32)


# ============================================================
# 8. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred, y_score):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_ai": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_ai": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_real": float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "f1_ai": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
    }


def calculate_generator_metrics(test_df, y_true, y_pred):
    rows = []

    generator_values = test_df["generator"].fillna("Unknown").to_numpy()

    for generator_name in sorted(pd.unique(generator_values)):
        mask = generator_values == generator_name
        generator_true = y_true[mask]
        generator_pred = y_pred[mask]

        rows.append({
            "generator": generator_name,
            "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(generator_true, generator_pred)),
            "recall_ai": float(
                recall_score(
                    generator_true, generator_pred,
                    pos_label=1, zero_division=0
                )
            ),
            "recall_real": float(
                recall_score(
                    generator_true, generator_pred,
                    pos_label=0, zero_division=0
                )
            ),
            "f1_ai": float(
                f1_score(
                    generator_true, generator_pred,
                    pos_label=1, zero_division=0
                )
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 9. BASELINE PARITY CHECK
# Compare the evaluator's ORIGINAL predictions with the saved
# training/evaluation baseline predictions before running
# transformations. This detects stale or mismatched artifacts.
# ============================================================

def verify_baseline_parity(test_df, y_true, y_pred, y_score):
    if not BASELINE_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "Baseline predictions file not found:\n"
            f"{BASELINE_PREDICTIONS_PATH}\n"
            "Do not proceed until the baseline prediction CSV is available."
        )

    baseline = pd.read_csv(BASELINE_PREDICTIONS_PATH)

    required = [
        "image_id", "generator", "y_true", "y_pred", "decision_score"
    ]
    missing = [column for column in required if column not in baseline.columns]
    if missing:
        raise ValueError(
            f"Baseline CSV is missing required columns: {missing}"
        )

    if baseline["image_id"].isna().any():
        raise ValueError("Baseline CSV contains missing image_id values.")
    if baseline["image_id"].duplicated().any():
        raise ValueError("Baseline CSV contains duplicate image_id values.")

    if len(baseline) != len(test_df):
        raise ValueError(
            f"Baseline row count ({len(baseline)}) does not match "
            f"test metadata ({len(test_df)})."
        )

    # Align the baseline rows to the current metadata order using image_id.
    current_ids = test_df["image_id"].astype(str).reset_index(drop=True)
    baseline["image_id"] = baseline["image_id"].astype(str)

    if set(current_ids) != set(baseline["image_id"]):
        current_set = set(current_ids)
        baseline_set = set(baseline["image_id"])
        missing_from_baseline = sorted(current_set - baseline_set)[:10]
        extra_in_baseline = sorted(baseline_set - current_set)[:10]
        raise ValueError(
            "Baseline/test image IDs do not match.\n"
            f"Missing from baseline (first 10): {missing_from_baseline}\n"
            f"Extra in baseline (first 10): {extra_in_baseline}"
        )

    baseline = (
        baseline.set_index("image_id")
        .loc[current_ids]
        .reset_index()
    )

    baseline_y_true = baseline["y_true"].to_numpy(dtype=int)
    baseline_y_pred = baseline["y_pred"].to_numpy(dtype=int)
    baseline_scores = baseline["decision_score"].to_numpy(dtype=float)

    metadata_generators = (
        test_df["generator"].fillna("Unknown").astype(str).to_numpy()
    )
    baseline_generators = (
        baseline["generator"].fillna("Unknown").astype(str).to_numpy()
    )

    generator_match = np.array_equal(
        metadata_generators, baseline_generators
    )
    labels_match = np.array_equal(y_true, baseline_y_true)
    predictions_match = np.array_equal(y_pred, baseline_y_pred)
    scores_match = np.allclose(
        y_score,
        baseline_scores,
        atol=SCORE_ATOL,
        rtol=SCORE_RTOL,
        equal_nan=False,
    )

    parity = {
        "baseline_file": str(BASELINE_PREDICTIONS_PATH),
        "test_samples": int(len(test_df)),
        "image_ids_match": True,
        "generator_order_match": bool(generator_match),
        "ground_truth_labels_match": bool(labels_match),
        "predicted_labels_match": bool(predictions_match),
        "decision_scores_match": bool(scores_match),
        "score_max_absolute_difference": float(
            np.max(np.abs(y_score - baseline_scores))
        ),
        "score_atol": SCORE_ATOL,
        "score_rtol": SCORE_RTOL,
        "parity_passed": bool(
            generator_match and labels_match
            and predictions_match and scores_match
        ),
    }

    with open(METRICS_DIR / "baseline_parity_check.json", "w") as file:
        json.dump(parity, file, indent=4)

    print("\n" + "=" * 65)
    print("HOG BASELINE PARITY CHECK")
    print("=" * 65)
    for key, value in parity.items():
        print(f"{key}: {value}")

    if not parity["parity_passed"]:
        raise RuntimeError(
            "\nBASELINE PARITY FAILED. Robustness evaluation has been stopped.\n"
            "Check that the model file, metadata, image paths, preprocessing, "
            "and baseline test_predictions.csv all belong to the same run. "
            "Do not use the generated robustness metrics for reporting."
        )

    print("\nBaseline parity PASSED. Proceeding with transformations.")
    return parity


# ============================================================
# 10. EVALUATE ONE CONDITION
# ============================================================

def evaluate_condition(
    model,
    test_df,
    y_true,
    condition_name,
    transform_function,
):
    print(f"\nEvaluating condition: {condition_name}")

    feature_list = []

    for index, row in enumerate(test_df.itertuples(index=False), start=1):
        image = load_original_image(row.image_path)
        transformed_image = transform_function(image)
        feature_list.append(extract_hog_features(transformed_image))

        if index % 250 == 0:
            print(f"Processed {index}/{len(test_df)} images")

    X = np.vstack(feature_list)

    expected_shape = (len(test_df), EXPECTED_FEATURES)
    if X.shape != expected_shape:
        raise ValueError(
            f"Unexpected feature matrix shape: {X.shape}; "
            f"expected {expected_shape}"
        )

    # LinearSVC.predict() applies its learned decision boundary (zero
    # for the binary decision function); do not apply a 0.5 threshold.
    y_pred = model.predict(X).astype(int)
    y_score = model.decision_function(X).astype(float)

    metrics = calculate_metrics(y_true, y_pred, y_score)
    metrics["condition"] = condition_name
    metrics["samples"] = int(len(y_true))

    prediction_df = test_df[["image_id", "generator", "label"]].copy()
    prediction_df["predicted_label"] = y_pred
    prediction_df["decision_score"] = y_score

    safe_name = (
        condition_name.replace(" ", "_")
        .replace("=", "")
        .replace(".", "_")
        .replace("×", "x")
    )

    prediction_df.to_csv(
        METRICS_DIR / f"predictions_{safe_name}.csv",
        index=False,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    confusion_df = pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"],
    )
    confusion_df.to_csv(
        METRICS_DIR / f"confusion_{safe_name}.csv"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        METRICS_DIR / f"classification_{safe_name}.csv"
    )

    generator_df = calculate_generator_metrics(
        test_df, y_true, y_pred
    )
    generator_df.to_csv(
        METRICS_DIR / f"generator_{safe_name}.csv",
        index=False,
    )

    print(f"Accuracy:   {metrics['accuracy']:.4f}")
    print(f"Macro F1:   {metrics['macro_f1']:.4f}")
    print(f"AI recall:  {metrics['recall_ai']:.4f}")
    print(f"Real recall:{metrics['recall_real']:.4f}")
    print(f"ROC-AUC:    {metrics['roc_auc']:.4f}")

    # Return predictions/scores so Original can be parity-checked.
    return metrics, y_pred, y_score


# ============================================================
# 11. ROBUSTNESS PLOTS
# ============================================================

def create_robustness_plots(results_df):
    metrics_to_plot = [
        "accuracy", "macro_f1", "recall_ai", "recall_real", "roc_auc"
    ]

    for metric in metrics_to_plot:
        fig, ax = plt.subplots(figsize=(13, 6))
        ax.bar(results_df["condition"], results_df[metric])
        ax.set_title(f"HOG + SVM Robustness - {metric}")
        ax.set_ylabel(metric)
        ax.set_xlabel("Image transformation")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=65)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"robustness_{metric}.png", dpi=300)
        plt.close(fig)


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():
    print("=" * 70)
    print("HOG + LINEAR SVM ROBUSTNESS EVALUATION")
    print("=" * 70)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Frozen HOG model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    print(f"\nFrozen HOG model loaded: {MODEL_PATH}")

    # Validate the model type/label order expected by this evaluator.
    if not hasattr(model, "predict") or not hasattr(model, "decision_function"):
        raise TypeError(
            "Loaded model must implement predict() and decision_function()."
        )

    model_classes = getattr(model, "classes_", None)
    if model_classes is not None and not np.array_equal(
        np.asarray(model_classes), np.array([0, 1])
    ):
        raise ValueError(
            f"Expected model classes [0, 1], found {model_classes}."
        )

    test_df = load_test_metadata()
    y_true = test_df["label"].to_numpy(dtype=int)

    model_feature_count = getattr(model, "n_features_in_", None)
    if (
        model_feature_count is not None
        and model_feature_count != EXPECTED_FEATURES
    ):
        raise ValueError(
            f"Model expects {model_feature_count} features, "
            f"but evaluator is configured for {EXPECTED_FEATURES}."
        )

    # Original must be evaluated first and checked against the saved
    # baseline before any transformed-condition results are accepted.
    conditions = [("Original", transform_original)]

    for quality in JPEG_QUALITIES:
        conditions.append((
            f"JPEG quality {quality}",
            lambda image, q=quality: transform_jpeg(image, q),
        ))

    for size in RESIZE_SIZES:
        conditions.append((
            f"Resize {size}x{size}",
            lambda image, s=size: transform_resize(image, s),
        ))

    for radius in BLUR_RADII:
        conditions.append((
            f"Gaussian blur {radius}",
            lambda image, r=radius: transform_blur(image, r),
        ))

    for factor in BRIGHTNESS_FACTORS:
        conditions.append((
            f"Brightness {factor}",
            lambda image, f=factor: transform_brightness(image, f),
        ))

    for factor in CONTRAST_FACTORS:
        conditions.append((
            f"Contrast {factor}",
            lambda image, f=factor: transform_contrast(image, f),
        ))

    all_results = []

    for condition_index, (condition_name, transform_function) in enumerate(
        conditions
    ):
        metrics, y_pred, y_score = evaluate_condition(
            model=model,
            test_df=test_df,
            y_true=y_true,
            condition_name=condition_name,
            transform_function=transform_function,
        )

        if condition_index == 0:
            verify_baseline_parity(
                test_df=test_df,
                y_true=y_true,
                y_pred=y_pred,
                y_score=y_score,
            )

        all_results.append(metrics)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(
        METRICS_DIR / "robustness_comparison.csv",
        index=False,
    )

    original_metrics = (
        results_df.loc[results_df["condition"] == "Original"].iloc[0]
    )

    degradation_columns = [
        "accuracy", "macro_f1", "recall_ai", "recall_real", "roc_auc"
    ]
    degradation_df = results_df[["condition"]].copy()

    for metric in degradation_columns:
        degradation_df[f"{metric}_change"] = (
            results_df[metric] - original_metrics[metric]
        )

    degradation_df.to_csv(
        METRICS_DIR / "robustness_degradation_vs_original.csv",
        index=False,
    )

    create_robustness_plots(results_df)

    configuration = {
        "experiment": "HOG + Linear SVM robustness evaluation",
        "model_path": str(MODEL_PATH),
        "baseline_predictions_path": str(BASELINE_PREDICTIONS_PATH),
        "test_metadata_path": str(METADATA_PATH),
        "test_samples": int(len(test_df)),
        "hog_features": EXPECTED_FEATURES,
        "image_size": IMAGE_SIZE,
        "orientations": ORIENTATIONS,
        "pixels_per_cell": PIXELS_PER_CELL,
        "cells_per_block": CELLS_PER_BLOCK,
        "block_norm": BLOCK_NORM,
        "transform_sqrt": TRANSFORM_SQRT,
        "jpeg_qualities": JPEG_QUALITIES,
        "resize_sizes": RESIZE_SIZES,
        "blur_radii": BLUR_RADII,
        "brightness_factors": BRIGHTNESS_FACTORS,
        "contrast_factors": CONTRAST_FACTORS,
        "model_retrained": False,
        "test_used_for_model_selection": False,
        "baseline_parity_required": True,
        "decision_rule": "model.predict(X); no manual 0.5 threshold",
    }

    with open(
        METRICS_DIR / "robustness_configuration.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(configuration, file, indent=4)

    print("\n" + "=" * 70)
    print("ROBUSTNESS EVALUATION COMPLETED")
    print("=" * 70)
    print("\nCombined robustness results:")
    print(
        results_df[
            [
                "condition", "accuracy", "macro_f1",
                "recall_ai", "recall_real", "roc_auc",
            ]
        ].to_string(index=False)
    )
    print(f"\nResults directory:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
