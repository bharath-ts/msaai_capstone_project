
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"D:\Masters\C10_AAI_590_Capstone Project\AIImageDetection"
)

RESULT_DIR = PROJECT_ROOT / "results" / "hog_svm"
FEATURE_DIR = RESULT_DIR / "features"
MODEL_DIR = RESULT_DIR / "models"

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "sample_metadata.csv"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_C = 0.01
RANDOM_STATE = 42


# ============================================================
# LOAD EXISTING FEATURES
# ============================================================

def load_features():

    X_train = np.load(
        FEATURE_DIR / "hog_features_train.npy"
    )

    X_val = np.load(
        FEATURE_DIR / "hog_features_validation.npy"
    )

    X_test = np.load(
        FEATURE_DIR / "hog_features_test.npy"
    )

    metadata = pd.read_csv(METADATA_PATH)

    train_df = (
        metadata[metadata["split"] == "train"]
        .reset_index(drop=True)
    )

    val_df = (
        metadata[metadata["split"] == "validation"]
        .reset_index(drop=True)
    )

    test_df = (
        metadata[metadata["split"] == "test"]
        .reset_index(drop=True)
    )

    # Verify feature manifests before using cached arrays.
    for split_name, split_df in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df)
    ]:

        manifest = pd.read_csv(
            FEATURE_DIR / f"hog_manifest_{split_name}.csv"
        )

        expected = split_df[
            ["image_id", "label", "generator", "split"]
        ].reset_index(drop=True)

        if not expected.equals(manifest):
            raise ValueError(
                f"{split_name} manifest does not match metadata."
            )

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        train_df, val_df, test_df
    )


# ============================================================
# METRICS
# ============================================================

def evaluate_predictions(y_true, scores, threshold):

    y_pred = (scores >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision_ai": float(
            precision_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),
        "recall_ai": float(
            recall_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),
        "recall_real": float(
            recall_score(
                y_true, y_pred,
                pos_label=0,
                zero_division=0
            )
        ),
        "f1_ai": float(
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
            roc_auc_score(y_true, scores)
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        train_df, val_df, test_df
    ) = load_features()

    print("Cached HOG features loaded.")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # --------------------------------------------------------
    # 1. Train using training partition only
    # --------------------------------------------------------

    validation_model = LinearSVC(
        C=BEST_C,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=10000,
        dual="auto"
    )

    validation_model.fit(X_train, y_train)

    validation_scores = (
        validation_model.decision_function(X_val)
    )

    # --------------------------------------------------------
    # 2. Tune decision threshold on validation data
    # --------------------------------------------------------

    # Candidate thresholds from validation decision scores.
    thresholds = np.unique(
        np.quantile(
            validation_scores,
            np.linspace(0, 1, 401)
        )
    )

    validation_results = []

    for threshold in thresholds:

        metrics = evaluate_predictions(
            y_val,
            validation_scores,
            threshold
        )

        validation_results.append(metrics)

    validation_results_df = pd.DataFrame(
        validation_results
    )

    validation_results_df.to_csv(
        RESULT_DIR / "threshold_validation_results.csv",
        index=False
    )

    # Select threshold using macro F1.
    best_index = (
        validation_results_df["macro_f1"].idxmax()
    )

    best_result = validation_results_df.loc[
        best_index
    ]

    best_threshold = float(
        best_result["threshold"]
    )

    print("\nBest validation threshold:")
    print(best_threshold)

    print("\nValidation metrics at selected threshold:")
    print(best_result.to_string())

    # --------------------------------------------------------
    # 3. Retrain on train + validation
    # --------------------------------------------------------

    X_train_val = np.concatenate(
        [X_train, X_val],
        axis=0
    )

    y_train_val = np.concatenate(
        [y_train, y_val],
        axis=0
    )

    final_model = LinearSVC(
        C=BEST_C,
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
    # 4. Evaluate test data with tuned threshold
    # --------------------------------------------------------

    test_scores = final_model.decision_function(X_test)

    test_metrics = evaluate_predictions(
        y_test,
        test_scores,
        best_threshold
    )

    test_predictions = (
        test_scores >= best_threshold
    ).astype(int)

    print("\nFINAL TEST RESULTS - TUNED THRESHOLD")
    print("-" * 50)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Real", "AI-generated"],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    print("\nConfusion matrix:")
    print(cm)

    # --------------------------------------------------------
    # 5. Save results
    # --------------------------------------------------------

    test_metrics["best_C"] = BEST_C
    test_metrics["training_samples"] = len(y_train_val)
    test_metrics["test_samples"] = len(y_test)
    test_metrics["threshold_selection_metric"] = "macro_f1"

    with open(
        RESULT_DIR / "tuned_threshold_test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_metrics,
            file,
            indent=4
        )

    predictions_df = pd.DataFrame({
        "image_id": test_df["image_id"].to_numpy(),
        "generator": test_df["generator"].to_numpy(),
        "y_true": y_test,
        "y_pred": test_predictions,
        "decision_score": test_scores,
        "threshold": best_threshold
    })

    predictions_df.to_csv(
        RESULT_DIR / "tuned_threshold_test_predictions.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"]
    ).to_csv(
        RESULT_DIR / "tuned_threshold_confusion_matrix.csv"
    )

    joblib_path = MODEL_DIR / "hog_linear_svm_tuned.joblib"

    import joblib

    joblib.dump(
        {
            "model": final_model,
            "threshold": best_threshold,
            "C": BEST_C
        },
        joblib_path
    )

    print("\nSaved tuned model:", joblib_path)
    print("\nThreshold tuning completed.")


if __name__ == "__main__":
    main()
