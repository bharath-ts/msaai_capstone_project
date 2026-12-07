from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    recall_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = PROJECT_ROOT / "results" / "hog_svm"

FEATURE_DIR = RESULT_DIR / "features"

MODEL_PATH = (
    RESULT_DIR / "models" / "hog_linear_svm.joblib"
)

PREDICTION_PATH = (
    RESULT_DIR / "test_predictions.csv"
)

# Load cached test HOG features
X_test = np.load(
    FEATURE_DIR / "hog_features_test.npy"
)

manifest = pd.read_csv(
    FEATURE_DIR / "hog_manifest_test.csv"
)

metadata = pd.read_csv(
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "sample_metadata.csv"
)

test_df = (
    metadata[metadata["split"] == "test"]
    .reset_index(drop=True)
)

assert np.array_equal(
    manifest["image_id"].astype(str).to_numpy(),
    test_df["image_id"].astype(str).to_numpy()
)

y_true = test_df["label"].to_numpy(dtype=int)

# Load frozen original model
model = joblib.load(MODEL_PATH)

# Evaluate cached HOG features
y_pred = model.predict(X_test)

y_score = model.decision_function(X_test)

print("CACHED HOG FEATURE VERIFICATION")
print("--------------------------------")

print("Feature shape:", X_test.shape)

print("Accuracy:", accuracy_score(y_true, y_pred))

print(
    "Macro F1:",
    f1_score(
        y_true,
        y_pred,
        average="macro"
    )
)

print(
    "AI recall:",
    recall_score(
        y_true,
        y_pred,
        pos_label=1
    )
)

print(
    "Real recall:",
    recall_score(
        y_true,
        y_pred,
        pos_label=0
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(y_true, y_score)
)

# Compare saved predictions if available
if PREDICTION_PATH.exists():

    saved = pd.read_csv(PREDICTION_PATH)

    print("\nSaved prediction columns:")
    print(saved.columns.tolist())

    if "predicted_label" in saved.columns:

        print(
            "Prediction agreement:",
            np.mean(
                saved["predicted_label"].to_numpy()
                == y_pred
            )
        )