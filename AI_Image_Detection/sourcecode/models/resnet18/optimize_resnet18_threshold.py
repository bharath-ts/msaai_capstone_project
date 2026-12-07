
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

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


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "resnet18"
MODEL_PATH = RESULT_DIR / "models" / "resnet18_best.pth"

OUTPUT_DIR = RESULT_DIR / "threshold_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 128
BATCH_SIZE = 16

THRESHOLDS = np.round(
    np.arange(0.10, 0.901, 0.01),
    2
)

print("\n" + "=" * 65)
print("RESNET-18 DECISION THRESHOLD OPTIMIZATION")
print("=" * 65)

print("Device:", DEVICE)


# ============================================================
# 2. LOAD METADATA
# ============================================================

metadata = pd.read_csv(METADATA_PATH)

train_df = metadata[
    metadata["split"].astype(str).str.lower() == "train"
].copy()

val_df = metadata[
    metadata["split"].astype(str).str.lower().isin(
        ["validation", "val"]
    )
].copy()

test_df = metadata[
    metadata["split"].astype(str).str.lower() == "test"
].copy()

print("\nDataset counts:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# 3. IMAGE PATH RESOLUTION
# ============================================================

def resolve_image_path(value):

    path = Path(str(value))

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(path)

    return path


# ============================================================
# 4. TRANSFORM
# Must match ResNet-18 training preprocessing.
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ============================================================
# 5. DATASET
# ============================================================

class ImageDataset(Dataset):

    def __init__(self, dataframe):

        self.dataframe = dataframe.reset_index(drop=True)

        self.paths = [
            resolve_image_path(path)
            for path in self.dataframe["image_path"]
        ]

        self.labels = self.dataframe["label"].values.astype(
            np.int64
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        image = Image.open(
            self.paths[index]
        ).convert("RGB")

        image = eval_transform(image)

        label = int(self.labels[index])

        return image, label


val_loader = DataLoader(
    ImageDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    ImageDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 6. LOAD RESNET-18 CHECKPOINT
# ============================================================

print("\nLoading best ResNet-18 checkpoint...")

model = resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()

print("Checkpoint loaded successfully.")

if isinstance(checkpoint, dict):
    print("Best training epoch:", checkpoint.get("best_epoch"))
    print(
        "Best validation macro F1:",
        checkpoint.get("best_validation_macro_f1")
    )


# ============================================================
# 7. GENERATE PROBABILITIES
# ============================================================

def generate_probabilities(loader):

    all_labels = []
    all_probabilities = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_labels.extend(
                labels.numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    return (
        np.asarray(all_labels),
        np.asarray(all_probabilities)
    )


print("\nGenerating validation probabilities...")

y_val, p_val = generate_probabilities(val_loader)

print("Validation samples:", len(y_val))


# ============================================================
# 8. METRICS FUNCTION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_ai": precision_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),
        "recall_ai": recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),
        "recall_real": recall_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0
        ),
        "f1_ai": f1_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),
        "average_precision": average_precision_score(
            y_true,
            probabilities
        ),
    }


# ============================================================
# 9. VALIDATION THRESHOLD SEARCH
# ============================================================

print("\nEvaluating thresholds on validation set...")

threshold_results = []

for threshold in THRESHOLDS:

    metrics = calculate_metrics(
        y_val,
        p_val,
        threshold
    )

    threshold_results.append(metrics)

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df.to_csv(
    OUTPUT_DIR / "validation_threshold_results.csv",
    index=False
)

# Find maximum validation macro F1.
# If tied, prefer the threshold closest to 0.50.
max_macro_f1 = threshold_df["macro_f1"].max()

candidates = threshold_df[
    np.isclose(
        threshold_df["macro_f1"],
        max_macro_f1
    )
].copy()

candidates["distance_from_050"] = (
    candidates["threshold"] - 0.50
).abs()

best_row = candidates.sort_values(
    "distance_from_050"
).iloc[0]

best_threshold = float(
    best_row["threshold"]
)

print("\n==========================================")
print("VALIDATION THRESHOLD SELECTION")
print("==========================================")

print("Selected threshold:", best_threshold)
print(
    "Best validation macro F1:",
    round(best_row["macro_f1"], 6)
)

print(
    "Validation AI recall:",
    round(best_row["recall_ai"], 6)
)

print(
    "Validation real recall:",
    round(best_row["recall_real"], 6)
)


# ============================================================
# 10. PLOT VALIDATION THRESHOLD PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    threshold_df["threshold"],
    threshold_df["macro_f1"],
    label="Macro F1"
)

ax.plot(
    threshold_df["threshold"],
    threshold_df["recall_ai"],
    label="AI Recall"
)

ax.plot(
    threshold_df["threshold"],
    threshold_df["recall_real"],
    label="Real Recall"
)

ax.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.2f}"
)

ax.axvline(
    0.50,
    linestyle=":",
    label="Original threshold = 0.50"
)

ax.set_xlabel("Decision Threshold")
ax.set_ylabel("Metric Value")
ax.set_title("ResNet-18 Validation Threshold Analysis")

ax.set_ylim(0, 1)
ax.legend()
ax.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_threshold_analysis.png",
    dpi=160
)

plt.close(fig)


# ============================================================
# 11. FREEZE SELECTED THRESHOLD
# ============================================================

with open(
    OUTPUT_DIR / "selected_threshold.json",
    "w"
) as file:

    json.dump(
        {
            "selected_threshold": best_threshold,
            "selection_metric": "validation_macro_f1",
            "validation_macro_f1": float(
                best_row["macro_f1"]
            ),
            "original_threshold": 0.50,
        },
        file,
        indent=4
    )


# ============================================================
# 12. TEST EVALUATION
# Only now evaluate test probabilities.
# ============================================================

print("\nGenerating test probabilities...")

y_test, p_test = generate_probabilities(test_loader)

print("Test samples:", len(y_test))


# Evaluate original and selected thresholds.
test_results = []

for threshold_name, threshold in [
    ("original_050", 0.50),
    ("optimized", best_threshold),
]:

    metrics = calculate_metrics(
        y_test,
        p_test,
        threshold
    )

    metrics["threshold_type"] = threshold_name

    test_results.append(metrics)

test_results_df = pd.DataFrame(
    test_results
)

test_results_df.to_csv(
    OUTPUT_DIR / "test_threshold_comparison.csv",
    index=False
)


# ============================================================
# 13. TEST PREDICTIONS
# ============================================================

test_predictions = test_df.reset_index(
    drop=True
).copy()

test_predictions["y_true"] = y_test
test_predictions["probability_ai"] = p_test

test_predictions["prediction_at_050"] = (
    p_test >= 0.50
).astype(int)

test_predictions["prediction_optimized"] = (
    p_test >= best_threshold
).astype(int)

test_predictions.to_csv(
    OUTPUT_DIR / "test_predictions_threshold_comparison.csv",
    index=False
)


# ============================================================
# 14. CONFUSION MATRICES
# ============================================================

for name, threshold in [
    ("original_050", 0.50),
    ("optimized", best_threshold),
]:

    predictions = (
        p_test >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{name}.csv"
    )


# ============================================================
# 15. GENERATOR-WISE COMPARISON
# ============================================================

generator_results = []

for generator in sorted(
    test_predictions["generator"].unique()
):

    subset = test_predictions[
        test_predictions["generator"] == generator
    ]

    subset_true = subset["y_true"].values

    for threshold_name, prediction_column in [
        ("original_050", "prediction_at_050"),
        ("optimized", "prediction_optimized"),
    ]:

        subset_pred = subset[prediction_column].values

        if generator == "real":

            recall_real = recall_score(
                subset_true,
                subset_pred,
                pos_label=0,
                zero_division=0
            )

            recall_ai = np.nan

        else:

            recall_ai = recall_score(
                subset_true,
                subset_pred,
                pos_label=1,
                zero_division=0
            )

            recall_real = np.nan

        generator_results.append({
            "generator": generator,
            "threshold_type": threshold_name,
            "samples": len(subset),
            "accuracy": accuracy_score(
                subset_true,
                subset_pred
            ),
            "recall_ai": recall_ai,
            "recall_real": recall_real,
        })

generator_df = pd.DataFrame(
    generator_results
)

generator_df.to_csv(
    OUTPUT_DIR / "generator_wise_threshold_comparison.csv",
    index=False
)


# ============================================================
# 16. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("TEST THRESHOLD COMPARISON")
print("=" * 65)

print(
    test_results_df[
        [
            "threshold_type",
            "threshold",
            "accuracy",
            "macro_f1",
            "precision_ai",
            "recall_ai",
            "recall_real",
            "roc_auc"
        ]
    ].to_string(index=False)
)

print("\nGenerator-wise results:")

print(
    generator_df.to_string(index=False)
)

print("\nSelected threshold:", best_threshold)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nThreshold optimization completed.")
