
from pathlib import Path
from io import BytesIO
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path.cwd()

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "sample_metadata.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "resnet18"
    / "models"
    / "resnet18_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "resnet18_robustness"
)

METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"

IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 0

AI_THRESHOLD = 0.50

DEVICE = torch.device("cpu")

# ImageNet normalization used during ResNet-18 training.
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

MODEL_TRANSFORM = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    NORMALIZE
])


# ============================================================
# 2. ROBUSTNESS CONDITIONS
# ============================================================

CONDITIONS = [
    "original",
    "jpeg_q90",
    "jpeg_q70",
    "jpeg_q50",
    "resize_256",
    "blur_1",
    "blur_2",
    "brightness_0.8",
    "brightness_1.2",
    "contrast_0.8",
    "contrast_1.2"
]


# ============================================================
# 3. IMAGE TRANSFORMATIONS
# ============================================================

def apply_condition(image, condition):
    """
    Apply a robustness transformation to an original PIL image.

    The output remains an RGB PIL image.
    """

    image = image.convert("RGB")

    if condition == "original":
        return image

    elif condition == "jpeg_q90":
        quality = 90

    elif condition == "jpeg_q70":
        quality = 70

    elif condition == "jpeg_q50":
        quality = 50

    else:
        quality = None

    if quality is not None:
        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB").copy()

    if condition == "resize_256":
        return image.resize(
            (256, 256),
            Image.Resampling.LANCZOS
        )

    if condition == "blur_1":
        return image.filter(
            ImageFilter.GaussianBlur(radius=1.0)
        )

    if condition == "blur_2":
        return image.filter(
            ImageFilter.GaussianBlur(radius=2.0)
        )

    if condition == "brightness_0.8":
        return ImageEnhance.Brightness(image).enhance(0.8)

    if condition == "brightness_1.2":
        return ImageEnhance.Brightness(image).enhance(1.2)

    if condition == "contrast_0.8":
        return ImageEnhance.Contrast(image).enhance(0.8)

    if condition == "contrast_1.2":
        return ImageEnhance.Contrast(image).enhance(1.2)

    raise ValueError(f"Unknown condition: {condition}")


# ============================================================
# 4. DATASET
# ============================================================

class RobustnessDataset(Dataset):

    def __init__(self, dataframe, condition):

        self.dataframe = dataframe.reset_index(drop=True)
        self.condition = condition

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = Path(row["image_path"])

        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = apply_condition(
            image,
            self.condition
        )

        image_tensor = MODEL_TRANSFORM(image)

        label = int(row["label"])

        return (
            image_tensor,
            label,
            str(row["image_id"]),
            str(row["generator"])
        )


# ============================================================
# 5. LOAD RESNET-18
# ============================================================

def load_model():

    print("\nLoading ResNet-18 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    print("Best epoch:", checkpoint["best_epoch"])

    print(
        "Best validation macro F1:",
        checkpoint["best_validation_macro_f1"]
    )

    print(
        "Checkpoint image size:",
        checkpoint["image_size"]
    )

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_condition(model, test_df, condition):

    print("\n" + "=" * 65)
    print("Evaluating:", condition)
    print("=" * 65)

    dataset = RobustnessDataset(
        test_df,
        condition
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    all_labels = []
    all_probabilities = []
    all_predictions = []
    all_image_ids = []
    all_generators = []

    start_time = time.time()

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader):

            images, labels, image_ids, generators = batch

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            predictions = (
                probabilities >= AI_THRESHOLD
            ).long()

            all_labels.extend(labels.numpy().tolist())

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_image_ids.extend(list(image_ids))
            all_generators.extend(list(generators))

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Processed "
                    f"{min((batch_index + 1) * BATCH_SIZE, len(dataset))}"
                    f"/{len(dataset)} images"
                )

    y_true = np.asarray(all_labels)
    y_prob = np.asarray(all_probabilities)
    y_pred = np.asarray(all_predictions)

    accuracy = accuracy_score(y_true, y_pred)

    precision_ai = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall_ai = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall_real = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        y_prob
    )

    average_precision = average_precision_score(
        y_true,
        y_prob
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        output_dict=True,
        zero_division=0
    )

    elapsed = time.time() - start_time

    metrics = {
        "condition": condition,
        "threshold": AI_THRESHOLD,
        "accuracy": accuracy,
        "precision_ai": precision_ai,
        "recall_ai": recall_ai,
        "recall_real": recall_real,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "true_real": int(cm[0, 0]),
        "false_ai": int(cm[0, 1]),
        "false_real": int(cm[1, 0]),
        "true_ai": int(cm[1, 1]),
        "test_samples": len(y_true),
        "evaluation_seconds": elapsed
    }

    predictions_df = pd.DataFrame({
        "image_id": all_image_ids,
        "generator": all_generators,
        "true_label": y_true,
        "predicted_label": y_pred,
        "probability_ai": y_prob,
        "condition": condition
    })

    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Real", "AI-generated"],
            zero_division=0
        )
    )

    return metrics, predictions_df, cm, report


# ============================================================
# 7. GENERATOR-WISE EVALUATION
# ============================================================

def calculate_generator_metrics(predictions_df):

    rows = []

    for generator, group in predictions_df.groupby("generator"):

        y_true = group["true_label"].to_numpy()
        y_pred = group["predicted_label"].to_numpy()

        row = {
            "generator": generator,
            "samples": len(group),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        }

        if len(np.unique(y_true)) == 2:

            row["recall_real"] = recall_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )

            row["recall_ai"] = recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0
            )

        elif np.all(y_true == 1):

            row["recall_real"] = np.nan

            row["recall_ai"] = recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0
            )

        else:

            row["recall_real"] = recall_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0
            )

            row["recall_ai"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 8. ROBUSTNESS PLOTS
# ============================================================

def create_plots(results_df):

    plot_metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("recall_ai", "AI Recall"),
        ("recall_real", "Real Recall"),
        ("roc_auc", "ROC-AUC")
    ]

    for metric, title in plot_metrics:

        plt.figure(figsize=(12, 6))

        plt.bar(
            results_df["condition"],
            results_df[metric]
        )

        plt.axhline(
            results_df.loc[
                results_df["condition"] == "original",
                metric
            ].iloc[0],
            linestyle="--",
            label="Original baseline"
        )

        plt.title(f"ResNet-18 Robustness - {title}")
        plt.xlabel("Test condition")
        plt.ylabel(title)

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"robustness_{metric}.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 9. MAIN
# ============================================================

def main():

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Project root:", PROJECT_ROOT)
    print("Device:", DEVICE)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # Load metadata.
    metadata = pd.read_csv(METADATA_PATH)

    test_df = metadata[
        metadata["split"] == "test"
    ].copy()

    test_df = test_df.sort_values(
        "image_id"
    ).reset_index(drop=True)

    # Validate test set.
    print("\nTest set distribution:")
    print(test_df["label"].value_counts())

    print("\nGenerator distribution:")
    print(test_df["generator"].value_counts())

    assert len(test_df) == 1498, (
        f"Expected 1498 test images, got {len(test_df)}"
    )

    assert test_df["label"].value_counts().to_dict() == {
        1: 1284,
        0: 214
    }, "Unexpected test label distribution"

    # Check image paths.
    missing = []

    for relative_path in test_df["image_path"]:

        image_path = Path(relative_path)

        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        if not image_path.exists():
            missing.append(str(image_path))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image paths are missing. "
            f"First missing path: {missing[0]}"
        )

    print("\nAll test image paths verified.")

    # Load model once.
    model = load_model()

    all_metrics = []
    all_predictions = []
    all_confusion_matrices = []
    all_reports = []

    # Run every condition.
    for condition in CONDITIONS:

        metrics, predictions, cm, report = evaluate_condition(
            model,
            test_df,
            condition
        )

        all_metrics.append(metrics)
        all_predictions.append(predictions)

        all_confusion_matrices.append({
            "condition": condition,
            "tn_real": int(cm[0, 0]),
            "fp_real_as_ai": int(cm[0, 1]),
            "fn_ai_as_real": int(cm[1, 0]),
            "tp_ai": int(cm[1, 1])
        })

        all_reports.append({
            "condition": condition,
            "classification_report": report
        })

    # Combine results.
    results_df = pd.DataFrame(all_metrics)

    baseline_macro_f1 = results_df.loc[
        results_df["condition"] == "original",
        "macro_f1"
    ].iloc[0]

    baseline_accuracy = results_df.loc[
        results_df["condition"] == "original",
        "accuracy"
    ].iloc[0]

    results_df["macro_f1_change_pp"] = (
        results_df["macro_f1"] - baseline_macro_f1
    ) * 100

    results_df["accuracy_change_pp"] = (
        results_df["accuracy"] - baseline_accuracy
    ) * 100

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    confusion_df = pd.DataFrame(
        all_confusion_matrices
    )

    # Generator-wise metrics for every condition.
    generator_results = []

    for condition in CONDITIONS:

        condition_predictions = predictions_df[
            predictions_df["condition"] == condition
        ]

        generator_metrics = calculate_generator_metrics(
            condition_predictions
        )

        generator_metrics.insert(
            0,
            "condition",
            condition
        )

        generator_results.append(generator_metrics)

    generator_df = pd.concat(
        generator_results,
        ignore_index=True
    )

    # Save results.
    results_df.to_csv(
        METRICS_DIR / "robustness_comparison.csv",
        index=False
    )

    predictions_df.to_csv(
        METRICS_DIR / "robustness_predictions.csv",
        index=False
    )

    confusion_df.to_csv(
        METRICS_DIR / "robustness_confusion_matrices.csv",
        index=False
    )

    generator_df.to_csv(
        METRICS_DIR / "generator_wise_robustness.csv",
        index=False
    )

    with open(
        METRICS_DIR / "classification_reports.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_reports,
            file,
            indent=4
        )

    # Save experiment configuration.
    configuration = {
        "model": "ResNet-18",
        "checkpoint": str(CHECKPOINT_PATH),
        "best_epoch": int(
            torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
                weights_only=True
            )["best_epoch"]
        ),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "device": str(DEVICE),
        "threshold": AI_THRESHOLD,
        "test_samples": len(test_df),
        "real_samples": int((test_df["label"] == 0).sum()),
        "ai_samples": int((test_df["label"] == 1).sum()),
        "conditions": CONDITIONS,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        }
    }

    with open(
        METRICS_DIR / "experiment_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # Create plots.
    create_plots(results_df)

    # Final summary.
    print("\n" + "=" * 75)
    print("RESNET-18 ROBUSTNESS EVALUATION COMPLETED")
    print("=" * 75)

    columns = [
        "condition",
        "accuracy",
        "macro_f1",
        "precision_ai",
        "recall_ai",
        "recall_real",
        "roc_auc",
        "macro_f1_change_pp"
    ]

    print(
        results_df[columns].round(4).to_string(index=False)
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
