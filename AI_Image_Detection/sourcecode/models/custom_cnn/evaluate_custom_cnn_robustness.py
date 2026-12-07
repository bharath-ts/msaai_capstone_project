
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageEnhance

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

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
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "custom_cnn"
    / "models"
    / "custom_cnn_best.pth"
)

RESULT_DIR = PROJECT_ROOT / "results" / "custom_cnn_robustness"

METRICS_DIR = RESULT_DIR / "metrics"
PLOTS_DIR = RESULT_DIR / "plots"

for directory in [METRICS_DIR, PLOTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Model input configuration
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
NUM_WORKERS = 0

NUM_CLASSES = 2
AI_THRESHOLD = 0.50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

# IMPORTANT:
# This must match train_custom_cnn.py exactly.
#
# Original training preprocessing:
# 1. Resize to 128 x 128 using BILINEAR
# 2. Convert to tensor
# 3. Normalize with mean=0.5 and std=0.5
#
# Image transformations are applied BEFORE this pipeline.

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(
        IMAGE_SIZE,
        interpolation=transforms.InterpolationMode.BILINEAR
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# ============================================================
# 3. CUSTOM CNN ARCHITECTURE
# ============================================================

class CustomCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super(CustomCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(p=0.4),

            nn.Linear(128, 64),

            nn.ReLU(inplace=True),

            nn.Dropout(p=0.3),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# 4. DATASET PATH RESOLUTION
# ============================================================

def resolve_image_path(image_path):

    path = Path(str(image_path))

    if path.is_absolute() and path.exists():
        return path

    candidates = [
        PROJECT_ROOT / path,
        DATA_DIR / path,
        DATA_DIR / "images" / path.name
    ]

    for candidate in candidates:

        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# ============================================================
# 5. IMAGE TRANSFORMATION FUNCTIONS
# ============================================================

def apply_image_condition(image, condition):

    """
    Apply image-level transformation to a PIL image.

    The common 128x128 resize, tensor conversion and
    normalization are applied later by IMAGE_TRANSFORM.
    """

    image = image.convert("RGB")

    # --------------------------------------------------------
    # Original image
    # --------------------------------------------------------

    if condition == "original":
        return image

    # --------------------------------------------------------
    # JPEG compression
    # --------------------------------------------------------

    elif condition == "jpeg_q90":

        import io

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=90
        )

        buffer.seek(0)

        return Image.open(buffer).convert("RGB")

    elif condition == "jpeg_q70":

        import io

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=70
        )

        buffer.seek(0)

        return Image.open(buffer).convert("RGB")

    elif condition == "jpeg_q50":

        import io

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=50
        )

        buffer.seek(0)

        return Image.open(buffer).convert("RGB")

    # --------------------------------------------------------
    # Resizing
    # --------------------------------------------------------

    elif condition == "resize_256":

        return image.resize(
            (256, 256),
            Image.Resampling.BILINEAR
        )

    # --------------------------------------------------------
    # Gaussian blur
    # --------------------------------------------------------

    elif condition == "blur_1":

        return image.filter(
            ImageFilter.GaussianBlur(radius=1.0)
        )

    elif condition == "blur_2":

        return image.filter(
            ImageFilter.GaussianBlur(radius=2.0)
        )

    # --------------------------------------------------------
    # Brightness
    # --------------------------------------------------------

    elif condition == "brightness_0.8":

        enhancer = ImageEnhance.Brightness(image)

        return enhancer.enhance(0.8)

    elif condition == "brightness_1.2":

        enhancer = ImageEnhance.Brightness(image)

        return enhancer.enhance(1.2)

    # --------------------------------------------------------
    # Contrast
    # --------------------------------------------------------

    elif condition == "contrast_0.8":

        enhancer = ImageEnhance.Contrast(image)

        return enhancer.enhance(0.8)

    elif condition == "contrast_1.2":

        enhancer = ImageEnhance.Contrast(image)

        return enhancer.enhance(1.2)

    else:

        raise ValueError(
            f"Unknown transformation condition: {condition}"
        )


# ============================================================
# 6. PYTORCH DATASET
# ============================================================

class RobustnessDataset(Dataset):

    def __init__(
        self,
        dataframe,
        condition="original"
    ):

        self.dataframe = dataframe.reset_index(drop=True)

        self.condition = condition

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = resolve_image_path(
            row["image_path"]
        )

        with Image.open(image_path) as source_image:

            image = source_image.convert("RGB")

            # Apply robustness transformation first.
            image = apply_image_condition(
                image,
                self.condition
            )

            # Apply exactly the same preprocessing
            # used during original model training.
            image = IMAGE_TRANSFORM(image)

        label = int(row["label"])

        return (
            image,
            torch.tensor(label, dtype=torch.long),
            index
        )


# ============================================================
# 7. LOAD AND VALIDATE METADATA
# ============================================================

def load_test_metadata():

    print("\nLoading dataset metadata...")

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    metadata = pd.read_csv(METADATA_PATH)

    required_columns = [
        "image_path",
        "image_id",
        "label",
        "split",
        "generator"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    if metadata[required_columns].isnull().any().any():

        raise ValueError(
            "Missing values detected in required metadata columns."
        )

    metadata["label"] = metadata["label"].astype(int)

    if not set(metadata["label"].unique()).issubset({0, 1}):

        raise ValueError(
            "Expected labels: 0=Real and 1=AI-generated."
        )

    test_df = metadata[
        metadata["split"] == "test"
    ].copy()

    if len(test_df) != 1498:

        raise ValueError(
            f"Expected 1498 test samples, found {len(test_df)}."
        )

    expected_counts = {
        0: 214,
        1: 1284
    }

    actual_counts = (
        test_df["label"]
        .value_counts()
        .to_dict()
    )

    if actual_counts != expected_counts:

        raise ValueError(
            f"Unexpected test distribution: {actual_counts}"
        )

    print("\nTest set distribution:")

    print(test_df["label"].value_counts().sort_index())

    print("\nGenerator distribution:")

    print(test_df["generator"].value_counts().sort_index())

    print("\nChecking test image paths...")

    for image_path in test_df["image_path"]:

        resolve_image_path(image_path)

    print("All test image paths verified.")

    return test_df.reset_index(drop=True)


# ============================================================
# 8. LOAD MODEL CHECKPOINT
# ============================================================

def load_model():

    print("\nLoading Custom CNN checkpoint...")

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = CustomCNN().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Original training script saves model.state_dict().
    model.load_state_dict(
        checkpoint,
        strict=True
    )

    model.eval()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Checkpoint loaded successfully.")

    print("Total model parameters:", total_parameters)

    print("Input image size:", IMAGE_SIZE[0])

    if total_parameters != 102082:

        raise ValueError(
            f"Unexpected model parameter count: {total_parameters}"
        )

    return model


# ============================================================
# 9. EVALUATE ONE ROBUSTNESS CONDITION
# ============================================================

def evaluate_condition(
    model,
    test_df,
    condition
):

    print("\n" + "=" * 65)

    print(f"Evaluating: {condition}")

    print("=" * 65)

    dataset = RobustnessDataset(
        test_df,
        condition=condition
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_indices = []

    start_time = time.time()

    model.eval()

    with torch.no_grad():

        for batch_number, (images, labels, indices) in enumerate(loader):

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            probability_ai = probabilities[:, 1]

            predictions = (
                probability_ai >= AI_THRESHOLD
            ).long()

            all_labels.extend(
                labels.numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probability_ai.cpu().numpy()
            )

            all_indices.extend(
                indices.numpy()
            )

            processed = min(
                (batch_number + 1) * BATCH_SIZE,
                len(dataset)
            )

            if processed % 320 == 0 or processed == len(dataset):

                print(
                    f"Processed {processed}/{len(dataset)} images"
                )

    elapsed_time = time.time() - start_time

    y_true = np.asarray(all_labels)

    y_pred = np.asarray(all_predictions)

    y_score = np.asarray(all_probabilities)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {

        "condition": condition,

        "threshold": AI_THRESHOLD,

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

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
            y_score
        ),

        "average_precision": average_precision_score(
            y_true,
            y_score
        ),

        "true_real": int(
            np.sum((y_true == 0) & (y_pred == 0))
        ),

        "false_ai": int(
            np.sum((y_true == 0) & (y_pred == 1))
        ),

        "false_real": int(
            np.sum((y_true == 1) & (y_pred == 0))
        ),

        "true_ai": int(
            np.sum((y_true == 1) & (y_pred == 1))
        ),

        "test_samples": len(y_true),

        "evaluation_seconds": elapsed_time
    }

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Real",
            "AI-generated"
        ],
        output_dict=True,
        zero_division=0
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\nMetrics:")

    for name, value in metrics.items():

        print(f"{name}: {value}")

    print("\nConfusion matrix:")

    print(cm)

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Real",
                "AI-generated"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions_df = test_df.iloc[all_indices].copy()

    predictions_df = predictions_df.reset_index(drop=True)

    predictions_df["condition"] = condition

    predictions_df["y_true"] = y_true

    predictions_df["y_pred"] = y_pred

    predictions_df["probability_ai"] = y_score

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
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

    # --------------------------------------------------------
    # Save classification report
    # --------------------------------------------------------

    report_df = pd.DataFrame(report).transpose()

    return (
        metrics,
        predictions_df,
        cm_df,
        report_df
    )


# ============================================================
# 10. GENERATOR-WISE ROBUSTNESS EVALUATION
# ============================================================

def calculate_generator_metrics(predictions_df):

    results = []

    for (condition, generator), group in predictions_df.groupby(
        ["condition", "generator"]
    ):

        y_true = group["y_true"].to_numpy()

        y_pred = group["y_pred"].to_numpy()

        result = {

            "condition": condition,

            "generator": generator,

            "samples": len(group),

            "accuracy": accuracy_score(
                y_true,
                y_pred
            ),

            "macro_f1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

            "recall_ai": (
                recall_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0
                )
                if np.any(y_true == 1)
                else np.nan
            ),

            "recall_real": (
                recall_score(
                    y_true,
                    y_pred,
                    pos_label=0,
                    zero_division=0
                )
                if np.any(y_true == 0)
                else np.nan
            )
        }

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# 11. ROBUSTNESS PLOTS
# ============================================================

def save_robustness_plots(results_df):

    metrics_to_plot = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("recall_ai", "AI Recall"),
        ("recall_real", "Real Recall"),
        ("roc_auc", "ROC-AUC")
    ]

    for metric, label in metrics_to_plot:

        plt.figure(figsize=(12, 6))

        plt.bar(
            results_df["condition"],
            results_df[metric]
        )

        plt.xlabel("Image Transformation")

        plt.ylabel(label)

        plt.title(
            f"Custom CNN Robustness: {label}"
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.ylim(0, 1)

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"robustness_{metric}.png",
            dpi=300
        )

        plt.close()

    # Macro F1 change relative to original

    plt.figure(figsize=(12, 6))

    plt.bar(
        results_df["condition"],
        results_df["macro_f1_change_pp"]
    )

    plt.axhline(
        0,
        linewidth=1
    )

    plt.xlabel("Image Transformation")

    plt.ylabel("Macro F1 Change (percentage points)")

    plt.title(
        "Custom CNN: Macro F1 Change from Original"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "robustness_macro_f1_change.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 12. MAIN ROBUSTNESS PIPELINE
# ============================================================

def main():

    print("=" * 75)

    print("CUSTOM CNN ROBUSTNESS EVALUATION")

    print("=" * 75)

    print("\nProject root:", PROJECT_ROOT)

    print("Device:", DEVICE)

    print("Image size:", IMAGE_SIZE)

    print("AI threshold:", AI_THRESHOLD)

    print("\nUsing original training normalization:")
    print("Mean: (0.5, 0.5, 0.5)")
    print("Std : (0.5, 0.5, 0.5)")

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    test_df = load_test_metadata()

    # --------------------------------------------------------
    # Load frozen model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Define robustness conditions
    # --------------------------------------------------------

    conditions = [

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

    all_metrics = []

    all_predictions = []

    all_confusion_matrices = []

    all_classification_reports = []

    # --------------------------------------------------------
    # Evaluate all conditions
    # --------------------------------------------------------

    for condition in conditions:

        (
            metrics,
            predictions_df,
            cm_df,
            report_df
        ) = evaluate_condition(
            model,
            test_df,
            condition
        )

        all_metrics.append(metrics)

        all_predictions.append(predictions_df)

        cm_df.insert(
            0,
            "condition",
            condition
        )

        all_confusion_matrices.append(cm_df)

        report_df.insert(
            0,
            "condition",
            condition
        )

        all_classification_reports.append(report_df)

    # --------------------------------------------------------
    # Create summary dataframe
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_metrics)

    original_macro_f1 = results_df.loc[
        results_df["condition"] == "original",
        "macro_f1"
    ].iloc[0]

    results_df["macro_f1_change_pp"] = (
        results_df["macro_f1"] - original_macro_f1
    ) * 100

    # --------------------------------------------------------
    # Combine predictions
    # --------------------------------------------------------

    predictions_combined = pd.concat(
        all_predictions,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Combine confusion matrices
    # --------------------------------------------------------

    confusion_matrices_df = pd.concat(
        all_confusion_matrices,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Combine classification reports
    # --------------------------------------------------------

    classification_reports_df = pd.concat(
        all_classification_reports,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Generator-wise evaluation
    # --------------------------------------------------------

    generator_metrics_df = calculate_generator_metrics(
        predictions_combined
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    results_df.to_csv(
        METRICS_DIR / "robustness_comparison.csv",
        index=False
    )

    predictions_combined.to_csv(
        METRICS_DIR / "robustness_predictions.csv",
        index=False
    )

    confusion_matrices_df.to_csv(
        METRICS_DIR / "robustness_confusion_matrices.csv",
        index=False
    )

    classification_reports_df.to_csv(
        METRICS_DIR / "robustness_classification_reports.csv",
        index=False
    )

    generator_metrics_df.to_csv(
        METRICS_DIR / "generator_wise_robustness.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    configuration = {

        "model": "Custom CNN",

        "checkpoint": str(MODEL_PATH),

        "input_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "device": str(DEVICE),

        "threshold": AI_THRESHOLD,

        "normalization_mean": [0.5, 0.5, 0.5],

        "normalization_std": [0.5, 0.5, 0.5],

        "interpolation": "BILINEAR",

        "test_samples": len(test_df),

        "conditions": conditions,

        "preprocessing": (
            "RGB conversion -> image transformation -> "
            "Resize 128x128 BILINEAR -> ToTensor -> "
            "Normalize(mean=0.5, std=0.5)"
        )
    }

    with open(
        METRICS_DIR / "experiment_configuration.json",
        "w"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Baseline parity verification
    # --------------------------------------------------------

    original_result = results_df[
        results_df["condition"] == "original"
    ].iloc[0]

    print("\n" + "=" * 75)

    print("ORIGINAL BASELINE VERIFICATION")

    print("=" * 75)

    print(
        f"Accuracy : {original_result['accuracy']:.6f}"
    )

    print(
        f"Macro F1 : {original_result['macro_f1']:.6f}"
    )

    print(
        f"AI Recall: {original_result['recall_ai']:.6f}"
    )

    print(
        f"Real Recall: {original_result['recall_real']:.6f}"
    )

    print(
        f"ROC-AUC  : {original_result['roc_auc']:.6f}"
    )

    # Previously established baseline metrics.
    expected_baseline = {

        "accuracy": 0.8337783711615487,

        "macro_f1": 0.7284325253091521,

        "recall_ai": 0.8496884735202492,

        "recall_real": 0.7383177570093458,

        "roc_auc": 0.8674010830640231
    }

    parity_tolerance = 0.002

    parity_passed = True

    print("\nComparison with established baseline:")

    for metric, expected in expected_baseline.items():

        actual = float(original_result[metric])

        difference = abs(actual - expected)

        passed = difference <= parity_tolerance

        if not passed:
            parity_passed = False

        print(
            f"{metric}: expected={expected:.6f}, "
            f"actual={actual:.6f}, "
            f"difference={difference:.6f}, "
            f"{'PASS' if passed else 'CHECK'}"
        )

    # --------------------------------------------------------
    # Plot results
    # --------------------------------------------------------

    save_robustness_plots(results_df)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("CUSTOM CNN ROBUSTNESS SUMMARY")

    print("=" * 75)

    display_columns = [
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
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nResults saved to:")

    print(RESULT_DIR)

    print("\nBaseline parity:")

    if parity_passed:

        print("PASS - Original condition matches established baseline.")

        print(
            "Robustness results can now be interpreted, "
            "subject to the defined transformation settings."
        )

    else:

        print("FAILED - Original condition does not match baseline.")

        print(
            "Do not interpret the transformed-condition results yet."
        )

        print(
            "Investigate preprocessing, checkpoint, image ordering "
            "and inference differences."
        )

    print("\nCUSTOM CNN ROBUSTNESS EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
