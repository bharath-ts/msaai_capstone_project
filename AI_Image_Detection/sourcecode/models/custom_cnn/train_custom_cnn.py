
from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
from PIL import Image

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
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "custom_cnn"

MODEL_DIR = RESULT_DIR / "models"
METRICS_DIR = RESULT_DIR / "metrics"
PLOTS_DIR = RESULT_DIR / "plots"

for directory in [MODEL_DIR, METRICS_DIR, PLOTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Reuse the established 128 x 128 image resolution.
IMAGE_SIZE = (128, 128)

BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 5

NUM_CLASSES = 2
RANDOM_SEED = 42

NUM_WORKERS = 0  # Recommended for Windows CPU environment.

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

# Keep preprocessing identical across train, validation and test.
# No random augmentation in this initial controlled experiment.

image_transform = transforms.Compose([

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
# 5. PYTORCH DATASET
# ============================================================

class AIImageDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = resolve_image_path(
            row["image_path"]
        )

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        label = int(row["label"])

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


# ============================================================
# 6. CUSTOM CNN MODEL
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
# 7. LOAD AND VALIDATE METADATA
# ============================================================

def load_metadata():

    print("\nLoading dataset metadata...")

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
            "Unexpected labels. Expected 0=real and 1=AI."
        )

    train_df = metadata[
        metadata["split"] == "train"
    ].copy()

    val_df = metadata[
        metadata["split"] == "validation"
    ].copy()

    test_df = metadata[
        metadata["split"] == "test"
    ].copy()

    print("\nDataset partition distribution:")

    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    if (
        len(train_df) != 7056
        or len(val_df) != 1446
        or len(test_df) != 1498
    ):

        raise ValueError(
            "Dataset partition sizes differ from the established "
            "10K sample. Check metadata before training."
        )

    return train_df, val_df, test_df


# ============================================================
# 8. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_df):

    class_counts = (
        train_df["label"]
        .value_counts()
        .sort_index()
    )

    if len(class_counts) != 2:

        raise ValueError(
            "Both classes must be present in training data."
        )

    total_samples = len(train_df)

    weights = []

    for class_id in range(NUM_CLASSES):

        class_count = class_counts[class_id]

        weight = total_samples / (
            NUM_CLASSES * class_count
        )

        weights.append(weight)

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTraining class distribution:")

    print(class_counts)

    print("\nClass weights:")

    print(weights.cpu().numpy())

    return weights


# ============================================================
# 9. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_macro_f1


# ============================================================
# 10. VALIDATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy,
        "macro_f1": epoch_macro_f1,
        "labels": np.asarray(all_labels),
        "predictions": np.asarray(all_predictions),
        "probabilities": np.asarray(all_probabilities)
    }


# ============================================================
# 11. FINAL TEST EVALUATION
# ============================================================

def evaluate_test_set(model, test_loader, test_df):

    print("\nEvaluating final test set...")

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(
                labels.numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    y_true = np.asarray(all_labels)

    y_pred = np.asarray(all_predictions)

    y_score = np.asarray(all_probabilities)

    metrics = {

        "accuracy": accuracy_score(
            y_true, y_pred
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
            y_true, y_score
        ),

        "average_precision": average_precision_score(
            y_true, y_score
        ),

        "test_samples": len(y_true)

    }

    print("\nCUSTOM CNN TEST METRICS")

    for name, value in metrics.items():

        print(f"{name}: {value}")

    # Classification report

    report = classification_report(
        y_true,
        y_pred,
        target_names=[
            "Real",
            "AI-generated"
        ],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        METRICS_DIR / "classification_report.csv"
    )

    # Confusion matrix

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"]
    ).to_csv(
        METRICS_DIR / "confusion_matrix.csv"
    )

    # Predictions

    predictions_df = test_df.reset_index(drop=True).copy()

    predictions_df["y_true"] = y_true

    predictions_df["y_pred"] = y_pred

    predictions_df["probability_ai"] = y_score

    predictions_df.to_csv(
        METRICS_DIR / "test_predictions.csv",
        index=False
    )

    # Generator-wise evaluation

    generator_results = []

    for generator, group in predictions_df.groupby("generator"):

        group_y = group["y_true"].to_numpy()

        group_pred = group["y_pred"].to_numpy()

        result = {

            "generator": generator,

            "samples": len(group),

            "accuracy": accuracy_score(
                group_y,
                group_pred
            ),

            "macro_f1": f1_score(
                group_y,
                group_pred,
                average="macro",
                zero_division=0
            ),

            "recall_ai": (
                recall_score(
                    group_y,
                    group_pred,
                    pos_label=1,
                    zero_division=0
                )
                if np.any(group_y == 1)
                else np.nan
            ),

            "recall_real": (
                recall_score(
                    group_y,
                    group_pred,
                    pos_label=0,
                    zero_division=0
                )
                if np.any(group_y == 0)
                else np.nan
            )

        }

        generator_results.append(result)

    pd.DataFrame(generator_results).to_csv(
        METRICS_DIR / "generator_wise_test_metrics.csv",
        index=False
    )

    with open(
        METRICS_DIR / "test_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics, cm


# ============================================================
# 12. TRAINING HISTORY PLOTS
# ============================================================

def save_training_plots(history):

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        METRICS_DIR / "training_history.csv",
        index=False
    )

    # Loss plot

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Custom CNN Training and Validation Loss")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "training_validation_loss.png",
        dpi=300
    )

    plt.close()

    # Accuracy plot

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.title("Custom CNN Training and Validation Accuracy")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "training_validation_accuracy.png",
        dpi=300
    )

    plt.close()

    # Macro F1 plot

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_macro_f1"],
        label="Training Macro F1"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        label="Validation Macro F1"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Macro F1")

    plt.title("Custom CNN Macro F1")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "training_validation_macro_f1.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 13. MAIN TRAINING PIPELINE
# ============================================================

def main():

    set_seed()

    print("=" * 65)

    print("CUSTOM CNN TRAINING")

    print("=" * 65)

    print("\nProject root:", PROJECT_ROOT)

    print("Device:", DEVICE)

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("Maximum epochs:", NUM_EPOCHS)

    # Load metadata

    train_df, val_df, test_df = load_metadata()

    # Validate image paths before training

    print("\nChecking image paths...")

    for dataframe in [train_df, val_df, test_df]:

        for image_path in dataframe["image_path"]:

            resolve_image_path(image_path)

    print("All image paths verified.")

    # Create datasets

    train_dataset = AIImageDataset(
        train_df,
        transform=image_transform
    )

    val_dataset = AIImageDataset(
        val_df,
        transform=image_transform
    )

    test_dataset = AIImageDataset(
        test_df,
        transform=image_transform
    )

    # Create data loaders

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # Initialize model

    model = CustomCNN().to(DEVICE)

    print("\nModel architecture:")

    print(model)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nTotal parameters:", total_parameters)

    # Class-weighted loss

    class_weights = calculate_class_weights(train_df)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimizer

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Learning-rate scheduler

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_val_macro_f1 = -1.0

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    best_model_path = (
        MODEL_DIR / "custom_cnn_best.pth"
    )

    start_time = time.time()

    # Training loop

    for epoch in range(1, NUM_EPOCHS + 1):

        print("\n" + "=" * 65)

        print(f"EPOCH {epoch}/{NUM_EPOCHS}")

        print("=" * 65)

        train_loss, train_accuracy, train_macro_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_results = evaluate_model(
            model,
            val_loader,
            criterion
        )

        scheduler.step(
            val_results["macro_f1"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.7f}")

        print(f"Train Loss: {train_loss:.4f}")

        print(f"Train Accuracy: {train_accuracy:.4f}")

        print(f"Train Macro F1: {train_macro_f1:.4f}")

        print(f"Validation Loss: {val_results['loss']:.4f}")

        print(f"Validation Accuracy: {val_results['accuracy']:.4f}")

        print(f"Validation Macro F1: {val_results['macro_f1']:.4f}")

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "train_macro_f1": train_macro_f1,

            "val_loss": val_results["loss"],

            "val_accuracy": val_results["accuracy"],

            "val_macro_f1": val_results["macro_f1"],

            "learning_rate": current_lr

        })

        # Save best model using validation macro F1

        if val_results["macro_f1"] > best_val_macro_f1:

            best_val_macro_f1 = val_results["macro_f1"]

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                best_model_path
            )

            print("\nBest model checkpoint saved.")

        else:

            epochs_without_improvement += 1

        # Early stopping

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # Save training history

    save_training_plots(history)

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 65)

    print("TRAINING COMPLETED")

    print("=" * 65)

    print(f"Best epoch: {best_epoch}")

    print(f"Best validation macro F1: {best_val_macro_f1:.4f}")

    print(f"Training time: {elapsed_time / 60:.2f} minutes")

    # Load best validation checkpoint

    model.load_state_dict(
        torch.load(
            best_model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    # Final test evaluation only once

    test_metrics, cm = evaluate_test_set(
        model,
        test_loader,
        test_df
    )

    print("\nConfusion matrix:")

    print(cm)

    print("\nResults saved to:")

    print(RESULT_DIR)

    print("\nCUSTOM CNN PIPELINE COMPLETED")


if __name__ == "__main__":

    main()
