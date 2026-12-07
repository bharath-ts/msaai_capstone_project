
from pathlib import Path
import copy
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "resnet18"

MODEL_DIR = RESULT_DIR / "models"
METRICS_DIR = RESULT_DIR / "metrics"
PLOTS_DIR = RESULT_DIR / "plots"

for folder in [MODEL_DIR, METRICS_DIR, PLOTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 128
BATCH_SIZE = 16

FROZEN_EPOCHS = 4
FINETUNE_EPOCHS = 6

HEAD_LEARNING_RATE = 0.001
FINETUNE_LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001

NUM_CLASSES = 2
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("\n" + "=" * 65)
print("RESNET-18 TRANSFER LEARNING")
print("=" * 65)

print("Project root:", PROJECT_ROOT)
print("Device:", DEVICE)


# ============================================================
# 2. LOAD DATASET METADATA
# ============================================================

print("\nLoading dataset metadata...")

metadata = pd.read_csv(METADATA_PATH)

required_columns = [
    "image_id",
    "image_path",
    "label",
    "split",
    "generator",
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

if metadata["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs detected.")

metadata["label"] = metadata["label"].astype(int)

if not set(metadata["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected class labels detected.")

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

if min(len(train_df), len(val_df), len(test_df)) == 0:
    raise ValueError(
        "One or more dataset splits are empty. "
        "Inspect the split column."
    )

print("\nDataset split counts:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nTraining class distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation class distribution:")
print(val_df["label"].value_counts().sort_index())

print("\nTest class distribution:")
print(test_df["label"].value_counts().sort_index())


# ============================================================
# 3. IMAGE PATH RESOLUTION
# ============================================================

def resolve_image_path(value):

    path = Path(str(value))

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Image does not exist: {path}"
        )

    return path


# ============================================================
# 4. IMAGE TRANSFORMATIONS
# ============================================================

# ImageNet normalization is required for pretrained ResNet-18.
# This intentionally differs from the Custom CNN normalization.

train_transform = transforms.Compose([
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
# 5. PYTORCH DATASET
# ============================================================

class ImageClassificationDataset(Dataset):

    def __init__(self, dataframe, transform):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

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

        image = self.transform(image)

        label = int(self.labels[index])

        return image, label


train_dataset = ImageClassificationDataset(
    train_df,
    train_transform
)

val_dataset = ImageClassificationDataset(
    val_df,
    eval_transform
)

test_dataset = ImageClassificationDataset(
    test_df,
    eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# ============================================================
# 6. CALCULATE CLASS WEIGHTS
# ============================================================

class_counts = np.bincount(
    train_df["label"].values,
    minlength=NUM_CLASSES
)

if np.any(class_counts == 0):
    raise ValueError(
        "A training class has zero samples."
    )

class_weights = (
    len(train_df) /
    (NUM_CLASSES * class_counts)
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nTraining class weights:")
print("Real (0):", class_weights[0])
print("AI-generated (1):", class_weights[1])


# ============================================================
# 7. LOAD PRETRAINED RESNET-18
# ============================================================

print("\nLoading ImageNet-pretrained ResNet-18...")

weights = ResNet18_Weights.DEFAULT

model = resnet18(weights=weights)

# Replace original 1000-class ImageNet classifier.
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("ResNet-18 loaded.")
print("Total parameters:", total_parameters)


# ============================================================
# 8. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)


# ============================================================
# 9. TRAINING AND EVALUATION FUNCTIONS
# ============================================================

def calculate_metrics(y_true, y_pred, probabilities):

    return {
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


def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[:, 1]

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        running_loss += loss.item() * images.size(0)

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.detach().cpu().numpy()
        )

    average_loss = running_loss / len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_predictions,
        all_probabilities
    )

    return (
        average_loss,
        metrics,
        np.asarray(all_labels),
        np.asarray(all_predictions),
        np.asarray(all_probabilities)
    )


# ============================================================
# 10. TWO-STAGE TRAINING
# ============================================================

# Initially freeze the entire pretrained backbone.
for parameter in model.parameters():
    parameter.requires_grad = False

for parameter in model.fc.parameters():
    parameter.requires_grad = True

best_macro_f1 = -1.0
best_epoch = None
best_state_dict = None

history = []
global_epoch = 0

start_time = time.time()


def train_phase(
    phase_name,
    epochs,
    optimizer,
    trainable_description
):

    global global_epoch
    global best_macro_f1
    global best_epoch
    global best_state_dict

    print("\n" + "=" * 65)
    print(phase_name)
    print("=" * 65)

    print("Trainable parameters:", trainable_description)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    for phase_epoch in range(1, epochs + 1):

        global_epoch += 1

        epoch_start = time.time()

        train_loss, train_metrics, _, _, _ = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss, val_metrics, _, _, _ = run_epoch(
            model,
            val_loader
        )

        scheduler.step(
            val_metrics["macro_f1"]
        )

        elapsed = time.time() - epoch_start

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {global_epoch} "
            f"({phase_name})"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"AI Recall: {val_metrics['recall_ai']:.4f} | "
            f"Real Recall: {val_metrics['recall_real']:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.7f} | "
            f"Time: {elapsed:.1f} seconds"
        )

        history.append({
            "epoch": global_epoch,
            "phase": phase_name,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": val_loss,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "validation_ai_recall": val_metrics["recall_ai"],
            "validation_real_recall": val_metrics["recall_real"],
            "learning_rate": current_lr,
        })

        # Select checkpoint using validation macro F1 only.
        if val_metrics["macro_f1"] > best_macro_f1:

            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = global_epoch

            best_state_dict = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "model_state_dict": best_state_dict,
                    "best_epoch": best_epoch,
                    "best_validation_macro_f1": best_macro_f1,
                    "image_size": IMAGE_SIZE,
                    "class_weights": class_weights.tolist(),
                },
                MODEL_DIR / "resnet18_best.pth"
            )

            print(
                "Best checkpoint updated. "
                f"Validation Macro F1: {best_macro_f1:.4f}"
            )


# Stage 1: Train classifier only.
optimizer_head = torch.optim.AdamW(
    model.fc.parameters(),
    lr=HEAD_LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

train_phase(
    phase_name="STAGE 1: FROZEN BACKBONE",
    epochs=FROZEN_EPOCHS,
    optimizer=optimizer_head,
    trainable_description="Classification head only"
)


# Stage 2: Unfreeze layer4 and classification head.
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer_finetune = torch.optim.AdamW(
    [
        {
            "params": model.layer4.parameters(),
            "lr": FINETUNE_LEARNING_RATE
        },
        {
            "params": model.fc.parameters(),
            "lr": FINETUNE_LEARNING_RATE
        },
    ],
    weight_decay=WEIGHT_DECAY
)

train_phase(
    phase_name="STAGE 2: FINE-TUNING LAYER4",
    epochs=FINETUNE_EPOCHS,
    optimizer=optimizer_finetune,
    trainable_description="ResNet layer4 + classification head"
)


# ============================================================
# 11. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    METRICS_DIR / "training_history.csv",
    index=False
)

if best_state_dict is None:
    raise RuntimeError("No valid model checkpoint was saved.")

model.load_state_dict(best_state_dict)
model.eval()

print("\nBest epoch:", best_epoch)
print("Best validation macro F1:", best_macro_f1)


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

print("\nEvaluating best checkpoint on test set...")

test_loss, test_metrics, y_true, y_pred, probabilities = run_epoch(
    model,
    test_loader
)

print("\n" + "=" * 65)
print("FINAL RESNET-18 TEST RESULTS")
print("=" * 65)

print("Test Loss:", round(test_loss, 4))

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.6f}")

print("\nClassification report:")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Real", "AI-generated"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    METRICS_DIR / "classification_report.csv"
)

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        zero_division=0
    )
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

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

fig, ax = plt.subplots(figsize=(6, 5))

image = ax.imshow(cm)

ax.set_title("ResNet-18 Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_xticklabels(["Real", "AI-generated"])

ax.set_yticks([0, 1])
ax.set_yticklabels(["Real", "AI-generated"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

fig.colorbar(image, ax=ax)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "confusion_matrix.png",
    dpi=160
)

plt.close(fig)


# ============================================================
# 14. SAVE TEST PREDICTIONS
# ============================================================

predictions_df = test_df.reset_index(
    drop=True
).copy()

predictions_df["y_true"] = y_true
predictions_df["y_pred"] = y_pred
predictions_df["probability_ai"] = probabilities

predictions_df.to_csv(
    METRICS_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 15. GENERATOR-WISE TEST EVALUATION
# ============================================================

generator_results = []

for generator in sorted(
    predictions_df["generator"].unique()
):

    subset = predictions_df[
        predictions_df["generator"] == generator
    ]

    subset_true = subset["y_true"].values
    subset_pred = subset["y_pred"].values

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
    METRICS_DIR / "generator_wise_test_metrics.csv",
    index=False
)

print("\nGenerator-wise results:")
print(generator_df.to_string(index=False))


# ============================================================
# 16. SAVE FINAL METRICS
# ============================================================

final_results = {
    "model": "ResNet-18",
    "pretrained_weights": "ImageNet",
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "frozen_epochs": FROZEN_EPOCHS,
    "finetune_epochs": FINETUNE_EPOCHS,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_macro_f1,
    "training_samples": len(train_df),
    "validation_samples": len(val_df),
    "test_samples": len(test_df),
    "training_time_minutes": (
        time.time() - start_time
    ) / 60,
    "class_weights": class_weights.tolist(),
    **test_metrics,
}

with open(
    METRICS_DIR / "test_metrics.json",
    "w"
) as file:

    json.dump(
        final_results,
        file,
        indent=4
    )


# ============================================================
# 17. TRAINING CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    history_df["epoch"],
    history_df["train_loss"],
    marker="o",
    label="Training Loss"
)

ax.plot(
    history_df["epoch"],
    history_df["validation_loss"],
    marker="o",
    label="Validation Loss"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("ResNet-18 Training and Validation Loss")
ax.legend()
ax.grid(True)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "training_validation_loss.png",
    dpi=160
)

plt.close(fig)


fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    history_df["epoch"],
    history_df["validation_macro_f1"],
    marker="o",
    label="Validation Macro F1"
)

ax.plot(
    history_df["epoch"],
    history_df["train_macro_f1"],
    marker="o",
    label="Training Macro F1"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Macro F1")
ax.set_title("ResNet-18 Macro F1")
ax.legend()
ax.grid(True)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "training_validation_macro_f1.png",
    dpi=160
)

plt.close(fig)


# ============================================================
# 18. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("RESNET-18 TRAINING COMPLETED")
print("=" * 65)

print("Best epoch:", best_epoch)
print("Best validation macro F1:", best_macro_f1)

print("Test accuracy:", test_metrics["accuracy"])
print("Test macro F1:", test_metrics["macro_f1"])
print("Test ROC-AUC:", test_metrics["roc_auc"])

print("\nResults directory:")
print(RESULT_DIR)
