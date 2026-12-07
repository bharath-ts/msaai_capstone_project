
"""
Leave-One-Generator-Out (LOGO) evaluation for ResNet-18.

For each fold:
  * Train/validation: real images + AI images from the five included generators.
  * Test: real test images + AI images from the single held-out generator.
  * The held-out generator is excluded from training and validation.
  * The official test split is used only for final fold evaluation.

Run from the project root:
  python .\sourcecode\models\resnet18\train_resnet18_logo.py

The script saves each fold independently and skips folds whose final
metrics.json already exists, allowing completed folds to be retained.
"""

from pathlib import Path
import copy
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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

OUTPUT_ROOT = PROJECT_ROOT / "results" / "resnet18_logo"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 128
BATCH_SIZE = 16

FROZEN_EPOCHS = 4
FINETUNE_EPOCHS = 6

HEAD_LEARNING_RATE = 0.001
FINETUNE_LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

NUM_CLASSES = 2
SEED = 42
AI_THRESHOLD = 0.5

GENERATORS = [
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]
REAL_GENERATOR = "real"

# Set to one generator name to run only that fold for a pilot.
# Set to None to run all six folds.
ONLY_GENERATOR = None

# If True, skip a fold if its final metrics.json already exists.
SKIP_COMPLETED_FOLDS = True

NUM_WORKERS = 0

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Use deterministic operations where available.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. LOAD AND VALIDATE METADATA
# ============================================================

def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)

    required_columns = [
        "image_id", "image_path", "label", "split", "generator"
    ]
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Metadata is missing columns: {missing}")

    if df["image_id"].isna().any():
        raise ValueError("Metadata contains missing image_id values.")
    if df["image_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate image_id values.")
    if df["image_path"].isna().any():
        raise ValueError("Metadata contains missing image_path values.")
    if df["generator"].isna().any():
        raise ValueError("Metadata contains missing generator values.")

    df["label"] = df["label"].astype(int)
    df["split"] = df["split"].astype(str).str.lower()
    df["generator"] = df["generator"].astype(str).str.lower()

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be encoded as 0=Real and 1=AI-generated.")

    # Check metadata semantics.
    invalid_real = df[
        (df["generator"] == REAL_GENERATOR) & (df["label"] != 0)
    ]
    invalid_ai = df[
        (df["generator"].isin(GENERATORS)) & (df["label"] != 1)
    ]
    unknown_generators = set(df["generator"].unique()) - set(
        [REAL_GENERATOR] + GENERATORS
    )

    if len(invalid_real) or len(invalid_ai):
        raise ValueError("Generator names and labels are inconsistent.")
    if unknown_generators:
        raise ValueError(
            f"Unexpected generator names in metadata: {sorted(unknown_generators)}"
        )

    split_aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }
    df["split"] = df["split"].map(split_aliases).fillna(df["split"])

    for split_name in ("train", "validation", "test"):
        subset = df[df["split"] == split_name]
        if subset.empty:
            raise ValueError(f"No records found for split '{split_name}'.")

        present = set(subset["generator"].unique())
        expected = set([REAL_GENERATOR] + GENERATORS)
        if present != expected:
            raise ValueError(
                f"Split '{split_name}' has unexpected generator coverage. "
                f"Expected {sorted(expected)}, found {sorted(present)}"
            )

    # Check that each generator has the expected binary class.
    if not (df.loc[df.generator == REAL_GENERATOR, "label"] == 0).all():
        raise ValueError("Real generator records must have label 0.")
    if not (df.loc[df.generator.isin(GENERATORS), "label"] == 1).all():
        raise ValueError("AI generator records must have label 1.")

    print("\nMetadata loaded:", METADATA_PATH)
    print("\nCounts by split and generator:")
    print(pd.crosstab(df["split"], df["generator"]))

    return df


# ============================================================
# 4. IMAGE PATH RESOLUTION
# ============================================================

def resolve_image_path(value):
    path = Path(str(value))

    candidates = [path] if path.is_absolute() else [
        PROJECT_ROOT / path,
        DATA_DIR / path,
        DATA_DIR / "images" / path,
        DATA_DIR / "images" / path.name,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise FileNotFoundError(f"Image does not exist: {value}")


# ============================================================
# 5. TRANSFORMS AND DATASET
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


class ImageClassificationDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True).copy()
        self.paths = [
            resolve_image_path(p) for p in self.df["image_path"]
        ]
        self.labels = self.df["label"].to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as opened:
            image = opened.convert("RGB")
            tensor = image_transform(image)

        return tensor, int(self.labels[index])


def create_loader(dataframe, shuffle, seed):
    dataset = ImageClassificationDataset(dataframe)
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator if shuffle else None,
    )


# ============================================================
# 6. FOLD CREATION AND LEAKAGE CHECKS
# ============================================================

def create_fold_data(metadata, held_out_generator):
    train_all = metadata[metadata["split"] == "train"].copy()
    val_all = metadata[metadata["split"] == "validation"].copy()
    test_all = metadata[metadata["split"] == "test"].copy()

    # Train and validation use real + the five non-held-out AI generators.
    included_generators = [
        g for g in GENERATORS if g != held_out_generator
    ]
    allowed_train_val = [REAL_GENERATOR] + included_generators

    train_df = train_all[
        train_all["generator"].isin(allowed_train_val)
    ].copy()

    val_df = val_all[
        val_all["generator"].isin(allowed_train_val)
    ].copy()

    # Test contains real images plus only the held-out AI generator.
    test_df = test_all[
        (test_all["generator"] == REAL_GENERATOR)
        | (test_all["generator"] == held_out_generator)
    ].copy()

    # Deterministic order for saved predictions.
    train_df = train_df.sort_values("image_id").reset_index(drop=True)
    val_df = val_df.sort_values("image_id").reset_index(drop=True)
    test_df = test_df.sort_values("image_id").reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"Empty dataset encountered for fold {held_out_generator}.")

    if held_out_generator in set(train_df["generator"]):
        raise RuntimeError("Leakage: held-out generator found in training.")
    if held_out_generator in set(val_df["generator"]):
        raise RuntimeError("Leakage: held-out generator found in validation.")

    expected_test_generators = {REAL_GENERATOR, held_out_generator}
    if set(test_df["generator"]) != expected_test_generators:
        raise RuntimeError(
            f"Test fold must contain only {expected_test_generators}; "
            f"found {set(test_df['generator'])}"
        )

    # Ensure all real test images and all held-out-generator test images
    # are present, without mixing other AI generators into the test fold.
    if not set(test_df["label"].unique()) == {0, 1}:
        raise ValueError("Each test fold must contain both real and AI labels.")

    # Ensure the same image does not occur in more than one split.
    id_sets = [
        set(train_df["image_id"]),
        set(val_df["image_id"]),
        set(test_df["image_id"]),
    ]
    if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
        raise RuntimeError("Image ID overlap detected between fold splits.")

    return train_df, val_df, test_df, included_generators


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, probabilities):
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
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
    }


# ============================================================
# 8. MODEL AND EPOCH FUNCTIONS
# ============================================================

def create_model():
    # Uses the same ImageNet-pretrained ResNet-18 approach as the
    # supplied train_resnet18.py script.
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    running_loss = 0.0
    labels_all = []
    predictions_all = []
    probabilities_all = []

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

        probabilities = torch.softmax(outputs, dim=1)[:, 1]
        predictions = torch.argmax(outputs, dim=1)

        running_loss += loss.item() * images.size(0)
        labels_all.extend(labels.detach().cpu().numpy())
        predictions_all.extend(predictions.detach().cpu().numpy())
        probabilities_all.extend(probabilities.detach().cpu().numpy())

    average_loss = running_loss / len(loader.dataset)

    y_true = np.asarray(labels_all, dtype=int)
    y_pred = np.asarray(predictions_all, dtype=int)
    y_prob = np.asarray(probabilities_all, dtype=float)

    metrics = calculate_metrics(y_true, y_pred, y_prob)

    return average_loss, metrics, y_true, y_pred, y_prob


# ============================================================
# 9. TRAINING PHASE
# ============================================================

def train_phase(
    fold_name,
    phase_name,
    epochs,
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    fold_output,
    history,
    best_state,
):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    for epoch_in_phase in range(1, epochs + 1):
        epoch_number = len(history) + 1
        start = time.time()

        train_loss, train_metrics, _, _, _ = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_metrics, _, _, _ = run_epoch(
            model, val_loader, criterion
        )

        scheduler.step(val_metrics["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start

        print(
            f"\n{fold_name} | Epoch {epoch_number} | {phase_name}"
        )
        print(
            f"Train loss={train_loss:.4f}, "
            f"macro-F1={train_metrics['macro_f1']:.4f}"
        )
        print(
            f"Val loss={val_loss:.4f}, "
            f"macro-F1={val_metrics['macro_f1']:.4f}, "
            f"AI recall={val_metrics['recall_ai']:.4f}, "
            f"Real recall={val_metrics['recall_real']:.4f}"
        )
        print(f"LR={current_lr:.7f} | elapsed={elapsed:.1f}s")

        history.append({
            "epoch": epoch_number,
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
            "epoch_seconds": elapsed,
        })

        # Select best checkpoint by validation macro-F1 only.
        if val_metrics["macro_f1"] > best_state["best_macro_f1"]:
            best_state["best_macro_f1"] = val_metrics["macro_f1"]
            best_state["best_epoch"] = epoch_number
            best_state["state_dict"] = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "model_state_dict": best_state["state_dict"],
                    "best_epoch": best_state["best_epoch"],
                    "best_validation_macro_f1": best_state["best_macro_f1"],
                    "held_out_generator": fold_name,
                    "image_size": IMAGE_SIZE,
                    "class_weights": best_state["class_weights"],
                    "seed": SEED,
                },
                fold_output / "model_best.pth",
            )
            print("Best fold checkpoint saved.")


# ============================================================
# 10. PLOTS AND TEST OUTPUTS
# ============================================================

def save_training_plots(history_df, fold_output, fold_name):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train")
    ax.plot(history_df["epoch"], history_df["validation_loss"], marker="o", label="Validation")
    ax.set_title(f"ResNet-18 LOGO Loss - Held out: {fold_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fold_output / "training_loss.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history_df["epoch"], history_df["train_macro_f1"], marker="o", label="Train")
    ax.plot(history_df["epoch"], history_df["validation_macro_f1"], marker="o", label="Validation")
    ax.set_title(f"ResNet-18 LOGO Macro F1 - Held out: {fold_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fold_output / "training_macro_f1.png", dpi=160)
    plt.close(fig)


def evaluate_and_save_fold(
    model, test_loader, test_df, criterion, fold_output, held_out_generator
):
    test_loss, metrics, y_true, y_pred, y_prob = run_epoch(
        model, test_loader, criterion
    )

    predictions = test_df.reset_index(drop=True).copy()
    predictions["y_true"] = y_true
    predictions["y_pred"] = y_pred
    predictions["probability_ai"] = y_prob
    predictions.to_csv(fold_output / "test_predictions.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["Actual_Real", "Actual_AI"],
        columns=["Predicted_Real", "Predicted_AI"],
    ).to_csv(fold_output / "confusion_matrix.csv")

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        fold_output / "classification_report.csv"
    )

    metrics_record = {
        "held_out_generator": held_out_generator,
        "test_samples": int(len(test_df)),
        "real_test_samples": int((test_df["label"] == 0).sum()),
        "held_out_ai_test_samples": int((test_df["label"] == 1).sum()),
        "test_loss": float(test_loss),
        "threshold": AI_THRESHOLD,
        **metrics,
    }

    with open(fold_output / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_record, file, indent=4)

    print("\n" + "-" * 65)
    print(f"HELD-OUT GENERATOR TEST RESULTS: {held_out_generator}")
    print("-" * 65)
    for key, value in metrics_record.items():
        print(f"{key}: {value}")

    return metrics_record


# ============================================================
# 11. RUN ONE LOGO FOLD
# ============================================================

def run_fold(metadata, held_out_generator):
    fold_name = held_out_generator
    fold_output = OUTPUT_ROOT / f"held_out_{fold_name}"
    fold_output.mkdir(parents=True, exist_ok=True)

    metrics_path = fold_output / "metrics.json"
    if SKIP_COMPLETED_FOLDS and metrics_path.exists():
        print(f"\nSkipping completed fold: {fold_name}")
        with open(metrics_path, "r", encoding="utf-8") as file:
            return json.load(file)

    print("\n" + "=" * 75)
    print(f"LEAVE-ONE-GENERATOR-OUT FOLD: {fold_name}")
    print("=" * 75)

    # Reset seeds so each fold starts from a reproducible initialization
    # and uses a reproducible shuffled training order.
    set_seed(SEED)

    train_df, val_df, test_df, included_generators = create_fold_data(
        metadata, held_out_generator
    )

    print("\nIncluded training generators:", included_generators)
    print("Held-out generator:", held_out_generator)
    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Test samples:", len(test_df))

    print("\nTraining distribution:")
    print(pd.crosstab(train_df["generator"], train_df["label"]))
    print("\nValidation distribution:")
    print(pd.crosstab(val_df["generator"], val_df["label"]))
    print("\nTest distribution:")
    print(pd.crosstab(test_df["generator"], test_df["label"]))

    # Save exact fold membership to support reproducibility/audit.
    train_df[["image_id", "generator", "label", "split"]].to_csv(
        fold_output / "train_membership.csv", index=False
    )
    val_df[["image_id", "generator", "label", "split"]].to_csv(
        fold_output / "validation_membership.csv", index=False
    )
    test_df[["image_id", "generator", "label", "split"]].to_csv(
        fold_output / "test_membership.csv", index=False
    )

    train_loader = create_loader(train_df, shuffle=True, seed=SEED)
    val_loader = create_loader(val_df, shuffle=False, seed=SEED)
    test_loader = create_loader(test_df, shuffle=False, seed=SEED)

    # Compute class weights from this fold's training data only.
    class_counts = np.bincount(
        train_df["label"].to_numpy(dtype=int),
        minlength=NUM_CLASSES,
    )
    if np.any(class_counts == 0):
        raise ValueError(f"Missing class in training fold {fold_name}.")

    class_weights = len(train_df) / (NUM_CLASSES * class_counts)
    class_weights_tensor = torch.tensor(
        class_weights, dtype=torch.float32, device=DEVICE
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    print("\nFold training class weights:")
    print("Real (0):", float(class_weights[0]))
    print("AI-generated (1):", float(class_weights[1]))

    print("\nLoading ImageNet-pretrained ResNet-18...")
    model = create_model()

    history = []
    best_state = {
        "best_macro_f1": -1.0,
        "best_epoch": None,
        "state_dict": None,
        "class_weights": class_weights.tolist(),
    }

    fold_start = time.time()

    # Stage 1: freeze full backbone; train classification head.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer_head = torch.optim.AdamW(
        model.fc.parameters(),
        lr=HEAD_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_phase(
        fold_name=fold_name,
        phase_name="STAGE 1: FROZEN BACKBONE",
        epochs=FROZEN_EPOCHS,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer_head,
        fold_output=fold_output,
        history=history,
        best_state=best_state,
    )

    # Stage 2: unfreeze layer4 and classification head.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer_finetune = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": FINETUNE_LEARNING_RATE},
            {"params": model.fc.parameters(), "lr": FINETUNE_LEARNING_RATE},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    train_phase(
        fold_name=fold_name,
        phase_name="STAGE 2: FINE-TUNING LAYER4",
        epochs=FINETUNE_EPOCHS,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer_finetune,
        fold_output=fold_output,
        history=history,
        best_state=best_state,
    )

    if best_state["state_dict"] is None:
        raise RuntimeError(f"No best checkpoint produced for {fold_name}.")

    history_df = pd.DataFrame(history)
    history_df.to_csv(fold_output / "training_history.csv", index=False)
    save_training_plots(history_df, fold_output, fold_name)

    # Reload best validation-selected checkpoint before touching test data.
    model.load_state_dict(best_state["state_dict"])
    model.eval()

    elapsed_minutes = (time.time() - fold_start) / 60.0

    fold_metrics = evaluate_and_save_fold(
        model=model,
        test_loader=test_loader,
        test_df=test_df,
        criterion=criterion,
        fold_output=fold_output,
        held_out_generator=held_out_generator,
    )

    fold_metrics["best_epoch"] = int(best_state["best_epoch"])
    fold_metrics["best_validation_macro_f1"] = float(
        best_state["best_macro_f1"]
    )
    fold_metrics["training_time_minutes"] = float(elapsed_minutes)
    fold_metrics["training_samples"] = int(len(train_df))
    fold_metrics["validation_samples"] = int(len(val_df))
    fold_metrics["included_generators"] = included_generators

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(fold_metrics, file, indent=4)

    # Update checkpoint with complete fold metadata.
    checkpoint_path = fold_output / "model_best.pth"
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    checkpoint["training_samples"] = int(len(train_df))
    checkpoint["validation_samples"] = int(len(val_df))
    checkpoint["training_time_minutes"] = float(elapsed_minutes)
    torch.save(checkpoint, checkpoint_path)

    return fold_metrics


# ============================================================
# 12. MAIN
# ============================================================

def main():
    print("\n" + "=" * 75)
    print("RESNET-18 LEAVE-ONE-GENERATOR-OUT EVALUATION")
    print("=" * 75)
    print("Project root:", PROJECT_ROOT)
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Training epochs:", FROZEN_EPOCHS + FINETUNE_EPOCHS)
    print("AI threshold:", AI_THRESHOLD)
    print("Output:", OUTPUT_ROOT)

    metadata = load_metadata()

    selected_generators = (
        [ONLY_GENERATOR] if ONLY_GENERATOR is not None else GENERATORS
    )

    invalid = [g for g in selected_generators if g not in GENERATORS]
    if invalid:
        raise ValueError(
            f"Invalid ONLY_GENERATOR value(s): {invalid}. "
            f"Choose from {GENERATORS} or set it to None."
        )

    all_fold_metrics = []

    for index, generator in enumerate(selected_generators, start=1):
        print(f"\nStarting fold {index}/{len(selected_generators)}")
        metrics = run_fold(metadata, generator)
        all_fold_metrics.append(metrics)

        # Save an interim summary after every fold.
        summary_df = pd.DataFrame(all_fold_metrics)
        summary_df.to_csv(
            OUTPUT_ROOT / "logo_fold_summary.csv",
            index=False,
        )

    summary_df = pd.DataFrame(all_fold_metrics)
    summary_df.to_csv(OUTPUT_ROOT / "logo_fold_summary.csv", index=False)

    metric_columns = [
        "accuracy",
        "precision_ai",
        "recall_ai",
        "recall_real",
        "f1_ai",
        "macro_f1",
        "roc_auc",
        "average_precision",
    ]

    aggregate = {
        "evaluation": "ResNet-18 leave-one-generator-out",
        "completed_folds_in_this_run": len(summary_df),
        "metric_mean_across_folds": {
            metric: float(summary_df[metric].mean())
            for metric in metric_columns
        },
        "metric_std_across_folds": {
            metric: float(summary_df[metric].std(ddof=1))
            if len(summary_df) > 1 else 0.0
            for metric in metric_columns
        },
        "note": (
            "Each fold tests real images plus one held-out AI generator. "
            "Fold metrics are averaged equally across held-out generators."
        ),
    }

    with open(
        OUTPUT_ROOT / "logo_aggregate_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(aggregate, file, indent=4)

    print("\n" + "=" * 75)
    print("RESNET-18 LOGO EVALUATION FINISHED")
    print("=" * 75)
    print(
        summary_df[
            [
                "held_out_generator",
                "test_samples",
                "accuracy",
                "macro_f1",
                "recall_ai",
                "recall_real",
                "roc_auc",
                "best_epoch",
                "training_time_minutes",
            ]
        ].to_string(index=False)
    )
    print("\nMean metrics across completed folds:")
    for metric, value in aggregate["metric_mean_across_folds"].items():
        print(f"{metric}: {value:.4f}")

    print("\nResults directory:")
    print(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
