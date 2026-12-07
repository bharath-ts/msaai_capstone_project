
from pathlib import Path
import random
import json

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "custom_cnn"

MODEL_PATH = (
    RESULT_DIR / "models" / "custom_cnn_best.pth"
)

PREDICTIONS_PATH = (
    RESULT_DIR / "metrics" / "test_predictions.csv"
)

GRADCAM_DIR = RESULT_DIR / "gradcam"

ORIGINAL_DIR = GRADCAM_DIR / "original_images"

HEATMAP_DIR = GRADCAM_DIR / "heatmaps"

OVERLAY_DIR = GRADCAM_DIR / "overlays"

COMPARISON_DIR = GRADCAM_DIR / "comparisons"

for directory in [
    ORIGINAL_DIR,
    HEATMAP_DIR,
    OVERLAY_DIR,
    COMPARISON_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


IMAGE_SIZE = (128, 128)

NUM_CLASSES = 2

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)

np.random.seed(RANDOM_SEED)

torch.manual_seed(RANDOM_SEED)


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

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
# 4. CUSTOM CNN ARCHITECTURE
# Reuse the architecture from train_custom_cnn.py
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
# 5. IMAGE PATH RESOLUTION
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
# 6. LOAD MODEL
# ============================================================

def load_model():

    print("\nLoading trained Custom CNN...")

    model = CustomCNN().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    print("Checkpoint loaded successfully.")

    print("Device:", DEVICE)

    return model


# ============================================================
# 7. LOAD TEST PREDICTIONS
# ============================================================

def load_test_predictions():

    print("\nLoading test predictions...")

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    required_prediction_columns = [
        "image_id",
        "y_true",
        "y_pred",
        "probability_ai"
    ]

    required_metadata_columns = [
        "image_id",
        "image_path",
        "label",
        "generator"
    ]

    for column in required_prediction_columns:

        if column not in predictions.columns:

            raise ValueError(
                f"Missing prediction column: {column}"
            )

    for column in required_metadata_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Missing metadata column: {column}"
            )

    test_metadata = metadata[
        metadata["split"] == "test"
    ].copy()

    # Join using image_id, not row position.

    df = predictions.merge(
        test_metadata[
            required_metadata_columns
        ],
        on="image_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_metadata")
    )

    if df["image_path"].isnull().any():

        raise ValueError(
            "Some test predictions could not be matched "
            "to image metadata."
        )

    if len(df) != 1498:

        raise ValueError(
            f"Expected 1498 test samples, found {len(df)}."
        )

    if not np.array_equal(
        df["y_true"].to_numpy(),
        df["label"].to_numpy()
    ):

        raise ValueError(
            "Prediction labels do not match metadata labels."
        )

    print("Test predictions:", len(df))

    return df


# ============================================================
# 8. SELECT 20 REPRESENTATIVE IMAGES
# ============================================================

def select_samples(df):

    print("\nSelecting Grad-CAM samples...")

    selected_groups = []

    # Group 1: Correctly classified real images.
    #
    # Select high-confidence real predictions.

    real_correct = df[
        (df["y_true"] == 0) &
        (df["y_pred"] == 0)
    ].copy()

    real_correct = real_correct.sort_values(
        "probability_ai",
        ascending=True
    ).head(5)

    real_correct["selection_group"] = (
        "real_correct"
    )

    selected_groups.append(real_correct)

    # Group 2: Correctly classified AI images.
    #
    # Select high-confidence AI predictions.

    ai_correct = df[
        (df["y_true"] == 1) &
        (df["y_pred"] == 1)
    ].copy()

    ai_correct = ai_correct.sort_values(
        "probability_ai",
        ascending=False
    ).head(5)

    ai_correct["selection_group"] = (
        "ai_correct"
    )

    selected_groups.append(ai_correct)

    # Group 3: SD 1.5 misclassified as real.
    #
    # Select the most confidently misclassified images.

    sd15_wrong = df[
        (df["generator"] == "sd15") &
        (df["y_true"] == 1) &
        (df["y_pred"] == 0)
    ].copy()

    sd15_wrong = sd15_wrong.sort_values(
        "probability_ai",
        ascending=True
    ).head(5)

    sd15_wrong["selection_group"] = (
        "sd15_misclassified"
    )

    selected_groups.append(sd15_wrong)

    # Group 4: Correctly classified Kandinsky images.

    kandinsky_correct = df[
        (df["generator"] == "kandinsky22") &
        (df["y_true"] == 1) &
        (df["y_pred"] == 1)
    ].copy()

    kandinsky_correct = kandinsky_correct.sort_values(
        "probability_ai",
        ascending=False
    ).head(5)

    kandinsky_correct["selection_group"] = (
        "kandinsky_correct"
    )

    selected_groups.append(kandinsky_correct)

    selected_df = pd.concat(
        selected_groups,
        ignore_index=True
    )

    if len(selected_df) != 20:

        raise ValueError(
            f"Expected 20 selected images, got {len(selected_df)}. "
            "Check prediction groups."
        )

    selected_df.to_csv(
        GRADCAM_DIR / "selected_gradcam_samples.csv",
        index=False
    )

    print("\nSelected image groups:")

    print(
        selected_df.groupby(
            "selection_group"
        ).size()
    )

    return selected_df


# ============================================================
# 9. GRAD-CAM IMPLEMENTATION
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model

        self.activations = None

        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, input, output):

        self.activations = output

        # Register a hook directly on the activation tensor.

        output.register_hook(
            self.save_gradient
        )

    def save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        self.activations = None

        self.gradients = None

        input_tensor = input_tensor.to(DEVICE)

        logits = self.model(input_tensor)

        target_score = logits[:, target_class]

        target_score.backward()

        if self.activations is None or self.gradients is None:

            raise RuntimeError(
                "Grad-CAM activations or gradients were not captured."
            )

        # Average gradients across spatial dimensions.

        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps.

        cam = torch.sum(
            weights * self.activations,
            dim=1,
            keepdim=True
        )

        # Retain positive contributions.

        cam = F.relu(cam)

        # Resize to input resolution.

        cam = F.interpolate(
            cam,
            size=IMAGE_SIZE,
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to 0-1.

        cam_min = cam.min()

        cam_max = cam.max()

        if cam_max > cam_min:

            cam = (
                cam - cam_min
            ) / (
                cam_max - cam_min
            )

        else:

            cam = np.zeros_like(cam)

        return cam, logits.detach()

    def close(self):

        self.forward_handle.remove()


# ============================================================
# 10. CREATE HEATMAP AND OVERLAY
# ============================================================

def create_visualizations(
    image,
    cam,
    image_id,
    group,
    true_label,
    predicted_label,
    probability_ai
):

    safe_id = str(image_id).replace("/", "_")

    filename = f"{group}_{safe_id}"

    original_array = np.asarray(
        image.resize(IMAGE_SIZE)
    )

    # Save original image.

    original_path = ORIGINAL_DIR / f"{filename}.png"

    Image.fromarray(
        original_array
    ).save(original_path)

    # Save standalone heatmap.

    heatmap_path = HEATMAP_DIR / f"{filename}_heatmap.png"

    plt.figure(figsize=(5, 5))

    plt.imshow(
        cam,
        cmap="jet"
    )

    plt.axis("off")

    plt.title("Grad-CAM Heatmap")

    plt.tight_layout()

    plt.savefig(
        heatmap_path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.05
    )

    plt.close()

    # Save overlay.

    overlay_path = OVERLAY_DIR / f"{filename}_overlay.png"

    plt.figure(figsize=(5, 5))

    plt.imshow(original_array)

    plt.imshow(
        cam,
        cmap="jet",
        alpha=0.45
    )

    plt.axis("off")

    plt.title("Grad-CAM Overlay")

    plt.tight_layout()

    plt.savefig(
        overlay_path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.05
    )

    plt.close()

    # Combined comparison.

    comparison_path = (
        COMPARISON_DIR / f"{filename}_comparison.png"
    )

    true_name = (
        "AI-generated"
        if true_label == 1
        else "Real"
    )

    predicted_name = (
        "AI-generated"
        if predicted_label == 1
        else "Real"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(original_array)

    axes[0].set_title("Original Image")

    axes[1].imshow(
        cam,
        cmap="jet"
    )

    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(original_array)

    axes[2].imshow(
        cam,
        cmap="jet",
        alpha=0.45
    )

    axes[2].set_title("Overlay")

    for axis in axes:

        axis.axis("off")

    fig.suptitle(
        f"{group} | True: {true_name} | "
        f"Predicted: {predicted_name} | "
        f"P(AI): {probability_ai:.4f}",
        fontsize=11
    )

    plt.tight_layout()

    plt.savefig(
        comparison_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    return {
        "original": str(original_path),
        "heatmap": str(heatmap_path),
        "overlay": str(overlay_path),
        "comparison": str(comparison_path)
    }


# ============================================================
# 11. GENERATE GRAD-CAM FOR SELECTED IMAGES
# ============================================================

def generate_all_gradcams(model, selected_df):

    print("\nInitializing Grad-CAM...")

    # Last convolutional block's ReLU activation.
    target_layer = model.features[10]

    gradcam = GradCAM(
        model,
        target_layer
    )

    result_records = []

    for index, row in selected_df.iterrows():

        image_id = row["image_id"]

        image_path = resolve_image_path(
            row["image_path"]
        )

        true_label = int(row["y_true"])

        predicted_label = int(row["y_pred"])

        probability_ai = float(
            row["probability_ai"]
        )

        group = row["selection_group"]

        print(
            f"\nProcessing {index + 1}/20: "
            f"{image_id} | {group}"
        )

        with Image.open(image_path) as opened_image:

            image = opened_image.convert("RGB")

            input_tensor = image_transform(
                image
            ).unsqueeze(0)

            # Explain the class actually predicted by the model.

            cam, logits = gradcam.generate(
                input_tensor,
                predicted_label
            )

            # Record model output for verification.

            model_probabilities = torch.softmax(
                logits,
                dim=1
            )

            model_probability_ai = float(
                model_probabilities[0, 1].cpu().item()
            )

            # Generate visualizations.

            output_paths = create_visualizations(
                image=image,
                cam=cam,
                image_id=image_id,
                group=group,
                true_label=true_label,
                predicted_label=predicted_label,
                probability_ai=probability_ai
            )

        record = {

            "image_id": image_id,

            "generator": row["generator"],

            "selection_group": group,

            "true_label": true_label,

            "predicted_label": predicted_label,

            "probability_ai_saved": probability_ai,

            "probability_ai_recomputed": model_probability_ai,

            "gradcam_target_class": predicted_label,

            "original_path": output_paths["original"],

            "heatmap_path": output_paths["heatmap"],

            "overlay_path": output_paths["overlay"],

            "comparison_path": output_paths["comparison"]

        }

        result_records.append(record)

        print(
            "Original class:",
            true_label,
            "| Predicted class:",
            predicted_label,
            "| P(AI):",
            f"{model_probability_ai:.4f}"
        )

    gradcam.close()

    results_df = pd.DataFrame(
        result_records
    )

    results_df.to_csv(
        GRADCAM_DIR / "gradcam_results.csv",
        index=False
    )

    print("\nGrad-CAM generation completed.")

    return results_df


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 65)

    print("CUSTOM CNN GRAD-CAM EXPLAINABILITY")

    print("=" * 65)

    print("\nProject root:", PROJECT_ROOT)

    print("Grad-CAM output:", GRADCAM_DIR)

    model = load_model()

    predictions_df = load_test_predictions()

    selected_df = select_samples(
        predictions_df
    )

    results_df = generate_all_gradcams(
        model,
        selected_df
    )

    print("\n" + "=" * 65)

    print("GRAD-CAM COMPLETED")

    print("=" * 65)

    print("\nGenerated visualizations:", len(results_df))

    print("\nOutput directory:")

    print(GRADCAM_DIR)

    print("\nResult summary:")

    print(
        results_df[
            [
                "image_id",
                "generator",
                "selection_group",
                "true_label",
                "predicted_label",
                "probability_ai_recomputed"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":

    main()
