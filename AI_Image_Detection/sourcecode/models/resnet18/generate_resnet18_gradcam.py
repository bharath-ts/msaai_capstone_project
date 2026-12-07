
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "resnet18"

MODEL_PATH = RESULT_DIR / "models" / "resnet18_best.pth"

PREDICTIONS_PATH = (
    RESULT_DIR
    / "threshold_optimization"
    / "test_predictions_threshold_comparison.csv"
)

OUTPUT_DIR = RESULT_DIR / "gradcam"

for folder in [
    OUTPUT_DIR,
    OUTPUT_DIR / "original_images",
    OUTPUT_DIR / "heatmaps",
    OUTPUT_DIR / "overlays",
    OUTPUT_DIR / "comparisons",
]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 128
DEFAULT_THRESHOLD = 0.50
OPTIMIZED_THRESHOLD = 0.38

SAMPLES_PER_GROUP = 5

print("\n" + "=" * 65)
print("RESNET-18 GRAD-CAM EXPLAINABILITY")
print("=" * 65)

print("Project root:", PROJECT_ROOT)
print("Output directory:", OUTPUT_DIR)
print("Device:", DEVICE)


# ============================================================
# MODEL
# ============================================================

def load_resnet18():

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

    return model


print("\nLoading trained ResNet-18...")

model = load_resnet18()

print("Checkpoint loaded successfully.")


# ============================================================
# PREPROCESSING
# Must match ResNet-18 training.
# ============================================================

transform = transforms.Compose([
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
# LOAD PREDICTIONS AND METADATA
# ============================================================

print("\nLoading test predictions...")

predictions = pd.read_csv(PREDICTIONS_PATH)
metadata = pd.read_csv(METADATA_PATH)

print("Test predictions:", len(predictions))

required_prediction_columns = [
    "image_id",
    "y_true",
    "probability_ai",
    "prediction_at_050",
    "prediction_optimized",
]

for column in required_prediction_columns:
    if column not in predictions.columns:
        raise ValueError(
            f"Missing prediction column: {column}"
        )

required_metadata_columns = [
    "image_id",
    "image_path",
    "label",
    "generator",
]

for column in required_metadata_columns:
    if column not in metadata.columns:
        raise ValueError(
            f"Missing metadata column: {column}"
        )

if predictions["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs in predictions.")

if metadata["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs in metadata.")

df = predictions.merge(
    metadata[
        ["image_id", "image_path", "label", "generator"]
    ],
    on="image_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_metadata")
)

if df["image_path"].isna().any():
    raise ValueError("Some image paths are missing.")

if not np.array_equal(
    df["y_true"].values,
    df["label"].values
):
    raise ValueError(
        "Prediction labels do not match metadata labels."
    )

# Primary analysis uses default threshold 0.50.
df["predicted_label"] = df["prediction_at_050"]

# Record optimized-threshold prediction separately.
df["predicted_label_optimized"] = df[
    "prediction_optimized"
]


# ============================================================
# SELECT GRAD-CAM SAMPLES
# ============================================================

print("\nSelecting Grad-CAM samples...")

selected_groups = []


# 1. Correct real images.
real_correct = df[
    (df["y_true"] == 0)
    & (df["predicted_label"] == 0)
].sort_values(
    "probability_ai",
    ascending=True
).head(SAMPLES_PER_GROUP).copy()

real_correct["selection_group"] = "real_correct"

selected_groups.append(real_correct)


# 2. Correct AI images.
ai_correct = df[
    (df["y_true"] == 1)
    & (df["predicted_label"] == 1)
].sort_values(
    "probability_ai",
    ascending=False
).head(SAMPLES_PER_GROUP).copy()

ai_correct["selection_group"] = "ai_correct"

selected_groups.append(ai_correct)


# 3. Misclassified SD 1.5 images.
sd15_misclassified = df[
    (df["generator"] == "sd15")
    & (df["y_true"] == 1)
    & (df["predicted_label"] == 0)
].sort_values(
    "probability_ai",
    ascending=True
).head(SAMPLES_PER_GROUP).copy()

sd15_misclassified["selection_group"] = "sd15_misclassified"

selected_groups.append(sd15_misclassified)


# 4. Correct Kandinsky images.
kandinsky_correct = df[
    (df["generator"] == "kandinsky22")
    & (df["y_true"] == 1)
    & (df["predicted_label"] == 1)
].sort_values(
    "probability_ai",
    ascending=False
).head(SAMPLES_PER_GROUP).copy()

kandinsky_correct["selection_group"] = "kandinsky_correct"

selected_groups.append(kandinsky_correct)


selected_df = pd.concat(
    selected_groups,
    ignore_index=True
)

expected_samples = SAMPLES_PER_GROUP * len(selected_groups)

if len(selected_df) != expected_samples:
    raise RuntimeError(
        f"Expected {expected_samples} selected images, "
        f"found {len(selected_df)}. "
        "Inspect the available prediction groups."
    )

selected_df.to_csv(
    OUTPUT_DIR / "selected_gradcam_samples.csv",
    index=False
)

print("\nSelected groups:")
print(
    selected_df["selection_group"].value_counts()
)


# ============================================================
# GRAD-CAM IMPLEMENTATION
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = (
            target_layer.register_forward_hook(
                self.forward_hook
            )
        )

    def forward_hook(self, module, inputs, output):

        self.activations = output

        output.register_hook(
            self.gradient_hook
        )

    def gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor)

        score = logits[0, target_class]

        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM activation or gradient is missing."
            )

        # Average gradients over spatial dimensions.
        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps.
        cam = (
            weights * self.activations
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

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

        probabilities = torch.softmax(
            logits.detach(),
            dim=1
        )

        return cam, probabilities[0].cpu().numpy()

    def close(self):

        self.forward_handle.remove()


# ResNet-18 final residual block.
target_layer = model.layer4[-1]

gradcam = GradCAM(
    model,
    target_layer
)


# ============================================================
# PROCESS SELECTED IMAGES
# ============================================================

print("\nGenerating Grad-CAM visualizations...")

results = []

for index, row in selected_df.iterrows():

    image_id = row["image_id"]
    image_path = Path(row["image_path"])

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    original = Image.open(
        image_path
    ).convert("RGB")

    input_tensor = transform(
        original
    ).unsqueeze(0).to(DEVICE)

    true_label = int(row["y_true"])
    predicted_label = int(row["predicted_label"])

    # Explain the model's predicted class.
    cam, recomputed_probabilities = gradcam.generate(
        input_tensor,
        predicted_label
    )

    probability_real = float(
        recomputed_probabilities[0]
    )

    probability_ai = float(
        recomputed_probabilities[1]
    )

    # Convert Grad-CAM heatmap to RGB.
    heatmap_rgb = plt.get_cmap("jet")(
        cam
    )[:, :, :3]

    heatmap_image = Image.fromarray(
        np.uint8(heatmap_rgb * 255)
    )

    # Resize original to model input dimensions.
    display_image = original.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    original_array = (
        np.asarray(display_image, dtype=np.float32)
        / 255.0
    )

    heatmap_array = (
        np.asarray(heatmap_image, dtype=np.float32)
        / 255.0
    )

    overlay_array = (
        0.55 * original_array
        + 0.45 * heatmap_array
    )

    overlay_array = np.clip(
        overlay_array,
        0,
        1
    )

    overlay_image = Image.fromarray(
        np.uint8(overlay_array * 255)
    )

    group = row["selection_group"]

    title = (
        f"{group} | "
        f"True: {true_label} | "
        f"Predicted: {predicted_label} | "
        f"P(AI): {probability_ai:.4f}"
    )

    # Save individual images.
    original.save(
        OUTPUT_DIR
        / "original_images"
        / f"{image_id}_original.png"
    )

    heatmap_image.save(
        OUTPUT_DIR
        / "heatmaps"
        / f"{image_id}_heatmap.png"
    )

    overlay_image.save(
        OUTPUT_DIR
        / "overlays"
        / f"{image_id}_overlay.png"
    )

    # Side-by-side comparison.
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    axes[0].imshow(display_image)
    axes[0].set_title("Original Image")

    axes[1].imshow(heatmap_image)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay_image)
    axes[2].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{image_id} | {group} | "
        f"True: {true_label} | "
        f"Predicted: {predicted_label} | "
        f"P(AI): {probability_ai:.4f}"
    )

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "comparisons"
        / f"{image_id}_comparison.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save result.
    results.append({
        "image_id": image_id,
        "generator": row["generator"],
        "selection_group": group,
        "true_label": true_label,
        "predicted_label": predicted_label,
        "probability_ai_saved": float(
            row["probability_ai"]
        ),
        "probability_ai_recomputed": probability_ai,
        "predicted_label_optimized": int(
            row["predicted_label_optimized"]
        ),
        "gradcam_target_class": predicted_label,
    })

    print(
        f"{len(results):02d}/{expected_samples}: "
        f"{image_id} | {group} | "
        f"P(AI)={probability_ai:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

gradcam.close()

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "gradcam_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("RESNET-18 GRAD-CAM COMPLETED")
print("=" * 65)

print("Generated visualizations:", len(results_df))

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

print("\nOutput directory:")
print(OUTPUT_DIR)
