
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "custom_cnn"
MODEL_PATH = RESULT_DIR / "models" / "custom_cnn_best.pth"

OUTPUT_DIR = RESULT_DIR / "multi_image_masking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = (128, 128)

# Pascal VOC class IDs used by DeepLabV3
SEGMENTATION_CLASSES = {
    "bird": 3,
    "person": 15,
}

# The lizard image is deliberately excluded because
# this segmentation model has no lizard category.
SAMPLES = [
    {
        "image_id": "sd15_009623",
        "object_class": "bird",
        "group": "sd15_misclassified",
    },
    {
        "image_id": "kandinsky22_002656",
        "object_class": "person",
        "group": "kandinsky_correct",
    },
]


# ============================================================
# CUSTOM CNN
# Must match the trained model architecture exactly.
# ============================================================

class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ============================================================
# LOAD CUSTOM CNN
# ============================================================

print("\nLoading trained Custom CNN...")

model = CustomCNN().to(DEVICE)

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
model.eval()

print("Custom CNN loaded successfully.")
print("Device:", DEVICE)


# ============================================================
# LOAD DEEPLABV3
# ============================================================

print("\nLoading pretrained DeepLabV3...")

weights = DeepLabV3_ResNet50_Weights.DEFAULT

segmentation_model = deeplabv3_resnet50(
    weights=weights
).to(DEVICE)

segmentation_model.eval()

segmentation_transform = weights.transforms()

print("DeepLabV3 loaded successfully.")


# ============================================================
# LOAD DATASET METADATA
# ============================================================

metadata = pd.read_csv(METADATA_PATH)

if metadata["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs found in metadata.")

# Custom CNN preprocessing must match training.
inference_transform = transforms.Compose([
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
# PREDICTION FUNCTION
# ============================================================

def predict(image):

    tensor = inference_transform(image).unsqueeze(0)
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)

    probability_real = probabilities[0, 0].item()
    probability_ai = probabilities[0, 1].item()

    predicted_class = int(
        torch.argmax(probabilities, dim=1).item()
    )

    predicted_label = (
        "Real" if predicted_class == 0
        else "AI-generated"
    )

    return {
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "probability_real": probability_real,
        "probability_ai": probability_ai,
    }


# ============================================================
# SEGMENTATION FUNCTION
# ============================================================

def generate_mask(image, object_class):

    class_id = SEGMENTATION_CLASSES[object_class]

    segmentation_input = (
        segmentation_transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        output = segmentation_model(
            segmentation_input
        )["out"]

        probabilities = torch.softmax(output, dim=1)

        object_probability = probabilities[
            :, class_id:class_id + 1
        ]

        object_probability = F.interpolate(
            object_probability,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False
        )

    confidence_map = object_probability[0, 0].cpu().numpy()

    # Soft probability mask
    mask = np.clip(
        (confidence_map - 0.25) / 0.50,
        0.0,
        1.0
    )

    return mask, confidence_map


# ============================================================
# CREATE FOREGROUND / BACKGROUND IMAGES
# ============================================================

def create_masked_images(image, mask):

    original_array = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    blurred = image.filter(
        ImageFilter.GaussianBlur(radius=15)
    )

    blurred_array = (
        np.asarray(blurred, dtype=np.float32) / 255.0
    )

    mask_3d = mask[:, :, None]

    foreground_array = (
        original_array * mask_3d
        + blurred_array * (1 - mask_3d)
    )

    background_array = (
        original_array * (1 - mask_3d)
        + blurred_array * mask_3d
    )

    foreground = Image.fromarray(
        np.uint8(np.clip(foreground_array * 255, 0, 255))
    )

    background = Image.fromarray(
        np.uint8(np.clip(background_array * 255, 0, 255))
    )

    return foreground, background


# ============================================================
# PROCESS EACH IMAGE
# ============================================================

all_results = []

print("\nStarting multi-image masking experiment...")

for sample in SAMPLES:

    image_id = sample["image_id"]
    object_class = sample["object_class"]
    group = sample["group"]

    print("\n-------------------------------------------")
    print("Image ID:", image_id)
    print("Object class:", object_class)
    print("-------------------------------------------")

    row = metadata.loc[
        metadata["image_id"] == image_id
    ]

    if len(row) != 1:
        raise ValueError(
            f"Expected one metadata row for {image_id}; "
            f"found {len(row)}."
        )

    image_path = Path(row.iloc[0]["image_path"])

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    original = Image.open(image_path).convert("RGB")

    # Generate segmentation
    mask, confidence_map = generate_mask(
        original,
        object_class
    )

    mask_coverage = float(
        np.mean(mask > 0.5)
    )

    print(
        f"Mask coverage: {mask_coverage * 100:.2f}%"
    )

    if mask_coverage < 0.005 or mask_coverage > 0.80:
        raise RuntimeError(
            f"Suspicious segmentation coverage for {image_id}. "
            "Inspect the mask before interpreting results."
        )

    # Create output directory for this image
    image_output = OUTPUT_DIR / image_id
    image_output.mkdir(parents=True, exist_ok=True)

    # Save segmentation artifacts
    mask_image = Image.fromarray(
        np.uint8(mask * 255)
    )

    confidence_image = Image.fromarray(
        np.uint8(
            np.clip(confidence_map, 0, 1) * 255
        )
    )

    mask_image.save(image_output / "mask.png")

    confidence_image.save(
        image_output / "segmentation_confidence.png"
    )

    # Create masked images
    foreground, background = create_masked_images(
        original,
        mask
    )

    original.save(image_output / "original.png")

    foreground.save(
        image_output / "foreground_only.png"
    )

    background.save(
        image_output / "background_only.png"
    )

    # Evaluate all conditions
    experiments = [
        ("original", original),
        ("foreground_only", foreground),
        ("background_only", background),
    ]

    image_results = []

    for experiment_name, experiment_image in experiments:

        prediction = predict(experiment_image)

        result = {
            "image_id": image_id,
            "generator": row.iloc[0]["generator"],
            "group": group,
            "object_class": object_class,
            "experiment": experiment_name,
            "mask_coverage": mask_coverage,
            **prediction,
        }

        image_results.append(result)
        all_results.append(result)

        print(
            f"{experiment_name:18s} "
            f"P(AI)={prediction['probability_ai']:.4f} "
            f"Prediction={prediction['predicted_label']}"
        )

    # Save per-image results
    pd.DataFrame(image_results).to_csv(
        image_output / "results.csv",
        index=False
    )

    # Save visual comparison panel
    fig, axes = plt.subplots(
        1, 4, figsize=(16, 4)
    )

    panels = [
        (original, "Original"),
        (mask_image, "Segmentation mask"),
        (foreground, "Foreground only"),
        (background, "Background only"),
    ]

    for ax, (panel_image, title) in zip(axes, panels):
        ax.imshow(panel_image)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{image_id} | {object_class}"
    )

    plt.tight_layout()

    plt.savefig(
        image_output / "visual_comparison.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SAVE CONSOLIDATED RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "all_masking_results.csv",
    index=False
)


# ============================================================
# COMPARISON CHART
# ============================================================

pivot = results_df.pivot(
    index="image_id",
    columns="experiment",
    values="probability_ai"
)

pivot = pivot[
    ["original", "foreground_only", "background_only"]
]

ax = pivot.plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1),
    width=0.75
)

ax.set_ylabel("Probability of AI-generated class")
ax.set_xlabel("Image ID")
ax.set_title(
    "Foreground and Background Masking Comparison"
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=0
)

ax.legend(
    title="Experiment"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "masking_comparison.png",
    dpi=160
)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n===========================================")
print("MULTI-IMAGE MASKING EXPERIMENT COMPLETED")
print("===========================================")

print(
    results_df[
        [
            "image_id",
            "experiment",
            "predicted_label",
            "probability_ai",
            "mask_coverage"
        ]
    ].to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_DIR)
