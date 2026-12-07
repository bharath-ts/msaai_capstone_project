
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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

OUTPUT_DIR = RESULT_DIR / "foreground_background"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_ID = "sd15_009623"

IMAGE_SIZE = (128, 128)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pascal VOC class index for bird
BIRD_CLASS_ID = 3


# ============================================================
# CUSTOM CNN ARCHITECTURE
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
# LOAD TARGET IMAGE
# ============================================================

metadata = pd.read_csv(METADATA_PATH)

sample = metadata.loc[
    metadata["image_id"] == IMAGE_ID
]

if len(sample) != 1:
    raise ValueError(
        f"Expected exactly one metadata record for {IMAGE_ID}; "
        f"found {len(sample)}."
    )

image_path = Path(sample.iloc[0]["image_path"])

if not image_path.is_absolute():
    image_path = PROJECT_ROOT / image_path

if not image_path.exists():
    raise FileNotFoundError(image_path)

original = Image.open(image_path).convert("RGB")

print("\nTarget image:", IMAGE_ID)
print("Image path:", image_path)
print("Original dimensions:", original.size)


# ============================================================
# GENERATE BIRD SEGMENTATION MASK
# ============================================================

print("\nLoading pretrained DeepLabV3 segmentation model...")

weights = DeepLabV3_ResNet50_Weights.DEFAULT

segmentation_model = deeplabv3_resnet50(
    weights=weights
).to(DEVICE)

segmentation_model.eval()

segmentation_transform = weights.transforms()

segmentation_input = segmentation_transform(original).unsqueeze(0)
segmentation_input = segmentation_input.to(DEVICE)

print("Generating bird segmentation...")

with torch.no_grad():
    segmentation_output = segmentation_model(
        segmentation_input
    )["out"]

    probabilities = torch.softmax(
        segmentation_output,
        dim=1
    )

    bird_probability = probabilities[:, BIRD_CLASS_ID:BIRD_CLASS_ID + 1]

    bird_mask = F.interpolate(
        bird_probability,
        size=(original.height, original.width),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    bird_mask = bird_mask.cpu().numpy()

# Use a probability threshold to create a soft mask.
# Pixels with stronger bird-class probability are retained.
mask = np.clip(
    (bird_mask - 0.25) / 0.50,
    0.0,
    1.0
)

# Save the raw segmentation confidence map.
confidence_image = Image.fromarray(
    np.uint8(np.clip(bird_mask, 0, 1) * 255)
)

confidence_image.save(
    OUTPUT_DIR / "bird_segmentation_confidence.png"
)

mask_image = Image.fromarray(
    np.uint8(mask * 255)
)

mask_image.save(
    OUTPUT_DIR / "bird_mask.png"
)

mask_coverage = float(np.mean(mask > 0.5))

print(f"Bird mask coverage: {mask_coverage * 100:.2f}%")

if mask_coverage < 0.005 or mask_coverage > 0.80:
    raise RuntimeError(
        "Bird segmentation coverage is suspicious. "
        "Inspect bird_mask.png before interpreting the experiment."
    )


# ============================================================
# CREATE FOREGROUND AND BACKGROUND IMAGES
# ============================================================

original_array = np.asarray(
    original,
    dtype=np.float32
) / 255.0

# Use a blurred original image as replacement content.
blurred = original.filter(
    ImageFilter.GaussianBlur(radius=15)
)

blurred_array = np.asarray(
    blurred,
    dtype=np.float32
) / 255.0

mask_3d = mask[:, :, None]

# Foreground only: retain bird, replace background.
foreground_array = (
    original_array * mask_3d
    + blurred_array * (1 - mask_3d)
)

# Background only: retain background, replace bird.
background_array = (
    original_array * (1 - mask_3d)
    + blurred_array * mask_3d
)

foreground_image = Image.fromarray(
    np.uint8(np.clip(foreground_array * 255, 0, 255))
)

background_image = Image.fromarray(
    np.uint8(np.clip(background_array * 255, 0, 255))
)

original.save(OUTPUT_DIR / "original.png")
foreground_image.save(OUTPUT_DIR / "foreground_only.png")
background_image.save(OUTPUT_DIR / "background_only.png")

print("\nCreated three experiment images.")


# ============================================================
# CUSTOM CNN PREPROCESSING
# Must match the original training preprocessing.
# ============================================================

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

def predict(image, experiment_name):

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
        "image_id": IMAGE_ID,
        "experiment": experiment_name,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "probability_real": probability_real,
        "probability_ai": probability_ai,
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

print("\nEvaluating images using Custom CNN...")

results = []

results.append(
    predict(original, "original")
)

results.append(
    predict(foreground_image, "foreground_only")
)

results.append(
    predict(background_image, "background_only")
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "masking_experiment_results.csv",
    index=False
)

print("\n================================================")
print("FOREGROUND-BACKGROUND MASKING RESULTS")
print("================================================")

print(
    results_df[
        [
            "experiment",
            "predicted_label",
            "probability_real",
            "probability_ai"
        ]
    ].to_string(index=False)
)

print("\nMask coverage:", f"{mask_coverage * 100:.2f}%")

print("\nOutputs saved to:")
print(OUTPUT_DIR)

print("\nExperiment completed.")
