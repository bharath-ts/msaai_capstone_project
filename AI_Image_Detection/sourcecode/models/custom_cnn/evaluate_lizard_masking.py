
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image, ImageFilter
from torchvision import transforms
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
METADATA_PATH = DATA_DIR / "sample_metadata.csv"

RESULT_DIR = PROJECT_ROOT / "results" / "custom_cnn"
MODEL_PATH = RESULT_DIR / "models" / "custom_cnn_best.pth"

OUTPUT_DIR = RESULT_DIR / "lizard_masking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_ID = "sd15_008073"
PROMPT = "a blue lizard"

IMAGE_SIZE = (128, 128)
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CUSTOM CNN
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


# ============================================================
# LOAD IMAGE
# ============================================================

metadata = pd.read_csv(METADATA_PATH)

row = metadata.loc[
    metadata["image_id"] == IMAGE_ID
]

if len(row) != 1:
    raise ValueError(
        f"Expected one metadata row for {IMAGE_ID}; found {len(row)}"
    )

image_path = Path(row.iloc[0]["image_path"])

if not image_path.is_absolute():
    image_path = PROJECT_ROOT / image_path

if not image_path.exists():
    raise FileNotFoundError(image_path)

original = Image.open(image_path).convert("RGB")

print("\nImage:", IMAGE_ID)
print("Dimensions:", original.size)


# ============================================================
# LOAD CLIPSEG
# ============================================================

print("\nLoading pretrained CLIPSeg model...")

CLIPSEG_MODEL = "CIDAS/clipseg-rd64-refined"

processor = CLIPSegProcessor.from_pretrained(
    CLIPSEG_MODEL
)

segmentation_model = CLIPSegForImageSegmentation.from_pretrained(
    CLIPSEG_MODEL
).to(DEVICE)

segmentation_model.eval()

print("CLIPSeg loaded successfully.")


# ============================================================
# GENERATE LIZARD MASK
# ============================================================

print("\nGenerating lizard segmentation...")
print("Text prompt:", PROMPT)

inputs = processor(
    text=[PROMPT],
    images=[original],
    padding="max_length",
    return_tensors="pt"
)

inputs = {
    key: value.to(DEVICE)
    for key, value in inputs.items()
}

with torch.no_grad():
    outputs = segmentation_model(**inputs)

    logits = outputs.logits

    if logits.ndim == 4:
        logits = logits.squeeze(1)

    probabilities = torch.sigmoid(logits)

    probabilities = F.interpolate(
        probabilities.unsqueeze(1),
        size=(original.height, original.width),
        mode="bilinear",
        align_corners=False
    )[0, 0]

confidence_map = probabilities.cpu().numpy()

# Save confidence map for inspection.
confidence_image = Image.fromarray(
    np.uint8(
        np.clip(confidence_map, 0, 1) * 255
    )
)

confidence_image.save(
    OUTPUT_DIR / "lizard_segmentation_confidence.png"
)

# Threshold is deliberately configurable.
# Inspect the confidence map before interpreting results.
THRESHOLD = 0.35

binary_mask = (
    confidence_map >= THRESHOLD
).astype(np.float32)

mask_coverage = float(
    np.mean(binary_mask)
)

print(
    f"Mask coverage: {mask_coverage * 100:.2f}%"
)

mask_image = Image.fromarray(
    np.uint8(binary_mask * 255)
)

mask_image.save(
    OUTPUT_DIR / "lizard_mask.png"
)

if mask_coverage < 0.005 or mask_coverage > 0.80:
    raise RuntimeError(
        "Suspicious segmentation coverage. "
        "Inspect the confidence map and adjust the threshold."
    )


# ============================================================
# CREATE FOREGROUND AND BACKGROUND IMAGES
# ============================================================

original_array = (
    np.asarray(original, dtype=np.float32) / 255.0
)

blurred = original.filter(
    ImageFilter.GaussianBlur(radius=15)
)

blurred_array = (
    np.asarray(blurred, dtype=np.float32) / 255.0
)

mask_3d = binary_mask[:, :, None]

foreground_array = (
    original_array * mask_3d
    + blurred_array * (1 - mask_3d)
)

background_array = (
    original_array * (1 - mask_3d)
    + blurred_array * mask_3d
)

foreground = Image.fromarray(
    np.uint8(
        np.clip(foreground_array * 255, 0, 255)
    )
)

background = Image.fromarray(
    np.uint8(
        np.clip(background_array * 255, 0, 255)
    )
)

original.save(OUTPUT_DIR / "original.png")

foreground.save(
    OUTPUT_DIR / "foreground_only.png"
)

background.save(
    OUTPUT_DIR / "background_only.png"
)


# ============================================================
# CUSTOM CNN PREPROCESSING
# Must match training.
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

    return {
        "image_id": IMAGE_ID,
        "experiment": experiment_name,
        "predicted_class": predicted_class,
        "predicted_label": (
            "Real" if predicted_class == 0
            else "AI-generated"
        ),
        "probability_real": probability_real,
        "probability_ai": probability_ai,
        "mask_coverage": mask_coverage,
        "segmentation_prompt": PROMPT,
        "segmentation_threshold": THRESHOLD,
    }


# ============================================================
# RUN EXPERIMENT
# ============================================================

print("\nEvaluating images using Custom CNN...")

results = [
    predict(original, "original"),
    predict(foreground, "foreground_only"),
    predict(background, "background_only"),
]

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "lizard_masking_results.csv",
    index=False
)


# ============================================================
# VISUAL COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1, 4, figsize=(16, 4)
)

panels = [
    (original, "Original"),
    (mask_image, "Lizard segmentation"),
    (foreground, "Foreground only"),
    (background, "Background only"),
]

for ax, (image, title) in zip(axes, panels):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")

fig.suptitle(
    f"{IMAGE_ID} | CLIPSeg: {PROMPT}"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "lizard_visual_comparison.png",
    dpi=160,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# RESULTS
# ============================================================

print("\n==========================================")
print("LIZARD MASKING EXPERIMENT COMPLETED")
print("==========================================")

print(
    results_df[
        [
            "experiment",
            "predicted_label",
            "probability_ai",
            "mask_coverage"
        ]
    ].to_string(index=False)
)

print("\nOutput directory:")
print(OUTPUT_DIR)
