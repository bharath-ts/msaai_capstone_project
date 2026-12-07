
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda" / "representative_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "01_representative_images_by_generator.png"

SAMPLES_PER_GENERATOR = 6

RANDOM_SEED = 42

GENERATOR_ORDER = [
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen"
]

GENERATOR_LABELS = {
    "real": "Real Images",
    "sd15": "Stable Diffusion 1.5",
    "sdxl": "Stable Diffusion XL",
    "flux_schnell": "FLUX Schnell",
    "kandinsky22": "Kandinsky 2.2",
    "pixart_sigma": "PixArt Sigma",
    "wuerstchen": "Würstchen"
}


# ---------------------------------------------------------
# LOAD METADATA
# ---------------------------------------------------------

def load_metadata():

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


# ---------------------------------------------------------
# SELECT REPRESENTATIVE IMAGES
# ---------------------------------------------------------

def select_images(records):

    random.seed(RANDOM_SEED)

    selected = {}

    for generator in GENERATOR_ORDER:

        generator_records = [
            record
            for record in records
            if record["generator"] == generator
        ]

        if len(generator_records) < SAMPLES_PER_GENERATOR:
            raise ValueError(
                f"Not enough images for generator: {generator}"
            )

        selected[generator] = random.sample(
            generator_records,
            SAMPLES_PER_GENERATOR
        )

        print(
            f"{generator:15s}: "
            f"{len(selected[generator])} images selected"
        )

    return selected


# ---------------------------------------------------------
# GENERATE IMAGE GRID
# ---------------------------------------------------------

def generate_visualization(selected):

    rows = len(GENERATOR_ORDER)
    cols = SAMPLES_PER_GENERATOR

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(16, 19)
    )

    for row, generator in enumerate(GENERATOR_ORDER):

        for col, record in enumerate(selected[generator]):

            image_path = PROJECT_ROOT / record["image_path"]

            with Image.open(image_path) as image:
                axes[row, col].imshow(image.convert("RGB"))

            axes[row, col].axis("off")

            # Add image ID below each image
            axes[row, col].set_xlabel(
                record["image_id"],
                fontsize=7
            )

        axes[row, 0].set_ylabel(
            GENERATOR_LABELS[generator],
            fontsize=10,
            fontweight="bold",
            rotation=90,
            labelpad=15
        )

    fig.suptitle(
        "Representative Images Across Real and AI Generators",
        fontsize=17,
        fontweight="bold",
        y=0.995
    )

    plt.tight_layout(rect=[0.03, 0, 1, 0.98])

    plt.savefig(
        OUTPUT_FILE,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print("\nVisualization saved:")
    print(OUTPUT_FILE)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("REPRESENTATIVE IMAGE VISUALIZATION - 10K SAMPLE")
    print("=" * 65)

    records = load_metadata()

    print(f"\nTotal metadata records: {len(records):,}")

    selected = select_images(records)

    generate_visualization(selected)

    print("\nTotal images visualized:",
          len(GENERATOR_ORDER) * SAMPLES_PER_GENERATOR)

    print("\nREPRESENTATIVE IMAGE VISUALIZATION COMPLETED")


if __name__ == "__main__":
    main()
