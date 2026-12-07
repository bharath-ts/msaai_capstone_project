
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = (
    PROJECT_ROOT / "data" / "processed" / "sampled_10k"
)

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "brightness_contrast"
)

FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures"
    / "eda" / "brightness_contrast"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_RESULTS_FILE = OUTPUT_DIR / "image_level_statistics.csv"
GENERATOR_RESULTS_FILE = OUTPUT_DIR / "generator_statistics.csv"
SUMMARY_FILE = OUTPUT_DIR / "brightness_contrast_summary.json"


# =========================================================
# IMAGE ANALYSIS
# =========================================================

def analyze_image(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        rgb = np.asarray(image, dtype=np.float32)

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    # Calculate luminance
    luminance = (
        0.299 * red
        + 0.587 * green
        + 0.114 * blue
    )

    mean_brightness = float(np.mean(luminance))

    brightness_std = float(np.std(luminance))

    minimum_brightness = float(np.min(luminance))

    maximum_brightness = float(np.max(luminance))

    rms_contrast = brightness_std

    brightness_range = (
        maximum_brightness - minimum_brightness
    )

    return {
        "mean_brightness": mean_brightness,
        "brightness_std": brightness_std,
        "minimum_brightness": minimum_brightness,
        "maximum_brightness": maximum_brightness,
        "rms_contrast": rms_contrast,
        "brightness_range": brightness_range,
    }


# =========================================================
# MAIN PROCESS
# =========================================================

def main():

    print("=" * 65)
    print("BRIGHTNESS AND CONTRAST ANALYSIS - 10K SAMPLE")
    print("=" * 65)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    metadata = pd.read_csv(METADATA_FILE)

    print(f"\nTotal metadata records: {len(metadata):,}")

    required_columns = [
        "image_id",
        "generator",
        "split",
        "image_path",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    results = []
    error_records = []

    # -----------------------------------------------------
    # PROCESS ALL SAMPLED IMAGES
    # -----------------------------------------------------

    for _, record in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Analyzing images"
    ):

        image_path = PROJECT_ROOT / record["image_path"]

        try:

            metrics = analyze_image(image_path)

            results.append({
                "image_id": record["image_id"],
                "generator": record["generator"],
                "split": record["split"],
                "image_path": record["image_path"],
                **metrics,
            })

        except Exception as error:

            error_records.append({
                "image_id": record["image_id"],
                "image_path": record["image_path"],
                "error": str(error),
            })

    if not results:
        raise RuntimeError("No images could be analyzed.")

    image_df = pd.DataFrame(results)

    # -----------------------------------------------------
    # SAVE IMAGE-LEVEL RESULTS
    # -----------------------------------------------------

    image_df.to_csv(
        IMAGE_RESULTS_FILE,
        index=False
    )

    # -----------------------------------------------------
    # GENERATOR-WISE STATISTICS
    # -----------------------------------------------------

    metrics = [
        "mean_brightness",
        "brightness_std",
        "minimum_brightness",
        "maximum_brightness",
        "rms_contrast",
        "brightness_range",
    ]

    generator_df = (
        image_df
        .groupby("generator")[metrics]
        .agg(["mean", "std", "min", "max"])
        .round(3)
    )

    generator_df.to_csv(GENERATOR_RESULTS_FILE)

    # -----------------------------------------------------
    # SPLIT-WISE STATISTICS
    # -----------------------------------------------------

    split_df = (
        image_df
        .groupby(["split", "generator"])[
            ["mean_brightness", "rms_contrast"]
        ]
        .mean()
        .round(3)
        .reset_index()
    )

    split_df.to_csv(
        OUTPUT_DIR / "split_generator_statistics.csv",
        index=False
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    summary = {
        "total_images_in_metadata": int(len(metadata)),
        "successfully_analyzed": int(len(image_df)),
        "failed_images": int(len(error_records)),
        "generator_distribution": {
            str(key): int(value)
            for key, value in
            image_df["generator"].value_counts().items()
        },
        "split_distribution": {
            str(key): int(value)
            for key, value in
            image_df["split"].value_counts().items()
        },
        "overall_statistics": {
            metric: {
                "mean": round(float(image_df[metric].mean()), 3),
                "std": round(float(image_df[metric].std()), 3),
                "min": round(float(image_df[metric].min()), 3),
                "max": round(float(image_df[metric].max()), 3),
            }
            for metric in metrics
        },
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    if error_records:

        pd.DataFrame(error_records).to_csv(
            OUTPUT_DIR / "failed_images.csv",
            index=False
        )

    # =====================================================
    # PLOT 1: BRIGHTNESS DISTRIBUTION
    # =====================================================

    plt.figure(figsize=(12, 7))

    for generator in sorted(image_df["generator"].unique()):

        values = image_df.loc[
            image_df["generator"] == generator,
            "mean_brightness"
        ]

        plt.hist(
            values,
            bins=40,
            alpha=0.35,
            label=generator
        )

    plt.title("Mean Brightness Distribution by Generator")
    plt.xlabel("Mean Image Brightness (0-255)")
    plt.ylabel("Number of Images")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "01_brightness_distribution.png",
        dpi=300
    )
    plt.close()

    # =====================================================
    # PLOT 2: MEAN BRIGHTNESS BY GENERATOR
    # =====================================================

    brightness_means = (
        image_df.groupby("generator")["mean_brightness"]
        .mean()
        .sort_values()
    )

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        brightness_means.index,
        brightness_means.values
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    plt.title("Average Image Brightness by Generator")
    plt.xlabel("Generator")
    plt.ylabel("Mean Brightness (0-255)")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "02_mean_brightness_by_generator.png",
        dpi=300
    )
    plt.close()

    # =====================================================
    # PLOT 3: RMS CONTRAST BY GENERATOR
    # =====================================================

    contrast_means = (
        image_df.groupby("generator")["rms_contrast"]
        .mean()
        .sort_values()
    )

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        contrast_means.index,
        contrast_means.values
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    plt.title("Average RMS Contrast by Generator")
    plt.xlabel("Generator")
    plt.ylabel("RMS Contrast")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "03_rms_contrast_by_generator.png",
        dpi=300
    )
    plt.close()

    # =====================================================
    # PLOT 4: BRIGHTNESS VS CONTRAST
    # =====================================================

    plt.figure(figsize=(11, 7))

    for generator in sorted(image_df["generator"].unique()):

        subset = image_df[
            image_df["generator"] == generator
        ]

        plt.scatter(
            subset["mean_brightness"],
            subset["rms_contrast"],
            alpha=0.4,
            s=12,
            label=generator
        )

    plt.title("Brightness vs RMS Contrast")
    plt.xlabel("Mean Brightness")
    plt.ylabel("RMS Contrast")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "04_brightness_vs_contrast.png",
        dpi=300
    )
    plt.close()

    # =====================================================
    # PLOT 5: BRIGHTNESS BOXPLOT
    # =====================================================

    plt.figure(figsize=(11, 6))

    generators = sorted(image_df["generator"].unique())

    brightness_data = [
        image_df.loc[
            image_df["generator"] == generator,
            "mean_brightness"
        ].values
        for generator in generators
    ]

    plt.boxplot(
        brightness_data,
        tick_labels=generators,
        showfliers=False
    )

    plt.title("Brightness Distribution by Generator")
    plt.xlabel("Generator")
    plt.ylabel("Mean Brightness")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "05_brightness_boxplot.png",
        dpi=300
    )
    plt.close()

    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    print("\n" + "=" * 65)
    print("BRIGHTNESS AND CONTRAST ANALYSIS SUMMARY")
    print("=" * 65)

    print(f"Total images          : {len(metadata):,}")
    print(f"Successfully analyzed : {len(image_df):,}")
    print(f"Failed images         : {len(error_records):,}")

    print("\nGenerator-wise average statistics:")

    print(
        image_df.groupby("generator")[
            ["mean_brightness", "brightness_std", "rms_contrast"]
        ].mean().round(2).to_string()
    )

    print("\nReports saved:")
    print(IMAGE_RESULTS_FILE)
    print(GENERATOR_RESULTS_FILE)
    print(SUMMARY_FILE)

    print("\nPlots saved:")
    for path in sorted(FIGURE_DIR.glob("*.png")):
        print(path)

    print("\nBRIGHTNESS AND CONTRAST ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
