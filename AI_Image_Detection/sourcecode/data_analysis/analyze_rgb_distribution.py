
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "rgb_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda" / "rgb_analysis"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CSV_REPORT = OUTPUT_DIR / "rgb_statistics_by_generator.csv"
JSON_REPORT = OUTPUT_DIR / "rgb_analysis_summary.json"

PLOT_HISTOGRAM = FIGURE_DIR / "01_overall_rgb_distribution.png"
PLOT_MEAN = FIGURE_DIR / "02_mean_rgb_by_generator.png"
PLOT_STD = FIGURE_DIR / "03_rgb_std_by_generator.png"

GENERATORS = [
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen"
]

CHANNELS = ["R", "G", "B"]

GENERATOR_LABELS = {
    "real": "Real",
    "sd15": "SD 1.5",
    "sdxl": "SDXL",
    "flux_schnell": "FLUX",
    "kandinsky22": "Kandinsky",
    "pixart_sigma": "PixArt",
    "wuerstchen": "Würstchen"
}


# ---------------------------------------------------------
# INITIALIZE ACCUMULATORS
# ---------------------------------------------------------

def initialize_statistics():

    stats = {}

    for generator in GENERATORS:

        stats[generator] = {
            "image_count": 0,
            "pixel_count": 0,
            "sum": np.zeros(3, dtype=np.float64),
            "sum_sq": np.zeros(3, dtype=np.float64),
            "min": np.full(3, 255, dtype=np.uint8),
            "max": np.zeros(3, dtype=np.uint8),
            "histogram": np.zeros((3, 256), dtype=np.int64)
        }

    return stats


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
# PROCESS IMAGE PIXELS
# ---------------------------------------------------------

def process_image(image_path, generator, stats):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        pixels = np.asarray(image, dtype=np.uint8)

    # Flatten to N x 3
    pixels = pixels.reshape(-1, 3)

    current = stats[generator]

    current["image_count"] += 1

    pixel_count = len(pixels)

    current["pixel_count"] += pixel_count

    # Channel sums
    current["sum"] += pixels.sum(axis=0, dtype=np.float64)

    # Squared sums for standard deviation
    current["sum_sq"] += np.square(
        pixels.astype(np.float64)
    ).sum(axis=0)

    # Channel minimum and maximum
    current["min"] = np.minimum(
        current["min"],
        pixels.min(axis=0)
    )

    current["max"] = np.maximum(
        current["max"],
        pixels.max(axis=0)
    )

    # Pixel intensity histograms
    for channel in range(3):

        current["histogram"][channel] += np.bincount(
            pixels[:, channel],
            minlength=256
        )


# ---------------------------------------------------------
# CALCULATE FINAL STATISTICS
# ---------------------------------------------------------

def calculate_statistics(stats):

    results = {}

    for generator, values in stats.items():

        total_pixels = values["pixel_count"]

        if total_pixels == 0:
            continue

        mean = values["sum"] / total_pixels

        variance = (
            values["sum_sq"] / total_pixels
        ) - np.square(mean)

        std = np.sqrt(np.maximum(variance, 0))

        results[generator] = {
            "image_count": values["image_count"],
            "pixel_count": total_pixels,
            "R_mean": round(float(mean[0]), 4),
            "G_mean": round(float(mean[1]), 4),
            "B_mean": round(float(mean[2]), 4),
            "R_std": round(float(std[0]), 4),
            "G_std": round(float(std[1]), 4),
            "B_std": round(float(std[2]), 4),
            "R_min": int(values["min"][0]),
            "G_min": int(values["min"][1]),
            "B_min": int(values["min"][2]),
            "R_max": int(values["max"][0]),
            "G_max": int(values["max"][1]),
            "B_max": int(values["max"][2])
        }

    return results


# ---------------------------------------------------------
# SAVE STATISTICS
# ---------------------------------------------------------

def save_statistics(results):

    if not results:
        raise ValueError("No valid RGB statistics were calculated.")

    fieldnames = list(next(iter(results.values())).keys())

    with CSV_REPORT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["generator"] + fieldnames
        )

        writer.writeheader()

        for generator, values in results.items():

            writer.writerow({
                "generator": generator,
                **values
            })

    with JSON_REPORT.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)


# ---------------------------------------------------------
# PLOT 1: OVERALL RGB INTENSITY DISTRIBUTION
# ---------------------------------------------------------

def plot_overall_histogram(stats):

    total_histogram = np.zeros(
        (3, 256),
        dtype=np.int64
    )

    for generator in GENERATORS:

        total_histogram += stats[generator]["histogram"]

    intensity = np.arange(256)

    plt.figure(figsize=(11, 6))

    for channel, label in enumerate(CHANNELS):

        histogram = total_histogram[channel]

        percentage = (
            histogram / histogram.sum()
        ) * 100

        plt.plot(
            intensity,
            percentage,
            label=label,
            linewidth=2
        )

    plt.title("Overall RGB Pixel Intensity Distribution")
    plt.xlabel("Pixel Intensity (0-255)")
    plt.ylabel("Percentage of Pixels")
    plt.xlim(0, 255)
    plt.legend(title="Color Channel")
    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(PLOT_HISTOGRAM, dpi=300)
    plt.close()


# ---------------------------------------------------------
# PLOT 2: MEAN RGB BY GENERATOR
# ---------------------------------------------------------

def plot_mean_rgb(results):

    generators = list(results.keys())

    x = np.arange(len(generators))
    width = 0.25

    means = [
        [results[g][f"{c}_mean"] for g in generators]
        for c in CHANNELS
    ]

    plt.figure(figsize=(12, 6))

    for channel_index, channel in enumerate(CHANNELS):

        positions = x + (
            channel_index - 1
        ) * width

        bars = plt.bar(
            positions,
            means[channel_index],
            width,
            label=channel
        )

        for bar in bars:
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{bar.get_height():.1f}",
                ha="center",
                fontsize=7
            )

    plt.title("Mean RGB Intensity by Generator")
    plt.xlabel("Image Category / Generator")
    plt.ylabel("Mean Pixel Intensity (0-255)")

    plt.xticks(
        x,
        [GENERATOR_LABELS[g] for g in generators],
        rotation=25
    )

    plt.ylim(0, 255)
    plt.legend(title="Color Channel")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(PLOT_MEAN, dpi=300)
    plt.close()


# ---------------------------------------------------------
# PLOT 3: RGB STANDARD DEVIATION BY GENERATOR
# ---------------------------------------------------------

def plot_rgb_std(results):

    generators = list(results.keys())

    x = np.arange(len(generators))
    width = 0.25

    stds = [
        [results[g][f"{c}_std"] for g in generators]
        for c in CHANNELS
    ]

    plt.figure(figsize=(12, 6))

    for channel_index, channel in enumerate(CHANNELS):

        positions = x + (
            channel_index - 1
        ) * width

        plt.bar(
            positions,
            stds[channel_index],
            width,
            label=channel
        )

    plt.title("RGB Intensity Standard Deviation by Generator")
    plt.xlabel("Image Category / Generator")
    plt.ylabel("Pixel Intensity Standard Deviation")

    plt.xticks(
        x,
        [GENERATOR_LABELS[g] for g in generators],
        rotation=25
    )

    plt.legend(title="Color Channel")
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(PLOT_STD, dpi=300)
    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("RGB CHANNEL DISTRIBUTION ANALYSIS - 10K SAMPLE")
    print("=" * 65)

    records = load_metadata()

    print(f"\nTotal metadata records: {len(records):,}")

    stats = initialize_statistics()

    # Process each local image exactly once
    for index, record in enumerate(records, start=1):

        generator = record["generator"]

        if generator not in stats:
            raise ValueError(
                f"Unexpected generator: {generator}"
            )

        image_path = PROJECT_ROOT / record["image_path"]

        process_image(
            image_path,
            generator,
            stats
        )

        if index % 500 == 0:
            print(f"Processed {index:,}/{len(records):,} images")

    # Calculate statistics
    results = calculate_statistics(stats)

    # Save CSV and JSON
    save_statistics(results)

    # Generate plots
    plot_overall_histogram(stats)
    plot_mean_rgb(results)
    plot_rgb_std(results)

    # Display summary
    print("\n" + "=" * 65)
    print("RGB ANALYSIS SUMMARY")
    print("=" * 65)

    print(
        f"{'Generator':15s}"
        f"{'R Mean':>10s}"
        f"{'G Mean':>10s}"
        f"{'B Mean':>10s}"
    )

    for generator, values in results.items():

        print(
            f"{generator:15s}"
            f"{values['R_mean']:10.2f}"
            f"{values['G_mean']:10.2f}"
            f"{values['B_mean']:10.2f}"
        )

    print("\nReports saved:")
    print(CSV_REPORT)
    print(JSON_REPORT)

    print("\nPlots saved:")
    print(PLOT_HISTOGRAM)
    print(PLOT_MEAN)
    print(PLOT_STD)

    print("\nRGB CHANNEL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
