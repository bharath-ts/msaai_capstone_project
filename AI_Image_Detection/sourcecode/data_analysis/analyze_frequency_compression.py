
"""
Frequency-Domain and JPEG Compression Analysis
Dataset: Shanmuk4622/ai-image-detection-dataset
Sample: Existing 10,000-image texture analysis sample

Outputs:
data/processed/frequency_analysis/
    frequency_features.csv
    jpeg_compression_features.csv
    frequency_statistical_tests.csv
    frequency_analysis_summary.json

outputs/figures/eda/frequency_analysis/
    01_high_frequency_energy_by_generator.png
    02_radial_frequency_profiles.png
    03_high_frequency_distribution.png
    04_jpeg_recompression_mae.png
    05_jpeg_high_frequency_change.png
    06_frequency_effect_size_heatmap.png
"""

from pathlib import Path
import io
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"
DATASET_CONFIG = "default"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "texture_analysis"
    / "texture_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "frequency_analysis"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "eda"
    / "frequency_analysis"
)

IMAGE_SIZE = 256

# Frequency threshold in cycles per pixel.
# Frequencies above this threshold are treated as high frequency.
HIGH_FREQUENCY_THRESHOLD = 0.25

RADIAL_BINS = 50

JPEG_QUALITIES = [95, 75, 50]

RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

GENERATOR_ORDER = [
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]

FREQUENCY_FEATURES = [
    "high_frequency_energy_ratio",
    "low_frequency_energy_ratio",
    "frequency_centroid",
    "frequency_spectral_entropy",
]


# ============================================================
# 2. IMAGE FREQUENCY FEATURE EXTRACTION
# ============================================================

def calculate_frequency_features(image):
    """
    Calculate frequency-domain features using 2D FFT.

    Input:
        PIL RGB image

    Returns:
        Dictionary of frequency features
        Radial frequency profile
    """

    gray = image.convert("L").resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(gray, dtype=np.float32)

    # Normalize image intensity
    image_array = image_array / 255.0

    # Remove mean intensity
    image_array = image_array - np.mean(image_array)

    # Apply Hann window to reduce boundary effects
    window_1d = np.hanning(IMAGE_SIZE)
    window_2d = np.outer(window_1d, window_1d)

    windowed_image = image_array * window_2d

    # 2D Fourier Transform
    fft_result = np.fft.fft2(windowed_image)

    # Move zero frequency to center
    fft_shifted = np.fft.fftshift(fft_result)

    # Power spectrum
    power_spectrum = np.abs(fft_shifted) ** 2

    # Frequency coordinates in cycles per pixel
    fy = np.fft.fftshift(
        np.fft.fftfreq(IMAGE_SIZE)
    )

    fx = np.fft.fftshift(
        np.fft.fftfreq(IMAGE_SIZE)
    )

    fx_grid, fy_grid = np.meshgrid(fx, fy)

    radial_frequency = np.sqrt(
        fx_grid ** 2 + fy_grid ** 2
    )

    total_energy = np.sum(power_spectrum)

    if total_energy <= 0:
        raise ValueError("Frequency spectrum has zero energy.")

    normalized_power = power_spectrum / total_energy

    # High-frequency and low-frequency energy
    high_mask = (
        radial_frequency >= HIGH_FREQUENCY_THRESHOLD
    )

    low_mask = (
        radial_frequency < HIGH_FREQUENCY_THRESHOLD
    )

    high_frequency_energy = np.sum(
        normalized_power[high_mask]
    )

    low_frequency_energy = np.sum(
        normalized_power[low_mask]
    )

    # Frequency centroid
    frequency_centroid = np.sum(
        radial_frequency * normalized_power
    )

    # Spectral entropy
    nonzero_power = normalized_power[
        normalized_power > 0
    ]

    spectral_entropy = -np.sum(
        nonzero_power * np.log2(nonzero_power)
    )

    # Normalize entropy by number of frequency bins
    max_entropy = np.log2(normalized_power.size)

    normalized_entropy = (
        spectral_entropy / max_entropy
        if max_entropy > 0
        else 0
    )

    # Radial frequency profile
    radial_edges = np.linspace(
        0,
        np.max(radial_frequency),
        RADIAL_BINS + 1
    )

    radial_profile = []

    for i in range(RADIAL_BINS):
        mask = (
            (radial_frequency >= radial_edges[i])
            & (radial_frequency < radial_edges[i + 1])
        )

        if np.any(mask):
            radial_profile.append(
                np.mean(normalized_power[mask])
            )
        else:
            radial_profile.append(0.0)

    features = {
        "high_frequency_energy_ratio": float(
            high_frequency_energy
        ),
        "low_frequency_energy_ratio": float(
            low_frequency_energy
        ),
        "frequency_centroid": float(
            frequency_centroid
        ),
        "frequency_spectral_entropy": float(
            normalized_entropy
        ),
    }

    return features, np.asarray(radial_profile)


# ============================================================
# 3. JPEG RECOMPRESSION ANALYSIS
# ============================================================

def calculate_jpeg_features(image, original_features):
    """
    Recompress the original image at different JPEG qualities.

    Measures:
        - Mean absolute pixel error
        - PSNR
        - Change in high-frequency energy
    """

    original = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    original_array = np.asarray(
        original,
        dtype=np.float32
    )

    results = []

    for quality in JPEG_QUALITIES:

        buffer = io.BytesIO()

        original.save(
            buffer,
            format="JPEG",
            quality=quality,
            optimize=False
        )

        buffer.seek(0)

        recompressed = Image.open(buffer).convert("RGB")

        recompressed_array = np.asarray(
            recompressed,
            dtype=np.float32
        )

        # Pixel-level difference
        difference = (
            original_array - recompressed_array
        )

        mae = float(
            np.mean(np.abs(difference))
        )

        mse = float(
            np.mean(difference ** 2)
        )

        if mse == 0:
            psnr = float("inf")
        else:
            psnr = float(
                10 * np.log10((255.0 ** 2) / mse)
            )

        # Frequency features after recompression
        compressed_features, _ = calculate_frequency_features(
            recompressed
        )

        hf_original = original_features[
            "high_frequency_energy_ratio"
        ]

        hf_compressed = compressed_features[
            "high_frequency_energy_ratio"
        ]

        hf_change = hf_compressed - hf_original

        results.append({
            "jpeg_quality": quality,
            "mae": mae,
            "mse": mse,
            "psnr_db": psnr,
            "original_high_frequency_energy": hf_original,
            "compressed_high_frequency_energy": hf_compressed,
            "high_frequency_energy_change": hf_change,
            "absolute_high_frequency_change": abs(hf_change),
        })

    return results


# ============================================================
# 4. LOAD EXISTING SAMPLE INDEX
# ============================================================

def load_sample_index():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Texture CSV not found: {INPUT_CSV}"
        )

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "image_id",
        "generator",
        "split",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in CSV: {missing}"
        )

    df = df.drop_duplicates(
        subset=["image_id", "split"]
    ).copy()

    df["image_id"] = df["image_id"].astype(str)
    df["split"] = df["split"].astype(str)

    print(f"Sample records loaded: {len(df):,}")

    return df


# ============================================================
# 5. RETRIEVE SELECTED IMAGES FROM HUGGING FACE
# ============================================================

def process_dataset_images(sample_df):

    frequency_records = []
    jpeg_records = []

    # Group target IDs by split
    targets_by_split = {}

    for split in sample_df["split"].unique():

        split_df = sample_df[
            sample_df["split"] == split
        ]

        targets_by_split[split] = {
            row["image_id"]: row["generator"]
            for _, row in split_df.iterrows()
        }

    processed_ids = set()

    total_expected = len(sample_df)

    print("\nConnecting to Hugging Face dataset...")
    print(f"Dataset: {DATASET_ID}")
    print(f"Configuration: {DATASET_CONFIG}")

    for split in targets_by_split:

        target_map = targets_by_split[split]

        if not target_map:
            continue

        print(
            f"\nProcessing split: {split} "
            f"| Target images: {len(target_map):,}"
        )

        dataset = load_dataset(
            DATASET_ID,
            DATASET_CONFIG,
            split=split,
            streaming=True
        )

        for item in tqdm(
            dataset,
            total=None,
            desc=f"Retrieving {split}"
        ):

            image_id = str(item.get("image_id", ""))

            if image_id not in target_map:
                continue

            if image_id in processed_ids:
                continue

            generator = target_map[image_id]

            try:

                image_data = item["image"]

                if isinstance(image_data, Image.Image):
                    image = image_data.convert("RGB")
                else:
                    image = Image.open(
                        image_data
                    ).convert("RGB")

                # Calculate frequency features
                features, radial_profile = (
                    calculate_frequency_features(image)
                )

                frequency_record = {
                    "image_id": image_id,
                    "generator": generator,
                    "split": split,
                    **features,
                }

                frequency_records.append(
                    frequency_record
                )

                # JPEG compression analysis
                jpeg_results = calculate_jpeg_features(
                    image,
                    features
                )

                for jpeg_result in jpeg_results:

                    jpeg_records.append({
                        "image_id": image_id,
                        "generator": generator,
                        "split": split,
                        **jpeg_result,
                    })

                processed_ids.add(image_id)

            except Exception as exc:

                print(
                    f"\nFailed image {image_id}: {exc}"
                )

            if len(processed_ids) % 500 == 0:
                print(
                    f"\nSuccessfully processed "
                    f"{len(processed_ids):,}/{total_expected:,}"
                )

            if len(processed_ids) == total_expected:
                break

        del dataset

    print("\nImage retrieval completed.")

    print(
        f"Successfully processed: "
        f"{len(processed_ids):,}/{total_expected:,}"
    )

    missing_ids = total_expected - len(processed_ids)

    print(f"Missing or failed images: {missing_ids:,}")

    frequency_df = pd.DataFrame(frequency_records)
    jpeg_df = pd.DataFrame(jpeg_records)

    if frequency_df.empty:
        raise RuntimeError(
            "No images were processed. "
            "Check Hugging Face access and image IDs."
        )

    # Save intermediate outputs
    frequency_path = OUTPUT_DIR / "frequency_features.csv"
    jpeg_path = OUTPUT_DIR / "jpeg_compression_features.csv"

    frequency_df.to_csv(
        frequency_path,
        index=False
    )

    jpeg_df.to_csv(
        jpeg_path,
        index=False
    )

    print(f"\nSaved: {frequency_path}")
    print(f"Saved: {jpeg_path}")

    return frequency_df, jpeg_df, missing_ids


# ============================================================
# 6. STATISTICAL ANALYSIS
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n = len(p_values)

    order = np.argsort(p_values)

    ranked_p = p_values[order]

    adjusted = ranked_p * n / np.arange(1, n + 1)

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)

    result[order] = adjusted

    return result


def cliffs_delta(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    # Chunked calculation avoids a large pairwise matrix
    greater = 0
    less = 0

    for value in x:

        greater += np.sum(value > y)
        less += np.sum(value < y)

    return (greater - less) / (len(x) * len(y))


def effect_magnitude(delta):

    magnitude = abs(delta)

    if magnitude < 0.147:
        return "Negligible"
    elif magnitude < 0.33:
        return "Small"
    elif magnitude < 0.474:
        return "Medium"
    else:
        return "Large"


def perform_statistical_analysis(df):

    records = []

    real_df = df[df["generator"] == "real"]

    for generator in GENERATOR_ORDER:

        if generator == "real":
            continue

        generated_df = df[
            df["generator"] == generator
        ]

        for feature in FREQUENCY_FEATURES:

            real_values = real_df[feature].dropna().values

            generated_values = (
                generated_df[feature].dropna().values
            )

            if (
                len(real_values) < 2
                or len(generated_values) < 2
            ):
                continue

            test_result = mannwhitneyu(
                real_values,
                generated_values,
                alternative="two-sided"
            )

            delta = cliffs_delta(
                real_values,
                generated_values
            )

            records.append({
                "generator": generator,
                "feature": feature,
                "real_median": float(
                    np.median(real_values)
                ),
                "generated_median": float(
                    np.median(generated_values)
                ),
                "cliffs_delta": float(delta),
                "effect_magnitude": effect_magnitude(delta),
                "p_value": float(test_result.pvalue),
            })

    result_df = pd.DataFrame(records)

    if not result_df.empty:

        result_df["p_value_adjusted"] = (
            benjamini_hochberg(
                result_df["p_value"].values
            )
        )

        result_df["significance"] = np.where(
            result_df["p_value_adjusted"] < 0.001,
            "***",
            np.where(
                result_df["p_value_adjusted"] < 0.01,
                "**",
                np.where(
                    result_df["p_value_adjusted"] < 0.05,
                    "*",
                    "ns"
                )
            )
        )

    output_path = (
        OUTPUT_DIR / "frequency_statistical_tests.csv"
    )

    result_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nStatistical report saved: {output_path}")

    return result_df


# ============================================================
# 7. PLOT 1: HIGH FREQUENCY ENERGY
# ============================================================

def plot_high_frequency_energy(df):

    summary = (
        df.groupby("generator")[
            "high_frequency_energy_ratio"
        ]
        .mean()
        .reindex(GENERATOR_ORDER)
    )

    plt.figure(figsize=(11, 6))

    summary.plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title(
        "Average High-Frequency Energy by Generator"
    )

    plt.xlabel("Generator")
    plt.ylabel("High-Frequency Energy Ratio")

    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "01_high_frequency_energy_by_generator.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# 8. PLOT 2: RADIAL FREQUENCY PROFILES
# ============================================================

def plot_radial_frequency_profiles(sample_df):

    """
    Retrieve a representative sample of images and calculate
    their average radial frequency profile.

    Uses a separate small streaming pass.
    """

    profiles = {}

    # Up to 100 images per generator
    sample_ids = {}

    for generator in GENERATOR_ORDER:

        ids = (
            sample_df[
                sample_df["generator"] == generator
            ]["image_id"]
            .head(100)
            .tolist()
        )

        sample_ids[generator] = set(ids)

    for split in sample_df["split"].unique():

        targets = set()

        for generator in GENERATOR_ORDER:
            split_ids = sample_df[
                (sample_df["generator"] == generator)
                & (sample_df["split"] == split)
            ]["image_id"].head(100)

            targets.update(split_ids.tolist())

        if not targets:
            continue

        dataset = load_dataset(
            DATASET_ID,
            DATASET_CONFIG,
            split=split,
            streaming=True
        )

        for item in dataset:

            image_id = str(item.get("image_id", ""))

            if image_id not in targets:
                continue

            generator = str(item.get("generator", ""))

            if image_id not in sample_ids.get(generator, set()):
                continue

            try:

                image = item["image"].convert("RGB")

                _, profile = calculate_frequency_features(
                    image
                )

                profiles.setdefault(
                    generator, []
                ).append(profile)

            except Exception:
                continue

            sample_ids[generator].discard(image_id)

            if all(
                len(v) == 0
                for v in sample_ids.values()
            ):
                break

        del dataset

    plt.figure(figsize=(11, 6))

    x = np.linspace(
        0,
        np.sqrt(0.5 ** 2 + 0.5 ** 2),
        RADIAL_BINS
    )

    for generator, values in profiles.items():

        if not values:
            continue

        mean_profile = np.mean(
            np.vstack(values),
            axis=0
        )

        plt.plot(
            x,
            mean_profile,
            label=f"{generator} (n={len(values)})"
        )

    plt.title(
        "Average Radial Frequency Spectrum by Generator"
    )

    plt.xlabel("Radial Spatial Frequency (cycles/pixel)")
    plt.ylabel("Mean Normalized Power")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "02_radial_frequency_profiles.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")

    return {
        generator: len(values)
        for generator, values in profiles.items()
    }


# ============================================================
# 9. PLOT 3: FREQUENCY FEATURE DISTRIBUTION
# ============================================================

def plot_frequency_distribution(df):

    plt.figure(figsize=(12, 7))

    sns.boxplot(
        data=df,
        x="generator",
        y="high_frequency_energy_ratio",
        order=GENERATOR_ORDER,
        showfliers=False
    )

    plt.title(
        "High-Frequency Energy Distribution by Generator"
    )

    plt.xlabel("Generator")
    plt.ylabel("High-Frequency Energy Ratio")

    plt.xticks(rotation=35, ha="right")

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "03_high_frequency_distribution.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# 10. PLOT 4: JPEG RECOMPRESSION MAE
# ============================================================

def plot_jpeg_mae(jpeg_df):

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=jpeg_df,
        x="generator",
        y="mae",
        hue="jpeg_quality",
        order=GENERATOR_ORDER,
        errorbar=None
    )

    plt.title(
        "Mean Pixel Error After JPEG Recompression"
    )

    plt.xlabel("Generator")
    plt.ylabel("Mean Absolute Pixel Error")

    plt.xticks(rotation=35, ha="right")

    plt.legend(title="JPEG Quality")

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "04_jpeg_recompression_mae.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# 11. PLOT 5: JPEG HIGH FREQUENCY CHANGE
# ============================================================

def plot_jpeg_frequency_change(jpeg_df):

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=jpeg_df,
        x="generator",
        y="absolute_high_frequency_change",
        hue="jpeg_quality",
        order=GENERATOR_ORDER,
        errorbar=None
    )

    plt.title(
        "High-Frequency Energy Change After JPEG Recompression"
    )

    plt.xlabel("Generator")
    plt.ylabel("Absolute Change in High-Frequency Energy")

    plt.xticks(rotation=35, ha="right")

    plt.legend(title="JPEG Quality")

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "05_jpeg_high_frequency_change.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# 12. PLOT 6: EFFECT SIZE HEATMAP
# ============================================================

def plot_effect_size_heatmap(stats_df):

    if stats_df.empty:
        return

    matrix = stats_df.pivot(
        index="generator",
        columns="feature",
        values="cliffs_delta"
    )

    plt.figure(figsize=(11, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(
        "Cliff's Delta: Real Images vs AI Generators"
    )

    plt.xlabel("Frequency Features")
    plt.ylabel("AI Generator")

    plt.tight_layout()

    path = (
        FIGURE_DIR
        / "06_frequency_effect_size_heatmap.png"
    )

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# 13. SUMMARY JSON
# ============================================================

def generate_summary(
    frequency_df,
    jpeg_df,
    stats_df,
    missing_count,
    radial_counts
):

    generator_summary = (
        frequency_df
        .groupby("generator")[FREQUENCY_FEATURES]
        .agg(["mean", "std", "median"])
        .round(6)
    )

    jpeg_summary = (
        jpeg_df
        .groupby(["generator", "jpeg_quality"])[
            [
                "mae",
                "psnr_db",
                "absolute_high_frequency_change"
            ]
        ]
        .mean()
        .round(6)
    )

    significant = (
        int(
            (
                stats_df["p_value_adjusted"] < 0.05
            ).sum()
        )
        if not stats_df.empty
        else 0
    )

    summary = {
        "dataset_id": DATASET_ID,
        "configuration": DATASET_CONFIG,
        "sample_size_requested": int(
            len(frequency_df) + missing_count
        ),
        "successfully_processed": int(
            len(frequency_df)
        ),
        "failed_or_missing": int(missing_count),
        "image_size_used": IMAGE_SIZE,
        "high_frequency_threshold_cycles_per_pixel": (
            HIGH_FREQUENCY_THRESHOLD
        ),
        "jpeg_qualities": JPEG_QUALITIES,
        "generator_distribution": {
            str(k): int(v)
            for k, v in frequency_df[
                "generator"
            ].value_counts().items()
        },
        "radial_profile_sample_counts": radial_counts,
        "generator_frequency_statistics": (
            generator_summary.to_dict()
        ),
        "jpeg_compression_statistics": (
            jpeg_summary.to_dict()
        ),
        "statistical_comparisons": int(
            len(stats_df)
        ),
        "significant_comparisons": significant,
    }

    path = (
        OUTPUT_DIR
        / "frequency_analysis_summary.json"
    )

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nSummary saved: {path}")


# ============================================================
# 14. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FREQUENCY-DOMAIN AND JPEG COMPRESSION ANALYSIS")
    print("=" * 75)

    sample_df = load_sample_index()

    frequency_df, jpeg_df, missing_count = (
        process_dataset_images(sample_df)
    )

    print("\nGenerating statistical comparisons...")

    stats_df = perform_statistical_analysis(
        frequency_df
    )

    print("\nGenerating plots...")

    plot_high_frequency_energy(frequency_df)

    radial_counts = plot_radial_frequency_profiles(
        sample_df
    )

    plot_frequency_distribution(frequency_df)

    plot_jpeg_mae(jpeg_df)

    plot_jpeg_frequency_change(jpeg_df)

    plot_effect_size_heatmap(stats_df)

    generate_summary(
        frequency_df,
        jpeg_df,
        stats_df,
        missing_count,
        radial_counts
    )

    print("\n" + "=" * 75)
    print("FREQUENCY AND COMPRESSION ANALYSIS COMPLETED")
    print("=" * 75)

    print(
        f"Successfully processed: {len(frequency_df):,}"
    )

    print(
        f"Failed or missing: {missing_count:,}"
    )

    print(
        f"Statistical comparisons: {len(stats_df)}"
    )

    print(f"\nData output: {OUTPUT_DIR}")
    print(f"Plot output: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
