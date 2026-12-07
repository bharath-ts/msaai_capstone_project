
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
)

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "texture_analysis"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "eda"
    / "texture_analysis"
)

FEATURE_REPORT = OUTPUT_DIR / "texture_features.csv"
SUMMARY_FILE = OUTPUT_DIR / "texture_analysis_summary.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Sobel gradient threshold used to identify edge pixels.
# This is a configurable threshold, not a universal constant.
EDGE_THRESHOLD = 50.0

PROGRESS_INTERVAL = 500


# =========================================================
# FEATURE CALCULATION
# =========================================================

def calculate_features(image_path):
    """
    Calculate image texture and edge features.

    Features:
        1. Laplacian variance
        2. Edge density percentage
        3. Mean Sobel gradient magnitude
        4. Local texture variation

    The image is converted to grayscale before calculation.
    """

    with Image.open(image_path) as image:
        gray = image.convert("L")

        pixels = np.asarray(
            gray,
            dtype=np.float32
        )

    if pixels.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    height, width = pixels.shape

    if height < 3 or width < 3:
        raise ValueError("Image dimensions must be at least 3x3.")

    # -----------------------------------------------------
    # 1. LAPLACIAN VARIANCE
    # -----------------------------------------------------
    #
    # Four-neighbour Laplacian:
    #
    #       0   1   0
    #       1  -4   1
    #       0   1   0
    #
    # Higher variance generally indicates more high-frequency
    # image detail and sharper intensity transitions.
    # -----------------------------------------------------

    center = pixels[1:-1, 1:-1]

    laplacian = (
        pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
        - 4.0 * center
    )

    laplacian_variance = float(
        np.var(laplacian)
    )

    # -----------------------------------------------------
    # 2. IMAGE GRADIENT - STANDARD SOBEL OPERATORS
    # -----------------------------------------------------
    #
    # Sobel X detects horizontal intensity changes.
    # Sobel Y detects vertical intensity changes.
    #
    # Both calculations use the interior pixels.
    # -----------------------------------------------------

    gx = (
        pixels[:-2, 2:]
        + 2.0 * pixels[1:-1, 2:]
        + pixels[2:, 2:]
        - pixels[:-2, :-2]
        - 2.0 * pixels[1:-1, :-2]
        - pixels[2:, :-2]
    )

    gy = (
        pixels[2:, :-2]
        + 2.0 * pixels[2:, 1:-1]
        + pixels[2:, 2:]
        - pixels[:-2, :-2]
        - 2.0 * pixels[:-2, 1:-1]
        - pixels[:-2, 2:]
    )

    gradient_magnitude = np.sqrt(
        gx ** 2 + gy ** 2
    )

    # -----------------------------------------------------
    # 3. EDGE DENSITY
    # -----------------------------------------------------
    #
    # An edge pixel is defined as a pixel whose Sobel
    # gradient magnitude exceeds EDGE_THRESHOLD.
    #
    # Edge density = (Number of edge pixels / Total pixels)
    #                * 100
    # -----------------------------------------------------

    edge_pixels = (
        gradient_magnitude > EDGE_THRESHOLD
    )

    edge_density = float(
        np.mean(edge_pixels) * 100.0
    )

    # -----------------------------------------------------
    # 4. MEAN GRADIENT MAGNITUDE
    # -----------------------------------------------------

    mean_gradient = float(
        np.mean(gradient_magnitude)
    )

    # -----------------------------------------------------
    # 5. LOCAL TEXTURE VARIATION
    # -----------------------------------------------------
    #
    # Calculate local standard deviation in a 3x3
    # neighbourhood.
    #
    # This is calculated independently from Sobel gradients.
    #
    # Local standard deviation:
    # sqrt(E[x^2] - E[x]^2)
    #
    # Reflect padding avoids artificial wraparound at
    # image boundaries.
    # -----------------------------------------------------

    padded = np.pad(
        pixels,
        pad_width=1,
        mode="reflect"
    )

    local_sum = np.zeros_like(
        pixels,
        dtype=np.float32
    )

    local_sum_squared = np.zeros_like(
        pixels,
        dtype=np.float32
    )

    for dy in range(3):
        for dx in range(3):

            neighbour = padded[
                dy:dy + height,
                dx:dx + width
            ]

            local_sum += neighbour

            local_sum_squared += (
                neighbour * neighbour
            )

    local_mean = local_sum / 9.0

    local_mean_squared = (
        local_sum_squared / 9.0
    )

    local_variance = (
        local_mean_squared - local_mean ** 2
    )

    # Numerical protection against tiny negative values.
    local_variance = np.maximum(
        local_variance,
        0.0
    )

    local_std = np.sqrt(local_variance)

    # Exclude the outer border for consistency with
    # the other feature calculations.
    local_texture_variation = float(
        np.mean(local_std[1:-1, 1:-1])
    )

    return {
        "laplacian_variance": laplacian_variance,
        "edge_density_percent": edge_density,
        "mean_gradient_magnitude": mean_gradient,
        "local_texture_variation": local_texture_variation,
    }


# =========================================================
# PLOT 1: LAPLACIAN VARIANCE
# =========================================================

def plot_laplacian_variance(df):

    plt.figure(figsize=(12, 7))

    df.boxplot(
        column="laplacian_variance",
        by="generator",
        grid=True,
        rot=30,
        showfliers=True
    )

    plt.title(
        "Laplacian Variance Distribution by Generator"
    )

    plt.suptitle("")

    plt.xlabel("Generator")
    plt.ylabel("Laplacian Variance")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "01_laplacian_variance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PLOT 2: EDGE DENSITY
# =========================================================

def plot_edge_density(df):

    edge_means = (
        df.groupby("generator")["edge_density_percent"]
        .mean()
        .sort_values()
    )

    plt.figure(figsize=(12, 7))

    bars = plt.bar(
        edge_means.index,
        edge_means.values
    )

    plt.title(
        "Average Edge Density by Generator"
    )

    plt.xlabel("Generator")
    plt.ylabel("Edge Density (%)")

    plt.xticks(rotation=30, ha="right")

    for bar, value in zip(bars, edge_means.values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "02_edge_density.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PLOT 3: GRADIENT MAGNITUDE
# =========================================================

def plot_gradient_magnitude(df):

    plt.figure(figsize=(12, 7))

    df.boxplot(
        column="mean_gradient_magnitude",
        by="generator",
        grid=True,
        rot=30,
        showfliers=True
    )

    plt.title(
        "Gradient Magnitude Distribution by Generator"
    )

    plt.suptitle("")

    plt.xlabel("Generator")
    plt.ylabel("Mean Gradient Magnitude")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "03_gradient_magnitude.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PLOT 4: LOCAL TEXTURE VARIATION
# =========================================================

def plot_local_texture_variation(df):

    texture_means = (
        df.groupby("generator")["local_texture_variation"]
        .mean()
        .sort_values()
    )

    plt.figure(figsize=(12, 7))

    bars = plt.bar(
        texture_means.index,
        texture_means.values
    )

    plt.title(
        "Average Local Texture Variation by Generator"
    )

    plt.xlabel("Generator")
    plt.ylabel("Local Texture Variation")

    plt.xticks(rotation=30, ha="right")

    for bar, value in zip(bars, texture_means.values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "04_local_texture_variation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# PLOT 5: FEATURE CORRELATION MATRIX
# =========================================================

def plot_feature_correlation(df):

    feature_columns = [
        "laplacian_variance",
        "edge_density_percent",
        "mean_gradient_magnitude",
        "local_texture_variation"
    ]

    correlation = df[
        feature_columns
    ].corr(method="pearson")

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    image = ax.imshow(
        correlation.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(feature_columns))
    )

    ax.set_yticks(
        range(len(feature_columns))
    )

    ax.set_xticklabels(
        feature_columns,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(
        feature_columns
    )

    ax.set_title(
        "Texture Feature Correlation Matrix"
    )

    # Display correlation values in each cell.
    for row in range(len(feature_columns)):
        for col in range(len(feature_columns)):

            value = correlation.iloc[row, col]

            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Pearson Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "05_texture_feature_correlation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return correlation


# =========================================================
# MAIN ANALYSIS
# =========================================================

def main():

    print("=" * 65)
    print("TEXTURE AND EDGE DISTRIBUTION ANALYSIS - 10K SAMPLE")
    print("=" * 65)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    metadata = pd.read_csv(
        METADATA_FILE
    )

    required_columns = [
        "image_id",
        "generator",
        "split",
        "image_path"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    print(
        f"\nTotal metadata records: {len(metadata):,}"
    )

    results = []

    failed_images = []

    # -----------------------------------------------------
    # PROCESS EACH IMAGE
    # -----------------------------------------------------

    for index, record in metadata.iterrows():

        image_path = (
            PROJECT_ROOT / str(record["image_path"])
        )

        try:

            features = calculate_features(
                image_path
            )

            result = {
                "image_id": record["image_id"],
                "generator": record["generator"],
                "split": record["split"],
                **features
            }

            results.append(result)

        except (
            OSError,
            ValueError,
            UnidentifiedImageError
        ) as error:

            failed_images.append({
                "image_id": record["image_id"],
                "image_path": str(image_path),
                "error": str(error)
            })

        if (index + 1) % PROGRESS_INTERVAL == 0:

            print(
                f"Processed {index + 1:,}/"
                f"{len(metadata):,} images"
            )

    # -----------------------------------------------------
    # CHECK RESULTS
    # -----------------------------------------------------

    if not results:
        raise RuntimeError(
            "No images were successfully processed."
        )

    df = pd.DataFrame(results)

    df.to_csv(
        FEATURE_REPORT,
        index=False,
        encoding="utf-8"
    )

    # Save failed image report if required.
    if failed_images:

        failed_report = (
            OUTPUT_DIR / "failed_images.csv"
        )

        pd.DataFrame(
            failed_images
        ).to_csv(
            failed_report,
            index=False,
            encoding="utf-8"
        )

    # -----------------------------------------------------
    # GENERATOR-WISE STATISTICS
    # -----------------------------------------------------

    feature_columns = [
        "laplacian_variance",
        "edge_density_percent",
        "mean_gradient_magnitude",
        "local_texture_variation"
    ]

    grouped = df.groupby("generator")[
        feature_columns
    ]

    mean_statistics = grouped.mean().round(4)

    std_statistics = grouped.std().round(4)

    print("\n" + "=" * 65)
    print("TEXTURE ANALYSIS SUMMARY")
    print("=" * 65)

    print(
        f"\nSuccessfully processed: {len(df):,}"
    )

    print(
        f"Failed images         : {len(failed_images):,}"
    )

    print(
        "\nGenerator-wise mean feature values:"
    )

    print(
        mean_statistics.to_string()
    )

    print(
        "\nGenerator-wise standard deviations:"
    )

    print(
        std_statistics.to_string()
    )

    # -----------------------------------------------------
    # GENERATE PLOTS
    # -----------------------------------------------------

    plot_laplacian_variance(df)

    plot_edge_density(df)

    plot_gradient_magnitude(df)

    plot_local_texture_variation(df)

    correlation = plot_feature_correlation(df)

    # -----------------------------------------------------
    # SAVE SUMMARY JSON
    # -----------------------------------------------------

    summary = {
        "total_metadata_records": int(len(metadata)),
        "successfully_processed": int(len(df)),
        "failed_images": int(len(failed_images)),
        "edge_threshold": EDGE_THRESHOLD,
        "gradient_method": "Standard 3x3 Sobel operators",
        "laplacian_method": "Four-neighbour Laplacian",
        "local_texture_method": (
            "Mean local standard deviation over 3x3 neighbourhoods"
        ),
        "generator_distribution": (
            df["generator"].value_counts().to_dict()
        ),
        "mean_feature_values_by_generator": (
            mean_statistics.to_dict()
        ),
        "std_feature_values_by_generator": (
            std_statistics.to_dict()
        ),
        "feature_correlation_matrix": (
            correlation.round(6).to_dict()
        )
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # DISPLAY OUTPUT LOCATIONS
    # -----------------------------------------------------

    print("\nReports saved:")
    print(FEATURE_REPORT)
    print(SUMMARY_FILE)

    if failed_images:
        print(
            OUTPUT_DIR / "failed_images.csv"
        )

    print("\nPlots saved:")

    plot_names = [
        "01_laplacian_variance.png",
        "02_edge_density.png",
        "03_gradient_magnitude.png",
        "04_local_texture_variation.png",
        "05_texture_feature_correlation.png"
    ]

    for plot_name in plot_names:
        print(FIGURE_DIR / plot_name)

    print("\nTEXTURE AND EDGE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
