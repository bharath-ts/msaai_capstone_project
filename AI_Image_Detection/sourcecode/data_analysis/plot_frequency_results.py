
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "frequency_analysis"
)

FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures"
    / "eda" / "frequency_analysis"
)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

ORDER = [
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]


def save_plot(filename):
    path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():

    print("Loading saved frequency analysis results...")

    frequency = pd.read_csv(
        DATA_DIR / "frequency_features.csv"
    )

    jpeg = pd.read_csv(
        DATA_DIR / "jpeg_compression_features.csv"
    )

    stats = pd.read_csv(
        DATA_DIR / "frequency_statistical_tests.csv"
    )

    # --------------------------------------------------------
    # 1. High-frequency energy by generator
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=frequency,
        x="generator",
        y="high_frequency_energy_ratio",
        order=ORDER,
        errorbar=None
    )

    plt.title("Average High-Frequency Energy by Generator")
    plt.xlabel("Generator")
    plt.ylabel("High-Frequency Energy Ratio")
    plt.xticks(rotation=35, ha="right")

    save_plot("01_high_frequency_energy_by_generator.png")

    # --------------------------------------------------------
    # 2. High-frequency energy distribution
    # --------------------------------------------------------

    plt.figure(figsize=(11, 6))

    sns.boxplot(
        data=frequency,
        x="generator",
        y="high_frequency_energy_ratio",
        order=ORDER,
        showfliers=False
    )

    plt.title("High-Frequency Energy Distribution by Generator")
    plt.xlabel("Generator")
    plt.ylabel("High-Frequency Energy Ratio")
    plt.xticks(rotation=35, ha="right")

    save_plot("03_high_frequency_distribution.png")

    # --------------------------------------------------------
    # 3. JPEG recompression MAE
    # --------------------------------------------------------

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=jpeg,
        x="generator",
        y="mae",
        hue="jpeg_quality",
        order=ORDER,
        errorbar=None
    )

    plt.title("Pixel Difference After JPEG Recompression")
    plt.xlabel("Generator")
    plt.ylabel("Mean Absolute Error")
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="JPEG Quality")

    save_plot("04_jpeg_recompression_mae.png")

    # --------------------------------------------------------
    # 4. JPEG high-frequency energy change
    # --------------------------------------------------------

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=jpeg,
        x="generator",
        y="absolute_high_frequency_change",
        hue="jpeg_quality",
        order=ORDER,
        errorbar=None
    )

    plt.title("High-Frequency Energy Change After JPEG Compression")
    plt.xlabel("Generator")
    plt.ylabel("Absolute High-Frequency Energy Change")
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="JPEG Quality")

    save_plot("05_jpeg_high_frequency_change.png")

    # --------------------------------------------------------
    # 5. Effect size heatmap
    # --------------------------------------------------------

    if not stats.empty:

        matrix = stats.pivot(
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

        plt.title("Cliff's Delta: Real vs AI Generators")
        plt.xlabel("Frequency Feature")
        plt.ylabel("AI Generator")

        save_plot("06_frequency_effect_size_heatmap.png")

    # --------------------------------------------------------
    # 6. Summary table
    # --------------------------------------------------------

    print("\nFrequency feature means by generator:")

    print(
        frequency.groupby("generator")[
            [
                "high_frequency_energy_ratio",
                "low_frequency_energy_ratio",
                "frequency_centroid",
                "frequency_spectral_entropy"
            ]
        ].mean().round(5)
    )

    print("\nJPEG compression summary:")

    print(
        jpeg.groupby(
            ["generator", "jpeg_quality"]
        )[
            ["mae", "psnr_db", "absolute_high_frequency_change"]
        ].mean().round(4)
    )

    print("\nStatistical comparison summary:")

    if "p_value_adjusted" in stats.columns:

        print(
            "Significant comparisons:",
            int((stats["p_value_adjusted"] < 0.05).sum())
        )

        print("Total comparisons:", len(stats))

    print("\nAll available plots generated without dataset retrieval.")


if __name__ == "__main__":
    main()
