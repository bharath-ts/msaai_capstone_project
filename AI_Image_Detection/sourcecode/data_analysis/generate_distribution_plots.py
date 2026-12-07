
"""
Module: generate_distribution_plots.py

Purpose:
    Generate EDA plots from the existing distribution_summary.json.

Plots:
    1. Overall class distribution
    2. Generator-wise distribution
    3. Train / validation / test distribution
    4. Generator-versus-split heatmap (if detailed CSV exists)
    5. Image resolution distribution
    6. Data quality summary

Output:
    outputs/figures/eda/

All figures are saved at 300 DPI.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUMMARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "distribution_analysis"
    / "distribution_summary.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda"

# Optional file for generator-by-split counts.
GENERATOR_SPLIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "distribution_analysis"
    / "generator_split_distribution.csv"
)


# --------------------------------------------------
# 2. LOAD SUMMARY
# --------------------------------------------------

def load_summary():

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Distribution summary not found: {SUMMARY_FILE}"
        )

    with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
        summary = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    return summary


# --------------------------------------------------
# 3. SAVE FIGURE
# --------------------------------------------------

def save_plot(filename):

    output_path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generated: {output_path}")


# --------------------------------------------------
# 4. OVERALL CLASS DISTRIBUTION
# --------------------------------------------------

def plot_class_distribution(summary):

    distribution = summary["class_distribution"]

    labels = list(distribution.keys())
    values = list(distribution.values())

    plt.figure(figsize=(8, 6))

    plt.pie(
        values,
        labels=labels,
        autopct="%1.2f%%",
        startangle=90,
        counterclock=False
    )

    plt.title(
        "Overall Class Distribution",
        fontsize=15,
        fontweight="bold"
    )

    save_plot("01_class_distribution.png")


# --------------------------------------------------
# 5. GENERATOR-WISE DISTRIBUTION
# --------------------------------------------------

def plot_generator_distribution(summary):

    distribution = summary["generator_distribution"]

    generators = list(distribution.keys())
    counts = list(distribution.values())

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        generators,
        counts
    )

    plt.title(
        "Generator-wise Image Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Generator")
    plt.ylabel("Number of Images")

    plt.xticks(rotation=35, ha="right")

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for bar, count in zip(bars, counts):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    save_plot("02_generator_distribution.png")


# --------------------------------------------------
# 6. TRAIN / VALIDATION / TEST DISTRIBUTION
# --------------------------------------------------

def plot_split_distribution(summary):

    distribution = summary["class_split_distribution"]

    splits = ["train", "validation", "test"]

    real_counts = [
        distribution[f"real_{split}"]
        for split in splits
    ]

    fake_counts = [
        distribution[f"ai_generated_{split}"]
        for split in splits
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        splits,
        real_counts,
        label="Real"
    )

    plt.bar(
        splits,
        fake_counts,
        bottom=real_counts,
        label="AI-generated"
    )

    plt.title(
        "Dataset Split Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Images")

    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    save_plot("03_split_distribution.png")


# --------------------------------------------------
# 7. GENERATOR VERSUS SPLIT HEATMAP
# --------------------------------------------------

def plot_generator_split_heatmap():

    if not GENERATOR_SPLIT_FILE.exists():

        print(
            "\nSKIPPED: Generator-versus-split heatmap."
        )

        print(
            "Detailed generator/split counts are not "
            "available yet."
        )

        return

    df = pd.read_csv(GENERATOR_SPLIT_FILE)

    required_columns = {
        "generator",
        "split",
        "count"
    }

    if not required_columns.issubset(df.columns):

        print(
            "SKIPPED: Generator split CSV must contain "
            "generator, split and count columns."
        )

        return

    matrix = df.pivot(
        index="generator",
        columns="split",
        values="count"
    ).fillna(0)

    plt.figure(figsize=(9, 6))

    plt.imshow(
        matrix.values,
        aspect="auto"
    )

    plt.colorbar(label="Number of Images")

    plt.xticks(
        range(len(matrix.columns)),
        matrix.columns
    )

    plt.yticks(
        range(len(matrix.index)),
        matrix.index
    )

    for row in range(len(matrix.index)):
        for col in range(len(matrix.columns)):

            plt.text(
                col,
                row,
                f"{int(matrix.iloc[row, col]):,}",
                ha="center",
                va="center"
            )

    plt.title(
        "Generator-wise Split Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Dataset Split")
    plt.ylabel("Generator")

    save_plot("04_generator_split_heatmap.png")


# --------------------------------------------------
# 8. IMAGE RESOLUTION DISTRIBUTION
# --------------------------------------------------

def plot_image_resolution(summary):

    distribution = summary["image_dimensions"]

    dimensions = list(distribution.keys())
    counts = list(distribution.values())

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        dimensions,
        counts
    )

    plt.title(
        "Image Resolution Distribution",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Image Resolution")
    plt.ylabel("Number of Images")

    for bar, count in zip(bars, counts):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom"
        )

    plt.grid(axis="y", linestyle="--", alpha=0.4)

    save_plot("05_image_resolution.png")


# --------------------------------------------------
# 9. DATA QUALITY SUMMARY
# --------------------------------------------------

def plot_data_quality(summary):

    missing = summary["missing_metadata"]

    quality_metrics = {
        "Missing labels": missing["label"],
        "Missing generators": missing["generator"],
        "Missing source IDs": missing["source_real_id"],
        "Missing dimensions": missing["dimensions"],
        "Split mismatches": summary[
            "split_metadata_mismatches"
        ],
        "Cross-split source IDs": summary[
            "source_ids_across_multiple_splits"
        ]
    }

    names = list(quality_metrics.keys())
    values = list(quality_metrics.values())

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        names,
        values
    )

    plt.title(
        "Dataset Data Quality Checks",
        fontsize=15,
        fontweight="bold"
    )

    plt.ylabel("Number of Issues")
    plt.xticks(rotation=30, ha="right")

    max_value = max(values, default=0)

    plt.ylim(
        0,
        max(1, max_value * 1.25)
    )

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom"
        )

    plt.grid(axis="y", linestyle="--", alpha=0.4)

    save_plot("06_data_quality.png")


# --------------------------------------------------
# 10. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GENERATING DATASET DISTRIBUTION PLOTS")
    print("=" * 60)

    summary = load_summary()

    plot_class_distribution(summary)

    plot_generator_distribution(summary)

    plot_split_distribution(summary)

    plot_generator_split_heatmap()

    plot_image_resolution(summary)

    plot_data_quality(summary)

    print("\n" + "=" * 60)
    print("EDA PLOT GENERATION COMPLETED")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
