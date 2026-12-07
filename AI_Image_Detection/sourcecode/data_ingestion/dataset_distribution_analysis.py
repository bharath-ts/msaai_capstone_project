
"""
AI Image Detection Capstone
Dataset Distribution Analysis

Dataset:
    Shanmuk4622/ai-image-detection-dataset

Configuration:
    default

Processing:
    Streaming metadata analysis

Outputs:
    CSV reports
    JSON summary
    PNG visualizations

This script does not modify or clean the original dataset.
"""

import csv
import json

from pathlib import Path
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from tqdm import tqdm
from datasets import load_dataset, Image

from sourcecode.data_ingestion.dataset_config import (
    DATASET_ID,
    PRIMARY_CONFIG,
    SPLITS,
    LABEL_MAP,
)


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "distribution_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. DATASET LOADING
# =========================================================

def load_streaming_dataset(config, split):
    """
    Load a dataset split using Hugging Face streaming.

    Disable image decoding because this module analyzes
    metadata rather than image pixel content.
    """

    dataset = load_dataset(
        DATASET_ID,
        name=config,
        split=split,
        streaming=True,
    )

    dataset = dataset.cast_column(
        "image",
        Image(decode=False)
    )

    return dataset


# =========================================================
# 3. INITIALIZE ANALYSIS COUNTERS
# =========================================================

def initialize_counters():
    """
    Initialize counters for all distribution analyses.
    """

    return {
        "total_records": 0,

        "class": Counter(),

        "generator": Counter(),

        "split": Counter(),

        "class_split": Counter(),

        "generator_split": Counter(),

        "class_generator": Counter(),

        "dimensions": Counter(),

        "missing_label": 0,

        "missing_generator": 0,

        "missing_source_id": 0,

        "missing_dimensions": 0,

        "split_metadata_mismatch": 0,
    }


# =========================================================
# 4. RECORD-LEVEL DISTRIBUTION ANALYSIS
# =========================================================

def analyze_class_distribution(record, counters):
    """
    Count real and AI-generated images.
    """

    label = record.get("label")

    if label is None:
        counters["missing_label"] += 1
        return

    try:
        label = int(label)

    except (TypeError, ValueError):
        counters["missing_label"] += 1
        return

    if label not in LABEL_MAP:
        counters["missing_label"] += 1
        return

    counters["class"][label] += 1


def analyze_generator_distribution(record, counters):
    """
    Count images by generator.
    """

    generator = record.get("generator")

    if generator is None or str(generator).strip() == "":
        counters["missing_generator"] += 1
        return

    counters["generator"][generator] += 1


def analyze_split_distribution(record, actual_split, counters):
    """
    Count records using the split currently being processed.

    Also compare the embedded split metadata with the
    actual Hugging Face split.
    """

    counters["split"][actual_split] += 1

    metadata_split = record.get("split")

    if (
        metadata_split is not None
        and metadata_split != actual_split
    ):
        counters["split_metadata_mismatch"] += 1


def analyze_class_generator_split(record, actual_split, counters):
    """
    Analyze relationships between class, generator and split.
    """

    label = record.get("label")
    generator = record.get("generator")

    try:
        label = int(label)

    except (TypeError, ValueError):
        return

    if label not in LABEL_MAP:
        return

    if generator is None:
        return

    counters["class_split"][
        (label, actual_split)
    ] += 1

    counters["generator_split"][
        (generator, actual_split)
    ] += 1

    counters["class_generator"][
        (label, generator)
    ] += 1


# =========================================================
# 5. IMAGE DIMENSION DISTRIBUTION
# =========================================================

def analyze_image_dimensions(record, counters):
    """
    Analyze image width and height metadata.
    """

    width = record.get("width")
    height = record.get("height")

    try:
        width = int(width)
        height = int(height)

        if width > 0 and height > 0:

            counters["dimensions"][
                (width, height)
            ] += 1

        else:
            counters["missing_dimensions"] += 1

    except (TypeError, ValueError):
        counters["missing_dimensions"] += 1


# =========================================================
# 6. SOURCE IMAGE RELATIONSHIP ANALYSIS
# =========================================================

def analyze_source_relationships(
    record,
    actual_split,
    source_split_map,
    counters,
):
    """
    Track source_real_id across train, validation and test.

    A source ID appearing in multiple splits is flagged
    for further leakage investigation.
    """

    source_id = record.get("source_real_id")

    if source_id is None or str(source_id).strip() == "":
        counters["missing_source_id"] += 1
        return

    source_split_map[source_id].add(actual_split)


# =========================================================
# 7. PROCESS ONE RECORD
# =========================================================

def process_record(
    record,
    actual_split,
    counters,
    source_split_map,
):
    """
    Execute all record-level distribution functions.
    """

    counters["total_records"] += 1

    analyze_class_distribution(
        record,
        counters
    )

    analyze_generator_distribution(
        record,
        counters
    )

    analyze_split_distribution(
        record,
        actual_split,
        counters
    )

    analyze_class_generator_split(
        record,
        actual_split,
        counters
    )

    analyze_image_dimensions(
        record,
        counters
    )

    analyze_source_relationships(
        record,
        actual_split,
        source_split_map,
        counters,
    )


# =========================================================
# 8. PERCENTAGE CALCULATION
# =========================================================

def calculate_percentages(counter):
    """
    Calculate percentage distribution from a Counter.
    """

    total = sum(counter.values())

    percentages = {}

    for key, count in counter.items():

        percentages[key] = (
            round((count / total) * 100, 2)
            if total > 0
            else 0
        )

    return percentages


# =========================================================
# 9. SOURCE OVERLAP ANALYSIS
# =========================================================

def analyze_source_overlap(source_split_map):
    """
    Identify source IDs appearing in multiple splits.
    """

    overlap_rows = []

    for source_id, splits in source_split_map.items():

        if len(splits) > 1:

            overlap_rows.append({
                "source_real_id": source_id,
                "splits": ",".join(sorted(splits)),
                "number_of_splits": len(splits),
            })

    return overlap_rows


# =========================================================
# 10. GENERIC CSV WRITER
# =========================================================

def write_csv(filename, fieldnames, rows):
    """
    Write analysis results into CSV files.
    """

    filepath = OUTPUT_DIR / filename

    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Created:", filepath.name)


# =========================================================
# 11. GENERATE DISTRIBUTION REPORTS
# =========================================================

def generate_distribution_reports(
    counters,
    source_split_map,
):
    """
    Generate CSV reports for all distribution analyses.
    """

    # Class distribution
    class_rows = []

    for label, count in counters["class"].items():

        class_rows.append({
            "label": label,
            "class_name": LABEL_MAP[label],
            "count": count,
            "percentage": calculate_percentages(
                counters["class"]
            )[label],
        })

    write_csv(
        "class_distribution.csv",
        ["label", "class_name", "count", "percentage"],
        class_rows,
    )

    # Generator distribution
    generator_rows = []

    generator_percentages = calculate_percentages(
        counters["generator"]
    )

    for generator, count in counters["generator"].items():

        generator_rows.append({
            "generator": generator,
            "count": count,
            "percentage": generator_percentages[generator],
        })

    write_csv(
        "generator_distribution.csv",
        ["generator", "count", "percentage"],
        generator_rows,
    )

    # Split distribution
    split_rows = []

    split_percentages = calculate_percentages(
        counters["split"]
    )

    for split, count in counters["split"].items():

        split_rows.append({
            "split": split,
            "count": count,
            "percentage": split_percentages[split],
        })

    write_csv(
        "split_distribution.csv",
        ["split", "count", "percentage"],
        split_rows,
    )

    # Class versus split
    class_split_rows = []

    for (label, split), count in counters["class_split"].items():

        class_split_rows.append({
            "label": label,
            "class_name": LABEL_MAP[label],
            "split": split,
            "count": count,
        })

    write_csv(
        "class_split_distribution.csv",
        ["label", "class_name", "split", "count"],
        class_split_rows,
    )

    # Generator versus split
    generator_split_rows = []

    for (generator, split), count in counters[
        "generator_split"
    ].items():

        generator_split_rows.append({
            "generator": generator,
            "split": split,
            "count": count,
        })

    write_csv(
        "generator_split_distribution.csv",
        ["generator", "split", "count"],
        generator_split_rows,
    )

    # Class versus generator
    class_generator_rows = []

    for (label, generator), count in counters[
        "class_generator"
    ].items():

        class_generator_rows.append({
            "label": label,
            "class_name": LABEL_MAP[label],
            "generator": generator,
            "count": count,
        })

    write_csv(
        "class_generator_distribution.csv",
        ["label", "class_name", "generator", "count"],
        class_generator_rows,
    )

    # Image dimensions
    dimension_rows = []

    for (width, height), count in counters["dimensions"].items():

        dimension_rows.append({
            "width": width,
            "height": height,
            "count": count,
        })

    write_csv(
        "image_dimension_distribution.csv",
        ["width", "height", "count"],
        dimension_rows,
    )

    # Source overlap
    overlap_rows = analyze_source_overlap(
        source_split_map
    )

    write_csv(
        "source_split_overlap.csv",
        [
            "source_real_id",
            "splits",
            "number_of_splits",
        ],
        overlap_rows,
    )

    return overlap_rows


# =========================================================
# 12. VISUALIZATION FUNCTIONS
# =========================================================

def plot_distribution(counter, title, xlabel, filename):
    """
    Generate a reusable bar chart.
    """

    labels = [str(key) for key in counter.keys()]
    values = list(counter.values())

    plt.figure(figsize=(9, 5))

    plt.bar(labels, values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of Images")

    plt.xticks(rotation=40, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Created:", filename)


def generate_visualizations(counters):
    """
    Generate dataset distribution plots.
    """

    # Real vs AI
    class_labels = [
        LABEL_MAP[label]
        for label in counters["class"]
    ]

    class_values = list(counters["class"].values())

    plt.figure(figsize=(7, 5))

    plt.bar(class_labels, class_values)

    plt.title("Real vs AI-Generated Image Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=300,
    )

    plt.close()

    # Generator distribution
    plot_distribution(
        counters["generator"],
        "Image Distribution by Generator",
        "Generator",
        "generator_distribution.png",
    )

    # Split distribution
    plot_distribution(
        counters["split"],
        "Train, Validation and Test Distribution",
        "Dataset Split",
        "split_distribution.png",
    )

    # Image dimension distribution
    dimension_labels = {
        f"{width}x{height}": count
        for (width, height), count
        in counters["dimensions"].items()
    }

    plot_distribution(
        dimension_labels,
        "Image Dimension Distribution",
        "Image Dimensions",
        "image_dimension_distribution.png",
    )


# =========================================================
# 13. JSON SUMMARY
# =========================================================

def generate_summary(counters, overlap_rows):
    """
    Generate a machine-readable JSON summary.
    """

    summary = {
        "dataset_id": DATASET_ID,

        "configuration": PRIMARY_CONFIG,

        "total_records": counters["total_records"],

        "class_distribution": {
            LABEL_MAP[key]: value
            for key, value in counters["class"].items()
        },

        "class_percentages": {
            LABEL_MAP[key]: value
            for key, value in calculate_percentages(
                counters["class"]
            ).items()
        },

        "generator_distribution": dict(
            counters["generator"]
        ),

        "split_distribution": dict(
            counters["split"]
        ),

        "class_split_distribution": {
            f"{LABEL_MAP[label]}_{split}": count
            for (label, split), count
            in counters["class_split"].items()
        },

        "image_dimensions": {
            f"{width}x{height}": count
            for (width, height), count
            in counters["dimensions"].items()
        },

        "missing_metadata": {
            "label": counters["missing_label"],
            "generator": counters["missing_generator"],
            "source_real_id": counters["missing_source_id"],
            "dimensions": counters["missing_dimensions"],
        },

        "split_metadata_mismatches": (
            counters["split_metadata_mismatch"]
        ),

        "source_ids_across_multiple_splits": len(
            overlap_rows
        ),
    }

    filepath = OUTPUT_DIR / "distribution_summary.json"

    with open(filepath, "w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    print("Created:", filepath.name)


# =========================================================
# 14. PRINT SUMMARY
# =========================================================

def print_summary(counters, overlap_rows):
    """
    Display important distribution results.
    """

    print("\n" + "=" * 65)
    print("DATASET DISTRIBUTION SUMMARY")
    print("=" * 65)

    print("\nTotal records:", counters["total_records"])

    print("\nCLASS DISTRIBUTION")

    for label, count in counters["class"].items():

        print(
            f"{LABEL_MAP[label]:15s}: "
            f"{count:,} "
            f"({calculate_percentages(counters['class'])[label]}%)"
        )

    print("\nGENERATOR DISTRIBUTION")

    for generator, count in counters["generator"].items():

        print(f"{generator:20s}: {count:,}")

    print("\nSPLIT DISTRIBUTION")

    for split, count in counters["split"].items():

        print(f"{split:15s}: {count:,}")

    print("\nSOURCE IMAGE ANALYSIS")

    print(
        "Source IDs appearing across multiple splits:",
        len(overlap_rows)
    )

    print("\nMETADATA ISSUES IDENTIFIED")

    print("Missing labels:", counters["missing_label"])

    print(
        "Missing generators:",
        counters["missing_generator"]
    )

    print(
        "Missing source IDs:",
        counters["missing_source_id"]
    )

    print(
        "Missing image dimensions:",
        counters["missing_dimensions"]
    )

    print(
        "Split metadata mismatches:",
        counters["split_metadata_mismatch"]
    )


# =========================================================
# 15. MAIN WORKFLOW
# =========================================================

def main():

    print("=" * 65)
    print("DATASET DISTRIBUTION ANALYSIS")
    print("=" * 65)

    print("\nDataset:", DATASET_ID)
    print("Configuration:", PRIMARY_CONFIG)

    counters = initialize_counters()

    source_split_map = defaultdict(set)

    # Process train, validation and test independently.
    for split in SPLITS:

        print(f"\nLoading split: {split}")

        dataset = load_streaming_dataset(
            PRIMARY_CONFIG,
            split,
        )

        progress = tqdm(
            dataset,
            desc=f"Analyzing {split}",
            unit="images",
        )

        for record in progress:

            process_record(
                record,
                split,
                counters,
                source_split_map,
            )

            if counters["total_records"] % 5000 == 0:

                progress.set_postfix(
                    total=counters["total_records"]
                )

        print(f"Completed split: {split}")

    # Generate reports.
    overlap_rows = generate_distribution_reports(
        counters,
        source_split_map,
    )

    # Generate plots.
    generate_visualizations(counters)

    # Generate JSON.
    generate_summary(
        counters,
        overlap_rows,
    )

    # Display summary.
    print_summary(
        counters,
        overlap_rows,
    )

    print("\n" + "=" * 65)
    print("DISTRIBUTION ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nReports saved at:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
