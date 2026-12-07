
"""
Feature Correlation Analysis
AI-Generated Image Detection Capstone

Purpose:
1. Load existing numerical image features.
2. Merge feature tables using image_id.
3. Calculate Pearson and Spearman correlations.
4. Generate correlation heatmaps.
5. Save correlation matrices and feature data.

No image feature extraction is performed here.
Existing EDA outputs are reused.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXTURE_CSV = (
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
    / "correlation_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Existing feature CSV files
# --------------------------------------------------

# Add the actual paths of your existing RGB,
# brightness and contrast feature CSV files here.
# Do not add distribution-summary CSVs or plot files.

FEATURE_FILES = [
    TEXTURE_CSV,

    # Example:
    # PROJECT_ROOT / "data/processed/rgb_analysis/rgb_features.csv",
    # PROJECT_ROOT / "data/processed/brightness_analysis/brightness_features.csv",
]


# --------------------------------------------------
# 3. Columns excluded from correlation analysis
# --------------------------------------------------

NON_FEATURE_COLUMNS = {
    "image_id",
    "source_real_id",
    "generator",
    "source_dataset",
    "split",
    "label",
    "width",
    "height",
    "orig_width",
    "orig_height",
    "seed",
    "gen_steps",
    "gen_guidance",
    "gen_native_res",
    "created_utc",
    "sha256",
    "image_path"
}


# --------------------------------------------------
# 4. Load and merge feature CSV files
# --------------------------------------------------

def load_feature_data(files):

    merged_data = None

    for file_path in files:

        if not file_path.exists():
            print(f"WARNING: File not found: {file_path}")
            continue

        print(f"\nReading: {file_path.name}")

        df = pd.read_csv(file_path)

        if "image_id" not in df.columns:
            print("Skipping: image_id column not found.")
            continue

        # Retain numerical features and image identifier.
        numeric_columns = df.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        selected_columns = ["image_id"] + [
            col for col in numeric_columns
            if col.lower() not in NON_FEATURE_COLUMNS
        ]

        df = df[selected_columns].copy()

        # Avoid merging tables with no numerical features.
        if len(selected_columns) == 1:
            print("No numerical features found.")
            continue

        # Check for duplicate image identifiers.
        if df["image_id"].duplicated().any():
            raise ValueError(
                f"Duplicate image_id values in {file_path.name}"
            )

        if merged_data is None:
            merged_data = df
        else:
            merged_data = pd.merge(
                merged_data,
                df,
                on="image_id",
                how="inner"
            )

    if merged_data is None:
        raise ValueError("No valid feature CSV files were loaded.")

    return merged_data


# --------------------------------------------------
# 5. Identify numerical feature columns
# --------------------------------------------------

def get_feature_columns(df):

    feature_columns = [
        col for col in df.select_dtypes(
            include=[np.number]
        ).columns
        if col.lower() not in NON_FEATURE_COLUMNS
    ]

    if len(feature_columns) < 2:
        raise ValueError(
            "At least two numerical image features are required."
        )

    return feature_columns


# --------------------------------------------------
# 6. Generate correlation heatmap
# --------------------------------------------------

def save_heatmap(correlation_matrix, title, output_path):

    size = max(8, len(correlation_matrix.columns) * 0.9)

    fig, ax = plt.subplots(figsize=(size, size * 0.8))

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.columns)))

    ax.set_xticklabels(
        correlation_matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(correlation_matrix.columns)

    # Display correlation coefficients.
    for i in range(len(correlation_matrix)):
        for j in range(len(correlation_matrix)):

            value = correlation_matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation coefficient"
    )

    ax.set_title(title, fontsize=13)
    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved heatmap: {output_path.name}")


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

def main():

    print("=" * 60)
    print("IMAGE FEATURE CORRELATION ANALYSIS")
    print("=" * 60)

    data = load_feature_data(FEATURE_FILES)

    feature_columns = get_feature_columns(data)

    print("\nMerged dataset shape:", data.shape)

    print("\nNumerical image features:")
    for feature in feature_columns:
        print(" -", feature)

    # Handle missing and infinite feature values.
    features = data[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    print("\nMissing values per feature:")
    print(features.isnull().sum())

    # Pairwise correlation uses available observations.
    pearson_corr = features.corr(
        method="pearson",
        min_periods=2
    )

    spearman_corr = features.corr(
        method="spearman",
        min_periods=2
    )

    # Save correlation matrices.
    pearson_corr.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv"
    )

    spearman_corr.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    # Save merged numerical feature data.
    data[["image_id"] + feature_columns].to_csv(
        OUTPUT_DIR / "merged_image_features.csv",
        index=False
    )

    # Generate heatmaps.
    save_heatmap(
        pearson_corr,
        "Pearson Correlation - Image Features",
        OUTPUT_DIR / "pearson_correlation_heatmap.png"
    )

    save_heatmap(
        spearman_corr,
        "Spearman Correlation - Image Features",
        OUTPUT_DIR / "spearman_correlation_heatmap.png"
    )

    print("\n" + "=" * 60)
    print("PEARSON CORRELATION MATRIX")
    print("=" * 60)
    print(pearson_corr.round(3))

    print("\n" + "=" * 60)
    print("SPEARMAN CORRELATION MATRIX")
    print("=" * 60)
    print(spearman_corr.round(3))

    print("\nAnalysis completed.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
