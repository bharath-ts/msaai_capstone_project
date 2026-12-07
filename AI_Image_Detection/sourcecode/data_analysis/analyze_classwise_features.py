
"""
Class-wise Image Feature Analysis
AI-Generated Image Detection Capstone

Purpose:
1. Merge extracted image features with dataset labels.
2. Compare real and AI-generated image features.
3. Generate boxplots and distribution plots.
4. Perform Mann-Whitney U tests.
5. Calculate effect sizes.
6. Save descriptive statistics and statistical test results.

The script reuses existing feature and metadata CSV files.
It does not extract image features again.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "correlation_analysis"
    / "merged_image_features.csv"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sampled_10k"
    / "sample_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "classwise_feature_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Numerical image features
# --------------------------------------------------

FEATURES = [
    "laplacian_variance",
    "edge_density_percent",
    "mean_gradient_magnitude",
    "local_texture_variation"
]

FEATURE_LABELS = {
    "laplacian_variance": "Laplacian Variance",
    "edge_density_percent": "Edge Density (%)",
    "mean_gradient_magnitude": "Mean Gradient Magnitude",
    "local_texture_variation": "Local Texture Variation"
}


# --------------------------------------------------
# 3. Load and merge data
# --------------------------------------------------

def load_data():

    print("Loading image features...")
    features = pd.read_csv(FEATURE_FILE)

    print("Loading sample metadata...")
    metadata = pd.read_csv(METADATA_FILE)

    required_metadata = ["image_id", "label"]

    for column in required_metadata:
        if column not in metadata.columns:
            raise ValueError(
                f"Required metadata column missing: {column}"
            )

    for column in ["image_id"] + FEATURES:
        if column not in features.columns:
            raise ValueError(
                f"Required feature column missing: {column}"
            )

    # Retain only the required metadata.
    metadata = metadata[["image_id", "label"]].copy()

    # Check duplicate IDs before merging.
    if features["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in feature data.")

    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in metadata.")

    # Merge by image ID.
    data = pd.merge(
        features,
        metadata,
        on="image_id",
        how="inner",
        validate="one_to_one"
    )

    if len(data) != len(features):
        raise ValueError(
            "Some feature records did not match metadata. "
            "Check image IDs before continuing."
        )

    data["label"] = pd.to_numeric(
        data["label"],
        errors="raise"
    )

    if not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected label values. Expected 0 and 1.")

    data["class_name"] = data["label"].map({
        0: "Real",
        1: "AI-generated"
    })

    # Check for missing and infinite feature values.
    data[FEATURES] = data[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    print("\nMerged dataset shape:", data.shape)
    print("\nClass distribution:")
    print(data["class_name"].value_counts())

    print("\nMissing feature values:")
    print(data[FEATURES].isnull().sum())

    return data


# --------------------------------------------------
# 4. Descriptive statistics
# --------------------------------------------------

def calculate_descriptive_statistics(data):

    summary = data.groupby("class_name")[FEATURES].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )

    summary.to_csv(
        OUTPUT_DIR / "classwise_descriptive_statistics.csv"
    )

    print("\nCLASS-WISE DESCRIPTIVE STATISTICS")
    print(summary.round(4))

    return summary


# --------------------------------------------------
# 5. Mann-Whitney U test and effect sizes
# --------------------------------------------------

def calculate_statistics(data):

    results = []

    real_data = data[data["label"] == 0]
    ai_data = data[data["label"] == 1]

    for feature in FEATURES:

        real_values = real_data[feature].dropna().values
        ai_values = ai_data[feature].dropna().values

        # Non-parametric comparison of the two groups.
        test = mannwhitneyu(
            real_values,
            ai_values,
            alternative="two-sided"
        )

        n_real = len(real_values)
        n_ai = len(ai_values)

        # Rank-biserial correlation effect size.
        rank_biserial = (
            (2 * test.statistic) / (n_real * n_ai)
        ) - 1

        # Difference in group means, standardized
        # by pooled within-group standard deviation.
        pooled_std = np.sqrt(
            (
                (n_real - 1) * np.var(real_values, ddof=1)
                + (n_ai - 1) * np.var(ai_values, ddof=1)
            )
            / (n_real + n_ai - 2)
        )

        if pooled_std > 0:
            cohens_d = (
                np.mean(ai_values) - np.mean(real_values)
            ) / pooled_std
        else:
            cohens_d = np.nan

        results.append({
            "feature": feature,
            "real_count": n_real,
            "ai_count": n_ai,
            "real_mean": np.mean(real_values),
            "ai_mean": np.mean(ai_values),
            "real_median": np.median(real_values),
            "ai_median": np.median(ai_values),
            "mann_whitney_U": test.statistic,
            "p_value": test.pvalue,
            "rank_biserial_correlation": rank_biserial,
            "cohens_d": cohens_d
        })

    results_df = pd.DataFrame(results)

    # Holm correction for the four simultaneous tests.
    order = np.argsort(results_df["p_value"].values)
    adjusted = np.empty(len(results_df))
    running_max = 0.0
    m = len(results_df)

    for rank, index in enumerate(order):
        corrected = (m - rank) * results_df.loc[index, "p_value"]
        running_max = max(running_max, corrected)
        adjusted[index] = min(running_max, 1.0)

    results_df["holm_adjusted_p_value"] = adjusted

    results_df["significant_at_0.05"] = (
        results_df["holm_adjusted_p_value"] < 0.05
    )

    results_df.to_csv(
        OUTPUT_DIR / "classwise_statistical_tests.csv",
        index=False
    )

    print("\nSTATISTICAL TEST RESULTS")
    print(results_df.round(5).to_string(index=False))

    return results_df


# --------------------------------------------------
# 6. Generate boxplots
# --------------------------------------------------

def generate_boxplots(data):

    for feature in FEATURES:

        real_values = data.loc[
            data["label"] == 0, feature
        ].dropna()

        ai_values = data.loc[
            data["label"] == 1, feature
        ].dropna()

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.boxplot(
            [real_values, ai_values],
            tick_labels=["Real", "AI-generated"],
            showfliers=False
        )

        ax.set_title(
            f"Class-wise Comparison: "
            f"{FEATURE_LABELS[feature]}"
        )

        ax.set_ylabel(FEATURE_LABELS[feature])
        ax.set_xlabel("Image Class")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"{feature}_boxplot.png",
            dpi=300
        )

        plt.close(fig)


# --------------------------------------------------
# 7. Generate distribution plots
# --------------------------------------------------

def generate_distribution_plots(data):

    for feature in FEATURES:

        real_values = data.loc[
            data["label"] == 0, feature
        ].dropna()

        ai_values = data.loc[
            data["label"] == 1, feature
        ].dropna()

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.hist(
            real_values,
            bins=40,
            density=True,
            alpha=0.55,
            label="Real"
        )

        ax.hist(
            ai_values,
            bins=40,
            density=True,
            alpha=0.55,
            label="AI-generated"
        )

        ax.set_title(
            f"Feature Distribution: {FEATURE_LABELS[feature]}"
        )

        ax.set_xlabel(FEATURE_LABELS[feature])
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"{feature}_distribution.png",
            dpi=300
        )

        plt.close(fig)


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

def main():

    print("=" * 65)
    print("CLASS-WISE IMAGE FEATURE ANALYSIS")
    print("=" * 65)

    data = load_data()

    calculate_descriptive_statistics(data)

    calculate_statistics(data)

    generate_boxplots(data)

    generate_distribution_plots(data)

    print("\nAnalysis completed successfully.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
