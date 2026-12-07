
"""
Statistical significance and effect-size analysis
for texture and edge features.

Input:
    data/processed/texture_analysis/texture_features.csv

Outputs:
    data/processed/texture_analysis/statistical_analysis/
        texture_statistical_tests.csv
        texture_statistical_summary.json

    outputs/figures/eda/texture_analysis/statistics/
        01_real_vs_generator_distributions.png
        02_effect_size_heatmap.png
        03_pvalue_heatmap.png
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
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
    / "texture_analysis"
    / "statistical_analysis"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "eda"
    / "texture_analysis"
    / "statistics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

FEATURES = [
    "laplacian_variance",
    "edge_density_percent",
    "mean_gradient_magnitude",
    "local_texture_variation",
]

REAL_LABEL = "real"

GENERATORS = [
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]

SIGNIFICANCE_LEVEL = 0.05


# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------

def load_data():

    print("\nLoading texture feature dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["generator"] + FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["generator"] = (
        df["generator"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    print(f"Total records: {len(df):,}")

    print("\nGenerator distribution:")

    print(
        df["generator"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df


# ---------------------------------------------------------
# 4. BENJAMINI-HOCHBERG CORRECTION
# ---------------------------------------------------------

def benjamini_hochberg(p_values):

    """
    Adjust p-values using the Benjamini-Hochberg
    false discovery rate procedure.
    """

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    sorted_indices = np.argsort(p_values)

    sorted_p = p_values[sorted_indices]

    ranks = np.arange(1, n + 1)

    adjusted_sorted = (
        sorted_p * n / ranks
    )

    # Enforce monotonicity
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0,
        1
    )

    adjusted = np.empty(n)

    adjusted[sorted_indices] = adjusted_sorted

    return adjusted


# ---------------------------------------------------------
# 5. INTERPRET CLIFF'S DELTA
# ---------------------------------------------------------

def interpret_cliffs_delta(delta):

    """
    Interpret effect magnitude using conventional
    Cliff's delta thresholds.
    """

    magnitude = abs(delta)

    if magnitude < 0.147:
        return "Negligible"

    elif magnitude < 0.33:
        return "Small"

    elif magnitude < 0.474:
        return "Medium"

    return "Large"


# ---------------------------------------------------------
# 6. STATISTICAL TESTS
# ---------------------------------------------------------

def run_statistical_tests(df):

    print("\nRunning Mann-Whitney U tests...")

    results = []

    for generator in GENERATORS:

        generated_df = df[
            df["generator"] == generator
        ]

        real_df = df[
            df["generator"] == REAL_LABEL
        ]

        if generated_df.empty:
            print(
                f"WARNING: No records for {generator}"
            )
            continue

        for feature in FEATURES:

            real_values = (
                real_df[feature]
                .dropna()
                .to_numpy()
            )

            generated_values = (
                generated_df[feature]
                .dropna()
                .to_numpy()
            )

            if (
                len(real_values) == 0
                or len(generated_values) == 0
            ):
                continue

            # Two-sided Mann-Whitney U test.
            # U is reported for the real-image sample.
            test_result = mannwhitneyu(
                real_values,
                generated_values,
                alternative="two-sided",
                method="auto"
            )

            u_statistic = float(test_result.statistic)

            p_value = float(test_result.pvalue)

            # Cliff's delta:
            # Positive = real values tend to be higher.
            # Negative = generated values tend to be higher.
            cliffs_delta = (
                (2 * u_statistic)
                / (
                    len(real_values)
                    * len(generated_values)
                )
            ) - 1

            results.append({

                "generator": generator,

                "feature": feature,

                "real_sample_count": len(real_values),

                "generated_sample_count": len(
                    generated_values
                ),

                "real_mean": float(
                    np.mean(real_values)
                ),

                "generated_mean": float(
                    np.mean(generated_values)
                ),

                "real_median": float(
                    np.median(real_values)
                ),

                "generated_median": float(
                    np.median(generated_values)
                ),

                "mean_difference_real_minus_ai": float(
                    np.mean(real_values)
                    - np.mean(generated_values)
                ),

                "u_statistic": u_statistic,

                "p_value": p_value,

                "cliffs_delta": float(cliffs_delta),

                "effect_magnitude": interpret_cliffs_delta(
                    cliffs_delta
                ),

            })

            print(
                f"Completed: {generator:15s} | "
                f"{feature}"
            )

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError(
            "No statistical comparisons could be performed. "
            "Check generator labels and feature columns."
        )

    # Correct all 24 comparisons together.
    results_df["p_value_adjusted"] = (
        benjamini_hochberg(
            results_df["p_value"].values
        )
    )

    results_df["statistically_significant"] = (
        results_df["p_value_adjusted"]
        < SIGNIFICANCE_LEVEL
    )

    results_df["direction"] = np.where(
        results_df["cliffs_delta"] > 0,
        "Real values tend to be higher",
        np.where(
            results_df["cliffs_delta"] < 0,
            "AI values tend to be higher",
            "No directional difference"
        )
    )

    results_df["significance"] = np.where(
        results_df["p_value_adjusted"] < 0.001,
        "***",
        np.where(
            results_df["p_value_adjusted"] < 0.01,
            "**",
            np.where(
                results_df["p_value_adjusted"] < 0.05,
                "*",
                "Not significant"
            )
        )
    )

    return results_df


# ---------------------------------------------------------
# 7. SAVE RESULTS
# ---------------------------------------------------------

def save_results(results_df):

    output_csv = (
        OUTPUT_DIR
        / "texture_statistical_tests.csv"
    )

    results_df.to_csv(
        output_csv,
        index=False
    )

    summary = {

        "analysis": "Texture and Edge Statistical Analysis",

        "input_file": str(INPUT_FILE),

        "test": "Two-sided Mann-Whitney U test",

        "effect_size": "Cliff's delta",

        "multiple_testing_correction": (
            "Benjamini-Hochberg"
        ),

        "significance_level": SIGNIFICANCE_LEVEL,

        "total_comparisons": int(
            len(results_df)
        ),

        "significant_comparisons": int(
            results_df[
                "statistically_significant"
            ].sum()
        ),

        "results": results_df.to_dict(
            orient="records"
        )
    }

    output_json = (
        OUTPUT_DIR
        / "texture_statistical_summary.json"
    )

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nReports saved:")

    print(output_csv)

    print(output_json)


# ---------------------------------------------------------
# 8. DISTRIBUTION COMPARISON PLOTS
# ---------------------------------------------------------

def plot_distributions(df):

    print("\nGenerating distribution plots...")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(18, 12)
    )

    axes = axes.flatten()

    for index, feature in enumerate(FEATURES):

        ax = axes[index]

        plot_data = []

        labels = []

        for generator in [REAL_LABEL] + GENERATORS:

            values = (
                df.loc[
                    df["generator"] == generator,
                    feature
                ]
                .dropna()
                .to_numpy()
            )

            if len(values) == 0:
                continue

            plot_data.append(values)

            labels.append(generator)

        ax.boxplot(
            plot_data,
            tick_labels=labels,
            showfliers=False,
            patch_artist=False
        )

        ax.set_title(
            feature.replace("_", " ").title()
        )

        ax.set_xlabel("Image Category")

        ax.set_ylabel("Feature Value")

        ax.tick_params(
            axis="x",
            rotation=35
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    plt.suptitle(
        "Texture Feature Distributions: Real vs AI Generators",
        fontsize=16
    )

    plt.tight_layout()

    output_path = (
        FIGURE_DIR
        / "01_real_vs_generator_distributions.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(output_path)


# ---------------------------------------------------------
# 9. EFFECT SIZE HEATMAP
# ---------------------------------------------------------

def plot_effect_size_heatmap(results_df):

    matrix = results_df.pivot(
        index="generator",
        columns="feature",
        values="cliffs_delta"
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    image = ax.imshow(
        matrix.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(matrix.columns))
    )

    ax.set_xticklabels(
        [
            col.replace("_", "\n")
            for col in matrix.columns
        ]
    )

    ax.set_yticks(
        np.arange(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    ax.set_title(
        "Cliff's Delta: Real vs AI Generator"
    )

    ax.set_xlabel("Texture Features")

    ax.set_ylabel("AI Generator")

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Cliff's Delta"
    )

    plt.tight_layout()

    output_path = (
        FIGURE_DIR
        / "02_effect_size_heatmap.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(output_path)


# ---------------------------------------------------------
# 10. ADJUSTED P-VALUE HEATMAP
# ---------------------------------------------------------

def plot_pvalue_heatmap(results_df):

    matrix = results_df.pivot(
        index="generator",
        columns="feature",
        values="p_value_adjusted"
    )

    # -log10 transformation improves visibility
    values = -np.log10(
        np.maximum(matrix.values, 1e-300)
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    image = ax.imshow(
        values,
        cmap="YlOrRd",
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(matrix.columns))
    )

    ax.set_xticklabels(
        [
            col.replace("_", "\n")
            for col in matrix.columns
        ]
    )

    ax.set_yticks(
        np.arange(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    ax.set_title(
        "Adjusted P-values: Real vs AI Generator"
    )

    ax.set_xlabel("Texture Features")

    ax.set_ylabel("AI Generator")

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            p_value = matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{p_value:.2e}",
                ha="center",
                va="center",
                color="black",
                fontsize=8
            )

    fig.colorbar(
        image,
        ax=ax,
        label="-log10(adjusted p-value)"
    )

    plt.tight_layout()

    output_path = (
        FIGURE_DIR
        / "03_pvalue_heatmap.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(output_path)


# ---------------------------------------------------------
# 11. PRINT SUMMARY
# ---------------------------------------------------------

def print_summary(results_df):

    print("\n" + "=" * 75)

    print("STATISTICAL ANALYSIS SUMMARY")

    print("=" * 75)

    print(
        f"\nTotal comparisons: {len(results_df)}"
    )

    significant_count = int(
        results_df[
            "statistically_significant"
        ].sum()
    )

    print(
        f"Significant comparisons: "
        f"{significant_count}"
    )

    print(
        f"Non-significant comparisons: "
        f"{len(results_df) - significant_count}"
    )

    print("\nDetailed results:")

    display_columns = [
        "generator",
        "feature",
        "real_median",
        "generated_median",
        "cliffs_delta",
        "effect_magnitude",
        "p_value_adjusted",
        "significance"
    ]

    print(
        results_df[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\nInterpretation:")

    print(
        "Positive Cliff's delta: real-image feature values "
        "tend to be higher."
    )

    print(
        "Negative Cliff's delta: AI-image feature values "
        "tend to be higher."
    )

    print(
        "Adjusted p-value below 0.05: statistically "
        "significant difference."
    )

    print(
        "Statistical significance does not necessarily "
        "indicate a practically useful classifier."
    )


# ---------------------------------------------------------
# 12. MAIN
# ---------------------------------------------------------

def main():

    print("=" * 75)

    print("TEXTURE AND EDGE STATISTICAL ANALYSIS")

    print("=" * 75)

    df = load_data()

    results_df = run_statistical_tests(df)

    save_results(results_df)

    plot_distributions(df)

    plot_effect_size_heatmap(results_df)

    plot_pvalue_heatmap(results_df)

    print_summary(results_df)

    print("\n" + "=" * 75)

    print("STATISTICAL ANALYSIS COMPLETED")

    print("=" * 75)


if __name__ == "__main__":
    main()
