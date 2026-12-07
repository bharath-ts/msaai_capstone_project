
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

REPORT_DIR = SAMPLE_DIR / "integrity_reports"

SUMMARY_FILE = REPORT_DIR / "perceptual_duplicate_summary.json"

CANDIDATE_FILE = REPORT_DIR / "perceptual_duplicate_candidates.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda" / "perceptual_duplicates"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# LOAD RESULTS
# ---------------------------------------------------------

print("=" * 65)
print("GENERATING PERCEPTUAL DUPLICATE ANALYSIS PLOTS")
print("=" * 65)

with SUMMARY_FILE.open("r", encoding="utf-8") as file:
    summary = json.load(file)

df = pd.read_csv(CANDIDATE_FILE)

print(f"\nTotal images analyzed: {summary['total_images']:,}")
print(f"Candidate pairs: {summary['candidate_pairs']:,}")


# ---------------------------------------------------------
# PLOT 1: HAMMING DISTANCE DISTRIBUTION
# ---------------------------------------------------------

distance_counts = summary["hamming_distance_distribution"]

distances = [int(x) for x in distance_counts.keys()]
counts = list(distance_counts.values())

plt.figure(figsize=(8, 5))

plt.bar(distances, counts, width=0.6)

plt.title("Perceptual Duplicate Candidates - Hamming Distance")
plt.xlabel("Hamming Distance")
plt.ylabel("Number of Candidate Pairs")

plt.xticks(range(0, 9))
plt.grid(axis="y", alpha=0.3)

for x, y in zip(distances, counts):
    plt.text(x, y + 0.05, str(y), ha="center")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_hamming_distance_distribution.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# PLOT 2: GENERATOR-WISE CANDIDATE ANALYSIS
# ---------------------------------------------------------

if not df.empty:

    generator_categories = [
        "Same Generator",
        "Different Generators"
    ]

    generator_counts = [
        int((df["generator_1"] == df["generator_2"]).sum()),
        int((df["generator_1"] != df["generator_2"]).sum())
    ]

else:
    generator_categories = ["Same Generator", "Different Generators"]
    generator_counts = [0, 0]


plt.figure(figsize=(8, 5))

bars = plt.bar(
    generator_categories,
    generator_counts
)

plt.title("Candidate Pairs - Generator Relationship")
plt.xlabel("Generator Relationship")
plt.ylabel("Number of Candidate Pairs")

plt.grid(axis="y", alpha=0.3)

for bar, count in zip(bars, generator_counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        str(count),
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_generator_relationship.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# PLOT 3: DATASET SPLIT-WISE CANDIDATE ANALYSIS
# ---------------------------------------------------------

if not df.empty:

    split_categories = [
        "Same Split",
        "Different Splits"
    ]

    split_counts = [
        int((df["split_1"] == df["split_2"]).sum()),
        int((df["split_1"] != df["split_2"]).sum())
    ]

else:
    split_categories = ["Same Split", "Different Splits"]
    split_counts = [0, 0]


plt.figure(figsize=(8, 5))

bars = plt.bar(
    split_categories,
    split_counts
)

plt.title("Candidate Pairs - Dataset Split Relationship")
plt.xlabel("Dataset Split Relationship")
plt.ylabel("Number of Candidate Pairs")

plt.grid(axis="y", alpha=0.3)

for bar, count in zip(bars, split_counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        str(count),
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_split_relationship.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# PLOT 4: SUMMARY DASHBOARD
# ---------------------------------------------------------

total_images = summary["total_images"]
candidate_pairs = summary["candidate_pairs"]

very_high = summary["very_high_similarity_pairs"]
potential = summary["potential_similarity_pairs"]

cross_generator = summary["cross_generator_candidate_pairs"]
cross_split = summary["cross_split_candidate_pairs"]

fig, ax = plt.subplots(figsize=(10, 5))

ax.axis("off")

summary_text = (
    "PERCEPTUAL DUPLICATE ANALYSIS SUMMARY\n\n"
    f"Total Images Analyzed       : {total_images:,}\n"
    f"Candidate Pairs             : {candidate_pairs:,}\n"
    f"Very High Similarity (0-4)  : {very_high:,}\n"
    f"Potential Similarity (5-8)  : {potential:,}\n"
    f"Cross-Generator Pairs       : {cross_generator:,}\n"
    f"Cross-Split Pairs           : {cross_split:,}\n\n"
    "Method: Perceptual Hash (pHash)\n"
    "Distance Metric: Hamming Distance\n"
    "Screening Threshold: <= 8"
)

ax.text(
    0.05,
    0.95,
    summary_text,
    fontsize=14,
    verticalalignment="top",
    family="monospace"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_perceptual_analysis_summary.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# COMPLETION
# ---------------------------------------------------------

print("\nGenerated plots:")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(file)

print("\n" + "=" * 65)
print("PERCEPTUAL DUPLICATE PLOTS GENERATED")
print("=" * 65)
