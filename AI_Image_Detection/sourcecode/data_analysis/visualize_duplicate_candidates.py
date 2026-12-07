
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

CSV_FILE = SAMPLE_DIR / "integrity_reports" / "perceptual_duplicate_candidates.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda" / "perceptual_duplicates"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "05_candidate_image_comparison.png"


def main():

    with CSV_FILE.open("r", encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))

    fig, axes = plt.subplots(
        len(pairs), 2,
        figsize=(10, 5 * len(pairs))
    )

    if len(pairs) == 1:
        axes = [axes]

    for index, pair in enumerate(pairs):

        for col, suffix in enumerate(["1", "2"]):

            image_path = PROJECT_ROOT / pair[f"image_path_{suffix}"]

            with Image.open(image_path) as image:
                axes[index][col].imshow(image.convert("RGB"))

            axes[index][col].axis("off")

            axes[index][col].set_title(
                f"Pair {index + 1} | "
                f"{pair[f'generator_{suffix}']} | "
                f"{pair[f'split_{suffix}']}\n"
                f"ID: {pair[f'image_id_{suffix}']}",
                fontsize=10
            )

        fig.text(
            0.5,
            1 - (index + 0.5) / len(pairs),
            f"Hamming Distance: {pair['hamming_distance']}",
            ha="center",
            fontsize=10
        )

    plt.suptitle(
        "Visual Inspection of Perceptual Duplicate Candidates",
        fontsize=15
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(OUTPUT_FILE, dpi=250, bbox_inches="tight")
    plt.close()

    print("Contact sheet generated:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
