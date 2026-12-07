
import csv
import json
import hashlib

from collections import Counter
from pathlib import Path

import imagehash
from PIL import Image


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

REPORT_DIR = SAMPLE_DIR / "integrity_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HASH_REPORT = REPORT_DIR / "perceptual_hashes.csv"
DUPLICATE_REPORT = REPORT_DIR / "perceptual_duplicate_candidates.csv"
SUMMARY_FILE = REPORT_DIR / "perceptual_duplicate_summary.json"

HASH_SIZE = 8
PHASH_THRESHOLD = 8


# ---------------------------------------------------------
# BK-TREE FOR EFFICIENT HASH COMPARISON
# ---------------------------------------------------------

class BKTree:

    def __init__(self):
        self.root = None

    @staticmethod
    def distance(hash1, hash2):
        return (hash1 ^ hash2).bit_count()

    def add(self, value, item):

        if self.root is None:
            self.root = {
                "value": value,
                "items": [item],
                "children": {}
            }
            return

        node = self.root

        while True:

            distance = self.distance(value, node["value"])

            if distance == 0:
                node["items"].append(item)
                return

            if distance not in node["children"]:
                node["children"][distance] = {
                    "value": value,
                    "items": [item],
                    "children": {}
                }
                return

            node = node["children"][distance]

    def search(self, query, max_distance):

        results = []

        if self.root is None:
            return results

        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = self.distance(query, node["value"])

            if distance <= max_distance:

                for item in node["items"]:
                    results.append((distance, item))

            lower = distance - max_distance
            upper = distance + max_distance

            for edge, child in node["children"].items():

                if lower <= edge <= upper:
                    stack.append(child)

        return results


# ---------------------------------------------------------
# MAIN FUNCTION
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("PERCEPTUAL DUPLICATE DETECTION - 10K SAMPLE")
    print("=" * 65)

    # Read sample metadata
    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        records = list(csv.DictReader(file))

    print(f"\nTotal sample images: {len(records):,}")

    tree = BKTree()

    hash_results = []
    duplicate_results = []

    distance_counts = Counter()

    # -----------------------------------------------------
    # PROCESS IMAGES
    # -----------------------------------------------------

    for index, record in enumerate(records, start=1):

        image_path = PROJECT_ROOT / record["image_path"]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            perceptual_hash = imagehash.phash(
                image,
                hash_size=HASH_SIZE
            )

        hash_value = int(str(perceptual_hash), 16)

        item = {
            "image_id": record["image_id"],
            "generator": record["generator"],
            "split": record["split"],
            "source_real_id": record.get("source_real_id"),
            "image_path": record["image_path"],
            "phash": str(perceptual_hash),
        }

        # Search previously processed images
        matches = tree.search(
            hash_value,
            PHASH_THRESHOLD
        )

        for distance, previous in matches:

            distance_counts[distance] += 1

            if distance <= 4:
                similarity_category = "Very high similarity"
            else:
                similarity_category = "Potential similarity"

            duplicate_results.append({

                "image_id_1": previous["image_id"],
                "image_id_2": item["image_id"],

                "generator_1": previous["generator"],
                "generator_2": item["generator"],

                "split_1": previous["split"],
                "split_2": item["split"],

                "source_real_id_1": previous["source_real_id"],
                "source_real_id_2": item["source_real_id"],

                "hamming_distance": distance,

                "similarity_category": similarity_category,

                "image_path_1": previous["image_path"],
                "image_path_2": item["image_path"],
            })

        # Insert current image into search tree
        tree.add(hash_value, item)

        hash_results.append(item)

        if index % 500 == 0:
            print(f"Processed {index:,}/{len(records):,} images")

    # -----------------------------------------------------
    # SAVE PERCEPTUAL HASHES
    # -----------------------------------------------------

    with HASH_REPORT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = list(hash_results[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(hash_results)

    # -----------------------------------------------------
    # SAVE DUPLICATE CANDIDATES
    # -----------------------------------------------------

    duplicate_fields = [
        "image_id_1",
        "image_id_2",
        "generator_1",
        "generator_2",
        "split_1",
        "split_2",
        "source_real_id_1",
        "source_real_id_2",
        "hamming_distance",
        "similarity_category",
        "image_path_1",
        "image_path_2",
    ]

    with DUPLICATE_REPORT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=duplicate_fields
        )

        writer.writeheader()
        writer.writerows(duplicate_results)

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    very_high = sum(
        row["hamming_distance"] <= 4
        for row in duplicate_results
    )

    potential = sum(
        5 <= row["hamming_distance"] <= 8
        for row in duplicate_results
    )

    cross_generator = sum(
        row["generator_1"] != row["generator_2"]
        for row in duplicate_results
    )

    cross_split = sum(
        row["split_1"] != row["split_2"]
        for row in duplicate_results
    )

    summary = {

        "total_images": len(records),

        "hash_algorithm": "Perceptual Hash (pHash)",

        "hash_size": HASH_SIZE,

        "hash_bits": HASH_SIZE * HASH_SIZE,

        "maximum_hamming_distance": PHASH_THRESHOLD,

        "candidate_pairs": len(duplicate_results),

        "very_high_similarity_pairs": very_high,

        "potential_similarity_pairs": potential,

        "cross_generator_candidate_pairs": cross_generator,

        "cross_split_candidate_pairs": cross_split,

        "hamming_distance_distribution": {
            str(key): value
            for key, value in sorted(distance_counts.items())
        },

        "interpretation": (
            "Perceptual hash candidates require visual review. "
            "They are not confirmed duplicates."
        )
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("PERCEPTUAL DUPLICATE ANALYSIS SUMMARY")
    print("=" * 65)

    print(f"Total images processed       : {len(records):,}")

    print(f"Candidate pairs              : {len(duplicate_results):,}")

    print(f"Very high similarity pairs   : {very_high:,}")

    print(f"Potential similarity pairs   : {potential:,}")

    print(f"Cross-generator pairs        : {cross_generator:,}")

    print(f"Cross-split pairs            : {cross_split:,}")

    print("\nHamming distance distribution:")

    for distance, count in sorted(distance_counts.items()):
        print(f"Distance {distance:2d}: {count:,}")

    print("\nReports saved:")
    print(HASH_REPORT)
    print(DUPLICATE_REPORT)
    print(SUMMARY_FILE)

    print("\nPERCEPTUAL DUPLICATE DETECTION COMPLETED")


if __name__ == "__main__":
    main()
