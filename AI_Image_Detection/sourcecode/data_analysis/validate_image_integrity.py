
import csv
import hashlib
import json

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"

METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

REPORT_DIR = SAMPLE_DIR / "integrity_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_REPORT = REPORT_DIR / "image_integrity_report.csv"
DUPLICATE_REPORT = REPORT_DIR / "exact_duplicates.csv"
SUMMARY_FILE = REPORT_DIR / "integrity_summary.json"

EXPECTED_WIDTH = 512
EXPECTED_HEIGHT = 512


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def expected_extension(image_format):

    extension_map = {
        "PNG": ".png",
        "JPEG": ".jpg",
        "JPG": ".jpg",
        "WEBP": ".webp",
        "BMP": ".bmp",
        "TIFF": ".tiff",
        "GIF": ".gif",
    }

    return extension_map.get(image_format, None)


# ---------------------------------------------------------
# MAIN VALIDATION
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("IMAGE INTEGRITY VALIDATION - 10K SAMPLE")
    print("=" * 65)

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        records = list(csv.DictReader(file))

    print(f"\nMetadata records: {len(records):,}")

    image_results = []

    format_counts = Counter()
    mode_counts = Counter()
    dimension_counts = Counter()

    sha_groups = defaultdict(list)

    corrupted_count = 0
    dimension_mismatch_count = 0
    extension_mismatch_count = 0
    decode_success_count = 0

    # -----------------------------------------------------
    # PROCESS EACH IMAGE
    # -----------------------------------------------------

    for index, record in enumerate(records, start=1):

        image_path = PROJECT_ROOT / record["image_path"]

        result = {
            "image_id": record["image_id"],
            "generator": record["generator"],
            "split": record["split"],
            "image_path": record["image_path"],
            "status": "OK",
            "format": None,
            "mode": None,
            "width": None,
            "height": None,
            "metadata_width": record.get("width"),
            "metadata_height": record.get("height"),
            "sha256": None,
            "dimension_mismatch": False,
            "extension_mismatch": False,
            "error": None,
        }

        try:

            # Verify image structure
            with Image.open(image_path) as image:
                image.verify()

            # Reopen and fully decode image
            with Image.open(image_path) as image:
                image.load()

                image_format = image.format
                image_mode = image.mode
                width, height = image.size

            decode_success_count += 1

            result["format"] = image_format
            result["mode"] = image_mode
            result["width"] = width
            result["height"] = height

            format_counts[image_format] += 1
            mode_counts[image_mode] += 1
            dimension_counts[f"{width}x{height}"] += 1

            # Check dimensions
            expected_width = int(record["width"])
            expected_height = int(record["height"])

            if (
                width != expected_width
                or height != expected_height
            ):
                result["dimension_mismatch"] = True
                dimension_mismatch_count += 1

            # Check extension against actual format
            correct_extension = expected_extension(image_format)

            if (
                correct_extension is not None
                and image_path.suffix.lower() != correct_extension
            ):
                result["extension_mismatch"] = True
                extension_mismatch_count += 1

            # Calculate exact file hash
            file_hash = calculate_sha256(image_path)

            result["sha256"] = file_hash

            sha_groups[file_hash].append({
                "image_id": record["image_id"],
                "generator": record["generator"],
                "split": record["split"],
                "image_path": record["image_path"],
            })

        except Exception as error:

            corrupted_count += 1
            result["status"] = "ERROR"
            result["error"] = str(error)

        image_results.append(result)

        if index % 500 == 0:
            print(f"Processed {index:,}/{len(records):,} images")

    # -----------------------------------------------------
    # EXACT DUPLICATE DETECTION
    # -----------------------------------------------------

    duplicate_groups = {
        file_hash: items
        for file_hash, items in sha_groups.items()
        if len(items) > 1
    }

    duplicate_image_count = sum(
        len(items) - 1
        for items in duplicate_groups.values()
    )

    with DUPLICATE_REPORT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "sha256",
            "image_id",
            "generator",
            "split",
            "image_path",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for file_hash, items in duplicate_groups.items():

            for item in items:

                writer.writerow({
                    "sha256": file_hash,
                    **item,
                })

    # -----------------------------------------------------
    # SAVE IMAGE REPORT
    # -----------------------------------------------------

    with IMAGE_REPORT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(image_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(image_results)

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    summary = {
        "total_images": len(records),
        "successfully_decoded": decode_success_count,
        "corrupted_or_unreadable": corrupted_count,
        "dimension_mismatches": dimension_mismatch_count,
        "extension_mismatches": extension_mismatch_count,
        "unique_sha256_hashes": len(sha_groups),
        "duplicate_hash_groups": len(duplicate_groups),
        "duplicate_images_beyond_first_copy": duplicate_image_count,
        "image_format_distribution": dict(format_counts),
        "image_mode_distribution": dict(mode_counts),
        "image_dimension_distribution": dict(dimension_counts),
        "expected_dimensions": f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT}",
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
    print("IMAGE INTEGRITY VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Total images                 : {len(records):,}")
    print(f"Successfully decoded         : {decode_success_count:,}")
    print(f"Corrupted/unreadable         : {corrupted_count:,}")
    print(f"Dimension mismatches         : {dimension_mismatch_count:,}")
    print(f"Extension mismatches         : {extension_mismatch_count:,}")
    print(f"Unique SHA-256 hashes        : {len(sha_groups):,}")
    print(f"Duplicate hash groups        : {len(duplicate_groups):,}")
    print(f"Duplicate images beyond copy : {duplicate_image_count:,}")

    print("\nImage format distribution:")
    for name, count in format_counts.items():
        print(f"{name:15s}: {count:,}")

    print("\nImage mode distribution:")
    for name, count in mode_counts.items():
        print(f"{name:15s}: {count:,}")

    print("\nImage dimensions:")
    for name, count in dimension_counts.items():
        print(f"{name:15s}: {count:,}")

    print("\nReports saved:")
    print(IMAGE_REPORT)
    print(DUPLICATE_REPORT)
    print(SUMMARY_FILE)

    print("\nIMAGE INTEGRITY VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
