
import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
IMAGE_DIR = SAMPLE_DIR / "images"
METADATA_FILE = SAMPLE_DIR / "sample_metadata.csv"

print("=" * 65)
print("VERIFYING 10K SAMPLED DATASET")
print("=" * 65)

# Read metadata
with METADATA_FILE.open(
    "r",
    encoding="utf-8",
    newline=""
) as file:
    records = list(csv.DictReader(file))

print(f"\nMetadata records: {len(records):,}")

# Count images on disk
image_files = list(IMAGE_DIR.rglob("*.png"))

print(f"Image files found: {len(image_files):,}")

# Check expected count
assert len(records) == 10000, "Incorrect metadata count"
assert len(image_files) == 10000, "Incorrect image file count"

# Check image paths
missing_files = []

for record in records:
    image_path = PROJECT_ROOT / record["image_path"]

    if not image_path.is_file():
        missing_files.append(record["image_path"])

# Check generator distribution
generator_counts = Counter(
    record["generator"] for record in records
)

# Check split distribution
split_counts = Counter(
    record["split"] for record in records
)

print("\nGenerator distribution:")
for name, count in sorted(generator_counts.items()):
    print(f"{name:15s}: {count:,}")

print("\nSplit distribution:")
for name, count in sorted(split_counts.items()):
    print(f"{name:15s}: {count:,}")

print(f"\nMissing image files: {len(missing_files)}")

# Verify image file references
if missing_files:
    print("\nFirst missing paths:")
    for path in missing_files[:10]:
        print(path)

    raise RuntimeError("Some metadata image paths are missing.")

# Check unique image IDs
unique_ids = len({
    record["image_id"] for record in records
})

print(f"Unique image IDs: {unique_ids:,}")

assert unique_ids == 10000, "Duplicate image IDs detected"

print("\n" + "=" * 65)
print("10K SAMPLE VERIFICATION COMPLETED")
print("=" * 65)
