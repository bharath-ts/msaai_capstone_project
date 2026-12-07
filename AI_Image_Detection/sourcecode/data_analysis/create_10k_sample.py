
import csv
import random
import shutil
from pathlib import Path

from datasets import load_dataset, Image as HFImage


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"
CONFIGURATION = "default"

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "sampled_10k"
IMAGE_DIR = OUTPUT_DIR / "images"

GENERATORS = [
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]

SPLITS = ["train", "validation", "test"]

# Exact quotas: generator -> split -> sample count
QUOTAS = {
    "real": {
        "train": 1008, "validation": 207, "test": 214
    },
    "sd15": {
        "train": 1008, "validation": 207, "test": 214
    },
    "sdxl": {
        "train": 1008, "validation": 207, "test": 214
    },
    "flux_schnell": {
        "train": 1008, "validation": 207, "test": 214
    },
    "kandinsky22": {
        "train": 1008, "validation": 206, "test": 214
    },
    "pixart_sigma": {
        "train": 1008, "validation": 206, "test": 214
    },
    "wuerstchen": {
        "train": 1008, "validation": 206, "test": 214
    },
}

METADATA_FIELDS = [
    "image_id",
    "source_real_id",
    "label",
    "generator",
    "source_dataset",
    "split",
    "width",
    "height",
    "orig_width",
    "orig_height",
    "gen_model_id",
    "gen_steps",
    "gen_guidance",
    "gen_native_res",
    "seed",
    "pipeline_version",
    "sha256",
    "created_utc",
    "image_path",
]


# ---------------------------------------------------------
# HELPER: SAVE STREAMED IMAGE
# ---------------------------------------------------------

def save_image(image_data, destination):
    """
    Save an image returned by a Hugging Face Image feature
    configured with decode=False.
    """

    if not isinstance(image_data, dict):
        raise ValueError("Unexpected image data format.")

    image_bytes = image_data.get("bytes")
    image_path = image_data.get("path")

    if image_bytes is not None:
        destination.write_bytes(image_bytes)

    elif image_path and Path(image_path).is_file():
        shutil.copy2(image_path, destination)

    else:
        raise ValueError(
            f"Image bytes and accessible path are missing: {image_path}"
        )


# ---------------------------------------------------------
# MAIN SAMPLING FUNCTION
# ---------------------------------------------------------

def main():

    random_generator = random.Random(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    selected_records = []
    total_seen = 0

    print("=" * 65)
    print("CREATING STRATIFIED 10K IMAGE SAMPLE")
    print("=" * 65)

    for split in SPLITS:

        print(f"\nProcessing split: {split}")

        # Initialize independent reservoir for each generator
        reservoirs = {
            generator: []
            for generator in GENERATORS
        }

        seen_counts = {
            generator: 0
            for generator in GENERATORS
        }

        # Load only the requested split using streaming
        dataset = load_dataset(
            DATASET_ID,
            name=CONFIGURATION,
            split=split,
            streaming=True,
        )

        # Avoid decoding images until a record is selected
        dataset = dataset.cast_column(
            "image",
            HFImage(decode=False)
        )

        for row in dataset:

            total_seen += 1

            generator = row.get("generator")

            if generator not in GENERATORS:
                continue

            seen_counts[generator] += 1
            seen = seen_counts[generator]

            quota = QUOTAS[generator][split]

            if quota == 0:
                continue

            reservoir = reservoirs[generator]

            # Fill the reservoir initially
            if len(reservoir) < quota:
                slot = len(reservoir)

            else:
                # Standard reservoir sampling
                replacement_index = random_generator.randrange(seen)

                if replacement_index >= quota:
                    continue

                slot = replacement_index

            # Save selected image to disk immediately.
            # Replacement overwrites the previous slot image.
            destination_dir = (
                IMAGE_DIR / generator / split
            )

            destination_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = destination_dir / f"sample_{slot:05d}.png"

            save_image(row["image"], destination)

            metadata = {
                field: row.get(field)
                for field in METADATA_FIELDS
                if field != "image_path"
            }

            metadata["image_path"] = str(
                destination.relative_to(PROJECT_ROOT)
            )

            record = {
                "slot": slot,
                "metadata": metadata,
            }

            if len(reservoir) < quota:
                reservoir.append(record)
            else:
                reservoir[slot] = record

            if total_seen % 5000 == 0:
                print(
                    f"Records scanned across splits: {total_seen:,}"
                )

        # Validate actual available records against quotas
        print(f"\nResults for {split}:")

        for generator in GENERATORS:

            actual = len(reservoirs[generator])
            expected = QUOTAS[generator][split]
            available = seen_counts[generator]

            print(
                f"{generator:15s} "
                f"Available={available:6,d} "
                f"Selected={actual:5,d} "
                f"Expected={expected:5,d}"
            )

            if available < expected:
                raise RuntimeError(
                    f"Insufficient records for {generator}/{split}. "
                    f"Expected {expected}, found {available}."
                )

            if actual != expected:
                raise RuntimeError(
                    f"Sampling quota mismatch for {generator}/{split}."
                )

            for item in reservoirs[generator]:
                selected_records.append(item["metadata"])

    # -----------------------------------------------------
    # SAVE SAMPLE METADATA
    # -----------------------------------------------------

    metadata_path = OUTPUT_DIR / "sample_metadata.csv"

    with metadata_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=METADATA_FIELDS
        )

        writer.writeheader()
        writer.writerows(selected_records)

    # -----------------------------------------------------
    # FINAL VALIDATION
    # -----------------------------------------------------

    total_selected = len(selected_records)

    print("\n" + "=" * 65)
    print("SAMPLING COMPLETED")
    print("=" * 65)

    print(f"Total records selected : {total_selected:,}")
    print(f"Metadata file          : {metadata_path}")
    print(f"Image directory        : {IMAGE_DIR}")

    if total_selected != 10000:
        raise RuntimeError(
            f"Expected 10,000 records, selected {total_selected}."
        )

    print("\nGenerator-wise sample counts:")

    for generator in GENERATORS:
        count = sum(
            record["generator"] == generator
            for record in selected_records
        )

        print(f"{generator:15s}: {count:,}")

    print("\nSplit-wise sample counts:")

    for split in SPLITS:
        count = sum(
            record["split"] == split
            for record in selected_records
        )

        print(f"{split:15s}: {count:,}")

    print("\nAll sampling quotas validated successfully.")


if __name__ == "__main__":
    main()
