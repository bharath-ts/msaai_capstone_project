
from datasets import load_dataset

DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"

CONFIGS = [
    "default",
    "real",
    "sd15",
    "sdxl",
    "flux_schnell",
    "kandinsky22",
    "pixart_sigma",
    "wuerstchen",
]

SPLITS = ["train", "validation", "test"]


def inspect_sample(config, split):

    print(f"\nConfiguration: {config} | Split: {split}")

    try:
        dataset = load_dataset(
            DATASET_ID,
            name=config,
            split=split,
            streaming=True
        )

        sample = next(iter(dataset))

        print("Image ID       :", sample.get("image_id"))
        print("Source ID      :", sample.get("source_real_id"))
        print("Label          :", sample.get("label"))
        print("Generator      :", sample.get("generator"))
        print("Source dataset :", sample.get("source_dataset"))
        print("Split          :", sample.get("split"))
        print("Image size     :", sample["image"].size)
        print("Image mode     :", sample["image"].mode)

    except StopIteration:
        print("No samples found.")

    except Exception as error:
        print("Inspection error:", error)


def main():

    print("=" * 65)
    print("GENERATOR AND SPLIT SAMPLE INSPECTION")
    print("=" * 65)

    for config in CONFIGS:
        for split in SPLITS:
            inspect_sample(config, split)


if __name__ == "__main__":
    main()
