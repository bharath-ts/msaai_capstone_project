
"""
Inspect the Hugging Face AI Image Detection Dataset.

This script checks dataset configurations, splits,
column names, labels, generators and one sample.

It uses streaming to avoid downloading the full dataset.
"""

from datasets import (
    get_dataset_config_names,
    get_dataset_split_names,
    load_dataset
)

DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"


def main():

    print("=" * 65)
    print("HUGGING FACE DATASET INSPECTION")
    print("=" * 65)

    # 1. Available configurations
    print("\n1. Dataset configurations")

    configs = get_dataset_config_names(DATASET_ID)

    for config in configs:
        print("-", config)

    # 2. Available splits
    print("\n2. Available splits")

    for config in configs:
        print(f"\nConfiguration: {config}")

        try:
            splits = get_dataset_split_names(
                DATASET_ID,
                config_name=config
            )

            print("Splits:", splits)

        except Exception as error:
            print("Could not retrieve splits:", error)

    # 3. Inspect default training data using streaming
    print("\n3. Inspecting default training data")

    dataset = load_dataset(
    DATASET_ID,
    name="default",
    split="train",
    streaming=True
)

    print("\nDataset features:")
    print(dataset.features)

    # 4. Read only one sample
    sample = next(iter(dataset))

    print("\n4. Sample metadata")

    for key, value in sample.items():

        if key == "image":
            print("image:", type(value))

            if value is not None:
                print("Image dimensions:", value.size)
                print("Image mode:", value.mode)

        else:
            print(f"{key}: {value}")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
