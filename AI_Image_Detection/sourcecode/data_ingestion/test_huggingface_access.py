
"""
Module: test_huggingface_access.py

Purpose:
    Verify connectivity and access to the
    Hugging Face AI image detection dataset.

    This script inspects dataset configurations
    and split metadata without downloading all images.
"""

from huggingface_hub import HfApi
from datasets import get_dataset_config_names
import traceback


DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"


def test_huggingface_connection():

    print("\nChecking Hugging Face connectivity...")

    try:
        api = HfApi()
        info = api.dataset_info(DATASET_ID)

        print("Hugging Face connection successful.")
        print(f"Dataset ID: {info.id}")
        print(f"Last modified: {info.last_modified}")

        return True

    except Exception as error:
        print(f"Connection failed: {error}")
        return False


def inspect_dataset_configurations():

    print("\nInspecting dataset configurations...")

    try:
        configurations = get_dataset_config_names(DATASET_ID)

        print("\nAvailable configurations:")

        for config in configurations:
            print(f" - {config}")

        return configurations

    except Exception as error:
        print(f"Configuration inspection failed: {error}")
        traceback.print_exc()
        return []


def main():

    print("=" * 60)
    print("HUGGING FACE DATASET ACCESS VERIFICATION")
    print("=" * 60)

    if not test_huggingface_connection():
        return

    configurations = inspect_dataset_configurations()

    print("\n" + "=" * 60)

    if configurations:
        print("Dataset access verification completed.")
    else:
        print("Dataset configuration inspection was unsuccessful.")

    print("=" * 60)


if __name__ == "__main__":
    main()
