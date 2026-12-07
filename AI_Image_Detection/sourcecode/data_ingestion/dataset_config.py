
DATASET_ID = "Shanmuk4622/ai-image-detection-dataset"

PRIMARY_CONFIG = "default"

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

LABEL_MAP = {
    0: "real",
    1: "ai_generated",
}
