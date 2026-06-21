from pathlib import Path


DATA_ROOT = Path(r"C:\Users\uikba\OneDrive\Masaüstü\dataset\lung_image_set")
OUTPUT_DIR = Path("outputs")

IMAGE_SIZE = 224
RANDOM_SEED = 42

CLASS_MAP = {
    "adenocarcinoma": "adenocarcinoma",
    "benign": "benign",
    "squamous_cell_carcinoma": "squamous_cell_carcinoma",
}

CLASS_NAMES = [
    "adenocarcinoma",
    "benign",
    "squamous_cell_carcinoma",
]
