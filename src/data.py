from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .config import CLASS_MAP, CLASS_NAMES, RANDOM_SEED


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class LungColonDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: Callable | None = None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def collect_samples(data_root: Path, max_per_class: int | None = None) -> list[tuple[Path, int]]:
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset path not found: {data_root}")

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    grouped: dict[str, list[Path]] = defaultdict(list)

    for folder in data_root.rglob("*"):
        if not folder.is_dir() or folder.name not in CLASS_MAP:
            continue

        class_name = CLASS_MAP[folder.name]
        image_paths = [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        grouped[class_name].extend(sorted(image_paths))

    samples: list[tuple[Path, int]] = []
    for class_name in CLASS_NAMES:
        paths = grouped[class_name]
        if max_per_class:
            paths = paths[:max_per_class]
        samples.extend((path, class_to_idx[class_name]) for path in paths)

    if not samples:
        raise RuntimeError(f"No images found under: {data_root}")

    return samples


def stratified_split(
    samples: list[tuple[Path, int]],
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    labels = [label for _, label in samples]
    train_val, test = train_test_split(
        samples,
        test_size=test_size,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    train_val_labels = [label for _, label in train_val]
    relative_val_size = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=RANDOM_SEED,
        stratify=train_val_labels,
    )
    return train, val, test
