from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

from torchvision.datasets import ImageFolder

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def has_images(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(p.is_file() and p.suffix in IMAGE_EXTENSIONS for p in path.iterdir())



def class_dirs(path: Path) -> list[Path]:
    path = Path(path)
    if not path.exists():
        return []
    return sorted([p for p in path.iterdir() if p.is_dir() and has_images(p)])


def find_imagefolder_root(path: Path, min_classes: int = 1) -> Path:
    path = Path(path)
    candidates = [path]
    if path.exists():
        children = [p for p in path.iterdir() if p.is_dir()]
        candidates.extend(children)
        for child in children:
            candidates.extend([p for p in child.iterdir() if p.is_dir()])
    for candidate in candidates:
        if len(class_dirs(candidate)) >= min_classes:
            return candidate
    raise FileNotFoundError(f"No ImageFolder root with at least {min_classes} class folders found under {path}")


class ImageNetRClassCache:
    def __init__(self, cache_path: Path):
        self.cache_path = Path(cache_path)


    def exists(self) -> bool:
        return self.cache_path.exists()

    def save_from_imagenet_r(self, imagenet_r_root: Path, overwrite: bool = False) -> list[str]:
        if self.cache_path.exists() and not overwrite:
            return self.load()
        root = find_imagefolder_root(Path(imagenet_r_root), min_classes=100)
        dataset = ImageFolder(str(root))
        wnids = sorted(dataset.classes)
        payload = {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "source_root": str(root),
            "n_classes": len(wnids),
            "wnids": wnids,
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return wnids

    def load(self) -> list[str]:
        with open(self.cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        wnids = payload.get("wnids")
        if not isinstance(wnids, list) or not wnids:
            raise ValueError(f"Invalid ImageNet-R class cache: {self.cache_path}")
        return sorted(str(w) for w in wnids)

    def get_or_create(self, imagenet_r_root: Path | None = None) -> list[str]:
        if self.cache_path.exists():
            return self.load()
        if imagenet_r_root is None:
            raise FileNotFoundError(
                f"Class cache does not exist at {self.cache_path} and no ImageNet-R root was provided."
            )
        return self.save_from_imagenet_r(imagenet_r_root)



def filter_samples_by_wnids(dataset: ImageFolder, allowed_wnids: Iterable[str]) -> list[int]:
    allowed = set(allowed_wnids)
    return [i for i, (_, target) in enumerate(dataset.samples) if dataset.classes[target] in allowed]
