from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image
from tqdm import tqdm
from torchvision.datasets import ImageFolder

from .class_cache import ImageNetRClassCache, filter_samples_by_wnids, find_imagefolder_root
from .image_transforms import TRANSFORM_NAMES, apply_transform


@dataclass
class GeneratedDatasetInfo:
    output_root: Path
    n_source_images: int
    transformations: list[str]
    severities: list[int]
    only_imagenet_r_classes: bool


class ControlDatasetBuilder:
    def __init__(
        self,
        clean_root: Path,
        output_root: Path,
        class_cache_path: Path | None = None,
        imagenet_r_root: Path | None = None,
        only_imagenet_r_classes: bool = True,
    ):
        self.clean_root = find_imagefolder_root(Path(clean_root), min_classes=100 if only_imagenet_r_classes else 1000)
        self.output_root = Path(output_root)
        self.class_cache_path = Path(class_cache_path) if class_cache_path is not None else None
        self.imagenet_r_root = Path(imagenet_r_root) if imagenet_r_root is not None else None
        self.only_imagenet_r_classes = only_imagenet_r_classes
        self.base = ImageFolder(str(self.clean_root))
        self.allowed_wnids = None
        if only_imagenet_r_classes:
            if self.class_cache_path is None:
                raise ValueError("class_cache_path is required when only_imagenet_r_classes=True")
            cache = ImageNetRClassCache(self.class_cache_path)
            self.allowed_wnids = set(cache.get_or_create(self.imagenet_r_root))

    def sample_indices(self, n_samples: int, seed: int) -> list[int]:
        indices = list(range(len(self.base)))
        if self.allowed_wnids is not None:
            indices = filter_samples_by_wnids(self.base, self.allowed_wnids)
        if n_samples and n_samples > 0:
            n = min(n_samples, len(indices))
            rng = random.Random(seed)
            indices = rng.sample(indices, n)
        rng = random.Random(seed)
        rng.shuffle(indices)
        return indices


    def _safe_stem(self, sample_path: str) -> str:
        p = Path(sample_path)
        return p.stem.replace("/", "_").replace("\\", "_")

    def generate(
        self,
        n_samples: int,
        seed: int = 123,
        transformations: Iterable[str] | str = "all",
        severities: Iterable[int] | int | str = "all",
        save_clean: bool = True,
        overwrite: bool = True,
    ) -> GeneratedDatasetInfo:
        if transformations == "all":
            transformations = TRANSFORM_NAMES
        elif isinstance(transformations, str):
            transformations = [transformations]
        else:
            transformations = list(transformations)

        if severities == "all":
            severities = [1, 2, 3, 4, 5]
        elif isinstance(severities, int):
            severities = [severities]
        else:
            severities = [int(s) for s in severities]

        for name in transformations:
            if name not in TRANSFORM_NAMES:
                raise ValueError(f"Unknown transformation: {name}")
        for sev in severities:
            if sev not in [1, 2, 3, 4, 5]:
                raise ValueError("severities must be in {1,2,3,4,5}")

        if overwrite and self.output_root.exists():
            shutil.rmtree(self.output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

        indices = self.sample_indices(n_samples, seed)
        manifest = []

        for idx in tqdm(indices, desc="Generating control dataset"):
            src_path, class_idx = self.base.samples[idx]
            wnid = self.base.classes[class_idx]
            img = Image.open(src_path).convert("RGB")
            stem = self._safe_stem(src_path)
            out_name = f"{stem}.jpg"

            if save_clean:
                clean_dir = self.output_root / "clean" / wnid
                clean_dir.mkdir(parents=True, exist_ok=True)
                img.save(clean_dir / out_name, quality=95)

            for transform_name in transformations:
                for severity in severities:
                    transformed = apply_transform(transform_name, img, severity, seed=seed + idx * 101 + severity * 17)
                    out_dir = self.output_root / transform_name / f"severity_{severity}" / wnid
                    out_dir.mkdir(parents=True, exist_ok=True)
                    transformed.save(out_dir / out_name, quality=95)

            manifest.append({"source_path": src_path, "wnid": wnid, "filename": out_name})

        metadata = {
            "seed": seed,
            "n_source_images": len(indices),
            "clean_root": str(self.clean_root),
            "output_root": str(self.output_root),
            "transformations": list(transformations),
            "severities": list(severities),
            "save_clean": save_clean,
            "only_imagenet_r_classes": self.only_imagenet_r_classes,
            "manifest": manifest,
        }
        with open(self.output_root / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


        return GeneratedDatasetInfo(
            output_root=self.output_root,
            n_source_images=len(indices),
            transformations=list(transformations),
            severities=list(severities),
            only_imagenet_r_classes=self.only_imagenet_r_classes,
        )
