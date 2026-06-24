from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from . import config
from .class_cache import find_imagefolder_root


class ResNet50Wrapper(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet50(weights=weights)
        self.feature_dim = self.model.fc.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        x = m.avgpool(x)
        return torch.flatten(x, 1)


class SSLHead(nn.Module):
    def __init__(self, in_dim: int = 2048, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def eval_transform():
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
    ])


def ssl_transform_tensor(img: torch.Tensor) -> torch.Tensor:
    from torchvision.transforms import functional as TF
    from torchvision.transforms import InterpolationMode
    i, j, h, w = transforms.RandomResizedCrop.get_params(
        img,
        scale=(0.08, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
    )
    img = TF.resized_crop(
        img,
        i,
        j,
        h,
        w,
        size=[config.IMAGE_SIZE, config.IMAGE_SIZE],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    if random.random() < 0.5:
        img = TF.hflip(img)
    angle = random.uniform(-90.0, 90.0)
    img = TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
    return img.clamp(0.0, 1.0)


def tensor_views(x: torch.Tensor, num_views: int = config.NUM_SSL_VIEWS) -> list[torch.Tensor]:
    return [torch.stack([ssl_transform_tensor(img) for img in x], dim=0) for _ in range(num_views)]


def contrastive_loss(z: torch.Tensor, sample_ids: torch.Tensor, temperature: float = config.SSL_TEMPERATURE) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    logits = z @ z.t()
    logits = logits / temperature
    n = logits.shape[0]
    device = logits.device
    self_mask = torch.eye(n, dtype=torch.bool, device=device)
    positive_mask = sample_ids[:, None].eq(sample_ids[None, :]) & ~self_mask
    logits = logits.masked_fill(self_mask, -torch.finfo(logits.dtype).max)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_log_prob = log_prob.masked_fill(~positive_mask, 0.0)
    positives_per_row = positive_mask.sum(dim=1)
    valid = positives_per_row > 0
    loss_per_row = -positive_log_prob.sum(dim=1) / positives_per_row.clamp_min(1)
    return loss_per_row[valid].mean()


def ssl_loss_on_raw(backbone: nn.Module, ssl_head: nn.Module, raw_images: torch.Tensor) -> torch.Tensor:
    views = tensor_views(raw_images, config.NUM_SSL_VIEWS)
    images = torch.cat(views, dim=0)
    sample_ids = torch.arange(raw_images.shape[0], device=raw_images.device).repeat(len(views))
    features = backbone.forward_features(imagenet_normalize(images))
    z = ssl_head(features)
    return contrastive_loss(z, sample_ids, config.SSL_TEMPERATURE)


def ssl_loss_with_seed(backbone: nn.Module, ssl_head: nn.Module, raw_images: torch.Tensor, seed: int) -> torch.Tensor:
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    loss = ssl_loss_on_raw(backbone, ssl_head, raw_images)
    random.setstate(py_state)
    torch.random.set_rng_state(torch_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return loss


class SSLLossEvaluator:
    def __init__(
        self,
        ssl_checkpoint: Path = config.SSL_CHECKPOINT,
        batch_size: int = config.BATCH_SIZE,
        num_workers: int = config.NUM_WORKERS,
        repeats_per_batch: int = 3,
        device: str | None = None,
    ):
        self.ssl_checkpoint = Path(ssl_checkpoint)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.repeats_per_batch = repeats_per_batch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = self._load_backbone()
        self.ssl_head = self._load_ssl_head()

    def _load_backbone(self):
        backbone = ResNet50Wrapper(pretrained=True).to(self.device)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        return backbone

    def _load_ssl_head(self):
        ssl_head = SSLHead(config.FEATURE_DIM, config.SSL_HIDDEN_DIM, config.SSL_DIM).to(self.device)
        checkpoint = torch.load(self.ssl_checkpoint, map_location=self.device)
        if isinstance(checkpoint, dict) and "ssl_head" in checkpoint:
            state_dict = checkpoint["ssl_head"]
        elif isinstance(checkpoint, dict):
            keys = list(checkpoint.keys())
            if len(keys) == 1:
                state_dict = checkpoint[keys[0]]
            else:
                raise KeyError(f"Could not infer SSL checkpoint key. Found keys: {keys}")
        else:
            state_dict = checkpoint
        ssl_head.load_state_dict(state_dict)
        ssl_head.eval()
        for p in ssl_head.parameters():
            p.requires_grad_(False)
        return ssl_head

    def make_loader(self, root: Path, shuffle: bool = False):
        root = find_imagefolder_root(Path(root), min_classes=1)
        dataset = datasets.ImageFolder(str(root), transform=eval_transform())
        kwargs = {
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "num_workers": self.num_workers,
            "pin_memory": self.device.type == "cuda",
            "drop_last": True,
        }
        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2
        return DataLoader(dataset, **kwargs)

    @torch.no_grad()
    def evaluate_root(self, root: Path, seed: int = 123, max_batches: int | None = None) -> dict:
        loader = self.make_loader(root, shuffle=False)
        losses = []
        for batch_idx, (images, _) in enumerate(tqdm(loader, desc=f"SSL loss: {Path(root).name}")):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(self.device, non_blocking=True)
            batch_losses = []
            for r in range(self.repeats_per_batch):
                loss = ssl_loss_with_seed(self.backbone, self.ssl_head, images, seed=seed + batch_idx * 1000 + r)
                batch_losses.append(float(loss.item()))
            losses.append(sum(batch_losses) / len(batch_losses))
        if not losses:
            raise ValueError(f"No batches evaluated for {root}")
        t = torch.tensor(losses)
        return {
            "root": str(root),
            "n_batches": len(losses),
            "mean_loss": float(t.mean().item()),
            "std_loss": float(t.std(unbiased=False).item()),
            "min_loss": float(t.min().item()),
            "max_loss": float(t.max().item()),
        }

    def evaluate_severity_series(self, generated_root: Path, transformation: str, include_clean: bool = True, seed: int = 123) -> pd.DataFrame:
        generated_root = Path(generated_root)
        rows = []
        if include_clean:
            clean_root = generated_root / "clean"
            if clean_root.exists():
                stats = self.evaluate_root(clean_root, seed=seed)
                stats.update({"transformation": transformation, "severity": 0})
                rows.append(stats)
        for severity in [1, 2, 3, 4, 5]:
            root = generated_root / transformation / f"severity_{severity}"
            if not root.exists():
                continue
            stats = self.evaluate_root(root, seed=seed)
            stats.update({"transformation": transformation, "severity": severity})
            rows.append(stats)
        return pd.DataFrame(rows).sort_values("severity")
