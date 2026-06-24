from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


from rembg import remove, new_session
HAS_REMBG = True



class OODTransforms:
    TRANSFORM_NAMES = [
        "artistic_style_shift",
        "background_removal",
        "grayscale_shift",
        "outline_shift",
    ]

    _rembg_session = None

    @staticmethod
    def ensure_rgb(img: Image.Image) -> Image.Image:
        return img.convert("RGB")

    @staticmethod
    def validate_severity(severity: int) -> int:
        severity = int(severity)
        if severity < 1 or severity > 5:
            raise ValueError("severity must be in {1, 2, 3, 4, 5}")
        return severity

    @staticmethod
    def severity_alpha(severity: int, min_alpha: float = 0.20) -> float:
        severity = OODTransforms.validate_severity(severity)
        return min_alpha + (1.0 - min_alpha) * ((severity - 1) / 4.0)

    @staticmethod
    def blend_by_severity(
        original: Image.Image,
        transformed: Image.Image,
        severity: int,
        min_alpha: float = 0.20,
    ) -> Image.Image:
        alpha = OODTransforms.severity_alpha(severity, min_alpha=min_alpha)
        return Image.blend(
            OODTransforms.ensure_rgb(original),
            OODTransforms.ensure_rgb(transformed),
            alpha=alpha,
        )

    @staticmethod
    def artistic_style_shift(
        img: Image.Image,
        severity: int,
        seed: int | None = None,
    ) -> Image.Image:
        img = OODTransforms.ensure_rgb(img)
        severity = OODTransforms.validate_severity(severity)

        bits = max(3, 8 - severity)
        posterized = ImageOps.posterize(img, bits=bits)

        color_factor = 1.0 + 0.20 * severity
        contrast_factor = 1.0 + 0.12 * severity

        stylized = ImageEnhance.Color(posterized).enhance(color_factor)
        stylized = ImageEnhance.Contrast(stylized).enhance(contrast_factor)

        edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
        edges = ImageOps.autocontrast(edges)

        threshold = max(25, 115 - severity * 13)
        edge_mask = edges.point(lambda p: 255 if p > threshold else 0)
        edge_mask = edge_mask.filter(ImageFilter.GaussianBlur(radius=0.4))

        dark_edges = Image.new("RGB", img.size, (20, 20, 20))
        stylized = Image.composite(dark_edges, stylized, edge_mask)

        if severity >= 4:
            stylized = stylized.filter(ImageFilter.SMOOTH_MORE)

        return OODTransforms.blend_by_severity(
            img,
            stylized,
            severity,
            min_alpha=0.20,
        )

    @staticmethod
    def grayscale_shift(
        img: Image.Image,
        severity: int,
        seed: int | None = None,
    ) -> Image.Image:
        img = OODTransforms.ensure_rgb(img)
        severity = OODTransforms.validate_severity(severity)

        gray = ImageOps.grayscale(img).convert("RGB")

        return OODTransforms.blend_by_severity(
            img,
            gray,
            severity,
            min_alpha=0.20,
        )

    @staticmethod
    def outline_shift(
        img: Image.Image,
        severity: int,
        seed: int | None = None,
    ) -> Image.Image:
        img = OODTransforms.ensure_rgb(img)
        severity = OODTransforms.validate_severity(severity)

        gray = ImageOps.grayscale(img)
        gray = ImageOps.autocontrast(gray)

        edges = gray.filter(ImageFilter.FIND_EDGES)
        edges = ImageOps.autocontrast(edges)

        threshold = max(20, 120 - severity * 14)
        edge_binary = edges.point(lambda p: 0 if p > threshold else 255)

        if severity <= 2:
            edge_binary = edge_binary.filter(ImageFilter.MinFilter(3))
        else:
            edge_binary = edge_binary.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.SMOOTH)

        outline = Image.merge("RGB", [edge_binary, edge_binary, edge_binary])

        return OODTransforms.blend_by_severity(
            img,
            outline,
            severity,
            min_alpha=0.20,
        )

    @staticmethod
    def _get_rembg_session():
        if not HAS_REMBG:
            raise ImportError(
                "rembg is not installed. Install it with: pip install rembg onnxruntime"
            )

        if OODTransforms._rembg_session is None:
            OODTransforms._rembg_session = new_session("u2net")

        return OODTransforms._rembg_session

    @staticmethod
    def _remove_background_with_rembg(img: Image.Image) -> Image.Image:
        img = OODTransforms.ensure_rgb(img)

        session = OODTransforms._get_rembg_session()
        result = remove(img, session=session)

        if isinstance(result, Image.Image):
            cutout = result.convert("RGBA")
        elif isinstance(result, bytes):
            cutout = Image.open(io.BytesIO(result)).convert("RGBA")
        else:
            raise TypeError(f"Unexpected rembg output type: {type(result)}")

        if cutout.size != img.size:
            cutout = cutout.resize(img.size, Image.BICUBIC)

        return cutout

    @staticmethod
    def _background_canvas(
        size: tuple[int, int],
        severity: int,
        seed: int,
    ) -> Image.Image:
        severity = OODTransforms.validate_severity(severity)
        rng = random.Random(seed + severity * 1777)

        w, h = size

        if severity <= 2:
            value = 238 - severity * 8
            return Image.new("RGB", size, (value, value, value))

        if severity == 3:
            arr = np.zeros((h, w, 3), dtype=np.uint8)

            c1 = np.array([238, 238, 238], dtype=np.float32)
            c2 = np.array([215, 225, 238], dtype=np.float32)

            for y in range(h):
                t = y / max(1, h - 1)
                arr[y, :, :] = ((1 - t) * c1 + t * c2).astype(np.uint8)

            return Image.fromarray(arr, mode="RGB")

        bg = Image.new("RGB", size, (235, 235, 235))
        draw = ImageDraw.Draw(bg)

        step = max(18, int(min(w, h) * (0.18 - severity * 0.015)))
        colors = [
            (230, 230, 230),
            (218, 225, 235),
            (236, 228, 218),
            (224, 235, 224),
        ]

        for y in range(0, h, step):
            for x in range(0, w, step):
                if rng.random() < 0.55:
                    draw.rectangle(
                        [x, y, min(w, x + step), min(h, y + step)],
                        fill=rng.choice(colors),
                    )

        return bg.filter(ImageFilter.GaussianBlur(radius=0.5))

    @staticmethod
    def background_removal(
        img: Image.Image,
        severity: int,
        seed: int | None = None,
    ) -> Image.Image:
        img = OODTransforms.ensure_rgb(img)
        severity = OODTransforms.validate_severity(severity)

        seed = 0 if seed is None else int(seed)

        cutout = OODTransforms._remove_background_with_rembg(img)
        background = OODTransforms._background_canvas(img.size, severity, seed).convert("RGBA")

        alpha = cutout.getchannel("A")
        background_removed = background.copy()
        background_removed.paste(cutout, (0, 0), alpha)
        background_removed = background_removed.convert("RGB")

        return OODTransforms.blend_by_severity(
            img,
            background_removed,
            severity,
            min_alpha=0.20,
        )

    @staticmethod
    def apply_transform(
        name: str,
        img: Image.Image,
        severity: int,
        seed: int | None = None,
    ) -> Image.Image:
        if name == "artistic_style_shift":
            return OODTransforms.artistic_style_shift(img, severity, seed)

        if name == "background_removal":
            return OODTransforms.background_removal(img, severity, seed)

        if name == "grayscale_shift":
            return OODTransforms.grayscale_shift(img, severity, seed)

        if name == "outline_shift":
            return OODTransforms.outline_shift(img, severity, seed)

        raise ValueError(
            f"Unknown transform: {name}. "
            f"Expected one of {OODTransforms.TRANSFORM_NAMES}"
        )


TRANSFORM_NAMES = OODTransforms.TRANSFORM_NAMES


def apply_transform(
    name: str,
    img: Image.Image,
    severity: int,
    seed: int | None = None,
) -> Image.Image:
    return OODTransforms.apply_transform(name, img, severity, seed)