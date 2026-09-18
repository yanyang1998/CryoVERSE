"""Small, dependency-light readers for common cryo-EM image formats."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mrcfile
import numpy as np
from PIL import Image

SUPPORTED_SUFFIXES = {".mrc", ".mrcs", ".map", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy"}


@dataclass(frozen=True)
class ImageRecord:
    """One 2-D observation and its stable source identifier."""

    image: np.ndarray
    source: str
    index: int

    @property
    def key(self) -> str:
        return "{}:{}".format(self.source, self.index)


def discover_images(path: str | Path) -> list[Path]:
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("Unsupported image format: {}".format(path.suffix))
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise ValueError("No supported images found under {}".format(path))
    return files


def _planes(array: np.ndarray, path: Path) -> Iterator[ImageRecord]:
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3:
        raise ValueError("Expected a 2-D image or 3-D stack, got {} in {}".format(array.shape, path))
    for index, plane in enumerate(array):
        yield ImageRecord(np.asarray(plane, dtype=np.float32), str(path), index)


def read_images(path: str | Path) -> Iterator[ImageRecord]:
    """Yield planes from an image file or every supported file in a directory."""
    for image_path in discover_images(path):
        suffix = image_path.suffix.lower()
        if suffix in {".mrc", ".mrcs", ".map"}:
            with mrcfile.mmap(image_path, mode="r", permissive=True) as handle:
                yield from _planes(handle.data, image_path)
        elif suffix == ".npy":
            yield from _planes(np.load(image_path, mmap_mode="r"), image_path)
        else:
            with Image.open(image_path) as handle:
                yield from _planes(np.asarray(handle.convert("F")), image_path)
