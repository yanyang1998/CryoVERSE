"""End-to-end inference pipelines used by the command-line interface."""

from __future__ import annotations

import csv
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable

from cryodata import mrcs_resize, mrcs_to_int8
import numpy as np
from scipy.ndimage import maximum_filter
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .data import ImageRecord, read_images
from .model import CryoVerseEncoder, ParticlePicker, QualityRanker

DATASET_MEAN = 0.53786290141223
DATASET_STD = 0.11803331075935841
WIDE_FIELD_SIZE = 3072
TILE_SIZE = 1536
TILE_STRIDE = 1024
NETWORK_SIZE = 672


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _finite_image(image: np.ndarray, source: str | None = None) -> np.ndarray:
    """Return one finite float32 image, replacing isolated invalid values."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Expected a 2-D image, got {}".format(image.shape))
    finite = np.isfinite(image)
    if not finite.any():
        message = "Image contains no finite pixels"
        if source is not None:
            message += ": {}".format(source)
        raise ValueError(message)
    fill = float(np.median(image[finite]))
    return np.nan_to_num(image, nan=fill, posinf=fill, neginf=fill)


def robust_scale(image: np.ndarray) -> torch.Tensor:
    """Map a finite image to [0, 1] without resizing or quantization."""
    image = _finite_image(image)
    low, high = float(image.min()), float(image.max())
    if high <= low:
        return torch.zeros_like(torch.from_numpy(image))
    image = (image - low) / (high - low)
    return torch.from_numpy(image)


def particle_tensor(image: np.ndarray, size: int = 224) -> torch.Tensor:
    """Apply CryoData's resize, uint8 conversion, and validation normalization."""
    image = _finite_image(image)
    particles = image[None]
    if image.shape != (size, size):
        particles = mrcs_resize(particles, size, size)
    particles = mrcs_to_int8(particles)
    tensor = torch.from_numpy(np.asarray(particles[0], dtype=np.float32) / 255.0).unsqueeze(0)
    return ((tensor - DATASET_MEAN) / DATASET_STD).float()


def resize_wide_field(
    image: np.ndarray,
    size: int = WIDE_FIELD_SIZE,
    source: str | None = None,
) -> np.ndarray:
    """Resize a wide-field observation so that its shorter side is exactly ``size``."""
    image = _finite_image(image, source)
    height, width = image.shape
    if height <= width:
        scaled_height = size
        scaled_width = max(1, round(width * size / height))
    else:
        scaled_width = size
        scaled_height = max(1, round(height * size / width))
    return F.interpolate(
        torch.from_numpy(image)[None, None],
        size=(scaled_height, scaled_width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()


def wide_field_tensor(
    image: np.ndarray, size: int = NETWORK_SIZE, *, unbiased_std: bool = True
) -> torch.Tensor:
    tensor = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))[None, None]
    tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)[0]
    tensor = torch.nan_to_num(tensor)
    return ((tensor - tensor.mean()) / tensor.std(unbiased=unbiased_std).clamp_min(1e-6)).float()


def window_starts(length: int, window: int = TILE_SIZE, stride: int = TILE_STRIDE) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def iter_tiles(image: np.ndarray) -> Iterable[tuple[int, int, np.ndarray]]:
    """Yield edge-aligned tiles, padding genuinely small images when needed."""
    height, width = image.shape
    pad_height = max(0, TILE_SIZE - height)
    pad_width = max(0, TILE_SIZE - width)
    if pad_height or pad_width:
        image = np.pad(image, ((0, pad_height), (0, pad_width)), mode="edge")
    for top in window_starts(image.shape[0]):
        for left in window_starts(image.shape[1]):
            yield top, left, image[top : top + TILE_SIZE, left : left + TILE_SIZE]


def _batched(values: list[torch.Tensor], batch_size: int) -> Iterable[torch.Tensor]:
    for start in range(0, len(values), batch_size):
        yield torch.stack(values[start : start + batch_size])


@torch.inference_mode()
def extract_features_from_loader(
    model: CryoVerseEncoder,
    loader,
    device: torch.device,
    half: bool = True,
) -> np.ndarray:
    """Extract ordered features from a CryoData-style dictionary loader."""
    model.to(device).eval()
    features: list[np.ndarray] = []
    for batch in tqdm(loader, desc="CryoVERSE features"):
        images = batch["aug1"].to(device, non_blocking=True)
        with _autocast(device, half):
            output = F.normalize(model(images), dim=-1)
        features.extend(output.float().cpu().numpy())
    return np.asarray(features, dtype=np.float32)


@torch.inference_mode()
def rank_loader(
    model: QualityRanker,
    loader,
    device: torch.device,
    half: bool = True,
) -> list[float]:
    """Score particles from a CryoData loader without changing its order."""
    model.to(device).eval()
    scores: list[float] = []
    for batch in tqdm(loader, desc="CryoRanker-VERSE"):
        images = batch["aug1"].to(device, non_blocking=True)
        with _autocast(device, half):
            output = model(images)
        scores.extend(output.float().cpu().tolist())
    return scores


@torch.inference_mode()
def extract_features(
    model: CryoVerseEncoder,
    input_path: str | Path,
    input_type: str,
    device: torch.device,
    batch_size: int = 64,
    half: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract L2-normalized global features in deterministic input order."""
    model.to(device).eval()
    features: list[np.ndarray] = []
    keys: list[str] = []

    if input_type == "particles":
        pending: list[torch.Tensor] = []
        pending_keys: list[str] = []
        for record in tqdm(read_images(input_path), desc="CryoVERSE features"):
            pending.append(particle_tensor(record.image))
            pending_keys.append(record.key)
            if len(pending) == batch_size:
                with _autocast(device, half):
                    output = F.normalize(model(torch.stack(pending).to(device, non_blocking=True)), dim=-1)
                features.extend(output.float().cpu().numpy())
                keys.extend(pending_keys)
                pending, pending_keys = [], []
        if pending:
            with _autocast(device, half):
                output = F.normalize(model(torch.stack(pending).to(device, non_blocking=True)), dim=-1)
            features.extend(output.float().cpu().numpy())
            keys.extend(pending_keys)
    else:
        # The Cryo-ET tilt protocol uses the population standard deviation.
        unbiased_std = input_type != "tilts"
        for record in tqdm(read_images(input_path), desc="CryoVERSE features"):
            scaled = resize_wide_field(record.image, source=record.key)
            tensors = [
                wide_field_tensor(tile, unbiased_std=unbiased_std)
                for _, _, tile in iter_tiles(scaled)
            ]
            tile_features = []
            for batch in _batched(tensors, batch_size):
                with _autocast(device, half):
                    tile_features.append(model(batch.to(device)).float().cpu())
            pooled = F.normalize(torch.cat(tile_features).mean(dim=0), dim=0)
            features.append(pooled.numpy())
            keys.append(record.key)
    return np.asarray(features, dtype=np.float32), keys


@torch.inference_mode()
def rank_particles(
    model: QualityRanker,
    input_path: str | Path,
    device: torch.device,
    batch_size: int = 64,
    half: bool = True,
) -> list[tuple[str, float]]:
    model.to(device).eval()
    rows: list[tuple[str, float]] = []
    pending: list[torch.Tensor] = []
    pending_keys: list[str] = []
    for record in tqdm(read_images(input_path), desc="CryoRanker-VERSE"):
        pending.append(particle_tensor(record.image))
        pending_keys.append(record.key)
        if len(pending) == batch_size:
            with _autocast(device, half):
                scores = model(torch.stack(pending).to(device, non_blocking=True))
            rows.extend(zip(pending_keys, scores.float().cpu().tolist()))
            pending, pending_keys = [], []
    if pending:
        with _autocast(device, half):
            scores = model(torch.stack(pending).to(device, non_blocking=True))
        rows.extend(zip(pending_keys, scores.float().cpu().tolist()))
    return rows


def radius_nms(candidates: list[tuple[float, float, float]], radius: float) -> list[tuple[float, float, float]]:
    """Deterministic score-ordered radius non-maximum suppression."""
    kept: list[tuple[float, float, float]] = []
    for candidate in sorted(candidates, key=lambda row: (-row[2], row[1], row[0])):
        if all((candidate[0] - row[0]) ** 2 + (candidate[1] - row[1]) ** 2 > radius**2 for row in kept):
            kept.append(candidate)
    return kept


@torch.inference_mode()
def pick_record(
    model: ParticlePicker,
    record: ImageRecord,
    device: torch.device,
    particle_diameter: float,
    threshold: float = 0.1,
    batch_size: int = 4,
    half: bool = True,
) -> list[tuple[float, float, float]]:
    raw = np.asarray(record.image)
    if raw.ndim != 2:
        raise ValueError("Expected a 2-D image, got {} in {}".format(raw.shape, record.key))
    original_height, original_width = raw.shape
    scale = WIDE_FIELD_SIZE / min(original_height, original_width)
    scaled = resize_wide_field(raw, source=record.key)
    scaled_height, scaled_width = scaled.shape

    tiles = list(iter_tiles(scaled))
    model.to(device).eval()
    grid_stride = TILE_SIZE / (NETWORK_SIZE // model.backbone.patch_size)
    grid_height = int(math.ceil(scaled_height / grid_stride))
    grid_width = int(math.ceil(scaled_width / grid_stride))
    heatmap = np.zeros((grid_height, grid_width), dtype=np.float32)
    global_offsets = np.zeros((2, grid_height, grid_width), dtype=np.float32)
    for start in range(0, len(tiles), batch_size):
        part = tiles[start : start + batch_size]
        batch = torch.stack([wide_field_tensor(tile) for _, _, tile in part]).to(device)
        with _autocast(device, half):
            logits, offsets = model(batch)
            scores = torch.sigmoid(logits).float().cpu().numpy()
            offsets = offsets.float().cpu().numpy()
        for item, (top, left, _) in enumerate(part):
            local_heatmap = scores[item, 0]
            grid_top = int(top // grid_stride)
            grid_left = int(left // grid_stride)
            local_height = min(local_heatmap.shape[0], grid_height - grid_top)
            local_width = min(local_heatmap.shape[1], grid_width - grid_left)
            target = heatmap[
                grid_top : grid_top + local_height,
                grid_left : grid_left + local_width,
            ]
            candidate = local_heatmap[:local_height, :local_width]
            take = candidate > target
            heatmap[
                grid_top : grid_top + local_height,
                grid_left : grid_left + local_width,
            ] = np.where(take, candidate, target)
            for axis in (0, 1):
                target_offsets = global_offsets[
                    axis,
                    grid_top : grid_top + local_height,
                    grid_left : grid_left + local_width,
                ]
                global_offsets[
                    axis,
                    grid_top : grid_top + local_height,
                    grid_left : grid_left + local_width,
                ] = np.where(
                    take,
                    offsets[item, axis, :local_height, :local_width],
                    target_offsets,
                )

    maxima = maximum_filter(heatmap, size=3, mode="constant")
    ys, xs = np.where((heatmap == maxima) & (heatmap >= threshold))
    candidates: list[tuple[float, float, float]] = []
    for y_index, x_index in zip(ys, xs):
        dx = float(global_offsets[0, y_index, x_index])
        dy = float(global_offsets[1, y_index, x_index])
        x = ((x_index + dx) * grid_stride) / scale
        y = ((y_index + dy) * grid_stride) / scale
        if 0 <= x < original_width and 0 <= y < original_height:
            candidates.append((x, y, float(heatmap[y_index, x_index])))
    return radius_nms(candidates, math.ceil(particle_diameter / 2))


def write_scores(path: str | Path, rows: list[tuple[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "quality_score"))
        writer.writerows(rows)


def write_picks(path: str | Path, rows: list[tuple[str, float, float, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("image_name", "x_coord", "y_coord", "score"))
        writer.writerows(rows)
