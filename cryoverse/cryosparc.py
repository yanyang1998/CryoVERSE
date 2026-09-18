"""CryoSPARC-job inference backed by CryoData.

CryoData owns job discovery, ``.cs``/MRCS alignment, preprocessing, LMDB
caching, and PyTorch dataset access. This module only supplies the deterministic
CryoVERSE validation transform and output selection helpers.
"""

from __future__ import annotations

import csv
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from cryodata.cryoemDataset import CryoEMDataset, CryoMetaData
from cryodata.cs_star_translate.cs2star import cs2star
from cryodata.data_preprocess.mrc_preprocess import raw_data_preprocess
from cryosparc.dataset import Dataset
from torch.utils.data import DataLoader

from .inference import DATASET_MEAN, DATASET_STD


def is_cryosparc_input(path: str | Path) -> bool:
    """Return whether a path appears to be a CryoSPARC particle job."""
    path = Path(path).expanduser()
    if path.is_file():
        return path.suffix.lower() == ".cs"
    return path.is_dir() and any(path.glob("*.cs"))


class CryoDataTransform:
    """Match Cryo-IEF's deterministic ToTensor + Normalize transform."""

    def __call__(self, image) -> torch.Tensor:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("CryoData returned a non-2-D particle: {}".format(array.shape))
        # raw_data_preprocess(..., is_to_int8=True) stores uint8-like images.
        array = array / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)
        return (tensor - DATASET_MEAN) / DATASET_STD


@dataclass(frozen=True)
class CryoSPARCInput:
    dataset: CryoEMDataset
    processed_dir: Path
    particles_cs: Path


def _cache_is_ready(processed_dir: Path) -> bool:
    return (
        (processed_dir / "new_particles.cs").is_file()
        and (processed_dir / "protein_id_list.data").is_file()
        and (processed_dir / "lmdb_data").is_dir()
    )


def prepare_cryosparc_input(
    job_path: str | Path,
    processed_dir: str | Path,
    preprocess_workers: int = 8,
) -> CryoSPARCInput:
    """Preprocess a CryoSPARC job once and construct its CryoData dataset."""
    job_path, processed_dir = prepare_cryosparc_cache(
        job_path, processed_dir, preprocess_workers
    )
    return load_cryosparc_input(job_path, processed_dir)


def prepare_cryosparc_cache(
    job_path: str | Path,
    processed_dir: str | Path,
    preprocess_workers: int = 8,
) -> tuple[Path, Path]:
    """Create or validate a CryoData cache without opening its dataset."""
    job_path = Path(job_path).expanduser().resolve()
    processed_dir = Path(processed_dir).expanduser().resolve()
    if not is_cryosparc_input(job_path):
        raise ValueError("Not a CryoSPARC particle job or .cs file: {}".format(job_path))
    if preprocess_workers < 1:
        raise ValueError("preprocess_workers must be positive")

    processed_dir.mkdir(parents=True, exist_ok=True)
    source_marker = processed_dir / ".cryoverse_source"
    if _cache_is_ready(processed_dir) and source_marker.is_file():
        cached_source = source_marker.read_text(encoding="utf-8").strip()
        if cached_source != os.fspath(job_path):
            raise ValueError(
                "CryoData cache belongs to {} rather than {}; choose another --cache-dir".format(
                    cached_source, job_path
                )
            )
    if not _cache_is_ready(processed_dir):
        raw_data_preprocess(
            os.fspath(job_path),
            os.fspath(processed_dir),
            resize=224,
            is_to_int8=True,
            save_raw_data=False,
            save_FT_data=False,
            num_processes=preprocess_workers,
        )

    if not _cache_is_ready(processed_dir):
        raise RuntimeError(
            "CryoData preprocessing did not produce a complete cache under {}".format(
                processed_dir
            )
        )
    source_marker.write_text(os.fspath(job_path) + "\n", encoding="utf-8")

    return job_path, processed_dir


def load_cryosparc_input(
    job_path: str | Path,
    processed_dir: str | Path,
) -> CryoSPARCInput:
    """Open an existing CryoData cache without mutating it."""
    job_path = Path(job_path).expanduser().resolve()
    processed_dir = Path(processed_dir).expanduser().resolve()
    if not _cache_is_ready(processed_dir):
        raise RuntimeError("Incomplete CryoData cache under {}".format(processed_dir))
    source_marker = processed_dir / ".cryoverse_source"
    if not source_marker.is_file():
        raise RuntimeError("CryoData cache has no CryoVERSE source marker: {}".format(processed_dir))
    cached_source = source_marker.read_text(encoding="utf-8").strip()
    if cached_source != os.fspath(job_path):
        raise ValueError(
            "CryoData cache belongs to {} rather than {}".format(cached_source, job_path)
        )
    particles_cs = processed_dir / "new_particles.cs"

    metadata = CryoMetaData(
        mrc_path=os.fspath(job_path),
        processed_data_path=os.fspath(processed_dir),
        tmp_data_save_path=os.fspath(processed_dir.parent),
        is_extra_valset=True,
    )
    dataset = CryoEMDataset(metadata=metadata, needs_aug2=False, in_chans=1)
    dataset.get_transforms({"ptcls": CryoDataTransform()})
    dataset.local_crops_number = 0
    return CryoSPARCInput(dataset, processed_dir, particles_cs)


def make_dataloader(
    dataset: CryoEMDataset,
    batch_size: int,
    workers: int,
    pin_memory: bool,
) -> DataLoader:
    """Build a deterministic loader that preserves ``new_particles.cs`` order."""
    if workers < 0:
        raise ValueError("workers cannot be negative")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )


def selection_indices(
    scores: list[float] | np.ndarray,
    number: float,
    start: float = 0,
) -> np.ndarray:
    """Return descending-score indices; ``number``/``start`` may be fractions."""
    scores = np.asarray(scores, dtype=np.float64)
    count = len(scores)
    start_index = int(start * count) if 0 < start < 1 else int(start)
    select_count = int(number * count) if 0 < number < 1 else int(number)
    if start_index < 0 or select_count <= 0:
        raise ValueError("selection start must be non-negative and number must be positive")
    end = min(count, start_index + select_count)
    indices = np.argsort(-scores, kind="stable")[start_index:end]
    if len(indices) == 0:
        raise ValueError("particle selection is empty")
    return indices


def export_selected_particles(
    particles_cs: str | Path,
    scores: list[float] | np.ndarray,
    number: float,
    output_dir: str | Path,
    start: float = 0,
) -> tuple[Path, Path]:
    """Write score-selected particles as CryoSPARC ``.cs`` and RELION ``.star``."""
    indices = selection_indices(scores, number, start)
    source = Dataset.load(os.fspath(particles_cs))
    if len(source) != len(scores):
        raise ValueError(
            "Score count ({}) does not match new_particles.cs ({})".format(
                len(scores), len(source)
            )
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label = str(int(number)) if float(number).is_integer() else str(number).replace(".", "p")
    cs_path = output_dir / "selected_particles_top_{}.cs".format(label)
    star_path = cs_path.with_suffix(".star")
    source.take(indices.tolist()).save(cs_path)
    cs2star(os.fspath(cs_path), os.fspath(star_path))
    return cs_path, star_path


def write_legacy_features(path: str | Path, features: np.ndarray) -> None:
    """Write Cryo-IEF-compatible ``features_all.data`` output."""
    values = [row.astype(np.float16, copy=False) for row in features]
    with Path(path).open("wb") as handle:
        pickle.dump(values, handle)


def write_legacy_scores(path: str | Path, scores: list[float]) -> None:
    """Write CryoRanker-compatible ``scores_predicted_list.csv`` output."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scores_predicted_list",))
        writer.writerows((score,) for score in scores)
