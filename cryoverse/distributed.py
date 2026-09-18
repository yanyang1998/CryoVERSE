"""Accelerate helpers for ordered CryoSPARC particle inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list
from torch.nn import functional as F
from tqdm import tqdm

from .cryosparc import (
    CryoSPARCInput,
    load_cryosparc_input,
    make_dataloader,
    prepare_cryosparc_cache,
)
from .inference import _autocast
from .weights import read_checkpoint, resolve_weights


def prepare_distributed_input(
    accelerator: Accelerator,
    job_path: str | Path,
    processed_dir: str | Path,
    preprocess_workers: int,
) -> CryoSPARCInput:
    """Build a CryoData cache on rank zero, then open it on every rank."""
    if accelerator.is_main_process:
        prepare_cryosparc_cache(job_path, processed_dir, preprocess_workers)
    accelerator.wait_for_everyone()
    return load_cryosparc_input(job_path, processed_dir)


def distributed_checkpoint(
    accelerator: Accelerator,
    source: str | Path | None,
    task: str,
) -> dict[str, torch.Tensor]:
    """Resolve/download on rank zero and load the shared checkpoint on all ranks."""
    resolved: list[str | None] = [None]
    if accelerator.is_main_process:
        resolved[0] = str(resolve_weights(source, task))
    broadcast_object_list(resolved, from_process=0)
    if resolved[0] is None:
        raise RuntimeError("The main process did not resolve a checkpoint")
    return read_checkpoint(resolved[0], task=task)


def _ordered_results(
    indices: list[np.ndarray],
    values: list[np.ndarray],
    expected_count: int,
) -> np.ndarray:
    """Validate gathered sample indices and restore source-dataset order."""
    if indices:
        all_indices = np.concatenate(indices).astype(np.int64, copy=False)
        all_values = np.concatenate(values)
    else:
        all_indices = np.empty(0, dtype=np.int64)
        all_values = np.empty((0,), dtype=np.float32)
    if len(all_indices) != expected_count:
        raise RuntimeError(
            "Distributed inference returned {} results for {} particles".format(
                len(all_indices), expected_count
            )
        )
    order = np.argsort(all_indices, kind="stable")
    ordered_indices = all_indices[order]
    expected_indices = np.arange(expected_count, dtype=np.int64)
    if not np.array_equal(ordered_indices, expected_indices):
        unique, counts = np.unique(all_indices, return_counts=True)
        duplicates = unique[counts > 1].tolist()
        missing = np.setdiff1d(expected_indices, unique).tolist()
        raise RuntimeError(
            "Distributed result indices are incomplete (duplicates: {}; missing: {})".format(
                duplicates[:10], missing[:10]
            )
        )
    return all_values[order]


@torch.inference_mode()
def extract_features_distributed(
    model: torch.nn.Module,
    prepared: CryoSPARCInput,
    accelerator: Accelerator,
    batch_size: int,
    workers: int,
    half: bool,
) -> np.ndarray | None:
    """Extract and gather features in ``new_particles.cs`` order."""
    loader = make_dataloader(
        prepared.dataset,
        batch_size=batch_size,
        workers=workers,
        pin_memory=accelerator.device.type == "cuda",
    )
    model, loader = accelerator.prepare(model.eval(), loader)
    gathered_indices: list[np.ndarray] = []
    gathered_values: list[np.ndarray] = []
    for batch in tqdm(
        loader,
        desc="CryoVERSE features",
        disable=not accelerator.is_local_main_process,
    ):
        images = batch["aug1"].to(accelerator.device, non_blocking=True)
        with _autocast(accelerator.device, half):
            output = F.normalize(model(images), dim=-1)
        indices, output = accelerator.gather_for_metrics((batch["item"], output))
        if accelerator.is_main_process:
            gathered_indices.append(indices.detach().cpu().numpy())
            gathered_values.append(output.float().detach().cpu().numpy())
    if not accelerator.is_main_process:
        return None
    return _ordered_results(gathered_indices, gathered_values, len(prepared.dataset)).astype(
        np.float32, copy=False
    )


@torch.inference_mode()
def rank_distributed(
    model: torch.nn.Module,
    prepared: CryoSPARCInput,
    accelerator: Accelerator,
    batch_size: int,
    workers: int,
    half: bool,
) -> list[float] | None:
    """Score and gather particles in ``new_particles.cs`` order."""
    loader = make_dataloader(
        prepared.dataset,
        batch_size=batch_size,
        workers=workers,
        pin_memory=accelerator.device.type == "cuda",
    )
    model, loader = accelerator.prepare(model.eval(), loader)
    gathered_indices: list[np.ndarray] = []
    gathered_values: list[np.ndarray] = []
    for batch in tqdm(
        loader,
        desc="CryoRanker-VERSE",
        disable=not accelerator.is_local_main_process,
    ):
        images = batch["aug1"].to(accelerator.device, non_blocking=True)
        with _autocast(accelerator.device, half):
            output = model(images)
        indices, output = accelerator.gather_for_metrics((batch["item"], output))
        if accelerator.is_main_process:
            gathered_indices.append(indices.detach().cpu().numpy())
            gathered_values.append(output.float().detach().cpu().numpy())
    if not accelerator.is_main_process:
        return None
    ordered = _ordered_results(gathered_indices, gathered_values, len(prepared.dataset))
    return ordered.astype(np.float32, copy=False).tolist()
