"""Checkpoint resolution and compatibility loading."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

DEFAULT_REPOSITORY = "westlake-repl/cryoVERSE"
DEFAULT_FILENAMES = {
    "encoder": "cryoVERSE/model.safetensors",
    "ranker": "cryoVERSE_ranker/model.safetensors",
    "picker": "cryoVERSE_picker/model.pth",
}


def resolve_weights(
    source: str | Path | None,
    task: str,
    filename: str | None = None,
    revision: str | None = None,
) -> Path:
    """Resolve a local checkpoint or download a file from Hugging Face Hub."""
    source = str(source or DEFAULT_REPOSITORY)
    local = Path(source).expanduser()
    if local.is_file():
        return local
    if local.exists():
        relative = Path(filename or DEFAULT_FILENAMES[task])
        candidates = [local / relative]
        direct = local / relative.name
        if direct not in candidates:
            candidates.append(direct)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "Checkpoint not found; checked: {}".format(
                ", ".join(str(candidate) for candidate in candidates)
            )
        )
    return Path(
        hf_hub_download(
            repo_id=source,
            filename=filename or DEFAULT_FILENAMES[task],
            revision=revision,
        )
    )


def read_checkpoint(path: str | Path, task: str | None = None) -> dict[str, torch.Tensor]:
    """Read safetensors or a plain PyTorch state dictionary on CPU."""
    path = Path(path)
    if path.suffix == ".safetensors":
        if task == "encoder":
            # Published pretraining checkpoints also contain the momentum
            # branch and projection/prediction heads. Avoid materializing
            # those ~600 MB of training-only tensors during inference.
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
                if any(key.startswith("base_encoder.") for key in keys):
                    keys = [
                        key
                        for key in keys
                        if key.startswith("base_encoder.")
                        and not key.startswith("base_encoder.head.")
                        and key != "base_encoder.masked_embed"
                    ]
                return {key: handle.get_tensor(key) for key in keys}
        return dict(load_file(str(path), device="cpu"))
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = state.get(key)
            if isinstance(nested, Mapping):
                state = nested
                break
    if not isinstance(state, Mapping) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Checkpoint does not contain a tensor state dictionary")
    return {str(key): value for key, value in state.items()}


def _strip_distributed_prefix(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = dict(state)
    while output and all(key.startswith("module.") for key in output):
        output = {key[len("module.") :]: value for key, value in output.items()}
    return output


def _encoder_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract encoder tensors from pretraining or downstream checkpoints."""
    state = _strip_distributed_prefix(state)
    prefixes = ("base_encoder.", "backbone.", "encoder.")
    for prefix in prefixes:
        selected = {
            key[len(prefix) :]: value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        if selected:
            state = selected
            break
    return {
        key: value
        for key, value in state.items()
        if key != "masked_embed"
        and not key.startswith(("head.", "projector.", "predictor.", "det_head."))
    }


def load_encoder(model: nn.Module, checkpoint: Mapping[str, torch.Tensor]) -> None:
    """Load the backbone and reject architecture-level incompatibilities."""
    state = _encoder_state(checkpoint)
    result = model.load_state_dict(state, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith("head.")]
    unexpected = [key for key in result.unexpected_keys if not key.startswith("head.")]
    if missing or unexpected:
        raise RuntimeError(
            "Incompatible encoder checkpoint (missing: {}; unexpected: {})".format(
                missing, unexpected
            )
        )


def load_task_model(model: nn.Module, checkpoint: Mapping[str, torch.Tensor], task: str) -> None:
    """Load a ranker or picker checkpoint, accepting historical key layouts."""
    state = _strip_distributed_prefix(checkpoint)
    if task == "ranker":
        remapped: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("base_encoder."):
                key = "backbone." + key[len("base_encoder.") :]
            # Historical fine-tuning checkpoints saved the ViT at the root,
            # moved the final LayerNorm into Classifier, and named its linear
            # layer ``mlp_classifier.0``.
            if key.startswith("head.norm."):
                key = "backbone.norm." + key[len("head.norm.") :]
            elif key in ("head.mlp_classifier.0.weight", "classifier.weight"):
                key = "head.weight"
            elif key in ("head.mlp_classifier.0.bias", "classifier.bias"):
                key = "head.bias"
            elif not key.startswith(("backbone.", "head.")):
                key = "backbone." + key
            remapped[key] = value
        state = remapped
    result = model.load_state_dict(state, strict=False)
    missing = [key for key in result.missing_keys if key != "backbone.head.weight"]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            "Incompatible {} checkpoint (missing: {}; unexpected: {})".format(
                task, missing, result.unexpected_keys
            )
        )
