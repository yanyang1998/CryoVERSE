"""Cryo-IEF-style command-line compatibility entry points."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from accelerate import Accelerator

from .cli import build_parser as build_modern_parser
from .cli import run as run_modern
from .cryosparc import (
    export_selected_particles,
    is_cryosparc_input,
    write_legacy_features,
    write_legacy_scores,
)
from .distributed import (
    distributed_checkpoint,
    extract_features_distributed,
    prepare_distributed_input,
    rank_distributed,
)
from .inference import write_scores
from .model import CryoVerseEncoder, QualityRanker
from .weights import load_encoder, load_task_model


def _shared_arguments(parser: argparse.ArgumentParser, default_batch_size: int) -> None:
    parser.add_argument("--raw_data_path", required=True, help="CryoSPARC job, .cs file, or image input")
    parser.add_argument("--path_result_dir", required=True, type=Path, help="Directory for outputs and cache")
    parser.add_argument("--path_model_proj", help="Checkpoint file or local checkpoint directory")
    parser.add_argument("--batch_size", type=int, default=default_batch_size, help="Batch size per process")
    parser.add_argument("--float32", action="store_true", help="Disable CUDA float16 autocast")
    parser.add_argument("--preprocess_workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))


def build_feature_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CryoVERSE feature inference (Cryo-IEF-compatible interface)")
    _shared_arguments(parser, 64)
    parser.add_argument(
        "--input_type",
        choices=("particles", "micrographs", "tilts"),
        default="particles",
    )
    return parser


def build_rank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CryoRanker-VERSE inference (Cryo-IEF-compatible interface)")
    _shared_arguments(parser, 64)
    parser.add_argument("--num_select", type=float)
    parser.add_argument("--num_start", type=float, default=0)
    return parser


def build_picker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CryoVERSE particle picking (Cryo-IEF-compatible interface)")
    _shared_arguments(parser, 4)
    parser.add_argument("--particle_diameter", type=float, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    return parser


def _validate_common(args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        raise ValueError("--batch_size must be positive")
    if args.preprocess_workers < 1:
        raise ValueError("--preprocess_workers must be positive")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative")


def _modern_args(command: str, args: argparse.Namespace) -> argparse.Namespace:
    output_names = {
        "features": "features.npz",
        "rank": "quality_scores.csv",
        "pick": "particles.tsv",
    }
    arguments = [
        command,
        args.raw_data_path,
        "--output",
        str(args.path_result_dir / output_names[command]),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.path_model_proj:
        arguments.extend(("--weights", args.path_model_proj))
    if args.float32:
        arguments.append("--float32")
    if command in ("features", "rank"):
        arguments.extend(("--preprocess-workers", str(args.preprocess_workers)))
        arguments.extend(("--workers", str(args.workers)))
    if command == "features":
        arguments.extend(("--input-type", args.input_type))
    elif command == "rank":
        if args.num_select is not None:
            arguments.extend(("--num-select", str(args.num_select)))
        arguments.extend(("--num-start", str(args.num_start)))
    else:
        arguments.extend(("--particle-diameter", str(args.particle_diameter)))
        arguments.extend(("--threshold", str(args.threshold)))
        arguments.extend(("--device", args.device))
    return build_modern_parser().parse_args(arguments)


def _require_distributed_cryosparc(
    accelerator: Accelerator,
    args: argparse.Namespace,
    input_type: str = "particles",
) -> bool:
    cryosparc = is_cryosparc_input(args.raw_data_path)
    if accelerator.num_processes > 1 and (not cryosparc or input_type != "particles"):
        raise ValueError(
            "Accelerate multi-process inference is supported only for CryoSPARC particle jobs or .cs files"
        )
    return cryosparc


def _prepare_job(accelerator: Accelerator, args: argparse.Namespace):
    result_dir = args.path_result_dir.expanduser().resolve()
    prepared = prepare_distributed_input(
        accelerator,
        args.raw_data_path,
        result_dir / "processed_data",
        args.preprocess_workers,
    )
    return result_dir, prepared


def run_features(args: argparse.Namespace) -> None:
    _validate_common(args)
    accelerator = Accelerator()
    cryosparc = _require_distributed_cryosparc(accelerator, args, args.input_type)
    if not cryosparc:
        try:
            run_modern(_modern_args("features", args))
        finally:
            accelerator.end_training()
        return

    result_dir, prepared = _prepare_job(accelerator, args)
    model = CryoVerseEncoder()
    load_encoder(model, distributed_checkpoint(accelerator, args.path_model_proj, "encoder"))
    features = extract_features_distributed(
        model, prepared, accelerator, args.batch_size, args.workers, not args.float32
    )
    if accelerator.is_main_process:
        keys = np.asarray(
            ["{}:{}".format(prepared.particles_cs, index) for index in range(len(features))]
        )
        feature_path = result_dir / "features.npz"
        np.savez_compressed(feature_path, features=features, keys=keys)
        legacy_path = result_dir / "features_all.data"
        write_legacy_features(legacy_path, features)
        accelerator.print("Saved {} feature vectors to {}".format(len(features), feature_path))
        accelerator.print("Saved Cryo-IEF-compatible features to {}".format(legacy_path))
    accelerator.wait_for_everyone()
    accelerator.end_training()


def run_rank(args: argparse.Namespace) -> None:
    _validate_common(args)
    accelerator = Accelerator()
    cryosparc = _require_distributed_cryosparc(accelerator, args)
    if not cryosparc:
        try:
            run_modern(_modern_args("rank", args))
        finally:
            accelerator.end_training()
        return

    result_dir, prepared = _prepare_job(accelerator, args)
    model = QualityRanker()
    load_task_model(
        model,
        distributed_checkpoint(accelerator, args.path_model_proj, "ranker"),
        "ranker",
    )
    scores = rank_distributed(
        model, prepared, accelerator, args.batch_size, args.workers, not args.float32
    )
    if accelerator.is_main_process:
        rows = [
            ("{}:{}".format(prepared.particles_cs, index), score)
            for index, score in enumerate(scores)
        ]
        score_path = result_dir / "quality_scores.csv"
        write_scores(score_path, rows)
        legacy_path = result_dir / "scores_predicted_list.csv"
        write_legacy_scores(legacy_path, scores)
        accelerator.print("Saved {} particle scores to {}".format(len(scores), score_path))
        accelerator.print("Saved CryoRanker-compatible scores to {}".format(legacy_path))
        if args.num_select is not None:
            cs_path, star_path = export_selected_particles(
                prepared.particles_cs,
                scores,
                args.num_select,
                result_dir,
                start=args.num_start,
            )
            accelerator.print("Saved selected particles to {} and {}".format(cs_path, star_path))
    accelerator.wait_for_everyone()
    accelerator.end_training()


def run_picker(args: argparse.Namespace) -> None:
    _validate_common(args)
    accelerator = Accelerator()
    if accelerator.num_processes > 1:
        raise ValueError(
            "Particle picking is single-process only; use python CryoPicker_inference.py or cryoverse pick"
        )
    try:
        run_modern(_modern_args("pick", args))
    finally:
        accelerator.end_training()


def feature_main(argv: list[str] | None = None) -> None:
    run_features(build_feature_parser().parse_args(argv))


def rank_main(argv: list[str] | None = None) -> None:
    run_rank(build_rank_parser().parse_args(argv))


def picker_main(argv: list[str] | None = None) -> None:
    run_picker(build_picker_parser().parse_args(argv))
