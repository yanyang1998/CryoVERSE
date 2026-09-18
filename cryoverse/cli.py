"""Command-line entry point for CryoVERSE inference."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .data import read_images
from .cryosparc import (
    export_selected_particles,
    is_cryosparc_input,
    make_dataloader,
    prepare_cryosparc_input,
    write_legacy_features,
    write_legacy_scores,
)
from .inference import (
    choose_device,
    extract_features,
    extract_features_from_loader,
    pick_record,
    rank_loader,
    rank_particles,
    write_picks,
    write_scores,
)
from .model import CryoVerseEncoder, ParticlePicker, QualityRanker
from .weights import load_encoder, load_task_model, read_checkpoint, resolve_weights


def _common(parser: argparse.ArgumentParser, default_batch: int | None) -> None:
    parser.add_argument("input", help="Image/stack file or a directory searched recursively")
    parser.add_argument("--weights", help="Local checkpoint, checkpoint directory, or Hugging Face repo ID")
    parser.add_argument("--filename", help="Checkpoint filename within a directory or Hub repo")
    parser.add_argument("--revision", help="Optional Hugging Face revision")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=default_batch)
    parser.add_argument("--float32", action="store_true", help="Disable CUDA float16 autocast")


def _particle_source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-format",
        choices=("auto", "images", "cryosparc"),
        default="auto",
        help="Auto-detect a CryoSPARC job/.cs file or read ordinary image files",
    )
    parser.add_argument("--cache-dir", type=Path, help="CryoData preprocessing cache directory")
    parser.add_argument(
        "--preprocess-workers",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="Processes used by CryoData preprocessing",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="PyTorch data-loader workers for a CryoData cache",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cryoverse", description="Inference with the CryoVERSE cryo-EM foundation model")
    parser.add_argument("--version", action="version", version="CryoVERSE 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    features = commands.add_parser("features", help="Extract 768-D frozen representations")
    _common(features, None)
    _particle_source_options(features)
    features.add_argument("--input-type", choices=("particles", "micrographs", "tilts"), default="particles")
    features.add_argument("--output", type=Path, default=Path("features.npz"))
    rank = commands.add_parser("rank", help="Predict SPA-particle quality scores")
    _common(rank, 64)
    _particle_source_options(rank)
    rank.add_argument("--output", type=Path, default=Path("quality_scores.csv"))
    rank.add_argument(
        "--num-select",
        type=float,
        help="For CryoSPARC input, export the top N particles (0 < value < 1 means a fraction)",
    )
    rank.add_argument(
        "--num-start",
        type=float,
        default=0,
        help="Skip this many top particles before selection; fractions are accepted",
    )
    pick = commands.add_parser("pick", help="Locate particles in SPA micrographs")
    _common(pick, 4)
    pick.add_argument("--particle-diameter", type=float, required=True, help="Diameter in input pixels")
    pick.add_argument("--threshold", type=float, default=0.1, help="Candidate score floor")
    pick.add_argument("--output", type=Path, default=Path("particles.tsv"))
    return parser


def _checkpoint(args: argparse.Namespace, task: str):
    return read_checkpoint(
        resolve_weights(args.weights, task, args.filename, args.revision), task=task
    )


def _uses_cryosparc(args: argparse.Namespace) -> bool:
    if args.input_format == "cryosparc":
        return True
    if args.input_format == "images":
        return False
    return is_cryosparc_input(args.input)


def _prepare_job(args: argparse.Namespace, device):
    cache_dir = args.cache_dir or args.output.parent / "processed_data"
    prepared = prepare_cryosparc_input(
        args.input, cache_dir, preprocess_workers=args.preprocess_workers
    )
    loader = make_dataloader(
        prepared.dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    return prepared, loader


def run(args: argparse.Namespace) -> None:
    if args.batch_size is None:
        args.batch_size = 64 if args.input_type == "particles" else 4
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    device = choose_device(args.device)
    half = not args.float32
    if args.command == "features":
        model = CryoVerseEncoder()
        load_encoder(model, _checkpoint(args, "encoder"))
        use_cryosparc = _uses_cryosparc(args)
        if use_cryosparc and args.input_type != "particles":
            raise ValueError("CryoSPARC job inference is supported for particle inputs only")
        if use_cryosparc:
            prepared, loader = _prepare_job(args, device)
            features = extract_features_from_loader(model, loader, device, half)
            keys = ["{}:{}".format(prepared.particles_cs, index) for index in range(len(features))]
        else:
            features, keys = extract_features(model, args.input, args.input_type, device, args.batch_size, half)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, features=features, keys=np.asarray(keys))
        print("Saved {} feature vectors to {}".format(len(keys), args.output))
        if use_cryosparc:
            legacy_path = args.output.parent / "features_all.data"
            write_legacy_features(legacy_path, features)
            print("Saved Cryo-IEF-compatible features to {}".format(legacy_path))
        return
    if args.command == "rank":
        model = QualityRanker()
        load_task_model(model, _checkpoint(args, "ranker"), "ranker")
        use_cryosparc = _uses_cryosparc(args)
        if use_cryosparc:
            prepared, loader = _prepare_job(args, device)
            scores = rank_loader(model, loader, device, half)
            rows = [
                ("{}:{}".format(prepared.particles_cs, index), score)
                for index, score in enumerate(scores)
            ]
        else:
            if args.num_select is not None:
                raise ValueError("--num-select requires a CryoSPARC job or .cs input")
            prepared = None
            scores = []
            rows = rank_particles(model, args.input, device, args.batch_size, half)
        write_scores(args.output, rows)
        print("Saved {} particle scores to {}".format(len(rows), args.output))
        if use_cryosparc:
            legacy_path = args.output.parent / "scores_predicted_list.csv"
            write_legacy_scores(legacy_path, scores)
            print("Saved CryoRanker-compatible scores to {}".format(legacy_path))
        if args.num_select is not None:
            cs_path, star_path = export_selected_particles(
                prepared.particles_cs,
                scores,
                args.num_select,
                args.output.parent,
                start=args.num_start,
            )
            print("Saved selected particles to {} and {}".format(cs_path, star_path))
        return
    model = ParticlePicker()
    load_task_model(model, _checkpoint(args, "picker"), "picker")
    rows = []
    for record in read_images(args.input):
        for x, y, score in pick_record(model, record, device, args.particle_diameter, args.threshold, args.batch_size, half):
            rows.append((record.key, x, y, score))
    write_picks(args.output, rows)
    print("Saved {} particle coordinates to {}".format(len(rows), args.output))


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
