# CryoVERSE

CryoVERSE (Cryo-EM Versatile Encoder for Representations across Scales) is a shared foundation model for four pre-reconstruction cryo-EM observation types: SPA particles, SPA micrographs, cryo-ET tilt-derived particles, and cryo-ET tilt images.


## Installation

Python 3.10 or newer is required. We recommend a fresh environment:

```bash
conda create -n cryoverse python=3.10 -y
conda activate cryoverse
pip install -e .
```

[`CryoData`](https://github.com/SMART-StructBio-AI/cryoief-data) is installed automatically and is used for CryoSPARC job discovery, normalization, LMDB caching, PyTorch input, and `.cs`/`.star` export. CryoData installs `cryosparc-tools`; if your CryoSPARC project requires a specific tools release, install the closest version that does not exceed your CryoSPARC version.

By default, commands download released weights from [`Huggingface/cryoVERSE`](https://huggingface.co/westlake-repl/cryoVERSE). A local checkpoint can instead be supplied with `--weights /path/to/checkpoint.safetensors`.

| Task | Default filename |
|---|---|
| Encoder | `cryoVERSE/model.safetensors` |
| Quality ranker | `cryoVERSE_ranker/model.safetensors` |
| Particle picker | `cryoVERSE_picker/model.pth` |

`--weights` may also be another Hugging Face repository ID. Use `--filename` and `--revision` when a repository uses a different layout.

### Manual weight download

If automatic download fails because of network or proxy settings, download the required checkpoint from the [CryoVERSE Hugging Face repository](https://huggingface.co/westlake-repl/cryoVERSE/tree/main) in a browser:

- [Encoder `model.safetensors`](https://huggingface.co/westlake-repl/cryoVERSE/blob/main/cryoVERSE/model.safetensors)
- [Quality ranker `model.safetensors`](https://huggingface.co/westlake-repl/cryoVERSE/blob/main/cryoVERSE_ranker/model.safetensors)
- [Particle picker `model.pth`](https://huggingface.co/westlake-repl/cryoVERSE/blob/main/cryoVERSE_picker/model.pth)

You can pass the downloaded checkpoint file directly:

```bash
cryoverse rank /path/to/J123 \
  --weights /path/to/model.safetensors \
  --output results/quality_scores.csv
```

Alternatively, preserve the Hugging Face directory layout locally:

```text
/path/to/weights/
├── cryoVERSE/model.safetensors
├── cryoVERSE_ranker/model.safetensors
└── cryoVERSE_picker/model.pth
```

The directory can then be reused for every task:

```bash
cryoverse features /path/to/J123 --weights /path/to/weights
cryoverse rank /path/to/J123 --weights /path/to/weights
cryoverse pick /path/to/micrographs --weights /path/to/weights --particle-diameter 170
```

For the alternative task-specific scripts, use the same file or directory with `--path_model_proj` instead of `--weights`.

## Feature extraction

### CryoSPARC jobs

CryoVERSE accepts particle-producing CryoSPARC jobs, including Extracted Particles, Restack Particles, and Particle Sets:

```bash
cryoverse features /path/to/J123 \
  --output results/features.npz
```

The job is preprocessed by CryoData into `results/processed_data`. Subsequent runs reuse that cache. Feature order matches `results/processed_data/new_particles.cs`; the output archive stores this correspondence in `keys`. An ordered float16 pickle is also written to `results/features_all.data` for existing downstream workflows. Use `--cache-dir` to place the cache elsewhere, and `--preprocess-workers` or `--workers` to control preprocessing and data loading.

### Image files

For an MRC/MRCS particle stack:

```bash
cryoverse features particles.mrcs \
  --input-type particles \
  --output features.npz
```

Ordinary particle files use the same CryoData preprocessing as CryoSPARC jobs:
particles are resized to 224 × 224 with CryoData's native resize policy, converted
to uint8 per particle, and normalized with the fixed CryoVERSE statistics. The
same processing is applied to MRC, MRCS, MAP, NumPy, TIFF, PNG, and JPEG inputs.

For micrographs or tilt images, each 2-D plane is first resized with preserved
aspect ratio so that its shorter side is 3072 pixels. It is then tiled, and its
tile representations are mean-pooled:

```bash
cryoverse features /path/to/tilt_series.mrc \
  --input-type tilts \
  --output tilt_features.npz
```

The output archive contains `features` (`N × 768`, float32, L2-normalized) and `keys`. Stack order is preserved; keys use the form `/absolute/path:plane_index`.

## Particle-quality ranking

To rank a CryoSPARC job and export its top 100,000 particles:

```bash
cryoverse rank /path/to/J123 \
  --output results/quality_scores.csv \
  --num-select 100000
```

This writes the ordered score table, the CryoRanker-compatible `scores_predicted_list.csv`, `selected_particles_top_100000.cs`, and `selected_particles_top_100000.star`. A fractional selection such as `--num-select 0.2` selects the highest-scoring 20%. The `.cs` and `.star` files can be imported directly into CryoSPARC and RELION.

Individual particle stacks remain supported:

```bash
cryoverse rank particles.mrcs \
  --output quality_scores.csv
```

Scores are in `[0, 1]`; higher values indicate particles predicted to be more useful for reconstruction. The CSV follows the input stack order.

## Particle picking

```bash
cryoverse pick /path/to/micrographs \
  --particle-diameter 170 \
  --threshold 0.1 \
  --output particles.tsv
```

`--particle-diameter` is specified in pixels in the original micrograph and determines the radius used for non-maximum suppression. Coordinates are written in the original image coordinate system. The output is a Topaz-style tab-separated table with an additional confidence column.

## Input formats and compute

Particle commands automatically distinguish CryoSPARC job directories or `.cs` files from ordinary image inputs. Use `--input-format cryosparc` or `--input-format images` to override detection. For ordinary inputs, the CLI reads MRC, MRCS, MAP, TIFF, PNG, JPEG, and NumPy arrays. A directory is searched recursively. MRC volumes are interpreted as ordered stacks of 2-D observations; this code does not process reconstructed 3-D volumes.

CUDA is selected automatically when available. Use `--device cpu`, `--device cuda:1`, or `--float32` to override execution. Wide-field inference follows the paper protocol: the shorter image side is resized to 3072 pixels, 1536-pixel tiles are generated at stride 1024, and tiles are resized to 672 × 672 for the network.

The automatic batch size is 64 for particle inputs and 4 for wide-field inputs. Reduce it with `--batch-size` if GPU memory is limited.

## Alternative script entry points

In addition to the `cryoverse` CLI, the repository provides task-specific scripts with underscore-style arguments. A single-GPU feature run is:

```bash
python CryoVERSE_inference.py \
  --raw_data_path /path/to/J123 \
  --path_result_dir /path/to/results
```

Feature extraction and particle ranking support single-machine multi-GPU inference through Accelerate:

```bash
accelerate launch --num_processes 4 --gpu_ids 0,1,2,3 CryoVERSE_inference.py \
  --raw_data_path /path/to/J123 \
  --path_result_dir /path/to/results \
  --batch_size 64

accelerate launch --num_processes 4 --gpu_ids 0,1,2,3 CryoRanker_inference.py \
  --raw_data_path /path/to/J123 \
  --path_result_dir /path/to/ranking \
  --num_select 100000
```

`--batch_size` is per process, so the effective batch size is the specified value multiplied by `--num_processes`. Multi-process inference is limited to CryoSPARC particle jobs and `.cs` inputs. CryoData preprocessing and Hugging Face download are performed only by the main process; predictions are gathered and restored to the exact `new_particles.cs` order before outputs are written.

Particle picking remains single GPU because overlapping tiles must be fused into one global heatmap per micrograph:

```bash
python CryoPicker_inference.py \
  --raw_data_path /path/to/micrographs \
  --path_result_dir /path/to/picks \
  --particle_diameter 170 \
  --device cuda:0
```

These scripts do not use YAML configuration files. Pass a checkpoint file, a task checkpoint directory, or a complete Hugging Face repository layout with `--path_model_proj`; omit it to download the published checkpoint automatically. Their argument names and output files remain compatible with established Cryo-IEF workflows without making that compatibility layer the primary interface.

## Model architecture

The backbone is a single-channel ViT-B/14 with 2-D rotary position embeddings and four learned register tokens. The same encoder produces a global class-token representation for feature extraction and quality ranking, and a 48 × 48 patch-token grid for 672 × 672 particle-picking inputs.

## Citation

CryoVERSE is currently under review. Citation information will be added after the public preprint is available.

## License

This code is released under the [MIT License](LICENSE). Checkpoint terms will be stated on their Hugging Face model cards.
