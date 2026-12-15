# EuroSAT classification and change detection

This project trains a ResNet-50 classifier on the 10-class EuroSAT RGB dataset,
then applies it to two-date imagery and compares predicted forest loss with a
Global Forest Watch (GFW) reference.

## Setup

Install the runtime dependencies in an environment with a compatible PyTorch
and torchvision build:

```bash
python -m pip install torch torchvision numpy pillow matplotlib scikit-learn
```

Rasterio is optional and enables georeferenced GeoTIFF reading. Pytest is only
needed for the sanity checks:

```bash
python -m pip install rasterio pytest
```

## Prepare EuroSAT

Download EuroSAT with torchvision, then verify that the extracted RGB folders
contain ten classes and 27,000 images:

```bash
python run_pipeline.py prepare-data data/eurosat
```

The command prints the verified `ImageFolder` root. Pass that directory to the
training commands below. You can set a different metrics file with
`--metrics path/to/metrics.json`; by default each command merges its results
into `metrics.json` in the current directory.

## Train and evaluate

Stage 1 freezes the pretrained ResNet-50 backbone and trains its classifier
head. Stage 2 loads that checkpoint and fine-tunes all layers. Both use the
same seeded 80/10/10 split. `--seed` defaults to `42` and seeds Python, NumPy,
PyTorch CPU, and available CUDA generators.

```bash
python run_pipeline.py train data/eurosat/EuroSAT/2750 \
  --checkpoint eurosat_stage1_best.pth --epochs 10 --seed 42

python run_pipeline.py finetune data/eurosat/EuroSAT/2750 eurosat_stage1_best.pth \
  --checkpoint eurosat_stage2_best.pth --epochs 5 --learning-rate 1e-4 --seed 42

python run_pipeline.py evaluate data/eurosat/EuroSAT/2750 eurosat_stage2_best.pth \
  --confusion-matrix confusion_matrix.png --seed 42
```

The `evaluate` command writes a test classification report and stores each
class's precision, recall, and F1 in `metrics.json`. Checkpoints contain model
state dictionaries.

## Detect changes between two dates

The input images must cover the same aligned area and have matching pixel
dimensions. GeoTIFF inputs use the first three bands as RGB when Rasterio is
installed; ordinary image formats are read through Pillow. Inference uses the
classifier's resize and ImageNet normalization pipeline.

```bash
python run_pipeline.py detect-change time_a.tif time_b.tif \
  data/eurosat/EuroSAT/2750 eurosat_stage2_best.pth \
  --patch-size 64 --pixel-size-meters 10 \
  --csv-output changed_patches.csv --json-output changed_patches.json
```

The output tables contain changed patch coordinates and class transitions.
Forest-to-non-forest transitions are treated as deforestation. The command
records the detected patch count and estimated area in `metrics.json`. At
64×64 pixels and 10 m per pixel, each complete patch represents 409,600 m²,
40.96 hectares, or 0.4096 km². Incomplete edge strips smaller than a full patch
are not counted.

## Validate against GFW

Provide either an aligned, single-band binary mask or a patch-level CSV/JSON
table with `row`, `col`, and a `deforestation` flag. A mask patch is considered
positive when any pixel in that patch is nonzero. Mask dimensions must match
the input images. Missing table coordinates are considered negative.

```bash
python run_pipeline.py validate time_a.tif time_b.tif \
  changed_patches.csv gfw_mask.tif --reference-type mask

python run_pipeline.py validate time_a.tif time_b.tif \
  changed_patches.csv gfw_patches.csv --reference-type table \
  --reference-flag-column deforestation
```

Validation computes patch-level TP, FP, FN, TN, precision, recall, F1, and IoU;
saves `deforestation_comparison.png`; and adds GFW precision, recall, and IoU
to `metrics.json`. The figure shows both dates, a model deforestation overlay,
and a color-coded agreement map (green TP, red FP, blue FN, gray TN).

## Results & Validation

| Evaluation | Results |
| --- | --- |
| EuroSAT Stage 1, frozen backbone | 94.41% validation accuracy |
| EuroSAT Stage 2, full fine-tuning | 98.19% validation accuracy |
| EuroSAT held-out test split | Approximately 0.98 overall F1 |
| Sentinel-2 change detection, 2019–2024 | 2 Forest → Residential patches; 81.92 ha total |
| Hansen GFC-2024-v1.12 validation | Precision 1.00; recall 0.0377; F1 0.0727 |

The GFW comparison uses patch-level validation. Its perfect precision and low
recall reflect the patch-granularity trade-off: the detected patches match the
major clearing hotspots, while smaller or partial-patch tree losses are often
missed. See [`changes.csv`](changes.csv), [`changes.json`](changes.json), and
[`gfw_validation.png`](gfw_validation.png) for the reported detections and
validation visualization.

All commands accept `--seed` (default `42`) and `--metrics` to select the
structured metrics JSON path. Paths are supplied by command-line arguments;
output paths default to filenames in the current working directory.

## Sanity checks

Run the lightweight preprocessing, model output, tiling, area, and IoU checks
with:

```bash
python -m pytest tests/test_pipeline_shapes.py
```
