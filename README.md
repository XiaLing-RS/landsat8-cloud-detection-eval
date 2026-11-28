# Decoder-side attention in Landsat-8 cloud detection — a controlled multi-seed, cross-dataset evaluation

Code and per-seed experimental data for:

> Ling Xia, Xin Xia. "Revisiting decoder-side improvements in Landsat-8
> cloud detection: a controlled multi-seed and multi-target cross-dataset
> evaluation." International Journal of Remote Sensing, 2026.
> DOI: 10.1080/01431161.2026.2753684

## What this is
A controlled **12-configuration ablation** of decoder-side / attention (CBAM)
choices for Landsat-8 cloud-mask segmentation. Models are trained on **38-Cloud**
and evaluated **cross-dataset** on **SPARCS** and **L8 Biome**, with a 7-architecture
SOTA comparison (DeepLabV3+, U-Net, MAnet, UNet++, UNet-ResNet50, SegFormer-B2,
UNet-EfficientNetB4) over multiple random seeds, under strict multi-seed +
confidence-interval reporting to avoid cherry-picking.

**Key finding:** decoder-side attention does not reliably reduce errors; it tends to
over-fire false positives on out-of-domain high-reflectance non-cloud surfaces
(snow/ice, urban, water), independent of cloud fragmentation (confirmed by Grad-CAM).

## Datasets
- **SPARCS** (Landsat-8 cloud & shadow validation) — USGS, DOI [10.5066/F7FB5146](https://doi.org/10.5066/F7FB5146)
- **L8 Biome** (Landsat-8 Cloud Cover Assessment) — USGS, DOI [10.5066/F7251GDH](https://doi.org/10.5066/F7251GDH)
- **38-Cloud** (Mohajerani & Saeedi, 2019) — [SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset](https://github.com/SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset)

## Experimental data & results (archived)
Per-seed results, ablations, cross-dataset inference, sensitivity, stratified and
Grad-CAM analyses are archived on Zenodo:
**DOI [10.5281/zenodo.22143692](https://doi.org/10.5281/zenodo.22143692)** (`Experimental_Data.zip`).

Layout:
- `01_ablation_5seeds/` — 12-config decoder/attention ablation, 5 seeds (+ training history)
- `02_cross_dataset_5seeds/` — SPARCS / L8 Biome cross-dataset inference, 5 seeds
- `03_sota_encoder_3seeds/` — 7-architecture SOTA comparison, 3 seeds
- `04_A3_sensitivity_analysis/` — per-tile IoU, 7 architectures × 3 seeds
- `05_stratified_analysis/` — stratified-by-cloud-coverage analysis
- `06_data_preprocessing/` — step00–step06 pipeline (stratified 60/20/20 split, seed 42)
- `07_*` — Grad-CAM, qualitative predictions, statistical tests
- `09_scripts/` — all Python scripts (pipeline, diagnostics, Grad-CAM)

## Requirements
- Python 3.10+
- `pip install -r requirements.txt`

## Reproduce
Experiments were run on Kaggle (GPU). Scripts in `09_scripts/` read Kaggle input
paths — adapt the `DATA_ROOT` at the top of each script to your environment.

```bash
pip install -q segmentation-models-pytorch timm

# Main training + cross-dataset inference pipeline (12-config ablation × seeds)
python 09_scripts/full_sd_pipeline_kaggle.py

# Failure-mode diagnostics (per-config, per-seed)
python 09_scripts/kaggle_sparcs_failure_mode_diagnostic_12config.py
python 09_scripts/kaggle_l8_failure_mode_diagnostic_12config_5seed.py

# Per-tile IoU + ground-truth statistics
python 09_scripts/compute_per_tile_iou_local.py
python 09_scripts/kaggle_sparcs_38cloud_per_tile_gt_stats.py
python 09_scripts/kaggle_l8_per_tile_gt_stats_4conn.py

# Grad-CAM figures (Fig. 11 / 12)
python 09_scripts/kaggle_gradcam_figure11_and_12_5seed_selection.py
```

## Results
![Grad-CAM: CBAM over-fires FP on high-reflectance surfaces](figures/figure11_sparcs_gradcam.png)

## Citation
If you use this code or data, please cite the paper above.
