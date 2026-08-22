# JEDI: JEPA-to-Edge Distillation for Efficient Cropland Segmentation from Satellite Imagery

Official code for **JEDI**, a two-stage cross-architecture knowledge
distillation framework that transfers an I-JEPA (ViT-H/16) representation
into a compact SegFormer student for cropland segmentation from
Sentinel-2 imagery.

<p align="center">
  <img src="assets/architecture.png" alt="JEDI framework" width="900"/>
</p>

<!-- TODO: replace the image above with the final architecture figure
     (Fig. 2 from the paper), placed at assets/architecture.png -->

---

## Overview

Large self-supervised vision models provide strong representations for
remote-sensing segmentation but are too expensive to deploy at the
satellite or field edge. JEDI distills such a representation from a
large isotropic I-JEPA ViT teacher into a compact hierarchical SegFormer
student in two stages:

- **Stage 1 — Representation Alignment.** The student encoder is
  trained, with no segmentation labels, to reproduce the frozen
  teacher's latent token representation through a lightweight
  cross-architecture alignment module (linear projection + spatial
  resampling).
- **Stage 2 — Tri-Objective Joint Refinement.** The aligned student is
  jointly optimized with (i) supervised segmentation loss, (ii)
  temperature-scaled response distillation from the teacher's
  predictions, and (iii) a **persistent** feature-alignment term that
  remains active throughout task adaptation, rather than being dropped
  after pretraining as in conventional pipelines.

At inference, only the student encoder and decode head are deployed;
the teacher, its decoder, and the alignment module are discarded.

---

## Repository Contents

This repository contains the **training and evaluation code** only.

```
JEDI/
├── train.py          # two-stage training script (Stage 1 + Stage 2)
├── assets/
│   └── architecture.png
├── LICENSE
└── README.md
```

Figure-generation, checkpoint-inference, and benchmarking utilities used
to produce the paper's figures and tables are not included in this
repository.

No pretrained checkpoints or preprocessed data are distributed with this
repository. To reproduce results, you will need to (1) obtain the
CalCROP21 dataset and a fine-tuned I-JEPA teacher checkpoint yourself,
and (2) run training from scratch using `train.py` below.

---

## Requirements

This code depends on standard deep learning and remote-sensing
libraries, including:

- Python 3.9+
- PyTorch
- 🤗 Transformers (`IJepaModel`, `SegformerForSemanticSegmentation`)
- torchmetrics
- NumPy
- tqdm

No `requirements.txt` is provided; install the above (and any
transitive dependencies reported at runtime) in your environment before
running the script.

---

## Data Preparation

`train.py` expects the CalCROP21 directory layout:

```
<root_path>/
├── IMAGE_GRIDS/
│   └── <tile_name>_IMAGE.npy      # (T, C, H, W) Sentinel-2 stack
├── STATT_GRIDS/
│   └── <tile_name>_STATT.npy      # (H, W) CDL-derived crop labels
└── GRID_SPLITS/
    ├── TRAIN_SET.npy              # array of tile-name strings
    ├── TEST_SET.npy
    └── VALIDATION_SET.npy
```

Cropland labels are binarized as `label < 22` (cultivated vs.
non-cultivated). Each multi-temporal tile is reduced to a single
three-channel composite by selecting the acquisition with maximal
mean NDVI before training and inference.

You will also need a **fine-tuned I-JEPA teacher checkpoint**
(`--teacher_ckpt`), containing a `state_dict` with `model.`-prefixed
keys, as produced by fine-tuning `facebook/ijepa_vith16_1k` with a
convolutional decoder head for binary segmentation.

---

## Usage

Run the full two-stage pipeline (Stage 1 runs automatically if no
Stage 1 checkpoint is found; otherwise it is skipped):

```bash
python3 train.py \
  --root_path /path/to/ACCEPTABLE_GRIDS \
  --splits_folder /path/to/ACCEPTABLE_GRIDS/GRID_SPLITS \
  --teacher_ckpt /path/to/teacher_checkpoint.ckpt \
  --segformer_variant b0 \
  --save_dir models \
  --device_id 0
```

### Key arguments

| Argument | Description | Default |
|---|---|---|
| `--segformer_variant` | Student backbone: `b0`, `b1`, or `b2` | `b0` |
| `--crop_size` | Input crop resolution | `448` |
| `--batch_size` | Batch size | `8` |
| `--s1_epochs` / `--s2_epochs` | Epochs for Stage 1 / Stage 2 | `40` / `50` |
| `--kd_temp` | Response-distillation temperature $\tau$ | `2.0` |
| `--alpha` / `--beta` / `--gamma` | Loss weights for $\mathcal{L}_{seg}$ / $\mathcal{L}_{resp}$ / $\mathcal{L}_{feat}$ | `1.0` / `0.5` / `0.5` |
| `--teacher_ckpt` | Path to fine-tuned I-JEPA teacher checkpoint | — |
| `--teacher_hf` | HuggingFace teacher backbone ID | `facebook/ijepa_vith16_1k` |
| `--save_dir` | Output directory for checkpoints | `models` |
| `--use_wandb` | Enable Weights & Biases logging | `False` |

Run `python3 train.py --help` for the complete list of options.

### Outputs

- `models/stage1_student_<variant>.pt` — Stage 1 encoder checkpoint.
- `models/stage2_best_<variant>.pt` — best Stage 2 checkpoint (by test
  loss), containing the student encoder, decode head, and projection
  state dicts along with the corresponding epoch, test loss, and test
  mIoU.

---

## Method Summary

| Component | Description |
|---|---|
| Teacher | I-JEPA ViT-H/16 (≈639M params), frozen, fine-tuned for cropland segmentation |
| Student | SegFormer (MiT-B0 / B1 / B2), hierarchical 4-stage encoder + all-MLP decode head |
| Alignment module | Linear projection + bilinear spatial resampling from student's terminal-stage features to the teacher's token space |
| Stage 1 loss | $\mathcal{L}_{align}$ — MSE between aligned student and teacher tokens |
| Stage 2 loss | $\mathcal{L} = \alpha\,\mathcal{L}_{seg} + \beta\,\mathcal{L}_{resp} + \gamma\,\mathcal{L}_{feat}$ |

On **CalCROP21**, JEDI-B0 (4.04M parameters) reaches 68.0 mIoU — a
16.0-point improvement over the non-distilled student and within 2.0
points of the 639M-parameter teacher's 70.0 mIoU.

---

<!--
## Citation

If you use this code, please cite:

```bibtex
@inproceedings{bhaumik2026jedi,
  title     = {JEDI: JEPA-to-Edge Distillation for Efficient Cropland Segmentation from Satellite Imagery},
  author    = {Bhaumik, Kishor Kumar and Roque dos Santos, Nicolas and Chen, Jia and Papalexakis, Evangelos E.},
  booktitle = {IEEE International Conference on Big Data (BigData)},
  year      = {2026}
}
```
-->

<!-- TODO: update with final publication details (volume/pages/DOI) once available -->

---

## License

This project is released under the [MIT License](LICENSE).
