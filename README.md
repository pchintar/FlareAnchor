# FlareAnchor: Lightweight Lens Flare Removal

<!-- FLAREANCHOR MODIFICATION NOTICE -->
> **Modification notice:** FlareAnchor is a modified research implementation based on the GPL-3.0-licensed FlareX project. FlareAnchor-specific modifications are by Pranav Chintareddy and Conor Ruane. Modification date: December 6, 2026. Original licensing and attribution notices are retained.

Research implementation of FlareAnchor, a lightweight neural
architecture for single-image lens flare removal.

Developed as a research project at Boston University.

**Authors:** Pranav Chintareddy, Conor Ruane

---

## 1. Project Overview

FlareAnchor investigates parameter-efficient image restoration
for lens flare removal.

The project builds upon the FlareX dataset and restoration
framework while exploring lightweight architectures, optical
guidance, feature interactions, and different reconstruction
objectives.

The objective is to reduce model complexity while retaining
competitive restoration quality.

## 2. Repository Structure

```text
FlareAnchor/
├── basicsr/
│   ├── archs/                 # Network architectures
│   ├── data/                  # Dataset loaders
│   ├── losses/                # Loss implementations
│   ├── models/                # Training models
│   └── utils/                 # Image and flare utilities
│
├── options/
│   ├── random_dataloader/     # Training configurations
│   └── deep_dataloader/       # Original FlareX configurations
│
├── architecture_backups/      # Historical architecture snapshots
├── backups/                   # Earlier implementation snapshots
├── evaluation_backups/        # Evaluation implementation history
│
├── train_anchor*.qsub         # SCC training jobs
├── eval_anchor*.qsub          # SCC evaluation jobs
├── evaluate_anchor.py         # Evaluation utilities
├── test_evaluate.py           # Main evaluation implementation
├── dist_train.sh              # Distributed training
│
├── requirements.txt
├── LICENSE
├── UPSTREAM_README.md
└── README.md
```

## 3. Architecture Development

The repository contains multiple experimental iterations.

| Version | Implementation |
|---------|----------------|
| V1 | FlareAnchorNet |
| V2 | Initial updated implementation |
| V3 | FlareAnchorNetV3 |
| V4 | FlareAnchorNetV4 |
| V5 | FlareAnchorNetV5 |
| V6 | FlareAnchorNetV6 |
| V7 | FlareAnchorNetV7 |
| V8 | FlareAnchorNetV8 |
| V9 | V4 architecture with V3 checkpoint initialization |
| V10 | V4 architecture with 100K checkpoint continuation |

V9 and V10 are experimental training configurations, not
independent network architectures.

The corresponding source implementations are located in
`basicsr/archs/` and `basicsr/models/`.

Historical implementations and configurations are retained
where available.

## 4. Dataset Preparation

The datasets are not included in this repository.

Download the FlareX dataset:

https://www.kaggle.com/datasets/lishenqu/flarex

Download Flickr24K backgrounds:

https://drive.google.com/file/d/1GNFGWfUbgXfELx5fZtjTjU2qqWnEa-Lr/view

Expected directory structure:

```text
dataset/
├── FlareX/
│   ├── Flare2D/
│   │   ├── input/
│   │   └── gt/
│   └── Flare3D/
│       ├── input/
│       └── gt/
└── Flickr24K/
```

Refer to `UPSTREAM_README.md` for additional dataset
preparation details.

## 5. Environment

The project was developed and experimented with on the
Boston University Shared Computing Cluster (SCC).

The experimental environment included:

- PyTorch-based academic ML environment
- Distributed PyTorch training
- NVIDIA GPUs
- Python virtual environment

Install dependencies using:

```bash
pip install -r requirements.txt
```

SCC-specific training scripts use the university's module
and Conda environment configuration.

## 6. Training

Training configurations are located in:

```text
options/random_dataloader/
```

For example, the V10 experiment uses:

```bash
qsub train_anchor_v10_repro_200k.qsub
```

The provided SCC scripts specify GPU allocation,
distributed execution, and training configuration.

Some reproduction configurations require pretrained
checkpoints from earlier experimental stages. These
checkpoints are not distributed in this repository.

## 7. Evaluation

Evaluation scripts and corresponding SCC job files are
provided in the repository.

Examples:

```text
evaluate_anchor.py
evaluate_anchor_scalecheck.py
evaluate_diagnostic.py

eval_anchor.qsub
eval_anchor_v3.qsub
eval_anchor_v5.qsub
eval_anchor_v6.qsub
eval_anchor_v8.qsub
```

Use the evaluation script corresponding to the
architecture and checkpoint being tested.

## 8. Reproducibility

Training configurations are maintained under `options/`.

Historical architecture snapshots are retained separately.

Model checkpoints, datasets, training logs, and generated
experiment directories are intentionally excluded from Git.

For exact reproduction, use the matching configuration,
checkpoint, dataset split, and evaluation implementation.

## 9. Upstream Attribution

This research repository is based on the original FlareX
implementation:

https://github.com/qulishen/FlareX

Original paper:

FlareX: A Physics-Informed Dataset for Lens Flare Removal
via 2D Synthesis and 3D Rendering.

https://arxiv.org/abs/2510.09995

The original README is preserved as `UPSTREAM_README.md`.
Original licensing and attribution notices are retained.

See `LICENSE` for the applicable GPL-3.0 terms.

---

**Project:** FlareAnchor

**Focus:** Lightweight single-image lens flare removal
**Institution:** Boston University


## Citation 📚 | 引用

If you find this work useful, please cite:

```bibtex
@inproceedings{FlareX_lishenqu,
    title={FlareX: A Physics-Informed Dataset for Lens Flare Removal via 2D Synthesis and 3D Rendering},
    author={Lishen, Qu and Zhihao, Liu and Jinshan, Pan and Shihao, Zhou and Jinglei, Shi and Duosheng, Chen and Jufeng, Yang},
    booktitle={Advances in Neural Information Processing Systems},
    year={2025}
}
```
