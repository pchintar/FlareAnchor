# FlareAnchor: Lightweight Lens Flare Removal

FlareAnchor is a compact, anchor-guided network for single-image lens flare removal. It combines parameter-free image guidance, multi-scale convolutional processing, and learned global feature anchors to predict the clean image and flare component.

**Authors:** Pranav Chintareddy ([pchintar@bu.edu](mailto:pchintar@bu.edu)) and Conor Ruane ([ruane@bu.edu](mailto:ruane@bu.edu))

## Overview

The released network is **FlareAnchorNetV4**, with **413,743 trainable parameters**. The V9 label refers to the final training runs/configurations, not a separate network architecture.

This release contains two selected checkpoints:

- **Primary — 200K non-distilled model:** trained without teacher distillation.
- **Supplementary — 100K Uformer teacher-guided model:** initialized from a FlareAnchor checkpoint and further trained with guidance from the released Uformer model.

Only these two final checkpoints are included; intermediate checkpoints and training logs are not part of the release.

## Architecture

The network concatenates RGB input with five parameter-free guidance maps:

- Luminance.
- Normalized local contrast at Gaussian scales \(\sigma=3\) and \(\sigma=15\).
- Sobel edge magnitude.
- Chromatic spread.

The resulting eight-channel input passes through a four-scale encoder with channel widths \(16, 32, 72, 136\). Gated convolutional blocks provide local feature processing. The two coarsest encoder stages also use depthwise directional filters \(1\times11\) and \(11\times1\).

At the bottleneck, **12 learned global feature anchors** aggregate and redistribute information across spatial locations. A skip-connected decoder reconstructs spatial detail, and two sigmoid RGB heads predict the clean image and flare component. The anchors are learned feature summaries, not estimates of physical light-source locations.

## Training

### Data

Training composites are generated online from:

- **23,949** clean Flickr24K photographs.
- **9,500** FlareX 2D flare templates.

The FlareX 3D renders are not used. The **100 real FlareX test pairs and their masks** are reserved for evaluation.

Training uses \(512\times512\) crops and random flips. Flare augmentation includes rotation, scaling from 0.8 to 1.5, translation, and shearing. Backgrounds receive gamma/gain variation and small noise; flare layers receive brightness/colour variation and Gaussian blur. Composition gamma is sampled uniformly from 1.8 to 2.2.

### Primary model objective

The primary model uses weighted pixel supervision for the clean estimate, flare estimate, and recomposition:

\[
L_{\mathrm{pix}} =
0.5\left(
\|\hat J-J\|_1+
\|\hat F-F\|_1+
2\|\hat I-I\|_1
\right).
\]

The complete objective is:

\[
L =
L_{\mathrm{pix}}
+0.5L_{\mathrm{VGG}}
+2L_{\mathrm{MSE}}
+0.1L_{\mathrm{SSIM}}
+0.01L_{\mathrm{div}}.
\]

VGG19 perceptual loss supervises both predicted components. Clean-region MSE and SSIM use the synthetic flare mask, and the diversity term discourages redundant anchor-assignment maps.

The primary run uses Adam (learning rate \(10^{-4}\), betas \((0.9,0.99)\)), EMA decay 0.999, and 200,000 total iterations. The supplementary model uses Uformer teacher guidance for 100,000 iterations.

Training configurations and SCC job scripts are provided in the repository. The released checkpoints can be used directly for evaluation without rerunning training.

## Dataset preparation

Datasets are not included in this repository. Download:

- [FlareX dataset](https://www.kaggle.com/datasets/lishenqu/flarex)
- [Flickr24K backgrounds](https://drive.google.com/file/d/1GNFGWfUbgXfELx5fZtjTjU2qqWnEa-Lr/view)

Arrange the files as follows:

```text
dataset/
├── Flickr24K/
└── FlareX/
    ├── Flare2D/
    │   ├── input/
    │   └── gt/
    └── test/
        ├── input/
        ├── gt/
        └── mask/
```

The evaluation folders must contain matching filenames for all 100 test pairs. White mask pixels indicate flare-affected regions.

## Environment

The project uses PyTorch and the BasicSR training framework. Install dependencies with:

```bash
pip install -r requirements.txt
```

The supplied SCC job scripts use the academic-ML Conda environment.

## Released checkpoints

| Role | Checkpoint | Training |
|---|---|---:|
| **Primary** | [flareanchor_scratch_200k.pth](checkpoints/flareanchor_scratch_200k.pth) | 200K iterations, no teacher distillation |
| Supplementary | [flareanchor_kd_100k.pth](checkpoints/flareanchor_kd_100k.pth) | 100K iterations, Uformer teacher-guided |

Both checkpoints use the FlareAnchorNetV4 architecture and contain **413,743 trainable parameters**.

## Evaluation

Evaluation uses the 100 real FlareX test pairs and the same inference implementation for both checkpoints. From the repository root on the SCC, submit the primary model:

```bash
qsub eval_anchor_v3.qsub \
  --input dataset/FlareX/test/input \
  --gt dataset/FlareX/test/gt \
  --mask dataset/FlareX/test/mask \
  --output results/flareanchor_scratch_200k \
  --model_path checkpoints/flareanchor_scratch_200k.pth \
  --model_type FlareAnchorNetV4
```

For the supplementary teacher-guided model:

```bash
qsub eval_anchor_v3.qsub \
  --input dataset/FlareX/test/input \
  --gt dataset/FlareX/test/gt \
  --mask dataset/FlareX/test/mask \
  --output results/flareanchor_kd_100k \
  --model_path checkpoints/flareanchor_kd_100k.pth \
  --model_type FlareAnchorNetV4
```

The evaluator resizes each input to \(512\times512\), runs the model, and applies the clean-head residual correction before resizing the restored result to its original resolution. It saves restored images and per-image/mean metric results under the requested output directory.

### Metrics

- **PSNR:** full-image peak signal-to-noise ratio.
- **SSIM:** full-image structural similarity.
- **LPIPS:** learned perceptual similarity.
- **PSNR-Clean:** PSNR computed only on pixels outside the flare mask.
- **SSIM-nonmask:** SSIM after zero-filling flare-masked pixels in both images. This is a project-specific measure, not the official FlareX masked-SSIM protocol.

## Results

Mean results on the 100 real FlareX test images:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR-Clean ↑ | SSIM-nonmask ↑ |
|---|---:|---:|---:|---:|---:|
| Identity | 16.4673 | 0.5906 | 0.1522 | 18.5930 | 0.6073 |
| **FlareAnchorNetV4 (200K, primary)** | **18.4878** | 0.5655 | **0.1413** | 22.4343 | 0.6022 |
| FlareAnchorNetV4 (100K, teacher-guided) | 18.6240 | **0.5839** | 0.1417 | **22.6382** | **0.6204** |
| Uformer (released reference) | 20.6364 | 0.6575 | 0.13275 | 25.4589 | 0.6922 |

The teacher-guided model modestly improves PSNR, SSIM, PSNR-Clean, and SSIM-nonmask over the primary model, while LPIPS is slightly worse. It is therefore reported as a supplementary experiment; the 200K non-distilled model remains the primary result.

FlareAnchorNetV4 has **413,743 parameters**, compared with **20,473,888** for the evaluated Uformer configuration—approximately **49.5 times fewer parameters**. Uformer achieves higher scores across the reported metrics; this is a reference comparison using its released checkpoint and training recipe, not a controlled comparison of training schedules.

## Repository contents

- `basicsr/archs/`: network architectures.
- `basicsr/models/`: training model implementations, including the teacher-guided model.
- `basicsr/data/` and `basicsr/losses/`: data and loss implementations.
- `options/random_dataloader/`: training configurations.
- `train_anchor_v9_*.qsub`: SCC training job scripts.
- `eval_anchor_v3.qsub` and `test_evaluate_anchor_v3.py`: evaluation entry point and implementation.
- `measure_model_cost.py` and `model_cost_comparison.csv`: model-size comparison.
- `checkpoints/`: the two released final checkpoints.
- `UPSTREAM_README.md`: original upstream documentation.

Datasets, intermediate checkpoints, training logs, and generated experiment outputs are not included.

## Upstream attribution and license

This repository is based on the [FlareX implementation](https://github.com/qulishen/FlareX), with its original attribution and licensing notices retained.

**FlareX paper:** *FlareX: A Physics-Informed Dataset for Lens Flare Removal via 2D Synthesis and 3D Rendering.*

- [Paper](https://arxiv.org/abs/2510.09995)
- [Original repository](https://github.com/qulishen/FlareX)

See [LICENSE](LICENSE) for the applicable GPL-3.0 terms. The original README is preserved as [UPSTREAM_README.md](UPSTREAM_README.md).

```bibtex
@inproceedings{FlareX_lishenqu,
    title={FlareX: A Physics-Informed Dataset for Lens Flare Removal via 2D Synthesis and 3D Rendering},
    author={Lishen, Qu and Zhihao, Liu and Jinshan, Pan and Shihao, Zhou and Jinglei, Shi and Duosheng, Chen and Jufeng, Yang},
    booktitle={Advances in Neural Information Processing Systems},
    year={2025}
}
```
