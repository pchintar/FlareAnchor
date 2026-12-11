# FlareAnchor: Lightweight Lens Flare Removal

FlareAnchor is a lightweight, anchor-guided network for single-image lens flare removal.

**Authors:** Pranav Chintareddy and Conor Ruane  
**Institution:** Boston University

## Overview

FlareAnchor combines RGB input with five parameter-free image-guidance maps, then uses a compact encoder–decoder with learned global feature anchors to predict the clean image and flare component.

The network has **413,743 trainable parameters**.

## Architecture

The input consists of RGB plus five fixed guidance maps:

- Luminance.
- Normalized local contrast at Gaussian scales \(\sigma=3\) and \(\sigma=15\).
- Sobel edge magnitude.
- Chromatic spread.

These eight channels pass through a four-scale encoder with widths \(16, 32, 72, 136\). Gated blocks provide local feature processing; the two coarsest encoder stages also use depthwise \(1\times11\) and \(11\times1\) filters for directional context.

At the bottleneck, **12 learned global feature anchors** aggregate and redistribute information across spatial locations. A skip-connected decoder restores spatial detail. Two sigmoid RGB heads predict the clean image and flare component.

The anchors are learned feature summaries, not estimates of physical light-source locations.

## Training

### Data

Training composites are generated online from:

- **23,949** clean Flickr24K photographs.
- **9,500** FlareX 2D flare templates.

The 3,000 FlareX 3D renders are not used. The **100 real FlareX test pairs and their masks** are reserved for evaluation.

For each training sample, a clean background and sampled flare layer are combined. Training uses \(512\times512\) crops and random flips. Flare augmentation includes rotation, scaling from 0.8 to 1.5, translation up to 300 pixels, and shearing up to \(20^\circ\). The background receives gamma/gain variation and small noise; the flare receives brightness/colour variation and Gaussian blur. The composition gamma is sampled uniformly from 1.8 to 2.2.

### Objective

The weighted pixel loss supervises the clean estimate, flare estimate, and their recomposition:

\[
L_1=0.5\left(\|\hat J-J\|_1+\|\hat F-F\|_1+2\|\hat I-I\|_1\right).
\]

The gamma-aware recomposition is

\[
\hat I=\operatorname{clip}\!\left[
  \left(\hat J^{\gamma_s}+\hat F^{\gamma_s}\right)^{1/\gamma_s},
  10^{-7},1\right],
\]

where \(\gamma_s\) is sampled during synthetic composition. The full objective is

\[
L=L_1+0.5L_{\mathrm{VGG}}+2L_{\mathrm{MSE}}
  +0.1L_{\mathrm{SSIM}}+0.01L_{\mathrm{div}}.
\]

VGG19 perceptual loss is applied to both predicted components. The clean-region MSE and SSIM terms use the synthetic flare mask; SSIM is evaluated only on \(11\times11\) windows fully outside that mask. The diversity term discourages redundant anchor-assignment maps.

### Optimization

- Optimizer: Adam, learning rate \(10^{-4}\), betas \((0.9,0.99)\), no weight decay.
- Hardware: two SCC GPUs, one \(512\times512\) crop per GPU (global batch size 2).
- Schedule: 200,000 iterations.
- EMA decay: 0.999.

## Dataset preparation

The datasets are not included in this repository.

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
    └── Flare2D test data (training flare templates only)

# Keep the 100 real test pairs and their masks in separate directories.
# Supply those three directory paths to the evaluation command.
```

The evaluation folders should contain the same 100 image names in `input/`, `gt/`, and `mask/`. In the masks, white pixels indicate flare-affected regions.

## Environment

The project uses PyTorch and the BasicSR training framework. Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The supplied SCC job script uses the Boston University academic-ML environment.

## Evaluation

Evaluation is performed on the **100 real FlareX test pairs**. The checkpoint is not included in the repository; provide the trained 200K checkpoint when submitting the job.

From the repository root on the BU SCC, run:

```bash
qsub eval_flareanchor.qsub \
  --input dataset/FlareX/test/input \
  --gt dataset/FlareX/test/gt \
  --mask dataset/FlareX/test/mask \
  --output results/flareanchor_200k \
  --model_path /path/to/net_g_200000.pth
```

The evaluation script resizes each input to \(512\times512\), runs the network, and reconstructs the restored image using the clean-head residual correction:

\[
I_{\mathrm{restored}}=I-\operatorname{Resize}\left(I_{512}-\hat J_{512}\right).
\]

It then applies the project’s highlight-region blending step (threshold 0.97), saves restored images, computes per-image metrics, and reports their averages.

Outputs are written to:

- `results/flareanchor_200k/restored/`: restored test images.
- `results/flareanchor_200k/metrics.csv`: per-image metrics.
- `results/flareanchor_200k/summary.txt`: mean metrics over the test set.

The reported metrics are:

- **PSNR, SSIM, LPIPS:** full-image metrics.
- **PSNR-Clean:** PSNR computed only on pixels outside the flare mask.
- **SSIM-nonmask:** SSIM after zero-filling flare-masked pixels in both images. This is a project-specific measure, not the official FlareX masked-SSIM protocol.

## Results

Results on the 100 real FlareX test images:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR-Clean ↑ | SSIM-nonmask ↑ |
|---|---:|---:|---:|---:|---:|
| Identity | 16.467 | 0.5906 | 0.1522 | 18.593 | 0.6073 |
| RGB-only control (5K) | 16.757 | 0.6069 | 0.1502 | 18.894 | 0.6239 |
| **FlareAnchorNet (200K)** | **18.488** | 0.5655 | **0.1413** | **22.434** | 0.6022 |
| Uformer (released) | 20.636 | **0.6575** | 0.1328 | 25.459 | **0.6922** |

FlareAnchor improves PSNR, LPIPS, and PSNR-Clean over identity, but its full-image SSIM and SSIM-nonmask are lower. The released Uformer checkpoint performs better across the reported metrics and has approximately 20.47M parameters, compared with 0.414M for FlareAnchor (about 49.5 times as many). Since Uformer uses its own released training recipe, this is a reference comparison rather than a fully controlled training comparison.

## Repository contents

- `basicsr/`: network, data, loss, model, and utility implementations.
- `options/`: training and baseline configurations.
- `evaluate_flareanchor.py`: evaluation on the real FlareX test set.
- `eval_flareanchor.qsub`: BU SCC evaluation job.
- `UPSTREAM_README.md`: original upstream documentation.

Datasets, checkpoints, training logs, and generated experiment outputs are excluded from Git.

## Upstream attribution and license

This repository is based on the [FlareX implementation](https://github.com/qulishen/FlareX) and retains its original attribution and licensing notices.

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
