import argparse
import csv
from pathlib import Path

import lpips
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.utils import save_image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from basicsr.archs.flareanchor_v4_arch import FlareAnchorNetV4
from basicsr.utils.flare_util import blend_light_source


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def paired_files(inputs, targets, label):
    if len(inputs) != len(targets) or not inputs:
        raise ValueError(
            f"{label}: expected matching non-empty folders; "
            f"found {len(inputs)} inputs and {len(targets)} files"
        )
    if [p.stem for p in inputs] != [p.stem for p in targets]:
        raise ValueError(f"{label}: filenames do not match between folders")


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_state(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        return checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    return checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FlareAnchor on the real FlareX test set."
    )
    parser.add_argument("--input", required=True, help="FlareX test input directory")
    parser.add_argument("--gt", required=True, help="Ground-truth directory")
    parser.add_argument("--mask", required=True, help="Flare-mask directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--model_path", required=True, help="Trained model checkpoint")
    parser.add_argument(
        "--mask-white-clean",
        action="store_true",
        help="Use white mask pixels as clean regions; default is white = flare-affected",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    inputs = image_files(args.input)
    targets = image_files(args.gt)
    masks = image_files(args.mask)
    paired_files(inputs, targets, "input/ground truth")
    paired_files(inputs, masks, "input/mask")

    if len(inputs) != 100:
        print(f"WARNING: expected 100 real test pairs, found {len(inputs)}")

    model = FlareAnchorNetV4().to(device)
    model.load_state_dict(load_state(args.model_path), strict=True)
    model.eval()
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameter_count:,}")
    if parameter_count != 413743:
        print("WARNING: parameter count differs from the reported FlareAnchor model")

    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    to_tensor = T.ToTensor()
    resize_512 = T.Resize((512, 512), antialias=True)

    output_dir = Path(args.output)
    restored_dir = output_dir / "restored"
    restored_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, (input_path, gt_path, mask_path) in enumerate(
        zip(inputs, targets, masks), start=1
    ):
        input_array = load_rgb(input_path)
        gt_array = load_rgb(gt_path)
        mask_array = np.asarray(
            Image.open(mask_path).convert("L"), dtype=np.uint8
        )

        if input_array.shape != gt_array.shape:
            raise ValueError(
                f"Input/GT size mismatch for {input_path.name}: "
                f"{input_array.shape} vs {gt_array.shape}"
            )
        if mask_array.shape != gt_array.shape[:2]:
            raise ValueError(
                f"Mask size mismatch for {mask_path.name}: "
                f"{mask_array.shape} vs {gt_array.shape[:2]}"
            )

        original = to_tensor(input_array).unsqueeze(0).to(device)
        small = resize_512(original)
        _, _, height, width = small.shape
        side = int(np.ceil(max(height, width) / 16) * 16)
        padded = torch.zeros((1, 3, side, side), device=device, dtype=small.dtype)
        valid = torch.zeros((1, 1, side, side), device=device, dtype=small.dtype)
        top, left = (side - height) // 2, (side - width) // 2
        padded[:, :, top:top + height, left:left + width] = small
        valid[:, :, top:top + height, left:left + width] = 1

        prediction = model(padded)
        if prediction.shape[1] != 6:
            raise RuntimeError(
                f"Expected six output channels, received {prediction.shape[1]}"
            )
        prediction = torch.masked_select(prediction, valid.bool()).reshape(
            1, 6, height, width
        )
        clean_prediction = prediction[:, :3]
        resize_original = T.Resize(original.shape[-2:], antialias=True)
        restored = original - resize_original(small - clean_prediction)
        restored = blend_light_source(original, restored, threshold=0.97).clamp(0, 1)

        restored_path = restored_dir / f"{index:05d}.png"
        save_image(restored, restored_path)
        prediction = load_rgb(restored_path)

        lpips_input = to_tensor(gt_array).unsqueeze(0).to(device)
        lpips_prediction = to_tensor(prediction).unsqueeze(0).to(device)
        # Keep the [0,1] input convention used for the reported project metrics.
        lpips_value = float(
            perceptual(lpips_input, lpips_prediction, normalize=False).item()
        )

        row = {
            "image": input_path.name,
            "PSNR": float(
                peak_signal_noise_ratio(gt_array, prediction, data_range=255)
            ),
            "SSIM": float(
                structural_similarity(
                    gt_array, prediction, channel_axis=-1, data_range=255
                )
            ),
            "LPIPS": lpips_value,
        }

        flare_mask = mask_array > 127
        clean_region = ~flare_mask
        if args.mask_white_clean:
            clean_region = flare_mask

        if not clean_region.any():
            raise ValueError(f"No clean-region pixels found in {mask_path.name}")

        row["PSNR-Clean"] = float(
            peak_signal_noise_ratio(
                gt_array[clean_region], prediction[clean_region], data_range=255
            )
        )

        gt_nonmask = gt_array.copy()
        pred_nonmask = prediction.copy()
        gt_nonmask[~clean_region] = 0
        pred_nonmask[~clean_region] = 0
        row["SSIM-nonmask"] = float(
            structural_similarity(
                gt_nonmask, pred_nonmask, channel_axis=-1, data_range=255
            )
        )

        rows.append(row)
        print(
            f"[{index:03d}/{len(inputs):03d}] {input_path.name}: "
            + ", ".join(f"{key}={value:.4f}" for key, value in row.items()
                        if key != "image"),
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["image", "PSNR", "SSIM", "LPIPS", "PSNR-Clean", "SSIM-nonmask"]
    with (output_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        key: float(np.mean([row[key] for row in rows]))
        for key in fields[1:]
    }
    summary_text = "\n".join(f"{key}: {value:.6f}" for key, value in summary.items())
    (output_dir / "summary.txt").write_text(summary_text + "\n")
    print("\nMean metrics over", len(rows), "images:")
    print(summary_text)


if __name__ == "__main__":
    main()
