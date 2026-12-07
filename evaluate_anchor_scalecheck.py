import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from basicsr.archs.flareanchor_arch import FlareAnchorNet

ROOT = Path("dataset/FlareX/test")
OUT = Path("results/flareanchor_v2_scalecheck")
CKPT = "experiments/flareanchor_v2_ddp/models/net_g_30000.pth"
CONFIG = "options/random_dataloader/flareanchor_v2.yml"
SIZE, OVERLAP, BATCH = 512, 128, 8

def files(p):
    return sorted(x for x in Path(p).iterdir()
                  if x.suffix.lower() in
                  (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

def read(p):
    return np.array(Image.open(p).convert("RGB"))

def to_u8(x):
    return np.rint(x.squeeze(0).permute(1,2,0).cpu().numpy()
                   .clip(0,1)*255).astype(np.uint8)

def starts(n):
    assert n >= SIZE
    s = list(range(0, n-SIZE+1, SIZE-OVERLAP))
    if s[-1] != n-SIZE:
        s.append(n-SIZE)
    return s

def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    xs, gs, ms = files(ROOT/"input"), files(ROOT/"gt"), files(ROOT/"mask")
    assert len(xs) == len(gs) == len(ms) == 100
    assert [p.stem for p in xs] == [p.stem for p in gs] == [p.stem for p in ms]

    cfg = yaml.safe_load(Path(CONFIG).read_text())["network_g"].copy()
    cfg.pop("type")
    model = FlareAnchorNet(**cfg)

    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck.get("params_ema", ck.get("params", ck)), strict=True)
    model = model.cuda().eval()

    def forward(x):
        y = model(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        return y[:, :3]

    resize_small = T.Resize((SIZE, SIZE), antialias=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"whole").mkdir(exist_ok=True)
    (OUT/"tiled").mkdir(exist_ok=True)

    w = torch.hann_window(SIZE, periodic=False, device="cuda").clamp_min(0.05)
    window = (w[:,None]*w[None,:])[None,None]

    rows = []

    with torch.inference_mode():
        for i, (xp,gp,mp) in enumerate(zip(xs,gs,ms)):
            ori = T.ToTensor()(Image.open(xp).convert("RGB")).unsqueeze(0).cuda()
            gt = read(gp)
            H,W = ori.shape[-2:]
            assert gt.shape[:2] == (H,W)

            # Existing whole-image inference
            small = resize_small(ori)
            global_pred = forward(small)
            global_delta = global_pred-small
            whole = (
                ori + T.Resize((H,W),antialias=True)(global_delta)
            ).clamp(0,1)

            # Native-resolution tiled inference
            coords = [(y,x) for y in starts(H) for x in starts(W)]
            accum = torch.zeros_like(ori)
            denom = torch.zeros((1,1,H,W),device="cuda")

            for j in range(0,len(coords),BATCH):
                batch_coords = coords[j:j+BATCH]
                patches = torch.cat([
                    ori[:,:,y:y+SIZE,x:x+SIZE]
                    for y,x in batch_coords
                ],dim=0)

                pred = forward(patches)
                delta = pred-patches

                for k,(y,x) in enumerate(batch_coords):
                    accum[:,:,y:y+SIZE,x:x+SIZE] += delta[k:k+1]*window
                    denom[:,:,y:y+SIZE,x:x+SIZE] += window

            tiled = (ori+accum/denom.clamp_min(1e-8)).clamp(0,1)

            a,b = to_u8(whole),to_u8(tiled)
            Image.fromarray(a).save(OUT/"whole"/f"{xp.stem}.png")
            Image.fromarray(b).save(OUT/"tiled"/f"{xp.stem}.png")

            mask = read(mp)[...,0] > 127

            row = {
                "image":xp.name,
                "whole_PSNR":psnr(gt,a,data_range=255),
                "tiled_PSNR":psnr(gt,b,data_range=255),
                "delta_PSNR":psnr(gt,b,data_range=255)-psnr(gt,a,data_range=255),
                "whole_SSIM":ssim(gt,a,channel_axis=-1,data_range=255),
                "tiled_SSIM":ssim(gt,b,channel_axis=-1,data_range=255),
                "delta_SSIM":ssim(gt,b,channel_axis=-1,data_range=255)-ssim(gt,a,channel_axis=-1,data_range=255),
                "whole_mask_white":psnr(gt[mask],a[mask],data_range=255),
                "tiled_mask_white":psnr(gt[mask],b[mask],data_range=255),
                "whole_mask_black":psnr(gt[~mask],a[~mask],data_range=255),
                "tiled_mask_black":psnr(gt[~mask],b[~mask],data_range=255),
            }
            rows.append(row)
            print(f"{i+1:03d}/100 {xp.name} | "
                  f"PSNR {row['whole_PSNR']:.3f} -> "
                  f"{row['tiled_PSNR']:.3f} | "
                  f"Delta {row['delta_PSNR']:+.3f}",flush=True)

    with (OUT/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    keys=[k for k in rows[0] if k!="image"]
    summary="\n".join(f"{k}: {np.mean([r[k] for r in rows]):.6f}" for k in keys)
    (OUT/"ans.txt").write_text(summary+"\n")
    print("\n===== FINAL 100-IMAGE RESULTS =====\n"+summary)

if __name__=="__main__":
    main()
