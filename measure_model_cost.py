import torch
import csv
from pathlib import Path
from PIL import Image
import numpy as np
from torch import nn
from fvcore.nn import FlopCountAnalysis

from basicsr.archs.flareanchor_v4_arch import FlareAnchorNetV4
from basicsr.archs.uformer_arch import Uformer

torch.set_num_threads(4)

MODELS = [
    (
        "FlareAnchorNet",
        FlareAnchorNetV4,
        "experiments/flareanchor_v9_scratch_100k/models/net_g_200000.pth"
    ),
    (
        "Uformer",
        lambda: Uformer(img_size=512, img_ch=3, output_ch=6),
        "pretrained_flarex/Uformer.pth"
    )
]

def get_weights(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    for key in ("params_ema", "params", "state_dict", "net_g", "model"):
        if isinstance(ckpt, dict) and isinstance(ckpt.get(key), dict):
            ckpt = ckpt[key]
            break

    for prefix in ("module.", "net_g."):
        if ckpt and all(k.startswith(prefix) for k in ckpt):
            ckpt = {k[len(prefix):]: v for k, v in ckpt.items()}

    return ckpt

class ForwardOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        y = self.model(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        if isinstance(y, dict):
            y = y.get("output", y.get("out"))
        return y

image_path = Path("dataset/FlareX/test/input/00078.png")
im = np.asarray(
    Image.open(image_path).convert("RGB").resize(
        (512, 512), Image.Resampling.BICUBIC
    ),
    dtype=np.float32
) / 255.
H, W = im.shape[:2]

print(f"\nInput resolution: {W} x {H}")

x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)

results = []

for name, constructor, checkpoint in MODELS:
    path = Path(checkpoint)
    assert path.exists(), f"Missing checkpoint: {path}"

    model = constructor()
    weights = get_weights(path)
    model.load_state_dict(weights, strict=True)
    model.eval()

    params = sum(p.numel() for p in model.parameters())

    param_mb = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    state_mb = sum(
        t.numel() * t.element_size()
        for t in model.state_dict().values()
        if torch.is_tensor(t)
    ) / (1024 ** 2)

    checkpoint_mb = path.stat().st_size / (1024 ** 2)

    wrapped = ForwardOnly(model)

    analysis = FlopCountAnalysis(wrapped, x)
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)

    with torch.no_grad():
        flops = analysis.total()

    unsupported = analysis.unsupported_ops()

    results.append({
        "Model": name,
        "Parameters": params,
        "Weight_MB": state_mb,
        "Parameter_MB": param_mb,
        "Checkpoint_MB": checkpoint_mb,
        "GFLOPs": flops / 1e9,
    })

    print(f"\n===== {name} =====")
    print(f"Parameters:       {params:,}")
    print(f"Parameter MB:     {param_mb:.3f}")
    print(f"Weight MB:        {state_mb:.3f}")
    print(f"Checkpoint MB:    {checkpoint_mb:.3f}")
    print(f"Inference GFLOPs: {flops/1e9:.4f}")
    print(f"Unsupported ops:  {unsupported}")

    del model, wrapped

with open("model_cost_comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nSaved model_cost_comparison.csv")
