from pathlib import Path
import re
import yaml

arch = '''import torch
from torch import nn
from torch.nn import functional as F
from basicsr.utils.registry import ARCH_REGISTRY


def pw(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 1), nn.BatchNorm2d(b), nn.GELU())


def dw(c, k, d=1, block=True):
    conv = nn.Conv2d(c, c, k, padding=d*(k//2), dilation=d, groups=c)
    return nn.Sequential(conv, nn.BatchNorm2d(c), nn.GELU()) if block else conv


class AKF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.local = dw(c, 3, block=False)
        self.dilated = dw(c, 3, 2, block=False)
        self.gate = nn.Conv2d(c, c, 1)
        self.project = pw(c, c)

    def forward(self, x):
        a = self.gate(x.mean((2, 3), keepdim=True)).sigmoid()
        return self.project(a*self.local(x) + (1-a)*self.dilated(x))


class PRF(nn.Module):
    def __init__(self, c):
        super().__init__()
        a = b = c//2
        d = 2*c-a-b
        self.sizes = (a, b, d)
        self.expand = pw(c, 2*c)
        self.a = dw(a, 3)
        self.b = dw(b, 3, 2)
        self.c = dw(d, 5)
        self.project = nn.Sequential(nn.Conv2d(2*c, c, 1), nn.BatchNorm2d(c))
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        a, b, c = self.expand(x).split(self.sizes, dim=1)
        a = self.a(a)
        b = self.b(b + a.mean(1, keepdim=True))
        c = self.c(c + b.mean(1, keepdim=True))
        return x + self.gamma*self.project(torch.cat((a,b,c), 1))


class AFC(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.akf = AKF(c)
        self.prf = PRF(c)
        self.refine = AKF(c)
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        x = self.prf(self.akf(x))
        return x + self.gamma*self.refine(x)


def align(x, size):
    return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode='bilinear', align_corners=False)


@ARCH_REGISTRY.register()
class FlareAnchorNetV8(nn.Module):
    def __init__(self, output_ch=6, multi_stage=1):
        super().__init__()
        assert output_ch == 6 and multi_stage == 1
        widths = (10,20,32,48,80)
        self.stem = nn.Sequential(nn.Conv2d(3,10,3,padding=1), nn.BatchNorm2d(10), nn.GELU())
        self.enc = nn.ModuleList(AFC(c) for c in widths)
        self.down = nn.ModuleList(nn.Sequential(nn.AvgPool2d(2), pw(a,b)) for a,b in zip(widths, widths[1:]))
        self.sap = nn.ModuleList(nn.Sequential(dw(c,3), pw(c,32)) for c in widths)
        self.aggregate = nn.Sequential(pw(160,32), AFC(32))
        self.context = nn.Conv2d(32,16,1)
        self.fusion = nn.Conv2d(29,16,1)
        self.detail = nn.Conv2d(16,16,3,padding=1,groups=16)
        self.clean_head = nn.Conv2d(16,3,1)
        self.flare_head = nn.Conv2d(16,3,1)
        nn.init.zeros_(self.clean_head.weight)
        nn.init.zeros_(self.clean_head.bias)

    def forward(self, rgb):
        x = self.stem(rgb)
        features = []
        for i, block in enumerate(self.enc):
            x = block(x)
            features.append(x)
            if i < 4:
                x = self.down[i](x)
        size = features[1].shape[-2:]
        q = self.aggregate(torch.cat([align(p(e),size) for p,e in zip(self.sap,features)],1))
        g = align(self.context(q), rgb.shape[-2:])
        z = self.fusion(torch.cat((features[0],g,rgb),1))
        z = F.gelu(self.detail(z))
        clean = (rgb + self.clean_head(z)).clamp(0,1)
        flare = self.flare_head(z).sigmoid()
        return torch.cat((clean,flare),1)
'''

model = '''from collections import OrderedDict
import torch
from torch.nn import functional as F
from kornia.metrics import ssim
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.utils.flare_util import predict_flare_from_6_channel
from .deflare_model import DeflareModel


def preservation_losses(clean, gt, lq):
    # Large corrupted-clean differences receive less preservation weight.
    w = torch.exp(-(lq-gt).abs().amax(dim=1,keepdim=True)/0.05)
    mse = (w*(clean-gt).square()).sum() / (3*w.sum()).clamp_min(1.0)
    # A window contributes only to the degree that all its pixels are clean.
    wwin = -F.max_pool2d(-w,11,stride=1)
    smap = ssim(clean,gt,11,max_val=1.0,padding='valid')
    structural = (wwin*(1-smap)).sum() / (3*wwin.sum()).clamp_min(1.0)
    return mse, structural


@MODEL_REGISTRY.register()
class DeflareV8Model(DeflareModel):
    @torch.no_grad()
    def model_ema(self, decay=0.999):
        super().model_ema(decay)
        # BasicSR commonly averages parameters only. Preserve BN running stats.
        src = dict(self.get_bare_model(self.net_g).named_buffers())
        for name, dst in self.net_g_ema.named_buffers():
            dst.copy_(src[name])

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)
        self.deflare, self.flare_hat, self.merge_hat = predict_flare_from_6_channel(self.output,self.gamma)
        l_base = self.l1_pix(self.deflare,self.gt)
        l_flare = self.l1_pix(self.flare_hat,self.flare)
        l_recons = 2*self.l1_pix(self.merge_hat,self.lq)
        v_base = self.l_perceptual(self.deflare,self.gt)
        v_flare = self.l_perceptual(self.flare_hat,self.flare)
        mse, structural = preservation_losses(self.deflare,self.gt,self.lq)
        l_mse = 2*mse
        l_ssim = 0.1*structural
        total = l_base+l_flare+l_recons+v_base+v_flare+l_mse+l_ssim
        if not torch.isfinite(total).all():
            raise FloatingPointError(f'V8 nonfinite loss at {current_iter}')
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net_g.parameters(),1.0,error_if_nonfinite=True)
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(OrderedDict(
            l1_base=l_base,l1_flare=l_flare,l1_recons=l_recons,
            l1=l_base+l_flare+l_recons,l_vgg=v_base+v_flare,
            l_clean_mse=l_mse,l_clean_ssim=l_ssim,l_total=total,grad_norm=norm))
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
'''

qsub = '''#!/bin/bash -l
#$ -N flarev8_200k
#$ -P ec500wc
#$ -l h_rt=24:00:00
#$ -pe omp 8
#$ -l gpus=2
#$ -l gpu_c=8.0
#$ -j y
#$ -cwd

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt
source .venv/bin/activate
set -eo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4

python -u - <<'CHECK'
import torch
from basicsr.archs import build_network
from basicsr.models.deflare_v8_model import preservation_losses
net = build_network(dict(type='FlareAnchorNetV8',output_ch=6,multi_stage=1)).cuda().train()
x = torch.rand(1,3,128,128,device='cuda')
y = net(x)
assert y.shape == (1,6,128,128) and torch.isfinite(y).all()
assert torch.equal(y[:,:3],x), 'Identity initialization failed'
assert y.min() >= 0 and y.max() <= 1
m,s = preservation_losses(y[:,:3],torch.rand_like(x),x)
assert torch.isfinite(m+s)
(y.abs().mean()+m+s).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
print('V8 validation PASS. Parameters:',sum(p.numel() for p in net.parameters()))
CHECK

run_train() {
    python -u -m torch.distributed.run --standalone --nproc_per_node=2 \\
        basicsr/train.py --launcher pytorch \\
        -opt options/random_dataloader/flareanchor_v8_200k.yml "$@"
}

run_train --force_yml name=flareanchor_v8_smoke train:total_iter=50 logger:print_freq=1 logger:save_checkpoint_freq=50
printf '\\nV8 REAL-DATA SMOKE PASSED; STARTING FULL TRAINING\\n'
run_train
'''

root = Path.cwd()
base = root / 'options/random_dataloader/flareanchor_v7_200k.yml'
assert base.is_file(), 'Run from FlareX root'
cfg = yaml.safe_load(base.read_text())
cfg.update(name='flareanchor_v8_200k',model_type='DeflareV8Model',num_gpu=2)
cfg['network_g'] = dict(type='FlareAnchorNetV8',output_ch=6,multi_stage=1)
cfg['path'].update(pretrain_network_g=None,resume_state=None,param_key_g='params',strict_load_g=True)
cfg['datasets']['train']['batch_size_per_gpu'] = 1
cfg['train'].update(total_iter=200000,ema_decay=.999,warmup_iter=-1)
cfg['train']['optim_g']['lr'] = .0001
cfg['train']['l1_opt']['loss_weight'] = .5
cfg['train']['perceptual']['loss_weight'] = .05
cfg['logger'].update(print_freq=100,save_checkpoint_freq=1000)
files = {
    'basicsr/archs/flareanchor_v8_arch.py': arch,
    'basicsr/models/deflare_v8_model.py': model,
    'options/random_dataloader/flareanchor_v8_200k.yml': yaml.safe_dump(cfg,sort_keys=False),
    'train_anchor_v8_200k.qsub': qsub,
}
# Independent evaluator, retaining the repository inference and metrics.
eval_src = root / 'test_evaluate_anchor_v3.py'
eval_job = root / 'eval_anchor_v3.qsub'
if eval_src.is_file() and eval_job.is_file():
    s = eval_src.read_text()
    marker = "    elif model_type=='Uformer':"
    assert s.count(marker) == 1, 'Unexpected evaluator structure'
    s = s.replace(marker, "    elif model_type=='FlareAnchorNetV8':\n        from basicsr.archs.flareanchor_v8_arch import FlareAnchorNetV8\n        model = FlareAnchorNetV8().cuda()\n        model.load_state_dict(load_params(pretrain_dir), strict=True)\n\n"+marker)
    j = eval_job.read_text()
    if 'test_evaluate_anchor_v3.py' in j:
        files['test_evaluate_anchor_v8.py'] = s
        files['eval_anchor_v8.qsub'] = j.replace('test_evaluate_anchor_v3.py','test_evaluate_anchor_v8.py')
for name, s in files.items():
    assert not (root/name).exists(), f'Refusing to overwrite {name}'
    if name.endswith('.py'):
        compile(s,name,'exec')
for name, s in files.items():
    (root/name).write_text(s)
    print('Created:',name)
print('V8 installation PASS; existing V4–V7 files unchanged.')
