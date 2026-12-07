import argparse
import torch
try:
    from basicsr.archs.flareanchor_arch import FlareAnchorNet
except ModuleNotFoundError as e:
    if e.name != 'basicsr':
        raise
    from flareanchor_arch import FlareAnchorNet

p=argparse.ArgumentParser()
p.add_argument('--size',type=int,default=64)
p.add_argument('--device',default='cpu')
p.add_argument('--batch',type=int,default=1)
a=p.parse_args()
torch.set_num_threads(4)
for mode in ({}, {'rgb_control': True}, {'priors':False}, {'anchors':False}, {'split_heads':False}):
    m=FlareAnchorNet(**mode).to(a.device)
    n=sum(p.numel() for p in m.parameters())
    assert n<500000,n
    x=torch.rand(a.batch,3,a.size,a.size,device=a.device)
    y,z=m(x, return_linear=True)
    assert y.shape==x.shape and torch.isfinite(y).all()
    assert y.min()>=0 and y.max()<=1
    target = torch.rand_like(y)
    from torch.nn.functional import l1_loss
    linear_target = torch.where(target <= .04045, target/12.92, ((target+.055)/1.055).pow(2.4))
    (l1_loss(y,target)+l1_loss(z,linear_target)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print(mode or 'full',n,'parameters; forward/backward OK',flush=True)

# Force out-of-range predictions and verify corrective gradients.
from importlib import import_module
encode = import_module(FlareAnchorNet.__module__).encode_srgb
z = torch.tensor([-0.2, 1.2], requires_grad=True)
y = encode(z)
t = torch.tensor([0.05, 0.8])
(y-t).abs().mean().backward(retain_graph=True)
assert torch.equal(z.grad, torch.zeros_like(z))
z.grad = None
((y-t).abs().mean()+(z-t).abs().mean()).backward()
assert z.grad[0] < 0 and z.grad[1] > 0
print('Clipping gradient regression test passed')
