import torch
from torch import nn
from torch.nn import functional as F


def linearize(x):
    x = x.clamp(0, 1)
    return torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055).pow(2.4))


def encode_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= .0031308, 12.92 * x, 1.055 * x.clamp_min(.0031308).pow(1 / 2.4) - .055)


class Guidance(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('rgb_weights', torch.tensor([.2126, .7152, .0722]).view(1, 3, 1, 1))
        for s in (3, 15):
            t = torch.arange(-3*s, 3*s+1, dtype=torch.float32)
            k = torch.exp(-t.square() / (2*s*s))
            self.register_buffer(f'g{s}', (k/k.sum()).view(1, 1, 1, -1))
        k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        self.register_buffer('sobel', torch.stack([k, k.T]).unsqueeze(1))

    def blur(self, y, k):
        p = k.shape[-1] // 2
        y = F.conv2d(F.pad(y, (p,p,0,0), mode='replicate'), k)
        return F.conv2d(F.pad(y, (0,0,p,p), mode='replicate'), k.transpose(-1,-2))

    def forward(self, x):
        y = (x * self.rgb_weights).sum(1, keepdim=True)
        contrasts = []
        for k in (self.g3, self.g15):
            mu = self.blur(y, k)
            contrasts.append((y-mu)/(y+mu+1e-3))
        edge = F.conv2d(F.pad(y, (1,1,1,1), mode='replicate'), self.sobel)
        edge = edge.square().sum(1,keepdim=True).add(1e-8).sqrt()
        chroma = x.amax(1,keepdim=True) - x.amin(1,keepdim=True)
        return torch.cat([x, y, *contrasts, edge, chroma], 1)


class PhotometricNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(4, c // 2)

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.cat((self.norm(a), b), dim=1)


class GlobalChannelMix(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        f = x.flatten(2)
        q = F.normalize(f.float(), p=2, dim=-1, eps=1e-6)
        a = torch.bmm(q, q.transpose(1, 2))
        a = a.softmax(dim=-1).to(f.dtype)
        y = torch.bmm(a, f)
        return 0.5 * (x + y.reshape(b, c, h, w))


class GatedBlock(nn.Module):
    def __init__(self, c, directional=False):
        super().__init__()
        self.c = c
        self.groups = 4
        self.norm = PhotometricNorm(c)
        self.mix = GlobalChannelMix() if c >= 48 else nn.Identity()

        self.expand = nn.Conv2d(c, 2*c, 1, groups=4)
        self.dw = nn.Conv2d(
            2*c, 2*c, 3, padding=1, groups=2*c
        )

        self.h = nn.Conv2d(
            2*c, 2*c, (1, 11),
            padding=(0, 5), groups=2*c
        ) if directional else None

        self.v = nn.Conv2d(
            2*c, 2*c, (11, 1),
            padding=(5, 0), groups=2*c
        ) if directional else None

        self.project = nn.Conv2d(c, c, 1, groups=4)

    def forward(self, x):
        z = self.expand(self.mix(self.norm(x)))
        h = self.dw(z)

        if self.h is not None:
            gate = torch.sigmoid(h)
            h = h + (
                gate * self.h(z) +
                (1.0 - gate) * self.v(z)
            )

        b, _, height, width = h.shape
        h = h.reshape(
            b, self.groups, 2,
            self.c // self.groups, height, width
        )

        a, b = h.unbind(dim=2)
        h = (a * torch.sigmoid(b)).flatten(1, 2)

        return x + self.project(h)


class GlobalAnchors(nn.Module):
    def __init__(self, c=136, k=12):
        super().__init__()
        self.key = nn.Linear(c, k, bias=False)
        self.query = nn.Linear(c, k, bias=False)
        self.out = nn.Linear(c, c, bias=False)
        self.gamma = nn.Parameter(torch.tensor(.1))

    def forward(self, x):
        b, c, h, w = x.shape
        f = x.flatten(2).transpose(1, 2)

        assignments = self.key(f).softmax(dim=1).transpose(1, 2)

        anchors = assignments @ f

        z = f + self.gamma * (
            self.query(f).softmax(dim=-1) @ self.out(anchors)
        )

        return z.transpose(1, 2).reshape(b, c, h, w)

def stage(c,n,directional=False):
    return nn.Sequential(*(GatedBlock(c, directional and i==0) for i in range(n)))


class Down(nn.Sequential):
    def __init__(self, a,b):
        super().__init__(nn.Conv2d(a,a,3,2,1,groups=a), nn.Conv2d(a,b,1))


class Up(nn.Module):
    def __init__(self,a,b,n):
        super().__init__()
        self.reduce = nn.Conv2d(a,b,1)
        self.fuse = nn.Conv2d(2*b,b,1)
        self.blocks = stage(b,n)

    def forward(self,x,skip):
        x = F.interpolate(self.reduce(x), size=skip.shape[-2:], mode='bilinear', align_corners=False)
        fused = self.fuse(torch.cat([x, skip], 1))
        gate = torch.sigmoid(x)
        return self.blocks(fused + gate * skip)



class FlareAnchorNetV7(nn.Module):
    def __init__(self, output_ch=6, multi_stage=1):
        assert output_ch == 6 and multi_stage == 1
        super().__init__()

        self.guidance = Guidance()
        self.stem = nn.Conv2d(8, 16, 3, padding=1)

        self.enc = nn.ModuleList([
            stage(c, n, i >= 2)
            for i, (c, n) in enumerate(
                zip([16, 24, 48, 64], [1, 2, 3, 4])
            )
        ])

        self.down = nn.ModuleList([
            Down(a, b)
            for a, b in zip([16, 24, 48], [24, 48, 64])
        ])

        self.anchor = GlobalAnchors(c=64, k=12)
        self.up = nn.ModuleList([
            Up(64, 48, 2),
            Up(48, 24, 2),
            Up(24, 16, 1)
        ])

        self.clean_head = nn.Conv2d(16, 3, 3, padding=1)
        self.flare_head = nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, rgb):
        x = self.stem(self.guidance(rgb))

        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < 3:
                skips.append(x)
                x = self.down[i](x)

        x = self.anchor(x)

        for block, skip in zip(self.up, reversed(skips)):
            x = block(x, skip)

        clean = self.clean_head(x).sigmoid()
        flare = self.flare_head(x).sigmoid()
        return torch.cat((clean, flare), dim=1)

# BasicSR auto-imports *_arch.py; standalone execution is used by smoke_test.py.
if __package__ == 'basicsr.archs':
    from basicsr.utils.registry import ARCH_REGISTRY
    ARCH_REGISTRY.register()(FlareAnchorNetV7)
