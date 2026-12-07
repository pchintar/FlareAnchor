import torch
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
