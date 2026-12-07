from collections import OrderedDict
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
