from collections import OrderedDict
import torch.nn.functional as F
from basicsr.utils.registry import MODEL_REGISTRY
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class FlareAnchorModel(SRModel):

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        losses = OrderedDict()

        if self.cri_pix is not None:
            losses['l_pix'] = self.cri_pix(self.output, self.gt)

        if self.cri_perceptual is not None:
            p, style = self.cri_perceptual(self.output, self.gt)
            if p is not None:
                losses['l_percep'] = p
            if style is not None:
                losses['l_style'] = style

        sum(losses.values()).backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(losses)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
