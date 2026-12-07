
from collections import OrderedDict

import torch
import torch.nn.functional as F

from kornia.metrics import ssim

from basicsr.models.deflare_model import DeflareModel
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class DeflareV4Model(DeflareModel):

    def optimize_parameters(self, current_iter):

        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        if self.output_ch != 6:
            raise RuntimeError("V4 requires six output channels.")

        self.deflare, self.flare_hat, self.merge_hat = (
            __import__(
                "basicsr.utils.flare_util",
                fromlist=["predict_flare_from_6_channel"]
            ).predict_flare_from_6_channel(self.output, self.gamma)
        )

        # Original L1 objectives.
        l1_flare = self.l1_pix(self.flare_hat, self.flare)
        l1_base = self.l1_pix(self.deflare, self.gt)
        l1_recons = self.l1_pix(self.merge_hat, self.lq)

        l1 = l1_flare + l1_base + 2 * l1_recons

        # Original VGG perceptual objectives.
        l_vgg_flare = self.l_perceptual(self.flare_hat, self.flare)
        l_vgg_base = self.l_perceptual(self.deflare, self.gt)
        l_vgg = l_vgg_base + l_vgg_flare

        # Synthetic flare mask: 1 = flare-affected, 0 = clean.
        mask = self.mask

        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

        if mask.shape[1] != 1:
            mask = mask.amax(dim=1, keepdim=True)

        flare_mask = (mask > 0.5).to(dtype=self.deflare.dtype)
        clean_mask = 1.0 - flare_mask

        channels = self.deflare.shape[1]

        # Clean-region MSE in the same [0,1] image domain
        # used by the PSNR evaluation.
        mse_denom = (clean_mask.sum() * channels).clamp_min(1.0)

        clean_mse = (
            (self.deflare - self.gt).square() * clean_mask
        ).sum() / mse_denom

        # Clean-region SSIM.
        # Erode the mask by the SSIM window radius so that
        # SSIM windows never cross flare-affected pixels.
        ssim_mask = F.avg_pool2d(
            clean_mask,
            kernel_size=11,
            stride=1,
            padding=5,
            count_include_pad=False
        )

        ssim_mask = (ssim_mask >= 1.0 - 1e-6).to(
            dtype=self.deflare.dtype
        )

        ssim_map = ssim(
            self.deflare,
            self.gt,
            window_size=11,
            max_val=1.0
        )

        ssim_denom = (ssim_mask.sum() * channels).clamp_min(1.0)

        clean_ssim = (
            (1.0 - ssim_map) * ssim_mask
        ).sum() / ssim_denom

        # Anchor diversity from the existing 12 anchors.
        bare_net = self.get_bare_model(self.net_g)
        anchor_div = bare_net.anchor.last_diversity_loss

        if anchor_div is None:
            raise RuntimeError("Anchor diversity loss was not computed.")

        train_opt = self.opt["train"]

        w_mse = train_opt.get("clean_mse_weight", 2.0)
        w_ssim = train_opt.get("clean_ssim_weight", 0.1)
        w_div = train_opt.get("anchor_div_weight", 0.01)

        # Combined objective.
        l_total = (
            l1
            + l_vgg
            + w_mse * clean_mse
            + w_ssim * clean_ssim
            + w_div * anchor_div
        )

        loss_dict = OrderedDict()

        loss_dict["l1_recons"] = 2 * l1_recons
        loss_dict["l1_flare"] = l1_flare
        loss_dict["l1_base"] = l1_base
        loss_dict["l1"] = l1

        loss_dict["l_vgg"] = l_vgg
        loss_dict["l_vgg_base"] = l_vgg_base
        loss_dict["l_vgg_flare"] = l_vgg_flare

        loss_dict["clean_mse"] = clean_mse
        loss_dict["clean_ssim"] = clean_ssim
        loss_dict["anchor_div"] = anchor_div

        loss_dict["clean_fraction"] = clean_mask.mean()
        loss_dict["ssim_valid_fraction"] = ssim_mask.mean()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        l_total.backward()
        self.optimizer_g.step()

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
