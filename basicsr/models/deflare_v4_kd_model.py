from collections import OrderedDict

import torch
import torch.nn.functional as F

from kornia.metrics import ssim
from basicsr.archs.uformer_arch import Uformer
from basicsr.models.deflare_v4_model import DeflareV4Model
from basicsr.utils.flare_util import predict_flare_from_6_channel
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class DeflareV4KDModel(DeflareV4Model):

    def init_training_settings(self):
        super().init_training_settings()

        opt = self.opt["distillation"]

        self.teacher = Uformer(
            img_size=512,
            img_ch=3,
            output_ch=6
        ).to(self.device)

        ckpt = torch.load(
            opt["teacher_path"],
            map_location="cpu",
            weights_only=True
        )

        state = ckpt.get("params_ema", ckpt.get("params", ckpt))
        self.teacher.load_state_dict(state, strict=True)

        self.teacher.eval()

        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.kd_weight = float(opt.get("weight", 1.0))

    def optimize_parameters(self, current_iter):

        self.optimizer_g.zero_grad()

        self.output = self.net_g(self.lq)

        # Frozen Uformer teacher.
        with torch.no_grad():
            teacher_output = self.teacher(self.lq)
            teacher_clean, _, _ = predict_flare_from_6_channel(
                teacher_output, self.gamma
            )

        if self.output_ch != 6:
            raise RuntimeError("V9 requires six output channels.")

        self.deflare, self.flare_hat, self.merge_hat = (
            predict_flare_from_6_channel(self.output, self.gamma)
        )

        # Original supervised objectives.
        l1_flare = self.l1_pix(self.flare_hat, self.flare)
        l1_base = self.l1_pix(self.deflare, self.gt)
        l1_recons = self.l1_pix(self.merge_hat, self.lq)

        l1 = l1_flare + l1_base + 2 * l1_recons

        l_vgg_flare = self.l_perceptual(self.flare_hat, self.flare)
        l_vgg_base = self.l_perceptual(self.deflare, self.gt)
        l_vgg = l_vgg_base + l_vgg_flare

        # Clean-region mask.
        mask = self.mask

        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

        if mask.shape[1] != 1:
            mask = mask.amax(dim=1, keepdim=True)

        flare_mask = (mask > 0.5).to(self.deflare.dtype)
        clean_mask = 1.0 - flare_mask

        channels = self.deflare.shape[1]

        denom = (clean_mask.sum() * channels).clamp_min(1.0)

        # Student clean-region MSE.
        clean_mse = (
            (self.deflare - self.gt).square() * clean_mask
        ).sum() / denom

        # Teacher clean-region MSE.
        with torch.no_grad():
            teacher_mse = (
                (teacher_clean - self.gt).square() * clean_mask
            ).sum() / denom

        # Teacher advantage: zero whenever student is better.
        advantage = (
            (clean_mse.detach() - teacher_mse)
            / (clean_mse.detach() + 1e-8)
        ).clamp(0.0, 1.0)

        # Clean-region distillation.
        kd_loss = (
            (self.deflare - teacher_clean).abs() * clean_mask
        ).sum() / denom

        kd = self.kd_weight * advantage * kd_loss

        # Original clean-region SSIM.
        ssim_mask = F.avg_pool2d(
            clean_mask,
            kernel_size=11,
            stride=1,
            padding=5,
            count_include_pad=False
        )

        ssim_mask = (ssim_mask >= 1.0 - 1e-6).to(
            self.deflare.dtype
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

        # Original anchor diversity.
        bare_net = self.get_bare_model(self.net_g)
        anchor_div = bare_net.anchor.last_diversity_loss

        if anchor_div is None:
            raise RuntimeError("Anchor diversity loss missing.")

        train_opt = self.opt["train"]

        w_mse = train_opt.get("clean_mse_weight", 2.0)
        w_ssim = train_opt.get("clean_ssim_weight", 0.1)
        w_div = train_opt.get("anchor_div_weight", 0.01)

        # Original V9 objective + gated distillation.
        l_total = (
            l1
            + l_vgg
            + w_mse * clean_mse
            + w_ssim * clean_ssim
            + w_div * anchor_div
            + kd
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

        loss_dict["kd_loss"] = kd_loss
        loss_dict["kd_weight"] = advantage
        loss_dict["kd"] = kd
        loss_dict["teacher_clean_mse"] = teacher_mse

        loss_dict["clean_fraction"] = clean_mask.mean()
        loss_dict["ssim_valid_fraction"] = ssim_mask.mean()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        l_total.backward()
        self.optimizer_g.step()

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
