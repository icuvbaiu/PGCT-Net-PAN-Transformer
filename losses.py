import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import MSFA_4X4


class UnsupervisedDemosaicLoss(nn.Module):
    """
    Strictly unsupervised losses using only (mosaic, pan):
      mode='base': exact MSE mosaic + Sobel MSE pan from train_demo(1).py
      mode='phys': L1+MSE mosaic + Sobel L1 pan + PAN-edge-aware spatial TV + spectral smoothness
      mode='full': 'phys' + Equivariant Self-Supervised Cube Loss (PDF p.59)
    """

    def __init__(self, mode: str = "base", equiv_weight: float = 0.5):
        super().__init__()
        self.mode = mode
        self.equiv_weight = equiv_weight

        msfa_kernel = torch.zeros(16, 1, 8, 8, dtype=torch.float32)
        for i in range(4):
            for j in range(4):
                band = int(MSFA_4X4[i, j])
                msfa_kernel[band, 0, i * 2:(i + 1) * 2, j * 2:(j + 1) * 2] = 0.25
        self.register_buffer("msfa_kernel", msfa_kernel)

        kx = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def degrade_to_mosaic(self, hsi: torch.Tensor) -> torch.Tensor:
        out = F.conv2d(hsi, self.msfa_kernel, bias=None, stride=8, groups=hsi.shape[1])
        return F.pixel_shuffle(out, 4)

    def sobel(self, img: torch.Tensor):
        gx = F.conv2d(img, self.kx, stride=1, padding=1)
        gy = F.conv2d(img, self.ky, stride=1, padding=1)
        return gx, gy

    def forward(self, fused: torch.Tensor, mosaic: torch.Tensor, pan: torch.Tensor, model=None):
        mosaic_deg = self.degrade_to_mosaic(fused)
        fused_gray = fused.mean(dim=1, keepdim=True)
        gx_f, gy_f = self.sobel(fused_gray)
        gx_p, gy_p = self.sobel(pan)

        if self.mode == "base":
            l_mosaic = F.mse_loss(mosaic, mosaic_deg)
            l_pan = F.mse_loss(gx_f, gx_p) + F.mse_loss(gy_f, gy_p)
            return l_mosaic + l_pan, {"mosaic": float(l_mosaic.detach()), "pan": float(l_pan.detach())}

        # 1. Exact mosaic observation consistency (L1 + MSE)
        l_mosaic = F.l1_loss(mosaic_deg, mosaic) + 0.5 * F.mse_loss(mosaic_deg, mosaic)

        # 2. PAN spatial gradient consistency (gentle weight to avoid equal-band bias over spe_res)
        l_pan = 0.15 * (F.l1_loss(gx_f, gx_p) + F.l1_loss(gy_f, gy_p))

        # 3. PAN-edge-aware spatial TV (suppresses 2x2 / 4x4 checkerboard artifacts in smooth regions)
        dx_p = torch.abs(pan[:, :, :, 1:] - pan[:, :, :, :-1])
        dy_p = torch.abs(pan[:, :, 1:, :] - pan[:, :, :-1, :])
        wx = torch.exp(-dx_p * 25.0)
        wy = torch.exp(-dy_p * 25.0)
        dx_f = torch.abs(fused[:, :, :, 1:] - fused[:, :, :, :-1])
        dy_f = torch.abs(fused[:, :, 1:, :] - fused[:, :, :-1, :])
        l_tv = 0.05 * (torch.mean(dx_f * wx) + torch.mean(dy_f * wy))

        # 4. Spectral curve smoothness (2nd-order difference along 16 bands)
        spec_d2 = fused[:, 2:, :, :] - 2.0 * fused[:, 1:-1, :, :] + fused[:, :-2, :, :]
        l_spec = 0.05 * torch.mean(torch.abs(spec_d2))

        # 5. Physical range penalty [0, 1]
        l_range = 0.1 * (torch.mean(F.relu(-fused)) + torch.mean(F.relu(fused - 1.0)))

        total = l_mosaic + l_pan + l_tv + l_spec + l_range
        logs = {
            "mosaic": float(l_mosaic.detach()),
            "pan": float(l_pan.detach()),
            "tv": float(l_tv.detach()),
            "spec": float(l_spec.detach()),
        }

        if self.mode == "full" and model is not None and self.equiv_weight > 0:
            # Compute equivariance on 16-sample slice
            sub_b = min(16, fused.shape[0])
            k_rot = random.choice([0, 1, 2, 3])
            sx = random.choice([1, 2, 3, 4, 5, 6, 7])
            sy = random.choice([1, 2, 3, 4, 5, 6, 7])
            fused_t = torch.rot90(fused[:sub_b].detach(), k_rot, dims=(-2, -1)) if k_rot > 0 else fused[:sub_b].detach()
            pan_t = torch.rot90(pan[:sub_b], k_rot, dims=(-2, -1)) if k_rot > 0 else pan[:sub_b]
            fused_t = torch.roll(fused_t, shifts=(sy, sx), dims=(-2, -1))
            pan_t = torch.roll(pan_t, shifts=(sy, sx), dims=(-2, -1))

            pseudo_mosaic = self.degrade_to_mosaic(fused_t)
            pred_t = model(pseudo_mosaic, pan_t)
            l_equiv = F.l1_loss(pred_t[:, :, 8:-8, 8:-8], fused_t[:, :, 8:-8, 8:-8])
            total = total + self.equiv_weight * l_equiv
            logs["equiv"] = float(l_equiv.detach())

        return total, logs
