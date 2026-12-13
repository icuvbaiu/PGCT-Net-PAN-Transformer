import math
import torch
import torch.nn.functional as F


def calc_psnr(gt: torch.Tensor, pred: torch.Tensor) -> float:
    """Mean per-band PSNR matching train_demo(1).py (data range [0, 1])."""
    mse = torch.mean((gt - pred) ** 2, dim=(0, 2, 3)).clamp(min=1e-12)
    psnr = 10.0 * torch.mean(torch.log10(1.0 / mse))
    return float(psnr.item())


def _gaussian_1d(window_size: int, sigma: float, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _create_window(window_size: int, channel: int, sigma: float, device, dtype):
    w1d = _gaussian_1d(window_size, sigma, device, dtype).unsqueeze(1)
    w2d = w1d.mm(w1d.t()).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channel, 1, window_size, window_size).contiguous()


def calc_ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    channel = img1.size(1)
    window = _create_window(window_size, channel, sigma, img1.device, img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channel) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return float(ssim_map.mean().item())


def calc_sam(gt: torch.Tensor, pred: torch.Tensor) -> float:
    """Spectral Angle Mapper (in degrees, lower is better)."""
    eps = 1e-8
    dot = torch.sum(gt * pred, dim=1)
    norm_gt = torch.norm(gt, dim=1)
    norm_pred = torch.norm(pred, dim=1)
    cos_theta = torch.clamp(dot / (norm_gt * norm_pred + eps), -1.0 + 1e-7, 1.0 - 1e-7)
    angles = torch.acos(cos_theta) * (180.0 / math.pi)
    return float(angles.mean().item())


def calc_ergas(gt: torch.Tensor, pred: torch.Tensor, ratio: int = 8) -> float:
    """ERGAS across spatial ratio (default 8 = MSFA 4 * spatial_ratio 2, lower is better)."""
    eps = 1e-8
    rmse_per_band = torch.sqrt(torch.mean((gt - pred) ** 2, dim=(0, 2, 3)) + eps)
    mean_per_band = torch.mean(gt, dim=(0, 2, 3)).clamp(min=eps)
    ergas = (100.0 / ratio) * torch.sqrt(torch.mean((rmse_per_band / mean_per_band) ** 2))
    return float(ergas.item())


def evaluate_all(gt: torch.Tensor, pred: torch.Tensor) -> dict:
    pred_c = pred.clamp(0.0, 1.0)
    return {
        "psnr": calc_psnr(gt, pred_c),
        "ssim": calc_ssim(gt, pred_c),
        "sam": calc_sam(gt, pred_c),
        "ergas": calc_ergas(gt, pred_c, ratio=8),
    }
