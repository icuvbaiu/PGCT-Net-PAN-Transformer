import argparse
import os
import time
import numpy as np
from PIL import Image
import torch

from dataset import CAVEDemosaicDataset
from metrics import evaluate_all
from models import build_model


def hsi_to_rgb(cube: np.ndarray) -> np.ndarray:
    rgb = np.stack([cube[14], cube[5], cube[0]], axis=-1)
    p99 = np.percentile(rgb, 99.5)
    if p99 > 1e-6:
        rgb = rgb / p99
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Inference & evaluation for PGCT-Net")
    parser.add_argument("--model", type=str, default="ssct_no_spec", help="Model name (ssct_no_spec = PGCT-Net)")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/pgct_net_cave.pth")
    parser.add_argument("--data_root", type=str, default="./data/CAVE")
    parser.add_argument("--save_dir", type=str, default="./outputs")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic smoke inference without CAVE dataset")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, num_bands=16).to(device)
    if os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        print(f"[Infer] Loaded checkpoint: {args.ckpt}")
    else:
        print(f"[Infer] Warning: checkpoint {args.ckpt} not found, using random weights.")
    model.eval()

    os.makedirs(args.save_dir, exist_ok=True)

    if args.synthetic:
        mosaic = torch.rand(1, 1, 256, 256, device=device)
        pan = torch.rand(1, 1, 512, 512, device=device)
        with torch.no_grad():
            t0 = time.time()
            pred = model(mosaic, pan).clamp(0.0, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t0) * 1000.0
        print(f"[Synthetic] Output shape: {tuple(pred.shape)} | Time: {dt:.1f} ms")
        return

    val_ds = CAVEDemosaicDataset(args.data_root, split="val", cache_dir="./cache")
    totals = {"psnr": 0.0, "ssim": 0.0, "sam": 0.0, "ergas": 0.0}
    with torch.no_grad():
        for i in range(len(val_ds)):
            mosaic, pan, gt, name = val_ds[i]
            m_t = mosaic.unsqueeze(0).to(device)
            p_t = pan.unsqueeze(0).to(device)
            g_t = gt.unsqueeze(0).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            pred = model(m_t, p_t).clamp(0.0, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t0) * 1000.0

            res = evaluate_all(g_t, pred)
            for k in totals:
                totals[k] += res[k] / len(val_ds)

            stem = os.path.splitext(name)[0]
            Image.fromarray(hsi_to_rgb(pred[0].cpu().numpy())).save(
                os.path.join(args.save_dir, f"{stem}_pred_rgb.png")
            )
            print(
                f"  {name:24s} | PSNR={res['psnr']:.3f} dB | SSIM={res['ssim']:.4f} | "
                f"SAM={res['sam']:.3f}° | ERGAS={res['ergas']:.3f} | {dt:.1f} ms"
            )

    print(
        f"[Avg] PSNR={totals['psnr']:.3f} dB | SSIM={totals['ssim']:.4f} | "
        f"SAM={totals['sam']:.3f}° | ERGAS={totals['ergas']:.3f}"
    )


if __name__ == "__main__":
    main()
