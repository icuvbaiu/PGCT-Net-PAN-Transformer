import argparse
import json
import os
import random
import time
import numpy as np
import torch

from dataset import CAVEDemosaicDataset
from losses import UnsupervisedDemosaicLoss
from metrics import evaluate_all
from models import build_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_val(model, val_items, device, use_amp: bool = False, save_preds_path: str = None):
    model.eval()
    totals = {"psnr": 0.0, "ssim": 0.0, "sam": 0.0, "ergas": 0.0}
    per_image = {}
    t_inf = []
    preds_dict = {}
    with torch.no_grad():
        for mosaic, pan, gt, name in val_items:
            torch.cuda.synchronize()
            t0 = time.time()
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(mosaic, pan).float()
            else:
                pred = model(mosaic, pan)
            torch.cuda.synchronize()
            t_inf.append((time.time() - t0) * 1000.0)
            m = evaluate_all(gt, pred)
            per_image[name] = m
            for k in totals:
                totals[k] += m[k]
            if save_preds_path is not None:
                preds_dict[name] = pred[0].clamp(0.0, 1.0).cpu().numpy()
    n = len(val_items)
    avg = {k: v / n for k, v in totals.items()}
    avg["inf_ms"] = sum(t_inf) / len(t_inf)
    if save_preds_path is not None:
        np.savez_compressed(save_preds_path, **preds_dict)
    return avg, per_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--loss_mode", type=str, default="full", choices=["base", "phys", "full"])
    parser.add_argument("--equiv_weight", type=float, default=0.5)
    parser.add_argument("--data_root", type=str, default="./data/CAVE")
    parser.add_argument("--out_root", type=str, default="./runs")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_dir = os.path.join(args.out_root, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    train_ds = CAVEDemosaicDataset(args.data_root, split="train", cache_dir="./cache", train_size=64, stride=args.stride)
    val_ds = CAVEDemosaicDataset(args.data_root, split="val", cache_dir="./cache")

    # Preload onto GPU for zero DataLoader overhead
    train_m = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).to(device)
    train_p = torch.stack([train_ds[i][1] for i in range(len(train_ds))]).to(device)
    val_items = [
        (val_ds[i][0].unsqueeze(0).to(device), val_ds[i][1].unsqueeze(0).to(device), val_ds[i][2].unsqueeze(0).to(device), val_ds[i][3])
        for i in range(len(val_ds))
    ]
    n_train = train_m.shape[0]

    model = build_model(args.model, num_bands=16).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    criterion = UnsupervisedDemosaicLoss(mode=args.loss_mode, equiv_weight=args.equiv_weight).to(device)

    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        if args.model != "baseline_cnn"
        else torch.optim.Adam(model.parameters(), lr=args.lr)
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        if args.scheduler == "cosine"
        else None
    )

    history = []
    best_psnr = -1.0
    best_metrics = None
    best_per_image = None
    t_start = time.time()

    print(
        f"=== Start {args.exp_name} | model={args.model} ({params_m:.3f}M) | "
        f"loss={args.loss_mode} | epochs={args.epochs} | amp={args.amp} ===",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        steps = 0
        for i in range(0, n_train, args.batch_size):
            idx = perm[i:i + args.batch_size]
            mosaic, pan = train_m[idx], train_p[idx]
            optimizer.zero_grad(set_to_none=True)

            if args.amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fused = model(mosaic, pan)
                    loss, _ = criterion(fused, mosaic, pan, model=model if args.loss_mode == "full" else None)
            else:
                fused = model(mosaic, pan)
                loss, _ = criterion(fused, mosaic, pan, model=model if args.loss_mode == "full" else None)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_loss += float(loss.detach().item())
            steps += 1

        if scheduler is not None:
            scheduler.step()

        ep_loss /= max(steps, 1)
        val_avg, per_img = evaluate_val(model, val_items, device, use_amp=args.amp)

        row = {
            "epoch": epoch,
            "loss": ep_loss,
            "psnr": val_avg["psnr"],
            "ssim": val_avg["ssim"],
            "sam": val_avg["sam"],
            "ergas": val_avg["ergas"],
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": time.time() - t_start,
        }
        history.append(row)

        if val_avg["psnr"] > best_psnr:
            best_psnr = val_avg["psnr"]
            best_metrics = {**val_avg, "best_epoch": epoch, "params_m": params_m}
            best_per_image = per_img
            torch.save(model.state_dict(), os.path.join(exp_dir, "best.pth"))

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"[{args.exp_name}] Ep {epoch:03d}/{args.epochs} | loss={ep_loss:.5f} | "
                f"PSNR={val_avg['psnr']:.3f} | SSIM={val_avg['ssim']:.4f} | "
                f"SAM={val_avg['sam']:.3f} | ERGAS={val_avg['ergas']:.3f} | "
                f"best={best_psnr:.3f} (ep {best_metrics['best_epoch']})",
                flush=True,
            )
            with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    # Reload best weights and save final validation predictions for plotting
    model.load_state_dict(torch.load(os.path.join(exp_dir, "best.pth"), map_location=device))
    best_avg, best_per_image = evaluate_val(
        model, val_items, device, use_amp=args.amp, save_preds_path=os.path.join(exp_dir, "val_preds.npz")
    )
    best_metrics.update(best_avg)
    total_time = time.time() - t_start
    best_metrics["train_time_s"] = total_time

    with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "best": best_metrics, "per_image": best_per_image}, f, indent=2)

    print(
        f"=== Done {args.exp_name} in {total_time:.1f}s | Best PSNR={best_metrics['psnr']:.3f}, "
        f"SSIM={best_metrics['ssim']:.4f}, SAM={best_metrics['sam']:.3f}, ERGAS={best_metrics['ergas']:.3f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
