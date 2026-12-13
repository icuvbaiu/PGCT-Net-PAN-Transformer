import os
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import MSFA_4X4, msfa_filter
from losses import UnsupervisedDemosaicLoss
from metrics import evaluate_all
from models import build_model


class SmokeTests(unittest.TestCase):
    def test_msfa_degradation_consistency(self):
        rng = np.random.default_rng(0)
        hsi_np = rng.uniform(0.0, 1.0, size=(16, 16, 16)).astype(np.float32)
        hsi_t = torch.from_numpy(hsi_np).permute(2, 0, 1).unsqueeze(0)

        lrms = torch.nn.functional.avg_pool2d(hsi_t, 2, 2)[0].permute(1, 2, 0).numpy()
        mosaic_np = msfa_filter(lrms, MSFA_4X4)
        mosaic_from_np = torch.from_numpy(mosaic_np).permute(2, 0, 1).unsqueeze(0)

        crit = UnsupervisedDemosaicLoss(mode="base")
        mosaic_from_torch = crit.degrade_to_mosaic(hsi_t)
        self.assertTrue(torch.allclose(mosaic_from_np, mosaic_from_torch, atol=1e-5))

    def test_models_and_losses(self):
        mosaic = torch.rand(2, 1, 32, 32)
        pan = torch.rand(2, 1, 64, 64)
        for name in ["baseline_cnn", "resunet", "swin_demosaic", "restormer_demosaic", "ssct_no_spec", "ssct_full"]:
            model = build_model(name, num_bands=16)
            out = model(mosaic, pan)
            self.assertEqual(tuple(out.shape), (2, 16, 64, 64))

        pgct = build_model("ssct_no_spec", num_bands=16)
        out = pgct(mosaic, pan)
        for mode in ["base", "phys", "full"]:
            crit = UnsupervisedDemosaicLoss(mode=mode, equiv_weight=0.6)
            loss, logs = crit(out, mosaic, pan, model=pgct if mode == "full" else None)
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("mosaic", logs)

    def test_metrics_perfect_match(self):
        gt = torch.rand(1, 16, 32, 32)
        res = evaluate_all(gt, gt)
        self.assertGreater(res["psnr"], 100.0)
        self.assertGreater(res["ssim"], 0.9999)
        self.assertLess(res["sam"], 0.05)


if __name__ == "__main__":
    unittest.main()
