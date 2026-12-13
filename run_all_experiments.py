"""Reproduce all benchmark models and ablation experiments."""
import subprocess
import sys


EXPERIMENTS = [
    ["--exp_name", "baseline_cnn_st48", "--model", "baseline_cnn", "--loss_mode", "base", "--stride", "48", "--lr", "1e-4", "--scheduler", "none", "--epochs", "80", "--batch_size", "48"],
    ["--exp_name", "resunet_full", "--model", "resunet", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "swin_full", "--model", "swin_demosaic", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "restormer_full", "--model", "restormer_demosaic", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_loss_base", "--model", "ssct", "--loss_mode", "base", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_loss_phys", "--model", "ssct", "--loss_mode", "phys", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_no_phase", "--model", "ssct_no_phase", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_no_cross", "--model", "ssct_no_cross", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_v4", "--model", "ssct", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
    ["--exp_name", "ssct_no_spec", "--model", "ssct_no_spec", "--loss_mode", "full", "--equiv_weight", "0.6", "--stride", "48", "--epochs", "25", "--batch_size", "48", "--lr", "3e-4", "--scheduler", "cosine", "--amp"],
]


def main():
    for args in EXPERIMENTS:
        cmd = [sys.executable, "-u", "train.py", *args]
        print(">>> Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
