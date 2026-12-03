#!/usr/bin/env python3
"""Train/evaluate LW-EDSR-ECA on the repository's UC Merced SR dataset.

Expected data layout (created by prepare_LR_data.py):
  data/edsr_data/x1/{train,val,test}/<class>/*.png
  data/edsr_data/x2/{train,val,test}/<class>/*.png
  data/edsr_data/x3/{train,val,test}/<class>/*.png
  data/edsr_data/x3_hr/{train,val,test}/<class>/*.png
  data/edsr_data/x4/{train,val,test}/<class>/*.png

For x3, x3_hr is the matching HR target folder. For x2/x4, x1 is used.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from skimage.metrics import structural_similarity

from src.model import lw_edsr_eca


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def image_files(root):
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_split(root, split):
    candidates = [root / split]
    if split == "test":
        candidates.append(root / "tet")
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Cannot find split '{split}' under {root}. "
        "Expected train/val/test (or tet for test)."
    )


class PairedScaleUC(Dataset):
    """Paired UC Merced LR/HR dataset with synchronized augmentation."""

    def __init__(self, data_dir, split, scale, augment=False):
        self.data_dir = Path(data_dir)
        self.scale = int(scale)
        self.augment = augment

        lr_root = self.data_dir / f"x{scale}"
        hr_folder = "x3_hr" if scale == 3 else "x1"
        self.lr_root = find_split(lr_root, split)
        self.hr_root = find_split(self.data_dir / hr_folder, split)
        self.pairs = []

        for lr_path in image_files(self.lr_root):
            relative_path = lr_path.relative_to(self.lr_root)
            hr_path = self.hr_root / relative_path
            if not hr_path.is_file():
                raise FileNotFoundError(
                    f"HR counterpart missing for {lr_path}; expected {hr_path}"
                )

            with Image.open(lr_path) as im:
                lr_size = im.size
            with Image.open(hr_path) as im:
                hr_size = im.size

            expected = (lr_size[0] * scale, lr_size[1] * scale)
            if hr_size != expected:
                raise ValueError(
                    f"Incorrect x{scale} pair:\n"
                    f" LR: {lr_path} ({lr_size})\n"
                    f" HR: {hr_path} ({hr_size})\n"
                    f" Expected HR size: {expected}"
                )
            self.pairs.append((lr_path, hr_path))

        if not self.pairs:
            raise RuntimeError(f"No paired images for x{scale}, split={split}")
        print(f"[Dataset] x{scale} {split}: {len(self.pairs)} pairs")

    @staticmethod
    def load_image(path):
        with Image.open(path) as im:
            array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        lr_path, hr_path = self.pairs[index]
        lr = self.load_image(lr_path)
        hr = self.load_image(hr_path)

        if self.augment:
            if random.random() < 0.5:
                lr, hr = TF.hflip(lr), TF.hflip(hr)
            if random.random() < 0.5:
                lr, hr = TF.vflip(lr), TF.vflip(hr)
            k = random.randint(0, 3)
            if k:
                lr = torch.rot90(lr, k, dims=(-2, -1))
                hr = torch.rot90(hr, k, dims=(-2, -1))

        relative_path = str(lr_path.relative_to(self.lr_root))
        return lr, hr, relative_path


def calculate_psnr(sr, hr):
    mse = torch.mean((sr - hr) ** 2).item()
    return float("inf") if mse == 0 else -10.0 * np.log10(mse)


def calculate_ssim(sr, hr):
    sr_np = (
        sr.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    )
    hr_np = (
        hr.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    )
    return float(structural_similarity(
        hr_np, sr_np, data_range=1.0, channel_axis=-1
    ))


def save_image(tensor, path):
    array = (
        tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0
    ).round().astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_or_nan(values):
    return float(np.mean(values)) if values else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, output_dir=None, split="test"):
    model.eval()
    rows = []
    for lr, hr, relative_paths in loader:
        lr_device = lr.to(device) * 255.0
        hr_device = hr.to(device) * 255.0
        sr = model(lr_device).clamp(0, 255)
        bicubic = F.interpolate(
            lr_device, size=hr_device.shape[-2:],
            mode="bicubic", align_corners=False
        ).clamp(0, 255)

        for i, relative_path in enumerate(relative_paths):
            sr_img = (sr[i] / 255.0).clamp(0, 1)
            hr_img = (hr_device[i] / 255.0).clamp(0, 1)
            bicubic_img = (bicubic[i] / 255.0).clamp(0, 1)
            rows.append({
                "split": split,
                "image": relative_path,
                "bicubic_psnr_db": calculate_psnr(bicubic_img, hr_img),
                "bicubic_ssim": calculate_ssim(bicubic_img, hr_img),
                "lw_edsr_eca_psnr_db": calculate_psnr(sr_img, hr_img),
                "lw_edsr_eca_ssim": calculate_ssim(sr_img, hr_img),
            })
            if output_dir is not None:
                save_image(sr_img, Path(output_dir) / relative_path)
    return rows


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser(
        description="Train LW-EDSR-ECA on UC Merced for x2, x3, or x4 SR."
    )
    parser.add_argument("--scale", type=int, choices=[2, 3, 4], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/edsr_data"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resblocks", type=int, default=8)
    parser.add_argument("--n-feats", type=int, default=32)
    parser.add_argument("--res-scale", type=float, default=1.0)
    parser.add_argument("--eca-kernel-size", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size and patience must be positive")
    if args.lr <= 0 or args.n_resblocks < 1 or args.n_feats < 1:
        parser.error("lr, n-resblocks and n-feats must be positive")
    if args.eca_kernel_size < 1 or args.eca_kernel_size % 2 == 0:
        parser.error("--eca-kernel-size must be a positive odd integer")

    set_seed(args.seed)
    device = get_device()
    experiment_name = f"lw_edsr_eca_x{args.scale}_{args.seed}"
    if args.output_dir is None:
        args.output_dir = Path("outputs") / experiment_name
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Experiment       : {experiment_name}")
    print(f"Scale            : x{args.scale}")
    print(f"Device           : {device}")
    print(f"Residual blocks  : {args.n_resblocks}")
    print(f"Feature channels : {args.n_feats}")
    print(f"ECA kernel       : {args.eca_kernel_size}")
    print(f"Output directory : {args.output_dir}")
    print("=" * 72)

    train_set = PairedScaleUC(args.data_dir, "train", args.scale, augment=True)
    val_set = PairedScaleUC(args.data_dir, "val", args.scale, augment=False)
    test_set = PairedScaleUC(args.data_dir, "test", args.scale, augment=False)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, num_workers=args.workers
    )
    test_loader = DataLoader(
        test_set, batch_size=1, shuffle=False, num_workers=args.workers
    )

    model_args = argparse.Namespace(
        scale=[args.scale], rgb_range=255, n_colors=3,
        n_resblocks=args.n_resblocks, n_feats=args.n_feats,
        res_scale=args.res_scale, eca_kernel_size=args.eca_kernel_size,
    )
    model = lw_edsr_eca.make_model(model_args).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_path = args.output_dir / "best_model.pth"
    history_path = args.output_dir / "training_history.csv"

    best_val_l1 = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    start_epoch = 1

    if args.resume and checkpoint_path.is_file():
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_val_l1 = checkpoint["val_pixel_l1"]
        best_epoch = checkpoint["epoch"]
        start_epoch = best_epoch + 1
        print(f"Resuming from epoch {best_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_losses = []
        synchronize_device(device)
        train_start = time.perf_counter()

        for lr, hr, _ in train_loader:
            lr = lr.to(device) * 255.0
            hr = hr.to(device) * 255.0
            optimizer.zero_grad(set_to_none=True)
            prediction = model(lr)
            loss = criterion(prediction, hr)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.detach().item())

        synchronize_device(device)
        train_seconds = time.perf_counter() - train_start

        model.eval()
        val_losses, val_psnr, val_ssim = [], [], []
        synchronize_device(device)
        val_start = time.perf_counter()
        with torch.no_grad():
            for lr, hr, _ in val_loader:
                lr = lr.to(device) * 255.0
                hr = hr.to(device) * 255.0
                prediction = model(lr)
                val_losses.append(criterion(prediction, hr).item())
                pred01 = (prediction / 255.0).clamp(0, 1)
                hr01 = (hr / 255.0).clamp(0, 1)
                val_psnr.append(calculate_psnr(pred01[0], hr01[0]))
                val_ssim.append(calculate_ssim(pred01[0], hr01[0]))
        synchronize_device(device)
        val_seconds = time.perf_counter() - val_start

        avg_train = mean_or_nan(train_losses)
        avg_val = mean_or_nan(val_losses)
        row = {
            "epoch": epoch,
            "train_l1": avg_train,
            "val_l1": avg_val,
            "val_psnr_db": mean_or_nan(val_psnr),
            "val_ssim": mean_or_nan(val_ssim),
            "train_time_seconds": train_seconds,
            "val_time_seconds": val_seconds,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train L1={avg_train:.6f} | val L1={avg_val:.6f} | "
            f"PSNR={row['val_psnr_db']:.3f} dB | "
            f"SSIM={row['val_ssim']:.4f} | "
            f"time={train_seconds + val_seconds:.1f}s"
        )

        if avg_val < best_val_l1:
            best_val_l1 = avg_val
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scale": args.scale,
                "n_resblocks": args.n_resblocks,
                "n_feats": args.n_feats,
                "res_scale": args.res_scale,
                "eca_kernel_size": args.eca_kernel_size,
                "val_pixel_l1": best_val_l1,
                "seed": args.seed,
            }, checkpoint_path)
        else:
            stale_epochs += 1

        write_csv(history_path, history)
        if stale_epochs >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement.")
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("No checkpoint was saved; training did not complete.")

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation L1: {best_val_l1:.6f}")
    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    image_root = args.data_dir / experiment_name
    for split, loader in (("val", val_loader), ("test", test_loader)):
        split_output = image_root / split
        rows = evaluate(model, loader, device, split_output, split)
        metrics_path = args.output_dir / f"{split}_metrics.csv"
        write_csv(metrics_path, rows)
        if rows:
            print(
                f"{split}: "
                f"LW-EDSR-ECA PSNR={np.mean([r['lw_edsr_eca_psnr_db'] for r in rows]):.3f} dB, "
                f"SSIM={np.mean([r['lw_edsr_eca_ssim'] for r in rows]):.4f}"
            )
            print(f"Saved reconstructed images to: {split_output}")

    print("Training and evaluation complete.")


if __name__ == "__main__":
    main()
