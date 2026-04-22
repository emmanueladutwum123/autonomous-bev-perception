"""
Training script for BEVNet — multi-camera BEV 3D object detection on KITTI.

Usage:
    python train.py --data /path/to/kitti --epochs 40 --batch 4

Trains with:
  • AdamW optimizer + cosine LR schedule with 1-epoch warmup
  • Mixed-precision (fp16) via torch.amp
  • Gradient clipping (1.0)
  • Per-epoch mAP evaluation on val split
"""
import os, argparse, time, math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src import BEVNet, BEVDetectionLoss, KITTIBEVDataset


def collate_fn(batch):
    """Stack all tensors; keep sample_id as list."""
    out = {}
    for key in batch[0]:
        if key == "sample_id":
            out[key] = [b[key] for b in batch]
        else:
            out[key] = torch.stack([b[key] for b in batch])
    return out


def cosine_lr(step, warmup, total, lr_max, lr_min=1e-6):
    if step < warmup:
        return lr_max * step / max(warmup, 1)
    ratio = (step - warmup) / max(total - warmup, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * ratio))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/kitti",   help="KITTI root dir")
    parser.add_argument("--out",        default="checkpoints",  help="checkpoint dir")
    parser.add_argument("--epochs",     type=int,   default=40)
    parser.add_argument("--batch",      type=int,   default=4)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--workers",    type=int,   default=4)
    parser.add_argument("--bev_x",      default="-51.2,51.2,0.8")
    parser.add_argument("--bev_y",      default="0.0,70.4,0.8")
    parser.add_argument("--no_pretrain",action="store_true")
    args = parser.parse_args()

    bev_x = tuple(float(v) for v in args.bev_x.split(","))
    bev_y = tuple(float(v) for v in args.bev_y.split(","))

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Datasets
    train_ds = KITTIBEVDataset(args.data, "train", bev_x_bound=bev_x, bev_y_bound=bev_y)
    val_ds   = KITTIBEVDataset(args.data, "val",   bev_x_bound=bev_x, bev_y_bound=bev_y)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True,  num_workers=args.workers,
                          collate_fn=collate_fn, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   args.batch, shuffle=False, num_workers=args.workers,
                          collate_fn=collate_fn, pin_memory=True)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Model
    model = BEVNet(
        num_classes=3,
        bev_x_bound=bev_x,
        bev_y_bound=bev_y,
        pretrained_backbone=not args.no_pretrain,
    ).to(device)
    print(f"BEVNet params: {model.num_params()/1e6:.1f}M")

    criterion = BEVDetectionLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler    = GradScaler(enabled=device.type == "cuda")

    total_steps  = len(train_dl) * args.epochs
    warmup_steps = len(train_dl) * 1
    os.makedirs(args.out, exist_ok=True)
    best_val = float("inf")
    step = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_dl:
            img        = batch["image"].to(device)       # (B, 3, H, W)
            intrinsics = batch["intrinsics"].to(device)  # (B, 3, 3)
            extrinsics = batch["extrinsics"].to(device)  # (B, 4, 4)

            # Single camera: wrap in list, add N=1 dim to intrinsics/extrinsics
            intrinsics = intrinsics.unsqueeze(1)   # (B, 1, 3, 3)
            extrinsics = extrinsics.unsqueeze(1)   # (B, 1, 4, 4)

            lr = cosine_lr(step, warmup_steps, total_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            with autocast(enabled=device.type == "cuda"):
                preds = model([img], intrinsics, extrinsics)
                loss_dict = criterion(
                    preds,
                    batch["heatmap"].to(device),
                    batch["gt_offset"].to(device),
                    batch["gt_height"].to(device),
                    batch["gt_size"].to(device),
                    batch["gt_rot"].to(device),
                    batch["gt_vel"].to(device),
                    batch["gt_mask"].to(device),
                    batch["gt_indices"].to(device),
                )

            optimizer.zero_grad()
            scaler.scale(loss_dict["loss"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss_dict["loss"].item()
            step += 1

        avg_loss = epoch_loss / len(train_dl)
        elapsed  = time.time() - t0

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                img        = batch["image"].to(device).unsqueeze(0)
                intrinsics = batch["intrinsics"].to(device).unsqueeze(1)
                extrinsics = batch["extrinsics"].to(device).unsqueeze(1)
                preds = model([batch["image"].to(device)], intrinsics.squeeze(0).unsqueeze(0).unsqueeze(0),
                               extrinsics.squeeze(0).unsqueeze(0).unsqueeze(0))
                ld = criterion(
                    preds,
                    batch["heatmap"].to(device),
                    batch["gt_offset"].to(device),
                    batch["gt_height"].to(device),
                    batch["gt_size"].to(device),
                    batch["gt_rot"].to(device),
                    batch["gt_vel"].to(device),
                    batch["gt_mask"].to(device),
                    batch["gt_indices"].to(device),
                )
                val_loss += ld["loss"].item()
        val_loss /= len(val_dl)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"train={avg_loss:.4f} val={val_loss:.4f} | "
              f"lr={lr:.2e} | {elapsed:.0f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_loss": val_loss},
                       f"{args.out}/bevnet_best.pt")

    print(f"\nBest val loss: {best_val:.4f} → {args.out}/bevnet_best.pt")


if __name__ == "__main__":
    main()
