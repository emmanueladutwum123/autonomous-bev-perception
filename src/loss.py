"""
Losses for BEV 3D object detection.

  • Gaussian Focal Loss  — for heatmap (Yin et al., CenterPoint)
  • SmoothL1             — for regression targets (offset, size, height, vel)
  • Direction Loss       — binary CE on rot sign; L1 on (sin,cos) residual
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def gaussian_radius(det_size: tuple[float, float], min_overlap: float = 0.7) -> float:
    """Compute minimum Gaussian radius s.t. two overlapping boxes have IoU ≥ min_overlap."""
    h, w = det_size
    a1  = 1
    b1  = h + w
    c1  = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1  = (b1 - sq1) / (2 * a1)
    return min(r1, min(h, w) / 2)


def draw_gaussian(heatmap: torch.Tensor, center: tuple[int, int], radius: float) -> torch.Tensor:
    """Draw 2D Gaussian on heatmap (in-place, take element-wise max)."""
    y0, x0 = int(center[0]), int(center[1])
    H, W = heatmap.shape
    r = max(1, int(radius))
    ys = torch.arange(max(0, y0 - r), min(H, y0 + r + 1), device=heatmap.device)
    xs = torch.arange(max(0, x0 - r), min(W, x0 + r + 1), device=heatmap.device)
    if ys.numel() == 0 or xs.numel() == 0:
        return heatmap
    yg, xg = torch.meshgrid(ys - y0, xs - x0, indexing="ij")
    g = torch.exp(-(yg.float() ** 2 + xg.float() ** 2) / (2 * (radius / 3) ** 2))
    heatmap[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1] = torch.max(
        heatmap[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1], g
    )
    return heatmap


class GaussianFocalLoss(nn.Module):
    """
    Modified focal loss for heatmap regression (Yin et al., CenterPoint):
        L = -(1-p)^α * log(p)         for positive (Gaussian peak)
            -(1-g)^β * p^α * log(1-p) for negative (off-peak)
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, K, Y, X) sigmoid heatmap predictions
            gt:   (B, K, Y, X) Gaussian rendered ground-truth heatmap ∈ [0,1]
        """
        pos_mask = gt.eq(1).float()
        neg_mask = gt.lt(1).float()

        pos_loss = -torch.log(pred.clamp(1e-6)) * (1 - pred).pow(self.alpha) * pos_mask
        neg_loss = -torch.log((1 - pred).clamp(1e-6)) * pred.pow(self.alpha) \
                   * (1 - gt).pow(self.beta) * neg_mask

        n_pos = pos_mask.sum().clamp(1)
        return (pos_loss.sum() + neg_loss.sum()) / n_pos


class RegL1Loss(nn.Module):
    """SmoothL1 regression loss evaluated only at ground-truth object locations."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred: torch.Tensor,     # (B, C, Y, X)
        target: torch.Tensor,   # (B, max_objs, C)
        mask: torch.Tensor,     # (B, max_objs) float, 1 where obj exists
        indices: torch.Tensor,  # (B, max_objs) flat index into Y*X
    ) -> torch.Tensor:
        B, C, Y, X = pred.shape
        N = mask.shape[1]
        # Gather predictions at object locations
        flat_pred = pred.view(B, C, -1).permute(0, 2, 1)  # (B, Y*X, C)
        idx = indices.clamp(0, Y * X - 1).unsqueeze(-1).expand(-1, -1, C)  # (B, N, C)
        gathered = flat_pred.gather(1, idx)  # (B, N, C)
        loss = F.smooth_l1_loss(gathered, target, reduction="none")  # (B, N, C)
        loss = (loss * mask.unsqueeze(-1)).sum() / mask.sum().clamp(1)
        return loss


class BEVDetectionLoss(nn.Module):
    """
    Combined loss:  λ_hm * L_heatmap + λ_off * L_offset + λ_sz * L_size
                  + λ_h * L_height + λ_rot * L_rot + λ_vel * L_vel
    """

    def __init__(self, w_hm=1.0, w_off=1.0, w_sz=1.0, w_h=0.5, w_rot=0.5, w_vel=0.2):
        super().__init__()
        self.focal = GaussianFocalLoss()
        self.reg   = RegL1Loss()
        self.w = dict(hm=w_hm, off=w_off, sz=w_sz, h=w_h, rot=w_rot, vel=w_vel)

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        gt_heatmap: torch.Tensor,       # (B, K, Y, X)
        gt_offset: torch.Tensor,        # (B, max_objs, 2)
        gt_height: torch.Tensor,        # (B, max_objs, 1)
        gt_size: torch.Tensor,          # (B, max_objs, 3) log scale
        gt_rot: torch.Tensor,           # (B, max_objs, 2) sin/cos
        gt_vel: torch.Tensor,           # (B, max_objs, 2)
        gt_mask: torch.Tensor,          # (B, max_objs) float
        gt_indices: torch.Tensor,       # (B, max_objs) flat BEV index
    ) -> dict[str, torch.Tensor]:

        l_hm  = self.focal(preds["heatmap"], gt_heatmap)
        l_off = self.reg(preds["offset"], gt_offset, gt_mask, gt_indices)
        l_h   = self.reg(preds["height"], gt_height, gt_mask, gt_indices)
        l_sz  = self.reg(preds["size"],   gt_size,   gt_mask, gt_indices)
        l_rot = self.reg(preds["rot"],    gt_rot,    gt_mask, gt_indices)
        l_vel = self.reg(preds["vel"],    gt_vel,    gt_mask, gt_indices)

        total = (self.w["hm"]  * l_hm  + self.w["off"] * l_off
               + self.w["sz"]  * l_sz  + self.w["h"]   * l_h
               + self.w["rot"] * l_rot + self.w["vel"]  * l_vel)

        return {
            "loss": total, "heatmap": l_hm, "offset": l_off,
            "size": l_sz, "height": l_h, "rot": l_rot, "vel": l_vel,
        }
