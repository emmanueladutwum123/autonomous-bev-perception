"""
CenterPoint-style anchor-free 3D detection head on BEV feature maps.

Reference: Center-based 3D Object Detection and Tracking (Yin et al., CVPR 2021)

Predicts per-cell:
  - heatmap   (K classes)   — Gaussian peak at object center
  - offset    (2)           — sub-voxel center offset (x, y)
  - height    (1)           — z-center in metres
  - size      (3)           — log(l, w, h)
  - rotation  (2)           — (sin θ, cos θ) for yaw
"""
import torch
import torch.nn as nn


def _make_head(in_ch: int, out_ch: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
        nn.BatchNorm2d(hidden),
        nn.ReLU(inplace=True),
        nn.Conv2d(hidden, out_ch, 1),
    )


class BEVDetectionHead(nn.Module):
    """
    Runs on the BEV feature map output by BEVTransform.
    Produces separate prediction tensors for heatmap, geometry, and rotation.
    """

    def __init__(self, in_channels: int, num_classes: int = 3, hidden: int = 64):
        super().__init__()
        self.num_classes = num_classes

        # Shared BEV encoder — deepens the feature map before branching
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

        # Task-specific heads
        self.heatmap = _make_head(in_channels, num_classes, hidden)  # class scores
        self.offset  = _make_head(in_channels, 2, hidden)            # (Δx, Δy) sub-voxel
        self.height  = _make_head(in_channels, 1, hidden)            # z-center
        self.size    = _make_head(in_channels, 3, hidden)            # log(l, w, h)
        self.rot     = _make_head(in_channels, 2, hidden)            # (sin θ, cos θ)
        self.vel     = _make_head(in_channels, 2, hidden)            # (vx, vy) m/s

        # Bias init for heatmap: start with low confidence to stabilize training
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    def forward(self, bev: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            bev: (B, C, Y, X) BEV feature map
        Returns:
            dict of prediction tensors, each (B, *, Y, X)
        """
        x = self.shared(bev)
        return {
            "heatmap": self.heatmap(x).sigmoid(),   # (B, K, Y, X)
            "offset":  self.offset(x),               # (B, 2, Y, X)
            "height":  self.height(x),               # (B, 1, Y, X)
            "size":    self.size(x),                 # (B, 3, Y, X)  log-scale
            "rot":     self.rot(x),                  # (B, 2, Y, X)  sin/cos
            "vel":     self.vel(x),                  # (B, 2, Y, X)
        }


class Decoder3D:
    """
    Converts raw head outputs to 3D bounding boxes.
    Extracts local maxima from the heatmap (TopK peaks) and decodes geometry.
    """

    @staticmethod
    @torch.no_grad()
    def decode(
        preds: dict[str, torch.Tensor],
        voxel_size: tuple[float, float],   # (dx, dy) in metres
        pc_range: tuple[float, float, float, float],  # (x_min, y_min, x_max, y_max)
        max_detections: int = 300,
        score_threshold: float = 0.1,
    ) -> list[dict[str, torch.Tensor]]:
        """
        Args:
            preds: head output dict, all (B, *, Y, X)
        Returns:
            list of per-image dicts with keys:
              boxes3d (N,7): [x,y,z,l,w,h,yaw]
              scores  (N,)
              classes (N,) int
        """
        B = preds["heatmap"].shape[0]
        dx, dy = voxel_size
        x_min, y_min = pc_range[0], pc_range[1]
        results = []

        hm = preds["heatmap"]   # (B, K, Y, X)
        # Suppress non-maxima with max-pool trick
        hm_max = torch.nn.functional.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
        keep   = (hm == hm_max).float() * hm

        for b in range(B):
            # Flatten heatmap across all classes and find top-K
            K_cls, Y, X = keep.shape[1:]
            flat   = keep[b].reshape(-1)  # (K*Y*X)
            topk_scores, topk_idx = flat.topk(min(max_detections, flat.numel()))
            mask   = topk_scores >= score_threshold
            topk_scores = topk_scores[mask]
            topk_idx    = topk_idx[mask]

            cls_id = topk_idx // (Y * X)
            yx_idx = topk_idx % (Y * X)
            y_idx  = yx_idx // X
            x_idx  = yx_idx %  X

            # Decode to metre coordinates
            off = preds["offset"][b]  # (2, Y, X)
            xs  = (x_idx.float() + off[0, y_idx, x_idx]) * dx + x_min
            ys  = (y_idx.float() + off[1, y_idx, x_idx]) * dy + y_min
            zs  = preds["height"][b][0, y_idx, x_idx]
            lwh = preds["size"][b][:, y_idx, x_idx].exp()  # 3 x N
            rot = preds["rot"][b][:, y_idx, x_idx]          # 2 x N
            yaw = torch.atan2(rot[0], rot[1])

            boxes3d = torch.stack([xs, ys, zs, lwh[0], lwh[1], lwh[2], yaw], dim=-1)
            results.append({
                "boxes3d": boxes3d,
                "scores":  topk_scores,
                "classes": cls_id,
            })
        return results
