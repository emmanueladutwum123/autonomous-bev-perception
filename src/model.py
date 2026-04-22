"""
BEVNet — full end-to-end Bird's-Eye-View 3D perception model.

Architecture:
  Camera images → [CameraBackbone] → multi-scale features
                → [BEVTransform]   → BEV feature map (Lift-Splat-Shoot)
                → [BEVDetectionHead] → heatmap + regression outputs

Designed to process N cameras simultaneously and produce a unified
top-down view of the scene — the same paradigm used in Tesla FSD,
BEVFusion (MIT), and BEVFormer (Shanghai AI Lab).
"""
import torch
import torch.nn as nn
from .backbone       import CameraBackbone
from .bev_transform  import BEVTransform
from .detection_head import BEVDetectionHead, Decoder3D


class BEVNet(nn.Module):
    """
    End-to-end multi-camera BEV 3D object detector.

    Args:
        num_cameras:   number of surrounding cameras (1 for mono, 6 for surround)
        num_classes:   object categories (car=0, pedestrian=1, cyclist=2 for KITTI)
        fpn_channels:  FPN output feature dimension
        bev_channels:  BEV feature map dimension
        bev_x_bound:   BEV grid X extent  (min, max, resolution_m)
        bev_y_bound:   BEV grid Y extent
        bev_z_bound:   BEV grid Z extent
        d_bound:       depth discretisation (min_m, max_m, step_m)
    """

    def __init__(
        self,
        num_classes:  int = 3,
        fpn_channels: int = 256,
        bev_channels: int = 256,
        bev_x_bound:  tuple = (-51.2, 51.2, 0.8),
        bev_y_bound:  tuple = (-51.2, 51.2, 0.8),
        bev_z_bound:  tuple = (-5.0,  3.0,  8.0),
        d_bound:      tuple = (1.0,   60.0, 1.0),
        pretrained_backbone: bool = True,
    ):
        super().__init__()

        self.backbone = CameraBackbone(fpn_out_channels=fpn_channels, pretrained=pretrained_backbone)

        self.bev = BEVTransform(
            in_channels=fpn_channels,
            bev_channels=bev_channels,
            x_bound=bev_x_bound,
            y_bound=bev_y_bound,
            z_bound=bev_z_bound,
            d_bound=d_bound,
        )

        self.head = BEVDetectionHead(in_channels=bev_channels, num_classes=num_classes)
        self.decoder = Decoder3D()

        self.bev_x_bound = bev_x_bound
        self.bev_y_bound = bev_y_bound
        self.num_classes = num_classes

    def forward(
        self,
        images:     list[torch.Tensor],    # N cameras, each (B, 3, H, W)
        intrinsics: torch.Tensor,          # (B, N, 3, 3)
        extrinsics: torch.Tensor,          # (B, N, 4, 4) cam→ego
    ) -> dict[str, torch.Tensor]:
        """
        Returns dict of raw prediction tensors (to be passed to BEVDetectionLoss).
        During inference, also returns decoded 3D boxes via self.predict().
        """
        # Extract per-camera features
        per_cam_feats = [self.backbone(img)[0] for img in images]  # use stride-8 FPN level

        # Lift-Splat: project features to BEV
        bev_feats = self.bev(per_cam_feats, intrinsics, extrinsics)  # (B, C, Y, X)

        # Detect in BEV
        preds = self.head(bev_feats)
        return preds

    @torch.no_grad()
    def predict(
        self,
        images:          list[torch.Tensor],
        intrinsics:      torch.Tensor,
        extrinsics:      torch.Tensor,
        score_threshold: float = 0.3,
        max_detections:  int   = 200,
    ) -> list[dict]:
        self.eval()
        preds = self.forward(images, intrinsics, extrinsics)
        dx = self.bev_x_bound[2]
        dy = self.bev_y_bound[2]
        pc_range = (self.bev_x_bound[0], self.bev_y_bound[0],
                    self.bev_x_bound[1], self.bev_y_bound[1])
        return self.decoder.decode(
            preds, (dx, dy), pc_range,
            max_detections=max_detections,
            score_threshold=score_threshold,
        )

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
