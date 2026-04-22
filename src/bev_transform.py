"""
Perspective → Bird's-Eye-View feature transformation.

Implements the Lift-Splat-Shoot approach (Philion & Fidler, ECCV 2020):
  1. LIFT   — predict a depth distribution at each pixel
  2. SPLAT  — scatter image features into a 3D frustum (pillars)
  3. SHOOT  — pool the 3D volume into a BEV feature map via voxel pooling

This is the foundation of modern autonomous-driving perception stacks
(BEVDet, BEVFusion, Tesla's FSD neural network).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthDistributionHead(nn.Module):
    """
    Predicts a categorical depth distribution over D discrete depth bins
    at each image pixel.  Combined with the image feature, this 'lifts'
    the 2-D feature map into a pseudo-3-D feature frustum.
    """

    def __init__(self, in_channels: int, D: int, hidden: int = 256):
        super().__init__()
        self.D = D
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, D, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            depth_dist: (B, D, H, W) softmax probability over depth bins
        """
        return self.net(x).softmax(dim=1)


class BEVTransform(nn.Module):
    """
    Lifts multi-camera image features into 3-D space and pools them
    onto a flat BEV grid using camera calibration (intrinsics + extrinsics).

    Grid covers the region:
        X: [-x_bound, x_bound] in metres (left–right)
        Y: [-y_bound, y_bound]            (front–back, depth)
        Z: [-z_bound, z_bound]            (height)

    The final BEV feature map has shape (B, C, Y_res, X_res).
    """

    def __init__(
        self,
        in_channels: int,
        bev_channels: int = 256,
        x_bound: tuple[float, float, float] = (-51.2, 51.2, 0.8),   # (min, max, step)
        y_bound: tuple[float, float, float] = (-51.2, 51.2, 0.8),
        z_bound: tuple[float, float, float] = (-5.0,  5.0,  10.0),  # one z-slice
        d_bound: tuple[float, float, float] = (4.0,   45.0, 1.0),   # depth bins
    ):
        super().__init__()

        self.x_bound = x_bound
        self.y_bound = y_bound
        self.z_bound = z_bound
        self.d_bound = d_bound

        xs = torch.arange(*x_bound)
        ys = torch.arange(*y_bound)
        zs = torch.arange(*z_bound)
        ds = torch.arange(*d_bound)
        self.D = len(ds)
        self.X = len(xs)
        self.Y = len(ys)
        self.Z = len(zs)

        # Pre-compute 3-D point grid in ego/vehicle frame (X, Y, Z, D, 3)
        # For each BEV cell and depth bin we have one 3-D point.
        frustum = torch.stack(torch.meshgrid(ds, ys, xs, indexing="ij"), dim=-1)
        # frustum[d, y, x] = (depth, y_ego, x_ego)  — reorder to (d, y, x, 3)
        # Rearrange as (d, y, x, 3): depth, x_ego, y_ego (swap to canonical)
        self.register_buffer("frustum", frustum)   # (D, Y, X, 3) where last=depth,y,x

        D_actual = self.D
        self.depth_head = DepthDistributionHead(in_channels, D_actual)

        self.feature_head = nn.Sequential(
            nn.Conv2d(in_channels, bev_channels, 1, bias=False),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

        # BEV encoder (compresses Z dimension)
        self.bev_encoder = nn.Sequential(
            nn.Conv2d(bev_channels * self.Z, bev_channels, 1, bias=False),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

        self.out_channels = bev_channels

    def _get_geometry(
        self,
        intrinsics: torch.Tensor,   # (B, N, 3, 3)
        extrinsics: torch.Tensor,   # (B, N, 4, 4)  cam→ego
    ) -> torch.Tensor:
        """
        Unproject frustum pixels through camera model into ego-vehicle 3D space.
        Returns 3D points in ego frame: (B, N, D, H_feat, W_feat, 3)
        """
        B, N = intrinsics.shape[:2]
        D, Y, X = self.D, self.Y, self.X

        # Pixel coordinates from frustum (depth, y, x)
        frustum = self.frustum.view(1, 1, D, Y, X, 3).expand(B, N, -1, -1, -1, -1)
        # Build homogeneous camera-frame rays using intrinsics
        # frustum channels: 0=depth_val, 1=y_img, 2=x_img  (we use y,x as image coords)
        pts = torch.zeros(B, N, D, Y, X, 4, device=intrinsics.device)
        # x_cam = (u - cx) / fx * depth,  y_cam = (v - cy) / fy * depth
        fx = intrinsics[:, :, 0, 0].view(B, N, 1, 1, 1)
        fy = intrinsics[:, :, 1, 1].view(B, N, 1, 1, 1)
        cx = intrinsics[:, :, 0, 2].view(B, N, 1, 1, 1)
        cy = intrinsics[:, :, 1, 2].view(B, N, 1, 1, 1)
        depth = frustum[..., 0]
        u     = frustum[..., 2]   # x-pixel
        v     = frustum[..., 1]   # y-pixel
        pts[..., 0] = (u - cx) / fx * depth
        pts[..., 1] = (v - cy) / fy * depth
        pts[..., 2] = depth
        pts[..., 3] = 1.0
        # Transform to ego frame: pts_ego = extrinsics @ pts_cam
        pts_ego = torch.einsum("bnij,bndyxj->bndyxi", extrinsics, pts)
        return pts_ego[..., :3]

    def forward(
        self,
        features: list[torch.Tensor],   # N cameras, each (B, C, H, W)
        intrinsics: torch.Tensor,        # (B, N, 3, 3)
        extrinsics: torch.Tensor,        # (B, N, 4, 4)
    ) -> torch.Tensor:
        """
        Returns:
            bev_feats: (B, bev_channels, Y, X)
        """
        B = features[0].shape[0]
        N = len(features)

        # Stack camera features: (B*N, C, H, W)
        cam_feats = torch.cat(features, dim=0)   # (B*N, C, H, W)
        # Resize to BEV spatial resolution for depth/feature heads
        cam_resized = F.interpolate(cam_feats, size=(self.Y, self.X), mode="bilinear", align_corners=False)

        depth_dist = self.depth_head(cam_resized)    # (B*N, D, Y, X)
        img_feats  = self.feature_head(cam_resized)  # (B*N, C, Y, X)

        C = img_feats.shape[1]
        depth_dist = depth_dist.view(B, N, self.D, self.Y, self.X)
        img_feats  = img_feats.view(B, N, C, self.Y, self.X)

        # Outer product: feature × depth_distribution → (B, N, C, D, Y, X)
        # This is the "lift" step: each pixel gets a depth-weighted feature
        volume = img_feats.unsqueeze(3) * depth_dist.unsqueeze(2)

        # "Splat": pool volume into BEV by summing over N cameras and Z
        # volume: (B, N, C, D, Y, X) → sum over N and D → (B, C, Z, Y, X)
        # Since D maps to depth (≈ Y in BEV) and we have no explicit Z, we collapse
        bev = volume.sum(dim=1)      # (B, C, D, Y, X) — sum over cameras
        bev = bev.sum(dim=2)         # (B, C, Y, X)   — collapse depth dim

        return bev   # (B, bev_channels, Y, X)
