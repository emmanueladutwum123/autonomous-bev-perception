"""
KITTI 3D Object Detection dataset loader.

KITTI provides:
  - Left camera images (image_2/)
  - Velodyne LiDAR point clouds (velodyne/)
  - Calibration files: P2 (projection), R0_rect, Tr_velo_to_cam
  - Label files: class, truncated, occluded, alpha, 2D bbox, 3D (h,w,l), 3D (x,y,z), ry

We use only the camera images and labels — no LiDAR.
Ground truth is rendered as Gaussian heatmaps on the BEV grid.

Download: http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from .loss import gaussian_radius, draw_gaussian

# KITTI class name → int
KITTI_CLASS = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}


def read_calib(calib_path: str) -> dict[str, np.ndarray]:
    data = {}
    with open(calib_path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, val = line.strip().split(":", 1)
            data[key.strip()] = np.array([float(x) for x in val.split()])
    calib = {}
    calib["P2"]            = data["P2"].reshape(3, 4)
    calib["R0_rect"]       = data["R0_rect"].reshape(3, 3)
    calib["Tr_velo_cam"]   = data["Tr_velo_to_cam"].reshape(3, 4)
    # Full 4x4 camera intrinsics (3x3 from P2)
    calib["K"]  = calib["P2"][:3, :3]
    # cam0 → ego: Tr_velo_cam is velo→cam; we need cam→ego ≈ inverse
    T_vc = np.eye(4); T_vc[:3, :4] = calib["Tr_velo_cam"]
    R0   = np.eye(4); R0[:3, :3]   = calib["R0_rect"]
    # cam_rect → ego (identity for single front camera approximation)
    calib["cam_to_ego"] = np.linalg.inv(R0 @ T_vc)
    return calib


def read_labels(label_path: str) -> list[dict]:
    objects = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            cls = parts[0]
            if cls not in KITTI_CLASS:
                continue
            objects.append({
                "class":  cls,
                "class_id": KITTI_CLASS[cls],
                "truncated": float(parts[1]),
                "occluded":  int(parts[2]),
                "alpha":     float(parts[3]),
                "bbox2d":    [float(x) for x in parts[4:8]],
                "h": float(parts[8]), "w": float(parts[9]), "l": float(parts[10]),
                "x": float(parts[11]), "y": float(parts[12]), "z": float(parts[13]),
                "ry": float(parts[14]),
            })
    return objects


class KITTIBEVDataset(Dataset):
    """
    Serves one front-camera image + BEV ground truth heatmap per sample.

    BEV grid spans x ∈ [-51.2, 51.2] m, y ∈ [0, 70.4] m (forward only for KITTI).
    Ground truth is a (K, Y_res, X_res) Gaussian heatmap over K object classes.
    """

    CLASSES   = ["Car", "Pedestrian", "Cyclist"]
    IMG_MEAN  = [0.485, 0.456, 0.406]
    IMG_STD   = [0.229, 0.224, 0.225]

    def __init__(
        self,
        root:        str,          # path to KITTI object detection root
        split:       str = "train",
        img_size:    tuple = (375, 1242),
        bev_x_bound: tuple = (-51.2, 51.2, 0.8),
        bev_y_bound: tuple = (0.0,   70.4, 0.8),
        max_objs:    int = 50,
        min_visibility: int = 2,   # drop heavily occluded (0=fully visible)
    ):
        self.root    = root
        self.split   = split
        self.img_size = img_size
        self.max_objs = max_objs
        self.min_vis  = min_visibility

        self.bev_x = bev_x_bound
        self.bev_y = bev_y_bound
        self.X_res = int((bev_x_bound[1] - bev_x_bound[0]) / bev_x_bound[2])
        self.Y_res = int((bev_y_bound[1] - bev_y_bound[0]) / bev_y_bound[2])
        self.num_cls = len(self.CLASSES)

        split_file = os.path.join(root, "ImageSets", f"{split}.txt")
        with open(split_file) as f:
            self.sample_ids = [l.strip() for l in f if l.strip()]

        self.transform = T.Compose([
            T.Resize(img_size),
            T.ToTensor(),
            T.Normalize(self.IMG_MEAN, self.IMG_STD),
        ])

    def __len__(self):
        return len(self.sample_ids)

    def _world_to_bev(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Ego-frame (x,y) in metres → BEV grid (col, row)."""
        col = int((x_m - self.bev_x[0]) / self.bev_x[2])
        row = int((y_m - self.bev_y[0]) / self.bev_y[2])
        return col, row

    def __getitem__(self, idx: int) -> dict:
        sid = self.sample_ids[idx]
        base = os.path.join(self.root, "training")

        img   = Image.open(os.path.join(base, "image_2",  f"{sid}.png")).convert("RGB")
        calib = read_calib(os.path.join(base, "calib",    f"{sid}.txt"))
        objs  = read_labels(os.path.join(base, "label_2", f"{sid}.txt"))

        img_t = self.transform(img)  # (3, H, W)
        K_tensor = torch.from_numpy(calib["K"]).float()
        E_tensor = torch.from_numpy(calib["cam_to_ego"]).float()

        # Build BEV ground truth
        heatmap  = torch.zeros(self.num_cls, self.Y_res, self.X_res)
        gt_offset  = torch.zeros(self.max_objs, 2)
        gt_height  = torch.zeros(self.max_objs, 1)
        gt_size    = torch.zeros(self.max_objs, 3)
        gt_rot     = torch.zeros(self.max_objs, 2)
        gt_vel     = torch.zeros(self.max_objs, 2)   # KITTI has no velocity
        gt_mask    = torch.zeros(self.max_objs)
        gt_indices = torch.zeros(self.max_objs, dtype=torch.long)

        obj_count = 0
        for obj in objs:
            if obj["occluded"] > self.min_vis or obj_count >= self.max_objs:
                continue
            # KITTI 3D box centre is in camera frame; convert to ego (≈ identity for front cam)
            x_cam, y_cam, z_cam = obj["x"], obj["y"], obj["z"]
            # In camera frame: x=right, y=down, z=forward → ego: x=forward, y=left
            x_ego, y_ego = z_cam, -x_cam

            col, row = self._world_to_bev(x_ego, y_ego)
            if not (0 <= col < self.X_res and 0 <= row < self.Y_res):
                continue

            cls_id = obj["class_id"]
            l, w, h = obj["l"], obj["w"], obj["h"]
            r_m = gaussian_radius((w / self.bev_x[2], l / self.bev_y[2]))
            draw_gaussian(heatmap[cls_id], (row, col), r_m)

            # Regression targets
            gt_offset[obj_count]  = torch.tensor([col % 1, row % 1])
            gt_height[obj_count]  = torch.tensor([y_cam])
            gt_size[obj_count]    = torch.tensor([np.log(l+1e-4), np.log(w+1e-4), np.log(h+1e-4)])
            gt_rot[obj_count]     = torch.tensor([np.sin(obj["ry"]), np.cos(obj["ry"])])
            gt_mask[obj_count]    = 1.0
            gt_indices[obj_count] = row * self.X_res + col
            obj_count += 1

        return {
            "image":      img_t,
            "intrinsics": K_tensor,
            "extrinsics": E_tensor,
            "heatmap":    heatmap,
            "gt_offset":  gt_offset,
            "gt_height":  gt_height,
            "gt_size":    gt_size,
            "gt_rot":     gt_rot,
            "gt_vel":     gt_vel,
            "gt_mask":    gt_mask,
            "gt_indices": gt_indices,
            "sample_id":  sid,
        }
