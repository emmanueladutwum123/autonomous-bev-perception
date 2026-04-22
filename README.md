# Autonomous BEV Perception — Multi-Camera 3D Object Detection

Production-grade Bird's-Eye-View (BEV) 3D perception system for autonomous driving, implementing the **Lift-Splat-Shoot** paradigm (Philion & Fidler, ECCV 2020) with a **CenterPoint**-style anchor-free 3D detection head on KITTI.

This is the same architectural paradigm used in Tesla FSD, BEVFusion (MIT CSAIL), BEVFormer (Shanghai AI Lab), and Waymo's perception stack.

---

## Architecture

```
Camera Images (N × 3 × H × W)
        │
        ▼
 ┌─────────────────────────────────────────┐
 │  CameraBackbone  (ResNet-50 + FPN)      │  ← pretrained ImageNet init
 │  Multi-scale features: stride 8/16/32  │
 └─────────────────┬───────────────────────┘
                   │
                   ▼
 ┌─────────────────────────────────────────┐
 │  BEVTransform   (Lift-Splat-Shoot)      │
 │  • DepthDistributionHead  (D bins)      │  ← lifts 2D → 3D frustum
 │  • Outer-product: feature × depth       │  ← each pixel gets depth-weighted feature
 │  • Voxel pooling → BEV grid (Y × X)    │  ← splat & shoot
 └─────────────────┬───────────────────────┘
                   │
                   ▼
 ┌─────────────────────────────────────────┐
 │  BEVDetectionHead  (CenterPoint-style)  │
 │  • Heatmap    (K classes, Gaussian GT)  │
 │  • Offset     (sub-voxel Δx, Δy)        │
 │  • Height     (z-centre)                │
 │  • Size       (log l, w, h)             │
 │  • Rotation   (sin θ, cos θ)            │
 │  • Velocity   (vx, vy)                  │
 └─────────────────────────────────────────┘
```

---

## Key Technical Details

| Component | Implementation |
|-----------|---------------|
| **Backbone** | ResNet-50 (pretrained) + Feature Pyramid Network (3 scales) |
| **BEV Transform** | Lift-Splat-Shoot: depth distribution × image features → 3D frustum → BEV |
| **Detection Head** | Anchor-free CenterPoint: Gaussian heatmap + regression branches |
| **Loss** | Gaussian Focal Loss (heatmap) + SmoothL1 (offset, size, height, rot, vel) |
| **Optimizer** | AdamW + cosine LR schedule + 1-epoch warmup |
| **Training** | Mixed precision (fp16), gradient clipping (1.0), drop_last |
| **Dataset** | KITTI 3D Object Detection (Car, Pedestrian, Cyclist) |
| **Evaluation** | 3D mAP @ IoU 0.5/0.7 (KITTI official metric) |
| **Inference** | TopK heatmap peak extraction → decode 3D boxes → no NMS needed |

---

## References

| Paper | Contribution |
|-------|-------------|
| [Lift, Splat, Shoot (ECCV 2020)](https://arxiv.org/abs/2008.05711) | Perspective → BEV feature lift via depth distribution |
| [CenterPoint (CVPR 2021)](https://arxiv.org/abs/2006.11205) | Anchor-free detection head with Gaussian heatmaps |
| [BEVFusion (MIT, 2022)](https://arxiv.org/abs/2205.13542) | Multi-modal BEV fusion (architecture inspiration) |
| [BEVFormer (2022)](https://arxiv.org/abs/2203.17270) | Temporal BEV with deformable attention |

---

## Quick Start

```bash
pip install torch torchvision numpy opencv-python Pillow pytest tqdm

# Download KITTI 3D Object Detection:
# http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
# Place at data/kitti/training/{image_2,calib,label_2}/ + ImageSets/

# Train
python train.py --data data/kitti --epochs 40 --batch 4

# Run tests
pytest tests/ -v
```

---

## Dataset Structure

```
data/kitti/
├── training/
│   ├── image_2/     (7481 .png left camera images)
│   ├── calib/       (camera calibration P2, R0_rect, Tr_velo_to_cam)
│   └── label_2/     (3D bounding box annotations)
└── ImageSets/
    ├── train.txt
    └── val.txt
```

---

## Visualization

```python
from src.visualize import draw_bev_boxes, project_boxes_img, heatmap_to_rgb

# BEV map with oriented 3D boxes
bev_canvas = draw_bev_boxes(canvas, boxes, classes, scores, bev_x=(-51.2,51.2,0.8), bev_y=(0,70.4,0.8))

# 3D wireframes projected onto camera image
img_3d = project_boxes_img(img, boxes, scores, K=intrinsics, cam_to_ego=extrinsics)

# Heatmap overlay
hm_rgb = heatmap_to_rgb(pred_heatmap)   # (Y, X, 3)
```

---

## Tech Stack

Python 3.11 · PyTorch 2.1 · torchvision · OpenCV · KITTI · GitHub Actions CI
