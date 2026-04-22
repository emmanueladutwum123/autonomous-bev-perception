"""
Visualization utilities for BEV perception results.
  - draw_bev_boxes:    render 3D boxes as oriented rectangles on BEV canvas
  - project_boxes_img: project 3D boxes onto the camera image (wireframe)
  - overlay_heatmap:   colormap over BEV heatmap
"""
import numpy as np
import cv2
import torch


def corners_3d(box: np.ndarray) -> np.ndarray:
    """
    Compute 8 corners of a 3D box.
    Args:
        box: [x, y, z, l, w, h, yaw] — centre + dims + yaw (rad)
    Returns:
        corners: (8, 3) in ego frame
    """
    x, y, z, l, w, h, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    xl, yw, zh = l / 2, w / 2, h / 2
    local = np.array([
        [ xl,  0,  yw], [ xl,  0, -yw], [-xl,  0, -yw], [-xl,  0,  yw],
        [ xl, -h,  yw], [ xl, -h, -yw], [-xl, -h, -yw], [-xl, -h,  yw],
    ])
    return (R @ local.T).T + np.array([x, y, z])


def draw_bev_boxes(
    canvas:    np.ndarray,         # H x W x 3 uint8 BEV image
    boxes:     np.ndarray,         # N x 7 [x,y,z,l,w,h,yaw]
    classes:   np.ndarray,         # N int class ids
    scores:    np.ndarray,         # N float
    bev_x:     tuple,              # (min, max, step)
    bev_y:     tuple,              # (min, max, step)
    colors:    list = None,
) -> np.ndarray:
    if colors is None:
        colors = [(0, 200, 255), (255, 100, 0), (50, 255, 50)]

    H, W = canvas.shape[:2]
    canvas = canvas.copy()

    def to_px(x_m, y_m):
        col = int((x_m - bev_x[0]) / bev_x[2])
        row = int((y_m - bev_y[0]) / bev_y[2])
        return col, H - row  # flip Y for display

    for i, box in enumerate(boxes):
        if scores[i] < 0.1:
            continue
        x, y, z, l, w, h, yaw = box
        c, s = np.cos(yaw), np.sin(yaw)
        # BEV footprint corners (x-forward, y-left)
        corners_bev = np.array([
            [ l/2*c - w/2*s + x,  l/2*s + w/2*c + y],
            [ l/2*c + w/2*s + x,  l/2*s - w/2*c + y],
            [-l/2*c + w/2*s + x, -l/2*s - w/2*c + y],
            [-l/2*c - w/2*s + x, -l/2*s + w/2*c + y],
        ])
        pts = np.array([to_px(cx, cy) for cx, cy in corners_bev], dtype=np.int32)
        color = colors[int(classes[i]) % len(colors)]
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, color, 2)
        # Draw heading arrow
        cx_m, cy_m = x + l/2 * c, y + l/2 * s
        cv2.arrowedLine(canvas, to_px(x, y), to_px(cx_m, cy_m), color, 2, tipLength=0.4)
        # Score label
        cv2.putText(canvas, f"{scores[i]:.2f}", to_px(x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return canvas


def project_boxes_img(
    img:        np.ndarray,   # H x W x 3 uint8
    boxes:      np.ndarray,   # N x 7
    scores:     np.ndarray,
    K:          np.ndarray,   # 3x3 camera intrinsics
    cam_to_ego: np.ndarray,   # 4x4
    colors:     list = None,
) -> np.ndarray:
    """Draw 3D bounding box wireframes projected onto the image."""
    if colors is None:
        colors = [(0, 200, 255), (255, 100, 0), (50, 255, 50)]
    img = img.copy()
    ego_to_cam = np.linalg.inv(cam_to_ego)
    R = ego_to_cam[:3, :3]
    t = ego_to_cam[:3, 3]

    EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

    for i, box in enumerate(boxes):
        if scores[i] < 0.1:
            continue
        corners = corners_3d(box)  # (8, 3) ego
        corners_cam = (R @ corners.T + t[:, None]).T  # (8, 3) cam
        # Project only corners in front of camera
        if np.any(corners_cam[:, 2] <= 0):
            continue
        proj = (K @ corners_cam.T).T  # (8, 3)
        pts  = (proj[:, :2] / proj[:, 2:]).astype(int)
        color = colors[i % len(colors)]
        for a, b in EDGES:
            p1, p2 = tuple(pts[a]), tuple(pts[b])
            if all(0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0] for p in (p1, p2)):
                cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    return img


def heatmap_to_rgb(heatmap: torch.Tensor) -> np.ndarray:
    """Convert (K, Y, X) heatmap to colorised (Y, X, 3) numpy image."""
    h = heatmap.max(dim=0).values.cpu().numpy()
    h = (h * 255).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(h, cv2.COLORMAP_INFERNO)
