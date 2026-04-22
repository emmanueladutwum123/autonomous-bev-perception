import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.backbone       import CameraBackbone
from src.bev_transform  import BEVTransform, DepthDistributionHead
from src.detection_head import BEVDetectionHead, Decoder3D
from src.model          import BEVNet
from src.loss           import GaussianFocalLoss, BEVDetectionLoss


# ---- Backbone ---------------------------------------------------------------

def test_backbone_output_shapes():
    model = CameraBackbone(fpn_out_channels=64, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feats = model(x)
    assert len(feats) == 3
    assert feats[0].shape[1] == 64
    assert feats[1].shape[1] == 64


def test_backbone_gradient_flow():
    model = CameraBackbone(fpn_out_channels=64, pretrained=False)
    x = torch.randn(1, 3, 128, 128)
    out = model(x)[0]
    out.sum().backward()
    # All param grads exist
    for name, p in model.named_parameters():
        assert p.grad is not None, f"No grad for {name}"


# ---- Depth head -------------------------------------------------------------

def test_depth_head_sums_to_one():
    head = DepthDistributionHead(in_channels=64, D=20)
    head.eval()
    x = torch.randn(2, 64, 16, 16)
    with torch.no_grad():
        dist = head(x)
    assert dist.shape == (2, 20, 16, 16)
    assert torch.allclose(dist.sum(dim=1), torch.ones(2, 16, 16), atol=1e-5)


# ---- Detection head ---------------------------------------------------------

def test_detection_head_output_shapes():
    head = BEVDetectionHead(in_channels=64, num_classes=3)
    head.eval()
    bev = torch.randn(2, 64, 32, 32)
    with torch.no_grad():
        out = head(bev)
    assert out["heatmap"].shape == (2, 3, 32, 32)
    assert out["offset"].shape  == (2, 2, 32, 32)
    assert out["size"].shape    == (2, 3, 32, 32)
    assert out["rot"].shape     == (2, 2, 32, 32)


def test_heatmap_in_0_1():
    head = BEVDetectionHead(in_channels=64, num_classes=3)
    head.eval()
    bev = torch.randn(1, 64, 16, 16)
    with torch.no_grad():
        out = head(bev)
    assert out["heatmap"].min() >= 0.0
    assert out["heatmap"].max() <= 1.0


# ---- Full model -------------------------------------------------------------

def test_bevnet_forward_shape():
    model = BEVNet(num_classes=3, fpn_channels=64, bev_channels=64, pretrained_backbone=False)
    model.eval()
    B = 1
    img  = [torch.randn(B, 3, 224, 224)]
    K    = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).clone()
    K[:, :, 0, 0] = 500; K[:, :, 1, 1] = 500
    K[:, :, 0, 2] = 112; K[:, :, 1, 2] = 112
    E    = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).clone()
    with torch.no_grad():
        preds = model(img, K, E)
    assert "heatmap" in preds
    assert preds["heatmap"].shape[0] == B
    assert preds["heatmap"].shape[1] == 3


def test_bevnet_param_count():
    model = BEVNet(num_classes=3, fpn_channels=128, bev_channels=128, pretrained_backbone=False)
    n = model.num_params()
    assert n > 1_000_000, "Model suspiciously small"
    print(f"  BEVNet params: {n/1e6:.2f}M")


# ---- Loss -------------------------------------------------------------------

def test_focal_loss_positive():
    loss_fn = GaussianFocalLoss()
    pred = torch.ones(1, 3, 4, 4) * 0.9
    gt   = torch.ones(1, 3, 4, 4)
    loss = loss_fn(pred, gt)
    assert loss.item() >= 0


def test_focal_loss_decreases():
    loss_fn = GaussianFocalLoss()
    gt   = torch.zeros(1, 1, 8, 8); gt[0, 0, 4, 4] = 1.0
    bad  = loss_fn(torch.ones(1, 1, 8, 8) * 0.1, gt)
    good = loss_fn(torch.ones(1, 1, 8, 8) * 0.9 * gt + 0.1 * (1 - gt), gt)
    assert good < bad


def test_bev_detection_loss():
    model  = BEVNet(num_classes=3, fpn_channels=64, bev_channels=64, pretrained_backbone=False)
    loss_fn = BEVDetectionLoss()
    B = 2
    img  = [torch.randn(B, 3, 128, 128)]
    K    = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).float()
    E    = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).float()
    preds = model(img, K, E)
    _, _, Y, X = preds["heatmap"].shape
    ld = loss_fn(
        preds,
        torch.zeros(B, 3, Y, X),   # heatmap
        torch.zeros(B, 50, 2),     # offset
        torch.zeros(B, 50, 1),     # height
        torch.zeros(B, 50, 3),     # size
        torch.zeros(B, 50, 2),     # rot
        torch.zeros(B, 50, 2),     # vel
        torch.zeros(B, 50),        # mask
        torch.zeros(B, 50, dtype=torch.long),  # indices
    )
    assert ld["loss"].item() >= 0
    assert not torch.isnan(ld["loss"])
