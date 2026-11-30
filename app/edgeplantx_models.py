"""Model definitions shared by the export notebook and the Flask app (EdgePlantX)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class SeverityUNet(nn.Module):
    """Same architecture as the Phase 2 notebook (MobileNetV3-Small encoder + small decoder, 3 classes)."""
    SKIPS = (0, 1, 3, 8, 12)

    def __init__(self, n_classes=3, img_size=224):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        self.encoder = base.features
        with torch.no_grad():
            self.encoder.eval()
            feats, x = [], torch.zeros(1, 3, img_size, img_size)
            for i, layer in enumerate(self.encoder):
                x = layer(x)
                if i in self.SKIPS:
                    feats.append(x.shape[1])
        c0, c1, c3, c8, c12 = feats
        self.reduce = nn.Sequential(nn.Conv2d(c12, 96, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True))
        self.d4 = ConvBlock(96 + c8, 64)
        self.d3 = ConvBlock(64 + c3, 48)
        self.d2 = ConvBlock(48 + c1, 32)
        self.d1 = ConvBlock(32 + c0, 24)
        self.head = nn.Sequential(nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, n_classes, 1))

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        size = x.shape[-2:]
        skips = {}
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in self.SKIPS:
                skips[i] = x
        y = self.reduce(skips[12])
        y = self.d4(torch.cat([self._up(y, skips[8]), skips[8]], 1))
        y = self.d3(torch.cat([self._up(y, skips[3]), skips[3]], 1))
        y = self.d2(torch.cat([self._up(y, skips[1]), skips[1]], 1))
        y = self.d1(torch.cat([self._up(y, skips[0]), skips[0]], 1))
        y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
        return self.head(y)


def _load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_disease_model(path):
    ck = _load_ckpt(path)
    n = len(ck["class_to_idx"])
    m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    m.load_state_dict(ck["model_state"])
    return m.eval(), ck


def load_severity_model(path):
    ck = _load_ckpt(path)
    m = SeverityUNet(img_size=ck.get("img_size", 224))
    m.load_state_dict(ck["model_state"])
    return m.eval(), ck


def preprocess(pil_image, size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """PIL image -> float32 array of shape (1, 3, size, size), normalised like in training."""
    bilinear = getattr(getattr(__import__("PIL.Image", fromlist=["Image"]), "Resampling", None), "BILINEAR", None) or 2   # same as torchvision Resize used in training
    img = pil_image.convert("RGB").resize((size, size), bilinear)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
