"""One-time setup: creates the ONNX files the app needs (run once on a computer that has PyTorch).

    cd "C:\\Data clinic1\\Data\\EdgePlantX\\app"
    python export_app_models.py

Reads  ..\\models\\mobilenetv3_small_best.pth and ..\\models\\unet_severity_best.pth
Writes ..\\models\\onnx\\disease_cam_fp32.onnx   (disease model; outputs logits AND the last feature map for Grad-CAM)
       ..\\models\\onnx\\gradcam_head.npz        (the small classifier weights used to compute Grad-CAM without PyTorch)
       ..\\models\\onnx\\severity_fp32.onnx
       ..\\models\\onnx\\edgeplantx_meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from edgeplantx_models import load_disease_model, load_severity_model  # noqa: E402

BASE = APP_DIR.parent
MODELS = BASE / "models"
OUT = MODELS / "onnx"
OUT.mkdir(parents=True, exist_ok=True)


class DiseaseWithFeatures(nn.Module):
    """MobileNetV3-Small returning (logits, last feature map)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.features(x)
        p = self.m.avgpool(f)
        return self.m.classifier(torch.flatten(p, 1)), f


def main():
    d_pth, s_pth = MODELS / "mobilenetv3_small_best.pth", MODELS / "unet_severity_best.pth"
    for f in (d_pth, s_pth):
        if not f.exists():
            raise FileNotFoundError(f"Missing model file: {f}")
    disease, dck = load_disease_model(d_pth)
    severity, sck = load_severity_model(s_pth)
    img = dck.get("img_size", 224)
    x = torch.randn(1, 3, img, img)

    wrapped = DiseaseWithFeatures(disease).eval()
    p = OUT / "disease_cam_fp32.onnx"
    torch.onnx.export(wrapped, x, str(p), input_names=["input"], output_names=["logits", "features"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}}, dynamo=False)
    cl = disease.classifier
    assert isinstance(cl[0], nn.Linear) and isinstance(cl[1], nn.Hardswish) and isinstance(cl[3], nn.Linear), "unexpected classifier layout"
    np.savez(OUT / "gradcam_head.npz", W1=cl[0].weight.detach().numpy(), b1=cl[0].bias.detach().numpy(),
             W2=cl[3].weight.detach().numpy(), b2=cl[3].bias.detach().numpy())

    s = OUT / "severity_fp32.onnx"
    torch.onnx.export(severity, x, str(s), input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)

    idx_to_class = {str(v): k for k, v in dck["class_to_idx"].items()}
    meta = {"disease": {"file": "disease_cam_fp32.onnx", "head": "gradcam_head.npz", "img_size": img, "mean": dck["mean"], "std": dck["std"],
                        "idx_to_class": idx_to_class},
            "severity": {"file": "severity_fp32.onnx", "img_size": sck.get("img_size", img), "mean": sck["mean"], "std": sck["std"],
                         "labels": ["background", "healthy leaf", "lesion"], "severity_bins": sck["severity_bins"]}}
    json.dump(meta, open(OUT / "edgeplantx_meta.json", "w"), indent=2)

    # ---- self-checks
    xt = torch.randn(2, 3, img, img)
    with torch.no_grad():
        ref_logits = disease(xt).numpy()
        ref_seg = severity(xt).numpy()
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    lg, ft = sess.run(None, {"input": xt.numpy()})
    print(f"disease ONNX vs PyTorch: max difference {np.abs(ref_logits - lg).max():.2e}")
    sev = ort.InferenceSession(str(s), providers=["CPUExecutionProvider"]).run(None, {"input": xt.numpy()})[0]
    print(f"severity ONNX vs PyTorch: max difference {np.abs(ref_seg - sev).max():.2e}")

    # analytic Grad-CAM weights vs PyTorch autograd
    h = np.load(OUT / "gradcam_head.npz")
    xa = xt[:1].clone()
    feats = disease.features(xa).detach().requires_grad_(True)
    logits = disease.classifier(torch.flatten(disease.avgpool(feats), 1))
    c = int(logits.argmax(1))
    logits[0, c].backward()
    w_torch = feats.grad.mean(dim=(2, 3))[0].numpy() * feats.shape[2] * feats.shape[3]   # undo the 1/(H*W) of average pooling
    pooled = feats.detach().mean(dim=(2, 3))[0].numpy()
    z = h["W1"] @ pooled + h["b1"]
    dh = np.where(z < -3, 0.0, np.where(z > 3, 1.0, (2 * z + 3) / 6))
    w_np = h["W1"].T @ (dh * h["W2"][c])
    corr = float(np.corrcoef(w_torch, w_np)[0, 1])
    print(f"Grad-CAM weights, numpy vs PyTorch autograd: correlation {corr:.6f} (should be 1.0)")
    assert corr > 0.999, "Grad-CAM weights do not match PyTorch"
    print("Done. Files written to", OUT)


if __name__ == "__main__":
    main()
