"""EdgePlantX inference pipeline. Needs only: onnxruntime, numpy, pillow (no PyTorch).

Image -> disease (MobileNetV3-Small ONNX) + confidence
      -> Grad-CAM heat-map (computed from the last feature map with numpy)
      -> severity (U-Net ONNX): lesion area / leaf area
      -> organic advice (rule-based engine)
"""
import base64
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from recommendation_engine import RecommendationEngine

APP_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX_DIR = APP_DIR.parent / "models" / "onnx"
DISPLAY = 320          # size of the pictures shown to the user
MIN_LEAF_FRACTION = 0.05
NO_LEAF_CONF = 0.75     # "no leaf found" only blocks the answer when the disease model is also unsure
CAM_ALPHA, SEG_ALPHA = 0.45, 0.5

try:
    BILINEAR = Image.Resampling.BILINEAR
    NEAREST = Image.Resampling.NEAREST
except AttributeError:   # old Pillow
    BILINEAR, NEAREST = Image.BILINEAR, Image.NEAREST


def _jet(x):
    """Heat-map colours (same family as matplotlib 'jet'): x in [0,1] -> uint8 RGB."""
    x = np.clip(x, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def _png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _prep(img, size, mean, std):
    a = np.asarray(img.resize((size, size), BILINEAR), dtype=np.float32) / 255.0
    a = (a - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


class EdgePlantXPipeline:
    def __init__(self, onnx_dir=None, rules_path=None, threads=None):
        d = Path(onnx_dir or os.environ.get("EDGEPLANTX_ONNX_DIR") or DEFAULT_ONNX_DIR)
        need = ["disease_cam_fp32.onnx", "gradcam_head.npz", "severity_fp32.onnx", "edgeplantx_meta.json"]
        missing = [n for n in need if not (d / n).exists()]
        if missing:
            raise FileNotFoundError(f"Missing in {d}: {missing}. Run  python export_app_models.py  once (see README).")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        prov = ["CPUExecutionProvider"]
        self.disease = ort.InferenceSession(str(d / "disease_cam_fp32.onnx"), so, providers=prov)
        self.severity = ort.InferenceSession(str(d / "severity_fp32.onnx"), so, providers=prov)
        meta = json.load(open(d / "edgeplantx_meta.json"))
        self.dm, self.sm = meta["disease"], meta["severity"]
        self.idx_to_class = {int(k): v for k, v in self.dm["idx_to_class"].items()}
        self.bins = [(float(u), n) for u, n in self.sm["severity_bins"]]
        h = np.load(d / "gradcam_head.npz")
        self.W1, self.b1, self.W2 = h["W1"], h["b1"], h["W2"]
        self.engine = RecommendationEngine(rules_path or (APP_DIR / "treatment_rules.json"))

    # ---------------------------------------------------------------- pieces
    def _level(self, pct):
        for upper, name in self.bins:
            if pct < upper:
                return name
        return self.bins[-1][1]

    def gradcam(self, feats, class_idx):
        """feats: (C,H,W) last feature map. Returns heat-map in [0,1] with shape (H,W)."""
        pooled = feats.mean(axis=(1, 2))
        z = self.W1 @ pooled + self.b1
        dh = np.where(z < -3, 0.0, np.where(z > 3, 1.0, (2 * z + 3) / 6))     # derivative of hard-swish
        w = self.W1.T @ (dh * self.W2[class_idx])                              # importance of each channel
        cam = np.maximum((w[:, None, None] * feats).sum(axis=0), 0)
        cam = np.asarray(Image.fromarray(cam.astype(np.float32), mode="F").resize((DISPLAY, DISPLAY), BILINEAR))
        cam = cam - cam.min()
        peak = cam.max()
        return cam / peak if peak > 0 else cam * 0

    # ---------------------------------------------------------------- main
    def analyze(self, image_bytes):
        t_all = time.perf_counter()
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")          # phone photos can be rotated
        base = np.asarray(img.resize((DISPLAY, DISPLAY), BILINEAR))

        # 1. disease
        t0 = time.perf_counter()
        x = _prep(img, self.dm["img_size"], self.dm["mean"], self.dm["std"])
        logits, feats = self.disease.run(None, {"input": x})
        probs = _softmax(logits[0])
        order = np.argsort(probs)[::-1]
        top = [{"class": self.idx_to_class[int(i)], "prob": float(probs[i])} for i in order[:3]]
        cls = top[0]["class"]; conf = top[0]["prob"]
        t_dis = (time.perf_counter() - t0) * 1000

        # 2. Grad-CAM
        t0 = time.perf_counter()
        cam = self.gradcam(feats[0], int(order[0]))
        cam_img = ((1 - CAM_ALPHA) * base + CAM_ALPHA * _jet(cam)).astype(np.uint8)
        t_cam = (time.perf_counter() - t0) * 1000

        # 3. severity mask
        t0 = time.perf_counter()
        xs = _prep(img, self.sm["img_size"], self.sm["mean"], self.sm["std"])
        mask = self.severity.run(None, {"input": xs})[0][0].argmax(0).astype(np.uint8)
        t_sev = (time.perf_counter() - t0) * 1000
        leaf_px, lesion_px = int((mask > 0).sum()), int((mask == 2).sum())
        leaf_frac = leaf_px / mask.size
        pct = 100.0 * lesion_px / max(leaf_px, 1)
        mask_big = np.asarray(Image.fromarray(mask).resize((DISPLAY, DISPLAY), NEAREST))
        col = np.zeros_like(base)
        col[mask_big == 1] = (60, 200, 60)
        col[mask_big == 2] = (230, 40, 40)
        m3 = (mask_big > 0)[..., None]
        seg_img = np.where(m3, (1 - SEG_ALPHA) * base + SEG_ALPHA * col, base).astype(np.uint8)

        # 4. advice
        rule = self.engine.classes.get(self.engine.match_class(cls) or "", None)
        is_healthy = bool(rule and rule["kind"] == "healthy")
        applicable = bool(rule and rule["severity_applicable"])
        measured = leaf_frac >= MIN_LEAF_FRACTION
        level = self._level(pct) if (applicable and not is_healthy and measured) else None
        runner_up = (top[1]["class"], top[1]["prob"]) if len(top) > 1 else None

        if not measured and conf < NO_LEAF_CONF:
            status = "no_leaf"
            advice = {"status": "no_leaf", "headline": "No leaf found in the photo.",
                      "steps": ["Take a new photo with one leaf filling most of the frame, in daylight, on a plain background."],
                      "organic_options": [], "organic_note": "", "sources": [], "disclaimer": self.engine.rules["disclaimer"],
                      "verify_note": None, "text": ""}
        else:
            advice = self.engine.recommend(cls, severity_level=level if level else "N/A",
                                           severity_pct=pct if level else None, confidence=conf, runner_up=runner_up)
            if not measured and applicable and not is_healthy:
                advice["verify_note"] = ((advice.get("verify_note") or "") + " The leaf outline was not clearly found, so severity could not be measured; "
                                         "retake the photo on a plain, lighter background for a severity reading.").strip()
            status = advice["status"]

        return {
            "status": status,
            "disease": {"class": cls, "pretty": cls.replace("___", " - ").replace("_", " "), "confidence": conf, "top3": top},
            "severity": {"applicable": applicable and not is_healthy, "measured": measured, "percent": round(pct, 1), "level": level,
                         "leaf_fraction": round(leaf_frac, 3)},
            "advice": advice,
            "images": {"original": _png_b64(base), "gradcam": _png_b64(cam_img), "severity": _png_b64(seg_img)},
            "timing_ms": {"disease": round(t_dis, 1), "gradcam": round(t_cam, 1), "severity": round(t_sev, 1),
                          "total": round((time.perf_counter() - t_all) * 1000, 1)},
        }
