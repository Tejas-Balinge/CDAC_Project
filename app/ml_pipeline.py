"""Three pre-trained models: YOLOv8 shelf detector, SigLIP SKU matcher, PaddleOCR price reader."""
import glob
import os
import re
import shutil

import numpy as np
from PIL import Image, ImageOps

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")
REFS_DIR = os.environ.get("SHELF_REFS", os.path.join(APP_DIR, "catalog_refs"))
DETECTOR_PATH = os.path.join(MODELS_DIR, "shelf_detector.pt")
ENCODER_DIR = os.path.join(MODELS_DIR, "sku_encoder")

DETECTOR_REPO = "foduucom/product-detection-in-shelf-yolov8"
# Pinned commit: a .pt file is a pickle, so do not silently pick up new uploads.
DETECTOR_REVISION = "daee484e1d2059af1fc8b68b1f63cd8b972d6f7f"
ENCODER_REPO = "google/siglip-base-patch16-224"
SIM_THRESHOLD = 0.70
UNKNOWN = "Unknown / Review"


# ---------------------------------------------------------------- downloads
def download_detector():
    if not os.path.exists(DETECTOR_PATH):
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(DETECTOR_REPO, "best.pt", revision=DETECTOR_REVISION)
        os.makedirs(MODELS_DIR, exist_ok=True)
        shutil.copy(cached, DETECTOR_PATH)
    return DETECTOR_PATH


def download_encoder():
    if not os.path.exists(os.path.join(ENCODER_DIR, "config.json")):
        from transformers import AutoImageProcessor, AutoModel
        AutoImageProcessor.from_pretrained(ENCODER_REPO).save_pretrained(ENCODER_DIR)
        # config.json is written here, so it only exists once the weights are saved.
        AutoModel.from_pretrained(ENCODER_REPO).save_pretrained(ENCODER_DIR)
    return ENCODER_DIR


# ---------------------------------------------------------------- detector
def map_class(name):
    return "empty_space" if "empty" in str(name).lower() else "product"


class ShelfDetector:
    def __init__(self, path=None, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(path or download_detector())
        self.conf = conf

    def detect(self, image):
        res = self.model.predict(image, conf=self.conf, iou=0.5, agnostic_nms=True,
                                 max_det=300, verbose=False)[0]
        out = []
        for b in res.boxes:
            out.append({
                "box": [float(v) for v in b.xyxy[0].tolist()],
                "class": map_class(res.names[int(b.cls[0])]),
                "det_conf": float(b.conf[0]),
            })
        return out


# ---------------------------------------------------------------- SKU matcher
class SKURecognizer:
    def __init__(self, path=None, refs_dir=REFS_DIR, threshold=SIM_THRESHOLD):
        import torch
        from transformers import AutoImageProcessor, AutoModel, SiglipVisionModel
        path = path or download_encoder()
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(path)
        try:
            self.model = SiglipVisionModel.from_pretrained(path).to(self.device).eval()
            self._vision_only = True
        except Exception:
            self.model = AutoModel.from_pretrained(path).to(self.device).eval()
            self._vision_only = False
        self.refs_dir = refs_dir
        self.threshold = threshold
        self._signature = None
        self._refs = []

    def embed(self, images):
        inputs = self.processor(images=[i.convert("RGB") for i in images], return_tensors="pt")
        with self.torch.inference_mode():
            px = inputs["pixel_values"].to(self.device)
            if self._vision_only:
                feats = self.model(pixel_values=px).pooler_output
            else:
                feats = self.model.get_image_features(pixel_values=px)
                # transformers 4.x returns a tensor, 5.x returns an output object.
                if not self.torch.is_tensor(feats):
                    feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feats.cpu().numpy()

    def _load_refs(self):
        os.makedirs(self.refs_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(self.refs_dir, "*_*.*")))
        files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        signature = [(f, os.path.getmtime(f), os.path.getsize(f)) for f in files]
        if signature != self._signature:
            if not files:
                self._refs = []
                self._signature = signature
                return
            skus = [os.path.basename(f).split("_")[0] for f in files]
            imgs = []
            for f in files:
                with Image.open(f) as im:
                    imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
            self._refs = list(zip(skus, self.embed(imgs)))
            self._signature = signature

    def match(self, crops):
        """Return [(sku or None, similarity)] for each crop."""
        if not crops:
            return []
        self._load_refs()
        if not self._refs:
            return [(None, 0.0) for _ in crops]
        matrix = np.stack([e for _, e in self._refs])
        out = []
        for i in range(0, len(crops), 32):
            sims = self.embed(crops[i:i + 32]) @ matrix.T
            for row in sims:
                best = int(row.argmax())
                score = float(row[best])
                out.append((self._refs[best][0] if score >= self.threshold else None, score))
        return out


# ---------------------------------------------------------------- price OCR
CURRENCY_RE = re.compile(r"(?:₹|\bRs\.?|\bINR\b|\bMRP\b[\s:.]*(?:₹|Rs\.?)?)\s*(\d{1,5}(?:\.\d{1,2})?)", re.I)
BARE_RE = re.compile(r"^\s*(\d{1,5}(?:\.\d{1,2})?)\s*(?:/-)?\s*$")


def parse_price(text, max_plausible=150):
    """Return (price, corrected_flag) or None.

    OCR models often lack the rupee glyph and read '₹40' as '740', '240' or 'F40'.
    Such readings are repaired only when implausibly large, and are flagged.
    """
    text = text.strip().replace(",", "")
    m = CURRENCY_RE.search(text)
    if m:
        return float(m.group(1)), False
    m = re.match(r"^[%?FZR€£¥￥]\s*(\d{1,4}(?:\.\d{1,2})?)\s*(?:/-)?$", text)
    if m:
        return float(m.group(1)), True
    m = BARE_RE.match(text)
    if not m:
        return None
    raw = m.group(1)
    value = float(raw)
    if value > max_plausible and len(raw.split(".")[0]) >= 3 and raw[0] in "237" and raw[1] != "0":
        return float(raw[1:]), True
    return value, False


def normalise_ocr(result):
    """Turn PaddleOCR 3.x or 2.x output into [(text, confidence, [x1,y1,x2,y2])]."""
    lines = []
    for page in result or []:
        if page is None:
            continue
        if hasattr(page, "get") and page.get("rec_texts") is not None:      # 3.x
            polys = page.get("rec_polys")
            if polys is None:
                polys = page.get("dt_polys")
            for text, score, poly in zip(page["rec_texts"], page["rec_scores"], polys):
                lines.append((text, float(score), _bbox(poly)))
        else:                                                               # 2.x
            for poly, (text, score) in page:
                lines.append((text, float(score), _bbox(poly)))
    return lines


def _bbox(poly):
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def _mask_price_zones(image, products):
    """Build a compact image containing only candidate shelf-edge strips below product boxes."""
    w_img, h_img = image.size
    zones = []
    for d in products:
        x1, y1, x2, y2 = d["box"]
        w, h = x2 - x1, y2 - y1
        cx = (x1 + x2) / 2
        zx1, zy1 = max(0, int(cx - w)), max(0, int(y2 - 0.05 * h))
        zx2, zy2 = min(w_img, int(cx + w)), min(h_img, int(y2 + 0.65 * h))
        if zx2 > zx1 and zy2 > zy1:
            zones.append((zx1, zy1, zx2, zy2))
    if not zones:
        return None, (0, 0)
    ox1 = max(0, min(z[0] for z in zones) - 16)
    oy1 = max(0, min(z[1] for z in zones) - 16)
    ox2 = min(w_img, max(z[2] for z in zones) + 16)
    oy2 = min(h_img, max(z[3] for z in zones) + 16)
    canvas = Image.new("RGB", (ox2 - ox1, oy2 - oy1), (240, 240, 240))
    for zx1, zy1, zx2, zy2 in zones:
        canvas.paste(image.crop((zx1, zy1, zx2, zy2)), (zx1 - ox1, zy1 - oy1))
    return canvas, (ox1, oy1)


class PriceReader:
    def __init__(self):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR
        try:    # PaddleOCR 3.x: mobile det + English mobile rec + oneDNN for fast CPU inference
            self.ocr = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="en_PP-OCRv5_mobile_rec",
                use_textline_orientation=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                enable_mkldnn=True,
            )
            self.v3 = True
        except (TypeError, ValueError):
            self.ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
            self.v3 = False

    def read(self, image):
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        result = self.ocr.predict(bgr) if self.v3 else self.ocr.ocr(bgr, cls=False)
        return normalise_ocr(result)

    def read_zones(self, image, products):
        canvas, (ox, oy) = _mask_price_zones(image, products)
        if canvas is None:
            return []
        return [(txt, sc, [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy])
                for txt, sc, b in self.read(canvas)]


def extract_prices(lines, max_plausible=150, min_conf=0.5):
    tags = []
    for text, conf, box in lines:
        parsed = parse_price(text, max_plausible)
        if parsed and conf >= min_conf and parsed[0] > 0:
            tags.append({"text": text, "price": parsed[0], "corrected": parsed[1],
                         "conf": conf, "box": box})
    return tags


def associate_prices(detections, tags):
    """Attach each price tag to the product box directly above it."""
    products = [d for d in detections if d["class"] == "product"]
    for tag in tags:
        tx = (tag["box"][0] + tag["box"][2]) / 2
        ty = (tag["box"][1] + tag["box"][3]) / 2
        best = None
        for d in products:
            x1, y1, x2, y2 = d["box"]
            w, h = x2 - x1, y2 - y1
            gap = ty - y2
            dx = abs(tx - (x1 + x2) / 2)
            # tag must be below the box (not printed on the pack), close, and roughly under it
            if gap < -0.03 * h or gap > 0.6 * h or dx > w:
                continue
            score = max(gap, 0) / h + dx / w
            if best is None or score < best[0]:
                best = (score, d)
        if best:
            d = best[1]
            if "price_tag" not in d or best[0] < d["price_tag"]["score"]:
                d["price_tag"] = {**tag, "score": best[0]}
    return detections


# ---------------------------------------------------------------- orchestration
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


class ShelfPipeline:
    def __init__(self):
        self._models = {}
        self.errors = {}

    def _get(self, key, factory):
        if key not in self._models:
            try:
                self._models[key] = factory()
                self.errors.pop(key, None)
            except Exception as exc:
                self.errors[key] = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(f"{key} model failed to load - {self.errors[key]}") from exc
        return self._models[key]

    @property
    def detector(self):
        return self._get("detector", ShelfDetector)

    @property
    def recognizer(self):
        return self._get("recognizer", SKURecognizer)

    @property
    def ocr(self):
        return self._get("ocr", PriceReader)

    def run(self, image, fallback_layout=None, max_plausible=150, sim_threshold=None):
        """fallback_layout is only passed for the synthetic sample image."""
        raw = self.detector.detect(image)
        detections, source = raw, "yolo"
        if fallback_layout:
            hits = sum(any(_iou(g["box"], d["box"]) > 0.4 and g["class"] == d["class"] for d in raw)
                       for g in fallback_layout)
            if hits < len(fallback_layout) or len(raw) > len(fallback_layout):
                detections = [{**g, "det_conf": None} for g in fallback_layout]
                source = "sample_layout_fallback"
        products = [d for d in detections if d["class"] == "product"]
        crops = [image.crop(tuple(int(v) for v in d["box"])) for d in products]
        rec = self.recognizer
        prev_thresh = getattr(rec, "threshold", None)
        if sim_threshold is not None and prev_thresh is not None:
            rec.threshold = sim_threshold
        try:
            matches = rec.match(crops)
        finally:
            if prev_thresh is not None:
                rec.threshold = prev_thresh
        for d, (sku, sim) in zip(products, matches):
            d["sku"], d["similarity"] = sku, round(sim, 4)
        if not products:
            lines, tags = [], []
        else:
            lines = self.ocr.read_zones(image, products) if hasattr(self.ocr, "read_zones") else self.ocr.read(image)
            tags = extract_prices(lines, max_plausible)
            associate_prices(detections, tags)
        meta = {"detection_source": source, "yolo_raw_boxes": len(raw),
                "ocr_lines": len(lines), "price_tags": len(tags)}
        return detections, meta
