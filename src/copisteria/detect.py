"""The v7 detector, loaded once, run over many pages (the training tokenizer and the reader both use it).

Output is one record per detection: cls, conf, xyxy, bbox, and for notes and rests their attributes (attrs,
attr_p, attr_dist), the format the reader caches as ``<stem>.dets_v7_<imgsz>.json`` beside a page. A page is scaled
so that its staff space lands at TARGET_SP (10.6 px) at the model's input.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .paths import detector, require

TARGET_SP = 10.6
IMGSZ_MIN, IMGSZ_MAX = 640, 4096
SPACE_AGREE = 0.25      # the ink's staff space stands while the measure boxes' is within a quarter of it
# classes whose boxes span other symbols, and may be centred on one of them
GROUPS = ("tuplet_", "measure", "beam", "curve", "hairpin")
SIGNS = ("note", "rest", "accid", "clef", "keySig", "dots", "artic", "flag")     # what a second read may add
BAR_LINE_P = 0.3        # bar lines painted over for the second read (Detector.run_page)
HIDDEN_P = 0.5          # what it shows at the centre of a measure box is taken from here on


def imgsz_for(staff_space: float, long_side: int, target: float = TARGET_SP) -> int:
    if staff_space <= 0:
        return 2048
    return int(min(IMGSZ_MAX, max(IMGSZ_MIN, round(long_side * target / staff_space / 32) * 32)))


def measure_space(dets: list[dict]) -> float:
    """The staff space the confident measure boxes give (a measure box is four staff spaces tall), 0 without any."""
    hs = sorted(d["xyxy"][3] - d["xyxy"][1] for d in dets if d["cls"] == "measure" and d["conf"] >= 0.5)
    return hs[len(hs) // 2] / 4 if hs else 0.0


def staff_space(ink: float, boxes: float) -> float:
    """The staff space a page is read at: the ink staff finder's, unless it found none or the measure boxes of a
    first read (``boxes``, measure_space) put it more than SPACE_AGREE away. On a scan the finder can lock onto half
    or twice the spacing, and the detector read at that size misses most of the page."""
    if ink <= 0 or (boxes > 0 and abs(ink / boxes - 1) > SPACE_AGREE):
        return boxes
    return ink


def _centre(d: dict) -> tuple[float, float]:
    x0, y0, x1, y1 = d["xyxy"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def hidden(dets: list[dict], again: list[dict], painted: list[tuple[float, float]], sp: float) -> list[dict]:
    """The symbols of a second read (``again``) that the first has nothing like at their place: likely ones at the
    centre of a measure box, elsewhere only sure notes and rests that do not touch what was painted over."""
    def of(ds, family):
        return [d for d in ds if d["cls"].partition("_")[0] in family]

    def near(p, qs, r):
        return any(abs(p[0] - q[0]) < r and abs(p[1] - q[1]) < r for q in qs)

    families = [("note", "rest"), *((f,) for f in SIGNS[2:])]
    bars = [_centre(d) for d in dets if d["cls"] == "measure"]
    out = []
    for family in families:
        known = [_centre(d) for d in of(dets, family)]
        for d in of(again, family):
            c = _centre(d)
            if near(c, known, 0.6 * sp):
                continue
            clear = not any(d["xyxy"][0] < x1 + sp and d["xyxy"][2] > x0 - sp for x0, x1 in painted)
            if d["conf"] >= (HIDDEN_P if near(c, bars, 1.2 * sp) else 0.9 if clear and "note" in family else 1.1):
                out.append(d)
    return out


class Detector:
    def __init__(self, weights: str | Path | None = None, device: str | None = None):
        """``weights``: a detector checkpoint; by default the one COPISTERIA_DETECTOR names (paths.detector)."""
        import torch
        weights = require(weights or detector()[0])

        from .detector.small import models as M
        from .detector.small.data import ATTR_OFFSETS, ATTR_SIZES
        from .detector.small.export import ATTR_VOCAB, ATTRS
        self.torch, self.M = torch, M
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(weights, map_location=self.device, weights_only=False)
        self.classes = ck["classes"]
        self.model = M.build(ck["arch"], self.classes).to(self.device).eval()
        self.model.load_state_dict(ck["ema"])
        self.model.group_cls = torch.tensor([c.startswith(GROUPS) for c in self.classes], device=self.device)
        self.attr_cls = [c.partition("_")[0] in M.ATTR_CLASS_PREFIXES for c in self.classes]
        self.slices = {a: (ATTR_OFFSETS[a], ATTR_SIZES[a]) for a in ATTRS}
        self.vocab = ATTR_VOCAB

    @staticmethod
    def prepare(img, imgsz: int):
        """PIL image -> (float array at the model's scale, scale factor). CPU work, safe in a loader process."""
        from PIL import Image
        im = img.convert("L")
        s = imgsz / max(im.width, im.height)
        w2, h2 = max(32, round(im.width * s)), max(32, round(im.height * s))
        return np.asarray(im.resize((w2, h2), Image.LANCZOS), dtype=np.float32) / 255.0, s

    def run_array(self, arr: np.ndarray, s: float, conf: float = 0.05, cand_conf: float | None = None):
        """Detections at ``conf``. With ``cand_conf`` also the detector's sub-threshold candidates (decoded
        separately at that threshold, so the detections at ``conf`` are exactly the usual ones) and the image
        features: returns (dets, cands, feats), feats = float16 [len(dets) + len(cands), FEAT_DIM], the FPN map
        at each box's centre."""
        torch = self.torch
        h2, w2 = arr.shape
        H, W = math.ceil(h2 / 32) * 32, math.ceil(w2 / 32) * 32
        x = torch.ones(1, 1, H, W, device=self.device)
        x[0, 0, :h2, :w2] = torch.from_numpy(arr).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            o = self.model(x)
        dets = self._records(self.M.decode(self.model, o, thresh=conf)[0], s)
        if cand_conf is None:
            return dets
        cands = [r for r in self._records(self.M.decode(self.model, o, thresh=cand_conf)[0], s) if r["conf"] < conf]
        boxes = [[v * s for v in r["xyxy"]] for r in dets + cands]
        return dets, cands, self.features(o["f"], boxes, H, W)

    def run_page(self, arr: np.ndarray, s: float, conf: float = 0.05, dets: list[dict] | None = None) -> list[dict]:
        """Detections at ``conf``, with the symbols a bar's own box hid. A cell holds one symbol, and a measure box
        is centred on the middle line of its bar: a note or an accidental printed there is read as the measure,
        with nothing left of it. The page is read once more without its bar lines, where the measure boxes have
        other centres. ``dets``: the detections at this size, if it was read already."""
        if dets is None:
            dets = self.run_array(arr, s, conf)
        sp = measure_space(dets) * s
        if not sp:
            return dets
        blank, painted = arr.copy(), []
        for d in dets:
            if d["cls"].startswith("barLine") and d["conf"] >= BAR_LINE_P:
                x0, y0, x1, y1 = (v * s for v in d["xyxy"])
                x0, x1 = max(0, int(x0 - 0.3 * sp)), int(x1 + 0.3 * sp) + 1
                blank[max(0, int(y0 - 0.6 * sp)):int(y1 + 0.6 * sp) + 1, x0:x1] = 1.0
                painted.append((x0 / s, x1 / s))
        if not painted:
            return dets
        return dets + hidden(dets, self.run_array(blank, s, conf), painted, sp / s)

    def features(self, f, boxes, H: int, W: int) -> np.ndarray:
        """The FPN map bilinearly sampled at each box's centre (model-input pixels) -> float16 [n, C]."""
        torch = self.torch
        if not boxes:
            return np.zeros((0, f.shape[1]), np.float16)
        b = torch.tensor(boxes, dtype=torch.float32, device=f.device)
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        grid = torch.stack([cx / W * 2 - 1, cy / H * 2 - 1], -1)[None, None]           # 1, 1, n, 2
        v = torch.nn.functional.grid_sample(f.float(), grid, mode="bilinear", align_corners=False)
        return v[0, :, 0].T.cpu().numpy().astype(np.float16)

    def _records(self, d, s: float) -> list[dict]:
        logits = d["attrs"].float().cpu().numpy()
        dets = []
        for i, (b, sc, c) in enumerate(zip(d["boxes"].cpu().tolist(), d["scores"].cpu().tolist(),
                                           d["cls"].cpu().tolist())):
            b = [v / s for v in b]
            rec = {"cls": self.classes[c], "conf": round(sc, 3), "xyxy": [round(v, 1) for v in b],
                   "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            if self.attr_cls[c]:
                attrs, attr_p, attr_dist = {}, {}, {}
                for a, (off, n) in self.slices.items():
                    lg = logits[i, off:off + n]
                    e = np.exp(lg - lg.max()); p = e / e.sum()
                    k = int(np.argmax(p)); voc = self.vocab[a]
                    attrs[a] = voc[k]; attr_p[a] = round(float(p[k]), 4)
                    if len(voc) <= 12:
                        attr_dist[a] = {voc[j]: round(float(p[j]), 4) for j in range(len(voc)) if p[j] >= 0.005}
                rec["attrs"], rec["attr_p"], rec["attr_dist"] = attrs, attr_p, attr_dist
            dets.append(rec)
        return dets

    def run(self, img_path: str | Path, staff_space: float, conf: float = 0.05) -> list[dict]:
        from PIL import Image
        im = Image.open(img_path)
        arr, s = self.prepare(im, imgsz_for(staff_space, max(im.width, im.height)))
        return self.run_array(arr, s, conf)
