"""Детектор для машинної розмітки і зіставлення рамок.

- `Detector` — ансамбль моделей ultralytics, навчених на підмножині `all` (12 класів), повертає повні id класів
  `ml/classes.py`; за бажанням TTA і плитки для великих кадрів.
- `fuse` — голосування ансамблю (WBF без урахування класу), `iou` — перетин рамок.
- `colour_gate` — машинні рамки зелених / синіх плоских фігурок і воїнів з невідповідним кольором стають зонами ignore.
- `centre_match` — зіставлення передбачень з розміткою за центром рамки (угорський алгоритм).

Звідки взялося: ml/research/2026-11-07-relabel-scheme-v2.md і ml/research/2026-11-08-separate-vs-single-model.md.
"""
import numpy as np

from ml.classes import ID


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (A[:, None] + B[None] - inter + 1e-9)


def fuse(preds, thr=0.55):
    """class-agnostic WBF vote over models: cluster (IoU >= thr, greedy by conf), box = conf-weighted mean,
    class = argmax of summed conf, conf = that sum / number of models. preds: list of (n,6) [x1 y1 x2 y2 conf cls]"""
    M = len(preds)
    allp = np.concatenate([np.c_[p, np.full(len(p), m)] for m, p in enumerate(preds) if len(p)]) if any(len(p) for p in preds) else np.zeros((0, 7))
    order = np.argsort(-allp[:, 4]); used = np.zeros(len(allp), bool); out = []
    for i in order:
        if used[i]: continue
        io = iou(allp[i, :4], allp[:, :4])[0]
        cl = np.nonzero((io >= thr) & ~used)[0]
        if i not in cl: cl = np.append(cl, i).astype(int)  # zero-area boxes have IoU 0 even with themselves
        # one box per model: the best of each model in the cluster
        best = {}
        for j in cl:
            m = int(allp[j, 6])
            if m not in best or allp[j, 4] > allp[best[m], 4]: best[m] = j
        sel = np.array(list(best.values())); used[cl] = True
        w = allp[sel, 4]; box = (allp[sel, :4] * w[:, None]).sum(0) / w.sum()
        votes = {}
        for j in sel: votes[int(allp[j, 5])] = votes.get(int(allp[j, 5]), 0) + allp[j, 4]
        c = max(votes, key=votes.get)
        out.append([*box, votes[c] / M, c])
    return np.array(out, np.float32).reshape(-1, 6)


class Detector:
    """ensemble of ultralytics models trained on subset 'all' (12 classes) -> full class ids"""
    def __init__(self, weights, tta=False, tiles=False):
        from ultralytics import YOLO
        from ml.classes import subset_ids
        self.models = [YOLO(w) for w in weights]
        remap, _ = subset_ids('all'); self.inv = {k: c for c, k in remap.items()}; self.tta = tta; self.tiles = tiles

    def one(self, m, img):
        r = m.predict(img, imgsz=1024, conf=0.05, iou=0.6, augment=self.tta, verbose=False, max_det=300)[0].boxes
        p = np.c_[r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), [self.inv[int(c)] for c in r.cls.cpu().numpy()]] if len(r) else np.zeros((0, 6))
        return p.astype(np.float32)

    def grid(self, m, img, n=3, ov=0.2):
        """n x n overlapping tiles (each to 1024) + the full frame, merged by NMS; for very large frames"""
        H, W = img.shape[:2]; tw, th = int(W / (n - (n - 1) * ov)), int(H / (n - (n - 1) * ov)); parts = [self.one(m, img)]
        for y0 in np.linspace(0, H - th, n).astype(int):
            for x0 in np.linspace(0, W - tw, n).astype(int):
                p = self.one(m, img[y0:y0 + th, x0:x0 + tw]).copy()
                if len(p):
                    inner = ((p[:, 0] <= 2) & (x0 > 0)) | ((p[:, 1] <= 2) & (y0 > 0)) | ((p[:, 2] >= tw - 2) & (x0 < W - tw)) | ((p[:, 3] >= th - 2) & (y0 < H - th))
                    p = p[~inner]; p[:, [0, 2]] += x0; p[:, [1, 3]] += y0; parts.append(p)
        allp = np.concatenate(parts); allp = allp[np.argsort(-allp[:, 4])]; keep = []
        for b in allp:
            if keep and iou(b[:4], np.array(keep)[:, :4])[0].max() >= 0.5: continue
            keep.append(b)
        return np.array(keep, np.float32).reshape(-1, 6)

    def tiled(self, m, img, ov=0.25):
        """full frame + 2x2 overlapping tiles (each upscaled to 1024), boxes cut by an inner tile border dropped,
        merged by NMS (IoU 0.5, keep the higher conf). On the user's 16 BGG test photos: recall 0.70 -> 0.76,
        precision 0.95 -> 0.91 at conf 0.5 (round-3 model)."""
        H, W = img.shape[:2]; tw, th = int(W / (2 - ov)), int(H / (2 - ov)); parts = [self.one(m, img)]
        for y0 in (0, H - th):
            for x0 in (0, W - tw):
                p = self.one(m, img[y0:y0 + th, x0:x0 + tw]).copy()
                if len(p):
                    inner = ((p[:, 0] <= 2) & (x0 > 0)) | ((p[:, 1] <= 2) & (y0 > 0)) | ((p[:, 2] >= tw - 2) & (x0 == 0)) | ((p[:, 3] >= th - 2) & (y0 == 0))
                    p = p[~inner]; p[:, [0, 2]] += x0; p[:, [1, 3]] += y0; parts.append(p)
        allp = np.concatenate(parts); allp = allp[np.argsort(-allp[:, 4])]; keep = []
        for b in allp:
            if keep and iou(b[:4], np.array(keep)[:, :4])[0].max() >= 0.5: continue
            keep.append(b)
        return np.array(keep, np.float32).reshape(-1, 6)

    def __call__(self, img_bgr):
        preds = [(self.grid(m, img_bgr, self.tiles) if isinstance(self.tiles, int) and self.tiles > 2 else self.tiled(m, img_bgr)) if self.tiles else self.one(m, img_bgr) for m in self.models]
        return fuse(preds) if len(preds) > 1 else preds[0]


def centre_match(q, g):
    from scipy.optimize import linear_sum_assignment
    if not len(q) or not len(g): return [], set(), set()
    qc = (q[:, :2] + q[:, 2:4]) / 2; gc = (g[:, :2] + g[:, 2:4]) / 2; gs = np.maximum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1])
    D = np.linalg.norm(qc[:, None] - gc[None], axis=2) / (0.5 * gs[None]) + 1e3 * (q[:, 4][:, None] != g[:, 4][None])
    r, c = linear_sum_assignment(np.minimum(D, 1e3)); ok = [(i, j) for i, j in zip(r, c) if D[i, j] <= 1]
    return ok, {i for i, _ in ok}, {j for _, j in ok}


GATE = {ID['alliance_building']: (28, 95, 0.03), ID['alliance_token']: (28, 95, 0.03), ID['eyrie_building']: (90, 135, 0.03),
        ID['eyrie_score']: (90, 135, 0.08), ID['alliance_score']: (28, 95, 0.08), ID['marquise_score']: (3, 25, 0.08)}


def colour_gate(d, im, min_frac=0.03):
    """machine boxes of green / blue flat pieces with almost no green / blue inside -> ignore region (not label,
    not background). Checked on the user's BGG labels: true boxes pass at 83-92 %, white item tiles fail."""
    import cv2
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); keep = []
    for b in d['boxes']:
        c = int(b[4])
        if c in GATE and b[6] != 'legacy':
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            px = hsv[max(0, y1):max(1, y2), max(0, x1):max(1, x2)].reshape(-1, 3)
            lo, hi, need = GATE[c]
            f = float(((px[:, 0] >= lo) & (px[:, 0] <= hi) & (px[:, 1] >= 50) & (px[:, 2] >= 35)).mean()) if len(px) else 0.0
            if f < need:
                d['ignore'].append([round(float(v), 1) for v in b[:4]]); d.setdefault('gated', 0); d['gated'] += 1; continue
        keep.append(b)
    d['boxes'] = keep
    return warrior_hue_gate(d, hsv)


# median hue of saturated pixels, from the user's BGG labels: eyrie 100-115 (pct1 100), alliance 25-72 (pct5 29);
# expansion pieces: turquoise ~85-95 (otters), yellow ~20-28 (lizards) -> outside the range -> ignore
WARRIOR_HUE = {ID['eyrie_warrior']: (97, 135), ID['alliance_warrior']: (28, 95)}


def warrior_hue_gate(d, hsv):
    keep = []
    for b in d['boxes']:
        c = int(b[4])
        if c in WARRIOR_HUE and b[6] == 'model':
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            px = hsv[max(0, y1):max(1, y2), max(0, x1):max(1, x2)].reshape(-1, 3); px = px[(px[:, 1] >= 70) & (px[:, 2] >= 40)]
            lo, hi = WARRIOR_HUE[c]
            if len(px) > 20 and not lo <= float(np.median(px[:, 0])) <= hi:
                d['ignore'].append([round(float(v), 1) for v in b[:4]]); d['hue_gated'] = d.get('hue_gated', 0) + 1; continue
        keep.append(b)
    d['boxes'] = keep
    return d
