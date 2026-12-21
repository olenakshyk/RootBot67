"""Contact sheet of labelled frames (boxes + class names; ignore regions dashed grey).

Usage: python ml/synthetic/sheet.py <run_dir> <out.jpg> [n=12] [--tile 800] [--crops | --ignored] [--recent N]
  --crops: instead of whole frames, a grid of box crops per class (to check tightness / looks).
  --ignored: the n frames with most ignored pieces (labelled class, no box): thin boxes = boxed, thick red dashed =
             ignored with class name and reason, then zoomed crops of every ignored spot.
Class names are written in full, exactly as in ml/classes.py.
"""
import glob, json, os, random, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ml.classes import NAMES, LABELLED  # noqa: E402

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data'))
COL = {0: (0, 120, 255), 1: (255, 90, 0), 2: (0, 200, 0), 3: (255, 255, 255), 5: (255, 0, 160), 6: (0, 255, 120),
       7: (120, 255, 0), 12: (0, 200, 255), 13: (255, 200, 0), 14: (0, 255, 200), 15: (200, 200, 200), 16: (0, 0, 255)}


def text(im, t, org, c, scale=0.45, th=1):
    """label on a dark background box so it reads on any image"""
    (w, h), base = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    cv2.rectangle(im, (x - 1, y - h - 2), (x + w + 1, y + base), (30, 30, 30), -1)
    cv2.putText(im, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, c, th, cv2.LINE_AA)


def dashed(im, p1, p2, c, th=3, dash=7):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in [((x1, y1), (x2, y1)), ((x1, y2), (x2, y2)), ((x1, y1), (x1, y2)), ((x2, y1), (x2, y2))]:
        n = max(1, (abs(b[0] - a[0]) + abs(b[1] - a[1])) // dash)
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            q0 = (int(a[0] + (b[0] - a[0]) * t0), int(a[1] + (b[1] - a[1]) * t0))
            q1 = (int(a[0] + (b[0] - a[0]) * t1), int(a[1] + (b[1] - a[1]) * t1))
            cv2.line(im, q0, q1, c, th)


IGN = (0, 0, 255)  # ignored pieces: red, thick dashed


def draw(d, tile, ignored=False, im=None):
    im = cv2.imread(os.path.join(DATA, d['image'])) if im is None else im
    s = tile / im.shape[1]
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for b in d['boxes']:
        x1, y1, x2, y2 = [int(round(v * s)) for v in b[:4]]
        c = COL.get(b[4], (0, 0, 255))
        cv2.rectangle(im, (x1, y1), (x2, y2), c, 1)
        if not ignored:
            text(im, NAMES[b[4]], (x1, max(10, y1 - 3)), c, 0.38)
    info = d.get('ignore_info') or [None] * len(d.get('ignore', []))
    for k, (b, inf) in enumerate(zip(d.get('ignore', []), info)):
        x1, y1, x2, y2 = [int(round(v * s)) for v in b[:4]]
        if ignored:
            dashed(im, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), IGN, 2)
            t = f"#{k + 1} {inf['name']}: {inf['reason']}" if inf else f'#{k + 1}'
            text(im, t, (x1, min(im.shape[0] - 4, y2 + 14)), (255, 255, 255), 0.42)
        else:
            cv2.rectangle(im, (x1, y1), (x2, y2), (128, 128, 128), 1)
    text(im, os.path.basename(d['image']) + f" {d['W']}x{d['H']}  boxes={len(d['boxes'])}  ignored={len(d.get('ignore', []))}",
         (4, 16), (255, 255, 255), 0.5)
    return im


def zooms(d, size=240):
    """zoomed crop around every ignored piece (full resolution), with all boxes drawn"""
    im = cv2.imread(os.path.join(DATA, d['image']))
    H, W = im.shape[:2]
    out = []
    for k, (b, inf) in enumerate(zip(d.get('ignore', []), d.get('ignore_info', []))):
        x1, y1, x2, y2 = b[:4]
        r = max(x2 - x1, y2 - y1, 24) * 2.2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        X1, Y1, X2, Y2 = int(max(0, cx - r)), int(max(0, cy - r)), int(min(W, cx + r)), int(min(H, cy + r))
        crop = im[Y1:Y2, X1:X2].copy()
        z = size / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        for bb in d['boxes']:
            p1 = (int((bb[0] - X1) * z), int((bb[1] - Y1) * z)); p2 = (int((bb[2] - X1) * z), int((bb[3] - Y1) * z))
            cv2.rectangle(crop, p1, p2, COL.get(bb[4], (0, 0, 255)), 1)
        dashed(crop, (int((x1 - X1) * z) - 2, int((y1 - Y1) * z) - 2), (int((x2 - X1) * z) + 2, int((y2 - Y1) * z) + 2), IGN, 3)
        t = np.full((size + 40, size, 3), 255, np.uint8)
        t[:crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f"#{k + 1} {inf['name']}", (3, size + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(t, inf['reason'], (3, size + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
        out.append(t)
    return out


def ignored_sheet(ds, out, nframes=6, tile=1440, per_row=6):
    ds = [d for d in ds if d.get('ignore_info')]
    ds.sort(key=lambda d: -len(d['ignore_info']))
    blocks = []
    for d in ds[:nframes]:
        fr = draw(d, tile, ignored=True)
        z = zooms(d, tile // per_row)
        z += [np.full_like(z[0], 255)] * (-len(z) % per_row)
        rows = [np.hstack(z[i:i + per_row]) for i in range(0, len(z), per_row)]
        blocks += [fr] + rows + [np.full((14, tile, 3), 80, np.uint8)]
    if not blocks:
        blocks = [np.full((60, tile, 3), 255, np.uint8)]
        text(blocks[0], 'no ignored pieces', (10, 40), (0, 0, 0), 0.8)
    head = np.full((44, tile, 3), 255, np.uint8)
    cv2.putText(head, 'thin box = boxed piece; thick red dashed = labelled-class piece WITHOUT a box (ignore region): '
                'visible < 20 % (more than 80 % hidden) or a side < 6 px', (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([head] + blocks), [cv2.IMWRITE_JPEG_QUALITY, 90])


def crops(ds, per=14, size=72):
    rows = []
    by = {c: [] for c in LABELLED}
    for d in ds:
        for b in d['boxes']:
            by[b[4]].append((d, b))
    rnd = random.Random(0)
    for c in LABELLED:
        L = by[c]
        rnd.shuffle(L)
        tiles = []
        for d, b in L[:per]:
            im = cv2.imread(os.path.join(DATA, d['image']))
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            p = 3
            cr = im[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p].copy()
            cv2.rectangle(cr, (min(p, x1), min(p, y1)), (min(p, x1) + x2 - x1 - 1, min(p, y1) + y2 - y1 - 1), (0, 0, 255), 1)
            h, w = cr.shape[:2]
            k = size / max(h, w)
            cr = cv2.resize(cr, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_NEAREST)
            t = np.full((size, size, 3), 40, np.uint8)
            t[:cr.shape[0], :cr.shape[1]] = cr
            tiles.append(t)
        tiles += [np.full((size, size, 3), 255, np.uint8)] * (per - len(tiles))
        lab = np.full((size, 150, 3), 255, np.uint8)
        cv2.putText(lab, f'{NAMES[c]} ({len(L)})', (2, size // 2), 0, 0.4, (0, 0, 0), 1)
        rows.append(np.hstack([lab] + tiles))
    return np.vstack(rows)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    run, out = a[0], a[1]
    n = int(a[2]) if len(a) > 2 else 12
    tile = int(sys.argv[sys.argv.index('--tile') + 1]) if '--tile' in sys.argv else 800
    for o in ('--tile', '--recent'):
        if o in sys.argv:
            v = sys.argv[sys.argv.index(o) + 1]
            a.remove(v) if v in a[2:] else None
    fs = sorted(glob.glob(run + '/labels/*.json'))
    if '--recent' in sys.argv:  # only the last N frames (QA sheets of a running stream)
        fs = fs[-int(sys.argv[sys.argv.index('--recent') + 1]):]
    ds = [json.load(open(f)) for f in fs]
    if '--crops' in sys.argv:
        cv2.imwrite(out, crops(ds))
        return
    if '--ignored' in sys.argv:
        ignored_sheet(ds, out, n)
        return
    rnd = random.Random(1)
    pick = sorted(rnd.sample(ds, min(n, len(ds))), key=lambda d: d['image'])
    ims = [draw(d, tile) for d in pick]
    hmax = max(i.shape[0] for i in ims)
    ims = [cv2.copyMakeBorder(i, 0, hmax - i.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
    cols = 3 if len(ims) > 4 else 2
    ims += [np.full_like(ims[0], 255)] * (-len(ims) % cols)
    cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    main()
