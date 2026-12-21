"""Turn raw Blender renders into labelled frames: boxes from the instance-ID render, camera-like degradation, JPEG.

Usage: python ml/synthetic/post.py <raw_dir> <run_dir> [--version V] [--min-visible 0.20]
  raw_dir: k.png, k_id.png, k.json from render_blender.py;  run_dir: data/work/synthetic_simulation/run_<date>/
Writes run_dir/images/k.jpg, run_dir/labels/k.json in the label format of data/labels (boxes in pixels,
[x1, y1, x2, y2, class, 1.0, "synthetic_simulation"], `ignore` = partly visible labelled pieces as [x1,y1,x2,y2] regions, `ignore_info` = parallel list with class and
reason, e.g. {"cls": 1, "name": "eyrie_warrior", "reason": "visible 22 %", "visible": 0.22, "side": 14, "pixels": 96}),
and run_dir/stats.json.
A box is the tight box of the VISIBLE pixels of an instance; instances with < MIN_VISIBLE (20 %) visible (vs the projected
convex hull of the mesh, so slightly conservative for concave meeples) or a box side < 6 px are not boxed.
"""
import glob, json, os, random, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ml.classes import NAMES, LABELLED  # noqa: E402

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data'))
# a labelled piece gets NO box if visible < MIN_VISIBLE (more than 80 % hidden, user decision 2026-11-09; was 0.30)
# or its box side < MIN_SIDE px; it becomes an ignore region instead. CLI: --min-visible 0.2
MIN_VISIBLE, MIN_SIDE = 0.20, 6


def boxes_for(raw, meta):
    """-> boxes, ignore regions [x1,y1,x2,y2], ignore_info (parallel to ignore: class + reason), skipped classes"""
    m = cv2.imread(raw, cv2.IMREAD_UNCHANGED)[:, :, 2].astype(np.float64)
    ids = np.rint(m * 1000 / 65535).astype(np.int32)
    H, W = ids.shape
    boxes, ignore, info, skipped = [], [], [], []
    for it in meta['instances']:
        ys, xs = np.nonzero(ids == it['id'])
        if len(xs) == 0:
            continue
        hull = np.array(it['hull'], np.float32)
        amodal = cv2.contourArea(hull) if len(hull) >= 3 else 0
        vis = min(1.0, len(xs) / amodal) if amodal > 0 else 0
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        b = [float(x1), float(y1), float(x2), float(y2)]
        side = int(min(x2 - x1, y2 - y1))
        if it['behind'] or vis < MIN_VISIBLE or side < MIN_SIDE:
            edge = len(hull) and (hull[:, 0].min() < 0 or hull[:, 1].min() < 0 or hull[:, 0].max() > W or hull[:, 1].max() > H)
            why = []
            if vis < MIN_VISIBLE:
                why.append(f'visible {round(100 * vis)} %' + (' (cut by frame edge)' if edge else ''))
            if side < MIN_SIDE:
                why.append(f'{side} px')
            if it['behind']:
                why.append('behind camera')
            if len(xs) >= 6:
                ignore.append(b)
                info.append(dict(cls=it['cls'], name=NAMES[it['cls']], reason=', '.join(why), visible=round(vis, 3),
                                 side=side, pixels=int(len(xs))))
            skipped.append(it['cls'])
            continue
        boxes.append(b + [it['cls'], 1.0, 'synthetic_simulation'])
    return boxes, ignore, info, skipped


def auto_exposure(im, r, sat=(1.0, 1.1)):
    """phone-like auto exposure / tone curve on LUMA only (v7.4): mean luma -> 0.43-0.57, RMS contrast of luma ->
    0.19-0.27 before blur/noise (the range of our real frames, data/datasets/v6_2026-11-09, is 0.16-0.25), soft highlight
    shoulder instead of clipping; chroma kept, times a slight saturation factor (x1.0-1.1).
    History: v7.1 contrast 0.17-0.25 on RGB, sat x1.0-1.25; v7.2 contrast 0.19-0.27; v7.3 sat x1.0-1.1 (RGB stretch still
    raised saturation to median 0.32 vs real 0.25) -> v7.4 stretches luma only."""
    im = im.astype(np.float32) / 255
    w = np.array([0.114, 0.587, 0.299], np.float32)  # BGR luma
    y = im @ w
    m, c = float(y.mean()), float(y.std()) + 1e-6
    k = float(np.clip(r.uniform(0.19, 0.27) / c, 0.9, 2.0))
    y2 = (y - m) * k + r.uniform(0.43, 0.57)
    sh = 0.85  # shoulder: luma above 0.85 is compressed smoothly towards 1
    hi = y2 > sh
    y2[hi] = sh + (1 - sh) * np.tanh((y2[hi] - sh) / (1 - sh))
    im = np.clip(y2[..., None] + (im - y[..., None]) * r.uniform(*sat), 0, 1)
    return im * 255


def degrade(im, r, auto_exp=False):
    im = auto_exposure(im, r) if auto_exp else im.astype(np.float32)
    # colour cast / gain, gamma
    im *= np.array([r.uniform(0.95, 1.05) for _ in range(3)], np.float32) * r.uniform(0.85, 1.1)
    im = 255 * (np.clip(im, 0, 255) / 255) ** r.uniform(0.85, 1.15)
    # blur: defocus or slight motion
    if r.random() < 0.5:
        s = r.uniform(0.3, 1.3)
        im = cv2.GaussianBlur(im, (0, 0), s)
    if r.random() < 0.15:
        k = r.randint(3, 7)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), r.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, M, (k, k))
        im = cv2.filter2D(im, -1, ker / max(ker.sum(), 1e-6))
    # sensor noise (luma + a bit of chroma)
    sig = r.uniform(0, 6)
    if sig > 0.5:
        n = np.random.default_rng(r.randrange(1 << 30)).normal(0, sig, im.shape[:2])[..., None]
        im = im + n + np.random.default_rng(r.randrange(1 << 30)).normal(0, sig * 0.3, im.shape)
    # vignette
    if r.random() < 0.4:
        H, W = im.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        d = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        im *= (1 - r.uniform(0.1, 0.35) * d / 2)[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)


def main(raw_dir, run_dir, version='v1', write_stats=True, auto_exp=False):
    os.makedirs(run_dir + '/images', exist_ok=True)
    os.makedirs(run_dir + '/labels', exist_ok=True)
    rel = os.path.relpath(os.path.abspath(run_dir), DATA)
    stats = dict(min_visible=MIN_VISIBLE, min_side=MIN_SIDE, frames=0, boxes={NAMES[c]: 0 for c in LABELLED}, skipped={NAMES[c]: 0 for c in LABELLED}, ignore=0)
    for mj in sorted(glob.glob(raw_dir + '/[0-9]*.json')):
        k = os.path.basename(mj)[:-5]
        meta = json.load(open(mj))
        boxes, ignore, info, skipped = boxes_for(f'{raw_dir}/{k}_id.png', meta)
        r = random.Random(hash((meta['seed'], meta['k'])) & 0xffffffff)
        im = degrade(cv2.imread(f'{raw_dir}/{k}.png'), r, auto_exp)
        name = f'{k}.jpg'
        cv2.imwrite(f'{run_dir}/images/{name}', im, [cv2.IMWRITE_JPEG_QUALITY, r.randint(60, 95)])
        lab = dict(image=f'{rel}/images/{name}', W=meta['W'], H=meta['H'], boxes=boxes, ignore=ignore,
                   ignore_info=info, source=f'synthetic_simulation {version}')
        for key in ('description', 'scene', 'intersections'):  # v7: one-line description + scene parameters
            if key in meta:
                lab[key] = meta[key]
        json.dump(lab, open(f'{run_dir}/labels/{k}.json', 'w'), ensure_ascii=False)
        stats['frames'] += 1
        for b in boxes:
            stats['boxes'][NAMES[b[4]]] += 1
        for c in skipped:
            stats['skipped'][NAMES[c]] += 1
        stats['ignore'] += len(ignore)
    stats['boxes_total'] = sum(stats['boxes'].values())
    if write_stats:
        json.dump(stats, open(f'{run_dir}/stats.json', 'w'), indent=1)
        print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    args = sys.argv[1:]
    opt = {}
    for k in ('--version', '--min-visible'):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    if '--min-visible' in opt:
        MIN_VISIBLE = float(opt['--min-visible'])
    a = [x for x in args if not x.startswith('--')]
    main(a[0], a[1], opt.get('--version', 'v1'))
