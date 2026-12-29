"""Exposure / contrast statistics of synthetic frames vs real frames (to catch washed-out renders).

Usage: python ml/synthetic/measure_exposure.py <synthetic images dir> [real glob ...] [--out stats.json]
Per image (downscaled to 480 px wide): clipped = share of pixels with luma >= 250, rms = std of luma / 255,
mean = mean luma / 255, sat = mean HSV saturation / 255. "Washed out" = clipped > 2 % or rms below the real 10th
percentile (low contrast). Real default: data/datasets/v6_2026-11-09/*/images/*.jpg.
"""
import glob, json, os, sys
import cv2, numpy as np


def stats(p):
    im = cv2.imread(p)
    if im is None:
        return None
    im = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    return dict(clipped=float((y >= 250).mean()), rms=float(y.std() / 255), mean=float(y.mean() / 255), sat=float(s.mean() / 255))


def summary(rows):
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return {k: dict(p10=round(float(np.percentile(v, 10)), 3), p50=round(float(np.percentile(v, 50)), 3),
                    p90=round(float(np.percentile(v, 90)), 3)) for k, v in a.items()}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    if out:
        args.remove(out)
    syn = sorted(glob.glob(os.path.join(args[0], '*.jpg')))
    real = sorted(sum([glob.glob(g) for g in (args[1:] or ['data/datasets/v6_2026-11-09/*/images/*.jpg'])], []))
    R = [s for s in map(stats, real) if s]
    S = [(os.path.basename(p), s) for p, s in zip(syn, map(stats, syn)) if s]
    rms10 = np.percentile([r['rms'] for r in R], 10)
    washed = [n for n, s in S if s['clipped'] > 0.02 or s['rms'] < rms10]
    res = dict(real=dict(n=len(R), **summary(R), clipped_gt_2pct=round(float(np.mean([r['clipped'] > 0.02 for r in R])), 3)),
               synthetic=dict(n=len(S), **summary([s for _, s in S]),
                              clipped_gt_2pct=round(float(np.mean([s['clipped'] > 0.02 for _, s in S])), 3),
                              low_contrast=round(float(np.mean([s['rms'] < rms10 for _, s in S])), 3),
                              washed_out=round(len(washed) / max(1, len(S)), 3)),
               real_rms_p10=round(float(rms10), 3), washed_examples=washed[:40])
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
