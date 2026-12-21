"""Shared bits of ml/youtube: yt-dlp binary, paths, detector loading, drawing. Not a script."""
import os
from pathlib import Path

# the system yt-dlp (2022) can no longer extract YouTube; a current standalone binary lives in the user's home
YTDLP = os.environ.get('YTDLP', str(Path.home() / '.local/ytdlp/yt-dlp'))
YT_ARGS = ['--js-runtimes', 'node', '--no-warnings']
SRC = Path('data/sources/youtube_root')
WORK = Path('data/work/youtube_frames')
WEIGHTS = 'runs/online/v25/weights/last.pt'
TAG = 'youtube_v25'


def detector():
    from ml.dataset.detector import Detector
    return Detector([WEIGHTS], tiles=True)


def detect(det, img, conf=0.5):
    """frame (any size) -> rows [x1,y1,x2,y2,conf,cls] in full-res pixels, conf >= conf, LABELLED classes only"""
    import cv2, numpy as np
    from ml.classes import LABELLED
    H, W = img.shape[:2]; s = min(1.0, 2048 / max(H, W))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    p = det(small); p[:, :4] /= s
    return p[(p[:, 4] >= conf) & np.isin(p[:, 5], LABELLED)]


COLORS = {0: (0, 140, 255), 1: (255, 120, 0), 2: (60, 200, 60), 3: (120, 120, 120), 5: (255, 60, 0),
          6: (0, 160, 0), 7: (120, 255, 120), 12: (0, 200, 255), 13: (255, 200, 0), 14: (0, 255, 0),
          15: (200, 200, 200), 16: (255, 0, 255)}


def draw(img, p, scale=1.0):
    import cv2
    from ml.classes import NAMES
    im = img.copy()
    for x1, y1, x2, y2, c, k in p:
        col = COLORS.get(int(k), (255, 255, 255)); pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(im, pt1, pt2, col, max(1, int(2 * scale)))
        cv2.putText(im, f'{NAMES[int(k)]} {c:.2f}', (pt1[0], max(10, pt1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * scale, col, max(1, int(scale)), cv2.LINE_AA)
    return im
