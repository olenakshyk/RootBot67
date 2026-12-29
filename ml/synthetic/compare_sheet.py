"""assets_vs_real.jpg: per labelled class, the mod model close-ups (render_blender.py SHOWCASE=1) next to real crops.

Usage: SHOWCASE=1 blender -b --factory-startup --python ml/synthetic/render_blender.py -- <assets> <showcase_dir> 0 0 0 <die_atlas>
       python ml/synthetic/compare_sheet.py <showcase_dir> <out.jpg> [n_real=8]
"""
import glob, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ml.classes import NAMES, LABELLED  # noqa: E402
from ml.synthetic.real_crops import collect, crop  # noqa: E402

S = 112


def main(show, out, n=8):
    real = collect(n, seed=1)
    rows = []
    for c in LABELLED:
        fs = sorted(glob.glob(f'{show}/show_{NAMES[c]}_*.png'))[:4]
        syn = [cv2.resize(cv2.imread(f), (S, S), interpolation=cv2.INTER_AREA) for f in fs]
        syn += [np.full((S, S, 3), 255, np.uint8)] * (4 - len(syn))
        rl = [crop(i, b, S) for i, b in real[c]] + [np.full((S, S, 3), 255, np.uint8)] * (n - len(real[c]))
        lab = np.full((S, 160, 3), 255, np.uint8)
        cv2.putText(lab, f'{c} {NAMES[c]}', (3, S // 2), 0, 0.42, (0, 0, 0), 1)
        sep = np.full((S, 10, 3), (0, 0, 200), np.uint8)
        rows.append(np.hstack([lab] + syn + [sep] + rl))
    head = np.full((26, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, 'Tabletop Simulator mod model (rendered: top / oblique, variants)', (165, 18), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(head, 'real crops (data/labels/human)', (165 + 4 * S + 14, 18), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(out, np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
