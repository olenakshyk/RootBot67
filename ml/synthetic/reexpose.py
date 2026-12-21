"""Apply the auto-exposure of post.py (current settings, v7.4: luma-only contrast) to already written v7 frames that were rendered without it.

Usage: python ml/synthetic/reexpose.py <stream dir> <originals dir> [--source "synthetic_simulation v7"]
Only frames whose label "source" equals --source are touched (default: the first, non-normalised v7 frames); the
original JPEG is moved to <originals dir>/images/, the normalised one is written back at JPEG quality 95, the label's
"source" becomes "synthetic_simulation v7-autoexposure-post". Boxes do not change (tone only). Safe to re-run.
"""
import glob, json, os, random, shutil, sys
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ml.synthetic.post import auto_exposure  # noqa: E402

NEW = 'synthetic_simulation v7-autoexposure-post'


def main(stream, orig, source):
    os.makedirs(f'{orig}/images', exist_ok=True)
    n = 0
    for lp in sorted(glob.glob(f'{stream}/labels/*.json')):
        d = json.load(open(lp))
        if d.get('source') != source:
            continue
        k = os.path.basename(lp)[:-5]
        img = f'{stream}/images/{k}.jpg'
        keep = f'{orig}/images/{k}.jpg'
        if not os.path.exists(keep):
            shutil.copy2(img, keep)
        im = auto_exposure(cv2.imread(keep), random.Random(int(k) * 7919 + 1)).round().astype('uint8')
        tmp = img + '.tmp.jpg'
        cv2.imwrite(tmp, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(tmp, img)
        d['source'] = NEW
        tmpl = lp + '.tmp'
        json.dump(d, open(tmpl, 'w'), ensure_ascii=False)
        os.replace(tmpl, lp)
        n += 1
    print(n, 'frames re-exposed')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    src = sys.argv[sys.argv.index('--source') + 1] if '--source' in sys.argv else 'synthetic_simulation v7'
    if '--source' in sys.argv:
        a.remove(src)
    main(a[0], a[1], src)
