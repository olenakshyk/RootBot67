"""Build the catalogue data/sources/youtube_root/catalog.json from search + probe + manual review decisions.

Usage (from the repository root):
    python3 -m ml.youtube.catalog --pages     # review pages probe_pages/page_NN.jpg (probe frames of 8 videos each)
    python3 -m ml.youtube.catalog             # write catalog.json

Inputs: candidates_raw.json (search.py), probe/<id>.json (probe.py) and review.json — the manual decisions after
looking at the probe frames: {id: {"decision": "keep"|"reject", "why": str, "camera": str, "factions": str,
"priority": int}}. Without a manual decision a candidate is rejected by the automatic rules below
(title filter, < 15 min, < 720p, no probe frame with >= 6 detections).
"""
import argparse, json
from pathlib import Path
from ml.youtube.common import SRC


STATE = ('mined', 'frames_kept', 'detections', 'video_deleted_after_mining', 'mined_at', 'download_failed', 'mine_failed')


def auto(c, p):
    if c['pre'] == 'reject':
        return 'reject', c['pre_why']
    if p is None:
        return 'reject', 'not probed'
    if p.get('error') and not p.get('samples'):
        return 'reject', 'probe failed: ' + p['error'][:120]
    if (p.get('max_height') or 0) < 720:
        return 'reject', f'resolution {p.get("max_height")}p < 720p'
    if p.get('n_good', 0) == 0:
        return 'reject', f'no probe frame with >= 6 detections (max {p.get("n_max")})'
    return 'review', 'detector finds pieces; needs a look'


def pages():
    import cv2, numpy as np
    cand = json.loads((SRC / 'candidates_raw.json').read_text())
    rv = SRC / 'review.json'; review = json.loads(rv.read_text()) if rv.exists() else {}
    out = SRC / 'probe_pages'; out.mkdir(exist_ok=True)
    for f in out.glob('page_*.jpg'): f.unlink()
    rows, ids = [], []
    for vid, c in cand.items():
        pj = SRC / 'probe' / f'{vid}.json'
        p = json.loads(pj.read_text()) if pj.exists() else None
        if auto(c, p)[0] != 'review' or vid in review: continue  # only videos not yet reviewed
        img = cv2.imread(str(SRC / 'probe' / f'{vid}.jpg'))
        if img is None: continue
        img = cv2.resize(img[:360] if img.shape[0] > 360 else img, (1920, 360))  # first row = 3 frames
        bar = np.full((40, 1920, 3), 255, np.uint8)
        cv2.putText(bar, f'{vid} | {p["channel"]} | {p["duration"] // 60} min | {p["max_height"]}p | {p["title"]}'[:150],
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        rows.append(np.vstack([bar, img])); ids.append(vid)
    for k in range(0, len(rows), 8):
        cv2.imwrite(str(out / f'page_{k // 8:02d}.jpg'), np.vstack(rows[k:k + 8]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    (out / 'pages.json').write_text(json.dumps({f'page_{k // 8:02d}': ids[k:k + 8] for k in range(0, len(ids), 8)}, indent=1))
    print(len(rows), 'videos to review on', (len(rows) + 7) // 8, 'pages in', out)


def build():
    cand = json.loads((SRC / 'candidates_raw.json').read_text())
    rv = SRC / 'review.json'; review = json.loads(rv.read_text()) if rv.exists() else {}
    cat = []
    for vid, c in cand.items():
        pj = SRC / 'probe' / f'{vid}.json'
        p = json.loads(pj.read_text()) if pj.exists() else None
        dec, why = auto(c, p)
        r = review.get(vid, {})
        if dec == 'review' or (r and dec != 'reject'):
            dec, why = r.get('decision', 'reject'), r.get('why', 'not reviewed')
        cat.append(dict(id=vid, url=c['url'], title=(p or {}).get('title') or c['title'],
                        channel=(p or {}).get('channel') or c['channel'], duration=(p or {}).get('duration') or c['duration'],
                        resolution=f'{p["max_height"]}p' if p and p.get('max_height') else None,
                        upload_date=(p or {}).get('upload_date'), license=(p or {}).get('license'),
                        decision=dec, why=why, camera=r.get('camera'), factions=r.get('factions'),
                        priority=r.get('priority'), download=r.get('download', False),
                        probe=dict(frames=len(p['samples']), with_6plus=p['n_good'], max_det=p['n_max']) if p and 'samples' in p else None,
                        found_by=c['queries']))
    # keep the processing state written by stream.py
    prev = {c['id']: c for c in json.loads((SRC / 'catalog.json').read_text())} if (SRC / 'catalog.json').exists() else {}
    for x in cat:
        for k in STATE:
            if k in prev.get(x['id'], {}): x[k] = prev[x['id']][k]
    cat.sort(key=lambda x: (x['decision'] != 'keep', x['priority'] or 99, x['id']))
    (SRC / 'catalog.json').write_text(json.dumps(cat, indent=1, ensure_ascii=False))
    from collections import Counter
    print(Counter(x['decision'] for x in cat))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pages', action='store_true'); a = ap.parse_args()
    pages() if a.pages else build()
