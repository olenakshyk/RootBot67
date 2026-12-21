"""Mine labelling frames from downloaded videos with the v25 detector.

Usage (from the repository root, after `source ml/env.sh`):
    python3 -m ml.youtube.mine [--ids ID ...] [--step 2] [--cap 150] [--min-det 6] [--redo]
    python3 -m ml.youtube.mine --summary          # only rebuild summary.json + README table

Per video data/sources/youtube_root/<id>/<id>.{mp4,webm}:
  1. keyframes only (ffmpeg -skip_frame nokey, fast; times from showinfo of the same decode), at least --step s apart;
  2. frames almost identical to the previous examined one (mean abs diff of a 128x72 grey thumbnail < 1.5) skipped;
  3. detector v25 (full frame + 2x2 tiles, frame scaled to <= 2048 px), boxes conf >= 0.5 of LABELLED classes;
  4. keep frames with >= --min-det boxes whose median short side is >= 12 px at 1080p (rejects wide shots of a table
     where the pieces are a few pixels big);
  5. near-duplicates dropped: a frame is kept only if >= 8 s after the previous kept one and it differs from it
     (thumbnail diff >= 4, or the per-class counts changed by >= 3 boxes);
  6. if more than --cap remain: the video is cut into --cap equal time bins, the frame with most boxes per bin wins.
Writes data/work/youtube_frames/<id>/{frames/<id>_t<sec>.jpg, prelabels/<id>_t<sec>.json, sheet.jpg, stats.json}
and data/work/youtube_frames/summary.json.
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import cv2
from ml.classes import NAMES, LABELLED
from ml.youtube.common import SRC, WORK, TAG, detector, detect, draw


def keyframes(video, W, H):
    """yield (time_s, bgr frame) for every keyframe, in order. The time comes from ffmpeg's showinfo filter on the
    same decode (one line per emitted frame), so it is aligned with the frame by construction. (A separate ffprobe
    list was used before: it has blank lines for some files, which shifted the times and broke frame/label pairs.)"""
    import re, threading, queue
    p = subprocess.Popen(['ffmpeg', '-v', 'info', '-nostats', '-skip_frame', 'nokey', '-i', str(video), '-map', '0:v:0',
                          '-vsync', '0', '-vf', 'showinfo', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    q = queue.Queue()

    def reader():
        rx = re.compile(rb'Parsed_showinfo.*?\bn:\s*(\d+).*?pts_time:\s*([-0-9.]+)')
        for line in p.stderr:
            m = rx.search(line)
            if m: q.put((int(m.group(1)), float(m.group(2))))
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    n = W * H * 3; k = 0
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n: break
        item = q.get()
        if item is None: break
        assert item[0] == k, f'showinfo frame {item[0]} != decoded frame {k}'
        k += 1
        yield item[1], np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.kill(); p.wait()


def thumb(img):
    return cv2.GaussianBlur(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (128, 72), interpolation=cv2.INTER_AREA),
                            (3, 3), 0).astype(np.float32)


def counts(p):
    return np.array([(p[:, 5] == c).sum() for c in LABELLED])


def mine(det, vid, a):
    vdir = SRC / vid
    vids = [f for f in vdir.iterdir() if f.suffix in ('.mp4', '.webm', '.mkv') and f.stem == vid]
    if not vids:
        print(vid, 'no video'); return None
    video = vids[0]; info = json.loads((vdir / f'{vid}.info.json').read_text())
    W, H = int(info['width']), int(info['height']); dur = info.get('duration') or 0
    out = WORK / vid; (out / 'frames').mkdir(parents=True, exist_ok=True); (out / 'prelabels').mkdir(exist_ok=True)
    kept, last_t, last_th, examined, passed = [], -1e9, None, 0, 0
    min_side = 12 * H / 1080
    for t, img in keyframes(video, W, H):
        if t - last_t < a.step: continue
        th = thumb(img)
        if last_th is not None and np.abs(th - last_th).mean() < 1.5:
            last_t = t; continue
        last_t, last_th = t, th; examined += 1
        p = detect(det, img)
        if len(p) < a.min_det: continue
        short = np.minimum(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        if np.median(short) < min_side: continue
        passed += 1
        c = dict(t=t, p=p, th=th, n=len(p), cnt=counts(p))
        if kept:  # near-duplicate of the previous kept frame (online, so only kept frames hold a jpg in memory)
            k = kept[-1]
            if c['t'] - k['t'] < 8: continue
            if np.abs(c['th'] - k['th']).mean() < 4 and np.abs(c['cnt'] - k['cnt']).sum() < 3: continue
        c['jpg'] = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        kept.append(c)
        if examined % 200 == 0:
            print(f'  {vid} t={t:.0f}/{dur}s examined {examined} passed {passed}', flush=True)
    if len(kept) > a.cap:
        bins = np.linspace(0, max(dur, kept[-1]['t'] + 1), a.cap + 1); sel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            inb = [c for c in kept if lo <= c['t'] < hi]
            if inb: sel.append(max(inb, key=lambda c: c['n']))
        kept = sel
    # write the chosen frames (the jpg encoded in the same pass as the detection: frame and labels always match)
    per_cls = {}
    for f in list((out / 'frames').glob('*.jpg')) + list((out / 'prelabels').glob('*.json')):
        f.unlink()
    written = []
    for c in kept:
        t = c['t']; stem = f'{vid}_t{int(round(t)):05d}'
        assert not (out / 'frames' / f'{stem}.jpg').exists(), stem
        (out / 'frames' / f'{stem}.jpg').write_bytes(c['jpg'])
        boxes = [[*[round(float(v), 1) for v in b[:4]], int(b[5]), round(float(b[4]), 3), TAG] for b in c['p']]
        (out / 'prelabels' / f'{stem}.json').write_text(json.dumps(dict(
            image=f'work/youtube_frames/{vid}/frames/{stem}.jpg', W=W, H=H, boxes=boxes,
            source='online model v25 (prelabel, not checked)', video=vid, t=round(t, 2))))
        for b in boxes: per_cls[NAMES[b[4]]] = per_cls.get(NAMES[b[4]], 0) + 1
        written.append((t, c['jpg'], c['p']))
    # contact sheet: 12 frames spread over the game
    if written:
        idx = np.unique(np.linspace(0, len(written) - 1, min(12, len(written))).astype(int)); tiles = []
        for i in idx:
            t, jpg, p = written[i]; img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            im = draw(img, p, scale=W / 1280); im = cv2.resize(im, (800, int(800 * H / W)), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f'{vid} t={int(t)}s n={len(p)}', (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            tiles.append(im)
        while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / 'sheet.jpg'), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    cat = {c['id']: c for c in json.loads((SRC / 'catalog.json').read_text())}.get(vid, {})
    stats = dict(id=vid, title=info.get('title'), channel=info.get('channel'), url=info.get('webpage_url'),
                 resolution=f'{W}x{H}', duration=dur, frames_examined=examined, frames_passed=passed,
                 frames_kept=len(written), detections=sum(per_cls.values()),
                 detections_per_class=dict(sorted(per_cls.items(), key=lambda kv: -kv[1])),
                 camera=cat.get('camera', ''), factions=cat.get('factions', ''),
                 params=dict(step=a.step, cap=a.cap, min_det=a.min_det, conf=0.5, weights='runs/online/v25/weights/last.pt'))
    (out / 'stats.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f'{vid}: examined {examined}, passed {passed}, kept {len(written)}, boxes {stats["detections"]}', flush=True)
    return stats


def summary():
    rows = [json.loads(f.read_text()) for f in sorted(WORK.glob('*/stats.json'))]
    tot = {}
    for r in rows:
        for k, v in r['detections_per_class'].items(): tot[k] = tot.get(k, 0) + v
    s = dict(videos=len(rows), frames=sum(r['frames_kept'] for r in rows), detections=sum(tot.values()),
             detections_per_class=dict(sorted(tot.items(), key=lambda kv: -kv[1])),
             per_video=[{k: r[k] for k in ('id', 'title', 'channel', 'resolution', 'camera', 'factions', 'frames_kept',
                                           'detections', 'detections_per_class')} for r in rows])
    (WORK / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps({k: s[k] for k in ('videos', 'frames', 'detections', 'detections_per_class')}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--step', type=float, default=2.0)
    ap.add_argument('--cap', type=int, default=150)
    ap.add_argument('--min-det', type=int, default=6)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if not a.summary:
        ids = a.ids or sorted(p.name for p in SRC.iterdir() if p.is_dir() and p.name != 'probe')
        det = None
        for vid in ids:
            if (WORK / vid / 'stats.json').exists() and not a.redo:
                print(vid, 'already mined'); continue
            det = det or detector()
            mine(det, vid, a)
    summary()


if __name__ == '__main__':
    main()
