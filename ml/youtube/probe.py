"""Probe candidate videos before downloading: metadata + a few single frames run through the detector.

Usage (from the repository root, after `source ml/env.sh`):
    python3 -m ml.youtube.probe [--ids ID ...] [--frames 5] [--workers 4]

For every candidate with pre in (probe, root?) in data/sources/youtube_root/candidates_raw.json:
  - full metadata (yt-dlp -j): max height, licence, upload date, channel;
  - `--frames` 2-second clips at evenly spaced times (10..90 %) via yt-dlp --download-sections (<=1080p, video only,
    a few MB per video; plain ffmpeg on the stream URL gets 403), the middle frame of each;
  - detector v25 (full frame + 2x2 tiles), detections with conf >= 0.5 of LABELLED classes.
Writes data/sources/youtube_root/probe/<id>.json (+ <id>.jpg: the frames with boxes, for eyeballing).
"""
import argparse, json, subprocess, concurrent.futures as cf
from pathlib import Path
import numpy as np
from ml.youtube.common import YTDLP, YT_ARGS, SRC, detector, detect, draw


def clip_frame(path):
    """a frame from the middle of a short clip (read sequentially: seeking in 2-s stream-copied clips is unreliable)"""
    import cv2
    cap = cv2.VideoCapture(str(path)); frames = []
    while True:
        ok, img = cap.read()
        if not ok: break
        frames.append(img)
        if len(frames) > 200: break
    cap.release()
    return frames[len(frames) // 2] if frames else None


def fetch(vid, dur, n):
    """metadata once (yt-dlp -j), then n 2-second clips (<=1080p, video only), each its own yt-dlp call reusing the
    info json, with ffmpeg network timeouts (a stalled section otherwise hangs for minutes) -> (vid, info, frames, err)"""
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix=f'ytp_{vid}_'))
    try:
        r = subprocess.run([YTDLP, *YT_ARGS, '-j', '--skip-download', f'https://www.youtube.com/watch?v={vid}'],
                           capture_output=True, text=True, timeout=180)
        if r.returncode or not r.stdout.strip():
            return vid, None, [], (r.stderr.strip().splitlines() or ['yt-dlp failed'])[-1][:300]
        (tmp / 'info.json').write_text(r.stdout); d = json.loads(r.stdout)
        frames, errs = [], []
        for t in (np.linspace(0.1, 0.9, n) * (d.get('duration') or dur)).astype(int):
            cmd = [YTDLP, *YT_ARGS, '-q', '--load-info-json', str(tmp / 'info.json'),
                   '-f', 'bv*[height<=1080][protocol=https][vcodec^=avc1]/bv*[height<=1080][protocol=https][vcodec^=vp9]/bv*[height<=1080][protocol=https][ext=mp4]/bv*[height<=1080][protocol=https]/b[height<=1080][protocol=https]',
                   '--downloader-args', 'ffmpeg_i:-rw_timeout 20000000', '--download-sections', f'*{t}-{t + 2}',
                   '-o', str(tmp / f'{t}.%(ext)s')]
            try:
                rr = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                errs.append(f'{t}: timeout'); continue
            clip = [f for f in tmp.glob(f'{t}.*') if f.suffix in ('.mp4', '.webm', '.mkv')]
            if clip:
                frames.append((int(t), clip_frame(clip[0])))
            else:
                errs.append(f'{t}: ' + (rr.stderr.strip().splitlines() or ['no clip'])[-1][:150])
        return vid, d, frames, '; '.join(errs)
    except subprocess.TimeoutExpired:
        return vid, None, [], 'timeout'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--frames', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    cand = json.loads((SRC / 'candidates_raw.json').read_text())
    out = SRC / 'probe'; out.mkdir(parents=True, exist_ok=True)
    ids = a.ids or [k for k, c in cand.items() if c['pre'] in ('probe', 'root?')]
    ids = [i for i in ids if a.redo or not (out / f'{i}.json').exists()]
    print(len(ids), 'to probe', flush=True)
    det = detector()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, (vid, d, frames, err) in enumerate(ex.map(lambda v: fetch(v, cand[v]['duration'], a.frames), ids)):
            rec = dict(id=vid, error=err)
            if d:
                hs = [f.get('height') or 0 for f in d.get('formats', []) if f.get('vcodec') not in (None, 'none')]
                rec.update(title=d.get('title'), channel=d.get('channel'), duration=d.get('duration'),
                           upload_date=d.get('upload_date'), license=d.get('license'), max_height=max(hs, default=0),
                           probe_format=d.get('format_id'), probe_height=d.get('height'),
                           view_count=d.get('view_count'), description=(d.get('description') or '')[:500],
                           tags=d.get('tags'), categories=d.get('categories'))
            samples, tiles = [], []
            for t, img in frames:
                if img is None:
                    samples.append(dict(t=t, ok=False)); continue
                p = detect(det, img)
                cls = {int(c): int((p[:, 5] == c).sum()) for c in np.unique(p[:, 5])}
                samples.append(dict(t=t, ok=True, n=len(p), cls=cls, W=img.shape[1], H=img.shape[0]))
                im = draw(img, p, scale=img.shape[1] / 1280)
                im = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
                cv2.putText(im, f't={t}s n={len(p)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                tiles.append(im)
            rec['samples'] = samples
            ns = [s['n'] for s in samples if s.get('ok')]
            rec['n_good'] = sum(n >= 6 for n in ns); rec['n_max'] = max(ns, default=0)
            if tiles:
                h = max(t.shape[0] for t in tiles)
                tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
                while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
                rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
                cv2.imwrite(str(out / f'{vid}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
            (out / f'{vid}.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            print(f'[{k + 1}/{len(ids)}] {vid} h={rec.get("max_height")} good={rec["n_good"]}/{len(ns)} max={rec["n_max"]} '
                  f'{err} {(rec.get("title") or "")[:60]}', flush=True)


if __name__ == '__main__':
    main()
