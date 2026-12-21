"""Streaming driver: for every kept video of the catalogue download -> mine frames -> delete the video file.

Usage (from the repository root, after `source ml/env.sh`):
    nohup python3 -m ml.youtube.stream > data/work/youtube_frames/stream.log 2>&1 &
    touch data/work/youtube_frames/STOP      # stop cleanly after the current video (delete STOP before restarting)

Resumable: a video is done when its mined output is on disk (stats.json + a frame and a prelabel per kept frame,
`mined_ok`); then (its file, if still on disk, is
deleted). Kept forever: <id>.info.json, source.md, the mined frames/prelabels/sheet/stats — enough to re-download and
re-mine any video. The catalogue entry gets mined / frames_kept / detections / video_deleted_after_mining.

Order: videos already on disk first (frees space), then overhead cameras, then the rest, each by priority 1..3.
The next video is downloaded in a background thread while the current one is mined; no prefetch while
data/sources/youtube_root is above --max-gb (the ceiling is never exceeded by more than one video).
After every video writes data/work/youtube_frames/progress.json (done / total, frames, detections per class,
GB on disk, minutes per video, ETA, PID).
"""
import argparse, datetime, json, os, time, concurrent.futures as cf
from pathlib import Path
from ml.youtube.common import SRC, WORK
from ml.youtube.download import download_one, video_file, size_gb

PROGRESS = WORK / 'progress.json'
STOP = WORK / 'STOP'


def mined_ok(vid):
    """done = the mined output is really on disk: stats.json + one frame jpg and one prelabel json per kept frame"""
    st = WORK / vid / 'stats.json'
    if not st.exists():
        return False
    try:
        n = json.loads(st.read_text())['frames_kept']
    except (ValueError, KeyError):
        return False
    frames = {f.stem for f in (WORK / vid / 'frames').glob('*.jpg') if f.stat().st_size > 0}
    labels = {f.stem for f in (WORK / vid / 'prelabels').glob('*.json')}
    return len(frames) == n and frames == labels


def is_overhead(c):
    cam = (c.get('camera') or '').lower()
    return 'overhead' in cam and not cam.startswith(('mostly front', 'front', 'low', 'oblique', 'high oblique'))


def order(cat):
    keep = [c for c in cat if c['decision'] == 'keep']
    return sorted(keep, key=lambda c: (video_file(c['id']) is None, not is_overhead(c), c.get('priority') or 9, c['id']))


def disk_gb():
    return sum(size_gb(p) for p in SRC.iterdir() if p.is_dir())


def update_catalog(vid, **kw):
    path = SRC / 'catalog.json'; cat = json.loads(path.read_text())
    for c in cat:
        if c['id'] == vid: c.update(kw)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(cat, indent=1, ensure_ascii=False)); tmp.replace(path)


def write_progress(total, ids, times, current, started, failed, state):
    stats = [json.loads((WORK / v / 'stats.json').read_text()) for v in ids if mined_ok(v)]
    per = {}
    for s in stats:
        for k, n in s['detections_per_class'].items(): per[k] = per.get(k, 0) + n
    done = len(stats); mpv = sum(times) / len(times) / 60 if times else None
    left = total - done - len(failed)
    p = dict(state=state, pid=os.getpid(), started=started, updated=datetime.datetime.now().isoformat(timespec='seconds'),
             videos_done=done, videos_total=total, videos_failed=failed, current=current,
             frames=sum(s['frames_kept'] for s in stats), detections=sum(per.values()),
             detections_per_class=dict(sorted(per.items(), key=lambda kv: -kv[1])),
             gb_on_disk_sources=round(disk_gb(), 2), minutes_per_video=round(mpv, 1) if mpv else None,
             videos_this_run=len(times),
             eta=(datetime.datetime.now() + datetime.timedelta(minutes=mpv * left)).isoformat(timespec='minutes') if mpv else None,
             eta_hours=round(mpv * left / 60, 1) if mpv else None)
    tmp = PROGRESS.with_suffix('.tmp'); tmp.write_text(json.dumps(p, indent=1, ensure_ascii=False)); tmp.replace(PROGRESS)


def main():
    from ml.youtube.mine import mine, summary
    from ml.youtube.common import detector
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-gb', type=float, default=55)
    ap.add_argument('--step', type=float, default=2.0)
    ap.add_argument('--cap', type=int, default=150)
    ap.add_argument('--min-det', type=int, default=6)
    a = ap.parse_args()
    if STOP.exists():
        raise SystemExit(f'{STOP} exists: delete it to start')
    WORK.mkdir(parents=True, exist_ok=True)
    cat = json.loads((SRC / 'catalog.json').read_text())
    queue = order(cat); ids = [c['id'] for c in queue]; total = len(queue)
    started = datetime.datetime.now().isoformat(timespec='seconds')
    failed = [c['id'] for c in queue if c.get('download_failed')]
    todo = [c for c in queue if not mined_ok(c['id']) and c['id'] not in failed]
    # already mined: just make sure the video file is gone
    for c in queue:
        if mined_ok(c['id']):
            f = video_file(c['id'])
            if f: f.unlink()
            s = json.loads((WORK / c['id'] / 'stats.json').read_text())
            update_catalog(c['id'], mined=True, frames_kept=s['frames_kept'], detections=s['detections'],
                           video_deleted_after_mining=True)
    print(f'{total} kept, {total - len(todo) - len(failed)} done, {len(failed)} failed, {len(todo)} to do', flush=True)
    write_progress(total, ids, [], None, started, failed, 'running')
    det = None; times = []
    ex = cf.ThreadPoolExecutor(1); fut = {}

    def prefetch(k):
        if k < len(todo) and todo[k]['id'] not in fut and disk_gb() < a.max_gb:
            fut[todo[k]['id']] = ex.submit(download_one, todo[k])

    for k, c in enumerate(todo):
        if STOP.exists():
            print('STOP file found: stopping', flush=True); break
        vid = c['id']; t0 = time.time()
        write_progress(total, ids, times, vid, started, failed, 'running')
        if vid not in fut:
            while disk_gb() >= a.max_gb + 5:  # cannot happen with one prefetch, but never overshoot
                time.sleep(30)
            fut[vid] = ex.submit(download_one, c)
        path = fut.pop(vid).result()
        prefetch(k + 1)
        if path is None:
            failed.append(vid); update_catalog(vid, download_failed=True); continue
        det = det or detector()
        stats = mine(det, vid, a)
        if stats is None or not mined_ok(vid):
            failed.append(vid); update_catalog(vid, mine_failed=True); continue
        path.unlink()  # only the video file; mined frames are never deleted
        update_catalog(vid, mined=True, frames_kept=stats['frames_kept'], detections=stats['detections'],
                       video_deleted_after_mining=True, mined_at=datetime.datetime.now().isoformat(timespec='seconds'))
        times.append(time.time() - t0)
        print(f'[{k + 1}/{len(todo)}] {vid}: {stats["frames_kept"]} frames, {(time.time() - t0) / 60:.1f} min, '
              f'{disk_gb():.1f} GB on disk', flush=True)
        write_progress(total, ids, times, None, started, failed, 'running')
    ex.shutdown(wait=True)  # a prefetched video stays on disk and is mined first next time
    summary()
    write_progress(total, ids, times, None, started, failed, 'stopped' if STOP.exists() else 'finished')
    print('stream finished', flush=True)


if __name__ == '__main__':
    main()
