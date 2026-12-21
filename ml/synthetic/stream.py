"""Resumable streaming generator of dataset v7 frames (SYNTHETIC_V7 scenes): renders chunk after chunk until STOP or --max.

Usage (repo root, after `source ml/env.sh`; run detached):
  nohup python ml/synthetic/stream.py [--out data/work/synthetic_simulation/v7_stream] [--max 10000] [--chunk 40] [--seed 7] \
        > data/work/synthetic_simulation/v7_stream/stream.log 2>&1 &
  touch data/work/synthetic_simulation/v7_stream/STOP      # stops cleanly after the current chunk
  --auto-exposure --version v7.1-autoexposure: phone-like tone normalisation in post.py (frames from 01077 on)

Per chunk: Blender renders frames k..k+chunk-1 into <out>/raw_chunk/, frames whose meshes intersect (exact BVH check in
render_blender.py) are rejected, the rest go through post.py into <out>/images, <out>/labels; raw_chunk is deleted.
<out>/progress.json is rewritten after every chunk: frames, boxes per class, rates, ETA, scene / view / light / faction /
decor counts, rejected frames, PID. Every --qa-every frames: <out>/qa/sheet_<n>.jpg (12 random recent frames) and
<out>/qa/stats_<n>.json. Restarting continues after the highest frame index already done (frame k = seed*100003+k RNG).
"""
import collections, datetime, glob, json, os, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from ml.classes import NAMES, LABELLED  # noqa: E402
import ml.synthetic.post as post  # noqa: E402

BLENDER = os.environ.get('BLENDER', 'blender')
ASSETS = f'{ROOT}/data/sources/tabletop_simulator_root/assets'
ATLAS = f'{ROOT}/data/work/synthetic_simulation/die_atlas.png'


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def scan(out):
    """recount everything from the label files (resume-safe)"""
    c = dict(frames=0, boxes={NAMES[i]: 0 for i in LABELLED}, unboxed={NAMES[i]: 0 for i in LABELLED},
             unboxed_reasons=collections.Counter(), scene_type=collections.Counter(), view=collections.Counter(),
             scale=collections.Counter(), light=collections.Counter(), factions=collections.Counter(),
             n_factions=collections.Counter(), decor=collections.Counter(), table=collections.Counter(),
             resolution=collections.Counter(), intersections_in_kept_frames=0)
    last = -1
    for f in sorted(glob.glob(f'{out}/labels/*.json')):
        d = json.load(open(f))
        last = max(last, int(os.path.basename(f)[:-5]))
        c['frames'] += 1
        for b in d['boxes']:
            c['boxes'][NAMES[b[4]]] += 1
        for i in d.get('ignore_info', []):
            c['unboxed'][i['name']] += 1
            c['unboxed_reasons']['cut by frame edge' if 'edge' in i['reason'] else
                                 ('small' if 'px' in i['reason'] else 'hidden')] += 1
        s = d.get('scene', {})
        c['scene_type'][s.get('type')] += 1
        v = s.get('view', {})
        c['view'][v.get('kind')] += 1
        c['scale'][v.get('scale')] += 1
        c['resolution']['x'.join(map(str, v.get('resolution', [])))] += 1
        c['light'][s.get('light', {}).get('preset')] += 1
        for fa in s.get('factions', []):
            c['factions'][fa] += 1
        c['n_factions'][len(s.get('factions', []))] += 1
        for de in set(s.get('decor', [])):
            c['decor'][de] += 1
        c['table'][s.get('table')] += 1
        c['intersections_in_kept_frames'] += len(d.get('intersections', []))
    return c, last


def write_progress(out, c, extra):
    p = dict(extra)
    p.update({k: (dict(v.most_common()) if isinstance(v, collections.Counter) else v) for k, v in c.items()})
    p['boxes_total'] = sum(c['boxes'].values())
    p['boxes_per_frame'] = round(p['boxes_total'] / max(1, c['frames']), 1)
    tmp = f'{out}/progress.json.tmp'
    json.dump(p, open(tmp, 'w'), indent=1, ensure_ascii=False)
    os.replace(tmp, f'{out}/progress.json')


def qa(out, n_frames, c):
    os.makedirs(f'{out}/qa', exist_ok=True)
    subprocess.run([sys.executable, f'{ROOT}/ml/synthetic/sheet.py', out, f'{out}/qa/sheet_{n_frames:05d}.jpg', '12',
                    '--recent', '500'], check=False)
    json.dump(dict(frames=n_frames, boxes=c['boxes'], unboxed=c['unboxed'], unboxed_reasons=dict(c['unboxed_reasons']),
                   intersections_in_kept_frames=c['intersections_in_kept_frames'],
                   boxes_per_frame=round(sum(c['boxes'].values()) / max(1, c['frames']), 1)),
              open(f'{out}/qa/stats_{n_frames:05d}.json', 'w'), indent=1, ensure_ascii=False)


def main():
    out = os.path.abspath(arg('--out', f'{ROOT}/data/work/synthetic_simulation/v7_stream'))
    mx, chunk, seed = int(arg('--max', 10000)), int(arg('--chunk', 40)), int(arg('--seed', 7))
    qa_every, version = int(arg('--qa-every', 500)), arg('--version', 'v7')
    for d in ('images', 'labels', 'logs', 'qa'):
        os.makedirs(f'{out}/{d}', exist_ok=True)
    prev = json.load(open(f'{out}/progress.json')) if os.path.exists(f'{out}/progress.json') else {}
    c, last = scan(out)
    rejected = prev.get('rejected_frames', [])
    nxt = max([last] + rejected) + 1
    start = prev.get('start_time') or datetime.datetime.now().isoformat(timespec='seconds')
    t_run0, f_run0 = time.time(), c['frames']
    last_qa = prev.get('last_qa', 0)
    rate_chunk = None
    os.environ['SYNTHETIC_V7'] = '1'
    while True:
        if os.path.exists(f'{out}/STOP'):
            status = 'stopped (STOP file)'
            break
        if c['frames'] >= mx:
            status = f'done ({mx} frames)'
            break
        raw = f'{out}/raw_chunk'
        shutil.rmtree(raw, ignore_errors=True)
        cnt = min(chunk, mx - c['frames'])
        t0 = time.time()
        with open(f'{out}/logs/blender_{nxt:05d}.log', 'w') as log:
            rc = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', f'{ROOT}/ml/synthetic/render_blender.py', '--',
                                 ASSETS, raw, str(nxt), str(cnt), str(seed), ATLAS], stdout=log, stderr=subprocess.STDOUT,
                                cwd='/tmp').returncode
        metas = sorted(glob.glob(f'{raw}/[0-9]*.json'))
        for m in metas:  # reject frames with intersecting meshes
            d = json.load(open(m))
            if d.get('intersections'):
                k = int(os.path.basename(m)[:-5])
                rejected.append(k)
                for e in ('.json', '.png', '_id.png'):
                    p = f'{raw}/{k:05d}{e}'
                    if os.path.exists(p):
                        os.remove(p)
        done_ks = [int(os.path.basename(m)[:-5]) for m in metas]
        if metas:
            post.main(raw, out, version, write_stats=False, auto_exp='--auto-exposure' in sys.argv)
        shutil.rmtree(raw, ignore_errors=True)
        if rc == 0:
            nxt = nxt + cnt
        else:  # Blender crashed: skip the frame it died on (deterministic, a retry would crash again)
            bad = (max(done_ks) + 1) if done_ks else nxt
            rejected.append(bad)
            print(f'blender failed at frame {bad} (rc {rc}), skipped, see logs', flush=True)
            nxt = bad + 1
        dt = time.time() - t0
        c, _ = scan(out)
        rate_chunk = round(len(done_ks) / dt * 60, 2) if dt > 0 else None
        rate_all = round((c['frames'] - f_run0) / (time.time() - t_run0) * 60, 2)
        eta_min = round((mx - c['frames']) / rate_all) if rate_all else None
        if c['frames'] - last_qa >= qa_every:
            last_qa = c['frames'] // qa_every * qa_every
            qa(out, c['frames'], c)
        write_progress(out, c, dict(status='running', pid=os.getpid(), start_time=start, max_frames=mx, seed=seed,
                                    chunk=chunk, next_k=nxt, frames_per_min_last_chunk=rate_chunk,
                                    frames_per_min_this_run=rate_all, eta_to_max_min=eta_min,
                                    eta_to_max=(datetime.datetime.now() + datetime.timedelta(minutes=eta_min)).isoformat(
                                        timespec='minutes') if eta_min is not None else None,
                                    rejected_frames=rejected, rejected_count=len(rejected), last_qa=last_qa,
                                    updated=datetime.datetime.now().isoformat(timespec='seconds')))
        print(f'{c["frames"]} frames, {rate_chunk}/min, rejected {len(rejected)}', flush=True)
    c, _ = scan(out)
    p = json.load(open(f'{out}/progress.json')) if os.path.exists(f'{out}/progress.json') else {}
    p.update(status=status, pid=os.getpid(), updated=datetime.datetime.now().isoformat(timespec='seconds'))
    write_progress(out, c, {k: v for k, v in p.items() if k not in c})
    print(status, flush=True)


if __name__ == '__main__':
    main()
