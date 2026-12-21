"""Per-source train / val / test split (data/splits.json version 5):  python -m ml.dataset.make_splits

Rules:
  * val and test hold only frames the person labelled (finished human files): metrics are against human boxes.
  * Video and scanner frames are cut into contiguous blocks (time for video, position on the scan path for scanners,
    L and R camera together), so a test frame never has a near-twin in training. Machine frames inside a val/test
    block, or closer than BUFFER to one of its frames, are dropped from training.
  * BGG: one user = one table. The 16 test photos and every photo of their users stay out of training (as in v4);
    val = the human photos of VAL_USERS_N other users, chosen at random (seed 0), all their photos out of training.
  * scan_s1 renders (s1_*) are not used; video_neg and the phone photos are training only.
Training then uses every human frame of the train blocks plus machine frames (data/labels/auto) of the train blocks;
video_A machine frames are thinned to data/labels/auto/video_A/subsample.json.
Inside one source, val/test still show the same table as training (same board, same pieces), so they measure
"this setup from new viewpoints"; a new setup is measured only by leaving a whole source out (ml/research/2026-11-08-separate-vs-single-model.md).
"""
import glob
import json
import os
import random
import re

from ml.paths import LABELS_AUTO, LABELS_HUMAN, SOURCES, SPLITS

BLOCKS = {  # source: {'val': [(lo, hi)], 'test': [(lo, hi)]} in frame numbers (video) or scan-path index (scanner)
    'video_A': dict(val=[(5500, 6100)], test=[(2400, 2800), (7800, 8100)]),
    'video_B': dict(val=[(1150, 1300)], test=[(800, 960)]),
    'scan_s1': dict(val=[(100, 125)], test=[(225, 265)]),
    'scan_s2': dict(val=[(100, 115)], test=[(50, 85)]),
}
BUFFER = {'video_A': 45, 'video_B': 45, 'scan_s1': 3, 'scan_s2': 3}  # 1.5 s of video / 3 scan positions
VAL_USERS_N = 8


def done(src, stem):
    p = LABELS_HUMAN / src / 'frames' / f'{stem}.json'
    return p.exists() and bool(json.load(open(p)).get('done'))


def frames(src):
    st = {os.path.basename(p)[:-5] for p in glob.glob(str(LABELS_AUTO / src / 'frames' / '*.json'))}
    st |= {os.path.basename(p)[:-5] for p in glob.glob(str(LABELS_HUMAN / src / 'frames' / '*.json'))}
    return sorted(st)


def pos(stem):
    return int(re.search(r'_f(\d+)$', stem).group(1))


def block_split(src):
    B = BLOCKS[src]; out = dict(train=[], val=[], test=[], dropped={})
    inside = lambda n, rr: any(lo <= n <= hi for lo, hi in rr)
    for s in frames(src):
        if s.startswith('s1_'):
            out['dropped'][s] = 'render'; continue
        n, h = pos(s), done(src, s)
        part = 'test' if inside(n, B['test']) else 'val' if inside(n, B['val']) else 'train'
        if part != 'train' and not h:
            out['dropped'][s] = f'machine frame in a {part} block'; continue
        out[part].append(s)
    held = [pos(s) for s in out['val'] + out['test']]
    for s in list(out['train']):
        if any(abs(pos(s) - n) <= BUFFER[src] for n in held):
            out['train'].remove(s); out['dropped'][s] = 'next to a val/test frame'
    out['blocks'] = B; out['buffer'] = BUFFER[src]
    return out


def bgg(old):
    users = {f"bgg_{e['imageid']}": e['user']['username'] for e in json.load(open(SOURCES / 'bgg_root' / 'index.json'))}
    test = [f[:-4] for f in old['test']]; test_users = set(old['test_users'])
    human = [f[:-4] for f in old['train_human']] + [s for s in frames('bgg_pool') if done('bgg_pool', s)]
    pool = [f[:-4] for f in old['train_pool']]
    cand = sorted({users[s] for s in human} - test_users); random.Random(0).shuffle(cand)
    val_users = set(cand[:VAL_USERS_N])
    val = sorted(s for s in human if users[s] in val_users)
    train_h = sorted(s for s in human if users[s] not in val_users)
    train_m = sorted(s for s in pool if users[s] not in val_users and s not in human)
    dropped = {s: 'same user as a val photo' for s in pool if users[s] in val_users and s not in val}
    return dict(test=test, val=val, val_users=sorted(val_users), train=train_h + train_m, train_human=len(train_h), dropped=dropped)


def main():
    S = json.load(open(SPLITS)); old = S['sources']
    new = {src: block_split(src) for src in BLOCKS}
    new['bgg'] = bgg(old['bgg_root'])
    new['video_neg'] = dict(train=frames('video_neg'), val=[], test=[])
    new['phone_2026-11-06'] = dict(train=frames('phone_2026-11-06'), val=[], test=[])
    S.update(version=5, v5=new, v5_rules=__doc__.split('Rules:')[1].strip())
    json.dump(S, open(SPLITS, 'w'), indent=1)
    for k, v in new.items():
        h = lambda L, src=k: sum(done('bgg_pool' if src == 'bgg' else src, s) or src == 'bgg' and s.startswith('bgg') and (LABELS_HUMAN / 'bgg_root' / f'{s}.json').exists() for s in L)
        print(f"{k:18s} train {len(v['train']):4d} (human {h(v['train'])})  val {len(v['val']):3d}  test {len(v['test']):3d}  dropped {len(v.get('dropped', {}))}")


if __name__ == '__main__':
    main()
