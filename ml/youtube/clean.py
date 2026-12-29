"""Remove machine boxes that sit on pieces of the expansion factions (their colours differ from the base factions).

    python -m ml.youtube.clean reference          # colour reference per class from the person's labels -> data/work/youtube_frames/colour_ref.json
    python -m ml.youtube.clean check              # how many of the person's own boxes the gate would drop (should be ~0-3 %)
    python -m ml.youtube.clean apply              # every mined video: prelabels -> labels_clean/ (+ dropped boxes with reasons), clean_summary.json

Colour of a box: the central 60 % of the box in HSV; coloured classes use the median hue / saturation / value of the
saturated pixels (S >= 70), the white classes (vagabond pawn, vagabond score, die) the share of bright unsaturated
pixels. A machine box is kept only if its colour lies inside the person's range for that class (2nd-98th percentile,
widened by a margin). Expansion pieces then fall out: lizards (yellow) / rats (red) instead of marquise, otters (teal) /
corvids (purple) / bats instead of eyrie, frogs / moles instead of alliance, grey or coloured pawns instead of vagabond.
Only the warriors of the 3 coloured factions are gated (on the person's boxes the gate drops 1-2 % of them; for tiles,
score markers and white pieces it would drop 4-23 %, so those are not gated). Video groups (base game only / with
expansions) come from the catalogue and are written to video_groups.json; expansion videos are meant for the warriors
subset only (their buildings / tokens / score markers may be expansion pieces under a base class).
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

from ml.classes import ID, LABELLED, NAMES
from ml.paths import DATA, LABELS_HUMAN, SOURCES

OUT = DATA / 'work' / 'youtube_frames'
WHITE = {ID['vagabond'], ID['vagabond_score'], ID['die']}
SAT_MIN = 70
EXPANSION_WORDS = ('riverfolk', 'underworld', 'marauder', 'homeland', 'lizard', 'corvid', 'duchy', 'hireling', 'knave',
                   'contraption', '5p', '5 игр', 'na 5', 'mixed', 'речное', 'lilypad', 'twilight', 'keepers', 'otter', 'mole')
EXCLUDE = {'GHmlkYN_NZI': 'mostly the hosts on camera, the board is a strip at the bottom; boxes on faces',
           'b07-sP3CyHM': 'winter map, people in frame, boxes on faces / clothes'}
FORCE_EXPANSION = {'LMlUMwL8ZH0': 'lizards on the board (43 % of the warrior boxes failed the colour gate)',
                   'OPvJ74ysmd4': 'lizards on the board (16 % failed the colour gate)'}
BIG = 3.0  # a box whose longer side is > BIG x the median box side of its frame is not a piece (faces, hands, boxes)


def colour(im, b):
    x1, y1, x2, y2 = (int(round(v)) for v in b[:4]); w, h = x2 - x1, y2 - y1
    if w < 6 or h < 6: return None
    c = im[max(0, y1 + int(.2 * h)):y2 - int(.2 * h), max(0, x1 + int(.2 * w)):x2 - int(.2 * w)]
    if c.size == 0: return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    sat = hsv[hsv[:, 1] >= SAT_MIN]
    white = float(((hsv[:, 1] < 60) & (hsv[:, 2] > 150)).mean())
    if len(sat) < 0.1 * len(hsv): return dict(white=white, hue=None, sat=float(np.median(hsv[:, 1])), val=float(np.median(hsv[:, 2])))
    hue = sat[:, 0]
    if np.median(hue) < 20 or np.median(hue) > 160:  # red / orange wrap around 0
        hue = np.where(hue > 90, hue - 180, hue)
    return dict(white=white, hue=float(np.median(hue)), sat=float(np.median(sat[:, 1])), val=float(np.median(sat[:, 2])))


def human_frames():
    for p in glob.glob(str(LABELS_HUMAN / '*' / 'frames' / '*.json')):
        d = json.load(open(p))
        if d.get('done') and d.get('image'): yield str(SOURCES.parent / d['image']), d['boxes']
    for p in glob.glob(str(LABELS_HUMAN / 'bgg_root' / '*.json')):
        d = json.load(open(p))
        if d.get('done'): yield str(SOURCES / 'bgg_root' / 'images' / (os.path.basename(p)[:-5] + '.jpg')), d['boxes']


def reference():
    vals = {}
    for img, boxes in human_frames():
        im = cv2.imread(img)
        if im is None: continue
        for b in boxes:
            c = int(b[4])
            if c not in LABELLED: continue
            col = colour(im, b)
            if col: vals.setdefault(c, []).append(col)
    ref = {}
    for c, L in vals.items():
        if c in WHITE:
            w = np.array([x['white'] for x in L]); ref[c] = dict(kind='white', white_min=float(np.percentile(w, 3)) * 0.8, n=len(L))
        else:
            hs = np.array([x['hue'] for x in L if x['hue'] is not None]); ss = np.array([x['sat'] for x in L if x['hue'] is not None])
            ref[c] = dict(kind='hue', hue=[float(np.percentile(hs, 2)) - 4, float(np.percentile(hs, 98)) + 4],
                          sat_min=float(np.percentile(ss, 2)) * 0.85, coloured_share=float(len(hs) / len(L)), n=len(L))
    json.dump({NAMES[c]: dict(v, id=c) for c, v in sorted(ref.items())}, open(OUT / 'colour_ref.json', 'w'), indent=1)
    for c, v in sorted(ref.items()): print(NAMES[c], v)


def load_ref():
    return {v['id']: v for v in json.load(open(OUT / 'colour_ref.json')).values()}


GATED = {ID['marquise_warrior'], ID['eyrie_warrior'], ID['alliance_warrior']}  # check() on the person's boxes: 1-2 % false drops;
# for the cardboard tiles / score markers / white pieces the gate drops 4-23 % of true boxes, so they are not gated


def keep(ref, c, col):
    """-> (keep?, reason)"""
    if c not in GATED: return True, ''
    r = ref.get(c)
    if r is None or col is None: return True, ''
    if r['kind'] == 'white':
        return (col['white'] >= r['white_min'], f"white {col['white']:.2f} < {r['white_min']:.2f}")
    if col['hue'] is None:  # grey / dark: a coloured class needs colour
        return False, 'no colour (grey / dark)'
    lo, hi = r['hue']
    if not lo <= col['hue'] <= hi: return False, f"hue {col['hue']:.0f} outside {lo:.0f}..{hi:.0f}"
    if col['sat'] < r['sat_min']: return False, f"saturation {col['sat']:.0f} < {r['sat_min']:.0f}"
    return True, ''


def check():
    ref = load_ref(); tot = {}; bad = {}
    for img, boxes in human_frames():
        im = cv2.imread(img)
        if im is None: continue
        for b in boxes:
            c = int(b[4])
            if c not in ref: continue
            ok, _ = keep(ref, c, colour(im, b)); tot[c] = tot.get(c, 0) + 1; bad[c] = bad.get(c, 0) + (not ok)
    for c in sorted(tot): print(f'{NAMES[c]:18s} person boxes {tot[c]:5d} would drop {bad[c]:4d} ({100 * bad[c] / tot[c]:.1f} %)')
    print('all', sum(bad.values()), '/', sum(tot.values()), f'({100 * sum(bad.values()) / sum(tot.values()):.1f} %)')


def groups():
    cat = json.load(open(SOURCES / 'youtube_root' / 'catalog.json')); items = cat if isinstance(cat, list) else cat.get('videos', list(cat.values()))
    by = {i['id']: i for i in items}; out = {'base': [], 'expansion': [], 'excluded': []}
    for s in sorted(glob.glob(str(OUT / '*' / 'stats.json'))):
        v = os.path.basename(os.path.dirname(s)); c = by.get(v, {})
        txt = ((c.get('factions') or '') + ' ' + (c.get('title') or '')).lower()
        g = 'excluded' if v in EXCLUDE else 'expansion' if v in FORCE_EXPANSION or any(w in txt for w in EXPANSION_WORDS) else 'base'
        out.setdefault(g, []).append(dict(id=v, title=c.get('title'), factions=c.get('factions'), why=EXCLUDE.get(v) or FORCE_EXPANSION.get(v)))
    json.dump(out, open(OUT / 'video_groups.json', 'w'), indent=1, ensure_ascii=False)
    return {v['id']: g for g, L in out.items() for v in L}


def apply():
    ref = load_ref(); grp = groups(); summ = {}
    for vid, g in grp.items():
        D = OUT / vid; (D / 'labels_clean').mkdir(exist_ok=True); kept = dropped = 0; why = {}
        for p in sorted(glob.glob(str(D / 'prelabels' / '*.json'))):
            d = json.load(open(p)); im = cv2.imread(str(DATA / d['image'])); nb = []; dr = []
            med = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in d['boxes']])) if d['boxes'] else 0
            for b in d['boxes']:
                side = max(b[2] - b[0], b[3] - b[1])
                ok, reason = (False, f'box {side:.0f} px > {BIG} x median {med:.0f} px') if med and side > BIG * med else keep(ref, int(b[4]), colour(im, b))
                (nb if ok else dr).append(b if ok else b + [reason])
                if not ok: why[NAMES[int(b[4])]] = why.get(NAMES[int(b[4])], 0) + 1
            kept += len(nb); dropped += len(dr)
            json.dump(dict(d, boxes=nb, dropped_colour=dr, video_group=g, source=d.get('source', '') + ' + colour gate (ml/youtube/clean.py)'),
                      open(D / 'labels_clean' / os.path.basename(p), 'w'))
        summ[vid] = dict(group=g, kept=kept, dropped=dropped, dropped_share=round(dropped / max(1, kept + dropped), 3), dropped_by_class=why)
        print(vid, g, kept, dropped, f'{100 * dropped / max(1, kept + dropped):.1f} %', flush=True)
    json.dump(summ, open(OUT / 'clean_summary.json', 'w'), indent=1)
    for g in ('base', 'expansion', 'excluded'):
        k = sum(v['kept'] for v in summ.values() if v['group'] == g); d = sum(v['dropped'] for v in summ.values() if v['group'] == g)
        print(g, 'videos', sum(v['group'] == g for v in summ.values()), 'kept', k, 'dropped', d, f'({100 * d / max(1, k + d):.1f} %)')


if __name__ == '__main__':
    {'reference': reference, 'check': check, 'apply': apply}[sys.argv[1]]()
