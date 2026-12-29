"""Glue sources of a dataset (ml/dataset/STANDARD.md) into one training config:

    python -m ml.dataset.combine <dataset> --name <combo> --sources bgg video_A ... [--format yolo] [--human-weight N]
                                                [--machine-boxes legacy_v5]

-> data/work/combos/<dataset>/<combo>/
    data.yaml           train = train.txt (every source's train frames, human frames repeated --human-weight times,
                        default = the dataset's human_weight), val = val.txt (every source's val frames), names, subsets
    test_<source>.yaml  one per source with test frames;  test_all.yaml
    <part>.txt          any other part of the dataset (test_keep_bgg of v9_keep), no yaml: it is not a full test
    combo.json          what was glued, how many frames
--machine-boxes legacy_v5: train frames labelled by a model take their 12 old classes from that dataset instead (the
boxes of v6 are its labeller's own and ~10 % larger, ml/research/2026-12-29-keep-token.md); classes >= 12 stay. Such
frames go to machine_boxes/{images,labels}/ of the combo, the dataset itself is not changed.
Lines are absolute paths to <dataset>/<source>/yolo/images/<part>/<frame>.jpg (the label files sit next to them).
Only format yolo for now (coco when RF-DETR needs it).
"""
import argparse
import json
import os

import yaml

from ml.paths import DATASETS, WORK

OLD_CLASSES_N = 12  # classes 0-11 are numbered the same in legacy_v5, v6 and v9_keep


def with_machine_boxes(D, donor, source, frame, out):
    """-> path of a copy of a train frame whose old classes come from `donor`"""
    folder = {'phone': 'phone_2026-11-06'}.get(source, source); stem = frame.replace('v095_all_', '').replace('v096_all_', '')
    own = (D / source / 'yolo' / 'labels' / 'train' / f'{frame}.txt').read_text().splitlines()
    lines = (DATASETS / donor / 'labels' / folder / f'{stem}.txt').read_text().splitlines() + [l for l in own if int(l.split()[0]) >= OLD_CLASSES_N]
    for k in ('images', 'labels'): (out / k).mkdir(parents=True, exist_ok=True)
    (out / 'labels' / f'{source}__{frame}.txt').write_text(''.join(l + '\n' for l in lines if l))
    img = out / 'images' / f'{source}__{frame}.jpg'
    if not img.is_symlink(): os.symlink(D / source / 'images' / f'{frame}.jpg', img)
    return str(img)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--name', required=True)
    ap.add_argument('--sources', nargs='+', required=True); ap.add_argument('--format', default='yolo', choices=['yolo'])
    ap.add_argument('--human-weight', type=int); ap.add_argument('--machine-boxes')
    a = ap.parse_args()
    D = DATASETS / a.dataset; M = json.load(open(D / 'manifest.json'))
    bad = [s for s in a.sources if s not in M['sources']]
    if bad: raise SystemExit(f'no such sources in {a.dataset}: {bad}; have {list(M["sources"])}')
    hw = a.human_weight or M['human_weight']; C = yaml.safe_load(open(D / 'classes.yaml'))
    O = WORK / 'combos' / a.dataset / a.name; O.mkdir(parents=True, exist_ok=True)
    lists = {'train': [], 'val': [], 'test': []}; tests = {}; n = {}
    for s in a.sources:
        SM = json.load(open(D / s / 'manifest.json'))
        for f in SM['frames']:
            p = str(D / s / 'yolo' / 'images' / f['part'] / f"{f['frame']}.jpg")
            if a.machine_boxes and f['part'] == 'train' and f['labelled_by'] != 'human':
                p = with_machine_boxes(D, a.machine_boxes, s, f['frame'], O / 'machine_boxes')
            rep = hw if f['part'] == 'train' and f['labelled_by'] == 'human' else 1
            lists.setdefault(f['part'], []).extend([p] * rep)
            if f['part'] == 'test': tests.setdefault(s, []).append(p)
            n.setdefault(s, {}).setdefault(f['part'], 0); n[s][f['part']] += 1
    base = dict(path=str(O), names={c['id']: c['name'] for c in C['classes']}, subsets=C['subsets'])
    for k, L in lists.items(): (O / f'{k}.txt').write_text('\n'.join(L) + '\n')
    yaml.safe_dump(dict(base, train='train.txt', val='val.txt'), open(O / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    for s, L in tests.items():
        (O / f'test_{s}.txt').write_text('\n'.join(L) + '\n')
        yaml.safe_dump(dict(base, train=f'test_{s}.txt', val=f'test_{s}.txt'), open(O / f'test_{s}.yaml', 'w'), allow_unicode=True, sort_keys=False)
    yaml.safe_dump(dict(base, train='test.txt', val='test.txt'), open(O / 'test_all.yaml', 'w'), allow_unicode=True, sort_keys=False)
    json.dump(dict(dataset=a.dataset, name=a.name, format=a.format, sources=a.sources, human_weight=hw, machine_boxes=a.machine_boxes, frames=n,
                   lines={k: len(v) for k, v in lists.items()}), open(O / 'combo.json', 'w'), indent=1)
    print(O, {k: len(v) for k, v in lists.items()})


if __name__ == '__main__':
    main()
