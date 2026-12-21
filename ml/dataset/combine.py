"""Glue sources of a dataset (data/datasets/STANDARD.md) into one training config:

    python -m ml.dataset.combine <dataset> --name <combo> --sources bgg video_A ... [--format yolo] [--human-weight N]

-> data/work/combos/<dataset>/<combo>/
    data.yaml           train = train.txt (every source's train frames, human frames repeated --human-weight times,
                        default = the dataset's human_weight), val = val.txt (every source's val frames), names, subsets
    test_<source>.yaml  one per source with test frames;  test_all.yaml
    combo.json          what was glued, how many frames
Lines are absolute paths to <dataset>/<source>/yolo/images/<part>/<frame>.jpg (the label files sit next to them).
Only format yolo for now (coco when RF-DETR needs it).
"""
import argparse
import json

import yaml

from ml.paths import DATASETS, WORK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--name', required=True)
    ap.add_argument('--sources', nargs='+', required=True); ap.add_argument('--format', default='yolo', choices=['yolo'])
    ap.add_argument('--human-weight', type=int)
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
            rep = hw if f['part'] == 'train' and f['labelled_by'] == 'human' else 1
            lists[f['part']] += [p] * rep
            if f['part'] == 'test': tests.setdefault(s, []).append(p)
            n.setdefault(s, {}).setdefault(f['part'], 0); n[s][f['part']] += 1
    base = dict(path=str(O), names={c['id']: c['name'] for c in C['classes']}, subsets=C['subsets'])
    for k, L in lists.items(): (O / f'{k}.txt').write_text('\n'.join(L) + '\n')
    yaml.safe_dump(dict(base, train='train.txt', val='val.txt'), open(O / 'data.yaml', 'w'), allow_unicode=True, sort_keys=False)
    for s, L in tests.items():
        (O / f'test_{s}.txt').write_text('\n'.join(L) + '\n')
        yaml.safe_dump(dict(base, train=f'test_{s}.txt', val=f'test_{s}.txt'), open(O / f'test_{s}.yaml', 'w'), allow_unicode=True, sort_keys=False)
    yaml.safe_dump(dict(base, train='test.txt', val='test.txt'), open(O / 'test_all.yaml', 'w'), allow_unicode=True, sort_keys=False)
    json.dump(dict(dataset=a.dataset, name=a.name, format=a.format, sources=a.sources, human_weight=hw, frames=n,
                   lines={k: len(v) for k, v in lists.items()}), open(O / 'combo.json', 'w'), indent=1)
    print(O, {k: len(v) for k, v in lists.items()})


if __name__ == '__main__':
    main()
