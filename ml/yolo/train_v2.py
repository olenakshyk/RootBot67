"""Train a detector on a built scheme-v2 dataset and score it on every test set.

    python -m ml.yolo.train_v2 <dataset> <subset> <run-name> [--init W] [--epochs N] [--imgsz 1024] [--batch 8] [--arch yolo|rtdetr] [--seed 0]
                             [--lr0 LR]   fine-tuning: AdamW with this start rate instead of ultralytics' own choice

Dataset: a glued combo (ml/dataset/combine.py, path to its data.yaml) or one folder in data/datasets whose data.yaml
lists `subsets` (legacy_v5). The subset's classes are picked with ultralytics `classes=`, the head keeps all 12 classes
and the others are never positive, so ml.dataset.detector.Detector reads every model the same way.

Strong camera augmentation as e8_strong (ml/yolo/augment.py camera_aug). Writes runs/<run-name>/ and
runs/<run-name>/tests.json (mAP50, mAP50-95, P, R, per-class AP50 on test_*.yaml of the dataset).
"""
import argparse
import glob
import json
import os

from ml.paths import DATASETS, MODELS, RUNS


def layout(dataset, subset):
    """-> (folder with data.yaml and test_*.yaml, classes filter or None). dataset: a name in data/datasets, or the
    data.yaml of a glued combo (ml/dataset/combine.py)"""
    import yaml
    from pathlib import Path
    if dataset.endswith('.yaml'):
        return Path(dataset).resolve().parent, yaml.safe_load(open(dataset))['subsets'][subset]
    single = DATASETS / dataset / 'data.yaml'
    return single.parent, yaml.safe_load(open(single))['subsets'][subset]


def test(weights, root, arch, imgsz=1024, classes=None):
    from ultralytics import RTDETR, YOLO
    M = (RTDETR if arch == 'rtdetr' else YOLO)(weights); out = {}
    for y in sorted(glob.glob(str(root / 'test_*.yaml'))):
        name = os.path.basename(y)[5:-5]
        r = M.val(data=y, imgsz=imgsz, classes=classes, batch=4, conf=0.001, iou=0.6, plots=False, verbose=False, project=str(RUNS), name=f'_val_tmp_{os.getpid()}', exist_ok=True)
        out[name] = dict(mAP50=round(float(r.box.map50), 3), mAP50_95=round(float(r.box.map), 3), P=round(float(r.box.mp), 3), R=round(float(r.box.mr), 3),
                         per_class_AP50={r.names[c]: round(float(r.box.ap50[i]), 3) for i, c in enumerate(r.box.ap_class_index)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'); ap.add_argument('subset'); ap.add_argument('name')
    ap.add_argument('--init', default=str(MODELS / 'yolo11s.pt')); ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=1024); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--arch', default='yolo'); ap.add_argument('--test-only', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr0', type=float)
    a = ap.parse_args()
    root, classes = layout(a.dataset, a.subset)
    if not a.test_only:
        from ultralytics import RTDETR, YOLO
        from ml.yolo.augment import patch_strong
        patch_strong()
        M = (RTDETR if a.arch == 'rtdetr' else YOLO)(a.init)
        # as optimizer=auto sets them for AdamW; the default warmup_bias_lr 0.1 would wreck trained biases
        opt = dict(optimizer='AdamW', lr0=a.lr0, momentum=0.9, warmup_bias_lr=0.0, warmup_epochs=1) if a.lr0 else {}
        M.train(data=str(root / 'data.yaml'), classes=classes, seed=a.seed, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(RUNS), name=a.name, exist_ok=True,
                workers=4, val=False, plots=False, verbose=False, amp=True, patience=1000,
                hsv_h=0.02, hsv_s=0.6, hsv_v=0.6, degrees=10, perspective=0.0005, scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=8, **opt)
    res = test(str(RUNS / a.name / 'weights' / 'last.pt'), root, a.arch, a.imgsz, classes)
    json.dump(dict(dataset=a.dataset, subset=a.subset, classes=classes, seed=a.seed, init=a.init, epochs=a.epochs, lr0=a.lr0, tests=res), open(RUNS / a.name / 'tests.json', 'w'), indent=1)
    for k, v in res.items():
        print('RESULT', a.name, k, v['mAP50'], v['mAP50_95'], v['P'], v['R'], flush=True)


if __name__ == '__main__':
    main()
