"""Where the ML pipeline reads and writes data.

Every path is derived from the repository root, so the scripts work from any checkout.
Set ROOTBOT67_DATA to keep the (large, unversioned) data folder somewhere else.

Layout of data/ (since 2026-11-07, see docs/ml.md "Дані"):
    sources/        originals, never edited (scans, videos, photos)
    labels/human/   labels a person made or checked, class scheme v2 (ml/classes.py)
    labels/auto/    labels only a machine made (pre-labels, pseudo-labels); never mixed with labels/human
    splits.json     which source / frame is train or test
    datasets/       built by ml/dataset/build_v6.py (legacy_v* by older builders); never edited by hand
    work/           intermediate results, can be deleted and regenerated
    archive/        no longer used, kept for reference
The old top-level names (scan, raw, labeled, autolabel, review, preview) are symlinks into this layout.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ROOTBOT67_DATA", ROOT / "data"))

SOURCES = DATA / "sources"  # originals: scan/, video_2026-11-05/, bgg_root/ ...
SCANS = SOURCES / "scan"  # XGRIDS PortalCam scans: root/<name>/lcc-result (.lcc splats), bags/
BAGS = SCANS / "bags"  # raw scanner recordings (.xbin bags); s1, s2 are symlinks to them
RAW = SOURCES  # raw videos and photos (phone, robot camera, BGG)
LABELS_HUMAN = DATA / "labels" / "human"  # <source>/... labels made or checked by a person (scheme v2)
LABELS_AUTO = DATA / "labels" / "auto"  # <source>/... labels made only by a machine
SPLITS = DATA / "splits.json"  # train / test assignment of sources and frames
DATASETS = DATA / "datasets"  # built datasets; the existing ones are legacy_v1..legacy_v5 (docs/ml.md)
LABELED = DATASETS / "legacy_v1"  # old 10-class YOLO datasets (synth_v1, real, video_*), until rebuilt
WORK = DATA / "work"  # intermediate results of every pipeline step (clouds, renders, cfg)
AUTOLABEL = WORK / "autolabel"  # auto-labelling work per clip: frames, homographies, detections, fused labels
REVIEW = WORK / "review"  # tiles for manual label review
ARCHIVE = DATA / "archive"  # no longer used (old test renders, first video labels, students package)
RUNS = ROOT / "runs"  # ultralytics training / validation runs
MODELS = ROOT / "models"  # weights used at runtime and as training starting points
