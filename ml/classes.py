"""Single source of the detector classes (scheme v2, agreed 2026-11-07).

Every labelled frame has the `LABELLED` classes (= `TARGET`, 12 of the 17). The Marquise Keep is labelled too, but only on the
frames of v6 (data/labels/keep_2026-12-29); dataset v9_keep and its models have those 13 classes (`WITH_KEEP`). The other 4
are in the scheme for later. A dataset is built for one of the `SUBSETS` with `subset_ids()`: class ids are renumbered 0..n-1 inside the subset, boxes of other
classes are dropped (they become background for that model).

The previous 10-class scheme (`OLD_CLASSES`, models e1..e8, RT-DETR, RF-DETR) was built from
shape + colour (video auto-labelling, ml/research/2026-11-05-video-autolabel.md); `OLD_TO_NEW` maps it where the mapping is unambiguous.
"""

# id, name, what it is (uk)
CLASSES = [
    (0, 'marquise_warrior', 'воїн котів (помаранчевий)'),
    (1, 'eyrie_warrior', 'воїн птахів (синій)'),
    (2, 'alliance_warrior', 'воїн Альянсу (зелений)'),
    (3, 'vagabond', 'фігурка Єнота'),
    (4, 'marquise_building', 'будівлі котів: лісопилка, майстерня, вербувальня'),
    (5, 'eyrie_building', 'гніздо птахів'),
    (6, 'alliance_building', 'криївка Альянсу (зелений квадрат)'),
    (7, 'alliance_token', 'підтримка / симпатія Альянсу (зелений круглий)'),
    (8, 'marquise_wood', 'деревина котів'),
    (9, 'marquise_keep_token', 'Фортеця котів'),
    (10, 'ruins_building', 'руїни'),
    (11, 'vagabond_item', 'жетони предметів Єнота: чоботи, торба, арбалет, молот, меч, чайник, монети, смолоскип'),
    (12, 'marquise_score', 'маркер очок котів'),
    (13, 'eyrie_score', 'маркер очок птахів'),
    (14, 'alliance_score', 'маркер очок Альянсу'),
    (15, 'vagabond_score', 'маркер очок Єнота'),
    (16, 'die', 'кубик'),
]
NAMES = [n for _, n, _ in CLASSES]
ID = {n: i for i, n, _ in CLASSES}

# what we detect for the project's goal
TARGET = [0, 1, 2, 3, 5, 6, 7, 12, 13, 14, 15, 16]
# what we label now (= TARGET). Classes 4, 8, 10, 11 exist in the scheme but are NOT labelled: on new photos they
# stay unlabelled, so a model trained on these labels must never be asked for them. Class 9 (Keep): see WITH_KEEP.
LABELLED = TARGET
# the classes of v9_keep in dataset order: the Keep goes last, so 0-11 are numbered as in every 12-class model.
# Not in SUBSETS / TARGET: the builders of v6-v8 have no Keep labels.
WITH_KEEP = TARGET + [9]
WARRIORS = [0, 1, 2, 3]  # wooden figures; the vagabond pawn counts here
SUBSETS = {
    'warriors': WARRIORS,
    'other': [i for i in TARGET if i not in WARRIORS],
    'all': TARGET,
}


def subset_ids(subset):
    """-> (map full id -> subset id, subset class names) for building a dataset of one subset."""
    ids = SUBSETS[subset]
    return {c: k for k, c in enumerate(ids)}, [NAMES[c] for c in ids]


# ---- previous scheme ----
OLD_CLASSES = ['marquise', 'eyrie', 'alliance', 'vagabond', 'wood', 'building', 'roost', 'sympathy', 'token', 'other']
# None = ambiguous: 'building' is cat buildings OR alliance bases (split by colour, green -> alliance_building);
# 'token' mixed vagabond items, score markers, the keep and ruins (needs review).
OLD_TO_NEW = {'marquise': 0, 'eyrie': 1, 'alliance': 2, 'vagabond': 3, 'wood': 8, 'building': None, 'roost': 5,
              'sympathy': 7, 'token': None, 'other': 16}
