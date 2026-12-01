"""Еталони карт наказу (#37, docs/vision.md -> V5): знайти карти на фото колоди й вирівняти кожну.

Фото: карти лежать лицем догори на дерев'яному столі, з проміжками між собою, рядами.
Стіл майже сірий і трохи «теплий» (у Lab a ≈ b ≈ 130). Карта = те, що від нього відрізняється:
- помітний колір (заголовок, малюнок);
- «холодний» відтінок: світло-блакитні поля з текстом і небо (a ≈ 125, b ≈ 122) - лише на
  ~9 одиниць від столу, тому для холодного боку поріг менший;
- дуже темне або дуже світле (кремові поля карти Spy).
"""

import cv2
import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.uint8]
Quad = npt.NDArray[np.float32]  # 4 x 2: кути карти в пікселях фото, TL, TR, BR, BL


def find_cards(
    img: Image,
    *,
    aspect: float = 88 / 63,
    aspect_tol: float = 0.05,
    scale: float = 0.25,
    chroma_thr: float = 9.0,
    cool_thr: float = 4.0,
    dark_thr: float = 110.0,
    light_thr: float = 205.0,
    min_area_frac: float = 0.005,
) -> list[Quad]:
    """Кути всіх карт на фото колоди, у пікселях повного фото.

    1. Маска «карта» (card_mask) на зменшеному фото.
    2. Кожна пляма -> опукла оболонка (закриває світлі місця всередині карти) -> 4 кути
       (order_corners). Плями, що торкаються краю фото, пропускаємо: це шматки карт поза кадром.
    3. Шматки однієї карти склеюємо (_join_pieces).
    4. Верхні кути надійні: кольорова смуга заголовка йде на всю ширину кожної карти.
       Нижні можуть «з'їхати» (світлий низ карти схожий на стіл) - їх виправляє _fix_bottom
       за формою карти aspect = висота / ширина (88 / 63 мм).
    5. Шматок карти, що відпав від неї (центр усередині іншої, більшої карти), відкидаємо.
    """
    mask = card_mask(img, scale, chroma_thr, cool_thr, dark_thr, light_thr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    blobs = []  # точки оболонок плям, у пікселях повного фото
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cv2.contourArea(c) < min_area_frac * h * w / 10:
            continue
        if x == 0 or y == 0 or x + cw == w or y + ch == h:
            continue
        blobs.append(cv2.convexHull(c).reshape(-1, 2).astype(np.float32) / scale)
    blobs = _join_pieces(blobs, aspect, aspect_tol)
    quads = [
        _fix_bottom(order_corners(b), aspect, aspect_tol)
        for b in blobs
        if cv2.contourArea(b) >= min_area_frac * img.shape[0] * img.shape[1]
    ]
    return _drop_pieces(quads)


def _card_like(quad: Quad, aspect: float, tol: float) -> bool:
    """Висота / ширина близько aspect, низ такої ж ширини, як верх."""
    tl, tr, br, bl = quad
    width = float(np.linalg.norm(tr - tl))
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    bottom = float(np.linalg.norm(br - bl))
    return abs(height / width - aspect) <= tol * aspect and abs(bottom - width) <= tol * width


def _join_pieces(blobs: list, aspect: float, tol: float) -> list:
    """Склеїти карту, що розпалась на шматки (світла смуга поперек карти схожа на стіл).

    Пляма, не схожа на карту, склеюється з іншою, якщо разом вони вміщаються в одну звичайну
    карту: ширина як у карти (+-10 %), висота не більша за карту (+10 %). Розмір звичайної
    карти - медіана плям, схожих на карту. Низ склеєної карти потім добудує _fix_bottom.
    """
    sizes = [_size(b) for b in blobs if _card_like(order_corners(b), aspect, tol)]
    if not sizes:
        return blobs
    card_w, card_h = np.median(sizes, axis=0)
    blobs = list(blobs)
    joined = True
    while joined:
        joined = False
        pairs = [(i, j) for i in range(len(blobs)) for j in range(i + 1, len(blobs))]
        for i, j in pairs:
            a, b = blobs[i], blobs[j]
            if any(_card_like(order_corners(x), aspect, tol) for x in (a, b)):
                continue  # ціла карта не склеюється ні з чим
            union = cv2.convexHull(np.concatenate([a, b])).reshape(-1, 2)
            w, h = _size(union)
            if abs(w - card_w) <= 0.1 * card_w and h <= 1.1 * card_h:
                blobs = [x for k, x in enumerate(blobs) if k not in (i, j)] + [union]
                joined = True
                break
    return blobs


def _size(points: npt.NDArray) -> tuple[float, float]:
    """Ширина й висота (коротша й довша сторони) найменшого повернутого прямокутника."""
    _, (w, h), _ = cv2.minAreaRect(np.asarray(points, np.float32))
    return min(w, h), max(w, h)


def _fix_bottom(quad: Quad, aspect: float, tol: float) -> Quad:
    """Виправити нижні кути: верхній край надійний, а світлий низ карти маска часто «недобирає».

    - Форма не схожа на карту: низ будуємо від верхнього краю, перпендикуляром униз.
    - Схожа, але коротша за ширина * aspect: подовжуємо бічні сторони до цієї довжини
      (кожну у своєму напрямку, щоб зберегти перспективу).
    """
    tl, tr, br, bl = quad
    width = float(np.linalg.norm(tr - tl))
    height = width * aspect
    if not _card_like(quad, aspect, tol):
        top = (tr - tl) / width
        down = np.array([-top[1], top[0]], np.float32)  # поворот на 90°: у кадрі y росте вниз
        return np.array([tl, tr, tr + down * height, tl + down * height], np.float32)
    left, right = bl - tl, br - tr
    if (np.linalg.norm(left) + np.linalg.norm(right)) / 2 >= height:
        return quad
    bl = tl + left / np.linalg.norm(left) * height
    br = tr + right / np.linalg.norm(right) * height
    return np.array([tl, tr, br, bl], np.float32)


def _drop_pieces(quads: list[Quad]) -> list[Quad]:
    areas = [cv2.contourArea(q) for q in quads]
    keep = []
    for i, q in enumerate(quads):
        center = tuple(float(v) for v in q.mean(0))
        inside_bigger = any(
            areas[j] > areas[i] and cv2.pointPolygonTest(quads[j], center, False) >= 0
            for j in range(len(quads))
            if j != i
        )
        if not inside_bigger:
            keep.append(q)
    return keep


def card_mask(
    img: Image,
    scale: float = 0.25,
    chroma_thr: float = 9.0,
    cool_thr: float = 4.0,
    dark_thr: float = 110.0,
    light_thr: float = 205.0,
) -> Image:
    """Маска «карта, не стіл» на зменшеному фото (0 / 255)."""
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    edge = max(small.shape[0] // 75, 2)
    table = np.concatenate([lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3)])
    a0, b0 = np.median(table[:, 1]), np.median(table[:, 2])
    L, a, b = lab[..., 0], lab[..., 1] - a0, lab[..., 2] - b0
    card = (
        (np.hypot(a, b) > chroma_thr)
        | (a < -cool_thr)
        | (b < -cool_thr)
        | (L < dark_thr)
        | (L > light_thr)
    )
    mask = card.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def order_corners(points: npt.NDArray) -> Quad:
    """4 кути з точок контуру карти, у порядку TL, TR, BR, BL (карти стоять прямо, «догори»).

    Кут = найдальша точка в напрямку діагоналі: TL - найменше x + y, BR - найбільше x + y,
    TR - найменше y - x, BL - найбільше y - x. Працює і для 4 точок, і для всієї оболонки.
    """
    q = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    s, d = q.sum(1), np.diff(q, axis=1).ravel()  # x + y, y - x
    return np.array([q[s.argmin()], q[d.argmin()], q[s.argmax()], q[d.argmax()]], np.float32)


def sort_into_rows(quads: list[Quad]) -> list[list[Quad]]:
    """Розкласти карти по рядах (зверху вниз), у ряду - зліва направо.

    Новий ряд починається, коли центр карти нижчий за центр попередньої більш ніж на
    півкарти: так ряди розділяються навіть на трохи похилому фото.
    """
    if not quads:
        return []
    by_y = sorted(quads, key=lambda q: q[:, 1].mean())
    half_height = np.median([q[:, 1].max() - q[:, 1].min() for q in quads]) / 2
    rows: list[list[Quad]] = [[by_y[0]]]
    for q in by_y[1:]:
        if q[:, 1].mean() - rows[-1][-1][:, 1].mean() > half_height:
            rows.append([])
        rows[-1].append(q)
    return [sorted(r, key=lambda q: q[:, 0].mean()) for r in rows]


def warp_card(img: Image, quad: Quad, size_mm: tuple[float, float], px_per_mm: float) -> Image:
    """Вирізати карту за 4 кутами й вирівняти до size_mm (ширина, висота) з px_per_mm."""
    w = int(round(size_mm[0] * px_per_mm))
    h = int(round(size_mm[1] * px_per_mm))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(order_corners(quad), dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR)
