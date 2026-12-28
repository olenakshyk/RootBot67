"""Еталон дошки: вирівняне зображення з відомим масштабом (docs/vision.md -> V1).

Система координат еталона: піксель (u, v) відповідає точці дошки (u / px_per_mm, v / px_per_mm) мм,
початок (0, 0) — лівий верхній кут знімка.

Орієнтація: лого ROOT праворуч угорі, доріжка рахунку внизу (X праворуч, Y донизу) — так само,
як задані центри галявин у config/maps/autumn.yaml. SIFT не зважає на поворот, тож еталон, знятий
повернутим на 180°, дошку знайде, але галявини мовчки з'їдуть у дзеркальні місця
(x' = 570 - x, y' = 440 - y). Найнадійніше робити еталон з того самого фото, що й центри галявин
(root_materials/root_board_photo/IMG_20261106_114643.jpg), у тій самій орієнтації.
Для фото під кутом (warp_to_board) орієнтацію задає порядок 4 кутів, а не поворот фото.
Кути або задає людина, або їх знаходить find_corners — чотирикутник з пропорціями дошки,
світліший за темний стіл; тоді орієнтацію задає поворот фото.
"""

import cv2
import numpy as np
import numpy.typing as npt


def to_scale(img: np.ndarray, size_mm: tuple[float, float], px_per_mm: float) -> np.ndarray:
    """Змінює розмір знімка так, щоб на 1 мм дошки size_mm (ширина, висота) було px_per_mm пікселів.

    Знімок має вже бути вирівняний (строго зверху, обрізаний по краях дошки).
    INTER_AREA — усереднення пікселів, найкраще для зменшення (без «драбинок» і муару).
    """
    w = int(round(size_mm[0] * px_per_mm))
    h = int(round(size_mm[1] * px_per_mm))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


Corners = list[tuple[float, float]]


def warp_to_board(
    img: np.ndarray, corners_px: Corners, size_mm: tuple[float, float], px_per_mm: float
) -> np.ndarray:
    """Фото дошки під кутом -> вид строго зверху, обрізаний по краях, з масштабом px_per_mm.

    corners_px — 4 кути дошки на фото по порядку (0, 0) -> (W, 0) -> (W, H) -> (0, H), тобто
    лівий верхній, правий верхній (біля лого ROOT), правий нижній, лівий нижній. Порядок кутів
    і задає орієнтацію еталона, тож фото може бути повернуте як завгодно.
    """
    src = np.float32(corners_px)
    # Спершу розтягуємо в прямокутник приблизно того розміру, який дошка має на фото,
    # а вже потім зменшуємо to_scale (INTER_AREA): warpPerspective вміє лише інтерполяцію,
    # і одразу зменшене в кілька разів фото вийшло б з муаром.
    w = round(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    h = round(w * size_mm[1] / size_mm[0])
    rect = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    straight = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, rect), (w, h))
    return to_scale(straight, size_mm, px_per_mm)


def order_corners(points: npt.ArrayLike) -> Corners:
    """4 точки в будь-якому порядку -> TL, TR, BR, BL у координатах знімка.

    TL має найменшу суму x + y, BR — найбільшу; TR — найменшу різницю y - x, BL — найбільшу.
    """
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    s, d = p.sum(axis=1), np.diff(p, axis=1).ravel()
    ordered = (p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()])
    return [(float(x), float(y)) for x, y in ordered]


def find_corners(
    image: np.ndarray,
    size_mm: tuple[float, float],
    *,
    search_width: int,
    min_brightness: int,
    max_brightness: int,
    brightness_step: int,
    morph_kernel: int,
    min_area_share: float,
    max_aspect_error: float,
    min_fill: float,
) -> Corners | None:
    """Кути дошки size_mm на знімку (TL, TR, BR, BL) або None, якщо дошку не вдалося відокремити.

    1. знімок зменшується до search_width;
    2. для кожного порогу яскравості (V у HSV) від min_brightness до max_brightness маска —
       пікселі, світліші за поріг; морфологічне закриття й відкриття заповнюють малюнок дошки
       й прибирають дрібні плями. Порогів кілька, бо яскравість стола на різних фото різна;
    3. контур, що торкається краю знімка (підлога, стіл, обрізана дошка) або менший за
       min_area_share знімка, відкидається; опуклу оболонку решти approxPolyDP спрощує до 4 вершин
       (допуск 1–8 % периметра, від меншого до більшого);
    4. чотирикутник має бути схожий на дошку: співвідношення сторін (_aspect_error) і збіг
       з контуром (_fill). З усіх порогів береться той, що збігається з контуром найкраще.

    Порядок кутів — за положенням на знімку (order_corners): TL — найближчий до лівого верхнього
    кута знімка. Орієнтацію еталона (лого ROOT праворуч угорі) тоді задає поворот самого фото.
    """
    scale = search_width / image.shape[1]
    small = cv2.resize(image, (search_width, int(round(image.shape[0] * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2] if small.ndim == 3 else small
    kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
    h, w = gray.shape
    best, best_fill = None, min_fill
    for threshold in range(min_brightness, max_brightness + 1, brightness_step):
        mask = (gray > threshold).astype(np.uint8)
        # Темна рамка на час морфології: інакше закриття приклеює до краю знімка дошку поруч з ним
        mask = cv2.copyMakeBorder(mask, *[morph_kernel] * 4, cv2.BORDER_CONSTANT, value=0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = mask[morph_kernel:-morph_kernel, morph_kernel:-morph_kernel]
        # CCOMP, а не EXTERNAL: дошка лежить усередині світлого кільця, якщо підлогу видно
        # з усіх боків стола. Контур без батька — зовнішня межа світлої плями, решта — дірки
        contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        outer = [c for i, c in enumerate(contours) if tree[0][i][3] < 0]
        for contour in outer:
            x, y, cw, ch = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x + cw == w or y + ch == h:
                continue
            if cv2.contourArea(contour) < min_area_share * w * h:
                continue
            quad = _to_quad(contour)
            if quad is None or _aspect_error(order_corners(quad), size_mm) > max_aspect_error:
                continue
            fill = _fill(contour, quad, (h, w))
            if fill >= best_fill:
                best, best_fill = quad, fill
    return None if best is None else order_corners(best / scale)


def _to_quad(contour: np.ndarray) -> np.ndarray | None:
    """Опукла оболонка контуру, спрощена до 4 вершин, або None."""
    hull = cv2.convexHull(contour)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def is_landscape(corners: Corners) -> bool:
    """Чи горизонтальні сторони чотирикутника (TL-TR і BL-BR) разом довші за вертикальні."""
    width, height = _side_sums(corners)
    return width > height


def _side_sums(corners: Corners) -> tuple[float, float]:
    tl, tr, br, bl = np.asarray(corners, dtype=np.float64)
    width = np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)
    height = np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
    return float(width), float(height)


def _aspect_error(corners: Corners, size_mm: tuple[float, float]) -> float:
    """На яку частку відношення довшої сторони до коротшої (середні протилежних) відрізняється
    від дошки size_mm. Дошка може бути повернута на 90°; різницю дає й перспектива."""
    sides = _side_sums(corners)
    return abs(max(sides) / max(min(sides), 1e-9) / (max(size_mm) / min(size_mm)) - 1)


def _fill(contour: np.ndarray, quad: np.ndarray, shape: tuple[int, int]) -> float:
    """Збіг контуру з чотирикутником: площа перетину / площа об'єднання (0..1)."""
    a = cv2.drawContours(np.zeros(shape, np.uint8), [contour], -1, 1, cv2.FILLED) > 0
    b = cv2.fillConvexPoly(np.zeros(shape, np.uint8), cv2.convexHull(quad), 1) > 0
    return float((a & b).sum() / (a | b).sum())
