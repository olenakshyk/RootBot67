"""Еталон дошки: вирівняне зображення з відомим масштабом (docs/vision.md -> V1).

Система координат еталона: піксель (u, v) відповідає точці дошки (u / px_per_mm, v / px_per_mm) мм,
початок (0, 0) — лівий верхній кут знімка.

Орієнтація: лого ROOT праворуч угорі, доріжка рахунку внизу (X праворуч, Y донизу) — так само,
як задані центри галявин у config/maps/autumn.yaml. SIFT не зважає на поворот, тож еталон, знятий
повернутим на 180°, дошку знайде, але галявини мовчки з'їдуть у дзеркальні місця
(x' = 570 - x, y' = 440 - y). Найнадійніше робити еталон з того самого фото, що й центри галявин
(root_materials/root_board_photo/IMG_20261106_114643.jpg), у тій самій орієнтації.
Для фото під кутом (warp_to_board) орієнтацію задає порядок 4 кутів, а не поворот фото.
Кути або задає людина, або їх знаходить find_corners — найбільший опуклий чотирикутник,
світліший за темний стіл.
"""

import cv2
import numpy as np
import numpy.typing as npt

# find_corners: знімок зменшується до цієї ширини; дошка — пікселі з яскравістю (V у HSV)
# вище порогу
_SEARCH_WIDTH = 960
_MIN_BRIGHTNESS = 70
_MORPH_KERNEL = 15  # px зменшеного знімка: закриває дірки в малюнку дошки, прибирає плями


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


def find_corners(image: np.ndarray) -> Corners | None:
    """Кути дошки на знімку (TL, TR, BR, BL) або None, якщо чотирикутника не знайдено.

    1. знімок зменшується до _SEARCH_WIDTH; маска — пікселі, світліші за _MIN_BRIGHTNESS
       (дошка світла, стіл темний);
    2. морфологічне закриття й відкриття заповнюють малюнок дошки й прибирають дрібні плями;
    3. з п'яти найбільших контурів береться перший, чию опуклу оболонку approxPolyDP спрощує
       до 4 вершин (допуск 1–8 % периметра, від меншого до більшого).

    Порядок кутів — за положенням на знімку (order_corners): TL — найближчий до лівого верхнього
    кута знімка. Орієнтацію еталона (лого ROOT праворуч угорі) тоді задає поворот самого фото.
    """
    scale = _SEARCH_WIDTH / image.shape[1]
    small = cv2.resize(image, (_SEARCH_WIDTH, int(round(image.shape[0] * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2] if small.ndim == 3 else small
    mask = (gray > _MIN_BRIGHTNESS).astype(np.uint8)
    kernel = np.ones((_MORPH_KERNEL, _MORPH_KERNEL), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(contour)
        for eps in np.linspace(0.01, 0.08, 15):
            approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                return order_corners(approx.reshape(4, 2) / scale)
    return None
