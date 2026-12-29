"""Аугментація «під іншу камеру» для навчання детектора.

`patch_strong()` підміняє Albumentations в ultralytics на `camera_aug`: баланс білого, гамма, віньєтка, розмиття,
зменшення й збільшення, шум сенсора, JPEG. Рамки не змінюються, бо всі перетворення не просторові.
Викликати до `YOLO(...).train(...)`. Звідки взялося й що дає: ml/research/2026-11-05-detector-architectures.md (`e8_strong`).
"""
import random

import cv2
import numpy as np

import ultralytics.data.augment as UA
from ultralytics.utils import LOGGER


def camera_aug(im):
    """Photometric / sensor / ISP degradations on a BGR uint8 image (non-spatial, boxes unchanged)."""
    h, w = im.shape[:2]
    f = im.astype(np.float32) / 255.0
    if random.random() < 0.5:  # colour temperature + per-channel gains (white balance of another camera)
        t = random.uniform(-0.15, 0.15)
        g = np.array([1 - t, 1.0, 1 + t], np.float32) * np.random.uniform(0.92, 1.08, 3).astype(np.float32)
        f = f * g
    if random.random() < 0.4:  # gamma / tone curve
        f = np.clip(f, 0, 1) ** random.uniform(0.6, 1.6)
    if random.random() < 0.3:  # vignetting
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * random.uniform(0.3, 0.7), h * random.uniform(0.3, 0.7)
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (0.25 * (w * w + h * h))
        f = f * (1 - random.uniform(0.2, 0.5) * np.clip(r2, 0, 1.5))[..., None]
    im = np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8)
    r = random.random()
    if r < 0.2:  # motion blur
        k = random.choice([3, 5, 7, 9])
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1), (k, k))
        im = cv2.filter2D(im, -1, ker / max(ker.sum(), 1e-6))
    elif r < 0.35:  # defocus
        im = cv2.GaussianBlur(im, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.4:  # downscale-upscale: 720p / 1080p sensor seen at 1280 px
        s = random.uniform(0.35, 0.8)
        interp = random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST])
        small = cv2.resize(im, (max(8, int(w * s)), max(8, int(h * s))), interpolation=interp)
        im = cv2.resize(small, (w, h), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if random.random() < 0.3:  # sensor noise
        im = np.clip(im.astype(np.float32) + np.random.normal(0, random.uniform(2, 10), im.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.5:  # JPEG
        ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 90)])
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return im


class _Custom:
    def __call__(self, image):
        return {'image': camera_aug(image)}

    def __repr__(self):
        return 'camera_aug(wb/temp p.5, gamma p.4, vignette p.3, motion p.2|gauss p.15, down-up .35-.8 p.4, noise p.3, jpeg30-90 p.5)'


def patch_strong():
    def init(self, p=1.0):
        self.p, self.contains_spatial, self.transform = p, False, _Custom()
        LOGGER.info(f'albumentations(custom): {self.transform!r}')
    UA.Albumentations.__init__ = init
