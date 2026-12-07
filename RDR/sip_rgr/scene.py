"""Генерація тестових даних частини 2: еталонний номерний знак, перспективна сцена та спотворення.

Реальних фотографій у складі роботи немає: сцена синтезується з відомою геометрією, тому для неї
доступні істинні кути знака, істинні межі символів і чисте зображення для обчислення MSE/PSNR."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

LETTERS = "ABCEHIKMOPTX"          # літери, що використовуються на українських номерах
DIGITS = "0123456789"
FONT_PATH = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono-Bold.ttf"   # моноширинний: рівні комірки символів; є в будь-якій установці matplotlib


@dataclass
class Plate:
    """Еталонний знак: зображення, маска символів і текст."""

    image: np.ndarray          # BGR, uint8
    glyph_mask: np.ndarray     # 255 у пікселях символів
    text: str                  # наприклад "AX7305CE"
    char_boxes: list           # (x, y, w, h) кожного символа


@dataclass
class Scene:
    """Синтетична сцена з відомою розміткою."""

    image: np.ndarray          # спотворена сцена, BGR
    clean: np.ndarray          # сцена без шуму й розмиття
    corners: np.ndarray        # істинні кути знака: ЛВ, ПВ, ПН, ЛН (4 x 2)
    plate: Plate
    params: dict


def random_text(rng: random.Random) -> str:
    """Формат «AA 1234 BB» без пробілів."""
    return ("".join(rng.choice(LETTERS) for _ in range(2)) + "".join(rng.choice(DIGITS) for _ in range(4))
            + "".join(rng.choice(LETTERS) for _ in range(2)))


def make_plate(text: str, size: Tuple[int, int] = config.PLATE_SIZE) -> Plate:
    """Знак білого кольору з чорною рамкою, синьою смугою «UA» ліворуч і вісьмома символами."""
    w, h = size
    scale = 3                                       # малюємо у 3-кратному розмірі та зменшуємо: гладкі краї
    W, H = w * scale, h * scale
    img = Image.new("RGB", (W, H), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((2, 2, W - 3, H - 3), radius=14 * scale // 2, outline=(20, 20, 20), width=5 * scale // 2)
    strip = int(0.115 * W)
    d.rounded_rectangle((8, 8, strip, H - 9), radius=10, fill=(0, 56, 168))
    small = ImageFont.truetype(str(FONT_PATH), int(0.2 * H))
    d.text((strip / 2 + 4, 0.76 * H), "UA", font=small, fill=(255, 255, 255), anchor="mm")
    font = ImageFont.truetype(str(FONT_PATH), int(0.66 * H))
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    # положення символів: «AA 1234 BB» — групи 2 + 4 + 2 з проміжками між ними
    x0, x1 = strip + 0.04 * W, W - 0.035 * W
    gaps = (0.03 * W, 0.03 * W)
    n_chars = 8
    cell = (x1 - x0 - sum(gaps)) / n_chars
    boxes = []
    x = x0
    for i, ch in enumerate(text):
        cx = x + cell / 2
        d.text((cx, 0.52 * H), ch, font=font, fill=(15, 15, 15), anchor="mm")
        md.text((cx, 0.52 * H), ch, font=font, fill=255, anchor="mm")
        bx = md.textbbox((cx, 0.52 * H), ch, font=font, anchor="mm")
        boxes.append(tuple(int(v / scale) for v in (bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1])))
        x += cell + (gaps[0] if i in (1, 5) else 0)
    out = cv2.resize(np.asarray(img)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA)
    gm = cv2.resize(np.asarray(mask), (w, h), interpolation=cv2.INTER_AREA)
    return Plate(np.ascontiguousarray(out), gm, text, boxes)


def projected_quad(plate_w: float, plate_h: float, yaw_deg: float, pitch_deg: float, roll_deg: float,
                   focal: float, center: Tuple[float, float], distance: float) -> np.ndarray:
    """Проєкція прямокутника знака, повернутого у просторі, на площину зображення (камера-обскура)."""
    hw, hh = plate_w / 2.0, plate_h / 2.0
    pts = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], dtype=float)
    ay, ap, ar = np.radians([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rx = np.array([[1, 0, 0], [0, np.cos(ap), -np.sin(ap)], [0, np.sin(ap), np.cos(ap)]])
    rz = np.array([[np.cos(ar), -np.sin(ar), 0], [np.sin(ar), np.cos(ar), 0], [0, 0, 1]])
    cam = pts @ (rz @ rx @ ry).T
    cam[:, 2] += distance
    return np.column_stack((focal * cam[:, 0] / cam[:, 2] + center[0], focal * cam[:, 1] / cam[:, 2] + center[1]))


def _background(size: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Стіна з градієнтом, асфальт і кузов автомобіля (спрощена геометрія)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.float32)
    img[:] = (150, 160, 150)                                    # стіна
    img *= (0.85 + 0.25 * (yy / h))[..., None]
    img[int(0.82 * h):] = (70, 72, 74)                          # асфальт
    cv2.rectangle(img, (int(0.12 * w), int(0.18 * h)), (int(0.88 * w), int(0.80 * h)), (55, 38, 30), -1)   # кузов (синьо-сірий BGR)
    cv2.rectangle(img, (int(0.12 * w), int(0.60 * h)), (int(0.88 * w), int(0.80 * h)), (85, 70, 60), -1)   # бампер
    for cx in (0.24, 0.76):                                     # фари
        cv2.ellipse(img, (int(cx * w), int(0.46 * h)), (int(0.07 * w), int(0.045 * h)), 0, 0, 360, (200, 215, 225), -1)
    cv2.rectangle(img, (int(0.40 * w), int(0.70 * h)), (int(0.60 * w), int(0.76 * h)), (30, 30, 30), -1)   # решітка
    img += rng.normal(0, 1.2, img.shape)
    return img


def make_scene(text: str = "AX7305CE", yaw: float = 28.0, pitch: float = 6.0, roll: float = 3.0,
               noise_sigma: float = 8.0, blur_sigma: float = 1.0, gamma: float = 1.6, seed: int = config.SEED,
               size: Tuple[int, int] = config.SCENE_SIZE) -> Scene:
    """Сцена: знак на бампері, перспектива (yaw/pitch/roll), нерівномірне освітлення, гамма, розмиття та шум."""
    rng = np.random.default_rng(seed)
    plate = make_plate(text)
    w, h = size
    quad = projected_quad(plate_w=520.0, plate_h=112.0, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll,
                          focal=1500.0, center=(0.5 * w + 20, 0.66 * h), distance=2300.0)
    bg = _background(size, rng)
    src = np.float32([[0, 0], [plate.image.shape[1], 0], [plate.image.shape[1], plate.image.shape[0]],
                      [0, plate.image.shape[0]]])
    homog = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    warped = cv2.warpPerspective(plate.image, homog, size, flags=cv2.INTER_LINEAR)
    cover = cv2.warpPerspective(np.full(plate.image.shape[:2], 255, np.uint8), homog, size, flags=cv2.INTER_LINEAR)
    alpha = (cover.astype(np.float32) / 255.0)[..., None]
    clean = bg * (1 - alpha) + warped.astype(np.float32) * alpha
    clean = np.clip(clean, 0, 255)

    # освітлення: плавний діагональний градієнт + віньєтка; потім гамма-затемнення
    yy, xx = np.mgrid[0:h, 0:w]
    light = 0.78 + 0.35 * (xx / w) - 0.10 * (yy / h)
    vign = 1.0 - 0.35 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    lit = np.clip(clean * (light * vign)[..., None], 0, 255)
    lit = 255.0 * (lit / 255.0) ** gamma
    clean_u8 = lit.astype(np.uint8)
    blurred = cv2.GaussianBlur(lit, (0, 0), blur_sigma) if blur_sigma > 0 else lit
    noisy = np.clip(blurred + rng.normal(0, noise_sigma, lit.shape), 0, 255).astype(np.uint8)
    return Scene(noisy, clean_u8, quad.astype(np.float64), plate,
                 dict(yaw=yaw, pitch=pitch, roll=roll, noise_sigma=noise_sigma, blur_sigma=blur_sigma, gamma=gamma))


def save_scene(scene: Scene, directory: Path = config.DATA_DIR) -> Path:
    directory.mkdir(exist_ok=True)
    cv2.imwrite(str(directory / "test_scene.png"), scene.image)
    cv2.imwrite(str(directory / "test_scene_clean.png"), scene.clean)
    cv2.imwrite(str(directory / "plate_reference.png"), scene.plate.image)
    return directory / "test_scene.png"
