"""Розпізнавання номера: шаблони символів (без зовнішніх залежностей) та, за наявності, Tesseract."""
from __future__ import annotations

import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import imgproc as ip, scene, segmentation as seg

TEMPLATE_SIZE = (32, 48)               # ширина x висота нормованого символа
FORMAT = "LLDDDDLL"                    # літери на позиціях 1-2 і 7-8, цифри на 3-6
_LETTER_FIX = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G"}      # типові плутанини OCR
_DIGIT_FIX = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "B": "8", "S": "5", "Z": "2", "G": "6", "T": "7"}
HAS_TESSERACT = shutil.which("tesseract") is not None


def _render_glyph(ch: str) -> np.ndarray:
    font = ImageFont.truetype(str(scene.FONT_PATH), 120)
    img = Image.new("L", (160, 180), 0)
    d = ImageDraw.Draw(img)
    d.text((80, 90), ch, font=font, fill=255, anchor="mm")
    arr = np.asarray(img)
    ys, xs = np.nonzero(arr > 127)
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalize_glyph(binary_crop: np.ndarray) -> np.ndarray:
    """Масштабування символа до TEMPLATE_SIZE зі збереженням пропорцій (вирівнювання по центру)."""
    h, w = binary_crop.shape
    scale = min(TEMPLATE_SIZE[0] / w, TEMPLATE_SIZE[1] / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(binary_crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((TEMPLATE_SIZE[1], TEMPLATE_SIZE[0]), np.uint8)
    ox, oy = (TEMPLATE_SIZE[0] - nw) // 2, (TEMPLATE_SIZE[1] - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return canvas


_TEMPLATES: Dict[str, np.ndarray] = {}


def templates() -> Dict[str, np.ndarray]:
    """Шаблони для літер і цифр, що застосовуються у номерах (кешуються)."""
    if not _TEMPLATES:
        for ch in scene.LETTERS + scene.DIGITS:
            _TEMPLATES[ch] = normalize_glyph(_render_glyph(ch)).astype(np.float32)
    return _TEMPLATES


def match_char(glyph: np.ndarray, alphabet: str) -> Tuple[str, float]:
    """Найкращий шаблон за нормованою крос-кореляцією."""
    g = normalize_glyph(glyph).astype(np.float32)
    best, score = "?", -1.0
    for ch in alphabet:
        r = float(cv2.matchTemplate(g, templates()[ch], cv2.TM_CCOEFF_NORMED)[0, 0])
        if r > score:
            best, score = ch, r
    return best, score


def prepare_binary(rectified_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Сірий -> CLAHE -> Оцу -> відкриття/закриття. Повертає (сірий після CLAHE, маска символів, поріг)."""
    gray = ip.clahe(ip.to_gray(rectified_bgr), clip=2.0, grid=4)
    mask, t = seg.binarize_dark_on_light(cv2.GaussianBlur(gray, (3, 3), 0))
    return gray, seg.clean_mask(mask), t


def recognize_template(rectified_bgr: np.ndarray) -> Dict[str, object]:
    """Розпізнавання: сегментація символів + шаблони з обмеженням алфавіту за позицією у форматі."""
    gray, mask, t = prepare_binary(rectified_bgr)
    boxes = seg.find_characters(mask)
    text, scores = "", []
    if len(boxes) == len(FORMAT):
        for (x, y, w, h), kind in zip(boxes, FORMAT):
            ch, sc = match_char(mask[y:y + h, x:x + w], scene.LETTERS if kind == "L" else scene.DIGITS)
            text += ch
            scores.append(sc)
    return {"text": text, "boxes": boxes, "scores": scores, "mask": mask, "gray": gray, "threshold": t}


def apply_format(raw: str) -> str:
    """Виправлення типових плутанин OCR за форматом «LLDDDDLL»; зайві символи відкидаються."""
    raw = "".join(c for c in raw.upper() if c.isalnum())
    if len(raw) != len(FORMAT):
        return raw
    out = []
    for ch, kind in zip(raw, FORMAT):
        if kind == "L" and ch.isdigit():
            ch = _LETTER_FIX.get(ch, ch)
        elif kind == "D" and not ch.isdigit():
            ch = _DIGIT_FIX.get(ch, ch)
        out.append(ch)
    return "".join(out)


def recognize_tesseract(rectified_bgr: np.ndarray) -> Optional[str]:
    """Розпізнавання через Tesseract (--psm 7, білий список символів). None, якщо Tesseract недоступний."""
    if not HAS_TESSERACT:
        return None
    import pytesseract
    gray, mask, _ = prepare_binary(rectified_bgr)
    x0, y0, x1, y1 = seg.text_zone(mask.shape)
    img = 255 - mask[y0:y1, x0:x1]                       # чорний текст на білому тлі
    img = cv2.copyMakeBorder(img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    cfg = "--psm 7 -c tessedit_char_whitelist=ABCEHIKMOPTX0123456789"
    return apply_format(pytesseract.image_to_string(img, config=cfg))
