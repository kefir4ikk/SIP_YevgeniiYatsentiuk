"""Сегментація та аналіз меж: поріг Оцу, морфологія масок, виділення символів, оператори Собеля, Шарра, Кенні."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np


def otsu_threshold(gray: np.ndarray) -> int:
    """Поріг Оцу: t* = argmax σ_b²(t), де σ_b² = ω0 ω1 (μ0 - μ1)². Власна реалізація за гістограмою."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega))
    sigma_b[~np.isfinite(sigma_b)] = 0.0
    return int(np.argmax(sigma_b))


def binarize_dark_on_light(gray: np.ndarray) -> Tuple[np.ndarray, int]:
    """Символи (темні) -> 255. Поріг за Оцу, bin = gray <= t."""
    t = otsu_threshold(gray)
    return np.where(gray <= t, 255, 0).astype(np.uint8), t


def clean_mask(binary: np.ndarray, open_size: int = 3, close_size: int = 3) -> np.ndarray:
    """Відкриття (видаляє дрібні плями) та закриття (заповнює розриви в штрихах)."""
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
    return cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)


def text_zone(shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Область символів у випрямленому знаку: без синьої смуги ліворуч і рамки (x0, y0, x1, y1)."""
    h, w = shape[:2]
    return int(0.135 * w), int(0.10 * h), int(0.985 * w), int(0.90 * h)


def _split_merged(mask: np.ndarray, box: Tuple[int, int, int, int], parts: int) -> List[Tuple[int, int, int, int]]:
    """Розділення зліплених символів: розрізи в мінімумах вертикальної проєкції біля рівних частин ширини."""
    x, y, w, h = box
    profile = (mask[y:y + h, x:x + w] > 0).sum(axis=0)
    cuts = [0]
    for i in range(1, parts):
        centre = int(round(i * w / parts))
        lo, hi = max(cuts[-1] + 1, centre - w // (4 * parts)), min(w - 1, centre + w // (4 * parts))
        cuts.append(lo + int(np.argmin(profile[lo:hi + 1])))
    cuts.append(w)
    out = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        part = mask[y:y + h, x + c0:x + c1] > 0
        rows = np.flatnonzero(part.any(axis=1))
        cols = np.flatnonzero(part.any(axis=0))
        if rows.size and cols.size:
            out.append((x + c0 + int(cols[0]), y + int(rows[0]), int(cols[-1] - cols[0] + 1),
                        int(rows[-1] - rows[0] + 1)))
    return out


def find_characters(mask: np.ndarray, expected: int = 8) -> List[Tuple[int, int, int, int]]:
    """Зв'язні компоненти -> рамки символів (x, y, w, h), відібрані за висотою та пропорціями, зліва направо.

    Компоненти, ширші за 1,55 типової ширини символа (медіана одиночних), вважаються k зліпленими символами
    (k = round(w / w_nom)) і розділяються за мінімумами проєкції."""
    x0, y0, x1, y1 = text_zone(mask.shape)
    zone = np.zeros_like(mask)
    zone[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    n, _, stats, _ = cv2.connectedComponentsWithStats(zone, connectivity=8)
    h_plate = mask.shape[0]
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 0.35 * h_plate <= h <= 0.85 * h_plate and 0.12 <= w / h <= 3.5 and area > 0.15 * w * h:
            cand.append((int(x), int(y), int(w), int(h)))
    singles = [w for (_, _, w, h) in cand if w / h < 1.0 and w / h > 0.4]
    w_nom = float(np.median(singles)) if singles else 0.75 * float(np.median([h for (_, _, _, h) in cand] or [h_plate / 2]))
    boxes: List[Tuple[int, int, int, int]] = []
    for (x, y, w, h) in cand:
        parts = int(round(w / w_nom)) if w > 1.55 * w_nom else 1
        boxes.extend(_split_merged(zone, (x, y, w, h), parts) if parts > 1 else [(x, y, w, h)])
    boxes.sort(key=lambda b: b[0])
    return boxes


# ---------------------------------------------------------------- межі
PRE_BLUR = ((5, 5), 1.2)          # однакове попереднє згладжування для всіх трьох операторів


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, PRE_BLUR[0], PRE_BLUR[1])
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def scharr_magnitude(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, PRE_BLUR[0], PRE_BLUR[1])
    gx = cv2.Scharr(g, cv2.CV_64F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_64F, 0, 1)
    return np.hypot(gx, gy)


def threshold_magnitude(mag: np.ndarray, rel: float = 0.25) -> np.ndarray:
    """Бінаризація карти градієнта за часткою максимуму."""
    return (mag >= rel * mag.max()).astype(np.uint8) * 255


def canny(gray: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    """Кенні з порогами за Оцу (high = t_Otsu, low = 0,5 high), якщо вони не задані."""
    g = cv2.GaussianBlur(gray, PRE_BLUR[0], PRE_BLUR[1])
    if high is None:
        high = float(otsu_threshold(g))
    if low is None:
        low = 0.5 * high
    return cv2.Canny(g, low, high, L2gradient=True)


def edge_scores(pred: np.ndarray, truth: np.ndarray, tol: int = 1) -> Dict[str, float]:
    """Точність, повнота та F1 із допуском tol пікселів за істинною картою меж."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    truth_d = cv2.dilate(truth, k) > 0
    pred_d = cv2.dilate(pred, k) > 0
    p, t = pred > 0, truth > 0
    prec = float((p & truth_d).sum() / max(p.sum(), 1))
    rec = float((t & pred_d).sum() / max(t.sum(), 1))
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1, "edge_pixels": int(p.sum())}


def true_edges(glyph_mask: np.ndarray) -> np.ndarray:
    """Істинні межі символів — морфологічний градієнт маски, відомої з генератора знака."""
    m = (glyph_mask > 127).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, k)
