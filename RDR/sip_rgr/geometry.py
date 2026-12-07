"""Геометричні перетворення: гомографія за чотирма точками (власний DLT + SVD), випрямлення знака, автопошук чотирикутника."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from . import config


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Упорядкування кутів: лівий верхній, правий верхній, правий нижній, лівий нижній."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Матриця H (3x3, h33 = 1) з умови dst ~ H·src для чотирьох пар точок.

    Кожна пара дає два лінійні рівняння відносно восьми невідомих; розв'язок — правий сингулярний
    вектор, що відповідає найменшому сингулярному числу матриці системи (метод DLT)."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.column_stack((pts, np.ones(len(pts)))) @ h.T
    return p[:, :2] / p[:, 2:3]


def rectify(image: np.ndarray, corners: np.ndarray, size: Tuple[int, int] = config.PLATE_SIZE,
            interpolation: int = cv2.INTER_LINEAR) -> Tuple[np.ndarray, np.ndarray]:
    """Випрямлення знака: H відображає кути знака на кути прямокутника size; warpPerspective виконує зворотне
    відображення для кожного пікселя результату. Повертає (випрямлене зображення, H)."""
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    hmat = dlt_homography(order_corners(corners), dst)
    return cv2.warpPerspective(image, hmat, (w, h), flags=interpolation), hmat


STRIP_FRACTION = 0.115      # частка ширини знака, яку займає синя смуга «UA» (темна, тому не потрапляє в «білу» область)


def find_plate_quad(bgr: np.ndarray, aspect: float = 520.0 / 112.0) -> Optional[np.ndarray]:
    """Автоматичний пошук знака: адаптивне вирівнювання -> Оцу -> контури -> опукла оболонка ->
    апроксимація чотирикутником -> відбір за площею та співвідношенням сторін.

    Біла область знака не містить темної синьої смуги, тому лівий край чотирикутника зсувається
    вліво на відому частку довжини верхньої та нижньої сторін."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.GaussianBlur(gray, (5, 5), 0))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))   # прибирає тонкі «відростки»
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 1e9
    img_area = bgr.shape[0] * bgr.shape[1]
    ext = STRIP_FRACTION / (1.0 - STRIP_FRACTION)
    for c in contours:
        hull = cv2.convexHull(c)
        if not 0.004 * img_area < cv2.contourArea(hull) < 0.25 * img_area:
            continue
        approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue
        quad = order_corners(approx.reshape(4, 2))
        quad[0] = quad[0] - ext * (quad[1] - quad[0])
        quad[3] = quad[3] - ext * (quad[2] - quad[3])
        top = np.linalg.norm(quad[1] - quad[0])
        bottom = np.linalg.norm(quad[2] - quad[3])
        left = np.linalg.norm(quad[3] - quad[0])
        right = np.linalg.norm(quad[2] - quad[1])
        score = abs(np.log(0.5 * (top + bottom) / max(0.5 * (left + right), 1e-6) / aspect))
        if score < best_score:
            best, best_score = quad, score
    return best if best is not None and best_score < 0.55 else None


def corner_error(a: np.ndarray, b: np.ndarray) -> float:
    """Середня евклідова відстань між відповідними кутами, пікселі."""
    return float(np.mean(np.linalg.norm(order_corners(a) - order_corners(b), axis=1)))
