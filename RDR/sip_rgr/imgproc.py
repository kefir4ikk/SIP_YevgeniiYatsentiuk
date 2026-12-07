"""Попередня обробка та фільтрація зображень: колірні простори, LUT, еквалізація, шум, фільтри, MSE/PSNR, 2D-ШПФ."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import cv2
import numpy as np
from scipy import fft as sfft
from scipy import signal


# ---------------------------------------------------------------- колірні простори та канали
def split_channels(bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Канали R, G, B, H, S, V та L*, a*, b* (CIELab, 8-бітне подання OpenCV)."""
    b, g, r = cv2.split(bgr)
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    l_, a_, b_ = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    return {"R": r, "G": g, "B": b, "H": h, "S": s, "V": v, "L*": l_, "a*": a_, "b*": b_}


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """Яскравість Y = 0,299 R + 0,587 G + 0,114 B."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------- амплітудні перетворення
def gamma_lut(gamma: float) -> np.ndarray:
    """Таблиця перетворення s = 255 (r/255)^gamma для всіх 256 рівнів."""
    return np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).round().astype(np.uint8)


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return cv2.LUT(img, lut)


def histogram_cdf(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Гістограма (256 бінів) і нормована кумулятивна функція розподілу."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    return hist, np.cumsum(hist) / hist.sum()


def equalize(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Власна глобальна еквалізація: s_k = round(255 (cdf_k - cdf_min)/(1 - cdf_min)). Повертає (результат, LUT)."""
    hist, cdf = histogram_cdf(gray)
    cdf_min = cdf[hist > 0][0]
    lut = np.clip(np.round(255.0 * (cdf - cdf_min) / (1.0 - cdf_min)), 0, 255).astype(np.uint8)
    return lut[gray], lut


def clahe(gray: np.ndarray, clip: float = 3.0, grid: int = 8) -> np.ndarray:
    """Адаптивна еквалізація з обмеженням контрасту."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


def contrast_metrics(gray: np.ndarray) -> Dict[str, float]:
    """Середня яскравість, СКЗ-контраст (σ) та ентропія гістограми, біт."""
    hist, _ = histogram_cdf(gray)
    p = hist[hist > 0] / hist.sum()
    return {"mean": float(gray.mean()), "std": float(gray.std()), "entropy": float(-(p * np.log2(p)).sum()),
            "min": int(gray.min()), "max": int(gray.max())}


# ---------------------------------------------------------------- моделі шуму
def add_gaussian_noise(gray: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(gray.astype(np.float64) + rng.normal(0.0, sigma, gray.shape), 0, 255).astype(np.uint8)


def add_salt_pepper(gray: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
    """Імпульсний шум: частка prob пікселів стає 0 або 255 з однаковою ймовірністю."""
    out = gray.copy()
    r = rng.random(gray.shape)
    out[r < prob / 2] = 0
    out[(r >= prob / 2) & (r < prob)] = 255
    return out


# ---------------------------------------------------------------- фільтри та метрики
def mse(ref: np.ndarray, test: np.ndarray) -> float:
    d = ref.astype(np.float64) - test.astype(np.float64)
    return float(np.mean(d * d))


def psnr(ref: np.ndarray, test: np.ndarray, peak: float = 255.0) -> float:
    m = mse(ref, test)
    return float("inf") if m == 0 else float(10.0 * np.log10(peak ** 2 / m))


def psnr_affine(ref: np.ndarray, test: np.ndarray) -> float:
    """PSNR після лінійної радіометричної підгонки test -> a·test + b (МНК): усуває різницю освітлення та гамми."""
    t = test.astype(np.float64).ravel()
    a, b = np.polyfit(t, ref.astype(np.float64).ravel(), 1)
    fitted = np.clip(a * test.astype(np.float64) + b, 0, 255)
    return psnr(ref, fitted)


FILTERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Усереднювальний 5×5": lambda g: cv2.blur(g, (5, 5)),
    "Гаусівський 5×5, σ=1,2": lambda g: cv2.GaussianBlur(g, (5, 5), 1.2),
    "Медіанний 5×5": lambda g: cv2.medianBlur(g, 5),
    "Білатеральний d=9, 75/75": lambda g: cv2.bilateralFilter(g, 9, 75, 75),
}


def convolve2d_direct(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Лінійна 2D-згортка (формула (2.1)) з нульовим доповненням; результат того ж розміру."""
    return signal.convolve2d(img.astype(np.float64), kernel, mode="same", boundary="fill")


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


# ---------------------------------------------------------------- частотна фільтрація
def freq_grid(shape: Tuple[int, int]) -> np.ndarray:
    """Відстань D(u,v) від центра зсунутого спектра, пікселі."""
    rows, cols = shape
    v = np.arange(rows) - rows // 2
    u = np.arange(cols) - cols // 2
    return np.sqrt(v[:, None] ** 2 + u[None, :] ** 2)


def gaussian_lowpass(shape: Tuple[int, int], d0: float) -> np.ndarray:
    """ГФНЧ: H = exp(-D^2 / (2 D0^2))."""
    return np.exp(-(freq_grid(shape) ** 2) / (2.0 * d0 ** 2))


def gaussian_highpass(shape: Tuple[int, int], d0: float) -> np.ndarray:
    return 1.0 - gaussian_lowpass(shape, d0)


def ideal_lowpass(shape: Tuple[int, int], d0: float) -> np.ndarray:
    return (freq_grid(shape) <= d0).astype(np.float64)


def frequency_filter(gray: np.ndarray, mask_fn: Callable[[Tuple[int, int], float], np.ndarray], d0: float,
                     pad: bool = True) -> np.ndarray:
    """Фільтрація в частотній області. З pad=True зображення доповнюється нулями до подвійного розміру
    (проти кругової згортки та «загортання» країв), потім результат обрізається."""
    rows, cols = gray.shape
    P, Q = (sfft.next_fast_len(2 * rows), sfft.next_fast_len(2 * cols)) if pad else (rows, cols)
    f = np.zeros((P, Q))
    f[:rows, :cols] = gray
    spec = np.fft.fftshift(sfft.fft2(f))
    h = mask_fn((P, Q), d0)
    out = np.real(sfft.ifft2(np.fft.ifftshift(spec * h)))[:rows, :cols]
    return np.clip(out, 0, 255)


def log_spectrum(gray: np.ndarray) -> np.ndarray:
    """log(1 + |F|) центрованого спектра, нормований до 0…1 — для візуалізації."""
    spec = np.fft.fftshift(sfft.fft2(gray.astype(np.float64)))
    mag = np.log1p(np.abs(spec))
    return (mag - mag.min()) / (mag.max() - mag.min())


def circular_vs_linear(gray: np.ndarray, kernel: np.ndarray) -> Dict[str, float]:
    """Різниця між лінійною згорткою та результатом множення спектрів: без доповнення (кругова згортка) і з ним."""
    rows, cols = gray.shape
    kh, kw = kernel.shape
    lin = signal.convolve2d(gray.astype(float), kernel, mode="full")
    # кругова: той самий розмір, що й зображення
    k_pad = np.zeros_like(gray, dtype=float)
    k_pad[:kh, :kw] = kernel
    circ = np.real(sfft.ifft2(sfft.fft2(gray.astype(float)) * sfft.fft2(k_pad)))
    lin_same_origin = lin[:rows, :cols]
    # з доповненням до (rows+kh-1, cols+kw-1) множення спектрів дає точну лінійну згортку
    P, Q = rows + kh - 1, cols + kw - 1
    exact = np.real(sfft.ifft2(sfft.fft2(gray.astype(float), (P, Q)) * sfft.fft2(kernel, (P, Q))))
    return {"max_err_circular": float(np.max(np.abs(circ - lin_same_origin))),
            "max_err_padded": float(np.max(np.abs(exact - lin)))}
