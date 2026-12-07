"""Спектральний аналіз: ШПФ, віконні функції та метрики спектрального просочування."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal

WINDOWS = {
    "Прямокутне": "boxcar",
    "Ханна": "hann",
    "Хеммінга": "hamming",
    "Блекмена": "blackman",
}


def amplitude_spectrum(x: np.ndarray, fs: float, window: str = "boxcar",
                       nfft: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Однобічний амплітудний спектр з поправкою на когерентне підсилення вікна.

    Повертає (частоти, амплітуди); амплітуда гармоніки A відображається значенням A."""
    n = x.size
    w = signal.get_window(window, n, fftbins=True)
    nfft = nfft or n
    spec = np.fft.rfft(x * w, nfft)
    amp = np.abs(spec) * 2.0 / np.sum(w)
    return np.fft.rfftfreq(nfft, 1.0 / fs), amp


def window_metrics(name: str, n: int = 1024, pad: int = 1 << 16) -> Dict[str, float]:
    """Характеристики вікна: рівень найбільшого бічного пелюстка, ширина головної пелюстки,
    еквівалентна шумова смуга (ENBW) та когерентне підсилення."""
    w = signal.get_window(WINDOWS[name], n, fftbins=True)
    spec = np.abs(np.fft.rfft(w, pad))
    spec /= spec[0]
    db = 20 * np.log10(np.maximum(spec, 1e-14))
    # перший локальний мінімум — край головної пелюстки
    first_null = int(np.argmax(np.diff(spec) > 0))
    sidelobe = float(db[first_null:].max())
    bin_width = pad / n                                   # відліків спектра на один бін ДПФ
    return {
        "sidelobe_db": sidelobe,
        "mainlobe_bins": 2.0 * first_null / bin_width,    # повна ширина по нулях, у бінах ДПФ
        "enbw_bins": float(n * np.sum(w ** 2) / np.sum(w) ** 2),
        "coherent_gain": float(np.sum(w) / n),
    }


def leakage_tone(fs: float, n: int = 4096) -> float:
    """Частота тону рівно посередині між двома бінами ДПФ (найгірший випадок просочування)."""
    return 316.5 * fs / n


def leakage_experiment(fs: float, n: int = 4096) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Тон між бінами ДПФ і слабкий другий тон (−60 дБ) на 1500 Гц: спектри з різними вікнами."""
    f_tone = leakage_tone(fs, n)
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f_tone * t) + 1e-3 * np.sin(2 * np.pi * 1500.0 * t)   # слабкий другий тон -60 дБ
    return {name: amplitude_spectrum(x, fs, win, nfft=n) for name, win in WINDOWS.items()}
