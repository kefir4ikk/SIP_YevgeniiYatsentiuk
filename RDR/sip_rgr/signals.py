"""Модель тестового сигналу: синтетичний вокалізований мовний сигнал з адитивними завадами."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from . import config

# Форманти умовного голосного «а»: (центральна частота Гц, ефективна ширина смуги Гц, відносна амплітуда)
FORMANTS = ((700.0, 130.0, 1.0), (1220.0, 90.0, 0.7), (2600.0, 160.0, 0.35))


def time_axis(fs: float = config.FS, duration: float = config.DURATION) -> np.ndarray:
    """Вектор відліків часу t[n] = n / fs."""
    return np.arange(int(round(fs * duration))) / fs


def formant_gain(freq: np.ndarray) -> np.ndarray:
    """Огинаюча спектра голосного: сума гауссових піків формант."""
    gain = np.zeros_like(freq, dtype=float)
    for f0, bw, amp in FORMANTS:
        gain += amp * np.exp(-0.5 * ((freq - f0) / bw) ** 2)
    return gain + 0.01          # слабкий «фон» між формантами


def clean_speech(fs: float = config.FS, duration: float = config.DURATION, f0: float = 130.0) -> np.ndarray:
    """Корисний сигнал s[n]: гармоніки основного тону f0, зважені формантною огинаючою,
    з амплітудною модуляцією «складами» (3 склади за секунду). Нормований до СКЗ = 0,3."""
    t = time_axis(fs, duration)
    harmonics = np.arange(1, int((0.5 * fs) // f0))
    s = np.zeros_like(t)
    for k in harmonics:
        s += formant_gain(np.array([k * f0]))[0] * np.sin(2 * np.pi * k * f0 * t + 0.3 * k)
    syllable = 0.5 * (1.0 - np.cos(2 * np.pi * 3.0 * t))
    s *= 0.35 + 0.65 * syllable
    return 0.3 * s / np.sqrt(np.mean(s ** 2))


def interference(fs: float = config.FS, duration: float = config.DURATION,
                 rng: np.random.Generator | None = None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Адитивні завади: мережа 50 Гц з гармоніками, інфранизький гул 20 Гц, ВЧ-тон 6,2 кГц та білий шум."""
    rng = rng if rng is not None else np.random.default_rng(config.SEED)
    t = time_axis(fs, duration)
    parts = {
        "мережа 50/100/150 Гц": (0.25 * np.sin(2 * np.pi * 50 * t + 0.4)
                                 + 0.12 * np.sin(2 * np.pi * 100 * t + 1.1)
                                 + 0.06 * np.sin(2 * np.pi * 150 * t + 2.0)),
        "гул 20 Гц": 0.20 * np.sin(2 * np.pi * 20 * t + 0.7),
        "ВЧ-тон 6,2 кГц": 0.10 * np.sin(2 * np.pi * 6200 * t),
        "білий шум": 0.05 * rng.standard_normal(t.size),
    }
    return sum(parts.values()), parts


def snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    """SNR = 10 lg( sum(reference^2) / sum((test - reference)^2) ), дБ."""
    noise = test - reference
    return float(10.0 * np.log10(np.sum(reference ** 2) / np.sum(noise ** 2)))


def aliasing_demo(fs: float = config.FS, f_ok: float = 3000.0, f_bad: float = 9500.0,
                  oversample: int = 16, duration: float = 0.25) -> Dict[str, np.ndarray | float]:
    """Дискретизація двох тонів: f_ok < fs/2 відновлюється правильно, f_bad > fs/2 дає аліас |f_bad - fs|."""
    fs_fine = fs * oversample                       # «майже неперервний» час
    t_fine = np.arange(int(fs_fine * duration)) / fs_fine
    x_fine = np.sin(2 * np.pi * f_ok * t_fine) + np.sin(2 * np.pi * f_bad * t_fine)
    t = t_fine[::oversample]
    x = x_fine[::oversample]
    alias = abs(f_bad - round(f_bad / fs) * fs)
    return {"t_fine": t_fine, "x_fine": x_fine, "t": t, "x": x, "fs": fs, "f_ok": f_ok, "f_bad": f_bad,
            "alias": alias}
