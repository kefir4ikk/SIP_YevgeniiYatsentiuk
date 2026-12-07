"""Синтез цифрового смугового НІХ-фільтра Чебишова I «з нуля»: аналоговий НЧ-прототип ->
перетворення НЧ→СФ -> білінійне z-перетворення. Результат перевіряється порівнянням зі SciPy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy import signal

from . import config


@dataclass
class Design:
    """Результат синтезу: нулі, полюси, коефіцієнт підсилення, каскад біквадів і поліноми H(z)."""

    z: np.ndarray
    p: np.ndarray
    k: float
    sos: np.ndarray
    b: np.ndarray
    a: np.ndarray
    fs: float
    order_proto: int


def prewarp(freq_hz: float, fs: float) -> float:
    """Попереднє викривлення частоти для білінійного перетворення: Ω = 2 fs tg(π f / fs)."""
    return 2.0 * fs * np.tan(np.pi * freq_hz / fs)


def cheb1_lowpass_prototype(order: int, ap_db: float) -> Tuple[np.ndarray, float]:
    """Полюси та підсилення аналогового НЧ-прототипу Чебишова I з частотою зрізу 1 рад/с."""
    eps = np.sqrt(10.0 ** (ap_db / 10.0) - 1.0)
    mu = np.arcsinh(1.0 / eps) / order
    theta = np.pi * (2 * np.arange(1, order + 1) - 1) / (2 * order)
    poles = -np.sinh(mu) * np.sin(theta) + 1j * np.cosh(mu) * np.cos(theta)
    gain = float(np.real(np.prod(-poles)))
    if order % 2 == 0:               # для парного порядку |H(0)| = 1/sqrt(1+eps^2)
        gain /= np.sqrt(1.0 + eps ** 2)
    return poles, gain


def lowpass_to_bandpass(poles: np.ndarray, gain: float, w0: float, bw: float
                        ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Заміна s -> (s^2 + w0^2)/(bw s): кожен полюс дає пару, у s = 0 з'являється N нулів."""
    n = poles.size
    half = poles * bw / 2.0
    root = np.sqrt(half ** 2 - w0 ** 2 + 0j)
    p_bp = np.concatenate((half + root, half - root))
    z_bp = np.zeros(n, dtype=complex)
    return z_bp, p_bp, gain * bw ** n


def bilinear(z: np.ndarray, p: np.ndarray, k: float, fs: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Білінійне перетворення s = 2 fs (z - 1)/(z + 1) для нулів і полюсів."""
    fs2 = 2.0 * fs
    z_d = (fs2 + z) / (fs2 - z)
    p_d = (fs2 + p) / (fs2 - p)
    z_d = np.concatenate((z_d, -np.ones(p.size - z.size)))      # нулі в нескінченності -> z = -1
    k_d = k * float(np.real(np.prod(fs2 - z) / np.prod(fs2 - p)))
    return z_d, p_d, k_d


def design_bandpass(fs: float = config.FS, band: Tuple[float, float] = config.BAND_PASS,
                    order: int = config.FILTER_ORDER, ap_db: float = config.AP_DB) -> Design:
    """Повний ланцюжок синтезу з нормуванням максимуму АЧХ у смузі пропускання до 0 дБ."""
    w1, w2 = prewarp(band[0], fs), prewarp(band[1], fs)
    w0, bw = np.sqrt(w1 * w2), w2 - w1
    poles, gain = cheb1_lowpass_prototype(order, ap_db)
    z_a, p_a, k_a = lowpass_to_bandpass(poles, gain, w0, bw)
    z_d, p_d, k_d = bilinear(z_a, p_a, k_a, fs)
    # нормування: максимум |H| у смузі пропускання = 1
    grid = np.linspace(band[0], band[1], 4096)
    _, h = signal.freqz_zpk(z_d, p_d, k_d, worN=grid, fs=fs)
    k_d /= np.max(np.abs(h))
    sos = signal.zpk2sos(z_d, p_d, k_d)
    b, a = signal.zpk2tf(z_d, p_d, k_d)
    return Design(z_d, p_d, k_d, sos, np.real(b), np.real(a), fs, order)


def reference_design(fs: float = config.FS, band: Tuple[float, float] = config.BAND_PASS,
                     order: int = config.FILTER_ORDER, ap_db: float = config.AP_DB) -> Design:
    """Еталон: scipy.signal.cheby1 у тому самому режимі, лише для перевірки власної реалізації."""
    z, p, k = signal.cheby1(order, ap_db, band, btype="bandpass", fs=fs, output="zpk")
    sos = signal.zpk2sos(z, p, k)
    b, a = signal.zpk2tf(z, p, k)
    return Design(z, p, k, sos, np.real(b), np.real(a), fs, order)


def compare_with_reference(own: Design, ref: Design, n: int = 2048) -> Dict[str, float]:
    """Відхилення власного синтезу від еталона за АЧХ та положенням полюсів."""
    freq = np.linspace(1.0, own.fs / 2 - 1.0, n)
    _, h1 = signal.sosfreqz(own.sos, worN=freq, fs=own.fs)
    _, h2 = signal.sosfreqz(ref.sos, worN=freq, fs=own.fs)
    p1 = np.sort_complex(np.round(own.p, 12))
    p2 = np.sort_complex(np.round(ref.p, 12))
    return {
        "max_abs_diff_H": float(np.max(np.abs(h1 - h2))),
        "max_pole_diff": float(np.max(np.abs(p1 - p2))),
        "gain_diff": float(abs(own.k - ref.k) / abs(ref.k)),
    }


def frequency_response(design: Design, n: int = 8192):
    """Частоти, комплексна АЧХ, ФЧХ (розгорнута) та груповий час затримки τ(f) у мс."""
    freq = np.linspace(5.0, design.fs / 2 - 5.0, n)       # без кінців 0 та fs/2, де |H| = 0 і фаза невизначена
    _, h = signal.sosfreqz(design.sos, worN=freq, fs=design.fs)
    phase = np.unwrap(np.angle(h))
    gd = -np.gradient(phase, 2 * np.pi * freq) * 1e3          # мс
    return freq, h, phase, gd


def check_spec(design: Design, band: Tuple[float, float] = config.BAND_PASS,
               stop: Tuple[float, float] = config.BAND_STOP) -> Dict[str, float]:
    """Перевірка вимог технічного завдання за АЧХ у дБ."""
    def gain_db(f):
        _, h = signal.sosfreqz(design.sos, worN=np.atleast_1d(f), fs=design.fs)
        return 20 * np.log10(np.abs(h))
    grid = np.linspace(band[0], band[1], 4096)
    g = gain_db(grid)
    return {
        "passband_min_db": float(g.min()),
        "passband_max_db": float(g.max()),
        "att_low_stop_db": float(-gain_db(stop[0])[0]),
        "att_high_stop_db": float(-gain_db(stop[1])[0]),
        "att_50hz_db": float(-gain_db(50.0)[0]),
        "att_100hz_db": float(-gain_db(100.0)[0]),
        "att_6200hz_db": float(-gain_db(6200.0)[0]),
    }


def stability(design: Design) -> Dict[str, float]:
    """Стійкість за БІБО: усі полюси H(z) усередині одиничного кола. Повертає максимальний |p|."""
    r = np.abs(design.p)
    return {"max_pole_radius": float(r.max()), "min_margin": float(1.0 - r.max()),
            "n_poles": int(r.size), "stable": bool(r.max() < 1.0)}


def coefficient_sensitivity(design: Design) -> Dict[str, float]:
    """Чутливість до скінченної розрядності: прямий вигляд (один поліном 12-го порядку) проти каскаду біквадів.

    Коефіцієнти округлюються до float32 та до 16-розрядного фіксованого формату Q3.12."""
    out: Dict[str, float] = {}
    for tag, cast in (("float32", lambda v: v.astype(np.float32).astype(np.float64)),
                      ("Q3.12", lambda v: np.round(v * 2 ** 12) / 2 ** 12)):
        a_q = cast(design.a)
        out[f"direct_{tag}_max_radius"] = float(np.max(np.abs(np.roots(a_q))))
        sos_q = design.sos.copy()
        sos_q[:, :3] = cast(sos_q[:, :3])
        sos_q[:, 3:] = cast(sos_q[:, 3:])
        radii = []
        for sec in sos_q:
            radii.extend(np.abs(np.roots(sec[3:])))
        out[f"sos_{tag}_max_radius"] = float(max(radii))
    return out


def alternatives(fs: float = config.FS, band: Tuple[float, float] = config.BAND_PASS,
                 stop: Tuple[float, float] = config.BAND_STOP, ap: float = config.AP_DB,
                 as_db: float = config.AS_DB):
    """Мінімальні порядки та АЧХ чотирьох апроксимацій для тієї самої специфікації."""
    makers = {
        "Баттерворта": (signal.buttord, signal.butter),
        "Чебишова I": (signal.cheb1ord, signal.cheby1),
        "Чебишова II": (signal.cheb2ord, signal.cheby2),
        "Еліптичний": (signal.ellipord, signal.ellip),
    }
    rows = {}
    for name, (ordfun, desfun) in makers.items():
        n, wn = ordfun(band, stop, ap, as_db, fs=fs)
        if name == "Баттерворта":
            sos = desfun(n, wn, btype="bandpass", fs=fs, output="sos")
        elif name == "Чебишова I":
            sos = desfun(n, ap, wn, btype="bandpass", fs=fs, output="sos")
        elif name == "Чебишова II":
            sos = desfun(n, as_db, wn, btype="bandpass", fs=fs, output="sos")
        else:
            sos = desfun(n, ap, as_db, wn, btype="bandpass", fs=fs, output="sos")
        freq = np.linspace(0, fs / 2, 8192)
        _, h = signal.sosfreqz(sos, worN=freq, fs=fs)
        ph = np.unwrap(np.angle(h))
        gd = -np.gradient(ph, 2 * np.pi * freq) * 1e3
        m = (freq >= band[0]) & (freq <= band[1])
        rows[name] = {"order_proto": int(n), "order_digital": int(2 * n), "sections": int(sos.shape[0]),
                      "mults_per_sample": int(5 * sos.shape[0]),
                      "gd_spread_ms": float(gd[m].max() - gd[m].min()), "freq": freq, "h": h}
    return rows
