"""Частина 1: тестовий сигнал, ШПФ і вікна, синтез НІХ-фільтра, фільтрація та SNR. Створює рисунки й results/part1.json."""
from __future__ import annotations

import json

import numpy as np
from scipy import signal

from . import config, iir_design as iir, plotstyle as ps, signals, spectral
import matplotlib.pyplot as plt

FS = config.FS


def db(x, floor=1e-9):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def settle_ms(sos, fraction: float = 0.999) -> float:
    """Час, за який у імпульсній характеристиці накопичується 99,9 % енергії (тривалість перехідного процесу)."""
    h = signal.sosfilt(sos, np.r_[1.0, np.zeros(16000)])
    cum = np.cumsum(h ** 2) / np.sum(h ** 2)
    return float(1e3 * np.argmax(cum >= fraction) / FS)


def main() -> dict:
    ps.apply()
    config.FIG_DIR.mkdir(exist_ok=True)
    config.RES_DIR.mkdir(exist_ok=True)
    res: dict = {}

    # ---------------------------------------------------------------- тестовий сигнал
    t = signals.time_axis()
    s = signals.clean_speech()
    noise, parts = signals.interference()
    x = s + noise
    res["signal"] = {"n": int(t.size), "rms_clean": float(np.sqrt(np.mean(s ** 2))),
                     "rms_noise": float(np.sqrt(np.mean(noise ** 2))),
                     "snr_in_db": signals.snr_db(s, x),
                     "noise_rms_parts": {k: float(np.sqrt(np.mean(v ** 2))) for k, v in parts.items()}}

    f, a_clean = spectral.amplitude_spectrum(s, FS, "hann")
    _, a_noisy = spectral.amplitude_spectrum(x, FS, "hann")
    fig, ax = plt.subplots(2, 1, figsize=(6.7, 5.0))
    m = (t >= 0.40) & (t <= 0.52)
    ax[0].plot(t[m] * 1e3, x[m], color=ps.COLORS["gray"], lw=0.8, label="x[n] = s[n] + завади")
    ax[0].plot(t[m] * 1e3, s[m], color=ps.COLORS["blue"], lw=1.2, label="s[n] — корисний сигнал")
    ax[0].set(xlabel="t, мс", ylabel="амплітуда", title="а) фрагмент у часовій області")
    ax[0].legend(loc="upper right")
    ax[1].plot(f, db(a_noisy), color=ps.COLORS["gray"], lw=0.8, label="X(f) — із завадами")
    ax[1].plot(f, db(a_clean), color=ps.COLORS["blue"], lw=0.9, label="S(f) — корисний")
    for fx, txt in ((50, "50 Гц"), (6200, "6,2 кГц")):
        ax[1].annotate(txt, (fx, db(a_noisy[np.argmin(abs(f - fx))])), xytext=(fx + 250, -12),
                       arrowprops=dict(arrowstyle="->", color=ps.COLORS["red"]), color=ps.COLORS["red"])
    ax[1].set(xlabel="f, Гц", ylabel="|X(f)|, дБ", xlim=(0, FS / 2), ylim=(-100, 0),
              title="б) амплітудний спектр (вікно Ханна)")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_1_signal.png")

    # ---------------------------------------------------------------- аліасинг
    al = signals.aliasing_demo()
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.9))
    mm = al["t_fine"] < 0.0012
    ax[0].plot(al["t_fine"][mm] * 1e3, al["x_fine"][mm], color=ps.COLORS["gray"], lw=0.8, label="«неперервний» сигнал")
    k = al["t"] < 0.0012
    ax[0].plot(al["t"][k] * 1e3, al["x"][k], "o", color=ps.COLORS["red"], ms=4, label=f"відліки, fs = {FS/1e3:.0f} кГц")
    ax[0].set(xlabel="t, мс", ylabel="амплітуда", title="а) дискретизація двох тонів")
    ax[0].legend(loc="lower left", fontsize=7)
    fa, aa = spectral.amplitude_spectrum(al["x"], FS, "hann", nfft=1 << 14)
    ax[1].plot(fa / 1e3, aa, color=ps.COLORS["blue"], lw=0.9)
    pk = lambda ff: aa[np.argmin(abs(fa - ff))]
    ax[1].annotate("3 кГц", (3.0, pk(3000)), xytext=(3.4, 0.9), arrowprops=dict(arrowstyle="->"))
    ax[1].annotate(f"аліас {al['alias']/1e3:.1f} кГц\n(справжня 9,5 кГц)", (al["alias"] / 1e3, pk(al["alias"])),
                   xytext=(4.6, 0.55), arrowprops=dict(arrowstyle="->", color=ps.COLORS["red"]), color=ps.COLORS["red"])
    ax[1].axvline(FS / 2e3, color=ps.COLORS["gray"], ls=":", lw=1)
    ax[1].text(FS / 2e3 - 0.1, 0.05, "fs/2", ha="right", color=ps.COLORS["gray"])
    ax[1].set(xlabel="f, кГц", ylabel="|X(f)|", title="б) спектр відліків", xlim=(0, 8))
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_2_aliasing.png")
    res["aliasing"] = {"f_ok": al["f_ok"], "f_bad": al["f_bad"], "alias_expected": al["alias"],
                       "alias_measured": float(fa[np.argmax(np.where((fa > 4000), aa, 0))])}

    # ---------------------------------------------------------------- вікна та просочування
    n_win = 1024
    wm = {name: spectral.window_metrics(name, n_win) for name in spectral.WINDOWS}
    res["windows"] = wm
    leak = spectral.leakage_experiment(FS)
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.1))
    for name, wn in spectral.WINDOWS.items():
        ax[0].plot(signal.get_window(wn, n_win, fftbins=True), label=name)
    ax[0].set(xlabel="n", ylabel="w[n]", title="а) віконні функції", xlim=(0, n_win))
    ax[0].legend(fontsize=7)
    for name, (ff, aa2) in leak.items():
        ax[1].plot(ff, db(aa2 / aa2.max(), 1e-12), lw=0.7, label=name)
    ax[1].set(xlabel="f, Гц", ylabel="рівень, дБ", xlim=(0, 6000), ylim=(-140, 5),
              title=f"б) просочування тону {spectral.leakage_tone(FS):.1f} Гц")
    ax[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_3_windows.png")
    # слабкий тон 1500 Гц (-60 дБ відносно основного) і «підлога» просочування поруч із ним
    ff, a_rect = leak["Прямокутне"]
    _, a_black = leak["Блекмена"]
    i_weak = np.argmin(abs(ff - 1500.0))
    near = (abs(ff - 1500.0) > 40) & (abs(ff - 1500.0) < 120)
    def vis(a):
        rel = db(a / a.max(), 1e-12)
        return {"weak_tone_db": float(rel[i_weak - 3:i_weak + 4].max()), "local_floor_db": float(np.median(rel[near]))}
    res["leakage"] = {"tone_hz": spectral.leakage_tone(FS), "rect": vis(a_rect), "blackman": vis(a_black),
                      "hann": vis(leak["Ханна"][1]), "hamming": vis(leak["Хеммінга"][1])}

    # ---------------------------------------------------------------- синтез фільтра
    own = iir.design_bandpass()
    ref = iir.reference_design()
    res["design"] = {
        "compare": iir.compare_with_reference(own, ref), "spec": iir.check_spec(own),
        "stability": iir.stability(own), "sensitivity": iir.coefficient_sensitivity(own),
        "gain_k": own.k, "sos": own.sos.tolist(),
        "poles": [[float(p.real), float(p.imag)] for p in own.p],
        "pole_radii": sorted(float(r) for r in np.abs(own.p)),
        "b": own.b.tolist(), "a": own.a.tolist(),
    }
    freq, h, phase, gd = iir.frequency_response(own)

    fig, ax = plt.subplots(3, 1, figsize=(6.7, 7.0), sharex=True)
    ax[0].plot(freq, db(h), color=ps.COLORS["blue"])
    ax[0].fill_between([0, config.BAND_STOP[0]], -120, -config.AS_DB, color=ps.COLORS["red"], alpha=0.15)
    ax[0].fill_between([config.BAND_STOP[1], FS / 2], -120, -config.AS_DB, color=ps.COLORS["red"], alpha=0.15,
                       label="допустима область: ≥ 40 дБ у смугах затримання")
    ax[0].axhline(-config.AP_DB, color=ps.COLORS["green"], ls=":", lw=1, label="−1 дБ (межа смуги пропускання)")
    ax[0].set(ylabel="|H|, дБ", ylim=(-120, 5), title="а) амплітудно-частотна характеристика")
    ax[0].legend(loc="lower center", fontsize=7)
    ax[1].plot(freq, np.degrees(phase), color=ps.COLORS["purple"])
    ax[1].set(ylabel="φ, градуси", title="б) фазочастотна характеристика (розгорнута)")
    ax[2].plot(freq, gd, color=ps.COLORS["orange"])
    ax[2].set(xlabel="f, Гц", ylabel="τ, мс", ylim=(0, 14), title="в) груповий час затримки")
    for a_ in ax:
        for fb in config.BAND_PASS:
            a_.axvline(fb, color=ps.COLORS["gray"], ls=":", lw=0.8)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_4_response.png")

    # нулі та полюси
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.4))
    th = np.linspace(0, 2 * np.pi, 400)
    for a_ in ax:
        a_.plot(np.cos(th), np.sin(th), color=ps.COLORS["gray"], lw=0.8)
        a_.plot(own.p.real, own.p.imag, "x", color=ps.COLORS["red"], ms=7, mew=1.5, label="полюси")
        a_.plot([1, -1], [0, 0], "o", mfc="none", color=ps.COLORS["blue"], ms=8, label="нулі (кратність 6)")
        a_.set_aspect("equal")
        a_.axhline(0, color="k", lw=0.4)
        a_.axvline(0, color="k", lw=0.4)
    ax[0].set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xlabel="Re z", ylabel="Im z", title="а) z-площина")
    ax[0].legend(loc="lower center", fontsize=7)
    ax[1].set(xlim=(0.55, 1.05), ylim=(-0.5, 0.5), xlabel="Re z", title="б) околиця z = 1")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_5_polezero.png")

    # чутливість до розрядності
    sens = res["design"]["sensitivity"]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    labels = ["float32", "Q3.12"]
    xx = np.arange(2)
    d_v = [sens["direct_float32_max_radius"], sens["direct_Q3.12_max_radius"]]
    s_v = [sens["sos_float32_max_radius"], sens["sos_Q3.12_max_radius"]]
    ax.bar(xx - 0.18, d_v, 0.36, color=ps.COLORS["red"], label="прямий вигляд (поліном 12-го порядку)")
    ax.bar(xx + 0.18, s_v, 0.36, color=ps.COLORS["blue"], label="каскад біквадів")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.text(1.45, 1.005, "межа стійкості |p| = 1", ha="right", va="bottom", fontsize=7)
    ax.set_xticks(xx, labels)
    ax.set(ylabel="max |p|", ylim=(0.9, 1.22), title="Стійкість після округлення коефіцієнтів")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_6_sensitivity.png")

    # альтернативні апроксимації
    alt = iir.alternatives()
    res["alternatives"] = {k: {a: b for a, b in v.items() if a not in ("freq", "h")} for k, v in alt.items()}
    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    for name, v in alt.items():
        ax.plot(v["freq"], db(v["h"]), lw=1.0, label=f"{name} (N = {v['order_proto']})")
    ax.fill_between([0, config.BAND_STOP[0]], -120, -config.AS_DB, color=ps.COLORS["red"], alpha=0.12)
    ax.fill_between([config.BAND_STOP[1], FS / 2], -120, -config.AS_DB, color=ps.COLORS["red"], alpha=0.12)
    ax.set(xlabel="f, Гц", ylabel="|H|, дБ", ylim=(-100, 5), title="Порівняння апроксимацій для однієї специфікації")
    ax.legend(loc="lower center", ncol=2)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_7_alternatives.png")

    # ---------------------------------------------------------------- фільтрація
    y = signal.sosfilt(own.sos, x)
    y_ref = signal.sosfilt(own.sos, s)            # еталон: корисний сигнал, що пройшов той самий фільтр
    y_zp = signal.sosfiltfilt(own.sos, x)
    y_ref_zp = signal.sosfiltfilt(own.sos, s)
    skip = int(0.1 * FS)                          # відкидаємо перехідний процес
    sl = slice(skip, None)
    res["filtering"] = {
        "snr_in_db": signals.snr_db(s[sl], x[sl]),
        "snr_out_causal_db": signals.snr_db(y_ref[sl], y[sl]),
        "snr_out_zerophase_db": signals.snr_db(y_ref_zp[sl], y_zp[sl]),
        "fidelity_zerophase_db": signals.snr_db(s[sl], y_zp[sl]),
        "rms_in_noise": float(np.sqrt(np.mean((x - s)[sl] ** 2))),
        "rms_out_noise_causal": float(np.sqrt(np.mean((y - y_ref)[sl] ** 2))),
        "settle_ms": settle_ms(own.sos),
    }
    # залишок завад по складових: енергія до/після
    comp = {}
    for name, v in parts.items():
        out = signal.sosfilt(own.sos, v)
        comp[name] = {"in_db": float(10 * np.log10(np.mean(v[sl] ** 2))),
                      "out_db": float(10 * np.log10(np.mean(out[sl] ** 2) + 1e-30))}
    res["filtering"]["components"] = comp

    fig, ax = plt.subplots(3, 1, figsize=(6.7, 5.6), sharex=True)
    m = (t >= 0.40) & (t <= 0.52)
    ax[0].plot(t[m] * 1e3, x[m], color=ps.COLORS["gray"], lw=0.8)
    ax[0].set(ylabel="x[n]", title="а) вхідний сигнал із завадами")
    ax[1].plot(t[m] * 1e3, y[m], color=ps.COLORS["red"], lw=0.9, label="каскадна (причинна) фільтрація")
    ax[1].plot(t[m] * 1e3, y_zp[m], color=ps.COLORS["green"], lw=0.9, label="двопрохідна (нульова фаза)")
    ax[1].set(ylabel="y[n]", title="б) вихід фільтра")
    ax[1].legend(loc="upper right", fontsize=7)
    ax[2].plot(t[m] * 1e3, s[m], color=ps.COLORS["blue"], lw=1.1, label="s[n] — еталон")
    ax[2].plot(t[m] * 1e3, y_zp[m], color=ps.COLORS["green"], lw=0.9, ls="--", label="y[n], нульова фаза")
    ax[2].set(xlabel="t, мс", ylabel="амплітуда", title="в) порівняння з корисним сигналом")
    ax[2].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_8_waveforms.png")

    _, a_in = spectral.amplitude_spectrum(x[sl], FS, "hann")
    f2, a_out = spectral.amplitude_spectrum(y[sl], FS, "hann")
    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    ax.plot(f2, db(a_in), color=ps.COLORS["gray"], lw=0.8, label="до фільтра")
    ax.plot(f2, db(a_out), color=ps.COLORS["red"], lw=0.9, label="після фільтра")
    for fb in config.BAND_PASS:
        ax.axvline(fb, color=ps.COLORS["blue"], ls=":", lw=1)
    ax.set(xlabel="f, Гц", ylabel="|Y(f)|, дБ", ylim=(-110, 0), xlim=(0, FS / 2),
           title="Спектр сигналу до та після фільтрації")
    ax.legend(loc="upper right")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig1_9_spectra.png")

    (config.RES_DIR / "part1.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(config.RES_DIR / "part1_signals.npy", np.vstack([s, x, y, y_zp]))
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps({k: out[k] for k in ("signal", "filtering", "leakage", "aliasing")}, ensure_ascii=False, indent=1))
