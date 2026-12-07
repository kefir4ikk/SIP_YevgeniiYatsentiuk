"""Додаткові рисунки (структурні схеми, квантування, колірні простори, контрастування, діаграми метрик).
Кожна функція draw_* малює в переданій осі, тому та сама графіка використовується і в записці, і на аркушах A2."""
from __future__ import annotations

import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from . import config, imgproc as ip, plotstyle as ps, scene as sc

C = ps.COLORS


def _box(ax, x, y, w, h, text, fc="#eaf1fb", ec=None, fs=9, bold=False):
    ec = ec or C["blue"]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def _arrow(ax, p, q, text=None, fs=7.5, color="#333333", rad=0.0, dy=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color)


# ------------------------------------------------------------------ 1. функціональна схема тракту
def draw_chain(ax, fs=9):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    ax.grid(False)
    y, h, w = 14, 11, 16.5
    xs = [1.0, 20.7, 40.4, 60.1, 79.8]
    labels = ["Мікрофон,\nпідсилювач", "Антиаліасин-\nговий ФНЧ", "АЦП\nfs = 16 кГц,\n16 біт",
              "Цифровий\nНІХ-фільтр\n300…3400 Гц", "ЦАП +\nвідновлюючий\nФНЧ"]
    for x, t in zip(xs, labels):
        _box(ax, x, y, w, h, t, fs=fs - 1.5)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + w + 0.6, y + h / 2), (b - 0.6, y + h / 2))
    # відгалуження до ШПФ
    _box(ax, 40.4, 0.5, w, 7, "ШПФ + вікно\n(аналіз спектра)", fc="#fdf2e0", ec=C["orange"], fs=fs - 2)
    _arrow(ax, (xs[2] + w * 0.5, y - 0.4), (xs[2] + w * 0.5, 8.4), color=C["orange"])
    _arrow(ax, (xs[3] + w * 0.35, 8.4 - 3), (xs[3] + w * 0.35, y - 0.4), color=C["orange"], rad=0.0)
    ax.text(xs[3] + w * 0.42, 9.4, "вибір смуги\nта вікна", fontsize=7.5, color=C["orange"], va="center")
    sig = ["x(t)", "x(t)", "x[n]", "y[n]", "y(t)"]
    ax.text(xs[0] - 0.5, y + h + 2.8, "сигнал: аналоговий", fontsize=7.5, color=C["gray"])
    ax.text(xs[2] - 0.5, y + h + 2.8, "дискретний у часі й рівні", fontsize=7.5, color=C["gray"])
    ax.text(xs[4] - 0.5, y + h + 2.8, "аналоговий", fontsize=7.5, color=C["gray"])
    ax.set_title("Функціональна схема тракту обробки мовного сигналу", fontsize=fs + 1)


# ------------------------------------------------------------------ 2. неперервний, дискретизований, квантований сигнал
def quantize(x: np.ndarray, bits: int, vmax: float = 1.0) -> np.ndarray:
    """Рівномірний квантувач із 2**bits рівнями на діапазоні [-vmax, vmax] (заокруглення до найближчого рівня)."""
    step = 2 * vmax / (2 ** bits)
    return np.clip(np.round(x / step) * step, -vmax, vmax - step)


def quant_numbers(bits: int = 4, f: float = 1000.0, fs: float = config.FS) -> dict:
    n = np.arange(int(fs * 0.5))
    x = 0.98 * np.sin(2 * np.pi * f * n / fs + 0.3)
    q = quantize(x, bits)
    err = q - x
    return {"bits": bits, "snr_measured_db": float(10 * np.log10(np.mean(x ** 2) / np.mean(err ** 2))),
            "snr_theory_db": 6.02 * bits + 1.76, "step": 2.0 / 2 ** bits}


def draw_quant(ax, bits=4, f=1000.0, fs=config.FS):
    t = np.linspace(0, 0.0025, 2000)
    n = np.arange(int(0.0025 * fs) + 1)
    x_n = 0.98 * np.sin(2 * np.pi * f * n / fs + 0.3)
    q_n = quantize(x_n, bits)
    ax.plot(t * 1e3, 0.98 * np.sin(2 * np.pi * f * t + 0.3), color=C["gray"], lw=1.1, label="неперервний сигнал x(t)")
    ax.stem(n / fs * 1e3, x_n, linefmt=C["blue"], markerfmt="o", basefmt=" ", label=f"відліки x[n], fs = {fs / 1000:.0f} кГц")
    ax.step(n / fs * 1e3, q_n, where="mid", color=C["red"], lw=1.4, label=f"квантований сигнал, {bits} біти")
    ax.set(xlabel="t, мс", ylabel="амплітуда", title=f"Дискретизація та {2 ** bits}-рівневе квантування тону {f / 1000:g} кГц")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)


# ------------------------------------------------------------------ 3. розподіл піксельних значень у колірних просторах
def draw_colorspaces(axs, bgr):
    sub = bgr.reshape(-1, 3)[::3]
    b, g, r = [sub[:, i].astype(float) for i in range(3)]
    hsv = cv2.cvtColor(sub.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    lab = cv2.cvtColor(sub.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    spec = [("RGB: площина R–G", r, g, "R", "G", (0, 255), (0, 255)),
            ("HSV: площина H–S", hsv[:, 0] * 2, hsv[:, 1], "H, °", "S (0…255)", (0, 360), (0, 255)),
            ("CIELab: площина a*–b*", lab[:, 1], lab[:, 2], "a*", "b*", (96, 160), (96, 160))]
    for ax, (title, xx, yy, xl, yl, xr, yr) in zip(axs, spec):
        ax.hist2d(xx, yy, bins=(45 if "H," in xl else 64, 64), range=[xr, yr], cmap="magma_r", norm=plt.matplotlib.colors.LogNorm())
        ax.set(xlabel=xl, ylabel=yl, title=title)
        ax.grid(False)
    axs[2].plot([128], [128], "+", color=C["blue"], ms=10, label="нейтральна вісь")
    axs[2].legend(fontsize=7, loc="upper right")


# ------------------------------------------------------------------ 4. передавальні характеристики контрастування
def linear_stretch(gray: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    return np.clip((gray.astype(np.float64) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def draw_contrast(ax, gray):
    lo, hi = np.percentile(gray, [2, 98])
    r = np.arange(256)
    ax.plot(r, r, color=C["gray"], lw=1, ls=":", label="s = r (тотожне)")
    ax.plot(r, np.clip((r - lo) / (hi - lo) * 255, 0, 255), color=C["blue"], lw=1.6,
            label=f"лінійне, r₁ = {lo:.0f}, r₂ = {hi:.0f}")
    for gm, col in ((0.5, "green"), (1.6, "red")):
        ax.plot(r, ip.gamma_lut(gm), color=C[col], lw=1.4, label=f"гамма γ = {gm}")
    ax.set(xlabel="вхідний рівень r", ylabel="вихідний рівень s", xlim=(0, 255), ylim=(0, 255),
           title="Передавальні характеристики s = T(r)")
    ax.legend(fontsize=7.5, loc="lower right")


# ------------------------------------------------------------------ 5. діаграма MSE / PSNR
def draw_metric_bars(axs, part2: dict):
    cases = list(part2["filters"].keys())
    methods = list(part2["filters"][cases[0]].keys())
    short = {"без фільтра": "без\nфільтра", "Усереднювальний 5×5": "Box\n5×5", "Гаусівський 5×5, σ=1,2": "Gauss\n5×5",
             "Медіанний 5×5": "Median\n5×5", "Білатеральний d=9, 75/75": "Bilateral\nd=9"}
    xs = np.arange(len(methods))
    wdt = 0.38
    for ax, key, yl in ((axs[0], "mse", "MSE, (рівні)²"), (axs[1], "psnr", "PSNR, дБ")):
        for i, (case, col) in enumerate(zip(cases, (C["blue"], C["red"]))):
            vals = [part2["filters"][case][m][key] for m in methods]
            bars = ax.bar(xs + (i - 0.5) * wdt, vals, wdt, color=col, label=case)
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.0f}" if key == "mse" else f"{v:.1f}", ha="center",
                        va="bottom", fontsize=6.5)
        ax.set_xticks(xs, [short[m] for m in methods], fontsize=7.5)
        ax.set_ylabel(yl)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.legend(fontsize=7.5)
        ax.grid(axis="x", visible=False)
    axs[0].set_title("а) середньоквадратична помилка")
    axs[1].set_title("б) пікове відношення сигнал/шум")


# ------------------------------------------------------------------ 6. блок-схема конвеєра зображень
def draw_pipeline(ax, fs=9):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.grid(False)
    w, h = 17, 11
    row1 = [("Завантаження\nсцени (BGR)", 0.5), ("Колірні\nпростори\nRGB→HSV, Lab", 20.9), ("Амплітудні\nперетворення\nγ-LUT,\nеквалізація", 41.3),
            ("Фільтрація:\nпросторова\nта 2D-FFT", 61.7), ("Метрики\nMSE, PSNR", 82.1)]
    row2 = [("Гомографія\nH (DLT,\n4 точки)", 82.1), ("Випрямлений\nзнак\n520×112", 61.7), ("Сегментація\nОцу +\nморфологія", 41.3),
            ("Контури:\nСобель,\nШарр, Кенні", 20.9), ("Розпізнавання\nсимволів", 0.5)]
    for t, x in row1:
        _box(ax, x, 25, w, 13, t, fs=fs - 2)
    for t, x in row2:
        _box(ax, x, 3, w, h, t, fc="#fdf2e0", ec=C["orange"], fs=fs - 2)
    for (_, a), (_, b) in zip(row1[:-1], row1[1:]):
        _arrow(ax, (a + w + 0.5, 31.5), (b - 0.4, 31.5))
    _arrow(ax, (90.6, 24.4), (90.6, 14.9), color=C["gray"])
    for (_, a), (_, b) in zip(row2[:-1], row2[1:]):
        _arrow(ax, (a - 0.4, 8.5), (b + w + 0.5, 8.5))
    ax.set_title("Блок-схема просторово-частотного конвеєра", fontsize=fs + 1)


# ------------------------------------------------------------------ 7. схема гомографії
def draw_homography_scheme(ax, corners, dst_size=config.PLATE_SIZE, h_matrix=None):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    ax.grid(False)
    c = np.asarray(corners, float)
    c = (c - c.min(axis=0)) / (c.max(axis=0) - c.min(axis=0))
    sx, sy, ox, oy = 30, 27, 4, 12
    pts = np.column_stack([ox + c[:, 0] * sx, oy + (1 - c[:, 1]) * sy])
    ax.add_patch(Polygon(pts, closed=True, fc="#eaf1fb", ec=C["blue"], lw=1.6))
    for i, (x, y) in enumerate(pts):
        ax.plot(x, y, "o", color=C["red"], ms=5)
        ax.text(x + (-2.0 if i in (0, 3) else 2.0), y + (1.8 if i < 2 else -3.2), f"P{i + 1}", fontsize=8,
                ha="right" if i in (0, 3) else "left", color=C["red"])
    ax.text(ox + sx / 2, 7.5, "вхідний кадр (src)", ha="center", fontsize=8.5)
    w_, h_ = dst_size
    dw = 36.0
    dh = dw * h_ / w_
    dx0, dy0 = 60, 25 - dh / 2
    ax.add_patch(plt.Rectangle((dx0, dy0), dw, dh, fc="#e9f6ee", ec=C["green"], lw=1.6))
    for i, (x, y) in enumerate([(dx0, dy0 + dh), (dx0 + dw, dy0 + dh), (dx0 + dw, dy0), (dx0, dy0)]):
        ax.plot(x, y, "o", color=C["red"], ms=5)
        ax.text(x + (-1.2 if i in (0, 3) else 1.2), y + (1.8 if i < 2 else -3.2), f"Q{i + 1}", fontsize=8,
                ha="right" if i in (0, 3) else "left", color=C["red"])
    ax.text(dx0 + dw / 2, 7.5, f"випрямлений знак (dst) {w_}×{h_}", ha="center", fontsize=8.5)
    _arrow(ax, (37.5, 26), (58.0, 26), color=C["gray"])
    ax.text(47.5, 28.5, "H, 3×3", ha="center", fontsize=9, color=C["gray"])
    ax.text(47.5, 22.0, "q ~ H·p", ha="center", fontsize=8.5, color=C["gray"])
    ax.set_title("Схема гомографії: чотири опорні точки", fontsize=10)


def channel_noise_sensitivity(clean: np.ndarray, noisy: np.ndarray) -> dict:
    """Нормована СКЗ різниці між каналами чистої та зашумленої сцени (H — із урахуванням циклічності), % від діапазону."""
    a, b = ip.split_channels(clean), ip.split_channels(noisy)
    out = {}
    for k in ("R", "G", "B", "H", "S", "V", "L*", "a*", "b*"):
        d = a[k].astype(float) - b[k].astype(float)
        if k == "H":
            d = (d + 90.0) % 180.0 - 90.0
            rng = 180.0
        else:
            rng = 255.0
        out[k] = float(100.0 * np.sqrt(np.mean(d ** 2)) / rng)
    dark = ip.split_channels(clean)["V"] < 40
    d_h = a["H"].astype(float)[dark] - b["H"].astype(float)[dark]
    d_h = (d_h + 90.0) % 180.0 - 90.0
    out["dark_fraction"] = float(dark.mean())
    out["H_dark"] = float(100.0 * np.sqrt(np.mean(d_h ** 2)) / 180.0)
    out["L_dark"] = float(100.0 * np.sqrt(np.mean((a["L*"].astype(float)[dark] - b["L*"].astype(float)[dark]) ** 2)) / 255.0)
    return out


def make_all(out=config.FIG_DIR):
    """Окремі рисунки для записки; повертає числові результати."""
    ps.apply()
    out.mkdir(exist_ok=True)
    scn = sc.make_scene("AX7305CE", yaw=28.0, pitch=6.0, roll=3.0, noise_sigma=8.0, blur_sigma=1.0, gamma=1.6)
    gray = ip.to_gray(scn.image)
    part2 = json.load(open(config.RES_DIR / "part2.json", encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(6.7, 2.4))
    draw_chain(ax)
    ps.save(fig, out / "fig1_10_chain.png")

    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    draw_quant(ax)
    ps.save(fig, out / "fig1_11_quant.png")

    fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.5))
    draw_colorspaces(axs, scn.image)
    fig.tight_layout()
    ps.save(fig, out / "fig2_12_colorspaces.png")

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    draw_contrast(ax, gray)
    ps.save(fig, out / "fig2_13_contrast.png")

    fig, axs = plt.subplots(1, 2, figsize=(6.7, 3.0))
    draw_metric_bars(axs, part2)
    fig.tight_layout()
    ps.save(fig, out / "fig2_14_metrics.png")

    fig, ax = plt.subplots(figsize=(6.7, 2.7))
    draw_pipeline(ax)
    ps.save(fig, out / "fig2_15_pipeline.png")

    fig, ax = plt.subplots(figsize=(6.7, 2.6))
    draw_homography_scheme(ax, scn.corners)
    ps.save(fig, out / "fig2_16_scheme.png")

    stretched = linear_stretch(gray)
    res = {"quant": [quant_numbers(b) for b in (4, 8, 16)],
           "linear_stretch": ip.contrast_metrics(stretched),
           "percentiles": [float(v) for v in np.percentile(gray, [2, 98])],
           "channel_noise": channel_noise_sensitivity(scn.clean, scn.image)}
    json.dump(res, open(config.RES_DIR / "extra.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    print(make_all())
