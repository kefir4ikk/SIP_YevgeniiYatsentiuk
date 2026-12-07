"""Графічна частина РГР: три аркуші A2 (594×420 мм) за ЄСКД — рамка, основний напис (форма 1 / форма 2а).
Запуск: python -m sip_rgr.sheets  ->  sheets/Arkush_1.pdf, Arkush_2.pdf, Arkush_3.pdf (+ PNG-перегляд)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from . import config, extra_figs as ex, imgproc as ip, plotstyle as ps, scene as sc

W_MM, H_MM = 594.0, 420.0
FRAME_L, FRAME_O = 20.0, 5.0           # відступ рамки: ліворуч 20 мм, з інших боків 5 мм
OUT = config.ROOT / "sheets"
FIG = config.FIG_DIR
AUTHOR = "Яцентюк Є.О."
SUPERVISOR = "Вадурін К.О."
GROUP = "КІ-24-1"
ORG = "КрНУ ім. М. Остроградського"

MM = 72.0 / 25.4                        # пт на мм


def _canvas():
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W_MM)
    bg.set_ylim(0, H_MM)
    bg.axis("off")
    bg.grid(False)
    return fig, bg


def _line(bg, x0, y0, x1, y1, lw=0.35):
    bg.plot([x0, x1], [y0, y1], color="black", lw=lw * MM, solid_capstyle="butt")


def _text(bg, x, y, s, size=9, ha="center", va="center", **kw):
    bg.text(x, y, s, fontsize=size, ha=ha, va=va, **kw)


def frame(bg):
    x0, y0, x1, y1 = FRAME_L, FRAME_O, W_MM - FRAME_O, H_MM - FRAME_O
    bg.plot([0.5, W_MM - 0.5, W_MM - 0.5, 0.5, 0.5], [0.5, 0.5, H_MM - 0.5, H_MM - 0.5, 0.5], color="#bbbbbb", lw=0.3)  # межа аркуша
    bg.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", lw=0.8 * MM)
    return x0, y0, x1, y1


def stamp_form1(bg, sheet_no, sheets_total, title, designation):
    """Основний напис, форма 1 (185×55 мм) — перший аркуш."""
    xr, yb = W_MM - FRAME_O, FRAME_O
    x0, y0, w, h = xr - 185, yb, 185, 55
    bg.plot([x0, x0 + w, x0 + w, x0, x0], [y0, y0, y0 + h, y0 + h, y0], color="black", lw=0.8 * MM)
    # ліва частина 0…65 мм: внизу — таблиця змін (5 рядків), вище — підписи
    for c in (17, 40, 55):
        _line(bg, x0 + c, y0, x0 + c, y0 + h)
    _line(bg, x0 + 7, y0, x0 + 7, y0 + 25)
    _line(bg, x0 + 65, y0, x0 + 65, y0 + h, 0.8)
    for i in range(1, 11):
        _line(bg, x0, y0 + i * 5, x0 + 65, y0 + i * 5, 0.8 if i == 5 else 0.35)
    for c, t in zip((3.5, 12, 28.5, 47.5, 60), ("Змн.", "Арк.", "№ докум.", "Підп.", "Дата")):
        _text(bg, x0 + c, y0 + 22.5, t, 6.5)
    rows = ["Розроб.", "Перев.", "Т. контр.", "", "Н. контр.", "Затв."]
    for i, a in enumerate(rows):
        yy = y0 + 52.5 - i * 5
        _text(bg, x0 + 1.0, yy, a, 6.5, ha="left")
    _text(bg, x0 + 18, y0 + 52.5, AUTHOR, 6.5, ha="left")
    _text(bg, x0 + 18, y0 + 47.5, SUPERVISOR, 6.5, ha="left")
    # права частина
    _line(bg, x0 + 65, y0 + 40, x0 + w, y0 + 40, 0.8)                  # позначення
    _text(bg, x0 + 65 + 60, y0 + 47.5, designation, 14)
    _line(bg, x0 + 65, y0 + 15, x0 + w, y0 + 15, 0.8)                  # організація
    _text(bg, x0 + 65 + 60, y0 + 7.5, f"{ORG}\nгрупа {GROUP}", 9)
    _line(bg, x0 + 135, y0 + 15, x0 + 135, y0 + 40, 0.8)               # назва | літера, маса
    _text(bg, x0 + 100, y0 + 27.5, title, 9.5, linespacing=1.3)
    _line(bg, x0 + 135, y0 + 32.5, x0 + w, y0 + 32.5)
    for c, t in ((142.5, "Літ."), (160, "Маса"), (177.5, "Масштаб")):
        _text(bg, x0 + c, y0 + 36.2, t, 7)
    _line(bg, x0 + 150, y0 + 15, x0 + 150, y0 + 40)
    _line(bg, x0 + 170, y0 + 15, x0 + 170, y0 + 40)
    _text(bg, x0 + 142.5, y0 + 28.5, "РГР", 9)
    _text(bg, x0 + 177.5, y0 + 28.5, "—", 9)
    _line(bg, x0 + 135, y0 + 23.5, x0 + w, y0 + 23.5)
    _text(bg, x0 + 143, y0 + 19.2, f"Аркуш {sheet_no}", 8)
    _text(bg, x0 + 168, y0 + 19.2, f"Аркушів {sheets_total}", 8)


def stamp_form2a(bg, sheet_no, designation):
    """Основний напис, форма 2а (185×15 мм) — наступні аркуші."""
    xr, yb = W_MM - FRAME_O, FRAME_O
    x0, y0, w, h = xr - 185, yb, 185, 15
    bg.plot([x0, x0 + w, x0 + w, x0, x0], [y0, y0, y0 + h, y0 + h, y0], color="black", lw=0.8 * MM)
    for c in (7, 17, 40, 55):
        _line(bg, x0 + c, y0, x0 + c, y0 + h)
    for i in (1, 2):
        _line(bg, x0, y0 + 5 * i, x0 + 65, y0 + 5 * i)
    for c, t in zip((3.5, 12, 28.5, 47.5, 60), ("Змн.", "Арк.", "№ докум.", "Підп.", "Дата")):
        _text(bg, x0 + c, y0 + 12.5, t, 7)
    _line(bg, x0 + 65, y0, x0 + 65, y0 + h, 0.8)
    _line(bg, x0 + 65 + 105, y0, x0 + 65 + 105, y0 + h, 0.8)
    _line(bg, x0 + 65 + 105, y0 + 7.5, x0 + w, y0 + 7.5)
    _text(bg, x0 + 65 + 52.5, y0 + 7.5, designation, 14)
    _text(bg, x0 + 65 + 105 + 7.5, y0 + 11.2, "Арк.", 7)
    _text(bg, x0 + 65 + 105 + 7.5, y0 + 3.7, str(sheet_no), 11)
    _text(bg, x0 + 65 + 105 + 7.5, y0 + 3.7, "", 7)


# ------------------------------------------------------------------ розміщення панелей
class Column:
    def __init__(self, fig, bg, x, width, top, bottom):
        self.fig, self.bg, self.x, self.w, self.y, self.bottom = fig, bg, x, width, top, bottom

    def title(self, text, height=8.0):
        _text(self.bg, self.x, self.y - height / 2, text, 13, ha="left", fontweight="bold")
        self.y -= height

    def image(self, num, caption, path, width=None):
        width = width or self.w
        im = Image.open(path).convert("RGB")
        h = width * im.height / im.width
        self.title(f"{num}. {caption}")
        self._check(h)
        ax = self.fig.add_axes([self.x / W_MM, (self.y - h) / H_MM, width / W_MM, h / H_MM])
        ax.imshow(im)
        ax.axis("off")
        ax.set_aspect("auto")
        self.y -= h + 4

    def draw(self, num, caption, height, fn, width=None, inset=(15, 13, 3, 3), n=1, **kw):
        width = width or self.w
        self.title(f"{num}. {caption}")
        self._check(height)
        l, b, r, t = inset
        base_x, base_y = self.x, self.y - height
        if n == 1:
            ax = self.fig.add_axes([(base_x + l) / W_MM, (base_y + b) / H_MM, (width - l - r) / W_MM, (height - b - t) / H_MM])
            fn(ax, **kw)
            ax.set_title("")
        else:
            axs = [self.fig.add_axes([(base_x + l + i * (width - l - r + 12) / n) / W_MM, (base_y + b) / H_MM,
                                      ((width - l - r + 12) / n - 12) / W_MM, (height - b - t) / H_MM]) for i in range(n)]
            fn(axs, **kw)
        self.y -= height + 4

    def text_block(self, caption, lines, size=11, height=None):
        self.title(caption)
        height = height or (len(lines) * 6.0 + 4)
        self._check(height)
        for i, ln in enumerate(lines):
            _text(self.bg, self.x + 1, self.y - 4 - i * 6.0, ln, size, ha="left")
        self.y -= height + 4

    def _check(self, h):
        assert self.y - h >= self.bottom - 0.01, f"панель не вміщується: потрібно {h:.0f} мм, є {self.y - self.bottom:.0f}"


def sheet1(p1):
    fig, bg = _canvas()
    x0, y0, x1, y1 = frame(bg)
    stamp_form1(bg, 1, 3, "Структурні схеми та\nспектрально-часовий\nаналіз сигналів", "РГР-КІ-24-1-02-000 ГЧ")
    top, bottom = y1 - 4, y0 + 4
    xa, wa = x0 + 5, 178.0
    xb, wb = xa + wa + 6, 188.0
    xc, wc = xb + wb + 6, x1 - 5 - (xb + wb + 6)
    a = Column(fig, bg, xa, wa, top, bottom + 55 - 0)
    a.bottom = bottom + 0
    a.image(1, "Функціональна схема тракту", FIG / "fig1_10_chain.png")
    a.image(2, "Неперервний, дискретизований і квантований сигнали", FIG / "fig1_11_quant.png")
    a.image(3, "Аліасинг при піддискретизації (9,5 кГц → 6,5 кГц)", FIG / "fig1_2_aliasing.png")
    a.image(7, "Сигнал до і після фільтрації (спектри)", FIG / "fig1_9_spectra.png")
    b = Column(fig, bg, xb, wb, top, bottom)
    b.image(4, "Спектри при віконному зважуванні (Ханна, Хеммінга, Блекмана)", FIG / "fig1_3_windows.png")
    b.image(5, "Карта нулів і полюсів H(z), одиничне коло |z| = 1", FIG / "fig1_5_polezero.png")
    spec = p1["design"]["spec"]
    b.text_block("8. Вихідні дані та результати синтезу", [
        f"fs = 16 кГц; смуга пропускання 300…3400 Гц, Ap = 1 дБ",
        f"смуги затримування < 100 Гц та > 4500 Гц, As = 40 дБ",
        f"Чебишов I, N = 6, порядок H(z) = 12, 6 біквадів (SOS)",
        f"макс. |p| = {p1['design']['stability']['max_pole_radius']:.4f} < 1 — фільтр стійкий",
        f"затухання: 50 Гц — {spec['att_50hz_db']:.0f} дБ; 100 Гц — {spec['att_100hz_db']:.0f} дБ;",
        f"6,2 кГц — {spec['att_6200hz_db']:.0f} дБ",
        f"SNR: {p1['filtering']['snr_in_db']:.1f} → {p1['filtering']['snr_out_causal_db']:.1f} дБ (каузальний)",
    ], size=11)
    c = Column(fig, bg, xc, wc, top, bottom)
    c.image(6, "АЧХ, ФЧХ і групова затримка синтезованого фільтра", FIG / "fig1_4_response.png")
    c.image(9, "Порівняння апроксимацій: Баттерворта, Чебишова I/II, еліптична", FIG / "fig1_7_alternatives.png")
    return fig


def sheet2(p2, scn, gray):
    fig, bg = _canvas()
    x0, y0, x1, y1 = frame(bg)
    stamp_form2a(bg, 2, "РГР-КІ-24-1-02-000 ГЧ")
    top, bottom = y1 - 4, y0 + 15 + 4
    xa, wa = x0 + 5, 184.0
    xb, wb = xa + wa + 6, 184.0
    xc, wc = xb + wb + 6, x1 - 5 - (xb + wb + 6)
    a = Column(fig, bg, xa, wa, top, bottom)
    a.draw(1, "Блок-схема конвеєра обробки зображень", 66, ex.draw_pipeline, inset=(2, 2, 2, 2), fs=12)
    a.draw(2, "Розподіл пікселів у колірних просторах RGB, HSV, CIELab", 78, ex.draw_colorspaces, inset=(13, 14, 3, 9), n=3, bgr=scn.image)
    a.image(5, "Амплітудний спектр 2D-FFT, маски GLPF і GHPF", FIG / "fig2_6_fft.png")
    a.image(10, "Тестова сцена та опорні точки", FIG / "fig2_1_scene.png")
    b = Column(fig, bg, xb, wb, top, bottom)
    b.draw(3, "Лінійне контрастування та гамма-корекція", 104, ex.draw_contrast, width=150, inset=(16, 14, 4, 9), gray=gray)
    b.image(4, "Гістограми та CDF до і після еквалізації", FIG / "fig2_4_hist.png")
    b.image(11, "Таблиці перетворення яскравості (LUT)", FIG / "fig2_3_lut.png")
    c = Column(fig, bg, xc, wc, top, bottom)
    c.image(12, "Колірні канали R, G, B, H, S, V, L*, a*, b*", FIG / "fig2_2_channels.png")
    c.image(13, "Вплив радіуса зрізу D0 на PSNR (GLPF, ILPF)", FIG / "fig2_7_psnr_d0.png")
    ct = p2["contrast"]
    c.text_block("14. Числові результати частини 2", [
        f"Оцу: t* = {p2['otsu']['own']} (збігається з OpenCV)",
        "еквалізація = cv2.equalizeHist (макс. різниця 0)",
        f"СКВ яскравості: {ct['оригінал']['std']:.1f} → {ct['еквалізація']['std']:.1f} (еквалізація)",
        f"ентропія: {ct['оригінал']['entropy']:.2f} → {ct['CLAHE']['entropy']:.2f} біт (CLAHE)",
        f"GLPF: D0 = {p2['fft']['best_d0']}, PSNR {p2['fft']['psnr_noisy']:.1f} → {max(p2['fft']['psnr_glpf']):.1f} дБ",
        f"відхилення H від OpenCV: {p2['homography']['max_rel_diff_vs_opencv']:.1e}",
        f"автопошук кутів: похибка {p2['auto_detect']['corner_err_px']:.1f} пікс.",
    ], size=11)
    return fig


def sheet3(p2, scn):
    fig, bg = _canvas()
    x0, y0, x1, y1 = frame(bg)
    stamp_form2a(bg, 3, "РГР-КІ-24-1-02-000 ГЧ")
    top, bottom = y1 - 4, y0 + 15 + 4
    xa, wa = x0 + 5, 272.0
    xb, wb = xa + wa + 6, x1 - 5 - (xa + wa + 6)
    a = Column(fig, bg, xa, wa, top, bottom)
    a.image(1, "Придушення гаусового та імпульсного шумів: Box, Gauss, Median, Bilateral", FIG / "fig2_5_filters.png")
    a.draw(2, "Метрики MSE та PSNR, дБ", 112, ex.draw_metric_bars, inset=(15, 13, 3, 9), n=2, part2=p2)
    a.draw(3, "Схема гомографії: опорні точки src та випрямлений кадр dst", 104, ex.draw_homography_scheme, inset=(2, 2, 2, 2), corners=scn.corners)
    b = Column(fig, bg, xb, wb, top, bottom)
    b.image(5, "Випрямлення знака за гомографією (ручні та автоматичні кути)", FIG / "fig2_8_homography.png")
    b.image(4, "Метод Оцу, морфологічне очищення, виділення символів", FIG / "fig2_9_otsu_morph.png", width=200)
    b.image(6, "Контури Собеля, Шарра та Кенні (σ шуму = 8 і 25)", FIG / "fig2_10_edges.png")
    b.image(7, "Точність розпізнавання за кутом повороту та шумом", FIG / "fig2_11_experiment.png", width=200)
    return fig


def main():
    ps.apply()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10,
                         "savefig.bbox": "standard"})
    OUT.mkdir(exist_ok=True)
    p1 = json.load(open(config.RES_DIR / "part1.json", encoding="utf-8"))
    p2 = json.load(open(config.RES_DIR / "part2.json", encoding="utf-8"))
    scn = sc.make_scene("AX7305CE", yaw=28.0, pitch=6.0, roll=3.0, noise_sigma=8.0, blur_sigma=1.0, gamma=1.6)
    gray = ip.to_gray(scn.image)
    for i, fig in enumerate((sheet1(p1), sheet2(p2, scn, gray), sheet3(p2, scn)), start=1):
        fig.savefig(OUT / f"Arkush_{i}.pdf", facecolor="white")
        fig.savefig(OUT / f"Arkush_{i}.png", dpi=110, facecolor="white")
        plt.close(fig)
        print("saved", OUT / f"Arkush_{i}.pdf")


if __name__ == "__main__":
    main()
