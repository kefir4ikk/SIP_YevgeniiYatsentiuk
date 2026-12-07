"""Частина 2: конвеєр обробки зображення та розпізнавання номерного знака. Створює рисунки й results/part2.json."""
from __future__ import annotations

import json
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from . import config, geometry as geo, imgproc as ip, plotstyle as ps, recognition as rec, scene as sc, segmentation as seg


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show(ax, img, title, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, vmin=0 if img.ndim == 2 else None, vmax=255 if img.ndim == 2 and img.dtype == np.uint8 else None, **kw)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def roi_box(corners, w=512, h=256, shape=(720, 960)):
    cx, cy = corners.mean(axis=0)
    x0 = int(np.clip(cx - w / 2, 0, shape[1] - w))
    y0 = int(np.clip(cy - h / 2, 0, shape[0] - h))
    return x0, y0, x0 + w, y0 + h


def main() -> dict:
    ps.apply()
    config.FIG_DIR.mkdir(exist_ok=True)
    config.RES_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(config.SEED)
    res: dict = {}

    scn = sc.make_scene("AX7305CE", yaw=28.0, pitch=6.0, roll=3.0, noise_sigma=8.0, blur_sigma=1.0, gamma=1.6)
    sc.save_scene(scn)
    img, clean, corners = scn.image, scn.clean, scn.corners
    res["scene"] = {"size": list(img.shape[1::-1]), "text": scn.plate.text, "params": scn.params,
                    "corners": corners.round(2).tolist()}

    # ============================================================ 2.1 сцена, канали, амплітудні перетворення
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1.4, 1]})
    ax[0].imshow(rgb(img))
    quad = np.vstack([corners, corners[:1]])
    ax[0].plot(quad[:, 0], quad[:, 1], "-", color="#ffcc00", lw=1.2)
    for i, (x, y) in enumerate(corners):
        ax[0].plot(x, y, "o", color="red", ms=4)
        ax[0].annotate(f"P{i+1}", (x, y), xytext=(x + (-26 if i in (0, 3) else 8), y + (-10 if i < 2 else 16)),
                       color="#ffcc00", fontsize=8)
    ax[0].set_title("а) вхідна сцена та опорні точки P1…P4", fontsize=8)
    ax[0].axis("off")
    ax[1].imshow(rgb(scn.plate.image))
    ax[1].set_title("б) еталонний знак (істина)", fontsize=8)
    ax[1].axis("off")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_1_scene.png")

    ch = ip.split_channels(img)
    fig, axs = plt.subplots(3, 3, figsize=(6.7, 5.2))
    names = [["R", "G", "B"], ["H", "S", "V"], ["L*", "a*", "b*"]]
    for r_, row in enumerate(names):
        for c_, nm in enumerate(row):
            show(axs[r_, c_], ch[nm], f"канал {nm}")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_2_channels.png")
    gray = ip.to_gray(img)
    res["channels"] = {k: {"mean": float(v.mean()), "std": float(v.std())} for k, v in ch.items()}

    gamma_corr = 0.5
    lut = ip.gamma_lut(gamma_corr)
    g_gamma = ip.apply_lut(gray, lut)
    g_eq, lut_eq = ip.equalize(gray)
    g_clahe = ip.clahe(gray, clip=3.0, grid=8)
    res["equalize_check_max_diff_vs_opencv"] = int(np.abs(g_eq.astype(int) - cv2.equalizeHist(gray).astype(int)).max())
    res["contrast"] = {"оригінал": ip.contrast_metrics(gray), "гамма γ=0,5": ip.contrast_metrics(g_gamma),
                       "еквалізація": ip.contrast_metrics(g_eq), "CLAHE": ip.contrast_metrics(g_clahe)}

    fig = plt.figure(figsize=(6.7, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.1])
    axl = fig.add_subplot(gs[0, :])
    xs = np.arange(256)
    for gm, col in ((0.4, "green"), (1.0, "gray"), (1.6, "red"), (2.2, "purple")):
        axl.plot(xs, ip.gamma_lut(gm), color=ps.COLORS[col], label=f"γ = {gm}")
    axl.plot(xs, lut_eq, color=ps.COLORS["blue"], ls="--", label="еквалізація (LUT = CDF)")
    axl.set(xlabel="вхідний рівень r", ylabel="вихідний рівень s", title="а) таблиці перетворення яскравості (LUT)", xlim=(0, 255), ylim=(0, 255))
    axl.legend(ncol=5, fontsize=7, loc="lower right")
    for i, (im_, nm) in enumerate(((gray, "оригінал"), (g_gamma, "гамма γ = 0,5"), (g_eq, "еквалізація"), (g_clahe, "CLAHE"))):
        a_ = fig.add_subplot(gs[1, i])
        show(a_, im_, f"{'бвгд'[i]}) {nm}")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_3_lut.png")

    fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.0))
    for im_, nm, col in ((gray, "оригінал", "gray"), (g_gamma, "гамма", "green"), (g_eq, "еквалізація", "blue"),
                         (g_clahe, "CLAHE", "red")):
        hist, cdf = ip.histogram_cdf(im_)
        if nm != "еквалізація":          # гребінець розрідженої гістограми після еквалізації лише заважає читанню
            ax[0].plot(xs, hist / hist.sum(), color=ps.COLORS[col], lw=0.9, label=nm)
        ax[1].plot(xs, cdf, color=ps.COLORS[col], lw=1.0, label=nm)
    ax[0].set(xlabel="рівень яскравості", ylabel="частка пікселів", yscale="log", title="а) гістограми (без еквалізованої)")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[1].set(xlabel="рівень яскравості", ylabel="CDF", title="б) кумулятивні функції розподілу", xlim=(0, 255))
    ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_4_hist.png")

    # ============================================================ 2.2 шум, фільтри, 2D-ШПФ
    x0, y0, x1, y1 = roi_box(corners)
    ref = ip.apply_lut(ip.to_gray(clean), lut)[y0:y1, x0:x1]
    noisy_g = ip.add_gaussian_noise(ref, 20.0, rng)
    noisy_sp = ip.add_salt_pepper(ref, 0.04, rng)
    table = {}
    outputs = {}
    for tag, noisy in (("гауссів σ=20", noisy_g), ("імпульсний 4 %", noisy_sp)):
        row = {"без фільтра": {"mse": ip.mse(ref, noisy), "psnr": ip.psnr(ref, noisy)}}
        outs = {"шумне": noisy}
        for fname, fn in ip.FILTERS.items():
            o = fn(noisy)
            row[fname] = {"mse": ip.mse(ref, o), "psnr": ip.psnr(ref, o)}
            outs[fname] = o
        table[tag] = row
        outputs[tag] = outs
    res["filters"] = table

    fig, axs = plt.subplots(2, 5, figsize=(6.7, 3.4))
    for r_, (tag, outs) in enumerate(outputs.items()):
        for c_, (nm, im_) in enumerate(outs.items()):
            psn = ip.psnr(ref, im_)
            show(axs[r_, c_], im_, f"{nm.split(' ')[0]}\n{psn:.1f} дБ" if c_ else f"{tag}\n{psn:.1f} дБ")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.02)
    ps.save(fig, config.FIG_DIR / "fig2_5_filters.png")

    # згортка: пряма та через ШПФ
    k = ip.gaussian_kernel(5, 1.2)
    cv = ip.circular_vs_linear(noisy_g, k)
    res["convolution"] = {**cv, "direct_vs_opencv_max_diff": float(np.max(np.abs(
        ip.convolve2d_direct(noisy_g, k)[2:-2, 2:-2] - cv2.filter2D(noisy_g.astype(np.float64), -1, k, borderType=cv2.BORDER_CONSTANT)[2:-2, 2:-2])))}

    d0_list = [8, 16, 32, 48, 64, 96, 128, 160, 192, 256, 384]
    curve = {"GLPF": [], "ILPF": []}
    for d0 in d0_list:
        curve["GLPF"].append(ip.psnr(ref, ip.frequency_filter(noisy_g, ip.gaussian_lowpass, d0)))
        curve["ILPF"].append(ip.psnr(ref, ip.frequency_filter(noisy_g, ip.ideal_lowpass, d0)))
    best_d0 = d0_list[int(np.argmax(curve["GLPF"]))]
    res["fft"] = {"d0": d0_list, "psnr_glpf": curve["GLPF"], "psnr_ilpf": curve["ILPF"], "best_d0": best_d0,
                  "psnr_noisy": ip.psnr(ref, noisy_g)}
    glpf = ip.frequency_filter(noisy_g, ip.gaussian_lowpass, best_d0)
    ghpf = ip.frequency_filter(noisy_g, ip.gaussian_highpass, 30)
    shape_p = (2 * ref.shape[0], 2 * ref.shape[1])

    fig, axs = plt.subplots(2, 3, figsize=(6.7, 4.4))
    show(axs[0, 0], ip.log_spectrum(noisy_g), "а) спектр log(1+|F|)")
    show(axs[0, 1], ip.gaussian_lowpass(shape_p, best_d0), f"б) маска ГФНЧ, D0 = {best_d0}")
    show(axs[0, 2], ip.gaussian_highpass(shape_p, 30), "в) маска ГФВЧ, D0 = 30")
    show(axs[1, 0], noisy_g, f"г) шумне, {ip.psnr(ref, noisy_g):.1f} дБ")
    show(axs[1, 1], glpf.astype(np.uint8), f"д) ГФНЧ, {ip.psnr(ref, glpf):.1f} дБ")
    show(axs[1, 2], np.clip(ghpf * 3, 0, 255).astype(np.uint8), "е) ГФВЧ (×3, межі)")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_6_fft.png")

    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(d0_list, curve["GLPF"], "o-", color=ps.COLORS["blue"], label="ГФНЧ")
    ax.plot(d0_list, curve["ILPF"], "s--", color=ps.COLORS["red"], label="ідеальний ФНЧ (дзвін)")
    ax.axhline(res["fft"]["psnr_noisy"], color=ps.COLORS["gray"], ls=":", label="без фільтра")
    ax.axhline(table["гауссів σ=20"]["Гаусівський 5×5, σ=1,2"]["psnr"], color=ps.COLORS["green"], ls="-.", label="просторовий Гауса 5×5")
    ax.set(xlabel="радіус зрізу D0, пікселі", ylabel="PSNR, дБ", xscale="log", title="Вплив D0 на якість частотної фільтрації")
    ax.legend(fontsize=7)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_7_psnr_d0.png")

    # ============================================================ 2.3 гомографія
    manual = corners + rng.normal(0.0, 1.0, corners.shape)         # ручний вибір точок із похибкою ~1 піксель
    dst = np.array([[0, 0], [519, 0], [519, 111], [0, 111]], float)
    h_own = geo.dlt_homography(geo.order_corners(manual), dst)
    h_cv = cv2.getPerspectiveTransform(geo.order_corners(manual).astype(np.float32), dst.astype(np.float32))
    h_cv = h_cv / h_cv[2, 2]
    map_own = geo.apply_homography(h_own, geo.order_corners(manual))
    map_cv = geo.apply_homography(h_cv, geo.order_corners(manual))
    res["homography"] = {
        "H": h_own.tolist(), "det": float(np.linalg.det(h_own)),
        "max_rel_diff_vs_opencv": float(np.max(np.abs(h_own - h_cv) / np.maximum(np.abs(h_cv), 1e-9))),
        "reprojection_err_own_px": float(np.max(np.linalg.norm(map_own - dst, axis=1))),
        "reprojection_err_cv_px": float(np.max(np.linalg.norm(map_cv - dst, axis=1))),
        "manual_corner_err_px": geo.corner_error(manual, corners),
    }
    plate_ref_g = ip.to_gray(scn.plate.image)
    interp = {}
    for nm, flag in (("найближчий сусід", cv2.INTER_NEAREST), ("білінійна", cv2.INTER_LINEAR), ("бікубічна", cv2.INTER_CUBIC)):
        rect_i, _ = geo.rectify(img, manual, interpolation=flag)
        interp[nm] = ip.psnr_affine(plate_ref_g, ip.to_gray(rect_i))
    res["interpolation_psnr"] = interp
    rect, _ = geo.rectify(img, manual)
    rect_gt, _ = geo.rectify(clean, corners)
    res["rectified_psnr_vs_reference"] = ip.psnr_affine(plate_ref_g, ip.to_gray(rect))

    auto = geo.find_plate_quad(img)
    res["auto_detect"] = {"found": auto is not None,
                          "corner_err_px": None if auto is None else geo.corner_error(auto, corners)}
    fig, ax = plt.subplots(1, 3, figsize=(6.7, 2.6), gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
    ax[0].imshow(rgb(img[y0:y1, x0:x1]))
    qq = np.vstack([manual, manual[:1]]) - [x0, y0]
    ax[0].plot(qq[:, 0], qq[:, 1], "-o", color="#ffcc00", ms=3, lw=1.0)
    if auto is not None:
        qa = np.vstack([auto, auto[:1]]) - [x0, y0]
        ax[0].plot(qa[:, 0], qa[:, 1], "--", color="cyan", lw=1.0)
    ax[0].set_title("а) вхід: ручні (жовтий) та авто (блакитний) кути", fontsize=7)
    ax[0].axis("off")
    ax[1].imshow(rgb(rect))
    ax[1].set_title("б) після гомографії", fontsize=8)
    ax[1].axis("off")
    ax[2].imshow(rgb(scn.plate.image))
    ax[2].set_title("в) істинний знак", fontsize=8)
    ax[2].axis("off")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_8_homography.png")

    # ============================================================ 2.4 Оцу, морфологія, межі
    rgray = ip.clahe(ip.to_gray(rect), clip=2.0, grid=4)
    t_own = seg.otsu_threshold(cv2.GaussianBlur(rgray, (3, 3), 0))
    t_cv, _ = cv2.threshold(cv2.GaussianBlur(rgray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    res["otsu"] = {"own": t_own, "opencv": float(t_cv)}
    gray_p, mask, t_used = rec.prepare_binary(rect)
    raw_bin, _ = seg.binarize_dark_on_light(cv2.GaussianBlur(gray_p, (3, 3), 0))
    boxes = seg.find_characters(mask)
    res["segmentation"] = {"n_boxes": len(boxes), "boxes": boxes,
                           "mask_nonzero_before": int((raw_bin > 0).sum()), "mask_nonzero_after": int((mask > 0).sum())}
    fig, axs = plt.subplots(2, 3, figsize=(6.7, 3.6))
    show(axs[0, 0], rgray, "а) яскравість + CLAHE")
    hist, _ = ip.histogram_cdf(rgray)
    axs[0, 1].bar(np.arange(256), hist, width=1.0, color=ps.COLORS["gray"])
    axs[0, 1].axvline(t_own, color=ps.COLORS["red"], lw=1.5, label=f"t* = {t_own}")
    axs[0, 1].set(title="б) гістограма та поріг Оцу", yticks=[])
    axs[0, 1].legend(fontsize=7)
    show(axs[0, 2], raw_bin, "в) бінаризація")
    show(axs[1, 0], mask, "г) відкриття + закриття")
    ov = rgb(rect).copy()
    for (bx, by, bw, bh) in boxes:
        cv2.rectangle(ov, (bx, by), (bx + bw, by + bh), (255, 0, 0), 1)
    show(axs[1, 1], ov, f"д) рамки символів ({len(boxes)})")
    outp = rec.recognize_template(rect)
    axs[1, 2].axis("off")
    axs[1, 2].text(0.5, 0.5, f"розпізнано:\n{outp['text']}", ha="center", va="center", fontsize=13, family="DejaVu Sans Mono")
    axs[1, 2].set_title("е) результат", fontsize=8)
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_9_otsu_morph.png")
    res["recognition_main"] = {"template": outp["text"], "tesseract": rec.recognize_tesseract(rect),
                               "truth": scn.plate.text, "scores": [round(float(v), 3) for v in outp["scores"]]}

    # межі: порівняння на двох рівнях шуму
    truth_edges = seg.true_edges(scn.plate.glyph_mask)
    edge_rows = {}
    edge_imgs = {}
    for sigma in (8.0, 25.0):
        sc2 = sc.make_scene("AX7305CE", yaw=28.0, pitch=6.0, roll=3.0, noise_sigma=sigma, seed=config.SEED + int(sigma))
        rect2, _ = geo.rectify(sc2.image, sc2.corners)
        g2 = ip.to_gray(rect2)
        results = {
            "Собель": seg.threshold_magnitude(seg.sobel_magnitude(g2), 0.30),
            "Шарр": seg.threshold_magnitude(seg.scharr_magnitude(g2), 0.30),
            "Кенні": seg.canny(g2),
        }
        # порівняння лише в області символів
        x0z, y0z, x1z, y1z = seg.text_zone(g2.shape)
        zone = np.zeros_like(truth_edges)
        zone[y0z:y1z, x0z:x1z] = 255
        edge_rows[f"σ={sigma:g}"] = {nm: seg.edge_scores(cv2.bitwise_and(e, zone), cv2.bitwise_and(truth_edges, zone), tol=2)
                                      for nm, e in results.items()}
        edge_imgs[sigma] = (g2, results)
    res["edges"] = edge_rows
    fig, axs = plt.subplots(2, 4, figsize=(6.7, 2.9))
    for r_, sigma in enumerate((8.0, 25.0)):
        g2, results = edge_imgs[sigma]
        show(axs[r_, 0], g2, f"σ шуму = {sigma:g}")
        for c_, (nm, e) in enumerate(results.items(), start=1):
            show(axs[r_, c_], e, f"{nm}, F1 = {edge_rows[f'σ={sigma:g}'][nm]['f1']:.2f}")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_10_edges.png")

    # ============================================================ експеримент: розпізнавання
    py = random.Random(config.SEED)
    yaws = [0, 15, 30, 45, 60]
    sigmas = [0, 15, 30, 45, 60]
    n_trials = 12
    have_t = rec.HAS_TESSERACT
    grid = {"template": np.zeros((len(yaws), len(sigmas))), "tesseract": np.zeros((len(yaws), len(sigmas))),
            "no_rectify": np.zeros((len(yaws), len(sigmas)))}
    auto_ok = np.zeros(len(yaws))
    auto_acc = np.zeros(len(yaws))
    t_start = time.perf_counter()
    for i, yaw in enumerate(yaws):
        for j, sg in enumerate(sigmas):
            for _ in range(n_trials):
                txt = sc.random_text(py)
                s2 = sc.make_scene(txt, yaw=float(yaw), pitch=py.uniform(-4, 8), roll=py.uniform(-4, 4), noise_sigma=float(sg),
                                   blur_sigma=1.0, gamma=1.6, seed=py.randrange(10 ** 6))
                pert = s2.corners + np.random.default_rng(py.randrange(10 ** 6)).normal(0, 1.0, (4, 2))
                rect_e, _ = geo.rectify(s2.image, pert)
                grid["template"][i, j] += rec.recognize_template(rect_e)["text"] == txt
                if have_t:
                    grid["tesseract"][i, j] += rec.recognize_tesseract(rect_e) == txt
                bx, by, bw, bh = cv2.boundingRect(s2.corners.astype(np.float32))
                crop = cv2.resize(s2.image[max(by, 0):by + bh, max(bx, 0):bx + bw], config.PLATE_SIZE)
                grid["no_rectify"][i, j] += rec.recognize_template(crop)["text"] == txt
                if sg == 15:
                    q = geo.find_plate_quad(s2.image)
                    if q is not None and geo.corner_error(q, s2.corners) < 25:
                        auto_ok[i] += 1
                        auto_acc[i] += rec.recognize_template(geo.rectify(s2.image, q)[0])["text"] == txt
    n_cell = n_trials
    res["experiment"] = {
        "yaws": yaws, "sigmas": sigmas, "trials_per_cell": n_trials, "seconds": time.perf_counter() - t_start,
        "tesseract_available": have_t,
        "accuracy_template": (grid["template"] / n_cell).tolist(),
        "accuracy_tesseract": (grid["tesseract"] / n_cell).tolist() if have_t else None,
        "accuracy_no_rectify": (grid["no_rectify"] / n_cell).tolist(),
        "auto_detect_rate": (auto_ok / n_trials).tolist(),
        "auto_end_to_end": (auto_acc / n_trials).tolist(),
        "overall": {k: float(v.sum() / v.size / n_cell) for k, v in grid.items() if k != "tesseract" or have_t},
    }
    fig, axs = plt.subplots(1, 3 if have_t else 2, figsize=(6.7, 2.7))
    keys = [("template", "а) шаблони + гомографія"), ("tesseract", "б) Tesseract + гомографія"), ("no_rectify", "в) без випрямлення")]
    if not have_t:
        keys = [keys[0], keys[2]]
    for a_, (kk, ttl) in zip(np.atleast_1d(axs), keys):
        im = a_.imshow(grid[kk] / n_cell, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        a_.set_xticks(range(len(sigmas)), [str(v) for v in sigmas])
        a_.set_yticks(range(len(yaws)), [f"{v}°" for v in yaws])
        a_.set_xlabel("σ шуму")
        a_.set_title(ttl, fontsize=8)
        a_.grid(False)
        for ii in range(len(yaws)):
            for jj in range(len(sigmas)):
                a_.text(jj, ii, f"{grid[kk][ii, jj] / n_cell:.2f}", ha="center", va="center", fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("кут повороту (yaw)")
    fig.tight_layout()
    ps.save(fig, config.FIG_DIR / "fig2_11_experiment.png")

    (config.RES_DIR / "part2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    out = main()
    for k in ("homography", "otsu", "auto_detect", "recognition_main", "equalize_check_max_diff_vs_opencv", "convolution",
              "interpolation_psnr", "rectified_psnr_vs_reference"):
        print(k, json.dumps(out[k], ensure_ascii=False, default=float)[:300])
    print(json.dumps(out["experiment"], ensure_ascii=False, indent=0, default=float)[:1800])
