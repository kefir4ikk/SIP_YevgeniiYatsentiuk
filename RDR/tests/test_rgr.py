"""Модульні тести РГР (unittest): синтез фільтра, SNR, гомографія, Оцу, еквалізація, розпізнавання."""
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sip_rgr import config, geometry as geo, iir_design as iir, imgproc as ip, recognition as rec  # noqa: E402
from sip_rgr import scene as sc, segmentation as seg, signals, spectral  # noqa: E402


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.own = iir.design_bandpass()
        cls.ref = iir.reference_design()

    def test_matches_scipy(self):
        diff = iir.compare_with_reference(self.own, self.ref)
        self.assertLess(diff["max_abs_diff_H"], 1e-8)
        self.assertLess(diff["max_pole_diff"], 1e-9)

    def test_specification(self):
        spec = iir.check_spec(self.own)
        self.assertGreaterEqual(spec["passband_min_db"], -config.AP_DB - 1e-6)
        self.assertLessEqual(spec["passband_max_db"], 1e-6)
        self.assertGreaterEqual(spec["att_low_stop_db"], config.AS_DB)
        self.assertGreaterEqual(spec["att_high_stop_db"], config.AS_DB)

    def test_stability_and_zeros(self):
        st = iir.stability(self.own)
        self.assertTrue(st["stable"])
        self.assertEqual(st["n_poles"], 2 * config.FILTER_ORDER)
        self.assertTrue(np.allclose(np.sort(np.real(self.own.z)), [-1] * 6 + [1] * 6, atol=1e-9))

    def test_direct_form_is_fragile(self):
        sens = iir.coefficient_sensitivity(self.own)
        self.assertGreater(sens["direct_Q3.12_max_radius"], 1.0)
        self.assertLess(sens["sos_Q3.12_max_radius"], 1.0)

    def test_order_estimates(self):
        n, _ = signal.cheb1ord(config.BAND_PASS, config.BAND_STOP, config.AP_DB, config.AS_DB, fs=config.FS)
        self.assertEqual(n, config.FILTER_ORDER)

    def test_prewarp_formula(self):
        self.assertAlmostEqual(iir.prewarp(1000.0, 16000.0), 2 * 16000 * np.tan(np.pi / 16), places=9)


class SignalTests(unittest.TestCase):
    def test_snr_definition(self):
        s = np.ones(100)
        self.assertAlmostEqual(signals.snr_db(s, s + 0.1), 20.0, places=6)

    def test_alias_frequency(self):
        al = signals.aliasing_demo()
        self.assertEqual(al["alias"], 6500.0)

    def test_filtering_improves_snr(self):
        s = signals.clean_speech()
        noise, _ = signals.interference()
        sos = iir.design_bandpass().sos
        y, y_ref = signal.sosfilt(sos, s + noise), signal.sosfilt(sos, s)
        self.assertGreater(signals.snr_db(y_ref[2000:], y[2000:]), signals.snr_db(s, s + noise) + 10)

    def test_window_sidelobes(self):
        self.assertAlmostEqual(spectral.window_metrics("Хеммінга")["sidelobe_db"], -42.7, delta=0.6)
        self.assertAlmostEqual(spectral.window_metrics("Блекмена")["sidelobe_db"], -58.1, delta=0.8)
        self.assertAlmostEqual(spectral.window_metrics("Ханна")["enbw_bins"], 1.5, places=2)


class ImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = sc.make_scene("AX7305CE", yaw=28.0)
        cls.gray = ip.to_gray(cls.scene.image)

    def test_equalize_equals_opencv(self):
        out, _ = ip.equalize(self.gray)
        self.assertEqual(int(np.abs(out.astype(int) - cv2.equalizeHist(self.gray).astype(int)).max()), 0)

    def test_gamma_lut_monotone_and_ends(self):
        lut = ip.gamma_lut(0.5)
        self.assertEqual((int(lut[0]), int(lut[255])), (0, 255))
        self.assertTrue(np.all(np.diff(lut.astype(int)) >= 0))

    def test_otsu_equals_opencv(self):
        t_cv, _ = cv2.threshold(self.gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self.assertEqual(seg.otsu_threshold(self.gray), int(t_cv))

    def test_psnr_mse(self):
        a = np.full((8, 8), 100, np.uint8)
        b = a + 10
        self.assertAlmostEqual(ip.mse(a, b), 100.0)
        self.assertAlmostEqual(ip.psnr(a, b), 10 * np.log10(255 ** 2 / 100), places=9)

    def test_median_beats_mean_on_impulse_noise(self):
        rng = np.random.default_rng(0)
        ref = np.tile(np.linspace(40, 200, 128).astype(np.uint8), (128, 1))
        noisy = ip.add_salt_pepper(ref, 0.05, rng)
        self.assertGreater(ip.psnr(ref, cv2.medianBlur(noisy, 5)), ip.psnr(ref, cv2.blur(noisy, (5, 5))))

    def test_padding_removes_circular_error(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (64, 64)).astype(np.uint8)
        res = ip.circular_vs_linear(img, ip.gaussian_kernel(5, 1.2))
        self.assertGreater(res["max_err_circular"], 1.0)
        self.assertLess(res["max_err_padded"], 1e-9)

    def test_direct_convolution_matches_opencv(self):
        k = ip.gaussian_kernel(5, 1.2)
        a = ip.convolve2d_direct(self.gray, k)[3:-3, 3:-3]
        b = cv2.filter2D(self.gray.astype(np.float64), -1, k, borderType=cv2.BORDER_CONSTANT)[3:-3, 3:-3]
        self.assertLess(float(np.max(np.abs(a - b))), 1e-9)


class GeometryTests(unittest.TestCase):
    def test_homography_maps_corners(self):
        src = np.array([[10, 20], [300, 40], [310, 120], [5, 100]], float)
        dst = np.array([[0, 0], [519, 0], [519, 111], [0, 111]], float)
        h = geo.dlt_homography(src, dst)
        self.assertLess(np.max(np.abs(geo.apply_homography(h, src) - dst)), 1e-8)
        self.assertAlmostEqual(h[2, 2], 1.0)

    def test_homography_matches_opencv(self):
        src = np.array([[10, 20], [300, 40], [310, 120], [5, 100]], float)
        dst = np.array([[0, 0], [519, 0], [519, 111], [0, 111]], float)
        h_cv = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
        self.assertLess(np.max(np.abs(geo.dlt_homography(src, dst) / h_cv * h_cv[2, 2] - 1)), 1e-4)

    def test_identity(self):
        pts = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
        self.assertLess(np.max(np.abs(geo.dlt_homography(pts, pts) - np.eye(3))), 1e-9)

    def test_order_corners(self):
        pts = np.array([[100, 50], [0, 0], [0, 50], [100, 0]], float)
        self.assertTrue(np.array_equal(geo.order_corners(pts), [[0, 0], [100, 0], [100, 50], [0, 50]]))

    def test_auto_detection_close_to_truth(self):
        s = sc.make_scene("AX7305CE", yaw=20.0)
        quad = geo.find_plate_quad(s.image)
        self.assertIsNotNone(quad)
        self.assertLess(geo.corner_error(quad, s.corners), 10.0)


class RecognitionTests(unittest.TestCase):
    def test_recognition_over_random_plates(self):
        py = random.Random(5)
        for i in range(12):
            txt = sc.random_text(py)
            s = sc.make_scene(txt, yaw=py.choice([0.0, 20.0, 40.0]), noise_sigma=15.0, seed=i + 1)
            rect, _ = geo.rectify(s.image, s.corners)
            self.assertEqual(rec.recognize_template(rect)["text"], txt, msg=txt)

    def test_format_fix(self):
        self.assertEqual(rec.apply_format("0X73O5CE"), "OX7305CE")
        self.assertEqual(rec.apply_format("ax 7305 ce"), "AX7305CE")

    def test_merged_characters_are_split(self):
        s = sc.make_scene("MH8906XO", yaw=30.0, noise_sigma=10.0)
        rect, _ = geo.rectify(s.image, s.corners)
        self.assertEqual(len(rec.recognize_template(rect)["boxes"]), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
