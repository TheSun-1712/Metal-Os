import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CAD_DIR = REPO_ROOT / "output" / "sample_views"
SPEC_PATH = CAD_DIR / "spec.json"
TOP_MASK_PATH = CAD_DIR / "top_mask.png"
TOP_SHADED_PATH = CAD_DIR / "top_shaded.png"


def _make_charuco_image(
    px_per_mm: float = 5.0,
    squares_x: int = 7,
    squares_y: int = 5,
    square_mm: float = 20.0,
    marker_mm: float = 15.0,
    margin_px: int = 40,
) -> tuple[np.ndarray, float]:
    """Render a synthetic ChArUco board with exact known mm/px scale."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y),
        square_mm / 1000.0,
        marker_mm / 1000.0,
        dictionary,
    )
    w_px = int(round(squares_x * square_mm * px_per_mm)) + 2 * margin_px
    h_px = int(round(squares_y * square_mm * px_per_mm)) + 2 * margin_px
    img = board.generateImage((w_px, h_px), marginSize=margin_px, borderBits=1)
    return img, 1.0 / px_per_mm


def _warp_on_padded_canvas(
    img: np.ndarray,
    scale: float,
    angle_deg: float,
    shift_xy: tuple[float, float],
    canvas_wh: tuple[int, int],
    border_value: int,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Apply similarity transform centered on img onto an expanded canvas (no clipping)."""
    h, w = img.shape[:2]
    cw, ch = canvas_wh
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    M[0, 2] += (cw / 2.0 - w / 2.0) + shift_xy[0]
    M[1, 2] += (ch / 2.0 - h / 2.0) + shift_xy[1]
    return cv2.warpAffine(
        img,
        M,
        (cw, ch),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _apply_luminosity_and_ramp(
    img: np.ndarray,
    gain: float,
    offset: float,
    ramp_x: float,
    ramp_y: float,
    fg_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply deterministic contrast/brightness + 2D linear illumination ramp."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(1, w - 1)) - 0.5
    yn = (yy / max(1, h - 1)) - 0.5
    ramp = ramp_x * xn + ramp_y * yn
    out = img.astype(np.float32) * gain + offset + ramp
    if fg_mask is not None:
        # Keep background realistic & non-inverted while ramping the scene
        bg = np.clip(img.astype(np.float32) * min(gain, 1.0) + 0.3 * ramp, 5.0, 70.0)
        out = np.where(fg_mask > 0, out, bg)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _add_specular_glare(
    img: np.ndarray,
    centers: list[tuple[int, int]],
    amplitudes: list[float],
    sigmas: list[float],
    fg_mask: np.ndarray,
) -> np.ndarray:
    """Add smooth Gaussian specular glare highlights clipped at 255 inside part metal."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = img.astype(np.float32)
    for (cx, cy), amp, sig in zip(centers, amplitudes, sigmas):
        blob = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig ** 2))
        out += np.where(fg_mask > 0, blob, 0.0)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _bbox_iou(b1: list[int | float], b2: list[int | float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0.0 else 0.0


class TestMetalOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cad_mask = cv2.imread(str(TOP_MASK_PATH), cv2.IMREAD_GRAYSCALE)
        cls.cad_shaded = cv2.imread(str(TOP_SHADED_PATH), cv2.IMREAD_GRAYSCALE)
        with open(SPEC_PATH, "r", encoding="utf-8") as f:
            cls.spec = json.load(f)
        cls.top_spec = cls.spec["views"]["top (+Z)"]
        assert cls.cad_mask is not None and cls.cad_shaded is not None

    # 1. Implementation Plan Check
    def test_implementation_plan_exists_and_complete(self) -> None:
        plan_path = REPO_ROOT / "implementation_plan.md"
        self.assertTrue(plan_path.is_file(), "implementation_plan.md must exist at repo root")
        text = plan_path.read_text(encoding="utf-8").lower()
        for keyword in (
            "track a",
            "metrology_check.py",
            "track b",
            "defect_check.py",
            "minimal",
            "verification",
        ):
            self.assertIn(keyword, text, f"implementation_plan.md missing '{keyword}'")

    # 2. Track A — ChArUco Calibration
    def test_charuco_calibration_accuracy(self) -> None:
        import metrology_check

        # 2a. Nominal synthetic ChArUco board
        board_nom, true_scale = _make_charuco_image(px_per_mm=5.0)
        res_nom = metrology_check.calibrate_charuco(board_nom)
        self.assertGreaterEqual(res_nom["num_corners"], 12)
        self.assertLessEqual(abs(res_nom["mm_per_px"] - true_scale) / true_scale, 0.02)
        self.assertAlmostEqual(res_nom["px_per_mm"], 1.0 / res_nom["mm_per_px"], places=3)

        # 2b. Rotated, translated, rescaled ChArUco board
        scale_factor = 0.85
        true_posed_scale = true_scale / scale_factor
        board_posed = _warp_on_padded_canvas(
            board_nom,
            scale=scale_factor,
            angle_deg=17.0,
            shift_xy=(38.0, -24.0),
            canvas_wh=(1050, 820),
            border_value=255,
        )
        res_posed = metrology_check.calibrate_charuco(board_posed)
        self.assertGreaterEqual(res_posed["num_corners"], 12)
        self.assertLessEqual(
            abs(res_posed["mm_per_px"] - true_posed_scale) / true_posed_scale, 0.02
        )

        # 2c. Blurred + noisy ChArUco board
        rng = np.random.default_rng(42)
        blurred = cv2.GaussianBlur(board_posed, (3, 3), 0.8)
        noisy = np.clip(
            blurred.astype(np.float32) + rng.normal(0.0, 6.0, blurred.shape),
            0,
            255,
        ).astype(np.uint8)
        res_noisy = metrology_check.calibrate_charuco(noisy)
        self.assertGreaterEqual(res_noisy["num_corners"], 12)
        self.assertLessEqual(
            abs(res_noisy["mm_per_px"] - true_posed_scale) / true_posed_scale, 0.02
        )

        # 2d. Blank board raises ValueError
        blank = np.full((300, 400), 200, dtype=np.uint8)
        with self.assertRaises(ValueError):
            metrology_check.calibrate_charuco(blank)

    # 3. Track A — Nominal & Rotated/Translated Pose
    def test_track_a_nominal_and_posed_views(self) -> None:
        import metrology_check

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 3a. Direct CAD binary mask
            ov_mask = tmp_dir / "ov_mask.png"
            res_mask = metrology_check.inspect_metrology(
                self.cad_mask, cad_dir=CAD_DIR, out_overlay=ov_mask
            )
            self._assert_metrology_pass(res_mask, ov_mask, expected_scale_source="cad_default")

            # 3b. Direct CAD shaded image
            ov_shaded = tmp_dir / "ov_shaded.png"
            res_shaded = metrology_check.inspect_metrology(
                self.cad_shaded, cad_dir=CAD_DIR, out_overlay=ov_shaded
            )
            self._assert_metrology_pass(res_shaded, ov_shaded, expected_scale_source="cad_default")

            # 3c. Rotated + translated + rescaled shaded part on padded canvas + ChArUco calib
            scale_factor = 0.85
            posed_part = _warp_on_padded_canvas(
                self.cad_shaded,
                scale=scale_factor,
                angle_deg=18.0,
                shift_xy=(35.0, 22.0),
                canvas_wh=(2000, 1100),
                border_value=24,
                interp=cv2.INTER_LINEAR,
            )
            calib_img, _ = _make_charuco_image(px_per_mm=10.0 * scale_factor)
            ov_posed = tmp_dir / "ov_posed.png"
            res_posed = metrology_check.inspect_metrology(
                posed_part,
                cad_dir=CAD_DIR,
                calib_image=calib_img,
                out_overlay=ov_posed,
            )
            self._assert_metrology_pass(res_posed, ov_posed, expected_scale_source="charuco")

    def _assert_metrology_pass(
        self, res: dict, overlay_path: Path, expected_scale_source: str
    ) -> None:
        self.assertEqual(res["status"], "PASS", f"Expected PASS, got failing={res.get('failing_features')}")
        self.assertEqual(res["scale_source"], expected_scale_source)
        self.assertEqual(res["missing_holes"], [])
        self.assertEqual(res["extra_holes"], [])
        self.assertEqual(res["failing_features"], [])

        for dim_key in ("width", "height"):
            dim = res["outer_dimensions"][dim_key]
            self.assertTrue(dim["pass"])
            self.assertLessEqual(abs(dim["delta_mm"]), 0.5)

        self.assertEqual(len(res["circular_holes"]), 2)
        for h in res["circular_holes"]:
            self.assertTrue(h["pass"])
            self.assertLessEqual(abs(h["delta_mm"]), 0.5)
            self.assertLessEqual(h["pos_error_mm"], 0.5)

        self.assertEqual(len(res["obround_slots"]), 2)
        for s in res["obround_slots"]:
            self.assertTrue(s["pass"])
            self.assertLessEqual(abs(s["delta_length_mm"]), 0.5)
            self.assertLessEqual(abs(s["delta_width_mm"]), 0.5)
            self.assertLessEqual(s["pos_error_mm"], 0.5)

        self.assertEqual(len(res["hole_distances"]), 6)
        for d in res["hole_distances"]:
            self.assertTrue(d["pass"])
            self.assertLessEqual(abs(d["delta_mm"]), 0.5)

        self.assertTrue(overlay_path.is_file())
        self.assertGreater(overlay_path.stat().st_size, 0)
        ov_img = cv2.imread(str(overlay_path))
        self.assertIsNotNone(ov_img)

    # 4. Track A — Out-of-Tolerance & Missing/Misplaced Hole
    def test_track_a_out_of_tolerance_and_missing_hole(self) -> None:
        import metrology_check

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 4a. Shifted outer right edge (+1.2 mm = +12 px)
            edge_shift = self.cad_mask.copy()
            edge_shift[:, 1597:1732] = self.cad_mask[:, 1585:1720]
            edge_shift[:, 1585:1597] = self.cad_mask[:, 1585:1586]
            ov_a = tmp_dir / "fail_edge.png"
            res_a = metrology_check.inspect_metrology(edge_shift, cad_dir=CAD_DIR, out_overlay=ov_a)
            self.assertEqual(res_a["status"], "FAIL")
            self.assertFalse(res_a["outer_dimensions"]["width"]["pass"])
            self.assertGreater(res_a["outer_dimensions"]["width"]["delta_mm"], 0.8)
            self.assertTrue(len(res_a["failing_features"]) > 0)
            self.assertTrue(ov_a.is_file() and ov_a.stat().st_size > 0)

            # 4b. Enlarged circular hole (+1.0 mm diameter -> radius ~ 39.6 px at hole 1 (271, 415))
            enlarged_hole = self.cad_mask.copy()
            cv2.circle(enlarged_hole, (271, 415), 40, 0, -1)
            ov_b = tmp_dir / "fail_hole_size.png"
            res_b = metrology_check.inspect_metrology(enlarged_hole, cad_dir=CAD_DIR, out_overlay=ov_b)
            self.assertEqual(res_b["status"], "FAIL")
            self.assertTrue(any((not h["pass"]) and h["delta_mm"] > 0.7 for h in res_b["circular_holes"]))
            self.assertTrue(len(res_b["failing_features"]) > 0)
            self.assertTrue(ov_b.is_file() and ov_b.stat().st_size > 0)

            # 4c. Stretched obround slot (+1.2 mm length along major axis at slot 0 (1165, 441))
            stretched_slot = self.cad_mask.copy()
            roi = stretched_slot[390:495, 1095:1240].copy()
            slot_black = roi == 0
            # Shift black mask +/-6 px along major axis (~ -11.8 deg -> dx=6, dy=-1)
            shifted_neg = np.zeros_like(slot_black)
            shifted_pos = np.zeros_like(slot_black)
            shifted_neg[1:, :-6] = slot_black[:-1, 6:]
            shifted_pos[:-1, 6:] = slot_black[1:, :-6]
            roi[shifted_neg | shifted_pos] = 0
            stretched_slot[390:495, 1095:1240] = roi
            ov_c = tmp_dir / "fail_slot_stretch.png"
            res_c = metrology_check.inspect_metrology(stretched_slot, cad_dir=CAD_DIR, out_overlay=ov_c)
            self.assertEqual(res_c["status"], "FAIL")
            self.assertTrue(any((not s["pass"]) and s["delta_length_mm"] > 0.8 for s in res_c["obround_slots"]))
            self.assertTrue(len(res_c["failing_features"]) > 0)
            self.assertTrue(ov_c.is_file() and ov_c.stat().st_size > 0)

            # 4d. Shifted hole (+1.5 mm = +15 px at hole 2 (469, 386))
            shifted_hole = self.cad_mask.copy()
            patch = self.cad_mask[350:423, 433:506].copy()
            shifted_hole[350:423, 433:506] = 255
            shifted_hole[350:423, 448:521] = patch
            ov_d = tmp_dir / "fail_hole_shift.png"
            res_d = metrology_check.inspect_metrology(shifted_hole, cad_dir=CAD_DIR, out_overlay=ov_d)
            self.assertEqual(res_d["status"], "FAIL")
            self.assertTrue(any((not h["pass"]) and h["pos_error_mm"] > 1.0 for h in res_d["circular_holes"]))
            self.assertTrue(any(not d["pass"] for d in res_d["hole_distances"]))
            self.assertTrue(len(res_d["failing_features"]) > 0)
            self.assertTrue(ov_d.is_file() and ov_d.stat().st_size > 0)

            # 4e. Filled-in (missing) hole (hole 1 at (271, 415))
            missing_hole = self.cad_mask.copy()
            missing_hole[375:455, 232:312] = 255
            ov_e = tmp_dir / "fail_hole_missing.png"
            res_e = metrology_check.inspect_metrology(missing_hole, cad_dir=CAD_DIR, out_overlay=ov_e)
            self.assertEqual(res_e["status"], "FAIL")
            self.assertEqual(len(res_e["missing_holes"]), 1)
            self.assertTrue(any((not d["pass"]) and d["measured_mm"] is None for d in res_e["hole_distances"]))
            self.assertTrue(len(res_e["failing_features"]) > 0)
            self.assertTrue(ov_e.is_file() and ov_e.stat().st_size > 0)

    # 5. Track A — Configurable Tolerance Boundary Toggle
    def test_track_a_tolerance_boundary_toggle(self) -> None:
        import metrology_check

        # Shift hole 1 (271, 415) by -6 px (-0.60 mm) away from hole 2 (469, 386)
        boundary_img = self.cad_mask.copy()
        patch = self.cad_mask[378:452, 234:308].copy()
        boundary_img[378:452, 234:308] = 255
        boundary_img[378:452, 228:302] = patch

        res_strict = metrology_check.inspect_metrology(
            boundary_img, cad_dir=CAD_DIR, tolerance_mm=0.5
        )
        res_relaxed = metrology_check.inspect_metrology(
            boundary_img, cad_dir=CAD_DIR, tolerance_mm=0.8
        )
        self.assertEqual(res_strict["status"], "FAIL")
        self.assertEqual(res_relaxed["status"], "PASS")

    # 6. Track B — Minimal-Input Enforcement (<= 10 Normals)
    def test_track_b_minimal_input_enforcement(self) -> None:
        from defect_check import DefectDetector

        det = DefectDetector(px_per_mm=10.0)
        with self.assertRaises(ValueError):
            det.fit([], self.cad_mask)
        with self.assertRaises(ValueError):
            det.fit([self.cad_shaded] * 11, self.cad_mask)

        fitted = DefectDetector(px_per_mm=10.0).fit(
            [self.cad_shaded] * 6, self.cad_mask, cad_shaded=self.cad_shaded
        )
        self.assertIsNotNone(fitted)
        fitted_10 = DefectDetector(px_per_mm=10.0).fit(
            [self.cad_shaded] * 10, self.cad_mask
        )
        self.assertIsNotNone(fitted_10)

    def _fit_normal_detector(self, seed: int = 123):
        from defect_check import DefectDetector

        rng = np.random.default_rng(seed)
        normals = []
        for i in range(6):
            gain = 0.88 + 0.05 * i
            offset = -10.0 + 4.0 * i
            ramp_x = -12.0 + 5.0 * i
            ramp_y = 8.0 - 3.0 * i
            var = _apply_luminosity_and_ramp(
                self.cad_shaded, gain, offset, ramp_x, ramp_y, fg_mask=self.cad_mask
            )
            noise = rng.normal(0.0, 1.5, var.shape)
            var = np.clip(var.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            normals.append(var)
        return DefectDetector(px_per_mm=10.0, threshold=1.0).fit(
            normals, self.cad_mask, cad_shaded=self.cad_shaded
        )

    # 7. Track B — Specular Glare & Varying Luminosity Normals (FPR <= 5%)
    def test_track_b_specular_glare_luminosity_fpr(self) -> None:
        detector = self._fit_normal_detector(seed=7)
        rng = np.random.default_rng(99)

        # Mix of flat and ribbed interior coordinates on top_shaded.png
        glare_spots = [
            (620, 260), (740, 280), (880, 250), (1000, 380),
            (1260, 280), (564, 143), (267, 182), (384, 207),
            (313, 222), (937, 488), (680, 220), (190, 320),
        ]
        n_variants = 24
        false_positives = 0
        for i in range(n_variants):
            gain = float(np.linspace(0.55, 1.45, n_variants)[i])
            offset = float(rng.uniform(-20.0, 20.0))
            ramp_x = float(rng.uniform(-30.0, 30.0))
            ramp_y = float(rng.uniform(-25.0, 25.0))
            img = _apply_luminosity_and_ramp(
                self.cad_shaded, gain, offset, ramp_x, ramp_y, fg_mask=self.cad_mask
            )
            # 1 or 2 smooth Gaussian specular glare blobs (+70..+140, sigma 12..35 px)
            c1 = glare_spots[i % len(glare_spots)]
            c2 = glare_spots[(i + 5) % len(glare_spots)]
            img = _add_specular_glare(
                img,
                centers=[c1, c2],
                amplitudes=[float(rng.uniform(70.0, 140.0)), float(rng.uniform(70.0, 125.0))],
                sigmas=[float(rng.uniform(12.0, 35.0)), float(rng.uniform(14.0, 30.0))],
                fg_mask=self.cad_mask,
            )
            res = detector.predict(img)
            if res["status"] != "PASS":
                false_positives += 1

        fpr = false_positives / n_variants
        self.assertLessEqual(
            fpr, 0.05, f"Expected FPR <= 5%, got {false_positives}/{n_variants} ({fpr:.1%})"
        )

    # 8. Track B — Synthetic Dents, Scratches, & Misalignments (Recall >= 90%)
    def test_track_b_defect_detection_and_localization(self) -> None:
        detector = self._fit_normal_detector(seed=19)
        rng = np.random.default_rng(2026)

        interior_pts = [
            (560, 320), (620, 260), (680, 220), (740, 280),
            (800, 340), (880, 250), (940, 310), (1000, 380),
            (1060, 260), (1140, 240), (1260, 280), (1340, 310),
        ]

        def _is_localized(res: dict, gt_bbox: list[int], expected_type: str) -> bool:
            if res["status"] != "FAIL":
                return False
            gx, gy, gw, gh = gt_bbox
            gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
            for d in res["defects"]:
                if d["type"] != expected_type:
                    continue
                if _bbox_iou(d["bbox_px"], gt_bbox) > 0.0:
                    return True
                dx = d["center_mm"][0] * 10.0 - gcx
                dy = d["center_mm"][1] * 10.0 - gcy
                if (dx * dx + dy * dy) ** 0.5 < 50.0:  # < 5.0 mm at 10 px/mm
                    return True
            return False

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            h, w = self.cad_shaded.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

            # 8a. 12 Synthetic Dents
            dent_hits = 0
            for i in range(12):
                cx, cy = interior_pts[i]
                sig = float(rng.uniform(8.0, 13.0))
                depth = float(rng.uniform(55.0, 80.0))
                r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                dent_profile = -depth * np.exp(-r2 / (2.0 * sig ** 2)) + 0.22 * depth * np.exp(
                    -r2 / (2.0 * (sig * 1.8) ** 2)
                )
                base = np.clip(self.cad_shaded.astype(np.float32) + dent_profile, 0, 255).astype(
                    np.uint8
                )
                img = _apply_luminosity_and_ramp(
                    base,
                    gain=float(rng.uniform(0.7, 1.3)),
                    offset=float(rng.uniform(-15.0, 15.0)),
                    ramp_x=float(rng.uniform(-20.0, 20.0)),
                    ramp_y=float(rng.uniform(-15.0, 15.0)),
                    fg_mask=self.cad_mask,
                )
                rad = int(round(2.5 * sig))
                gt_bbox = [cx - rad, cy - rad, 2 * rad, 2 * rad]
                ov = tmp_dir / f"dent_{i}.png"
                res = detector.predict(img, save_overlay=ov)
                self.assertTrue(ov.is_file() and ov.stat().st_size > 0)
                if _is_localized(res, gt_bbox, "dent"):
                    dent_hits += 1

            # 8b. 12 Synthetic Scratches
            scratch_hits = 0
            for i in range(12):
                cx, cy = interior_pts[i]
                angle = float(rng.uniform(0.0, np.pi))
                length = float(rng.uniform(28.0, 56.0))
                dx = int(round(0.5 * length * np.cos(angle)))
                dy = int(round(0.5 * length * np.sin(angle)))
                p1, p2 = (cx - dx, cy - dy), (cx + dx, cy + dy)
                thickness = 2 if (i % 2 == 0) else 3
                delta = 75.0 if (i % 2 == 0) else -75.0
                scratch_layer = np.zeros((h, w), dtype=np.float32)
                cv2.line(scratch_layer, p1, p2, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
                base = np.clip(
                    self.cad_shaded.astype(np.float32) + delta * scratch_layer, 0, 255
                ).astype(np.uint8)
                img = _apply_luminosity_and_ramp(
                    base,
                    gain=float(rng.uniform(0.7, 1.3)),
                    offset=float(rng.uniform(-15.0, 15.0)),
                    ramp_x=float(rng.uniform(-20.0, 20.0)),
                    ramp_y=float(rng.uniform(-15.0, 15.0)),
                    fg_mask=self.cad_mask,
                )
                x0 = min(p1[0], p2[0]) - 6
                y0 = min(p1[1], p2[1]) - 6
                x1 = max(p1[0], p2[0]) + 6
                y1 = max(p1[1], p2[1]) + 6
                gt_bbox = [x0, y0, x1 - x0, y1 - y0]
                ov = tmp_dir / f"scratch_{i}.png"
                res = detector.predict(img, save_overlay=ov)
                self.assertTrue(ov.is_file() and ov.stat().st_size > 0)
                if _is_localized(res, gt_bbox, "scratch"):
                    scratch_hits += 1

            # 8c. 12 Synthetic Misalignments (shifted holes, flange segments, & internal emboss, 2..4 mm)
            misalign_hits = 0
            for i in range(12):
                base = self.cad_shaded.copy()
                fg = self.cad_mask.copy()
                shift_px = 22 + (i % 4) * 5  # 2.2 .. 3.7 mm
                mode = i % 4
                if mode == 0:
                    # Shift circular hole 1 (271, 415) horizontally
                    sx = shift_px if (i % 2 == 0) else -shift_px
                    base[376:454, 232:310] = 206
                    fg[376:454, 232:310] = 255
                    cv2.circle(base, (271 + sx, 415), 35, 24, -1)
                    cv2.circle(fg, (271 + sx, 415), 35, 0, -1)
                    gx0 = min(232, 232 + sx)
                    gx1 = max(310, 310 + sx)
                    gt_bbox = [gx0, 376, gx1 - gx0, 78]
                elif mode == 1:
                    # Shift circular hole 2 (469, 386) vertically
                    sy = shift_px if (i % 2 == 0) else -shift_px
                    base[348:425, 430:507] = 206
                    fg[348:425, 430:507] = 255
                    cv2.circle(base, (469, 386 + sy), 35, 24, -1)
                    cv2.circle(fg, (469, 386 + sy), 35, 0, -1)
                    gy0 = min(348, 348 + sy)
                    gy1 = max(425, 425 + sy)
                    gt_bbox = [430, gy0, 77, gy1 - gy0]
                elif mode == 2:
                    # Shift top flange edge outward at x in [620, 760] by 22..37 px
                    x0, x1 = 620, 760
                    for x in range(x0, x1):
                        ys = np.where(fg[:, x] > 0)[0]
                        y_top = int(ys.min())
                        fill_val = int(base[y_top + 12, x])
                        base[y_top - shift_px : y_top + 2, x] = fill_val
                        fg[y_top - shift_px : y_top + 2, x] = 255
                    gt_bbox = [x0 - 5, 40, (x1 - x0) + 10, 90]
                else:
                    # Shift internal structural emboss/rib feature [326:418, 652:712] laterally
                    sx = shift_px if (i % 2 == 0) else -shift_px
                    emboss = self.cad_shaded[326:418, 652:712].copy()
                    base[326:418, 652:712] = 206
                    base[326:418, 652 + sx : 712 + sx] = emboss
                    gx0 = min(652, 652 + sx)
                    gx1 = max(712, 712 + sx)
                    gt_bbox = [gx0, 326, gx1 - gx0, 92]

                img = _apply_luminosity_and_ramp(
                    base,
                    gain=float(rng.uniform(0.75, 1.25)),
                    offset=float(rng.uniform(-12.0, 12.0)),
                    ramp_x=float(rng.uniform(-18.0, 18.0)),
                    ramp_y=float(rng.uniform(-14.0, 14.0)),
                    fg_mask=fg,
                )
                ov = tmp_dir / f"misalign_{i}.png"
                res = detector.predict(img, save_overlay=ov)
                self.assertTrue(ov.is_file() and ov.stat().st_size > 0)
                if _is_localized(res, gt_bbox, "misalignment"):
                    misalign_hits += 1

            dent_recall = dent_hits / 12.0
            scratch_recall = scratch_hits / 12.0
            misalign_recall = misalign_hits / 12.0
            overall_recall = (dent_hits + scratch_hits + misalign_hits) / 36.0

            self.assertGreaterEqual(dent_recall, 0.90, f"Dent recall {dent_hits}/12 < 90%")
            self.assertGreaterEqual(scratch_recall, 0.90, f"Scratch recall {scratch_hits}/12 < 90%")
            self.assertGreaterEqual(
                misalign_recall, 0.90, f"Misalignment recall {misalign_hits}/12 < 90%"
            )
            self.assertGreaterEqual(overall_recall, 0.90, f"Overall recall {overall_recall:.1%} < 90%")

    # 8d. Regression: N=1 noisy normal fit must PASS on clean top_shaded.png
    def test_track_b_n1_noisy_normal_fit(self) -> None:
        from defect_check import DefectDetector

        rng = np.random.default_rng(101)
        var = _apply_luminosity_and_ramp(
            self.cad_shaded, 0.88, -10.0, -12.0, 8.0, fg_mask=self.cad_mask
        )
        var = np.clip(
            var.astype(np.float32) + rng.normal(0.0, 1.5, var.shape), 0, 255
        ).astype(np.uint8)
        det = DefectDetector(px_per_mm=10.0, threshold=1.0).fit(
            [var], self.cad_mask, cad_shaded=self.cad_shaded
        )
        res = det.predict(self.cad_shaded)
        self.assertEqual(res["status"], "PASS", msg=f"N=1 noisy fit false-failed: {res['defects']}")

    # 8e. Regression: Scaled + rotated test image alignment in DefectDetector.predict()
    def test_track_b_scaled_rotated_alignment(self) -> None:
        det = self._fit_normal_detector(seed=11)
        posed = _warp_on_padded_canvas(
            self.cad_shaded,
            scale=0.85,
            angle_deg=18.0,
            shift_xy=(35.0, 22.0),
            canvas_wh=(2000, 1100),
            border_value=24,
            interp=cv2.INTER_LINEAR,
        )
        res = det.predict(posed)
        self.assertGreaterEqual(res["alignment"]["iou"], 0.98)
        self.assertEqual(res["status"], "PASS", msg=f"Scaled+rotated pose false-failed: {res['defects']}")

    # 9. CLI Smoke Checks
    def test_cli_smoke_metrology_and_defect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 9a. metrology_check.py CLI PASS
            m_json = tmp_dir / "metro.json"
            m_ov = tmp_dir / "metro_ov.png"
            proc_m = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "metrology_check.py"),
                    str(TOP_SHADED_PATH),
                    "--cad-dir",
                    str(CAD_DIR),
                    "--tolerance-mm",
                    "0.5",
                    "--out-json",
                    str(m_json),
                    "--out-overlay",
                    str(m_ov),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_m.returncode, 0, msg=proc_m.stderr)
            m_data = json.loads(m_json.read_text(encoding="utf-8"))
            self.assertEqual(m_data["status"], "PASS")
            self.assertTrue(m_ov.is_file() and m_ov.stat().st_size > 0)

            # 9b. metrology_check.py CLI missing file -> exit code 1
            proc_err = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "metrology_check.py"),
                    str(tmp_dir / "does_not_exist.png"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_err.returncode, 1)

            # 9c. defect_check.py CLI PASS on normal directory
            normals_dir = tmp_dir / "normals"
            normals_dir.mkdir()
            for i in range(4):
                n_img = _apply_luminosity_and_ramp(
                    self.cad_shaded, 0.9 + 0.05 * i, -5.0 + 3.0 * i, 10.0, -8.0, fg_mask=self.cad_mask
                )
                cv2.imwrite(str(normals_dir / f"norm_{i}.png"), n_img)

            d_json = tmp_dir / "defect.json"
            d_ov = tmp_dir / "defect_ov.png"
            proc_d = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "defect_check.py"),
                    "--image",
                    str(TOP_SHADED_PATH),
                    "--normals",
                    str(normals_dir),
                    "--cad-dir",
                    str(CAD_DIR),
                    "--out-json",
                    str(d_json),
                    "--out-overlay",
                    str(d_ov),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_d.returncode, 0, msg=proc_d.stderr)
            d_data = json.loads(d_json.read_text(encoding="utf-8"))
            self.assertEqual(d_data["status"], "PASS")
            self.assertEqual(d_data["num_normals_used"], 4)
            self.assertTrue(d_ov.is_file() and d_ov.stat().st_size > 0)

    # 10. Track B — Model Save/Load Persistence Round-Trip
    def test_defect_model_save_load_roundtrip(self) -> None:
        from defect_check import DefectDetector

        detector = self._fit_normal_detector(seed=31)
        scratch_img = self.cad_shaded.copy()
        cv2.line(scratch_img, (620, 260), (740, 280), 40, 2, cv2.LINE_AA)
        res_mem = detector.predict(scratch_img)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "top_model.npz"
            detector.save_model(model_path)
            loaded = DefectDetector.load_model(model_path)
            res_disk = loaded.predict(scratch_img)

        self.assertEqual(res_mem["status"], res_disk["status"])
        self.assertAlmostEqual(res_mem["anomaly_score"], res_disk["anomaly_score"], places=3)

    # 11. Production Station — Multi-View Setup, Inspect, & QC Log
    def test_inspect_station_multiview_setup_and_inspect(self) -> None:
        from inspect_station import inspect_views, setup_station

        bot_raw = cv2.imread(str(CAD_DIR / "bottom_shaded.png"), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(bot_raw)
        bot_mask = cv2.imread(str(CAD_DIR / "bottom_mask.png"), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(bot_mask)
        # Lift backface-culled shadow pixels inside the CAD silhouette above background
        bot_shaded = np.where(bot_mask > 0, np.maximum(bot_raw, 65), 24).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st_dir = tmp_dir / "station"
            top_n = [_apply_luminosity_and_ramp(self.cad_shaded, 0.95 + 0.04 * i, 0.0, 5.0, -5.0, fg_mask=self.cad_mask) for i in range(4)]
            bot_n = [_apply_luminosity_and_ramp(bot_shaded, 0.95 + 0.04 * i, 0.0, 5.0, -5.0, fg_mask=bot_mask) for i in range(4)]

            calib_img, _ = _make_charuco_image(px_per_mm=10.0)
            cfg = setup_station(
                station_dir=st_dir,
                cad_dir=CAD_DIR,
                normals_by_view={"top (+Z)": top_n, "bottom (-Z)": bot_n},
                calib_image=calib_img,
                threshold=1.0,
            )
            self.assertIn("top (+Z)", cfg["views"])
            self.assertIn("bottom (-Z)", cfg["views"])

            # Nominal multi-view -> PASS
            res_pass = inspect_views(
                station_dir=st_dir,
                images_by_view={"top (+Z)": self.cad_shaded, "bottom (-Z)": bot_shaded},
                tolerance_mm=0.5,
                part_id="P001",
            )
            self.assertEqual(res_pass["status"], "PASS")
            self.assertTrue(Path(res_pass["views"]["top (+Z)"]["combined_overlay"]).is_file())

            # Defect on one view -> overall FAIL
            bad_top = self.cad_shaded.copy()
            cv2.line(bad_top, (620, 260), (740, 280), 40, 2, cv2.LINE_AA)
            res_fail = inspect_views(
                station_dir=st_dir,
                images_by_view={"top (+Z)": bad_top, "bottom (-Z)": bot_shaded},
                tolerance_mm=0.5,
                part_id="P002",
            )
            self.assertEqual(res_fail["status"], "FAIL")
            self.assertEqual(res_fail["track_b_status"], "FAIL")
            self.assertTrue((st_dir / "qc_log.csv").is_file())


class TestTrack3DMetrology(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from geometry_3d import load_3d_model

        cls.step_path = REPO_ROOT / "Sample.stp"
        cls.spec_path = CAD_DIR / "spec.json"
        cls.spec = json.loads(cls.spec_path.read_text(encoding="utf-8"))
        cls.ref_geo = load_3d_model(cls.step_path, num_samples=25000, normalize_obb=True)

    def test_3d_step_ingestion_and_obb(self) -> None:
        self.assertEqual(self.ref_geo.format, "step")
        self.assertEqual(len(self.ref_geo.points), 25000)
        dx, dy, dz = self.ref_geo.dimensions
        self.assertAlmostEqual(dx, 157.1, delta=1.5)
        self.assertAlmostEqual(dy, 48.8, delta=1.5)
        self.assertAlmostEqual(dz, 10.6, delta=1.5)

    def test_3d_golden_posed_pass_and_gdt(self) -> None:
        import trimesh
        from cad_multiview import load_and_normalize_cad
        from geometry_3d import align_point_clouds, compute_signed_deviation, inspect_gdt_features, load_3d_model

        mesh, _ = load_and_normalize_cad(self.step_path)
        posed = mesh.copy()
        T = trimesh.transformations.rotation_matrix(np.radians(23.0), [0.3, 0.7, 0.6])
        T[:3, 3] = [45.0, -30.0, 18.0]
        posed.apply_transform(T)

        with tempfile.TemporaryDirectory() as tmp:
            stl_p = Path(tmp) / "posed_golden.stl"
            posed.export(str(stl_p))
            test_geo = load_3d_model(stl_p, num_samples=25000, normalize_obb=True)

        align_res = align_point_clouds(
            test_geo.points,
            self.ref_geo.points,
            target_normals=self.ref_geo.point_normals,
            source_normals=test_geo.point_normals,
        )
        metro = compute_signed_deviation(
            align_res.aligned_points,
            self.ref_geo.points,
            self.ref_geo.point_normals,
            align_res.aligned_normals,
            tolerance=0.25,
        )
        gdt = inspect_gdt_features(
            align_res.aligned_points,
            align_res.aligned_normals,
            ref_dimensions=self.ref_geo.dimensions,
            spec=self.spec,
            ref_points=self.ref_geo.points,
            ref_normals=self.ref_geo.point_normals,
        )
        self.assertLess(metro.rmse, 0.08)
        self.assertEqual(metro.verdict, "PASS")
        self.assertEqual(gdt.overall_verdict, "PASS")
        self.assertGreaterEqual(len(gdt.features), 5)

    def test_3d_dent_burr_warp_and_station_log(self) -> None:
        from cad_multiview import load_and_normalize_cad
        from generate_cad_variants import _deform_bent_end, _deform_burr, _deform_dent
        from geometry_3d import align_point_clouds, cluster_defect_sites, compute_signed_deviation, load_3d_model
        from inspect_station import inspect_3d_part

        base_mesh, _ = load_and_normalize_cad(self.step_path)
        dent_m = _deform_dent(base_mesh, center_xy=(-10.0, -5.0), radius=8.0, depth=2.6)
        burr_m = _deform_burr(base_mesh, center_xy=(18.0, 6.0), radius=6.0, height=1.6)
        warp_m = _deform_bent_end(base_mesh, x_start=32.0, bend_z=5.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            st_dir = tmp_p / "station"
            for label, mesh, expected_cluster in (
                ("dent", dent_m, "DENT"),
                ("burr", burr_m, "BURR"),
                ("warp", warp_m, "WARPING"),
            ):
                stl_p = tmp_p / f"{label}.stl"
                mesh.export(str(stl_p))
                test_geo = load_3d_model(stl_p, num_samples=25000, normalize_obb=True)
                align_res = align_point_clouds(
                    test_geo.points,
                    self.ref_geo.points,
                    target_normals=self.ref_geo.point_normals,
                    source_normals=test_geo.point_normals,
                )
                metro = compute_signed_deviation(
                    align_res.aligned_points,
                    self.ref_geo.points,
                    self.ref_geo.point_normals,
                    align_res.aligned_normals,
                    tolerance=0.25,
                )
                clusters = cluster_defect_sites(
                    align_res.aligned_points,
                    metro.signed_deviations,
                    tolerance=0.25,
                    total_surface_area_mm2=self.ref_geo.surface_area_mm2,
                    spec=self.spec,
                )
                self.assertEqual(metro.verdict, "FAIL", msg=f"{label} should FAIL")
                self.assertGreater(len(clusters), 0, msg=f"{label} should produce clusters")
                self.assertTrue(
                    any(expected_cluster in c.defect_type for c in clusters),
                    msg=f"Expected {expected_cluster} in {[c.defect_type for c in clusters]}",
                )

            rep = inspect_3d_part(
                ref_path=self.step_path,
                test_path=tmp_p / "dent.stl",
                tolerance_mm=0.25,
                num_samples=20000,
                spec_path=self.spec_path,
                station_dir=st_dir,
                out_dir=tmp_p / "out_3d",
                part_id="P3D-DENT",
            )
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue((tmp_p / "out_3d" / "report_3d.json").is_file())
            self.assertTrue((st_dir / "qc_log.csv").is_file())


class PartSegmentationTests(unittest.TestCase):
    def test_isolate_part_removes_cluttered_background_and_keeps_holes(self):
        from part_segmentation import isolate_part_grayscale

        # Simulate cluttered border (textured rug), white paper sheet, and dark metal part with a hole
        img = np.random.default_rng(42).integers(40, 110, size=(600, 600, 3), dtype=np.uint8)
        cv2.rectangle(img, (60, 60), (540, 540), (230, 230, 230), -1)  # white paper
        cv2.rectangle(img, (210, 150), (390, 450), (38, 38, 38), -1)  # dark part
        cv2.circle(img, (300, 240), 22, (230, 230, 230), -1)  # interior through-hole

        clean_gray, fg_mask = isolate_part_grayscale(img)
        self.assertEqual(clean_gray.ndim, 2)
        self.assertLess(clean_gray.shape[0], 400)
        self.assertLess(clean_gray.shape[1], 300)

        # Border of cropped output must be uniform background (245)
        self.assertEqual(int(np.median(clean_gray[0, :])), 245)
        self.assertEqual(int(np.median(clean_gray[-1, :])), 245)

        # Interior hole must remain open (0 in fg_mask)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats((fg_mask == 0).astype(np.uint8), connectivity=8)
        interior_holes = [
            stats[k, cv2.CC_STAT_AREA]
            for k in range(1, n_lbl)
            if stats[k, cv2.CC_STAT_LEFT] > 5 and stats[k, cv2.CC_STAT_TOP] > 5
            and (stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH]) < fg_mask.shape[1] - 5
            and (stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT]) < fg_mask.shape[0] - 5
        ]
        self.assertEqual(len(interior_holes), 1)
        self.assertGreater(interior_holes[0], 1000)

    def test_isolate_real_plant_photo_if_present(self):
        from part_segmentation import decode_image_bytes, isolate_part_grayscale

        for fname in ("1000189318.jpg", "1000189323.jpg"):
            sample_p = REPO_ROOT / "test_fixtures" / "test_images" / "original_images" / fname
            if not sample_p.exists():
                self.skipTest(f"original_images/{fname} not present")
            bgr = decode_image_bytes(sample_p.read_bytes())
            clean_gray, fg_mask = isolate_part_grayscale(bgr)
            self.assertEqual(clean_gray.ndim, 2)
            self.assertLess(clean_gray.shape[0], bgr.shape[0])
            self.assertLess(clean_gray.shape[1], bgr.shape[1])
            self.assertGreater(float(np.mean(fg_mask > 0)), 0.25)
            # Specular glare on dark metal must be suppressed
            self.assertLessEqual(int(np.max(clean_gray[fg_mask > 0])), 150)


if __name__ == "__main__":
    unittest.main()
