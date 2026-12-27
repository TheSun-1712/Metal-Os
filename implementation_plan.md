# MetalOS — Implementation Plan

MetalOS is an offline, low-cost automated visual quality inspection system for sheet-metal automotive parts (reference part: `Sample.stp`, `157.129 × 48.805 × 10.636 mm` formed bracket). Following `/ponytail` (`full` mode) discipline, the implementation uses only already-installed offline packages with zero speculative abstractions, zero web servers/UIs, and zero network downloads.

---

## 1. Inspection System Architecture

### Module Layout & Zero-Coupling Rule
- **`cad_multiview.py` (existing, read-only)**: Phase 1 CAD normalizer and orthographic renderer. Generates `output/sample_views/` (`spec.json`, `{view}_mask.png`, `{view}_shaded.png`, `{view}_contours.png`, `overview_6views.png`).
- **`metrology_check.py` (Track A, standalone)**: 2D ChArUco scale calibration, sub-pixel contour extraction, SE(2) CAD mask alignment, and `mm`-scale dimensional verification against `spec.json`.
- **`defect_check.py` (Track B, standalone)**: CAD-aligned few-shot (`1..10` normal images) surface defect detector invariant to global luminosity shifts, linear lighting ramps, and specular glare.
- **`tests/test_metalos.py` (Verification)**: `unittest` suite importing `metrology_check` and `defect_check` directly, running purely on deterministic synthetic/CAD-rendered fixtures inside `tempfile.TemporaryDirectory()`.

No shared custom utility module is created; each inspection module is self-contained and executable both via Python API and CLI.

### Offline Dependency Stack (`Python 3.14.4`)
- `opencv-python` (`4.13.0.92`): `cv2.aruco` (`CharucoBoard`, `CharucoDetector`), contours, `minAreaRect`, `findTransformECC`, morphology, connected components, and overlay rendering.
- `numpy` (`2.4.4`): 2D border/interior linear plane fitting, sub-pixel edge interpolation, robust `(median, MAD)` normalization, and vectorized residual maps.
- `scipy` (`1.17.1`): `scipy.optimize.linear_sum_assignment` for Hungarian hole-to-CAD correspondence.
- Python stdlib: `argparse`, `json`, `pathlib`, `tempfile`, `unittest`.
- **Excluded**: `pytest`, `skimage`, `anomalib`, `timm`, or pretrained neural weights requiring internet access.

### Read-Only Reference CAD Asset Contract
Existing assets (`Sample.stp`, `cad_multiview.py`, `CAP Project .md`, `output/sample_views/*`) remain untouched:
- Canonical views in `output/sample_views/spec.json["views"]`: `"top (+Z)"`, `"bottom (-Z)"`, `"front (+Y)"`, `"back (-Y)"`, `"right (+X)"`, `"left (-X)"`.
- Filename convention: `safe_name = view.split()[0]` → `{safe_name}_mask.png`, `{safe_name}_shaded.png`, `{safe_name}_contours.png`.
- Default `"top (+Z)"` view (`1732 × 649 px`, `px_per_mm = 10.0`, `width_mm = 157.129`, `height_mm = 48.805`) defines `4` `through_holes`:
  - `2` circular holes (`circularity >= 0.85`, `equiv_diameter_mm ≈ 6.926 mm`).
  - `2` obround slots (`circularity < 0.85`, `equiv_diameter_mm ≈ 9.628 / 9.618 mm`, `minAreaRect ≈ 12.0 × 7.3 mm`).

---

## 2. Track A Design (`metrology_check.py`)

### 2.1 ChArUco Scale Calibration (`calibrate_charuco`)
1. Construct `cv2.aruco.CharucoBoard` (`squares_x=7`, `squares_y=5`, `square_length_mm=20.0`, `marker_length_mm=15.0`, `DICT_4X4_50`) and detect corners via `cv2.aruco.CharucoDetector`.
2. Require `>= 4` detected corners (raise `ValueError` otherwise). Convert `board.getChessboardCorners()[ids, :2]` from meters to `mm`.
3. Estimate planar similarity transform `M` (`cv2.estimateAffinePartial2D(..., method=cv2.RANSAC)`), falling back to median pairwise `d_mm / d_px` if `< 3` non-collinear corners.
4. Compute `mm_per_px = hypot(M[0, 0], M[0, 1])`, `px_per_mm = 1.0 / mm_per_px`, and `reprojection_err_mm`.
5. **Scale precedence in `inspect_metrology`**: `calib_image` (`"charuco"`) → explicit `mm_per_px` (`"explicit"`) → `1.0 / view_spec["px_per_mm"]` (`"cad_default"`).

### 2.2 Background-Robust Foreground & Sub-Pixel Contour Extraction (`extract_foreground_and_contours`)
1. Estimate background plane (`bg_plane`, `bg_mad`) from the 4-px outer image border (using a robust 2D linear plane fit when a background lighting gradient is present) and compute `diff = |gray - bg_plane|`.
2. **Binary fast path**: If `<= 2` unique intensity values, map directly to foreground `255` / background `0` using `bg_med`.
3. **Shaded/metallic hysteresis path**: Compute `high_t = otsu_thresh(diff)` and `low_t = max(10.0, 5.0 * bg_mad)`. Retain connected components of `diff > low_t` containing at least one pixel `> high_t` so dark shaded flange walls (e.g., `top_shaded.png`) and all interior holes remain intact. Close only tiny `< 16 px` isolated pinholes.
4. Extract `cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)` keeping `area_px >= 16`, separated into outer contours and interior hole contours.
5. **Sub-pixel refinement**: For non-binary inputs, refine contour points along the local gradient normal of smoothed `diff` via 1D zero-crossing of `(diff - low_t)` clamped to `[-0.5, +0.5] px`.

### 2.3 SE(2) CAD Mask Alignment (`align_to_cad_mask`)
1. Rescale `test_mask` by `scale_to_cad = mm_per_px * cad_px_per_mm` so `1 px == 1 CAD px`.
2. **Coarse initialization**: Match largest outer contour centroid and 2nd-moment principal angle `0.5 * atan2(2*mu11, mu20 - mu02)` against `cad_mask`, testing both `dtheta` and `dtheta + 180°` (plus small angular sweep if `IoU < 0.7`) and picking highest binary IoU.
3. **Fine refinement**: Run `cv2.findTransformECC` (`MOTION_EUCLIDEAN`) on `(11, 11)` Gaussian-blurred masks, keeping the coarse initialization safely on `cv2.error`.

### 2.4 Dimensional Metrology, Tolerance & Outputs (`inspect_metrology`)
1. Map sub-pixel contours into canonical CAD `mm` (`pts_raw_px * (mm_per_px * cad_px_per_mm)` → `warp_affine_2x3` → `/ cad_px_per_mm`; compute feature areas directly in test `mm` via `mm_per_px`).
2. **Outer dimensions**: Rotation-invariant `cv2.minAreaRect` `(major_mm, minor_mm)` vs `(max(width_mm, height_mm), min(width_mm, height_mm))`.
3. **Hole matching & typing**: Match test hole centroids to `spec["through_holes"]` via `linear_sum_assignment` with gating threshold `max(5.0, 4.0 * tolerance_mm) mm`. Unmatched CAD holes → `missing_holes`; unmatched test holes → `extra_holes`.
   - `circular_hole` (`circularity >= 0.85`): check `sqrt(4 * area_mm2 / pi)` vs `equiv_diameter_mm` and `pos_error_mm <= tolerance_mm`.
   - `obround_slot` (`circularity < 0.85`): check `minAreaRect` `(length_mm, width_mm)` against reference slot `minAreaRect` from `{safe_name}_mask.png`, `equiv_diameter_mm`, and `pos_error_mm`.
4. **Hole-to-hole distances**: Check all `C(K, 2)` CAD hole pairs; missing either endpoint fails the pair (`measured_mm: null, pass: false`).
5. **Pass/Fail & Outputs**: Every numeric check passes iff `abs(delta_mm) <= tolerance_mm` (default `±0.5 mm`, configurable via `--tolerance-mm`). Overall `"PASS"` requires all outer, hole/slot, and pair checks to pass with zero `missing_holes` and `extra_holes`. Outputs structured JSON (`status`, `alignment`, `outer_dimensions`, `circular_holes`, `obround_slots`, `hole_distances`, `missing_holes`, `extra_holes`, `failing_features`, `overlay_path`) and a BGR overlay (green passing contours, red failing features with `delta_mm` labels, missing/extra hole markers, status banner).

---

## 3. Track B Design (`defect_check.py`)

### 3.1 Few-Shot Baseline Enrollment (`DefectDetector.fit`)
- Strictly validates `1 <= len(normal_images) <= 10` (`ValueError` on `0` or `> 10`).
- Segments each normal image with the same border 2D linear plane + hysteresis thresholding (invariant to lighting ramps and bright specular highlights), then aligns to `cad_mask` (`align=True`).
- Inside `inner_mask = erode(cad_mask > 0, 5x5)`:
  1. Fits and removes a 2D linear illumination plane on non-specular (`<= 90th` percentile) interior pixels.
  2. Rescales `(median, MAD)` to a fixed `(ref_med, ref_mad)`.
- Builds per-pixel normal statistics across the `N <= 10` leveled & normalized images:
  - `mu_norm`, `sigma_norm` (floored for `N=1` / flat surfaces, optionally informed by `cad_shaded` edge priors).
  - `base_wth` & `base_bth` (95th-percentile/max multi-scale white & black top-hat across normals) so normal CAD embossing/rib specular edges are learned as nominal.
  - `base_grad` (mean/std of Sobel gradient magnitude) for internal structural edge reference.

### 3.2 Illumination-/Glare-Invariant Inference (`DefectDetector.predict`)
1. **Mask & Alignment**: Extracts ramp-/glare-robust foreground mask and aligns `test_image` to `cad_mask` (`dx_px, dy_px, angle_deg, iou`).
2. **Order-Safe Plane Leveling & Scaling**: Inside `inner_mask`, fits and subtracts the 2D linear illumination plane on non-specular (`<= 90th` percentile) pixels **before** computing `MAD` and scaling to `(ref_med, ref_mad)`. This prevents linear ramps from inflating `MAD` and washing out dent/scratch contrast.
3. **Three Orthogonal Defect Channels**:
   - **Scratch (`scratch`)**: Multi-scale small-kernel White Top-Hat (`I_norm - open(I_norm, k)`) and Black Top-Hat (`close(I_norm, k) - I_norm`) for `k ∈ {5, 9}`, excess over `base_wth`/`base_bth`. Thin 1–4 px scratches spike sharply while broad smooth glare (`sigma >= 12 px`) produces near-zero top-hat response.
   - **Dent (`dent`)**: Normalized negative intensity depression `max(0, mu_norm - I_norm)` combined with medium-kernel (`k = 25`) Black-Hat excess over `base_bth25`. Because specular glare is strictly positive (`I_norm > mu_norm`) and smooth, glare generates zero dent response.
   - **Misalignment (`misalignment`)**: Symmetric mask XOR `(aligned_mask > 0) ^ (cad_mask > 0)` morphologically opened with a `5×5` ellipse (suppressing `<= 1.5 px` raster jitter while isolating shifted holes/flanges), plus interior gradient-displacement checks where strong `base_grad` edges lose local support outside smooth glare regions.
4. **Localization & Scoring**: Thresholds each channel against `threshold` (default `1.0`), filters connected components by minimum area (`>= 12 px` scratches, `>= 25 px` dents/misalignments), computes `bbox_px`, `bbox_mm`, `center_mm`, `area_mm2`, and per-component `score`. Returns `status = "FAIL"` if `defects` is non-empty else `"PASS"`, and writes a localization overlay (heatmap tint, CAD contour, color-coded boxes: orange `dent`, red `scratch`, magenta `misalignment`, and status banner).

---

## 4. Minimal-Input Shop-Floor Workflow

1. **One-time Part Setup (1 CAD file)**:
   ```powershell
   python cad_multiview.py Sample.stp --out output/sample_views --px-per-mm 10
   ```
   Produces canonical masks, shaded renders, and `spec.json` (already pre-generated in `output/sample_views/`).
2. **One-time Camera Scale Snap (1 ChArUco photo)**: Capture 1 flat image of the 7×5 ChArUco board (`20 mm` square / `15 mm` marker) at the inspection working distance.
3. **Few-Shot Good-Part Baseline (`1..10` photos)**: Capture `<= 10` defect-free part photos under representative shop-floor lighting for `DefectDetector.fit()`.
4. **Part Inspection Run**:
   ```powershell
   python metrology_check.py part.png --cad-dir output/sample_views --calib-image charuco.png --tolerance-mm 0.5 --out-json metro.json --out-overlay metro.png
   python defect_check.py --image part.png --normals good_parts/ --cad-dir output/sample_views --out-json defect.json --out-overlay defect.png
   ```

---

## 5. Verification Approach (`tests/test_metalos.py`)

All verification runs offline with zero stray repo outputs via:
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### Synthetic & CAD-Rendered Fixture Coverage
1. **Plan Completeness**: Verify `implementation_plan.md` exists with Track A, Track B, minimal-input workflow, and verification sections.
2. **Track A — ChArUco Calibration**: Render synthetic `CharucoBoard` images at known `mm/px` (rotated, translated, blurred/noisy) and assert scale error `<= 2%`.
3. **Track A — Nominal & Posed Views**: Test `top_mask.png`, `top_shaded.png`, and rotated/translated/rescaled variants (e.g., `18°`, `(35, 22) px` shift, `0.85x` scale with ChArUco image) on padded canvases (no corner clipping). Assert `"PASS"`, all outer/hole/slot/distance measurements within `±0.5 mm`, and non-empty overlay PNG.
4. **Track A — Out-of-Tolerance & Boundary Toggle**: Test outer edge shift (`+1.2 mm`), enlarged hole (`+1.0 mm`), stretched slot (`+1.2 mm`), shifted hole (`+1.5 mm`), and missing hole → assert `"FAIL"` with accurate `mm` deltas; test a `0.60 mm` shift/enlargement flipping deterministically from `"FAIL"` (`tolerance_mm=0.5`) to `"PASS"` (`tolerance_mm=0.8`).
5. **Track B — Input Cap (`1..10` Normals)**: Assert `ValueError` on `0` and `11` normal images, and clean fit on `<= 10` normals.
6. **Track B — Specular Glare & Luminosity Normals (`FPR <= 5%`)**: Test `>= 20` defect-free `top_shaded.png` variants with `0.55x..1.45x` contrast shifts, linear lighting ramps, and smooth Gaussian glare (`+70..+140`, `sigma 12..35 px`, clipped at `255`); assert `FPR <= 5%`.
7. **Track B — Defect Localization (`Recall >= 90%`)**: Test `>= 10` synthetic dents, `>= 10` synthetic scratches (`1.5..3 px` wide), and `>= 10` synthetic misalignments (`2..4 mm` shifted contour/hole/rib) combined with luminosity changes; assert `>= 90%` recall per class and overall, localization overlap with injected defects, `"FAIL"` status, and overlay output.
