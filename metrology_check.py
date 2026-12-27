"""
metrology_check.py — Track A: CAD-Guided 2D Dimensional Metrology

Performs ChArUco camera scale calibration (mm/px), background-robust sub-pixel
contour extraction, SE(2) CAD mask alignment, and mm-scale dimensional checks
against output/sample_views/spec.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _load_image(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    path = Path(image)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Failed to read image: {path}")
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def calibrate_charuco(
    image: np.ndarray | str | Path,
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_mm: float = 20.0,
    marker_length_mm: float = 15.0,
    dict_id: int = cv2.aruco.DICT_4X4_50,
) -> dict:
    """Calibrate planar mm/px scale from a ChArUco board image."""
    gray = _to_gray(_load_image(image))
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y),
        square_length_mm / 1000.0,
        marker_length_mm / 1000.0,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

    if charuco_ids is None or len(charuco_ids) < 4:
        n = 0 if charuco_ids is None else len(charuco_ids)
        raise ValueError(f"Insufficient ChArUco corners detected ({n} < 4)")

    ids = charuco_ids.flatten()
    img_pts = charuco_corners.reshape(-1, 2).astype(np.float64)
    obj_mm_pts = board.getChessboardCorners()[ids, :2].astype(np.float64) * 1000.0

    M, inliers = cv2.estimateAffinePartial2D(img_pts, obj_mm_pts, method=cv2.RANSAC)
    mm_per_px = float(np.hypot(M[0, 0], M[0, 1])) if M is not None else 0.0

    if M is not None and np.isfinite(mm_per_px) and mm_per_px > 1e-9:
        pred_mm = (img_pts @ M[:, :2].T) + M[:, 2]
        errs = np.linalg.norm(pred_mm - obj_mm_pts, axis=1)
        if inliers is not None and int(np.sum(inliers)) >= 3:
            errs = errs[inliers.flatten() > 0]
        reproj_err = float(np.mean(errs))
    else:
        # Fallback for collinear corners: median pairwise physical/pixel distance ratio
        d_px = np.linalg.norm(img_pts[:, None, :] - img_pts[None, :, :], axis=2)
        d_mm = np.linalg.norm(obj_mm_pts[:, None, :] - obj_mm_pts[None, :, :], axis=2)
        tri = np.triu_indices(len(ids), k=1)
        valid = d_px[tri] > 1e-6
        if not np.any(valid):
            raise ValueError("Degenerate ChArUco corners")
        ratios = d_mm[tri][valid] / d_px[tri][valid]
        mm_per_px = float(np.median(ratios))
        reproj_err = float(np.median(np.abs(d_mm[tri][valid] - mm_per_px * d_px[tri][valid])))

    return {
        "mm_per_px": round(mm_per_px, 6),
        "px_per_mm": round(1.0 / mm_per_px, 6),
        "num_corners": int(len(ids)),
        "reprojection_err_mm": round(reproj_err, 4),
    }


def _estimate_border_background(gray: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Estimate background plane and robust MAD from the 4-px outer border."""
    h, w = gray.shape
    g = gray.astype(np.float32)
    b = 4
    if h <= 2 * b or w <= 2 * b:
        border_mask = np.ones((h, w), dtype=bool)
    else:
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:b, :] = True
        border_mask[-b:, :] = True
        border_mask[:, :b] = True
        border_mask[:, -b:] = True

    ys, xs = np.where(border_mask)
    vals = g[ys, xs]
    bg_med = float(np.median(vals))
    bg_mad = float(np.median(np.abs(vals - bg_med))) * 1.4826

    # Fit robust 2D linear plane only when border has a meaningful lighting gradient
    if bg_mad > 2.0 and len(vals) >= 16:
        A = np.column_stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(len(vals))])
        coef, _, _, _ = np.linalg.lstsq(A, vals.astype(np.float64), rcond=None)
        res = vals - (A @ coef)
        r_med = np.median(res)
        r_mad = max(float(np.median(np.abs(res - r_med))) * 1.4826, 2.0)
        inliers = np.abs(res - r_med) <= 3.0 * r_mad
        if int(np.sum(inliers)) >= 12:
            coef, _, _, _ = np.linalg.lstsq(A[inliers], vals[inliers].astype(np.float64), rcond=None)
            res2 = vals[inliers] - (A[inliers] @ coef)
            plane_mad = float(np.median(np.abs(res2 - np.median(res2)))) * 1.4826
            if plane_mad < 0.8 * bg_mad:
                yy, xx = np.mgrid[0:h, 0:w]
                bg_plane = (coef[0] * xx + coef[1] * yy + coef[2]).astype(np.float32)
                return bg_plane, bg_med, plane_mad

    return np.full((h, w), bg_med, dtype=np.float32), bg_med, bg_mad


def _refine_contours_subpixel(
    contours: list[np.ndarray],
    diff: np.ndarray,
    low_t: float,
) -> list[np.ndarray]:
    """Refine non-binary contour points along local gradient normal (clamped to +/-0.5 px)."""
    diff_s = cv2.GaussianBlur(diff, (3, 3), 0.75)
    gx = cv2.Sobel(diff_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(diff_s, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    h, w = diff_s.shape

    refined: list[np.ndarray] = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) == 0:
            refined.append(pts.reshape(-1, 1, 2))
            continue

        ix = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
        iy = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
        mag = gmag[iy, ix]
        valid = mag > 1e-3

        nx = np.zeros_like(mag)
        ny = np.zeros_like(mag)
        nx[valid] = gx[iy[valid], ix[valid]] / mag[valid]
        ny[valid] = gy[iy[valid], ix[valid]] / mag[valid]

        # Sample smoothed diff & gradient magnitude at -1, 0, +1 along gradient normal
        def _sample(arr: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
            sx_c = np.clip(sx, 0.0, w - 1.001)
            sy_c = np.clip(sy, 0.0, h - 1.001)
            x0 = np.floor(sx_c).astype(np.int32)
            y0 = np.floor(sy_c).astype(np.int32)
            fx = sx_c - x0
            fy = sy_c - y0
            return (
                (1 - fx) * (1 - fy) * arr[y0, x0]
                + fx * (1 - fy) * arr[y0, x0 + 1]
                + (1 - fx) * fy * arr[y0 + 1, x0]
                + fx * fy * arr[y0 + 1, x0 + 1]
            )

        px = pts[:, 0]
        py = pts[:, 1]
        d_m = _sample(diff_s, px - nx, py - ny)
        d_0 = diff_s[iy, ix]
        d_p = _sample(diff_s, px + nx, py + ny)

        # Leave crisp binary-like steps intact; refine smooth/anti-aliased edges via gradient peak
        g_m = _sample(gmag, px - nx, py - ny)
        g_0 = mag
        g_p = _sample(gmag, px + nx, py + ny)
        denom = 2.0 * (g_m - 2.0 * g_0 + g_p)

        # Crisp unblurred step: immediate outside <= low_t and inside already near plateau
        is_crisp = (d_m <= low_t * 1.1) & (np.abs(d_p - d_0) < 0.08 * np.maximum(d_0, 1.0))
        can_peak = valid & (~is_crisp) & (denom < -1e-4)

        step = np.zeros_like(mag)
        step[can_peak] = np.clip((g_m[can_peak] - g_p[can_peak]) / denom[can_peak], -0.5, 0.5)

        out_pts = pts.copy()
        out_pts[:, 0] += step * nx
        out_pts[:, 1] += step * ny
        refined.append(out_pts.reshape(-1, 1, 2).astype(np.float32))

    return refined


def extract_foreground_and_contours(
    image: np.ndarray | str | Path,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Extract foreground mask and sub-pixel outer/hole contours (shape (N,1,2) float32)."""
    gray = _to_gray(_load_image(image))
    bg_plane, bg_med, bg_mad = _estimate_border_background(gray)
    uniq = np.unique(gray)

    is_binary = len(uniq) <= 2
    if is_binary:
        if len(uniq) == 1:
            return np.zeros_like(gray, dtype=np.uint8), [], []
        fg_val = uniq[1] if abs(float(uniq[1]) - bg_med) >= abs(float(uniq[0]) - bg_med) else uniq[0]
        fg_mask = ((gray == fg_val).astype(np.uint8)) * 255
        diff = fg_mask.astype(np.float32)
        low_t = 127.5
    else:
        diff = np.abs(gray.astype(np.float32) - bg_plane)
        diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
        high_t, _ = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        low_t = max(10.0, 5.0 * bg_mad)
        high_t = max(float(high_t), low_t + 1.0)

        # Hysteresis thresholding preserves dark shaded flange walls connected to bright metal
        low_mask = (diff > low_t).astype(np.uint8)
        high_mask = diff > high_t
        _, labels = cv2.connectedComponents(low_mask, connectivity=8)
        seed_labels = np.unique(labels[high_mask])
        seed_labels = seed_labels[seed_labels > 0]
        fg_mask = (np.isin(labels, seed_labels).astype(np.uint8)) * 255

        # Fill only isolated tiny pinholes (< 16 px) without filling real interior holes
        inv = (fg_mask == 0).astype(np.uint8)
        n_inv, inv_labels, inv_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        for k in range(1, n_inv):
            if inv_stats[k, cv2.CC_STAT_AREA] < 16:
                fg_mask[inv_labels == k] = 255

    contours, hierarchy = cv2.findContours(fg_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return fg_mask, [], []

    hier = hierarchy[0]
    outer_raw: list[np.ndarray] = []
    hole_raw: list[np.ndarray] = []
    for i, cnt in enumerate(contours):
        if cv2.contourArea(cnt) < 16.0:
            continue
        if hier[i][3] != -1:
            hole_raw.append(cnt)
        else:
            outer_raw.append(cnt)

    if is_binary:
        outer_f32 = [c.astype(np.float32) for c in outer_raw]
        hole_f32 = [c.astype(np.float32) for c in hole_raw]
    else:
        outer_f32 = _refine_contours_subpixel(outer_raw, diff, low_t)
        hole_f32 = _refine_contours_subpixel(hole_raw, diff, low_t)

    return fg_mask, outer_f32, hole_f32


def _principal_pose(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (centroid_xy, principal_angle_rad) of largest outer contour."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        h, w = mask.shape
        return np.array([w * 0.5, h * 0.5], dtype=np.float64), 0.0
    largest = max(contours, key=cv2.contourArea)
    m = cv2.moments(largest)
    if m["m00"] <= 1e-6:
        h, w = mask.shape
        return np.array([w * 0.5, h * 0.5], dtype=np.float64), 0.0
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    angle = 0.5 * np.arctan2(2.0 * m["mu11"], m["mu20"] - m["mu02"])
    return np.array([cx, cy], dtype=np.float64), float(angle)


def _se2_matrix(c_src: np.ndarray, c_dst: np.ndarray, dtheta_rad: float) -> np.ndarray:
    ca, sa = np.cos(dtheta_rad), np.sin(dtheta_rad)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    t = c_dst - R @ c_src
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = R
    M[:, 2] = t
    return M


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 0
    b2 = m2 > 0
    union = int(np.sum(b1 | b2))
    if union == 0:
        return 0.0
    return float(np.sum(b1 & b2)) / float(union)


def align_to_cad_mask(
    test_mask: np.ndarray,
    cad_mask: np.ndarray,
    scale_to_cad: float = 1.0,
) -> dict:
    """Rescale test_mask to CAD pixel scale and align SE(2) onto cad_mask."""
    cad_bin = ((cad_mask > 0).astype(np.uint8)) * 255
    cad_h, cad_w = cad_bin.shape

    if abs(scale_to_cad - 1.0) > 1e-6:
        nw = max(1, int(round(test_mask.shape[1] * scale_to_cad)))
        nh = max(1, int(round(test_mask.shape[0] * scale_to_cad)))
        interp = cv2.INTER_AREA if scale_to_cad < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(test_mask, (nw, nh), interpolation=interp)
        scaled = ((scaled >= 128).astype(np.uint8)) * 255
    else:
        scaled = ((test_mask > 0).astype(np.uint8)) * 255

    c_src, th_src = _principal_pose(scaled)
    c_dst, th_dst = _principal_pose(cad_bin)
    base_dtheta = th_dst - th_src

    best_iou = -1.0
    best_M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    best_warped = np.zeros_like(cad_bin)

    candidates = [base_dtheta, base_dtheta + np.pi]
    # Include exact identity if shapes match closely (fast-path for canonical views)
    if scaled.shape == cad_bin.shape:
        candidates.insert(0, 0.0)

    for ang in candidates:
        M = _se2_matrix(c_src, c_dst, ang) if ang != 0.0 or not np.allclose(c_src, c_dst, atol=0.5) else np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        warped = cv2.warpAffine(scaled, M, (cad_w, cad_h), flags=cv2.INTER_NEAREST)
        iou = _mask_iou(warped, cad_bin)
        if iou > best_iou:
            best_iou, best_M, best_warped = iou, M, warped

    if best_iou < 0.7:
        for deg in range(0, 360, 15):
            M = _se2_matrix(c_src, c_dst, np.deg2rad(deg))
            warped = cv2.warpAffine(scaled, M, (cad_w, cad_h), flags=cv2.INTER_NEAREST)
            iou = _mask_iou(warped, cad_bin)
            if iou > best_iou:
                best_iou, best_M, best_warped = iou, M, warped

    # Fine SE(2) refinement via ECC on smoothed masks (only accepted if IoU does not degrade)
    if best_iou < 0.9999:
        try:
            cad_blur = cv2.GaussianBlur(cad_bin.astype(np.float32) / 255.0, (11, 11), 3.0)
            src_blur = cv2.GaussianBlur(scaled.astype(np.float32) / 255.0, (11, 11), 3.0)
            warp_ecc = cv2.invertAffineTransform(best_M).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
            _, warp_ecc = cv2.findTransformECC(
                cad_blur, src_blur, warp_ecc, cv2.MOTION_EUCLIDEAN, criteria
            )
            M_ecc_fwd = cv2.invertAffineTransform(warp_ecc).astype(np.float64)
            warped_ecc = cv2.warpAffine(scaled, M_ecc_fwd, (cad_w, cad_h), flags=cv2.INTER_NEAREST)
            iou_ecc = _mask_iou(warped_ecc, cad_bin)
            if iou_ecc >= best_iou - 0.002:
                best_iou, best_M, best_warped = iou_ecc, M_ecc_fwd, warped_ecc
        except cv2.error:
            pass

    angle_deg = float(np.degrees(np.arctan2(best_M[1, 0], best_M[0, 0])))
    return {
        "warp_matrix_2x3": best_M,
        "aligned_mask": best_warped,
        "dx_px": round(float(best_M[0, 2]), 4),
        "dy_px": round(float(best_M[1, 2]), 4),
        "angle_deg": round(angle_deg, 4),
        "iou": round(best_iou, 6),
    }


def _warp_points_2x3(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply 2x3 affine matrix to contour points of shape (N, 1, 2)."""
    xy = pts.reshape(-1, 2).astype(np.float64)
    out = (xy @ M[:, :2].T) + M[:, 2]
    return out.reshape(-1, 1, 2).astype(np.float32)


def _contour_center_mm(cnt_mm: np.ndarray) -> np.ndarray:
    m = cv2.moments(cnt_mm)
    if m["m00"] > 1e-9:
        return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float64)
    (cx, cy), _ = cv2.minEnclosingCircle(cnt_mm)
    return np.array([cx, cy], dtype=np.float64)


def _reference_slot_dims(cad_mask: np.ndarray, view_spec: dict) -> dict[int, tuple[float, float]]:
    """Extract reference minAreaRect (length_mm, width_mm) for each CAD through-hole."""
    px_per_mm = float(view_spec["px_per_mm"])
    contours, hierarchy = cv2.findContours(cad_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cad_holes_cnt = []
    if hierarchy is not None:
        hier = hierarchy[0]
        for i, c in enumerate(contours):
            if hier[i][3] != -1 and cv2.contourArea(c) >= 16.0:
                cad_holes_cnt.append(c)

    ref_dims: dict[int, tuple[float, float]] = {}
    spec_holes = view_spec.get("through_holes", [])
    if not spec_holes or not cad_holes_cnt:
        return ref_dims

    cad_centers = np.array([_contour_center_mm(c.astype(np.float32)) / px_per_mm for c in cad_holes_cnt])
    spec_centers = np.array([h["center_mm"] for h in spec_holes], dtype=np.float64)
    cost = np.linalg.norm(spec_centers[:, None, :] - cad_centers[None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)
    for r, c in zip(r_ind, c_ind):
        _, (rw, rh), _ = cv2.minAreaRect(cad_holes_cnt[c])
        ref_dims[int(r)] = (float(max(rw, rh)) / px_per_mm, float(min(rw, rh)) / px_per_mm)
    return ref_dims


def inspect_metrology(
    image: np.ndarray | str | Path,
    cad_dir: str | Path = "output/sample_views",
    view: str = "top (+Z)",
    mm_per_px: float | None = None,
    calib_image: np.ndarray | str | Path | None = None,
    tolerance_mm: float = 0.5,
    out_overlay: str | Path | None = None,
    calib_params: dict | None = None,
    auto_scale: bool = False,
) -> dict:
    """Run Track A 2D dimensional metrology inspection against CAD spec.json."""
    cad_path = Path(cad_dir)
    spec_path = cad_path / "spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"CAD spec.json not found: {spec_path}")
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    if view not in spec_data.get("views", {}):
        raise ValueError(f"View '{view}' not found in {spec_path}")

    view_spec = spec_data["views"][view]
    cad_px_per_mm = float(view_spec["px_per_mm"])
    safe_name = view.split()[0]
    cad_mask_path = cad_path / f"{safe_name}_mask.png"
    if not cad_mask_path.exists():
        raise FileNotFoundError(f"CAD mask not found: {cad_mask_path}")
    cad_mask = cv2.imread(str(cad_mask_path), cv2.IMREAD_GRAYSCALE)
    if cad_mask is None:
        raise ValueError(f"Failed to read CAD mask: {cad_mask_path}")

    if calib_image is not None:
        calib_res = calibrate_charuco(calib_image, **(calib_params or {}))
        resolved_mm_per_px = float(calib_res["mm_per_px"])
        scale_source = "charuco"
    elif mm_per_px is not None:
        resolved_mm_per_px = float(mm_per_px)
        if resolved_mm_per_px <= 0:
            raise ValueError(f"mm_per_px must be positive, got {mm_per_px}")
        scale_source = "explicit"
    else:
        resolved_mm_per_px = 1.0 / cad_px_per_mm
        scale_source = "cad_default"

    img_arr = _load_image(image)
    test_mask, outer_raw, hole_raw = extract_foreground_and_contours(img_arr)

    if auto_scale and np.any(test_mask > 0) and np.any(cad_mask > 0):
        scale_to_cad = float(np.sqrt(float(np.sum(cad_mask > 0)) / float(np.sum(test_mask > 0))))
        resolved_mm_per_px = scale_to_cad / cad_px_per_mm
        scale_source = "auto_fit_to_cad"
    else:
        scale_to_cad = resolved_mm_per_px * cad_px_per_mm
    align_res = align_to_cad_mask(test_mask, cad_mask, scale_to_cad=scale_to_cad)
    M_fwd = align_res["warp_matrix_2x3"]
    M_inv = cv2.invertAffineTransform(M_fwd)

    def _to_cad_mm(cnt_raw: np.ndarray) -> np.ndarray:
        pts_scaled_px = cnt_raw.astype(np.float32) * float(scale_to_cad)
        pts_cad_px = _warp_points_2x3(pts_scaled_px, M_fwd)
        return pts_cad_px / float(cad_px_per_mm)

    failing_features: list[str] = []

    # 1. Outer dimensions
    nom_w = float(max(view_spec["width_mm"], view_spec["height_mm"]))
    nom_h = float(min(view_spec["width_mm"], view_spec["height_mm"]))
    if outer_raw:
        main_outer_idx = int(np.argmax([cv2.contourArea(c) for c in outer_raw]))
        main_outer_raw = outer_raw[main_outer_idx]
        main_outer_mm = _to_cad_mm(main_outer_raw)
        _, (rw, rh), _ = cv2.minAreaRect(main_outer_mm)
        meas_w, meas_h = float(max(rw, rh)), float(min(rw, rh))
    else:
        main_outer_raw = None
        meas_w, meas_h = 0.0, 0.0

    delta_w = meas_w - nom_w
    delta_h = meas_h - nom_h
    pass_w = abs(delta_w) <= tolerance_mm
    pass_h = abs(delta_h) <= tolerance_mm
    if not pass_w:
        failing_features.append(f"outer_width ({delta_w:+.3f} mm)")
    if not pass_h:
        failing_features.append(f"outer_height ({delta_h:+.3f} mm)")

    outer_dimensions = {
        "width": {
            "measured_mm": round(meas_w, 3),
            "nominal_mm": round(nom_w, 3),
            "delta_mm": round(delta_w, 3),
            "pass": bool(pass_w),
        },
        "height": {
            "measured_mm": round(meas_h, 3),
            "nominal_mm": round(nom_h, 3),
            "delta_mm": round(delta_h, 3),
            "pass": bool(pass_h),
        },
    }

    # 2. Hole matching & per-feature checks
    spec_holes = view_spec.get("through_holes", [])
    ref_slot_dims = _reference_slot_dims(cad_mask, view_spec)

    det_holes_mm = [_to_cad_mm(c) for c in hole_raw]
    det_centers = np.array([_contour_center_mm(c) for c in det_holes_mm], dtype=np.float64) if det_holes_mm else np.empty((0, 2))
    cad_centers = np.array([h["center_mm"] for h in spec_holes], dtype=np.float64) if spec_holes else np.empty((0, 2))

    matched_cad_to_det: dict[int, int] = {}
    matched_det: set[int] = set()
    gate_mm = max(5.0, 4.0 * tolerance_mm)

    if len(spec_holes) > 0 and len(det_holes_mm) > 0:
        cost = np.linalg.norm(cad_centers[:, None, :] - det_centers[None, :, :], axis=2)
        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= gate_mm:
                matched_cad_to_det[int(r)] = int(c)
                matched_det.add(int(c))

    circular_holes: list[dict] = []
    obround_slots: list[dict] = []
    missing_holes: list[dict] = []
    extra_holes: list[dict] = []
    det_pass_map: dict[int, tuple[bool, str]] = {}

    for cad_idx, cad_h in enumerate(spec_holes):
        is_circ = float(cad_h["circularity"]) >= 0.85
        h_type = "circular_hole" if is_circ else "obround_slot"
        nom_c = [round(float(v), 3) for v in cad_h["center_mm"]]

        if cad_idx not in matched_cad_to_det:
            missing_holes.append({"id": cad_idx, "type": h_type, "nominal_center_mm": nom_c})
            failing_features.append(f"missing_{h_type}_{cad_idx}")
            continue

        det_idx = matched_cad_to_det[cad_idx]
        cnt_mm = det_holes_mm[det_idx]
        det_c = det_centers[det_idx]
        pos_err = float(np.linalg.norm(det_c - cad_centers[cad_idx]))
        area_mm2 = float(cv2.contourArea(hole_raw[det_idx])) * (resolved_mm_per_px ** 2)
        meas_eq_d = float(np.sqrt(4.0 * area_mm2 / np.pi))
        nom_eq_d = float(cad_h["equiv_diameter_mm"])

        if is_circ:
            delta_d = meas_eq_d - nom_eq_d
            passed = (abs(delta_d) <= tolerance_mm) and (pos_err <= tolerance_mm)
            if not passed:
                failing_features.append(
                    f"circular_hole_{cad_idx} (d={delta_d:+.3f}, pos={pos_err:.3f} mm)"
                )
            det_pass_map[det_idx] = (passed, f"H{cad_idx} {delta_d:+.2f}mm")
            circular_holes.append({
                "id": cad_idx,
                "center_mm": [round(float(det_c[0]), 3), round(float(det_c[1]), 3)],
                "nominal_center_mm": nom_c,
                "pos_error_mm": round(pos_err, 3),
                "measured_diameter_mm": round(meas_eq_d, 3),
                "nominal_diameter_mm": round(nom_eq_d, 3),
                "delta_mm": round(delta_d, 3),
                "pass": bool(passed),
            })
        else:
            _, (sw, sh), _ = cv2.minAreaRect(cnt_mm)
            meas_len, meas_wid = float(max(sw, sh)), float(min(sw, sh))
            nom_len, nom_wid = ref_slot_dims.get(
                cad_idx,
                (float(max(cad_h["bbox_mm"])), float(min(cad_h["bbox_mm"]))),
            )
            delta_len = meas_len - nom_len
            delta_wid = meas_wid - nom_wid
            delta_eq = meas_eq_d - nom_eq_d
            passed = (
                (abs(delta_len) <= tolerance_mm)
                and (abs(delta_wid) <= tolerance_mm)
                and (abs(delta_eq) <= tolerance_mm)
                and (pos_err <= tolerance_mm)
            )
            if not passed:
                failing_features.append(
                    f"obround_slot_{cad_idx} (dL={delta_len:+.3f}, dW={delta_wid:+.3f}, pos={pos_err:.3f} mm)"
                )
            det_pass_map[det_idx] = (passed, f"S{cad_idx} {delta_len:+.2f}/{delta_wid:+.2f}mm")
            obround_slots.append({
                "id": cad_idx,
                "center_mm": [round(float(det_c[0]), 3), round(float(det_c[1]), 3)],
                "nominal_center_mm": nom_c,
                "pos_error_mm": round(pos_err, 3),
                "measured_length_mm": round(meas_len, 3),
                "nominal_length_mm": round(nom_len, 3),
                "delta_length_mm": round(delta_len, 3),
                "measured_width_mm": round(meas_wid, 3),
                "nominal_width_mm": round(nom_wid, 3),
                "delta_width_mm": round(delta_wid, 3),
                "measured_equiv_diameter_mm": round(meas_eq_d, 3),
                "nominal_equiv_diameter_mm": round(nom_eq_d, 3),
                "pass": bool(passed),
            })

    for det_idx in range(len(det_holes_mm)):
        if det_idx not in matched_det:
            area_mm2 = float(cv2.contourArea(hole_raw[det_idx])) * (resolved_mm_per_px ** 2)
            eq_d = float(np.sqrt(4.0 * area_mm2 / np.pi))
            dc = det_centers[det_idx]
            extra_holes.append({
                "det_index": det_idx,
                "center_mm": [round(float(dc[0]), 3), round(float(dc[1]), 3)],
                "equiv_diameter_mm": round(eq_d, 3),
            })
            det_pass_map[det_idx] = (False, "EXTRA")
            failing_features.append(f"extra_hole_{det_idx}")

    # 3. All C(K, 2) hole-to-hole distances
    hole_distances: list[dict] = []
    for i in range(len(spec_holes)):
        for j in range(i + 1, len(spec_holes)):
            nom_d = float(np.linalg.norm(cad_centers[i] - cad_centers[j]))
            if i in matched_cad_to_det and j in matched_cad_to_det:
                ci = det_centers[matched_cad_to_det[i]]
                cj = det_centers[matched_cad_to_det[j]]
                meas_d = float(np.linalg.norm(ci - cj))
                delta_d = meas_d - nom_d
                passed = abs(delta_d) <= tolerance_mm
                if not passed:
                    failing_features.append(f"hole_distance_{i}_{j} ({delta_d:+.3f} mm)")
                hole_distances.append({
                    "pair": [i, j],
                    "measured_mm": round(meas_d, 3),
                    "nominal_mm": round(nom_d, 3),
                    "delta_mm": round(delta_d, 3),
                    "pass": bool(passed),
                })
            else:
                failing_features.append(f"hole_distance_{i}_{j} (missing)")
                hole_distances.append({
                    "pair": [i, j],
                    "measured_mm": None,
                    "nominal_mm": round(nom_d, 3),
                    "delta_mm": None,
                    "pass": False,
                })

    status = "PASS" if len(failing_features) == 0 else "FAIL"

    # 4. Visual overlay
    overlay_path_str: str | None = None
    if out_overlay is not None:
        overlay_path = Path(out_overlay)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        vis = cv2.cvtColor(img_arr, cv2.COLOR_GRAY2BGR) if img_arr.ndim == 2 else img_arr.copy()

        if main_outer_raw is not None:
            outer_ok = pass_w and pass_h
            col = (0, 210, 0) if outer_ok else (0, 0, 255)
            cv2.drawContours(vis, [np.round(main_outer_raw).astype(np.int32)], -1, col, 2)
            if not outer_ok:
                box = cv2.boxPoints(cv2.minAreaRect(main_outer_raw)).astype(np.int32)
                cv2.drawContours(vis, [box], 0, (0, 0, 255), 1)
                bx, by = int(box[:, 0].min()), max(44, int(box[:, 1].min()) - 6)
                cv2.putText(
                    vis,
                    f"W:{delta_w:+.2f}mm H:{delta_h:+.2f}mm",
                    (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

        for det_idx, cnt_raw in enumerate(hole_raw):
            ok, label = det_pass_map.get(det_idx, (True, ""))
            col = (0, 210, 0) if ok else (0, 0, 255)
            cv2.drawContours(vis, [np.round(cnt_raw).astype(np.int32)], -1, col, 2)
            if not ok:
                x, y, w, h = cv2.boundingRect(np.round(cnt_raw).astype(np.int32))
                cv2.rectangle(vis, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 0, 255), 1)
                cv2.putText(
                    vis, label, (x, max(44, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA
                )

        # Project missing CAD holes back onto raw image space
        for mh in missing_holes:
            cad_pt = np.array([[mh["nominal_center_mm"]]], dtype=np.float32) * float(cad_px_per_mm)
            raw_pt = _warp_points_2x3(cad_pt, M_inv).reshape(2) / float(scale_to_cad)
            cx, cy = int(round(raw_pt[0])), int(round(raw_pt[1]))
            cv2.circle(vis, (cx, cy), 14, (255, 0, 255), 2)
            cv2.drawMarker(vis, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(
                vis, f"MISSING #{mh['id']}", (cx + 12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA
            )

        banner_col = (0, 150, 0) if status == "PASS" else (0, 0, 200)
        banner_txt = (
            f"PASS | tol=+/-{tolerance_mm:.2f} mm"
            if status == "PASS"
            else f"FAIL | {len(failing_features)} failing features"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), banner_col, -1)
        cv2.putText(vis, banner_txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(overlay_path), vis)
        overlay_path_str = str(overlay_path)

    return {
        "status": status,
        "view": view,
        "tolerance_mm": float(tolerance_mm),
        "mm_per_px": round(resolved_mm_per_px, 6),
        "scale_source": scale_source,
        "alignment": {
            "dx_px": align_res["dx_px"],
            "dy_px": align_res["dy_px"],
            "angle_deg": align_res["angle_deg"],
            "iou": align_res["iou"],
        },
        "outer_dimensions": outer_dimensions,
        "circular_holes": circular_holes,
        "obround_slots": obround_slots,
        "hole_distances": hole_distances,
        "missing_holes": missing_holes,
        "extra_holes": extra_holes,
        "failing_features": failing_features,
        "overlay_path": overlay_path_str,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track A: CAD-Guided 2D Dimensional Metrology")
    parser.add_argument("image", type=Path, help="Input part image path")
    parser.add_argument("--cad-dir", type=Path, default=Path("output/sample_views"))
    parser.add_argument("--view", type=str, default="top (+Z)")
    parser.add_argument("--calib-image", type=Path, default=None)
    parser.add_argument("--mm-per-px", type=float, default=None)
    parser.add_argument("--tolerance-mm", type=float, default=0.5)
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=5)
    parser.add_argument("--square-mm", type=float, default=20.0)
    parser.add_argument("--marker-mm", type=float, default=15.0)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-overlay", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        calib_params = {
            "squares_x": args.squares_x,
            "squares_y": args.squares_y,
            "square_length_mm": args.square_mm,
            "marker_length_mm": args.marker_mm,
        }
        result = inspect_metrology(
            image=args.image,
            cad_dir=args.cad_dir,
            view=args.view,
            mm_per_px=args.mm_per_px,
            calib_image=args.calib_image,
            tolerance_mm=args.tolerance_mm,
            out_overlay=args.out_overlay,
            calib_params=calib_params,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
