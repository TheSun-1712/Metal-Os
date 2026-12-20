"""
defect_check.py — Track B: CAD-Aligned Few-Shot Surface Defect Detection

Detects and localizes physical surface defects (dents, scratches, misalignments)
using only canonical CAD reference assets and 1..10 normal part images,
invariant to global luminosity shifts, linear lighting ramps, and specular glare.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np


_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_K25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

_REF_MED = 180.0
_REF_SCALE = 20.0
_DEFECT_COLORS = {
    "dent": (0, 165, 255),          # orange (BGR)
    "scratch": (0, 0, 255),         # red
    "misalignment": (255, 0, 255),  # magenta
}


def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _load_image(item: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(item, (str, Path)):
        img = cv2.imread(str(item), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {item}")
        return img
    return np.asarray(item)


def _fit_trimmed_plane(xs: np.ndarray, ys: np.ndarray, vals: np.ndarray, h: int, w: int, n_iter: int = 3) -> tuple[np.ndarray, float]:
    xn = xs.astype(np.float32) / max(float(w), 1.0) - 0.5
    yn = ys.astype(np.float32) / max(float(h), 1.0) - 0.5
    A = np.column_stack([xn, yn, np.ones_like(xn)])
    keep = np.ones(len(vals), dtype=bool)
    coef = np.array([0.0, 0.0, float(np.median(vals))], dtype=np.float32)
    for _ in range(n_iter):
        if keep.sum() < 12:
            break
        coef, _, _, _ = np.linalg.lstsq(A[keep], vals[keep], rcond=None)
        res = vals - A @ coef
        med = float(np.median(res[keep]))
        mad = max(float(1.4826 * np.median(np.abs(res[keep] - med))), 0.5)
        nk = np.abs(res - med) <= 2.5 * mad
        if nk.sum() >= 20:
            keep = nk
    res_in = vals[keep] - (A[keep] @ coef)
    mad_in = float(1.4826 * np.median(np.abs(res_in - np.median(res_in))))
    return coef.astype(np.float32), mad_in


def _eval_plane(coef: np.ndarray, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return coef[0] * (xx / max(float(w), 1.0) - 0.5) + coef[1] * (yy / max(float(h), 1.0) - 0.5) + coef[2]


def _extract_fg_mask(gray_u8: np.ndarray) -> np.ndarray:
    """Ramp- and glare-robust foreground segmentation via border plane + hysteresis."""
    h, w = gray_u8.shape
    g = gray_u8.astype(np.float32)
    b = min(4, max(1, min(h, w) // 8))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True

    if len(np.unique(gray_u8)) <= 2:
        bg_med = float(np.median(g[border_mask]))
        return ((g != bg_med) * 255).astype(np.uint8)

    ys, xs = np.where(border_mask)
    coef, bg_mad = _fit_trimmed_plane(xs, ys, g[ys, xs], h, w)
    plane = _eval_plane(coef, h, w)
    diff = np.abs(g - plane)

    low_t = max(10.0, 5.0 * bg_mad)
    d8 = np.clip(diff, 0, 255).astype(np.uint8)
    high_t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high_t = max(float(high_t), low_t + 5.0)

    low_bin = (diff > low_t).astype(np.uint8)
    _, lbl = cv2.connectedComponents(low_bin)
    hi_lbls = np.unique(lbl[diff > high_t])
    hi_lbls = hi_lbls[hi_lbls > 0]
    fg = np.isin(lbl, hi_lbls).astype(np.uint8) * 255

    # Close only tiny <16 px pinholes so real through-holes stay open
    inv = (fg == 0).astype(np.uint8)
    n_inv, ilbl, istats, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n_inv):
        if istats[i, cv2.CC_STAT_AREA] < 16:
            fg[ilbl == i] = 255
    return fg


def _align_to_cad(test_mask: np.ndarray, cad_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Scale-adaptive coarse principal-axis (0/180 + sweep) + 0.5x ECC SE(2) alignment."""
    hc, wc = cad_mask.shape
    ht, wt = test_mask.shape
    cad_bin = cad_mask > 0
    mc = cv2.moments(cad_bin.astype(np.uint8), binaryImage=True)
    mt = cv2.moments((test_mask > 0).astype(np.uint8), binaryImage=True)
    if mc["m00"] <= 0:
        raise ValueError("cad_mask is empty")
    if mt["m00"] <= 0:
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(test_mask, M, (wc, hc), flags=cv2.INTER_NEAREST)
        return M, warped, 0.0, 0.0, 0.0, 0.0

    # Handle different-resolution / scaled test images while leaving <=3% size defects untouched
    raw_scale = float(np.sqrt(mc["m00"] / mt["m00"]))
    scale = raw_scale if abs(raw_scale - 1.0) > 0.03 else 1.0

    cxc, cyc = mc["m10"] / mc["m00"], mc["m01"] / mc["m00"]
    cxt, cyt = mt["m10"] / mt["m00"], mt["m01"] / mt["m00"]
    ac = 0.5 * np.arctan2(2.0 * mc["mu11"], mc["mu20"] - mc["mu02"])
    at = 0.5 * np.arctan2(2.0 * mt["mu11"], mt["mu20"] - mt["mu02"])
    dtheta = float(np.degrees(ac - at))

    def make_M(ang_deg: float, s: float = scale) -> np.ndarray:
        rad = np.radians(ang_deg)
        ca, sa = s * float(np.cos(rad)), s * float(np.sin(rad))
        tx = cxc - (ca * cxt - sa * cyt)
        ty = cyc - (sa * cxt + ca * cyt)
        return np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)

    cands = [make_M(dtheta), make_M(dtheta + 180.0)]
    if scale == 1.0 and (ht, wt) == (hc, wc):
        cands.insert(0, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))

    best_iou = -1.0
    best_M = cands[0]
    best_ang = dtheta
    for idx, M in enumerate(cands):
        w = cv2.warpAffine(test_mask, M, (wc, hc), flags=cv2.INTER_NEAREST) > 0
        iou = float(np.sum(w & cad_bin)) / max(1, int(np.sum(w | cad_bin)))
        if iou > best_iou:
            best_iou, best_M = iou, M
            if scale == 1.0 and (ht, wt) == (hc, wc) and idx == 0:
                best_ang = 0.0
            else:
                best_ang = dtheta if (idx == 0 or (scale == 1.0 and (ht, wt) == (hc, wc) and idx == 1)) else dtheta + 180.0

    if best_iou < 0.70:
        for delta in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0):
            M = make_M(best_ang + delta)
            w = cv2.warpAffine(test_mask, M, (wc, hc), flags=cv2.INTER_NEAREST) > 0
            iou = float(np.sum(w & cad_bin)) / max(1, int(np.sum(w | cad_bin)))
            if iou > best_iou:
                best_iou, best_M = iou, M

    # Pre-warp to CAD scale via best_M, refine residual at 0.5x resolution, then compose
    pre_mask = cv2.warpAffine(test_mask, best_M, (wc, hc), flags=cv2.INTER_NEAREST)
    hs, ws = max(16, hc // 2), max(16, wc // 2)
    cad_half = cv2.resize(cad_bin.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    pre_half = cv2.resize((pre_mask > 0).astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    cad_f = cv2.GaussianBlur(cad_half, (7, 7), 1.5)
    pre_f = cv2.GaussianBlur(pre_half, (7, 7), 1.5)
    M_ref_half = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        motion = cv2.MOTION_AFFINE if scale != 1.0 else cv2.MOTION_EUCLIDEAN
        _, M_ref_half = cv2.findTransformECC(pre_f, cad_f, M_ref_half, motion, crit)
        if scale != 1.0:
            U, S, Vt = np.linalg.svd(M_ref_half[:2, :2])
            s_ref = float(np.sqrt(max(S[0] * S[1], 1e-6)))
            M_ref_half[:2, :2] = s_ref * (U @ Vt)
        M_ref = M_ref_half.copy()
        M_ref[0, 2] *= 2.0
        M_ref[1, 2] *= 2.0
        A_ref = np.vstack([M_ref, [0.0, 0.0, 1.0]])
        A_best = np.vstack([best_M, [0.0, 0.0, 1.0]])
        M_ecc = (A_ref @ A_best)[:2, :].astype(np.float32)
    except cv2.error:
        M_ecc = best_M

    w_ecc = cv2.warpAffine(test_mask, M_ecc, (wc, hc), flags=cv2.INTER_NEAREST)
    iou_ecc = float(np.sum((w_ecc > 0) & cad_bin)) / max(1, int(np.sum((w_ecc > 0) | cad_bin)))
    if iou_ecc < best_iou - 0.01:
        M_ecc = best_M
        w_ecc = pre_mask
        iou_ecc = best_iou

    angle_deg = float(np.degrees(np.arctan2(M_ecc[1, 0], M_ecc[0, 0])))
    return M_ecc, w_ecc, float(M_ecc[0, 2]), float(M_ecc[1, 2]), angle_deg, iou_ecc


def _refine_with_grad_ecc(
    test_u8: np.ndarray,
    fg_mask: np.ndarray,
    ref_f32: np.ndarray,
    cad_bin: np.ndarray,
    M0: np.ndarray,
    iou0: float,
    allow_scale: bool,
) -> tuple[np.ndarray, float]:
    """Sub-pixel/sub-scale ECC refinement on normalized gradient magnitude (eliminates binary mask threshold bias)."""
    hc, wc = cad_bin.shape
    w_pre = cv2.warpAffine(test_u8, M0, (wc, hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hs, ws = max(16, hc // 2), max(16, wc // 2)
    g_ref = _sobel_mag(cv2.GaussianBlur(cv2.resize(ref_f32, (ws, hs), interpolation=cv2.INTER_AREA), (5, 5), 1.0))
    g_pre = _sobel_mag(cv2.GaussianBlur(cv2.resize(w_pre.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA), (5, 5), 1.0))
    g_ref = np.clip(g_ref / max(float(np.percentile(g_ref, 98.0)), 1.0), 0.0, 2.0).astype(np.float32)
    g_pre = np.clip(g_pre / max(float(np.percentile(g_pre, 98.0)), 1.0), 0.0, 2.0).astype(np.float32)

    M_ref = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    motion = cv2.MOTION_AFFINE if allow_scale else cv2.MOTION_EUCLIDEAN
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
        _, M_ref = cv2.findTransformECC(g_pre, g_ref, M_ref, motion, crit)
        if allow_scale:
            U, S, Vt = np.linalg.svd(M_ref[:2, :2])
            s_ref = float(np.sqrt(max(S[0] * S[1], 1e-6)))
            A_sim = s_ref * (U @ Vt)
            c = np.array([ws / 2.0, hs / 2.0], dtype=np.float32)
            M_ref[:2, 2] += (M_ref[:2, :2] - A_sim) @ c
            M_ref[:2, :2] = A_sim
        M_ref[:, 2] *= 2.0
        if abs(float(M_ref[0, 2])) > 8.0 or abs(float(M_ref[1, 2])) > 8.0:
            return M0, iou0
        M_tot = (np.vstack([M_ref, [0.0, 0.0, 1.0]]) @ np.vstack([M0, [0.0, 0.0, 1.0]]))[:2, :].astype(np.float32)
        fg_bin = cv2.warpAffine((fg_mask > 0).astype(np.uint8), M_tot, (wc, hc), flags=cv2.INTER_NEAREST) > 0
        iou_tot = float(np.sum(fg_bin & cad_bin)) / max(1, int(np.sum(fg_bin | cad_bin)))
        if iou_tot >= iou0 - 0.002:
            return M_tot, iou_tot
    except cv2.error:
        pass
    return M0, iou0


def _level_and_normalize(
    gray_f32: np.ndarray,
    inner_mask: np.ndarray,
    mu_norm: np.ndarray | None = None,
) -> np.ndarray:
    """Order-safe 2D illumination plane leveling BEFORE robust scale normalization."""
    h, w = gray_f32.shape
    ys_all, xs_all = np.where(inner_mask)
    stride = 4 if len(ys_all) > 20000 else 1
    ys, xs = ys_all[::stride], xs_all[::stride]
    vals = gray_f32[ys, xs]

    xn = xs.astype(np.float32) / max(float(w), 1.0) - 0.5
    yn = ys.astype(np.float32) / max(float(h), 1.0) - 0.5

    # Jointly regress (alpha, ax, by, c) against reference mu_norm on unsaturated non-glare pixels
    if mu_norm is not None:
        mu_v = (mu_norm[ys, xs] - _REF_MED).astype(np.float32)
        unsat = (vals < 248.0) & (vals > 5.0)
        if unsat.sum() < 100:
            unsat = np.ones(len(vals), dtype=bool)
        if float(np.std(mu_v[unsat])) > 2.0:
            A = np.column_stack([mu_v, xn, yn, np.ones_like(xn)])
            p85 = float(np.percentile(vals[unsat], 85.0))
            keep = unsat & (vals <= p85)
            coef = np.array([1.0, 0.0, 0.0, float(np.median(vals[keep]))], dtype=np.float32)
            for _ in range(4):
                if keep.sum() < 50:
                    break
                coef, _, _, _ = np.linalg.lstsq(A[keep], vals[keep], rcond=None)
                res = vals - A @ coef
                sub = res[unsat]
                p88_r = float(np.percentile(sub, 88.0))
                sub_ns = sub[sub <= p88_r]
                med_r = float(np.median(sub_ns))
                mad_r = max(float(1.4826 * np.median(np.abs(sub_ns - med_r))), 1.0)
                nk = unsat & (res <= p88_r) & (res >= med_r - 3.0 * mad_r) & (res <= med_r + 2.0 * mad_r)
                if nk.sum() >= 100:
                    keep = nk
            alpha = max(float(coef[0]), 0.15)
            plane = _eval_plane(coef[1:].astype(np.float32), h, w)
            return (gray_f32 - plane) / alpha + _REF_MED

    # Intensity-space 2-pass trimmed 2D linear plane leveling + robust MAD/IQR scaling
    p90_init = float(np.percentile(vals, 90.0))
    A = np.column_stack([xn, yn, np.ones_like(xn)])
    keep = vals <= p90_init
    coef = np.array([0.0, 0.0, float(np.median(vals[keep]))], dtype=np.float32)
    for _ in range(3):
        if keep.sum() < 20:
            break
        coef, _, _, _ = np.linalg.lstsq(A[keep], vals[keep], rcond=None)
        res = vals - A @ coef
        p90_r = float(np.percentile(res, 90.0))
        sub = res[res <= p90_r]
        med_r = float(np.median(sub))
        mad_r = max(float(1.4826 * np.median(np.abs(sub - med_r))), 1.0)
        nk = (res <= p90_r) & (res >= med_r - 3.5 * mad_r) & (res <= med_r + 2.5 * mad_r)
        if nk.sum() >= 100:
            keep = nk

    plane = _eval_plane(coef.astype(np.float32), h, w)
    leveled = gray_f32 - plane

    lvals = leveled[ys, xs]
    ns = lvals <= float(np.percentile(lvals, 90.0))
    ns_vals = lvals[ns]
    med = float(np.median(ns_vals))
    mad = float(1.4826 * np.median(np.abs(ns_vals - med)))
    iqr_half = 0.5 * float(np.percentile(ns_vals, 85.0) - np.percentile(ns_vals, 15.0))
    scale = max(mad, iqr_half, 2.0)
    return (leveled - med) * (_REF_SCALE / scale) + _REF_MED


def _pad_exterior(img: np.ndarray, inner_mask: np.ndarray) -> np.ndarray:
    """Smoothly extrapolate interior intensities outward so top-hat kernels ignore CAD borders."""
    mf = inner_mask.astype(np.float32)
    w_blur = np.maximum(cv2.GaussianBlur(mf, (15, 15), 4.0), 1e-4)
    extrap = cv2.GaussianBlur(img * mf, (15, 15), 4.0) / w_blur
    return np.where(inner_mask, img, extrap).astype(np.float32)


def _sobel_mag(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


class DefectDetector:
    """CAD-aligned few-shot surface defect detector (1..10 normal images)."""

    def __init__(self, px_per_mm: float = 10.0, threshold: float = 1.0, view: str = "top (+Z)") -> None:
        self.px_per_mm = float(px_per_mm)
        self.threshold = float(threshold)
        self.view = str(view)
        self._fitted = False

    def fit(
        self,
        normal_images: Sequence[np.ndarray],
        cad_mask: np.ndarray,
        cad_shaded: np.ndarray | None = None,
        align: bool = True,
    ) -> "DefectDetector":
        if not (1 <= len(normal_images) <= 10):
            raise ValueError(f"DefectDetector.fit requires 1..10 normal images, got {len(normal_images)}")

        self.cad_mask = (_to_gray_u8(cad_mask) > 0).astype(np.uint8) * 255
        self.inner_mask = cv2.erode(self.cad_mask, _K5) > 0
        hc, wc = self.cad_mask.shape
        self.num_normals_used = len(normal_images)

        norm_stack = []
        wth5_stack, bth5_stack = [], []
        wth9_stack, bth9_stack = [], []
        bth25_stack = []

        for img in normal_images:
            g_u8 = _to_gray_u8(img)
            if align:
                fg = _extract_fg_mask(g_u8)
                M, _, _, _, _, _ = _align_to_cad(fg, self.cad_mask)
                g_u8 = cv2.warpAffine(g_u8, M, (wc, hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            elif g_u8.shape != (hc, wc):
                g_u8 = cv2.resize(g_u8, (wc, hc), interpolation=cv2.INTER_LINEAR)

            norm = _level_and_normalize(g_u8.astype(np.float32), self.inner_mask)
            pad = _pad_exterior(norm, self.inner_mask)
            norm_stack.append(norm)
            wth5_stack.append(pad - cv2.morphologyEx(pad, cv2.MORPH_OPEN, _K5))
            bth5_stack.append(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, _K5) - pad)
            wth9_stack.append(pad - cv2.morphologyEx(pad, cv2.MORPH_OPEN, _K9))
            bth9_stack.append(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, _K9) - pad)
            bth25_stack.append(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, _K25) - pad)

        stack = np.stack(norm_stack, axis=0)
        self.mu_norm = np.median(stack, axis=0).astype(np.float32)
        self.mu_pad = _pad_exterior(self.mu_norm, self.inner_mask)
        std_pix = np.std(stack, axis=0).astype(np.float32) if len(norm_stack) > 1 else np.zeros_like(self.mu_norm)

        # Compute CAD structural gradients on smoothed reference so flat-surface pixel noise never fires
        mu_smooth = cv2.GaussianBlur(self.mu_pad, (5, 5), 1.0)
        self.base_grad_mean = _sobel_mag(mu_smooth).astype(np.float32)

        if cad_shaded is not None:
            cs_u8 = _to_gray_u8(cad_shaded)
            if cs_u8.shape != (hc, wc):
                cs_u8 = cv2.resize(cs_u8, (wc, hc), interpolation=cv2.INTER_LINEAR)
            cs_norm = _level_and_normalize(cs_u8.astype(np.float32), self.inner_mask)
            edge_grad = _sobel_mag(_pad_exterior(cs_norm, self.inner_mask))
        else:
            edge_grad = _sobel_mag(self.mu_pad)

        edge_dil = cv2.dilate(np.maximum(edge_grad, self.base_grad_mean), _K5)
        self.sigma_norm = np.maximum.reduce([std_pix, np.minimum(edge_dil * 0.14, 22.0), np.full_like(self.mu_norm, 6.0)])
        self.edge_res_tol = edge_dil * 0.35 + std_pix * 1.5
        edge_th_tol = edge_dil * 0.22
        self.base_wth = {
            5: cv2.dilate(np.max(np.stack(wth5_stack, axis=0), axis=0), _K5) + edge_th_tol,
            9: cv2.dilate(np.max(np.stack(wth9_stack, axis=0), axis=0), _K5) + edge_th_tol,
        }
        self.base_bth = {
            5: cv2.dilate(np.max(np.stack(bth5_stack, axis=0), axis=0), _K5) + edge_th_tol,
            9: cv2.dilate(np.max(np.stack(bth9_stack, axis=0), axis=0), _K5) + edge_th_tol,
        }
        self.base_bth25 = cv2.dilate(np.max(np.stack(bth25_stack, axis=0), axis=0), _K5) + edge_th_tol

        cad_bin = (self.cad_mask > 0).astype(np.uint8)
        self.dt_cad = np.maximum(
            cv2.distanceTransform((cad_bin == 0).astype(np.uint8), cv2.DIST_L2, 5),
            cv2.distanceTransform(cad_bin, cv2.DIST_L2, 5),
        )
        self._fitted = True
        return self

    def save_model(self, path: str | Path) -> Path:
        """Persist fitted normal baseline to a compressed .npz archive."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted DefectDetector.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "px_per_mm": self.px_per_mm,
            "threshold": self.threshold,
            "view": self.view,
            "num_normals_used": self.num_normals_used,
        }
        np.savez_compressed(
            str(out),
            meta_json=np.array(json.dumps(meta)),
            cad_mask=self.cad_mask,
            inner_mask=self.inner_mask.astype(np.uint8),
            mu_norm=self.mu_norm,
            mu_pad=self.mu_pad,
            base_grad_mean=self.base_grad_mean,
            sigma_norm=self.sigma_norm,
            edge_res_tol=self.edge_res_tol,
            base_bth25=self.base_bth25,
            dt_cad=self.dt_cad,
        )
        return out

    @classmethod
    def load_model(cls, path: str | Path, threshold: float | None = None) -> "DefectDetector":
        """Restore a fitted DefectDetector from a .npz archive."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Saved model not found: {p}")
        with np.load(str(p), allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            det = cls(
                px_per_mm=float(meta["px_per_mm"]),
                threshold=float(threshold) if threshold is not None else float(meta["threshold"]),
                view=str(meta["view"]),
            )
            det.num_normals_used = int(meta["num_normals_used"])
            det.cad_mask = data["cad_mask"].astype(np.uint8)
            det.inner_mask = data["inner_mask"].astype(bool)
            det.mu_norm = data["mu_norm"].astype(np.float32)
            det.mu_pad = data["mu_pad"].astype(np.float32)
            det.base_grad_mean = data["base_grad_mean"].astype(np.float32)
            det.sigma_norm = data["sigma_norm"].astype(np.float32)
            det.edge_res_tol = data["edge_res_tol"].astype(np.float32)
            det.base_bth25 = data["base_bth25"].astype(np.float32)
            det.dt_cad = data["dt_cad"].astype(np.float32)
            det._fitted = True
        return det

    def predict(
        self,
        test_image: np.ndarray,
        align: bool = True,
        save_overlay: str | Path | None = None,
    ) -> dict:
        if not self._fitted:
            raise RuntimeError("DefectDetector must be fitted before calling predict()")

        hc, wc = self.cad_mask.shape
        raw_orig = _load_image(test_image)
        g_u8 = _to_gray_u8(raw_orig)
        fg_mask = _extract_fg_mask(g_u8)

        if align:
            M, aligned_mask, dx_px, dy_px, angle_deg, iou = _align_to_cad(fg_mask, self.cad_mask)
            est_scale = float(np.hypot(M[0, 0], M[1, 0]))
            if abs(est_scale - 1.0) > 0.03 or abs(angle_deg) > 1.0:
                M, iou = _refine_with_grad_ecc(
                    g_u8, fg_mask, self.mu_norm, self.cad_mask > 0, M, iou, allow_scale=(abs(est_scale - 1.0) > 0.03)
                )
                aligned_mask = cv2.warpAffine(fg_mask, M, (wc, hc), flags=cv2.INTER_NEAREST)
                dx_px, dy_px = float(M[0, 2]), float(M[1, 2])
                angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                est_scale = float(np.hypot(M[0, 0], M[1, 0]))
            aligned_gray = cv2.warpAffine(g_u8, M, (wc, hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if raw_orig.ndim == 3:
                aligned_bgr = cv2.warpAffine(raw_orig, M, (wc, hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                aligned_bgr = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2BGR)
        else:
            dx_px, dy_px, angle_deg, est_scale = 0.0, 0.0, 0.0, 1.0
            if g_u8.shape != (hc, wc):
                aligned_gray = cv2.resize(g_u8, (wc, hc), interpolation=cv2.INTER_LINEAR)
                aligned_mask = cv2.resize(fg_mask, (wc, hc), interpolation=cv2.INTER_NEAREST)
            else:
                aligned_gray = g_u8
                aligned_mask = fg_mask
            aligned_bgr = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2BGR) if raw_orig.ndim != 3 else cv2.resize(raw_orig, (wc, hc))
            cad_b = self.cad_mask > 0
            am_b = aligned_mask > 0
            iou = float(np.sum(am_b & cad_b)) / max(1, int(np.sum(am_b | cad_b)))

        # 1) Misalignment channel: boundary/hole XOR + internal gradient displacement
        xor = (((aligned_mask > 0) ^ (self.cad_mask > 0)).astype(np.uint8)) * 255
        xor_open = cv2.morphologyEx(xor, cv2.MORPH_OPEN, _K5)

        # 2) Order-safe plane leveling & contrast normalization inside inner_mask
        i_norm = _level_and_normalize(aligned_gray.astype(np.float32), self.inner_mask, mu_norm=self.mu_norm)
        i_pad = _pad_exterior(i_norm, self.inner_mask)
        # Guard surface channels against interpolation background bleed at outer/hole borders
        surf_mask = self.inner_mask & (self.dt_cad >= max(5.5, 2.5 * est_scale))

        # 3) Scratch channel on 3x3-range-clamped residual so static CAD edges & sub-px alignment shifts cancel
        mu_min3 = cv2.erode(self.mu_pad, _K3)
        mu_max3 = cv2.dilate(self.mu_pad, _K3)
        res_pad = np.where(
            i_pad > mu_max3,
            i_pad - mu_max3,
            np.where(i_pad < mu_min3, i_pad - mu_min3, 0.0),
        ).astype(np.float32)
        open5_res = cv2.morphologyEx(res_pad, cv2.MORPH_OPEN, _K5)
        open9_res = cv2.morphologyEx(res_pad, cv2.MORPH_OPEN, _K9)
        wth5_res = np.maximum(0.0, (res_pad - open5_res) - 0.05 * np.maximum(open5_res, 0.0) - self.edge_res_tol)
        wth9_res = np.maximum(0.0, (res_pad - open9_res) - 0.12 * np.maximum(open9_res, 0.0) - self.edge_res_tol)
        bth5_res = np.maximum(0.0, (cv2.morphologyEx(res_pad, cv2.MORPH_CLOSE, _K5) - res_pad) - self.edge_res_tol)
        bth9_res = np.maximum(0.0, (cv2.morphologyEx(res_pad, cv2.MORPH_CLOSE, _K9) - res_pad) - self.edge_res_tol)
        scratch_raw = np.maximum(np.maximum(wth5_res, bth5_res), np.maximum(wth9_res, bth9_res))
        scratch_map = np.where(surf_mask, scratch_raw / 18.0, 0.0)

        # 4) Dent channel (3x3 local-min absorbed depression + glare-clamped k=25 black-hat excess)
        mu_local_min = cv2.erode(self.mu_pad, _K3)
        neg_dep = np.maximum(0.0, mu_local_min - i_norm)
        i_clamp = np.minimum(i_pad, self.mu_norm + 20.0)
        bth25_ex = np.maximum(0.0, (cv2.morphologyEx(i_clamp, cv2.MORPH_CLOSE, _K25) - i_clamp) - self.base_bth25)
        dent_comb = np.sqrt(neg_dep * np.maximum(bth25_ex, 0.35 * neg_dep))
        dent_map = np.where(surf_mask & (neg_dep > 6.0) & (aligned_gray < 250), dent_comb / (2.2 * self.sigma_norm), 0.0)

        # 5) Internal structural misalignment (smoothed strong CAD edges losing support outside actual bright glare)
        grad_test = _sobel_mag(cv2.GaussianBlur(i_pad, (5, 5), 1.0))
        grad_local_max = cv2.dilate(grad_test, _K5)
        glare_mask = cv2.dilate(
            ((aligned_gray >= 245) | ((i_norm > _REF_MED + 25.0) & ((i_norm - self.mu_norm) > 16.0))).astype(np.uint8),
            _K9,
        ) > 0
        inner_grads = self.base_grad_mean[self.inner_mask]
        strong_thresh = max(30.0, float(np.percentile(inner_grads, 85.0)))
        strong_cad = self.inner_mask & (self.base_grad_mean > strong_thresh)
        grad_loss = np.where(
            strong_cad & (~glare_mask),
            np.maximum(0.0, self.base_grad_mean - grad_local_max) / np.maximum(0.80 * self.base_grad_mean, 30.0),
            0.0,
        )
        grad_loss_dil = cv2.dilate(grad_loss, _K5)

        defects: list[dict] = []
        thr = self.threshold

        # --- Misalignment components (XOR + internal structural edge loss) ---
        xor_bin = (xor_open > 0).astype(np.uint8)
        n_x, x_lbl, x_stats, _ = cv2.connectedComponentsWithStats(xor_bin)
        for i in range(1, n_x):
            area_px = int(x_stats[i, cv2.CC_STAT_AREA])
            if area_px < 25:
                continue
            comp = x_lbl == i
            exc = float(np.max(self.dt_cad[comp]))
            score = max(area_px / 60.0, exc / 3.0)
            if score >= thr:
                x, y, w, h, _ = [int(v) for v in x_stats[i]]
                defects.append(self._make_defect("misalignment", score, x, y, w, h, area_px))

        int_bin = cv2.morphologyEx((grad_loss_dil >= thr).astype(np.uint8), cv2.MORPH_CLOSE, _K9)
        n_g, g_lbl, g_stats, _ = cv2.connectedComponentsWithStats(int_bin)
        int_misalign_mask = np.zeros_like(int_bin, dtype=bool)
        for i in range(1, n_g):
            area_px = int(g_stats[i, cv2.CC_STAT_AREA])
            if area_px < 100:
                continue
            comp = g_lbl == i
            raw_edge_px = int(np.sum((grad_loss >= thr) & comp))
            if raw_edge_px < 25:
                continue
            score = float(np.percentile(grad_loss[comp & (grad_loss > 0)], 90.0)) if raw_edge_px > 0 else 0.0
            if score >= thr:
                int_misalign_mask |= comp
                x, y, w, h, _ = [int(v) for v in g_stats[i]]
                defects.append(self._make_defect("misalignment", score, x, y, w, h, area_px))

        # --- Scratch components (excluding internal misalignment regions) ---
        scr_bin = ((scratch_map >= thr) & (~int_misalign_mask)).astype(np.uint8)
        scr_conn = cv2.morphologyEx(scr_bin, cv2.MORPH_CLOSE, _K3)
        n_s, s_lbl, s_stats, _ = cv2.connectedComponentsWithStats(scr_conn)
        claimed_scratch = np.zeros_like(scr_bin, dtype=bool)
        for i in range(1, n_s):
            comp = s_lbl == i
            raw_px = int(np.sum(scr_bin & comp))
            if raw_px < 25:
                continue
            score = float(np.max(scratch_map[comp]))
            if score >= thr:
                claimed_scratch |= cv2.dilate(comp.astype(np.uint8), _K5) > 0
                x, y, w, h, _ = [int(v) for v in s_stats[i]]
                defects.append(self._make_defect("scratch", score, x, y, w, h, raw_px))

        # --- Dent components (excluding pixels claimed as scratch or misalignment) ---
        dnt_bin = ((dent_map >= thr) & (~claimed_scratch) & (~int_misalign_mask)).astype(np.uint8)
        n_d, d_lbl, d_stats, _ = cv2.connectedComponentsWithStats(dnt_bin)
        for i in range(1, n_d):
            area_px = int(d_stats[i, cv2.CC_STAT_AREA])
            x, y, w, h, _ = [int(v) for v in d_stats[i]]
            if area_px < 45 or min(w, h) < 6:
                continue
            comp = d_lbl == i
            score = float(np.max(dent_map[comp]))
            if score >= thr:
                defects.append(self._make_defect("dent", score, x, y, w, h, area_px))

        defects.sort(key=lambda d: d["score"], reverse=True)
        sub_max = max(
            float(np.max(scratch_map)),
            float(np.max(dent_map)),
            float(np.max(grad_loss)),
            0.0,
        )
        anomaly_score = round(defects[0]["score"], 3) if defects else round(min(sub_max, thr * 0.99), 3)
        status = "FAIL" if defects else "PASS"

        overlay_path_str = None
        if save_overlay is not None:
            out_p = Path(save_overlay)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            heat = np.maximum.reduce([scratch_map, dent_map, grad_loss_dil, xor_bin.astype(np.float32) * 1.5])
            overlay = self._render_overlay(aligned_bgr, heat, defects, status, anomaly_score)
            cv2.imwrite(str(out_p), overlay)
            overlay_path_str = str(save_overlay)

        return {
            "status": status,
            "view": self.view,
            "anomaly_score": float(anomaly_score),
            "threshold": float(thr),
            "num_normals_used": int(self.num_normals_used),
            "alignment": {
                "dx_px": round(dx_px, 3),
                "dy_px": round(dy_px, 3),
                "angle_deg": round(angle_deg, 3),
                "iou": round(iou, 4),
            },
            "defects": defects,
            "overlay_path": overlay_path_str,
        }

    def _make_defect(self, dtype: str, score: float, x: int, y: int, w: int, h: int, area_px: int) -> dict:
        s = self.px_per_mm
        cx_mm = (x + 0.5 * w) / s
        cy_mm = (y + 0.5 * h) / s
        return {
            "type": dtype,
            "score": round(float(score), 3),
            "bbox_px": [x, y, w, h],
            "bbox_mm": [round(x / s, 3), round(y / s, 3), round(w / s, 3), round(h / s, 3)],
            "center_mm": [round(cx_mm, 3), round(cy_mm, 3)],
            "area_mm2": round(area_px / (s * s), 3),
        }

    def _render_overlay(
        self,
        aligned_bgr: np.ndarray,
        heat_map: np.ndarray,
        defects: list[dict],
        status: str,
        anomaly_score: float,
    ) -> np.ndarray:
        vis = aligned_bgr.copy()
        heat_u8 = np.clip((heat_map / max(self.threshold * 2.5, 1e-3)) * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        tint_mask = (self.cad_mask > 0) & (heat_u8 > 25)
        vis[tint_mask] = cv2.addWeighted(vis, 0.55, heat_bgr, 0.45, 0)[tint_mask]

        contours, _ = cv2.findContours(self.cad_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 220, 120), 1)

        # Draw at most top 15 distinct (non-heavily-overlapping) defect boxes with numbered labels
        drawn_boxes: list[tuple[int, int, int, int]] = []
        shown = 0
        for d in defects:
            x, y, w, h = d["bbox_px"]
            # Skip tiny sub-boxes that are >60% inside an already-drawn higher-score box
            area_d = max(1, w * h)
            overlaps = False
            for dx0, dy0, dw0, dh0 in drawn_boxes:
                ix0, iy0 = max(x, dx0), max(y, dy0)
                ix1, iy1 = min(x + w, dx0 + dw0), min(y + h, dy0 + dh0)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    if inter / area_d > 0.60:
                        overlaps = True
                        break
            if overlaps:
                continue

            shown += 1
            drawn_boxes.append((x, y, w, h))
            color = _DEFECT_COLORS.get(d["type"], (0, 255, 255))
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            label = f"#{shown} {d['type']} {d['score']:.2f}"
            ly = max(18, y - 6)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x, ly - th - 4), (x + tw + 6, ly + 3), (20, 20, 20), -1)
            cv2.putText(vis, label, (x + 3, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if shown >= 15:
                break

        banner_color = (0, 180, 60) if status == "PASS" else (0, 0, 220)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (20, 22, 26), -1)
        banner = f"{status} | score={anomaly_score:.2f} | thr={self.threshold:.2f} | defects={len(defects)}"
        cv2.putText(vis, banner, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2, cv2.LINE_AA)
        return vis


def _resolve_normal_images(normals: Sequence[np.ndarray | str | Path] | str | Path) -> list[np.ndarray]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if isinstance(normals, (str, Path)):
        p = Path(normals)
        if p.is_dir():
            paths = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)
            return [_load_image(f) for f in paths]
        return [_load_image(p)]
    items = list(normals)
    if len(items) == 1 and isinstance(items[0], (str, Path)) and Path(items[0]).is_dir():
        p = Path(items[0])
        paths = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)
        return [_load_image(f) for f in paths]
    return [_load_image(item) for item in items]


def inspect_surface(
    test_image: np.ndarray | str | Path,
    normal_images: Sequence[np.ndarray | str | Path] | str | Path,
    cad_dir: str | Path = "output/sample_views",
    view: str = "top (+Z)",
    threshold: float = 1.0,
    out_overlay: str | Path | None = None,
) -> dict:
    """High-level Track B surface defect inspection against canonical CAD assets."""
    cad_path = Path(cad_dir)
    spec_path = cad_path / "spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"CAD spec.json not found: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if view not in spec.get("views", {}):
        raise ValueError(f"Unknown view '{view}' in {spec_path}")

    view_spec = spec["views"][view]
    px_per_mm = float(view_spec["px_per_mm"])
    safe_name = view.split()[0]
    cad_mask = _load_image(cad_path / f"{safe_name}_mask.png")
    shaded_path = cad_path / f"{safe_name}_shaded.png"
    cad_shaded = _load_image(shaded_path) if shaded_path.exists() else None

    normals_list = _resolve_normal_images(normal_images)
    test_arr = _load_image(test_image)

    detector = DefectDetector(px_per_mm=px_per_mm, threshold=threshold, view=view)
    detector.fit(normals_list, cad_mask=cad_mask, cad_shaded=cad_shaded, align=True)
    return detector.predict(test_arr, align=True, save_overlay=out_overlay)


def main() -> int:
    parser = argparse.ArgumentParser(description="MetalOS Track B: CAD-aligned few-shot surface defect detector.")
    parser.add_argument("--image", required=True, type=Path, help="Path to test part image")
    parser.add_argument("--normals", required=True, nargs="+", type=Path, help="Directory or 1..10 normal image paths")
    parser.add_argument("--cad-dir", type=Path, default=Path("output/sample_views"), help="Canonical CAD views directory")
    parser.add_argument("--view", type=str, default="top (+Z)", help="Canonical CAD view name")
    parser.add_argument("--threshold", type=float, default=1.0, help="Defect score threshold (default: 1.0)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--out-overlay", type=Path, default=None, help="Optional path to write localization overlay PNG")
    args = parser.parse_args()

    try:
        res = inspect_surface(
            test_image=args.image,
            normal_images=args.normals,
            cad_dir=args.cad_dir,
            view=args.view,
            threshold=args.threshold,
            out_overlay=args.out_overlay,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
