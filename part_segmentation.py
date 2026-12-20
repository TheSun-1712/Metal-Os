"""
part_segmentation.py — Background Removal & Grayscale Part Isolation

Extracts the dominant interior part from real-world / shop-floor photos
(removing cluttered backgrounds such as desks, carpets, walls, or paper edges),
converts to grayscale, masks out the background to a uniform level while
preserving interior through-holes, and crops tightly around the part.
"""

from __future__ import annotations

import io
import cv2
import numpy as np
from PIL import Image, ImageOps


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode image bytes into a BGR uint8 array, respecting EXIF orientation."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode == "L":
                return cv2.cvtColor(np.asarray(im), cv2.COLOR_GRAY2BGR)
            rgb = np.asarray(im.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode uploaded image bytes.")
        return img


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA/grayscale image to 2D uint8 grayscale."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_specular_glare(
    gray_crop: np.ndarray,
    fg_mask: np.ndarray,
) -> np.ndarray:
    """
    Dedicated multi-stage specular glare removal pipeline for isolated part images.

    1. Estimates the part's diffuse body intensity (p25, p50, p75, IQR) inside fg_mask.
    2. Detects both global specular highlights and local morphological top-hat glare
       spikes (including their soft bright halos).
    3. Inpaints detected glare regions from surrounding diffuse metal shading and
       soft-clamps any residual bright outliers to the local diffuse surface.
    """
    fg_bin = fg_mask > 0
    part_vals = gray_crop[fg_bin]
    if len(part_vals) < 100:
        return gray_crop.copy()

    p25, p50, p75 = np.percentile(part_vals, [25.0, 50.0, 75.0])
    # Only apply aggressive glare removal on dark/medium metallic or coated parts
    if p50 >= 165.0 or p75 >= 170.0:
        return gray_crop.copy()

    iqr = max(float(p75 - p25), 8.0)
    diffuse_cap = min(140.0, float(p75) + 1.5 * iqr)

    proc = gray_crop.copy()
    # Pad exterior of fg_mask with diffuse median so morphological ops don't see 245 background
    padded = np.where(fg_bin, proc, np.uint8(round(float(p50))))

    # Stage 1: Global specular highlight mask
    global_glare = fg_bin & (proc.astype(np.float32) > diffuse_cap)

    # Stage 2: Local white top-hat glare spikes (catches glare on shaded/medium regions)
    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, k21)
    tophat = proc.astype(np.float32) - opened.astype(np.float32)
    local_glare = fg_bin & (tophat > max(20.0, 1.4 * iqr)) & (proc.astype(np.float32) > float(p50) + 15.0)

    # Combine and dilate slightly to capture soft glare halos
    glare_mask = (global_glare | local_glare).astype(np.uint8) * 255
    if np.any(glare_mask):
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        glare_mask = cv2.dilate(glare_mask, k7) & (fg_bin.astype(np.uint8) * 255)
        proc = cv2.inpaint(proc, glare_mask, 13, cv2.INPAINT_TELEA)

    # Stage 3: Soft-clamp any residual bright pixels inside fg_mask above diffuse_cap
    residual = fg_bin & (proc.astype(np.float32) > diffuse_cap)
    if np.any(residual):
        proc_f = proc.astype(np.float32)
        clamped = diffuse_cap + 0.12 * (proc_f - diffuse_cap)
        proc = np.where(residual, np.clip(clamped, 0, 255), proc_f).astype(np.uint8)

    return proc


def isolate_part_grayscale(
    image: np.ndarray,
    pad_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert an uploaded part photo to grayscale, remove background clutter,
    and return (clean_gray_crop, fg_mask).

    The returned image preserves pixel scale 1:1, keeps interior through-holes
    open, fills tiny specular glare pinholes, and sets background pixels to a
    uniform clean value so downstream Track A/B pipelines see only the part.
    """
    gray = to_grayscale(image)
    h, w = gray.shape

    # Downscale for fast, scale-invariant interior component localization
    scale = min(1.0, 640.0 / max(h, w))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    blur = cv2.GaussianBlur(small, (5, 5), 1.0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidates: list[tuple[int, int, int, int, int, float]] = []
    cx_img, cy_img = sw * 0.5, sh * 0.5
    img_area = float(sw * sh)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # Evaluate both polarities (dark part on light surface, or bright part on dark surface)
    for polarity_mask in (blur < otsu_t, blur > otsu_t):
        m = cv2.morphologyEx(polarity_mask.astype(np.uint8), cv2.MORPH_CLOSE, k3)
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
        for lbl in range(1, n_lbl):
            x, y, bw, bh, area = stats[lbl]
            # Exclude background regions that touch the outer image border
            if x <= 2 or y <= 2 or (x + bw) >= (sw - 2) or (y + bh) >= (sh - 2):
                continue
            area_frac = float(area) / img_area
            if area_frac < 0.005 or area_frac > 0.85:
                continue

            cx, cy = centroids[lbl]
            dist_norm = float(np.hypot((cx - cx_img) / sw, (cy - cy_img) / sh))
            center_weight = max(0.1, 1.0 - 1.5 * dist_norm)

            comp_mask = (labels == lbl).astype(np.uint8)
            ring = cv2.dilate(comp_mask, k9) - comp_mask
            if int(np.sum(ring > 0)) < 10:
                continue
            fg_med = float(np.median(blur[comp_mask > 0]))
            bg_med_local = float(np.median(blur[ring > 0]))
            contrast = abs(fg_med - bg_med_local)

            score = area_frac * center_weight * (contrast / 255.0)
            candidates.append((int(x), int(y), int(bw), int(bh), int(area), score))

    # Filter out enclosing background sheets (e.g. a large white paper sheet that surrounds the part)
    filtered: list[tuple[int, int, int, int, int, float]] = []
    for i, (ax, ay, abw, abh, aarea, ascore) in enumerate(candidates):
        a_frac = aarea / img_area
        encloses_inner = a_frac > 0.25 and any(
            j != i
            and (barea / img_area) >= 0.02
            and aarea >= 2.5 * barea
            and bx > ax + 2
            and by > ay + 2
            and (bx + bbw) < (ax + abw - 2)
            and (by + bbh) < (ay + abh - 2)
            for j, (bx, by, bbw, bbh, barea, _) in enumerate(candidates)
        )
        if not encloses_inner:
            filtered.append((ax, ay, abw, abh, aarea, ascore))

    pool = filtered if filtered else candidates
    best_bbox_small: tuple[int, int, int, int] | None = None
    if pool:
        best = max(pool, key=lambda c: c[5])
        best_bbox_small = best[:4]

    if best_bbox_small is None:
        return gray, np.full_like(gray, 255, dtype=np.uint8)

    sx, sy, sbw, sbh = best_bbox_small
    x0 = int(np.floor(sx / scale))
    y0 = int(np.floor(sy / scale))
    x1 = int(np.ceil((sx + sbw) / scale))
    y1 = int(np.ceil((sy + sbh) / scale))
    pad_x = max(16, int(round((x1 - x0) * pad_ratio)))
    pad_y = max(16, int(round((y1 - y0) * pad_ratio)))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)

    crop = gray[y0:y1, x0:x1]
    ch, cw = crop.shape

    # Inside the tight crop, the outer border is the immediate local surface around the part
    cb = max(2, min(6, min(ch, cw) // 16))
    c_border = np.zeros((ch, cw), dtype=bool)
    c_border[:cb, :] = c_border[-cb:, :] = c_border[:, :cb] = c_border[:, -cb:] = True
    bvals = crop[c_border].astype(np.float32)
    c_bg_med = float(np.median(bvals))
    c_bg_mad = max(float(np.median(np.abs(bvals - c_bg_med))) * 1.4826, 2.0)

    # Use Lab color distance when BGR is available (makes colored matte backgrounds immune to white glare)
    if image.ndim == 3 and image.shape[2] >= 3:
        crop_bgr = image[y0:y1, x0:x1, :3]
        crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab_med = np.median(crop_lab[c_border], axis=0)
        diff_lab = np.linalg.norm(crop_lab - bg_lab_med[None, None, :], axis=2)
        diff_gray = np.abs(crop.astype(np.float32) - c_bg_med)
        diff = np.maximum(diff_gray, diff_lab * 0.85)
    else:
        diff = np.abs(crop.astype(np.float32) - c_bg_med)

    # Reclaim hot specular glare pixels brighter than the ambient background
    hot_glare = crop.astype(np.float32) > (c_bg_med + max(10.0, 3.0 * c_bg_mad))

    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
    high_t, _ = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_t = max(12.0, 5.0 * c_bg_mad)
    high_t = max(float(high_t), low_t + 5.0)

    low_m = ((diff > low_t) | hot_glare).astype(np.uint8)
    _, clbl = cv2.connectedComponents(low_m, connectivity=8)
    seeds = np.unique(clbl[diff > high_t])
    seeds = seeds[seeds > 0]
    fg_crop = (np.isin(clbl, seeds).astype(np.uint8)) * 255

    # Bridge thin edge-touching glare splits without closing real through-holes
    fg_crop = cv2.morphologyEx(fg_crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Keep only the largest foreground component
    n_fg, fg_lbl, fg_stats, _ = cv2.connectedComponentsWithStats((fg_crop > 0).astype(np.uint8), connectivity=8)
    if n_fg > 1:
        areas = fg_stats[1:, cv2.CC_STAT_AREA]
        keep_lbl = 1 + int(np.argmax(areas))
        fg_crop = ((fg_lbl == keep_lbl).astype(np.uint8)) * 255

    # Refine outer boundary using GrabCut on a fast downscaled BGR crop (when available)
    if image.ndim == 3 and image.shape[2] >= 3 and np.any(fg_crop > 0):
        gc_scale = min(1.0, 400.0 / max(ch, cw))
        gw, gh = max(32, int(round(cw * gc_scale))), max(32, int(round(ch * gc_scale)))
        gc_bgr = cv2.resize(image[y0:y1, x0:x1, :3], (gw, gh), interpolation=cv2.INTER_AREA)
        gc_fg = cv2.resize(fg_crop, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0

        gc_mask = np.full((gh, gw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[:2, :] = gc_mask[-2:, :] = gc_mask[:, :2] = gc_mask[:, -2:] = cv2.GC_BGD
        gc_mask[gc_fg] = cv2.GC_PR_FGD
        core = cv2.erode(gc_fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        if np.any(core):
            gc_mask[core] = cv2.GC_FGD

        if np.any(gc_mask == cv2.GC_BGD) and np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)):
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(gc_bgr, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
                gc_out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                gc_full = cv2.resize(gc_out, (cw, ch), interpolation=cv2.INTER_NEAREST)
                # Union GrabCut outer recovery with our hole-preserving mask, keeping interior holes from fg_crop
                fg_crop = np.where((gc_full > 0) & (fg_crop == 0) & (crop < c_bg_med - low_t), 255, fg_crop).astype(np.uint8)
            except cv2.error:
                pass

    # Fill glare holes inside fg_crop while preserving real through-holes
    fg_area = int(np.sum(fg_crop > 0))
    if fg_area > 0:
        min_hole_area = max(64, int(0.002 * fg_area))
        inv = (fg_crop == 0).astype(np.uint8)
        n_inv, inv_lbl, inv_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        for k in range(1, n_inv):
            hx, hy, hbw, hbh, harea = [int(v) for v in inv_stats[k]]
            # Skip exterior background touching crop border
            if hx <= 1 or hy <= 1 or (hx + hbw) >= (cw - 1) or (hy + hbh) >= (ch - 1):
                continue
            if harea < min_hole_area:
                fg_crop[inv_lbl == k] = 255
                continue
            # Classify larger interior holes: glare patches tend to be brighter than paper or irregular
            hole_mask = (inv_lbl == k).astype(np.uint8)
            hole_vals = crop[hole_mask > 0]
            p95_hole = float(np.percentile(hole_vals, 95.0)) if len(hole_vals) > 0 else 0.0
            cnts, _ = cv2.findContours(hole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            solidity = 1.0
            if cnts:
                hull_area = float(cv2.contourArea(cv2.convexHull(cnts[0])))
                solidity = float(harea) / max(hull_area, 1.0)
            if p95_hole > min(248.0, c_bg_med + 18.0) or solidity < 0.88:
                fg_crop[inv_lbl == k] = 255

    part_vals = crop[fg_crop > 0]
    part_med = float(np.median(part_vals)) if len(part_vals) > 0 else 128.0
    proc_crop = remove_specular_glare(crop, fg_crop)

    clean_bg_val = 245 if part_med < 180 else 15
    clean_crop = np.where(fg_crop > 0, proc_crop, np.uint8(clean_bg_val)).astype(np.uint8)
    return clean_crop, fg_crop
