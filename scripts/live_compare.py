"""Live Phone / Camera Golden-Reference Comparator.

Compares a live captured test image against a captured "Golden" (good) reference
photo of any physical part without requiring pre-trained .ckpt weights.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

_SAM2_CACHE: Dict[str, object] = {}
CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "weights" / "live_calibration.json"


def _get_sam2_model(weights_path: Optional[str] = None):
    """Lazy-load and cache Meta SAM 2.1 model (base or PEFT fine-tuned)."""
    default_path = Path(__file__).resolve().parent.parent / "weights" / "sam2.1_t.pt"
    resolved = str(Path(weights_path)) if weights_path else str(default_path)
    if resolved not in _SAM2_CACHE:
        from ultralytics import SAM

        _SAM2_CACHE[resolved] = SAM(resolved)
    return _SAM2_CACHE[resolved]


def load_calibration() -> Dict:
    """Load saved live calibration profile if present."""
    if CALIBRATION_PATH.exists():
        try:
            return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_calibration(data: Dict) -> Path:
    """Persist calibrated SAM / Traditional parameters to weights/live_calibration.json."""
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return CALIBRATION_PATH


def _align_to_reference(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Align test_bgr to ref_bgr using ORB + RANSAC homography when possible."""
    h, w = ref_bgr.shape[:2]
    test_resized = cv2.resize(test_bgr, (w, h), interpolation=cv2.INTER_AREA)

    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test_resized, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1500)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(test_gray, None)

    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return test_resized, False

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
    good = matches[: min(80, len(matches))]

    if len(good) < 12:
        return test_resized, False

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_test = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_test, pts_ref, cv2.RANSAC, 5.0)
    if H is None or mask is None or int(mask.sum()) < 10:
        return test_resized, False

    aligned = cv2.warpPerspective(
        test_resized, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return aligned, True


def inspect_against_golden(
    ref_image: Image.Image,
    test_image: Image.Image,
    threshold: float = 0.22,
    min_area: int = 120,
    align: bool = True,
) -> Dict:
    """Compare test_image against ref_image and return anomaly map, boxes, and verdict."""
    max_dim = 960
    ref_rgb = np.array(ref_image.convert("RGB"))
    h0, w0 = ref_rgb.shape[:2]
    if max(h0, w0) > max_dim:
        scale = max_dim / float(max(h0, w0))
        ref_rgb = cv2.resize(ref_rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)

    ref_bgr = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR)
    test_bgr = cv2.cvtColor(np.array(test_image.convert("RGB")), cv2.COLOR_RGB2BGR)

    aligned_ok = False
    if align:
        test_aligned_bgr, aligned_ok = _align_to_reference(ref_bgr, test_bgr)
    else:
        h, w = ref_bgr.shape[:2]
        test_aligned_bgr = cv2.resize(test_bgr, (w, h), interpolation=cv2.INTER_AREA)

    # Blur slightly to suppress camera sensor grain, then compare in CIE Lab space
    ref_blur = cv2.GaussianBlur(ref_bgr, (5, 5), 0)
    test_blur = cv2.GaussianBlur(test_aligned_bgr, (5, 5), 0)

    ref_lab = cv2.cvtColor(ref_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    test_lab = cv2.cvtColor(test_blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Weight chroma differences slightly higher than pure brightness to resist lighting shifts
    diff = np.abs(ref_lab - test_lab)
    diff_score_map = (0.35 * diff[:, :, 0] + 0.65 * (diff[:, :, 1] + diff[:, :, 2]) * 0.5) / 100.0
    diff_score_map = np.clip(diff_score_map, 0.0, 1.0)

    binary = (diff_score_map >= threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects: List[Dict] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            roi = diff_score_map[y : y + h, x : x + w]
            _, max_val, _, max_loc = cv2.minMaxLoc(roi)
            defects.append(
                {
                    "bbox": (x, y, w, h),
                    "peak": (x + max_loc[0], y + max_loc[1]),
                    "area_pixels": int(area),
                    "peak_intensity": float(max_val),
                }
            )

    defects.sort(key=lambda d: d["area_pixels"] * d["peak_intensity"], reverse=True)

    # Build heatmap and annotated overlay
    norm_u8 = np.clip(diff_score_map * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(test_aligned_bgr, 0.62, heatmap_bgr, 0.38, 0)

    annotated_bgr = test_aligned_bgr.copy()
    for idx, d in enumerate(defects[:10]):
        x, y, w, h = d["bbox"]
        color = (0, 0, 255) if idx == 0 else (0, 165, 255)
        cv2.rectangle(annotated_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated_bgr,
            f"#{idx + 1} ({d['area_pixels']}px)",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    total_pixels = diff_score_map.shape[0] * diff_score_map.shape[1]
    flagged_pixels = sum(d["area_pixels"] for d in defects)
    coverage_pct = 100.0 * flagged_pixels / max(1, total_pixels)
    max_score = float(diff_score_map.max())
    is_fail = len(defects) > 0

    return {
        "verdict": "FAIL" if is_fail else "PASS",
        "is_fail": is_fail,
        "aligned_ok": aligned_ok,
        "max_score": max_score,
        "defect_count": len(defects),
        "defects": defects,
        "coverage_pct": coverage_pct,
        "ref_rgb": cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB),
        "aligned_test_rgb": cv2.cvtColor(test_aligned_bgr, cv2.COLOR_BGR2RGB),
        "annotated_rgb": cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        "heatmap_rgb": cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB),
        "overlay_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
    }


def render_step_2d_template_metric(
    step_path: str,
    view: str = "Auto-Flat (Main Face)",
    rotation_deg: int = 0,
    img_size: int = 800,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Project a .stp CAD mesh onto an orthographic 2D silhouette mask, preview, and mm scale metadata."""
    from scripts.geometry_3d.step_loader import tessellate_step_to_mesh

    mesh = tessellate_step_to_mesh(step_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    if view.startswith("Auto-Flat") or view.startswith("Part "):
        # Align to the part's own principal axes (removes CATIA vehicle-coordinate skew)
        centered = verts - verts.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]  # PC1 (longest), PC2 (mid), PC3 (thinnest)
        basis = eigvecs[:, order]
        local = centered @ basis

        if view == "Part Side Profile":
            uv = np.column_stack([local[:, 2], -local[:, 0]])
        elif view == "Part End Profile":
            uv = np.column_stack([local[:, 1], -local[:, 2]])
        else:  # Auto-Flat (Main Face): PC2 horizontal, PC1 vertical
            uv = np.column_stack([local[:, 1], -local[:, 0]])
    else:
        view_axes = {
            "Top (+Z)": (0, 1, 1.0, 1.0),
            "Bottom (-Z)": (0, 1, -1.0, 1.0),
            "Front (+Y)": (0, 2, 1.0, 1.0),
            "Back (-Y)": (0, 2, -1.0, 1.0),
            "Right (+X)": (1, 2, 1.0, 1.0),
            "Left (-X)": (1, 2, -1.0, 1.0),
        }
        ax_u, ax_v, s_u, s_v = view_axes.get(view, (0, 1, 1.0, 1.0))
        uv = np.column_stack([verts[:, ax_u] * s_u, -verts[:, ax_v] * s_v])

    # Apply 90-degree increments if requested
    k = (rotation_deg // 90) % 4
    for _ in range(k):
        uv = np.column_stack([-uv[:, 1], uv[:, 0]])

    uv_min = uv.min(axis=0)
    uv_max = uv.max(axis=0)
    cad_w_mm = float(uv_max[0] - uv_min[0])
    cad_h_mm = float(uv_max[1] - uv_min[1])
    span = max(cad_w_mm, cad_h_mm, 1e-6)

    margin = int(img_size * 0.12)
    usable = img_size - 2 * margin
    scale = usable / span
    center_offset = (np.array([img_size, img_size]) - (uv_max - uv_min) * scale) * 0.5
    pts_2d = np.round((uv - uv_min) * scale + center_offset).astype(np.int32)

    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    polys = pts_2d[faces]
    cv2.fillPoly(mask, polys, 255)

    # Close mesh tessellation pinholes while preserving real macroscopic holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    inv = cv2.bitwise_not(mask)
    hole_cnts, _ = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for hc in hole_cnts:
        if cv2.contourArea(hc) < 180:
            cv2.drawContours(mask, [hc], -1, 255, thickness=cv2.FILLED)

    preview = np.full((img_size, img_size, 3), 18, dtype=np.uint8)
    preview[mask > 0] = (56, 189, 248)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (224, 242, 254), 2)
    meta = {
        "cad_width_mm": round(cad_w_mm, 2),
        "cad_height_mm": round(cad_h_mm, 2),
        "mm_per_px": float(1.0 / scale),
    }
    return preview, mask, meta


def render_step_2d_template(
    step_path: str,
    view: str = "Auto-Flat (Main Face)",
    rotation_deg: int = 0,
    img_size: int = 800,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning (preview, mask) without metadata."""
    preview, mask, _ = render_step_2d_template_metric(
        step_path, view=view, rotation_deg=rotation_deg, img_size=img_size
    )
    return preview, mask


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_a4_paper(bgr: np.ndarray, px_per_mm: float = 4.0) -> Tuple[np.ndarray, bool, float]:
    """Detect a white A4 sheet (210x297 mm) and perspective-warp to orthographic top-down view."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    )

    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < 0.20 * img_area:
            break
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            src = _order_quad_corners(approx.reshape(4, 2).astype(np.float32))
            w_top = float(np.linalg.norm(src[1] - src[0]))
            h_left = float(np.linalg.norm(src[3] - src[0]))
            if w_top > h_left:
                out_w_mm, out_h_mm = 297.0, 210.0
            else:
                out_w_mm, out_h_mm = 210.0, 297.0
            dst_w = int(round(out_w_mm * px_per_mm))
            dst_h = int(round(out_h_mm * px_per_mm))
            dst = np.array(
                [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(bgr, M, (dst_w, dst_h), flags=cv2.INTER_LINEAR)
            return warped, True, 1.0 / px_per_mm

    return bgr, False, 0.0


def _carve_interior_holes(binary: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Detect compact interior holes (circles/slots) inside a solid part mask, ignoring glare streaks."""
    part_area = float((binary > 0).sum())
    if part_area < 500:
        return binary

    inner = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    vals = gray[inner > 0]
    if len(vals) < 100:
        return binary

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    thresh = max(32.0, 6.0 * mad)
    hole_cand = (np.abs(gray.astype(np.float32) - med) > thresh).astype(np.uint8) * 255
    hole_cand = cv2.bitwise_and(hole_cand, inner)

    # Estimate surrounding background brightness so glossy metal glare isn't mistaken for a see-through hole
    ring = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    bg_ring = cv2.bitwise_and(ring, cv2.bitwise_not(binary))
    bg_vals = gray[bg_ring > 0]
    bg_med = float(np.median(bg_vals)) if len(bg_vals) > 50 else None

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hole_cand = cv2.morphologyEx(hole_cand, cv2.MORPH_OPEN, k_small)
    hole_cand = cv2.morphologyEx(hole_cand, cv2.MORPH_CLOSE, k_small)

    cnts, _ = cv2.findContours(hole_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = binary.copy()
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 60 or area > 0.08 * part_area:
            continue
        _, _, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 2.4:
            continue
        if bg_med is not None and abs(bg_med - med) > 40.0:
            c_mask = np.zeros_like(gray)
            cv2.drawContours(c_mask, [c], -1, 255, thickness=cv2.FILLED)
            c_mean = float(gray[c_mask > 0].mean())
            if abs(c_mean - bg_med) >= abs(c_mean - med):
                continue
        cv2.drawContours(out, [c], -1, 0, thickness=cv2.FILLED)
    return out


def _traditional_hybrid_segment(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Pure OpenCV segmentation combining dual-polarity Otsu, edge closure, and centrality."""
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    cx_img, cy_img = w / 2.0, h / 2.0

    # Smooth texture noise while preserving sharp part edges
    smooth = cv2.bilateralFilter(gray, 7, 50, 50)
    edges = cv2.Canny(smooth, 35, 110)
    edge_closed = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    candidates = []
    for th_flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        _, th = cv2.threshold(smooth, 0, 255, th_flag + cv2.THRESH_OTSU)
        # Bridge edge breaks (e.g., glossy ridge highlights) along the part perimeter
        fused = cv2.bitwise_or(th, edge_closed)
        fused = cv2.morphologyEx(
            fused, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        fused = cv2.morphologyEx(
            fused, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        cnts, _ = cv2.findContours(fused, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if not (0.01 * img_area < area < 0.45 * img_area):
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            touches_edge = (x <= 4 or y <= 4 or (x + bw) >= (w - 4) or (y + bh) >= (h - 4))
            dist_center = ((x + bw / 2.0 - cx_img) ** 2 + (y + bh / 2.0 - cy_img) ** 2) ** 0.5
            score = area / (1.0 + 2.0 * dist_center / max(w, h))
            candidates.append((touches_edge, score, c))

    inner = [item for item in candidates if not item[0]]
    pool = inner if inner else candidates
    out = np.zeros((h, w), dtype=np.uint8)
    if not pool:
        return out

    _, _, best_c = max(pool, key=lambda item: item[1])
    cv2.drawContours(out, [best_c], -1, 255, thickness=cv2.FILLED)
    # Trim the 2px dilation margin added by edge_closed
    out = cv2.erode(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return out


def _extract_part_mask(
    bgr: np.ndarray,
    polarity: str = "Meta SAM 2.1 (AI Segment Anything)",
    manual_thresh: int = 55,
    outer_only: bool = False,
    sam_prompt_mode: str = "Moving Line (Auto Box + Center)",
    sam_pos_points: Optional[List[Tuple[float, float]]] = None,
    sam_neg_points: Optional[List[Tuple[float, float]]] = None,
    sam_min_conf: float = 0.50,
    sam_mask_idx: str = "Auto (Whole Part)",
    sam_weights_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment the primary physical part silhouette from the background."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if polarity == "Meta SAM 2.1 (AI Segment Anything)":
        model = _get_sam2_model(sam_weights_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_area = float(h * w)

        if sam_prompt_mode == "Fixed Fixture (Point Prompts)":
            pos_norm = sam_pos_points or [(0.50, 0.50)]
            neg_norm = sam_neg_points or [(0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)]
            pts = [[int(nx * w), int(ny * h)] for nx, ny in pos_norm] + [
                [int(nx * w), int(ny * h)] for nx, ny in neg_norm
            ]
            lbls = [1] * len(pos_norm) + [0] * len(neg_norm)
            res = model(rgb, points=pts, labels=lbls, verbose=False)
        else:
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            cx_img, cy_img = w / 2.0, h / 2.0
            inner_candidates = []
            edge_candidates = []
            for th_flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
                _, rough = cv2.threshold(blur, 0, 255, th_flag + cv2.THRESH_OTSU)
                cnts_r, _ = cv2.findContours(rough, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts_r:
                    area = cv2.contourArea(c)
                    if not (0.01 * img_area < area < 0.45 * img_area):
                        continue
                    x, y, bw, bh = cv2.boundingRect(c)
                    touches_edge = (x <= 4 or y <= 4 or (x + bw) >= (w - 4) or (y + bh) >= (h - 4))
                    dist_center = ((x + bw / 2.0 - cx_img) ** 2 + (y + bh / 2.0 - cy_img) ** 2) ** 0.5
                    score = area / (1.0 + 2.0 * dist_center / max(w, h))
                    item = (score, c, x, y, bw, bh)
                    if touches_edge:
                        edge_candidates.append(item)
                    else:
                        inner_candidates.append(item)

            candidates = inner_candidates if inner_candidates else edge_candidates
            if candidates:
                _, best_c, x, y, bw, bh = max(candidates, key=lambda item: item[0])
                pad = 15
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
                box = [x0, y0, x1, y1]
                M = cv2.moments(best_c)
                if M["m00"] > 0:
                    px, py = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                else:
                    px, py = x + bw // 2, y + bh // 2
                neg_pts = [
                    [max(2, x0 - 8), max(2, y0 - 8)],
                    [min(w - 3, x1 + 8), max(2, y0 - 8)],
                    [max(2, x0 - 8), min(h - 3, y1 + 8)],
                    [min(w - 3, x1 + 8), min(h - 3, y1 + 8)],
                ]
                res = model(
                    rgb,
                    bboxes=[box],
                    points=[[px, py]] + neg_pts,
                    labels=[1, 0, 0, 0, 0],
                    verbose=False,
                )
            else:
                box = [int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)]
                res = model(rgb, bboxes=[box], verbose=False)

        if res and res[0].masks is not None and len(res[0].masks.data) > 0:
            masks = res[0].masks.data.cpu().numpy()
            confs = (
                res[0].boxes.conf.cpu().numpy()
                if res[0].boxes is not None and res[0].boxes.conf is not None
                else np.ones(len(masks), dtype=np.float32)
            )
            # Filter by confidence & part-hierarchy area (1%..60% of frame)
            indexed = list(enumerate(masks))
            if sam_mask_idx.startswith("Mask "):
                req_idx = int(sam_mask_idx.split()[-1])
                chosen = masks[req_idx] if req_idx < len(masks) else masks[0]
            else:
                confident = [
                    (i, m) for i, m in indexed
                    if float(confs[i]) >= sam_min_conf and (0.01 * img_area < m.sum() < 0.60 * img_area)
                ]
                if not confident:
                    confident = [(i, m) for i, m in indexed if m.sum() < 0.60 * img_area]
                pool = confident if confident else indexed
                _, chosen = max(pool, key=lambda item: float(item[1].sum()))
            binary = (chosen > 0.5).astype(np.uint8) * 255
            if binary.shape[:2] != (h, w):
                binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            binary = np.zeros((h, w), dtype=np.uint8)
    elif polarity == "Traditional Hybrid (Edge + Contrast + Hole)":
        binary = _traditional_hybrid_segment(bgr, gray)
    elif polarity == "Smart Foreground (GrabCut)":
        max_side = 420
        scale = min(1.0, max_side / float(max(h, w)))
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        mask_gc = np.zeros((sh, sw), dtype=np.uint8)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        margin_x = max(4, int(sw * 0.08))
        margin_y = max(4, int(sh * 0.08))
        rect = (margin_x, margin_y, sw - 2 * margin_x, sh - 2 * margin_y)
        cv2.grabCut(small, mask_gc, rect, bg_model, fg_model, 4, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where(
            (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
        binary = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        if polarity == "Manual Threshold (Dark Part)":
            _, binary = cv2.threshold(blur, manual_thresh, 255, cv2.THRESH_BINARY_INV)
        elif polarity == "Manual Threshold (Light Part)":
            _, binary = cv2.threshold(blur, manual_thresh, 255, cv2.THRESH_BINARY)
        elif polarity == "Dark part on light background":
            _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        elif polarity == "Light part on dark background":
            _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            border = np.concatenate([blur[0, :], blur[-1, :], blur[:, 0], blur[:, -1]])
            bg_mean = float(border.mean())
            _, th_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            _, th_pos = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary = th_inv if bg_mean > 127 else th_pos

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(binary)
    img_area = float(h * w)
    if contours and hierarchy is not None:
        hier = hierarchy[0]
        outer_indices = [
            i for i, c in enumerate(contours)
            if hier[i][3] == -1 and cv2.contourArea(c) < 0.75 * img_area
        ]
        if not outer_indices:
            outer_indices = [i for i in range(len(contours)) if hier[i][3] == -1]
        if outer_indices:
            best_idx = max(outer_indices, key=lambda i: cv2.contourArea(contours[i]))
            cv2.drawContours(clean, contours, best_idx, 255, thickness=cv2.FILLED)
            if not outer_only:
                # Carve out real interior holes belonging to this part
                child = hier[best_idx][2]
                while child != -1:
                    if cv2.contourArea(contours[child]) >= 40:
                        cv2.drawContours(clean, contours, child, 0, thickness=cv2.FILLED)
                    child = hier[child][0]
                if polarity in (
                    "Meta SAM 2.1 (AI Segment Anything)",
                    "Traditional Hybrid (Edge + Contrast + Hole)",
                ):
                    clean = _carve_interior_holes(clean, gray)
    return clean, gray


def _principal_angle_deg(mask: np.ndarray) -> float:
    """Return the dominant orientation angle (degrees) of foreground pixels."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return 0.0
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    return float(np.degrees(np.arctan2(principal[1], principal[0])))


def _rotate_image_bound(img: np.ndarray, angle_deg: float, is_mask: bool) -> np.ndarray:
    """Rotate image or mask around center without clipping corners."""
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(round(h * sin + w * cos))
    nh = int(round(h * cos + w * sin))
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    border_val = 0 if is_mask else (18, 18, 18)
    return cv2.warpAffine(img, M, (nw, nh), flags=interp, borderValue=border_val)


def _fit_mask_to_reference(
    test_mask: np.ndarray, test_bgr: np.ndarray, ref_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate, scale, and 0/180-deg match test_mask to ref_mask."""
    ys_r, xs_r = np.where(ref_mask > 0)
    ys_t, xs_t = np.where(test_mask > 0)
    h_r, w_r = ref_mask.shape[:2]

    if len(xs_r) == 0 or len(xs_t) == 0:
        return cv2.resize(test_mask, (w_r, h_r)), cv2.resize(test_bgr, (w_r, h_r))

    # Align principal axis of test silhouette to CAD reference silhouette
    ang_ref = _principal_angle_deg(ref_mask)
    ang_test = _principal_angle_deg(test_mask)
    delta_deg = ang_test - ang_ref

    rot_mask = _rotate_image_bound(test_mask, delta_deg, is_mask=True)
    rot_bgr = _rotate_image_bound(test_bgr, delta_deg, is_mask=False)

    ys_t, xs_t = np.where(rot_mask > 0)
    if len(xs_t) == 0:
        return cv2.resize(test_mask, (w_r, h_r)), cv2.resize(test_bgr, (w_r, h_r))

    rx0, rx1 = int(xs_r.min()), int(xs_r.max())
    ry0, ry1 = int(ys_r.min()), int(ys_r.max())
    rw, rh = max(1, rx1 - rx0 + 1), max(1, ry1 - ry0 + 1)

    tx0, tx1 = int(xs_t.min()), int(xs_t.max())
    ty0, ty1 = int(ys_t.min()), int(ys_t.max())
    crop_mask = rot_mask[ty0 : ty1 + 1, tx0 : tx1 + 1]
    crop_bgr = rot_bgr[ty0 : ty1 + 1, tx0 : tx1 + 1]

    # Fit test crop into reference bounding box preserving aspect ratio
    scale = min(rw / float(crop_mask.shape[1]), rh / float(crop_mask.shape[0]))
    nw = max(1, int(round(crop_mask.shape[1] * scale)))
    nh = max(1, int(round(crop_mask.shape[0] * scale)))

    m0 = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    b0 = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    ox = rx0 + (rw - nw) // 2
    oy = ry0 + (rh - nh) // 2

    def _place(m_src: np.ndarray, b_src: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        canvas_m = np.zeros((h_r, w_r), dtype=np.uint8)
        canvas_b = np.full((h_r, w_r, 3), 18, dtype=np.uint8)
        canvas_m[oy : oy + nh, ox : ox + nw] = m_src
        canvas_b[oy : oy + nh, ox : ox + nw] = b_src
        inter = np.logical_and(canvas_m > 0, ref_mask > 0).sum()
        union = np.logical_or(canvas_m > 0, ref_mask > 0).sum()
        iou = float(inter) / max(1, int(union))
        return canvas_m, canvas_b, iou

    m_a, b_a, iou_a = _place(m0, b0)
    m_b, b_b, iou_b = _place(cv2.rotate(m0, cv2.ROTATE_180), cv2.rotate(b0, cv2.ROTATE_180))
    m_c, b_c, iou_c = _place(cv2.flip(m0, 1), cv2.flip(b0, 1))
    m_d, b_d, iou_d = _place(
        cv2.rotate(cv2.flip(m0, 1), cv2.ROTATE_180),
        cv2.rotate(cv2.flip(b0, 1), cv2.ROTATE_180),
    )
    best_m, best_b, best_iou = max(
        [(m_a, b_a, iou_a), (m_b, b_b, iou_b), (m_c, b_c, iou_c), (m_d, b_d, iou_d)],
        key=lambda item: item[2],
    )

    # Fine-tune rotation (+/- 8 deg in 2-deg steps) on a fast 200px grid
    small_ref = cv2.resize(ref_mask, (200, 200), interpolation=cv2.INTER_NEAREST) > 0
    best_fine_deg = 0.0
    for d_deg in (-8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0):
        cand_m = _rotate_image_bound(best_m, d_deg, is_mask=True)
        ys_c, xs_c = np.where(cand_m > 0)
        if len(xs_c) == 0:
            continue
        crop_c = cand_m[int(ys_c.min()) : int(ys_c.max()) + 1, int(xs_c.min()) : int(xs_c.max()) + 1]
        sc = min(rw / float(crop_c.shape[1]), rh / float(crop_c.shape[0]))
        nw_c = max(1, int(round(crop_c.shape[1] * sc)))
        nh_c = max(1, int(round(crop_c.shape[0] * sc)))
        ox_c = rx0 + (rw - nw_c) // 2
        oy_c = ry0 + (rh - nh_c) // 2
        canvas = np.zeros((h_r, w_r), dtype=np.uint8)
        canvas[oy_c : oy_c + nh_c, ox_c : ox_c + nw_c] = cv2.resize(
            crop_c, (nw_c, nh_c), interpolation=cv2.INTER_NEAREST
        )
        small_cand = cv2.resize(canvas, (200, 200), interpolation=cv2.INTER_NEAREST) > 0
        inter = np.logical_and(small_cand, small_ref).sum()
        union = np.logical_or(small_cand, small_ref).sum()
        iou_f = float(inter) / max(1, int(union))
        if iou_f > best_iou:
            best_iou = iou_f
            best_fine_deg = d_deg

    if best_fine_deg != 0.0:
        cand_m = _rotate_image_bound(best_m, best_fine_deg, is_mask=True)
        cand_b = _rotate_image_bound(best_b, best_fine_deg, is_mask=False)
        ys_c, xs_c = np.where(cand_m > 0)
        if len(xs_c) > 0:
            y0, y1 = int(ys_c.min()), int(ys_c.max()) + 1
            x0, x1 = int(xs_c.min()), int(xs_c.max()) + 1
            crop_c = cand_m[y0:y1, x0:x1]
            crop_bc = cand_b[y0:y1, x0:x1]
            sc = min(rw / float(crop_c.shape[1]), rh / float(crop_c.shape[0]))
            nw_c = max(1, int(round(crop_c.shape[1] * sc)))
            nh_c = max(1, int(round(crop_c.shape[0] * sc)))
            ox_c = rx0 + (rw - nw_c) // 2
            oy_c = ry0 + (rh - nh_c) // 2
            best_m = np.zeros((h_r, w_r), dtype=np.uint8)
            best_b = np.full((h_r, w_r, 3), 18, dtype=np.uint8)
            best_m[oy_c : oy_c + nh_c, ox_c : ox_c + nw_c] = cv2.resize(
                crop_c, (nw_c, nh_c), interpolation=cv2.INTER_NEAREST
            )
            best_b[oy_c : oy_c + nh_c, ox_c : ox_c + nw_c] = cv2.resize(
                crop_bc, (nw_c, nh_c), interpolation=cv2.INTER_AREA
            )

    # Fine Affine ECC refinement (2x downscaled for fast convergence over larger shifts/tilt)
    try:
        half_w, half_h = max(1, w_r // 2), max(1, h_r // 2)
        ref_s = cv2.resize(ref_mask, (half_w, half_h), interpolation=cv2.INTER_NEAREST)
        cand_s = cv2.resize(best_m, (half_w, half_h), interpolation=cv2.INTER_NEAREST)
        ref_f = cv2.GaussianBlur(ref_s, (21, 21), 0).astype(np.float32) / 255.0
        cand_f = cv2.GaussianBlur(cand_s, (21, 21), 0).astype(np.float32) / 255.0
        warp_s = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-4)
        _, warp_s = cv2.findTransformECC(ref_f, cand_f, warp_s, cv2.MOTION_AFFINE, criteria)
        det = float(np.linalg.det(warp_s[:, :2]))
        if 0.80 <= det <= 1.25:
            warp = warp_s.copy()
            warp[:, 2] *= 2.0
            ecc_m = cv2.warpAffine(
                best_m,
                warp,
                (w_r, h_r),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderValue=0,
            )
            ecc_b = cv2.warpAffine(
                best_b,
                warp,
                (w_r, h_r),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderValue=(18, 18, 18),
            )
            inter_e = np.logical_and(ecc_m > 0, ref_mask > 0).sum()
            union_e = np.logical_or(ecc_m > 0, ref_mask > 0).sum()
            iou_e = float(inter_e) / max(1, int(union_e))
            inter_b = np.logical_and(best_m > 0, ref_mask > 0).sum()
            union_b = np.logical_or(best_m > 0, ref_mask > 0).sum()
            iou_b = float(inter_b) / max(1, int(union_b))
            if iou_e > iou_b:
                best_m, best_b = ecc_m, ecc_b
    except cv2.error:
        pass

    return best_m, best_b


def _compute_2d_metric_stats(
    ref_mask: np.ndarray,
    raw_mask: np.ndarray,
    aligned_mask: np.ndarray,
    cad_meta: Optional[Dict],
    a4_mm_per_px: float,
) -> Dict:
    """Compute real-world millimeter dimensions and contour deviation metrics."""
    cad_mm_per_px = float(cad_meta.get("mm_per_px", 0.0)) if cad_meta else 0.0

    # Edge-to-edge distance in CAD pixel space -> mm
    ref_edges = cv2.Canny(ref_mask, 50, 150)
    test_edges = cv2.Canny(aligned_mask, 50, 150)
    inv_ref_edges = np.where(ref_edges > 0, 0, 255).astype(np.uint8)
    dist_map = cv2.distanceTransform(inv_ref_edges, cv2.DIST_L2, 3)
    edge_dists_px = dist_map[test_edges > 0]
    if len(edge_dists_px) > 0 and cad_mm_per_px > 0:
        max_edge_dev_mm = float(np.percentile(edge_dists_px, 98)) * cad_mm_per_px
        mean_edge_dev_mm = float(edge_dists_px.mean()) * cad_mm_per_px
    else:
        max_edge_dev_mm, mean_edge_dev_mm = 0.0, 0.0

    # Sample length & width in mm if A4 scale is available
    sample_len_mm = 0.0
    sample_wid_mm = 0.0
    if a4_mm_per_px > 0:
        cnts, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            (_, (bw, bh), _) = cv2.minAreaRect(largest)
            sample_len_mm = max(bw, bh) * a4_mm_per_px
            sample_wid_mm = min(bw, bh) * a4_mm_per_px

    cad_len_mm = max(cad_meta.get("cad_width_mm", 0.0), cad_meta.get("cad_height_mm", 0.0)) if cad_meta else 0.0
    cad_wid_mm = min(cad_meta.get("cad_width_mm", 0.0), cad_meta.get("cad_height_mm", 0.0)) if cad_meta else 0.0

    return {
        "cad_length_mm": round(cad_len_mm, 2),
        "cad_width_mm": round(cad_wid_mm, 2),
        "sample_length_mm": round(sample_len_mm, 2),
        "sample_width_mm": round(sample_wid_mm, 2),
        "max_edge_dev_mm": round(max_edge_dev_mm, 2),
        "mean_edge_dev_mm": round(mean_edge_dev_mm, 2),
    }


def inspect_photo_against_cad_silhouette(
    ref_mask: np.ndarray,
    test_image: Image.Image,
    min_iou_pct: float = 88.0,
    min_area: int = 250,
    polarity: str = "Meta SAM 2.1 (AI Segment Anything)",
    manual_thresh: int = 55,
    outer_only: bool = True,
    sam_prompt_mode: str = "Moving Line (Auto Box + Center)",
    sam_pos_points: Optional[List[Tuple[float, float]]] = None,
    sam_neg_points: Optional[List[Tuple[float, float]]] = None,
    sam_min_conf: float = 0.50,
    sam_mask_idx: str = "Auto (Whole Part)",
    sam_weights_path: Optional[str] = None,
    a4_rectify: bool = False,
    cad_meta: Optional[Dict] = None,
) -> Dict:
    """Compare a 2D phone photo's part silhouette against a .stp CAD 2D projection."""
    test_bgr = cv2.cvtColor(np.array(test_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    a4_found = False
    a4_mm_per_px = 0.0
    if a4_rectify:
        test_bgr, a4_found, a4_mm_per_px = rectify_a4_paper(test_bgr)

    raw_mask, _ = _extract_part_mask(
        test_bgr,
        polarity=polarity,
        manual_thresh=manual_thresh,
        outer_only=outer_only,
        sam_prompt_mode=sam_prompt_mode,
        sam_pos_points=sam_pos_points,
        sam_neg_points=sam_neg_points,
        sam_min_conf=sam_min_conf,
        sam_mask_idx=sam_mask_idx,
        sam_weights_path=sam_weights_path,
    )
    ref_cmp = ref_mask.copy()
    if outer_only:
        ext_cnts, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ref_cmp = np.zeros_like(ref_mask)
        cv2.drawContours(ref_cmp, ext_cnts, -1, 255, thickness=cv2.FILLED)

    aligned_mask, aligned_bgr = _fit_mask_to_reference(raw_mask, test_bgr, ref_cmp)

    ref_bool = ref_cmp > 0
    test_bool = aligned_mask > 0
    inter = np.logical_and(ref_bool, test_bool).sum()
    union = np.logical_or(ref_bool, test_bool).sum()
    iou_pct = 100.0 * float(inter) / max(1, int(union))

    missing = np.logical_and(ref_bool, ~test_bool).astype(np.uint8) * 255
    excess = np.logical_and(~ref_bool, test_bool).astype(np.uint8) * 255

    # Suppress thin 2-3px alignment border jitter
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    missing_clean = cv2.morphologyEx(missing, cv2.MORPH_OPEN, erode_k)
    excess_clean = cv2.morphologyEx(excess, cv2.MORPH_OPEN, erode_k)

    def _find_regions(mask_u8: np.ndarray, label: str) -> Tuple[List[Dict], np.ndarray]:
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        kept_mask = np.zeros_like(mask_u8)
        for c in cnts:
            area = cv2.contourArea(c)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(c)
                out.append({"type": label, "bbox": (x, y, w, h), "area_pixels": int(area)})
                cv2.drawContours(kept_mask, [c], -1, 255, thickness=cv2.FILLED)
        return out, kept_mask

    missing_defects, missing_filtered = _find_regions(missing_clean, "MISSING")
    excess_defects, excess_filtered = _find_regions(excess_clean, "EXCESS")
    defects = missing_defects + excess_defects
    defects.sort(key=lambda d: d["area_pixels"], reverse=True)

    overlay_bgr = aligned_bgr.copy()
    # Tint only significant (>= min_area) missing/excess regions, then draw CAD outline
    overlay_bgr[missing_filtered > 0] = (
        0.5 * overlay_bgr[missing_filtered > 0] + 0.5 * np.array([0, 0, 235])
    ).astype(np.uint8)
    overlay_bgr[excess_filtered > 0] = (
        0.5 * overlay_bgr[excess_filtered > 0] + 0.5 * np.array([0, 165, 255])
    ).astype(np.uint8)

    cad_cnts, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_bgr, cad_cnts, -1, (80, 230, 80), 2)

    for idx, d in enumerate(defects[:8]):
        x, y, w, h = d["bbox"]
        col = (0, 0, 255) if d["type"] == "MISSING" else (0, 165, 255)
        cv2.rectangle(overlay_bgr, (x, y), (x + w, y + h), col, 2)
        cv2.putText(
            overlay_bgr,
            f"{d['type']} #{idx + 1}",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            col,
            2,
            cv2.LINE_AA,
        )

    def _count_holes(mask_u8: np.ndarray) -> int:
        cnts, h_arr = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if h_arr is None:
            return 0
        return sum(1 for i, c in enumerate(cnts) if h_arr[0][i][3] != -1 and cv2.contourArea(c) >= 40)

    metrics_mm = _compute_2d_metric_stats(
        ref_cmp, raw_mask, aligned_mask, cad_meta=cad_meta, a4_mm_per_px=a4_mm_per_px
    )
    is_fail = (iou_pct < min_iou_pct) or (len(defects) > 0)
    return {
        "verdict": "FAIL" if is_fail else "PASS",
        "is_fail": is_fail,
        "iou_pct": iou_pct,
        "defect_count": len(defects),
        "defects": defects,
        "cad_holes": _count_holes(ref_cmp),
        "sample_holes": _count_holes(aligned_mask),
        "a4_found": a4_found,
        "metrics_mm": metrics_mm,
        "overlay_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
        "extracted_mask_rgb": cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2RGB),
    }


def calibrate_from_good_samples(
    ref_mask: np.ndarray,
    good_images: List[Image.Image],
    polarity: str = "Traditional Hybrid (Edge + Contrast + Hole)",
    outer_only: bool = False,
    sam_prompt_mode: str = "Moving Line (Auto Box + Center)",
    sam_pos_points: Optional[List[Tuple[float, float]]] = None,
    sam_neg_points: Optional[List[Tuple[float, float]]] = None,
    sam_min_conf: float = 0.50,
    sam_mask_idx: str = "Auto (Whole Part)",
    sam_weights_path: Optional[str] = None,
) -> Dict:
    """Auto-calibrate IoU, min defect area, and brightness cutoff from 1+ known-good photos."""
    ious: List[float] = []
    max_slivers: List[int] = []
    mid_cutoffs: List[int] = []

    for img in good_images:
        res = inspect_photo_against_cad_silhouette(
            ref_mask=ref_mask,
            test_image=img,
            min_iou_pct=0.0,
            min_area=40,
            polarity=polarity,
            outer_only=outer_only,
            sam_prompt_mode=sam_prompt_mode,
            sam_pos_points=sam_pos_points,
            sam_neg_points=sam_neg_points,
            sam_min_conf=sam_min_conf,
            sam_mask_idx=sam_mask_idx,
            sam_weights_path=sam_weights_path,
        )
        ious.append(float(res["iou_pct"]))
        max_sliver = max((d["area_pixels"] for d in res["defects"]), default=0)
        max_slivers.append(max_sliver)

        # Estimate midpoint between part median and background median for manual threshold calibration
        bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        m = cv2.cvtColor(res["extracted_mask_rgb"], cv2.COLOR_RGB2GRAY) > 0
        if m.sum() > 50 and (~m).sum() > 50:
            fg_med = float(np.median(gray[m]))
            bg_med = float(np.median(gray[~m]))
            mid_cutoffs.append(int(round(0.5 * (fg_med + bg_med))))

    worst_iou = min(ious) if ious else 88.0
    rec_iou = float(np.clip(round(worst_iou - 3.5, 1), 65.0, 96.0))
    worst_sliver = max(max_slivers) if max_slivers else 300
    rec_area = int(np.clip(round((worst_sliver * 1.25) / 50.0) * 50, 100, 2000))
    rec_thresh = int(np.median(mid_cutoffs)) if mid_cutoffs else 55

    return {
        "num_samples": len(good_images),
        "good_ious": [round(x, 1) for x in ious],
        "max_noise_slivers_px": max_slivers,
        "recommended_min_iou_pct": rec_iou,
        "recommended_min_area": rec_area,
        "recommended_manual_thresh": rec_thresh,
    }
