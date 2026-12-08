"""
geometry_3d/gdt_inspector.py — Part-Agnostic 3D GD&T Feature Verification.

Verifies overall OBB envelope dimensions and, when a CAD spec.json is provided,
measures circular through-hole diameters and pairwise hole-to-hole pitches directly
from the aligned 3D point cloud.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FeatureCheck:
    name: str
    nominal: float
    measured: float
    deviation: float
    tolerance: float
    unit: str
    verdict: str


@dataclass
class GDTResult:
    features: list[FeatureCheck]
    overall_verdict: str


def _fit_circle_2d_taubin(xy: np.ndarray) -> Optional[tuple[float, float, float]]:
    """Algebraic circle fit returning (cx, cy, diameter) or None if degenerate."""
    if len(xy) < 12:
        return None
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x ** 2 + y ** 2)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx = -0.5 * sol[0]
    cy = -0.5 * sol[1]
    r2 = cx ** 2 + cy ** 2 - sol[2]
    if r2 <= 0.0:
        return None
    return float(cx), float(cy), float(2.0 * np.sqrt(r2))


def _measure_hole_diameter_3d(
    pts: np.ndarray,
    normals: Optional[np.ndarray],
    hx: float,
    hy: float,
    nominal_dia: float,
) -> tuple[float, float, float]:
    """Isolate cylindrical hole wall points around (hx, hy) and fit diameter."""
    rad = nominal_dia * 0.5
    d_xy = np.hypot(pts[:, 0] - hx, pts[:, 1] - hy)
    mask = (d_xy >= max(0.5, rad - 1.5)) & (d_xy <= rad + 1.5)
    if normals is not None and np.any(mask):
        # Prefer vertical cylindrical bore normals (|n_z| < 0.30), excluding 45° countersink bevels
        wall_mask = mask & (np.abs(normals[:, 2]) < 0.30)
        if int(np.sum(wall_mask)) >= 12:
            mask = wall_mask

    hole_pts = pts[mask]
    if len(hole_pts) < 12:
        return hx, hy, 0.0

    # Use inner 25% radial points to isolate the pilot bore from any countersink flare
    d_sub = np.hypot(hole_pts[:, 0] - hx, hole_pts[:, 1] - hy)
    cutoff = np.percentile(d_sub, 25)
    inner_pts = hole_pts[d_sub <= cutoff]
    fit = _fit_circle_2d_taubin(inner_pts[:, :2] if len(inner_pts) >= 12 else hole_pts[:, :2])
    if fit is None:
        return hx, hy, float(2.0 * np.median(d_sub))
    return fit


def inspect_gdt_features(
    test_points: np.ndarray,
    test_normals: Optional[np.ndarray] = None,
    ref_dimensions: Optional[np.ndarray] = None,
    spec: Optional[dict] = None,
    ref_points: Optional[np.ndarray] = None,
    ref_normals: Optional[np.ndarray] = None,
    dim_tol: float = 0.50,
    hole_dia_tol: float = 0.35,
    hole_pitch_tol: float = 0.25,
) -> GDTResult:
    """Verify 3D envelope dimensions and spec-driven through-hole GD&T features."""
    features: list[FeatureCheck] = []

    # 1. Envelope extents check (X >= Y >= Z)
    test_ext = np.ptp(test_points, axis=0)
    nominal_ext = None
    if ref_dimensions is not None:
        nominal_ext = np.asarray(ref_dimensions, dtype=np.float64)
    elif spec and "part" in spec and "normalized_extents_mm" in spec["part"]:
        nominal_ext = np.asarray(spec["part"]["normalized_extents_mm"], dtype=np.float64)

    if nominal_ext is not None and len(nominal_ext) == 3:
        for axis_name, nom, meas in zip(("Length (X)", "Width (Y)", "Height (Z)"), nominal_ext, test_ext):
            dev = float(meas - nom)
            features.append(
                FeatureCheck(
                    name=f"Envelope {axis_name}",
                    nominal=round(float(nom), 3),
                    measured=round(float(meas), 3),
                    deviation=round(dev, 3),
                    tolerance=float(dim_tol),
                    unit="mm",
                    verdict="PASS" if abs(dev) <= dim_tol else "FAIL",
                )
            )

    # 2. Spec-driven circular through-holes & pairwise pitch
    top = spec.get("views", {}).get("top (+Z)") if spec else None
    if top:
        px_per_mm = float(top.get("px_per_mm", 10.0))
        img_w_px, img_h_px = top.get("image_size_px", [0, 0])
        img_w_mm = img_w_px / px_per_mm
        img_h_mm = img_h_px / px_per_mm

        measured_centers: list[tuple[int, float, float, float, float]] = []
        circ_idx = 0
        for h in top.get("through_holes", []):
            if float(h.get("circularity", 0.0)) < 0.85:
                continue
            circ_idx += 1
            cx_mm, cy_mm = h["center_mm"]
            hx_obb = cx_mm - img_w_mm * 0.5
            hy_obb = img_h_mm * 0.5 - cy_mm
            nom_dia = float(h["equiv_diameter_mm"])
            if ref_points is not None:
                rcx, rcy, rdia = _measure_hole_diameter_3d(
                    ref_points, ref_normals, hx_obb, hy_obb, nom_dia
                )
                if rdia > 0.0:
                    nom_dia = rdia
                    hx_obb, hy_obb = rcx, rcy

            mcx, mcy, mdia = _measure_hole_diameter_3d(
                test_points, test_normals, hx_obb, hy_obb, nom_dia
            )
            dev = float(mdia - nom_dia)
            features.append(
                FeatureCheck(
                    name=f"Through-Hole #{circ_idx} Dia",
                    nominal=round(nom_dia, 3),
                    measured=round(mdia, 3),
                    deviation=round(dev, 3),
                    tolerance=float(hole_dia_tol),
                    unit="mm",
                    verdict="PASS" if mdia > 0.0 and abs(dev) <= hole_dia_tol else "FAIL",
                )
            )
            measured_centers.append((circ_idx, hx_obb, hy_obb, mcx, mcy))

        for i in range(len(measured_centers)):
            for j in range(i + 1, len(measured_centers)):
                id_a, nax, nay, max_x, may = measured_centers[i]
                id_b, nbx, nby, mbx, mby = measured_centers[j]
                nom_pitch = float(np.hypot(nbx - nax, nby - nay))
                meas_pitch = float(np.hypot(mbx - max_x, mby - may))
                dev = meas_pitch - nom_pitch
                features.append(
                    FeatureCheck(
                        name=f"Hole #{id_a}-#{id_b} Pitch",
                        nominal=round(nom_pitch, 3),
                        measured=round(meas_pitch, 3),
                        deviation=round(dev, 3),
                        tolerance=float(hole_pitch_tol),
                        unit="mm",
                        verdict="PASS" if abs(dev) <= hole_pitch_tol else "FAIL",
                    )
                )

    overall = "PASS" if all(f.verdict == "PASS" for f in features) else "FAIL"
    return GDTResult(features=features, overall_verdict=overall)
