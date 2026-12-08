"""
geometry_3d/comparator.py — Signed 3D Surface Metrology & Deviation Engine.

Uses normal-constrained KD-Tree point-to-plane projection to measure true
surface normal displacement independent of tangential sampling noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class MetrologyResult:
    """Quantitative 3D surface metrology comparison results."""

    signed_deviations: np.ndarray    # (N,) mm (negative = dent/deficit, positive = burr/excess)
    absolute_deviations: np.ndarray  # (N,) |s_i| mm
    max_deviation: float             # Robust peak magnitude (mm)
    max_positive: float              # Peak excess material (mm)
    max_negative: float              # Peak missing material (mm)
    rmse: float
    mae: float
    defect_ratio: float              # Fraction of points exceeding +/- tolerance
    excess_ratio: float              # Fraction > +tolerance
    deficit_ratio: float             # Fraction < -tolerance
    tolerance: float
    verdict: str                     # "PASS" or "FAIL"
    verdict_reasons: list[str]


def compute_signed_deviation(
    test_points: np.ndarray,
    ref_points: np.ndarray,
    ref_normals: np.ndarray,
    test_normals: Optional[np.ndarray] = None,
    tolerance: float = 0.20,
    max_peak_tolerance: Optional[float] = None,
    max_defect_ratio_tolerance: float = 0.015,
    normal_consistency_angle_deg: float = 60.0,
) -> MetrologyResult:
    """Compute signed surface deviations s_i = (p_i - q_nn) . n_nn."""
    if max_peak_tolerance is None:
        max_peak_tolerance = tolerance * 2.0

    ref_tree = cKDTree(ref_points)
    num_pts = len(test_points)
    cos_thresh = float(np.cos(np.radians(normal_consistency_angle_deg)))

    k_query = min(5, len(ref_points))
    _, idxs = ref_tree.query(test_points, k=k_query)
    if k_query == 1:
        idxs = idxs[:, np.newaxis]

    if test_normals is not None and k_query > 1:
        cand_normals = ref_normals[idxs]
        dots = np.abs(np.sum(cand_normals * test_normals[:, np.newaxis, :], axis=2))
        valid_mask = dots >= cos_thresh
        best_k = np.zeros(num_pts, dtype=np.int32)
        assigned = np.zeros(num_pts, dtype=bool)
        for ki in range(k_query):
            pick = valid_mask[:, ki] & (~assigned)
            best_k[pick] = ki
            assigned |= pick
        chosen_ref_idx = idxs[np.arange(num_pts), best_k]
    else:
        chosen_ref_idx = idxs[:, 0]

    chosen_ref_pts = ref_points[chosen_ref_idx]
    chosen_ref_norms = ref_normals[chosen_ref_idx]

    signed_devs = np.sum((test_points - chosen_ref_pts) * chosen_ref_norms, axis=1)
    abs_devs = np.abs(signed_devs)

    raw_max_dev = float(np.max(abs_devs))
    robust_peak_dev = float(np.percentile(abs_devs, 99.8))
    max_dev = robust_peak_dev if robust_peak_dev > 0.10 else raw_max_dev

    max_pos = float(np.max(signed_devs))
    max_neg = float(np.min(signed_devs))
    rmse = float(np.sqrt(np.mean(signed_devs ** 2)))
    mae = float(np.mean(abs_devs))

    defective_mask = abs_devs > tolerance
    defect_ratio = float(np.mean(defective_mask))
    excess_ratio = float(np.mean(signed_devs > tolerance))
    deficit_ratio = float(np.mean(signed_devs < -tolerance))

    reasons: list[str] = []
    if robust_peak_dev >= max_peak_tolerance:
        reasons.append(
            f"Peak deviation ({robust_peak_dev:.3f} mm) exceeds limit ({max_peak_tolerance:.3f} mm)"
        )
    if defect_ratio >= max_defect_ratio_tolerance:
        reasons.append(
            f"Defective surface area ({defect_ratio * 100:.2f}%) exceeds limit ({max_defect_ratio_tolerance * 100:.2f}%)"
        )

    return MetrologyResult(
        signed_deviations=signed_devs,
        absolute_deviations=abs_devs,
        max_deviation=max_dev,
        max_positive=max_pos,
        max_negative=max_neg,
        rmse=rmse,
        mae=mae,
        defect_ratio=defect_ratio,
        excess_ratio=excess_ratio,
        deficit_ratio=deficit_ratio,
        tolerance=float(tolerance),
        verdict="FAIL" if reasons else "PASS",
        verdict_reasons=reasons,
    )
