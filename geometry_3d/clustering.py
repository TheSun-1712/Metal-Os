"""
geometry_3d/clustering.py — 3D Spatial Defect Clustering & Classification.

Uses pure scipy cKDTree DBSCAN-equivalent density clustering to isolate
distinct 3D defect sites without requiring scikit-learn, and classifies them
using local geometry and optional CAD spec.json hole locations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class DefectCluster:
    cluster_id: int
    defect_type: str               # "DENT / UNDERFILL", "BURR / FLASH", "WARPING / GLOBAL SAG", "HOLE DEFORMATION", "SURFACE ANOMALY"
    centroid_local: np.ndarray     # [x, y, z] mm in OBB-normalized local coordinates
    peak_deviation: float          # max |s_i| in mm
    mean_deviation: float          # mean signed deviation in mm
    bounding_box: np.ndarray       # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    point_count: int
    estimated_area_mm2: float


def _dbscan_kdtree(pts: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Exact DBSCAN clustering implemented via scipy.spatial.cKDTree."""
    n = len(pts)
    labels = np.full(n, -1, dtype=np.int32)
    if n < min_samples:
        return labels

    tree = cKDTree(pts)
    neighbors = tree.query_ball_point(pts, r=eps)
    is_core = np.array([len(nb) >= min_samples for nb in neighbors], dtype=bool)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i] or not is_core[i]:
            continue
        visited[i] = True
        labels[i] = cluster_id
        queue = deque([nb for nb in neighbors[i] if not visited[nb]])
        for nb in queue:
            visited[nb] = True
        while queue:
            j = queue.popleft()
            labels[j] = cluster_id
            if is_core[j]:
                for nb in neighbors[j]:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
        cluster_id += 1

    return labels


def _spec_hole_centers_obb(spec: Optional[dict]) -> list[tuple[float, float, float]]:
    """Extract (x_obb, y_obb, equiv_diameter_mm) from top (+Z) spec.json."""
    if not spec:
        return []
    top = spec.get("views", {}).get("top (+Z)")
    if not top:
        return []
    px_per_mm = float(top.get("px_per_mm", 10.0))
    img_w_px, img_h_px = top.get("image_size_px", [0, 0])
    img_w_mm = img_w_px / px_per_mm
    img_h_mm = img_h_px / px_per_mm
    holes = []
    for h in top.get("through_holes", []):
        cx_mm, cy_mm = h["center_mm"]
        x_obb = cx_mm - img_w_mm * 0.5
        y_obb = img_h_mm * 0.5 - cy_mm
        holes.append((x_obb, y_obb, float(h.get("equiv_diameter_mm", 7.0))))
    return holes


def cluster_defect_sites(
    test_points: np.ndarray,
    signed_deviations: np.ndarray,
    tolerance: float = 0.20,
    eps: float = 2.5,
    min_samples: int = 8,
    total_surface_area_mm2: float = 12000.0,
    spec: Optional[dict] = None,
) -> list[DefectCluster]:
    """Segment out-of-tolerance points into distinct 3D physical defect clusters."""
    outlier_mask = np.abs(signed_deviations) > tolerance
    outlier_pts = test_points[outlier_mask]
    outlier_devs = signed_deviations[outlier_mask]

    if len(outlier_pts) < min_samples:
        return []

    labels = _dbscan_kdtree(outlier_pts, eps=eps, min_samples=min_samples)
    unique_labels = sorted(lbl for lbl in set(labels.tolist()) if lbl != -1)

    area_per_point = total_surface_area_mm2 / max(1, len(test_points))
    hole_centers = _spec_hole_centers_obb(spec)
    clusters: list[DefectCluster] = []

    for cid, lbl in enumerate(unique_labels):
        c_mask = labels == lbl
        pts_c = outlier_pts[c_mask]
        devs_c = outlier_devs[c_mask]

        centroid_loc = np.mean(pts_c, axis=0)
        b_min = np.min(pts_c, axis=0)
        b_max = np.max(pts_c, axis=0)
        span = b_max - b_min
        peak_dev = float(np.max(np.abs(devs_c)))
        mean_dev = float(np.mean(devs_c))
        pt_count = int(len(pts_c))

        near_hole = any(
            np.hypot(centroid_loc[0] - hx, centroid_loc[1] - hy) <= max(6.0, hdia * 0.85)
            for hx, hy, hdia in hole_centers
        )

        if near_hole and peak_dev < 1.5:
            defect_type = "HOLE DEFORMATION"
        elif float(np.max(span)) > 25.0:
            defect_type = "WARPING / GLOBAL SAG"
        elif mean_dev < -0.05:
            defect_type = "DENT / UNDERFILL"
        elif mean_dev > 0.05:
            defect_type = "BURR / FLASH"
        else:
            defect_type = "SURFACE ANOMALY"

        clusters.append(
            DefectCluster(
                cluster_id=cid,
                defect_type=defect_type,
                centroid_local=centroid_loc,
                peak_deviation=peak_dev,
                mean_deviation=mean_dev,
                bounding_box=np.array([b_min, b_max]),
                point_count=pt_count,
                estimated_area_mm2=round(pt_count * area_per_point, 2),
            )
        )

    clusters.sort(key=lambda c: c.peak_deviation, reverse=True)
    return clusters
