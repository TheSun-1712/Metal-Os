"""
geometry_3d/alignment.py — 6-DoF Rigid Body Spatial Alignment Engine.

Combines PCA coarse alignment (with sign-flip disambiguation) and Huber-weighted
Point-to-Plane Iterative Closest Point (ICP) fine registration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class AlignmentResult:
    """Outcome of 6-DoF spatial registration."""

    transformation_matrix: np.ndarray  # 4x4 SE(3) matrix
    aligned_points: np.ndarray         # (N, 3) aligned source points
    aligned_normals: np.ndarray        # (N, 3) aligned source normals
    rmse: float                        # Root mean square point-to-plane residual (mm)
    iterations: int
    converged: bool


def _estimate_normals(pts: np.ndarray, k: int = 15) -> np.ndarray:
    tree = cKDTree(pts)
    _, idxs = tree.query(pts, k=min(k, len(pts)))
    normals = np.zeros_like(pts)
    for i, idx in enumerate(idxs):
        centered = pts[idx] - pts[idx].mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        _, evecs = np.linalg.eigh(cov)
        normals[i] = evecs[:, 0]
    return normals


def align_point_clouds(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    target_normals: Optional[np.ndarray] = None,
    source_normals: Optional[np.ndarray] = None,
    max_iterations: int = 40,
    tolerance: float = 1e-5,
    huber_delta: float = 0.4,
    seed: int = 42,
) -> AlignmentResult:
    """Align source point cloud (test part) to target point cloud (reference CAD)."""
    rng = np.random.default_rng(seed)
    src = np.asarray(source_pts, dtype=np.float64).copy()
    tgt = np.asarray(target_pts, dtype=np.float64).copy()

    tgt_tree = cKDTree(tgt)
    tgt_norm = np.asarray(target_normals, dtype=np.float64).copy() if target_normals is not None else _estimate_normals(tgt)
    src_norm = np.asarray(source_normals, dtype=np.float64).copy() if source_normals is not None else _estimate_normals(src)

    src_center = src.mean(axis=0)
    tgt_center = tgt.mean(axis=0)

    candidates = []
    T_ident = np.eye(4, dtype=np.float64)
    T_ident[:3, 3] = tgt_center - src_center
    candidates.append(T_ident)

    cov_src = np.cov(src - src_center, rowvar=False)
    cov_tgt = np.cov(tgt - tgt_center, rowvar=False)
    _, evec_src = np.linalg.eigh(cov_src)
    _, evec_tgt = np.linalg.eigh(cov_tgt)
    evec_src = evec_src[:, ::-1]
    evec_tgt = evec_tgt[:, ::-1]
    if np.linalg.det(evec_src) < 0:
        evec_src[:, 2] *= -1.0
    if np.linalg.det(evec_tgt) < 0:
        evec_tgt[:, 2] *= -1.0

    for sign in (
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ):
        R_cand = (evec_tgt @ np.diag(sign)) @ evec_src.T
        if np.linalg.det(R_cand) < 0:
            continue
        T_cand = np.eye(4, dtype=np.float64)
        T_cand[:3, :3] = R_cand
        T_cand[:3, 3] = tgt_center - R_cand @ src_center
        candidates.append(T_cand)

    sample_size = min(1500, len(src))
    sub_src = src[rng.choice(len(src), sample_size, replace=False)]

    best_T = candidates[0]
    best_dist = float("inf")
    for T_cand in candidates:
        transformed = (sub_src @ T_cand[:3, :3].T) + T_cand[:3, 3]
        dists, _ = tgt_tree.query(transformed, k=1)
        mean_d = float(np.mean(dists))
        if mean_d < best_dist:
            best_dist = mean_d
            best_T = T_cand

    curr_pts = (src @ best_T[:3, :3].T) + best_T[:3, 3]
    curr_normals = src_norm @ best_T[:3, :3].T
    T_cumulative = best_T.copy()

    icp_idx = (
        rng.choice(len(curr_pts), 25000, replace=False)
        if len(curr_pts) > 25000
        else np.arange(len(curr_pts))
    )

    prev_rmse = float("inf")
    rmse = float("inf")
    converged = False
    iterations_run = 0

    for it in range(max_iterations):
        iterations_run = it + 1
        pts_sub = curr_pts[icp_idx]

        _, idxs = tgt_tree.query(pts_sub, k=1)
        matched_tgt = tgt[idxs]
        matched_norms = tgt_norm[idxs]

        residuals = np.sum((pts_sub - matched_tgt) * matched_norms, axis=1)
        abs_r = np.abs(residuals)
        weights = np.where(abs_r > huber_delta, huber_delta / (abs_r + 1e-9), 1.0)

        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        if abs(prev_rmse - rmse) < tolerance:
            converged = True
            break
        prev_rmse = rmse

        J = np.hstack([np.cross(pts_sub, matched_norms), matched_norms])
        JtW = (J * weights[:, np.newaxis]).T
        A = JtW @ J + 1e-5 * np.eye(6)
        b = -JtW @ residuals

        try:
            xi = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break

        w, v = xi[:3], xi[3:]
        theta = float(np.linalg.norm(w))
        if theta > 1e-9:
            axis = w / theta
            K = np.array([
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ])
            R_step = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
        else:
            R_step = np.eye(3)

        curr_pts = (curr_pts @ R_step.T) + v
        curr_normals = curr_normals @ R_step.T

        T_step = np.eye(4)
        T_step[:3, :3] = R_step
        T_step[:3, 3] = v
        T_cumulative = T_step @ T_cumulative

        if float(np.linalg.norm(xi)) < tolerance:
            converged = True
            break

    return AlignmentResult(
        transformation_matrix=T_cumulative,
        aligned_points=curr_pts,
        aligned_normals=curr_normals,
        rmse=rmse,
        iterations=iterations_run,
        converged=converged,
    )


def align_meshes(source_geo, target_geo) -> AlignmentResult:
    """Align two GeometryData objects."""
    return align_point_clouds(
        source_pts=source_geo.points,
        target_pts=target_geo.points,
        source_normals=source_geo.point_normals,
        target_normals=target_geo.point_normals,
    )
