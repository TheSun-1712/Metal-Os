"""
geometry_3d/mesh_loader.py — Universal 3D CAD & Mesh Loader.

Supports .stp, .step, .stl, .obj, and .ply via trimesh + cascadio, using fast
radial datum-patch filtering, PCA OBB normalization (X >= Y >= Z, centered at
origin), and deterministic surface point-cloud sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh


@dataclass
class GeometryData:
    """Universal container for normalized 3D geometric representations."""

    name: str
    file_path: str
    format: str
    vertices: np.ndarray          # (V, 3) mm
    faces: Optional[np.ndarray]   # (F, 3) or None
    normals: np.ndarray           # (V, 3)
    points: np.ndarray            # (N, 3) sampled surface points in mm
    point_normals: np.ndarray     # (N, 3) outward unit normals
    centroid: np.ndarray          # (3,)
    raw_bounds: np.ndarray        # (2, 3) min/max in source coordinates
    dimensions: np.ndarray        # (3,) [dx, dy, dz] in mm
    is_watertight: bool = False
    surface_area_mm2: float = 0.0

    def get_local_points(self) -> np.ndarray:
        """Return zero-centered points for registration."""
        return self.points - self.centroid


def _fast_pca_obb_normalize(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center mesh and align principal axes (X >= Y >= Z, right-handed) in O(N)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) == 0:
        return mesh

    # Strip stray origin/construction datum patches far from the main part cluster
    if len(verts) > 100:
        median_pt = np.median(verts, axis=0)
        dists = np.linalg.norm(verts - median_pt, axis=1)
        robust_radius = max(float(np.percentile(dists, 95)) * 3.0, 250.0)
        keep_v = dists <= robust_radius
        if not np.all(keep_v) and np.any(keep_v) and mesh.faces is not None:
            face_keep = np.all(keep_v[mesh.faces], axis=1)
            if np.any(face_keep):
                mesh = mesh.submesh([face_keep], append=True, repair=False)
                verts = np.asarray(mesh.vertices, dtype=np.float64)

    # Subsample for O(1) covariance if very dense
    step = max(1, len(verts) // 20000)
    v_sub = verts[::step]
    center = v_sub.mean(axis=0)
    cov = np.cov(v_sub - center, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending so X = longest, Y = medium, Z = thinnest
    R = evecs[:, ::-1].T
    if np.linalg.det(R) < 0:
        R[2, :] *= -1.0

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = -R @ center
    mesh.apply_transform(T)
    mesh.vertices -= mesh.bounding_box.centroid
    return mesh


def load_3d_model(
    file_path: Union[str, Path],
    num_samples: int = 50000,
    normalize_obb: bool = True,
    seed: int = 42,
) -> GeometryData:
    """Load STEP/STL/OBJ/PLY model, normalize to OBB frame, and sample surface points."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"3D model not found: {file_path}")

    ext = path.suffix.lower()
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Could not extract valid triangle mesh from {path}")

    # cascadio converts STEP (mm) to glTF standard units (meters); convert back to mm
    if ext in {".stp", ".step"}:
        mesh.vertices *= 1000.0

    raw_bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if normalize_obb:
        if ext in {".stp", ".step"}:
            # Match cad_multiview.py's exact OBB frame so spec.json coordinates align 1:1
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            if len(verts) > 100:
                median_pt = np.median(verts, axis=0)
                dists = np.linalg.norm(verts - median_pt, axis=1)
                robust_radius = max(float(np.percentile(dists, 95)) * 3.0, 250.0)
                keep_v = dists <= robust_radius
                if not np.all(keep_v) and np.any(keep_v) and mesh.faces is not None:
                    face_keep = np.all(keep_v[mesh.faces], axis=1)
                    if np.any(face_keep):
                        mesh = mesh.submesh([face_keep], append=True, repair=False)
            obb_tf = mesh.bounding_box_oriented.primitive.transform
            mesh.apply_transform(np.linalg.inv(obb_tf))
            order = np.argsort(mesh.extents)[::-1]
            perm = np.eye(4)
            perm[:3, :3] = np.eye(3)[order]
            if np.linalg.det(perm[:3, :3]) < 0:
                perm[2, :3] *= -1.0
            mesh.apply_transform(perm)
            mesh.vertices -= mesh.bounding_box.centroid
        else:
            mesh = _fast_pca_obb_normalize(mesh)
    else:
        mesh.vertices -= mesh.bounding_box.centroid

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32) if mesh.faces is not None else None
    b_min = vertices.min(axis=0)
    b_max = vertices.max(axis=0)
    dimensions = b_max - b_min
    centroid = (b_min + b_max) * 0.5

    if faces is not None and len(faces) > 0:
        try:
            points, face_idx = trimesh.sample.sample_surface(mesh, num_samples, seed=seed)
        except TypeError:
            points, face_idx = trimesh.sample.sample_surface(mesh, num_samples)
        points = np.asarray(points, dtype=np.float64)
        point_normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float64)
        vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        is_watertight = bool(mesh.is_watertight)
        surface_area = float(mesh.area)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(vertices), min(num_samples, len(vertices)), replace=False)
        points = vertices[idx]
        vertex_normals = np.zeros_like(vertices)
        point_normals = np.zeros_like(points)
        is_watertight = False
        surface_area = 0.0

    fmt = "step" if ext in {".stp", ".step"} else ext.lstrip(".")
    return GeometryData(
        name=path.stem,
        file_path=str(path.resolve()),
        format=fmt,
        vertices=vertices,
        faces=faces,
        normals=vertex_normals,
        points=points,
        point_normals=point_normals,
        centroid=centroid,
        raw_bounds=raw_bounds,
        dimensions=dimensions,
        is_watertight=is_watertight,
        surface_area_mm2=surface_area,
    )
