"""
cad_multiview.py — Phase 1: CAD-to-Multi-View Inspection Template Generator

Loads a 3D CAD file (.stp/.step/.stl/.obj), normalizes it out of vehicle/world
coordinates into a part-local Oriented Bounding Box (OBB) frame, and generates:
  1. Exact-scale 2D binary silhouettes (for Track A dimensional metrology)
  2. Normal-shaded 2D reference renders (showing countersinks, steps, pockets)
  3. Extracted 2D CAD contours & hole/feature measurements in mm (spec.json)
  4. A 6-view inspection overview sheet (overview_6views.png)

Usage:
    python cad_multiview.py Sample.stp --out output/sample_views --px-per-mm 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import trimesh


def load_and_normalize_cad(cad_path: Path) -> tuple[trimesh.Trimesh, dict]:
    """Load STEP/STL mesh, remove stray datum patches, and align OBB axes (X >= Y >= Z)."""
    loaded = trimesh.load(str(cad_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Could not extract valid triangle mesh from {cad_path}")

    # cascadio converts STEP (mm) to glTF standard units (meters); convert back to mm
    if cad_path.suffix.lower() in {".stp", ".step"}:
        mesh.vertices *= 1000.0

    # Remove stray origin/construction datum patches far from the main part cluster
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        median_pt = np.median(mesh.vertices, axis=0)
        dists = np.linalg.norm(mesh.vertices - median_pt, axis=1)
        robust_radius = max(float(np.percentile(dists, 95)) * 3.0, 250.0)
        kept = [
            p for p in parts
            if np.linalg.norm(p.bounding_box.centroid - median_pt) <= robust_radius
        ]
        if kept:
            mesh = trimesh.util.concatenate(kept)

    raw_bounds = mesh.bounds.copy()
    raw_extents = mesh.extents.copy()

    # Align to Oriented Bounding Box so vehicle-coordinate offsets are removed
    obb_transform = mesh.bounding_box_oriented.primitive.transform
    mesh.apply_transform(np.linalg.inv(obb_transform))

    # Sort axes so X = longest, Y = medium, Z = thinnest
    extents = mesh.extents
    order = np.argsort(extents)[::-1]  # descending
    perm = np.eye(4)
    perm[:3, :3] = np.eye(3)[order]
    # Ensure right-handed coordinate frame (det == +1)
    if np.linalg.det(perm[:3, :3]) < 0:
        perm[2, :3] *= -1
    mesh.apply_transform(perm)

    # Center exactly at origin
    mesh.vertices -= mesh.bounding_box.centroid

    meta = {
        "source_file": cad_path.name,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "raw_bounds_mm": raw_bounds.tolist(),
        "raw_extents_mm": [round(float(v), 3) for v in raw_extents],
        "normalized_extents_mm": [round(float(v), 3) for v in mesh.extents],
    }
    return mesh, meta


# Six canonical inspection directions: (view_axis_2d_cols, depth_axis, sign)
# Each rotation matrix maps part-local (x, y, z) -> view (u_right, v_up, depth_towards_cam)
def _view_rotations() -> dict[str, np.ndarray]:
    return {
        "top (+Z)": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
        "bottom (-Z)": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float),
        "front (+Y)": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
        "back (-Y)": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float),
        "right (+X)": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float),
        "left (-X)": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float),
    }


def render_orthographic_view(
    mesh: trimesh.Trimesh,
    rot: np.ndarray,
    px_per_mm: float = 10.0,
    pad_mm: float = 8.0,
) -> dict:
    """Render exact-scale silhouette, shaded surface, and extract 2D CAD contours."""
    verts = mesh.vertices @ rot.T
    faces = mesh.faces

    u_min, v_min = verts[:, 0].min() - pad_mm, verts[:, 1].min() - pad_mm
    u_max, v_max = verts[:, 0].max() + pad_mm, verts[:, 1].max() + pad_mm

    width_px = int(np.ceil((u_max - u_min) * px_per_mm))
    height_px = int(np.ceil((v_max - v_min) * px_per_mm))

    # Map (u, v) in mm -> image (col, row) with +v pointing up
    px_coords = np.empty((len(verts), 2), dtype=np.int32)
    px_coords[:, 0] = np.round((verts[:, 0] - u_min) * px_per_mm).astype(np.int32)
    px_coords[:, 1] = np.round((u_max * 0 + v_max - verts[:, 1]) * px_per_mm).astype(np.int32)

    tri_pts = px_coords[faces]  # (F, 3, 2)
    tri_z = verts[faces, 2]     # (F, 3)

    # Compute face normals in view space
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-12)

    # 1) Binary silhouette mask (all faces)
    silhouette = np.zeros((height_px, width_px), dtype=np.uint8)
    for poly in tri_pts:
        cv2.fillConvexPoly(silhouette, poly, 255)

    # 2) Shaded surface render (backface-culled + painter's depth sort)
    front_mask = normals[:, 2] > 0.0
    front_pts = tri_pts[front_mask]
    front_z = tri_z[front_mask].mean(axis=1)
    front_n = normals[front_mask]

    # Two-light studio shading (overhead key + soft rim) to highlight countersinks & bevels
    light1 = np.array([0.25, 0.35, 0.90])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.4, -0.2, 0.89])
    light2 /= np.linalg.norm(light2)

    diff1 = np.clip(front_n @ light1, 0.0, 1.0)
    diff2 = np.clip(front_n @ light2, 0.0, 1.0)
    intensity = np.clip(0.18 + 0.62 * diff1 + 0.20 * diff2, 0.0, 1.0)

    order = np.argsort(front_z)  # back-to-front
    shaded = np.full((height_px, width_px, 3), 24, dtype=np.uint8)
    for idx in order:
        val = int(round(intensity[idx] * 235))
        # Subtle steel-blue tint for readability
        color = (min(255, int(val * 1.04)), val, int(val * 0.96))
        cv2.fillConvexPoly(shaded, front_pts[idx], color)

    # 3) Extract 2D CAD contours & inner holes (Track A reference geometry)
    contours, hierarchy = cv2.findContours(
        silhouette, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    contour_overlay = shaded.copy()
    outer_features = []
    inner_holes = []

    if hierarchy is not None:
        hier = hierarchy[0]
        for i, cnt in enumerate(contours):
            area_px = cv2.contourArea(cnt)
            if area_px < 16:  # ignore sub-4x4 px rasterization noise
                continue
            area_mm2 = area_px / (px_per_mm ** 2)
            x, y, w, h = cv2.boundingRect(cnt)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            perim_px = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area_px / (perim_px ** 2)) if perim_px > 0 else 0.0

            info = {
                "center_mm": [round(cx / px_per_mm, 3), round(cy / px_per_mm, 3)],
                "bbox_mm": [round(w / px_per_mm, 3), round(h / px_per_mm, 3)],
                "area_mm2": round(float(area_mm2), 3),
                "equiv_diameter_mm": round(float(np.sqrt(4.0 * area_mm2 / np.pi)), 3),
                "circularity": round(float(circularity), 3),
            }

            is_hole = hier[i][3] != -1
            if is_hole:
                inner_holes.append(info)
                cv2.drawContours(contour_overlay, [cnt], -1, (0, 215, 255), 1)
            else:
                outer_features.append(info)
                cv2.drawContours(contour_overlay, [cnt], -1, (0, 255, 100), 1)

    view_w_mm = float(verts[:, 0].max() - verts[:, 0].min())
    view_h_mm = float(verts[:, 1].max() - verts[:, 1].min())

    return {
        "silhouette": silhouette,
        "shaded": shaded,
        "contour_overlay": contour_overlay,
        "spec": {
            "width_mm": round(view_w_mm, 3),
            "height_mm": round(view_h_mm, 3),
            "image_size_px": [width_px, height_px],
            "px_per_mm": px_per_mm,
            "outer_contours": outer_features,
            "through_holes": inner_holes,
        },
    }


def build_overview_grid(view_results: dict[str, dict], out_path: Path) -> None:
    """Create a 2x3 labeled inspection contact sheet of all 6 canonical views."""
    tile_w, tile_h = 640, 360
    tiles = []
    for name, res in view_results.items():
        img = res["contour_overlay"]
        h, w = img.shape[:2]
        scale = min((tile_w - 20) / w, (tile_h - 60) / h)
        resized = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        canvas = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        rh, rw = resized.shape[:2]
        x0 = (tile_w - rw) // 2
        y0 = 46 + (tile_h - 52 - rh) // 2
        canvas[y0 : y0 + rh, x0 : x0 + rw] = resized

        spec = res["spec"]
        title = f"{name}  |  {spec['width_mm']:.1f} x {spec['height_mm']:.1f} mm  |  holes: {len(spec['through_holes'])}"
        cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (55, 60, 68), 1)
        tiles.append(canvas)

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:6])
    grid = np.vstack([row1, row2])
    cv2.imwrite(str(out_path), grid)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 6 canonical 2D CAD inspection views from a STEP/STL file.")
    parser.add_argument("cad_file", type=Path, help="Path to .stp/.step/.stl/.obj file")
    parser.add_argument("--out", type=Path, default=Path("output/cad_views"), help="Output directory")
    parser.add_argument("--px-per-mm", type=float, default=10.0, help="Raster scale in pixels per mm (default: 10)")
    args = parser.parse_args()

    if not args.cad_file.exists():
        print(f"Error: CAD file not found: {args.cad_file}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loading & normalizing {args.cad_file}...")
    mesh, meta = load_and_normalize_cad(args.cad_file)
    print(f"Normalized extents (mm): {meta['normalized_extents_mm']} | Faces: {meta['faces']}")

    view_results = {}
    views_spec = {}
    for name, rot in _view_rotations().items():
        safe_name = name.split()[0]
        res = render_orthographic_view(mesh, rot, px_per_mm=args.px_per_mm)
        view_results[name] = res
        views_spec[name] = res["spec"]

        cv2.imwrite(str(args.out / f"{safe_name}_mask.png"), res["silhouette"])
        cv2.imwrite(str(args.out / f"{safe_name}_shaded.png"), res["shaded"])
        cv2.imwrite(str(args.out / f"{safe_name}_contours.png"), res["contour_overlay"])

    build_overview_grid(view_results, args.out / "overview_6views.png")

    full_spec = {"part": meta, "views": views_spec}
    (args.out / "spec.json").write_text(json.dumps(full_spec, indent=2), encoding="utf-8")
    print(f"Saved 6 canonical views + spec.json + overview_6views.png to: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
