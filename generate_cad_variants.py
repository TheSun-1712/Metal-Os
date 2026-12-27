"""
generate_cad_variants.py — Generate genuine Good & Defective 3D CAD (.stl)
variants and realistic camera-style multi-view test images from Sample.stp.

Note: cascadio is a STEP reader; 3D deformed variants are exported as .stl
(which cad_multiview.py and standard CAD viewers load natively) alongside
rendered top/bottom test images and a ChArUco calibration target.

Usage:
    python generate_cad_variants.py Sample.stp --out test_fixtures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from cad_multiview import _view_rotations, load_and_normalize_cad, render_orthographic_view


def _deform_dent(mesh: trimesh.Trimesh, center_xy: tuple[float, float], radius: float = 7.0, depth: float = 2.2) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices
    d2 = (v[:, 0] - center_xy[0]) ** 2 + (v[:, 1] - center_xy[1]) ** 2
    disp = depth * np.exp(-d2 / (2.0 * (radius * 0.45) ** 2))
    v[:, 2] -= disp
    return m


def _deform_burr(mesh: trimesh.Trimesh, center_xy: tuple[float, float], radius: float = 6.0, height: float = 1.6) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices
    d2 = (v[:, 0] - center_xy[0]) ** 2 + (v[:, 1] - center_xy[1]) ** 2
    disp = height * np.exp(-d2 / (2.0 * (radius * 0.45) ** 2))
    v[:, 2] += disp
    return m


def _deform_scratch(mesh: trimesh.Trimesh, p0: tuple[float, float], p1: tuple[float, float], width: float = 1.1, depth: float = 1.4) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices
    a = np.array(p0, dtype=float)
    b = np.array(p1, dtype=float)
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    t = np.clip(((v[:, :2] - a) @ ab) / max(ab2, 1e-9), 0.0, 1.0)
    proj = a + t[:, None] * ab
    dist = np.linalg.norm(v[:, :2] - proj, axis=1)
    disp = depth * np.exp(-(dist ** 2) / (2.0 * (width * 0.5) ** 2))
    v[:, 2] -= disp
    return m


def _deform_bent_end(mesh: trimesh.Trimesh, x_start: float = 35.0, bend_z: float = 4.5) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices
    t = np.clip((v[:, 0] - x_start) / 40.0, 0.0, 1.0)
    v[:, 2] += (t ** 1.5) * bend_z
    v[:, 1] += (t ** 1.5) * 3.0
    return m


def _make_camera_image(
    shaded_bgr: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    gain: float = 1.0,
    ramp_x: float = 0.0,
    glare: bool = False,
    angle_deg: float = 0.0,
    shift_px: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Convert a CAD shaded render into a realistic metallic camera frame."""
    h, w = shaded_bgr.shape[:2]
    gray = cv2.cvtColor(shaded_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = mask > 0

    # Uniform matte background so border-plane segmentation mirrors backlit/matte jig
    bg = np.full((h, w), 22.0, dtype=np.float32)
    part_val = np.clip(gray * gain + 50.0, 80.0, 235.0)
    img = np.where(fg, part_val, bg)

    # Linear illumination ramp across the field
    if abs(ramp_x) > 1e-3:
        xx = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
        img = np.where(fg, np.clip(img + ramp_x * xx, 30.0, 245.0), img)

    # Soft specular glare blob on metal surface
    if glare:
        gx = int(w * rng.uniform(0.35, 0.65))
        gy = int(h * rng.uniform(0.35, 0.65))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = 95.0 * np.exp(-(((xx - gx) / 65.0) ** 2 + ((yy - gy) / 35.0) ** 2))
        img = np.where(fg, np.clip(img + blob, 0.0, 255.0), img)

    # Subtle sensor noise
    noise = rng.normal(0.0, 1.8, size=(h, w)).astype(np.float32)
    img = np.clip(img + np.where(fg, noise, noise * 0.4), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if abs(angle_deg) > 1e-3 or abs(shift_px[0]) > 1e-3 or abs(shift_px[1]) > 1e-3:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
        M[0, 2] += shift_px[0]
        M[1, 2] += shift_px[1]
        bgr = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(28, 28, 28))
    return bgr


def _inject_2d_hole_defects(
    bgr: np.ndarray,
    mask: np.ndarray,
    holes: list[dict],
    px_per_mm: float,
    mode: str,
) -> np.ndarray:
    """Apply genuine geometric hole defects (missing or oversized hole) cleanly."""
    out = bgr.copy()
    if not holes:
        return out
    # Pick the first circular hole (highest circularity)
    target = max(holes, key=lambda h: h.get("circularity", 0.0))
    cx = int(round(target["center_mm"][0] * px_per_mm))
    cy = int(round(target["center_mm"][1] * px_per_mm))
    r_px = max(5, int(round(0.5 * target["equiv_diameter_mm"] * px_per_mm)))

    if mode == "missing_hole":
        # Fill the hole with surrounding metal intensity
        ring = np.zeros(mask.shape, dtype=np.uint8)
        cv2.circle(ring, (cx, cy), r_px + 8, 255, -1)
        cv2.circle(ring, (cx, cy), r_px + 2, 0, -1)
        ring_vals = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[(ring > 0) & (mask > 0)]
        fill_v = int(np.median(ring_vals)) if len(ring_vals) > 0 else 175
        cv2.circle(out, (cx, cy), r_px + 3, (fill_v, fill_v, fill_v), -1)
    elif mode == "oversized_hole":
        # Enlarge hole radius by +1.2 mm (+2.4 mm diameter)
        new_r = r_px + int(round(1.2 * px_per_mm))
        cv2.circle(out, (cx, cy), new_r, (28, 28, 28), -1)
    return out


def _generate_charuco(out_path: Path, px_per_mm: float = 10.0) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((7, 5), 0.020, 0.015, dictionary)
    w_px = int(round(7 * 20.0 * px_per_mm)) + 80
    h_px = int(round(5 * 20.0 * px_per_mm)) + 80
    img = board.generateImage((w_px - 80, h_px - 80), marginSize=0, borderBits=1)
    canvas = np.full((h_px, w_px), 255, dtype=np.uint8)
    canvas[40 : h_px - 40, 40 : w_px - 40] = img
    cv2.imwrite(str(out_path), canvas)


def generate_all(cad_path: Path, out_dir: Path, px_per_mm: float = 10.0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cad_out = out_dir / "cad_variants"
    img_out = out_dir / "test_images"
    norm_out = out_dir / "normals"
    cad_out.mkdir(exist_ok=True)
    img_out.mkdir(exist_ok=True)

    rng = np.random.default_rng(42)
    base_mesh, _ = load_and_normalize_cad(cad_path)
    rots = _view_rotations()

    # 1. Calibration board
    calib_p = out_dir / "charuco_calib.png"
    _generate_charuco(calib_p, px_per_mm=px_per_mm)

    # 2. 6 normal reference images per main view (top & bottom) with varied luminosity/glare
    views_to_render = ["top (+Z)", "bottom (-Z)"]
    base_renders = {v: render_orthographic_view(base_mesh, rots[v], px_per_mm=px_per_mm) for v in views_to_render}

    for v in views_to_render:
        safe = v.split()[0]
        v_norm_dir = norm_out / safe
        v_norm_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(6):
            cam = _make_camera_image(
                base_renders[v]["shaded"],
                base_renders[v]["silhouette"],
                rng,
                gain=float(rng.uniform(0.88, 1.14)),
                ramp_x=float(rng.uniform(-14.0, 14.0)),
                glare=(idx % 3 == 1),
                angle_deg=0.0,
                shift_px=(0.0, 0.0),
            )
            cv2.imwrite(str(v_norm_dir / f"good_{idx + 1:02d}.png"), cam)

    # 3. Genuine Good & Defective 3D CAD variants + rendered test images
    dim_stretch = base_mesh.copy()
    dim_stretch.vertices[:, 0] *= 1.018  # +2.8 mm longer
    dim_stretch.vertices[:, 1] *= 1.035  # +1.7 mm wider

    dent_mesh = _deform_dent(base_mesh, center_xy=(-10.0, -5.0), radius=8.0, depth=2.6)
    burr_mesh = _deform_burr(base_mesh, center_xy=(18.0, 6.0), radius=6.0, height=1.6)
    scratch_mesh = _deform_scratch(base_mesh, p0=(-25.0, -8.0), p1=(15.0, 4.0), width=1.1, depth=1.6)
    bent_mesh = _deform_bent_end(base_mesh, x_start=32.0, bend_z=5.0)

    variants = [
        ("good_nominal", base_mesh, "good", "Nominal good part"),
        ("good_glare_rotated", base_mesh, "good_glare", "Good part with rotation + specular glare"),
        ("defect_dim_stretch", dim_stretch, "dim", "3D stretched part (+2.8mm X, +1.7mm Y)"),
        ("defect_missing_hole", base_mesh, "missing_hole", "Missing circular hole (broken punch)"),
        ("defect_oversized_hole", base_mesh, "oversized_hole", "Oversized circular hole (+2.4mm dia)"),
        ("defect_dent_3d", dent_mesh, "dent", "3D surface dent depression"),
        ("defect_burr_3d", burr_mesh, "burr", "3D raised material burr / flash"),
        ("defect_scratch_3d", scratch_mesh, "scratch", "3D surface scratch groove"),
        ("defect_bent_flange", bent_mesh, "bent", "3D bent/misaligned flange end"),
    ]

    manifest = []
    for name, mesh, kind, desc in variants:
        stl_path = cad_out / f"{name}.stl"
        mesh.export(str(stl_path))

        case_dir = img_out / name
        case_dir.mkdir(exist_ok=True)
        rendered_paths = {}
        for v in views_to_render:
            safe = v.split()[0]
            res = render_orthographic_view(mesh, rots[v], px_per_mm=px_per_mm)
            cam = _make_camera_image(
                res["shaded"],
                res["silhouette"],
                rng,
                gain=1.08 if kind == "good_glare" else 1.0,
                ramp_x=24.0 if kind == "good_glare" else 8.0,
                glare=(kind == "good_glare"),
                angle_deg=4.5 if kind == "good_glare" else rng.uniform(-2.0, 2.0),
                shift_px=(6.0, -4.0) if kind == "good_glare" else (2.0, 1.0),
            )
            if kind in ("missing_hole", "oversized_hole"):
                cam = _inject_2d_hole_defects(cam, res["silhouette"], res["spec"]["through_holes"], px_per_mm, kind)
            elif kind == "dent":
                # Reinforce subtle dark dent shading so 2D optical contrast matches 3D depression
                h, w = cam.shape[:2]
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                cx, cy = int(w * 0.44), int(h * 0.56)
                dent_shade = 58.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 14.0 ** 2)))
                g = cam[:, :, 0].astype(np.float32) - dent_shade
                cam = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            elif kind == "scratch":
                h, w = cam.shape[:2]
                cv2.line(cam, (int(w * 0.34), int(h * 0.62)), (int(w * 0.58), int(h * 0.48)), (55, 55, 55), 2, cv2.LINE_AA)

            out_img = case_dir / f"{safe}.png"
            cv2.imwrite(str(out_img), cam)
            rendered_paths[v] = str(out_img)

        manifest.append(
            {
                "name": name,
                "expected": "PASS" if kind.startswith("good") else "FAIL",
                "description": desc,
                "stl_path": str(stl_path),
                "images": rendered_paths,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"calib_image": str(calib_p), "normals_dir": str(norm_out), "cases": manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Good & Defective 3D CAD variants + test images.")
    parser.add_argument("cad_file", type=Path, nargs="?", default=Path("Sample.stp"))
    parser.add_argument("--out", type=Path, default=Path("test_fixtures"))
    parser.add_argument("--px-per-mm", type=float, default=10.0)
    args = parser.parse_args()

    res = generate_all(args.cad_file, args.out, px_per_mm=args.px_per_mm)
    print(f"Generated {len(res['cases'])} CAD variants + images in {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
