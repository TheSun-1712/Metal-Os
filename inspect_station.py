"""
inspect_station.py — Unified Two-Phase Production Station Runner

Phase 1 (setup): Locks mm/px from a ChArUco board, links CAD templates
(spec.json + *_mask.png), and pre-fits/caches Track B normal models per view.

Phase 2 (inspect): Runs Track A (dimensional metrology) + Track B (surface
defect detection) across one or more views from image files or a live camera,
aggregating a unified PASS/FAIL verdict, combined overlays, and qc_log.csv.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np

from defect_check import DefectDetector, _load_image, _resolve_normal_images
from geometry_3d import (
    align_point_clouds,
    cluster_defect_sites,
    compute_signed_deviation,
    inspect_gdt_features,
    load_3d_model,
)
from metrology_check import calibrate_charuco, inspect_metrology


def _safe_view_name(view: str) -> str:
    return view.split()[0].lower()


def setup_station(
    station_dir: str | Path,
    cad_dir: str | Path,
    normals_by_view: dict[str, Sequence[np.ndarray | str | Path] | str | Path],
    calib_image: np.ndarray | str | Path | None = None,
    mm_per_px: float | None = None,
    threshold: float = 1.0,
    calib_params: dict | None = None,
) -> dict[str, Any]:
    """Configure a production inspection station once per part/jig."""
    st_path = Path(station_dir)
    st_path.mkdir(parents=True, exist_ok=True)
    cad_path = Path(cad_dir)
    spec_path = cad_path / "spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"CAD spec.json not found: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    if calib_image is not None:
        calib_info = calibrate_charuco(calib_image, **(calib_params or {}))
        resolved_mm_per_px = float(calib_info["mm_per_px"])
    elif mm_per_px is not None:
        resolved_mm_per_px = float(mm_per_px)
        calib_info = {
            "mm_per_px": round(resolved_mm_per_px, 6),
            "px_per_mm": round(1.0 / resolved_mm_per_px, 6),
            "source": "explicit_mm_per_px",
        }
    else:
        raise ValueError("setup_station requires either calib_image or mm_per_px.")

    (st_path / "station_calib.json").write_text(json.dumps(calib_info, indent=2), encoding="utf-8")

    configured_views: dict[str, dict[str, Any]] = {}
    for view, normals_src in normals_by_view.items():
        if view not in spec.get("views", {}):
            raise ValueError(f"Unknown view '{view}' in {spec_path}")
        view_spec = spec["views"][view]
        px_per_mm = float(view_spec["px_per_mm"])
        safe = _safe_view_name(view)
        cad_mask = _load_image(cad_path / f"{safe}_mask.png")
        shaded_p = cad_path / f"{safe}_shaded.png"
        cad_shaded = _load_image(shaded_p) if shaded_p.exists() else None

        normals_list = _resolve_normal_images(normals_src)
        detector = DefectDetector(px_per_mm=px_per_mm, threshold=threshold, view=view)
        detector.fit(normals_list, cad_mask=cad_mask, cad_shaded=cad_shaded, align=True)
        model_path = st_path / f"{safe}_model.npz"
        detector.save_model(model_path)

        configured_views[view] = {
            "model_file": model_path.name,
            "num_normals_used": len(normals_list),
            "px_per_mm": px_per_mm,
        }

    config = {
        "cad_dir": str(cad_path.resolve()),
        "mm_per_px": resolved_mm_per_px,
        "default_threshold": float(threshold),
        "views": configured_views,
    }
    (st_path / "station_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def _combine_overlays(
    metro_overlay: np.ndarray,
    surf_overlay: np.ndarray,
    view: str,
    overall_status: str,
    max_delta_mm: float,
    surf_score: float,
) -> np.ndarray:
    """Place Track A and Track B overlays side-by-side with a unified banner."""
    h = max(metro_overlay.shape[0], surf_overlay.shape[0])

    def _pad_h(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        pad = np.full((h - img.shape[0], img.shape[1], 3), 20, dtype=np.uint8)
        return np.vstack([img, pad])

    left = _pad_h(metro_overlay)
    right = _pad_h(surf_overlay)
    divider = np.full((h, 4, 3), 80, dtype=np.uint8)
    body = np.hstack([left, divider, right])

    banner_h = 36
    banner_col = (0, 145, 40) if overall_status == "PASS" else (0, 0, 195)
    banner = np.full((banner_h, body.shape[1], 3), banner_col, dtype=np.uint8)
    txt = (
        f"{overall_status} | {view} | Track A max_delta={max_delta_mm:.2f}mm "
        f"| Track B score={surf_score:.2f}"
    )
    cv2.putText(banner, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, body])


def _append_qc_log(log_path: Path, row: dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "part_id",
        "mode",
        "status",
        "views_checked",
        "track_a_status",
        "track_b_status",
        "max_dim_delta_mm",
        "max_surface_score",
        "total_defects",
    ]
    write_header = not log_path.exists()
    if not write_header:
        with log_path.open("r", newline="", encoding="utf-8") as rf:
            reader = csv.DictReader(rf)
            existing_fields = reader.fieldnames or []
            if existing_fields != fields:
                old_rows = list(reader)
                with log_path.open("w", newline="", encoding="utf-8") as wf:
                    writer = csv.DictWriter(wf, fieldnames=fields)
                    writer.writeheader()
                    for r in old_rows:
                        writer.writerow({k: r.get(k, "") for k in fields})

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def _max_dim_delta(metro_res: dict[str, Any]) -> float:
    deltas = []
    od = metro_res.get("outer_dimensions", {})
    for k in ("delta_width_mm", "delta_height_mm"):
        if k in od:
            deltas.append(abs(float(od[k])))
    for h in metro_res.get("circular_holes", []):
        deltas.append(abs(float(h.get("delta_diameter_mm", 0.0))))
    for s in metro_res.get("obround_slots", []):
        deltas.extend([abs(float(s.get("delta_width_mm", 0.0))), abs(float(s.get("delta_height_mm", 0.0)))])
    for d in metro_res.get("hole_distances", []):
        val = d.get("delta_mm")
        if val is not None:
            deltas.append(abs(float(val)))
    return round(max(deltas) if deltas else 0.0, 3)


def inspect_views(
    station_dir: str | Path,
    images_by_view: dict[str, np.ndarray | str | Path],
    tolerance_mm: float = 0.5,
    threshold: float | None = None,
    out_dir: str | Path | None = None,
    part_id: str = "part",
    log_csv: bool = True,
    auto_scale: bool = False,
) -> dict[str, Any]:
    """Run Track A + Track B across all provided views using cached station assets."""
    st_path = Path(station_dir)
    cfg_path = st_path / "station_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Station not configured: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    cad_dir = Path(cfg["cad_dir"])
    mm_per_px = float(cfg["mm_per_px"])
    resolved_thr = float(threshold) if threshold is not None else float(cfg.get("default_threshold", 1.0))

    out_root = Path(out_dir) if out_dir is not None else (st_path / "runs" / part_id)
    out_root.mkdir(parents=True, exist_ok=True)

    view_reports: dict[str, dict[str, Any]] = {}
    all_a_pass = True
    all_b_pass = True
    max_delta_overall = 0.0
    max_score_overall = 0.0
    total_defects = 0

    for view, img_src in images_by_view.items():
        if view not in cfg["views"]:
            raise ValueError(f"View '{view}' is not configured in {cfg_path}")
        safe = _safe_view_name(view)
        raw_img = _load_image(img_src)

        a_overlay_p = out_root / f"{safe}_track_a.png"
        b_overlay_p = out_root / f"{safe}_track_b.png"
        comb_overlay_p = out_root / f"{safe}_combined.png"

        metro_res = inspect_metrology(
            image=raw_img,
            cad_dir=cad_dir,
            view=view,
            mm_per_px=mm_per_px,
            tolerance_mm=tolerance_mm,
            out_overlay=a_overlay_p,
            auto_scale=auto_scale,
        )

        detector = DefectDetector.load_model(st_path / cfg["views"][view]["model_file"], threshold=resolved_thr)
        surf_res = detector.predict(raw_img, align=True, save_overlay=b_overlay_p)

        view_pass = (metro_res["status"] == "PASS") and (surf_res["status"] == "PASS")
        view_status = "PASS" if view_pass else "FAIL"
        all_a_pass &= metro_res["status"] == "PASS"
        all_b_pass &= surf_res["status"] == "PASS"

        v_delta = _max_dim_delta(metro_res)
        v_score = float(surf_res["anomaly_score"])
        max_delta_overall = max(max_delta_overall, v_delta)
        max_score_overall = max(max_score_overall, v_score)
        total_defects += len(surf_res.get("defects", []))

        a_img = cv2.imread(str(a_overlay_p))
        b_img = cv2.imread(str(b_overlay_p))
        if a_img is not None and b_img is not None:
            comb = _combine_overlays(a_img, b_img, view, view_status, v_delta, v_score)
            cv2.imwrite(str(comb_overlay_p), comb)

        view_reports[view] = {
            "status": view_status,
            "track_a": metro_res,
            "track_b": surf_res,
            "combined_overlay": str(comb_overlay_p),
        }

    overall_status = "PASS" if (all_a_pass and all_b_pass and len(view_reports) > 0) else "FAIL"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {
        "timestamp": ts,
        "part_id": part_id,
        "status": overall_status,
        "track_a_status": "PASS" if all_a_pass else "FAIL",
        "track_b_status": "PASS" if all_b_pass else "FAIL",
        "tolerance_mm": float(tolerance_mm),
        "threshold": resolved_thr,
        "max_dim_delta_mm": max_delta_overall,
        "max_surface_score": round(max_score_overall, 3),
        "total_defects": total_defects,
        "views": view_reports,
    }

    (out_root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if log_csv:
        _append_qc_log(
            st_path / "qc_log.csv",
            {
                "timestamp": ts,
                "part_id": part_id,
                "mode": "2D_MULTIVIEW",
                "status": overall_status,
                "views_checked": ";".join(view_reports.keys()),
                "track_a_status": report["track_a_status"],
                "track_b_status": report["track_b_status"],
                "max_dim_delta_mm": max_delta_overall,
                "max_surface_score": report["max_surface_score"],
                "total_defects": total_defects,
            },
        )
    return report


def inspect_3d_part(
    ref_path: str | Path,
    test_path: str | Path,
    tolerance_mm: float = 0.25,
    num_samples: int = 35000,
    spec_path: str | Path | None = None,
    station_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    part_id: str = "part_3d",
    log_csv: bool = True,
) -> dict[str, Any]:
    """Run Track C (3D CAD vs Scan Metrology, GD&T, and Defect Clustering)."""
    ref_geo = load_3d_model(ref_path, num_samples=num_samples)
    test_geo = load_3d_model(test_path, num_samples=num_samples)

    spec = None
    if spec_path is not None and Path(spec_path).exists():
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))

    align_res = align_point_clouds(
        source_pts=test_geo.points,
        target_pts=ref_geo.points,
        source_normals=test_geo.point_normals,
        target_normals=ref_geo.point_normals,
    )
    metro_res = compute_signed_deviation(
        test_points=align_res.aligned_points,
        ref_points=ref_geo.points,
        ref_normals=ref_geo.point_normals,
        test_normals=align_res.aligned_normals,
        tolerance=tolerance_mm,
    )
    gdt_res = inspect_gdt_features(
        test_points=align_res.aligned_points,
        test_normals=align_res.aligned_normals,
        ref_dimensions=ref_geo.dimensions,
        spec=spec,
        ref_points=ref_geo.points,
        ref_normals=ref_geo.point_normals,
        dim_tol=max(tolerance_mm * 2.0, 0.50),
    )
    clusters = cluster_defect_sites(
        test_points=align_res.aligned_points,
        signed_deviations=metro_res.signed_deviations,
        tolerance=tolerance_mm,
        total_surface_area_mm2=ref_geo.surface_area_mm2 or 12000.0,
        spec=spec,
    )

    overall_pass = (metro_res.verdict == "PASS") and (gdt_res.overall_verdict == "PASS")
    overall_status = "PASS" if overall_pass else "FAIL"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = {
        "timestamp": ts,
        "part_id": part_id,
        "mode": "3D_SCAN",
        "status": overall_status,
        "reference_file": Path(ref_path).name,
        "test_file": Path(test_path).name,
        "tolerance_mm": float(tolerance_mm),
        "alignment": {
            "rmse_mm": round(float(align_res.rmse), 4),
            "iterations": int(align_res.iterations),
            "converged": bool(align_res.converged),
        },
        "metrology": {
            "verdict": metro_res.verdict,
            "max_deviation_mm": round(metro_res.max_deviation, 4),
            "max_positive_mm": round(metro_res.max_positive, 4),
            "max_negative_mm": round(metro_res.max_negative, 4),
            "rmse_mm": round(metro_res.rmse, 4),
            "mae_mm": round(metro_res.mae, 4),
            "defect_ratio_pct": round(metro_res.defect_ratio * 100.0, 3),
            "reasons": metro_res.verdict_reasons,
        },
        "gdt_verdict": gdt_res.overall_verdict,
        "gdt_features": [
            {
                "name": f.name,
                "nominal": f.nominal,
                "measured": f.measured,
                "deviation": f.deviation,
                "tolerance": f.tolerance,
                "unit": f.unit,
                "verdict": f.verdict,
            }
            for f in gdt_res.features
        ],
        "defect_clusters": [
            {
                "cluster_id": c.cluster_id,
                "defect_type": c.defect_type,
                "centroid_mm": [round(float(v), 3) for v in c.centroid_local],
                "peak_deviation_mm": round(c.peak_deviation, 3),
                "mean_deviation_mm": round(c.mean_deviation, 3),
                "point_count": c.point_count,
                "estimated_area_mm2": c.estimated_area_mm2,
            }
            for c in clusters
        ],
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "report_3d.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if log_csv and station_dir is not None:
        st_path = Path(station_dir)
        st_path.mkdir(parents=True, exist_ok=True)
        _append_qc_log(
            st_path / "qc_log.csv",
            {
                "timestamp": ts,
                "part_id": part_id,
                "mode": "3D_SCAN",
                "status": overall_status,
                "views_checked": "3D_FULL",
                "track_a_status": gdt_res.overall_verdict,
                "track_b_status": metro_res.verdict,
                "max_dim_delta_mm": round(metro_res.max_deviation, 3),
                "max_surface_score": round(metro_res.defect_ratio * 100.0, 2),
                "total_defects": len(clusters),
            },
        )
    return report


def _parse_kv_pairs(items: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected 'VIEW=PATH' format, got: {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = Path(v.strip())
    return out


def _capture_camera_views(camera_id: int, views: list[str]) -> dict[str, np.ndarray]:
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_id}")
    captured: dict[str, np.ndarray] = {}
    try:
        for view in views:
            print(f"Position part for view '{view}' and press SPACE (or 'q' to abort)...")
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Failed to read frame from camera.")
                disp = frame.copy()
                cv2.putText(
                    disp,
                    f"Align '{view}' - SPACE to capture, Q to quit",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 180),
                    2,
                )
                cv2.imshow("MetalOS Live Capture", disp)
                key = cv2.waitKey(20) & 0xFF
                if key == ord(" "):
                    captured[view] = frame
                    break
                if key in (ord("q"), 27):
                    raise RuntimeError("Camera capture aborted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return captured


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MetalOS Unified Production Station Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="One-time station calibration and normal model caching")
    p_setup.add_argument("--station", required=True, type=Path)
    p_setup.add_argument("--cad-dir", type=Path, default=Path("output/sample_views"))
    p_setup.add_argument("--calib-image", type=Path, default=None)
    p_setup.add_argument("--mm-per-px", type=float, default=None)
    p_setup.add_argument("--threshold", type=float, default=1.0)
    p_setup.add_argument("--normals", required=True, nargs="+", help="VIEW=DIR_OR_FILE pairs")

    p_insp = sub.add_parser("inspect", help="Run Track A + Track B on incoming part views")
    p_insp.add_argument("--station", required=True, type=Path)
    p_insp.add_argument("--images", nargs="*", default=[], help="VIEW=IMAGE_PATH pairs")
    p_insp.add_argument("--camera", type=int, default=None, help="OpenCV camera index for live capture")
    p_insp.add_argument("--part-id", type=str, default=None)
    p_insp.add_argument("--tolerance-mm", type=float, default=0.5)
    p_insp.add_argument("--threshold", type=float, default=None)
    p_insp.add_argument("--out-dir", type=Path, default=None)

    p_3d = sub.add_parser("inspect-3d", help="Run Track C (3D CAD vs Scan Metrology)")
    p_3d.add_argument("--ref", required=True, type=Path, help="Reference CAD (.stp/.stl)")
    p_3d.add_argument("--test", required=True, type=Path, help="Test 3D scan/model (.stp/.stl/.ply/.obj)")
    p_3d.add_argument("--spec", type=Path, default=None, help="Optional spec.json from cad_multiview.py")
    p_3d.add_argument("--station", type=Path, default=None, help="Optional station dir for qc_log.csv")
    p_3d.add_argument("--part-id", type=str, default=None)
    p_3d.add_argument("--tolerance-mm", type=float, default=0.25)
    p_3d.add_argument("--samples", type=int, default=35000)
    p_3d.add_argument("--out-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "inspect-3d":
            part_id = args.part_id or datetime.now(timezone.utc).strftime("part3d_%Y%m%d_%H%M%S")
            res = inspect_3d_part(
                ref_path=args.ref,
                test_path=args.test,
                tolerance_mm=args.tolerance_mm,
                num_samples=args.samples,
                spec_path=args.spec,
                station_dir=args.station,
                out_dir=args.out_dir,
                part_id=part_id,
            )
            print(json.dumps(res, indent=2))
            return 0 if res["status"] == "PASS" else 2

        if args.cmd == "setup":
            normals_map = _parse_kv_pairs(args.normals)
            res = setup_station(
                station_dir=args.station,
                cad_dir=args.cad_dir,
                normals_by_view=normals_map,
                calib_image=args.calib_image,
                mm_per_px=args.mm_per_px,
                threshold=args.threshold,
            )
            print(json.dumps(res, indent=2))
            return 0

        cfg = json.loads((args.station / "station_config.json").read_text(encoding="utf-8"))
        if args.camera is not None:
            images_map: dict[str, Any] = _capture_camera_views(args.camera, list(cfg["views"].keys()))
        elif args.images:
            images_map = _parse_kv_pairs(args.images)
        else:
            raise ValueError("Provide either --images VIEW=PATH ... or --camera <id>")

        part_id = args.part_id or datetime.now(timezone.utc).strftime("part_%Y%m%d_%H%M%S")
        res = inspect_views(
            station_dir=args.station,
            images_by_view=images_map,
            tolerance_mm=args.tolerance_mm,
            threshold=args.threshold,
            out_dir=args.out_dir,
            part_id=part_id,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
