"""
app.py — MetalOS Shop-Floor Visual Quality Inspection UI (Streamlit)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st

from cad_multiview import _view_rotations, build_overview_grid, load_and_normalize_cad, render_orthographic_view
from inspect_station import inspect_views, setup_station
from ui_3d_inspector import render_3d_inspection_tab

st.set_page_config(page_title="MetalOS — Automated Visual QC", layout="wide")
st.title("MetalOS — Automated Visual & 3D Quality Inspection")
st.caption("Track A: 2D Dimensional Metrology | Track B: Few-Shot Surface QC | Track C: 3D CAD Explorer & Scan Metrology")

STATION_DIR = Path("stations/active_station")
DEFAULT_CAD_DIR = Path("output/sample_views")
FIXTURES_DIR = Path("test_fixtures")


def _decode_upload(uploaded_file) -> np.ndarray:
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {uploaded_file.name}")
    return img


def _build_cad_views_from_upload(uploaded_cad, out_dir: Path, px_per_mm: float = 10.0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_cad.name).suffix or ".stp"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_cad.getvalue())
        tmp_path = Path(tmp.name)
    try:
        mesh, meta = load_and_normalize_cad(tmp_path)
        meta["source_file"] = uploaded_cad.name
        views_spec = {}
        view_results = {}
        for name, rot in _view_rotations().items():
            safe = name.split()[0]
            res = render_orthographic_view(mesh, rot, px_per_mm=px_per_mm)
            view_results[name] = res
            views_spec[name] = res["spec"]
            cv2.imwrite(str(out_dir / f"{safe}_mask.png"), res["silhouette"])
            cv2.imwrite(str(out_dir / f"{safe}_shaded.png"), res["shaded"])
            cv2.imwrite(str(out_dir / f"{safe}_contours.png"), res["contour_overlay"])
        build_overview_grid(view_results, out_dir / "overview_6views.png")
        (out_dir / "spec.json").write_text(json.dumps({"part": meta, "views": views_spec}, indent=2), encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_dir


with st.sidebar:
    st.header("1. Station Setup")
    cad_mode = st.radio("CAD Reference", ["Use Sample.stp (output/sample_views)", "Upload .stp / .stl"])
    cad_dir = DEFAULT_CAD_DIR
    if cad_mode == "Upload .stp / .stl":
        up_cad = st.file_uploader("Upload CAD (.stp, .step, .stl)", type=["stp", "step", "stl"])
        if up_cad is not None and st.button("Extract CAD Views"):
            with st.spinner("Tessellating CAD & extracting 6 views..."):
                cad_dir = _build_cad_views_from_upload(up_cad, Path("stations/uploaded_cad_views"))
            st.success("CAD views extracted!")

    st.subheader("Calibration")
    calib_upload = st.file_uploader("ChArUco Board Photo (optional)", type=["png", "jpg", "jpeg"])
    default_mm_px = 0.10
    mm_per_px_input = st.number_input("Fallback mm/px (if no ChArUco photo)", min_value=0.001, max_value=5.0, value=default_mm_px, step=0.01, format="%.4f")

    st.subheader("Normal Reference Images (1..10)")
    top_normals_up = st.file_uploader("Top (+Z) good images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    bot_normals_up = st.file_uploader("Bottom (-Z) good images (optional)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)

    st.header("2. Tolerances")
    tolerance_mm = st.slider("Dimensional Tolerance (± mm)", min_value=0.05, max_value=2.0, value=0.50, step=0.05)
    surf_threshold = st.slider("Surface Defect Threshold", min_value=0.4, max_value=2.5, value=1.00, step=0.05)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("Setup Station", type="primary", use_container_width=True):
            normals_map = {}
            if top_normals_up:
                normals_map["top (+Z)"] = [_decode_upload(f) for f in top_normals_up[:10]]
            if bot_normals_up:
                normals_map["bottom (-Z)"] = [_decode_upload(f) for f in bot_normals_up[:10]]
            if not normals_map:
                st.error("Upload at least 1 good image (or click 'Use Test Fixtures').")
            else:
                calib_arr = _decode_upload(calib_upload) if calib_upload is not None else None
                setup_station(
                    station_dir=STATION_DIR,
                    cad_dir=cad_dir,
                    normals_by_view=normals_map,
                    calib_image=calib_arr,
                    mm_per_px=None if calib_arr is not None else mm_per_px_input,
                    threshold=surf_threshold,
                )
                st.success("Station calibrated & cached!")

    with col_s2:
        if st.button("Use Test Fixtures", use_container_width=True):
            if not (FIXTURES_DIR / "normals" / "top").exists():
                st.error("Run `python generate_cad_variants.py` first.")
            else:
                normals_map = {"top (+Z)": FIXTURES_DIR / "normals" / "top"}
                if (FIXTURES_DIR / "normals" / "bottom").exists():
                    normals_map["bottom (-Z)"] = FIXTURES_DIR / "normals" / "bottom"
                calib_p = FIXTURES_DIR / "charuco_calib.png"
                setup_station(
                    station_dir=STATION_DIR,
                    cad_dir=DEFAULT_CAD_DIR,
                    normals_by_view=normals_map,
                    calib_image=calib_p if calib_p.exists() else None,
                    mm_per_px=None if calib_p.exists() else 0.1,
                    threshold=surf_threshold,
                )
                st.success("Loaded test fixtures!")


tab_inspect, tab_3d, tab_log = st.tabs([
    "2D Multi-View Inspection (Track A + B)",
    "3D CAD Explorer & Scan Metrology (Track C)",
    "QC Audit Log",
])

with tab_inspect:
    station_ready = (STATION_DIR / "station_config.json").exists()
    if not station_ready:
        st.info("Configure the station in the sidebar first (upload good images or click **Use Test Fixtures**).")
    else:
        cfg = json.loads((STATION_DIR / "station_config.json").read_text(encoding="utf-8"))
        configured_views = list(cfg["views"].keys())
        st.caption(f"Active Station: `{len(configured_views)}` views ({', '.join(configured_views)}) | Scale: `{cfg['mm_per_px']:.5f} mm/px`")

        src_mode = st.radio("Test Part Source", ["Upload Part Images", "Pick Generated Good/Defect Variant"], horizontal=True)
        images_to_check: dict[str, np.ndarray | Path] = {}
        part_id = "uploaded_part"

        if src_mode == "Upload Part Images":
            cols = st.columns(len(configured_views))
            for col, v in zip(cols, configured_views):
                with col:
                    up = st.file_uploader(f"Upload {v} image", type=["png", "jpg", "jpeg"], key=f"up_{v}")
                    if up is not None:
                        images_to_check[v] = _decode_upload(up)
            part_id = st.text_input("Part ID / Serial", value="MAH-PART-001")
        else:
            manifest_p = FIXTURES_DIR / "manifest.json"
            if not manifest_p.exists():
                st.warning("No `test_fixtures/manifest.json` found. Run `python generate_cad_variants.py`.")
            else:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                labels = [f"{m['name']} — {m['description']} (expected: {m['expected']})" for m in manifest]
                idx = st.selectbox("Select CAD Variant", range(len(labels)), format_func=lambda i: labels[i])
                chosen = manifest[idx]
                part_id = chosen["name"]
                for v in configured_views:
                    if v in chosen["images"]:
                        images_to_check[v] = Path(chosen["images"][v])

        if st.button("Run Multi-View Inspection", type="primary") and images_to_check:
            with st.spinner("Running Track A (Metrology) + Track B (Surface QC)..."):
                report = inspect_views(
                    station_dir=STATION_DIR,
                    images_by_view=images_to_check,
                    tolerance_mm=tolerance_mm,
                    threshold=surf_threshold,
                    part_id=part_id,
                )

            if report["status"] == "PASS":
                st.success(f"OVERALL VERDICT: PASS | Max Dim Delta: {report['max_dim_delta_mm']:.2f} mm | Max Surface Score: {report['max_surface_score']:.2f}")
            else:
                st.error(f"OVERALL VERDICT: FAIL | Track A: {report['track_a_status']} | Track B: {report['track_b_status']} | Defects: {report['total_defects']}")

            for v, v_rep in report["views"].items():
                st.subheader(f"View: {v} — {v_rep['status']}")
                comb_p = Path(v_rep["combined_overlay"])
                if comb_p.exists():
                    st.image(str(comb_p), caption=f"{v}: Track A Metrology (Left) | Track B Surface Heatmap (Right)", use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Track A — Dimensional Measurements (mm)**")
                    ta = v_rep["track_a"]
                    rows = []
                    od = ta.get("outer_dimensions", {})
                    for dim_key, label in (("width", "Outer Width"), ("height", "Outer Height")):
                        if dim_key in od:
                            d = od[dim_key]
                            rows.append({
                                "Feature": label,
                                "Nominal (mm)": d.get("nominal_mm", "-"),
                                "Measured (mm)": d.get("measured_mm", "-"),
                                "Delta (mm)": d.get("delta_mm", "-"),
                                "Status": "PASS" if d.get("pass", True) else "FAIL",
                            })
                    for h in ta.get("circular_holes", []):
                        rows.append({
                            "Feature": f"Hole #{h['id']}",
                            "Nominal (mm)": h.get("nominal_diameter_mm", "-"),
                            "Measured (mm)": h.get("measured_diameter_mm", "-"),
                            "Delta (mm)": h.get("delta_mm", "-"),
                            "Status": "PASS" if h.get("pass", True) else "FAIL",
                        })
                    for s in ta.get("obround_slots", []):
                        rows.append({
                            "Feature": f"Slot #{s['id']} L",
                            "Nominal (mm)": s.get("nominal_length_mm", "-"),
                            "Measured (mm)": s.get("measured_length_mm", "-"),
                            "Delta (mm)": s.get("delta_length_mm", "-"),
                            "Status": "PASS" if s.get("pass", True) else "FAIL",
                        })
                        rows.append({
                            "Feature": f"Slot #{s['id']} W",
                            "Nominal (mm)": s.get("nominal_width_mm", "-"),
                            "Measured (mm)": s.get("measured_width_mm", "-"),
                            "Delta (mm)": s.get("delta_width_mm", "-"),
                            "Status": "PASS" if s.get("pass", True) else "FAIL",
                        })
                    for mh in ta.get("missing_holes", []):
                        rows.append({"Feature": f"Missing Hole #{mh['id']}", "Nominal (mm)": mh.get("nominal_diameter_mm", "-"), "Measured (mm)": 0.0, "Delta (mm)": "-", "Status": "FAIL"})
                    st.dataframe(rows, use_container_width=True, hide_index=True)

                with c2:
                    st.markdown("**Track B — Surface Defects**")
                    tb = v_rep["track_b"]
                    if tb["defects"]:
                        st.dataframe(tb["defects"], use_container_width=True, hide_index=True)
                    else:
                        st.info("No surface defects detected.")

with tab_3d:
    render_3d_inspection_tab(
        default_cad_path=Path("Sample.stp"),
        cad_views_dir=DEFAULT_CAD_DIR,
        fixtures_dir=FIXTURES_DIR,
        station_dir=STATION_DIR,
    )

with tab_log:
    log_p = STATION_DIR / "qc_log.csv"
    if log_p.exists():
        import csv
        with log_p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.download_button("Download QC Log (CSV)", log_p.read_text(encoding="utf-8"), file_name="qc_log.csv", mime="text/csv")
    else:
        st.info("No inspections logged yet.")
