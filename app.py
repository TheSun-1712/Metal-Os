"""
app.py — MetalOS Unified Shop-Floor Visual & 3D Quality Inspection UI (Streamlit)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st

from cad_multiview import (
    _view_rotations,
    build_overview_grid,
    load_and_normalize_cad,
    render_orthographic_view,
)
from inspect_station import inspect_views, setup_station
from part_segmentation import decode_image_bytes, isolate_part_grayscale
from ui_3d_inspector import render_3d_cad_explorer, run_and_render_3d_inspection

st.set_page_config(
    page_title="MetalOS — Automated visual & 3D quality inspection",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

STATION_DIR = Path("stations/active_station")
DEFAULT_CAD_PATH = Path("Sample.stp")
DEFAULT_CAD_DIR = Path("output/sample_views")
FIXTURES_DIR = Path("test_fixtures")


def _decode_upload(uploaded_file) -> np.ndarray:
    return decode_image_bytes(uploaded_file.getvalue())


def _decode_part_upload(uploaded_file) -> np.ndarray:
    """Decode an uploaded part photo, convert to grayscale, and strip background."""
    bgr = _decode_upload(uploaded_file)
    clean_gray, _ = isolate_part_grayscale(bgr)
    return clean_gray


def _make_grayscale_thumbnail(
    img: np.ndarray, max_width: int = 220, max_height: int = 150
) -> np.ndarray:
    """Resize a grayscale image proportionally so it fits inside a compact preview box."""
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 1.0:
        return img
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


@st.dialog("Grayscale preview — original size", width="large", icon=":material/zoom_in:")
def _show_original_grayscale_dialog(view_name: str, img: np.ndarray) -> None:
    """Display the full-resolution isolated grayscale image in a modal dialog."""
    h, w = img.shape[:2]
    st.caption(f"**{view_name}** — {w}×{h} px (original size)")
    st.image(
        img,
        width="content",
        alt=f"Full-size isolated grayscale image for {view_name} ({w} by {h} pixels)",
    )


def _fill_remaining_cad_views(normals_map: dict, cad_dir: Path) -> dict:
    """Ensure all 6 CAD faces are configured by falling back to CAD shaded views."""
    spec_p = cad_dir / "spec.json"
    if not spec_p.exists():
        return normals_map
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    out = dict(normals_map)
    for view_name in spec.get("views", {}).keys():
        if view_name not in out:
            safe = view_name.split()[0]
            shaded_p = cad_dir / f"{safe}_shaded.png"
            if shaded_p.exists():
                out[view_name] = [shaded_p]
    return out


def _render_view_reasoning(view: str, v_rep: dict, tol_2d: float) -> None:
    """Render a plain-English reasoning and verification summary for one inspected view."""
    ta = v_rep["track_a"]
    tb = v_rep["track_b"]
    ta_align = ta.get("alignment", {})
    tb_align = tb.get("alignment", {})
    ta_iou = float(ta_align.get("iou", 0.0))
    tb_iou = float(tb_align.get("iou", 0.0))

    reasons: list[str] = []
    # 1. Alignment & camera scale check
    od = ta.get("outer_dimensions", {})
    w_info = od.get("width", {})
    h_info = od.get("height", {})
    dw = float(w_info.get("delta_mm", 0.0))
    dh = float(h_info.get("delta_mm", 0.0))
    nom_w = float(w_info.get("nominal_mm", 1.0)) or 1.0
    nom_h = float(h_info.get("nominal_mm", 1.0)) or 1.0
    if ta_iou < 0.80 and tb_iou >= 0.85:
        reasons.append(
            f"**Scale / camera height mismatch**: Silhouette shape aligns well (`Track B IoU = {tb_iou:.2f}`), "
            f"but fixed-scale metrology (`Track A IoU = {ta_iou:.2f}`) measured `{dw:+.1f} mm` ({100*dw/nom_w:+.0f}%) width "
            f"and `{dh:+.1f} mm` ({100*dh/nom_h:+.0f}%) height. Calibrate `mm/px` in **1. Setup & 3D CAD** at this exact camera distance."
        )
    elif ta_iou < 0.75:
        reasons.append(
            f"**Low silhouette alignment** (`IoU = {ta_iou:.2f}`): Part pose, perspective tilt, or wrong face selected for `{view}`."
        )
    else:
        reasons.append(f"**Alignment**: Good CAD-to-part silhouette match (`IoU = {max(ta_iou, tb_iou):.2f}`).")

    # 2. Track A dimensional reasoning
    failing = ta.get("failing_features", [])
    if failing:
        reasons.append(f"**Dimensional metrology (FAIL, tol ±{tol_2d:.2f} mm)**: " + "; ".join(failing[:6]) + (f" (+{len(failing)-6} more)" if len(failing) > 6 else ""))
    else:
        reasons.append(f"**Dimensional metrology (PASS)**: Outer dimensions and all matched holes are within `±{tol_2d:.2f} mm`.")

    # 3. Track B surface reasoning
    defects = tb.get("defects", [])
    if not defects:
        reasons.append(f"**Surface QC (PASS)**: Max anomaly score `{tb['anomaly_score']:.2f}` is below threshold `{tb['threshold']:.2f}`.")
    else:
        counts: dict[str, int] = {}
        for d in defects:
            t = d.get("type", "defect")
            counts[t] = counts.get(t, 0) + 1
        summary_str = ", ".join(f"{cnt} {t}" for t, cnt in sorted(counts.items()))
        reasons.append(
            f"**Surface QC (FAIL)**: {len(defects)} region(s) flagged ({summary_str}); "
            f"peak score `{tb['anomaly_score']:.2f}` vs threshold `{tb['threshold']:.2f}`. "
            f"Top distinct regions are numbered `#1..` on the right overlay."
        )
        if len(defects) >= 25 and int(tb.get("num_normals_used", 1)) <= 1:
            reasons.append(
                "**Baseline note**: Many distributed flags with a 1-image/CAD-shaded baseline usually mean a coating, texture, or lighting difference "
                "(e.g. black coated part vs. smooth gray CAD render). Upload 1–10 good photos of this face in **1. Setup & 3D CAD** for accurate surface QC."
            )

    with st.container(border=True):
        st.markdown("**Verdict reasoning & verification**")
        for r in reasons:
            st.markdown(f"- {r}")


def _build_cad_views_from_file(cad_path: Path, out_dir: Path, px_per_mm: float = 10.0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh, meta = load_and_normalize_cad(cad_path)
    meta["source_file"] = cad_path.name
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
    (out_dir / "spec.json").write_text(
        json.dumps({"part": meta, "views": views_spec}, indent=2),
        encoding="utf-8",
    )
    return out_dir


# Initialize session state in one place
if "page" not in st.session_state:
    st.session_state["page"] = "1. Setup & 3D CAD"
if "ref_cad_path" not in st.session_state:
    st.session_state["ref_cad_path"] = str(DEFAULT_CAD_PATH)
if "cad_dir" not in st.session_state:
    st.session_state["cad_dir"] = str(DEFAULT_CAD_DIR)
if "tolerance_mm" not in st.session_state:
    st.session_state["tolerance_mm"] = 0.50
if "surf_threshold" not in st.session_state:
    st.session_state["surf_threshold"] = 1.00
if "tol_3d_mm" not in st.session_state:
    st.session_state["tol_3d_mm"] = 0.25

station_ready = (STATION_DIR / "station_config.json").exists()
station_cfg = (
    json.loads((STATION_DIR / "station_config.json").read_text(encoding="utf-8"))
    if station_ready
    else None
)

# Header bar with live status badges
hdr_left, hdr_right = st.columns([3, 2], vertical_alignment="center")
with hdr_left:
    st.title("MetalOS quality inspection", icon=":material/precision_manufacturing:")
    st.caption("CAD-guided 2D camera metrology, few-shot surface QC, and 3D scan-to-CAD inspection")
with hdr_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        if station_cfg is not None:
            st.badge("Station ready", icon=":material/check_circle:", color="green")
            st.badge(f"{station_cfg['mm_per_px']:.4f} mm/px", icon=":material/straighten:", color="blue")
        else:
            st.badge("Setup needed", icon=":material/pending:", color="orange")
        st.badge(Path(st.session_state["ref_cad_path"]).name, icon=":material/view_in_ar:", color="gray")

PAGES = [
    "1. Setup & 3D CAD",
    "2. Inspect part",
    "3. Audit log",
]
selected_page = st.segmented_control(
    "Workflow step",
    PAGES,
    default=st.session_state["page"],
    label_visibility="collapsed",
    width="stretch",
)
if selected_page is None:
    selected_page = st.session_state["page"]
st.session_state["page"] = selected_page


# =============================================================================
# PAGE 1: SETUP & 3D CAD BLUEPRINT
# =============================================================================
if selected_page == "1. Setup & 3D CAD":
    left_col, right_col = st.columns([1.05, 1.75], gap="medium")

    with left_col:
        with st.container(border=True):
            st.subheader("1. Reference CAD", icon=":material/view_in_ar:")
            cad_choice = st.segmented_control(
                "CAD source",
                ["Default (Sample.stp)", "Upload custom CAD"],
                default="Default (Sample.stp)",
                key="setup_cad_choice",
            ) or "Default (Sample.stp)"

            if cad_choice == "Upload custom CAD":
                up_cad = st.file_uploader(
                    "Upload .stp, .step, or .stl file",
                    type=["stp", "step", "stl"],
                    key="setup_up_cad",
                )
                if up_cad is not None:
                    up_dir = Path("stations/uploaded_cad")
                    up_dir.mkdir(parents=True, exist_ok=True)
                    saved_cad = up_dir / up_cad.name
                    saved_cad.write_bytes(up_cad.getvalue())
                    st.session_state["ref_cad_path"] = str(saved_cad)

                    if st.button("Extract 6-view blueprint", icon=":material/grid_view:", type="primary", width="stretch"):
                        with st.spinner("Normalizing 3D CAD and rendering 6 views..."):
                            cad_dir = _build_cad_views_from_file(saved_cad, Path("stations/uploaded_cad_views"))
                            st.session_state["cad_dir"] = str(cad_dir)
                        st.toast("6-view CAD blueprint generated", icon=":material/check:")
            else:
                st.session_state["ref_cad_path"] = str(DEFAULT_CAD_PATH)
                st.session_state["cad_dir"] = str(DEFAULT_CAD_DIR)

            overview_img = Path(st.session_state["cad_dir"]) / "overview_6views.png"
            if overview_img.exists():
                with st.expander("Preview 6-view orthographic blueprint", icon=":material/grid_view:"):
                    st.image(
                        str(overview_img),
                        alt="Six-view orthographic projection generated from the CAD model",
                        width="stretch",
                    )

        with st.container(border=True):
            st.subheader("2. Camera ruler & good parts", icon=":material/photo_camera:")
            calib_upload = st.file_uploader(
                "ChArUco calibration photo (optional)",
                type=["png", "jpg", "jpeg"],
                key="setup_calib_up",
                help="One photo of the 7x5 ChArUco board locks the exact mm/pixel scale.",
            )
            mm_per_px_input = st.number_input(
                "Fallback scale (mm/px)",
                min_value=0.001,
                max_value=5.0,
                value=0.10,
                step=0.01,
                format="%.4f",
                disabled=calib_upload is not None,
            )

            ALL_VIEWS = list(_view_rotations().keys())
            normals_uploads: dict[str, list] = {}
            n_col1, n_col2 = st.columns(2)
            for idx_v, v_name in enumerate(ALL_VIEWS[:2]):
                with (n_col1 if idx_v == 0 else n_col2):
                    normals_uploads[v_name] = st.file_uploader(
                        f"{v_name} good photos (1–10)",
                        type=["png", "jpg", "jpeg"],
                        accept_multiple_files=True,
                        key=f"setup_normals_{v_name.split()[0]}",
                    )
            with st.expander("Side faces good photos (optional — all 6 faces)", icon=":material/view_in_ar:"):
                s_col1, s_col2 = st.columns(2)
                for idx_v, v_name in enumerate(ALL_VIEWS[2:]):
                    with (s_col1 if idx_v % 2 == 0 else s_col2):
                        normals_uploads[v_name] = st.file_uploader(
                            f"{v_name} good photos (1–10)",
                            type=["png", "jpg", "jpeg"],
                            accept_multiple_files=True,
                            key=f"setup_normals_{v_name.split()[0]}",
                        )

            with st.expander("Tolerances & sensitivity", icon=":material/tune:"):
                st.session_state["tolerance_mm"] = st.slider(
                    "2D dimensional tolerance (± mm)",
                    0.05, 2.0, float(st.session_state["tolerance_mm"]), 0.05,
                )
                st.session_state["surf_threshold"] = st.slider(
                    "2D surface defect sensitivity",
                    0.4, 2.5, float(st.session_state["surf_threshold"]), 0.05,
                )
                st.session_state["tol_3d_mm"] = st.slider(
                    "3D surface deviation tolerance (± mm)",
                    0.05, 1.0, float(st.session_state["tol_3d_mm"]), 0.05,
                )

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Save & calibrate", icon=":material/save:", type="primary", width="stretch"):
                    normals_map = {
                        v_name: [_decode_part_upload(f) for f in files[:10]]
                        for v_name, files in normals_uploads.items()
                        if files
                    }
                    if not normals_map:
                        st.error("Upload at least 1 good photo or use demo fixtures.", icon=":material/error:")
                    else:
                        cad_dir_p = Path(st.session_state["cad_dir"])
                        normals_map = _fill_remaining_cad_views(normals_map, cad_dir_p)
                        calib_arr = _decode_upload(calib_upload) if calib_upload is not None else None
                        with st.spinner("Calibrating camera scale and building 6-face normal models..."):
                            setup_station(
                                station_dir=STATION_DIR,
                                cad_dir=cad_dir_p,
                                normals_by_view=normals_map,
                                calib_image=calib_arr,
                                mm_per_px=None if calib_arr is not None else mm_per_px_input,
                                threshold=float(st.session_state["surf_threshold"]),
                            )
                        st.toast("Station calibrated and saved (all 6 faces)", icon=":material/check_circle:")
                        st.rerun()
            with b2:
                if st.button("Load demo fixtures", icon=":material/bolt:", width="stretch"):
                    if not (FIXTURES_DIR / "normals" / "top").exists():
                        st.error("Run `python generate_cad_variants.py` first.", icon=":material/error:")
                    else:
                        cad_dir_p = Path(st.session_state["cad_dir"])
                        normals_map = {"top (+Z)": FIXTURES_DIR / "normals" / "top"}
                        if (FIXTURES_DIR / "normals" / "bottom").exists():
                            normals_map["bottom (-Z)"] = FIXTURES_DIR / "normals" / "bottom"
                        normals_map = _fill_remaining_cad_views(normals_map, cad_dir_p)
                        calib_p = FIXTURES_DIR / "charuco_calib.png"
                        with st.spinner("Loading demo calibration and 6-face normal models..."):
                            setup_station(
                                station_dir=STATION_DIR,
                                cad_dir=cad_dir_p,
                                normals_by_view=normals_map,
                                calib_image=calib_p if calib_p.exists() else None,
                                mm_per_px=None if calib_p.exists() else 0.10,
                                threshold=float(st.session_state["surf_threshold"]),
                            )
                        st.toast("Demo station loaded (all 6 faces)", icon=":material/check_circle:")
                        st.rerun()

            if station_ready:
                if st.button("Proceed to inspect part", icon=":material/arrow_forward:", width="stretch"):
                    st.session_state["page"] = "2. Inspect part"
                    st.rerun()

    with right_col:
        with st.container(border=True):
            st.subheader("Interactive 3D CAD explorer", icon=":material/3d_rotation:")
            render_3d_cad_explorer(Path(st.session_state["ref_cad_path"]), key_prefix="page1_cad")


# =============================================================================
# PAGE 2: INSPECT PART (2D CAMERA + 3D SCAN)
# =============================================================================
elif selected_page == "2. Inspect part":
    ref_cad_path = Path(st.session_state["ref_cad_path"])
    spec_path = Path(st.session_state["cad_dir"]) / "spec.json"

    with st.container(border=True):
        c_mode, c_src = st.columns([1.3, 1.0])
        with c_mode:
            insp_mode = st.segmented_control(
                "Inspection mode",
                ["Combined 2D + 3D", "2D camera only", "3D scan only"],
                default="Combined 2D + 3D",
            ) or "Combined 2D + 3D"
        with c_src:
            src_mode = st.segmented_control(
                "Part source",
                ["Demo variants", "Upload part files"],
                default="Demo variants",
            ) or "Demo variants"

        need_2d = insp_mode != "3D scan only"
        need_3d = insp_mode != "2D camera only"

        if need_2d and not station_ready:
            st.warning(
                "Complete **1. Setup & 3D CAD** first (or click **Load demo fixtures**) to enable 2D camera inspection.",
                icon=":material/warning:",
            )

        images_to_check: dict[str, np.ndarray | Path] = {}
        test_3d_path: Path | None = None
        part_id = "PART-001"

        if src_mode == "Demo variants":
            manifest_p = FIXTURES_DIR / "manifest.json"
            if not manifest_p.exists():
                st.warning("No `test_fixtures/manifest.json` found. Run `python generate_cad_variants.py`.")
            else:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                labels = [f"{m['name']} — {m['description']} ({m['expected']})" for m in manifest]
                idx = st.selectbox("Select test variant", range(len(labels)), format_func=lambda i: labels[i])
                chosen = manifest[idx]
                part_id = chosen["name"]

                if need_2d and station_cfg is not None:
                    for v in station_cfg["views"].keys():
                        if v in chosen["images"]:
                            images_to_check[v] = Path(chosen["images"][v])

                if need_3d and chosen.get("stl_path") and Path(chosen["stl_path"]).exists():
                    test_3d_path = Path(chosen["stl_path"])
        else:
            part_id = st.text_input("Part ID / serial number", value="MAH-PART-001")
            up_cols = st.columns(3 if (need_2d and need_3d) else 2)
            col_idx = 0
            if need_2d and station_cfg is not None:
                for v in station_cfg["views"].keys():
                    with up_cols[col_idx % len(up_cols)]:
                        up = st.file_uploader(f"2D photo ({v})", type=["png", "jpg", "jpeg"], key=f"insp_2d_{v}")
                        if up is not None:
                            images_to_check[v] = _decode_part_upload(up)
                    col_idx += 1
            if need_3d:
                with up_cols[col_idx % len(up_cols)]:
                    up_3d = st.file_uploader(
                        "3D scan (.stl, .ply, .obj, .stp)",
                        type=["stl", "ply", "obj", "stp", "step"],
                        key="insp_3d_up",
                    )
                    if up_3d is not None:
                        tmp_3d = Path(tempfile.gettempdir()) / f"metalos_test_{up_3d.name}"
                        tmp_3d.write_bytes(up_3d.getvalue())
                        test_3d_path = tmp_3d

            if need_2d and images_to_check:
                with st.expander(
                    "Preview extracted grayscale parts (background removed & glare suppressed)",
                    icon=":material/auto_fix_high:",
                ):
                    st.caption("Click **View original** on any thumbnail to inspect it at full resolution.")
                    preview_grid = st.grid("auto", min_column_width=200, gap="small", border=True)
                    for pv, pimg in images_to_check.items():
                        h, w = pimg.shape[:2]
                        thumb = _make_grayscale_thumbnail(pimg)
                        with preview_grid.cell():
                            with st.container(horizontal_alignment="center"):
                                st.image(
                                    thumb,
                                    width="content",
                                    alt=f"Compact thumbnail of isolated grayscale {pv} view ({w} by {h} pixels)",
                                )
                            st.caption(f"**{pv}** · {w}×{h} px")
                            st.space("stretch")
                            if st.button(
                                "View original",
                                key=f"gray_preview_full_{pv}",
                                icon=":material/open_in_full:",
                                width="stretch",
                            ):
                                _show_original_grayscale_dialog(pv, pimg)

        with st.expander("Adjust inspection tolerances", icon=":material/tune:"):
            t1, t2, t3 = st.columns(3)
            with t1:
                tol_2d = st.slider("2D tolerance (± mm)", 0.05, 2.0, float(st.session_state["tolerance_mm"]), 0.05)
            with t2:
                surf_thr = st.slider("2D surface sensitivity", 0.4, 2.5, float(st.session_state["surf_threshold"]), 0.05)
            with t3:
                tol_3d = st.slider("3D tolerance (± mm)", 0.05, 1.0, float(st.session_state["tol_3d_mm"]), 0.05)
            auto_scale_2d = st.checkbox(
                "Auto-fit camera scale to CAD (for uncalibrated phone photos)",
                value=(src_mode == "Upload part files"),
                help="Rescales uncalibrated 2D uploads isotropically to match CAD area while still checking aspect ratio, bends, and holes.",
            )

        can_run = (not need_2d or (station_ready and bool(images_to_check))) and (not need_3d or test_3d_path is not None)
        run_clicked = st.button(
            "Run inspection",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=not can_run,
        )

    if run_clicked:
        rep_2d = None
        rep_3d = None

        if need_2d and station_ready and images_to_check:
            with st.spinner("Running 2D dimensional metrology and surface defect inspection..."):
                rep_2d = inspect_views(
                    station_dir=STATION_DIR,
                    images_by_view=images_to_check,
                    tolerance_mm=tol_2d,
                    threshold=surf_thr,
                    part_id=part_id,
                    auto_scale=auto_scale_2d,
                )

        if need_3d and test_3d_path is not None:
            with st.container(border=True):
                st.subheader("3D scan-to-CAD metrology", icon=":material/3d_rotation:")
                with st.spinner("Aligning 3D scan and computing signed surface deviation..."):
                    rep_3d = run_and_render_3d_inspection(
                        ref_cad_path=ref_cad_path,
                        test_3d_path=test_3d_path,
                        spec_path=spec_path if spec_path.exists() else None,
                        station_dir=STATION_DIR,
                        part_id=part_id,
                        tolerance_mm=tol_3d,
                        render_mesh=True,
                        log_csv=True,
                    )

        statuses = [r["status"] for r in (rep_2d, rep_3d) if r is not None]
        overall = "PASS" if statuses and all(s == "PASS" for s in statuses) else "FAIL"
        if overall == "PASS":
            st.success(f"Part `{part_id}` passed all enabled checks.", title="Overall verdict: PASS", icon=":material/check_circle:")
        else:
            st.error(f"Part `{part_id}` failed one or more quality checks.", title="Overall verdict: FAIL", icon=":material/error:")

        if rep_2d is not None:
            with st.container(border=True):
                st.subheader("2D camera inspection", icon=":material/photo_camera:")
                view_names = list(rep_2d["views"].keys())
                tab_labels = [
                    f"{vn} — {rep_2d['views'][vn]['status']}"
                    for vn in view_names
                ]
                view_tabs = st.tabs(tab_labels)
                for vtab, v in zip(view_tabs, view_names):
                    with vtab:
                        v_rep = rep_2d["views"][v]
                        badge_col = "green" if v_rep["status"] == "PASS" else "red"
                        st.markdown(f"**View `{v}`** :{badge_col}-badge[{v_rep['status']}]")

                        ta = v_rep["track_a"]
                        tb = v_rep["track_b"]
                        safe_v = v.split()[0].lower()
                        comb_p = Path(v_rep["combined_overlay"])
                        ta_p = comb_p.parent / f"{safe_v}_track_a.png"
                        tb_p = Path(tb["overlay_path"]) if tb.get("overlay_path") else (comb_p.parent / f"{safe_v}_track_b.png")

                        _render_view_reasoning(v, v_rep, tol_2d)

                        dim_tab, def_tab = st.tabs([
                            f"Dimensional metrology ({ta['status']})",
                            f"Visual defects ({tb['status']})",
                        ])

                        with dim_tab:
                            if ta_p.exists():
                                st.image(str(ta_p), caption="Track A — Dimensional metrology", width="stretch")
                            elif comb_p.exists():
                                st.image(str(comb_p), width="stretch")

                            st.markdown("**Dimensional measurements (mm)**")
                            rows = []
                            od = ta.get("outer_dimensions", {})
                            for dim_key, label in (("width", "Outer width"), ("height", "Outer height")):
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
                                rows.append({
                                    "Feature": f"Missing hole #{mh['id']}",
                                    "Nominal (mm)": mh.get("nominal_diameter_mm", None),
                                    "Measured (mm)": 0.0,
                                    "Delta (mm)": None,
                                    "Status": "FAIL",
                                })
                            st.dataframe(rows, width="stretch", hide_index=True)

                        with def_tab:
                            if tb_p.exists():
                                st.image(str(tb_p), caption="Track B — Visual defects & anomaly heatmap", width="stretch")
                            elif comb_p.exists():
                                st.image(str(comb_p), width="stretch")

                            st.markdown("**Top surface defects (ranked)**")
                            if tb["defects"]:
                                surf_rows = [
                                    {
                                        "#": idx + 1,
                                        "Type": d.get("type", "defect"),
                                        "Score": d.get("score", 0.0),
                                        "Area (mm²)": d.get("area_mm2", 0.0),
                                        "Center (mm)": (
                                            ", ".join(f"{val:.1f}" for val in d.get("center_mm", []))
                                            if isinstance(d.get("center_mm"), (list, tuple))
                                            else str(d.get("center_mm", ""))
                                        ),
                                    }
                                    for idx, d in enumerate(tb["defects"][:25])
                                ]
                                st.dataframe(surf_rows, width="stretch", hide_index=True)
                                if len(tb["defects"]) > 25:
                                    st.caption(f"Showing top 25 of {len(tb['defects'])} detected regions.")
                            else:
                                st.caption("No surface defects detected.")


# =============================================================================
# PAGE 3: AUDIT LOG
# =============================================================================
else:
    log_p = STATION_DIR / "qc_log.csv"
    with st.container(border=True):
        st.subheader("QC audit log", icon=":material/history:")
        if log_p.exists():
            with log_p.open("r", encoding="utf-8") as f:
                raw_rows = list(csv.DictReader(f))
            rows = [{k: v for k, v in r.items() if k is not None} for r in raw_rows]
            total = len(rows)
            passes = sum(1 for r in rows if r.get("status") == "PASS")
            m1, m2, m3 = st.columns(3)
            m1.metric("Total inspections", total, border=True)
            m2.metric("Passed", passes, border=True)
            m3.metric("Failed", total - passes, border=True)

            st.dataframe(rows, width="stretch", hide_index=True)
            st.download_button(
                "Download QC log (CSV)",
                log_p.read_text(encoding="utf-8"),
                file_name="qc_log.csv",
                mime="text/csv",
                icon=":material/download:",
            )
        else:
            st.info("No inspections logged yet. Run an inspection in **2. Inspect part** first.", icon=":material/info:")
