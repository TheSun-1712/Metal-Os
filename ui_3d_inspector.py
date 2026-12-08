"""
ui_3d_inspector.py — Interactive 3D CAD Explorer & Scan Metrology Tab (Track C).

Provides:
1. Free 3D CAD Model Explorer: 360° Plotly orbit, material shading, wireframe,
   camera presets, and X/Y/Z cross-section slicing for any .stp/.stl/.obj/.ply.
2. 3D Defect Metrology & Heatmap: 6-DoF ICP alignment, signed surface deviation
   heatmap, spec-driven GD&T table, and 3D defect cluster profiling.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import cKDTree
import streamlit as st

from geometry_3d import (
    GeometryData,
    align_point_clouds,
    cluster_defect_sites,
    compute_signed_deviation,
    inspect_gdt_features,
    load_3d_model,
)
from inspect_station import inspect_3d_part


@st.cache_resource(show_spinner="Loading Reference 3D CAD...")
def _load_cached_ref_geo(cad_path_str: str, num_samples: int = 35000) -> GeometryData:
    return load_3d_model(cad_path_str, num_samples=num_samples, normalize_obb=True)


def _mesh3d_figure(
    geo: GeometryData,
    color: str = "#cbd5e1",
    show_wireframe: bool = False,
    show_solid: bool = True,
    slice_axis: str | None = None,
    slice_pct: int = 50,
    cam_eye: dict | None = None,
) -> go.Figure:
    verts = geo.vertices
    faces = geo.faces
    fig = go.Figure()

    if faces is None or len(faces) == 0:
        fig.add_trace(
            go.Scatter3d(
                x=geo.points[:, 0],
                y=geo.points[:, 1],
                z=geo.points[:, 2],
                mode="markers",
                marker=dict(size=2, color=color),
                name="Point Cloud",
            )
        )
    else:
        kept_faces = faces
        if slice_axis is not None:
            ax_idx = {"X": 0, "Y": 1, "Z": 2}[slice_axis]
            v_min, v_max = float(verts[:, ax_idx].min()), float(verts[:, ax_idx].max())
            cut_val = v_min + (v_max - v_min) * (slice_pct / 100.0)
            tri_centroids = verts[faces, ax_idx].mean(axis=1)
            kept_faces = faces[tri_centroids <= cut_val]

        if show_solid and len(kept_faces) > 0:
            fig.add_trace(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=kept_faces[:, 0],
                    j=kept_faces[:, 1],
                    k=kept_faces[:, 2],
                    color=color,
                    opacity=1.0,
                    flatshading=False,
                    lighting=dict(ambient=0.45, diffuse=0.8, specular=0.45, roughness=0.35),
                    name="CAD Surface",
                )
            )

        if show_wireframe and len(kept_faces) > 0:
            step = max(1, len(kept_faces) // 4500)
            wf = kept_faces[::step]
            tri_v = verts[wf]
            xe = np.column_stack([tri_v[:, 0, 0], tri_v[:, 1, 0], tri_v[:, 2, 0], tri_v[:, 0, 0], np.full(len(wf), np.nan)]).ravel()
            ye = np.column_stack([tri_v[:, 0, 1], tri_v[:, 1, 1], tri_v[:, 2, 1], tri_v[:, 0, 1], np.full(len(wf), np.nan)]).ravel()
            ze = np.column_stack([tri_v[:, 0, 2], tri_v[:, 1, 2], tri_v[:, 2, 2], tri_v[:, 0, 2], np.full(len(wf), np.nan)]).ravel()
            fig.add_trace(
                go.Scatter3d(
                    x=xe,
                    y=ye,
                    z=ze,
                    mode="lines",
                    line=dict(color="#38bdf8", width=1.2),
                    name="Wireframe",
                )
            )

    fig.update_layout(
        scene=dict(
            aspectmode="data",
            bgcolor="#0b1120",
            xaxis=dict(title="X (mm)", gridcolor="#1e293b", zerolinecolor="#334155"),
            yaxis=dict(title="Y (mm)", gridcolor="#1e293b", zerolinecolor="#334155"),
            zaxis=dict(title="Z (mm)", gridcolor="#1e293b", zerolinecolor="#334155"),
            camera=dict(eye=cam_eye or dict(x=1.6, y=1.6, z=1.2)),
        ),
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=560,
        showlegend=False,
    )
    return fig


def _deviation_heatmap_figure(
    ref_geo: GeometryData,
    aligned_pts: np.ndarray,
    signed_devs: np.ndarray,
    tolerance_mm: float,
    render_mesh: bool = True,
) -> go.Figure:
    cmax = max(tolerance_mm * 2.5, 0.5)
    colorscale = [
        [0.0, "#2563eb"],   # deep negative (dent)
        [0.35, "#38bdf8"],  # mild negative
        [0.5, "#22c55e"],   # nominal (0 mm)
        [0.65, "#facc15"],  # mild positive
        [1.0, "#ef4444"],   # high positive (burr/warp)
    ]

    fig = go.Figure()
    if render_mesh and ref_geo.faces is not None and len(ref_geo.faces) > 0:
        tree = cKDTree(aligned_pts)
        _, idxs = tree.query(ref_geo.vertices, k=1)
        vert_devs = np.clip(signed_devs[idxs], -cmax, cmax)
        fig.add_trace(
            go.Mesh3d(
                x=ref_geo.vertices[:, 0],
                y=ref_geo.vertices[:, 1],
                z=ref_geo.vertices[:, 2],
                i=ref_geo.faces[:, 0],
                j=ref_geo.faces[:, 1],
                k=ref_geo.faces[:, 2],
                intensity=vert_devs,
                colorscale=colorscale,
                cmin=-cmax,
                cmax=cmax,
                colorbar=dict(title="Signed Dev (mm)", thickness=16),
                flatshading=False,
                name="Deviation Mesh",
            )
        )
    else:
        step = max(1, len(aligned_pts) // 25000)
        pts = aligned_pts[::step]
        devs = np.clip(signed_devs[::step], -cmax, cmax)
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(
                    size=2.4,
                    color=devs,
                    colorscale=colorscale,
                    cmin=-cmax,
                    cmax=cmax,
                    colorbar=dict(title="Signed Dev (mm)", thickness=16),
                ),
                name="Deviation Cloud",
            )
        )

    fig.update_layout(
        scene=dict(
            aspectmode="data",
            bgcolor="#0b1120",
            xaxis=dict(title="X (mm)", gridcolor="#1e293b"),
            yaxis=dict(title="Y (mm)", gridcolor="#1e293b"),
            zaxis=dict(title="Z (mm)", gridcolor="#1e293b"),
        ),
        paper_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=560,
    )
    return fig


def render_3d_inspection_tab(
    default_cad_path: Path = Path("Sample.stp"),
    cad_views_dir: Path = Path("output/sample_views"),
    fixtures_dir: Path = Path("test_fixtures"),
    station_dir: Path = Path("stations/active_station"),
) -> None:
    """Render the unified 3D CAD Explorer & Scan Metrology tab."""
    st.subheader("3D CAD Explorer & Scan-to-CAD Metrology (Track C)")

    c_ref, c_mode = st.columns([2, 2])
    with c_ref:
        ref_choice = st.radio(
            "Reference CAD Authority",
            [f"Default ({default_cad_path.name})", "Upload Custom 3D CAD (.stp/.stl)"],
            horizontal=True,
            key="ref_3d_mode",
        )
        ref_path = default_cad_path
        if ref_choice != f"Default ({default_cad_path.name})":
            up_ref = st.file_uploader("Upload Reference CAD", type=["stp", "step", "stl", "obj", "ply"], key="up_ref_3d")
            if up_ref is not None:
                tmp_ref = Path(tempfile.gettempdir()) / f"metalos_ref_{up_ref.name}"
                tmp_ref.write_bytes(up_ref.getvalue())
                ref_path = tmp_ref

    with c_mode:
        mode_3d = st.radio(
            "3D Workspace Mode",
            ["Free 3D CAD Model Explorer", "3D Scan Metrology & Heatmap"],
            horizontal=True,
            key="workspace_3d_mode",
        )

    if not ref_path.exists():
        st.warning(f"Reference CAD not found: `{ref_path}`")
        return

    ref_geo = _load_cached_ref_geo(str(ref_path.resolve()))
    spec_p = cad_views_dir / "spec.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.exists() else None

    if mode_3d == "Free 3D CAD Model Explorer":
        col_ctrl, col_view = st.columns([1, 3])
        with col_ctrl:
            finish = st.selectbox(
                "Surface Material",
                ["Titanium Silver", "Aero Blue", "Industrial Slate", "Brass Gold"],
                key="cad_finish_3d",
            )
            color_map = {
                "Titanium Silver": "#cbd5e1",
                "Aero Blue": "#38bdf8",
                "Industrial Slate": "#64748b",
                "Brass Gold": "#f59e0b",
            }
            render_style = st.radio(
                "Render Style",
                ["Solid Shaded", "Wireframe", "Solid + Wireframe"],
                key="cad_style_3d",
            )
            enable_slice = st.checkbox("Cross-Section Slicer", value=False, key="slice_3d_en")
            slice_axis = None
            slice_pct = 50
            if enable_slice:
                slice_axis = st.selectbox("Cut Axis", ["X", "Y", "Z"], key="slice_3d_ax")
                slice_pct = st.slider("Cut Position (%)", 5, 95, 50, key="slice_3d_pct")

            cam_preset = st.selectbox(
                "Camera Angle",
                ["Isometric", "Top (+Z)", "Front (+Y)", "Side (+X)"],
                key="cam_3d_preset",
            )
            cam_map = {
                "Isometric": dict(x=1.6, y=1.6, z=1.2),
                "Top (+Z)": dict(x=0.0, y=0.01, z=2.2),
                "Front (+Y)": dict(x=0.0, y=2.2, z=0.05),
                "Side (+X)": dict(x=2.2, y=0.0, z=0.05),
            }
            dx, dy, dz = ref_geo.dimensions
            st.metric("OBB Dimensions (mm)", f"{dx:.1f} x {dy:.1f} x {dz:.1f}")
            st.caption(f"Vertices: `{len(ref_geo.vertices):,}` | Faces: `{len(ref_geo.faces) if ref_geo.faces is not None else 0:,}`")

        with col_view:
            fig = _mesh3d_figure(
                ref_geo,
                color=color_map[finish],
                show_wireframe=render_style in ("Wireframe", "Solid + Wireframe"),
                show_solid=render_style in ("Solid Shaded", "Solid + Wireframe"),
                slice_axis=slice_axis,
                slice_pct=slice_pct,
                cam_eye=cam_map[cam_preset],
            )
            st.plotly_chart(fig, use_container_width=True)
        return

    # Mode 2: 3D Scan Metrology & Heatmap
    col_left, col_right = st.columns([1, 2])
    with col_left:
        test_src = st.radio(
            "Test 3D Model Source",
            ["Generated CAD Variant (.stl)", "Upload 3D Scan (.stp/.stl/.ply/.obj)"],
            key="test_src_3d",
        )
        test_path: Path | None = None
        part_id = "part_3d"

        if test_src == "Generated CAD Variant (.stl)":
            stl_dir = fixtures_dir / "cad_variants"
            stls = sorted(stl_dir.glob("*.stl")) if stl_dir.exists() else []
            if not stls:
                st.warning("No `.stl` variants found. Run `python generate_cad_variants.py`.")
            else:
                chosen_stl = st.selectbox("Select 3D Variant", stls, format_func=lambda p: p.name, key="stl_pick_3d")
                test_path = chosen_stl
                part_id = chosen_stl.stem
        else:
            up_test = st.file_uploader("Upload Test 3D Scan", type=["stp", "step", "stl", "ply", "obj"], key="up_test_3d")
            if up_test is not None:
                tmp_test = Path(tempfile.gettempdir()) / f"metalos_test_{up_test.name}"
                tmp_test.write_bytes(up_test.getvalue())
                test_path = tmp_test
                part_id = Path(up_test.name).stem

        tol_3d = st.slider("3D Surface Tolerance (± mm)", 0.05, 1.00, 0.25, 0.05, key="tol_3d_slider")
        heatmap_style = st.radio("Heatmap Style", ["Solid Surface Mesh", "Point Cloud"], key="hm_style_3d")
        log_to_station = st.checkbox("Log 3D Result to Station QC Log", value=True, key="log_3d_chk")
        run_btn = st.button("Run 3D Scan Inspection", type="primary", use_container_width=True, disabled=test_path is None)

    if run_btn and test_path is not None:
        with st.spinner("Aligning 3D models (PCA + Huber ICP) & computing signed deviation..."):
            test_geo = load_3d_model(test_path, num_samples=35000, normalize_obb=True)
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
                tolerance=tol_3d,
            )
            gdt_res = inspect_gdt_features(
                test_points=align_res.aligned_points,
                test_normals=align_res.aligned_normals,
                ref_dimensions=ref_geo.dimensions,
                spec=spec,
                ref_points=ref_geo.points,
                ref_normals=ref_geo.point_normals,
                dim_tol=max(tol_3d * 2.0, 0.50),
            )
            clusters = cluster_defect_sites(
                test_points=align_res.aligned_points,
                signed_deviations=metro_res.signed_deviations,
                tolerance=tol_3d,
                total_surface_area_mm2=ref_geo.surface_area_mm2 or 12000.0,
                spec=spec,
            )
            report_3d = inspect_3d_part(
                ref_path=ref_path,
                test_path=test_path,
                tolerance_mm=tol_3d,
                num_samples=35000,
                spec_path=spec_p if spec_p.exists() else None,
                station_dir=station_dir if log_to_station else None,
                part_id=part_id,
                log_csv=log_to_station,
            )

        with col_right:
            if report_3d["status"] == "PASS":
                st.success(f"3D VERDICT: PASS | Max Dev: {metro_res.max_deviation:.3f} mm | RMSE: {metro_res.rmse:.3f} mm | GD&T: {gdt_res.overall_verdict}")
            else:
                st.error(f"3D VERDICT: FAIL | Max Dev: {metro_res.max_deviation:.3f} mm | Out-of-Tol Area: {metro_res.defect_ratio * 100:.2f}% | Clusters: {len(clusters)}")

            fig_hm = _deviation_heatmap_figure(
                ref_geo=ref_geo,
                aligned_pts=align_res.aligned_points,
                signed_devs=metro_res.signed_deviations,
                tolerance_mm=tol_3d,
                render_mesh=(heatmap_style == "Solid Surface Mesh"),
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak Deviation", f"{metro_res.max_deviation:.3f} mm")
        k2.metric("Peak Excess (+)", f"{metro_res.max_positive:+.3f} mm")
        k3.metric("Peak Deficit (-)", f"{metro_res.max_negative:+.3f} mm")
        k4.metric("Surface RMSE", f"{metro_res.rmse:.4f} mm")

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**GD&T Feature Checks**")
            if gdt_res.features:
                st.dataframe(report_3d["gdt_features"], use_container_width=True, hide_index=True)
            else:
                st.info("No GD&T features extracted.")
        with t_col2:
            st.markdown("**3D Clustered Defect Sites**")
            if report_3d["defect_clusters"]:
                st.dataframe(report_3d["defect_clusters"], use_container_width=True, hide_index=True)
            else:
                st.info("No out-of-tolerance 3D defect clusters detected.")
