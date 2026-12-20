"""
ui_3d_inspector.py — Interactive 3D CAD Explorer & 3D Scan Metrology Components.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


@st.cache_resource(show_spinner="Loading 3D CAD geometry...")
def load_cached_ref_geo(cad_path_str: str, num_samples: int = 35000) -> GeometryData:
    return load_3d_model(cad_path_str, num_samples=num_samples, normalize_obb=True)


def _mesh3d_figure(
    geo: GeometryData,
    color: str = "#cbd5e1",
    show_wireframe: bool = False,
    show_solid: bool = True,
    slice_axis: str | None = None,
    slice_pct: int = 50,
    cam_eye: dict | None = None,
    height: int = 440,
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
                name="Point cloud",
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
                    name="CAD surface",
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
        margin=dict(l=0, r=0, t=6, b=0),
        height=height,
        showlegend=False,
    )
    return fig


def _deviation_heatmap_figure(
    ref_geo: GeometryData,
    aligned_pts: np.ndarray,
    signed_devs: np.ndarray,
    tolerance_mm: float,
    render_mesh: bool = True,
    height: int = 480,
) -> go.Figure:
    cmax = max(tolerance_mm * 2.5, 0.5)
    colorscale = [
        [0.0, "#2563eb"],
        [0.35, "#38bdf8"],
        [0.5, "#22c55e"],
        [0.65, "#facc15"],
        [1.0, "#ef4444"],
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
                colorbar=dict(title="Deviation (mm)", thickness=14),
                flatshading=False,
                name="Deviation mesh",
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
                    colorbar=dict(title="Deviation (mm)", thickness=14),
                ),
                name="Deviation cloud",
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
        margin=dict(l=0, r=0, t=6, b=0),
        height=height,
    )
    return fig


def render_3d_cad_explorer(cad_path: Path, key_prefix: str = "setup") -> None:
    """Render a clean, interactive 3D CAD preview card."""
    if not cad_path.exists():
        st.warning(f"CAD file not found: `{cad_path}`", icon=":material/warning:")
        return

    ref_geo = load_cached_ref_geo(str(cad_path.resolve()))
    dx, dy, dz = ref_geo.dimensions

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Length (X)", f"{dx:.2f} mm", border=True)
    m2.metric("Width (Y)", f"{dy:.2f} mm", border=True)
    m3.metric("Thickness (Z)", f"{dz:.2f} mm", border=True)
    m4.metric("Triangles", f"{len(ref_geo.faces) if ref_geo.faces is not None else 0:,}", border=True)

    c_style, c_cam, c_mat = st.columns([1.4, 1.3, 1.0])
    with c_style:
        render_style = st.segmented_control(
            "Display style",
            ["Solid", "Wireframe", "Both"],
            default="Solid",
            key=f"{key_prefix}_style",
        ) or "Solid"
    with c_cam:
        cam_preset = st.segmented_control(
            "Camera angle",
            ["Iso", "Top", "Front", "Side"],
            default="Iso",
            key=f"{key_prefix}_cam",
        ) or "Iso"
    with c_mat:
        finish = st.selectbox(
            "Surface finish",
            ["Titanium", "Aero blue", "Slate", "Brass"],
            key=f"{key_prefix}_finish",
        )

    color_map = {
        "Titanium": "#cbd5e1",
        "Aero blue": "#38bdf8",
        "Slate": "#64748b",
        "Brass": "#f59e0b",
    }
    cam_map = {
        "Iso": dict(x=1.6, y=1.6, z=1.2),
        "Top": dict(x=0.0, y=0.01, z=2.2),
        "Front": dict(x=0.0, y=2.2, z=0.05),
        "Side": dict(x=2.2, y=0.0, z=0.05),
    }

    fig = _mesh3d_figure(
        ref_geo,
        color=color_map[finish],
        show_wireframe=render_style in ("Wireframe", "Both"),
        show_solid=render_style in ("Solid", "Both"),
        cam_eye=cam_map[cam_preset],
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Cross-section slicer", icon=":material/content_cut:"):
        s1, s2, s3 = st.columns([1, 1, 2], vertical_alignment="bottom")
        with s1:
            enable_slice = st.toggle("Enable slice", value=False, key=f"{key_prefix}_slice")
        with s2:
            slice_axis = st.segmented_control("Axis", ["X", "Y", "Z"], default="X", key=f"{key_prefix}_slice_ax", disabled=not enable_slice) or "X"
        with s3:
            slice_pct = st.slider("Cut position (%)", 5, 95, 50, key=f"{key_prefix}_slice_pct", disabled=not enable_slice)
        if enable_slice:
            sliced_fig = _mesh3d_figure(
                ref_geo,
                color=color_map[finish],
                show_wireframe=render_style in ("Wireframe", "Both"),
                show_solid=render_style in ("Solid", "Both"),
                slice_axis=slice_axis,
                slice_pct=slice_pct,
                cam_eye=cam_map[cam_preset],
                height=380,
            )
            st.plotly_chart(sliced_fig, width="stretch")


def run_and_render_3d_inspection(
    ref_cad_path: Path,
    test_3d_path: Path,
    spec_path: Path | None,
    station_dir: Path | None,
    part_id: str,
    tolerance_mm: float = 0.25,
    render_mesh: bool = True,
    log_csv: bool = True,
) -> dict[str, Any]:
    """Execute 3D scan-to-CAD alignment, deviation heatmap, GD&T, and clustering."""
    ref_geo = load_cached_ref_geo(str(ref_cad_path.resolve()))
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path and spec_path.exists() else None

    test_geo = load_3d_model(test_3d_path, num_samples=35000, normalize_obb=True)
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

    report_3d = inspect_3d_part(
        ref_path=ref_cad_path,
        test_path=test_3d_path,
        tolerance_mm=tolerance_mm,
        num_samples=35000,
        spec_path=spec_path,
        station_dir=station_dir if log_csv else None,
        part_id=part_id,
        log_csv=log_csv,
    )

    if report_3d["status"] == "PASS":
        st.success(
            f"Max deviation {metro_res.max_deviation:.3f} mm · Surface RMSE {metro_res.rmse:.4f} mm · GD&T {gdt_res.overall_verdict}",
            title="3D scan verdict: PASS",
            icon=":material/check_circle:",
        )
    else:
        st.error(
            f"Max deviation {metro_res.max_deviation:.3f} mm · Out-of-tolerance area {metro_res.defect_ratio * 100:.2f}% · {len(clusters)} defect site(s)",
            title="3D scan verdict: FAIL",
            icon=":material/error:",
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Peak deviation", f"{metro_res.max_deviation:.3f} mm", border=True)
    k2.metric("Peak excess (+)", f"{metro_res.max_positive:+.3f} mm", border=True)
    k3.metric("Peak deficit (-)", f"{metro_res.max_negative:+.3f} mm", border=True)
    k4.metric("Surface RMSE", f"{metro_res.rmse:.4f} mm", border=True)

    fig_hm = _deviation_heatmap_figure(
        ref_geo=ref_geo,
        aligned_pts=align_res.aligned_points,
        signed_devs=metro_res.signed_deviations,
        tolerance_mm=tolerance_mm,
        render_mesh=render_mesh,
    )
    st.plotly_chart(fig_hm, width="stretch")
    st.caption("Color key: Green = within tolerance · Blue = dent/deficit · Yellow/Red = raised burr/excess or warp.")

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("**3D GD&T feature checks**")
        if report_3d["gdt_features"]:
            st.dataframe(report_3d["gdt_features"], width="stretch", hide_index=True)
        else:
            st.caption("No GD&T features extracted.")
    with t_col2:
        st.markdown("**3D clustered defect sites**")
        if report_3d["defect_clusters"]:
            cluster_rows = [
                {
                    "ID": c["cluster_id"],
                    "Type": c["defect_type"],
                    "Center (mm)": ", ".join(f"{v:.1f}" for v in c["centroid_mm"]),
                    "Peak dev (mm)": c["peak_deviation_mm"],
                    "Mean dev (mm)": c["mean_deviation_mm"],
                    "Area (mm²)": c["estimated_area_mm2"],
                }
                for c in report_3d["defect_clusters"]
            ]
            st.dataframe(cluster_rows, width="stretch", hide_index=True)
        else:
            st.caption("No out-of-tolerance 3D defect clusters detected.")

    return report_3d
