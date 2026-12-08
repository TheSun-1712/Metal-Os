"""
geometry_3d — 3D CAD Metrology, 6-DoF Alignment, Signed Surface Deviation,
GD&T Feature Verification, and Spatial Defect Clustering.
"""

from .alignment import AlignmentResult, align_meshes, align_point_clouds
from .clustering import DefectCluster, cluster_defect_sites
from .comparator import MetrologyResult, compute_signed_deviation
from .gdt_inspector import FeatureCheck, GDTResult, inspect_gdt_features
from .mesh_loader import GeometryData, load_3d_model

__all__ = [
    "GeometryData",
    "load_3d_model",
    "AlignmentResult",
    "align_point_clouds",
    "align_meshes",
    "MetrologyResult",
    "compute_signed_deviation",
    "DefectCluster",
    "cluster_defect_sites",
    "FeatureCheck",
    "GDTResult",
    "inspect_gdt_features",
]
