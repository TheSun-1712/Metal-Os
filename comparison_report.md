# MetalOS Branch Comparison Report: `origin/main` vs. `charan`

> **Git Reference Note:** In this repository, `origin/main` (`047f2a9 madeit3d`) holds the upstream `main` implementation, while `charan` (`5aa32df charancommits`) holds your implementation (local `main` and `master` also currently point to `5aa32df`). This report compares **`origin/main` (`047f2a9`)** against **`charan` (`5aa32df`)**.

---

## 1. Executive Summary

Both branches aim to build an **automated visual quality inspection system** for manufactured parts and share the exact same reference CAD part (`0101BA302380N_010 XYZ.stp` on `origin/main`, renamed `Sample.stp` on `charan`). However, they take **fundamentally different engineering approaches**:

- **`origin/main` (`047f2a9`)** is a **heavyweight, GPU-accelerated 2D Deep Learning + Direct 3D Scan Metrology** platform. It pairs an **Anomalib/PyTorch PatchCore** 2D anomaly detector (trained on the Real-IAD `toothbrush` dataset for RTX 5060 `sm_120`) with a **3D-to-3D CAD vs. Mesh/Point-Cloud** comparator (`gmsh`/OpenCASCADE + PCA + Huber Point-to-Plane ICP + DBSCAN + GD&T + Plotly 3D viewer).
- **`charan` (`5aa32df`)** is a **lightweight, offline, CPU-only, CAD-guided 2D Computer Vision & Few-Shot Metrology** pipeline. It bridges the 3D CAD file to **standard 2D shop-floor cameras** by projecting the STEP/STL into 6 canonical orthographic views (`cad_multiview.py`), calibrating scale with a ChArUco board, running sub-pixel SE(2) 2D dimensional metrology (`metrology_check.py`), and detecting surface defects from **1–10 normal images** using illumination- and glare-invariant classical CV (`defect_check.py`).

| Dimension | `origin/main` (`047f2a9`) | `charan` (`5aa32df`) |
| :--- | :--- | :--- |
| **Core Paradigm** | 2D Deep Learning (Anomalib) + 3D-to-3D Scan Metrology | CAD-to-2D Orthographic Projection + Classical 2D Metrology & Few-Shot CV |
| **Inspection Sensor Required** | 2D RGB camera (toothbrushes) **or** 3D scanner (`.stl/.obj/.ply`) for CAD part | Standard 2D camera + optional ChArUco calibration target |
| **Compute & Hardware** | NVIDIA GPU (RTX 5060 `sm_120`, CUDA 12.8; ~10.47 GB peak VRAM in baseline logs) | CPU-only, offline, zero GPU or pretrained weights required |
| **Normal Samples Needed** | 1,225 OK images (2D Real-IAD PatchCore) / 0 images (3D CAD-only) | 1–10 OK images (strictly enforced in `DefectDetector.fit`) |
| **Part Generalization** | 2D tied to `toothbrush`; 3D GD&T/clustering hardcoded to `0101BA302380N_010 XYZ.stp` | Part-agnostic (OBB normalization + dynamic `spec.json` feature extraction) |
| **True 3D Depth / Z-Warp** | Yes (signed 3D point-to-plane deviation in `mm`) | Indirect (2D silhouette shifts + shaded surface intensity depressions) |
| **Code Footprint** | 70+ files (`scripts/`, `configs/`, `results/`, `samples_3d/` incl. large `.stl`) | 5 focused Python modules + `tests/test_metalos.py` + `output/sample_views/` |

---

## 2. Detailed Analysis of `origin/main` (`047f2a9`)

### 2.1 Architecture & Commit Evolution
`origin/main` evolved across four commits:
1. `00e5d61` — Initial 2D Anomalib automated visual inspection pipeline (Real-IAD `toothbrush`, 5-view `C1..C5`).
2. `98ec17a` — Streamlit dashboard with 5x Microscope Zoom and GPU inference engine (`scripts/inference_engine.py`).
3. `f073a23` — Resolution-adaptive scaling and Out-of-Distribution (OOD) alerts.
4. `047f2a9` — `madeit3d`: Added `scripts/geometry_3d/`, `scripts/inspect_3d.py`, `scripts/ui_3d_inspector.py`, and `samples_3d/` to compare 3D models directly against `0101BA302380N_010 XYZ.stp`.

### 2.2 Track 1: 2D Deep Learning Anomaly Detection
- **Stack:** Anomalib 2.7.0, PyTorch 2.11.0+cu128, custom GPU `KCenterGreedy` coreset monkey-patch (`scripts/utils.py`).
- **Dataset & Training:** Configured in `configs/pipeline_config.yaml` for Real-IAD `toothbrush` (`1,225` OK train, `3,780` test across `508` parts and `5` viewpoints `C1..C5`).
- **Methods:** Benchmarks PatchCore (`resnet18` / `wide_resnet50_2`), PaDiM, and EfficientAD, plus 512×512 sliding-window tiling over 1024×1024 images (`scripts/tiling_eval.py`).
- **Observed Benchmark Metrics (`results/baseline_toothbrush_512_resnet18.json`):** `image_AUROC: 0.8534`, `image_F1Score: 0.8197`, `pixel_AUROC: 0.9159`, `peak_vram_gb: 10.47`.
- **Gap:** The 2D DL track is trained and calibrated on **toothbrushes**, not on the metallic automotive bracket (`0101BA302380N_010 XYZ.stp`).

### 2.3 Track 2: 3D-to-3D CAD Metrology (`scripts/geometry_3d/`)
- **STEP & Mesh Ingestion (`step_loader.py`, `mesh_loader.py`):** Uses `gmsh` (OpenCASCADE) for curvature-adaptive Delaunay tessellation of `.stp` files and `trimesh` for `.stl/.obj/.ply`, sampling 30k–100k surface points + normals into `GeometryData`.
- **6-DoF Alignment (`alignment.py`):** Coarse registration via identity + 4 PCA eigenvector sign-flip candidates, refined with **Huber Point-to-Plane ICP** (`huber_delta=0.4`, `max_iterations=40`).
- **Signed Deviation (`comparator.py`):** Normal-constrained KD-Tree lookup (`k=5`, `normal_consistency_angle_deg=60.0`) computing `s_i = (p_i - q_nn) · n_nn`. Uses the 99.8th percentile as a robust peak filter to reject single-point knife-edge artifacts.
- **Defect Clustering (`clustering.py`):** `sklearn.cluster.DBSCAN` (`eps=2.5 mm`, `min_samples=8`) on out-of-tolerance points (`|s_i| > tolerance`), classifying clusters into `HOLE DEFORMATION`, `WARPING / GLOBAL SAG`, `DENT`, or `BURR / FLASH`.
- **GD&T Feature Inspector (`gdt_inspector.py`):** Measures countersunk hole pilot/bevel diameters, hole-to-hole pitch (`20.00 mm`), and cylindrical boss inner/outer diameters (`20.00 mm` / `26.00 mm`).
- **UI & Verification:** Interactive Plotly 3D mesh/heatmap explorer (`scripts/ui_3d_inspector.py`) embedded as a tab in `app.py`, plus `scripts/test_3d_pipeline.py` (5 unit tests against synthetic `.stl` defects in `samples_3d/`).

### 2.4 Strengths & Limitations of `origin/main`
- **Strengths:**
  - True 3D geometric metrology: measures out-of-plane Z-warping, countersink bevels, boss cylinders, and 360° surface deviations in `mm` without camera occlusion.
  - Rich visual dashboard (dark-slate UI, 5x microscope zoom on 2D, interactive 3D orbit/slice/heatmap on 3D).
  - Extensive benchmarking & research tooling (`audit.py`, `model_comparison.py`, `tiling_eval.py`, `multiview_eval.py`).
- **Limitations:**
  - **Two disconnected domains:** The 2D DL pipeline is for Real-IAD toothbrushes, while the 3D pipeline is for the automotive bracket; they do not inspect the same part together.
  - **Hardcoded to one CAD part:** `step_loader.py` filters `coords[:, 0] > 100.0`, `gdt_inspector.py` hardcodes CATIA world coordinates (`[1612.54, -569.57, 1152.75]`, Hole 1 at `(1608.05, -571.11, 1092.06)`, etc.), and `clustering.py` hardcodes `world_z` thresholds (`1092.06`, `1112.06`). Uploading a different STEP file will break GD&T and possibly filtering.
  - **Shop-floor barrier:** Requires a 3D scanner to produce test `.stl`/`.ply` meshes for every inspected part, plus a high-VRAM GPU and heavy dependencies (`torch`, `anomalib`, `gmsh`, `scikit-learn`, `plotly`).
  - **Repo bloat:** Commits large generated `.stl` files (e.g., `samples_3d/golden_part_test.stl`, 402k lines) directly into git.

---

## 3. Detailed Analysis of `charan` (`5aa32df`)

### 3.1 Architecture
`charan` unifies CAD reference and shop-floor 2D camera inspection into a self-contained, zero-GPU, zero-DL pipeline:
1. **`cad_multiview.py` (CAD Normalizer & Renderer):** Loads `.stp/.step/.stl/.obj` via `trimesh` + `cascadio`, strips stray datum patches using a robust radial filter (`max(95th_pct * 3.0, 250.0)`), aligns to the part's Oriented Bounding Box (`X >= Y >= Z`), and renders 6 canonical orthographic views (`top`, `bottom`, `front`, `back`, `right`, `left`) at `10 px/mm` alongside `spec.json`.
2. **`metrology_check.py` (Track A — 2D Dimensional Metrology):**
   - **Calibration (`calibrate_charuco`):** 7×5 ChArUco board (`20 mm` square, `15 mm` marker, `DICT_4X4_50`) via `cv2.aruco.CharucoDetector` + RANSAC similarity transform (`mm_per_px`).
   - **Segmentation & Sub-Pixel Contours (`extract_foreground_and_contours`):** Fits a 2D linear plane to the 4-px image border, applies hysteresis thresholding (`low_t = max(10, 5*MAD)`, `high_t = Otsu`), and refines contour points to sub-pixel precision along the gradient normal.
   - **SE(2) Alignment (`align_to_cad_mask`):** Coarse alignment via centroid + 2nd-moment principal angle (testing `θ` and `θ + 180°`), refined with `cv2.findTransformECC` (`MOTION_EUCLIDEAN`).
   - **Feature Verification (`inspect_metrology`):** Checks `minAreaRect` outer dimensions, matches interior holes to `spec["through_holes"]` via Hungarian assignment (`scipy.optimize.linear_sum_assignment`), separates `circular_hole` (`circularity >= 0.85`) from `obround_slot`, checks all pairwise hole-to-hole distances, and flags `missing_holes` / `extra_holes`.
3. **`defect_check.py` (Track B — Few-Shot Surface Defect Detection):**
   - **Enrollment (`DefectDetector.fit`):** Strictly accepts `1..10` normal images. Aligns each to `cad_mask`, fits and subtracts a 2D linear illumination plane on non-specular (`<= 90th` percentile) interior pixels, and scales by `(median, MAD)` to build per-pixel `mu_norm`, `sigma_norm`, multi-scale white/black top-hat baselines (`base_wth`, `base_bth`), and Sobel gradient baselines (`base_grad`).
   - **Inference (`DefectDetector.predict`):** Plane-levels *before* MAD scaling (preventing lighting ramps from washing out defect contrast), then evaluates three orthogonal channels:
     - `scratch`: Multi-scale small-kernel White/Black Top-Hat (`k ∈ {5, 9}`) excess over baseline.
     - `dent`: Normalized negative intensity depression + medium-kernel (`k = 25`) Black-Hat excess (specular glare is strictly positive and smooth, so it produces zero dent/scratch response).
     - `misalignment`: Morphologically opened (`5×5`) mask XOR `(aligned_mask ^ cad_mask)` plus interior gradient-displacement checks.
4. **`inspect_station.py` & `app.py` (Production Runner & UI):** Two-phase workflow (`setup_station` caches ChArUco `mm/px` and `.npz` view models; `inspect_views` runs Track A + Track B per view, combines overlays, and logs to `qc_log.csv`). `generate_cad_variants.py` creates deformed `.stl` test fixtures and synthetic camera frames (with ramps, glare, rotation, and shift).

### 3.2 Strengths & Limitations of `charan`
- **Strengths:**
  - **Unified part & sensor model:** Both metrology and defect detection inspect the **exact same part** (`Sample.stp` or any uploaded `.stp/.stl`) using **ordinary 2D cameras**.
  - **Part-agnostic:** OBB normalization + dynamic `spec.json` extraction works on arbitrary brackets/parts with zero hardcoded coordinates.
  - **Minimal setup & offline:** Needs only 1 CAD file, 1 ChArUco photo, and 1–10 good photos; runs on any CPU without PyTorch, CUDA, or internet access.
  - **Lighting & glare robustness:** Explicit 2D plane leveling + MAD scaling + top-hat/negative-depression separation handles linear lighting ramps and specular glare deterministically.
  - **Clean, verifiable codebase:** 5 self-contained modules with `tests/test_metalos.py` (13 unit tests covering calibration, tolerances, `1..10` cap, glare FPR, defect recall, CLI, and multi-view station).
- **Limitations:**
  - **2D projection blind spots:** Orthographic 2D views cannot directly measure out-of-plane Z-warping, surface flatness, or countersink bevel depth in `mm` unless the deformation alters the 2D silhouette or surface shading.
  - **Background assumption:** Border-plane segmentation assumes a relatively uniform/matte or linearly lit background around the part's 4-px border (suitable for a controlled inspection jig, less so for cluttered backgrounds).
  - **No 3D interactive viewer:** Outputs 2D annotated overlays and JSON/CSV reports rather than an interactive 3D mesh heatmap.

---

## 4. Direct Comparison & When to Use Which

| Criterion | Winner | Why |
| :--- | :--- | :--- |
| **Shop-floor deployability (low cost, 2D camera, CPU)** | **`charan`** | Uses standard 2D cameras + ChArUco + CPU; `origin/main` 3D track requires a 3D scanner and `origin/main` 2D track requires a CUDA GPU + 1k+ training images. |
| **Generalization to new CAD parts** | **`charan`** | OBB normalization + `spec.json` is fully generic; `origin/main`'s `gdt_inspector.py`, `step_loader.py`, and `clustering.py` hardcode coordinates for `0101BA302380N_010 XYZ.stp`. |
| **3D geometric accuracy (Z-warp, bevels, 360°)** | **`origin/main`** | Point-to-plane 3D ICP + signed 3D deviation measures true 3D surface displacement in `mm`; `charan` is limited to 2D projected metrology + shading-based dent detection. |
| **Few-shot / cold-start readiness** | **`charan`** | Works with 1–10 good 2D photos; `origin/main` 2D PatchCore uses 1,225 training images (though 3D needs 0 training images if you have a 3D scan). |
| **Texture/organic anomaly detection (non-CAD)** | **`origin/main`** | PatchCore/PaDiM/EfficientAD excel on complex textured objects (like toothbrushes) where no exact CAD model exists. |
| **Code maintainability & testability** | **`charan`** | Clean 5-module layout, 13 deterministic unit tests, no huge `.stl` blobs in git. |

---

## 5. Recommendation: Best-of-Both-Worlds Path

If you want to combine the strengths of both branches into a single production-ready `MetalOS`:
1. **Keep `charan` as the core 2D shop-floor engine** (`cad_multiview.py`, `metrology_check.py`, `defect_check.py`, `inspect_station.py`) — it is cleaner, part-agnostic, CPU-friendly, and actually unifies CAD metrology with 2D surface defect detection.
2. **Selectively port from `origin/main` if 3D scanner support is needed:**
   - Bring over `scripts/geometry_3d/` (`alignment.py`, `comparator.py`, `clustering.py`) and `ui_3d_inspector.py` as an **optional "3D Scan Inspection" mode** when a `.stl/.ply` scan is available.
   - **Remove the hardcoded coordinates** in `origin/main`'s `step_loader.py` (`X > 100`), `gdt_inspector.py`, and `clustering.py` by using `charan`'s OBB normalization and `spec.json` feature definitions.
3. **Do not merge `origin/main`'s `samples_3d/*.stl` or Real-IAD `toothbrush` scripts** into the core `MetalOS` package unless you specifically need the Real-IAD benchmark suite.
