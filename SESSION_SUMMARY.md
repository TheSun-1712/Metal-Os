# Metal-Os Session Summary, Verification Status & Next Steps

This document summarizes everything implemented, fixed, and verified in this session, along with what still needs to be tested or trained.

---

## 1. What Was Built & Fixed

### A. Live Phone Camera & 2D STEP (`.stp`) Inspection (`scripts/live_compare.py`, `app.py`)
- **Wi-Fi Hosting (`run_dashboard_wifi.ps1`, `run_dashboard_wifi.bat`):** Binds Streamlit to `0.0.0.0:8501` and prints the local Wi-Fi URL (`http://<PC-IP>:8501`) for mobile browser access.
- **Live Golden-Photo Comparison (`inspect_against_golden`):** Compares a live phone photo against a captured "Good" reference photo using ORB + homography alignment and CIE Lab difference heatmaps (no `.ckpt` weights required).
- **STEP-to-2D Silhouette & Hole Inspection (`render_step_2d_template_metric`, `inspect_photo_against_cad_silhouette`):**
  - Uses `gmsh` / OpenCASCADE to tessellate `.stp` CAD files and projects them via **3D PCA (`Auto-Flat (Main Face)`, `Part Side Profile`, `Part End Profile`)** to remove assembly-coordinate skew.
  - Cleans mesh-tessellation pinholes while preserving real fastener holes.
  - Supports **Meta SAM 2.1 (`weights/sam2.1_t.pt`)** with deterministic bounding-box + centroid + 4-corner negative-point prompting, **Fixed-Fixture** normalized point prompting, and confidence/multimask filtering.
  - Supports **`Traditional Hybrid (Edge + Contrast + Hole)`** (pure OpenCV: bilateral filter, Canny edge closure, dual-polarity Otsu, centrality/border filtering, and `_carve_interior_holes` background-matched hole carving).
  - Aligns sample silhouettes to the CAD template using PCA orientation, 4-symmetry matching (`0°`, `180°`, horizontal flip, flip+180°), `±8°` fine rotation search, and **2x downscaled ECC Affine refinement**.
  - Filters overlay tinting (`missing_filtered` / `excess_filtered`) so only regions `>= min_area` are tinted red/orange.
- **A4-Sheet (`210 × 297 mm`) Perspective Rectification & 2D `mm` Metrology (`rectify_a4_paper`, `_compute_2d_metric_stats`):**
  - Detects all 4 corners of a white A4 sheet, un-warps camera tilt via `cv2.getPerspectiveTransform`, and reports CAD/sample envelope (`mm`) and contour edge deviation (`mean` / `98% max` in `mm`).
- **Auto-Calibration (`calibrate_from_good_samples`, `weights/live_calibration.json`):** Computes recommended `min_iou_pct`, `min_area`, and `manual_thresh` from 3–10 known-good photos.

### B. PEFT Fine-Tuning (`scripts/finetune_sam2_peft.py` & `app.py`)
- Added `train_peft_mask_decoder` (freezes SAM 2.1 image encoder and prompt encoder; fine-tunes only `mask_decoder` with Dice + BCE loss on `images/` + `masks/` pairs and saves `weights/sam2_part_finetuned.pt`), triggerable from CLI or the Streamlit UI.

### C. 3D CAD Metrology & PowerShell Fixes (`scripts/ui_3d_inspector.py`, `inspect_3d.ps1`, `run_dashboard.ps1`)
- Added **Custom Reference CAD Upload** (`.stp`, `.step`, `.stl`, `.ply`, `.obj`) to the `🧊 3D CAD Metrology` tab so any part can be compared in 3D from the single Streamlit UI.
- Fixed `$PSScriptRoot` automatic-variable assignment in `inspect_3d.ps1`, `run_dashboard.ps1`, and `run_dashboard_wifi.ps1`.
- Added graceful error handling in `app.py` for missing `anomalib`/`.ckpt` in the `📷 2D Optical Inspection (PatchCore AOI)` tab and replaced `use_container_width=True` with `width="stretch"`.

### D. Environment Installed (`Metal-Os-main\.venv`)
- Created Python 3.11 `.venv` and installed: `streamlit`, `opencv-python`, `numpy`, `pillow`, `plotly`, `scipy`, `trimesh`, `scikit-learn`, `gmsh`, `torch` (CUDA 12.8), `torchvision`, `ultralytics` (with `weights/sam2.1_t.pt`), and `anomalib` (`2.9.1` + dependencies).

---

## 2. Verified So Far vs. What Still Needs Testing

### Verified in This Session
- **3D CLI (`inspect_3d.ps1`):** Ran `0101BA302380N_010 XYZ.stp` vs `samples_3d/part_with_dent.stl` — exited `0`, alignment RMSE `0.0433 mm`, overall RMSE `0.0414 mm`, detected `-0.914 mm` dent (`67.2 mm²`) and hole deformation.
- **2D SAM 2.1 + ECC Alignment:** Tested on your uploaded bracket photo against `0101BA302380N_010 XYZ.stp` (`Auto-Flat (Main Face)`): **`93.4–93.8%` IoU** and **`4 / 4` holes detected**.

### Needs Testing
1. **3D Regression Suite:** Run `.\.venv\Scripts\python.exe scripts\test_3d_pipeline.py` (5/5 unit tests) and test all 5 presets in `samples_3d/` (`golden_part.stl`, `part_with_burr.stl`, `part_hole_ovality.stl`, `part_warped_flange.stl`).
2. **2D A4-Sheet (`210 × 297 mm`) Rectification:** Test with a photo where all 4 corners of the white A4 paper are clearly visible and verify `Sample Envelope (mm)` matches the `.stp` dimensions.
3. **2D `Traditional Hybrid` Mode:** Test on your white-paper bracket photos and compare speed/accuracy against `Meta SAM 2.1`.
4. **Defective Physical Sample Validation:** Test a real defective part (or simulated edge burr / blocked hole) to confirm reliable `FAIL` detection and tune `Min Shape Match (IoU %)` + `Min Defect Area (px)`.
5. **Auto-Calibration:** Upload 3–10 known-good photos in the Streamlit expander and click **⚡ Run Calibration & Save** to generate `weights/live_calibration.json`.

---

## 3. What Needs to Be Trained (Optional / As Needed)

1. **SAM 2.1 Mask-Decoder PEFT Fine-Tuning (only if zero-shot SAM 2.1 misses edges/glare on your parts):**
   - **Data needed:** 20–50 part photos in `datasets/<part>/images/` + matching binary masks in `datasets/<part>/masks/`.
   - **How to run:** Either from the **🧪 PEFT SAM 2.1 Mask-Decoder Fine-Tuning** expander in Streamlit, or via:
     ```powershell
     .\.venv\Scripts\python.exe scripts\finetune_sam2_peft.py --data-dir datasets\my_part --epochs 25
     ```
2. **2D PatchCore AOI (`📷 2D Optical Inspection` tab):**
   - Currently `weights/` has only `model_config.json` (no `.ckpt` file) and `datasets/Real-IAD/` is not downloaded.
   - To use this tab, either place a trained `patchcore_toothbrush_512.ckpt` in `weights/` or train a PatchCore baseline using `scripts/baseline.py` on your own normal-part dataset.

---

## 4. Quick Launch Command (All Features in One UI)
```powershell
cd C:\Users\saisa\OneDrive\Desktop\metalOs\Metal-Os-main
.\run_dashboard_wifi.ps1
```
