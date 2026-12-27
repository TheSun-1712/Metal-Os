# MetalOS — End-to-End Solution Guide (Client & Technical Overview)

**MetalOS** is a single, offline **Automated Visual & 3D Quality Inspection System** built for stamped and formed sheet-metal parts (validated on the reference automotive bracket `Sample.stp`, `157.129 × 48.805 × 10.636 mm`). Instead of needing expensive cloud GPUs or thousands of defect photos, MetalOS uses **the engineering 3D CAD file itself** as the source of truth—combining standard **2D shop-floor cameras** with optional **3D scan metrology** in one unified workflow.

---

## 1. How It Works on a Live Factory Floor (The Connected Story)

Imagine a factory stamping automotive metal brackets (`Sample.stp`, ~`157 mm × 49 mm × 11 mm` with 2 round holes and 2 oval slots). Here is what happens from morning setup to live production:

### Step 1 — Morning Setup (Done ONCE per part design)
In the **Step 1: Station Setup & 3D CAD** page of the app (`app.py`):

1. **Upload the 3D CAD Blueprint (`Sample.stp` → `cad_multiview.py`):**
   - As soon as you select or upload a `.stp`, `.step`, or `.stl` CAD file, MetalOS **immediately renders the interactive 3D CAD model** right on the setup page (`ui_3d_inspector.py`) so engineers can spin it 360°, switch to wireframe, and slice through X/Y/Z cross-sections.
   - Behind the scenes, `cad_multiview.py` strips away stray CAD origin dots, aligns the part flat and centered, and takes **6 straight-on orthographic "photos"** (Top, Bottom, Front, Back, Left, Right).
   - From these 6 views, it saves exact black-and-white cutout shapes (`*_mask.png`) and a measurement cheat-sheet (`spec.json`) listing outer width/height, every round hole's diameter, every oval slot's size, and the distances between them.

2. **Teach the Camera a Ruler (`ChArUco Board` → `metrology_check.py`):**
   - **What is a ChArUco board?** It is a printed black-and-white chessboard (`7×5` squares, each `20 mm × 20 mm`) with mini QR-like markers inside the white squares.
   - **Why do we use it?** A camera only sees **pixels**, not **millimeters**. If the camera is mounted higher or lower, `100 pixels` changes meaning. By snapping **1 photo** of this board on the inspection table, MetalOS reads the known `20 mm` squares and locks in the exact real-world conversion (for example, `0.1 mm per pixel`).

3. **Show It 1 to 10 Good Parts (`model.npz` → `defect_check.py`):**
   - Checking dimensions (`spec.json`) catches wrong sizes and missing holes, but it won't catch a **scratch** or **dent** in the middle of the metal.
   - So the operator places **1 to 10 known GOOD brackets** under the camera and takes photos.
   - MetalOS aligns each photo to the CAD shape, evens out uneven room lighting (like shadows on one side), ignores bright camera glare blobs, and saves a compact "healthy metal appearance" file (`top_model.npz`, `bottom_model.npz`).

---

### Step 2 — Live Production Inspection (Every part off the press)
In the **Step 2: Live Part Inspection (2D & 3D)** page, an operator can run **2D Camera Only**, **3D Scan Only**, or **Combined 2D Camera + 3D Scan (Full QC)** on each incoming bracket:

1. **2D Size & Hole Check (Camera Photo vs. `spec.json`):**
   - Because a worker won't place the bracket at the exact same pixel spot or angle every time, `metrology_check.py` first traces the bracket's edges to sub-pixel precision and **slides + rotates** the photo's cutout until it lines up on top of the CAD cutout (`top_mask.png`).
   - Using the ChArUco ruler (`mm/pixel`), it measures outer length/width, every circular hole diameter, every obround slot's length/width, and all pairwise hole-to-hole distances.
   - Anything outside tolerance (default `±0.5 mm`)—such as a stretched edge, an oversized hole, or a missing punch—triggers **FAIL** and highlights the exact error in millimeters.

2. **2D Scratch, Dent & Bend Check (Camera Photo vs. `model.npz`):**
   - `defect_check.py` removes uneven room lighting gradients *before* scaling contrast, then compares the metal surface against `model.npz`:
     - **Thin sharp lines** not present on good parts → **Scratch**
     - **Dark sunken spots** → **Dent** *(Bright shiny glare is ignored because glare is bright, not sunken/dark)*
     - **Edges/holes sticking outside the CAD outline** → **Misalignment / Bent flange**

3. **3D Scan-to-CAD Check (3D Scan vs. `Sample.stp`, NO AI Model Needed):**
   - A flat top-down 2D camera cannot measure whether a bracket is **warped upward like a banana** in 3D height (`Z`).
   - When a 3D scan (`.stl`, `.ply`, `.obj`, or `.stp`) is provided, `geometry_3d/` runs **pure 3D geometry math** (zero neural networks or training required):
     - **6-DoF Alignment (`alignment.py`):** Rotates and slides the 3D scan in 3D space until it fits snugly onto `Sample.stp` (PCA + Huber Point-to-Plane ICP).
     - **3D Deviation Heatmap (`comparator.py`):** Measures the exact 3D gap in `mm` across 35,000 surface points (**Green** = spot-on, **Red** = raised burr/flash, **Blue** = sunken dent).
     - **3D Defect Clustering & GD&T (`clustering.py`, `gdt_inspector.py`):** Groups nearby out-of-tolerance points into single defect reports (e.g., *"1 Dent, -0.87 mm deep"* or *"Warping / Global Sag"*) and verifies 3D envelope size, cylindrical hole bore diameters, and hole-to-hole pitches.

4. **One Unified Verdict & Audit Trail (`inspect_station.py` + Step 3 `QC Audit Log`):**
   - A part receives **PASS** only when every enabled check (2D dimensions, 2D surface, and 3D scan) passes.
   - Every run is automatically saved to `qc_log.csv` with timestamp, Part ID, inspection mode (`2D_MULTIVIEW` or `3D_SCAN`), PASS/FAIL verdict, max dimensional error, and defect count.

---

## 2. Why We Chose This Approach

| Question | Why MetalOS Works This Way |
| :--- | :--- |
| **Why CAD-first instead of Deep Learning?** | Deep learning anomaly detectors typically require hundreds or thousands of training images per part and an expensive CUDA GPU. Anchoring to the CAD file lets you onboard a brand-new bracket with **1 CAD file, 1 ChArUco photo, and 1–10 good photos** on a standard CPU PC. |
| **Why classical CV for shiny metal?** | Stamped metal creates harsh lighting gradients and specular glare. Explicitly fitting and subtracting a 2D lighting plane *before* `(median, MAD)` contrast scaling, paired with top-hat vs. negative-depression filtering, mathematically separates harmless glare from real scratches and dents. |
| **Is `model.npz` accurate enough?** | Yes for controlled factory lighting stations—in our tests under heavy lighting ramps and bright glare blobs, false alarms stayed at `<= 5%` while catching `>= 90%` of scratches, dents, and bent flanges. On a live line, the sensitivity slider is tuned once on 10–20 real parts. |
| **Why combine 2D and 3D in one app?** | 2D cameras are fast and inexpensive for inline hole/edge/scratch checks, while 3D scans catch out-of-plane Z-warping and 3D GD&T. Having both in one platform lets the client start with 2D cameras today and add 3D scanners without switching software. |
| **Why offline & lean dependencies?** | Built strictly on `numpy`, `opencv-python`, `scipy`, `trimesh`, `cascadio`, `streamlit`, `plotly`, `Pillow`, and `matplotlib`—zero cloud calls, zero GPU servers, and zero internet required on air-gapped factory floors. |

---

## 3. Key Advantages for the Client

- **Minutes to Onboard New Parts:** Works on any `.stp` / `.stl` part automatically (no hardcoded part coordinates) with only `1..10` good photos.
- **Low Hardware Cost:** Runs on standard CPU industrial PCs with off-the-shelf 2D cameras, plus optional 3D scanner support.
- **100% Offline & Air-Gap Safe:** All models (`model.npz`), CAD specs (`spec.json`), and logs (`qc_log.csv`) stay on the local machine.
- **Exact Millimeter Accountability:** Reports real `mm` deltas (`delta_mm`, `rmse_mm`, `max_positive_mm`, `max_negative_mm`) instead of vague confidence scores.
- **Interactive 3D Visualization:** Operators and quality engineers can inspect the CAD model and 3D scan deviation heatmaps in 360° directly in the browser.

---

## 4. Verified Accuracy & Current Boundaries

### Verified Test Results (`tests/test_metalos.py`)
All **16/16 automated unit tests** pass offline (`python -m unittest discover -s tests -p "test_*.py" -v`):
- **ChArUco Calibration:** Scale error `<= 2%` across rotated and blurred calibration boards.
- **2D Dimensional Metrology:** Accurate `PASS` on nominal/posed parts within `±0.5 mm`, and deterministic `FAIL` on stretched edges, oversized holes, stretched slots, shifted holes, and missing punches.
- **2D Surface QC:** Enforces `1..10` good image cap, `<= 5%` false-positive rate under `0.55x..1.45x` contrast shifts, linear lighting ramps, and specular glare, and `>= 90%` recall on dents, scratches, and misalignments.
- **3D Scan Metrology:** Verified STEP ingestion (`~157.1 × 48.8 × 10.6 mm`), posed golden alignment (`rmse < 0.08 mm`, `PASS`) + 3D GD&T `PASS`, and automatic `FAIL` + clustering on 3D dents, raised burrs, and warped flanges.

### Current Boundaries to Keep in Mind
- **Controlled Background (2D):** 2D edge extraction expects a relatively uniform/matte or backlit inspection table around the outer 4-pixel border of the photo.
- **2D Depth Limit:** Without a 3D scan, 2D photos detect dents via shading contrast rather than measuring physical Z-depth in millimeters.
- **Shop-Floor Tuning:** Thresholds (`tolerance_mm`, surface sensitivity) are validated on CAD-rendered and deformed fixtures and should be tuned on 10–20 physical parts from the target camera rig before production sign-off.

---

## 5. Future Scope & Industry Roadmap

Based on current automotive sheet-metal inspection and Industry 4.0 metrology trends, MetalOS is designed to grow into the following capabilities:

1. **Photometric Stereo & Phase-Measuring Deflectometry (PMD) for Mirror-Shiny Metal:**
   - *Industry Trend:* Automotive OEMs pair multi-angle directional LED lighting (Photometric Stereo) or projected fringe patterns (Deflectometry) with standard CMOS cameras to strip away mirror-like glare on Class-A body panels and extract micro-scale surface normal maps.
   - *MetalOS Path:* Feed photometric normal/albedo maps directly into `defect_check.py` to catch subtle "oil-canning" waves and hairline die-wear marks.
2. **Inline Structured-Light / Laser 3D Scanner Streaming:**
   - *Industry Trend:* Smart factories are replacing slow offline CMM sampling with cobot-mounted or gantry-mounted structured-light and laser-triangulation 3D scanners that capture point clouds in seconds.
   - *MetalOS Path:* Connect `geometry_3d/` directly to industrial 3D camera SDKs (e.g., GigE Vision / GenICam 3D) for automated inline 3D inspection.
3. **Factory Automation (OPC UA, PLC Triggers & MES Traceability):**
   - *Industry Trend:* Modern inspection cells use **OPC UA** to receive part-in-position triggers from PLCs/robots and push `OK/NOK` verdicts and serial-linked deviation records straight into **MES** (Manufacturing Execution Systems).
   - *MetalOS Path:* Wrap `inspect_station.py` behind an OPC UA bridge so `PASS/FAIL` signals drive physical reject gates and link `qc_log.csv` records to part barcodes/VINs.
4. **Predictive Tool-Wear & Closed-Loop Press Control (SPC / Digital Twin):**
   - *Industry Trend:* Leading plants use Statistical Process Control (SPC) and Quality Digital Twins to spot gradual stamping-die wear or thermal springback drift *before* parts fail tolerance, feeding adjustments back to stamping presses or CNC controllers.
   - *MetalOS Path:* Add SPC trend charts on top of `qc_log.csv` and `report_3d.json` to alert maintenance teams early when hole diameters or flange warp drift toward limits.
