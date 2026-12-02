# Adaptive Multi-Modal AI E-Waste Sorting Simulation (`SPECTRA // SORT V4.2`)

An end-to-end industrial digital twin simulating an automated high-speed pneumatic optical sorting line for **Waste Electrical and Electronic Equipment (WEEE)** under **EU Directive 2012/19/EU (Annex VII hazardous isolation & RoHS decontamination)** and Critical Raw Materials (CRM) recovery.

---

## Core Architecture

- **4-Channel Multimodal Perception (`RGB + NIR/SWIR`)**: Fuses spatial RGB with narrowband NIR/SWIR reflectance ($C_{\text{in}} = 4$) using `FPN (MiT-B2 / SegFormer-B2)` at `512 × 512` (with optional `DeepLabV3+ ResNet-34/50` backbones).
- **Industrial Loss & Augmentation Pipeline**: Weighted Focal Cross-Entropy ($\gamma = 2.0$) + per-present-class Dice + Lovász-Softmax (`lambda_lovasz=0.5`), paired with `0.75×–1.25×` Random Scale-Crop, spectral modality dropout, motion blur, specular glare, dust, and CutOut degradations.
- **Continuous Conveyor & ReID-Free ByteTrack**: `ScrollingConveyorStream` composites unseen `test.json` e-waste cutouts moving downstream along `+X` at $1.0\text{–}4.0\text{ m/s}$ with real-time ByteTrack multi-object persistence.
- **Homography & 64-Nozzle Pneumatic Actuation**: Planar homography projection (`1.5625 mm/px` across a `1000 × 1200 mm` optical FOV) driving a nanosecond min-heap `PneumaticActuatorScheduler` across 64 air-jet nozzles.
- **Batch Recipe Engine & Multi-Line Fleet Twin**: Live sorting recipe presets (`RecipeManager`) tuning per-class thresholds, pulse duration, and belt speed, plus a 5-line plant topology & incident feed (`FacilityFleetManager`).
- **7-Page Web Console (`SPECTRA // SORT V4.2`)**: FastAPI + WebSocket + Jinja2/Tailwind dashboard supporting live conveyor streaming, analytics & CSV/JSON export, held-out benchmark inspection, image/`.mp4` inspection, Annex VII compliance diagnostics, batch recipe deployment, and fleet monitoring.

---

## 7-Class Industrial WEEE Taxonomy

| Class ID | Material Category | Destination Bin | Regulatory Flag | Priority | Calibrated Threshold |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | Conveyor Background | `NONE` | `BACKGROUND` | `NONE` | Fallback |
| **1** | High-Grade PCB | `BIN_PCB_RECOVERY` | `ANNEX_VII` | `HIGH` | `0.68` |
| **2** | IC Molds & Chips | `BIN_IC_RECOVERY` | `CRITICAL_RAW_MATERIALS` | `HIGH` | `0.54` |
| **3** | Battery Pack Units | `BIN_BATTERY_ISOLATION` | `ANNEX_VII_EXPLOSIVE` | `CRITICAL_HAZARDOUS` | `0.36` |
| **4** | BFR Polymers | `BIN_BFR_DECONTAMINATION` | `ROHS_BFR_HAZARDOUS` | `CRITICAL_HAZARDOUS` | `0.55` |
| **5** | Metallic Heat Sinks | `BIN_METALS_RECOVERY` | `SECONDARY_METAL` | `MEDIUM` | `0.32` |
| **6** | Copper Wire Harnesses | `BIN_COPPER_RECOVERY` | `ANNEX_VII_CABLE` | `MEDIUM` | `0.59` |

---

## Leak-Free Multi-Dataset Corpus (`data/processed/split_summary.json`)

All datasets are ingested into aligned `(RGB, NIR, 7-Class Mask)` triplets and partitioned **70% / 15% / 15%** (`seed=42`) using group-stratified splitting (`parent_group_key` keeps `pcb_dslr` boards `pcb1..20` and `pcb_vision` scenes `scene_1..53` strictly isolated across splits with **0 leakage**):

| Source Dataset | Description & Target Classes | Groups | Train (70%) | Val (15%) | Test (15%) | Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WireSeg-36K (`shards 0–1`)** | Real copper wire masks (`c6`) | 1,400 | 980 | 210 | 210 | 1,400 |
| **EcoSmart WEEE (GrabCut-Refined)** | Batteries (`c3`), Metals (`c5`), Polymers (`c4`) | 1,371 | 960 | 206 | 205 | 1,371 |
| **Battery Pack Units Corpus** | Li-Ion battery isolation (`c3`) | 944 | 661 | 142 | 141 | 944 |
| **SpectralWaste** | RGB + SWIR industrial streams (`c4`, `c6`) | 852 | 596 | 128 | 128 | 852 |
| **PCB-Vision (ENVI HSI + RGB)** | Real 850–950 nm VNIR cubes (`c1`, `c2`) | 53 | 438 | 100 | 87 | 625 |
| **PCB-DSLR** | Board tiles & rotated IC annotations (`c1`, `c2`) | 20 | 302 | 69 | 60 | 431 |
| **Ariadne Cables** | Fine cable harness masks (`c6`) | 70 | 49 | 10 | 11 | 70 |
| **Total Corpus** | **All 7 Classes (5,693 Triplets)** | — | **3,986** | **865** | **842** | **5,693** |

---

## Held-Out Test Benchmark Performance (`842` Unseen Images)

Evaluated on untouched `data/processed/test.json` (**842 images**, **220,725,248 pixels** at `512 × 512` with 3-view Flip TTA using `FPN MiT-B2`, recorded in [test_benchmark_report.json](file:///f:/Projects/Major/models/checkpoints/test_benchmark_report.json)):

### Aggregate Comparison & 4-Ch RGB+NIR vs. 3-Ch RGB Ablation

| Evaluation Mode | Overall Pixel Accuracy (OA) | Mean IoU (mIoU) | Mean Precision | Mean Recall | Mean F1 / Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Channel RGB+NIR (Raw Argmax)** | **94.93%** | **80.28%** | **86.96%** | **90.71%** | **88.72%** |
| **4-Channel RGB+NIR (Val-Calibrated)** | 94.88% | 80.21% | 87.32% | 90.25% | 88.69% |
| **3-Channel RGB-Only Ablation** | 94.84% | 80.13% | 87.22% | 90.25% | 88.64% |
| **4-Ch vs. 3-Ch Ablation Delta** | **+0.04%** | **+0.08%** | +0.10% | 0.00% | **+0.05%** |

### Per-Class Held-Out Test Metrics (Raw Argmax / Calibrated)

| Material Category | Class ID | IoU (Raw → Cal) | Precision (Cal) | Recall (Cal) | F1 / Dice (Cal) | GT Pixels Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conveyor Background** | 0 | 93.68% → 93.56% | 97.22% | 96.13% | 96.67% | 160,096,591 px |
| **High-Grade PCB** | 1 | 90.21% → 90.20% | 94.69% | 95.01% | 94.85% | 15,786,525 px |
| **IC Molds & Chips** | 2 | 76.02% → 75.96% | 87.31% | 85.38% | 86.34% | 2,179,429 px |
| **Battery Pack Units (Annex VII)** | 3 | 84.90% → 84.72% | 90.36% | **93.13%** | 91.73% | 22,729,061 px |
| **BFR Polymers** | 4 | 73.09% → 73.10% | 84.50% | 84.41% | 84.46% | 11,927,672 px |
| **Metallic Heat Sinks** | 5 | 81.15% → 80.66% | 83.65% | **95.75%** | 89.30% | 6,194,648 px |
| **Copper Wire Harnesses** | 6 | 62.88% → **63.26%** | 73.51% | 81.95% | 77.50% | 1,811,322 px |

> **Hardware Note (GTX 1650 4 GB VRAM / Turing TU117):** Because TU117 lacks FP16 Tensor Cores, FP32 inference (`use_fp16=False`) is kept as the default in [inference_engine.py](file:///f:/Projects/Major/src/models/inference_engine.py) for optimal real-time throughput with `torch.backends.cudnn.benchmark = True`, while AMP FP16 autocast is used during training to keep `512 × 512` VRAM under `1.6 GB`.

---

## 7-Page Web Console & API Routes

| Page | Route | Capabilities |
| :---: | :--- | :--- |
| **01** | `/` (and `/live`) | Live Optical Cell 04-B digital twin, `/ws/stream` video feed, velocity & confidence sliders, Play/Pause, 64-nozzle manifold strip, 4 operational KPIs, discharge telemetry table |
| **02** | `/analytics` | Live throughput & latency telemetry, EU CRM recovery metrics, per-bin purity/recovery matrix, and CSV/JSON export |
| **03** | `/model-lab` | Held-out test metrics (`/api/benchmarks`), 4-Ch vs. 3-Ch ablation summary, 7×7 confusion matrix, and training history curves |
| **04** | `/inspector` | Drag-and-drop image (`.png`, `.jpg`) & video (`.mp4`, `.avi`, `.mov`) analyzer via `POST /api/upload` with annotated download |
| **05** | `/compliance` | EU WEEE Annex VII compliance taxonomy, hardware sensor/actuator diagnostics, and 64-nozzle matrix inspector |
| **06** | `/recipes` | Interactive batch & recipe engine (`GET /api/recipes`, `POST /api/recipes/apply`, `POST /api/recipes/reset`) across 5 WEEE presets |
| **07** | `/fleet` | Multi-line plant floor topology & incident ticker (`GET /api/fleet`) synced to live Cell 04-B metrics |

Additional JSON endpoints: `GET /api/config` and `WS /ws/stream`.

---

## Project Structure

```
Major/
├── configs/
│   ├── conveyor_config.yaml           # Belt travel axis (+X), valve geometry, actuation delays
│   └── system_config.yaml             # 7-class WEEE taxonomy, fpn_mit_b2 @ 512px, homography
├── docs/project_plan/
│   ├── IMPLEMENTATION_PLAN.md
│   └── ROADMAP.md                     # Phased completion tracker (Phases 0–5)
├── scripts/
│   ├── ingest_battery_dataset.py      # Battery pack ingestion
│   ├── ingest_coco_weee.py            # COCO/YOLO ingestion with selective --class-map & --refine-bbox
│   ├── ingest_pcb_dslr.py             # PCB-DSLR rotated IC & board ingestion
│   ├── ingest_pcb_vision.py           # ENVI BSQ hyperspectral + RGB PCB ingestion
│   ├── ingest_wires.py                # Ariadne wire harness ingestion
│   ├── ingest_wireseg.py              # WireSeg-36K parquet shard decoder
│   ├── build_dataset_splits.py        # Group-stratified 70/15/15 splitter (zero leakage)
│   ├── train_rigorous_7class.py       # 2-stage AMP training + inverse-log class weighting
│   ├── calibrate_thresholds.py        # Leak-free val.json threshold sweep + 3-view Flip TTA
│   ├── evaluate_heldout_test.py       # Untouched test.json eval + 4-Ch vs 3-Ch ablation + TTA
│   └── export_onnx.py                 # TorchScript / ONNX export & latency benchmarking
├── src/
│   ├── data/
│   │   ├── augmentations.py           # Random Scale-Crop (0.75x–1.25x) + industrial degradations
│   │   └── multimodal_dataset.py      # ManifestMultimodalDataset + spectral dropout + sampler
│   ├── kinematics/
│   │   ├── conveyor_motion.py         # Planar metric projection along +X
│   │   └── homography.py
│   ├── models/
│   │   ├── composite_loss.py          # Weighted Focal CE + Dice + Lovasz-Softmax loss
│   │   ├── evaluation_suite.py        # Confusion matrix, IoU, Precision, Recall, F1
│   │   ├── inference_engine.py        # Calibrated thresholding + contour/watershed extraction
│   │   ├── multimodal_segmenter.py    # FPN MiT-B2 & DeepLabV3+ ResNet-34/50 4-ch models
│   │   ├── train_pipeline.py          # MultimodalTrainer with early stopping & CSV/JSON logs
│   │   └── weight_inflation.py        # RGB -> 4-ch conv1 inflation
│   ├── simulation/
│   │   ├── conveyor_stream.py         # Continuous scrolling belt compositor from test.json
│   │   ├── digital_twin.py            # End-to-end simulation orchestrator
│   │   └── fleet_manager.py           # Multi-line facility telemetry & incident ticker
│   ├── sorting/
│   │   ├── advanced_decision_engine.py# Annex VII regulatory routing & priority evaluation
│   │   ├── pneumatic_scheduler.py     # 64-nozzle nanosecond min-heap scheduler & FSM
│   │   └── recipe_manager.py          # 5 WEEE sorting presets & live threshold/pulse updates
│   ├── telemetry/
│   │   └── advanced_telemetry_engine.py# Throughput, bin purity %, recovery %, CRM tracking
│   ├── tracking/
│   │   ├── bytetrack.py               # ReID-free multi-object tracker
│   │   └── kalman_filter.py
│   ├── ui/
│   │   ├── app.py                     # FastAPI server, 7 page routes, WS stream, REST APIs
│   │   ├── static/js/spectra_app.js   # Shared 7-page frontend controller
│   │   └── templates/                 # _navbar.html + 7 Jinja2 HTML views
│   └── utils/config_loader.py
├── tests/                             # Root-configured pytest suite (pytest.ini)
├── run_dashboard.py                   # Dashboard launcher
└── requirements.txt
```

---

## Quickstart & CLI Workflows

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the 7-Page Digital Twin Dashboard
```bash
python -m src.ui.app
# or
python run_dashboard.py
```
Open **`http://127.0.0.1:8000`** in your browser and use the top-left **`01/07` menu** to switch across all 7 pages.

### 3. Training, Calibration & Held-Out Benchmarking
```bash
# Train FPN MiT-B2 at 512x512 (Stage 1 frozen -> Stage 2 cosine fine-tune)
python scripts/train_rigorous_7class.py --img-size 512 --batch-size 2 --grad-accum 4 --stage1-epochs 2 --stage2-epochs 14 --stage2-lr 2e-4

# Calibrate per-class probability thresholds on val.json (with 3-view Flip TTA)
python scripts/calibrate_thresholds.py --img-size 512 --batch-size 2

# Evaluate held-out test.json + 4-Ch vs 3-Ch ablation
python scripts/evaluate_heldout_test.py --img-size 512 --batch-size 2

# Export TorchScript / ONNX & benchmark inference latency
python scripts/export_onnx.py
```

### 4. Run Tests
```bash
pytest -q
```
Or run individual test modules:
```bash
pytest tests/test_recipes_and_fleet.py -v
pytest tests/test_augmentations_and_loss.py -v
pytest tests/test_ui_api.py -v
```
