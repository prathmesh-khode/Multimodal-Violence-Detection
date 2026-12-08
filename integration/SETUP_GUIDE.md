# Multimodal Violence Detection — PC Integration Setup Guide
### Phase 1: RTX A6000 PC. Phase 2 (Orin Nano) is a separate later step — see bottom.

This guide takes you from an empty machine to a running, calibrated,
three-model fused live detection system. Follow the sections in order.

---

## 0. What You're Building

```
                    ┌─────────────────────────────────────┐
   RTSP Camera ──►  │  Video thread ──► DL wrapper  ──┐    │
                    │               └─► ML wrapper  ──┼──► │  Fusion
                    │  Audio thread ──► AST wrapper ──┘    │  Engine ──► Alert
                    └─────────────────────────────────────┘   (calibrated,
                                                                 weighted)
```

Three independently-trained models (R3D-18 video, AST audio, XGBoost
motion-features) each produce a raw score on their own scale. Each is
individually **calibrated** to a true probability using its own
validation set, THEN the three calibrated probabilities are **fused**
into one number that drives alerting.

---

## 1. Prerequisites Check

Before starting, confirm you have:

- [ ] Windows or Linux PC with NVIDIA RTX A6000 (or any CUDA GPU with ≥16GB VRAM)
- [ ] NVIDIA driver installed — check with `nvidia-smi` in a terminal
- [ ] Your trained DL checkpoint: `best_model.pt` (R3D-18)
- [ ] Your friend's trained AST model folder (`final_model/` with `config.json`, `pytorch_model.bin`, `preprocessor_config.json`)
- [ ] Your ML project folder with `streams/`, `models/scaler.pkl`, `models/pca.pkl`, `models/xgb_model.json`
- [ ] A test RTSP camera URL, OR a webcam, OR sample video files for testing without a live camera

```bash
# Verify GPU is visible
nvidia-smi

# Should show your RTX A6000 with driver version and CUDA version
```

---

## 2. Install System-Level Dependencies

### Windows

```powershell
# Install Python 3.10 from python.org if not already installed
# Install ffmpeg (required for audio demuxing from RTSP)
winget install ffmpeg

# Verify
ffmpeg -version
python --version
```

### Linux (Ubuntu 22.04)

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3-pip ffmpeg \
    libgl1 libglib2.0-0 git

ffmpeg -version
python3 --version
```

---

## 3. Create the Project Folder Structure From Scratch

```bash
# Choose a root location, e.g. D:\ or ~/projects
mkdir integration
cd integration

# Core package folders
mkdir wrappers
mkdir calibration
mkdir calibration\calibrators
mkdir fusion
mkdir pipeline
mkdir docker
mkdir logs

# Model storage — you will COPY your existing trained weights here
mkdir models
mkdir models\dl_r3d18
mkdir models\ast_audio
mkdir models\ast_audio\final_model
mkdir models\ml_xgb
```

**Linux equivalent (one command):**
```bash
mkdir -p integration/{wrappers,calibration/calibrators,fusion,pipeline,docker,logs,models/{dl_r3d18,ast_audio/final_model,ml_xgb}}
cd integration
```

You should now have:
```
integration/
├── wrappers/
├── calibration/
│   └── calibrators/
├── fusion/
├── pipeline/
├── docker/
├── logs/
└── models/
    ├── dl_r3d18/
    ├── ast_audio/final_model/
    └── ml_xgb/
```

### Now create every code file listed below

Copy each file provided in the accompanying zip archive
(`integration_system.zip`) into the matching folder:

| File | Destination |
|---|---|
| `config.py` | `integration/config.py` |
| `requirements.txt` | `integration/requirements.txt` |
| `wrappers/dl_wrapper.py` | `integration/wrappers/` |
| `wrappers/ast_wrapper.py` | `integration/wrappers/` |
| `wrappers/ml_wrapper.py` | `integration/wrappers/` |
| `calibration/calibrator_utils.py` | `integration/calibration/` |
| `calibration/run_calibration_dl.py` | `integration/calibration/` |
| `calibration/run_calibration_ast.py` | `integration/calibration/` |
| `calibration/run_calibration_ml.py` | `integration/calibration/` |
| `fusion/fusion_engine.py` | `integration/fusion/` |
| `fusion/train_fusion_weights.py` | `integration/fusion/` |
| `pipeline/stream_buffers.py` | `integration/pipeline/` |
| `pipeline/rtsp_capture.py` | `integration/pipeline/` |
| `pipeline/alert_logger.py` | `integration/pipeline/` |
| `pipeline/orchestrator.py` | `integration/pipeline/` |
| `docker/Dockerfile.pc` | `integration/docker/` |
| `docker/docker-compose.yml` | `integration/docker/` |

Also create empty `__init__.py` files so Python treats these as packages:
```bash
# Windows
type nul > wrappers\__init__.py
type nul > calibration\__init__.py
type nul > fusion\__init__.py
type nul > pipeline\__init__.py

# Linux
touch wrappers/__init__.py calibration/__init__.py fusion/__init__.py pipeline/__init__.py
```

---

## 4. Copy Your Trained Model Artefacts In

```bash
# DL — copy your R3D-18 checkpoint
copy D:\violence\outputs\best_model.pt  integration\models\dl_r3d18\best_model.pt

# AST — copy your friend's entire final_model folder contents
xcopy /E D:\audio_project\final_model\*  integration\models\ast_audio\final_model\

# ML — copy scaler, PCA, and XGBoost model
copy D:\violence_detection_ml\models\scaler.pkl      integration\models\ml_xgb\scaler.pkl
copy D:\violence_detection_ml\models\pca.pkl         integration\models\ml_xgb\pca.pkl
copy D:\violence_detection_ml\models\xgb_model.json  integration\models\ml_xgb\xgb_model.json
```

**Linux equivalent:** replace `copy` with `cp`, `xcopy /E` with `cp -r`.

Verify the folder now contains real files (not empty):
```bash
dir models\dl_r3d18       # should show best_model.pt, several hundred MB
dir models\ast_audio\final_model   # should show config.json, pytorch_model.bin, preprocessor_config.json
dir models\ml_xgb          # should show scaler.pkl, pca.pkl, xgb_model.json
```

---

## 5. Set Up the Python Virtual Environment

```bash
cd integration

# Windows
python -m venv env
.\env\Scripts\activate

# Linux
python3 -m venv env
source env/bin/activate
```

You should see `(env)` prefixed in your terminal prompt now.

```bash
# Upgrade pip first
pip install --upgrade pip

# Install PyTorch with CUDA 11.8 support FIRST (must match your driver)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# Install everything else
pip install -r requirements.txt
```

### Verify installation

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA RTX A6000
```

If `CUDA available: False`, your PyTorch CUDA version doesn't match your
driver — reinstall the matching wheel from https://pytorch.org.

---

## 6. Connect the ML Wrapper to Your Existing ML Project

The ML wrapper does **not** duplicate your feature extraction code —
it imports your existing `streams/` package directly. Point it at
your existing ML project folder:

```bash
# Windows (set for current session)
set ML_PROJECT_PATH=D:\violence_detection_ml

# Windows (set permanently)
setx ML_PROJECT_PATH "D:\violence_detection_ml"

# Linux (add to ~/.bashrc for persistence)
export ML_PROJECT_PATH=/home/user/violence_detection_ml
```

Verify the import works:
```bash
python -c "import sys, os; sys.path.insert(0, os.environ['ML_PROJECT_PATH']); from streams.stream_a_classical import extract_stream_a; print('OK — streams package importable')"
```

If this fails, double check `ML_PROJECT_PATH` points at the folder that
directly *contains* the `streams/` subfolder.

---

## 7. Quick Sanity Test — Load Each Model Individually

Before running the full pipeline, verify each model loads and runs
without errors, one at a time.

```bash
python -c "from wrappers.dl_wrapper import DLWrapper; m = DLWrapper(); print('DL model loaded OK')"
```

```bash
python -c "from wrappers.ast_wrapper import ASTWrapper; m = ASTWrapper(); print('AST model loaded OK')"
```

```bash
python -c "from wrappers.ml_wrapper import MLWrapper; m = MLWrapper(); print('ML model loaded OK')"
```

Each should print its load confirmation with no traceback. If any
fails, fix the path issue in `config.py` before proceeding — do not
move on until all three load cleanly.

---

## 8. Calibrate Each Model

This is the step that puts all three models on a **common probability
scale**. Each calibration script runs the model over its own labeled
validation set and fits a mapping from raw score → true probability.

### 8.1 Calibrate ML (fastest — reuses your existing saved features)

```bash
set ML_FEATURES_DIR=D:\violence_detection_ml\data\features
python -m calibration.run_calibration_ml
```

Expected output includes something like:
```
[ML] Calibration evaluation:
  Brier score  before: 0.0842   after: 0.0713
  ROC-AUC      before: 0.9807   after: 0.9807
[Calibration] Saved calibrator -> calibration/calibrators/ml_calibrator.pkl
```

### 8.2 Calibrate DL (runs R3D-18 over your validation video clips)

```bash
set DL_VAL_DIR=D:\violence\data\processed\val
python -m calibration.run_calibration_dl
```

This will take a few minutes (loads and scores every validation clip
once). You'll see per-folder counts printed, then the same
before/after calibration report.

### 8.3 Calibrate AST (runs AST over your validation audio clips)

```bash
set AST_VAL_DIR=D:\audio_project\data\val
python -m calibration.run_calibration_ast
```

> **Note:** This script expects `val/0/*.wav` and `val/1/*.wav`
> folders. If your friend's validation audio is stored differently
> (e.g. extracted from video), adjust `AST_VAL_DIR` or add a small
> conversion step first using `librosa.load()` / `soundfile.write()`
> to produce standalone `.wav` files matching this structure.

### Verify all three calibrators were created

```bash
dir calibration\calibrators
```
Should show:
```
dl_calibrator.pkl
ast_calibrator.pkl
ml_calibrator.pkl
```

---

## 9. Train Fusion Weights (Optional but Recommended)

The system will run with sensible default weights
(`DEFAULT_FUSION_WEIGHTS` in `config.py`) even without this step. But
for genuinely optimal fusion, you need a small **synchronised
multimodal calibration set** — clips where you have video, audio, AND
label together, scored by all three models.

### 9.1 Build the synchronised set

If you don't have one yet, the fastest path is a small manual pilot:

1. Record or collect ~50-100 short clips (mix of violent and
   non-violent, each with both video and audio) that were **not**
   used to train or calibrate any individual model.
2. Label each clip 0 or 1.
3. Run each wrapper on each clip to get `raw_dl`, `raw_ast`, `raw_ml`.

```python
# build_fusion_set.py — run this once to generate the CSV
import csv
from wrappers.dl_wrapper import DLWrapper
from wrappers.ast_wrapper import ASTWrapper
from wrappers.ml_wrapper import MLWrapper
# ... load your clips, extract windows/waveforms per clip ...
# ... call dl_model.predict(), ast_model.predict(), ml_model.predict() ...
# ... write clip_id, raw_dl, raw_ast, raw_ml, label to fusion_calibration_set.csv
```

### 9.2 Train the fusion weights

```bash
python -m fusion.train_fusion_weights --csv fusion_calibration_set.csv --mode weighted
```

Or for the more expressive stacked logistic regression fusion:
```bash
python -m fusion.train_fusion_weights --csv fusion_calibration_set.csv --mode stacked
```

This saves `calibration/calibrators/fusion_weights.pkl`, which the
orchestrator loads automatically on next run.

---

## 10. Run the Live Pipeline

### 10.1 Test on a video file first (safest — no live camera needed)

```bash
python -m pipeline.orchestrator --source "D:\test_videos\sample_fight.mp4"
```

You should see continuously updating output:
```
[Fusion] raw=0.045  smoothed=0.052  state=MONITORING  (dl=0.03 ast=0.08 ml=0.04)
```

When violence appears in the video, scores should rise and eventually
trigger:
```
==================================================
  ALERT — VIOLENCE DETECTED
  Fused score: 0.812
  DL=0.87  AST=0.79  ML=0.71
==================================================
```

### 10.2 Test on webcam

```bash
python -m pipeline.orchestrator --source 0
```

### 10.3 Run on live RTSP camera

Edit `RTSP_URL` in `config.py`, or pass directly:
```bash
python -m pipeline.orchestrator --source "rtsp://admin:password@192.168.1.64:554/stream1"
```

### 10.4 Check the alert log

```bash
type logs\alerts.csv
```
Every fusion cycle is logged with timestamp, state, and all four
scores (fused + three components) — useful for later threshold tuning
and for building the ROC/threshold plots for your report.

---

## 11. Optional: Run via Docker

If you'd rather containerise the whole stack:

```bash
cd integration
set ML_PROJECT_HOST_PATH=D:\violence_detection_ml
set RTSP_SOURCE=rtsp://192.168.1.64:554/stream1

docker compose -f docker/docker-compose.yml up --build
```

This starts an MQTT broker container and the orchestrator container
together, with your models and ML project mounted as read-only/writable
volumes. GPU passthrough requires the NVIDIA Container Toolkit —
install it first if you haven't:
```bash
# Linux only (Docker GPU passthrough on Windows requires WSL2 + Docker Desktop with GPU support enabled)
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

---

## 12. Tuning Checklist Once Running

Watch the live output for a few hours of normal footage and check:

- [ ] `logs/alerts.csv` — no state ever hits DANGER during clearly
      non-violent footage (false positive check)
- [ ] Component scores (`dl`, `ast`, `ml`) roughly agree with each
      other most of the time — large persistent disagreement between
      models suggests one calibrator needs more validation data
- [ ] Fused score responds within 1-2 seconds when you stage a test
      "violent" event in front of the camera
- [ ] Adjust `FUSION_THRESHOLD` in `config.py` up if too many false
      alarms, down if real events are missed
- [ ] Re-run `fusion/train_fusion_weights.py` if you collect more
      synchronised multimodal clips over time — this should be
      revisited periodically, not treated as one-time

---

## 13. Phase 2 Preview — Jetson Orin Nano 8GB (Not Started Yet)

Do **not** attempt this until Phase 1 above is fully working and
tuned on the PC. When ready:

1. Flash JetPack onto the Orin Nano, install the matching TensorRT/CUDA versions
2. Export each model to ONNX from the PC (`torch.onnx.export()` for DL,
   `transformers.onnx` or manual export for AST, `xgboost` has native
   ONNX export via `onnxmltools`)
3. **Build TensorRT engines ON THE ORIN NANO ITSELF** (or via NVIDIA's
   cross-compile SDK Manager) — engines built on the A6000 will not run
   on Jetson hardware
4. Benchmark actual on-device latency with `trtexec` for all three
   models before deciding whether distillation is needed
5. Only pursue knowledge distillation if the Phase 2 benchmarks show
   you can't hit your latency/power budget — this was covered in
   detail in the previous discussion

This guide covers Phase 1 only, by design — the Phase 2 architecture
decisions depend entirely on real numbers you can only get once you
have the device in hand and Phase 1 validates your fusion logic.

---

*End of setup guide. Keep this file in `integration/SETUP_GUIDE.md` for reference.*
