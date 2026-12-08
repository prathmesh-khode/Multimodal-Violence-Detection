"""
config.py — Central configuration for the 3-model integration system.
Edit the paths under MODEL PATHS to point at your actual trained checkpoints.
"""

import os

# ============================================================
#  BASE PATHS
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")
CALIB_DIR    = os.path.join(PROJECT_ROOT, "calibration", "calibrators")
LOG_DIR      = os.path.join(PROJECT_ROOT, "logs")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CALIB_DIR, exist_ok=True)

# ============================================================
#  MODEL PATHS  — point these at your real trained artefacts
# ============================================================

# ── DL video model (R3D-18) ──────────────────────────────────
DL_CHECKPOINT   = os.path.join(MODELS_DIR, "dl_r3d18", "best_model.pt")
DL_NUM_FRAMES   = 16
DL_IMG_SIZE     = 224
DL_DEVICE       = "cuda"          # "cuda" or "cpu"

# ── Audio model (AST) ────────────────────────────────────────
AST_MODEL_DIR   = os.path.join(MODELS_DIR, "ast_audio", "final_model")
AST_SAMPLE_RATE = 16000
AST_DURATION_S  = 10.0
AST_DEVICE      = "cuda"

# ── ML model (Scaler + PCA + XGBoost) ────────────────────────
ML_SCALER_PATH  = os.path.join(MODELS_DIR, "ml_xgb", "scaler.pkl")
ML_PCA_PATH     = os.path.join(MODELS_DIR, "ml_xgb", "pca.pkl")
ML_XGB_PATH     = os.path.join(MODELS_DIR, "ml_xgb", "xgb_model.json")
ML_WINDOW_SIZE  = 16
ML_WINDOW_STEP  = 8
ML_RESIZE_W     = 320
ML_RESIZE_H     = 240
ML_YOLO_DEVICE  = "cuda"
ML_YOLO_CONF = 0.35
ML_FRAME_SKIP = 2
STABILIZER_MODE = "homography"  # "homography", "affine", or "median"

# ============================================================
#  CALIBRATION
# ============================================================
# Each model gets its own calibrator saved as a .pkl.
# Method choices: "platt" (logistic regression on 1D score) or
#                 "isotonic" (isotonic regression, more flexible,
#                 needs more calibration data to avoid overfitting)
CALIBRATION_METHOD = {
    "dl":  "platt",
    "ast": "platt",
    "ml":  "isotonic",     # XGBoost scores are frequently non-sigmoidal
}

CALIBRATOR_PATHS = {
    "dl":  os.path.join(CALIB_DIR, "dl_calibrator.pkl"),
    "ast": os.path.join(CALIB_DIR, "ast_calibrator.pkl"),
    "ml":  os.path.join(CALIB_DIR, "ml_calibrator.pkl"),
}

# ============================================================
#  FUSION
# ============================================================
FUSION_WEIGHTS_PATH = os.path.join(CALIB_DIR, "fusion_weights.pkl")

# Fallback manual weights (used until train_fusion_weights.py is run)
DEFAULT_FUSION_WEIGHTS = {
    "dl":  0.4,
    "ast": 0.4,
    "ml":  0.2,
}

# Fused-score decision threshold (recalibrated after fusion training)
FUSION_THRESHOLD = 0.55

# Temporal smoothing applied to the fused score stream
EMA_ALPHA = 0.4

# ============================================================
#  LIVE PIPELINE
# ============================================================
PER_SECOND_LAG_S = 0.5
RTSP_URL           =    # set via environment or pass --source
VIDEO_STRIDE        = 4          # run DL/ML inference every N frames
INFERENCE_INTERVAL_AUDIO = 0.5   # seconds between AST windows (matches your AST design)
ALERT_COOLDOWN_S    = 8          # matches your AST 4-state cooldown

MQTT_BROKER = "localhost"
MQTT_PORT   = 1883
MQTT_TOPIC  = "violence/alerts"

LIVE_ALIGN_SKEW_S = 1.0


# Event clip extraction (independent of inference and fusion).
EVENT_CLIP_DIR = os.path.join(LOG_DIR, "event_clips")
EVENT_PRE_SECONDS = 5
EVENT_POST_SECONDS = 5
EVENT_CLIP_QUEUE_SIZE = 256
