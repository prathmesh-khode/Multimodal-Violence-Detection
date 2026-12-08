"""
wrappers/ast_wrapper.py — Audio Spectrogram Transformer wrapper.

Reproduces the exact inference recipe from your AST technical reference:
  - multi-window combination: 0.40 * full_10s + 0.60 * recent_2s
  - probs[1] = violence probability (NOT 1 - confidence)

Uniform interface: predict(waveform_10s) -> raw_score in [0,1]
waveform_10s: numpy float32 array, 16kHz mono, exactly 10.0 seconds
              (160,000 samples), already tile-repeated / padded as
              per your existing preprocessing pipeline.
"""

import numpy as np
import torch
from transformers import ASTForAudioClassification, ASTFeatureExtractor

import config


class ASTWrapper:
    def __init__(self, model_dir=None, device=None):
        self.device = torch.device(device or config.AST_DEVICE
                                    if torch.cuda.is_available() else "cpu")
        model_dir = model_dir or config.AST_MODEL_DIR

        self.model = ASTForAudioClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.feature_extractor = ASTFeatureExtractor.from_pretrained(model_dir)

        self.sr = config.AST_SAMPLE_RATE
        self.violence_idx = 1   # id2label: {"0": "non_violence", "1": "violence"}

        print(f"[ASTWrapper] Loaded AST from {model_dir} on {self.device}")

    @torch.no_grad()
    def _infer_single(self, waveform):
        """waveform: 1D numpy float32 array, any length up to 10s worth of samples."""
        # Ensure array is contiguous and writable to prevent PyTorch non-writable tensor warnings
        waveform = np.ascontiguousarray(waveform, dtype=np.float32)

        inputs = self.feature_extractor(
            waveform, sampling_rate=self.sr, return_tensors="pt"
        )
        input_values = inputs["input_values"].to(self.device)
        logits = self.model(input_values).logits
        probs = torch.softmax(logits, dim=1)[0]
        return probs[self.violence_idx].item()

    def predict(self, waveform_10s):
        """
        waveform_10s: 1D numpy float32, 16kHz, exactly 10.0s (160,000 samples).
        Implements the multi-window combination from the technical reference:
            raw_prob = 0.40 * full_10s_prob + 0.60 * recent_2s_prob
        """
        full_prob = self._infer_single(waveform_10s)

        # Most recent 2 seconds, zero-padded to 10s to match training input shape
        recent_2s = waveform_10s[-int(2.0 * self.sr):]
        padded = np.zeros(int(config.AST_DURATION_S * self.sr), dtype=np.float32)
        padded[: len(recent_2s)] = recent_2s
        recent_prob = self._infer_single(padded)

        raw_prob = 0.40 * full_prob + 0.60 * recent_prob
        return float(raw_prob)

    def predict_batch(self, list_of_waveforms):
        """Non-fused single-window scoring, for offline calibration only."""
        scores = [self._infer_single(w) for w in list_of_waveforms]
        return np.array(scores)


class EMASmoother:
    """Exponential moving average smoother, alpha=0.4 per your AST design."""
    def __init__(self, alpha=None):
        self.alpha = alpha or config.EMA_ALPHA
        self.state = None

    def update(self, raw_value):
        if self.state is None:
            self.state = raw_value
        else:
            self.state = self.alpha * raw_value + (1 - self.alpha) * self.state
        return self.state

    def reset(self):
        self.state = None