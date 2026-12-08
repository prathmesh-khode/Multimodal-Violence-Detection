"""
wrappers/dl_wrapper.py — R3D-18 video model wrapper.
Uniform interface: predict(frame_buffer) -> raw_score in [0,1]
frame_buffer: list of 16 preprocessed (H,W,C) numpy arrays, already
normalised exactly as during training (see your existing dataset.py).
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18

import config


class ViolenceModel(nn.Module):
    """Must match the architecture used during training EXACTLY."""
    def __init__(self):
        super().__init__()
        self.backbone = r3d_18(weights=None)   # weights loaded from checkpoint
        self.backbone.fc = nn.Identity()
        self.temporal = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.classifier = nn.Linear(512, 2)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.temporal(feat)
        return self.classifier(feat)


class DLWrapper:
    def __init__(self, checkpoint_path=None, device=None):
        self.device = torch.device(device or config.DL_DEVICE
                                    if torch.cuda.is_available() else "cpu")
        self.model = ViolenceModel().to(self.device)

        ckpt_path = checkpoint_path or config.DL_CHECKPOINT
        raw = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state_dict = raw.get("model_state", raw.get("state_dict", raw)) \
                     if isinstance(raw, dict) else raw
        self.model.load_state_dict(state_dict)
        self.model.eval()

        print(f"[DLWrapper] Loaded R3D-18 from {ckpt_path} on {self.device}")

    @torch.no_grad()
    def predict(self, frame_buffer):
        """
        frame_buffer: list of 16 (H,W,C) float32 arrays, already
        resized to 224x224 and normalised with Kinetics mean/std.
        Returns: raw violence probability (float, uncalibrated)
        """
        clip = np.stack(frame_buffer, axis=0)            # (T,H,W,C)
        clip = clip.transpose(3, 0, 1, 2)[np.newaxis]     # (1,C,T,H,W)
        tensor = torch.from_numpy(clip.astype(np.float32)).to(self.device)

        logits = self.model(tensor)
        prob = torch.softmax(logits, dim=1)[0, 1].item()  # index 1 = violence
        return float(prob)

    def predict_batch(self, list_of_frame_buffers):
        """Batched version for calibration/offline scoring."""
        clips = []
        for buf in list_of_frame_buffers:
            clip = np.stack(buf, axis=0).transpose(3, 0, 1, 2)
            clips.append(clip)
        batch = np.stack(clips, axis=0)
        tensor = torch.from_numpy(batch.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return probs
