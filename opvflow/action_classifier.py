#!/usr/bin/env python
"""
Temporal action classifier (inference only).

Consumes a sliding window of `window` frames; each frame carries up to
`pose_vec_dim` OPVFlow points with the features (x, y, angle, speed).
"""

import collections
import math

import numpy as np
import torch
import torch.nn as nn

from .paths import LSTM_WEIGHTS

# Binary model: "fall" against everything else. The order defines the index the
# LSTM predicts (fall=0, standard=1) and must match the training script.
CLASS_NAMES = ("fall", "standard")


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, num_classes=len(CLASS_NAMES),
                 hidden_size1=32, hidden_size2=64, dropout=0.2):
        super().__init__()
        # The dropout argument of nn.LSTM only applies between stacked layers
        # (num_layers>1); since each LSTM here has a single layer, we apply
        # Dropout manually in between.
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.fc1 = nn.Linear(hidden_size2, 64)
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, T, F)  e.g. (B, 12, 80)
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = out[:, -1, :]
        out = torch.relu(self.fc1(out))
        out = self.drop_fc(out)
        return self.fc2(out)


class ActionClassifier:
    """Keeps the sliding window and classifies the action of the current frame."""

    def __init__(
        self,
        checkpoint_path=LSTM_WEIGHTS,
        class_names=CLASS_NAMES,
        window=12,
        pose_vec_dim=20,
        num_features=4,      # (x, y, angle, speed)
        img_size=416.0,
        device=None,
    ):
        self.class_names = list(class_names)
        self.window = window
        self.pose_vec_dim = pose_vec_dim
        self.num_features = num_features
        self.img_size = float(img_size)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.model = LSTMClassifier(
            input_size=pose_vec_dim * num_features,
            num_classes=len(self.class_names),
        ).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.eval()
        print(f"[ActionClassifier] Weights loaded: {checkpoint_path}")

        self.buffer = collections.deque(maxlen=window)

    def push(self, frame_features):
        """Append a frame to the window. `frame_features`: list of [x, y, ang_deg, speed]."""
        # truncate only; padding is applied post-normalisation in _process_pose
        self.buffer.append(frame_features[:self.pose_vec_dim])

    @property
    def ready(self):
        return len(self.buffer) >= self.window

    @torch.no_grad()
    def predict(self):
        """Return (label, probability_in_%), or ("", 0.0) while the window is not full."""
        if not self.ready:
            return "", 0.0

        features = self._process_pose()
        x = torch.tensor(features, dtype=torch.float32)
        x = x.view(1, self.window, self.pose_vec_dim * self.num_features).to(self.device)

        logits = self.model(x)                                   # (1, num_classes)
        prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_class = int(np.argmax(prob))

        return self.class_names[pred_class], float(np.max(prob)) * 100.0

    def _process_pose(self):
        """
        Normalise the window and return a 1D vector of size
        window * pose_vec_dim * num_features. Zero padding is applied
        post-normalisation, so that a missing point stays distinguishable
        from real signal.
        """
        all_features = []

        for features_frame in self.buffer:
            for point in features_frame:
                x, y = point[:2]
                angle = point[2]
                speed = point[3]

                f1 = (np.array([x, y], dtype=float) / self.img_size) * 2.0 - 1.0
                f2 = np.array([_wrap_to_pi(angle) / np.pi], dtype=float)
                # signed speed: dist = (norm/height)*100, so /100 lands in [-1,1]
                fd = np.clip(np.array([float(speed) / 100.0]), -1.0, 1.0)

                all_features.append(np.concatenate([f1, f2, fd]))  # 2 + 1 + 1 = 4

            # post-normalisation padding: zeros = missing point
            for _ in range(self.pose_vec_dim - len(features_frame)):
                all_features.append(np.zeros(self.num_features, dtype=float))

        return np.stack(all_features, axis=0).ravel()


def _wrap_to_pi(angle_rad):
    """Return the angle in the [-pi, pi] range."""
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi
