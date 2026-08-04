#!/usr/bin/env python
"""
Default paths anchored at the project root.

Resolved from the location of this file rather than the working directory, so
the scripts run from anywhere.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
VIDEO_DIR = ROOT / "video"

OPVFLOW_WEIGHTS = str(WEIGHTS_DIR / "opvflow.pth")
LSTM_WEIGHTS = str(WEIGHTS_DIR / "opvflow_lstm.pt")
DEFAULT_VIDEO = str(VIDEO_DIR / "test_cam.avi")
