#!/usr/bin/env python
"""
OPVFlow - oriented point detection, optical flow and action classification.

Typical use:
    from opvflow import ModelOPVFlow, ActionClassifier, OpticalFlowTracker
"""

from .action_classifier import ActionClassifier, CLASS_NAMES, LSTMClassifier
from .detector import ModelOPVFlow
from .paths import DEFAULT_VIDEO, LSTM_WEIGHTS, OPVFLOW_WEIGHTS, ROOT
from .tracker import OpticalFlowTracker

__all__ = [
    "ModelOPVFlow",
    "ActionClassifier",
    "LSTMClassifier",
    "OpticalFlowTracker",
    "CLASS_NAMES",
    "DEFAULT_VIDEO",
    "LSTM_WEIGHTS",
    "OPVFLOW_WEIGHTS",
    "ROOT",
]
