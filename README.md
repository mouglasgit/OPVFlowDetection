# OPVFlow — Oriented Point Velocity Flow for Fall Detection

Reference implementation (inference) of:

> **Oriented Point Velocity Flow (OPVFlow): A Novel Fall Detection Model Using Oriented Point Detection with Optical Flow and LSTM**
> Mouglas E. Nasário Gomes, Paulo S. Gomes de-Mattos-Neto, Bárbara S. Morais
> Universidade Federal de Pernambuco (UFPE), Centro de Informática (CIn), Recife, PE, Brazil

OPVFlow represents visible body regions by **oriented points** — image coordinates plus an
in-plane angle measured against the projected scene vertical — instead of axis-aligned
bounding boxes. A signed, height-normalized displacement feature is estimated by optical
flow, and a stacked LSTM aggregates a 12-frame window into a fall / non-fall decision.

The oriented-point descriptor is a purely image-plane construction: it requires **no
homography estimation, vanishing-point detection, camera intrinsics, or world-plane
calibration**.

---

## Method overview

The pipeline has three stages. Stages (i) and (iii) are learned and trained separately;
stage (ii) has zero trainable parameters.

| Stage | What it does | Code |
|---|---|---|
| (i) Oriented-point detection | Anchor-free detector predicts $(x, y, \theta)$ + confidence per grid cell, at three scales | [`opvflow/network.py`](opvflow/network.py), [`opvflow/detector.py`](opvflow/detector.py) |
| (ii) Motion estimation | Pyramidal Lucas–Kanade tracking with forward–backward validation gives a signed speed per point | [`opvflow/tracker.py`](opvflow/tracker.py) |
| (iii) Temporal classification | Stacked LSTM over a $T{=}12$ window of pooled oriented-point descriptors | [`opvflow/action_classifier.py`](opvflow/action_classifier.py) |

Oriented points are **pooled at the scene level** over all subjects, so the binary decision
does not require persistent per-person identities.

### Architecture summary

**Detector** — input $416\times416\times3$ RGB.

- **Backbone**: ResNet-34 (~21.3M parameters), producing $\{C_3, C_4, C_5, C_6\}$ with
  widths $64/128/256/512$ at strides $4/8/16/32$.
- **SPP**: stride-1 max pooling with $5\times5$, $9\times9$, $13\times13$ kernels,
  concatenated with the unpooled input ($[B, 2048, H/32, W/32]$), then a $1\times1$
  projection back to 512 channels.
- **Neck**: FPN top-down + partial PANet bottom-up, all levels aligned to 256 channels.
  Only $\{P_4, P_5, P_6\}$ feed the heads; $P_3$ participates in bottom-up refinement only.
- **Heads**: anchor-free, one prediction per grid cell, $4 + C$ output channels —
  $(x, y, \theta)$, one objectness logit, and $C$ class logits. Centres are decoded as
  `(sigmoid(raw) + grid) * stride`; the angle as `pi * tanh(raw)`.

**Optical flow** — detections associate to existing tracks by a 60-pixel proximity test;
a new track starts when no stored point is close enough. Endpoints propagate between
consecutive grayscale frames with a $15\times15$ window, 3 pyramid levels
(`maxLevel=2`), and termination at 15 iterations or 0.03 tolerance. A forward–backward
check discards trajectories that fail to track back. Up to $L{=}15$ samples are kept per
track. The signed speed is the displacement between the first and last point of the
track, normalized by the frame height (in %), positive when the motion goes upwards.

**Temporal classifier** — input tensor $(B, 12, 80)$: $T{=}12$ frames, each holding up to
$P{=}20$ oriented points sorted deterministically by image coordinates and encoded by four
normalized features $(x, y, \theta, v)$. Missing points are zero-padded **after**
normalization, so absence stays distinguishable from real signal. Two stacked LSTM layers
(32 → 64 hidden units) with dropout $p{=}0.2$, then the last temporal step enters a
$64\to64$ fully connected layer with ReLU, a second dropout, and a projection to the two
output classes, *fall* and *standard*.

---

## Installation

Tested with Python 3.11, PyTorch 2.0.1 (CUDA 11.7), torchvision 0.15.2, OpenCV 4.11.
A CUDA GPU is used automatically when available; the code falls back to CPU otherwise.

```bash
git clone https://github.com/mouglasgit/OPVFlowDetection.git
cd OPVFlowDetection

python -m venv .venv
source .venv/bin/activate

pip install torch torchvision opencv-python numpy
```

## Download the pre-trained weights

The weights are **not** stored in this repository. Download both files into `weights/`:

| File | Stage | Size | Link |
|---|---|---|---|
| `opvflow.pth` | Oriented-point detector | 117 MB | [Google Drive](https://drive.google.com/file/d/16sEFGgFn3lh37kwVzzEs2PMCNKh4u1UB/view?usp=sharing) |
| `opvflow_lstm.pt` | LSTM temporal classifier | 175 KB | [Google Drive](https://drive.google.com/file/d/1vvEpDX2D6BRTcj0fhkfe61pnw5uUZVYL/view?usp=sharing) |

Or from the command line:

```bash
pip install gdown
gdown 16sEFGgFn3lh37kwVzzEs2PMCNKh4u1UB -O weights/opvflow.pth
gdown 1vvEpDX2D6BRTcj0fhkfe61pnw5uUZVYL -O weights/opvflow_lstm.pt
```

The expected layout after downloading:

```
weights/
├── opvflow.pth
└── opvflow_lstm.pt
```

## Usage

Two entry points. Both accept `--video` with a file path or a webcam index, and resolve
their default paths from the repository root, so they run from any working directory.

**Detection + optical flow** — draws oriented arrows and point trajectories:

```bash
python run_video.py                          # bundled sample video
python run_video.py --video /path/to/clip.mp4
python run_video.py --video 0                # webcam
```

**Detection + optical flow + action classification** — adds the fall / non-fall decision:

```bash
python run_video_actions.py
python run_video_actions.py --video /path/to/clip.mp4 --output out/result.avi
```

Press `q` to quit.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--video` | `video/test_cam.avi` | Video path, or webcam index |
| `--weights` | `weights/opvflow.pth` | Detector checkpoint |
| `--weights_lstm` | `weights/opvflow_lstm.pt` | LSTM checkpoint (`run_video_actions.py`) |
| `--conf` | `0.45` | Detector confidence threshold |
| `--min_dist` | `30` / `60` | Minimum distance (px) to start a new track |
| `--output` | *none* | Output `.avi` path (`run_video_actions.py`) |
| `--fps` | `30.0` | Output video FPS (`run_video_actions.py`) |
| `--delay` | `15` | Per-frame wait in ms (`run_video.py`) |

## Using the package directly

```python
import cv2
from opvflow import ModelOPVFlow, ActionClassifier, OpticalFlowTracker

detector = ModelOPVFlow()          # oriented-point detector
tracker  = OpticalFlowTracker()    # Lucas-Kanade tracking
actions  = ActionClassifier()      # LSTM over a 12-frame window

frame = cv2.imread("frame.png")

velocities = tracker.update(frame)                  # [(x, y, signed_speed), ...]
points = detector.predict(frame)                    # oriented points

features = []
for p in sorted(points, key=lambda p: (p['point'][0], p['point'][1])):
    x, y = p['point']
    tracker.add_point((x, y))
    features.append([x, y, p['angle_deg'], tracker.nearest_speed((x, y), velocities)])

actions.push(features)
label, probability = actions.predict()              # ("", 0.0) until the window fills
```

`ModelOPVFlow.predict()` returns a list of dicts:

```python
{'point': [x, y], 'label': str, 'angle_deg': float, 'angle_rad': float, 'score': float}
```

## Repository layout

```
run_video.py               # entry point: detection + optical flow
run_video_actions.py       # entry point: + action classification
opvflow/
├── network.py             # OPVFlow architecture (backbone, SPP, FPN+PANet, heads) and decoding
├── detector.py            # ModelOPVFlow: checkpoint loading, preprocessing, single-frame inference
├── tracker.py             # OpticalFlowTracker: pyramidal Lucas-Kanade + signed speed
├── action_classifier.py   # LSTMClassifier and ActionClassifier (sliding window)
└── paths.py               # default paths anchored at the repository root
video/test_cam.avi         # sample clip
weights/                   # download target for the checkpoints
```

## Notes on scope and reproducibility

- **This repository contains inference code only.** Training scripts, dataset preparation,
  and the evaluation protocol are not included here.
- **The temporal classifier is binary.** It outputs two classes, `fall` (index 0) and
  `standard` (index 1), trained directly on that target: every non-fall action is
  collapsed into `standard` at training time.
- `CLASS_NAMES` in [`opvflow/action_classifier.py`](opvflow/action_classifier.py) defines
  the index-to-label mapping and **must match the checkpoint**. Replacing the LSTM weights
  without updating this tuple silently mislabels the output.
- The detector checkpoint stores its neck ablation configuration in the payload, and the
  model is rebuilt with the matching flags. Checkpoints predating an internal rename are
  remapped transparently by `remap_legacy_state_dict()`.
- Reported performance in the paper: 0.987 accuracy, 0.978 recall, 1.000 precision and
  0.866 AUC on UP-Fall, with an indicative end-to-end streaming time of 21 ms per frame on
  an NVIDIA RTX 3060.

## Citation

The paper is under review. Please update this entry once the DOI is assigned.

```bibtex
@article{gomes_opvflow,
  title   = {Oriented Point Velocity Flow (OPVFlow): A Novel Fall Detection Model
             Using Oriented Point Detection with Optical Flow and LSTM},
  author  = {Gomes, Mouglas E. Nas{\'a}rio and
             de-Mattos-Neto, Paulo S. Gomes and
             Morais, B{\'a}rbara S.},
  note    = {Under review}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
