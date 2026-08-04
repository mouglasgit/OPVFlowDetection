#!/usr/bin/env python
"""OPVFlow detector wrapper: loads the checkpoint and runs single-frame inference."""

import cv2
import math
import torch
import numpy as np
from .network import OPVFlow, decode_batch, remap_legacy_state_dict
from .paths import OPVFLOW_WEIGHTS

class ModelOPVFlow:
    def __init__(
        self,
        class_names=('person',),
        new_size=(416, 416),
        checkpoint_path=OPVFLOW_WEIGHTS,
        conf_thresh=0.45,
        device=None,
    ):
        self.classes = {i: name.strip() for i, name in enumerate(class_names)}
        self.num_classes = len(self.classes)

        self.new_size = tuple(map(int, new_size))
        self.conf_thresh = float(conf_thresh)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Load the weights first: the new format carries the ablation config in the
        # payload, so we must read it before building OPVFlow with the right flags.
        state = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            ablation_cfg = state.get("ablation_cfg", {"spp": True, "fpn": True})
            sd = state["state_dict"]
            print(f"[OPV-Flow] Checkpoint ablation='{state.get('ablation','?')}' cfg={ablation_cfg}")
        else:
            # legacy format (bare state_dict) -> assume the full neck
            ablation_cfg = {"spp": True, "fpn": True}
            sd = state

        self.model = OPVFlow(
            self.num_classes,
            use_spp=ablation_cfg["spp"],
            use_fpn_panet=ablation_cfg["fpn"],
        ).to(self.device).eval()

        self.model.load_state_dict(remap_legacy_state_dict(sd))
        print(f"[OPV-Flow] Weights loaded: {checkpoint_path}")

    @staticmethod
    def _draw_oriented_arrow(img, origin_xy, angle_deg, length=24, color=(0, 255, 0), thickness=2, tip=0.25):
        x0, y0 = int(origin_xy[0]), int(origin_xy[1])
        rad = math.radians(angle_deg)
        x1 = int(round(x0 + length * math.cos(rad)))
        y1 = int(round(y0 + length * math.sin(rad)))
        cv2.arrowedLine(img, (x0, y0), (x1, y1), color, thickness, tipLength=tip)

    def _preprocess(self, bgr_image):
        """Resize to new_size, BGR->RGB, [0..1], CHW tensor"""
        img = cv2.resize(bgr_image, self.new_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ten = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return ten

    @torch.no_grad()
    def predict(self, bgr_image):
        """
        Input: BGR frame (H,W,3)
        Output: list of dicts:
            [{'point':[x,y], 'label':str, 'angle_deg':float, 'angle_rad':float, 'score':float}, ...]
        """
        h_ori, w_ori = bgr_image.shape[:2]

        inp = self._preprocess(bgr_image)
        preds = self.model(inp)  # [p6, p5, p4]
        centers_angles, scores_max, labels, masks = decode_batch(
            preds, self.new_size, self.num_classes, conf_thresh=self.conf_thresh
        )

        m = masks[0]  # B=1 (video)
        if m.sum().item() == 0:
            return []

        ca = centers_angles[0][m].detach().cpu().numpy()      # [M, 3] -> (x, y, angle_rad)
        sc = scores_max[0][m].detach().cpu().numpy()          # [M]
        lb = labels[0][m].detach().cpu().numpy()              # [M]

        # Rescale (x,y) only back to the original size; the angle stays in radians
        sx = w_ori / float(self.new_size[0])
        sy = h_ori / float(self.new_size[1])
        ca[:, 0] *= sx
        ca[:, 1] *= sy

        outputs = []
        for i in range(ca.shape[0]):
            x = float(np.clip(ca[i, 0], 0, w_ori - 1))
            y = float(np.clip(ca[i, 1], 0, h_ori - 1))
            ang_rad = float(ca[i, 2])
            ang_deg = ang_rad * 180.0 / math.pi
            score = float(sc[i])
            name = self.classes[int(lb[i])]
            outputs.append({
                'point': [x, y],
                'label': name,
                'angle_deg': ang_deg,
                'angle_rad': ang_rad,
                'score': score
            })
        return outputs
