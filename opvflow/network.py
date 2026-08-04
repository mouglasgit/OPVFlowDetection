#!/usr/bin/env python
"""
OPVFlow - architecture and decoding (inference only).

ANCHOR-FREE line detector (1 prediction per cell per scale):
- Centre (cx, cy) anchored to the grid (sigmoid + grid * stride), in pixels
- Angle in radians (pi * tanh)
- Three scales: p6 (stride 32), p5 (stride 16), p4 (stride 8)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ResNet34Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        # No ImageNet weights: at inference the OPVFlow checkpoint overwrites the
        # whole backbone, so downloading them would waste time and bandwidth.
        resnet = models.resnet34(weights=None)
        self.conv1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x  = self.conv1(x)
        c3 = self.layer1(x)  # [B,  64, H/4,  W/4]
        c4 = self.layer2(c3) # [B, 128, H/8,  W/8]
        c5 = self.layer3(c4) # [B, 256, H/16, W/16]
        c6 = self.layer4(c5) # [B, 512, H/32, W/32]
        return c3, c4, c5, c6


class SPP(nn.Module):
    def __init__(self, pool_sizes=[5, 9, 13]):
        super().__init__()
        self.maxpools = nn.ModuleList([nn.MaxPool2d(ps, 1, ps//2) for ps in pool_sizes])

    def forward(self, x):
        feats = [x] + [pool(x) for pool in self.maxpools]
        return torch.cat(feats, dim=1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, s=1):
        super().__init__()
        p = (k - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class OPVFlowBlock(nn.Module):
    def __init__(self, in_ch, f):
        super().__init__()
        self.conv1 = ConvBlock(in_ch,   f,   1)
        self.conv2 = ConvBlock(f,     2*f,   3)
        self.conv3 = ConvBlock(2*f,     f,   1)
        self.conv4 = ConvBlock(f,     2*f,   3)
        self.conv5 = ConvBlock(2*f,     f,   1)
        self.conv6 = ConvBlock(f,     2*f,   3)

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x); x = self.conv4(x)
        route = self.conv5(x)
        out   = self.conv6(route)
        return route, out


class FPN_PANet(nn.Module):
    def __init__(self, c3, c4, c5, c6, out_channels=256):
        super().__init__()
        self.l3 = nn.Conv2d(c3, out_channels, 1)
        self.l4 = nn.Conv2d(c4, out_channels, 1)
        self.l5 = nn.Conv2d(c5, out_channels, 1)
        self.l6 = nn.Conv2d(c6, out_channels, 1)

        self.s3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.s4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.s5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.down4 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
        self.down5 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, c3, c4, c5, c6):
        p6 = self.l6(c6)
        p5 = self.l5(c5) + F.interpolate(p6, size=c5.shape[2:], mode="nearest")
        p4 = self.l4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="nearest")
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="nearest")

        p5 = self.s5(p5)
        p4 = self.s4(p4)
        p3 = self.s3(p3)

        p4 = p4 + self.down4(p3)
        p5 = p5 + self.down5(p4)

        return p3, p4, p5, p6


class OPVFlow(nn.Module):
    def __init__(self, class_num, use_spp=True, use_fpn_panet=True):
        super().__init__()
        self.class_num = class_num
        self.use_spp = use_spp
        self.use_fpn_panet = use_fpn_panet

        self.backbone = ResNet34Backbone()

        if use_spp:
            self.spp = SPP([5, 9, 13])
            self.conv_after_spp = nn.Conv2d(512 * 4, 512, kernel_size=1)

        if use_fpn_panet:
            self.fpn_panet = FPN_PANet(64, 128, 256, 512, out_channels=256)
        else:
            # No FPN/PANet: isolated 1x1 projections, no top-down/bottom-up fusion
            self.proj4 = nn.Conv2d(128, 256, kernel_size=1)
            self.proj5 = nn.Conv2d(256, 256, kernel_size=1)
            self.proj6 = nn.Conv2d(512, 256, kernel_size=1)

        # Heads: 1 prediction per cell -> out_ch = (4 + C)
        out_ch = 4 + class_num
        self.opvflow_block1 = OPVFlowBlock(256, 256)   # p6
        self.pred1 = nn.Conv2d(512, out_ch, kernel_size=1)

        self.opvflow_block2 = OPVFlowBlock(256, 128)   # p5
        self.pred2 = nn.Conv2d(256, out_ch, kernel_size=1)

        self.opvflow_block3 = OPVFlowBlock(256, 64)    # p4
        self.pred3 = nn.Conv2d(128, out_ch, kernel_size=1)

    def forward(self, x):
        c3, c4, c5, c6 = self.backbone(x)
        if self.use_spp:
            c6 = self.spp(c6)
            c6 = self.conv_after_spp(c6)

        if self.use_fpn_panet:
            _, p4, p5, p6 = self.fpn_panet(c3, c4, c5, c6)
        else:
            p4 = self.proj4(c4)
            p5 = self.proj5(c5)
            p6 = self.proj6(c6)

        _, out1 = self.opvflow_block1(p6); pred1 = self.pred1(out1)  # stride 32
        _, out2 = self.opvflow_block2(p5); pred2 = self.pred2(out2)  # stride 16
        _, out3 = self.opvflow_block3(p4); pred3 = self.pred3(out3)  # stride 8

        return [pred1, pred2, pred3]


def remap_legacy_state_dict(state_dict):
    """
    The head blocks used to be named `olfd_block{1,2,3}`; checkpoints trained
    before the rename store the keys with that prefix. Translate them to
    `opvflow_block{1,2,3}` so the old weights keep loading.
    """
    return {
        k.replace("olfd_block", "opvflow_block", 1) if k.startswith("olfd_block") else k: v
        for k, v in state_dict.items()
    }


def reorg_layer(feature_map, img_size, num_classes):
    """
    feature_map: [B, 4+C, Gh, Gw]  -> returns:
      pred_line   : [B, Gh, Gw, 1, 3]           in ABS (px) as [x1, y1, angle(rad)]
      conf_logits : [B, Gh, Gw, 1, 1]
      prob_logits : [B, Gh, Gw, 1, C]
    """
    B, C, Gh, Gw = feature_map.shape
    t = feature_map.permute(0, 2, 3, 1).contiguous()         # [B, Gh, Gw, 4+C]

    raw_c       = t[..., 0:2]                                # [B, Gh, Gw, 2] (px, py offsets)
    raw_angle   = t[..., 2:3]                                # [B, Gh, Gw, 1]
    conf_logits = t[..., 3:4].unsqueeze(3)                   # [B, Gh, Gw, 1, 1]
    prob_logits = t[..., 4:].unsqueeze(3)                    # [B, Gh, Gw, 1, C]

    # cell grid (x runs 0..Gw-1, y runs 0..Gh-1)
    y, x = torch.meshgrid(
        torch.arange(Gh, device=feature_map.device),
        torch.arange(Gw, device=feature_map.device),
        indexing='ij'
    )
    grid = torch.stack((x, y), dim=-1).float()               # [Gh, Gw, 2]

    W, H = img_size
    stride = torch.tensor([W / float(Gw), H / float(Gh)],
                          device=feature_map.device).view(1, 1, 1, 2)
    grid_exp = grid.view(1, Gh, Gw, 2)

    # absolute coordinates (px) within the cell: sigmoid in (0,1)
    cxy = (torch.sigmoid(raw_c) + grid_exp) * stride         # [B, Gh, Gw, 2]

    # angle in radians: tanh in [-1,1] -> scaled to [-pi, pi]
    angle = math.pi * torch.tanh(raw_angle)                  # [B, Gh, Gw, 1]

    pred_line = torch.cat([cxy, angle], dim=-1).unsqueeze(3) # [B, Gh, Gw, 1, 3]

    return pred_line, conf_logits, prob_logits


def decode_batch(preds, img_size, num_classes, conf_thresh=0.15):
    centers_angles_list, obj_list, prob_list = [], [], []
    for f in preds:
        pred_line, conf_logits, prob_logits = reorg_layer(f, img_size, num_classes)
        B = pred_line.shape[0]
        centers_angles_list.append(pred_line.view(B, -1, 3))           # [B, N, 3]
        obj_list.append(torch.sigmoid(conf_logits).view(B, -1, 1))     # [B, N, 1]
        if num_classes > 1:
            prob_list.append(torch.sigmoid(prob_logits).view(B, -1, num_classes))

    centers_angles = torch.cat(centers_angles_list, dim=1)             # [B, Ntot, 3]
    obj_all        = torch.cat(obj_list,          dim=1).squeeze(-1)   # [B, Ntot]

    if num_classes == 1:
        scores_max = obj_all
        labels     = torch.zeros_like(scores_max, dtype=torch.long)
    else:
        probs_all  = torch.cat(prob_list, dim=1)                        # [B, Ntot, C]
        scores_all = obj_all.unsqueeze(-1) * probs_all                  # [B, Ntot, C]
        scores_max, labels = torch.max(scores_all, dim=-1)

    masks = scores_max > conf_thresh
    return centers_angles, scores_max, labels, masks
