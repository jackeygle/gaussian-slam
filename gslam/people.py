"""Finds people in a colour image with a ready-made Mask R-CNN (nothing is trained here)."""
import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights as W


class PeopleDetector:
    def __init__(self, min_score=.5, grow=15, size=480, device="cuda"):
        """size: the short image side the network works at; its own default is 800."""
        self.net = maskrcnn_resnet50_fpn_v2(weights=W.COCO_V1, min_size=size).to(device).eval()
        self.min_score, self.kernel, self.device = min_score, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)), device

    @torch.no_grad()
    def __call__(self, rgb):
        """rgb: HxWx3 float in [0, 1]. Returns a boolean image, slightly grown."""
        r = self.net([torch.as_tensor(rgb, device=self.device).permute(2, 0, 1)])[0]
        keep = (r["labels"] == 1) & (r["scores"] > self.min_score)
        m = (r["masks"][keep, 0] > .5).any(0) if keep.any() else torch.zeros(rgb.shape[:2], dtype=torch.bool)
        return cv2.dilate(m.cpu().numpy().astype(np.uint8), self.kernel) > 0
