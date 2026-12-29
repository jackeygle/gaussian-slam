"""Finds people in a colour image with ready-made networks (nothing is trained here).

PeopleDetector: Mask R-CNN, accurate, over 100 ms. QuickPeople: LR-ASPP, misses about a tenth of the pixels, about 10 ms.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights as W
from torchvision.models.segmentation import lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights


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


class _Net(torch.nn.Module):
    """Image (HxWx3 in [0, 1]) to a small person mask, all on the GPU."""
    def __init__(self, size):
        super().__init__(); self.net, self.size = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT), size
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = F.interpolate((rgb.permute(2, 0, 1)[None] - self.mean) / self.std, size=self.size, mode="bilinear")
        out = F.interpolate(self.net(x)["out"], size=(self.size[0] // 4, self.size[1] // 4), mode="bilinear")
        return (out.argmax(1)[0] == 15).byte()


class QuickPeople:
    """Works beside the caller: start(image) returns at once, the mask is ready when .result() returns."""
    def __init__(self, size=(480, 640), grow=15):
        net = _Net(size).cuda().eval().half(); example = torch.rand(*size, 3, device="cuda").half()
        with torch.no_grad(): self.net = torch.jit.freeze(torch.jit.trace(net, example))      # runs without holding the interpreter
        self.kernel, self.stream, self.worker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)), torch.cuda.Stream(priority=-1), ThreadPoolExecutor(1)
        for _ in range(5): self.start(np.zeros((*size, 3), np.float32)).result()

    def start(self, rgb):
        return self.worker.submit(self._run, rgb)

    @torch.no_grad()
    def _run(self, rgb):
        with torch.cuda.stream(self.stream): m = self.net(torch.from_numpy(rgb).cuda().half()).cpu().numpy()
        return cv2.dilate(cv2.resize(m, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST), self.kernel) > 0
