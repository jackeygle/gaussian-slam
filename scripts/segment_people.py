"""Person masks for a TUM sequence with a pretrained Mask R-CNN (no training)."""
import sys, time
import cv2, numpy as np, torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights as W
from gslam.data import TUM

data = TUM(sys.argv[1]); out = data.root / "people"; out.mkdir(exist_ok=True)
net = maskrcnn_resnet50_fpn_v2(weights=W.COCO_V1).cuda().eval()
grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))  # cover mask edges and motion blur
t0, area, tiles = time.time(), [], []
for i in range(len(data)):
    im = data[i][0]
    with torch.no_grad():
        r = net([torch.as_tensor(im).permute(2, 0, 1).cuda()])[0]
    k = (r["labels"] == 1) & (r["scores"] > 0.5)
    m = (r["masks"][k, 0] > 0.5).any(0).cpu().numpy().astype(np.uint8) if k.any() else np.zeros(im.shape[:2], np.uint8)
    m = cv2.dilate(m, grow)
    cv2.imwrite(str(out / data.frames[i][1].split("/")[-1]), m * 255)
    area.append(m.mean())
    if i % (len(data) // 12) == 0 and len(tiles) < 12:
        v = im.copy(); v[m > 0] = v[m > 0] * .4 + np.array([.6, 0, 0]); tiles.append(v[::2, ::2])
sheet = np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(3)])
cv2.imwrite(str(data.root / "people_check.png"), (sheet[..., ::-1] * 255).astype(np.uint8))
print(f"{len(data)} frames, {time.time() - t0:.0f} s, person area mean {np.mean(area):.1%} max {max(area):.1%}, frames without a person {np.mean(np.array(area) == 0):.1%}")
