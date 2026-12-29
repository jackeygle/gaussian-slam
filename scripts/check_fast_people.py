"""Small ready-made networks as a quick person mask: overlap with the stored masks of Mask R-CNN, and time per image."""
import sys, time
import cv2, numpy as np, torch, torch.nn.functional as F
from torchvision.models.segmentation import lraspp_mobilenet_v3_large as L, LRASPP_MobileNet_V3_Large_Weights as LW, deeplabv3_mobilenet_v3_large as D, DeepLabV3_MobileNet_V3_Large_Weights as DW
from transformers import SegformerForSemanticSegmentation as S
from gslam.data import TUM
nets = {"lraspp": (L(weights=LW.DEFAULT), 15, lambda o: o["out"]), "deeplab": (D(weights=DW.DEFAULT), 15, lambda o: o["out"]), "segformer": (S.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512"), 12, lambda o: o.logits)}
mean, std = (torch.tensor(x, device="cuda").view(1, 3, 1, 1) for x in ([.485, .456, .406], [.229, .224, .225])); kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)); data = {}
for s in sys.argv[1:]:
    d = TUM(s); I = [i for i in range(0, len(d), 15) if d.people(i) is not None]; data[d.root.name] = [d[i][0] for i in I], np.array([d.people(i) for i in I])
for name, (net, person, out) in nets.items():
    net = net.cuda().eval().half()
    for size in (240, 352, 480):
        def find(im):
            x = F.interpolate((torch.as_tensor(im, device="cuda").permute(2, 0, 1)[None] - mean) / std, size=(size, size * 4 // 3 // 32 * 32), mode="bilinear", antialias=False)
            m = F.interpolate(out(net(x.half())).float(), size=(120, 160), mode="bilinear").argmax(1)[0] == person
            return cv2.dilate(cv2.resize(m.cpu().numpy().astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST), kernel) > 0
        with torch.no_grad():
            for s, (im, B) in data.items():
                [find(x) for x in im[:5]]; t = time.perf_counter(); A = np.array([find(x) for x in im]); ms = 1000 * (time.perf_counter() - t) / len(im)
                print(f"RESULT {name:9s} {size} {s:24s} {ms:5.1f} ms | overlap {(A & B).sum() / (A | B).sum():.3f} missed {(B & ~A).sum() / B.sum():.3f} extra {(A & ~B).sum() / B.sum():.3f}", flush=True)
