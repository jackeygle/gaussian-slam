"""Open-vocabulary object layer on top of a finished Gaussian map.

SAM 2 cuts selected views into masks, SigLIP 2 turns each mask into a vector in
a joint image-text space, and masks from different views that cover the same
Gaussians are fused into one 3D object. Any phrase can then be compared with
the stored object vectors; no detector is rerun per query.
"""
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

SAM, CLIP = "facebook/sam2.1-hiera-base-plus", "google/siglip2-so400m-patch14-384"


def draw(g, w2c, K, H, W, rgb=None, bg=None):
    """Colour, expected depth and alpha of a map dict seen from w2c."""
    q = torch.zeros(len(g["xyz"]), 4, device="cuda"); q[:, 0] = 1
    out, a, _ = rasterization(g["xyz"], q, g["scale"].exp().expand(-1, 3), g["opacity"].sigmoid(),
                              g["rgb"].clamp(0, 1) if rgb is None else rgb, w2c[None], K[None], W, H,
                              near_plane=.01, far_plane=100., render_mode="RGB+ED")
    im = out[0, ..., :3]
    return (im if bg is None else im + (1 - a[0]) * bg), out[0, ..., 3], a[0, ..., 0]


def visible_pixels(g, w2c, K, H, W):
    """For every Gaussian: flat pixel index of its centre, or -1 when hidden or out of view."""
    _, d, a = draw(g, w2c, K, H, W)
    c = g["xyz"] @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[:, 2]; uv = (c @ K.T)[:, :2] / z.clamp(min=1e-6)[:, None]
    u, v = uv.round().long().unbind(1)
    ok = (z > .05) & (u >= 0) & (v >= 0) & (u < W) & (v < H) & (g["opacity"].sigmoid() > .3)
    pix = torch.where(ok, v.clamp(0, H - 1) * W + u.clamp(0, W - 1), 0)
    ok &= ((z - d.flatten()[pix]).abs() < .02 + .02 * z) & (a.flatten()[pix] > .5)
    return torch.where(ok, pix, -1)


class Encoder:
    """SigLIP 2 image and text vectors, unit length."""
    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        self.net = AutoModel.from_pretrained(CLIP, dtype=torch.float16).cuda().eval()
        self.proc = AutoProcessor.from_pretrained(CLIP)

    @torch.no_grad()
    def text(self, phrases):
        x = self.proc(text=[f"this is a photo of {p.lower()}." for p in phrases], padding="max_length",
                      max_length=64, truncation=True, return_tensors="pt").to("cuda")
        return F.normalize(self.net.get_text_features(**x).float(), dim=1)

    @torch.no_grad()
    def crops(self, im, masks):
        """im: HxWx3 float tensor, masks: NxHxW bool. Mean of plain and background-greyed crops."""
        H, W = masks.shape[1:]; batch = []
        for m in masks:
            v, u = torch.nonzero(m, as_tuple=True)
            x0, x1, y0, y1 = u.min().item(), u.max().item() + 1, v.min().item(), v.max().item() + 1
            r = int(max(x1 - x0, y1 - y0, 24) * .6)       # square crop with 20% context
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            for src in (im, torch.where(m[..., None], im, .5)):
                sq = torch.full((2 * r, 2 * r, 3), .5, device="cuda")
                a, b, c, d = max(cy - r, 0), min(cy + r, H), max(cx - r, 0), min(cx + r, W)
                sq[a - cy + r:b - cy + r, c - cx + r:d - cx + r] = src[a:b, c:d]
                batch.append(F.interpolate(sq.permute(2, 0, 1)[None], (384, 384), mode="bilinear", antialias=True)[0])
        out = []
        for i in range(0, len(batch), 64):
            x = (torch.stack(batch[i:i + 64]).clamp(0, 1) * 2 - 1).half()
            out.append(F.normalize(self.net.get_image_features(pixel_values=x).float(), dim=1))
        return F.normalize(torch.cat(out).view(len(masks), 2, -1).mean(1), dim=1)


def fuse(views, n, min_iou=.3, min_sim=.65, min_views=3):
    """Merge per-view masks into 3D objects.

    views: list of (pixel index per Gaussian, NxP flat bool masks, NxD features).
    A mask joins the object whose currently visible Gaussians it overlaps best
    (IoU, so a key on a keyboard does not swallow the keyboard).
    Returns member (OxN bool), feature (OxD), number of supporting views.
    """
    hit = torch.zeros(0, n, dtype=torch.uint8, device="cuda"); seen = hit.clone()
    feat, count = None, torch.zeros(0, device="cuda")
    for pix, masks, f in views:
        pix, masks, f = pix.cuda(), masks.cuda(), f.cuda()
        vis = pix >= 0
        S = masks[:, pix.clamp(min=0)] & vis
        keep = S.sum(1) >= 30; S, f = S[keep], f[keep]
        if not len(S):
            continue
        new = torch.ones(len(S), dtype=torch.bool, device="cuda")
        if len(hit):
            idx = torch.nonzero(vis)[:, 0]
            A = S[:, idx].float(); B = (hit[:, idx] * 2 > seen[:, idx]).float()
            inter = A @ B.T
            iou = inter / (A.sum(1)[:, None] + B.sum(1)[None] - inter).clamp(min=1)
            sim = f @ F.normalize(feat, dim=1).T
            score = torch.where((iou > min_iou) & (sim > min_sim), iou, 0.)
            while score.max() > 0:                       # one mask per object and view
                m, o = divmod(score.argmax().item(), score.shape[1])
                hit[o] += S[m]; seen[o] += vis; feat[o] += f[m]; count[o] += 1; new[m] = False
                score[m] = 0; score[:, o] = 0
        s = S[new]
        hit = torch.cat([hit, s.to(torch.uint8)]); seen = torch.cat([seen, vis.to(torch.uint8).expand(len(s), -1)])
        feat = f[new].clone() if feat is None else torch.cat([feat, f[new]])
        count = torch.cat([count, torch.ones(len(s), device="cuda")])
    ok = count >= min_views
    member, feat, count = hit[ok] * 2 > seen[ok], feat[ok], count[ok]
    # Drop near-duplicates, keeping the better supported one.
    order = count.argsort(descending=True); member, feat, count = member[order], feat[order], count[order]
    m = member.half(); inter = torch.stack([(m[i:i + 1].float() @ m.float().T)[0] for i in range(len(m))]) if len(m) else m
    size = member.sum(1).float(); iou = inter / (size[:, None] + size[None] - inter).clamp(min=1)
    good = []
    for i in range(len(m)):
        if size[i] >= 30 and all(iou[i, j] < .6 for j in good):
            good.append(i)
    return member[good], F.normalize(feat[good], dim=1), count[good]
