"""Check that gsplat renders on this GPU and that gradients reach the camera pose."""
import time, torch
from gsplat import rasterization
d = "cuda"; print(torch.__version__, torch.cuda.get_device_name())
torch.manual_seed(0); n = 100_000
xyz = torch.rand(n, 3, device=d) * torch.tensor([4., 3., 2.], device=d) + torch.tensor([-2., -1.5, 1.], device=d)
quat = torch.tensor([1., 0, 0, 0], device=d).repeat(n, 1)
K = torch.tensor([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]], device=d)[None]
def render(t):
    view = torch.eye(4, device=d); view = torch.cat([torch.cat([view[:3, :3], t[:, None]], 1), view[3:]])
    return rasterization(xyz, quat, torch.full((n, 3), .01, device=d), torch.full((n,), .8, device=d),
                         (xyz - xyz.min(0)[0]) / 4, view[None], K, 640, 480, render_mode="RGB+ED")
t = torch.tensor([.02, 0., 0.], device=d, requires_grad=True)
target = render(torch.zeros(3, device=d))[0].detach()
opt = torch.optim.Adam([t], 1e-3); t0 = time.time()
for i in range(100):
    loss = (render(t)[0] - target).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize()
print("shape", tuple(target.shape), "iters/s", 100 / (time.time() - t0))
print("recovered offset (start 0.02, truth 0):", t.tolist())
assert t.abs().max() < 2e-3
print("SMOKE OK")
