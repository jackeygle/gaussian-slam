"""Save what a virtual display shows (Xvfb -fbdir) as numbered PNG files: grab_screen.py <framebuffer> <folder> [seconds between]"""
import signal, sys, time
from pathlib import Path
import cv2, numpy as np

src, out, wait = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else .5
out.mkdir(parents=True, exist_ok=True); go = [True]; signal.signal(signal.SIGTERM, lambda *_: go.__setitem__(0, False)); i = 0
while go[0]:
    if src.exists():
        b = src.read_bytes(); h = np.frombuffer(b, ">u4", 25); W, H, line, colours = (int(h[k]) for k in (4, 5, 12, 19)); at = int(h[0]) + 12 * colours
        cv2.imwrite(str(out / f"{i:05d}.png"), np.frombuffer(b, np.uint8, H * line, at).reshape(H, -1, 4)[:, :W, :3]); i += 1
    time.sleep(wait)
