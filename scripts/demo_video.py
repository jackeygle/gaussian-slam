"""Join the finished clips into one captioned demo (1280x720) and save a contact sheet to check it."""
import subprocess
import cv2, numpy as np
W, H, BAR = 1280, 720, 64
font = cv2.FONT_HERSHEY_DUPLEX


def put(im, s, y, k=1., c=(30, 30, 30), x=None):
    x = (W - cv2.getTextSize(s, font, k, 1)[0][0]) // 2 if x is None else x
    cv2.putText(im, s, (x, y), font, k, c, 1, cv2.LINE_AA)


def card(lines, sec):
    im = np.full((H, W, 3), 250, np.uint8); y = (H - 62 * len(lines)) // 2 + 40
    for k, s in lines: put(im, s, y, k); y += 62
    for _ in range(int(30 * sec)): yield im


def clip(path, caption, step=1, stop=None):
    v = cv2.VideoCapture(path); i = 0; n = 0
    while True:
        ok, f = v.read()
        if not ok or (stop and i >= stop): break
        i += 1
        if (i - 1) % step: continue
        s = min(W / f.shape[1], (H - BAR) / f.shape[0]); f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        im = np.full((H, W, 3), 250, np.uint8); y, x = BAR + (H - BAR - f.shape[0]) // 2, (W - f.shape[1]) // 2
        im[y:y + f.shape[0], x:x + f.shape[1]] = f; put(im, caption, 42, .85); n += 1
        yield im
    assert n, path


parts = [card([(1.5, "Gaussian-splatting SLAM"), (1.5, "in rooms with moving people"), (.8, "RGB-D camera, no training on the scenes")], 3),
         clip("results/walking_xyz_compare.mp4", "Same video, mapped with and without the people (2x)", 2),
         clip("results/walking_xyz_nopeople_v3/orbit.mp4", "The 3D map, seen from new viewpoints"),
         clip("results/walking_xyz_nopeople_v3/find.mp4", "Type a phrase, find the object in the map"),
         clip("results/fr1_desk_v2/find.mp4", "The same search on another desk"),
         card([(1.1, "Camera position error with people walking (cm)"), (.9, "walking_xyz 1.2    walking_static 0.4"),
               (.9, "walking_halfsphere 1.8    walking_rpy 3.8"), (.7, "TUM RGB-D benchmark, RMSE, mean of 3 runs")], 5)]
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", "results/demo.mp4"], stdin=subprocess.PIPE)
keep = []; n = 0
for part in parts:
    fr = []
    for im in part:
        ff.stdin.write(im.tobytes()); n += 1
        if n % 30 == 0: fr.append(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA))
    keep += [fr[len(fr) // 3], fr[-2]]
ff.stdin.close(); assert ff.wait() == 0
cv2.imwrite("results/demo_sheet.png", np.vstack([np.hstack(keep[i:i + 3]) for i in range(0, len(keep), 3)]))
print(n / 30, "seconds")
