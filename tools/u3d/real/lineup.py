"""The five men side by side: python lineup.py [names] [--new] -> look/line.png. Every man is rendered alone with his shadow (look/al_<name>.png), all with the same light and scale, and set on one ground"""
import os, subprocess, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from sheet import OUT
LOOK = os.path.join(OUT, "look")
HIGH, MID, W, H = 262.0, 121.0, 1700, 1250                      # cm of the picture from top to bottom, its middle, pixels of one man
PLACE = dict(qing=(-262, -4, 1), lakota=(-150, 8, 3), russia=(-41, -6, 0), usa=(64, 8, 4), ottoman=(174, -4, 2))   # cm sideways, degrees he is turned, order from back to front
WIDE = 672                                                      # cm of the picture from left to right


def render(names):
    def one(a):
        i, n = a
        v = "%.1f:3:%.1f:3,0,%.1f" % (-10 + PLACE[n][1], HIGH, MID)
        r = subprocess.run([sys.executable, "show.py", n + ".py", v, "--old", "--alpha", "--size", "%dx%d" % (W, H), "--samples", "56", "--fine", "1.25", "--shots", "stand:0", "--out", "al_" + n, "--queue", ["lead", "lead2", "lead3"][i % 3]], cwd=HERE, capture_output=True, text=True)
        print(n, r.stdout[-200:].strip().splitlines()[-1:], flush=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, enumerate(names)))


def compose():
    k = H / HIGH                                                # pixels per cm
    w = int(WIDE * k)
    y, x = np.mgrid[0:H, 0:w].astype(float)
    z = MID + HIGH / 2 - y / k                                  # height in cm
    t = 1 / (1 + np.exp((z - 14) / 9))                          # ground below, wall above
    u = (x / w - .5) * 2
    wall = np.array([74, 68, 61.0]) * (1.14 - .30 * np.abs(u[..., None]) ** 1.8 - .16 * np.clip((z[..., None] - 90) / 160, 0, 1))
    floor = np.array([112, 105, 96.0]) * (1.10 - .34 * np.abs(u[..., None]) ** 1.8)
    G = wall * (1 - t[..., None]) + floor * t[..., None]
    G += np.random.default_rng(1).normal(0, 1.1, (H, w, 1))
    s = Image.fromarray(G.clip(0, 255).astype(np.uint8)).convert("RGBA")
    for n in sorted(PLACE, key=lambda n: PLACE[n][2]):
        a = np.asarray(Image.open(os.path.join(LOOK, "al_%s.png" % n)).convert("RGBA")).astype(float)
        e = np.minimum(np.arange(a.shape[1]), np.arange(a.shape[1])[::-1]) / 330.0          # the soft shadow runs out before the picture of one man ends
        e, c = np.clip(e, 0, 1) ** 2 * (3 - 2 * np.clip(e, 0, 1)), np.clip((a[..., 3] / 255 - .75) / .2, 0, 1)
        a[..., 3] *= e[None] * (1 - c) + c
        im = Image.fromarray(a.astype(np.uint8))
        at = (int(w / 2 + PLACE[n][0] * k - im.width / 2), 0)
        s.alpha_composite(im, (max(at[0], 0), 0), (max(-at[0], 0), 0, min(im.width, w - at[0]), im.height))
    s = s.convert("RGB")
    s.save(os.path.join(LOOK, "line.png"))
    print("LINE", s.size)


if __name__ == "__main__":
    n = [x for x in sys.argv[1:] if x in PLACE]
    if n or "--new" in sys.argv or not all(os.path.exists(os.path.join(LOOK, "al_%s.png" % x)) for x in PLACE):
        render(n or list(PLACE))
    compose()
