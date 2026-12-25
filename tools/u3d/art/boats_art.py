"""Draws the painted ornament for kit/boats.py. Run with the system Python: python art/boats_art.py [name ...]"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
SS = 3                                                          # drawn larger, then made smaller: soft edges


class Canvas:
    """x to the right, y UP, both 0..w and 0..h in own units; res: pixels per unit"""

    def __init__(self, w, h, res=100, bg=None):
        self.w, self.h, self.k = w, h, res * SS
        self.im = Image.new("RGBA", (int(w * self.k), int(h * self.k)), bg or (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def px(self, P):
        P = np.asarray(P, float).reshape(-1, 2)
        return [(x * self.k, (self.h - y) * self.k) for x, y in P]

    def poly(self, P, c):
        self.d.polygon(self.px(P), fill=c)

    def dot(self, x, y, r, c, ry=None):
        ry = ry or r
        self.d.ellipse([(x - r) * self.k, (self.h - y - ry) * self.k, (x + r) * self.k, (self.h - y + ry) * self.k], fill=c)

    def line(self, P, w, c, n=60):
        """brush stroke along points; w: width, a number or a list from start to end"""
        P = smooth(P, n)
        w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, np.size(w)), np.atleast_1d(w)) / 2
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = np.stack([-T[:, 1], T[:, 0]], 1) * w[:, None]
        self.poly(np.concatenate([P + N, (P - N)[::-1]]), c)
        for q, r in ((P[0], w[0]), (P[-1], w[-1])):
            self.dot(*q, r, c)

    def spiral(self, x, y, r, c, w, turns=1.75, a0=0.0, sign=1, end=.12, tail=None, bulb=0.0):
        """scroll that runs from the radius r inwards; a0: start angle in degrees (or below 7: radians)"""
        a0 = math.radians(a0) if abs(a0) > 7 else a0
        a = np.linspace(0, turns * 2 * np.pi, 90)
        q = r * (1 - (1 - end) * (a / a[-1]) ** .85)
        P = np.stack([x + np.cos(a0 + sign * a) * q, y + np.sin(a0 + sign * a) * q], 1)
        if tail is not None:
            P = np.concatenate([np.asarray(tail, float).reshape(-1, 2), P])
        self.line(P, w, c, 140)
        if bulb:
            self.dot(*P[-1], bulb, c)

    def save(self, name, wear=0.0, seed=0, blur=0.0):
        im = self.im.resize((self.im.width // SS, self.im.height // SS), Image.LANCZOS)
        if wear:                                                # flaked paint
            r = np.random.default_rng(seed)
            q = np.zeros((im.height, im.width))
            for k in (4, 9, 20, 45):
                a = Image.fromarray((r.random((max(2, im.height // k), max(2, im.width // k))) * 255).astype(np.uint8)).resize(im.size, Image.BICUBIC)
                q += np.asarray(a, float) / 255 / 4
            a = np.asarray(im).copy()
            a[..., 3] = (a[..., 3] * np.clip((q - (.30 + wear * .2)) / .04, 0, 1)).astype(np.uint8)
            im = Image.fromarray(a)
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(blur))
        im.save(os.path.join(HERE, name + ".png"))
        print(name, im.size)


def smooth(P, n=60):
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) < 3:
        return P[0] + (P[-1] - P[0]) * np.linspace(0, 1, n)[:, None]
    q = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    out = []
    for i in range(len(q) - 3):
        a, b, c, d = q[i:i + 4]
        t = np.linspace(0, 1, 14, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.concatenate(out + [P[-1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, out[:, k]) for k in (0, 1)], 1)


def feather(c, x, y, a, L, w, cols, eye=None):
    """one plume from x, y in the direction a (degrees)"""
    a = math.radians(a)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    t = np.linspace(0, 1, 20)
    q = np.sin(np.pi * t ** .8) ** .7
    for k, col in enumerate(cols):
        f = 1 - k * .3
        P = np.array([x, y]) + d * (t * L * (1 - k * .06))[:, None]
        c.poly(np.concatenate([P + n * (q * w / 2 * f)[:, None], (P - n * (q * w / 2 * f)[:, None])[::-1]]), col)
    if eye:
        p = np.array([x, y]) + d * L * .72
        c.dot(*p, w * .3, eye[0]), c.dot(*p, w * .16, eye[1])


def cloud(c, x, y, s, col, sign=1):
    for dx, dy, r in ((0, 0, .5), (.62, -.1, .36), (-.6, -.12, .38)):
        c.spiral(x + dx * s * sign, y + dy * s, r * s, col, [.10 * s, .05 * s], 1.4, math.pi * .5, sign, .2)
    c.line([(x - 1.2 * s, y - .42 * s), (x, y - .5 * s), (x + 1.3 * s, y - .4 * s)], [.02 * s, .12 * s, .02 * s], col)


def phoenix():
    """stern board of a Fujian or Guangdong junk: the phoenix on white, between bands of flowers"""
    W, H = 10, 7
    c = Canvas(W, H, 130)
    red, dk, blu, grn, gold, ink, wh = "#7d1d14", "#4b120d", "#2d4a66", "#36583f", "#b58632", "#1b1613", "#cfc6b1"
    t = np.linspace(0, 2 * np.pi, 121)
    oval = lambda f, g: np.stack([W / 2 + np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .8 * W * f, H / 2 + np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .8 * H * g], 1)
    c.poly(oval(.47, .46), wh)
    for i in range(9):                                          # waves below
        x = 1.5 + i * .88
        for r, col in ((.52, blu), (.38, wh), (.27, blu), (.14, wh)):
            c.dot(x, .62 + 1.0 * (abs(i - 4) / 4) ** 2.4, r, col)
    for (f, g, w, col) in ((.462, .449, .15, gold), (.482, .474, .26, dk)):
        P = oval(f, g)
        n = np.stack([P[:, 0] - W / 2, P[:, 1] - H / 2], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        for i in range(120):
            c.poly(np.stack([P[i] - n[i] * w / 2, P[i + 1] - n[i + 1] * w / 2, P[i + 1] + n[i + 1] * w / 2, P[i] + n[i] * w / 2]), col)
    for x, y, s, g in ((1.9, 5.1, .5, 1), (8.2, 5.2, .5, -1), (1.5, 3.4, .34, -1), (8.7, 3.6, .34, 1)):
        cloud(c, x, y, s, blu if s > .4 else red, g)
    for k, a in enumerate(np.linspace(196, 262, 6)):            # tail
        r = math.radians(a)
        L = 3.4 - abs(k - 2.5) * .22
        P = [(4.7, 3.1), (4.7 + math.cos(r) * L * .5, 3.1 + math.sin(r) * L * .42), (4.7 + math.cos(r + .22) * L, 3.1 + math.sin(r + .22) * L * .62)]
        c.line(P, [.12, .3, .16], red if k % 2 else grn)
        c.line(P, [.03, .08, .03], gold)
        c.dot(*P[-1], .26, blu), c.dot(*P[-1], .17, gold), c.dot(*P[-1], .09, red)
    for s in (-1, 1):                                           # wings
        for k in range(9):
            feather(c, 5.0 + s * (.25 + k * .10), 3.5 + k * .03, 90 - s * (18 + k * 9.5), 2.5 - k * .13, .36, (ink, (blu, grn, red)[k % 3], gold))
        for k in range(7):
            feather(c, 5.0 + s * .2, 3.45, 90 - s * (28 + k * 12), 1.25 - k * .05, .3, (ink, red if k % 2 else gold))
    c.line([(5.1, 2.75), (4.95, 3.4), (5.2, 4.1), (5.05, 4.75), (5.35, 5.2)], [.5, .95, .5, .3, .36], ink)
    c.line([(5.1, 2.8), (4.95, 3.4), (5.2, 4.1), (5.05, 4.75), (5.35, 5.2)], [.4, .82, .4, .2, .26], red)
    Q = smooth([(5.1, 2.8), (4.95, 3.4), (5.2, 4.1), (5.05, 4.75), (5.35, 5.2)], 22)
    for k in range(1, 21):                                      # rows of small feathers
        w = np.interp(k / 21, (0, .25, .5, .75, 1), (.4, .82, .4, .2, .2)) * .36
        for j in np.linspace(-1, 1, 3 if k > 12 else 5):
            x, y = Q[k][0] + j * w, Q[k][1] + .04 * abs(j)
            c.dot(x, y, .085 if k < 13 else .055, dk), c.dot(x, y + .025, .06 if k < 13 else .038, (gold, "#a8453a", gold, grn)[k % 4])
    c.dot(5.4, 5.25, .24, red), c.poly([(5.55, 5.36), (6.02, 5.2), (5.55, 5.12)], gold), c.dot(5.46, 5.31, .07, wh), c.dot(5.47, 5.31, .035, ink)
    for k in range(4):
        c.line([(5.3, 5.42), (5.12 - k * .13, 5.72 - k * .05), (4.86 - k * .16, 5.78 - k * .13)], [.07, .05, .1], (gold, red, blu, grn)[k])
    c.save("boats_phoenix", .06)


def lotus():
    """painted band of flowers and scrolls (Chinese and Vietnamese bulwarks); can be repeated along x"""
    W, H = 8, 2
    c = Canvas(W, H, 90)
    grn, red, gold, wh, blu = "#36583f", "#7d1d14", "#b58632", "#cfc6b1", "#2d4a66"
    x = np.linspace(-1, W + 1, 200)
    c.line(np.stack([x, 1 + .42 * np.sin(x * np.pi / 2)], 1), .09, grn, 300)
    for i in range(-1, 6):
        y = 1 + .42 * (1 if i % 2 == 0 else -1)
        x0 = 1 + i * 2
        if i % 2 == 0:
            for k in range(9):
                feather(c, x0, .75, 90 - 72 + k * 18, .72, .22, (red, wh if k % 2 else "#a8453a"))
            c.dot(x0, .82, .16, gold)
        else:
            for k in range(8):
                feather(c, x0, 1.1, k * 45, .5, .24, (blu, wh))
            c.dot(x0, 1.1, .14, gold)
        for s in (-1, 1):
            c.spiral(x0 + s * .85, 1 - .15 * s, .24, grn, [.08, .04], 1.3, 0, s, .2)
    c.save("boats_lotus", .05)


def puhoro():
    """Maori painting on the bow and stern under the waterline: white and black koru sweeping aft, the red hull shows between them. The bow is on the right"""
    W, H = 8, 1.6
    c = Canvas(W, H, 150)
    wh, bk = "#cfc7b4", "#15110f"
    for row, (y0, sg) in enumerate(((.42, 1), (1.18, -1))):
        for i in range(6):
            x = 7.6 - i * 1.28 - row * .55
            f = 1 - i * .09
            stem = lambda d: [(x + .15, y0 - sg * (.30 + d)), (x - .45, y0 - sg * (.26 + d) * f), (x - .95, y0 + sg * (.02 - d * .4)), (x - 1.02, y0 + sg * .30 * f)]
            c.line(stem(.09), [.02, .13, .16, .10], bk)
            c.line(stem(0), [.03, .15 * f, .19 * f, .12], wh)
            c.spiral(x - .80, y0 + sg * .30 * f, .24 * f, wh, [.13 * f, .10 * f], .85, 180, -sg if sg > 0 else 1, .25, bulb=.115 * f)
            c.line([(x - .35, y0 + sg * .02), (x - .55, y0 + sg * .22), (x - .50, y0 + sg * .40)], [.02, .11 * f, .02], bk)
            c.dot(x - .28, y0 + sg * .22, .055 * f, bk), c.dot(x - .16, y0 + sg * .30, .035 * f, wh)
    c.save("boats_puhoro", .10, 3)


def kowhaiwhai():
    """Maori rafter pattern: a chain of koru in black, white and red, repeats along x; for washstrakes, paddles, boards"""
    W, H = 6, 1
    c = Canvas(W, H, 140, "#5a1c13")
    wh, bk = "#d2cab8", "#17120f"
    for i in range(-1, 5):
        x, s = i * 1.5, 1 if i % 2 == 0 else -1
        m = .5
        c.line([(x, m - s * .38), (x + .45, m - s * .30), (x + .95, m + s * .16), (x + 1.5, m + s * .38)], [.10, .16, .16, .10], bk)
        for k, (dx, dy, r, col) in enumerate(((.42, .14, .26, wh), (1.10, -.16, .24, wh), (.80, .30, .13, bk), (1.42, .02, .12, bk))):
            sg = s if dy > 0 else -s
            c.spiral(x + dx, m + s * dy, r, col, [.10 if r > .2 else .06, .07 if r > .2 else .04], 1.05, -90 * s if dy > 0 else 90 * s, sg, .22, tail=[(x + dx - r * 1.35, m - s * .38 * math.cos(math.pi * (dx - r * 1.35) / 1.5)), (x + dx - r * .75, m + s * dy - (r if dy > 0 else -r) * s * .85)], bulb=.085 if r > .2 else .045)
    for y in (.03, .97):
        c.line([(0, y), (W, y)], .06, bk)
    c.save("boats_kowhaiwhai", 0)


def sunflag():
    """upright white banner with the red sun disc of old Japanese ships"""
    c = Canvas(1, 1.7, 420, "#d6d0c1")
    c.dot(.5, 1.12, .33, "#9a1f18")
    c.save("boats_sunflag", 0)


def tomoeflag():
    """upright navy banner with three white commas"""
    c = Canvas(1, 1.7, 420, "#1c2346")
    for i in range(3):
        a = np.radians(np.linspace(0, 160, 14) + 120 * i + 20)
        q = np.linspace(.12, .33, 14)
        c.line(np.stack([.5 + np.cos(a) * q, 1.15 + np.sin(a) * q], 1), [.17, .19, .15, .08, .01], "#d8d2c4")
        c.dot(.5 + math.cos(a[0]) * .13, 1.15 + math.sin(a[0]) * .13, .098, "#d8d2c4")
    for y in (.10, .16):
        c.line([(.0, y), (1, y)], .025, "#d8d2c4")
    c.save("boats_tomoeflag", 0)


ALL = dict(sunflag=sunflag, tomoeflag=tomoeflag, phoenix=phoenix, lotus=lotus, puhoro=puhoro, kowhaiwhai=kowhaiwhai)
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
