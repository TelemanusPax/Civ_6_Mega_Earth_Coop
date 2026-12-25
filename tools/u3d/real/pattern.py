"""Self-drawn repeating pictures for woven, printed, embroidered and beaded cloth: grey masks or colours, saved in build/u3d/tex. Runs in the system's Python (Pillow).
  tile("damask") -> path; fabric.silk(tile="damask") uses it"""
import math, os
import numpy as np
import mh

TEX = os.path.join(mh.OUT, "tex")
TILES = {}


def tiles(name, cm):
    def f(fn):
        TILES[name] = (fn, cm)
        return fn
    return f


def tile(name, px=1024, again=False):
    """draws a pattern once and returns its file"""
    from PIL import Image
    import hashlib, inspect
    fn, cm = TILES[name]
    k = hashlib.md5((open(__file__, encoding="utf8").read().split("def tile(")[0] + inspect.getsource(fn) + inspect.getsource(Pen) + "".join(inspect.getsource(globals()[g]) for g in fn.__code__.co_names if callable(globals().get(g))) + str(px)).encode()).hexdigest()[:8]
    f = os.path.join(TEX, "%s_%s.png" % (name, k))
    if again or not os.path.exists(f):
        os.makedirs(TEX, exist_ok=True)
        p = Pen(cm, px * 2)
        fn(p)
        Image.fromarray(np.uint8(np.clip(p.done(), 0, 1) * 255)).resize((px, px), Image.LANCZOS).save(f)
    return f


class Pen:
    """draws in cm on a tile that repeats"""

    def __init__(s, cm, px):
        from PIL import Image, ImageDraw
        s.cm, s.px, s.k = cm, px, px / cm
        s.im = Image.new("L", (px, px), 0)
        s.d = ImageDraw.Draw(s.im)

    def dot(s, x, y, r, v=255):
        k = s.k
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                a, b = (x + i * s.cm) * k, (s.cm - y + j * s.cm) * k
                if -r * k < a < s.px + r * k and -r * k < b < s.px + r * k:
                    s.d.ellipse((a - r * k, b - r * k, a + r * k, b + r * k), fill=v)

    def line(s, P, w0, w1=None, v=255):
        """soft line through points, its half width going from w0 over the middle to w1"""
        P = np.asarray(P, float)
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        n = max(8, int(l[-1] / .03))
        t = np.linspace(0, l[-1], n)
        w1 = w0 if w1 is None else w1
        for x, y, u in zip(np.interp(t, l, P[:, 0]), np.interp(t, l, P[:, 1]), t / max(l[-1], 1e-9)):
            s.dot(x, y, w0 + (w1 - w0) * u, v)

    def ring(s, x, y, r, w, v=255):
        a = np.linspace(0, 2 * np.pi, 200)
        s.line(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), w, None, v)

    def spiral(s, x, y, r0, r1, a0, turns, w0, w1, v=255):
        """from the outside (r1) inwards (r0)"""
        t = np.linspace(0, 1, 90)
        r, a = r1 + (r0 - r1) * t ** .8, a0 + 2 * np.pi * turns * t
        P = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)
        s.line(P, w0, w1, v)
        return P

    def leaf(s, x, y, a, l, w, v=255):
        t = np.linspace(0, 1, 30)
        for q in t:
            s.dot(x + math.cos(a) * l * q, y + math.sin(a) * l * q, max(.02, w * math.sin(math.pi * min(1, q * .92 + .06)) ** .8), v)

    def done(s):
        return np.asarray(s.im, float) / 255


def cloud(p, x, y, k=1.0, a=0.0, flip=1, v=255):
    """scrolling cloud with a tail"""
    c, s = math.cos(a) * k, math.sin(a) * k
    T = lambda q: np.stack([x + q[:, 0] * flip * c - q[:, 1] * s, y + q[:, 0] * flip * s + q[:, 1] * c], 1)
    def sp(cx, cy, r0, r1, a0, n, w0, w1):
        t = np.linspace(0, 1, 70)
        r, b = r1 + (r0 - r1) * t ** .8, a0 + 2 * np.pi * n * t
        p.line(T(np.stack([cx + r * np.cos(b), cy + r * np.sin(b)], 1)), w0 * k, w1 * k, v)
    sp(-1.0, .25, .18, .95, -1.2, -1.35, .17, .10)
    sp(1.0, .25, .18, .95, math.pi + 1.2, 1.35, .17, .10)
    sp(0, 1.25, .16, .85, -1.9, 1.3, .17, .10)
    t = np.linspace(0, 1, 40)
    p.line(T(np.stack([-1.6 + 5.2 * t, -.75 - .55 * np.sin(t * 5.0) * (1 - .3 * t)], 1)), .20 * k, .05 * k, v)
    p.line(T(np.stack([-.3 + 2.8 * t, -1.25 - .35 * np.sin(t * 4.2)], 1)), .13 * k, .04 * k, v)


def roundel(p, x, y, R=3.9, a0=0.0, v=255):
    """medallion: two rings, pearls between them, five scrolls round a pearl"""
    p.ring(x, y, R, .13, v), p.ring(x, y, R * .86, .05, v)
    for i in range(28):
        a = i * 2 * math.pi / 28
        p.dot(x + math.cos(a) * R * .93, y + math.sin(a) * R * .93, .075, v)
    p.dot(x, y, .42, v)
    p.ring(x, y, .72, .05, v)
    for i in range(5):
        a = a0 + i * 2 * math.pi / 5
        t = np.linspace(0, 1, 80)
        r = 1.0 + (R * .74 - 1.0) * t ** .9
        b = a + 1.5 * t
        P = np.stack([x + r * np.cos(b), y + r * np.sin(b)], 1)
        p.line(P, .22, .09, v)
        p.spiral(x + (R * .60) * math.cos(a + 1.75), y + (R * .60) * math.sin(a + 1.75), .07, R * .15, a + 1.6, 1.35, .10, .05, v)
        for q, l, w, e in ((26, .60, .13, 1.15), (42, .66, .14, 1.1), (58, .55, .12, 1.0), (36, .45, .09, -1.2), (52, .45, .09, -1.2)):
            p.leaf(P[q][0], P[q][1], b[q] + math.pi / 2 - e, l, w, v)


@tiles("damask", 22.0)
def _damask(p):
    roundel(p, 5.5, 5.5, 4.1, .3)
    roundel(p, 16.5, 16.5, 4.1, 1.4)
    cloud(p, 16.0, 5.2, 1.05, .15)
    cloud(p, 6.0, 16.6, 1.05, -.1, -1)
    for x, y in ((11, 1.2), (.8, 11.2), (11.2, 11.0), (21.2, 21.6)):
        cloud(p, x, y, .42, .6)


@tiles("clouds", 16.0)
def _clouds(p):
    cloud(p, 4.0, 4.0, 1.0, .1)
    cloud(p, 12.0, 12.0, 1.0, -.1, -1)
    cloud(p, 12.4, 4.6, .8, .2, -1)
    cloud(p, 4.4, 12.6, .8, -.2)


@tiles("medallions", 30.0)
def _medallions(p):
    for x, y, a in ((7.5, 7.5, 0), (22.5, 22.5, .9)):
        roundel(p, x, y, 6.0, a)
    for x, y in ((22.5, 7.5), (7.5, 22.5)):
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            p.spiral(x + 1.5 * math.cos(a), y + 1.5 * math.sin(a), .12, 1.15, a + math.pi, 1.4 * (1 if i % 2 else -1), .13, .07)
        p.dot(x, y, .38)


BEADS = dict(w="#e9e2d0", b="#1f3a78", r="#a02420", y="#d0a23c", g="#2f6248", l="#7fa3c4", k="#17161a", o="#8f3a18")


def beadwork(name, w, rows, colors=None):
    """a strip of beads from a list of rows or a function (x, y) -> letter; one pixel per bead. Returns the file"""
    from PIL import Image
    import hashlib
    rgb = {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) for k, v in {**BEADS, **(colors or {})}.items()}
    A = np.array([[rgb[c] for c in r] for r in rows], np.uint8)
    f = os.path.join(TEX, "bead_%s_%s.png" % (name, hashlib.md5(A.tobytes()).hexdigest()[:8]))
    if not os.path.exists(f):
        os.makedirs(TEX, exist_ok=True)
        Image.fromarray(A).save(f)
    return f


def lakota_strip(w=42, h=168, ground="w", main="b", accent="r", light="y"):
    """white ground, big boxes within boxes, stepped chequers between them, narrow border: after the shirt of the 1872 photograph. w:h = 1:4; two figures of each kind along the picture"""
    q = w / 42.0
    n = 3 * max(1, round(q))                                     # beads in one step of the chequers
    m = int(round(h / 4 / n))

    def f(x, y):
        a, t = abs(x - (w - 1) / 2), y % (h // 2)
        if a > w / 2 - 2:
            return main
        if a > w / 2 - 3:
            return ground
        c = t - (h / 8 - .5) - .5
        if abs(c) < 16 * q and a < 13.5 * q:                     # box
            if abs(c) < 11 * q and a < 9.5 * q:
                if abs(c) < 6 * q and a < 5.5 * q:
                    return accent if abs(c) < 3 * q and a < 2.6 * q else main
                return ground
            return main
        s = t - h / 4
        if s >= 0:                                              # stepped chequers: two triangles that meet
            i, j = int(a // n), int(s // n)
            k = min(j, m - 1 - j)
            if i == k:
                return main
            if i == k + 1:
                return ground
            if i < k and k >= 3:
                return accent if (i + j) % 2 == 0 else ground
        return ground
    return beadwork("lakota", w, [[f(x, y) for x in range(w)] for y in range(h)])


def lakota_band(w=12, h=24, ground="w", main="b", accent="r"):
    """narrow border of small triangles, for moccasins, cuffs and bags"""
    def f(x, y):
        t = y % h
        a = abs(t - (h - 1) / 2)
        if x in (0, w - 1):
            return main
        return main if a < (w - 1 - x) * .8 - 1 else accent if a > h / 2 - 1.6 and x < 5 else ground
    return beadwork("lakota_band", w, [[f(x, y) for x in range(w)] for y in range(h)])


# single figures for patterns.stamps: one in the middle of the picture
@tiles("one_roundel", 16.0)
def _one_roundel(p):
    roundel(p, 8, 8, 7.2, .3)


@tiles("one_cloud", 8.0)
def _one_cloud(p):
    cloud(p, 3.8, 3.7, 1.15, .1)


@tiles("one_patch", 18.0)
def _one_patch(p):
    """a cloud of small lozenges, as woven into plain court silk"""
    blobs = [(9, 9, 4.2), (4.8, 7.6, 2.6), (13.4, 7.9, 2.9), (6.9, 12.4, 2.8), (11.8, 12.9, 2.5), (9.8, 5.0, 2.4)]
    s = .62
    for i in range(-22, 23):
        for j in range(-22, 23):
            x, y = 9 + (i + .5 * (j % 2)) * s, 9 + j * s * .62
            f = max(1 - math.hypot(x - a, y - b) / r for a, b, r in blobs)
            if f > 0:
                w = .13 * min(1, .45 + 2.2 * f)
                p.d.polygon([((x + u * w * 1.5) * p.k, (p.cm - y + v * w) * p.k) for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1))], fill=255)


@tiles("lozenges", 6.2)
def _lozenges(p):
    """the same small lozenges without end: plain court silk"""
    for i in range(-1, 12):
        for j in range(-1, 18):
            x, y, w = (i + .5 * (j % 2)) * .62, j * 6.2 / 16, .115
            p.d.polygon([((x + u * w * 1.5) * p.k, (p.cm - y + v * w) * p.k) for u, v in ((1, 0), (0, 1), (-1, 0), (0, -1))], fill=255)


if __name__ == "__main__":
    import sys
    for q in sys.argv[1:] or TILES:
        print(tile(q))
