"""What is on a skin: zones (lips, beard, brows, redness, pores ...) and relief (wrinkles, folds, lip lines), measured once on the reference head and valid for every person.
relief(level) and zones(level) give values for the points of face.head(level). Heights in mm."""
import functools
import numpy as np
import mh, geo, face

SKULL = np.array([5.0, 0.0, 165.0])                             # middle of the skull of the reference head


# ---------------------------------------------------------------- tools
@functools.lru_cache(None)
def _turn(k):
    q, r = np.linalg.qr(np.random.default_rng(k).normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def noise(P, size=1.0, seed=0, octaves=1, rough=.5):
    """smooth noise about -1..1 at 3D points; size in cm"""
    P = np.asarray(P, float)
    out, amp, tot = np.zeros(len(P)), 1.0, 0.0
    for o in range(octaves):
        Q = P @ _turn(seed * 13 + o) / size * 2 ** o + 17.3 * (seed + 31 * o) + 1000
        I = np.floor(Q).astype(np.int64)
        f = Q - I
        f = f * f * f * (f * (f * 6 - 15) + 10)
        r = np.zeros(len(P))
        for c in range(8):
            d = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
            J = I + d
            h = (J[:, 0] * 73856093 ^ J[:, 1] * 19349663 ^ J[:, 2] * 83492791 ^ (seed * 7919 + o)) & 0xffffffff
            h = (h ^ h >> 13) * 1274126177 & 0xffffffff
            h = (h ^ h >> 16) & 0xffff
            r += (h / 32767.5 - 1) * np.prod(np.where(d, f, 1 - f), 1)
        out += amp * r
        tot += amp
        amp *= rough
    return out / tot * 1.6


def step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@functools.lru_cache(None)
def looks():
    """what a front and a left view of the reference head show"""
    def make():
        S, _ = face.head()
        X = S.up(face.ref())
        k = {}
        for v, box in (("front", (-1, 9, 141.5, 173.5)), ("left", (-6.5, 18, 141.5, 173.5)), ("back", (-1, 9, 141.5, 173.5))):
            R = geo.ortho(S, X, v, box, 40)
            k[v] = dict(face=R["face"].astype(np.int16), s=R["s"].astype(np.float32), t=R["t"].astype(np.float32), box=box)
        return k
    return mh.keep("looks_%s" % mh.key(face.REF, face.HEAD_Z, 3), make)


def on(view, pts, V=None):
    """places seen in a view of the reference head (front, back: y, z; left: x, z) -> points on the skin"""
    S, _ = face.head()
    X = _X(2) if V is None else V
    R = looks()[view]
    p = np.asarray(pts, float)
    b = R["box"]
    j, i = ((p[:, 0] - b[0]) * 40).astype(int), ((b[3] - p[:, 1]) * 40).astype(int)
    h, w = R["face"].shape
    i, j = np.clip(i, 0, h - 1), np.clip(j, 0, w - 1)
    f = R["face"][i, j]
    ok = f >= 0
    return S.at(f[ok], R["s"][i, j][ok], R["t"][i, j][ok], X)


@functools.lru_cache(None)
def _X(level=2):
    return face.head(level)[0].up(face.ref())


def smooth_path(p, n):
    """n points on a soft curve through p"""
    p = np.asarray(p, float)
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * np.linspace(0, 1, n)[:, None]
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, len(p) - 1 - 1e-9, n)
    i = t.astype(int)
    u = (t - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def near(P, L, reach=1.5):
    """distance of points to a line of points in space, and the place along the line 0..1; far away points get 9"""
    d, s = np.full(len(P), 9.0), np.zeros(len(P))
    ok = np.nonzero(((P > L.min(0) - reach) & (P < L.max(0) + reach)).all(1))[0]
    if not len(ok) or len(L) < 2:
        return d, s
    A, B = L[:-1], L[1:]
    D = B - A
    l2 = np.maximum((D * D).sum(1), 1e-9)
    for c in np.array_split(ok, max(1, len(ok) * len(A) // 4000000)):
        Q = P[c][:, None] - A[None]
        t = np.clip((Q * D).sum(2) / l2, 0, 1)
        e = np.linalg.norm(Q - t[..., None] * D, axis=2)
        k = e.argmin(1)
        r = np.arange(len(c))
        d[c] = e[r, k]
        s[c] = (k + t[r, k]) / len(A)
    return d, s


def line(view, pts, P, reach=1.5, mirror=True):
    """distance and place along a line drawn in a view, on both halves of the face"""
    n = max(6, int(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1).sum() / .12))
    L = on(view, smooth_path(pts, n))
    Q = P * (1, 0, 1) + np.abs(P) * (0, 1, 0) if mirror else P
    return near(Q, L, reach)


def crease(P, view, pts, depth, width, ends=(.15, .25), rim=.35, seed=0, broken=.35, reach=1.2):
    """a fold: negative inside, a soft rim beside it (mm). Never the same on both sides, never even"""
    J = P + np.stack([noise(P, .9, seed + 40 + i) for i in range(3)], 1) * .045 + np.stack([noise(P, 2.6, seed + 50 + i) for i in range(3)], 1) * .09
    d, s = line(view, pts, J, reach)
    w = width / 10 * (1 + .25 * noise(P, 1.1, seed + 3))
    t = step(s, 0, ends[0]) * step(1 - s, 0, ends[1]) if ends[1] else step(s, 0, ends[0])
    k = t * np.clip(1 + broken * noise(P, .8, seed + 5) + .5 * broken * noise(P, 2.5, seed + 9), 0, 2)
    return depth * k * (-np.exp(-(d / w) ** 2) + rim * np.exp(-((d - 2.1 * w) / (1.1 * w)) ** 2))


def blob(P, view, at, r, k=2.0):
    """soft spot on both halves; r = radius in cm (or three)"""
    c = on(view, [at])[0]
    Q = P * (1, 0, 1) + np.abs(P) * (0, 1, 0)
    return np.exp(-(np.linalg.norm((Q - c) / np.asarray(r, float), axis=1)) ** k)


def flat(P):
    """the face unrolled round an upright axis: arc length from the middle (cm) and height"""
    return np.stack([np.arctan2(P[:, 1], P[:, 0] - 5.0) * 8.5, P[:, 2]], 1)


def inside(P, border, view=None, soft=.1):
    """1 inside a closed border, 0 outside, soft edge in cm. border: list of (view, a, b) or places of one view; for the left half (mirrored)"""
    pts = []
    for b in border:
        v, a, c = b if len(b) == 3 else (view, *b)
        pts.append(on(v, [(a, c)])[0])
    B = flat(np.array(pts))
    B[np.abs(B[:, 0]) < .12, 0] = -3.0                          # what ends at the middle goes on to the other half
    Q = flat(P * (1, 0, 1) + np.abs(P) * (0, 1, 0))
    A, C = B, np.roll(B, -1, 0)
    d, w = np.full(len(Q), 9.0), np.zeros(len(Q), bool)
    for a, b in zip(A, C):
        e = b - a
        q = Q - a
        t = np.clip(q @ e / max(e @ e, 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(q - t[:, None] * e, axis=1))
        c = (a[1] <= Q[:, 1]) != (b[1] <= Q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            w ^= c & (Q[:, 0] < a[0] + (Q[:, 1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
    sd = np.where(w, -d, d)
    return 1 - step(sd, -soft, soft), sd


# ---------------------------------------------------------------- the relief
LIP_UP = [(0, 155.56), (.28, 155.66), (.6, 155.74), (1.0, 155.58), (1.5, 155.30), (2.0, 154.96), (2.44, 154.66)]
LIP_LOW = [(2.44, 154.66), (2.0, 154.26), (1.5, 153.94), (1.0, 153.72), (.5, 153.60), (0, 153.56)]


def _relief(P, N):
    r = {}
    f = [(0, 0, 0, 0)]
    up = lambda z, k=0: [(0, z - .10), (.9, z - .02), (1.9, z + .16 + k), (3.0, z + .14), (4.1, z - .10), (4.9, z - .45)]
    r["forehead"] = sum(crease(P, "front", up(z, k), d, w, (.02, .3), .45, i * 7, .7) for i, (z, k, d, w) in enumerate([(164.55, 0, .7, 1.1), (165.30, .05, 1.0, 1.2), (166.05, .08, .9, 1.2), (166.75, .05, .55, 1.0)]))
    r["frown"] = crease(P, "front", [(.62, 162.55), (.60, 163.05), (.74, 163.6), (.95, 164.05)], 1.0, 1.2, (.3, .35), .4, 60, .3) + crease(P, "front", [(.16, 162.9), (.13, 163.4), (.2, 163.9)], .35, .9, (.4, .4), .3, 61) \
        + crease(P, "front", [(0, 161.95), (.35, 162.0), (.7, 162.2)], .5, .9, (.02, .4), .3, 63)
    crow = [([(12.95, 161.95), (12.2, 162.45), (11.3, 162.85)], .8), ([(12.95, 161.75), (12.1, 161.95), (11.0, 162.05)], 1.0), ([(12.95, 161.5), (12.1, 161.35), (11.0, 161.05)], .95), ([(13.0, 161.25), (12.2, 160.8), (11.3, 160.2)], .75), ([(13.1, 161.0), (12.5, 160.4), (11.9, 159.7)], .5)]
    r["crow"] = sum(crease(P, "left", q, d, .75, (.12, .4), .4, 70 + i, .5) for i, (q, d) in enumerate(crow))
    bag = [([(1.75, 161.2), (2.3, 160.85), (3.0, 160.7), (3.8, 160.85), (4.4, 161.15)], .7, .9), ([(1.75, 160.95), (2.2, 160.45), (2.8, 160.12), (3.5, 160.05)], 1.0, 1.6)]
    r["bag"] = sum(crease(P, "front", q, d, w, (.15, .35), .35, 80 + i, .3) for i, (q, d, w) in enumerate(bag))
    fine = [[(1.9 + .1 * i, 161.22 - .10 * i), (2.6, 161.02 - .13 * i), (3.4, 160.98 - .13 * i), (4.2, 161.2 - .14 * i)] for i in range(5)]
    r["lidlines"] = sum(crease(P, "front", q, 1.0, .35, (.2, .3), .5, 90 + i, .9) for i, q in enumerate(fine))
    r["naso"] = crease(P, "front", [(2.02, 158.45), (2.28, 157.95), (2.65, 157.2), (2.95, 156.4), (3.12, 155.6), (3.15, 154.9)], 1.0, 3.4, (.18, .5), .35, 100, .2, 1.8)
    r["upperlid"] = crease(P, "front", [(1.72, 161.85), (2.05, 162.25), (2.6, 162.53), (3.2, 162.60), (3.85, 162.47), (4.45, 162.10), (4.75, 161.85)], 1.0, .75, (.2, .3), .55, 98, .12)
    r["marion"] = crease(P, "front", [(2.62, 154.5), (2.85, 154.0), (3.0, 153.4), (3.0, 152.8)], 1.0, 1.3, (.1, .5), .3, 104, .3)
    r["corner"] = crease(P, "front", [(2.25, 154.68), (2.5, 154.62), (2.72, 154.42)], 1.0, .8, (.3, .4), .3, 106, .2)
    r["chinfold"] = crease(P, "front", [(0, 153.15), (.7, 153.2), (1.4, 153.4), (1.95, 153.75)], 1.0, 1.8, (.02, .4), .3, 108, .25)
    r["neck"] = sum(crease(P, "left", q, d, 1.3, (.05, .35), .3, 120 + i, .4) for i, (q, d) in enumerate([([(9.2, 149.3), (8.2, 149.9), (6.8, 150.9), (5.2, 152.0)], .8), ([(8.6, 147.1), (7.6, 147.6), (6.0, 148.5), (4.0, 149.6)], 1.0), ([(8.0, 145.0), (6.6, 145.5), (5.0, 146.4)], .7)]))
    lip, sd = inside(P, [("front", *p) for p in LIP_UP + LIP_LOW[1:]], soft=.05)
    y = np.abs(P[:, 1])
    fan = P[:, 1] * (1 + .10 * np.abs(P[:, 2] - 154.7)) + .05 * noise(P, .35, 7)
    fis = 1 - np.abs(np.sin(fan * 13 + 1.6 * noise(np.stack([fan * 2.4, P[:, 2] * .3, 0 * y], 1), .5, 3))) ** .55
    r["liplines"] = -fis * lip * (.6 + .4 * noise(P, .5, 11)) * step(-sd, .02, .25)
    r["liprim"] = np.exp(-((sd - .05) / .07) ** 2) * step(P[:, 2], 154.9, 155.3)                                   # the fine light ridge above the upper lip
    chin = blob(P, "front", (0, 152.1), (1.6, 1.7, 1.0))
    r["dimples"] = chin * (np.minimum(noise(P, .42, 21), 0) + .5 * np.minimum(noise(P, .27, 22), 0))
    r["lumps"] = .5 * noise(P, 2.8, 30) + .35 * noise(P, 1.3, 31) + .2 * noise(P, .62, 32)                        # no real face is smooth: fat, muscle, old scars
    return {k: v.astype(np.float32) for k, v in r.items()}


def relief(level=3):
    return mh.keep("relief_%d_%s" % (level, mh.key(face.REF, face.HEAD_Z, 8)), lambda: _relief(*_place(level)))


def _place(level):
    S, _ = face.head(level)
    X = _X(level)
    return X, geo.normals(X, S.quads)


# ---------------------------------------------------------------- the zones
BROW = [(1.05, 162.95), (1.7, 163.25), (2.6, 163.55), (3.5, 163.65), (4.3, 163.45), (5.0, 163.0), (5.45, 162.6)]
HAIR = [("front", 0, 167.5), ("front", 1.2, 167.65), ("front", 2.4, 167.75), ("front", 3.6, 168.2), ("left", 12.6, 167.6), ("left", 12.2, 166.4), ("left", 11.6, 165.2), ("left", 10.5, 164.0), ("left", 9.2, 163.0), ("left", 8.6, 162.0), ("left", 8.4, 160.8),
        ("left", 7.9, 159.9), ("left", 6.6, 159.8), ("left", 6.1, 161.2), ("left", 5.9, 162.4), ("left", 5.0, 163.15), ("left", 3.8, 162.95), ("left", 2.7, 161.6), ("left", 2.2, 159.8), ("left", 1.9, 158.2), ("back", 5.4, 156.9), ("back", 3.6, 155.6), ("back", 1.8, 154.9), ("back", 0, 154.8)]
BEARD = [("front", 0, 156.55), ("front", .75, 156.75), ("front", 1.6, 156.6), ("front", 2.35, 156.1), ("front", 2.9, 155.6), ("front", 3.6, 155.9), ("front", 4.5, 156.8), ("left", 10.4, 158.0), ("left", 8.9, 159.2), ("left", 8.4, 160.4), ("left", 6.6, 160.2), ("left", 6.0, 157.2), ("left", 5.6, 154.6),
         ("left", 6.3, 152.0), ("left", 7.2, 150.2), ("left", 8.1, 148.9), ("left", 8.75, 148.2)]


def skull(P):
    """angle round the head (0 front, 90 left, 180 back) and height angle, seen from the middle of the skull, for the left half"""
    D = P - SKULL
    return np.degrees(np.arctan2(np.abs(D[:, 1]), D[:, 0])), np.degrees(np.arctan2(D[:, 2], np.hypot(D[:, 0], D[:, 1])))


def hairline(P, line=None):
    """how far (cm) a place lies above the hairline; negative = bare skin"""
    B = np.concatenate([on(v, [(a, b)]) for v, a, b in line or HAIR])
    a, h = skull(B)
    o = np.argsort(a)
    x, y = skull(P)
    return np.radians(y - np.interp(x, a[o], h[o])) * 9.0


def _zones(P, N):
    z = {}
    y = np.abs(P[:, 1])
    lip, sd = inside(P, [("front", *p) for p in LIP_UP + LIP_LOW[1:]], soft=.045)
    z["lip"], z["lipd"] = lip * (P[:, 0] > 13), sd
    z["red"] = np.clip(.75 * blob(P, "front", (3.9, 158.9), (2.2, 1.9, 1.6)) + .85 * blob(P, "front", (0, 158.2), (1.6, 1.25, .95)) + .55 * blob(P, "front", (1.55, 157.9), (.9, .6, .7)) + .35 * blob(P, "front", (0, 152.0), (1.5, 1.3, .9))
                       + .25 * blob(P, "front", (0, 164.6), (2, 3, 1.6)) + .8 * blob(P, "left", (4.2, 160.2), (2.2, 1.2, 3.0), 4) + .5 * np.exp(-((sd - .1) / .2) ** 2) + .4 * blob(P, "front", (1.75, 161.35), (.6, .45, .35)), 0, 1)
    z["dark"] = np.clip(.75 * blob(P, "front", (2.2, 160.75), (1.2, 1.2, .55)) + .5 * blob(P, "front", (2.9, 162.35), (1.5, 1.5, .42)) + .3 * blob(P, "front", (2.6, 155.0), (1.0, .8, 1.0)) + .3 * blob(P, "front", (1.9, 157.4), (.6, .45, .6)), 0, 1)
    z["tan"] = np.clip(.5 + .5 * step(P[:, 2], 150, 156) * step(N[:, 2], -.75, .2) + .15 * blob(P, "front", (0, 158.8), (2, 1, 1.5)) - .8 * step(148 - P[:, 2] + .2 * (8 - P[:, 0]), -.5, 2.5), 0, 1.2)     # what the sun reaches; below the collar the skin stays pale
    b, bd = inside(P, BEARD, soft=1.0)
    b = b * (1 - step(-sd, -.16, -.04)) * (P[:, 2] < 161) * (1 - .55 * blob(P, "front", (1.25, 153.5), (1, .55, .4)))
    z["beard"] = b * (.75 + .25 * step(noise(P, .9, 44), -.6, .4))
    z["tash"] = np.clip(1 - np.abs(P[:, 2] - 156.2 + .42 * np.clip(y - 1.2, 0, 3)) / .62, 0, 1) ** .5 * step(3.35 - y, 0, .5) * (P[:, 0] > 12) * (sd > .03) * step(P[:, 2], 154.4, 154.9)
    d, s = line("front", BROW, P)
    wid = np.interp(s, [0, .12, .4, .7, 1], [.34, .46, .40, .29, .10])
    z["brow"] = (1 - step(d / wid, .55, 1.05)) * step(s, -.02, .06)
    z["brows"] = s
    e = blob(P, "front", (0, 158.4), (2, 1.5, 1.6)) + .6 * blob(P, "front", (2.7, 158.8), (2, 1.5, 1.6)) + .35 * blob(P, "front", (0, 164.6), (2, 3, 1.6)) + .3 * blob(P, "front", (0, 152.2), (2, 1.5, 1))
    z["pore"] = np.clip(e, 0, 1)
    z["oil"] = np.clip(.8 * blob(P, "front", (0, 159), (2, 1.0, 2.0)) + .7 * blob(P, "front", (0, 164.8), (2, 3.6, 1.9), 3) + .35 * blob(P, "front", (0, 152.1), (1.4, 1.2, .8)) + .35 * blob(P, "front", (3.4, 160.0), (1.5, 1.2, .8)), 0, 1)
    z["hair"] = hairline(P)
    return {k: np.asarray(v, np.float32) for k, v in z.items()}


def zones(level=3):
    return mh.keep("zones_%d_%s" % (level, mh.key(face.REF, face.HEAD_Z, 9)), lambda: _zones(*_place(level)))
