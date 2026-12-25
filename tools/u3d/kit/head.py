"""Heads. Everything is in centimetres round the ear canals (x forward, y left, z up); place() sets it on the game's Head bone.
One careful base head is sculpted once (landmarks + distance fields), covered with an even triangle mesh that is fine at eyes, nose, mouth and ears, and kept on disk.
Every person is this mesh moved by morph(points, face): smooth displacement fields, one per number in FACE. The same morph moves hair, paint and eyes along.
face(p) -> Part in cm; head(p) -> Sculpt in cm (for hats and collars); see GUIDE_faces.md"""
import hashlib, math, os, time
import numpy as np
from .core import Part, rot, CM, ball, path, join, spline_table
from .sdf import Sculpt
from .figure import OUT

FACE = dict(
    length=1.0, width=1.0, depth=1.0,                                       # lower face, skull and face across, front to back (hats need width, depth)
    fore=0.0, top=0.0, occ=0.0,                                             # forehead forward/back, crown up/down, back of the head
    brow=.5, brow_z=0.0, arch=0.0, glab=0.0,                                          # ridge over the eyes 0..1, height, arch of the brows cm, bulge between them
    eye_x=7.80, eye_y=3.15, eye_z=1.75, eye_s=1.0, eye_w=1.0, eye_open=1.0, eye_tilt=0.0,      # place (cm), size, width of the slit, opening, slant (degrees)
    fold=0.0, crease=1.0, puff=0.0, hood=0.0, bags=0.0,                     # skin over the inner corner, crease of the upper lid, fullness over the eye, sagging lid, bags
    nose_l=0.0, nose_w=1.0, nose_h=1.0, nose_r=0.0, nose_b=1.0, nose_tip=0.0, nose_hump=0.0, nose_ball=0.0, flare=0.0,     # length cm, wings, height, root cm, bridge, tip up cm, hump cm, round tip, open wings
    lip_u=1.0, lip_l=1.0, mouth_w=1.0, mouth_z=0.0, mouth_out=0.0, smile=0.0,
    cheek=0.0, cheek_fat=0.0, jaw_w=1.0, jaw_sq=0.0, chin=0.0, chin_w=1.0, chin_out=0.0,
    ear=1.0, ear_out=0.0, neck=1.0, adam=1.0, age=.3, female=0.0, asym=1.0, seed=0)


# ---------------------------------------------------------------- small helpers
def curve(xs, ys):
    """smooth function through a few points"""
    t = spline_table(np.stack([xs, ys], 1), 200)
    return lambda x: np.interp(x, t[:, 0], t[:, 1])


def bell(x, w=1.0):
    return np.exp(-(x / w) ** 2)


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def half(P):
    """the point seen on the left half"""
    q = np.array(P, float)
    q[:, 1] = np.abs(q[:, 1])
    return q


def near(P, C, n=24):
    """distance to the smooth line C (3D) and how far along 0..1"""
    C = path(C, n + 1)
    q = half(P)
    best, t = np.full(len(q), 1e9), np.zeros(len(q))
    for i in range(n):
        d = C[i + 1] - C[i]
        e = q - C[i]
        u = np.clip(e @ d / (d @ d), 0, 1)
        r = ((e - u[:, None] * d) ** 2).sum(1)
        m = r < best
        best, t = np.where(m, r, best), np.where(m, (i + u) / n, t)
    return np.sqrt(best), t


def flat(P, C, n=24):
    """the same seen from the front (y, z): distance, signed distance (+ outer or upper side), how far along"""
    C = path(C, n + 1)[:, 1:]
    q = np.stack([np.abs(P[:, 1]), P[:, 2]], 1)
    best, sd, t = np.full(len(q), 1e9), np.zeros(len(q)), np.zeros(len(q))
    for i in range(n):
        d = C[i + 1] - C[i]
        L = np.hypot(*d)
        e = q - C[i]
        u = np.clip(e @ d / L ** 2, 0, 1)
        r = ((e - u[:, None] * d) ** 2).sum(1)
        m = r < best
        best = np.where(m, r, best)
        sd = np.where(m, (e[:, 0] * -d[1] + e[:, 1] * d[0]) / L, sd)
        t = np.where(m, (i + u) / n, t)
    return np.sqrt(best), sd, t


def local(s, fn, lo, hi):
    """a bump that is only looked at inside a box (left half)"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def f(P):
        q = half(P)
        m = ((q > lo) & (q < hi)).all(1)
        out = np.zeros(len(P))
        if m.any():
            out[m] = fn(P[m])
        return out
    s.bump(f)


class Form:
    """smooth star-shaped solid through landmark points (left half given): cubic splines over all directions from c"""

    def __init__(self, pts, c, lam=2e-4, n=(361, 181)):
        P = np.asarray(pts, float)
        P = np.concatenate([P, P[P[:, 1] > 1e-6] * (1, -1, 1)])
        self.c, self.n = np.asarray(c, float), n
        d = P - self.c
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        A = np.zeros((len(u) + 4,) * 2)
        A[:-4, :-4] = np.linalg.norm(u[:, None] - u[None], axis=2) ** 3 + np.eye(len(u)) * lam
        A[:-4, -4:-1], A[:-4, -1] = u, 1
        A[-4:, :-4] = A[:-4, -4:].T
        k = np.linalg.solve(A, np.concatenate([r, np.zeros(4)]))
        a, e = np.linspace(-np.pi, np.pi, n[0]), np.linspace(-np.pi / 2, np.pi / 2, n[1])
        A_, E_ = np.meshgrid(a, e, indexing="ij")
        U = np.stack([np.cos(E_) * np.cos(A_), np.cos(E_) * np.sin(A_), np.sin(E_)], -1).reshape(-1, 3)
        T = [np.maximum(2 - 2 * q @ u.T, 0) ** 1.5 @ k[:-4] + q @ k[-4:-1] + k[-1] for q in np.array_split(U, 8)]
        self.T = np.concatenate(T).reshape(n)
        ga, ge = np.gradient(self.T, a, axis=0) / np.maximum(np.cos(E_), .05), np.gradient(self.T, e, axis=1)
        self.S = 1 / np.sqrt(1 + (ga ** 2 + ge ** 2) / self.T ** 2)

    def look(self, T, a, e):
        """smooth table lookup"""
        n = self.n
        x, y = (a + np.pi) / (2 * np.pi) * (n[0] - 1), (e + np.pi / 2) / np.pi * (n[1] - 1)
        i, j = np.clip(np.floor(x).astype(int), 0, n[0] - 2), np.clip(np.floor(y).astype(int), 0, n[1] - 2)
        w = lambda t: (-.5 * t + t * t - .5 * t ** 3, 1 - 2.5 * t * t + 1.5 * t ** 3, .5 * t + 2 * t * t - 1.5 * t ** 3, -.5 * t * t + .5 * t ** 3)
        wx, wy, out = w(x - i), w(y - j), 0
        for p in range(4):
            ii = (i + p - 1) % (n[0] - 1)
            for q in range(4):
                out = out + wx[p] * wy[q] * T[ii, np.clip(j + q - 1, 0, n[1] - 1)]
        return out

    def __call__(self, P):
        d = np.asarray(P, float) - self.c
        r = np.linalg.norm(d, axis=1)
        a, e = np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1))
        return (r - self.look(self.T, a, e)) * self.look(self.S, a, e)


# ---------------------------------------------------------------- the base head
# height: (x, y) round the head from the front to the back, without nose, lips, lids and ears
LAND = {
    12.5: [(2.6, 0), (.8, 2.2), (-1.2, 2.9), (-3.0, 1.9), (-4.1, 0)],
    10.7: [(6.6, 0), (5.8, 2.3), (3.6, 4.3), (1.0, 5.5), (-1.5, 5.75), (-4.4, 4.6), (-6.4, 2.3), (-7.0, 0)],
    8.6: [(8.35, 0), (8.0, 1.9), (6.9, 3.7), (5.0, 5.1), (2.0, 6.4), (-1.5, 6.85), (-5.0, 5.8), (-7.6, 3.2), (-8.6, 0)],
    6.4: [(9.25, 0), (9.05, 1.8), (8.20, 3.6), (6.5, 5.05), (4.0, 6.15), (1.0, 7.05), (-1.8, 7.4), (-5.5, 6.4), (-8.4, 3.6), (-9.5, 0)],
    4.8: [(9.55, 0), (9.40, 1.7), (8.78, 3.3), (7.65, 4.7), (6.2, 5.50), (4.0, 6.30), (1.0, 7.2), (-1.8, 7.55), (-5.6, 6.6), (-8.6, 3.7), (-9.8, 0)],
    3.5: [(9.72, 0), (9.66, 1.2), (9.42, 2.4), (8.95, 3.6), (8.10, 4.65), (6.7, 5.5), (4.5, 6.2), (1.5, 7.05), (-1.8, 7.45), (-5.6, 6.5), (-8.6, 3.6), (-9.8, 0)],
    2.6: [(9.30, 0), (9.24, .9), (9.08, 1.7), (8.92, 2.6), (8.68, 3.5), (8.12, 4.5), (7.2, 5.3), (5.6, 5.95)],
    1.7: [(8.95, 0), (8.86, .9), (8.52, 1.8), (8.30, 3.2), (7.98, 4.3), (7.3, 5.25), (6.0, 6.05), (4.2, 6.6), (1.5, 7.0), (-1.8, 7.2), (-5.6, 6.2), (-8.5, 3.3), (-9.5, 0)],
    .3: [(9.05, 0), (9.0, 1.2), (8.95, 2.4), (8.76, 3.5), (8.18, 4.6), (7.05, 5.6), (5.4, 6.45), (3.4, 6.95), (1.2, 7.0), (-1.6, 6.9), (-5.2, 5.8), (-7.9, 3.0), (-8.9, 0)],
    -1.2: [(9.45, 0), (9.4, 1.3), (9.16, 2.5), (8.74, 3.6), (8.0, 4.7), (6.65, 5.72), (4.9, 6.38), (3.0, 6.75), (1.0, 6.8), (-1.6, 6.5), (-4.8, 5.4), (-7.1, 2.8), (-8.1, 0)],
    -3.2: [(10.45, 0), (10.18, 1.1), (9.64, 2.2), (8.92, 3.2), (7.90, 4.2), (6.45, 5.2), (4.8, 5.95), (3.0, 6.40), (1.0, 6.5), (-1.0, 6.1)],
    -5.0: [(10.35, 0), (10.10, 1.1), (9.45, 2.2), (8.62, 3.1), (7.50, 4.05), (6.05, 4.95), (4.4, 5.65), (2.6, 6.05), (.8, 6.1)],
    -6.9: [(9.75, 0), (9.55, 1.1), (8.98, 2.1), (8.15, 3.0), (6.95, 3.95), (5.3, 4.8), (3.4, 5.45), (1.6, 5.75)],
    -8.4: [(10.18, 0), (9.88, 1.0), (9.10, 1.9), (7.9, 2.85), (6.4, 3.75), (4.7, 4.5)],
    -9.45: [(9.6, 0), (9.2, 1.0), (8.15, 1.95), (6.5, 2.8)],
    -10.0: [(8.3, 0), (7.5, .95), (6.0, 0), (4.4, 0)]}
EXTRA = [(-.8, 0, 13.05), (4.9, 0, 11.85), (-5.7, 0, 11.7), (.4, 5.95, -6.3), (4.6, 2.4, -9.2), (2.6, 3.4, -8.2), (2.2, 0, -8.8), (0, 3.0, -7.2), (-2.0, 0, -7.6), (-3, 4.5, -4.5), (-6.0, 0, -5.5), (-5, 3, -4.6)]

E = np.array([7.80, 3.15, 1.75])                                # left eyeball, radius 1.2
EW = 1.44                                                       # half width of the slit
_q = [-1.15, -1.0, -.8, -.5, -.15, .2, .55, .82, .97, 1.05]
LU = curve(_q, [-.17, -.09, .13, .36, .47, .46, .36, .18, .03, -.03])                    # edge of the upper lid over the eye centre, inner to outer corner
LL = curve(_q, [-.17, -.20, -.27, -.37, -.47, -.51, -.44, -.22, -.02, .03])
MZ = -5.33                                                      # line between the lips
_y = [0, .3, .6, 1.2, 2.0, 2.6, 3.4]
ZL = curve(_y, [-.08, -.05, .01, .04, -.02, -.09, -.12])
HU = curve([0, .25, .5, 1.0, 1.7, 2.3, 2.65, 3.4], [.70, .76, .84, .74, .48, .20, .05, .04])      # height of the red of the lips
HL = curve([0, .6, 1.2, 1.9, 2.4, 2.65, 3.4], [.98, .98, .84, .52, .21, .06, .05])
PU = curve([0, .08, .2, .42, .7, 1.0], [.46, .62, .84, 1.0, .92, .74])
PL = curve([0, .08, .2, .42, .7, 1.0], [.46, .62, .84, 1.0, .92, .66])
AU = curve([0, .4, .9, 1.6, 2.2, 2.7, 3.4], [.54, .53, .49, .34, .17, .04, 0])
AL = curve([0, .4, .9, 1.6, 2.2, 2.7, 3.4], [.44, .48, .46, .31, .14, .03, 0])


def lump(P, c, r, h):
    q = (half(P) - c) / r
    return h * np.exp(-(q * q).sum(1))


def _forms(P):
    h = lump(P, (7.2, 5.45, -.3), (1.6, 1.0, .8), .10) + lump(P, (4.4, 6.6, -.1), (2.6, 1.0, .9), .06)         # cheek bone and its arch
    h -= lump(P, (5.6, 5.7, -2.8), (1.9, 1.3, 1.5), .10) - lump(P, (2.6, 6.2, -4.6), (1.5, 1.2, 1.5), .12)      # hollow, chewing muscle
    h += lump(P, (9.1, 2.4, 3.75), (1.2, 1.2, .55), .10) + lump(P, (8.7, 2.7, 7.2), (1.5, 1.7, 1.4), .10)       # brow ridge, forehead
    h -= lump(P, (5.8, 5.9, 3.4), (1.8, 1.0, 1.6), .16)                                                        # temple
    h += lump(P, (9.8, .95, -8.7), (1.2, .7, .8), .10) - lump(P, (10.2, 0, -8.6), (1, .28, .6), .05)            # chin
    return h + lump(P, (8.7, 3.2, -1.6), (1.6, 1.0, 1.1), .08) + lump(P, (1.4, 5.8, -5.7), (1.7, 1.2, 1.3), .08)     # cheek, corner of the jaw


def _crease(P):
    """crease and fold of the upper lid, as height"""
    q, z = (np.abs(P[:, 1]) - E[1]) / EW, P[:, 2] - E[2]
    u = z - LU(np.clip(q, -1, 1)) - .32 - .06 * q
    on = step(P[:, 0], E[0] - .2, E[0] + .3) * bell(np.maximum(np.abs(q) - .8, 0), .35)
    return (-.12 * bell(u, .085) + .09 * bell(u - .27, .22)) * on


def _eye(s):
    s.add(lambda P: np.linalg.norm(P - E, axis=1) - 1.32 - .055 * step(P[:, 2] - E[2], -.4, .4), .8, box=(E - 1.4, E + 1.4))

    def slit(P):
        y, z = P[:, 1] - E[1], P[:, 2] - E[2]
        q = y / EW
        d = np.maximum(z - LU(q), LL(q) - z) * .86
        d = np.maximum(d, (np.abs(q + .05) - 1.08) * EW)
        b = np.sqrt(np.maximum(1.2 ** 2 - y * y - z * z, 0))
        floor = E[0] + np.maximum(b - .10, .34 + .32 * step(-y, .6, 1.3))                                        # no hole beside the eyeball
        return np.maximum(d, floor - P[:, 0])
    s.add(slit, k=.03, mode="cut")

    def lids(P):
        q, z = (np.abs(P[:, 1]) - E[1]) / EW, P[:, 2] - E[2]
        l = LL(np.clip(q, -1, 1)) - z
        on = step(P[:, 0], E[0] - .2, E[0] + .3) * bell(np.maximum(np.abs(q) - .8, 0), .35)
        return _crease(P) + (.035 * bell(l - .14, .14) - .02 * bell(l - .50, .20)) * on                         # roll of the lower lid
    local(s, lids, (7, 0, -.5), (12, 6, 4))
    s.ball((8.46, 1.83, 1.60), .15, k=.10)                                                                      # caruncle


def _nose(s):
    s.line([(8.1, 0, 2.2), (8.35, 0, .8), (8.85, 0, -.6), (9.35, 0, -1.8)], [.95, 1.15, 1.32, 1.42], k=1.1)         # flanks
    s.line(path([(8.72, 0, 3.0), (8.74, 0, 2.2), (9.12, 0, 1.3), (9.75, 0, .2), (10.48, 0, -.9), (10.98, 0, -1.7)], 12), np.interp(np.linspace(0, 1, 12), [0, .15, .6, 1], [.70, .62, .68, .68]), k=.9)
    s.ell((11.20, 0, -1.93), (.88, .92, .74), k=.5)                                                             # tip
    s.ball((11.36, .33, -1.90), .60, k=.5)
    s.ell((10.38, 1.20, -2.18), (1.0, .50, .66), k=.45, R=rot("z", -21) @ rot("y", 8))                            # wings
    s.cap((11.15, 0, -2.45), (10.25, 0, -2.84), .37, .60, k=.45)                                                 # columella
    s.cut("ell", (10.62, .70, -3.0), (.62, .27, .55), k=.12, R=rot("z", -24) @ rot("y", 12))                      # nostrils
    s.cut("cap", (10.55, .70, -2.7), (10.35, .76, -1.9), .22, .15, k=.1)

    def wing(P):
        d, t = near(P, [(10.95, 1.38, -1.36), (10.3, 1.70, -1.30), (9.78, 1.90, -1.70), (9.62, 1.93, -2.3), (9.80, 1.75, -2.9)])
        return -.12 * bell(d, .23) * np.sin(np.clip(t, 0, 1) * np.pi) ** .5
    local(s, wing, (8, .5, -4), (12, 3, 0))


def _mouth(s):
    def lips(P):                                                # heights over the smooth form, seen from the front
        y, x = np.minimum(np.abs(P[:, 1]), 3.4), P[:, 0]
        t = P[:, 2] - MZ - ZL(y)
        hu, hl, au, al = HU(y), HL(y), AU(y), AL(y)
        up = np.where(t < hu, PU(np.clip(t / hu, 0, 1)), .74 * bell(np.maximum(t - hu, 0), .80)) * au
        lo = np.where(-t < hl, PL(np.clip(-t / hl, 0, 1)), .66 * bell(np.maximum(-t - hl, 0), .40)) * al
        h = np.where(t > 0, up, lo) + .03 * bell(t - hu - .03, .08) * step(y, 2.3, 1.2)
        return (h - .17 * bell(t, .085) * step(y, 2.95, 2.3)) * step(x, 6.8, 8.2)
    local(s, lips, (6, -1, -9), (13, 4.5, -2.4))

    def around(P):
        y, z, x = np.abs(P[:, 1]), P[:, 2], P[:, 0]
        h = (.028 * bell(y - .60, .28) - .045 * bell(y, .32)) * step(z, -4.75, -4.3) * step(z, -3.1, -4.0)      # philtrum
        h -= .10 * bell(z + 7.0 - .13 * y * y, .45) * step(y, 2.4, .6)                                          # fold over the chin
        h += .06 * bell(np.hypot(y - 3.4, (z + 5.5) * .7), .6) - .08 * bell(np.hypot(y - 2.80, (z + 5.45) * .8), .34)       # corners
        return h * step(x, 7.5, 9)
    local(s, around, (7, -1, -9.5), (13, 5, -2.8))


NASO = [(9.80, 1.95, -2.2), (9.35, 2.6, -3.2), (8.85, 3.1, -4.3), (8.45, 3.35, -5.3)]         # fold from the nose to the mouth
TEAR = [(8.6, 1.75, 1.0), (8.75, 2.3, .55), (8.7, 3.2, .1), (8.2, 4.2, .05)]                  # hollow under the eye


def _naso(P):
    """raised cheek over the fold from nose to mouth, 0..1, and the groove"""
    d, x, t = flat(P, NASO)
    f = step(t, 1, .5) * step(t, 0, .12) * step(P[:, 0], 5, 7) * bell(np.maximum(d - np.abs(x), 0), .3)
    return step(x, -.12, .42) * bell(np.maximum(x - .42, 0), 1.0) * f, bell(x + .04, .20) * f


def _folds(P):
    a, b = _naso(P)
    d, x, t = flat(P, TEAR)
    return .10 * a - .035 * b - .04 * bell(x, .34) * np.sin(np.clip(t, .05, .95) * np.pi) * step(P[:, 0], 5, 7) * bell(np.maximum(d - np.abs(x), 0), .3)


EAR = np.array([-.35, 6.95, .25])


def ear(s, p=None, off=-24):
    c = EAR
    B = rot("z", off) @ rot("x", -8) @ rot("y", -8)             # stands off the head, leaning back
    Q = lambda a, b, h=0: c + B @ np.array([a, h, b])
    L = lambda pts, n: [Q(a, b, h) for a, b, h in path(pts, n)]
    s.cap(c + (-.6, -.6, 1.7), c + (-.9, -.6, -1.4), 1.05, .95, k=.45)
    s.cap(Q(-1.0, 1.5, -.35), Q(-1.1, -.9, -.35), .55, .5, k=.6)                                               # root behind the shell
    s.ell(Q(-1.20, .55, -.12), (1.95, .40, 2.80), k=.3, R=B @ rot("y", -4))
    rim = [(-.10, .35, .05), (.25, .80, .20), (.36, 1.70, .32), (.05, 2.60, .36), (-.75, 3.12, .38), (-1.75, 3.05, .40), (-2.60, 2.35, .42), (-2.95, 1.25, .42), (-2.85, .05, .40), (-2.35, -1.10, .36), (-1.70, -2.05, .30), (-1.15, -2.60, .26)]
    s.line(L(rim, 30), np.interp(np.linspace(0, 1, 30), [0, .12, .45, .8, 1], [.17, .26, .30, .26, .20]), k=.12)
    s.ell(Q(-.78, -2.40, .16), (.74, .28, .82), k=.3, R=B)                                                    # lobe
    an = [(-.60, 2.15, .20), (-1.25, 1.70, .34), (-1.75, .95, .42), (-1.80, .05, .42), (-1.45, -.80, .36), (-1.0, -1.25, .32), (-.55, -1.32, .28)]
    s.line(L(an, 18), np.interp(np.linspace(0, 1, 18), [0, .3, .7, 1], [.14, .26, .27, .22]), k=.2)            # inner ridge
    s.line([Q(-1.25, 1.75, .33), Q(-1.40, 2.35, .30), Q(-1.20, 2.75, .22)], [.24, .18, .12], k=.2)
    s.cut("ell", Q(-.70, .15, .42), (.78, .52, 1.05), k=.2, R=B)                                              # shell
    s.cut("ell", Q(-.20, -.15, .05), (.40, .50, .42), k=.18, R=B)
    s.ell(Q(.16, -.15, .22), (.36, .22, .46), k=.22, R=B @ rot("z", -25))                                       # tragus


def _neck(s):                                                   # leans along the game's neck bone
    s.cap((-1.8, 0, -4.5), (-6.2, 0, -16.5), 5.1, 5.75, k=1.4)
    s.cap((5.0, 0, -8.3), (-.6, 0, -12.6), 1.5, 1.6, k=1.8)                                                     # throat
    s.cap((-2.2, 5.35, -2.6), (-2.4, 2.9, -16.5), 1.25, 1.05, k=1.5)                                            # neck muscles
    s.cap((-6.0, 1.4, -3.0), (-9.4, 2.2, -16.5), 1.4, 2.2, k=1.8)
    s.ell((.75, 0, -13.0), (.8, .65, 1.0), k=1.2)


_mem = {}


def form():
    """distance to the plain head without nose, lips, ears and neck"""
    if "form" not in _mem:
        _mem["form"] = Form([(x, y, z) for z, r in LAND.items() for x, y in r] + EXTRA, (1.0, 0, -.6))
    return _mem["form"]


def sculpt(ears=True):
    """the base head as a distance field"""
    s = Sculpt(sym=True)
    s.add(form(), 0, box=(np.array([-10.5, -8, -10.6]), np.array([11, 8, 13.6])))
    _neck(s)
    s.bump(_forms)
    _eye(s)
    _nose(s)
    _mouth(s)
    local(s, _folds, (5, 0, -8), (12, 7, 3))
    if ears:
        ear(s)
    s.lo, s.hi = np.array([-13.5, -9.6, -15.5]), np.array([12.6, 9.6, 13.4])
    return s


# ---------------------------------------------------------------- the mesh all people share
def _size(P, k=1.0):
    """wanted edge length in cm"""
    q = half(P)
    x, y, z = q.T
    L = np.full(len(P), .85)
    L = L - .27 * step(x, -4.5, -1.5) * step(z, 4.5, 2.0)                                       # jaw
    L = L + (.46 - L) * step(x, 3.5, 7.5) * step(z, -11.5, -9.0) * step(z, 7.5, 4.5)
    for c, r, v, fall in (((8.9, 3.15, 1.8), (1.6, 1.75, .95), .115, .8), ((10.6, .9, -2.4), (1.6, 1.45, 1.0), .18, .9), ((10.0, 0, -5.35), (1.8, 2.9, 1.15), .175, .8),
                          ((10.2, 0, -5.40), (1.8, 2.9, .22), .11, 1.5), ((-1.8, 8.0, .4), (2.4, 1.9, 3.5), .21, .5), ((9.2, 2.6, -3.6), (1.5, 1.6, 2.0), .30, .8), ((9.4, 1.8, 3.4), (1.2, 3.4, .9), .32, .8)):
        w = step(np.linalg.norm((q - c) / r, axis=1), 1 + fall, 1)
        L = np.where(w > 0, np.minimum(L, v * w + L * (1 - w)), L)
    w = step(np.abs(z - MZ - ZL(np.minimum(y, 3.4))), .42, .12) * step(y, 3.0, 2.7) * step(x, 7.8, 8.4)                   # line between the lips
    return (L + (.075 - L) * w) * k


def _remesh(fn, v, f, size, rounds=8, relax=3):
    """even triangles on the surface fn = 0; size(P) = wanted edge length"""
    import bmesh

    def grad(P, e=2e-3):
        d = fn(P)
        G = np.stack([fn(P + np.eye(3)[i] * e) - d for i in range(3)], 1) / e
        m = np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
        return G / m, d[:, None] / np.maximum(m, .6)

    def arrays():
        bm.verts.index_update()
        P = np.array([x.co for x in bm.verts])
        e = np.array([[a.index for a in x.verts] for x in bm.edges])
        L = size(P)
        return P, e, np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) / (.5 * (L[e[:, 0]] + L[e[:, 1]]))
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in v]
    for t in f:
        bm.faces.new([vs[i] for i in t])
    for r in range(rounds):
        for _ in range(4):                                      # split long edges
            P, e, ln = arrays()
            if not (ln > 1.38).any():
                break
            bmesh.ops.subdivide_edges(bm, edges=[a for a, l in zip(bm.edges, ln) if l > 1.38], cuts=1, use_grid_fill=False)
            bmesh.ops.triangulate(bm, faces=[x for x in bm.faces if len(x.verts) > 3], quad_method="SHORT_EDGE", ngon_method="BEAUTY")
        for _ in range(3):                                      # collapse short ones that do not touch each other
            P, e, ln = arrays()
            bm.edges.ensure_lookup_table()
            short = np.nonzero(ln < .74)[0]
            used, pick = np.zeros(len(P), bool), []
            for i in short[np.argsort(ln[short])]:
                a, b = bm.edges[i].verts
                if used[a.index] or used[b.index] or a.is_boundary or b.is_boundary:
                    continue
                na, nb = {x.other_vert(a).index for x in a.link_edges}, {x.other_vert(b).index for x in b.link_edges}
                if len(na & nb) == 2:
                    pick.append(bm.edges[i])
                    used[list(na | nb)] = True
            if not pick:
                break
            bmesh.ops.collapse(bm, edges=pick, uvs=False)
        bm.normal_update()
        for x in list(bm.edges):                                # turn edges towards six neighbours
            if len(x.link_faces) != 2:
                continue
            a, b = x.verts
            c, d = (next(k for k in y.verts if k is not a and k is not b) for y in x.link_faces)
            n = [len(k.link_edges) - 6 for k in (a, b, c, d)]
            if c is d or n[0] < -1 or n[1] < -1 or (n[0] - 1) ** 2 + (n[1] - 1) ** 2 + (n[2] + 1) ** 2 + (n[3] + 1) ** 2 >= sum(k * k for k in n):
                continue
            n1, n2 = (c.co - d.co).cross(a.co - d.co), (b.co - d.co).cross(c.co - d.co)
            if x.link_faces[0].normal.dot(x.link_faces[1].normal) < .8 or n1.dot(n2) <= .5 * n1.length * n2.length or any(y.other_vert(c) is d for y in c.link_edges):
                continue
            bmesh.utils.edge_rotate(x, True)
        P, e, ln = arrays()                                     # even out along the surface, stay on it
        fixed = np.array([x.is_boundary for x in bm.verts])[:, None]
        for _ in range(relax):
            L = size(P)
            S, W = np.zeros_like(P), np.zeros(len(P))
            for a, b in ((0, 1), (1, 0)):
                np.add.at(S, e[:, a], P[e[:, b]] / L[e[:, b], None])
                np.add.at(W, e[:, a], 1 / L[e[:, b]])
            d, g = S / W[:, None] - P, grad(P)[0]
            d -= g * (d * g).sum(1, keepdims=True)
            d *= np.minimum(1, .5 * L / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
            Q = P + .7 * d * ~fixed
            for _ in range(2):
                g, h = grad(Q)
                Q = Q - g * np.clip(h, -.5 * L[:, None], .5 * L[:, None]) * ~fixed
            P = Q
        for x, p in zip(bm.verts, P):
            x.co = p
    P, e, ln = arrays()
    F = np.array([[x.index for x in t.verts] for t in bm.faces])
    bm.free()
    for r in range(14):                                         # smooth out triangles that fold over
        n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        bad = (n * grad(P[F].mean(1))[0]).sum(1) < .45
        if not bad.any():
            break
        m = np.zeros(len(P))
        np.maximum.at(m, F[bad].ravel(), 1.0)
        for _ in range(1):
            np.maximum.at(m, e[:, 0], .7 * m[e[:, 1]])
            np.maximum.at(m, e[:, 1], .7 * m[e[:, 0]])
        S, W = np.zeros_like(P), np.zeros(len(P))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(S, e[:, a], P[e[:, b]])
            np.add.at(W, e[:, a], 1)
        P = P + (S / W[:, None] - P) * .7 * np.minimum(m, 1)[:, None]
        if r < 10:
            g, h = grad(P)
            P = P - g * np.clip(h, -.1, .1) * .7
    print("folded triangles left:", int(bad.sum()))
    return P, F


def store(kind, key, make):
    """arrays from build/u3d/cache/heads, made when missing (safe when many builders ask at once)"""
    d = os.path.join(OUT, "cache", "heads")
    f = os.path.join(d, "%s_%s.npz" % (kind, hashlib.md5(repr(key).encode()).hexdigest()[:16]))
    if os.path.exists(f):
        try:
            with np.load(f, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except Exception:                                       # half written by an old crash
            pass
    r = make()
    os.makedirs(d, exist_ok=True)
    t = f[:-4] + ".tmp%d.npz" % os.getpid()
    np.savez(t, **r)
    for _ in range(20):
        try:
            os.replace(t, f)
            break
        except OSError:                                         # another builder reads it right now
            time.sleep(.1)
    return r


def _source():
    """changes whenever the sculpt code changes"""
    if "src" not in _mem:
        s = open(os.path.abspath(__file__), encoding="utf8").read()
        _mem["src"] = hashlib.md5(s[s.index("class Form:"):s.index("\ndef morph(")].encode()).hexdigest()
    return _mem["src"]


def template(detail=1.0):
    """shared mesh: v (cm), f triangles, n normals. detail 1 = 17 000 triangles, .5 = 8 000, 1.5 = 26 000"""
    if ("t", detail) not in _mem:
        def make():
            t = time.time()
            s = sculpt()
            m = s.mesh(.22, snap=1)
            v, f = _remesh(s, m.v, m.lv[m.tris()[0]], lambda P: _size(P, detail ** -.5))
            e = np.sort(np.concatenate([f[:, :2], f[:, 1:], f[:, ::2]]), 1)
            e, k = np.unique(e, axis=0, return_counts=True)
            rim = np.unique(e[k == 1])
            v[rim, 2] = s.lo[2] + .1
            c = np.stack([v[:, 0] + 1.8 - (v[:, 2] + 4.5) * .37, v[:, 1], 0 * v[:, 0]], 1)
            v = v - c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), .1) * (.22 * step(v[:, 2], -9.9, -11.3))[:, None]       # ends under the skin of the body
            print("head template: %d triangles in %.0f s" % (len(f), time.time() - t))
            return dict(v=v, f=f, n=Part(v, f).normals())
        _mem["t", detail] = store("template", (_source(), detail), make)
    return _mem["t", detail]


# ---------------------------------------------------------------- morphs
def morph(P, p=None):
    """moves points of the base head (cm) to where they are on the person p; works for anything near the head"""
    p = {**FACE, **(p or {})}
    P = np.asarray(P, float).reshape(-1, 3)
    q = half(P)
    x, y, z = q.T
    d = np.zeros_like(q)                                        # displacement on the left half
    a = p["age"]
    old = np.clip((a - .35) / .65, 0, 1)

    def G(c, r, flat=False):
        k = (((q - c) / r) ** 2).sum(1)
        return np.exp(-k * k) if flat else np.exp(-k)

    def add(m, dx=0, dy=0, dz=0):
        for i, v in enumerate((dx, dy, dz)):
            if np.ndim(v) or v:
                d[:, i] += m * v
    # ---- skull, forehead, brow
    add(1, 0, 0, p["top"] * step(z, 5, 12.5))
    add(step(x, -5, -9), -p["occ"])
    add(G((8.6, 0, 7.4), (4.0, 5.5, 3.4)), p["fore"])
    b = p["brow"] - .5
    add(G((9.6, 2.3, 3.65), (2.0, 2.2, .85)), .55 * b)
    add(G((9.7, 0, 3.5), (1.6, 1.3, .9)), .40 * b + p["glab"])
    add(G((9.2, 2.7, 3.6), (2.5, 3.0, 1.0)), 0, 0, p["brow_z"] - .12 * old)
    add(G((8.9, 3.6, 3.6), (2.5, 1.5, .9)), 0, 0, p["arch"])
    # ---- eyes: the lids slide over the eyeball, the whole eye moves as one piece
    e = q - E
    r = np.linalg.norm(e, axis=1)
    m = step(r, 2.6, 1.55) * step(x, E[0] - .6, E[0])
    if m.any():
        u = e / np.maximum(r, 1e-6)[:, None]
        yaw, pit = np.arctan2(u[:, 1], np.maximum(u[:, 0], 1e-3)), np.arcsin(np.clip(u[:, 2], -1, 1))
        op = p["eye_open"] - 1.12
        wide = bell(np.maximum(np.abs(yaw) - .5, 0), .55)
        up, lo = step(pit, -.05, .25) * step(pit, 1.15, .55), step(pit, .05, -.25) * step(pit, -1.1, -.55)
        yaw2 = yaw * (1 + (p["eye_w"] - 1) * step(np.abs(pit), 1.0, .3))
        pit2 = pit + (.36 * op * up - .20 * op * lo) * wide
        t = np.radians(p["eye_tilt"])
        n = np.stack([np.cos(pit2) * np.cos(yaw2), np.cos(pit2) * np.sin(yaw2), np.sin(pit2)], 1) * r[:, None]
        n = np.stack([n[:, 0], n[:, 1] * np.cos(t) - n[:, 2] * np.sin(t), n[:, 1] * np.sin(t) + n[:, 2] * np.cos(t)], 1) * (1 + (p["eye_s"] - 1) * step(r, 2.4, 1.5))[:, None]
        d += (n - e) * m[:, None]
    m = step(np.linalg.norm(e / (3.0, 2.1, 1.7), axis=1), 1.45, .75)
    add(m, p["eye_x"] - E[0], p["eye_y"] - E[1], p["eye_z"] - E[2])
    c = _crease(P)
    add(1, -c * (1 - p["crease"]))
    lid = (z - E[2] - LU(np.clip((y - E[1]) / EW, -1, 1)))
    over = step(x, 7.6, 8.4) * bell((y - E[1] - .1) / 1.75)
    add(over * bell((lid - .62) / .42), .34 * p["puff"], 0, -.10 * p["puff"])
    hood = p["hood"] + .5 * old
    add(over * bell((lid - .50) / .24) * (.6 + .5 * step(y, 2.6, 4.4)), .10 * hood, 0, -.20 * hood)
    f = p["fold"]
    if f:                                                       # the skin of the upper lid runs down over the inner corner
        add(G((8.75, 1.72, 1.98), (.9, .50, .50)), .10 * f, .24 * f, -.22 * f)
        add(G((8.7, 1.55, 1.45), (.9, .45, .45)), .10 * f, .10 * f, .02 * f)
    bag = p["bags"] + .7 * old
    add(G((8.9, 3.0, .72), (1.0, 1.25, .30)), .13 * bag)
    add(G((8.8, 2.9, .22), (1.0, 1.5, .24)), -.10 * bag)
    # ---- nose
    N = G((10.4, 0, -.9), (2.4, 2.0, 2.7))
    add(N * np.maximum(x - 9.3, 0), p["nose_h"] - 1)
    add(G((9.4, 0, 1.75), (1.4, .95, 1.35)), p["nose_r"])
    add(G((9.8, 0, .4), (1.8, 1.7, 1.9)) * y, 0, p["nose_b"] - 1)
    add(step(np.abs(z + 2.25), 1.7, .75) * step(y, 3.4, 1.9) * step(x, 8.4, 9.6) * y * (.35 + .75 * step(y, .3, 1.2)), 0, p["nose_w"] - 1)
    add(G((10.8, 0, -2.3), (2.2, 2.3, 1.7)), 0, 0, -p["nose_l"])
    add(G((11.6, 0, -2.0), (1.3, 1.3, 1.1)), 0, 0, p["nose_tip"])
    add(G((10.3, 0, .3), (1.3, .75, 1.0)), p["nose_hump"])
    k = G((11.2, 0, -1.95), (1.15, 1.25, .95)) * p["nose_ball"]
    add(k, (x - 11.0) * .30, y * .30, (z + 1.95) * .22)
    k = G((10.2, 1.55, -2.35), (1.15, .60, .85)) * p["flare"]
    add(k, 0, .22, .10)
    # ---- mouth
    yy = np.minimum(y, 3.4)
    t = z - MZ - ZL(yy)
    on = step(x, 7.0, 8.6)
    lu, ll = p["lip_u"] - .22 * old, p["lip_l"] - .18 * old
    hu, hl = HU(yy), HL(yy)
    k = np.where(t > 0, np.minimum(t, hu) * step(t, hu + 1.3, hu), 0) * on
    add(k, 0, 0, lu - 1)
    k = np.where(t < 0, np.minimum(-t, hl) * step(-t, hl + .9, hl), 0) * on
    add(k, 0, 0, -(ll - 1))
    w = bell(y / 2.6) * on
    add(w * bell((t - .45) / .55) * (t > -.1), .42 * (lu - 1))
    add(w * bell((t + .50) / .60) * (t < .1), .42 * (ll - 1))
    add(G((9.4, 0, -5.35), (3.0, 4.2, 1.9)) * y, 0, p["mouth_w"] - 1)
    add(G((9.9, 0, -5.2), (3.6, 3.6, 2.0)), 0, 0, p["mouth_z"])
    add(G((10.0, 0, -4.9), (5.0, 3.9, 2.9)), p["mouth_out"])
    add(G((9.1, 2.65, -5.42), (1.5, .95, .80)), 0, .06 * p["smile"], .20 * p["smile"] - .10 * old)
    # ---- cheeks, jaw, chin
    k = G((6.9, 5.3, -.5), (2.8, 1.9, 1.5))
    add(k, .30 * p["cheek"], .34 * p["cheek"])
    k = G((7.0, 4.7, -3.7), (3.0, 2.3, 2.4))
    cf = p["cheek_fat"] - .35 * old
    add(k, .36 * cf, .50 * cf)
    add(step(z, -1.0, -5.0) * step(z, -13.0, -8.0) * step(x, 10.0, 5.5) * step(x, -4.5, -.5) * y, 0, p["jaw_w"] - 1)
    add(G((1.0, 5.9, -6.6), (1.9, 1.4, 1.7)), -.15 * p["jaw_sq"], .34 * p["jaw_sq"], -.34 * p["jaw_sq"])
    add(G((9.4, 0, -9.2), (3.2, 3.2, 2.3)), 0, 0, -p["chin"])
    add(G((9.3, 0, -8.9), (2.4, 3.2, 1.7)) * y, 0, p["chin_w"] - 1)
    add(G((9.8, 0, -8.6), (3.0, 3.2, 2.1)), p["chin_out"])
    add(G((6.4, 3.9, -8.1), (2.2, 1.4, 1.3)), 0, .16 * old, -.26 * old)                                              # jowls
    # ---- lines of age
    s1, g1 = _naso(P)
    add(s1, .20 * (a - .3), .06 * (a - .3))
    add(g1, -.16 * (a - .3))
    dd, sx, tt = flat(P, [(8.5, 2.95, -5.7), (8.3, 3.1, -6.6), (8.0, 2.9, -7.7)])
    add(bell(dd, .28) * np.sin(np.clip(tt, .02, .98) * np.pi) * on, -.13 * old)
    add(G((5.9, 5.9, 3.2), (2.2, 1.3, 1.9)), 0, -.24 * old)
    # ---- ears
    k = step(form()(P), .02, .7) * step(np.linalg.norm((q - (-1.5, 7.8, .3)) / (3.6, 2.6, 4.2), axis=1), 1.25, .95)
    if k.any():
        ex = q - EAR
        es = (p["ear"] + .06 * old - 1)
        ro = np.radians(-14 * p["ear_out"])
        w = np.stack([ex[:, 0] * np.cos(ro) - ex[:, 1] * np.sin(ro), ex[:, 0] * np.sin(ro) + ex[:, 1] * np.cos(ro), ex[:, 2]], 1) * (1 + es)
        w[:, 2] -= .25 * old * step(z, -1, -3)
        d += (w - ex) * k[:, None]
    # ---- neck
    fem = p["female"]
    k = step(z, -5.5, -10.0)
    nk = p["neck"] * (1 - .13 * fem) - 1
    add(k * y, 0, nk)
    add(k * (x + 1.8 + (-4.5 - z) * .37), nk)
    add(G((1.9, 0, -12.6), (1.6, 1.0, 1.5)), -.55 * (1 - p["adam"] * (1 - fem)))
    out = q + d
    # ---- whole head
    out[:, 2] = np.where(z < 0, out[:, 2] * (1 + (p["length"] - 1) * step(z, 0, -3)), out[:, 2])
    out[:, 0] *= p["depth"]
    out[:, 1] *= p["width"]
    out[:, 1] *= np.sign(P[:, 1])
    if p["asym"]:                                               # nobody is symmetric
        out += wobble(P, int(p["seed"]) + 11, .10 * p["asym"]) * step(np.abs(z), 16, 12)[:, None]
    return out


def unmorph(P, p, n=4):
    """the other way round: where a point of the person lies on the base head"""
    P = np.asarray(P, float)
    q = P.copy()
    for _ in range(n):
        q += P - morph(q, p)
    return q


def head(p=None):
    """the person's head as a Sculpt in cm, e.g. to fit a hat or a collar"""
    s = sculpt()
    p = {**FACE, **(p or {})}
    s.sym = False
    b = s.ops
    o = Sculpt()
    base = Sculpt(sym=True)
    base.ops, base.lo, base.hi = b, s.lo, s.hi
    o.add(lambda P: base(unmorph(P, p, 2)), 0)                  # no box: beside a box a Sculpt gives only the distance to the box, and clothes are cut with an offset
    o.lo, o.hi = s.lo * 1.04, s.hi * 1.04
    return o


def wobble(v, seed, amount=.10, size=17.0):
    """small irregularities: nobody is symmetric"""
    r = np.random.default_rng(seed)
    out = np.zeros_like(v)
    for _ in range(7):
        k, a = r.normal(0, 1 / size, 3), r.normal(0, 1, 3)
        out += np.sin(v @ k * 2 * np.pi + r.random() * 6.3)[:, None] * a * amount / 7 ** .5
    return out


# ---------------------------------------------------------------- the finished head on the game's skeleton
O = np.array([.70, 0, 12.13])                                   # ear canals in the rest pose
PITCH = 0.0


def place(v, k=1.0):
    """cm round the ears -> units in the rest pose"""
    return (np.asarray(v, float) @ rot("y", PITCH).T) * CM * k + O


def unplace(v, k=1.0):
    return ((np.asarray(v, float) - O) / (CM * k)) @ rot("y", PITCH)


# ---------------------------------------------------------------- where things are on the base head (all take base coordinates in cm)
def azimuth(q):
    """degrees round the head: 0 front, 180 back"""
    return np.degrees(np.arctan2(np.abs(q[:, 1]), q[:, 0]))


HAIRLINE = curve([0, 14, 24, 33, 40, 48, 58, 66, 74, 79, 86, 95, 108, 116, 126, 143, 160, 180], [7.75, 7.9, 8.15, 7.6, 5.9, 4.7, 3.9, 2.6, .2, -.6, 2.4, 3.5, 3.2, .8, -1.9, -4.7, -6.1, -6.6])


def scalp_depth(q, line=0.0, recede=0.0, peak=0.0, noise=.25):
    """how far (cm) a place lies inside the hairline. line: whole front line up (cm), recede: bays over the temples 0..1, peak: point in the middle"""
    a = azimuth(q)
    z = HAIRLINE(a) + line * bell(a / 42) + recede * (2.6 * bell((a - 25) / 13) + .5 * bell(a / 30)) - peak * .8 * bell(a / 9)
    return q[:, 2] - z - noise * (np.sin(a * .9 + q[:, 2]) + np.sin(a * 2.3 + 1.7 * q[:, 1])) * .5


def scalp_mask(q, line=0.0, recede=0.0, peak=0.0, soft=.45, noise=.25):
    """1 where hair grows"""
    return step(scalp_depth(q, line, recede, peak, noise), -soft, soft) * step(form()(q), .55, .25)      # not on the ears


def lip_mask(q):
    y, t = np.abs(q[:, 1]), q[:, 2] - MZ
    yy = np.minimum(y, 3.4)
    t = t - ZL(yy)
    return np.clip((HU(yy) - t) / .10, 0, 1) * np.clip((t + HL(yy)) / .14, 0, 1) * (q[:, 0] > 8.2) * step(y, 2.72, 2.5)


def beard_mask(v, p=None):
    """1 where a beard grows, 0 elsewhere; base coordinates (or those of a person p)"""
    q = half(v if not p else unmorph(v, p))
    x, y, z = q.T
    top = np.interp(x, (-.5, 1.2, 2.6, 4.5, 6.5, 8.0, 9.2, 10.2), (1.2, .8, -1.2, -2.7, -3.4, -3.35, -2.95, -2.75))
    m = step(top - z, -.45, .45) * step(x, -.7, .5)
    m *= step(z, -13.4, -11.6) * step(x + .55 * (z + 10), .2, 1.4)                                                        # throat
    yy = np.minimum(y, 3.4)
    t = z - MZ - ZL(yy)
    lip = (t < HU(yy) + .10) & (t > -HL(yy) - .10) & (x > 8.0) & (y < 2.75)
    m = np.where(lip, 0, m)
    m *= 1 - .85 * bell((y - 1.9) / .60) * bell((z + 6.9) / .42) * (x > 8.4)                                              # bare spots beside the lower lip
    m *= 1 - .75 * bell(y / .22) * step(z, -4.9, -4.4) * (x > 9)
    m *= np.where(z > -3.2, step(y, 1.7, 2.3), 1)                                                                         # not on the nose
    return m * step(np.linalg.norm((q - (-1.5, 7.8, .3)) / (2.6, 1.6, 3.3), axis=1), .85, 1.1)


BROW = [(9.85, .95, 2.98), (9.80, 1.65, 3.28), (9.60, 2.55, 3.50), (9.10, 3.55, 3.62), (8.35, 4.45, 3.42), (7.4, 5.25, 2.92)]


def brow_mask(q, thick=1.0):
    """shape of the eyebrows, 0..1, and how far along"""
    d, s, t = flat(q, BROW)
    w = np.interp(t, (0, .08, .35, .65, 1), (.30, .46, .44, .32, .12)) * thick
    return step(d / w, 1.25, .55) * (q[:, 0] > 5.5) * (np.abs(q[:, 1]) > .5), t


def slit_mask(q):
    """edges and corners of the lids that touch the eye"""
    h = half(q)
    y, z = h[:, 1] - E[1], h[:, 2] - E[2]
    k = np.clip(y / EW, -1.1, 1.05)
    d = np.maximum(z - LU(k), LL(k) - z)
    r = np.linalg.norm(h - E, axis=1)
    return step(d, .055, -.01) * (h[:, 0] > E[0] + .2) * (np.abs(y) < 1.65) * step(r, 1.62, 1.5)


# ---------------------------------------------------------------- fine detail, drawn once for everybody in the space of the base head
MAP = (3072, 2048)
Z0, Z1 = -15.5, 13.5


def fuv(q):
    """base coordinates -> place on the detail maps (0..1): round the head, up"""
    return np.stack([np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi) + .5, (q[:, 2] - Z0) / (Z1 - Z0)], 1)


def _noise(shape, cells, rng):
    """smooth noise 0..1 that closes round the head; cells = (across, up)"""
    cx, cy = int(cells[0]), int(cells[1])
    g = rng.random((cy + 3, cx))
    g = np.concatenate([g[:, -1:], g, g[:, :2]], 1)
    x, y = np.arange(shape[0]) / shape[0] * cx + 1, np.arange(shape[1]) / shape[1] * cy + 1
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j
    fx, fy = (fx * fx * (3 - 2 * fx)).astype(np.float32), (fy * fy * (3 - 2 * fy)).astype(np.float32)[:, None]
    g = g.astype(np.float32)
    a = g[j][:, i] * (1 - fx) + g[j][:, i + 1] * fx
    b = g[j + 1][:, i] * (1 - fx) + g[j + 1][:, i + 1] * fx
    return a * (1 - fy) + b * fy


def _dots(shape, n, r, rng, sq=2.0, lo=(0, 0), hi=(1, 1)):
    """n soft dots of radius r (cm) on the front of the map"""
    out = np.zeros((shape[1], shape[0]), np.float32)
    px, py = shape[0] / (2 * np.pi * 8.8), shape[1] / (Z1 - Z0)                               # pixels per cm at the face
    X, Y = rng.uniform(lo[0], hi[0], n) * shape[0], rng.uniform(lo[1], hi[1], n) * shape[1]
    R = r * rng.uniform(.6, 1.4, n)
    A = rng.uniform(.5, 1, n)
    k = int(np.ceil(max(px, py) * r * 2))
    oy, ox = np.mgrid[-k:k + 1, -k:k + 1]
    ix, iy = X.astype(int), Y.astype(int)
    for dy, dx in zip(oy.ravel(), ox.ravel()):
        d = np.hypot((ix + dx - X) / px, (iy + dy - Y) / py) / R
        m = d < 1.6
        if m.any():
            np.maximum.at(out, ((iy[m] + dy) % shape[1], (ix[m] + dx) % shape[0]), (A * bell(d))[m])
    return out


def _lines(shape, L):
    """soft lines on the map. L: [(points (y, z) seen from the front, x there), depth, width cm]; both sides"""
    out = np.zeros((shape[1], shape[0]), np.float32)
    for P, dep, w in L:
        P = path(np.asarray(P, float), 60)
        for s in (1, -1):
            Q = P * (1, s, 1)
            uv = fuv(Q) * shape
            px, py = shape[0] / (2 * np.pi * np.hypot(Q[:, 0], Q[:, 1]).mean()), shape[1] / (Z1 - Z0)
            m = 3 * w
            x0, x1, y0, y1 = int(uv[:, 0].min() - m * px), int(uv[:, 0].max() + m * px) + 2, int(uv[:, 1].min() - m * py), int(uv[:, 1].max() + m * py) + 2
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, shape[0]), min(y1, shape[1])
            if x1 <= x0 or y1 <= y0:
                continue
            Y, X = np.mgrid[y0:y1, x0:x1]
            best, tt = np.full(X.shape, 1e9), np.zeros(X.shape)
            for i in range(len(uv) - 1):
                a, b = uv[i] / (px, py), uv[i + 1] / (px, py)
                d = b - a
                ex, ey = X / px - a[0], Y / py - a[1]
                u = np.clip((ex * d[0] + ey * d[1]) / max(d @ d, 1e-12), 0, 1)
                r = (ex - u * d[0]) ** 2 + (ey - u * d[1]) ** 2
                k = r < best
                best, tt = np.where(k, r, best), np.where(k, (i + u) / (len(uv) - 1), tt)
            f = np.sin(np.clip(tt, .03, .97) * np.pi) ** .6
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], dep * f * np.exp(-best / w ** 2))
    return out


def _age_lines(rng):
    L = []
    for z, d in ((5.35, .8), (6.25, 1.0), (7.15, .9), (7.95, .6)):                              # forehead
        j = lambda: rng.uniform(-.12, .12)
        L.append(([(9.5, -.1, z + j()), (9.4, 1.3, z + .12 + j()), (8.9, 2.8, z + .22 + j()), (8.1, 4.1, z - .05 + j())], d * .8, .12))
    for y, z0, z1 in ((.42, 3.0, 4.7), (.75, 3.1, 4.3)):                                        # between the brows
        L.append(([(9.8, y, z0), (9.8, y - .06, (z0 + z1) / 2), (9.7, y + .05, z1)], .9, .08))
    L.append(([(9.3, .1, 2.35), (9.2, .7, 2.5), (9.0, 1.2, 2.3)], .5, .07))                      # root of the nose
    for a in (-46, -30, -14, 0, 13, 27, 42):                                                    # crow's feet
        t, r = np.radians(a), np.linspace(.25, 1.7 - .012 * abs(a), 5)
        y, z = 4.72 + r * np.cos(t) * .62, 1.70 + r * np.sin(t) + .10 * r ** 2 * np.sign(a)
        L.append((np.stack([7.75 - r * np.cos(t) * .95, y, z], 1), .75, .055))
    for k in range(5):                                                                          # below the eye
        L.append(([(8.8, 2.0 + .1 * k, 1.0 - .13 * k), (8.95, 3.0, .92 - .17 * k), (8.4, 4.2, 1.10 - .15 * k)], .55 - .05 * k, .05))
    L.append((NASO + [(8.3, 3.4, -5.9)], 1.0, .10))
    L.append(([(8.5, 2.95, -5.7), (8.3, 3.1, -6.6), (8.0, 2.9, -7.7)], .8, .10))
    for z in (-10.9, -12.2, -13.5):                                                             # neck
        L.append(([(3.0, 0, z), (1.5, 3.0, z + .5), (-1.5, 5.0, z + 1.5)], .28, .09))
    for y in np.linspace(.15, 2.2, 9):                                                          # small lines over the lip
        L.append(([(10.8, y, -4.35 + .06 * y), (10.7, y * 1.05, -4.05 + .05 * y)], .14, .05))
    return L


def maps():
    """shared pictures: red = pores and lip lines, green = lines of age, blue = freckles, alpha = stubble (all 0..1)"""
    def make():
        rng = np.random.default_rng(5)
        W, H = MAP
        X = (np.arange(W) / W - .5) * 2 * np.pi
        Z = Z0 + np.arange(H) / H * (Z1 - Z0)
        front = bell(np.degrees(np.abs(X)) / 75)[None]
        px, py = W / (2 * np.pi * 8.8), H / (Z1 - Z0)
        # pores: small pits, coarser on nose and cheeks; fine criss-cross skin
        p1 = _dots(MAP, 60000, .040, rng, lo=(.15, .1), hi=(.85, .95))
        p2 = _dots(MAP, 11000, .060, rng, lo=(.33, .32), hi=(.67, .58))
        Y_ = np.sin(X)[None] * 8.8
        zone = bell((np.abs(Y_) - 1.8) / 2.6) * bell((Z[:, None] + 1.0) / 3.2)
        fine = np.abs(_noise(MAP, (W / 9, H / 9), rng) - .5) * 2
        mid = _noise(MAP, (W / 26, H / 26), rng)
        h = .55 + .16 * (fine - .5) + .08 * (mid - .5) - .26 * p1 * (.4 + .6 * front) - .40 * p2 * zone
        # lips: fine upright lines
        yy = np.minimum(np.abs(Y_), 3.4)
        t = Z[:, None] - MZ - ZL(yy)
        lip = step(HU(yy) - t, -.05, .1) * step(t + HL(yy), -.05, .1) * (np.abs(Y_) < 2.7) * (np.abs(X)[None] < 1.0)
        warp = _noise(MAP, (W / 60, H / 40), rng) * .5
        ln = np.abs(np.sin((Y_ + warp * .35) * (11 + 3 * np.sin(Y_ * 2.3)))) ** .6
        h = h * (1 - lip) + lip * (.35 + .22 * ln * _noise(MAP, (W / 18, H / 50), rng) + .12 * mid)
        age = _lines(MAP, _age_lines(rng))
        fr = np.maximum(_dots(MAP, 2600, .085, rng, lo=(.2, .25), hi=(.8, .85)) * (.35 + .65 * bell((Z[:, None] - .2) / 3.0)), .8 * _dots(MAP, 90, .16, rng, lo=(.1, .1), hi=(.9, .9)))
        st = _dots(MAP, 90000, .015, rng, lo=(.15, .02), hi=(.85, .55))
        return dict(a=np.clip(np.stack([h, 1 - age, fr, st], -1), 0, 1).astype(np.float16))
    import bpy
    f = os.path.join(OUT, "cache", "heads", "skin_%s.png" % hashlib.md5((_source() + open(os.path.abspath(__file__), encoding="utf8").read().split("def maps():")[1].split("# ----")[0]).encode()).hexdigest()[:12])
    if not os.path.exists(f):
        a = make()["a"].astype(np.float32)
        im = bpy.data.images.new("skin detail", MAP[0], MAP[1], alpha=True, float_buffer=False, is_data=True)
        im.alpha_mode = "CHANNEL_PACKED"
        im.pixels.foreach_set(a.ravel())
        im.file_format = "PNG"
        t = f[:-4] + ".tmp%d.png" % os.getpid()
        os.makedirs(os.path.dirname(f), exist_ok=True)
        im.filepath_raw = t
        im.save()
        bpy.data.images.remove(im)
        try:
            os.replace(t, f)
        except OSError:
            f = t
    im = bpy.data.images.load(f, check_existing=True)
    im.colorspace_settings.name = "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    return im


# ---------------------------------------------------------------- skin
def lum(c):
    return .21 * c[0] + .72 * c[1] + .07 * c[2]


def tints(v, p=None, shave=0.0, lips=None, flush=.5, tired=.4, hair=None, scalp=0.0, tone=None, base=False, brow=.0, brow_c=None, lash=.6):
    """colour painted on the skin (factor - 1) and how oily it is. v in cm (base=True: base coordinates).
    shave: shadow of a shaved beard, scalp: shadow of hair on the scalp (array or number), hair: linear hair colour, tone: linear skin colour"""
    q = np.asarray(v, float) if base else unmorph(v, {**FACE, **(p or {})})
    p = {**FACE, **(p or {})}
    h = half(q)
    x, y, z = h.T
    tone = np.array(tone if tone is not None else (.45, .25, .17), float)
    dark = float(np.clip(1 - lum(tone) / .28, 0, 1))                                    # 0 fair .. 1 very dark
    t = np.ones((len(q), 3))

    def lay(f, c):
        nonlocal t
        t = t * (1 + np.clip(f, 0, 1)[:, None] * (np.asarray(c, float) - 1))
    face = step(x, 3.5, 6.5)
    f = lip_mask(q)
    lipc = np.asarray(lips, float) if lips is not None else np.array([.90, .66, .64]) * (1 - dark) + np.array([.80, .66, .70]) * dark
    lay(f, lipc)
    tt = z - MZ - ZL(np.minimum(y, 3.4))
    lay(f * dark * bell((tt + .28) / .26) * bell(y / 1.5), (1.35, 1.12, 1.10))                  # lower lip is paler inside on dark skin
    lay(.55 * f * bell(tt / .10), (.62, .42, .42))
    red = flush * (1 - .65 * dark)
    lay(red * face * bell(np.hypot((y - 4.0) / 2.0, (z + 1.5) / 1.7)), (1.12, .80, .76))
    lay(red * bell(np.hypot(y / 1.5, (z + 1.9) / 1.5)) * (x > 9.6), (1.12, .80, .76))
    lay(.8 * red * bell(np.hypot(y / 1.6, (z + 8.6) / 1.2)) * (x > 8), (1.08, .86, .84))
    ear_ = step(form()(q), .1, .6) * step(np.linalg.norm((h - (-1.5, 7.8, .3)) / (3.2, 2.4, 3.8), axis=1), 1.2, .9)
    lay(red * 1.2 * ear_, (1.16, .74, .70))
    yellow = .35 * face * step(z, 4.2, 6.0) * step(z, 9.5, 8.0)
    lay(yellow, (1.02, 1.0, .92))
    r = np.hypot((y - 3.05) / 1.75, (z - .95) / .55)
    lay(tired * face * bell(r), (.80, .68, .74) if dark < .5 else (.72, .68, .70))              # shadows under the eyes
    lay(tired * face * bell(np.hypot((y - 1.75) / .55, (z - 1.75) / .9)), (.80, .66, .68))
    k = z - E[2] - LU(np.clip((y - E[1]) / EW, -1, 1))
    lay(.5 * face * bell((y - E[1]) / 1.6) * step(k, -.05, .1) * step(k, 1.5, .4), (.84, .70, .70))       # upper lid
    s = slit_mask(q)
    lay(s, (1.0, .74, .72) if dark < .5 else (.95, .66, .66))
    lay(.7 * s * bell((y - 1.80) / .24), (1.1, .72, .72))
    line = face * bell((y - E[1]) / 1.7) * np.maximum(bell((k - .03) / .07), .45 * bell((z - E[2] - LL(np.clip((y - E[1]) / EW, -1, 1)) + .04) / .06))
    lay(lash * line * (x > 7.6), (.34, .26, .25))                                                 # roots of the lashes
    lay(.8 * step(x, 9.4, 9.9) * bell(np.hypot((y - .68) / .35, (z + 2.9) / .45)), (.45, .28, .26))    # nostrils
    if brow:
        bc = np.clip(np.asarray(brow_c if brow_c is not None else hair if hair is not None else (.03, .02, .015)) / tone, .05, 1.2)
        lay(brow * brow_mask(q)[0], bc)
    if np.ndim(shave) or shave:
        hc = np.asarray(hair if hair is not None else (.03, .02, .015))
        lay(np.asarray(shave) * beard_mask(q), np.clip(.42 + .58 * (hc / tone), 0, 1) * (.95, 1.0, 1.06))
    if np.ndim(scalp) or scalp:
        hc = np.asarray(hair if hair is not None else (.03, .02, .015))
        lay(np.asarray(scalp), np.clip(hc / tone * 1.0, .02, 1.1))
    oil = .55 * face * (bell(np.hypot(y / 1.4, (z + .3) / 3.2)) * (x > 9.3) + .8 * bell(np.hypot(y / 4.0, (z - 6.3) / 2.0)) + .4 * bell(np.hypot((y - 4.3) / 1.6, (z + .2) / 1.0))) + .75 * f + 1.6 * s
    return t - 1, np.clip(oil, 0, 1.6)


def skin_material(name, c="#b98463", rough=.56, seed=0, age=.3, freckles=0.0, stubble=0.0, stubble_c="#1c1410", paint=None, pores=1.0, sweat=.02, blotch=1.0, dark=False):
    """skin for the shared head mesh: colour zones from the points, pores, lines, freckles and stubble from the shared maps, paint = picture file laid over"""
    from . import mat
    import bpy
    n = mat.Net(name)
    c = mat.rgb(c) if isinstance(c, str) else c
    uv = n.attr("fuv")

    def tex(im):
        t = n.t.nodes.new("ShaderNodeTexImage")
        t.image, t.interpolation, t.extension = im, "Cubic", "EXTEND"
        n.t.links.new(uv, t.inputs[0])
        return t
    t = tex(maps())
    sp = n.t.nodes.new("ShaderNodeSeparateColor")
    n.t.links.new(t.outputs[0], sp.inputs[0])
    pore, line, frk, dots = sp.outputs[0], sp.outputs[1], sp.outputs[2], t.outputs[1]
    a, b, d = n.noise(1.7, 4, .6, seed=seed), n.noise(7, 5, .65, seed=seed + 1), n.noise(26, 4, .7, seed=seed + 2)
    k = .16 * blotch
    col = n.mix(n.ramp(a, .3, .7), mat.shade(c, 1 - .6 * k), (c[0] * (1 + .6 * k), c[1] * (1 + .25 * k), c[2] * (1 + .1 * k)))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .42, .75), .42 * blotch), col, (c[0] * 1.02, c[1] * .80, c[2] * .74))
    col = n.mix(n.math("MULTIPLY", n.ramp(d, .5, .8), .16 * blotch), col, mat.shade(c, .74))
    col = n.mix(n.math("MULTIPLY", n.ramp(pore, .5, .1), .28), col, (c[0] * .62, c[1] * .45, c[2] * .40))
    old = max(0.0, age - .22) ** 1.5
    if old:
        col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, line), .5 * old), col, (c[0] * .58, c[1] * .42, c[2] * .38))
    fr = freckles + .25 * max(0, age - .6)
    if fr:
        col = n.mix(n.math("MULTIPLY", frk, min(1, fr)), col, (c[0] * .58, c[1] * .42, c[2] * .32))
    if stubble:
        m = n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(dots, .15, .6), n.attr("beard", "Fac")), stubble, clamp=True)
        col = n.mix(m, col, mat.rgb(stubble_c) if isinstance(stubble_c, str) else stubble_c)
    if paint:
        pt = tex(bpy.data.images.load(paint, check_existing=True))
        cov = pt.outputs[1]
    # surface: pores and lines pressed in
    h = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", pore, n.attr("mapw", "Fac")), .0058 * pores), n.math("MULTIPLY", line, .045 * old))
    h = n.math("ADD", h, n.math("MULTIPLY", n.noise(14, 5, .65, seed=seed + 4), .0035))
    nm = n.bump(h, 1.0, .5)
    ro = n.math("ADD", n.math("MULTIPLY", b, .10), rough - .05)
    ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", n.attr("oil", "Fac"), .12), clamp=True)
    # the zones first, paint on top of them
    zone = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.attr("tint"), i1=(1, 1, 1))
    col = n.mix(1.0, col, zone, "MULTIPLY")
    if paint:
        col = n.mix(cov, col, pt.outputs[0])
        ro = n.math("ADD", ro, n.math("MULTIPLY", cov, .12))
    L = lum(c)
    return n.finish(col, ro, 0, nm, tint=False, Subsurface_Weight=.30, Subsurface_Radius=(1.0, .36, .18), Subsurface_Scale=.022 + .02 * min(1, L / .3), Specular_IOR_Level=.30 + .10 * min(1, L / .25), Coat_Weight=sweat, Coat_Roughness=.28)


# ---------------------------------------------------------------- eyes
def eye_material(name, c="#4a2f1b", yellow=0.0, red=.3):
    """er = angle from the pupil centre, ev = direction on the eyeball"""
    from . import mat
    n = mat.Net(name)
    ir = mat.rgb(c) if isinstance(c, str) else c
    r, ev = n.attr("er", "Fac"), n.attr("ev")
    flatv = n.put("ShaderNodeVectorMath", {"operation": "MULTIPLY"}, Vector=ev, i1=(0, 1, 1))
    ang = n.put("ShaderNodeVectorMath", {"operation": "NORMALIZE"}, Vector=flatv)
    ray = n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=ang, Scale=11.0)
    ray = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=ray, i1=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", r, 7.0)))
    fib = n.noise(1.0, 4, .7, vec=ray)
    iris = n.mix(n.ramp(fib, .30, .70), mat.shade(ir, .40), mat.shade(ir, 1.9))
    iris = n.mix(n.math("MULTIPLY", n.ramp(r, .30, .20), .5), iris, (ir[0] * 2.0, ir[1] * 1.35, ir[2] * .8))      # warmer round the pupil
    iris = n.mix(n.ramp(r, .43, .505), iris, mat.shade(ir, .10))
    pup = n.ramp(r, .185, .165)
    iris = n.mix(pup, iris, (.0015, .0015, .0015))
    ve = n.noise(5, 7, .78, vec=n.attr("rest"), dist=2.6)
    w0 = (.50, .45 - .02 * yellow, .40 - .12 * yellow)
    white = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(ve, .57, .66), n.ramp(r, .55, 1.1)), red), w0, (.42, .10, .07))
    white = n.mix(n.math("MULTIPLY", n.ramp(r, .62, 1.25), .75), white, (.42, .24, .20))
    col = n.mix(n.ramp(r, .490, .525), iris, white)
    nm = n.bump(fib, .25, .01)
    m = n.finish(col, .35, 0, nm, tint=False, Specular_IOR_Level=.3, Coat_Weight=1.0, Coat_Roughness=.015, Coat_IOR=1.45, Subsurface_Weight=.1, Subsurface_Radius=(1, .4, .3), Subsurface_Scale=.02)
    return m


def eyes(p=None, color="#4a2f1b", look=(0, 0), seed=0, mat=None):
    """both eyeballs in cm with the attributes the eye material needs. look: degrees to the left and up"""
    p = {**FACE, **(p or {})}
    c = morph(np.array([E * (1, -1, 1), E]), p)
    out = []
    for i, s in enumerate((-1, 1)):
        b = ball(1.2, mat or "eye " + color, 40).xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))        # pole forwards
        d = b.v / 1.2
        r = np.arccos(np.clip(d[:, 0], -1, 1))
        b.v += np.array([1, 0, 0]) * (.09 * bell(r, .42))[:, None]                                          # cornea
        b.at["er"], b.at["ev"] = r, d
        out.append(b.rot("z", s * 1.0 + look[0]).rot("y", -look[1]).scale(p["eye_s"]).move(*c[i]))
    return join(out)


def tear(p=None):
    """thin wet line between lower lid and eye, cm"""
    from .core import tube
    q = np.linspace(-.93, .90, 22)
    out = []
    for s in (-1, 1):
        y, z = q * EW, LL(q) + .015
        x = np.sqrt(np.maximum(1.235 ** 2 - y * y - z * z, .02))
        P = morph((np.stack([x, y, z], 1) + E) * (1, s, 1), p)
        out.append(tube(P, .030, 5, "plain #d8c4b8 rough=.05 coat=1 var=0 bumpy=0"))
    return join(out)


def unit2(q):
    d = q * (1, 1, 0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def skin_part(p=None, detail=1.0, mat="skin #b98463", **tint):
    """the finished skin of the person p as a Part in cm: attributes for the materials, uv round the head"""
    p = {**FACE, **(p or {})}
    t = template(detail)
    q = t["v"]
    m = Part(morph(q, p), t["f"], mat=mat)
    f = fuv(q)
    m.at["tint"], m.at["oil"] = tints(q, p, base=True, **tint)
    m.at["beard"] = beard_mask(q)
    d = unit2(q)
    m.at["mapw"] = step(np.abs((d * t["n"]).sum(1)), .35, .75)
    m.at["fuv"] = np.c_[f, np.zeros(len(f))]
    u = f[m.lv].reshape(-1, 3, 2)                               # uv: close the seam at the back
    u[:, :, 0] += (u[:, :1, 0] - u[:, :, 0] > .5) * 1.0 - (u[:, :, 0] - u[:, :1, 0] > .5) * 1.0
    m.uv = u.reshape(-1, 2)
    return m
