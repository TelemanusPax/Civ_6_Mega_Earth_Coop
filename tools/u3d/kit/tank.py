"""Tanks and armoured cars 1916-1965. Everything is measured in REAL CENTIMETRES of the vehicle: x forward, y left, z up, ground at z = 0.
Tank.done() scales the model to the size of the game's tank and hangs the parts on its bones. See GUIDE_tank.md and samples/tk_*.py."""
import hashlib, math, os
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import mat
from .mat import rgb, shade, toward
from .core import *
from .core import Part, join
from .figure import Figure, curvature
U = 13.46                                                       # cm per unit at man's scale: material patterns keep their real size
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")


# ================================================================ placing
def seat(p, n=(0, 0, 1), up=(0, 0, 1), turn=0.0, lift=0.0):
    """4x4 place on a surface: z of the part = normal n, x of the part = 'up' along the surface (forward on level ones). turn in degrees, lift above the surface"""
    n = np.asarray(n, float) / np.linalg.norm(n)
    u = np.asarray(up, float)
    x = u - n * (u @ n)
    if np.linalg.norm(x) < .05 * np.linalg.norm(u):
        x = np.array([1.0, 0, 0]) - n * n[0]
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(n, x), n], 1) @ rot("z", turn)
    m[:3, 3] = np.asarray(p, float) + n * lift
    return m


def stamp(p, M):
    """many copies of a small part at places M: (n,4,4) matrices or (n,3) points"""
    M = np.asarray(M, float)
    if M.ndim == 2:
        P, M = M, np.repeat(np.eye(4)[None], len(M), 0)
        M[:, :3, 3] = P
    n, k, l = len(M), len(p.v), len(p.lv)
    if not n:
        return join([])
    o = np.arange(n)[:, None]
    return Part((np.einsum("nij,kj->nki", M[:, :3, :3], p.v) + M[:, None, :3, 3]).reshape(-1, 3), lv=(p.lv + o * k).ravel(), fs=np.concatenate([[0], (p.fs[1:] + o * l).ravel()]),
                uv=np.tile(p.uv, (n, 1)), mi=np.tile(p.mi, n), mats=p.mats, smooth=np.tile(p.sm, n), w={b: np.tile(x, n) for b, x in p.w.items()}, at={b: np.tile(x, (n,) + (1,) * (x.ndim - 1)) for b, x in p.at.items()})


def tree(part):
    if getattr(part, "_tree", None) is None:
        part._tree = BVHTree.FromPolygons([tuple(v) for v in part.v], [tuple(int(i) for i in f) for f in part.faces()])
    return part._tree


def on(part, p, d=(0, 0, -1), up=(0, 0, 1), turn=0.0, lift=0.0, flat=0.0):
    """place where a ray from p along d meets a part (turret, hull ...). flat > 0: the normal is the mean over that radius"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    q, n, _, _ = tree(part).ray_cast(Vector(p), Vector(d))
    if q is None:
        raise ValueError("on(): no surface seen from %s along %s" % (tuple(p), tuple(d)))
    n = np.array(n)
    n = -n if n @ d > 0 else n
    if flat:
        m, s = seat(q, n), n.copy()
        for a in range(8):
            c = np.asarray(q) + (m[:3, 0] * math.cos(a * .785) + m[:3, 1] * math.sin(a * .785)) * flat + n * flat
            r = tree(part).ray_cast(Vector(c), Vector(-n), flat * 3)
            if r[0] is not None:
                s += np.array(r[1]) * (1 if r[1] @ Vector(n) > 0 else -1)
        n = s
    return seat(q, n, up, turn, lift)


def spaced(P, gap, ends=0.0, closed=False):
    """points along a line of points, about gap apart, starting 'ends' from both ends"""
    P = np.asarray(P, float)
    P = np.concatenate([P, P[:1]]) if closed else P
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(1, int(round((s[-1] - 2 * ends) / gap)))
    t = np.linspace(ends, s[-1] - ends, n + 1)[:n if closed else None]
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


# ================================================================ outlines in 2D
def area2(o):
    o = np.asarray(o, float)
    return .5 * np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1])


def ccw(o):
    o = np.asarray(o, float)
    return o if area2(o) > 0 else o[::-1]


def clean(o, d=1e-4):
    """without double points"""
    o = np.asarray(o, float)
    return o[np.linalg.norm(o - np.roll(o, 1, 0), axis=1) > d]


def inset(o, d):
    """outline moved inwards by d (counter-clockwise outlines)"""
    e = np.roll(o, -1, 0) - o
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    a, b = np.roll(n, 1, 0), n
    return o + (a + b) * (d / np.maximum(1 + (a * b).sum(1), .2))[:, None]


def inset_edges(o, d):
    """outline whose edges (point i to i + 1) move inwards by d[i]"""
    e = np.roll(o, -1, 0) - o
    n = np.stack([-e[:, 1], e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    c = (o * n).sum(1) + d
    out = o.copy()
    for i in range(len(o)):
        A = np.stack([n[i - 1], n[i]])
        out[i] = np.linalg.solve(A, [c[i - 1], c[i]]) if abs(np.linalg.det(A)) > .02 else o[i] + n[i] * d[i]
    return out


def rounded(o, r, n=4):
    """outline with round corners, r one radius or one per corner; gives len(o) * (n + 1) points"""
    o = np.asarray(o, float)
    r = np.broadcast_to(np.asarray(r, float), (len(o),))
    out = []
    for i in range(len(o)):
        p, a, b = o[i], o[i - 1], o[(i + 1) % len(o)]
        u, v = a - p, b - p
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / max(lu, 1e-9), v / max(lv, 1e-9)
        c = np.clip(u @ v, -1, 1)
        half = math.acos(c) / 2                                 # half the inner angle
        if r[i] <= 0 or half > 1.565 or half < .02:
            out += [p] * (n + 1)
            continue
        t = min(r[i] / math.tan(half), .49 * lu, .49 * lv)
        q = t * math.tan(half)
        m = p + (u + v) / np.linalg.norm(u + v) * (q / math.sin(half))
        a0, a1 = p + u * t - m, p + v * t - m
        w = math.atan2(a0[0] * a1[1] - a0[1] * a1[0], a0 @ a1)
        for k in np.linspace(0, w, n + 1):
            out.append(m + (a0[0] * math.cos(k) - a0[1] * math.sin(k), a0[0] * math.sin(k) + a0[1] * math.cos(k)))
    return np.array(out)


def rect(l, w, r=0.0, n=4, x=0.0, y=0.0):
    o = np.array([(-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2)]) + (x, y)
    return rounded(o, r, n) if r else o


def circle(r, n=32, x=0.0, y=0.0, ry=None, a0=0.0):
    return ring(n, r, ry=ry, a0=a0) + (x, y)


def half(o):
    """full outline from its left half, listed from the front to the rear"""
    o = np.asarray(o, float)
    m = o[::-1] * (1, -1)
    return np.concatenate([o, m[np.abs(m[:, 1]) > 1e-6]]) if abs(o[-1, 1]) > 1e-6 else np.concatenate([o, m[1:][np.abs(m[1:, 1]) > 1e-6]])


# ================================================================ solid shapes
def slab(o, t=1.0, b=.3, holes=(), mat="armour", keep=3.0, back=True, seg=2, M=None, under=None):
    """flat plate standing on z = 0 with its outer face at z = t, outline o in x, y, rounded upper edges b, holes = outlines; under = how far every edge slants inwards towards the back (mitre)"""
    o = clean(ccw(o))
    loops = [o] + [clean(ccw(h))[::-1] for h in holes]
    b = min(b, t * .95)
    size = 2 * abs(area2(o)) / np.linalg.norm(o - np.roll(o, 1, 0), axis=1).sum()       # about the width
    keep = min(keep, .3 * size)
    steps = [(0, 0), (0, t - b)] + ([(b * .3, t - b * .3)] if b and seg > 1 else []) + ([(b, t)] if b else [])
    if keep > .6:                                               # a second line inside keeps wear and shading at the edge
        steps.append((b + keep, t))
    V, F, uv, sm, last, n0 = [], [], [], [], [], 0
    for l in loops:
        m = len(l)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(l, -1, 0) - l, axis=1))])
        ed = 0
        for k, (d, z) in enumerate(steps):
            V.append(np.c_[inset(l, d) if d else inset_edges(l, under) if under is not None and not k and l is loops[0] and len(under) == m else l, np.full(m, z)])
            if k:
                i = np.arange(m)
                j = (i + 1) % m
                a, c = n0 + (k - 1) * m, n0 + k * m
                F.append(np.stack([a + i, a + j, c + j, c + i], 1))
                dz = np.hypot(steps[k][0] - steps[k - 1][0], z - steps[k - 1][1])
                uv.append(np.stack([np.stack([s[i], 0 * i + ed], 1), np.stack([s[i + 1], 0 * i + ed], 1), np.stack([s[i + 1], 0 * i + ed + dz], 1), np.stack([s[i], 0 * i + ed + dz], 1)], 1).reshape(-1, 2))
                ed += dz
                sm.append(np.full(m, 1 < k < (len(steps) - (1 if steps[-1][0] > b else 0)) and b > 0))
        last.append((n0, n0 + (len(steps) - 1) * m, m))
        n0 += len(steps) * m
    V = np.concatenate(V)
    p = Part(V, np.concatenate(F), uv=np.concatenate(uv), mat=mat, smooth=np.concatenate(sm))
    caps = [(1, True)] + ([(0, False)] if back else [])
    for k, top in caps:
        ix = np.concatenate([np.arange(q[2]) + q[k] for q in last])
        if len(loops) == 1:
            f = [ix.tolist() if top else ix[::-1].tolist()]
        else:
            _, tri = tessellate(V[last[0][k]:last[0][k] + last[0][2], :2], [V[q[k]:q[k] + q[2], :2] for q in last[1:]])
            f = []
            for a in tri:
                a = [int(ix[i]) for i in a]
                q = V[a]
                s = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
                f.append(a if (s > 0) == top else a[::-1])
        c = Part(V, f, mat=mat, smooth=False)
        c.uv = V[c.lv][:, :2]
        p = Part(p.v, lv=np.concatenate([p.lv, c.lv]), fs=np.concatenate([p.fs, c.fs[1:] + len(p.lv)]), uv=np.concatenate([p.uv, c.uv]), mats=[mat], smooth=np.concatenate([p.sm, c.sm]))
    return p if M is None else p.xf(M)


def block(l, w, h, b=.4, taper=(1, 1), mat="armour", r=0.0, back=False, shift=0.0, keep=3.0):
    """chamfered block standing on z = 0: length x, width y, height z; taper = size of the top against the foot, r = round upright corners, shift = top moved along x"""
    p = slab(rect(l, w, r, 3) if r else rect(l, w), h, b, mat=mat, back=back, keep=0 if mat in ("link", "rubber", "dark") else keep, seg=1 if b < .8 else 2)
    if tuple(taper) != (1, 1) or shift:
        z = p.v[:, 2] / h
        p.v[:, 0] = p.v[:, 0] * (1 + (taper[0] - 1) * z) + shift * z
        p.v[:, 1] *= 1 + (taper[1] - 1) * z
    return p


def prism(o, y0, y1, b=.5, mat="armour", keep=3.0):
    """side view outline (x, z) drawn out from y0 to y1, both edges rounded"""
    a = slab(o, abs(y1 - y0) / 2, b, mat=mat, back=False, keep=keep)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), (0, (y0 + y1) / 2, 0)
    a = a.xf(m)                                                 # outer face towards -y
    return a + a.xf(np.array([[1, 0, 0, 0], [0, -1, 0, y0 + y1], [0, 0, 1, 0], [0, 0, 0, 1]], float))


def fillet(P, r, n=5):
    """line of points in space with its corners rounded by radius r"""
    P = np.asarray(P, float)
    out = [P[0]]
    for a, p, b in zip(P[:-2], P[1:-1], P[2:]):
        u, v = a - p, b - p
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        h = math.acos(np.clip(u @ v, -1, 1)) / 2
        if h > 1.55 or r <= 0:
            out.append(p)
            continue
        t = min(r / math.tan(max(h, .05)), .49 * lu, .49 * lv)
        for k in np.linspace(0, 1, n):                          # quadratic curve: close to an arc and never overshoots
            out.append((p + u * t) * (1 - k) ** 2 + 2 * k * (1 - k) * p + (p + v * t) * k * k)
    return np.array(out + [P[-1]])


def pipe(P, r=1.0, bend=0.0, seg=8, mat="armour", n=5, caps=True, closed=False):
    """rod or pipe through points with round bends"""
    return tube(fillet(P, bend, n) if bend else np.asarray(P, float), r, seg, mat, caps=caps, closed=closed)


def cast(levels, n=4, rows=0, top=0.0, bottom=0.0, crown=0.0, mat="cast", cap=True, floor=False, sharp=False, bend=None):
    """body from outlines lying over each other: levels = [(z, outline, corner radius or one per corner), ...] from the bottom up; every outline has the same number of corners
    (use half() for symmetric ones). Between the levels the wall runs in a smooth curve (sharp = straight). top, bottom: radius of the upper and lower edge; crown: height of the domed roof;
    bend(x, y, z) -> new z for roofs that slope"""
    Z = np.array([float(l[0]) for l in levels])
    R = np.array([rounded(ccw(l[1]), l[2] if len(l) > 2 else 0, n) for l in levels])
    z = np.linspace(Z[0], Z[-1], rows) if rows and not sharp and len(R) > 2 else Z
    if len(z) != len(Z) or rows and len(R) > 2 and not sharp:
        R = spline_table(np.c_[Z, R.reshape(len(R), -1)], rows)[:, 1:].reshape(rows, -1, 2)

    def wall(h):
        k = min(max(int(np.searchsorted(z, h)) - 1, 0), len(z) - 2)
        t = (h - z[k]) / (z[k + 1] - z[k])
        return np.c_[R[k] * (1 - t) + R[k + 1] * t, np.full(R.shape[1], h)]

    def lip(r, s):                                              # rounded upper (s = 1) or lower (-1) edge
        o = []
        for t in np.radians((0, 18, 36, 54, 72, 90)):
            q = wall((Z[-1] if s > 0 else Z[0]) - s * r * (1 - math.sin(t)))
            c = clean(q[:, :2])
            o.append(np.c_[inset(c, r * (1 - math.cos(t)))[np.linalg.norm(q[:, None, :2] - c[None], axis=2).argmin(1)], q[:, 2]])
        return o
    S = [np.c_[q, np.full(len(q), h)] for q, h in zip(R, z) if Z[0] + bottom + 1e-6 < h < Z[-1] - top - 1e-6 or (h == Z[0] and not bottom) or (h == Z[-1] and not top)]
    S = (lip(bottom, -1)[::-1] if bottom else []) + (S if not sharp else [q for i, q in enumerate(S) for _ in range(1 if i in (0, len(S) - 1) else 2)]) + (lip(top, 1) if top else [])
    e = S[-1]
    if cap and crown:
        c = e.mean(0)
        for k in (.93, .8, .6, .35, .12):
            q = c + (e - c) * k
            q[:, 2] = e[0, 2] + crown * (1 - k * k)
            S.append(q)
    p = grid(np.array(S), wrap=True, mat=mat)
    for k, yes, up in ((-1, cap, True), (0, floor, False)):
        if yes:
            q = clean(S[k][:, :2])
            q = q if (area2(q) > 0) == up else q[::-1]
            c = Part(np.c_[q, np.full(len(q), S[k][0, 2])], [tuple(range(len(q)))], mat=mat, smooth=bool(crown) and up)
            c.uv = c.v[c.lv][:, :2]
            p = p + c
    if bend:
        p.v[:, 2] = bend(p.v[:, 0], p.v[:, 1], p.v[:, 2])
    return p


def turned(profile, seg=32, mat="armour", axis="z", crisp=30):
    """turned part from [(radius, height), ...] from the bottom to the top; corners sharper than 'crisp' degrees stay crisp, flat ends become one face"""
    pr = np.array([q for i, q in enumerate(profile) if not i or np.hypot(q[0] - profile[i - 1][0], q[1] - profile[i - 1][1]) > 1e-6], float)
    a = np.arange(seg) * 2 * np.pi / seg
    cs = np.stack([np.cos(a), np.sin(a)], 1)
    V, F, sm, uv, n, run = [], [], [], [], 0, None
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pr, axis=0).T))])
    R = max(pr[:, 0].max(), 1e-6)

    def ring_(k):
        nonlocal n
        V.append(np.c_[cs * pr[k, 0], np.full(seg, pr[k, 1])] if pr[k, 0] > 1e-6 else [(0, 0, pr[k, 1])])
        n += len(V[-1])
        return n - len(V[-1])
    i, j = np.arange(seg), (np.arange(seg) + 1) % seg
    for k in range(len(pr) - 1):
        (r0, z0), (r1, z1) = pr[k], pr[k + 1]
        if k:
            u, v = pr[k] - pr[k - 1], pr[k + 1] - pr[k]
            if abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))) > crisp:
                run = None
        if (r0 < 1e-6 or r1 < 1e-6) and abs(z1 - z0) < 1e-6:    # flat end
            q = ring_(k + 1 if r0 < 1e-6 else k)
            f = np.arange(seg) + q
            F.append((f[::-1] if r0 < 1e-6 else f).tolist())
            sm.append(False)
            uv.append(cs[::-1] * max(r0, r1) if r0 < 1e-6 else cs * max(r0, r1))
            run = None
            continue
        p = ring_(k) if run is None else run
        q = run = ring_(k + 1)
        ua, ub = a * R, np.append(a[1:], 2 * np.pi) * R
        for x, y in zip(i, j):
            c = [p + x, p + y, q + y, q + x] if r0 > 1e-6 and r1 > 1e-6 else [p, q + y, q + x] if r1 > 1e-6 else [p + x, p + y, q]
            F.append(c)
            sm.append(True)
            uv.append([(ua[x], arc[k]), (ub[x], arc[k]), (ub[x], arc[k + 1]), (ua[x], arc[k + 1])] if len(c) == 4 else [(ua[x], arc[k]), (ub[x], arc[k + 1]), (ua[x], arc[k + 1])] if r0 < 1e-6 else [(ua[x], arc[k]), (ub[x], arc[k]), (ua[x], arc[k + 1])])
    p = Part(np.concatenate(V), F, uv=np.concatenate(uv), mat=mat, smooth=np.array(sm))
    return p if axis == "z" else p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)) if axis == "x" else p.xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))


# ---------------------------------------------------------------- seams, bolts, small standard pieces
def weld(P, r=.8, step=7.0, mat="weld", seed=0):
    """welding bead along points"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    Q = spaced(P, step) if len(P) == 2 or L / len(P) > step * 1.5 else P
    rng = np.random.default_rng(seed + int(L * 10))
    k = r * rng.uniform(.8, 1.15, len(Q))
    k[0], k[-1] = k[0] * .6, k[-1] * .6
    return tube(Q, k, 5, mat)


def calm(p, k=.6):
    """less chipped paint on a small part (0 = as usual, 1 = none)"""
    p.at["calm"] = np.full(len(p.v), float(k))
    return p


def bolt(r=1.2, kind="rivet", mat="armour"):
    """rivet (dome), flat (low dome), hex, nut (hex with thread), cone, flush (countersunk, a disc in the plate)"""
    if kind in ("rivet", "flat"):
        h, n = .74 if kind == "rivet" else .35, 7 if r > 1.3 else 6
        return calm(turned([(r, 0), (r * .74, r * h * .72), (0, r * h)] if r > 1 else [(r, 0), (r * .6, r * h * .85), (0, r * h)], n, mat, crisp=80))
    if kind == "cone":
        return calm(turned([(r, 0), (r * .62, r * .7), (0, r * .7)], 6, mat))
    if kind == "flush":
        return calm(turned([(r, .1 * r), (r * .8, .02), (0, .02)], 9, mat))
    h = turned([(r, 0), (r, r * .62), (0, r * .62)], 6, mat).flat()
    return calm(h + turned([(r * .45, r * .6), (r * .45, r * 1.2), (0, r * 1.2)], 5, mat) if kind == "nut" else h)


def bolts(places, r=1.2, kind="rivet", mat="armour", n=(0, 0, 1)):
    """bolts at 4x4 places, or at points (n,3) with one normal"""
    M = np.asarray(places, float)
    if M.ndim == 2:
        M = np.array([seat(p, n) for p in M]) if len(M) else np.zeros((0, 4, 4))
    return stamp(bolt(r, kind, mat), M)


def around(r, n, z=0.0, a0=0.0, arc=360):
    """n places on a circle round z (x of the place points outwards)"""
    out = []
    for a in np.arange(n) * arc / (n if arc >= 360 else max(1, n - 1)) + a0:
        m = np.eye(4)
        m[:3, :3] = rot("z", a)
        m[:3, 3] = m[:3, 0] * r + (0, 0, z)
        out.append(m)
    return np.array(out)


def handle(w=14, h=5, r=.8, mat="armour", foot=True):
    """grab handle: a rod in the shape of a U across y"""
    p = pipe([(0, -w / 2, 0), (0, -w / 2, h), (0, w / 2, h), (0, w / 2, 0)], r, min(h, w) * .45, 5, mat, 4, caps=False)
    return p + stamp(turned([(r * 1.9, 0), (r * 1.1, r * .8)], 6, mat), [(0, -w / 2, 0), (0, w / 2, 0)]) if foot else p


def hinge(w=10, r=1.1, leaf=6, n=3, mat="armour"):
    """hinge lying on z = 0, pin along y, leaves to both sides along x"""
    o = [turned([(0, 0), (r, 0), (r, w / n * .92), (0, w / n * .92)], 7, mat, "y").move(0, -w / 2 + i * w / n, r * .9) for i in range(n)]
    for s in (1, -1):
        o.append(slab(np.array([(0, -w / 2), (leaf * .8, -w * .42), (leaf, -w * .25), (leaf, w * .25), (leaf * .8, w * .42), (0, w / 2)]) * (s, 1), .7, .2, mat=mat, keep=0, back=False, seg=1))
        o.append(stamp(turned([(.75, 0), (0, .4)], 5, mat), [(s * leaf * .62, w * .2, .7), (s * leaf * .62, -w * .2, .7)]))
    return join(o)


def eye(r=3.0, t=1.1, mat="armour"):
    """lifting ring welded on: stands up in the x-z plane"""
    a = np.linspace(-.35, math.pi + .35, 11)
    return tube(np.stack([np.cos(a) * r, 0 * a, np.sin(a) * r + r * .4], 1), t, 7, mat)


def ushackle(r=4.0, t=1.5, mat="steelworn"):
    """shackle: opening upwards at the pin (origin), hanging along -z, pin along y"""
    a = np.linspace(0, math.pi, 9)
    q = np.concatenate([[(0, r * .75, 0)], np.stack([0 * a, np.cos(a) * r, -r * .9 - np.sin(a) * r * 1.1], 1), [(0, -r * .75, 0)]])
    p = tube(q, t * .8, 8, mat) + tube([(0, -r * 1.25, 0), (0, r * 1.25, 0)], t * .75, 8, mat)
    return p + stamp(turned([(0, -t * 1.2), (t * 1.4, -t * .6), (t * 1.4, t * .6), (0, t * 1.2)], 8, mat, "y"), [(0, r * .78, 0), (0, -r * .78, 0)]) + turned([(0, 0), (t, 0), (t, t), (0, t)], 6, mat, "y").move(0, r * 1.2, 0)


def tow_hook(l=12, h=11, w=4, mat="armour"):
    """hook on a foot plate; lies on z = 0, opens towards +x"""
    o = np.array([(-.5, 0), (.5, 0), (.42, .22), (.12, .30), (.05, .52), (.18, .74), (.38, .70), (.42, .52), (.58, .56), (.56, .84), (.30, 1.0), (-.02, .98), (-.24, .78), (-.30, .4), (-.45, .18)])
    return prism(rounded(o * (l, h), 1.0, 1), -w / 2, w / 2, .7, mat, 0) + block(l * 1.25, w * 2.2, 1.2, .3, mat=mat)


def spring(r=5, h=20, wire=1.2, turns=6, mat="steelworn", seg=7):
    a = np.linspace(0, turns * 2 * np.pi, int(turns * 12) + 1)
    return tube(np.stack([np.cos(a) * r, np.sin(a) * r, np.linspace(wire, h - wire, len(a))], 1), wire, seg, mat)


def leaf_spring(l=60, w=6, leaves=7, t=.9, bow=8, mat="steelworn"):
    """pack of leaves along x, ends bent up by bow (negative: down), clamp in the middle"""
    out = []
    for i in range(leaves):
        L = l * (1 - .82 * i / leaves)
        x = np.linspace(-L / 2, L / 2, 9)
        z = bow * (2 * x / l) ** 2 - i * t * 1.04
        out.append(sweep(np.stack([x, 0 * x, z], 1), [(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (-w / 2, t / 2)], mat, up=(0, 0, 1), smooth=False))
    h = leaves * t
    out.append(block(w * 1.1, w * 1.25, h + 2 * t, .4, mat="armour").move(0, 0, -h - t * .4))
    return join(out)


# ================================================================ materials
def cam(n, c, camo, style, size, soft, line, seed, angle):
    """camouflage colours over the base colour c"""
    col = n.mix(0.0, c, c)
    k = U / size
    for i, x in enumerate(camo.split(",") if isinstance(camo, str) else camo):
        x, amount = (x if isinstance(x, (tuple, list)) else (x, .5))
        v = n.rest(1, seed + 1.7 * (i + 1))
        if style == "band":                                     # slanting stripes with wavy edges
            t = math.radians(angle)
            q = n.put("ShaderNodeMapping", Vector=v, Rotation=(0, t, .35 * (-1) ** i), Scale=(k, k * .25, k))
            m = n.math("ADD", n.math("MULTIPLY", n.wave(.5, q, "X", 2.2, detail=1.5), .5), .25)
        elif style == "patch":                                  # large cells with straight edges
            m = n.put("ShaderNodeSeparateColor", None, 0, Color=n.put("ShaderNodeTexVoronoi", {"feature": "F1"}, 1, Vector=v, Scale=k * .8, Randomness=1.0))
        else:
            m = n.noise(k, 1.2, .35, vec=v, dist=.35)
        cut = 1 - amount if style != "blotch" else .53 + (.5 - amount) * .36
        s = soft * k / U * (.3 if style == "blotch" else 1.2)
        if line:
            w = line[1] * k / U * .35
            col = n.mix(n.ramp(m, cut - w - s, cut - w + s), col, rgb(line[0]))
        col = n.mix(n.ramp(m, cut - s, cut + s), col, rgb(x))
    return col


def coat(name, color="#4b4f30", camo=(), style="blotch", size=90, soft=1.5, line=None, angle=35, cast=0.0, weld=0.0, dust=.35, mud=.45, mudline=70, wear=.35, rust=.3, fade=.35, rough=.70, seed=0,
         art=None, dust_color="#a3906f", mud_color="#54412c", oil=0.0, gloss=0.0):
    """paint on armour: color, camo = more colours ("#aaa,#bbb" or [(colour, amount 0-1)]) in style blotch, band or patch with size and soft edge in cm and line = (colour, width);
    cast = rough cast surface, weld = beads; dust, mud (up to mudline cm above the ground), wear (chips), rust, fade (sun) 0-1; art = picture instead of the colour (for marks)."""
    def make(nm):
        n = mat.Net(nm)
        N = lambda cm_, d=4, r=.6, k=0, **kw: n.noise(U / cm_, d, r, seed=seed + k, **kw)
        c = rgb(color)
        geo = n.t.nodes.new("ShaderNodeNewGeometry")
        up = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=geo.outputs["Normal"])
        z = n.math("MULTIPLY", n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest")), U)
        ao = n.put("ShaderNodeAmbientOcclusion", {"samples": 5, "only_local": True}, 1, Distance=9 / U)
        crev = n.ramp(ao, .78, .25)
        e = n.attr("edge", "Fac")
        blot, mott, fine = N(120, 4, .6), N(17, 5, .65, 1), N(3.2, 4, .7, 2)
        alpha = None
        if art:
            t = n.t.nodes.new("ShaderNodeTexImage")
            t.image, t.extension = bpy.data.images.load(art, check_existing=True), "CLIP"
            wob = n.put("ShaderNodeVectorMath", {"operation": "MULTIPLY_ADD"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.attr("rest"), Scale=U / 4, Detail=3.0), i1=(.012, .012, 0), i2=n.uv(1.0))
            n.t.links.new(wob, t.inputs[0])
            col, alpha = t.outputs[0], t.outputs[1]
        else:
            col = cam(n, c, camo, style, size, soft, line, seed, angle) if camo else n.mix(0.0, c, c)
        v = n.math("MULTIPLY", n.ramp(blot, .3, .7, .80, 1.13), n.ramp(mott, .3, .72, .90, 1.07))
        v = n.math("MULTIPLY", v, n.math("ADD", n.math("MULTIPLY", geo.outputs["Random Per Island"], .10), .95))
        col = n.mix(1.0, col, v, "MULTIPLY")
        if fade:
            col = n.mix(n.math("MULTIPLY", n.ramp(up, .1, .95), fade * .55), col, n.mix(.55, col, (.42, .38, .30)))
        side = n.ramp(n.math("ABSOLUTE", up), .85, .5)
        st = n.noise(1.0, 4, .6, vec=n.rest((U / 5, U / 5, U / 120), seed + 5))
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(st, .53, .74), side), .30 * (dust + .3)), col, rgb(dust_color))
        s2 = n.noise(1.0, 4, .6, vec=n.rest((U / 4, U / 4, U / 90), seed + 9))
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(s2, .55, .72), side), .38), col, rgb("#2a2118"))
        ch = None
        if wear:
            nz = n.noise(U / 5.5, 8, .78, seed=seed + 4)
            f = n.math("ADD", n.math("MULTIPLY", n.ramp(e, .12, .70), .55 * wear + .08), nz)
            ch = n.ramp(f, .80, .835)
            tone = n.mix(n.ramp(fine, .42, .62), rgb("#2c211a"), rgb("#5d5750"))
            col = n.mix(n.math("MULTIPLY", ch, .92), col, tone)
        if rust:
            r = n.math("MULTIPLY", n.ramp(N(11, 7, .72, 7), .54, .76), n.math("ADD", n.math("MULTIPLY", crev, .85), .12))
            col = n.mix(n.math("MULTIPLY", r, rust * 1.5, clamp=True), col, n.mix(n.ramp(fine, .3, .7), rgb("#4a2a18"), rgb("#7e4c2a")))
        col = n.mix(n.math("MULTIPLY", crev, .55), col, n.mix(.75, col, (.012, .010, .008)))
        if oil:
            o = n.math("MULTIPLY", n.ramp(N(45, 5, .65, 13), .56, .68), oil)
            col = n.mix(o, col, (.012, .010, .008))
        d = None
        if dust:
            d = n.math("ADD", n.math("MULTIPLY", n.ramp(up, .2, .98), .62), n.math("MULTIPLY", n.ramp(z, mudline * 2.4, 10), .55))
            d = n.math("MULTIPLY", n.math("ADD", d, n.math("MULTIPLY", crev, .35)), n.ramp(N(38, 6, .68, 3), .28, .74, .25, 1))
            d = n.math("MULTIPLY", d, dust * 1.15, clamp=True)
            col = n.mix(d, col, n.mix(n.ramp(fine, .3, .7), shade(rgb(dust_color), .86), shade(rgb(dust_color), 1.1)))
        m = None
        if mud:
            g = n.math("ADD", n.noise(U / 13, 9, .74, seed=seed + 6), n.ramp(z, mudline * 1.75, -.15 * mudline, -.42, .40 + .22 * mud, smooth=False))
            m = n.math("MULTIPLY", n.ramp(g, .52, .60), min(1, .45 + mud))
            w = rgb(mud_color)
            col = n.mix(m, col, n.mix(n.ramp(N(9, 6, .7, 8), .32, .68), shade(w, .62), shade(toward(w, rgb(dust_color), .35), 1.12)))
        h = n.math("MULTIPLY", fine, .20)
        if cast:
            h = n.math("ADD", h, n.math("MULTIPLY", n.math("ADD", n.noise(U / 1.5, 3, .6, seed=seed), n.math("MULTIPLY", N(9, 3, .5, 3), 1.6)), cast))
        else:
            h = n.math("ADD", h, n.math("MULTIPLY", N(28, 2, .5, 3), .55))
        nm = n.bump(h, .30, .045)
        if weld:
            u = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0))
            wv = n.put("ShaderNodeTexWave", {"wave_profile": "SAW"}, 1, Vector=n.put("ShaderNodeCombineXYZ", X=u), Scale=U / 1.25 / 6.283 * 2, Distortion=1.1, Detail=1.0, Detail_Scale=1.5)
            nm = n.bump(wv, .75 * weld, .035, nm)
        if ch is not None:
            nm = n.bump(ch, .35, -.012, nm)
        if m is not None:
            nm = n.bump(n.math("MULTIPLY", m, n.math("ADD", n.noise(U / 2.6, 6, .75, seed=seed), .6)), .75, .05, nm)
        ro = n.math("ADD", rough - .10, n.math("MULTIPLY", mott, .2))
        if ch is not None:
            ro = n.mix(ch, ro, .42)
        if oil:
            ro = n.mix(o, ro, .22)
        if d is not None:
            ro = n.mix(d, ro, .93)
        if m is not None:
            ro = n.mix(m, ro, n.ramp(N(30, 3, .5, 12), .4, .6, .62, .95))
        met = n.math("MULTIPLY", ch, .45) if ch is not None else 0.0
        kw = {}
        if alpha is not None:
            a = n.math("MULTIPLY", alpha, n.ramp(n.noise(U / 7, 8, .75, seed=seed + 21), .26, .36, .25, 1))
            kw["Alpha"] = a if ch is None else n.math("MULTIPLY", a, n.math("SUBTRACT", 1, ch))
        if gloss:
            kw.update(Coat_Weight=gloss, Coat_Roughness=.18)
        return n.finish(col, ro, met, nm, Specular_IOR_Level=.42, **kw)
    mat.define(name, make)
    return name


def track_steel(name, dust=.4, mud=.5, rust=.35, bright=.5, seed=0, dust_color="#a3906f", mud_color="#54412c"):
    """links, sprocket teeth, bare worn steel: polished on the edges, earth in the hollows"""
    def make(nm):
        n = mat.Net(nm)
        ao = n.put("ShaderNodeAmbientOcclusion", {"samples": 5, "only_local": True}, 1, Distance=5 / U)
        crev = n.ramp(ao, .85, .35)
        a, b = n.noise(U / 14, 6, .7, seed=seed), n.noise(U / 2.2, 5, .75, seed=seed + 1)
        col = n.mix(n.ramp(a, .3, .7), rgb("#2b2825"), rgb("#4e4a45"))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(U / 6, 6, .7, seed=seed + 2), .48, .74), rust), col, rgb("#5f412c"))
        e = n.math("MULTIPLY", n.ramp(n.math("ADD", n.attr("edge", "Fac"), n.math("MULTIPLY", b, .5)), .45, .95), bright, clamp=True)
        col = n.mix(e, col, rgb("#a39c92"))
        g = n.ramp(n.math("ADD", n.math("MULTIPLY", crev, .75), n.noise(U / 9, 8, .72, seed=seed + 3)), .92 - .5 * mud, 1.08 - .35 * mud)
        col = n.mix(n.math("MULTIPLY", g, .55 + .45 * mud), col, n.mix(n.ramp(b, .3, .7), shade(rgb(mud_color), .7), toward(rgb(mud_color), rgb(dust_color), .45)))
        d = n.math("MULTIPLY", n.ramp(a, .25, .7, .2, 1), dust * .5)
        col = n.mix(d, col, rgb(dust_color))
        nm = n.bump(n.math("ADD", n.math("MULTIPLY", b, .35), n.math("MULTIPLY", g, .8)), .5, .04)
        ro = n.mix(g, n.mix(e, .66, .30), .93)
        return n.finish(col, ro, n.math("MULTIPLY", n.math("SUBTRACT", 1, g), n.mix(e, .55, .95)), nm, Specular_IOR_Level=.45)
    mat.define(name, make)
    return name


def rubber(name, dust=.4, mud=.45, seed=0, color="#232120", dust_color="#a3906f", mud_color="#54412c"):
    def make(nm):
        n = mat.Net(nm)
        ao = n.put("ShaderNodeAmbientOcclusion", {"samples": 5, "only_local": True}, 1, Distance=4 / U)
        a, b = n.noise(U / 12, 7, .7, seed=seed), n.noise(U / 2, 5, .75, seed=seed + 1)
        c = rgb(color)
        col = n.mix(n.ramp(a, .3, .7), shade(c, .8), shade(c, 1.5))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.math("ADD", n.attr("edge", "Fac"), b), .7, 1.1), .35), col, rgb("#5a544c"))
        d = n.math("MULTIPLY", n.ramp(a, .25, .75, .25, 1), dust * .85)
        col = n.mix(d, col, shade(rgb(dust_color), .8))
        g = n.math("MULTIPLY", n.ramp(n.math("ADD", n.math("MULTIPLY", n.ramp(ao, .9, .4), .55), n.noise(U / 10, 8, .72, seed=seed + 3)), .95 - .5 * mud, 1.1 - .4 * mud), .5 + .5 * mud)
        col = n.mix(g, col, n.mix(n.ramp(b, .3, .7), shade(rgb(mud_color), .75), toward(rgb(mud_color), rgb(dust_color), .5)))
        return n.finish(col, n.mix(g, .78, .95), 0, n.bump(n.math("ADD", n.math("MULTIPLY", b, .4), n.math("MULTIPLY", g, .7)), .45, .035), Specular_IOR_Level=.35)
    mat.define(name, make)
    return name


SOIL = dict(dust_color="#a3906f", mud_color="#54412c")
KIT = {                                                         # names the parts use; Tank gives every vehicle its own set
    "armour": lambda nm, k: coat(nm, **k), "cast": lambda nm, k: coat(nm, **{**k, "cast": k.get("cast", 0) or .8}), "weld": lambda nm, k: coat(nm, **{**k, "weld": 1.0, "cast": .5, "wear": k.get("wear", .35) * .2}),
    "link": lambda nm, k: track_steel(nm, **soil(k)), "steelworn": lambda nm, k: track_steel(nm, bright=.45, **{**soil(k), "mud": k.get("mud", .45) * .4}), "spare": lambda nm, k: track_steel(nm, bright=.18, rust=.6, **{**soil(k), "mud": .12}), "rubber": lambda nm, k: rubber(nm, **soil(k))}


def soil(k):
    return {a: k[a] for a in ("dust", "mud", "dust_color", "mud_color", "seed") if a in k}


for _n, _f in KIT.items():
    _f(_n, {})
for _n, _t in {"inside": "paint #cfc9b4 wear=.4 dirt=.7 rough=.55", "dark": "plain #0b0a09 rough=.9", "gunmetal": "park wear=.55 dirt=.3", "tool": "iron #3a3836 wear=.4 rough=.6 dirt=.5", "ash": "ash #83705a wear=.3 dirt=.6", "tarp": "canvas #6a6046 dirt=.45 wear=.35",
               "strap": "canvas #7a6c4c dirt=.4", "hide": "leather #3d2b1e wear=.2 dirt=.45", "pad": "leather #241f1b wear=.5 dirt=.4", "optic": "plain #101a1c rough=.06 coat=1", "lens": "plain #d8dcd4 rough=.08 coat=1 metal=.3", "exhaust": "rust #3a2a21 bare=.45", "redlens": "plain #6a0d0a rough=.12 coat=1",
               "copper": "copper wear=.4", "shell": "brass wear=.3", "cablesteel": "iron #35322e wear=.12 rough=.62 dirt=.4"}.items():
    mat.define(_n, _t)


def units(p, k=1 / U, o=(0, 0, 0)):
    """centimetres -> game units (k units per cm, moved by o); patterns keep their real size"""
    q = p.copy()
    q.at["rest"] = q.at.get("rest", p.v) / U
    q.at["edge"] = np.minimum(curvature(p.scale(.019))[0], .9) * (1 - q.at.pop("calm", 0.0))     # chips reach 2-3 cm from every rim
    real = np.array([not m.startswith(("mark", "picture")) for m in p.mats])[p.mi]
    q.uv = np.where(np.repeat(real, np.diff(p.fs))[:, None], p.uv / U, p.uv)
    q.v = p.v * k + np.asarray(o, float)
    return q


# ================================================================ armour of flat plates
class Plates:
    """Welded or riveted armour. pts: name -> (x, y, z), y >= 0 is the left side; '-a' in a face means point a on the right side.
    faces: name -> 'a b c d', the corners in order round the plate. A face without '-' is built on both sides, the right one is called '-name' (not if listed in only).
    t = thickness (thick: name -> other thickness), b = rounded edge, weld = bead radius along all common edges except noweld ('a b', ...) (0 = none),
    cut = {name: [(dict(y=.., z=..), outline), ...]} openings. H.at() gives places on a plate, H.put() sets fittings on it, H.rivets() lines of bolts. H.part = everything."""

    def __init__(self, pts, faces, t=4.0, b=.6, mat="armour", weld=.9, cut=None, thick=None, only=(), noweld=(), keep=3.0, inside=None, wm="weld"):
        self.P = {k: np.asarray(v, float) for k, v in pts.items()}
        self.f, self.mat, self.extra = {}, mat, []
        todo = {}
        for n, f in faces.items():
            f = [self.name(s) for s in (f.split() if isinstance(f, str) else f)]
            todo[n] = f
            if n not in only and not any(s[0] == "-" for s in f) and any(self.P[s][1] > 1e-6 for s in f):
                todo["-" + n] = [self.name("-" + s) for s in f]
        mid = np.mean([self.p(s) for f in todo.values() for s in f], 0) if inside is None else np.asarray(inside, float)
        for n, f in todo.items():
            Q = np.array([self.p(s) for s in f])
            nr = np.cross(Q - np.roll(Q, 1, 0), np.roll(Q, -1, 0) - Q).sum(0)
            nr /= np.linalg.norm(nr)
            if nr @ (Q.mean(0) - mid) < 0:
                Q, f, nr = Q[::-1], f[::-1], -nr
            M = seat(Q.mean(0), nr)
            L = (Q - M[:3, 3]) @ M[:3, :3]
            self.f[n] = dict(M=M, o=L[:, :2], z=L[:, 2], Q=Q, names=f, n=nr)
        out, nb = [], self.edges()
        cut = cut or {}
        for n, f in self.f.items():
            holes = []
            for kw, o in cut.get(n, []) + ([] if n[0] != "-" else [({**k, "y": -k["y"]} if "y" in k else k, np.asarray(o) * (1, -1)) for k, o in cut.get(n[1:], []) if n[1:] not in only]):
                m = np.linalg.inv(f["M"]) @ self.at(n, **kw)
                o = np.asarray(o, float)
                holes.append(o @ m[:2, :2].T + m[:2, 3])
            th = (thick or {}).get(n.lstrip("-"), t)
            mi = []                                             # plates meet in a mitre, so no edge lies in the face of its neighbour
            for a, c in zip(f["names"], f["names"][1:] + f["names"][:1]):
                q = [self.f[x] for x in nb[tuple(sorted((a, c)))] if x != n]
                k = np.clip(f["n"] @ q[0]["n"], -1, 1) if q else 1
                mi.append(min(2.5, math.sqrt((1 - k) / max(1 + k, .05))) * th if q and (q[0]["M"][:3, 3] - f["M"][:3, 3]) @ f["n"] < 0 else 0.0)
            s = slab(f["o"], th, b, holes, mat, keep, under=np.array(mi)).move(0, 0, -th)
            if len(f["z"]) == 4 and np.abs(f["z"]).max() > .02:  # slightly twisted plate
                A = np.c_[np.ones(4), f["o"], f["o"].prod(1)]
                k = np.linalg.lstsq(A, f["z"], rcond=None)[0]
                s.v[:, 2] += np.c_[np.ones(len(s.v)), s.v[:, :2], s.v[:, 0] * s.v[:, 1]] @ k
            out.append(s.xf(f["M"]))
        if weld:
            skip = {frozenset(self.name(x) for x in s.split()) for s in noweld} | {frozenset(self.name("-" + x) for x in s.split()) for s in noweld}
            for (a, c), fs in self.edges().items():
                if len(fs) > 1 and frozenset((a, c)) not in skip:
                    m = sum(self.f[x]["n"] for x in fs[:2])
                    out.append(weld_line(self.p(a), self.p(c), m, weld, b, wm))
        self.shell = join(out)

    def name(self, s):
        s = s[2:] if s.startswith("--") else s
        return s[1:] if s[0] == "-" and abs(self.P[s[1:]][1]) < 1e-6 else s

    def p(self, s):
        return self.P[s[1:]] * (1, -1, 1) if s[0] == "-" else self.P[s]

    def edges(self):
        e = {}
        for n, f in self.f.items():
            for a, c in zip(f["names"], f["names"][1:] + f["names"][:1]):
                e.setdefault(tuple(sorted((a, c))), []).append(n)
        return e

    def at(self, name, x=None, y=None, z=None, turn=0.0, lift=0.0, up=(0, 0, 1)):
        """place on a plate from two coordinates (or none: its middle)"""
        f = self.f[name]
        n, o = f["n"], f["M"][:3, 3]
        p = np.array([np.nan if q is None else q for q in (x, y, z)], float)
        if np.isnan(p).sum() == 3:
            p = o.copy()
        elif np.isnan(p).any():
            i = np.nonzero(np.isnan(p))[0]
            if len(i) > 1:                                      # one given: stay in the middle for the most level of the others
                j = i[np.argmin(np.abs(n[i]))]
                p[j] = o[j]
                i = [k for k in i if k != j]
            i = i[0]
            k = [j for j in range(3) if j != i]
            p[i] = o[i] - (n[k] @ (p[k] - o[k])) / n[i]
        return seat(p, n, up, turn, lift)

    def put(self, name, part, both=False, **pos):
        """sets a part (modelled on the plane z = 0, x up the plate) on a plate; both = also mirrored on the other side"""
        q = part.xf(self.at(name, **pos))
        self.extra.append(q + q.mirror("y") if both else q)
        return q

    def line(self, name, edges=None, gap=12.0, inset_=4.0, ends=None):
        """places in lines along the edges of a plate (edges: numbers, or 'a b' corner names; default all)"""
        f = self.f[name]
        o = clean(f["o"])
        q = inset(o, inset_)
        out = []
        ends = inset_ * 0 if ends is None else ends
        for i in range(len(o)):
            if edges is not None and i not in edges and not any(isinstance(e, str) and {self.name(s) for s in e.split()} == {f["names"][i], f["names"][(i + 1) % len(o)]} for e in edges):
                continue
            P = spaced([q[i], q[(i + 1) % len(o)]], gap, ends)
            out += [f["M"] @ seat((a, b, 0)) for a, b in (P if edges is not None else P[:-1])]
        return np.array(out)

    def rivets(self, names, gap=12.0, inset_=4.0, r=1.1, kind="rivet", edges=None, ends=None, both=True, mat=None):
        for n in names.split():
            for m in ([n, "-" + n] if both and "-" + n in self.f else [n]):
                e = edges if m == n or edges is None else [" ".join("-" + s for s in x.split()) if isinstance(x, str) else x for x in edges]
                self.extra.append(bolts(self.line(m, e, gap, inset_, ends), r, kind, mat or self.mat))
        return self

    @property
    def part(self):
        return join([self.shell] + self.extra)


def weld_line(a, c, out, r, b, mat):
    out = out / max(np.linalg.norm(out), 1e-6)
    d = np.asarray(c, float) - a
    L = np.linalg.norm(d)
    e = d / max(L, 1e-6) * min(1.0, L * .1)
    return weld([a + e - out * b * .8, c - e - out * b * .8], r, 9.0, mat)


def stack(levels, names=None, roof=True, floor=False, **kw):
    """Plates from outlines lying over each other: levels = [(z, left half of the outline from the front to the rear [(x, y), ...]), ...] from the bottom up.
    Walls are called front, side1, side2 ..., rear (next storey: front2 ...), roof, floor; corners a0 b0 ... (letter = corner, number = level). names: own names for the walls of a storey"""
    pts = {"%s%d" % (chr(97 + i), k): (x, y, z) for k, (z, o) in enumerate(levels) for i, (x, y) in enumerate(o)}
    m = len(levels[0][1])
    L = [chr(97 + i) for i in range(m)]
    F = {}
    for k in range(len(levels) - 1):
        s = "" if k == 0 else str(k + 1)
        nm = names or ["front"] + ["side%d" % (i + 1) for i in range(m - 1)] + ["rear"]
        if levels[k][1][0][1] > 1e-6:
            F[nm[0] + s] = "a%d -a%d -a%d a%d" % (k, k, k + 1, k + 1)
        for i in range(m - 1):
            F[nm[i + 1] + s] = "%s%d %s%d %s%d %s%d" % (L[i], k, L[i + 1], k, L[i + 1], k + 1, L[i], k + 1)
        if levels[k][1][-1][1] > 1e-6:
            F[nm[-1] + s] = "%s%d -%s%d -%s%d %s%d" % (L[-1], k, L[-1], k, L[-1], k + 1, L[-1], k + 1)
    for on_, k, n in ((roof, len(levels) - 1, "roof"), (floor, 0, "floor")):
        if on_:
            a = ["%s%d" % (c, k) for c in L]
            F[n] = " ".join(a + ["-" + s for s in a[::-1] if abs(pts[s][1]) > 1e-6])
    return Plates(pts, F, **kw)


def sheet(P, y0, y1, t=1.2, b=.35, mat="armour", M=None):
    """bent sheet metal: the line P (x, z) seen from the side, thickness t (to the left of the line's direction), from y0 to y1: mudguards, straps, covers"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    e = np.diff(P, axis=0)
    e = np.stack([-e[:, 1], e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n[1:-1] = (e[:-1] + e[1:]) / np.maximum(1 + (e[:-1] * e[1:]).sum(1), .3)[:, None]
    n[0], n[-1] = e[0], e[-1]
    rows = []
    for q, y in ((P + n * t, y0 + b), (P + n * t, y1 - b), (P + n * (t - b), y1), (P + n * b, y1), (P, y1 - b), (P, y0 + b), (P + n * b, y0), (P + n * (t - b), y0)) if b else ((P + n * t, y0), (P + n * t, y1), (P, y1), (P, y0)):
        rows.append(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]])
    G = np.stack(rows, 1)                                       # along the line x round the section
    p = grid(G, wrap=True, mat=mat, caps=True)
    k = np.arange(len(p.sm))
    p.sm[:] = False
    if len(P) > 3:                                              # smooth along gentle bends
        p.sm[:] = np.abs(np.cross(e[:-1], e[1:])).max() < .55
    return p if M is None else p.xf(M)


# ================================================================ marks drawn by code
class Shape:
    """2D shape as a distance function; join with | , cut with - , overlap with & . Units are free: a mark is scaled when it is painted on"""

    def __init__(self, fn, box):
        self.fn, self.box = fn, box                             # box = (x0, y0, x1, y1)

    def __or__(self, o):
        a, b = self.box, o.box
        return Shape(lambda x, y: np.minimum(self.fn(x, y), o.fn(x, y)), (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))

    def __sub__(self, o):
        return Shape(lambda x, y: np.maximum(self.fn(x, y), -o.fn(x, y)), self.box)

    def __and__(self, o):
        a, b = self.box, o.box
        return Shape(lambda x, y: np.maximum(self.fn(x, y), o.fn(x, y)), (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))

    def move(self, dx=0.0, dy=0.0):
        a = self.box
        return Shape(lambda x, y: self.fn(x - dx, y - dy), (a[0] + dx, a[1] + dy, a[2] + dx, a[3] + dy))

    def scale(self, s):
        return Shape(lambda x, y: self.fn(x / s, y / s) * s, tuple(v * s for v in self.box))

    def turn(self, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        a = self.box
        q = [(x * c - y * s, x * s + y * c) for x in (a[0], a[2]) for y in (a[1], a[3])]
        return Shape(lambda x, y: self.fn(x * c + y * s, y * c - x * s), (min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)))

    def grow(self, d):
        a = self.box
        return Shape(lambda x, y: self.fn(x, y) - d, (a[0] - d, a[1] - d, a[2] + d, a[3] + d))


def disc(r=1.0, x=0.0, y=0.0):
    return Shape(lambda a, b: np.hypot(a - x, b - y) - r, (x - r, y - r, x + r, y + r))


def poly(P):
    """filled outline"""
    P = np.asarray(P, float)

    def fn(x, y):
        d, ins = np.full(x.shape, 1e9), np.zeros(x.shape, bool)
        for a, b in zip(P, np.roll(P, -1, 0)):
            e = b - a
            t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / max(e @ e, 1e-12), 0, 1)
            d = np.minimum(d, np.hypot(x - a[0] - e[0] * t, y - a[1] - e[1] * t))
            if a[1] != b[1]:
                ins ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
        return np.where(ins, -d, d)
    return Shape(fn, (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()))


def stroke(P, w=.2):
    """brush line through points"""
    P = np.asarray(P, float)

    def fn(x, y):
        d = np.full(x.shape, 1e9)
        for a, b in zip(P[:-1], P[1:]):
            e = b - a
            t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / max(e @ e, 1e-12), 0, 1)
            d = np.minimum(d, np.hypot(x - a[0] - e[0] * t, y - a[1] - e[1] * t))
        return d - w / 2
    h = w / 2
    return Shape(fn, (P[:, 0].min() - h, P[:, 1].min() - h, P[:, 0].max() + h, P[:, 1].max() + h))


def star(r=1.0, n=5, inner=.382, turn=0.0):
    a = np.radians(90 + turn) + np.arange(2 * n) * np.pi / n
    k = np.where(np.arange(2 * n) % 2, inner, 1.0) * r
    return poly(np.stack([np.cos(a) * k, np.sin(a) * k], 1))


def crescent(r=1.0, bite=.80, shift=.30, turn=0.0):
    """moon opening to the right"""
    return (disc(r) - disc(r * bite, r * shift)).turn(turn)


def bar(w=1.0, h=1.0, x=0.0, y=0.0):
    return poly([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)])


def cross(kind="balkan", r=1.0, arm=.36):
    """balkan / greek (straight arms), iron (curved, widening arms), pattee (straight, widening), katanga (copper ingot in the shape of an X with broad ends)"""
    if kind == "katanga":
        s = None
        for q in (45, 135):
            p = np.array([(-1, -.42), (-.80, -.36), (-.30, -.17), (.30, -.17), (.80, -.36), (1, -.42), (1, .42), (.80, .36), (.30, .17), (-.30, .17), (-.80, .36), (-1, .42)]) * (r, r * arm / .36)
            s = poly(p).turn(q) if s is None else s | poly(p).turn(q)
        return s
    if kind in ("balkan", "greek"):
        return bar(2 * r, 2 * r * arm) | bar(2 * r * arm, 2 * r)
    q = []
    for k in range(4):
        a = rot("z", 90 * k)[:2, :2]
        t = np.linspace(0, 1, 9 if kind == "iron" else 2)
        f = arm * .34 + (arm * 1.25 - arm * .34) * (t ** 2.2 if kind == "iron" else t)
        up = np.stack([arm * .34 + (1 - arm * .34) * t, f], 1) * r
        q.append(np.concatenate([up * (1, -1), up[::-1]]) @ a.T)
    s = poly(q[0])
    for x in q[1:]:
        s = s | poly(x)
    return s | bar(arm * .7 * r, arm * .7 * r)


GLYPH = {                                                       # brush strokes on a field 6 wide, 10 high; @cx,cy,rx,ry,from,to = arc
    "0": "0,7 0,3 @3,3,3,3,180,360 6,7 @3,7,3,3,0,180", "1": "1.2,7.6 3.2,10 3.2,0", "2": "@3,7,3,3,165,-35 0,0 6,0", "3": "@2.9,7.5,2.7,2.5,150,-90|2.9,5 @2.9,2.6,3,2.6,90,-150", "4": "4.6,0 4.6,10 0,3 6.2,3",
    "5": "5.6,10 .9,10 .5,5.6 @2.9,3.2,3.1,3.2,125,-150", "6": "@3,3.1,3,3.1,0,360|0,3.1 .3,6 1.7,8.7 4.6,10", "7": "0,10 6,10 2.2,0", "8": "@3,7.6,2.5,2.4,0,360|@3,2.65,3,2.65,0,360", "9": "@3,6.9,3,3.1,0,360|6,6.9 5.7,4 4.3,1.3 1.4,0",
    "A": "0,0 3,10 6,0|1,3.3 5,3.3", "B": "0,0 0,10 3,10 @3,7.6,2.6,2.4,90,-90 0,5.2|3,5.2 @3,2.6,3,2.6,90,-90 0,0", "C": "@3,7,3,3,25,180 @3,3,3,3,180,335", "D": "0,0 0,10 2.6,10 @2.6,6.6,3.4,3.4,90,0 @2.6,3.4,3.4,3.4,0,-90 0,0",
    "E": "5.6,10 0,10 0,0 5.6,0|0,5.2 4.4,5.2", "F": "5.6,10 0,10 0,0|0,5.2 4.4,5.2", "G": "@3,7,3,3,25,180 @3,3,3,3,180,360 6,4.6 3.4,4.6", "H": "0,0 0,10|6,0 6,10|0,5 6,5", "I": "1,0 1,10", "J": "5,10 5,3 @2.5,3,2.5,3,0,-170",
    "K": "0,0 0,10|5.8,10 0,4|1.8,5.8 6,0", "L": "0,10 0,0 5.4,0", "M": "0,0 0,10 3.5,3 7,10 7,0", "N": "0,0 0,10 6,0 6,10", "O": "0,7 0,3 @3,3,3,3,180,360 6,7 @3,7,3,3,0,180", "P": "0,0 0,10 3,10 @3,7.3,3,2.7,90,-90 0,4.6",
    "Q": "0,7 0,3 @3,3,3,3,180,360 6,7 @3,7,3,3,0,180|3.6,2.8 6.2,-.6", "R": "0,0 0,10 3,10 @3,7.3,3,2.7,90,-90 0,4.6|3,4.6 6,0", "S": "@3,7.5,2.8,2.5,25,270 @3,2.55,3,2.55,90,-155", "T": "0,10 6,10|3,10 3,0", "U": "0,10 0,3 @3,3,3,3,180,360 6,10",
    "V": "0,10 3,0 6,10", "W": "0,10 1.8,0 3.8,8 5.8,0 7.6,10", "X": "0,0 6,10|0,10 6,0", "Y": "0,10 3,5 6,10|3,5 3,0", "Z": "0,10 6,10 0,0 6,0", "-": "1,4.8 4,4.8", ".": "1,.4 1,.5", "/": "0,-1 4,11", "!": "1,3.4 1,10|1,.4 1,.5", ":": "1,2 1,2.1|1,7 1,7.1", "'": "1,8 1,10",
    "Б": "5.4,10 0,10 0,0 3,0 @3,2.9,3,2.9,-90,90 0,5.8", "Г": "5.4,10 0,10 0,0", "Д": "0,-1.6 0,0 6.6,0 6.6,-1.6|1,0 2.2,10 5.6,10 5.6,0", "Ж": "3.7,0 3.7,10|0,10 3.7,5 7.4,10|0,0 3.7,5 7.4,0", "И": "0,10 0,0 6,10 6,0", "Й": "0,10 0,0 6,10 6,0|1.9,12.2 3,11.5 4.1,12.2",
    "Л": "0,0 1.3,1.2 2.2,10 6,10 6,0", "П": "0,0 0,10 6,10 6,0", "У": "0,10 3.4,4|6,10 2.6,0 .6,0", "Ф": "3.6,0 3.6,10|@3.6,5.6,3.6,2.8,0,360", "Ц": "0,10 0,0 6,0 6,10|6,0 7.1,0 7.1,-1.7", "Ч": "0,10 0,6.4 @3,6.4,3,2.3,180,360|6,10 6,0", "Ш": "0,10 0,0 7.4,0 7.4,10|3.7,0 3.7,10",
    "Щ": "0,10 0,0 7.4,0 7.4,10|3.7,0 3.7,10|7.4,0 8.4,0 8.4,-1.7", "Ы": "0,10 0,0 2.1,0 @2.1,2.8,2.2,2.8,-90,90 0,5.6|6.4,10 6.4,0", "Ь": "0,10 0,0 3,0 @3,2.8,2.8,2.8,-90,90 0,5.6", "Э": "@3,7,3,3,155,0 @3,3,3,3,0,-155|2.2,5 6,5", "Ю": "0,0 0,10|0,5 2.2,5|@5,5,2.8,5,0,360",
    "Я": "6,0 6,10 3,10 @3,7.3,3,2.7,90,270 6,4.6|3.2,4.6 0,0"}
GLYPH.update({a: GLYPH[b] for a, b in zip("АВЕЁЗКМНОРСТХ", "ABEE3KMHOPCTX")})


def text(s, weight=1.7, squeeze=1.0, gap=2.6, stencil=False, hand=0.0, slant=0.0, font=False, seed=1):
    """lettering painted with a brush: capitals, digits, Cyrillic; height about 10. weight = brush width, stencil = bridges, hand = unsteady hand 0-1.
    font=True: Blender's own font for every other script (Arabic, Hindi, Chinese, Amharic, small letters ...)"""
    if font:
        cu = bpy.data.curves.new("t", "FONT")
        cu.body, cu.size, cu.offset, cu.shear, cu.align_x = s, 13.7, (weight - 1.4) * .12, slant, "LEFT"
        ob = bpy.data.objects.new("t", cu)
        bpy.context.scene.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
        v = np.array([w.co[:2] for w in me.vertices]) * (squeeze, 1)
        me.calc_loop_triangles()
        tri = np.array([t.vertices for t in me.loop_triangles])
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        bpy.data.curves.remove(cu)

        def fn(x, y):                                           # filled triangles; distance only roughly known
            ins = np.zeros(x.shape, bool)
            for t in v[tri]:
                lo, hi = t.min(0), t.max(0)
                i0, i1 = np.searchsorted(-y[:, 0], [-hi[1], -lo[1]]) if y[0, 0] > y[-1, 0] else np.searchsorted(y[:, 0], [lo[1], hi[1]])
                j0, j1 = np.searchsorted(x[0], [lo[0], hi[0]])
                X, Y = x[i0:i1 + 1, j0:j1 + 1], y[i0:i1 + 1, j0:j1 + 1]
                c = [(b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0]) for a, b in zip(t, np.roll(t, -1, 0))]
                ins[i0:i1 + 1, j0:j1 + 1] |= ((c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0)) | ((c[0] <= 0) & (c[1] <= 0) & (c[2] <= 0))
            return np.where(ins, -1.0, 1.0) * .01
        return Shape(fn, (v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()))
    rng = np.random.default_rng(seed)
    out, x = None, 0.0
    for c in s:
        if c == " ":
            x += 4.5 * squeeze
            continue
        small = c.islower()
        g, G = [], GLYPH[c.upper()]
        for part in G.split("|"):
            q = []
            for t in part.split():
                if t[0] == "@":
                    cx, cy, rx, ry, a, b = map(float, t[1:].split(","))
                    k = np.radians(np.linspace(a, b, max(4, int(abs(b - a) / 18))))
                    q += list(np.stack([cx + rx * np.cos(k), cy + ry * np.sin(k)], 1))
                else:
                    q.append(np.array(t.split(","), float))
            g.append(np.array(q))
        k = .62 if small else 1.0
        wd = max(p[:, 0].max() for p in g)
        h = rng.normal(0, 1, 4) * hand
        sh = None
        for p in g:
            p = p * (squeeze * k, k)
            p = p + np.stack([p[:, 1] * (slant + .02 * h[0]), p[:, 0] * .02 * h[1]], 1) + (x, .18 * h[2])
            p = p + rng.normal(0, .07 * hand, p.shape)
            b = stroke(p, weight * k ** .5 * (1 + .06 * h[3]))
            sh = b if sh is None else sh | b
        if stencil and c.upper() in "0689ABDOPQR4БДФЮЯЬЫРОВА":
            sh = sh - bar(.75, 14, x + wd * squeeze * k / 2, 5)
        out = sh if out is None else out | sh
        x += wd * squeeze * k + gap * (squeeze ** .5) * k
    return out


def png(path, a):
    """writes (h, w, 4) bytes, first row on top"""
    import struct, zlib
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], 1).tobytes()
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    s = b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = path + ".%d" % os.getpid()
    open(t, "wb").write(s)
    os.replace(t, path)


class Art:
    def __init__(self, file, w, h):
        self.file, self.w, self.h = file, w, h


def sign(*layers, px=640):
    """a mark from layers (shape, '#colour'), the first one lowest: sign((disc(1), '#fff'), (star(.9), '#a00')) -> Art for Tank.mark()"""
    b = np.array([l[0].box for l in layers])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    pad = .02 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    s = max(x1 - x0, y1 - y0) / px
    w, h = max(8, int(round((x1 - x0) / s))), max(8, int(round((y1 - y0) / s)))
    X, Y = np.meshgrid(x0 + (np.arange(w) + .5) * s, y1 - (np.arange(h) + .5) * s)
    C, A = np.zeros((h, w, 3)), np.zeros((h, w))
    hexa = lambda c: np.array([int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    C[:] = hexa(layers[0][1])
    for sh, c in layers:
        d = sh.fn(X, Y)
        a = (d < 0).astype(float) if np.abs(d).max() < .02 else np.clip(.5 - d / s, 0, 1)
        if np.abs(d).max() < .02:                               # glyphs from a font: soften the steps
            a = (a + np.roll(a, 1, 0) + np.roll(a, 1, 1) + np.roll(np.roll(a, 1, 0), 1, 1)) / 4
        C = np.where((A < .02)[..., None] & (a > 0)[..., None], hexa(c), C * (1 - a[..., None]) + hexa(c) * a[..., None])
        A = A + a * (1 - A)
    I = (np.concatenate([C, A[..., None]], 2) * 255 + .5).astype(np.uint8)
    f = os.path.join(ART, "tk_%s.png" % hashlib.md5(I.tobytes()).hexdigest()[:12])
    if not os.path.exists(f):
        png(f, I)
    return Art(f, x1 - x0, y1 - y0)


def decal(target, art, p, d, w=None, h=None, up=(0, 0, 1), turn=0.0, lift=.24, n=12):
    """a mark lying on the surface of a part, seen from p along d; size w or h in cm"""
    w = w or h * art.w / art.h
    h = h or w * art.h / art.w
    d = np.asarray(d, float) / np.linalg.norm(d)
    m = seat(p, -d, up, turn)
    nu, nv = max(2, int(round(n * min(4, max(1, w / h))))), max(2, int(round(n * min(4, max(1, h / w)))))
    T, V, ok = tree(target), [], []
    for j in range(nv + 1):
        for i in range(nu + 1):
            q = m[:3, 3] + m[:3, 0] * h * (j / nv - .5) - m[:3, 1] * w * (i / nu - .5)
            c, nr, _, _ = T.ray_cast(Vector(q), Vector(d))
            ok.append(c is not None)
            V.append(np.array(c) - d * lift if c is not None else q)
    V, ok = np.array(V), np.array(ok).reshape(nv + 1, nu + 1)
    u, v = np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv)
    g = grid(V.reshape(nv + 1, nu + 1, 3), uv=np.stack([u, v], -1), mat="mark|" + os.path.basename(art.file))
    return g.keep((ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]).ravel())


# ================================================================ wheels (axle along y, outer face towards +y)
def pierced(r0, r1, n, hole=(.6, .6), k=4, t=1.5, b=.4, mat="armour", kind="window", at=.5, m=5, bow=None):
    """ring plate from r0 to r1 (in x, z; face at y = 0 towards +y, t thick) with n openings: kind window (follows the ring, k = boxiness) or round.
    hole = part of the (width, height) of its field that is open, at = where in the height. bow(r) -> how far the plate stands out at radius r"""
    q = np.concatenate([np.stack([np.full(m, 1.0), np.linspace(-1, 1, m, endpoint=False)], 1), np.stack([np.linspace(1, -1, m, endpoint=False), np.full(m, 1.0)], 1),
                        np.stack([np.full(m, -1.0), np.linspace(1, -1, m, endpoint=False)], 1), np.stack([np.linspace(-1, 1, m, endpoint=False), np.full(m, -1.0)], 1)])
    h = math.pi / n
    rm, rh = (r0 + r1) / 2, (r1 - r0) / 2
    pol = lambda u, v: np.stack([(rm + v * rh) * np.cos(u * h), (rm + v * rh) * np.sin(u * h)], 1)
    outer = pol(q[:, 0], q[:, 1])
    cv = 2 * at - 1
    if kind == "round":
        rc = rm + cv * rh
        a = np.arctan2(outer[:, 1], outer[:, 0] - rc)
        R = hole[0] * min(rh, rc * math.sin(h))
        inner = lambda g: np.stack([rc + (R + g) * np.cos(a), (R + g) * np.sin(a)], 1)
    else:
        a = np.arctan2(q[:, 1] - cv, q[:, 0])
        s = (np.abs(np.cos(a)) ** k + np.abs(np.sin(a)) ** k) ** (-1 / k)
        inner = lambda g: pol(np.cos(a) * s * (hole[0] + g / (rm * h)), cv + np.sin(a) * s * (hole[1] + g / rh))
    S = [np.c_[outer, 0 * a], np.c_[inner(b), 0 * a], np.c_[inner(0), 0 * a - b], np.c_[inner(0), 0 * a - t]]
    p = grid(np.array(S), wrap=True, mat=mat)
    p = stamp(p, around(0, n))
    if bow:
        p.v[:, 2] += bow(np.hypot(p.v[:, 0], p.v[:, 1]))
    p = Part(p.v[:, [0, 2, 1]] * (1, 1, 1), lv=p.lv, fs=p.fs, uv=p.uv, mats=p.mats, mi=p.mi, smooth=p.sm)
    if (p.normals()[:, 1] * (np.abs(p.v[:, 1]) < .1)).sum() < 0:
        p = p.flip()
    return p


def yturn(profile, seg=36, mat="armour", crisp=30):
    """turned part round the y axis from [(radius, y), ...], listed from the inner side outwards"""
    return turned(profile, seg, mat, "y", crisp)


def facing(M):
    """places made round z -> round the y axis (outwards = +y)"""
    k = np.eye(4)
    k[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    return k @ np.asarray(M)


STYLE = {                                                       # road wheels, idlers
    "disc": {}, "dished": dict(dish=5), "holes": dict(n=8, hole=(.55, .5), kind="round", at=.62), "spider": dict(n=10, hole=(.74, .78), k=5, rib=(3.2, 1.6), at=.52), "star": dict(n=5, hole=(.52, .66), k=3, rib=(3.6, 5.5), at=.58),
    "spoke": dict(n=6, hole=(.70, .80), k=5, rib=(2.0, 3.2)), "wire": dict(n=12, hole=(.72, .82), k=6, rib=(1.2, 1.2)), "ribbed": dict(rib=(2.0, 1.8), nr=8), "steel": dict(tyre=0)}


def wheel(r=41, w=15, style="disc", tyre=5.0, hub=9.0, hub_out=5.0, cap=.62, recess=3.0, n=None, hole=None, kind=None, at=None, k=None, rib=None, nr=None, dish=0.0, bolts_=(6, .9), rim=2.2, seg=32, back=True, mat="armour", tm="rubber", flange=0.0):
    """one road wheel, idler or roller (width w round y = 0). style: disc dished holes spider star spoke wire ribbed steel; every value can be set by hand:
    tyre = rubber thickness (0 steel), recess = how deep the disc lies inside the rim, n/hole/kind/at/k = openings (see pierced), rib = (height, width) of nr radial ribs,
    dish = centre pushed in, hub radius / hub_out height / cap radius part, bolts_ = (number, size), flange = guide rim height"""
    s = {**dict(n=0, hole=(.6, .6), kind="window", at=.5, k=4, rib=None, nr=None), **STYLE[style]}
    for a, b in dict(n=n, hole=hole, kind=kind, at=at, k=k, rib=rib, nr=nr).items():
        if b is not None:
            s[a] = b
    tyre, dish = s.get("tyre", tyre), s.get("dish", dish)
    h, R = w / 2, r - tyre
    f = h - (.5 if tyre else 0)
    lip = R + (.6 if tyre else flange)
    o = [yturn(([(lip, -f)] if flange else [(R, -f)]) + ([(R, -f + 2.2), (R, f - 2.2)] if flange else []) + [(lip, f), (R - rim, f - .6), (R - rim, h - recess - .1)], seg, mat if tyre else "link")]
    if tyre:
        c = min(1.2, w * .12)
        o.append(yturn(([(R, -h), (r - c, -h)] if back else []) + [(r, -h + c), (r, h - c), (r - c, h), (R + .4, h), (R, h - .8)], seg, tm, 50))
    y0 = h - recess
    bow = (lambda q: -dish * np.clip((R - rim - q) / max(R - rim - hub, 1), 0, 1) ** 1.3) if dish else None
    if s["n"]:
        o.append(pierced(hub * .9, R - rim + .1, int(s["n"]), s["hole"], s["k"], 1.6, .5, mat, s["kind"], s["at"], 3 if s["n"] > 6 else 4, bow).move(0, y0, 0))
    else:
        o.append(yturn([(q, y0 + (float(bow(q)) if bow else 0)) for q in np.linspace(R - rim, hub * .9, 4 if bow else 2)], seg, mat, 20))
    m = int(s["nr"] or s["n"] or 0)
    if s["rib"] and m:                                          # radial ribs: ridge shaped
        H, W = s["rib"]
        L, x0 = R - rim - hub * .8, hub * .8
        v = np.array([(0, -W / 2, 0), (0, W / 2, 0), (L, W / 2, 0), (L, -W / 2, 0), (0, -W * .32, H), (0, W * .32, H), (L * .3, W * .32, H * .92), (L * .3, -W * .32, H * .92), (L, W * .32, H * .45), (L, -W * .32, H * .45)])
        g = Part(v, [(0, 3, 9, 7, 4), (1, 5, 6, 8, 2), (4, 7, 6, 5), (7, 9, 8, 6)], mat=mat, smooth=False)
        o.append(stamp(g, facing(around(x0, m, y0 - .1, 180.0 / m if s["n"] else 0))))
    yh = y0 - dish
    o.append(yturn([(hub * 1.12, yh - .2), (hub, yh + hub_out * .45), (hub * cap * 1.12, yh + hub_out * .5), (hub * cap, yh + hub_out * .9), (hub * cap * .82, yh + hub_out), (0, yh + hub_out)], 20, mat, 25))
    if bolts_ and bolts_[0]:
        o.append(stamp(bolt(bolts_[1], "hex", mat), facing(around(hub * (cap * 1.12 + 1) / 2, bolts_[0], yh + hub_out * .47))))
        o.append(stamp(bolt(bolts_[1] * .7, "hex", mat), facing(around(hub * cap * .55, 3, yh + hub_out))))
    if back:                                                    # plain inner side
        o.append(yturn([(R, -h + recess), (0, -h + recess)][::-1], 20, mat).flip())
    return join(o)


def twin(r=41, w=15, gap=8, inner=None, **kw):
    """double wheel with a gap for the guide teeth; inner = other values for the hidden half"""
    a = wheel(r, w, back=False, **kw)
    k = {x: y for x, y in kw.items() if x in ("tyre", "hub", "mat", "tm", "rim")}
    b = wheel(r, w, back=False, **{**k, **dict(bolts_=None, seg=26, hub_out=1), **(inner or {})})
    d = kw.get("hub", 9) * .8
    return a.move(0, (w + gap) / 2, 0) + b.move(0, -(w + gap) / 2, 0) + yturn([(r - kw.get("tyre", 5.0) - .5, -gap / 2 + .5), (d, -gap / 2 + 1), (d, gap / 2 + w * .5)], 20, "dark", 20) + yturn([(d, gap / 2 - 1), (r - kw.get("tyre", 5.0) - .5, gap / 2 - .5)], 20, "dark").flip()


def gear(r0, r1, n, foot=.62, tip=.26, a0=0.0):
    """outline of a toothed wheel: root radius, tip radius, teeth"""
    a = 2 * np.pi / n
    out = []
    for i in range(n):
        c = i * a + a0
        for f, r in ((-foot / 2, r0), (-tip / 2 - (foot - tip) * .18, r0 + (r1 - r0) * .62), (-tip / 2, r1), (tip / 2, r1), (tip / 2 + (foot - tip) * .18, r0 + (r1 - r0) * .62), (foot / 2, r0)):
            out.append((math.cos(c + f * a) * r, math.sin(c + f * a) * r))
    return np.array(out)


def sprocket(r=31, teeth=13, w=32, tooth=5.0, t=2.4, holes=0, hole=.5, hub=13, hub_out=9, drum=None, bolts_=(13, .8), mat="armour", tm="link", inner=True):
    """drive wheel with two toothed rings w apart (outer faces); r = pitch radius (where the chain pins run), holes = openings in the ring, drum = radius of the body between the rings"""
    k = hub * 1.25
    ho = [circle((r - 3 - k) * hole / 2, 10, math.cos(a) * (r - 3 + k) / 2, math.sin(a) * (r - 3 + k) / 2) for a in np.arange(holes) * 2 * np.pi / max(1, holes) + math.pi / teeth]
    ringp = slab(gear(r - tooth * .55, r + tooth * .62, teeth), t, .45, ho, tm, keep=0).xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))
    h = w / 2
    d = drum or r * .72
    o = [ringp.move(0, h - t, 0), yturn([(d, -h + 1), (d * .82, -h * .45), (d * .82, h * .45), (d, h - t)], 28, mat)]
    if inner:
        o.append(ringp.move(0, -h, 0))
    if bolts_ and bolts_[0]:
        o.append(stamp(bolt(1.35, "hex", mat), facing(around((r - tooth) * bolts_[1], bolts_[0], h))))
    o.append(yturn([(hub * 1.5, h - .2), (hub * 1.45, h + 1.2), (hub * 1.1, h + 1.6), (hub, h + hub_out * .55), (hub * .7, h + hub_out * .92), (hub * .45, h + hub_out), (0, h + hub_out)], 28, mat, 25))
    o.append(stamp(bolt(1.1, "hex", mat), facing(around(hub * 1.28, 8, h + 1.4))))
    return join(o)


def roller_drive(r=26, w=36, pins=6, pin=5.5, reach=None, mat="armour"):
    """drive wheel of the Christie type (BT, T-34): two discs with rollers between them that push the guide teeth"""
    h = w / 2
    ho = [circle(r * .15, 12, math.cos(a) * r * .60, math.sin(a) * r * .60) for a in np.arange(pins) * 2 * np.pi / pins]
    a = np.arange(pins) * 2 * np.pi / pins + math.pi / pins
    lobe = np.concatenate([circle(pin * 1.25, 9, 0, 0, a0=0)[:0]] + [np.stack([math.cos(b) * (reach or r) + np.cos(b + np.linspace(-1.5, 1.5, 7)) * pin * .95, math.sin(b) * (reach or r) + np.sin(b + np.linspace(-1.5, 1.5, 7)) * pin * .95], 1) for b in a])
    d = slab(lobe, 2.6, .6, ho, mat, keep=0).xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))
    o = [d.move(0, h - 2.6, 0), d.move(0, -h, 0), yturn([(r * .5, -h), (r * .45, h - 2)], 20, mat)]
    o.append(stamp(yturn([(pin, -h + 2.5), (pin, h - 2.5)], 12, "link"), [(math.cos(b) * (reach or r), 0, math.sin(b) * (reach or r)) for b in a]))
    o.append(stamp(yturn([(2.6, h - .1), (2.6, h + 1.2), (0, h + 1.3)], 8, mat), [(math.cos(b) * (reach or r), 0, math.sin(b) * (reach or r)) for b in a]))
    o.append(yturn([(r * .42, h - .2), (r * .40, h + 1.6), (r * .28, h + 2), (r * .26, h + 5), (r * .2, h + 6.2), (0, h + 6.2)], 24, mat, 25))
    o.append(stamp(bolt(1.0, "hex", mat), facing(around(r * .34, 10, h + 1.7))))
    return join(o)


# ================================================================ tracks
class Link:
    """one track link (or several that alternate): x along the track, z outwards (to the ground), pins at x = +-pitch / 2, z = 0; inn / out = how far the wheel side and the ground side are from the pins"""

    def __init__(self, parts, pitch, width, inn, out):
        self.parts, self.pitch, self.width, self.inn, self.out = parts, pitch, width, inn, out


def tri(x, y, z, l, w, h, top=.35, lean=0.0, mat="link"):
    """guide tooth pointing inwards (-z) from z"""
    b = block(l, w, h, min(.5, w * .2), (top, .6), mat, shift=lean)
    return b.rot("x", 180).move(x, y, z)


def lugs(p, w, n, r, mat, z=0.0, seg=5):
    """hinge knuckles on both edges of a link, taking turns with the next link"""
    c = w / n
    a = turned([(0, 0), (r, 0), (r, c * .90), (0, c * .90)], seg, mat, "y")
    return stamp(a, [((p / 2) * (1 if i % 2 == 0 else -1), -w / 2 + (i + .05) * c, z) for i in range(n)])


def link(kind="cast", w=50, p=17.2, mat="link", **o):
    """kinds: cast (one casting with ribs; o: t plate, nl knuckles, r knuckle radius, bars [x part, ...] cross ribs, cells n = longitudinal ribs, rib height, horn (count, spread, length, width, height), every = horn on each n-th link, slots),
    waffle (T-34), soviet (T-54, PT-76, KV), light (small cast links: Vickers, LT-38, Chi-Ha, AMX), churchill, plate (bent plate with one spud: Renault, A7V, tractors), block / chevron / bar (American with rubber or steel shoes and end connectors), pad (modern, rubber pads)"""
    if kind in ("block", "chevron", "bar"):
        th, cw = o.get("t", 4.6), o.get("cw", 4.6)
        l, b = p * .80, w - 2 * cw - 1.5
        q = [slab(rect(l, b), th, .9, mat=o.get("shoe", "rubber" if kind != "bar" else mat), keep=0, seg=1, back=True).move(0, 0, -th / 2)]
        z = th / 2 - .1
        if kind == "chevron":
            c = np.array([(-.40, -.5), (-.12, -.5), (.40, -.07), (.40, .07), (-.12, .5), (-.40, .5), (.05, .07), (.05, -.07)]) * (l, b * .94)
            q.append(slab(c, 2.6, .5, mat=o.get("shoe", "rubber"), keep=0, seg=1, back=False).move(0, 0, z))
        if kind == "bar":
            q += [block(2.4, b * .96, 2.8, .5, (.6, 1), mat).move(x * l, 0, z) for x in (-.3, .3)]
        r = 1.75
        q.append(stamp(turned([(r, 0), (r, w - .4)], 6, mat, "y"), [(s * p * .235, -w / 2 + .2, 0) for s in (-1, 1)]))
        e = p * .265 + 1.6                                      # end connector: thickness across y, guide tooth inwards, wedge bolt outwards
        con = slab([(-e, -1.4), (-e + 1.7, -2.7), (e - 1.7, -2.7), (e, -1.4), (e - .4, 2.2), (-e + .4, 2.2)], cw, .8, mat=mat, keep=0, seg=1, back=False).xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))
        con = con + block(p * .30, cw * .8, 5.4, 0, (.45, .6), mat).rot("x", 180).move(0, cw / 2, -2.2) + block(3.2, 2.8, 2.4, 0, (.7, .7), mat).move(0, cw * .5, 2.1)
        q += [con.move(p / 2, w / 2 - cw, 0), con.rot("z", 180).move(p / 2, -w / 2 + cw, 0)]
        return Link([join(q)], p, w, th / 2, z + (2.6 if kind == "chevron" else 2.8 if kind == "bar" else 0))
    if kind == "plate":                                         # bent plate, the lip lies over the next one, rails with pins inside
        t, sp, rail = o.get("t", 1.3), o.get("spud", 3.6), o.get("rail", w * .20)
        P = fillet([(-p * .56, 0, 1.0), (-p * .50, 0, sp * .55 + 1.0), (-p * .40, 0, 1.0), (p * .52, 0, .2)] if sp else [(-p * .56, 0, 1.4), (p * .52, 0, .1)], .9, 3)[:, [0, 2]]
        q = [sheet(P, -w / 2, w / 2, t, 0, mat)]
        q += [block(p * .9, 2.0, o.get("rh", 5.0), 0, (.9, 1), mat).rot("x", 180).move(0, s * rail, .8) for s in (-1, 1)]
        q.append(turned([(0, 0), (1.5, 0), (1.5, 2 * rail + 5), (0, 2 * rail + 5)], 6, mat, "y").move(p / 2, -rail - 2.5, -2.4))
        if o.get("slots", True):
            q.append(stamp(block(2.6, 1.6, .5, 0, mat="dark"), [(p * .30, s * w * .13, t + .25) for s in (-1, 1)]))
        if o.get("rivets", 2):
            q.append(stamp(turned([(1.3, 0), (0, .9)], 6, mat), [(x * p, s * rail, t + .75 - x * .8) for x in np.linspace(-.18, .18, o.get("rivets", 2)) for s in (-1, 1)]))
        return Link([join(q)], p, w, o.get("rh", 5.0) - .6, t + max(sp * .55 + 1.0, 1))
    D = dict(cast=dict(t=2.0, nl=7, r=1.9, bars=(-.3, .3), cells=0, rib=1.6, horn=(1, 0, 9, 3, 7), every=1, slots=0, pad=0),
             waffle=dict(t=1.8, nl=7, r=1.8, bars=(-.33, 0, .33), cells=7, rib=1.7, horn=(1, 0, 12.5, 3.4, 11), every=2, slots=0),
             soviet=dict(t=2.0, nl=7, r=2.0, bars=(-.28, .28), cells=5, rib=2.0, horn=(1, 0, 8.5, 3.0, 7.5), every=1, slots=2),
             light=dict(t=1.6, nl=5, r=1.5, bars=(.0,), cells=0, rib=2.0, horn=(1, 0, 6, 2.4, 5.5), every=1, slots=2),
             churchill=dict(t=2.4, nl=5, r=2.2, bars=(-.30, .30), cells=2, rib=2.6, horn=(2, .13, 12, 2.6, 5), every=1, slots=0),
             pad=dict(t=2.4, nl=7, r=2.0, bars=(), cells=0, rib=1.0, horn=(1, 0, 9, 3, 8), every=1, slots=0, pad=1))[kind]
    D.update(o)
    t, h = D["t"], D["rib"]
    l = p - 2 * D["r"] * 1.05
    z = t / 2
    if D["slots"]:                                              # openings for the sprocket teeth
        sy = D.get("slot_y", w * .27)
        ho = [rect(l * .52, w * .11, .6, 1, 0, s * sy) for s in ((-1, 1) if D["slots"] > 1 else (0,))]
        q = [slab(rect(l, w * .97), t, 0, ho, mat, keep=0).move(0, 0, -z)]
    else:
        q = [block(l, w * .97, t, 0, mat=mat, back=True).move(0, 0, -z)]
    q += [block(1.7, w * .95, h, .35 if len(D["bars"]) < 3 else 0, (.7, 1), mat).move(x * p, 0, z - .05) for x in D["bars"]]
    if D["cells"]:
        q.append(stamp(block(l * .96, 1.5, h * .92, 0, (1, .7), mat), [(0, y * w * .475, z - .05) for y in np.linspace(-1, 1, D["cells"])]))
    if D.get("pad"):
        q.append(stamp(slab(rounded(rect(p * .62, w * .36), 1, 1), 2.6, .6, mat="rubber", keep=0, seg=1, back=False), [(0, s * w * .25, z) for s in (-1, 1)]))
        h = 2.6
    q.append(lugs(p, w, D["nl"], D["r"], mat))
    base = join(q)
    c, spread, hl, hw, hh = D["horn"]
    hs = join([tri(0, y * w, -z + .1, hl, hw, hh, .45, mat=mat) for y in ([0] if c == 1 else np.linspace(-spread, spread, c))]) if c else join([])
    return Link([base + hs] + [base] * (D["every"] - 1), p, w, z, z + (h if D["bars"] or D["cells"] or D.get("pad") else 0))


def belt(C, sag=0.0):
    """line of a belt round circles C = [(x, z, r), ...] seen from the right side: rear wheel, lower wheels from the rear to the front, front wheel, upper rollers back to the rear.
    -> points (n,2), and for each point the circles i, j it lies between and the part of the way"""
    ids = list(range(len(C)))
    C = [np.array(c, float) for c in C]

    def leave(a, b):                                            # direction of the common outer tangent
        e = b[:2] - a[:2]
        L = np.linalg.norm(e)
        e = e / L
        s = np.clip((b[2] - a[2]) / L, -1, 1)
        return e * math.sqrt(1 - s * s) + np.array([e[1], -e[0]]) * s, L
    while True:                                                 # circles the belt does not touch are left out
        D = [leave(C[ids[k]], C[ids[(k + 1) % len(ids)]])[0] for k in range(len(ids))]
        bad = None
        for k in range(len(ids)):
            a, b = D[k - 1], D[k]
            w = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)
            if w < -1e-3 and w > -2.6 and (bad is None or w < bad[0]):
                bad = (w, k)
        if bad is None or len(ids) < 4:
            break
        ids.pop(bad[1])
    right = lambda d: np.array([d[1], -d[0]])
    P, I, J, T = [], [], [], []
    span = [np.linalg.norm(C[ids[(k + 1) % len(ids)]][:2] - C[ids[k]][:2]) if D[k][0] < -.5 else 0 for k in range(len(ids))]
    for k, i in enumerate(ids):
        a, b = D[k - 1], D[k]
        w = max(0.0, math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
        w = w if w > 1e-6 else 0
        for t in np.linspace(0, w, max(2, int(w / .1) + 1)) if w else [0]:
            d = np.array([a[0] * math.cos(t) - a[1] * math.sin(t), a[0] * math.sin(t) + a[1] * math.cos(t)])
            P.append(C[i][:2] + right(d) * C[i][2]); I.append(i); J.append(i); T.append(0.0)
        j = ids[(k + 1) % len(ids)]
        p0, p1 = C[i][:2] + right(b) * C[i][2], C[j][:2] + right(b) * C[j][2]
        L = np.linalg.norm(p1 - p0)
        m = max(2, int(L / 4))
        s = sag * (span[k] / max(max(span), 1)) ** 2 if span[k] else 0
        for t in np.linspace(0, 1, m + 1)[1:-1]:
            P.append(p0 + (p1 - p0) * t - np.array([0, 4 * s * t * (1 - t)])); I.append(i); J.append(j); T.append(t)
    return np.array(P), np.array(I), np.array(J), np.array(T)


def lay(track, C, n=None, sag=0.0):
    """links along a belt -> matrices of the links (x-z plane, y = 0), number, and (i, j, t) of every link for its weights. C as in belt(), radii measured to the wheel surface"""
    B = [(x, z, r + track.inn) for x, z, r in C]
    P, I, J, T = belt(B, sag)
    Q = np.concatenate([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    n = n or int(round(s[-1] / track.pitch))
    n -= n % len(track.parts)
    at = np.arange(n + 1) * s[-1] / n
    E = np.stack([np.interp(at, s, Q[:, 0]), np.interp(at, s, Q[:, 1])], 1)
    M = []
    for a, b in zip(E[:-1], E[1:]):
        d = b - a
        L = np.linalg.norm(d)
        d = d / L
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = np.array([d[0], 0, d[1]]) * (L / track.pitch), (0, -1, 0), (d[1], 0, -d[0])
        m[:3, 3] = ((a + b) / 2)[0], 0, ((a + b) / 2)[1]
        M.append(m)
    k = np.clip(np.searchsorted(s, (at[:-1] + at[1:]) / 2, side="right") - 1, 0, len(P) - 1)
    k2 = (k + 1) % len(P)
    f = np.clip(((at[:-1] + at[1:]) / 2 - s[k]) / np.maximum(s[k + 1] - s[k], 1e-6), 0, 1)
    return np.array(M), n, (I, J, T, k, k2, f), s[-1] / n


# ================================================================ suspension (left side: outer face towards +y, y = 0 in the middle of the track, z above the ground)
def upright(p):
    """a slab whose outline was drawn in (x, z) -> standing, outer face towards +y"""
    return p.xf(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float))


def dogbone(a, b, ra, rb, n=9):
    """outline of two circles joined by tangents: arms, levers, brackets"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    t, k = math.atan2(d[1], d[0]), math.acos(np.clip((ra - rb) / L, -1, 1))
    A = np.linspace(t + k, t + 2 * np.pi - k, n)
    B = np.linspace(t - k, t + k, n)
    return np.concatenate([a + ra * np.stack([np.cos(A), np.sin(A)], 1), b + rb * np.stack([np.cos(B), np.sin(B)], 1)])


def lever(a, b, ra=7, rb=6, y=0.0, t=4, rib=True, bolts_=2, mat="armour", plain=False):
    """arm between two points (x, z), outer face at y, t thick, with a raised web and hubs; plain = for hidden places"""
    if plain:
        return upright(slab(dogbone(a, b, ra, rb, 5), t, 0, mat=mat, keep=0)).move(0, y - t, 0)
    o = [upright(slab(dogbone(a, b, ra, rb, 7), t, .8, mat=mat, keep=0, seg=1)).move(0, y - t, 0)]
    if rib:
        o.append(upright(slab(dogbone(a, b, ra * .52, rb * .52, 5), 1.3, .5, mat=mat, keep=0, back=False, seg=1)).move(0, y - .1, 0))
    o.append(yturn([(rb * .86, 0), (rb * .82, 1.8), (rb * .5, 2.4), (0, 2.4)], 16, mat).move(b[0], y, b[1]))
    if bolts_:
        o.append(stamp(bolt(rb * .17, "hex", mat), facing(around(rb * .60, bolts_, 0, 45))).move(b[0], y + 1.9, b[1]))
    return join(o)


def vvss(gap=75, zw=33, top=93, y1=17, y0=-24, w=31, ribs=4, roller=8.5, side=-1, mat="cast"):
    """bogie of the American tanks (M3, M4, M5): two wheels gap apart with their axles at zw, bracket up to top, from the hull at y0 to y1. -> (fixed part, moving arms). side = where the return roller sits (-1 rear, 0 above, None)"""
    h0 = zw + 10
    B = [(-w * .40, h0), (w * .40, h0), (w * .5, h0 + 13), (w * .5, top), (-w * .5, top), (-w * .5, h0 + 13)]
    d = y1 - y0
    fix = [upright(slab(B, d, 1.6, mat=mat, keep=0)).move(0, y0, 0)]
    for i in range(ribs):                                       # ribbed cover
        x = (i - (ribs - 1) / 2) * w * .86 / ribs
        fix.append(upright(slab(rounded([(x * .84 - w * .085, h0 + 2.5), (x * .84 + w * .085, h0 + 2.5), (x + w * .09, h0 + 14), (x + w * .09, top - 3), (x - w * .09, top - 3), (x - w * .09, h0 + 14)], .8, 1), 2.6, 1.1, mat=mat, keep=0, back=False)).move(0, y1 - .1, 0))
    fix.append(block(w + 7, d * .5, 4, 1, mat=mat, back=True).move(0, y0 + d * .25, top - 9))           # foot bolted to the hull
    fix.append(prism(rounded([(-w * .52, top - 1), (w * .52, top - 1), (w * .72, top + 1.5), (w * .60, top + 3.2), (-w * .60, top + 3.2), (-w * .72, top + 1.5)], .8, 2), y1 - 15, y1 + 1, .6, mat, 0))     # skid
    if roller and side is not None:
        zr, xr = top + 3.2 - roller * .35, side * (w * .5 + roller * 1.35)
        fix.append(lever((side * w * .35, top - 8), (xr, zr), 5, 4, y1 - 14, 5, False, 0, mat))
    mv = []
    for s in (-1, 1):
        a, b = (s * 7, h0 + 3), (s * gap / 2, zw)
        for y, r in ((y1 + 2.6, True), (y0 + 9, False)):
            mv.append(lever(a, b, 6.0, 6.4, y, 5.2, r, 2 if r else 0, mat, not r))
        mv.append(yturn([(4.0, y0 + 6), (4.0, y1)], 12, "steelworn").move(b[0], 0, b[1]))
    fix.append(yturn([(7.0, -3), (7.0, 0), (5.4, 1.4), (0, 1.4)], 18, mat).move(0, y1 + 1.0, h0 + 4.5) + stamp(bolt(1.1, "hex", mat), facing(around(4.0, 4, 0, 45))).move(0, y1 + 2.2, h0 + 4.5))
    return join(fix), join(mv)


def leaf_bogie(gap=72, zw=30, zp=None, y=17, w=8, leaves=7, r_hub=6, mat="armour", flip_=False):
    """two wheels on cranked arms with a pack of leaf springs between them (Vickers, LT-35, LT-38, Verdeja). zp = height of the pivot. -> (fixed, moving)"""
    zp = zp or zw + 26
    s = leaf_spring(gap * .98, w, leaves, 1.0, gap * .10)
    if not flip_:
        s = s.scale((1, 1, -1))
    fix = [yturn([(r_hub * 1.5, y - 14), (r_hub * 1.5, y - 1), (r_hub * 1.2, y + 1), (0, y + 1)], 20, mat).move(0, 0, zp)]
    mv = [s.move(0, y - 6, zp + 1 if not flip_ else zp - 2)]
    for q in (-1, 1):
        mv.append(lever((q * gap * .16, zp - 3), (q * gap / 2, zw), r_hub * .9, r_hub, y - 2, 4.5, True, 2, mat))
        mv.append(lever((q * gap / 2, zw), (q * gap * .47, zp - gap * .08), r_hub * .8, r_hub * .55, y - 5, 3.5, False, 0, mat))
    fix.append(stamp(bolt(r_hub * .22, "hex", mat), facing(around(r_hub * .8, 6))).move(0, y + 1, zp))
    return join(fix), join(mv)


# ================================================================ wheeled vehicles
def tyre(r=52, w=23, rim=25.4, tread="ndt", n=None, bulge=1.08, mat="rubber", rough=1.0):
    """tyre round the y axis. tread: ndt (American bars from both sides), lug (field tyre with slanting lugs), zigzag, rib (road tyre), plain, solid (massive tyre of 1916)"""
    h = w / 2
    d = {"ndt": 2.2, "lug": 3.4, "zigzag": 1.6, "rib": 1.2, "plain": 0, "solid": 0}[tread] * rough
    R = r - d
    if tread == "solid":
        return yturn([(rim, -h), (R - 1.5, -h), (R, -h + 1.5), (R, h - 1.5), (R - 1.5, h), (rim, h)], 40, mat, 50)
    q = lambda f, k: (rim + (R - rim) * f, h * k)
    pr = [q(0, -.62), q(.03, -.74), q(.10, -.80), q(.16, -.93), (rim + (R - rim) * .19, -h * .90), q(.42, -bulge), q(.66, -1.04), q(.86, -.96), q(.955, -.86), q(1, -.70), q(1.0, 0)]
    pr = pr + [(a, -b) for a, b in pr[-2::-1]]
    o = [yturn(pr, 44, mat, 60)]
    if tread == "ndt":
        n = n or int(round(2 * np.pi * r / 8.6))
        P = np.array([(-1.9, -.04), (1.9, -.04), (2.1, .62), (1.5, .98), (-1.5, .98), (-2.1, .62)]) * (1, h * .99)
        g = slab(P, d + .5, .4, mat=mat, keep=0, back=False, seg=1)
        z = g.v[:, 1] / (h * .99)
        g.v[:, 2] += np.where(z > .7, -(R - rim) * .13 * np.clip((z - .62) / .36, 0, 1) ** 1.5, 0) - .5
        G = g.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))                                   # radial = x, along the rim = y, across = z
        G = Part(np.stack([G.v[:, 0] + R, G.v[:, 2], -G.v[:, 1]], 1), lv=G.lv, fs=G.fs, uv=G.uv, mats=G.mats, mi=G.mi, smooth=G.sm)
        o += [spin(G, n), spin(G.scale((1, -1, 1)), n, .5)]
    elif tread == "lug":
        n = n or int(round(2 * np.pi * r / 15))
        P = np.array([(-2.2, .02), (2.0, .02), (7.6, .98), (2.6, .98)]) * (1, h * .98)
        g = slab(P, d + .5, .6, mat=mat, keep=0, back=False, seg=1)
        z = g.v[:, 1] / (h * .98)
        g.v[:, 2] += -(R - rim) * .14 * np.clip((z - .62) / .36, 0, 1) ** 1.5 - .5
        G = Part(np.stack([g.v[:, 2] + R, g.v[:, 1], -g.v[:, 0]], 1), lv=g.lv, fs=g.fs, uv=g.uv, mats=g.mats, mi=g.mi, smooth=g.sm)
        o += [spin(G, n), spin(G.scale((1, -1, 1)), n, .5)]
    elif tread in ("zigzag", "rib"):
        n = n or int(round(2 * np.pi * r / 7))
        k = 5
        A = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
        for i in range(k):
            y = (i - (k - 1) / 2) * w * .155
            zig = (np.arange(2 * n) % 2 * 2 - 1) * (w * .025 if tread == "zigzag" else 0)
            o.append(ribbon(A, R - .2, R + d, y + zig, w * .055, mat))
    return join(o)


def ribbon(A, r0, r1, y, h, mat):
    """raised rib round a tyre: angles A, from radius r0 to r1, middle y (one value per angle), half width h"""
    P = np.stack([np.stack([np.cos(A) * r, y + s * h, np.sin(A) * r], 1) for r, s in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))])
    p = grid(P, wrap=True, mat=mat, smooth=False)
    return p.flip() if (p.normals()[len(A):2 * len(A)] * P[1]).sum() < 0 else p


def spin(p, n, off=0.0):
    """n copies turned round the y axis"""
    M = []
    for a in (np.arange(n) + off) * 360 / n:
        m = np.eye(4)
        m[:3, :3] = rot("y", a)
        M.append(m)
    return stamp(p, np.array(M))


def car_wheel(r=52, w=23, rim=25.4, tread="ndt", disc_="dish", nuts=8, depth=6.0, holes=6, double=0.0, hub=7.0, mat="armour", **kw):
    """wheel of an armoured car or lorry with its tyre, outer face to +y. disc_: dish (pressed steel), combat (two bolted rims), cone (deep cone of a rear axle), wood (spokes), wire; nuts, holes = numbers; double = gap between twin tyres"""
    h = w / 2
    o = [tyre(r, w, rim, tread, **kw)]
    e = h * .80
    o.append(yturn([(rim + .5, -e), (rim + 1.8, -e - .9), (rim + 1.8, -e - .1), (rim - .4, -e + .4), (rim - 1.6, -h * .35), (rim - 1.6, h * .35), (rim - .4, e - .4), (rim + 1.8, e + .1), (rim + 1.8, e + .9), (rim + .4, e + .9), (rim - .9, e - .2)], 40, mat, 40))
    R = rim - 1.6
    y0 = h * .30
    if disc_ == "combat":
        o.append(yturn([(R + .1, y0 + 1), (R * .82, y0 + 1.6), (R * .80, y0 + .4), (R * .55, y0 - depth * .2), (R * .50, y0), (0, y0)], 40, mat, 25))
        o.append(stamp(bolt(1.15, "nut", mat), facing(around(R * .90, 12, y0 + 1.3))))
    elif disc_ in ("dish", "cone"):
        s = 1 if disc_ == "dish" else -1
        ho = pierced(R * .60, R + .1, holes, (.42, .52), 2.6, 1.0, .5, mat, "window", .5, 4, lambda q: s * depth * .55 * np.sin(np.clip((R - q) / (R * .4), 0, 1) * np.pi) * .4) if holes else yturn([(R, 0), (R * .6, 0)], 40, mat)
        o.append(ho.move(0, y0, 0))
        o.append(yturn([(R * .61, y0 - .1), (R * .54, y0 + s * depth * .30), (R * .48, y0 + s * depth * .42), (0, y0 + s * depth * .42)], 36, mat, 30))
        y0 += s * depth * .42
    elif disc_ == "wood":
        g = block(R - hub, 5.5, 5.5, 1.2, (1, 1), "ash", back=True).move((R - hub) / 2 + hub * .8, 0, -2.7)
        o += [spin(g, 12), yturn([(R + .4, -3.5), (R - 3.5, -3.5), (R - 3.5, 3.5), (R + .4, 3.5)], 36, "ash"), yturn([(hub * 1.7, 2.6), (hub * 1.7, 3.8), (0, 3.8)], 24, mat)]
        y0 = 3.8
    elif disc_ == "wire":                                       # two crossing cones of spokes
        o.append(yturn([(hub * 1.25, -4), (hub * 1.25, 5), (hub, 6)], 22, mat))
        q = []
        for i in range(40):
            a, t = i * math.pi / 20, (.42 if i % 2 else -.42)
            yh, yr = (5.0, 1.5) if i % 4 < 2 else (-3.4, -1.5)
            q.append(tube([(math.cos(a) * hub * 1.2, yh, math.sin(a) * hub * 1.2), (math.cos(a + t) * R, yr, math.sin(a + t) * R)], .28, 4, "steelworn", caps=False))
        o += q
        y0 = 5
    if nuts and disc_ != "wire":
        o.append(stamp(bolt(1.35, "nut", mat), facing(around(R * .40, nuts, y0))))
    o.append(yturn([(hub, y0 - 1), (hub * .96, y0 + 3.6), (hub * .80, y0 + 4.6), (hub * .72, y0 + 6.4), (hub * .5, y0 + 7.2), (0, y0 + 7.2)], 22, mat, 30))
    o.append(stamp(bolt(.75, "hex", mat), facing(around(hub * .84, 6, y0 + 4.3))))
    o.append(yturn([(R, -h * .5), (0, -h * .5)][::-1], 24, "dark").flip())
    a = join(o)
    return a if not double else a.move(0, (w + double) / 2, 0) + a.move(0, -(w + double) / 2, 0)


def axle(track=193, r=5.0, diff=15, side=0.0, steer=False, shaft=0, mat="armour"):
    """live axle across the vehicle (along y, middle at the origin): tubes, banjo housing with bolted cover, brake drums, steer = swivel hubs and track rod, shaft = length of the propeller shaft (+ to the front)"""
    h = track / 2 - 13
    o = [turned([(r * .9, -h), (r, -h + 4), (r * 1.15, -diff * 1.5), (diff * .80, -diff * .45)], 14, mat, "y", 60).flip(), turned([(diff * .80, diff * .45), (r * 1.15, diff * 1.5), (r, h - 4), (r * .9, h)], 14, mat, "y", 60).flip()]
    o = [q if (q.normals() * (q.v * (1, 0, 1))).sum() > 0 else q.flip() for q in o]
    o.append(ball(diff, mat, 22, (1, .78, 1)).move(0, side, 0))
    o.append(turned([(diff * 1.12, -1.6), (diff * 1.12, 1.6), (diff * .9, 1.8), (diff * .9, -1.8)], 26, mat, "x").move(0, side, 0) + bolts([seat((1.7, side + math.cos(a) * diff * 1.03, math.sin(a) * diff * 1.03), (1, 0, 0)) for a in np.arange(12) * math.pi / 6], 1.1, "hex", mat))
    for s in (-1, 1):
        o.append(turned([(0, 0), (16, 0), (17, 1.5), (17, 9), (0, 9)], 24, mat, "y", 30).move(0, s * (h + 4.5) - 4.5, 0))
        if steer:
            o.append(ball(r * 1.75, mat, 14).move(0, s * (h - 4), 0) + pipe([(-15, s * (h - 12), -5), (0, s * (h - 4), -9)], 2.2, 0, 7, mat))
    if steer:
        o.append(pipe([(-15, -h + 12, -5), (-15, h - 12, -5)], 1.7, 0, 8, "steelworn"))
    if shaft:
        o.append(tube([(math.copysign(diff, shaft) * .9, side, 0), (shaft, side, 5)], 3.3, 10, mat) + turned([(5.5, -4), (5.5, 4), (0, 4)], 10, mat, "x").move(math.copysign(diff, shaft) * 1.25, side, .5))
    return join(o)


# ================================================================ the vehicle
def solid_(parts):
    return [p.part if isinstance(p, Plates) else p for p in parts]


class Tank:
    """T = Tank("T-34", length=610); T.paint(color=...); T.add(part, "turret"); T.tracks(...); return T.done(turret=(55, 0, 141), ...)
    Groups: body, turret, pivot (mantlet, moves up and down), gun (recoils), ring (hatch ring), hatchL, hatchR (lids, modelled shut: the game opens them round their hinge along x), arm + mg (gun on the roof)."""
    BONES = dict(body="tankBody", turret="tankTurret", pivot="tankMainGunPivot", gun="tankMainGun", ring="hatchPivot", hatchL="turretHatchL", hatchR="turretHatchR", arm="mgPivot", mg="mg")

    def __init__(self, name, length, mid=0.0, size=36.9, seed=0):
        """length: hull length in real cm, which becomes 'size' game units; mid: x of the middle of the hull"""
        self.title, self.k, self.mid, self.seed = name, size / length, mid, seed
        self.o = np.array([2.7 - mid * self.k, 0, 0])
        self.groups, self.look, self.coats, self.links = {}, dict(seed=seed), {}, {}

    def paint(self, **kw):
        """the vehicle's paint, see coat(): color camo style size line dust mud wear rust ..."""
        self.look.update(kw)
        return self

    def coat(self, name, **kw):
        """another paint for single parts: T.coat("white", color="#ddd"), then mat="white". Dirt as on the rest"""
        self.coats[name] = kw
        return name

    def add(self, part, group="body"):
        """a part, a Plates (it may still get fittings later) or a list of them"""
        self.groups.setdefault(self.BONES.get(group, group), []).extend(part if isinstance(part, (list, tuple)) else [part])
        return self

    def whole(self, group="body"):
        return join(solid_(self.groups[self.BONES.get(group, group)]))

    def mark(self, art, group, p, d, w=None, h=None, both=False, on=None, **kw):
        """paints a mark (see sign) on what the group holds so far, seen from p along d, w or h = size in cm. both: also on the other side; on: only on this part"""
        t = on if on is not None else self.whole(group)
        self.add(decal(t, art, p, d, w, h, **kw), group)
        if both:
            self.add(decal(t, art, np.array(p) * (1, -1, 1), np.array(d) * (1, -1, 1), w, h, **{**kw, "turn": -kw.get("turn", 0)}), group)
        return self

    def count(self):
        """prints the triangles of every group"""
        n = lambda p: len(p.lv) - 2 * (len(p.fs) - 1)
        print("TRIANGLES", {g: (sum(map(n, q)), sorted(map(n, q))[:-7:-1]) for g, q in ((g, solid_(q)) for g, q in self.groups.items())})

    # ---- running gear
    def road(self, x, side="L"):
        """weights of what stands on the ground at x: carried by the three tread bones"""
        a, m, b = self.span
        f, r = np.clip((x - m) / max(b - m, 1), 0, 1) ** 1.5 * .35, np.clip((m - x) / max(m - a, 1), 0, 1) ** 1.5 * .35
        return {"treads" + side: 1 - f - r, "treadsFront" + side: f, "treadsBack" + side: r}

    def end(self, front, side="L"):
        """weights of the wheels at the ends: half with the hull, half with the end of the track"""
        return {"tankBody": .5, "treads%s%s" % ("Front" if front else "Back", side): .5}

    def side(self, part, w="body", x=None):
        """a part of the left running gear, copied to the right. w: "body" (brackets, rollers), "road" (wheels, arms: moves with the ground at x), "front" / "back" (end wheels) or a dict of weights"""
        g = self.groups.setdefault("gear", [])
        x = float(part.v[:, 0].mean()) if x is None else x
        for s, p in (("L", part), ("R", part.mirror("y"))):
            k = {"body": {"tankBody": 1.0}, "road": self.road(x, s), "front": self.end(True, s), "back": self.end(False, s)}.get(w) if isinstance(w, str) else {(b[:-1] + s if b[-1] in "LR" and b.startswith("treads") else b): v for b, v in w.items()}
            g.append(p.skin({b: v for b, v in k.items() if v > 1e-3}))
        return self

    def tracks(self, y, track, rear, front, road, rollers=(), links=None, sag=3.0, low=None, seed=0):
        """both tracks with their wheels. y = middle of the left track; rear / front = (x, z, r, part or None, 'back' ...); road = [(x, r, part or None[, z]), ...] (z: they stand on the ground by themselves);
        rollers = [(x, z, r, part or None), ...] above. Radii are where the track touches. links = number per side (default: as many as fit), sag = cm of the longest free piece above. -> list of link matrices"""
        roll = sorted(rollers, key=lambda q: -q[0])
        z0 = track.inn + track.out
        rd = sorted([(q[0], (q[3] if len(q) > 3 else q[1] + z0), q[1], q[2]) for q in road], key=lambda q: q[0])
        xs = [q[0] for q in rd]
        self.span = (min(xs), (min(xs) + max(xs)) / 2, max(xs))
        C = [tuple(rear[:3])] + [q[:3] for q in rd] + [tuple(front[:3])] + [tuple(q[:3]) for q in roll]
        M, n, (I, J, T, k, k2, f), pitch = lay(track, C, links, sag)
        self.links[y] = (n, pitch)
        for s in ("L", "R"):
            W = [self.end(False, s)] + [self.road(q[0], s) for q in rd] + [self.end(True, s)] + [{"tankBody": 1.0}] * len(roll)
            B = sorted({b for w in W for b in w})
            A = np.array([[w.get(b, 0.0) for b in B] for w in W])
            pw = A[I] * (1 - T)[:, None] + A[J] * T[:, None]
            lw = pw[k] * (1 - f)[:, None] + pw[k2] * f[:, None]
            for v, part in enumerate(track.parts):
                m = M[v::len(track.parts)]
                p = stamp(part, m)
                r = np.repeat(np.arange(len(m)), len(part.v))
                p = p.move(0, y, 0) if s == "L" else p.move(0, y, 0).mirror("y")
                p.w = {b: lw[v::len(track.parts)][r, i] for i, b in enumerate(B)}
                self.groups.setdefault("gear", []).append(p)
        rng = np.random.default_rng(seed)
        for (x, z, r, *q), w in [(rear, "back"), (front, "front")] + [(q, "road") for q in rd] + [(q, "body") for q in roll]:
            if q and q[0] is not None:
                self.side(q[0].rot("y", float(rng.uniform(0, 360))).move(x, y, z), w, x)
        self.wheels = dict(front=front[:3], back=rear[:3], y=y)
        return M

    def axles(self, wheels, y, sag=.05, seed=0):
        """wheels of an armoured car: [(x, r, part of car_wheel()[, steering angle[, y]]), ...] for the left side, copied to the right. The tyres stand on the ground, pressed flat by the weight (sag = part of the radius). Moved by the tread bones"""
        rng = np.random.default_rng(seed)
        W = [(*q, 0.0, y)[:5] if len(q) == 3 else (*q, y)[:5] for q in wheels]
        xs = [q[0] for q in W]
        self.span = (min(xs), (min(xs) + max(xs)) / 2, max(xs))
        g = self.groups.setdefault("gear", [])
        for x, r, part, steer, yy in W:
            for s, e in (("L", 1), ("R", -1)):
                p = part.rot("y", float(rng.uniform(0, 360)))
                p = p if e > 0 else p.mirror("y")
                v = p.v.copy()
                low = np.clip(-v[:, 2] / r, 0, 1) ** 9 * (np.hypot(v[:, 0], v[:, 2]) > .55 * r)
                v[:, 1] *= 1 + 2.2 * sag * low
                v[:, 2] = np.maximum(v[:, 2], -r * (1 - sag))
                p.v = v
                k = self.road(x, s)
                g.append(p.rot("z", steer).move(x, yy * e, r * (1 - sag)).skin({b: float(w) for b, w in k.items() if w > 1e-3}))
        f, b = max(W, key=lambda q: q[0]), min(W, key=lambda q: q[0])
        self.wheels = dict(front=(f[0], f[1], f[1]), back=(b[0], b[1], b[1]), y=y)
        return self

    def axle(self, part, x):
        """what joins a left and a right wheel at x (axles, differentials): each end moves with its own side"""
        p = part.move(x, 0, 0) if abs(part.v[:, 0].mean() - x) > 40 else part
        t = np.clip(p.v[:, 1] / max(np.abs(p.v[:, 1]).max(), 1) * .5 + .5, 0, 1)
        p.w = {}
        for s, k in (("L", t), ("R", 1 - t)):
            for b, w in self.road(x, s).items():
                if w > 1e-3:
                    p.w[b] = k * w
        self.groups.setdefault("gear", []).append(p)
        return self

    def done(self, turret=None, pivot=None, gun=None, ring=None, hatchL=None, hatchR=None, arm=None, mg=None, muzzle=None, **show):
        """-> Figure. Places of the bones in cm (what is left out stays with its parent). muzzle: x of the end of the gun; show: hints for the pictures (anim, ground, frame ...)"""
        G = lambda p: tuple(np.asarray(p, float) * self.k + self.o)
        t = turret or (0, 0, 150)
        pl = dict(tankAll=(self.mid, 0, 4.87 / self.k), treadsAll=(self.mid, 0, 4.87 / self.k), tankBody=(self.mid, 0, 5.68 / self.k), tankTurret=t, tankMainGunPivot=pivot or t, tankMainGun=gun or pivot or t)
        for b, p in dict(hatchPivot=ring, turretHatchL=hatchL, turretHatchR=hatchR, mgPivot=arm, mg=mg).items():
            if p is not None:
                pl[b] = p
        if hasattr(self, "wheels"):
            f, r, y = self.wheels["front"], self.wheels["back"], self.wheels["y"]
            for s, e in (("L", 1), ("R", -1)):
                pl["treads" + s], pl["treadsFront" + s], pl["treadsBack" + s] = (self.span[1], y * e, f[1]), (f[0], y * e, f[1]), (r[0], y * e, r[1])
                pl["FX_Bone_Tread_" + s] = (self.span[0], y * e, 2)
            pl["FX_Bone_Dust"] = (r[0] - r[2], 0, 12)
        if muzzle:
            pl["FX_Bone_Muzzle"] = (muzzle, 0, (gun or pivot or t)[2])
        fig = Figure(self.title, "TANKA", place={b: G(p) for b, p in pl.items()})
        tag, made = "~" + self.title, {}
        look = dict(self.look)

        def named(m):
            if m in made:
                return made[m]
            q = m
            if m in KIT:
                q = m + tag
                KIT[m](q, look)
            elif m in self.coats:
                q = coat(m + tag, **{**{a: b for a, b in look.items() if a not in ("camo", "line")}, **self.coats[m]})
            elif m.startswith("mark|"):
                q = coat(m + tag, art=os.path.join(ART, m[5:]), **{a: b for a, b in look.items() if a not in ("camo", "line", "cast", "art")})
            made[m] = q
            return q
        for bone, parts in self.groups.items():
            p = units(join(solid_(parts)), self.k, self.o)
            p.mats = [named(m) for m in p.mats]
            label, on_ = {b: a for a, b in self.BONES.items()}.get(bone, bone), None if bone == "gear" else bone
            mk = np.array([m.startswith("mark|") for m in p.mats])[p.mi]
            for q, l in ((p.keep(~mk), label), (p.keep(mk), label + "_marks")):
                if len(q.v):
                    fig.add(q, l, on_)
        fig.show = {**dict(ground="grass", anim="Tank_IdleA"), **show}
        return fig


# ================================================================ guns (barrel along +x from the origin)
def barrel(L, cal=7.5, steps=None, muzzle="", evac=None, mat="armour", seg=24, brake=None):
    """gun tube from x = 0 to L with a real bore of cal cm. steps = [(x, radius), ...] (default: slim taper); a jump in the radius = two entries with the same x.
    muzzle: "" plain, swell (thick rim), ring (screwed collar), single / double (brake with one or two chambers), pepper (perforated), cone (flash hider). evac = (x, length, radius) fume extractor; brake = (length, radius)"""
    c = cal / 2
    st = steps or [(0, cal * 1.12), (L * .35, cal * 1.05), (L, cal * .80)]
    x1, r1 = st[-1]
    bl, br = brake or {"single": (cal * 2.6, cal * 1.45), "double": (cal * 4.2, cal * 1.4), "pepper": (cal * 4.5, cal * 1.05), "cone": (cal * 3.0, cal * 1.3), "ring": (cal * 1.4, r1 * 1.22), "swell": (cal * 1.1, r1 * 1.14)}.get(muzzle, (0, r1))
    end = L - bl if muzzle in ("single", "double", "cone") else L
    pr = [(r, min(x, end)) for x, r in st if x <= end or x == x1]
    if muzzle == "swell":
        pr = [q for q in pr if q[1] < L - bl * 1.6] + [(r1, L - bl * 1.6), (br, L - bl * .7), (br, L)]
    if muzzle == "ring":
        pr = [q for q in pr if q[1] < L - bl] + [(r1, L - bl), (br, L - bl), (br, L)]
    b = min(.6, (pr[-1][0] - c) * .3)
    re = pr[-1][0]
    pr = pr[:-1] + [(re, end - b), (re - b, end), (c, end)]
    o = [turned(pr, seg, mat, "x", 18), turned([(0, end - cal * 3.2), (c * .98, end - cal * 3.2), (c * .98, end)], 14, "dark", "x").flip()]
    if muzzle in ("single", "double"):
        k = 1 if muzzle == "single" else 2
        for i in range(k):                                      # each chamber: back wall, front wall, bridges above and below, open to the sides
            a, e = end + bl * i / k, end + bl * (i + 1) / k
            w = (e - a) * .26
            if not i:
                o.append(turned([(r1, a - cal * .5), (r1 * 1.12, a - cal * .1), (br * .92, a + w * .5), (br * .92, a + w), (c * 1.1, a + w)], seg, mat, "x"))
            o.append(turned([(c * 1.1, e - w), (br, e - w), (br, e - w * .2), (br - w * .3, e), (c * 1.1, e), (c * 1.1, e - w)], seg, mat, "x"))
            t = np.linspace(-.62, .62, 7)
            for s in (1, -1):
                q = np.concatenate([np.stack([np.sin(t) * br * .97, np.cos(t) * br * .97], 1), np.stack([np.sin(t[::-1]) * br * .74, np.cos(t[::-1]) * br * .74], 1)]) * s
                o.append(slab(q, e - a - w * .9, 0, mat=mat, keep=0).xf(np.array([[0, 0, 1, a + w * .3], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)))
            o.append(turned([(c * 1.25, a + w * .5), (c * 1.25, e - w)], 12, "dark", "x"))
    if muzzle == "pepper":
        o.append(turned([(r1, L - bl - cal * .2), (br, L - bl), (br, L - .3), (br - .3, L), (c, L)], seg, mat, "x"))
        h = turned([(cal * .20, -.4), (cal * .20, .12), (0, .12)], 7, "dark")
        o.append(stamp(h, [seat((L - bl + bl * (i + .8) / 5.6, math.cos(a) * br, math.sin(a) * br), (0, math.cos(a), math.sin(a))) for i in range(5) for a in np.arange(8) * math.pi / 4 + i * .39]))
    if muzzle == "cone":
        o.append(turned([(r1, end - 1), (r1 * 1.1, end), (br, L), (br * .88, L), (c * 1.1, end + 1)], seg, mat, "x"))
    if evac:
        x, l, r = evac
        o.append(turned([(np.interp(x - l / 2, [q[0] for q in st], [q[1] for q in st]), x - l / 2), (r, x - l * .38), (r, x + l * .38), (np.interp(x + l / 2, [q[0] for q in st], [q[1] for q in st]), x + l / 2)], seg, mat, "x"))
    return join(o)


GUNS = {                                                        # real guns: length in front of the mantlet, calibre, profile [(x, radius), ...], muzzle, fume extractor
    "37 sa18": (66, 3.7, [(0, 6.2), (30, 6.2), (30, 4.6), (52, 4.0), (57, 4.0), (57, 5.2), (66, 5.4)], "", None), "37 m6": (158, 3.7, [(0, 6.4), (28, 6.2), (28, 5.0), (62, 4.6), (62, 4.1), (158, 3.0)], "", None),
    "37 skoda": (150, 3.7, [(0, 6.0), (34, 5.8), (34, 4.4), (150, 3.0)], "pepper", None), "40 2pdr": (150, 4.0, [(0, 6.0), (26, 5.6), (26, 4.4), (150, 3.2)], "ring", None), "45 20k": (150, 4.5, [(0, 7.0), (30, 6.6), (30, 4.8), (150, 3.6)], "", None),
    "47 vickers": (98, 4.7, [(0, 6.4), (30, 6.2), (30, 5.2), (98, 4.2)], "swell", None), "47 sa35": (112, 4.7, [(0, 7.4), (30, 7.0), (30, 5.6), (112, 4.2)], "ring", None), "47 type1": (190, 4.7, [(0, 7.0), (45, 6.6), (45, 5.4), (190, 3.8)], "", None),
    "57 type97": (62, 5.7, [(0, 8.4), (24, 8.0), (24, 6.4), (62, 5.6)], "swell", None), "57 6pdr": (225, 5.7, [(0, 9.0), (50, 8.4), (50, 6.8), (225, 4.8)], "ring", None), "75 m3": (172, 7.5, [(0, 9.4), (40, 9.0), (150, 6.6), (172, 6.6)], "", None),
    "75 qf": (205, 7.5, [(0, 9.6), (50, 9.0), (50, 7.4), (205, 6.0)], "single", None), "75 sa35": (92, 7.5, [(0, 10.6), (36, 10.2), (36, 8.8), (92, 7.4)], "swell", None), "75 sa50": (375, 7.5, [(0, 11.0), (60, 10.2), (60, 8.2), (375, 5.8)], "single", None),
    "76 f34": (215, 7.6, [(0, 9.6), (50, 9.0), (50, 7.6), (215, 5.8)], "", None), "76 zis5": (240, 7.6, [(0, 10.0), (70, 9.2), (70, 7.8), (240, 5.8)], "", None), "85 zis": (305, 8.5, [(0, 11.2), (62, 10.6), (62, 9.6), (150, 8.2), (305, 6.8)], "", None),
    "76 d56": (300, 7.6, [(0, 9.8), (60, 9.0), (60, 7.6), (300, 5.6)], "double", (218, 40, 8.6)), "76 l5": (165, 7.6, [(0, 11.0), (46, 10.4), (46, 8.2), (165, 6.4)], "", None), "76 l23": (170, 7.6, [(0, 10.0), (40, 9.4), (40, 7.6), (170, 6.2)], "swell", None),
    "100 d10": (425, 10.0, [(0, 14.0), (70, 13.2), (70, 11.2), (240, 9.6), (425, 8.2)], "ring", None), "105 l7": (440, 10.5, [(0, 14.0), (90, 13.0), (90, 11.8), (440, 8.6)], "", (235, 74, 14.2))}


def gun(kind, k=1.0, **kw):
    """barrel() of a real gun by its name in GUNS; k = a little longer or shorter"""
    L, cal, st, mz, ev = GUNS[kind]
    return barrel(L * k, cal, [(x * k, r) for x, r in st], **{**dict(muzzle=mz, evac=ev and (ev[0] * k, ev[1], ev[2])), **kw})


def snout(stations, seg=28, mat="cast"):
    """cast mantlet or collar along x: stations = [(x, half width, bottom z, top z, boxiness 2-6), ...], ends closed"""
    p = body(stations, seg, mat)
    p.sm[:] = True
    n = len(p.sm)
    p.sm[n - 2:] = False
    return p


def port(r=2.2, ring_=1.0, h=1.0, mat="cast"):
    """round opening in the armour (sight, machine gun) with a raised rim, on z = 0"""
    return turned([(r + ring_, -.5), (r + ring_ * .7, h), (r, h), (r * .95, h * .4)], 16, mat, crisp=50) + turned([(r, h * .5), (0, h * .5)], 12, "dark")


MG = {                                                          # barrel length in front of the box and its radius, jacket (length, radius, kind), muzzle, box (l, w, h), grip, feed
    "m2": dict(L=98, r=1.75, jacket=(21, 3.0, "holes"), muzzle="", box=(56, 8, 14), grip="spade", feed="box", handle=1), "m1919": dict(L=58, r=1.0, jacket=(50, 2.6, "holes"), muzzle="booster", box=(28, 6.5, 15), grip="pistol", feed="box"),
    "dt": dict(L=62, r=1.15, jacket=(0, 0, ""), muzzle="cone", box=(33, 5.5, 8), grip="stock", feed="pan", gas=1), "dshk": dict(L=100, r=2.3, jacket=(52, 3.6, "fins"), muzzle="brake", box=(58, 9, 13), grip="spade", feed="box", gas=1),
    "mg08": dict(L=78, r=1.3, jacket=(72, 5.4, "water"), muzzle="booster", box=(34, 9, 21), grip="spade", feed="belt"), "vickers": dict(L=78, r=1.3, jacket=(72, 5.0, "ribs"), muzzle="booster", box=(34, 8, 18), grip="spade", feed="belt"),
    "hotchkiss": dict(L=72, r=1.6, jacket=(22, 3.6, "fins"), muzzle="", box=(42, 7, 11), grip="pistol", feed="strip", gas=1), "besa": dict(L=64, r=1.5, jacket=(30, 2.6, "fins"), muzzle="cone", box=(38, 7, 12), grip="pistol", feed="box", gas=1),
    "type97": dict(L=62, r=1.2, jacket=(40, 2.4, "fins"), muzzle="", box=(34, 6, 9), grip="stock", feed="mag", gas=1), "bren": dict(L=62, r=1.0, jacket=(0, 0, ""), muzzle="cone", box=(36, 5, 9), grip="stock", feed="mag", gas=1)}


def mg(kind="m2", box=True, mat="gunmetal", feed=None, out=None):
    """machine gun, barrel along +x; the origin lies under the front of its box (pintle). box=False: only the barrel; out = shorter barrel (guns that look out of the armour). kinds: """
    d = MG[kind]
    l, w, h = d["box"]
    L, r, z = d["L"], d["r"], h * .22
    jl, jr, jk = d["jacket"]
    if out:
        jl, L = max(0, jl - (L - out)), out
    o = [turned([(r * 1.25, 0), (r * 1.15, jl), (r, jl + 2), (r * .85, L), (r * .45, L), (r * .45, L - 4), (0, L - 4)], 12, mat, "x")]
    if jk == "holes":
        o.append(turned([(jr, 0), (jr, jl), (r * 1.1, jl)], 14, mat, "x"))
        a = np.arange(6) * math.pi / 3
        g = turned([(jr * .36, .06), (0, .06)], 7, "dark")
        o.append(stamp(g, [seat((x, math.cos(b) * jr, math.sin(b) * jr), (0, math.cos(b), math.sin(b))) for i, x in enumerate(np.arange(jr * 1.2, jl - jr * .6, jr * 1.35)) for b in a + (i % 2) * .52]))
    elif jk == "fins":
        o.append(turned([q for x in np.arange(0, jl, jl / 13) for q in ((jr, x), (jr, x + jl / 26), (jr * .72, x + jl / 26), (jr * .72, x + jl / 13))], 12, mat, "x"))
    elif jk == "water":
        o.append(turned([(jr * .8, 0), (jr, 1), (jr, jl - 3), (jr * 1.08, jl - 3), (jr * 1.08, jl), (jr * .3, jl)], 20, mat, "x") + turned([(1.4, 0), (1.4, 2.4), (0, 2.4)], 8, mat).move(jl * .8, 0, jr - .4) + turned([(1.2, 0), (1.2, 2.2), (0, 2.2)], 8, mat).rot("x", 90).move(jl - 5, -jr + .4, -1))
    elif jk == "ribs":
        o.append(turned([q for x in np.arange(0, jl, jl / 16) for q in ((jr * .93, x), (jr, x + jl / 40), (jr, x + jl / 26), (jr * .93, x + jl / 18))] + [(jr * .93, jl), (jr * .3, jl)], 18, mat, "x", 60))
    if d["muzzle"] == "booster":
        o.append(turned([(r * 1.2, L - 8), (r * 2.1, L - 6), (r * 2.1, L - 1), (r * 1.5, L), (r * .8, L), (r * .8, L - 3), (0, L - 3)], 12, mat, "x"))
    elif d["muzzle"] == "cone":
        o.append(turned([(r, L - 9), (r * 1.2, L - 8), (r * 2.0, L + 1), (r * 1.7, L + 1), (r * .9, L - 5), (0, L - 5)], 12, mat, "x"))
    elif d["muzzle"] == "brake":
        o.append(turned([(r, L - 12), (r * 1.7, L - 11), (r * 1.7, L - 7), (r * 1.2, L - 7), (r * 1.2, L - 4), (r * 2.1, L - 4), (r * 2.1, L), (r * .8, L), (0, L - 2)], 12, mat, "x"))
    if d.get("gas"):
        o.append(tube([(0, 0, -r * 2.4), (L * .55, 0, -r * 2.4)], r * .75, 8, mat) + block(2.2, 1.8, r * 3, 0, mat=mat, back=True).move(L * .55, 0, -r * 3))
    if box:
        o.append(block(l, w * .82, h * .72, .5, mat=mat, back=True).move(-l / 2, 0, -h * .5))
        o.append(block(l * .72, w * .9, h * .24, .8, mat=mat).move(-l * .42, 0, h * .2))
        o += [stamp(bolt(.6, "rivet", mat).rot("x", -90), [(-l * x, w * .41, v * h) for x in (.12, .3, .5, .7, .88) for v in (-.36, .06)]), stamp(bolt(.6, "rivet", mat).rot("x", 90), [(-l * x, -w * .41, v * h) for x in (.12, .3, .5, .7, .88) for v in (-.36, .06)])]
        o.append(tube([(-l * .5, -w * .4, h * .05), (-l * .5, -w * .95, h * .05)], .8, 7, mat))                       # cocking handle
        o.append(block(1.0, .5, 3.2, 0, (.6, 1), mat).move(L - 5 if d["muzzle"] != "booster" else jl * .92, 0, r if not jl > L * .6 else jr) + block(.6, 3.0, 4.5, 0, mat=mat).move(-l * .8, 0, h * .44))   # sights
        if d["grip"] == "spade":
            o += [pipe([(-l, s * w * .28, h * .16), (-l - 7, s * w * .5, h * .16), (-l - 7, s * w * .5, -h * .42), (-l, s * w * .28, -h * .42)], .75, 2, 6, mat) for s in (-1, 1)]
            o += [turned([(0, 0), (1.5, 0), (1.5, h * .42), (0, h * .42)], 9, "ash").move(-l - 7, s * w * .5, -h * .34) for s in (-1, 1)]
        else:
            o.append(prism(np.array([(-l * .86, -h * .5), (-l * .70, -h * .5), (-l * .82, -h * .5 - 10), (-l * .98, -h * .5 - 9.5)]), -1.5, 1.5, .5, "ash", 0))
        if d["grip"] == "stock":
            o.append(pipe([(-l, 0, 0), (-l - 14, 0, -1), (-l - 14, 0, -8)], 1.1, 2, 7, mat))
        f = feed or d["feed"]
        if f == "box":
            b = 1.7 if kind == "m2" or kind == "dshk" else 1.25
            o.append(block(18 * b * .8, 7 * b, 12 * b, .5, mat="armour", back=True).move(-l * .25, w * .5 + 4 * b, -9 * b))
            o.append(block(18 * b * .82, 7.4 * b, .9, .3, mat="armour").move(-l * .25, w * .5 + 4 * b, 3 * b))
            o.append(sweep(path([(-l * .25, w * .5 + 4 * b, 3 * b + .6), (-l * .25, w * .5 + 2 * b, 3 * b + 2.4), (-l * .25, w * .3, h * .16)], 6), [(-3 * b, -.5), (3 * b, -.5), (3 * b, .5), (-3 * b, .5)], "shell", up=(0, 0, 1)))
        elif f == "pan":
            o.append(turned([(9.2, 0), (9.2, 4.6), (7.5, 5.4), (0, 5.4)], 22, mat).move(-l * .30, 0, h * .3) + turned([(9.6, 1), (9.6, 1.8)], 22, mat).move(-l * .30, 0, h * .3))
        elif f == "mag":
            o.append(prism(np.array([(-l * .42, 0), (-l * .18, 0), (-l * .06, 15), (-l * .30, 17)]) + (0, h * .38), -1.4, 1.4, .4, mat, 0))
        elif f == "belt":
            o.append(sweep(path([(-l * .3, w * .4, h * .1), (-l * .3, w * 1.2, h * .05), (-l * .3, w * 1.6, -h * .5), (-l * .3, w * 1.5, -h * 1.1)], 10), [(-3, -.6), (3, -.6), (3, .6), (-3, .6)], "strap", up=(1, 0, 0)))
        elif f == "strip":
            o.append(block(6, 24, .5, 0, mat="shell").move(-l * .3, w * .5 + 10, h * .12))
    return join(o).move(0, 0, z)


mg.__doc__ += " ".join(MG)


def ball_mount(r=13, kind="m1919", out=26, mat="cast", hood=True, z=0.0):
    """hull machine gun in a ball: dome on a collar, on the plane z = 0; the gun points along +z and turns with M"""
    o = [turned([(r * 1.42, 0), (r * 1.35, r * .16), (r * 1.12, r * .26), (r * 1.02, r * .3)], 28, mat, crisp=60), turned([(r, 0), (r * .98, r * .32), (r * .80, r * .66), (r * .5, r * .88), (r * .3, r * .95), (r * .3, r * .7), (0, r * .7)], 28, mat, crisp=60)]
    o.append(mg(kind, False, out=out + r * .4).move(r * .3, 0, -MG[kind]["box"][2] * .22).rot("y", -90))
    if hood:
        o.append(turned([(r * .46, r * .7), (r * .46, r * 1.05), (r * .34, r * 1.05), (r * .34, r * .8)], 16, mat))
    return join(o)


# ================================================================ hatches, optics, turret fittings (standing on z = 0, x forward / up)
def well(r=26, depth=45, o=None, mat="inside", floor="dark"):
    """what one sees through an open hatch: a light wall that falls into the dark, below z = 0"""
    o = circle(r, 28) if o is None else ccw(clean(o))
    P = np.array([np.c_[o, np.full(len(o), z)] for z in (0, -depth * .3, -depth)])
    p = grid(P, wrap=True, mat=mat, flip=True)
    p.at["tint"] = np.repeat(np.interp(p.v[:, 2], [-depth, -depth * .5, 0], [-.97, -.75, -.25])[:, None], 3, 1)
    return p + Part(P[-1], [tuple(range(len(o)))], mat=floor)


def pit(part, o, M, depth=45, mat="inside"):
    """an opening with the outline o cut into a closed body (cast turret, made with floor=True) at the place M, with the inside seen through it"""
    o = ccw(clean(np.asarray(o, float)))
    return part.cut(slab(o, depth + 25, 0, keep=0, mat=part.mats[0]).move(0, 0, -depth).xf(M)) + well(depth=depth - 1, o=inset(o, .25), mat=mat).xf(M)


def project(part, P, d=(0, 0, -1), step=4.0, closed=False, lift=0.0):
    """a line of points laid on a surface along d -> points on it, step apart"""
    P = spaced(P, step, 0, closed)
    d = np.asarray(d, float) / np.linalg.norm(d)
    out = [on(part, p, d)[:3, 3] - d * lift for p in P]
    return np.array(out + out[:1] if closed else out)


def seam(part, P, d=(0, 0, -1), r=.9, step=4.0, closed=False, mat="weld"):
    """welding bead laid on a cast or bent surface: the line P is projected along d"""
    Q = project(part, P, d, step, closed)
    k = r * np.random.default_rng(len(Q)).uniform(.85, 1.12, len(Q))
    return tube(Q, k, 6, mat)


def wrap(part, art, c, z, h, a0=0, a1=360, lift=.22):
    """a painted band round a turret (the picture is stretched along it): c = (x, y) of its middle, z = middle height, h = height, from the angle a0 to a1 (0 = front, 90 = left)"""
    T, V = tree(part), []
    A = np.radians(np.linspace(a0, a1, max(3, int(abs(a1 - a0) / 1.6))))
    nv = max(2, int(h / 5))
    for a in A:
        d = np.array([math.cos(a), math.sin(a), 0])
        for k in range(nv + 1):
            q, n, _, _ = T.ray_cast(Vector(np.array([c[0], c[1], z - h / 2 + h * k / nv]) + d * 600), Vector(-d))
            V.append(np.array(q) + np.array(n) * lift if q is not None else np.full(3, np.nan))
    V = np.array(V).reshape(len(A), nv + 1, 3)
    L = np.concatenate([[0], np.cumsum(np.nan_to_num(np.linalg.norm(np.diff(V[:, nv // 2], axis=0), axis=1)))])
    uv = np.stack(np.meshgrid(L / max(L[-1], 1e-6), np.linspace(0, 1, nv + 1), indexing="ij"), -1)
    p = grid(V, mat="mark|" + os.path.basename(art.file), uv=uv)
    p = p.keep(~np.isnan(p.centers()).any(1)) if np.isnan(V).any() else p
    n = p.normals()
    return p if (n * (p.v - (c[0], c[1], z))).sum() > 0 else p.flip()


def lid(o, t=2.2, kind="flat", mat="armour", handle_=(0, 0), pad=True, latch=True, dome=2.0, turn=0.0):
    """hatch lid lying shut, outer face up, underside at z = 0 with padding and latch (seen when it is open). o = outline (cm); kind flat, dome (pressed) or ribbed; handle_ = its place or None"""
    o = ccw(clean(o))
    out = [slab(o, t, .6, mat=mat, keep=2.0)]
    c = o.mean(0)
    s = np.ptp(o, axis=0)
    if kind == "dome":
        S = [np.c_[c + (o - c) * k, np.full(len(o), t + dome * (1 - k ** 2.4) - .1)] for k in (.90, .80, .62, .35, .08)]
        out.append(grid(np.array(S), wrap=True, mat=mat) + Part(S[-1], [tuple(range(len(o)))], mat=mat))
    if kind == "ribbed":
        out.append(slab(c + (o - c) * .74, 1.0, .5, mat=mat, back=False, keep=0).move(0, 0, t - .05))
    if handle_ is not None:
        h = handle(min(13, s.min() * .4), 4.0, .75, mat).rot("z", turn).move(c[0] + handle_[0], c[1] + handle_[1], t + (dome * .9 if kind == "dome" else .95 if kind == "ribbed" else 0) - .05)
        out.append(h)
    if pad:
        out.append(slab(c + (o - c) * .80, 1.6, .7, mat="pad", back=False, keep=0).xf(np.diag([1, -1, -1, 1.0])).move(0, 2 * c[1], 0))
    if latch:
        out.append((turned([(2.6, 0), (2.4, 1.6), (0, 1.6)], 12, "steelworn") + pipe([(0, 0, 1.2), (0, 0, 3.0), (s[0] * .22, 0, 3.4)], .7, 1, 6, "steelworn")).xf(np.diag([1, -1, -1, 1.0])).move(c[0] + s[0] * .18, c[1], -1.5))
    return join(out)


def split(o, gap=.8, axis=0):
    """two halves of an outline cut along the line x (axis 0) or y (axis 1) = 0: left (+) and right (-)"""
    o = ccw(clean(o))
    out = []
    for s in (1, -1):
        q = []
        for a, b in zip(o, np.roll(o, -1, 0)):
            fa, fb = a[1 - axis] * s - gap / 2, b[1 - axis] * s - gap / 2
            if fa >= 0:
                q.append(a)
            if fa * fb < 0:
                q.append(a + (b - a) * fa / (fa - fb))
        out.append(np.array(q))
    return out


def slit(w=14, h=1.6, frame=3.0, t=2.0, mat="armour", glass=False):
    """vision slit on z = 0: raised frame with a dark slot across y"""
    o = [slab(rounded(rect(h + 2 * frame, w + 2 * frame), frame * .6, 3), t, .5, [rect(h, w)], mat, keep=0, back=False), slab(rect(h + 1, w + 1), .2, 0, mat="optic" if glass else "dark", keep=0, back=False).move(0, 0, .1 if not glass else t * .3)]
    return join(o)


def visor(w=28, h=16, t=2.5, slot=True, hinges="up", mat="armour", bolts_=True):
    """flap over a vision opening, on z = 0: hinged above (up) or below (down), with a slot"""
    o = [slab(rounded(rect(h, w), 1.8, 3), t, .7, mat=mat, keep=2, back=False)]
    if slot:
        o += [slab(rounded(rect(3.4, w * .66), 1.2, 2), 1.0, .4, mat=mat, back=False, keep=0).move(-h * .02, 0, t - .1), slab(rect(1.1, w * .54), .1, 0, mat="dark", back=False, keep=0).move(-h * .02, 0, t + .9)]
    s = {"up": 1, "down": -1}.get(hinges, 0)
    if s:
        o += [stamp(hinge(w * .2, 1.2, 4.5, 3, mat), [seat((s * (h / 2 + .4), y * w, t * .5), (0, 0, 1)) for y in (-.3, .3)])]
    if bolts_:
        o.append(stamp(bolt(.9, "rivet", mat), [(x * h * .36 * (1 if not s else -s), y * w * .40, t) for x in ((1,) if s else (1, -1)) for y in (-1, 1)]))
    return join(o)


def periscope(kind="mk4", mat="armour"):
    """turning periscope on a roof, looking along +x. kinds: mk4 (round base, hood; T-34, T-54, British), m6 (box with rounded lid; American), block (fixed prism block)"""
    if kind == "mk4":
        o = [turned([(8.2, 0), (8.0, 1.2), (6.6, 1.7), (6.2, 2.4), (0, 2.4)], 22, mat), prism(rounded([(-3.6, 2), (4.2, 2), (4.2, 8.8), (2.4, 10.6), (-3.6, 10.0)], 1.0, 2), -5.6, 5.6, .6, mat, 0)]
        o.append(slab(rect(4.6, 8.4), .3, 0, mat="optic", back=False, keep=0).xf(seat((4.2, 0, 6.2), (1, 0, 0))))
    elif kind == "m6":
        o = [turned([(9.5, 0), (9.2, 1.4), (7.6, 1.9), (0, 1.9)], 22, mat), prism(rounded([(-5, 1.6), (5, 1.6), (5, 6.4), (3.4, 8.2), (-3.4, 8.2), (-5, 6.4)], .8, 2), -7.4, 7.4, .6, mat, 0)]
        o.append(slab(rect(3.4, 11.5), .3, 0, mat="optic", back=False, keep=0).xf(seat((5.0, 0, 4.5), (1, 0, 0))))
    else:
        o = [prism(rounded([(-5, 0), (6, 0), (6, 4.6), (4, 6.6), (-5, 5.0)], .8, 2), -8, 8, .6, mat, 0), slab(rect(3.2, 13), .3, 0, mat="optic", back=False, keep=0).xf(seat((6.0, 0, 2.8), (1, 0, 0)))]
    return join(o)


def cupola(r=42, h=25, slits=5, kind="drum", r_top=None, hole=None, mat="cast", slit_w=17, slit_z=.55, a0=0.0, flange=5.0, nb=14, top=1.5):
    """commander's cupola on z = 0. kind: drum (T-34-85: cylinder with slits), blocks (American: glass blocks in armoured frames), scopes (low ring with periscopes: T-54), dome (mushroom lid: Renault), plain. hole = radius of the hatch opening"""
    rt = r_top or r * .94
    hole = hole if hole is not None else rt * .72
    o = []
    if flange:
        o += [turned([(r + flange, 0), (r + flange, 1.6), (r + .5, 2.2)], 40, mat), bolts(around(r + flange * .55, nb, 1.7), 1.2, "hex", mat)]
    if kind == "dome":
        o += [turned([(r, 0), (r, h * .5), (r * 1.02, h * .52)], 36, mat), turned([(r * 1.02, h * .46), (r * 1.26, h * .42), (r * 1.28, h * .5), (r * 1.12, h * .80), (r * .75, h * .97), (0, h * 1.03)], 36, mat, crisp=50)]
        for a in np.arange(slits) * 2 * np.pi / max(1, slits) + math.radians(a0):
            o.append(slab(rect(1.4, slit_w), .3, 0, mat="dark", back=False, keep=0).xf(seat((math.cos(a) * r, math.sin(a) * r, h * .3), (math.cos(a), math.sin(a), 0))))
        return join(o)
    o.append(turned([(r, 0), (r * .5 + rt * .5, h * .5), (rt, h - 1.6), (rt - 1.6, h), (hole, h), (hole, h - 4)], 44, mat, crisp=40))
    for a in np.arange(slits) * 2 * np.pi / max(1, slits) + math.radians(a0):
        c, s = math.cos(a), math.sin(a)
        rr = r + (rt - r) * slit_z
        if kind == "drum":
            q = slab(rounded(rect(8.5, slit_w + 7), 2.2, 3), 1.8, .6, [rounded(rect(1.7, slit_w), .7, 2)], mat, back=False, keep=0) + slab(rect(2.6, slit_w + 1), .1, 0, mat="optic", back=False, keep=0).move(0, 0, .9)
            q.v[:, 2] -= q.v[:, 1] ** 2 / (2 * rr) - .3             # bent round the drum
            o.append(q.xf(seat((c * rr, s * rr, h * slit_z), (c, s, 0))))
        elif kind == "blocks":
            q = prism(rounded([(-3, 0), (6.4, 0), (6.4, 3), (4.8, 8.4), (-6, 8.4)], .8, 2), -slit_w / 2 - 2.5, slit_w / 2 + 2.5, .8, mat, 0) + slab(rect(5.0, slit_w), .3, 0, mat="optic", back=False, keep=0).xf(seat((6.0, 0, 5.2), (.96, 0, .28)))
            o.append(q.rot("z", math.degrees(a)).move(c * (rr - 3), s * (rr - 3), h * slit_z - 4))
        elif kind == "scopes":
            o.append(prism(rounded([(-4, -1), (3.5, -1), (3.5, 2.6), (1.5, 4.4), (-4, 3.6)], .6, 2), -slit_w / 2, slit_w / 2, .5, mat, 0).rot("z", math.degrees(a)).move(c * (hole + (rt - hole) * .55), s * (hole + (rt - hole) * .55), h) + slab(rect(1.8, slit_w * .8), .3, 0, mat="optic", back=False, keep=0).xf(seat((3.5, 0, 1.2), (1, 0, 0))).rot("z", math.degrees(a)).move(c * (hole + (rt - hole) * .55), s * (hole + (rt - hole) * .55), h))
    if top:
        o.append(turned([(hole + 4.5, h - .1), (hole + 4.2, h + top), (hole, h + top), (hole, h - 2)], 40, "armour", crisp=40))
    return join(o)


def turret_ring(r=80, z=0.0, gap=2.0, nb=40):
    """what is seen when a turret is blown off its ring: -> (part for the hull, part for the turret), both round the ring centre at height z"""
    a = turned([(r + 5, z - .5), (r + 5, z + gap * .8), (r + 1, z + gap), (r - 2, z + gap), (r - 2, z + .3), (0, z + .3)], 56, "cast")
    a.mi[-1:] = 0
    a = a + bolts(around(r + 2.6, nb, z + gap * .9), 1.1, "hex", "cast") + slab(circle(r - 2.2, 40), .4, 0, mat="dark", keep=0, back=False).move(0, 0, z + .2)
    b = slab(circle(r - 1, 48), 2, 0, mat="dark", keep=0).xf(np.diag([1, -1, -1, 1.0])).move(0, 0, z + gap + 2)
    return a, b + stamp(block(10, 14, 6, .5, mat="inside", back=True), [(r * .4, r * .3, z + gap + 1), (r * .2, -r * .4, z + gap + 1), (-r * .5, 0, z + gap + 1)])


def bulge(P, w, r=8, n=4, mat="cast", ends=1.0):
    """casting that runs across the vehicle: closed side view outline P (x, z) drawn out to the width w, its ends rounded by r"""
    P = clean(ccw(P))
    S = []
    for t in np.linspace(0, 90, n + 1):
        a = math.radians(t)
        S.append(np.insert(inset(P, r * ends * (1 - math.sin(a))), 1, w / 2 - r * (1 - math.cos(a)), 1))
    S = [q * (1, -1, 1) for q in S] + S[::-1]
    p = grid(np.array(S), wrap=True, mat=mat, caps=True)
    return p if (p.normals() * (p.v - p.v.mean(0))).sum() > 0 else p.flip()


def mushroom(r=14, h=9, mat="cast", nb=0):
    """ventilator dome"""
    return turned([(r * .72, 0), (r * .72, h * .30), (r, h * .34), (r * .98, h * .5), (r * .78, h * .80), (r * .4, h * .96), (0, h)], 26, mat, crisp=50) + (bolts(around(r * .55, nb, h * .9), 1, "flat", mat) if nb else join([]))


def aerial(h=130, base=11, r=.35, bend=6, mat="gunmetal", spring_=True):
    """radio aerial: insulated foot with spring, whip bending back"""
    z = np.linspace(0, 1, 8)
    P = np.stack([-bend * z ** 2, 0 * z, base + (h - base) * z], 1)
    return join([turned([(4.2, 0), (4.0, 1.2), (2.4, 1.6), (2.0, base * .45), (1.5, base * .5)], 12, "armour"), (spring(1.3, base * .5, .35, 5, mat, 5) if spring_ else turned([(1.3, 0), (1.0, base * .5), (0, base * .5)], 8, "rubber")).move(0, 0, base * .5), tube(P, r * (1.5 - z), 5, mat)])


def headlight(r=8.5, guard=True, stalk=9, mat="armour", hood=False, depth=1.0):
    """lamp on a stalk looking along +x, with a guard of bent rods. hood = blackout cover with a slot"""
    z = stalk + r * .5
    o = [turned([(0, -r * 1.05 * depth), (r * .5, -r * 1.0 * depth), (r * .85, -r * .55 * depth), (r, -1.0), (r * 1.06, -.4), (r * 1.06, 1.2), (r * .94, 1.4), (r * .92, .6)], 22, mat, "x", 40).move(0, 0, z), turned([(r * .93, .5), (r * .6, 1.3), (0, 1.7)], 20, "lens" if not hood else mat, "x").move(0, 0, z), turned([(2.6, 0), (2.4, 1), (1.3, 1.4), (1.2, z - r * .8)], 10, mat)]
    if hood:
        o += [block(1.4, r * 1.1, 1.0, .3, mat="dark").rot("y", 90).move(1.4, 0, z), prism([(1, z + 1.2), (5, z + .6), (5, z + 1.2), (1, z + 2.4)], -r * .7, r * .7, .2, mat, 0)]
    if guard:
        k = r * 1.75
        o += [pipe([(-r * .4, s * k, 0), (-r * .2, s * k, z + r * .7), (r * 1.25, s * k * .62, z + r * .7), (r * 1.7, s * k * .62, 0)], .85, r * .6, 5, mat, 3) for s in (-1, 1)]
        o.append(pipe([(r * .95, -k * .7, z + r * .62), (r * 1.0, 0, z + r * 1.35), (r * .95, k * .7, z + r * .62)], .85, r, 5, mat, 4))
    return join(o)


def taillight(mat="armour"):
    return block(5, 9, 5, .8, mat=mat) + turned([(1.6, 0), (1.5, .8), (0, 1.0)], 10, "redlens").move(0, 2, 5) + turned([(1.2, 0), (1.1, .5), (0, .7)], 8, "optic").move(0, -2.2, 5)


# ================================================================ stowage and tools (lying on z = 0 along x)
def shovel(l=105, mat="tool", wood="ash"):
    b = Part(np.array([(0, -9, 1.2), (3, -11, 1.0), (22, -10, 2.0), (30, -2, 1.8), (30, 2, 1.8), (22, 10, 2.0), (3, 11, 1.0), (0, 9, 1.2), (12, 0, .2), (1, 0, 1.6), (27, 0, .9)]), [(9, 8, 1, 0), (8, 2, 1), (8, 10, 2), (10, 3, 2), (10, 4, 3), (10, 5, 4), (8, 5, 10), (8, 6, 5), (9, 7, 6, 8)], mat=mat).flip().solid(.5, 0)
    return b.scale((-1, 1, 1)).move(-l * .5 + 30, 0, 0) + tube([(-l * .5 + 28, 0, 1.4), (-l * .5 + 44, 0, 3.0)], [1.7, 2.0], 8, mat) + tube(path([(-l * .5 + 42, 0, 2.9), (0, 0, 2.6), (l * .5 - 9, 0, 2.4)], 5), 1.75, 8, wood) + pipe([(l * .5 - 9, 0, 2.4), (l * .5 - 1, -5.5, 2.4), (l * .5, 5.5, 2.4), (l * .5 - 9, 0, 2.4)], 1.1, 2, 6, wood)


def axe(l=88, mat="tool", wood="ash", head=1.0):
    h = np.array([(-3.4, -3.4), (3.2, -2.8), (4.8, 4), (7.2, 13), (-7.0, 14), (-4.6, 4)]) * head
    return slab(rounded(h, .8, 2), 3.0, .9, mat=mat, keep=0).move(-l * .5 + 6, 0, .4) + tube(path([(-l * .5, 0, 2), (0, .8, 2), (l * .34, -.6, 2), (l * .5, 1.8, 2)], 8), [1.6, 1.6, 1.7, 1.8, 1.8, 1.8, 1.9, 2.3], 8, wood, ry=1.3)


def pick(l=92, mat="tool", wood="ash"):
    t = np.linspace(-1, 1, 9)
    return tube(np.stack([-l * .5 + 5 + 7 * t ** 2, t * 30, 0 * t + 2.2], 1), 2.4 * (1 - .72 * np.abs(t)) + .3, 6, mat) + tube([(-l * .5, 0, 2.2), (l * .5, 0, 2.2)], [2.5, 1.7], 8, wood)


def crowbar(l=130, r=1.4, mat="tool"):
    return pipe([(-l * .5 - 1, 0, 6), (-l * .5 + 5, 0, r), (l * .5, 0, r)], r, 5, 7, mat)


def sledge(l=80, mat="tool", wood="ash"):
    return turned([(0, 0), (3.2, 0), (3.9, 1.4), (3.9, 13.6), (3.2, 15), (0, 15)], 8, mat, "y").move(-l * .5 + 5, -7.5, 3.9) + tube([(-l * .5, 0, 3.4), (l * .5, 0, 2)], [1.6, 1.8], 8, wood)


def saw(l=110, wood="ash"):
    """two-man saw in its wooden sheath"""
    return slab(rounded([(-l / 2, -6), (l / 2, -6), (l / 2, 4), (0, 8), (-l / 2, 4)], 1, 2), 2.4, .4, mat=wood, keep=0) + stamp(turned([(1.6, 0), (1.5, 12), (0, 12)], 8, wood), [(-l / 2 - 1, -4, 1), (l / 2 + 1, -4, 1)]).rot("x", 0) + stamp(block(3, 14.5, .5, 0, mat="strap"), [(x * l, 0, 2.3) for x in (-.3, .3)])


def wrench(l=40, mat="tool"):
    return slab(rounded([(-l / 2, -2.8), (-l / 2 + 7, -4), (-l / 2 + 9, -1.6), (l / 2 - 8, -1.3), (l / 2 - 6, -3), (l / 2, -2), (l / 2 - 3, 0), (l / 2, 2), (l / 2 - 6, 3), (l / 2 - 8, 1.3), (-l / 2 + 9, 1.6), (-l / 2 + 7, 4), (-l / 2, 2.8), (-l / 2 + 4, 0)], .4, 1), 1.4, .3, mat=mat, keep=0)


def extinguisher(l=42, r=6.5, mat="armour"):
    return turned([(0, 0), (r * .8, 1), (r, 4), (r, l - 8), (r * .6, l - 3), (1.8, l - 1), (1.8, l + 3), (0, l + 3)], 18, mat, "x", 50).move(-l / 2, 0, r + 1) + stamp(turned([(r + .5, 0), (r + .5, 2.4)], 18, mat, "x"), [(-l * .25, 0, r + 1), (l * .2, 0, r + 1)]) + block(l * .6, r, 1.2, 0, mat=mat)


def jack(h=52, mat="tool"):
    return block(15, 17, 4, .8, mat=mat) + turned([(5.5, 3), (4.6, 10), (4.2, h * .72), (3.0, h * .74), (2.4, h), (4.4, h + .5), (4.4, h + 2.5), (0, h + 2.5)], 14, mat) + pipe([(0, 4, h * .3), (0, 14, h * .3), (0, 14, h * .62)], 1.0, 3, 6, mat)


def strap(w=5, l=20, h=3, mat="strap", buckle=True):
    """leather or web strap over something h high and l wide across y"""
    p = sheet([(-l / 2, 0), (-l / 2 * .93, h), (l / 2 * .93, h), (l / 2, 0)], -w / 2, w / 2, .4, .1, mat).rot("z", 90)
    return p + (slab(rect(w * .9, w * 1.3), .5, .2, [rect(w * .5, w * .9)], "steelworn", keep=0).move(0, 0, h + .4) if buckle else join([]))


def jerrycan(mat="armour", kind="us"):
    """fuel can 47 cm high standing on z = 0, narrow side along x"""
    o = rounded(rect(16.5, 34), 3.6, 3)
    p = cast([(0, o, 0), (2.5, o * 1.0, 0), (38, o, 0), (43, rounded(rect(14.5, 29), 3, 3), 0)], 0, 0, 0, 0, 0, mat, True, True)
    x = np.array([(-6, -12), (6, 12)])
    cr = [prism(np.array([(-1.0, 8), (1.0, 8), (1.0, 34), (-1.0, 34)]), -.6, .6, .3, mat, 0)]
    e = [tube([(s * 8.2, -11 * q, 9), (s * 8.2, 11 * q, 33)], 1.1, 6, mat) for s in (-1, 1) for q in (-1, 1)]
    h = [pipe([(y, -9, 42), (y, -7, 47.5), (y, 7, 47.5), (y, 9, 42)], .9, 2, 6, mat) for y in (-4, 0, 4)]
    return join([p] + e + h + [turned([(2.8, 0), (2.8, 3.4), (3.4, 3.4), (3.4, 5), (0, 5)], 12, mat).move(0, 13.5, 42), tube([(0, -17.2, 4), (0, -17.2, 38)], .5, 5, mat), tube([(0, 17.2, 4), (0, 17.2, 38)], .5, 5, mat)])


def fuel_drum(l=105, r=19, mat="armour", straps=2):
    """cylindrical outside tank lying along x, axis at height r"""
    p = turned([(0, 0), (r * .90, 0), (r * .90, 1.4), (r, 1.4), (r, 3), (r * .985, 3.4), (r * .985, l - 3.4), (r, l - 3), (r, l - 1.4), (r * .90, l - 1.4), (r * .90, l), (0, l)], 32, mat, "x", 20).move(-l / 2, 0, r)
    o = [p, turned([(3.2, 0), (3.0, 2.4), (0, 2.8)], 12, mat).move(l * .3, 0, 2 * r - .4), handle(12, 4, .7, mat).rot("z", 90).move(-l * .05, 0, 2 * r - .3)]
    for x in np.linspace(-.27, .27, straps):
        o.append(turned([(r + .1, -2.2), (r + .6, -2.2), (r + .6, 2.2), (r + .1, 2.2)], 32, mat, "x").move(x * l, 0, r) + block(6, r * 1.5, r * .55, .5, (1, .8), mat).move(x * l, 0, -1))
        o.append(bolt(1.2, "nut", mat).rot("x", -80).move(x * l, r * .98, r * 1.1))
    return join(o)


def box_(l=70, w=28, h=24, mat="armour", lid_=True, ribs=0, latches=2, wood=False):
    """stowage box or ammunition crate"""
    if wood:
        o = [block(l, w, h, .5, mat=mat, back=True)] + [block(2, w + 1.6, h + 1, .3, mat=mat).move(x * l, 0, 0) for x in (-.42, .42)] + [stamp(bolt(.5, "flat", "tool").rot("x", s * -90), [(x * l, s * (w / 2 + .7), z * h) for x in (-.42, .42) for z in (.2, .8)]) for s in (-1, 1)]
        return join(o + [pipe([(s * (l / 2), -6, h * .6), (s * (l / 2 + 3), -5, h * .55), (s * (l / 2 + 3), 5, h * .55), (s * (l / 2), 6, h * .6)], .8, 2, 6, "rope") for s in (-1, 1)])
    o = [block(l, w, h, .8, mat=mat, back=True)]
    if lid_:
        o.append(block(l + 1.6, w + 1.6, 3.0, .8, mat=mat).move(0, 0, h - .9))
        o += [(block(5.5, 3.4, .8, .2, mat=mat) + turned([(1, 0), (1, 1.6), (0, 1.6)], 8, "steelworn").move(-1.6, 0, 0)).xf(seat((x * l, w / 2 + .7, h - 4), (0, 1, 0))) for x in np.linspace(-.28, .28, latches)]
        o += [hinge(7, .9, 3, 3, mat).rot("z", 90).move(x * l, -w * .36, h + 2) for x in (-.3, .3)]
    if ribs:
        o += [block(h * .7, 1.6, .8, .3, mat=mat).xf(seat((x * l, w / 2, h * .45), (0, 1, 0))) for x in np.linspace(-.4, .4, ribs)]
    return join(o)


def roll(l=90, r=9, mat="tarp", straps=2, sm=None, seed=0):
    """rolled tarpaulin, blanket or tent along x, resting on z = 0, tied with straps"""
    rng = np.random.default_rng(seed)
    x, a = np.linspace(-l / 2, l / 2, 20), np.linspace(0, 2 * np.pi, 18, endpoint=False)
    tie = np.linspace(-.3, .3, straps) * l
    for q in tie:                                               # a ring of points right under every strap
        x[np.abs(x - q).argmin()] = q
    P = []
    ph = rng.random(6) * 6.3
    for q in x:
        k = 1 - .17 * np.exp(-((q - tie) / 3.2) ** 2).sum() if straps else 1
        e = min(1, (l / 2 - abs(q)) / 2.5 + .82)
        rr = r * k * e * (1 + .035 * np.sin(3 * a + ph[0] + q * .11) + .03 * np.sin(5 * a + ph[1] - q * .07) + .02 * np.sin(9 * a + ph[2] + q * .3))
        P.append(np.stack([np.full(len(a), q), np.cos(a) * rr, np.maximum(np.sin(a) * rr, -r * .86) + r * .86], 1))
    o = [grid(np.array(P), wrap=True, mat=mat)]
    for s in (0, -1):                                           # wound ends
        c = P[s].mean(0)
        t = np.linspace(0, 5.2 * np.pi, 34)
        R = r * .80 * (1 - t / (5.6 * np.pi))
        d = 1 if s else -1
        S = np.stack([np.full(len(t), c[0] + d * .1), c[1] + np.cos(t) * R, c[2] + np.sin(t) * R], 1)
        o += [Part(P[s], [tuple(range(len(a)))[::-1 if not s else 1]], mat=mat, smooth=False), tube(S, r * .045 + .15, 3, mat)]
    for q in tie:
        b = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        o.append(sweep(np.stack([np.full(20, q), np.cos(b) * r * .87, np.maximum(np.sin(b) * r * .87, -r * .80) + r * .86], 1), [(-.25, -1.6), (.25, -1.6), (.25, 1.6), (-.25, 1.6)], sm or "hide", closed=True, up=(1, 0, 0)))
        o.append(slab(rect(3.6, 4.4), .6, .2, [rect(1.6, 2.6)], "steelworn", keep=0).move(q, 0, r * 1.75))
    return join(o)


def pack(l=30, w=16, h=34, mat="tarp", seed=0, flap=True, straps=2):
    """soft bag or rucksack standing on z = 0, front towards +y; soft folds from the seed"""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    ph = rng.random(8) * 6.3
    S = []
    for z, k in zip((0, .03, .10, .25, .45, .65, .82, .93, .985, 1.0), (.80, .92, 1.0, 1.06, 1.08, 1.04, .98, .88, .70, .40)):
        q = ring(28, 1, k=3.2) * (l / 2 * k, w / 2 * (k * 1.12 if z < .9 else k))
        q = q * (1 + .035 * np.sin(3 * a + ph[0] + z * 5) + .025 * np.sin(5 * a + ph[1] - z * 7) + .015 * np.sin(9 * a + ph[2] + z * 11))[:, None]
        S.append(np.c_[q + (0, w * .08 * z), z * h + .012 * h * np.sin(2 * a + ph[3]) * (z > .05)])
    p = grid(np.array(S), wrap=True, mat=mat, caps=True)
    o = [p]

    def over(x0, x1, a0, a1, lift, m, n=9, k=5, t=.5):           # cloth lying over the bag from the angle a0 (0 = front, 90 = top) to a1
        T, V = tree(p), []
        for t_ in np.radians(np.linspace(a0, a1, n)):
            d = np.array([0, math.cos(t_), math.sin(t_)])
            for x in np.linspace(x0, x1, k):
                c, nr, _, _ = T.ray_cast(Vector(np.array([x * l, 0, h * .55]) + d * 200), Vector(-d))
                V.append((np.array(c) + np.array(nr) * lift) if c is not None else np.array([x * l, 0, h * .55]) + d * h * .4)
        g = grid(np.array(V).reshape(n, k, 3), mat=m)
        g = g if (g.normals() * (g.v - (0, 0, h * .5))).sum() > 0 else g.flip()
        return g.solid(t, 1)
    if flap:
        o.append(over(-.45, .45, 3, 125, .5, mat, 11, 7, .6))
        for x in np.linspace(-.24, .24, straps) if straps > 1 else [0]:
            o.append(over(x - .045, x + .045, -38, 70, 1.4, "hide", 9, 2, .4))
            m = on(p, (x * l, 100, h * .52), (0, -1, 0))
            o.append(slab(rect(3.4, 4.2), .7, .2, [rect(1.6, 2.4)], "steelworn", keep=0).xf(m).move(0, 1.9, 0))
    return join(o)


def cable(P, r=1.4, mat="cablesteel", strands=4, lay=12):
    """twisted wire rope through points; lay = length of one turn in radii"""
    P = np.asarray(P, float)
    P = path(P, max(6, int(np.linalg.norm(np.diff(path(P, 40), axis=0), axis=1).sum() / (r * 2))))
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    a = np.arange(strands * 2) * np.pi / strands
    k = np.where(np.arange(strands * 2) % 2, .74, 1.0) * r
    return sweep(P, np.stack([np.cos(a) * k, np.sin(a) * k], 1), mat, twist=-360 * L / (r * lay))


def tow_cable(P, r=1.5, eyes=(True, True), mat="cablesteel"):
    """steel cable through points with eyes at its ends (eyes = at the first, at the last point)"""
    P = np.asarray(P, float)
    o = [cable(P, r, mat)]
    for on_, a, b in ((eyes[0], P[0], P[1]), (eyes[1], P[-1], P[-2])):
        if on_:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = frame(a - b), a
            t = np.linspace(.42, 2 * np.pi - .42, 13)
            e = tube(np.stack([5.5 - 5.0 * np.cos(t), 3.6 * np.sin(t), 0 * t], 1), r * .85, 7, "steelworn") + turned([(r * 1.55, -7), (r * 1.7, -6), (r * 1.7, 0), (r * 1.2, 1.5)], 10, "steelworn", "x")
            o.append(e.xf(m))
    return join(o)


def spare_links(track, n=3, flat=True, mat="spare"):
    """a piece of spare track lying on z = 0, ground side up, along x"""
    p = join([track.parts[i % len(track.parts)].move((i - (n - 1) / 2) * track.pitch, 0, 0) for i in range(n)])
    if flat:                                                    # without the guide teeth, which would stand in the plate
        p = p.keep(p.centers()[:, 2] > -track.inn - .6)
    if mat:
        p.mats = [mat if m == "link" else m for m in p.mats]
    return p.move(0, 0, track.inn)


def leafy(name="leaf", color="#4f6a26", dry=.25, seed=0):
    def make(nm):
        n = mat.Net(nm)
        geo = n.t.nodes.new("ShaderNodeNewGeometry")
        c = rgb(color)
        col = n.mix(n.ramp(geo.outputs["Random Per Island"], .05, .95, smooth=False), shade(c, .55), toward(shade(c, 1.45), rgb("#a8a24a"), .25))
        col = n.mix(n.ramp(n.math("ADD", geo.outputs["Random Per Island"], n.math("MULTIPLY", n.noise(U / 9, 3), .3)), 1.12 - dry, 1.16 - dry), col, rgb("#6e5a2c"))
        return n.finish(col, .5, 0, None, Specular_IOR_Level=.4, Subsurface_Weight=.25, Subsurface_Radius=(.06, .09, .02))
    mat.define(name, make)
    return name


leafy()


def branch(l=70, leaves=34, leaf=7.5, droop=.35, seed=0, mat="leaf", bark="oak #4a3c2a"):
    """leafy branch for camouflage: grows from the origin along +x, z up"""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 8)
    w = np.cumsum(rng.normal(0, .035, (8, 2)), 0) * l
    P = np.stack([x * l, w[:, 0], w[:, 1] * .5 + l * (.10 * x - droop * x ** 2)], 1)
    P -= P[0]
    o, S = [tube(P, .85 * (1 - .75 * x) + .1, 5, bark)], [(P[i], P[min(i + 1, 7)] - P[i - 1]) for i in range(1, 8)]
    for i in range(1, 7):                                       # side twigs
        a = P[i]
        d = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i]) + np.array([0, (-1) ** i * rng.uniform(.6, 1.1), rng.uniform(-.2, .4)])
        b = a + d / np.linalg.norm(d) * l * rng.uniform(.16, .34) * (1.1 - x[i] * .5)
        m = (a + b) / 2 + (0, 0, l * .02)
        o.append(tube([a, m, b], [.4, .3, .15], 4, bark))
        S += [(m, b - a), (b, b - a), ((m + b) / 2, b - a)]
    v = np.array([(0, 0, 0), (.32, -.30, .07), (.70, -.22, .05), (1, 0, -.10), (.70, .22, .05), (.32, .30, .07)])
    q = Part(v, [(0, 1, 2, 3), (0, 3, 4, 5)], mat=mat, smooth=False)
    q.uv = v[q.lv][:, :2]
    M = []
    for k in range(leaves):
        c, d = S[k % len(S)]
        d = d / np.linalg.norm(d) + rng.normal(0, .75, 3) + (0, 0, -.25)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = frame(d, (rng.normal(0, .5), rng.normal(0, .5), 1)) * leaf * rng.uniform(.65, 1.2), c + rng.normal(0, .8, 3)
        M.append(m)
    return join(o + [stamp(q, np.array(M))])


def grille(l=80, w=50, kind="louvre", n=9, h=3.5, mat="armour", frame_=4.0, mesh=False):
    """engine grille on z = 0 (l along x, slats across). kinds: louvre (slanting slats), bars (deep bars), mesh (wire net on a frame), holes (armoured cover with rows of holes)"""
    o = [slab(rect(l, w), h, .5, [rect(l - 2 * frame_, w - 2 * frame_)], mat, keep=0, back=False), slab(rect(l - 1, w - 1), .2, 0, mat="dark", back=False, keep=0)]
    li, wi = l - 2 * frame_, w - 2 * frame_
    if kind in ("louvre", "bars"):
        t = li / n
        g = prism([(-t * .42, .2), (-t * .20, .2), (t * .42, h * .92), (t * .20, h * .92)], -wi / 2, wi / 2, 0, mat, 0) if kind == "louvre" else block(t * .45, wi, h * .95, .3, mat=mat)
        o.append(stamp(g, [(-li / 2 + (i + .5) * t, 0, 0) for i in range(n)]))
    if kind == "mesh" or mesh:
        o.append(net(li, wi, max(2.6, li / 26), .28, z=h * .9))
    if kind == "holes":
        m = max(2, int(w / l * n))
        ho = [circle(min(li / n, wi / m) * .36, 7, -li / 2 + (i + .5) * li / n, -wi / 2 + (j + .5) * wi / m) for i in range(n) for j in range(m)]
        o.append(slab(rect(li + 1, wi + 1), 1.4, 0, ho, mat, keep=0, back=False).move(0, 0, h * .5))
    return join(o)


def net(l, w, gap=4, r=.3, z=0.0, mat="steelworn", diagonal=True):
    """wire netting in a rectangle"""
    o = []
    if diagonal:
        for s in (1, -1):
            for c in np.arange(-(l + w) / 2, (l + w) / 2, gap * 1.414):
                a, b = max(-l / 2, c - w / 2), min(l / 2, c + w / 2)
                if b - a > 1:
                    o.append(tube([(a, s * (c - a), z + .2 * s), (b, s * (c - b), z + .2 * s)], r, 3, mat, caps=False))
    else:
        o += [tube([(x, -w / 2, z), (x, w / 2, z)], r, 3, mat, caps=False) for x in np.arange(-l / 2, l / 2 + .1, gap)] + [tube([(-l / 2, y, z + r), (l / 2, y, z + r)], r, 3, mat, caps=False) for y in np.arange(-w / 2, w / 2 + .1, gap)]
    return join(o)


def exhaust(P, r=5, flare=1.15, bend=8, mat="exhaust", cut=0.0):
    """exhaust pipe through points, open at its last point"""
    P = fillet(P, bend, 5) if len(P) > 2 else np.asarray(P, float)
    R = np.full(len(P), float(r))
    R[-1] *= flare
    p = tube(P, R, 14, mat, caps=False)
    d = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
    q = tube([P[-1] - d * r * 1.6, P[-1]], [r * .8, r * flare * .86], 14, "dark", caps=False).flip() + tube([P[-1] - d * r * 1.61, P[-1] - d * r * 1.6], [r * .8, r * .8], 14, "dark")
    e = np.stack([ring(14, R[-1]), ring(14, R[-1] * .86)])
    return p + q + rim(P[-1], d, R[-1], R[-1] * .86, 14, mat)


def rim(c, d, r1, r0, seg=14, mat="armour"):
    """flat ring round a direction"""
    m = seat(c, d)
    return turned([(r1, -.01), (r1, 0), (r0, 0), (r0, -.4)], seg, mat).xf(m)


def muffler(l=60, r=12, mat="exhaust", ends=True, cover=False):
    """silencer drum along x, axis at z = r"""
    o = [turned([(0, 0), (r * .92, 0), (r, 1.2), (r, l - 1.2), (r * .92, l), (0, l)], 24, mat, "x").move(-l / 2, 0, r)]
    o += [turned([(r + .1, -1.8), (r + .7, -1.8), (r + .7, 1.8), (r + .1, 1.8)], 24, "armour", "x").move(x * l, 0, r) for x in (-.3, .3)]
    if cover:
        a = np.linspace(-.35, math.pi + .35, 12)
        ho = []
        o.append(sheet(np.stack([np.cos(a) * (r + 2.5), np.sin(a) * (r + 2.5) + r], 1)[::-1], -l * .46, l * .46, .6, .2, "armour").rot("z", 90))
    return join(o)


# ================================================================ more bodies and fittings for the later types
def dome(o, h, k=2.3, under=.05, lift=.14, c=None, rows=16, mat="cast"):
    """cast turret in the shape of a bowl turned over (T-54, Type 62, M48): o = outline at its widest line, h = height, k = 2 round .. 4 boxy, under = how much it draws in below, lift = height of the widest line (part of h), c = (x, y) of the summit. A closed body for on(), pit(), marks"""
    o = ccw(clean(np.asarray(o, float)))
    c = o.mean(0) if c is None else np.asarray(c, float)
    m = o.mean(0)
    S = [np.c_[m + (o - m) * (1 - under), np.zeros(len(o))], np.c_[m + (o - m) * (1 - under * .3), np.full(len(o), h * lift * .5)]] if under else []
    for t in np.radians(np.linspace(0, 88, rows)):
        a, b = math.cos(t) ** (2 / k), math.sin(t) ** (2 / k)
        q = m + (c - m) * b
        S.append(np.c_[q + (o - m) * a, np.full(len(o), h * (lift * bool(under) + (1 - lift * bool(under)) * b))])
    return grid(np.array(S), wrap=True, mat=mat, caps=True)


def fender(P, y0, y1, t=1.0, bead=.9, brackets=80, rivets=0, drop=9, mat="armour"):
    """mudguard on the left side: the line P (x, z) of its upper face from the front to the rear, from y0 (hull) to y1, with a rolled rim, brackets below every so many cm and rows of rivets. Mirror it for the right side"""
    P = np.asarray(P, float)
    P = P if P[0, 0] > P[-1, 0] else P[::-1]
    o = [sheet(P[::-1], y0, y1, t, .25, mat).move(0, 0, -t)]
    if bead:
        o.append(tube(np.c_[P[:, 0], np.full(len(P), y1), P[:, 1] - t * .5], bead, 6, mat))
    f = lambda x: float(np.interp(x, P[::-1, 0], P[::-1, 1]))
    if brackets:
        for x in np.arange(P[-1, 0] + brackets * .4, P[0, 0] - 5, brackets):
            o.append(plate([(y0, f(x) - t), (y1 - 1, f(x) - t), (y1 - 1, f(x) - t - 1.5), (y0, f(x) - t - drop)], .8, mat, plane="yz").move(x, 0, 0))
    if rivets:
        o += [bolts([(x, y, f(x)) for x in np.arange(P[-1, 0] + rivets, P[0, 0], rivets) for y in (y0 + 2.5, y1 - 3)], .8, "flat", mat)]
    return join(o)


def skirt(x0, x1, z0, z1, y, n=4, t=.8, cut=12, mat="armour"):
    """side plates hung over the upper run of the left track (outer face at y), n sections with hinges, bolts and lifting slots; cut = slanting corners in front and behind"""
    o, L = [], (x1 - x0) / n
    for i in range(n):
        a, b = x0 + i * L + .4, x0 + (i + 1) * L - .4
        c0, c1 = cut if i == 0 else 0, cut if i == n - 1 else 0
        q = clean(np.array([(a + c0, z0), (b - c1, z0), (b, z0 + c1), (b, z1), (a, z1), (a, z0 + c0)]))
        o.append(upright(slab(q, t, .3, mat=mat, keep=2, seg=1)).move(0, y - t, 0))
        o.append(upright(join([block(9, 3.4, .9, .3, mat=mat).move(x, z1 - 3.4, 0) + bolts([(x - 2.6, z1 - 3.4, .9), (x + 2.6, z1 - 3.4, .9)], .9, "hex", mat) for x in (a + L * .2, b - L * .2)])).move(0, y, 0))
        o.append(upright(slab(rounded(rect(8, 2.6), 1.2, 2), .15, 0, mat="dark", keep=0, back=False)).move((a + b) / 2, y, z0 + 6))
    return join(o)


def corrugated(l=100, w=80, pitch=7.6, depth=1.9, t=.3, mat="armour", nails=22):
    """corrugated iron on z = 0: waves along x, ridges along y, rows of roofing nails every so many cm"""
    n = max(8, int(l / pitch * 8))
    x = np.linspace(-l / 2, l / 2, n + 1)
    z = depth / 2 * (1 + np.cos(x * 2 * np.pi / pitch)) + t
    g = grid(np.stack([np.stack([x, np.full(n + 1, y), z], 1) for y in (-w / 2, w / 2)]), mat=mat).solid(t, -1)
    if nails:
        X = np.arange(math.ceil(-l / 2 / pitch) + 1, int(l / 2 / pitch)) * pitch
        g = g + bolts([(a, y, depth + t) for a in X[::2] for y in np.linspace(-w / 2 + 3, w / 2 - 3, max(2, int(w / nails)))], .8, "flat", mat)
    return g


def rail(P, down=12.0, r=1.5, posts=6, part=None, closed=False, foot=True, mat="armour"):
    """tube along points P (where it hangs), held by posts: antenna rail round a turret, hand rail, guard rail. down = length of the posts, or give part = the body they stand on"""
    P = np.asarray(P, float)
    o = [tube(np.concatenate([P, P[:1]]) if closed else P, r, 8, mat)]
    for q in spaced(P, np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / max(posts - (0 if closed else 1), 1), 0, closed)[:posts]:
        a = on(part, q, (0, 0, -1))[:3, 3] if part is not None else q - (0, 0, down)
        o.append(tube([a, q], r * .72, 7, mat))
        if foot:
            o.append(turned([(r * 2.2, -.6), (r * 2.1, .7), (r * .9, 1.2)], 10, mat).move(a))
    return join(o)


def basket(l=30, w=110, h=26, bars=3, r=.9, posts=5, floor="net", mat="armour"):
    """open stowage basket of rods on z = 0: l along x (its inner side is open at x = +l/2), w across"""
    c = [(l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2), (l / 2, w / 2)]
    o = [pipe([(x, y, z) for x, y in c], r if 0 < i < bars - 1 else r * 1.2, min(l * .3, 8), 7, mat) for i, z in enumerate(np.linspace(r, h, bars))]
    o += [tube([(-l / 2, y, r), (-l / 2, y, h)], r, 6, mat) for y in np.linspace(-w * .36, w * .36, posts)] + [tube([(0, s * w / 2, r), (0, s * w / 2, h)], r, 6, mat) for s in (-1, 1)]
    o.append(net(l, w, 5, .3, r, mat) if floor == "net" else slab(rect(l, w), .6, .1, mat=mat, keep=0).move(0, 0, .2))
    return join(o)


def smoke_launchers(n=3, rows=2, r=4.0, l=22, spread=10, tilt=22, caps=True, mat="armour"):
    """smoke dischargers on z = 0, throwing towards +x and up: n tubes beside each other in rows"""
    t = turned([(0, 0), (r * .8, 0), (r, 1.5), (r, l), (r * .82, l), (r * .8, l - 3 if caps else 3), (0, l - 3 if caps else 3)], 16, mat, "x", 25)
    t = t if not caps else t + turned([(r * .8, l - 2.9), (r * .5, l - 2), (0, l - 1.8)], 14, "rubber", "x")
    o = [block(l * .5, (n - 1) * r * 2.3 + r * 2, 2, .5, mat=mat)]
    for j in range(rows):
        for i in range(n):
            a = (i - (n - 1) / 2)
            o.append(t.rot("y", -tilt).rot("z", a * spread).move(-l * .3, a * r * 2.3, r + 2 + j * r * 2.25))
        o.append(block(2.4, (n - 1) * r * 2.3 + r * 2, r * 2.2 * (j + 1), .5, mat=mat, back=True).move(-l * .3, 0, 0))
    return join(o)


def searchlight(r=14, d=17, stalk=8, infrared=False, mat="armour"):
    """searchlight on a fork, looking along +x"""
    z = stalk + r
    o = [turned([(0, -d), (r * .55, -d * .96), (r * .92, -d * .72), (r, -d * .5), (r, 0), (r * 1.07, 0), (r * 1.07, 2.6), (r * .95, 2.8), (r * .93, 1.4)], 30, mat, "x", 30).move(0, 0, z)]
    o.append(turned([(r * .94, 1.5), (r * .5, 2.0), (0, 2.2)], 26, "plain #120c0c rough=.12 coat=1" if infrared else "lens", "x").move(0, 0, z))
    o.append(pipe([(-d * .4, -r * 1.15, z), (-d * .4, -r * 1.15, stalk * .5), (-d * .4, r * 1.15, stalk * .5), (-d * .4, r * 1.15, z)], 1.2, 5, 7, mat) + turned([(4, 0), (3, stalk * .5)], 12, mat).move(-d * .4, 0, 0))
    return join(o + [stamp(bolt(1.7, "hex", mat).rot("x", -90 * s), [(-d * .4, s * r * 1.12, z)]) for s in (-1, 1)])


def log_(l=250, r=9, straps=2, seed=0, mat="oak #4d3d2c"):
    """tree trunk along x on z = 0, to pull the tank out of the mud"""
    rng = np.random.default_rng(seed)
    x, a = np.linspace(-l / 2, l / 2, 16), np.arange(18) * np.pi / 9
    k = 1 + rng.normal(0, .035, (16, 1)) + .05 * np.cos(3 * a + rng.random() * 6) + rng.normal(0, .02, (16, 18))
    P = np.stack([np.repeat(x[:, None], 18, 1), np.cos(a) * r * k + rng.normal(0, r * .05, (16, 1)), np.sin(a) * r * k + r], 2)
    g = grid(P, wrap=True, mat=mat, caps=True)
    g = g.mat("ash", np.arange(len(g.fs) - 1) >= len(g.fs) - 3)
    return g + join([turned([(r * 1.10, -1.6), (r * 1.16, -1.6), (r * 1.16, 1.6), (r * 1.10, 1.6)], 20, "steelworn", "x").move(q * l, 0, r) for q in (np.linspace(-.3, .3, straps) if straps else [])])


def flag(art, l=60, pole=0, wave=4.0, seed=0, mat="gunmetal"):
    """cloth flag or pennant flying towards -x from its upper front corner at the origin; art from sign() (a full rectangle or a cut-out), l = length; pole = staff of that height below the flag"""
    h = l * art.h / art.w
    u, v = np.meshgrid(np.linspace(0, 1, 26), np.linspace(0, 1, 9))
    y = wave * u ** .8 * np.sin(u * 9 + v * 1.2 + seed) + wave * .4 * u * np.sin(u * 17 - v * 2 + seed)
    P = np.stack([-u * l * .96, y, -(1 - v) * h - u ** 1.6 * h * .16], 2)
    g = [grid(P + np.array([0, e, 0]), uv=np.stack([u if e > 0 else u, v], -1), mat="picture file=%s wear=.1 dirt=.3" % os.path.basename(art.file), flip=e > 0) for e in (-.12, .12)]
    return join(g + ([tube([(.6, 0, 1.5), (.6, 0, -h - pole)], .8, 8, mat) + ball(1.4, mat, 10).move(.6, 0, 2)] if pole else []))


# ================================================================ crew
def thin(p, tris):
    """fewer triangles, at most about 'tris'; the names of the materials are kept away from Blender meanwhile (mat.make would find the empty stand-in)"""
    n = len(p.lv) - 2 * (len(p.fs) - 1)
    if n <= tris:
        return p
    q, names = p.copy(), p.mats
    q.mats = ["thin%d" % i for i in range(len(names))]
    q = q.decimate(tris / n)
    q.mats = list(names)
    return q


ARMS = {                                                        # (elbow, hand) of the left and the right arm in cm: x forward, y left, z over the rim of the hatch
    "rim": (((4, 31, 1), (24, 17, 3)), ((4, -31, 1), (24, -17, 3))), "rest": (((-6, 30, 4), (12, 30, 3)), ((2, -29, 1), (24, -20, 3))), "gun": (((12, 28, 12), (36, 7, 20)), ((12, -28, 12), (36, -7, 20))),
    "point": (((4, 31, 1), (24, 17, 3)), ((26, -26, 36), (52, -28, 44))), "salute": (((4, 31, 1), (24, 17, 3)), ((12, -44, 32), (12, -14, 54))), "wave": (((4, 31, 1), (24, 17, 3)), ((6, -44, 32), (12, -42, 60))), "glasses": (((22, 26, 26), (17, 8, 48)), ((22, -26, 26), (17, -8, 48)))}


def crewman(people="British", hat="beret tank", jacket="wool #57513a dirt=.3", arms="rim", look=0, nod=0, turn=0, variant=0, age=None, beard=0.0, skin=None, gloves=None, headset=True, scarf=None, straps="canvas #8b8058", collar=True, hat_kw=None, seed=0, triangles=9000, **face):
    """man in a hatch, cut off 35 cm below its rim (z = 0), looking along +x; about 60 cm of him are seen. people, variant, age: see GUIDE_faces.md; hat: a name of hats.make or headgear.make, or a finished Part, or None; hat_kw: its options;
    arms: rim rest gun point salute wave glasses, or ((elbow, hand), (elbow, hand)) in cm; look, nod: head; turn: whole man; beard 0-1 (1 = full beard); skin: colour. -> Part for T.add(..., "turret")"""
    from . import head as H, people as PP
    from .human import J0
    from .sdf import Sculpt
    P = PP.face(people, variant=variant, age=age, **({"skin": skin} if skin else {}), **face)
    p = P.face
    Z = 8.55                                                    # height of the rim on the standing man, in units
    neck = np.array([J0["Neck"][0], 0, J0["Neck"][2]])
    # ---- head and hat in the rest pose of the game's man
    lin, hl = mat.rgb(P.tone), mat.rgb(P.hair_color)
    q = H.template(.5)["v"]
    nm = "crew skin %s %d %g" % (str(people).replace(" ", "_"), variant, beard)
    sc = np.clip((q[:, 2] - np.interp(q[:, 0], (-9, -2, 1.5, 4.5, 8), (-7.5, -1.5, 2.2, 5.6, 8.2))) / .9, 0, 1)      # short hair, painted
    m = H.skin_part(p, .5, mat=nm, tone=lin, shave=max(.25, beard), hair=hl, scalp=sc * .9, brow=.95, lips=P.lips, flush=P.flush, tired=.5, lash=.8)
    mat.define(nm, lambda n: H.skin_material(n, P.tone, seed=P.seed % 97, age=p["age"], freckles=P.freckles, stubble=.6, stubble_c=P.hair_color))
    m.v = H.place(m.v)
    e = H.eyes(p, look=(0, 0), color=P.eyes if str(P.eyes).startswith("#") else "#4a2f1b")
    e.v = H.place(e.v)
    top = [thin(m, .30 * triangles), thin(e, 500)]
    if beard > .5:
        B = Sculpt(sym=True)
        c = H.place(np.array([[7.2, 0, -9.0], [4.0, 4.6, -7.0], [8.8, 2.4, -5.4], [2.0, 6.2, -3.0]]))
        r = 1 / 13.46
        B.ell(c[0], (3.4 * r, 4.4 * r, 4.6 * r), k=.1).cap(c[1], c[3], 2.6 * r, 1.4 * r, k=.1).cap(c[0], c[1], 3.4 * r, 2.8 * r, k=.1).cap(c[2] * (1, 0, 1), c[2], 1.0 * r, .8 * r, k=.03)
        B.bump(lambda Q: .012 * np.sin(Q[:, 1] * 60 + 3 * np.sin(Q[:, 2] * 9)) * np.sin(Q[:, 2] * 14))
        top.append(B.mesh(h=.05, mat="fur %s" % P.hair_color if "fur" in mat.KINDS else "wool %s rough=.6" % P.hair_color).decimate(.4))
    if hat is not None:
        if isinstance(hat, str):
            from . import hats, headgear
            try:
                hp, _ = hats.make(hat, fit=(p.get("width", 1), p.get("depth", 1)), **(hat_kw or {}))
            except (KeyError, ValueError):
                hp, _ = headgear.make(hat, fit=(p.get("width", 1), p.get("depth", 1)), **(hat_kw or {}))
        else:
            hp = hat
        hp = hp.copy()
        hp.w = {}
        top.append(thin(hp, .40 * triangles))
    if headset:
        a = np.radians(np.linspace(-8, 188, 21))
        c = H.place(np.array([[0, 0, 0.0]]))[0]
        for s in (-1, 1):
            u = H.place(np.array([[0, s * 8.3, .3]]))[0]
            top.append(turned([(.30, 0), (.30, .12), (.24, .20), (0, .20)], 16, "rubber").xf(seat(u, (0, s, 0))) + turned([(.20, .18), (.18, .26), (0, .28)], 12, "gunmetal").xf(seat(u, (0, s, 0))))
        top.append(tube(H.place(np.array([(0, 8.8, 0), (4.5, 8.4, -4.5), (9.5, 4.6, -7.6), (10.8, 1.6, -7.4)])), .035, 5, "gunmetal") + ball(.10, "rubber", 10).move(H.place(np.array([[10.9, 1.0, -7.3]]))[0]))
    top = join([t.copy() for t in top])
    top.w = {}
    top = top.rot("y", nod, neck).rot("z", look, neck)
    # ---- trunk with folds
    A = [[np.array(v, float) / U + (0, 0, Z) for v in arm] for arm in (ARMS[arms] if isinstance(arms, str) else arms)]
    s = Sculpt()
    s.ell((.22, 0, 9.35), (.92, 1.20, 1.55), k=.35).ell((.20, 0, 7.6), (.86, 1.12, 1.6), k=.4)
    s.cap((.02, -.95, 10.42), (.02, .95, 10.42), .50, .50, k=.35).cap((.0, 0, 10.45), (.08, 0, 10.95), .55, .42, k=.25)
    for e_, h_ in A:
        y = 1 if e_[1] > 0 else -1
        s.cap((.02, y * 1.18, 10.32), e_, .52, .40, k=.18).cap(e_, h_ + (e_ - h_) / np.linalg.norm(e_ - h_) * .35, .42, .30, k=.08)
    rng = np.random.default_rng(seed + variant)
    ph = rng.random(6) * 6.3

    def folds(Q):
        x, y, z = Q.T
        a, b = np.sin(z * 4.6 + x * 2.4 + 1.8 * np.sin(y * 1.7 + ph[0]) + ph[1]), np.sin(z * 3.0 - x * 3.6 + 1.6 * np.sin(y * 2.4 - z + ph[2]) + ph[3])
        return .015 - .060 * np.exp(-(a / .34) ** 2) - .045 * np.exp(-(b / .30) ** 2)
    s.bump(folds)
    lo = 35 / U
    body_ = s.mesh(h=.085, mat=jacket)
    body_ = body_.keep(body_.centers()[:, 2] > Z - lo)
    o = [thin(body_, .30 * triangles)]
    t = Sculpt()                                                # hands
    for (e_, h_), y in zip(A, (1, -1)):
        d = (h_ - e_) / np.linalg.norm(h_ - e_)
        sd = np.cross((0, 0, 1), d) if abs(d[2]) < .9 else np.array([0, 1.0, 0])
        sd /= np.linalg.norm(sd)
        t.cap(h_ - d * .35, h_ + d * .10, .20, .24, k=.1)
        dn = np.array([0, 0, -1.0]) if abs(d[2]) < .9 else np.array([1.0, 0, 0])
        for i in range(4):
            f = h_ + d * .28 + sd * (i - 1.5) * .155
            t.cap(f, f + d * .26 + dn * .06, .088, .080, k=.03).cap(f + d * .26 + dn * .06, f + d * .34 + dn * .28, .080, .068, k=.02)
        t.cap(h_ - sd * y * -.20 * -1, h_ + d * .30 - sd * y * .34, .095, .080, k=.05)
    hd = t.mesh(h=.055, mat=gloves or "skin")
    if not gloves:
        hd.mats = ["skin %s" % P.tone]
    o.append(thin(hd, .12 * triangles))
    if collar:                                                  # turned down collar, open in front
        a = np.radians(np.linspace(28, 332, 25))
        C = [np.stack([.06 + (r_ * 1.02) * np.cos(a), r_ * np.sin(a), z_ - .10 * np.cos(a)], 1) for r_, z_ in ((.52, 10.72), (.50, 11.10), (.56, 11.14), (.74, 10.82))]
        o.append(grid(np.array(C), mat=jacket).solid(.05, 0))
    g = body_
    if straps:                                                  # cross straps and buttoned front
        for y in (-1, 1):
            Q = [on(g, (x, y * w_, 14), (0, 0, -1))[:3, 3] + (0, 0, .03) for x, w_ in ((-.34, .64), (-.16, .66), (.04, .68), (.24, .67))]
            Q += [on(g, (4, y * w_, z_), (-1, 0, 0))[:3, 3] + (.03, 0, 0) for z_, w_ in ((10.15, .64), (9.6, .56), (9.0, .46), (8.4, .40), (7.4, .36))]
            Q = path(np.array(Q), 22)
            o.append(sweep(Q, [(-.16, -.02), (.16, -.02), (.16, .02), (-.16, .02)], straps, up=Q - np.array([-.05, 0, 9.4])))
    for z_ in (10.2, 9.75, 9.3, 8.85):
        o.append(turned([(.062, 0), (.055, .03), (0, .04)], 10, "horn" if "horn" in mat.KINDS else "gunmetal").xf(on(g, (4, 0, z_), (-1, 0, 0))))
    if scarf:
        a = np.linspace(0, 2 * np.pi, 26, endpoint=False)
        o.append(tube(np.stack([.10 + .56 * np.cos(a), .54 * np.sin(a), 10.98 - .14 * np.cos(a) + .03 * np.sin(5 * a)], 1), .17 + .03 * np.sin(4 * a + 1), 10, scarf, closed=True))
    if arms == "glasses":
        o.append(join([tube([(1.05, y, 12.15), (1.75, y * 1.25, 12.13)], [.13, .22], 14, "gunmetal") for y in (-.24, .24)]) + box(.3, .3, .16, "gunmetal", .03).move(1.25, 0, 12.15))
    r = join([k.copy() for k in o])
    r.w, top.w = {}, {}
    r = r + top
    return r.move(0, 0, -Z).scale(U).rot("z", turn)
