"""Hand firearms from 1500 to 1965: gun = make("brown bess", sling=True, bayonet=True); give(f, gun) puts it into both hands of a Figure.
MODELS lists the named guns; every value of a model can be overridden: make("brown bess", barrel=99, wood="oak", tacks="butt").
Inside this file everything is in CENTIMETRES in the gun's own space: x = 0 is the breech (rear end of the barrel), z = 0 the bore line, +X the muzzle,
+Y the left side, -Y the lock side. make() moves the trigger hand to the origin and turns it into units."""
import functools, math
import numpy as np
from .core import *
from .core import CM
from . import mat

BLUED, PARK, IRON, BRASS, BRIGHT = "blued #2d333b wear=.35 rough=.36", "park #42453f wear=.35", "steel wear=.35", "brass wear=.3", "steel wear=.3"
S = -1                                                          # third value of an outline point: the line runs smoothly through it


# ---------------------------------------------------------------- own materials: "curly #8a4a1e" (striped maple), "damascus #5d574f" (twisted barrel), "engraved #c9a24a" (metal with scrollwork)
def _curly(name, c, kw):
    n = mat.Net(name)
    c = mat.rgb(c)
    v = n.uv((.12, 1))
    a = n.noise(6, 5, .6, vec=v, dist=1.2)
    st = n.noise(5.5 * kw.get("scale", 1.0), 2.5, .55, vec=n.uv((1, .13)), dist=.5)     # stripes across the grain
    fib = n.noise(38, 3, .6, vec=v)
    col = n.mix(n.ramp(st, .36, .64), mat.shade(c, .62), mat.shade(c, 1.3))
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .35, .7), .5), col, mat.shade(c, .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(fib, .45, .7), .3), col, mat.shade(c, .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .55), col, mat.shade(c, .2))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .5), .25), col, mat.shade(c, 1.9))
    return n.finish(col, .36, 0, n.bump(fib, .12, .01), Coat_Weight=kw.get("gloss", .2), Coat_Roughness=.15)


def _damascus(name, c, kw):
    n = mat.Net(name)
    c = mat.rgb(c)
    k = kw.get("scale", 1.0)
    a = n.wave(9 * k, n.rest((1, .5, .5)), "DIAGONAL", 7.0, detail=3.0)
    b = n.noise(5, 5, .7)
    col = n.mix(n.ramp(a, .3, .7), mat.shade(c, .5), mat.shade(c, 1.35))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .5, .75), .4), col, mat.shade(c, .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), .35), col, (.75, .74, .72))
    return n.finish(col, n.ramp(a, 0, 1, .42, .3), 1.0, n.bump(a, .05, .005), Specular_IOR_Level=.5)


def _engraved(name, c, kw):
    n = mat.Net(name)
    c = mat.rgb(c)
    k = kw.get("scale", 1.0)
    v = n.uv(1.0)
    q = n.noise(3.4 * k, 1.0, .4, vec=v, dist=1.6)
    l = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("MULTIPLY", q, 16.0)), .5))
    cut = n.ramp(l, .07, .16, 1.0, 0.0)
    sm = n.noise(3, 5, .7)
    col = n.mix(n.math("MULTIPLY", n.ramp(sm, .4, .75), .3), c, mat.shade(c, .4))
    col = n.mix(n.math("MULTIPLY", cut, .6), col, mat.shade(c, .2))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), kw.get("wear", .35)), col, mat.toward(mat.shade(c, 1.5), (.9, .9, .9), .15))
    return n.finish(col, .32, 1.0, n.bump(cut, -.4, .01), Specular_IOR_Level=.5)


def own(text):
    """makes the materials of this file known to the kit (every gun part goes through it)"""
    if text and text not in mat.DEFINED and text.split()[0] in ("curly", "damascus", "engraved"):
        q = text.split()
        kw = dict((a, float(b)) for a, b in (x.split("=") for x in q if "=" in x))
        c = next((x for x in q if x[0] == "#"), {"curly": "#8a4a1e", "damascus": "#5d574f", "engraved": "#b9b4aa"}[q[0]])
        mat.define(text, lambda name: {"curly": _curly, "damascus": _damascus, "engraved": _engraved}[q[0]](name, c, kw))
    return text


# ---------------------------------------------------------------- hard-surface tools
def _trim(P, a, b):
    """cuts a and b off the two ends of a polyline"""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = d[-1]
    a, b = min(a, .46 * L), min(b, .46 * L)
    keep = [i for i in range(len(P)) if a + 1e-6 < d[i] < L - b - 1e-6]
    at = lambda s: np.array([np.interp(s, d, P[:, k]) for k in range(P.shape[1])])
    return np.array([at(a)] + [P[i] for i in keep] + [at(L - b)])


def line(pts, closed=True, r=.05, step=.4):
    """outline from [(x, z) corner, (x, z, radius) round corner, (x, z, S) smooth point]. Returns points and the kind of every side: 0 curve, 1 straight, 2 corner"""
    p = [tuple(q) + ((r,) if len(q) == 2 else ()) for q in pts]
    P, R, n = np.array([q[:2] for q in p], float), np.array([q[2] for q in p], float), len(p)
    if not closed:
        R[0] = R[-1] = 0
    co = [i for i in range(n) if R[i] >= 0]
    if not co:
        L = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1).sum()
        Q = path(P, max(10, int(L / step)), closed=True)
        return Q, np.zeros(len(Q), int)
    runs = []
    for a, i in enumerate(co if closed else co[:-1]):
        j = co[(a + 1) % len(co)]
        Q = P[[(i + k) % n for k in range((j - i - 1) % n + 2)]]
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        s = len(Q) == 2
        runs.append((_trim(Q if s else path(Q, max(len(Q) + 2, int(L / step))), R[i], R[j]), s, i, j))
    out, kind = [], []
    for a, (Q, s, i, j) in enumerate(runs):
        nx = runs[(a + 1) % len(runs)][0]
        last = not closed and a == len(runs) - 1
        out += list(Q[:-1])
        kind += [1 if s else 0] * (len(Q) - 1)
        if last:
            out.append(Q[-1])
        elif np.linalg.norm(Q[-1] - nx[0]) > 1e-5:
            out.append(Q[-1])
            m = 0 if R[j] < .11 else 2 if R[j] < .5 else 4
            for t in np.linspace(0, 1, m + 2)[1:-1]:
                out.append((1 - t) ** 2 * Q[-1] + 2 * t * (1 - t) * P[j] + t * t * nx[0])
            kind += [2] * (m + 1)
    return np.array(out), np.array(kind)


def area(P):
    return .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def inset(P, d):
    """moves a counter-clockwise outline inwards"""
    if not d:
        return P.copy()
    e = np.roll(P, -1, 0) - P
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    m = n + np.roll(n, 1, 0)
    l = np.maximum(np.linalg.norm(m, axis=1, keepdims=True), .35)
    m = m / l * np.minimum(2 / l, 1.6)
    for _ in range(7):                                          # narrow places: go less far
        Q = P + m * d
        f = np.roll(Q, -1, 0) - Q
        if ((f * e).sum(1) > 0).all():
            return Q
        d *= .6
    return P + m * d


def slab(pts, y0, y1, mat="steel", b=.05, r=.05, holes=(), g=.14, step=.4, soft=False, fill=0):
    """piece cut from a side view (see line), from y0 to y1 across, with bevelled edges b (soft: rounded). fill: mesh width inside the faces, to bend it later"""
    P, kind = line(pts, True, r, step)
    if area(P) < 0:
        P, kind = P[::-1], np.roll(kind[::-1], -1)
    y0, y1 = min(y0, y1), max(y0, y1)
    b = min(b, (y1 - y0) * .4)
    n = len(P)
    ed = [(b, 0), (.3 * b, .3 * b), (0, b)] if soft else [(b, 0), (0, b)] if b else [(0, 0)]
    rows = [(b + g, y0)] + [(i, y0 + h) for i, h in ed]
    ty = ["c"] + ["b"] * (len(ed) - 1)
    if y1 - y0 > 5 * (b + g):
        rows += [(0, y0 + b + g), (0, y1 - b - g)]
        ty += ["w", "w"]
    rows += [(i, y1 - h) for i, h in ed[::-1]] + [(b + g, y1)]
    ty += ["w"] + ["b"] * (len(ed) - 1) + ["c"]
    ring = {i: inset(P, i) for i in {i for i, _ in rows}}
    V = np.concatenate([np.c_[ring[i][:, 0], np.full(n, y), ring[i][:, 1]] for i, y in rows])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))])
    F, uv, sm = [], [], []
    j = np.arange(n)
    j2 = (j + 1) % n
    for k, t in enumerate(ty):
        f = np.stack([k * n + j, (k + 1) * n + j, (k + 1) * n + j2, k * n + j2], 1)
        F.append(f)
        if t == "c":
            uv.append(V[f][:, :, [0, 2]])
            sm.append(np.zeros(n, bool))
        else:
            a, c = rows[k][1], rows[k + 1][1]
            uv.append(np.stack([np.stack([s[:-1], np.full(n, a)], 1), np.stack([s[:-1], np.full(n, c)], 1), np.stack([s[1:], np.full(n, c)], 1), np.stack([s[1:], np.full(n, a)], 1)], 1))
            sm.append(np.full(n, soft) if t == "b" else kind != 1)
    p = Part(V, np.concatenate(F), uv=np.concatenate(uv).reshape(-1, 2), mat=mat, smooth=np.concatenate(sm))
    hs = [line(h, True, r, step)[0] for h in holes]
    hs = [h if area(h) < 0 else h[::-1] for h in hs]
    A, tri = _cap(ring[b + g], hs, fill)
    m = len(A)
    q = [Part(np.c_[A[:, 0], np.full(m, y), A[:, 1]], t, mat=mat, smooth=False) for y, t in ((y0, tri), (y1, [tuple(f[::-1]) for f in tri]))]
    for x in q:
        x.uv = x.v[x.lv][:, [0, 2]]
        x.sm[:] = bool(fill)
    for h in hs:
        w = np.arange(len(h))
        q.append(Part(np.concatenate([np.c_[h[:, 0], np.full(len(h), y), h[:, 1]] for y in (y0, y1)]), np.stack([w, w + len(h), np.roll(w, -1) + len(h), np.roll(w, -1)], 1), mat=mat))
    return join([p] + q)


def _cap(P, holes, fill):
    if not holes and not fill:
        return P, [tuple(range(len(P)))]
    if not fill:
        V, t = tessellate(P, holes)
        out = []
        for f in t:
            a = V[list(f)]
            c = (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (a[1, 1] - a[0, 1])
            out.append(tuple(f) if c > 0 else tuple(f[::-1]))
        return V, out
    from mathutils.geometry import delaunay_2d_cdt
    lo, hi = P.min(0), P.max(0)
    G = np.stack(np.meshgrid(np.arange(lo[0] + fill / 2, hi[0], fill), np.arange(lo[1] + fill / 2, hi[1], fill)), -1).reshape(-1, 2)
    d = np.full(len(G), 1e9)
    for R in [P] + list(holes):                                 # inner points keep away from the borders
        for a, v in zip(R, np.roll(R, -1, 0) - R):
            t = np.clip(((G - a) @ v) / max(v @ v, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(G - a - t[:, None] * v, axis=1))
    G = G[d > fill * .45]
    for h in holes:
        G = G[~_inside(G, h)]
    A, E = [P], [(i, (i + 1) % len(P)) for i in range(len(P))]
    n = len(P)
    for h in holes:
        A.append(h)
        E += [(n + i, n + (i + 1) % len(h)) for i in range(len(h))]
        n += len(h)
    v, _, f, *_ = delaunay_2d_cdt([Vector(q) for q in np.concatenate(A + [G])], E, [], 1, 1e-6)
    v, f = np.array([list(q) for q in v]), np.array([tuple(q) for q in f], int)
    c = v[f].mean(1)
    for h in holes:
        k = ~_inside(c, h)
        f, c = f[k], c[k]
    return v, [tuple(q) for q in f]


def _inside(Q, P):
    """which points Q lie in the polygon P"""
    x, y = Q[:, 0][:, None], Q[:, 1][:, None]
    a, b = P, np.roll(P, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0])
    return c.sum(1) % 2 == 1


def R(x0, x1, z0, z1, r=.05):
    """rectangle in the side view"""
    return [(x1, z1, r), (x0, z1, r), (x0, z0, r), (x1, z0, r)]


def right(pts, o0, o1, mat="steel", **k):
    """slab on the lock side, from o0 to o1 out from the middle"""
    return slab(pts, -o1, -o0, mat, **k)


def left(pts, o0, o1, mat="steel", **k):
    return slab(pts, o0, o1, mat, **k)


def turn(prof, mat="steel", y=0, z=0, seg=20, b=.04, a0=0.0):
    """turned piece along X from [(x, radius), ...] (third value as in line); sharp corners get a small bevel"""
    P, kind = line(prof, False, b, .3)
    Q, fl = [], []
    for i in range(len(P) - 1):                                 # rings close to the edges keep shine and wear where they belong
        d = P[i + 1] - P[i]
        L = np.hypot(*d)
        steep = abs(d[1]) > 1.6 * abs(d[0])
        cut = [0, .12 / L, 1 - .12 / L] if kind[i] == 1 and L > .8 else [0]
        for t in cut:
            Q.append(P[i] + d * t)
            fl.append(not (kind[i] == 2 or steep))
    Q.append(P[-1])
    Q = np.array(Q)
    ca, cb = Q[0, 1] < 1e-6, Q[-1, 1] < 1e-6
    if ca and abs(Q[1, 0] - Q[0, 0]) < 1e-6:
        Q, fl = Q[1:], fl[1:]
    if cb and abs(Q[-1, 0] - Q[-2, 0]) < 1e-6:
        Q, fl = Q[:-1], fl[:-1]
    Q[:, 1] = np.maximum(Q[:, 1], .003)
    t = a0 + np.arange(seg) * 2 * np.pi / seg
    V = np.stack([np.repeat(Q[:, :1], seg, 1), y + Q[:, 1:] * np.cos(t), z + Q[:, 1:] * np.sin(t)], -1)
    p = grid(V, wrap=True, mat=mat, smooth=np.repeat(fl, seg))
    c = []
    if ca:
        c.append(Part(V[0], [tuple(range(seg - 1, -1, -1))], mat=mat, smooth=False))
    if cb:
        c.append(Part(V[-1], [tuple(range(seg))], mat=mat, smooth=False))
    for q in c:
        q.uv = q.v[q.lv][:, 1:]
    return join([p] + c)


def bar(x0, x1, r, mat="steel", y=0, z=0, seg=20, b=.05):
    """plain round bar along X"""
    return turn([(x0, 0), (x0, r), (x1, r), (x1, 0)], mat, y, z, seg, b)


def post(p, n, r, h, mat="steel", seg=14, b=.05):
    """round post or button from the point p along the direction n"""
    p, n = np.asarray(p, float), np.asarray(n, float)
    return bar(0, h, r, mat, seg=seg, b=b).aim(p, p + n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))


def pipe(P, r, mat="steel", seg=8, n=None, closed=False):
    """round wire or tube through points (smooth)"""
    P = np.asarray(P, float)
    P = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]] if P.shape[1] == 2 else P
    if n != 0:
        P = path(P, n or max(6, len(P) * 4), closed)
    return tube(P, r, seg, mat, closed=closed)


def strap(P, w, t, mat="steel", n=None, side=(0, 1, 0)):
    """flat bar through points (x, z) or (x, y, z): w wide (across Y, or along side), t thick; both may be given per point"""
    P = np.asarray(P, float)
    P = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]] if P.shape[1] == 2 else P
    Q = path(P, n or max(10, len(P) * 5))
    near = np.array([np.argmin(np.linalg.norm(Q - p, axis=1)) for p in P])
    near[0], near[-1] = 0, len(Q) - 1
    f = lambda v: np.interp(np.arange(len(Q)), np.maximum.accumulate(near), v) if np.ndim(v) else np.full(len(Q), float(v))
    w, t = f(w) / 2, f(t) / 2
    T = np.gradient(Q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    A = np.broadcast_to(np.asarray(side, float), Q.shape)
    N = np.cross(T, A)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    A = np.cross(N, T)
    c = np.minimum(np.minimum(.06, t * .6), w * .5)
    o = [(-w, c - t), (c - w, -t), (w - c, -t), (w, c - t), (w, t - c), (w - c, t), (c - w, t), (-w, t - c)]
    V = np.stack([Q + A * a[:, None] + N * b[:, None] for a, b in o], 1)
    return grid(V, wrap=True, mat=mat, caps=True, smooth=np.tile([False, True] * 4, len(Q) - 1))


def screw(p, n, r=.38, h=.13, turned=25, mat="steel"):
    """domed screw head with a real slot"""
    g, m = .09, 7
    t = np.linspace(math.asin(g), math.pi - math.asin(g), m)
    arc = np.stack([np.cos(t), np.sin(t)], 1)
    ins = np.stack([arc[:, 0], np.full(m, g)], 1)
    out = []
    for k in (0, 1):
        rows = []
        for f, d in ((0, None), (0, 1), (.55, 1), (1, .8), (1, 0)):     # slot wall, top, rim
            q = ins * (1 - f) + arc * f
            z = np.zeros(m) if d is None else d * (1 - .45 * (q ** 2).sum(1)) if d else np.zeros(m)
            rows.append(np.c_[q * r, z * h])
        x = grid(np.array(rows), mat=mat, flip=True, smooth=np.repeat([False, True, True, False], m - 1))
        out.append(x if k == 0 else x.rot("z", 180))
    d = ring(12, r * .97)
    out.append(Part(np.c_[d, np.full(12, h * .15)], [tuple(range(12))], mat=mat, smooth=False))
    q = join(out).rot("z", turned)
    fr = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([fr[:, 1], fr[:, 2], fr[:, 0]], 1), p
    return q.xf(M)


def knurl(x0, x1, r, mat="steel", y=0, z=0, n=18, depth=.08, b=.05):
    """ribbed knob along X"""
    t = np.arange(n * 2) * np.pi / n
    d = np.where(np.arange(n * 2) % 2, r - depth, r)
    c, s = np.cos(t), np.sin(t)
    rows = [np.stack([np.full(2 * n, x), y + (d - k) * c, z + (d - k) * s], 1) for x, k in ((x0, b), (x0 + b, 0), (x1 - b, 0), (x1, b))]
    return grid(np.array(rows), wrap=True, mat=mat, caps=True, smooth=False)


def pchip(x, Y, q):
    """smooth columns Y over rising x at the places q, without overshoot"""
    x, Y = np.asarray(x, float), np.asarray(Y, float)
    h, d = np.diff(x), np.diff(Y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(Y)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        a, b = d[i - 1], d[i]
        ok = a * b > 0
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        m[i] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, a, 1) + w2 / np.where(ok, b, 1), 1), 0)
    k = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    t = ((q - x[k]) / h[k])[:, None]
    H = h[k][:, None]
    return (1 + 2 * t) * (1 - t) ** 2 * Y[k] + t * (1 - t) ** 2 * H * m[k] + t * t * (3 - 2 * t) * Y[k + 1] + t * t * (t - 1) * H * m[k + 1]


def hull(P):
    """convex outline (counter-clockwise) of points in 2D"""
    P = sorted(map(tuple, np.round(P, 5)))
    def half(Q):
        o = []
        for p in Q:
            while len(o) > 1 and (o[-1][0] - o[-2][0]) * (p[1] - o[-2][1]) - (o[-1][1] - o[-2][1]) * (p[0] - o[-2][0]) <= 0:
                o.pop()
            o.append(p)
        return o[:-1]
    return np.array(half(P) + half(P[::-1]))


def polar(P, n, push=0.0, c=None):
    """outline resampled at n even angles round its middle, pushed outwards"""
    P = np.asarray(P, float)
    c = (P.min(0) + P.max(0)) / 2 if c is None else np.asarray(c, float)
    a = -np.pi / 2 + np.arange(n) * 2 * np.pi / n
    D = np.stack([np.cos(a), np.sin(a)], 1)
    A, B = P - c, np.roll(P, -1, 0) - c
    out = np.zeros(n)
    for p, q in zip(A, B):
        e = q - p
        den = D[:, 0] * e[1] - D[:, 1] * e[0]
        ok = np.abs(den) > 1e-9
        s = np.where(ok, (p[0] * e[1] - p[1] * e[0]) / np.where(ok, den, 1), 0)
        u = np.where(ok, (p[0] * D[:, 1] - p[1] * D[:, 0]) / np.where(ok, den, 1), -1)
        hit = ok & (u > -1e-6) & (u < 1 + 1e-6) & (s > 0)
        out = np.where(hit, np.maximum(out, s), out)
    Q = c + D * out[:, None]
    if push:
        Q = inset(Q, -push) if push > 0 else inset(Q, -push)
    return Q


# ---------------------------------------------------------------- wood
class Stock:
    """wooden (or other) body lofted over rungs, from the butt to the muzzle:
    (x top, z top, x bottom, z bottom, half width, k top, k bottom, taper, bulge). k = 2 round .. 8 square; taper > 0 narrower at the top;
    bulge > 0 hollows the end face (crescent butts). Later values may be left out (2.4, 2.4, 0, 0)."""

    def __init__(s, rungs, mat="walnut", n=32, step=1.1, caps=True):
        d = (0, 0, 0, 0, 2, 2.4, 2.4, 0, 0)
        R = np.array([tuple(r) + d[len(r):] for r in rungs], float)
        m = (R[:, :2] + R[:, 2:4]) / 2
        key = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(m, axis=0), axis=1), .02))])
        q = np.concatenate([np.linspace(a, b, max(1, int(math.ceil((b - a) / step))), endpoint=False) for a, b in zip(key[:-1], key[1:])] + [key[-1:]])
        s.R, s.n, s.mat = pchip(key, R, q), n, mat
        s.P = np.stack([s.section(r) for r in s.R])
        s.mx = s.P[:, :, 0].mean(1)
        p = grid(s.P, wrap=True, mat=mat, caps=caps)
        p.uv = p.uv[:, ::-1]                                    # the grain runs along the stock
        s.part = p

    def section(s, r):
        t = -np.pi / 2 + np.arange(s.n) * 2 * np.pi / s.n
        c, q = np.cos(t), np.sin(t)
        e = 2 / np.where(q >= 0, r[5], r[6])
        y, h = np.sign(c) * np.abs(c) ** e, np.sign(q) * np.abs(q) ** e
        T, B = r[:2], r[2:4]
        u = (T - B) / max(np.linalg.norm(T - B), 1e-6)
        xz = (T + B) / 2 + h[:, None] * (T - B) / 2 + (r[8] * (1 - h * h))[:, None] * np.array([u[1], -u[0]])
        return np.stack([xz[:, 0], y * r[4] * (1 - r[7] * h), xz[:, 1]], 1)

    def at(s, x):
        """outline (n, 3) round the stock at x"""
        i = float(np.clip(np.interp(x, s.mx, np.arange(len(s.mx))), 0, len(s.mx) - 1.001))
        k = int(i)
        return s.P[k] * (1 - i + k) + s.P[k + 1] * (i - k)

    def top(s, x):
        return s.at(x)[:, 2].max()

    def low(s, x):
        return s.at(x)[:, 2].min()

    def side(s, x, z, left=False):
        """y of the surface at (x, z), and its normal"""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        if not hasattr(s, "N"):
            s.N = s.part.normals()[:s.P.shape[0] * s.n].reshape(s.P.shape)
        m = (s.P[:, :, 1] > 0) if left else (s.P[:, :, 1] < 0)
        m &= np.abs(s.N[:, :, 1]) > .12
        P, N = s.P[m], s.N[m]
        Y, M = np.zeros(len(x)), np.zeros((len(x), 3))
        for i in range(len(x)):
            d = (P[:, 0] - x[i]) ** 2 + (P[:, 2] - z[i]) ** 2
            k = np.argpartition(d, 6)[:6]
            w = 1 / (d[k] + .02)
            y = P[k, 1] - (N[k, 0] * (x[i] - P[k, 0]) + N[k, 2] * (z[i] - P[k, 2])) / N[k, 1]
            Y[i] = (w * y).sum() / w.sum()
            n = (w[:, None] * N[k]).sum(0)
            M[i] = n / np.linalg.norm(n)
        return Y, M

    def lay(s, p, left=False):
        """drops a piece made flat round y = 0 onto the side of the stock"""
        y, _ = s.side(p.v[:, 0], p.v[:, 2], left)
        q = p.copy()
        q.v[:, 1] += y
        return q


def inlay(st, pts, h=.08, left=False, mat="brass", deep=.25, fill=.8, holes=(), flat=False, **k):
    """plate let into the side of the stock, h proud; it follows the wood, or stays flat"""
    if flat:
        P = np.array([q[:2] for q in pts], float)
        y, _ = st.side(P[:, 0], P[:, 1], left)
        A = np.c_[P, np.ones(len(P))]
        k0 = np.linalg.lstsq(A, y, rcond=None)[0]
        c, _ = st.side(P[:, 0].mean(), P[:, 1].mean(), left)
        s_ = 1 if left else -1
        up = max(0, (c[0] - A.mean(0) @ k0) * s_) + h                # above the swell of the wood in the middle
        p = slab(pts, *((-.7, up) if left else (-up, .7)), mat, holes=holes, **k)
        p.v[:, 1] += np.c_[p.v[:, 0], p.v[:, 2], np.ones(len(p.v))] @ k0
        return p
    p = slab(pts, -deep, h, mat, holes=holes, fill=fill, **k) if left else slab(pts, -h, deep, mat, holes=holes, fill=fill, **k)
    return st.lay(p, left)


# ---------------------------------------------------------------- barrel
class Barrel:
    """stations [(x, radius, sides)]: sides 0 round, 8 octagonal (radius = half the width over the flats); two stations at one x make a step.
    cal = bore diameter"""

    def __init__(s, st, cal=1.8, mat="steel", seg=24, crown=.08, deep=9):
        s.st = [tuple(q) + ((0,) if len(q) < 3 else ()) for q in st]
        s.mat, s.cal = mat, cal
        a = np.radians(7.5) + np.arange(seg) * 2 * np.pi / seg if seg == 24 else np.arange(seg) * 2 * np.pi / seg
        d = (a + np.pi / 8) % (np.pi / 4) - np.pi / 8
        f8 = 1 / np.cos(d)
        rows, fl = [], []
        P = s.st
        for i, (x, r, k) in enumerate(P):
            rows.append((x, r, k))
            if i < len(P) - 1:
                L = P[i + 1][0] - x
                both = k == 8 and P[i + 1][2] == 8
                fl.append(not (both or L < 1e-6 or (L < .3 and abs(P[i + 1][1] - r) > .04)))
                if L > 3:                                       # rings near the ends hold the shine
                    for t in (.4 / L, 1 - .4 / L):
                        rows.append((x + L * t, r + (P[i + 1][1] - r) * t, 8 if both else 0))
                        fl.append(fl[-1])
        x, r, k = rows[-1]
        rows += [(x + crown, r - crown, k), (x + crown, cal / 2 + .05, 0), (x + crown - .06, cal / 2, 0)]
        fl += [False, False, False]
        V = np.array([np.stack([np.full(seg, x), np.cos(a) * r * (f8 if k == 8 else 1), np.sin(a) * r * (f8 if k == 8 else 1)], 1) for x, r, k in rows])
        p = grid(V, wrap=True, mat=mat, smooth=np.repeat(fl, seg))
        q = np.array([np.stack([np.full(seg, X), np.cos(a) * cal / 2, np.sin(a) * cal / 2], 1) for X in (x + crown - .06, x - deep)])
        bore = grid(q, wrap=True, mat="castiron #17130f")
        end = Part(q[-1], [tuple(range(seg))], mat="castiron #050505", smooth=False)
        back = Part(V[0], [tuple(range(seg - 1, -1, -1))], mat=mat, smooth=False)
        s.part = join([p, bore, end, back])
        s.x0, s.x1 = P[0][0], P[-1][0] + crown

    def r(s, x):
        q = [p for p in s.st]
        return float(np.interp(x, [p[0] for p in q], [p[1] for p in q]))

    def ring(s, x, n=24):
        a = np.arange(n) * 2 * np.pi / n
        return np.stack([np.cos(a), np.sin(a)], 1) * s.r(x) * 1.02


# ---------------------------------------------------------------- building
class Gun(Part):
    """a Part that remembers places: gun.marks = grip, left (left hand, underside of the fore-end), muzzle, butt, trigger, swivels; they move along with it"""
    marks = {}

    @staticmethod
    def of_part(p, marks):
        g = Part.copy(p)
        g.__class__ = Gun
        g.marks = {k: np.asarray(v, float) for k, v in marks.items()}
        return g

    def copy(self):
        return Gun.of_part(self, self.marks)

    def _go(self, how, *a, **k):
        p = getattr(Part, how)(self, *a, **k)
        if self.marks:
            m = getattr(Part, how)(Part(np.array(list(self.marks.values())), lv=[], fs=[0]), *a, **k)
            p.marks = dict(zip(self.marks, m.v))
        return p

    def move(self, *a, **k):
        return self._go("move", *a, **k)

    def rot(self, *a, **k):
        return self._go("rot", *a, **k)

    def scale(self, *a, **k):
        return self._go("scale", *a, **k)

    def xf(self, *a, **k):
        return self._go("xf", *a, **k)

    def __add__(self, o):
        return Gun.of_part(Part.__add__(self, o), self.marks) if isinstance(o, Part) else self.copy()


class Work:
    """a gun being built: o = its options, parts, marks, stock, barrel, and the bodies the bands go round"""

    def __init__(w, o):
        w.o, w.parts, w.marks, w.bodies = o, [], {}, []
        w.stock = w.barrel = None

    def get(w, k, d=None):
        return w.o.get(k, d)

    def add(w, *ps):
        for p in ps:
            w.parts += list(p) if isinstance(p, (list, tuple)) else [p]

    def girth(w, x, n=40, push=0.0):
        """outline (n, 2) in y, z round stock, hand guard and barrel at x"""
        P = [q for q in (b(x) for b in w.bodies) if q is not None] or [np.array([(math.cos(t), math.sin(t)) for t in np.linspace(0, 6.28, 9)[:-1]])]
        return polar(hull(np.concatenate(P)), n, push)

    def around(w, x, a, off=0.0):
        """point on the outside of the gun at x in the direction a (radians, 0 = left, 90 degrees = up)"""
        c = w.girth(x, 48, off)
        m = (c.max(0) + c.min(0)) / 2
        b = np.unwrap(np.arctan2(c[:, 1] - m[1], c[:, 0] - m[0]))
        r = np.interp(a, b, np.linalg.norm(c - m, axis=1), period=2 * np.pi)
        return np.array([x, m[0] + math.cos(a) * r, m[1] + math.sin(a) * r])

    def finish(w):
        gx, gz = w.marks["grip"][0], w.marks["grip"][2]
        p = join(w.parts)
        for m in p.mats:
            own(m)
        p.uv = p.uv * CM
        g = Gun.of_part(p, w.marks).move(-gx, 0, -gz).scale(CM)
        return g


def band(w, x0, x1, mat="steel", t=.14, n=44, lip=0.0, slant=0.0, double=0.0):
    """metal ring round stock and barrel; lip: raised edges; slant moves the lower half back; double: two rings of this width joined above and below"""
    if double:
        d = band(w, x0, x1, mat, t - .02, n, 0, slant)
        k = n // 2
        c = d.centers()
        z0, z1 = d.v[:, 2].min(), d.v[:, 2].max()
        d = d.keep((c[:, 2] > z1 - .3 * (z1 - z0)) | (c[:, 2] < z0 + .22 * (z1 - z0)))
        return join([band(w, x0, x0 + double, mat, t, n, 0, slant), band(w, x1 - double, x1, mat, t, n, 0, slant), d])
    c = min(.06, t * .5)
    rows = [(x0, -.06), (x0, t - c), (x0 + c, t)]
    if lip:
        rows += [(x0 + .35, t), (x0 + .4, t - lip), (x1 - .4, t - lip), (x1 - .35, t)]
    rows += [(x1 - c, t), (x1, t - c), (x1, -.06)]
    V = []
    for x, h in rows:
        q = w.girth(x, n, h)
        k = np.clip((q[:, 1].max() - q[:, 1]) / np.ptp(q[:, 1]), 0, 1)
        V.append(np.c_[x - slant * k, q])
    fl = [False, False] + [True] * (len(rows) - 5) + [False, False]
    return grid(np.array(V), wrap=True, mat=mat, smooth=np.repeat(fl, n))


# ---------------------------------------------------------------- furniture of muzzle-loaders
def fore(w, x0, x1, tail=None, side=.36, rod=.38, deep=None, tip=None):
    """rungs of the fore-end from x0 to x1: wood half round the barrel with the ramrod below. tail: where the rod goes into the wood (None: no rod)"""
    r = w.barrel.r
    out = []
    xs = [x0] + ([tail - .1, tail + .6] if tail and tail < x1 else []) + [x1]
    for x in xs:
        d = deep if deep else (2 * rod + 1.1 if tail and x < tail else .62)
        if deep and tail and x > tail:
            d = min(deep, .62)
        out.append((x, .12, x, -r(x) - d, r(x) + side * (1 if x < x1 else .85), 7, 2.3))
    return out


def ramrod(w, x0, x1, r=.38, mat="steel", tip="button", z=None):
    """rod under the barrel, its thick end to the front. tip: button, trumpet, tulip, horn (wooden rod with a horn or metal end)"""
    f = z if callable(z) else (lambda x: -w.barrel.r(x) - .62 - r * .45) if z is None else (lambda x: z)
    a, b = f(x0), f(x1)
    pr = {"button": [(x1 - 1.1, r), (x1 - .9, r * 1.75), (x1 - .15, r * 1.75), (x1, r * 1.5), (x1, 0)],
          "trumpet": [(x1 - 6, r), (x1 - 2, r * 1.25, S), (x1 - .1, r * 2), (x1, r * 1.9), (x1, 0)],
          "tulip": [(x1 - 3.5, r), (x1 - 2.6, r * 1.5, S), (x1 - 1.6, r * 1.55, S), (x1 - .7, r * 1.2, S), (x1, r * 1.5), (x1, 0)],
          "horn": [(x1 - .05, r * 1.05), (x1, r * .9), (x1, 0)],
          "slot": [(x1 - 1.6, r), (x1 - 1.4, r * 1.2), (x1, r * 1.1), (x1, 0)]}[tip]
    p = turn([(x0, 0), (x0, r)] + pr, mat, seg=12)
    if tip == "horn":
        p = p + turn([(x1 - 3.2, 0), (x1 - 3.2, r * 1.14), (x1 + .05, r * 1.2), (x1 + .05, 0)], w.get("rod_tip", "horn"), seg=12)
    k = (b - a) / (x1 - x0)
    return p.bend(lambda v: v + np.c_[0 * v[:, 0], 0 * v[:, 0], a + k * (v[:, 0] - x0)])


def pipe_ring(w, x, l=3.4, r=.62, mat="brass", tail=False, flare=0.0):
    """tube that holds the ramrod; tail: with the tongue on the wood behind it"""
    z = -w.barrel.r(x) - .62 - .38 * .45
    p = turn([(x - l / 2, r - .16), (x - l / 2, r), (x - l / 2 + .3, r + .1), (x - l / 2 + .5, r), (x + l / 2 - .5, r), (x + l / 2 - .25, r + .1 + flare), (x + l / 2, r + flare), (x + l / 2, r - .16 + flare), (x - l / 2, r - .16)], mat, z=z, seg=16)
    if tail:
        a = x - l / 2
        P = [(q, w.stock.low(q) - .02) for q in np.linspace(a - 7.5, a - .3, 5)]
        p = join([p, strap([P[0], P[1], P[2], P[3], P[4], (a + .4, z - r + .05)], [.15, .9, 1.25, 1.35, 1.5, 1.2], .14, mat, 18)])
    return p


def nose_cap(w, l=2.6, mat="brass", t=.07):
    """metal end of the fore-end (wood only, the barrel lies in it)"""
    s = w.stock
    x1 = s.mx[-1]
    q = s.P[-1]
    f = lambda x, h: np.c_[np.full(s.n, x), inset(s.at(min(x, x1 - .01))[:, 1:], -h)]
    rows = [f(x1 - l, -.05), f(x1 - l, t), f(x1 - .15, t), f(x1 + .08, t * .3)]
    p = grid(np.array(rows), wrap=True, mat=mat, smooth=np.repeat([False, True, True], s.n))
    return join([p, end_face(rows[-1], mat, (1, 0, 0), 0)])


def end_face(ring_, mat, back, dome=.2, m=7):
    """closes a symmetrical outline (as Stock makes it) with a slightly domed surface"""
    P = np.asarray(ring_, float)
    n = len(P)
    h = n // 2
    u = np.linspace(0, 1, m)
    V = np.stack([P[j][None] * (1 - u[:, None]) + P[(n - j) % n][None] * u[:, None] for j in range(h + 1)])
    k = np.sin(np.linspace(0, np.pi, h + 1)) ** .6
    b = np.asarray(back, float)
    V = V + (dome * k[:, None] * (1 - (2 * u - 1) ** 2))[..., None] * b
    return grid(V, mat=mat, flip=b[0] > 0)


def butt_plate(w, mat="brass", t=.3, tang=8.0, dome=.12, toe=0.0, screws=True, tang_w=1.7):
    """plate on the butt with a tang over the heel"""
    s = w.stock
    d = s.P[0].mean(0) - s.P[1].mean(0)
    d /= np.linalg.norm(d)
    P = s.P[0]
    c = P.mean(0)
    def push(h, back):
        q = P - c
        o = np.stack([q[:, 1], q @ np.array([-d[2], 0, d[0]])], 1)  # outline in its own plane
        o2 = inset(o, -h) if area(o) > 0 else inset(o[::-1], -h)[::-1]
        e = o2 - o
        return P + np.c_[0 * h * e[:, 0], e[:, 0], 0 * e[:, 0]] + e[:, 1:2] * np.array([-d[2], 0, d[0]]) + d * back
    rows = [push(-.04, -.35), push(.05, -.35), push(.06, t * .55), push(-.12, t)]
    p = [grid(np.array(rows), wrap=True, mat=mat, flip=True, smooth=np.repeat([False, True, True], s.n)), end_face(rows[-1], mat, d, dome)]
    if tang:
        x = s.mx[0]
        top = [s.P[0][np.argmax(s.P[0][:, 2])]] + [s.at(x + q)[np.argmax(s.at(x + q)[:, 2])] for q in np.linspace(.08, 1, 6) * tang]
        T = [(top[0][0] - t * .5, top[0][2] - .12)] + [(q[0], q[2] + .02) for q in top]
        p.append(strap(T, [tang_w * 1.2, tang_w * 1.2, tang_w, tang_w * .9, tang_w * .75, tang_w * .8, tang_w * .5, .12], .16, mat, 26))
    if screws:
        hi, lo = P[np.argmax(P[:, 2])], P[np.argmin(P[:, 2])]
        for k in (.2, .8):
            q = lo + (hi - lo) * k + d * (t + dome * .8) + np.array([1, 0, 0]) * 0
            i = np.argmin(np.abs(P[:, 2] - q[2]))
            q[0] = P[i, 0] + d[0] * (t + dome * .75)
            p.append(screw(q, d, .42, .08, 70, mat))
    return join(p)


def bow(x0, x1, z0, deep, n=11, k=2.4, lean=.12, z1=None):
    """side view of a trigger guard: from (x0, z0) in front down and back to (x1, z1)"""
    t = np.linspace(0, np.pi, n)
    c, s_ = np.cos(t), np.sin(t)
    z1 = z0 if z1 is None else z1
    u = np.sign(c) * np.abs(c) ** (2 / k)
    z = z0 + (z1 - z0) * (1 - u) / 2 - deep * s_ ** (2 / k)
    x = (x0 + x1) / 2 + (x0 - x1) / 2 * u - lean * deep * s_
    return [(a, b) for a, b in zip(x, z)]


def guard(w, x0=-1.4, x1=-10.2, deep=3.0, front=5.0, rear=8.0, mat="brass", wide=1.9, t=.26, k=2.3, finial="point", grip=None):
    """trigger guard: bow between x0 and x1, with tongues along the stock in front and behind. grip: extra points for scrolled guards"""
    lo = w.stock.low
    a = [(q, lo(q) - .06) for q in np.linspace(x0 + front, x0 + .5, 4)]
    b = bow(x0, x1, lo(x0) - .1, deep, k=k, z1=lo(x1) - .1)
    c = [(q, lo(q) - .06) for q in np.linspace(x1 - .5, x1 - rear, 5)]
    P = a + b[1:-1] + (list(grip) if grip else c)
    W = [.15 if finial == "point" else wide * .5, wide * .55, wide * .62, wide * .62] + list(np.interp(np.arange(len(b) - 2), [0, 2, (len(b) - 3) / 2, len(b) - 5, len(b) - 3], [wide * .55, wide * .75, wide, wide * .8, wide * .6]))
    W += [wide * .6] * len(grip) if grip else [wide * .55, wide * .6, wide * .5, wide * .42, .15]
    p = [strap(P, W, t, mat, 70)]
    if finial == "acorn":
        q = x0 + front
        p.append(slab([(q + 1.7, 0), (q + .9, .5, S), (q + .3, .28, S), (q - .2, .62, S), (q - .9, .35), (q - .9, -.35), (q - .2, -.62, S), (q + .3, -.28, S), (q + .9, -.5, S)], -.1, .1, mat, b=.05).rot("x", 90).move(0, 0, lo(q) - .06))
    return join(p)


def trigger(w, x=-6.2, l=2.6, mat="steel", curve=.7, wide=.75, z=None):
    """blade with a curled tip"""
    z = w.stock.low(x) + .3 if z is None else z
    e = z - l - .3
    P = [(x + .5, z), (x + .28, z - .4 * l, S), (x + .15, z - .75 * l, S), (x + .15 + curve, e), (x + curve * .45, e - .12), (x - .28, z - .72 * l, S), (x - .3, z - .35 * l, S), (x - .75, z)]
    return slab(P, -wide / 2, wide / 2, mat, b=.09, soft=True, g=.08)


def tang(w, l=6.0, mat="steel", wide=1.25, screws=1):
    """tail of the breech plug on the top of the wrist, with its screw"""
    s, r = w.stock, w.barrel.r(0)
    q = np.linspace(-l, -.4, 7)
    P = [(x, max(s.top(x) + .03, 0)) if x > -1 else (x, s.top(x) + .03) for x in q] + [(.15, max(s.top(0), r * .82))]
    p = [strap(P, [.7] + [wide * .9] * 2 + [wide] * 5, .16, mat, 20)]
    for i in range(screws):
        x = -l + 1.1 + i * 2.6
        a = s.top(x + .3) - s.top(x - .3)
        p.append(screw((x, 0, s.top(x) + .1), (-a, 0, .6), .42, .1, 35, mat))
    return join(p)


def swivel(p, wide=3.6, deep=2.3, r=.21, mat="steel", stud=.9, tilt=0.0, up=False):
    """sling loop below the point p, across the gun"""
    h = wide / 2
    q = np.array([(0, -h + .5, 0), (0, -h, -.55), (0, -h, -deep + .55), (0, -h + .6, -deep), (0, h - .6, -deep), (0, h, -deep + .55), (0, h, -.55), (0, h - .5, 0)], float)
    l = pipe(q, r, mat, 7, 30, closed=True)
    l = l + turn([(-stud / 2, 0), (-stud / 2, .3), (stud / 2, .3), (stud / 2, 0)], mat, seg=10).rot("z", 90) if stud else l
    l = l.rot("y", tilt)
    return (l.scale((1, 1, -1)) if up else l).move(p)


def side_plate(w, kind="flat", mat="brass", x0=-5.6, x1=5.6, z=-1.9, screws=True, h=.12):
    """plate on the left side, opposite the lock. kind: flat, s, french, serpent, cups"""
    st, f = w.stock, w.get("panel_face")                        # it lies on the raised panel, or on the bare stock
    out = []
    L = x1 - x0
    m = lambda P: [(x0 + (p[0] + 1) / 2 * L, z + p[1]) + tuple(p[2:]) for p in P]
    if kind == "flat":
        P = m([(-1.12, .1, .3), (-1.05, .75, .3), (-.75, .8, S), (-.3, .35, S), (.35, .35, S), (.8, .75, S), (1.1, .62, .3), (1.13, -.1, .3), (.95, -.55, S), (.4, -.42, S), (-.3, -.5, S), (-.8, -.72, S), (-1.05, -.5, .3)])
    elif kind == "s":
        P = m([(-1.1, .5, .3), (-.8, .95, S), (-.35, .55, S), (.2, -.05, S), (.65, .05, S), (.95, .75, S), (1.12, .4, S), (1.05, -.35, S), (.7, -.75, S), (.2, -.65, S), (-.35, -.1, S), (-.72, .1, S), (-.95, -.2, S), (-1.12, -.1, S)])
    elif kind == "french":
        P = m([(-1.12, .55, .35), (-.9, .95, .3), (0, .55, S), (.9, .95, .3), (1.12, .5, .35), (.95, 0, S), (.15, -1.5, S), (-.1, -1.55, S), (-.2, -1.2, S), (.1, -.35, S), (0, .05, S), (-.4, .1, S), (-.95, 0, S)])
    elif kind == "serpent":
        P = m([(-1.55, .2, .1), (-1.3, .75, S), (-1.02, .95, S), (-.8, .55, S), (-.62, .1, S), (-.4, .15, S), (-.2, .75, S), (.1, .95, S), (.38, .5, S), (.55, .05, S), (.78, .1, S), (.95, .7, S), (1.25, 1.0, S), (1.62, .55, S), (1.75, .75, .05), (1.95, .45, .05),
               (1.7, .2, S), (1.35, .45, S), (1.15, .2, S), (.95, -.5, S), (.6, -.72, S), (.3, -.35, S), (.1, .15, S), (-.12, 0, S), (-.35, -.6, S), (-.65, -.65, S), (-.9, -.1, S), (-1.08, .25, S), (-1.25, .05, S)])
    if kind != "cups":
        out.append(left(P, f - .1, f + h, mat, b=.05, step=.35) if f else inlay(st, P, h, True, mat, b=.05, step=.35))
    if screws:
        for x, c in ((x0, .12), (x1, .12)):
            zz = z + (.15 if kind != "serpent" else .1)
            y, n = ([f], np.array([[0, 1.0, 0]])) if f else st.side(x, zz, True)
            if kind == "cups":
                out.append(post((x, y[0] - .1, zz), (0, 1, 0), .8, .22, mat, 18))
            out.append(screw((x, y[0] + h, zz), n[0] * .3 + np.array([0, .7, 0]), .45, .14, 20 + 50 * (x > 0), "steel"))
    return join(out)


def key(w, x, mat="steel", plate=None, z=None):
    """wedge that holds the barrel, with its oval plates"""
    z = -w.barrel.r(x) - .1 if z is None else z
    y, _ = w.stock.side(x, z)
    q = [slab([(x - .95, z - .22), (x + .95, z - .22), (x + .95, z + .22), (x - .95, z + .22)], y[0] - .35, -y[0] + .28, mat, b=.05)]
    if plate:
        o = [(x - 1.75, z, S), (x - 1.0, z + .5, S), (x, z + .58, S), (x + 1.0, z + .5, S), (x + 1.75, z, S), (x + 1.0, z - .5, S), (x, z - .58, S), (x - 1.0, z - .5, S)]
        q += [inlay(w.stock, o, .07, i, plate, b=.03, fill=.6) for i in (False, True)]
    return join(q)


def tacks(w, places, r=.42, mat="brass", left=False, h=.45):
    """round-headed nails on the stock at [(x, z), ...]"""
    P = np.asarray(places, float)
    y, n = w.stock.side(P[:, 0], P[:, 1], left)
    return rivets(np.c_[P[:, 0], y, P[:, 1]], r, mat, n, h)


# ---------------------------------------------------------------- locks
PLATE = dict(
    military=[(-9.0, -2.35, .06), (-7.6, -1.75, S), (-6.6, -1.75, S), (-5.6, -1.2, S), (-3.6, -.85, S), (-.4, -.62), (.1, -.42), (3.6, -.42), (4.2, -.62, S), (6.4, -1.05, S), (8.3, -1.9, S), (8.75, -2.65, S), (8.0, -3.4, S), (5.2, -3.85, S), (1.0, -4.0, S), (-3.4, -3.8, S), (-5.8, -3.3, S), (-6.9, -2.85, S), (-7.8, -2.75, S)],
    french=[(-8.7, -2.6, .06), (-7.4, -1.9, S), (-6.2, -1.75, S), (-5.0, -1.2, S), (-2.8, -.75, S), (-.4, -.62), (.1, -.42), (3.6, -.42), (4.2, -.62, S), (6.8, -1.2, S), (8.3, -2.0, S), (8.6, -2.6, S), (8.0, -3.25, S), (5.0, -3.75, S), (.5, -3.95, S), (-3.6, -3.7, S), (-6.4, -3.25, S), (-7.6, -2.9, S)],
    round=[(-8.6, -3.1, .06), (-7.2, -2.0, S), (-5.0, -1.25, S), (-2.8, -.78, S), (-.4, -.62), (.1, -.42), (3.6, -.42), (4.2, -.6, S), (6.4, -1.0, S), (8.1, -1.7, S), (8.8, -2.6, S), (8.0, -3.2, S), (5.4, -3.55, S), (1.0, -3.95, S), (-3.0, -4.05, S), (-6.2, -3.75, S)],
    percussion=[(-8.8, -2.45, .06), (-7.6, -1.8, S), (-6.2, -1.45, S), (-4.2, -1.0, S), (-1.4, -.8, S), (-.5, -.95, S), (.3, -1.2, S), (1.6, -1.3, S), (3.0, -1.1, S), (3.9, -.75, S), (5.0, -.8, S), (7.4, -1.3, S), (8.6, -2.1, S), (8.7, -2.75, S), (7.8, -3.35, S), (5.2, -3.75, S), (1.0, -3.95, S), (-3.4, -3.75, S), (-6.2, -3.2, S), (-7.7, -2.85, S)])
SWAN = [(1.3, -.35, S), (1.05, .75, S), (.05, 1.55, S), (-.62, 2.5, S), (-.55, 3.35, S), (.2, 4.0, S), (1.1, 4.4, S), (2.15, 4.55, .12), (2.3, 4.95, .1), (-.3, 5.05, .05), (-.42, 5.9, S), (-.7, 6.9, S), (-1.35, 7.75, S), (-1.95, 7.95, .1), (-1.75, 7.2, S), (-1.3, 6.3, S), (-1.3, 5.4, S), (-1.75, 4.4, S), (-2.05, 3.3, S), (-1.85, 2.2, S),
        (-1.45, 1.3, S), (-1.45, .4, S), (-1.15, -.85, S), (0, -1.4, S), (.95, -1.0, S)]
RINGNECK = [(1.35, -.3, S), (1.45, .7, S), (1.6, 1.7, S), (1.55, 2.7, S), (1.35, 3.6, S), (1.5, 4.15, S), (2.25, 4.5, .12), (2.35, 4.95, .1), (-.35, 5.05, .05), (-.5, 5.9, S), (-.62, 6.9, S), (-1.0, 7.6, .12), (-1.5, 7.4, .12), (-1.35, 6.4, S), (-1.25, 5.3, S), (-1.35, 4.4, S), (-1.55, 3.4, S), (-1.5, 2.2, S), (-1.4, 1.2, S), (-1.45, .3, S), (-1.1, -.9, S), (0, -1.4, S), (.95, -1.05, S)]
HEART = [(-.05, 1.6, .05), (.55, 2.4, S), (.6, 3.3, S), (.2, 3.7, S), (-.15, 3.35, .03), (-.5, 3.7, S), (-.8, 3.2, S), (-.65, 2.4, S)]
FLINT = "stone #3b3631 rough=.35 bumpy=.3"


def flintlock(w, plate="military", cock="swan", mat="steel", pan=None, scale=1.0, out=2.95, state="half", bevel=.16, rainproof=False, spring=True, about=1.8, bridle=True, dog=False):
    """English and French flintlocks. cock: swan or ring; state: half, full (cocked) or fired (frizzen open); out: distance of the plate's face from the middle"""
    yb = w.barrel.r(1.8) - .02
    o = lambda h: out + h                                       # h = height above the plate
    P = [right(PLATE[plate], out - .5, out, mat, b=bevel, soft=plate == "round", g=.2)]
    for x, z in ((-5.9, -2.3), (6.6, -2.35)):
        P.append(screw((x, -o(0), z), (0, -1, 0), .4, .13, 20, mat))
    # pan: half bowl, open side up
    t, u = np.linspace(np.pi, 2 * np.pi, 13), np.linspace(0, np.pi / 2, 7)
    B = np.array([[(1.75 + 1.75 * np.cos(a) * (1 - .55 * (1 - math.cos(b)) ** 1.5), -(yb + (o(1.35) - yb) * math.sin(b)), -.05 + 1.3 * np.sin(a) * math.cos(b) ** .8) for a in t] for b in u])
    pm = pan or mat
    P.append(grid(B, mat=pm, flip=True))
    P.append(right([(.0, -.18), (3.5, -.18), (3.5, .02), (.0, .02)], yb, o(1.3), pm, b=.06, r=.25).bend(lambda v: np.c_[v[:, 0], v[:, 1], v[:, 2]]))
    if bridle:
        P.append(right([(3.1, -.55, .1), (3.4, -.1, .1), (4.4, -.1, S), (5.1, -.45, S), (4.9, -1.0, S), (4.2, -.95, S)], o(-.05), o(.42), pm, b=.08))
    # frizzen
    opened = state == "fired"
    F = [right([(.12, .06), (.5, .95, S), (1.0, 2.3, S), (1.95, 4.25, .08), (2.4, 4.1, .12), (1.62, 2.4, S), (1.12, 1.2, S), (1.3, .72, S), (2.0, .5, S), (3.3, .42, S), (3.75, .3), (3.7, .02)], yb + .12, o(1.35), mat, b=.09, g=.1),
         right([(2.6, .05), (2.7, .4, S), (3.8, .52, S), (4.7, .42, S), (5.5, .3, S), (5.75, -.1, S), (5.3, -.4, S), (4.75, -.72, S), (4.1, -.62, S), (3.7, .0)], o(-.02), o(.95), mat, b=.12, soft=True, g=.1)]
    F = join(F)
    F = F.bend(lambda v: np.c_[v[:, 0], v[:, 1] * (1 - .05 * np.clip(v[:, 2] - 2, 0, 3)), v[:, 2]])
    P.append(F.rot("y", 62, (4.55, 0, -.3)) if opened else F)
    P.append(screw((4.55, -o(.97), -.25), (0, -1, 0), .36, .12, 60, mat))
    if spring:
        s_ = [(8.35, -2.7), (7.7, -2.5), (6.4, -2.2), (4.6, -2.05), (2.9, -2.1), (2.35, -1.85), (2.65, -1.55), (4.0, -1.35), (5.2, -.98), (5.9, -.62), (6.3, -.72)]
        P.append(strap(s_, [.25, .75, .8, .8, .85, .85, .85, .85, .8, .75, .7], [.14, .2, .2, .22, .24, .26, .24, .2, .18, .15, .12], mat, 40).move(0, -o(.5), 0))
        P.append(screw((7.2, -o(.36), -2.38), (0, -1, 0), .3, .1, 80, mat))
    # cock with flint
    c = np.array([-2.7, -2.3])
    turned = dict(half=0, full=-24, fired=38)[state]
    q = [right([(x + c[0], z + c[1]) + tuple(r) for x, z, *r in (SWAN if cock == "swan" else RINGNECK)], o(.1), o(.95), mat, b=.2, soft=True, g=.12, step=.3, holes=[] if cock == "swan" else [[(x + c[0], z + c[1]) + tuple(r) for x, z, *r in HEART]])]
    jaw = lambda z, k, x0=-.35: [(x0, z - .2), (x0, z + .22), (k, z + .24, .15), (k + .15, z, .1), (k, z - .22, .15)]
    A, Bq = yb + .3, o(1.35)
    J = [right([(x + c[0], z + c[1]) + tuple(r) for x, z, *r in jaw(4.82, 2.2)], A, Bq, mat, b=.1, g=.1), right([(x + c[0], z + c[1]) + tuple(r) for x, z, *r in jaw(6.15, 2.0)], A + .05, Bq - .05, mat, b=.12, g=.1)]
    leather = [(-.15, 5.05), (-.35, 5.5, S), (-.15, 5.98), (1.55, 5.98, .1), (1.75, 5.62), (1.75, 5.38), (1.55, 5.05, .1)]
    J.append(right([(x + c[0], z + c[1]) + tuple(r) for x, z, *r in leather], A + .1, Bq - .1, w.get("flint_wrap", "leather #7a4a2c"), b=.1, soft=True, g=.1))
    fl = [(.6, 5.12), (.6, 5.88), (1.9, 5.85), (2.95, 5.42), (3.0, 5.3), (1.9, 5.1)]
    J.append(right([(x + c[0], z + c[1]) for x, z in fl], A + .22, Bq - .22, FLINT, b=.12, g=.1))
    ym = (A + Bq) / 2
    J.append(turn([(4.3, 0), (4.3, .3), (6.4, .3), (6.4, .5), (6.75, .55), (6.95, .42), (7.0, .3), (7.35, .52, S), (7.75, .55, S), (8.1, .35, S), (8.2, 0)], mat, seg=14).rot("y", -90).move(c[0] + .75, -ym, c[1]))
    J.append(post((c[0], -o(.9), c[1]), (0, -1, 0), .62, .16, mat, 18))
    J.append(screw((c[0], -o(1.05), c[1]), (0, -1, 0), .5, .14, 40, mat))
    P.append(join(q + J).rot("y", turned, (c[0], 0, c[1])))
    if dog:                                                     # hook behind the cock that holds it at half cock
        P += [right([(-8.3, -2.2, S), (-7.5, -1.7, S), (-6.6, -1.0, S), (-5.6, -.2, S), (-4.6, .1, .1), (-4.5, -.4, .1), (-5.2, -.9, S), (-5.7, -1.7, S), (-6.6, -2.4, S), (-7.6, -2.8, S)], o(.0), o(.42), mat, b=.09), screw((-7.4, -o(.44), -2.2), (0, -1, 0), .34, .12, 30, mat)]
    p = join(P)
    return p.scale(scale, (about, -yb, 0)) if scale != 1 else p


def panel(w, plate="military", scale=1.0, out=2.75, grow=.5, mat=None, left=True, both=True, about=1.8):
    """raised flat of wood round the lock, and its twin on the left side"""
    P = line(PLATE[plate], step=.5)[0]
    P = P if area(P) > 0 else P[::-1]
    P = inset(P, -grow)
    P = (P - (about, 0)) * scale + (about, 0)
    q = [(a, b, S) for a, b in P[::2]]
    m = mat or w.stock.mat
    r = [right(q, out - .9, out, m, b=.14, soft=True, g=.15)]
    if both:
        r.append(globals()["left"](q, out - .9, out, m, b=.14, soft=True, g=.15))
    return join(r)


HAMMER = [(1.25, -.3, S), (1.25, .7, S), (1.55, 2.2, S), (2.35, 3.6, S), (3.1, 4.15, S), (3.75, 4.1), (4.95, 4.62), (4.55, 5.72), (3.6, 5.5, S), (2.5, 5.75, S), (1.4, 6.5, S), (.35, 7.35, S), (-.25, 7.45, .1), (-.15, 6.95, S), (.55, 5.9, S), (1.0, 4.9, S), (.75, 3.6, S), (.05, 2.4, S), (-.7, 1.4, S), (-1.35, .4, S), (-1.15, -.85, S), (0, -1.4, S), (.95, -1.0, S)]


def percussion(w, mat="steel", plate="percussion", scale=1.0, out=2.95, cocked=False, cap=True, bolster=None, hammer=None, about=1.8, bevel=.12):
    """side lock with hammer, bolster and nipple; the hammer rests on the cap unless cocked"""
    yb = w.barrel.r(1.8) - .02
    P = [right(PLATE[plate], out - .5, out, mat, b=bevel, g=.2)]
    for x, z in ((-5.9, -2.3), (6.6, -2.3)):
        P.append(screw((x, -out, z), (0, -1, 0), .42, .13, 20, mat))
    bm = bolster or w.barrel.mat
    c = np.array([-2.7, -2.2])
    P.append(right([(.1, -1.2, S), (.2, .4, S), (.9, 1.35, S), (1.9, 1.5, S), (2.9, .9, S), (3.2, -.3, S), (2.5, -1.3, S), (1.2, -1.45, S)], yb - .6, out + .35, bm, b=.3, soft=True, g=.12))
    n0 = np.array([1.65, -out + .25, 1.25])
    d = np.array([-.42, -.12, 1.0])
    d = d / np.linalg.norm(d)
    P.append(turn([(-.1, .45), (.25, .45), (.3, .34), (.75, .26), (.95, .2), (.95, 0)], "steel", seg=12, b=.03).aim(n0, n0 + d, (1, 0, 0)))
    if cap:
        P.append(turn([(.45, .33), (1.02, .3), (1.05, 0)], "brass", seg=12, b=.03).aim(n0, n0 + d, (1, 0, 0)))
    H = [(x + c[0], z + c[1]) + tuple(r) for x, z, *r in (hammer or HAMMER)]
    q = [right(H, out + .08, out + .85, mat, b=.2, soft=True, g=.12, step=.3)]
    q[0] = q[0].bend(lambda v: v + np.c_[0 * v[:, 0], np.clip((v[:, 2] - .3) / 3, 0, 1) ** 1.5 * (.55), 0 * v[:, 0]])  # the head leans in over the nipple
    e = n0 + d * 1.0
    q.append(turn([(-.12, .3), (-.1, .5), (1.0, .52), (1.15, .4), (1.15, 0)], mat, seg=14, b=.05).aim(e, e + d, (1, 0, 0)))
    q.append(screw((c[0], -out - .85, c[1]), (0, -1, 0), .5, .15, 40, mat))
    q = join(q)
    P.append(q.rot("y", -48, (c[0], 0, c[1])) if cocked else q)
    p = join(P)
    return p.scale(scale, (about, -yb, 0)) if scale != 1 else p


# ---------------------------------------------------------------- bayonets, slings, sights
def blade(P, sections, mat="steel wear=.3"):
    """tapering blade along +X: sections [(x, outline (n, 2))]"""
    V = np.array([np.c_[np.full(len(o), x), o] for x, o in sections])
    return grid(V, wrap=True, mat=mat, caps=True, smooth=False)


def tri_blade(l=43.0, w=1.55, h=1.15, mat="steel wear=.3"):
    """three-edged blade with hollowed faces, flat side down, along +X from 0"""
    def o(k, hol):
        a = np.array([(w * k, 0), (0, h * k), (-w * k, 0)])
        out = []
        for i in range(3):
            p, q = a[i], a[(i + 1) % 3]
            m = (p + q) / 2
            c = a.mean(0)
            out += [p * .96 + c * .04, p + (m - p) * .5 + (c - m) * hol * .75, m + (c - m) * hol]
            out += [q + (m - q) * .5 + (c - m) * hol * .75]
        return np.array(out)
    S_ = [(0, .55, .05), (1.2, .9, .2), (3, 1.0, .32), (l * .5, .82, .32), (l * .9, .5, .25), (l * .975, .3, .1), (l, .04, 0)]
    return blade(None, [(x, o(k, d)) for x, k, d in S_], mat)


def cross_blade(l=52.0, r=.6, mat="steel wear=.3"):
    """needle blade with four ribs (Lebel, Mosin)"""
    a = np.arange(8) * np.pi / 4
    k = np.where(np.arange(8) % 2, .52, 1.0)
    f = lambda q: np.stack([np.cos(a) * k * q, np.sin(a) * k * q], 1)
    return blade(None, [(0, f(r)), (l * .5, f(r * .85)), (l * .93, f(r * .6)), (l, f(.03))], mat)


def knife_blade(l=40.0, h=2.3, t=.55, fuller=True, point="spear", curve=0.0, mat="steel wear=.3", edge=-1):
    """one-edged blade along +X, edge down (edge = -1), with fullers on both sides. point: spear, clip, butcher; curve: yataghan bend"""
    def o(hh, tt, fl):
        top, bot = hh * .42, -hh * .58
        q = [(tt, top - .06), (tt, top * .55), (tt * (1 - .55 * fl), top * .35), (tt * (1 - .55 * fl), -hh * .05), (tt, -hh * .14), (.03, bot)]
        q = q + [(-a, b) for a, b in q[::-1]] + [(-tt + .05, top), (tt - .05, top)]
        return np.array(q[::-1]) * (1, -edge)
    fl = 1.0 if fuller else 0.0
    st = [(0, 1, 1, 0), (1.5, 1, 1, 0), (2.4, 1, 1, fl), (l * .72, 1 if point != "butcher" else 1.18, .92, fl), (l * .8, 1 if point != "butcher" else 1.25, .85, 0)]
    st += {"spear": [(l * .9, .82, .7, 0), (l * .965, .48, .5, 0)], "clip": [(l * .88, .9, .7, 0), (l * .96, .5, .45, 0)], "butcher": [(l * .9, 1.05, .7, 0), (l * .97, .5, .5, 0)]}[point] + [(l, .03, .08, 0)]
    p = blade(None, [(x, o(h * a, t / 2 * b, c)) for x, a, b, c in st], mat)
    if curve:
        p = p.bend(lambda v: v + np.c_[0 * v[:, 0], 0 * v[:, 0], curve * np.sin(v[:, 0] / l * np.pi * 1.35) * (v[:, 0] / l) ** .6])
    return p


BAYONET = dict(                                                 # name: (type, blade length, height, extra)
    plug=("plug", 32, 3.2, {}),
    socket=("socket", 43, 1.55, {}), short=("socket", 36, 1.45, {}), french=("socket", 40.5, 1.5, {}), enfield=("socket", 44.5, 1.5, {}), springfield=("socket", 45.7, 1.5, {}), mosin=("mosin", 43, .75, {}),
    baker=("sword", 58, 2.9, dict(hilt="brass", guard="knuckle", point="spear", t=.75)), jaeger=("sword", 50, 3.4, dict(hilt="brass", guard="s", t=.7)), yataghan=("sword", 57, 2.9, dict(hilt="brass", guard="hook", curve=2.2, t=.8)),
    gras=("tblade", 52, 1.7, dict(hilt="wood", guard="hook")), lebel=("lebel", 52, .62, {}), smle=("sword", 43.2, 2.3, dict(hilt="wood", guard="plain", t=.55)), hooked=("sword", 43.2, 2.3, dict(hilt="wood", guard="hook", t=.55)), no4=("spike", 20, .5, {}),
    arisaka=("sword", 40, 2.3, dict(hilt="wood", guard="hook", t=.6)), mauser=("sword", 25, 2.4, dict(hilt="wood", guard="stub", t=.55)), seitengewehr=("sword", 52, 2.5, dict(hilt="wood", guard="stub", t=.6)), butcher=("sword", 37, 2.7, dict(hilt="wood", guard="stub", point="butcher", t=.6)),
    m1905=("sword", 40.6, 2.4, dict(hilt="wood", guard="plain", t=.6)), m1=("sword", 25.4, 2.3, dict(hilt="plastic", guard="plain", t=.6)), knife=("sword", 17, 2.2, dict(hilt="plastic", guard="plain", t=.5, point="clip")), ak=("sword", 20, 2.4, dict(hilt="plastic", guard="plain", t=.5)),
    carcano=("sword", 30, 2.2, dict(hilt="wood", guard="plain", t=.5)), kukri=("sword", 30, 3.4, dict(hilt="wood", guard="plain", t=.7)))


def bayonet(kind="socket", rm=1.08, mat="steel wear=.35", drop=None, wood=None):
    """bayonet for a muzzle at the origin (radius rm), blade along +X. Sword bayonets hang below the barrel, their ring round the muzzle"""
    ty, l, h, k = BAYONET[kind]
    if ty in ("socket", "mosin"):
        n = 10.8 if ty == "socket" else 6.8
        r = rm + .17
        p = [turn([(-n + .4, 0), (-n + .4, r + .16), (-n + 1.0, r + .16), (-n + 1.0, r), (-1.0, r), (-.6, r + .06), (.05, r + .06), (.05, rm - .1), (-n + .4, rm - .1)], mat, seg=20)]
        for a, b, c in ((-n + .5, -5.6, 100), (-5.6, -5.2, 70), (-5.4, -1.2, 40)):          # the bent slot for the stud
            p.append(slab([(a, -.17), (b, -.17), (b, .17), (a, .17)], -r - .015, -r + .1, "castiron #15110d", b=0).rot("x", c))
        e = np.array([3.4, -(r + 1.25), 0])
        p.append(tube(path([(-.9, -r + .15, 0), (.6, -r - .2, 0), (1.8, -r - .95, 0), (3.7, e[1], 0)], 14), np.linspace(.62, .5, 14), 12, mat, ry=None))
        b = tri_blade(l, h * .72, h * .8, mat) if ty == "socket" else cross_blade(l, h * .75, mat)
        p.append(b.rot("x", 90 if ty == "socket" else 0).move(e))
        return join(p)
    if ty == "plug":                                             # wooden handle in the muzzle
        q = np.array([(.5, 1.0), (4.0, 1.0), (l * .55, .82), (l * .85, .5), (l, .04)])
        o = lambda k: np.array([(.04, h / 2 * k), (.3 * k + .02, .1 * k), (.3 * k + .02, -.1 * k), (.04, -h / 2 * k), (-.04, -h / 2 * k), (-.3 * k - .02, -.1 * k), (-.3 * k - .02, .1 * k), (-.04, h / 2 * k)])
        return join([turn([(-3.0, 0), (-3.0, rm * .6), (.1, rm * .72), (.2, rm * 1.1), (1.6, rm * 1.45, S), (3.4, rm * 1.15, S), (4.3, rm * .8), (4.3, 0)], wood or "ash #a87d45", seg=18), turn([(4.2, 0), (4.2, rm * .95), (4.9, rm * .95), (4.9, 0)], "brass wear=.3", seg=18),
                     pipe([(4.9, 0, -3.4), (4.9, 0, 3.4)], .34, "brass wear=.3", 9), ball(.52, "brass wear=.3", 12).move(4.9, 0, 3.4), ball(.52, "brass wear=.3", 12).move(4.9, 0, -3.4), blade(None, [(x, o(k)) for x, k in q], mat).move(4.8, 0, 0)])
    if ty == "spike":
        r = rm + .22
        return join([turn([(-3.6, 0), (-3.6, r), (.3, r), (.3, rm - .1), (-3.6, rm - .1)], mat, seg=20), right([(-2.6, -r - .1), (-1.8, -r - .55, .2), (-.6, -r - .55, .2), (-.3, -r - .1)], -.5, .5, mat),
                     tube(path([(-1.2, 0, -r + .1), (.2, 0, -r - .35), (1.8, 0, -r - .75), (3.4, 0, -r - .8)], 12), np.linspace(.55, .5, 12), 12, mat), turn([(0, .5), (l * .92, .44), (l, .06), (l, 0)], mat, z=-r - .8, seg=12).move(3.2, 0, 0)])
    if ty == "lebel":
        d = drop or 2.6
        g = turn([(-13.4, 0), (-13.4, .85), (-12.9, 1.05), (-12.2, .95), (-11.8, .72), (-7, .85, S), (-2, .78), (-1.6, .95), (-.3, .95), (-.3, 0)], "silver #a9a69c rough=.4", z=-d, seg=16)
        return join([g, _ring_guard(rm, d, "hook", mat), cross_blade(l, h, mat).move(-.3, 0, -d)])
    d = drop or 2.7
    hil = {"brass": "brass wear=.3", "wood": wood or "walnut", "plastic": "rubber #17181a rough=.6"}[k.get("hilt", "wood")]
    p = [_ring_guard(rm, d, k.get("guard", "plain"), mat if k.get("hilt") != "brass" else "brass wear=.3")]
    if ty == "tblade":
        o = lambda q: np.array([(.09, -h * .55), (.12, h * .3), (.5, h * .36), (.5, h * .45), (-.5, h * .45), (-.5, h * .36), (-.12, h * .3), (-.09, -h * .55)]) * q
        p.append(blade(None, [(0, o(1)), (l * .85, o(.8)), (l * .96, o(.5)), (l, o(.03))], mat).move(-.3, 0, -d))
    else:
        p.append(knife_blade(l, h, k.get("t", .55), k.get("fuller", True), k.get("point", "spear"), k.get("curve", 0), mat).move(-.3, 0, -d))
    if k.get("hilt") == "brass":                                 # one-piece ribbed grip
        G = [(-.8, -d - 1.1), (-.8, -d + 1.15), (-9.5, -d + 1.0, S), (-11.6, -d + 1.25), (-13.0, -d + .7, S), (-13.2, -d - .9, S), (-12.0, -d - 1.75, S), (-10.6, -d - 1.35, S), (-6, -d - 1.35, S), (-3, -d - 1.05, S)]
        p.append(slab(G, -.85, .85, hil, b=.35, soft=True))
        p += [slab([(x, -d - 1.0), (x + .28, -d - 1.0), (x + .28, -d + .9), (x, -d + .9)], -.94, .94, hil, b=.08) for x in np.arange(-10.2, -1.6, .75)]
    else:
        G = [(-.8, -d - 1.0), (-.8, -d + 1.05), (-8.8, -d + 1.05), (-9.4, -d + 1.3, S), (-12.0, -d + 1.3, .2), (-12.4, -d + .4, S), (-12.0, -d - 1.3, .5), (-10.6, -d - 1.55, S), (-8.8, -d - 1.1, S)]
        p.append(slab(G, -.42, .42, mat, b=.1))
        G = [(-1.0, -d - 1.12, .3), (-1.0, -d + .98, .2), (-8.9, -d + .98, .2), (-9.2, -d - 1.1, .3)]
        p.append(slab(G, -1.02, 1.02, hil, b=.45, soft=True, g=.1))
        p += [screw((x, y, -d), (0, y, 0), .42, .08, 30, mat) for x in (-3.0, -7.0) for y in (-1.0, 1.0)]
    if k.get("guard") == "knuckle":
        p.append(strap([(-.6, -d - 1.2), (-1.5, -d - 3.2), (-6, -d - 4.0), (-11, -d - 3.6), (-12.8, -d - 1.6)], [.9, 1.3, .9, .8, .9], .3, hil))
    return join(p)


def _ring_guard(rm, d, kind, mat):
    """cross guard with the ring for the muzzle"""
    r = rm + .28
    lo = {"plain": -d - 2.0, "stub": -d - 1.5, "hook": -d - 3.4, "s": -d - 2.6, "knuckle": -d - 1.6}[kind]
    p = [slab([(-.85, lo, .2), (-.85, -r * .6), (0, -r * .6), (0, lo, .2)], -.62, .62, mat, b=.1),
         turn([(-.85, 0), (-.85, r + .1), (0, r + .1), (0, rm + .02), (-.85, rm + .02)], mat, seg=20)]
    if kind in ("hook", "s"):
        p.append(tube(path([(-.42, 0, lo + .5), (-.35, 0, lo - .1), (.35, 0, lo - .75), (1.3, 0, lo - .6), (1.7, 0, lo + .1)], 14), np.linspace(.42, .36, 14), 10, mat))
        p.append(ball(.5, mat, 12).move(1.7, 0, lo + .15))
    return join(p)


def sling(w, a, b, sag=7.0, wide=3.4, mat="leather #6b4527", t=.28, buckle="brass", keep=(.3,), n=46, swing=.8, fold=9.0):
    """strap from the front swivel a to the rear swivel b, hanging between them; ends folded back and fixed with studs"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = np.linspace(0, 1, 9)
    P = a + (b - a) * u[:, None]
    f = 4 * u * (1 - u)
    P[:, 2] -= sag * f ** .85
    P[:, 1] += swing * np.sin(u * np.pi * 1.0) * .6
    Q = path(P, n)
    p = [strap(Q, wide, t, mat, n)]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    T = np.gradient(Q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.cross(T, (0, 1, 0))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    up = N * np.sign(N[:, 2:3] + 1e-9)
    at = lambda s: (np.array([np.interp(s, d, Q[:, k]) for k in range(3)]), np.array([np.interp(s, d, up[:, k]) for k in range(3)]), np.array([np.interp(s, d, T[:, k]) for k in range(3)]))
    L = d[-1]
    for s0, s1 in ((0, fold), (L, L - fold)):                       # the end goes round the swivel and lies back on itself
        q = [at(s)[0] + at(s)[1] * (t * 1.05) for s in np.linspace(s0, s1, 7)]
        e, up0, tt = at(s0)
        o = -1 if s0 == 0 else 1
        q = [e + tt * o * .1, e + tt * o * .32 + up0 * t * .5] + q
        p.append(strap(np.array(q), wide * .97, t, mat, 18))
        for k in (.55, .8):
            c, uu, _ = at(s0 + (s1 - s0) * k)
            for y in (-wide * .22, wide * .22):
                p.append(rivets([c + uu * t * 1.6 + np.array([0, y, 0])], .3, buckle or "brass", [uu], .45))
                p.append(rivets([c - uu * t * .5 + np.array([0, y, 0])], .3, buckle or "brass", [-uu], .45))
    for k in keep:                                                  # loops and buckle
        c, uu, tt = at(L * k)
        f_ = np.stack([tt, np.cross(uu, tt), uu], 1)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = f_, c
        h = wide / 2 + .3
        p.append(pipe([(-1.2, -h, 0), (1.2, -h, 0), (1.2, h, 0), (-1.2, h, 0)], .2, buckle or mat, 7, 28, closed=True).xf(M))
        p.append(pipe([(0, -h, .1), (0, h, .1)], .16, buckle or mat, 6, 2).xf(M))
        p.append(strap([(2.4, -h + .1, .32), (2.4, h - .1, .32)], 1.0, .16, mat, 6, side=(1, 0, 0)).xf(M))
        p.append(strap([(2.4, -h + .1, -.32), (2.4, h - .1, -.32)], 1.0, .16, mat, 6, side=(1, 0, 0)).xf(M))
    return join(p)


def cord(P, r=.32, mat="rope #b9a681", lit=True, strands=3):
    """slow match along points; its first end glows"""
    P = path(np.asarray(P, float), max(24, len(P) * 10))
    p = [rope(P, r, strands, seg=6, mat=mat)]
    if lit:
        d = P[0] - P[1]
        d /= np.linalg.norm(d)
        p += [ball(r * 1.02, "plain #2a2523 rough=1", 10).move(P[0]), ball(r * .8, "fire #ff6a20 emit=6", 10).move(P[0] + d * r * .5), ball(r * .5, "plain #b9b2a8 rough=1", 8).move(P[0] + d * r * .95)]
    return join(p)


# ---------------------------------------------------------------- stocks of the muzzle-loaders
# name: (length of pull of the drawing, rungs from the butt to the wrist). The trigger stands at x = -6.2; see Stock for the values of a rung
BUTT = dict(
    english=(35, [(-41.9, -4.9, -41.2, -17.1, 2.5, 2.7, 2.7, .14), (-40, -4.6, -39, -16.1, 2.48, 2.6, 2.6, .16), (-32, -3.55, -31, -12.8, 2.25, 2.4, 2.4, .24), (-25.5, -2.75, -24.6, -9.9, 2.08, 2.3, 2.3, .26), (-22.2, -2.5, -21.4, -8.5, 2.0, 2.2, 2.3, .24), (-20.8, -2.75, -20.2, -7.9, 1.98, 2.1, 2.2, .1), (-19.2, -2.85, -18.8, -7.1, 2.02, 2.1, 2.2, 0), (-16.8, -2.15, -16.6, -6.35, 2.06, 2.1, 2.2, 0), (-13.5, -1.05, -13.5, -5.5, 2.14, 2.1, 2.2, 0)]),
    french=(34.5, [(-41.3, -5.9, -40.6, -17.9, 2.5, 3, 3, .1), (-39.5, -5.75, -38.6, -17.0, 2.45, 2.8, 2.8, .12), (-32, -4.9, -30.8, -13.2, 2.2, 2.6, 2.5, .2), (-25.5, -4.0, -24.6, -9.9, 2.05, 2.5, 2.3, .28), (-23.0, -3.75, -22.4, -8.9, 2.0, 2.4, 2.3, .34), (-21.6, -4.15, -21.2, -8.3, 1.98, 2.1, 2.2, .15), (-20.2, -4.05, -19.9, -7.8, 2.02, 2.1, 2.2, 0), (-17.4, -2.65, -17.2, -6.9, 2.05, 2.1, 2.2, 0), (-13.5, -1.15, -13.5, -5.6, 2.14, 2.1, 2.2, 0)]),
    prussian=(35, [(-41.6, -3.9, -41.0, -17.2, 2.7, 2.8, 2.8, .1), (-39.8, -3.7, -38.8, -16.2, 2.65, 2.7, 2.7, .12), (-32, -2.95, -30.6, -12.9, 2.4, 2.5, 2.5, .2), (-25.2, -2.2, -23.8, -9.6, 2.15, 2.4, 2.3, .28), (-22.4, -2.1, -21.2, -8.3, 2.05, 2.3, 2.3, .3), (-20.9, -2.75, -20.2, -7.7, 2.02, 2.1, 2.2, .1), (-19.4, -2.9, -19.0, -7.1, 2.05, 2.1, 2.2, 0), (-16.8, -2.1, -16.6, -6.3, 2.1, 2.1, 2.2, 0), (-13.5, -1.05, -13.5, -5.6, 2.18, 2.1, 2.2, 0)]),
    rifle=(34, [(-40.6, -5.6, -39.8, -17.2, 2.45, 2.8, 2.8, .12, .25), (-38.6, -5.4, -37.6, -16.4, 2.45, 2.7, 2.6, .14, .1), (-32, -4.7, -31, -13.6, 2.35, 2.5, 2.4, .2), (-25.5, -3.95, -24.6, -10.2, 2.15, 2.4, 2.3, .26), (-22.4, -3.7, -21.8, -8.9, 2.02, 2.3, 2.3, .26), (-20.9, -3.95, -20.5, -8.2, 1.95, 2.1, 2.2, .1), (-19.2, -3.55, -18.9, -7.4, 1.98, 2.1, 2.2, 0), (-16.4, -2.2, -16.3, -6.3, 2.02, 2.1, 2.2, 0), (-13.2, -1.0, -13.2, -5.4, 2.1, 2.1, 2.2, 0)]),
    kentucky=(34, [(-41.2, -8.0, -39.4, -18.6, 1.95, 2.5, 2.4, .1, .95), (-38.6, -7.2, -37.2, -17.6, 1.98, 2.5, 2.3, .12, .5), (-34, -6.2, -32.8, -15.4, 1.98, 2.4, 2.2, .16, .1), (-28.5, -4.95, -27.4, -12.4, 1.92, 2.3, 2.2, .22), (-24.2, -4.05, -23.4, -10.0, 1.82, 2.3, 2.2, .28), (-22.3, -4.25, -21.7, -9.0, 1.75, 2.1, 2.1, .12), (-20.4, -3.95, -20.0, -7.9, 1.72, 2.1, 2.1, 0), (-16.8, -2.2, -16.6, -6.1, 1.74, 2.1, 2.1, 0), (-13.2, -.9, -13.2, -5.0, 1.82, 2.1, 2.1, 0)]),
    hawken=(34, [(-41.0, -7.2, -39.4, -18.2, 2.1, 2.6, 2.4, .1, 1.05), (-38.4, -6.6, -37.1, -17.2, 2.12, 2.5, 2.4, .12, .6), (-34, -5.85, -32.7, -15.0, 2.12, 2.4, 2.3, .16, .1), (-28, -4.75, -26.8, -12.0, 2.05, 2.3, 2.3, .22), (-23.6, -4.0, -22.8, -9.7, 1.95, 2.3, 2.2, .28), (-21.8, -4.1, -21.2, -8.7, 1.9, 2.1, 2.2, .1), (-19.8, -3.6, -19.4, -7.6, 1.9, 2.1, 2.2, 0), (-16.4, -2.1, -16.2, -6.1, 1.92, 2.1, 2.2, 0), (-13.2, -.9, -13.2, -5.2, 2.0, 2.1, 2.2, 0)]),
    straight=(34.5, [(-41.4, -6.3, -40.8, -18.0, 2.4, 2.8, 2.7, .1), (-39.6, -6.05, -38.8, -17.1, 2.38, 2.7, 2.6, .12), (-32, -5.0, -31, -13.6, 2.2, 2.5, 2.4, .18), (-25.8, -4.1, -25, -10.5, 2.05, 2.4, 2.3, .24), (-23.4, -3.85, -22.8, -9.4, 1.98, 2.3, 2.3, .26), (-21.8, -4.15, -21.3, -8.7, 1.96, 2.1, 2.2, .1), (-20.0, -3.8, -19.6, -7.9, 1.98, 2.1, 2.2, 0), (-16.6, -2.3, -16.4, -6.5, 2.02, 2.1, 2.2, 0), (-13.3, -1.05, -13.3, -5.5, 2.1, 2.1, 2.2, 0)]),
    trade=(34, [(-40.6, -5.2, -40.0, -16.6, 2.2, 2.7, 2.6, .12), (-38.8, -4.95, -38.0, -15.7, 2.2, 2.6, 2.5, .14), (-31, -3.9, -30, -12.2, 2.05, 2.4, 2.3, .2), (-24.8, -3.1, -24, -9.4, 1.92, 2.3, 2.3, .22), (-22, -2.9, -21.4, -8.2, 1.88, 2.2, 2.2, .18), (-20.6, -3.1, -20.2, -7.7, 1.88, 2.1, 2.2, .05), (-19.0, -2.95, -18.7, -7.0, 1.9, 2.1, 2.2, 0), (-16.6, -2.1, -16.4, -6.1, 1.94, 2.1, 2.2, 0), (-13.3, -.95, -13.3, -5.3, 2.02, 2.1, 2.2, 0)]),
    fishtail=(33, [(-40.6, -.2, -38.0, -17.6, 2.15, 3, 3, 0, -.5), (-38.6, -.9, -36.4, -16.4, 2.15, 2.9, 2.9, 0, -.2), (-34, -2.1, -32.4, -13.6, 2.15, 2.8, 2.8, 0), (-28, -2.9, -27, -11.2, 2.15, 2.7, 2.7, 0), (-23, -2.7, -22.2, -9.5, 2.12, 2.7, 2.6, 0), (-19.6, -1.6, -19.0, -8.3, 2.1, 2.6, 2.5, 0), (-17.8, -1.7, -17.4, -7.6, 2.05, 2.3, 2.3, 0), (-16.2, -2.35, -16.0, -7.0, 2.0, 2.1, 2.2, 0), (-14.6, -1.95, -14.4, -6.4, 2.02, 2.1, 2.2, 0), (-13.0, -1.0, -13.0, -5.8, 2.1, 2.2, 2.3, 0)]),
    petronel=(26, [(-31.5, -6.2, -30.0, -14.2, 2.0, 2.6, 2.6, .05, .3), (-29.5, -5.8, -28.2, -13.6, 2.05, 2.5, 2.5, .08), (-25, -4.8, -24, -11.4, 2.05, 2.4, 2.4, .1), (-20.5, -3.5, -19.8, -8.9, 2.0, 2.3, 2.3, .05), (-16.6, -2.2, -16.2, -6.9, 1.98, 2.2, 2.2, 0), (-13.0, -1.0, -13.0, -5.6, 2.08, 2.2, 2.2, 0)]),
    jezail=(33, [(-39.6, -4.0, -33.2, -18.6, 1.55, 2.5, 2.5, 0, 1.6), (-37.8, -5.2, -32.0, -18.3, 1.62, 2.4, 2.4, 0, 1.2), (-34.6, -7.3, -29.6, -17.3, 1.72, 2.3, 2.3, 0, .5), (-30.6, -8.55, -26.6, -15.4, 1.78, 2.2, 2.2, 0), (-26.4, -8.0, -23.4, -13.0, 1.78, 2.1, 2.1, 0), (-22.4, -6.2, -20.2, -10.5, 1.76, 2.1, 2.1, 0), (-18.6, -3.9, -17.2, -8.1, 1.78, 2.1, 2.1, 0), (-15.4, -2.0, -14.8, -6.2, 1.84, 2.1, 2.1, 0), (-12.6, -.8, -12.4, -5.0, 1.95, 2.2, 2.2, 0)]),
    toradar=(38, [(-45.2, -6.2, -43.0, -15.4, 2.35, 1.7, 1.7, 0), (-43.6, -5.9, -41.6, -14.9, 2.3, 1.65, 1.65, 0), (-34, -4.3, -32.8, -12.0, 2.15, 1.6, 1.6, 0), (-24, -2.6, -23.2, -9.0, 2.0, 1.6, 1.6, 0), (-17, -1.4, -16.6, -6.8, 1.92, 1.7, 1.7, 0), (-13, -.7, -12.8, -5.6, 1.95, 2.0, 1.9, 0)]),
    persian=(36, [(-43.0, -5.8, -41.8, -13.0, 1.9, 2.3, 2.2, .1), (-41.4, -5.6, -40.4, -12.6, 1.88, 2.2, 2.2, .1), (-33, -4.4, -32.4, -10.4, 1.78, 2.2, 2.1, .12), (-25, -3.3, -24.6, -8.3, 1.7, 2.1, 2.1, .1), (-18, -2.2, -17.8, -6.5, 1.66, 2.1, 2.1, .05), (-13, -.9, -13, -5.2, 1.78, 2.1, 2.1, 0)]),
    omani=(33, [(-40.2, -5.3, -39.8, -10.6, 2.35, 2.1, 2.1), (-39.4, -5.4, -39.0, -10.4, 2.2, 2.1, 2.1), (-37.6, -5.7, -37.2, -9.6, 1.75, 2, 2), (-31, -4.9, -30.8, -8.6, 1.6, 2, 2), (-24, -3.6, -23.8, -7.4, 1.6, 2, 2), (-17, -1.9, -16.9, -6.0, 1.68, 2, 2), (-12.6, -.7, -12.6, -5.0, 1.82, 2.1, 2.1)]),
    teppo=(22, [(-28.6, -5.2, -25.0, -13.2, 1.5, 4, 3.4, .1), (-27.6, -5.0, -24.2, -12.6, 1.52, 4, 3.4, .1), (-24.0, -4.2, -21.4, -10.6, 1.58, 3.8, 3.2, .1), (-20.0, -3.2, -18.4, -8.7, 1.62, 3.6, 3.0, .08), (-16.4, -2.0, -15.6, -7.0, 1.66, 3.4, 2.8, .05), (-12.6, -.7, -12.4, -5.6, 1.75, 3.2, 2.6, 0)]),
    malay=(24, [(-31.4, -8.6, -26.4, -16.6, 1.75, 2.6, 2.6, 0, .5), (-30.2, -8.3, -25.6, -15.8, 1.75, 2.5, 2.5, 0, .2), (-27.4, -7.6, -23.6, -13.8, 1.75, 2.4, 2.4, 0), (-23.6, -6.2, -21.0, -11.4, 1.76, 2.3, 2.3, 0), (-19.4, -4.2, -17.8, -9.0, 1.8, 2.3, 2.3, 0), (-15.6, -2.1, -15.0, -6.9, 1.84, 2.3, 2.3, 0), (-12.4, -.7, -12.3, -5.6, 1.92, 2.4, 2.4, 0)]),
    chinese=(17, [(-24.8, -13.6, -20.6, -16.2, 1.75, 2.1, 2.1, 0, -.5), (-24.2, -12.8, -19.9, -15.4, 1.72, 2.1, 2.1), (-22.6, -10.2, -18.3, -13.0, 1.6, 2.1, 2.1), (-20.2, -7.0, -16.4, -10.2, 1.58, 2.1, 2.1), (-17.0, -4.0, -14.2, -7.8, 1.65, 2.1, 2.1), (-13.2, -1.6, -11.8, -6.2, 1.78, 2.2, 2.2), (-10.6, -.3, -10.0, -5.3, 1.9, 2.4, 2.3)]),
    ottoman=(33, [(-40.4, -4.6, -39.2, -14.2, 2.3, 1.75, 1.7, .22), (-38.8, -4.4, -37.8, -13.7, 2.28, 1.75, 1.7, .22), (-30, -3.4, -29.2, -11.0, 2.12, 1.75, 1.7, .22), (-22, -2.4, -21.4, -8.6, 1.95, 1.8, 1.8, .18), (-16.4, -1.5, -16.0, -6.7, 1.9, 1.95, 1.95, .1), (-12.8, -.7, -12.7, -5.5, 1.95, 2.1, 2.1, 0)]),
    caucasian=(32, [(-39.6, -4.3, -38.8, -9.9, 1.75, 2.6, 2.4, .1), (-38.2, -4.2, -37.6, -9.5, 1.65, 2.5, 2.4, .1), (-34, -3.7, -33.6, -8.1, 1.5, 2.3, 2.3, .08), (-26, -2.9, -25.8, -6.8, 1.46, 2.2, 2.2, .05), (-18, -1.8, -17.8, -5.6, 1.5, 2.1, 2.1, 0), (-12.6, -.6, -12.6, -4.7, 1.7, 2.1, 2.1, 0)]),
    moroccan=(29, [(-37.6, 1.6, -31.0, -17.4, 1.7, 3.4, 3.4, 0, 1.3), (-35.6, .2, -29.8, -16.0, 1.72, 3.2, 3.2, 0, .8), (-31, -1.6, -26.8, -12.8, 1.76, 2.9, 2.9, 0, .2), (-25, -2.4, -22.4, -9.8, 1.78, 2.6, 2.6, 0), (-19, -1.9, -17.6, -7.4, 1.78, 2.4, 2.4, 0), (-13, -.8, -12.6, -5.4, 1.88, 2.3, 2.3, 0)]),
    mauser=(33, [(-39.9, -5.9, -39.1, -18.4, 2.35, 2.7, 2.6, .1), (-38.2, -5.75, -37.2, -17.7, 2.33, 2.6, 2.5, .12), (-31, -5.0, -30.0, -14.8, 2.18, 2.4, 2.4, .18), (-25.4, -4.35, -24.4, -12.2, 2.05, 2.3, 2.3, .22), (-22.2, -4.0, -21.2, -10.9, 1.98, 2.2, 2.2, .24), (-20.4, -4.25, -19.2, -10.5, 1.95, 2.1, 2.2, .1), (-18.4, -4.0, -16.9, -10.05, 1.98, 2.1, 2.2, 0), (-16.0, -3.35, -14.6, -8.5, 2.0, 2.1, 2.2, 0), (-13.2, -2.6, -12.2, -6.9, 2.05, 2.2, 2.3, 0), (-10.0, -1.9, -9.4, -6.2, 2.15, 2.6, 2.6, 0)]),
    service=(33, [(-39.8, -6.1, -39.0, -18.2, 2.35, 2.7, 2.6, .1), (-38.0, -5.9, -37.1, -17.4, 2.33, 2.6, 2.5, .12), (-31, -5.1, -30.0, -14.2, 2.18, 2.4, 2.4, .18), (-25.0, -4.4, -24.2, -11.5, 2.05, 2.3, 2.3, .22), (-22.0, -4.05, -21.2, -10.2, 1.98, 2.2, 2.2, .24), (-20.2, -4.3, -19.6, -9.5, 1.95, 2.1, 2.2, .1), (-18.0, -3.95, -17.6, -8.6, 1.98, 2.1, 2.2, 0), (-14.6, -2.95, -14.4, -7.3, 2.0, 2.1, 2.2, 0), (-11.6, -2.15, -11.5, -6.5, 2.08, 2.2, 2.3, 0), (-9.6, -1.75, -9.5, -6.1, 2.15, 2.6, 2.6, 0)]),
    lee=(33, [(-39.9, -5.6, -39.3, -18.0, 2.5, 2.6, 2.6, .08), (-38.4, -5.3, -37.6, -17.2, 2.45, 2.5, 2.5, .1), (-31, -4.75, -30.0, -14.4, 2.25, 2.4, 2.4, .16), (-25.0, -4.25, -24.0, -12.0, 2.1, 2.3, 2.3, .2), (-22.0, -4.1, -20.8, -11.0, 2.0, 2.2, 2.2, .2), (-20.2, -4.35, -18.8, -10.8, 1.95, 2.1, 2.2, .08), (-18.4, -4.2, -16.8, -10.2, 1.92, 2.1, 2.1, 0), (-15.8, -3.55, -14.4, -8.4, 1.9, 2.1, 2.1, 0), (-13.6, -2.95, -12.8, -7.4, 1.95, 2.2, 2.2, 0), (-11.8, -2.5, -11.6, -6.9, 2.0, 2.3, 2.3, 0)]),
    lever=(33, [(-39.2, -5.9, -37.9, -16.6, 1.95, 2.6, 2.4, .08, .7), (-37.4, -5.6, -36.2, -15.7, 1.95, 2.5, 2.4, .1, .4), (-31, -4.75, -30, -12.8, 1.92, 2.4, 2.4, .14), (-25.4, -4.0, -24.6, -10.4, 1.88, 2.3, 2.3, .18), (-22.6, -3.7, -22.0, -9.2, 1.84, 2.2, 2.2, .16), (-20.8, -3.75, -20.4, -8.5, 1.8, 2.1, 2.2, .04), (-17.0, -2.9, -16.8, -7.1, 1.78, 2.2, 2.2, 0), (-13.2, -2.05, -13.2, -6.1, 1.78, 2.8, 2.8, 0)]),
    ak=(31, [(-37.4, -4.9, -36.5, -16.4, 2.1, 2.8, 2.6, .08), (-35.6, -4.55, -34.6, -15.6, 2.1, 2.7, 2.5, .1), (-29, -3.5, -28.2, -12.6, 2.0, 2.5, 2.4, .12), (-23, -2.45, -22.4, -9.2, 1.9, 2.6, 2.5, .1), (-19.4, -1.6, -19.2, -6.4, 1.75, 3.0, 2.8, .04)]),
    fal=(34, [(-40.6, -2.7, -40.1, -14.8, 1.95, 2.9, 2.7, .06), (-38.6, -2.4, -37.8, -14.0, 1.98, 2.8, 2.6, .08), (-33, -1.9, -32.2, -12.0, 1.95, 2.7, 2.5, .08), (-27.5, -1.2, -26.8, -9.4, 1.88, 2.8, 2.6, .06), (-23.4, -.9, -23.2, -6.6, 1.78, 3.2, 3.0, 0)]),
    inline=(33.5, [(-40.0, 1.3, -39.6, -11.6, 1.85, 3.2, 2.8, .04), (-38.4, 1.45, -37.6, -10.9, 1.9, 3.1, 2.7, .06), (-32, 1.5, -31.2, -8.4, 1.85, 3.0, 2.7, .06), (-24, 1.5, -23.6, -5.2, 1.75, 3.2, 2.9, .02), (-18, 1.5, -18, -3.2, 1.7, 3.6, 3.4, 0)]),
    pistol=(12, [(-20.6, -9.2, -16.4, -12.4, 1.95, 2.1, 2.1, 0, -.75), (-19.9, -8.4, -15.6, -11.5, 1.95, 2.1, 2.1), (-18.4, -6.6, -14.4, -9.8, 1.7, 2.1, 2.1), (-16.2, -4.5, -12.9, -8.0, 1.55, 2.1, 2.1), (-13.4, -2.5, -11.3, -6.6, 1.62, 2.1, 2.1), (-10.4, -.9, -9.4, -5.5, 1.85, 2.2, 2.2)]),
    puffer=(10, [(-19.8, -4.2, -18.2, -9.0, 1.7, 2, 2), (-18.6, -3.8, -17.0, -8.4, 1.65, 2, 2), (-14.6, -2.2, -13.4, -6.8, 1.75, 2.1, 2.1), (-10.4, -.6, -9.8, -5.6, 1.95, 2.2, 2.2)]),
)


def rungs(style, pull=None, drop=0.0, thick=1.0, tall=1.0, wrist=1.0, trig=-6.2, shift=0.0, up=0.0):
    """rungs of a butt style. pull: length of pull in cm; drop lowers the butt; thick and tall scale the butt, wrist the thin part; shift and up move all"""
    P0, R = BUTT[style]
    k = (pull or P0) / P0
    x0 = R[-1][0]
    out = []
    for r in R:
        r = list(r) + [0, 0, 0, 0, 2, 2.4, 2.4, 0, 0][len(r):]
        u = np.clip((r[0] - x0) / (R[0][0] - x0), 0, 1)              # 0 at the wrist .. 1 at the butt
        m, h = (r[1] + r[3]) / 2, (r[1] - r[3]) / 2
        h *= wrist + (tall - wrist) * min(1, u * 1.6)
        r[1], r[3] = m + h - drop * u, m - h - drop * u
        r[4] *= wrist + (thick - wrist) * min(1, u * 1.6)
        r[0], r[2] = x0 + (r[0] - x0) * (1 + (k - 1) * (P0) / (P0 - (trig - x0))), x0 + (r[2] - x0) * (1 + (k - 1) * P0 / (P0 - (trig - x0)))
        r[0], r[2], r[1], r[3] = r[0] + shift, r[2] + shift, r[1] + up, r[3] + up
        out.append(tuple(r))
    return out


def cheek(w, x0=-36.0, x1=-21.5, z=None, h=.75, left=True):
    """cheek piece: a raised field with a crisp lower edge on the left side of the butt (bends the stock, call it before the fittings)"""
    s = w.stock
    P = s.P.reshape(-1, 3)
    x = P[:, 0]
    i = np.repeat(np.arange(s.P.shape[0]), s.n)
    top, low = s.P[:, :, 2].max(1)[i], s.P[:, :, 2].min(1)[i]
    u = np.clip((x - x0) / (x1 - x0), 0, 1)
    edge = np.sin(np.pi * u) ** .55
    q = (P[:, 2] - low) / (top - low)
    lim = .36 + .2 * (2 * u - 1) ** 2
    a = np.clip((q - lim) / .06, 0, 1)
    a = a * a * (3 - 2 * a) * np.clip((1.02 - q) / .25, 0, 1) * edge * h
    side_ = P[:, 1] > .2 if left else P[:, 1] < -.2
    P[:, 1] += np.where(side_, a, 0) * (1 if left else -1)
    s.P = P.reshape(s.P.shape)
    s.part.v[:len(P)] = P
    if hasattr(s, "N"):
        del s.N


def foresight(w, x, kind="blade", mat=None, h=.75, r=None):
    """blade, stud (square bayonet stud), barley (blade on a base), hood, ears; r = height it stands on (default: top of the barrel)"""
    r = w.barrel.r(x) if r is None else r
    m = mat or w.barrel.mat
    if kind == "stud":
        return slab([(x - .45, r - .1), (x + .45, r - .1), (x + .45, r + .38), (x - .45, r + .38)], -.32, .32, m, b=.06)
    if kind == "blade":
        return slab([(x - 1.0, r - .06), (x + .9, r - .06), (x + .8, r + h * .55, .15), (x + .1, r + h, .2), (x - .5, r + h * .5, S)], -.14, .14, m, b=.05)
    p = [slab([(x - 1.1, r - .15), (x + 1.1, r - .15), (x + 1.0, r + .32), (x - 1.0, r + .32)], -.62, .62, m, b=.07), slab([(x - .55, r + .3), (x + .5, r + .3), (x + .12, r + .3 + h, .08), (x - .2, r + .3 + h, .08)], -.12, .12, m, b=.03)]
    if kind == "ears":
        for s_ in (-1, 1):
            p.append(slab([(x - .9, r), (x + .9, r), (x + .55, r + h + .75, .3), (x - .55, r + h + .75, .3)], -.09, .09, m, b=.03).rot("x", -7 * s_, (0, 0, r)).move(0, s_ * .62, 0))
    if kind == "hood":
        t = np.linspace(np.pi * 1.28, -np.pi * .28, 17)
        R = np.array([[(X, math.cos(a) * q * .78, r + .95 + math.sin(a) * q * .78) for a in t] for X, q in ((x - 1.0, .9), (x - 1.0, 1), (x + 1.0, 1), (x + 1.0, .9), (x - 1.0, .9))])
        p.append(grid(R, mat=m))
    return join(p)


def rearsight(w, x, kind="notch", mat=None, up=0.0, r=None):
    """notch (small V), leaf (folding leaves), ladder (long flat ladder), tangent (sloping leaf on a base with a slide), lange (German curved ramps)"""
    r = w.barrel.r(x) if r is None else r
    m = mat or w.barrel.mat
    if kind == "notch":
        p = slab([(-.75, -.1), (.75, -.1), (.75, .28), (.42, .62, .1), (.1, .3, .03), (-.1, .3, .03), (-.42, .62, .1), (-.75, .28)], -.16, .16, m, b=.04).rot("z", 90)
        return join([p.move(x, 0, r), slab([(x - .1, r - .1), (x + 1.5, r - .1), (x + 1.4, r + .12), (x, r + .25)], -.55, .55, m, b=.05)])
    if kind == "leaf":
        p = [slab([(x - 1.2, r - .15), (x + 2.6, r - .15), (x + 2.4, r + .3), (x - 1.0, r + .3)], -.7, .7, m, b=.08)]
        p.append(slab([(-.8, 0), (.8, 0), (.8, 1.0, .25), (.12, 1.15), (0, .85), (-.12, 1.15), (-.8, 1.0, .25)], -.09, .09, m, b=.03).rot("z", 90).move(x - .4, 0, r + .2))
        p.append(slab([(x + .1, r + .28), (x + 2.2, r + .28), (x + 2.2, r + .42), (x + .1, r + .42)], -.6, .6, m, b=.04))
        return join(p)
    if kind == "ladder":
        p = [slab([(x - 1.0, r - .15), (x + 6.4, r - .15), (x + 6.4, r + .3), (x + .6, r + .3), (x + .5, r + .75, .2), (x - .6, r + .75, .2), (x - 1.0, r + .4)], -.72, .72, m, b=.07)]
        o = [(x, -.62, .15), (x + 6.6, -.62, .3), (x + 6.6, .62, .3), (x, .62, .15)]
        l = slab(o, -.1, .1, m, b=.04, holes=[[(x + .8, -.32), (x + 5.8, -.32), (x + 5.8, .32), (x + .8, .32)]]).rot("x", 90)
        l = join([l, slab([(x + 1.2, -.14), (x + 2.0, -.14), (x + 2.0, .14), (x + 1.2, .14)], -.78, .78, m, b=.05)]).move(0, 0, r + .42)
        p.append(l.rot("y", -up, (x, 0, r + .4)))
        return join(p)
    if kind == "tangent":
        p = [slab([(x - 1.1, r - .2), (x + 7.4, r - .2), (x + 7.2, r + .25), (x + 5.6, r + .35, S), (x + 3.0, r + .7, S), (x + .4, r + .85), (x - .9, r + .85, .2)], -.85, .85, m, b=.08),
             slab([(x - .4, r + .92), (x + 7.0, r + .38), (x + 7.1, r + .56), (x + .3, r + 1.12), (x - .2, r + 1.42, .1), (x - .45, r + 1.42, .1)], -.62, .62, m, b=.05),
             slab([(x + 1.6, r + .68), (x + 2.6, r + .6), (x + 2.6, r + 1.1), (x + 1.6, r + 1.18)], -1.0, 1.0, m, b=.08)]
        return join(p)
    p = [slab([(x - 1.2, r - .2), (x + 8.6, r - .2), (x + 8.5, r + .2, .2), (x + 6.8, r + .55, S), (x + 4.6, r + 1.05, S), (x + 2.4, r + 1.7, S), (x + .4, r + 1.95, .4), (x - 1.0, r + 1.3, S)], y, y + s_, m, b=.07) for y, s_ in ((.55, .3), (-.85, .3))]
    p += [slab([(x - 1.0, r + 1.1), (x + .2, r + 1.75), (x + 6.6, r + .45), (x + 6.6, r + .25), (x, r + 1.45), (x - .9, r + .9)], -.5, .5, m, b=.05), turn([(-1.05, 0), (-1.05, .42), (1.05, .42), (1.05, 0)], m, seg=14).rot("z", 90).move(x + 2.2, 0, r + 1.5),
          slab([(x - 1.0, r - .1), (x + 8.0, r - .1), (x + 8.0, r + .2), (x - 1.0, r + .2)], -.8, .8, m, b=.05)]
    return join(p)


# ---------------------------------------------------------------- side-lock guns
def lock_wood(w, out=2.62, r=1.75, low=-4.6, x0=-10.0, s=1.0, deep=0.0):
    """rungs of the wood round lock and breech"""
    k = r / 1.75
    return [(x0, .1 * k, x0, low - .4, out - .27, 2.4, 2.5), (-7.5, .95 * k, -7.5, low - .2, out - .07, 3.4, 3.2), (-1, 1.3 * k, -1, low, out, 4.5, 3.4), (7.0 * s, .6 * k, 7.0 * s, low + .2, out - .12, 5, 3.4), (10.5 * s, .15, 10.5 * s, low + .6 - deep, out - .57, 6, 2.6)]


def barrel_of(o):
    """barrel from the options: barrel (length), breech, muzzle (radii), form: round, oct, octround, swamped, flared, tulip, bell, cannon"""
    L, a, b, f = o["barrel"], o.get("breech", 1.72), o.get("muzzle", 1.08), o.get("form", "round")
    if o.get("stations"):
        return Barrel(o["stations"], o.get("cal", .8), o.get("bmat", "steel wear=.3"))
    m = a + (b - a) * .62
    if f == "round":
        st = [(0, a), (3, a * .985), (12, a * .9), (L * .2, m), (L * .55, b + (m - b) * .35), (L, b)]
    elif f == "breeched":                                        # military barrel with flats at the breech
        st = [(0, a, 8), (o.get("flats", 9.0), a * .93, 8), (o.get("flats", 9.0) + .8, a * .93), (L * .2, m), (L * .55, b + (m - b) * .35), (L, b)]
    elif f == "oct":
        st = [(0, a, 8), (L, b, 8)]
    elif f == "octround":
        c = o.get("flats", L * .28)
        q = a + (b - a) * .5
        st = [(0, a, 8), (c, q, 8), (c + .02, q), (c + .3, q + .1), (c + .8, q + .1), (c + 1.1, q - .02), (c + 1.5, q + .06), (c + 1.9, q - .04), (L * .65, b + (q - b) * .3), (L, b)]
    elif f == "swamped":
        st = [(0, a, 8), (L * .35, b * 1.02, 8), (L * .7, b * .96, 8), (L, b * 1.16, 8)]
    elif f == "flared":                                          # Indian and Persian: round with a moulded muzzle
        st = [(0, a), (4, a * .97), (L * .3, m), (L * .8, b), (L - 5.2, b), (L - 5.1, b + .22), (L - 4.6, b + .22), (L - 4.5, b + .02), (L - 1.6, b + .32), (L - .5, b + .45), (L, b + .4)]
    elif f == "tulip":                                           # Japanese: octagon that swells at the muzzle
        st = [(0, a, 8), (L * .5, m, 8), (L - 5.4, b, 8), (L - 5.0, b * 1.08, 8), (L - 1.4, b * 1.32, 8), (L, b * 1.3, 8)]
    elif f == "bell":
        st = [(0, a, 8), (L * .3, a * .86, 8), (L * .3 + .1, a * .86), (L * .3 + .5, a * .95), (L * .3 + .9, a * .95), (L * .3 + 1.2, a * .82), (L * .72, a * .84), (L * .88, a * .84 + (b - a * .84) * .38), (L * .96, a * .84 + (b - a * .84) * .75), (L, b)]
    elif f == "step":                                            # Mauser: cylinders with short cones
        st = [(0, a), (3.6, a), (4.4, a * .84), (L * .2, a * .8), (L * .2 + .6, a * .72), (L * .45, a * .69), (L * .45 + .5, b * 1.12), (L * .8, b * 1.06), (L, b)]
    elif f == "taper":
        st = [(0, a), (3.2, a * .98), (6, a * .86), (L * .22, a * .74), (L * .6, b * 1.12), (L, b)]
    else:                                                        # cannon: rings
        st = [(0, a), (1, a), (1.05, a * 1.08), (1.8, a * 1.08), (1.85, a * .97), (L * .3, m), (L * .3 + .05, m * 1.1), (L * .3 + .8, m * 1.1), (L * .3 + .85, m), (L - 3.4, b), (L - 3.3, b * 1.16), (L - 2.6, b * 1.16), (L - 2.5, b), (L - .9, b * 1.18), (L, b * 1.24)]
    return Barrel(st, o.get("cal", 1.8), o.get("bmat", "steel wear=.3"))


def longarm(w):
    """assembly of every gun with a lock at the side and the barrel in a wooden stock (matchlock to rifled musket)"""
    o, g = w.o, w.get
    L, rb = o["barrel"], o.get("breech", 1.72)
    metal, furn = g("metal", "steel wear=.35"), g("furn", "brass wear=.3")
    w.barrel = B = barrel_of(o)
    end, tail = g("half") or L - g("bare", 11.0), g("tail", 30.0)
    ls, out = g("lock_size", 1.0), g("wide", 2.62)
    low = g("low", -4.6)
    R = rungs(g("butt", "english"), g("pull"), g("drop", 0.0), g("thick", 1.0), g("tall", 1.0), g("wrist", 1.0))
    R += lock_wood(w, out, rb, low, max(-10.0, R[-1][0] + 2.2), g("lock_len", 1.0))
    rod = g("rod", "steel")
    if end > 16:
        R += fore(w, 14 * g("lock_len", 1.0), end, tail if rod else None, g("side", .36), g("rod_r", .38), g("fore_deep"))
    w.stock = Stock(R, g("wood", "walnut gloss=.12 wear=.3"), n=g("sides", 32))
    if g("cheek"):
        cheek(w, **(g("cheek") if isinstance(g("cheek"), dict) else {}))
    rz = lambda x: -B.r(x) - .62 - g("rod_r", .38) * .45
    w.bodies = [lambda x: w.stock.at(x)[:, 1:] if x <= end else None, lambda x: B.ring(x) if x > -.2 else None]
    if rod:
        w.bodies.append(lambda x: ring(14, g("rod_r", .38) + .04) + (0, rz(x)) if x > tail else None)
    w.add(w.stock.part, B.part)
    face = out + .3 * ls                                          # face of the lock plate
    lock = g("lock", "flint")
    k = dict(g("lock_opts") or {})
    if g("panels", True):
        both = g("side_plate") is not None
        w.add(panel(w, k.get("plate", "military" if lock == "flint" else "percussion"), ls, face - .18, both=both))
        if both:
            o["panel_face"] = face - .18
    yb = B.r(1.8)
    w.add(LOCKS[lock](w, scale=ls, out=yb + (face - yb) / ls, mat=g("lock_mat", metal), **k))
    if g("pommel"):
        w.add(pommel(w, **{**dict(mat=furn), **g("pommel")}))
    elif g("butt_plate", True):
        w.add(butt_plate(w, **{**dict(mat=furn), **(g("butt_plate") if isinstance(g("butt_plate"), dict) else {})}))
    if g("guard", True):
        w.add(guard(w, **{**dict(mat=furn), **(g("guard") if isinstance(g("guard"), dict) else {})}))
    if g("trigger", True):
        t = {**dict(mat=metal), **(g("trigger") if isinstance(g("trigger"), dict) else {})}
        w.add(trigger(w, **t))
        if g("triggers", 1) == 2:                                # set trigger behind the first one
            w.add(trigger(w, **{**t, "x": t.get("x", -6.2) - 1.7, "curve": -.35, "l": 2.3}))
    if g("tang", True):
        w.add(tang(w, **{**dict(mat=metal), **(g("tang") if isinstance(g("tang"), dict) else {})}))
    if g("side_plate"):
        w.add(side_plate(w, **{**dict(mat=furn), **(g("side_plate") if isinstance(g("side_plate"), dict) else dict(kind=g("side_plate")))}))
    if rod:
        w.add(ramrod(w, tail, g("rod_end", L - .8), g("rod_r", .38), rod, g("rod_tip", "button") if not g("rod_wood") else "horn"))
    if g("half"):                                                # rib under the bare part of the barrel
        w.add(slab([(end - .3, -B.r(end) - .72), (L - .6, -B.r(L) - .72), (L - .6, -B.r(L) + .15), (end - .3, -B.r(end) + .15)], -.5, .5, B.mat, b=.08))
    for i, x in enumerate(g("pipes") or []):
        x = x if x >= 0 else L + x
        w.add(pipe_ring(w, x, mat=furn, tail=i == 0 and x < end, l=3.4 if i < len(o["pipes"]) - 1 or not g("long_pipe") else g("long_pipe"), flare=.22 if i == len(o["pipes"]) - 1 else 0))
    for q in g("bands") or []:
        x, l, *r = q
        x = x if x >= 0 else L + x
        r = r[0] if r else {}
        w.add(band(w, x - l / 2, x + l / 2, **{**dict(mat=furn), **{a: b for a, b in r.items() if a not in ("swivel", "screw", "spring")}}))
        if r.get("swivel"):
            w.add(swivel((x, 0, w.girth(x)[:, 1].min() - .5), mat=metal), slab([(x - .5, w.girth(x)[:, 1].min() - .75, .2), (x + .5, w.girth(x)[:, 1].min() - .75, .2), (x + .5, w.girth(x)[:, 1].min() + .1), (x - .5, w.girth(x)[:, 1].min() + .1)], -.42, .42, r.get("mat", furn), b=.08))
        if r.get("screw"):
            z = w.girth(x)[:, 1].min()
            w.add(turn([(-.95, 0), (-.95, .3), (.95, .3), (.95, 0)], metal, seg=10).rot("z", 90).move(x, 0, z - .22), slab([(x - .42, z - .55, .2), (x + .42, z - .55, .2), (x + .42, z + .1), (x - .42, z + .1)], -.6, .6, r.get("mat", furn), b=.08))
        if r.get("spring"):                                       # band spring let into the lock side
            y, _ = w.stock.side(x - l / 2 - 2.5, -.55)
            w.add(right([(x - l / 2 - 5.2, -.75), (x - l / 2 - 5.2, -.35), (x - l / 2 - .1, -.3), (x - l / 2 - .1, -.8)], -y[0] - .1, -y[0] + .1, metal, b=.05))
    if g("cap"):
        w.add(nose_cap(w, **{**dict(mat=furn), **(g("cap") if isinstance(g("cap"), dict) else {})}))
    for x in g("keys") or []:
        w.add(key(w, x, metal, g("key_plate")))
    if g("fore_sight", "blade"):
        w.add(foresight(w, g("fore_x", L - 3.5), g("fore_sight", "blade"), g("sight_mat")))
    if g("rear_sight"):
        w.add(rearsight(w, g("rear_x", 14.0), g("rear_sight"), g("sight_mat")))
    if g("scroll"):                                              # finger rail behind the trigger guard
        z = w.stock.low
        w.add(strap([(-10.4, z(-10.4) - .5), (-11.4, z(-11.4) - 1.5), (-14.0, z(-14) - 1.9), (-18.0, z(-18) - 1.7), (-20.6, z(-20.6) - .9), (-21.6, z(-21.6) + .05)], [1.0, 1.2, 1.1, 1.1, 1.3, .9], .32, furn, 40))
    if g("patch"):
        w.add(patch_box(w, **{**dict(mat=furn), **g("patch")}))
    if g("stars"):
        w.add(inlays(w, [("star", -31, None, 1.25, 0)], "silver", True), inlays(w, [("diamond", x, -B.r(x) * .55, .5, 0) for x in (24, 40, 50, 68, 78, 96) if x < end], "silver"))
    if g("bay_bar"):                                             # bar for the sword bayonet at the right of the muzzle
        w.add(right([(L - 13, -.55), (L - 1.5, -.55), (L - 1.5, .55), (L - 13, .55)], B.r(L) - .1, B.r(L) + .5, B.mat, b=.1))
    if g("breech_block"):
        w.add(dict(snider=snider_block, trapdoor=trapdoor)[g("breech_block")](w))
    if g("rest"):
        w.add(fork(w, g("rest"), min(32.0, L - g("rest") + 6), metal))
    if g("decor"):
        w.add(decorate(w, g("decor")))
    w.marks = dict(grip=np.insert(g("grip", (-13.6, -3.35)), 1, 0), left=(g("hold", 33.0), 0, w.girth(g("hold", 33.0))[:, 1].min()), muzzle=(L, 0, 0), butt=tuple(w.stock.P[0].mean(0)), trigger=(-6.3, 0, low - 1.4), breech=(0, 0, 0))
    a = g("swivels", (62.0, -2.2))
    if a:
        xs = [x if x >= 0 or i else L + x for i, x in enumerate(a)]
        zs = [w.girth(xs[0])[:, 1].min() - .3, None]
        q = [np.array([xs[0], 0, zs[0]])]
        if not any((b[2] if len(b) > 2 else {}).get("swivel") for b in g("bands") or []):
            w.add(swivel(q[0], mat=metal))
        else:
            b = [b for b in g("bands") if len(b) > 2 and b[2].get("swivel")][0]
            x = b[0] if b[0] >= 0 else L + b[0]
            q = [np.array([x, 0, w.girth(x)[:, 1].min() - .5])]
        x = xs[1]
        z = w.stock.low(x) - (.35 if x < -14 else 0)
        if x > -14:                                              # in front of the trigger guard
            z = w.stock.low(x) - 1.2
        q.append(np.array([x, 0, z]))
        w.add(swivel(q[1], mat=metal), post((x, 0, z - .3), (0, 0, 1), .3, w.stock.low(x) - z + .5, metal, 10))
        w.marks.update(swivel1=q[0] - (0, 0, 2.1), swivel2=q[1] - (0, 0, 2.1))


# ---------------------------------------------------------------- matchlocks, wheel locks, miquelets
def arm(P, wd, o0, o1, mat="steel", b=.12, soft=True, n=None, end=.12):
    """curved bar in the side view on the lock side: centre line P [(x, z)], width wd (one value or one per point), from o0 to o1 out"""
    P = np.asarray(P, float)
    Q = path(P, n or len(P) * 4)
    near = [int(np.argmin(np.linalg.norm(Q - p, axis=1))) for p in P]
    near[0], near[-1] = 0, len(Q) - 1
    h = (np.interp(np.arange(len(Q)), near, wd) if np.ndim(wd) else np.full(len(Q), float(wd))) / 2
    T = np.gradient(Q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.stack([-T[:, 1], T[:, 0]], 1) * h[:, None]
    A, B = Q + N, (Q - N)[::-1]
    f = lambda R: [tuple(R[0]) + (min(end, h[0] * .9),)] + [tuple(q) + (S,) for q in R[1:-1]] + [tuple(R[-1]) + (min(end, h[-1] * .9),)]
    return right(f(A) + f(B), o0, o1, mat, b=b, soft=soft, g=.08, step=.35)


def lean(p, o, z0, z1):
    """bends a piece sideways by o between the heights z0 and z1"""
    return p.bend(lambda v: v - np.c_[0 * v[:, 0], np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1) ** 1.4 * o, 0 * v[:, 0]])


def box_pan(w, x0=.3, x1=3.2, wide=1.9, mat="steel", cover="open", fence=1.0, z=.1):
    """flat pan of the older locks at the side of the barrel, with fence and a cover turning on a pin. cover: open, shut, none"""
    a = w.barrel.r(1.8) - .1
    b = a + wide
    P = [right([(x0, z - .75), (x0 + .2, z - 1.05, S), (x1 - .2, z - 1.05, S), (x1, z - .75), (x1, z), (x0, z)], a, b, mat, b=.08)]
    t = np.linspace(0, 2 * np.pi, 15)[:-1]
    d = np.array([[((x0 + x1) / 2 + math.cos(u) * r * .8, -(a + b) / 2 - .08 - math.sin(u) * r * .52, z + h) for u in t] for r, h in ((1.12, .01), (1.05, .06), (.9, .04), (.6, .02), (.05, .015))])
    P.append(grid(d, wrap=True, mat="castiron #1b1815"))
    if fence:
        P.append(right([(x0 - .22, z - .5), (x0 + .02, z - .5), (x0 + .02, z + fence, .2), (x0 - .22, z + fence, .2)], a, b + .1, mat, b=.05))
    if cover != "none":
        o = [(x0 + .1, a + .15), (x1 - .15, a + .15), (x1 + .25, (a + b) / 2 - .2, S), (x1 + .15, b - .15, S), (x1 - .5, b + .05), (x0 + .5, b + .05), (x0 + .1, b - .35)]
        c = slab(o, -.09, .09, mat, b=.05).rot("x", 90)
        c = join([c, turn([(-.1, .16), (.5, .16), (.62, .28), (.78, .3), (.9, .16), (.92, 0)], mat, seg=10, b=.03).rot("y", -90).move(x0 + .6, -(b - .35), 0)])
        c = c.move(0, 0, z + .13)
        q = (x1 - .1, -(a + b) / 2 - .15, 0)
        P.append(c.rot("z", 0 if cover == "shut" else -115, q))
        P.append(post((q[0], q[1], z - .9), (0, 0, 1), .2, 1.25, mat, 10))
    return join(P)


def clamp(p, d, o, mat="steel", wing=True, size=1.0):
    """two jaws with a cross screw that grip the match; p = root, d = direction towards the pan (both in the side view), o = distance from the middle"""
    d = np.asarray(d, float) / np.hypot(*d)
    a = math.degrees(math.atan2(d[1], d[0]))
    j = [right([(-.5, -.28, .1), (1.5, -.42, .15), (1.75, 0, S), (1.5, .42, .15), (-.5, .28, .1)], o + u - .1, o + u + .1, mat, b=.05) for u in (-.4, .4)]
    j.append(right([(-.7, -.3, .1), (-.1, -.3, .1), (-.1, .3, .1), (-.7, .3, .1)], o - .45, o + .45, mat, b=.08))
    j.append(turn([(-.75, .16), (.95, .16), (1.0, .3), (1.2, .3), (1.22, 0)], mat, seg=10, b=.03).rot("z", -90).move(.25, -o, 0))
    if wing:
        j.append(slab([(-.12, 0), (-.7, .5, S), (-.55, .95, S), (0, .6, S), (.55, .95, S), (.7, .5, S), (.12, 0)], -.08, .08, mat, b=.04).rot("x", 90).move(.25, -o - 1.2, 0))
    return join(j).scale(size, (0, -o, 0)).rot("y", -a).move(p[0], 0, p[1])


def match_cord(w, p, d, o, style="wrap", mat="rope #b9a681", r=.32, lit=True):
    """slow match through the jaws. style: short, hang (loop below the lock), wrap (round wrist or fore-end), long (laid along the gun)"""
    d = np.asarray(d, float) / np.hypot(*d)
    at = lambda s, y=0: (p[0] + d[0] * s, -o - y, p[1] + d[1] * s)
    P = [at(2.3), at(1.2), at(0), at(-1.6, .1)]
    e = np.array(P[-1])
    st = w.stock
    if style == "short":
        P += [tuple(e + (1.4, -.5, -1.2)), tuple(e + (2.0, -.7, -3.2))]
    elif style == "hang":
        P += [tuple(e + (2.0, -.8, .2)), tuple(e + (5.0, -1.2, -3.0)), tuple(e + (6.0, -1.0, -10)), tuple(e + (3.5, -.7, -15)), tuple(e + (.5, -.5, -11)), tuple(e + (1.4, -.2, -7.5))]
    elif style == "long":
        P += [tuple(e + (3.0, -.7, -.6))] + [(x, -w.barrel.r(x) - 1.0 - .25 * math.sin(x * .35), -1.2 - .9 * math.sin(x * .21)) for x in np.arange(11, 46, 4.0)]
    elif style == "wrap":
        x = w.get("wrap_at", 15.0)
        P += [tuple(e + ((x - e[0]) * .45, -.9, -1.2))]
        for i in range(27):
            P.append(tuple(w.around(x + i * .13, -math.pi * .85 - i * math.pi / 5, r * .9)))
        P += [(x + 4.6, P[-1][1] - .4, P[-1][2] - 2.6), (x + 4.9, P[-1][1] - .2, P[-1][2] - 6.0)]
    return cord(P, r, mat, lit)


def matchlock(w, mat="steel", scale=1.0, out=2.92, about=1.8, cover="open", down=False, match="wrap", plate=True, cord_mat="rope #b9a681", lever=False):
    """European lock: the serpentine stands in front of the pan and falls back towards the shooter"""
    P = []
    if plate:
        P.append(right([(-11.2, -2.7, .06), (-10.2, -2.0, S), (-9.0, -1.6, S), (-7.8, -1.35), (-1.0, -.85), (8.2, -.95), (9.2, -1.6, S), (9.6, -2.4, S), (9.0, -3.3, S), (7.8, -3.85), (-7.2, -4.05), (-8.8, -3.7, S), (-10.2, -3.2, S)], out - .5, out, mat, b=.12))
        P += [screw((x, -out, -2.5), (0, -1, 0), .42, .13, 30 * i, mat) for i, x in enumerate((-8.0, -2.5, 8.3))]
    P.append(box_pan(w, mat=mat, cover="open" if down else cover))
    c = (6.0, -2.4)
    o = out + .1
    q = [arm([(6.0, -2.4), (7.5, -1.1), (8.0, .8), (7.1, 2.5), (6.3, 3.7), (5.3, 4.6)], [1.5, 1.05, .8, .7, .72, .6], o, o + .55, mat), arm([(6.6, 3.3), (7.3, 4.2), (7.2, 5.2), (6.5, 5.4)], [.5, .4, .3, .35], o + .05, o + .45, mat)]
    d = (-.62, -.78)
    ow = w.barrel.r(1.8) + .85
    q.append(clamp((5.0, 4.4), d, o + .3, mat))
    q = join(q)
    k = ow - o - .3
    q = lean(q, k, 1.5, 4.4)
    q = join([q, screw((c[0], -o - .55, c[1]), (0, -1, 0), .5, .15, 10, mat)])
    if match:
        q = join([q, match_cord(w, (5.0, 4.4), d, ow, match, cord_mat)])
    P.append(q.rot("y", 36, (c[0], 0, c[1])) if down else q)
    if lever:                                                   # long lever under the wrist, as on crossbows
        z = lambda x: w.stock.low(x)
        P.append(strap([(-3.0, z(-3)), (-4.0, z(-4) - 1.2), (-8, z(-8) - 1.9), (-14, z(-14) - 2.0), (-20, z(-20) - 1.4), (-24.5, z(-24.5) - .9), (-26.0, z(-26) - 1.5)], [.8, .8, .8, .9, 1.0, 1.1, .6], .4, mat, 40))
    p = join(P)
    return p.scale(scale, (about, -w.barrel.r(1.8), 0)) if scale != 1 else p


def snapmatch(w, mat="brass wear=.3", scale=1.0, out=2.6, about=1.8, style="japanese", cover="open", cocked=True, match="wrap", cord_mat="rope #c9b48c", steel=None, k=1.0):
    """snap-match with a brass plate and outside spring; the serpentine stands behind the pan and falls forward. style: japanese, malay"""
    m, s2 = mat, steel or mat
    ja = style == "japanese"
    x0 = -14.6 if ja else -16.5
    pl = [(x0, -1.9, .1), (x0 + .7, -1.0, S), (x0 + 2.0, -.8), (3.6, -.7), (5.2, -1.0, S), (5.6, -1.8, S), (4.8, -2.7, S), (3.6, -2.95), (x0 + 2.0, -3.0), (x0 + .7, -2.8, S)] if ja else \
         [(x0, -2.2, .1), (x0 + 1.2, -1.1, S), (x0 + 3, -.95, S), (-3, -.6), (5.6, -.6), (6.6, -.9, S), (7.8, -.4, S), (8.4, -1.2, S), (7.6, -2.2, S), (6.4, -2.8, S), (5.0, -3.3), (-4, -3.5), (x0 + 3, -3.3, S), (x0 + 1.2, -3.1, S)]
    P = [right(pl, out - .4, out, m, b=.1)]
    P += [screw((x, -out, -1.9), (0, -1, 0), .32, .1, 0, m) for x in (x0 + 1.3, 4.0)]
    P.append(box_pan(w, .4, 3.0, 1.75, s2 if ja else m, cover if cocked else "open", fence=.75 if ja else 1.3))
    c = (-4.6, -2.0)
    o = out + .12
    sp = [(-6.6, -1.25), (-9.5, -1.2), (-12.2, -1.25), (-12.95, -1.75), (-12.3, -2.35), (-9.5, -2.55), (-7.0, -2.6), (-5.6, -2.45)] if ja else [(-5.2, -1.2), (-9.5, -1.0), (-13.2, -1.2), (-14.2, -2.0), (-13.3, -2.8), (-9.5, -3.0), (-6.6, -2.95), (-5.4, -2.6)]
    P.append(strap(sp, [.5, .8, .9, 1.0, .9, .85, .75, .6], [.2, .24, .3, .34, .3, .24, .2, .18], m, 40).move(0, -o - .3, 0))
    P.append(post((-6.7, -out + .05, -1.3), (0, -1, 0), .3, .85, m, 12))
    line_ = [(-4.6, -2.0), (-5.0, -.4), (-4.7, 1.4), (-3.7, 2.8), (-2.4, 3.6), (-1.2, 3.8)] if ja else [(-4.6, -2.0), (-5.4, -.4), (-5.1, 1.5), (-3.8, 2.6), (-3.0, 3.8), (-1.9, 4.4), (-.9, 4.1)]
    q = [arm(line_, [1.5, .95, .75, .65, .6, .62] if ja else [1.6, 1.2, .9, .8, .95, .8, .6], o, o + .55, m), arm([(-4.8, -2.0), (-5.6, -2.3), (-6.2, -2.35)], [.9, .6, .4], o, o + .5, m)]
    if not ja:                                                  # curls like a dragon's crest
        q += [arm([(-4.9, 1.2), (-6.0, 2.0), (-6.4, 3.0), (-5.8, 3.4)], [.5, .45, .35, .3], o + .05, o + .5, m), arm([(-3.4, 3.4), (-4.2, 4.3), (-4.0, 5.1), (-3.3, 5.0)], [.45, .4, .3, .25], o + .05, o + .5, m)]
    t = line_[-1]
    d = (.72, -.69)
    ow = w.barrel.r(1.8) + .8
    fork = [right([(t[0] - .3, t[1] - .32), (t[0] + .95, t[1] - .5, .1), (t[0] + 1.0, t[1] - .2, .1), (t[0] + .25, t[1]), (t[0] + 1.0, t[1] + .3, .1), (t[0] + .9, t[1] + .6, .1), (t[0] - .3, t[1] + .32)], o + a, o + a + .15, m, b=.05) for a in (-.12, .52)]
    q = lean(join(q + fork), ow - o - .3, 1.0, 3.6)
    q = join([q, post((c[0], -o - .5, c[1]), (0, -1, 0), .55, .22, m, 16)])
    if match:
        q = join([q, match_cord(w, (t[0] + .35, t[1] + .05), d, ow, match, cord_mat, r=.36)])
    P.append(q if cocked else q.rot("y", 38, (c[0], 0, c[1])))
    p = join(P)
    return p.scale(scale, (about, -w.barrel.r(1.8), 0)) if scale != 1 else p


def slotlock(w, mat="steel", scale=1.0, out=2.0, about=1.8, cocked=True, match="long", cord_mat="rope #b5633a", plates=True, cover="open", plate_mat=None, pricker=True, straps=None):
    """Indian, Persian, Arab and Chinese matchlock: the arm comes out of a slot in the top of the stock and falls forward. plates: long iron side straps"""
    st = w.stock
    c = (-6.4, -2.2)
    zt = st.top(-6.4)
    ow = w.barrel.r(1.8) + .8
    P = [box_pan(w, .4, 3.0, 1.75, mat, cover, fence=.9)]
    line_ = [(-6.4, -1.8), (-6.7, zt + .2), (-6.0, zt + 1.9), (-4.4, zt + 3.1), (-2.6, zt + 3.4), (-1.4, zt + 3.0)]
    q = arm(line_, [.9, 1.0, .85, .75, .75, .55], -.24, .24, mat, b=.08)
    t = line_[-1]
    fork = [right([(t[0] - .5, t[1] - .28), (t[0] + .9, t[1] - .75, .1), (t[0] + 1.1, t[1] - .45, .1), (t[0] + .3, t[1] + .1), (t[0] - .4, t[1] + .32)], a, a + .14, mat, b=.05) for a in (-.45, .31)]
    q = lean(join([q] + fork), ow, zt + .4, zt + 3.4)
    d = (.55, -.83)
    if match:
        q = join([q, match_cord(w, (t[0] + .3, t[1] - .2), d, ow, match, cord_mat, r=.34)])
    P.append(q if cocked else q.rot("y", 32, (c[0], 0, c[1])))
    P.append(slab([(-9.0, -.4, .3), (-2.6, -.4, .3), (-2.6, .4, .3), (-9.0, .4, .3)], -.05, .05, "castiron #15110e", b=.02).rot("x", 90).rot("y", math.degrees(math.atan2(st.top(-9) - st.top(-2.6), 6.4))).move(0, 0, 0).move(0, 0, st.top(-5.8) + .02))
    if plates:
        for l in (False, True):
            a, b = straps or (-17.5, 9.0)
            z = lambda x: (st.top(x) * .42 + st.low(x) * .58)
            o = [(x, z(x) + h * k, S) for x, h, k in ((a, 0, 0), (a + 1.4, .35, 1), (a + 2.2, .2, 1), (a + 3.4, .85, 1), (a + 8, .95, 1), (-4, 1.05, 1), (2, 1.0, 1), (b - 3.4, .85, 1), (b - 2.2, .2, 1), (b - 1.4, .35, 1), (b, 0, 0))]
            u = [(x, 2 * z(x) - y, S) for x, y, _ in o[1:-1]][::-1]
            P.append(inlay(st, o + u, .09, l, plate_mat or mat, b=.04, fill=.9))
            for x in np.linspace(a + 4, b - 4, 5):
                y, n = st.side(x, z(x), l)
                P.append(rivets([(x, y[0] + (.08 if l else -.08), z(x))], .3, plate_mat or mat, n, .4))
    if pricker:                                                 # touch-hole pick on its little chain
        x = 5.4
        y, n = st.side(x, -1.6)
        P += [pipe([(x, y[0] - .25, -1.2), (x + .1, y[0] - .45, -3.2), (x - .1, y[0] - .4, -6.4)], .1, mat, 6), pipe([(x, y[0] - .1, -.4), (x - .3, y[0] - .4, -.8), (x, y[0] - .25, -1.25)], .09, mat, 6), ball(.22, mat, 8).move(x, y[0] - .3, -1.2)]
    p = join(P)
    return p.scale(scale, (about, -w.barrel.r(1.8), 0)) if scale != 1 else p


def jaws(c, x0, x1, z, A, B, mat, leather="leather #7a4a2c", stone=FLINT, square=True, top="ball", gap=.95, t=.45):
    """flat lower and upper jaw with leather, stone and jaw screw; c = pivot of the cock, x0..x1 length, z height of the lower jaw, A..B from the middle"""
    r = .06 if square else .2
    q = [right([(x0, z - t / 2), (x0, z + t / 2), (x1, z + t / 2, r), (x1, z - t / 2, r)], A, B, mat, b=.08, g=.1),
         right([(x0 + .1, z + gap + t / 2), (x0 + .1, z + gap + t * 1.5), (x1 - .1, z + gap + t * 1.4, r), (x1 - .1, z + gap + t / 2, r)], A + .05, B - .05, mat, b=.1, g=.1),
         right([(x0 + .3, z + t / 2 + .02), (x0 + .1, z + t / 2 + gap / 2, S), (x0 + .3, z + t / 2 + gap - .02), (x1 + .05, z + t / 2 + gap - .02, .1), (x1 + .25, z + t / 2 + gap / 2, S), (x1 + .05, z + t / 2 + .02, .1)], A + .12, B - .12, leather, b=.1, soft=True, g=.1),
         right([(x1 - .9, z + t / 2 + .1), (x1 - .9, z + t / 2 + gap - .1), (x1 + .4, z + t / 2 + gap - .12), (x1 + 1.15, z + t / 2 + gap * .45), (x1 + 1.15, z + t / 2 + gap * .3), (x1 + .3, z + t / 2 + .1)], A + .25, B - .25, stone, b=.12, g=.1)]
    xm, ym, zt = x0 + (x1 - x0) * .42, (A + B) / 2, z + gap + t * 1.5
    if top == "ring":
        q += [turn([(zt - .3, 0), (zt - .3, .32), (zt + .9, .28), (zt + .9, 0)], mat, seg=10).rot("y", -90).move(xm, -ym, 0), pipe([(xm + math.cos(a) * .62, -ym, zt + 1.35 + math.sin(a) * .62) for a in np.linspace(0, 2 * np.pi, 9)[:-1]], .2, mat, 8, 20, closed=True)]
    else:
        q.append(turn([(zt - .3, 0), (zt - .3, .28), (zt, .28), (zt, .5), (zt + .35, .55), (zt + .5, .42), (zt + .55, .3), (zt + .9, .5, S), (zt + 1.3, .53, S), (zt + 1.65, .32, S), (zt + 1.75, 0)], mat, seg=14).rot("y", -90).move(xm, -ym, 0))
    return join(q).move(c[0], 0, c[1])


def miquelet(w, mat="steel wear=.3", scale=1.0, out=2.9, about=1.8, state="half", trim=None):
    """Spanish, Ottoman and Caucasian lock with the strong outside spring behind the cock, square jaws, ring screw and grooved steel"""
    yb = w.barrel.r(1.8) - .02
    o = lambda h: out + h
    m2 = trim or mat
    P = [right([(-9.8, -3.1, .3), (-9.8, -1.5, .3), (-7.0, -1.2), (-3.0, -.7), (4.8, -.55), (6.2, -.9, S), (6.6, -1.9, S), (6.0, -3.1, S), (4.4, -3.5), (-8.6, -3.7)], out - .5, out, mat, b=.12)]
    P += [screw((5.4, -out, -2.1), (0, -1, 0), .42, .12, 30, mat), box_pan(w, .3, 3.3, o(1.0) - yb + .1, mat, "none", 0, .05)]
    P.append(strap([(-3.9, -3.1), (-6.0, -2.7), (-9.2, -2.45), (-10.3, -2.0), (-9.6, -1.45), (-6.8, -1.35), (-4.7, -1.45)], [.9, 1.0, 1.05, 1.05, 1.0, .95, .8], [.2, .26, .36, .44, .36, .28, .2], mat, 40).move(0, -o(.6), 0))
    F = [right([(.0, .1), (.35, 1.0), (.62, 3.9, .08), (1.35, 3.9, .1), (1.3, 1.1, S), (1.7, .6, S), (3.6, .5, S), (3.9, .1)], yb + .1, o(1.1), mat, b=.08, g=.1),
         right([(3.0, .08), (3.1, .5, S), (4.2, .55, S), (4.7, .1, S), (4.4, -.6, S), (3.7, -.5, S)], o(.1), o(1.05), mat, b=.12, soft=True)]
    F += [slab([(-.05, .1), (.08, .1), (.08, 2.7), (-.05, 2.7)], -y - .09, -y + .09, mat, b=.03).rot("y", 9.5).move(.2, 0, .95) for y in np.linspace(yb + .4, o(.8), 5)]
    F = join(F)
    P.append(F.rot("y", 62, (4.0, 0, -.1)) if state == "fired" else F)
    P.append(right([(-3.1, -2.4, S), (-2.4, -1.4, S), (-1.0, -1.7), (2.6, -1.0), (3.6, -.6, S), (4.8, -.3, S), (4.9, -1.0, S), (3.8, -1.5, S), (2.6, -1.75), (-1.2, -2.7), (-2.4, -3.1, S)], o(.95), o(1.25), m2, b=.08))       # bridle
    P.append(strap([(-.8, -3.2), (1.6, -3.1), (3.9, -2.6), (4.2, -2.1), (3.4, -1.75), (2.4, -1.2), (2.0, -.95)], .75, .2, mat, 26).move(0, -o(.5), 0))
    P += [screw((4.1, -o(1.25), -.75), (0, -1, 0), .36, .12, 20, mat), screw((-2.6, -o(1.25), -2.3), (0, -1, 0), .5, .14, 70, mat)]
    c = np.array([-2.6, -2.3])
    a = dict(half=0, full=-26, fired=40)[state]
    q = [right([(x + c[0], z + c[1]) + tuple(r) for x, z, *r in [(1.1, -.4, S), (1.0, 1.0, S), (.5, 2.0, S), (.35, 3.0, S), (.9, 3.7), (.9, 4.1), (-.5, 4.1), (-.6, 5.9, .1), (-1.0, 6.3, S), (-1.35, 5.8, .1), (-1.3, 3.6, S), (-1.5, 2.2, S), (-1.3, .7, S), (-1.9, -.1, S), (-1.7, -.9, S), (-.6, -1.2, S), (.5, -1.2, S)]], o(.1), o(.92), mat, b=.16, g=.12, step=.3)]
    q.append(jaws(c, -.5, 1.9, 3.95, yb + .25, o(1.3), mat, top="ring"))
    P.append(join(q).rot("y", a, (c[0], 0, c[1])))
    p = join(P)
    return p.scale(scale, (about, -yb, 0)) if scale != 1 else p


def wheellock(w, mat="steel wear=.35", scale=1.0, out=2.9, about=1.8, down=False, trim="brass"):
    """wheel, sliding pan cover, dog with pyrites and its spring, all on the outside of the plate"""
    yb = w.barrel.r(1.8) - .02
    o = lambda h: out + h
    P = [right([(-10.4, -2.4, .06), (-9.0, -1.7, S), (-6.4, -1.4, S), (-1.4, -.9), (8.6, -.8), (10.0, -1.5, S), (10.2, -2.4, S), (9.2, -3.3, S), (6.6, -3.6, S), (4.9, -4.7, S), (1.9, -5.9, S), (-1.1, -4.7, S), (-2.8, -3.7, S), (-6.4, -3.6, S), (-9.0, -3.1, S)], out - .5, out, mat, b=.12)]
    c = np.array([1.9, 0, -3.1])
    wh = join([knurl(0, .3, 2.45, mat, n=30, depth=.1), turn([(.3, 2.3), (.45, 2.3), (.45, 1.75), (.62, 1.6, S), (.8, .95, S), (.84, .62), (.84, 0)], trim, seg=28), turn([(-.1, 2.75), (.12, 2.75), (.12, 2.52), (-.1, 2.52)], mat, seg=28)])
    sq = slab([(-.3, -.3), (.3, -.3), (.3, .3), (-.3, .3)], .8, 1.7, mat, b=.06)
    P.append(wh.rot("z", -90).move(c[0], -out, c[2]))
    P.append(sq.scale((1, -1, 1)).move(c[0], -out, c[2]))
    P.append(right([(.2, -.75), (.5, -1.0, S), (3.4, -1.0, S), (3.7, -.75), (3.7, .02), (.2, .02)], yb, o(.7), mat, b=.08))
    P.append(right([(.0, .02), (3.0, .02), (3.0, .2), (.4, .24), (.2, .62, .1), (-.1, .62, .1)], yb, o(.62), mat, b=.05))
    P.append(post((-2.2, -out, -2.0), (0, -1, 0), .42, .5, trim, 14))
    P += [screw((x, -out, -2.4), (0, -1, 0), .4, .12, 30, mat) for x in (-7.6, -4.6)]
    p0 = (8.0, -2.0)
    q = [arm([(8.0, -2.0), (9.0, -.4), (8.8, 1.4), (7.7, 2.8), (6.6, 3.5)], [1.5, 1.0, .85, .8, .75], o(.1), o(.75), mat), arm([(8.4, 1.8), (9.5, 2.6), (9.6, 3.6), (8.9, 3.9)], [.55, .45, .35, .35], o(.15), o(.65), mat)]
    j = jaws((0, 0), -.4, 1.7, 0, yb + .5, o(.95), mat, stone="stone #6a5a34 rough=.5 bumpy=.5", top="ball", gap=.75, t=.35)
    q.append(j.rot("y", 142).move(6.7, 0, 3.75))
    q = join(q + [screw((8.0, -o(.75), -2.0), (0, -1, 0), .5, .15, 0, mat)])
    P.append(q.rot("y", -36, (p0[0], 0, p0[1])) if down else q)
    P.append(strap([(4.2, -3.9), (6.4, -3.5), (9.2, -3.7), (10.0, -4.2), (9.0, -4.6), (6.8, -4.6), (5.0, -4.9)], .7, .2, mat, 26).move(0, -o(.42), .9))
    p = join(P)
    return p.scale(scale, (about, -yb, 0)) if scale != 1 else p


# ---------------------------------------------------------------- decoration
def on_butt(w, pts, x0, v=0.0, left=False):
    """points (u, v) along the middle line of the butt, u forward from x0, into the side view (x, z)"""
    s = w.stock
    m = lambda x: (s.top(x) + s.low(x)) / 2
    d = np.array([12.0, m(x0 + 12) - m(x0)])
    d /= np.linalg.norm(d)
    return [(x0 + p[0] * d[0] - (p[1] + v) * d[1], m(x0) + p[0] * d[1] + (p[1] + v) * d[0]) + tuple(p[2:]) for p in pts]


def patch_box(w, kind="round", mat="brass wear=.3", x0=-39.0, l=11.0, h=3.4, v=-.6, trim=None):
    """box with a hinged lid in the lock side of the butt. kind: round (Baker), kentucky (pierced side plates and a flower head), wood (sliding lid, Jaeger), oval"""
    k = lambda P, *a, **q: inlay(w.stock, on_butt(w, P, x0, v), *a, **{"flat": True, **q})
    a = h / 2
    if kind == "wood":
        return join([k([(1.2, -a), (l, -a * .8), (l, a * .8), (1.2, a)], .28, False, trim or w.stock.mat, b=.15), k([(0, -a), (1.2, -a), (1.2, a), (0, a)], .3, False, mat, b=.08), k([(l, -a * .8), (l + .8, -a * .5, S), (l + 1.3, 0, S), (l + .8, a * .5, S), (l, a * .8)], .1, False, mat, b=.04)])
    if kind == "oval":
        o = [(l / 2 + math.cos(t) * l / 2, math.sin(t) * a, S) for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
        return join([k(o, .1, False, mat, b=.05), k([(p[0] * .8 + l * .1, p[1] * .72, S) for p in o], .2, False, mat, b=.06)])
    P = [k([(0, -a), (l * .72, -a), (l * .72, a), (0, a)], .2, False, mat, b=.07), k([(l * .74, -a), (l * .9, -a, S), (l, 0, S), (l * .9, a, S), (l * .74, a)], .16, False, mat, b=.06)]
    if kind == "kentucky":
        P = P[:1]
        f = [(l * .74, -a * .55), (l * .82, -a * 1.05, S), (l * .92, -a * .8, S), (l * .98, -a * .35, S), (l * 1.12, -a * .55, S), (l * 1.2, 0, S), (l * 1.12, a * .55, S), (l * .98, a * .35, S), (l * .92, a * .8, S), (l * .82, a * 1.05, S), (l * .74, a * .55)]
        P.append(k(f, .12, False, mat, b=.04, flat=False, fill=.6))
        for s_ in (-1, 1):
            g = [(0, s_ * (a + .15)), (l * .7, s_ * (a + .15)), (l * .78, s_ * (a + .5), S), (l * .68, s_ * (a + 1.1), S), (l * .55, s_ * (a + .7), S), (l * .42, s_ * (a + 1.25), S), (l * .28, s_ * (a + .7), S), (l * .14, s_ * (a + 1.2), S), (.3, s_ * (a + .9), .1)]
            P.append(k(g, .1, False, mat, b=.04, flat=False, fill=.6))
    x, y = l * .73, None
    q = np.array(on_butt(w, [(x, t) for t in np.linspace(-a * .95, a * .95, 9)], x0, v))
    y, n = w.stock.side(q[:, 0], q[:, 1])
    P.append(tube(np.c_[q[:, 0], y - .16, q[:, 1]], .17, 8, mat))
    return join(P)


SHAPES = dict(                                                  # inlays about 2 cm big round the origin
    disc=[(math.cos(t), math.sin(t), S) for t in np.linspace(0, 2 * np.pi, 9)[:-1]],
    diamond=[(-1.3, 0), (0, -.75), (1.3, 0), (0, .75)],
    star=[((1.25 if i % 2 == 0 else .5) * math.cos(i * math.pi / 8), (1.25 if i % 2 == 0 else .5) * math.sin(i * math.pi / 8)) for i in range(16)],
    heart=[(-1.1, 0, .05), (-.2, -.8, S), (.7, -.85, S), (1.0, -.4, S), (.6, 0, .02), (1.0, .4, S), (.7, .85, S), (-.2, .8, S)],
    leaf=[(-1.7, 0, .05), (-.6, -.55, S), (.5, -.5, S), (1.7, 0, .05), (.5, .5, S), (-.6, .55, S)],
    crescent=[(-.3, -1.2, .05), (.8, -.8, S), (1.15, 0, S), (.8, .8, S), (-.3, 1.2, .05), (.35, .6, S), (.5, 0, S), (.35, -.6, S)],
    rect=[(-1.6, -.5), (1.6, -.5), (1.6, .5), (-1.6, .5)],
    flower=[((1.2 if i % 2 == 0 else .62) * math.cos(i * math.pi / 6), (1.2 if i % 2 == 0 else .62) * math.sin(i * math.pi / 6), S) for i in range(12)],
    fish=[(-1.9, .55, .05), (-1.2, .1, S), (0, -.5, S), (1.3, -.3, S), (1.9, .05, S), (1.3, .4, S), (0, .5, S), (-1.2, -.1, S), (-1.9, -.55, .05), (-1.6, 0, S)],
    drop=[(-1.5, 0, .04), (-.2, -.5, S), (.7, -.55, S), (1.1, 0, S), (.7, .55, S), (-.2, .5, S)])


def inlays(w, places, mat="ivory", left=False, h=.05):
    """small plates let into the stock: places = [(shape, x, z, size, turn in degrees), ...]; see SHAPES. z may be None for the middle of the side"""
    out = []
    for q in places:
        k, x, z, s, a = (tuple(q) + (1.0, 0.0))[:5] if len(q) < 5 else q
        if z is None:
            z = (w.stock.top(x) + w.stock.low(x)) / 2
        c, n = math.cos(math.radians(a)), math.sin(math.radians(a))
        P = [((p[0] * c - p[1] * n) * s + x, (p[0] * n + p[1] * c) * s + z) + tuple(p[2:]) for p in SHAPES[k]]
        P = P if left is False else P
        out.append(inlay(w.stock, P, h, left, mat, b=.02, fill=max(.35, .5 * s), step=.3))
    return join(out)


def wrap(w, x0, x1, mat="wool #8e2323", kind="cloth", t=.16, bind="leather #3a2417"):
    """sleeve round stock and barrel. kind: cloth (wrinkled), hide (tied on, with a seam), cord or wire (close turns)"""
    if kind in ("cord", "wire", "thong"):
        r = dict(cord=.16, wire=.09, thong=.2)[kind]
        n = max(3, int((x1 - x0) / (r * 1.95)))
        P = []
        for i in range(n * 12 + 1):
            P.append(w.around(x0 + (x1 - x0) * i / (n * 12), i / 6 * np.pi, r * .55))
        return tube(np.array(P), r, 6, mat, closed=False)
    m, n = max(6, int((x1 - x0) / .45)), 48
    rng = np.random.default_rng(int(abs(x0) * 7 + abs(x1)))
    a = np.arange(n) * 2 * np.pi / n
    ph = rng.uniform(0, 6.28, 6)
    rows = []
    for i in range(m + 1):
        u = i / m
        x = x0 + (x1 - x0) * u
        f = .5 * math.sin(9 * u + ph[0]) + .5 * math.sin(23 * u + ph[1])
        e = min(1, min(u, 1 - u) * 9)
        d = t * (.45 + .55 * e) + (t * .8 * np.maximum(0, np.sin(a * 2 + ph[2] + 5 * u + f) * np.sin(31 * u + ph[3] + a)) * e if kind == "cloth" else t * .3 * np.sin(a * 3 + 8 * u) ** 2 * e)
        c = w.girth(x, n, .001)
        mid = (c.max(0) + c.min(0)) / 2
        v = c - mid
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        rows.append(np.c_[np.full(n, x), c + v * d[:, None]])
    R = np.array(rows)
    R = np.concatenate([np.c_[np.full(n, x0 + .02), w.girth(x0 + .02, n, -.05)][None], R, np.c_[np.full(n, x1 - .02), w.girth(x1 - .02, n, -.05)][None]])
    P = [grid(R, wrap=True, mat=mat)]
    if kind == "hide":                                          # laced seam along the lower left side
        k = int(n * .2)
        for i in range(2, len(R) - 3, 3):
            p, q, r_ = R[i][k], R[i + 1][k + 1], R[i][k + 2]
            P.append(tube(path(np.array([p, (q + p + r_) / 3 * 1.0 + (0, .12, -.08), R[i + 2][k + 2]]), 6), .1, 5, bind))
    if bind and kind == "cloth":
        o = [wrap(w, x, x + 1.1, bind, "cord") for x in (x0 + .2, x1 - 1.4)]
        P += [q.move(0, 0, 0).scale((1, 1.05, 1.05), (0, 0, (w.girth(x0)[:, 1].max() + w.girth(x0)[:, 1].min()) / 2)) for q in o]
    return join(P)


def tassel(p, mat="wool #8e2323", l=7.0, r=.75, n=26, seed=1):
    """hanging tassel below the point p"""
    rng = np.random.default_rng(seed)
    a = np.arange(n) * 2.39996
    d = np.sqrt((np.arange(n) + .5) / n) * r
    q = [ball(r * .72, mat, 10).move(0, 0, -.5), turn([(0, 0), (0, r * .7), (.6, r * .7), (.6, 0)], mat, seg=12).rot("y", 90).move(0, 0, -.8)]
    for i in range(n):
        x, y = math.cos(a[i]) * d[i], math.sin(a[i]) * d[i]
        k = l * rng.uniform(.88, 1.05)
        q.append(tube(path([(x * .4, y * .4, -.7), (x, y, -1.8), (x * 1.15, y * 1.15, -k)], 6), [.13, .13, .12, .11, .1, .06], 5, mat, caps=True))
    return join(q).move(p)


def end_cap(w, t=1.1, mat="ivory", dome=.25, line="ebony"):
    """thick end piece of the butt (ivory, horn, bone, silver) with a dark line in front of it"""
    p = [butt_plate(w, mat, t, 0, dome, screws=False)]
    s = w.stock
    if line:
        rows = []
        for u, h in ((0, -.05), (0, .035), (.3, .035), (.3, -.05)):
            a = s.P[0] + (s.P[2] - s.P[0]) * (.12 + u * .5)
            c = a.mean(0)
            v = a - c
            rows.append(a + v / np.linalg.norm(v, axis=1, keepdims=True) * h)
        p.append(grid(np.array(rows), wrap=True, mat=line))
    return join(p)


def pommel(w, kind="cap", mat="brass wear=.3", l=2.4, r=2.4, ears=0.0, h=.09, ring_=False, trim=None):
    """end of a pistol butt. kind: cap (metal shell over the last l cm, ears = length of its side tongues), ball (radius r), lemon (long knob); ring_: lanyard ring; trim: metal of the collar"""
    s = w.stock
    c = s.P.mean(1)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    e = c[0] - c[2]
    e /= np.linalg.norm(e)
    def off(i, q, k=1.0):
        v = s.P[i] - c[i]
        return c[i] + v * k + v / np.linalg.norm(v, axis=1, keepdims=True) * q
    aim_ = lambda p: p.rot("y", -math.degrees(math.atan2(e[2], e[0]))).move(c[0])
    p = []
    if kind == "cap":
        m = max(1, int((d < l).sum()) - 1)
        rows = [off(m, -.06), off(m, h)] + [off(i, h) for i in range(m - 1, -1, -1)] + [off(0, h, .93) + e * .28, off(0, 0, .72) + e * .52]
        p += [grid(np.array(rows)[:, ::-1], wrap=True, mat=mat, smooth=np.repeat([False] + [True] * (len(rows) - 2), s.n)), end_face(rows[-1], mat, e, .2)]
        p.append(aim_(turn([(.5, 0), (.5, .75), (.72, .7), (.86, .4, S), (.9, 0)], mat, seg=16)))
        if ears:                                                 # tongue up the sides, narrowing to a point
            i = np.linspace(m - .4, float(np.searchsorted(d, d[m] + ears)), 7)
            q = np.stack([np.interp(i, np.arange(len(c)), c[:, k]) for k in (0, 2)], 1)
            t = np.gradient(q, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            n = np.c_[-t[:, 1], t[:, 0]]
            b = np.interp(np.linspace(0, 1, 7), [0, .3, .7, 1], [1.5, .8, .55, .06])[:, None]
            o = [(*a, S) for a in q + n * b] + [(*a, S) for a in (q - n * b)[::-1]]
            p += [inlay(s, o, h * .8, left, mat, b=.04) for left in (False, True)]
    else:
        q = np.linalg.norm(s.P[0] - c[0], axis=1).mean()
        if kind == "ball":
            a = np.linspace(math.asin(min(.95, q * .8 / r)), np.pi, 10)
            f = [(r * (.92 - math.cos(b)) - .1, r * math.sin(b), S) for b in a[:-1]] + [(r * 1.92 - .1, 0)]
            p += [aim_(turn([(f[0][0], 0)] + f, mat, seg=28)), aim_(turn([(r * 1.9 - .16, 0), (r * 1.9 - .16, .55), (r * 1.9, .5), (r * 1.95, 0)], trim or "silver", seg=14))]
        else:
            p.append(aim_(turn([(-.3, 0), (-.3, q * 1.02), (.5, r * .82, S), (1.7, r, S), (3.2, r * .86, S), (4.6, r * .42, S), (5.2, r * .2), (5.5, r * .24, S), (5.8, 0)], mat, seg=26)))
        p.append(aim_(turn([(-.8, q * .8), (-.8, q * 1.1), (-.55, q * 1.18), (-.1, q * 1.18), (.12, q * 1.08), (.12, q * .7)], trim or "silver wear=.3", seg=26)))
    if ring_:
        l_ = {"cap": .8, "ball": r * 1.9, "lemon": 5.7}[kind]
        p.append(pipe([c[0] + e * (l_ + 1.0 + math.cos(t) * 1.1) + np.array([0, math.sin(t) * 1.1, 0]) for t in np.linspace(0, 2 * np.pi, 13)[:-1]], .16, "steel", 7, 30, closed=True))
    return join(p)


def fork(w, x=70.0, l=30.0, mat="steel wear=.35", wood="oldwood #5a3a22", open_=0.0):
    """two-legged rest hinged under the fore-end; open_ 0 folded forward .. 90 standing"""
    z = w.girth(x)[:, 1].min() - .7
    q = []
    for s_ in (-1, 1):
        y = s_ * 1.0
        q += [tube(path([(x, y, z), (x + l * .5, y * 1.5, z - .3), (x + l * .8, y * 1.7, z + .1)], 14), np.linspace(.42, .34, 14), 8, wood), tube(path([(x + l * .78, y * 1.7, z + .1), (x + l * .92, y * 1.8, z + .3), (x + l, y * 1.9, z + 1.5)], 10), np.linspace(.36, .06, 10), 8, mat)]
    q.append(bar(-1.7, 1.7, .3, mat, seg=10).rot("z", 90).move(x, 0, z))
    p = join(q).rot("y", open_, (x, 0, z))
    return join([p, band(w, x - .8, x + .8, mat, .16), slab([(x - .5, z - .3), (x + .5, z - .3), (x + .5, z + .9), (x - .5, z + .9)], -.6, .6, mat, b=.1)])


def decorate(w, kind):
    """typical ornaments of a region on a finished stock: jezail, ottoman, persian, omani, caucasian, moroccan, toradar, teppo, wheel, hide"""
    s, both = w.stock, (False, True)
    mid = lambda x, u=.5: s.low(x) + (s.top(x) - s.low(x)) * u
    x0 = s.P[0][:, 0].max() + .8
    P = []
    if kind == "jezail":
        P.append(end_cap(w, .5, "iron wear=.4", .1, None))
        for l in both:
            P.append(tacks(w, [(x, mid(x, .2)) for x in np.arange(x0 + 1.5, -15, 1.7)] + [(x, mid(x, .82)) for x in np.arange(x0 + 2.5, -15, 1.7)], .36, "brass", l, .4))
            P.append(inlays(w, [("flower", x, mid(x, .5), .95, 20) for x in (x0 + 3.5, x0 + 8, x0 + 12.5)], "pearl", l))
        P += [wrap(w, -17.5, -11.5, "leather #5b2d1c", "thong"), wrap(w, 24, 34, "leather #4a2a1a", "hide"), wrap(w, 56, 60, "brass", "wire")]
    elif kind == "ottoman":
        P.append(end_cap(w, 1.3, "ivory", .2))
        for l in both:
            P.append(inlays(w, [("rect", x0 + 1.6, mid(x0 + 1.6), 1.5, 90), ("star", x0 + 6, mid(x0 + 6), 1.35, 0), ("diamond", x0 + 11, mid(x0 + 11), 1.2, 15), ("star", x0 + 16, mid(x0 + 16), 1.0, 0), ("diamond", x0 + 20, mid(x0 + 20), .9, 15)], "ivory", l))
            P.append(tacks(w, [(x, mid(x, u)) for x in np.arange(x0 + 3.5, -17, 1.25) for u in (.24, .76)], .17, "brass", l, .3))
            P.append(inlays(w, [("leaf", x, mid(x, .45), .75, 0) for x in np.arange(12, 24, 4.0)], "ivory", l))
        P.append(tacks(w, [(x, mid(x, .45)) for x in np.arange(-16, 10, 1.6)], .15, "brass", True, .3))
    elif kind == "persian":
        P.append(end_cap(w, 1.6, "horn #2a211b", .3, "ivory"))
        for l in both:
            P.append(inlays(w, [("flower", x, mid(x, .5), .8, 10 * i) for i, x in enumerate(np.arange(x0 + 2.5, -18, 4.2))], "ivory", l))
            P.append(tacks(w, [(x, mid(x, u)) for x in np.arange(x0 + 1.5, -15, 1.4) for u in (.2, .8)], .14, "gold", l, .25))
            P.append(inlays(w, [("drop", x, mid(x, .45), .55, 0) for x in np.arange(-8 if l else 13, 40, 5.0)], "silver", l))
        P.append(wrap(w, -15.5, -13.2, "silver", "wire"))
    elif kind == "omani":
        P.append(end_cap(w, .55, "silver wear=.3", .3, None))
        P += [band(w, a, a + 1.0, "silver wear=.3", .1) for a in (-35, -31, -27, -23)] + [wrap(w, -21, -13.5, "silver", "wire"), wrap(w, 20, 29, "leather #6a2a1e", "hide")]
        for l in both:
            P.append(inlays(w, [("diamond", x, mid(x, .5), .6, 0) for x in (-33, -29, -25)], "silver", l))
            P.append(tacks(w, [(x, mid(x, .5)) for x in np.arange(-9, 14, 2.2)] if l else [(x, mid(x, .5)) for x in (8, 10.2, 12.4)], .26, "silver", l, .35))
    elif kind == "caucasian":
        P.append(end_cap(w, 1.9, "bone", .5, "silver"))
        P += [band(w, x0 + 2.2, x0 + 3.2, "engraved #b9b4aa", .1), band(w, -13.2, -11.2, "engraved #b9b4aa", .1), wrap(w, 40, 44, "leather #7a2a20", "thong")]
        P += [tacks(w, [(x, mid(x, .5)) for x in np.arange(x0 + 5.5, -15, 3.2)], .3, "silver", l, .35) for l in both]
    elif kind == "moroccan":
        P.append(end_cap(w, 1.5, "ivory", .15))
        P += [band(w, a, a + b, m, .09) for a, b, m in ((x0 + 2.0, .5, "silver"), (x0 + 3.0, 1.6, "bone"), (x0 + 5.1, .5, "silver"), (-16.5, 2.2, "engraved #b9b4aa"))]
        for l in both:
            P.append(inlays(w, [("disc", x0 + 8, mid(x0 + 8, .5), 1.25, 0), ("star", x0 + 11.5, mid(x0 + 11.5, .5), 1.0, 0), ("diamond", x0 + 15, mid(x0 + 15, .5), .9, 10)], "silver", l))
            P.append(tacks(w, [(x0 + 8, mid(x0 + 8, .5))], .7, "coral", l, .5))
            P.append(tacks(w, [(x, mid(x, u)) for x in np.arange(x0 + 7, -17, 1.5) for u in (.2, .8)], .2, "silver", l, .4))
    elif kind == "toradar":
        P.append(end_cap(w, 1.1, "ivory", .1))
        for l in both:
            P.append(inlays(w, [("leaf", x, mid(x, .5), .85, 13) for x in np.arange(x0 + 4, -20, 5.2)], "gold", l, .03))
            P.append(tacks(w, [(x, mid(x, u)) for x in np.arange(x0 + 2, -19, 1.6) for u in (.27, .73)], .13, "gold", l, .2))
        P += [wrap(w, a, a + 1.7, "leather #e0cfa8", "thong") for a in (15, 33, 51, 69, 87, 101)]
    elif kind == "teppo":
        P.append(end_cap(w, .3, "brass wear=.35", .1, None))
        for l in both:
            P.append(tacks(w, [(20, mid(20, .5)), (44, mid(44, .5)), (68, mid(68, .5)), (92, mid(92, .5))], .42, "brass", l, .25))
            P.append(inlays(w, [("flower", (x0 - 17) / 2, mid((x0 - 17) / 2, .5), .9, 0)], "brass", l))
    elif kind == "wheel":
        P.append(end_cap(w, .7, "horn #cbb58c", .1))
        for l in both:
            P.append(inlays(w, [("diamond", x0 + 3, mid(x0 + 3), 1.1, 90), ("fish", x0 + 7.5, mid(x0 + 7.5), 1.1, 12), ("leaf", x0 + 12, mid(x0 + 12), .8, 18)] + [("leaf", x, mid(x, .45), .6, 0) for x in np.arange(16, 60, 7.0)], "bone", l))
            P.append(tacks(w, [(x, mid(x, u)) for x in np.arange(x0 + 2, -15, 1.3) for u in (.2, .8)], .13, "bone", l, .2))
    elif kind == "hide":
        P += [wrap(w, -16.5, -11.5, "leather #4a2a1a", "thong"), wrap(w, 28, 40, "suede #7a5230", "hide"), tassel((40, 0, w.girth(40)[:, 1].min()), "wool #8e2323", 6)]
    else:
        raise KeyError("no ornaments '%s'" % kind)
    return join(P)


LOCKS = dict(flint=flintlock, percussion=percussion, match=matchlock, snapmatch=snapmatch, slot=slotlock, miquelet=miquelet, wheel=wheellock)


# ---------------------------------------------------------------- bolt actions
def dome(w, x0, x1, h=.42, mat=None, low=-.06, r=None, n=15, wide=None):
    """upper hand guard: a half shell of wood (or metal) over the barrel from x0 to x1"""
    m = mat or w.stock.mat
    xs = [x0, x0 + .15] + list(np.linspace(x0 + 1, x1 - 1, max(2, int((x1 - x0) / 3)))) + [x1 - .15, x1]
    V = []
    for i, x in enumerate(xs):
        q = (r or w.barrel.r(x)) + h - (.14 if i in (0, len(xs) - 1) else 0)
        k = (wide or (q + .12)) / q
        t = np.linspace(0, np.pi, n)
        V.append(np.concatenate([np.c_[np.full(n, x), np.cos(t) * q * k, low + np.sin(t) * (q - low)], [(x, -q * k * .5, low), (x, q * k * .5, low)]]))
    p = grid(np.array(V), wrap=True, mat=m, caps=True)
    p.uv = p.uv[:, ::-1]
    f = lambda x: np.c_[np.cos(np.linspace(0, np.pi, 9)) * ((r or w.barrel.r(x)) + h + .1), np.sin(np.linspace(0, np.pi, 9)) * ((r or w.barrel.r(x)) + h)] if x0 - .1 <= x <= x1 + .1 else None
    w.bodies.append(f)
    return p


def bolt_handle(x, r=.86, l=6.6, down=0.0, sweep=0.0, knob=.95, kind="ball", mat="steel wear=.3", z=0.0, thin=.42):
    """handle on the right side at x: down 0 (straight out) .. 80 degrees, sweep = cm to the rear. kind of knob: ball, plum, pear, flat, hook"""
    a = math.radians(down)
    c, s_ = math.cos(a), math.sin(a)
    if down > 25:                                               # goes out, then bends down
        P = [(x, -r * .5, z), (x, -r - .75, z + .02), (x - sweep * .25, -r - 1.35, z - .35), (x - sweep * .7, -r - 1.35 - c * (l - 2.6), z - .35 - s_ * (l - 2.6)), (x - sweep, -r - 1.35 - c * (l - 1.7), z - .35 - s_ * (l - 1.7))]
    else:
        P = [(x, -r * .5, z), (x, -r - .8, z), (x - sweep * .5, -r - (l - 1.7) * .6 * c, z - (l - 1.7) * .6 * s_), (x - sweep, -r - (l - 1.7) * c, z - (l - 1.7) * s_)]
    Q = path(np.array(P, float), 16)
    p = [tube(Q, np.interp(np.linspace(0, 1, 16), [0, .2, .4, 1], [.62, .6, thin + .06, thin]), 12, mat)]
    d = Q[-1] - Q[-2]
    d /= np.linalg.norm(d)
    e = Q[-1]
    k = dict(ball=[(-.1, thin), (.0, thin + .02), (.35, knob * .8, S), (knob * 1.0, knob, S), (knob * 1.75, knob * .72, S), (knob * 2.0, 0)], plum=[(-.1, thin), (.1, thin + .05), (knob * .7, knob * .82, S), (knob * 1.4, knob * .92, S), (knob * 2.4, knob * .62, S), (knob * 2.75, 0)],
             pear=[(-.6, thin), (.2, thin * 1.2, S), (knob * .8, knob * .8, S), (knob * 1.5, knob, S), (knob * 2.1, knob * .7, S), (knob * 2.3, 0)], flat=[(-.1, thin), (.1, knob * .8), (.4, knob), (1.0, knob), (1.2, knob * .85), (1.2, 0)])[kind if kind != "hook" else "ball"]
    p.append(turn(k, mat, seg=18).aim(e, e + d, (1, 0, 0)))
    return join(p)


ACTION = dict(                                                  # ring, bridge: (x0, x1, radius); hx: bolt handle; tail: profile behind the bridge; the numbers are cm from the breech
    mauser=dict(ring=(-3.4, .5, 1.72), bridge=(-15.2, -11.2, 1.66), hx=-16.1, tail=[(-15.3, 1.3), (-16.9, 1.32), (-17.4, 1.15), (-18.6, .95), (-18.6, .72), (-20.4, .7), (-20.6, .5), (-20.6, 0)], safety="wing", clip=True, claw=True),
    springfield=dict(ring=(-3.4, .5, 1.72), bridge=(-14.4, -10.8, 1.62), hx=-15.4, tail=[(-14.6, 1.25), (-16.2, 1.25), (-16.8, 1.0), (-18.0, .85), (-18.2, .55), (-18.9, .5), (-19.0, .95), (-19.9, .95), (-20.1, .8), (-20.1, 0)], safety="wing", clip=True, claw=True),
    arisaka=dict(ring=(-3.4, .5, 1.72), bridge=(-14.0, -10.6, 1.6), hx=-15.0, tail=[(-14.2, 1.2), (-15.6, 1.2), (-15.8, 1.5), (-17.0, 1.52), (-17.2, 1.35), (-17.4, .7), (-17.4, 0)], safety=None, clip=True, claw=False, cover=(-13.6, -.4)),
    lee=dict(ring=(-3.0, .4, 1.7), bridge=(-9.6, -8.0, 1.9), hx=-14.9, tail=[(-15.2, 1.02), (-16.4, 1.0), (-16.6, .75), (-17.4, .7), (-17.4, 0)], safety="lee", clip=True, claw=False, body_to=-13.6, wall=.55),
    mosin=dict(ring=(-3.6, .5, 1.7), bridge=(-15.4, -10.9, 1.55), hx=-9.4, tail=[(-15.5, .95), (-17.8, .92), (-18.0, .7), (-18.6, .68), (-18.8, 1.0), (-19.6, 1.05), (-20.2, 1.0), (-20.4, .8), (-20.4, 0)], safety=None, clip=True, claw=False, split=True, hex_=True),
    lebel=dict(ring=(-3.6, .5, 1.68), bridge=(-14.0, -9.8, 1.62), hx=-8.6, tail=[(-14.1, .95), (-15.6, .92), (-15.8, .62), (-16.6, .62), (-16.8, .98), (-17.8, 1.0), (-18.1, .8), (-18.1, 0)], safety=None, clip=False, claw=False, split=True),
    mannlicher=dict(ring=(-3.4, .5, 1.7), bridge=(-14.6, -11.4, 1.6), hx=-15.6, tail=[(-14.7, 1.15), (-16.6, 1.12), (-16.9, .85), (-18.0, .8), (-18.2, 1.0), (-19.2, 1.0), (-19.4, .8), (-19.4, 0)], safety="wing", clip=False, claw=False),
    commission=dict(ring=(-3.6, .5, 1.75), bridge=(-14.8, -10.4, 1.6), hx=-9.0, tail=[(-14.9, 1.1), (-16.8, 1.08), (-17.2, .85), (-18.6, .8), (-18.8, .95), (-19.6, .95), (-19.8, .7), (-19.8, 0)], safety="wing", clip=False, claw=False, split=True),
    single=dict(ring=(-3.8, .5, 1.75), bridge=(-14.0, -8.6, 1.68), hx=-7.6, tail=[(-14.1, 1.1), (-16.0, 1.1), (-16.3, .8), (-17.2, .78), (-17.4, 1.12), (-18.6, 1.15), (-19.0, .9), (-19.0, 0)], safety=None, clip=False, claw=False, split=True),
    needle=dict(ring=(-5.6, .4, 1.95), bridge=(-17.0, -9.6, 1.95), hx=-7.6, tail=[(-17.1, 1.45), (-18.6, 1.42), (-18.8, 1.1), (-20.6, 1.0), (-20.8, 1.2), (-21.4, 1.2), (-21.6, .9), (-21.6, 0)], safety=None, clip=False, claw=False, split=True))


def bolt_action(w, style="mauser", mat=BLUED, bright="steel wear=.25", handle=None, z_wood=-.7, **over):
    """receiver with bolt, handle, extractor, cocking piece and safety; see ACTION. handle: options of bolt_handle"""
    a = {**ACTION[style], **over}
    x0, x1, r = a["ring"]
    b0, b1, rb = a["bridge"]
    P = [turn([(x0, .9), (x0, r), (x1, r), (x1, .5)], mat, seg=28, b=.06)]
    P.append(turn([(b0, .9), (b0, rb), (b1, rb), (b1, .9), (b0, .9)], mat, seg=28, b=.06))
    e = a.get("body_to", b0)
    wl, wr = a.get("wall", .3), -.25
    y = min(r, rb) - .06
    P.append(slab([(e, -2.0), (x0 + .3, -2.0), (x0 + .3, wl), (b1 - .2, wl), (e, wl if a.get("wall") else wl - .2)], y - .42, y, mat, b=.08))
    P.append(slab([(e, -2.0), (x0 + .3, -2.0), (x0 + .3, wr), (b1 - .2, wr), (e, wr)], -y, -y + .42, mat, b=.08))
    P.append(slab([(e, -2.0), (x0 + .3, -2.0), (x0 + .3, -.95), (e, -.95)], -y, y, mat, b=.05))
    P.append(bar(a["tail"][0][0], x0 + .4, .86, bright, seg=22))      # bolt
    if a.get("claw"):
        t = np.radians(np.linspace(168, 212, 7))
        V = np.array([np.c_[np.full(14, x), np.concatenate([np.cos(t) * q1, np.cos(t[::-1]) * .8]), np.concatenate([-np.sin(t) * q1, -np.sin(t[::-1]) * .8])] for x, q1 in ((b1 - 1.5, .9), (b1 - 1.2, 1.02), (x0 + .2, 1.02))])
        P.append(grid(V, wrap=True, mat=bright, caps=True).rot("x", -14))
        P.append(turn([(-7.2, .8), (-7.2, 1.0), (-6.5, 1.0), (-6.5, .8)], bright, seg=22))
    if a.get("split"):                                           # the handle turns in a cut of the bridge: rib along the bolt
        P.append(right([(a["hx"] - .9, -.32), (a["hx"] + .9, -.32), (a["hx"] + .9, .32), (a["hx"] - .9, .32)], .7, 1.45, bright, b=.08))
        P.append(slab([(a["hx"] + .3, .7), (x0 + .2, .7), (x0 + .2, 1.12), (a["hx"] + .3, 1.12)], -.3, .3, bright, b=.08).rot("x", 62))
        P.append(slab([(b0 + .1, rb - .22), (b1 + .02, rb - .22), (b1 + .02, rb + .06), (b0 + .1, rb + .06)], -.36, .36, "castiron #14110f", b=.02))
    if a.get("hex_"):
        P.append(turn([(x0 + .5, r + .02), (x1 + .8, r + .02)], mat, seg=8, a0=math.pi / 8).scale((1, 1.03, 1.03)))
    P.append(turn(a["tail"][::-1], bright, seg=22))
    if style in ("springfield", "mosin", "lee", "lebel", "single"):   # knurled cocking knob
        q = [p for p in a["tail"] if p[1] > .9][-1]
        P.append(knurl(q[0], q[0] + .75, q[1] + .03, bright, n=22, depth=.07))
    if style == "arisaka":
        P.append(knurl(-17.0, -15.9, 1.56, bright, n=26, depth=.08))
    if a.get("safety") == "wing":
        q = a["tail"][1][0] + .9
        P += [slab([(-.55, .9), (.55, .9), (.75, 2.1, .3), (.4, 2.6, S), (-.4, 2.6, S), (-.75, 2.1, .3)], -.13, .13, mat, b=.05).rot("z", 90).move(q, 0, 0), bar(q - .6, q + .9, .36, mat, 0, 1.12, 12)]
    elif a.get("safety") == "lee":
        P.append(left([(-15.6, -.9, S), (-14.6, -.7, S), (-14.4, .1, S), (-15.2, .3, S), (-16.4, 1.1, .2), (-16.9, .8, .2), (-16.2, -.3, S)], 1.35, 1.7, mat, b=.08))
    if a.get("clip"):                                            # guide for the loading clip
        c = b1 - .35
        for s_ in (-1, 1):
            P.append(slab([(c - .5, rb - .35), (c + .3, rb - .35), (c + .3, rb + .42, .1), (c - .5, rb + .42, .1)], s_ * .55, s_ * 1.0, mat, b=.05))
    if style == "lee":                                           # high bridge
        P.append(slab([(b0, .2), (b1, .2), (b1, 1.95, .2), (b0, 1.95, .2)], 1.3, 1.75, mat, b=.08))
        P.append(slab([(b0, .2), (b1, .2), (b1, 1.95, .2), (b0, 1.95, .2)], -1.75, -1.3, mat, b=.08))
    if a.get("cover"):                                           # dust cover
        u0, u1 = a["cover"]
        t = np.linspace(-.25, np.pi + .25, 17)
        V = np.array([np.c_[np.full(17, x), np.cos(t) * q, np.sin(t) * q] for x, q in ((u0, r + .06), (u0, r + .16), (u0 + .8, r + .2), (u0 + .85, r + .12), (u1 - .9, r + .12), (u1 - .85, r + .2), (u1, r + .16), (u1, r + .02))])
        P.append(grid(V, mat=mat, flip=True))
    P.append(bolt_handle(a["hx"], mat=bright, **(handle or {})))
    return join(P)


def box_mag(P, half=1.15, mat=BLUED, ribs=0, base=.0, b=.12, rib=.1):
    """magazine box from its side view (first two points = the top edge, front then rear). ribs: pressed grooves along it; base: thickness of a floor plate"""
    out = [slab(P, -half, half, mat, b=b)]
    if ribs:
        q = np.array([p[:2] for p in P], float)
        n = len(q)
        f, r_ = q[:1 + (n - 2) // 2 + 0], q[::-1]
        A, B, C, D = q[1], q[0], q[-1], q[2]
        for k in np.linspace(.2, .8, ribs):
            t0, t1 = A + (B - A) * k, D + (C - D) * k
            for s_ in (-1, 1):
                out.append(tube(np.array([[*(t0 + (t1 - t0) * u), 0] for u in (.12, .5, .92)])[:, [0, 2, 1]] + np.array([0, s_ * (half - .02), 0]), rib, 6, mat))
    return join(out)


def bolt_guard(w, T, x0=None, mat=BLUED, deep=3.0, wide=1.7, floor=None):
    """trigger guard with floor plate of a repeating rifle; T = trigger; x0 = front end of the plate"""
    lo = w.stock.low
    a, b = T + 4.3, T - 3.4
    P = [(x, lo(x) - .08) for x in np.linspace(x0 if x0 is not None else a + 4, a + .5, 5)] + bow(a, b, lo(a) - .1, deep, k=2.5, z1=lo(b) - .1)[1:-1] + [(x, lo(x) - .08) for x in np.linspace(b - .4, b - 6.5, 4)]
    W = [wide * .8] + [wide] * 4 + list(np.interp(np.linspace(0, 1, 9), [0, .3, .5, .7, 1], [wide * .7, wide * .72, wide * .85, wide * .72, wide * .7])) + [wide * .75, wide * .75, wide * .75, wide * .5]
    p = [strap(P, W, .3, mat, 70)]
    if floor:
        f0, f1 = floor
        p.append(slab([(f0, lo(f0) - .22), (f1, lo(f1) - .22), (f1, lo(f1) + .2), (f0, lo(f0) + .2)], -wide * .72, wide * .72, mat, b=.1))
    for x in (b - 5.2, (x0 if x0 is not None else a + 4) + .8):
        p.append(screw((x, 0, lo(x) - .22), (0, 0, -1), .42, .08, 50, mat))
    return join(p)


NOSE = {}


def nose(kind):
    def f(fn):
        NOSE[kind] = fn
        return fn
    return f


def _wood_cap(w, x0, x1, mat, t=.12):
    """metal cap over the end of the fore-end, open for the barrel"""
    rows = [np.c_[np.full(44, x), w.girth(min(x, w.end - .02), 44, h)] for x, h in ((x0, -.05), (x0, t - .04), (x0 + .05, t), (x1 - .15, t), (x1, t * .2))]
    p = grid(np.array(rows), wrap=True, mat=mat, smooth=np.repeat([False, True, True, False], 44))
    return join([p, Part(rows[-1], [tuple(range(44))], mat=mat, smooth=False)])


@nose("mauser")
def _n(w, L, e, m):
    z = -w.barrel.r(e) - 1.0
    return [_wood_cap(w, e - 2.2, e + .3, m), band(w, e - 7.2, e - 5.4, m, .16), slab([(e - 5.5, z - 1.2), (e + 2.6, z - 1.2, .2), (e + 2.6, z - .35), (e - .2, z - .3), (e - 1.0, z + .3), (e - 5.5, z + .3)], -.55, .55, m, b=.1), right([(e - 7.0, -1.2), (e - 5.6, -1.2), (e - 5.6, -.4), (e - 7.0, -.4)], w.girth(e - 6)[:, 0].max() - .1, w.girth(e - 6)[:, 0].max() + .4, m, b=.1)]


@nose("lee")
def _n(w, L, e, m):
    """stub nose of the SMLE: cap with ears for the foresight and a boss for the sword"""
    r = 1.55
    P = [band(w, e - 1.6, e + .2, m, .14), turn([(e - .4, 0), (e - .4, 1.9), (L - .5, 1.75), (L - .4, 1.6), (L - .4, 0)], m, seg=28), slab([(e - 1.2, -1.2), (L - .6, -1.2), (L - .6, -3.3, .3), (e - .4, -3.6, .4)], -1.05, 1.05, m, b=.2),
         turn([(L - .8, 0), (L - .8, .72), (L + 1.1, .72), (L + 1.1, .0)], m, z=-2.75, seg=16), slab([(L - 4.4, 1.2), (L - 1.0, 1.2), (L - .7, 2.9, .4), (L - 2.6, 3.5, .7), (L - 3.6, 2.6, S)], 1.05, 1.28, m, b=.05), slab([(L - 4.4, 1.2), (L - 1.0, 1.2), (L - .7, 2.9, .4), (L - 2.6, 3.5, .7), (L - 3.6, 2.6, S)], -1.28, -1.05, m, b=.05),
         screw((e + 1.2, -1.85, -.6), (0, -1, 0), .4, .12, 20, m)]
    return P


@nose("plain")
def _n(w, L, e, m):
    return [_wood_cap(w, e - 1.8, e + .15, m)]


@nose("lug")
def _n(w, L, e, m):
    z = -w.barrel.r(e) - .95
    return [_wood_cap(w, e - 2.6, e + .3, m), slab([(e - 2.4, z - .95), (e + 1.4, z - .95, .15), (e + 1.4, z - .3), (e, z + .2), (e - 2.4, z + .3)], -.5, .5, m, b=.1)]


@nose("french")
def _n(w, L, e, m):
    z = -w.barrel.r(e) - .8
    return [_wood_cap(w, e - 4.6, e + .4, m, .1), slab([(e + .2, z - .5), (e + 2.2, z - .5, .15), (e + 2.2, z + .2), (e + .2, z + .3)], -.35, .35, m, b=.08), band(w, e - 4.8, e - 3.4, m, .14)]


def boltgun(w):
    """assembly of the bolt-action rifles"""
    o, g = w.o, w.get
    L, T = o["barrel"], g("trig", -18.0)
    m, br, fit = g("metal", BLUED), g("bright", "steel wear=.25"), g("fit", g("metal", BLUED))
    o.setdefault("form", "step"), o.setdefault("breech", 1.5), o.setdefault("muzzle", .78), o.setdefault("cal", .8), o.setdefault("bmat", m)
    w.barrel = B = barrel_of(o)
    w.end = e = L - g("bare", 8.0)
    low = g("low", -5.5)
    split = g("two_piece")                                       # butt and fore-end apart: (rear end of the fore-end, front end of the butt)
    R = rungs(g("butt", "mauser"), g("pull"), g("drop", 0.0), g("thick", 1.0), g("tall", 1.0), g("wrist", 1.0), shift=T + 6.2)
    zt, fd, fs = g("rail", -.62), g("fore_deep", 1.05), g("side", .62)
    F = [(12.0, -.05, 12.0, -B.r(12) - fd - 1.05, B.r(12) + fs + .2, 7, 2.5), (22, 0, 22, -B.r(22) - fd - .5, B.r(22) + fs + .05, 7, 2.4), (e * .6 + 8, .02, e * .6 + 8, -B.r(e * .6) - fd - .05, B.r(e * .6) + fs, 7, 2.3), (e, .04, e, -B.r(e) - fd + .1, B.r(e) + fs - .1, 7, 2.3)]
    A = [(T + .6, -1.35, T + .6, -6.0, 2.22, 4, 3), (T + 4, zt - .1, T + 4, low - .15, 2.4, 7, 3.4), (-1.0, zt, -1.0, low, 2.42, 7, 3.4), (5.5, zt + .25, 5.5, low + .85, 2.35, 7, 3.0)]
    if split:
        x, r = split[1] + .5, R[-1]                              # the wrist runs into the socket
        if x > r[0]:
            k = (x - r[0]) / (R[-1][0] - R[-2][0])
            R.append((x, r[1] + (r[1] - R[-2][1]) * k * .7, x, r[3] + (r[3] - R[-2][3]) * k * .4, r[4], 2.6, 2.6, 0, 0))
        w.stock = Stock(R, g("wood", "walnut gloss=.12 wear=.3"))
        q = [r for r in A if r[0] > split[0]] + F
        q = [(split[0], q[0][1], split[0], g("fore_low", low + .1), q[0][4], 6, 3)] + q
        f2 = Stock(q, g("wood", "walnut gloss=.12 wear=.3"))
        w.add(w.stock.part, f2.part)
        w.stock, w.butt = f2, w.stock
    else:
        w.stock = w.butt = Stock(R + A + F, g("wood", "walnut gloss=.12 wear=.3"))
        w.add(w.stock.part)
    fw, bt = w.stock, w.butt
    if g("groove"):                                              # finger groove in the fore-end
        a, b = g("groove")
        P = fw.P.reshape(-1, 3)
        k = np.clip((P[:, 0] - a) / 2, 0, 1) * np.clip((b - P[:, 0]) / 2, 0, 1) * np.exp(-((P[:, 2] + 1.1) / .42) ** 2)
        P[:, 1] -= np.sign(P[:, 1]) * k * .3
        fw.part.v[:len(P)] = P
    w.bodies = [lambda x: fw.at(x)[:, 1:] if fw.mx[0] <= x <= e else None, lambda x: B.ring(x) if x > -.2 else None]
    w.add(B.part, bolt_action(w, g("action", "mauser"), m, br, g("handle"), **(g("action_opts") or {})))
    for q in g("handguard") or [(9.0, e - 6.0)]:
        w.add(dome(w, *q[:2], **(q[2] if len(q) > 2 else {})))
    for x, z in g("cross") or []:                                # recoil bolt through the stock
        for l in (False, True):
            y, _ = fw.side(x, z, l)
            w.add(post((x, y[0] * .9, z), (0, 1 if l else -1, 0), .55, abs(y[0]) * .1 + .06, fit, 16))
    # tang behind the receiver
    a0 = ACTION[g("action", "mauser")]["bridge"][0]
    if g("tang", True):
        xs = np.linspace(T - 6.8, a0 + .4, 7)
        w.stock = bt
        w.add(strap([(x, bt.top(x) + .02) for x in xs[:-1]] + [(xs[-1], bt.top(xs[-1]) + .25)], [.8, 1.7, 1.9, 2.0, 2.1, 2.2, 2.3], .22, m, 22), screw((T - 5.6, 0, bt.top(T - 5.6) + .1), (.1, 0, 1), .42, .08, 30, m))
    w.stock = bt if not split else bt
    if g("guard", True):
        q = dict(mat=fit, floor=(T + 4.6, -2.0))
        q.update(g("guard") if isinstance(g("guard"), dict) else {})
        if split:
            class Low:                                          # the plate runs under butt, receiver and fore-end
                low = staticmethod(lambda x: bt.low(x) if x < split[1] else low if x < split[0] else fw.low(x))
            w.stock = Low
        w.add(bolt_guard(w, T, **q))
    w.add(trigger(w, T, 2.7, fit, z=-5.2, curve=.75))
    w.stock = bt
    w.add(butt_plate(w, **{**dict(mat=g("plate_mat", fit), t=.28, tang=4.0, tang_w=2.4), **(g("butt_plate") or {})}))
    w.stock = fw
    for q in g("magazine") or []:
        w.add(box_mag(**{"mat": fit, **q}))
    if g("socket"):                                              # steel wrist socket (Lee) or bare receiver sides (Lebel, Martini)
        w.add(slab(**{"mat": m, "b": .18, **g("socket")}))
    for q in g("bands") or []:
        x, l, *r = q
        x = x if x >= 0 else L + x
        r = r[0] if r else {}
        w.add(band(w, x - l / 2, x + l / 2, **{**dict(mat=fit, t=.13), **{a: b for a, b in r.items() if a not in ("swivel", "screw", "spring")}}))
        z = w.girth(x)[:, 1].min()
        if r.get("swivel") or r.get("screw"):
            w.add(slab([(x - .45, z - .6, .2), (x + .45, z - .6, .2), (x + .45, z + .1), (x - .45, z + .1)], -.5, .5, fit, b=.08))
        if r.get("swivel"):
            w.add(swivel((x, 0, z - .4), 4.2, 2.0, mat=fit))
            w.marks["swivel1"] = np.array([x, 0, z - 2.2])
        if r.get("spring"):
            y, _ = fw.side(x + l / 2 + 2.5, -.7)
            w.add(right([(x + l / 2 + .1, -.95), (x + l / 2 + 5.0, -.9), (x + l / 2 + 5.0, -.5), (x + l / 2 + .1, -.4)], -y[0] - .1, -y[0] + .1, fit, b=.05))
    w.add(NOSE[g("nose", "mauser")](w, L, e, fit))
    if g("rod"):
        z = -B.r(e) - g("rod_drop", .62)
        w.add(turn([(e - 3, 0), (e - 3, .3), (e + g("rod"), .3), (e + g("rod"), .42), (e + g("rod") + .8, .42), (e + g("rod") + .9, .3), (e + g("rod") + .9, 0)], br, z=z, seg=12))
    if g("fore_sight", "barley"):
        w.add(foresight(w, g("fore_x", L - 1.8), g("fore_sight", "barley"), fit, g("sight_h", .75)))
    if g("rear_sight", "tangent"):
        w.add(rearsight(w, g("rear_x", 5.5), g("rear_sight", "tangent"), fit))
    for q in g("extra") or []:
        w.add(q(w))
    grip = (T - 7.0, 0, (bt.top(T - 7) + bt.low(T - 7)) / 2)
    h = g("hold", T + 44.0)
    w.stock = bt
    w.marks.update(grip=grip, left=(h, 0, w.girth(h)[:, 1].min()), muzzle=(L, 0, 0), butt=tuple(bt.P[0].mean(0)), trigger=(T, 0, -7.0), breech=(0, 0, 0))
    q = g("rear_swivel", T - 23.0)
    if q is not None:
        z = bt.low(q)
        sl = bt.low(q + 1) - bt.low(q - 1)
        w.add(post((q, 0, z + .3), (0, 0, -1), .42, .9, fit, 12), swivel((q, 0, z - .6), 4.2, 2.0, mat=fit))
        w.marks["swivel2"] = np.array([q, 0, z - 2.4])
    w.stock = bt


# ---------------------------------------------------------------- guns built round a metal frame
def bore_part(w):
    return w.barrel.part


def loop(P, wide=1.1, t=.32, mat=BLUED, n=44):
    """closed flat loop through points (x, z): lever rings, skeleton parts"""
    P = np.asarray(P, float)
    Q = path(np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]], n, closed=True)
    return strap(np.concatenate([Q, Q[:1] + 1e-4]), wide, t, mat, n + 1)


def framegun(w):
    """assembly of guns with a metal frame between butt and barrel: levers, falling blocks, shotguns, submachine guns, assault rifles.
    frame: list of slab() options (y = half width, side=-1/1 for one side only); joint: (x, top, bottom, half width) where the butt meets the frame;
    fore: rungs of a fore-end; tubes: [(x0, x1, radius, z, material)]; parts: functions of w that give more pieces"""
    o, g = w.o, w.get
    L, T = o["barrel"], g("trig", -15.0)
    m, fit = g("metal", BLUED), g("fit", g("metal", BLUED))
    wood = g("wood", "walnut gloss=.12 wear=.3")
    w.wood, w.metal, w.fit = wood, m, fit
    o.setdefault("bmat", m), o.setdefault("cal", .8)
    w.barrel = B = barrel_of(o)
    d = g("double", 0.0)                                         # two barrels side by side, d from the middle
    w.add(*([B.part.move(0, d, 0), B.part.move(0, -d, 0), slab([(.5, B.r(0) * .6), (L - .3, B.r(L) * .6), (L - .3, B.r(L) + .12), (.5, B.r(0) + .12)], -.35, .35, B.mat, b=.06)] if d else [B.part]))
    w.bodies = [lambda x: np.concatenate([B.ring(x) + (d, 0), B.ring(x) - (d, 0)]) if B.x0 < x < B.x1 else None]
    for q in g("frame") or []:
        q = dict(q)
        y, s_ = q.pop("y", 1.6), q.pop("side", 0)
        y0, y1 = (-y, y) if not np.ndim(y) else y
        if s_:
            y0, y1 = (y0, y1) if s_ > 0 else (-y1, -y0)
        w.add(slab(y0=y0, y1=y1, **{"mat": m, "b": .1, **q}))
    for q in g("tubes") or []:
        a, b, r, z, *k = q
        w.add(bar(a, b, r, k[0] if k else m, z=z, seg=k[1] if len(k) > 1 else 20, b=.06))
        w.bodies.append(lambda x, a=a, b=b, r=r, z=z: ring(16, r) + (0, z) if a <= x <= b else None)
    bt = None
    if g("butt"):
        free = not isinstance(g("butt"), str)                    # own list of rungs in cm of the gun
        R = list(g("butt")) if free else rungs(g("butt"), g("pull"), g("drop", 0.0), g("thick", 1.0), g("tall", 1.0), g("wrist", 1.0), shift=T + 6.2, up=g("up", 0.0))
        j = None if free else g("joint")
        if g("whole"):                                           # butt and fore-end in one piece of wood
            R = R + list(g("fore"))
        if j:
            R = [r for r in R if r[0] < j[0] - 3.6]
            R.append((j[0], j[1], j[0] + (j[5] if len(j) > 5 else 0), j[2], j[3], j[4] if len(j) > 4 else 3.4, j[4] if len(j) > 4 else 3.4))
        w.butt = bt = Stock(R, wood)
        w.add(bt.part)
        w.stock = bt
        if g("butt_plate", True):
            w.add(butt_plate(w, **{**dict(mat=g("plate_mat", fit), t=.28, tang=4.0, tang_w=2.0), **(g("butt_plate") if isinstance(g("butt_plate"), dict) else {})}))
        if g("upper_tang"):
            a, b = g("upper_tang")
            w.add(strap([(x, bt.top(x) + .02) for x in np.linspace(a, b, 6)], [.7, 1.3, 1.4, 1.5, 1.6, 1.6], .2, m, 18), screw((a + 1.2, 0, bt.top(a + 1.2) + .1), (.1, 0, 1), .4, .08, 30, m))
    if g("fore"):
        w.fore = F = bt if g("whole") else Stock(g("fore"), g("fore_wood", wood))
        a, b = F.mx[0], F.mx[-1]
        w.bodies.append(lambda x: F.at(x)[:, 1:] if a <= x <= b else None)
        w.end = b
        if not g("whole"):
            w.add(F.part)
        w.stock = F
        if g("fore_cap"):
            w.add(_wood_cap(w, b - g("fore_cap"), b + .15, g("cap_mat", fit)))
        for q in g("handguard") or []:
            w.add(dome(w, *q[:2], **(q[2] if len(q) > 2 else {})))
        if g("nose"):
            w.add(NOSE[g("nose")](w, L, b, fit))
    for q in g("bands") or []:
        x, l, *r = q
        x = x if x >= 0 else L + x
        r = r[0] if r else {}
        w.add(band(w, x - l / 2, x + l / 2, **{**dict(mat=fit, t=.13), **{a: b for a, b in r.items() if a not in ("swivel", "screw", "spring")}}))
        z = w.girth(x)[:, 1].min()
        if r.get("swivel") or r.get("screw"):
            w.add(slab([(x - .45, z - .6, .2), (x + .45, z - .6, .2), (x + .45, z + .1), (x - .45, z + .1)], -.5, .5, fit, b=.08))
        if r.get("swivel"):
            w.add(swivel((x, 0, z - .4), 3.6, 2.0, mat=fit))
            w.marks["swivel1"] = np.array([x, 0, z - 2.2])
    if g("trigger", True):
        w.add(trigger(w, T, **{**dict(l=2.5, mat=fit, z=g("trig_z", -5.2), curve=.75), **(g("trigger") if isinstance(g("trigger"), dict) else {})}))
    for q in g("magazine") or []:
        w.add(box_mag(**{"mat": fit, **q}))
    for f in g("parts") or []:
        p = f(w)
        w.add(*(p if isinstance(p, (list, tuple)) else [p]))
    if g("fore_sight"):
        q = g("fore_sight")
        w.add(foresight(w, g("fore_x", L - 1.8), **{**dict(kind=q if isinstance(q, str) else "barley", mat=fit), **(q if isinstance(q, dict) else {})}))
    if g("rear_sight"):
        q = g("rear_sight")
        w.add(rearsight(w, g("rear_x", 6.0), **{**dict(kind=q if isinstance(q, str) else "notch", mat=fit), **(q if isinstance(q, dict) else {})}))
    if g("ribs"):                                                # pressed grooves or raised ribs: [(x, z), ...] lines, width, height
        for P, r, y in g("ribs"):
            for s_ in (-1, 1):
                w.add(tube(np.array([(a, s_ * y, b) for a, b in P], float), r, 6, m, caps=True))
    x = T - 7.0
    if g("grip"):
        gp = (g("grip")[0], 0, g("grip")[1])
    else:
        gp = (x, 0, (bt.top(x) + bt.low(x)) / 2) if bt else (T - 3, 0, -8)
    h = g("hold", T + 44.0)
    z = w.girth(h)[:, 1].min() if g("hold_z") is None else g("hold_z")
    w.stock = bt or w.stock
    end = tuple(bt.P[0].mean(0)) if bt else g("butt_at", (T - 33.0, 0, -5))
    w.marks.update(grip=gp, left=(h, 0, z), muzzle=(B.x1, 0, 0), butt=end, trigger=(T, 0, g("trig_z", -5.2) - 1.8), breech=(0, 0, 0))
    q = g("rear_swivel")
    if q is not None and bt:
        z = bt.low(q)
        w.add(post((q, 0, z + .3), (0, 0, -1), .42, .9, fit, 12), swivel((q, 0, z - .6), 3.8, 2.0, mat=fit))
        w.marks["swivel2"] = np.array([q, 0, z - 2.4])
    if g("sling_ring"):
        w.add(saddle_ring(w, -8.0, -1.4, 1.62))
    if g("decor"):
        w.add(decorate(w, g("decor")))


def bow_guard(a, b, z0, deep=2.9, wide=1.5, t=.28, mat=BLUED, front=3.0, rear=5.0, z1=None):
    """plain trigger guard between x = a (front) and b (rear) under a frame whose underside is z0 (z1 at the rear)"""
    z1 = z0 if z1 is None else z1
    P = [(a + front, z0 - .1), (a + .6, z0 - .1)] + bow(a, b, z0 - .1, deep, k=2.6, z1=z1 - .1)[1:-1] + [(b - .5, z1 - .1), (b - rear, z1 - .1 - .12 * rear * (z0 - z1 != 0))]
    n = len(P)
    return strap(P, [wide * .7, wide * .75] + list(np.interp(np.linspace(0, 1, n - 4), [0, .5, 1], [wide * .75, wide, wide * .75])) + [wide * .75, wide * .5], t, mat, 60)


def hammer_spur(x, z, mat=BLUED, s=1.0, half=.45, cocked=0):
    """outside hammer in the middle of the gun; x, z = its axis"""
    P = [(.9, -.3, S), (1.15, 1.6, S), (1.35, 2.9), (1.25, 3.7), (.3, 4.0, S), (-1.2, 4.3, S), (-2.4, 4.05, .1), (-2.2, 3.7, .1), (-1.0, 3.45, S), (-.1, 2.6, S), (-.35, 1.0, S), (-.9, -.2, S), (0, -.9, S)]
    p = slab([(a * s + x, b * s + z) + tuple(r) for a, b, *r in P], -half, half, mat, b=.12, g=.1)
    return p.rot("y", -cocked, (x, 0, z))


def saddle_ring(w, x=-9.0, z=-1.5, y=1.75, mat="steel wear=.3"):
    """bar and ring at the left side of cavalry carbines"""
    return join([pipe([(x - 2.4, y - .1, z), (x - 2.2, y + .7, z), (x + 2.2, y + .7, z), (x + 2.4, y - .1, z)], .2, mat, 8, 24), pipe([(x + math.cos(t) * 1.3, y + .75 + .2 * math.sin(t), z - 1.25 + math.sin(t) * 1.3) for t in np.linspace(0, 2 * np.pi, 13)[:-1]], .17, mat, 7, 30, closed=True)])


# ---------------------------------------------------------------- parts of modern arms
def shell(x0, x1, half, z0, z1, mat=PARK, k=3.4, ribs=(), n=17, end=.25, z1b=None, step=2.0):
    """arched cover, open below: x0..x1, half width, from z0 up to z1 (z1b at the front). k: 2 round .. 6 boxy; ribs: raised bands [(x, width), ...]"""
    t = np.linspace(0, np.pi, n)
    e = 2 / k
    c, s_ = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e, np.sin(t) ** e
    z1b = z1 if z1b is None else z1b
    st = [(x0, -end), (x0 + end * .5, -end * .25), (x0 + end, 0)]
    xs = sorted(set([x0 + end + .02, x1 - end - .02] + [q for x, w_ in ribs for q in (x - w_ / 2 - .12, x - w_ / 2, x + w_ / 2, x + w_ / 2 + .12)] + list(np.arange(x0 + 1, x1 - 1, step))))
    st += [(x, .12 if any(abs(x - a) <= b / 2 + .01 for a, b in ribs) else 0) for x in xs] + [(x1 - end, 0), (x1 - end * .5, -end * .25), (x1, -end)]
    st = sorted(st)
    R = [np.c_[np.full(n, x), c * (half + d), z0 + s_ * (z1 + (z1b - z1) * (x - x0) / (x1 - x0) - z0 + d)] for x, d in st]
    p = grid(np.array(R), mat=mat)
    caps = [Part(np.concatenate([r, [[r[0, 0], 0, z0]]]), [tuple(range(n + 1))][:1] if i else [tuple(range(n, -1, -1))], mat=mat, smooth=False) for i, r in ((0, R[0]), (1, R[-1]))]
    return join([p] + caps)


def jacket(x0, x1, r, holes, mat=PARK, z=0.0, t=.14, arc=360, fill=.75, seg=None):
    """perforated barrel jacket: holes [(x, angle in degrees from the top towards the right side, length, width), ...]; arc < 360 leaves the underside open"""
    a = math.radians(arc) / 2
    W = r * a
    H = []
    for x, g, l, wd in holes:
        v = math.radians((g + 180) % 360 - 180) * r
        if abs(v) + wd / 2 > W - .1:
            continue
        m = 5
        q = [(x + (l - wd) / 2 + math.cos(b) * wd / 2, v + math.sin(b) * wd / 2) for b in np.linspace(-np.pi / 2, np.pi / 2, m)] + [(x - (l - wd) / 2 - math.cos(b) * wd / 2, v - math.sin(b) * wd / 2) for b in np.linspace(-np.pi / 2, np.pi / 2, m)]
        H.append([(q_[0], q_[1], S) for q_ in q] if l - wd < .05 else [(q_[0], q_[1], .01) for q_ in q])
    e = np.linspace(-W, W, max(5, int(2 * W / .55)))[1:-1]
    p = slab([(x0, -W, .01), (x1, -W, .01)] + [(x1, v, S) for v in e] + [(x1, W, .01), (x0, W, .01)] + [(x0, v, S) for v in e[::-1]], 0, t, mat, b=.03, holes=H, fill=fill, step=.55)

    def f(v):
        g, q = v[:, 2] / r, r - t + v[:, 1]
        return np.c_[v[:, 0], -np.sin(g) * q, z + np.cos(g) * q]
    return p.bend(f)


def ring_holes(x0, x1, step, angles, l=1.0, wd=1.0, shift=False):
    """places for jacket(): rows of holes at the given angles; shift: every second row moves half a step"""
    out = []
    for i, g in enumerate(angles):
        d = step / 2 if shift and i % 2 else 0
        out += [(x + d, g, l, wd) for x in np.arange(x0, x1 - d + .01, step)]
    return out


def pistol_grip(x, z, l=9.6, lean=17.0, depth=4.4, half=1.55, mat="walnut", style="plain", up=0.0):
    """hand grip below a receiver; x, z = middle of its top, lean = degrees to the rear. style: plain, ak, m16, thompson (finger grooves), flare"""
    sh = dict(plain=[(1.0, .52, .5, .95), (.93, .56, .54, 1.02), (.6, .52, .5, 1.0), (.3, .5, .5, .95), (.08, .56, .6, .96), (0, .6, .66, .96)],
              ak=[(1.0, .5, .52, .86), (.94, .56, .56, .94), (.6, .5, .5, 1.0), (.25, .44, .46, .96), (.06, .5, .6, .92), (0, .56, .68, .9)],
              m16=[(1.0, .56, .5, 1.0), (.95, .58, .52, 1.0), (.6, .53, .49, 1.0), (.42, .5, .58, 1.0), (.36, .5, .5, 1.0), (.12, .55, .5, 1.0), (0, .72, .5, 1.0)],
              thompson=[(1.0, .55, .5, .92), (.95, .6, .56, 1.0), (.82, .58, .5, 1.0), (.72, .56, .58, 1.0), (.6, .54, .5, 1.0), (.5, .52, .57, 1.0), (.38, .5, .49, 1.0), (.27, .5, .55, 1.0), (.1, .54, .52, .98), (0, .62, .58, .96)],
              flare=[(1.0, .62, .66, 1.05), (.93, .62, .62, 1.05), (.65, .52, .5, 1.0), (.3, .48, .48, .95), (0, .56, .6, .95)])[style]
    a = math.radians(lean)
    R = []
    for u, b, f, h in sh:
        cx, cz = x - math.sin(a) * u * l, z - math.cos(a) * u * l
        R.append((cx - b * depth * math.cos(a), cz + b * depth * math.sin(a) * .9, cx + f * depth * math.cos(a), cz - f * depth * math.sin(a) * .9, h * half, 2.7, 2.5))
    s_ = Stock(R, mat, 28, .7)
    s_.part.uv = s_.part.uv * 1.0
    return s_.part


def curved_mag(x0, x1, z, l=20.0, radius=26.0, half=1.3, mat=BLUED, ribs=2, lean=0.0, floor=True, spine=True):
    """curved magazine below z between x0 (rear) and x1 (front); radius of its front edge (0: straight), bending forward; ribs along the sides"""
    d = x1 - x0
    if radius <= 0:
        radius = 4000.0
    c = x1 + radius
    a1 = l / (radius + d / 2)
    n = max(3, int(l / 2.2)) if radius < 1000 else 2

    def at(q, a):
        return (c - q * math.cos(a), z - q * math.sin(a))
    arc = lambda q, a, b, m=n: [at(q, u) for u in np.linspace(a, b, m + 1)]
    f = lambda P: [P[0]] + [p + (S,) for p in P[1:-1]] + [P[-1]]
    side_ = lambda q0, q1, a, b: f(arc(q0, a, b)) + f(arc(q1, b, a))
    p = [slab(side_(radius, radius + d, 0, a1), -half, half, mat, b=.16, r=.15)]
    for i in range(ribs):
        q = radius + d * (i + 1) / (ribs + 1)
        for s_ in (-1, 1):
            p.append(slab(side_(q - .28, q + .28, a1 * .06, a1 * .95), *sorted((s_ * (half - .04), s_ * (half + .1))), mat, b=.08, r=.2))
    if spine:
        p.append(slab(side_(radius + d - .04, radius + d + .3, a1 * .02, a1 * .98), -half * .42, half * .42, mat, b=.1, r=.1))
    if floor:
        p.append(slab(side_(radius - .12, radius + d + .12, a1 - .25 / radius * (radius < 1000) - .0, a1 + .28 / (radius + d / 2)), -half - .1, half + .1, mat, b=.1, r=.1))
    q = join(p)
    return q.rot("y", lean, (x0 + d / 2, 0, z)) if lean else q


def drum(x, z, r=8.4, thick=5.6, mat=BLUED, style="ppsh", y=0.0):
    """drum magazine, its axis across the gun. style: ppsh (stepped, with lid), thompson (ribs), snail"""
    h = thick / 2
    p = [turn([(-h, 0), (-h, r * .8), (-h * .8, r * .97), (-h * .72, r), (h * .72, r), (h * .8, r * .97), (h, r * .8), (h, 0)], mat, seg=40, b=.1)]
    if style == "thompson":
        for s_ in (-1, 1):
            p.append(turn([(s_ * h * .98, r * .3), (s_ * (h + .22), r * .28), (s_ * (h + .22), 0)][::s_] if s_ > 0 else [(s_ * (h + .22), 0), (s_ * (h + .22), r * .28), (s_ * h * .98, r * .3)], mat, seg=24, b=.04))
            for i in range(10):
                p.append(slab([(r * .36, -.16), (r * .76, -.22), (r * .76, .22), (r * .36, .16)], -.1, .1, mat, b=.05).rot("x", 90).rot("z", 90).rot("x", i * 36).move(s_ * (h + .02), 0, 0))
    else:
        for s_ in (-1, 1):
            p.append(turn([(0, r * .62), (.16, r * .6), (.16, r * .54), (0, r * .52)] if s_ > 0 else [(-.16, r * .6), (0, r * .62)], mat, seg=36, b=.03).move(s_ * h, 0, 0))
            p.append(turn([(0, r * .3), (.22, r * .28), (.22, 0)] if s_ > 0 else [(-.22, 0), (-.22, r * .28), (0, r * .3)], mat, seg=24, b=.04).move(s_ * h, 0, 0))
    q = join(p).rot("z", 90)
    return q.move(x, y, z)


def muzzle(x, kind, r=1.1, mat=PARK):
    """muzzle device whose rear end is at x: birdcage, slots (FAL, M14 flash hider), cone (Bren), comp (Cutts), plain (nut), booster (MG42), brake"""
    dark = "castiron #0f0e0d"
    if kind == "birdcage":
        p = [turn([(0, .8), (0, r), (4.4, r), (4.6, r * .92), (4.6, .55), (4.2, .5), (0, .5)], mat, seg=24)]
        return join(p + [slab([(1.7, -.16), (4.0, -.16), (4.0, .16), (1.7, .16)], r - .1, r + .015, dark, b=0, r=.14).rot("x", 60 * i) for i in range(6)]).move(x, 0, 0)
    if kind == "slots":
        p = [turn([(0, .7), (0, r), (1.2, r), (1.3, r * .88), (8.6, r * .9), (8.8, r * .8), (8.8, .5), (0, .5)], mat, seg=24)]
        return join(p + [slab([(2.2, -.14), (8.0, -.14), (8.0, .14), (2.2, .14)], r * .8, r * .9 + .02, dark, b=0, r=.12).rot("x", 72 * i + 36) for i in range(5)]).move(x, 0, 0)
    if kind == "cone":
        return turn([(0, .8), (0, r), (1.6, r), (1.8, r * .95), (6.8, r * 2.0), (7.0, r * 2.0), (7.0, r * 1.8), (2.2, .7)], mat, seg=28).move(x, 0, 0)
    if kind == "comp":
        p = [turn([(0, .9), (0, r), (5.4, r), (5.6, r * .9), (5.6, .6), (0, .6)], mat, seg=24)]
        return join(p + [slab([(1.6 + i * .85, -1), (2.0 + i * .85, -1), (2.0 + i * .85, 1), (1.6 + i * .85, 1)], r - .35, r + .02, dark, b=0).rot("x", 90) for i in range(4)]).move(x, 0, 0)
    if kind == "booster":
        return turn([(0, 1.2), (0, r), (.8, r), (1.0, r * .86), (3.2, r * .8), (3.6, r * .98), (4.6, r * 1.15), (4.8, r * 1.1), (4.8, .6), (0, .6)], mat, seg=28).move(x, 0, 0)
    if kind == "brake":
        p = [turn([(0, .7), (0, r), (5.0, r), (5.0, .5), (0, .5)], mat, seg=24)]
        return join(p + [slab([(.8 + i * 1.0, -.7), (1.3 + i * 1.0, -.7), (1.3 + i * 1.0, .7), (.8 + i * 1.0, .7)], s_ * (r - .1), s_ * (r + .02), dark, b=0) for i in range(4) for s_ in (-1, 1)]).move(x, 0, 0)
    return turn([(0, .7), (0, r), (1.6, r), (1.6, .5)], mat, seg=6).move(x, 0, 0)


def bipod(x, z, l=26.0, spread=22.0, fold=0.0, mat=PARK, foot=2.2):
    """two legs hinged at (x, z); fold 0 standing .. 90 folded back along the gun (-90 forward)"""
    p = [bar(-1.4, 1.4, .8, mat, seg=16).move(0, 0, 0)]
    for s_ in (-1, 1):
        q = [bar(0, l * .55, .62, mat, seg=12), bar(l * .5, l - .4, .45, mat, seg=12), slab([(l - .5, -foot * .7), (l, -foot * .7), (l + .15, 0, S), (l, foot * .7), (l - .5, foot * .7)], -.8, .8, mat, b=.1)]
        p.append(join(q).rot("y", 90).rot("x", s_ * spread).move(0, s_ * .7, -.4))
    return join(p).rot("y", fold).move(x, 0, z)


def wire_stock(P, r=.55, mat=PARK, plate=None, y=0.0, both=0.0):
    """metal skeleton butt from tubes: P = list of point lists (x, z); both: draws it twice at +-both; plate: (x, z0, z1, half) butt plate"""
    out = []
    for q in P:
        for s_ in ((-1, 1) if both else (1,)):
            out.append(pipe([(a, y + s_ * both, b) for a, b in q], r, mat, 10))
    if plate:
        x, z0, z1, h = plate
        out.append(slab([(x - .5, z0, .5), (x, z0, .2), (x, z1, .2), (x - .5, z1, .5), (x - .75, (z0 + z1) / 2, S)], -h, h, mat, b=.2, soft=True))
    return join(out)


def slits(x0, x1, z0, z1, n, y, mat="castiron #14120f", h=.55, lean=0.0):
    """row of dark upright cooling slots on both sides of a hand guard"""
    out = []
    for x in np.linspace(x0, x1, n):
        for s_ in (-1, 1):
            out.append(slab([(x - h / 2, z0), (x + h / 2, z0), (x + h / 2 + lean, z1), (x - h / 2 + lean, z1)], *sorted((s_ * (y - .12), s_ * (y + .02))), mat, b=0, r=h * .42))
    return join(out)


def vents(st, places, mat="castiron #14120f", sides=(False, True), h=.03):
    """dark cooling slots on the sides of a hand guard (a Stock): places [(x, z, length, height), ...]"""
    out = []
    for x, z, l, t in places:
        for s_ in sides:
            out.append(inlay(st, R(x - l / 2, x + l / 2, z - t / 2, z + t / 2, min(l, t) * .48), h, s_, mat, b=0, fill=.6, deep=.1))
    return join(out)


def cock_handle(x, z, y0=1.5, l=2.0, r=.45, mat=PARK, side_=-1, hook=False):
    """bolt or cocking handle sticking out at one side"""
    p = [post((x, side_ * y0, z), (0, side_, 0), r * .75, l, mat, 12), post((x, side_ * (y0 + l - .2), z), (0, side_, 0), r * 1.25, r * 1.6, mat, 16)]
    if hook:
        p = [pipe([(x, side_ * y0, z), (x + .1, side_ * (y0 + l * .6), z + .1), (x - .3, side_ * (y0 + l), z + .5)], r, mat, 10)]
    return join(p)


# ---- pieces of the lever guns, falling blocks and shotguns
def win_frame(mat, top=1.6, low=-4.7, half=1.6):
    """frame of the Henry and Winchester 1866-1873"""
    return [dict(pts=[(.4, top), (-11.4, top), (-12.3, 1.1, .3), (-12.7, -1.0, S), (-14.4, -1.75, S), (-17.0, -2.05), (-17.0, -6.0), (-12.0, -5.7), (-9.4, -5.3), (-8.6, low), (.4, low)], y=half, mat=mat, b=.14),
            dict(pts=[(-1.4, 1.0, .3), (-9.8, 1.0, .3), (-10.8, -.8, S), (-9.6, -3.3, S), (-7.4, -4.0, .4), (-1.4, -4.0, .4)], y=(half - .05, half + .07), side=1, mat=mat, b=.05), dict(pts=[(-1.4, 1.0, .3), (-9.8, 1.0, .3), (-10.8, -.8, S), (-9.6, -3.3, S), (-7.4, -4.0, .4), (-1.4, -4.0, .4)], y=(half - .05, half + .07), side=-1, mat=mat, b=.05),
            dict(pts=[(-1.4, top - .1), (-9.0, top - .1), (-8.6, top + .32, .2), (-1.8, top + .32, .2)], y=.72, mat=BLUED, b=.1)]


def win_lever(w, T, z0=-5.2, mat=BLUED, ring_=True):
    """trigger guard and finger loop in one piece"""
    p = [strap([(T + 7.0, z0 + .35), (T + 4.0, z0 - .35), (T + 2.9, z0 - 2.4), (T + .8, z0 - 3.3), (T - 1.4, z0 - 2.9), (T - 2.4, z0 - 1.5)], [.9, 1.1, 1.0, 1.1, 1.1, 1.2], .42, mat, 34)]
    if ring_:
        p.append(loop([(T - 2.3, z0 - 1.3), (T - 3.3, z0 - 3.9), (T - 6.6, z0 - 5.3), (T - 10.4, z0 - 5.0), (T - 12.4, z0 - 3.8), (T - 11.0, z0 - 2.7), (T - 6.4, z0 - 1.7)], 1.15, .34, mat))
    return join(p)


def side_hammer(c, out, s=.75, mat=BLUED, cocked=0):
    """hammer at the lock side, for breech-loaders"""
    p = right([(x * s + c[0], z * s + c[1]) + tuple(r) for x, z, *r in HAMMER], out, out + .7, mat, b=.16, soft=True, g=.1, step=.3)
    return join([p, screw((c[0], -out - .7, c[1]), (0, -1, 0), .45, .14, 40, mat)]).rot("y", -cocked, (c[0], 0, c[1]))


def screws(pts, y, mat="steel", r=.42):
    """screw heads on both sides of a frame, y from the middle"""
    return join([screw((x, s_ * y, z), (0, s_, 0), r, .1, 25 + 40 * i, mat) for i, (x, z) in enumerate(pts) for s_ in (-1, 1)])


def snider_block(w, mat="steel wear=.35"):
    """side-hinged breech block of the Snider conversion"""
    r = w.barrel.r(2)
    t = np.linspace(-.1, np.pi + .1, 13)
    f = lambda x, q: np.c_[np.full(13, x), np.cos(t) * q, np.sin(t) * q]
    return join([grid(np.array([f(.6, r), f(.6, r + .12), f(6.6, r + .12), f(6.6, r)]), mat=mat, flip=True), grid(np.array([f(1.1, r + .1), f(1.1, r + .3), f(1.3, r + .36), f(5.8, r + .36), f(6.0, r + .3), f(6.0, r + .1)])[:, 2:11], mat=mat, flip=True),
                 bar(.9, 6.3, .42, mat, -r - .25, .35, 14), slab([(4.6, 0), (5.6, 0), (5.6, 1.3, .3), (4.6, 1.3, .3)], -.15, .15, mat, b=.06).rot("x", -70).move(0, r * .55, r * .7), post((1.7, -.35, r + .3), (0, -.2, 1), .3, .35, mat, 12)])


def trapdoor(w, mat="blued #2d333b wear=.4"):
    """breech block hinged at the front, with its thumb lever (Springfield 1873)"""
    r = w.barrel.r(2)
    return join([slab([(.2, .2), (7.2, .2), (7.2, r + .05), (6.2, r + .35, .3), (1.4, r + .35, .4), (.2, r - .1, .3)], -1.05, 1.05, mat, b=.25, soft=True), bar(-1.35, 1.35, .42, mat, seg=14).rot("z", 90).move(7.2, 0, r - .1),
                 right([(-.4, .3, S), (.4, 1.2, S), (1.4, 1.45, .2), (1.3, .8, .1), (.7, .4, S), (.4, -.5, S), (-.4, -.5, S)], r - .1, r + .35, mat, b=.1), slab([(8.0, -.2), (10.5, -.2), (10.0, r + .15, .3), (8.0, r + .25, .2)], -.9, .9, mat, b=.15)])


def aperture(w, x, z, ears=False, mat="gunmetal wear=.3"):
    """peep sight on the bridge; ears: high guards at both sides"""
    p = [slab([(x - 1.0, z - .5), (x + 1.0, z - .5), (x + 1.0, z + .25), (x - 1.0, z + .25)], -.9, .9, mat, b=.08), slab([(-.6, 0), (.6, 0), (.6, 1.5, .5), (-.6, 1.5, .5)], -.1, .1, mat, b=.04, holes=[[(math.cos(t) * .22, .9 + math.sin(t) * .22, S) for t in np.linspace(0, 2 * np.pi, 9)[:-1]]]).rot("z", 90).move(x, 0, z + .1)]
    if ears:
        p += [slab([(x - 1.6, z - 1.2), (x + 1.8, z - 1.2), (x + .9, z + 1.7, .5), (x - .8, z + 1.7, .5)], s_ * 1.15, s_ * 1.45, mat, b=.08) for s_ in (-1, 1)]
    return join(p)


def k98_slot(w):
    """sling bracket at the left of the band and slot with disc through the butt"""
    y, _ = w.butt.side(-46, -11.0)
    q = [slab([(-47.6, -10.7, .4), (-44.6, -10.0, .4), (-44.8, -11.3, .4), (-47.8, -12.0, .4)], -2.6, 2.6, "castiron #1a1512", b=.02)]
    return join([post((-34.5, s_ * 2.0, -9.2), (0, s_, 0), .8, .16, "steel wear=.3", 18) for s_ in (-1, 1)] + q)


def slots(w, xs):
    """oval sling slots through the wood with dog collars (Mosin 91/30)"""
    out = []
    for x in xs:
        st = w.butt if x < 0 else w.stock
        z = st.low(x) + (1.35 if x > 0 else 3.4)
        for l in (False, True):
            y, _ = st.side(x, z, l)
            s_ = 1 if l else -1
            o = lambda k: [(x + math.cos(t) * 1.6 * k, z + math.sin(t) * .55 * k ** 1.6, S) for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
            out += [slab(o(1.15), y[0] - .3 * s_, y[0] + .07 * s_, "steel wear=.3", b=.04), slab(o(.8), y[0] - .1 * s_, y[0] + .09 * s_, "castiron #120f0d", b=.01)]
    return join(out)


def side_spike(w, mat="steel wear=.3"):
    """folded spike bayonet of the M44 at the right side"""
    L = w.marks["muzzle"][0] if "muzzle" in w.marks else w.o["barrel"]
    z, y = -.6, -w.girth(w.end - 3)[:, 0].max() - .75
    return join([turn([(L - 5.0, 0), (L - 5.0, 1.15), (L - 3.4, 1.15), (L - 3.4, 0)], mat, seg=20), slab([(L - 5.0, z - .7), (L - 3.0, z - .7, .3), (L - 3.0, z + .7, .3), (L - 5.0, z + .7)], y - .45, -.8, mat, b=.12), cross_blade(38, .5, mat).rot("z", 180).move(L - 4.2, y, z), post((L - 3.9, y - .45, z), (0, -1, 0), .4, .2, mat)])


def krag_box(w, mat=BLUED):
    """side magazine of the Krag"""
    return join([right([(-11.0, -.9, .3), (-1.6, -.9, .3), (-1.6, -4.6, .6), (-10.2, -4.6, .8)], 1.2, 3.1, mat, b=.35, soft=True), post((-2.6, -3.05, -2.8), (0, -1, 0), .55, .25, mat, 16)])


# ---------------------------------------------------------------- the models
BASE = dict(                                                    # options shared by a family; a model starts with like="..." and changes what differs
    longarm=dict(build=longarm, barrel=100),
    british=dict(like="longarm", barrel=107, cal=1.9, breech=1.75, muzzle=1.1, butt="english", pipes=[32, 53, 74, 92], long_pipe=6, bare=11, cap=True, side_plate="flat", guard=dict(finial="acorn"), swivels=(62, -2.2), fore_sight="stud", bay="socket"),
    banded=dict(like="longarm", barrel=113.5, cal=1.75, breech=1.7, muzzle=1.08, butt="french", wood="walnut #6b4a2c gloss=.1", furn=IRON, lock_opts=dict(plate="french", cock="ring", pan=BRASS), side_plate="french", tail=24, bare=6.0,
                bands=[(27, 2.0), (66, 2.0, dict(swivel=True, spring=True)), (-9, 7.5, dict(double=2.0))], swivels=(66, -2.2), bay="french"),
    rifled=dict(like="longarm", barrel=99, cal=1.47, breech=1.6, muzzle=1.02, lock="percussion", butt="straight", furn=BRASS, bands=[(32, 1.5, dict(screw=True, mat=IRON)), (58, 1.5, dict(screw=True, mat=IRON)), (-17, 1.5, dict(screw=True, mat=IRON, swivel=True))], cap=True, bare=9.0, tail=26,
                form="round", rod_tip="slot", side_plate="cups", rear_sight="ladder", rear_x=12, fore_sight="barley", swivels=(82, -11.5), bay="enfield", lock_size=.92),
    sporting=dict(like="longarm", barrel=107, cal=1.2, breech=1.35, muzzle=1.1, form="oct", butt="kentucky", wide=2.2, low=-4.0, lock_size=.8, lock_len=.9, wood="walnut #7a4a22 gloss=.25 wear=.25", tail=30, bare=.4, rod="oak #8a6238", rod_r=.42, rod_tip="horn", side=.26, swivels=None, rear_sight="notch", rear_x=20),
    bolt=dict(build=boltgun, barrel=74, trig=-18, rod=3.5, bay="seitengewehr"),
    single=dict(like="bolt", barrel=82, trig=-15.5, form="taper", breech=1.65, muzzle=.92, cal=1.1, action="single", butt="straight", drop=-.4, metal="steel wear=.3", bmat="steel wear=.3 rough=.36", handle=dict(l=7.4, knob=1.1), handguard=[], rear_sight="ladder", rear_x=6, low=-4.9,
                guard=dict(floor=None, x0=-3), bands=[(30, 1.6, dict(spring=True)), (56, 1.6, dict(spring=True, swivel=True))], nose="french", bare=7, rod=4.5, bay="gras"),
    frame=dict(build=framegun),
    winchester=dict(like="frame", barrel=61, trig=-14.6, form="oct", breech=1.14, muzzle=1.0, cal=1.1, butt="lever", joint=(-16.7, -2.0, -6.05, 1.62, 3.0), upper_tang=(-24, -14.8), frame=win_frame("blued #4b4a4d wear=.4"), tubes=[(.2, 59.6, .95, -2.35)], fore=[(.35, .15, .35, -4.0, 1.9, 5, 2.6), (12, .1, 12, -3.8, 1.85, 5, 2.5), (22.5, .05, 22.5, -3.55, 1.74, 5, 2.5)],
                    fore_cap=2.4, trig_z=-5.0, trigger=dict(l=2.0), rear_sight="leaf", rear_x=13, fore_sight="blade", bands=[(58.4, .9)], hold=16.0, butt_plate=dict(tang=7.0, tang_w=2.2, t=.25),
                    parts=[lambda w: win_lever(w, -14.6), lambda w: hammer_spur(-13.4, -1.6, BLUED, .86, .4, 24), lambda w: right([(-2.2, -2.0, S), (-3.8, -1.75, S), (-5.6, -2.1, S), (-6.0, -2.7, S), (-5.4, -3.2, S), (-3.6, -3.35, S), (-2.2, -2.9, S)], 1.6, 1.75, BLUED, b=.04), lambda w: screws([(-5.6, .2), (-9.4, -4.7), (-15.6, -4.0)], 1.66, "steel", .34)]),
    eastern=dict(like="longarm", barrel=115, cal=1.5, breech=1.7, muzzle=1.1, form="flared", lock="slot", butt="toradar", wide=1.95, low=-4.3, panels=False, butt_plate=False, guard=False, tang=False, fore_sight="barley", rear_sight="notch", rear_x=2.2, bare=8, tail=34, swivels=None, rod=IRON, rod_r=.33),
)
MODELS = {
    # flintlocks
    "brown bess": dict(like="british", note="British Long Land musket 1740", barrel=117, pipes=[32, 55, 79, 102], swivels=(67, -2.2)),
    "short land": dict(like="british", note="British musket 1769"),
    "india pattern": dict(like="british", note="British musket 1793-1840", barrel=99, pipes=[32, 58, 84], lock_opts=dict(cock="ring"), side_plate="s", swivels=(58, -2.2)),
    "charleville": dict(like="banded", note="French musket 1777"),
    "charleville 1763": dict(like="banded", note="French musket 1763, also the first American one", lock_opts=dict(plate="french", cock="swan"), butt="french"),
    "potsdam": dict(like="british", note="Prussian musket 1740-1786", barrel=105, breech=1.8, muzzle=1.15, butt="prussian", pipes=[32, 52, 72, 91], long_pipe=8, lock_opts=dict(plate="round", bevel=.3), guard=dict(finial="point"), bare=9, swivels=(60, -2.2)),
    "russian 1808": dict(like="banded", note="Russian musket 1808", barrel=114, furn=BRASS, wood="walnut #5a3318 gloss=.1"),
    "light dragoon carbine": dict(like="british", note="British cavalry carbine", barrel=71, cal=1.7, breech=1.6, pipes=[30, 50], long_pipe=3.4, bare=9, swivels=(40, -2.2), lock_size=.9),
    "baker": dict(like="sporting", note="British rifle 1800, 95th Rifles", barrel=76, cal=1.6, breech=1.55, muzzle=1.25, form="round", bmat="blued #3e2f26 wear=.25 rough=.42", butt="rifle", wide=2.5, low=-4.5, lock_size=.88, wood="walnut gloss=.12 wear=.3", rod=IRON, rod_r=.4, rod_tip="button", bare=1.6, side=.34, tail=27,
                  cap=True, furn=BRASS, side_plate="flat", pipes=[29, 52], keys=[24, 44, 62], cheek=True, patch=dict(kind="round"), scroll=True, swivels=(38, -30), lock_opts=dict(plate="military", cock="ring"), bay="baker", bay_bar=True),
    "jaeger": dict(like="sporting", note="German hunting rifle, light infantry", barrel=73, cal=1.5, breech=1.55, muzzle=1.4, butt="rifle", wide=2.5, low=-4.5, lock_size=.9, wood="walnut #6a4526 gloss=.2", furn=BRASS, side_plate="flat", pipes=[29, 50], cap=True, bare=1.2, cheek=dict(h=.9), patch=dict(kind="wood"), scroll=True, thick=1.08, swivels=(42, -28)),
    "kentucky": dict(like="sporting", note="American long rifle 1770-1820", barrel=109, furn=BRASS, side_plate="flat", pipes=[31, 58, 86], cap=dict(l=3.5), patch=dict(kind="kentucky"), scroll=True, cheek=dict(h=.45, x0=-35, x1=-22), wood="curly #8a4a1e", stars=True, triggers=2),
    "hawken": dict(like="sporting", note="American plains rifle 1830-1860", barrel=88, cal=1.35, breech=1.5, muzzle=1.35, lock="percussion", butt="hawken", wood="curly #6e3c1a", furn="castiron #3a332d wear=.5", bmat="blued #3a2e28 wear=.35", lock_opts=dict(bolster=IRON), half=34, pipes=[50, 70], keys=[17, 26], key_plate="castiron #3a332d wear=.5", scroll=True, triggers=2, rear_x=26, rod_r=.5, cheek=dict(h=.5, x0=-35, x1=-22)),
    "trade gun": dict(like="longarm", note="Northwest trade gun 1750-1870", barrel=92, cal=1.5, breech=1.5, muzzle=1.0, form="octround", butt="trade", wide=2.3, low=-4.2, lock_size=.88, side_plate="serpent", guard=dict(mat=IRON, deep=3.6, x0=-.6, x1=-11.4, front=4, wide=1.7), furn=BRASS, wood="walnut #5b3a22 wear=.45", rod="oak #7a5a36", rod_r=.4, rod_tip="horn", rod_end=88, pipes=[31, 62], bare=.6, swivels=None, tail=29, rear_sight="notch", rear_x=16),
    "dane gun": dict(like="longarm", note="Trade musket of West Africa", barrel=122, cal=1.6, breech=1.6, muzzle=1.02, form="cannon", butt="trade", wood="walnut #6b2f1c wear=.5 dirt=.35", bmat="steel #7d7770 wear=.4 rough=.45", furn=BRASS, lock_opts=dict(plate="military"), lock_size=.92, bands=[(40, 1.6), (68, 1.6), (96, 1.6)], bare=9, tail=32, rod=IRON, rod_r=.34, swivels=None, side_plate="cups"),
    "lazarina": dict(like="longarm", note="Trade musket of Angola, Congo and Brazil", barrel=112, cal=1.4, breech=1.5, muzzle=.95, form="octround", butt="trade", wide=2.3, low=-4.2, lock_size=.88, wood="walnut #4a2a18 wear=.4", furn=BRASS, bands=[(36, 2.4), (58, 2.4), (80, 2.4), (100, 3.4)], bare=5, tail=30, rod=IRON, rod_r=.34, swivels=None, side_plate="serpent"),
    "blunderbuss": dict(like="longarm", note="Blunderbuss, brass barrel", barrel=38, cal=3.0, breech=1.9, muzzle=2.55, form="bell", bmat="brass wear=.3", butt="english", pull=33, bare=7, tail=17, rod="oak #6b4a2c", rod_r=.5, rod_tip="horn", rod_end=36, pipes=[19], side_plate="flat", cap=True, swivels=None, fore_sight=None),
    "jezail": dict(like="longarm", note="Afghan long rifle with an English lock", barrel=112, cal=1.5, breech=1.85, muzzle=1.35, form="octround", flats=40, butt="jezail", wide=2.15, low=-4.4, wood="oldwood #4a2d1a", furn="brass wear=.4", metal=IRON, lock_size=.88, side_plate=None, butt_plate=False, guard=dict(deep=2.8, wide=1.4, front=3, rear=4), bands=[(22, 1.8), (36, 1.8), (50, 1.8), (64, 1.8), (78, 1.8), (92, 1.8)],
                   bare=9, tail=30, rod=IRON, rod_r=.33, swivels=(43, -20), fore_sight="barley", rear_sight="notch", rear_x=6, decor="jezail"),
    # miquelets and wheel locks
    "miquelet": dict(like="longarm", note="Spanish escopeta 1720-1800", barrel=94, cal=1.7, breech=1.7, muzzle=1.05, form="octround", lock="miquelet", butt="english", pull=33, tall=.86, furn=BRASS, wood="walnut #6a452a", pipes=[31, 54, 77], cap=True, bare=8, side_plate="cups", swivels=None, panels=False),
    "ottoman tufek": dict(like="longarm", note="Turkish and Balkan rifle", barrel=82, cal=1.5, breech=1.75, muzzle=1.45, form="oct", bmat="damascus #6a625a", lock="miquelet", butt="ottoman", wide=2.3, wood="walnut #4a2a17 gloss=.25", metal=IRON, furn="silver wear=.3", panels=False, butt_plate=False, guard=False, trigger=dict(l=2.2, curve=-.2), side_plate=None, tang=False, bands=[(18, 2.2), (34, 2.2), (50, 2.2), (66, 2.2)], bare=3, tail=26, rod=IRON, rod_r=.33, swivels=None, fore_sight="barley", rear_sight="notch", rear_x=3, decor="ottoman"),
    "caucasian rifle": dict(like="longarm", note="Rifle of Circassia, Georgia and the Cossacks", barrel=92, cal=1.4, breech=1.5, muzzle=1.2, form="oct", bmat="damascus #5d574f", lock="miquelet", lock_size=.82, butt="caucasian", wide=2.0, low=-4.0, wood="leather #2a1a12", metal=IRON, furn="silver wear=.3", panels=False, butt_plate=False, guard=False, trigger=dict(l=1.5, curve=0), side_plate=None, tang=False, bands=[(18, 3.0), (34, 2.2), (50, 2.2), (66, 2.2), (82, 2.2)], bare=3, tail=26, rod="oak #8a6238", rod_r=.33, swivels=(26, -16), fore_sight="barley", rear_sight="notch", rear_x=3, decor="caucasian"),
    "moroccan musket": dict(like="longarm", note="Moukahla of the Maghreb and the Sahara", barrel=122, cal=1.6, breech=1.75, muzzle=1.12, form="flared", lock="flint", lock_size=.86, butt="moroccan", wide=2.15, low=-4.3, wood="walnut #54301b gloss=.15", furn="silver wear=.3", metal=IRON, panels=False, butt_plate=False, guard=False, side_plate=None, trigger=dict(l=2.0, curve=0), bands=[(16, 2.4), (30, 2.4), (44, 2.4), (58, 2.4), (72, 2.4), (86, 2.4), (100, 2.4), (112, 3.4)], bare=6, tail=30, rod=IRON, rod_r=.33, swivels=(37, -20), decor="moroccan"),
    "wheel lock carbine": dict(like="longarm", note="Cuirassier and Reiter carbine 1580-1660", barrel=68, cal=1.6, breech=1.65, muzzle=1.15, form="octround", lock="wheel", butt="petronel", wide=2.6, low=-5.2, wood="walnut #5a3820", metal=BRIGHT, furn=IRON, panels=False, bare=1.2, tail=22, rod="oak #6b4a2c", rod_r=.42, rod_tip="horn", pipes=[24, 44], swivels=None, side_plate="cups", decor="wheel"),
    # matchlocks
    "matchlock musket": dict(like="longarm", note="English, Dutch and Swedish musket 1600-1690", barrel=117, cal=1.95, breech=1.95, muzzle=1.25, form="octround", flats=32, lock="match", butt="fishtail", wide=2.62, low=-5.0, wood="walnut #6a4527 gloss=.05 wear=.4", furn=IRON, panels=False, butt_plate=False, guard=dict(deep=2.7, finial="point"), side_plate=None, bare=4, tail=32, rod="oak #7a5733", rod_r=.45, rod_tip="horn", pipes=[34, 62, 90], swivels=None, rear_sight="notch", rear_x=3),
    "arquebus": dict(like="longarm", note="Arquebus and caliver 1520-1600", barrel=88, cal=1.75, breech=1.8, muzzle=1.25, form="octround", flats=28, lock="match", lock_opts=dict(lever=True), butt="petronel", pull=28, wide=2.6, low=-5.0, wood="oak #6e4c2b wear=.4", furn=IRON, panels=False, guard=False, trigger=False, side_plate=None, bare=3, tail=26, rod="oak #7a5733", rod_r=.45, rod_tip="horn", swivels=None, rear_sight="notch", rear_x=3),
    "tanegashima": dict(like="longarm", note="Japanese teppo 1550-1860", barrel=101, cal=1.5, breech=1.85, muzzle=1.35, form="tulip", bmat="castiron #2c2a29 wear=.45 rough=.45", lock="snapmatch", butt="teppo", wide=2.0, low=-4.5, wood="walnut #6b3b1d gloss=.3 wear=.3", furn=BRASS, metal=BRASS, panels=False, butt_plate=False, guard=False, trigger=dict(l=1.6, curve=-.1, wide=.9), tang=False, side_plate=None, bare=1.0, tail=60, rod="oak #8a6238", rod_r=.36, rod_tip="horn", swivels=None, fore_sight="barley", rear_sight="notch", rear_x=26, decor="teppo", sides=36),
    "toradar": dict(like="eastern", note="Indian matchlock 1550-1850", wood="walnut #6e2f1d gloss=.25 wear=.35", decor="toradar"),
    "persian matchlock": dict(like="eastern", note="Persian gun 1600-1750", barrel=112, breech=1.6, muzzle=1.2, form="oct", bmat="damascus #5d574f", butt="persian", wide=1.9, wood="walnut #2c1a12 gloss=.35", furn="silver wear=.3", bands=[(20, 1.6), (40, 1.6), (60, 1.6), (80, 1.6), (98, 1.6)], bare=5, lock_opts=dict(plates=False), decor="persian"),
    "persian rifle": dict(like="ottoman tufek", note="Persian miquelet gun 1700-1880", barrel=104, butt="persian", wide=2.05, wood="walnut #2c1a12 gloss=.35", lock_size=.88, bands=[(18, 2), (36, 2), (54, 2), (72, 2), (90, 2)], tail=26, decor="persian"),
    "omani matchlock": dict(like="eastern", note="Abu fitila of Arabia and East Africa", barrel=122, breech=1.55, muzzle=1.1, form="octround", flats=36, bmat="damascus #5d574f", butt="omani", wide=1.85, low=-4.2, wood="walnut #3b2115 gloss=.3", furn="silver wear=.3", bands=[(17, 3.0), (32, 1.6), (47, 1.6), (62, 1.6), (77, 1.6), (92, 1.6), (107, 1.6)], bare=5, lock_opts=dict(plates=False), decor="omani"),
    "chinese matchlock": dict(like="eastern", note="Bird gun of Ming and Qing", barrel=108, cal=1.4, breech=1.65, muzzle=1.05, form="cannon", butt="chinese", wide=1.95, low=-4.6, wood="walnut #54301b gloss=.2 wear=.4", furn=BRASS, bands=[(24, 1.4), (50, 1.4), (76, 1.4)], bare=12, lock_opts=dict(plates=False, cord_mat="rope #c2b08a"), rod=IRON),
    "tibetan matchlock": dict(like="eastern", note="Gun with fork rest of Tibet and the steppe", barrel=106, cal=1.4, breech=1.7, muzzle=1.15, form="flared", butt="chinese", pull=20, wide=1.95, wood="oldwood #5a3a22", furn="silver wear=.4", bands=[(24, 2.0), (46, 2.0), (68, 2.0), (90, 2.0)], bare=6, lock_opts=dict(plates=False), rest=66, decor="hide"),
    "istinggar": dict(like="longarm", note="Malay, Javanese and Vietnamese snap matchlock", barrel=104, cal=1.6, breech=1.8, muzzle=1.35, form="flared", bmat="steel #57524c wear=.4", lock="snapmatch", lock_opts=dict(style="malay"), butt="malay", wide=2.05, low=-4.7, wood="walnut #3c2114 gloss=.3 wear=.35", furn=BRASS, metal=BRASS, panels=False, butt_plate=False, guard=False, trigger=dict(l=2.0, curve=-.2), tang=False, side_plate=None, bands=[(24, 1.6), (48, 1.6), (72, 1.6)], bare=5, tail=34, rod="oak #6b4a2c", rod_r=.34, swivels=None, fore_sight="barley", rear_sight="notch", rear_x=14, decor="teppo"),
    # percussion
    "springfield 1861": dict(like="rifled", note="American rifle musket 1855-1865", barrel=101.6, furn=BRIGHT, metal=BRIGHT, bmat="steel wear=.3 rough=.3", bands=[(33, 1.7, dict(spring=True)), (62, 1.7, dict(spring=True, swivel=True)), (-13, 2.2, dict(spring=True))], bare=7, rod_tip="tulip", rear_sight="leaf", rear_x=9, swivels=(62, -2.2), bay="springfield"),
    "enfield 1853": dict(like="rifled", note="British rifle musket, used worldwide", bmat=BLUED),
    "lorenz": dict(like="rifled", note="Austrian rifle 1854", barrel=95, furn=IRON, wood="walnut #7a5230 gloss=.1", bands=[(30, 1.6, dict(spring=True)), (56, 1.6, dict(spring=True, swivel=True)), (-13, 3.6, dict(spring=True, lip=.04))], swivels=(56, -2.2), cheek=dict(h=.5)),
    "minie": dict(like="rifled", note="French rifle 1857-1866", barrel=103, breech=1.7, muzzle=1.1, furn=IRON, bmat="steel wear=.3", wood="walnut #6b4a2c gloss=.1", butt="french", bands=[(30, 1.8, dict(spring=True)), (62, 1.8, dict(spring=True, swivel=True)), (-10, 6, dict(double=1.7))], swivels=(62, -2.2), rear_sight="leaf"),
    "mississippi": dict(like="rifled", note="American rifle 1841", barrel=83.8, breech=1.65, muzzle=1.15, bmat="blued #3e2f26 wear=.25 rough=.42", bands=[(48, 1.8, dict(spring=True, swivel=True)), (-13, 5, dict(double=1.6))], bare=8, swivels=(48, -2.2), rear_sight="notch", rear_x=15, patch=dict(kind="round"), fore_sight="blade"),
    # breech-loaders with a frame
    "snider": dict(like="rifled", note="British Snider-Enfield 1866-1880, also Ottoman and colonial", barrel=93, bmat=BLUED, breech=1.72, breech_block="snider", lock_opts=dict(cap=False), rear_x=13),
    "trapdoor springfield": dict(like="springfield 1861", note="American rifle 1873-1893", barrel=82.6, bmat=BLUED, breech_block="trapdoor", lock_opts=dict(cap=False), bands=[(34, 1.7, dict(spring=True, swivel=True)), (-10, 1.9, dict(spring=True))], swivels=(34, -2.2), cap=True, furn=BLUED, rear_x=12),
    "henry": dict(like="winchester", note="American repeater 1860-1866", frame=win_frame("brass #c0964a wear=.3 tarnish=.18"), tubes=[(.2, 60.4, 1.0, -2.25)], fore=None, fore_cap=None, bands=[(52, 1.0), (59.8, 1.0)], hold=12.0, plate_mat=BRASS),
    "winchester 1866": dict(like="winchester", note="Yellow Boy; Ottoman army, Mexico, American Indians", frame=win_frame("brass #c0964a wear=.3 tarnish=.18"), plate_mat=BRASS, cap_mat=BRASS),
    "winchester 1873": dict(like="winchester", note="American rifle 1873-1919"),
    "winchester carbine": dict(like="winchester", note="Carbine 1873-1894 with saddle ring", barrel=51, form="taper", breech=1.15, muzzle=.85, tubes=[(.2, 49.6, .92, -2.2)], fore_cap=None, bands=[(20.5, 1.2, dict(screw=True)), (48.0, 1.0)], sling_ring=True),
    "spencer carbine": dict(like="frame", note="American repeating carbine 1860-1869; Japan, Brazil", barrel=56, trig=-10.0, form="taper", breech=1.5, muzzle=1.02, cal=1.3, bmat="blued #4a4644 wear=.4", metal="blued #57524c wear=.4", fit=IRON, butt="straight", drop=-.3, joint=(-12.6, -1.75, -6.0, 1.9, 3.0), trig_z=-6.2,
                            frame=[dict(pts=[(1.2, 1.5), (-1.4, 1.75), (-5.6, 1.75), (-8.6, 1.2, S), (-11.4, -.7, S), (-13.0, -1.7), (-13.0, -6.1), (-8.5, -6.5), (-6.6, -7.0, S), (-2.8, -6.6, S), (.4, -4.8, S), (1.2, -3.6)], y=1.95, b=.2)], fore=[(1.2, .2, 1.2, -3.5, 2.05, 6, 2.6), (14, .1, 14, -3.0, 1.9, 6, 2.5), (26.5, .05, 26.5, -2.3, 1.55, 6, 2.4)], bands=[(23, 1.7, dict(screw=True))], rear_sight="ladder", rear_x=10, fore_sight="blade", hold=17,
                            parts=[lambda w: strap([(-1.4, -6.5), (-4.4, -7.4), (-6.2, -8.4), (-7.8, -10.0), (-10.4, -10.2), (-12.2, -8.8), (-13.0, -7.3), (-15.5, -7.6), (-18.6, -8.6)], [1.6, 1.7, 1.5, 1.6, 1.7, 1.6, 1.5, 1.3, .8], .34, IRON, 46), lambda w: right([(-6.2, -.5), (-6.4, -3.9), (-9.5, -4.8, S), (-14.4, -4.5, S), (-16.8, -3.6, S), (-13.6, -2.2, S), (-9.6, -.8, S)], 1.9, 2.12, "blued #57524c wear=.4", b=.08), lambda w: side_hammer((-9.0, -2.4), 2.15, .84), lambda w: saddle_ring(w, -9.0, -1.6, 1.95), lambda w: screws([(-2.6, -4.4), (-11.8, -4.0)], 1.95)]),
    "sharps carbine": dict(like="spencer carbine", note="American falling-block carbine 1859-1880", trig=-10.4, frame=[dict(pts=[(1.4, 1.5), (-.9, 1.7), (-1.0, 2.0), (-4.6, 2.0), (-4.7, 1.5), (-8.4, .5, S), (-11.2, -1.1, S), (-13.0, -1.75), (-13.0, -6.1), (-6.0, -6.2), (-4.0, -5.8, S), (1.4, -4.4)], y=1.85, b=.16), dict(pts=[(-1.2, 1.9), (-4.4, 1.9), (-4.4, 2.25, .2), (-1.2, 2.25, .2)], y=1.25, b=.08)]),
    "martini henry": dict(like="frame", note="British rifle 1871-1891; Ottomans, Zulu war, Afghanistan", barrel=84.3, trig=-8.4, form="taper", breech=1.55, muzzle=.95, cal=1.15, butt="straight", drop=-.4, joint=(-13.4, -1.55, -6.45, 1.78, 3.2), trig_z=-5.6, fit=BLUED,
                          frame=[dict(pts=[(.8, 1.5), (-1.6, 1.75), (-3.4, 1.95, S), (-7.6, 1.35, S), (-11.4, -.5, S), (-13.4, -1.45), (-13.8, -6.5), (-11.0, -6.6), (-2.0, -5.3), (.8, -4.3)], y=1.75, b=.18), dict(pts=[(-1.9, 1.3), (-2.0, 1.86), (-3.4, 2.03), (-7.0, 1.6), (-7.0, 1.0)], y=.62, mat="castiron #1b1917", b=.02)],
                          fore=[(.8, .15, .8, -4.1, 1.95, 6, 2.6), (8, .1, 8, -3.4, 1.85, 6, 2.5), (30, .08, 30, -2.55, 1.6, 6, 2.3), (77, .05, 77, -2.0, 1.35, 6, 2.3)], bands=[(33, 1.6, dict(screw=True, swivel=True)), (60, 1.6, dict(screw=True))], nose="plain", rear_sight="ladder", rear_x=7, fore_sight="barley", rear_swivel=-31, hold=34, bay="enfield",
                          parts=[lambda w: bow_guard(-4.2, -10.8, -5.6, 3.0, 1.5, .3, BLUED, 3.4, .6, -6.5), lambda w: strap([(-10.6, -6.6), (-12.6, -7.6), (-17, -9.0), (-23, -11.0), (-27.6, -12.6)], [1.5, 1.3, 1.0, .95, 1.0], .55, BLUED, 30), lambda w: ball(.72, BLUED, 12).move(-28.0, 0, -12.8), lambda w: right([(-8.0, -1.7, S), (-8.8, -1.2, S), (-10.2, -1.5, .05), (-8.8, -2.2, S)], 1.75, 1.98, "steel wear=.3", b=.05), lambda w: screws([(-11.4, -2.4), (-4.0, -3.6), (-12.2, -5.4)], 1.75, "steel", .5), lambda w: ramrod(w, 60, 83.4, .3, "steel", "button")]),
    "remington rolling block": dict(like="frame", note="American rifle 1867-1890; Egypt, Spain, Argentina, Mexico, Sweden", barrel=89, trig=-7.2, form="taper", breech=1.6, muzzle=.98, cal=1.1, butt="straight", drop=-.4, joint=(-11.6, -1.7, -6.1, 1.62, 3.2), trig_z=-5.2, fit=IRON, metal="blued #5b5650 wear=.4", bmat="steel wear=.3",
                                    frame=[dict(pts=[(.8, 1.55), (-1.0, 1.55), (-1.4, .9), (-3.6, .4, S), (-7.6, -.5, S), (-10.0, -1.4), (-12.0, -1.75), (-12.2, -6.1), (-8.8, -5.8), (.8, -4.5)], y=1.62, b=.14), dict(pts=[(-.4, .0), (-.4, 1.62), (-1.0, 2.2, S), (-2.0, 2.5, S), (-2.8, 3.4, .2), (-3.5, 3.2, .2), (-3.2, 2.0, S), (-3.7, 1.0, S), (-3.8, -.4)], y=.86, b=.1, mat="steel wear=.35"),
                                           dict(pts=[(-3.8, -.4), (-3.95, 1.1, S), (-4.5, 2.1, S), (-5.6, 2.7, S), (-7.4, 3.0, .1), (-7.3, 2.5, .1), (-6.1, 1.9, S), (-5.7, .8, S), (-6.4, -.6)], y=.86, b=.1, mat="steel wear=.35")],
                                    fore=[(.8, .15, .8, -4.2, 1.85, 6, 2.6), (8, .1, 8, -3.4, 1.8, 6, 2.5), (30, .08, 30, -2.6, 1.6, 6, 2.3), (82, .05, 82, -2.0, 1.35, 6, 2.3)], bands=[(28, 1.5, dict(spring=True)), (52, 1.5, dict(swivel=True)), (74, 1.5)], nose="plain", rear_sight="ladder", rear_x=6, fore_sight="barley", rear_swivel=-30, hold=34, bay="yataghan",
                                    parts=[lambda w: bow_guard(-2.6, -9.6, -5.0, 3.0, 1.4, .3, IRON, 2.6, 1.6, -5.8), lambda w: join([post((x, s_ * 1.55, z), (0, s_, 0), .62, .22, "steel wear=.35", 18) for x, z in ((-2.4, -1.6), (-5.9, -2.6)) for s_ in (-1, 1)]), lambda w: ramrod(w, 60, 88.0, .3, "steel", "button")]),
    "hammer shotgun": dict(like="frame", note="Double shotgun 1870-1930", barrel=76, trig=-6.8, form="taper", breech=1.25, muzzle=.98, cal=1.85, double=1.1, butt="service", drop=-.2, joint=(-10.8, -1.55, -5.6, 1.8, 2.8), trig_z=-4.6, metal="blued #6a645c wear=.4", bmat=BLUED,
                           frame=[dict(pts=[(.2, 1.15), (-3.2, 1.3), (-5.2, 1.0, S), (-8.4, -.5, S), (-10.8, -1.45), (-11.2, -5.7), (-5.0, -5.1), (-3.0, -4.5, S), (-.8, -3.2, S), (.2, -2.9)], y=2.0, b=.3, soft=True)], fore=[(.22, -.5, .22, -3.6, 2.2, 5, 2.4), (10, -.5, 10, -3.0, 2.0, 5, 2.4), (22, -.6, 22, -2.0, 1.4, 4, 2.4)], fore_sight=dict(kind="blade", h=.4), hold=16, butt_plate=dict(tang=2),
                           parts=[lambda w: bow_guard(-3.4, -10.4, -4.9, 2.9, 1.4, .26, "blued #6a645c wear=.4", 1.5, 5, -5.6), lambda w: trigger(w, -8.4, 2.2, BLUED, .3, .6, -4.8), lambda w: join([hammer_spur(-4.2, -.9, BLUED, .8, .32, 0).move(0, s_ * 1.72, 0) for s_ in (-1, 1)]), lambda w: join([left([(-1.4, -2.0, S), (-2.4, -.3, S), (-6.6, -.7, S), (-10.6, -2.4, S), (-11.8, -3.4, S), (-9.2, -4.2, S), (-3.8, -3.6, S)], 1.95, 2.1, "engraved #8a847a", b=.05), right([(-1.4, -2.0, S), (-2.4, -.3, S), (-6.6, -.7, S), (-10.6, -2.4, S), (-11.8, -3.4, S), (-9.2, -4.2, S), (-3.8, -3.6, S)], 1.95, 2.1, "engraved #8a847a", b=.05)]), lambda w: slab([(-2.4, 1.2), (-6.4, .9), (-8.2, .4, .3), (-6.6, 1.35), (-2.6, 1.6)], -.5, .5, BLUED, b=.1), lambda w: screws([(-8.8, -2.6), (-3.4, -1.9)], 2.08)]),
    "coach gun": dict(like="hammer shotgun", note="Short double shotgun", barrel=51),
    # bolt actions
    "dreyse": dict(like="single", note="Prussian needle gun 1841-1870", barrel=91, trig=-19, action="needle", breech=1.75, muzzle=1.05, cal=1.5, fit=BRASS, handle=dict(l=6.8, knob=1.2, z=.6), bands=[(32, 1.6, dict(spring=True)), (62, 1.6, dict(spring=True, swivel=True))], cheek=True, bay="socket"),
    "chassepot": dict(like="single", note="French needle rifle 1866", barrel=79.5, trig=-18.5, action="needle", handle=dict(l=7.0, knob=1.15), bay="yataghan"),
    "gras": dict(like="single", note="French rifle 1874; Greece, Ethiopia, Arabia, Latin America"),
    "mauser 1871": dict(like="single", note="German rifle 1871-1888; China, Japan, Korea, Uruguay", barrel=85.5, trig=-16, handle=dict(l=7.0, knob=1.05), bands=[(24, 1.5, dict(spring=True)), (50, 1.5, dict(spring=True, swivel=True)), (-9, 4.6, dict(double=1.5))], nose="plain", bay="seitengewehr"),
    "berdan": dict(like="single", note="Russian rifle 1870-1895", barrel=83, trig=-17, handle=dict(l=6.4, knob=1.05), bands=[(28, 1.5, dict(screw=True)), (56, 1.5, dict(screw=True, swivel=True))], nose="plain", bay="mosin"),
    "gewehr 88": dict(like="bolt", note="German rifle 1888; Hanyang 88 of China, Ottomans, Ethiopia", barrel=74, trig=-18, action="commission", breech=1.62, muzzle=.75, stations=[(0, 1.62), (4, 1.6), (4.5, 1.45), (71, 1.32), (71.1, .78), (74, .75)], butt="service", handle=dict(l=6.4, knob=.95, kind="flat", down=8), handguard=[], rear_sight="ladder", rear_x=6,
                      magazine=[dict(P=[(-2.4, -4.4), (-13.8, -4.8), (-13.6, -7.6, .6), (-5.2, -8.6, .8)], half=1.05)], guard=dict(floor=None, x0=-1), bands=[(33, 1.6, dict(swivel=True, spring=True))], nose="mauser", bare=8),
    "hanyang 88": dict(like="gewehr 88", note="Chinese copy with hand guard", handguard=[(12, 32)], rear_sight="tangent", wood="walnut #6b4424 gloss=.08 wear=.45"),
    "gewehr 98": dict(like="bolt", note="German rifle 1898-1918", cross=[(-1.6, -2.6)], rear_sight="lange", rear_x=5, handguard=[(14.5, 33)], bands=[(34.5, 1.5, dict(swivel=True, spring=True))], bare=8.5),
    "k98k": dict(like="bolt", note="German carbine 1935-1945, also vz.24, Chiang Kai-shek and Israeli rifles", cross=[(-1.6, -2.6), (-13.6, -2.7)], barrel=60, handle=dict(down=72, l=6.0, sweep=.6), rear_x=5, handguard=[(13.5, 47)], bands=[(31, 1.6, dict(spring=True))], bare=7, fore_sight="hood", wood="walnut #6e4626 gloss=.1 wear=.3", rear_swivel=None, rod=3.0, bay="mauser", extra=[lambda w: k98_slot(w)]),
    "mauser 1893": dict(like="bolt", note="Spanish, Boer, Ottoman, Chilean, Brazilian and Serbian Mausers 1893-1908", butt="service", handguard=[(13.5, 33)], bands=[(34.5, 1.5, dict(swivel=True, spring=True))], bare=8.5, bay="mauser"),
    "vz 24": dict(like="k98k", note="Czech short rifle, sold to China, Iran and Latin America", barrel=59, fore_sight="ears", rear_swivel=-41, extra=None, bands=[(29, 1.6, dict(swivel=True))]),
    "smle": dict(like="bolt", note="Short Lee-Enfield No 1, 1903-1945, Commonwealth", barrel=64, trig=-15.7, form="taper", breech=1.55, muzzle=.8, action="lee", butt="lee", fit="gunmetal wear=.35", plate_mat=BRASS, handle=dict(down=76, l=5.6, sweep=.5), two_piece=(-15.2, -19.2), rail=-.35, handguard=[(-.2, 5.6), (13.8, 60.4)], rear_sight="tangent", rear_x=6, bare=3.4, nose="lee", rod=None, fore_sight="blade", fore_x=61.6, sight_h=1.2,
                 socket=dict(pts=[(-15.0, .2), (-15.0, -5.7), (-18.6, -6.9), (-19.7, -7.1, .3), (-18.7, -1.9, .3), (-16.4, -.3)], y0=-1.95, y1=1.95), magazine=[dict(P=[(-2.6, -4.6), (-11.9, -4.6), (-11.9, -9.0, .4), (-3.0, -10.5, .5)], half=1.3, ribs=1)], guard=dict(floor=(-3.0, -2.6)), bands=[(33, 1.8, dict(swivel=True, screw=True))], bay="smle", tang=False, low=-5.3),
    "lee enfield no 4": dict(like="smle", note="British rifle 1941-1957", plate_mat="gunmetal wear=.35", fit="gunmetal wear=.35", bare=8.2, nose="plain", handguard=[(-.2, 31), (33.2, 55)], rear_sight=None, fore_sight="ears", fore_x=62.0, bands=[(32.2, 1.8, dict(swivel=True)), (54.4, 1.4, dict(screw=True))], bay="no4", extra=[lambda w: aperture(w, -12.6, 1.6)]),
    "lee metford": dict(like="smle", note="Long Lee rifle 1888-1907", barrel=76.7, bare=8.5, nose="mauser", handguard=[(-.2, 5.6), (13.8, 30)], fore_x=74.9, sight_h=.7, bands=[(33, 1.8, dict(swivel=True, screw=True))], bay="seitengewehr", rod=2.5),
    "mosin 1891": dict(like="bolt", note="Russian rifle 1891-1930, Finland, China, Spain", barrel=80, trig=-17.5, form="taper", breech=1.6, muzzle=.8, action="mosin", butt="service", handle=dict(l=5.4, knob=.92), handguard=[(12.6, 52)], rear_sight="ladder", rear_x=5, bands=[(33, 1.5, dict(screw=True, swivel=True)), (53, 1.5, dict(screw=True))], bare=7.5, nose="plain", rod=6.0,
                       magazine=[dict(P=[(-3.4, -4.4), (-12.4, -4.9), (-12.4, -5.9), (-9.9, -8.7, .5), (-4.6, -9.3, .5)], half=1.0)], guard=dict(floor=None, x0=-12.0, deep=2.7), bay="mosin", wood="walnut #7a4a26 gloss=.2 wear=.3"),
    "mosin 91/30": dict(like="mosin 1891", note="Soviet rifle 1930-1945; Korea, China, Vietnam", barrel=73, rear_sight="tangent", fore_sight="hood", handguard=[(12.6, 46)], bands=[(29, 1.4, dict(spring=True)), (47, 1.4, dict(spring=True))], rear_swivel=None, wood="birch #8a5226 gloss=.35 wear=.3", extra=[lambda w: slots(w, (35.5, -43.0))]),
    "mosin m44": dict(like="mosin 91/30", note="Soviet carbine with folding spike", barrel=52, handguard=[(12.6, 32)], bands=[(21, 1.4), (33, 1.4)], bare=9, extra=[lambda w: slots(w, (26, -43.0)), lambda w: side_spike(w)]),
    "carcano": dict(like="bolt", note="Italian rifle 1891-1945", barrel=78, trig=-17.5, form="taper", breech=1.55, action="commission", action_opts=dict(hx=-9.4), butt="mauser", thick=.94, handle=dict(l=6.0, knob=.9), handguard=[(13.5, 35)], rear_sight="tangent", rear_x=5, magazine=[dict(P=[(-3.2, -4.4), (-13.8, -4.8), (-13.6, -7.8, .5), (-4.6, -8.8, .8)], half=1.0)], guard=dict(floor=None, x0=-1), bands=[(36, 1.6, dict(swivel=True, spring=True))], nose="lug", groove=(12, 33), bare=8, bay="carcano", wood="walnut #7a5432 gloss=.08"),
    "mannlicher 1895": dict(like="bolt", note="Austro-Hungarian and Bulgarian rifle", barrel=76.5, trig=-17.5, form="taper", breech=1.55, action="mannlicher", butt="service", handle=dict(l=6.2, knob=.95), handguard=[(12.5, 33)], rear_sight="tangent", rear_x=4.5, magazine=[dict(P=[(-1.4, -4.4), (-13.8, -4.8), (-13.6, -8.2, .5), (-4.4, -9.8, .8)], half=1.05)], guard=dict(floor=None, x0=-.5), bands=[(35, 1.6, dict(swivel=True, screw=True))], nose="lug", groove=(12, 32), bare=8, rod=None, wood="walnut #7e5530 gloss=.08"),
    "arisaka 38": dict(like="bolt", note="Japanese rifle 1905-1945; China, Korea, Thailand", barrel=79.7, trig=-16.4, form="step", action="arisaka", butt="mauser", thick=.95, handle=dict(l=6.4, knob=.85, kind="plum"), handguard=[(12.6, 44)], rear_sight="ladder", rear_x=5, bands=[(43, 1.6, dict(swivel=True, spring=True))], nose="lug", groove=(12, 40), bare=8.5, fore_sight="ears", rod=4, bay="arisaka", wood="walnut #8a5a30 gloss=.15 wear=.35"),
    "arisaka 99": dict(like="arisaka 38", note="Japanese short rifle 1939-1945", barrel=65.7, handguard=[(12.6, 55)], bands=[(35, 1.6, dict(swivel=True, spring=True))], groove=(12, 33)),
    "springfield 1903": dict(like="bolt", note="American rifle 1903-1945; Philippines, Haiti", barrel=61, trig=-15.7, form="step", action="springfield", butt="service", handle=dict(down=66, l=6.0, sweep=1.1), handguard=[(-.2, 3.0), (13.0, 51)], rear_sight="ladder", rear_x=4.5, bands=[(31, 1.6, dict(swivel=True, spring=True))], groove=(6, 29), nose="lug", bare=7, rod=None, fit="park #4a4d49 wear=.3", metal="park #3f423f wear=.3", bay="m1905"),
    "enfield 1917": dict(like="springfield 1903", note="American Enfield and British P14", barrel=66, trig=-17, action="mauser", butt="mauser", handle=dict(down=74, l=6.4, sweep=1.6), handguard=[(-.2, 34), (36, 56)], rear_sight=None, bands=[(35, 1.6, dict(swivel=True))], groove=None, extra=[lambda w: aperture(w, -13.0, 1.7, True)], fore_sight="ears"),
    "krag": dict(like="springfield 1903", note="American rifle 1892-1903, also Denmark and Norway", barrel=76.2, trig=-16, form="taper", action="commission", action_opts=dict(safety="wing"), handle=dict(down=68, l=6.2, sweep=.3), metal=BLUED, fit=BLUED, handguard=[(-.2, 3.0), (13, 38)], bands=[(36, 1.6, dict(swivel=True, spring=True))], bare=8, magazine=[], guard=dict(floor=None, x0=-4), extra=[lambda w: krag_box(w)]),
    "lebel": dict(like="bolt", note="French rifle 1886-1940", barrel=80, trig=-16.6, form="taper", breech=1.6, muzzle=.85, action="lebel", butt="service", metal="steel wear=.35", bright="steel wear=.3", fit="steel wear=.35", handle=dict(l=7.0, knob=1.05), two_piece=(-.4, -18.4), rail=-.3, fore_deep=1.95, side=.66, low=-5.3, fore_low=-5.3, handguard=[], rear_sight="ladder", rear_x=5, tang=False,
                  socket=dict(pts=[(.2, -.3), (-13.8, -.6), (-18.0, -1.6), (-19.2, -2.6, .3), (-19.0, -6.9, .3), (-16.0, -6.6), (-11, -6.0), (.2, -5.5)], y0=-2.0, y1=2.0), guard=dict(floor=None, x0=-9), bands=[(37, 1.6, dict(swivel=True, spring=True)), (-13, 1.6, dict(spring=True))], nose="french", bare=6, rod=None, bay="lebel"),
    "berthier": dict(like="bolt", note="French rifle 1907/15", barrel=80, trig=-17, form="taper", breech=1.6, muzzle=.85, action="lebel", butt="service", metal="steel wear=.35", handle=dict(l=6.8, knob=1.0), handguard=[(13, 34)], rear_sight="ladder", rear_x=5, magazine=[dict(P=[(-2.4, -4.4), (-12.6, -4.8), (-12.4, -7.4, .6), (-4.6, -8.0, .8)], half=1.05)], guard=dict(floor=None, x0=-1), bands=[(37, 1.6, dict(swivel=True, spring=True))], nose="french", bare=6.5, rod=None, bay="lebel"),
    "percussion musket": dict(like="british", note="Smooth musket with percussion lock 1839-1860", barrel=99, lock="percussion", lock_opts={}, pipes=[32, 58, 84], swivels=(58, -2.2)),
}
SAME = {"musket": "brown bess", "land pattern": "brown bess", "tower musket": "india pattern", "third model": "india pattern", "springfield 1795": "charleville 1763", "an ix": "charleville", "prussian musket": "potsdam", "long rifle": "kentucky", "pennsylvania rifle": "kentucky", "plains rifle": "hawken", "northwest gun": "trade gun",
        "teppo": "tanegashima", "bandukh": "toradar", "abu fitila": "omani matchlock", "bird gun": "chinese matchlock", "escopeta": "miquelet", "moukahla": "moroccan musket", "caliver": "arquebus"}


def options(name):
    """all options of a model, its families included"""
    key = SAME.get(name.lower(), name.lower())
    d = MODELS.get(key) or BASE.get(key)
    if d is None:
        raise KeyError("no gun '%s'; known: %s" % (name, ", ".join(MODELS)))
    return {**(options(d["like"]) if "like" in d else {}), **d, "name": key}


def make(name, sling=None, bayonet=None, **over):
    """the finished gun in units, trigger hand at the origin, muzzle to +X. sling: True, a leather or cloth text, or a dict for sling(); bayonet: True, a name of BAYONET.
    Every option of the model can be given anew. A Gun remembers gun.marks (grip, left, muzzle, butt, trigger, swivel1, swivel2)"""
    o = {**options(name), **over}
    w = Work(o)
    o["build"](w)
    if o["build"] is not boltgun:
        for q in w.get("extra") or []:
            w.add(q(w))
    if bayonet:
        fit_bayonet(w, w.get("bay", "socket") if bayonet is True else bayonet)
    if sling:
        fit_sling(w, sling)
    if o.get("one_hand"):
        w.marks.pop("left", None)
    else:
        fore_zone(w)
    return w.finish()


def fore_zone(w):
    """marks fore0, fore1: where the left hand may hold the gun (middle of its fist)"""
    if w.marks["grip"][2] < -6:                                     # a grip of its own under the receiver
        w.marks["pistol"] = w.marks["grip"]
    h, z = w.marks["left"][0], w.get("zone")
    if w.get("post") and not w.get("horizontal"):                                               # upright fore grip: (x, z of its middle)
        x, q = w.get("post")
        w.marks.update(fore0=np.array([x, 0, q]), fore1=np.array([x, 0, q]), left=np.array([x, 0, q]), post=np.array([x, 0, q]))
        return
    if not z:
        f = w.get("fore")
        z = (h - 14, h + 12) if w.get("build") in (longarm, boltgun) else (min(f[0][0] + 4.5, h), max(f[-1][0] - 4.0, h)) if f else (h - 1, h + 1)
    for k, x in zip(("fore0", "fore1"), z):
        q = w.marks["left"][2] if len(z) > 2 else w.girth(x)[:, 1].min()
        w.marks[k] = np.array([x, 0, z[2] if len(z) > 2 else q + 2.5])


def fit_bayonet(w, kind, **k):
    L = w.marks["muzzle"][0]
    b = globals()["bayonet"](kind, w.barrel.r(L - 1), **k)
    w.add(b.move(L, 0, w.marks["muzzle"][2]))


def fit_sling(w, how):
    m = w.marks
    k = dict(how) if isinstance(how, dict) else dict(mat=how) if isinstance(how, str) else {}
    a = m.get("swivel1", (m["muzzle"][0] * .45, 0, w.girth(m["muzzle"][0] * .45)[:, 1].min()) if w.bodies else m["left"])
    b = m.get("swivel2", (-30.0, 0, w.stock.low(-30.0)) if w.stock else m["butt"])
    w.add(globals()["sling"](w, a, b, **k))


def sheet(names, cols=1, pad=5.0, turn_=0.0, ground=6.0, shift=(0, 0, 0), **k):
    """guns laid out in columns as loose parts for contact sheets, each as high as it needs. names: name or (name, options); pad: gap in cm; turn_: every gun turned round its upright axis"""
    G = [make(q, **k) if isinstance(q, str) else make(q[0], **{**k, **q[1]}) if isinstance(q, tuple) else q for q in names]
    G = [Part.copy(g.rot("z", turn_)) for g in G]
    n = math.ceil(len(G) / cols)
    X = 0.0
    out = []
    for c in range(cols):
        C = G[c * n:(c + 1) * n]
        X -= min(g.v[:, 0].min() for g in C)
        z = ground * CM
        for g in C[::-1]:
            z -= g.v[:, 2].min()
            out.append(g.move(np.array([X, 0, z]) + shift))
            z += g.v[:, 2].max() + pad * CM
        X += max(g.v[:, 0].max() for g in C) + 2 * pad * CM
    return out


# ---------------------------------------------------------------- semi-automatic and automatic arms
BLACK, BAKELITE, REDWOOD = "rubber #1c1d1f rough=.55", "lacquer #3a1a12", "walnut #7a3c1a gloss=.3 wear=.35"
DARK = "castiron #141210"


def modern(name, note, like="frame", **o):
    """registers a gun: the decorated function returns its special parts"""
    def f(fn):
        MODELS[name] = dict(like=like, note=note, parts=[fn], **o)
        return fn
    return f


@modern("ak", "Soviet assault rifle 1949 on, Type 56, AKM; Asia, Africa, Middle East", trig=-14.5, barrel=41.5, stations=[(0, 1.25), (7, 1.15), (7.05, .9), (24, .86), (38.6, .8), (38.65, 1.1), (41.4, 1.1)], cal=.78, wood=REDWOOD, butt="ak", joint=(-24.6, -.75, -4.95, 1.62, 3.4), butt_plate=dict(tang=2.5, tang_w=2.6, t=.22), metal=PARK, fit=PARK,
        frame=[dict(pts=[(1.8, -.25), (-24.6, -.25), (-25.3, -.8), (-25.3, -4.8), (-11.6, -4.8), (-11.4, -4.45), (-1.2, -4.45), (1.8, -3.6)], y=1.56, b=.12), dict(pts=[(.6, -.9), (7.4, -.9), (7.4, 2.7), (6.0, 3.15), (1.4, 3.05), (.6, 2.6)], y=1.22, b=.12), dict(pts=[(24.0, -1.05), (27.6, -1.05), (27.6, 1.0), (25.6, 3.3), (24.0, 3.3)], y=.82, b=.12),
               dict(pts=[(34.0, -1.5), (37.4, -1.2), (37.2, .9, S), (36.4, 3.6), (35.0, 3.6), (34.3, 1.0, S)], y=.55, b=.12)], tubes=[(7.2, 24.4, .95, 2.3), (19.0, 40.4, .27, -1.3, IRON, 10), (24, 27.8, 1.0, 2.3)],
        fore=[(2.1, -.3, 2.1, -3.8, 2.05, 5, 2.6), (7, -.25, 7, -4.1, 2.3, 4, 2.5), (13, -.25, 13, -3.75, 2.2, 4, 2.5), (19.2, -.3, 19.2, -3.05, 1.85, 5, 2.6)], bands=[], trig_z=-4.4, grip=(-19.4, -8.6), hold=11.0, fore_sight=dict(kind="hood", r=3.55, h=.5), fore_x=35.7, rear_sight=dict(kind="tangent", r=2.95), rear_x=.6, bay="ak")
def _ak(w):
    m = PARK
    mag = w.get("mag", "long")
    P = [shell(-24.4, .4, 1.5, -.3, 2.6, m, 3.0, w.get("cover_ribs", ())), Stock([(8.4, 3.6, 8.4, .9, 1.4, 2.4, 3), (13, 3.95, 13, .9, 1.65, 2.4, 3), (19.0, 3.55, 19.0, .9, 1.4, 2.4, 3)], w.wood).part,
         slab(R(19.1, 20.3, -3.2, 3.4, .5), -1.95, 1.95, m, b=.35, soft=True), slab(R(7.3, 8.5, .5, 3.5, .4), -1.35, 1.35, m, b=.25),
         right(R(-11.6, -5.6, .15, 1.55, .3), 1.42, 1.53, DARK, b=0), right(R(-11.2, -6.4, .3, 1.35, .3), 1.45, 1.56, "steel wear=.3", b=.06), cock_handle(-6.6, .9, 1.45, 2.1, .42, "steel wear=.3", hook=True),
         right([(-23.4, -.7, S), (-22.0, .25, S), (-19.4, .1), (-9.4, -.55), (-8.0, -.5, .2), (-8.0, -1.15, .2), (-9.4, -1.2), (-20.4, -.85), (-22.4, -1.3, S)], 1.55, 1.74, m, b=.06), right(R(-8.4, -7.8, -1.1, -.55), 1.7, 2.0, m),
         strap([(-11.4, -4.9), (-11.7, -7.0), (-12.8, -7.75), (-16.0, -7.8), (-17.2, -7.2), (-17.8, -4.9)], 1.7, .22, m, 40), slab([(-10.9, -4.6), (-11.4, -6.6), (-10.6, -6.8, .2), (-10.0, -4.6)], -.6, .6, m), pistol_grip(-18.2, -4.8, 9.6, 17, 4.5, 1.5, w.get("grip_mat", w.wood), "ak")]
    for x, z in ((-23.2, -3.4), (-20.2, -4.0), (.2, -2.4), (.2, -3.6), (-13.4, -2.4), (-16.6, -2.0)):
        for s_ in (-1, 1):
            P.append(post((x, s_ * 1.52, z), (0, s_, 0), .32, .12, m, 12, .05))
    P += [slab(R(-9.0, -3.4, -2.6, -1.5, .4), *sorted((s_ * 1.5, s_ * 1.6)), m, b=.04) for s_ in (-1, 1)]
    if mag:
        P.append(curved_mag(-9.6, -2.5, -4.2, 19.2, 24.0, 1.28, w.get("mag_mat", BLUED), 3))
    if w.get("folder"):                                          # butt that folds under the receiver
        P += [strap([(-22.6, s_ * 1.92, -3.0), (-34, s_ * 1.86, -3.9), (-48.4, s_ * 1.7, -5.0)], .34, 1.5, m, 14) for s_ in (-1, 1)] + [post((-22.6, s_ * 1.5, -3.0), (0, s_, 0), 1.25, .75, m, 20) for s_ in (-1, 1)]
        P += [slab([(-47.4, -3.4, .5), (-49.2, -3.0, .5), (-50.4, -8.6, S), (-50.0, -15.0, .6), (-48.4, -14.8, .5), (-48.9, -8.6, S)], -1.75, 1.75, m, b=.25, soft=True), post((-48.4, -1.9, -5.0), (0, 1, 0), .7, 3.8, m, 16)]
    w.marks.update(swivel1=np.array([25.6, 1.0, -1.0]), swivel2=np.array([-24.6, 1.0, -1.6]) if w.get("folder") else np.array([-41.0, 1.0, -14.2]))
    return P


@modern("stg44", "German assault rifle 1944", trig=-17.0, barrel=42, stations=[(0, 1.1), (17, 1.0), (30, .88), (40.4, .82), (40.45, 1.05), (42, 1.05)], cal=.8, metal="gunmetal #43433f wear=.45", fit="gunmetal #43433f wear=.45", wood="walnut #7a4c28 gloss=.1 wear=.4", butt="inline", up=-.3, joint=(-26.8, 1.6, -3.4, 1.5, 3.4), butt_plate=dict(tang=0), trig_z=-5.0, grip=(-21.6, -9.0), zone=(6, 17), hold=9.0,
        frame=[dict(pts=[(2.2, 4.1), (-24.4, 4.1), (-26.4, 2.6, S), (-27.2, 1.6), (-27.2, -1.9), (2.2, -1.9)], y=1.55, b=.4, soft=True), dict(pts=[(-1.8, -1.6), (-26.6, -1.6), (-26.6, -4.4, S), (-23.4, -5.2), (-15.4, -5.2), (-11.2, -4.4), (-10.6, -4.4), (-10.4, -5.4), (-2.6, -5.4), (-1.8, -4.4)], y=1.42, b=.3, soft=True)],
        tubes=[(17, 34, .88, 2.75), (34, 36.0, 1.05, 2.75)], fore_sight=dict(kind="hood", r=4.4, h=.9), fore_x=37.3, bay=None)
def _stg(w):
    m = "gunmetal #43433f wear=.45"
    P = [Stock([(2.2, 4.0, 2.2, -2.0, 1.75, 3.6, 3.6), (9, 4.0, 9, -2.2, 1.8, 3.6, 3.6), (17.4, 3.8, 17.4, -1.9, 1.7, 3.6, 3.6)], m).part, slits(4.5, 15.0, 1.4, 2.3, 6, 1.78, DARK, .9), slits(4.5, 15.0, -1.2, -.3, 6, 1.78, DARK, .9),
         slab([(36.0, -1.1), (38.6, -1.1), (38.4, 1.4, S), (37.9, 4.4), (36.6, 4.4), (36.0, 3.8)], -.6, .6, m, b=.12), curved_mag(-9.8, -3.4, -5.0, 20.5, 48.0, 1.22, m, 2), pistol_grip(-20.6, -5.0, 9.4, 14, 4.6, 1.55, w.wood, "plain"),
         bow_guard(-11.8, -18.0, -5.0, 3.2, 1.5, .22, m, 1.0, .6), left(R(-14.5, -6.5, .4, 1.6, .5), 1.45, 1.56, DARK, b=0), cock_handle(-7.6, 1.0, 1.5, 2.6, .4, m, 1), right([(-10.6, -.6), (-3.8, -.6), (-3.8, 2.2, .4), (-10.6, 2.2, .4)], 1.5, 1.66, m, b=.08), rearsight(w, -4.6, "tangent", m, r=3.9)]
    for z in (3.0, -.9):
        P += [tube(np.array([(-23.5, s_ * 1.52, z), (-12, s_ * 1.56, z), (.6, s_ * 1.52, z)]), .16, 6, m) for s_ in (-1, 1)]
    P += [post((x, s_ * 1.4, z), (0, s_, 0), .42, .16, m, 14) for x, z in ((-24.6, -3.2), (-14.2, -3.4), (-19.4, -3.0)) for s_ in (-1, 1)] + [bar(40.4, 42.2, 1.08, m, seg=16)]
    w.marks.update(swivel1=np.array([17.0, 1.2, -1.5]), swivel2=np.array([-45.0, 0, -10.0]))
    return P


@modern("fal", "Belgian rifle 1953 on; Britain, Brazil, Argentina, India, Israel, Africa", trig=-14.4, barrel=52.5, form="taper", breech=1.2, muzzle=.86, cal=.8, wood="walnut #6e4326 gloss=.1 wear=.35", butt="fal", joint=(-29.4, -.9, -5.4, 1.66, 3.4), metal=PARK, fit=PARK, trig_z=-4.8, grip=(-19.6, -8.8), hold=17.0, butt_plate=dict(tang=0),
        frame=[dict(pts=[(2.4, 2.4), (-26.6, 2.4), (-28.6, 1.2, S), (-29.6, -.7), (-29.6, -1.9), (2.4, -1.9)], y=1.6, b=.14), dict(pts=[(-11.2, -1.7), (-29.6, -1.7), (-29.6, -5.0), (-21.0, -5.1), (-15.2, -5.1), (-11.2, -4.7)], y=1.5, b=.16), dict(pts=[(-1.9, -1.8), (-11.2, -1.8), (-11.2, -4.3), (-2.1, -4.3)], y=1.7, b=.12), dict(pts=[(30.2, -1.05), (34.6, -1.05), (34.4, 1.2, S), (33.6, 4.9), (32.4, 4.9), (30.2, 3.4)], y=.72, b=.14)],
        tubes=[(4, 30.6, .82, 2.35), (30.4, 36.4, .95, 2.35)], fore=[(2.4, 3.3, 2.4, -3.3, 2.15, 2.9, 2.9), (10, 3.25, 10, -3.15, 2.2, 2.9, 2.9), (20, 3.1, 20, -2.75, 2.05, 2.9, 2.9), (29.6, 2.95, 29.6, -2.35, 1.9, 2.9, 2.9)], fore_sight=dict(kind="ears", r=4.4, h=.5), fore_x=33.0, rear_sight=dict(kind="notch", r=2.6), rear_x=-25.5, bay="knife")
def _fal(w):
    m = PARK
    P = [shell(-26.4, -1.0, 1.42, 2.2, 3.15, m, 3.6), right(R(-10.4, -3.4, .1, 1.9, .3), 1.5, 1.63, DARK, b=0), right(R(-10.0, -4.0, .3, 1.7, .3), 1.55, 1.66, "steel wear=.3", b=.05), vents(w.fore, [(x, .8, 5.4, .9) for x in (7.5, 15, 22.5)]),
         muzzle(51.8, "slots", 1.15, m), curved_mag(-10.5, -2.7, -4.0, 12.6, 70, 1.22, m, 2), pistol_grip(-18.2, -5.0, 9.4, 18, 4.5, 1.5, w.get("grip_mat", w.wood), "flare"), bow_guard(-11.6, -17.4, -5.0, 2.9, 1.3, .24, m, .4, .3),
         cock_handle(-4.6, 1.4, 1.6, 1.4, .42, m, 1), left(R(-24.5, -4.6, 1.0, 1.7, .3), 1.55, 1.66, DARK, b=0), pipe([(-.4, -1.5, 1.6), (-.5, -2.5, 1.9), (-1.8, -2.6, 1.5), (-10.6, -2.6, .2), (-11.6, -2.4, -.1)], .22, m, 7), bar(-10.0, -2.4, .72, w.wood, -2.62, 0, 14).rot("y", 8, (-6, 0, 0)).move(0, 0, .75),
         right([(-16.6, -2.6, S), (-15.4, -2.2, S), (-13.0, -2.7, .2), (-13.0, -3.2, .2), (-15.6, -3.3, S)], 1.48, 1.7, m, b=.06), left([(-16.6, -2.6, S), (-15.4, -2.2, S), (-13.0, -2.7, .2), (-13.0, -3.2, .2), (-15.6, -3.3, S)], 1.48, 1.7, m, b=.06), screws([(-27.6, -3.4), (-22.0, -3.6)], 1.48, m, .4), swivel((32.4, 0, -1.6), 3.4, 1.8, mat=m)]
    w.marks.update(swivel1=np.array([32.4, 0, -3.4]), swivel2=np.array([-41.0, 0, -11.2]))
    return P


@modern("g3", "German rifle 1959 on; Turkey, Iran, Pakistan, Portugal, Africa", trig=-14.4, barrel=45, stations=[(0, 1.1), (36, .95), (36.1, .85), (47.5, .82)], cal=.8, wood="rubber #3c4236 rough=.6", butt="inline", thick=1.05, up=.6, joint=(-31.0, 2.6, -2.2, 1.7, 3.8), metal=PARK, fit=PARK, trig_z=-4.9, grip=(-19.6, -8.8), hold=17.0, butt_plate=dict(tang=0, mat=BLACK, t=.7), plate_mat=BLACK,
        frame=[dict(pts=[(2.2, 3.5), (-30.0, 3.5), (-31.2, 2.8), (-31.2, -1.9), (2.2, -1.9)], y=1.52, b=.4, soft=True), dict(pts=[(-11.0, -1.6), (-27.4, -1.6), (-27.0, -4.0, S), (-22.6, -5.2), (-15.0, -5.2), (-11.0, -4.6)], y=1.5, b=.2, mat="rubber #3c4236 rough=.6"), dict(pts=[(-1.8, -1.7), (-10.8, -1.7), (-10.8, -4.6), (-2.0, -4.6)], y=1.55, b=.12)],
        tubes=[(2, 36.6, 1.05, 2.55)], fore=[(3.0, 1.2, 3.0, -3.0, 1.9, 4, 2.6), (12, 1.2, 12, -3.1, 2.0, 4, 2.6), (32.6, 1.1, 32.6, -2.5, 1.75, 4, 2.6)], bay="knife")
def _g3(w):
    m = PARK
    P = [muzzle(46.5, "birdcage", 1.05, m), curved_mag(-10.2, -2.6, -4.4, 12.0, 0, 1.22, m, 2), pistol_grip(-18.2, -5.1, 9.6, 17, 4.6, 1.5, w.wood, "flare"), bow_guard(-11.6, -17.2, -5.0, 2.9, 1.4, .26, w.get("guard_mat", w.wood), .4, .3), turn([(-1.5, 0), (-1.5, 1.25), (-1.2, 1.35), (1.2, 1.35), (1.5, 1.25), (1.5, 0)], m, seg=20).rot("y", 78).move(-26.2, 0, 4.4), slab(R(-28.0, -24.2, 3.3, 4.0, .3), -1.0, 1.0, m),
         right(R(-10.2, -3.4, .2, 2.0, .4), 1.45, 1.56, DARK, b=0), right(R(-9.8, -4.0, .4, 1.8, .4), 1.5, 1.6, "steel wear=.3", b=.05), slab([(34.6, -.9), (37.4, -.9), (37.4, 3.4), (34.6, 3.4)], -.85, .85, m, b=.25), slab([(35.0, 3.2), (37.0, 3.2), (36.8, 4.4), (35.2, 4.4)], -.5, .5, m),
         turn([(35.1, 1.02), (35.1, 1.2), (36.9, 1.2), (36.9, 1.02), (35.1, 1.02)], m, z=5.2, seg=22), slab(R(35.8, 36.2, 4.2, 5.3), -.12, .12, m, b=.03), cock_handle(24.0, 2.7, .9, 2.4, .42, BLACK, 1), vents(w.fore, [(x, .35, 1.9, .55) for x in np.arange(7, 30, 3.0)]),
         left([(-17.6, -2.9, S), (-16.4, -2.5, S), (-13.6, -2.8, .2), (-13.6, -3.4, .2), (-16.6, -3.6, S)], 1.45, 1.75, m, b=.06), screws([(-25.6, -2.6), (-29.6, .2)], 1.5, m, .4)]
    for z in (1.0, -.7):
        P += [tube(np.array([(-29.0, s_ * 1.5, z), (-20, s_ * 1.54, z), (-12.4, s_ * 1.5, z)]), .2, 6, m) for s_ in (-1, 1)]
    P += [tube(np.array([(-29.0, s_ * 1.45, 2.6), (-12, s_ * 1.5, 2.6), (1.0, s_ * 1.45, 2.6)]), .18, 6, m) for s_ in (-1, 1)]
    w.marks.update(swivel1=np.array([34.0, 0, -1.4]), swivel2=np.array([-44.0, 0, -9.0]))
    return P


@modern("m16", "American rifle 1963 on; South Vietnam, Philippines, Israel", trig=-11.6, barrel=50, stations=[(0, 1.2), (4, 1.0), (4.1, .8), (32, .76), (49.6, .72)], cal=.58, wood=BLACK, butt="inline", thick=.92, tall=.93, up=-.2, joint=(-21.4, 1.4, -2.6, 1.5, 3.6), metal="gunmetal #3a3b3d wear=.3 rough=.5", fit="gunmetal #3a3b3d wear=.3 rough=.5", trig_z=-3.9, grip=(-17.4, -8.0), hold=17.0, butt_plate=dict(tang=0, t=.35),
        frame=[dict(pts=[(1.5, 1.55), (-20.2, 1.55), (-21.6, 1.0), (-21.6, -1.3), (1.5, -1.3)], y=1.35, b=.4, soft=True), dict(pts=[(-.2, 1.4), (-20.8, 1.4), (-21.2, 3.0, S), (-20.7, 6.4, .3), (-19.6, 7.2, .3), (-14.8, 7.0), (-3.4, 6.3), (-1.0, 5.2, S), (.3, 2.4, S)], y=.82, b=.2, holes=[[(-2.4, 2.7, .3), (-2.4, 4.4, S), (-4.0, 5.1), (-15.8, 5.7), (-17.4, 5.0, .5), (-17.4, 3.3, .7), (-15.4, 2.7, .3)]]),
               dict(pts=[(-.5, -1.1), (-21.6, -1.1), (-21.8, -2.2), (-20.4, -3.8), (-15.0, -4.2), (-9.0, -4.0), (-8.6, -6.7), (-.9, -7.2), (-.5, -3.0)], y=1.25, b=.16), dict(pts=[(32.2, -1.0), (36.6, -1.0), (36.4, 1.1, S), (35.0, 5.5), (33.3, 5.5), (32.6, 1.4, S)], y=.5, b=.12, holes=[[(33.5, 1.4, .2), (35.2, 1.4, .2), (34.6, 3.8, .2), (33.8, 3.8, .2)]])],
        tubes=[(30, 33.6, .3, 1.9)], fore=[(2.4, 2.9, 2.4, -3.1, 2.75, 2.3, 3.2, .24), (4, 3.0, 4, -3.3, 2.85, 2.3, 3.2, .24), (31.2, 2.6, 31.2, -2.35, 2.05, 2.3, 3.0, .22)], fore_sight=dict(kind="ears", r=5.1, h=.45), fore_x=34.2, bay="knife")
def _m16(w):
    m, c = w.metal, w.get("cut", 0.0)                          # c: how much the fore-end is shorter
    P = [muzzle(w.o["barrel"] - .6, "birdcage", 1.08, m), turn([(1.5, 1.2), (1.5, 2.3), (2.5, 2.5), (2.6, 2.2)], m, seg=24), turn([(31.1, 2.0), (31.5, 2.1), (31.6, .8)], m, seg=20, z=.2).move(-c, 0, 0), pistol_grip(-16.0, -3.9, 9.4, 24, 4.4, 1.3, BLACK, "m16"),
         strap([(-8.9, -6.5), (-9.6, -6.9), (-13.4, -6.7), (-14.6, -6.0), (-14.9, -4.2)], 1.2, .2, m, 24), right(R(-9.6, -3.0, -.4, .95, .3), 1.24, 1.38, DARK, b=0), right([(-3.0, -.6), (-9.6, -.6), (-9.6, -1.6, .2), (-3.0, -1.6, .2)], 1.3, 1.48, m, b=.06), right([(-9.8, .9), (-11.8, .3), (-9.8, -.4)], 1.2, 1.7, m, b=.1),
         bar(-19.6, -16.4, .62, m, -1.35, .55, 14).rot("z", 12, (-16.4, -1.35, 0)), knurl(-20.4, -19.6, .72, m, -1.35, .55, 16).rot("z", 12, (-16.4, -1.35, 0)), slab(R(-22.0, -20.4, 1.45, 1.95, .1), -1.9, 1.9, m, b=.1), post((-18.6, -.8, 5.9), (0, -1, 0), .75, .45, m, 18), screws([(-1.6, -2.0), (-20.2, -1.9)], 1.25, m, .4),
         left([(-15.6, -2.6, S), (-14.4, -2.2, S), (-12.4, -2.5, .2), (-12.4, -3.0, .2), (-14.6, -3.2, S)], 1.2, 1.5, m, b=.06), right(R(-8.4, -7.0, -3.6, -2.8, .3), 1.2, 1.42, m, b=.06), pipe([(34.4 - c, 0, -1.0), (34.4 - c, 0, -1.4)], .3, m, 8, 2), swivel((34.4 - c, 0, -1.2), 3.2, 1.6, mat=m)]
    P.append(curved_mag(-8.0, -1.7, -6.6, 9.5 if w.get("mag", "short") == "short" else 17.0, 0 if w.get("mag", "short") == "short" else 42.0, 1.02, m, 2))
    P.append(join([inlay(w.fore, R(x - .28, x + .28, -1.9, 1.5, .2), .09, s_, BLACK, b=.06, fill=.5) for x in np.arange(6.0, 30.4 - c, 1.35) for s_ in (False, True)]))
    w.marks.update(swivel1=np.array([34.4 - c, 0, -2.8]), swivel2=np.array([-41.5, 0, -11.0]) if not c else np.array([-44.0, 0, -9.0]))
    if c:                                                       # telescoping butt
        P += [bar(-41, -21.0, 1.5, m, seg=24), turn([(-22.0, 0), (-22.0, 1.95), (-21.2, 1.95), (-21.2, 0)], m, seg=24), slab([(-31.6, 1.95), (-46.0, 1.95), (-47.0, 1.2, .5), (-46.8, -10.6, .6), (-45.4, -11.2, .6), (-43.0, -8.4), (-36.0, -3.6, S), (-32.0, -2.4, .6)], -1.72, 1.72, BLACK, b=.55, soft=True), slab([(-34.6, -2.6), (-38.4, -3.0), (-38.0, -4.0, .3), (-35.4, -3.6, .3)], -.7, .7, m, b=.1)]
        P += [slab([(-33.6, -.2, S), (-44.6, -.2, S), (-44.6, -.9, S), (-33.6, -.9, S)], *sorted((s_ * 1.6, s_ * 1.76)), DARK, b=0) for s_ in (-1, 1)]
    return P


def garand_top(w, m, long=True):
    """receiver of the Garand family: ring, bridge with aperture sight and knobs, bolt, operating rod handle"""
    b = "steel wear=.3"
    P = [shell(-4.4, .6, 1.72, -1.0, 1.6, m, 2.8), shell(-17.0, -12.8, 1.72, -1.6, 2.1, m, 3.2, z1b=1.9), slab([(-13.2, -1.6), (-4.0, -1.6), (-4.0, .1), (-13.2, .1)], 1.35, 1.75, m, b=.1), slab([(-13.2, -1.6), (-4.0, -1.6), (-4.0, -.3), (-13.2, -.3)], -1.75, -1.35, m, b=.1), bar(-13.4, -4.2, .92, b, z=.05), bar(-8.0, -5.2, 1.15, b, z=.05),
         right([(-9.8, -.6), (-3.2, -.5), (-3.0, .3, .2), (-8.6, .55), (-9.8, .3, .2)], 1.55, 2.15, m, b=.14), cock_handle(-9.2, .15, 2.0, 1.2, .5, m, hook=False), right([(-3.4, -.4), (3.4, -1.2), (3.4, -2.2), (-3.4, -.9)], 1.95, 2.35, m, b=.1), aperture(w, -15.4, 2.25, True, m)]
    P += [join([bar(0, .9, .62, m, seg=14), knurl(.8, 1.5, .92, m, n=20)]).rot("z", 90 * s_).move(-15.3, s_ * 1.6, 1.3) for s_ in (-1, 1)]
    return P


@modern("garand", "American self-loading rifle 1936-1957; South Korea, Italy, Philippines, Latin America", trig=-16.0, barrel=61, form="taper", breech=1.45, muzzle=.8, butt="mauser", whole=True, wood="walnut #6b4328 gloss=.08 wear=.35", metal=PARK, fit=PARK, trig_z=-5.6, hold=26.0, butt_plate=dict(tang=3.0, tang_w=2.6),
        fore=[(-14.4, -1.75, -14.4, -6.3, 2.3, 4, 3), (-9, -1.0, -9, -5.8, 2.45, 7, 3.4), (-1, -.85, -1, -5.3, 2.4, 7, 3.2), (8, -.5, 8, -4.4, 2.3, 7, 2.8), (23.5, -.35, 23.5, -3.6, 2.15, 7, 2.6)], handguard=[(3.6, 23.4, dict(h=.75))], bands=[(22.9, 1.1)], rear_swivel=-42.5, fore_sight=dict(kind="ears", h=.6, r=1.35), fore_x=56.2, bay="m1905")
def _garand(w):
    m = PARK
    P = garand_top(w, m) + [Stock([(23.55, 1.75, 23.55, -2.75, 1.95, 2.3, 2.4), (34, 1.65, 34, -2.6, 1.85, 2.3, 2.4), (43.6, 1.5, 43.6, -2.45, 1.7, 2.3, 2.4)], w.wood).part, bar(44, 57.6, 1.02, m, z=-1.95), bar(57.4, 59.2, 1.2, m, z=-1.9, seg=8), bar(59.0, 59.8, .7, "steel wear=.3", z=-1.9)]
    P += [slab(R(a, b_, -2.2, .9, .4), -1.12, 1.12, m, b=.3, soft=True) for a, b_ in ((43.6, 46.6), (54.6, 57.6))] + [slab([(47.6, -2.8), (51.4, -2.8), (51.4, -3.5, .2), (47.6, -3.5, .2)], -.45, .45, m), swivel((44.8, 0, -2.9), 3.8, 2.0, mat=m), slab(R(54.9, 57.3, .8, 1.5), -.6, .6, m, b=.1),
          strap([(-2.6, -5.5), (-10.4, -5.75), (-11.8, -5.95), (-12.4, -8.0), (-13.6, -8.7), (-17.4, -8.8), (-18.8, -8.0), (-19.6, -6.5)], [2.2, 2.3, 1.8, 1.6, 1.5, 1.5, 1.4, 1.4], .3, m, 46), slab([(-11.9, -6.0), (-12.6, -6.0), (-12.3, -7.4), (-11.7, -7.2)], -.3, .3, m)]
    w.marks["swivel1"] = np.array([44.8, 0, -4.7])
    return P


@modern("m14", "American rifle 1957-1970; Taiwan", like="garand", barrel=52, handguard=[(3.4, 32.6, dict(h=.85, mat="walnut #3f2a1c gloss=.05"))], fore=[(-14.4, -1.75, -14.4, -6.3, 2.3, 4, 3), (-9, -1.0, -9, -5.8, 2.45, 7, 3.4), (-1, -.85, -1, -5.0, 2.4, 7, 3.2), (12, -.5, 12, -3.9, 2.2, 7, 2.8), (32.8, -.35, 32.8, -3.0, 1.9, 7, 2.6)], bands=[(33.6, 1.4, dict(swivel=True))],
        fore_x=54.8, fore_sight=dict(kind="ears", h=.7, r=1.2), bay="knife")
def _m14(w):
    m = PARK
    return garand_top(w, m) + [muzzle(51.4, "slots", 1.12, m), curved_mag(-10.6, -3.0, -5.2, 9.8, 70, 1.22, m, 2), bar(34.2, 43.4, 1.0, m, z=-1.95), bar(43.2, 44.6, 1.15, m, z=-1.95, seg=8), slab(R(36.2, 39.4, -2.0, .9, .4), -1.1, 1.1, m, b=.3, soft=True), slab([(51.8, -.9), (55.6, -.9), (55.6, -2.0, .2), (52.4, -2.0, .2)], -.4, .4, m), slab(R(53.6, 56.0, .9, 1.35), -.6, .6, m, b=.1), right([(3.2, -1.1), (34, -1.5), (34, -2.2), (3.2, -2.1)], 1.9, 2.3, m, b=.12),
          strap([(-11.4, -5.8), (-12.0, -8.0), (-13.4, -8.7), (-17.4, -8.8), (-18.8, -8.0), (-19.6, -6.5)], [1.8, 1.6, 1.5, 1.5, 1.4, 1.4], .3, m, 40), slab([(-11.0, -5.8), (-11.4, -7.6), (-10.7, -7.7, .2), (-10.3, -5.8)], -.6, .6, m)]


@modern("m1 carbine", "American carbine 1942-1960; South Korea, South Vietnam, Philippines", like="garand", trig=-11.0, barrel=45.7, breech=1.15, muzzle=.72, thick=.86, tall=.86, wrist=.92, trig_z=-4.7, handguard=[(.8, 24.6, dict(h=.55))], bands=[(25.4, 1.3, dict(swivel=False))], rear_swivel=None, hold=16.0, fore_x=43.6, fore_sight=dict(kind="ears", h=.6), butt_plate=dict(tang=2.2, tang_w=2.0),
        fore=[(-10.2, -1.45, -10.2, -5.5, 1.95, 4, 3), (-5, -.95, -5, -5.0, 2.05, 7, 3.2), (3, -.7, 3, -4.4, 2.0, 7, 3), (12, -.5, 12, -3.6, 1.85, 7, 2.6), (24.6, -.35, 24.6, -2.7, 1.6, 7, 2.5)], bay="knife")
def _m1c(w):
    m, b = PARK, "steel wear=.3"
    P = [shell(-3.2, .6, 1.42, -.9, 1.4, m, 2.8), shell(-13.6, -9.4, 1.42, -1.4, 1.6, m, 3.0), slab(R(-9.8, -3.0, -1.4, .1), 1.1, 1.45, m, b=.1), bar(-9.6, -3.0, .8, b, z=.05), right([(-6.4, -.5), (6.4, -.9), (6.4, -1.9), (-1.0, -1.7), (-6.4, -1.1)], 1.6, 2.0, m, b=.12), cock_handle(-6.0, -.3, 1.7, 1.3, .42, m), aperture(w, -12.4, 1.65, True, m),
         strap([(-6.8, -4.9), (-7.4, -7.0), (-8.6, -7.6), (-12.2, -7.6), (-13.3, -6.9), (-13.9, -5.4)], 1.3, .28, m, 34), curved_mag(-6.9, -2.7, -4.8, 7.0, 0, .95, BLUED, 1)]
    z = w.butt.low(-34.0) + 3.6
    P.append(join([inlay(w.butt, [(-34 + math.cos(t) * 2.6, z + math.sin(t) * .9, S) for t in np.linspace(0, 2 * np.pi, 13)[:-1]], .02, l, DARK, b=0) for l in (False, True)]))
    w.marks.update(swivel1=np.array([25.4, 1.0, -2.4]), swivel2=np.array([-34.0, 1.6, z]))
    return P


@modern("sks", "Soviet carbine 1949 on, Chinese Type 56 carbine; Vietnam, Egypt, Africa", like="garand", trig=-16.4, barrel=52, form="taper", breech=1.4, muzzle=.8, thick=.95, wood=REDWOOD, metal=BLUED, fit=BLUED, handguard=[], bands=[], hold=18.0, fore_x=48.6, fore_sight=dict(kind="hood", r=2.6, h=.5), rear_sight=dict(kind="tangent", r=2.5), rear_x=1.0, rear_swivel=-42, low=-5.2,
        fore=[(-14.6, -1.75, -14.6, -6.2, 2.25, 4, 3), (-8, -1.0, -8, -5.5, 2.4, 7, 3.4), (2, -.6, 2, -4.6, 2.3, 7, 3), (12, -.4, 12, -3.9, 2.15, 7, 2.7), (24, -.35, 24, -3.1, 1.85, 7, 2.6)], bay=None)
def _sks(w):
    m, b = BLUED, "steel wear=.3"
    P = [shell(-20.4, -10.6, 1.5, -1.0, 1.9, m, 2.6), shell(-10.8, .4, 1.62, -1.2, 1.1, m, 4), shell(-10.4, -3.6, 1.35, .6, 1.85, b, 2.6), cock_handle(-9.4, .9, 1.4, 1.7, .48, b), slab([(.2, -.8), (8.0, -.8), (8.0, 2.4), (6.6, 2.6), (.8, 2.6), (.2, 2.0)], -1.2, 1.2, m, b=.12),
         Stock([(8.2, 3.1, 8.2, .8, 1.3, 2.3, 3), (14, 3.3, 14, .8, 1.45, 2.3, 3), (22.6, 3.0, 22.6, .8, 1.3, 2.3, 3)], w.wood).part, slab([(22.8, -1.0), (26.8, -1.0), (26.8, 1.0), (25.4, 2.9), (22.8, 2.9)], -.8, .8, m, b=.12), slab([(46.8, -1.2), (50.4, -1.0), (50.2, 1.2, S), (49.2, 2.7), (47.8, 2.7), (47.0, 1.0, S)], -.55, .55, m, b=.12),
         box_mag([(-3.0, -4.6), (-12.8, -4.9), (-12.6, -6.6), (-5.4, -9.8, .5), (-3.4, -9.6, .5)], 1.2, m), strap([(-12.6, -6.2), (-13.2, -8.4), (-14.4, -9.0), (-18.2, -9.0), (-19.4, -8.2), (-20.2, -6.8)], 1.5, .28, m, 36), knife_blade(24, 2.0, .5, True, "spear", 0, b).rot("z", 180).move(48.0, 0, -2.3), slab([(45.6, -3.2), (49.8, -3.2, .3), (49.8, -.9), (45.6, -.9)], -.7, .7, m, b=.15), bar(24, 47, .27, IRON, z=-1.15, seg=10)]
    w.marks["swivel1"] = np.array([23.0, 0, -3.4])
    return P


# ---- submachine guns
def side_slot(x0, x1, z, y, h=.9, mat=DARK, sides=(-1,)):
    return join([slab(R(x0, x1, z - h / 2, z + h / 2, h * .45), *sorted((s_ * (y - .3), s_ * (y + .02))), mat, b=0) for s_ in sides])


@modern("thompson", "American submachine gun 1928A1 with drum; Britain, China, gangsters and police", trig=-18.6, post=(14.2, -6.4), barrel=26.7, stations=[(0, 1.3), (17, 1.05), (26.7, .85)], cal=1.15, wood="walnut #6e4224 gloss=.15 wear=.35", metal=BLUED, fit=BLUED, trig_z=-4.6, grip=(-24.4, -9.4), hold=14.0, butt_plate=dict(tang=5, tang_w=2.4),
        butt=[(-54.6, -5.6, -53.8, -17.6, 2.1, 2.8, 2.6, .08), (-52, -5.2, -51, -16.6, 2.1, 2.7, 2.5, .1), (-44, -4.1, -43, -13.4, 2.0, 2.5, 2.4, .14), (-36, -3.0, -35.4, -9.8, 1.9, 2.4, 2.4, .1), (-30.2, -2.2, -30.0, -6.6, 1.75, 3.2, 3, 0)],
        frame=[dict(pts=[(1.6, 1.75), (-28.4, 1.75), (-30.2, .6, .5), (-30.4, -2.2), (1.6, -2.4)], y=1.72, b=.2), dict(pts=[(-8.6, -2.2), (-30.4, -2.0), (-30.2, -4.0, S), (-27.0, -5.2), (-14.6, -4.9), (-8.6, -4.2)], y=1.42, b=.14)], bay=None)
def _thompson(w):
    m, short = BLUED, w.get("army", False)
    P = [pistol_grip(-23.2, -4.7, 10.0, 13, 4.6, 1.55, w.wood, "thompson"), bow_guard(-15.2, -21.4, -4.8, 2.9, 1.3, .24, m, 1.4, .3), right(R(-9.0, -2.4, -.6, 1.0, .3), 1.62, 1.74, DARK, b=0), right(R(-8.6, -2.8, -.4, .8, .3), 1.68, 1.77, "steel wear=.3", b=.05), aperture(w, -26.0, 1.9, True, m),
         left([(-15.6, -3.0, S), (-14.4, -2.6, S), (-12.6, -3.0, .2), (-12.6, -3.5, .2), (-15.0, -3.6, S)], 1.38, 1.62, m, b=.06), left([(-20.6, -3.0, S), (-19.4, -2.6, S), (-17.8, -3.0, .2), (-17.8, -3.5, .2), (-20.0, -3.6, S)], 1.38, 1.62, m, b=.06), left([(-10.6, -3.2, S), (-9.8, -2.8, S), (-7.4, -3.4, .2), (-7.4, -4.2, .2), (-10.2, -4.2, S)], 1.4, 1.75, m, b=.06), screws([(-11.0, -.8), (-26.5, -3.2)], 1.72, m, .4)]
    if short:                                                   # M1A1: plain barrel, box magazine, bolt handle at the side
        P += [Stock([(1.9, -.5, 1.9, -4.0, 1.85, 4, 2.4), (9, -.35, 9, -4.4, 2.15, 3.6, 2.4), (19.6, -.6, 19.6, -3.4, 1.75, 3.6, 2.4)], w.wood).part, cock_handle(-13.0, .3, 1.7, 1.5, .5, m), side_slot(-20, -10, .3, 1.72), curved_mag(-7.4, -2.6, -2.4, 21.5, 0, .95, m, 1), foresight(w, 25.2, "ears", m, .8)]
    else:
        n = 27
        f = [(1.4, 1.75)]
        for i in range(n):
            x = 1.9 + i * .56
            r = 1.75 - i * .018
            f += [(x, 1.15, .01), (x + .26, 1.15, .01), (x + .26, r, .01), (x + .56, r, .01)]
        P += [turn(f + [(1.9 + n * .56, .9)], m, seg=20, b=.01), muzzle(26.0, "comp", 1.3, m), foresight(w, 29.6, "blade", m, .9, 1.25), post((-6.0, 0, 1.6), (0, 0, 1), .75, 1.1, m, 16), slab(R(-6.4, -5.6, 2.4, 2.75), -.16, .16, DARK, b=0), slab(R(2.0, 17.4, -2.2, -1.5), -.75, .75, m, b=.1)]
        P += [pistol_grip(14.0, -2.1, 9.0, -7, 4.4, 1.5, w.wood, "thompson")] if not w.get("horizontal") else [Stock([(1.9, -.9, 1.9, -4.0, 1.85, 4, 2.4), (9, -.8, 9, -4.4, 2.15, 3.6, 2.4), (18.6, -.9, 18.6, -3.4, 1.75, 3.6, 2.4)], w.wood).part]
        P.append(drum(-5.0, -11.6, 9.4, 6.0, m, "thompson") if w.get("mag", "drum") == "drum" else curved_mag(-7.4, -2.6, -2.4, 15.5, 0, .95, m, 1))
    w.marks.update(swivel1=np.array([18.0, .8, -3.2]), swivel2=np.array([-49.0, 0, -15.6]))
    return P


MODELS["thompson m1a1"] = dict(like="thompson", note="American army submachine gun 1942-1960", army=True, metal=PARK, fit=PARK, hold=11.0)


@modern("sten", "British submachine gun 1941-1955; resistance groups", trig=-18.4, barrel=19.7, stations=[(0, 1.1), (9, .9), (19.7, .82)], cal=.9, metal="gunmetal #3a3a38 wear=.45 rough=.5", fit="gunmetal #3a3a38 wear=.45 rough=.5", trig_z=-4.4, grip=(-25.6, -4.2), hold=5.6, hold_z=-2.0, butt=None, butt_at=(-55.5, 0, -7.5), tubes=[(-29.6, 1.5, 1.9, 0)], frame=[dict(pts=[(-11.6, -1.0), (-23.6, -1.0), (-23.6, -4.0, .5), (-21.0, -4.8), (-13.4, -4.8), (-11.6, -3.8, .5)], y=.95, b=.15)], bay=None)
def _sten(w):
    m = w.metal
    P = [jacket(1.3, 9.6, 1.98, ring_holes(3.0, 8.4, 2.6, range(0, 360, 60), 1.05, 1.05, True), m, t=.2, fill=.55), turn([(9.4, .8), (9.4, 1.98), (9.9, 1.98), (10.0, 1.8), (10.0, .8)], m, seg=24), turn([(-5.6, 0), (-5.6, 2.2), (.0, 2.2), (.0, 0)], m, seg=28), slab(R(-4.9, -.3, -1.4, 1.4, .3), 1.5, 7.2, m, b=.14),
         turn([(-30.6, 0), (-30.6, 1.5), (-30.2, 2.02), (-28.6, 2.02), (-28.6, 0)], m, seg=28), side_slot(-21.0, -6.2, .35, 1.9, .95), cock_handle(-9.4, .4, 1.6, 2.6, .42, "steel wear=.3"), bow_guard(-14.6, -21.8, -4.7, 2.7, 1.2, .22, m, .6, .3), slab([(-29.4, 1.6), (-28.6, 1.6), (-28.6, 3.2, .4), (-29.4, 3.2, .4)], -.8, .8, m, b=.08), foresight(w, 8.8, "blade", m, .7, 1.95),
         wire_stock([[(-29.6, -.6), (-34, -1.0), (-46, -1.9), (-53.4, -2.4), (-55.0, -3.4), (-55.2, -8), (-55.0, -12.6), (-53.6, -13.2), (-46, -10.8), (-35, -6.9), (-31.6, -5.4), (-29.8, -3.0)]], .72, m), slab([(-29.0, -1.4), (-31.4, -.6), (-31.4, -5.0), (-29.4, -4.0)], -.7, .7, m, b=.15), post((-17.6, .9, -2.6), (0, 1, 0), .5, .35, m, 14), post((-17.6, -.9, -2.6), (0, -1, 0), .5, .35, m, 14)]
    mag = slab(R(-4.3, -.75, -1.0, 1.0, .25), 6.2, 25.0, BLUED, b=.12)
    P += [mag, slab(R(-4.45, -.6, -1.12, 1.12, .3), 24.8, 25.4, BLUED, b=.1), join([slab(R(-2.9, -2.1, s_ * 1.0 - .08, s_ * 1.0 + .08), 7.6, 24.0, BLUED, b=.05) for s_ in (-1, 1)]), slab(R(-6.6, -5.0, .2, 1.1, .2), 2.2, 5.4, m, b=.1)]
    w.marks.update(swivel1=np.array([2.2, 1.6, -1.6]), swivel2=np.array([-54.6, 0, -9.0]))
    return P


@modern("mp40", "German submachine gun 1938-1945", trig=-20.2, post=(-4.0, -7.2), barrel=25.2, stations=[(0, 1.3), (4.4, 1.35), (4.45, 1.0), (22.4, .85), (22.45, 1.12), (25.2, 1.12)], cal=.9, metal=BLUED, fit=BLUED, wood=BAKELITE, trig_z=-4.6, grip=(-25.4, -8.6), hold=-4.0, hold_z=-9.0, butt=None, butt_at=(-57.5, 0, -4.0), tubes=[(-26.6, 2.6, 1.86, 0), (-9.0, 2.6, 2.02, 0)],
        frame=[dict(pts=[(.6, -.6), (-26.4, -.6), (-27.2, -1.6, S), (-26.9, -3.4), (-25.4, -4.7, .4), (-15.6, -4.7), (-10.6, -3.5), (.6, -3.1)], y=1.62, b=.35, soft=True, mat=BAKELITE), dict(pts=[(-.8, -1.4), (-6.9, -1.4), (-6.9, -7.6), (-1.0, -7.6)], y=1.36, b=.16)], fore_sight=dict(kind="hood", r=.85, h=.7), fore_x=20.6, rear_sight="notch", rear_x=-3.6, bay=None)
def _mp40(w):
    m = BLUED
    P = [curved_mag(-6.3, -1.8, -7.4, 18.6, 0, .92, m, 1), pistol_grip(-24.0, -4.5, 9.4, 22, 4.4, 1.45, BAKELITE, "flare"), bow_guard(-16.2, -23.0, -4.6, 2.9, 1.2, .24, m, .5, .3), slab([(5.0, -2.2), (14.6, -1.9), (14.6, -.8), (5.0, -.9)], -.5, .5, "alu #8b8b88 wear=.4", b=.15), slab([(14.0, -1.6), (15.2, -2.7), (15.8, -2.4), (15.4, -.8)], -.45, .45, m, b=.1), left(R(-19, -5.2, .3, 1.1, .35), 1.65, 1.9, DARK, b=0), cock_handle(-9.6, .7, 1.7, 1.9, .5, m, 1, True), right(R(-7.6, -2.4, -.3, 1.2, .3), 1.86, 2.05, DARK, b=0),
         turn([(-27.2, 0), (-27.2, 1.5), (-26.8, 1.92), (-25.2, 1.92), (-25.2, 0)], m, seg=28), post((-24.9, 1.5, -2.8), (0, 1, 0), 1.05, .5, m, 18), post((-24.9, -1.5, -2.8), (0, -1, 0), 1.05, .5, m, 18), right([(-8.6, -4.6), (-7.0, -4.6), (-7.0, -6.6, .2), (-8.4, -6.2, .2)], -.5, .5, m)]
    if w.get("folded"):
        P += [strap([(-24.9, s_ * 2.0, -3.0), (-10, s_ * 2.0, -4.6), (4.5, s_ * 1.8, -5.6)], .5, 1.1, m, 12) for s_ in (-1, 1)] + [slab([(3.0, -8.2, .4), (5.0, -8.4, .4), (6.2, -5.4, S), (5.2, -2.6, .4), (4.2, -2.6, .3), (4.8, -5.4, S)], -1.9, 1.9, m, b=.2)]
    else:
        P += [strap([(-24.9, s_ * 1.95, -2.8), (-40, s_ * 1.75, -3.0), (-55.8, s_ * 1.5, -3.3)], .42, 1.05, m, 14) for s_ in (-1, 1)] + [slab([(-55.0, 1.6, .5), (-57.0, 1.4, .5), (-58.4, -3.4, S), (-57.2, -8.8, .5), (-55.6, -8.4, .4), (-56.8, -3.4, S)], -1.7, 1.7, m, b=.25), post((-55.8, -1.9, -3.3), (0, 1, 0), .75, 3.8, m, 16)]
    w.marks.update(swivel1=np.array([3.4, 1.6, -1.2]), swivel2=np.array([-26.6, 1.6, -1.6]))
    return P


@modern("ppsh", "Soviet submachine gun 1941-1955; China, Korea, Vietnam", trig=-18.8, barrel=27, stations=[(0, 1.1), (27, .85)], cal=.8, wood="birch #8a5526 gloss=.3 wear=.35", metal=BLUED, fit=BLUED, butt="service", thick=.98, trig_z=-5.0, whole=True, hold=-3.8, hold_z=-20.5, rear_swivel=-44, handguard=[], bay=None,
        fore=[(-17.4, -1.6, -17.4, -6.2, 2.15, 4, 3), (-11, -.9, -11, -5.6, 2.35, 6, 3.2), (-4, -.75, -4, -5.4, 2.35, 6, 3), (.6, -.75, .6, -4.8, 2.2, 6, 2.8), (2.4, -.75, 2.0, -3.6, 1.95, 6, 2.6)], fore_sight=dict(kind="ears", r=2.15, h=.6), fore_x=26.4, rear_sight=dict(kind="notch", r=2.2), rear_x=-6.6)
def _ppsh(w):
    m = BLUED
    j = jacket(-3.0, 31.0, 2.12, [(x, g, 4.4, 1.15) for x in (4.2, 10.4, 16.6, 22.8) for g in (62, -62, 104, -104)], m, .05, .16, 300, .8)
    j = j.bend(lambda v: v + np.c_[np.clip((v[:, 0] - 27) / 4, 0, 1) * (-1.1 * v[:, 2] - .6), 0 * v[:, 0], 0 * v[:, 0]])
    P = [j, shell(-25.6, -2.8, 2.02, -.8, 2.25, m, 2.4), turn([(-26.6, 0), (-26.6, 1.0), (-25.4, 1.9), (-25.2, 0)], m, z=.1, seg=24), slab([(-1.8, -4.4), (-7.6, -4.4), (-7.6, -6.6), (-1.8, -6.6)], -1.3, 1.3, m, b=.14), bow_guard(-13.4, -22.8, -5.75, 2.9, 1.5, .26, m, 3.0, 1.6, -6.7), right(R(-11.0, -4.8, .5, 1.6, .4), 1.9, 2.05, DARK, b=0), cock_handle(-12.4, .9, 1.9, 1.7, .5, "steel wear=.3", hook=True), slab(R(-24.0, -22.0, 1.9, 2.5, .2), -.5, .5, m)]
    P.append(drum(-4.7, -13.8, 8.5, 6.0, m) if w.get("mag", "drum") == "drum" else curved_mag(-7.2, -2.4, -6.4, 17.0, 34, .98, m, 2))
    w.marks["swivel1"] = np.array([6.0, 1.9, -.6])
    if w.get("mag", "drum") != "drum":
        w.o["hold_z"] = -9.0
    return P


@modern("pps-43", "Soviet submachine gun 1943-1955; Poland, China, Korea, Vietnam", trig=-20.0, barrel=25, stations=[(0, 1.1), (25, .85)], cal=.8, metal="gunmetal #3d3e3b wear=.45 rough=.5", fit="gunmetal #3d3e3b wear=.45 rough=.5", wood=BAKELITE, trig_z=-4.2, grip=(-25.0, -8.0), hold=-4.4, hold_z=-9.0, butt=None, butt_at=(-54.0, 0, -4.5),
        frame=[dict(pts=[(1.6, 2.0), (-24.6, 2.0), (-26.0, 1.0, .5), (-26.0, -1.0), (1.6, -1.2)], y=1.6, b=.5, soft=True), dict(pts=[(1.6, -.8), (-26.0, -.8), (-26.0, -3.4, .4), (-24.0, -4.4), (-15.4, -4.4), (-8.4, -3.4), (1.6, -2.8)], y=1.35, b=.25), dict(pts=[(-1.4, -2.6), (-7.0, -2.6), (-7.0, -6.6), (-1.6, -6.6)], y=1.3, b=.15)], bay=None)
def _pps(w):
    m = w.metal
    P = [jacket(1.4, 24.0, 1.78, ring_holes(4.0, 21.0, 3.2, (60, 100, 260, 300), 1.6, 1.15, True), m, 0, .16, 290, .7), slab([(23.6, -1.7), (28.0, -1.7), (28.6, -1.2, S), (28.6, 1.0, S), (27.8, 1.7), (23.6, 1.7)], -.08, .08, m, b=.02).rot("x", 90), slab(R(27.0, 27.5, -1.6, 1.6), -1.5, 1.5, m, b=.1), curved_mag(-6.7, -2.0, -6.4, 16.0, 36, .98, m, 2), pistol_grip(-23.6, -4.3, 9.2, 20, 4.2, 1.4, BAKELITE, "plain"), bow_guard(-15.4, -22.6, -4.3, 2.8, 1.3, .24, m, .5, .3),
         right(R(-9.6, -3.4, .1, 1.3, .3), 1.5, 1.63, DARK, b=0), cock_handle(-11.0, .8, 1.5, 1.7, .45, "steel wear=.3", hook=True), slab([(20.4, 1.7), (23.6, 1.7), (23.0, 3.6, .3), (21.4, 3.6, .3)], -.5, .5, m), slab(R(-6.0, -4.4, 1.9, 2.9, .3), -.7, .7, m)]
    for z in (1.0, -2.2):
        P += [tube(np.array([(-23.5, s_ * (1.58 if z > 0 else 1.34), z), (-13, s_ * (1.6 if z > 0 else 1.36), z)]), .17, 6, m, caps=True) for s_ in (-1, 1)]
    P += [strap([(-24.6, s_ * 1.75, .2), (-38, s_ * 1.6, .1), (-51.6, s_ * 1.4, -.2)], .4, 1.0, m, 12) for s_ in (-1, 1)] + [slab([(-51.0, 1.0, .4), (-53.0, 1.0, .5), (-53.8, -4.4, S), (-53.2, -10.4, .5), (-51.8, -10.2, .4), (-52.4, -4.4, S)], -1.6, 1.6, m, b=.22)]
    w.marks.update(swivel1=np.array([4.0, 1.7, 0]), swivel2=np.array([-25.0, 1.5, -1.0]))
    return P


@modern("mp18", "German Bergmann submachine gun 1918; Finland, China, Bolivia", trig=-19.0, barrel=20, stations=[(0, 1.2), (20, .9)], cal=.9, metal=BLUED, fit=BLUED, butt="mauser", thick=.98, whole=True, trig_z=-5.2, hold=-13.0 + 21.0, hold_z=-3.4, rear_swivel=-43, handguard=[], bay=None,
        fore=[(-17.6, -1.5, -17.6, -6.2, 2.15, 4, 3), (-11, -.8, -11, -5.6, 2.35, 6, 3.2), (-3, -.6, -3, -5.2, 2.35, 6, 3), (2.4, -.6, 2.4, -4.6, 2.2, 6, 2.8), (4.0, -.6, 3.4, -3.4, 1.9, 6, 2.6)], fore_sight=dict(kind="barley", r=2.0), fore_x=19.4, rear_sight=dict(kind="tangent", r=1.75), rear_x=-3.0)
def _mp18(w):
    m = BLUED
    P = [jacket(1.0, 20.6, 2.02, ring_holes(4.0, 18.4, 2.4, range(0, 360, 45), 1.1, 1.1, True), m, 0, .18, 360, .6), turn([(20.4, 2.02), (21.0, 1.9), (21.0, .8)], m, seg=26), bar(-25.0, 1.2, 1.86, m, seg=28), turn([(-26.6, 0), (-26.6, 1.0), (-26.2, 1.4), (-25.8, 1.95), (-24.0, 1.95), (-24.0, 0)], m, seg=28), turn([(-5.8, 0), (-5.8, 2.1), (.4, 2.1), (.4, 0)], m, seg=28), slab(R(-5.0, -.4, -1.3, 1.3, .3), 1.5, 6.6, m, b=.14), side_slot(-20.0, -7.0, .4, 1.86, .9), cock_handle(-10.0, .5, 1.6, 2.0, .45, "steel wear=.3", hook=True), bow_guard(-13.6, -22.6, -5.8, 2.9, 1.5, .26, m, 3.0, 1.6, -6.8)]
    if w.get("mag", "drum") == "drum":                           # Luger snail drum
        P += [slab(R(-4.4, -.9, -1.0, 1.0, .25), 6.0, 13.0, m, b=.1), join([turn([(-1.9, 0), (-1.9, 3.7), (-1.6, 4.0), (1.6, 4.0), (1.9, 3.7), (1.9, 0)], m, seg=30), turn([(1.9, 0), (2.2, 0), (2.2, 1.6), (1.9, 1.8)][::-1], m, seg=20)]).rot("y", 90).move(-2.6, 15.4, 0)]
    elif w.get("mag") == "curved":                               # Japanese Type 100
        P += [curved_mag(-4.3, -1.1, -6.2, 18.0, 34, .95, m, 1).rot("x", 90)]
    else:
        P += [slab(R(-4.4, -.9, -1.0, 1.0, .25), 6.0, 21.0, m, b=.1)]
    w.marks["swivel1"] = np.array([2.0, 0, -4.6])
    return P


@modern("uzi", "Israeli submachine gun 1954 on; Germany, Netherlands, Latin America", trig=-8.0, barrel=17, stations=[(0, 1.0), (17, .78)], cal=.9, metal=PARK, fit=PARK, wood="walnut #7a4c28 gloss=.1 wear=.35", trig_z=-4.2, grip=(-12.8, -9.0), hold=3.0,
        butt=[(-46.6, 1.7, -46.0, -9.6, 1.85, 3, 2.7, .04), (-44.8, 1.85, -43.8, -9.0, 1.9, 2.9, 2.6, .06), (-38, 2.0, -37, -6.6, 1.85, 2.9, 2.6, .06), (-31.6, 2.1, -31, -4.4, 1.75, 3.2, 3, 0), (-28.0, 2.1, -28.0, -2.6, 1.7, 3.6, 3.4)], butt_plate=dict(tang=0),
        frame=[dict(pts=[(8.0, 3.7), (-27.4, 3.7), (-28.4, 2.8), (-28.4, -2.0), (8.0, -2.0)], y=1.95, b=.45, soft=True), dict(pts=[(-4.2, -1.8), (-20.0, -1.8), (-20.0, -3.6, .5), (-15.8, -4.5), (-8.0, -4.6), (-4.2, -4.0)], y=1.5, b=.2)], bay=None)
def _uzi(w):
    m = PARK
    F = Stock([(-3.8, -1.2, -3.8, -4.2, 2.1, 4, 3), (2, -1.0, 2, -4.4, 2.25, 4, 3), (8.0, -1.0, 8.0, -3.8, 2.1, 4, 3)], BLACK)
    P = [F.part, vents(F, [(x, -1.7, 1.3, .5) for x in (-1.5, 1, 3.5, 6)]), turn([(8.0, 0), (8.0, 1.75), (8.6, 1.75), (8.7, 1.55), (10.2, 1.5), (10.6, 1.1), (10.6, 0)], m, seg=22), pistol_grip(-12.6, -4.3, 9.2, 3, 5.4, 1.6, BLACK, "plain"), box_mag([(-10.6, -12.8), (-14.9, -12.8), (-15.0, -20.0), (-10.7, -20.0)], .98, m), slab(R(-15.3, -10.4, -20.4, -19.8, .2), -1.1, 1.1, m, b=.1), bow_guard(-4.4, -10.4, -4.4, 2.8, 1.3, .24, m, .2, .2),
         right(R(-6.6, -.6, .4, 2.6, .4), 1.88, 1.98, DARK, b=0), right(R(-6.2, -1.0, .6, 2.4, .4), 1.92, 2.0, "steel wear=.3", b=.05), slab(R(-16.0, -1.0, 3.6, 3.74, .05), -.35, .35, DARK, b=0), post((-6.0, 0, 3.6), (0, 0, 1), .72, 1.1, m, 16), slab(R(-6.35, -5.65, 4.4, 4.75), -.14, .14, DARK, b=0), left([(-13.6, -2.6, S), (-10.0, -2.5, S), (-10.0, -3.3, S), (-13.6, -3.3, S)], 1.45, 1.7, m, b=.08)]
    for x in (5.2, -24.0):                                       # sights between ears
        P += [slab([(x - 1.3, 3.5), (x + 1.3, 3.5), (x + .9, 5.8, .5), (x - .9, 5.8, .5)], s_ * .95, s_ * 1.2, m, b=.05) for s_ in (-1, 1)] + [slab(R(x - .15, x + .15, 3.5, 5.0), -.14, .14, m, b=.03)]
    P += [tube(np.array([(-26.0, s_ * 1.93, z), (-9.0, s_ * 1.93, z)]), .17, 6, m, caps=True) for z in (1.0, -.6) for s_ in (-1, 1)]
    w.marks.update(swivel1=np.array([7.0, 1.9, 1.0]), swivel2=np.array([-27.0, 1.9, 1.0]))
    return P


# ---- machine guns for one man
def belt(P, cal=.79, l=7.0, case="brass", tip="copper", link=PARK, across=(1, 0, 0), step=1.45):
    """cartridge belt along points; across = direction the bullets point"""
    Q = path(np.asarray(P, float), 200)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    T = np.gradient(Q, axis=0)
    r = cal * .75
    one = join([turn([(-l * .5, 0), (-l * .5, r), (l * .18, r * .95), (l * .24, cal * .55), (l * .3, cal * .55), (l * .3, 0)], case, seg=10, b=.03), turn([(l * .28, cal * .5), (l * .4, cal * .46, S), (l * .5, .05), (l * .5, 0)], tip, seg=10, b=.02), turn([(-l * .3, r + .02), (-l * .3, r + .1), (l * .02, r + .1), (l * .02, r + .02)], link, seg=10, b=.03)])
    out = []
    for q in np.arange(0, d[-1], step):
        c = np.array([np.interp(q, d, Q[:, k]) for k in range(3)])
        t = np.array([np.interp(q, d, T[:, k]) for k in range(3)])
        x = np.asarray(across, float)
        z = np.cross(x, t / np.linalg.norm(t))
        z /= np.linalg.norm(z)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = np.stack([x, np.cross(z, x), z], 1), c
        out.append(one.xf(M))
    return join(out)


def pan(x, z, r=13.0, thick=3.0, mat=BLUED, spokes=24):
    """flat pan magazine on top of the gun (DP, Lewis)"""
    p = [turn([(0, 0), (0, r * .9), (thick * .25, r), (thick * .75, r), (thick, r * .9), (thick, r * .4), (thick + .5, r * .34), (thick + .5, 0)], mat, seg=48, b=.1).rot("y", -90)]
    p += [slab(R(r * .42, r * .97, -.12, .16, .1), -.12, .12, mat, b=.05).move(0, 0, thick).rot("z", i * 360 / spokes) for i in range(spokes)]
    p += [slab(R(r * .97, r * 1.012, .3, thick - .3, .05), -.2, .2, mat, b=.05).rot("z", i * 360 / spokes) for i in range(spokes)]
    return join(p).move(x, 0, z)


@modern("bren", "British light machine gun 1938-1960, also Chinese and Indian", trig=-23.0, barrel=63.5, stations=[(0, 1.6), (5, 1.55), (5.05, 1.35), (30, 1.25), (30.1, 1.1), (56, 1.0)], cal=.8, wood="walnut #6b4226 gloss=.1 wear=.4", metal="gunmetal #3b3c3a wear=.45", fit="gunmetal #3b3c3a wear=.45", trig_z=-5.0, grip=(-28.4, -9.4), hold=22.0, hold_z=-3.3, bay=None, butt_plate=dict(tang=2),
        butt=[(-57.0, 1.2, -56.0, -13.6, 2.2, 2.9, 2.7, .06), (-54, 1.4, -53, -12.8, 2.25, 2.8, 2.6, .08), (-47, 1.2, -45.6, -10.2, 2.1, 2.7, 2.5, .08), (-40, .4, -39, -7.0, 1.9, 2.8, 2.6, .04), (-34, -.2, -34, -5.0, 1.75, 3.4, 3.2)],
        frame=[dict(pts=[(2.0, 1.5), (-6, 1.9), (-27.0, 1.9), (-31.0, 1.0, S), (-34.4, .4), (-34.4, -2.6), (2.0, -2.4)], y=1.65, b=.2), dict(pts=[(-17.6, -2.2), (-34.4, -2.2), (-34.2, -5.0), (-19.4, -5.2), (-17.6, -4.2)], y=1.4, b=.2)], tubes=[(1.5, 45.0, .95, -2.3)])
def _bren(w):
    m = w.metal
    mag = curved_mag(-7.4, -1.0, 0, 21.0, 46, 1.15, m, 2).scale((1, 1, -1)).move(0, 0, 2.2)
    P = [mag, slab([(-.4, 1.4), (-8.0, 1.4), (-8.2, 3.2), (-.2, 3.2)], -1.55, 1.55, m, b=.15), muzzle(56.0, "cone", 1.25, m), slab(R(43.4, 47.0, -3.2, 1.3, .4), -1.15, 1.15, m, b=.25), bipod(46.0, -3.2, 27, 24, w.get("bipod", 80), m), foresight(w, 52.0, "ears", m, 1.6), pistol_grip(-27.0, -5.0, 9.6, 14, 4.6, 1.45, w.wood, "flare"), bow_guard(-19.0, -25.6, -5.1, 2.9, 1.3, .26, m, .8, .3),
         turn([(-.8, 0), (-.8, 1.5), (.8, 1.5), (.8, 0)], m, seg=22).rot("z", 90).move(-14.0, 2.4, 1.2), slab([(-15.4, .8), (-12.6, .8), (-12.8, 4.4, .4), (-14.6, 4.4, .4)], 1.9, 2.3, m, b=.1), pipe([(11, 0, 1.4), (11, 1.4, 3.0), (11, 1.9, 4.6)], .42, m, 9), Stock([(5.0, 5.4, 5.0, 3.9, .95, 2, 2), (9, 5.7, 9, 3.6, 1.15, 2, 2), (13, 5.4, 13, 3.9, .95, 2, 2)], w.wood).part.move(0, 1.9, 0),
         right(R(-9.6, -2.0, -1.2, .4, .3), 1.6, 1.7, DARK, b=0), pipe([(-18.0, -1.6, -1.0), (-18.0, -2.4, -1.0), (-18.8, -3.4, -1.6)], .42, "steel wear=.3", 9), slab(R(-.6, 3.6, .9, 2.0, .3), -1.3, 1.3, m, b=.15), screws([(-31.8, -3.6), (-3.4, -1.2)], 1.65, m, .5)]
    w.marks.update(swivel1=np.array([42.0, 1.0, -2.6]), swivel2=np.array([-51.0, 0, -12.4]))
    return P


@modern("bar", "American automatic rifle 1918-1960; Philippines, Korea, Sweden, Poland", trig=-18.4, barrel=61, form="taper", breech=1.5, muzzle=.95, cal=.8, wood="walnut #6b4328 gloss=.08 wear=.35", metal=PARK, fit=PARK, butt="service", drop=-1.0, joint=(-26.0, -.4, -5.2, 1.72, 3.4), trig_z=-5.0, hold=16.0, rear_swivel=-45, bay=None,
        frame=[dict(pts=[(2.6, 1.7), (-20.0, 1.7), (-23.4, .6, S), (-26.2, -.2), (-26.2, -5.4), (-18.0, -5.0), (-1.6, -4.8), (2.6, -3.8)], y=1.8, b=.22), dict(pts=[(-1.6, -4.6), (-10.0, -4.6), (-10.0, -5.8), (-1.8, -5.8)], y=1.55, b=.14)], tubes=[(28, 46.4, 1.0, -2.3)],
        fore=[(3.0, .9, 3.0, -4.3, 2.3, 5, 2.7), (12, .8, 12, -4.4, 2.35, 5, 2.7), (28.0, .6, 28.0, -3.7, 2.0, 5, 2.6)], fore_sight=dict(kind="ears", h=.9), fore_x=57.0)
def _bar(w):
    m = PARK
    P = [curved_mag(-9.6, -2.2, -5.4, 9.6, 0, 1.2, m, 2), muzzle(60.8, "plain", 1.15, m), slab(R(44.0, 47.4, -3.2, 1.1, .4), -1.05, 1.05, m, b=.25), bow_guard(-14.6, -21.8, -5.0, 2.9, 1.4, .28, m, 1.0, .4), right(R(-9.0, -2.4, -.8, .8, .3), 1.75, 1.86, DARK, b=0), left(R(-17, -4, .4, 1.0, .25), 1.7, 1.83, DARK, b=0), cock_handle(-5.0, .7, 1.7, 1.4, .45, m, 1),
         slab([(-20.6, 1.6), (-14.8, 1.6), (-14.8, 2.0), (-19.4, 2.8, .4), (-20.6, 2.8, .4)], -.8, .8, m, b=.1), aperture(w, -20.2, 2.4, False, m), vents(w.fore, [(x, z, 4.4, .55) for x in (9, 15, 21) for z in (-.6, -2.0)]), screws([(-24.4, -3.6), (.6, -2.6)], 1.8, m, .5), swivel((27.0, 0, -3.9), 3.6, 1.8, mat=m)]
    if w.get("bipod") is not None:
        P.append(bipod(58.6, -1.0, 26, 22, w.get("bipod"), m))
    w.marks["swivel1"] = np.array([27.0, 0, -5.6])
    return P


@modern("mg42", "German machine gun 1942-1945, later MG3; Italy, Yugoslavia, Turkey, Pakistan", trig=-30.0, barrel=57, stations=[(0, 1.4), (57, 1.0)], cal=.8, metal="gunmetal #3f4240 wear=.45 rough=.48", fit="gunmetal #3f4240 wear=.45 rough=.48", wood=BAKELITE, trig_z=-4.4, grip=(-34.8, -8.2), hold=14.0, hold_z=-2.2, bay=None, butt_plate=dict(tang=0, mat=BAKELITE),
        butt=[(-65.0, 3.0, -64.4, -9.6, 2.1, 3, 2.7, .04), (-62.6, 3.2, -61.8, -8.8, 2.1, 2.9, 2.6, .06), (-56, 2.6, -55, -5.6, 1.9, 2.8, 2.6, .04), (-49, 1.8, -48.8, -2.4, 1.6, 2.6, 2.6), (-43.6, 1.7, -43.6, -1.8, 1.55, 2.6, 2.6)],
        frame=[dict(pts=[(1.8, 2.2), (-42.0, 2.2), (-44.0, 1.6), (-44.0, -1.8), (1.8, -2.4)], y=2.0, b=.35, soft=True), dict(pts=[(-26.4, -2.0), (-40.6, -2.0), (-40.6, -3.6, .4), (-37.0, -4.6), (-26.4, -4.4)], y=1.4, b=.2)])
def _mg42(w):
    m = w.metal
    hs = [(x, g, 6.4, 1.7) for x in (8, 17, 26, 35, 44) for g in (90, -90)] + [(x, g, 5.6, .9) for x in (8, 17, 26, 35, 44) for g in (18, -18)]
    j = jacket(1.6, 51.0, 2.3, hs, m, 0, .18, 330, .8)
    j = j.bend(lambda v: np.c_[v[:, 0], np.sign(v[:, 1]) * np.minimum(np.abs(v[:, 1]) * 1.12, 2.05), np.sign(v[:, 2]) * np.minimum(np.abs(v[:, 2]) * 1.12, 2.15)])   # squarish
    P = [j, muzzle(50.6, "booster", 2.0, m), slab([(1.2, 2.0), (-20.5, 2.0), (-21.4, 2.6, .4), (-20.6, 4.4, .6), (-14, 4.9, S), (-2.0, 4.6, .5), (1.2, 3.4, .5)], -2.3, 2.3, m, b=.45, soft=True), slab(R(-17.6, -7.0, 1.0, 2.6, .3), -3.4, 3.2, m, b=.2), pistol_grip(-33.4, -4.4, 9.2, 16, 4.2, 1.4, BAKELITE, "plain"), bow_guard(-27.4, -32.8, -4.4, 2.8, 1.3, .26, m, .4, .3),
         side_slot(-37, -22, .2, 2.0, .9), pipe([(-24.0, -1.9, .1), (-24.0, -3.2, 0), (-24.4, -4.2, -.8), (-24.8, -4.4, -2.0)], .5, m, 9), bipod(47.0, -2.3, 28, 22, w.get("bipod", 82), m), slab([(43.0, 2.0), (46.6, 2.0), (45.4, 4.6, .3), (44.4, 4.6, .3)], -.4, .4, m), slab([(-3.6, 4.4), (4.2, 3.0), (4.2, 3.4), (-1.0, 5.4, .3), (-3.6, 5.4, .3)], -.7, .7, m, b=.1), post((-41.6, 0, 1.9), (0, 0, 1), .8, .5, m, 16)]
    for z in (.9, -1.0):
        P += [tube(np.array([(-41.0, s_ * 1.98, z), (-24.0 if s_ < 0 and z > 0 else -8.0, s_ * 1.98, z)]), .18, 6, m, caps=True) for s_ in (-1, 1)]
    if w.get("belt", True):
        P.append(belt([(-12.0, 3.0, 2.0), (-12.0, 5.0, 1.8), (-12.0, 6.6, -.4), (-12.0, 6.8, -6), (-12.0, 6.4, -15), (-12.0, 6.6, -22)], link=m))
    w.marks.update(swivel1=np.array([40.0, 2.2, -1.0]), swivel2=np.array([-46.0, 1.4, -1.0]))
    return P


@modern("mg34", "German machine gun 1934-1945; China, Portugal", like="mg42", trig=-28.0, barrel=60, frame=[dict(pts=[(1.8, 1.9), (-42.0, 1.9), (-44.0, 1.4), (-44.0, -1.8), (1.8, -2.0)], y=1.85, b=.5, soft=True), dict(pts=[(-24.4, -1.8), (-38.6, -1.8), (-38.6, -3.6, .4), (-35.0, -4.6), (-24.4, -4.4)], y=1.4, b=.2)], grip=(-32.8, -8.2))
def _mg34(w):
    m = w.metal
    P = [jacket(1.6, 55.0, 2.1, ring_holes(6, 52, 3.6, range(0, 360, 45), 1.7, 1.7, True), m, 0, .18, 360, .75), turn([(54.8, 2.1), (55.6, 2.1), (56.4, 1.8), (60.4, 1.7), (60.4, .9)], m, seg=28), slab([(1.2, 1.8), (-17.5, 1.8), (-18.4, 2.4, .4), (-17.6, 3.7, .6), (-2.0, 3.9, .5), (1.2, 2.9, .5)], -2.1, 2.1, m, b=.4, soft=True), slab(R(-14.6, -4.0, .8, 2.2, .3), -3.1, 3.1, m, b=.2), pistol_grip(-31.4, -4.4, 9.2, 16, 4.2, 1.4, BAKELITE, "plain"), bow_guard(-25.4, -30.8, -4.4, 2.8, 1.3, .26, m, .4, .3),
         side_slot(-34, -20, .2, 1.85, .9), cock_handle(-22.0, .2, 1.8, 2.6, .5, m), bipod(51.0, -2.1, 28, 22, w.get("bipod", 82), m), foresight(w, 50.4, "barley", m, 1.6, 2.0), slab(R(-1.4, 2.6, 2.6, 4.8, .3), -.5, .5, m)]
    if w.get("belt", True):
        P.append(belt([(-9.0, 2.6, 1.6), (-9.0, 4.4, 1.4), (-9.0, 6.0, -.8), (-9.0, 6.2, -6), (-9.0, 5.8, -15), (-9.0, 6.0, -22)], link=m))
    w.marks.update(swivel1=np.array([40.0, 2.2, -1.0]), swivel2=np.array([-46.0, 1.4, -1.0]))
    return P


@modern("dp-27", "Soviet light machine gun 1928-1960; China, Korea, Vietnam", trig=-19.4, barrel=60.5, stations=[(0, 1.5), (30, 1.3), (54, 1.1), (54.05, 1.5), (55, 1.6), (60.5, 2.1)], cal=.8, wood="birch #8a5526 gloss=.3 wear=.35", metal=BLUED, fit=BLUED, butt="service", drop=-.6, joint=(-24.6, -.4, -5.4, 1.75, 3.2), trig_z=-4.8, hold=16.0, hold_z=-3.0, bay=None,
        frame=[dict(pts=[(1.6, 1.9), (-19.6, 1.9), (-23.0, .8, S), (-24.8, -.1), (-24.8, -5.6), (-14.4, -5.0), (-11.0, -3.4), (1.6, -2.8)], y=1.75, b=.2)], tubes=[(10, 40, .75, -2.2)])
def _dp(w):
    m = BLUED
    P = [jacket(1.2, 38.0, 1.95, ring_holes(5, 34, 4.4, (45, 90, 135, 225, 270, 315), 2.6, 1.2, True), m, 0, .16, 320, .8), pan(-5.0, 2.1, 13.0, 2.6, m, 20), bow_guard(-15.2, -22.8, -5.1, 3.0, 1.5, .28, m, 1.0, .4, -5.8), slab(R(36.0, 40.4, -3.0, 1.6, .4), -1.1, 1.1, m, b=.25), bipod(38.6, -2.6, 27, 22, w.get("bipod", 82), m), foresight(w, 38.0, "ears", m, 1.3, 1.6), rearsight(w, -21.4, "tangent", m, r=1.75), cock_handle(-9.0, -.8, 1.7, 1.6, .45, "steel wear=.3"), side_slot(-15, -4, -.8, 1.75, .9), screws([(-21.6, -3.2)], 1.75, m, .5)]
    w.marks.update(swivel1=np.array([34.0, 1.4, -1.6]), swivel2=np.array([-44.0, 0, -13.0]))
    return P


@modern("lewis", "Light machine gun 1914-1945; Britain, Belgium, Russia, Japan", trig=-19.0, barrel=66, stations=[(0, 1.2), (66, .9)], cal=.8, wood="walnut #6b4226 gloss=.1 wear=.4", metal="gunmetal #3b3c3a wear=.45", fit="gunmetal #3b3c3a wear=.45", trig_z=-4.8, grip=(-24.4, -9.0), hold=14.0, hold_z=-3.9, bay=None, butt_plate=dict(tang=3),
        butt=[(-60.0, -2.6, -59.2, -14.6, 2.2, 2.9, 2.7, .06), (-57, -2.4, -56, -13.6, 2.2, 2.8, 2.6, .08), (-48, -1.4, -47, -10.0, 2.05, 2.7, 2.5, .08), (-39, -.4, -38, -6.6, 1.9, 2.8, 2.6, .04), (-31, .2, -31, -4.6, 1.75, 3.4, 3.2)], frame=[dict(pts=[(1.6, 1.8), (-29.0, 1.8), (-31.4, 1.0), (-31.4, -2.6), (1.6, -3.0)], y=1.7, b=.2), dict(pts=[(-13.0, -2.4), (-31.0, -2.4), (-30.4, -4.8), (-13.0, -4.8)], y=1.35, b=.2)])
def _lewis(w):
    m = w.metal
    P = [turn([(1.6, 1.4), (1.6, 3.6), (2.0, 3.9), (34, 3.9), (34.1, 3.7), (35.2, 3.7), (35.3, 3.4), (62.0, 3.0), (62.4, 2.8), (62.4, 2.4), (58, 2.4)], m, seg=36), pan(-6.0, 2.4, 10.6, 3.4, m, 24), pistol_grip(-23.0, -4.7, 9.6, 15, 4.6, 1.5, w.wood, "flare"), bow_guard(-14.2, -21.6, -4.8, 2.9, 1.3, .26, m, .6, .3), bipod(33.8, -3.8, 26, 22, w.get("bipod", 82), m), foresight(w, 60, "ears", m, 1.4, 3.0), slab([(-26.0, 1.7), (-22.6, 1.7), (-22.6, 2.3), (-25.0, 5.6, .3), (-26.0, 5.6, .3)], -.7, .7, m, b=.1),
         slab(R(-13.6, -4.0, -6.6, -2.8, .8), -1.45, 1.45, m, b=.4), side_slot(-28, -14, .3, 1.7, .9), cock_handle(-20.0, .3, 1.6, 2.0, .5, m)]
    w.marks.update(swivel1=np.array([30.0, 3.4, -1.6]), swivel2=np.array([-54.0, 0, -13.0]))
    return P


@modern("madsen", "Danish light machine gun 1902-1950; Russia, Brazil, Argentina, China, Thailand", trig=-19.6, barrel=58, stations=[(0, 1.3), (58, 1.0)], cal=.8, metal=BLUED, fit=BLUED, butt="service", drop=-.8, joint=(-25.0, -.4, -5.4, 1.75, 3.2), trig_z=-5.0, hold=16.0, hold_z=-2.1, bay=None, frame=[dict(pts=[(2.0, 1.7), (-20.0, 1.7), (-23.6, .5, S), (-25.4, -.1), (-25.4, -5.7), (-14.0, -5.0), (-4.0, -4.4), (2.0, -3.4)], y=1.85, b=.25)])
def _madsen(w):
    m = BLUED
    P = [jacket(1.8, 50.0, 2.05, ring_holes(6, 47, 4.6, (60, 120, 180, 240, 300), 2.8, 1.2, True), m, 0, .17, 360, .8), turn([(49.8, 2.05), (50.6, 2.05), (51, 1.8), (58, 1.6), (58, .8)], m, seg=26), curved_mag(-10.0, -4.4, 0, 21.0, 30, 1.2, m, 2).scale((1, 1, -1)).move(0, .8, 1.6), slab(R(-11.0, -3.2, 1.4, 3.0, .3), -.6, 2.3, m, b=.18), bow_guard(-15.8, -23.0, -5.1, 3.0, 1.5, .28, m, 1.0, .4, -5.6), bipod(47.0, -2.0, 27, 22, w.get("bipod", 82), m), foresight(w, 47.0, "barley", m, 1.3, 2.05), pipe([(-13.0, -1.8, -1.6), (-13.0, -2.9, -1.8), (-15.2, -3.2, -2.6), (-18.0, -3.0, -3.4)], .42, "steel wear=.3", 9), screws([(-22.4, -3.4), (-1.6, -2.4)], 1.85, m, .5)]
    w.marks.update(swivel1=np.array([40.0, 1.9, -1.0]), swivel2=np.array([-44.0, 0, -13.0]))
    return P


# ---------------------------------------------------------------- handguns
def cylinder(x0, x1, r, z, mat=BLUED, n=6, flutes=.58, cal=.95, nipples=False):
    """revolver cylinder between x0 (rear) and x1, axis at z; flutes: length of the grooves as a share (0 smooth), nipples: percussion caps in the rear face"""
    seg = n * 12
    a = np.arange(seg) * 2 * np.pi / seg
    u = np.abs((a * n / (2 * np.pi) + .5) % 1 - .5) * 2 * np.pi * r / n    # distance from the middle of the next groove
    L, w_ = x1 - x0, r * 1.05 * np.pi / n
    X = [x0, x0 + .08] + list(np.linspace(x0 + .12, x1 - .3, 15)) + [x1 - .1, x1]
    Q = []
    for i, x in enumerate(X):
        q = r - (.1 if i in (0, len(X) - 1) else .02 if i in (1, len(X) - 2) else 0)
        e = (x - (x1 - flutes * L)) / .55
        k = 0 if not flutes or e <= 0 else math.sqrt(max(0, 1 - (1 - min(e, 1)) ** 2))
        Q.append(q - np.where(u < w_ * k, r * .17 * k * np.sqrt(np.maximum(0, 1 - (u / max(w_ * k, 1e-6)) ** 2)), 0))
    V = np.array([np.c_[np.full(seg, x), np.sin(a) * q, np.cos(a) * q] for x, q in zip(X, Q)])
    s = np.repeat([False] + [True] * (len(X) - 3) + [False], seg)
    p = [grid(V, wrap=True, mat=mat, caps=True, smooth=s, flip=True), bar(x1 - .1, x1 + .18, .5, mat, seg=14), bar(x0 - .16, x0 + .1, .62, mat, seg=n * 2)]
    b = r - cal * .5 - .34
    for i in range(n):
        g = math.pi * (2 * i + 1) / n
        c = (math.sin(g) * b, math.cos(g) * b)
        p.append(turn([(x1 - .02, 0), (x1 - .02, cal * .56), (x1 + .015, cal * .56), (x1 + .015, 0)], "castiron #15110d", c[0], c[1], 14, 0))
        if nipples:
            p.append(turn([(x0 - .3, 0), (x0 - .3, .24), (x0 + .1, .26), (x0 + .1, 0)], "copper", c[0], c[1], 10, .03))
        g = 2 * math.pi * (i + .5) / n + .12
        p.append(slab(R(-.28, .28, -.03, .03, .01), -.16, .16, "castiron #15110d", b=0).move(x0 + .62, 0, r - .015).rot("x", math.degrees(g)))
    return join(p).move(0, 0, z)


def straps(w, mat=BRASS, wide=.95, t=.2, front=True):
    """metal straps along the back and front of a pistol grip and over its end"""
    s = w.butt
    D = s.R[:, :2] - s.R[:, 2:4]
    q = np.einsum("ijk,ik->ij", s.P[:, :, [0, 2]], D)
    back, fr = (s.P[np.arange(len(q)), f(q, 1)] for f in (np.argmax, np.argmin))
    e, f = s.P[0].mean(0), s.P[1].mean(0)
    d = (e - f) / np.linalg.norm(e - f)
    P = [back] + ([fr] if front else [])
    return join([strap(a[:, [0, 2]], wide, t, mat, 26) for a in P] + [strap(np.array([back[0], e + d * .1, fr[0]])[:, [0, 2]], wide * 1.25, t, mat, 12)])


def grooves(st, u0, u1, n, mat, r=.09):
    """n raised rings round a grip between the shares u0 and u1 of its length (0 = lower end)"""
    k = np.linspace(u0, u1, n) * (len(st.P) - 1)
    return join([tube(np.concatenate([q, q[:1]]), r, 5, mat) for q in (st.P[int(i)] for i in k)])


def below(p, z):
    """the part of a piece under the height z"""
    return p.keep(p.centers()[:, 2] < z)


def lanyard(w, r=.95, mat="steel", at=.5):
    """ring under the grip"""
    s = w.butt
    e, f = s.P[0].mean(0), s.P[1].mean(0)
    d = (e - f) / np.linalg.norm(e - f)
    e = e + (s.R[0][2] - s.R[0][0]) * (at - .5) * np.array([1, 0, 0]) + (s.R[0][3] - s.R[0][1]) * (at - .5) * np.array([0, 0, 1])
    return join([post(e, d, .38, .55, mat, 12), pipe([e + d * (.5 + r + math.cos(t) * r) + np.array([0, math.sin(t) * r, 0]) for t in np.linspace(0, 2 * np.pi, 13)[:-1]], .17, mat, 7, 30, closed=True)])


CASE = "gunmetal #625b53 wear=.35 rough=.42 tarnish=.7"         # colour-hardened frame
COLT = [(-13.1, -10.7, -9.1, -11.9, 1.78, 2.2, 2.2), (-13.0, -9.9, -9.2, -11.0, 1.8, 2.2, 2.2), (-12.5, -8.2, -9.2, -9.4, 1.7, 2.2, 2.2), (-11.4, -5.8, -8.6, -7.3, 1.52, 2.2, 2.2), (-9.8, -3.3, -7.7, -5.1, 1.38, 2.4, 2.4), (-8.6, -1.7, -7.2, -4.0, 1.3, 3, 3)]
HANDGUN = dict(like="frame", butt_plate=False, one_hand=True, trig_z=-3.9, sling_ring=False, bay=None)
BASE["handgun"] = HANDGUN


@modern("colt navy", "American percussion revolver 1851-1875; officers, cavalry, frontier", like="handgun", barrel=19, form="oct", breech=.9, muzzle=.84, cal=.92, trig=-5.6, metal="blued #3a3f46 wear=.35", fit=BRASS, wood="walnut #6e3c1c gloss=.35 wear=.3", butt=COLT, grip=(-10.0, -6.6), trigger=dict(l=1.7, mat="steel", curve=.5, wide=.5), fore_sight=None)
def _navy(w):
    m, c = w.metal, CASE
    z = -1.45
    P = [cylinder(-4.45, -.12, 2.0, z, "engraved #4c5058", 6, 0, .92, True), slab([(0, -.35), (4.9, -.35), (4.5, -1.7, S), (3.5, -2.7, S), (1.8, -3.3), (0, -3.35)], -.86, .86, m, b=.16), bar(-4.9, .4, .5, "steel", z=z, seg=14), slab(R(1.2, 2.3, -1.75, -1.15, .1), -1.25, 1.25, "steel wear=.3", b=.06),
         join([bar(3.2, 16.4, .4, m, z=-1.72, seg=14), turn([(.6, 0), (.6, .55), (3.4, .55), (3.6, .4), (3.6, 0)], m, z=-1.6, seg=14), slab([(2.6, -2.5, S), (4.4, -2.7, S), (5.4, -2.1), (5.4, -1.4), (3.0, -1.3)], -.3, .3, m, b=.08), slab([(15.8, -2.2), (17.4, -2.0), (17.6, -.9), (16.4, -.9)], -.32, .32, m, b=.1)]),
         turn([(-5.3, 0), (-5.3, 1.5), (-5.1, 1.86), (-4.62, 1.96), (-4.62, 0)], c, z=z, seg=36), slab([(0, -3.3), (0, -4.0), (-8.2, -4.05), (-8.9, -2.6, S), (-8.2, -1.2, S), (-7.4, -.35, S), (-6.2, .35, S), (-5.2, .1), (-5.0, -3.3)], -.92, .92, c, b=.16, soft=True),
         strap([(0, -4.05), (-2.4, -4.1)] + bow(-2.7, -7.9, -4.1, 2.5, k=2.3)[1:-1] + [(-8.0, -4.25)], [.95, 1.0] + [.95] * 9 + [1.0], .26, BRASS, 50), straps(w, BRASS), hammer_spur(-6.2, -1.5, c, .7, .34, 0), turn([(17.7, 0), (17.7, .16), (18.1, .2, S), (18.5, 0)], BRASS, z=1.0, seg=10), slab(R(17.8, 18.4, .7, 1.05), -.1, .1, BRASS, b=.03),
         screws([(-7.4, -3.2), (-1.0, -3.7), (-5.8, -3.0)], .93, "steel", .28)]
    return P


@modern("colt army 1873", "American cartridge revolver 1873-1910; cavalry, frontier, Mexico", like="handgun", barrel=19, form="taper", breech=.95, muzzle=.8, cal=1.1, trig=-5.7, metal="blued #3a3f46 wear=.35", fit=BLUED, wood="walnut #5b3219 gloss=.3 wear=.3", butt=COLT, grip=(-10.2, -6.6), trigger=dict(l=1.7, curve=.5, wide=.5), fore_sight=dict(kind="blade", h=.7), fore_x=17.8)
def _saa(w):
    m, c = w.metal, CASE
    z = -1.45
    P = [cylinder(-4.3, -.12, 2.08, z, m, 6, .6, 1.1), slab([(.9, 1.0), (.2, 1.18), (-5.0, 1.3), (-5.9, .9, S), (-6.8, -.2, S), (-7.6, -1.0, S), (-8.7, -2.4, S), (-8.4, -4.2), (.5, -4.1), (1.2, -3.2, S), (1.2, -.6)], -.86, .86, c, b=.18, holes=[R(-4.42, 0, -3.62, .72, .1)], soft=True, fill=.6),
         below(turn([(-5.4, 0), (-5.4, 1.5), (-5.1, 1.96), (-4.5, 2.05), (-4.5, 0)], c, z=z, seg=36), .5), bar(.9, 12.6, .47, m, y=-.42, z=-1.15, seg=14), post((10.2, -.95, -1.15), (0, -1, 0), .32, .7, m, 12), bar(0, 1.7, .45, "steel", z=z, seg=12),
         strap([(0, -4.15), (-2.4, -4.2)] + bow(-2.7, -7.9, -4.2, 2.5, k=2.3)[1:-1] + [(-8.0, -4.3)], [.95, 1.0] + [.95] * 9 + [1.0], .26, m, 50), straps(w, m), hammer_spur(-6.4, -1.4, c, .72, .34, 0), screws([(-7.4, -3.2), (-1.4, -3.85), (-5.6, -3.0)], .88, "steel", .26), right([(-4.5, -.2, S), (-5.2, -.3, S), (-5.4, -1.6, S), (-4.6, -2.4, S)], 1.9, 2.05, c, b=.08)]
    return P


@modern("webley", "British revolver Mk VI 1887-1963; officers of the Empire", like="handgun", barrel=15.2, form="taper", breech=.95, muzzle=.85, cal=1.15, trig=-5.6, metal="gunmetal #34373b wear=.4", fit="gunmetal #34373b wear=.4", wood="rubber #1b1a1a rough=.5", grip=(-9.6, -6.4), trigger=dict(l=1.8, curve=.6, wide=.6),
        butt=[(-13.4, -9.8, -9.4, -12.3, 1.8, 3, 3), (-13.0, -9.0, -9.0, -11.5, 1.82, 2.8, 2.8), (-11.8, -6.8, -8.2, -9.2, 1.7, 2.5, 2.5), (-10.4, -4.4, -7.6, -6.8, 1.55, 2.5, 2.5), (-9.2, -2.4, -7.2, -4.8, 1.45, 2.8, 2.8), (-8.6, -1.4, -7.0, -3.9, 1.38, 3, 3)], fore_sight=None)
def _webley(w):
    m = w.metal
    z = -1.52
    P = [cylinder(-4.0, -.14, 2.2, z, m, 6, .62, 1.15), slab([(0, .95), (15.0, 1.0), (15.2, .8), (15.2, -.55), (4.0, -.85, S), (1.6, -1.6, S), (1.2, -3.4, S), (.1, -3.9)], -.62, .62, m, b=.2), slab([(.4, .9), (-4.6, 1.05), (-5.4, 1.3), (-5.6, .8), (-5.2, .55), (.4, .5)], -.72, .72, m, b=.14),
         slab([(1.5, -3.4, S), (1.2, -4.4, S), (0, -4.7), (-8.0, -4.4), (-9.0, -2.6, S), (-8.4, -1.4, S), (-7.4, -.4, S), (-6.2, .5, S), (-5.2, .9), (-4.1, .6), (-4.15, -3.75), (.2, -3.75)], -.95, .95, m, b=.2, soft=True), post((1.0, .9, -3.9), (0, 1, 0), .55, .25, m, 14), post((1.0, -.9, -3.9), (0, -1, 0), .55, .25, m, 14),
         join([slab([(.1, -.4), (2.6, -.9), (2.4, -1.5), (.1, -2.8)], *sorted((s_ * .6, s_ * 1.55)), m, b=.2) for s_ in (-1, 1)]), right([(-4.2, .2, S), (-4.4, 1.3, S), (-5.0, 1.5, S), (-5.6, .4, S), (-6.6, -1.4, S), (-6.2, -1.8, S), (-5.2, -.6, S)], .95, 1.3, m, b=.1), bow_guard(-2.8, -8.2, -4.55, 2.6, 1.1, .3, m, 1.2, .4), hammer_spur(-6.6, -1.4, m, .72, .4, 0), lanyard(w, 1.0, "steel", .35),
         slab([(13.0, .9), (14.8, .9), (14.4, 2.3, .2), (13.8, 2.3, S)], -.14, .14, m, b=.03), slab(R(-5.4, -4.8, 1.2, 1.75, .1), -.6, .6, m, b=.05), screws([(-7.6, -3.4), (-4.9, -3.6)], .97, "steel", .28)]
    P += [post((-10.6, s_ * 1.6, -7.0), (0, s_, 0), .42, .16, "steel", 12) for s_ in (-1, 1)]
    return P


@modern("nagant revolver", "Russian and Soviet revolver 1895-1950; Belgium, Sweden, Serbia, Greece", like="handgun", barrel=11.4, form="taper", breech=.92, muzzle=.72, cal=.78, trig=-5.5, metal=BLUED, fit=BLUED, wood="walnut #5a3219 gloss=.2 wear=.35", grip=(-8.9, -6.4), trigger=dict(l=1.7, curve=.6, wide=.5),
        butt=[(-11.8, -9.7, -8.6, -11.2, 1.55, 2.3, 2.3), (-11.7, -8.9, -8.2, -10.5, 1.6, 2.3, 2.3), (-10.9, -6.8, -7.6, -8.5, 1.55, 2.4, 2.4), (-9.6, -4.4, -7.2, -6.4, 1.42, 2.5, 2.5), (-8.6, -2.6, -7.0, -4.7, 1.32, 2.8, 2.8), (-8.2, -1.7, -6.8, -3.9, 1.25, 3, 3)], fore_sight=dict(kind="blade", h=.9), fore_x=10.4)
def _nagant(w):
    m = BLUED
    z = -1.3
    P = [cylinder(-4.0, -.12, 1.95, z, m, 7, .42, .78), slab([(1.6, .95), (.4, 1.15), (-4.8, 1.2), (-5.8, .8, S), (-6.8, -.3, S), (-7.8, -1.3, S), (-8.5, -2.6, S), (-8.0, -4.3), (-.2, -4.1), (.9, -3.4, S), (1.6, -1.6, S)], -.84, .84, m, b=.2, holes=[R(-4.12, 0, -3.4, .75, .1)], soft=True, fill=.6), below(turn([(-5.0, 0), (-5.0, 1.5), (-4.7, 1.8), (-4.2, 1.85), (-4.2, 0)], m, z=z, seg=36), .5),
         bar(.4, 7.6, .32, "steel", y=-.5, z=-1.35, seg=12), turn([(7.6, 0), (7.6, .5), (8.6, .5), (8.6, 0)], "steel", y=-.5, z=-1.35, seg=14), bar(0, 2.2, .5, m, z=z, seg=14), bow_guard(-2.8, -8.0, -4.2, 2.5, 1.0, .28, m, 1.4, .3), hammer_spur(-6.2, -1.3, m, .66, .34, 0), lanyard(w, .95, "steel", .4), slab([(-4.2, 1.1), (-5.0, 1.5), (-5.4, 1.1)], -.4, .4, m, b=.04), screws([(-7.4, -3.4), (-1.6, -3.75), (-6.0, -2.2)], .86, "steel", .26), right([(-4.3, -.1, S), (-5.0, -.2, S), (-5.2, -1.6, S), (-4.4, -2.3, S)], 1.75, 1.92, m, b=.08)]
    return P


def slide_pistol(w):
    """self-loading pistol with a slide. options: slide (rear x, front x, z low, z high, half width), lean, deep (grip length), gdepth, plates (material, style), hammer, tip (barrel beyond the slide)"""
    g, m = w.get, w.metal
    a, b, z0, z1, h = g("slide", (-6.4, 12.4, -.95, 1.35, 1.16))
    lean, l, dp = g("lean", 17.0), g("deep", 9.4), g("gdepth", 5.0)
    t = math.tan(math.radians(lean))
    zt = z0 - 1.7
    x = g("gx", -4.6)
    G = [(x + dp / 2 + .1, z0 + .3), (x + dp / 2, zt), (x + dp / 2 - t * l * .5, zt - l * .5 * .98), (x + dp / 2 - t * l, zt - l), (x - dp / 2 - t * l, zt - l), (x - dp / 2 - t * l * .5, zt - l * .5, S), (x - dp / 2 - .2, zt - .6, S), (x - dp / 2 - 1.6, zt + .8, S), (x - dp / 2 - 1.5, z0 - .2, .2), (x - dp / 2 - .3, z0 + .3)]
    P = [slab([(b, z0), (b, z1 - .35, S), (b - .5, z1, .3), (a + .2, z1), (a, z1 - .3), (a, z0)], -h, h, m, b=.42 if g("round", True) else .15, soft=True, step=.6), slab([(b - .3 - g("dust", 0), z0 + .1), (a + .2, z0 + .1), (a + .2, zt + .5), (x + dp / 2 - .4, zt), (x + dp / 2 + 4.9, zt + .5), (b - .8 - g("dust", 0), zt + .6, .4)], -h * .92, h * .92, m, b=.16), slab(G, -h * .92, h * .92, m, b=.2),
         slab([(x + dp * .36 - t * l * .96, zt - l - .02), (x + dp * .36 - t * l, zt - l - .5), (x - dp * .4 - t * l, zt - l - .5), (x - dp * .4 - t * l * .96, zt - l)], -.8, .8, m, b=.08), bow_guard(x + dp / 2 + 5.0, x + dp / 2 - .3, zt + .35, 2.7, 1.0, .3, m, .2, .1, zt), right(R(-.4, 2.6, .2, z1 - .15, .2), h - .12, h + .015, DARK, b=0), right(R(-.2, 2.4, .35, z1 - .25, .15), h - .1, h + .02, "steel wear=.3", b=.03),
         slab(R(b - 1.6, b - .9, z1 - .1, z1 + .45, .2), -.14, .14, m, b=.03), slab(R(a + .6, a + 1.4, z1 - .1, z1 + .45), -.55, .55, m, b=.05)]
    P += [slab(R(a + .5 + i * .3, a + .62 + i * .3, z0 + .15, z1 - .5, .02), *sorted((s_ * (h - .1), s_ * (h + .02))), DARK, b=0) for i in range(8) for s_ in (-1, 1)]
    pm, st = g("plates", ("walnut #5d3318 gloss=.1", "check"))
    H = [(x + dp * .36 + .1, zt - .9, .3), (x + dp * .36 - t * l * .92, zt - l * .94, .3), (x - dp * .34 - t * l * .92, zt - l * .94, .3), (x - dp * .34 - t * l * .45, zt - l * .5, S), (x - dp * .34 - .1, zt - .9, .3)]
    for s_ in (-1, 1):
        P.append(slab(H, *sorted((s_ * h * .85, s_ * (h * .92 + .42))), pm, b=.3, soft=True, g=.12))
        P += [screw((x + .0 - t * q, s_ * (h * .92 + .4), zt - q), (0, s_, 0), .34, .07, 40, "steel") for q in (1.7, l - 1.5)]
        for i in range(9 if st == "ribs" else 0):
            q = 2.6 + i * (l - 4.6) / 8
            P.append(slab(R(x - dp * .26 - t * q, x + dp * .28 - t * q, zt - q - .1, zt - q + .1), *sorted((s_ * h * .9, s_ * (h * .92 + .47))), pm, b=.03))
    if g("hammer", "spur") == "spur":
        P.append(slab([(a + .4, z0 + .2), (a + .5, z1 - .2, S), (a - .3, z1 + .2, S), (a - 1.3, z1 + .1), (a - 1.2, z1 - .3), (a - .5, z0 + .5, S)], -.36, .36, m, b=.08))
    elif g("hammer") == "ring":
        P.append(turn([(-.36, 0), (-.36, .75), (.36, .75), (.36, 0)], m, seg=18).rot("z", 90).move(a - .3, 0, z1 - .5))
    P.append(left([(a + 1.6, z0 - .2), (a + 1.6, z0 + .3), (a + .4, z0 + .5, S), (a + .3, z0 - .1, S)], h * .9, h + .22, m, b=.06))
    P.append(left([(x + dp / 2 + 1.6, z0 - .25), (x + dp / 2 + 1.6, z0 - .6), (x + dp / 2 - 2.4, z0 - .7), (x + dp / 2 - 2.6, z0 - .2)], h * .9, h + .16, m, b=.05))
    return P


def _sidearm(name, note, **o):
    modern(name, note, like="handgun", **o)(slide_pistol)


_sidearm("colt 1911", "American pistol 1911 on; Mexico, Argentina, Norway, South Korea", barrel=12.6, stations=[(0, .9), (12.6, .74)], cal=1.15, trig=-1.6, trig_z=-2.6, grip=(-6.0, -6.6), metal=PARK, fit=PARK, trigger=dict(l=1.6, curve=.1, wide=.7))
_sidearm("tt-33", "Soviet pistol 1930 on; Poland, China, Vietnam, Egypt", barrel=11.7, stations=[(0, .8), (11.7, .68)], cal=.78, trig=-1.4, trig_z=-2.4, slide=(-6.4, 11.4, -.85, 1.2, 1.02), lean=10, deep=8.6, gdepth=4.6, gx=-4.4, grip=(-5.6, -6.0), plates=("rubber #191817 rough=.55", "ribs"), hammer="ring", metal=BLUED, fit=BLUED, trigger=dict(l=1.6, curve=.1, wide=.7))
_sidearm("browning hp", "Belgian pistol 1935 on; Britain, Canada, China, Argentina, Nigeria", barrel=11.9, stations=[(0, .85), (11.9, .7)], cal=.9, trig=-1.8, trig_z=-2.6, slide=(-6.2, 11.6, -.95, 1.3, 1.1), lean=18, deep=9.4, gdepth=4.9, gx=-4.6, grip=(-6.0, -6.4), hammer="ring", metal=BLUED, fit=BLUED, trigger=dict(l=1.6, curve=.6, wide=.6))
_sidearm("beretta 1934", "Italian pistol 1934-1945", barrel=9.4, stations=[(0, .75), (9.4, .62)], cal=.9, trig=-1.0, trig_z=-2.2, slide=(-5.4, 8.6, -.8, 1.1, .98), lean=12, deep=7.6, gdepth=4.4, gx=-3.8, grip=(-4.8, -5.4), plates=("rubber #1a1716 rough=.55", "ribs"), hammer="ring", metal=BLUED, fit=BLUED, trigger=dict(l=1.5, curve=.6, wide=.6))


@modern("luger", "German pistol P08 1900-1945; Netherlands, Bulgaria, Turkey, Iran", like="handgun", barrel=10.2, stations=[(0, 1.02), (1.4, .98), (1.5, .8), (8.2, .64), (8.25, .82), (10.2, .8)], cal=.9, trig=-3.3, trig_z=-1.9, grip=(-9.2, -6.6), metal=BLUED, fit=BLUED, trigger=dict(l=1.6, curve=.7, wide=.55), fore_sight=dict(kind="blade", h=.8), fore_x=9.3, wood="walnut #5d3318 gloss=.12 wear=.35")
def _luger(w):
    m, b = BLUED, "steel wear=.3"
    P = [slab([(.3, 1.0), (-3.6, 1.0), (-4.2, .55), (-8.4, .55), (-9.6, 1.1, S), (-11.3, 1.0, .4), (-11.6, -.5), (.3, -.5)], -.98, .98, m, b=.14), slab([(.6, -.4), (-11.7, -.4), (-11.9, -1.5, S), (-11.2, -2.6, S), (-12.6, -7.0, S), (-14.4, -11.6), (-10.0, -12.2), (-7.4, -5.4, S), (-6.0, -2.6), (-.4, -2.4), (.6, -1.4, .5)], -1.02, 1.02, m, b=.2),
         slab([(-3.4, .9), (-8.0, 1.0), (-8.0, .2), (-3.4, .2)], -.62, .62, b, b=.1), slab([(-6.4, .8), (-10.6, 1.0, .3), (-10.6, .1), (-6.4, .1)], -.5, .5, b, b=.1)]
    for s_ in (-1, 1):
        P += [post((-6.9, s_ * .55, .9), (0, s_, 0), .95, .95, m, 24, .12), slab([(-6.2, -2.6, .3), (-7.0, -2.9), (-8.8, -5.6, S), (-10.6, -11.2, .3), (-13.4, -10.8, .3), (-12.0, -7.0, S), (-10.9, -2.9, .3)], *sorted((s_ * .9, s_ * 1.42)), w.wood, b=.26, soft=True, g=.12), screw((-12.2, s_ * 1.4, -9.8), (0, s_, 0), .32, .07, 30, "steel")]
    P += [bow_guard(-.6, -5.4, -2.4, 2.7, 1.0, .28, m, .3, .2), slab([(-10.3, -12.0), (-10.5, -12.8), (-14.8, -12.2), (-14.5, -11.5)], -.75, .75, m, b=.1), post((-13.4, .7, -12.1), (0, 1, 0), .5, .5, "alu #9a9a96", 16), post((-13.4, -.7, -12.1), (0, -1, 0), .5, .5, "alu #9a9a96", 16), slab(R(-10.2, -9.4, .9, 1.7, .2), -.4, .4, m, b=.05), left([(-10.0, -1.0, S), (-9.4, -.6, S), (-8.4, -1.6, S), (-8.8, -2.2, S)], 1.0, 1.25, m, b=.05), post((-1.6, 1.0, -1.4), (0, 1, 0), .4, .16, b, 12), left(R(-5.6, -1.6, -1.6, -1.0, .2), 1.0, 1.14, m, b=.04)]
    return P


@modern("mauser c96", "German pistol 1896-1937; China, Russia, Turkey, Italy", like="handgun", barrel=14, stations=[(0, 1.05), (1.6, 1.0), (2.6, .8), (12.6, .62), (14, .62)], cal=.8, trig=-7.0, trig_z=-2.2, grip=(-13.0, -6.6), metal=BLUED, fit=BLUED, trigger=dict(l=1.6, curve=.6, wide=.55), fore_sight=dict(kind="barley", h=.6), fore_x=13.0, wood="walnut #6a3a1c gloss=.2 wear=.35",
        butt=[(-15.9, -11.2, -12.9, -11.9, 1.6, 2.2, 2.2), (-16.0, -10.4, -12.6, -11.1, 1.68, 2.1, 2.1), (-15.0, -8.0, -11.9, -8.8, 1.5, 2.1, 2.1), (-14.0, -5.4, -11.4, -6.2, 1.3, 2.2, 2.2), (-13.6, -3.6, -11.2, -4.2, 1.2, 2.4, 2.4), (-13.7, -2.6, -11.0, -3.0, 1.2, 2.8, 2.8)])
def _c96(w):
    m, b = BLUED, "steel wear=.3"
    P = [slab([(.2, 1.05), (-10.6, 1.05), (-13.6, 1.05), (-14.2, .4), (-14.2, -.6), (.2, -.6)], -1.02, 1.02, m, b=.14), slab([(.6, -.5), (-14.4, -.5), (-15.2, -1.4, S), (-14.6, -2.2, S), (-13.8, -3.2), (-11.0, -3.4), (-9.6, -2.7), (-5.0, -2.6), (-5.0, -7.4, .3), (-.8, -7.0, .3), (-.2, -2.0), (.6, -1.4, .4)], -1.05, 1.05, m, b=.18), slab([(-.7, -6.9), (-.6, -7.4, .1), (-5.1, -7.9, .1), (-5.1, -7.3)], -1.12, 1.12, m, b=.08),
         slab(R(-10.0, -1.0, 1.0, 1.12, .05), -.55, .55, DARK, b=0), slab([(-3.0, 1.0), (-7.4, 1.0), (-7.4, 1.3), (-6.8, 1.9, .2), (-3.0, 1.5)], -.5, .5, m, b=.06), bow_guard(-5.0, -9.6, -2.6, 2.6, 1.0, .28, m, 0, .1), turn([(-.35, 0), (-.35, .85), (.35, .85), (.35, 0)], m, seg=22).rot("z", 90).move(-14.9, 0, .1), slab([(-13.6, -.6), (-14.4, .5), (-15.2, .0), (-14.8, -1.0)], -.33, .33, m, b=.06), lanyard(w, .9, "steel", .5),
         right([(-1.4, -4.4), (-4.4, -4.8), (-4.4, -6.6), (-1.4, -6.2)], 1.0, 1.09, m, b=.04), left([(-1.4, -4.4), (-4.4, -4.8), (-4.4, -6.6), (-1.4, -6.2)], 1.0, 1.09, m, b=.04), right([(-7.6, -.9), (-13.0, -.9), (-13.0, -2.2), (-10.0, -2.2), (-7.6, -1.8)], 1.0, 1.1, m, b=.04), bar(-14.6, -13.8, .5, b, seg=14)]
    P += [grooves(w.butt, .1, .8, 12, w.wood), straps(w, m, .8, .3)]
    return P


# pistols with a lock
BASE["pistol"] = dict(like="longarm", barrel=28, cal=1.6, breech=1.4, muzzle=1.05, butt="pistol", wide=2.05, low=-3.7, lock_size=.76, lock_len=.62, furn=BRASS, side_plate="flat", bare=.6, side=.3, tail=12, pipes=[14, 23], rod="ash #8a6a44", rod_r=.34, rod_tip="horn", swivels=None, one_hand=True, grip=(-15.4, -6.9), guard=dict(front=3.2, rear=3.6, x0=-.6, x1=-8.0, deep=2.6, wide=1.5), trigger=dict(x=-4.8, l=2.1, wide=.6), tang=dict(l=5.0, wide=1.0),
                      pommel=dict(kind="cap", ears=5.0, l=2.6), fore_sight="stud", fore_x=26, bay=None)
MODELS.update({
    "flintlock pistol": dict(like="pistol", note="British sea service pistol 1700-1830; sailors, pirates"),
    "dragoon pistol": dict(like="pistol", note="Horse pistol 1750-1820", barrel=23, pipes=[14], fore_x=21.6, tail=11, lock_opts=dict(plate="round", bevel=.2)),
    "french pistol": dict(like="pistol", note="French cavalry pistol An XIII 1805-1840; half stock with a brass band", barrel=20.7, half=10.5, tail=11.5, pipes=[], bands=[(9.4, 2.4)], lock_opts=dict(plate="french", cock="ring", pan=BRASS), rod="steel wear=.35", rod_tip="button", rod_r=.28, pommel=dict(kind="cap", ears=0, l=2.4, ring_=True), fore_x=19.4, side_plate="french"),
    "percussion pistol": dict(like="dragoon pistol", note="Cavalry pistol with percussion lock 1840-1870", lock="percussion", lock_opts={}, rod="steel wear=.35", rod_tip="button", rod_r=.28),
    "wheel lock pistol": dict(like="pistol", note="Reiter pistol 1560-1650; cuirassiers", barrel=36, form="octround", breech=1.45, muzzle=.98, lock="wheel", lock_size=.72, lock_opts={}, butt="puffer", pommel=dict(kind="ball", r=2.7, mat="walnut #3a2212 gloss=.3", trim="ivory"), wood="walnut #3a2212 gloss=.3", side_plate=None, pipes=[16, 29], fore_x=34, tail=13, grip=(-14.6, -5.0), guard=dict(front=2.4, rear=3.0, x0=-.6, x1=-8.0, deep=2.4, wide=1.3)),
    "ottoman pistol": dict(like="pistol", note="Kubur of the Balkans and Turkey 1700-1880", barrel=30, form="octround", breech=1.45, muzzle=1.0, bmat="damascus #5d574f", furn="silver wear=.3", lock_opts=dict(plate="round", bevel=.2), wood="walnut #4a2814 gloss=.3", pommel=dict(kind="lemon", r=2.0, mat="silver wear=.3 hammered=.4"), pipes=[], rod=None, tail=None, bands=[(10, 3.0), (22, 2.2)], fore_x=28.5),
    "caucasian pistol": dict(like="pistol", note="Circassian and Georgian pistol with ivory ball 1750-1880; Cossacks", barrel=30, breech=1.25, muzzle=.9, lock="miquelet", lock_size=.62, lock_opts={}, butt="puffer", wide=1.75, low=-3.4, wood="leather #241a16 rough=.6", furn="silver wear=.3 dark=#2a2622", bmat="damascus #5d574f", pommel=dict(kind="ball", r=2.2, mat="ivory"), side_plate=None, guard=False, panels=False, pipes=[], rod=None, tail=None, bands=[(6, 2.4), (24, 3.2)], fore_x=28.6, grip=(-14.4, -5.0), trigger=dict(x=-4.8, l=1.4, wide=.7, curve=.1)),
})
SAME.update({"colt": "colt navy", "peacemaker": "colt army 1873", "webley mk vi": "webley", "nagant": "nagant revolver", "tokarev": "tt-33", "p08": "luger", "c96": "mauser c96", "m1911": "colt 1911", "sea service pistol": "flintlock pistol", "kubur": "ottoman pistol", "horse pistol": "dragoon pistol"})


# ---------------------------------------------------------------- further arms of the roster
def slide_butt(x0, x1, y=2.05, z=-1.5, deep=11.0, r=.38, mat=PARK, toe=-.4, pad=None):
    """wire butt that slides along both sides of the receiver: from x0 (front) back to x1, there a U-shaped shoulder piece deep cm high; toe: its lower end forward or back; pad: material of a sleeve on it"""
    k = 1.5
    A = [(x0, y, z), (x0 - 2, y, z), ((x0 + x1) / 2, y, z), (x1 + 4.4, y, z), (x1 + 2.2, y, z - .1), (x1 + .5, y * .97, z - 1.1), (x1, y * .93, z - 3.2), (x1 + toe * .6, y * .86, z - deep * .6), (x1 + toe, y * .8, z - deep + 1.4), (x1 + toe + .1, y * .62, z - deep + .2), (x1 + toe + .1, y * .3, z - deep)]
    P = A + [(a, -b, c) for a, b, c in A[::-1]]
    p = [pipe(P, r, mat, 10, 110)]
    if pad:
        p += [pipe([(x1, s_ * y * .93, z - 3.2), (x1 + toe * .6, s_ * y * .86, z - deep * .6), (x1 + toe, s_ * y * .8, z - deep + 1.6)], r * 1.45, pad, 10, 12) for s_ in (-1, 1)]
    return join(p)


def frame_butt(P, r=.6, mat=PARK, hinge=None, half=1.0):
    """folding butt of one bent tube in the middle plane: P = closed line of points (x, z); hinge: (x, z) of the joint at the receiver"""
    p = [wire_stock([P], r, mat)]
    if hinge:
        x, z = hinge
        p += [slab([(x - 1.6, z - .9, .4), (x + 1.2, z - 1.1, .2), (x + 1.2, z + 1.1, .2), (x - 1.6, z + .9, .4)], -half, half, mat, b=.18), post((x - .4, half, z), (0, 1, 0), .55, .3, mat, 14), post((x - .4, -half, z), (0, -1, 0), .55, .3, mat, 14)]
    return join(p)


def end_bell(x0, x1, r, mat, z=0.0, lip=.12):
    """turned cap with a rounded rear and a raised rim, closing a receiver tube"""
    return turn([(x0, 0), (x0, r * .7), (x0 + .5, r * .95, S), (x0 + 1.0, r + lip), (x1 - .3, r + lip), (x1, r - .1), (x1, 0)], mat, z=z, seg=28)


SMG = "gunmetal #3b3c3b wear=.45 rough=.5"


@modern("mat-49", "French submachine gun 1949-1979; Algeria, Indochina, Africa", trig=-14.6, post=(-3.6, -7.2), barrel=23, stations=[(0, 1.1), (23, .82)], cal=.9, metal=SMG, fit=SMG, wood=BAKELITE, trig_z=-4.6, grip=(-20.2, -8.6), hold=-3.6, hold_z=-9.0, butt=None, butt_at=(-49.0, 0, -7.0), bay=None,
        frame=[dict(pts=[(1.4, 2.1), (-22.6, 2.1), (-23.4, 1.2, S), (-23.4, -2.4), (1.4, -2.4)], y=1.72, b=.6, soft=True), dict(pts=[(-9.4, -2.2), (-23.2, -2.2), (-23.2, -3.9, .6), (-21.6, -4.8), (-12.0, -4.8), (-9.4, -4.0)], y=1.48, b=.22)])
def _mat49(w):
    m = w.metal
    P = [jacket(1.2, 12.4, 1.72, ring_holes(3.0, 11.0, 2.0, range(0, 360, 60), 1.15, 1.15, True), m, 0, .18, 360, .6), turn([(12.2, .8), (12.2, 1.74), (12.9, 1.74), (13.1, 1.5), (13.1, .8)], m, seg=26), turn([(-.6, 0), (-.6, 1.9), (1.4, 1.9), (1.6, 1.7), (1.6, 0)], m, seg=26),
         slab([(-.2, -2.2), (-7.0, -2.2), (-7.2, -3.4, .4), (-6.8, -4.6), (-6.7, -9.8), (-7.1, -10.6, .3), (-.2, -11.0, .4), (.2, -9.8), (0, -4.0)], -1.42, 1.42, m, b=.32, soft=True), curved_mag(-6.1, -1.0, -10.4, 13.0, 0, .92, BLUED, 1), post((-2.0, 1.4, -3.2), (0, 1, 0), .6, .35, m, 14), post((-2.0, -1.4, -3.2), (0, -1, 0), .6, .35, m, 14),
         pistol_grip(-18.8, -4.6, 9.4, 21, 4.6, 1.5, BAKELITE, "plain"), slab([(-20.8, -5.2, .3), (-22.0, -5.6, .4), (-25.0, -12.0, .4), (-24.0, -12.4, .2)], -.55, .55, m, b=.14), bow_guard(-10.4, -17.0, -4.7, 2.8, 1.3, .24, m, .5, .3), right(R(-8.8, -3.0, -.5, 1.2, .3), 1.7, 1.83, DARK, b=0), right([(-3.0, 1.0), (-8.8, 1.0), (-8.8, 1.9, .2), (-3.0, 1.9, .2)], 1.6, 1.98, m, b=.08),
         left(R(-18.6, -4.4, .5, 1.35, .35), 1.7, 1.83, DARK, b=0), cock_handle(-5.4, .92, 1.7, 1.7, .5, m, 1), foresight(w, 11.4, "ears", m, .7, 1.75), slab([(-21.0, 2.0), (-17.6, 2.0), (-18.0, 2.8, .2), (-20.6, 2.8, .2)], -1.0, 1.0, m, b=.08), slab(R(-19.6, -19.3, 2.7, 3.9, .1), -.7, .7, m, b=.04),
         slide_butt(-3.4, -49.4, 1.98, -1.75, 11.6, .36, m), screws([(-12.6, -3.6), (-21.6, -3.4)], 1.46, m, .38)]
    P += [slab(R(-6.4, -.4, -9.2 + i * .75, -8.9 + i * .75, .1), *sorted((s_ * 1.38, s_ * 1.5)), m, b=.04) for i in range(6) for s_ in (-1, 1)]
    w.marks.update(swivel1=np.array([12.4, 1.7, 0]), swivel2=np.array([-23.4, 1.6, -1.0]))
    return P


@modern("k-50m", "Vietnamese submachine gun 1950-1965, rebuilt from the PPSh", trig=-19.0, post=(-4.9, -8.0), barrel=26.9, stations=[(0, 1.1), (26.9, .85)], cal=.8, metal=SMG, fit=SMG, wood="walnut #6b4226 gloss=.1 wear=.4", trig_z=-4.9, grip=(-24.4, -8.8), hold=-4.4, hold_z=-9.0, butt=None, butt_at=(-52.5, 0, -7.0), bay=None,
        frame=[dict(pts=[(1.6, -.7), (-26.2, -.7), (-26.6, -1.6, S), (-26.2, -4.2, .5), (-14.4, -5.0), (-8.4, -4.6), (1.6, -3.0, .5)], y=1.72, b=.35, soft=True)], fore_sight=dict(kind="blade", h=.8, r=2.0), fore_x=24.6, rear_sight=dict(kind="notch", r=2.2), rear_x=-6.6)
def _k50(w):
    m = w.metal
    P = [jacket(-3.0, 17.4, 2.12, [(x, g, 4.4, 1.15) for x in (4.2, 11.4) for g in (62, -62, 104, -104)], m, .05, .16, 300, .8), turn([(17.2, .7), (17.2, 2.1), (17.8, 2.1), (18.0, 1.8), (18.0, .7)], m, seg=26, z=.05), slab([(23.4, .4), (26.0, .4), (25.4, 2.1), (23.8, 2.1)], -.5, .5, m, b=.1), turn([(23.2, .8), (23.2, 1.2), (26.2, 1.2), (26.2, .8)], m, seg=20),
         shell(-25.6, -2.8, 2.02, -.8, 2.25, m, 2.4), end_bell(-27.0, -25.2, 1.9, m, .1, .1), slab([(-1.6, -3.0), (-7.8, -4.2), (-7.8, -7.0), (-1.8, -7.0)], -1.3, 1.3, m, b=.16), curved_mag(-7.2, -2.4, -6.6, 17.5, 34, .98, m, 2), right(R(-11.0, -4.8, .5, 1.6, .4), 1.9, 2.05, DARK, b=0), cock_handle(-12.4, .9, 1.9, 1.7, .5, "steel wear=.3", hook=True),
         pistol_grip(-23.0, -4.8, 9.4, 18, 4.4, 1.5, w.wood, "flare"), bow_guard(-13.6, -21.6, -4.9, 2.8, 1.4, .26, m, .6, .4), slide_butt(-9.0, -52.8, 2.1, -2.2, 11.4, .36, m), slab(R(-24.0, -22.0, 1.9, 2.5, .2), -.5, .5, m), screws([(-3.6, -2.0), (-24.0, -3.2)], 1.7, m, .42)]
    w.marks.update(swivel1=np.array([16.0, 1.9, -.6]), swivel2=np.array([-26.4, 1.0, -2.0]))
    return P


@modern("madsen m50", "Danish submachine gun 1950 on, Brazilian INA 953; Latin America, Southeast Asia", trig=-15.4, post=(-3.6, -6.8), barrel=19.7, stations=[(0, 1.1), (19.7, .85)], cal=.9, metal=PARK, fit=PARK, trig_z=-4.4, grip=(-20.6, -8.4), hold=-3.6, hold_z=-7.4, butt=None, butt_at=(-53.0, 0, -7.0), bay=None,
        frame=[dict(pts=[(.8, 1.95), (-24.0, 1.95), (-25.0, 1.0, S), (-25.0, -1.9, S), (-24.2, -3.2, S), (-24.0, -5.0, S), (-26.0, -12.4, .9), (-21.8, -13.6, .9), (-19.2, -5.6, 1.0), (-17.8, -4.4), (-8.6, -4.4, .6), (-7.0, -5.4, .3), (-6.6, -9.4, .3), (-.6, -9.4, .3), (-.4, -3.0, .5), (.8, -2.4)], y=1.7, b=.6, soft=True, g=.12)])
def _m50(w):
    m = PARK
    P = [turn([(.6, 0), (.6, 1.9), (1.2, 2.0), (3.4, 2.0), (3.8, 1.7), (3.8, 0)], m, seg=26), knurl(1.3, 3.2, 2.06, m, n=26, depth=.09), turn([(3.8, 1.2), (4.6, 1.2), (5.0, 1.0)], m, seg=22), curved_mag(-5.6, -1.2, -9.2, 14.2, 0, .92, BLUED, 1), slab([(-6.9, -4.8), (-8.4, -5.4, .3), (-8.0, -9.2, .3), (-7.0, -9.0, .2)], -.55, .55, m, b=.14), bow_guard(-9.8, -18.2, -4.4, 2.9, 1.3, .26, m, .4, .2),
         right(R(-7.4, -2.6, -.2, 1.2, .35), 1.66, 1.78, DARK, b=0), left(R(-3.4, -.6, -.4, .6, .3), 1.66, 1.78, DARK, b=0), slab(R(-16.6, -4.0, 1.9, 2.02, .1), -.42, .42, DARK, b=0), slab([(-6.0, 1.9), (-4.0, 1.9), (-4.2, 3.0, .3), (-5.8, 3.0, .3)], -1.0, 1.0, m, b=.15), foresight(w, 16.8, "barley", m, .9), slab([(-22.8, 1.8), (-20.8, 1.8), (-21.0, 3.3, .3), (-22.4, 3.3, .3)], -.8, .8, m, b=.1), slab(R(-22.0, -21.6, 3.1, 3.5), -.12, .12, DARK, b=0),
         frame_butt([(-25.8, -.4), (-30, -.1), (-40, -.9), (-50.4, -1.8), (-52.6, -2.8), (-53.4, -6.0), (-53.0, -11.2), (-51.6, -12.8), (-48, -11.4), (-38, -7.2), (-29, -3.6), (-25.8, -2.4)], .62, m, (-25.0, -1.4), 1.3), tube(path([(-52.9, 0, -3.6), (-53.4, 0, -6.6), (-53.1, 0, -10.8)], 12), .95, 12, "leather #4a2e1c", caps=True), screws([(-14.0, -3.6), (-22.0, -10.6)], 1.68, m, .4)]
    P += [slab([(-22.8, -5.4), (-20.4, -5.6), (-22.6, -12.4, .5), (-25.0, -11.6, .5)], *sorted((s_ * 1.5, s_ * 1.84)), w.get("plates", BAKELITE), b=.2, soft=True) for s_ in (-1, 1)]
    w.marks.update(swivel1=np.array([4.2, 1.2, -.4]), swivel2=np.array([-25.0, 1.4, -1.0]))
    return P


@modern("swedish k", "Carl Gustaf m/45 1945 on, Egyptian Port Said; American special forces in Vietnam", trig=-17.4, post=(-3.7, -6.8), barrel=21.3, stations=[(0, 1.1), (21.3, .85)], cal=.9, metal="gunmetal #434a44 wear=.4 rough=.55", fit="gunmetal #434a44 wear=.4 rough=.55", wood="walnut #5b3a22 gloss=.12", trig_z=-4.2, grip=(-22.8, -8.2), hold=-3.6, hold_z=-7.0, butt=None, butt_at=(-55.4, 0, -6.0), bay=None, tubes=[(-27.4, 1.4, 1.92, 0)],
        frame=[dict(pts=[(-9.8, -1.2), (-25.6, -1.2), (-25.6, -3.4, .6), (-24.0, -4.4), (-12.0, -4.4), (-9.8, -3.4)], y=1.28, b=.2)])
def _m45(w):
    m = w.metal
    P = [jacket(1.2, 17.8, 1.96, ring_holes(4.4, 15.4, 3.6, range(0, 360, 90), 2.3, 1.7, True), m, 0, .18, 360, .6), turn([(17.6, .8), (17.6, 2.0), (18.6, 2.0), (18.8, 1.8), (18.8, .8)], m, seg=28), turn([(.4, 0), (.4, 2.1), (2.4, 2.1), (2.6, 1.9), (2.6, 0)], m, seg=28), end_bell(-28.6, -26.6, 1.9, m), slab([(-.4, -1.4), (-7.0, -1.4), (-6.6, -9.6), (-.8, -9.6)], -1.3, 1.3, m, b=.2), slab([(-.2, -1.6), (-7.2, -1.6), (-7.0, -3.6, .4), (-.4, -3.6, .4)], -1.55, 1.55, m, b=.2), curved_mag(-6.0, -1.4, -9.4, 15.0, 0, .95, BLUED, 1),
         pistol_grip(-21.2, -4.2, 9.4, 16, 4.6, 1.5, w.wood, "flare"), bow_guard(-12.2, -20.0, -4.3, 2.8, 1.3, .24, m, .5, .3), side_slot(-23.0, -8.0, .5, 1.93, .85), cock_handle(-10.6, .55, 1.7, 2.2, .46, "steel wear=.3", hook=True), right(R(-7.4, -2.4, -.6, 1.2, .35), 1.74, 1.98, DARK, b=0), foresight(w, 16.4, "ears", m, .7, 2.0), slab([(-11.8, 1.7), (-9.4, 1.7), (-9.6, 2.8, .3), (-11.4, 2.8, .3)], -.9, .9, m, b=.1), slab(R(-10.8, -10.5, 2.7, 3.7, .1), -.65, .65, m, b=.04),
         frame_butt([(-27.6, -2.0), (-32, -1.4), (-42, -1.6), (-52.6, -2.0), (-54.8, -2.8), (-55.6, -5.6), (-55.4, -12.0), (-54.0, -13.4), (-51, -12.8), (-40, -9.6), (-30, -6.8), (-26.4, -5.6)], .58, m, (-27.0, -2.2), 1.2), slab([(-25.0, -4.0), (-27.4, -4.6, .3), (-27.4, -6.4, .3), (-25.2, -5.6, .3)], -.8, .8, m, b=.18), tube(path([(-33, 0, -1.35), (-42, 0, -1.6), (-51, 0, -1.95)], 12), .85, 12, "rubber #1f1f1f rough=.6", caps=True)]
    w.marks.update(swivel1=np.array([18.0, 1.6, -1.0]), swivel2=np.array([-28.4, 0, -.6]))
    return P


@modern("sterling", "British submachine gun L2A3 1953 on; India, Nigeria, Ghana, Malaysia, Canada", trig=-13.6, barrel=19.6, stations=[(0, 1.1), (19.6, .85)], cal=.9, metal="gunmetal #2f3131 wear=.3 rough=.62", fit="gunmetal #2f3131 wear=.3 rough=.62", wood=BLACK, trig_z=-4.2, grip=(-19.0, -8.2), hold=9.0, hold_z=-2.0, zone=(6.5, 12.0), butt=None, butt_at=(-49.0, 0, -6.0), bay="no4", tubes=[(-27.0, 2.6, 1.95, 0)],
        frame=[dict(pts=[(-9.0, -1.2), (-22.6, -1.2), (-22.6, -3.2, .6), (-20.6, -4.4), (-11.0, -4.4), (-9.0, -3.4)], y=1.2, b=.2)])
def _sterling(w):
    m = w.metal
    P = [jacket(2.4, 19.6, 1.98, ring_holes(4.2, 17.4, 2.2, range(0, 360, 45), 1.15, 1.15, True), m, 0, .18, 360, .55), turn([(19.4, .8), (19.4, 1.98), (20.4, 1.98), (20.6, 1.8), (20.6, .8)], m, seg=28), end_bell(-28.8, -26.4, 1.92, m), slab(R(-5.2, -.2, -1.45, 1.45, .3), 1.4, 5.0, m, b=.2), curved_mag(-4.6, -.9, -4.6, 18.4, 30, .98, BLUED, 2).rot("x", 90), right(R(-6.2, -.8, -.4, 1.3, .35), 1.72, 1.99, DARK, b=0),
         pistol_grip(-17.8, -4.2, 9.2, 14, 4.6, 1.5, BLACK, "m16"), bow_guard(-10.4, -16.4, -4.3, 2.8, 1.2, .24, m, .4, .3), side_slot(-22.0, -7.0, .9, 1.88, .8), cock_handle(-8.6, 1.0, 1.6, 2.2, .46, m), foresight(w, 17.4, "ears", m, .8, 2.0), slab([(-23.6, 1.7), (-20.6, 1.7), (-21.0, 2.7, .3), (-23.2, 2.7, .3)], -1.1, 1.1, m, b=.12), slab([(-22.4, 2.5), (-22.0, 2.5), (-22.0, 3.7, .2), (-22.4, 3.7, .2)], -.7, .7, m, b=.05), slab([(18.0, -1.7), (20.4, -1.7), (20.4, -2.9, .3), (18.4, -2.9, .3)], -.7, .7, m, b=.1), slab([(1.6, 1.8), (.4, 1.8), (.4, 2.6, .3), (1.6, 2.4, .3)], -.5, .5, m, b=.08)]
    for s_ in (-1, 1):                                          # triangular folding butt
        P += [strap([(-26.6, s_ * .9, .8), (-36, s_ * .85, -.2), (-47.4, s_ * .8, -1.4)], .3, 1.1, m, 12), strap([(-26.8, s_ * .7, -1.6), (-36, s_ * .7, -5.4), (-47.2, s_ * .7, -10.0)], .3, 1.0, m, 12)]
    P += [slab([(-46.6, -.6, .5), (-48.4, -.8, .5), (-49.4, -6.0, S), (-49.0, -11.6, .5), (-47.4, -11.4, .5), (-48.0, -6.0, S)], -1.6, 1.6, m, b=.25, soft=True), post((-27.0, .0, 1.2), (0, 0, 1), .8, .9, m, 16), slab([(-28.2, 1.3, .3), (-25.8, 1.3, .3), (-25.8, -2.2, .3), (-28.2, -2.2, .3)], -1.15, 1.15, m, b=.2), bar(-37.0, -35.8, .3, m).rot("z", 90, (-36.4, 0, 0)).scale((1, 3.2, 1), (0, 0, 0)).move(0, 0, -5.4)]
    w.marks.update(swivel1=np.array([19.6, 1.8, -.6]), swivel2=np.array([-27.4, 1.7, -1.0]))
    return P


@modern("owen", "Australian submachine gun 1942-1965; Malaya, Korea, New Zealand", trig=-15.0, post=(5.6, -6.6), barrel=24.7, stations=[(0, 1.5), (8, 1.4), (8.1, 1.05), (22, .95)], cal=.9, metal="gunmetal #54583f wear=.35 rough=.7", fit="gunmetal #54583f wear=.35 rough=.7", wood="walnut #6b4226 gloss=.1 wear=.4", trig_z=-4.4, grip=(-21.4, -8.2), hold=5.6, hold_z=-6.6, bay=None, butt_plate=dict(tang=1.5),
        butt=[(-56.0, -.6, -55.4, -13.6, 2.1, 2.8, 2.6, .06), (-54, -.5, -53, -12.8, 2.1, 2.7, 2.5, .08), (-46, -.6, -45, -9.8, 1.95, 2.6, 2.4, .08), (-37, -.8, -36.4, -6.6, 1.75, 2.8, 2.6, .04), (-29.0, -.9, -29.0, -4.0, 1.5, 3.4, 3.2)], tubes=[(-27.0, 2.6, 2.05, 0)],
        frame=[dict(pts=[(3.4, -1.4), (-31.0, -1.0), (-31.4, -3.8, .4), (-24.6, -4.4), (-12.0, -4.6), (-8.0, -3.2, .8), (3.4, -3.0, .4)], y=1.1, b=.2)])
def _owen(w):
    m = w.metal
    P = [end_bell(-28.4, -26.4, 2.0, m), slab([(-.2, 1.4), (-5.6, 1.4), (-5.6, 5.2, .3), (-.2, 5.2, .3)], -1.4, 1.4, m, b=.2), curved_mag(-5.0, -.9, -4.8, 21.0, 0, 1.0, BLUED, 2).scale((1, 1, -1)), pistol_grip(5.2, -2.6, 9.0, -4, 4.4, 1.5, w.wood, "flare"), pistol_grip(-20.4, -4.4, 9.4, 14, 4.6, 1.5, w.wood, "flare"), bow_guard(-10.4, -19.0, -4.5, 3.0, 1.3, .26, m, .5, .3), muzzle(21.6, "slots", 1.2, m), foresight(w, 20.0, "blade", m, 1.0), foresight(w, -22.0, "ears", m, .8, 2.05),
         side_slot(-24.0, -8.0, .3, 2.0, .8, sides=(-1,)), cock_handle(-24.6, .3, 1.8, 1.8, .5, "steel wear=.3"), turn([(1.4, 1.5), (1.4, 2.3), (2.8, 2.3), (3.0, 2.0), (3.0, 1.3)], m, seg=28)] + [turn([(x, 1.3), (x, 1.75), (x + .32, 1.75), (x + .32, 1.3)], m, seg=26, b=.03) for x in np.arange(3.6, 8.0, .8)]
    if w.get("blotches", True):                                 # jungle camouflage of the war years
        P += [slab([(x + math.cos(a) * l * (1 + .25 * math.sin(3 * a + x)), z + math.sin(a) * h, S) for a in np.linspace(0, 2 * np.pi, 10)[:-1]], *sorted((s_ * 1.0, s_ * 1.13)), "paint #a08a3c wear=.35 rough=.7", b=.02) for x, z, l, h, s_ in ((-27.5, -2.4, 2.2, .9, 1), (-9.8, -3.0, 1.6, .7, 1), (-2, -2.2, 2.6, .55, 1), (-26, -2.6, 2.4, .8, -1), (-6, -2.3, 2.6, .5, -1))]
    w.marks.update(swivel1=np.array([3.0, 1.9, -1.0]), swivel2=np.array([-48.0, 0, -11.2]))
    return P


@modern("m3", "American grease gun 1942-1960; Philippines, China, South Korea", trig=-15.8, post=(-4.2, -7.4), barrel=20.3, stations=[(0, 1.2), (20.3, .95)], cal=1.15, metal=PARK, fit=PARK, trig_z=-4.8, grip=(-21.0, -8.8), hold=-4.2, hold_z=-7.6, butt=None, butt_at=(-55.0, 0, -7.0), bay=None, tubes=[(-25.4, .8, 2.3, 0)],
        frame=[dict(pts=[(-1.0, -1.4), (-23.8, -1.4), (-24.0, -3.6, .7), (-22.4, -4.8), (-10.6, -4.8), (-9.0, -4.0, .5), (-1.0, -4.0)], y=1.4, b=.3, soft=True)])
def _m3(w):
    m = PARK
    P = [turn([(.6, 0), (.6, 2.36), (1.0, 2.5), (3.6, 2.5), (4.4, 2.1, S), (4.8, 1.5), (4.8, 0)], m, seg=32), knurl(1.2, 3.4, 2.56, m, n=32, depth=.1), end_bell(-26.4, -24.8, 2.28, m, 0, .1), slab([(-1.4, -3.8), (-7.6, -3.8), (-7.4, -9.0), (-1.6, -9.0)], -1.75, 1.75, m, b=.25), slab([(-1.2, -8.2), (-7.8, -8.2), (-7.8, -9.4), (-1.2, -9.4)], -1.9, 1.9, m, b=.15), curved_mag(-6.8, -2.2, -9.2, 15.8, 0, 1.18, BLUED, 1),
         pistol_grip(-19.6, -4.6, 9.8, 14, 4.8, 1.45, m, "plain"), bow_guard(-10.8, -18.4, -4.8, 2.9, 1.1, .3, m, .4, .3), right(R(-10.8, -3.6, .2, 2.1, .5), 1.2, 2.2, DARK, b=0), shell(-11.4, -3.2, 2.42, .7, 2.52, m, 2.0, end=.1), slab(R(-11.0, -3.4, 2.35, 2.75, .2), -.35, .35, m, b=.08), foresight(w, 16.6, "blade", m, .9), slab([(-22.0, 2.1), (-20.6, 2.1), (-20.8, 3.4, .5), (-21.8, 3.4, .5)], -.8, .8, m, b=.1), slab(R(-21.6, -21.2, 2.9, 3.2), -.18, .18, DARK, b=0),
         slide_butt(-14.0, -55.2, 1.75, -2.2, 10.6, .42, m)] + [right([(-14.4, -2.6, S), (-13.0, -2.0, S), (-11.4, -2.8, S), (-13.0, -3.4, S)], 1.3, 1.75, m, b=.1)]
    w.marks.update(swivel1=np.array([4.6, 1.8, 0]), swivel2=np.array([-26.0, 1.5, -.6]))
    return P


@modern("trench gun", "Winchester 1897 pump shotgun with heat shield 1917-1945; without it: heat=False", trig=-13.4, barrel=51, form="taper", breech=1.42, muzzle=1.14, cal=1.85, butt="lever", joint=(-16.4, -1.7, -5.7, 1.6, 3), metal=BLUED, fit=BLUED, wood="walnut #6b4226 gloss=.12 wear=.35", trig_z=-5.0, hold=19.0, hold_z=-4.4, zone=(15, 24), rear_swivel=-42, bay="enfield", upper_tang=(-24, -15.4),
        frame=[dict(pts=[(.6, 1.5), (-9.4, 1.5), (-11.2, 1.0, S), (-12.8, -.9, S), (-14.4, -1.55, S), (-16.6, -1.75), (-16.8, -5.8), (-12.6, -5.2), (-9.6, -4.9), (.6, -4.7)], y=1.56, b=.24, soft=True)], tubes=[(.4, 39.0, 1.3, -2.85)], fore_sight=dict(kind="barley", h=.4),
        fore=[(11.4, -1.6, 11.4, -4.2, 1.5, 2.1, 2.1), (12.6, -1.2, 12.6, -4.75, 2.05, 2.1, 2.1), (25.6, -1.2, 25.6, -4.75, 2.05, 2.1, 2.1), (27.0, -1.6, 27.0, -4.2, 1.5, 2.1, 2.1)])
def _trench(w):
    m = BLUED
    P = [hammer_spur(-11.4, -1.2, m, .82, .36, 0), bow_guard(-9.6, -16.0, -5.2, 2.9, 1.4, .28, m, .8, 3.0, -5.5), right(R(-8.0, -1.4, -.4, 1.1, .3), 1.45, 1.6, DARK, b=0), right(R(-7.6, -1.8, -.2, .9, .3), 1.5, 1.64, "steel wear=.3", b=.05), left(R(.2, 13.0, -2.9, -2.0, .2), 1.35, 1.62, m, b=.05), turn([(38.6, 0), (38.6, 1.42), (40.2, 1.42), (40.6, 1.1), (40.6, 0)], m, z=-2.85, seg=22), join([turn([(x, 1.9), (x, 2.12), (x + .3, 2.12), (x + .3, 1.9)], w.wood, seg=26, b=.05, z=-2.98).scale((1, .985, .86), (0, 0, -2.98)) for x in np.arange(14.0, 25.0, .75)]), screws([(-1.4, -3.9), (-8.6, -4.2), (-15.4, -3.0)], 1.58, m, .4)]
    if w.get("heat", True):
        P += [jacket(2.0, 40.0, 1.78, [(x, g, 1.5, .62) for i, x in enumerate(np.arange(4.4, 38.0, 2.4)) for g in ((-48, 0, 48) if i % 2 else (-72, -24, 24, 72))], m, .1, .14, 200, .7), slab(R(40.0, 44.4, -4.3, 1.9, .5), -1.75, 1.75, m, b=.35, soft=True), slab([(41.0, -4.2), (46.6, -4.2), (46.6, -5.1, .2), (41.0, -5.1, .2)], -.6, .6, m, b=.1), bar(40.4, 41.2, 1.9, m, z=.1), swivel((42.6, 0, -5.0), 3.8, 2.0, mat=m)] + [band(w, x - .55, x + .55, m, .3) for x in (30.2,)]
    w.marks["swivel1"] = np.array([42.6, 0, -6.8]) if w.get("heat", True) else np.array([39.6, 0, -4.6])
    return P


def _twin_locks(w):
    """two percussion locks, the left one mirrored, for a double gun whose barrels lie d from the middle"""
    d = w.get("double")
    p = percussion(w, w.get("lock_mat", "engraved #6a635b"), scale=w.get("lock_size", .84), out=w.get("wide", 2.7) - d + .16, bolster=w.barrel.mat, cocked=w.get("cocked", False)).move(0, -d, 0)
    return [p, p.mirror()]


MODELS["double percussion gun"] = dict(like="frame", note="Double-barrelled percussion gun 1830-1870; hunters, settlers, the Maori tupara", barrel=76, trig=-6.4, form="octround", flats=9, breech=1.42, muzzle=1.06, cal=1.75, double=1.2, metal=IRON, bmat="damascus #5a5049", fit=IRON, butt="straight", wood="walnut #5f3a20 gloss=.3 wear=.35", whole=True, trig_z=-4.9, hold=20, butt_plate=dict(tang=5, mat=IRON), rear_swivel=None,
    fore=[(-10.4, -1.7, -10.4, -6.3, 1.95, 2.5, 2.4), (-6.4, -.8, -6.4, -5.4, 2.45, 3.4, 2.6), (-1.0, -.1, -1.0, -4.6, 2.75, 5, 2.7), (5, -.1, 5, -4.0, 2.75, 5, 2.6), (9, -.1, 9, -3.6, 2.55, 5, 2.6), (15, -.15, 15, -3.1, 2.45, 5, 2.5), (24.5, -.2, 24.5, -2.5, 2.3, 5, 2.4)],
    parts=[_twin_locks, lambda w: guard(w, x0=-1.6, x1=-13.2, deep=3.2, front=4, rear=7, mat=IRON, wide=1.5, finial="acorn"), lambda w: trigger(w, -8.6, 2.2, IRON, .3, .6, -5.0), lambda w: _wood_cap(w, 23.4, 24.7, IRON), lambda w: join([key(w, 17.0, IRON, "silver")]), lambda w: slab([(0, .1), (.6, .1), (.6, 1.2, S), (-1.6, 1.4, S), (-9.6, -.6), (-9.6, -1.4)], -.7, .7, IRON, b=.12), lambda w: turn([(25, .0), (25, .42), (73, .4), (73.2, .55), (75.6, .6), (75.6, 0)], "ash #5b3c22", z=-1.35, seg=12), lambda w: join([slab(R(x - 1.2, x + 1.2, -1.95, -.3, .3), -.62, .62, IRON, b=.15, soft=True) for x in (34, 58)])], fore_sight=dict(kind="stud", h=.3))

MODELS["type 100"] = dict(like="mp18", note="Japanese submachine gun 1942-1945, paratroopers", trig=-18.0, barrel=23, mag="curved", wood="walnut #7a4e2a gloss=.1 wear=.35", thick=.95, bay="arisaka", extra=[lambda w: muzzle(21.0, "comp", 1.05, BLUED), lambda w: bar(3.0, 21.4, .42, BLUED, z=-2.4, seg=12), lambda w: join([slab(R(x - .7, x + .7, -2.8, -1.6, .2), -.5, .5, BLUED, b=.1) for x in (8.0, 20.6)])])
FRAME_K = [dict(pts=[(2.2, 3.5), (-30.0, 3.5), (-31.2, 2.8), (-31.2, -1.9), (2.2, -1.9)], y=1.52, b=.4, soft=True), dict(pts=[(-11.0, -1.6), (-27.4, -1.6), (-27.0, -4.0, S), (-22.6, -5.0), (-15.0, -5.0), (-11.0, -4.4)], y=1.36, b=.2), dict(pts=[(-1.8, -1.7), (-10.8, -1.7), (-10.8, -4.6), (-2.0, -4.6)], y=1.55, b=.12)]
MODELS.update({
    # flint, match, miquelet
    "doglock musket": dict(like="matchlock musket", note="English lock with a dog catch 1640-1690, New Model Army firelocks", lock="flint", lock_opts=dict(plate="round", cock="ring", dog=True, rainproof=False), lock_size=1.0, wood="walnut #6a4527 gloss=.05 wear=.4", rear_sight=None),
    "wall gun": dict(like="brown bess", note="Rampart gun or amusette on a swivel, 1690-1810; also for ships", barrel=137, cal=2.6, breech=2.6, muzzle=1.75, wide=3.3, low=-5.9, lock_size=1.25, thick=1.18, tall=1.08, pipes=[36, 70, 104], swivels=None, bay=None, bare=8, extra=[lambda w: yoke(w, 46.0)]),
    "jazayer": dict(like="persian rifle", note="Heavy long musket of Nader Shah's jazayerchis, 1725-1800", barrel=136, cal=2.3, breech=2.35, muzzle=1.6, wide=2.75, low=-5.4, lock_size=1.12, thick=1.15, tall=1.08, bands=[(20, 2.0), (42, 2.0), (64, 2.0), (86, 2.0), (108, 2.0), (126, 2.0)], bare=6),
    "trabuco": dict(like="blunderbuss", note="Spanish blunderbuss with miquelet lock, guerrilleros and bandits", lock="miquelet", lock_opts={}, bmat="steel #77706a wear=.4", barrel=44, cal=2.7, breech=1.85, muzzle=2.3, bare=16, tail=17, pipes=[19], side_plate="cups", cap=None, panels=False, tall=.86, wood="walnut #5b3821 gloss=.12"),
    "stutzen": dict(like="jaeger", note="Tyrolean and Austrian target rifle 1800-1870", barrel=70, breech=1.65, muzzle=1.5, lock="percussion", lock_opts=dict(bolster=IRON), cheek=dict(h=1.15), patch=None, triggers=2, half=30, pipes=[42, 58], keys=[14, 25], cap=True, bare=1, bmat="blued #41342d wear=.3", wood="walnut #54331d gloss=.3", rear_sight="leaf", rear_x=20),
    "hetkari": dict(like="istinggar", note="Matchlock of the Konkan and the Marathas with a down-curved butt", wood="walnut #4a2817 gloss=.25", furn=BRASS, barrel=112, bands=[(24, 1.8), (48, 1.8), (72, 1.8), (94, 1.8)], bare=9),
    "myltyk": dict(like="tibetan matchlock", note="Kazakh, Uzbek and Turkmen matchlock with a horn-tipped fork rest", barrel=112, breech=1.75, muzzle=1.25, form="oct", butt="caucasian", pull=31, thick=1.1, wood="oldwood #5e3d24", furn="silver wear=.4", bands=[(20, 2.2), (42, 2.2), (64, 2.2), (86, 2.2)], rest=70, decor=None, bmat="steel #6c645b wear=.4"),
    "abyssinian matchlock": dict(like="omani matchlock", note="Matchlock of Ethiopia and the Red Sea, bound with hide", barrel=112, butt="caucasian", pull=32, bmat="steel #6c645b wear=.4", wood="oldwood #54341f", furn="hide #b48a5a", bands=[(17, 2.6), (34, 2.6), (51, 2.6), (68, 2.6), (85, 2.6), (102, 2.6)], decor="hide"),
    "jingal": dict(like="chinese matchlock", note="Heavy Chinese gun for two men, 1600-1900", barrel=172, cal=2.4, breech=2.7, muzzle=1.75, wide=3.1, low=-6.2, thick=1.35, tall=1.3, wrist=1.25, pull=22, bands=[(26, 2.2), (60, 2.2), (94, 2.2), (128, 2.2)], bare=16, hold=48, lock_size=1.2, extra=[lambda w: yoke(w, 62.0)]),
    # breech loaders
    "vetterli": dict(like="single", note="Italian Vetterli-Vitali and Swiss rifle 1869-1896; Ethiopia, Eritrea", barrel=86, magazine=[dict(P=[(-3.2, -4.4), (-12.8, -4.8), (-12.6, -8.7, .4), (-3.8, -8.5, .4)], half=1.3, mat=IRON)], guard=dict(floor=None, x0=-12.6), handle=dict(l=6.6, knob=1.05), wood="walnut #6b4327 gloss=.1 wear=.35", handguard=[], bands=[(30, 1.6, dict(screw=True)), (58, 1.6, dict(screw=True, swivel=True))]),
    "murata": dict(like="single", note="Japanese rifle 1880-1898", barrel=82, wood="walnut #7a4e2a gloss=.1", bay="arisaka"),
    "mauser 1889": dict(like="bolt", note="Belgian Mauser, Ottoman 1890 and Argentine 1891; Congo", barrel=77.9, trig=-17, stations=[(0, 1.6), (2, 1.55), (71, 1.3), (71.4, 1.3), (73.6, 1.24), (73.7, .8), (77.9, .78)], action_opts=dict(claw=False), butt="service", handle=dict(l=6.6, knob=1.0), handguard=[], magazine=[dict(P=[(-3.2, -4.4), (-13.0, -4.8), (-12.8, -8.0, .6), (-6.0, -10.0, .8)], half=1.05)], guard=dict(floor=None, x0=-12.4), rear_sight="tangent", rear_x=6, bands=[(38, 1.6, dict(swivel=True, spring=True))], bare=9, wood="walnut #6b4327 gloss=.12", bay="mauser"),
    "dutch mannlicher": dict(like="bolt", note="Dutch and Indies M95 rifle, Romanian M93, Greek 1903", barrel=79, trig=-17.2, form="taper", breech=1.6, muzzle=.82, action="commission", action_opts=dict(hx=-9.2), butt="service", handle=dict(l=6.4, knob=.95), handguard=[(13.5, 38)], rear_sight="tangent", rear_x=5, magazine=[dict(P=[(-2.6, -4.4), (-13.2, -4.8), (-13.0, -8.0, .5), (-6.2, -9.8, .9), (-4.0, -8.8, .5)], half=1.05)], guard=dict(floor=None, x0=-1.6), bands=[(36, 1.6, dict(swivel=True, spring=True))], bare=8, wood="walnut #70492b gloss=.1"),
    "kar 98a": dict(like="gewehr 98", note="German short rifle 1908-1918: stormtroopers, artillery, cavalry", barrel=59, handle=dict(down=64, l=6.6, sweep=.7), handguard=[(12.6, 51)], bands=[(30, 1.5, dict(swivel=True, spring=True))], bare=5.5, rear_sight="tangent", rear_x=5, rod=None),
    "mas 36": dict(like="bolt", note="French rifle 1936-1965; Indochina, Algeria, Africa", barrel=57.5, trig=-15.4, form="taper", breech=1.55, muzzle=.85, action="springfield", action_opts=dict(safety=None), butt="service", thick=1.02, metal=PARK, fit=PARK, wood="walnut #74492a gloss=.08 wear=.35", handle=dict(down=62, l=6.4, sweep=-2.4), two_piece=(-.6, -16.0), rail=-.3, fore_deep=1.9, side=.66, low=-5.2, fore_low=-5.2, tang=False,
                   socket=dict(pts=[(.2, -.4), (-13.0, -.7), (-15.6, -1.7), (-17.0, -2.4, .3), (-17.0, -6.6, .3), (-13.8, -6.4), (-9, -5.8), (.2, -5.5)], y0=-1.95, y1=1.95), handguard=[(.6, 50.5)], rear_sight=None, guard=dict(floor=(-11.4, -2.0), x0=-1), bands=[(23, 1.8, dict(swivel=True))], nose="lug", bare=5.4, rod=None, bay=None, extra=[lambda w: aperture(w, -12.4, 1.5, True, PARK)]),
    "winchester 1894": dict(like="winchester carbine", note="Smokeless carbine; Mexico, Pacific coast, hunters", cal=.85, bmat=BLUED, metal=BLUED, wood="walnut #6b4226 gloss=.15 wear=.4",
                            frame=[dict(pts=[(.4, 1.45), (-3.0, 1.45), (-3.4, 1.1), (-10.6, 1.1), (-12.0, 1.35, .3), (-13.4, -.6, S), (-15.0, -1.6, S), (-17.0, -2.05), (-17.0, -6.0), (-12.0, -5.7), (-9.4, -5.3), (-8.6, -4.7), (.4, -4.4)], y=1.52, b=.18, soft=True), dict(pts=[(-3.0, .4), (-12.4, .4), (-12.4, 1.55), (-3.0, 1.55)], y=.72, b=.14, mat="steel wear=.3")]),
    # self-loading
    "cetme": dict(like="g3", note="Spanish rifle Modelo B 1958 on: G3 with wood and steel fore-end", wood="walnut #6b4226 gloss=.1 wear=.35", guard_mat=PARK, frame=FRAME_K, butt_plate=dict(tang=0, mat=PARK, t=.3), plate_mat=PARK, extra=[lambda w: bipod(33.6, -1.9, 22, 18, 88, PARK)]),
    "aks": dict(like="ak", note="AKS-47 with folding butt 1950 on, Type 56-1; paratroopers, special forces", butt=None, butt_at=(-49.6, 0, -8.0), folder=True),
    "l1a1": dict(like="fal", note="British SLR 1954 on; Australia, New Zealand, India, Malaya", wood="walnut #70482a gloss=.12", grip_mat=BLACK),
    "stg 58": dict(like="fal", note="Austrian FAL 1958 on with steel fore-end and bipod", fore_wood=PARK, wood=BLACK, extra=[lambda w: bipod(29.0, -1.6, 24, 20, 88, PARK)]),
    "colt commando": dict(like="m16", note="Short M16 (CAR-15, XM177) of American special forces 1965 on", barrel=26, stations=[(0, 1.2), (4, 1.0), (4.1, .8), (25.6, .74)], cut=14.0, butt=None, butt_at=(-46.8, 0, -5.0), fore_x=20.2, hold=12.0, zone=(8, 14), tubes=[(16.0, 19.6, .3, 1.9)], fore=[(2.4, 2.9, 2.4, -3.1, 2.75, 2.3, 3.2, .24), (4, 3.0, 4, -3.3, 2.85, 2.3, 3.2, .24), (17.2, 2.6, 17.2, -2.35, 2.05, 2.3, 3.0, .22)],
                          frame=MODELS["m16"]["frame"][:3] + [dict(MODELS["m16"]["frame"][3], pts=[(q[0] - 14.0, *q[1:]) for q in MODELS["m16"]["frame"][3]["pts"]], holes=[[(q[0] - 14.0, *q[1:]) for q in h] for h in MODELS["m16"]["frame"][3]["holes"]])]),
})
SAME.update({"tupara": "double percussion gun", "amusette": "wall gun", "rampart gun": "wall gun", "ina 953": "madsen m50", "m/45": "swedish k", "port said": "swedish k", "grease gun": "m3", "winchester 1897": "trench gun", "thompson m1": "thompson m1a1", "type 56-1": "aks", "akms": "aks", "xm177": "colt commando", "l2a3": "sterling", "slr": "l1a1", "r1": "fal", "g1": "fal", "mannlicher m95": "dutch mannlicher", "vetterli-vitali": "vetterli", "firelock": "doglock musket", "tyrolean rifle": "stutzen"})


def yoke(w, x, mat=IRON, pin=9.0):
    """swivel fork of wall guns and jingals: two cheeks at the stock and a pin below"""
    G = w.girth(x)
    y, z = G[:, 0].max() + .25, (G[:, 1].min() + G[:, 1].max()) / 2
    lo = G[:, 1].min() - 1.6
    p = [strap([(x, s_ * y, z + .8), (x, s_ * (y + .1), z - .6), (x, s_ * y * .95, lo + .6), (x, s_ * y * .55, lo - .5), (x, 0, lo - .8)], 1.9, .5, mat, 18, side=(1, 0, 0)) for s_ in (-1, 1)]
    p += [post((x, s_ * (y - .2), z), (0, s_, 0), .9, .75, mat, 18) for s_ in (-1, 1)]
    return join(p + [turn([(0, 0), (0, 1.3), (1.0, 1.2, S), (1.6, .8), (pin, .7), (pin + .2, .5), (pin + .2, 0)], mat, seg=18).rot("y", 90).move(x, 0, lo - .4)])


# ---------------------------------------------------------------- in the hands of a figure
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _quats(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


@functools.lru_cache(64)
def _tracks(anim):
    """{bone: local matrices (frames, 4, 4)} of a game animation"""
    import civrig, gr2
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    n = max(1, int(round(a["Duration"] * civrig.FPS)))
    t, ts, out = np.arange(n + 1) / civrig.FPS, a["TimeStep"], {}
    for k in a["TrackGroups"][0]["TransformTracks"]:
        q = gr2.sample(civrig.fix(k["OrientationCurve"], ts), t, 4, (0, 0, 0, 1), quat=True)
        s = gr2.sample(civrig.fix(k["ScaleShearCurve"], ts), t, 9, (1, 0, 0, 0, 1, 0, 0, 0, 1))
        m = np.zeros((n + 1, 4, 4))
        m[:, 3, 3] = 1
        m[:, :3, 3] = gr2.sample(civrig.fix(k["PositionCurve"], ts), t, 3, (0, 0, 0))
        m[:, :3, :3] = _quats(q / np.linalg.norm(q, axis=1, keepdims=True)) @ np.swapaxes(s.reshape(-1, 3, 3), 1, 2)
        out[k["Name"]] = m
    return out


def _smooth(w, k=2):
    """evens a row of weights over time"""
    for _ in range(k):
        q = np.concatenate([w[:1], w, w[-1:]])
        w = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return w


def _ramp(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _blend(A, B, w):
    """from A to B (sets of 4x4) by w (one number per frame); rotations stay rotations"""
    M = A + (B - A) * np.asarray(w, float)[:, None, None]
    u, _, v = np.linalg.svd(M[:, :3, :3])
    M[:, :3, :3] = u @ v
    return M


class Moves:
    """a figure during one game animation: s.W[bone number] are world matrices (frames, 4, 4); put() changes a bone, its children follow; bake() writes the keys"""

    def __init__(s, f, anim):
        s.f, s.names, s.par = f, list(f.names), list(f.sk["parent"])
        T = _tracks(anim)
        old, W = np.array(f.sk["local"], float), np.array(f.sk["world"], float)
        s.new = np.stack([W[i] if p < 0 else np.linalg.inv(W[p]) @ W[i] for i, p in enumerate(s.par)])
        s.n = max(len(m) for m in T.values())
        s.L = np.stack([np.repeat(s.new[i][None], s.n, 0) if b not in T else s.new[i] @ np.linalg.inv(old[i]) @ T[b] for i, b in enumerate(s.names)])
        s.keys = set()
        s.walk()

    def walk(s):
        s.W = np.zeros_like(s.L)
        for i, p in enumerate(s.par):
            s.W[i] = s.L[i] if p < 0 else s.W[p] @ s.L[i]

    def ix(s, b):
        return s.names.index(b)

    def put(s, b, W):
        i = s.ix(b)
        s.L[i] = np.linalg.inv(s.W[s.par[i]]) @ W
        s.keys.add(b)
        s.walk()

    def fist(s, side):
        """middle of the ring that the closed fingers make, (frames, 3)"""
        out = []
        for k in "23":
            A, B = s.W[s.ix(side + "Finger%s1" % k)], s.W[s.ix(side + "Finger%s2" % k)]
            a, b = A[:, :3, 3], B[:, :3, 3]
            c = b + B[:, :3, 0] * np.linalg.norm(b - a, axis=1, keepdims=True) * .95
            u, v = a - c, b - c                                     # circle through three points
            x = np.cross(u, v)
            m = np.cross((u * u).sum(1, keepdims=True) * v - (v * v).sum(1, keepdims=True) * u, x) / np.maximum(2 * (x * x).sum(1, keepdims=True), 1e-6)
            r = np.linalg.norm(m - v, axis=1, keepdims=True)
            q = c + m
            far = np.maximum(r / .62, 1)                            # nearly straight fingers: stay near them
            out.append(b + (q - b) / far)
        return np.mean(out, 0)

    def reach(s, side, G, w):
        """brings a hand to the matrices G (frames, 4, 4), the elbow bends; w: how much of it"""
        A, F, H = (s.W[s.ix(side + b)].copy() for b in ("Arm", "Forearm", "Hand"))
        S, E, P = A[:, :3, 3], F[:, :3, 3], H[:, :3, 3]
        H = _blend(H, G, w)
        T = H[:, :3, 3]
        a, b = np.linalg.norm(E - S, axis=1), np.linalg.norm(P - E, axis=1)
        v = T - S
        d = np.linalg.norm(v, axis=1)
        u = v / d[:, None]
        d = np.clip(d, np.abs(a - b) + 1e-3, (a + b) * .998)
        p = _unit(E - S - ((E - S) * u).sum(1, keepdims=True) * u)
        x = (a * a - b * b + d * d) / (2 * d)
        e = S + u * x[:, None] + p * np.sqrt(np.maximum(a * a - x * x, 0))[:, None]
        T = S + u * d[:, None]

        def turned(M, old, new, at):                                # shortest turn from old to new
            o, n = _unit(old), _unit(new)
            c, k = (o * n).sum(1), np.cross(o, n)
            K = np.zeros((s.n, 3, 3))
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
            R = np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-3)[:, None, None]
            M = M.copy()
            M[:, :3, :3], M[:, :3, 3] = R @ M[:, :3, :3], at
            return M
        H[:, :3, 3] = T
        s.put(side + "Arm", turned(A, E - S, e - S, S))
        s.put(side + "Forearm", turned(F, P - E, T - e, e))
        s.put(side + "Hand", H)

    def fingers(s, side, pose, w):
        """local turns of the finger bones from a pose of GRIPS"""
        for k, R in pose.items():
            i = s.ix(side + "Finger" + k)
            G = s.L[i].copy()
            G[:, :3, :3] = R
            s.L[i] = _blend(s.L[i], G, w)
            s.keys.add(side + "Finger" + k)
        s.walk()

    def bake(s, act):
        import civrig
        from mathutils import Matrix
        ob, bag = s.f.arm, None
        for layer in act.layers:
            for st in layer.strips:
                bag = st.channelbag(ob.animation_data.action_slot)
        C, CI = np.array(civrig.C), np.array(civrig.CI)
        arms = any("Hand" in b and "Inven" not in b for b in s.keys)
        for fc in [fc for fc in bag.fcurves if fc.data_path.split('"')[1] in s.keys or (arms and "ForearmTwist" in fc.data_path)]:
            bag.fcurves.remove(fc)
        fr = np.arange(s.n, dtype=float)
        for b in sorted(s.keys):
            ob.pose.bones[b].rotation_mode = "QUATERNION"
            i = s.ix(b)
            B = CI @ np.linalg.inv(s.new[i]) @ s.L[i] @ C
            u, _, v = np.linalg.svd(B[:, :3, :3])
            Q = np.array([Matrix(m.tolist()).to_quaternion()[:] for m in u @ v])
            for k in range(1, len(Q)):
                if Q[k] @ Q[k - 1] < 0:
                    Q[k] = -Q[k]
            for prop, v in (("location", B[:, :3, 3]), ("rotation_quaternion", Q)):
                still = np.ptp(v, axis=0).max() < 1e-5
                for c in range(v.shape[1]):
                    fc = bag.fcurves.new('pose.bones["%s"].%s' % (b, prop), index=c, group_name=b)
                    m = 1 if still else s.n
                    fc.keyframe_points.add(m)
                    co = np.empty(2 * m)
                    co[0::2], co[1::2] = fr[:m], v[:m, c]
                    fc.keyframe_points.foreach_set("co", co)
                    fc.keyframe_points.foreach_set("interpolation", [1] * m)
                    fc.update()
        if arms:
            civrig.twist(ob, bag, fr, list(ob["civ_names"]), np.array(ob["civ_local"]).reshape(-1, 4, 4))


GRIPS = dict(                                                   # how a hand lies on a gun: taken from the game's own animations (rig, animation, frame)
    fore=("Musketman_ArmorA", "Musketman_Shoot", 5, "L"), post=("SpecOps_ArmorA", "Shooter_Attack", 10, "L"), flat=("Infantry_ArmorA", "Infantry_ShootAndReload", 3, "L"),
    bow=("Archer_Armor_02", "Archer_FireArrowStraightA", 30, "L"), spear=("Spearman_Armor_05", "Spearman_IdleA", 0, "R"), club=("Okihtcitaw_ArmorA", "Okihtcitaw_IdleA", 0, "R"),
    wrist=("Musketman_ArmorA", "Musketman_Shoot", 5, "R"), pistol=("SpecOps_ArmorA", "Shooter_Attack", 10, "R"))


@functools.lru_cache(16)
def grip_pose(kind):
    """turn of the hand bone in the space of the gun, and the local turns of its fingers"""
    from .figure import rig
    from types import SimpleNamespace
    rn, an, fr, side = GRIPS[kind]
    r = rig(rn)
    sk = r["skeletons"][0]
    s = Moves(SimpleNamespace(names=sk["names"], sk=sk), an)
    b, off = r["points"]["WeaponPrimary"]
    M = s.W[b][fr] @ off
    return M[:3, :3].T @ s.W[s.ix(side + "Hand")][fr][:3, :3], {n[7:]: s.L[i][fr][:3, :3] for i, n in enumerate(s.names) if n.startswith(side + "Finger")}


HOLDING = ("Shoot$|GunBurstSights|Shooter_Attack|Ranger_AttackA|ShootAndReload|CombatIdle|Combat|Brace|RunFwd|Idle|Attack")     # the animation that decides how a gun lies in the hands


def _holds(s, M, two=True):
    """fists in the space of the gun matrices M: places R, L (frames, 3) and how far each of them is on the gun (0..1)"""
    I = np.linalg.inv(M)
    R, L = (np.einsum("nij,nj->ni", I[:, :3, :3], c) + I[:, :3, 3] for c in (s.fist("R"), s.fist("L")))
    r = 1 - _ramp(np.hypot(R[:, 1], R[:, 2] * .8), 1.1, 2.0)
    r *= _ramp(R[:, 0], -5, -4) * (1 - _ramp(R[:, 0], 1.6, 2.6))
    l = (1 - _ramp(np.hypot(L[:, 1], L[:, 2]), 1.1, 1.9)) * _ramp(L[:, 0] - np.where(r > .5, R[:, 0], 0), .5, 1.2) * (1 - _ramp(L[:, 0], 7.0, 8.0))
    return R, L, r, l * two


def give(f, gun, side="R", label="gun", point="WeaponPrimary", fit=True, anim=None, left=None):
    """puts a gun of make() into the hands of a Figure, along the line between both fists of the game's animation.
    fit: in every animation that is played the gun stays in the right fist and points along the left one, and the left hand comes to the fore grip of a short gun
    (the bones and their rest places stay the game's own, only the keys of the weapon bone and of the left arm change). Pistols: only the right hand counts.
    side "L" with point "WeaponSecondary": a second pistol. anim: the animation that decides about the place of the gun. left: how the left hand lies on it, a name of GRIPS (fore, post, flat)"""
    import re
    bone, off = f.point(point)
    off = np.linalg.inv(f.bone(bone)) @ off
    marks = getattr(gun, "marks", {})
    left = left or ("post" if "post" in marks else "fore")
    two = "left" in marks and side == "R"
    lo, hi = marks.get("fore0", marks.get("left", (3, 0, 0))), marks.get("fore1", marks.get("left", (4, 0, 0)))
    want = [anim or f.show.get("anim")] + [a for k in HOLDING.split("|") for a in f.anims if re.search(k, a) and "Death" not in a and "Reload" not in a] + list(f.anims)
    P = np.eye(4)
    for a in [a for a in want if a in f.anims][:14]:
        s = Moves(f, a)
        M = s.W[s.ix(bone)] @ off
        if side == "L":
            I = np.linalg.inv(M)
            c = s.fist("L")
            P[:3, 3] = np.median(np.einsum("nij,nj->ni", I[:, :3, :3], c) + I[:, :3, 3], 0)
            break
        R, L, r, l = _holds(s, M, two)
        ok = (r > .5) & ((l > .5) | (not two))
        if ok.mean() > .4 or a == want[0] and ok.any():
            c, d = np.median(R[ok], 0), np.median(L[ok], 0)
            if two:                                                 # the line from fist to fist falls together with the line from grip to fore-end
                v = d - c
                t = math.atan2(v[2], v[0]) - math.atan2((lo[2] + hi[2]) / 2, max(2.0, (lo[0] + hi[0]) / 2))
                q = math.atan2(v[1], v[0])
                P[:3, :3] = rot("z", math.degrees(q)) @ rot("y", -math.degrees(t))
            P[:3, 3] = c
            break
    f.add(Part.copy(gun).xf(f.bone(bone) @ off @ P), label, bone)
    f.guns = getattr(f, "guns", []) + [dict(bone=bone, off=off @ P, two=two, lo=np.asarray(lo, float), hi=np.asarray(hi, float), side=side, left=left, right="pistol" if "pistol" in marks else "wrist")]
    if fit and len(f.guns) == 1 and side == "R":
        old = f.play

        def play(name, start=0, title=None):
            act, n = old(name, start, title)
            s = Moves(f, name)
            _follow(s, f.guns[0])
            s.bake(act)
            return act, n
        f.play = play
    return f


def _follow(s, g):
    """turns the weapon bone so that the gun lies in the fists, then brings the left hand to a gun that is too short for it"""
    b, off, lo, hi = g["bone"], g["off"], g["lo"], g["hi"]
    M = s.W[s.ix(b)] @ off
    R, L, r, l = _holds(s, M, g["two"])
    r, l = _smooth(r), _smooth(l)
    cr, cl = s.fist("R"), s.fist("L")
    A = M.copy()
    A[:, :3, 3] += (cr - M[:, :3, 3]) * r[:, None]                  # the wrist of the stock in the right fist
    both = r * l
    if both.max() > .01:
        v = cl - cr
        d = np.linalg.norm(v, axis=1)
        x = np.clip(d, lo[0], hi[0])
        z = np.interp(x, (lo[0], max(hi[0], lo[0] + 1e-3)), (lo[2], hi[2]))
        X, up = _unit(v), M[:, :3, 2]
        Y = _unit(np.cross(up, X))
        Z = np.cross(X, Y)
        t = np.arctan2(z, np.maximum(d, x))
        B = A.copy()
        B[:, :3, 0], B[:, :3, 1], B[:, :3, 2] = X * np.cos(t)[:, None] - Z * np.sin(t)[:, None], Y, Z * np.cos(t)[:, None] + X * np.sin(t)[:, None]
        B[:, :3, 3] = cr
        A = _blend(A, B, both)
    if g["two"]:                                                    # only the left hand is on the gun (loading): it stays there
        I = np.linalg.inv(A)
        q = np.einsum("nij,nj->ni", I[:, :3, :3], cl) + I[:, :3, 3]
        x = np.clip(q[:, 0], lo[0], hi[0])
        z = np.interp(x, (lo[0], max(hi[0], lo[0] + 1e-3)), (lo[2], hi[2]))
        e = np.stack([0 * x, q[:, 1], q[:, 2] - z], 1)
        A[:, :3, 3] += np.einsum("nij,nj->ni", A[:, :3, :3], e) * (l * (1 - r))[:, None]
    if g["two"]:                                                    # the right hand turns towards the way it should lie on this kind of grip
        turn_, pose = grip_pose(g["right"])
        i = s.ix("RHand")
        D = np.swapaxes(A[:, :3, :3] @ turn_, 1, 2) @ s.W[i][:, :3, :3]
        a = np.degrees(np.arccos(np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        k = float(_ramp(np.median(a[r > .5]) if (r > .5).any() else 0, 14, 30))
        if k > .02:
            _lay(s, "R", A, turn_, pose, np.zeros((s.n, 3)), r * k)
    s.put(b, A @ np.linalg.inv(off))
    if g["two"]:                                                    # the left hand closes round the fore-end
        q = np.einsum("nij,nj->ni", np.linalg.inv(A)[:, :3, :3], cl - A[:, :3, 3])
        x = np.clip(q[:, 0], lo[0], hi[0])
        z = np.interp(x, (lo[0], max(hi[0], lo[0] + 1e-3)), (lo[2], hi[2]))
        _lay(s, "L", A, *grip_pose(g["left"]), np.stack([x, 0 * x, z], 1), l)


def _lay(s, side, A, turn_, pose, at, w):
    """hand on the gun A: its fist at the places `at` in the space of the gun"""
    s.fingers(side, pose, w)
    i = s.ix(side + "Hand")
    c = np.einsum("nji,nj->ni", s.W[i][:, :3, :3], s.fist(side) - s.W[i][:, :3, 3])                  # the fist in the space of its hand
    G = A.copy()
    G[:, :3, :3] = A[:, :3, :3] @ turn_
    G[:, :3, 3] += np.einsum("nij,nj->ni", A[:, :3, :3], at) - np.einsum("nij,nj->ni", G[:, :3, :3], c)
    s.reach(side, G, w)
