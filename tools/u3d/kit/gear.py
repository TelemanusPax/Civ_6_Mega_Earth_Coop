"""Everything a soldier carries except weapons: pouches, belts, bags, packs, canteens, tools, grenades, horns, quivers, flags, baskets of tools. See GUIDE_gear.md.
make("canteen union", color="blue", wear=.4) -> Part in units, its back on the plane x = 0, looking to +X, top +Z (for Outfit.put or hang()).
wear(o, "union infantry") puts a complete, correctly placed set on an Outfit. names() and sets() list everything.
In this file all measures are CENTIMETRES; make() turns them into units."""
import difflib, functools, inspect, math, os
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from . import mat
from .core import CM, Part, ball, braid, box, cyl, frame, frames, grid, join, lathe, path, plate, ring, rot, sweep, tube
from .garment import Z, hull2, volume
from .skin import cached
PI = math.pi
ITEMS, SETS = {}, {}                                            # name -> (function, defaults, group, about)
LEATHER = dict(black="#1a1613", brown="#4a2c18", dark="#2e1b10", tan="#8a5a32", natural="#a57a4c", russet="#6b3a1f", field="#59391f", red="#6e1f18", buff="#d3c6a6", white="#dcd6c6", ochre="#b98d42", grey="#6d6a62", green="#38472f",
               pebble="#231d18", rawhide="#c9b386", olive="#4b4a2e")
CLOTH = dict(khaki="#93825a", web="#8b7d56", mustard="#a58f58", od="#5a5738", od7="#4b4a34", olive="#4f4e35", pea="#78714c", jungle="#3f4a30", green="#46533a", linen="#bfb090", white="#d6cebb", grey="#75746a", feldgrau="#5d6252", sand="#b39a68", blue="#2f3f5e",
             black="#1c1b1a", brown="#5a4630", horizon="#8290a0", natural="#b9a77e", red="#7a2420", tarred="#221f1b", sky="#7f93a8", reed="#6b6a48", madder="#8c3a26", yellow="#c39a35", splinter="#6b6549")
METAL = ("brass", "iron", "steel", "blued", "tin", "park", "silver", "gold", "copper", "bronze", "alu", "gunmetal", "oldbronze", "castiron")


# ---------------------------------------------------------------- materials
def text(kind, c, table, **k):
    """material text from a colour name, '#rrggbb' or a complete text (which stays as it is)"""
    if c in mat.DEFINED or " " in c or c in mat.KINDS:
        return c
    return "%s %s" % (kind, table.get(c, c)) + "".join(" %s=%s" % (a, ("%.2f" % b) if isinstance(b, float) else b) for a, b in k.items())


class Look:
    """colours and wear of one thing; gives material texts"""

    def __init__(s, color=None, wear=.35, seed=0):
        s.color, s.wear, s.seed = color, float(wear), seed
        s.rng = np.random.default_rng(seed + 11)

    def leather(s, c=None, k=1.0, **o):
        c = c or s.color or "brown"
        pale = c in ("buff", "white")
        return text("leather", c, LEATHER, **{**dict(wear=(.12 if pale else .25) + .55 * s.wear * k, dirt=.08 + .55 * s.wear, rough=.82 if pale else .5), **o})

    def cloth(s, c=None, kind="canvas", **o):
        return text(kind, c or s.color or "khaki", CLOTH, **{**dict(wear=.15 + .5 * s.wear, dirt=.12 + .6 * s.wear), **o})

    def stuff(s, c=None, kind="canvas", **o):
        """leather for the names of leathers, else cloth"""
        c = c or s.color
        return s.leather(c, **o) if c in LEATHER and kind == "leather" or c in LEATHER and c not in CLOTH else s.cloth(c, kind, **o)

    def metal(s, m="brass", **o):
        if m in METAL:
            return "%s wear=%.2f dirt=%.2f" % (m, .25 + .4 * s.wear, .1 + .5 * s.wear) + "".join(" %s=%s" % x for x in o.items())
        return m if " " in m or m in mat.KINDS else "paint %s wear=%.2f dirt=%.2f" % (CLOTH.get(m, m), .2 + .7 * s.wear, .15 + .5 * s.wear)

    def wood(s, m="oldwood"):
        return m if " " in m else "%s wear=%.2f dirt=%.2f" % (m, .2 + .4 * s.wear, .15 + .4 * s.wear)

    def thread(s, m):
        """sewing thread that shows on material m"""
        h = next((x for x in m.split() if x[0] == "#"), "#808080").lstrip("#")
        v = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255
        v = v * .45 + np.array([.80, .72, .54]) * (.42 if v.mean() < .3 else .55) if v.mean() < .55 else v * .72
        return "linen #%02x%02x%02x wear=0 dirt=.3" % tuple(int(np.clip(x, 0, 1) * 255) for x in v)


# ---------------------------------------------------------------- flat outlines (y to the right, z up, counter-clockwise as seen from the front)
def rect(w, h, r=0.0, n=3, y=0.0, z=0.0):
    """rectangle with round corners round (y, z); r may be four radii: lower right, upper right, upper left, lower left"""
    R = list(r) if hasattr(r, "__len__") else [r] * 4
    out = []
    for (a, b, t), q in zip(((1, -1, -90), (1, 1, 0), (-1, 1, 90), (-1, -1, 180)), R):
        q = min(q, w / 2 - .01, h / 2 - .01)
        t = np.radians(np.linspace(t, t + 90, n + 1)) if q > .02 else np.radians([t + 45])
        q = max(q, 0)
        out.append(np.stack([a * (w / 2 - q) + np.cos(t) * q, b * (h / 2 - q) + np.sin(t) * q], 1))
    return np.concatenate(out) + (y, z)


def oval(w, h, n=24, y=0.0, z=0.0, k=2.0):
    return ring(n, 1, k=k) * (w / 2, h / 2) + (y, z)


def ccw(P):
    P = np.asarray(P, float)
    return P if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0 else P[::-1]


def dense(P, step=1.0, closed=True):
    """more points on the straight runs of an outline"""
    Q = np.asarray(P, float)
    R = np.roll(Q, -1, 0) if closed else Q[1:]
    out = []
    for a, b in zip(Q, R):
        n = max(1, int(np.linalg.norm(b - a) / step + .5))
        out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out if closed else out + [Q[-1]])


def inset(P, d):
    """outline moved inwards by d"""
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    na, nb = (np.stack([-x[:, 1], x[:, 0]], 1) / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9) for x in (a, b))
    m = na + nb
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    return P + m * (d / np.maximum((m * na).sum(1), .4))[:, None]


def cut(P, r=.5, n=3):
    """rounds the corners of an outline by r"""
    P, out = np.asarray(P, float), []
    for a, b, c in zip(np.roll(P, 1, 0), P, np.roll(P, -1, 0)):
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        q = min(r, lu * .45, lv * .45)
        p0, p1 = b + u / lu * q, b + v / lv * q
        t = np.linspace(0, 1, n + 1)[:, None]
        out.append((1 - t) ** 2 * p0 + 2 * t * (1 - t) * b + t * t * p1)
    return np.concatenate(out)


# ---------------------------------------------------------------- solids
def pad(P, t=.3, m="brass", r=.1, dome=0.0, x=0.0):
    """flat piece standing on the plane x, front edges rounded by r; dome: swells in the middle (roundish outlines)"""
    P = ccw(P)
    r = min(r, t * .6)
    L = [np.c_[np.full(len(P), a), inset(P, b)] for a, b in ((x, 0), (x + t - r, 0), (x + t - .3 * r, .3 * r), (x + t, r))]
    if dome:
        Q = inset(P, r)
        c = Q.mean(0)
        L += [np.c_[np.full(len(P), x + t + dome * (1 - f * f)), c + (Q - c) * f] for f in (.85, .62, .36, .12)]
    p = grid(np.array(L), wrap=True, mat=m, caps=True)
    p.uv = p.v[p.lv][:, 1:]
    return p


def rbox(w, h, d, r=.6, m="leather #4a2c18", step=2.0, seg=2):
    """box with round edges: y -w/2..w/2, z -h..0, x 0..d; r: radius or (rx, ry, rz). Has points inside its faces: shape it with bend()"""
    D = np.array([d, w, h], float)
    R = np.minimum(np.ones(3) * r, D * .49)
    lo, hi = np.array([0, -w / 2, -h]), np.array([d, w / 2, 0])
    ax = []
    for k in range(3):
        e = R[k] * (1 - np.tan(np.radians(45 * (seg - np.arange(seg + 1)) / seg)))
        mid = np.linspace(R[k], D[k] - R[k], max(1, int(round((D[k] - 2 * R[k]) / step))) + 1)[1:-1]
        ax.append(np.concatenate([e, mid, (D[k] - e)[::-1]]) + lo[k])
    n = [len(a) for a in ax]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    on = np.zeros(n, bool)
    on[[0, -1]] = on[:, [0, -1]] = on[:, :, [0, -1]] = True
    ix = np.full(n, -1)
    ix[on] = np.arange(on.sum())
    V = G[on]
    c = np.clip(V, lo + R, hi - R)
    u = (V - c) / R
    V = c + u / np.linalg.norm(u, axis=1, keepdims=True) * R
    F, U = [], []
    for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        i, j = (q.ravel() for q in np.meshgrid(np.arange(n[a] - 1), np.arange(n[b] - 1), indexing="ij"))
        for s in (0, n[k] - 1):
            def at(p, q):
                z = [None] * 3
                z[k], z[a], z[b] = np.full(len(p), s), p, q
                return ix[tuple(z)]
            f = np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 1)
            F.append(f if s else f[:, ::-1])
            U.append(V[F[-1].ravel()][:, [(1, 2), (0, 2), (1, 0)][k]])
    return Part(V, np.concatenate(F), uv=np.concatenate(U), mat=m)


def stack(rows, m="tin", seg=24, k=2.0):
    """solid built up from outlines along Z: rows (z, half depth, half width, x centre, y centre=0, boxiness=k), from the bottom to the top"""
    L = []
    for q in rows:
        z, hx, hy, xc = q[:4]
        yc, kk = (q[4] if len(q) > 4 else 0), (q[5] if len(q) > 5 else k)
        o = ring(seg, 1, k=kk)
        L.append(np.c_[xc + o[:, 0] * hx, yc + o[:, 1] * hy, np.full(seg, z)])
    return grid(np.array(L), wrap=True, mat=m, caps=True)


def ease(pr, b=.08):
    """a turned profile with its corners softened"""
    P = np.asarray(pr, float)
    out = [P[0]]
    for i in range(1, len(P) - 1):
        u, v = P[i - 1] - P[i], P[i + 1] - P[i]
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-6 or lv < 1e-6:
            continue
        if (u @ v) / lu / lv < -.93:
            out.append(P[i])
        else:
            q = min(b, lu * .4, lv * .4)
            out += [P[i] + u / lu * q, P[i] + v / lv * q]
    return np.array(out + [P[-1]])


def turn(pr, m="brass", seg=20, b=.08, axis="z"):
    """turned piece from (radius, height), corners softened"""
    return lathe(ease(pr, b), seg, m, axis)


def sheet(V, t=.25, m="leather #4a2c18", out=(1, 0, 0), e=.35):
    """leather or cloth of thickness t over a grid of points V (rows, columns, 3); V is the inner face, the thickness goes towards out. Result: .F outer points, .N normals"""
    V = np.asarray(V, float)
    r, c = V.shape[:2]
    n = grid(V).normals().reshape(r, c, 3)
    n = n if (n * np.asarray(out, float)).sum() > 0 else -n
    one = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    I = V.copy()
    I[:, 0] += one(V[:, 1] - V[:, 0]) * e * t
    I[:, -1] += one(V[:, -2] - V[:, -1]) * e * t
    I[0] += one(V[1] - V[0]) * e * t
    I[-1] += one(V[-2] - V[-1]) * e * t
    F, M = I + n * t, V + n * t / 2
    L = np.concatenate([M[:, :1], F, M[:, -1:], I[:, ::-1]], 1)
    cap = lambda k: np.concatenate([M[k, :1], M[k], M[k, -1:], M[k, ::-1]])[None]
    p = grid(np.concatenate([cap(0), L, cap(-1)]), wrap=True, mat=m)
    p = p if volume(p) > 0 else p.flip()
    p.F, p.N = F, n
    return p


def band(P, w=2.0, t=.25, m="leather #4a2c18", N=(1, 0, 0), closed=False, tip=None, crown=.03):
    """a strap along points in space. N: where its outer face looks (one direction or one per point); tip: shape of its end: point, round"""
    P = np.asarray(P, float)
    if tip and not closed:                                      # more points where it narrows
        d = np.linalg.norm(P - P[-1], axis=1)
        k = max(1, int((d > w * .75).sum()))
        u = (P[-1] - P[k - 1]) / max(np.linalg.norm(P[-1] - P[k - 1]), 1e-9)
        N_ = np.asarray(N, float)
        Q = [P[-1] - u * w * f for f in (.6, .42, .26, .12, .03)]
        P = np.concatenate([P[:k], Q])
        N = N if N_.ndim == 1 else np.concatenate([N_[:k], np.repeat(N_[-1:], len(Q), 0)])
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = np.broadcast_to(np.asarray(N, float), P.shape).copy()
    N -= T * (N * T).sum(1, keepdims=True)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    S = np.cross(N, T)
    W = np.full(len(P), w / 2)
    if tip and not closed:
        W[-5:] *= (1, .72, .46, .22, .05) if tip == "point" else (1, .95, .8, .55, .2)
    e = min(.35 * t, .2 * w)
    q = [(-1, 0, 0), (-1, 0, .55 * t), (-1, e, t), (0, 0, t + crown), (1, -e, t), (1, 0, .55 * t), (1, 0, 0)]
    rows = np.stack([P + S * np.maximum(np.abs(a * W + b), .02)[:, None] * np.sign(a) + N * h for a, b, h in q], 1)
    p = grid(rows, wrap=True, mat=m, wrap_rows=closed, caps=not closed)
    p = p if volume(p) > 0 else p.flip()
    p.F, p.N = rows[:, 2:5], N
    return p


def stitches(P, N, gap=.62, l=.38, w=.12, m="linen #b9a67c", closed=False):
    """sewing along points: small raised threads"""
    P = np.asarray(P, float)
    N = np.broadcast_to(np.asarray(N, float), P.shape)
    Q = np.concatenate([P, P[:1]]) if closed else P
    M = np.concatenate([N, N[:1]]) if closed else N
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    n = max(2, int(d[-1] / gap))
    s = (np.arange(n) + .5) * d[-1] / n
    f = lambda A, x: np.stack([np.interp(x, d, A[:, k]) for k in range(3)], 1)
    C, B, A, O = f(Q, s), f(Q, np.minimum(s + l / 2, d[-1])), f(Q, np.maximum(s - l / 2, 0)), f(M, s)
    O = O / np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-9)
    S = np.cross(O, B - A)
    S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9) * w / 2
    V = np.stack([A + O * .015, B + O * .015, C - S + O * .02, C + S + O * .02, C + O * .07], 1).reshape(-1, 3)
    k = np.arange(n)[:, None] * 5
    F = np.concatenate([k + (0, 2, 4), k + (2, 1, 4), k + (1, 3, 4), k + (3, 0, 4)])
    p = Part(V, F, uv=np.zeros((len(F) * 3, 2)), mat=m)
    return p if (p.normals()[4::5] * O).sum() > 0 else p.flip()


def seam(F, d=.45, sides="lbr", start=.12):
    """a line d cm inside the edge of a grid of points (rows, columns, 3): down the left side (l), along the last row (b), up the right side (r), along the first row (t) -> points"""
    r, c = F.shape[:2]
    along = lambda A, x: np.stack([np.interp(x, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]), A[:, k]) for k in range(3)], -1)
    ln = lambda A: np.linalg.norm(np.diff(A, axis=0), axis=1).sum()
    L, R = np.array([along(F[i], d) for i in range(r)]), np.array([along(F[i], ln(F[i]) - d) for i in range(r)])
    i0 = int(start * r)
    dn = lambda A: np.linspace(0, 1, 24)[:, None] * 0 + along(A[i0:], np.linspace(0, max(ln(A[i0:]) - d, .1), 24))
    lo = np.array([along(F[:, j], ln(F[:, j]) - d) for j in range(c)])
    a, b = ln(lo), None
    lo = along(lo, np.linspace(d, a - d, max(6, c * 2)))
    q = dict(l=dn(L), b=lo, r=dn(R)[::-1])
    if "t" in sides:
        hi = np.array([along(F[:, j], d) for j in range(c)])
        q["t"] = along(hi, np.linspace(ln(hi) - d, d, max(6, c * 2)))
    return np.concatenate([q[k] for k in sides])


def noise(P, size=4.0, seed=0, n=8):
    """soft random waves in space, about -1..1; size = length of a wave"""
    r = np.random.default_rng(seed)
    k = r.normal(0, 1, (n, 3))
    k = k / np.linalg.norm(k, axis=1, keepdims=True) * (2 * PI / size * r.uniform(.6, 1.7, n))[:, None]
    return np.sin(np.asarray(P, float) @ k.T + r.uniform(0, 6.28, n)).sum(1) / math.sqrt(n) * .8


def rough(p, amp=.15, size=4.0, seed=0):
    """uneven, handmade surface"""
    return p.push(noise(p.v, size, seed) * amp)


def cord(P, r=.3, m="rope", closed=False, seg=None, twist=True, step=1.6):
    """cord or rope: smooth line through the points, strands twisted when it is thick enough to see them"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1).sum()
    twist = twist and r > .14
    Q = path(P, max(6, int(L / (r * step if twist else max(.6, r * 4)))), closed)
    n = seg or (9 if twist else 5)
    T, S, N = frames(Q, None, False)
    a = np.arange(n) * 2 * PI / n
    R = r * (1 + (.17 * np.cos(3 * a[None] - np.arange(len(Q))[:, None] * .75) if twist else 0 * a[None]))
    V = Q[:, None] + S[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * np.sin(a))[..., None]
    p = grid(V, wrap=True, mat=m, wrap_rows=closed, caps=not closed)
    return p if (p.normals()[:len(Q) * n] * (V.reshape(-1, 3) - np.repeat(Q, n, 0))).sum() > 0 else p.flip()


def wire(P, r=.12, m="iron", closed=False, seg=6, up=None):
    return tube(np.asarray(P, float), r, seg, m, closed=closed, up=up)


# ---------------------------------------------------------------- small hardware (back on x = 0, strap along Z)
def buckle(w=2.0, h=None, kind="frame", m="brass", r=None):
    """for a strap of width w along Z. kind: frame (with tongue), roller, double (middle bar, two tongues), oval, loop (no tongue), slide (web buckle)"""
    r = r or min(.17, .1 + .03 * w)
    h = h or w * .85 + .7
    W = w + .3 + 2 * r
    if kind == "slide":
        bar = lambda y0, y1, z0, z1: pad(rect(y1 - y0, z1 - z0, .1, 1, (y0 + y1) / 2, (z0 + z1) / 2), .22, m, .06)
        return join([bar(-W / 2, -W / 2 + .4, -h / 2, h / 2), bar(W / 2 - .4, W / 2, -h / 2, h / 2)] + [bar(-W / 2, W / 2, z - .18, z + .18) for z in (-h / 2 + .18, 0, h / 2 - .18)])
    o = oval(W + .4, h, 20) if kind == "oval" else rect(W, h, .4, 3)
    q = [tube(np.c_[np.full(len(o), r), o], r, 6, m, closed=True, up=(1, 0, 0))]
    if kind == "roller":
        q.append(cyl(r * 1.55, w + .1, 10, m, "y").move(r * 1.2, -w / 2 - .05, h / 2))
    if kind == "double":
        q.append(cyl(r * .9, W, 6, m, "y").move(r, -W / 2, 0))
    if kind in ("frame", "roller", "oval"):
        q.append(tube([(r * 1.4, 0, -h / 2), (r * 3.0, 0, -h * .1), (r * 2.6, 0, h / 2 + r * .6)], r * .72, 6, m))
        q.append(cyl(r * 1.35, w * .22, 8, m, "y").move(r, -w * .11, -h / 2))
    if kind == "double":
        q += [tube([(r * 1.4, y, 0), (r * 2.9, y, -h * .3), (r * 2.4, y, -h / 2 - r * .5)], r * .62, 5, m) for y in (-w * .22, w * .22)]
    return join(q)


def stud(m="brass", r=.42):
    return lathe([(r * .9, 0), (r * .9, .08), (r * .42, .16), (r * .42, .34), (r * .85, .42), (r, .56), (r * .75, .72), (0, .8)], 10, m, "x")


def snap(m="brass", r=.55):
    """press stud"""
    return lathe([(r, 0), (r, .1), (r * .82, .2), (r * .5, .24), (r * .42, .19), (0, .2)], 12, m, "x")


def rivet(m="copper", r=.3):
    return lathe([(r, 0), (r * .85, .09), (r * .4, .16), (0, .18)], 8, m, "x")


def button(m="horn", r=.75):
    return lathe([(r * .9, 0), (r, .14), (r * .9, .26), (r * .6, .2), (0, .16)], 12, m, "x")


def dring(w=2.4, m="brass", r=.16, h=None):
    """half ring hanging down from its bar at the origin"""
    h = h or w * .62
    a = np.linspace(0, -PI, 11)
    P = np.c_[np.full(11, r), np.cos(a) * w / 2, np.sin(a) * h]
    return tube(P, r, 6, m) + cyl(r, w + 2 * r, 6, m, "y").move(r, -w / 2 - r, 0)


def ring_(d=2.4, m="brass", r=.16):
    """ring lying on the plane, centre at the origin"""
    o = oval(d, d, 16)
    return tube(np.c_[np.full(16, r), o], r, 6, m, closed=True, up=(1, 0, 0))


def hook(l=5.0, m="iron", r=.22):
    """snap hook: eye at the origin, hanging down"""
    P = [(r, 0, -.3), (r, 0, -l * .35), (r, .5, -l * .5), (r, .75, -l * .75), (r, .1, -l), (r, -.65, -l * .8), (r, -.6, -l * .62)]
    return ring_(1.6, m, r * .8) + tube(path(P, 18), r, 6, m) + tube([(r * 1.6, -.05, -l * .36), (r * 1.6, -.62, -l * .6)], r * .6, 5, m)


def chain(P, link=.9, r=.09, m="iron"):
    """small chain along points"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    Q = path(P, max(3, int(L / link) + 1))
    o = rect(link * 1.25, link * .62, link * .3, 2)
    q = []
    for i in range(len(Q) - 1):
        f = frame(Q[i + 1] - Q[i], (0, 0, 1) if abs((Q[i + 1] - Q[i])[2]) < link * .8 else (1, 0, 0))
        e = f[:, 1] if i % 2 else f[:, 2]
        V = (Q[i] + Q[i + 1]) / 2 + o[:, :1] * f[:, 0] + o[:, 1:] * e
        q.append(tube(V, r, 4, m, closed=True, up=np.cross(f[:, 0], e)))
    return join(q)


# ---------------------------------------------------------------- the work bench: things put on the front of what is there
SHAPES = dict(square=lambda u: 1 + 0 * u, round=lambda u: 1 - .42 * np.abs(u) ** 2.4, half=lambda u: 1 - .75 * (1 - np.sqrt(np.clip(1 - u * u, 0, 1))), point=lambda u: 1 - .34 * np.abs(u),
              tongue=lambda u: .58 + .42 * np.clip((.52 - np.abs(u)) / .16, 0, 1) ** .8, scallop=lambda u: 1 - .16 * (1 - np.cos(2 * PI * np.abs(u) ** 1.2)) * (np.abs(u) < 1), shield=lambda u: 1 - .5 * np.abs(u) ** 1.7,
              wave=lambda u: 1 - .13 * np.sin(PI * np.abs(u)) ** 2, cut=lambda u: 1 - .30 * np.clip((np.abs(u) - .6) / .4, 0, 1))


class Kit:
    """a thing being built (cm). x(y, z) is the front of what is there; on(), strap(), flap(), patch(), sew() lay things on it"""

    def __init__(s, c, *parts):
        s.c, s.q, s._t = c, list(parts), None

    def add(s, *p):
        s.q += [x for x in p if x is not None]
        s._t = None
        return s

    @property
    def part(s):
        return join(s.q)

    def tree(s):
        if s._t is None:
            p = join(s.q)
            t, _ = p.tris()
            s._t = BVHTree.FromPolygons(p.v.tolist(), p.lv[t].tolist())
        return s._t

    def cast(s, O, D, miss=np.nan):
        """distance from the points O along D to the first face"""
        t = s.tree()
        D = np.broadcast_to(np.asarray(D, float), np.shape(O))
        h = [t.ray_cast(o, d) for o, d in zip(np.reshape(O, (-1, 3)), np.reshape(D, (-1, 3)))]
        return np.array([a[3] if a[0] is not None else miss for a in h]).reshape(np.shape(O)[:-1])

    def x(s, y, z, miss=0.0):
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        d = 90 - s.cast(np.stack([0 * y + 90, y, z], -1), (-1, 0, 0))
        return np.where(np.isnan(d), miss, d)

    def top(s, y=0.0, x=None):
        x = s.part.v[:, 0].max() / 2 if x is None else x
        d = s.cast(np.array([[x, y, 90.0]]), (0, 0, -1))[0]
        return 90 - d if d == d else s.part.v[:, 2].max()

    def spot(s, y, z, e=.45, flat=0.0):
        """place on the front and the axes there (outwards, right, up)"""
        X = s.x([y, y + e, y - e, y, y], [z, z, z, z + e, z - e], np.nan)
        X = np.where(np.isnan(X), np.nanmax(X) if np.isfinite(X).any() else 0, X)
        n = np.array([1, -np.clip((X[1] - X[2]) / 2 / e, -1.5, 1.5) * (1 - flat), -np.clip((X[3] - X[4]) / 2 / e, -1.5, 1.5) * (1 - flat)])
        n /= np.linalg.norm(n)
        a = np.cross((0, 0, 1), n)
        a /= np.linalg.norm(a)
        return np.array([X[0], y, z]), np.stack([n, a, np.cross(n, a)], 1)

    def on(s, p, y=0.0, z=0.0, turn=0.0, lift=-.03, flat=0.0):
        """a small thing (back on x = 0) put on the front at (y, z)"""
        o, R = s.spot(y, z, flat=flat)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = R @ rot("x", turn), o + R[:, 0] * lift
        return s.add(p.xf(m))

    def line(s, Q, step=.8, w=0.0, lift=0.0, taut=12):
        """points (y, z) laid on the front as places in space; w: width that must clear it; taut: does not sink into hollows"""
        Q = np.asarray(Q, float)
        n = max(3, int(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / step) + 1)
        P = path(Q, n) if len(Q) > 2 else Q[0] + (Q[-1] - Q[0]) * np.linspace(0, 1, n)[:, None]
        T = np.gradient(P, axis=0)
        S = np.stack([-T[:, 1], T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        X = np.stack([s.x(P[:, 0] + S[:, 0] * f, P[:, 1] + S[:, 1] * f, np.nan) for f in ((0, -w / 2, w / 2) if w else (0,))])
        X = np.nanmax(np.where(np.isnan(X), -9, X), 0)
        low = X < -8
        if low.any() and not low.all():
            i = np.arange(n)
            X[low] = np.interp(i[low], i[~low], X[~low])
        Y = X.copy()
        for _ in range(taut):
            Y[1:-1] = np.maximum(X[1:-1], (Y[:-2] + Y[2:]) / 2)
        return np.c_[Y + lift, P]

    def strap(s, Q, w=1.8, t=.22, m=None, lift=.0, tip=None, holes=0, sew=False, up=0.0, thread=None):
        """a strap on the front along (y, z) points, or free along (x, y, z) points. holes: number near its end; sew: stitched along both edges; up: cm its end stands off"""
        m = m or s.c.leather()
        Q = np.asarray(Q, float)
        P = s.line(Q, min(.9, w * .6), w * .9, lift) if Q.shape[1] == 2 else path(Q, max(4, int(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / .7)))
        if up:
            P[:, 0] += up * np.linspace(0, 1, len(P)) ** 3
        N = (1, 0, 0)
        if Q.shape[1] == 3:                                     # outwards from the middle of the bend
            T = np.gradient(P, axis=0)
            c = P.mean(0)
            N = P - (c - (0, 0, 0))
            N = np.where((np.linalg.norm(np.cross(N, T), axis=1) < .2)[:, None], np.array([[1., 0, 0]]), N) if len(Q) > 2 else np.repeat([[1.0, 0, 0]], len(P), 0)
        p = band(P, w, t, m, N, tip=tip)
        s.add(p)
        if holes:
            k = min(len(p.F) - 1, 6 if tip else 2)
            e = p.F[-1, 1]
            u = p.F[-k - 1, 1] - e
            u /= np.linalg.norm(u)
            s.add(join([lathe([(.17, .03), (.12, .035), (0, .03)], 7, "plain #0d0b09", "x").move(*(e + u * (1.1 + i * 1.1))) for i in range(holes)]))
        if sew:
            th = thread or s.c.thread(m)
            for j in (0, 2):
                s.add(stitches(p.F[:, j] * .78 + p.F[:, 1] * .22, p.N, m=th))
        return p

    def sew(s, Q, gap=.62, m=None, closed=False, l=.38, w=.12):
        """stitches on the front along (y, z) points"""
        P = s.line(np.concatenate([Q, Q[:1]]) if closed else Q, .5, 0, 0, 0)
        return s.add(stitches(P, (1, 0, 0), gap, l, w, m or s.c.thread(s.c.leather())))

    def patch(s, P, t=.2, m=None, lift=.02, sew=0.0, stiff=0.0, rings=(.8, .55, .3, .08), step=1.2, thread=None):
        """a flat piece of any (roundish) outline laid on the front; sew: cm of its seam from the edge"""
        m = m or s.c.leather()
        P = dense(ccw(P), step)
        e = min(.35 * t, .1)
        Q = [P, inset(P, 0), inset(P, e)]
        c = Q[-1].mean(0)
        Q += [c + (Q[2] - c) * f for f in rings]
        X = [s.x(q[:, 0], q[:, 1], np.nan) for q in Q[1:]]
        top = np.nanmax(np.concatenate(X))
        X = [np.where(np.isnan(x), top, x) for x in X]
        X = [x * (1 - stiff) + top * stiff for x in X]
        L = [np.c_[X[0] - .1, Q[0]], np.c_[X[0] + lift + t * .6, Q[1]]] + [np.c_[x + lift + t, q] for x, q in zip(X[1:], Q[2:])]
        p = grid(np.array(L), wrap=True, mat=m, caps=True)
        p.uv = p.v[p.lv][:, 1:]
        s.add(p)
        if sew:
            q = inset(P, sew)
            x = s.x(q[:, 0], q[:, 1])
            s.add(stitches(np.c_[x, q], (1, 0, 0), m=thread or s.c.thread(m), closed=True))
        return s

    def flap(s, w, drop, y=0.0, shape="square", r=1.2, t=.3, m=None, lift=.06, stiff=.8, back=0.0, rnd=.7, n=11, cols=15, sew=.45, thread=None, slope=.12, top=None, swell=0.0, curl=0.0):
        """a lid hinged at the upper back edge of what is there: over the top and drop cm down the front. shape of its lower edge: square (corners r), round, half, point, tongue, scallop, shield, wave, cut"""
        m = m or s.c.leather()
        u = np.sin(np.linspace(-1, 1, cols) * PI / 2)
        Y = u * w / 2
        fn = SHAPES[shape] if isinstance(shape, str) else shape
        L = drop * fn(u)
        if r:
            q = np.clip((np.abs(Y) - (w / 2 - r)) / r, 0, 1)
            L = L - r * (1 - np.sqrt(np.clip(1 - q * q, 0, 1)))
        zt = (s.top(y) if top is None else top) + lift
        body = s.part.v
        hb = min(w / 2, np.abs(body[:, 1] - y).max()) * .86
        zz = np.linspace(zt - rnd - drop, zt - rnd, 26)
        X = np.stack([s.x(np.clip(Y, -hb, hb) + y, np.full(cols, z), np.nan) for z in zz])
        for i in range(24, -1, -1):                             # below the body it hangs straight down
            X[i] = np.where(np.isnan(X[i]), X[i + 1], X[i])
        X = np.where(np.isnan(X), np.nanmax(X), X)
        X = X + (X.max(1, keepdims=True) - X) * stiff
        for i in range(24, -1, -1):
            X[i] = np.maximum(X[i], X[i + 1] - slope * (zz[1] - zz[0]))
        for _ in range(4):
            X[1:-1] = np.maximum(X[1:-1], (X[:-2] + X[2:]) / 2)
        X = X + lift + swell * np.sin(np.linspace(0, PI, 26))[:, None] * (1 - u * u)[None] + curl * (np.linspace(1, 0, 26) ** 3)[:, None]
        xf = X[-1]
        rows = [np.c_[np.full(cols, back + .02), Y + y, np.full(cols, zt - rnd * 1.4)], np.c_[np.full(cols, back + .06), Y + y, np.full(cols, zt - rnd * .45)]]
        for f in (.12, .5, 1):
            rows.append(np.c_[back + (xf - rnd - back) * f, Y + y, np.full(cols, zt)])
        for a in np.radians((25, 50, 75)):
            rows.append(np.c_[xf - rnd * (1 - np.sin(a)), Y + y, np.full(cols, zt - rnd * (1 - np.cos(a)))])
        for f in np.linspace(0, 1, n):
            z = zt - rnd - f * (L - rnd)
            rows.append(np.c_[[np.interp(z[j], zz, X[:, j]) for j in range(cols)], Y + y, z])
        p = sheet(np.array(rows), t, m)
        s.add(p)
        if sew:
            P = seam(p.F, sew, "lbr", .3)
            s.add(stitches(P, (1, 0, 0), m=thread or s.c.thread(m)))
        return p

    def tab(s, y, z0, z1, w=1.6, m=None, metal="brass", tip="round", fix="stud", at=.75, t=.2):
        """closing strap from z0 down to z1 with a stud, snap, buckle, button or knot near its end"""
        s.strap([(y, z0), (y, z1)], w, t, m, tip=tip)
        k = {"stud": stud, "snap": snap, "rivet": rivet}.get(fix)
        z = z1 + w * at
        if k:
            s.on(k(s.c.metal(metal)), y, z)
        elif fix == "button":
            s.on(button(metal), y, z)
        elif fix in ("frame", "roller", "double", "loop", "slide"):
            s.on(buckle(w, None, fix, s.c.metal(metal)), y, z + w * .4)
        return s

    def loops(s, ys, w=2.4, z0=-3.2, z1=2.6, m=None, t=.22):
        """belt loops behind: straps going up over the belt whose middle is z = 0"""
        for y in ys:
            s.add(band(path([(.02, y, z0), (.05, y, 0), (.05, y, z1 - .35), (-.15, y, z1), (-.75, y, z1 + .02)], 9), w, t, m or s.c.leather(), np.array([[1, 0, .0]] * 5 + [[.9, 0, .4], [.6, 0, .8], [.1, 0, 1], [0, 0, 1]])))
        return s


# ---------------------------------------------------------------- soft things
def _drop(p, pin, fill, frames_, stiff, bend_, grav, shrink):
    """cloth simulation of a closed bag: pinned where pin > 0, filled by pressure"""
    k = .01
    sc = bpy.data.scenes.new("bag")
    sc.gravity = (0, 0, -9.81 * grav)
    me = Part(p.v * k, lv=p.lv, fs=p.fs).mesh("bag")
    ob = bpy.data.objects.new("bag", me)
    sc.collection.objects.link(ob)
    g = ob.vertex_groups.new(name="pin")
    q = np.round(pin, 2)
    for x in np.unique(q[q > 0]):
        g.add(np.nonzero(q == x)[0].tolist(), float(x), "REPLACE")
    md = ob.modifiers.new("Cloth", "CLOTH")
    c = md.settings
    c.quality, c.mass, c.air_damping = 6, .4, 1.5
    c.tension_stiffness = c.compression_stiffness = stiff
    c.shear_stiffness, c.bending_stiffness = stiff * .35, bend_
    c.tension_damping = c.compression_damping = c.shear_damping = 6
    c.bending_damping = .5
    c.vertex_group_mass, c.pin_stiffness = "pin", 1
    c.use_pressure, c.uniform_pressure_force = fill > 0, fill
    c.shrink_min = shrink
    md.collision_settings.use_collision = md.collision_settings.use_self_collision = False
    sc.frame_start, sc.frame_end = 1, frames_
    md.point_cache.frame_start, md.point_cache.frame_end = 1, frames_
    for i in range(1, frames_ + 1):
        sc.frame_set(i)
    ev = ob.evaluated_get(sc.view_layers[0].depsgraph)
    m2 = ev.to_mesh()
    v = np.empty(len(m2.vertices) * 3, np.float32)
    m2.vertices.foreach_get("co", v)
    ev.to_mesh_clear()
    bpy.data.scenes.remove(sc)
    bpy.data.objects.remove(ob)
    p = p.copy()
    p.v = v.reshape(-1, 3).astype(float) / k
    return p


def soft(w, h, d, m="canvas #93825a", fill=7.0, seed=0, pins="corners", r=1.6, step=1.5, frames_=34, stiff=20.0, bend_=.5, grav=1.0, shrink=-.03, form=None, keep=.5, fine=1):
    """a filled cloth bag with real folds, y -w/2..w/2, z -h..0, x 0..d (simulated once, then kept on disk). fill: how full (0 empty .. 25 stuffed);
    pins: corners (hangs from its upper corners), top (from the whole upper edge), rim, neck (tied in the middle); form: [(share of the height from the top, width factor, depth factor), ...]"""
    def go():
        p = rbox(w, h, d, r, "x", step)
        P = p.v
        if form:
            f = np.array(form, float)
            s = np.clip(-P[:, 2] / h, 0, 1)
            P[:, 1] *= np.interp(s, f[:, 0], f[:, 1])
            P[:, 0] = d / 2 + (P[:, 0] - d / 2) * np.interp(s, f[:, 0], f[:, 2])
        P += np.random.default_rng(seed).normal(0, .06, P.shape)
        y, z = np.abs(P[:, 1]), P[:, 2]
        ww = w * (form[0][1] if form else 1) / 2
        pin = dict(corners=(z > -1.7) & (y > ww - 2.6) & (P[:, 0] < d * .55), top=(z > -1.2) & (P[:, 0] < d * .55), rim=z > -1.3, neck=(z > -1.4))[pins]
        q = _drop(p, pin * 1.0, fill, frames_, stiff, bend_, grav, shrink)
        q.v[:, 0] = np.maximum(q.v[:, 0], 0)
        if fine:
            q = q.subsurf(fine)
        q.v[:, 0] = np.maximum(q.v[:, 0], 0)
        c = q.centers()[:, 0]
        if keep < 1:
            q = q.decimate(keep)
        return q.v, q.lv, q.fs, q.uv
    v, lv, fs, uv = cached("gear", ("soft", 2, w, h, d, fill, seed, pins, r, step, frames_, stiff, bend_, grav, shrink, form, keep, fine), go)
    return Part(v, lv=lv, fs=fs, uv=uv, mat=m)


def sack(w, h, d, m="canvas #6f7046", neck=.32, mouth=5.0, folds=9, seed=0, seg=44, belly=.62, sag=.12, rows=26, tie=True, flat=.55):
    """a sack tied at its neck: top of the neck at z = 0, hanging down h; mouth: length of the ruffled end above the cord"""
    s = np.linspace(0, 1, rows)
    a = np.arange(seg) * 2 * PI / seg
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 6)
    L = []
    zs = np.concatenate([-h + h * (1 - np.cos(s * PI / 2)) ** 1.0 * 1.0, np.linspace(mouth * .15, mouth, 6)])
    for z in zs:
        t = np.clip(-z / h, 0, 1)                               # 1 bottom, 0 neck
        if z > 0:
            q, f = neck * (1 + .75 * math.sin(min(z / mouth, 1) * 1.9)), .32
        else:
            q = neck + (1 - neck) * (np.sin(PI * min(1, t / belly) / 2) ** .8 if t < belly else np.clip(1 - ((t - belly) / (1.0001 - belly)) ** 2.6, 0, 1) ** .5)
            f = .30 * max(0, 1 - t / .55) ** 1.2
        wav = 1 + f * np.sin(folds * a + ph[0] + .7 * np.sin(2 * a + ph[1]) + t * 1.5) * (.6 + .4 * np.sin(a * 2 + ph[2])) + .035 * np.sin(5 * a + ph[3] + 7 * t) + .03 * np.sin(3 * a - 9 * t + ph[4])
        x = np.cos(a)
        x = np.where(x < 0, x * flat, x)                        # flatter against the back
        L.append(np.c_[(x * q * wav + flat * min(1, q)) * d / (1 + flat), np.sin(a) * q * wav * w / 2, np.full(seg, z) - sag * h * .3 * (1 - np.abs(np.sin(a))) * np.clip(t, 0, 1) * 0])
    p = grid(np.array(L), wrap=True, mat=m, caps=True)
    q = [p]
    if tie:
        o = np.c_[(np.where(np.cos(a) < 0, np.cos(a) * flat, np.cos(a)) + flat) * neck * d / (1 + flat) * 1.0, np.sin(a) * neck * w / 2, 0 * a]
        c = o.mean(0)
        q.append(cord(c + (o - c) * 1.12, .28, "rope #8d7a55", True))
    return join(q)


def roll(L=36.0, r=6.0, m="wool #77756f", straps=(-.55, .55), sm=None, w=1.8, seed=0, turns=4.0, pinch=.10, seg=36, metal="brass", ends=True, squash=1.0, cinch=True, lump=.045, bend_=None):
    """rolled blanket or coat along Y, back of the roll on x = 0, middle at the origin; straps: places -1..1 of straps round it (sm their leather)"""
    n = max(10, int(L / 1.5))
    y = np.linspace(-L / 2, L / 2, n)
    a = np.arange(seg) * 2 * PI / seg
    rng = np.random.default_rng(seed)
    S = np.array(straps or [9.0]) * L / 2
    dst = np.abs(y[:, None] - S[None]).min(1)
    p1 = 1 - pinch * np.exp(-(dst / 1.7) ** 2)
    P = np.stack(np.broadcast_arrays(np.cos(a)[None] * 3, y[:, None], np.sin(a)[None] * 3), -1).reshape(-1, 3)
    nz = noise(P, 5.5, seed).reshape(n, seg) * lump + noise(P * (1, .35, 1), 2.4, seed + 1).reshape(n, seg) * lump * .5
    edge = .045 * np.clip(((a - 1.0) % (2 * PI)) / (2 * PI) - .5, -.5, .5) * 2 * 0
    lip = np.where((a > .55) & (a < 2.2), .055 * (2.2 - a) / 1.65, 0)  # the outer end of the cloth lies on the roll
    R = r * (p1[:, None] * (1 + nz) + lip[None])
    V = [np.c_[np.cos(a) * R[i] * squash, np.full(seg, y[i]), np.sin(a) * R[i]] for i in range(n)]
    def end(side, V0, y0):
        out = []
        for k, f in enumerate(np.linspace(.93, .05, 13)):
            q = V0 * (f, 1, f)
            sp = (f * turns + side * a / (2 * PI)) % 1.0
            q[:, 1] = y0 + side * (.55 * np.sin(np.pi * sp) ** 1.0 * 1.0 - .15 - .6 * (1 - f) * .6)
            out.append(q)
        return out
    if ends:
        V = end(-1, V[0].copy(), y[0])[::-1] + V + end(1, V[-1].copy(), y[-1])
    p = grid(np.array(V), wrap=True, mat=m, caps=not ends)
    p = p if volume(p) > 0 else p.flip()
    q = [p.move(r * squash, 0, 0)]
    if cinch:
        for i, s0 in enumerate(S if straps else []):
            k = np.argmin(np.abs(y - s0))
            c = np.c_[np.cos(a) * (R[k] * squash + .06) + r * squash, np.full(seg, s0), np.sin(a) * (R[k] + .06)]
            nn = np.c_[np.cos(a), 0 * a, np.sin(a)]
            b = band(c, w, .22, sm or "leather #1a1613", nn, closed=True)
            bk = buckle(w, None, "frame", metal).rot("y", -35).move((R[k].mean() * squash + .2) * math.cos(.61) + r * squash, s0, (R[k].mean() + .2) * math.sin(.61))
            q += [b, bk]
    p = join(q)
    return p.bend(bend_) if bend_ else p


def fur(p, n=2600, l=2.6, m="hair #6b5138 rough=.8", flow=(0, 0, -1), lift=.13, w=.42, seed=0, where=None, vary=.30, wild=.22, patch=0.0):
    """short coat of hair on a part: tufts lying along flow. where: fn(points) -> bool"""
    rng = np.random.default_rng(seed)
    t, own = p.tris()
    A, B, C = (p.v[p.lv[t[:, i]]] for i in range(3))
    N = np.cross(B - A, C - A)
    ar = np.linalg.norm(N, axis=1)
    ar = ar * np.clip(1.15 - np.abs(N @ np.asarray(flow, float)) / np.maximum(ar, 1e-9), 0, 1)     # none on faces square to its direction
    if where is not None:
        ar = ar * where((A + B + C) / 3)
    i = rng.choice(len(t), n, p=ar / ar.sum())
    u = rng.random((n, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    P = A[i] + (B - A)[i] * u[:, :1] + (C - A)[i] * u[:, 1:]
    N = N[i] / np.maximum(np.linalg.norm(N[i], axis=1, keepdims=True), 1e-9)
    F = np.asarray(flow, float) + rng.normal(0, wild, (n, 3))
    F = F - N * (F * N).sum(1, keepdims=True)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    S = np.cross(N, F)
    ln = (l * rng.uniform(.6, 1.25, n))[:, None]
    P = P - N * .08
    V = np.stack([P - S * w / 2, P + S * w / 2, P + N * w * .7, P + F * ln * .55 + N * ln * lift * .8 - S * w * .36, P + F * ln * .55 + N * ln * lift * .8 + S * w * .36, P + F * ln * .5 + N * (ln * lift * .8 + w * .55), P + F * ln + N * ln * lift * .55], 1)
    k = np.arange(n)[:, None] * 7
    T = np.concatenate([k + f for f in ((0, 3, 5), (0, 5, 2), (1, 2, 5), (1, 5, 4), (3, 6, 5), (4, 5, 6))])
    q = Part(V.reshape(-1, 3), T, uv=np.zeros((len(T) * 3, 2)), mat=m)
    tone = np.repeat(rng.normal(0, vary * .5, n) + noise(P, 9, seed + 3) * vary * .6, 7)[:, None] * np.ones(3)
    tone += np.tile(np.array([-.10, -.10, -.08, 0, 0, .04, .12]), n)[:, None]
    if patch:                                                   # pale patches of a pied hide
        tone += np.repeat((noise(P, 24, seed + 8) > .25) * patch, 7)[:, None]
    q.at["tint"] = tone
    return q


# ---------------------------------------------------------------- the list of things
def item(name, group, about, **base):
    """registers a thing; one function may be registered under several names with other values"""
    def put(fn):
        ITEMS[name] = (fn, base, group, about)
        return fn
    return put


def find(name, table, what="gear"):
    if name in table:
        return name
    q = [n for n in table if set(name.lower().split()) <= set(n.split())]
    if len(q) == 1:
        return q[0]
    raise KeyError("no %s '%s'. Near: %s" % (what, name, ", ".join(q or difflib.get_close_matches(name, list(table), 8, .3))))


def units(p):
    p = p.copy()
    p.v, p.uv = p.v * CM, p.uv * CM
    return p


def pic(p):
    """for parts whose uv is a picture (0..1): units() then leaves it alone"""
    p.uv = p.uv / CM
    return p


_memo = {}


def make(name, color=None, wear=None, seed=0, **kw):
    """one thing in units: back on the plane x = 0, looking to +X, top +Z. color: a name (LEATHER, CLOTH), '#rrggbb' or a material text; wear 0..1; further options: see names(True) and the guide"""
    fn, base, _, _ = ITEMS[find(name, ITEMS)]
    b = {**base, **kw}
    c0, w0 = b.pop("color", None), b.pop("wear", .35)
    key = repr((name, color or c0, w0 if wear is None else wear, seed, sorted(b.items(), key=lambda q: q[0])))
    if key not in _memo:
        p = fn(Look(color or c0, w0 if wear is None else wear, seed), **b)
        _memo[key] = units(p.part if isinstance(p, Kit) else p)
    return _memo[key].copy()


def names(about=False, group=None):
    """all things (of a group), or a dict name -> description"""
    q = {n: (g + ": " + t) for n, (_, _, g, t) in ITEMS.items() if group in (None, g)}
    return q if about else list(q)


def emblem(kind, w, m="brass wear=.4"):
    from . import hats
    return hats.badge(kind, w, m)


def words(t, w, m="paint #c9c6b2 wear=.5", flat=1.0):
    """raised or painted letters, w cm wide, middle at the origin"""
    p = emblem("letters " + t, 3, m)
    lo, hi = p.v.min(0), p.v.max(0)
    k = w / (hi[1] - lo[1])
    return p.move(-lo[0], -(lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2).scale((k * flat, k, k))


def plaque(spec, w=6.0, m="brass wear=.4 dirt=.3", h=None):
    """metal plate: "oval letters US", "round eagle french", "rect eagle prussian", "star grenade", "shield crown", or only an emblem ("grenade"); see hats.BADGES"""
    q = spec.split()
    base = q[0] if q[0] in ("oval", "round", "rect", "star", "shield", "plain") else None
    rest = " ".join(q[1:] if base else q)
    P = []
    if base in ("oval", "round", "rect", "shield"):
        hh = h or w * dict(oval=.70, round=1, rect=.74, shield=1.1)[base]
        o = dict(oval=lambda: oval(w, hh, 28), round=lambda: oval(w, hh, 28), rect=lambda: rect(w, hh, .5), shield=lambda: cut([(-w / 2, hh / 2), (-w / 2, -hh * .1), (0, -hh / 2), (w / 2, -hh * .1), (w / 2, hh / 2)][::-1], .8))[base]()
        P.append(pad(o, .2, m, .1, .16 if base in ("oval", "round") else 0))
        e = dense(inset(ccw(o), min(.32, w * .06)), 1.0)
        P.append(tube(np.c_[np.full(len(e), .22), e], w * .014 + .03, 5, m, closed=True, up=(1, 0, 0)))
        k = .60
    elif base == "star":
        a = np.arange(32) * 2 * PI / 32
        R = np.where(np.arange(32) % 4 == 0, .5, np.where(np.arange(32) % 4 == 2, .44, .33)) * w
        P.append(pad(np.stack([np.sin(a) * R, np.cos(a) * R], 1), .16, m, .06, .22))
        k = .44
    else:
        k = 1.0
    if rest:
        P.append((words(rest[8:], w * (.62 if len(rest) > 9 else .34), m, .8) if rest.startswith("letters") else emblem(rest, w * k, m)).move(.3 if base else 0, 0, 0))
    return join(P)


# ================================================================ cartridge boxes and pouches
def pouch(c, w, h, d, drop=.62, shape="square", m=None, fm=None, r=.8, t=.28, swell=.4, wedge=0.0, over=.5, fr=1.0, z=0.0, stiff=.85, cols=15, sew=.4, lift=.06, slope=.12, step=2.0, rnd=.6, thread=None, curl=0.0):
    """box with a lid, the start of most pouches; its top at height z. drop: share of the front covered by the lid; wedge: cm it is deeper at the bottom; over: cm the lid is wider"""
    m = m or c.leather()

    def bend_(P):
        u, a, b = P[:, 0] / d, np.clip(1 - (2 * P[:, 1] / w) ** 2, 0, 1), -P[:, 2] / h
        P[:, 0] += u * (swell * a * np.sin(PI * np.clip(b, 0, 1)) + wedge * (b - .3))
        return P
    b = rbox(w, h, d, (min(r, d * .4), r, r), m, step)
    k = Kit(c, b.keep(b.centers()[:, 0] > .02).bend(bend_).move(0, 0, z))
    k.w, k.h, k.d, k.z = w, h, d, z
    if drop:
        k.lid = k.flap(w + over, h * drop, 0, shape, fr, t, fm or m, lift, stiff, sew=sew, cols=cols, slope=slope, top=z, rnd=min(rnd, d * .4), thread=thread, curl=curl)
    return k


@item("cartridge box", "pouches", "large flap box of 1690-1860 on a crossbelt; plate: 'oval crown', 'round eagle french', None", color="black", plate="oval crown")
def cartridge_box(c, w=22.0, h=15.0, d=7.5, plate=None, metal="brass", pw=8.0, corners=None, shape="round", drop=1.08, border=None, strap_=True, cap=None):
    m = c.leather()
    k = pouch(c, w - 1, h, d, drop, shape, m, over=1.4, fr=2.2, t=.36, swell=.5, sew=.5, cols=19, r=.9)
    if border:
        k.sew(ccw(rect(w - 2.2, h * drop - 2.2, 2.6, 4, 0, -h * drop / 2 - .1)), m=c.leather(border), l=.7, gap=.72, w=.3)
    if plate:
        k.on(plaque(plate, pw, c.metal(metal)), 0, -h * .52, flat=.6)
    if corners:
        for y in (-1, 1):
            for z in (-.19, -.86):
                k.on(emblem(corners, 3.0, c.metal(metal)), y * (w / 2 - 2.6), z * h * drop, turn=-y * 35 * (1 if z > -.5 else 3.6))
    if strap_:
        k.strap([(0, -h * drop + 1.2), (0, -h * drop - 1.5)], 1.9, .22, m, tip="round")
        for y in (-1, 1):                                       # buckles that take the crossbelt, below the box
            k.add(buckle(3.0, None, "frame", c.metal(metal)).move(d * .35, y * w * .3, -h - 1.2), band([(d * .35, y * w * .3, -h + 1), (d * .35, y * w * .3, -h - .6)], 2.6, .25, m))
    if cap:                                                     # rolled forage cap under a French giberne
        k.add(roll(w * .92, 2.7, text("broadcloth", cap, CLOTH), (-.45, .45), c.leather("white"), 1.4, turns=2.5, seg=22).move(d * .1, 0, -h - 2.9))
    return k


@item("union box", "pouches", "US cartridge box 1855-64 for the .58 rifle, oval US plate", color="black")
def union_box(c, w=19.0, h=13.5, d=5.4, plate="oval letters US"):
    m = c.leather()
    k = pouch(c, w - .6, h, d, 1.04, "round", m, over=.9, fr=2.0, t=.34, swell=.35, sew=.45, cols=19, thread="linen #6d5f47 wear=0 dirt=.3")
    if plate:
        k.on(plaque(plate, 8.6, c.metal("brass")), 0, -h * .5, flat=.8)
    k.strap([(0, -h * 1.0), (0, -h * 1.04 - 1.8)], 1.7, .2, m, tip="round")
    return k


@item("cap pouch", "pouches", "small shield-flap pouch for percussion caps, on the belt", color="black")
def cap_pouch(c, w=7.6, h=7.4, d=3.4, plate=None):
    m = c.leather()
    k = pouch(c, w, h, d, .86, "shield", m, over=.5, fr=.8, t=.24, z=1.6, swell=.5, r=1.2, sew=.35)
    k.on(stud(c.metal("brass"), .42), 0, 1.6 - h * .72)
    return k.loops((-2.1, 2.1), 1.9, -2.5, 2.9, m)


@item("cavalry pouch", "pouches", "small cartridge box of hussars, dragoons and officers on a pouch belt; lid: metal or cloth with lace", color="black", lid="silver")
def cavalry_pouch(c, w=15.0, h=8.6, d=4.6, lid=None, plate="crown", metal="brass", lace=None):
    m = c.leather()
    fm = m if not lid else c.metal(lid) if lid in METAL else c.leather(lid) if lid in LEATHER else text("broadcloth", lid, CLOTH)
    k = pouch(c, w - .6, h, d, 1.05, "square", m, fm, over=.8, fr=1.6, t=.2 if lid in METAL else .3, swell=.3, sew=0 if lid in METAL or lace else .4)
    F = k.lid.F
    if lid in METAL or lace:
        s = seam(F, .35 if not lace else .7, "lbrt", .35)
        s[:, 0] += .05
        k.add(tube(s, .16, 6, c.metal(metal), closed=True) if not lace else band(s, 1.1, .12, c.metal(lace) if lace in METAL else text("silk", lace, CLOTH), (1, 0, 0), closed=True))
    if plate:
        k.on(plaque(plate, 5.2, c.metal(metal)), 0, -h * .54, flat=.8)
    for y in (-1, 1):
        k.add(dring(3.2, c.metal(metal), .2).rot("x", 0).move(d * .4, y * (w / 2 + .1), -1.2))
    return k


def row3(c, w, h, d, n, gap, one, back, z=2.6, br=1.0, m=None):
    """n pockets side by side on a common back"""
    k = Kit(c, pad(rect(n * w + (n - 1) * gap + .6, back, br, 3, 0, z - back / 2 + .2), .3, m or c.leather(), .1))
    for i in range(n):
        y = (i - (n - 1) / 2) * (w + gap)
        k.add(one(i).part.move(.2, y, z))
    return k


@item("k98 pouches", "pouches", "German triple cartridge pouch 1909-1945 (also Ottoman, Chinese), one side of the belt", color="black")
def k98_pouches(c, w=5.7, h=8.4, d=4.2, n=3, metal="iron", drop=.60, ring=True):
    m = c.leather()

    def one(i):
        k = pouch(c, w, h, d, drop, "square", m, over=.3, fr=1.1, t=.26, wedge=.6, swell=.5, r=1.0, cols=11, sew=.32)
        return k.tab(0, -h * drop + 2.2, -h * .92, 1.5, m, metal, at=.62)
    k = row3(c, w, h, d, n, .15, one, 10.2, m=m)
    if ring:
        k.add(dring(2.6, c.metal(metal), .17, 1.7).rot("x", 180).move(.4, 0, 3.4), band([(.2, 0, .5), (.35, 0, 3.7)], 1.8, .22, m))
    return k


@item("m95 pouches", "pouches", "Austro-Hungarian double pouch for Mannlicher clips", color="brown")
def m95_pouches(c, w=7.6, h=8.6, d=4.8):
    return k98_pouches(c, w, h, d, 2, "brass", .66)


@item("mosin pouch", "pouches", "Russian belt pouch 1893, one broad box with two studs", color="brown")
def mosin_pouch(c, w=15.0, h=9.4, d=5.0, z=2.4):
    m = c.leather()
    k = pouch(c, w, h, d, .74, "square", m, over=.5, fr=1.4, t=.28, z=z, swell=.55, r=1.0, cols=19)
    for y in (-w * .27, w * .27):
        k.tab(y, z - h * .46, z - h * .93, 1.6, m, at=.66)
    return k


@item("mosin pouches", "pouches", "Soviet double pouch 1937", color="brown")
def mosin_pouches(c, w=7.6, h=8.8, d=4.2, z=2.4):
    m = c.leather()

    def one(i):
        k = pouch(c, w, h, d, .66, "square", m, over=.4, fr=1.3, t=.26, swell=.5, r=1.0, cols=13)
        return k.tab(0, -h * .42, -h * .93, 1.5, m, "iron", at=.66)
    k = row3(c, w, h, d, 2, .2, one, 9.8, z, m=m)
    return k.add(band([(.1, 0, .5), (.3, 0, 3.6)], 2.0, .22, m), dring(2.5, c.metal("iron"), .17, 1.6).rot("x", 180).move(.4, 0, 3.4))


@item("lebel pouch", "pouches", "French pouch 1888-1916 with a strap and stud", color="black")
def lebel_pouch(c, w=12.5, h=9.6, d=5.6, z=2.8):
    m = c.leather()
    k = pouch(c, w, h, d, .78, "round", m, over=.6, fr=1.8, t=.3, z=z, wedge=.9, swell=.7, r=1.6, cols=17)
    return k.tab(0, z - h * .5, z - h * .97, 2.0, m, at=.6)


@item("arisaka pouch", "pouches", "Japanese front pouch 1897-1945, hard box whose lid opens outwards", color="tan")
def arisaka_pouch(c, w=13.6, h=8.0, d=5.2, z=3.0, rear=False):
    m = c.leather()
    k = pouch(c, w, h, d, .42, "square", m, over=.5, fr=.8, t=.32, z=z, swell=.2, r=.6, cols=15, stiff=1)
    k.sew(rect(w - 1, h * .5, .5, 2, 0, z - h * .72), closed=True)
    for y in ((-w * .28, w * .28) if rear else (0,)):
        k.tab(y, z - .3, z - h * .8, 1.7, m, at=.6)
    if rear:                                                    # oil bottle on its side
        k.add(cyl(1.35, 6.5, 12, c.metal("#3a3a2e"), "z", .2).move(d * .5, w / 2 + 1.0, z - 7.2), band([(d * .5 + 1.4 * math.cos(a), w / 2 + 1.0 + 1.4 * math.sin(a), z - 4.0) for a in np.linspace(-2.2, 2.2, 9)], 1.8, .2, m, [(math.cos(a), math.sin(a), 0) for a in np.linspace(-2.2, 2.2, 9)]))
    return k


@item("web pocket", "pouches", "one pocket of a web cartridge belt: US 1910, 1923, Garand; British 1908 (hook=.55)", color="khaki")
def web_pocket(c, w=7.4, h=7.6, d=2.8, z=3.4, drop=.62, shape="point", fix="snap", metal="oldbronze", wedge=.5, tab_=False):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, drop, shape, m, over=.2, fr=.5, t=.2, z=z, wedge=wedge, swell=.6, r=.7, cols=11, sew=.35, step=1.8)
    if tab_:
        k.tab(0, z - h * drop + 1.0, z - h * .92, 1.7, m, metal, fix=fix, at=.55)
    else:
        k.on(snap(c.metal(metal), .6), 0, z - h * drop + 1.0)
    return k


@item("bren pouch", "pouches", "British basic pouch 1937 (1944 pattern: color='green')", color="khaki")
def bren_pouch(c, w=14.0, h=21.0, d=7.4, z=4.0, drop=.34, metal="brass"):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, drop, "square", m, over=.4, fr=.5, t=.3, z=z, swell=.9, r=1.0, cols=13, sew=.6)
    k.strap([(0, z - .5), (0, z - h * drop - 2.6)], 2.4, .24, m, sew=True)
    k.on(snap(c.metal(metal), .62), 0, z - h * drop - 1.6)
    k.sew([(-w / 2 + .7, z - h * drop - .5), (-w / 2 + .7, z - h + 1)]).sew([(w / 2 - .7, z - h * drop - .5), (w / 2 - .7, z - h + 1)])
    k.add(buckle(2.6, 2.6, "slide", c.metal(metal)).move(.4, 0, z + 1.4), band([(.1, 0, z - 1), (.3, 0, z + 1.4)], 2.5, .2, m))
    return k


@item("ppsh pouch", "pouches", "Soviet canvas pouch for a 71-round drum", color="pea")
def ppsh_pouch(c, w=17.5, h=18.5, d=6.4, z=2.0):
    m = c.cloth(kind="canvas")
    a = np.radians(np.linspace(180, 360, 19))
    o = np.concatenate([np.c_[np.cos(a) * w / 2, np.sin(a) * w / 2 - h + w / 2 + z], [(w / 2, z - .3), (w / 2 - .4, z), (-w / 2 + .4, z), (-w / 2, z - .3)]])
    k = Kit(c, pad(dense(o, 2.0), d - 1.0, m, 1.4, .9))
    k.sew(inset(ccw(dense(o, 1.5)), 1.5), closed=True)
    k.flap(w * .92, h * .42, 0, "half", .5, .2, m, sew=.5, cols=17, top=z)
    k.strap([(0, z - h * .30), (0, z - h * .42 - 1.6)], 1.6, .2, c.leather("brown"), tip="round")
    k.on(button(c.wood("wood #7a5a38"), .8), 0, z - h * .42 - .8)
    return k.loops((-5, 5), 3.2, -3.5, 2.6, m)


def mags(c, n, w, h, d, z=2.6, lean=0.0, drop=.30, curve=0.0, m=None, fix="stud", tm=None, metal="iron", shape="round"):
    """n deep pockets for magazines side by side"""
    m = m or c.cloth(kind="canvas")
    tm = tm or c.leather("black")

    def one(i):
        k = pouch(c, w, h, d, drop, shape, m, over=.3, fr=.9, t=.2, swell=.5, r=.9, cols=11, sew=.4)
        return k.tab(0, -h * drop + 2.0, -h * drop - 2.8, 1.4, tm, metal, at=.7, fix=fix)
    k = row3(c, w, h, d, n, .2, one, h * .72, z, m=m)
    p = k.part
    if lean or curve:
        p = p.bend(lambda P: np.c_[P[:, 0], P[:, 1] + lean * (P[:, 2] - z) + curve * (P[:, 2] - z) ** 2, P[:, 2]])
    return Kit(c, p)


@item("mp40 pouches", "pouches", "German canvas pouch for three MP 40 magazines", color="olive")
def mp40_pouches(c, n=3, w=4.6, h=22.5, d=3.4, lean=.12):
    return mags(c, n, w, h, d, 2.6, lean)


@item("stg pouches", "pouches", "German canvas pouch for three curved StG 44 magazines", color="olive")
def stg_pouches(c, n=3, w=5.4, h=24.0, d=3.6):
    return mags(c, n, w, h, d, 2.6, 0, .28, .010)


@item("ppsh stick pouch", "pouches", "Soviet pouch for three curved magazines", color="pea")
def ppsh_sticks(c, n=3, w=5.4, h=23.0, d=3.8):
    return mags(c, n, w, h, d, 2.4, 0, .34, .008, fix="button", metal=c.wood("wood #7a5a38"))


@item("m1956 pouch", "pouches", "US universal ammunition pouch 1956-1967, belt slides behind, grenade straps at the sides", color="od7")
def m1956_pouch(c, w=11.2, h=16.5, d=7.0, z=3.0, grenade=False):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, .34, "square", m, over=.3, fr=.8, t=.24, z=z, swell=.5, r=.9, cols=13, sew=.45)
    k.strap([(0, z - 1.2), (0, z - h * .34 - 3.4)], 2.4, .2, m, sew=True, tip="point")
    k.on(buckle(2.5, 1.8, "loop", c.metal("blued")), 0, z - h * .34 - 1.2)
    for y in (-1, 1):
        k.add(band([(d * .55, y * (w / 2 + .05), z - 3), (d * .55, y * (w / 2 + .05), z - h + 2)], 2.0, .18, m, (0, y, 0)))
        if grenade:
            k.add(grenade_(c, "m26").rot("z", 90 * y).move(d * .5, y * (w / 2 + .3), z - 5.2))
    return k


@item("carbine pouch", "pouches", "US double magazine pocket for the M1 carbine or a pistol", color="khaki")
def carbine_pouch(c, w=9.6, h=11.5, d=2.8, z=3.2):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, .55, "wave", m, over=.2, fr=1.2, t=.2, z=z, swell=.5, cols=13, sew=.4)
    k.sew([(0, z - h * .6), (0, z - h + .4)])
    return k.on(snap(c.metal("oldbronze"), .65), 0, z - h * .42)


@item("valise pouch", "pouches", "British buff leather pouch of 1871-1903 (Zulu War, Slade-Wallace)", color="white")
def valise_pouch(c, w=15.0, h=10.4, d=5.6, z=2.8, metal="brass"):
    m = c.leather()
    k = pouch(c, w, h, d, .80, "round", m, over=.6, fr=1.6, t=.32, z=z, swell=.5, r=1.0, cols=17)
    return k.tab(0, z - h * .52, z - h * .99, 2.2, m, metal, at=.6)


@item("expense pouch", "pouches", "British black soft leather ball bag 1871-88, worn at the back or front of the belt", color="black")
def expense_pouch(c, w=16.0, h=14.0, d=5.0, z=2.0):
    m = c.leather()
    k = Kit(c, soft(w, h, d, m, 10, 3, "top", r=2.0, form=((0, .82, .8), (.5, 1, 1), (1, .9, 1))).move(0, 0, z))
    k.flap(w * .86, h * .55, 0, "half", .6, .24, m, stiff=.5, cols=17)
    k.on(stud(c.metal("brass")), 0, z - h * .46)
    return k.loops((-4, 4), 2.4, -2.5, 2.8, m)


@item("bandolier pocket", "pouches", "one leather pocket of a bandolier (Boer War, 1903, Indian)", color="brown")
def bandolier_pocket(c, w=7.4, h=6.6, d=2.6, z=3.2, fix="stud", drop=.66, shape="round"):
    m = c.stuff(kind="leather")
    k = pouch(c, w, h, d, drop, shape, m, over=.3, fr=1.0, t=.24, z=z, swell=.5, r=.8, cols=11, sew=.35)
    return k.tab(0, z - h * .36, z - h * .92, 1.3, m, "brass", at=.62, fix=fix)


@item("cloth pocket", "pouches", "one pocket of a cotton bandolier (China, Garand, M16, Viet Minh) with the clip showing", color="khaki")
def cloth_pocket(c, w=6.6, h=9.0, d=2.4, z=4.5, flap=True, tie=True):
    m = c.cloth(kind="cotton")
    k = Kit(c, soft(w, h, d, m, 14, 1, "rim", r=.9, step=1.3, frames_=22, keep=.6).move(0, 0, z))
    if flap:
        k.flap(w * .96, h * .42, 0, "wave", .6, .14, m, stiff=.4, cols=9, sew=.35, top=z)
    if tie:
        k.strap([(0, z - h * .36), (0, z - h * .62)], .6, .1, m)
        k.on(button("horn", .5), 0, z - h * .56)
    return k


# ================================================================ water
def disc(d, t, m, edge=.2, seg=30, flat=.55):
    """round flask on its edge: axis X, back at x = 0, top of the disc at z = 0"""
    R = d / 2
    pr = [(0, 0), (R * flat, t * .05), (R * .86, t * .21), (R, t / 2 - edge), (R, t / 2 + edge), (R * .86, t * .79), (R * flat, t * .95), (0, t)]
    q = np.concatenate([path(pr[:4], 9), path(pr[4:], 9)])
    return lathe(q, seg, m, "x").move(0, 0, -R)


def spout(m, r=1.15, h=1.8, cork="oak", ring=True):
    """neck and stopper standing on the origin"""
    q = [turn([(r * 1.35, -.3), (r, .15), (r * .92, h * .75), (r * 1.18, h * .8), (r * 1.18, h), (0, h)], m, 14, .06)]
    if cork:
        q.append(turn([(r * .8, h - .2), (r * .95, h + .9), (r * .8, h + 1.05), (0, h + 1.1)], cork, 12, .08))
    if ring:
        o = oval(1.5, 1.5, 10)
        q.append(tube(np.c_[o[:, 0], 0 * o[:, 0], h + 1.75 + o[:, 1]], .1, 4, "iron", closed=True, up=(0, 1, 0)))
    return join(q)


@item("canteen union", "water", "US canteen 1858-1900: cloth-covered disc, pewter spout, chained cork; color blue, grey, brown", color="blue")
def canteen_union(c, d=19.5, t=7.0, bare=False, rings=0):
    m = c.metal("tin") if bare else c.cloth(c.color, "wool")
    R, tin = d / 2, c.metal("tin")
    q = [disc(d, t, m)]
    if not bare:
        a = np.linspace(0, 2 * PI, 60, endpoint=False)
        q.append(stitches(np.c_[0 * a + t / 2, np.cos(a) * (R + .02), np.sin(a) * (R + .02) - R], np.c_[0 * a, np.cos(a), np.sin(a)], .9, .5, .14, c.thread(m), True))
    for r in np.linspace(.35, .8, rings):
        a = np.arange(26) * 2 * PI / 26
        x = Kit(c, q[0]).x(np.cos(a) * R * r, np.sin(a) * R * r - R)
        q.append(tube(np.c_[x, np.cos(a) * R * r, np.sin(a) * R * r - R], .16, 5, m, closed=True, up=(1, 0, 0)))
    q.append(spout(tin).move(t / 2, 0, 0))
    for a in (-90, 0, 180):                                     # loops for the sling
        b = math.radians(a)
        q.append(tube(path([(t / 2 - 2.0, 0, 0), (t / 2 - 1.8, 0, .75), (t / 2 + 1.8, 0, .75), (t / 2 + 2.0, 0, 0)], 8), .2, 5, tin).rot("x", a - 90).move(0, math.cos(b) * R, math.sin(b) * R - R))
    q.append(chain([(t / 2, .6, 3.3), (t / 2 + 1.2, 2.6, 2.6), (t / 2 + 1.5, 4.4, .2), (t / 2 + 1.0, 5.4, -1.4)], .9, .08, "iron wear=.4"))
    return join(q)


@item("canteen wood", "water", "round wooden canteen of the British 1790-1870 and others: painted staves, iron hoops, cork; mark: 'arrow', 'cross' or None", color="#53626e", mark="arrow")
def canteen_wood(c, d=18.5, t=9.5, mark=None, hoop="iron"):
    R, p = d / 2, c.color if " " in c.color else "paint %s under=wood wear=%.2f dirt=%.2f planks=.24" % (c.color, .3 + .6 * c.wear, .2 + .5 * c.wear)
    q = [turn([(0, .6), (R - 1.1, .6), (R - .9, 0), (R - .1, 0), (R + .22, t / 2), (R - .1, t), (R - .9, t), (R - 1.1, t - .8), (0, t - .8)], p, 32, .1, "x").move(0, 0, -R)]
    for x in (.9, t - 2.5):
        q.append(lathe([(R - .05, x), (R + .3, x), (R + .34, x + .8), (R + .3, x + 1.6), (R - .05, x + 1.6)], 32, c.metal(hoop), "x").move(0, 0, -R))
    k = t - .8
    if mark == "arrow":
        w = "paint #cfc8b4 wear=.5"
        q += [pad(rect(.7, 5, 0, 1, 0, -R), .04, w, .01, x=k), pad([(0, -R + 2.9), (-1.9, -R + .3), (-1.4, -R + .1), (0, -R + 1.9)], .04, w, .01, x=k), pad([(0, -R + 2.9), (1.9, -R + .3), (1.4, -R + .1), (0, -R + 1.9)], .04, w, .01, x=k)]
    elif mark:
        q.append(emblem(mark, 5, "paint #cfc8b4 wear=.5").move(k, 0, -R))
    q.append(turn([(1.5, -.4), (1.4, .7), (1.0, .9), (.9, 1.9), (0, 2.0)], "oak", 12).move(t / 2, 0, 0))
    m = c.leather("brown")
    a = np.radians(np.linspace(-215, 35, 26))
    q.append(band(np.c_[0 * a + t / 2, np.cos(a) * (R + .3), np.sin(a) * (R + .3) - R], 2.2, .25, m, np.c_[0 * a, np.cos(a), np.sin(a)]))
    for b in (-150, -90, -30):
        b = math.radians(b)
        q.append(box(.5, .9, 3.4, m, .1).rot("x", math.degrees(b)).rot("z", 0).move(t / 2, math.cos(b) * (R + .6), math.sin(b) * (R + .6) - R).bend(lambda P: P))
    return join(q)


def flask(c, rows, m, k=2.5, seg=26, back=.35):
    """oval flask from rows (z, half depth, half width); flattened towards the body"""
    d = max(r[1] for r in rows)
    p = stack([(z, a, b, d * .92) for z, a, b in rows], m, seg, k)
    return p.bend(lambda P: np.c_[np.where(P[:, 0] < d * .92, d * .92 + (P[:, 0] - d * .92) * (1 - back * (1 - (P[:, 1] / 9) ** 2)) - 0, P[:, 0]) - d * .92 * back * .0, P[:, 1:]]).move(-0.0, 0, 0)


@item("canteen tin", "water", "kidney-shaped soldered tin flask of the 18th century", color="tin")
def canteen_tin(c, w=17.0, h=19.0, d=6.2):
    m = c.metal(c.color if c.color in METAL else "tin")
    a, b = d / 2, w / 2
    q = [flask(c, [(-h, a, b * .92), (-h + .15, a * 1.04, b * .95), (-h + .3, a, b * .93), (-h * .6, a, b), (-h * .25, a, b), (-h * .1, a * .97, b * .9), (-.3, a * .8, b * .55), (0, a * .5, b * .25)], m, 2.6), spout(m, 1.2, 1.7, "oak", False).move(d * .46, 0, -.1)]
    for y, z, t in ((-b - .1, -h * .3, 90), (b + .1, -h * .3, -90), (-b * .97, -h * .82, 90), (b * .97, -h * .82, -90)):
        q.append(tube(path([(0, 0, -1), (0, -.8 * np.sign(-y), -.7), (0, -.8 * np.sign(-y), .7), (0, 0, 1)], 8), .16, 5, m).move(d * .46, y, z))
    q.append(cord([(d * .46, 1.0, 2.0), (d * .7, 2.6, 1.2), (d * .6, 4.6, -.6)], .13, "rope", twist=False))
    return join(q)


def belted(c, k, zs, w, m, hx, hy, xc, ex=2.5, t=.2, sew=False):
    """bands round an oval flask at the heights zs"""
    a = np.arange(28) * 2 * PI / 28
    o = ring(28, 1, k=ex)
    for z in zs:
        k.add(band(np.c_[xc + o[:, 0] * hx, o[:, 1] * hy, 0 * a + z], w, t, m, np.c_[o[:, 0] * hy, o[:, 1] * hx, 0 * a], closed=True))
    return k


@item("canteen german", "water", "German felt-covered flask 1893-1945 with cup on top, leather harness and snap hook; hangs from belt or bread bag", color="brown", cup="black")
def canteen_german(c, cup="black", h=19.0, hook_=True, strap="black"):
    m, l = c.cloth(c.color, "felt"), c.leather(strap)
    k = Kit(c, flask(c, [(-h, 2.8, 5.6), (-h + .5, 3.7, 6.9), (-h * .8, 4.0, 7.3), (-h * .45, 4.0, 7.2), (-h * .28, 3.7, 6.6), (-h * .16, 2.6, 4.6), (-h * .10, 1.5, 1.9), (0, 1.4, 1.5)], m))
    for y in (6.4,):
        k.add(*[snap("blued", .45).rot("z", 78).move(3.7, 6.9 - .02 * i, -7.4 - 2.2 * i) for i in range(3)])
    p = c.metal({"black": "#1d1d1c", "alu": "alu", "olive": "#50533a"}.get(cup, cup))
    k.add(stack([(-h * .27, 4.2, 7.5, 3.65), (-h * .27 + .15, 4.35, 7.65, 3.65), (-h * .05, 4.05, 7.1, 3.65), (.6, 3.7, 6.6, 3.65), (.95, 3.2, 5.9, 3.65), (1.0, 1.0, 2.0, 3.65)], p, 28, 2.5))
    k.add(tube(path([(7.4, -1.2, -.6), (8.3, -1.3, -.8), (8.4, -1.3, -3.6), (7.6, -1.2, -4.4)], 8), .15, 5, p), tube(path([(7.4, 1.2, -.6), (8.3, 1.3, -.8), (8.4, 1.3, -3.6), (7.6, 1.2, -4.4)], 8), .15, 5, p))
    F = [(7.9, 0, -h * .62), (7.95, 0, -h * .4), (8.15, 0, -h * .2), (7.9, 0, .3), (6.2, 0, 1.35), (2.0, 0, 1.5), (.3, 0, .8)]
    k.add(band(path([(3.7, 0, -h - .25), (6.8, 0, -h + .3), (7.75, 0, -h * .85)] + F, 26), 1.8, .22, l, [(1, 0, .2)] * 18 + [(.3, 0, 1)] * 8))
    belted(c, k, (-h * .62,), 1.8, l, 4.2, 7.45, 3.72)
    k.add(buckle(1.9, None, "frame", c.metal("iron")).move(8.0, 0, -h * .33))
    if hook_:
        k.add(hook(5.2, c.metal("iron")).rot("x", 180).move(.4, 0, .6))
    return k


@item("canteen us", "water", "US canteen 1910-1975 in its canvas cover, hooked to the belt", color="khaki")
def canteen_us(c, h=19.5, cap="alu", z=-2.0):
    m, sn = c.cloth(kind="canvas"), c.metal("oldbronze")
    k = Kit(c, flask(c, [(-h, 3.0, 5.7), (-h + .5, 3.9, 6.8), (-h * .75, 4.1, 7.2), (-h * .35, 4.0, 7.0), (-h * .2, 3.4, 6.0), (-h * .11, 2.2, 3.4), (-h * .07, 1.6, 1.9)], m))
    k.add(turn([(1.35, -2.0), (1.35, -.9), (1.75, -.8), (1.75, 1.1), (1.55, 1.35), (0, 1.4)], c.metal(cap), 16).move(3.7, 0, 0), chain([(3.7, 1.2, 1.3), (4.6, 2.9, .4), (4.4, 3.4, -2.6)], .8, .08))
    for s in (1, -1):                                           # the two flaps of the cover
        g = np.array([[(0, s * (1.9 + 3.8 * f), -2.2 - 1.1 * f - 7.0 * u * (1 - .35 * (2 * f - 1) ** 2)) for f in np.linspace(0, 1, 7)] for u in np.linspace(0, 1, 6)])
        X = k.x(g[..., 1], g[..., 2], np.nan)
        g[..., 0] = np.where(np.isnan(X), np.nanmin(X), X) + .06
        k.q.append(sheet(g, .18, m))
        k._t = None
        k.on(snap(sn, .62), s * 3.5, -7.6)
    k.sew([(0, -4.5), (0, -h + 1.5)])
    a = np.linspace(-1, 1, 13)
    k.strap([(y * 6.6, -9.4) for y in a], .9, .1, m)
    k.add(tube(path([(.25, -2.2, -3), (.3, -2.2, 0), (.3, -1.2, 1.6), (.3, 1.2, 1.6), (.3, 2.2, 0), (.25, 2.2, -3)], 14), .17, 5, c.metal("blued")))
    p = k.part.move(0, 0, z)
    return Kit(c, p)


@item("canteen british", "water", "British enamelled bottle 1903-1945 in khaki felt, held by a web carrier", color="khaki", carrier="web")
def canteen_british(c, h=18.5, carrier="web"):
    m, w = c.cloth(c.color, "felt"), c.cloth(carrier) if carrier in CLOTH else c.leather(carrier)
    k = Kit(c, flask(c, [(-h, 3.2, 6.5), (-h + .5, 3.7, 7.2), (-h * .7, 3.9, 7.7), (-h * .3, 3.8, 7.5), (-h * .13, 3.0, 5.6), (-h * .05, 1.6, 2.2)], m))
    k.add(spout(c.metal("#2f4358"), 1.2, 1.4, "oak", True).move(3.6, 0, -.9), cord([(3.6, .3, 2.1), (5.2, 2.6, 1.3), (5.0, 4.6, -2.0)], .12, "rope", twist=False))
    belted(c, k, (-h * .36, -h * .74), 2.3, w, 4.05, 7.9, 3.62)
    for y in (-4.4, 4.4):
        k.strap([(y, -1.2), (y, -h + .4)], 2.3, .2, w)
    k.strap([(0, -h * .33), (0, -h + .4)], 2.0, .2, w)
    return k.on(buckle(2.2, 2.2, "slide", c.metal("brass")), -4.4, -h * .2).on(buckle(2.2, 2.2, "slide", c.metal("brass")), 4.4, -h * .2)


@item("canteen soviet", "water", "Soviet aluminium flask in a laced cloth cover, on the belt", color="pea")
def canteen_soviet(c, h=18.5, z=-1.0):
    m = c.cloth(kind="cotton")
    k = Kit(c, rough(flask(c, [(-h, 3.0, 5.6), (-h + .5, 3.7, 6.5), (-h * .7, 3.9, 6.8), (-h * .35, 3.8, 6.5), (-h * .2, 3.0, 5.0), (-h * .12, 2.1, 2.7), (-h * .03, 1.9, 2.1)], m), .14, 5, 2))
    k.add(turn([(1.2, -1), (1.2, .4), (1.5, .5), (1.5, 1.9), (0, 2.0)], c.metal("alu"), 14).move(3.5, 0, 0))
    k.strap([(-6.2, -h * .30), (0, -h * .25), (6.2, -h * .30)], .9, .12, m)
    k.on(button("horn", .55), 1.6, -h * .27).sew([(0, -h * .4), (0, -h + 1)])
    p = Kit(c, k.part.move(0, 0, z - 2))
    return p.loops((0,), 3.4, -5, 2.6, m)


@item("canteen japanese", "water", "Japanese flask type 94, olive paint, web harness, corked cap", color="#4e5036")
def canteen_japanese(c, h=20.0, strap="khaki"):
    m, w = c.metal(c.color), c.cloth(strap)
    k = Kit(c, flask(c, [(-h, 3.0, 5.4), (-h + .5, 3.7, 6.2), (-h * .7, 3.9, 6.6), (-h * .3, 3.7, 6.2), (-h * .15, 2.7, 4.4), (-h * .06, 1.6, 1.9)], m))
    k.add(turn([(1.3, -1.6), (1.3, .2), (1.6, .3), (1.6, 1.6), (0, 1.9)], c.metal("alu"), 14).move(3.6, 0, 0))
    belted(c, k, (-h * .3, -h * .72), 1.7, w, 4.0, 6.75, 3.6)
    for y in (-3.6, 3.6):
        k.strap([(y, -h * .13), (y, -h + .3)], 1.7, .16, w)
    return k.on(buckle(1.8, None, "frame", c.metal("blued")), 0, -h * .3, turn=90)


@item("bidon", "water", "French two-litre bidon of 1877-1940 with two spouts, cloth-covered", color="horizon")
def bidon(c, h=18.0, w=17.5, strap="brown"):
    m = c.cloth(c.color, "wool")
    k = Kit(c, flask(c, [(-h, 4.0, w * .42), (-h + .6, 4.7, w * .47), (-h * .6, 5.0, w * .5), (-h * .3, 4.9, w * .48), (-h * .12, 4.0, w * .38), (-.4, 2.4, w * .24)], m, 2.3))
    k.add(spout(c.metal("tin"), 1.5, 2.0).move(4.6, -3.0, -1.3), spout(c.metal("tin"), .75, 2.2, "oak", False).rot("x", -14).move(4.6, 3.6, -1.4))
    l = c.leather(strap)
    k.strap([(-w * .2, -2.4), (-w * .2, -h + .5)], 1.8, .2, l).F
    k.strap([(w * .2, -2.4), (w * .2, -h + .5)], 1.8, .2, l)
    return k.sew([(0, -2.6), (0, -h + 1)])


@item("gourd", "water", "bottle gourd with a cord round its waist and a wooden stopper (Japan, China, Ottoman, Africa)", color="#a8703a")
def gourd(c, h=24.0, d=12.5, waist=.42, burn=None):
    m = c.color if " " in c.color else "lacquer %s rough=.45 coat=.25 var=.3" % c.color
    R = d / 2
    pr = [(0, -h), (R * .55, -h * .985), (R * .92, -h * .88), (R, -h * .74), (R * .84, -h * .58), (R * waist, -h * .44), (R * .56, -h * .33), (R * .62, -h * .24), (R * .46, -h * .13), (R * .20, -h * .06), (R * .17, 0), (0, .02)]
    p = lathe(path(pr, 34), 26, m).move(R * .92, 0, 0)
    q = [rough(p, .12, 6, 1), turn([(R * .13, -.6), (R * .24, .2), (R * .27, 1.2), (R * .12, 1.7), (0, 1.8)], c.wood("oak"), 12).move(R * .92, 0, 0)]
    a = np.arange(20) * 2 * PI / 20
    for z in (-h * .455, -h * .43):
        q.append(cord(np.c_[R * .92 + np.cos(a) * (R * waist + .2), np.sin(a) * (R * waist + .2), 0 * a + z], .28, "silk #8c2a1c" if burn else "rope #8d7a55", True))
    q.append(cord([(R * .92 + R * waist * .9, .8, -h * .44), (R * 1.7, 2.6, -h * .56), (R * 1.75, 2.9, -h * .8)], .22, "silk #8c2a1c" if burn else "rope #8d7a55"))
    q.append(cord([(R * .92, -R * waist, -h * .43), (R * .6, -R * .75, -h * .2), (.6, -1.2, 1.5), (.3, 0, 4)], .22, "silk #8c2a1c" if burn else "rope #8d7a55"))
    return join(q)


@item("calabash", "water", "round calabash bottle in a net of cords (Sahel, East Africa, Amazon)", color="#b07a3c")
def calabash(c, d=19.0, neck=8.0, net=True, cap="straw"):
    m, R = "lacquer %s rough=.5 coat=.15 var=.35" % c.color if " " not in c.color else c.color, d / 2
    pr = [(0, -d - neck), (R * .5, -d * .97 - neck), (R * .9, -d * .78 - neck), (R, -d * .5 - neck), (R * .84, -d * .22 - neck), (R * .45, -neck * 1.02), (R * .22, -neck * .55), (R * .18, 0), (0, .02)]
    x = R * .95
    q = [rough(lathe(path(pr, 30), 28, m).move(x, 0, 0), .15, 7, 2), turn([(R * .2, -1.2), (R * .26, 0), (R * .22, 1.6), (0, 2.1)], cap, 12).move(x, 0, 0)]
    if net:
        f = lambda t: (np.interp(t, [0, .2, .5, .8, 1], [R * .5, R * .92, R * 1.02, R * .8, R * .24]), np.interp(t, [0, .2, .5, .8, 1], [-d * .97, -d * .8, -d * .5, -d * .18, neck * .35]) - neck)
        for s in (1, -1):
            for i in range(9):
                t = np.linspace(0, 1, 12)
                r, z = f(t)
                a = i * 2 * PI / 9 + s * t * 1.5
                q.append(wire(np.c_[x + np.cos(a) * (r + .15), np.sin(a) * (r + .15), z], .17, "rope #7d6a48", seg=4))
        for t in (0, 1):
            r, z = f(np.array([t]))
            a = np.arange(16) * 2 * PI / 16
            q.append(cord(np.c_[x + np.cos(a) * (r + .2), np.sin(a) * (r + .2), 0 * a + z], .3, "rope #7d6a48", True))
    q.append(cord([(x, -R * .24, -neck * .5), (x * .6, -1.6, 0), (.3, 0, 4)], .28, "rope #7d6a48"))
    return join(q)


@item("water skin", "water", "goat skin for water, tied legs, on a strap", color="#4a3524")
def water_skin(c, w=22.0, h=44.0, d=13.0):
    m = c.color if " " in c.color else "leather %s rough=.45 wear=.3 dirt=.4" % LEATHER.get(c.color, c.color)
    p = sack(w, h, d, m, .16, 5.0, 7, c.seed, 36, .5)
    q = [p]
    for y, z, l in ((-w * .40, -h * .22, 6), (w * .40, -h * .22, 6), (-w * .32, -h * .86, 7), (w * .32, -h * .86, 7)):
        t = np.linspace(0, 1, 7)
        s = np.sign(y)
        q.append(tube(np.c_[d * .42 + t * 1.2, y + s * t * l * .7, z - t * l * (.5 if z > -h / 2 else .75)], np.interp(t, [0, .5, .7, 1], [2.4, 1.2, .75, 1.25]), 9, m))
        q.append(cord(np.c_[np.cos(np.arange(8) * PI / 4) * .95, np.sin(np.arange(8) * PI / 4) * .95 * .75, np.sin(np.arange(8) * PI / 4) * .6] + (d * .42 + .85, y + s * l * .5, z - l * (.35 if z > -h / 2 else .52)), .2, "rope", True))
    return join(q)


# ================================================================ bags
@item("haversack", "bags", "linen or canvas food bag with a flap and buttons, 1700-1900; tarred black for the Union", color="linen")
def haversack(c, w=28.0, h=26.0, d=6.5, fill=7.0, drop=.56, buttons=3, bmat="horn", shape="square", patch=False):
    m = c.stuff(kind="linen" if c.color not in ("tarred", "black") else "leather")
    k = Kit(c, soft(w, h, d, m, fill, c.seed, "corners"))
    k.flap(w * .98, h * drop, 0, shape, 1.2 if shape == "square" else .6, .2, m, stiff=.25, slope=.35, sew=.8, cols=19, n=14)
    for y in (np.linspace(-.36, .36, buttons) * w if buttons > 1 else [0] * buttons):
        k.on(button(bmat, .8), y, -h * drop * SHAPES[shape](np.array([2 * y / w]))[0] + 1.5)
    if patch:
        k.patch(rect(7, 6, .6, 2, w * .2, -h * .8), .1, c.cloth("sand", "linen"), sew=.5)
    for y in (-1, 1):                                           # the strap is sewn to the upper corners
        k.add(sheet(np.array([[(.9 + .02 * z, y * w * .43 + u * 2.3, z) for u in (-1, 0, 1)] for z in (2.2, 1.2, .2, -2.2)]), .2, m))
    return k


@item("bread bag", "bags", "German and Austrian bag on the belt, two straps and loops, 1887-1945", color="feldgrau", strap="black")
def bread_bag(c, w=23.0, h=22.0, d=5.5, strap="black", fill=6.0):
    m, l, i = c.cloth(kind="canvas"), c.leather(strap), c.metal("iron")
    k = Kit(c, soft(w, h, d, m, fill, c.seed + 4, "top", form=((0, .9, .8), (.4, 1, 1), (1, 1, 1))).move(0, 0, -2.4))
    k.flap(w * .95, h * .96, 0, "square", 3.0, .2, m, stiff=.35, slope=.3, sew=.7, cols=19, n=14)
    for y in (-w * .27, w * .27):
        k.strap([(y, -5.5), (y, -h * .62 - 2.4)], 1.5, .2, l, tip="round", holes=2)
        k.on(buckle(1.6, None, "frame", i), y, -h * .5 - 2.4)
        k.strap([(y - 1.3, -7.6), (y + 1.3, -7.6)], 1.2, .2, l)
        k.add(dring(2.0, i, .15).move(.9, y, -1.4))
    k.loops((-w * .34, w * .34), 3.2, -3.4, 2.7, m)
    return k.add(hook(4.4, i).rot("x", 180).move(.1, 0, -2.4))


@item("musette", "bags", "French bag of the World Wars; also a plain shoulder bag", color="khaki")
def musette(c, w=29.0, h=27.0, d=7.5, fill=9.0):
    return haversack(c, w, h, d, fill, .5, 2, "horn", "square")


@item("gas mask bag", "bags", "side bag for a gas mask: British 1937, Soviet, US, Japanese", color="khaki")
def gas_bag(c, w=25.0, h=25.0, d=9.0, fill=12.0, fix="snap", metal="oldbronze", pocket=True):
    m = c.cloth(kind="canvas")
    k = Kit(c, soft(w, h, d, m, fill, c.seed + 7, "corners", r=1.4))
    k.flap(w * .99, h * .46, 0, "square", .9, .22, m, stiff=.5, slope=.25, sew=.6, cols=17, n=12)
    for y in (-w * .22, w * .22):
        k.strap([(y, -h * .30), (y, -h * .46 - 1.6)], 2.0, .18, m, tip="round")
        k.on(snap(c.metal(metal), .6) if fix == "snap" else button("horn", .8), y, -h * .46 - .6)
    if pocket:
        k.patch(rect(8.5, 9.5, .8, 2, w * .2, -h * .74), .3, m, sew=.5, stiff=.3)
    for y in (-1, 1):
        k.add(buckle(3.4, 3.0, "slide", c.metal("brass")).move(d * .35, y * (w / 2 - 1.6), .8))
    return k


@item("satchel", "bags", "leather or canvas shoulder bag with two straps: officers, couriers, scouts", color="brown")
def satchel(c, w=30.0, h=22.0, d=8.0, plate=None, metal="brass", drop=.80, hard=True):
    m = c.stuff(kind="leather")
    k = pouch(c, w, h, d, drop, "square", m, over=.4, fr=2.6, t=.3, swell=.8, r=1.3, cols=19, sew=.6) if hard else Kit(c, soft(w, h, d, m, 9, 2, "corners"))
    if not hard:
        k.flap(w, h * drop, 0, "square", 2.4, .25, m, stiff=.4, cols=19, sew=.6)
    for y in (-w * .28, w * .28):
        k.strap([(y, -.8), (y, -h * .97)], 2.0, .24, c.leather(None if c.color in LEATHER else "brown"), tip="point", holes=3)
        k.on(buckle(2.1, None, "frame", c.metal(metal)), y, -h * .72)
    if plate:
        k.on(plaque(plate, 5.5, c.metal(metal)), 0, -h * .42, flat=.8)
    for y in (-1, 1):
        k.add(dring(2.6, c.metal(metal), .18).rot("x", 180).move(d * .4, y * (w / 2 - 1.4), .2))
    return k


@item("map case", "bags", "flat officer's case with a window flap", color="brown")
def map_case(c, w=21.0, h=25.0, d=2.6, metal="brass"):
    m = c.stuff(kind="leather")
    k = pouch(c, w, h, d, .96, "square", m, over=.4, fr=2.0, t=.28, swell=.5, r=.8, cols=17, sew=.5)
    k.strap([(0, -h * .62), (0, -h * 1.0)], 2.0, .24, m, tip="point", holes=3)
    k.on(buckle(2.1, None, "frame", c.metal(metal)), 0, -h * .80)
    for y in (-1, 1):
        k.strap([(y * 5, .2), (y * 5, -4)], 2.0, .2, m)
        k.add(dring(2.2, c.metal(metal), .16).rot("x", 180).move(d * .5, y * 5, .3))
    return k


@item("letter bag", "bags", "courier's mail bag with a long flap, badge and brass lock", color="tan")
def letter_bag(c, w=36.0, h=27.0, d=11.0, plate="horn"):
    k = satchel(c, w, h, d, plate, "brass", .72)
    return k.add(*[pad(rect(8, 5.4, .1, 1, y, z), .06, "paper #d8ccb0 dirt=.3", .01).rot("x", a).move(d * .35 + x, 0, 0) for y, z, a, x in ((-9, 1.0, 7, 0), (4, 1.3, -5, 1.6), (9, .7, -11, .8))])


@item("medic bag", "bags", "first-aid shoulder bag with a red cross", color="od")
def medic_bag(c, w=26.0, h=20.0, d=10.0, ground="#d9d3c4", cross="#a02420"):
    m = c.stuff(kind="canvas")
    k = Kit(c, soft(w, h, d, m, 14, 5, "corners", r=1.2))
    k.flap(w, h * .72, 0, "square", 1.4, .25, m, stiff=.6, cols=17, sew=.6)
    if ground:
        k.patch(oval(10, 10, 24, 0, -h * .40), .1, "cotton %s dirt=.3" % ground, stiff=.6)
    for a, b in ((7, 2.3), (2.3, 7)):
        k.patch(rect(a, b, .05, 1, 0, -h * .40), .1 if a > b else .11, "cotton %s dirt=.2" % cross, stiff=.6)
    for y in (-w * .33, w * .33):
        k.strap([(y, -h * .45), (y, -h * .86)], 2.0, .2, m, tip="point")
        k.on(buckle(2.1, 1.8, "loop", c.metal("brass")), y, -h * .74)
    return k


# ================================================================ packs (origin: middle of the back)
def bendto(p, P, N=(1, 0, 0)):
    """a part modelled along Y is laid along the line P; its front (+X) looks to N"""
    P = np.asarray(P, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    y0, y1 = p.v[:, 1].min(), p.v[:, 1].max()
    s = (p.v[:, 1] - y0) / (y1 - y0) * d[-1]
    T = np.gradient(P, d, axis=0)
    N = np.broadcast_to(np.asarray(N, float), P.shape)
    at = lambda A: np.stack([np.interp(s, d, A[:, k]) for k in range(3)], 1)
    c, t, n = at(P), at(T), at(N)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = n - t * (n * t).sum(1, keepdims=True)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = p.copy()
    q.v = c + n * p.v[:, :1] + np.cross(n, t) * p.v[:, 2:]
    return q


def wool(c, name, kind="wool"):
    return text(kind, name, CLOTH, wear=.15 + .4 * c.wear, dirt=.15 + .5 * c.wear)


def horseshoe(c, w, h, r, m, sm, d, metal="brass", n=5, zlow=.72):
    """a coat rolled round the top and sides of a pack w x h (top of the pack at z = 0)"""
    L = 2 * h * zlow + w
    o = rect(w + 2 * r - .6, 2 * h, r + 4.5, 6, 0, -h + r - .3)
    o = o[np.argsort(np.arctan2(o[:, 0], o[:, 1]))]
    o = np.array([q for q in o if q[1] > -h * zlow])
    o = np.concatenate([[(o[0][0], -h * zlow)], o, [(o[-1][0], -h * zlow)]])[::-1]
    p = roll(L * 1.05, r, m, tuple(np.linspace(-.72, .72, n)), sm, 1.6, 3, 3.2, .09, 28, metal, squash=.92)
    return bendto(p, np.c_[np.full(len(o) * 4, max(0, d * .5 - r)), path(o, len(o) * 4)], (1, 0, 0))


@item("knapsack", "packs", "soldier's pack 1750-1918. body: fur (goat, calf), leather, painted, canvas; roll: colour of the blanket on top; coat: colour of a coat rolled round it; tin: mess tin", color="#6b4a30", body="fur", roll="grey", strap="white")
def knapsack(c, w=33.0, h=32.0, d=10.5, body="fur", drop=.95, straps=3, strap="white", roll=None, coat=None, tin=None, plate=None, metal="brass", rr=6.0, piping=None, hair=2.6, pied=0.0):
    sm = c.leather(strap)
    m = {"fur": "hide %s dirt=.3" % LEATHER.get(c.color, c.color), "leather": c.leather(), "painted": c.leather(rough=.42), "canvas": c.cloth()}[body] if " " not in c.color else c.color
    lid = m
    k = pouch(c, w, h, d, drop, "square", m, lid, over=.5, fr=1.6, t=.3, swell=.9, r=1.6, cols=19, sew=.6 if body != "fur" else 0, step=3.0)
    if piping:
        F = seam(k.lid.F, .1, "lbr", .3)
        k.add(tube(F, .22, 6, c.leather(piping)))
    base = k.part
    if body == "fur":
        dark = m.split()[1]
        k.add(fur(base, 1900, hair, "hair %s rough=.8" % dark, seed=c.seed, where=lambda P: (P[:, 0] > 1.2) * 1.0, w=.55, patch=pied))
    for y in (np.linspace(-.30, .30, straps) * w if straps > 1 else [0.0] * straps):
        k.strap([(y, -h * .50), (y, -h * .985)], 1.8, .24, sm, tip="point", lift=.35 if body == "fur" else 0)
        k.on(buckle(1.9, None, "frame", c.metal(metal)), y, -h * .80, lift=.1)
    if plate:
        k.on(plaque(plate, 9, c.metal(metal)), 0, -h * .40, lift=.3)
    if roll:
        k.add(globals()["roll"](w + 4, rr, wool(c, roll), (-.62, 0, .62), sm, 1.9, c.seed, metal=metal).move(max(.0, d * .5 - rr), 0, rr - .6))
    if coat:
        k.add(horseshoe(c, w, h, 4.6, wool(c, coat), sm, d, metal))
    if tin:
        q = mess_tin(c, tin) if isinstance(tin, str) else mess_tin(c)
        k.add(q.part.move(d + 1.2 if not roll else d * .35 + rr * 1.55, 0, -h * .10 if not roll else rr + 4.5))
    return Kit(c, k.part.move(0, 0, h / 2))


@item("mess tin", "tools", "D-shaped mess tin 1810-1915 (British, Russian, Prussian), black or tinned, strapped", color="black")
def mess_tin(c, color=None, w=16.5, h=13.0, d=8.5):
    p = {"black": "paint #1d1c1a wear=%.2f rough=.45" % (.3 + .6 * c.wear), "tin": c.metal("tin")}.get(color or c.color) or c.metal(color or c.color)
    k = Kit(c, stack([(-h, d * .48, w * .47, d / 2), (-h + .3, d / 2, w / 2, d / 2), (-h * .34, d / 2, w / 2, d / 2)], p, 28, 3.2), stack([(-h * .34, d / 2 + .16, w / 2 + .16, d / 2), (-.5, d / 2 + .14, w / 2 + .14, d / 2), (-.12, d * .47, w * .47, d / 2), (0, d * .30, w * .30, d / 2)], p, 28, 3.2))
    k.add(tube(path([(d * .5, -w / 2 - .2, -h * .5), (d * .5, -w / 2 - .7, -h * .2), (d * .5, 0, 1.0), (d * .5, w / 2 + .7, -h * .2), (d * .5, w / 2 + .2, -h * .5)], 20), .16, 5, c.metal("iron")))
    b = c.leather("black" if "1d1c1a" not in p else "brown")
    k.strap([(d * .5, 0, .35), (d + .1, 0, -.2), (d + .3, 0, -h * .5), (d * .9, 0, -h - .1)], 1.6, .2, b)
    return k


@item("mess kit", "tools", "German kidney mess kit 1931 (also 1915, Soviet), strapped", color="#4c5240")
def mess_kit(c, w=16.0, h=15.0, d=9.0, strap="black"):
    p = c.metal(c.color)
    k = Kit(c, stack([(-h, d * .46, w * .46, d / 2), (-h + .35, d / 2, w / 2, d / 2), (-h * .42, d / 2, w / 2, d / 2)], p, 30, 2.7), stack([(-h * .42, d / 2 + .2, w / 2 + .2, d / 2), (-h * .42 + .35, d / 2 + .28, w / 2 + .28, d / 2), (-h * .42 + .7, d / 2 + .14, w / 2 + .14, d / 2), (-.6, d / 2 + .1, w / 2 + .1, d / 2), (-.1, d * .46, w * .46, d / 2), (0, d * .3, w * .3, d / 2)], p, 30, 2.7))
    k.add(tube(path([(d * .5, -w / 2 - .15, -h * .3), (d * .5, -w / 2 - .9, -h * .1), (d * .5, -w * .2, 1.2), (d * .5, w * .2, 1.2), (d * .5, w / 2 + .9, -h * .1), (d * .5, w / 2 + .15, -h * .3)], 22), .18, 5, c.metal("iron")))
    k.strap([(y, -h * .2) for y in (-1.1, 1.1)], 5.5, .16, p)
    k.strap([(d * .45, 0, .3), (d + .2, 0, -.1), (d + .35, 0, -h * .4), (d + .2, 0, -h * .8), (d * .5, 0, -h - .15)], 1.6, .2, c.leather(strap))
    k.on(buckle(1.7, None, "frame", c.metal("iron")), 0, -h * .62)
    return k


@item("web pack", "packs", "square canvas pack: British 1908 and 1937 (w=28, h=26), US, Japanese; sheet: colour of a rolled ground sheet under the lid", color="khaki")
def web_pack(c, w=33.0, h=35.0, d=11.0, drop=.52, sheet_=None, metal="brass", straps=2, side=True, mug=False):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, drop, "square", m, over=.4, fr=1.0, t=.26, swell=1.4, r=1.4, cols=19, sew=.7, step=2.6, stiff=.6)
    k.q[0] = rough(k.q[0], .22, 7, c.seed + 2)
    if sheet_:
        k.add(roll(w * .9, 4.2, text("rubber" if sheet_ == "rubber" else "cotton", sheet_, CLOTH) if sheet_ != "rubber" else "rubber #3a3a30", (-.5, .5), m, 2.2, 4, metal=metal, turns=3).move(d - .5, 0, -5.0))
    for y in (np.linspace(-.27, .27, straps) * w if straps > 1 else [0]):
        k.strap([(y, -h * drop + 5), (y, -h * .985)], 2.5, .22, m, sew=True)
        k.on(buckle(2.5, 2.6, "slide", c.metal(metal)), y, -h * drop - 3.2)
    if side:
        for y in (-1, 1):
            k.add(buckle(2.6, 2.6, "slide", c.metal(metal)).rot("z", 90 * y).move(d * .5, y * w / 2, -3.5), band([(d * .5, y * (w / 2 + .1), -5), (d * .5, y * (w / 2 + .05), -h + 3)], 2.5, .2, m, (0, y, 0)))
    if mug:
        k.add(mug_(c).rot("x", 25).move(d + .4, w * .30, -h * .86))
    return Kit(c, k.part.move(0, 0, h / 2))


def mug_(c, color="#d8d5c8", d=8.5, h=7.5):
    p = "paint %s wear=.4 rough=.3" % color
    q = lathe([(0, 0), (d / 2 - .2, 0), (d / 2, .2), (d / 2, h - .2), (d / 2 + .15, h), (d / 2 - .2, h), (d / 2 - .25, .5), (0, .4)], 20, p)
    return (q + tube(path([(d / 2, 0, h * .8), (d / 2 + 2.2, 0, h * .7), (d / 2 + 2.0, 0, h * .3), (d / 2, 0, h * .2)], 9), .3, 5, p)).move(d / 2, 0, -h)


ITEMS["mug"] = (lambda c, d=8.5, h=7.5: mug_(c, CLOTH.get(c.color, c.color), d, h), dict(color="#d8d5c8"), "tools", "enamel mug hanging by its handle; white, blue, green")


@item("musette us", "packs", "US field bag 1936, on the back or at the hip", color="khaki")
def musette_us(c, w=31.0, h=29.0, d=11.0, fill=12.0):
    m = c.cloth(kind="canvas")
    k = Kit(c, soft(w, h, d, m, fill, c.seed + 9, "top", r=1.6))
    k.flap(w * .98, h * .56, 0, "square", 1.4, .24, m, stiff=.45, slope=.2, sew=.7, cols=19, n=13)
    for y in (-w * .25, w * .25):
        k.strap([(y, -h * .36), (y, -h * .93)], 2.4, .2, m, tip="point", sew=True)
        k.on(buckle(2.5, 2.2, "loop", c.metal("oldbronze")), y, -h * .68)
    for y in (-1, 1):
        k.add(dring(2.8, c.metal("oldbronze"), .18).rot("x", 180).move(.8, y * (w / 2 - 2.5), .1))
    return Kit(c, k.part.move(0, 0, h / 2))


@item("haversack us", "packs", "US pack 1910-1928 with mess tin pouch and long blanket roll; shovel: True", color="khaki")
def haversack_us(c, w=26.0, h=31.0, d=9.5, long=True, shovel=True):
    m, i = c.cloth(kind="canvas"), c.metal("oldbronze")
    k = Kit(c, rough(rbox(w, h, d, 2.6, m, 2.4), .35, 7, 3))
    k.flap(w * .95, h * .50, 0, "square", 1.2, .24, m, stiff=.3, sew=.6, cols=17)
    q = pouch(c, 17, 15.5, 3.6, .55, "point", m, over=.3, fr=1, t=.22, swell=.9, r=1.6, cols=13)     # meat can pouch
    q.on(snap(i, .6), 0, -6.2)
    k.add(q.part.move(d + .3, 0, -.8))
    for z in (-h * .60, -h * .76, -h * .92):
        k.strap([(-w * .5, z), (w * .5, z)], 2.0, .2, m)
        k.on(buckle(2.1, None, "slide", i), w * .22, z, turn=90)
    if long:
        r = roll(27, 6.2, wool(c, "#6b6440", "cotton"), (-.5, .35), m, 2.0, 5, metal=i, squash=.75).rot("x", 90).move(0, 0, -h - 12.5)
        k.add(r)
    if shovel:
        k.add(spade(c, "us 1910", carrier=c.color).part.move(d + .2, 0, -h * .52))
    return Kit(c, k.part.move(0, 0, h / 2))


@item("sidor", "packs", "Soviet and Russian sack pack with a knotted strap (also Chinese, Viet Minh)", color="pea")
def sidor(c, w=33.0, h=36.0, d=19.0, roll=None):
    m = c.cloth(kind="canvas")
    k = Kit(c, sack(w, h, d, m, .20, 4.5, 9, c.seed + 1).move(0, 0, 0))
    for s in (1, -1):                                           # chest strap end and lower strap
        k.add(band(path([(d * .30, 0, .2), (1.4, s * 5, 1.0), (.3, s * 8.0, -1.5)], 9), 3.0, .25, m, (.2, 0, 1)))
    if roll:
        k.add(globals()["roll"](w * 1.02, 5.0, wool(c, roll), (-.5, .5), m, 1.8, 2, squash=.9).move(2, 0, 1.5))
    return Kit(c, k.part.move(0, 0, h * .48))


@item("assault pack", "packs", "German A-frame with mess kit, camouflage tent roll and coat, 1939-45; coat: colour of a rolled coat round it", color="olive")
def assault_pack(c, coat=None, tent="splinter"):
    w = c.cloth("olive")
    k = Kit(c)
    for a, b in (((-9, 15), (9, -13)), ((9, 15), (-9, -13)), ((-10, 15), (10, 15)), ((-12, -13), (12, -13))):
        P = np.array([(0, *a), (0, *b)], float)
        k.add(band(np.array([P[0] + (P[1] - P[0]) * t for t in np.linspace(0, 1, 9)]), 2.6, .3, w))
    k.add(mess_kit(c).part.scale((.98, .95, .95)).move(.5, 0, 14.5))
    k.add(roll(33, 5.6, splinter(c) if tent == "splinter" else wool(c, tent, "cotton"), (-.55, .55), c.leather("black"), 1.7, 6, metal="iron wear=.4").move(.4, 0, -7.2))
    k.add(Kit(c, soft(21, 13, 4.5, c.cloth("feldgrau"), 9, 4, "top")).part.move(.3, 0, -.5))
    if coat:
        k.add(horseshoe(c, 26, 30, 4.4, wool(c, coat), c.leather("black"), 9, "iron wear=.4").move(0, 0, 15.5))
    return k


def splinter(c, base="#8a8763", green="#4a5a3c", brown="#5f4a35"):
    """German splinter camouflage as a material"""
    name = "gear splinter %s %.2f" % (base, c.wear)
    if name not in mat.DEFINED:
        def fn(nm):
            n = mat.Net(nm)
            v = n.put("ShaderNodeMapping", Vector=n.attr("rest"), Scale=(1.0, 1.0, .55), Rotation=(.3, .5, .4))
            a = n.voronoi(1.05, v, "F1", 1)
            s = n.put("ShaderNodeSeparateColor", None, 0, Color=a)
            col = n.mix(n.ramp(s, .50, .505, smooth=False), mat.rgb(base), mat.rgb(green))
            col = n.mix(n.ramp(s, .78, .785, smooth=False), col, mat.rgb(brown))
            r = n.ramp(n.noise(1.2, 3, .6), .3, .7, .75, 1.15)
            col = n.mix(1.0, col, n.put("ShaderNodeCombineColor", Red=r, Green=r, Blue=r), "MULTIPLY")
            wa = n.math("MULTIPLY", n.wave(8, n.uv(1.0), "X", .6), n.wave(8, n.uv(1.0), "Y", .6))
            return n.finish(mat.grime(n, col, .2 + .4 * c.wear), .85, 0, n.bump(n.noise(2.5, 5, .6), .25, .08, n.bump(wa, .3, .01)), Sheen_Weight=.05)
        mat.define(name, fn)
    return name


@item("radio scr-300", "packs", "US backpack radio 1943 (prc=True: PRC-25 of Vietnam) with aerial and handset", color="#4e5138")
def radio(c, w=29.0, h=42.0, d=13.0, prc=False, aerial=95.0):
    p, b = c.metal(c.color), c.metal("park")
    w, h, d = (27.0, 28.0, 10.0) if prc else (w, h, d)
    k = Kit(c, rbox(w, h, d, .8, p, 9), rbox(w + .5, 1.0, d + .5, .3, p, 9).move(-.25, 0, -h * .42), rbox(w + .5, 1.0, d + .5, .3, p, 9).move(-.25, 0, -.8))
    for y in (-1, 1):
        for z in (-h * .44, -h * .97):
            k.add(pad(rect(1.6, 3.4, .3, 2), .6, b, .1).rot("z", 90 * y).move(d * .5, y * (w / 2 + .2), z + 1.5))
    for i, (y, r) in enumerate(((-9, 1.4), (-4.5, 1.0), (0, 1.9), (5, 1.0), (9, 1.4))):
        k.add(turn([(r, 0), (r, 1.2), (r * .7, 1.5), (0, 1.5)], b, 12).move(d * .5, y * w / 29, 0))
    if aerial:
        k.add(turn([(1.2, 0), (1.2, 2.5), (.5, 3.4), (.35, 6), (0, 6)], b, 10).move(d * .3, w * .38, 0), tube(np.c_[np.full(9, d * .3), w * .38 + np.linspace(0, 1, 9) ** 2 * 7, 5 + np.linspace(0, aerial, 9)], np.linspace(.22, .10, 9), 5, "blued"))
    x = d + .1
    k.add(rbox(4.6, 21, 3.6, 1.2, "rubber #191918", 6).bend(lambda P: np.c_[P[:, 0] + .012 * (P[:, 2] + 10.5) ** 2, P[:, 1:]]).move(x, -w * .30, -5), hook(3, b).move(x + .4, -w * .30, -2.5))
    t = np.linspace(0, 1, 90)
    P = path([(x + 2, -w * .30, -26), (x + 2, -w * .20, -34), (x + 1.5, w * .10, -30), (x, w * .30, -12), (d * .6, w * .34, .5)], 90)
    k.add(tube(P + np.c_[np.cos(t * 150), np.sin(t * 150), 0 * t] * .32, .16, 4, "rubber #191918"))
    web = c.cloth("khaki")
    for z in (-h * .2, -h * .72):
        k.add(band(np.array([(.2, -w / 2 - .2, z), (d * .5, -w / 2 - .3, z), (d, -w / 2 - .2, z), (d + .2, 0, z), (d, w / 2 + .2, z), (d * .5, w / 2 + .3, z), (.2, w / 2 + .2, z)]), 2.6, .2, web, np.array([(0, -1, 0), (0, -1, 0), (.7, -.7, 0), (1, 0, 0), (.7, .7, 0), (0, 1, 0), (0, 1, 0)], float)))
    if not prc:
        k.add(words("SCR 300", 9, flat=.1).move(d + .02, w * .2, -h * .52))
    return Kit(c, k.part.move(0, 0, h / 2))


# ================================================================ blades in their frogs, holsters
@item("bayonet", "belt", "scabbard in its frog on the belt; kind: socket, sword, knife, k98, spike; hilt: wood, brass, plastic, None (empty)", color="black", kind="socket")
def bayonet(c, kind="socket", L=None, hilt="", frog=None, tip="brass", metal="steel", sheath=None, knot=None, low=0.0):
    L = L or dict(socket=43, sword=44, knife=21, k98=26, spike=23)[kind]
    m, f, st = c.leather(sheath) if sheath not in METAL else c.metal(sheath), c.leather(frog) if frog in LEATHER or not frog else c.stuff(frog), c.metal(metal)
    wide = dict(socket=1.45, sword=1.55, knife=1.75, k98=1.6, spike=1.2)[kind]
    thin = dict(socket=1.2, sword=.62, knife=.7, k98=.75, spike=1.0)[kind]
    if kind in ("k98", "knife") and not sheath:
        m = c.metal("blued" if kind == "k98" else "#4a4c33")
    k = Kit(c, stack([(-L - 4, thin * .35, .4, .9), (-L - 3.2, thin * .8, wide * .62, .9), (-L * .5, thin, wide * .92, .9), (-3.2, thin * 1.05, wide, .9)], m, 14, 2.6))
    if tip:
        t = c.metal(tip)
        k.add(stack([(-L - 4.2, thin * .4, .45, .9), (-L - 3.4, thin * .95, wide * .72, .9), (-L + 1.0, thin * 1.02, wide * .86, .9)], t, 14, 2.6), ball(.55, t, 10).move(.9, 0, -L - 4.5), stack([(-5.6, thin * 1.12, wide * 1.06, .9), (-3.0, thin * 1.18, wide * 1.1, .9)], t, 14, 2.6))
    k.add(sheet(np.array([[(2.05 - .9 * (y / 2.6) ** 2 * 1.0, y, z) for y in np.linspace(-2.7, 2.7, 9)] for z in np.linspace(-12.5, 1.6, 7)]), .28, f))
    k.add(stitches(np.array([(2.3 - .9 * .82, -2.35, z) for z in np.linspace(-12, 1, 12)]), (1, 0, 0), m=c.thread(f)), stitches(np.array([(2.3 - .9 * .82, 2.35, z) for z in np.linspace(-12, 1, 12)]), (1, 0, 0), m=c.thread(f)))
    k.loops((-1.6, 1.6), 1.7, -1, 2.8, f)
    if kind == "socket" and hilt is not None:
        k.add(turn([(1.28, 0), (1.42, .1), (1.42, .9), (1.22, 1.1), (1.2, 6.6), (1.36, 6.8), (1.36, 7.4), (1.0, 7.4), (1.0, .4), (0, .4)], st, 16, .05).move(3.0, -.4, -1.6), tube(path([(.9, 0, -3.2), (1.0, 0, -2.2), (1.5, -.1, -1.4), (2.4, -.3, -.6)], 9), [.55, .55, .55, .6, .62, .66, .7, .75, .8], 8, st))
    elif hilt is not None:
        w = {"": c.wood("walnut"), "wood": c.wood("walnut"), "brass": c.metal("brass"), "plastic": "plain #1c1b19 rough=.5"}.get(hilt, hilt)
        g = 11.2 if kind != "knife" else 11.8
        k.add(stack([(-3.2, .55, 2.2, .9), (-2.4, .55, 2.2, .9)], st if hilt != "brass" else w, 12, 4), stack([(-2.4, .85, 1.15, .9), (-1.6, .95, 1.3, .9), (g * .4, .9, 1.15, .9), (g - 4.2, .95, 1.35, .9)], w, 16, 3), stack([(g - 4.2, .95, 1.4, .9), (g - 3.0, 1.0, 1.55, .9, .1), (g - 2.6, .8, 1.3, .9, .1)], st if hilt != "brass" else w, 14, 3))
        k.add(*[rivet("brass", .34).move(1.75, 0, z) for z in (.4, g - 6.0)])
        if knot:                                                # coloured strap and tassel on a German bayonet
            q = wool(c, knot)
            k.add(band(path([(2.0, 1.2, -1), (2.5, 2.2, -5), (2.4, 2.4, -10)], 9), 1.0, .15, q), turn([(.2, 0), (.75, -.5), (.7, -1.8), (.55, -2.2), (.95, -5.2), (0, -5.2)][::-1], q, 12).move(2.4, 2.4, -10))
    return Kit(c, k.part.move(0, 0, -low))


@item("holster", "belt", "pistol holster, grip leaning to -y (backwards on the right hip, forwards on the left). flap: full, round, half, none, clam", color="black", flap="full")
def holster(c, L=23.0, top=10.5, w0=13.0, w1=5.8, d=4.4, flap="full", grip=None, close="stud", mag=False, metal="brass", stamp=None, web=False, toe=True, z=1.0, lanyard=False):
    m = c.cloth(kind="canvas") if web or c.color in ("web", "khaki") and c.color not in LEATHER else c.leather()
    b, h = w1 / 2, d / 2
    yc = b - w0 / 2
    rows = [(-L, h * .55, b * .62, h), (-L + .7, h * .85, b * .95, h), (-top, h * .98, b * 1.06, h), (-top * .62, h, w0 * .40, h, b - w0 * .38), (-top * .28, h, w0 * .48, h, b - w0 * .47), (0, h * .96, w0 * .49, h, yc), (.5, h * .7, w0 * .45, h, yc)]
    k = Kit(c, stack(rows, m, 26, 2.9))
    if grip:
        g = grip_(c, grip)
        k.add(g.rot("x", 14).move(h, yc - w0 * .10, -.5))
    if flap in ("full", "round", "half"):
        k.flap(w0 + .9, top * dict(full=1.12, round=1.02, half=.62)[flap], yc, "half" if flap != "full" else "round", 1.6, .3, m, stiff=.75, sew=.45, cols=17, slope=.3)
        zc = -top * dict(full=.98, round=.92, half=.5)[flap]
        k.strap([(yc + w0 * .10, zc + 2.6), (yc + w0 * .10, zc - 2.0)], 1.7, .22, m, tip="round")
        if close == "stud":
            k.on(stud(c.metal(metal)), yc + w0 * .10, zc - .9)
        elif close == "snap":
            k.on(snap(c.metal(metal), .6), yc + w0 * .10, zc - .9)
        else:
            k.on(buckle(1.8, None, "frame", c.metal(metal)), yc + w0 * .10, zc - .6)
    elif flap == "clam":                                        # Japanese shell
        k.flap(w0 + 1.4, top * 1.0, yc, "round", 3.0, .32, m, stiff=.3, swell=1.0, sew=.45, cols=17)
        k.strap([(yc, -2), (yc, -top * 1.05)], 1.6, .22, m, tip="round")
        k.on(stud(c.metal(metal)), yc, -top * .92)
    if mag:
        k.add(rbox(2.6, 11, 2.0, .6, m, 4).move(.6, b + 1.1, -1.5), pad(rect(3.0, 4.2, .8, 3, b + 1.1, -3.2), .24, m, x=2.6), stud(c.metal(metal), .32).move(2.8, b + 1.1, -4.6))
    if stamp:
        k.on(words(stamp[8:], 4.2, m, .3) if stamp.startswith("letters") else emblem(stamp, 3.4, m).scale((.35, 1, 1)), yc + w0 * .1, -top * .42)
    k.sew([(b * .92, -top * 1.3), (b * .85, -L + 1.5)]).sew([(-b * .92, -top * 1.3), (-b * .85, -L + 1.5)])
    k.loops((yc - w0 * .2, yc + w0 * .2), 2.2, -3.0, 3.4, m)
    if lanyard and grip:
        k.add(cord([(h, yc - 5, 6), (h + 1, yc - 5.5, 3), (h + 1.5, yc - 3, -5), (h + 1.5, yc + 4, -6), (h, yc + 6, 2)], .22, "rope #c9bfa0"))
    return Kit(c, k.part.move(0, 0, z - 3))


def grip_(c, kind="wood"):
    """pistol butt sticking up out of a holster: wood, black, ivory, brown"""
    w = {"wood": c.wood("walnut"), "black": "plain #1d1b1a rough=.5", "ivory": "ivory", "brown": "plain #4a2a1a rough=.5"}.get(kind, kind)
    s = c.metal("blued")
    k = stack([(-2, 1.4, 1.9, 0, 1.2), (1.5, 1.55, 1.8, 0, .4), (5.0, 1.6, 1.9, 0, -.7), (8.0, 1.7, 2.3, 0, -1.5), (8.8, 1.4, 2.0, 0, -1.7)], w, 18, 2.6)
    return k + tube(path([(0, 2.6, -1.0), (0, 2.1, 2.0), (0, 1.1, 5.5), (0, .6, 8.2)], 10), .42, 6, s) + tube(path([(0, 3.2, 0), (0, 4.0, 1.4), (0, 3.4, 2.4)], 6), .4, 6, s)


ITEMS.update({
    "holster p08": (holster, dict(color="black", mag=True, flap="round", close="buckle", w0=14.0, L=23, metal="iron"), "belt", "German Luger holster 1900-1945 (left hip, butt forwards)"),
    "holster p38": (holster, dict(color="black", mag=True, flap="full", w0=13.0, L=22, metal="iron"), "belt", "German P38 holster"),
    "holster colt": (holster, dict(color="brown", flap="round", stamp="letters US", L=26, w0=12, w1=6.2), "belt", "US holster 1912-1970 for the .45"),
    "holster cavalry": (holster, dict(color="black", flap="half", L=30, w0=11.5, w1=6.4, d=5), "belt", "US flap holster 1855-1875 for a long revolver"),
    "holster open": (holster, dict(color="tan", flap="none", grip="wood", L=26, w0=10.5, w1=6.6), "belt", "open belt holster of the frontier and Mexico, butt showing"),
    "holster webley": (holster, dict(color="brown", flap="half", grip="black", L=26, w0=12, d=5, lanyard=True), "belt", "British officer's revolver holster 1890-1918"),
    "holster web": (holster, dict(color="khaki", web=True, flap="round", close="snap", L=22, w0=11.5), "belt", "British web pistol case 1937"),
    "holster nagant": (holster, dict(color="brown", flap="full", L=25, w0=13, close="stud"), "belt", "Russian and Soviet revolver holster"),
    "holster tt": (holster, dict(color="brown", flap="round", mag=True, L=22, w0=12), "belt", "Soviet Tokarev holster (China, Viet Nam too)"),
    "holster nambu": (holster, dict(color="tan", flap="clam", L=27, w0=14, d=6), "belt", "Japanese clam-shell holster"),
})


@item("holster mauser", "belt", "Mauser C96 in its wooden stock holster, hung on straps (China, Turkey, Persia, Balkans)", color="brown")
def holster_mauser(c, L=34.0):
    w, m = "walnut #6a4224 gloss=.3 wear=.5", c.leather()
    k = Kit(c, stack([(-L, .8, 1.2, 1.9), (-L + 1, 1.3, 1.9, 1.9), (-L * .6, 1.7, 2.5, 1.9), (-L * .3, 1.8, 3.4, 1.9, -.5), (-3, 1.9, 5.4, 1.9, -1.6), (0, 1.9, 5.8, 1.9, -1.9), (1.4, 1.5, 5.0, 1.9, -1.9)], w, 26, 2.8))
    k.add(band(np.array([(3.9, y, -2.6 + .1 * y) for y in np.linspace(-7, 3.5, 7)]), .5, .14, "iron"))
    for z in (-8, -L * .62):
        o = ring(20, 1, k=2.8) * ((1.95, 4.0) if z > -12 else (1.75, 2.6))
        k.add(band(np.c_[1.9 + o[:, 0], o[:, 1] - (.9 if z > -12 else 0), 0 * o[:, 0] + z], 2.0, .24, m, np.c_[o, 0 * o[:, 0]], closed=True))
    k.add(buckle(2.0, None, "frame", c.metal("brass")).move(4.0, -.9, -8), band(path([(1.9, -3, -8), (1.5, -4, -2), (.6, -3.6, 4)], 9), 2.0, .24, m), grip_(c, "wood").scale(.8).rot("x", 20).move(1.9, -4.8, .5))
    return Kit(c, k.part.move(0, 0, -4))


# ================================================================ tools
SPADE = {"german": dict(w=15.0, h=19.0, L=32.0, blade="square", grip="ball", cover="frame"), "us 1910": dict(w=15.5, h=20.0, L=23.0, blade="round", grip="tee", cover="canvas"), "us 1943": dict(w=15.0, h=20.0, L=40.0, blade="point", grip="ball", cover="canvas"),
         "soviet": dict(w=15.0, h=18.5, L=32.0, blade="cut", grip="ball", cover="canvas"), "french": dict(w=15.5, h=19.0, L=30.0, blade="round", grip="ball", cover="frame"), "bare": dict(w=17.0, h=22.0, L=32.0, blade="round", grip="ball", cover=None)}


@item("spade", "tools", "entrenching tool in its carrier, handle down; kind: german, us 1910, us 1943, soviet, french, bare", color=None, kind="german")
def spade(c, kind="german", cover=None, carrier=None, L=None):
    s = {**SPADE[kind], **({"cover": cover} if cover else {}), **({"L": L} if L else {})}
    w, h, L = s["w"], s["h"], s["L"]
    st, wd = "paint #3c3c36 wear=.8 rough=.45" if kind != "us 1943" else "paint #4a4c33 wear=.7", c.wood("ash")
    o = dict(square=rect(w, h, (.8, .8, .8, .8), 2, 0, -h / 2), round=cut([(-w / 2, -h), (w / 2, -h), (w / 2, -h * .38), (w * .32, -h * .08), (0, 0), (-w * .32, -h * .08), (-w / 2, -h * .38)], 3),
             point=cut([(-w * .42, -h), (w * .42, -h), (w / 2, -h * .8), (w * .46, -h * .4), (0, 0), (-w * .46, -h * .4), (-w / 2, -h * .8)], 2.5), cut=rect(w, h, (.6, 5.0, 5.0, .6), 3, 0, -h / 2))[s["blade"]]
    o = ccw(dense(o, 2.0))
    k = Kit(c)
    if s["cover"] == "canvas":
        m = text("canvas", carrier or c.color or "khaki", CLOTH, wear=.4, dirt=.4)
        k.add(pad(inset(o, -.6) + (0, .3), 1.5, m, .5, .5).move(.1, 0, 0))
        k.sew(inset(o, .1), closed=True)
        k.strap([(0, -h * .30), (0, -h - .6)], 2.4, .2, m, tip="point")
        k.on(buckle(2.4, None, "loop", c.metal("oldbronze")), 0, -h * .78)
        k.loops((0,), 5.0, -4, 2.8, m)
    else:
        k.add(pad(o, .28, st, .08, .5).move(.5, 0, 0))
        k.add(tube(path([(1.2, 0, -h * .45), (1.5, 0, -h * .8), (1.7, 0, -h - 1)], 8), np.linspace(.6, 1.5, 8), 8, st))
        if s["cover"] == "frame":                               # leather round the edges of the blade and a strap
            l = c.leather(carrier or "black")
            e = inset(o, .7)
            low = e[:, 1] < -h * .10
            k.add(pad(inset(o, -.5), .45, l, .1), band(np.c_[np.full(len(e), 1.25), e], 2.3, .3, l, (1, 0, 0), closed=True), stitches(np.c_[np.full(len(e), 1.62), inset(o, -.1)], (1, 0, 0), m=c.thread(l), closed=True))
            k.strap([(-w * .3, .3), (-w * .26, -h * .55), (0, -h - 2.2)], 1.8, .24, l).F
            k.on(buckle(1.9, None, "frame", c.metal("iron")), -w * .27, -h * .45)
            k.loops((-w * .25, w * .25), 2.2, -3.5, 2.8, l)
    r, x = 1.55, 1.9
    if s["grip"] == "tee":
        k.add(cyl(r * .95, L, 12, wd, "z", .1).move(x, 0, -h - L), cyl(r * .85, 11, 12, wd, "y", .4).move(x, -5.5, -h - L - .6))
    else:
        k.add(turn([(0, 0), (1.6, .25), (2.35, 1.5), (2.2, 2.9), (1.45, 4.0), (r, 6), (r * .95, L * .6), (r, L)], wd, 14, .2).move(x, 0, -h - L))
    k.add(turn([(r + .1, 0), (r + .22, .2), (r + .22, 4.5), (r + .1, 4.8)], st, 12).move(x, 0, -h - 4.2), *[rivet(st, .28).move(x + r + .15, 0, z) for z in (-h - 1, -h - 3)])
    return Kit(c, k.part.move(0, 0, -.5))


@item("wire cutters", "tools", "long-handled wire cutters in a loop", color="black")
def wire_cutters(c, L=31.0):
    s, h = c.metal("blued"), "rubber #2a2624"
    q = []
    for d in (1, -1):
        q += [tube(path([(1, d * .2, 0), (1, d * 1.0, -4), (1, d * 1.9, -12), (1, d * 1.6, -L)], 14), np.interp(np.linspace(0, 1, 14), [0, .3, 1], [.9, .7, .75]), 8, s), tube(path([(1, d * 1.95, -13.5), (1, d * 1.6, -L - .5)], 6), .98, 8, h)]
        q.append(pad(cut([(0, -2), (d * 2.4, -1.4), (d * 2.2, 1.6), (d * .25, 5.0), (0, 5.0)] if d > 0 else [(0, 5.0), (-.25, 5.0), (-2.2, 1.6), (-2.4, -1.4), (0, -2)], .4), 1.0, s, .15).move(.5, 0, 0))
    q += [cyl(1.0, 1.9, 12, s, "x", .15).move(.1, 0, -.6), band(np.array([(2.0 - .16 * y * y * .2, y, -8) for y in np.linspace(-3.2, 3.2, 7)]), 3.0, .25, c.leather())]
    return Kit(c, join(q)).loops((0,), 3.0, -8, 2.8)


@item("pick", "tools", "small pickaxe with its head up in a leather or web holder", color="black")
def pick(c, L=45.0):
    s = "paint #3c3c36 wear=.8"
    q = [tube(path([(1.6, -14, -2.5), (1.6, -7, .3), (1.6, 0, 1.2), (1.6, 6, .6), (1.6, 11, -.9)], 18), np.interp(np.linspace(0, 1, 18), [0, .1, .5, .9, 1], [.25, .7, 1.25, 1.1, .5]), 8, s), turn([(0, -L), (1.7, -L + .3), (1.8, -L + 3), (1.4, -L + 10), (1.5, 0), (1.7, 3), (0, 3.1)], c.wood("ash"), 14).move(1.6, 0, 0)]
    k = Kit(c, *q)
    return k.add(band(np.array([(3.2 - .1 * y * y, y, -5) for y in np.linspace(-3.4, 3.4, 9)]), 4.5, .28, c.leather())).loops((-2, 2), 2, -6, 2.8)


# ================================================================ grenades, mines, charges
def segmented(rows, nu=8, zs=(), depth=.09, m="castiron", wide=.13):
    """turned body with a chequered surface. rows (z, r); nu grooves round it; zs heights of the level grooves"""
    R = np.asarray(rows, float)
    q = []
    for z in zs:
        q += [z - .28, z - .14, z + .14, z + .28]
    z = np.unique(np.round(np.concatenate([R[:, 0], q]), 3))
    r = np.interp(z, R[:, 0], R[:, 1])
    a = np.concatenate([[(i + f) * 2 * PI / nu for f in (0, wide * .9, wide * 1.6, .5, 1 - wide * 1.6, 1 - wide * .9)] for i in range(nu)])
    gu = np.tile([1, 1, 0, 0, 0, 1], nu)
    gz = np.array([1.0 if any(abs(v - w) < .2 for w in zs) else 0 for v in z])
    lo, hi = min(zs) - .9 if len(zs) else 9, max(zs) + .9 if len(zs) else -9
    on = ((z > lo) & (z < hi)) * 1.0
    S = r[:, None] * (1 - depth * np.maximum(gu[None] * on[:, None], gz[:, None]))
    return grid(np.stack([np.cos(a)[None] * S, np.sin(a)[None] * S, np.repeat(z[:, None], len(a), 1)], -1), wrap=True, mat=m, caps=True)


def lever_(r, z0, z1, m, pin=True):
    """fuse head with safety lever and ring on a grenade whose neck ends at z0"""
    q = [turn([(1.1, z0 - .2), (1.1, z0 + .9), (.8, z0 + 1.1), (.8, z0 + 1.9), (0, z0 + 2.0)], m, 12), band(path([(-.2, 0, z0 + 2.05), (.9, 0, z0 + 2.1), (1.7, 0, z0 + 1.5), (r * .92, 0, z0 - .8), (r + .3, 0, (z0 + z1) / 2), (r + .25, 0, z1)], 14), 1.1, .16, m, (1, 0, .4))]
    if pin:
        o = oval(2.2, 2.2, 14)
        q += [tube(np.c_[o[:, 0] * .3 + .2, 0 * o[:, 0] - 1.5 - .0 * o[:, 0], o[:, 1] + z0 + .6][:, [0, 1, 2]], .11, 4, "steel", closed=True, up=(0, 1, 0)), cyl(.12, 2.6, 5, "steel", "y").move(.2, -1.4, z0 + 1.5)]
    return join(q)


GRENADES = {
    "m24": "German stick grenade 1915-45", "chinese stick": "Chinese stick grenade with turned handle (Viet Nam too)", "egg": "German egg grenade 39", "mills": "British No. 36", "mk2": "US pineapple 1918-60", "m26": "US smooth grenade, Viet Nam",
    "smoke": "US smoke grenade M18", "f1": "French F1 and Russian F-1", "rgd33": "Soviet stick grenade 1933", "rg42": "Soviet can grenade", "type97": "Japanese", "pottery": "Japanese and Chinese earthenware grenade", "round": "iron ball with a fuse, 1600-1850",
    "austrian": "Austro-Hungarian stick grenade", "molotov": "bottle with a rag", "jam tin": "tin bomb of 1915", "concussion": "British No. 69"}


@item("grenade", "grenades", "kind: " + ", ".join(GRENADES), kind="mills")
def grenade_(c, kind="mills", color=None, hang_=True):
    w = c.wear
    P = lambda h, **k: "paint %s wear=%.2f dirt=%.2f" % (color or h, .3 + .6 * w, .2 + .4 * w)
    q, r = [], 3.0
    if kind in ("m24", "chinese stick", "austrian"):
        wd = c.wood("ash" if kind != "chinese stick" else "birch")
        r = 3.4 if kind == "m24" else 2.7
        if kind == "chinese stick":
            q = [turn([(0, -24), (1.5, -23.8), (1.9, -22), (1.7, -20), (1.35, -14), (1.45, -5), (2.0, -1.2), (2.2, 0)], wd, 16, .2), turn([(2.2, -.2), (2.6, .2), (2.65, 7.5), (2.3, 8.2), (0, 8.4)], P("#4a4a42"), 18, .2), lathe([(2.72, 1.5), (2.8, 1.8), (2.72, 2.1)], 18, "iron")]
        else:
            q = [turn([(0, -26), (1.35, -26), (1.45, -25.6), (1.45, -23.8), (1.3, -23.7), (1.25, -12), (1.35, -2), (1.7, -.4), (1.7, .2)], wd, 14, .1), cyl(1.5, 2.2, 14, P("#4c5240"), "z", .15).move(0, 0, -26.1), turn([(1.7, -.4), (2.1, -.1), (2.2, 0), (r, .1), (r, .5), (r - .06, .6), (r - .06, 6.9), (r, 7.0), (r - .2, 7.5), (0, 7.55)], P("#4c5240"), 22, .08)]
            q.append(band(path([(r + .1, 0, 5.0), (r + .7, 0, 4.0), (r + .8, 0, 0), (r + .5, 0, -2)], 8), 1.2, .15, "iron"))
        c0 = r
    elif kind in ("rgd33", "concussion"):
        q = [segmented([(-9.5, 2.2), (-9.3, 2.65), (-3.0, 2.65), (-2.8, 2.2), (-2.6, 1.4)], 9, (-8.2, -6.6, -5.0, -3.8), .07, P("#4c4f3c")), turn([(1.4, -2.8), (1.3, 7), (1.45, 7.2), (1.45, 8.6), (0, 8.7)], P("#4c4f3c"), 14)] if kind == "rgd33" else [turn([(0, -9), (2.6, -8.8), (2.9, -8), (2.9, -3), (2.2, -1), (2.4, 0), (2.4, 2), (0, 2.2)], "plain #201c1a rough=.4", 18, .2)]
        r = 2.7
    elif kind == "molotov":
        q = [lathe(path([(0, -20), (3.4, -19.9), (3.7, -19), (3.7, -9), (3.0, -6), (1.5, -3.5), (1.25, 0), (1.5, .2), (1.45, 1.0), (0, 1.0)], 30), 20, "glass #3c5a34 tint=.8"), lathe([(0, -19.4), (3.4, -19.2), (3.5, -9), (0, -8.9)], 16, "plain #8a5a1c rough=.2"), rough(tube(path([(0, 0, 0), (0, 0, 2.2), (.8, .4, 4), (2.2, .6, 2.6), (3.4, .8, -1.5)], 14), np.interp(np.linspace(0, 1, 14), [0, .5, 1], [1.0, 1.2, 1.5]), 9, c.cloth("linen", "linen")), .3, 2)]
        r = 3.7
    elif kind == "round":
        q = [ball(3.9, "castiron wear=.4", 22).move(0, 0, -4), turn([(1.1, -.5), (1.1, .8), (.75, 1.0), (0, 1.1)], "wood #7a5a38", 12), cord([(0, 0, 1), (.2, 0, 2.6), (.9, .3, 3.8)], .22, "rope #6a5a40")]
        r = 3.9
    elif kind == "jam tin":
        q = [turn([(0, -11), (3.6, -11), (3.75, -10.8), (3.6, -10.6), (3.6, -.4), (3.75, -.2), (3.6, 0), (0, -.1)], c.metal("tin"), 22, .05), cord([(0, 0, 0), (.3, 0, 2), (1.6, .4, 3.4)], .25, "rope #3a332a"), wire([(3.7, -2, -8), (3.75, 2, -8)], .1)]
        r = 3.7
    else:
        z0 = 0
        if kind == "egg":
            q = [lathe(path([(0, -7.6), (1.9, -7.1), (2.9, -4.9), (2.95, -3.4), (2.3, -1.2), (1.2, -.2), (0, -.1)], 20), 20, P("#4c5240")), lathe([(3.0, -4.5), (3.15, -4.3), (3.15, -3.9), (3.0, -3.7)], 20, P("#4c5240")), turn([(1.0, -.4), (1.0, .4), (1.35, .5), (1.35, 1.6), (.8, 2.0), (0, 2.1)], P("#3a5a86"), 14), ring_(1.8, "iron", .12).rot("z", 90).move(.6, -1.6, .9)]
        elif kind in ("mills", "f1", "mk2"):
            o = dict(mills=([(-9.2, 1.9), (-8.8, 2.6), (-7.2, 3.05), (-5, 3.15), (-2.6, 2.85), (-.9, 2.0), (0, 1.3)], 8, (-7.4, -5.8, -4.2, -2.6)), f1=([(-8.6, 1.6), (-8.0, 2.4), (-6.4, 2.8), (-4.2, 2.8), (-2.2, 2.4), (-.7, 1.6), (0, 1.2)], 8, (-7.1, -5.6, -4.2, -2.8, -1.4)),
                     mk2=([(-8.8, 1.7), (-8.2, 2.5), (-6.6, 2.9), (-4.2, 2.9), (-2.2, 2.45), (-.7, 1.6), (0, 1.25)], 8, (-7.4, -5.9, -4.4, -2.9, -1.5)))[kind]
            q = [segmented(*o, m=P(dict(mills="#3a3833", f1="#4c5038", mk2="#4a4d33")[kind], ), depth=.08), lever_(3.0, 0, -6.4, "iron wear=.5")]
        elif kind == "m26":
            q = [lathe(path([(0, -8.6), (1.7, -8.2), (2.8, -5.8), (2.85, -3.8), (2.1, -1.2), (1.2, 0), (0, .1)], 20), 20, P("#4a4d33")), lathe([(2.86, -5.2), (2.95, -5), (2.95, -4.7), (2.86, -4.5)], 20, P("#4a4d33")), lever_(2.9, 0, -5.6, "park")]
        elif kind in ("smoke", "rg42", "type97", "pottery"):
            col = dict(smoke="#565a43", rg42="#4c4f3c", type97="#2c2a25", pottery="#8a7a5c")[kind]
            if kind == "type97":
                q = [segmented([(-7, 2.2), (-6.7, 2.6), (-.5, 2.6), (-.2, 2.2), (0, 1.2)], 10, (-5.6, -4.2, -2.8, -1.6), .09, P(col)), turn([(1.0, 0), (1.0, 2.6), (.6, 2.8), (.6, 3.4), (0, 3.5)], c.metal("brass"), 12), cord([(1, 0, 2.4), (2.2, 1, 1), (2, 1.2, -1)], .12, "rope", twist=False)]
            elif kind == "pottery":
                q = [lathe(path([(0, -9), (2.6, -8.7), (4.0, -6), (3.9, -3.6), (2.2, -1), (1.7, 0), (1.9, .5), (0, .5)], 22), 20, "clay %s rough=.5" % col), turn([(1.6, .3), (1.5, 1.4), (0, 1.5)], "rubber #3a3834", 12), cord([(0, 0, 1.4), (.4, 0, 2.6), (1.4, .5, 3.2)], .16, "rope", twist=False)]
            else:
                q = [turn([(0, -11.5), (2.9, -11.5), (3.0, -11.3), (3.0, -.3), (2.8, 0), (1.2, .1), (0, .1)], P(col), 20, .1), lever_(3.0, 0, -7.0, "park")]
                if kind == "smoke":
                    q += [lathe([(3.02, -4.6), (3.04, -4.5), (3.04, -2.6), (3.02, -2.5)], 20, "paint #a8a294 wear=.4")]
        r = 3.0
    return join(q).move(r, 0, 0)


@item("mine", "grenades", "Teller mine or other round anti-tank mine carried by its handle", color="#5b5f4a")
def mine(c, d=31.0, t=8.5):
    p, R = c.metal(c.color), d / 2
    q = [turn([(0, 0), (R - 1, 0), (R, .8), (R, t * .45), (R - 1.2, t * .7), (R * .62, t * .8), (R * .6, t), (R * .34, t + .3), (R * .32, t * .9), (R * .12, t * .9), (R * .12, t + .4), (0, t + .5)], p, 40, .15, "x").move(0, 0, -R - 2)]
    q.append(tube(path([(t * .3, -5, -2.6), (t * .3, -5, -.8), (t * .3, -3.4, 1.0), (t * .3, 3.4, 1.0), (t * .3, 5, -.8), (t * .3, 5, -2.6)], 18), .5, 7, c.metal("iron")))
    return join(q)


@item("satchel charge", "grenades", "canvas bag of explosive blocks with a pull igniter", color="od")
def satchel_charge(c, w=27.0, h=22.0, d=11.0):
    k = gas_bag(c, w, h, d, 18.0, "button", pocket=False)
    k.add(*[rbox(4.6, 13, 4.6, .3, "paint #8d7f4a dirt=.3", 9).move(2.0 + .2 * i, y, 3.0 + i) for i, y in enumerate((-8, -3, 2.2))])
    return k.add(cord([(4, 4, 1), (5, 6, 4), (7, 9, 3), (9, 10, -2)], .25, "rubber #5a4a2a"), cyl(.8, 6, 10, "tin").move(9, 10, -8))


@item("dynamite", "grenades", "bundle of explosive sticks with tape and fuse", color="#8a4a30")
def dynamite(c, n=7, L=20.0):
    q = [turn([(0, -L), (1.4, -L), (1.55, -L + .3), (1.55, -.3), (1.4, 0), (0, 0)], "paper %s dirt=.3" % c.color, 12).move(*p, 0) for p in [(4.8, 0)] + [(4.8 + 3.1 * math.cos(a), 3.1 * math.sin(a)) for a in np.arange(n - 1) * 2 * PI / (n - 1)]]
    a = np.arange(24) * 2 * PI / 24
    q += [band(np.c_[4.8 + np.cos(a) * 4.7, np.sin(a) * 4.7, 0 * a + z], 2.0, .14, "plain #1f1d1b", np.c_[np.cos(a), np.sin(a), 0 * a], closed=True) for z in (-4, -L + 4)]
    return join(q + [cord([(4.8, 0, 0), (5.2, .3, 3), (7, 1.5, 5), (9, 2, 2)], .2, "rope #2c2822")])


# ================================================================ rounds and boxes
def round_(L=7.8, r=.60, case="brass wear=.4 dirt=.3", bullet="copper wear=.3 dirt=.3", nose=.30, neck=.62, seg=7, rim=True):
    """cartridge standing on z = -L/2, bullet up"""
    b = L * (1 - nose)
    pr = [(0, 0), (r * (1.05 if rim else .95), 0), (r * (1.05 if rim else .95), L * .02), (r * .96, L * .04), (r * .92, b * .78), (r * neck, b * .90), (r * neck, b)]
    p = lathe(pr, seg, case)
    return (p + lathe([(r * neck * .96, b), (r * neck * .9, L * .86), (r * neck * .5, L * .96), (0, L)], seg, bullet)).move(0, 0, -L / 2)


@item("ammo box", "ammunition", "steel ammunition box; size: 30, 50, german, soviet, british; standing, handle on top", color="#4a4d33", size="30")
def ammo_box(c, size="30", label=None):
    w, h, d = {"30": (28, 18, 9.5), "50": (30, 19, 15), "german": (34, 19, 9.0), "soviet": (30, 26, 11.5), "british": (27, 19, 11)}[size]
    p, i = c.metal(c.color), c.metal("park")
    k = Kit(c, rbox(w, h - 3.0, d, .5, p, 6).move(0, 0, -3.0), rbox(w + .8, 3.0, d + .8, .4, p, 6).move(-.4, 0, 0))
    for y in (-1, 1):
        k.add(band(np.array([(d * .5, y * (w / 2 + .5), -1.0), (d * .5, y * (w / 2 + .6), -4), (d * .5, y * (w / 2 + .2), -6.5)]), 3, .25, i, (0, y, 0)))
    k.add(tube(path([(d / 2, -w * .24, 0), (d / 2, -w * .24, 1.9), (d / 2, -w * .15, 2.6), (d / 2, w * .15, 2.6), (d / 2, w * .24, 1.9), (d / 2, w * .24, 0)], 18), .42, 6, i))
    k.patch(rect(w * .82, h * .56, 1.0, 2, 0, -h * .60), .18, p)
    if label or size in ("30", "50"):
        k.on(words(label or {"30": "CAL 30", "50": "CAL 50"}[size], w * .5, "paint #c9a83a wear=.6", .12), 0, -h * .58)
    return k


@item("spare barrel", "ammunition", "German spare barrel case for the MG 34/42 on a sling", color="#4c5240")
def spare_barrel(c, L=66.0):
    p = c.metal(c.color)
    k = Kit(c, turn([(0, -L), (3.0, -L), (3.4, -L + .4), (3.4, -L + 2), (3.1, -L + 2.2), (3.1, -2.2), (3.4, -2), (3.4, -.4), (3.0, 0), (0, 0)], p, 20, .08).move(3.3, 0, 0))
    for z in (-6, -L * .5, -L + 7):
        k.add(lathe([(3.12, z), (3.45, z + .1), (3.45, z + 1.6), (3.12, z + 1.7)], 20, p).move(3.3, 0, 0))
    k.add(box(1.2, 1.4, 5, c.metal("blued"), .15).move(6.9, 0, -12), dring(2.6, c.metal("iron"), .18).move(5.5, 0, -5), dring(2.6, c.metal("iron"), .18).move(5.5, 0, -L + 8))
    return k


@item("mg pouch", "ammunition", "German tool pouch of a machine gunner", color="black")
def mg_pouch(c, w=13.0, h=11.0, d=5.6, z=2.6):
    m = c.leather()
    k = pouch(c, w, h, d, 1.0, "square", m, over=.7, fr=2.2, t=.32, z=z, swell=.4, r=.9, cols=17)
    k.strap([(0, z - h * .55), (0, z - h * 1.0 - 1.0)], 2.0, .24, m, tip="round")
    return k.on(buckle(2.1, None, "frame", c.metal("iron")), 0, z - h * .84).loops((-3.6, 3.6), 2.6, -4, 2.9, m)


@item("mg drum", "ammunition", "German 50-round belt drum or a pair of them (n=2)", color="#4c5240")
def mg_drum(c, n=1, d=15.5, t=9.5):
    p, i = c.metal(c.color), c.metal("blued")
    q = []
    for s in ((0,) if n == 1 else (-1, 1)):
        o = disc(d, t, p, 1.6, 30, .62)
        q += [o, turn([(2.6, 0), (2.6, .5), (1.9, .8), (0, .8)], p, 16, .06, "x").move(t - .2, 0, -d / 2), rbox(5.5, 4.0, t * .8, .4, p, 4).move(t * .1, d * .32, -.8)]
        q[-3:] = [x.move(0, s * (d / 2 + 2.2), 0) for x in q[-3:]]
    w = 3.4 if n == 1 else d * .7
    return join(q + [tube(path([(t / 2, -w, -1.0 if n == 1 else -3), (t / 2, -w, 1.6), (t / 2, w, 1.6), (t / 2, w, -1.0 if n == 1 else -3)], 16), .5, 7, i)])


# ================================================================ glass, signals, papers
@item("binoculars", "optics", "field glasses hanging on the chest from a neck strap; old=True: straight tubes of 1850-1910", color="black")
def binoculars(c, old=False, s=1.0):
    b, l, k = c.metal("blued"), "leather #1d1a17 wear=%.2f rough=.6" % (.3 + .4 * c.wear), []
    for y in (-1, 1):
        if old:
            q = [turn([(0, -13), (2.6, -13), (2.7, -12.6), (2.5, -12), (2.0, -4), (2.0, -3.5), (1.6, -3.3), (1.6, 0), (1.9, .2), (1.9, .9), (.9, 1.0), (0, .6)], c.metal("brass"), 18, .06), lathe([(2.62, -11.8), (2.12, -4.2)], 18, l)]
        else:
            q = [turn([(0, -11.6), (2.4, -11.6), (2.55, -11.9), (2.9, -11.9), (3.0, -11.5), (3.0, -10.4), (2.7, -10.2), (2.2, -5)], b, 18, .06), lathe([(2.78, -9.9), (2.32, -5.2)], 18, l), rbox(5.6, 5.4, 4.4, 1.3, l, 5).move(-2.2, -.7 * y * 0, -.4), rbox(5.7, .7, 4.5, .3, b, 5).move(-2.25, 0, -.2), turn([(1.5, -.4), (1.5, 2.2), (1.9, 2.4), (1.9, 3.6), (1.1, 3.7), (0, 3.3)], b, 16, .08)]
            q[0] = q[0].move(0, .9 * y, 0)
            q[1] = q[1].move(0, .9 * y, 0)
        k += [x.move(2.6, y * 3.3, 0) for x in q]
    k += [cyl(.7, 9 if not old else 7, 10, b, "z", .1).move(2.6, 0, -8), pad(rect(3.0, 1.6, .3, 2, 0, -1.8), .8, b, x=2.2), pad(rect(3.0, 1.6, .3, 2, 0, -6.0), .8, b, x=2.2)]
    return join(k).scale(s)


@item("binocular case", "optics", "hard leather case for field glasses", color="brown")
def binocular_case(c, w=17.0, h=18.0, d=8.0):
    m = c.leather()
    k = Kit(c, stack([(-h, d * .46, w * .46, d / 2), (-h + .4, d / 2, w / 2, d / 2), (-2.6, d * .47, w * .43, d / 2)], m, 28, 3.6), stack([(-3.4, d * .5, w * .45, d / 2), (-3.3, d * .53, w * .47, d / 2), (-.4, d * .5, w * .43, d / 2), (0, d * .4, w * .36, d / 2)], m, 28, 3.4))
    k.strap([(0, -1.6), (0, -6.6)], 1.7, .22, m, tip="round")
    k.on(stud(c.metal("brass")), 0, -5.6).sew([(-w * .4, -h + 1), (w * .4, -h + 1)])
    for y in (-1, 1):
        k.add(dring(2.4, c.metal("brass"), .17).rot("x", 180).move(d * .5, y * w * .45, -4))
    return k


@item("spyglass", "optics", "telescope in a leather tube case on a strap; bare=True: the glass alone", color="brown")
def spyglass(c, L=26.0, bare=False, draws=0):
    m, b = c.leather(), c.metal("brass")
    if bare:
        q = [turn([(0, -L), (2.8, -L), (2.9, -L + 1), (2.6, -L + 1.2)], b, 20), lathe([(2.65, -L + 1.1), (2.55, -2)], 20, m), turn([(2.6, -2), (2.75, -1.8), (2.75, -.6), (2.2, -.5)], b, 20)]
        z, r = -.5, 2.2
        for i in range(draws):
            q.append(turn([(r, z), (r, z + 8), (r + .15, z + 8.1), (r + .15, z + 9), (r - .3, z + 9)], b, 18))
            z, r = z + 9, r - .3
        q.append(turn([(r, z), (r + .3, z + .2), (r + .3, z + 1.2), (r * .4, z + 1.3), (0, z + 1.0)], b, 18))
        return join(q).move(2.9, 0, 0)
    k = Kit(c, turn([(0, -L), (3.1, -L), (3.3, -L + .3), (3.3, -3), (3.2, -2.9)], m, 20, .1).move(3.4, 0, 0), turn([(3.2, -5), (3.55, -5), (3.6, -1), (3.2, -.1), (0, 0)], m, 20, .15).move(3.4, 0, 0))
    k.strap([(0, -2), (0, -8)], 1.4, .2, m, tip="round")
    return k.on(stud(b), 0, -7).add(*[dring(2.4, b, .17).rot("z", 90 * s).move(3.4, s * 3.6, -6) for s in (-1, 1)])


@item("compass", "optics", "pocket or marching compass on a cord", color="brass")
def compass(c, d=5.6):
    b = c.metal(c.color)
    a = np.arange(16) * PI / 8
    return join([turn([(0, 0), (d / 2, 0), (d / 2 + .1, .3), (d / 2, 1.4), (d / 2 - .3, 1.5), (d / 2 - .4, 1.2), (0, 1.2)], b, 26, .06, "x"), turn([(0, 1.2), (d / 2 - .4, 1.21)], "paint #d8d2be wear=.2", 24, .01, "x"), pad([(0, d * .34), (-.28, 0), (.28, 0)], .06, "paint #a02420", .01, x=1.25), pad([(0, -d * .34), (.28, 0), (-.28, 0)], .06, "paint #1c1b1a", .01, x=1.25),
                 *[pad(rect(.12, .5 if i % 4 else .8, 0, 1, 0, d * .36), .03, "paint #1c1b1a", .01, x=1.22).rot("x", math.degrees(a[i])) for i in range(16)], ring_(1.8, b, .14).move(.3, 0, d / 2 + .9)])


@item("whistle", "optics", "signal whistle on a lanyard hook", color="brass")
def whistle(c, L=7.5):
    b = c.metal(c.color)
    return join([turn([(0, -L), (.55, -L), (.7, -L + .2), (.72, -L * .55), (.95, -L * .52), (.95, -1.0), (.7, -.8), (.4, -.2), (0, 0)], b, 14).move(1, 0, 0), pad(rect(1.0, .6, .1, 1, 0, -L * .45), .1, "plain #0c0b0a", x=1.88), ring_(1.6, b, .12).move(.9, 0, .6)])


@item("flashlight", "optics", "German box lamp on a button tab (us=True: olive right-angle torch)", color="#4c5240")
def flashlight(c, us=False):
    p, b = c.metal(c.color), c.metal("blued")
    lens = [turn([(0, 0), (2.4, 0), (2.4, .7), (2.1, 1.0), (1.9, .7)], b, 22, .06, "x"), lathe([(0, .55), (1.0, .65), (1.9, .6)], 20, "glass #d8e0dc", "x"), lathe([(0, .1), (1.6, .2)], 14, "silver", "x")]
    if us:
        k = [turn([(0, -19), (1.7, -19), (1.8, -18.8), (1.8, -17), (1.6, -16.8), (1.6, -2), (1.8, -1.6), (1.8, 2.0), (1.3, 2.6), (0, 2.7)], p, 18).move(2, 0, 0)] + [x.move(3.4, 0, .4) for x in lens] + [band(np.array([(3.8, -.9, -4), (4.1, -.9, -9), (3.7, -.9, -13)]), 1.0, .14, b)]
        return join(k)
    k = [rbox(7.0, 10.5, 3.6, .6, p, 4)] + [x.move(3.6, 0, -3.8) for x in lens] + [rbox(4.4, 1.0, .6, .2, b, 4).move(3.5, 0, -8.2), pad(cut([(-2, 0), (2, 0), (1.4, 3.6), (-1.4, 3.6)], .6), .25, c.leather("black")), button("blued", .6).move(.3, 0, 2.6)]
    return join(k)


@item("first aid pouch", "belt", "US web pouch with a snap", color="khaki")
def first_aid(c, w=10.0, h=7.6, d=2.6, z=-1.6):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, .62, "point", m, over=.2, fr=.8, t=.2, z=z, swell=.6, cols=13, sew=.4)
    k.on(snap(c.metal("oldbronze"), .6), 0, z - h * .42)
    return k.add(tube(path([(.3, -1.6, z - 1), (.3, -1.6, 1.4), (.3, 1.6, 1.4), (.3, 1.6, z - 1)], 12), .16, 5, c.metal("blued")))


@item("handset radio", "packs", "SCR-536 hand radio (BC-611): long box with ear and mouth piece", color="#4e5138")
def scr536(c, L=32.0):
    p, b = c.metal(c.color), "rubber #1b1a19"
    k = Kit(c, rbox(8.6, L, 7.6, 1.4, p, 7), turn([(1.1, 0), (1.1, 1.6), (.8, 1.8), (.8, 2.2), (0, 2.3)], b, 12).move(3.8, 2.0, 0), tube([(3.8, 2.0, 2), (3.8, 2.0, 34)], [.28, .16], 6, "steel"))
    for z in (-4.6, -L + 7.5):
        k.add(turn([(3.0, 0), (3.2, .8), (2.8, 2.2), (1.4, 1.6), (0, 1.5)], b, 20, .1, "x").move(7.4, 0, z))
    return k.add(rbox(1.0, 7, 1.2, .3, b, 5).move(3.2, 4.6, -10), band(path([(3.8, -4.4, -2), (3.8, -6.0, -9), (3.8, -6.0, -20), (3.8, -4.4, -27)], 14), 2.2, .25, c.cloth("khaki"), (0, -1, 0)))


@item("gas mask tin", "bags", "canister for a gas mask; kind: ww2 (German fluted, long), ww1 (German short, on the chest), french, japanese", color="#4c5240", kind="ww2")
def gas_tin(c, kind="ww2", sling=False):
    L, r = dict(ww2=(27.0, 6.1), ww1=(16.5, 6.4), french=(18.5, 6.6), japanese=(18.0, 6.6))[kind]
    p, i = c.metal(c.color), c.metal("blued")
    a = np.arange(48) * 2 * PI / 48
    z = np.array([-L, -L, -L + .3, -L + .5, -L + 3.0, -L + 3.4, -L + 3.8, -8.6, -8.2, -7.8, -6.5, -6.4, -6.0, -1.2, -.4, 0, 0])
    R = np.array([.2, r - .4, r - .1, r, r, r - .1, r - .1, r - .1, r - .1, r, r, r + .28, r + .28, r + .28, r + .1, r - .5, .2])
    fl = np.where((z > -L + 3.2) & (z < -8.0), 1.0, 0) * (kind != "ww1")
    V = np.stack([(R[:, None] * (1 - .035 * fl[:, None] * (np.cos(12 * a)[None] > .1))) * np.cos(a), (R[:, None] * (1 - .035 * fl[:, None] * (np.cos(12 * a)[None] > .1))) * np.sin(a), np.repeat(z[:, None], 48, 1)], -1)
    k = Kit(c, grid(V, wrap=True, mat=p).move(r + .2, 0, 0))
    k.add(rbox(3.4, 4.6, 1.0, .25, p, 5).move(2 * r, 0, -4.4), band(np.array([(2 * r + 1.0, 0, -4.8), (2 * r + 1.5, 0, -7.0), (2 * r + .9, 0, -9.4)]), 2.0, .22, c.web("feldgrau") if hasattr(c, "web") else c.cloth("feldgrau")))
    for zz in (-9.5, -L + 4.2):
        k.add(dring(2.2, i, .16).rot("z", 180).move(.1, 0, zz), lathe([(r + .02, zz - .5), (r + .16, zz - .4), (r + .16, zz + .4), (r + .02, zz + .5)], 28, p).move(r + .2, 0, 0) if kind == "ww1" else None)
    return k


@item("sabretache", "pouches", "hussar's flat pouch on three slings from the belt; face: cloth or 'black' (campaign), emblem, lace", color="black", face="red")
def sabretache(c, w=27.0, h=33.0, face="red", emblem_="crown", lace="gold", metal="brass", drop=42.0, sling="white", edge=2.2):
    m, b = c.leather("black"), c.metal(metal)
    o = ccw(cut([(-w * .36, 0), (w * .36, 0), (w * .50, -h * .80), (w * .46, -h * .93), (0, -h), (-w * .46, -h * .93), (-w * .50, -h * .80)], 2.0, 4))
    k = Kit(c, pad(dense(o, 2.5), .9, m, .25, .5))
    if face != "black":
        k.patch(inset(dense(o, 2), .6), .22, text("broadcloth", face, CLOTH, wear=.2 * c.wear, dirt=.2), stiff=.5)
        e = inset(dense(o, 1.4), .6 + edge / 2)
        k.add(band(k.line(np.concatenate([e, e[:1]]), 1.2, 0, .02, 0)[:-1], edge, .16, c.metal(lace) if lace in METAL else text("silk", lace, CLOTH), closed=True))
    if emblem_:
        k.on(plaque(emblem_, w * .42, b), 0, -h * .52, flat=1)
    s = c.leather(sling)
    for y0, y1 in ((-w * .30, -7), (0, 1), (w * .30, 9)):
        k.add(ring_(2.4, b).move(.2, y0, 1.0), band(path([(.3, y0, 1.6), (.8, y0 * .8 + y1 * .2, drop * .35), (.5, y1, drop)], 12), 1.8, .22, s), buckle(1.9, None, "frame", b).move(.8, y0 * .75 + y1 * .25, drop * .28))
    return Kit(c, k.part.move(0, 0, -drop))


@item("grenade bag", "grenades", "cloth bag with n stick grenades, their handles up (China, Viet Nam, Germany)", color="khaki")
def grenade_bag(c, n=4, w=None, h=21.0, kind="chinese stick", flap=False):
    m, w = c.cloth(kind="cotton"), w or n * 6.0 + 1.5
    k = Kit(c, soft(w, h, 6.6, m, 10, 3, "rim", r=1.2, frames_=24))
    for i in range(n):
        y = (i - (n - 1) / 2) * 6.0
        k.add(grenade_(c, kind).rot("x", 180).move(.2, y, -14.0 + (i % 2) * 1.0))
        if i:
            k.sew([(y - 3, -3), (y - 3, -h + 2)])
    k.strap([(y, -1.4) for y in np.linspace(-w * .47, w * .47, 9)], 1.6, .14, m, sew=True)
    return k


@item("rocket bag", "ammunition", "canvas bag for three bazooka (or RPG: kind='rpg') rockets, tails up", color="od")
def rocket_bag(c, n=3, h=42.0, kind="m6"):
    m, w = c.cloth(kind="canvas"), n * 6.6 + 3
    k = Kit(c, soft(w, h, 8.5, m, 8, 6, "rim", r=1.6, step=2.0))
    g, st = "paint #55573a wear=.4", c.metal("park")
    for i in range(n):
        y = (i - (n - 1) / 2) * 6.6
        if kind == "m6":                                        # round shroud with six fins
            k.add(cyl(1.6, 14, 12, g).move(4.2, y, -4), turn([(2.9, 5), (2.9, 9.5), (2.75, 9.5), (2.75, 5)], g, 18, .05).move(4.2, y, 0), *[box(.12, 1.5, 4.4, g).move(0, 2.2, 7.2).rot("z", a).move(4.2, y, 0) for a in range(0, 360, 60)])
        else:
            k.add(cyl(1.9, 20, 12, "paint #5b5a3a wear=.4").move(4.2, y, -4), turn([(1.9, 14), (2.0, 15), (1.2, 16), (1.2, 27), (0, 27)], "wood #7a6a4a", 12).move(4.2, y, 0), *[box(.1, 1.6, 7, st).move(0, 1.7, 22).rot("z", a).move(4.2, y, 0) for a in range(0, 360, 90)])
    k.strap([(y, -1.6) for y in np.linspace(-w * .47, w * .47, 9)], 2.2, .2, m, sew=True)
    k.strap([(0, -h * .3), (0, -h * .62)], 2.4, .2, m, sew=True)
    return k


@item("ak pouch", "pouches", "one curved magazine pocket of the type 56 chest rig; small=True: side pocket for grenades or oil bottle", color="pea")
def ak_pouch(c, small=False, z=0.0):
    m, wd = c.cloth(kind="canvas"), c.wood("wood #6b4a2e")
    w, h, d = (6.6, 11.5, 3.8) if small else (9.2, 24.0, 4.4)
    k = pouch(c, w, h, d, .55 if small else .40, "round", m, over=.4, fr=1.2, t=.2, z=z, swell=.8, r=1.1, cols=11, sew=.45, stiff=.5)
    q = -h * (.55 if small else .40)
    for y in ((0,) if small else (-w * .24, w * .24)):
        k.strap([(y, z + q + 1.4), (y, z + q - 2.6)], .8, .14, m)
        k.on(turn([(0, -1.3), (.42, -1.2), (.5, 0), (.42, 1.2), (0, 1.3)], wd, 8).rot("x", 90).move(.4, 0, 0), y, z + q - 2.2)
    return k if small else Kit(c, k.part.bend(lambda P: np.c_[P[:, 0] + .004 * np.minimum(P[:, 2] - z + 8, 0) ** 2, P[:, 1:]]))


@item("bar pouch", "pouches", "US belt pocket for two magazines of the automatic rifle", color="khaki")
def bar_pouch(c, w=10.4, h=16.5, d=4.8, z=5.5):
    return web_pocket(c, w, h, d, z, .42, "wave")


@item("gazyrs", "ammunition", "row of cartridge tubes on the breast of a Cossack or Caucasian coat (one side)", color="black", tube="ivory")
def gazyrs(c, n=9, tube="ivory", cap="silver", L=8.0, pitch=1.42, h=7.0, cloth_=None):
    w = n * pitch + 1.0
    m = text("broadcloth", cloth_ or c.color, CLOTH) if (cloth_ or c.color) not in LEATHER or cloth_ else c.leather()
    t, b = c.wood(tube) if tube in ("oak", "walnut", "ebony") else tube if tube not in METAL else c.metal(tube), c.metal(cap)
    q = [pad(rect(w, h, .4, 2, 0, -h / 2), .3, m)]
    for i in range(n):
        y = (i - (n - 1) / 2) * pitch
        q += [turn([(0, -h + .6), (.52, -h + .7), (.55, -h + 1.4), (.55, 1.0)], t, 9, .05).move(.75, y, 0), turn([(.55, .9), (.62, 1.0), (.62, 2.6), (.4, 3.1), (0, 3.3)], b, 9, .05).move(.75, y, 0)]
    y = np.linspace(-w / 2 + .3, w / 2 - .3, n * 6 + 1)
    for z in (-h * .30, -h * .72):
        x = .32 + 1.08 * np.abs(np.sin(PI * (y / pitch + (n % 2) / 2 + 0.0 + .5 * 0))) ** .5 if n % 2 == 0 else .32 + 1.08 * np.abs(np.cos(PI * y / pitch)) ** .5
        q.append(sheet(np.stack([np.stack([x, y, 0 * y + z + dz], 1) for dz in (-.8, .8)]), .12, m))
    return join(q)


@item("tool cover", "tools", "British web cover for the head of the 1908 or 1937 entrenching tool", color="khaki")
def tool_cover(c, w=20.0, h=17.0, metal="brass"):
    m = c.cloth(kind="canvas")
    o = ccw(dense(cut([(-w / 2, 0), (w / 2, 0), (w * .46, -h * .45), (0, -h), (-w * .46, -h * .45)], 2.2), 2))
    k = Kit(c, pad(o, 3.0, m, .9, 1.0))
    k.sew(inset(o, .8), closed=True)
    k.strap([(0, -1), (0, -h * .85)], 2.4, .22, m, sew=True)
    return k.on(buckle(2.4, 2.4, "slide", c.metal(metal)), 0, -h * .4)


@item("tool helve", "tools", "wooden helve of the British tool with its steel ferrule, on the bayonet frog")
def tool_helve(c, L=39.0):
    return turn([(0, -L), (1.6, -L), (1.7, -L + .6), (1.45, -L + 4), (1.35, -L * .4), (1.6, -4), (1.6, -3.8)], c.wood("ash"), 14, .2).move(1.7, 0, 0) + turn([(1.7, -4.2), (1.85, -4), (1.85, 1.2), (1.5, 1.4), (0, 1.4)], c.metal("iron"), 14).move(1.7, 0, 0)


@item("reserve chute", "packs", "paratrooper's reserve pack for the chest with its red handle; main=True: the big back pack", color="od")
def chute(c, main=False):
    w, h, d = (38, 52, 19) if main else (38, 22, 17)
    m = c.cloth(kind="canvas")
    k = Kit(c, rough(rbox(w, h, d, 3.2, m, 3.0), .35, 9, 5))
    k.strap([(0, -.8), (0, -h + 1)], 3.6, .2, m, sew=True)
    for z in ((-h * .2, -h * .5, -h * .8) if main else (-h * .28, -h * .72)):
        k.strap([(y, z) for y in np.linspace(-w * .46, w * .46, 7)], 1.6, .18, "rubber #2a2824")
    if not main:
        k.add(tube(path([(d * .5, w / 2, -6), (d * .5, w / 2 + 2.6, -6.5), (d * .5, w / 2 + 2.6, -14), (d * .5, w / 2, -14.5)], 14), .55, 7, "paint #a5281e"))
    return Kit(c, k.part.move(0, 0, h / 2))


# ================================================================ powder, bullets, match
def shade_(p, f):
    """darkens (negative) or lightens a part: f(points) -> -1..1"""
    p.at["tint"] = np.asarray(f(p.v), float)[:, None] * np.ones(3)
    return p


def hornlike(P, r0, r1, m="horn #b39a6b rough=.35 var=.25", seg=18, dark=.65, oval_=.86, n=26, power=.75):
    """animal horn along a line, thick end first, its tip darker"""
    Q = path(P, n)
    t = np.linspace(0, 1, n)
    r = r1 + (r0 - r1) * (1 - t) ** power
    o = ring(seg, 1) * (1, oval_)
    T, S, N = frames(Q, (1, 0, 0))
    V = Q[:, None] + S[:, None] * (o[None, :, 0] * r[:, None])[..., None] + N[:, None] * (o[None, :, 1] * r[:, None])[..., None]
    p = grid(V, wrap=True, mat=m, caps=True)
    p = p if volume(p) > 0 else p.flip()
    k = np.concatenate([np.repeat(t, seg)] + [np.full(len(p.v) - n * seg, 0.0)])[:len(p.v)]
    p.at["tint"] = (-dark * k ** 2.2 + .10 * noise(p.v * (1, 1, 1), 3.5, 3) * (1 - k))[:, None] * np.ones(3)
    p.Q, p.r = Q, r
    return p


def collar_(Q, i, r, w, m, k=1.0):
    """ring round a line of points at index i"""
    a = np.arange(16) * 2 * PI / 16
    T = Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)]
    f = frame(T, (1, 0, 0))
    e = np.cos(a)[:, None] * f[:, 1] + np.sin(a)[:, None] * f[:, 2]
    return band(Q[i] + e * r, w, .18 * k, m, e, closed=True)


@item("powder horn", "powder", "cow horn on a cord, 1600-1880; mount: wood, brass, silver, leather; size L", color="#b8a070", mount="wood")
def powder_horn(c, L=26.0, r=3.6, mount="wood", cord_="brown", flat=.86, band_=True, bend_=1.0):
    m = c.color if " " in c.color else "horn %s rough=.35 var=.3" % c.color
    e = c.wood("walnut") if mount == "wood" else c.leather("dark") if mount == "leather" else c.metal(mount)
    x = r * .95
    P = [(x, -L * .42, -L * .20 * bend_), (x, -L * .20, -L * .33 * bend_), (x, L * .08, -L * .34 * bend_), (x, L * .32, -L * .20 * bend_), (x, L * .46, .02 * L)]
    h = hornlike(P, r, r * .24, m, oval_=flat)
    Q, d = h.Q, h.Q[0] - h.Q[1]
    d /= np.linalg.norm(d)
    q = [h, lathe([(r * 1.03, -.3), (r * 1.06, .2), (r * .95, .8), (r * .55, 1.5), (.5, 1.8), (.55, 2.5), (0, 2.6)], 18, e).scale((flat, 1, 1)).xf(np.stack([np.array([1.0, 0, 0]), np.cross(d, (1, 0, 0)), d], 1)).move(*Q[0])]
    if band_:
        q += [collar_(Q, 2, h.r[2] * .97, .8, e), collar_(Q, 19, h.r[19] * 1.02, .6, e), collar_(Q, 21, h.r[21] * 1.02, .4, e)]
    u = Q[-1] - Q[-2]
    u /= np.linalg.norm(u)
    q.append(tube([Q[-1] - u * .3, Q[-1] + u * 1.0, Q[-1] + u * 2.2], [r * .28, r * .24, r * .13], 8, e if mount != "wood" else c.metal("brass")))
    l = c.leather(cord_) if cord_ in LEATHER else text("wool", cord_, CLOTH)
    q += [cord([Q[1] + (0, 0, r * .7), Q[1] + (-.6, .5, r * 2.2), (.35, -L * .24, 5.0)], .28, l), cord([Q[20] + (0, 0, .4), Q[20] + (-.8, -.4, 3.2), (.35, L * .16, 5.0)], .28, l)]
    return join(q)


@item("ram horn", "powder", "coiled ram's horn for powder (Asia, Africa, Balkans)", color="#7a6446")
def ram_horn(c, r=3.4, R=6.0, mount="brass"):
    m = "horn %s rough=.45 var=.35" % c.color if " " not in c.color else c.color
    t = np.linspace(0, 1, 12)
    a = np.radians(200 - 500 * t)
    P = np.c_[r * .9 + 2.6 * t, np.cos(a) * R * (1 - .45 * t), np.sin(a) * R * (1 - .45 * t) - R]
    h = hornlike(P, r, .8, m, n=52)
    k = np.arange(52).repeat(18)
    h.v[:52 * 18] += (h.v[:52 * 18] - h.Q[k]) * (.07 * np.sin(k * 2.1))[:, None]
    e = c.metal(mount)
    return join([h, collar_(h.Q, 1, h.r[1] * 1.02, 1.0, e), ball(r * .9, e, 14, (1, .5, 1)).move(*h.Q[0]), collar_(h.Q, 48, h.r[48] * 1.1, .8, e), cord([h.Q[1] + (0, 0, r), (.6, -R * .5, 2.5), (.3, 0, 5)], .25, "rope")])


@item("powder flask", "powder", "kind: musketeer (iron-bound triangle, 1550-1700), round, copper (1800s pear), curved (Ottoman, Persian, Caucasian), shell (Mughal), bag", color=None, kind="musketeer")
def powder_flask(c, kind="musketeer", metal=None):
    if kind == "musketeer":
        w, i = c.stuff(c.color or "black", "velvet") if c.color not in LEATHER else c.leather(), c.metal(metal or "iron")
        o = cut([(-8.5, -17), (8.5, -17), (2.6, 0), (-2.6, 0)], 1.2)
        k = Kit(c, pad(dense(ccw(o), 2), 3.6, w, .7, .8))
        e = dense(inset(ccw(o), .3), 1.2)
        k.add(tube(np.c_[k.x(e[:, 0], e[:, 1]) - .1, e], .35, 6, i, closed=True, up=(1, 0, 0)), turn([(2.6, -1), (2.7, .4), (1.2, 1.4), (.95, 5.0), (1.2, 5.2), (1.2, 5.9), (0, 6)], i, 14).move(2, 0, 0), tube([(2.6, 1.2, 1.6), (3.4, 2.4, 2.4), (3.2, 2.6, 5.0)], .25, 5, i))
        k.strap([(-6, -12.5), (6, -12.5)], .9, .15, i).F
        k.strap([(0, -2), (0, -16.5)], .9, .15, i)
        return k.on(lathe([(1.7, 0), (1.6, .2), (.8, .5), (0, .55)], 14, i, "x"), 0, -9.5)
    if kind == "copper":
        m = c.metal(metal or "copper")
        p = lathe(path([(0, -17), (3.6, -16), (4.8, -12.5), (3.9, -7), (1.9, -2.5), (1.4, 0)], 24), 24, m).scale((.55, 1, 1)).move(2.7, 0, 0)
        b = c.metal("brass")
        return join([p, turn([(1.5, -.4), (1.9, -.2), (1.9, .8), (1.0, 1.1), (.8, 5), (0, 5.1)], b, 14).move(2.7, 0, 0), tube([(3.8, .6, .4), (4.4, 1.6, 1.6), (3.6, 1.2, 3.4)], .22, 5, b), emblem("eagle us", 5.0, m).scale((.6, 1, 1)).move(5.0, 0, -11.5), ring_(1.6, b).rot("z", 90).move(2.7, 4.9, -9), ring_(1.6, b).rot("z", 90).move(2.7, -4.9, -9)])
    if kind == "round":
        w, b = c.leather(c.color or "brown"), c.metal(metal or "brass")
        q = [disc(14, 4.8, w, .3, 28, .7), turn([(1.6, -.6), (1.7, .4), (1.0, 1.0), (.8, 4.0), (1.0, 4.2), (0, 4.8)], b, 14).move(2.4, 0, 0)] + [lathe([(r, 4.55 - .0 * r), (r + .3, 4.75), (r + .6, 4.5)], 26, b, "x").move(0, 0, -7) for r in (1.8, 4.6)]
        return join(q)
    if kind == "bag":
        m = c.leather(c.color or "natural")
        return join([rough(lathe(path([(0, -14), (4.2, -13), (5.2, -9), (3.6, -4), (1.2, -1), (1.0, 0)], 20), 22, m).scale((.6, 1, 1)).move(3.1, 0, 0), .2, 4), turn([(1.0, -.6), (1.1, .2), (.8, 2.6), (0, 2.7)], "bone", 12).move(3.1, 0, 0), cord(np.c_[3.1 + .75 * np.cos(np.arange(12) * PI / 6), 1.25 * np.sin(np.arange(12) * PI / 6), np.full(12, -.9)], .2, "rope", True)])
    sh = kind == "shell"                                        # curved metal, horn or mother-of-pearl flask
    m = c.color if c.color and " " in c.color else ("pearl #d9cdb4" if sh else c.metal(metal or "silver"))
    b = c.metal("gold" if sh else metal or "brass")
    x = 2.6
    P = [(x, -9.5, -5.0), (x, -6.5, -9.0), (x, 0, -10.5), (x, 6.0, -7.6), (x, 8.8, -1.5)]
    n = 34
    Q = path(P, n)
    t = np.linspace(0, 1, n)
    R = np.interp(t, [0, .06, .25, .55, .85, 1], [.4, 2.2, 3.7, 3.0, 1.5, 1.0])
    p = tube(Q, R, 18, m, up=(1, 0, 0), ry=3.7 * .68)
    q = [p] + [collar_(Q, i, R[i] * .92, .5, b) for i in (3, 13, 22, 28)]
    q += [turn([(1.0, -.3), (1.2, .3), (.7, .8), (.6, 2.6), (.9, 2.8), (0, 3.4)], b, 12).move(*Q[-1]), ball(1.0, b, 10).move(*Q[0])] + [ring_(1.5, b).rot("z", 90).move(*(Q[i] + (0, 0, R[i] * .95))) for i in (8, 24)]
    if not sh:                                                  # raised ornament
        q += [ball(.32, b, 6).move(*(Q[i] + (R[i] * .66, 0, R[i] * f))) for i in range(6, 27, 2) for f in (-.35, .35)]
    q.append(cord([Q[8] + (0, 0, 4.5), (1.0, -2, 1.5), (.3, 0, 5.5)], .2, "silk #7a1f22", twist=True))
    return join(q)


@item("apostle", "powder", "one wooden powder bottle of a bandolier, hanging on two cords", color="#2c2a28")
def apostle(c, L=10.5, r=1.45, drop=3.6):
    m = c.color if " " in c.color else "paint %s under=wood wear=%.2f rough=.55" % (c.color, .4 + .5 * c.wear)
    q = [turn([(0, -L), (r * .85, -L), (r, -L + .3), (r * .92, -L * .8), (r, -L * .5), (r * .95, -2.6), (r * 1.12, -2.5), (r * 1.14, -2.1), (r * 1.02, -1.9), (r * .95, -.5), (r * .5, -.1), (0, 0)], m, 13, .08)]
    q += [cyl(.35, 1.1, 6, m, "x").move(-.55, y, -2.3) for y in (-r * 1.2, r * 1.2)]
    q += [wire([(0, y * r * 1.25, -2.3), (0, y * r * 1.1, -.4), (-.6, y * .75, drop)], .13, "rope #b09a6c", seg=4) for y in (-1, 1)]
    return join(q).move(r + .1, 0, -drop)


@item("bullet bag", "powder", "small leather purse with a drawn mouth", color="natural")
def bullet_bag(c, w=9.0, h=9.0, d=6.0):
    m = c.leather()
    p = sack(w, h, d, m, .42, 2.6, 8, c.seed, 30, .55, rows=16)
    return join([p, cord([(d * .7, .5, .1), (d * 1.0, 1.2, -1.5), (d * .95, 1.6, -4.5)], .16, "rope #6a4a2a", twist=False), cord([(d * .7, -.5, .1), (d * 1.0, -.8, -1.8), (d * .9, -1.6, -5)], .16, "rope #6a4a2a", twist=False)])


@item("coil", "powder", "hank of cord hanging from the belt: match (r=.35), rope (r=.55, d=30), lasso (d=36, color='#8a6a42')", color="#b7a27a")
def coil(c, d=15.0, r=.38, turns=6, tie=True, long=1.45, end=True):
    m = c.color if " " in c.color else "rope " + c.color
    rng = np.random.default_rng(c.seed + 2)
    k = 26 * turns
    a = np.linspace(0, 2 * PI * turns, k)
    R = d / 2 * (1 + .05 * np.repeat(rng.normal(0, 1, turns + 1), 26)[:k] * np.sin(a / 2) ** 2)
    lay = np.floor(a / 2 / PI)
    P = np.c_[r * 1.2 + (lay % 3) * r * 1.6 + .2 * np.sin(3 * a + lay), np.sin(a) * R * .82 + (lay - turns / 2) * r * .5, -d * long / 2 + np.cos(a) * R * long + (lay % 2) * r * 1.2 * np.sign(np.cos(a))]
    q = [cord(P, r, m, step=2.4, seg=5 if r < .5 else 7)]
    if tie:
        t = np.linspace(-PI, PI, 8 * 5)
        q.append(cord(np.c_[r * 3 + np.cos(t * 5) * r * 4.2, np.sin(t * 5) * (r * turns * .55 + r), -r * 2 - np.linspace(0, 5 * r * 1.8, 40)], r * .8, m, seg=6))
    if end:
        q.append(cord([(r * 4, r * 2, -d * long * .95), (r * 5, d * .22, -d * long * 1.02), (r * 4, d * .34, -d * long * 1.22)], r, m, seg=6))
    return join(q)


# ================================================================ charms, purses
@item("amulet", "charms", "kind: square (leather-sewn writing), tube (silver or leather), horn, bundle, claw, shell, disc; for strings round neck, arm, chest, hat: more charms in GUIDE_africa.md, GUIDE_india.md, GUIDE_plains.md", color="brown", kind="square")
def amulet(c, kind="square", s=1.0, cord_=True):
    m = c.stuff(kind="leather")
    if kind == "square":
        k = Kit(c, pad(dense(rect(5.0, 5.4, .5, 2, 0, -3.2), .9), 1.0, m, .3, .35))
        k.sew(rect(4.2, 4.6, .4, 2, 0, -3.2), closed=True, gap=.55, l=.34)
        q = k.q + ([band(path([(.5, 0, -.7), (.9, 0, .1), (.5, 0, .7), (0, 0, .2)], 8), 1.4, .15, m)] if cord_ else [])
    elif kind == "tube":
        b = c.metal(c.color) if c.color in METAL else m
        q = [cyl(1.0, 7, 14, b, "y", .15).move(1.0, -3.5, -2.2)] + [lathe([(1.02, y), (1.18, y + .1), (1.18, y + .6), (1.02, y + .7)], 14, b if c.color in METAL else "brass", "y").move(1.0, 0, -2.2) for y in (-3.4, -.35, 2.7)] + [ring_(1.2, b, .12).rot("z", 90).move(1.0, y, -.8) for y in (-2.6, 2.6)]
    elif kind == "horn":
        h = hornlike([(1.2, 0, -.6), (1.3, .3, -3), (1.2, 1.6, -6), (1.1, 3.6, -7.6)], 1.2, .2, "horn #4a3a28", 10, n=12)
        q = [h, band(np.c_[1.2 + 1.2 * np.cos(np.arange(10) * PI / 5), 1.2 * np.sin(np.arange(10) * PI / 5), np.full(10, -.9)], 1.2, .2, m, np.c_[np.cos(np.arange(10) * PI / 5), np.sin(np.arange(10) * PI / 5), 0 * np.arange(10)], closed=True)]
    elif kind == "claw":
        q = [hornlike([(.7, 0, 0), (.9, .1, -1.8), (.8, .9, -3.6), (.7, 2.2, -4.8)], .85, .08, "horn #2c241c", 8, n=10)]
    elif kind == "shell":
        q = [ball(1.1, "shell", 12, (.55, .72, 1.1)).move(.6, 0, -1.2), pad(rect(.25, 1.7, .1, 1, 0, -1.2), .06, "plain #3a2c22", x=1.17)]
    elif kind == "disc":
        q = [turn([(0, 0), (2.4, 0), (2.4, .25), (2.0, .35), (1.7, .2), (.7, .3), (.5, .55), (0, .6)], c.metal(c.color if c.color in METAL else "silver"), 22, .05, "x").move(0, 0, -2.4)]
    else:
        q = [sack(4.6, 5.0, 3.6, m, .36, 1.4, 7, c.seed, 20, .55, rows=10)]
    return join(q).scale(s)


@item("medicine pouch", "charms", "small beaded hide bag with fringe (Plains, Andes, Africa)", color="#c2a273", beads="#c8d4d8,#2f5a86,#9c2a22")
def medicine_pouch(c, w=9.0, h=12.0, beads="#c8d4d8,#2f5a86,#9c2a22", fringe=9.0):
    m = "suede %s dirt=.35" % c.color if " " not in c.color else c.color
    k = Kit(c, rbox(w, h, 2.6, (1.1, 1.3, 1.3), m, 1.6))
    k.flap(w * .98, h * .42, 0, "half", .4, .16, m, sew=0, cols=13)
    b = beads.split(",")
    for i in range(7):                                          # bands of beads
        z = -h * .48 - i * .62
        a = np.linspace(-w * .40, w * .40, 22)
        X = k.x(a, 0 * a + z)
        k.q.append(join([ball(.26, "glass %s rough=.3" % b[(abs(2 * j - 21) // 2 // 3 + i // 2) % len(b)] if False else "plain %s rough=.25" % b[(abs(2 * j - 21) // 6 + i // 2) % len(b)], 5).move(x + .1, y, z) for j, (x, y) in enumerate(zip(X, a))]))
    rng = np.random.default_rng(4)
    for y in np.linspace(-w * .46, w * .46, 19):
        l = fringe * rng.uniform(.8, 1.05)
        k.add(tube([(1.3, y, -h + .3), (1.5 + rng.normal(0, .2), y + rng.normal(0, .2), -h - l * .5), (1.3, y + rng.normal(0, .5), -h - l)], [.2, .17, .1], 4, m))
    return k


@item("parfleche", "charms", "painted rawhide envelope of the Plains", color="rawhide", paint="#9c3a24,#2f5a6a,#c9962f")
def parfleche(c, w=30.0, h=42.0, d=5.0, paint="#9c3a24,#2f5a6a,#c9962f"):
    m = c.leather(rough=.7)
    k = Kit(c, rbox(w, h, d, (1.6, 1.6, 1.6), m, 4).bend(lambda P: np.c_[P[:, 0] + (P[:, 0] > 1) * 1.2 * np.cos(PI * P[:, 1] / w), P[:, 1:]]))
    k.flap(w, h * .5, 0, "square", .8, .25, m, sew=0, cols=13)
    k.flap(w, h * .5 - .3, 0, "square", .8, .01, m, sew=0, cols=5, lift=-3) if False else None
    p = ["paint %s under=wood wear=.35 rough=.8" % x for x in paint.split(",")]
    for zc in (-h * .25, -h * .76):
        H, W = h * .43, w * .9
        for s in (1, -1):
            k.patch([(0, zc), (s * W * .22, zc + H * .47), (-s * 0, zc + H * .47)][::s], .03, p[0], step=3, rings=(.6, .2))
            k.patch([(0, zc), (s * W * .22, zc - H * .47), (0, zc - H * .47)][::-s], .03, p[0], step=3, rings=(.6, .2))
            k.patch([(s * W * .10, zc), (s * W * .30, zc + H * .40), (s * W * .46, zc), (s * W * .30, zc - H * .40)][::-s], .035, p[1], step=3, rings=(.6, .2))
            k.patch([(s * W * .22, zc), (s * W * .30, zc + H * .2), (s * W * .38, zc), (s * W * .30, zc - H * .2)][::-s], .05, p[2], step=3, rings=(.6, .2))
        o = rect(W, H, .1, 1, 0, zc)
        P = k.line(np.concatenate([dense(o, 2), o[:1]]), 1.5, 0, .03, 0)
        k.add(band(P, .5, .03, p[1], closed=False))
    return k.strap([(0, -h * .40), (0, -h * .62)], 1.0, .15, "suede #7a5a3a") and k


@item("sporran", "charms", "Highland purse; kind: leather (1650-1780, drawn mouth with tassels), hair (1800-1918, long goat hair and black tassels)", color=None, kind="hair")
def sporran(c, kind="hair", tassels=2, metal="silver", hair="#cfc8b6", tassel="#1c1a18"):
    b = c.metal(metal)
    if kind == "leather":
        m = c.leather(c.color or "brown")
        k = Kit(c, soft(17, 17, 6, m, 9, 6, "top", r=2.4, form=((0, .62, .7), (.35, 1, 1), (1, .9, 1))))
        k.flap(11, 5.5, 0, "half", .4, .25, m, cols=13)
        for y in (-4, 0, 4):
            k.add(cord([(k.x(y, -5.5) + .3, y, -5.5), (k.x(y, -8) + .6, y * 1.05, -8), (k.x(y, -10) + .5, y * 1.1, -10.5)], .18, m), turn([(0, -4), (.7, -4), (.5, -1.2), (.7, -.7), (.3, 0)], m, 10).move(float(k.x(y, -10)) + .6, y * 1.1, -10))
        return k
    base = stack([(-26, .5, 4, 1.2), (-22, 1.5, 7, 1.8), (-8, 2.2, 7.6, 2.2), (0, 1.8, 6.0, 1.8)], "hair %s" % hair, 20, 2.4)
    k = Kit(c, base, fur(base, 2400, 11.0, "hair %s rough=.7" % hair, lift=.07, w=.5, wild=.07, where=lambda P: (P[:, 0] > 1) * (P[:, 2] < -.5) * 1.0, vary=.25))
    k.add(pad(cut([(-6.4, -1), (6.4, -1), (7.2, 3.0), (3.5, 4.8), (0, 5.4), (-3.5, 4.8), (-7.2, 3.0)], 1), .5, b, .15, .3, x=3.2), emblem("thistle" if False else "star", 3.2, b).move(4.1, 0, 2.0))
    for i in range(tassels):
        y = (i - (tassels - 1) / 2) * 6.4 / max(tassels - 1, 1) * 1.1
        k.add(cord([(4.0, y * .8, -.8), (5.0, y, -4), (5.2, y, -7)], .2, "plain %s" % tassel), turn([(1.0, 0), (1.15, .8), (.9, 2.4), (.5, 3.0), (0, 3.1)], b, 14).move(5.0, y, -9.8), fur(cyl(.9, 9, 10, "x").move(5.0, y, -18.6), 160, 9, "hair %s" % tassel, lift=.05, w=.45, wild=.05), cyl(.8, 8, 8, "hair %s" % tassel).move(5.0, y, -18))
    return k


# ================================================================ arrows, quivers, bow cases
def arrow(L=30.0, r=.38, feather="#d8d0bc", nock="#7a1f22", wood="ash", vanes=11.0, fw=1.25, seg=5):
    """the upper part of an arrow: nock at the origin, shaft down to -L"""
    q = [tube([(0, 0, -L), (0, 0, 0)], r, seg, wood), cyl(r * 1.25, 1.6, 6, "paint " + nock).move(0, 0, -.8)]
    for a in (90, 210, 330):
        o = [(r * .6, -1.6), (r + fw * .55, -2.0), (r + fw, -3.6), (r + fw * .85, -vanes * .55), (r * .8, -vanes - 1.4)]
        q.append(plate(o, .09, "feather %s" % feather).rot("z", a))
    return join(q)


def sheaf(n, L=30.0, spread=16.0, w=8.0, d=2.5, rows=2, seed=0, flat=True, uneven=2.5, **kw):
    """a bunch of arrows standing in a quiver whose mouth is at z = 0; spread: degrees of the fan"""
    rng = np.random.default_rng(seed)
    a = arrow(L + 6, **kw)
    q = []
    for i in range(n):
        u = (i % math.ceil(n / rows)) / max(math.ceil(n / rows) - 1, 1) * 2 - 1
        v = i // math.ceil(n / rows) - (rows - 1) / 2
        q.append(a.rot("z", rng.uniform(0, 120)).move(0, 0, L + rng.uniform(-uneven, uneven)).rot("y", rng.normal(0, 1.2) + v * 3).rot("x", -u * spread / 2 + rng.normal(0, 1)).move(v * d / max(rows - 1, 1) + .3 * rng.normal(), u * w / 2, 0))
    return join(q)


@item("quiver", "archery", "kind: steppe (Mongol, Tatar, Qing), mughal, african, plains, japanese (ebira), utsubo, tube, bark; panel: colour of its cloth; hung at the right hip or on the back", color="brown", kind="steppe")
def quiver(c, kind="steppe", n=9, panel=None, metal="brass", feather="#cfc6b0", nock="#7a1f22", lid=False, fringe=True):
    m, b = c.stuff(kind="leather"), c.metal(metal)
    if kind in ("steppe", "mughal"):
        W, w, L, d = (19, 12, 40, 6.0) if kind == "steppe" else (15, 7.5, 46, 5.5)
        o = cut([(-w / 2, -L), (w / 2, -L), (W / 2, -L * .45), (W / 2 + .6, -1.5), (0, 1.6), (-W / 2 - .6, 5.5), (-W / 2, -L * .45)], 2.0)
        k = Kit(c, pad(dense(ccw(o), 2.5), d, m, 1.2, .9))
        e = inset(ccw(dense(o, 1.4)), .9)
        k.add(band(k.line(np.concatenate([e, e[:1]]), 1.2, 0, .02, 0)[:-1], 1.1, .16, c.leather("dark") if kind == "steppe" else c.metal("gold"), closed=True))
        if panel:
            k.patch(inset(ccw(dense(o, 2)), 2.2), .1, text("velvet" if kind == "mughal" else "wool", panel, CLOTH))
        for z, r in ((-L * .22, 2.0), (-L * .52, 1.7), (-L * .78, 1.3)):
            k.on(turn([(r, 0), (r * .9, .2), (r * .55, .3), (r * .45, .65), (0, .8)], b, 16, .04, "x"), 0, z)
            for y in (-1, 1):
                k.on(rivet(b, .45), y * (W * .30 if z > -L * .4 else w * .30), z + 1.5)
        k.add(sheaf(n, 21, 26, W * .72, 2.4, 2, 3, feather=feather, nock=nock).rot("x", 8).move(d * .55, -.5, 0))
        k.add(*[dring(2.6, b, .2).rot("x", 180).move(d * .5, y, z) for y, z in ((-W / 2 + 1, 4.5), (W / 2 - .5, -1.0))])
        return k
    if kind in ("african", "tube", "bark"):
        R, L = (5.2, 50) if kind == "african" else (4.4, 48)
        bm = m if kind != "bark" else c.wood("bamboo")
        k = Kit(c, turn([(0, -L), (R * .72, -L), (R * .8, -L + 1), (R * .92, -L * .4), (R, -.6), (R, 0), (R * .85, 0), (R * .85, -4)], bm, 22, .3).move(R, 0, 0))
        for z in (-3, -L * .35, -L * .66, -L + 3):
            r = np.interp(z, [-L, -L * .4, 0], [R * .78, R * .92, R]) + .05
            k.add(lathe([(r, z - .9), (r + .28, z - .7), (r + .3, z), (r + .28, z + .7), (r, z + .9)], 22, c.leather("red" if kind == "african" else "dark")).move(R, 0, 0))
        if lid:
            k.add(turn([(R + .3, -5), (R + .4, 0), (R * .9, 3), (R * .3, 4.4), (.5, 5.6), (0, 5.7)], c.leather("red"), 22).move(R, 0, 0))
        else:
            k.add(sheaf(n, 19, 12, R * 1.1, R, 3, 5, feather=feather, nock=nock).move(R, 0, 0))
        if kind == "african" and fringe:
            rng = np.random.default_rng(2)
            for z in (-L * .35, -L + 3):
                for a in np.linspace(-1.9, 1.9, 15):
                    p0 = np.array([R + math.cos(a) * (R * .95), math.sin(a) * (R * .95), z - .6])
                    k.add(tube([p0, p0 + (.4 * math.cos(a), .4 * math.sin(a), -4), p0 + (rng.normal(0, .3), rng.normal(0, .5), -9 - rng.uniform(0, 2))], [.28, .24, .14], 4, m))
        return k
    if kind == "plains":                                        # otter-skin quiver and bow case, tail and trade cloth
        h = "hair #3a281c rough=.6"
        q = []
        for x, y, R, L in ((3.4, 0, 4.4, 62), (2.0, 8.5, 2.8, 92)):
            p = stack([(-L, 1.4, 1.8, x, y), (-L + 2, R * .55, R * .75, x, y), (-L * .5, R * .62, R * .9, x, y), (-2, R * .7, R, x, y), (0, R * .72, R * 1.05, x, y)], "hide #3a281c", 18, 2.2)
            q += [p, fur(p, 1100 if R > 4 else 800, 3.4, h, lift=.12, w=.5, wild=.15, seed=int(R))]
        red = text("wool", "red", CLOTH)
        q += [sheaf(n, 20, 16, 5.5, 2.5, 2, 7, feather="#4a3a2a", nock="#2a4a6a").move(3.4, 0, 0), sheet(np.array([[(6.6 + .3 * math.sin(3 * v + u), (u - .5) * 9, -2 - v * 26) for u in np.linspace(0, 1, 7)] for v in np.linspace(0, 1, 9)]), .2, red)]
        rng = np.random.default_rng(1)
        q += [tube([(6.4, y, -28), (6.8, y + rng.normal(0, .5), -36), (6.4, y + rng.normal(0, 1), -28 - rng.uniform(14, 20))], [.25, .2, .1], 4, "suede #b8935e") for y in np.linspace(-4.4, 4.4, 14)]
        q.append(tube(path([(2.0, 8.5, -20), (2.0, 8.5, 2), (2.4, 9.0, 12), (1.6, 10.5, 19)], 12), [1.0] * 11 + [.6], 7, "ash"))
        return join(q)
    if kind == "japanese":                                      # ebira: low box, arrows held by a cord
        l = c.metal("#1d1512") if c.color == "brown" else m
        k = Kit(c, rbox(15, 9, 8, .5, l, 5).move(0, 0, -33), rbox(13, 3, 7, .4, "straw", 5).move(.5, 0, -31.5), *[tube(path([(1.0, y, -34), (.8, y * .9, -14), (.8, y * .6, 0), (.8, 0, 3)], 14), .55, 7, l) for y in (-6.5, 6.5)])
        k.add(sheaf(n if n != 9 else 16, 62, 22, 9, 3, 2, 9, feather=feather, nock=nock, vanes=15, fw=1.5).move(4, 0, -34))
        return k.add(cord([(5.5, -5.5, -14), (6.8, 0, -13.4), (5.5, 5.5, -14)], .4, "silk #a03a2a"))
    k = [stack([(-52, 1.5, 2.2, 5), (-49, 3.4, 4.4, 5), (-30, 3.8, 5.0, 5), (-10, 5.0, 6.8, 5), (0, 3.6, 4.6, 5), (4, 2.8, 3.4, 5)], "hide #2a201a", 22, 2.2)]     # utsubo
    k.append(fur(k[0], 2200, 4.0, "hair #2a201a", lift=.12, w=.55))
    return join(k + [lathe([(3.5, 3.5), (3.7, 3.8), (3.7, 5.0), (3.2, 5.2)], 20, "lacquer").scale((.85, 1, 1)).move(5, 0, 0)])


@item("bow case", "archery", "flat case with a strung composite bow (Mongol, Tatar, Qing, Mughal, Persian), left hip", color="brown", panel=None)
def bow_case(c, panel=None, metal="brass", bow="#5a3a22", L=44.0):
    m, b = c.stuff(kind="leather"), c.metal(metal)
    o = cut([(-4.0, -L), (3.2, -L), (9.5, -L * .62), (12.5, -L * .28), (12.0, -1), (4, 1), (-5.5, 3.5), (-6.2, -L * .4)], 2.4)
    k = Kit(c, pad(dense(ccw(o), 2.5), 4.4, m, 1.2, .7))
    e = inset(ccw(dense(o, 1.4)), .9)
    k.add(band(k.line(np.concatenate([e, e[:1]]), 1.2, 0, .02, 0)[:-1], 1.1, .16, c.leather("dark") if metal != "gold" else c.metal("gold"), closed=True))
    if panel:
        k.patch(inset(ccw(dense(o, 2)), 2.2), .1, text("wool", panel, CLOTH))
    for y, z, r in ((3.0, -8, 2.0), (2.0, -22, 1.8), (.5, -34, 1.4)):
        k.on(turn([(r, 0), (r * .9, .2), (r * .55, .3), (r * .45, .65), (0, .8)], b, 16, .04, "x"), y, z)
    P = path([(2.2, 1.0, -14), (2.2, 5.5, 0), (2.2, 9.5, 14), (2.2, 9.0, 28), (2.2, 4.0, 38), (2.2, 1.5, 44), (2.2, 2.2, 50)], 34)
    k.add(tube(P, np.interp(np.linspace(0, 1, 34), [0, .3, .7, .86, 1], [1.2, 1.7, 1.5, .9, .8]), 9, "lacquer %s coat=.4 rough=.4" % bow, ry=.9), wire([(2.2, 1.8, 47), (2.2, -4.0, 2), (2.2, -3, -10)], .14, "rope #cfc3a0"), collar_(P, 29, 1.05, 1.2, "leather #7a1f22"), cyl(1.3, 5, 10, "leather #2a1a10", "z").move(0, 0, -2.5).aim(P[8], P[10], (1, 0, 0)) if False else None)
    return k.add(*[dring(2.6, b, .2).rot("x", 180).move(2.2, y, z) for y, z in ((-4.4, 3.4), (10.5, -.6))])


# ================================================================ on the man
BONES = dict(back=dict(Ribcage=.85, Spine1=.15), chest=dict(Ribcage=1.0), low=dict(Spine1=.55, Pelvis=.45), hip=dict(Pelvis=.86, Spine1=.14), left=dict(Pelvis=.72, LLeg=.28), right=dict(Pelvis=.72, RLeg=.28))


def hang(o, thing, *place, at=None, turn=0.0, lift=0.0, sink=.35, upright=.85, bones=None, label="gear", grow=False, fit=True, curl=0.0, **kw):
    """puts a thing (a name for make(), or a Part in units) on the outside of the man so that its back rests on what he wears.
    place: angle (0 front, 90 left) and height, or at = (point, normal). turn: degrees round the outward axis; upright 1: stands straight, 0: follows the slope;
    sink: cm it presses into the cloth; curl: radius in cm to which a wide flat thing is bent round the body; bones: a name from BONES or a dict (default: like the clothes at that place); grow=True: later things lie over it. Returns (part, matrix)"""
    if at is None:
        place = place + tuple(kw.pop(k) for k in ("angle", "z")[len(place):])
        angle, z = place
    p = make(thing, **kw) if isinstance(thing, str) else units(thing.part) if isinstance(thing, Kit) else thing
    if curl:
        p = p.bend(lambda P: np.c_[P[:, 0] - P[:, 1] ** 2 / (2 * curl * CM), P[:, 1] * (1 - .25 * np.minimum(np.abs(P[:, 1]) / (curl * CM), 1) ** 2), P[:, 2]])
    c, n = (np.array(q, float) for q in (at if at is not None else o.spot(angle, Z(z))))
    n = n * (1, 1, 1 - upright)
    n /= np.linalg.norm(n)
    y = np.cross((0, 0, 1) if abs(n[2]) < .95 else (1, 0, 0), n)
    y /= np.linalg.norm(y)
    R = np.stack([n, y, np.cross(n, y)], 1) @ rot("x", turn)
    up = 0.0
    if fit:
        B = p.v[p.v[:, 0] < .10]
        B = B[:: max(1, len(B) // 60)]
        W = c + B @ R.T
        t = o.core.tree
        h = [t.ray_cast(w + n * 2.2, -n, 3.4) for w in W]
        h = np.array([2.2 - a[3] if a[0] is not None else np.nan for a in h])
        if np.isfinite(h).any():
            up = float(np.clip(np.nanpercentile(h, 88), -.25, 1.1)) - sink * CM
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, c + n * (up + lift * CM)
    q = p.xf(m)
    if bones is None:
        q = o.weights(q, at=c[None] + np.random.default_rng(1).normal(0, .15, (12, 3)), rigid=True)
    else:
        q = q.skin(BONES[bones] if isinstance(bones, str) else bones)
    o.layer(q, label, None, False, grow=grow)
    return q, m


def middle(P):
    """index of the point of a closed strap at the front middle"""
    return int(np.argmin(np.abs(P[:, 1]) + (P[:, 0] < P[:, 0].mean()) * 99))


def along(P, N, d):
    """place on a closed belt, d cm from its front middle (+ to the man's left) -> (point, normal)"""
    i = middle(P)
    P, N = np.roll(P, -i, 0), np.roll(N, -i, 0)
    if P[3, 1] < P[0, 1]:
        P, N = np.roll(P[::-1], 1, 0), np.roll(N[::-1], 1, 0)
    Q, M = np.concatenate([P, P[:1]]), np.concatenate([N, N[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]) / CM
    d = d % s[-1]
    return np.array([np.interp(d, s, Q[:, k]) for k in range(3)]), np.array([np.interp(d, s, M[:, k]) for k in range(3)])


def strap_turn(P, N, i):
    """how far (degrees) a strap leans at point i, for things that lie on it"""
    n = N[i] * (1, 1, .1)
    n /= np.linalg.norm(n)
    y = np.cross((0, 0, 1), n)
    y /= np.linalg.norm(y)
    t = P[(i + 2) % len(P)] - P[i - 2]
    a = math.degrees(math.atan2(t @ np.cross(n, y), t @ y))
    return (a + 90) % 180 - 90


def shoulder(o, s, y=1.02, x=.05):
    """a point on top of the shoulder s (1 left)"""
    return o.core.near([[x, y * s, 11.0]])[0][0]


def over(o, s, front, back, zf, zb, w=4.0, m="leather #1a1613", y=1.02, cross=False, t=.24, label="straps", chest=None, low=None, **kw):
    """a brace from the belt at angle front (height zf) over the shoulder s to angle back (height zb). cross: over to the other side behind; low: ends at this height on the back instead"""
    S, zf, zb = (lambda a, z: o.spot(s * a, z)[0]), Z(zf), Z(zb)
    P = [S(front, zf), S(front * .95, (zf + 9.6) / 2), S(chest or min(front, 40) * .95, 9.75), shoulder(o, s, y, .55), shoulder(o, s, y, -.05), o.spot(180 - s * 24, 10.25)[0]]
    if cross:
        P += [o.spot(180, 9.35)[0], S(-back if back < 180 else back, (zb + 9.3) / 2), S(-back, zb)]
    else:
        P += [o.spot(180 - s * (180 - back) * .9, 9.3)[0], S(back, (zb + 9.0) / 2), S(back, zb)]
    return o.lay(np.array(P), w, m, t, label=label, tight=16, **kw)


class Rig:
    """helper for sets: remembers the wear and the belt"""

    def __init__(s, o, wear=.35, label="gear"):
        s.o, s.w, s.label, s.out = o, wear, label, {}
        s.c = Look("brown", wear)

    def leather(s, c, **k):
        return s.c.leather(c, **k)

    def web(s, c="khaki", kind="canvas", **k):
        return s.c.stuff(c, kind, **k)

    def belt(s, m="black", w=4.5, z="waist", plate=None, tilt=.8, **k):
        m = m if " " in m else s.leather(m) if m in LEATHER and m not in ("green", "olive") else s.web(m)
        p, s.P, s.N = s.o.belt(z, w, m, tilt, **k)
        s.z, s.bw = Z(z), w
        s.out["belt"] = (p, s.P, s.N)
        if plate is not None:
            s.on(plate, 0, 0)
        return s.P, s.N

    def on(s, thing, d, /, dz=0.0, turn=0.0, **k):
        """on the belt, d cm from the front middle (+ left)"""
        c, n = along(s.P, s.N, d)
        k = {**({} if not isinstance(thing, str) else dict(wear=s.w, seed=int(abs(d)))), **k}
        q = hang(s.o, thing, at=(c + (0, 0, dz * CM), n), turn=turn, label=k.pop("label", s.label), sink=k.pop("sink", .1), **k)
        return q

    def put(s, thing, angle, z, /, turn=0.0, **k):
        k = {**({} if not isinstance(thing, str) else dict(wear=s.w, seed=int(abs(angle)))), **k}
        return hang(s.o, thing, angle, z, turn=turn, label=k.pop("label", s.label), **k)

    def sling(s, side, low, z, w=5.0, m="white", plate=None, pw=None, name=None, **k):
        """cross-belt over the shoulder side (1 left) to the hip at angle low, height z; plate on the chest"""
        m = m if " " in m else s.leather(m) if m in LEATHER else s.web(m)
        p, P, N = s.o.sling(side, low, z, w, m, **k)
        s.out[name or "sling%d" % len(s.out)] = (p, P, N)
        if plate is not None:
            s.at(plate, P, N, middle(P))
        return P, N

    def at(s, thing, P, N, i, flat=True, **k):
        """on a strap at point i (or share 0..1), leaning with it"""
        i = int(i * (len(P) - 1)) if isinstance(i, float) else i
        k = {**({} if not isinstance(thing, str) else dict(wear=s.w)), **k}
        return hang(s.o, thing, at=(P[i], N[i]), turn=k.pop("turn", 0) + strap_turn(P, N, i), upright=k.pop("upright", .4), fit=False, label=s.label, **k)

    def dangle(s, thing, P, N, shares, sink=.1, **k):
        """copies hanging straight down from a strap at the given shares"""
        for t in shares:
            i = int(t * (len(P) - 1))
            hang(s.o, make(thing, wear=s.w, seed=i, **k) if isinstance(thing, str) else thing, at=(P[i], N[i]), upright=1, sink=sink, label=s.label)

    def string(s, thing, P, N, n, a=.03, b=.46, **k):
        """n copies along a strap between the shares a and b (0 shoulder, .5 the low end, the front comes first)"""
        p = make(thing, wear=s.w, **k) if isinstance(thing, str) else thing
        return s.o.string(p, P, N, n, a, b, label=s.label)


def buckle_plate(o, spec):
    return spec


@item("belt plate", "belt", "waist belt plate or buckle by kind, see PLATES; w: width of the belt", kind="us")
def belt_plate(c, kind="us", w=4.8, metal=None):
    b = lambda x="brass": c.metal(metal or x)
    if kind == "snake":                                         # S hook between two rosettes, British 1800-1902
        k = [plaque("round", 4.4, b()).move(0, y, 0) for y in (-3.6, 3.6)] + [tube(path([(.5, -3.2, -.2), (.7, -1.5, .9), (.7, 0, 0), (.7, 1.5, -.9), (.5, 3.2, .2)], 16), np.interp(np.linspace(0, 1, 16), [0, .2, .8, 1], [.25, .42, .42, .25]), 7, b())]
        return join(k)
    if kind in ("frame", "roller", "double", "oval", "slide"):
        q = buckle(w, w * .95 + .6, kind, b("iron" if kind != "slide" else "brass")).rot("x", 90)
        return q if kind == "slide" else q + band(np.array([(.16, -w * .55, 0), (.34, 0, 0), (.36, w * .7, 0), (.2, w * 1.5, 0), (.16, w * 2.2, 0)]), w * .92, .24, c.leather(c.color or "brown"), tip="point") + band(np.array([(.5 - .1 * abs(z) / w, w * 1.45, z) for z in np.linspace(-w * .6, w * .6, 7)]), 1.1, .2, c.leather(c.color or "brown"))
    if kind == "web":                                           # US and British web belt clasp
        return join([pad(rect(1.6, w + .6, .3, 2, y, 0), .35, b("oldbronze"), .1) for y in (-1.0, 1.0)] + [tube([(.55, -1.3, z), (.65, 1.3, z)], .22, 6, b("oldbronze")) for z in (-w * .3, w * .3)])
    sp = dict(us="oval letters US", cs="oval letters CS", eagle="rect eagle us", german="rect eagle prussian", austria="rect eagle double", star="rect star", crown="rect crown", ottoman="rect sun", russia="rect eagle double", lion="rect lion", anchor="round anchor", plain="rect", grenade="rect grenade",
              regiment="oval", french="rect grenade", horn="rect horn", mexico="rect eagle us").get(kind, kind)
    q = plaque(sp, w * (1.62 if sp.startswith("oval") else 1.32), b("iron" if kind == "german" and metal is None else "brass"))
    if kind == "german":
        q = pad(rect(w * 1.34, w + .7, .4), .22, b("iron"), .08, .12) + plaque("round eagle prussian", w * .82, b("iron")).move(.3, 0, 0)
    return q


PLATES = ("us", "cs", "eagle", "german", "austria", "star", "crown", "ottoman", "russia", "lion", "anchor", "plain", "grenade", "regiment", "horn", "snake", "web", "frame", "roller", "double", "oval", "slide", "or a plaque() text such as 'rect sun'")
ITEMS["crossbelt plate"] = (lambda c, spec="oval crown", w=6.5, metal="brass": plaque(spec, w, c.metal(metal)), {}, "belt", "plate worn on the chest where the belts cross; spec: see plaque()")


def pack_on(o, thing, z=9.35, strap="white", w=3.6, /, style="two", wear=.35, sink=.7, y=1.0, low=None, chest=False, bones="back", upright=.92, plate=None, **kw):
    """a pack on the back with its straps. style: two (one over each shoulder, under the arms and back), front (straps only down to the belt), sling (one strap across the chest), None. strap: colour of the shoulder straps and of the pack's own straps"""
    L = Look("brown", wear)
    strap = kw.pop("strap", strap)
    if isinstance(thing, str) and strap in LEATHER and "strap" in inspect.signature(ITEMS[find(thing, ITEMS)][0]).parameters:
        kw["strap"] = strap
    m = strap if strap and " " in strap else L.leather(strap) if strap in LEATHER else L.cloth(strap or "khaki")
    p = make(thing, wear=wear, **kw) if isinstance(thing, str) else thing
    lo, hi = p.v.min(0), p.v.max(0)
    zb = max(low or z + lo[2] * .8, 7.9)
    out = {}
    for s in (1, -1) if style in ("two", "front") else ():
        S = lambda a, h: o.spot(s * a, h)[0]
        P = [S(162, z + .2), o.spot(180 - s * 22, 10.35)[0], shoulder(o, s, y, -.15), shoulder(o, s, y, .5), S(33, 10.0)]
        P += [S(42, 9.5), S(62, 9.05), S(92, 8.75), S(125, 8.55), S(155, zb)] if style == "two" else [S(34, 9.2), S(32, 8.15)]
        out["strap%d" % s] = o.lay(np.array(P), w, m, .24, label="straps", tight=14)
    if chest:
        P = o.spot(np.linspace(-38, 38, 13), np.full(13, 9.62))[0]
        out["chest"] = o.lay(P, w * .8, m, .24, label="straps", tight=10)
        if plate:
            hang(o, plate, 0, 9.62, wear=wear, fit=False, lift=.3)
    if style == "sling":
        out["strap"] = o.sling(-1, 100, 8.3, w, m, label="straps")
    out["pack"] = hang(o, p, 180, z, sink=sink, bones=bones, label="pack", upright=upright)
    return out


# ---------------------------------------------------------------- sets
def outfit(name, about, **base):
    def put(fn):
        SETS[name] = (fn, base, about)
        return fn
    return put


def wear(o, name, wear=.35, **kw):
    """puts a complete set on an Outfit (after the clothes, before o.dress). sets() lists them; the options of each are in the guide. Returns a dict of what was laid on (belt and slings as (part, points, normals))"""
    fn, base, _ = SETS[find(name, SETS, "set")]
    r = Rig(o, wear)
    fn(o, r, **{**base, **kw})
    return r.out


def sets(about=False):
    return {n: t for n, (_, _, t) in SETS.items()} if about else list(SETS)


@outfit("line 18th century", "infantry 1690-1790: cartridge box on a wide crossbelt, waist belt with bayonet, haversack, tin canteen; pack on request", color="buff")
def _line18(o, r, color="buff", box="black", plate="oval crown", w=6.5, belt=True, bayonet=True, haversack=True, canteen="canteen tin", pack=None, roll="grey", plate_belt="frame", corners=None, metal="brass", sword=False):
    if haversack:
        r.sling(-1, 82, 7.25, 3.6, r.web("linen", "linen"), name="haversack sling")
        r.put("haversack", 97, 6.95, color="linen", bones="left")
    if canteen:
        r.sling(-1, 112, 7.35, 1.3, r.web("linen", "linen"), name="canteen sling")
        r.put(canteen, 128, 7.25, bones="left", **(dict(scale=1) if False else {}))
    r.sling(1, -88, 7.35, w, color, name="crossbelt")
    if belt:
        r.belt(color, 4.8, plate="belt plate" if False else None)
        r.on(make("belt plate", kind=plate_belt, w=4.4, metal="brass", color=color, wear=r.w), 0)
        if bayonet:
            r.on("bayonet", 24, kind="socket", frog=color if color in LEATHER else "buff", turn=-8)
    r.put("cartridge box", -104, 7.42, color=box, plate=plate, corners=corners, metal=metal, bones="right")
    if pack:
        pack_on(o, "knapsack", strap=color if color in LEATHER else "buff", wear=r.w, body=pack, roll=roll)


@outfit("union infantry", "United States 1861-65: US cartridge box on a shoulder belt with eagle plate, belt, cap pouch, bayonet, haversack, canteen; pack='painted' or roll=True", color="black")
def _union(o, r, color="black", pack=None, roll=None, plate="round eagle us", belt="us", box="oval letters US", canteen="blue", haversack="tarred", sling=True):
    if haversack:
        r.sling(-1, 84, 7.2, 3.6, haversack if haversack in LEATHER else r.web(haversack, "linen"), name="haversack sling")
        r.put("haversack", 98, 6.95, color=haversack, buttons=0, w=27, h=27, shape="round", bones="left")
    if canteen:
        r.sling(-1, 104, 7.3, 1.9, r.web("white", "cotton"), name="canteen sling")
        r.put("canteen union", 112, 7.55, color=canteen, bones="left", lift=2.0)
    if sling:
        r.sling(1, -96, 7.4, 5.6, color, plate=make("crossbelt plate", spec=plate, w=6.4, wear=r.w), name="crossbelt")
    r.belt(color, 4.8)
    r.on("belt plate", 0, kind=belt)
    r.on("cap pouch", -13, color=color)
    r.on("bayonet", 24, kind="socket", frog=color, turn=-6)
    r.put("union box", -112, 7.55, color=color, plate=box, bones="right")
    if pack:
        pack_on(o, "knapsack", strap=color, wear=r.w, body=pack, color="tarred" if pack != "fur" else None, roll="grey")
    if roll:
        blanket_roll(o, roll if isinstance(roll, str) else "#6f7075", wear=r.w)


def blanket_roll(o, color="grey", side=1, r=5.2, wear=.35, ties=True, m=None, low=None, z=7.6, kind="wool"):
    """rolled blanket or coat over one shoulder (1 = left), its ends tied together on the other hip"""
    c = Look(color, wear)
    m = m or wool(c, color, kind)
    low = low or -85 * side
    _, P, N = o.sling(side, low, z, 2, m, wear=False, over=1.12)
    i = int(np.argmin(P[:, 2]))
    P = np.roll(P, -i, 0)
    P = P[::2]
    Q, N, T, S = o.lineup(P, r * .82, True, 26, .16)
    n, k = len(Q), 26
    a = np.arange(k) * 2 * PI / k
    s = np.arange(n) * .16
    d = np.minimum(np.arange(n), n - np.arange(n)) * .16 / CM   # cm from the join
    q = .52 + .48 * np.clip(d / 9, 0, 1) ** .6
    lip = np.where((a > .4) & (a < 2.0), .06 * (2.0 - a) / 1.6, 0)
    rr = np.random.default_rng(3)
    wv = noise(np.stack(np.broadcast_arrays(np.cos(a)[None] * .4, s[:, None], np.sin(a)[None] * .4), -1).reshape(-1, 3), .55, 5).reshape(n, k) * .055
    tie = np.ones(n)
    at = [int(n * f) for f in (.0, .22, .42, .60, .80)] if ties else [0]
    for j in at:
        e = np.minimum(np.abs(np.arange(n) - j), n - np.abs(np.arange(n) - j)) * .16 / CM
        tie -= .20 * np.exp(-(e / 1.6) ** 2)
    R = r * CM * (q * tie)[:, None] * (1 + wv + lip[None])
    up = np.clip(N[:, 2:3], 0, 1)                               # its weight presses it flat on the shoulder
    Q = Q - N * up * r * .34 * CM
    fl, wi_ = .88 * (1 - .32 * up), 1 + .10 * up
    V = Q[:, None] + S[:, None] * (R * np.cos(a) * wi_)[..., None] + N[:, None] * (R * np.sin(a) * fl)[..., None]
    g = grid(V, wrap=True, mat=m, wrap_rows=True)
    g = g if volume(g) > 0 else g.flip()
    q = [g]
    for j in at:
        c0 = Q[j]
        E = c0 + S[j] * (R[j] * 1.03 * wi_[j] * np.cos(a))[:, None] + N[j] * (R[j] * (fl[j] + .02) * np.sin(a))[:, None]
        q.append(tube(np.concatenate([E]), .32 * CM if j else .45 * CM, 6, "leather #1a1613" if j else m, closed=True, up=T[j]))
    g = o.weights(join(q), smooth=6)
    o.layer(g, "blanket", None, False, grow=True)
    return g


def cartridges(o, P, N, a=.03, b=.47, pitch=1.35, L=7.6, r=.58, loop=2.6, m="leather #6b3a1f", shift=0.0, case="brass wear=.4 dirt=.35", bullet="copper wear=.3 dirt=.3", up=True, label="cartridges", clip=0, thick=.16, lift=0.0):
    """rounds in sewn loops along a strap laid before (its points and normals), between the shares a and b. pitch: distance (cm); loop: width of the loops; clip=5: rounds in clips of five with gaps"""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) / CM
    s = np.arange(a * d[-1], b * d[-1], pitch)
    f = lambda A, x: np.stack([np.interp(x, d, A[:, k]) for k in range(3)], 1)
    one = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    C, n = f(P, s), one(f(N, s))
    t = one(f(P, s + .4) - f(P, s - .4))
    n = one(n - t * (n * t).sum(1, keepdims=True))
    u = np.cross(n, t)
    flip = np.where(u[:, 2:] * (1 if up else -1) < 0, -1.0, 1.0)
    u = u * (flip if abs(u[:, 2]).mean() > .15 else 1)
    q = []
    rd = units(round_(L, r, case, bullet))
    for i in range(len(s)):
        if clip and i % (clip + 1) == clip:
            continue
        m4 = np.eye(4)
        x = np.cross(u[i], n[i]) * -1
        m4[:3, :3] = np.stack([n[i], np.cross(u[i], n[i]), u[i]], 1)
        m4[:3, 3] = C[i] + n[i] * (r + lift) * CM + u[i] * shift * CM
        q.append(rd.xf(m4))
    if loop:                                                    # the band that runs over the rounds and is sewn down between them
        k = 6
        ss = np.linspace(s[0] - pitch / 2, s[-1] + pitch / 2, (len(s)) * k + 1)
        ph = ((ss - s[0]) / pitch + .5) % 1.0
        h = (2 * r + .06) * np.clip(np.sin(PI * ph), 0, 1) ** .45 + lift
        if clip:
            idx = np.clip(np.round((ss - s[0]) / pitch).astype(int), 0, len(s) - 1)
            h = np.where(idx % (clip + 1) == clip, .05, h)
        C2, n2 = f(P, ss), one(f(N, ss))
        t2 = one(f(P, ss + .4) - f(P, ss - .4))
        n2 = one(n2 - t2 * (n2 * t2).sum(1, keepdims=True))
        u2 = np.cross(n2, t2)
        u2 = u2 * (np.where(u2[:, 2:] * (1 if up else -1) < 0, -1.0, 1.0) if abs(u2[:, 2]).mean() > .15 else 1)
        V = np.stack([C2 + n2 * (h * CM)[:, None] + u2 * ((shift + y) * CM) for y in (-loop / 2, 0, loop / 2)], 1)
        w = sheet(V, thick * CM, m, n2.mean(0))
        q.append(w)
    g = o.weights(join(q), smooth=0)
    o.layer(g, label, None, False, grow=False)
    return g


@outfit("apostles", "musketeer 1590-1700: twelve wooden powder bottles on a bandolier, bullet bag, priming flask, match cord", color="natural")
def _apostles(o, r, color="natural", bottle="#2c2a28", n=12, side=1, match=True, flask="musketeer", w=4.4, belt="brown", bag=True):
    P, N = r.sling(side, -94 * side, 7.6, w, color, name="bandolier")
    k = math.ceil(n * .58)
    r.dangle("apostle", P, N, list(np.linspace(.10, .43, k)) + list(np.linspace(.60, .90, n - k)), color=bottle)
    if bag:
        r.put("bullet bag", -100 * side, 7.55, color=color, bones="right" if side > 0 else "left")
    if belt:
        r.belt(belt, 4.0)
        r.on("belt plate", 0, kind="frame", w=3.8, color=belt)
    if flask:
        r.put("powder flask", -62 * side, 7.35, kind=flask, bones="right" if side > 0 else "left")
    if match and belt:
        r.on("coil", 15 * side, -1, d=13, turns=5)


def _nap(o, r, color="white", w=6.2, plate="oval crown", box="oval crown", pack="fur", pcolor=None, roll="grey", tin=None, coat=None, canteen="canteen wood", haversack=True, sabre=True, chest=True, bayonet=True, corners=None, strap=None, ccolor=None, pw=6.2, metal="brass", cap=None, over_coat=None, box_color="black"):
    """crossed belts, box, bayonet, pack, haversack and canteen of the Napoleonic wars"""
    if haversack:
        r.sling(-1, 86, 7.3, 4.0, r.web("white", "linen"), name="haversack sling")
        r.put("haversack", 104, 7.0, color="white", w=27, h=25, bones="left")
    if canteen:
        r.sling(-1, 112, 7.45, 2.0, "brown", name="canteen sling")
        r.put(canteen, 122, 7.62, bones="left", lift=2.0, **({"color": ccolor} if ccolor else {}))
    r.sling(1, -92, 7.4, w, color, name="pouch belt")
    if sabre:
        r.sling(-1, 80, 7.5, w, color, plate=make("crossbelt plate", spec=plate, w=pw, metal=metal, wear=r.w) if plate else None, name="sabre belt")
        if bayonet:
            r.put("bayonet", 74, 7.75, kind="socket", frog=color, turn=-10, bones="left")
    r.put("cartridge box", -108, 7.5, color=box_color, plate=box, corners=corners, cap=cap, metal=metal, bones="right")
    if pack:
        pack_on(o, "knapsack", 9.35, strap or color, 3.6, "two", r.w, chest=chest, body=pack, color=pcolor, roll=roll, tin=tin, coat=coat)
    if over_coat:
        blanket_roll(o, over_coat, wear=r.w)


for _n, _t, _k in (
        ("napoleonic british", "1800-1815: buff crossbelts with oval plate, black painted pack with grey blanket and mess tin, wooden canteen, linen haversack", dict(color="buff", w=5.6, plate="oval crown", box=None, pack="painted", pcolor="black", tin="black", strap="buff")),
        ("napoleonic french", "1800-1815: white crossbelts, giberne with eagle and rolled cap, calfskin pack with the coat rolled on top", dict(plate=None, box="eagle french", pack="fur", pcolor="#7a5236", roll="#b7ab92", canteen="gourd", haversack=False, cap="blue", chest=False)),
        ("napoleonic prussian", "1806-1815: white crossbelts, box with round plate, calfskin pack, coat rolled over the shoulder, haversack", dict(plate=None, box="round eagle prussian", pack="fur", pcolor="#5a3c26", roll=None, over_coat="#77756f", canteen="canteen tin")),
        ("napoleonic austrian", "1800-1815: white crossbelts, oval brass plate on the box, calfskin pack, coat on top", dict(plate=None, box="oval eagle double", pack="fur", pcolor="#8a6a48", roll="#b9ae9a", canteen="canteen wood", ccolor="#7a6a50")),
        ("napoleonic russian", "1805-1815: broad white belts, box with star plate and corner grenades, black leather pack with chest strap, coat over the shoulder", dict(w=6.8, plate=None, box="star eagle double", corners="grenade", pack="leather", pcolor="black", roll=None, over_coat="#8a8272", canteen="canteen tin", haversack=False)),
        ("line 1840", "infantry of 1820-1860 (Mexico, Brazil, France, Britain): white crossbelts, plain box, black pack with blanket", dict(plate="oval star", box="round star", pack="leather", pcolor="black", roll="grey"))):
    SETS[_n] = (_nap, _k, _t)


@outfit("rifleman 95th", "Baker rifle 1800-1815: black belts, pouch, powder horn on a green cord, ball bag, sword bayonet, snake clasp", color="black")
def _rifle95(o, r, color="black", pack=True, canteen=True, horn="green"):
    r.sling(1, -96, 7.4, 5.4, color, name="pouch belt")
    if canteen:
        r.sling(-1, 108, 7.4, 2.0, "brown", name="canteen sling")
        r.put("canteen wood", 122, 7.6, bones="left", lift=1.5)
    r.belt(color, 5.0)
    r.on("belt plate", 0, kind="snake")
    r.on("bullet bag", -10, -1, color=color)
    r.on("bayonet", 25, kind="sword", hilt="brass", L=58, frog=color, turn=-10, bones="left")
    r.put("cartridge box", -112, 7.5, color=color, plate="horn", w=20, h=13, bones="right")
    P = o.sling(1, -80, 7.7, .9, text("wool", horn, CLOTH), label="cords")
    r.put("powder horn", -66, 7.35, L=25, bones="right", turn=10, color="#a88a58")
    if pack:
        pack_on(o, "knapsack", 9.35, color, 3.6, "two", r.w, chest=True, body="painted", color="black", roll="grey", tin="black")


@outfit("hussar", "light cavalry 1740-1870: pouch belt, broad carbine sling with steel clip, waist belt with sabretache on slings; face, emblem, lace of the sabretache", color="white")
def _hussar(o, r, color="white", face="red", emblem="crown", lace="gold", pouch="silver", carbine=True, sabretache=True, w=5.0, plate=None, belt=True, pad_=True, metal="brass", waist=8.2):
    P, N = r.sling(1, 178 if False else -120, 8.0, w, color, name="pouch belt", plate=plate)
    if carbine:
        P, N = r.sling(1, -84, 7.55, 7.0, color, name="carbine belt", lift=.45)
        i = int(np.argmin(P[:, 2]))
        r.put(join([band(np.array([(.2, 0, 1), (.4, 0, -3)]), 3, .3, r.c.metal("steel")), hook(8.5, r.c.metal("steel"), .32).move(.3, 0, -2.6)]).scale(CM), -84, 7.5, bones="right")
    r.put("cavalry pouch", -146, 8.25, lid=pouch, metal=metal, bones="low", turn=0)
    if belt:
        r.belt(color, 3.6, waist)
        r.on("belt plate", 0, kind="snake", w=3.4, metal=metal)
        if sabretache:
            r.on("sabretache", 24, 0, face=face, emblem_=emblem, lace=lace, sling=color, metal=metal, bones=dict(Pelvis=.45, LLeg=.55))


@outfit("cavalry", "dragoons, cuirassiers, lancers 1700-1870: pouch belt, carbine belt with clip, sword belt", color="buff")
def _cavalry(o, r, color="buff", pouch="black", plate="crown", carbine=True, belt_plate="crown", metal="brass"):
    r.sling(1, -118, 7.9, 5.0, color, name="pouch belt")
    if carbine:
        r.sling(1, -84, 7.5, 7.0, color, name="carbine belt", lift=.45)
        r.put(join([band(np.array([(.2, 0, 1), (.4, 0, -3)]), 3, .3, r.c.metal("steel")), hook(8.5, r.c.metal("steel"), .32).move(.3, 0, -2.6)]).scale(CM), -84, 7.45, bones="right")
    r.put("cavalry pouch", -144, 8.1, lid=None if pouch == "black" else pouch, plate=plate, metal=metal, bones="low")
    r.belt(color, 5.0)
    r.on("belt plate", 0, kind=belt_plate, metal=metal)


@outfit("union cavalry", "United States 1861-1890: sabre belt with eagle plate, carbine sling, cartridge box, cap pouch, flap holster", color="black")
def _ucav(o, r, color="black", sling=True, holster=True, canteen=False):
    if sling:
        P, N = r.sling(1, -80, 7.4, 6.4, color, name="carbine sling")
        r.at(make("belt plate", kind="frame", w=6.0, metal="brass", color=color).rot("x", 90), P, N, .93, flat=False)
        r.put(hook(10, r.c.metal("steel"), .34).scale(CM), -80, 7.4, bones="right")
    if canteen:
        r.sling(-1, 110, 7.4, 1.9, "russet", name="canteen sling")
        r.put("canteen union", 118, 7.6, bones="left", lift=1.5)
    r.belt(color, 5.0)
    r.on("belt plate", 0, kind="eagle")
    r.on("cap pouch", -11, color=color)
    r.on("union box", -46, 3.0, color=color, w=17, h=11, plate=None)
    if holster:
        p = make("holster cavalry", wear=r.w, color=color).mirror("y")
        r.on(p, -25, 0, bones="right")


@outfit("zulu war 1879", "British valise pattern 1871: white buff belt and braces, two pouches, black ball bag, wooden bottle, haversack, valise and rolled coat", color="white")
def _1879(o, r, color="white", valise=True, coat="#3e4048", bayonet=True, bottle=True, haversack=True, pouches=2):
    if haversack:
        r.sling(-1, 88, 7.35, 4.0, r.web("white", "linen"), name="haversack sling")
        r.put("haversack", 102, 7.05, color="white", w=27, h=25, buttons=2, bones="left")
    if bottle:
        r.sling(1, -104, 7.45, 2.0, "brown", name="bottle sling")
        r.put("canteen wood", -112, 7.6, color="#6d5136", d=17, t=8, mark=None, bones="right", lift=.8)
    r.belt(color, 4.8)
    if valise:
        for s in (1, -1):
            r.out["brace%d" % s] = over(o, s, 30, 150, 8.1, 8.1, 3.8, r.leather(color), cross=True)
    r.on("belt plate", 0, kind="round crown" if False else "round lion", w=4.4)
    for s in (1, -1)[:pouches]:
        r.on("valise pouch", 13.5 * s, color=color)
    r.on("expense pouch", -30, 0, bones="right")
    if bayonet:
        r.on("bayonet", 25, kind="socket", L=54, frog=color, turn=-8, bones="left")
    if valise:
        k = Kit(r.c, rough(rbox(32, 21, 11, 2.2, r.leather("black", rough=.45), 3), .2, 8))
        k.flap(31.5, 17, 0, "square", 2.0, .28, r.leather("black", rough=.45), sew=.7, cols=17)
        for y in (-9, 9):
            k.strap([(y, -.5), (y, -20)], 2.4, .24, r.leather(color), tip="point")
            k.on(buckle(2.5, None, "frame", r.c.metal("brass")), y, -14)
        r.put(units(k.part.move(0, 0, 0)), 180, 8.0, bones="low", sink=.4)
        if coat:
            r.put(roll(38, 6.2, wool(r.c, coat), (-.5, .5), r.leather(color), 2.2, 3).scale(CM), 180, 9.55, bones="back")


@outfit("boer", "South Africa 1880-1902: leather bandolier with pockets, second one or belt, water bottle; n=pockets", color="russet")
def _boer(o, r, color="russet", n=8, second=True, belt=True, bottle=True, w=8.0, cloth=False):
    pk = "bandolier pocket" if not cloth else "cloth pocket"
    if bottle:
        r.sling(-1, 100, 7.4, 2.2, "brown", name="bottle sling")
        r.put("canteen british", 110, 7.5, color="khaki", carrier="brown", bones="left")
    P, N = r.sling(1, -92, 7.7, w, color, name="bandolier")
    r.string(pk, P, N, n, .06, .45, color=color)
    r.string(pk, P, N, max(3, n - 3), .57, .92, color=color)
    if second:
        r.belt(color, 7.0, tilt=1.5)
        for i in range(-3, 4):
            if i:
                r.on(pk, i * 8.6 - np.sign(i) * 2, color=color)
        r.on("belt plate", 0, kind="frame", w=4.4, color=color)
    elif belt:
        r.belt(color, 5)
        r.on("belt plate", 0, kind="frame", color=color)


@outfit("crossed cartridge belts", "Mexico, Pashtun, Kuva-yi Milliye, Arbegnoch, Balkan and Boer irregulars 1890-1945: two bandoliers with bare rounds, cartridge belt; one=True: a single bandolier", color="russet")
def _crossed(o, r, color="russet", one=False, belt=True, clip=0, w=7.0, back=True, pitch=1.5, L=7.6, belt_w=6.5, plate="frame", loop=2.8, double=False):
    m = r.leather(color) if color in LEATHER else r.web(color)
    for s in ((1,) if one else (1, -1)):
        P, N = r.sling(s, -88 * s, 7.75, w, m, name="bandolier%d" % s, lift=.15 if s > 0 else .55)
        cartridges(o, P, N, .05, .46, pitch, L, loop=loop, m=m, clip=clip)
        if back:
            cartridges(o, P, N, .60, .90, pitch * 1.6, L, loop=loop, m=m, clip=clip)
        r.at(make("belt plate", kind="frame", w=4.0, color=color if color in LEATHER else "brown", metal="iron"), P, N, .945)
    if belt:
        P, N = r.belt(m, belt_w, tilt=1.2)
        i = middle(P)
        cartridges(o, np.roll(P, -i - 7, 0), np.roll(N, -i - 7, 0), .02, .93, pitch * 1.05, L, loop=loop, m=m, clip=clip)
        r.on("belt plate", 0, kind=plate, w=5, color=color if color in LEATHER else "brown")


@outfit("cossack", "Caucasus and Cossacks 1800-1945: gazyrs on the breast, narrow belt with silver mounts, powder flask; tube: colour of the cartridge tubes", color="black")
def _cossack(o, r, color="black", tube="ivory", n=9, cloth="black", z=9.45, flask=True, belt=True, metal="silver", tongues=True):
    for s in (1, -1):
        r.put("gazyrs", 27 * s, z, n=n, tube=tube, cloth_=cloth, cap=metal, bones="chest", curl=17, upright=.3, sink=.15)
    if belt:
        r.belt(color, 3.0, lift=.2)
        r.on("belt plate", 0, kind="rect", w=3.4, metal=metal)
        for d in ((-26, -20, -14, 14, 20, 26) if tongues else ()):      # hanging silver tongues
            r.on(join([pad(rect(2.2, 3.0, .3), .3, r.c.metal(metal), .08, .15), band(np.array([(.2, 0, -1.4), (.35, 0, -8)]), 1.5, .2, r.leather(color)), pad(oval(1.9, 3.2, 14, 0, -9), .3, r.c.metal(metal), .08, .12, .2)]).scale(CM), d)
        if flask:
            r.on("powder flask", -33, -3, kind="curved", metal=metal, bones="right")


@outfit("british 1908", "web equipment 1908-1939: ten ammunition pockets, braces, haversack, water bottle, bayonet and tool; pack=True for marching order, high=True: haversack on the back", color="khaki")
def _p08(o, r, color="khaki", pack=False, high=False, haversack=True, bottle=True, bayonet=True, tool=True, pouches=True, gas=False):
    m = r.web(color)
    r.belt(m, 7.0, plate="belt plate" if False else None, tilt=1.0)
    for s in (1, -1):
        r.out["brace%d" % s] = over(o, s, 30, 153, 8.2, 8.2, 5.0, m, cross=True, y=1.0)
    r.on("belt plate", 0, kind="web", w=6.4, metal="brass")
    if pouches:
        for s in (1, -1):
            for j in range(3):
                r.on("web pocket", s * (8.2 + 7.6 * j), 0, w=7.2, h=8.4, d=3.6, z=3.9, tab_=True, metal="brass", color=color)
            for j in range(2):
                r.on("web pocket", s * (10.5 + 7.6 * j), 8.6, w=7.2, h=8.4, d=3.4, z=3.9, tab_=True, metal="brass", color=color)
    if bayonet:
        r.on("bayonet", 32, -1, kind="sword", hilt="wood", frog=color, tip="steel", turn=-6, bones="left")
        if tool:
            r.on("tool helve", 36.5, -5, turn=-6, bones="left")
    if tool:
        r.on("tool cover", 47, -2.5, color=color, bones="low")
    if haversack and not high:
        r.on("web pack", 27, -15, w=26, h=26, d=6, straps=2, drop=.55, side=False, color=color, bones="left")
    if bottle:
        r.on("canteen british", -31, -3.5, color=color, bones="right")
    if gas:
        r.put("gas mask bag", 0, 9.5, color=color, w=27, h=24, d=8, bones="chest", metal="brass", pocket=False)
    if pack or high:
        pack_on(o, "web pack", 9.35, color, 4.6, "front", r.w, color=color, **(dict(w=27, h=26, d=7, mug=True) if high and not pack else dict(w=33, h=36, d=11)))


@outfit("british 1937", "web equipment 1937-1958: two basic pouches, crossed braces, small pack with ground sheet, bottle, bayonet, tool, gas mask bag; color='green' and p44=True for the jungle", color="khaki")
def _p37(o, r, color="khaki", pack=True, sheet="#6a6448", bottle=True, bayonet=True, tool=True, pouches=True, gas=False, holster=False, metal="brass", mug=True, officer=False):
    m = r.web(color)
    r.belt(m, 5.7, tilt=1.0)
    for s in (1, -1):
        r.out["brace%d" % s] = over(o, s, 28, 153, 8.2, 8.2, 4.8, m, cross=True, y=1.0)
    r.on("belt plate", 0, kind="web", w=5.4, metal=metal)
    if pouches:
        for s in (1, -1):
            r.on("bren pouch", s * 13.0, 2.5, color=color, metal=metal, bones=dict(Pelvis=.35, Spine1=.65))
    if officer or holster:
        r.on("holster web", 14 if officer else -26, color=color)
        if officer:
            r.on("binocular case", -14, 3, color=color, w=14, h=15)
    if bayonet:
        r.on("bayonet", 28, -1, kind="sword", hilt="wood", frog=color, tip="steel", turn=-6, bones="left")
    if tool:
        r.on("tool cover", 47, -2.5, color=color, bones="low")
    if bottle:
        r.on("canteen british", -30, -3.5, color=color, bones="right")
    if gas:
        r.put("gas mask bag", 0, 9.5, color=color, w=26, h=23, d=8.5, bones="chest", metal="brass", pocket=False)
    if pack:
        pack_on(o, "web pack", 9.4, color, 4.8, "front", r.w, color=color, w=28, h=26, d=10.5, drop=.6, sheet_=sheet, mug=mug)


@outfit("german 1914", "1909-1918: leather belt with plate, pouches, bread bag and bottle, spade with bayonet, fur pack with coat and mess kit; storm=True: assault order with grenades, no pack", color="brown")
def _g14(o, r, color="brown", pack=True, storm=False, gas=None, coat="grey", spade=True, bottle=True, bag=True, grenades=0, pouches=True, plate="german"):
    r.belt(color, 4.6)
    r.on("belt plate", 0, kind=plate)
    if pouches:
        for s in (1, -1):
            r.on("k98 pouches", 13.0 * s, color=color, metal="brass")
    if bag:
        r.on("bread bag", -37, -1, color="feldgrau" if color == "black" else "khaki", strap=color, bones="right")
    if bottle:
        r.on("canteen german", -28, -5, cup="black", strap=color, bones="right")
    if spade:
        r.on("spade", 33, -2, carrier=color, bones="left")
    r.on("bayonet", 26 if spade else 28, -2, kind="sword", L=40, hilt="wood", frog=color, sheath="blued", tip=None, knot="red", bones="left")
    if gas or storm:
        r.sling(1, -36, 8.35, 2.0, r.web("feldgrau"), name="gas mask sling")
        r.put("gas mask tin", -24, 8.95, kind="ww1", bones=dict(Spine1=.8, Pelvis=.2))
    if storm:
        for s in (1, -1):                                       # sandbags full of grenades
            r.sling(-s, 60 * s, 8.4, 2.2, r.web("natural", "linen"), name="bag sling%d" % s)
            r.put("grenade bag", 66 * s, 8.45, n=4, kind="m24", color="natural", h=20, bones=dict(Spine1=.5, Pelvis=.5))
    for i in range(grenades):
        r.on("grenade", 20 + 4 * i, 5, kind="m24", turn=8)
    if pack and not storm:
        pack_on(o, "knapsack", 9.3, color, 3.4, "front", r.w, body="fur", color="#6a4630", roll=None, coat=coat, straps=2, tin="black", w=31, h=31)


@outfit("german 1940", "1935-1945: black leather, Y-braces, bread bag, bottle, gas mask tin, spade and bayonet, assault pack; kind: rifle, smg (MP 40), stg, mg (machine gunner), officer", color="black")
def _g40(o, r, color="black", kind="rifle", y=True, gas=True, pack=True, spade=True, bag=True, bottle=True, grenades=1, coat=None, plate="german", binoculars=None):
    r.belt(color, 4.6)
    m = r.leather(color)
    if gas:
        r.sling(1, -150, 8.2, 2.0, r.web("feldgrau"), name="gas mask sling")
    if y:
        for s in (1, -1):
            P = [o.spot(s * 26, 8.35)[0], o.spot(s * 27, 9.1)[0], o.spot(s * 34, 9.8)[0], shoulder(o, s, 1.02, .5), shoulder(o, s, 1.0, -.1), o.spot(180 - s * 22, 10.25)[0], o.spot(180 - s * 3, 9.55)[0]]
            r.out["brace%d" % s] = o.lay(np.array(P), 3.4, m, .24, label="straps", tight=16)
        o.lay(np.array([o.spot(180, 9.6)[0], o.spot(180, 9.0)[0], o.spot(180, 8.1)[0]]), 2.8, m, .24, label="straps", tight=8)
        r.put(ring_(4.2, r.c.metal("iron"), .24).scale(CM), 180, 9.55, bones="back", fit=False, lift=.3)
    r.on("belt plate", 0, kind=plate)
    L, R = dict(rifle=("k98 pouches", "k98 pouches"), smg=("mp40 pouches", "mp40 pouches"), stg=("stg pouches", "stg pouches"), mg=("holster p38", "mg pouch"), officer=("holster p08", "map case"))[kind]
    r.on(L, 13.0, bones=None if kind != "smg" else "hip")
    q = make(R, wear=r.w)
    r.on(q.mirror("y") if kind in ("smg", "stg") else q, -13.0 if kind != "officer" else -24, 0 if kind != "officer" else -2, bones=None if kind != "smg" else "hip")
    if bag:
        r.on("bread bag", -37, -1, color="feldgrau", bones="right")
    if bottle:
        r.on("canteen german", -27.5, -5, bones="right")
    if spade:
        r.on("spade", 33, -2, bones="left")
        r.on("bayonet", 25.5, -2, kind="k98", hilt="wood", tip=None, bones="left")
    if gas:
        r.put("gas mask tin", 157, 8.35, turn=62, bones="low", sink=.6)
    if kind == "mg":
        r.sling(-1, 140, 8.6, 2.0, r.web("feldgrau"), name="barrel sling")
        r.put("spare barrel", 172, 10.4, turn=24, bones="back")
    for i in range(grenades):
        r.on("grenade", (7.0 if kind != "mg" else 24) + 4.6 * i if kind in ("rifle", "stg", "smg") and False else 21.5 + 4.4 * i, 5.5, kind="m24", turn=6)
    if pack and kind not in ("mg", "officer"):
        r.put("assault pack", 180, 9.45, coat=coat, bones="back", sink=.5)
    if binoculars or (binoculars is None and kind in ("officer",)):
        r.put("binoculars", 0, 9.35, bones="chest", upright=.6)
        neck(o, 9.35, "black", 1.3, r.w)


def neck(o, z=9.3, color="black", w=1.2, wear=.35, spread=16, m=None):
    """strap round the neck to things that hang on the chest (binoculars, whistle, horn, medal) at height z"""
    c = Look(color, wear)
    m = m or (c.leather(color) if color in LEATHER else c.stuff(color, "canvas"))
    P = [o.spot(spread * .5, z + .25)[0], o.spot(spread * 1.5, z + .8)[0], o.core.near([[.55, .74, 10.75]])[0][0], o.core.near([[-.1, .80, 11.0]])[0][0], o.core.near([[-.55, .40, 10.95]])[0][0], o.core.near([[-.62, 0, 10.92]])[0][0]]
    P = P + [p * (1, -1, 1) for p in P[-2::-1]]
    return o.lay(np.array(P), w, m, .18, label="straps", tight=10, lift=.1)


@outfit("french 1915", "1914-1940: black leather belt and braces, three pouches, two-spout bidon, musettes, pack with blanket, bayonet; color='brown' for 1935 gear", color="black")
def _f15(o, r, color="black", pack=True, blanket="#6d5a45", musettes=2, bidon=True, bayonet=True, gas=False, tin=True):
    m = r.leather(color)
    for i in range(musettes):
        s = 1 if i else -1
        r.sling(s, -96 * s, 7.3, 3.6, r.web("khaki"), name="musette sling%d" % i)
        r.put("musette", -104 * s, 7.0, bones="right" if s > 0 else "left", w=27, h=25)
    if bidon:
        r.sling(1, -118, 7.5, 2.0, color if color in LEATHER else "brown", name="bidon sling")
        r.put("bidon", -122, 7.6, bones="right", lift=2.5)
    r.belt(color, 5.0)
    for s in (1, -1):
        r.out["brace%d" % s] = over(o, s, 30, 168, 8.2, 8.2, 3.2, m, y=1.0)
    r.on("belt plate", 0, kind="frame", w=5.0, color=color, metal="brass")
    for d in (12.5, -12.5, 47):
        r.on("lebel pouch", d, color=color)
    if bayonet:
        r.on("bayonet", 26, -1, kind="spike", L=52, hilt="steel", sheath="blued", tip=None, frog=color, bones="left")
    if gas:
        r.put("gas mask tin", 30, 8.8, kind="french", bones="low")
    if pack:
        pack_on(o, "knapsack", 9.35, color, 3.4, "front", r.w, body="canvas", color="#3b3a36", roll=None, coat=blanket, straps=1, strap_mat=None) if False else pack_on(o, "knapsack", 9.35, color, 3.4, "front", r.w, body="painted", color="#2b2a27", roll=None, coat=blanket, straps=1, tin="tin" if tin else None, w=31, h=31)


@outfit("austrian 1914", "1895-1918: brown leather belt with eagle plate, double pouches, bread bag, bottle, spade, bayonet, pack with coat", color="brown")
def _a14(o, r, color="brown", pack=True, coat="#8393a3", bag=True, spade=True):
    r.belt(color, 4.8)
    r.on("belt plate", 0, kind="austria")
    for s in (1, -1):
        r.on("m95 pouches", 12.5 * s, color=color)
    if bag:
        r.on("bread bag", -36, -1, color="sand", strap=color, bones="right")
        r.on("canteen german", -27, -5, color="grey", cup="alu", strap=color, bones="right")
    if spade:
        r.on("spade", 33, -2, carrier=color, bones="left")
    r.on("bayonet", 25.5, -2, kind="k98", hilt="wood", frog=color, tip=None, knot="yellow", bones="left")
    if pack:
        pack_on(o, "knapsack", 9.3, color, 3.4, "front", r.w, body="fur", color="#8a6a48", roll=None, coat=coat, straps=2, w=31, h=30)


@outfit("russian 1914", "1893-1917: belt with eagle plate, one or two pouches, coat rolled over the shoulder, bag, bottle", color="russet")
def _r14(o, r, color="russet", roll="#8a7f6a", bag=True, bottle=True, pouches=2, spade=True, bandolier=False):
    if bag:
        r.sling(-1, 94, 7.35, 3.6, r.web("khaki"), name="bag sling")
        r.put("haversack", 104, 7.05, color="khaki", w=28, h=24, bones="left")
    if bandolier:
        P, N = r.sling(-1, 92, 7.8, 7.5, r.web("khaki", "cotton"), name="bandolier")
        r.string("cloth pocket", P, N, 6, .08, .45, color="khaki")
    if roll:
        blanket_roll(o, roll, 1, 5.4, r.w)
    r.belt(color, 4.6)
    r.on("belt plate", 0, kind="russia", w=4.6)
    for d in (12.5, -12.5)[:pouches]:
        r.on("mosin pouch", d, color=color)
    if bottle:
        r.on("canteen soviet", -30, -1, color="#8a8a80", bones="right")
    if spade:
        r.on("spade", -40, -2, kind="soviet", cover="frame", carrier=color, bones="right")


@outfit("soviet 1941", "1939-1955: belt, double pouches, bottle, spade, gas mask bag, sack pack, rolled coat; kind: rifle, smg (drum), smg43 (curved magazines), scout, ak (1955-75)", color="brown")
def _s41(o, r, color="brown", kind="rifle", roll=None, sidor=True, gas=True, spade=True, bottle=True, grenades=0, buckle="frame", bag="pea"):
    if gas:
        r.sling(-1, 92, 7.45, 3.4, r.web(bag), name="gas bag sling")
        r.put("gas mask bag", 104, 7.15, color=bag, fix="button", w=25, h=24, bones="left")
    if roll:
        blanket_roll(o, roll if isinstance(roll, str) else "#7d7768", 1, 5.4, r.w)
    r.belt(color, 4.4)
    r.on("belt plate", 0, kind=buckle, w=4.4, color=color, metal="brass" if buckle == "star" else "iron")
    if kind == "rifle":
        for d in (12.5, -12.5):
            r.on("mosin pouches", d, color=color)
    elif kind == "smg":
        r.on("ppsh pouch", -16, color=bag, bones="right")
        r.on("grenade bag", 15, 0, n=2, kind="rgd33", color=bag, h=17, bones="left")
    elif kind in ("smg43", "ak"):
        r.on("ppsh stick pouch", -15, color=bag, bones="right", **(dict(w=6.2, h=22, d=4.4) if kind == "ak" else {}))
        if kind == "ak":
            r.on("grenade bag", 13, 0, n=2, kind="rgd33", color=bag, h=15, bones="left")
            r.on("bayonet", 25, -1, kind="knife", hilt="plastic", sheath="blued", frog="brown", tip=None, bones="left")
    if kind == "smg43":
        r.on("holster tt", 24, color=color)
    if kind == "scout":
        r.on("mosin pouches", -12.5, color=color)
        r.on("holster tt", 24, color=color)
    if bottle:
        r.on("canteen soviet", -33, color=bag, bones="right")
    if spade:
        r.on("spade", -41, -1.5, kind="soviet", bones="right", carrier=bag)
    for i in range(grenades):
        r.on("grenade", 8 + 5 * i, -1, kind="f1")
    if sidor:
        pack_on(o, "sidor", 9.35, r.web(bag), 3.4, "two", r.w, color=bag, upright=1)


@outfit("ottoman 1915", "1903-1923: brown leather with crescent buckle, triple pouches, bread bag, bottle, bayonet; roll or pack on request", color="russet")
def _t15(o, r, color="russet", bag=True, bottle=True, pouches=2, roll=None, pack=False, plate="ottoman"):
    if roll:
        blanket_roll(o, roll if isinstance(roll, str) else "#8b7a58", 1, 5.2, r.w)
    r.belt(color, 4.6)
    r.on("belt plate", 0, kind=plate)
    for d in (13, -13)[:pouches]:
        r.on("k98 pouches", d, color=color, metal="brass")
    if bag:
        r.on("bread bag", -37, -1, color="khaki", strap=color, bones="right")
    if bottle:
        r.on("canteen german", -28, -5, color="#6f6246", cup="alu", strap=color, bones="right")
    r.on("bayonet", 27, -2, kind="sword", hilt="wood", frog=color, tip="steel", bones="left")
    if pack:
        pack_on(o, "knapsack", 9.3, color, 3.4, "front", r.w, body="canvas", color="khaki", roll=None, coat="#8b7a58", straps=2, strap=None) if False else pack_on(o, "web pack", 9.35, color, 3.4, "front", r.w, color="khaki", w=30, h=29)


@outfit("japanese type 30", "1897-1945: tan leather belt, two hard front pouches and one behind, bayonet, bottle and bag on slings, pack with rolled coat", color="tan")
def _j30(o, r, color="tan", pack=True, bag=True, bottle=True, coat="#7a6a42", tin=True):
    if bag:
        r.sling(-1, 92, 7.45, 3.2, r.web("khaki"), name="bag sling")
        r.put("haversack", 102, 7.1, color="khaki", w=27, h=22, buttons=2, bones="left")
    if bottle:
        r.sling(1, -98, 7.5, 2.0, r.web("khaki"), name="bottle sling")
        r.put("canteen japanese", -106, 7.65, bones="right")
    r.belt(color, 4.4)
    r.on("belt plate", 0, kind="roller", w=4.4, color=color, metal="iron")
    for d in (11.5, -11.5):
        r.on("arisaka pouch", d, color=color)
    r.on("arisaka pouch", 47, color=color, rear=True, w=17.5, h=9.5, d=6)
    r.on("bayonet", 25, -1, kind="sword", hilt="wood", frog=color, sheath="blued", tip=None, bones="left")
    if pack:
        pack_on(o, "web pack", 9.35, r.web("khaki"), 3.4, "two", r.w, color="#857848", w=29, h=29, d=10, drop=.9, straps=2)
        q = horseshoe(r.c, 29, 29, 4.4, wool(r.c, coat), r.web("khaki"), 10, "iron")
        r.put(units(q.move(0, 0, 14.5)), 180, 9.35, bones="back", upright=.92, sink=.5)
        if tin:
            r.put(units(mess_kit(r.c, 15, 13, 8, "brown").part.move(10.6, 0, 9)), 180, 9.35, bones="back", upright=.92, sink=.4)


@outfit("chinese 1937", "1912-1953: cotton bandoliers over both shoulders or round the waist, stick grenades on the chest, bottle, bag; bandoliers 1 or 2", color="khaki")
def _c37(o, r, color="khaki", bandoliers=2, grenades=2, belt="brown", bottle=True, bag=True, waist=False, roll=None, n=7):
    if bag:
        r.sling(-1, 96, 7.4, 3.2, r.web(color, "cotton"), name="bag sling")
        r.put("haversack", 104, 7.05, color=color, w=26, h=23, buttons=1, bones="left")
    if bottle:
        r.sling(1, -102, 7.5, 2.0, r.web(color, "cotton"), name="bottle sling")
        r.put("canteen japanese", -110, 7.6, color="#5a5a42", bones="right")
    if roll:
        blanket_roll(o, roll if isinstance(roll, str) else "#8b8468", 1, 5.0, r.w, kind="cotton")
    for i in range(bandoliers):
        s = -1 if i else 1
        P, N = r.sling(s, -86 * s, 7.8, 8.6, r.web(color, "cotton"), name="bandolier%d" % i, lift=.15 + .5 * i)
        r.string("cloth pocket", P, N, n, .07, .45, color=color)
    if grenades:
        for s in (1, -1):
            r.put("grenade bag", 21 * s, 9.35, n=grenades, color=color, h=16, bones="chest", upright=.5, sink=.2)
    if belt:
        if waist:
            r.belt(r.web(color, "cotton"), 9.0)
            for i in range(-4, 5):
                if i:
                    r.on("cloth pocket", i * 7.4, color=color)
        else:
            r.belt(belt, 4.4)
            r.on("belt plate", 0, kind="frame", color=belt)


@outfit("type 56 rig", "AK chest rig 1956-1980 (China, Viet Nam and many others): three magazine pockets, four side pockets, crossed straps", color="pea")
def _t56(o, r, color="pea", z=8.95, side=True, bottle=False):
    m = r.web(color)
    if bottle:
        r.sling(1, -104, 7.5, 2.4, m, name="bottle sling")
        r.put("canteen soviet", -110, 7.4, color="#5c5f45", z=0, bones="right")
    P, N = r.belt(m, 9.5, z, tilt=0)
    for s in (1, -1):
        r.out["strap%d" % s] = over(o, s, 26, 150, z + .3, z, 3.0, m, cross=True)
    b = dict(Ribcage=.45, Spine1=.55)
    for i in (-1, 0, 1):
        r.on("ak pouch", 9.8 * i, 5, color=color, bones=b)
    if side:
        for s in (1, -1):
            for j in range(2):
                r.on("ak pouch", s * (18.5 + 7.4 * j), 3.5, small=True, color=color, bones=b)


@outfit("us 1917", "1910-1940: web cartridge belt with ten pockets, long pack with shovel, bottle, first aid pouch, bayonet", color="khaki")
def _u17(o, r, color="khaki", pack=True, bottle=True, bayonet=True, gas=False, suspenders=True, aid=True, pockets=5, shovel=True, long=True):
    m = r.web(color)
    r.belt(m, 6.6)
    if suspenders:
        for s in (1, -1):
            r.out["brace%d" % s] = over(o, s, 30, 158, 8.15, 8.2, 3.6, m, y=1.0)
    r.on("belt plate", 0, kind="web", w=5.4)
    for s in (1, -1):
        for j in range(pockets):
            r.on("web pocket", s * (7.8 + 7.9 * j), 0, color=color)
    if aid:
        r.on("first aid pouch", -24, -3, color=color)
    if bottle:
        r.on("canteen us", -35, -3, color=color, bones="right")
    if bayonet:
        r.on("bayonet", 30, -4, kind="sword", hilt="wood", sheath="olive", frog=color, tip="steel", bones="left")
    if gas:
        r.sling(1, 60, 7.9, 3.4, m, name="gas sling")
        r.put("gas mask bag", 0, 9.4, color=color, w=26, h=24, d=9, bones="chest", metal="brass", pocket=False)
    if pack:
        r.put("haversack us", 180, 9.3, color=color, shovel=shovel, long=long, bones="back", sink=.8, upright=.95)


@outfit("us 1944", "1941-1953: web belt, M1936 suspenders, bottle, first aid pouch, shovel, bag; kind: rifle, carbine, bar, smg, officer, medic, radio, bazooka, para", color="khaki")
def _u44(o, r, color="khaki", kind="rifle", bag=True, bottle=True, shovel=True, aid=True, bayonet=True, suspenders=True, grenades=1, bandolier=False, shovel_kind="us 1943"):
    m = r.web(color)
    if bandolier:
        P, N = r.sling(1, -84, 7.9, 6.5, r.web("od", "cotton"), name="bandolier")
        r.string("cloth pocket", P, N, 6, .10, .45, color="od", h=7.5)
    r.belt(m, 5.7)
    if suspenders:
        for s in (1, -1):
            r.out["brace%d" % s] = over(o, s, 30, 152, 8.15, 8.2, 3.8, m, cross=True, y=1.0)
    r.on("belt plate", 0, kind="web", w=5.2)
    if kind in ("rifle", "para", "bazooka"):
        for s in (1, -1):
            for j in range(4 if kind == "rifle" else 2):
                r.on("web pocket", s * (7.6 + 7.8 * j), 0, color=color, d=2.6)
    elif kind == "bar":
        for s in (1, -1):
            for j in range(3):
                r.on("bar pouch", s * (9.0 + 11.2 * j), 0, color=color, bones="hip")
    elif kind == "smg":
        r.on(units(mags(r.c, 4, 4.6, 21, 2.6, 2.6, m=m, tm=m, fix="snap", metal="oldbronze", drop=.26).part), 16, bones="hip")
    else:
        r.on("carbine pouch", 10, color=color)
        r.on("holster colt", -24, bones="right")
    if kind in ("officer", "radio"):
        r.put("binoculars", 0, 9.35, bones="chest", upright=.6)
        neck(o, 9.35, "brown", 1.3, r.w)
    if kind == "officer":
        r.sling(-1, 100, 7.3, 2.6, m, name="map sling")
        r.put("map case", 102, 7.2, color="od", bones="left")
    if kind == "medic":
        for s in (1, -1):
            r.sling(-s, 92 * s, 7.5, 4.4, m, name="medic sling%d" % s)
            r.put("medic bag", 96 * s, 7.4, color="od", bones="left" if s > 0 else "right")
    if kind == "bazooka":
        r.sling(-1, 98, 7.8, 4.0, m, name="rocket sling")
        r.put("rocket bag", 104, 7.9, bones="left", h=38)
    if aid:
        r.on("first aid pouch", -19 if kind != "bar" else -38, -3, color=color)
    if bottle:
        r.on("canteen us", -31, -3, color=color, bones="right")
    if bayonet and kind in ("rifle", "bar", "para"):
        r.on("bayonet", 30, -4, kind="knife", sheath="od7" if False else None, hilt="plastic", frog=color, tip=None, bones="left")
    if shovel:
        r.on("spade", 39 if kind != "para" else 36, -2, kind=shovel_kind, carrier=color, bones="left")
    for i in range(grenades):
        r.put("grenade", 25 * (1 if i % 2 == 0 else -1), 9.55 - .7 * (i // 2), kind="mk2", bones="chest", upright=.5)
    if kind == "para":
        r.put("reserve chute", 0, 8.75, bones=dict(Spine1=.7, Ribcage=.3), sink=.3)
    if kind == "radio":
        pack_on(o, "radio scr-300", 9.2, m, 4.0, "two", r.w)
    elif bag and kind not in ("medic",):
        pack_on(o, "musette us", 9.35, m, 3.8, "front", r.w, color=color)


@outfit("us 1956", "Viet Nam 1956-1975: M1956 belt and padded suspenders, universal pouches with grenades, two bottles, butt pack, smoke; pack: 'jungle' (rucksack) or 'radio'", color="od7")
def _u56(o, r, color="od7", pouches=2, bottles=2, butt=True, pack=None, grenades=True, bandolier=1, aid=True, ammo_belt_=False):
    m = r.web(color)
    if bandolier:
        P, N = r.sling(1, -84, 7.9, 6.0, r.web(color, "cotton"), name="bandolier")
        r.string("cloth pocket", P, N, 6, .10, .45, color=color, h=9.0, z=4.0)
    r.belt(m, 5.7)
    for s in (1, -1):
        r.out["brace%d" % s] = over(o, s, 28, 155, 8.2, 8.2, 4.6, m, y=1.0)
        hang_pad = o.spot(s * 30, 9.6)
    r.on("belt plate", 0, kind="web", w=5.2)
    for s in (1, -1)[:pouches]:
        r.on("m1956 pouch", 12.5 * s, color=color, grenade=grenades)
    for s in (1, -1)[:bottles]:
        r.on("canteen us", -32 * s, -3, color=color, bones="right" if s > 0 else "left")
    if aid:
        r.put("first aid pouch", 27, 9.75, color=color, w=8, h=9, z=0, bones="chest", upright=.4)
    if butt:
        r.on(units(web_pack(Look(color, r.w), 24, 21, 10, .55, straps=2, side=False).part.move(0, 0, -12)), 47, 1, bones="low")
    if ammo_belt_:
        ammo_belts(o, wear=r.w)
    if pack == "jungle":
        pack_on(o, "jungle pack", 9.2, m, 4.6, "two", r.w, color=color)
    elif pack == "radio":
        pack_on(o, "radio scr-300", 9.3, m, 4.6, "two", r.w, prc=True)


def ammo_belts(o, sides=(1, -1), wear=.35, L=6.6, r=.52, pitch=1.35, z=7.9, tip="copper wear=.3 dirt=.3"):
    """linked machine-gun belts worn crosswise over the shoulders"""
    for k, s in enumerate(sides):
        _, P, N = o.sling(s, -86 * s, z - .2 * k, 5, "iron", wear=False, lift=.3 + .7 * k)
        cartridges(o, P, N, 0.0, 1.0, pitch, L, r, 0, bullet=tip, label="ammo belt")
        for f in (-.22, .06):
            t = np.gradient(P, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            u = np.cross(N, t)
            g = band(P + u * (f * L * CM) + N * r * .2 * CM, .9 * CM, (2 * r - .02) * CM * .92, "park wear=.5", N, closed=True)
            o.layer(o.weights(g, smooth=0), "ammo belt", None, False, grow=False)


@item("jungle pack", "packs", "US nylon rucksack or Viet Minh frog pack: tall sack with outer pockets", color="od7")
def jungle_pack(c, w=33.0, h=42.0, d=15.0, pockets=3, roll_=None):
    m = c.cloth(kind="canvas")
    k = Kit(c, soft(w, h, d, m, 14, 11, "top", r=3.0, step=2.2, form=((0, .82, .8), (.25, 1, 1), (1, 1, 1))))
    k.flap(w * .84, h * .34, 0, "round", 1.6, .24, m, stiff=.35, sew=.7, cols=17, n=10)
    pw = w / pockets - .6
    base = Kit(c, k.part)
    for i in range(pockets):
        q = pouch(c, pw, h * .40, 5.0, .46, "square", m, over=.3, fr=1.0, t=.2, swell=1.2, r=1.4, cols=11, sew=.5, stiff=.5)
        q.strap([(0, -h * .10), (0, -h * .27)], 1.8, .16, m, tip="point")
        q.on(buckle(1.9, 1.7, "loop", c.metal("blued")), 0, -h * .20)
        y = (i - (pockets - 1) / 2) * (pw + .6)
        k.add(q.part.move(float(np.median(base.x(np.array([y - 2, y, y + 2]), -h * .72))) - .8, y, -h * .53))
    for y in (-w * .24, w * .24):
        k.strap([(y, -h * .2), (y, -h * .46)], 2.2, .18, m, tip="point")
    if roll_:
        k.add(roll(w * 1.02, 5.2, wool(c, roll_, "cotton"), (-.5, .5), m, 2.0, 4).move(2.0, 0, 3.6))
    return Kit(c, k.part.move(0, 0, h / 2))


# ================================================================ hunters, matchlock men of Asia, webbing of 1958
@item("hunting bag", "bags", "hunter's shoulder pouch; flap: half, point, square; fringe (cm), beads ('#..,#..'), pelt (colour of a fur flap), knife=True: patch knife in front", color="brown", flap="half")
def hunting_bag(c, w=22.0, h=19.0, d=4.6, flap="half", drop=.66, fringe=0.0, beads=None, pelt=None, knife=False, fill=4.5):
    m = c.leather()
    rng = np.random.default_rng(c.seed + 3)
    k = Kit(c, soft(w, h, d, m, fill, c.seed, "top", r=3.2, form=((0, .92, .8), (.4, 1, 1), (1, .93, 1))))
    l = k.flap(w * .97, h * drop, 0, flap, 1.0, .24, "hide %s dirt=.3" % LEATHER.get(pelt, pelt) if pelt else m, stiff=.35, slope=.3, sew=0 if pelt else .6, cols=19, n=13)
    if pelt:
        k.add(fur(l, 700, 2.0, "hair %s rough=.8" % LEATHER.get(pelt, pelt), seed=c.seed, where=lambda P: (P[:, 0] > 1.0) * 1.0, w=.5))
    else:
        k.on(button("horn", .85), 0, -h * drop + 1.5)
    if beads:
        for j, b in enumerate(beads.split(",")):
            P = seam(l.F, 1.0 + .58 * j, "b")
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            t = np.arange(.6 + .3 * (j % 2), s[-1] - .3, .56)
            k.q.append(join([ball(.27, "plain %s rough=.25" % b, 5).move(*q) for q in np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1) + (.08, 0, 0)]))
    if fringe:
        for y in np.linspace(-w * .43, w * .43, int(w / 1.05)):
            z, n = -h + .8 + 1.6 * abs(2 * y / w) ** 3, rng.normal(0, .3, 3)
            k.q.append(band(np.array([(d * .55, y, z), (d * .62, y + n[0] * .5, z - fringe * .5), (d * .5, y + n[1], z - fringe * (1 + .3 * n[2]))]), .62, .13, m))
    for y in (-1, 1):                                           # ends of the strap
        k.add(sheet(np.array([[(.9 + .02 * z, y * w * .42 + u * 1.7, z) for u in (-1, 0, 1)] for z in (2.4, 1.2, .2, -2.4)]), .22, m))
    if knife:
        k.add(join([stack([(-9.5, .22, .4, 0), (-8.8, .38, .8, 0), (0, .5, 1.2, 0)], c.leather("dark"), 12, 2.6), stack([(-.4, .45, .8, 0), (2, .55, .72, 0), (6.4, .68, .9, 0), (7, .4, .6, 0)], "bone", 12, 2.2)]).rot("x", 8).move(d * .55 + 1.1, w * .33, -2.0))
    return k


@item("bedroll", "packs", "rolled blanket, mat, hide or coat with straps; L length and r radius in cm, kind: wool cotton canvas, or give a material text such as 'straw #b59a5a'; strap", color="grey")
def bedroll(c, L=44.0, r=7.0, kind="wool", strap="brown", n=2):
    return roll(L, r, wool(c, c.color, kind) if " " not in c.color else c.color, tuple(np.linspace(-.55, .55, n)), c.stuff(strap, "canvas") if strap not in LEATHER else c.leather(strap), 1.9, c.seed)


@item("sack", "packs", "tied cloth or hide sack, bundle; w, h, d", color="natural")
def tied_sack(c, w=28.0, h=36.0, d=16.0):
    return sack(w, h, d, c.stuff(c.color, "canvas"), seed=c.seed)


@item("p58 pouch", "pouches", "British ammunition pouch 1958 for two SLR magazines each side; frog=True: loop for the bayonet at its side", color="olive")
def p58_pouch(c, w=12.5, h=19.0, d=7.6, z=3.2, frog=False):
    m = c.cloth(kind="canvas")
    k = pouch(c, w, h, d, .30, "square", m, over=.5, fr=.9, t=.3, z=z, swell=.7, r=1.0, cols=13, sew=.6)
    for y in (-w * .24, w * .24):
        k.strap([(y, z - h * .16), (y, z - h * .30 - 3.0)], 1.9, .22, m, tip="point")
        k.on(pad(rect(2.5, 1.0, .2), .35, "plain #23241c rough=.5", .1), y, z - h * .30 - 1.4)
    k.sew([(-w / 2 + .7, z - h * .36), (-w / 2 + .7, z - h + 1), (w / 2 - .7, z - h + 1), (w / 2 - .7, z - h * .36)])
    if frog:
        k.add(band(np.array([(d * .5, w / 2 + .1, z - 5), (d * .5, w / 2 + 1.0, z - 7), (d * .5, w / 2 + .1, z - 9)]), 4.5, .22, m, (0, 1, 0)))
    return k


SETS["rifle belt 1870"] = (_1879, dict(color="brown", valise=False, haversack=False), "1860-1905: waist belt with two pouches, ball bag, bayonet and water bottle: askari, sarbaz, Hausa and Nizam regulars, Japan 1868, Ethiopia; options of 'zulu war 1879'")


@outfit("hunter", "hunters, frontiersmen, militia and trade-gun men 1650-1890: hunting bag and powder horn on straps over the left shoulder, belt with knife; roll, gourd, bullets on request", color="brown")
def _hunter(o, r, color="brown", bag=None, horn="#b8a070", mount="wood", flask=None, flap="half", fringe=0, beads=None, pelt=None, strap=None, w=3.2, belt=True, knife=True, hatchet=False, bullets=False, roll=None, gourd=None, side=1):
    s, hip = side, "right" if side > 0 else "left"
    m = strap or color
    if gourd:
        r.sling(-s, 112 * s, 7.5, 1.2, m, name="gourd strap")
        r.put(gourd if isinstance(gourd, str) else "gourd", 122 * s, 7.5, bones="left" if s > 0 else "right")
    r.sling(s, -98 * s, 7.55, w, m, name="bag strap")
    if belt:
        r.belt(color, 4.2)
        r.on("belt plate", 0, kind="frame", w=4.0, color=color)
        if knife:
            r.on("bayonet", 21 * s, -1, kind="knife", hilt="wood", sheath=color if color in LEATHER else "brown", frog=color, tip=None, turn=-14 * s, bones="left" if s > 0 else "right")
        if bullets:
            r.on("bullet bag", -13 * s, -1, color="natural")
    if bag != False:
        r.put("hunting bag", -96 * s, 7.4, color=bag or color, flap=flap, fringe=fringe, beads=beads, pelt=pelt, bones=hip)
    r.sling(s, -72 * s, 8.0, 1.1, m, name="horn strap", lift=.4)
    if flask:
        r.put("powder flask", -76 * s, 7.75, kind=flask, bones=hip, lift=1.5)
    elif horn:
        r.put(make("powder horn", horn, r.w, L=25, mount=mount, cord_=m if m in LEATHER else "brown"), -76 * s, 7.75, turn=6 * s, bones=hip, lift=1.5)
    if roll:
        blanket_roll(o, roll if isinstance(roll, str) else "#6f7075", -s, 5.0, r.w)


MATCH = dict(                                                   # Asian matchlock men: what hangs where
    india=dict(belt="red", flask="curved", metal="brass", cord="silk #8c2f22", prime="#2c241c", balls="red"),
    persia=dict(belt="dark", plate="round star", flask="curved", metal="silver", cord="silk #2a3f5a", prime="#3a2c20", balls="tan", box="dark"),
    ottoman=dict(belt="red", flask="curved", metal="silver", cord="silk #7a1f22", prime="#3a2c20", box="red", balls=None),
    steppe=dict(belt="dark", plate="round", flask="ram horn", cord="brown", prime=None, balls="natural", bag="dark"),
    china=dict(belt="black", flask="powder horn", cord="brown", prime=None, balls=None, pouches=4, pouch="dark", bag=None),
    vietnam=dict(belt="red", flask="powder horn", cord="wool #7a1f22", prime=None, balls="natural", tubes=9, tube="bamboo"),
    japan=dict(belt="linen", flask="round", metal="blued", fcolor="lacquer #17130f", cord="silk #6a1f1c", prime="#17130f", balls=None, tubes=8, tube="lacquer #1b1511", box="black", matches=2))


@outfit("matchlock", "matchlock men of Asia 1550-1870, over the sash; style: india, persia, ottoman, steppe, china, vietnam (also Java, Burma), japan. Any part can be changed or left out (None)", style="india")
def _matchlock(o, r, style="india", **k):
    q = dict(plate="frame", fcolor=None, prime=None, balls=None, box=None, bag=None, pouches=0, pouch="brown", tubes=0, tube="bamboo", matches=1, match="#b7a27a", w=3.6, metal="brass")
    q.update(MATCH[style])
    bad = set(k) - set(q)
    if bad:
        raise TypeError("matchlock: unknown option %s. Options: style %s" % (", ".join(bad), " ".join(sorted(q))))
    q.update(k)
    g = lambda n: q[n]
    if g("tubes"):
        P, N = r.sling(1, -96, 7.7, 3.6, "brown", name="bandolier")
        r.dangle("apostle", P, N, list(np.linspace(.10, .43, g("tubes"))), color={"bamboo": "wood #a98a4e"}.get(g("tube"), g("tube")), L=9.5, r=1.25, drop=2.4)
    if g("bag"):
        r.sling(-1, 100, 7.5, 2.6, g("bag"), name="bag strap")
        r.put("hunting bag", 108, 7.4, color=g("bag"), w=19, h=17, flap="point", bones="left")
    if g("belt"):
        r.belt(g("belt"), g("w"))
        if g("plate"):
            r.on("belt plate", 0, kind=g("plate"), w=g("w"), color=g("belt") if g("belt") in LEATHER else "brown")
        at = lambda n, d, z=0.0, /, **kw: r.on(n, d, z, **kw)
    else:
        at = lambda n, d, z=0.0, /, **kw: r.put(n, d * 3.9, Z("waist") + z * CM, **kw)
    for i in range(g("pouches")):
        at("bandolier pocket", (i - (g("pouches") - 1) / 2) * 8.4 + (3.6 if g("pouches") % 2 == 0 else 0) * np.sign(i - (g("pouches") - 1) / 2), color=g("pouch"), h=8.5)
    if g("box"):
        at("cap pouch", 13, color=g("box"), w=11, h=9, d=4.2)
    if g("balls"):
        at("bullet bag", -13, -1, color=g("balls"), w=8, h=8, d=5)
    if g("prime"):
        at(make("powder horn", g("prime"), r.w, L=13, r=1.9, mount="brass", cord_="brown"), 9 if not g("box") else 24, -4.5, bones="hip")
    for i in range(int(g("matches"))):
        at("coil", 28 + 7 * i, -1, d=11, turns=5, color=g("match"), bones="left")
    if g("flask"):
        r.sling(1, -78, 7.75, 1.0, g("cord"), name="flask cord", lift=.3)
        f = g("flask")
        p = make("powder flask", g("fcolor"), r.w, kind=f, metal=g("metal")) if f in ("musketeer", "round", "copper", "curved", "shell", "bag") else make(f, None, r.w)
        r.put(p, -82, 7.55, bones="right", lift=.4)


@outfit("british 1958", "webbing 1958-1990 (Britain and Commonwealth, Oman, Africa, India): two ammunition pouches, broad yoke, two rear pouches, poncho roll, bottle, bayonet; pack=True: large pack", color="olive")
def _p58(o, r, color="olive", pouches=True, rear=True, roll="#4b4d38", bottle=True, bayonet=True, pack=False, holster=False, mug=True):
    m = r.web(color)
    r.belt(m, 5.7, tilt=1.0)
    for s in (1, -1):
        r.out["brace%d" % s] = over(o, s, 27, 155, 8.3, 8.25, 5.6, m, y=1.0)
    P = o.spot(np.linspace(150, 210, 9), np.full(9, 9.35))[0]   # cross strap of the yoke
    r.out["yoke"] = o.lay(P, 4.6, m, .24, label="straps", tight=10)
    r.on("belt plate", 0, kind="web", w=5.4, metal="blued")
    if pouches:
        r.on("p58 pouch", 13.5, 0, color=color, frog=bool(bayonet), bones=dict(Pelvis=.5, Spine1=.5))
        r.on("p58 pouch", -13.5, 0, color=color, bones=dict(Pelvis=.5, Spine1=.5))
    if bayonet:
        r.on("bayonet", 23, -3, kind="knife", hilt="plastic", sheath="blued", frog=color, tip=None, bones="left")
    if holster:
        r.on("holster web", -26, color=color)
    if bottle:
        q = web_pack(Look(color, r.w), 15, 20, 9, .42, straps=2, side=False)
        r.on(units(q.part.move(0, 0, -9)), -33, 2, bones="hip")
    if rear:
        for s in (1, -1):
            r.on(units(web_pack(Look(color, r.w, 5 + s), 17, 18, 9.5, .45, straps=2, side=False).part.move(0, 0, -9)), 45 + 8.8 * s, 1.5, bones="low")
    if roll:
        r.on("bedroll", 45, -14, color=roll, L=32, r=5.6, kind="canvas", strap=color, bones="hip")
    if pack:
        pack_on(o, "web pack", 9.3, m, 4.6, "front", r.w, color=color, w=34, h=38, d=14)
        if mug:
            r.on(make("mug", "#2c2e25", r.w), 58, -6, turn=12, bones="low")
