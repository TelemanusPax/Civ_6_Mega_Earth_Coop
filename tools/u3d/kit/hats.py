"""Hats, caps and helmets of Europe, the settler nations and all modern armies, 1450-1970. See GUIDE_hats.md.
part, cover = make("tricorne", color="#1b1a1a", trim="gold", plume="red", wear=.4, fit=(1, 1))

How it works: everything is modelled in centimetres in the frame of the hat (Seat: x forwards, y left, z up from the plane of its lower edge), column 0 of every
surface is the front and the columns run round over the left side. seat.put() moves it onto the head, make() turns it into units in the rest pose."""
import functools, math
import numpy as np
from .core import Part, CM, rot, frame, ring, lathe, ball, tube, sweep, path, plate, join, rope, braid, grid, cyl, box
from . import head as hd, mat
from .sdf import Sculpt
PI, N = math.pi, 72


# ---------------------------------------------------------------- the head under the hat
@functools.lru_cache(12)
def _field(key=()):
    """distance to the bald head without ears on a grid of half centimetres"""
    s = hd.head({**dict(key), "ear": .05})
    x, y, z = np.arange(-13.5, 14.6, .5), np.arange(0, 12.1, .5), np.arange(-15, 16.1, .5)
    G = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    return s(G.reshape(-1, 3)).reshape(G.shape[:3]), np.array([x[0], 0, z[0]])


def flesh(P, key=()):
    """how far points (head cm) are from the skin of the skull and face"""
    D, lo = _field(key)
    q = np.asarray(P, float).reshape(-1, 3)
    f = np.clip((np.c_[q[:, 0], np.abs(q[:, 1]), q[:, 2]] - lo) * 2, 0, np.array(D.shape) - 1.001)
    i = f.astype(int)
    f = f - i
    out = 0
    for c in range(8):
        o = np.array([c >> 2 & 1, c >> 1 & 1, c & 1])
        out = out + D[i[:, 0] + o[0], i[:, 1] + o[1], i[:, 2] + o[2]] * np.prod(np.where(o, f, 1 - f), 1)
    return out


def ray(o, d, gap=0.0, far=17.0, key=()):
    """distance from o (inside the head) along the directions d to the skin plus gap"""
    d = np.asarray(d, float).reshape(-1, 3)
    lo, hi = np.zeros(len(d)), np.full(len(d), far)
    for _ in range(14):
        m = (lo + hi) / 2
        inside = flesh(o + d * m[:, None], key) < gap
        lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
    return (lo + hi) / 2


def angles(n=N):
    return np.arange(n) * 2 * PI / n


class Seat:
    """where a hat sits: height (head cm, eyebrows 3.4, top of the ear 3.6, crown 12.7) of its edge at the forehead and behind; roll towards the left shoulder, yaw to the left; gap = room for hair"""

    def __init__(s, front=5.5, back=3.0, roll=0.0, yaw=0.0, gap=.6, n=N):
        a, b = ray((0, 0, front), (1, 0, 0), gap)[0], ray((0, 0, back), (-1, 0, 0), gap)[0]
        f, k = np.array([a, 0, front]), np.array([-b, 0, back])
        ex = (f - k) / np.linalg.norm(f - k)
        s.o = (f + k) / 2
        s.M = rot(ex, -roll) @ np.stack([ex, (0, 1, 0), np.cross(ex, (0, 1, 0))], 1) @ rot("z", yaw)
        s.gap, s.n = gap, n
        s.r = s.ring()
        s.f, s.s, s.b = s.r[0], s.r[n // 4], s.r[n // 2]

    def ring(s, h=0.0, grow=0.0, gap=None):
        """distance of the hair from the axis all round at height h"""
        a = angles(s.n)
        return ray(s.o + s.M @ (0, 0, h), np.stack([np.cos(a), np.sin(a), 0 * a], 1) @ s.M.T, s.gap if gap is None else gap) + grow

    def dome(s, el, off=0.0, z0=0.0):
        """row of points on the hair (plus off) seen from the middle of the seat at the elevation el (degrees; number, triple, dict or array)"""
        a, e = angles(s.n), np.radians(vals(el, s.n))
        d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1)
        o = np.array([0, 0, z0], float)
        return o + d * (ray(s.o + s.M @ o, d @ s.M.T, s.gap) + vals(off, s.n))[:, None]

    def put(s, p):
        """hat frame -> head cm, for a Part or points"""
        if isinstance(p, Part):
            p = p.copy()
            p.v = p.v @ s.M.T + s.o
            return p
        return np.asarray(p, float) @ s.M.T + s.o

    def back(s, P):
        """head cm -> hat frame"""
        return (np.asarray(P, float) - s.o) @ s.M


# ---------------------------------------------------------------- surfaces
def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bell(x, w):
    return np.exp(-(np.asarray(x, float) / w) ** 2)


def keyed(a, table):
    """value at the angles a (degrees) from {angle: value}, the same on both sides unless angles below 0 are given"""
    k = sorted(table)
    a = (np.asarray(a, float) + 180) % 360 - 180
    if k[0] >= 0:
        a = np.abs(a)
        k2, v = np.array(k, float), np.array([table[i] for i in k], float)
        k2, v = np.concatenate([-k2[::-1], k2, 360 - k2[::-1]]), np.concatenate([v[::-1], v, v[::-1]])
    else:
        k2, v = np.array(k, float), np.array([table[i] for i in k], float)
        k2, v = np.concatenate([k2 - 360, k2, k2 + 360]), np.tile(v, 3)
    k2, i = np.unique(k2, return_index=True)
    return pchip(k2, v[i], a)


def pchip(x, y, q):
    """monotone smooth interpolation"""
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(len(x))
    a, b = d[:-1], d[1:]
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    ok = a * b > 0
    m[1:-1][ok] = ((w1 + w2) / (w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b)))[ok]
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    t = (q - x[i]) / h[i]
    return (1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1]


def vals(x, n=N):
    """one value per column from a number, (front, side, back), {angle: value} or an array"""
    a = angles(n)
    if isinstance(x, dict):
        return keyed(np.degrees(a), x)
    x = np.asarray(x, float)
    if x.ndim == 0:
        return np.full(n, float(x))
    if len(x) == 3:
        c = np.cos(a) ** 2
        return np.where(np.cos(a) > 0, x[0], x[2]) * c + x[1] * (1 - c)
    return x


def count(n, *x):
    """columns: as many as an array among x has, or n"""
    return next((len(q) for q in x if isinstance(q, np.ndarray) and q.ndim and len(q) > 3), n)


def po(r, z, n=N, k=2.0, dx=0.0):
    """row of points round the axis: r = radius (number, (front, side, back) = half axes of an oval of boxiness k, dict by angle, array), z = height likewise"""
    n = count(n, r, z)
    a = angles(n)
    if isinstance(r, tuple):
        f = np.where(np.cos(a) > 0, r[0], r[2])
        r = (np.abs(np.cos(a) / np.maximum(f, 1e-6)) ** k + np.abs(np.sin(a) / max(r[1], 1e-6)) ** k) ** (-1 / k)
    r = vals(r, n)
    return np.stack([r * np.cos(a) + dx, r * np.sin(a), vals(z, n)], 1)


def el(f, s, b, z, n=N, k=2.0, dx=0.0, dy=0.0):
    """row of points on an oval with half axes f (front), s (side), b (back); for long narrow shapes"""
    a = angles(count(n, z))
    n = len(a)
    c, w = np.cos(a), np.sin(a)
    q = 2 / k
    return np.stack([np.sign(c) * np.abs(c) ** q * np.where(c > 0, f, b) + dx, np.sign(w) * np.abs(w) ** q * s + dy, vals(z, n)], 1)


def skin(rows, seg=5, sharp=(), tight=.12):
    """smooth surface through rows of points, given from the edge up to the top; sharp = numbers of the rows where it bends sharply"""
    c = max(len(r) for r in rows if np.ptp(r, 0).max() > 1e-6)
    T = np.stack([np.asarray(r, float) if len(r) == c else np.repeat(np.asarray(r[:1], float), c, 0) for r in rows])     # a single point fits any number of columns
    m = len(T)
    seg = [seg] * (m - 1) if np.isscalar(seg) else list(seg)
    cut = sorted({0, m - 1} | {s % m for s in sharp})
    h = np.maximum(np.linalg.norm(np.diff(T, axis=0), axis=2).mean(1), 1e-6)
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        Q, hh = T[a:b + 1], h[a:b]
        d = np.diff(Q, axis=0) / hh[:, None, None]
        M = np.zeros_like(Q)
        if len(Q) == 2:
            M[:] = d[0]
        else:
            w0, w1 = hh[1:, None, None], hh[:-1, None, None]
            M[1:-1] = (d[:-1] * w0 + d[1:] * w1) / (w0 + w1)
            M[0], M[-1] = 1.5 * d[0] - .5 * M[1], 1.5 * d[-1] - .5 * M[-2]
        for i in range(b - a):
            t = np.linspace(0, 1, seg[a + i], endpoint=False)
            e = min(.3, tight / hh[i])
            if i == 0 and a > 0:
                t = np.append(t, e)
            if i == b - a - 1 and b < m - 1:
                t = np.append(t, 1 - e)
            t = np.unique(t)[:, None, None]
            out.append((1 + 2 * t) * (1 - t) ** 2 * Q[i] + t * (1 - t) ** 2 * hh[i] * M[i] + t * t * (3 - 2 * t) * Q[i + 1] + t * t * (t - 1) * hh[i] * M[i + 1])
    return np.concatenate(out + [T[-1:]])


def normals(P, wrap=True):
    P = np.asarray(P, float)
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1) if wrap else np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0) if len(P) > 1 else np.zeros_like(P) + (0, 0, 1)
    n = np.cross(du, dv)
    l = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / np.maximum(l, 1e-12)
    for k, j in ((0, 1), (-1, -2)):                             # one point only: the mean of its neighbours
        if len(P) > 2 and np.ptp(P[k], 0).max() < 1e-5:
            q = n[j].mean(0)
            n[k] = q / max(np.linalg.norm(q), 1e-9)
    return n


def sheet(P, mt="felt", wrap=True, flip=False, uv=None, rowmat=None):
    """skin over rows of points; a first or last row that is a single point becomes one vertex. rowmat: material number of every strip"""
    P = np.asarray(P, float)
    r, c = P.shape[:2]
    p = grid(P, wrap=wrap, flip=flip, uv=uv)
    if isinstance(mt, (list, tuple)):
        p.mats = list(mt)
    else:
        p.mats = [mt]
    if rowmat is not None:
        p.mi = np.repeat(np.asarray(rowmat, int), c if wrap else c - 1)
    ids = np.arange(r * c)
    pole = False
    for k in (0, r - 1):
        if np.ptp(P[k], 0).max() < 1e-5:
            ids[k * c:(k + 1) * c] = k * c
            pole = True
    if not pole:
        return p
    g = ids[p.lv.reshape(-1, 4)]
    keep = g != np.roll(g, -1, 1)
    ok = keep.sum(1) > 2
    keep &= ok[:, None]
    lv = g[keep]
    used = np.zeros(r * c, bool)
    used[lv] = True
    return Part(p.v[used], lv=(np.cumsum(used) - 1)[lv], fs=np.concatenate([[0], np.cumsum(keep.sum(1)[ok])]), uv=p.uv.reshape(-1, 4, 2)[keep], mi=p.mi[ok], mats=p.mats)


def shell(P, t=.15, mats=("felt", None, None), edge=3, wrap=True, round_=1.0, close=False):
    """solid skin of thickness t from its outer side P (rows from the edge up; the last row may be one point). mats: outside, inside, edge. close: the upper end is rounded too"""
    P = np.asarray(P, float)
    m = len(P)
    Nn = normals(P, wrap)
    t = np.broadcast_to(np.asarray(t, float) if np.ndim(t) != 1 else np.asarray(t, float)[:, None], P.shape[:2])[..., None]
    I = P - Nn * t

    def arc(k, j, rev):
        mid, half = (P[k] + I[k]) / 2, (P[k] - I[k]) / 2
        o = P[k] - P[j]
        o = o - Nn[k] * (o * Nn[k]).sum(1, keepdims=True)
        o = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9) * np.linalg.norm(half, axis=1, keepdims=True) * round_
        q = np.linspace(PI, 0, edge + 2)[1:-1]
        r = np.stack([mid + half * math.cos(x) + o * math.sin(x) for x in q])
        return r[::-1] if rev else r
    Q = [I[::-1], arc(0, 1, False), P]
    a, b, c = mats[0], mats[1] or mats[0], mats[2] or mats[0]
    rm = [1] * (m - 1) + [2] * (edge + 1) + [0] * (m - 1)
    if close:
        Q += [arc(-1, -2, True), I[-1:]]
        rm += [2] * (edge + 1)
    return sheet(np.concatenate(Q), [a, b, c], wrap, rowmat=rm)


class Skin:
    """the outer surface of a hat as rows of points (edge first). at() finds places on it, the rest dresses it"""

    def __init__(s, P, flip=False):
        s.P = np.asarray(P, float)
        s.N = normals(s.P) * (-1 if flip else 1)
        s.n = s.P.shape[1]

    def at(s, a, z=None, off=0.0, v=None, rho=None):
        """points and normals at the angles a (degrees, 0 front, 90 left) and heights z, or at v (0 edge .. 1 top), or rho cm away from the top"""
        q = z if z is not None else v if v is not None else rho
        a, q = np.broadcast_arrays(np.asarray(a, float), np.asarray(q, float))
        sh = a.shape
        a, q = a.ravel(), q.ravel()
        j = (a / 360 * s.n) % s.n
        j0 = np.minimum(j.astype(int), s.n - 1)
        f, j1 = (j - j0)[:, None], (j0 + 1) % s.n
        C, M = s.P[:, j0] * (1 - f) + s.P[:, j1] * f, s.N[:, j0] * (1 - f) + s.N[:, j1] * f
        m, k = len(s.P), np.arange(len(a))
        if v is not None:
            x = np.clip(q, 0, 1) * (m - 1)
            i = np.minimum(x.astype(int), m - 2)
            t = x - i
        else:
            if z is not None:
                Z = np.maximum.accumulate(C[:, :, 2], 0)
            else:
                Z = np.concatenate([np.zeros((1, len(a))), np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=2), 0)])
                Z, q = Z - Z[-1:], -q
            i = np.clip((Z < q).sum(0) - 1, 0, m - 2)
            t = np.clip((q - Z[i, k]) / np.maximum(Z[i + 1, k] - Z[i, k], 1e-9), 0, 1)
        t = t[:, None]
        p, w = C[i, k] * (1 - t) + C[i + 1, k] * t, M[i, k] * (1 - t) + M[i + 1, k] * t
        w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
        o = np.broadcast_to(np.asarray(off, float), sh).ravel()[:, None]
        return (p + w * o).reshape(sh + (3,)), w.reshape(sh + (3,))

    def band(s, z0, z1, t=.15, mt="leather", rows=4, a0=None, a1=None, by="z", edge=.1, puff=0.0, fold=None):
        """raised band between two heights (numbers, triples, dicts by angle), all round or from a0 to a1. puff: bulges like a turban; fold: fn(angle deg, 0..1) -> more height"""
        full = a0 is None
        a = np.degrees(angles(s.n)) if full else np.linspace(a0, a1, max(3, int(abs(a1 - a0) / 360 * s.n) + 1))
        val = (lambda x: keyed(a, dict(zip((0, 90, 180), x)) if isinstance(x, tuple) else x) if isinstance(x, (tuple, dict)) else np.broadcast_to(np.asarray(x, float), a.shape))
        lo, hi = val(z0), val(z1)
        e = np.clip(edge / np.maximum(np.abs(hi - lo), 1e-6), 0, .3)
        F = [0 * e, 0 * e, e] + [e + (1 - 2 * e) * i / rows for i in range(1, rows)] + [1 - e, 0 * e + 1, 0 * e + 1]
        H = [-.06, t * .6, t] + [t] * (rows - 1) + [t, t * .6, -.06]
        out = []
        for f, h in zip(F, H):
            h = h + (puff * np.sin(PI * np.clip(f, 0, 1)) + (fold(a, f) if fold else 0) if h > 0 else 0)
            out.append(s.at(a, **{by: lo + (hi - lo) * f}, off=h)[0])
        return sheet(np.stack(out), mt, wrap=full)

    def lay(s, part, a=0.0, z=0.0, off=0.0, turn=0.0):
        """lays a flat piece (x = height over the surface, y left, z up) round the surface with its middle at angle a, height z"""
        p = part.rot("x", turn) if turn else part.copy()
        d = np.linspace(-180, 180, 361)
        L = s.at(a + d, np.full(361, float(z)))[0]
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
        arc -= arc[180]
        x = p.v[:, 0]
        q, w = s.at(a + np.interp(p.v[:, 1], arc, d), z + p.v[:, 2])
        p.v = q + w * (x + off)[:, None]
        return p

    def stick(s, part, a=0.0, z=None, off=0.0, turn=0.0, v=None, up=(0, 0, 1)):
        """puts a stiff piece (x outwards, y left, z up) on the surface"""
        q, w = s.at(a, z, off, v)
        p = part.rot("x", turn) if turn else part.copy()
        p.v = p.v @ facing(w[None], up)[0].T + q
        return p


# ---------------------------------------------------------------- small helpers
def facing(n, up=(0, 0, 1)):
    """frames whose x looks along n and z as far up as possible (k,3,3)"""
    n = np.asarray(n, float).reshape(-1, 3)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    u = np.broadcast_to(np.asarray(up, float), n.shape)
    t = np.cross(u, n)
    l = np.linalg.norm(t, axis=1, keepdims=True)
    t = np.where(l > 1e-3, t / np.maximum(l, 1e-9), np.cross((1.0, 0, 0), n))
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([n, t, np.cross(n, t)], 2)


def stamp(p, T, M=None, size=None, tint=None):
    """many copies of a small part at the places T (n,3) with the frames M (n,3,3)"""
    T = np.asarray(T, float).reshape(-1, 3)
    n, k = len(T), len(p.v)
    V = np.broadcast_to(p.v, (n, k, 3)) if M is None else np.einsum("nij,kj->nki", M, p.v)
    if size is not None:
        V = V * np.asarray(size, float).reshape(-1, 1, 1)
    q = Part((V + T[:, None]).reshape(-1, 3), lv=(p.lv[None] + np.arange(n)[:, None] * k).ravel(), fs=np.concatenate([[0], np.cumsum(np.tile(np.diff(p.fs), n))]),
             uv=np.tile(p.uv, (n, 1)), mi=np.tile(p.mi, n), mats=p.mats, smooth=np.tile(p.sm, n))
    if tint is not None:
        q.at["tint"] = np.repeat(np.asarray(tint, float).reshape(-1, 1) * np.ones((1, 3)), k, 0)
    return q


def noise(P, size=3.0, seed=0, octaves=2):
    """smooth random values, about -1..1, at points"""
    P = np.asarray(P, float)
    sh, P = P.shape[:-1], P.reshape(-1, P.shape[-1]) / size + 100
    T = np.random.default_rng(seed).uniform(-1, 1, 8192)
    out, amp = np.zeros(len(P)), 1.0
    for _ in range(octaves):
        i = np.floor(P).astype(np.int64)
        f = P - i
        f = f * f * f * (f * (f * 6 - 15) + 10)
        for c in range(2 ** P.shape[1]):
            d = np.array([c >> k & 1 for k in range(P.shape[1])])
            j = i + d
            h = j[:, 0] * 73856093
            for k, q in enumerate((19349663, 83492791)[:P.shape[1] - 1]):
                h = h ^ (j[:, k + 1] * q)
            out += amp * T[h & 8191] * np.prod(np.where(d, f, 1 - f), 1)
        P, amp = P * 2.03 + 17.1, amp * .5
    return out.reshape(sh)


COLORS = dict(black="#1b1a1c", white="#d8d3c4", cream="#c9bd9c", red="#8f1d1b", scarlet="#a5231c", crimson="#7b1426", garance="#9c2b24", blue="#22305c", navy="#181e34", sky="#7d9cbd", horizon="#7f91a3", cornflower="#4a6aa8", green="#234a30", rifle="#1f2b22",
              yellow="#cda032", orange="#c2591f", brown="#4a3222", tan="#a08657", buff="#b2925c", grey="#6c6d6c", light="#9a9a94", fieldgrey="#5b6154", feldgrau="#5b6154", pike="#7f8a90", khaki="#85754c", drab="#6b6040", olive="#4b4e33", sand="#b09a6e", maroon="#6a1b26", pink="#c98a90",
              purple="#4d2a55", straw="#c7a765")
METALS = ("steel", "iron", "blued", "gunmetal", "park", "brass", "bronze", "oldbronze", "copper", "gold", "silver", "tin", "alu")


def hexof(c):
    return COLORS.get(c, c)


def stuff(c, kind="felt", wear=.3, extra=""):
    """material text from a colour ('red', '#8f1d1b') and the usual stuff for this place; a complete material text stays as it is"""
    w = c.split()
    if w[0] in CAMO:
        return camo(w[0], wear)
    if c in mat.DEFINED or w[0] in mat.KINDS:
        return c + " wear=%.2f dirt=%.2f" % (.1 + wear * .9, wear * .6) if len(w) == 1 and w[0] in METALS else c
    return ("%s %s wear=%.2f dirt=%.2f %s" % (kind, hexof(w[0]), wear, wear * .8, extra)).strip()


def own(kind, c="", **kw):
    """materials of this module (see OWN)"""
    c = hexof(c) if isinstance(c, str) else c
    name = " ".join(["hat-" + kind, str(c)] + ["%s=%s" % k for k in sorted(kw.items())])
    if name not in mat.DEFINED:
        mat.define(name, lambda nm: OWN[kind](nm, c, **kw))
    mat.make(name)                                              # at once: a stand-in made by Part.through() would keep the name
    return name


def m_pelt(nm, c, rough=.5):
    """hair and fur strands; the tint of the points gives each strand its tone"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    col = n.mix(n.noise(3, 3), mat.shade(c, .75), mat.shade(c, 1.25))
    return n.finish(col, rough, 0, None, Specular_IOR_Level=.45, Sheen_Weight=.15, Sheen_Tint=mat.shade(c, 2))


def m_nap(nm, c, wear=.3, seed=0, rough=.92, fuzz=1.0):
    """hat felt: short fibres, rubbed edges, lint and dust on what looks up"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    big, mid = n.noise(.8, 4, .6, seed=seed), n.noise(6, 5, .7, seed=seed + 1)
    col = n.mix(n.ramp(big, .3, .7), mat.shade(c, .8), mat.shade(c, 1.18))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .4, .75), .3), col, mat.toward(mat.shade(c, 1.7), (.25, .2, .15), .25))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .45), .25 + wear * .6), col, mat.toward(mat.shade(c, 1.8), (.32, .24, .16), .35))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .5), .5), col, mat.shade(c, .45))
    up = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.put("ShaderNodeNewGeometry", None, 1))
    dust = n.math("MULTIPLY", n.ramp(up, .1, .9), n.ramp(n.noise(2.4, 6, .7, seed=seed + 3), .35, .75), clamp=True)
    col = n.mix(n.math("MULTIPLY", dust, .06 + wear * .38), col, mat.rgb("#8d7d66"))
    lint = n.ramp(n.noise(75, 2, .6, seed=seed), .66, .74)
    col = n.mix(n.math("MULTIPLY", lint, .10 + wear * .1), col, (.35, .33, .3))
    fib = n.noise(38, 4, .8, vec=n.rest((1, 1, .5), seed), dist=.8)
    nm_ = n.bump(fib, .55 * fuzz, .016)
    nm_ = n.bump(n.noise(3.4, 4, .6, seed=seed + 5), .16 + wear * .2, .08, nm_)
    return n.finish(col, rough, 0, nm_, Sheen_Weight=.32 * fuzz, Sheen_Roughness=.4, Sheen_Tint=mat.toward(mat.shade(c, 1.6), (.7, .7, .7), .3), Specular_IOR_Level=.2)


def m_patent(nm, c, wear=.3, seed=0, rough=.24):
    """blackened and varnished leather: smooth gloss, fine scratches, brown where it is rubbed through"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    big = n.noise(1.4, 5, .65, seed=seed)
    scr = n.noise(9, 4, .7, vec=n.rest((1, 1, 7), seed), dist=.4)
    col = n.mix(n.ramp(big, .35, .7), mat.shade(c, .8), mat.shade(c, 1.4))
    e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .45), n.ramp(n.noise(8, 5, .75, seed=seed + 2), .35, .6))
    col = n.mix(n.math("MULTIPLY", e, .25 + wear * .7), col, mat.rgb("#5d3d25"))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .5), col, mat.shade(c, .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.2, 6, .7, seed=seed + 4), .5, .75), wear * .45), col, mat.rgb("#6d6050"))
    ro = n.math("ADD", n.math("MULTIPLY", big, .16 + wear * .2), n.math("ADD", rough - .06, n.math("MULTIPLY", n.ramp(scr, .55, .7), .12 + wear * .15)), clamp=True)
    nm_ = n.bump(n.noise(16, 3, .6, seed=seed), .05, .02)
    nm_ = n.bump(scr, .03 + .05 * wear, .02, nm_)
    return n.finish(col, ro, 0, nm_, Specular_IOR_Level=.55, Coat_Weight=.35, Coat_Roughness=.12)


def m_galon(nm, c, metal=0.0, step=.055, wear=.3):
    """woven lace of wool or of gold and silver thread: herringbone ribs across the band"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    z = n.math("PINGPONG", v, step * 2.2)
    h = n.math("PINGPONG", n.math("ADD", n.math("MULTIPLY", u, 1 / step), n.math("MULTIPLY", z, 1 / step)), .5)
    h = n.ramp(h, .02, .42)
    e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .05, .5), wear)
    col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, h), .5 if metal else .35), c, mat.shade(c, .35 if metal else .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2, 5, .65), .4, .75), .2 + wear * .4), col, mat.toward(mat.shade(c, .55), (.12, .09, .06), .3))
    col = n.mix(e, col, mat.shade(c, 1.4))
    return n.finish(col, .38 if metal else .85, .9 if metal else 0, n.bump(h, .55, .012), Sheen_Weight=0 if metal else .3, Specular_IOR_Level=.5 if metal else .25)


def m_straw(nm, c, row=.055, wear=.3, seed=0, plait=1.0):
    """sewn rows of plaited straw; u runs along the rows (units), v across them"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    f = n.math("FRACT", n.math("DIVIDE", v, row))
    side = n.math("PINGPONG", f, .5)
    x = n.math("ADD", n.math("DIVIDE", u, row * .55), n.math("MULTIPLY", side, 1.6))
    st = n.math("PINGPONG", x, .5)
    cell = n.math("FLOOR", x)
    rnd = n.put("ShaderNodeTexWhiteNoise", {"noise_dimensions": "2D"}, 0, Vector=n.put("ShaderNodeCombineXYZ", X=cell, Y=n.math("FLOOR", n.math("DIVIDE", v, row * .5))))
    h = n.math("MULTIPLY", n.ramp(side, .0, .14), n.ramp(st, .0, .22))
    col = n.mix(rnd, mat.shade(c, .72), mat.shade(c, 1.25))
    col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, h), .75), col, mat.shade(c, .28))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.6, 5, .65, seed=seed), .4, .75), .25 + wear * .5), col, mat.toward(mat.shade(c, .5), mat.rgb("#5a4a34"), .5))
    return n.finish(col, .58, 0, n.bump(h, .8, .018), Specular_IOR_Level=.4)


def m_knit(nm, c, rib=.05, wear=.3, seed=0, depth=1.0):
    """knitted wool: columns of small v stitches; u round the head, v upwards (units)"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    x = n.math("PINGPONG", u, rib / 2)
    y = n.math("SUBTRACT", n.math("DIVIDE", v, rib * .8), n.math("MULTIPLY", x, 1.1 / rib))
    k = n.math("PINGPONG", y, .5)
    h = n.math("MULTIPLY", n.ramp(x, 0, rib * .2), n.ramp(k, 0, .3))
    fz = n.noise(50, 3, .7, seed=seed)
    col = n.mix(n.ramp(n.noise(1.2, 4, .6, seed=seed), .3, .7), mat.shade(c, .82), mat.shade(c, 1.15))
    col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, h), .55), col, mat.shade(c, .35))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.6, 5, .7, seed=seed + 2), .5, .8), wear * .4), col, mat.toward(mat.shade(c, 1.4), (.3, .26, .2), .4))
    return n.finish(col, .95, 0, n.bump(fz, .3, .012, n.bump(h, .8 * depth, .02)), Sheen_Weight=.35, Sheen_Roughness=.5, Sheen_Tint=mat.shade(c, 1.6), Specular_IOR_Level=.2)


def m_etched(nm, c, c2="#1c1712", gold=1.0, size=1.0, wear=.3, seed=0):
    """etched and gilt bands of armour: bright leaf scrolls on a dark dotted ground"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    a = n.noise(7 * size, 1.5, .4, seed=seed, dist=2.4)
    s1 = n.math("PINGPONG", n.math("MULTIPLY", a, 5), .5)
    leaf = n.ramp(s1, .10, .17)
    dots = n.ramp(n.voronoi(34 * size), .10, .22)
    dark = n.mix(dots, mat.shade(c, .5), mat.rgb(c2))
    col = n.mix(leaf, dark, c)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.5, 5, .7, seed=seed + 1), .45, .75), .2 + wear * .6), col, mat.rgb("#5d564c"))
    return n.finish(col, n.ramp(leaf, 0, 1, .55, .3), n.ramp(leaf, 0, 1, .5, 1.0), n.bump(leaf, .4, .01), Specular_IOR_Level=.5)


def m_dice(nm, c, c2="#d8d3c4,#234a30", size=.1, wear=.3, seed=0):
    """knitted Scottish dicing: checks of c and the first colour of c2, crossings in the second"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    k = [mat.rgb(hexof(x)) for x in c2.split(",")]
    u, v = (n.math("DIVIDE", n.put("ShaderNodeSeparateXYZ", None, i, Vector=n.uv(1.0)), size) for i in (0, 1))
    a, b = (n.math("GREATER_THAN", n.math("FRACT", n.math("MULTIPLY", x, .5)), .5) for x in (u, v))
    col = n.mix(a, n.mix(b, k[0], c), n.mix(b, c, k[-1]))
    h = n.math("MULTIPLY", n.ramp(n.math("PINGPONG", n.math("MULTIPLY", u, 4), .5), 0, .2), n.ramp(n.math("PINGPONG", n.math("ADD", n.math("MULTIPLY", v, 5), n.math("PINGPONG", n.math("MULTIPLY", u, 4), .5)), .5), 0, .25))
    col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, h), .4), col, (.02, .02, .02))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(2.5, 5, .7, seed=seed), .45, .8), .15 + wear * .3), col, mat.rgb("#6a5c4a"))
    return n.finish(col, .95, 0, n.bump(h, .5, .014), Sheen_Weight=.35, Specular_IOR_Level=.2)


OWN = dict(etched=m_etched, dice=m_dice, pelt=m_pelt, nap=m_nap, patent=m_patent, galon=m_galon, straw=m_straw, knit=m_knit)


def nap(c, wear=.3):
    """hat felt in a colour, or the full material text as it is"""
    return c if c.split()[0] in mat.KINDS or c in mat.DEFINED else own("nap", c, wear=round(wear, 2))


def patent(c="#0f0e10", wear=.3, **kw):
    return c if c.split()[0] in mat.KINDS or c in mat.DEFINED else own("patent", c, wear=round(wear, 2), **kw)


def lace(c, wear=.3):
    """braid or ribbon: 'gold' and 'silver' are metal thread, other colours worsted"""
    if c.split()[0] in mat.KINDS and c not in ("gold", "silver") or c in mat.DEFINED:
        return c
    return own("galon", {"gold": "#d8a43c", "silver": "#cdcbc4"}.get(c, c), metal=1.0 if c in ("gold", "silver") else 0.0, wear=round(wear, 2))


# ---------------------------------------------------------------- hair, fur, feathers, cords
def blades(C, S, width, mt="hair", tint=None, dark=.5, taper=.7, tones=None):
    """thin ribbons along the centre lines C (n, m, 3), as broad as width across S (n,3) or (n,m,3), pointed at the end. tones (n,m): brightness along each"""
    n, m = C.shape[:2]
    t = np.linspace(0, 1, m)
    w = np.broadcast_to(np.asarray(width, float), (n,))[:, None] * (1 - t ** 2 * taper)
    S = S[:, None] if S.ndim == 2 else S
    V = np.stack([C - S * w[..., None], C + S * w[..., None]], 2)[:, :-1].reshape(n, 2 * (m - 1), 3)
    V = np.concatenate([V, C[:, -1:]], 1)
    k, s = 2 * m - 1, m - 1
    one = np.array([x for i in range(s - 1) for x in (2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)] + [2 * s - 2, 2 * s - 1, 2 * s])
    ln = np.array([4] * (s - 1) + [3])
    tt = np.append(np.repeat(t[:-1], 2), 1)
    L = np.linalg.norm(np.diff(C, axis=1), axis=2).sum(1)[:, None]
    uv = np.stack([np.tile(tt[one], (n, 1)) * L, np.tile(np.where(one % 2, .1, 0.0), (n, 1))], -1)
    p = Part(V.reshape(-1, 3), lv=(one[None] + np.arange(n)[:, None] * k).ravel(), fs=np.concatenate([[0], np.cumsum(np.tile(ln, n))]), uv=uv.reshape(-1, 2), mat=mt)
    g = (dark + (1 - dark) * tt ** .7)[None] if tones is None else np.concatenate([np.repeat(tones[:, :-1], 2, 1), tones[:, -1:]], 1)
    c = np.ones(n) if tint is None else np.asarray(tint, float)
    c = c[:, None, None] * np.ones((1, 1, 3)) if c.ndim == 1 else c[:, None]
    p.at["tint"] = (g[..., None] * c * np.ones((n, k, 3)) - 1).reshape(-1, 3)
    return p


def strands(root, d, side, length, width, bend=0.0, seg=3, mt="hair", tint=None, dark=.5, taper=.7, curve=2.0):
    """thin blades from the points root along d (n,3); bend (n,3) is added with the square of the way"""
    n = len(root)
    t = np.linspace(0, 1, seg + 1)
    L = np.broadcast_to(np.asarray(length, float), (n,))[:, None]
    C = root[:, None] + d[:, None] * (L * t)[..., None] + np.broadcast_to(np.asarray(bend, float), (n, 3))[:, None] * (L * t ** curve)[..., None]
    return blades(C, side, width, mt, tint, dark, taper)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def scatter(p, n, rng, weight=None):
    """n random points on a part with their normals"""
    t, _ = p.tris()
    q = p.v[p.lv[t]]
    a = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    if weight is not None:
        a = a * np.clip(weight(q.mean(1)), 0, None)
    i = rng.choice(len(a), n, p=a / a.sum())
    u = rng.random((n, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    b = np.c_[1 - u.sum(1), u]
    m = p.normals()[p.lv[t]]
    return (q[i] * b[..., None]).sum(1), unit((m[i] * b[..., None]).sum(1))


def fur(p, length=3.0, n=4000, lay=(0, 0, -1), lift=.4, width=.1, color="#17120f", drop=.25, mess=.35, clump=.4, seed=1, seg=3, weight=None, vary=.3, tips=None, dark=.4, rough=.5):
    """brushed fur on a part: strands lie along lay (vector or fn(points) -> vectors), stand off by lift, sink by drop; clump gathers them into locks; length may be fn(points)"""
    rng = np.random.default_rng(seed)
    P, M = scatter(p, max(8, int(n)), rng, weight)
    l = np.asarray(lay(P) if callable(lay) else np.broadcast_to(np.asarray(lay, float), P.shape), float)
    l = unit(l - M * (l * M).sum(1, keepdims=True))
    s = np.cross(M, l)
    k = noise(P, 1.6, seed + 5, 2)[:, None] * mess * 1.6 + rng.normal(0, mess * .45, (len(P), 1))
    d = unit(l + s * k + M * (lift * (1 + .5 * noise(P, 2.2, seed + 6)) + rng.normal(0, .12, len(P)))[:, None])
    if clump:                                                   # ends pull towards a few leaders
        c = P[rng.choice(len(P), max(4, len(P) // 14), replace=False)]
        i = np.concatenate([np.argmin(((q[:, None] - c[None]) ** 2).sum(2), 1) for q in np.array_split(P, len(P) // 4000 + 1)])
        d = unit(d + (c[i] - P) * (clump / (length if np.isscalar(length) else 3.0)))
    L = (length(P) if callable(length) else length) * rng.uniform(.6, 1.15, len(P))
    side = unit(np.cross(d, M) + rng.normal(0, .35, P.shape))
    tone = 1 + vary * (noise(P, 1.2, seed + 9) * .7 + rng.normal(0, .5, len(P)))
    q = strands(P, d, side, L, width * rng.uniform(.6, 1.3, len(P)), np.array([0, 0, -1.0]) * drop - M * lift * .3, seg, own("pelt", color, rough=rough), np.clip(tone, .3, 2.2), dark)
    if tips:                                                    # frosted ends
        q2 = strands(P[::3], d[::3], side[::3], L[::3] * 1.1, width * .7, np.array([0, 0, -1.0]) * drop - M[::3] * lift * .3, seg, own("pelt", tips, rough=rough), None, .3)
        q = q + q2
    return q


def plait(P, w=.8, mt="linen", up=None, closed=False, seg=5, step=.16):
    """flat braid of three strands along points; up = normals of the surface it lies on"""
    from .core import frames
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1).sum()
    n = max(9, int(L / (w * .30)))
    n0 = len(P)
    P = path(P, n, closed=closed)
    if up is not None and np.ndim(up) == 2:
        x = np.linspace(0, n0 - (0 if closed else 1), n, endpoint=not closed)
        up = np.stack([np.interp(x, np.arange(n0 + 1), np.append(np.asarray(up)[:, k], np.asarray(up)[0, k])) for k in range(3)], 1)
    T, S, M = frames(P, up, closed)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    per = w * 1.9
    if closed:
        per = L / max(1, round(L / per))
    out = []
    for k in range(3):
        t = 2 * PI * (s / per + k / 3)
        out.append(tube(P + S * (np.sin(t) * w * .30)[:, None] + M * (np.sin(2 * t) * w * .13 + w * .2)[:, None], w * .235, seg, mt, closed=closed))
    return join(out)


def cord(P, r=.22, mt="linen", kind="twist", n=None, up=None):
    """twisted or plaited cord through points (cm)"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    if kind == "plait":
        return plait(P, r * 3.4, mt, up)
    P = path(P, n or max(6, int(L / (r * 1.5))))
    return rope(P, r, 2 if r < .16 else 3, seg=5, mat=mt)


def tassel(l=5.0, r=.8, mt="linen", head=None, seed=0):
    """hangs down from the origin: a bound head and a skirt of threads"""
    rng = np.random.default_rng(seed)
    h = l * .34
    a = lathe([(r * .12, 0), (r * .5, -h * .08), (r * .72, -h * .35), (r * .74, -h * .62), (r * .5, -h * .82), (r * .62, -h * .9), (r * .6, -h), (r * .3, -h * 1.02)][::-1], 14, head or mt)
    b = a.v.copy()
    q = np.arctan2(b[:, 1], b[:, 0])
    a.v[:, :2] *= (1 + .06 * np.sign(np.sin(q * 7)))[:, None]
    n = 54
    t = rng.random(n) * 2 * PI
    rr = r * np.sqrt(rng.random(n)) * .62
    o = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    s = strands(o * rr[:, None] + (0, 0, -h * .9), unit(o * .22 + (0, 0, -1)), np.stack([-np.sin(t), np.cos(t), 0 * t], 1), (l - h * .9) * rng.uniform(.9, 1.05, n), r * .17, o * -.05, 3, mt, rng.uniform(.75, 1.2, n), .7, .15)
    return a + s


def cockade(r=3.0, colors=("black",), pleats=22, button="brass", kind="silk"):
    """pleated ribbon rosette facing +x; colours from the middle outwards"""
    n = pleats * 4
    R_ = [.12, .34, .36, .66, .68, .98, 1.0] if len(colors) > 2 else [.12, .5, .53, .98, 1.0] if len(colors) == 2 else [.12, .5, .98, 1.0]
    own_ = [0, 0, 1, 1, 2, 2] if len(colors) > 2 else [0, 0, 1, 1] if len(colors) == 2 else [0, 0, 0]
    a = angles(n)
    z = (np.abs((a * pleats / 2 / PI) % 1 - .5) * 4 - 1)
    rows = [np.stack([.10 * r + z * .05 * r * min(1, q * 1.6) - .06 * r * q * q, np.cos(a) * r * (q + (.012 * z if q > .9 else 0)), np.sin(a) * r * (q + (.012 * z if q > .9 else 0))], 1) for q in R_]
    rows.append(np.stack([0 * a - .05, np.cos(a) * r * .96, np.sin(a) * r * .96], 1))
    p = sheet(np.stack(rows)[::-1], [stuff(c, kind, .2) for c in colors], rowmat=([own_[-1]] + own_[::-1]))
    if button:
        p = p + knob(r * .2, button).move(.12 * r, 0, 0)
    return p


def knob(r=.6, mt="brass", h=.45, seg=16):
    """domed button facing +x"""
    return lathe([(r * .9, -.05), (r, .04), (r * .96, r * h * .35), (r * .7, r * h * .8), (r * .35, r * h), (0, r * h * 1.05)], seg, stuff(mt, "paint"), "x")


def pompon(r=2.6, color="red", flat=1.0, n=900, seed=0):
    """woollen ball (flat < 1: lens facing x) round the origin; color may be two: lower,upper half"""
    rng = np.random.default_rng(seed)
    cs = [hexof(c) for c in (color.split(",") if isinstance(color, str) else color)]
    out = []
    i = np.arange(int(n)) + .5                                  # even spread over the ball
    z = 1 - 2 * i / n
    q = np.stack([np.sqrt(1 - z * z) * np.cos(i * 2.39996), np.sqrt(1 - z * z) * np.sin(i * 2.39996), z], 1)
    for k, c in enumerate(cs):
        w = q[(q[:, 2] >= 0) == (k == 1)] if len(cs) > 1 else q
        m = unit(w * (1 / flat, 1, 1))
        s = unit(np.cross(m, rng.normal(0, 1, w.shape)))
        out.append(strands(w * r * .7 * (flat, 1, 1), unit(m + rng.normal(0, .12, w.shape)), s, r * .32 * rng.uniform(.88, 1.06, len(w)), r * .062, 0, 1, own("pelt", c, rough=.95), rng.uniform(.75, 1.2, len(w)), .4, 0))
        b = ball(r * .82, own("pelt", c, rough=.95), 20).scale((flat, 1, 1))
        b.at["tint"] = np.full((len(b.v), 3), -.35)
        out.append(b.keep((b.centers()[:, 2] >= 0) == (k == 1)) if len(cs) > 1 else b)
    return join(out)


# ---- feathers
def zones(colors):
    """"red" -> [(red, 1)]; "red:.4,white" or [("red", .4), "white"] -> colours from the root to the tip with the place (0-1) where each ends"""
    q = colors.split(",") if isinstance(colors, str) else list(colors)
    out = []
    for i, c in enumerate(q):
        c, e = (c.split(":") if isinstance(c, str) and ":" in c else c if isinstance(c, (tuple, list)) else (c, None))
        out.append((hexof(c), float(e) if e is not None else (i + 1) / len(q)))
    out[-1] = (out[-1][0], 2.0)
    return out


def paint_zones(u, colors, fn):
    """calls fn(mask, colour) for the pieces lying in each colour zone"""
    lo, out = -1.0, []
    for c, e in zones(colors):
        m = (u > lo) & (u <= e)
        if m.any():
            out.append(fn(m, c))
        lo = e
    return out


def hackle(l=18.0, r=2.0, colors="white", n=None, seed=0, up=1.5, lean=0.0, shape="even", detail=1.0):
    """stiff plume of small feathers standing on the origin (z up): shape even, cone (pointed), bush (wide at the top), lean = cm the tip bends forward"""
    rng = np.random.default_rng(seed)
    n = int((n or 80 * l) * detail)
    t = (np.arange(n) + rng.random(n)) / n
    a = np.arange(n) * 2.39996 + rng.normal(0, .3, n)
    R_ = r * {"even": lambda t: np.interp(t, (0, .10, .5, .9, 1), (.55, .9, 1, .98, .75)), "cone": lambda t: np.interp(t, (0, .15, .6, 1), (.6, 1, .85, .25)), "bush": lambda t: np.interp(t, (0, .3, .8, 1), (.4, .6, 1.15, .9))}[shape](t)
    o = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    ln = np.maximum(R_ * 1.5, .8) * rng.uniform(.85, 1.12, n)
    z = t * (l - r * 1.3)
    root = np.stack([0 * t, 0 * t, z], 1) + o * R_[:, None] * .35
    lock = noise(np.stack([a % (2 * PI) * r, z], 1), r * .55, seed)
    d = unit(o * (1 - .55 * t[:, None] ** 5) + np.array([0, 0, 1.0]) * up + lock[:, None] * o * .22)
    side = unit(np.stack([-np.sin(a), np.cos(a), 0 * a], 1) + rng.normal(0, .25, (n, 3)))
    tone = rng.uniform(.82, 1.12, n) * (1 + .28 * lock)
    out = paint_zones(t, colors, lambda m, c: strands(root[m], d[m], side[m], ln[m], r * .062 * rng.uniform(.7, 1.4, m.sum()), np.array([0, 0, .22]) - o[m] * .16, 2, own("pelt", c, rough=.85), tone[m], .5, .5))
    p = join(out + [tube(np.array([(0, 0, -1.5), (0, 0, l * .5), (0, 0, l * .8)]), r * .3, 6, own("pelt", zones(colors)[0][0]))])
    return p.bend(lambda v: v + np.stack([lean * np.clip(v[:, 2] / l, 0, 1.2) ** 2, 0 * v[:, 0], 0 * v[:, 0]], 1)) if lean else p


def fall(l=22.0, r=1.2, colors="black", n=420, seed=0, spread=.55, rise=.5, seg=7, width=.16, detail=1.0, wave=.4, over=None):
    """hair or cock feathers springing from the origin and falling all round; over = (Skin, place of the origin on it): lies on that dome"""
    rng = np.random.default_rng(seed)
    n = int(n * detail)
    a = rng.random(n) * 2 * PI
    o = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    k = np.sqrt(rng.random(n))[:, None]
    t = np.linspace(0, 1, seg + 1)[None, :, None]
    ln = l * rng.uniform(.75, 1.05, n)[:, None, None]
    out = o[:, None] * (spread * k)[:, None] * (1 - (1 - t) ** 2.2) * ln * .42
    z = (rise * 1.1 * t - (1 + rise * 1.1 - .25 * k[:, None]) * t ** 1.8) * ln
    C = o[:, None] * r * .3 * k[:, None] + out + z * np.array([0, 0, 1.0])
    C = C + np.stack([noise(np.c_[a * 3 + t[0, i], ln[:, 0, 0]], 1.0, seed) for i in range(seg + 1)], 1)[..., None] * np.stack([-np.sin(a), np.cos(a), 0 * a], 1)[:, None] * t * wave * 2
    if over:
        b, o0 = over
        Q = C + np.asarray(o0, float)
        w = b.at(np.degrees(np.arctan2(Q[..., 1], Q[..., 0])), Q[..., 2], .25 + .9 * rng.random((n, 1)))[0]
        rq, rw = np.hypot(Q[..., 0], Q[..., 1]), np.hypot(w[..., 0], w[..., 1])
        k = np.where(Q[..., 2] < b.P[..., 2].max() + .2, np.maximum(rw / np.maximum(rq, .3), 1), 1)
        k = np.maximum.accumulate(k * rq, 1) / np.maximum(rq, .3)
        C = np.concatenate([Q[..., :2] * k[..., None], Q[..., 2:]], -1) - np.asarray(o0, float)
    S = np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
    return join(paint_zones(rng.random(n), colors, lambda m, c: blades(C[m], S[m], width * rng.uniform(.6, 1.3, m.sum()), own("pelt", c, rough=.42), rng.uniform(.7, 1.3, m.sum()), .5, .75)))


def ostrich(P, w=5.0, color="white", tip=None, n=150, seed=0, up=(0, 0, 1), curl=1.0, detail=1.0):
    """ostrich feather along the quill points P (cm): long soft barbs on both sides that curl away from up, w = their length"""
    from .core import frames
    rng = np.random.default_rng(seed)
    up = np.asarray(up, float)
    up = path(up, 48) if up.ndim == 2 else up
    P = path(P, 48)
    T, S, M = frames(P, up)
    n = int(n * detail)
    out = []
    t = np.linspace(0, 1, 6)[None, :, None]
    for lay in (0, 1, 2):
        for sg in (-1, 1):
            u = np.clip((np.arange(n) + rng.random(n)) / n, .04, .998)
            x = u * (len(P) - 1)
            i = np.minimum(x.astype(int), len(P) - 2)
            f = (x - i)[:, None]
            at = lambda A: unit(A[i] * (1 - f) + A[i + 1] * f)
            q = P[i] * (1 - f) + P[i + 1] * f
            lock = np.repeat(rng.normal(0, 1, (n // 5 + 1, 3)), 5, 0)[:n]              # neighbours hang together in small wisps
            l = w * (.30 + .70 * smooth(u, 0, .35)) * (1 - .25 * smooth(u, .85, 1)) * (.80 + .16 * lay * .5 + .10 * lock[:, 0]) * rng.uniform(.88, 1.06, n)
            b = np.radians(34 + 46 * u ** 4 + 5 * lock[:, 1] + rng.normal(0, 4, n))[:, None]
            d = unit(at(S) * sg * np.cos(b) + at(T) * np.sin(b) + at(M) * (.42 - .34 * lay + .08 * lock[:, 2:3]))
            k = (curl * (.75 + .25 * lock[:, 2]) * rng.uniform(.85, 1.15, n))[:, None]
            C = q[:, None] + (d[:, None] * t + (-at(M) * k * .55 - np.array([0, 0, .30]) * k)[:, None] * t ** 2.4 + (at(T) * .25 - d * .22 * k)[:, None] * t ** 3) * l[:, None, None]
            side = unit(np.cross(d, at(M)) + rng.normal(0, .3, (n, 3)))
            tone = rng.uniform(.80, 1.12, n) * (.82 + .09 * lay)
            out += paint_zones(u, color if not tip else [(color, .72), tip], lambda m, c: blades(C[m], side[m], w * .030 * rng.uniform(.7, 1.3, m.sum()), own("pelt", c, rough=.95), tone[m], .8, .5))
    return join(out + [tube(P, np.linspace(w * .03, w * .01, len(P)), 5, own("pelt", zones(color)[0][0], rough=.6))])


def quill(P, w=2.6, color="#6b4a2e", tip=None, bars=None, up=(0, 0, 1), seed=0, ragged=.5, start=.18):
    """stiff bird feather along the points P: eagle, hawk, pheasant, turkey"""
    from .core import frames
    rng = np.random.default_rng(seed)
    P = path(P, 40)
    T, S, M = frames(P, up)
    u = np.linspace(0, 1, 40)
    g = smooth(u, start, start + .16) * np.sqrt(np.clip(1 - ((u - .45) / .56).clip(0, 1) ** 3.2, 0, 1))
    rows = []
    for y, k, h in ((-1, .40, .10), (-.62, .27, .16), (-.12, .05, .02), (.12, .05, .02), (.62, .36, .16), (1, .60, .10)):
        e = k * w * g * (1 + (rng.normal(0, .06, 40) + (rng.random(40) < .10) * -.25) * ragged * (abs(y) == 1)) + .02 * np.sign(y)
        rows.append(P + S * (np.sign(y) * e)[:, None] + M * (h * w * .5 * g)[:, None])
    uv = np.stack(np.meshgrid((-1, -.62, -.12, .12, .62, 1), u, indexing="ij")[::-1], -1)
    m = "feather %s%s%s" % (hexof(color), " tip=%s" % hexof(tip) if tip else "", " bars=%s" % hexof(bars) if bars else "")
    return grid(np.stack(rows), mat=m, uv=uv) + tube(P, np.linspace(w * .045, w * .012, 40), 5, "bone")


# ---------------------------------------------------------------- finishing
def warp(P, fit):
    """follows the proportions of the head: width, depth (and length for the chin)"""
    P = np.array(P, float)
    P[:, 1] *= fit[0]
    P[:, 0] *= 1 + (fit[1] - 1) * smooth(-P[:, 0], 0, 5)
    if len(fit) > 2:
        P[:, 2] *= 1 + (fit[2] - 1) * smooth(-P[:, 2], 0, 4)
    return P


FLAT = ("feather", "picture")                                   # materials whose uv runs from 0 to 1


def finish(p, fit=(1, 1), clear=.12):
    """head cm -> units in the rest pose, on the bone Head"""
    p = p.copy()
    p.v = warp(p.v, fit)
    keep = np.isin(p.mi, [i for i, m in enumerate(p.mats) if m.split()[0] in FLAT])
    p.uv = np.where(np.repeat(keep, np.diff(p.fs))[:, None], p.uv, p.uv * CM)
    p.v = hd.place(p.v)
    return p.skin("Head")


# ---------------------------------------------------------------- the catalogue
HATS = {}


class O(dict):
    """options of one hat; o.x is None when x was not given"""
    __getattr__ = dict.get

    def sit(o, front, back, roll=0.0, yaw=0.0, gap=.6, n=N):
        s = Seat(o.get("front", front), o.get("back", back), o.get("roll", roll), o.get("yaw", yaw), gap, n)
        o["seat"] = s
        return s


def hat(name, **base):
    def deco(fn):
        HATS[name] = (fn, base)
        return fn
    return deco


def also(name, of, **kw):
    fn, base = HATS[of]
    HATS[name] = (fn, {**base, **kw})


def find(name):
    if name in HATS:
        return name
    w = name.lower().replace("-", " ").replace("_", " ").split()
    hit = [k for k in HATS if all(any(p.startswith(x) for p in k.replace("-", " ").split()) for x in w)]
    if not hit:
        raise KeyError("no hat '%s'. Known: %s" % (name, ", ".join(HATS)))
    return hit[0]


def make(name, color=None, trim=None, badge=None, plume=None, wear=None, fit=(1, 1), **kw):
    """-> (part in units in the rest pose on the bone Head, cover = heights (head cm) above which hair is hidden)"""
    key = find(name)
    fn, base = HATS[key]
    o = O({"wear": .3, "detail": 1.0, "seed": sum(map(ord, key)), "late": [], **base})
    o.update({k: v for k, v in dict(color=color, trim=trim, badge=badge, plume=plume, wear=wear).items() if v is not None})
    o.update(kw)
    p = join(fn(o))
    p = join([o["seat"].put(p)] + o["late"])
    return finish(p, fit), o["cover"]


def cover(o, front=0.0, side=0.0, back=0.0):
    """remembers how far down the hat hides the hair, given in the hat's frame"""
    s = o["seat"]
    P = s.put([(s.f, 0, front), (0, s.s, side), (-s.b, 0, back)])
    o["cover"] = dict(front=round(float(P[0, 2]), 2), side=round(float(P[1, 2]), 2), back=round(float(P[2, 2]), 2))


# ---------------------------------------------------------------- brims, peaks, straps
def brim(r0, w, slope=0.0, turn=0.0, curl=0.0, bend=(.04, .3), roll=(.6, 1.0), n=N, steps=16, z0=0.0):
    """rows of a brim from its edge to the root at radius r0: slope = degrees down (-) or up, turn = degrees it is folded up near the root, curl = degrees it rolls up towards the edge"""
    n = count(n, r0, w, slope)
    r0, w, slope, turn, curl = (vals(x, n) for x in (r0, w, slope, turn, curl))
    u = np.linspace(0, 1, steps + 1)
    m = (u[1:] + u[:-1]) / 2
    f = np.radians(slope[None] + turn[None] * smooth(m, *bend)[:, None] + curl[None] * smooth(m, *roll)[:, None])
    r = np.concatenate([r0[None], r0 + np.cumsum(np.cos(f) * w / steps, 0)])
    z = np.concatenate([0 * r0[None], np.cumsum(np.sin(f) * w / steps, 0)]) + vals(z0, n)
    a = angles(n)
    return np.stack([r * np.cos(a), r * np.sin(a), z], -1)[::-1]


def binding(P, t, w=1.2, mt="silk", out=.05):
    """ribbon or lace folded over the edge of a brim; P = outer side (rows from the edge), t = thickness of the brim, w = visible width"""
    L = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)])
    Nn = normals(P)
    q = np.array([0, .33, .66, .97, 1.0]) * w
    rows = []
    for x in q:
        i = np.clip((L < x).sum(0) - 1, 0, len(P) - 2)
        k = np.arange(P.shape[1])
        f = np.clip((x - L[i, k]) / np.maximum(L[i + 1, k] - L[i, k], 1e-9), 0, 1)[:, None]
        h = out if x < w else -.03
        rows.append((P[i, k] * (1 - f) + P[i + 1, k] * f, unit(Nn[i, k] * (1 - f) + Nn[i + 1, k] * f), h))
    e = unit(rows[0][0] - rows[1][0])
    top, low = [p + m * h for p, m, h in rows], [p - m * (t + h) for p, m, h in rows]
    mid = (top[0] + low[0]) / 2
    arc = [mid + (low[0] - mid) * .72 + e * (t / 2 + out) * .75, mid + e * (t / 2 + out) * 1.08, mid + (top[0] - mid) * .72 + e * (t / 2 + out) * .75]
    return sheet(np.stack(low[::-1] + arc + top), mt)


def slab(P, t=.2, mats=("leather", None), r=.35):
    """solid piece of thickness t under an open patch of points P (rows, columns), edges rounded"""
    P = np.asarray(P, float)
    m, c = P.shape[:2]
    Nn = normals(P, wrap=False)
    B = P - Nn * t
    b = np.concatenate([np.arange(c), np.arange(1, m) * c + c - 1, np.arange(c - 2, -1, -1) + (m - 1) * c, np.arange(m - 2, 0, -1) * c])
    X, Y = P.reshape(-1, 3), B.reshape(-1, 3)
    e, y = X[b], Y[b]
    ctr = np.roll(e, 1, 0) - np.roll(e, -1, 0)
    o = unit(np.cross(Nn.reshape(-1, 3)[b], ctr)) * t * r
    a, z = grid(P, mat=mats[0]), grid(B, mat=mats[-1] or mats[0], flip=True)
    rim = grid(np.stack([y, y * .75 + e * .25 + o, e * .75 + y * .25 + o, e]), wrap=True, mat=mats[0])
    p = a + z + rim
    return p.weld(2e-4)


def peak(r, w=5.5, half=62.0, drop=28.0, z0=0.0, spread=.45, t=.22, sag=0.0, mt="leather #100f10 rough=.28", under=None, trim=None, back=False, power=2.4, cols=25, trimw=.45):
    """visor sewn to a band of radius r (one value per column) between the angles -half and half: w wide, drop degrees down, sag = more slope at the edge, spread 0 straight ahead .. 1 radial"""
    n = len(r)
    s = np.linspace(-1, 1, cols)
    a = s * half + (180 if back else 0)
    q = np.interp(a % 360, np.arange(n + 1) * 360 / n, np.append(r, r[0]))
    A = np.radians(a)
    root = np.stack([q * np.cos(A), q * np.sin(A), keyed(np.abs(s) * 90, dict(zip((0, 90), z0))) if isinstance(z0, tuple) else np.full(cols, float(z0))], 1)
    d = np.radians(s * half * spread + (180 if back else 0))
    g = w * (1 - np.abs(s) ** power) ** (1 / 1.35) + .05
    rows = []
    x, z = np.zeros(cols), np.zeros(cols)
    m = 7
    for i in range(m + 1):
        if i:
            f = np.radians(drop + sag * (i - .5) / m)
            x, z = x + np.cos(f) * g / m, z - np.sin(f) * g / m
        rows.append(root + np.stack([np.cos(d) * x, np.sin(d) * x, z], 1))
    P = np.stack(rows[::-1])
    P = np.concatenate([P, root[None] - np.stack([np.cos(A), np.sin(A), 0 * A], 1) * .5 + (0, 0, .15)])
    out = [slab(P, t, (mt, under or mt))]
    if trim:
        e = P[0]
        nn = normals(P, False)[0]
        out.append(sweep(e - nn * t / 2, ring(10, 1, k=3) * (trimw / 2, t / 2 + .06), stuff(trim, "brass"), up=nn))
    return join(out)


def strip(P, up, w=1.5, t=.16, mt="leather", closed=False, taper=None):
    """flat strap along points P lying on a surface with the normals up"""
    P, up = np.asarray(P, float), np.asarray(up, float)
    o = ring(8, 1.0, k=6, a0=PI / 8) * (w / 2, t / 2)
    return sweep(P + up * t / 2, o, mt, up=up, closed=closed, scale=taper)


def grade(P, key=(), e=.3):
    return unit(np.stack([flesh(P + np.eye(3)[i] * e, key) - flesh(P - np.eye(3)[i] * e, key) for i in range(3)], 1))


CHIN = dict(chin=(9.6, -8.2), under=(6.4, -10.4), throat=(3.6, -10.6), lip=(10.6, -6.6))


def loop(p0, chin="under", off=.15, n=48, key=()):
    """tight line in head cm from the point p0 on the left over cheek and chin to its mirror image, with the normals; chin: name in CHIN or (x, z)"""
    p0 = np.asarray(p0, float)
    c = CHIN.get(chin, chin) if isinstance(chin, str) else chin
    m, c = p0 * (1, 0, 1), np.array([c[0], 0, c[1]], float)
    dn = c - m
    L = np.linalg.norm(dn)
    dn /= L
    o = m + dn * L * .45
    q = np.linspace(-.55, PI + .55, 91)
    r = ray(o, np.cos(q)[:, None] * (0, 1, 0) + np.sin(q)[:, None] * dn, off, key=key)
    X = np.stack([r * np.cos(q), r * np.sin(q) + L * .45], 1)
    X = np.concatenate([[(p0[1], 0)], X[X[:, 1] > .4], [(-p0[1], 0)]])
    H = X[np.lexsort((X[:, 1], X[:, 0]))]                       # convex hull, far side
    hull = []
    for p in H:
        while len(hull) > 1 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) >= (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]):
            hull.pop()
        hull.append(p)
    hull = np.array(hull)[::-1]
    i, j = np.argmin(np.abs(hull - (p0[1], 0)).sum(1)), np.argmin(np.abs(hull - (-p0[1], 0)).sum(1))
    hull = hull[min(i, j):max(i, j) + 1]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(hull, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    Y = np.stack([np.interp(t, s, hull[:, k]) for k in (0, 1)], 1)
    for _ in range(3):
        Y[1:-1] = Y[1:-1] * .5 + (Y[:-2] + Y[2:]) * .25
    P = m + Y[:, :1] * (0, 1, 0) + Y[:, 1:] * dn
    return P, grade(P, key)


def buckle(w=2.0, h=1.5, mt="brass", r=.12):
    """frame with a tongue, facing +x, the strap runs along z"""
    P = np.array([(0, y * w / 2, z * h / 2) for y, z in ((1, .8), (.85, 1), (-.85, 1), (-1, .8), (-1, -.8), (-.85, -1), (.85, -1), (1, -.8))])
    m = stuff(mt, "paint")
    return tube(path(P, 24, closed=True), r, 6, m, closed=True) + tube(np.array([(0, -w * .5, 0), (0, w * .5, 0)]), r * .8, 6, m) + tube(np.array([(.06, 0, 0), (.12, 0, h * .3), (.08, 0, h * .56)]), r * .7, 6, m)


def chinstrap(o, p0, chin="under", w=1.4, t=.16, mt="leather #3a2415", buck=None, off=.12, side=1):
    """leather strap on the face, p0 = where it leaves the hat on the left (hat frame)"""
    s = o["seat"]
    P, up = loop(s.put([p0])[0], chin, off)
    out = [strip(P, up, w, t, mt)]
    if buck:
        i = int(len(P) * (.27 if side > 0 else .73))
        f = facing(up[i], P[i + 1] - P[i - 1])[0]
        b = buckle(w * 1.35, w * 1.1, buck)
        b.v = b.v @ f.T + P[i] + up[i] * (t + .05)
        out.append(b)
    o["late"] += out


def scales(o, p0, chin="under", w=(2.3, 1.2), mt="brass", boss="brass", count=15, off=.25, tie="black"):
    """chin scales: overlapping plates on a leather strap, from a boss at p0 (hat frame, left side)"""
    s = o["seat"]
    P, up = loop(s.put([p0])[0], chin, off, 90)
    out = [strip(P, up, w[1] * .8, .12, "leather #17120f")]
    half = len(P) // 2
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1).mean()
    y = np.linspace(-1, 1, 9)
    k = min(count, int(half * seg * .93 / .95))
    for sgn in (1, -1):
        for i in range(k):
            x = i * .95 / seg
            j = x if sgn > 0 else len(P) - 1 - x
            i0 = int(min(max(j, 0), len(P) - 2))
            f = j - i0
            c, u = P[i0] * (1 - f) + P[i0 + 1] * f, unit(up[i0] * (1 - f) + up[i0 + 1] * f)
            d = unit(P[min(i0 + 1, len(P) - 1)] - P[max(i0 - 1, 0)]) * sgn
            ww = w[0] + (w[1] - w[0]) * i / max(k - 1, 1)
            b = np.cross(u, d)
            rows = []
            for q, h in ((-.15, .16), (.5, .24), (.8 + 0 * y, .27), (1, .2)):
                q = q * (1 - .28 * y ** 2) if np.ndim(q) or q == 1 else q
                rows.append(c + d * (np.asarray(q) * 1.25 * np.ones(9))[:, None] + b * (y * ww / 2)[:, None] + u * ((h - .10 * y ** 4) * np.ones(9))[:, None])
            g = np.stack(rows) if sgn > 0 else np.stack(rows)
            out.append(slab(g[:, ::-1], .07, (stuff(mt, "paint"),)))
    if boss:
        for sgn in (1, -1):
            j = 0 if sgn > 0 else -1
            b = knob(w[0] * .62, boss, .35, 20) + knob(w[0] * .34, boss, .6, 12).move(w[0] * .16, 0, 0)
            b.v = b.v @ facing(up[j])[0].T + P[j] + up[j] * .2
            out.append(b)
    if tie:                                                     # knot under the chin
        i = half
        f = facing(up[i], (1, 0, 0))[0]
        q = bow(2.6, tie)
        q.v = q.v @ f.T + P[i] + up[i] * .25
        out.append(q)
    o["late"] += out


def bow(w=5.0, mt="black", tails=1.0, t=.07):
    """small ribbon bow facing +x"""
    m = own("galon", mt, step=.02)
    out = [ball(w * .11, m, 10, (.7, 1, 1.1)).move(w * .03, 0, 0)]
    for s in (-1, 1):
        L = path(np.array([(0, 0, 0), (w * .16, s * w * .25, w * .10), (w * .10, s * w * .5, w * .02), (.02, s * w * .28, -w * .07), (0, 0, 0)]), 16)
        out.append(sweep(L, ring(6, 1, k=5) * (w * .09, t / 2), m, up=(0, .001, 1.0) + 0 * L))
        T = path(np.array([(0, 0, 0), (w * .05, s * w * .14, -w * .22 * tails), (.02, s * w * .22, -w * .5 * tails)]), 8)
        out.append(sweep(T, ring(6, 1, k=5) * (w * .08, t / 2), m, up=(1.0, 0, 0) + 0 * T))
    return join(out)


def sweat(b, t=.3, h=3.0, mt="leather #6b4a30 rough=.55", z0=.06):
    """leather sweat band inside the lower edge of the crown b (Skin) of thickness t, with a line of stitches"""
    a = np.degrees(angles(b.n))
    z = b.P[0, :, 2] + z0
    P = np.stack([b.at(a, z + h * f, -t - .01)[0] for f in (0, .4, .8, 1)])
    q, w = P[0] * .9 + P[1] * .1, normals(P)[0]
    return shell(P, .1, (mt, mt, mt), 1) + stitches(np.append(q, q[:1], 0) - w[0] * 0 - np.append(w, w[:1], 0) * .1, -np.append(w, w[:1], 0), .5, .3, .035)


def stitches(P, up, step=.42, l=.26, r=.035, mt="linen #b9ac90"):
    """thread stitches along a line on a surface"""
    P, up = np.asarray(P, float), np.asarray(up, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.arange(step / 2, s[-1], step)
    Q = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
    U = unit(np.stack([np.interp(t, s, up[:, k]) for k in range(3)], 1))
    D = unit(np.stack([np.interp(t + .05, s, P[:, k]) - np.interp(t - .05, s, P[:, k]) for k in range(3)], 1))
    p = Part([(0, 0, -l / 2), (0, -r, 0), (r * 1.1, 0, 0), (0, r, 0), (0, 0, l / 2)], [(0, 2, 1), (0, 3, 2), (1, 2, 4), (2, 3, 4)], mat=mt)
    M = np.stack([U, np.cross(D, U), D], 2)
    return stamp(p, Q, M)


# ================================================================ hats with a brim
def crown(r, H, top=.88, shoulder=2.6, dome=.6, belly=0.0):
    """rows of a hat crown from its root (radius r, one value per column) to the top; top = how much narrower it is there, belly = bulge half way"""
    q = top * (r * .6 + r.mean() * .4)
    h = H - shoulder
    return [po(r, 0), po(r * .55 + q * .45 + belly, h * .5), po(q + shoulder * .04, h), po(q - shoulder * .28, H - shoulder * .3), po(q - shoulder * .85, H + dome * .1), po(q * .42, H + dome * .75), po(0 * r, H + dome)]


def dent(P, kind, H, k=1.0, seed=0):
    """presses a crown (rows of points) into shape: crease (fore and aft), pinch (at the front), montana (four dents), bash, round"""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    a, r = np.degrees(np.arctan2(y, x)), np.hypot(x, y)
    q = np.ones_like(r)
    dz = np.zeros_like(r)
    if "crease" in kind:
        dz -= k * 2.7 * bell(y, 2.3) * smooth(z, H * .72, H * .97) * smooth(x, -9, -5)
    if "pinch" in kind:
        q -= k * .20 * bell(np.abs(a) - 40, 21) * smooth(z, H * .3, H * .8)
    if "montana" in kind:
        d = bell((np.abs(a) % 90) - 45, 23)
        q -= k * .34 * d * smooth(z, H * .30, H * .80) * smooth(r, .8, 3.5)
        q -= k * .06 * smooth(z, H * .4, H)
        dz -= k * 1.9 * d * smooth(z, H * .72, H) * smooth(r, .3, 3)
    if "pork" in kind:
        dz -= k * 1.5 * smooth(r, 7.2, 5.6) * smooth(r, 2.8, 4.4) * smooth(z, H * .8, H)
    if "bash" in kind:
        n = noise(P, 5.5, seed, 1)
        q += k * .07 * n * smooth(z, 1, H * .6)
        dz += k * 1.0 * noise(P, 4.5, seed + 1, 1) * smooth(z, H * .6, H)
    return np.stack([x * q, y * q, z + dz], -1)


def ribbon(b, z0=.1, z1=3.4, mt="black", kind="ribbon", side=90, wear=.3, seed=0):
    """what goes round a crown (Skin b): ribbon with a flat bow, cord, cords (US hat cord with acorns), roll (twisted cloth), puggaree (pleated cloth), belt (with buckle), rope"""
    a = np.arange(0, 360, 5.0)
    if kind in ("ribbon", "belt"):
        m = own("galon", mt, step=.02, wear=round(wear, 2)) if kind == "ribbon" and hexof(mt)[0] == "#" else stuff(mt, "leather", wear)
        out = [b.band(z0, z1, .09 if kind == "ribbon" else .16, m, 3)]
        h = z1 - z0
        if kind == "ribbon":
            y = np.linspace(-1, 1, 11)
            for sg in (-1, 1):                                  # flat bow
                g = np.stack([np.stack([.14 + .16 * (1 - q * q) + 0 * y, sg * (.35 + (h * .62 + .5) * (y + 1) / 2), (z0 + z1) / 2 + q * h * .5 * (.55 + .45 * np.abs((y + 1) / 2) ** .7)], 1) for q in np.linspace(-1, 1, 7)])
                out.append(b.lay(slab(g[:, ::-1] if sg < 0 else g, .07, (m,)).move(0, 0, -(z0 + z1) / 2), side, (z0 + z1) / 2))
            out.append(b.lay(box(.35, .9, h * .8, m, .1).move(.2, 0, 0), side, (z0 + z1) / 2))
        else:
            q = buckle(h * 1.35, h * 1.1, "brass", .16)
            out.append(b.lay(q.move(.28, 0, 0), side, (z0 + z1) / 2))
        return join(out)
    if kind in ("cord", "rope", "cords"):
        m = stuff(mt, "wool", wear) if mt not in ("gold", "silver") else lace(mt)
        out = []
        for i in range(1 if kind == "rope" else 2):
            P = b.at(np.append(a, 0), z0 + .3 + i * .52 + 0 * np.append(a, 0), .24)[0]
            out.append(cord(P, .26 if kind != "rope" else .4, m, n=150))
        if kind == "cords":                                     # knot and two acorns in front
            for sg, l in ((1, 4.6), (-1, 5.4)):
                A = sg * np.linspace(1, 16 + l, 8)
                P, w = b.at(A, np.array([.6, .7, .6, .35, .05, -.15, -.25, -.3]) + z0, .28)
                P = P + np.linspace(0, 1, 8)[:, None] ** 2 * unit(P * (1, 1, 0)) * 1.6 + (0, 0, .35)
                out.append(cord(P, .2, m, n=40))
                f = facing(P[-1] - P[-2])[0]
                ac = lathe([(.05, -.1), (.42, 0), (.5, .3), (.44, .6), (.5, .7), (.46, 1.2), (.3, 1.6), (.08, 1.8)], 14, m, "x")
                ac.v = ac.v @ f.T + P[-1]
                out.append(ac)
            out.append(b.stick(ball(.5, m, 12, (.8, 1.2, 1)), 0, .6 + z0, .3))
        return join(out)
    if kind == "roll":
        m = stuff(mt, "linen", wear)
        n = noise(np.stack([np.cos(np.radians(a)) * 9, np.sin(np.radians(a)) * 9, 0 * a], 1), 4, seed)
        return b.band(z0, z1, .15, m, 9, puff=(z1 - z0) * .36, fold=lambda A, f: .16 * np.sin(np.radians(A) * 7 + f * 9) + .1 * np.interp(A, np.append(a, 360), np.append(n, n[0])))
    m = stuff(mt, "cotton", wear)                               # puggaree: overlapping pleats
    k = 5
    return b.band(z0, z1, .16, m, 24, fold=lambda A, f: .02 + .24 * ((f * k + .12 * np.sin(np.radians(A) * 2 + 1)) % 1) ** .7 + .05 * np.sin(np.radians(A) * 5 + f * 6))


def feathers(kind, b, o, side=88.0):
    """plumes stuck in a hat band. b: Skin of the crown"""
    H, r = b.P[..., 2].max(), b.P[0, :, :2]
    r0 = np.linalg.norm(r, axis=1).mean()
    out = []
    sg = 1 if side >= 0 else -1
    pol = lambda a, r, z: (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)
    cs = kind if isinstance(kind, (list, tuple)) else kind.split("+")
    for i, c in enumerate(cs):
        w = c.split()
        c = w[-1]
        if w[0] in ("eagle", "pheasant", "cock", "hawk", "turkey", "heron"):
            S = dict(eagle=(23, 3.4, "#3d2c20", dict(tip=None)), pheasant=(34, 2.2, "#8a5a30", dict(bars="#2b1a10")), cock=(17, 2.2, "#1c2420", {}), hawk=(15, 2.2, "#8a7257", dict(bars="#3a2a1c")), turkey=(24, 3.6, "#4a3a2c", dict(bars="#c9b89a")), heron=(17, 1.6, "#8a9096", {}))[w[0]]
            a0 = side - sg * i * 7
            P, n = b.at(a0, 1.2, .5)
            d = unit(np.array([-.35 - .12 * i, .10 * sg, 1.0]))
            L = S[0] * (1 - .12 * i)
            Q = [P + d * 0, P + d * L * .4 + n * .6, P + d * L * .75 + n * .5 + (-.03 * L, 0, 0), P + d * L + n * .2 + (-.12 * L, 0, -.02 * L)]
            out.append(quill(Q, S[1], hexof(c) if len(w) > 1 else S[2], up=n, seed=o.seed + i, start=.1, **{k: v for k, v in S[3].items() if v}))
        else:
            k = i * 8.0                                         # lies round the crown and falls over the brim behind
            a = abs(side) + np.array([0, 22, 48, 74, 98, 112]) + k * np.array([.3, .8, 1, 1.3, 1.5, 1.6])
            z = np.array([2.0, H * .62, H * .98, H * .92, H * .5, H * .12]) + i * np.array([.2, .6, .9, .2, -1, -2])
            R_ = r0 + np.array([.9, 2.0, 3.4, 6.0, 9.4, 11.4]) + i * np.array([0, .3, .5, .9, 1.2, 1.4])
            Q = np.array([pol(sg * x, y, h) for x, y, h in zip(a, R_, z)])
            out.append(ostrich(Q, 6.2 - .4 * i, c, seed=o.seed + i, up=unit(Q * (1, 1, 0)) * .75 + (0, 0, .65), detail=o.detail))
    return join(out)


@hat("felt hat", color="brown", front=6.0, back=4.0, height=11.5, top=.88, shoulder=2.8, brim=(9, 9.5, 9.5), slope=(-5, -7, -9), t=.32, band="black", bandkind="ribbon", bandh=2.6)
def broad(o):
    """crown and brim of felt, straw, leather or cloth. height top shoulder dome belly dent | brim (front, side, back cm) slope turn curl rollup | cock=(angle, spread, degrees) turned up side | wave | edge | band bandkind bandh | plume side badge cockade | stiff | vents rows (stitching)"""
    s = o.sit(6.4, 4.4, n=o.cols or 96)
    a, n = np.degrees(angles(s.n)), s.n
    r, H, t, w0 = s.r + .28 + o.t * .3, o.height, o.t, o.wear
    m = o.stuff or ("straw" if o.straw else "nap")
    c = o.color
    mt = camo(c, w0) if c in CAMO else c if c.split()[0] in mat.KINDS or c in mat.DEFINED else own("straw", c, wear=round(w0, 2)) if m == "straw" else nap(c, w0) if m == "nap" else stuff(c, m, w0) if m != "patent" else patent(c, w0)
    rim = np.stack([np.cos(np.radians(a)), np.sin(np.radians(a))], 1)
    n1, n2 = noise(rim, .62, o.seed), noise(rim, .30, o.seed + 1, 1)
    wv = (o.wave if o.wave is not None else .5) * (.6 + w0)
    slope = vals(o.slope, n) + wv * (7 * n1 + 3 * n2)
    turn, curl = vals(o.turn or 0, n), vals(o.curl or 0, n)
    if o.cock:
        for ca, sp, dg in (o.cock if isinstance(o.cock[0], (tuple, list)) else [o.cock]):
            f = bell(np.maximum(np.abs((a - ca + 180) % 360 - 180) - sp * .45, 0), sp * .62)
            turn, slope, curl = turn * (1 - f) + dg * f, slope * (1 - f * .8), curl * (1 - f)
    B = brim(r, o.brim, slope, turn, curl, bend=o.bend or (.05, .32), roll=o.rollup or (.55, 1.0), steps=14)
    C = skin(crown(r, H, o.top, o.shoulder, o.dome if o.dome is not None else .6, o.belly or 0), (3, 3, 4, 3, 4, 3))
    C = dent(C, (o.dent or "") + (" bash" if wv > .35 else ""), H, o.dentk or 1.0, o.seed)
    if o.edit:
        B, C = o.edit(B, C)
    P = np.concatenate([B, C[1:]])
    b = Skin(C)
    out = [shell(P, t, (mt, mt, mt), 3), sweat(b, t, 2.8)]
    if o.edge:
        out.append(binding(B, t, o.edgew or .55, own("galon", o.edge, step=.02) if o.edge not in ("gold", "silver") else lace(o.edge), .04))
    if o.rows:                                                  # rows of stitching on the brim
        for v in np.linspace(.06, .92, o.rows):
            i = v * (len(B) - 1)
            i0 = int(i)
            q = B[i0] * (1 - i + i0) + B[i0 + 1] * (i - i0)
            nn = normals(B)[i0]
            out.append(stitches(np.append(q, q[:1], 0), np.append(nn, nn[:1], 0), .55, .36, .03, stuff(o.thread or "#8a8468", "linen")))
    if o.loopsm:
        out.append(loops(b, .25, 2.3, stuff(o.bandc or "#5b5a3c", "canvas", w0)))
    if o.band:
        out.append(ribbon(b, .05, o.bandh, o.band, o.bandkind, o.bandside if o.bandside is not None else 90, w0, o.seed))
    if o.plume:
        out.append(feathers(o.plume, b, o, o.side or 88))
    if o.cockade:
        k = cockade(o.cockr or 2.6, o.cockade)
        ca = o.cocka if o.cocka is not None else 90
        if o.cock and o.cockon != "crown":                      # on the outside of the turned up brim
            u = Skin(B - normals(B) * t, flip=True)
            out.append(u.stick(k, ca, v=.4))
        else:
            out.append(b.stick(k, ca, o.cockz or H * .42, .05))
    if o.badge:
        g = badge(o.badge, o.badgew or 4.0)
        ba = o.badgea if o.badgea is not None else 0
        if o.badgeon == "brim":
            u = Skin(B - normals(B) * t, flip=True)
            out.append(u.stick(g, ba, v=.42, off=.02))
        else:
            out.append(b.lay(g, ba, o.badgez or H * .45, .05))
    if o.vents:
        for va in o.vents if isinstance(o.vents, (list, tuple)) else (62, 100, -62, -100):
            out.append(b.stick(lathe([(.16, -.1), (.17, .06), (.34, .1), (.42, .03), (.44, -.06)], 14, stuff(o.ventc or "park", "paint"), "x"), va, o.ventz or H * .55, .02))
    if o.strap:
        side = Skin(B)
        q = side.at(80, v=.93)[0]
        chinstrap(o, q - (0, 0, .3), o.strap if isinstance(o.strap, str) else "under", o.strapw or 1.0, .13, o.strapm or "leather #3a2415", o.buck)
    cover(o)
    return out


# ---------------------------------------------------------------- cocked hats
def loopcock(o, u, a, v=.36, r=3.0, plume_v=None):
    """cockade with its loop and button on a turned up flap; u = Skin of the flap's visible side"""
    out = []
    if o.cockade == False:
        return out
    q, w = u.at(a, v=v)
    c = cockade(r, o.cockade or ("black",))
    c.v = c.v @ facing(w)[0].T + q
    out.append(c)
    if o.loop != False:                                         # doubled lace from the cockade up to the edge
        for d in (-1.7, 1.7):
            L = u.at(np.full(11, float(a + d)), v=np.linspace(.03, v + .04, 11), off=np.interp(np.linspace(.03, v + .04, 11), (.03, v * .55, v), (.03, .22, .5)))
            out.append(strip(L[0], L[1], .65, .09, lace(o.loop or "yellow", o.wear)))
    return out


def fringe(b, z, color, up=(0, 0, 1), w=3.2, k=6, detail=1.0, seed=0, a0=0, a1=360, off=.1):
    """row of small ostrich feathers along a line of a surface (inside the brim of officers' hats)"""
    out = []
    A = np.linspace(a0, a1, k + 1)
    for i in range(k):
        a = np.linspace(A[i] - 4, A[i + 1] + 4, 8)
        P, n = b.at(a, v=z(a) if callable(z) else z, off=off)
        out.append(ostrich(P, w, color, seed=seed + i, up=n + np.asarray(up), curl=.7, n=60, detail=detail))
    return join(out)


@hat("tricorne", color="black", height=9.8, corner=124, reach=(19.5, 19, 19), dip=(4.6, 6.2, 6.2), rise=(11.4, 11.8, 11.4), at=66)
def tricorne(o):
    """height of the crown | corner (angle of the hind corners) reach dip (distance and height of the corners) rise (height of the three sides) | trim (lace) lacew | cockade at loop | plume (feather edging) | tassel"""
    s = o.sit(6.4, 4.2, yaw=8, n=120)
    n, a, t = s.n, np.degrees(angles(s.n)), .32
    H, r = o.height, s.r + .3
    felt = nap(o.color, o.wear)
    top = skin([po(r, 0), po(r + .05, H * .4), po(r * .95, H * .74), po(r * .78, H * .93), po(r * .45, H), po(0, H * 1.01)], (3, 3, 4, 4, 4))
    C = (0, o.corner, 360 - o.corner, 360)                      # three corners joined by straight sides that lean on the crown
    Rc, zc, zm = o.reach + o.reach[:1], o.dip + o.dip[:1], o.rise
    re, ze, cw = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(3):
        m = (a >= C[k] - 1e-6) & (a < C[k + 1] - 1e-6)
        x, b = np.radians(a[m] - C[k]), math.radians(C[k + 1] - C[k])
        line = math.sin(b) / (np.sin(b - x) / Rc[k] + np.sin(x) / Rc[k + 1])
        f = x / b
        g = np.sin(PI * f)
        re[m] = line + (g ** 2) * .5
        ze[m] = (zc[k] * (1 - f) + zc[k + 1] * f) * (1 - g ** 1.15) + zm[k] * g ** 1.15
        cw[m] = 1 - np.clip(g * 1.25, 0, 1) ** .7
    e = r + 1.4
    re = np.log(np.exp((re - e) * 1.6) + 1) / 1.6 + e           # not into the crown
    re = -np.log(np.exp(-(re - 18.6) * 1.2) + 1) / 1.2 + 18.6 + .2
    wob = noise(np.stack([np.cos(np.radians(a)), np.sin(np.radians(a)), 0 * a], 1), .55, o.seed) * (.35 + o.wear) * (o.wave or 1)
    rows = []
    for u in (1, .985, .94, .86, .76, .64, .5, .36, .24, .14, .06):
        p1r, p1z = r + 2.5 + cw * (re - r) * .42, -.35 - .1 * cw
        rr = (1 - u) ** 2 * r + 2 * u * (1 - u) * p1r + u * u * (re + wob * .5 * u)
        zz = 2 * u * (1 - u) * p1z + u * u * (ze + wob * .6)
        rows.append(po(rr, zz, n))
    P = np.concatenate([np.stack(rows), top])
    B = P[:len(rows)]
    out = [shell(P, t, (felt,) * 3, 3), sweat(Skin(top), t, 2.6)]
    under = Skin(B - normals(B) * t, flip=True)
    out.append(binding(B, t, o.lacew or 1.5, lace(o.trim, o.wear)) if o.trim else binding(B, t, .7, own("galon", "#131214", step=.02)))
    out += loopcock(o, under, o.at)
    if o.plume:
        out.append(fringe(Skin(B), .16, o.plume, k=7, detail=o.detail, seed=o.seed))
    if o.tassel:
        for c in C[:3]:
            out.append(tassel(3.6, .7, lace(o.tassel)).move(*(po(re, ze, n)[int(c / 360 * n) % n] + (0, 0, .2))))
    cover(o)
    return out


@hat("bicorne", color="black", height=10.5, span=24, front_h=14, back_h=17, tips=4.4, at=26)
def bicorne(o):
    """worn across; fore=1: fore and aft (cockade on the right). span (half width) front_h back_h tips (heights) | trim cockade at loop tassel plume plumel plumek pompon | feathers (edging)"""
    s = o.sit(6.0, 4.8, yaw=-90 if o.fore else 6, n=144)
    n, t = s.n, .34
    A = angles(n)
    r, H = s.r + .3, o.height
    felt = nap(o.color, o.wear)
    top = skin([po(r, 0), po(r + .05, H * .4), po(r * .95, H * .74), po(r * .78, H * .93), po(r * .45, H), po(0, H * 1.01)], (3, 3, 4, 4, 4))
    c, w = np.cos(A), np.sin(A)
    y = np.abs(w) ** 1.72 * np.sign(w)
    wob = noise(np.stack([c, w], 1), .5, o.seed) * (.25 + o.wear) * (o.wave or 1)
    hz = np.where(c > 0, o.front_h, o.back_h)
    fr = np.where(c > 0, s.f + (o.lean if o.lean is not None else 1.0), s.b + 1.6)
    E = np.stack([np.sign(c) * np.abs(c) ** 1.72 * fr + wob * .4, y * o.span, o.tips + (hz - o.tips) * (1 - np.abs(y) ** 1.9) + wob * .5], 1)
    R0 = po(r, 0)
    M = R0 + np.stack([np.sign(c) * np.abs(c) * 2.7, (E - R0)[:, 1] * .52, -.6 + 0 * c], 1)
    U = (1, .985, .94, .87, .78, .67, .54, .4, .27, .16, .07)
    B = np.stack([(1 - u) ** 2 * R0 + 2 * u * (1 - u) * M + u * u * E for u in U])
    P = np.concatenate([B, top])
    out = [shell(P, t, (felt,) * 3, 3), sweat(Skin(top), t, 2.6)]
    u = Skin(B - normals(B) * t, flip=True)
    out.append(binding(B, t, o.lacew or 1.6, lace(o.trim, o.wear)) if o.trim else binding(B, t, .8, own("galon", "#131214", step=.02)))
    at = o.at if not o.fore else o.at * .0 + 8
    out += loopcock(o, u, at, .46, o.cockr or 3.0)
    if o.ties != False:                                         # laces that hold the flaps up
        for a in (62, -62, -24):
            for d in (-1.1, 1.1):
                L = u.at(np.full(9, a + d + 0.0), v=np.linspace(.42, .93, 9), off=.03)
                out.append(strip(L[0], L[1], .35, .07, own("galon", "#1a191b", step=.02)))
    if o.feathers:
        out.append(fringe(Skin(B), .12, o.feathers, k=9, detail=o.detail, seed=o.seed, w=3.6))
    if o.tassel:
        for q in (n // 4, 3 * n // 4):
            tp = E[q] * (1, .985, 1)
            out.append(tassel(4.2, .8, lace(o.tassel)).rot("x", 20 * np.sign(tp[1])).move(*(tp + (0, 0, .1))))
    q, w_ = u.at(at, v=.05)
    if o.pompon:
        out.append(pompon(o.pomr or 2.2, o.pompon, .8, seed=o.seed).move(*(q + (-.4, 0, 1.6))))
    if o.plume:
        l = o.plumel or 22
        k = fall(l, 2.0, o.plume, seed=o.seed, detail=o.detail, n=520) if o.plumek == "fall" else hackle(l, o.plumer or 2.0, o.plume, seed=o.seed, lean=o.plumelean or 2.0, shape=o.plumek or "even", detail=o.detail)
        out.append(k.move(*(q + (-.9, 0, (l * .32 if o.plumek == "fall" else 1.5 if o.pompon else -.5)))))
    cover(o)
    return out


# ---------------------------------------------------------------- shakos
def raquette(w=4.6, h=6.0, mt="linen", r=.2):
    """flounder: flat oval of plaited cord hanging from the origin, facing +x"""
    a = np.linspace(0, 2 * PI, 24, endpoint=False)
    ov = lambda k, z=0.0: np.stack([0 * a + .06, np.sin(a) * w / 2 * k, -h / 2 + z + np.cos(a) * h / 2 * k], 1)
    out = [plait(ov(1), r * 4, mt, (1.0, 0, 0), True), plait(ov(.60), r * 3.6, mt, (1.0, 0, 0), True)]
    q = np.stack([0 * a + .02, np.sin(a) * w * .10, -h / 2 + np.cos(a) * h * .16], 1)
    return join(out + [plait(q, r * 3.4, mt, (1.0, 0, 0), True)])


def cords(o, b, color="white", z=None, sag=(8.5, 7.5), side=-90, r=.24, off=.35, tassels=2, hooks=90, drop=2.0, mt=None):
    """plaited cords round a shako or fur cap: hung from two hooks, one loop in front and one behind; on one side flounders and tassels"""
    m = mt or (lace(color) if color in ("gold", "silver") else stuff(color, "wool", .2))
    H = b.P[..., 2].max()
    z = H - 2.6 if z is None else z
    out = []
    t = np.linspace(0, 1, 17)
    for a1, sg in ((-hooks, sag[0]), (360 - hooks, sag[1])):
        if sg:
            P, w = b.at(hooks + (a1 - hooks) * t, z - sg * (1 - (2 * t - 1) ** 2) ** .85, off - r)
            out.append(plait(P, r * 3.4, m, w))
    for h in (hooks, -hooks):
        out.append(b.stick(knob(.45, "brass", .8, 10), h, z, off + .1))
    if tassels:
        p, w = b.at(side, z, off + .25)
        f = facing(w)[0]
        q = []
        for i in range(tassels):
            y = (i - (tassels - 1) / 2) * 2.6
            l = drop + i * 1.3
            q.append(cord(np.array([(0, 0, 0), (.15, y * .7, -l * .5), (.1, y, -l)]), r * .8, m, n=10))
            q.append(raquette(3.8, 5.2, m, r * .75).move(.1 + .25 * i, y, -l))
            q.append(cord(np.array([(.1 + .25 * i, y, -l - 5.2), (.1 + .25 * i, y, -l - 6.6)]), r * .8, m, n=5))
            q.append(tassel(4.6, .8, m, seed=i).move(.1 + .25 * i, y, -l - 6.5))
        q = join(q)
        q.v = q.v @ f.T + p
        out.append(q)
    return join(out)


def plaque(kind="shield", w=8.0, h=10.0, mt="brass", emblem=None, text=None, seed=0):
    """stamped plate facing +x with a raised rim, an emblem in relief and letters: stovepipe, belgic, shield, pelta (half moon), round, lozenge, arch, heart"""
    a = np.linspace(0, 2 * PI, 48, endpoint=False)
    y, z = np.sin(a), np.cos(a)
    if kind == "belgic":                                        # oval with a wavy edge
        k = 1 + .05 * np.abs(np.sin(a * 4)) ** .5
        o_ = np.stack([y * k, z * k], 1)
    elif kind == "stovepipe":                                   # tall, wider at the top, edge of scrolls
        o_ = np.stack([np.sign(y) * np.abs(y) ** .55 * (.88 + .16 * z), np.sign(z) * np.abs(z) ** .75], 1) * (1 + .035 * np.abs(np.sin(a * 6)) ** .6)[:, None]
    elif kind == "shield":
        o_ = np.stack([np.sign(y) * np.abs(y) ** .5 * np.where(z < 0, 1 - np.abs(z) ** 2.6 * .55, 1), np.sign(z) * np.abs(z) ** np.where(z > 0, .45, .9)], 1)
    elif kind == "pelta":                                       # half moon with curled horns
        t = np.linspace(-1, 1, 24)
        o_ = np.concatenate([np.stack([t * 1.0, -.95 + .9 * np.abs(t) ** 2.4 + 0 * t], 1), np.stack([t[::-1] * .86, .15 - .45 * np.cos(t * 1.4) ** 2 + .25 * np.abs(t) ** 3], 1)])
    elif kind == "lozenge":
        o_ = np.stack([np.sign(y) * np.abs(y) ** 1.6, np.sign(z) * np.abs(z) ** 1.6], 1)
    elif kind == "heart":
        o_ = np.stack([y * (1 - .35 * np.clip(-z, 0, 1) ** 2), np.sign(z) * np.abs(z) ** .8 - .12 * np.exp(-(y / .25) ** 2) * (z > 0)], 1)
    elif kind == "arch":
        o_ = np.stack([np.sign(y) * np.abs(y) ** np.where(z < 0, .3, .8), np.sign(z) * np.abs(z) ** np.where(z < 0, .3, 1.0)], 1)
    else:
        o_ = np.stack([y, z], 1)
    o_ = np.clip(o_, -1.1, 1.1) * (w / 2, h / 2)
    m = stuff(mt, "paint")
    rows = [np.c_[np.full(len(o_), x), o_ * q] for q, x in ((1, -.02), (1, .12), (.965, .19), (.925, .19), (.89, .12), (.6, .2), (.3, .26))]
    c = np.repeat([[.28, 0, o_[:, 1].mean() * .5]], len(o_), 0)
    p = sheet(np.stack(rows + [c]) if kind != "pelta" else np.stack(rows[:4]), m, flip=(o_[1, 0] - o_[0, 0]) * o_[0, 1] - (o_[1, 1] - o_[0, 1]) * o_[0, 0] < 0)
    if kind == "pelta":
        q = o_.reshape(2, -1, 2)
        p = p + slab(np.stack([np.c_[np.full(24, .14), q[0]], np.c_[np.full(24, .17), q[1][::-1]]]), .1, (m,))
    out = [p]
    if emblem:
        for e in emblem if isinstance(emblem, (list, tuple)) else [emblem]:
            e = e if isinstance(e, tuple) else (e,)
            out.append(badge(e[0], e[1] if len(e) > 1 else w * .55, m).move(.2, 0, e[2] if len(e) > 2 else 0))
    if text:
        for x in text if isinstance(text, list) else [text]:
            x = x if isinstance(x, tuple) else (x, h * .22, -h * .25)
            out.append(letters(x[0], x[1], m).move(.18, 0, x[2]))
    return join(out)


PLATES = {"belgic": lambda m: plaque("belgic", 9, 11.5, m, [("crown", 4.2, 4.6), ("regiment", 5.6, -.2)]), "stovepipe": lambda m: plaque("stovepipe", 10.5, 15, m, [("crown", 5.0, 4.3), ("lion", 3.4, -5.0)], [("GR", 3.6, -.3)]),
          "eagle 1812": lambda m: plaque("pelta", 11, 4.6, m, None, ("21", 2.0, -1.35)).move(0, 0, -3.6) + badge("eagle french", 9.0, m).move(.12, 0, 1.4), "lozenge 1806": lambda m: plaque("lozenge", 11.5, 10.5, m, [("eagle french", 6.0, 1.0)], ("85", 1.8, -2.8)),
          "grenade 1812": lambda m: badge("grenade", 4.4, m), "shield": lambda m: plaque("shield", 7.5, 9, m, [("eagle us", 6.2, .6)]), "us 1813": lambda m: plaque("arch", 9.5, 13, m, [("eagle us", 7.4, 1.6)], ("US", 2.4, -4.2)), "sunburst": lambda m: sunburst(13, 8.0, m, 44, -20, 200) + badge("eagle us", 5.4, m).move(.45, 0, 2.6),
          "condor": lambda m: plaque("round", 8.5, 8.5, m, [("condor", 6.6, .8)]), "star": lambda m: sunburst(9, 4.5, m, 32, 0, 360, 2.2) + badge("regiment", 3.2, m).move(.35, 0, 0), "cypher": lambda m: badge("crown", 3.4, m).move(0, 0, 3.0) + letters("FW", 3.6, m), "scroll": lambda m: badge("horn", 5.0, m)}


def plate_of(kind, mt="brass"):
    """plate by name (PLATES) or any badge; "belgic silver", "eagle 1812"... """
    q = kind.split()
    if len(q) > 1 and q[-1] in METALS:
        mt, kind = q[-1], " ".join(q[:-1])
    if kind.startswith("eagle 1812 "):                          # with the number of the regiment
        n = kind.split()[-1]
        return plaque("pelta", 11, 4.6, mt, None, (n, 2.0, -1.35)).move(0, 0, -3.6) + badge("eagle french", 9.0, mt).move(.12, 0, 1.4)
    return PLATES[kind](mt) if kind in PLATES else badge(kind, None, mt)


def topping(o, b, H, out, at=0.0, z=None):
    """pompon and plume standing on the edge of a tall cap at the angle at"""
    p = b.at(at, z if z is not None else H - .4, -.4)[0]
    if o.pompon:
        pr = o.pomr or 2.3
        out.append(pompon(pr, o.pompon, o.pomflat or .85, seed=o.seed).rot("z", at).move(*(p + (0, 0, pr * .82))))
        p = p + (0, 0, pr * 1.5)
    if o.plume:
        l = o.plumel or 24
        if o.plumek == "fall":
            f = fall(l, 2.0, o.plume, seed=o.seed, detail=o.detail, n=560).move(0, 0, l * .30) + tube(np.array([(0, 0, -.5), (0, 0, l * .3)]), .25, 6, "brass")
        else:
            f = hackle(l, o.plumer or 1.9, o.plume, seed=o.seed, shape=o.plumek or "even", detail=o.detail) + lathe([(.35, -1.2), (.75, -.3), (.95, .6), (.8, .7), (.3, .5)], 12, "brass")
        if o.plumelean is not None or o.plumek != "fall":
            f = f.rot("y", o.plumelean if o.plumelean is not None else 3).rot("z", at)
        out.append(f.move(*(p + (0, 0, .2))))


@hat("shako", color="black", height=18.5, top=(11.6, 11.3, 11.6), bell=.7, upper="leather", uh=2.6, lower="leather", lh=2.4, peak=(5.6, 64, 26), lid="rim", chin="scales", metal="brass")
def shako(o):
    """height, top (radius) = number or (front, side, back), bell (hollow sides) | upper uh lower lh (bands: leather, a colour, None) chevrons | peak=(width, half angle, drop) rearpeak peaktrim | lid rim, flat, saddle, dome | badge badgez badgew
    cockade cockz cocka cockr loop | pompon pomr plume plumel plumer plumek (even cone bush fall) plumea | trim (cords) sag tassels | chin scales, strap, None | cover (colour) number | wall (height of a false front)"""
    s = o.sit(4.4, 3.2, n=72)
    n = s.n
    H, r, rt = vals(o.height, n), s.r + .35, vals(o.top, n)
    lea, mt = patent(o.leather or "#0f0e10", o.wear), o.metal
    felt = o.color if o.color.split()[0] in mat.KINDS else nap(o.color, o.wear)
    z = lambda f: H * f
    P = skin([po(r, 0), po(r * .72 + rt * .28 - o.bell * .5, z(.42)), po(r * .34 + rt * .66 - o.bell * .55, z(.76)), po(rt, H)], (5, 5, 4))
    b, h0 = Skin(P), H[0]
    band = lambda c: lea if c == "leather" else nap(c[6:], o.wear) if c.startswith("cloth ") else lace(c, o.wear)
    out = [sweat(b, .3, 3)]
    if o.cover:                                                 # oilskin or linen cover, gathered at the back
        cl = patent(o.cover, .5, rough=.42) if o.cover in ("black", "oilskin") else stuff(o.cover, "linen", o.wear)
        a = angles(n)
        q = np.stack([P[i] + normals(P)[i] * ((.22 + .10 * noise(np.stack([np.cos(a) * 3, np.sin(a) * 3, 0 * a + i * .25], 1), 1.1, o.seed) + .07 * np.sin(a * 24) * smooth(i, len(P) - 4, len(P)))[:, None]) for i in range(len(P))])
        lid = [po(rt + .25, H + .3), po(rt - .6, H + .55), po(rt * .55, H + .25), po(0, H + .1)]
        q = np.concatenate([q, skin(lid, 3)])
        out.append(shell(q, .3, (cl, cl, cl), 2))
        bb = Skin(q[:len(P)])
        L, w = bb.at(np.full(14, 180.0), np.linspace(.3, H[n // 2] - .3, 14), .02)
        out.append(stitches(L, w, .8, .5, .05, "linen #2a2826"))
        if o.number:
            out.append(bb.lay(letters(o.number, 4.2, "paint %s rough=.7" % hexof(o.numberc or "white"), .3, .05), 0, h0 * .5, .02))
    else:
        out.insert(0, shell(P, .3, (felt, "leather #4a3524", felt), 2))
        dip = dict(rim=.55, flat=.1, saddle=3.4, dome=-1.0)[o.lid]
        if o.lid in ("rim", "saddle"):
            lid = skin([po(rt + .13, H - .1), po(rt + .12, H + .24), po(rt - .35, H + .32), po(rt - .75, H - .15), po(rt * .55, z(1) * 0 + H.mean() * .3 + H * .7 - dip * .8), po(0, H.mean() - dip)], (1, 2, 2, 4, 4), sharp=(2, 3))
        else:
            lid = skin([po(rt + .08, H - .1), po(rt + .06, H + .12), po(rt - .4, H + .3 - dip * .1), po(rt * .5, H.mean() + .25 - dip * .7), po(0, H.mean() + .25 - dip)], (1, 2, 4, 4), sharp=(2,))
        out.append(sheet(lid, lea if o.lidm is None else felt if o.lidm == "cloth" else stuff(o.lidm)))
        top = Skin(np.concatenate([P[:-1], lid[1:3]]))
        if o.upper:
            out.append(b.band({k: vals(H, n)[int(k / 360 * n)] - o.uh for k in range(0, 181, 15)}, {k: vals(H, n)[int(k / 360 * n)] - .02 for k in range(0, 181, 15)}, .14, band(o.upper)))
        if o.lower:
            out.append(b.band(0.02, o.lh, .14, band(o.lower)))
        if o.chevrons:
            for sg in (-1, 1):
                for d in (-1, 1):
                    t = np.linspace(0, 1, 12)
                    L, w = b.at(sg * 90 + d * (3 + 25 * t), o.lh * .7 + (H[n // 4] - o.uh * .7 - o.lh * .7) * t, .02)
                    out.append(strip(L, w, 1.5, .13, band(o.chevrons)))
        if o.wall:                                              # false front of the Belgic shako
            a = np.linspace(-82, 82, 41)
            hh = o.wall - (o.wall - h0 + 1.2) * np.abs(a / 82) ** 2.4
            f = np.linspace(0, 1, 9)[:, None]
            q = np.interp(a % 360, np.arange(n + 1) * 360 / n, np.append(r, r[0])) * (1 - f * hh / h0) + np.interp(a % 360, np.arange(n + 1) * 360 / n, np.append(rt, rt[0])) * f * hh / h0 + .32
            G = np.stack([q * np.cos(np.radians(a)), q * np.sin(np.radians(a)), f * hh + .1], -1)
            out.append(slab(G, .28, (felt, felt)))
            out.append(tube(np.concatenate([G[1:, 0], G[-1, 1:-1], G[1:, -1][::-1]]) , .24, 6, own("galon", "#141315", step=.02), up=(1.0, 0, 0)))
            b = Skin(np.concatenate([P[:1] * (1, 1, 1), P[1:]]) + unit(P * (1, 1, 0)) * np.where(np.abs((np.degrees(angles(n)) + 180) % 360 - 180) < 80, .34, 0)[None, :, None])
            h0 = o.wall
        if o.badge:
            g = plate_of(o.badge, mt)
            out.append(b.lay(g.scale(o.badgek or 1), 0, o.badgez or h0 * .46, .1))
        if o.cockade:
            c = (o.cockade.split(",") if isinstance(o.cockade, str) else o.cockade)
            g = disc(o.cockr or 2.4, c) if o.cockm else cockade(o.cockr or 2.7, c, button=None)
            ca = o.cocka or 0
            out.append(b.lay(g, ca, o.cockz or H[int(ca / 360 * n)] - 3.4, .14))
            if o.loop:
                t = np.linspace(o.lh + .2, (o.cockz or h0 - 3.4) + .4, 12)
                for d in (-1.6, 1.6) if not o.loopw else (0,):
                    L, w = b.at(np.full(12, ca + d), t, np.interp(np.arange(12), (0, 7, 11), (.05, .1, .55)))
                    out.append(strip(L, w, o.loopw or .8, .1, lace(o.loop)))
                out.append(b.stick(knob(.75, mt), ca, o.lh + 1.0, .15))
    if o.peak:
        out.append(peak(r + .12, o.peak[0], o.peak[1], o.peak[2], .15, sag=12, mt=lea, trim=o.peaktrim, under=patent(o.peaku or "#16241a", .2) if o.peaku else None))
    if o.rearpeak:
        out.append(peak(r + .12, *o.rearpeak, .1, sag=6, mt=lea, back=True))
    topping(o, b, H[int((o.plumea or 0) / 360 * n)], out, o.plumea or 0)
    if o.pipe:                                                  # round piping along the upper edge and over the band
        out.append(piping(b, v=.99, r=.17, mt=o.pipe, off=.10))
        if o.lower:
            out.append(piping(b, z=o.lh, r=.13, mt=o.pipe, off=.14))
    if o.holder:                                                # brass cup that takes the plume, on a scrolled foot
        c = lathe([(.0, -2.3), (.42, -2.2), (.50, -1.2), (.78, -.9), (.80, -.6), (.46, -.3), (.42, .5), (.60, 1.0), (.95, 1.9), (1.22, 3.3), (1.45, 4.0), (1.42, 4.2), (1.22, 4.1), (1.0, 3.2), (0, 2.5)], 26, stuff(mt, "paint"))
        out.append(c.move(*(b.at(0, h0 - .1, .75)[0])))
        w = tube(np.array([(.0, math.cos(t) * (1.0 - t * .09), math.sin(t) * (1.0 - t * .09)) for t in np.linspace(.6, 7.4, 40)]), .16, 6, stuff(mt, "paint"))
        for sg in (1, -1):
            q = w.copy()
            q.v = q.v * (1, sg, 1)
            if sg < 0:
                q = q.flip() if hasattr(q, "flip") else q
            out.append(b.stick(q, sg * 7.5, h0 - 1.9, .32))
    if o.sidetassel:
        a_ = o.tassela or -96
        p1 = b.at(a_, H.mean() - .3, .55)[0]
        out.append(tassel(6.2, 1.05, stuff(o.sidetassel, "wool")).move(*(p1 + (0, 0, -.5))))
        out.append(tube(np.array([p1 + (0, 0, .6), p1 + (0, 0, -.1), p1 + (0, 0, -.6)]), .2, 6, stuff(o.sidetassel, "wool")))
    if o.trim and not o.cover:
        out.append(cords(o, b, o.trim, z=H[n // 4] - 1.6, sag=o.sag or (8.5, 7.5), tassels=2 if o.tassels is None else o.tassels, side=o.cordside or -90))
    p0 = tuple(b.at(80, 1.6, .3)[0])
    if o.chin == "scales":
        scales(o, p0, o.chinpos or "under", mt=mt, boss=mt, tie=o.chintie)
    elif o.chin:
        chinstrap(o, p0, o.chinpos or "under", o.chinw or 1.5, .14, lea if o.chin == "strap" else stuff(o.chin, "leather"), o.buck or "brass")
    cover(o)
    return out


also("shako french", "shako", height=18.5, chevrons="leather", badge="eagle 1812", badgez=7.4, cockade="blue,red,white", cockz=16.0, pompon="red", trim=None)
also("shako french voltigeur", "shako french", upper="yellow", chevrons="yellow", lower="leather", trim="white", plume="green:.6,yellow", pompon="yellow", plumel=26)
also("shako french grenadier", "shako french", upper="red", chevrons="red", trim="red", plume="red", pompon="red", badge="eagle 1812 12")
also("shako french line", "shako french", trim="white", pompon="sky")
also("shako french cover", "shako french", cover="black", number="21", numberc="#c8a24a")
also("shako stovepipe", "shako", height=(19.5, 19.2, 18.8), top=10.4, bell=.05, upper=None, lower=None, lid="flat", lidm="cloth", badge="stovepipe", badgez=9.4, cockade="black", cockz=16.4, cockr=2.2, plume="red:.45,white", plumel=20, chin="strap", trim=None)
also("shako rifles", "shako stovepipe", color="#17181a", badge="horn silver", badgez=8.5, plume="green", plumel=13, trim="green", sag=(9, 9))
also("shako belgic", "shako", height=(16.5, 16.5, 16.5), top=10.5, bell=.1, wall=21.5, upper=None, lower=None, lid="flat", lidm="cloth", badge="belgic", badgez=9.6, trim="white", sag=(7, 0), plume="red:.45,white", plumea=78, plumel=20, cockade="black", cocka=78, cockz=14.2, cockr=2.0, chin="strap")
also("shako austrian", "shako", height=(18, 18.5, 19), top=(11.8, 11.6, 12.0), upper="yellow", uh=1.3, lower=None, badge=None, cockade="black,yellow", cockm=1, cockz=14.6, cockr=2.1, loop="yellow", pompon="black,yellow", rearpeak=(4.6, 62, 38), chin="strap", trim=None)
also("shako prussian", "shako", height=18.5, top=11.9, upper="white", uh=2.0, lower=None, badge="cypher", badgez=8.0, pompon="black,white", cockade="black,white,black", cockm=1, cockr=1.8, cockz=15.2)
also("shako prussian cover", "shako prussian", cover="black", pompon=None)
also("shako jager", "shako", height=(12.5, 12.8, 14.5), top=(8.4, 8.6, 8.8), bell=0, upper=None, lower="leather", lh=1.6, lid="flat", badge="eagle prussian", badgez=6.2, cockade="black,white,black", cockm=1, cockr=1.9, cockz=11.6, peak=(4.8, 60, 34), rearpeak=(4.0, 60, 42), chin="strap", trim=None)
also("shako russian", "shako", height=(16.6, 18.9, 16.8), top=(12.4, 12.7, 12.4), bell=1.0, lid="saddle", chevrons="leather", badge="grenade 1812", badgez=9.2, pompon="red", pomr=1.9, trim="white", sag=(7.5, 7.5))
also("shako russian grenadier", "shako russian", plume="black", plumel=44, plumer=1.7, pompon=None, badge="grenade 1812")
also("shako russian 1910", "shako", height=(13.4, 12.8, 12.6), top=(11.6, 10.9, 11.4), bell=.55, upper=None, lower="cloth #8a1513", lh=3.4, chevrons=None, lid="flat", badge="star guard silver", badgez=7.6, badgek=.76, trim=False, pompon=None, peak=(5.0, 62, 32), peaktrim="brass",
     chin="scales", pipe="#b9421c", holder=1, sidetassel="#b9481f", front=6.6, back=3.3)
also("shako american", "shako", height=(17.5, 17.2, 17), top=10.2, bell=0, upper=None, lower=None, lid="flat", badge="us 1813", badgez=8.6, trim="white", sag=(6, 0), plume="white", plumea=78, plumel=20, cockade="black", cocka=78, chin="strap", metal="silver")
also("shako mexican", "shako", height=17.5, top=11.9, upper="red", uh=1.8, badge="sunburst", badgez=6.4, cockade="red,white,green", cockz=15.0, pompon="red", trim="white")
also("shako colombian", "shako", height=17.5, top=11.7, upper="yellow", uh=1.8, badge="condor", badgez=7.0, cockade="red,blue,yellow", cockz=14.8, plume="red:.33,blue:.62,yellow", plumel=22, trim="yellow")
also("shako peruvian", "shako", height=17.5, top=11.8, upper="red", uh=1.8, badge="sun", badgez=7.2, cockade="red,white,red", cockz=14.8, plume="red,white", plumel=22, trim="white")
also("shako peruvian hussar", "shako peruvian", color="#8e1f1c", upper="gold", chevrons="gold", plume="white", plumek="fall", plumel=22, trim="gold")
also("shako brazilian", "shako", height=18, top=11.4, upper="yellow", uh=1.6, badge="eagle 1812", badgez=7.4, cockade="green,yellow,green", cockz=15.2, plume="green:.55,yellow", trim="yellow")


# ---------------------------------------------------------------- fur caps
def curls(p, n=2600, r=.42, color="#2a2624", seed=0, width=.17, weight=None):
    """tight curls of lambskin (astrakhan) on a part"""
    rng = np.random.default_rng(seed)
    n = int(n)
    P, M = scatter(p, n, rng, weight)
    t = unit(np.cross(M, rng.normal(0, 1, P.shape)))
    b = np.cross(M, t)
    q = np.linspace(0, 1, 8)[None, :]
    a = rng.random((n, 1)) * 6.28 + q * 6.0
    R_ = r * rng.uniform(.65, 1.2, (n, 1)) * (1 - .45 * q)
    C = P[:, None] + t[:, None] * (np.cos(a) * R_)[..., None] + b[:, None] * (np.sin(a) * R_)[..., None] + M[:, None] * (r * (.15 + 1.1 * np.sin(q * PI * .8)))[..., None]
    S = unit(M[:, None] + .35 * (t[:, None] * np.cos(a)[..., None] + b[:, None] * np.sin(a)[..., None]))
    return blades(C, S, width * rng.uniform(.8, 1.2, n), own("pelt", color, rough=.55), rng.uniform(.65, 1.3, n), .55, .35)


def curbchain(o, p0, chin="chin", mt="brass", w=1.3):
    """chain on a leather strap, worn on the chin or under the lip"""
    P, up = loop(o["seat"].put([p0])[0], chin, .12)
    o["late"] += [strip(P, up, w, .14, "leather #17120f"), plait(P + up * .12, w * .95, mt, up, seg=5)]


def bag(o, b, color="red", side=-90, length=.62, w=9.0, trim="yellow", tas=True, top=None):
    """cloth bag hanging from the top of a busby over one side, with piping and tassel; b = outer skin of the fur"""
    H = b.P[..., 2].max()
    p, n = b.at(side, H * .80, .8)
    q, _ = b.at(side, H * (1 - length), 1.1)
    u = unit(p * (1, 1, 0))
    t = np.array([-u[1], u[0], 0])
    L = path(np.array([u * .5 + (0, 0, H + .2), u * np.dot(p, u) * .55 + (0, 0, H + 1.1), u * (np.dot(p, u) * .95) + (0, 0, H + .1), p, (p + q) / 2 + u * .5, q, q - (0, 0, 1.0)]), 24)
    f = np.linspace(0, 1, 24)
    wd = w * np.interp(f, (0, .2, .45, .8, 1), (.95, 1.05, .95, .62, .10))
    y = np.linspace(-1, 1, 13)
    T, S = np.gradient(L, axis=0), None
    nn = unit(np.cross(T, t))
    nn = nn * np.sign((nn * (u + (0, 0, .5))).sum(1, keepdims=True))
    rng = noise(np.stack(np.meshgrid(f * 6, y * 2, indexing="ij"), -1), 1.3, o.seed)
    G = L[:, None] + t * (wd[:, None] * y / 2)[..., None] + nn[:, None] * (.55 * (1 - y ** 2) + .38 * rng - .5 * np.abs(y) ** 3)[..., None]
    m = stuff(color, "wool", o.wear)
    k = slab(G[::-1] if np.dot(np.cross(G[1, 0] - G[0, 0], G[0, 1] - G[0, 0]), nn[0]) < 0 else G, .3, (m,))
    out = [k]
    if trim:
        c = lace(trim)
        out += [tube(G[:, i] + nn * .08, .16, 6, c) for i in (0, 6, 12)]
        if tas:
            out.append(tassel(4.6, .85, c).move(*(L[-1] + u * .3)))
    return join(out)


def sideplume(o, b, out, colors, a=90, z=None, l=26, r=1.9, cock=None, lean=8, shape="even"):
    """plume rising from a cockade on the side of a fur cap"""
    H = b.P[..., 2].max()
    p, n = b.at(a, H * .42 if z is None else z, .35)
    if cock:
        out.append(b.stick(cockade(2.6, cock.split(",") if isinstance(cock, str) else cock), a, p[2], .5))
    f = hackle(l, r, colors, seed=o.seed, detail=o.detail, shape=shape)
    f = f.rot("y", lean).rot("z", a) if lean else f
    out.append(f.move(*(p + n * 1.0)))


@hat("bearskin", color="#14100e", height=(26, 25.5, 23), bulge=(2.2, 2.6, 2.6), hair=5.2, round=.62, lift=.42)
def furcap(o):
    """height bulge (number or front, side, back) round (0.5 pointed .. 0.9 broad top; flat=1: flat top) hair lift mess curl=1 (lambskin) tips | cloth (colour of the crown), galon (braid on it), fold=(z) height of the fur band
    plate platez | trim (cords) sag cordside tassels | plume plumea plumel plumer cockade | bag bagside bagtrim bagl | patch (cloth at the back of the top) | peak scales chin | tail"""
    s = o.sit(4.0, 2.2, n=60)
    n = s.n
    H, g, r = vals(o.height, n), vals(o.bulge, n), s.r + .45
    if o.flat:
        P = skin([po(r, 0), po(r + g * .5, H * .3), po(r + g * .9, H * .65), po(r + g, H * .92), po(r + g - 1.1, H + .25), po((r + g) * .5, H.mean() * .5 + H * .5 + .3), po(0, H.mean() + .3)], (4, 4, 3, 2, 3, 3))
    else:
        P = skin([po(r, 0), po(r + g * .55, H * .22), po(r + g, H * .5), po(r + g * .6, H * .78), po((r + g) * o.round, H * .955), po(0, H.mean() * .4 + H * .6)], 4)
    c = hexof(o.color)
    m = own("pelt", mat_dark(c), rough=.8)
    out, b = [], Skin(P)
    cut = o.fold
    if o.cloth:                                                 # crown of cloth above a band of fur
        ck = stuff(o.cloth, "wool", o.wear)
        Q = P if not o.crown else skin([po(r, 0), po(r + .3, o.fold)] + [po(vals(x, n), z, n) + np.array([dx, dy, 0]) for x, z, dx, dy in o.crown], 4)
        out.append(shell(Q, .25, (ck, "linen #6d6250", ck), 1))
        cb = Skin(Q)
        if o.galon:
            for a in (0, 45, 90, 135) if o.galon4 is None else (0, 90):
                x = np.concatenate([np.full(12, float(a)), np.full(12, a + 180.0)])
                v = np.concatenate([np.linspace(.45, 1, 12), np.linspace(1, .45, 12)])
                L, w = cb.at(x, v=v, off=.02)
                out.append(strip(L, w, 1.0, .09, lace(o.galon)))
        F = P[:max(3, np.argmin(np.abs(P[:, 0, 2] - o.fold)) + 1)]
        F = skin([F[0] + unit(F[0] * (1, 1, 0)) * .1, F[len(F) // 2] + unit(F[len(F) // 2] * (1, 1, 0)) * 1.3, F[-1] + unit(F[-1] * (1, 1, 0)) * .9, F[-1] + unit(F[-1] * (1, 1, 0)) * .1], (4, 4, 2))
        sk = sheet(F, m)
        out.append(shell(F, .35, (m, "leather #3a2a1c", m), 1))
    else:
        sk = sheet(P, m)
        out.append(shell(P, .4, (m, "leather #3a2a1c", m), 1))
    area = np.linalg.norm(np.cross(*(np.diff(sk.v[sk.lv[sk.tris()[0]]], axis=1).transpose(1, 0, 2))), axis=1).sum() / 2
    hold = None
    if o.patch:                                                 # cloth patch high at the back
        pc = np.array(b.at(180, H[n // 2] * .97)[0])
        hold = lambda q: (np.linalg.norm(q - pc, axis=1) > 5.6).astype(float)
    fb = Skin(P + normals(P) * (.55 if o.curl else o.hair * o.lift * .45))         # outer side of the fur
    if o.plate:                                                 # bare place for the plate
        k = fb.lay(plate_of(o.plate, o.metal or "brass"), 0, o.platez or 6.8, .1)
        out.append(k)
        lo, hi = k.size()
        ang = np.degrees(np.abs(np.arctan2(k.v[:, 1], k.v[:, 0]))).max()
        old = hold
        hold = lambda q, old=old: (1.0 if old is None else old(q)) * ~((np.degrees(np.abs(np.arctan2(q[:, 1], q[:, 0]))) < ang * (1.02 if not o.curl else .8)) & (q[:, 2] > lo[2] - .5) & (q[:, 2] < hi[2] + (o.hair * .35 if not o.curl else 0)))
    if o.curl:
        out.append(curls(sk, area * 2.9 * o.detail, .42, c, o.seed, weight=hold))
    else:
        w = o.strand or .09
        k = area * 1.5 / (w * o.hair) * o.detail * (o.dense or 1)
        long = lambda q: np.minimum(o.hair, np.maximum(.8, (q[:, 2] + (o.fringe if o.fringe is not None else 1.0)) / .8))
        lay = o.lay or (lambda q: np.c_[q[:, 0] * .45, q[:, 1] * .45, -4 - 0 * q[:, 0]])
        out.append(fur(sk, long, k, clump=.4 * 3 / o.hair, lay=lay, lift=o.lift, width=w, color=c, seed=o.seed, drop=.35, seg=2 if o.hair < 4 else 3, tips=o.tips, mess=o.mess or .35, weight=hold))
    if o.patch:
        x, w = b.at(180, H[n // 2] * .97, .9)
        f = facing(w)[0]
        yy = disc(5.4, (o.patch,), .8, mt="wool")
        cr = [box(.22, 10.2, 1.0, lace("white"), .05).move(.95, 0, 0), box(.22, 1.0, 10.2, lace("white"), .05).move(.95, 0, 0)] if o.patchcross != False else []
        for q in [yy] + [k.bend(lambda v: v - np.stack([.022 * (v[:, 1] ** 2 + v[:, 2] ** 2), 0 * v[:, 0], 0 * v[:, 0]], 1)) for k in cr]:
            q.v = q.v @ f.T + x
            out.append(q)
    if o.bag:
        out.append(bag(o, fb, o.bag, o.bagside or -84, o.bagl or .62, o.bagw or 9.5, o.bagtrim or "yellow"))
    if o.trim:
        out.append(cords(o, fb, o.trim, z=H[n // 4] - (o.cordz or 3.0), sag=o.sag or (H[0] * .42, H[0] * .3), side=o.cordside or -90, tassels=2 if o.tassels is None else o.tassels, r=o.cordr or .26, off=.2))
    if o.plume:
        if o.plumek in ("fall",) or o.plumea == 0:
            topping(o, fb, H[0], out, 0)
        else:
            sideplume(o, fb, out, o.plume, o.plumea or 82, o.plumez, o.plumel or 26, o.plumer or 1.9, o.cockade, o.plumelean if o.plumelean is not None else 4)
    elif o.pompon:
        topping(o, fb, H[0], out, 0)
    if o.cockade and not (o.plume and o.plumea != 0):
        out.append(fb.stick(disc(1.9, o.cockade.split(","), .3), 0, o.cockz or H[0] - 2.4, .2))
    if o.peak:
        out.append(peak(r + .2, o.peak[0], o.peak[1], o.peak[2], .1, sag=10, mt=patent("#0f0e10", o.wear), trim=o.peaktrim))
    if o.tail:
        L = path(np.array([b.at(-150, 2.5, 1.0)[0], b.at(-150, .5, 2.2)[0], b.at(-150, 0, 2.4)[0] - (0, 0, 7), b.at(-150, 0, 1.6)[0] - (0, 0, 15), b.at(-150, 0, 1.4)[0] - (0, 0, 23)]), 24)
        rr = np.interp(np.linspace(0, 1, 24), (0, .2, .7, 1), (.8, 1.3, 1.4, .3))
        k = tube(L, rr, 10, m)
        band = lambda q: (np.sin((q[:, 2] - L[-1, 2]) * 1.35) > .15)
        for on, cc in ((True, "#1d1713"), (False, c)):
            out.append(fur(k, 2.2, 1100 * o.detail, lift=.45, width=.13, color=cc, seed=o.seed + on, weight=lambda q, on=on: (band(q) == on).astype(float) + .001))
    p0 = tuple(b.at(82, 1.4, .5)[0])
    if o.chin == "scales":
        scales(o, p0, o.chinpos or "under", mt=o.metal or "brass", boss=o.metal or "brass")
    elif o.chin == "chain":
        curbchain(o, p0, o.chinpos or "chin")
    elif o.chin:
        chinstrap(o, p0, o.chinpos or "under", 1.3, .14, "leather #17120f", "brass")
    d = -o.hair * .3 if not o.curl else 0
    cover(o, d, d, d)
    return out


def mat_dark(c):
    """darker shade of a colour, for the ground below fur"""
    h = hexof(c).lstrip("#")
    return "#" + "".join("%02x" % int(int(h[i:i + 2], 16) * .55) for i in (0, 2, 4))


PLATES["guard"] = lambda m: plaque("arch", 15.5, 12.5, m, [("eagle french", 10.5, 1.0), ("grenade", 1.8, -4.4)]) + join([badge("grenade", 2.0, m).move(.2, q * 5.4, -3.6) for q in (-1, 1)])
PLATES["british 1768"] = lambda m: plaque("heart", 12.5, 9.5, m, [("crown", 4.4, 2.0), ("lion", 3.4, -2.0)])
PLATES["skull"] = lambda m: badge("skull", 6.6, m)
PLATES["star guard"] = lambda m: raystar(9.4, 8, m) + disc(1.75, ("#d8cfae", "#d8cfae", "#d8cfae", "#7a93b5", "gold"), .22).move(.30, 0, 0) + badge("eagle double", 1.75, "brass").move(.62, 0, 0)          # order of Saint Andrew, worn by the Russian guard
PLATES["grenade big"] = lambda m: badge("grenade", 4.6, m)
also("bearskin british", "bearskin", height=(25, 25, 22), chin="chain", chinpos="chin", peak=None)
also("bearskin coldstream", "bearskin british", plume="red", plumea=-84, plumel=15, plumer=1.4)
also("bearskin grenadier", "bearskin british", plume="white", plumea=84, plumel=15, plumer=1.4)
also("bearskin scots greys", "bearskin", height=(24, 24, 21), plate="british 1768", platez=5.2, peak=(5, 60, 26), plume="white", plumel=30, plumer=2.0, trim="white", sag=(9, 7), cordz=5, chin="scales", cockade="black")
also("bearskin old guard", "bearskin", height=(27, 26, 24), bulge=(2.0, 3.0, 3.0), round=.70, plate="guard", platez=6.0, trim="white", sag=(8, 7), cordz=6.5, plume="red", plumel=34, plumer=2.2, cockade="blue,white,red", patch="red")
also("bearskin gunner", "bearskin old guard", plate=None, trim="red", peak=(5, 60, 26), chin="scales", patch="red")
also("bearskin officer", "bearskin old guard", trim="gold", plume="red,white")
also("bearskin spanish", "bearskin", height=(26, 25, 22), plate="british 1768", bag="red", bagside=180, bagl=.95, bagw=11, bagtrim="white")
also("busby", "bearskin", height=(19, 19, 19), bulge=(1.0, 1.5, 1.5), flat=1, hair=2.6, lift=.35, bag="red", trim="yellow", sag=(7, 6), cordz=2.6, plume="white:.6,red", plumea=0, plumel=24, chin="scales", color="#3a281b")
also("busby chasseur", "busby", height=(20, 20, 20), color="#17120f", hair=3.4, bagtrim="orange", trim=None, plume="green:.6,red", plumea=70, plumez=14, plumel=28, cockade="blue,white,red")
also("busby hussar brunswick", "busby", height=(17, 17, 17), color="#171313", plate="skull silver", platez=6.4, bag="red", trim="yellow", plume=None, pompon="white,black")
also("busby totenkopf", "busby", height=(14.5, 14.5, 14.5), bulge=.8, color="#121011", hair=1.8, plate="skull silver", platez=5.0, bag="red", bagtrim="white", trim="white", sag=(3.2, 5), cordz=1.6, plume=None, pompon="black,white", pomr=1.6, metal="brass")
also("busby russian", "busby", height=(16, 16, 16), color="#141111", hair=2.6, plate="star", plume="white", plumek="fall", plumel=20, trim="white", bag="red")
also("kolpak", "bearskin", height=11, bulge=.6, hair=2.6, lift=.4, flat=1, color="#4b3524", cloth="red", fold=8.5, crown=[(9.2, 11, 0, 0), (7.5, 14.5, 0, -1.2), (4.0, 17, -.5, -4.5), (0, 16.5, -.8, -8.0)], tail=None)
also("strelets hat", "bearskin", height=9, bulge=.4, hair=2.2, lift=.4, flat=1, color="#4a3020", cloth="red", fold=5.5, crown=[(9.0, 8, 0, 0), (7.2, 12.5, -.4, 0), (4.4, 16.5, -1.4, 0), (1.8, 18.6, -3.0, .4), (0, 18.6, -4.4, .6)])
also("papakha", "bearskin", height=(12.5, 12.5, 12.5), bulge=.8, flat=1, curl=1, hair=.6, color="#8d8b87", plate="cockade #b9702f,black,#c9a24a", platez=7.5)
also("papakha tall", "bearskin", height=(17, 17, 17), bulge=1.6, flat=1, hair=5.5, lift=.55, mess=.7, color="#cfc6b4", strand=.12)
also("papakha black", "papakha tall", color="#171412", height=15)
also("kubanka", "bearskin", height=(9.5, 9.5, 9.5), bulge=.5, flat=1, curl=1, hair=.6, color="#1a1716", cloth="red", galon="gold", fold=9.2, plate="red star", platez=5.2)
also("fur cap", "bearskin", height=(9.5, 9.5, 9.5), bulge=1.0, flat=1, hair=3.0, lift=.4, color="#5a4430")
also("coonskin cap", "fur cap", color="#6f5b45", tips="#b5a48c", tail=1)


@hat("mitre prussian", color="red", trim="white", metal="brass", height=26)
def mitre(o):
    """grenadier cap: front = metal (brass plate) or a colour (embroidered cloth) | color = bag, band = colour of the headband, trim = lace, plume = colours of the tuft, badge, height"""
    s = o.sit(4.0, 2.6, n=72)
    H, r = o.height, s.r + .4
    cloth = stuff(o.color, "wool", o.wear)
    w = lace(o.trim, o.wear)
    metal = o.front_ is None
    f0 = r[0]
    B = skin([po(r, 0), po(r * .98, H * .18), po(r * .84, H * .45) + (-.0, 0, 0), po(r * .55, H * .74) + (1.2, 0, 0), po(r * .22, H * .93) + (2.6, 0, 0), po(0 * r, H * .985) + (3.2, 0, 0)], 4)
    b = Skin(B)
    out = [shell(B, .28, (cloth, "linen #8a7d66", cloth), 2), sweat(b, .28, 2.6)]
    bd = stuff(o.band or "blue", "wool", o.wear)
    out.append(b.band(0, {0: 4.0, 100: 4.4, 180: 6.6}, .16, bd))                                 # headband, higher behind, with its lace and grenades
    for z0 in (0.0, None):
        a = np.arange(60, 301, 5.0)
        zz = np.interp(np.abs(a - 180), (0, 80, 120), (6.6, 4.4, 4.0)) if z0 is None else 0 * a + .3
        L, n_ = b.at(a, zz, .14)
        out.append(strip(L, n_, .8, .1, w))
    for a in (180, 118, 242):
        out.append(b.lay(badge("grenade", 2.0, o.metal), a, 3.3, .18))
    for a in (90, 135, 180, 225, 270):                          # lace on the seams up to the tuft
        L, n_ = b.at(np.full(14, float(a)), np.linspace(4.6, H * .955, 14), .02)
        out.append(strip(L, n_, .8, .1, w))
    # front plate
    m, k = 26, 23
    t = np.linspace(0, 1, m)
    half = np.interp(t, (0, .12, .3, .5, .7, .85, .95, 1), (82, 81, 74, 61, 43, 27, 13, .6)) if metal else np.interp(t, (0, .2, .5, .8, .95, 1), (80, 76, 60, 34, 14, .6))
    y = np.linspace(-1, 1, k)
    R0 = r[0] * .5 + r[6] * .5
    G = []
    for q, hw in zip(t, half):
        A = np.radians(y * hw)
        rr = np.interp(np.degrees(A) % 360, np.arange(s.n + 1) * 360 / s.n, np.append(r, r[0])) + .45
        lean = .9 * math.sin(q * PI) - 1.0 * q ** 2
        mid = rr * (1 - .0 * q)
        G.append(np.stack([mid * np.cos(A) + lean, mid * np.sin(A), 0 * A + q * (H + 1.0) + .1], 1))
    G = np.stack(G)
    pl = stuff(o.metal, "paint") if metal else stuff(o.front_, "wool", o.wear)
    out.append(slab(G, .22, (pl, "linen #5c5040")))
    edge = np.concatenate([G[1:, 0], G[-1, 1:-1], G[1:, -1][::-1]])
    out.append(tube(path(edge, 90), .26 if metal else .3, 7, pl if metal else w))
    gn = normals(G, False)
    def onto(part, z, off=.02):                                 # lays a relief on the plate
        q = part.copy()
        v = q.v
        zz = np.clip((v[:, 2] + z) / (H + 1.0), 0, .999) * (m - 1)
        i = np.minimum(zz.astype(int), m - 2)
        f = (zz - i)[:, None]
        rr = G[i, k // 2, 0] * (1 - f[:, 0]) + G[i + 1, k // 2, 0] * f[:, 0]
        ang = v[:, 1] / R0
        yy = np.clip(ang / np.radians(half[i] * (1 - f[:, 0]) + half[i + 1] * f[:, 0]), -1, 1) * (k - 1) / 2 + (k - 1) / 2
        j = np.minimum(yy.astype(int), k - 2)
        g = (yy - j)[:, None]
        P0 = (G[i, j] * (1 - g) + G[i, j + 1] * g) * (1 - f) + (G[i + 1, j] * (1 - g) + G[i + 1, j + 1] * g) * f
        N0 = unit((gn[i, j] * (1 - g) + gn[i, j + 1] * g) * (1 - f) + (gn[i + 1, j] * (1 - g) + gn[i + 1, j + 1] * g) * f)
        q.v = P0 + N0 * (v[:, :1] + off)
        return q
    em = "gold" if not metal else o.metal
    em = o.metal
    if o.style == "russian":
        items = [(badge("eagle double", 11.5, em), 10.5), (letters("I", 2.6, em), 19.5), (badge("crown", 3.0, em), 22.4)]
    elif o.style == "british":
        ew = lace("white")
        items = [(badge("crown", 5.6, "brass"), 15.5), (letters("GR", 4.0, ew), 10.5), (badge("horn", 5.0, ew), 4.0)]
    else:
        items = [(sunburst(12, 6, em, 24, 0, 360, 2.0).scale((.5, 1, 1)), 9.5), (plaque("round", 7.0, 7.0, em, [("eagle prussian", 5.6, .1)]).move(.2, 0, 0), 9.5), (badge("crown", 5.0, em), 17.2), (letters("FR", 2.2, em), 21.2)]
        items += [(join([badge("sabres", 6.5, em).rot("x", 20 * q).move(0, q * 8.2, 0) for q in (-1, 1)]), 5.0), (join([badge("grenade", 1.7, em).move(0, q * 5.6, 0) for q in (-1, 1)]), 2.0)]
    out += [onto(g, z) for g, z in items]
    if metal:                                                   # beaded border and scrolls
        for q, rad in ((.90, .10), (.80, .08)):
            L = np.concatenate([G[2:-3, 0] * (1 + q) / 2 + G[2:-3, -1] * (1 - q) / 2])
        for side in (-1, 1):
            a = np.stack([G[i, k // 2] + (G[i, 0 if side < 0 else -1] - G[i, k // 2]) * .9 for i in range(1, m - 3)])
            zz = a[:, 2]
            v = np.stack([0 * zz + .02, side * np.radians(half[1:m - 3]) * R0 * .87, zz], 1)
            c = onto(tube(path(v, 60), .10, 5, em), 0)
            out.append(c)
    tip = G[-1, k // 2]
    out.append(pompon(1.9, o.plume or "white,red", .9, seed=o.seed).scale((.8, 1, 1.15)).move(*(tip + (-.7, 0, 1.4))))
    cover(o)
    return out


also("mitre british", "mitre prussian", front_="red", color="red", band="blue", style="british", height=27, plume="white")
also("mitre russian", "mitre prussian", style="russian", color="red", band="green", height=28, plume="red,white")
also("mitre fusilier", "mitre prussian", height=20, color="blue", band="red", metal="tin")


@hat("mirliton", color="black", height=25, trim="yellow", plume="white")
def mirliton(o):
    """hussar felt cap with its long wing wound round. color, wing (colour of the lining), trim (lace of the wing), cords, plume, cockade"""
    s = o.sit(4.2, 2.8, n=72)
    n, H, r = s.n, o.height, s.r + .35
    felt = nap(o.color, o.wear)
    rt = vals(o.top or 9.6, n)
    P = skin([po(r, 0), po(r * .55 + rt * .45, H * .5), po(rt, H)], 7)
    b = Skin(P)
    lid = skin([po(rt + .02, H), po(rt - .3, H + .35), po(rt * .5, H + .2), po(0, H + .1)], (2, 3, 3))
    out = [shell(P, .3, (felt, "leather #4a3524", felt), 2), sheet(lid, felt), sweat(b, .3, 3)]
    a0, a1 = 10, 400
    k = max(3, int((a1 - a0) / 360 * n) + 1)
    f = np.linspace(0, 1, k)
    lo = f ** .9 * H * .60
    hi = np.minimum(lo + 9.5 - 2 * f, H - .1)
    wm = stuff(o.wing or "red", "wool", o.wear)
    fold = lambda A, q: .10 * np.sin(np.radians(A) * 5 + q * 5) + .25 * (1 - q)
    out.append(b.band(lo, hi, .22, wm, 6, a0, a1, fold=fold))
    A = np.linspace(a0, a1, k)
    for z, d in ((lo + .5, .52), (hi - .5, .27)):
        L, w = b.at(A, z, d)
        out.append(strip(L[::2], w[::2], .9, .1, lace(o.trim)))
    p, w = b.at(a1 % 360, H * .80, .45)                          # free end hanging down
    u = unit(w * (1, 1, 0))
    t = np.array([-u[1], u[0], 0])
    L = path(np.array([p, p + u * 1.6 + t * 1.5 + (0, 0, -3), p + u * 2.4 + t * 3.0 + (0, 0, -11), p + u * 2.2 + t * 3.6 + (0, 0, -21)]), 18)
    q = np.linspace(0, 1, 18)
    wd = np.interp(q, (0, .3, 1), (8, 7, .5))
    y = np.linspace(-1, 1, 9)
    d = np.array([0, 0, 1.0]) * np.interp(q, (0, .35), (1, .25))[:, None] + t * np.interp(q, (0, .35), (0, 1))[:, None]
    G = L[:, None] + d[:, None] * (wd[:, None] * y / 2)[..., None] + u * (.5 * np.sin(y * 4 + q[:, None] * 5) * q[:, None])[..., None]
    g = slab(G, .2, (wm, felt))
    out += [g, tassel(4.2, .8, lace(o.trim)).move(*L[-1])] + [tube(G[:, i], .15, 6, lace(o.trim)) for i in (0, 8)]
    if o.cords:
        out.append(cords(o, b, o.cords, z=H - 2.5, sag=(9, 8), off=.7, side=95))
    if o.cockade != False:
        out.append(b.lay(cockade(2.4, (o.cockade or "black").split(",")), 0, H - 3.2, .3))
    if o.badge:
        out.append(b.lay(plate_of(o.badge, "silver"), 0, H * .45, .4))
    topping(o, b, H, out, 0)
    if o.chin:
        chinstrap(o, tuple(b.at(82, 1.2, .3)[0]), "under", 1.2, .13, "leather #17120f", "brass")
    cover(o)
    return out


also("mirliton prussian", "mirliton", wing="black", trim="white", badge="skull", plume=None, cords="white")
also("mirliton french", "mirliton", wing="sky", trim="yellow", plume="red", cockade="blue,red,white")
also("mirliton hungarian", "mirliton", height=22, wing="blue", trim="yellow", plume="black:.4,yellow", cockade=False)


@hat("feather bonnet", color="#141113", band="red", height=25, plume="white:.5,red", dice="#d8d3c4,#234a30")
def featherbonnet(o):
    """highland bonnet covered with ostrich feathers: diced band (band, dice), hackle on the left, tails on the right, peak"""
    s = o.sit(4.0, 2.4, n=72)
    n, H, r = s.n, o.height, s.r + .4
    P = skin([po(r, 0), po(r + .5, 4.2), po(r + 2.0, H * .42), po(r + 1.8, H * .72), po(r * .72, H * .95), po(0, H)], 4)
    b = Skin(P)
    c = hexof(o.color)
    m = own("pelt", mat_dark(c), rough=.9)
    out = [shell(P, .35, (m, "leather #3a2a1c", m), 1), b.band(.02, 4.4, .2, own("dice", o.band, c2=o.dice, size=1.35 * CM), 3), sweat(b, .35, 2.4)]
    up = P[np.argmin(np.abs(P[:, 0, 2] - 4.2)):]
    out.append(fur(sheet(up, m), 4.6, 5200 * o.detail, lay=lambda q: np.c_[q[:, 0], q[:, 1], -1.5 - noise(q, 3.5, 3) * 5], lift=.55, mess=.8, clump=.9, width=.16, color=c, seed=o.seed, drop=.5, rough=.9, vary=.2))
    rng = np.random.default_rng(o.seed)
    for i in range(7):                                          # big curled feathers over the crown
        a = i * 51 + 20
        Q = b.at(np.linspace(a, a + 40, 8), v=np.linspace(.40, .96, 8), off=np.linspace(1.0, 2.2, 8))[0]
        out.append(ostrich(Q, 4.2, c, seed=i, up=unit(Q) + (0, 0, .3), n=60, detail=o.detail))
    for i in range(o.tails if o.tails is not None else 4):       # foxtails
        a = -100 + i * 13
        p, w = b.at(a, H * .62, 2.6)
        Q = path(np.array([p + (0, 0, 5) - w * 2, p + (0, 0, 3.0) + w * .6, p + w * 1.0 - (0, 0, 3), p + w * .9 - (0, 0, 9 + i), p + w * 1.5 - (0, 0, 12.5 + i)]), 12)
        out.append(ostrich(Q, 3.0, c, seed=i + 20, up=w, n=70, detail=o.detail, curl=1.3))
    if o.plume:
        sideplume(o, Skin(P + normals(P) * 1.2), out, o.plume, 88, 3.5, o.plumel or 20, 1.6, "black", 6)
    out.append(b.stick(badge(o.badge or "regiment silver", 3.6), 88, 3.2, 1.4))
    if o.peak:
        out.append(peak(r + .2, *o.peak, .1, sag=10, mt=patent()))
    if o.chin:
        chinstrap(o, tuple(b.at(82, 1.2, .3)[0]), "under", 1.2, .13, "leather #17120f", "brass")
    cover(o)
    return out


# ---------------------------------------------------------------- crested and metal helmets
def rumple(P, amp=.25, size=4.0, seed=0, keep=2):
    """slight dents and folds of soft material; the first keep rows stay"""
    P = np.asarray(P, float)
    n = noise(P, size, seed) + .5 * noise(P * (1, 1, .5), size * .45, seed + 1)
    f = smooth(np.arange(len(P)), keep - 1, keep + 3)[:, None]
    return P + normals(P) * (n * amp * f)[..., None]


def domed(r, H, p=2.3, n=8, z0=0.0, lean=0.0):
    """smooth skull cap of height H over the ring r (array): p 2 round, 3 boxy; lean = cm the top sits further back"""
    t = np.linspace(0, PI / 2, n)
    return skin([po(r * math.cos(x) ** (2 / p) if x < 1.57 else 0 * r, z0 + (H - z0) * math.sin(x) ** (2 / p)) - (lean * math.sin(x) ** 2, 0, 0) for x in t], 4)


def ridge(P, a0=25.0, a1=155.0, n=40, z0=0.0):
    """middle line of a dome from the elevation a0 in front over the top (90) to a1 behind -> points, normals (n,3)"""
    c = P.shape[1]
    L = np.concatenate([P[:, 0], P[::-1, c // 2][1:]]) * (1, 0, 1)
    a = np.degrees(np.arctan2(L[:, 2] - z0, L[:, 0]))
    o = np.argsort(a)
    q = np.stack([np.interp(np.linspace(a0, a1, n), a[o], L[o, k]) for k in range(3)], 1)
    t = np.gradient(q, axis=0)
    return q, unit(np.stack([t[:, 2], 0 * t[:, 0], -t[:, 0]], 1)) * -1 * np.sign((t[:, 2] * q[:, 0] - t[:, 0] * (q[:, 2] - z0)).sum()) * -1


def crest(P, h=(5.0, 7.5, 5.0), w=(4.4, 2.6), a=(30, 150), mt="brass", gad=16, lean=0.0, rim=.35, seg=48):
    """comb of sheet metal along the middle of a dome: h = height in front, on top, behind; w = width at the foot and at the top; gad = number of gadroons beaten into its sides -> part, line of its top, normals"""
    B, N_ = ridge(P, a[0], a[1], seg)
    u = np.linspace(0, 1, seg)
    hh = pchip(np.array([0, .5, 1.0]), np.array(h, float), u) if len(h) == 3 else np.interp(u, np.linspace(0, 1, len(h)), h)
    ends = smooth(u, 0, .04) * smooth(1 - u, 0, .04)
    prof = [(-.04, 1.0, 0), (.06, 1.0, 0), (.12, .86, .2), (.25, .82, 1), (.45, .78, 1), (.65, .80, 1), (.80, .86, .3), (.86, 1.02, 0), (.94, 1.06, 0), (1.0, .86, 0)]
    rows = []
    g = np.abs(np.sin(PI * u * gad)) ** .6 if gad else 0 * u
    for sg in (1, -1):
        for q, k, d in (prof if sg > 0 else prof[::-1]):
            y = (w[0] * (1 - max(q, 0)) + w[1] * max(q, 0)) / 2 * k * (.35 + .65 * ends) + d * (g - .5) * .16 * w[0] * .5
            rows.append(B + N_ * (hh * q)[:, None] + np.array([0, sg, 0]) * y[:, None] - np.array([lean, 0, 0]) * q)
    G = np.stack(rows, 1)
    p = grid(G, wrap=True, mat=stuff(mt, "paint"), caps=True)
    top = B + N_ * hh[:, None]
    e = np.stack([top + np.array([0, sg, 0]) * (w[1] * .5 * .92 * (.35 + .65 * ends))[:, None] for sg in (1, -1)])
    beads = join([tube(q[1:-1], rim * .5, 6, stuff(mt, "paint")) for q in e])
    if np.dot(np.cross(G[1, 0] - G[0, 0], G[0, 1] - G[0, 0]), (0, 1, 0)) > 0:
        p = p.flip()
    return p + beads, top, N_


def mane(top, Nn, l=42.0, color="black", n=900, seed=0, back=6.0, spread=5.0, w=2.0, detail=1.0, start=.12, lift=2.2, end=None):
    """horsehair sprouting from the top line of a crest and falling behind the helmet; l = how far it hangs below the crest's hind end"""
    rng = np.random.default_rng(seed)
    n = int(n * detail)
    m = len(top)
    u = start + (1 - start) * np.sort(rng.random(n)) ** .8
    x = u * (m - 1)
    i = np.minimum(x.astype(int), m - 2)
    f = (x - i)[:, None]
    r0 = top[i] * (1 - f) + top[i + 1] * f
    nn = unit(Nn[i] * (1 - f) + Nn[i + 1] * f)
    y = rng.uniform(-1, 1, n)
    e = top[-1]
    r0 = r0 + np.stack([0 * y, y * w * .4, 0 * y], 1)
    tt = unit(top[np.minimum(i + 1, m - 1)] - top[i])
    lk = np.repeat(rng.normal(0, 1, (n // 12 + 1, 3)), 12, 0)[:n]
    ys = (y * .55 + lk[:, 0] * .32) * spread
    d = np.linalg.norm(r0 - e, axis=1)[:, None]
    zl = l * rng.uniform(.80, 1.04, n) * (1 - .25 * np.abs(ys / spread / 1.6) ** 2)
    P1 = r0 + nn * lift * (.6 + .5 * rng.random((n, 1))) + tt * d * .30
    P2 = e + np.stack([-back * (.55 + .35 * rng.random(n)), ys * .55, 2.0 + 1.5 * rng.random(n) - 0 * y], 1)
    P3 = e + np.stack([-back * (.75 + .30 * rng.random(n)) + 1.5 + lk[:, 1] * .7, ys, -zl * .45], 1)
    P4 = e + np.stack([-back * (.55 + .35 * rng.random(n)) + 2.6 + lk[:, 1] * .9, ys * 1.12 + lk[:, 2] * .8, -zl], 1)
    t = np.linspace(0, 1, 13)[None, :, None]
    C = (1 - t) ** 4 * r0[:, None] + 4 * t * (1 - t) ** 3 * P1[:, None] + 6 * t * t * (1 - t) ** 2 * P2[:, None] + 4 * t ** 3 * (1 - t) * P3[:, None] + t ** 4 * P4[:, None]
    S = unit(np.stack([.25 + 0 * y, np.sign(y) * .0 + 1 + 0 * y, 0 * y], 1) + rng.normal(0, .35, (n, 3)))
    return join(paint_zones(rng.random(n) if "/" not in color else u, color.replace("/", ","), lambda k, c: blades(C[k], S[k], rng.uniform(.06, .13, k.sum()), own("pelt", c, rough=.38), rng.uniform(.6, 1.35, k.sum()), .6, .75)))


def roll(top, Nn, r=3.6, colors="black", n=7000, seed=0, a=None, lay=.5, detail=1.0, width=.12, wool=False, r2=None):
    """thick caterpillar of wool or bearskin along a line: r = height in front, r2 behind; colors = lower,upper"""
    rng = np.random.default_rng(seed)
    n = int(n * detail)
    m = len(top)
    u = rng.random(n)
    x = u * (m - 1)
    i = np.minimum(x.astype(int), m - 2)
    f = (x - i)[:, None]
    c, nn, tt = top[i] * (1 - f) + top[i + 1] * f, unit(Nn[i] * (1 - f) + Nn[i + 1] * f), unit(top[np.minimum(i + 1, m - 1)] - top[i])
    b = rng.uniform(-115, 115, n)
    q = np.radians(b)[:, None]
    o = nn * np.cos(q) + np.array([0, 1.0, 0]) * np.sin(q)
    R_ = np.interp(u, (0, .06, .5, .94, 1), (.55 * r, r, (r + (r2 or r)) / 2, r2 or r, .5 * (r2 or r)))
    root = c + nn * (R_ * .55)[:, None] + o * (R_ * .45)[:, None]
    e = np.where(u < .06, -1, np.where(u > .94, 1, 0))[:, None]
    d = unit(o + tt * (lay + e * .9) + rng.normal(0, .16, (n, 3)) + tt * .4 * noise(c + o * 2, 1.6, seed)[:, None])
    s = unit(np.cross(d, tt) + rng.normal(0, .3, (n, 3)))
    ln = R_ * rng.uniform(.5, .72, n)
    side = np.cos(np.radians(b))
    k = 1 - (side + .45) / 1.45 if False else (side + .45) / 1.45
    core = tube(top + Nn * (np.interp(np.linspace(0, 1, m), (0, .06, .5, .94, 1), (.55 * r, r, (r + (r2 or r)) / 2, r2 or r, .5 * (r2 or r))) * .55)[:, None], np.interp(np.linspace(0, 1, m), (0, .06, .94, 1), (r * .25, r * .5, (r2 or r) * .5, r * .2)), 12, own("pelt", mat_dark(zones(colors)[0][0]), rough=.9))
    return join(paint_zones(k, colors, lambda g, cc: strands(root[g], d[g], s[g], ln[g], width * rng.uniform(.6, 1.3, g.sum()), tt[g] * .15 - np.array([0, 0, .12]), 2, own("pelt", cc, rough=.9 if wool else .5), rng.uniform(.7, 1.25, g.sum()), .45, .4)) + [core])


def neckguard(r, count=5, w=2.6, half=62.0, drop=(58, 20), mt="steel", z0=.3, trim=None, rivets_=True, grow=0.0, t=.12):
    """lames of a lobster tail behind the helmet: count overlapping plates, each w wide; drop = slope of the first and the last (degrees below level)"""
    n = len(r)
    a = np.linspace(180 - half, 180 + half, 33)
    A = np.radians(a)
    q = np.interp(a % 360, np.arange(n + 1) * 360 / n, np.append(r, r[0]))
    x, z = q + .05, 0 * q + z0
    m, out = stuff(mt, "paint"), []
    f = (np.abs(a - 180) / half)
    for i in range(count):
        g = np.radians(drop[0] + (drop[1] - drop[0]) * i / max(count - 1, 1))
        ww = w * (1 - .5 * f ** 3) * (1.25 if i == count - 1 else 1)
        rows = []
        for k, bump in ((-.18, .02), (.1, .16), (.5, .22), (.9, .16), (1, .06)):
            rx = x + np.cos(g) * ww * k + math.sin(g) * bump * .8
            rz = z - np.sin(g) * ww * k + math.cos(g) * bump * .8
            rows.append(np.stack([rx * np.cos(A), rx * np.sin(A), rz], 1))
        G = np.stack(rows[::-1])
        out.append(slab(G, t, (m,)))
        if trim:
            out.append(tube(G[0] - normals(G, False)[0] * t / 2, .14, 6, stuff(trim, "paint")))
        if rivets_:
            Nn = normals(G, False)
            for j in (2, 9, 16, 23, 30):
                k = knob(.24, trim or "brass", .5, 8)
                k.v = k.v @ facing(Nn[3, j])[0].T + G[3, j]
                out.append(k)
        x, z = x + np.cos(g) * ww, z - np.sin(g) * ww
    return join(out)


@functools.lru_cache(20)
def ornament(kind):
    """figure standing on the origin, about 10 high, seen from the front: eagle, double eagle, lion, dragon"""
    s = Sculpt()
    if "eagle" in kind:
        d = "double" in kind
        s.ell((0, 0, 3.4), (1.15, 1.0, 2.0), k=.3, R=rot("y", 14))
        for q in (-1, 1):
            s.cap((.2, q * .5, 2.2), (.5, q * .75, .8), .55, .25, k=.2)
            s.cap((.5, q * .75, .8), (.6, q * .75, .15), .22, .18, k=.08)
            for t in (-.4, 0, .4):
                s.cap((.6, q * .75, .2), (1.25, q * .75 + t, .02), .15, .08, k=.05)
        _t = np.radians(np.linspace(-26, 26, 7))
        for x in _t:
            s.cap((-.8, math.sin(x) * .5, 2.0), (-2.3, math.sin(x) * 2.6, .55 + .2 * abs(math.sin(x))), .28, .15, k=.05)
        for q in ((-1, 1) if d else (0,)):
            s.line([(.35, q * .45, 4.8), (.65, q * 1.0, 6.0), (.75, q * 1.25, 6.7)], [.72, .50, .42], k=.25)
            c = np.array([.85, q * 1.35 + (0 if d else .25), 7.1])
            s.ball(c, .50, k=.15)
            b = np.array([0, q, 0]) if d else np.array([.8, .6, 0])
            s.line([c + b * .3, c + b * .85 + (0, 0, .02), c + b * 1.05 + (0, 0, -.35)], [.28, .18, .05], k=.08)
        for q in (-1, 1):                                       # wings raised and swept back
            A = path(np.array([(-.1, q * .8, 4.5), (-.5, q * 2.2, 5.9), (-1.1, q * 3.2, 7.6), (-1.6, q * 3.5, 9.2)]), 14)
            s.line(A, np.linspace(.55, .22, 14), k=.12)
            for i in range(12):
                j = min(13, 2 + i)
                l = 3.6 - .16 * i + (.7 if i > 7 else 0)
                a = math.radians(-78 + i * 8)
                s.cap(A[j], A[j] + np.array([-.75, q * math.cos(a) * l * .55, math.sin(a) * l * .9]), .36, .16, k=.02, flat=((1, q * -.25, 0), .42))
            for i in range(9):
                j = min(13, 2 + i)
                a = math.radians(-80 + i * 8)
                s.cap(A[j] + (.14, 0, 0), A[j] + np.array([-.15, q * math.cos(a) * 1.0, math.sin(a) * 1.6]), .30, .16, k=.03, flat=((1, q * -.25, 0), .5))
        if d:
            _crown(s, (.4, 0, 8.6), 1.0)
        else:
            _crown(s, (.8, .1, 8.0), .62)
    elif kind == "lion":
        s.ell((0, 0, 2.6), (2.4, 1.1, 1.3), k=.3)
        s.ell((1.7, 0, 3.6), (1.1, 1.0, 1.3), k=.4)
        s.ball((2.4, 0, 5.0), 1.0, k=.3)
        for i in range(16):
            a = i * PI / 8
            s.cap((2.0, math.cos(a) * .8, 4.8 + math.sin(a) * .8), (1.5, math.cos(a) * 1.5, 4.7 + math.sin(a) * 1.5), .42, .12, k=.1)
        s.ell((3.2, 0, 4.7), (.6, .5, .45), k=.2)
        for x in (-1.6, 1.8):
            for q in (-1, 1):
                s.cap((x, q * .7, 2.4), (x + .4, q * .8, .2), .55, .35, k=.2)
                s.ell((x + .7, q * .8, .2), (.6, .4, .28), k=.1)
        s.line([(-2.2, 0, 3.0), (-3.4, 0, 4.2), (-2.6, 0, 5.6), (-3.4, 0, 6.4)], [.25, .2, .2, .4], k=.1)
    else:                                                       # winged serpent
        P = path(np.array([(-3.4, 0, .5), (-2.0, 0, 1.6), (-.4, 0, 1.4), (.6, 0, 2.4), (.2, 0, 4.2), (.9, 0, 5.8), (2.2, 0, 6.2)]), 26)
        s.line(P, np.interp(np.linspace(0, 1, 26), (0, .3, .6, .85, 1), (.12, .75, .95, .55, .6)), k=.05)
        for i in range(5, 24):
            t = P[min(i + 1, 25)] - P[i - 1]
            n = unit(np.array([-t[2], 0, t[0]]))
            s.cap(P[i] + n * .6, P[i] + n * 1.05 - unit(t) * .3, .22, .05, k=.03, flat=((0, 1, 0), .5))
        s.ell((2.6, 0, 6.35), (.95, .55, .5), k=.2)
        s.cap((3.0, 0, 6.5), (4.0, 0, 6.45), .38, .22, k=.1)
        s.cap((2.9, 0, 6.0), (3.7, 0, 5.65), .26, .14, k=.08)
        for q in (-1, 1):
            s.ball((2.75, q * .42, 6.75), .19, k=.08)
            s.cap((2.1, q * .3, 6.7), (1.1, q * .7, 7.5), .22, .05, k=.08)
            s.line([(.6, q * .7, 2.2), (1.3, q * 1.2, 1.2), (1.4, q * 1.2, .2)], [.5, .3, .2], k=.15)
            for t in (-.35, 0, .35):
                s.cap((1.4, q * 1.2, .25), (2.0, q * 1.2 + t, .05), .15, .05, k=.04)
            e = np.array([-.3, q * .7, 3.2])
            for i, (x, y, z) in enumerate(((-1.4, 2.0, 8.6), (-2.6, 2.4, 7.6), (-3.5, 2.5, 6.2), (-3.8, 2.3, 4.6))):
                s.line([e, e + (np.array([x, q * y, z]) - e) * .5 + (.1, q * .5, .6), (x, q * y, z)], [.30, .2, .08], k=.04)
            for i in range(26):
                a, b = np.linspace(0, 1, 26)[i], None
                T = np.array([(-1.4, 2.0, 8.6), (-2.6, 2.4, 7.6), (-3.5, 2.5, 6.2), (-3.8, 2.3, 4.6)])
                x = np.array([np.interp(a * 3, range(4), T[:, k]) for k in range(3)]) * (1, q, 1)
                s.cap(e, e + (x - e) * (.94 - .10 * math.sin(a * 3 * PI) ** 2), .22, .10, k=.05, flat=((.2, q, 0), .3))
    return s.mesh(.17, mat="brass", snap=1).decimate(.42)


def spike(h=9.5, mt="brass", kind="spike", base=3.1):
    """top of a Pickelhaube: base with studs, neck with pearl ring, fluted spike (or ball) standing on the origin"""
    m = stuff(mt, "paint")
    a = np.linspace(0, 2 * PI, 33)[:-1]
    foot = lathe([(base, -.25), (base, .06), (base * .92, .2), (base * .6, .42), (base * .42, .9), (base * .40, 1.5)], 32, m)
    beads = stamp(ball(.17, m, 6), np.stack([np.cos(a[::2]) * base * .43, np.sin(a[::2]) * base * .43, 0 * a[::2] + 1.6], 1))
    st = stamp(knob(.38, m, .8, 10).rot("y", -90), np.stack([np.cos(a[4::8]) * base * .78, np.sin(a[4::8]) * base * .78, 0 * a[4::8] + .28], 1))
    if kind == "ball":
        top = ball(1.75, m, 28).move(0, 0, 3.0) + lathe([(base * .36, 1.5), (.7, 1.9), (.6, 2.2)], 24, m)
    elif kind == "tube":
        top = lathe([(base * .36, 1.5), (.8, 1.9), (.55, h * .6), (.9, h * .95), (1.0, h), (.4, h)], 20, m)
    else:
        q = np.linspace(0, 1, 14)
        rr = base * .37 * (1 - q) ** .8 + .10
        fl = 1 - .16 * (np.cos(a * 8) > .2)[None] * smooth(q, 0, .1)[:, None] * smooth(1 - q, 0, .2)[:, None]
        top = sheet(np.concatenate([np.stack([np.stack([np.cos(a) * r_ * f, np.sin(a) * r_ * f, 0 * a + 1.7 + z * (h - 1.7)], 1) for r_, z, f in zip(rr, q, fl)]), np.repeat([[[0, 0, h + .08]]], 32, 1)]), m)
    return foot + beads + st + top


def scroll(w=4.0, mt="brass", r=.16):
    """C-shaped acanthus scroll in relief, facing +x"""
    t = np.linspace(0, 1, 26)
    a = 1.2 + t * 7.2
    q = (1 - t) ** 1.15 * .5 + .04
    P = np.stack([0 * t + .05, np.cos(a) * q * w * .55, np.sin(a) * q * w * .55], 1)
    out = [tube(P, r * (1.3 - t * .6), 6, mt)]
    for i in (4, 8, 12, 16):
        d = P[i] / np.linalg.norm(P[i])
        out.append(tube(np.stack([P[i], P[i] + d * .30 * w * .4 + (0, .1 * w * .3, 0), P[i] + d * .42 * w * .4 + (0, .25 * w * .3, 0)]), np.array([r, r * .8, r * .2]), 5, mt))
    return join(out)


@hat("helmet cuirassier", color="steel", trim="brass", height=12.6, turban="#17120f", crest=(5.5, 8.2, 5.0), comb="brass", mane="black", plume="red", chin="scales", peak=(4.6, 62, 24))
def helm(o):
    """color (metal or leather colour of the skull) height boxy | turban (fur colour) turbanh curlf | comb (metal) crest=(front, top, back) combw gad | mane (hair colour) manel | raupe (caterpillar of wool or fur: lower,upper colour) rauper wool | tuft (small tuft in front) | figure (eagle...) | spike | horsetail (colour, from a tube)
    trim (metal of the fittings) peak rearpeak neck=(lames, width) | plate platez badge | plume plumea cockade | chin | spine | ribs | front band = lower"""
    s = o.sit(4.0, 2.4, gap=.9, n=72)
    n, H, r = s.n, o.height, s.r + .35
    c = o.color
    metal = c.split()[0] in METALS
    m = stuff(c, "paint", o.wear) if metal else patent(c, o.wear) if (o.stuff or "leather") == "leather" else stuff(c, o.stuff, o.wear)
    tr = stuff(o.trim, "paint", o.wear)
    P = domed(r, H, o.boxy or 2.35, 8)
    b = Skin(P)
    out = [shell(P, .18 if metal else .3, (m, "leather #3a2a1c", m), 2), sweat(b, .2 if metal else .3, 3)]
    front = .02
    if o.lower:
        out.append(b.band(front, 2.2, .12, stuff(o.lower, "paint")))
    if o.edge != False:
        L, w = b.at(np.append(np.degrees(angles(n)), 0), .3, .02)
        out.append(strip(L, w, .7, .14, tr))
    if o.ribs:                                                  # metal straps over a leather skull
        for a in (45, 90, 135) if o.ribs is True else o.ribs:
            for q in (a, -a):
                L, w = b.at(np.full(16, float(q)), v=np.linspace(.1, .98, 16), off=.02)
                out.append(strip(L, w, .8, .12, tr))
    if o.spine:
        L, w = b.at(np.full(18, 180.0), v=np.linspace(.0, .99, 18), off=.02)
        out.append(strip(L, w, 1.3, .13, tr))
    if o.turban:
        h = o.turbanh or 5.6
        k = {0: h, 90: h + .2, 180: h}
        Q = np.stack([b.at(np.degrees(angles(n)), z, d)[0] for z, d in ((0, .1), (.25, .75), (h * .35, .95), (h * .7, .85), (h - .2, .6), (h, .1))])
        if o.turban in METALS or len(o.turban.split(",")) > 1 or o.turbanc:
            tb = stuff(o.turban, "linen", o.wear)
            out.append(b.band(.1, h, .25, tb, 12, puff=.9, fold=lambda A, f: .32 * np.abs(np.sin(f * 9 + np.radians(A) * 1.0)) + .12 * np.sin(np.radians(A) * 9)))
        else:
            f = own("pelt", mat_dark(o.turban), rough=.8)
            sk = sheet(skin(list(Q), 2), f)
            out.append(sk)
            tc = o.turban
            if o.spots:
                N0 = lambda q: noise(q, 1.3, 5) > .30
                out += [fur(sk, .95, 3600 * o.detail, lift=.30, width=.10, color=cc, drop=.05, seed=o.seed + on, lay=lambda q: np.c_[-q[:, 1], q[:, 0], -6 + 0 * q[:, 0]], weight=lambda q, on=on: (N0(q) == on) + .001, mess=.2) for on, cc in ((True, "#1a120c"), (False, tc))]
            else:
                out.append(fur(sk, 1.15, 5200 * o.detail, lift=.35, width=.09, color=tc, drop=.05, seed=o.seed, lay=lambda q: np.c_[-q[:, 1] * .5, q[:, 0] * .5, -7 + 0 * q[:, 0]], mess=.35))
    top = Nn = None
    if o.crest:
        ck, top, Nn = crest(P, o.crest, o.combw or (4.2, 2.6), o.arc or (34, 150), stuff(o.comb or "brass", "paint", o.wear), 16 if o.gad is None else o.gad)
        out.append(ck)
        if o.boss != False:                                     # head in front of the crest, rosettes on its sides
            f0 = Skin(P)
            B, N0 = ridge(P, (o.arc or (34, 150))[0] - 1, 90, 5)
            q = (B[0] + top[0]) / 2
            g = badge(o.boss or "lion", o.bossw or 3.0, o.comb or "brass").rot("y", -18).move(*(q + (.1, 0, 0)))
            out.append(g)
    if o.mane:
        if top is None:
            top, Nn = ridge(P, 80, 150, 24)
        out.append(mane(top, Nn, o.manel or 34, o.mane, 1100, o.seed, detail=o.detail, back=o.maneb or 6.5, spread=o.manew or 5.2, start=.1))
        if o.tuft != False and o.crest:
            t0 = top[0]
            k = fall(8, 1.4, o.tuft or o.mane, n=160, seed=3, spread=.5, rise=.9, detail=o.detail).rot("y", 28).move(*(t0 + (.1, 0, .4)))
            out += [k, lathe([(.35, -.6), (.6, 0), (.75, 1.2), (.5, 1.3)], 12, tr).rot("y", 28).move(*(t0 + (0, 0, .0)))]
    if o.raupe:
        if top is None:
            top, Nn = ridge(P, *(o.arc or (28, 158)), 40)
            top = top - Nn * .3
        out.append(roll(top, Nn, o.rauper or 3.6, o.raupe, o.raupen or 7500, o.seed, detail=o.detail, wool=o.wool, r2=o.rauper2, lay=o.raupelay if o.raupelay is not None else (.15 if o.wool else .7), width=o.raupew or .12))
    apex = P[-1, 0]
    if o.figure:
        base = lathe([(2.6, -.6), (2.7, .0), (2.4, .3), (1.8, .5), (1.6, .9), (1.75, 1.0), (.2, 1.1)], 28, tr).move(*apex)
        k = (o.figureh or 11.5) / 10.0
        out += [base, ornament(o.figure).mat(stuff(o.figurem or "silver" if o.trim != "silver" else "brass", "paint")).scale(k).move(*(apex + (0, 0, .9)))]
    if o.spike:
        k = o.spike if isinstance(o.spike, str) else "spike"
        hh = o.spikeh or 9.5
        out.append(spike(hh, tr, "tube" if k == "tube" else k, o.spikeb or 3.1).move(*(apex + (0, 0, -.25))))
        if o.horsetail:
            q = apex + (0, 0, hh - .4)
            out.append(fall(o.taill or 24, 1.6, o.horsetail, n=1300, seed=o.seed, spread=.62, rise=.10, detail=o.detail, over=(b, q), seg=9).move(*q))
    if o.peak:
        pm = m if metal and o.peakm != "leather" else patent("#0f0e10", o.wear)
        out.append(peak(r + .15, o.peak[0], o.peak[1], o.peak[2], front, sag=o.peaksag if o.peaksag is not None else 12, mt=pm, trim=o.trim if o.peaktrim != False else None, t=.2, power=o.peakp or 2.4))
    if o.rearpeak:
        out.append(peak(r + .15, *o.rearpeak, front, sag=4, mt=m if metal else patent("#0f0e10", o.wear), back=True, trim=o.trim if o.reartrim else None))
    if o.neck:
        out.append(neckguard(r + .1, o.neck[0], o.neck[1], 66, o.neck[2] if len(o.neck) > 2 else (62, 40), m if metal else patent(), trim=o.trim))
    if o.plate:
        out.append(b.lay(plate_of(o.plate, o.platem or o.trim).scale(o.platek or 1), 0, o.platez or 5.6, .08))
    if o.scrolls:
        for sg in (-1, 1):
            q = scroll(4.6, tr)
            out.append(b.lay(q if sg > 0 else q.mirror(), sg * 52, 4.4, .05))
            out.append(b.lay((q if sg < 0 else q.mirror()).scale(.8), sg * 70, 6.2, .05))
    if o.label:                                                 # ribbon with a name above the peak
        L, w = b.at(np.linspace(-46, 46, 25), 2.4 + .8 * np.cos(np.linspace(-1.4, 1.4, 25)), .1)
        out.append(strip(L, w, 1.6, .14, tr))
    if o.chains:
        for z in (2.4, 4.4):
            L, w = b.at(np.linspace(0, 360, 90), z + .5 * np.sin(np.linspace(0, 12, 90)), 1.25)
            out.append(plait(L[:-1], .55, tr, w[:-1], True, seg=4))
    if o.plume:
        sideplume(o, b, out, o.plume, o.plumea or 80, o.plumez or 4.5, o.plumel or 26, o.plumer or 1.8, o.cockade, 4)
        q, w = b.at(o.plumea or 80, o.plumez or 4.5, .9)
        out.append(lathe([(.4, -1.6), (.75, -1.2), (.95, 1.4), (.7, 1.5)], 14, tr).move(*(q + w * .5)))
    elif o.cockade:
        out.append(b.stick(disc(2.4, o.cockade.split(","), .25), o.cocka or 80, o.cockz or 4.6, .1))
    p0 = tuple(b.at(o.china or 80, 1.4, .35 if not o.turban else 1.1)[0])
    if o.chin == "scales":
        scales(o, p0, o.chinpos or "under", mt=o.chinm or o.trim, boss=o.chinboss or o.trim)
    elif o.chin == "chain":
        curbchain(o, p0, o.chinpos or "under", o.trim)
    elif o.chin:
        chinstrap(o, p0, o.chinpos or "under", 1.3, .14, "leather #17120f", "brass")
    cover(o)
    return out


also("helmet carabinier", "helmet cuirassier", color="brass", mane=None, raupe="red", rauper=3.4, wool=1, comb="silver", turban=None, crest=(3.2, 4.6, 3.6), plume=None, spine=0, lower="silver", trim="silver", chinm="brass", plate="sun", platez=5.6, neck=None)
also("helmet cuirassier 1870", "helmet cuirassier", turban=None, lower="brass", plate="grenade 1812", platez=6.6, manel=40, plume="red", rearpeak=(4.4, 60, 48))
also("helmet dragoon", "helmet cuirassier", color="brass", turban="#4a3120", plume="red", turbanh=5.4)
also("helmet dragoon officer", "helmet dragoon", turban="#b98a4a", spots=1, plume="white")
also("helmet dragoon elite", "helmet dragoon", mane="black", tuft="red", plume="red", cockade="blue,white,red")
also("helmet austrian", "helmet cuirassier", color="#121113", height=13.0, turban=None, mane=None, tuft=False, raupe="yellow:.5,black", wool=1, rauper=4.4, rauper2=3.6, comb="#121113", boss=False, crest=(2.4, 4.2, 2.2), combw=(3.0, 1.8), gad=0, plate="austrian front", platez=5.0, ribs=(60,), plume=None, chin="scales")
also("helmet austrian officer", "helmet austrian", raupe="gold,black", trim="gold")
also("helmet austrian 1850", "helmet cuirassier", color="steel", mane=None, tuft=False, turban=None, plume=None, crest=(4.5, 7.0, 2.6), gad=12, plate="eagle double", platez=6.2, rearpeak=(4.2, 60, 50), lower=None)
also("helmet tarleton", "helmet cuirassier", color="#121113", mane=None, tuft=False, crest=None, raupe="#15110f", rauper=5.4, rauper2=4.4, raupen=9000, turban="#1d2b4a", turbanc=1, turbanh=4.6, chains=1, trim="silver", label=1, plume="white:.5,red", plumel=22, chin="strap", peak=(6.0, 62, 20), arc=(30, 160))
also("helmet light dragoon", "helmet tarleton", turban="#5a1c1c", trim="brass")
also("helmet royal horse artillery", "helmet tarleton", turban="#15161c", trim="brass", plume="white", raupe="#171210")
also("helmet garde du corps", "helmet cuirassier", color="brass", height=13.0, turban=None, mane=None, tuft=False, crest=None, trim="silver", figure="eagle", neck=(5, 2.5, (64, 38)), plate="star", platez=6.2, plume=None, peak=(4.8, 60, 34), chinm="brass")
also("helmet kurassier", "helmet garde du corps", color="steel", trim="brass", figure=None, spike=1, plate="eagle prussian", platek=1.5, spikeh=10.5)
also("helmet chevalier guard", "helmet garde du corps", figure="double eagle", figurem="silver", plate="star")
also("helmet russian cuirassier", "helmet cuirassier", color="#121113", height=13.0, turban=None, mane=None, tuft=False, crest=(3.0, 5.0, 2.6), combw=(2.2, 1.4), gad=0, comb="#121113", boss=False, raupe="#151212", rauper=3.8, raupew=.10, plate="eagle double", platez=6.0, plume=None, chin="scales")
also("helmet russian dragoon", "helmet russian cuirassier", plume=None)
also("helmet british dragoon", "helmet cuirassier", color="#121113", turban=None, plume=None, lower="brass", crest=(5.0, 7.6, 4.6), mane="black", tuft="red", label=1)
also("helmet household 1815", "helmet british dragoon", mane=None, tuft=False, raupe="navy:.55,red", wool=1, rauper=3.8, crest=(3.2, 5.0, 3.2), plume="white:.6,red", plumel=24, comb="brass")
also("helmet household", "helmet cuirassier", color="silver", height=13.0, turban=None, mane=None, tuft=False, crest=None, spike="tube", spikeh=7.5, horsetail="white", taill=21, plate="star", platez=6.2, plume=None, rearpeak=(5.5, 62, 52), spine=1, chin="chain", chinpos="lip", trim="brass")
also("helmet dragoon guards", "helmet household", color="brass", horsetail="red")
also("helmet bavarian", "helmet cuirassier", color="#121113", height=15.5, boxy=2.8, turban=None, mane=None, tuft=False, crest=None, raupe="#17120f", wool=1, rauper=4.2, rauper2=3.4, arc=(28, 150), plate="cypher", platez=6.0, lower="brass", plume=None, cockade="cornflower,white,cornflower", chin="strap", ribs=(90,))
also("helmet brazilian", "helmet cuirassier", color="brass", turban=None, crest=None, figure="dragon", figurem="brass", figureh=12.5, mane="red", manel=24, plate="sun", platez=6.0, plume="green:.5,yellow", plumel=22, lower="silver")
also("helmet colombian", "helmet cuirassier", color="#121113", turban=None, mane=None, tuft=False, crest=(3.0, 5.0, 2.6), combw=(2.6, 1.8), gad=0, raupe="red", wool=1, rauper=4.0, plate="condor", platez=5.8, lower="brass", plume=None, cockade="red,blue,yellow", ribs=(60,))
also("helmet mexican", "helmet cuirassier", color="brass", turban="#2a1c14", mane="black", tuft="red", plume="red:.33,white:.66,green", plumel=24)


# ---------------------------------------------------------------- Pickelhaube
PLATES["austrian front"] = lambda m: plaque("shield", 9.5, 9.5, m, [("crown", 3.6, 2.6)], ("F I", 3.0, -.9))
PLATES["landwehr"] = lambda m: badge("eagle prussian", 11.5, m) + cross(3.4, "silver").move(.75, 0, -.2)


@hat("pickelhaube", color="#0f0e10", trim="brass", height=13.2, plate="eagle prussian", platez=5.6, chin="strap", spike="spike")
def pickel(o):
    """leather helmet with spike. height (13 for 1895, 15.5 for 1843) spike (spike, ball, None) spikeh plume (falling hair on the spike) plate platez cockade (left, right) | cover (cloth colour) number numberc | chin strap, scales"""
    s = o.sit(3.8, 1.8, gap=.9, n=72)
    n, H, r = s.n, o.height, s.r + .4
    lea, tr = patent(o.color, o.wear, rough=.2), stuff(o.trim, "paint", o.wear)
    P = domed(r, H, o.boxy or 2.25, 8)
    b = Skin(P)
    apex = P[-1, 0]
    square = o.height > 14.5
    if o.cover:                                                 # cloth cover with seams, spike cover, number
        cl = stuff(o.cover, "canvas", o.wear)
        Q = P + normals(P) * .28
        Q = rumple(Q, .14, 3.0, o.seed, 1)
        a = np.degrees(angles(n))
        out = [shell(Q, .25, (cl, lea, cl), 2), sweat(b, .3, 3)]
        q = Skin(Q)
        for x in (0, 180):
            L, w = q.at(np.full(20, float(x)), v=np.linspace(.03, .97, 20), off=.02)
            out.append(strip(L, w, .5, .08, cl))
            out.append(stitches(L, w, .45, .28, .03, stuff("#8a8468", "linen")))
        for back, wd, dr in ((False, 5.0, 30), (True, 4.4, 56)):
            pk = peak(r + .35, wd, 62 if not back else 74, dr, 0, sag=6, mt=cl, t=.35, back=back)
            out.append(pk)
        if o.spike:
            t = np.linspace(0, 1, 9)
            sp = lathe([(3.0, -.4), (2.9, .3), (1.6, 1.0), (1.5, 2.0), (1.35, 4.5), (1.0, 7.0), (.65, 9.0), (.2, 9.4)], 24, cl)
            sp.v = sp.v + normals_of(sp) * (noise(sp.v, 1.2, o.seed) * .12)[:, None]
            out.append(sp.move(*apex))
        if o.number:
            out.append(q.lay(letters(o.number, 4.0, stuff(o.numberc or "#7a1f1c", "wool"), .30, .08), 0, 5.4, .05))
    else:
        out = [shell(P, .3, (lea, "leather #3a2a1c", lea), 2), sweat(b, .3, 3)]
        L, w = b.at(np.full(18, 180.0), v=np.linspace(0, .98, 18), off=.02)
        out.append(strip(L, w, 1.2, .13, tr))
        out.append(peak(r + .12, 5.4 if square else 5.0, 60, 30, .02, sag=10, mt=lea, trim=o.trim, under=patent("#1c3020" if not o.under else o.under, .2), power=5 if square else 2.6))
        out.append(peak(r + .12, 4.2, 74, 58, .02, sag=2, mt=lea, back=True, power=3))
        if o.spike:
            out.append(spike(o.spikeh or (11.5 if square else 8.6), tr, "tube" if o.plume else o.spike, 3.0).move(*(apex + (0, 0, -.3))))
        if o.plume:
            q = apex + (0, 0, (o.spikeh or 8.6) - .6)
            out.append(fall(o.plumel or 20, 1.5, o.plume, n=1200, seed=o.seed, spread=.6, rise=.12, detail=o.detail, over=(b, q), seg=9).move(*q))
        if o.plate:
            out.append(b.lay(plate_of(o.plate, o.platem or o.trim).scale(o.platek or 1.22), 0, o.platez, .08))
    for q, cc in ((1, o.cockade or "black,white,red"), (-1, o.cockade2 or "black,white,black")):
        x, w = b.at(q * 84, 2.0, .30)
        ck = disc(2.3, cc.split(",")[::-1] if False else cc.split(","), .2)
        ck.v = ck.v @ facing(w)[0].T + x
        out.append(ck + knob(.75, o.trim, .7).rot("z", 90 * q).move(*(x + w * .22)))
    p0 = tuple(b.at(84, 1.6, .45)[0])
    if o.chin == "scales":
        scales(o, p0, o.chinpos or "under", mt=o.trim, boss=None)
    elif o.chin:
        chinstrap(o, p0, o.chinpos or "under", 1.4, .15, "leather #1a1412", o.trim)
    cover(o)
    return out


def normals_of(p):
    return p.normals()


also("pickelhaube officer", "pickelhaube", spikeh=10.5, chin="scales", plate="eagle prussian gold")
also("pickelhaube guard", "pickelhaube", plate="star", plume="white", spikeh=8, plumel=14)
also("pickelhaube landwehr", "pickelhaube", plate="landwehr")
also("pickelhaube artillery", "pickelhaube", spike="ball")
also("pickelhaube 1843", "pickelhaube", height=16.0, boxy=2.6, chin="scales", cockade="black,white,black")
also("pickelhaube cover", "pickelhaube", cover="#6e6a4e", number="93")
also("pickelhaube bavarian", "pickelhaube", plate="crown", platek=2.4, cockade2="cornflower,white,cornflower")
also("pickelhaube latin", "pickelhaube", plate="condor", cockade="red,blue,yellow", cockade2="red,blue,yellow")
also("pickelhaube brazilian", "pickelhaube", color="#d8d3c4", plate="star", cockade="yellow,green,yellow")


# ---------------------------------------------------------------- pieces that lie on the head
def hug(s, a, z, gap=.8, ear=1.9):
    """points in the hat frame round the head at the angles a (degrees) and heights z (hat frame), gap cm off the skin; ear = room for the ears"""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
    A, Z = np.radians(a.ravel()), z.ravel()
    o = s.o + np.stack([0 * Z, 0 * Z, Z], 1) @ s.M.T
    d = np.stack([np.cos(A), np.sin(A), 0 * A], 1) @ s.M.T
    g = np.broadcast_to(np.asarray(gap, float), a.shape).ravel()
    q = o + d * (ray(o, d, 0.0) + g)[:, None]
    if ear:
        k = bell(np.hypot(q[:, 0] + .6, (q[:, 2] - .6) * .92), 3.4)
        q = q + d * (np.maximum(0, ear * k * 1.15 - .15 * g))[:, None]
    return s.back(q).reshape(a.shape + (3,))


def flap(s, a0, a1, low, high, gap=.8, t=.3, mt="leather", inner=None, rows=9, cols=17, ear=1.9, flare=0.0):
    """piece of stuff or metal lying on the head between two angles; low, high = heights of its edges: numbers or fn(u 0..1 along it)"""
    u = np.linspace(0, 1, cols)
    f = lambda x: np.array([x(q) for q in u]) if callable(x) else np.full(cols, float(x))
    lo, hi = f(low), f(high)
    v = np.linspace(0, 1, rows)[:, None]
    a = a0 + (a1 - a0) * u
    P = hug(s, a[None], lo * (1 - v) + hi * v, np.asarray(gap) + flare * (1 - v) ** 2, ear)
    if (a1 < a0):
        P = P[:, ::-1]
    return slab(P, t, (mt, inner or mt)), P


def roped(P, r=.2, mt="steel", closed=False, seg=5):
    """edge of plate armour turned over and filed like a rope"""
    P = np.asarray(P, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    P = path(P, max(12, int(L / (r * 1.5))))
    return rope(P, r, 2, turns=round(L / (r * 6)), seg=seg, mat=mt)


def rivets_on(b, z, n=24, r=.32, mt="brass", kind="knob", a0=0.0, v=None):
    """rivets or rosettes round a hat"""
    a = np.arange(n) * 360 / n + a0
    q, w = b.at(a, z, .0, v)
    if kind == "rosette":
        k = np.linspace(0, 2 * PI, 25)[:-1]
        p = sheet(np.stack([np.stack([0 * k + x, np.cos(k) * r * rr * (1 + .14 * np.cos(k * 6) * (rr > .5)), np.sin(k) * r * rr * (1 + .14 * np.cos(k * 6) * (rr > .5))], 1) for rr, x in ((1, -.02), (1, .07), (.6, .16), (.45, .10), (.4, .22), (0, .30))]), stuff(mt, "paint"))
    else:
        p = lathe([(r, -.04), (r * .95, r * .25), (r * .6, r * .62), (0, r * .75)], 10, stuff(mt, "paint"), "x")
    return stamp(p, q, facing(w))


# ---------------------------------------------------------------- helmets of the 15th to 17th century
@hat("morion", color="steel", height=15, comb=(3.6, 6.2, 3.6), droop=-3.6, rise=6.8, point=8.6, side=3.4, trim="brass")
def ironhat(o):
    """color (metal) height boxy comb=(front, top, back heights) or None combw | point (length of the brim before and behind) side (width at the sides) droop rise (height of its edge at the sides and at the points) for the boat shape,
    or brim slope curl (as on the felt hats) | stalk (little point on top) lean | trim (rivets) rivets edge (roped border) etched (colour of the etched bands) plume plumea cheeks strap flutes"""
    s = o.sit(5.0, 3.4, gap=.9, n=96)
    n, H, r = s.n, o.height, s.r + .35
    m = stuff(o.color, "paint", o.wear)
    a = np.degrees(angles(n))
    if o.stalk:                                                 # almond with a stalk pointing back
        C = skin([po(r, 0), po(r * 1.0, H * .22), po(r * .90, H * .46), po(r * .68, H * .68) - (.2, 0, 0), po(r * .36, H * .86) - (.8, 0, 0), po(r * .11, H * .965) - (1.7, 0, 0), po(.42, H * 1.0) - (2.5, 0, 0), po(.50, H * 1.035) - (3.6, 0, 0), po(0 * r, H * 1.045) - (4.6, 0, 0)], 4)
    else:
        C = domed(r, H, o.boxy or 2.2, 9, lean=o.lean or 0)
    if o.keel:
        x = np.abs((a + 90) % 180 - 90)
        C = C + (normals(C) * (o.keel * bell(x, 9))[None, :, None] * smooth(np.arange(len(C)), 1, 8)[:, None, None])
    if o.flutes:
        k = np.abs(np.cos(np.radians(a) * o.flutes / 2)) ** 1.5
        f = smooth(C[..., 2], 1.8, 4) * smooth(H - C[..., 2], .0, 2.5)
        C = C + normals(C) * (k[None] * f * .42)[..., None]
    if o.point:
        c, w = np.cos(np.radians(a)), np.sin(np.radians(a))
        E = el(s.f + o.point, s.s + o.side, s.b + o.point, 0, n, 1.42)
        E[:, 2] = o.rise * np.abs(c) ** 4.5 + o.droop * np.abs(w) ** 1.6
        R0 = po(r, 0)
        M = R0 + (E - R0) * (.50, .55, 0) + np.stack([0 * a, 0 * a, -1.0 * np.abs(c) ** 2 - 0.35 * np.abs(w)], 1)
        B = np.stack([(1 - u) ** 2 * R0 + 2 * u * (1 - u) * M + u * u * E for u in np.linspace(1, 1 / 12, 12)])
    else:
        sl = vals(o.slope or 0, n)
        B = brim(r, o.brim, sl, 0, o.curl or 0, bend=(.02, .2), roll=(.5, 1.0), n=n, steps=12)
        if o.beak:                                              # drawn out a little in front and behind
            f = np.abs(np.cos(np.radians(a))) ** 14
            u = np.linspace(1, 0, len(B))[:, None, None] ** 1.4
            B = B + np.stack([np.sign(np.cos(np.radians(a))) * f, 0 * a, .25 * f], 1)[None] * o.beak * u
        B = B[:-1]
    P = np.concatenate([B, C])
    t = .17
    b, br = Skin(C), Skin(P[:len(B) + 1])
    out = [shell(P, t, (m, stuff("iron"), m), 2)]
    e = P[0] - normals(P)[0] * t / 2
    if o.edge != "plain":
        out.append(roped(e, .25, m, True, 6))
    else:
        out.append(tube(e, .19, 8, m, closed=True))
    if o.etched:
        em = own("etched", {"gold": "#c99b3f", "steel": "#a9a59c", "silver": "#b9b5aa"}.get(o.etched, o.etched))
        out.append(b.band(.9, 3.4, .035, em, 2))
        for x in (62, 118, -62, -118):
            f = np.linspace(.18, .93, 16)
            wd = np.interp(f, (.18, .93), (2.8, .7))
            L, w = b.at(np.full(16, float(x)), v=f, off=.02)
            out.append(strip(L, w, 2.8, .05, em, taper=np.stack([wd / 2.8, np.ones(16)], 1)))
        out.append(br.band(.12, .62, .035, em, 3, by="v"))
    if o.comb:
        hw = o.combw or (1.5, .5)
        ck, top, Nn = crest(C, o.comb, hw, o.arc or (20, 160), m, 0, seg=44)
        out.append(ck)
        L = top + Nn * .02
        out.append(roped(L[1:-1], .20, m))
        if o.etched:
            for sg in (1, -1):
                B0, _ = ridge(C, *(o.arc or (20, 160)), 44)
                f = np.linspace(.16, .82, 4)[:, None, None]
                h = (top - B0)[None]
                yy = sg * ((hw[0] * (1 - f) + hw[1] * f) / 2 * .86 + .05)
                G = B0[None, 3:-3] + h[:, 3:-3] * f + np.array([0, 1.0, 0]) * yy
                out.append(slab(G if sg < 0 else G[:, ::-1], .04, (em,)))
    if o.rivets != 0:
        out.append(rivets_on(b, o.rivz or .55, o.rivets or 22, o.rivr or .42, o.trim, "rosette" if o.rosettes != False else "knob", 6))
    if o.knob:
        out.append(lathe([(.9, -.3), (.8, .1), (.35, .4), (.5, .8), (.62, 1.2), (.4, 1.6), (0, 1.7)], 16, stuff(o.trim, "paint")).move(*C[-1, 0]))
    if o.cheeks:
        for sg in (1, -1):                                      # hinged cheek pieces
            q, G = flap(s, sg * 52, sg * 112, lambda u: -10.2 + 2.2 * abs(u - .45) ** 1.5 * 3, lambda u: -.2, 1.05, .16, m, rows=10, cols=15)
            out.append(q)
            ed = np.concatenate([G[1:, 0][::-1], G[0], G[1:, -1]])
            out.append(tube(path(ed, 60), .16, 6, m))
            for u in (3, 11):
                out.append(knob(.38, o.trim, .6, 12).rot("z", 90 * sg).move(*(G[-2, u] + (0, .15 * sg, 0))))
        if o.cheeks != "loose":
            chinstrap(o, tuple(hug(s, 80, -8.4, 1.0, 1.9)), "under", 1.2, .14, "leather #3a2415", None)
    if o.plume:
        pa = o.plumea if o.plumea is not None else 180
        q, w = b.at(pa, o.plumez or 2.0, .1)
        out.append(lathe([(.45, 0), (.62, .2), (.62, 3.0), (.72, 3.2), (.5, 3.2)], 12, stuff(o.trim, "paint")).move(*(q + w * .55)))
        z0 = q + w * .6 + (0, 0, 3)
        u = unit(w * (1, 1, 0))
        for i, c in enumerate(o.plume.split("+")):
            y = np.array([-u[1], u[0], 0]) * (i - (len(o.plume.split("+")) - 1) / 2)
            L = np.array([z0, z0 + u * .6 + y * 1.0 + (0, 0, 6), z0 + u * 2.6 + y * 2.4 + (0, 0, 10.5), z0 + u * 6.8 + y * 3.6 + (0, 0, 9.5), z0 + u * 9.6 + y * 4.0 + (0, 0, 4.0)])
            out.append(ostrich(L, 5.2, c, seed=o.seed + i, up=unit(L - z0 + (0, 0, 1)) * .5 + (0, 0, .7), detail=o.detail))
    if o.strap:
        chinstrap(o, tuple(b.at(80, .4, -.2)[0]), "under", 1.0, .13, "leather #3a2415", "iron")
    cover(o)
    return out


also("morion black", "morion", color="castiron", trim="brass")
also("morion gilt", "morion", etched="gold", plume="red+white")
also("morion etched", "morion", etched="steel")
also("morion pikeman", "morion", height=14, comb=(2.4, 4.6, 2.4), point=7.0, rise=5.0, strap=1, rosettes=False)
also("cabasset", "morion", height=18, comb=None, stalk=1, point=None, brim=(3.8, 2.9, 3.8), slope=(6, -26, 6), beak=2.0, rise=0, etched=None, rivets=20)
also("cabasset etched", "cabasset", etched="gold")
also("kettle hat", "morion", height=14.5, comb=None, point=None, brim=(6.5, 6.5, 6.5), slope=(-34, -36, -34), boxy=2.3, keel=.35, rivets=16, rosettes=False, trim="iron", edge="plain", strap=1)
also("pikeman pot", "morion", height=14.2, comb=(1.0, 2.0, 1.0), combw=(1.1, .5), point=None, brim=(6.2, 5.6, 6.2), slope=(-16, -30, -16), curl=(8, 0, 8), beak=1.6, rivets=26, rosettes=False, trim="brass", rivr=.36, strap=1)
also("pikeman pot black", "pikeman pot", color="castiron")
also("pikeman pot plumed", "pikeman pot", plume="red+white", plumea=180)
also("montauban", "pikeman pot", comb=None, stalk=None, keel=.3, brim=(5.2, 4.6, 5.2), height=15)


@hat("burgonet", color="steel", height=13.8, comb=(2.2, 5.0, 2.2), trim="brass")
def burgonet(o):
    """close helmet cap with comb, peak, hinged cheek pieces and neck plates. color height comb peak=(width, half angle, drop) neck=(plates, width, (first, last slope)) | flutes bars (number of bars before the face) nasal (sliding bar) cheeks etched plume"""
    s = o.sit(3.6, .4, gap=1.0, n=o.flutes * 10 if o.flutes else 72)
    n, H, r = s.n, o.height, s.r + .4
    m = stuff(o.color, "paint", o.wear)
    a = np.degrees(angles(n))
    C = domed(r, H, o.boxy or 2.25, 9)
    if o.flutes:
        k = np.abs(np.cos(np.radians(a) * o.flutes / 2)) ** .8
        f = smooth(C[..., 2], 2.4, 4.4) * smooth(H - C[..., 2], .0, 2.2)
        C = C + normals(C) * ((k ** 2.2)[None] * f * .55 - f * .15)[..., None]
    b = Skin(C)
    out = [shell(C, .18, (m, stuff("iron"), m), 2)]
    out.append(rivets_on(b, .7, 24, .26, o.trim, "knob"))
    if o.comb:
        ck, top, Nn = crest(C, o.comb, (1.4, .5), (24, 158), m, 0, seg=44)
        out += [ck, roped(top[1:-1], .20, m)]
    if o.knob:
        out.append(lathe([(1.5, -.3), (1.3, .15), (.45, .4), (.4, .8), (.75, 1.2), (.8, 1.6), (.5, 2.0), (0, 2.1)], 18, m).move(*C[-1, 0]))
    if o.etched:
        out.append(b.band(1.2, 3.4, .035, own("etched", {"gold": "#c99b3f"}.get(o.etched, "#a9a59c")), 2))
    pw = o.peak or (5.6, 70, 12)
    pk = peak(r + .22, pw[0], pw[1], pw[2], .35, sag=-4, mt=m, t=.18, power=2.0 if not o.bars else 2.8, spread=.35)
    out.append(pk)
    rr = np.interp(np.arange(-70, 71, 5) % 360, np.append(a, 360), np.append(r, r[0]))
    if o.neck:
        out.append(neckguard(r + .1, o.neck[0], o.neck[1], 74, o.neck[2] if len(o.neck) > 2 else (72, 30), m, trim=None, z0=.2))
    if o.cheeks != False:
        for sg in (1, -1):
            q, G = flap(s, sg * 40, sg * 112, lambda u: -9.4 - 1.2 * math.sin(u * PI) + 2.5 * (1 - u) ** 3, lambda u: .3, 1.25, .16, m, rows=11, cols=17)
            out.append(q)
            out.append(tube(path(np.concatenate([G[1:, 0][::-1], G[0], G[1:, -1]]), 60), .17, 6, m))
            for u in (4, 13):
                out.append(knob(.40, o.trim, .6, 12).rot("z", 90 * sg).move(*(G[-2, u] + (0, .15 * sg, 0))))
            c = G[5, 10]                                        # holes to hear through, round a rosette
            f = facing(normals(G, False)[5, 10] * (1 if sg > 0 else 1))[0]
            w_ = normals(G, False)[5, 10]
            w_ = w_ * np.sign(w_[1]) * sg
            f = facing(w_)[0]
            k = np.arange(6) * PI / 3
            h = stamp(lathe([(.30, .02), (.0, .02)], 10, "castiron", "x"), np.stack([0 * k + .02, np.cos(k) * 1.05, np.sin(k) * 1.05], 1)) + knob(.42, o.trim, .6, 12)
            h.v = h.v @ f.T + c
            out.append(h)
        chinstrap(o, tuple(hug(s, 72, -8.6, 1.1)), "under", 1.3, .14, "leather #3a2415", None)
    x0 = s.f + .6
    if o.bars:                                                  # face guard of one or three bars, carried by the peak
        k = [0] if o.bars == 1 else np.linspace(-1, 1, o.bars)
        zt, zb, xo = -1.0, -11.0, s.f + pw[0] * .66
        ends = []
        for y in k:
            L = path(np.array([(xo - abs(y) * 1.2, y * 4.0, zt), (xo + .7 - abs(y) * 1.2, y * 4.3, zt - 4), (xo - .2 - abs(y) * 1.4, y * 3.6, zb + 2.2), (xo - 2.4, y * 1.9, zb)]), 18)
            out.append(tube(L, .24, 8, m))
            ends.append(L[-1])
            out.append(knob(.36, m, .5, 10).rot("y", -90).move(*(L[0] + (0, 0, .5))))
        if len(k) > 1:
            out.append(tube(path(np.array([ends[0], (xo - 1.9, 0, zb - .25), ends[-1]]), 12), .26, 8, m))
    if o.nasal:
        out.append(sweep(path(np.array([(s.f + 2.6, 0, 4.5), (s.f + 2.8, 0, .4), (s.f + 3.0, 0, -4), (s.f + 3.2, 0, -7.4)]), 14), ring(8, 1, k=5) * (.55, .16), m, up=(1.0, 0, 0), scale=np.stack([np.interp(np.linspace(0, 1, 14), (0, .6, .85, 1), (1, 1, 2.6, 1.2)), np.ones(14)], 1)))
        out.append(box(1.0, 1.9, 1.0, m, .12).move(s.f + 2.5, 0, .9) + knob(.55, m, .5, 8).move(s.f + 3.1, 0, .9))
    if o.plume:
        z0 = b.at(180, 3.0, .7)[0]
        for i, c in enumerate(o.plume.split("+")):
            L = z0 + np.array([(0, 0, 0), (-.8, i * 1.2, 7), (-3.4, i * 2.4, 11.5), (-8, i * 3.2, 10), (-11, i * 3.4, 3)])
            out.append(ostrich(L, 5.4, c, seed=i, up=unit(L - z0 + (0, 0, 1)) * .5 + (0, 0, .7), detail=o.detail))
        out.append(lathe([(.5, -2), (.65, 0), (.5, .1)], 12, stuff(o.trim, "paint")).move(*z0))
    cover(o)
    return out


also("burgonet", "burgonet", neck=(2, 2.6, (70, 28)))
also("burgonet black", "burgonet", color="castiron")
also("burgonet etched", "burgonet", etched="gold", plume="red")
also("lobster pot", "burgonet", comb=None, flutes=12, bars=3, neck=(5, 2.7, (66, 34)), peak=(5.6, 64, 8), knob=1, height=13.6, etched=None)
also("lobster pot black", "lobster pot", color="castiron")
also("zischagge", "lobster pot", bars=None, nasal=1, neck=(5, 2.6, (68, 40)), flutes=14)
also("zischagge black", "zischagge", color="castiron", trim="brass")


@hat("sallet", color="steel", height=14.5, trim="iron", tail=8.5)
def sallet(o):
    """helmet of the 15th century: tail (cm behind), visor=1 (with a slit for the eyes) or open; cover = cloth colour glued on; plume"""
    s = o.sit(5.2, 3.0, gap=1.0, n=96)
    n, H, r = s.n, o.height, s.r + .45
    m = stuff(o.color, "paint", o.wear)
    a = np.degrees(angles(n))
    back = smooth(-np.cos(np.radians(a)), .1, 1.0)
    fz = -1.2 if o.visor else o.front_z if o.front_z is not None else -1.4
    E = po(r + .9 + back ** 2 * o.tail, vals({0: fz, 38: fz, 62: -5.6, 100: -7.2, 140: -8.0, 180: -8.6}, n))
    E = E * (1, np.interp(back, (0, 1), (1, .62))[:, None][:, 0].mean() * 0 + 1, 1)
    E[:, 1] *= 1 - .28 * back
    M = po(r + .75 + back ** 2 * o.tail * .26, vals({0: fz * .5, 60: -3.4, 180: -5.0}, n))
    C = domed(r, H, 2.2, 9)
    P = np.concatenate([skin([E, M, C[0]], 5)[:-1], C])
    x = np.abs((a + 90) % 180 - 90)
    P = P + normals(P) * (.55 * bell(x, 7))[None, :, None] * smooth(np.arange(len(P)), 9, 18)[:, None, None]
    b = Skin(P)
    out = [shell(P, .18, (m, stuff("iron"), m), 2), tube(P[0] - normals(P)[0] * .09, .2, 8, m, closed=True)]
    out.append(rivets_on(b, 1.0, 14, .30, o.trim, "knob", 12))
    if o.visor:
        A = np.linspace(-66, 66, 41)
        rr = np.interp(A % 360, np.append(a, 360), np.append(r, r[0]))
        ed = 1 - np.abs(A / 66) ** 3
        rows = []
        for z, d in ((-8.8, 1.5), (-7.5, 2.4), (-5.2, 2.7), (-3.0, 1.9), (-2.15, 1.45), (-2.0, 1.9)):
            zz = z + (1 - ed) * (-4.5 - z) * .72
            k = rr + d + .35 * bell(A, 8) * (z < -3.5)
            rows.append(np.stack([k * np.cos(np.radians(A)), k * np.sin(np.radians(A)), zz], 1))
        G = np.stack(rows)
        out.append(slab(G, .17, (m,)))
        out.append(tube(G[0], .17, 6, m))
        for q in (1, -1):
            out.append(knob(.75, m, .5, 16).rot("z", 90 * q * .78).move(*b.at(q * 66, -3.2, .5)[0]))
        out.append(knob(.35, m, 1.2, 8).move(*G[3, 25]))
    if o.plume:
        q = P[-1, 0] + (0, 0, .2)
        for i, c in enumerate(o.plume.split("+")):
            L = q + np.array([(0, 0, 0), (-.6, i * .8, 6), (-3, i * 2, 10.5), (-8, i * 3, 9.5), (-12, i * 3.4, 3)])
            out.append(ostrich(L, 5.4, c, seed=i, up=unit(L - q + (0, 0, 1)) * .5 + (0, 0, .7), detail=o.detail))
    chinstrap(o, tuple(b.at(74, -2.0, -.3)[0]), "under", 1.2, .14, "leather #3a2415", "iron")
    cover(o)
    return out


also("sallet visor", "sallet", visor=1)
also("sallet archer", "sallet", tail=3.5, front_z=-.6, height=14)
also("sallet black", "sallet", color="castiron")


# ---------------------------------------------------------------- soft caps
def clear(s, P, gap=.5, times=2):
    """pushes a surface (hat frame) out of the head where it is nearer than gap"""
    P = np.asarray(P, float)
    sh = P.shape
    Q = s.put(P.reshape(-1, 3))
    for _ in range(times):
        d = flesh(Q)
        k = d < gap
        if not k.any():
            break
        Q[k] += grade(Q[k]) * (gap - d[k])[:, None]
    return s.back(Q).reshape(sh)


def seams(b, angles_, v0=.05, v1=.98, mt="black", w=.35, t=.07, off=.0, m=22):
    """seams or piping running up a surface at some angles"""
    out = []
    for a in angles_:
        L, u = b.at(np.full(m, float(a)), v=np.linspace(v0, v1, m), off=off)
        out.append(strip(L, u, w, t, mt))
    return join(out)


def piping(b, z=None, v=None, r=.12, mt="red", off=.03, a0=0, a1=360, m=90):
    """round cord sewn into an edge"""
    full = a1 - a0 >= 360
    a = np.linspace(a0, a1, m, endpoint=not full)
    P = b.at(a, z, off, v)[0]
    return tube(P, r, 6, mt if mt.split()[0] in mat.KINDS else stuff(mt, "wool"), closed=full)


def button(r=.75, mt="brass"):
    return lathe([(r * .9, -.05), (r, .08), (r * .92, .2), (r * .7, .30), (r * .66, .24), (r * .4, .34), (0, .38)], 18, stuff(mt, "paint"), "x")


def frontstrap(b, r0, z=1.0, half=66, w=1.3, mt="leather #17120f", buttons="brass", drop=.0, off=.25, kind="leather", slides=(-28, 28)):
    """chin strap lying above the peak, with its two buttons"""
    a = np.linspace(-half, half, 31)
    P, u = b.at(a, z - drop * np.cos(np.radians(a / half * 90)), off)
    if kind == "leather":
        out = [strip(P, u, w, .13, mt)]
        for x in slides:
            q, n = b.at(x, z - drop * .6, off + .14)
            k = buckle(w * .8, w * 1.15, buttons, .09)
            out.append(b.stick(k.rot("x", 90), x, z - drop * .6, off + .12))
    else:
        out = [plait(P, w * .6, lace(kind), u), plait(P + (0, 0, w * .55), w * .6, lace(kind), u)]
    return join(out + [b.stick(button(.75, buttons), x, z, off + .02) for x in (-half, half)])


def ribbons(o, b, a=180.0, z=1.2, mt="black", l=16.0, w=2.8, n=2, spread=9.0, seed=0):
    """ribbons hanging down behind a cap"""
    out = []
    for i in range(n):
        x = a + (i - (n - 1) / 2) * spread
        p, u = b.at(x, z, .15)
        u = unit(u * (1, 1, 0))
        t = np.array([-u[1], u[0], 0])
        rng = np.random.default_rng(seed + i)
        q = np.linspace(0, 1, 9)[:, None]
        wv = np.cumsum(rng.normal(0, .55, 9))[:, None] * q
        L = p + u * (.4 + 1.1 * np.sin(q * 5 + i) * q + 1.2 * q) - np.array([0, 0, l]) * q * (1 - .06 * i) + t * (wv + (i - (n - 1) / 2) * 2.0 * q)
        out.append(strip(path(L, 20), u + 0 * path(L, 20) + t * .35 * np.sin(np.linspace(0, 5, 20))[:, None], w, .07, lace(mt)))
    return join(out)


def havelock(o, b, z=1.5, l=16.0, mt="linen #cdbf9c", a0=68, a1=292, seed=0, flare=.8, slits=0):
    """neck cloth hanging from the back of a cap in soft folds"""
    a = np.linspace(a0, a1, 81)
    top, u = b.at(a, z, .22)
    u = unit(u * (1, 1, 0))
    k = np.abs((a - 180) / (a1 - 180))
    A = np.radians(a)
    fold = np.sin(A * 11 + 1.8 * noise(np.stack([a * .05, 0 * a], 1), 1.0, seed)) * .5 + np.sin(A * 6 + 1) * .5
    rows = []
    for x in np.linspace(0, 1, 14):
        d = .25 + flare * x * (1 - k ** 2) + .55 * smooth(x, 0, .8) * fold + .25 * x * noise(np.stack([a * .05, 0 * a + x * 2], 1), 1.0, seed)
        q = top * (1 - .10 * x * k[:, None] ** 2 * np.array([0, 1, 0])) + u * d[:, None] - np.outer(l * x * (1 - .22 * k ** 3), (0, 0, 1.0)) + np.outer(1.1 * x * (1 - k), (1.0, 0, 0))
        rows.append(clear(o["seat"], q, .5, 3))
    return slab(np.stack(rows[::-1]), .10, (stuff(mt, "linen"),))


@hat("beret", color="maroon", side=-1, over=(1.4, 5.2, 1.6, 2.4), rise=6.6, droop=-2.2, badge=None, band="leather #17120f", bandh=1.3, stuff="felt")
def beret(o):
    """side: 1 pulled down over the left ear, -1 over the right (0: level) | over = (front, hanging side, high side, back) cm beyond the head | rise = height of the raised side, droop = height of the hanging edge | badge badgew badgea patch (cloth behind the badge) | band bandh dice | stalk (little tail) pompon ribbon (tails behind) bow | tilt"""
    s = o.sit(4.4, 2.6, roll=(o.tilt or 0) * 1.0, gap=.5, n=96)
    n, r, sd = s.n, s.r + .15, o.side or 1
    a = np.degrees(angles(n))
    c, w = np.cos(np.radians(a)), np.sin(np.radians(a)) * sd
    low, high = np.clip(w, 0, 1), np.clip(-w, 0, 1)
    f, l, h, bk = o.over
    ov = np.where(c > 0, f, bk) * c ** 2 + l * low ** 2 + h * high ** 2
    nz = noise(np.stack([c, w], 1), .5, o.seed)
    ov = ov + .45 * nz
    ze = (o.rise * (.5 - .5 * w) + o.droop * (.5 + .5 * w)) if o.side else np.full(n, o.droop if o.droop > 0 else 2.6)
    ze = ze * (1 - .15 * c ** 2) + (.8 * c ** 2 if o.side else 0) + .35 * noise(np.stack([c, w], 1), .35, o.seed + 3)
    H = o.height or 9.4
    m = stuff(o.color, o.stuff, o.wear) if o.stuff != "nap" else nap(o.color, o.wear)
    bh = o.bandh
    cx = np.array([o.shift or 0, (o.lean if o.lean is not None else 1.5) * sd * (1 if o.side else 0), 0])
    E = po(r + ov, ze)
    U0, U1 = po(r + .05, bh * .5), po(r + ov * .55 + .1, np.minimum(ze - .35, bh + (ze - bh) * .55 - .2))
    T1 = E * (.90, .90, 1) + cx * .1 + np.stack([0 * a, 0 * a, 1.0 + .25 * high * 2 + 0 * a], 1)
    T2 = E * (.55, .55, 0) + cx * .5 + np.stack([0 * a, 0 * a, ze * .30 + H * .74], 1)
    T3 = po(0 * r, H) + cx
    P = skin([U0, U1, E, T1, T2, T3], (4, 4, 3, 7, 5))
    P = P + normals(P) * (.22 * noise(P, 3.0, o.seed) * smooth(np.arange(len(P)), 4, 9)[:, None])[..., None]
    if o.crease:                                                # fold that runs back from the badge
        x = P[..., 0] - 2
        P = P - np.stack([0 * x, 0 * x, .9 * bell(P[..., 1] + sd * 3.5 + .25 * x, 1.1) * smooth(P[..., 2], 4, 8)], -1)
    P[1:] = clear(s, P[1:], .55)
    b = Skin(P)
    out = [shell(P, .22, (m, m, m), 1)]
    B = np.stack([po(r + .14, 0), po(r + .16, bh * .5), po(r + .12, bh)])
    bm = own("dice", o.dice.split("|")[0], c2=o.dice.split("|")[1], size=round(bh / 2.6 * CM, 4)) if o.dice else stuff(o.band, "leather", o.wear) if o.band else m
    out.append(shell(B, .2, (bm, bm, bm), 2))
    bb = Skin(B)
    if o.ribbon:
        out.append(ribbons(o, bb, 180, bh * .4, o.ribbon, 13, 2.2, seed=o.seed))
    if o.bow:
        out.append(bb.stick(bow(4.2, o.bow, 1.2), 180, bh * .5, .15))
    if o.stalk:
        q = P[-1, 0]
        out.append(tube(path(q + np.array([(0, 0, -.2), (.1, 0, .6), (.35, .1, 1.3)]), 6), np.linspace(.22, .10, 6), 7, m))
    if o.pompon:
        out.append(pompon(o.pomr or 1.9, o.pompon, .75 if o.pomr else .85, 600, o.seed).rot("y", 90).move(*(P[-1, 0] + (0, 0, .9))))
    if o.tassel:
        q = P[-1, 0]
        L = path(np.array([q, q + (0, sd * 2, .8), q + (.5, sd * 7, -.8), E[int((90 * sd % 360) / 360 * n)] + (.5, sd * .8, .4)]), 14)
        out += [cord(L, .16, lace(o.tassel), n=30), tassel(5.5, .8, lace(o.tassel)).move(*L[-1])]
    if o.badge:
        ba = o.badgea if o.badgea is not None else -34 * sd
        q, u = Skin(P).at(ba, v=.56 if o.badgev is None else o.badgev)
        g = badge(o.badge, o.badgew)
        pt = []
        if o.patch:
            k = plate([(-2.1, -2.4), (2.1, -2.4), (2.1, 1.6), (0, 2.6), (-2.1, 1.6)] if o.patch != "tartan" else [(-2.4, -2.4), (2.4, -2.4), (2.4, 2.4), (-2.4, 2.4)], .12, stuff(o.patch if o.patch != "tartan" else "#2c4a34", "wool"), plane="yz", bevel=.04)
            pt = [k.move(.08, 0, 0)]
        k = join(pt + [g.move(.16, 0, 0)])
        out.append(Skin(P).stick(k, ba, v=.56 if o.badgev is None else o.badgev, off=.05))
    cover(o, 0, -1.2, 0)
    return out


also("beret british", "beret", badge="regiment silver", badgew=3.4)
also("beret para", "beret", color="maroon", badge="wings silver", badgew=5.0)
also("beret commando", "beret", color="green", badge="dagger silver", badgew=3.2)
also("beret tank", "beret", color="black", badge="regiment silver", badgew=3.4)
also("beret sas", "beret", color="#b9a57c", badge="dagger silver", badgew=3.2, patch="navy")
also("beret green", "beret", color="#1f4a30", badge="regiment silver", badgew=3.0, patch="black")
also("beret french", "beret", color="red", side=1, badge="dagger silver", badgea=-38)
also("beret french commando", "beret french", color="green")
also("beret spetsnaz", "beret", color="#6b8fb5", badge="red star", badgew=3.2)
also("beret un", "beret", color="#5f8ec4", badge="regiment brass", badgew=3.0)
also("beret olive", "beret", color="olive", badge="eagle up silver", badgew=4.0)
also("beret basque", "beret", color="#17171c", side=-1, over=(3.0, 4.6, 2.6, 3.4), rise=5.0, droop=.6, band=None, bandh=.8, stalk=1, stuff="felt", tilt=4)
also("beret boina", "beret basque", color="red", over=(3.6, 4.8, 3.4, 3.8), tassel="yellow")
also("beret alpin", "beret", color="#1c2340", side=1, over=(3.6, 8.4, 1.8, 4.2), droop=-4.6, rise=6.0, badge="horn", badgea=-40, badgew=3.6, stalk=None)
also("balmoral", "beret", color="#1f2a4a", side=-1, over=(1.6, 3.4, 1.8, 2.2), rise=6.0, droop=1.4, band="navy", bandh=2.8, dice="red|#d8d3c4,#1f2a4a", pompon="red", ribbon="black", badge="regiment silver", badgea=70, badgev=.50, patch="black", height=9.6)
also("tam o'shanter", "balmoral", color="khaki", dice=None, band="khaki", over=(2.8, 5.2, 2.6, 3.0), droop=-.8, pompon="khaki", ribbon=None, patch="tartan")
also("blue bonnet", "balmoral", dice=None, band="#1f2a4a", over=(3.2, 4.2, 3.0, 3.2), droop=1.8, badge=None, pompon="red", ribbon=None, color="#26375c", stuff="felt")


@hat("side cap", color="khaki", height=(11.2, 10.2, 11.4), curtain=(6.4, 7.2, 7.4), nose=(.9, .7), tilt=-7, width=1.0, trim=None, badge=None, stuff="wool")
def sidecap(o):
    """folding cap. height (front, middle, back of the top) nose (how far the top reaches beyond the head before and behind) | curtain (height of the turned up flap: front, side, back) dip (front of the flap cut down) | trim (piping) braid | buttons badge badgea badgez cockade | tassel ribbon (glengarry) dice pompon crease | flat"""
    s = o.sit(5.0, 3.4, roll=o.tilt, gap=.55, n=96)
    n, r = s.n, s.r + .15
    a = np.degrees(angles(n))
    c, w = np.cos(np.radians(a)), np.sin(np.radians(a))
    m = stuff(o.color, o.stuff, o.wear)
    hf, hm, hb = o.height
    def row(z, fw, k, dz=0.0):                                  # slice at the height z (0..1 of the top), fw = half width
        x0 = np.where(c > 0, s.f + o.nose[0] * z ** 1.5 + .2, s.b + o.nose[1] * z ** 1.5 + .2)
        q = 2 / k
        X = np.sign(c) * np.abs(c) ** q * x0
        top = np.interp(X, (-s.b, 0, s.f), (hb, hm, hf))
        return np.stack([X, np.sign(w) * np.abs(w) ** q * fw, top * z + dz], 1)
    k_ = o.width
    R0 = po(r, 0)
    R1 = R0 * .35 + row(.24, s.s * 1.02 * k_, 2.1) * .65
    R1[:, 2] = row(.24, 1, 2)[:, 2]
    rows = [R0, R1, row(.50, s.s * .93 * k_, 2.3), row(.74, s.s * .68 * k_, 2.6), row(.91, s.s * .34 * k_, 3.0), row(1.0, 1.05, 3.4), row(1.0, .75, 3.6, .12), row(1.0, .28, 3.6, -.45), row(1.0, .02, 3.6, -1.6)]
    P = skin(rows, (4, 4, 4, 4, 3, 1, 2, 2))
    P = rumple(P, .14, 2.6, o.seed, 2)
    P[1:-7] = clear(s, P[1:-7], .5)
    b = Skin(P)
    out = [shell(P[:-6], .2, (m, stuff("#6b6350", "linen"), m), 1), sheet(P[-7:], m)]
    ch = vals(o.curtain, n)
    if o.dip:                                                   # flap cut down in front
        ch = ch - o.dip * bell((a + 180) % 360 - 180, 26)
    f = np.linspace(0, 1, 9)
    G = np.stack([b.at(a, .02 + ch * x, .34 + .12 * math.sin(x * PI))[0] for x in f])
    out.append(shell(G, .24, (m, m, m), 2, close=True))
    g = Skin(G)
    if o.trim:
        out.append(tube(G[-1] + normals(G)[-1] * -.1 + (0, 0, .05), .13, 6, lace(o.trim), closed=True))
    if o.piping:
        L = np.concatenate([P[-7, : n // 2 + 1]])
        out.append(tube(L, .12, 6, lace(o.piping)))
        out.append(tube(np.concatenate([P[-7, n // 2:], P[-7, :1]]), .12, 6, lace(o.piping)))
    if o.split != False and not o.dice:                         # overlap of the flap in front
        L, u = g.at(np.full(10, 1.5), v=np.linspace(.05, .97, 10), off=.02)
        out.append(strip(L, u, .5, .10, m))
        out.append(stitches(L + np.cross(u, (0, 0, 1.0)) * .35, u, .4, .24, .025, "linen #8a8468"))
    if o.dice:
        q = o.dice.split("|")
        out.append(g.band(.05, min(ch.min() - .3, 3.8), .1, own("dice", q[0], c2=q[1], size=round(1.25 * CM, 4)), 2))
    if o.braid:                                                 # chevron of braid over the cockade
        for sg in (1, -1):
            L, u = b.at(np.linspace(0, sg * 24, 8), np.linspace(8.6, ch.min() + .2, 8), .5)
            out.append(strip(L, u, .5, .1, lace(o.braid)))
    if o.buttons:
        for z in (2.2, 4.4):
            out.append(g.stick(button(.62, o.buttonm or "brass"), 0, z, .02))
    if o.cockade:
        out.append(b.stick(disc(1.15, o.cockade.split(","), .2), 0, o.cockz or 5.0, .42 if not o.dip else .25))
    if o.badge:
        out.append((g if (o.badgez or 3.4) < ch.min() else b).lay(badge(o.badge, o.badgew), o.badgea or 0, o.badgez or 3.4, .05 if (o.badgez or 3.4) < ch.min() else .35))
    if o.tassel:
        q = row(1.0, .3, 3.6)[0]
        L = path(np.array([q, q + (1.2, 0, .5), q + (2.6, .4, -1.6), q + (2.7, .6, -4.0)]), 12)
        out += [cord(L, .15, lace(o.tassel), n=24), tassel(4.4, .75, lace(o.tassel)).move(*L[-1])]
    if o.pompon:
        out.append(pompon(1.7, o.pompon, .8, 500, o.seed).rot("y", 90).move(*(np.array([1.5, 0, hm + .5]))))
    if o.ribbon:
        out.append(ribbons(o, g, 180, 2.0, o.ribbon, 15, 2.8, seed=o.seed))
        out.append(g.stick(bow(4.0, o.ribbon, .2), 180, 2.4, .1))
        out.append(g.band(.0, .9, .1, lace(o.ribbon), 1))
    cover(o)
    return out


also("pilotka", "side cap", color="#7b7046", badge="red star", badgew=2.4, badgez=3.6, stuff="cotton")
also("garrison cap", "side cap", color="#6b6038", trim="sky", curtain=(6.0, 6.6, 6.8), badge="regiment brass", badgea=32, badgew=2.2, height=(10.8, 9.8, 11.0))
also("garrison cap airborne", "garrison cap", badge="wings silver", badgew=3.4)
also("field service cap", "side cap", buttons=1, badge="regiment brass", badgea=40, badgew=2.8, badgez=3.8, curtain=(6.2, 7.0, 7.4))
also("schiffchen", "side cap", color="fieldgrey", dip=2.4, cockade="red,white,black", cockz=5.0, braid=None, badge="eagle prussian silver", badgew=4.0, badgez=8.2, height=(10.6, 9.6, 10.4), curtain=(6.2, 6.4, 6.6))
also("gorrillo", "side cap", color="#6d6b45", trim="red", piping="red", tassel="red", badge="grenade", badgew=1.6, height=(12.4, 10.0, 11.6), nose=(1.8, 1.0), badgez=3.2)
also("chapiri", "gorrillo", color="#6a7250", tassel="red", trim=None, piping=None, height=(12.8, 10.2, 11.8), strap=1, badge="regiment brass", badgew=2.2)
also("calot", "side cap", color="horizon", badge=None, height=(10.4, 9.6, 10.6))
also("bustina", "side cap", color="#6f7359", badge="star gold", badgew=1.8, badgez=3.4, height=(11.6, 9.8, 11.0))
also("sajkaca", "side cap", color="#6c705c", height=(10.2, 9.4, 11.6), curtain=(4.4, 6.6, 7.0), nose=(.2, .3), width=1.05, tilt=0, badge="eagle double brass", badgew=2.4, badgez=6.2)
also("glengarry", "side cap", color="#1f2a4a", dice="red|#d8d3c4,#1f2a4a", ribbon="black", pompon="red", badge="regiment silver", badgea=62, badgez=5.2, badgew=3.6, height=(12.0, 9.4, 11.6), curtain=(6.4, 6.4, 6.4), tilt=-10)
also("glengarry plain", "glengarry", dice=None, color="#17181c", pompon="#17181c")


# ---------------------------------------------------------------- camouflage cloth
# ground, then (colour, kind of shape, size cm, share 0-1, stretch across / upwards)
CAMO = dict(
    splinter=("#958e6a", [("#4c5a42", "shard", 8, .34, 0), ("#5f4836", "shard", 7, .30, 3), ("#3f4a3a", "rain", 1.0, .16, 5)]),
    mitchell=("#8b8357", [("#5d6238", "leaf", 7, .50, 0), ("#6c5a3a", "leaf", 6, .34, 3), ("#3d3a28", "leaf", 5, .24, 7)]),
    frog=("#959468", [("#6a7446", "spot", 6.0, .52, 0), ("#75603f", "spot", 5, .40, 4), ("#47512f", "spot", 3.6, .34, 8)]),
    telo=("#8f8a58", [("#a8874c", "blob", 13, .40, 0), ("#5b6540", "blob", 14, .40, 4), ("#5e4632", "blob", 9, .28, 8)]),
    amoeba=("#7a7a50", [("#40392a", "blob", 15, .38, 0), ("#5d6238", "blob", 9, .16, 6)]),
    lizard=("#8d8a62", [("#4e5a38", "brush", 9, .40, 0), ("#5f4630", "brush", 8, .32, 5)]),
    brush=("#9d8f62", [("#58633e", "brush", 14, .38, 0), ("#6b4b33", "brush", 13, .30, 5)]),
    tiger=("#74744b", [("#8d8a5e", "stripe", 8, .30, 0), ("#54462f", "stripe", 8, .34, 4), ("#1f1e1a", "stripe", 7, .36, 8)]),
    erdl=("#8a8358", [("#56663a", "blob", 11, .50, 0), ("#5f4731", "blob", 10, .30, 4), ("#23211b", "twig", 9, .22, 8)]))


def m_camo(nm, c, pattern="erdl", wear=.3, seed=0, size=1.0):
    """printed camouflage cloth (CAMO); c = ground colour"""
    n = mat.Net(nm)
    c = mat.rgb(c)
    col = n.mix(0.0, c, c)
    for i, (k, how, cm, share, sd) in enumerate(CAMO[pattern][1]):
        f, sd = 1 / (cm * CM * size), seed + sd + i
        if how in ("shard", "spot"):
            v = n.rest(1, sd)
            if how == "spot":
                d = n.put("ShaderNodeTexVoronoi", {"feature": "F1"}, 0, Vector=n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=v, i1=n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.noise(f * 2.2, 2, .5, vec=v), Scale=.25 / f)), Scale=f)
                m = n.ramp(d, share * .92 + .02, share * .92 - .02)
            else:
                x = n.put("ShaderNodeTexVoronoi", {"feature": "F1", "distance": "CHEBYCHEV"}, 1, Vector=v, Scale=f * .8)
                m = n.ramp(n.put("ShaderNodeSeparateXYZ", None, 0, Vector=x), share + .01, share - .01)
        else:
            st, det, ro, di, so = dict(leaf=((1.5, 1.5, 1), 1.2, .5, 1.6, .012), blob=((1, 1, 1), 1.6, .45, .5, .010), brush=((.55, .55, 2.1), 5, .68, .35, .02), stripe=((.62, .62, 2.6), 2.2, .5, .7, .012), twig=((1.5, 1.5, .75), 2.5, .6, 1.2, .012),
                                       rain=((3.2, 3.2, .16), 1, .4, 0, .015))[how]
            x = n.noise(f, det, ro, vec=n.rest(st, sd), dist=di)
            t = .5 + (.5 - share) * .42
            m = n.ramp(x, t - so, t + so) if how != "twig" else n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", x, .5)), .035 * share / .2, .02 * share / .2)
        k = mat.rgb(k)
        col = n.mix(m, col, k)
    big, fine = n.noise(.6, 4, .6, seed=seed + 2), n.noise(9, 4, .7, seed=seed + 1)
    col = n.mix(n.math("MULTIPLY", n.ramp(big, .3, .75), .10 + wear * .30), col, mat.rgb("#a59a7c"))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear * .8), col, mat.rgb("#aaa083"))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, (.02, .018, .013))
    u = n.uv(1.0)
    h = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", n.wave(8, u, "X", .6), n.wave(8, u, "Y", .6)), .1), n.math("MULTIPLY", n.noise(60, 3, .7, seed=seed), .16))
    nm_ = n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .25, .1, n.bump(h, .35, .012))
    return n.finish(col, n.math("ADD", .83, n.math("MULTIPLY", fine, .12), clamp=True), 0, nm_, Sheen_Weight=.08, Specular_IOR_Level=.22)


OWN["camo"] = m_camo


def camo(kind="erdl", wear=.3, size=1.0, seed=0):
    """name of a printed camouflage cloth, for hats and for uniforms alike. kinds: CAMO"""
    return own("camo", CAMO[kind][0], pattern=kind, wear=round(wear, 2), size=size, seed=seed)


# ---------------------------------------------------------------- what goes on and into steel helmets
def arcs(P):
    """length along every column of a surface from its edge"""
    return np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)])


def pulled(P, t=.2, amp=.16, seed=0, under=1.8, folds=23, tight=1.0):
    """rows of a cloth cover pulled over a helmet P and tucked under its edge"""
    n, a = P.shape[1], angles(P.shape[1])
    Nn, L = normals(P), arcs(P)
    k = np.exp(-L / 3.4)
    r = np.sin(a * folds + 2.2 * noise(np.stack([np.cos(a), np.sin(a)], 1), .35, seed)) * (.6 + .5 * noise(np.stack([np.cos(a), np.sin(a)], 1), .25, seed + 1))
    sharp = 1 - np.abs(r)                                       # sharp little pleats
    Q = P + Nn * (t + amp * noise(P * (1, 1, .55), 3.6, seed + 2) * (1 - k) + tight * k * (.26 * sharp ** 2 - .05))[..., None]
    e, out = P[0], unit(P[0] * (1, 1, 0))
    low = [e - out * under + (0, 0, under * .45), e - out * under * .45 + (0, 0, -.02), e - out * .1 - np.outer(.24 + .10 * sharp, (0, 0, 1.0)), e + out * (t + .08) - (0, 0, .14)]
    return np.concatenate([np.stack(low), Q[1:]])


def net(b, step=2.4, r=.06, mt="linen #57543a", turn=45.0, loose=.12, seed=0, knots=True):
    """string net over a helmet or cap (Skin b): square meshes on the skewed grid, lying on the surface"""
    L = arcs(b.P)[-1]
    R_ = L.max()
    out, K = [], []
    A = np.append(np.degrees(angles(b.n)), 360)
    for d in (0, 1):
        for q in np.arange(-R_ + step / 2, R_, step):
            s = np.arange(-R_, R_ + .3, step / 4)
            X = np.stack([s, np.full(len(s), q)], 1)
            X = X + .22 * step * np.stack([noise(X, step * 3, seed), noise(X, step * 3, seed + 1)], 1)
            if d:
                X = X[:, ::-1]
            X = X @ rot("z", turn)[:2, :2].T
            a, rho = np.degrees(np.arctan2(X[:, 1], X[:, 0])) % 360, np.hypot(X[:, 0], X[:, 1])
            ok = rho < np.interp(a, A, np.append(L, L[0])) - .03
            if ok.sum() < 4:
                continue
            i = np.flatnonzero(ok)
            i = i[: np.argmax(np.diff(np.append(i, 10 ** 6)) > 1) + 1] if (np.diff(i) > 1).any() else i
            if len(i) < 4:
                continue
            P = b.at(a[i], rho=rho[i], off=r * 1.1 + loose * (.5 + .5 * noise(X[i], step, seed + 3)))[0]
            out.append(tube(P, r, 4, mt, caps=False))
            if knots and not d:
                K.append(P[(np.arange(len(P)) % 4) == 2])
    if knots and K:
        k = np.concatenate(K)
        out.append(stamp(Part([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)], mat=mt), k, None, np.full(len(k), r * 2.3)))
    return join(out)


def leaf(l=1.0, w=.36):
    """small leaf of 8 faces: from the origin along z, face to x"""
    t = np.array([0, .3, .65, 1.0])
    h = np.array([.05, 1, .8, .0]) * w / 2
    P = np.stack([np.stack([-.10 * t ** 2 * l + .35 * h, -h, t * l], 1), np.stack([-.10 * t ** 2 * l, 0 * t, t * l], 1), np.stack([-.10 * t ** 2 * l + .35 * h, h, t * l], 1)])
    return grid(P, mat="leaf")


def foliage(b, n=16, z=(1.0, 6.5), size=4.2, colors=("#4b5a2a", "#5f6a34", "#6f6238"), kind="leaves", seed=0, a0=0, a1=360):
    """camouflage stuck in a net or band: kind leaves (twigs), grass, scrim (strips of sacking) or several joined by +"""
    rng = np.random.default_rng(seed)
    out = []
    for kd in kind.split("+"):
        a, h = rng.uniform(a0, a1, n), rng.uniform(z[0], z[1], n)
        P, w = b.at(a, h, .15)
        F = facing(w)
        for i in range(n):
            c = colors[rng.integers(len(colors))]
            if kd == "leaves":
                k = 7
                t = np.linspace(0, 1, 9)
                lean = rng.normal(0, .5)
                d = unit(F[i] @ np.array([.32 + .3 * rng.random(), math.sin(lean), math.cos(lean)]))
                S = P[i] + d * (t * size * rng.uniform(.8, 1.3))[:, None] + w[i] * (.5 * t ** 2 - .2)[:, None] - np.array([0, 0, .9]) * (t ** 2)[:, None]
                out.append(tube(S, np.linspace(.07, .03, 9), 4, "wood #5a4a30"))
                j = np.linspace(2, 8, k).astype(int)
                g = unit(d + F[i][:, 1] * np.array([(-1) ** q * 1.1 for q in range(k)])[:, None] + rng.normal(0, .25, (k, 3)) + w[i] * .25)
                M = np.stack([facing(w[i] + rng.normal(0, .35, 3), g[q])[0] for q in range(k)])
                out.append(stamp(leaf(1.0, .42), S[j], M, size * rng.uniform(.34, .52, k), rng.uniform(-.25, .15, k)).mat("leaf " + c))
            elif kd == "grass":
                m = 9
                g = unit(w[i] * .5 + (0, 0, .8) + rng.normal(0, .35, (m, 3)))
                out.append(strands(np.repeat(P[i][None], m, 0) + rng.normal(0, .25, (m, 3)), g, unit(np.cross(g, w[i])), size * rng.uniform(.8, 1.6, m), .10, w[i] * .4 - (0, 0, .5), 4, own("pelt", c, rough=.8), rng.uniform(.7, 1.2, m), .8, .8))
            else:
                l, wd = size * rng.uniform(.8, 1.3), rng.uniform(.8, 1.3)
                x = rng.normal(0, 30)
                y = np.linspace(-l / 2, l / 2, 9)
                bow_ = .35 + .5 * np.cos(np.linspace(-PI / 2, PI / 2, 9)) * rng.uniform(.3, 1)
                L = np.stack([bow_, y * math.cos(math.radians(x)), y * math.sin(math.radians(x))], 1) @ F[i].T + P[i]
                out.append(strip(L, w[i] + rng.normal(0, .2, (9, 3)), wd, .06, "sack " + c))
    return join(out)


def liner(o, kind="leather", band="leather #6b4a30 rough=.55", h=3.0, off=.2):
    """inside of a helmet, seen from below: sweat band and leather (tongues drawn together), web (US straps) or pads (Soviet, Italian)"""
    s = o["seat"]
    a = np.degrees(angles(s.n))
    D = Skin(np.stack([s.dome(e, off + .1) for e in (4, 18, 32, 48, 64, 78, 90)]))
    B = np.stack([po(s.ring(z) + off, z) for z in (.05, h * .5, h)])
    out = [shell(B, .12, (band, band, band), 1)]
    if kind == "web":
        m = "canvas #8a8158"
        for x in range(0, 360, 60):
            L, u = D.at(np.full(9, x + 30.0), v=np.linspace(.12, .93, 9), off=.05)
            out.append(strip(L, u, 1.9, .10, m))
        out.append(tube(D.at(np.arange(0, 360, 20.0), v=.92, off=.1)[0], .14, 5, "linen #b9ac90", closed=True))
        return join(out)
    k, half = (8, 20.0) if kind == "leather" else (3, 52.0)
    for i in range(k):
        v = np.linspace(.10, .88, 6)
        A = (i + .5) * 360 / k + np.linspace(-1, 1, 5)[None] * (half * (1 - .12 * v ** 2) - (v > .8) * half * .25)[:, None]
        out.append(slab(D.at(A, v=np.repeat(v[:, None], 5, 1), off=.02)[0], .14 if kind == "leather" else .5, (band,)))
    return join(out)


def goggles(kind="flying", mt=None, lens=None, R=9.0):
    """goggles facing +x round a surface of radius R, back against x = 0, between the eyes at the origin: flying (two ovals in metal, leather pads), round (small motor goggles), dust (one wide pane in rubber) -> part, half width"""
    G = lens or "glass #b9c4b8 tint=.55 rough=.03"
    out = []
    if kind == "dust":
        t = np.linspace(0, 2 * PI, 49)[:-1]
        k = 2 / 3.4
        y = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** k * 7.6
        z = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** k * 3.4 + .25 - 1.5 * bell(y, 1.5) * (np.sin(t) < 0) * -1
        L = np.stack([0 * t, y, z], 1)
        f = lambda x, s: L * (1, s, s) + (x, 0, 0)
        body_ = sheet(np.stack([f(0, 1.05), f(.5, 1.0), f(1.4, .97), f(2.0, .98), f(2.25, .95), f(2.2, .88), f(1.9, .86), f(.1, .86)]), mt or "rubber #2a2a26")
        pane = sheet(np.stack([f(2.02, .89), f(2.06, .6), f(2.08, .3), f(2.08, 0)]), G)
        rim = tube(f(2.1, .93), .16, 6, "park", closed=True)
        out = [body_, pane, rim, tube(f(.1, 1.02), .32, 6, "felt #4a463a", closed=True)]
        half = 7.6
    else:
        w, h, x0 = (3.3, 2.65, 3.75) if kind == "flying" else (2.55, 2.5, 3.3)
        t = np.linspace(0, 2 * PI, 33)[:-1]
        for sg in (1, -1):
            L = np.stack([0 * t, np.cos(t) * w * (1 + .10 * (np.cos(t) * sg > 0)), np.sin(t) * h * (1 - .10 * np.cos(t) * -sg)], 1)
            f = lambda x, s: L * (1, s, s) + (x, sg * x0, 0)
            m = mt or "brass"
            pad = "leather #3a2a1e"
            out += [sheet(np.stack([f(0, 1.16), f(.45, 1.14), f(1.0, 1.04), f(1.3, .98)]), pad), tube(f(.1, 1.12), .30, 6, pad, closed=True),
                    sheet(np.stack([f(1.1, 1.03), f(1.35, 1.05), f(1.75, 1.05), f(1.9, .99), f(1.82, .91), f(1.55, .90)]), m), sheet(np.stack([f(1.62, .92), f(1.72, .6), f(1.78, .3), f(1.8, 0)]), G)]
            out.append(box(.5, .7, 1.0, m, .1).move(1.4, sg * (x0 + w * 1.12), 0))
        out += [tube(np.array([(1.5, -x0 + w * .98, .35), (1.75, 0, .5), (1.5, x0 - w * .98, .35)]), .13, 6, mt or "brass"), box(.5, max(x0 - w, .3) * 2, .9, "leather #3a2a1e", .1).move(1.0, 0, -.05)]
        half = x0 + w * 1.12
    p = join(out)
    q = p.v[:, 1] / R
    p.v = np.stack([(R + p.v[:, 0]) * np.cos(q) - R, (R + p.v[:, 0]) * np.sin(q), p.v[:, 2]], 1)
    return p, half


def wear_goggles(o, b, kind="flying", on="helmet", z=6.0, mt=None, strapm="canvas #3a382e", back=None, lens=None):
    """goggles pushed up on the front of a hat (Skin b) or on='eyes', with their elastic band round the back"""
    s = o["seat"]
    if on == "eyes":
        p, half = goggles(kind, mt, lens, 8.2)
        c = s.back([(8.75, 0, 2.0)])[0]
        p.v = p.v @ rot("y", 0).T + c
        a = np.linspace(52, 308, 60)
        zz = np.interp(np.abs(a - 180), (0, 128), (back if back is not None else c[2] + 1.0, c[2]))
        u = np.maximum(np.linalg.norm(hug(s, a, zz, .9)[:, :2], axis=1), np.linalg.norm(b.at(a, np.maximum(zz, b.P[0, :, 2].min() + .1), .12)[0][:, :2], axis=1) if b is not None else 0)
        L = np.stack([np.cos(np.radians(a)) * u, np.sin(np.radians(a)) * u, zz], 1)
        W = unit(L * (1, 1, 0))
        return join([p, strip(path(L, 60), W, 2.2, .14, strapm)])
    q, w = b.at(0, z)
    r = np.linalg.norm(b.at(28, z)[0][:2] - b.at(-28, z)[0][:2]) / 2 / math.sin(math.radians(28))
    p, half = goggles(kind, mt, lens, r * .93)
    p.v = p.v @ facing(w)[0].T + q + w * .12
    e = math.degrees(half / r) * .98
    a = np.linspace(e, 360 - e, 72)
    zz = np.interp(np.abs(a - 180), (0, 180 - e), (back if back is not None else z - 3.5, z + .2))
    L, W = b.at(a, zz, .10)
    return join([p, strip(L, W, 2.2, .14, strapm)])


# ---------------------------------------------------------------- steel helmets
# rows from the edge to the top: (radius, height), each a number, (front, side, back) or {angle: value}
def _dome(f, s, b, H, z0=3.4, k=1.0):
    """upper part of a helmet above z0 with the half axes f s b there"""
    return [((f * q, s * q, b * q) if q else 0, z0 + (H - z0) * h) for q, h in ((1, 0), (.955 * k, .33), (.82 * k, .64), (.545, .875), (.27, .97), (0, 1))]


STEEL = dict(
    m1=dict(front=4.6, back=2.2, rows=[({0: 14.75, 40: 13.75, 70: 12.55, 95: 12.5, 130: 13.3, 180: 13.95}, {0: .45, 32: .0, 60: -1.5, 85: -2.8, 120: -3.0, 180: -2.5}), ({0: 14.0, 40: 13.2, 70: 12.0, 95: 11.95, 130: 12.8, 180: 13.4}, {0: .75, 32: .4, 60: -1.0, 85: -2.2, 120: -2.4, 180: -1.9}),
                                       ((13.4, 11.7, 13.05), (1.8, -.7, -.6))] + _dome(13.2, 11.55, 12.9, 13.3)),
    m35=dict(front=4.6, back=2.2, rows=[({0: 15.4, 25: 15.1, 45: 14.1, 58: 13.0, 70: 12.8, 90: 13.4, 120: 14.5, 150: 15.3, 180: 15.6}, {0: .9, 25: .55, 45: -.35, 56: -1.7, 68: -4.3, 80: -5.4, 110: -5.6, 150: -5.1, 180: -4.9}),
                                        ({0: 14.4, 25: 14.1, 45: 13.2, 60: 12.1, 90: 12.5, 120: 13.3, 180: 14.3}, {0: 1.55, 25: 1.3, 45: .7, 58: -.5, 70: -2.2, 90: -2.7, 180: -2.4}), ({0: 13.5, 45: 12.55, 65: 11.6, 90: 11.75, 135: 12.7, 180: 13.3}, {0: 2.25, 45: 1.95, 65: .9, 90: .1, 180: .2})] + _dome(13.1, 11.45, 12.95, 13.3, 3.9)),
    m16=dict(front=4.8, back=2.4, rows=[({0: 16.2, 25: 15.7, 42: 14.6, 55: 13.2, 66: 12.8, 90: 13.7, 120: 15.2, 150: 16.2, 180: 16.5}, {0: .7, 25: .3, 42: -.6, 54: -2.2, 66: -5.4, 80: -6.6, 110: -6.9, 150: -6.3, 180: -6.0}),
                                        ({0: 14.8, 25: 14.4, 45: 13.4, 58: 12.2, 90: 12.7, 120: 13.7, 180: 14.8}, {0: 1.6, 25: 1.3, 45: .5, 58: -.9, 70: -3.0, 90: -3.6, 180: -3.2}), ({0: 13.6, 45: 12.7, 62: 11.8, 90: 11.9, 135: 12.9, 180: 13.5}, {0: 2.5, 45: 2.1, 62: .9, 90: -.2, 180: -.1})] + _dome(13.2, 11.6, 13.05, 14.2, 4.0)),
    m38=dict(front=4.8, back=2.3, rows=[({0: 13.9, 60: 12.6, 90: 12.5, 180: 13.7}, {0: 1.4, 45: .5, 75: -1.4, 110: -2.2, 180: -2.5}), ({0: 13.4, 60: 12.1, 90: 11.95, 180: 13.2}, {0: 1.9, 45: 1.2, 75: -.5, 110: -1.3, 180: -1.6})] + _dome(13.05, 11.6, 12.9, 13.3)),
    brodie=dict(front=6.7, back=5.0, rows=[((15.7, 14.5, 15.5), (-1.9, -2.1, -1.9)), ((14.4, 13.0, 14.2), (-1.3, -1.4, -1.3)), ((12.9, 11.3, 12.8), (-.45, -.45, -.45)), ((12.05, 10.45, 11.95), (.9, .9, .9)), ((11.65, 10.1, 11.55), 2.7), ((10.6, 9.2, 10.5), 5.2), ((8.6, 7.5, 8.5), 7.2), ((5.4, 4.7, 5.4), 8.65), ((2.6, 2.3, 2.6), 9.2), (0, 9.35)]),
    turtle=dict(front=5.4, back=3.4, rows=[({0: 14.9, 45: 14.1, 90: 13.7, 135: 14.9, 180: 15.6}, {0: .1, 45: -.4, 90: -2.2, 135: -2.9, 180: -2.8}), ({0: 13.6, 45: 13.0, 90: 12.5, 135: 13.4, 180: 14.0}, {0: .8, 45: .4, 90: -1.2, 135: -1.7, 180: -1.7}), ((12.9, 11.6, 12.9), (1.9, .5, 0))] + _dome(12.6, 11.2, 12.4, 11.3, 3.2)),
    para=dict(front=4.9, back=2.5, rows=[({0: 13.3, 90: 11.95, 180: 13.1}, {0: 1.3, 45: .7, 85: -1.4, 125: -2.2, 180: -2.4})] + _dome(13.15, 11.75, 13.0, 13.2, 2.6)),
    m33=dict(front=5.0, back=2.5, rows=[({0: 14.7, 40: 13.9, 90: 12.8, 135: 13.8, 180: 14.4}, {0: .8, 40: .1, 70: -1.9, 95: -3.3, 130: -3.5, 180: -3.0}), ({0: 13.7, 40: 13.1, 90: 12.05, 135: 12.9, 180: 13.5}, {0: 1.5, 40: .9, 70: -.9, 95: -2.1, 130: -2.3, 180: -1.9})] + _dome(13.0, 11.6, 12.8, 13.3, 2.8)),
    ssh40=dict(front=4.8, back=2.4, rows=[({0: 14.9, 40: 14.0, 90: 12.75, 135: 13.6, 180: 14.3}, {0: .5, 40: -.1, 70: -1.7, 95: -2.7, 130: -2.9, 180: -2.7}), ({0: 13.9, 40: 13.2, 90: 12.1, 135: 12.9, 180: 13.5}, {0: 1.3, 40: .8, 70: -.8, 95: -1.6, 180: -1.6})] + _dome(13.05, 11.7, 12.9, 13.6, 2.6, 1.01)),
    ssh36=dict(front=4.8, back=2.4, rows=[({0: 15.3, 35: 14.7, 60: 13.4, 90: 14.6, 120: 15.4, 180: 15.2}, {0: .3, 35: -.2, 60: -1.8, 85: -4.6, 120: -4.9, 180: -4.0}), ({0: 14.1, 40: 13.3, 60: 12.4, 90: 12.7, 120: 13.5, 180: 14.0}, {0: 1.2, 40: .7, 60: -.7, 85: -2.4, 180: -2.1}), ((13.1, 11.7, 13.0), (2.2, .2, .2))] + _dome(12.9, 11.45, 12.8, 12.9, 3.4)),
    vz34=dict(front=5.0, back=2.4, rows=[({0: 13.3, 90: 11.8, 180: 13.0}, {0: 1.5, 45: .8, 80: -2.0, 110: -3.2, 180: -3.3})] + _dome(13.2, 11.65, 12.95, 14.1, 2.4)))


def combline(P, l=(48, 112), w=1.45, h=1.9, mt="steel"):
    """pressed ridge along the top of a helmet (Adrian, SSh-36) from the elevation l[0] in front to l[1]"""
    B, Nn = ridge(P, l[0], l[1], 25)
    u = np.linspace(-1, 1, 25)
    e = np.clip(1 - np.abs(u) ** 3.0, 0, 1) ** .62
    q = [(-1.25, -.12), (-1.06, .02), (-.96, .30), (-.80, .74), (-.45, .98), (0, 1.04), (.45, .98), (.80, .74), (.96, .30), (1.06, .02), (1.25, -.12)]
    return grid(np.stack([B + np.outer(y * w * (.45 + .55 * e), (0, 1, 0)) + Nn * (z * h * e if z > 0 else z + 0 * e)[:, None] for y, z in q]), mat=mt)


def tucked(b, items, z, seed=0):
    """what soldiers keep under the helmet band: cigarettes, bottle, cards, cartridges, matches"""
    out = []
    for i, k in enumerate(items if isinstance(items, (list, tuple)) else items.split(",")):
        a = (62, -58, 118, -115)[i % 4]
        if k == "cigarettes":
            p = box(2.1, 5.3, 7.0, "paper #ddd8c8", .12).move(1.05, 0, .8) + box(2.14, 5.34, 2.2, "paper #8f2a20", .12).move(1.05, 0, -.4) + join([cyl(.36, 1.0, 8, "paper #d9cba8").move(.6 + .5 * (j % 2), -1.6 + j * .8, 4.4) for j in range(4)])
        elif k == "bottle":
            p = lathe([(0, 0), (1.35, 0), (1.45, .2), (1.45, 5.0), (1.1, 5.7), (.75, 5.9)], 18, "plain #4a5236 rough=.45") + cyl(.85, 1.3, 14, "plain #d8d3c4 rough=.5").move(0, 0, 6.4)
            p = p.scale((.8, 1, 1)).move(1.15, 0, -2.6)
        elif k == "cards":
            p = box(.08, 5.8, 8.6, "paper #e0dccd", .02).rot("x", 6).move(.3, 0, .8) + plate([(0, 1.3), (1.0, .1), (.75, -.6), (.25, -.35), (.4, -1.2), (-.4, -1.2), (-.25, -.35), (-.75, -.6), (-1.0, .1)], .05, "paint #17161a rough=.6", plane="yz").rot("x", 6).move(.38, 0, 1.4)
        elif k == "cartridges":
            p = join([lathe([(0, 0), (.6, 0), (.6, 4.2), (.42, 5.0), (.40, 5.6), (.25, 6.6), (0, 7.1)], 12, "brass").move(.7, -1.6 + 1.3 * j, -2.4) for j in range(3)])
        else:
            p = box(1.0, 4.0, 3.2, "paper #6a5a3a", .1).move(.5, 0, 0)
        out.append(b.stick(p, a, z, .05))
    return join(out)


@hat("m1", color="olive", shape="m1", rim="roll", strap="rim", strap2="back", lining="web")
def steel(o):
    """helmets of steel. shape: STEEL (or rows=[(radius, height), ...]) | rim (roll, raw) | cover (camouflage name, colour or cloth) covering (pleats) net (True or colour) foliage (number) leafkind band (elastic, colour) tuck | camo ("#..,#.." painted) mark (badge painted or fixed on the front) markw markz marks (angles) stripe | comb vents (lug, bushing, slot) rivets=(count, height) | goggles gogz | lining (leather, web, pads, None) | strap: under, chin, rim (over the front), back, y (paratroopers), None; strap2 a second one; strapm (leather, web)"""
    k = STEEL[o.shape]
    s = o.sit(k["front"], k["back"], gap=1.2, n=96)
    rows = o.rows or k["rows"]
    w = o.wear
    c = o.color
    mt = c if c.split()[0] in mat.KINDS or c in mat.DEFINED else "paint %s wear=%.2f dirt=%.2f rough=%.2f%s" % (hexof(c), .12 + w * .75, w * .9, o.rough or .72, " camo=%s size=%s soft=.03" % (o.camo, o.camosize or .55) if o.camo else "")
    P = skin([po(r, z, s.n) for r, z in rows], [3] * 2 + [4] * (len(rows) - 3))
    if o.brim:                                                  # visor and neck guard of their own (Adrian)
        bw, sl = o.brim
        B = brim(P[0, :, :2] @ np.array([[1, 0], [0, 1]]) if False else np.linalg.norm(P[0, :, :2], axis=1), vals(bw, s.n), vals(sl, s.n), bend=(0, .2), roll=(.7, 1), curl=vals(o.curl or 0, s.n), steps=8)
        P = np.concatenate([B, P[1:]])
    b = Skin(P)
    H = P[-1, 0, 2]
    e, Ne = P[0], normals(P)[0]
    out = [shell(P, .16, (mt, mt, mt), 2)]
    if o.rim != "raw":
        out.append(tube(e - Ne * .08, o.rimr or .19, 8, o.rimm or mt, closed=True))
    if o.comb:
        out.append(combline(P, o.comb, *(o.combs or (1.15, 1.9)), mt))
    if o.vents and not o.cover:
        va, vz = o.venta or 84, o.ventz or 5.6
        v = {"lug": lathe([(1.05, -.15), (1.05, .5), (.95, .62), (.62, .66), (.60, 1.5), (.52, 1.62), (.25, 1.62), (.22, 1.2)], 16, mt, "x"), "bushing": lathe([(.62, -.05), (.62, .12), (.52, .20), (.30, .20), (.26, .04), (.26, -.12)], 14, mt, "x"),
             "slot": lathe([(.95, -.05), (.62, .14), (.42, .22), (.28, .18), (.24, -.02)], 14, mt, "x")}[o.vents]
        out += [b.stick(v, x, vz, .02) for x in (o.ventas or (va, -va))]
    if o.rivets and not o.cover:
        for a, z in o.rivets:
            out.append(b.stick(lathe([(.55, -.04), (.52, .10), (.30, .20), (0, .24)], 12, mt, "x"), a, z, .01))
            if a not in (0, 180):
                out.append(b.stick(lathe([(.55, -.04), (.52, .10), (.30, .20), (0, .24)], 12, mt, "x"), -a, z, .01))
    top = b
    if o.cover:
        cl = camo(o.cover, w) if o.cover in CAMO else stuff(o.cover, "canvas", w)
        Q = pulled(P, .22, .16, o.seed)
        out.append(sheet(Q, cl))
        top = Skin(Q[4:])
        for x in (o.coverseam if o.coverseam is not None else (0, 180)):
            L, u = top.at(np.full(24, float(x)), v=np.linspace(.04, .985, 24), off=.01)
            out.append(strip(L, u, .55, .07, cl))
            if w < .9:
                out.append(stitches(L + np.cross(u, (0, 0, 1.0)) * .14, u, .5, .3, .025, stuff("#6b6547", "linen")))
    if o.net:
        out.append(net(top, o.netstep or 2.5, .062, stuff(o.net if isinstance(o.net, str) else "#55523a", "linen"), seed=o.seed))
        out.append(tube(top.at(np.arange(0, 360, 4.0), P[0].min(0)[2] * 0 + np.interp(np.arange(0, 360, 4.0), np.append(np.degrees(angles(s.n)), 360), np.append(P[0, :, 2], P[0, :1, 2])) + .5, .12)[0], .09, 5, stuff("#4a4833", "linen"), closed=True))
    bz = o.bandz or 3.2
    if o.band:
        lo = vals((bz, bz - 1.2, bz - 1.2), s.n)
        out.append(top.band({0: bz, 90: bz - 1.4, 180: bz - 1.2}, {0: bz + 1.7, 90: bz + .3, 180: bz + .5}, .11, stuff(o.band if isinstance(o.band, str) else "#3c402c", "canvas"), 3))
    if o.tuck:
        out.append(tucked(top, o.tuck, bz + .2, o.seed))
    if o.foliage:
        kd = o.leafkind or "leaves"
        out.append(foliage(top, int(o.foliage), (.2, 7.5), o.leafsize or 4.2, o.leafc or (("#4b5a2a", "#5f6a34", "#6f6238") if "scrim" not in kd else ("#4a5030", "#6b5a3a", "#7d7048")), kd, o.seed))
    if o.mark:
        mw, mz = o.markw or 4.0, o.markz or 6.2
        for x in o.marks or (0,):
            if o.mark == "medic":
                q = disc(mw * .85, ("#d9d5c8",), 0).scale((.35, 1, 1)) + box(.1, mw * 1.05, mw * .36, "paint #9c1c18", .02).move(.12, 0, 0) + box(.1, mw * .36, mw * 1.05, "paint #9c1c18", .02).move(.12, 0, 0)
            else:
                q = badge(o.mark, mw, mt if o.markon == "relief" else None)
                q = q.scale((1 if o.markon else .3, 1, 1))
            out.append(top.lay(q, x, mz, .05))
    if o.stripe:
        out.append(top.lay(box(.08, 1.1 if o.stripeup else 4.6, 4.6 if o.stripeup else 1.1, "paint %s wear=.4" % hexof(o.stripe), .03), o.stripea or 0, o.markz or 7.0, .05))
    if o.goggles:
        out.append(wear_goggles(o, top, o.goggles, "eyes" if o.gogz == "eyes" else "helmet", o.gogz if o.gogz not in (None, "eyes") else 5.4, o.gogm))
    if o.lining:
        lc = o.liningm or ("leather #6b4a30 rough=.55" if o.lining != "black" else "leather #1c1815")
        out.append(liner(o, "leather" if o.lining == "black" else o.lining, lc))
        if o.lining == "web":
            out.append(shell(P[3:] - normals(P)[3:] * .30, .12, ("paint #4b4e33", "paint #6d6a4a", "paint #4b4e33"), 1))
    sm = o.strapm or ("canvas #7d7449" if o.lining == "web" else "leather #3a2415")
    sm = {"web": "canvas #7d7449", "leather": "leather #3a2415", "black": "leather #17120f"}.get(sm, sm)
    ez = lambda a: np.interp(np.asarray(a, float) % 360, np.append(np.degrees(angles(s.n)), 360), np.append(P[0, :, 2], P[0, :1, 2]))
    for i, st in enumerate((o.strap, o.strap2)):
        if not st:
            continue
        sx = o.strapx if o.strapx is not None else 1.0
        if st == "rim":                                         # liner strap over the front of the shell
            a = np.linspace(-88, 88, 45)
            L, u = top.at(a, ez(a) + np.interp(np.abs(a), (0, 40, 88), (1.7, 1.5, .5)), .08)
            m2 = o.strapm or "leather #3a2415"
            out.append(strip(L, u, 1.3, .13, {"web": "canvas #7d7449", "leather": "leather #3a2415"}.get(m2, m2)))
            q = buckle(1.6, 1.7, "park", .10)
            out.append(top.stick(q.rot("x", 90), 34, float(ez(34)) + 1.5, .2))
        elif st == "back":                                      # web strap hooked together behind
            a = np.linspace(78, 282, 53)
            L, u = top.at(a, ez(a) + np.interp(np.abs(a - 180), (0, 60, 102), (2.2, 1.6, .2)), .09)
            out.append(strip(L, u, 1.7, .15, "canvas #7d7449" if not o.strapm else sm))
            out.append(top.stick(box(.35, 2.6, 2.0, "park", .12).move(.1, 0, 0), 186, float(ez(186)) + 2.2, .15))
        elif st == "y":
            y0 = float(np.linalg.norm(P[len(P) // 6, s.n // 4, :2])) - 1.0
            for x in (3.6, -3.4):
                j = s.put([(x, y0 * (.97 if x > 0 else .95), .4)])[0]
                q = np.array([1.2, 7.9, -3.4])
                for sg in (1, -1):
                    L = np.linspace(j, q, 10) * (1, sg, 1)
                    L = L + grade(L) * np.maximum(0, .25 - flesh(L))[:, None]
                    out.append(s.back(L)) if False else o["late"].append(strip(L, grade(L), 1.3, .15, sm))
            P2, u2 = loop((1.2, 7.9, -3.2), "chin" if o.cup else "under", .2)
            o["late"].append(strip(P2, u2, 1.5, .16, sm))
            if o.cup:
                h = len(P2) // 2
                o["late"].append(strip(P2[h - 7:h + 8], u2[h - 7:h + 8] + 0, 3.6, .3, sm))
        else:
            y0 = float(np.linalg.norm(P[len(P) // 6, s.n // 4, :2])) - .7
            chinstrap(o, (sx, y0, .6), st, o.strapw or 1.6, .16, sm, o.buck if o.buck is not None else "park")
    z = [float(P[0, i, 2]) for i in (0, s.n // 4, s.n // 2)]
    cover(o, max(z[0], .2), max(z[1], -1.5), max(z[2], -1.5))
    return out


W_ = dict(strap="under", strap2=None)
also("m1 bare", "m1", strap2=None)
also("m1 net", "m1", net="#5a5638", strap="under", strap2=None)
also("m1 net foliage", "m1 net", foliage=16)
also("m1 frog", "m1", cover="frog", strap="under", strap2=None)
also("m1 mitchell", "m1", cover="mitchell", band="#3c402c", strap=None, strap2=None)
also("m1 vietnam", "m1 mitchell", tuck="cigarettes,bottle", wear=.55)
also("m1 erdl", "m1 mitchell", cover="erdl")
also("m1 medic", "m1", mark="medic", marks=(0, 90, 180, -90), markw=3.4, markz=6.6)
also("m1 para", "m1", net="#5a5638", strap="y", strap2=None, cup=1, strapm="web")
also("m1 liner", "m1", rough=.45, strap="rim", strap2=None, color="#474a30")
also("m1 latin", "m1", color="#4f5336", strap="under", strap2=None, strapm="web")
also("m1917", "m1", shape="brodie", color="#5a5638", strap="under", strap2=None, strapm="leather", lining="black", rim="roll", rimr=.15)
also("brodie", "m1917", color="#605a38", strapm="web", rivets=[(90, .9)])
also("brodie net", "brodie", net="#5d5638", strap="under")
also("brodie scrim", "brodie net", foliage=46, leafkind="scrim", leafsize=4.6)
also("brodie ww1", "brodie", color="#5b5a3a", cover=None, strapm="leather")
also("brodie cover", "brodie", cover="sack #8a7a52")
also("brodie desert", "brodie", color="#a08c5c", wear=.5)
also("turtle", "brodie", shape="turtle", rivets=None, color="#4c4e33", lining="black", net="#4f4c34")
also("para british", "brodie", shape="para", rivets=[(64, 1.0), (180, 1.0)], color="#4f5034", strap="y", cup=1, net="#57553a", rimm="rubber")
also("para british cover", "para british", net="#4a4a30", foliage=40, leafkind="scrim")
also("stahlhelm m16", "m1", shape="m16", color="#5c6450", vents="lug", venta=74, ventz=4.8, rivets=[(24, 2.6), (150, 2.4)], strap="under", strap2=None, strapm="leather", lining="leather")
also("stahlhelm m16 camo", "stahlhelm m16", color="#5f6a48", camo="#6a4a30,#a0823f", camosize=.75, wear=.4)
also("stahlhelm austrian", "stahlhelm m16", color="#6b5f42", strapm="canvas #8a8158")
also("stahlhelm", "stahlhelm m16", shape="m35", color="#4e5548", vents="bushing", venta=74, ventz=4.8, rivets=[(26, 2.6), (152, 2.5)])
also("stahlhelm m35", "stahlhelm")
also("stahlhelm m42", "stahlhelm", rim="raw", color="#4d5247", vents="slot")
also("stahlhelm splinter", "stahlhelm", cover="splinter")
also("stahlhelm net", "stahlhelm", net="#57543c")
also("stahlhelm foliage", "stahlhelm net", foliage=18)
also("stahlhelm desert", "stahlhelm", color="#b09a68", wear=.5)
also("stahlhelm winter", "stahlhelm", color="#c9c6ba", wear=.75)
also("stahlhelm para", "stahlhelm", shape="m38", strap="y", color="#555b4a", venta=66, ventz=6.2)
also("stahlhelm para splinter", "stahlhelm para", cover="splinter", band="#5c573d")
also("adrian", "m1", shape="adrian", brim=((4.4, 1.5, 4.6), (-24, -52, -40)), color="horizon", comb=(50, 122), mark="grenade", markon="relief", markw=4.6, markz=5.4, strap="under", strap2=None, strapw=1.1, strapm="leather #4a2f1c", lining="black", rough=.5)
also("adrian khaki", "adrian", color="#6b6742")
also("adrian mustard", "adrian", color="#92794a")
also("adrian chasseur", "adrian", mark="horn", color="#3a4560")
also("adrian artillery", "adrian", mark="cannons")
also("adrian colonial", "adrian khaki", mark="anchor", markw=3.6)
also("adrian tank", "adrian khaki", brim=((.7, .7, 4.4), (-60, -60, -44)), pad=1)
also("adrian cover", "adrian", cover="linen #8f927a", mark=None)
also("adrian russian", "adrian", mark="eagle double", color="#6e6a48", markw=5.4)
also("italian m33", "m1", shape="m33", color="#5d6350", rivets=[(72, 7.2), (180, 7.0)], strap="under", strap2=None, strapm="leather #5a4a34", lining="pads")
also("italian m33 cover", "italian m33", cover="telo")
also("italian desert", "italian m33", color="#a8925e")
also("ssh-40", "m1", shape="ssh40", color="#4c5238", rivets=[(28, 3.4), (90, 2.6), (152, 2.6)], strap="under", strap2=None, strapm="canvas #6b6340", lining="pads")
also("ssh-40 star", "ssh-40", mark="star #8e1512", markw=4.2)
also("ssh-40 winter", "ssh-40", color="#cbc8bc", wear=.75)
also("ssh-40 net", "ssh-40", net="#57543a", foliage=12, leafkind="scrim+leaves")
also("ssh-36", "ssh-40", shape="ssh36", comb=(76, 104), combs=(1.3, 1.1), mark="star #8e1512", markw=5.4, rivets=[(60, 3.2), (150, 3.0)])
also("czech vz34", "ssh-40", shape="vz34", color="#6a6a44", rivets=[(60, 4.0), (180, 4.0)], strapm="leather")
STEEL["adrian"] = dict(front=5.8, back=3.8, rows=[((12.15, 10.45, 12.15), 0), ((11.95, 10.25, 11.95), 2.2), ((11.3, 9.7, 11.3), 4.6), ((9.6, 8.3, 9.6), 7.4), ((6.6, 5.7, 6.6), 9.5), ((3.3, 2.9, 3.3), 10.5), (0, 10.8)])


# ---------------------------------------------------------------- caps of cloth: service caps, kepis, field caps, sailor caps
def m_tweed(nm, c, c2="#c9bd9c", rib=.05, wear=.3, seed=0, plaid=None):
    """woven tweed: herringbone in two tones with coloured flecks, plaid = colour of a faint window check"""
    n = mat.Net(nm)
    c, d = mat.rgb(c), mat.rgb(hexof(c2))
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    z = n.math("PINGPONG", u, rib * 2.2)
    h = n.ramp(n.math("PINGPONG", n.math("ADD", n.math("DIVIDE", v, rib * .5), n.math("DIVIDE", z, rib * .5)), .5), .15, .35)
    col = n.mix(n.math("MULTIPLY", h, .55), c, mat.toward(c, d, .55))
    col = n.mix(n.ramp(n.noise(1.4, 4, .6, seed=seed), .35, .7), col, n.mix(.5, col, mat.shade(c, .6)))
    fl = n.noise(70, 2, .6, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(fl, .66, .72), .7), col, mat.toward(c, mat.rgb("#b06a2c"), .6))
    col = n.mix(n.math("MULTIPLY", n.ramp(fl, .34, .28), .6), col, mat.shade(c, .3))
    if plaid:
        q = n.math("MAXIMUM", *(n.ramp(n.math("PINGPONG", x, .22), .012, .004) for x in (u, v)))
        col = n.mix(n.math("MULTIPLY", q, .6), col, mat.rgb(hexof(plaid)))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .03, .5), wear), col, mat.shade(d, .8))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, mat.shade(c, .35))
    return n.finish(col, .95, 0, n.bump(n.noise(45, 3, .7, seed=seed), .4, .012, n.bump(h, .35, .012)), Sheen_Weight=.3, Sheen_Tint=mat.shade(d, 1.0), Specular_IOR_Level=.2)


OWN["tweed"] = m_tweed


def fabric(o, c=None, kind=None):
    """material of a cap: wool felt cotton canvas ... or knit, tweed, oilcloth, nap"""
    c, k = c or o.color, kind or o.stuff or "wool"
    if c.split()[0] in CAMO or c.split()[0] in mat.KINDS or c in mat.DEFINED:
        return stuff(c, "cotton", o.wear)
    if k == "knit":
        return own("knit", c, wear=round(o.wear, 2), rib=o.rib or .05)
    if k == "tweed":
        return own("tweed", c, wear=round(o.wear, 2), c2=hexof(o.tweed2 or "#b5aa8c"), **({"plaid": hexof(o.plaid)} if o.plaid else {}))
    if k == "oilcloth":
        return patent(c, o.wear, rough=.36)
    return nap(c, o.wear) if k == "nap" else stuff(c, k, o.wear)


# rows from the lower edge to the top: (part of the head's width, cm added to it, height, shift forwards); every value a number, (front, side, back) or {angle: value}
CAPS = dict(
    service=dict(front=4.8, back=3.0, sharp=(1, 2), rows=[(1, .05, 0), (1, .15, 4.3), (1, (2.9, 3.0, 2.0), (9.3, 7.3, 6.3)), (.93, (2.8, 2.9, 1.9), (9.6, 7.7, 6.6)), (.55, (1.0, 1.0, .6), (8.7, 8.0, 7.6)), (0, 0, 8.0)]),
    khaki=dict(front=4.8, back=3.0, sharp=(1,), rows=[(1, .05, 0), (1, .15, 4.2), (1, (2.1, 2.7, 1.9), (7.4, 6.5, 6.0)), (.92, (1.9, 2.6, 1.8), (8.3, 7.5, 6.9)), (.55, (.8, 1.0, .6), (8.9, 8.5, 8.1)), (0, 0, 8.6)]),
    furazhka=dict(front=4.8, back=3.0, sharp=(1, 2), rows=[(1, .05, 0), (1, .12, 4.0), (1, (1.9, 2.4, 1.6), (7.8, 6.8, 6.3)), (.93, (1.8, 2.3, 1.5), (8.2, 7.3, 6.8)), (.5, (.6, .8, .5), (8.6, 8.2, 8.0)), (0, 0, 8.2)]),
    round=dict(front=4.8, back=3.2, sharp=(1,), rows=[(1, .05, 0), (1, .1, 3.4), (1, (1.0, 1.3, 1.0), (6.0, 5.7, 5.9)), (.90, (.9, 1.1, .9), (7.0, 6.8, 6.9)), (.45, .3, 7.9), (0, 0, 8.0)]),
    disc=dict(front=4.8, back=3.4, sharp=(1, 2), rows=[(1, .05, 0), (1, .1, 3.5), (1, 3.3, 5.7), (.95, 3.3, 6.5), (.55, 1.2, 7.4), (0, 0, 7.6)]),
    bachi=dict(front=5.0, back=3.4, sharp=(1,), rows=[(1, .05, 0), (1, .1, 3.0), (1, 1.6, 4.9), (.92, 1.5, 6.2), (.5, .5, 7.3), (0, 0, 7.4)]),
    bowl=dict(front=5.2, back=3.4, sharp=(), rows=[(1, .05, 0), (1, .05, 3.0), (.94, 0, 6.4), (.73, 0, 8.4), (.40, 0, 9.3), (0, 0, 9.6)]),
    kepi=dict(front=5.0, back=3.0, sharp=(3, 4), rows=[(1, .05, 0), (1, .12, 3.9), (.92, 0, (6.4, 7.0, 7.6), .4), (.80, 0, (8.8, 9.7, 10.8), 1.1), (.73, 0, (8.35, 9.2, 10.2), 1.1), (0, 0, 9.0, 1.1)]),
    kepi_high=dict(front=5.0, back=3.0, sharp=(3, 4), rows=[(1, .05, 0), (1, .12, 4.0), (.92, 0, (7.6, 8.2, 8.8), .3), (.82, 0, (11.4, 12.2, 13.2), .8), (.75, 0, (10.9, 11.7, 12.6), .8), (0, 0, 11.5, .8)]),
    mcdowell=dict(front=5.0, back=2.8, sharp=(3, 4), rows=[(1, .05, 0), (1, .1, 3.7), (.89, 0, (5.4, 6.9, 8.6), .9), (.72, 0, (7.0, 9.2, 11.6), 2.2), (.65, 0, (6.75, 8.7, 10.9), 2.2), (0, 0, 8.7, 2.2)]),
    forage=dict(front=5.0, back=2.6, sharp=(3, 4), rows=[(1, .05, 0), (1, .1, 3.8), (.90, (.5, 0, .2), (6.0, 8.0, 9.6), 1.2), (.68, 0, (7.4, 10.6, 13.9), 3.9), (.61, 0, (7.2, 10.2, 13.2), 3.9), (0, 0, 10.2, 3.9)]),
    m43=dict(front=5.0, back=3.0, sharp=(4,), rows=[(1, .05, 0), (1, .1, 4.8), (.97, 0, (8.4, 8.0, 8.4)), (.86, 0, (10.8, 9.7, 10.0)), (.79, 0, (11.1, 10.0, 10.2)), (.40, 0, (10.2, 9.7, 9.9)), (0, 0, 9.8)]),
    tropic=dict(front=5.0, back=3.0, sharp=(4,), rows=[(1, .05, 0), (1, .1, 4.8), (.98, 0, (9.0, 7.6, 7.8)), (.86, 0, (11.6, 9.3, 9.4)), (.78, 0, (11.8, 9.6, 9.6)), (.40, 0, (10.0, 9.2, 9.3)), (0, 0, 9.3)]),
    austrian=dict(front=5.0, back=3.0, sharp=(4,), rows=[(1, .05, 0), (1, .1, 4.8), (.97, .1, (8.0, 7.8, 8.2)), (.88, 0, (10.0, 9.6, 10.2)), (.80, 0, (10.3, 9.9, 10.5)), (.40, 0, 10.1), (0, 0, 10.0)]),
    patrol=dict(front=5.2, back=3.2, sharp=(4,), rows=[(1, .05, 0), (1, .1, 4.0), (.98, .1, (7.6, 7.4, 7.4)), (.93, .1, (9.0, 8.7, 8.6)), (.86, 0, (9.4, 9.1, 9.0)), (.45, 0, 9.5), (0, 0, 9.5)]),
    utility=dict(front=5.2, back=3.2, sharp=(3,), points=8, rows=[(1, .05, 0), (1, .1, 4.4), (1, .45, (7.4, 7.2, 7.2)), (.98, .55, (9.2, 8.8, 8.7)), (.5, 0, 9.3), (0, 0, 9.3)]),
    bigeard=dict(front=5.2, back=3.0, sharp=(), rows=[(1, .05, 0), (1, .1, 4.4), (.93, 0, (8.4, 8.0, 8.0)), (.74, (.4, -.6, .4), (11.2, 9.9, 9.8)), (.38, (.6, -1.6, .6), (11.8, 10.7, 10.4)), (0, 0, 10.7)]),
    flat=dict(front=5.2, back=2.6, sharp=(), rows=[(1, .05, 0), (1, .1, 2.2), (1, (3.8, 2.9, .9), (2.5, 4.2, 5.6)), (.95, (3.4, 2.7, .8), (3.9, 6.2, 7.6)), (.55, (1.6, 1.2, .3), (7.2, 8.4, 8.9)), (0, 0, 9.0)]),
    newsboy=dict(front=5.0, back=2.8, sharp=(1,), gores=8, rows=[(1, .05, 0), (1, .1, 3.0), (1, (3.8, 3.9, 2.8), (4.2, 5.0, 5.6)), (.94, (3.6, 3.7, 2.6), (6.4, 7.0, 7.2)), (.5, 1.2, 9.0), (0, 0, 9.4)]),
    budenovka=dict(front=5.0, back=2.8, sharp=(), gores=6, rows=[(1, .05, 0), (1, .1, 4.8), (.93, 0, 8.8), (.68, 0, 12.0), (.33, 0, 14.9), (.13, 0, 17.0), (.075, 0, 18.4), (0, 0, 18.8)]),
    ushanka=dict(front=5.0, back=2.8, sharp=(), gores=4, rows=[(1, .35, 0), (1, .45, 5.0), (.97, .3, 8.6), (.80, .2, 11.0), (.42, 0, 12.0), (0, 0, 12.2)]),
    pill=dict(front=5.4, back=3.8, sharp=(2, 3), rows=[(1, .05, 0), (1, .08, 3.0), (.98, .05, 6.8), (.93, 0, 7.1), (.5, 0, 7.5), (0, 0, 7.6)]))


def caprows(o, r, rows):
    """points of the rows of a cap over the ring r"""
    n, a = len(r), np.degrees(angles(len(r)))
    out = []
    for row in rows:
        k, g, z, dx = (tuple(row) + (0,))[:4]
        q = np.zeros(n) if np.isscalar(k) and k == 0 else vals(k, n) * r + vals(g, n)
        out.append(po(q, vals(z, n) if np.ndim(q) else z, n) + (dx, 0, 0))
    return out


@hat("service cap", color="khaki", shape="service", band=None, peak=(5.0, 60, 48), peakm="leather #120f0e rough=.22", strap="leather", stuff="wool")
def cap(o):
    """caps of cloth. shape: CAPS (or rows=[...]) | band (colour) bandto (height) | piping (colour) pipes (rows) seams=(angles) seamc | soft (0-1 crumpled) lift (scales the height) tilt | peak=(length, half angle, drop) or None, peakm (material or 'cloth') peaksag peakp (2 round .. 5 square) peakrows (stitching) peaktrim peakup (degrees turned up)
    curtain (heights of a turned up flap: front, side, back or {angle: height}) curtaint flare flapm split buttons | strap (leather, silver, gold ... over the peak, None) buttonm | badge badgew badgez badgea, badge2 ..., cockade cockz cockr, cockade2 cock2z, number | tally (text on the ribbon) tallyc ribbon (tails behind) | pompon pomr pomz | knot (braid on top) | havelock | chin | goggles gogz"""
    k = CAPS[o.shape]
    tl = o.tilt or 0
    s = o.sit(k["front"], k["back"], roll=tl, gap=o.gap or .55, n=96)
    n, r, w0 = s.n, s.r + .08, o.wear
    a = np.degrees(angles(n))
    rows, m = o.rows or k["rows"], fabric(o)
    R = caprows(o, r, rows)
    lift = o.lift or 1.0
    j0 = o.fixed if o.fixed is not None else 1                  # rows that belong to the band
    z1 = float(R[j0][:, 2].mean())
    for q in R[j0 + 1:]:
        q[:, 2] = z1 + (q[:, 2] - z1) * lift
    if k.get("points"):
        for i in (2, 3):
            R[i][:, :2] *= (1 + (.012 if i == 2 else .034) * np.cos(np.radians(a) * k["points"]))[:, None]
    sharp = o.sharp if o.sharp is not None else k["sharp"]
    P = skin(R, 5, sharp)
    zb = R[1][:, 2]
    f = smooth(P[..., 2], zb.max() + .1, zb.max() + 2.5)
    g = o.gores or k.get("gores")
    if g:
        P = P + (unit(P * (1, 1, 0)) * (-.16 * (np.abs(np.cos(np.radians(a) * g / 2)) ** 14)[None] * f)[..., None])
    soft = o.soft if o.soft is not None else .35
    Nn = normals(P)
    P = P + Nn * ((.30 * noise(P * (1, 1, .7), 3.4, o.seed) + .16 * noise(P * (1, 1, .5), 1.5, o.seed + 1)) * (soft * (.6 + w0)) * f)[..., None]
    if o.slump:                                                 # folds where a tall soft crown leans over
        c = np.cos(np.radians(a))
        P = P + Nn * (o.slump * .34 * np.sin(P[..., 2] * 2.1 + 1.2 * noise(P, 3, o.seed)) * np.clip(c, 0, 1)[None] ** .5 * smooth(P[..., 2], z1, z1 + 1.5) * smooth(P[..., 2], 11, 7))[..., None]
    P[1:] = clear(s, P[1:], .45)
    b = Skin(P)
    out = [shell(P, .2, (m, m if o.slump else "cotton #4a443a", m), 1), sweat(b, .22, 2.4, z0=.1)]
    top = P[-1, 0]
    if o.band:
        bt = {0: float(zb[0]), 90: float(zb[n // 4]), 180: float(zb[n // 2])} if o.bandto is None else o.bandto
        bm = own("dice", o.dice.split("|")[0], c2=o.dice.split("|")[1], size=round(.075, 4)) if o.dice else patent(o.band.split()[1] if len(o.band.split()) > 1 else "#121010", w0) if o.band.startswith("patent") else own("galon", o.band, step=.02) if o.stuff == "ribbon" or o.tally else stuff(o.band, o.bandm or "wool", w0)
        out.append(b.band(.06, bt, .13, bm, 3))
    for i, c in (o.pipes or ([(1, o.piping), (2, o.piping)] if o.piping else [])):
        L = R[i] + unit(R[i] * (1, 1, 0)) * .10 if i < 3 else R[i] + (0, 0, .04)
        out.append(tube(L, o.piper or .14, 6, lace(c), closed=True))
    if o.seams or g:
        out.append(seams(b, o.seams or [360 * (i + (.5 if g % 2 == 0 and o.halfgore else 0)) / g for i in range(g)], o.seamv or .34, o.seamv1 or .97, lace(o.seamc) if o.seamc else m, .24 if o.seamc else .16, .10 if o.seamc else .05))
    ft = 0
    outer = b                                                   # the surface the front ornaments lie on
    if o.curtain is not None:
        ch = vals(o.curtain, n)
        fm = fabric(o, o.flapm, o.flapk) if o.flapm or o.flapk else m
        t = o.curtaint or .24
        v = np.linspace(0, 1, 8)
        base = np.stack([b.at(a, .04 + ch * x, .32)[0] for x in v])
        fl = o.flare or 0
        G = base + unit(base * (1, 1, 0)) * (fl * v ** 1.6 + .10 * np.sin(v * PI))[:, None, None]
        if fl:
            G = np.stack([np.concatenate([np.where((v[i] > 0), G[i, :, :2].T, G[i, :, :2].T).T, (.04 + ch * v[i])[:, None]], 1) for i in range(8)])
        G[1:] = G[1:] + normals(G)[1:] * (.10 * noise(G[1:], 3, o.seed + 4) * (soft + .3))[..., None]
        out.append(shell(G, t, (fm, fm, fm), 2, close=True))
        outer = Skin(G)
        if o.curtaintrim:
            out.append(tube(G[-1] + normals(G)[-1] * -.1 + (0, 0, .05), .13, 6, lace(o.curtaintrim), closed=True))
        if o.split:                                             # where the two halves overlap or are cut
            for x in o.split if isinstance(o.split, (tuple, list)) else (0,):
                L, u = outer.at(np.full(10, float(x)), v=np.linspace(.04, .97, 10), off=.02)
                out.append(strip(L, u, .45, .10, fm))
        if o.buttons:
            for x, z in o.buttonat or ((3.2, 1.6), (3.2, 3.6)):
                out.append(outer.stick(button(.58, o.buttonm or "park"), x, z, .02))
        ft = t
    if o.peak:
        pw, half, drop = o.peak
        pm = m if o.peakm == "cloth" else fabric(o, o.peakc, o.stuff) if o.peakm == "cloth2" else o.peakm
        t = o.peakt or (.34 if "cloth" in o.peakm else .20)
        rr = r + .14 + (ft + .25 if o.curtain is not None and not o.peakin else 0)
        z0 = o.peakz if o.peakz is not None else .12
        pk = peak(rr, pw, half, drop, z0, o.peaksp if o.peaksp is not None else .45, t, o.peaksag if o.peaksag is not None else 10, pm, o.peaku or (None if "cloth" in o.peakm else "leather #3f4a34"), o.peaktrim, power=o.peakp or 2.6)
        if o.peakup:                                            # flipped up against the crown
            c = np.array([float(rr[0]), 0, z0])
            pk.v = np.where((pk.v[:, :1] > c[0] - 1.8), (pk.v - c) @ rot("y", -o.peakup).T + c, pk.v)
        out.append(pk)
        if o.peakrows:
            x = np.linspace(-half * .93, half * .93, 31)
            A = np.radians(x)
            q = np.interp(x % 360, np.arange(n + 1) * 360 / n, np.append(rr, rr[0]))
            root = np.stack([q * np.cos(A), q * np.sin(A), 0 * A + z0 + t * .5 + .02], 1)
            d = A * (o.peaksp if o.peaksp is not None else .45)
            g_ = pw * (1 - np.abs(x / half) ** (o.peakp or 2.6)) ** (1 / 1.35)
            for i in range(o.peakrows):
                e = (i + .6) / (o.peakrows + .35)
                fz = np.radians(drop + (o.peaksag if o.peaksag is not None else 10) * e * .5)
                L = root + np.stack([np.cos(d) * np.cos(fz) * g_ * e, np.sin(d) * np.cos(fz) * g_ * e, -np.sin(fz) * g_ * e], 1)
                out.append(stitches(L, np.tile([math.sin(math.radians(drop)), 0, math.cos(math.radians(drop))], (31, 1)), .42, .28, .028, stuff(o.thread or "#a59c80", "linen")))
    if o.strap:
        bm = o.buttonm or "brass"
        kind = "leather" if o.strap in ("leather", "brown") else o.strap
        out.append(frontstrap(outer, r, .75 + (o.strapz or 0), 66, 1.25, "leather #5a3418" if o.strap == "brown" else "leather #17120f", bm, .15, .16, kind, o.slides or (-28, 28)))
    for q, (kd, w, z, x) in enumerate(((o.badge, o.badgew, o.badgez, o.badgea), (o.badge2, o.badge2w, o.badge2z, o.badge2a))):
        if kd:
            z = z if z is not None else (2.4, 7.0)[q]
            if q == 0 and o.badgeon == "top":                   # flat on the round top of a cap that leans forward; badgez = cm behind its front edge
                T = R[-2]
                A = np.linalg.lstsq(np.c_[T[:, :2], np.ones(n)], T[:, 2], rcond=None)[0]
                nn = unit(np.array([-A[0], -A[1], 1.0]))
                e = unit(np.array([-1.0, 0, 0]) + nn * nn[0])
                c0 = T[int(np.argmax(T[:, 0]))]
                g_ = badge(kd, w)
                g_.v = c0 + e * z + np.outer(g_.v[:, 2], e) + np.outer(g_.v[:, 1], np.cross(e, nn)) * (1 if np.cross(e, nn)[1] > 0 else -1) + np.outer(g_.v[:, 0] + .22, nn)
                out.append(g_)
                continue
            on = outer if o.curtain is not None and z < float(np.interp((x or 0) % 360, a, vals(o.curtain, n))) else b
            out.append(on.lay(badge(kd, w), x or 0, z, .16 if on is b and o.band and z < zb.max() else .06))
    for q, (c, z, rr_) in enumerate(((o.cockade, o.cockz, o.cockr), (o.cockade2, o.cock2z, o.cockr))):
        if c:
            z = z if z is not None else (2.3, 6.2)[q]
            on = outer if o.curtain is not None and z < float(vals(o.curtain, n)[0]) else b
            out.append(on.stick(disc(rr_ or 1.15, c.split(","), .22, oval=o.cocko or 1.0), 0, z, .16 if on is b and o.band else .06))
    if o.number:
        out.append(b.lay(letters(str(o.number), o.numberh or 2.4, stuff(o.numberc or "brass", "wool"), .22, .06), 0, o.numberz or 2.1, .16))
    if o.tally:
        out.append(b.lay(letters(o.tally, 1.35, stuff(o.tallyc or "gold", "paint"), .13, .05), 0, float(zb.mean()) * .5, .14))
    if o.ribbon:
        out.append(ribbons(o, b, o.ribbona or 180, o.ribbonz or 1.6, o.ribbon, o.ribbonl or 20, o.ribbonw or 3.0, o.ribbonn or 2, 11, o.seed))
    if o.pompon:
        out.append(pompon(o.pomr or 2.2, o.pompon, o.pomf or .7, 700, o.seed).rot("y", 90).move(*(top + (0, 0, o.pomz if o.pomz is not None else .7))))
    if o.topbutton:
        out.append(button(.7, o.topbutton if o.topbutton in METALS else m).rot("y", -90).move(*top))
    if o.knot:                                                  # quatrefoil of an officer's kepi
        q = np.linspace(0, 2 * PI, 97)[:-1]
        rr_ = (.42 + .30 * np.cos(4 * q)) * np.linalg.norm(R[-2][:, :2] - R[-2][:, :2].mean(0), axis=1).mean() * 1.25
        c = R[-2].mean(0)
        L = np.stack([c[0] + rr_ * np.cos(q), rr_ * np.sin(q), 0 * q], 1)
        A = np.linalg.lstsq(np.c_[R[-2][:, :2], np.ones(n)], R[-2][:, 2], rcond=None)[0]
        L[:, 2] = L[:, 0] * A[0] + L[:, 1] * A[1] + A[2] + .12
        out.append(tube(L, .16, 5, lace(o.knot), closed=True))
    if o.havelock:
        out.append(havelock(o, b, o.havez or 1.2, o.havel or 17, o.havelock if " " in str(o.havelock) else stuff("#cdbf9c" if o.havelock in (1, True) else o.havelock, "linen", w0), seed=o.seed))
    if o.chin:
        chinstrap(o, tuple(b.at(82, .5, .1)[0]), o.chin, o.chinw or 1.2, .14, o.chinm or "leather #2a1c12", o.buck if o.buck is not None else "park")
    if o.goggles:
        out.append(wear_goggles(o, b, o.goggles, "helmet", o.gogz or 3.4, o.gogm, back=o.gogb if o.gogb is not None else 2.6))
    if o.extra:
        out += o.extra(o, b, outer, R)
    cover(o)
    return out


CO = dict(peakm="cloth", strap=None, stuff="cotton")
also("service cap british", "service cap", shape="khaki", peak=(4.9, 60, 40), peakm="cloth", peakrows=4, strap="brown", badge="regiment brass", badgew=4.0, badgez=4.0, soft=.5, thread="#6b6038")
also("service cap british trench", "service cap british", soft=1.3, lift=.9, wear=.6)
also("service cap us", "service cap", color="#6b6038", peakm="leather #5a2f16 rough=.26", strap="brown", badge="eagle us brass", badgew=5.4, badgez=6.4, soft=.2)
also("service cap us 1917", "service cap us", badge="letters US brass", badgew=2.6, badgez=6.0)
also("service cap german", "service cap", color="fieldgrey", band="#26382e", piping="white", strap="silver", buttonm="silver", badge="eagle prussian silver", badgew=5.0, badgez=7.2, cockade="red,white,black", cockz=2.3, soft=.2, peakp=2.4)
also("service cap german crusher", "service cap german", strap=None, soft=1.4, lift=.88, wear=.55)
also("service cap prussian", "service cap", shape="furazhka", color="#22305c", band="red", piping="red", strap=None, cockade="black,white,black", cockade2="red,white,black", cockz=2.1, cock2z=5.6, peak=(4.0, 58, 52), soft=.2)
also("service cap french", "service cap", color="navy", band="navy", badge="grenade gold", badgew=2.4, strap="gold", soft=.15)
also("furazhka", "service cap", shape="furazhka", color="#6f6a45", band="#8e2333", piping="#8e2333", badge="red star", badgew=3.0, badgez=2.2, peak=(4.8, 58, 56), peakp=3.2)
also("furazhka tank", "furazhka", band="black", piping="#8e2333", color="#5f6468")
also("furazhka russian", "furazhka", shape="round", color="#7a7550", band=None, piping=None, badge=None, cockade="black,orange,black,white", cocko=1.35, cockr=1.25, cockz=2.0, peak=(3.6, 56, 52), strap=None, soft=.6)
also("furazhka russian guard", "furazhka", color="#234a30", band="red", piping="red", badge=None, cockade="black,orange,black,white", cocko=1.35, cockr=1.2, cockz=2.1, strap=None, peak=(3.8, 56, 52))
also("furazhka cossack", "furazhka", color="navy", band="red", piping="red", badge=None, cockade="black,orange,black,white", cocko=1.35, cockr=1.2, cockz=2.1, strap=None, tilt=-9, chin="chin")
also("furazhka 1812", "service cap", shape="round", color="#4a4d48", band="#8f1d1b", strap=None, peak=None, soft=.6, badge=None)
also("opolchenie cap", "furazhka 1812", color="#7a7a72", band="#6a6a62", badge="opolchenie cross brass", badgew=5.6, badgez=4.6, peak=(3.4, 56, 50))
also("landwehr cap", "service cap", shape="service", lift=.78, color="#22305c", band="#a5231c", strap="leather", badge="cross silver", badgew=4.4, badgez=5.8, peak=(4.8, 58, 44), piping=None, soft=.6, cockade="black,white,black", cockz=2.2, cockr=1.0)
also("oilcloth cap", "landwehr cap", color="#17140f", stuff="oilcloth", band=None, cockade=None, wear=.5, badgew=5.0, badgez=5.4)
also("feldmutze", "service cap", shape="round", color="fieldgrey", band="red", piping="red", strap=None, peak=None, cockade="black,white,black", cockade2="red,white,black", cockz=1.7, cock2z=4.8, cockr=.95, soft=.6)
also("feldmutze blue", "feldmutze", color="#22305c")
also("forage cap british", "service cap", shape="pill", color="#22305c", band="red", strap=None, peak=None, pompon="red", pomr=1.5, chin="under", chinw=.9, tilt=-10)
also("pillbox cap", "forage cap british", color="navy", band="gold", bandm="wool", pompon=None, topbutton="gold")
also("kilmarnock", "forage cap british", shape="round", band="red|", dice="red|#d8d3c4,#1f2a4a", tilt=-6)
also("kepi", "service cap", shape="kepi", color="garance", band="#22305c", seams=(0, 90, 180, 270), seamc="#22305c", pipes=[(1, "#22305c"), (3, "#22305c")], peak=(4.8, 58, 20), peaksag=12, peakp=3.6, strapz=-.35, badge=None, number="42", numberc="garance", numberz=2.0, soft=.45)
also("kepi french", "kepi")
also("kepi french officer", "kepi", seamc="gold", pipes=[(1, "gold"), (3, "gold")], knot="gold", strap="gold", number=None, badge="grenade gold", badgew=2.2, badgez=2.0, soft=.15)
also("kepi french 1914", "kepi", color="#5d6f8c", band=None, seams=None, pipes=None, number=None, stuff="cotton", soft=.8)
also("kepi french horizon", "kepi french 1914", color="horizon")
also("kepi chasseur", "kepi", color="#22305c", band="#22305c", seamc="yellow", pipes=[(1, "yellow"), (3, "yellow")], number=None, badge="horn", badgew=3.0, badgez=2.1)
also("kepi legion", "kepi", color="#d6d1c2", band=None, seams=None, pipes=None, number=None, stuff="cotton", soft=.3)
also("kepi legion havelock", "kepi legion", havelock="#d6cfba")
also("kepi 1840", "kepi", shape="kepi_high", badge=None)
also("forage cap us", "kepi", shape="forage", color="#1f2740", band=None, seams=None, pipes=[(1, "#1f2740"), (3, "#1f2740")], number=None, slump=1.0, soft=1.0, peak=(4.6, 58, 26), badge="horn", badgew=2.6, badgez=2.6, badgeon="top", strap="leather", slides=(22,))
also("forage cap union", "forage cap us")
also("forage cap artillery", "forage cap us", badge="cannons")
also("forage cap cavalry", "forage cap us", badge="sabres")
also("kepi union", "kepi", shape="mcdowell", color="#1f2740", band=None, seams=None, pipes=[(1, "#1f2740"), (3, "#1f2740")], number=None, badge="horn", badgew=3.4, badgez=5.0, slump=.4, soft=.7)
also("kepi confederate", "kepi union", color="#7d7c70", band="sky", badge=None, slump=.5, wear=.55)
also("kepi confederate butternut", "kepi confederate", color="#8a6f4a", band=None)
also("kepi zouave", "kepi union", color="red", band="navy", badge=None)
also("kepi brazilian", "kepi", shape="kepi", color="#22305c", band="#a5231c", seamc="#a5231c", pipes=[(1, "#a5231c"), (3, "#a5231c")], number="4", numberc="brass")
also("kepi mexican", "kepi", color="#22305c", band="#22305c", seamc="red", pipes=[(1, "red"), (3, "red")], number="9", numberc="brass")
also("kepi mexican khaki", "kepi", color="khaki", band=None, seams=None, pipes=None, number=None, badge="eagle french brass", badgew=3.4, badgez=2.4, soft=.4)
also("kepi peruvian", "kepi", color="#22305c", band="red", seamc="red", pipes=[(1, "red"), (3, "red")], number=None, badge="sun", badgew=2.8, badgez=2.1)
also("field cap m43", "service cap", shape="m43", color="fieldgrey", peak=(6.4, 58, 30), peakrows=0, curtain={0: 3.4, 20: 3.8, 48: 6.8, 90: 7.4, 180: 7.2}, buttons=1, buttonm="tin", badge="eagle prussian silver", badgew=3.8, badgez=6.4, cockade="red,white,black", cockz=4.6, cockr=.8, peaksag=6, **{**CO, "stuff": "wool"})
also("field cap mountain", "field cap m43", badge2="edelweiss", badge2w=3.0, badge2z=3.8, badge2a=88)
also("field cap tropical", "field cap m43", shape="tropic", color="#8d8355", stuff="cotton", curtain=None, buttons=None, peak=(7.0, 58, 30), badgez=8.0, cockz=5.6, seams=None, wear=.55)
also("field cap tropical goggles", "field cap tropical", goggles="dust", gogz=3.4)
also("field cap austrian", "service cap", shape="austrian", color="pike", peak=(4.6, 58, 38), peakm="leather #17130f rough=.4", curtain={0: 4.4, 24: 4.8, 60: 6.2, 90: 6.6, 180: 6.6}, split=1, buttons=1, buttonm="brass", strap=None, badge=None, cockade="#2a2320,#b08a3c", cockm=1, cockz=7.0, cockr=1.15, soft=.6)
also("field cap kaiserjager", "field cap austrian", badge2="edelweiss", badge2w=3.2, badge2z=4.4, badge2a=80)
also("field cap austrian 1915", "field cap austrian", color="#6f735c", peakm="cloth")
also("field cap balkan", "field cap austrian", color="#6b6a4c", peakm="cloth", badge="cross brass", badgew=2.4, badgez=7.0, cockade=None)
also("field cap us 1951", "service cap", shape="patrol", color="olive", peak=(6.0, 60, 24), peakrows=5, band="olive", bandm="cotton", soft=.5, sharpen=1, badge=None, **CO)
also("patrol cap", "field cap us 1951")
also("ridgeway cap", "field cap us 1951", soft=.1, wear=.1)
also("utility cap", "field cap us 1951", shape="utility", color="#5f6446", badge="eagle us black", badgew=2.4, badgez=6.0, band=None, soft=.35, lift=.86)
also("ball cap", "field cap us 1951", shape="bowl", gores=6, band=None, peakrows=4, topbutton="cloth", lift=1.0, soft=.3)
also("rebel cap", "field cap us 1951", color="#56593a", badge="star gold", badgew=2.2, badgez=6.0, wear=.6)
also("bigeard cap", "service cap", shape="bigeard", lift=.88, color="lizard", peak=(6.6, 60, 28), peakrows=3, soft=.6, seams=(-14, 14), seamv=.1, seamv1=.9, havelock="#8a8358", havel=6.0, **CO)
also("jeep cap", "service cap", shape="bowl", color="#5b573c", stuff="knit", curtain=(5.2, 5.6, 5.6), curtaint=.4, peak=(4.4, 54, 26), peakm="cloth", peakt=.42, peaksag=4, strap=None, soft=.7)
also("flat cap", "service cap", shape="flat", color="#6b6458", stuff="tweed", peak=(4.2, 60, 32), peakm="cloth", strap=None, soft=.7, topbutton="cloth", band=None)
also("flat cap brown", "flat cap", color="#5a4636")
also("newsboy cap", "flat cap", shape="newsboy", color="#55544f", seamv=.38)
also("workers cap", "service cap", shape="khaki", color="#2b2c30", soft=1.0, lift=.88, peak=(4.4, 58, 46), strap="leather", buttonm="black", wear=.5)
also("student cap", "service cap", shape="disc", color="navy", band="red", peak=(4.2, 58, 40), lift=.9)
also("sailor cap", "service cap", shape="disc", color="navy", band="black", tally="H M S  VICTORY", peak=None, strap=None, bandto=(3.3, 3.3, 3.3), soft=.25, ribbon="black", ribbonl=9, ribbona=100, ribbonw=2.4, front=5.4, back=2.6)
also("sailor cap white", "sailor cap", color="white", stuff="cotton")
also("sailor cap german", "sailor cap", tally="KRIEGSMARINE", ribbona=180, ribbonl=24, cockade="red,white,black", cockz=5.0, cockr=.9)
also("sailor cap prussian", "sailor cap german", tally="S M S  HELA")
also("sailor cap russian", "sailor cap", color="white", stuff="cotton", tally="AVRORA", ribbona=180, ribbonl=30, badge="red star", badgew=2.6, badgez=5.0)
also("sailor cap french", "sailor cap", shape="bachi", tally="MARINE NATIONALE", ribbon=None, pompon="red", pomr=2.4, pomz=.8, piping="white", pipes=[(1, "white")], bandto=(2.7, 2.7, 2.7), chin="under", chinm="cotton #d8d3c4", chinw=.8, buck=False, front=5.4, back=2.8)
also("sailor cap spanish", "sailor cap", tally="ARMADA", ribbona=180, ribbonl=20)
also("dixie cup", "service cap", shape="bowl", color="white", stuff="cotton", peak=None, strap=None, curtain=5.4, flare=1.5, curtaint=.3, soft=.35, tilt=0, gores=4, seamv=.45)
also("budenovka", "service cap", shape="budenovka", color="#6b6348", stuff="felt", strap=None, peak=(5.2, 58, 24), peakm="cloth", peakt=.45, peakrows=6, curtain={0: 4.6, 22: 4.6, 40: 6.0, 90: 6.4, 180: 6.0}, split=(28, -28), buttons=1, buttonat=((60, 4.6), (-60, 4.6)), buttonm="brass", badge="star #8e1512", badgew=9.0, badgez=8.2, badge2="red star", badge2w=3.2, badge2z=8.2, soft=.7, topbutton="cloth")
also("budenovka blue", "budenovka", badge="star #22305c", color="#77745f")


# ---------------------------------------------------------------- close caps, scarves, leather helmets
def flatline(b, X, Y, off=0.0):
    """points and normals on a dome (Skin) from flat coordinates seen from the top: X forwards, Y left, cm along the surface"""
    X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
    L = arcs(b.P)[-1].min() * 1.35
    return b.at(np.degrees(np.arctan2(Y, X)), rho=np.minimum(np.hypot(X, Y), L), off=off)


def hood(s, low, gap=.35, top=2.5, rows=9, taut=.35, ear=1.9, els=(16, 32, 48, 64, 78, 90), spread=9.0, rise=0.0):
    """rows of points of something that covers skull, ears and nape: low = {angle: height} of its edge (hat frame), gap = cm off the skin, spread = how far it spans hollows, taut = how much it may draw in below the widest place, rise = more room above the head"""
    n, a = s.n, np.degrees(angles(s.n))
    lo, v = vals(low, n), np.linspace(0, 1, rows)[:, None]
    Z = lo * (1 - v) + top * v
    M = np.hypot(*np.moveaxis(hug(s, a[None], Z, gap, ear)[..., :2], -1, 0))
    k = int(spread / 360 * n) + 1
    M = np.max([np.roll(M, j, 1) for j in range(-k, k + 1)], 0)
    for _ in range(4):
        M = (np.roll(M, 1, 1) + 2 * M + np.roll(M, -1, 1)) / 4
    for i in range(rows - 2, -1, -1):
        M[i] = np.maximum(M[i], M[i + 1] - taut * (Z[i + 1] - Z[i]))
    W = np.stack([M * np.cos(np.radians(a)), M * np.sin(np.radians(a)), Z], -1)
    f = smooth(np.arange(rows), 0, rows)[:, None]
    W[-1] = (W[-1] + s.dome(1, gap - s.gap, top)) / 2
    return np.concatenate([W, np.stack([s.dome(e, gap - s.gap + rise * math.sin(math.radians(e)), top) for e in els])])


def folds(P, amp=.3, to=(180, -4.0), n=16, seed=0, keep=0):
    """creases of a scarf running from a place (angle, height) all over the surface"""
    P = np.asarray(P, float)
    q = np.array([np.cos(np.radians(to[0])) * 10, np.sin(np.radians(to[0])) * 10, to[1]])
    d = P - q
    w = np.arctan2(d @ np.array([-math.sin(math.radians(to[0])), math.cos(math.radians(to[0])), 0]), d[..., 2] + .35 * np.abs(d @ np.array([math.cos(math.radians(to[0])), math.sin(math.radians(to[0])), 0])))
    r = np.linalg.norm(d, axis=-1)
    f = np.sin(w * n + 1.6 * noise(P, 6, seed) + seed) * (.6 + .4 * noise(P, 5, seed + 1))
    k = np.exp(-r / 16) * smooth(r, .5, 4)
    if keep:
        k = k * smooth(np.arange(len(P)), 0, keep).reshape(-1, 1)
    return P + normals(P) * (amp * f * k + .10 * noise(P, 3.0, seed + 2))[..., None]


def knot(mt, w=1.8, ends=(9.0, 7.5), spread=26.0, seed=0, t=.16, wide=1.6):
    """knot of cloth facing +x with two hanging ends"""
    rng = np.random.default_rng(seed)
    b = ball(w * .62, mt, 16, (.8, 1.15, .95))
    b.v = b.v + b.normals() * (.16 * w * np.sin(b.v[:, 1:2] * 4 / w + b.v[:, 2:3] * 5 / w))
    out = [b.move(w * .35, 0, 0)]
    for i, l in enumerate(ends):
        if not l:
            continue
        x = np.radians((spread if i else -spread) + rng.normal(0, 6))
        q = np.linspace(0, 1, 9)
        L = np.stack([w * .3 + 1.1 * np.sin(q * 3) + .8 * q, np.sin(x) * l * q * (1.1 - .35 * q), -np.cos(x) * l * q ** 1.15 - .3 * w], 1)
        y = np.linspace(-1, 1, 9)
        g = wide * (.35 + .75 * q) * (1 - .55 * smooth(q, .8, 1))
        G = np.stack([L + np.outer(g * k, (0, math.cos(x), math.sin(x))) + np.outer(.22 * np.sin(k * 5 + q * 2 + i) * (1 - .3 * q), (1.0, 0, 0)) for k in y])
        out.append(slab(G, t, (mt,)))
    return join(out)


def m_dots(nm, c, c2="#d8d3c4", size=.13, r=.03, wear=.3, seed=0, pat="dots"):
    """printed cotton: dots, paisley (bandana), check (gingham) or stripes"""
    n = mat.Net(nm)
    c, d = mat.rgb(c), mat.rgb(hexof(c2))
    u = n.uv(1.0)
    x, y = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=u) for k in (0, 1))
    if pat == "dots":
        v = n.put("ShaderNodeTexVoronoi", {"feature": "F1"}, 0, Vector=u, Scale=1 / size, Randomness=0.0)
        m = n.ramp(v, r / size + .04, r / size - .04)
    elif pat == "paisley":
        v = n.put("ShaderNodeTexVoronoi", {"feature": "F1"}, 0, Vector=u, Scale=1 / (size * 2.2), Randomness=.35)
        a = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", v, .30)), .06, .03)
        m = n.math("MAXIMUM", a, n.ramp(v, .14, .10))
        m = n.math("MAXIMUM", m, n.ramp(n.put("ShaderNodeTexVoronoi", {"feature": "F1"}, 0, Vector=u, Scale=2.6 / size, Randomness=.5), .2, .14))
    else:
        g = [n.math("MULTIPLY", n.math("GREATER_THAN", n.math("FRACT", n.math("DIVIDE", k, size)), .5), .5) for k in ((x, y) if pat == "check" else (x, x))]
        m = n.math("ADD", *g)
    col = n.mix(m, c, d)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.6, 5, .65, seed=seed), .4, .75), .15 + wear * .35), col, mat.shade(c, .6))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, mat.shade(c, .4))
    return n.finish(col, .9, 0, n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .2, .08, n.bump(n.noise(60, 3, .7), .2, .01)), Sheen_Weight=.12, Specular_IOR_Level=.22)


OWN["dots"] = m_dots


def printed(o):
    """cloth of a scarf: plain, or print=(second colour, dots | paisley | check | stripes)"""
    if o.print:
        q = o.print if isinstance(o.print, (tuple, list)) else o.print.split()
        return own("dots", o.color, c2=hexof(q[0]), pat=q[1] if len(q) > 1 else "dots", wear=round(o.wear, 2))
    return fabric(o, kind=o.stuff or "cotton")


@hat("watch cap", color="#24292e", stuff="knit", rise=.7, cuff=(5.6, 6.0, 6.2))
def knitcap(o):
    """close cap of knitted wool or cloth. rise (cm of air over the head) cuff (height of the turned up edge) cuffc cufft | bag=(direction in degrees, length, width) long end falling to that side, tip (colour of a pompon or tassel at its end) tipk | stripes (colours) | button | ears (down to the ears)"""
    s = o.sit(5.2, 2.2, roll=o.tilt or 0, gap=.3, n=96)
    n, w0 = s.n, o.wear
    m = fabric(o)
    H = o.rise
    if o.ears:
        P0 = hood(s, o.ears if isinstance(o.ears, dict) else {0: 0, 50: -.6, 70: -4.0, 90: -5.6, 120: -4.6, 180: -4.4}, .3, rise=H)
        R = list(P0)
    else:
        R = [s.dome(e, .12 + H * math.sin(math.radians(e)) ** 1.5) for e in (0, 13, 27, 41, 55, 69, 81, 90)]
    if o.bag:
        dr, l, wd = o.bag
        D = Skin(np.stack(R))
        R = R[:-4]
        d = np.array([math.cos(math.radians(dr)), math.sin(math.radians(dr)), 0])
        side = np.array([-d[1], d[0], 0])
        T = D.P[-1, 0]
        a = angles(n)
        cd, cl = np.cos(a) * d[0] + np.sin(a) * d[1], np.cos(a) * side[0] + np.sin(a) * side[1]
        edge = float(arcs(D.P)[-1].max())
        rng = np.random.default_rng(o.seed)
        for i, q in enumerate(np.linspace(0, 1, 9)):
            x = -1.2 + q * (l + 1.2)
            th, ww = np.interp(q, (0, .12, .3, .7, 1), (2.6, 1.9, 1.3, 1.0, .3)), np.interp(q, (0, .15, .6, 1), (4.9, wd * .92, wd * .78, wd * .16))
            if x < edge - 1.5:
                p, u = D.at(dr, rho=max(x, .01), off=th * .72 + .1)
                ph = math.degrees(math.acos(np.clip(u[2], -1, 1)))
            else:
                p0, u = D.at(dr, rho=edge - 1.5, off=th * .72 + .1)
                p = p0 - np.array([0, 0, x - edge + 1.5]) + d * (.2 * math.sin(q * 9))
                ph = 90.0
            ph = np.interp(q, (0, .2), (38, 1)) * (q < .2) + (90 + ph) * (q >= .2) if q < .2 else 90 + ph * 1.0
            M = rot(np.cross((0, 0, 1.0), d), min(ph, 180))
            sway = side * (math.sin(q * 4 + rng.random() * .4) * .8 * q)
            R.append(p + sway + (np.outer(cd * th, d) + np.outer(cl * ww, side)) @ M.T)
        R.append(np.repeat((R[-1].mean(0) - np.array([0, 0, .25]))[None], n, 0))
    P = skin(R, 4)
    amp = (.10 if o.stuff == "knit" else .22) * (1 if not o.bag else 1.6)
    P = P + normals(P) * (amp * (noise(P, 2.8, o.seed) + .5 * noise(P * (1, 1, .5), 1.3, o.seed + 1)) * smooth(np.arange(len(P)), 1, 6)[:, None])[..., None]
    k = min(len(P), 24 if o.bag else len(P))
    P[1:k] = clear(s, P[1:k], .3)
    b = Skin(P)
    ms, rm = m, None
    if o.stripes:
        cs = [fabric(o, c) for c in o.stripes.split(",")]
        L = arcs(P).mean(1)
        w = o.stripew or 2.2
        rm = [int(x / w) % len(cs) for x in L[:-1]]
        ms = cs
    out = [sheet(P, ms, rowmat=rm), sheet(P[:14] - normals(P)[:14] * .14, m, flip=True)]
    if o.cuff is not None:
        ch, v = vals(o.cuff, n), np.linspace(0, 1, 9)
        a = np.degrees(angles(n))
        t = o.cufft or .38
        cm_ = fabric(o, o.cuffc) if o.cuffc else m
        G = np.stack([b.at(a, b.P[0, :, 2] - .1 + ch * x, .22 + t + .22 * math.sin(x * PI) ** .6)[0] for x in v])
        G = G + normals(G) * (.10 * noise(G, 2.4, o.seed + 3))[..., None]
        q = shell(G, t, (cm_, cm_, cm_), 4, close=True)
        out.append(q)
        if o.curl:                                              # lambskin border
            out.append(curls(sheet(G, m), 2600, .42, hexof(o.cuffc or o.color), o.seed))
        if o.furcuff:
            out.append(fur(sheet(G, m), 1.8, 4500 * o.detail, (0, 0, -1), .5, .09, hexof(o.cuffc or "#3a281b"), seed=o.seed))
        b2 = Skin(G)
    else:
        b2 = b
        out.append(tube(P[0] + normals(P)[0] * -.05, .16, 6, m, closed=True))
    if o.tip:
        e = R[-1][0]
        c = o.tip
        if (o.tipk or ("tassel" if o.bag else "pompon")) == "tassel":
            out.append(tassel(o.tipl or 5.5, .9, lace(c), seed=o.seed).move(*(e + (0, 0, .3))))
        else:
            out.append(pompon(o.pomr or 2.0, c, 1, 700, o.seed).move(*(e + (0, 0, -.8 if o.bag else 1.2))))
    if o.button:
        out.append(button(.7, m).rot("y", -90).move(*P[-1, 0]))
    if o.badge:
        out.append(b2.lay(badge(o.badge, o.badgew or 3.0), o.badgea or 0, o.badgez or 3.0, .08))
    if o.cockade:
        out.append(b2.stick(cockade(o.cockr or 2.2, o.cockade), o.cocka if o.cocka is not None else 62, o.cockz or 3.4, .1))
    cover(o)
    return out


@hat("bandana", color="red", print="white paisley", tie="back", stuff="cotton")
def kerchief(o):
    """square of cloth on the head. tie: back (sailors, field workers), chin (headscarf over the ears), band (only a rolled strip round the forehead) | print=('white', 'paisley' | 'dots' | 'check' | 'stripes') | knota (angle of the knot) ends=(length, length) | tail (triangle down the neck, cm)"""
    m = printed(o)
    if o.tie == "band":
        s = o.sit(5.6, 3.6, gap=.12, n=96)
        b = Skin(np.stack([s.dome(e, 0) for e in (-6, 0, 8, 16, 26)]))
        h, ka = o.bandh or 3.6, o.knota if o.knota is not None else 165
        out = [b.band(-.6, {0: h - .6, 90: h - 1.0, 180: h * .55}, .16, m, 14, puff=.22, fold=lambda A, f: .13 * np.sin(f * 11 + np.radians(A) * 1.5) + .06 * np.sin(np.radians(A) * 6 + f * 8))]
        out.append(b.stick(knot(m, 1.9, o.ends or (13, 10), 18, o.seed), ka, h * .3, .3))
        cover(o, 5.0, 4.0, 3.0)
        o["cover"] = dict(front=14.0, side=14.0, back=14.0)     # hides nothing
        return out
    chin = o.tie == "chin"
    s = o.sit(6.6 if chin else 6.0, 3.6 if chin else 3.0, gap=.45, n=120)
    low = o.low or ({0: 0, 34: -.5, 52: -2.2, 64: -6.0, 74: -9.6, 86: -11.2, 120: -11.6, 180: -12.0} if chin else {0: 0, 45: -.5, 80: -1.6, 120: -3.6, 160: -5.6, 180: -6.0})
    ka = o.knota if o.knota is not None else 180
    P = hood(s, low, .55, top=2.0, taut=.22 if chin else .5, ear=1.9 if chin or o.overears else .9, spread=14 if chin else 9)
    P = skin(P, 3)
    P = folds(P, .42, (180, -7.5) if chin else (ka, -4.6), 15, o.seed)
    P = P + normals(P) * (.10 * noise(P, 1.6, o.seed + 7))[..., None]
    P[2:] = clear(s, P[2:], .35)
    b = Skin(P)
    out = [shell(P, .12, (m, m, m), 2), tube(P[0] - normals(P)[0] * .05, .13, 5, m, closed=True)]
    if chin:
        q = s.put(b.at(68, v=.02)[0])
        L, u = loop(q + (0, -.2, 0), "under", .25)
        y = np.linspace(-1, 1, 7)
        T = unit(np.gradient(L, axis=0))
        S = np.cross(u, T)
        w = np.interp(np.linspace(0, 1, len(L)), (0, .3, .5, .7, 1), (3.0, 1.5, .9, 1.5, 3.0))
        G = np.stack([L + S * (w * k)[:, None] + u * (.14 * np.sin(k * 7) + .1)[..., None] for k in y])
        o["late"].append(slab(G, .14, (m,)))
        c = len(L) // 2
        kn = knot(m, 2.0, o.ends or (8, 7), 30, o.seed)
        kn.v = kn.v @ facing(unit(np.array([1.0, 0, -.35])))[0].T + L[c] + (.3, 0, .1)
        o["late"].append(kn)
        cover(o, .2, -4, -8)
    else:
        kz = -3.6
        out.append(b.stick(knot(m, 2.2, o.ends or (10, 8), 24, o.seed), ka, kz, .35))
        if o.tail != 0:                                         # triangle hanging over the nape
            a, u, l = np.linspace(-34, 34, 19), np.linspace(0, 1, 9), o.tail or 11.0
            top, w = b.at(ka + a, -3.2, .30)
            w = unit(w * (1, 1, 0))
            G = np.stack([top + w * (.25 + .8 * x + .22 * np.sin(np.radians(a) * 9 + 3 * x)[:, None] * x) - np.outer(x * l * (1 - (np.abs(a) / 34) ** 1.15), (0, 0, 1.0)) for x in u])
            out.append(slab(G[::-1], .11, (m,)))
        cover(o, .2, -1.0, -3.0)
    return out


@hat("balaclava", color="#1b1c1e", stuff="knit")
def balaclava(o):
    """knitted hood over the whole head. open: eyes (slit) or face"""
    s = o.sit(5.6, 4.0, gap=.35, n=120)
    m = fabric(o)
    face = o.open == "face"
    P = hood(s, {0: -17, 180: -17}, .42, top=2.0, rows=30, taut=.9, ear=1.6, spread=6)
    n, a = s.n, (np.degrees(angles(s.n)) + 180) % 360 - 180
    P = P + normals(P) * (.06 * noise(P, 2.4, o.seed))[..., None]
    H = s.put(P.reshape(-1, 3)).reshape(P.shape)
    c = (1.9, 1.75, 41.0) if not face else (-2.0, 6.6, 46.0)     # middle height, half height, half angle in head cm
    E = (np.abs((H[..., 2] - c[0]) / c[1]) ** 2.6 + np.abs(a[None] / c[2]) ** 2.6)
    p = sheet(P, m)
    q = p.faces() if callable(p.faces) else p.faces
    ev = np.concatenate([E.reshape(-1)[: (len(P) - 1) * n], [9.0]])
    keep = np.maximum.reduceat(ev[np.minimum(p.lv, len(ev) - 1)], p.fs[:-1]) > 1.0
    out = [p.keep(keep)]
    t = np.linspace(0, 2 * PI, 73)[:-1]
    sg = lambda x: np.sign(x) * np.abs(x) ** (2 / 2.6)
    b = Skin(P)
    z = sg(np.sin(t)) * c[1] + c[0] - float(s.put([(9, 0, 0)])[0, 2])
    out.append(tube(b.at(sg(np.cos(t)) * c[2], z, .02)[0], .26, 7, m, closed=True))
    o["cover"] = dict(front=-20.0, side=-20.0, back=-20.0)
    return out


def ushanka_flaps(o, b, outer, R):
    """fur flaps of an ushanka: turned up all round, or hanging over ears and nape"""
    s, out = o["seat"], []
    c = hexof(o.fur or "#7d7a74")
    m = own("pelt", c, rough=.8)
    n = int(4200 * o.detail)
    def piece(P, lay, l=1.5, k=1.0, t=.5):
        q = slab(P, t, (m,))
        q.at["tint"] = np.full((len(q.v), 3), -.45)
        return q + fur(grid(P + normals(P, False) * -.1), l, int(n * k), lay, .55, .085, c, .1, .4, .5, o.seed, 3, dark=.45, rough=.6)
    v = np.linspace(0, 1, 7)[:, None]
    a = np.linspace(-41, 41, 17)
    f = b.at(a[None], .1 + v * (6.4 - 1.0 * (np.abs(a) / 41) ** 4), .75 + .5 * np.sin(v * PI))[0]
    out.append(piece(f, (0, 0, 1), 1.4, .8))
    if o.down:
        for sg in (1, -1):
            a = np.linspace(52, 118, 13)
            lo = -11.5 + 2.6 * (np.abs(a - 84) / 34) ** 2.4
            g = hug(s, sg * a[None], .9 * v + lo * (1 - v), .8 + .3 * np.sin(v * PI))
            out.append(piece(g if sg > 0 else g[:, ::-1], (0, 0, -1), 1.2, .7))
        a = np.linspace(112, 248, 21)
        g = hug(s, a[None], .9 * v + (-7.0) * (1 - v), .85)
        out.append(piece(g, (0, 0, -1), 1.2, .8))
        cover(o, 1, -6, -5)
    else:
        a = np.linspace(43, 317, 57)
        h = 7.6 + .9 * np.cos(np.radians(a - 90)) ** 8 - 1.2 * smooth(np.abs(a - 180), 118, 137)
        out.append(piece(b.at(a[None], .1 + v * h, .75 + .55 * np.sin(v * PI))[0], (0, 0, 1), 1.4, 2.0))
        for sg in (1, -1):                                      # tapes tied over the crown
            y = np.linspace(8.6, .4, 9)
            L, u = flatline(b, 0 * y + .2, sg * y, .12)
            out.append(strip(L, u, .8, .09, "linen #6b6340"))
        out.append(b.stick(bow(3.4, "#6b6340", .5).rot("y", -90), 0, v=1.0, off=.1, up=(1, 0, 0)) if False else bow(3.6, "#6b6340", .4).rot("y", -90).move(*(b.P[-1, 0] + (0, 0, .1))))
    if o.badge0:
        q = badge(o.badge0, o.badge0w or 3.4)
        k, u = b.at(0, 3.6, 2.15)
        q.v = q.v @ facing(u)[0].T + k
        out.append(q)
    return out


also("ushanka", "service cap", shape="ushanka", color="#6b6b52", stuff="cotton", strap=None, peak=None, extra=ushanka_flaps, badge0="red star", fur="#7f7c76", soft=.8, seamv=.1)
also("ushanka down", "ushanka", down=1, chin=None)
also("ushanka brown", "ushanka", color="#5a4a34", fur="#5a4430")
also("ushanka black", "ushanka", color="#1c1b1d", fur="#1b1818", badge0="anchor brass")
also("ushanka leather", "ushanka", color="leather #3a281a", fur="#6b5236", badge0=None)
also("pile cap", "ushanka", color="olive", fur="#6b6448", badge0=None)
also("ski cap winter", "ushanka down", color="fieldgrey", fur="#c9bfa8", badge0=None)
also("jeep cap plain", "watch cap", color="#5b573c", cuff=(4.6, 4.8, 4.8))
also("cap comforter", "watch cap", color="#7a6a42", rise=2.6, cuff=(5.8, 5.2, 5.0), stuff="knit")
also("tuque", "watch cap", color="red", cuff=(5.0, 5.0, 5.0), bag=(205, 20, 4.6), tip="red", rise=1.0)
also("voyageur cap", "tuque", color="#a5231c", stripes=None, bag=(110, 17, 4.8))
also("tuque blue", "tuque", color="#26375c", tip="red")
also("monmouth cap", "watch cap", color="#5a4630", cuff=None, rise=1.2, button=1, wear=.5, rib=.07)
also("barretina", "watch cap", color="#a5231c", cuff=(3.4, 3.4, 3.4), cuffc="#1b1a1c", bag=(100, 23, 5.6), rise=1.2, stuff="wool")
also("barretina purple", "barretina", color="#5a2348")
also("phrygian cap", "watch cap", color="#a5231c", stuff="wool", cuff=(3.0, 3.0, 3.0), bag=(8, 9.5, 5.4), rise=2.6, cockade=("blue", "white", "red"))
also("stocking cap", "watch cap", color="#4a5a6a", stripes="#4a5a6a,#c9bd9c", bag=(150, 18, 4.6), tip="#c9bd9c")
also("sailor stocking cap", "stocking cap", stripes="#8f1d1b,#c9bd9c", tip="#8f1d1b")
also("fur trimmed cap", "watch cap", color="#7a2a22", stuff="wool", rise=3.0, cuff=(5.4, 5.4, 5.4), cuffc="#4a3422", furcuff=1, cufft=.6)
also("hajduk cap", "fur trimmed cap", color="#2c3f66", bag=(120, 14, 5.6), tip="yellow", cuffc="#3a281b")
also("lambskin cap", "fur trimmed cap", furcuff=None, curl=1, cuffc="#1b1817")
also("coif", "watch cap", color="#cfc6b0", stuff="linen", cuff=None, rise=.2, ears=1)
also("bandana blue", "bandana", color="#27406e")
also("bandana olive", "bandana", color="olive", print=None)
also("headband", "bandana", tie="band", print=None, color="olive")
also("headband red", "headband", color="red")
also("headscarf", "bandana", tie="chin", color="#a5231c", print="white dots")
also("headscarf plain", "headscarf", color="#6b6a5a", print=None)
also("headscarf black", "headscarf", color="#1b1a1c", print=None)
also("headscarf flowers", "headscarf", color="#b9a27a", print="#8f1d1b paisley")
also("kerchief white", "bandana", color="white", print=None, tail=13)
also("balaclava olive", "balaclava", color="#4b4c36")
also("balaclava face", "balaclava", open="face", color="#6b6548")


# ---- leather and padded helmets of airmen and tank crews
def earcup(r=4.0, h=2.0, mt="leather #2a1c12", rubber=None):
    """round pad over an ear facing +x"""
    p = lathe([(r, -.3), (r * 1.02, h * .3), (r * .92, h * .75), (r * .62, h * .96), (0, h)], 28, mt, "x")
    if rubber:
        p = p + lathe([(r * .74, h * .8), (r * .76, h * 1.15), (r * .66, h * 1.45), (r * .3, h * 1.5), (0, h * 1.5)], 24, rubber, "x") + tube(ring(24, r * .75)[:, [0, 0, 1]] * (0, 1, 1) + (h * 1.1, 0, 0), .14, 6, rubber, closed=True)
    return p


@hat("pilot helmet", color="leather #4a2c18", low={0: .3, 36: .1, 52: -1.2, 62: -4.6, 72: -9.4, 84: -11.6, 104: -11.8, 135: -10.0, 180: -10.2}, goggles="flying", strap=1)
def flyhelm(o):
    """leather helmet of airmen. low (heights of its edge by angle) | cups (padded ears; 'rubber': RAF wireless cups) | goggles (flying, round, dust) gogz ('eyes' or height on the brow) gogm | trim (fur or pale lining at the edge) | strap | mask (oxygen) | radio wire"""
    s = o.sit(6.0, 3.4, gap=.4, n=120)
    w = o.wear
    m = stuff(o.color, "leather", w)
    P = skin(hood(s, o.low, .45, top=2.2, rows=9, spread=7), 3)
    P[2:] = clear(s, P[2:], .32)
    P = P + normals(P) * (.09 * noise(P, 2.6, o.seed) + .05 * noise(P * (1, 1, .4), 1.1, o.seed + 1))[..., None]
    b = Skin(P)
    li = "leather #a08a68 rough=.8" if not o.trim else own("pelt", hexof(o.trim), rough=.8)
    out = [shell(P, .22, (m, li, m), 2)]
    e, Ne = P[0], normals(P)[0]
    out.append(tube(e - Ne * .05, .20, 6, m if not o.trim else li, closed=True))
    if o.trim:
        g = P[:3] - normals(P)[:3] * .1
        out.append(fur(sheet(g, li), 1.0, 2600 * o.detail, (0, 0, -1), .5, .08, hexof(o.trim), seed=o.seed))
    th = "linen #a08c66"
    x = np.linspace(11.5, -15, 34)
    for y in (2.7, -2.7):                                       # seams from the brow to the nape
        L, u = flatline(b, x, y + 0 * x, .02)
        out += [strip(L, u, .45, .07, m), stitches(L + (0, .13 * np.sign(y), .02), u, .42, .27, .028, th)]
    for sg in (1, -1):                                          # seam from the temple over the ear to the nape
        a = np.linspace(48, 176, 26) * sg
        L, u = b.at(a, np.interp(np.abs(a), (48, 90, 176), (3.6, 4.4, 1.0)), .02)
        out += [strip(L, u, .45, .07, m), stitches(L + (0, 0, .14), u, .42, .27, .028, th)]
    ez = float(s.back([(0, 9, .4)])[0, 2])
    if o.cups:
        for sg in (1, -1):
            c = earcup(4.1, 1.5, m, "rubber #161514" if o.cups == "rubber" else None)
            out.append(b.stick(c, sg * 91, ez, -.1))
            q, u = b.at(sg * 91, ez, 0)
            t = np.linspace(0, 2 * PI, 40)
            L = np.stack([0 * t + .42, np.cos(t) * 3.95, np.sin(t) * 3.95], 1) @ facing(u)[0].T + q
            out.append(stitches(L, u + 0 * L, .45, .28, .028, th))
    if o.strap:
        chinstrap(o, tuple(b.at(74, float(vals(o.low, 360)[74]) + 1.6, .1)[0]), "under", 1.5, .18, m, "steel", off=.2)
    if o.goggles:
        out.append(wear_goggles(o, b, o.goggles, "eyes" if o.gogz == "eyes" else "helmet", o.gogz if o.gogz not in (None, "eyes") else 2.5, o.gogm, o.gogstrap or "canvas #3a342a", back=o.gogb if o.gogb is not None else 1.0))
    if o.radio:
        q = b.at(-100, ez - 3.5, .3)[0]
        L = path(np.array([q, q + (-1.0, -.6, -2.5), q + (-2.0, 1.0, -7), q + (-1.0, 3.5, -11)]), 24)
        out.append(tube(L, .22, 6, "rubber #1a1918"))
    if o.mask:
        o["late"].append(oxygen(o.mask if isinstance(o.mask, str) else "#2a2b28"))
    cover(o, .2, -8, -6)
    return out


def oxygen(color="#2a2b28", hose=1):
    """rubber oxygen mask over nose and mouth with its corrugated hose, head cm"""
    m = "rubber %s" % hexof(color)
    sc = Sculpt(sym=True)
    sc.ell((10.3, 0, -3.0), (2.7, 3.7, 4.2), k=.1)
    sc.cap((9.8, 0, .2), (12.0, 0, -4.6), 1.5, 1.9, k=1.2)
    sc.cap((11.6, 0, -4.8), (12.8, 0, -7.0), 1.55, 1.35, k=.5)
    p = sc.mesh(.36, mat=m, snap=1).decimate(.5)
    out = [p]
    if hose:
        L = path(np.array([(12.6, 0, -6.6), (13.2, 0, -9.0), (12.4, .6, -13.0), (11.6, 1.6, -18.0)]), 44)
        out.append(tube(L, 1.05 + .16 * np.cos(np.arange(44) * PI), 12, m))
    for sg in (1, -1):
        t = np.linspace(0, 1, 12)[:, None]
        q = np.array([10.6, sg * 3.4, -1.6]) * (1 - t) + np.array([3.2, sg * 8.6, -.8]) * t
        q = q + grade(q) * np.maximum(0, .55 - flesh(q))[:, None]
        out.append(strip(q, grade(q), 1.5, .15, "canvas #4a4a3c"))
    return join(out)


@hat("tank helmet", color="#26272a", stuff="canvas", ribs=3, low={0: .2, 38: 0, 54: -1.6, 64: -5.6, 74: -10.0, 88: -12.0, 108: -12.0, 130: -9.6, 180: -9.2})
def tankhelm(o):
    """padded cloth helmet of tank crews (Soviet type). ribs (number of pads over the crown) ribw ribh | low | cups | goggles gogz | strap | mic (throat microphone)"""
    s = o.sit(5.8, 3.4, gap=.5, n=120)
    m = fabric(o, kind=o.stuff)
    P = skin(hood(s, o.low, .8, top=2.2, rows=9, spread=9, rise=.3), 3)
    P[2:] = clear(s, P[2:], .5)
    P = P + normals(P) * (.10 * noise(P, 2.4, o.seed))[..., None]
    b = Skin(P)
    out = [shell(P, .4, (m, "cotton #5a5548", "leather #17130f"), 3), tube(P[0] - normals(P)[0] * .18, .30, 7, "leather #1a1512", closed=True)]
    k = o.ribs
    rw, rh = o.ribw or 1.75, o.ribh or 1.5
    for i in range(k):
        y = (i - (k - 1) / 2) * (4.6 if k < 4 else 3.4)
        x = np.linspace(9.6 - abs(y) * .25, -12.0 + abs(y) * .3, 26)
        L, u = flatline(b, x, y * (1 - .012 * np.abs(x)) + 0 * x, .15)
        e = np.clip(1 - np.abs(np.linspace(-1, 1, 26)) ** 7, .02, 1) ** .6
        o_ = ring(14, 1.0, k=2.3) * (rw, rh)
        out.append(sweep(L, o_, m, up=u, scale=e))
        for sg in (1, -1):
            S = np.cross(u, unit(np.gradient(L, axis=0)))
            out.append(stitches(L[2:-2] + S[2:-2] * (sg * (rw + .15)), u[2:-2], .5, .32, .03, "linen #77725f"))
    a = np.linspace(-50, 50, 25)                                # pad over the brow
    L, u = b.at(a, 2.5 - .3 * np.abs(a / 50) ** 3, .2)
    out.append(sweep(L, ring(14, 1.0, k=2.5) * (1.7, 1.15), m, up=u, scale=np.clip(1 - np.abs(np.linspace(-1, 1, 25)) ** 8, .02, 1) ** .6))
    ez = float(s.back([(0, 9, .3)])[0, 2])
    for sg in (1, -1):
        out.append(b.stick(earcup(4.3, 1.9, m), sg * 92, ez, -.15))
        a = np.linspace(66, 128, 13) * sg
        L, u = b.at(a, ez - 5.6 + 0 * a, .05)
        out.append(strip(L, u, 1.5, .16, "leather #1a1512"))
    chinstrap(o, tuple(b.at(76, ez - 5.8, .1)[0]), "under", 1.6, .2, "leather #1a1512", "steel", off=.25)
    if o.goggles:
        out.append(wear_goggles(o, b, o.goggles, "eyes" if o.gogz == "eyes" else "helmet", o.gogz if o.gogz not in (None, "eyes") else 3.4, o.gogm or None, back=1.4))
    if o.mic:
        L, u = loop((-1.0, 6.4, -8.8), (3.0, -11.4), .35)
        o["late"] += [strip(L, u, 1.6, .22, "leather #1a1512"), ball(1.0, "rubber", 14, (.6, 1, 1)).move(4.6, 1.8, -11.0), ball(1.0, "rubber", 14, (.6, 1, 1)).move(4.6, -1.8, -11.0)]
    cover(o, .3, -8, -6)
    return out


@hat("tank helmet us", color="#5a4a34", goggles="dust")
def tanker(o):
    """American tanker's helmet of fibre and leather with holes, ridges and receivers"""
    s = o.sit(5.6, 3.4, gap=1.0, n=96)
    n, r = s.n, s.r + .35
    m = "paint %s wear=%.2f dirt=.3 rough=.55 under=wood" % (hexof(o.color), .2 + o.wear * .6)
    P = domed(r, 10.6, 2.35, 8, 1.0)
    b = Skin(P)
    lea = "leather #4a3018"
    out = [shell(P, .3, (m, lea, m), 2), sweat(b, .35, 2.6), b.band(1.05, 2.4, .22, lea, 3)]
    for y in (0, 3.6, -3.6):                                    # ridges over the crown
        x = np.linspace(8.5 - abs(y) * .4, -10.5 + abs(y) * .4, 24)
        L, u = flatline(b, x, y + 0 * x, .1)
        out.append(sweep(L, ring(12, 1.0, k=2.6) * (.95, .75), m, up=u, scale=np.clip(1 - np.abs(np.linspace(-1, 1, 24)) ** 7, .02, 1) ** .6))
    for y in (1.8, -1.8, 5.4, -5.4):
        for x in (4.6, 0, -4.6):
            q, u = flatline(b, x, y, .02)
            h = lathe([(.75, 0), (.72, .10), (.60, .13), (.52, .04), (.5, -.1)], 14, m, "x") + lathe([(.52, .02), (0, .02)], 12, "paint #0c0b0a", "x")
            h.v = h.v @ facing(u)[0].T + q
            out.append(h)
    a, v = np.linspace(-44, 44, 19), np.linspace(0, 1, 4)[:, None]
    out.append(slab(b.at(a[None], .2 + v * 3.2, .32)[0], .25, (lea,)))
    ez = float(s.back([(0, 9, .4)])[0, 2])
    for sg in (1, -1):
        q, _ = flap(s, sg * 56, sg * 122, lambda u: -8.6 + 5.0 * abs(2 * u - 1.05) ** 2.5, .9, .75, .3, lea)
        out.append(q)
        w = unit(np.array([0, sg, .0]))
        c = lathe([(3.1, -.4), (3.1, .7), (2.7, 1.2), (1.4, 1.35), (0, 1.35)], 26, "plain #17171a rough=.4", "x") + tube(ring(24, 3.15)[:, [0, 0, 1]] * (0, 1, 1) + (.2, 0, 0), .2, 6, "leather #2a1c12", closed=True)
        c.v = c.v @ facing(w)[0].T + hug(s, sg * 91.0, ez, .95)
        out.append(c)
    nk, _ = flap(s, 126, 234, -5.0, .8, .75, .3, lea)
    out.append(nk)
    chinstrap(o, (1.6, float(hug(s, 78.0, -7.0, .8)[1]), -7.0), "under", 1.5, .18, lea, "steel", off=.2)
    if o.goggles:
        out.append(wear_goggles(o, b, o.goggles, "eyes" if o.gogz == "eyes" else "helmet", o.gogz if o.gogz not in (None, "eyes") else 3.8, o.gogm, back=2.0))
    cover(o, .2, -5, -4)
    return out


@hat("jet helmet", color="#d6d5ce", visor="up", trim="#a5231c", mask="#3a3b38")
def jethelm(o):
    """hard helmet of jet and helicopter crews. visor: up, down | trim (coloured band) | mask (oxygen mask colour or None) | mic (boom microphone) | star (badge)"""
    s = o.sit(5.6, 4.0, gap=1.0, n=120)
    n, a = s.n, np.degrees(angles(s.n))
    w = o.wear
    m = "paint %s rough=.28 wear=%.2f dirt=%.2f streak=0 under=wood" % (hexof(o.color), w * .4, w * .5)
    E = np.array([12.3, 11.0, 12.0])
    low = vals({0: 1.0, 30: .8, 46: -.4, 58: -4.0, 70: -8.4, 86: -10.4, 110: -10.6, 150: -9.2, 180: -9.0}, n)
    c = np.array([-.4, 0, -1.6])
    z = lambda v: np.sin(np.radians(v))
    rows = []
    for v in np.concatenate([np.linspace(0, 1, 26)]):
        el0 = np.degrees(np.arcsin(np.clip((low - c[2]) / E[2], -1, 1)))
        el_ = np.radians(el0 * (1 - v) + 90 * v)
        q = np.stack([np.cos(np.radians(a)) * np.cos(el_) * E[0] * (1 - .05 * (np.sin(el_) < 0) * np.sin(el_) ** 2), np.sin(np.radians(a)) * np.cos(el_) * E[1], np.sin(el_) * E[2]], 1)
        q[:, 1] *= 1 + .10 * bell(q[:, 2] - 1.2, 4.2) * bell(q[:, 0], 5.5)          # room for the headphones
        rows.append(q + c)
    P = np.stack(rows)
    P[:, :, :] = clear(s, P, .8, 1)
    b = Skin(P)
    out = [shell(P, .5, (m, "felt #2a2a28", "rubber #1b1a19"), 3), tube(P[0] - normals(P)[0] * .25, .36, 8, "rubber #1b1a19", closed=True)]
    lay = lambda a0, a1, z0, z1, off, mt, t=.18: slab(b.at(np.linspace(a0, a1, 41)[None], z0 + (z1 - z0) * np.linspace(0, 1, 13)[:, None], off)[0], t, (mt,))
    if o.trim:
        x = np.linspace(-15, 8, 30)
        for y in (-1.6, 1.6):
            L, u = flatline(b, x, y + 0 * x, .0)
            out.append(strip(L, u, 1.1, .05, "paint %s rough=.3" % hexof(o.trim)))
    if o.visor:
        out.append(lay(-62, 62, 4.0, 8.6, .95, m if not o.trim else "paint %s rough=.3 wear=.2" % hexof(o.trim), .3))          # housing with its knob
        g = "plain #141516 rough=.06 coat=1"
        if o.visor == "down":
            q = np.linspace(-58, 58, 41)
            v = np.linspace(0, 1, 13)[:, None]
            zz = 4.6 * v + (-3.2 + 1.6 * bell(q, 13)) * (1 - v)
            ref = b.at(q, 2.4, .62)[0]
            k = np.stack([ref * (1, 1, 0) + np.outer(0 * q + 1, (0, 0, 1)) * zz[i][:, None] + unit(ref * (1, 1, 0)) * (.35 * math.sin(v[i, 0] * PI)) for i in range(13)])
            out.append(slab(k, .2, (g,)))
        else:
            out.append(lay(-57, 57, 2.6, 5.2, .62, g, .2))
        out.append(b.stick(knob(1.0, "park", .7, 14), 0, 7.6, 1.2))
        for sg in (1, -1):
            out.append(b.stick(lathe([(1.5, -.2), (1.5, .35), (1.2, .55), (0, .6)], 18, "park", "x"), sg * 66, 4.4, .55))
    ez = float(s.back([(0, 9, .4)])[0, 2])
    if o.mark:
        for sg in (1, -1):
            out.append(b.lay(badge(o.mark, o.markw or 5.0).scale((.2, 1, 1)), sg * 100, ez + 2.4, .03))
    if o.mic:
        q = np.array([[2.0, 10.6, -2.0], [6.0, 9.6, -3.8], [9.6, 6.0, -5.0], [10.6, 2.0, -5.2]])
        o["late"] += [tube(path(q, 24), .24, 7, "park"), ball(.95, "rubber", 14, (.8, 1.3, .8)).move(*q[-1]), cyl(1.1, 1.0, 16, "park", "y").move(*q[0])]
    if o.mask:
        o["late"].append(oxygen(o.mask))
    chinstrap(o, tuple(b.at(74, float(low[int(74 / 360 * n)]) + .6, -.5)[0]), "under", 1.6, .18, "canvas #4a4a3c", "steel", off=.2)
    cover(o, 0, -8, -6)
    o["cover"]["front"] = max(o["cover"]["front"], 6.0)
    return out


also("pilot helmet ww1", "pilot helmet", color="leather #5a3820", goggles="round", trim="#6b5236")
also("pilot helmet raf", "pilot helmet", color="leather #4a2c1a", cups="rubber", radio=1, gogm="blued")
also("pilot helmet raf mask", "pilot helmet raf", gogz="eyes", mask="#3a3d34")
also("pilot helmet us", "pilot helmet", color="leather #6b4a2c", cups="rubber", radio=1, gogm="steel")
also("pilot helmet german", "pilot helmet", color="leather #2e2018", cups=1, radio=1, gogm="blued")
also("pilot helmet japanese", "pilot helmet", color="leather #5a3a22", cups=1, trim="#8a7a5c", gogm="brass")
also("pilot helmet soviet", "pilot helmet", color="leather #2a1d14", cups=1, radio=1, gogm="steel")
also("motor helmet", "pilot helmet", color="leather #1d1814", goggles="round", gogm="steel")
also("tank helmet brown", "tank helmet", color="#6b5f44")
also("tank helmet goggles", "tank helmet", goggles="round", gogm="blued")
also("tank helmet ribs", "tank helmet", ribs=5, ribw=1.35, color="#1d1e20")
also("tank helmet leather", "tank helmet", color="leather #1f1916", ribs=3)
also("tank helmet british", "brodie", shape="para", rivets=[(64, 1.0), (180, 1.0)], color="#4f5034", strap="under", net=None, rimm="rubber")
also("jet helmet soviet", "jet helmet", trim=None, color="#cfcdc4", mark="star #a5231c")
also("jet helmet visor", "jet helmet", visor="down")
also("helicopter helmet", "jet helmet", color="olive", trim=None, mask=None, mic=1, visor="up")
also("helicopter helmet visor", "helicopter helmet", visor="down")


# ---------------------------------------------------------------- badges
def _fan(s, base, a0, a1, n, l, r, flat=.45, k=.03, h=.0, tip=.5, out=0.0):
    """feathers or rays: n flat capsules from the points base(i 0..1) at the angles a0..a1 (degrees, 0 = +y, 90 = up), l long"""
    for i in range(n):
        t = i / max(n - 1, 1)
        b = np.asarray(base(t) if callable(base) else base, float)
        a = math.radians(a0 + (a1 - a0) * t)
        L = l(t) if callable(l) else l
        s.cap((b[0] + h, b[1], b[2]), (b[0] + h * .4 + out, b[1] + math.cos(a) * L, b[2] + math.sin(a) * L), r, r * tip, k=k, flat=((1, 0, 0), flat))


def _eagle(s, wings="up", heads=1, crown=False, shield=False, bolts=False, look=1, arms=False):
    """bird of about 8 x 6: wings up (heraldic), wide (flying), down (Napoleonic)"""
    s.ell((.3, 0, 0), (.42, .62, 1.0), k=.1)
    for i in range(4):                                          # breast feathers
        for j in range(-1, 2):
            s.ell((.68 - .05 * i, j * .27 + (.13 if i % 2 else 0), .55 - i * .33), (.10, .17, .20), k=.05)
    _fan(s, (.12, 0, -.75), -130, -50, 5, 1.35, .22, .5, .04)
    for q in (-1, 1):
        s.cap((.3, q * .3, -.6), (.3, q * .62, -1.35), .22, .10, k=.08)
        _fan(s, (.28, q * .62, -1.35), -140, -40, 3, .3, .07, .8, .03)
    nk = [(0, look)] if heads == 1 else [(-.38, -1), (.38, 1)]
    for dy, d in nk:
        s.line([(.35, dy * .4, .7), (.42, dy * .9, 1.2), (.46, dy * 1.2 + d * .06, 1.55)], [.36, .27, .24], k=.12)
        c = np.array([.48, dy * 1.2 + d * .12, 1.72])
        s.ball(c, .27, k=.08)
        s.cap(c + (.02, d * .2, .0), c + (.02, d * .50, -.10), .13, .04, k=.06)
        s.cut("ball", c + (.22, d * .08, .06), .05, k=.03)
    W = dict(up=(((.5, .55), (1.25, 1.35), (2.05, 1.75)), (-95, 62), (1.5, 2.1)), wide=(((.5, .55), (1.5, 1.05), (2.6, 1.15)), (-95, 12), (1.35, 2.1)), down=(((.5, .55), (1.25, 1.05), (1.75, .75)), (-100, -62), (1.5, 2.2)))[wings]
    for q in (-1, 1):
        A = np.array([(.22, q * y, z) for y, z in W[0]])
        L = path(A, 12)
        s.line(L, np.linspace(.30, .16, 12), k=.08, flat=((1, 0, 0), .7))
        f = lambda t: L[min(int(t * 11), 11)]
        a0, a1 = W[1]
        g = (lambda x: 180 - x) if q < 0 else (lambda x: x)
        _fan(s, f, g(a0), g(a1), 11, lambda t: W[2][0] + (W[2][1] - W[2][0]) * math.sin(t * 2.2) * .9, .21, .42, .012, -.10, .5)
        _fan(s, f, g(a0), g(a1 - 8), 9, lambda t: .85 + .25 * t, .18, .55, .012, .03, .75)
        _fan(s, f, g(a0), g(a1 - 14), 7, .42, .15, .7, .02, .10, .8)
    if shield:
        s.box((.72, 0, -.05), (.08, .42, .52), k=.03, round=.05)
        s.cut("box", (.82, 0, -.1), (.05, .28, .34), k=.02)
    if bolts:                                                   # thunderbolt in the claws
        s.cap((.3, -1.0, -1.55), (.3, 1.0, -1.55), .13, .13, k=.05)
        for q in (-1, 1):
            _fan(s, (.28, q * .9, -1.55), 150 if q < 0 else -30, 210 if q < 0 else 30, 3, .7, .07, .8, .03)
    if arms:                                                    # sceptre and orb
        s.cap((.3, -.7, -1.5), (.25, -1.9, .0), .07, .07, k=.03)
        s.cap((.3, .7, -1.5), (.25, 1.5, -.9), .07, .05, k=.03)
        s.ball((.28, 1.55, -.85), .24, k=.03)
    if crown:
        _crown(s, (.35, 0, 2.55 if heads == 2 else 2.35), .62)


def _crown(s, c, w):
    c = np.asarray(c, float)
    s.cap(c + (0, -w * .72, -w * .3), c + (0, w * .72, -w * .3), w * .15, w * .15, k=.03)
    for y in (-1, -.5, 0, .5, 1):
        s.line([c + (0, y * w * .72, -w * .25), c + (0, y * w * 1.0, w * .22), c + (0, y * w * .45, w * .58), c + (0, 0, w * .62)], w * .085, k=.04)
        s.ball(c + (w * .1, y * w * .72, -w * .3), w * .1, k=.02)
    s.ell(c + (-.05, 0, w * .05), (w * .22, w * .8, w * .42), k=.05)
    s.ball(c + (0, 0, w * .78), w * .13, k=.03)
    s.cap(c + (0, -w * .14, w * 1.0), c + (0, w * .14, w * 1.0), w * .05, w * .05, k=.02)
    s.cap(c + (0, 0, w * .85), c + (0, 0, w * 1.14), w * .05, w * .05, k=.02)


FONT = dict(zip("0123456789ABCDEFGHIKLMNOPRSTUVWXYZ", (                                           # strokes on a field 4 wide, 6 high
    "0,1;0,5;1,6;3,6;4,5;4,1;3,0;1,0;0,1", "1,5;2,6;2,0", "0,5;1,6;3,6;4,5;4,4;0,0;4,0", "0,5;1,6;3,6;4,5;4,4;3,3;4,2;4,1;3,0;1,0;0,1|2,3;3,3", "3,0;3,6;0,2;4,2", "4,6;0,6;0,3.5;3,3.5;4,2.5;4,1;3,0;1,0;0,1", "4,5;3,6;1,6;0,5;0,1;1,0;3,0;4,1;4,2;3,3;0,3", "0,6;4,6;1.5,0",
    "1,3;0,4;0,5;1,6;3,6;4,5;4,4;3,3;1,3;0,2;0,1;1,0;3,0;4,1;4,2;3,3", "0,1;1,0;3,0;4,1;4,5;3,6;1,6;0,5;0,4;1,3;4,3", "0,0;2,6;4,0|1,2;3,2", "0,0;0,6;3,6;4,5;4,4;3,3;0,3|3,3;4,2;4,1;3,0;0,0", "4,5;3,6;1,6;0,5;0,1;1,0;3,0;4,1", "0,0;0,6;2.5,6;4,4.5;4,1.5;2.5,0;0,0",
    "4,6;0,6;0,0;4,0|0,3;3,3", "4,6;0,6;0,0|0,3;3,3", "4,5;3,6;1,6;0,5;0,1;1,0;3,0;4,1;4,3;2.3,3", "0,0;0,6|4,0;4,6|0,3;4,3", "2,0;2,6", "0,0;0,6|4,6;0,2.6|1.3,3.7;4,0", "0,6;0,0;4,0", "0,0;0,6;2,2;4,6;4,0", "0,0;0,6;4,0;4,6", "1,0;0,1;0,5;1,6;3,6;4,5;4,1;3,0;1,0", "0,0;0,6;3,6;4,5;4,4;3,3;0,3",
    "0,0;0,6;3,6;4,5;4,4;3,3;0,3|2,3;4,0", "4,5;3,6;1,6;0,5;0,4;1,3;3,3;4,2;4,1;3,0;1,0;0,1", "0,6;4,6|2,6;2,0", "0,6;0,1;1,0;3,0;4,1;4,6", "0,6;2,0;4,6", "0,6;1,0;2,4;3,0;4,6", "0,0;4,6|0,6;4,0", "0,6;2,3;4,6|2,3;2,0", "0,6;4,6;0,0;4,0")))


def letters(text, h=3.0, mt="brass", r=None, relief=.12):
    """raised letters and figures in the plane y-z, h high, centred"""
    k, r = h / 6, r or h * .075
    wd = [(4.0 if c not in "1I" else 1.6) if c != " " else 2.0 for c in text]
    tot = sum(wd) + 1.7 * (len(text) - 1)
    out, x = [], -tot / 2
    for c, w in zip(text.upper(), wd):
        if c != " ":
            for st in FONT[c].split("|"):
                P = np.array([[float(v) for v in q.split(",")] for q in st.split(";")])
                Y = x + P[:, 0] - (1.2 if c in "1I" else 0)
                L = np.stack([0 * Y + relief * .5, Y * k, (P[:, 1] - 3) * k], 1)
                L = np.concatenate([np.linspace(a, b, 5)[:-1] for a, b in zip(L[:-1], L[1:])] + [L[-1:]])
                out.append(tube(L, r, 6, mt, up=(1.0, 0, 0)).scale((relief / r, 1, 1), about=(relief * .5, 0, 0)))
        x += w + 1.7
    return join(out)


@functools.lru_cache(200)
def relief(kind):
    """cast badge, 1 wide, back at x = 0, about its middle; see BADGES"""
    s, h = Sculpt(), .085
    if kind.startswith("eagle"):
        o = kind.split()[1:]
        _eagle(s, "down" if "french" in o else "wide" if "prussian" in o or "wide" in o else "up", 2 if "double" in o else 1, "crown" in o or "double" in o or "prussian" in o, "us" in o or "double" in o or "shield" in o, "french" in o, -1, "double" in o or "prussian" in o)
        if "us" in o:                                           # motto ribbon, arrows and branch
            s.line([(.35, -1.3, 2.2), (.4, -.6, 2.45), (.4, .6, 2.45), (.35, 1.3, 2.2)], .13, k=.04, flat=((1, 0, 0), .5))
            _fan(s, (.25, .62, -1.35), -20, 20, 3, 1.1, .05, .8, .02)
            s.line([(.25, -.62, -1.35), (.25, -1.2, -1.45), (.25, -1.8, -1.2)], [.08, .13, .05], k=.03)
    elif kind == "grenade":
        s.ball((.25, 0, -.75), 1.0, k=.05)
        s.cap((.45, 0, .15), (.45, 0, .40), .42, .36, k=.06)
        for y, z, d in ((0, 2.35, 0), (-.55, 1.95, -.25), (.55, 1.95, .25), (-1.0, 1.35, -.35), (1.0, 1.35, .35), (-.28, 1.6, .1), (.28, 1.6, -.1)):
            s.line([(.35, y * .18, .35), (.45, y * .75 - d * .5, (z + .35) * .55), (.4, y, z)], [.24, .24, .05], k=.05, flat=((1, 0, 0), .8))
    elif kind == "horn":
        a = np.radians(np.linspace(205, 535, 26))
        rr = np.interp(np.linspace(0, 1, 26), (0, .6, 1), (1.25, 1.45, 1.55))
        P = np.stack([0 * a + .3, np.cos(a) * rr, np.sin(a) * rr * .92 - .5], 1)
        s.line(P, np.interp(np.linspace(0, 1, 26), (0, .5, .85, 1), (.10, .16, .30, .62)), k=.03)
        for y in (-1.0, 1.0):
            s.line([(.35, y, .55), (.35, y * .4, 1.3), (.35, 0, 1.75)], .09, k=.03)
        for y in (-1, 1):
            s.line([(.35, 0, 1.8), (.4, y * .7, 2.3), (.35, y * .95, 1.85), (.35, y * .2, 1.7)], .10, k=.03)
            s.cap((.35, y * .15, 1.6), (.35, y * .42, .55), .08, .15, k=.03)
    elif kind == "skull":
        for q in (-1, 1):
            s.cap((.12, q * 2.1, 1.0), (.12, -q * 2.1, -1.5), .20, .20, k=.05)
            for z, y in ((1.0, 2.1), (-1.5, -2.1)):
                s.ball((.14, q * y, z + .2), .25, k=.06)
                s.ball((.14, q * (y + .18 * np.sign(y)), z - .12), .25, k=.06)
        s.ell((.35, 0, .45), (.75, 1.15, 1.12), k=.05)
        s.ell((.40, 0, -.55), (.62, .72, .55), k=.2)
        s.cap((.55, -.75, -.1), (.55, .75, -.1), .22, .22, k=.12)
        for q in (-1, 1):
            s.cut("ell", (1.05, q * .45, .15), (.42, .31, .30), k=.06)
        s.cut("ell", (1.1, 0, -.30), (.3, .12, .20), k=.04)
        for y in np.linspace(-.45, .45, 6):
            s.cap((.90, y, -.75), (.86, y, -1.0), .08, .07, k=.02)
    elif kind == "crown":
        _crown(s, (.3, 0, 0), 1.6)
    elif kind == "fleur":
        s.line([(.3, 0, -.9), (.45, 0, .5), (.4, 0, 1.4), (.25, 0, 2.2)], [.20, .42, .40, .05], k=.05, flat=((1, 0, 0), .7))
        for q in (-1, 1):
            s.line([(.3, q * .18, -.7), (.4, q * .55, .35), (.4, q * 1.15, .95), (.35, q * 1.62, .45), (.3, q * 1.38, .05)], [.14, .24, .30, .22, .10], k=.04, flat=((1, 0, 0), .8))
            s.line([(.3, q * .15, -.75), (.3, q * .6, -1.35)], [.15, .07], k=.05)
        s.cap((.4, -.75, -.55), (.4, .75, -.55), .16, .16, k=.03)
        s.cap((.3, 0, -.7), (.3, 0, -1.7), .18, .08, k=.05)
    elif kind in ("cannons", "rifles", "sabres"):
        for q in (-1, 1):
            f = lambda u, w=0.0, x=.2: np.array([x + .1 * (q > 0), q * (u * .88 - w * .47), u * .47 + w * .88])
            if kind == "cannons":
                s.cap(f(-2.0), f(2.1), .40, .24, k=.02)
                for u, r in ((-2.0, .46), (-1.1, .43), (0, .37), (1.95, .33)):
                    s.cap(f(u), f(u + .12), r, r, k=.02)
                s.ball(f(-2.45), .20, k=.08)
            elif kind == "rifles":
                s.cap(f(-1.0), f(2.6), .13, .10, k=.02)
                s.line([f(-1.1), f(-1.6, -.12), f(-2.6, -.38)], [.15, .20, .32], k=.05, flat=((1, 0, 0), .6))
                s.cap(f(-.8, .15), f(-.5, .22), .08, .06, k=.03)
                s.line([f(-1.0, -.1), f(-.8, -.32), f(-.6, -.1)], .05, k=.02)
            else:
                s.line([f(-1.7), f(0, .32), f(1.6, .30), f(2.7, -.12)], [.17, .17, .15, .06], k=.02, flat=((1, 0, 0), .5))
                s.line([f(-1.7, -.05), f(-2.1, -.4), f(-2.55, -.35)], .08, k=.03)
                s.cap(f(-1.7), f(-2.6), .11, .10, k=.03)
    elif kind == "anchor":
        s.cap((.25, 0, -1.6), (.25, 0, 1.5), .20, .17, k=.03)
        s.cap((.25, -.9, 1.0), (.25, .9, 1.0), .13, .13, k=.03)
        a = np.radians(np.linspace(195, 345, 13))
        s.line(np.stack([0 * a + .25, np.cos(a) * 1.55, np.sin(a) * 1.4 - .3], 1), np.interp(np.abs(np.linspace(-1, 1, 13)), (0, 1), (.24, .12)), k=.03)
        for q in (-1, 1):
            s.ell((.25, q * 1.42, -.45), (.16, .30, .42), k=.03, R=rot("x", q * 30))
        a = np.linspace(0, 2 * PI, 13)
        s.line(np.stack([0 * a + .25, np.cos(a) * .32, np.sin(a) * .32 + 1.85], 1), .09, k=.02)
    elif kind == "edelweiss":
        s.cap((.12, 0, -.3), (.12, .25, -2.3), .09, .08, k=.02)
        for i in range(9):
            a = i * 2 * PI / 9
            l = 1.25 if i % 2 else 1.0
            s.ell((.25, math.cos(a) * l * .62, math.sin(a) * l * .62), (.13, l * .55, .24), k=.03, R=rot("x", math.degrees(a)))
        for i in range(6):
            s.ball((.42, math.cos(i) * .27 * (i > 0), math.sin(i * 1.05) * .27 * (i > 0)), .17, k=.03)
        for q in (-1, 1):
            s.ell((.15, .15 + q * .4, -1.4), (.08, .5, .14), k=.03, R=rot("x", q * 35))
    elif kind == "wings":
        for q in (-1, 1):
            e = lambda t, q=q: (.2, q * (.35 + 1.75 * t), .05 + .62 * t ** .7)
            _fan(s, e, 270 + q * 52, 270 + q * 88, 8, lambda t: 1.15 - .1 * t, .20, .45, .015, -.05, .55)
            _fan(s, e, 270 + q * 56, 270 + q * 86, 7, .6, .17, .6, .015, .06, .7)
        s.ell((.25, 0, .45), (.28, .75, .55), k=.04)
        s.cut("box", (.25, 0, -.35), (.6, .6, .55), k=.03)
        for y in (-.6, -.2, .2, .6):
            s.cap((.25, y, .35), (.25, 0, -.9), .045, .045, k=.02)
    elif kind == "dagger":
        s.cap((.3, 0, 1.4), (.3, 0, -2.0), .26, .06, k=.02, flat=((1, 0, 0), .6))
        s.cap((.3, 0, 1.4), (.3, 0, 2.3), .15, .19, k=.02)
        s.cap((.3, -.6, 1.4), (.3, .6, 1.4), .13, .13, k=.02)
        for q in (-1, 1):
            _fan(s, lambda t, q=q: (.2, q * (.15 + 1.1 * t), -.55 + .75 * t), 270 + q * 60, 270 + q * 98, 7, lambda t: .9 + .25 * t, .19, .45, .015, 0, .55)
        s.line([(.3, -1.6, -2.0), (.4, -.6, -2.35), (.4, .6, -2.35), (.3, 1.6, -2.0)], .22, k=.03, flat=((1, 0, 0), .4))
    elif kind == "rising sun":
        _fan(s, (.2, 0, -.6), 8, 172, 13, 2.3, .15, .6, .02, 0, .55)
        _crown(s, (.45, 0, -.25), .62)
        s.line([(.3, -1.9, -1.0), (.42, -.8, -1.35), (.42, .8, -1.35), (.3, 1.9, -1.0)], .28, k=.03, flat=((1, 0, 0), .4))
    elif kind == "regiment":                                    # star with a crown and a scroll: stands for the badges of many regiments
        for i in range(16):
            a = math.radians(i * 22.5)
            l = 1.75 if i % 2 == 0 else 1.35
            s.cap((.12, 0, 0), (.06, math.cos(a) * l, math.sin(a) * l), .38, .06, k=.012, flat=((1, 0, 0), .5))
        a = np.linspace(0, 2 * PI, 25)
        s.line(np.stack([0 * a + .36, np.cos(a) * .82, np.sin(a) * .82], 1), .14, k=.03)
        s.ell((.3, 0, 0), (.18, .62, .62), k=.02)
        _crown(s, (.32, 0, 1.95), .62)
        s.line([(.25, -1.5, -1.3), (.42, -.6, -1.75), (.42, .6, -1.75), (.25, 1.5, -1.3)], .24, k=.03, flat=((1, 0, 0), .4))
    elif kind == "lion":
        for i in range(14):
            a = i * 2 * PI / 14
            s.cap((.25, math.cos(a) * .8, math.sin(a) * .8), (.1, math.cos(a + .25) * 1.5, math.sin(a + .25) * 1.5), .26, .07, k=.06)
        s.ell((.45, 0, .1), (.55, .85, .95), k=.1)
        s.ell((.85, 0, -.35), (.42, .42, .38), k=.12)
        s.cap((.95, 0, .45), (1.2, 0, -.15), .16, .2, k=.1)
        for q in (-1, 1):
            s.cut("ell", (1.0, q * .36, .28), (.16, .16, .09), k=.05)
            s.ball((.4, q * .7, .85), .22, k=.08)
            s.ball((1.12, q * .18, -.42), .17, k=.06)
    elif kind == "condor":
        _eagle(s, "wide", 1, look=1)
        s.box((.7, 0, -.1), (.1, .5, .6), k=.03, round=.08)
    elif kind == "dragon":                                      # crouching winged dragon (serpe) for the crest of the Brazilian helmets, seen from the side
        pass
    s.cut("box", (-5, 0, 0), (5, 60, 60), k=.0)
    p = s.mesh(h, mat="brass", snap=1).decimate(.45)
    lo, hi = p.size()
    k = 1 / (hi[1] - lo[1])
    return p.move(0, -(lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2).scale(k)


def star(w=3.2, mt="gold", depth=.14, points=5, inner=.4, edge=None):
    """faceted star, w = across the points"""
    n = points * 2
    a = np.arange(n) * 2 * PI / n + PI / 2
    r = np.where(np.arange(n) % 2 == 0, w / 2, w / 2 * inner)
    o = np.stack([0 * a, np.cos(a) * r, np.sin(a) * r], 1)
    v = np.concatenate([o + (.05 * w, 0, 0), o + (-.03, 0, 0), [(depth * w + .05 * w, 0, 0)]])
    f = [(i, (i + 1) % n, 2 * n) for i in range(n)] + [(i + n, (i + 1) % n + n, (i + 1) % n, i) for i in range(n)]
    p = Part(v, f, mat=stuff(mt, "paint"), smooth=False)
    p.uv = p.v[p.lv][:, 1:]
    if edge:
        e = o + (.05 * w, 0, 0)
        e = np.concatenate([np.linspace(e[i], e[(i + 1) % n], 4)[:-1] for i in range(n)])
        p = p + tube(e, w * .022, 5, stuff(edge, "paint"), closed=True)
    return p


def sunburst(w=11.0, h=None, mt="brass", rays=40, a0=0.0, a1=180.0, k=3.0, depth=.35):
    """plate of rays standing on its middle: half round (a0 0, a1 180) as on lancer caps, or full"""
    h = h or w / 2
    n = rays * 2 + 1
    a = np.radians(np.linspace(a0, a1, n))
    R_ = (np.abs(np.cos(a) / (w / 2)) ** k + np.abs(np.sin(a) / h) ** k) ** (-1 / k) * np.where(np.arange(n) % 2 == 0, 1, .93)
    z = np.where(np.arange(n) % 2 == 0, depth, depth * .45)
    rows = [np.stack([depth * .7 + z * q * .8 * (1 if q < .99 else .5), np.cos(a) * R_ * q, np.sin(a) * R_ * q], 1) for q in (.12, .5, .9, 1.0)]
    rows.append(rows[-1] * (0, 1, 1))
    p = grid(np.stack(rows)[::-1], mat=stuff(mt, "paint"), smooth=False)
    return p


def raystar(w=8.6, points=8, mt="silver", depth=.34, rays=5, long=(.66, .85, 1.0, .85, .66), notch=.50):
    """star of an order: every point is a bundle of cut rays, the middle one longest; w = across the points"""
    n = points * rays
    a = PI / 2 + (np.arange(n) - (rays - 1) / 2) * 2 * PI / n
    r = np.tile(long, points) * w / 2
    s = np.minimum(r, np.roll(r, -1)) * .95
    s[rays - 1::rays] = notch * w / 2                           # between two points the outline runs far in
    A = np.stack([a, a + PI / n], 1).ravel()
    R_ = np.stack([r, s], 1).ravel()
    z = np.tile([1.0, .42], n) * depth
    rows = []
    for q in (.10, .45, .8, 1.0):
        rows.append(np.stack([depth * .55 * (1 - q) + z * (.55 + .45 * (1 - q)) * (1 if q < .99 else .45), np.cos(A) * R_ * q, np.sin(A) * R_ * q], 1))
    rows.append(rows[-1] * (0, 1, 1))
    rows = np.stack(rows)[::-1]
    return grid(np.concatenate([rows, rows[:, :1]], 1), mat=stuff(mt, "paint"), smooth=False)


def disc(r=1.6, colors=("black", "white"), dome=.25, button=False, oval=1.0, mt="paint"):
    """pressed metal or painted cockade: rings of colour from the middle out"""
    k = len(colors)
    out = []
    for i, c in enumerate(colors):
        a, b = r * i / k, r * (i + 1) / k
        h = lambda q: dome * (1 - (q / r) ** 2) + .06
        pr = [(a, h(a) + (.04 if i else 0)), (a + .03, h(a) + .04), ((a + b) / 2, h((a + b) / 2) + .06), (b - .03, h(b) + .04), (b, h(b) - .02)]
        out.append(lathe([(b, h(b) - .06 if i < k - 1 else -.03)] + pr[::-1], 28, "gold rough=.3" if c == "gold" else "silver" if c == "silver" else "%s %s rough=.45 wear=.2" % (mt, hexof(c)), "x"))
    p = join(out)
    p = p.scale((1, 1, oval))
    return p + knob(r * .22, "brass").move(dome, 0, 0) if button else p


def cross(w=4.0, mt="brass", kind="iron", t=.18):
    """landwehr (iron cross shape), opolchenie (arms widening, round middle), roman, maltese"""
    o = []
    for q in range(4):
        c, d = math.cos(q * PI / 2), math.sin(q * PI / 2)
        L = {"iron": [(.11, -.09), (.22, -.11), (.36, -.19), (.5, -.33), (.5, .33), (.36, .19), (.22, .11)], "opolchenie": [(.14, -.13), (.5, -.30), (.46, -.1), (.46, .1), (.5, .30)], "roman": [(.1, -.1), (.5, -.1), (.5, .1)],
             "maltese": [(.07, -.06), (.5, -.26), (.40, 0), (.5, .26)]}[kind]
        o += [((x * c - y * d) * w, (x * d + y * c) * w) for x, y in L]
    p = plate(o, t, stuff(mt, "paint"), plane="yz", center=False, bevel=min(.05, t * .3))
    return p + lathe([(w * .16, t), (w * .13, t + .10), (0, t + .13)], 20, stuff(mt, "paint"), "x") if kind == "opolchenie" else p


BADGES = ("eagle french", "eagle us", "eagle prussian", "eagle double", "eagle up", "condor", "grenade", "horn", "skull", "crown", "fleur", "cannons", "rifles", "sabres", "anchor", "edelweiss", "wings", "dagger", "rising sun", "regiment", "lion", "star", "red star", "sun", "kmt sun", "sunburst",
          "cross", "opolchenie cross", "cockade", "rosette", "number 12", "letters US")


def badge(kind, w=None, mt=None):
    """"grenade", "eagle french silver", "number 21 red", "letters US", "star gold", "red star", "cockade red,white,blue"... facing +x, w cm wide"""
    q = kind.split()
    if mt is None and len(q) > 1 and (q[-1] in METALS + tuple(COLORS) or q[-1][0] == "#") and kind not in ("red star",):
        mt, q = q[-1], q[:-1]
    k = " ".join(q)
    m = stuff(mt or "brass", "paint", .3)
    if q[0] in ("number", "letters"):
        p = letters(" ".join(q[1:]), 3.0, m)
        return p.scale((1, w / 3, w / 3)) if w else p
    if k == "star":
        return star(w or 3.2, m)
    if k == "red star":
        p = star(w or 3.4, "paint #8e1512 rough=.25 wear=.2", edge="brass")
        a = np.radians(np.linspace(-60, 190, 12))
        z = (w or 3.4) * .1
        return p + tube(np.stack([0 * a + z * 1.75, np.cos(a) * z, np.sin(a) * z], 1), z * .16, 5, "brass") + box(z * .3, z * .28, z * 1.9, "brass").rot("x", 40).move(z * 1.75, 0, 0) + box(z * .35, z * .95, z * .45, "brass").rot("x", 40).move(z * 1.75, z * .5, z * .62)
    if k == "sun":
        return sunburst(w or 5, (w or 5) / 2, mt or "brass", 32, 0, 360, 2.0) + ball((w or 5) * .2, m, 18, (.45, 1, 1)).move((w or 5) * .05, 0, 0)
    if k == "kmt sun":
        r = (w or 3.2) / 2
        t = np.arange(12) * PI / 6
        ry = [plate([(math.cos(x - .13) * r * .55, math.sin(x - .13) * r * .55), (math.cos(x) * r * .88, math.sin(x) * r * .88), (math.cos(x + .13) * r * .55, math.sin(x + .13) * r * .55)], .05, "paint #e4e2da rough=.35", plane="yz").move(r * .22, 0, 0) for x in t]
        return disc(r, ("#1d3f8a",), .15) + join(ry) + lathe([(r * .48, r * .2), (r * .46, r * .25), (0, r * .27)], 24, "paint #e4e2da rough=.35", "x")
    if k == "sunburst":
        return sunburst(w or 12, None, mt or "brass")
    if k in ("cross", "opolchenie cross", "maltese cross", "roman cross"):
        return cross(w or 4.2, mt or "brass", {"cross": "iron"}.get(k, q[0]))
    if q[0] == "cockade":
        return disc((w or 3.0) / 2, (q[1] if len(q) > 1 else "black,white,black").split(","))
    if q[0] == "rosette":
        return cockade((w or 6.0) / 2, (q[1] if len(q) > 1 else "black").split(","))
    p = relief(k)
    return p.mat(m).scale(w or dict(eagle=9.0, condor=8.0, crown=3.4, skull=5.0, anchor=2.6, edelweiss=2.2, wings=5.0, grenade=2.4, fleur=3.0, dagger=3.6).get(q[0], 4.2))


# ================================================================ names
also("cavalier hat", "felt hat", color="#3a2d24", height=12, top=.84, brim=(10.5, 12, 12), slope=(-3, -8, -8), cock=(-88, 40, 74), curl=(12, 0, 8), wave=.9, plume="white+red", side=62, band="#6d5a36", bandkind="roll", bandh=2.2)
also("musketeer hat", "felt hat", color="#2c2521", height=11, top=.86, brim=(8.5, 9.5, 9.5), slope=(-10, -14, -14), wave=1.1, band="#4a3a2a", bandkind="ribbon")
also("capotain", "felt hat", color="black", height=17, top=.66, shoulder=1.4, dome=.2, brim=(7, 7.5, 7), slope=(-4, -2, -4), wave=.3, bandkind="belt", band="#141214", bandside=0, bandh=2.4)
also("round hat", "felt hat", color="black", height=11.5, top=.94, shoulder=2.4, brim=(7, 7.5, 7), slope=(-6, -4, -6), cock=(90, 34, 82), cockade=("black",), wave=.3, edge="#141214")
also("slouch hat", "felt hat", color="#5a4a36", height=13, top=.86, shoulder=3.2, dent="crease", brim=(8, 7.6, 8), slope=(-10, 4, -4), curl=(0, 20, 0), wave=.8, band="#2a2320", bandh=2.2)
also("campaign hat", "felt hat", color="#8a7a52", height=14.5, top=.92, shoulder=4.2, dome=1.2, dent="montana", brim=(8.2, 8, 8.2), slope=(-3, 0, -3), wave=.06, rows=3, band="sky", bandkind="cords", bandh=1.4, t=.28)
also("hardee hat", "felt hat", color="black", height=15.2, top=.82, shoulder=1.6, dome=.2, brim=(8, 8, 8), slope=(-3, 0, -3), wave=.12, cock=(90, 34, 84), band="sky", bandkind="cords", bandh=1.4, plume="black", side=-88, edge="#141214")
also("sombrero", "felt hat", color="#8d7a5c", height=20, top=.62, shoulder=5, dome=1.5, dent="pinch", brim=(18, 19, 18), slope=(2, 4, 2), curl=(62, 70, 62), rollup=(.45, 1), wave=.3, band="#5a3a24", bandkind="roll", bandh=2.4, edge="#6b4a2a")
also("bowler", "felt hat", color="black", height=12.5, top=.98, shoulder=6.8, dome=.9, brim=(4.6, 4.4, 4.6), slope=(-10, 6, -10), curl=(10, 110, 10), rollup=(.35, 1), wave=0, band="black", bandh=2.8, edge="black")
also("top hat", "felt hat", color="black", height=16, top=1.0, shoulder=.8, dome=.1, belly=-.45, brim=(4.8, 5.2, 4.8), slope=(-8, 4, -8), curl=(6, 80, 6), wave=0, band="black", bandh=3.2, edge="black")
also("straw hat", "felt hat", color="straw", straw=1, height=11, top=.86, shoulder=2.6, brim=(9.5, 10, 9.5), slope=(-8, -5, -10), wave=.7, band="#6b2420", bandh=2.4, t=.22)
also("boater", "felt hat", color="straw", straw=1, height=8.6, top=.99, shoulder=.6, dome=.1, brim=(6.8, 6.8, 6.8), slope=0, wave=.02, band="navy", bandh=3.6, t=.3)


# ---------------------------------------------------------------- bonnets of the 16th century, czapkas, pith helmets
def slashes(b, places, l=2.6, w=.62, inner="yellow", edge=None, off=.05, turn=0.0):
    """cuts in the cloth with the lining puffing out: places = [(angle, height), ...] on a surface (Skin)"""
    y = np.linspace(-1, 1, 11)
    x = np.linspace(-1, 1, 5)
    g = np.sqrt(np.clip(1 - y ** 2, 0, 1)) ** .8 * w
    P = np.stack([np.stack([.30 * (1 - k * k) * g / w + 0 * y, k * g, y * l], 1) for k in x])
    p = grid(P[:, ::-1], mat=inner)
    e = tube(np.concatenate([np.stack([0 * y + .04, g, y * l], 1), np.stack([0 * y + .04, -g, y * l], 1)[::-1][1:-1]]), .07, 4, edge or inner, closed=True)
    return join([b.lay(p + e, a, z, off, turn) for a, z in places])


@hat("landsknecht bonnet", color="#7a1f1c", lining="yellow", plume="white+red+yellow", brim=8.6, lappets=6, tilt=-20, trim="gold", strap="under")
def bonnet(o):
    """flat cloth bonnets of about 1500-1580. brim (width) lappets (pieces the brim is cut into, 1 whole) lift (degrees they stand up: front, side, back) slash (cuts per piece) lining (colour in the cuts) | crown=(cm beyond the head, height) puffs (gathers round a high crown) | tilt | coif (colour of the close cap below, False none) | plume side | trim (cord on the edges) | badge (medal) | strap"""
    sd = -1 if (o.tilt or 0) <= 0 else 1
    if o.trim == "none":
        o["trim"] = None
    s = o.sit(6.4, 4.2, roll=o.tilt or 0, gap=.75, n=96)
    n, r, w0 = s.n, s.r + .2, o.wear
    a = np.degrees(angles(n))
    m, li = fabric(o, kind=o.stuff or "felt"), stuff(o.lining, "silk", w0)
    ov, H = o.crown or (1.6, 8.6)
    c = np.cos(np.radians(a))
    wob = noise(np.stack([c, np.sin(np.radians(a))], 1), .45, o.seed)
    if o.puffs:                                                 # crown gathered into the band
        k = 1 + .045 * np.cos(np.radians(a) * o.puffs)
        R = [po(r, 0), po(r + .1, .6), po((r + ov) * k, H * .45), po((r * .92 + ov) * k, H * .80), po((r * .55 + ov * .5) * k, H * 1.0), po(0 * r, H * .98)]
    else:
        R = [po(r, 0), po(r + ov * .7, 1.4), po(r + ov + .3 * wob, 3.4 + .5 * wob), po((r + ov) * .86, H * .70), po((r + ov) * .45, H * .97), po(0 * r, H)]
    P = skin(R, 5)
    P = P + normals(P) * (.24 * noise(P, 2.8, o.seed + 1) * smooth(np.arange(len(P)), 3, 8)[:, None])[..., None]
    P[1:] = clear(s, P[1:], .6)
    b = Skin(P)
    out = [shell(P, .18, (m, li, m), 1)]
    if o.coif != False:
        cs = o.coif or "#b08a3c"
        D = np.stack([s.dome(e, -.42) for e in (-26, -14, 0, 14, 30)])
        out.append(sheet(D, own("knit", cs, wear=.3, rib=.09)))
        out.append(tube(D[0], .16, 6, own("knit", cs, wear=.3, rib=.09), closed=True))
    k, wd = o.lappets, o.brim
    lift = keyed(a, dict(zip((0, 90, 180), o.lift or (12, 20, 8))))
    rng = np.random.default_rng(o.seed)
    span = 360 / k
    tr = lace(o.trim) if o.trim else m
    S = []
    for i in range(k):
        full = k == 1
        u = np.linspace(-1, 1, 97 if full else 27)
        half = 180 if full else span * .56
        A = i * span + o.get("turn", 26) + u * half
        lf = np.interp(A % 360, np.append(a, 360), np.append(lift, lift[0])) + (0 if full else rng.normal(0, 4)) + 4 * noise(np.stack([np.cos(np.radians(A)), np.sin(np.radians(A))], 1), .4, o.seed + 9)
        g = wd * (1 - (0 if full else .9) * np.abs(u) ** 7) * (1 + .03 * rng.normal())
        r0 = np.interp(A % 360, np.append(a, 360), np.append(r, r[0])) - .1
        v = np.linspace(0, 1, 9)[:, None]
        cu = (o.curl if o.curl is not None else 16) * v ** 2
        f = np.radians(lf[None] + cu)
        rr = r0[None] + g[None] * v * np.cos(f)
        zz = .35 + g[None] * v * np.sin(f) + .34 * np.sin(np.radians(A) * 5 + i * 2)[None] * v ** 1.5 + (0 if full else (i % 2) * .30 * (1 - .4 * v) + .10 * np.abs(u)[None])
        G = np.stack([rr * np.cos(np.radians(A)), rr * np.sin(np.radians(A)), zz], -1)
        out.append(slab(G[:, ::-1], .26, (m, li if o.under else m)))
        e = np.concatenate([G[:, 0], G[-1, 1:-1], G[::-1, -1]]) if not full else G[-1]
        if o.trim:
            out.append(tube(e, .13, 5, tr, closed=full))
        if o.slash:
            q = o.slash
            up = normals(G, False)
            for x in (np.arange(q) + .5) / q * 1.5 - .75:
                j = int(round((x + 1) / 2 * (len(u) - 1)))
                for lo, hi in ((.20, .86),):
                    t = np.linspace(lo, hi, 9)
                    L = np.stack([np.interp(t, v[:, 0], G[:, j, q_]) for q_ in range(3)], 1)
                    T = unit(G[4, min(j + 1, len(u) - 1)] - G[4, max(j - 1, 0)])
                    N_ = unit(np.cross(T, L[-1] - L[0]))
                    N_ = N_ * np.sign(N_[2])
                    y = np.linspace(-1, 1, 5)
                    wg = np.sin(np.linspace(0, PI, 9)) ** .7 * .52
                    for sg in (1, -1):
                        Q = np.stack([L + np.outer(wg * y_, T) + sg * np.outer((.10 if sg > 0 else .34) + .22 * (1 - y_ ** 2) * wg / .52, N_) for y_ in y])
                        out.append(grid(Q if sg < 0 else Q[::-1], mat=li))
    if o.slashc:                                                # cuts in the crown
        out.append(slashes(b, [(x, 3.4 + (i % 2) * .8) for i, x in enumerate(range(15, 375, 360 // o.slashc))], 1.5, .5, li, tr))
    if o.plume:
        q = o.plume.split("+")
        for i, cc in enumerate(q):                              # feathers lie on the brim and fall over its edge
            a0 = (o.side if o.side is not None else sd * -62) + i * 21 * -sd
            t = np.linspace(0, 1, 7)
            A = a0 - sd * -1 * 0 + sd * -1 * (-t * 74)
            rr = np.interp(A % 360, np.append(a, 360), np.append(r, r[0])) + np.interp(t, (0, .3, .7, 1), (.8, 4.2, 7.0, 10.5))
            z = np.interp(t, (0, .25, .6, .85, 1), (2.2, 4.6 + .5 * i, 4.4, 2.0, -2.0))
            Q = np.stack([rr * np.cos(np.radians(A)), rr * np.sin(np.radians(A)), z + np.interp(A % 360, np.append(a, 360), np.append(lift, lift[0])) * .06], 1)
            out.append(ostrich(Q, 6.0, cc, seed=o.seed + i, up=unit(Q * (1, 1, 0)) * .35 + (0, 0, 1.0), detail=o.detail))
    if o.badge:
        out.append(b.lay(badge(o.badge, o.badgew or 3.0), o.badgea if o.badgea is not None else 35 * sd, 3.6, .1))
    if o.strap:
        chinstrap(o, tuple(s.dome(-12, -.1)[n // 4]), o.strap, .7, .1, tr if o.trim else m)
    cover(o)
    return out


@hat("czapka", color="crimson", trim="white", metal="brass", plate="sunburst", height=20.5, waist=(.86, 9.4), side=17.6, peak=(5.4, 62, 26), plume="red:.35,white", chin="scales", cords="white", rays=40, cockade="blue,red,white")
def czapka(o):
    """lancer caps with a square top. color (cloth of the upper part) skull (leather colour) height waist=(part of the head's width, height) side (length of the square) | plate (sunburst, eagle ...) plate text platem | trim (piping) cords (colour, None) | plume plumel plumek (hackle, fall) cockade | peak | chin (scales, strap) | soft (Polish field cap)"""
    s = o.sit(4.4, 2.6, gap=.8, n=96)
    n, r, w0, H = s.n, s.r + .3, o.wear, o.height
    a = np.degrees(angles(n))
    lea, m, tr = patent(o.skull or "#0f0e10", w0), stuff(o.color, "wool", w0), lace(o.trim) if o.trim else None
    k, zw = o.waist
    h = o.side / 2
    q = lambda f, p=16: h * f / ((np.abs(np.cos(np.radians(a + 45))) ** p + np.abs(np.sin(np.radians(a + 45))) ** p) ** (1 / p))
    rw = r * k * .5 + r.mean() * k * .5
    lean = o.lean or 0
    Lo = skin([po(r, 0), po(r * .985, zw * .4), po(rw * 1.01, zw * .82), po(rw, zw)], 5)
    mid = q(.80, 6) * .5 + rw * .5
    rows = [po(rw + .03, zw), po(rw * .98 + .05, zw + .8), po(mid, zw + (H - zw) * .52, dx=lean * .4), po(q(.97, 12), H - .7, dx=lean), po(q(1.0), H, dx=lean)]
    U = skin(rows, 6)
    U = U + normals(U) * (.10 * np.abs(np.cos(np.radians(a) * 30))[None] ** .5 * smooth(U[..., 2], zw + .5, zw + 2) * smooth(U[..., 2], H, H - 1) * (0 if o.plain else 1))[..., None]
    U = U + normals(U) * (.12 * noise(U, 3, o.seed) * (1 if not o.soft else 3) * smooth(U[..., 2], zw, zw + 2))[..., None]
    T = skin([po(q(1.0), H + .02, dx=lean), po(q(.965), H + .22, dx=lean), po(q(.60), H + (.05 if o.soft else .15), dx=lean), po(0 * r, H + (-.6 if o.soft else .1)) + (lean, 0, 0)], 2)
    b, bu = Skin(Lo), Skin(U)
    out = [shell(Lo, .25, (lea if not o.soft else m, "leather #3a2a1c", lea), 2), sweat(b, .3, 3), sheet(U, m), sheet(T, lea if not (o.soft or o.topc) else stuff(o.topc or o.color, "wool", w0))]
    if tr:
        for x in (0, 90, 180, 270):                             # piping up the four edges and round waist and top
            L = bu.at(np.full(18, float(x)), v=np.linspace(.03, .985, 18), off=.05)[0]
            out.append(tube(L, .17, 6, tr))
        out.append(tube(U[-1] + (0, 0, .05), .19, 6, tr, closed=True))
    if not o.soft:
        out.append(bu.band(zw - .02, zw + 1.6, .14, tr or m, 2) if o.waistband != False and tr else sheet(U[:1].repeat(2, 0) + np.array([[[0, 0, 0]], [[0, 0, .01]]]), m))
        out.append(b.band(.05, 1.5, .13, lea, 2))
    if o.band:
        out.append(b.band(.05, 3.0, .13, stuff(o.band, "wool", w0), 2))
    pw, half, dr = o.peak
    out.append(peak(r + .15, pw, half, dr, .05, sag=8, mt=lea, trim=o.metal, under=patent("#1c3020", .2), power=2.6))
    if o.plate:
        pm = o.platem or o.metal
        if o.plate == "sunburst":
            g = sunburst(11.8, None, pm, o.rays) + plaque("shield", 4.8, 5.0, "silver" if o.metal != "silver" else "brass", None, (o.text or "N", 2.6, .2)).move(.45, 0, 1.2) if o.text != "" else sunburst(11.8, None, pm, o.rays)
            out.append(b.lay(g, 0, 2.6, .28))
        else:
            g = badge(o.plate, o.platew or 9.0, pm)
            out.append(b.lay(g, 0, o.platez or 6.0, .14))
    cx = lambda x, z, off=.0: bu.at(x, z, off)
    if o.cockade != False:
        p, w = cx(90 if o.plumea is None else o.plumea, H - 2.2, .15)
        ck = disc(2.2, o.cockade.split(","), .2) if isinstance(o.cockade, str) else cockade(2.2, o.cockade)
        ck.v = ck.v @ facing(w)[0].T + p
        out += [ck]
        if o.cross:
            c = cross(2.6, "silver")
            c.v = c.v @ facing(w)[0].T + p + w * .4
            out.append(c)
    if o.plume:
        p, w = cx(90 if o.plumea is None else o.plumea, H - 1.0, .55)
        f = fall(o.plumel or 20, 1.4, o.plume, n=900, seed=o.seed, detail=o.detail) if o.plumek == "fall" else hackle(o.plumel or 24, 1.9, o.plume, seed=o.seed, lean=1.5, detail=o.detail)
        out += [f.move(*(p + (0, 0, .6))), lathe([(.4, -2.2), (.8, -1.6), (.95, .2), (.8, .5), (.3, .6)], 16, stuff(o.metal, "paint")).move(*p)]
    if o.cords:                                                 # from the left corner round the front to the right one and tassels
        cm_ = lace(o.cords)
        for (a0, a1, sag, z) in ((88, -88, 6.0, H - 2.4), (92, 268, 5.0, H - 2.4)):
            t = np.linspace(0, 1, 30)
            A = a0 + (a1 - a0) * t
            L, u = [], []
            for x, zz in zip(A, z - sag * np.sin(PI * t) ** .8):
                p, w = (bu if zz > zw else b).at(x, zz, .42)
                L.append(p)
                u.append(w)
            out.append(plait(np.array(L), .75, cm_, np.array(u)))
        p, w = cx(-90, H - 2.4, .6)
        for i in range(2):
            L = path(np.array([p, p + w * .9 + (.6 * (i * 2 - 1), 0, -2.5), p + w * .7 + (1.1 * (i * 2 - 1), 0, -7.0 - 2 * i)]), 18)
            out += [cord(L, .2, cm_, n=26), tassel(5.0, .85, cm_, seed=i).move(*L[-1])]
    p0 = tuple(b.at(84, 1.6, .35)[0])
    if o.chin == "scales":
        scales(o, p0, "under", mt=o.metal, boss=o.metal)
    elif o.chin:
        chinstrap(o, p0, "under", 1.4, .15, "leather #1a1412", o.metal)
    cover(o)
    return out


PITH = dict(
    foreign=dict(front=5.6, back=3.2, rows=[({0: 15.8, 45: 14.4, 90: 13.4, 135: 15.2, 180: 18.0}, {0: -1.9, 45: -2.3, 90: -2.9, 135: -4.6, 180: -6.6}), ({0: 13.9, 45: 12.7, 90: 11.8, 135: 13.4, 180: 15.2}, {0: -.4, 90: -1.0, 135: -1.6, 180: -2.6}), ((12.2, 10.7, 12.4), (1.3, 1.0, .5)), ((11.9, 10.4, 12.0), 4.0), ((10.8, 9.5, 10.9), 7.8), ((8.0, 7.1, 8.1), 11.2), ((4.0, 3.6, 4.0), 13.2), (0, 13.7)]),
    wolseley=dict(front=5.8, back=3.6, rows=[({0: 17.2, 45: 16.0, 90: 15.0, 135: 16.6, 180: 18.8}, {0: -1.7, 45: -2.0, 90: -2.6, 135: -3.6, 180: -4.4}), ({0: 14.6, 45: 13.6, 90: 12.7, 135: 14.2, 180: 15.6}, {0: -.4, 90: -.9, 180: -1.7}), ((12.4, 10.9, 12.5), (1.2, 1.0, .7)), ((12.0, 10.5, 12.1), 3.8), ((10.9, 9.6, 11.0), 7.4), ((8.0, 7.1, 8.1), 10.6), ((4.0, 3.6, 4.0), 12.4), (0, 12.9)]),
    home=dict(front=4.8, back=2.8, rows=[({0: 14.9, 40: 13.2, 90: 11.2, 135: 12.6, 180: 15.4}, {0: -1.2, 40: -.6, 90: -.3, 135: -1.4, 180: -3.4}), ({0: 13.2, 40: 12.0, 90: 10.6, 135: 11.8, 180: 13.6}, {0: .2, 90: .2, 180: -.8}), ((11.8, 10.4, 11.9), (1.5, 1.3, 1.2)), ((11.5, 10.1, 11.6), 4.6), ((10.6, 9.4, 10.7), 8.8), ((8.0, 7.1, 8.1), 12.6), ((4.0, 3.6, 4.0), 15.0), (0, 15.7)]),
    topee=dict(front=6.0, back=3.8, rows=[({0: 17.6, 45: 17.0, 90: 16.2, 135: 17.4, 180: 18.8}, {0: -1.8, 45: -2.0, 90: -2.4, 180: -3.4}), ({0: 14.8, 45: 14.2, 90: 13.4, 180: 15.6}, {0: -.4, 90: -.7, 180: -1.2}), ((12.6, 11.2, 12.7), (1.3, 1.2, 1.0)), ((12.4, 11.0, 12.5), 4.0), ((11.6, 10.4, 11.7), 7.4), ((9.0, 8.1, 9.1), 10.0), ((4.6, 4.2, 4.6), 11.3), (0, 11.6)]))


@hat("pith helmet", color="#d9d2bf", shape="foreign", band="#d9d2bf", bandh=3.6, vent="button", chin="strap", gores=6, bind=1)
def pith(o):
    """cork helmets covered with cloth. shape: PITH (foreign, wolseley, home, topee) | band (puggaree colour) bandh pleats=False (plain band) flash (coloured patch on the left) | vent (button, spike, ball) spikeh | gores | bind (bound edge) bindc | plate badge badgew badgez | chin (strap, chain, None) chinup (over the front) | goggles | net cover"""
    k = PITH[o.shape]
    s = o.sit(k["front"], k["back"], gap=1.1, n=96)
    n, a, w0 = s.n, np.degrees(angles(s.n)), o.wear
    m = stuff(o.color, o.stuff or "canvas", w0)
    P = skin([po(r, z, n) for r, z in o.rows or k["rows"]], [4, 4, 4, 4, 4, 4, 3])
    g = o.gores
    if g:
        P = P - normals(P) * (.10 * np.abs(np.cos(np.radians(a) * g / 2))[None] ** 24 * smooth(P[..., 2], 0, 3))[..., None]
    b = Skin(P)
    un = stuff(o.under or "#4a5f3a", "cotton", w0)
    out = [shell(P, .42, (m, un, m), 3)]
    root = P[8:]
    c = Skin(root)
    out.append(sweat(c, .5, 3.0))
    H = P[-1, 0, 2]
    for x in ([360 * (i + .5) / g for i in range(g)] if g and not o.seamsat else o.seamsat or []):
        L, u = b.at(np.full(30, x), v=np.linspace(.10, .985, 30), off=.01)
        out.append(strip(L, u, .85, .08, m))
        for q in (-.3, .3):
            out.append(stitches(L + np.cross(u, unit(np.gradient(L, axis=0))) * q, u, .45, .28, .026, stuff(o.thread or "#a59c80", "linen")))
    if o.bind:
        out.append(binding(P, .42, .75, stuff(o.bindc or o.color, "canvas" if not o.bindc else "leather", w0), .06))
    if o.band:
        z0 = 1.2 if o.shape != "home" else 1.4
        out.append(ribbon(c, z0, z0 + o.bandh, o.band, "puggaree" if o.pleats != False else "belt" if o.pleats == "belt" else "roll" if o.pleats == "roll" else "puggaree") if o.pleats != False else c.band(z0, z0 + o.bandh, .14, stuff(o.band, "cotton", w0), 3))
    if o.flash:
        cs = o.flash.split(",")
        for i, cc in enumerate(cs):
            out.append(c.lay(box(.14, 3.0, 3.4 / len(cs), stuff(cc, "wool"), .04), 90, 1.3 + o.bandh * .5 + (i - (len(cs) - 1) / 2) * 3.4 / len(cs), .34))
    top = P[-1, 0]
    mt = stuff(o.trim or "brass", "paint")
    if o.vent == "button":
        out.append(lathe([(1.6, -.15), (1.7, .15), (1.5, .45), (.8, .55), (.75, .9), (1.45, 1.0), (1.5, 1.25), (1.1, 1.6), (0, 1.75)], 22, m).move(*top))
    elif o.vent:
        out.append(spike(o.spikeh or 7.6, mt, o.vent if o.vent != "spike" else "spike", 2.6).move(*(top - (0, 0, .15))))
    if o.plate:
        out.append(c.lay(plate_of(o.plate, o.trim or "brass").scale(o.platek or 1.0), 0, o.platez or 5.6, .12))
    if o.badge:
        out.append(c.lay(badge(o.badge, o.badgew or 4.0), o.badgea or 0, o.badgez or 5.8, .10 if not o.band or (o.badgez or 5.8) > 1.2 + o.bandh else .4))
    if o.metalrim:
        out.append(sweep(P[0] - normals(P)[0] * .2, ring(10, 1, k=3) * (.28, .30), mt, up=normals(P)[0], closed=True))
    if o.goggles:
        out.append(wear_goggles(o, c, o.goggles, "helmet", o.gogz or 4.6, o.gogm, back=3.0))
    if o.net:
        out.append(net(b, 2.6, .06, stuff(o.net if isinstance(o.net, str) else "#55523a", "linen"), seed=o.seed))
    if o.chinup:
        x = np.linspace(-90, 90, 41)
        L, u = b.at(x, v=np.interp(np.abs(x), (0, 90), (.20, .16)), off=.08)
        out.append(strip(L, u, 1.1, .12, "leather #5a3820"))
    q = c.at(82, .2, -.6)[0]
    if o.chin == "chain":
        curbchain(o, tuple(q + (0, .7, .8)), o.chinpos or "lip", o.trim or "brass")
        for sg in (1, -1):
            out.append(c.stick(lathe([(1.5, -.1), (1.5, .15), (1.1, .3), (.9, .55), (.4, .65), (0, .7)], 20, mt, "x"), sg * 82, 1.6, .05))
    elif o.chin:
        chinstrap(o, tuple(q), o.chinpos or "under", 1.4, .15, "leather #5a3820" if not o.strapm else o.strapm, "brass")
    cover(o)
    return out


also("landsknecht bonnet simple", "landsknecht bonnet", color="#2a2622", lining="#8f1d1b", plume="white", lappets=4, slash=None, trim="none", coif=False, strap=None)
also("landsknecht bonnet green", "landsknecht bonnet", color="#33502f", lining="#c9bd9c", plume="yellow+white", slash=2)
also("landsknecht captain", "landsknecht bonnet", brim=10.5, lappets=8, slash=2, plume="white+red+white+yellow", slashc=8, badge="sun gold")
also("tudor bonnet", "landsknecht bonnet", color="#1b1a1c", lappets=1, brim=5.2, tilt=-9, trim="gold", plume="white", coif=False, strap=None, crown=(2.2, 7.4), badge="regiment gold", badgew=2.4, lift=(-4, 2, -4), slashc=9, lining="#d8d3c4", stuff="velvet")
also("conquistador bonnet", "tudor bonnet", color="#7a1f1c", plume="white", brim=4.4, slashc=None)
also("flat bonnet", "tudor bonnet", plume=None, slashc=None, trim="none", badge=None, color="#2b2824", stuff="wool")
also("spanish toque", "tudor bonnet", crown=(1.8, 13.0), puffs=26, brim=3.0, lift=(-10, -8, -10), slashc=None, plume="white", tilt=-5)
CAPS["montera"] = dict(front=5.6, back=3.4, sharp=(), gores=4, rows=[(1, .1, 0), (1, .3, 3.0), (.95, .3, (7.6, 7.2, 7.6)), (.62, 0, (11.4, 10.6, 11.4)), (.25, 0, 13.2), (0, 0, 13.6)])
CAPS["montero"] = dict(front=5.4, back=3.2, sharp=(), gores=6, rows=[(1, .15, 0), (1, .5, 3.6), (1, .5, 7.2), (.76, 0, 10.6), (.38, 0, 11.9), (0, 0, 12.2)])
also("montera", "service cap", shape="montera", color="#1b1a1c", stuff="wool", strap=None, peak=None, curtain={0: 10.4, 26: 7.4, 60: 3.6, 90: 1.6, 120: 3.6, 154: 7.4, 180: 10.4}, curtaint=.34, flare=1.5, topbutton="cloth", soft=.8, curtaintrim="#1b1a1c")
also("montera red", "montera", color="#7b1f1c", flapm="#1b1a1c")
also("montero cap", "service cap", shape="montero", color="#6a2420", stuff="wool", strap=None, peak=(3.6, 50, 30), peakm="cloth", curtain={0: 4.6, 30: 5.2, 60: 6.6, 180: 6.8}, curtaint=.45, topbutton="cloth", soft=.8, split=(38, -38))
also("montero cap grey", "montero cap", color="#6a6660")
also("montero cap fur", "montero cap", color="#5a2a22", flapm="#4a3422", flapk="felt")
also("dragoon cap", "montero cap", color="#22305c", flapm="red", bagc=1)
also("czapka french", "czapka", color="#8e1f2c", text="4")
also("czapka polish", "czapka", color="#8e1f2c", metal="silver", trim="silver", cords="white", plume="white", plumel=26, plate="sunburst", text="N", cockade="white", cross=1, plumek="hackle")
also("czapka vistula", "czapka", color="#1f2f66", trim="yellow", cords="white", plume="black:.8,yellow", text="1")
also("czapka british", "czapka", color="#8f1d1b", trim="yellow", cords="gold", plume="red:.3,white", plumek="fall", cockade="black", plate="sunburst", text="", height=20)
also("czapka uhlan", "czapka", color="#0f0e10", plain=1, topc="#0f0e10", trim=None, waist=(.56, 13.4), side=15.6, height=18.4, plate="eagle prussian", platew=11.5, platez=6.2, cockade="black,white,black", plume=None, cords=None, chin="scales", metal="brass", waistband=False)
also("czapka uhlan parade", "czapka uhlan", color="#a5231c", topc=None, trim="white", plume="white", plumek="fall", plumel=22, cords="white")
also("czapka uhlan cover", "czapka uhlan", color="#8b8658", skull="cotton #8b8658", topc="#8b8658", plate=None, chin="strap", cockade=False)
also("czapka austrian", "czapka", color="#cda032", trim="gold", plate="eagle double", platew=6.5, platez=5.0, cords="yellow", plume="black:.75,yellow", cockade="black,yellow", height=19)
also("czapka russian", "czapka", color="#22305c", trim="white", plate="eagle double", platew=7.0, platez=5.0, cords="white", plume="white", plumek="fall", cockade="black,orange,black,white")
also("rogatywka", "czapka", soft=1, color="#6b6d4c", trim="#6b6d4c", band="#22305c", waist=(.96, 4.4), height=10.6, side=17.6, peak=(4.8, 60, 44), plate="eagle double silver", platem="silver", platew=3.8, platez=2.6, cockade=False, plume=None, cords=None, chin=None, skull="wool #6b6d4c", lean=.6)
also("pith helmet khaki", "pith helmet", color="#a8946a", band="#a8946a")
also("pith helmet spike", "pith helmet", vent="spike", chin="chain", badge="regiment brass", badgew=5.0, badgez=6.8)
also("pith helmet french", "pith helmet", shape="topee", color="#d9d2bf", band="#d9d2bf", pleats=False, bandh=2.4, badge="anchor brass", badgew=4.0, badgez=6.4, gores=4)
also("pith helmet french khaki", "pith helmet french", color="#8f8458", band="#8f8458")
also("pith helmet german", "pith helmet", color="#b09a6a", band="#4a5a3a", pleats=False, bandh=2.6, badge="eagle prussian silver", badgew=4.4, badgez=6.6)
also("pith helmet american", "pith helmet", color="#b3a479", band=None, gores=4)
also("pith helmet brazilian", "pith helmet french khaki", badge="star brass")
also("wolseley helmet", "pith helmet", shape="wolseley", color="#a8946a", band="#a08c5e", bandh=4.2, flash="#7b1426", bindc="#6b4a2c")
also("wolseley helmet white", "wolseley helmet", color="#d9d2bf", band="#d9d2bf", flash=None)
also("sun helmet", "wolseley helmet", shape="topee", flash=None, bindc=None)
also("home service helmet", "pith helmet", shape="home", color="#1c2134", band=None, vent="spike", plate="star", platek=1.0, chin="chain", stuff="wool", metalrim=None, bindc="#17130f", under="#2a2320", gores=2)
also("home service helmet green", "home service helmet", color="#1f2b22", trim="blued")
also("home service helmet artillery", "home service helmet", vent="ball")
also("police helmet", "home service helmet", vent="button", color="#15171f")


# ---- soft hats of the 20th century
def loops(b, z=.3, h=2.4, mt="olive", n=20):
    """webbing band sewn down in loops for twigs"""
    out = [b.band(z, z + h, .10, mt, 2)]
    for i in range(n):
        a = (i + .5) * 360 / n
        L, u = b.at(np.full(5, a), np.linspace(z + .15, z + h - .15, 5), .12)
        out.append(strip(L, u, .32, .06, mt))
    return join(out)


SOFT = dict(top=.90, shoulder=1.6, dome=.5, band=None, stuff="cotton", t=.18, vents=1, wave=1.0)
also("boonie hat", "felt hat", color="olive", height=8.8, brim=(6.2, 6.4, 6.2), slope=(-16, -12, -18), curl=(6, 14, 4), rows=7, loopsm=1, strap="under", strapw=.5, strapm="leather #2a2018", **SOFT)
also("boonie hat tiger", "boonie hat", color="tiger")
also("boonie hat erdl", "boonie hat", color="erdl")
also("boonie hat lizard", "boonie hat", color="lizard")
also("jungle hat", "boonie hat", color="#5f6444", rows=5, brim=(5.8, 6.0, 5.8))
also("bush hat", "boonie hat", color="#8a8054", height=9.6, brim=(6.6, 6.8, 6.6), rows=6)
also("french bush hat", "boonie hat", color="#6f6c45", brim=(7.4, 7.8, 7.4), cock=((88, 44, 96), (-88, 44, 96)), height=9.4, strap=None)
also("panama soviet", "boonie hat", color="#a08f62", height=10.4, brim=(6.6, 6.8, 6.6), slope=(-12, -10, -12), loopsm=None, band="#a08f62", bandkind="ribbon", badge="star #8e1512", badgew=2.8, badgez=4.6, strap=None)
also("slouch hat australian", "felt hat", color="#85754c", height=13.0, top=.90, shoulder=3.4, dent="crease", brim=(8.0, 8.4, 8.0), slope=(-6, -4, -6), cock=(88, 40, 88), wave=.35, band="#a08c5e", bandkind="puggaree", bandh=3.4, badge="rising sun brass", badgew=6.4, badgea=88, badgeon="brim", strap="under", strapw=1.3)
also("slouch hat gurkha", "slouch hat australian", cock=None, badge=None, tilt=-10, brim=(7.0, 7.4, 7.0))
also("stetson", "felt hat", color="#8a6a48", height=14.5, top=.88, shoulder=3.4, dent="crease pinch", brim=(9.2, 9.6, 9.2), slope=(-6, 6, -4), curl=(0, 34, 0), rollup=(.4, 1), wave=.35, band="#3a2a1e", bandh=1.8, bandkind="belt")
also("vaquero hat", "sombrero", height=15, brim=(12.5, 13, 12.5), color="#5a4632", dent="crease", top=.8, curl=(30, 40, 30), band="#2a1c14")
also("charro hat", "sombrero", color="#1b1a1c", band="silver", edge="silver", wave=.1)
also("sombrero straw", "sombrero", color="straw", straw=1, band="#3a2a20", edge=None, wave=.7)
also("straw hat torn", "straw hat", wear=.9, wave=1.5, band=None, brim=(8.5, 9.5, 9.0))
also("chupalla", "straw hat", height=8.6, top=.96, shoulder=1.2, brim=(8.6, 8.8, 8.6), slope=(-3, -1, -3), wave=.25, band="#1b1a1c")
also("llanero hat", "felt hat", color="#7a6a50", height=11, top=.86, brim=(8.4, 8.8, 8.4), slope=(-6, 0, -6), curl=(6, 26, 6), wave=.7, band="#2a1c14", bandh=1.6)
also("bandeirante hat", "felt hat", color="#4a3626", height=11.5, top=.84, brim=(11, 11.5, 11), slope=(-8, -10, -12), cock=(0, 40, 64), wave=1.0, band="#2a1c14", bandkind="belt", bandside=60)
also("gaucho hat", "felt hat", color="#2a2623", height=10, top=.92, shoulder=2.2, brim=(6.0, 6.2, 6.0), slope=(-4, 0, -4), curl=(0, 20, 0), wave=.4, band="black")
also("tyrolean hat", "felt hat", color="#2f4a34", height=13, top=.74, shoulder=2.4, dent="crease", brim=(5.6, 5.4, 5.6), slope=(-10, 6, -6), curl=(0, 40, 50), rollup=(.4, 1), wave=.3, band="cords", bandkind="cords", bandh=1.2, plume="cock", side=100)
also("tyrolean hat 1809", "felt hat", color="#1f1d1b", height=11, top=.80, shoulder=2, brim=(8.6, 9, 8.6), slope=(-4, 4, -4), cock=(90, 40, 60), wave=.6, band="green", bandh=2.2, plume="cock+eagle", side=85)
also("jager hat", "tyrolean hat 1809", color="#1b1a1c", plume="green", cock=(90, 44, 84), cockade=("black", "yellow"))
also("highwayman hat", "felt hat", color="#22201f", height=10, top=.9, brim=(9.5, 10, 9.5), slope=(-8, -10, -10), wave=.9, bandh=2.0)
also("puritan hat", "capotain")
also("sailor hat tarred", "felt hat", color="#17140f", stuff="patent", height=9.6, top=.97, shoulder=1.0, dome=.1, brim=(5.6, 5.8, 5.6), slope=(-4, 0, -4), wave=.25, band="navy", bandh=3.0, t=.25)
also("fedora", "felt hat", color="#5a5148", height=13.0, top=.84, shoulder=3.0, dent="crease pinch", brim=(6.2, 6.0, 6.2), slope=(-14, 6, 8), curl=(0, 24, 30), wave=.2, band="#2a2522", bandh=3.0)
also("bersaglieri hat", "felt hat", color="#17171a", stuff="patent", height=10, top=.97, shoulder=1.8, brim=(6.6, 6.8, 6.6), slope=(-6, 0, -6), wave=0, band="black", bandh=2, plume="cock+cock", side=-88, badge="grenade", badgea=-60, strap="under")
also("round hat rifleman", "round hat", color="#1d1b19", cock=(-90, 38, 84), plume="turkey", side=-96, cockade=None)
