"""Steam and steel warships: ironclads, battleships, destroyers, gunboats. See GUIDE_warship.md.
Everything here is in REAL METRES: x forward from amidships, y to port (left), z up from the waterline.
Ship(...) turns the metres into the game's units, sorts the parts to the game's bones and makes the Figure.
Materials are roles ("@hull @upper @deck @funnel @mast @gun ..."); the Ship's paint scheme says what they look like."""
import math
import numpy as np
import bpy
from . import mat, figure
from .mat import Net, rgb, shade, toward
from .core import *
U = 100 / 13.46                                                 # kit units in a real metre: rest positions and uv are stored at real size, so all kit materials fit


# ================================================================ small tools
def frames4(P, X, Z=(0, 0, 1)):
    """(n,4,4): origins P, local +X along X, local +Z near Z"""
    P, X = np.atleast_2d(np.asarray(P, float)), np.atleast_2d(np.asarray(X, float))
    X = np.broadcast_to(X, P.shape) / np.linalg.norm(X, axis=-1, keepdims=True)
    Z = np.broadcast_to(np.asarray(Z, float), P.shape)
    Y = np.cross(Z, X)
    l = np.linalg.norm(Y, axis=1, keepdims=True)
    Y = np.where(l < 1e-6, np.cross(np.broadcast_to((1., 0, 0), P.shape), X), Y)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    M = np.zeros((len(P), 4, 4))
    M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3], M[:, 3, 3] = X, Y, np.cross(X, Y), P, 1
    return M


def spot(x=0, y=0, z=0, yaw=0, pitch=0, s=1.0):
    """one 4x4: placed at x, y, z, turned by yaw (degrees to port), nose raised by pitch"""
    m = np.eye(4)
    m[:3, :3] = rot("z", yaw) @ rot("y", -pitch) * s
    m[:3, 3] = x, y, z
    return m


def many(part, M):
    """fast copies of a part at many 4x4 (list or array)"""
    M = np.asarray(M, float).reshape(-1, 4, 4)
    n, k, l = len(M), len(part.v), len(part.lv)
    if not n:
        return join([])
    v = np.einsum("nij,kj->nki", M[:, :3, :3], part.v) + M[:, None, :3, 3]
    o = np.arange(n)[:, None]
    return Part(v.reshape(-1, 3), lv=(part.lv[None] + o * k).ravel(), fs=np.append(0, (part.fs[None, 1:] + o * l).ravel()), uv=np.tile(part.uv, (n, 1)), mi=np.tile(part.mi, n),
                mats=part.mats, smooth=np.tile(part.sm, n), at={a: np.tile(x, (n,) + (1,) * (x.ndim - 1)) for a, x in part.at.items()})


def bars(A, B, r=.03, seg=4, mat="@upper", r2=None, caps=False):
    """straight round bars from points A to points B (n,3), all at once"""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    A, B = np.broadcast_arrays(A, B)
    n = len(A)
    if not n:
        return join([])
    d = B - A
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    M = frames4(A, d, np.where(np.abs(d[:, 2:]) > .95 * L[:, None], (1., 0, 0), (0, 0, 1.)))
    t = np.arange(seg) * 2 * np.pi / seg + np.pi / 4
    ra = np.broadcast_to(np.asarray(r, float), (n,))
    rb = ra if r2 is None else np.broadcast_to(np.asarray(r2, float), (n,))
    ring_ = M[:, None, :3, 1] * np.cos(t)[None, :, None] + M[:, None, :3, 2] * np.sin(t)[None, :, None]
    V = np.stack([A[:, None] + ring_ * ra[:, None, None], B[:, None] + ring_ * rb[:, None, None]], 1).reshape(-1, 3)
    j = np.arange(seg)
    f = np.stack([j, (j + 1) % seg, (j + 1) % seg + seg, j + seg], 1)
    F = (f[None] + (np.arange(n) * 2 * seg)[:, None, None]).reshape(-1, 4)
    w = 2 * np.pi * ra / seg
    uv = np.zeros((n, seg, 4, 2))
    uv[..., (1, 2), 1] = w[:, None, None]
    uv[..., 1] += (j[None] * w[:, None])[..., None]
    uv[..., (2, 3), 0] = L[:, None, None]
    p = Part(V, F, uv=uv.reshape(-1, 2), mat=mat)
    if caps:
        o = np.arange(n) * 2 * seg
        q = Part(V, [tuple((k + j[::-1]).tolist()) for k in o] + [tuple((k + seg + j).tolist()) for k in o], mat=mat, smooth=False)
        p = p + q
    return p


def line(P, r=.03, seg=5, mat="@upper", caps=False, closed=False):
    """round bar or wire along points; r a number or one per point"""
    return tube(np.asarray(P, float), r, max(3, sd(np.max(r), seg)) if seg > 5 else seg, mat, caps=caps, closed=closed)


def sag(a, b, drop=.0, n=9):
    """hanging line from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    P = a + (b - a) * t
    P[:, 2] -= (4 * t * (1 - t))[:, 0] * drop
    return P


def hard(P, wrap=False, mat="@upper", crease=28, wrap_uv=None, flip=False):
    """skin over a net of points (rows, columns, 3) like grid(), but edges sharper than `crease` degrees stay crisp"""
    P = np.asarray(P, float)
    Q = np.concatenate([P, P[:, :1]], 1) if wrap else P

    def split(D):                                               # D (k, m, 3): directions one after the other -> places with a corner
        l = np.linalg.norm(D, axis=2)
        a = np.einsum("kmi,kmi->km", D[:-1], D[1:]) / np.maximum(l[:-1] * l[1:], 1e-12)
        ok = np.minimum(l[:-1], l[1:]) > 1e-7
        ang = np.degrees(np.arccos(np.clip(np.where(ok, a, 1), -1, 1)))
        return np.nonzero(ang.max(1) > crease)[0] + 1
    r = [0] + split(np.diff(Q, axis=0)).tolist() + [len(Q) - 1]
    E = np.diff(Q, axis=1).transpose(1, 0, 2)
    c = split(np.concatenate([E, E[:1]], 0) if wrap else E).tolist()
    du = np.linalg.norm(np.diff(Q, axis=1), axis=2).max(0)
    dv = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
    u, v = np.append(0, np.cumsum(du)), np.append(0, np.cumsum(dv))
    n = P.shape[1]
    out = []
    if wrap and not c:
        cols = [np.arange(n + 1)]
    elif wrap:
        cols = [np.arange(a, b + 1) for a, b in zip(c, c[1:] + [c[0] + n])]
    else:
        cols = [np.arange(a, b + 1) for a, b in zip([0] + c, c + [n - 1])]
    for a, b in zip(r[:-1], r[1:]):
        for k in cols:
            i = k % n if wrap else k
            uu = np.where(k >= n, u[-1] + u[k % n], u[np.minimum(k, len(u) - 1)]) if wrap else u[k]
            full = wrap and len(k) == n + 1 and not c
            g = P[a:b + 1][:, i[:-1] if full else i]
            out.append(grid(g, wrap=full, mat=mat, uv=np.stack(np.meshgrid(uu, v[a:b + 1]), -1), flip=flip))
    return join(out)


def face(P, mat="@upper", up=True):
    """flat many-sided face over outline points (n,3) (z the same or gently sloped)"""
    P = np.asarray(P, float)
    ccw = .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0
    o = np.arange(len(P)) if ccw == up else np.arange(len(P))[::-1]
    p = Part(P, [tuple(o.tolist())], mat=mat, smooth=False)
    p.uv = P[p.lv, :2].copy()
    return p


def shell(rings, mat="@upper", top=None, bottom=None, crease=28):
    """closed outlines (n,3), one above the other, all with n points running counter-clockwise -> crisp walls; top, bottom: material of the end faces"""
    R = np.asarray(rings, float)
    p = [hard(R, True, mat, crease)]
    if top:
        p.append(face(R[-1], top))
    if bottom:
        p.append(face(R[0], bottom, False))
    return join(p)


def sd(r, n):
    """number of sides for a round part of radius r: small parts of big ships get fewer"""
    return max(5, min(n, int(4.4 * math.sqrt(max(r, 1e-6) / TH[0]))))


def spin(profile, seg=24, mat="@upper", axis="z", crease=28, arc=360, a0=0):
    """turned part with crisp steps: profile [(radius, height), ...] upwards"""
    pr = np.asarray(profile, float)
    seg = sd(pr[:, 0].max(), seg)
    t = np.radians(a0) + np.linspace(0, math.radians(arc), seg + (arc < 360), endpoint=arc < 360)
    P = np.stack([pr[:, :1] * np.cos(t), pr[:, :1] * np.sin(t), np.repeat(pr[:, 1:2], len(t), 1)], -1)
    p = hard(P, arc >= 360, mat, crease if seg > 11 or crease > 45 else 46)
    return p if axis == "z" else p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)) if axis == "x" else p.xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float))


_CB = None


def bx(l, w, h, b=.03, mat="@upper", at=(0, 0, 0)):
    """box with bevelled edges, standing on z = 0, centred in x and y; at: where"""
    global _CB
    if b < 1.5 * TH[0]:                                         # too small to see: plain box
        return box(l, w, h, mat).move(at[0], at[1], at[2] + h / 2)
    if _CB is None:                                             # 24 corners: three per box corner
        S = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        F = []
        for a in range(3):
            for s in (-1, 1):
                F.append([c * 3 + a for c in range(8) if S[c, a] == s])
        for a, c, e in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            for s in (-1, 1):
                for t in (-1, 1):
                    k = [i for i in range(8) if S[i, a] == s and S[i, c] == t]
                    F.append([k[0] * 3 + a, k[1] * 3 + a, k[1] * 3 + c, k[0] * 3 + c])
        F += [[c * 3, c * 3 + 1, c * 3 + 2] for c in range(8)]
        V = np.repeat(S, 3, 0) * (1 - .1 * (1 - np.tile(np.eye(3), (8, 1))))
        G = []
        for f in F:
            m = V[f].mean(0)
            q = V[f] - m
            n = np.cross(q[1] - q[0], q[2] - q[0])
            n = m if len(f) == 3 or abs(n @ n) < 1e-12 else n * np.sign(n @ m)
            x = frame(n)
            o = np.argsort(np.arctan2(q @ x[:, 2], q @ x[:, 1]))
            G.append(tuple(np.array(f)[o].tolist()))
        _CB = np.repeat(S, 3, 0), 1 - np.tile(np.eye(3), (8, 1)), G
    S, I, F = _CB
    half = np.array([l, w, h]) / 2
    b = min(b, half.min() * .9)
    v = S * (half - b * I)
    p = Part(v + (0, 0, h / 2), F, mat=mat, smooth=False)
    c = np.repeat(np.abs(np.array([np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]]) for f in F])).argmax(1), [len(f) for f in F])
    q = v[p.lv]
    p.uv = np.stack([np.where(c == 0, q[:, 1], q[:, 0]), np.where(c == 2, q[:, 1], q[:, 2])], 1)
    p.v += np.asarray(at, float)
    return p


# ---------------------------------------------------------------- outlines (all counter-clockwise seen from above)
def rrect(l, w, r=.3, n=3, x=0, y=0):
    """rounded rectangle; r one radius or (front, aft)"""
    rf, ra = r if hasattr(r, "__len__") else (r, r)
    out = []
    for sx, sy, a, q in ((1, -1, -90, rf), (1, 1, 0, rf), (-1, 1, 90, ra), (-1, -1, 180, ra)):
        t = np.radians(a + np.linspace(0, 90, n + 1 if q > 0 else 1))
        out.append(np.stack([sx * (l / 2 - q) + q * np.cos(t), sy * (w / 2 - q) + q * np.sin(t)], 1) if q > 0 else np.array([[sx * l / 2, sy * w / 2]]))
    return np.concatenate(out) + (x, y)


def oval(rx, ry=None, n=24, x=0, y=0, k=2.0):
    return ring(n, rx, k=k, ry=ry or rx) + (x, y)


def sym(half):
    """whole outline from its port half [(x, y >= 0), ...] running from the bow to the stern"""
    h = np.asarray(half, float)
    s = h[::-1] * (1, -1)
    return np.concatenate([h, s[(1 if h[-1, 1] < 1e-6 else 0):(-1 if h[0, 1] < 1e-6 else None)]])


def inset(o, d):
    """outline moved inwards by d (outwards when negative); d: number, one per edge, or fn(outward normals (n,2)) -> distances"""
    o = np.asarray(o, float)[:, :2]
    e = np.roll(o, -1, 0) - o
    n = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    d = np.broadcast_to(np.asarray(d(n) if callable(d) else d, float), (len(o),))
    m, b = np.roll(n, 1, 0), np.roll(d, 1, 0)
    c = (n * m).sum(1)
    q = 1 - c * c
    f = q < .01
    q = np.where(f, 1, q)
    r = o - m * np.where(f, (b + d) / 4, (b - c * d) / q)[:, None] - n * np.where(f, (b + d) / 4, (d - c * b) / q)[:, None]
    g = np.roll(r, -1, 0) - r
    if (d > .02).any() and ((g * e).sum(1) < -1e-6).any() and (m[:, 0] * n[:, 1] - m[:, 1] * n[:, 0] > -1e-6).all():
        r = _unfold(r, n, (o * n).sum(1) - d)
    return r


def _unfold(r, n, c):
    """corner points of a convex outline that was moved in so far that short edges vanished -> nearest places on the true outline n.x <= c"""
    R = np.abs(r).max() * 4 + 10
    P = np.array([[-R, -R], [R, -R], [R, R], [-R, R]], float)
    for a, b in zip(n, c):
        h = P @ a - b
        Q = []
        for i in range(len(P)):
            j = (i + 1) % len(P)
            if h[i] <= 0:
                Q.append(P[i])
            if (h[i] < 0) != (h[j] < 0) and h[i] != h[j]:
                Q.append(P[i] + (P[j] - P[i]) * h[i] / (h[i] - h[j]))
        if len(Q) < 3:
            return r * 0 + r.mean(0)
        P = np.array(Q)
    e = np.roll(P, -1, 0) - P
    t = np.clip(((r[:, None] - P) * e).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    q = P + e * t[..., None]
    return q[np.arange(len(r)), np.linalg.norm(q - r[:, None], axis=2).argmin(1)]


def chamfer(o, b=.08):
    """cuts the corners of a closed outline, so that edges catch the light"""
    o = np.asarray(o, float)
    out = []
    for q in (np.roll(o, 1, 0), np.roll(o, -1, 0)):
        l = np.maximum(np.linalg.norm(q - o, axis=1, keepdims=True), 1e-9)
        out.append(o + (q - o) / l * np.minimum(b, l * .4))
    return np.stack(out, 1).reshape(-1, o.shape[1])


def dense(o, step=2.5):
    """outline with more points on its long edges, for walls and decks that follow a curved sheer"""
    o = np.asarray(o, float)
    return np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(math.ceil(np.linalg.norm(b - a) / step))), endpoint=False)[:, None] for a, b in zip(o, np.roll(o, -1, 0))])


def lift(o, z):
    """2D outline -> 3D at height z (number, or fn(x, y))"""
    o = np.asarray(o, float)
    return np.c_[o[:, :2], z(o[:, 0], o[:, 1]) if callable(z) else np.full(len(o), float(z))]


def walk(o, step, closed=True, margin=0.0, n=None):
    """points at even steps along a line or outline -> positions, directions"""
    o = np.asarray(o, float)
    q = np.concatenate([o, o[:1]]) if closed else o
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
    L = s[-1] - 2 * margin
    n = n or max(2 - closed, int(round(L / step)) + (not closed))
    at = margin + (np.arange(n) * L / n if closed else np.linspace(0, L, n) if n > 1 else np.array([L / 2]))
    i = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(s) - 2)
    d = np.diff(q, axis=0)[i]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([np.interp(at, s, q[:, k]) for k in range(q.shape[1])], 1), d


# ================================================================ paint
def _mul(n, col, f, lo, hi):
    return n.mix(1.0, col, n.mix(f, (lo,) * 3, (hi,) * 3), "MULTIPLY")


def _xyz(n, v):
    return [n.put("ShaderNodeSeparateXYZ", None, i, Vector=v) for i in range(3)]


def _dirty(n, col, k, grime, tone="#2a2420", reach=.9, lo=.30, hi=.92):
    """wash of dirt where parts meet (ambient occlusion works across parts)"""
    if not grime:
        return col
    a = n.put("ShaderNodeAmbientOcclusion", {"samples": 5}, 1, Distance=reach * k)
    return n.mix(n.math("MULTIPLY", n.ramp(a, hi, lo), grime, clamp=True), col, rgb(tone))


def steelpaint(c, rough=.56, grime=.55, streak=.5, rust=.25, wear=.35, var=.10, plates=None, zones=(), camo=None, stains=None, hungry=0.0, rivets=0.0, wet=False, seed=0, gloss=0.0):
    """painted steel. c colour, plates (length, height) of the plating in metres, zones [(z, colour), ...] other colour below z (boot topping, bottom),
    camo / stains: pictures of the ship's sides made by the Ship, hungry: dents between the frames, rivets: rows along the seams, wet: dark and shiny near the water"""
    def fn(name, k=1.0):
        n = Net(name)
        P = n.rest(1 / U)
        x, y, z = _xyz(n, P)
        nz = _xyz(n, n.put("ShaderNodeNewGeometry", None, 1))[2]
        side = n.ramp(n.math("ABSOLUTE", nz), .75, .35)         # 1 on walls, 0 on flat tops
        port = n.math("GREATER_THAN", y, 0)
        base = rgb(c)

        def sides(im):                                          # both sides in one picture: port below, starboard above
            w = im["w"]
            v = n.math("MULTIPLY", n.ramp(z, w[2], w[3], 0, .5, False), 1)
            v = n.math("ADD", v, n.math("SUBTRACT", .5, n.math("MULTIPLY", port, .5)))
            t = n.t.nodes.new("ShaderNodeTexImage")
            t.image, t.extension = bpy.data.images[im["name"]], "EXTEND"
            n.t.links.new(n.put("ShaderNodeCombineXYZ", X=n.ramp(x, w[0], w[1], 0, 1, False), Y=v), t.inputs[0])
            return t
        col = sides(camo).outputs[0] if camo else n.mix(0.0, base, base)
        for zz, q in zones:
            col = n.mix(n.ramp(z, zz + .015, zz - .015), col, rgb(q))
        big, mid = n.noise(.10, 4, .6, vec=P, seed=seed), n.noise(.75, 5, .65, vec=P)
        col = _mul(n, col, n.ramp(big, .3, .7), 1 - var, 1 + var)
        col = _mul(n, col, n.ramp(mid, .3, .75), 1 + var * .5, 1 - var * .8)
        col = _mul(n, col, n.put("ShaderNodeNewGeometry", None, 8), .95, 1.05)
        h = n.math("MULTIPLY", mid, .15)
        if plates:
            uv = n.uv(1 / U)
            kw = dict(Vector=uv, Scale=1.0, Brick_Width=plates[0], Row_Height=plates[1])
            b = n.put("ShaderNodeTexBrick", {"offset": .5}, 1, Mortar_Size=.016, Mortar_Smooth=.3, **kw)
            t = n.put("ShaderNodeTexBrick", {"offset": .5}, 0, Mortar_Size=0, Color1=(1 - var * .8,) * 3 + (1,), Color2=(1 + var * .6,) * 3 + (1,), Bias=0, **kw)
            col = n.mix(1.0, col, t, "MULTIPLY")
            col = n.mix(n.math("MULTIPLY", b, .38), col, rgb("#1c1b1a"))
            h = n.math("SUBTRACT", h, n.math("MULTIPLY", b, 1.0))
            u, v, _ = _xyz(n, uv)
            if hungry:                                          # plates sucked in between the frames
                f = n.math("PINGPONG", u, .55)
                g = n.math("PINGPONG", n.math("ADD", v, plates[1] * .5), plates[1] * .5)
                d = n.math("MULTIPLY", n.ramp(f, 0, .5), n.ramp(g, 0, plates[1] * .42))
                h = n.math("SUBTRACT", h, n.math("MULTIPLY", d, n.math("MULTIPLY", n.ramp(n.noise(.22, 2, .5, vec=P), .35, .65, .2, 1.4), hungry * 1.6)))
            if rivets:
                q = n.math("PINGPONG", u, .11)
                w = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("PINGPONG", n.math("ADD", v, plates[1] * .5), plates[1] * .5), plates[1] * .5 - .09))
                r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", q, q), n.math("MULTIPLY", w, w)))
                h = n.math("ADD", h, n.math("MULTIPLY", n.ramp(r, .034, .012), rivets * .9))
        if streak:                                              # rain and rust runs down the walls
            s = n.noise(1.0, 5, .7, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(2.3, 2.3, .13)))
            s2 = n.noise(1.0, 4, .6, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(.9, .9, .10), Location=(31, 7, 3)))
            col = _mul(n, col, n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(s, .46, .70), streak), side, clamp=True), 1.0, .50)
            col = _mul(n, col, n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(s2, .5, .74), streak), side, clamp=True), 1.0, 1.28)
        if rust:
            e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .4, 1), n.ramp(n.noise(2.6, 6, .75, vec=P), .56, .72))
            col = n.mix(n.math("MULTIPLY", e, rust, clamp=True), col, rgb("#6b3a20"))
        if stains:
            t = sides(stains).outputs[0]
            fine = n.ramp(n.noise(1.0, 6, .75, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(9, 9, .5))), .25, .7, .35, 1.0)
            r, g, b = [n.math("MULTIPLY", n.put("ShaderNodeSeparateColor", None, i, Color=t), fine, clamp=True) for i in range(3)]
            col = n.mix(g, col, rgb("#26211d"))
            col = n.mix(b, col, toward(shade(base, 1.6), (.7, .7, .66), .5))
            col = n.mix(r, col, n.mix(n.noise(2.0, 4, .7, vec=P), rgb("#4b2412"), rgb("#a4602f")))
        ro = n.math("ADD", rough - .08, n.math("MULTIPLY", mid, .2))
        if wet:                                                 # slime and salt at the waterline, wet steel below
            w = n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(.35, 5, .7, vec=P), .5), 1.1))
            col = n.mix(n.ramp(w, .75, .15, 0, .45), col, rgb("#23271f"))
            col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(w, .55, .85), n.ramp(w, 1.7, .9)), n.ramp(n.noise(2.2, 6, .7, vec=P), .42, .7, 0, .30)), col, (.50, .51, .48))
            ro = n.math("SUBTRACT", ro, n.ramp(w, .5, .05, 0, .3), clamp=True)
        col = _mul(n, col, n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .35, 1), wear), 1.0, 1.45)
        col = _mul(n, col, n.math("MULTIPLY", n.math("SUBTRACT", 1, side), n.ramp(nz, 0, .5)), 1.0, .86)
        col = _dirty(n, col, k, grime)
        so = n.math("MULTIPLY", n.attr("soot", "Fac"), n.ramp(mid, .1, .5, .75, 1.0), clamp=True)
        col = n.mix(so, col, rgb("#131211"))
        return n.finish(col, ro, 0, n.bump(h, .55, .03 * k), Specular_IOR_Level=.42, Coat_Weight=gloss, Coat_Roughness=.2)
    return fn


def planks(c="#a8946f", w=.22, l=7.5, caulk=.018, rough=.78, var=.16, grime=.6, worn=.25, seed=0):
    """laid wooden deck: planks fore and aft with black seams"""
    def fn(name, k=1.0):
        n = Net(name)
        P = n.rest(1 / U, seed)
        q = rgb(c)
        kw = dict(Vector=P, Scale=1.0, Brick_Width=l, Row_Height=w)
        b = n.put("ShaderNodeTexBrick", {"offset": .37, "offset_frequency": 2}, 1, Mortar_Size=caulk, Mortar_Smooth=.2, **kw)
        col = n.put("ShaderNodeTexBrick", {"offset": .37, "offset_frequency": 2}, 0, Mortar_Size=0, Color1=shade(q, 1 - var) + (1,), Color2=shade(q, 1 + var) + (1,), Bias=0, **kw)
        g = n.noise(1.0, 5, .7, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(.7, 14, 3)))
        col = _mul(n, col, n.ramp(g, .3, .7), .84, 1.12)
        a, a2 = n.noise(.16, 5, .65, vec=P), n.noise(.7, 6, .7, vec=P)
        col = n.mix(n.math("MULTIPLY", n.ramp(a, .42, .7), worn), col, toward(shade(q, .62), (.16, .16, .155), .5))
        col = n.mix(n.math("MULTIPLY", n.ramp(a2, .55, .78), worn), col, shade(q, .45))
        col = n.mix(n.math("MULTIPLY", b, .82), col, (.012, .011, .010))
        col = _dirty(n, col, k, grime, "#1d1814", 1.2)
        nm = n.bump(n.math("SUBTRACT", n.math("MULTIPLY", g, .3), b), .5, .015 * k)
        return n.finish(col, n.math("ADD", rough - .08, n.math("MULTIPLY", a2, .16), clamp=True), 0, nm, Specular_IOR_Level=.3)
    return fn


def steeldeck(c="#5a5d5e", plate=(6.0, 1.8), rough=.82, grime=.6, rust=.25, strips=None, seed=0):
    """painted steel deck, or linoleum with metal strips across (strips = colour of the strips; plate = (distance, width))"""
    def fn(name, k=1.0):
        n = Net(name)
        P = n.rest(1 / U, seed)
        q = rgb(c)
        a, a2 = n.noise(.18, 5, .65, vec=P), n.noise(1.1, 7, .75, vec=P)
        col = n.mix(n.ramp(a, .3, .7), shade(q, .82), shade(q, 1.16))
        col = _mul(n, col, n.ramp(a2, .3, .75), 1.1, .8)
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(.5, 8, .78, vec=P), .56, .72), rust), col, rgb("#5e3a26"))
        b = n.put("ShaderNodeTexBrick", {"offset": .5 if not strips else 0}, 1, Vector=P, Scale=1.0, Brick_Width=plate[0], Row_Height=plate[1] if not strips else 40, Mortar_Size=.014 if not strips else .035, Mortar_Smooth=.2)
        col = n.mix(n.math("MULTIPLY", b, .4 if not strips else .8), col, rgb(strips) if strips else (.02, .02, .02))
        col = _dirty(n, col, k, grime, "#1a1715", 1.2)
        nm = n.bump(n.math("ADD", n.noise(9, 3, .8, vec=P), n.math("MULTIPLY", b, .7 if not strips else 1)), .3, .012 * k)
        return n.finish(col, n.math("ADD", rough - .1, n.math("MULTIPLY", a2, .2), clamp=True), 0, nm, Specular_IOR_Level=.3)
    return fn


def _paint(v, **kw):
    """'#777' or '#777 rust=.5' or 'planks #a99 w=.2' or 'steeldeck #555 plate=2.4,.9' or ready function or kit material text -> material maker"""
    if callable(v):
        return v
    w = v.split()
    num = lambda b: tuple(num(q) for q in b.split(",")) if "," in b else float(b) if b.replace(".", "").replace("-", "").isdigit() else b
    o = {a: num(b) for a, b in (x.split("=") for x in w[1:] if "=" in x)}
    if v[0] == "#":
        return steelpaint(w[0], **{**kw, **o})
    if w[0] in ("planks", "steeldeck", "linoleum"):
        c = next((x for x in w[1:] if x[0] == "#"), None)
        o.update(c=c) if c else None
        return planks(**o) if w[0] == "planks" else steeldeck(**({"c": "#6b4433", "strips": "#a88a4a", "plate": (1.9, 40), "rough": .5, "rust": .0, **o} if w[0] == "linoleum" else o))
    return v


BASE = dict(hull="#7b8285", bottom="#6b2c24", boot="#1c1d1f", upper="#858c8e", roof="steeldeck #666b6d", deck="planks #a3937a", funnel="@upper", cap="#232425", mast="@upper", gun="@upper", boat="#c9c6bb",
            dark="#3c4042", black="#161718", white="#dcd9ce", red="#8e2a20", buff="#c08a44", canvas="canvas #a39d8d", wood="wood #7a5836", spar="wood #b5803f gloss=.2", rope="rope #6f6047", tar="plain #17140f rough=.8 bumpy=0", brass="brass",
            steel="steel", glass="plain #0d1417 rough=.07 coat=.6 bumpy=0 var=.05", lamp="plain #cfd6d4 rough=.08 coat=1 bumpy=0", hole="plain #040404 rough=1 bumpy=0 var=0", net="rope #4a4236", chain="castiron", gold="gold wear=.2")
SCHEMES = dict(                                                 # change single roles with Ship(..., paint=dict(hull="#..."))
    grey={}, rn1906=dict(hull="#747b7d", upper="#7e8587", boat="#8b908f", cap="#2b2c2d"),
    rn_dark=dict(hull="#5b6468", upper="#626b6f", roof="steeldeck #4a4f52", boat="#6d7578"), rn_light=dict(hull="#a7b0b0", upper="#aeb6b5", roof="steeldeck #7d8283", boat="#b9beba"),
    victorian=dict(hull="#17181a", upper="#e2ddcf", roof="planks #a8946f", funnel="buff", mast="buff", gun="black", boot="#6e2d24", boat="white", cap="black"),
    white=dict(hull="#dedbd0", upper="#dcb06a", funnel="buff", mast="buff", gun="#3f4345", boot="#2f5a41", boat="white"),
    black=dict(hull="#1b1c1e", upper="#26282a", funnel="#1d1e20", mast="#8a6a40", gun="black", boat="white", roof="steeldeck #2c2d2e"),
    usn_haze=dict(hull="#b1b4b2", upper="#b9bcb9", roof="steeldeck #57514c", deck="steeldeck #4f4a46", cap="#1b1b1c", boot="#1a1a1b"),
    usn_blue=dict(hull="#46525f", upper="#4b5764", roof="steeldeck #39434e", deck="planks #46515d var=.06", cap="#1b1b1c"), usn_ms22=dict(hull="#46525f", upper="#929da3", roof="steeldeck #39434e", deck="planks #46515d var=.06"),
    usn_light=dict(hull="#c9ccc8", upper="#c3c7c4", roof="steeldeck #6a6f70"), kure=dict(hull="#5d6669", upper="#646d70", roof="linoleum #6b4433", deck="planks #a58f68"),
    german=dict(hull="#a2a8a5", upper="#b0b5b1", roof="steeldeck #5c6265", deck="planks #a08c68", boot="#4a4d4f"), french=dict(hull="#8f9aa2", upper="#98a2a9", roof="steeldeck #6b7175"), russian=dict(hull="#7f8c94", upper="#87949b", roof="steeldeck #5b4a44"),
    green=dict(hull="#8f9f7d", upper="#97a686", roof="steeldeck #5f6a55"))


class Canvas:
    """picture of both sides of the ship, painted with numpy: port side below, starboard above. Coordinates in metres (x, z)"""

    def __init__(self, x0, x1, z0, z1, res=14, fill=(0, 0, 0)):
        self.b, self.res = (x0, x1, z0, z1), res
        self.w, self.h = int((x1 - x0) * res), int((z1 - z0) * res)
        self.p = np.ones((2, self.h, self.w, 3), np.float32) * np.asarray(fill, np.float32)

    def _win(self, lo, hi):
        i0, i1 = int(max(0, (lo[0] - self.b[0]) * self.res)), int(min(self.w, (hi[0] - self.b[0]) * self.res + 2))
        j0, j1 = int(max(0, (lo[1] - self.b[2]) * self.res)), int(min(self.h, (hi[1] - self.b[2]) * self.res + 2))
        X, Z = np.meshgrid(self.b[0] + (np.arange(i0, max(i0, i1)) + .5) / self.res, self.b[2] + (np.arange(j0, max(j0, j1)) + .5) / self.res)
        return slice(j0, max(j0, j1)), slice(i0, max(i0, i1)), X, Z

    def poly(self, pts, colour, side=0):
        """filled polygon; side 1 port, -1 starboard, 0 both"""
        q = np.asarray(pts, float)
        j, i, X, Z = self._win(q.min(0), q.max(0))
        if X.size:
            m = np.zeros(X.shape, np.float32)
            for dx, dz in ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25)):
                x, z = X + dx / self.res, Z + dz / self.res
                a = np.zeros(X.shape, bool)
                for (x0, z0), (x1, z1) in zip(q, np.roll(q, -1, 0)):
                    if z0 != z1:
                        a ^= ((z0 > z) != (z1 > z)) & (x < (x1 - x0) * (z - z0) / (z1 - z0) + x0)
                m += a * .25
            for s in ([0, 1] if side == 0 else [0] if side > 0 else [1]):
                self.p[s, j, i] += m[..., None] * (np.asarray(colour, np.float32) - self.p[s, j, i])
        return self

    def run(self, x, z, side, length=1.5, width=.12, amount=.7, ch=0, rng=None):
        """streak running down from a point (into colour channel ch)"""
        j, i, X, Z = self._win((x - width * 4, z - length), (x + width * 4, z + .05))
        if X.size:
            t = np.clip((z - Z) / length, 0, 1)
            w = width * (.45 + 1.1 * t)
            m = np.exp(-((X - x) / w) ** 2) * np.clip(1 - t, 0, 1) ** 1.3 * amount * (Z <= z + .03)
            s = 0 if side > 0 else 1
            self.p[s, j, i, ch] = np.maximum(self.p[s, j, i, ch], m)

    def image(self, name, colour=False):
        a = np.concatenate([self.p[0], self.p[1]], 0)
        old = bpy.data.images.get(name)
        if old:
            bpy.data.images.remove(old)
        im = bpy.data.images.new(name, self.w, self.h * 2, alpha=False)
        im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        im.pixels.foreach_set(np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], 2).ravel())
        im.update()
        im.pack()
        return dict(name=name, w=self.b)


def scr(c):
    """'#rrggbb' -> screen colour 0-1"""
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def camouflage(kind, colours, L, H=30, seed=1):
    """ready patterns for Ship(camo=...): list of (colour, [(x, z), ...], side). kinds: dazzle, measure (US WW2 angular), admiralty (curved patches), splinter, baltic (black and white stripes), band (low dark false waterline)"""
    r = np.random.default_rng(seed)
    out = []
    a, b = -L / 2 - 3, L / 2 + 3
    for side in (1, -1):
        if kind == "dazzle":
            x = a
            while x < b:
                w, s, q = r.uniform(.03, .09) * L, r.uniform(-2.2, 2.2), r.uniform(.3, 1.6)
                out.append((r.choice(colours), [(x, -3), (x + w, -3), (x + w * q + s * H, H), (x + s * H, H)], side))
                if r.random() < .55:
                    z = r.uniform(1, 9)
                    out.append((r.choice(colours), [(x - w, z), (x + 2 * w, z + r.uniform(-2, 5)), (x + 2.4 * w, z + r.uniform(1, 4)), (x - w, z + r.uniform(1, 3))], side))
                x += w * r.uniform(.8, 1.5)
        elif kind in ("measure", "splinter"):
            for i in range(int(9 if kind == "measure" else 16)):
                x, w, h = r.uniform(a, b), r.uniform(.05, .13) * L * (1 if kind == "measure" else .6), r.uniform(4, 15)
                z = r.choice([-3, -3, r.uniform(1, 6)])
                s = r.uniform(-1.2, 1.2) * h
                out.append((colours[i % len(colours)], [(x, z), (x + w, z), (x + w + s * .4, z + h * .45), (x + w * .55 + s, z + h), (x + w * .1 + s, z + h * r.uniform(.7, 1)), (x - w * .2, z + h * .4)], side))
        elif kind == "admiralty":
            for i in range(8):
                x, w, h, z = r.uniform(a, b), r.uniform(.06, .14) * L, r.uniform(4, 11), r.uniform(-1, 7)
                t = np.arange(9) * 2 * np.pi / 9
                q = path(np.stack([x + np.cos(t) * w * r.uniform(.6, 1.2, 9), z + np.sin(t) * h * r.uniform(.5, 1.2, 9)], 1), 44, True)
                out.append((colours[i % len(colours)], q.tolist(), side))
        elif kind == "baltic":
            for x in np.linspace(-.33, .33, 4) * L:
                for d, w, c in ((0, 5, colours[0]), (5, 3, colours[1]), (-3, 3, colours[1])):
                    out.append((c, [(x + d - 6, -3), (x + d + w - 6, -3), (x + d + w + H - 6, H), (x + d + H - 6, H)], side))
        elif kind == "band":
            out.append((colours[0], [(a, -9), (b, -9), (b, 5.2), (a, 4.4)], side))
    return out


# ================================================================ hull
def _plan(s, aft, fore):
    """half breadth 0..1 over the length (0 stern .. 1 bow); aft, fore = (length of the taper, fullness, bluntness, width left at the end)"""
    def f(t, l, a, b, w=0.0):
        return w + (1 - w) * np.maximum(1 - (1 - np.clip(t / l, 0, 1)) ** a, 0) ** b
    return f(s, *aft) * f(1 - s, *fore)


BOWS = dict(                                                    # (z: -1 keel .. 0 water .. 1 deck, metres behind the foremost point as (share of draught, share of rake))
    ram=[(-1, 1.0, 0), (-.93, .55, 0), (-.8, .22, 0), (-.62, .05, 0), (-.45, 0, 0), (-.2, .05, .25), (0, .09, .45), (.4, .1, .8), (1, .1, 1)],
    straight=[(-1, .75, 0), (-.92, .33, 0), (-.8, .12, 0), (-.6, .03, 0), (-.4, 0, 0), (0, 0, 0), (1, 0, 0)],
    raked=[(-1, 1.1, 1.25), (-.93, .7, 1.2), (-.8, .4, 1.15), (-.5, .14, 1.07), (0, 0, 1), (.5, 0, .5), (1, 0, 0)],
    clipper=[(-1, 1.2, 1.15), (-.93, .8, 1.12), (-.8, .5, 1.08), (-.5, .2, 1.03), (0, 0, 1), (.3, 0, .82), (.6, 0, .52), (.85, 0, .2), (1, 0, 0)],
    bulb=[(-1, .55, .8), (-.9, .2, .62), (-.7, .05, .55), (-.45, .15, .7), (-.2, .12, .95), (0, 0, 1), (.3, 0, .80), (.6, 0, .48), (1, 0, 0)],
    plough=[(-1, .5, 0), (-.9, .1, 0), (-.8, 0, 0), (-.5, .15, .2), (0, .3, .5), (1, .4, 1)])
STERNS = dict(
    cruiser=[(-1, 1.65, 0), (-.7, 1.25, 0), (-.42, .72, 0), (-.18, .26, 0), (0, .06, 0), (.25, 0, 0), (.6, .02, .4), (1, .05, 1)],
    counter=[(-1, .75, 1), (-.4, .72, 1), (-.12, .66, 1), (0, .52, 1), (.12, .30, .9), (.3, .10, .62), (.55, 0, .35), (1, 0, 0)],
    round=[(-1, .8, .3), (-.7, .5, .3), (-.4, .2, .25), (0, .02, .2), (.3, 0, .1), (1, 0, 0)],
    transom=[(-1, 0, 1), (0, 0, 1), (1, 0, 0)],
    ram=[(-1, .9, 0), (-.8, .3, 0), (-.5, 0, 0), (0, .1, .4), (1, .1, 1)])


class Hull:
    """Hull(length, beam, draught, sheer) in metres. sheer: height of the side above water, a number or [(x, z), ...] from stern to bow.
    bow: ram straight raked clipper bulb plough; stern: cruiser counter round transom ram; or own tables [(z, metres behind the end), ...]. rake, rake_aft: metres the deck reaches (or falls back, for ram) beyond the waterline.
    water, deck = (aft, fore) tapers of the plan at the waterline and at the deck, each (length share, fullness 1.5 sharp .. 3 full, bluntness .5 round .. 1.3 hollow[, width left at the end]).
    full: midship section 2 round .. 8 box; ends = (stern, bow) 1 V-shaped .. 3 U-shaped; tumble: deck breadth / beam; flare 1 straight .. 2.5 hollow; rise = (x, z): keel climbs from x to height z at the stern; top: height where the deck plan holds."""

    def __init__(self, length, beam, draught, sheer, bow="ram", stern="cruiser", rake=1.0, rake_aft=1.0, water=((.42, 2.2, .95), (.44, 2.0, 1.05)), deck=((.45, 2.8, .7), (.5, 3.0, .82)), full=6.0, ends=(1.5, 1.2), tumble=1.0,
                 flare=1.7, rise=None, top=None, stem=.12, cols=80, rows=(8, 9)):
        self.L, self.B, self.T = length, beam, draught
        s = [(-1e3, sheer), (1e3, sheer)] if np.isscalar(sheer) else sheer
        q = spline_table(s, 200) if len(s) > 2 else np.asarray(s, float)
        self.zs = lambda x: np.interp(x, q[:, 0], q[:, 1])
        self.top = top or float(self.zs(length * .4))
        self.water, self.plan1, self.full, self.ends, self.tumble, self.flare, self.stem = water, deck, full, ends, tumble, flare, stem

        def prof(t, up, r):
            if isinstance(t, str):
                t = [(a * (draught if a < 0 else up), b * draught + c * r) for a, b, c in (BOWS if up == self.top else STERNS)[t]]
            t = spline_table(sorted(t), 120)
            return t[:, 0], t[:, 1]
        up2 = float(self.zs(-length * .5)) + 1e-9
        bz, bx_ = prof(bow, self.top, rake)
        sz, sx = prof(stern, up2, rake_aft)
        self.xb = lambda z: length / 2 - np.interp(z, bz, bx_)
        self.xs = lambda z: -length / 2 + np.interp(z, sz, sx)
        self.rise = rise
        self.transom = len(water[0]) > 3 or len(deck[0]) > 3
        t = np.linspace(0, 1, cols)
        self.s = .5 - .5 * np.cos(np.pi * t)
        self.rows = rows
        self.marks = []                                         # stains: (x, z, side, length, width, amount, channel)

    # ---- the surface
    def zk(self, s):
        if not self.rise:
            return np.full(np.shape(s), -float(self.T))
        x, z = self.rise[:2]
        u = np.clip((x - (-self.L / 2 + np.asarray(s) * self.L)) / (x + self.L / 2), 0, 1)
        return -self.T + (z + self.T) * u ** (self.rise[2] if len(self.rise) > 2 else 1.7)

    def half(self, s, z):
        """half breadth at the length share s and height z"""
        s, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float))
        p0 = _plan(s, *self.water)
        w0, w1 = p0 * self.B / 2, _plan(s, *self.plan1) * self.B / 2 * self.tumble
        u = np.maximum(z, 0) / self.top
        q = 1 + (self.flare - 1) * (1 - p0)
        up = w0 + (w1 - w0) * np.where(u <= 1, u ** q, 1 + (u - 1) * q * .7)
        k = self.zk(s)
        t = np.clip((z - k) / np.minimum(-k, -1e-6) * -1, 0, 1)
        e = self.ends[0] + (self.ends[1] - self.ends[0]) * s
        n = e + (self.full - e) * np.clip(p0, 0, 1) ** 3
        dn = w0 * np.maximum(1 - (1 - t) ** n, 0) ** (1 / n)
        return np.maximum(np.where(z >= 0, up, dn), self.stem * .5 * (z > k))

    def share(self, x, z):
        a, b = self.xs(z), self.xb(z)
        return np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)

    def y(self, x, z):
        """half breadth at x and height z"""
        return self.half(self.share(x, z), z)

    def at(self, x, z, side=1, out=0.0):
        """points on the side (n,3) and their outward normals; side 1 port, -1 starboard"""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(z, float))
        f = lambda a, b: np.stack([a, self.y(a, b), b], -1)
        dx, dz = f(x + .15, z) - f(x - .15, z), f(x, z + .12) - f(x, z - .12)
        n = np.cross(dz, dx)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        n = n * np.where(n[..., 1:2] < 0, -1, 1)
        s = np.array([1, side, 1.0])
        return (f(x, z) + n * out) * s, n * s

    def spots(self, x, z, side=1, out=0.0):
        """4x4 frames on the side for fittings modelled with their face to +X"""
        p, n = self.at(x, z, side, out)
        return frames4(p, n)

    def around(self, z, x0, step=1.2, n=None, out=0.0, margin=0.0):
        """4x4 frames at even steps round the stern at height z, facing outwards: from x0 on the port side to x0 on the starboard side"""
        def ring_(zz):
            a, t = float(self.xs(zz)), np.linspace(-1, 1, 161)
            x = a + (x0 - a) * np.abs(t) ** 2.2
            y = self.y(x, zz) * -np.sign(t)
            q = np.stack([x, y, np.full(161, zz)], 1)
            u = np.linspace(-1, 1, 41)                          # the flat of the stern itself
            f = np.stack([np.full(41, a), -u * abs(y[80 - 1]), np.full(41, zz)], 1)
            return np.concatenate([q[:80], f, q[81:]])
        P, d = walk(ring_(z), step, False, margin, n)
        A, B = (walk(ring_(z + e), step, False, margin, len(P))[0] for e in (-.25, .25))
        v = B - A
        m = np.cross(d, v)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        return frames4(P + m * out, m, v)

    def hammocks(self, x0, x1, base=1.0, h=.7, w=.6, mat="@white", n=None):
        """hammock nettings: the rolled hammocks under a painted cover on top of the bulwark, from x0 to x1; base: height of their foot above the deck edge"""
        x = np.linspace(x0, x1, n or int(abs(x1 - x0) / .55))
        z, i = self.zs(x), np.arange(len(x))
        y = self.y(x, z)
        r = 1 + .05 * np.sin(i * 2.4) + .03 * np.sin(i * 1.1)
        o = np.array([(.03, 0), (.10, .1 * h), (.09, .72 * h), (-.02, .95 * h), (-w / 2, h), (-w + .06, .95 * h), (-w - .02, .72 * h), (-w, 0)])
        P = np.stack([np.stack([x, np.maximum(y + a * r, .05), z + base + b * (1 + .03 * np.sin(i * 1.7))], 1) for a, b in o])
        g = hard(P[:, ::-1], mat=mat, crease=50)
        e = [Part(P[:, k], [tuple(range(len(o)))[::1 if k else -1]], mat=mat, smooth=False) for k in (0, -1)]
        return join([g] + e).both()

    def deckz(self, x):
        return self.zs(x)

    def edge(self, x0, x1, n=40, z=None, inset=0.0, dz=0.0):
        """port edge of the deck from x0 to x1: points (n,3)"""
        x = np.linspace(x0, x1, n)
        zz = self.zs(x) if z is None else z(x) if callable(z) else np.full(n, float(z))
        return np.stack([x, np.maximum(self.y(x, zz) - inset, 0), zz + dz], 1)

    def outline(self, x0, x1, z, inset=0.0, n=30):
        """closed outline (2D) of the hull between two x at height z, moved in by inset (number or fn(x))"""
        x = x0 + (x1 - x0) * (.5 - .5 * np.cos(np.linspace(0, np.pi, n)))
        y = np.maximum(self.y(x, z) - (inset(x) if callable(inset) else inset), .02)
        return sym(np.stack([x, y], 1)[::-1])

    # ---- parts
    def skin(self, mat="@hull", keel=True):
        nb, nt = self.rows
        s = self.s
        a = np.linspace(0, np.pi / 2, nb + 1)
        e = self.ends[0] + (self.ends[1] - self.ends[0]) * s
        n = e + (self.full - e) * _plan(s, *self.water) ** 3
        k = self.zk(s)
        t = 1 - np.cos(a)[:, None] ** (2 / n[None])             # rows gather where the bilge turns
        Zb = k * (1 - t)
        zt = np.zeros(len(s))
        for _ in range(6):
            zt = self.zs(self.xs(zt) + s * (self.xb(zt) - self.xs(zt)))
        Zt = np.linspace(0, 1, nt + 1)[1:, None] * zt
        Z = np.concatenate([Zb, Zt])
        X = self.xs(Z) + s * (self.xb(Z) - self.xs(Z))
        Y = self.half(np.broadcast_to(s, Z.shape), Z)
        Y[0] = np.minimum(Y[0], self.stem * .5)
        P = np.stack([X, Y, Z], -1)
        g = np.append(0, np.cumsum(np.linalg.norm(np.diff(P[:nb + 1], axis=0), axis=2).max(1)))
        v = np.concatenate([np.repeat((g - g[-1])[:, None], len(s), 1), Zt])
        uv = np.stack([X, v], -1)
        p = grid(P[:, ::-1], uv=uv[:, ::-1], mat=mat)
        out = [p, p.mirror("y")]
        for c in ([len(s) - 1, 0]):                             # stem bar, and the stern post or transom
            E = P[:, c]
            w = np.linspace(-1, 1, 9 if c == 0 and self.transom else 3)
            Q = np.stack([np.repeat(E[:, :1], len(w), 1), E[:, 1:2] * w, np.repeat(E[:, 2:], len(w), 1)], -1)
            if not (c == 0 and self.transom):
                Q[:, 1, 0] += .04 if c else -.04
            out.append(grid(Q, mat=mat, flip=c == 0, uv=np.stack([Q[..., 1], Q[..., 2]], -1)))
        w = np.linspace(-1, 1, 3)                               # bottom of the keel
        E = P[0]
        Q = np.stack([np.repeat(E[:, :1], 3, 1), E[:, 1:2] * w, np.repeat(E[:, 2:], 3, 1)], -1)
        out.append(grid(Q, mat=mat, flip=False))
        return join(out)

    def deck(self, mat="@deck", drop=.0, x0=None, x1=None, z=None, inset=.0, margin=.4, camber=.018, edge="@upper", thick=0.06, n=64):
        """deck from side to side. drop: metres below the top of the side (inside bulwarks); margin: width of the waterway along the edge"""
        lo, hi = -self.L / 2 if x0 is None else x0, self.L / 2 if x1 is None else x1
        zf = (lambda x: self.zs(x) - drop) if z is None else z if callable(z) else (lambda x: np.full(np.shape(x), float(z)))
        a, b = max(lo, float(self.xs(zf(lo)))), min(hi, float(self.xb(zf(hi))))
        x = a + (b - a) * (.5 - .5 * np.cos(np.linspace(0, np.pi, n)))
        zz = zf(x)
        yy = np.maximum(self.y(x, zz) - inset, .02)
        out = []
        c = lambda y: camber * yy[:, None] * (1 - (y / np.maximum(yy[:, None], 1e-6)) ** 2) * 1.0
        m = np.minimum(margin, yy * .6)[:, None]
        t = np.linspace(-1, 1, 9)
        Yi = (yy[:, None] - m) * t
        G = lambda Y: np.stack([np.repeat(x[:, None], Y.shape[1], 1), Y, zz[:, None] + c(Y)], -1)
        out.append(grid(G(Yi), mat=mat, flip=True))
        if margin:
            for s in (1, -1):
                Y = np.concatenate([(yy[:, None] - m), yy[:, None]], 1) * s
                out.append(grid(G(Y), mat=edge, flip=s > 0))
        return join(out)

    def patch(self, x0, x1, z0, z1, out=.02, nx=None, nz=2, mat="@upper", side=0, closed=True, bevel=None):
        """raised plate lying on the side: armour belt, rubbing strake, door, painted band. z0, z1 numbers or fn(x)"""
        nx = nx or max(2, int((x1 - x0) / 2) + 1)
        x = np.linspace(x0, x1, nx)
        f = lambda z: z(x) if callable(z) else np.full(nx, float(z))
        a, b = f(z0), f(z1)
        bv = min(out, .08) if bevel is None else bevel
        rows = [(0, -.03)] if closed else []
        rows += [(t, out) for t in np.linspace(0, 1, nz)]
        rows += [(1, -.03)] if closed else []
        P, sh = [], np.where(np.isin(np.arange(nx), (0, nx - 1)), 0., 1.) if closed else np.ones(nx)
        for j, (t, o) in enumerate(rows):
            z = a + (b - a) * t
            if closed and j == 0:
                z = z - bv
            if closed and j == len(rows) - 1:
                z = z + bv
            p, _ = self.at(x, z, 1, 0)
            q, _ = self.at(x, z, 1, 1)
            P.append(p + (q - p) * np.where(sh > 0, o, -.03)[:, None])
        g = hard(np.array(P)[:, ::-1], mat=mat, crease=20)
        g.uv = np.stack([g.v[g.lv, 0], g.v[g.lv, 2]], 1)
        return g.both() if side == 0 else g if side > 0 else g.mirror("y")

    def bulwark(self, x0, x1, h=1.05, slots=1.1, mat="@hull", t=.07, inside="@upper", stays=2.2, ends=.6, sides=(1, -1), n=None):
        """solid screen standing on the deck edge from x0 to x1, h metres high (number or fn(x)), with a cap, stays inside and a row of dark freeing slots at its foot (slots: step in metres, 0 = none); ends: length over which it slopes down"""
        x = np.linspace(x0, x1, n or max(6, int(abs(x1 - x0) / 1.2)))
        x = np.unique(np.concatenate([x, [x0 + ends, x1 - ends]])) if ends else x
        H = (h(x) if callable(h) else np.full(len(x), float(h))) * (np.clip(np.minimum(x - x0, x1 - x) / ends, .12, 1) if ends else 1)
        z = self.zs(x)
        y = self.y(x, z)
        top = z + H
        q = lambda yy, zz: np.stack([x, yy, zz], 1)
        p = [hard(np.array([q(y + .015, z - .08), q(y + .015, top - .04), q(y + .06, top - .04), q(y + .06, top), q(y - t - .04, top), q(y - t - .04, top - .04)])[:, ::-1], mat=mat, crease=25), hard(np.array([q(y - t, top), q(y - t, z - .02)])[:, ::-1], mat=inside)]
        p[0].uv = np.stack([p[0].v[p[0].lv, 0], p[0].v[p[0].lv, 2]], 1)
        if slots:
            c = np.arange(x0 + ends + slots * .6, x1 - ends - slots * .4, slots)
            p.append(many(bx(.02, slots * .62, .11, 0, "@hole"), self.spots(c, self.zs(c) + .12, 1, .02) @ spot(0, 0, -.05)))
        if stays:
            c = np.arange(x0 + ends + .3, x1 - ends, stays)
            zc, yc = self.zs(c), self.y(c, self.zs(c)) - t
            hc = np.interp(c, x, H)
            p.append(bars(np.c_[c, yc - .42, zc], np.c_[c, yc, zc + hc * .85], .035, 4, inside))
        p = join(p)
        return join([p if s > 0 else p.mirror("y") for s in sides])

    def raised(self, x0, h, setback=(), slant=0.0, end=0.0, mat="@hull", deck="@deck", bulkhead="@upper", z=None, n=46, margin=.4, camber=.018, x1=None):
        """raised forecastle (or poop when x1 is given: from the stern to x1) on top of the main side, h metres high (number or fn(x)).
        setback [(x, metres inboard), ...]: the side leaves the hull line and moves inwards; slant: how far the fold leans forward at the top; end: lean of the end wall.
        Returns (part, z function of its deck, y function of its edge)"""
        hf = h if callable(h) else (lambda x: np.full(np.shape(x), float(h)))
        base = z or self.zs
        sb = np.array(sorted(setback)) if len(setback) else np.array([[0, 0.0], [1, 0.0]])
        fold = [p[0] for p in sb if p[1] == 0]
        xf = fold[0] if len(fold) and len(setback) else None
        poop = x1 is not None
        a = x0 if not poop else -self.L / 2
        b = self.L / 2 if not poop else x1
        u = np.linspace(0, 1, n)
        u = np.sin(u * np.pi / 2) if not poop else 1 - np.cos(u * np.pi / 2)
        xs = a + (b - a) * u
        if xf is not None:
            xs[np.abs(xs - xf).argmin()] = xf
            for p in sb:
                xs[np.abs(xs - p[0]).argmin()] = p[0]
        T = np.array([0, .33, .66, 1.0])
        P = np.zeros((len(T), n, 3))
        for j, t in enumerate(T):
            zz = base(xs) + hf(xs) * t
            e = self.xb(zz) if not poop else self.xs(zz)        # the end line follows the stem or stern
            x = xs.copy()
            if not poop:
                x = np.where(xs > (xf or a), (xf or a) + (xs - (xf or a)) / (b - (xf or a)) * (e[-1] - (xf or a)), xs)
            else:
                x = b + (xs - b) / (a - b) * (e[0] - b)
            k = np.interp(xs, [a, xf, b], [end, slant, 0]) if xf is not None else np.interp(xs, [a, b], [end, 0] if not poop else [0, end])
            x = x + k * t
            back = np.interp(xs, sb[:, 0], sb[:, 1]) if len(setback) else 0
            P[j] = np.stack([x, np.maximum(self.y(x, zz) - back, .03), zz], -1)
        p = hard(P[:, ::-1], mat=mat, crease=14)
        p.uv = np.stack([p.v[p.lv, 0], p.v[p.lv, 2]], 1)
        out = [p.both()]
        c = n - 1 if poop else 0
        E = P[:, c]
        w = np.linspace(-1, 1, 7)
        out.append(grid(np.stack([np.repeat(E[:, :1], 7, 1), E[:, 1:2] * w, np.repeat(E[:, 2:], 7, 1)], -1), mat=bulkhead, flip=not poop))
        out.append(grid(np.stack([np.repeat(P[:, -1 - c][:, :1], 3, 1), P[:, -1 - c][:, 1:2] * w[::3], np.repeat(P[:, -1 - c][:, 2:], 3, 1)], -1), mat=mat, flip=poop))
        x, y, zt = P[-1].T
        cam = lambda Y: camber * y[:, None] * (1 - (Y / y[:, None]) ** 2)
        m = np.minimum(margin, y * .6)[:, None]
        for Y, q, fl in (((y[:, None] - m) * np.linspace(-1, 1, 9), deck, True), (np.concatenate([y[:, None] - m, y[:, None]], 1), "@upper", True), (-np.concatenate([y[:, None] - m, y[:, None]], 1), "@upper", False)):
            out.append(grid(np.stack([np.repeat(x[:, None], Y.shape[1], 1), Y, zt[:, None] + cam(Y)], -1), mat=q, flip=fl))
        o = np.argsort(x)
        return join(out), (lambda q: np.interp(q, x[o], zt[o])), (lambda q: np.interp(q, x[o], y[o]))

    def stain(self, x, z, side=0, length=1.6, width=.12, amount=.6, kind="rust"):
        """rust, soot or salt running down from points; painted when the Ship is finished"""
        for a, b in zip(*np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(z))):
            for s in ((1, -1) if side == 0 else (side,)):
                self.marks.append((float(a), float(b), s, length, width, min(1.0, amount * 1.5), dict(rust=0, dirt=1, salt=2)[kind]))


# ================================================================ the ship
RIGS = dict(                                                    # live: bones whose place in the idle animation differs from the rest pose; slots: turning mounts that fire, first the foremost
    IroncladA=dict(body="Body", length=31.2, cx=0, wz=0, idle="Ironclad_IdleA", run="Ironclad_RunA", attack="Ironclad_AttackL", death="Ironclad_Death", live=("Root", "Hatch"), elev=0, fore=(), aft=(), fixed=(), props=(), rudders=("RudderLeft", "RudderRight"), radars=()),
    Battleship=dict(body="locator_Body", length=72, cx=3.35, wz=0, idle="Battleship_Idle_A", run="Battleship_Run", attack="Battleship_Attack_Left", death="Battleship_Death_A", live=("locator_Bgun", "locator_Back", "locator_Side", "bone_AA"), elev=1.5,
                    fore=[("locator_Bgun_Turret_F" + a, ["locator_Bgun_Turret_F%s_Barrel_%s" % (a, s) for s in "LMR"]) for a in "FM"], aft=[("locator_Bgun_Turret_BB", ["locator_Bgun_Turret_BB_Barrel_" + s for s in "RML"])],
                    fixed=[("locator_Bgun_Turret_BM", ["locator_Back_Gun_BM_Barrel_L", None, "locator_Back_Gun_BM_Barrel_R"])] + [("locator_Side_Gun_" + a, ["locator_Side_Gun_%s_Barrel_L" % a, None, "locator_Side_Gun_%s_Barrel_R" % a]) for a in ("LFM", "RFM", "LBM", "RBM", "LFF", "RFF", "LBB", "RBB")],
                    props=(), rudders=(), radars=("locator_Radar_BB", "locator_Radar_FF")),
    DestroyerA=dict(body="Base", length=108.3, cx=-5.85, wz=.85, idle="Destroyer_IdleA", run="Destroyer_RunA", attack="Destroyer_Attack_L", death="Destroyer_Death", live=("Gun",), elev=10,
                    fore=[("GunBTurret", ["GunBCannonL", None, "GunBCannonR"]), ("GunATurret", ["GunACannonL", None, "GunACannonR"])], aft=[("GunCTurret", ["GunCCannonR", None, "GunCCannonL"])], fixed=(), props=("PropellerL", "PropellerR"), rudders=(), radars=("DishA", "DishB")))
TH = [.03]                                                      # thinnest radius (metres) that still shows at the size of the picture; set by Ship()


def thin(r):
    return max(r, TH[0])


def _first_pose(sk, anim):
    """what the first frame of an animation does to every bone: {name: 4x4 in the bone's own axes}"""
    import civrig, gr2
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    ts, out = a["TimeStep"], {}
    for t in a["TrackGroups"][0]["TransformTracks"]:
        if t["Name"] in sk["names"]:
            x, y, z, w = gr2.sample(civrig.fix(t["OrientationCurve"], ts), np.zeros(1), 4, (0, 0, 0, 1), quat=True)[0]
            m = np.eye(4)
            m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            m[:3, 3] = gr2.sample(civrig.fix(t["PositionCurve"], ts), np.zeros(1), 3, (0, 0, 0))[0]
            out[t["Name"]] = np.linalg.inv(sk["local"][sk["names"].index(t["Name"])]) @ m
    return out


class Gun:
    """a mount that turns round z = 0 and faces +X. fixed: stays on the ship (barbette, stand); house: turns; barrels: [(part with its trunnion at the origin, muzzle along +X), ...]; pivots: their trunnions in the house"""

    def __init__(self, house, barrels=(), pivots=(), fixed=None):
        self.house, self.barrels, self.pivots, self.fixed = house, list(barrels), [np.asarray(p, float) for p in pivots], fixed

    def part(self, elev=0, yaw=0):
        """everything in one piece (for guns that do not move)"""
        p = [self.house] + [b.rot("y", -elev).move(q) for b, q in zip(self.barrels, self.pivots)]
        return join([join(p).rot("z", yaw)] + ([self.fixed] if self.fixed is not None else []))

    def scale(self, s):
        return Gun(self.house.scale(s), [b.scale(s) for b in self.barrels], [p * s for p in self.pivots], self.fixed.scale(s) if self.fixed is not None else None)


class Ship:
    """s = Ship("Dreadnought", 160.6, "Battleship", scheme="rn1906", paint=dict(hull="#6f7678")); s.add(part); s.mount(gun, x, ...); return s.finish()
    length: metres that become the length of the game's model; size: another model length in units (turret ironclads: rig "Battleship", size=31.2). boot: (lower, upper) edge of the dark band at the water. camo: list of (colour, [(x, z), ...], side 1 port -1 starboard 0 both), see camouflage().
    mid: x that goes to the middle of the game's model; sink: metres the ship lies deeper in the sea.
    plates: (length, height) of the hull plating; rivets 0-1; rust, streak, hungry 0-1; hull_opts, upper_opts: more options for steelpaint()"""

    def __init__(self, name, length, rig="Battleship", scheme="grey", paint=None, hull=None, size=None, boot=(-.3, .5), camo=None, plates=(6.0, 1.5), rivets=0.0, rust=.35, streak=.4, hungry=.6, mid=0.0, sink=0.0, gloss=0.0, hull_opts=None, upper_opts=None, seed=1):
        self.name, self.rig, self.R, self.length = name, rig, RIGS[rig], length
        self.k = (size or self.R["length"]) / length
        self.mid, self.sink = mid, sink
        self.roles = {**BASE, **SCHEMES[scheme], **(paint or {})}
        self.hull, self.boot, self.camo, self.seed = hull, boot, camo, seed
        self.opt = dict(hull=dict(plates=plates, rivets=rivets, rust=rust, streak=streak, hungry=hungry, wet=True, gloss=gloss, seed=seed, **(hull_opts or {})),
                        upper=dict(rust=rust * .6, streak=streak * .9, seed=seed, **(upper_opts or {})), funnel=dict(plates=(2.6, 1.9), rust=rust * .7, streak=streak, seed=seed), gun=dict(streak=streak * .5, rust=.1, rough=.5, seed=seed))
        self.items, self.guns, self.want, self.points = [], [], {}, {}
        self.marks = []
        self.show = dict(ground="sea", anim=self.R["idle"], view="hero", z=self.R["wz"] - .02)
        TH[0] = length / 5200

    # ---- collecting parts
    def add(self, part, bone=None, label=None, at=None):
        """a part in ship metres; at: (x, y, z) to move it there. bone: a game bone, default the hull"""
        if isinstance(part, (list, tuple)):
            part = join(part)
        if isinstance(part, Gun):
            part = part.part()
        self.items.append((part.move(at) if at is not None else part, bone or self.R["body"], label or ("ship" if bone in (None, self.R["body"]) else "moving")))
        return self

    def mount(self, gun, x, y=0.0, z=None, yaw=0.0, slot=None, elev=None):
        """puts a Gun on the ship. yaw 0 forward, 180 aft. Mounts on the centre line get the game's firing bones (the foremost two and the last one facing aft); slot=False: never, slot='bone name': this one"""
        z = float(self.hull.zs(x)) if z is None else z
        self.guns.append(dict(g=gun, o=np.array([x, y, z], float), yaw=yaw, slot=slot, elev=self.R["elev"] if elev is None else elev))
        return self

    def pivot(self, bone, x, y, z):
        """places a bone (metres)"""
        self.want[bone] = (x, y, z)
        return self

    def turning(self, part, bone, x, y, z, label="moving"):
        """a part modelled round the origin that turns with a bone: propeller, rudder, radar"""
        return self.pivot(bone, x, y, z).add(part.move(x, y, z), bone, label)

    def propeller(self, part, x, y, z):
        """port propeller part (turns round X); the starboard one is mirrored. y = 0: one on the centre line"""
        b = self.R["props"]
        for s, bone in ((1, b[0] if b else None), (-1, b[1] if b else None)) if y else ((1, b[0] if b else None),):
            q = part if s > 0 else part.mirror("y")
            self.turning(q, bone, x, s * y, z) if bone else self.add(q, at=(x, s * y, z))
        if b and not y:
            self.pivot(b[1], x, 0, z)
        return self

    def rudder(self, part, x, y, z):
        b = self.R["rudders"]
        for s in ((1, -1) if y else (1,)):
            q = part if s > 0 else part.mirror("y")
            self.turning(q, b[s < 0], x, s * y, z) if b else self.add(q, at=(x, s * y, z))
        return self

    def radar(self, part, x, y, z, i=0):
        """turning radar number i (0 turns fully on the battleship, sweeps on the destroyer)"""
        b = self.R["radars"]
        return self.turning(part, b[i], x, y, z) if i < len(b) else self.add(part, at=(x, y, z))

    def ensign(self, picture, x, y=0.0, z=0.0, w=3.6, h=1.8, wave=.12, sag=.12, yaw=0.0):
        """flag streaming aft from its hoist at x, y, z (upper corner); waves with the bones on the ironclad"""
        f = flag(picture, w, h, wave, sag)
        if self.rig == "IroncladA":
            u = np.clip(-f.v[:, 0] / w, 0, 1)
            B = ["FlagBase", "FlagA", "FlagB"]
            for i, b in enumerate(B):
                self.pivot(b, x - w * i / 3, y, z - h / 2)
            t = u * 3 - .5
            W = np.stack([np.clip(1 - t, 0, 1), np.clip(1 - np.abs(t - 1), 0, 1), np.clip(t - 1, 0, 1)], 1)
            p = f.move(x, y, z)
            p.w = {b: W[:, i] / W.sum(1) for i, b in enumerate(B)}
            self.items.append((p, "FlagBase", "flag"))
        else:
            self.add(f.rot("z", yaw).move(x, y, z), label="flag")
        return self

    def smoke(self, *places):
        """tells the game where the funnels end: one or two points (x, y, z)"""
        a, b = places[0], places[-1]
        if self.rig == "IroncladA":
            return self.pivot("FX_ExhaustR", *a).pivot("FX_ExhaustL", *b)
        self.points["FX_SmokeStack_01"] = (self.R["body"], a)
        if self.rig == "DestroyerA":
            self.points["FX_SmokeStack_02"] = (self.R["body"], b)
        return self

    def _flash(self, bone, at):
        """puts the muzzle flash of a barrel bone at a place"""
        n = "FX_" + (bone.split("_", 2)[2] if bone.startswith("locator") else bone)
        if self.rig == "DestroyerA":
            q = dict(GunBCannonR="FX_Cannon_01", GunACannonR="FX_Cannon_02", GunCCannonR="FX_Cannon_03").get(bone)
            if q:
                self.points[q] = (bone, tuple(at))
        else:
            self.pivot(n, *at)

    def battery(self, guns, lid=None, port=None, hatch=None):
        """broadside of the ironclad rig. guns: [(x, y, z, yaw, part)] for the PORT side: middle of the gun port, direction (90 = straight out), gun modelled along +X with the port at the origin.
        That is where they fire; at rest the game pulls them in (2.96 units = 0.095 of the ship's length) behind the closed lids. lid: part closed over the port (hinge along local Y at (0, 0, hatch)), port: frame and dark hole; starboard is mirrored"""
        g = sorted(guns, key=lambda a: -a[0])
        n = [list(q) for q in np.array_split(np.arange(len(g)), min(3, len(g)))]
        for s, side in ((1, "Left"), (-1, "Right")):
            for i, q in enumerate(n):
                m = np.mean([g[j][:3] for j in q], 0) * (1, s, 1)
                a, c = "Hatch%s%s" % (side, "ABC"[i]), "Cannon%s%s" % (side, "ABC"[i])
                self.pivot(c, *m)
                self.pivot(a, m[0], m[1], m[2] + (hatch or 0))
                self._flash(c, m + (0, s * (float(g[q[0]][4].v[:, 0].max()) + .3), 0))
                for j in q:
                    x, y, z, yaw, part = g[j]
                    M = spot(x, y, z, yaw)
                    for p, b in ((part, c), (lid, a), (port, None)):
                        if p is not None:
                            r = p.xf(M)
                            self.add(r if s > 0 else r.mirror("y"), b)
        return self

    # ---- putting it together
    def _slots(self):
        """which mount sits on which game bone"""
        R, G = self.R, self.guns
        free = lambda L: [b for b in L if b[0] not in [g["slot"] for g in G if g["slot"]]]
        mid = [g for g in G if g["slot"] is None and abs(g["o"][1]) < .02 * self.length]
        f = sorted([g for g in mid if abs(g["yaw"]) < 60], key=lambda g: -g["o"][0])
        a = sorted([g for g in mid if abs(g["yaw"]) > 120], key=lambda g: g["o"][0])
        used = {}
        for L, S in ((f, free(R["fore"])), (a, free(R["aft"]))):
            for g, b in zip(L, S):
                g["slot"] = b[0]
        rest = [g for g in G if g["slot"] is None]
        for g, b in zip(rest, free(R["fixed"])):
            g["slot"] = b[0]
        table = {b[0]: b[1] for b in list(R["fore"]) + list(R["aft"]) + list(R["fixed"])}
        for g in G:
            if g["slot"] in table:
                used[g["slot"]] = g
        for L in (R["fore"], R["aft"]):                         # firing bones without a gun wait at a real one, so that the flash comes from there
            for b in L:
                if b[0] not in used and used:
                    g = next((used[c[0]] for c in list(L) + list(R["fore"]) + list(R["aft"]) if c[0] in used), None)
                    if g:
                        self._place(g, b[0], b[1], True)
        for s, g in used.items():
            self._place(g, s, table[s])
        for g in G:
            if g["slot"] not in table:
                self.add(g["g"].part(g["elev"], g["yaw"]).move(g["o"]))

    def _place(self, g, bone, barrels, only=False):
        gun, o, n = g["g"], g["o"], len(g["g"].barrels)
        r = rot("z", g["yaw"])
        self.pivot(bone, *o)
        if not only:
            if gun.fixed is not None:
                self.add(gun.fixed.move(o))
            self.add(gun.house.xf(r).move(o), bone, "turret")
        order = sorted(range(n), key=lambda i: -gun.pivots[i][1])       # from the gun's own left to right
        have = [b for b in barrels if b]
        pick = {}
        for j, i in enumerate(order):
            b = have[min(int(j * len(have) / n), len(have) - 1)] if n > 1 else have[len(have) // 2]
            if n == 2 and len(have) == 3:
                b = have[j * 2]
            pick.setdefault(b, []).append(i)
        for b in have:
            I = pick.get(b) or ([order[0]] if n else [])
            if I:
                e = rot("y", -g["elev"]) @ np.array([max(gun.barrels[i].v[:, 0].max() for i in I), 0, 0])
                self.pivot(b, *(o + r @ np.mean([gun.pivots[i] for i in I], 0)))
                self._flash(b, o + r @ (np.mean([gun.pivots[i] for i in (range(n) if self.rig == "DestroyerA" else I)], 0) + e))
        if not only:
            for b, I in pick.items():
                for i in I:
                    self.add(gun.barrels[i].rot("y", -g["elev"]).xf(r).move(o + r @ gun.pivots[i]), b, "turret")

    def finish(self):
        self._slots()
        R, k = self.R, self.k
        sk = figure.rig(self.rig)["skeletons"][0]
        pose = {b: m for b, m in _first_pose(sk, R["idle"]).items() if b.startswith(tuple(R["live"]))}
        off = np.array([R["cx"] - self.mid * k, 0, R["wz"] - self.sink * k])
        W, Q, place, M = [], [], {}, {}
        for i, b in enumerate(sk["names"]):
            p = sk["parent"][i]
            wp, qp = (W[p], Q[p]) if p >= 0 else (np.eye(4), np.eye(4))
            L, B = sk["local"][i].copy(), pose.get(b, np.eye(4))
            if b in self.want:
                t = np.append(np.asarray(self.want[b], float) * k + off, 1)
                L[:3, 3] = (np.linalg.inv(qp) @ t)[:3] - L[:3, :3] @ B[:3, 3]
            W.append(wp @ L)
            Q.append(qp @ L @ B)
            M[b] = W[i] @ np.linalg.inv(Q[i])
            if b in self.want:
                place[b] = W[i][:3, 3]
        f = figure.Figure(self.name, self.rig, place=place)
        f.show = self.show
        names = self._paint()
        groups = {}
        for p, b, l in self.items:
            groups.setdefault((l, b if not p.w else id(p)), []).append((p, b))
        for (l, _), L in groups.items():
            p, b = join([q for q, _ in L]) if len(L) > 1 else L[0][0].copy(), L[0][1]
            p.at["rest"] = p.v * U
            p.v = p.v * k + off
            p.v = p.v @ M[b][:3, :3].T + M[b][:3, 3]
            pic = np.array([m.startswith(("picture", "@pic")) for m in p.mats] or [False])
            p.uv = np.where(np.repeat(pic[p.mi], np.diff(p.fs))[:, None], p.uv, p.uv * U)
            p.mats = [names.get(m, m) if m[0] == "@" else self._kit(m) for m in p.mats]
            f.add(p, l, None if p.w else b)
        for n, (b, q) in self.points.items():
            if n in f.points:
                i, m = sk["names"].index(b), f.points[n][1].copy()
                m[:3, 3] = (np.linalg.inv(f.sk["world"][i]) @ M[b] @ np.append(np.asarray(q, float) * k + off, 1))[:3]
                f.points[n] = (i, m)
        self.figure = f
        return f

    def _kit(self, text):
        """a kit material with its bumps made for the small scale of the ship"""
        if text.startswith("picture"):
            return text
        n = "%s | %s" % (self.name, text)
        s = self.k / U

        def fn(nm):
            m = mat.make(text).copy()
            m.name = nm
            for x in m.node_tree.nodes:
                if x.type == "BUMP":
                    x.inputs["Distance"].default_value *= s
            return m
        return mat.define(n, fn)

    def _paint(self):
        """makes the material of every role that is used"""
        used = {m for p, _, _ in self.items for m in p.mats if m[0] == "@"}
        roles, k, L = self.roles, self.k, self.length
        camo = stains = None
        if self.camo:
            base = roles["hull"] if isinstance(roles["hull"], str) and roles["hull"][0] == "#" else "#8a9094"
            c = Canvas(-L / 2 - 4, L / 2 + 4, -2, L * .33, 9, scr(base))
            for q in self.camo:
                c.poly(q[1], scr(q[0]), q[2] if len(q) > 2 else 0)
            camo = c.image(self.name + " camo", True)
        marks = (self.hull.marks if self.hull else []) + self.marks
        if marks:
            top = max([m[1] for m in marks]) + 1.5
            c = Canvas(-L / 2 - 4, L / 2 + 4, -2, top, 14)
            for x, z, s, l, w, a, ch in marks:
                c.run(x, z, s, l, w, a, ch)
            stains = c.image(self.name + " stains")
        out = {}

        def style(r, seen=()):
            v = roles[r]
            if isinstance(v, str) and v[0] == "@":
                return style(v[1:], seen)
            if isinstance(v, str) and v in roles and v != r and v not in seen:
                return style(v, seen + (r,))
            return r, v
        for m in sorted(used):
            r = m[1:]
            if r not in roles:
                raise ValueError("unknown paint role '%s'; roles: %s" % (m, " ".join(roles)))
            q, v = style(r)
            o = dict(self.opt.get(r, self.opt.get(q, dict(streak=.25, rust=.15, seed=self.seed))))
            if isinstance(v, dict):
                o.update(v)
                v = o.pop("c")
            if r == "hull":
                o.update(zones=[(self.boot[1], roles["boot"]), (self.boot[0], roles["bottom"])], stains=stains)
            if camo and r in ("hull", "upper", "gun", "funnel", "mast", "boat"):
                o.update(camo=camo)
            fn = _paint(v, **o) if isinstance(v, str) and v[0] == "#" else _paint(v)
            out[m] = self._kit(fn) if isinstance(fn, str) else mat.define("%s %s" % (self.name, r), lambda nm, fn=fn: fn(nm, k))
        return out


# ================================================================ guns
BARRELS = dict(                                                 # (share of the length, radius in calibres). The last four are whole guns seen from breech to muzzle
    wire=[(0, 1.6), (.2, 1.52), (.205, 1.34), (.47, 1.2), (.475, 1.08), (.90, .80), (.94, .80), (.972, .93), (1, .90)], krupp=[(0, 1.5), (.24, 1.45), (.245, 1.26), (.5, 1.14), (.505, 1.0), (.955, .75), (.96, .85), (1, .85)],
    modern=[(0, 1.4), (.12, 1.36), (.5, 1.05), (.95, .78), (.955, .86), (.985, .86), (1, .80)], slim=[(0, 1.35), (.22, 1.3), (.225, 1.02), (.955, .74), (.96, .86), (1, .84)],
    smooth=[(0, 0), (.0, .9), (.012, 1.42), (.035, 1.46), (.045, 1.36), (.30, 1.24), (.31, 1.28), (.325, 1.2), (.52, 1.02), (.53, 1.06), (.54, 1.0), (.90, .74), (.905, .8), (.92, .76), (.965, .97), (.99, .97), (1, .9)],
    dahlgren=[(0, 0), (.005, .5), (.03, .95), (.08, 1.25), (.16, 1.42), (.36, 1.44), (.46, 1.3), (.58, 1.02), (.75, .86), (.985, .78), (1, .75)],
    rml=[(0, 0), (0, 1.2), (.01, 1.52), (.30, 1.52), (.305, 1.32), (.48, 1.26), (.485, 1.02), (.95, .74), (.955, .8), (1, .8)], bl=[(0, 0), (0, 1.1), (.01, 1.3), (.33, 1.3), (.335, 1.12), (.55, 1.0), (.555, .9), (.96, .7), (.965, .78), (1, .78)])
FULL = dict(smooth=.44, dahlgren=.42, rml=.42, bl=.42)          # where the trunnions of the whole guns sit


def barrel(cal, L, kind="wire", seg=16, mat="@gun", bag=None):
    """gun barrel along +X, calibre in metres. wire krupp modern slim: from the trunnion at x = 0 to the muzzle at x = L. smooth dahlgren rml bl: whole gun of length L with its trunnions at x = 0.
    bag: x of the gun port, puts a canvas blast bag there"""
    t0 = FULL.get(kind, 0)
    q = [(max(r * cal, 0), (t - t0) * L) for t, r in BARRELS[kind]]
    e = q[-1][1]
    p = [spin(q + [(.5 * cal, e)], seg, mat, "x", 24), spin([(.5 * cal, e), (.48 * cal, e - 1.6 * cal), (0, e - 1.6 * cal)], seg, "@hole", "x")]
    if t0:
        p += [cyl(.45 * cal, 3.9 * cal, 10, mat, "y").move(0, -1.95 * cal, 0), ball(.38 * cal, mat, 10).move(-t0 * L - .3 * cal, 0, 0)]
    if bag is not None:
        t = np.linspace(0, 1, 17)
        r = (2.05 - .75 * t ** .7) * cal * (1 + .05 * np.sin(t * np.pi * 9))
        p.append(spin(np.stack([r, bag - .25 * cal + t * 1.9 * cal], 1), seg, "@canvas", "x", 80))
    return join(p)


def slot(w, lo, hi, mat="@gun", rim=.09, n=4, r=.32):
    """gun port in a wall (facing +X at x = 0): dark rounded opening from z = lo to hi with a raised rim; r: radius of the corners / w (.5 = oval)"""
    o = rrect(w, hi - lo, w * r, n) + (0, (lo + hi) / 2)
    R = [np.c_[np.full(len(o), x), q] for x, q in ((-.02, inset(o, -rim)), (.055, inset(o, -rim)), (.075, inset(o, -rim * .6)), (.075, o), (.01, inset(o, .01)))]
    return hard(np.array(R), True, mat, 40) + face(np.c_[inset(o, .01), np.zeros(len(o))], "@hole").xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)).move(.012)


TURRETS = dict(                                                 # port half of the plan (x from the turning axis, y), made for real ships; use scale= for other sizes
    rn12=[(3.2, 0), (3.2, 1.8), (1.8, 3.25), (-1.9, 3.25), (-5.3, 2.4), (-5.3, 0)], rn15=[(4.6, 0), (4.6, 2.5), (2.4, 4.3), (-3.6, 4.3), (-6.9, 3.1), (-6.9, 0)], krupp=[(4.1, 0), (4.1, 2.2), (1.7, 3.9), (-2.3, 3.9), (-5.2, 2.5), (-5.2, 0)],
    us=[(5.6, 0), (5.6, 3.0), (4.6, 4.3), (-5.2, 4.3), (-7.6, 3.1), (-7.6, 0)], us16=[(6.4, 0), (6.4, 4.2), (4.6, 5.9), (-6.6, 5.9), (-9.6, 4.6), (-9.6, 0)], quad=[(6.6, 0), (6.6, 4.7), (3.6, 7.2), (-6.0, 7.2), (-9.4, 5.2), (-9.4, 0)],
    yamato=[(7.4, 0), (7.4, 4.8), (3.0, 7.3), (-6.5, 7.3), (-9.6, 4.9), (-9.6, 0)], ijn=[(5.4, 0), (5.4, 2.8), (3.4, 4.6), (-4.8, 4.6), (-7.3, 3.2), (-7.3, 0)], usn5=[(2.05, 0), (2.05, .72), (1.45, 1.62), (-1.7, 1.62), (-2.35, 1.05), (-2.35, 0)],
    twin5=[(2.7, 0), (2.7, 1.1), (1.8, 2.25), (-2.2, 2.25), (-2.9, 1.5), (-2.9, 0)], box=[(1.6, 0), (1.6, 1.1), (1.1, 1.5), (-1.7, 1.5), (-1.7, 0)])


def turret(plan="rn12", h=2.3, n=2, gap=2.2, cal=.305, out=9.6, kind="wire", front=None, taper=(.35, .12, .1), crown=(.7, .22), axis=None, pivot=None, ports=None, bags=False, base=None, barbette=0.0, scale=1.0,
           hoods=(), rf=None, rivet=True, rungs=True, door=True, extra=None, mat="@gun", roof="@roof", b=.09, seg=16, rim=None, corner=.32, hinge=0.0):
    """gunhouse with 1-4 barrels -> Gun. plan: name in TURRETS, a radius (round turret), or the port half [(x, y), ...]. h, front: wall height at the back and at the front.
    taper: how far the walls lean in at the top (front, sides, back); crown: (inset, rise) of the flat middle of the roof. gap: distance between barrels (n = 4: list of y). out: barrel length outside the front.
    axis: height of the guns; pivot: x of the breech; hinge: metres in front of it where the barrel turns (old guns in small ports: close to the port); ports: (width, below, above) of the gun ports or None, rim and corner: their raised edge and the radius of their corners / width; bags: canvas blast bags. base: radius of the barbette, barbette: its height above z = 0 (the turret is lifted by it).
    hoods: [(x, y), ...] sighting hoods on the roof; rf: (x, half width) range finder across the roof or None; extra: Part or list for the house (on the roof: z from the deck)"""
    if np.isscalar(plan) and not isinstance(plan, str):
        o, r0 = oval(plan, n=40), plan
        round_ = True
    else:
        o, round_ = sym(np.asarray(TURRETS[plan] if isinstance(plan, str) else plan, float) * scale), False
        r0 = base or np.abs(o[:, 1]).max() * 1.08
    h, front = h * 1.0, h if front is None else front
    cut = (lambda q: q) if round_ else (lambda q: chamfer(q, b))
    x0, x1 = o[:, 0].min(), o[:, 0].max()
    zt = lambda q: h + (front - h) * np.clip((q[:, 0] - x0) / (x1 - x0), 0, 1) ** 1.6
    lean = lambda m: np.where(m[:, 0] > .5, taper[0], np.where(m[:, 0] < -.6, taper[2], taper[1]))
    T = inset(o, lean) if np.ptp(taper) or taper[0] else o
    B = barbette
    ring3 = lambda q, z: np.c_[q, z]
    top = cut(T)
    s = [hard(np.array([ring3(cut(o), np.full(len(top), .22)), ring3(top, zt(top) - b * .7), ring3(cut(inset(T, b * .7)), zt(top))]), True, mat)]
    q = cut(inset(T, b * .7))
    R = [ring3(q, zt(top))]
    if crown[0]:
        c = cut(inset(T, crown[0]))
        R += [ring3(c, zt(top) + crown[1])]
    s += [hard(np.array(R), True, roof)] if len(R) > 1 else []
    s += [face(R[-1], roof), face(ring3(cut(o), np.full(len(top), .22)), "@dark", False), spin([(r0 * .93, -.02), (r0 * .93, .24)], 32, "@dark")]
    ax = axis if axis is not None else front * .52
    ys = list(gap) if hasattr(gap, "__len__") else [(i - (n - 1) / 2) * gap for i in range(n)][::-1]
    xf = np.array([np.sqrt(max(plan ** 2 - y * y, 0)) if round_ else x1 for y in ys])                         # the wall in front of every gun
    xf = xf - (0 if round_ else taper[0] * ax / front)
    px = pivot if pivot is not None else (x1 - 2.6 * cal * 2 if not round_ else xf.min() - 1.2 * cal)
    if ports is None:
        up = math.tan(math.radians(22)) * (x1 - px)
        ports = (cal * 3.4, cal * 2.0, min(cal * 1.9 + up, front - ax - .12))
    for y, x in zip(ys, xf):
        if ports:
            p = slot(ports[0], -ports[1], ports[2], mat, min(.1, cal * .35) if rim is None else rim, 4, corner).rot("y", 0 if round_ else -math.degrees(math.atan2(taper[0], front)))
            s.append(p.rot("z", math.degrees(math.asin(min(1, y / plan))) if round_ else 0).move(x, y, ax))
    G = [barrel(cal, (out + x - px) / (1 - FULL.get(kind, 0)), kind, seg, mat, bag=x - px if bags else None) for x in xf]
    zr = lambda x: h + (front - h) * np.clip((x - x0) / (x1 - x0), 0, 1) ** 1.6 + (crown[1] if crown[0] else 0)
    for x, y in hoods:
        s.append(bx(.95, .75, .42, .08, mat, (x, y, zr(x) - .05)) + bx(.03, .5, .12, 0, "@hole", (x + .475, y, zr(x) + .14)))
    if rf:
        x, w = rf
        z = zr(x) + .05
        s += [bx(.9, 2 * w, .7, .12, mat, (x, 0, z - .1))] + [bx(1.0, .55, .85, .1, mat, (x, d * w, z - .17)) + cyl(.17, .06, 12, "@lamp", "x").move(x + .49, d * w, z + .28) for d in (1, -1)]
    if rivet:
        L = R[-1][:, :2] if crown[0] else q
        P, _ = walk(inset(L, .14 if not round_ else .2), .42)
        s.append(studs(np.c_[P, zr(P[:, 0]) if crown[0] else np.interp(P[:, 0], [x0, x1], [h, front])], .05, roof))
    if rungs and not round_:
        s += [ladder(h - .35, .42).xf(M) for M in walls(T, .3, 99, .3, "side")[:2]]
    if door and not round_:
        s += [hatchdoor(.7, min(1.25, h * .6)).xf(M) for M in walls(T, .45, 99, .3, "aft")[:1]]
    s += [extra] if isinstance(extra, Part) else list(extra or [])
    fixed = None
    if B > 0:
        fixed = spin([(r0 * 1.04, -.3), (r0 * 1.04, .12), (r0, .16), (r0, B - .06), (r0 - .06, B)], 40, "@upper") + face(np.c_[oval(r0 - .06, n=40), np.full(40, B)], "@dark")
    return Gun(join(s).move(0, 0, B), [g.move(-hinge, 0, 0) for g in G] if hinge else G, [(px + hinge, y, ax + B) for y in ys], fixed)


def ironturret(r=3.25, h=2.74, n=2, gap=1.9, cal=.279, out=.35, kind="dahlgren", L=4.1, plates=22, columns=3, step=.32, top="rails", rail_=0, awning=False, axis=None, extra=(), mat="@gun", roof="@roof", port_=(.86, .62, .68), **kw):
    """round riveted turret of the 1860s and 70s (Ericsson, Coles) -> Gun. r, h: outside radius and height; L: length of the whole gun; plates: number of armour plates round it, columns of bolts on each (0: smooth), step between bolts.
    top: "rails" (Monitor: roof of railway bars with hatches), "plate"; rail_: height of a rail round the roof; awning: canvas on stanchions; port_: (width, below, above) of the gun ports; extra: parts that turn with it, e.g. a pilot house on top"""
    s = list([extra] if isinstance(extra, Part) else extra)
    ax = axis or h * .42
    ys = [(i - (n - 1) / 2) * gap for i in range(n)]
    hole = lambda a, z: np.any([(np.abs(r * np.sin(a) - y) < port_[0] * .62 + .1) & (np.cos(a) > 0) & (z > ax - port_[1] - .12) & (z < ax + port_[2] + .12) for y in ys], 0)
    if plates:
        a0 = np.arange(plates) * 2 * np.pi / plates + np.pi / plates
        f = lambda a, d=0.0: np.c_[np.cos(a) * (r + d), np.sin(a) * (r + d)]
        keep = ~hole(a0, np.full(plates, ax))
        s.append(bars(np.c_[f(a0, -.008), 0 * a0 + .2][keep], np.c_[f(a0, -.008), 0 * a0 + h - .2][keep], .02, 4, "@black"))
        z = np.arange(.34, h - .24, step)
        A, Z = [], []
        for c in range(columns):
            t = a0 + (np.pi / plates * (2 * (c + .5) / columns) if columns > 2 else np.pi / plates * (.25 + 1.5 * c))
            q, w = np.meshgrid(t, z)
            A.append(q.ravel()), Z.append(w.ravel())
        A, Z = np.concatenate(A), np.concatenate(Z)
        k = ~hole(A, Z)
        A, Z = A[k], Z[k]
        s.append(studs(np.c_[f(A), Z], .05, mat, np.c_[np.cos(A), np.sin(A), 0 * A]))
    s.append(spin([(r, h - .20), (r + .05, h - .19), (r + .05, h - .02), (r, h + .01), (r - .16, h + .01), (r - .16, h - .05)], 48, mat))
    s.append(spin([(r, 0), (r + .07, .02), (r + .07, .14), (r, .16)], 48, mat))
    if top == "rails":
        x = np.arange(-r + .3, r - .2, .26)
        w = np.sqrt(np.maximum((r - .18) ** 2 - x ** 2, 0))
        s += [bars(np.c_[x, -w, 0 * x + h + .02], np.c_[x, w, 0 * x + h + .02], .055, 4, mat), face(np.c_[oval(r - .14, n=40), np.full(40, h - .03)], "@black")]
        s += [bx(1.1, .9, .09, .02, mat, (-.2, d * r * .45, h + .06)) + bx(.5, .06, .06, .01, mat, (-.2, d * r * .45, h + .15)) for d in (1, -1)]
    if rail_:
        s.append(rail(lift(oval(r - .15, n=24), h), rail_, 2, 1.5, True, mat=mat))
    if awning:
        a = np.arange(8) * np.pi / 4 + .2
        s += [bars(np.c_[np.cos(a) * (r - .2), np.sin(a) * (r - .2), 0 * a + h], np.c_[np.cos(a) * (r - .1), np.sin(a) * (r - .1), 0 * a + h + 2.1], .035, 5, mat), bars([[0, 0, h]], [[0, 0, h + 2.75]], .06, 6, "@wood")]
        t, u = np.linspace(0, 1, 6), np.linspace(0, 2 * np.pi, 33)[:-1]
        R = lambda q, dz: np.stack([np.stack([np.cos(u) * (r + .25) * e, np.sin(u) * (r + .25) * e, h + 2.75 - .62 * e ** 1.25 - .10 * e ** 2 * (1 - np.cos((u - .2) * 8)) / 2 - (.22 if e > .99 and dz else 0) + 0 * u], 1) for e in q])
        g = R(t, 0)
        g = np.concatenate([g, g[-1:] - (0, 0, .24)])
        s += [grid(g, True, "@canvas", flip=True), grid(g * (1, 1, 1) - (0, 0, .02), True, "@canvas")]
    m = barrel(cal, L, kind)
    X = m.v[:, 0].max()
    return turret(r, h, n, gap, cal, out, kind, taper=(0, 0, 0), crown=(0, 0), axis=ax, pivot=math.sqrt(r * r - (gap * (n - 1) / 2) ** 2) + out - X, hinge=X - out - .3, ports=port_, rivet=False, rungs=False, door=False, extra=s, mat=mat, roof=roof, **{**dict(base=r * .96, rim=.035, corner=.5), **kw})


def pedestal(h=1.0, r=.3, mat="@gun"):
    return spin([(r * 1.7, 0), (r * 1.7, .06), (r * 1.15, .1), (r * .8, h * .55), (r * .95, h * .8), (r * .95, h)], 12, mat)


def opengun(cal=.102, L=4.2, kind="slim", h=1.15, shield="box", w=1.5, elev=0, wheels=True, mat="@gun", crew=False):
    """gun on a pedestal -> Gun: cradle, recoil tube, breech, sights and wheels. shield: None, "box" (front with bent sides), "round" (bent plate), "flat"; w: width of the shield. For 47 mm quick-firers up to 152 mm guns"""
    s = [pedestal(h - .25 * cal, .22 + cal * .9, mat), bx(cal * 5, cal * 4.2, cal * 1.2, cal * .2, mat, (0, 0, h - cal * 2.6))]
    s += [bx(cal * 3.4, cal * .7, cal * 3.6, cal * .2, mat, (0, d * cal * 1.75, h - cal * 2.2)) for d in (1, -1)]
    back = min(L * .26, 1.3)
    p = [barrel(cal, L * .74, kind, 12, mat), spin([(0, -back), (cal * 1.35, -back), (cal * 1.5, -back + cal), (cal * 1.5, 0), (cal * 1.35, .02)], 12, mat, "x"), bx(cal * 2.4, cal * 3.4, cal * 3.4, cal * .25, "@steel", (-back + cal * .6, 0, -cal * 1.7))]
    p += [cyl(cal * .55, L * .3, 8, mat, "x").move(-back * .6, 0, -cal * 1.75)]
    if wheels:
        s += [torus(.17, .02, "@brass", 10, 3).rot("y", 90).rot("z", d * 90).move(-.1, d * (cal * 2.1 + .22), h - .12) for d in (1, -1)] + [bars([[-.1, d * cal * 2, h - .12]], [[-.1, d * (cal * 2.1 + .22), h - .12]], .02, 4, mat) for d in (1, -1)]
        s += [bars([[.0, cal * 2.4, h + cal]], [[.32, cal * 2.4, h + cal]], .035, 6, "@brass", caps=True)]
    if shield:
        t, hs, x = max(.05, cal * .25), h * .95 + .75, .42 + cal * 2
        if shield == "round":
            a = np.radians(np.linspace(-75, 75, 15))
            o = np.stack([np.cos(a) * w * .62 + x - w * .62, np.sin(a) * w * .62], 1)
        else:
            o = np.array([(x, -w / 2), (x, w / 2)] if shield == "flat" else [(x - w * .75, -w * .56), (x - w * .05, -w / 2), (x, -w * .44), (x, w * .44), (x - w * .05, w / 2), (x - w * .75, w * .56)])
        q = sheet(o, .28, hs, t, mat, lean=.10 * hs)
        s += [q, slot(cal * 3.2, -cal * 1.8, cal * 4.5, mat, .04).rot("y", -5).move(x - .04 * h, 0, h), slot(.16, -.09, .09, mat, .03).move(x - .1 * hs * .8 + .03, w * .27, hs * .82)]
        s += [bars([[-.1, d * cal * 2, h]], [[x - .1, d * w * .4, h + .3]], .025, 4, mat) for d in (1, -1)]
    return Gun(join(s), [join(p)], [(0, 0, h)])


def sheet(o, z0, z1, t=.05, mat="@upper", lean=0.0, top=None):
    """standing plate with thickness along an open line of points (counter-clockwise seen from above = outside on the right); z1 number or fn(x, y). lean: metres it leans back (-X) at the top"""
    o = np.asarray(o, float)[:, :2]
    d = np.gradient(o, axis=0) if len(o) > 2 else np.repeat(o[1:] - o[:1], 2, 0)
    e = np.diff(o, axis=0)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    a, b = np.concatenate([e[:1], e]), np.concatenate([e, e[-1:]])
    n = np.stack([a[:, 1] + b[:, 1], -(a[:, 0] + b[:, 0])], 1)
    n = n / np.maximum((n * np.stack([a[:, 1], -a[:, 0]], 1)).sum(1, keepdims=True), .5)
    zz = z1(o[:, 0], o[:, 1]) if callable(z1) else np.full(len(o), float(z1))
    zl = z0(o[:, 0], o[:, 1]) if callable(z0) else np.full(len(o), float(z0))
    R = [np.c_[o + n * s * t / 2 - (lean * u, 0), zl + (zz - zl) * u] for s, u in ((1, 0), (1, 1), (-1, 1), (-1, 0))]
    p = hard(np.array(R + R[:1]), mat=mat, crease=25)
    ends = [Part(np.array([r[i] for r in R]), [(0, 1, 2, 3) if i == 0 else (3, 2, 1, 0)], mat=mat, smooth=False) for i in (0, -1)]
    return join([p] + ends)


def studs(P, r=.045, mat="@upper", N=(0, 0, 1)):
    """rivet heads or bolts at points P with outward normals N (one or one each): five triangles each"""
    P = np.atleast_2d(np.asarray(P, float))
    if not len(P):
        return join([])
    M = frames4(P, np.broadcast_to(np.asarray(N, float), P.shape))
    a = np.arange(5) * 2 * np.pi / 5
    d = Part(np.concatenate([np.c_[0 * a, np.cos(a) * r, np.sin(a) * r], [[r * .6, 0, 0]]]), [(i, (i + 1) % 5, 5) for i in range(5)], mat=mat)
    return many(d, M)


def torus(R, r, mat="@upper", seg=16, ring_=6, k=2.0):
    """ring lying in the xy plane"""
    seg = sd(R, seg)
    o = ring(seg, R, k=k)
    return tube(np.c_[o, np.zeros(seg)], r, min(ring_, sd(r, ring_)) if ring_ > 4 else ring_, mat, closed=True, up=(0, 0, 1))


def casemate(cal=.152, out=4.5, r=1.6, h=2.3, z=1.2, arc=200, kind="slim", mat="@gun", collar="@hull", yaw=0):
    """secondary gun in the ship's side: turning round shield in an armoured opening. Stands on z = 0, side at x = 0, facing +X"""
    p = [spin([(r, 0), (r, h)], 26, mat, arc=arc, a0=-arc / 2).move(-r * .45), face(np.c_[oval(r, n=26) - (r * .45, 0), np.full(26, h)], "@roof"),
         slot(cal * 3.4, -cal * 2.2, cal * 5, mat, .06).move(r * .55 - .02, 0, z), barrel(cal, out + r * .5, kind, 12, mat).move(r * .05, 0, z)]
    p = join(p).rot("z", yaw)
    y = r * .9
    return p + bx(.35, 2 * y + .6, .16, .05, collar, (.02, 0, h)) + bx(.3, 2 * y + .6, .12, .04, collar, (.02, 0, -.12)) + bx(.02, 2 * y, h, 0, "@hole", (-.0, 0, 0))


def aa(kind="oerlikon", mat="@gun"):
    """light anti-aircraft guns -> Gun: oerlikon, oerlikon2, bofors, bofors2, bofors4, pompom4, pompom8, aa25 (Japanese 25 mm, triple), flak37, mg (heavy machine-gun), gatling (Nordenfelt or Gardner of the 1880s)"""
    n, cal, L, h = dict(oerlikon=(1, .02, 1.9, 1.45), oerlikon2=(2, .02, 1.9, 1.45), bofors=(1, .04, 2.6, 1.35), bofors2=(2, .04, 2.6, 1.35), bofors4=(4, .04, 2.6, 1.45), pompom4=(4, .04, 1.9, 1.5), pompom8=(8, .04, 1.9, 1.7), aa25=(3, .025, 1.7, 1.25), flak37=(2, .037, 2.6, 1.4), mg=(1, .013, 1.4, 1.4), gatling=(4, .025, 1.2, 1.25))[kind]
    big = kind.startswith(("bofors", "pompom", "flak"))
    rows = 2 if n > 4 else 1
    col = n // rows
    r = max(cal * .9, .016 if n > 2 else .02)
    gap = dict(bofors4=.0, aa25=.2, gatling=.07, flak37=.3, pompom4=.32, pompom8=.32).get(kind, .28)
    ys = [-.92, -.62, .62, .92] if kind == "bofors4" else [(i - (col - 1) / 2) * gap for i in range(col)]
    g = []
    for k in range(rows):
        for y in ys:
            z = (k - (rows - 1) / 2) * .34
            pr = [(0, -.62), (.075, -.6), (.085, -.1), (.055, .0), (r * 1.5, .1), (r, .16), (r, L - .28), (r * 2.4, L), (r * 1.6, L - .02), (0, L - .06)] if big else [(0, -.55), (.055, -.53), (.055, .05), (r * 1.3, .1), (r, .2), (r, L - .12), (r * 1.7, L - .1), (r * 1.7, L), (0, L)]
            g.append(spin(pr, 8, mat, "x", 40).move(0, y, z))
            if big:
                g.append(bx(.3, .17, .34, .03, mat, (-.25, y, z - .06)))
            elif kind.startswith("oer"):
                g.append(cyl(.14, .16, 12, "@dark", "y").move(-.18, y - .08, z + .17))
            elif kind == "aa25":
                g.append(bx(.22, .07, .26, .02, "@dark", (-.15, y, z + .05)))
    s = []
    if big:
        w = max(abs(y) for y in ys) + .45
        s += [spin([(w + .35, 0), (w + .35, .1), (w * .7, .14), (w * .55, h * .5)], 20, mat), bx(1.3, 2 * w, .1, .03, mat, (-.35, 0, h * .42))]
        s += [bx(.55, .12, h * .75, .04, mat, (0, d * w * .72, h * .4)) for d in (1, -1)] + [bx(.3, .3, .35, .04, mat, (-.7, d * (w - .15), h * .48)) for d in (1, -1)]
        s += [torus(.13, .018, "@steel", 8, 3).rot("y", 70).move(-.3, d * (w - .1), h * .95) for d in (1, -1)]
        if kind in ("bofors2", "bofors4", "flak37"):
            s += [sheet([(.55, d * w * .30), (.55, d * (w + .12))][::d], h * .45, h * 1.4, .04, mat, .12) for d in (1, -1)]
    else:
        s += [spin([(.42, 0), (.42, .05), (.2, .1), (.13, h * .5), (.16, h * .72), (.09, h - .02)], 10, mat)]
        if kind != "mg":
            s += [sheet([(.42, d * .09), (.42, d * .62)][::d], h - .45, h + .45, .035, mat, .10) for d in (1, -1)] if kind != "aa25" else [torus(.6, .03, mat, 14, 4).move(0, 0, h * .55), bx(.5, 1.1, .06, .02, mat, (-.35, 0, h * .4))]
        g.append(bars([[-.55, .0, 0]] * 2, [[-.95, .17, .05], [-.95, -.17, .05]], .025, 4, mat))
    return Gun(join(s), [join(g)], [(0, 0, h)])


def torpedoes(n=3, cal=.533, L=7.3, shield=False, mat="@upper", h=.75):
    """trainable torpedo tubes -> Gun facing +X: n tubes with bands, spoon mouths, ring base, seat or shield"""
    r = cal * .62
    gap = r * 2.12
    s = [spin([(1.25, 0), (1.25, .16), (1.05, .2), (.8, h - .1)], 24, mat), bx(L * .55, gap * n * .92, .22, .05, mat, (-.1, 0, h - .1))]
    t = [spin([(0, -L * .55), (r * .5, -L * .55), (r * 1.08, -L * .54), (r * 1.12, -L * .50), (r, -L * .495), (r, L * .33), (r * 1.06, L * .335)], 14, mat, "x")]
    a = np.linspace(-np.pi * .5, np.pi * .5, 8) + np.pi / 2
    x = np.linspace(L * .33, L * .45, 4)
    U_ = np.stack([np.stack([np.full(8, q), np.cos(a) * r * 1.05 * (1 - .12 * i / 3), np.sin(a) * r * 1.05], 1) for i, q in enumerate(x)])
    t += [grid(U_, mat=mat, flip=True), grid(U_ * (1, .93, .93), mat=mat), face(np.c_[oval(r * .98, n=14), np.zeros(14)], "@hole").xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)).move(L * .332)]
    t += [spin([(r, q - .07), (r * 1.1, q - .06), (r * 1.1, q + .06), (r, q + .07)], 14, mat, "x") for q in (-.38 * L, -.18 * L, .06 * L, .24 * L)]
    t = join(t)
    s += [t.move(0, (i - (n - 1) / 2) * gap, h + r + .1) for i in range(n)]
    w = gap * n / 2
    if shield:
        o = sym([(1.0, 0), (1.0, w * .75), (.5, w + .15), (-1.4, w + .15), (-1.4, 0)])
        s += [solidhouse(o, 1.9, h + r * .6, mat=mat, roof=mat, lean=.15), bx(.03, w * 1.1, .2, 0, "@glass", (.93, 0, h + r * .6 + 1.35))]
    else:
        s += [bx(.5, .5, .5, .06, mat, (-.6, w * .0, h + r * 2.1)), bars([[-.9, 0, h + r * 2]], [[-.95, 0, h + r * 2 + .75]], .03, 5, mat), bx(.4, .45, .06, .02, "@dark", (-1.0, 0, h + r * 2 + .7)), torus(.2, .02, "@steel", 10, 3).rot("y", 60).move(-.45, 0, h + r * 2 + .75)]
    return Gun(join(s), (), ())


def depth_rack(n=6, rows=1, mat="@upper"):
    """rails with depth charges rolling aft (towards -X); its end is at x = 0"""
    r, w = .24, .72
    L = n * r * 2.08 + .3
    c = spin([(0, -w / 2), (r * .82, -w / 2), (r, -w / 2 + .03), (r, w / 2 - .03), (r * .82, w / 2), (0, w / 2)], 12, "@dark", "y")
    p = [c.move((i + .6) * r * 2.08, 0, .42 + i * .035 + k * .6) for i in range(n) for k in range(rows)]
    a = np.array([[0, .12], [L, .12 + n * .04]])
    H = .62 * rows + .25
    for d in (1, -1):
        y = d * (w / 2 - .06)
        p += [bars([[0, y, a[0, 1] + .02]], [[L, y, a[1, 1] + .02]], .04, 4, mat), bars([[0, d * (w / 2 + .05), H]], [[L, d * (w / 2 + .05), H + n * .04]], .035, 4, mat)]
        x = np.linspace(.05, L - .05, max(3, n // 2 + 1))
        p += [bars(np.c_[x, 0 * x + d * (w / 2 + .05), 0 * x], np.c_[x, 0 * x + d * (w / 2 + .05), H + x / L * n * .04], .035, 4, mat)]
    return join(p + [bars([[0, w / 2 + .05, H]], [[0, -w / 2 - .05, H]], .035, 4, mat)])


def k_gun(mat="@upper", spare=2):
    """depth charge thrower firing to +Y, with spare charges on a rack"""
    c = spin([(0, -.36), (.2, -.36), (.24, -.33), (.24, .33), (.2, .36), (0, .36)], 12, "@dark", "x")
    p = [bx(.6, .55, .12, .03, mat), spin([(.14, .1), (.14, .75), (.1, .8), (.1, 1.05)], 10, mat).rot("x", -38), c.move(0, .72, 1.03)]
    if spare:
        p += [c.move(0, -.75, .35 + .5 * k) for k in range(spare)] + [bars([[x, -.75 + d * .3, 0] for x in (-.25, .25) for d in (1, -1)], [[x, -.75 + d * .3, .5 * spare + .25] for x in (-.25, .25) for d in (1, -1)], .03, 4, mat)]
    return join(p)


def hedgehog(mat="@upper"):
    """24 spigot bombs on a tilting mount, firing to +X"""
    b = spin([(.03, 0), (.03, .55), (.09, .6), (.09, 1.0), (.05, 1.12), (0, 1.14)], 7, "@dark", crease=60)
    p = [bx(2.0, 2.3, .16, .04, mat, (0, 0, .1))] + [bx(.12, 2.2, .3, .03, mat, (-.75 + .5 * i, 0, .2)) for i in range(4)]
    return join(p + [b.rot("y", 32).rot("x", -(j - 2.5) * 5).move(-.75 + .5 * i, (j - 2.5) * .38, .45) for i in range(4) for j in range(6)])


# ================================================================ superstructure. Wall fittings face +X with the wall at x = 0; deck fittings stand on z = 0
def walls(o, z=0.0, step=2.0, margin=.5, want=None, n=None, out=0.0, corner=25):
    """places on the walls of an outline: 4x4 frames, X outwards, Z up. Walls run from corner to corner; n: number on each (else one every step metres).
    want: "front" "aft" "side" "port" "starboard", or fn(normals, points) -> mask. Use: many(window(), walls(o, 4.2, 1.5, want="front"))"""
    o = np.asarray(o, float)[:, :2]
    e = np.roll(o, -1, 0) - o
    o, e = o[np.linalg.norm(e, axis=1) > 1e-6], e[np.linalg.norm(e, axis=1) > 1e-6]
    u = e / np.linalg.norm(e, axis=1, keepdims=True)
    turn = np.degrees(np.arccos(np.clip((u * np.roll(u, 1, 0)).sum(1), -1, 1)))
    c = np.nonzero(turn > corner)[0]
    runs = [np.roll(o, -a, 0)[:(b - a) % len(o) + 1 if (b - a) % len(o) else len(o)] for a, b in zip(c, np.roll(c, -1))] if len(c) else [np.concatenate([o, o[:1]])]
    if len(c) == 1:
        runs = [np.concatenate([np.roll(o, -c[0], 0), o[c[0]:c[0] + 1]])]
    P, D = [], []
    for r in runs:
        L = np.linalg.norm(np.diff(r, axis=0), axis=1).sum()
        if L < margin * 1.6:
            continue
        k = n or max(1, int((L - 2 * margin) / step) + 1)
        p, d = walk(r, step, False, min(margin, L * .45) if k > 1 else L / 2, k)
        P.append(p), D.append(d)
    if not P:
        return np.zeros((0, 4, 4))
    P, D = np.concatenate(P), np.concatenate(D)
    N = np.stack([D[:, 1], -D[:, 0]], 1)
    if want is not None:
        f = dict(front=lambda m, p: m[:, 0] > .5, aft=lambda m, p: m[:, 0] < -.5, side=lambda m, p: abs(m[:, 1]) > .6, port=lambda m, p: m[:, 1] > .6, starboard=lambda m, p: m[:, 1] < -.6)[want] if isinstance(want, str) else want
        m = f(N, P)
        P, N = P[m], N[m]
    if not len(P):
        return np.zeros((0, 4, 4))
    return frames4(np.c_[P + N * out, np.full(len(P), float(z))], np.c_[N, np.zeros(len(N))])


def slabs(part, step=2.5):
    """cuts long faces every step metres along the ship, so that they can follow a curve"""
    x = part.v[part.lv, 0]
    lo, hi = np.minimum.reduceat(x, part.fs[:-1]), np.maximum.reduceat(x, part.fs[:-1])
    big = hi - lo > step * 1.2
    if not big.any():
        return part
    b = part.keep(big)
    me = b.mesh("slabs")
    bm = bmesh.new()
    bm.from_mesh(me)
    for c in np.arange(math.ceil(lo[big].min() / step) * step, hi[big].max(), step):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-4, plane_co=(c, 0, 0), plane_no=(1, 0, 0))
    bm.to_mesh(me)
    bm.free()
    q = Part.of(me, b.mats)
    bpy.data.meshes.remove(me)
    return part.keep(~big) + q


def onto(part, z):
    """lifts a part by z: a number, or fn(x) such as hull.zs, so that it follows the sheer of a deck"""
    return slabs(part).bend(lambda v: v + np.stack([0 * v[:, 0], 0 * v[:, 0], z(v[:, 0])], 1)) if callable(z) else part.move(0, 0, z)


def solidhouse(o, h, z=0.0, mat="@upper", roof="@roof", b=.08, lean=0.0, lip=0.0, foot=.0, slope=0.0):
    """closed block over an outline: walls, bevelled edges, roof. h: number or fn(x, y); lean: metres the walls lean in (number or fn(normals)); lip: roof plate standing out; foot: skirting; slope: the roof rises by this towards the front"""
    o = np.asarray(o, float)[:, :2]
    T = inset(o, lean) if callable(lean) or lean else o
    a, t = chamfer(o, b), chamfer(T, b)
    zt = (lambda q: h(q[:, 0], q[:, 1])) if callable(h) else (lambda q: np.full(len(q), float(h)))
    if slope:
        x0, x1 = o[:, 0].min(), o[:, 0].max()
        zt = lambda q: h + slope * (q[:, 0] - x0) / (x1 - x0)
    R = [np.c_[a, np.full(len(a), 0.)], np.c_[t, zt(t) - b * .6], np.c_[chamfer(inset(T, b * .6), b), zt(t)]]
    p = [hard(np.array(R), True, mat)]
    if lip:
        q = chamfer(inset(T, -lip), b)
        p += [hard(np.array([np.c_[q, zt(q) - .02], np.c_[q, zt(q) + .06]]), True, mat), face(np.c_[q, zt(q) + .06], roof), face(np.c_[q, zt(q) - .02], mat, False)]
    else:
        p.append(face(R[-1], roof))
    if foot:
        q = chamfer(inset(o, -.05), b)
        p.append(hard(np.array([np.c_[q, 0 * q[:, 0]], np.c_[q, 0 * q[:, 0] + foot], np.c_[a, 0 * a[:, 0] + foot + .04]]), True, mat))
    return join(p).move(0, 0, z)


def house(o, h, z=0.0, doors=(), ports=None, windows=None, rails=None, lean=0.0, lip=.12, mat="@upper", roof="@roof", clutter=.5, seed=1, b=.08, slope=0.0, skip=None):
    """deckhouse with its fittings. o: outline (rrect, oval, sym, inset); h: height; z: deck it stands on.
    z may be fn(x): the whole house follows the sheer of the deck.
    doors: list of (where, number) such as [("side", 1), ("aft", 2)]; ports: step of the portholes in metres (or (step, height)); windows: dict(z=, w=, h=, step=, want=) for a window band, or a list of them;
    rails: height of the rail round the roof (True 1.05 m); clutter 0-1: pipes, lockers, reels, boxes, life rings on the walls and vents on the roof; skip: fn(normals, points) -> mask of walls to leave bare"""
    r = np.random.default_rng(seed)
    p = [solidhouse(o, h, 0, mat, roof, b, lean, lip, .12, slope)]
    zw = h if not callable(h) else 2.2
    T = lambda zz: inset(o, lean * zz / zw) if lean and not callable(lean) else np.asarray(o, float)
    ok = lambda M: M if skip is None or not len(M) else M[~skip(M[:, :2, 0], M[:, :2, 3])]
    taken = []
    for w, k in doors:
        M = ok(walls(o, 0.0, 99, 1.0, w, k))
        taken += M[:, :3, 3].tolist()
        p.append(many(steeldoor(h=min(1.75, zw * .78)), M + _up(.12)))
    far = lambda M, d: M if not taken or not len(M) else M[(np.linalg.norm(M[:, None, :2, 3] - np.array(taken)[None, :, :2], axis=2) > d).all(1)]
    if ports:
        st, zz = ports if hasattr(ports, "__len__") else (ports, zw * .62)
        M = far(ok(walls(T(zz), zz, st, .7)), .9)
        taken += M[:, :3, 3].tolist()
        p.append(many(scuttle(), M))
    for w in ([windows] if isinstance(windows, dict) else windows or []):
        w = {**dict(z=zw * .6, w=.75, h=.7, step=None, want=None, margin=.45), **w}
        M = ok(walls(T(w["z"]), w["z"], w["step"] or w["w"] + .16, w["margin"], w["want"]))
        if callable(lean) or lean:
            M = M @ spot(pitch=math.degrees(math.atan2(lean if not callable(lean) else 0, zw)))
        p.append(many(window(w["w"], w["h"]), M))
    if clutter:
        M = far(ok(walls(o, 0.0, 1.15, .5)), .8)
        M = M[r.random(len(M)) < clutter]
        kinds = [locker(), reel(), hosebox(), pipe(min(zw, 2.4)), lifering().move(.06, 0, 1.2), pipe(min(zw, 2.4), 2), locker(.6, .45, 1.3), extinguisher()]
        for i in range(len(kinds)):
            q = M[r.integers(0, len(kinds), len(M)) == i]
            p.append(many(kinds[i], q))
        q = inset(o, 1.0)
        a = _area(q) if len(q) > 2 else 0
        for i in range(int(max(0, a) * .03 * clutter)):
            x, y = q.min(0) + r.random(2) * np.ptp(q, axis=0)
            if _within(q, x, y):
                p.append([mushroom(.28, .55), mushroom(.2, .8), gooseneck(.12, .8), locker(.9, .6, .5), hatch(.8, .7)][r.integers(0, 5)].rot("z", r.integers(0, 4) * 90).move(x, y, zw + (.06 if lip else 0)))
    if rails:
        q = inset(T(zw), .12 - lip)
        p.append(rail(np.c_[q, np.full(len(q), zw + (.06 if lip else 0))], 1.05 if rails is True else rails, closed=True))
    return onto(join(p), z)


def _up(z):
    m = np.zeros((4, 4))
    m[2, 3] = z
    return m


def _area(o):
    return .5 * np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1])


def _within(o, x, y):
    a = False
    for (x0, y0), (x1, y1) in zip(o, np.roll(o, -1, 0)):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            a = not a
    return a


_WALL = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])    # a plate modelled in xy with z as thickness -> on a wall (y, z), thickness outwards


def framed(o, t=.06, rim=.07, mat="@upper", fill="@glass", deep=.015):
    """rim along an outline with a pane or panel inside, on a wall"""
    o = np.asarray(o, float)
    R = [np.c_[q, np.full(len(o), z)] for q, z in ((inset(o, -rim), -.02), (inset(o, -rim), t), (o, t), (o, deep))]
    return (hard(np.array(R), True, mat, 40) + face(R[-1], fill)).xf(_WALL)


def window(w=.75, h=.7, mat="@upper", r=.07):
    """square bridge window, centre at the origin"""
    return framed(rrect(w, h, r, 2), .05, .045, mat)


def scuttle(r=.16, mat="@upper", eyebrow=True):
    """round porthole with rim, glass and rain strip"""
    big = r > 7 * TH[0]
    p = framed(oval(r, n=sd(r, 14) if big else 8), .05, .05, mat)
    if eyebrow and big:
        a = np.linspace(.15, np.pi - .15, 5)
        p = p + tube(np.stack([np.full(5, .05), np.cos(a) * r * 1.5, np.sin(a) * r * 1.5], 1), .022, 3, mat, caps=False)
    return p


def steeldoor(w=.68, h=1.7, mat="@upper"):
    """watertight door with rounded corners, clips, hinges and handle; sill at the origin"""
    o = rrect(w, h, .16, 3) + (0, h / 2)
    p = [framed(o, .05, .05, mat, mat, .02), framed(inset(o, .1), .045, .0, mat, mat, .045)]
    y = np.array([-1, -1, -1, 1, 1, 1]) * w * .44
    z = h * np.array([.2, .5, .8] * 2)
    p.append(many(bx(.05, .15, .045, .01, mat), [spot(.045, a, b) for a, b in zip(y, z)]))
    return join(p)


def hatchdoor(w=.7, h=.7, mat="@gun"):
    """low armoured door or flap on a wall, standing on the origin"""
    o = rrect(w, h, .1, 2) + (0, h / 2 + .25)
    return framed(o, .06, .03, mat, mat, .06) + many(bx(.05, .14, .06, .01, mat), [spot(.06, w * .42, .25 + h * f) for f in (.2, .8)]) + bx(.06, .05, .2, .01, mat, (.07, -w * .3, .25 + h * .4))


def ladder(h, w=.42, step=.3, mat="@upper", r=.02):
    """rungs on a wall from z = 0 to h, standing off the wall"""
    r = thin(r)
    z = np.arange(step * .5, h, step)
    a = np.array([[.16, d * w / 2, 0] for d in (1, -1)])
    p = [bars(a, a + (0, 0, h), r, 4, mat), bars(np.c_[0 * z + .16, 0 * z - w / 2, z], np.c_[0 * z + .16, 0 * z + w / 2, z], r * .8, 3, mat)]
    zs = np.array([.1, h * .5, h - .1])
    return join(p + [bars(np.c_[0 * zs, 0 * zs + d * w / 2, zs], np.c_[0 * zs + .16, 0 * zs + d * w / 2, zs], r, 3, mat) for d in (1, -1)])


def stair(a, b, w=.75, mat="@upper", tread="@roof"):
    """steep ship's ladder with treads and handrails from the foot a to the head b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    s = np.cross((0, 0, 1), d * (1, 1, 0))
    s = s / np.linalg.norm(s) * w / 2
    n = max(2, int(d[2] / .24))
    t = (np.arange(n) + .7)[:, None] / (n + .2)
    f = d * (1, 1, 0) / np.linalg.norm(d[:2])
    p = [sweep(np.array([a + s * k, b + s * k]), rrect(.05, .2, 0), mat, up=(0, 0, 1)) for k in (1, -1)]
    p.append(many(bx(.2, w * .96, .035, 0, tread), frames4(a + d * t, f)))
    for k in (1, -1):
        q = np.array([a + s * k + d * .12, a + s * k + d * .12 + (0, 0, .95), b + s * k + (0, 0, .95)])
        p += [line(q, thin(.022), 4, mat), bars([a + s * k + d * .55], [a + s * k + d * .55 + (0, 0, .95)], thin(.02), 4, mat)]
    return join(p)


def rail(P, h=1.05, wires=3, step=1.7, closed=False, mat="@upper", r=.02, canvas=None, gaps=(), feet=False):
    """guard rail along deck points (n,3): posts and lines. canvas: material of a screen laced inside; gaps: [(from, to), ...] shares of the length left open"""
    P = np.asarray(P, float)
    if gaps:
        s = np.append(0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        s = s / s[-1]
        E = [0.0] + [x for g in gaps for x in g] + [1.0]
        at = lambda t: np.stack([np.interp(t, s, P[:, i]) for i in range(3)], -1)
        return join([rail(at(np.unique(np.concatenate([[a, b], s[(s > a) & (s < b)]]))), h, wires, step, False, mat, r, canvas) for a, b in zip(E[::2], E[1::2]) if b - a > 1e-3])
    r = thin(r)
    q, d = walk(P, step, closed)
    p = [bars(q, q + (0, 0, h), r, 4, mat)]
    p += [tube(P + (0, 0, h * (i + 1) / wires), r * (.8 if i < wires - 1 else .95), 3, mat, caps=False, closed=closed, up=(0, 0, 1)) for i in range(wires)]
    if canvas:
        Q = np.concatenate([P, P[:1]]) if closed else P
        s = np.append(0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1)))
        w = s[-1] / (len(q) if closed else max(1, len(q) - 1))
        t = np.concatenate([s, np.arange(.5, s[-1] / w) * w])
        t = np.sort(t[np.unique(np.round(t, 3), return_index=True)[1]])[:-1 if closed else None]
        Q = np.stack([np.interp(t, s, Q[:, i]) for i in range(3)], 1)
        e = np.roll(Q, -1, 0) - np.roll(Q, 1, 0) if closed else np.gradient(Q, axis=0)
        e = np.c_[e[:, 1], -e[:, 0], 0 * e[:, 0]] / np.maximum(np.linalg.norm(e[:, :2], axis=1, keepdims=True), 1e-9)
        b = np.abs(np.sin(np.pi * t / w))[:, None] * .06 * e    # belly between two posts
        g = np.stack([Q + (0, 0, h * .07) - r * e, Q + (0, 0, h * .5) + b, Q + (0, 0, h * (.985)) - r * e, Q + (0, 0, h * .97) - 3.2 * r * e, Q + (0, 0, h * .07) - 3.2 * r * e])
        p.append(hard(g, closed, canvas, 50))
    return join(p)


def platform(o, z=0.0, t=.1, mat="@upper", top="@roof", rails=None, brackets=0, r=None, screen=None):
    """deck plate over an outline: t thick, rail height, brackets: length of the triangles below towards the point r = (x, y), screen: solid bulwark height"""
    o = np.asarray(o, float)[:, :2]
    p = [shell([np.c_[o, np.full(len(o), -t)], np.c_[o, np.zeros(len(o))]], mat, top, mat)]
    if rails:
        q = inset(o, .06)
        p.append(rail(np.c_[q, np.zeros(len(q))], 1.05 if rails is True else rails, closed=True))
    if screen:
        p.append(bulwark(o, 0, screen, mat))
    if brackets:
        c = np.asarray(r if r is not None else o.mean(0), float)
        q, _ = walk(o, max(1.6, np.linalg.norm(np.ptp(o, axis=0)) / 6))
        for a in q:
            u = c - a
            l = np.linalg.norm(u)
            if l > .5:
                u = u / l * min(l, brackets * 1.4)
                v = np.array([[*a, -t], [*(a + u), -t], [*(a + u), -t - brackets]])
                m = np.array([-u[1], u[0], 0]) / max(np.linalg.norm(u), 1e-6) * .025
                p.append(Part(np.concatenate([v + m, v - m]), [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], mat=mat, smooth=False))
    return onto(join(p), z)


def bulwark(o, z=0.0, h=1.1, mat="@upper", t=.06, closed=True, cap=True):
    """solid screen round a platform or bridge, with a flat top strip"""
    o = np.asarray(o, float)[:, :2]
    i = inset(o, t) if closed else o - np.c_[np.gradient(o[:, 1]), -np.gradient(o[:, 0])] / np.maximum(np.linalg.norm(np.gradient(o, axis=0), axis=1, keepdims=True), 1e-9) * t
    e = inset(o, -.05) if closed else o
    R = [np.c_[o, 0 * o[:, 0]], np.c_[o, 0 * o[:, 0] + h - .05], np.c_[e, 0 * o[:, 0] + h - .05], np.c_[e, 0 * o[:, 0] + h], np.c_[i, 0 * o[:, 0] + h], np.c_[i, 0 * o[:, 0]]]
    return hard(np.array(R if cap else [R[0], R[1] + (0, 0, .05), R[4], R[5]]), closed, mat).move(0, 0, z)


def tub(r=1.8, h=1.1, stand=0.0, rs=None, mat="@upper"):
    """round splinter shield for a light gun; stand: height of the drum below"""
    p = [shell([np.c_[oval(r, n=28), np.full(28, stand - .08)], np.c_[oval(r, n=28), np.full(28, stand)]], mat, "@roof", mat), bulwark(oval(r, n=28), stand, h, mat)]
    if stand:
        p.append(spin([(rs or r * .55, 0), (rs or r * .55, stand)], 20, mat))
    return join(p)


def conning_tower(rx=2.2, ry=2.0, h=3.0, mat="@gun", k=2.0, slits=8):
    """armoured control position: thick round wall with vision slits and an overhanging roof"""
    o = oval(rx, ry, 32, k=k)
    p = [shell([np.c_[o, 0 * o[:, 0]], np.c_[o, 0 * o[:, 0] + h - .5]], mat), shell([np.c_[inset(o, .1), 0 * o[:, 0] + h - .5], np.c_[inset(o, .1), 0 * o[:, 0] + h - .28]], "@hole"),
         shell([np.c_[inset(o, -.08), 0 * o[:, 0] + h - .28], np.c_[inset(o, -.08), 0 * o[:, 0] + h - .1], np.c_[inset(o, .05), 0 * o[:, 0] + h]], mat, "@roof", mat)]
    p.append(many(bx(.14, .3, .24, .02, mat), walls(o, h - .51, 9, 0, n=slits, out=-.04)))
    return join(p + [bx(.5, .5, .25, .05, mat, (-.3, 0, h - .02)), pole(1.1, .06, .05).move(.4, 0, h)])


# ================================================================ small fittings
def locker(l=.9, w=.45, h=.75, mat="@upper"):
    return bx(w, l, h, .04, mat, (w / 2 + .02, 0, .06)) + bx(w + .05, l + .05, .05, .02, mat, (w / 2 + .02, 0, h + .05))


def hosebox(mat="@upper"):
    return bx(.18, .5, .6, .03, mat, (.09, 0, .9)) + bx(.05, .06, .12, .01, "@red", (.2, .12, 1.15))


def extinguisher():
    return spin([(0, 0), (.09, .02), (.09, .45), (.03, .52), (.03, .58), (0, .58)], 8, "@red").move(.13, 0, .8)


def reel(r=.33, w=.6, mat="@upper", rope="@canvas"):
    """hawser or hose reel"""
    p = [spin([(0, -w / 2 - .03), (r, -w / 2 - .03), (r, -w / 2), (r * .8, -w / 2), (r * .8, w / 2), (r, w / 2), (r, w / 2 + .03), (0, w / 2 + .03)], 14, mat, "y")]
    c = p[0].centers()
    p[0] = p[0].mat(rope, np.abs(np.hypot(c[:, 0], c[:, 2]) - r * .79) < .03)
    return join([p[0].move(0, 0, r + .15)] + [bx(.12, .05, r + .2, .01, mat, (0, d * (w / 2 + .08), 0)) for d in (1, -1)]).move(r + .1, 0, 0)


def pipe(h=2.2, n=1, r=.045, mat="@upper"):
    """vertical pipes on a wall with clamps"""
    y = np.arange(n) * .16
    return bars(np.c_[0 * y + .08, y, 0 * y], np.c_[0 * y + .08, y, 0 * y + h], thin(r), 5, mat) + many(bx(.12, .14, .05, .01, mat), [spot(.06, b, h * f) for b in y for f in (.3, .75)])


def lifering(r=.36, mat="@white", stripes="@red"):
    """life ring hanging on a wall"""
    p = torus(r, .07, mat, 16, 6)
    a = np.degrees(np.arctan2(p.centers()[:, 1], p.centers()[:, 0]))
    return p.mat(stripes, np.abs((a + 180) % 90 - 45) < 14).rot("y", 90)


def mushroom(r=.25, h=.6, mat="@upper"):
    return spin([(r * .6, 0), (r * .6, h * .7), (r, h * .72), (r * .98, h * .8), (r * .6, h * .96), (0, h)], 12, mat)


def gooseneck(r=.1, h=.8, mat="@upper"):
    a = np.linspace(0, np.pi, 6)
    return line(np.concatenate([[(0, 0, 0)], np.stack([r * 2 - np.cos(a) * r * 2, 0 * a, h - r * 2 + np.sin(a) * r * 2], 1), [(r * 4, 0, h - r * 3)]]), r, 8, mat, caps=True)


def cowl(h=2.2, r=.35, yaw=0, mat="@upper", inside="@red", base=True):
    """bell-mouthed ventilator; its mouth faces +X, turned by yaw"""
    a = np.linspace(0, np.pi / 2, 6)
    e = r * 1.35
    P = np.concatenate([[(0, 0, 0), (0, 0, h * .5)], np.stack([e - np.cos(a) * e, 0 * a, h - e + np.sin(a) * e - r * .4], 1), [(e + r * .5, 0, h - r * .4)]])
    s = np.array([1, 1, 1, 1.02, 1.08, 1.18, 1.34, 1.6, 1.95]) * r
    g = tube(P, s, 16, mat, caps=False, up=(0, 1, 0))
    t = tube(np.array([[e + r * .52, 0, h - r * .4], [e + r * .1, 0, h - r * .4], [e * .45, 0, h - r * .7]]), np.array([1.9, 1.3, .9]) * r, 16, inside, caps=True, up=(0, 1, 0)).flip()
    p = [g, t, torus(r * 1.93, r * .07, mat, 16, 5).rot("y", 90).move(e + r * .5, 0, h - r * .4)]
    if base:
        p.append(spin([(r * 1.5, 0), (r * 1.5, .08), (r * 1.1, .14), (r * 1.1, .3), (r, .32)], 14, mat))
    return join(p).rot("z", yaw)


def ventpipe(h=3.0, r=.4, mat="@upper"):
    """straight ventilator trunk with a hood"""
    return spin([(r * 1.2, 0), (r * 1.2, .1), (r, .14), (r, h * .84), (r * 1.35, h * .84), (r * 1.35, h * .97), (r * 1.1, h), (0, h)], 16, mat)


def hatch(l=1.4, w=1.1, h=.35, mat="@upper", lid=True):
    """coaming with a closed lid, hinges and clips"""
    p = bx(l, w, h, .04, mat) + bx(l + .1, w + .1, .07, .02, mat if lid else "@hole", (0, 0, h))
    return p + many(bx(.12, .06, .08, .01, mat), [spot(x, d * (w / 2 + .05), h - .03) for x in (-l * .3, l * .3) for d in (1, -1)])


def grating(l=2.4, w=2.0, h=.34, mat="@wood", step=.24):
    """hatch covered by a wooden grating"""
    u, v = np.arange(-l / 2 + step, l / 2 - .1, step), np.arange(-w / 2 + step, w / 2 - .1, step)
    return join([bx(l, w, h, .05, mat), bx(l - .24, w - .24, .02, 0, "@hole", (0, 0, h)), bars(np.c_[u, 0 * u - w / 2 + .1, 0 * u + h + .03], np.c_[u, 0 * u + w / 2 - .1, 0 * u + h + .03], step * .19, 4, mat), bars(np.c_[0 * v - l / 2 + .1, v, 0 * v + h + .03], np.c_[0 * v + l / 2 - .1, v, 0 * v + h + .03], step * .19, 4, mat)])


def skylight(l=3.0, w=1.8, h=.8, mat="@wood", n=4):
    """glazed deck light with a ridge and brass bars"""
    o = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (l / 2, w / 2)
    p = [bx(l, w, h * .5, .04, mat)]
    for d in (1, -1):
        a, b = np.array([[-l / 2, d * w / 2, h * .5], [l / 2, d * w / 2, h * .5]]), np.array([[-l / 2, 0, h], [l / 2, 0, h]])
        p.append(grid(np.array([a, b]) if d < 0 else np.array([a[::-1], b[::-1]]), mat=mat))
        for i in range(n):
            t = (i + .5) / n
            c = a[0] + (a[1] - a[0]) * t
            M = frames4([[c[0], c[1] * .52, h * .5 + h * .24]], [[0, d * h * .5, w / 2]])
            p.append(framed(rrect(l / n * .8, np.hypot(h * .5, w / 2) * .75, .02, 1), .035, .03, mat).xf(M[0]))
    e = np.array([[0, w / 2, h * .5], [0, -w / 2, h * .5], [0, 0, h]])
    return join(p + [Part(e + (l / 2, 0, 0), [(1, 0, 2)], mat=mat, smooth=False), Part(e - (l / 2, 0, 0), [(0, 1, 2)], mat=mat, smooth=False)])


def bollards(r=.18, h=.6, gap=1.0, mat="@upper"):
    b = spin([(r, 0), (r, h * .8), (r * 1.25, h * .86), (r * 1.25, h * .96), (r * .9, h), (0, h)], 12, mat)
    return b.move(gap / 2, 0, .06) + b.move(-gap / 2, 0, .06) + bx(gap + r * 3.4, r * 3.2, .08, .02, mat)


def fairlead(l=.9, mat="@upper"):
    """Panama eye or roller chock at the deck edge, opening to +Y"""
    o = rrect(l, .42, .2, 3) + (0, .24)
    return hard(np.array([np.c_[q[:, 0], np.full(len(q), y), q[:, 1]] for q, y in ((inset(o, .1), .15), (o, .15), (o, -.15), (inset(o, .1), -.15), (inset(o, .1), .15))])[::-1], True, mat, 40)


def capstan(r=.45, h=1.0, mat="@upper"):
    p = [spin([(r * 1.5, 0), (r * 1.5, .1), (r, .16), (r * .72, h * .45), (r * .82, h * .75), (r * 1.05, h * .8), (r * 1.05, h * .95), (r * .8, h), (0, h)], 18, mat)]
    a = np.arange(8) * np.pi / 4
    return join(p + [bars(np.c_[np.cos(a) * r * .8, np.sin(a) * r * .8, 0 * a + .2], np.c_[np.cos(a) * r * .8, np.sin(a) * r * .8, 0 * a + h * .74], .035, 4, mat)])


def link(s=.3, r=None, mat="@chain"):
    return tube(np.c_[ring(8 if s / TH[0] > 14 else 6, s * .5, ry=s * .32), np.zeros(8 if s / TH[0] > 14 else 6)], r or s * .11, 5 if s / TH[0] > 14 else 4, mat, closed=True, up=(0, 0, 1))


def chain(P, s=.34, mat="@chain"):
    """stud chain along points; s: length of a link"""
    q, d = walk(np.asarray(P, float), s * .72, False)
    if len(q) < 2:
        return join([])
    M = frames4(q, d, np.where(np.abs(d[:, 2:]) > .9, (0, 1., 0), (0, 0, 1.)))
    a, b = link(s, None, mat), link(s, None, mat).rot("x", 90)
    return join([many(a, M[::2]), many(b, M[1::2])])


def anchor(kind="stockless", s=2.4, mat="@chain", shank=1.0):
    """anchor of length s: shank along +X from the crown at the origin to the ring, arms along Y. kinds: stockless, admiralty (with a stock across, iron or wood)"""
    if kind == "stockless":
        f = np.array([(-.10, 0), (-.10, .2), (.03, .24), (.46, .30), (.50, .24), (.10, .06), (.10, 0)]) * s
        p = [bx(.13 * s, .56 * s, .16 * s, .03 * s, mat, (0, 0, -.08 * s)), bx(.93 * s * shank, .10 * s, .10 * s, .02 * s, mat, (.465 * s * shank, 0, -.05 * s))]
        for d in (1, -1):
            o = f[1:-1] * (1, d)
            p.append(plate(o, .10 * s, mat, plane="xy", bevel=.018 * s, seg=1).move(0, d * .02 * s, 0))
    else:
        a = np.linspace(-1.15, 1.15, 11)
        w = np.interp(np.abs(a), [0, .8, 1.15], [.062, .05, .02]) * s
        P = np.stack([.46 * s - np.cos(a) * .46 * s, np.sin(a) * .42 * s, 0 * a], 1)
        p = [tube(P, w, 6, mat), bars([[0, 0, 0]], [[.93 * s, 0, 0]], .055 * s, 6, mat, .038 * s)]
        for d in (1, -1):
            e = P[-2 if d > 0 else 1]
            t = np.array([.35, d * .9, 0]) / np.linalg.norm([.35, .9])
            p.append(plate(np.array([(-.12, -.0), (-.05, -.085), (.12, -.03), (.16, 0), (.12, .03), (-.05, .085)]) * s, .025 * s, mat, plane="xz").xf(frames4([e], [t], [[-t[1], t[0], 0]])[0] @ spot()).move(-.02 * s, 0, 0))
        st = "@wood" if kind == "wood" else mat
        p.append(bars([[.84 * s, 0, 0]] * 2, [[.84 * s, 0, .46 * s], [.84 * s, 0, -.46 * s]], .05 * s, 6, st, .03 * s, caps=True))
    return join(p + ([torus(.085 * s, .02 * s, mat, 12, 5).rot("x", 90).move(1.0 * s, 0, 0)] if shank == 1 else []))


def hawse(hull, x, z, s=2.6, kind="stockless", r=.42, sides=(1, -1), anchor_=True, rust=1.0, mat="@hull", drop=0.0):
    """hawse pipe with its lip, the anchor hauled up into it and rust runs below. x, z: the hole; kind None: only the pipe"""
    p = []
    for d in sides:
        M = hull.spots(x, z, d, .02)[0]
        p.append(torus(r, r * .28, mat, 18, 7).rot("y", 90).scale((.8, 1, 1.15)).xf(M))
        p.append(face(np.c_[oval(r * .95, r * 1.05, 16), np.zeros(16)], "@hole").xf(_WALL).move(.03).xf(M))
        if anchor_ and kind:
            if kind == "stockless":                             # shank inside the pipe, flukes flat on the plating
                p.append(anchor(kind, s, shank=.58).rot("y", -90).rot("y", -7, (0, 0, 0)).move(.10 * s, 0, -.56 * s - drop).xf(M))
            else:
                p.append(anchor(kind, s).rot("y", -90).rot("z", 90).move(.24 + .02 * s, 0, -.78 * s - drop).xf(M))
            hull.stain(np.linspace(x - .3 * s, x + .3 * s, 4), z + .1 * s, d, .85 * s, .30 * s, .55, "dirt")
        if rust:
            for dx in (-.35, 0, .3):
                hull.stain(x + dx, z - .1, d, 3.2 * rust, .22, .75 * rust)
    return join(p)


def scuttles(hull, x0, x1, z, step=2.2, r=.17, side=0, mat="@hull", stain=.5, skip=()):
    """row of portholes in the ship's side; z: number or fn(x); skip: [(from, to), ...] stretches without"""
    x = np.arange(x0, x1 + .01, step)
    for a, b in skip:
        x = x[(x < a) | (x > b)]
    zz = z(x) if callable(z) else np.full(len(x), float(z))
    if stain:
        hull.stain(x, zz - r, side, .9 + 1.2 * stain, r * .8, stain * .55, "dirt")
    return join([many(scuttle(r, mat), hull.spots(x, zz, s)) for s in ((1, -1) if side == 0 else (side,))])


def breakwater(x, w, h=1.0, sweep_=.35, z=0.0, mat="@upper"):
    """V-shaped wave breaker on the forecastle: w wide, arms sweeping aft"""
    P = np.array([(x - w / 2 * sweep_, -w / 2), (x, -.15), (x, .15), (x - w / 2 * sweep_, w / 2)])
    p = [sheet(P, 0, lambda a, b: h * (.55 + .45 * (1 - np.abs(b) / (w / 2))), .06, mat, -.12)]
    for y in np.linspace(-w * .42, w * .42, 7):
        a = x - abs(y) * sweep_
        p.append(Part(np.array([[a, y, 0], [a - h * .7, y, 0], [a + .05, y, h * .7]]) + np.array([[0, .02, 0]]), [(0, 1, 2), (2, 1, 0)], mat=mat, smooth=False))
    return join(p).move(0, 0, z)


def bilge_keel(hull, x0, x1, z, depth=.8, mat="@hull"):
    """fin along the turn of the bilge on both sides"""
    x = np.linspace(x0, x1, 24)
    a, n = hull.at(x, np.full(24, float(z)))
    d = np.array([0, .72, -.69]) * (np.sin(np.linspace(0, np.pi, 24)) ** .35 * depth)[:, None]
    P = np.array([a - d * .1 + (0, .03, .05), a + d, a - d * .1 - (0, .03, .05)])
    return grid(P, mat=mat).both()


def propeller(d=3.0, blades=3, pitch=1.1, mat="bronze", hand=1):
    """screw turning round X: hub with cone, twisted blades"""
    r = d / 2
    p = [spin([(0, -.24 * r), (.10 * r, -.18 * r), (.17 * r, 0), (.17 * r, .2 * r), (.13 * r, .28 * r)], 14, mat, "x")]
    u, w = np.linspace(.12, 1, 9), np.linspace(-1, 1, 7)
    c = np.interp(u, [.12, .4, .7, .9, 1], [.28, .52, .62, .46, .12]) * r
    a = np.arctan2(pitch * d, 2 * np.pi * u * r)
    X, T = np.outer(c / 2 * np.sin(a), w), np.outer(c / 2 * np.cos(a), w) * hand
    R = (u * r)[:, None]
    t = np.interp(u, [0, 1], [.045, .012])[:, None] * r * (1 - w ** 2) + .004 * r
    f = lambda o: np.stack([X + o + .1 * r * 0 - R * .06, np.sin(T / R) * R, np.cos(T / R) * R], -1)
    b = grid(np.concatenate([f(t), f(-t * .4)[:, ::-1]], 1), wrap=True, mat=mat, caps=True)
    return join(p + [b.rot("x", 360 * i / blades) for i in range(blades)])


def shaft(a, b, r=.22, bracket=None, hull=None, mat="@hull"):
    """propeller shaft from inside the hull (a) to the screw (b) with a bossing and an A-bracket up to the point(s) bracket"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p = [line([a, a + (b - a) * .3, a + (b - a) * .34, b], [r * 2.1, r * 1.7, r, r], 10, mat), line([b + (a - b) * .02, b + (a - b) * .09], r * 1.7, 12, mat, caps=True)]
    for q in (bracket or ()):
        e = b + (a - b) * .055
        s = np.asarray(q, float)
        p.append(sweep(np.array([e, s]), oval(.32, .07, 8), mat, up=np.cross(s - e, (1, 0, 0))))
    return join(p)


def rudder(h=5.0, l=4.0, t=.45, balance=.25, mat="@hull", kind="balanced"):
    """rudder hanging from z = 0 down to -h, turning axis at the origin; l: length, balance: share in front of the axis. kind "plate": flat, with iron straps (old ships)"""
    x = np.array([balance, balance * .8, balance * .4, 0, -.3 * (1 - balance), -.7 * (1 - balance), -(1 - balance)]) * l
    y = np.array([.02, .5, .85, 1, .85, .4, .03]) * t / 2 if kind != "plate" else np.array([.6, .7, .7, .7, .7, .7, .6]) * t / 2
    o = np.concatenate([np.c_[x, y], np.c_[x, -y][::-1]])
    f = [(0, 1, .0), (-.08, 1.0, 0), (-.85, .95, 0), (-.98, .82, 0), (-1, .7, 0)]
    p = [hard(np.array([np.c_[o * (s, 1), np.full(len(o), z * h)] for z, s, _ in f])[::-1], True, mat, 50), face(np.c_[o, np.zeros(len(o))], mat), spin([(t * .42, 0), (t * .42, h * .25)], 10, mat)]
    if kind == "plate":
        p += [bx(l * .8, t * 1.15, .3, .03, "@chain", (-l * (.4 - balance), 0, -h * q)) for q in (.15, .5, .85)]
    return join(p)


# ================================================================ funnels, masts
def funnel(h=9.0, l=3.4, w=None, rake=0.0, k=2.0, cap="ring", base=.0, bands=2, pipes=((0, .16, 1.04), (180, .16, 1.0)), rungs=True, cage=True, black=.0, stays=None, casing=None, taper=1.0, flare=None, mat="@funnel", top=None, n=40):
    """funnel standing on z = 0. l, w: outside length and breadth; rake: metres the top leans aft; k 2 oval .. 4 boxy. cap: "ring", "admiralty" (domed cowl standing off), "clinker" (tall raised screen), "crown" (flared rim), None.
    base: height of the wider foot; bands: number of hoops; black: height of the black top (role @cap); pipes: [(angle, radius, height share), ...] steam pipes outside (0 = front); casing: height share of an outer casing;
    cage: bars over the mouth; stays: list of (x, y, z) deck points for wires from the upper hoop; flare: widening at the top"""
    w = w or l
    fl = flare if flare is not None else (.18 if cap == "crown" else 0)
    lean = lambda z: -rake * z / h
    S = lambda z, g=0.0: np.c_[oval((l / 2) * (1 + (taper - 1) * z / h) + g, (w / 2) * (1 + (taper - 1) * z / h) + g, n, k=k) + (lean(z), 0), np.full(n, float(z))]
    zb = h - black
    grow = lambda z: max(0, (z - h * .88) / (h * .12)) ** 2 * fl * l / 2
    zs = [0, .1, base, base + .12] if base else [0, .1]
    gs = [.32, .28, .24, 0] if base else [.14, .0]
    body = [S(z, g) for z, g in zip(zs, gs)] + [S(z, grow(z)) for z in np.linspace(zs[-1] + .05, zb if black else h, 5)[1:]]
    p = [hard(np.array(body), True, mat, 30)]
    if black:
        p.append(hard(np.array([S(z, grow(z) + .004) for z in np.linspace(zb, h, 3)]), True, "@cap", 30))
    m = "@cap" if black else mat
    e = grow(h)
    p += [hard(np.array([S(h, e), S(h + .02, e - .06), S(h - .4, e - .1), S(h - 2.2, -.14)]), True, "@black"), face(S(h - 2.1, -.13), "@hole")]
    if cap == "ring":
        p.append(hard(np.array([S(h - .34, e), S(h - .34, e + .1), S(h - .02, e + .12), S(h + .05, e + .06), S(h + .05, e - .05)]), True, m, 40))
    elif cap == "clinker":
        p += [hard(np.array([S(h - .2, .3), S(h + 1.3, .3), S(h + 1.32, .24), S(h - .1, .24)]), True, "@cap", 40), hard(np.array([S(h - .2, .24), S(h - .2, .3)]), True, "@cap")]
    elif cap == "admiralty":
        p += [hard(np.array([S(h - .5, .22), S(h + .2, .30), S(h + .55, .12), S(h + .6, -.1), S(h + .4, -.15)]), True, "@cap", 50), many(bx(.3, .06, .5, 0, "@cap"), walls(S(h)[:, :2], h - .5, 9, 0, n=10))]
    elif cap == "crown":
        p.append(hard(np.array([S(h - .5, e * .7 + .02), S(h - .45, e * .8 + .1), S(h - .1, e + .14), S(h + .06, e + .1), S(h + .06, e - .05)]), True, m, 40))
    if casing:
        p.append(hard(np.array([S(.1, .28), S(h * casing, .28), S(h * casing + .06, .2), S(h * casing + .06, -.02)]), True, mat, 40))
    for z in np.linspace(h * .45, (zb if black else h) - .9, bands) if bands else []:
        p.append(hard(np.array([S(z - .07, -.01), S(z - .06, .06), S(z + .06, .06), S(z + .07, -.01)]), True, mat, 40))
    r3 = lambda a, z, g: np.append(np.array([np.cos(a) * (l / 2 + g), np.sin(a) * (w / 2 + g)]) * (1 + (taper - 1) * z / h) + (lean(z), 0), z)
    for a, r, t in pipes:
        a = math.radians(a)
        q = [r3(a, z, r + .1) for z in np.linspace(.1, h * t - .3, 6)]
        q += [r3(a, h * t, r + .12), r3(a, h * t + .1, r * 1.2 + .3)] if t > .97 else [r3(a, h * t, r + .12)]
        p += [line(q, r, 8, mat if not black else mat), line([q[-1] - (0, 0, .01), q[-1] + (0, 0, .04)], r * 1.15, 8, m, caps=True)]
        p.append(many(bx(r * 2.4, r * 2.4, .07, .01, mat), [spot(*r3(a, z, r * .8 + .06), yaw=math.degrees(a)) for z in np.linspace(h * .2, h * t * .85, 4)]))
    if rungs:
        a = math.pi / 2 + .3
        for d in (1, -1):
            q = np.array([r3(a * d, z, .02) for z in np.arange(1.0, h - .3, .42)])
            t = np.array([-np.sin(a * d), np.cos(a * d), 0]) * .2
            o = np.array([np.cos(a * d), np.sin(a * d), 0]) * .13
            p += [bars(q + t + o, q - t + o, thin(.018), 3, mat), bars(q + t, q + t + o, thin(.014), 3, mat), bars(q - t, q - t + o, thin(.014), 3, mat)]
    if cage:
        t = np.linspace(-1, 1, 9)
        for i in range(5):
            u = -.72 + .36 * i
            c = math.sqrt(1 - u * u)
            p.append(line(np.c_[np.full(9, u * l / 2) + lean(h), t * c * w / 2, h + .04 + (1 - t ** 2) * w * .16], thin(.03), 4, "@cap"))
        t = np.linspace(-1, 1, 11)
        p.append(line(np.c_[t * l / 2 + lean(h), 0 * t, h + .04 + (1 - t ** 2) * w * .16], thin(.03), 4, "@cap"))
    if stays is not None:
        z = (zb if black else h) - .9
        for q in stays:
            v = np.asarray(q, float)
            a = math.atan2(v[1] / w, (v[0] - lean(z)) / l)
            p.append(bars([r3(a, z, .05)], [v], thin(.02), 3, "@tar"))
    p = join(p)
    p.at["soot"] = np.clip((p.v[:, 2] - (h - 1.8)) / 1.8, 0, 1) ** 2 * (.75 if not black else .3)
    return p


def pole(h=10.0, r0=.3, r1=.15, seg=10, mat="@mast", truck=True, bands=()):
    """tapering mast or pole with truck and hoops [heights]"""
    p = [spin([(r0, 0), (r0 * .97, h * .4), (r1, h)] + ([(r1 * 1.9, h), (r1 * 1.9, h + .08), (0, h + .12)] if truck else [(0, h)]), seg, mat, crease=30)]
    for z in bands:
        r = np.interp(z, [0, h * .4, h], [r0, r0 * .97, r1])
        p.append(spin([(r, z - .08), (r * 1.14, z - .07), (r * 1.14, z + .07), (r, z + .08)], seg, mat))
    return join(p)


def leg(a, b, r=.3, r2=None, mat="@mast", seg=12):
    """strut between two points"""
    return bars([a], [b], r, seg, mat, r2 or r)


def yard(w=12.0, r=.12, x=0.0, z=0.0, mat="@mast", lifts=1.2, foot=True, halyards=4, rope="@tar", down=None):
    """yard across the ship with lifts, footrope and signal halyards going down to z = down"""
    t = np.linspace(-1, 1, 9)
    p = [line(np.c_[0 * t + x + .25, t * w / 2, 0 * t + z], np.interp(np.abs(t), [0, .4, 1], [r, r * .95, r * .45]), 8, mat, caps=True), bx(.35, .3, .3, .04, mat, (x + .1, 0, z - .15))]
    q = thin(.012)
    if lifts:
        p += [bars([[x, 0, z + lifts]] * 2, [[x + .25, w * .46, z + r]] + [[x + .25, -w * .46, z + r]], q, 3, rope)]
    if foot:
        for d in (1, -1):
            p.append(line(sag((x + .3, d * .3, z - .1), (x + .3, d * w * .46, z), .7, 7), q, 3, rope))
    if halyards and down is not None:
        y = np.linspace(.35, .92, halyards) * w / 2
        for d in (1, -1):
            p.append(bars(np.c_[0 * y + x + .25, d * y, 0 * y + z], np.c_[0 * y + x - 1.2, d * y * .45, 0 * y + down], q * .8, 3, rope))
    return join(p)


def tripod(h=22.0, r=.55, spread=(7.0, 6.0), top=1.0, forward=False, mat="@mast", rungs=True, r_leg=None, braces=()):
    """vertical pole with two struts. spread: (metres fore or aft, half breadth) of the feet; top: half breadth where they meet; braces: heights of cross bars"""
    s = 1 if forward else -1
    rl = r_leg or r * .8
    a = [np.array([s * spread[0], d * spread[1], 0]) for d in (1, -1)]
    b = [np.array([s * r * .8, d * min(r * .8, top), h * .96]) for d in (1, -1)]
    p = [spin([(r, 0), (r * .92, h), (0, h)], 14, mat)] + [leg(q, t, rl, rl * .8, mat) for q, t in zip(a, b)]
    for z in braces:
        t = z / (h * .96)
        u = [q + (e - q) * t for q, e in zip(a, b)]
        p += [bars([u[0], u[0], u[1]], [u[1], [0, 0, z], [0, 0, z]], rl * .4, 6, mat)]
    if rungs:
        p.append(ladder(h * .92).rot("z", 0 if not forward else 180).move(r * .95 * (1 if not forward else -1), 0, .3))
    return join(p)


def cagemast(h=30.0, r0=4.4, r1=2.0, n=16, rings=9, mat="@mast", twist=105):
    """American lattice mast: two sets of straight tubes crossing on a waisted surface"""
    a = np.arange(n) * 2 * np.pi / n
    A = np.c_[np.cos(a) * r0, np.sin(a) * r0, 0 * a]
    p = []
    for s in (1, -1):
        b = a + s * math.radians(twist)
        p.append(bars(A, np.c_[np.cos(b) * r1, np.sin(b) * r1, 0 * b + h], thin(.045), 4, mat))
    for z in np.linspace(h * .06, h, rings):
        u = z / h
        c = math.radians(twist)
        r = np.hypot((1 - u) * r0 + u * r1 * math.cos(c), u * r1 * math.sin(c))
        p.append(torus(r + .03, thin(.05), mat, 24, 4).move(0, 0, z))
    return join(p)


def girder(a, b, w=1.0, n=8, r=.05, legs=4, mat="@mast", w2=None):
    """lattice tower or boom between two points: legs with zigzag bracing"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    w2 = w2 or w
    t = np.linspace(0, 1, n + 1)
    an = np.arange(legs) * 2 * np.pi / legs + np.pi / legs
    s = (w + (w2 - w) * t) / 2 / math.cos(math.pi / legs)
    P = np.stack([np.repeat((t * L)[:, None], legs, 1), np.outer(s, np.cos(an)), np.outer(s, np.sin(an))], -1)
    r = thin(r)
    p = [bars(P[0], P[-1], r, 4, mat)]
    for i in range(legs):
        j = (i + 1) % legs
        p += [bars(P[:-1, i], P[1:, j], r * .6, 3, mat), bars(P[1:-1, i], P[1:-1, j], r * .6, 3, mat)]
    return join(p).aim(a, b)


def top(r=1.8, h=1.2, roof=0.0, mat="@upper", n=24, windows=True, brackets=.8, k=2.0):
    """round (k 2) or square (k 6) fighting or control top: floor, screen, brackets; roof: height of a roof above the screen (0 = open)"""
    o = oval(r, n=n, k=k)
    p = [platform(o, 0, .1, mat, "@roof", None, brackets, (0, 0)), bulwark(o, 0, h, mat)]
    if roof:
        a = np.arange(6) * np.pi / 3 + .3
        q = inset(o, -.12)
        p += [bars(np.c_[np.cos(a) * r * .95, np.sin(a) * r * .95, 0 * a + h], np.c_[np.cos(a) * r * .95, np.sin(a) * r * .95, 0 * a + h + roof], .05, 4, mat), shell([np.c_[q, 0 * q[:, 0] + h + roof], np.c_[q, 0 * q[:, 0] + h + roof + .07], np.c_[inset(o, .3), 0 * q[:, 0] + h + roof + .2]], mat, "@roof", mat)]
        if windows:
            p.append(shell([np.c_[inset(o, .1), 0 * o[:, 0] + h], np.c_[inset(o, .1), 0 * o[:, 0] + h + roof]], "@glass"))
    return join(p)


def lights(d=.9, h=1.3, yaw=0, elev=12, mat="@upper", shutters=False):
    """searchlight on its pedestal, d: diameter of the drum"""
    r = d / 2
    a = [spin([(0, -r * 1.0), (r * .62, -r * .92), (r * .95, -r * .6), (r, -r * .5), (r, r * .75), (r * 1.06, r * .75), (r * 1.06, r * .92), (r * .97, r * .92), (r * .95, r * .8)], 18, mat, "x"), face(np.c_[oval(r * .96, n=18), np.zeros(18)], "@lamp").xf(_WALL).move(r * .8),
         bx(r * .5, r * .35, r * .3, .02, mat, (-r * .1, 0, r * .95))]
    if shutters:
        a += [bx(.03, 2 * r * math.sqrt(max(0, 1 - (z / r) ** 2)), r * .16, 0, mat, (r * .9, 0, z)) for z in np.linspace(-.75, .65, 6) * r]
    y = [bars([[0, s * r * 1.12, -r * .1]], [[0, s * r * 1.12, -r * 1.3]], r * .1, 6, mat, r * .14, caps=True) for s in (1, -1)] + [bx(r * .5, r * 2.5, r * .16, .02, mat, (0, 0, -r * 1.42))]
    p = join(a).rot("y", -elev) + join(y)
    return join([p.move(0, 0, h), spin([(r * .9, 0), (r * .9, .06), (r * .35, .12), (r * .3, h - r * 1.4)], 12, mat)]).rot("z", yaw)


def director(kind="mk37", mat="@gun", roof="@roof"):
    """gun director or control tower without its radar: mk37 (American, 5 inch), dct (British), hacs (round), krupp (German dome tower), ijn (boxy with long range finder), rf (range finder of 4 m on a stand)"""
    if kind == "mk37":
        o = [(1.75, 0), (1.75, 1.05), (1.15, 1.6), (-1.2, 1.6), (-1.75, 1.15), (-1.75, 0)]
        p = [spin([(1.45, 0), (1.45, .5)], 24, mat), solidhouse(sym(o), 2.1, .45, mat, roof, lean=lambda n: np.where(n[:, 0] > .5, .35, .05)), bx(.75, 4.9, .62, .14, mat, (-.35, 0, 1.15))]
        p += [bx(.85, .5, .75, .1, mat, (-.35, s * 2.3, 1.08)) + cyl(.17, .05, 10, "@lamp", "x").move(.07, s * 2.3, 1.45) for s in (1, -1)]
        p += [bx(.35, .5, .3, .04, mat, (.8, s * .75, 2.5)) + bx(.03, .3, .12, 0, "@glass", (.98, s * .75, 2.6)) for s in (1, -1)]
        p += [ladder(1.7).xf(spot(-.5, 1.6, .5, 90)), rail(lift(rrect(1.6, 2.2, .1, 1, -.7), 2.55), .7, 2, .9, True)]
    elif kind == "dct":
        o = [(2.4, 0), (2.4, 1.1), (1.7, 1.55), (-1.6, 1.55), (-2.0, 1.1), (-2.0, 0)]
        p = [spin([(1.35, 0), (1.35, .4)], 24, mat), solidhouse(sym(o), 2.2, .35, mat, roof, lean=.12), bx(.7, 4.8, .6, .12, mat, (-.9, 0, 1.2))] + [cyl(.17, .06, 10, "@lamp", "x").move(-.55, s * 2.2, 1.5) for s in (1, -1)]
        p += [many(window(.55, .26, mat), walls(sym(o), 1.75, 1.0, .5, "front")), bx(.7, .7, .3, .05, mat, (.6, 0, 2.5))]
    elif kind == "hacs":
        p = [tub(1.6, 1.25), spin([(.9, 0), (.9, 1.0), (.6, 1.15)], 16, mat), bx(.4, 3.7, .4, .08, mat, (0, 0, 1.2))] + [cyl(.14, .05, 10, "@lamp", "x").move(.2, s * 1.7, 1.4) for s in (1, -1)]
    elif kind == "krupp":
        p = [spin([(1.6, 0), (1.6, 1.5), (1.5, 1.9), (1.05, 2.25), (.4, 2.42), (0, 2.45)], 28, mat, crease=34), bx(.75, 5.6, .7, .14, mat, (0, 0, .95))] + [bx(.85, .5, .85, .1, mat, (0, s * 2.6, .88)) + cyl(.18, .05, 10, "@lamp", "x").move(.42, s * 2.6, 1.3) for s in (1, -1)]
    elif kind == "ijn":
        p = [spin([(1.3, 0), (1.3, 1.0)], 24, mat), solidhouse(rrect(2.8, 2.6, .4, 3), 1.5, 1.0, mat, roof), bx(.7, 7.2, .7, .14, mat, (.3, 0, 1.3))] + [bx(.8, .5, .85, .1, mat, (.3, s * 3.4, 1.22)) + cyl(.18, .05, 10, "@lamp", "x").move(.7, s * 3.4, 1.65) for s in (1, -1)]
        p += [many(window(.5, .24, mat), walls(rrect(2.8, 2.6, .4, 3), 2.2, .75, .4, "front"))]
    else:
        p = [pedestal(1.0, .25, mat), bx(.35, 4.0, .35, .08, mat, (0, 0, 1.0))] + [cyl(.12, .05, 10, "@lamp", "x").move(.17, s * 1.85, 1.18) for s in (1, -1)] + [bx(.5, .5, .5, .06, mat, (-.3, 0, .95))]
    return join(p)


def radar(kind="truss", w=5.0, h=1.6, mat="@mast"):
    """aerials that can turn (origin at the turning axis, looking to +X): truss (curved lattice, SPS-10 or SK style), mattress (flat bedspring), dish, bar (navigation radar), cheese, yagi, dome, lantern"""
    r = thin(.03)
    if kind == "truss":
        y = np.linspace(-w / 2, w / 2, 13)
        x = lambda y, q: .10 * w * (np.abs(y) / (w / 2)) ** 2 * 1.4 + q * h * .5
        zs = np.linspace(-h / 2, h / 2, 5)
        f = lambda y, z: np.c_[x(y, (z / (h / 2)) ** 2 * .25), y, 0 * y + z + h * .75]
        p = [line(f(y, z), r * (1.3 if i in (0, 4) else .8), 4, mat) for i, z in enumerate(zs)]
        p += [line(np.array([f(np.array([a]), z)[0] for z in zs]), r * (1.2 if i in (0, 12) else .8), 4, mat) for i, a in enumerate(y)]
        p += [bars([[-.5, s * w * .16, h * .35], [-.5, s * w * .16, h * .35], [-.5, s * w * .16, h * .35]], [f(np.array([s * w * .3]), -h / 2)[0], f(np.array([s * w * .22]), h / 2)[0], [-.2, s * .1, 0]], r * 1.3, 4, mat) for s in (1, -1)]
        p += [bars([[-.5, w * .16, h * .35]], [[-.5, -w * .16, h * .35]], r * 1.3, 4, mat), bars([[0, 0, .1]], [[w * .30, 0, h * .55]], r * 1.6, 5, mat), bx(.22, .5, .3, .04, mat, (w * .30, 0, h * .45)), spin([(.3, -.25), (.3, .2), (.15, .3)], 12, mat)]
        g = [np.array([f(y, z) for z in (zs[0], zs[-1])])]
    elif kind == "mattress":
        y, z = np.linspace(-w / 2, w / 2, max(4, int(w / .5) + 1)), np.linspace(0, h, max(3, int(h / .5) + 1)) + .35
        p = [bars(np.c_[0 * y, y, 0 * y + z[0]], np.c_[0 * y, y, 0 * y + z[-1]], r, 4, mat), bars(np.c_[0 * z, 0 * z - w / 2, z], np.c_[0 * z, 0 * z + w / 2, z], r, 4, mat)]
        Y, Z = [a.ravel() for a in np.meshgrid((y[1:] + y[:-1]) / 2, (z[1:] + z[:-1]) / 2)]
        p += [bars(np.c_[0 * Y + .28, Y - .19, Z], np.c_[0 * Y + .28, Y + .19, Z], r * .9, 3, mat), bars(np.c_[0 * Y, Y, Z], np.c_[0 * Y + .28, Y, Z], r * .7, 3, mat)]
        p += [bars([[-.35, 0, 0]] * 4, [[0, s * w * .3, z[0] + h * q] for s in (1, -1) for q in (.1, .8)], r * 1.3, 4, mat), spin([(.25, -.3), (.25, .1), (.12, .5)], 10, mat).move(-.3, 0, 0)]
    elif kind == "dish":
        t = np.linspace(0, 1, 7)
        R = w / 2
        p = [spin(np.c_[t * R, t ** 2 * R * .42], 22, mat, "x", 60), spin(np.c_[t[::-1] * R, t[::-1] ** 2 * R * .42 - .05], 22, mat, "x", 60), torus(R, r * 1.2, mat, 22, 5).rot("y", 90).move(R * .42 - .02, 0, 0)]
        p += [bars([[R * .4, math.cos(a) * R * .95, math.sin(a) * R * .95] for a in (.5, 2.6, 4.7)], [[R * .95, 0, 0]] * 3, r * .8, 4, mat), spin([(0, R * .88), (.11, R * .9), (.11, R * 1.05), (0, R * 1.06)], 8, mat, "x"), bx(.5, .5, .5, .08, mat, (-.3, 0, -.25)), bars([[-.3, 0, -.1]], [[-.35, 0, -R * 1.0 - .2]], .14, 8, mat)]
    elif kind == "bar":
        p = [bx(.28, w, .22, .05, mat, (0, 0, .35)), bx(.4, .4, .35, .06, mat), bx(.12, w * .96, .12, .02, "@white", (.12, 0, .4))]
    elif kind == "cheese":
        a = np.linspace(-1.2, 1.2, 13)
        o = np.concatenate([np.c_[-np.cos(a) * w * .42 + w * .3, np.sin(a) * w * .54]])
        p = [shell([np.c_[o[::-1], 0 * o[:, 0] + .4], np.c_[o[::-1], 0 * o[:, 0] + .4 + h]], mat, mat, mat), bx(.06, w * .9, h * .7, 0, "@dark", (w * .15, 0, .4 + h * .15)), spin([(.2, 0), (.2, .4)], 10, mat)]
    elif kind == "yagi":
        p = [bars([[0, 0, .4]], [[w, 0, .4]], r * 1.4, 4, mat)] + [bars([[w * (i + .5) / 7, -h / 2 * (1 - i * .05), .4]], [[w * (i + .5) / 7, h / 2 * (1 - i * .05), .4]], r, 3, mat) for i in range(7)] + [bars([[0, 0, 0]], [[0, 0, .45]], r * 2, 6, mat)]
    elif kind == "dome":
        p = [spin(np.concatenate([[(w * .36, 0)], np.c_[np.sin(np.linspace(2.4, 0, 14)) * w / 2, w * .37 - np.cos(np.linspace(2.4, 0, 14)) * -w / 2]]), 28, mat, crease=60)]
    else:
        p = [spin([(w * .45, 0), (w * .5, .05), (w * .5, h * .06)], 20, mat), spin([(w * .46, h * .06), (w * .46, h * .94)], 20, "@glass"), spin([(w * .5, h * .94), (w * .5, h), (0, h * 1.12)], 20, mat), many(bx(.05, .05, h * .9, 0, mat), walls(oval(w * .47, n=16), h * .05, 9, 0, n=10))]
    return join(p)


def boat(L=9.0, B=None, H=None, stern="transom", cover=True, hull="@boat", inside="@wood", trim=None, cabin=False, oars=True, n=12):
    """ship's boat with its keel on z = 0, bow to +X. stern: transom or sharp (whaler, lifeboat); cover: canvas over the top; cabin: motor or steam launch; trim: role of the rubbing strake"""
    B, H = B or L * .24 + .15, H or L * .07 + .45
    s = np.linspace(0, 1, n)
    ps = _plan(s, (.5, 2.0, .7, .62 if stern == "transom" else .02), (.55, 2.0, .8, .01))
    zs, zk = H * (1 + .30 * (2 * s - 1) ** 2), H * (.35 * np.clip(s - .84, 0, 1) ** 1.5 * 12 + (.0 if stern == "transom" else .35 * np.clip(.16 - s, 0, 1) ** 1.5 * 12))
    x = (s - .5) * L
    a = np.linspace(0, np.pi / 2, 5)

    def side(g, up=1.0):
        Y = (B / 2 * ps - g)[None].clip(.012) * (np.sin(a) ** .62)[:, None]
        Z = zk + g + (zs * up - zk - g) * (1 - np.cos(a) ** 1.0)[:, None] ** .95
        return np.stack([np.repeat(x[None], 5, 0) * (1 + .03 * (Z / H - 1)), Y, Z], -1)
    o, i = side(0), side(.05)
    p = [grid(o[:, ::-1], mat=hull), grid(i, mat=inside), grid(np.stack([i[-1], (i[-1] + o[-1]) / 2 + (0, 0, .025), o[-1]])[:, ::-1][:, ::-1], mat=trim or inside, flip=False)]
    p = [join(p).both()]
    for c in (0, -1):
        e = o[:, c]
        q = np.concatenate([e, e[::-1] * (1, -1, 1)])
        p.append(Part(q, [tuple(range(len(q))) if c == -1 else tuple(range(len(q)))[::-1]], mat=hull, smooth=False))
    k = np.c_[x, 0 * x, zk - .02]
    p.append(sweep(np.concatenate([k, [[L * .5 * 1.01, 0, zs[-1] + .06]]]), rrect(.07, .12, 0), trim or hull, up=(0, 0, 1)))
    p.append(line(o[-1] + (0, .02, -.07), .035, 4, trim or inside).both())
    if cover:
        r = np.linspace(-1, 1, 7)
        w = B / 2 * ps + .04
        G = np.stack([np.stack([x, r_ * w, zs + .05 + (.16 + .10 * B) * (1 - abs(r_) ** 1.5) * np.minimum(1, ps * 1.5) + .02 * np.sin(np.arange(n) * 1.9) * (1 - abs(r_))], -1) for r_ in r])
        E = lambda j: G[j] - (0, .01 * r[j], .16)
        p.append(grid(np.concatenate([[E(0)], G, [E(-1)]]), mat="@canvas"))
        for c, o_ in ((0, -1), (-1, 1)):                        # canvas ends
            e = np.concatenate([[E(0)[c]], G[:, c], [E(-1)[c]]])
            p.append(Part(e, [tuple(range(len(e)))[::o_]], mat="@canvas", smooth=False))
        p.append(bars(E(0)[1::3] * (1, 1, 1), np.c_[x[1::3], 0 * x[1::3] - .1, zk[1::3] + .1], .014, 3, "@rope") + bars(E(-1)[1::3], np.c_[x[1::3], 0 * x[1::3] + .1, zk[1::3] + .1], .014, 3, "@rope"))
    else:
        for u in np.linspace(.24, .8, max(3, int(L / 1.4))):
            w = np.interp(u, s, B / 2 * ps) - .05
            p.append(bx(.24, 2 * w, .05, .01, inside, ((u - .5) * L, 0, H * .68)))
        p.append(bx(L * .6, B * .45, .03, 0, inside, (-L * .02, 0, H * .22)))
        if oars:
            p += [bars([[-L * .33, y, H * .78]], [[L * .34, y * .8, H * .8]], .035, 5, "@spar") for y in (.25, .38, -.25, -.38)]
    if cabin:
        p += [solidhouse(rrect(L * .30, B * .72, .2, 2, -L * .02), .95, H * .85, hull, "@roof", .05), many(window(.42, .32, hull), walls(rrect(L * .30, B * .72, .2, 2, -L * .02), H * .85 + .58, .6, .3)), spin([(.13, H), (.13, H + 1.5), (.16, H + 1.5)], 8, "@funnel").move(L * .2, 0, 0)]
    return join(p)


def cradle(L=9.0, B=2.2, mat="@upper"):
    """chocks for a boat on deck; the boat's keel then sits at z = .25"""
    a = np.linspace(-.9, .9, 7)
    o = np.concatenate([np.c_[np.sin(a) * B * .42, .32 - np.cos(a) * .32 + .22 + .25 * np.abs(np.sin(a))], [(B * .30, 0), (-B * .30, 0)]])
    return join([plate(o, .14, mat, plane="yz").move(d * L * .27, 0, 0) for d in (1, -1)])


def davit(h=4.0, reach=2.0, r=.09, kind="radial", mat="@upper"):
    """boat davit at the origin leaning out to +Y. kinds: radial (goose-neck), quadrant (Welin style), crescent"""
    if kind == "quadrant":
        a = np.linspace(-.2, 1.25, 9)
        P = np.stack([0 * a, -.6 + np.sin(a) * (reach + .6) * .75 + a * .2, h * .12 + (1 - np.cos(a)) * 0 + np.interp(a, [-.2, 1.25], [0, h * .95])], 1)
        return join([sweep(P, rrect(.10, .26, .02, 1), mat, up=(1, 0, 0)), bx(.3, 1.5, .5, .05, mat, (0, -.3, 0))])
    if kind == "crescent":
        a = np.linspace(-1.2, 1.2, 9)
        P = np.stack([0 * a, reach * .5 + np.sin(a) * h * .3 + (a + 1.2) * reach * .12, h * .5 + a / 1.2 * h * .5 + .1], 1)
        P[:, 1] = reach * .1 - np.cos(a) * h * .22 + h * .22 * np.cos(1.2) + (a + 1.2) / 2.4 * reach
        return join([sweep(P, rrect(.08, .2, .02, 1), mat, up=(1, 0, 0), scale=1.2 - .3 * np.abs(a)), bx(.3, .8, .3, .04, mat, (0, .1, 0))])
    a = np.linspace(0, np.pi * .62, 8)
    R = reach * .75
    P = np.concatenate([[(0, 0, 0), (0, 0, h - R * .95)], np.stack([0 * a, R - np.cos(a) * R, h - R * .95 + np.sin(a) * R * .95], 1)[1:]])
    P[-1, 1] = reach
    return join([line(P, [r] * 2 + [r * .95, r * .9, r * .85, r * .8, r * .7, r * .62, r * .55], 8, mat, caps=True), spin([(r * 2.2, 0), (r * 2.2, .12), (r * 1.3, .2), (r * 1.3, .5)], 10, mat), ball(r, mat, 8).move(P[-1])])


def boat_out(L=8.5, h=4.2, reach=2.2, kind="radial", drop=1.6, swung=True, **kw):
    """boat hanging in a pair of davits over the port side: the davits stand on the origin line, the boat hangs outside (swung) or stands inboard on chocks"""
    b = boat(L, **kw)
    H = L * .07 + .45
    z = h - drop - H
    x = L * .36
    y = reach if swung else -reach * .2
    p = [davit(h, reach, kind=kind).move(d * x, 0, 0) for d in (1, -1)] + [b.move(0, y, z)]
    for d in (1, -1):
        e = np.array([d * x, reach, h - (.95 * .75 * reach * .35 if kind == "radial" else 0)])
        f = np.array([d * x, y, z + H * 1.05])
        p += [bars([e - (0, .05, .1), e + (0, .05, -.1)], [f, f], thin(.018), 3, "@rope"), bx(.16, .12, .24, .03, "@wood", e - (0, 0, .35)), bx(.16, .12, .24, .03, "@wood", f)]
        p.append(bars([e], [[d * x * .1, 0 if swung else .0, h * .45]], thin(.014), 3, "@rope"))
    return join(p)


def crane(h=6.0, reach=9.0, elev=25, yaw=0, r=.35, mat="@upper", lattice=True, hook=None):
    """deck crane or boat derrick: post, boom, tackle and hook"""
    e = np.array([reach * math.cos(math.radians(elev)), 0, h * .35 + reach * math.sin(math.radians(elev))])
    a = np.array([.2, 0, h * .35])
    p = [spin([(r * 1.7, 0), (r * 1.7, .2), (r, .35), (r * .8, h), (0, h)], 14, mat), girder(a, e, r * 1.5, 9, .04, 4, mat, r * .6) if lattice else bars([a], [e], r * .6, 8, mat, r * .35, caps=True)]
    p += [bars([[0, s * .1, h - .1] for s in (1, -1)], [e + (0, s * .1, .1) for s in (1, -1)], thin(.02), 3, "@tar"), bx(1.0, .9, .9, .08, mat, (-.6, 0, .25))]
    d = hook if hook is not None else (e[2] - .5) * .45
    p += [bars([e + (0, s * .06, 0) for s in (1, -1)], [e + (0, s * .06, -d) for s in (1, -1)], thin(.015), 3, "@tar"), bx(.22, .16, .35, .04, "@dark", e - (0, 0, d + .3)), torus(.12, .035, "@dark", 8, 4).rot("x", 90).move(e - (0, 0, d + .42))]
    return join(p).rot("z", yaw)


def float_raft(l=3.0, w=1.6, r=.24, mat="@boat", net=True):
    """Carley float lying flat: tube with grating"""
    o = rrect(l - 2 * r, w - 2 * r, w * .32, 4)
    p = [tube(np.c_[o, np.full(len(o), r)], r, 8, mat, closed=True, up=(0, 0, 1))]
    if net:
        x, y = np.linspace(-l * .36, l * .36, 9), np.linspace(-w * .28, w * .28, 4)
        p += [bars(np.c_[x, 0 * x - w * .34, 0 * x + r * .5], np.c_[x, 0 * x + w * .34, 0 * x + r * .5], .035, 3, "@wood"), bars(np.c_[0 * y - l * .42, y, 0 * y + r * .6], np.c_[0 * y + l * .42, y, 0 * y + r * .6], .03, 3, "@wood")]
        q = np.linspace(0, len(o), 9)[:-1].astype(int)
        p.append(many(torus(r * 1.08, .03, "@rope", 8, 3).rot("y", 90), frames4(np.c_[o[q], np.full(8, r)], np.c_[np.roll(o, -1, 0)[q] - np.roll(o, 1, 0)[q], np.zeros(8)])))
    return join(p)


def raft_can(l=1.5, r=.35, n=1, mat="@white"):
    """inflatable life raft canisters in their cradle (after 1955), axis along X"""
    p = [spin([(0, -l / 2), (r * .8, -l / 2), (r, -l / 2 + .08), (r, l / 2 - .08), (r * .8, l / 2), (0, l / 2)], 12, mat, "x").move(0, (i - (n - 1) / 2) * r * 2.2, r + .15) for i in range(n)]
    return join(p + [bx(.08, r * 2.2 * n, .2, .01, "@upper", (d * l * .3, 0, 0)) for d in (1, -1)])


def flag(picture, w=3.6, h=1.8, wave=.12, sag_=.12, n=(22, 8)):
    """flag with folds flying to -X from its upper hoist corner at the origin; picture: file in art/ or a role such as @red"""
    u, v = np.meshgrid(np.linspace(0, 1, n[0]), np.linspace(1, 0, n[1]))
    x = -u * w * (1 - .06 * wave / .12)
    y = np.sin(u * 9.5 + v * 1.2) * wave * w * .35 * u ** .7 + np.sin(u * 4 + 1 + v) * wave * w * .3 * u
    z = (v - 1) * h * (1 - .04 * u) - sag_ * w * u ** 1.6 + np.sin(u * 7 + v * 2) * .02 * w * u
    m = picture if picture[0] == "@" or " " in picture else "picture file=%s bumpy=.05 dirt=0" % picture
    P = np.stack([x, y, z], -1)
    a = grid(P, uv=np.stack([u, v], -1), mat=m, flip=False)
    b = grid(P + (0, .012, 0), uv=np.stack([u, v], -1), mat=m, flip=True)
    return a + b


# strokes of letters on a field 0..1 wide and 0..1 high; a number starts an arc: (centre x, y, radius x, y, from, to degrees)
_A = lambda x, y, rx, ry, a, b, n=9: [(x + rx * math.cos(t), y + ry * math.sin(t)) for t in np.radians(np.linspace(a, b, n))]
GLYPHS = {"0": [_A(.5, .5, .42, .5, 90, 450, 19)], "1": [[(.5, 0), (.5, 1)]], "2": [_A(.5, .7, .42, .3, 160, -30) + [(.08, 0), (.95, 0)]], "3": [_A(.48, .74, .40, .26, 150, -90) + _A(.48, .24, .44, .26, 80, -150)[1:]], "4": [[(.72, 0), (.72, 1), (.05, .28), (.98, .28)]],
          "5": [[(.88, 1), (.18, 1), (.12, .56)] + _A(.48, .31, .42, .31, 125, -145)], "6": [_A(.5, .3, .42, .3, 0, 360, 17), [(.08, .32)] + _A(.52, .6, .44, .4, 175, 45, 6)], "7": [[(.05, 1), (.95, 1), (.35, 0)]], "8": [_A(.5, .74, .36, .26, -90, 270, 15), _A(.5, .25, .43, .25, 90, 450, 15)], "9": [_A(.5, .7, .42, .3, 0, 360, 17), [(.92, .68)] + _A(.48, .4, .44, .4, -5, -135, 6)],
          "A": [[(0, 0), (.5, 1), (1, 0)], [(.2, .33), (.8, .33)]], "B": [[(.1, 0), (.1, 1)], [(.1, 1)] + _A(.5, .77, .38, .23, 90, -90) + [(.1, .54)], [(.5, .54)] + _A(.52, .27, .42, .27, 90, -90) + [(.1, 0)]], "C": [_A(.52, .5, .46, .5, 50, 310, 13)], "D": [[(.1, 0), (.1, 1), (.4, 1)] + _A(.4, .5, .52, .5, 80, -80) + [(.4, 0), (.1, 0)]],
          "E": [[(.95, 1), (.1, 1), (.1, 0), (.95, 0)], [(.1, .52), (.8, .52)]], "F": [[(.95, 1), (.1, 1), (.1, 0)], [(.1, .52), (.8, .52)]], "G": [_A(.52, .5, .46, .5, 50, 330, 13) + [(.95, .45), (.55, .45)]], "H": [[(.08, 0), (.08, 1)], [(.92, 0), (.92, 1)], [(.08, .52), (.92, .52)]], "I": [[(.5, 0), (.5, 1)]], "J": [[(.8, 1), (.8, .3)] + _A(.45, .3, .35, .3, 0, -170)],
          "K": [[(.1, 0), (.1, 1)], [(.95, 1), (.1, .4)], [(.35, .58), (.98, 0)]], "L": [[(.1, 1), (.1, 0), (.92, 0)]], "M": [[(.02, 0), (.05, 1), (.5, .25), (.95, 1), (.98, 0)]], "N": [[(.08, 0), (.08, 1), (.92, 0), (.92, 1)]], "O": [_A(.5, .5, .47, .5, 90, 450, 19)], "P": [[(.1, 0), (.1, 1), (.5, 1)] + _A(.52, .74, .42, .26, 90, -90) + [(.1, .48)]],
          "Q": [_A(.5, .5, .47, .5, 90, 450, 19), [(.6, .25), (.98, -.05)]], "R": [[(.1, 0), (.1, 1), (.5, 1)] + _A(.52, .75, .40, .25, 90, -90) + [(.1, .5)], [(.5, .5), (.95, 0)]], "S": [_A(.5, .74, .40, .26, 30, 270) + _A(.5, .25, .43, .25, 80, -150)], "T": [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]], "U": [[(.08, 1), (.08, .35)] + _A(.5, .35, .42, .35, 180, 360) + [(.92, 1)]],
          "V": [[(0, 1), (.5, 0), (1, 1)]], "W": [[(0, 1), (.25, 0), (.5, .75), (.75, 0), (1, 1)]], "X": [[(.02, 0), (.98, 1)], [(.02, 1), (.98, 0)]], "Y": [[(0, 1), (.5, .45), (1, 1)], [(.5, .45), (.5, 0)]], "Z": [[(.05, 1), (.95, 1), (.05, 0), (.95, 0)]], "-": [[(.15, .5), (.85, .5)]], ".": [[(.42, .05), (.58, .05)]], " ": [],
          "ユ": [[(.15, .85), (.8, .85), (.68, .1)], [(0, .1), (1, .1)]], "キ": [[(.08, .72), (.92, .80)], [(.02, .38), (.98, .46)], [(.40, 1), (.62, 0)]], "カ": [[(.05, .72), (.92, .72), (.82, .05), (.62, .12)], [(.45, 1), (.40, .5), (.05, 0)]], "ゼ": [[(0, .55), (.85, .68), (.68, .42)], [(.30, .95), (.30, .08), (.88, .08)], [(.82, .98), (.88, .86)], [(.94, 1.0), (1.0, .88)]]}


def letters(text, h=1.0, w=.62, t=.17, gap=.22, step=None):
    """text as flat ribbons -> list of quads arrays (m, 4, 2) in metres, starting at 0, 0; w, t, gap: width, stroke and gap in shares of the height"""
    out, x = [], 0.0
    for c in text:
        ww = w * (.35 if c in "1I." else 1)
        for s in GLYPHS.get(c.upper(), GLYPHS.get(c, [])):
            q = np.array([(x + a * ww * h if c not in "1I." else x + ww * h / 2, b * h) for a, b in s], float)
            q = np.c_[q[:, 0], t * h / 2 + q[:, 1] * (1 - t)]
            d = np.diff(q, axis=0)
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            a, b = np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]])
            m = np.stack([-(a[:, 1] + b[:, 1]), a[:, 0] + b[:, 0]], 1)
            m = m / np.maximum((m * np.stack([-a[:, 1], a[:, 0]], 1)).sum(1, keepdims=True), .55)
            L, R = q + m * t * h / 2, q - m * t * h / 2
            for i in range(len(q) - 1):
                k = max(1, int(np.linalg.norm(q[i + 1] - q[i]) / (step or .5)))
                f = np.linspace(0, 1, k + 1)[:, None]
                l, r = L[i] + (L[i + 1] - L[i]) * f, R[i] + (R[i + 1] - R[i]) * f
                out.append(np.stack([l[:-1], r[:-1], r[1:], l[1:]], 1))
        x += (ww + gap) * h
    return (np.concatenate(out) if out else np.zeros((0, 4, 2))), x - gap * h


def lettering(hull, text, x, z, h=2.0, mat="@white", shadow=None, sides=(1, -1), out=.02, w=.62, t=.17, gap=.22, slope=0.0, centre=True):
    """hull number or name painted on the ship's side (Hull) round x at height z (lower edge). shadow: role of a drop shadow; slope: rise per metre towards the bow"""
    Q, L = letters(text, h, w, t, gap)
    p = []
    for s in sides:
        for (dx, dz), m, o in ([((.10 * h, -.07 * h), shadow, out)] if shadow else []) + [((0, 0), mat, out * 1.8)]:
            u = Q[..., 0].ravel() - (L / 2 if centre else 0) + dx
            X = x - u * s
            Z = z + Q[..., 1].ravel() + dz + slope * (X - x)
            P, _ = hull.at(X, Z, s, o)
            q = Part(P, np.arange(len(P)).reshape(-1, 4) if s < 0 else np.arange(len(P)).reshape(-1, 4), mat=m, smooth=True)
            n = q.normals()
            p.append(q if (n[:, 1] * s).mean() > 0 else q.flip())
    return join(p)


def sign(text, h=.4, mat="@white", w=.62, t=.17, gap=.22):
    """text on a wall facing +X, centred, lower edge at the origin"""
    Q, L = letters(text, h, w, t, gap)
    q = Part(np.c_[np.full(Q.size // 2, .02), Q[..., 0].ravel() - L / 2, Q[..., 1].ravel()], np.arange(Q.size // 2).reshape(-1, 4), mat=mat, smooth=False)
    return q if q.normals()[:, 0].mean() > 0 else q.flip()


def sailor(pose="stand", coat="#1d2433", legs=None, cap="#e9e6dc", skin_="#b98463", h=1.75, seed=0):
    """small crew figure. poses: stand, ease (hands behind), rail (leaning), point, haul, sit; coat None: bare (white) shirt"""
    r = np.random.default_rng(seed)
    bare = coat is None
    coat = coat or "#cfccc2"
    c, l, k, s = "plain %s rough=.9 var=.1" % coat, "plain %s rough=.9 var=.1" % (legs or ("#1d2433" if bare else coat)), "plain %s rough=.8 var=.05" % cap, "plain %s rough=.6 var=.1" % skin_
    p = []
    sw = r.uniform(-.05, .05)
    for d in (1, -1):
        kn, ft = np.array([.04, d * .10, .50]), np.array([(.0 if pose != "haul" else -.18 * d) + sw * d, d * .13, .05])
        p += [line([(0, d * .085, .93), kn, ft], [.095, .07, .055], 5, l), box(.27, .10, .09, "plain #14110f rough=.5").move(ft[0] + .06, ft[1], .045)]
        sh = np.array([0, d * .20, 1.42])
        E = dict(stand=[(.03, d * .26, 1.14), (.10, d * .22, .90)], ease=[(-.10, d * .27, 1.16), (-.16, d * .05, .98)], rail=[(.12, d * .28, 1.16), (.40, d * .24, 1.05)], point=[(.24, d * .24, 1.42), (.50, d * .22, 1.46)] if d > 0 else [(.03, d * .26, 1.14), (.12, d * .16, .94)], haul=[(.22, d * .18, 1.2), (.46, d * .06, 1.22)], sit=[(.10, d * .25, 1.16), (.30, d * .12, 1.0)])[pose]
        p += [line([sh, E[0], E[1]], [.062, .05, .042], 5, c), box(.09, .07, .07, s).move(E[1])]
    o = [(.10, .15, .90), (.11, .155, 1.0), (.10, .14, 1.12), (.12, .18, 1.32), (.10, .19, 1.42), (.055, .07, 1.50)]
    p.append(hard(np.array([np.c_[oval(a, b, 8), np.full(8, z)] for a, b, z in o]), True, c, 70))
    p += [spin([(.05, 1.48), (.052, 1.54)], 6, s), ball(.10, s, 8, (1, .8, 1.22)).move(.015, 0, 1.625)]
    p.append(spin([(.098, 1.665), (.10, 1.71), (.135, 1.715), (.13, 1.75), (0, 1.765)], 10, k, crease=60).move(-.005, 0, 0))
    q = join(p)
    if pose == "sit":
        q.v[:, 2] -= .45 * np.clip((q.v[:, 2] - .3) / .5, 0, 1)
    return q.scale(h / 1.75)


def crew(places, seed=1, **kw):
    """sailors at [(x, y, z, yaw[, pose]), ...]"""
    r = np.random.default_rng(seed)
    return join([sailor(q[4] if len(q) > 4 else r.choice(["stand", "ease", "stand", "rail"]), seed=i, h=r.uniform(1.66, 1.84), **kw).rot("z", q[3]).move(*q[:3]) for i, q in enumerate(places)])


# ================================================================ sailing rig, special hulls, more for the ship's side
def shipmast(x, z, H=46.0, r=.5, side=(8.6, 0.0), yards=(.66, .47, .29), shrouds=7, spread=.16, head="ship", rake=0.0, furled=False, booms=True, chains=None, mat="@spar", rope="@tar", band="@white", topw=.067, stays=3):
    """square-rigged mast of an ironclad with all its standing rigging -> (part, points). x, z: foot on the deck; H: deck to truck; r: radius at the deck.
    side: (half breadth, height above the deck) where the shrouds end; yards: lengths as shares of H (0 = none; up to 4 with a royal); shrouds: per side; spread: length of the row of shrouds / H;
    head: "ship" (three parts) or "barque" (fore and aft mast: lower mast and topmast only); rake: degrees aft; furled: rolled sails on the yards. points: heads and yard arms for stays and braces: lower, topmast, topgallant, truck, arm0, arm1 .. (port side)"""
    zc, zt, ztc, zx, zg = .467 * H, .361 * H, .735 * H, .695 * H, .88 * H
    o1, o2 = r * 1.45, r * 2.25
    q = thin(.02)
    p = [spin([(r * 1.35, 0), (r * 1.35, .3), (r, .5), (r, zt * .8), (r * .78, zc), (0, zc)], 16, mat), many(spin([(r * 1.0, -.09), (r * 1.07, -.08), (r * 1.07, .08), (r, .09)], 16, "@chain"), [spot(0, 0, a) for a in np.linspace(2.0, zt * .85, 6)])]
    p += [spin([(r * .62, zt - r * 2), (r * .62, zc), (r * .5, zx), (r * .42, ztc), (0, ztc)], 12, mat).move(o1, 0, 0), bx(o1 + r * 2.2, r * 2.0, r * .9, .05, mat, (o1 / 2, 0, zc - r * .5))]
    top_ = H if head == "ship" else ztc
    if head == "ship":
        p += [spin([(r * .34, zx - r), (r * .34, ztc + .5), (r * .24, zg), (r * .24, zg + .01), (r * .15, zg + .02), (r * .09, H), (r * .22, H), (r * .2, H + .12), (0, H + .16)], 10, mat).move(o2, 0, 0), bx(o1, r * 1.3, r * .6, .04, mat, (o1 + (o2 - o1) / 2, 0, ztc - r * .3))]
    w = topw * H                                                # the top: a platform on trestle trees with a rail aft
    o = np.array([(-w * .75, -w), (w * .55, -w * .95), (w * .95, -w * .5), (w * .95, w * .5), (w * .55, w * .95), (-w * .75, w)])
    p += [shell([np.c_[o, np.full(6, zt - .12)], np.c_[o, np.full(6, zt)]], mat, mat, mat), rail(np.array([(-w * .7, -w * .92, zt), (-w * .7, w * .92, zt)]), 1.1, 2, 1.0, mat=mat)]
    p += [bx(w * 1.7, .22, .35, .03, mat, (w * .1, d * r * .9, zt - .5)) for d in (1, -1)] + [bx(.22, w * 1.9, .25, .03, mat, (a, 0, zt - .36)) for a in (-w * .4, 0, w * .5)]
    p += [Part(np.array([[r * .5, d * r * .9, zt - .5], [w * .6, d * r * .9, zt - .5], [r * .5, d * r * .9, zt - w * .55]]), [(0, 1, 2), (2, 1, 0)], mat=mat, smooth=False) for d in (1, -1)]
    if head == "ship":
        p += [bx(.16, w * 1.05, .16, .02, mat, (o1 + a, 0, zx)) for a in (-.5, .45)] + [bx(1.6, .14, .18, .02, mat, (o1, d * r * .55, zx - .16)) for d in (1, -1)]
    c = side[1]
    n = shrouds
    S = np.c_[np.linspace(.3, -spread * H, n), np.full(n, side[0]), np.full(n, c)]
    A = np.array([0, r * .5, zt - .7])

    def set_(foot, up, k, r_, step=.42, lo=.10):                # shrouds with ratlines
        t = np.arange(lo, .97, step / np.linalg.norm(foot[0] - up))[:, None]
        return [bars(foot, np.repeat(up[None], len(foot), 0), r_, 3, rope), bars(foot[0] + (up - foot[0]) * t, foot[-1] + (up - foot[-1]) * t, q * .62, 3, rope)]
    L = set_(S, A, n, q * 1.35)
    L += [many(ball(.13, "@dark", 6, (.45, 1, 1)), [spot(*(S[i] + (A - S[i]) * t)) for i in range(n) for t in (.012, .075)])]
    f = np.c_[np.linspace(w * .3, -w * .6, 4), np.full(4, w * .95), np.full(4, zt)]
    L += [bars(f, np.c_[np.zeros(4), np.full(4, r * .8), np.full(4, zt - w * .95)], q, 3, rope)]
    B = np.array([o1, r * .4, zx - .2])
    L += set_(f, B, 4, q, .42, .04)
    if head == "ship":
        g = np.array([[o1 - .4, w * .5, zx + .15], [o1 + .4, w * .5, zx + .15]])
        L += [bars(g, np.repeat([[o2, .1, zg]], 2, 0), q * .8, 3, rope), bars(g, np.repeat([[o1, r * .5, zx - w * .8]], 2, 0), q * .8, 3, rope)]
    bs = np.c_[np.linspace(-spread * H * 1.06, -spread * H * 1.4, stays), np.full(stays, side[0]), np.full(stays, c)]
    heads = np.array([B + (0, 0, 1.0), [o2, .1, zg], [o2, .1, zg + (H - zg) * .55]])[[0, 1, 2][:stays] if head == "ship" else [0] * stays]
    L += [bars(bs, heads, q * .9, 3, rope)]
    if chains:                                                  # channel plank and chain plates below the shrouds
        L += [bx(spread * H * 1.5, .55, .14, .04, chains, (-spread * H * .68, side[0] - .1, c - .16)), bars(S - (0, 0, .1), S + (0, -.28, -1.5), .045, 4, "@chain")]
    p += [join(L).both()]
    P = dict(lower=(0, 0, zt - .6), topmast=(o1, 0, zx), topgallant=(o2, 0, zg), truck=(o2, 0, top_), foot=(0, 0, 0), cap=(0, 0, zc))
    for i, (len_, zy, xo) in enumerate(zip(yards, (.283 * H, .477 * H, .751 * H, .865 * H), (r * 1.25, o1 + r * .7, o2 + r * .45, o2 + r * .35))):
        if not len_:
            continue
        l, ry = len_ * H, len_ * H * .0105 + .02
        xy = xo + ry
        t = np.linspace(-1, 1, 11)
        p += [line(np.c_[0 * t + xy, t * l / 2, 0 * t + zy], ry * np.interp(np.abs(t), [0, .5, 1], [1, .9, .45]), 10, mat, caps=True), bx(r * 1.2, r * 1.3, .3, .05, "@chain", (xy - ry - r * .4, 0, zy - .15))]
        p += [many(spin([(ry * 1.0, -.07), (ry * 1.08, -.07), (ry * 1.08, .07), (ry, .07)], 10, "@chain", "y"), [spot(xy, d * l * .5 * a, zy, 0) @ np.diag([np.interp(a, [.5, 1], [.9, .45])] * 1 + [1, np.interp(a, [.5, 1], [.9, .45]), 1]) for a in (.55, .8) for d in (1, -1)])]
        if booms and i < 2:
            p += [bars([[xy + ry * 1.2, d * l * .24, zy + ry * 1.2]], [[xy + ry * 1.2, d * l * .60, zy + ry * 1.2]], ry * .42, 6, mat, ry * .25, caps=True) for d in (1, -1)]
        up = np.array([0 if i == 0 else o1 if i == 1 else o2, 0, [zc, ztc, zg, H][i]])
        for d in (1, -1):
            arm = np.array([xy, d * l * .48, zy])
            L = [bars([arm + (0, 0, ry)], [up], q * .8, 3, rope), line(sag((xy - .1, d * .6, zy - ry), arm - (0, 0, ry * .3), .9 if i < 2 else .6, 7), q * .7, 3, rope)]
            y = np.linspace(.18, .85, 5) * l / 2
            L += [bars(np.c_[0 * y + xy - .05, d * y, 0 * y + zy - ry * .8], np.c_[0 * y + xy - .1, d * y, zy - ry - .85 * 4 * (.05 + y / l * 2 * (1 - y / l * 2)) * .8], q * .55, 3, rope)]
            p += L
        if furled:
            a = np.linspace(-.93, .93, 41)
            R = ry * (1.25 + .5 * np.cos(a * np.pi / 2)) * (1 + .10 * np.sin(np.arange(41) * 2.5))
            p += [line(np.c_[0 * a + xy + ry * .3, a * l / 2, zy + ry * .8 + R * .75], R, 8, "@canvas", caps=True), many(torus(1, .10, "@rope", 9, 3).rot("x", 90), [spot(xy + ry * .2, b * l / 2, zy + ry * .6, 0, 0) @ np.diag([ry * 1.75, 1, ry * 1.7, 1]) for b in np.linspace(-.85, .85, 9)])]
        P["arm%d" % i] = (xy, l * .48, zy)
    part = join(p).rot("y", -rake).move(x, 0, z)
    R = rot("y", -rake)
    return part, {k: R @ np.asarray(v, float) + (x, 0, z) for k, v in P.items()}


def stay(a, b, r=.02, sag_=.0, mat="@tar", both=False, blocks=()):
    """rope between two points (or lists of points); both: also mirrored to starboard; blocks: shares of the length with a pulley"""
    A, B = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    A, B = np.broadcast_arrays(A, B)
    p = join([line(sag(i, j, sag_ * np.linalg.norm(i - j), 9), thin(r), 3, mat) for i, j in zip(A, B)]) if sag_ else bars(A, B, thin(r), 3, mat)
    if blocks:
        p = p + many(ball(.16, "@wood", 8, (1, .5, 1.3)), [spot(*(i + (j - i) * t)) for i, j in zip(A, B) for t in blocks])
    return p.both() if both else p


def bowsprit(x, z, l=(12, 11), steeve=20, r=.42, mat="@spar", rope="@tar", stem=None, cat=None):
    """bowsprit with jib boom, cap, dolphin striker and its stays -> (part, points cap, end). x, z: where it leaves the ship; l: lengths outside of bowsprit and jib boom; stem: (x, z) of the bobstays on the stem; cat: (x, y, z) of the shrouds at the bow"""
    d = np.array([math.cos(math.radians(steeve)), 0, math.sin(math.radians(steeve))])
    n = np.array([-d[2], 0, d[0]])
    a = np.array([x, 0, z], float)
    c = a + d * l[0]
    e = c + d * l[1]
    p = [line([a - d * 4, a, a + d * l[0] * .6, c], [r, r, r * .95, r * .75], 14, mat, caps=True), line([c - d * l[0] * .42 + n * r * 1.25, c + n * r * 1.2, e + n * r * 1.2], [r * .52, r * .5, r * .22], 10, mat, caps=True)]
    p += [bx(.35, r * 2.0, r * 3.0, .05, "@chain").move(0, 0, -r * .95).rot("y", -steeve).move(c), bx(.3, r * 1.7, r * 2.6, .05, "@chain").move(0, 0, -r * .8).rot("y", -steeve).move(c - d * l[0] * .4)]
    m = c + np.array([.1, 0, -l[0] * .30])
    p += [bars([c], [m], r * .3, 6, mat, r * .15, caps=True)]
    q = thin(.022)
    if stem is not None:
        s = np.array([stem[0], 0, stem[1]])
        p += [bars([c - d * .5, c - d * l[0] * .3, m, m], [s, s + (0, 0, .8), s + (0, 0, 1.6), e + n * r], q * 1.2, 3, rope), bars([m], [c + d * l[1] * .55 + n * r], q, 3, rope)]
    if cat is not None:
        k = np.asarray(cat, float)
        for i in (1, -1):
            p += [bars([c - d * .4, e + n * r, c + d * l[1] * .5 + n * r], [k * (1, i, 1)] * 3, q, 3, rope)]
    # netting below the jib boom
    return join(p), dict(cap=c, end=e + n * r, mid=c + d * l[1] * .5 + n * r, n=n, d=d)


def gaffs(x, z, H=36.0, boom=(12.0, 1.8), gaff=(9.0, 34), r=.16, mat="@spar", rope="@tar", head=None, furled=False):
    """spanker boom and gaff behind a mast (foot x, z) -> (part, peak of the gaff). boom: (length, height), gaff: (length, angle)"""
    a, b = np.array([x - .5, 0, z + boom[1]]), np.array([x - boom[0], 0, z + boom[1] + boom[0] * .07])
    g = np.array([x - .5, 0, z + H * .30])
    e = g + np.array([-math.cos(math.radians(gaff[1])), 0, math.sin(math.radians(gaff[1]))]) * gaff[0]
    p = [line([a, (a + b) / 2, b], [r, r, r * .7], 8, mat, caps=True), line([g, (g + e) / 2, e], [r * .9, r * .8, r * .5], 8, mat, caps=True)]
    h = np.array([x, 0, z + H * .45]) if head is None else np.asarray(head, float)
    p += [bars([h, h], [e, (g + e) / 2], thin(.018), 3, rope), stay(e, b + (0, 1.6, -boom[1]), .016, 0, rope, True), stay(b, h, .018, 0, rope)]
    if furled:
        t = np.linspace(0, 1, 15)[:, None]
        p.append(line(g + (e - g) * t - (0, 0, .25), .26 + .05 * np.sin(np.arange(15) * 2.2), 7, "@canvas", caps=True))
    return join(p), e


def raft(length=52.4, beam=12.6, depth=1.5, free=.46, point=.24, bow=2.1, stern=2.1, lower=None, mat="@hull", deck="@deck", n=26, belt=True, lap=True):
    """armoured raft of a monitor: pointed ends, vertical sides from -(depth - free) to free above the water, over a smaller lower hull.
    point: length share of the pointed ends; bow, stern: their fullness (1 straight V .. 3 round); lower: dict(length=, beam=, depth=, x=) of the hull below"""
    s = np.linspace(0, 1, n)
    s = .5 - .5 * np.cos(np.pi * s)
    y = _plan(s, (point, stern, .9, .015), (point, bow, .9, .015)) * beam / 2
    x = (s - .5) * length
    o = sym(np.c_[x, y][::-1])
    zl = free - depth
    p = [hard(np.array([np.c_[o, np.full(len(o), zl)], np.c_[o, np.full(len(o), free - .10)], np.c_[inset(o, .06), np.full(len(o), free)]]), True, mat)]
    p[0].uv = np.c_[p[0].v[p[0].lv, 0], p[0].v[p[0].lv, 2]]
    q = inset(o, .06)
    t = np.linspace(-1, 1, 7)
    X, Y = q[:n, 0], np.abs(q[:n, 1])
    p.append(grid(np.stack([np.repeat(X[:, None], 7, 1), Y[:, None] * t, np.full((n, 7), free) + .06 * (1 - t ** 2) * (Y / Y.max())[:, None]], -1), mat=deck, flip=False))
    p.append(face(np.c_[o, np.full(len(o), zl)], mat, False))
    if belt:
        P, d = walk(o, .75)
        for zz in (free - .3, free - .85):
            p.append(studs(np.c_[P, np.full(len(P), zz)], .05, mat, np.c_[d[:, 1], -d[:, 0], 0 * d[:, 0]]))
    if lower is not None:
        L, B, D, x0 = lower.get("length", length * .72), lower.get("beam", beam * .8), lower.get("depth", 2.0), lower.get("x", 0)
        a = np.linspace(0, 1, 7)
        R = []
        for t in a:
            k = 1 - .45 * t ** 2.2
            yy = _plan(s, (.3, 2, .9, .02), (.3, 2, .9, .02)) * B / 2 * k
            R.append(np.c_[sym(np.c_[(s - .5) * L * (1 - .22 * t) + x0, yy][::-1]), np.full(2 * n, zl - D * t)])
        p += [hard(np.array(R[::-1]), True, mat, 40), face(R[-1], mat, False)]
    return join(p)


def armour_house(o, h, lean=1.0, z=0.0, mat="@upper", roof="@roof", rows=2, rivet=True, plates=True, b=.06):
    """sloping casemate of an ironclad over an outline: lean metres inwards at the top (number or fn(normals)); returns the part. Use casemate_ports() for its guns"""
    p = [solidhouse(o, h, z, mat, roof, b, lean)]
    T = inset(o, lean)
    if plates:
        for t in np.linspace(0, 1, rows + 2):
            q = inset(o, (lambda n, t=t: lean(n) * t) if callable(lean) else lean * t)
            P, d = walk(np.c_[inset(q, -.005), np.full(len(q), z + .08 + (h - .16) * t)], .6)
            p.append(studs(P, .05, mat, np.c_[d[:, 1], -d[:, 0], 0 * d[:, 0]]))
    return join(p)


def casemate_ports(o, h, lean, places, z=1.2, w=.95, up=1.05, mat="@upper", r=.03, rim=.07):
    """gun ports in the sloping walls of armour_house(o, h, lean) standing at z = 0. places: [("side", x), ("fore", y), ("aft", y)], side ones for the port side.
    -> (Part with frames and dark holes, side ones also to starboard, [(x, y, z, yaw)] of all places for opengun or Ship.battery (side ones only))"""
    q = inset(o, (lambda n: lean(n) * z / h) if callable(lean) else lean * z / h)
    e = np.roll(q, -1, 0) - q
    n = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    P, G = [], []
    for kind, a in places:
        i, d = (0, 1) if kind == "side" else (1, 1 if kind == "fore" else -1)
        best = None
        for k in range(len(q)):
            u, v = q[k], q[(k + 1) % len(q)]
            if (u[i] - a) * (v[i] - a) <= 0 and u[i] != v[i]:
                x = u + (v - u) * (a - u[i]) / (v[i] - u[i])
                if best is None or x[1 - i] * d > best[0][1 - i] * d:
                    best = (x, n[k])
        x, m = best
        yaw = math.degrees(math.atan2(m[1], m[0]))
        tilt = math.degrees(math.atan2(lean(m[None])[0] if callable(lean) else lean, h))
        f = framed(rrect(w, up, r, 1), .05, rim, mat, "@hole", .025).rot("y", -tilt).rot("z", yaw).move(x[0], x[1], z)
        P.append(f)
        if kind == "side":
            P.append(f.mirror("y"))
        G.append((float(x[0]), float(x[1]), z, yaw))
    return join(P), G


def lid(w=1.0, h=1.0, t=.10, mat="@hull", straps=True, line_="@red"):
    """gun port lid closed over a port: hinge along Y at its top edge (z = h / 2), centre at the origin, outside to +X; red inside"""
    p = [bx(t, w, h, .02, mat, (t / 2 + .02, 0, -h / 2)), bx(.02, w * .94, h * .94, 0, line_, (.01, 0, -h * .47))]
    if straps:
        p += [bx(.05, .09, h * .8, .01, "@chain", (t + .03, d * w * .28, -h * .28)) for d in (1, -1)] + [torus(.07, .02, "@chain", 8, 4).rot("y", 90).move(t + .06, 0, -h * .3)]
    return join(p)


def port(w=1.0, h=1.0, rim=.07, mat="@hull"):
    """dark opening with a sill for a broadside gun, on a wall"""
    return framed(rrect(w, h, .03, 1), .05, rim, mat, "@hole", .025)


def nets(hull, x0, x1, shelf, heel, n=12, l=11.0, width=.75, r=.13, roll=.30, side=0, mat="@upper"):
    """anti-torpedo nets rolled up on a shelf along the ship's side, with their steel booms folded against the hull. shelf, heel: heights (numbers or fn(x)); l: how far aft the head of a boom lies"""
    f = lambda z, x: z(x) if callable(z) else np.full(np.shape(x), float(z))
    x = np.linspace(x0, x1, max(8, int(abs(x1 - x0) / 2.2)))
    zs = f(shelf, x)
    a, nrm = hull.at(x, zs, 1)
    out = nrm * (1, 1, 0)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    e = a + out * width
    p = [hard(np.array([a - out * .1, e, e - (0, 0, .09), a - out * .1 - (0, 0, .09)])[::-1], mat=mat, crease=30)]
    p += [Part(np.array([a[i], e[i] - out[i] * .06, a[i] - (0, 0, .6)]) - (0, 0, .08), [(0, 1, 2), (2, 1, 0)], mat=mat, smooth=False) for i in range(1, len(x) - 1)]
    k = 2
    X = np.linspace(x0, x1, len(x) * k)
    c, m = hull.at(X, f(shelf, X), 1)
    m = m * (1, 1, 0) / np.linalg.norm(m * (1, 1, 0), axis=1, keepdims=True)
    R = roll * (1 + .10 * np.sin(np.arange(len(X)) * 1.7) + .08 * np.sin(np.arange(len(X)) * .61))
    p.append(line(c + m * width * .52 + np.c_[0 * X, 0 * X, R * .85], R, 6, "@net", caps=True))
    p.append(many(torus(roll * 1.08, .035, "@dark", 7, 3).rot("y", 90), frames4((c + m * width * .52 + np.c_[0 * X, 0 * X, R * .85])[2::k + 1], np.gradient(c, axis=0)[2::k + 1])))
    h = np.linspace(max(x0, x1) - abs(x1 - x0) / max(n, 1) * .3, min(x0, x1) + l, n)
    if n:
        A, na = hull.at(h, f(heel, h), 1, .22)
        g = np.clip(h - l, min(x0, x1), max(x0, x1))
        B, nb = hull.at(g, f(shelf, g) - .3, 1, .22)
        B = B + nb * (width * .75 - .1)
        p += [bars(A, B, r, 8, mat, r * .8, caps=True), many(bx(.35, .5, .5, .05, mat, (-.2, 0, -.25)), frames4(A, na)), stay(A + (B - A) * .55, A + (B - A) * .55 + (0, 0, 1.2) - na * .1, .014, 0, "@tar")]
    q = join(p)
    return q.both() if side == 0 else q if side > 0 else q.mirror("y")


def aerials(a, b, n=4, gap=.7, drop=.02, down=None, mat="@tar"):
    """wireless aerial: n wires between two spreaders at a and b; down: point where the leads come down"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    y = (np.arange(n) - (n - 1) / 2) * gap
    r = thin(.012) * .8
    p = [line(sag(a + (0, i, 0), b + (0, i, 0), L * drop, 11), r, 3, mat) for i in y]
    if n > 1:
        p += [bars([a - (0, y[-1] + .1, 0), b - (0, y[-1] + .1, 0)], [a + (0, y[-1] + .1, 0), b + (0, y[-1] + .1, 0)], r * 2.2, 4, "@wood")]
    if down is not None:
        m = sag(a, b, L * drop, 11)[3]
        p += [bars([m + (0, i, 0) for i in y], [down] * n, r, 3, mat)]
    return join(p)


def paddlewheel(r=3.2, w=2.4, n=12, mat="@red", box=True, name=None):
    """side paddle wheel (axis along Y, outside at +Y) with its box"""
    p = []
    for y in (0, w):
        p += [torus(r * k, .06, mat, 28, 4).rot("x", 90).move(0, y, 0) for k in (.62, .95)]
        a = np.arange(n) * 2 * np.pi / n
        p.append(bars([[0, y, 0]] * n, np.c_[np.cos(a) * r, 0 * a + y, np.sin(a) * r], .06, 4, mat))
    p.append(many(bx(.5, w, .08, .01, "@wood", (0, w / 2, 0)), [spot(math.cos(t) * r * .92, 0, math.sin(t) * r * .92) @ np.block([[rot("y", -math.degrees(t) + 90), np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for t in np.arange(n) * 2 * np.pi / n]))
    return join(p)


def paddlebox(r=3.7, w=2.7, mat="@upper", z=0.0):
    """half-round box over a side wheel, its axis at the origin along Y, inner wall at y = 0"""
    a = np.linspace(-.12, np.pi + .12, 25)
    o = np.c_[np.cos(a) * r, np.sin(a) * r]
    p = [plate(np.concatenate([o]), .08, mat, plane="xz").move(0, w, 0), grid(np.stack([np.c_[o[:, 0], 0 * a - .1, o[:, 1]], np.c_[o[:, 0], 0 * a + w + .1, o[:, 1]]]), mat=mat, flip=True), grid(np.stack([np.c_[o[:, 0], 0 * a - .1, o[:, 1]], np.c_[o[:, 0], 0 * a + w + .1, o[:, 1]]]) * (.97, 1, .97), mat=mat)]
    p += [line(np.c_[o[:, 0] * k, 0 * a + w + .06, o[:, 1] * k], .06, 5, "@white") for k in (.96, .5)]
    t = np.linspace(.25, np.pi - .25, 9)
    p.append(bars(np.c_[np.cos(t) * r * .5, 0 * t + w + .05, np.sin(t) * r * .5], np.c_[np.cos(t) * r * .94, 0 * t + w + .05, np.sin(t) * r * .94], .05, 4, "@white"))
    return join(p).move(0, 0, z)


def sternwheel(r=2.8, w=6.0, n=12, mat="@red"):
    """stern paddle wheel across the ship, axis at the origin along Y"""
    return paddlewheel(r, w, n, mat).move(0, -w / 2, 0)


def cathead(hull, x, l=1.7, s=3.6, kind="wood", z=None, sides=(1, -1), mat="@hull", drop=0.4):
    """timber at the bow of an old ship with its anchor hanging free (s: length of the anchor, None: no anchor). z: height of the beam above the deck edge"""
    p = []
    for d in sides:
        zz = float(hull.zs(x)) + (.75 if z is None else z)
        q = [bx(.42, l + 1.6, .42, .05, mat, (0, (l + 1.6) / 2 - 1.6, -.2)), bx(.46, .10, .46, .03, "@gold", (0, l, -.22))]
        if s:
            q += [anchor(kind, s).rot("y", -90).rot("z", 90).move(0, l - .25, -s * 1.09 - drop), bars([[-.06, l - .25, -.1], [.06, l - .25, -.1]], [[0, l - .25, -drop - .05]] * 2, thin(.03), 4, "@rope"), bx(.2, .16, .36, .05, "@wood", (0, l - .25, -drop - .15))]
        q = join(q).rot("z", -18).move(x, float(hull.y(x, zz - .6)), zz)
        p.append(q if d > 0 else q.mirror("y"))
    return join(p)


def gallery(hull, x0, z, h=1.7, step=1.45, out=.14, win=(.62, 1.0), mat="@hull", trim="@gold", frame_="@white", rows=1, gap=2.3, skip=0):
    """stern windows and quarter galleries of an old ship: a band round the stern from x0 on both sides, its middle at height z, with ledges, pilasters and sash windows. rows: storeys, gap metres apart (the upper first)"""
    p = []
    for k in range(rows):
        zz = z - k * gap
        M = hull.around(zz, x0, .6)
        L = lambda dz, o: (M @ np.array([o, 0, dz, 1.0]))[:, :3]
        f = np.clip(np.minimum(np.arange(len(M)), len(M) - 1 - np.arange(len(M))) / 2, 0, 1)[:, None]
        G = lambda dz, o: L(dz, -.05) + (L(dz, o) - L(dz, -.05)) * f
        p.append(hard(np.array([G(-h / 2, -.05), G(-h / 2, out), G(h / 2, out), G(h / 2, -.05)]), mat=mat, crease=30))
        for dz, a, b in ((-h / 2, .10, .10), (h / 2, .14, .16), (-h / 2 + .26, .03, .05)):
            p.append(hard(np.array([G(dz - b / 2, -.05), G(dz - b / 2, out + a), G(dz + b / 2, out + a), G(dz + b / 2, -.05)]), mat=trim, crease=30))
        n = max(2, int(round(np.linalg.norm(np.diff(M[:, :3, 3], axis=0), axis=1).sum() / step)))
        W = hull.around(zz + .12, x0, n=n, margin=step * .5, out=out)
        P = hull.around(zz + .12, x0, n=n + 1, margin=.12, out=out)
        w, q = win
        o = np.array([(-w / 2, -q / 2), (w / 2, -q / 2), (w / 2, q * .36), (w * .3, q * .48), (0, q / 2), (-w * .3, q * .48), (-w / 2, q * .36)])
        pane = join([framed(o, .06, .08, frame_, "@glass")] + [bx(.05, .035, q * .95, 0, frame_, (0, 0, -q / 2)), bx(.05, w * .95, .035, 0, frame_, (0, 0, -.02)), bx(.05, w * .95, .035, 0, frame_, (0, 0, q * .24)), bx(.05, w * .95, .035, 0, frame_, (0, 0, -q * .27))])
        p += [many(pane, W[skip:len(W) - skip] if skip else W), many(bx(.09, .16, h * .78, .02, trim, (0, 0, -h * .46)) + bx(.13, .24, .1, .02, trim, (0, 0, h * .26)), P)]
    return join(p)


def flourish(l=3.0, h=.7, n=3, mat="@gold", r=.045, both=False):
    """carved scrollwork on a wall (facing +X): a waving stem along Y with n rolled leaves, l long, h high, centre at the origin, running out to a point at +Y. both: mirrored to -Y too (for the middle of a stern)"""
    t = np.linspace(0, 1, 6 * n + 1)
    a = lambda u: h * .42 * (1 - .55 * u)
    stem = np.stack([0 * t + .02, t * l - (0 if both else l / 2), np.sin(t * np.pi * n) * a(t) * .55], 1)
    p = [line(stem, r * (1.5 - .9 * t), 5, mat)]
    for i in range(n):
        u = (i + .5) / n
        c = np.array([.02, u * l - (0 if both else l / 2), (-1) ** i * a(u) * .10])
        R, s = a(u) * .95, (-1) ** i
        q = np.linspace(0, 2.6 * np.pi, 15)
        g = R * (1 - q / (2.6 * np.pi) * .86)
        p.append(line(c + np.stack([0 * q, np.cos(q + 2.6) * g, s * np.sin(q + 2.6) * g], 1), r * np.linspace(.7, 1.35, 15), 5, mat))
        for k in (.8, 2.0, 3.1):
            v = np.array([0, math.cos(k + 2.6), s * math.sin(k + 2.6)])
            p.append(line([c + v * R * .8, c + v * R * 1.25 + (0, R * .2, 0), c + v * R * 1.5 + (0, R * .5, 0)], [r * 1.1, r * .9, r * .2], 4, mat))
    p = join(p).scale((.8, 1, 1))
    return p.both() if both else p


def figurehead(kind="warrior", h=3.2, mat="@white", trim="@gold", fine=.045):
    """carved figure for the stem of an old ship: stands on the origin, h high, looks to +X, leans forward and runs out below into a scroll. kinds: warrior (helmet, round shield, sword), lady, bust, lion, eagle, dragon, scroll"""
    from .sdf import Sculpt
    s = Sculpt()
    if kind in ("warrior", "lady", "bust"):
        s.ell((0, 0, .52), (.115, .17, .17), k=.03).ell((.01, 0, .36), (.10, .125, .12), k=.05)
        s.cap((0, 0, .64), (.012, 0, .75), .045, .04, k=.03).ell((.025, 0, .815), (.062, .052, .078), k=.02).ball((.088, 0, .805), .014, k=.02)
        for d in (1, -1):
            s.ball((0, d * .165, .60), .062, k=.04)
        s.cap((0, 0, .30), (-.05, 0, .04), .14, .17, k=.05).cap((-.05, 0, .04), (-.22, 0, -.20), .16, .06, k=.06)
        if kind == "warrior":
            s.ell((.01, 0, .865), (.082, .068, .05), k=.015).line([(.06, 0, .95), (-.02, 0, .985), (-.10, 0, .90), (-.12, 0, .78)], [.022, .03, .03, .02], k=.02)
            s.line([(0, -.18, .60), (.07, -.24, .50), (.20, -.17, .60)], [.05, .042, .036], k=.02).cap((.19, -.17, .52), (.23, -.17, 1.02), .014, .010, k=.01)
            s.line([(0, .18, .60), (-.01, .26, .44), (.09, .27, .40)], [.05, .042, .036], k=.02).ell((.12, .29, .42), (.035, .16, .20), k=.01).ball((.155, .29, .42), .035, k=.02)
        elif kind == "lady":
            s.ell((-.02, 0, .84), (.075, .07, .08), k=.03).line([(-.06, 0, .82), (-.09, 0, .68), (-.10, 0, .52)], [.05, .05, .02], k=.03)
            for d in (1, -1):
                s.ball((.095, d * .055, .54), .05, k=.03)
            s.line([(0, -.17, .60), (.08, -.17, .46), (.11, -.03, .52)], [.045, .036, .03], k=.02).line([(0, .17, .60), (-.05, .20, .42), (-.02, .17, .28)], [.045, .036, .03], k=.02)
        else:
            s.ell((0, 0, .84), (.08, .062, .06), k=.02)
    elif kind == "lion":
        s.ell((0, 0, .45), (.16, .15, .24), k=.05).ell((.09, 0, .72), (.13, .15, .15), k=.05).ell((.22, 0, .70), (.09, .075, .075), k=.04).cap((-.02, 0, .30), (-.22, 0, -.15), .15, .06, k=.06)
        for d in (1, -1):
            s.cap((.08, d * .12, .42), (.26, d * .12, .30), .06, .05, k=.04).ball((.05, d * .11, .85), .035, k=.02)
    elif kind == "eagle":
        s.ell((0, 0, .48), (.13, .13, .25), k=.05).cap((.03, 0, .66), (.09, 0, .80), .07, .055, k=.04).cap((.13, 0, .80), (.20, 0, .765), .026, .008, k=.02).cap((-.03, 0, .30), (-.24, 0, -.15), .12, .05, k=.05)
        for d in (1, -1):
            s.line([(-.02, d * .11, .62), (-.12, d * .20, .72), (-.36, d * .20, .52), (-.62, d * .16, .22)], [.05, .07, .07, .02], k=.03, flat=((0, 1, 0), .45))
    elif kind == "dragon":
        s.line([(-.30, 0, -.15), (-.08, 0, .10), (.02, 0, .40), (-.03, 0, .66), (.12, 0, .80)], [.10, .15, .13, .10, .09], k=.04).cap((.12, 0, .80), (.34, 0, .74), .08, .045, k=.03).cap((.14, 0, .73), (.30, 0, .65), .05, .03, k=.02).cut("cap", (.22, 0, .71), (.36, 0, .69), .018, .02, k=.01)
        for d in (1, -1):
            s.line([(.08, d * .05, .86), (-.06, d * .09, .96), (-.20, d * .10, .95)], [.026, .02, .008], k=.02).ball((.18, d * .055, .82), .02, k=.01).line([(.32, d * .03, .76), (.42, d * .10, .84), (.36, d * .16, .95)], [.012, .010, .004], k=.01)
        for i in range(7):
            s.cap((-.16 + .02 * i, 0, .12 + i * .10), (-.25 + .03 * i, 0, .17 + i * .10), .03, .008, k=.02)
    if kind != "scroll":
        p = s.mesh(h=fine, mat=mat)
        p = p.scale(h).rot("y", 14)
    else:
        q = np.linspace(0, 3.6 * np.pi, 34)
        g = .34 * h * (1 - q / (3.6 * np.pi) * .85)
        C = np.stack([-np.sin(q) * g + .02 * h, 0 * q, .62 * h + np.cos(q) * g], 1)
        p = join([line(np.concatenate([[[-.62 * h, 0, .20 * h], [-.30 * h, 0, .62 * h]], C]), np.r_[.05, .075, np.linspace(.085, .05, 34)] * h, 8, mat, caps=True), ball(.09 * h, trim, 10).move(.02 * h, 0, .62 * h)])
    return p


def helm(r=.85, wheels=2, mat="@wood", gap=.75):
    """steering wheels on a common axle along X, standing on z = 0"""
    a = np.arange(10) * np.pi / 5
    w = join([torus(r * .74, .045, mat, 20, 5).rot("y", 90), torus(r * .3, .05, mat, 12, 5).rot("y", 90), bars(np.c_[0 * a, np.cos(a) * r * .12, np.sin(a) * r * .12], np.c_[0 * a, np.cos(a) * r, np.sin(a) * r], .024, 5, mat), cyl(r * .16, .12, 10, "@brass", "x").move(-.06, 0, 0)])
    x = (np.arange(wheels) - (wheels - 1) / 2) * gap
    return join([w.move(q, 0, r + .12) for q in x] + [bars([[x[0] - .5, 0, r + .12]], [[x[-1] + .5, 0, r + .12]], .07, 8, mat)] + [bx(.16, .3, r + .3, .04, mat, (q, 0, 0)) for q in (x[0] - .42, x[-1] + .42)])


def binnacle(h=1.35, mat="@wood"):
    """compass stand with its brass hood and the two iron balls"""
    return join([spin([(.22, 0), (.22, .1), (.16, .16), (.15, h * .62), (.2, h * .68)], 12, mat), spin([(.2, h * .68), (.19, h * .8), (.12, h * .95), (0, h)], 12, "@brass")] + [ball(.11, "@black", 10).move(0, d * .32, h * .66) for d in (1, -1)] + [bars([[0, .3, h * .62]], [[0, -.3, h * .62]], .025, 4, "@brass")])


def signals(a, b, n=12, w=1.3, h=1.0, sag_=.04, colours=("#b3202a", "#e9e6da", "#1f3a7a", "#e0b030", "#1a1a1c"), seed=1, gap=.35, rope="@tar"):
    """string of signal flags between two points (dressing lines, hoists): striped, crossed and plain flags in the given colours"""
    r = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    P = sag(a, b, sag_ * np.linalg.norm(b - a), 41)
    p = [line(P, thin(.02), 3, rope)]
    Q, d = walk(P, 1, False, .8 + w, n)
    up = np.array([0, 0, 1.0]) if abs((b - a)[2]) < .8 * np.linalg.norm(b - a) else None
    m = lambda c: "linen %s" % c
    for q, e in zip(Q, d):
        c1, c2 = r.choice(len(colours), 2, replace=False)
        L, H = (e, np.array([0, 0, -1.0])) if up is not None else (np.array([-.94, .30 * r.uniform(-1, 1), -.12]), e)
        k = r.integers(0, 4)
        cuts = [0, .33, .67, 1] if k < 2 else [0, .5, 1] if k == 2 else [0, 1]
        for i, (t0, t1) in enumerate(zip(cuts, cuts[1:])):
            u, v = ((t0, t1), (0, 1)) if k == 0 else ((0, 1), (t0, t1))
            U_, V_ = np.meshgrid(np.linspace(*u, 4), np.linspace(*v, 3))
            G = q + (U_[..., None] - (.5 if up is not None else 0)) * L * w + V_[..., None] * H * h * (1 if up is not None else -1)
            G = G + np.cross(L, H) * (np.sin(U_ * 5 + q[0]) * .10 * w * (V_ if up is not None else U_))[..., None]
            g = grid(G, mat=m(colours[c1 if i % 2 == 0 else c2]))
            p += [g, g.flip()]
    return join(p)


def slidegun(cal=.178, L=3.6, kind="bl", wood=False, mat="@gun", bed="@dark"):
    """gun of the 1860s to 1880s on its slide: traversing bed with rails and rollers, iron cheeks, whole barrel -> Gun"""
    b = "@wood" if wood else bed
    q = L * .62
    s = [bx(L * 1.05, .16, .22, .03, b, (-L * .08, d * .42, .28)) for d in (1, -1)] + [bx(.18, 1.1, .2, .03, b, (x, 0, .22)) for x in (-L * .56, -L * .1, L * .38)]
    s += [cyl(.15, .1, 10, "@dark", "y").move(x, d * .55 - .05, .15) for x in (-L * .5, L * .36) for d in (1, -1)]
    c = np.array([(-q * .62, .50), (q * .30, .50), (q * .22, 1.06), (.12, 1.28), (-.14, 1.28), (-q * .30, 1.0), (-q * .58, .72)])
    s += [plate(c, .10, "@wood" if wood else mat, bevel=.02, seg=1).move(0, d * max(.30, cal * 1.65), 0) for d in (1, -1)] + [bars([[-q * .45, -.4, .66]], [[-q * .45, .4, .66]], .05, 6, b), torus(.16, .02, "@steel", 8, 4).rot("x", 90).move(-q * .4, .52, .8)]
    return Gun(join(s), [barrel(cal, L, kind, 14, mat)], [(0, 0, 1.18)])


def stern_walk(hull, x, z, h=1.1, out=.9, mat="@upper", roof=2.3, n=31):
    """admiral's gallery round the stern from x aft on both sides, floor at height z; roof: height of the awning deck (0 = none)"""
    xs = float(hull.xs(z))
    t = np.linspace(-1, 1, n)
    X = xs + (x - xs) * np.abs(t) ** 2.0
    Y = hull.y(X, z) * np.sign(t)
    Y[n // 2] = 0
    i = np.c_[X, Y]
    d = np.gradient(i, axis=0)
    m = np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    m = m * np.sign((m * (i - (x, 0))).sum(1).mean())
    o = i + m * (out * np.minimum(1, (1 - np.abs(t)) * 7))[:, None]
    f = lambda q, zz: np.c_[q, np.full(n, zz)]
    s = 1 if _area(o) > 0 else -1
    p = [hard(np.array([f(i, z - .12), f(o, z - .12), f(o, z), f(i, z)])[::s], mat=mat, crease=30), rail(f(i + (o - i) * .95, z), h, 4, .8, mat=mat)]
    if roof:
        p.append(hard(np.array([f(i, z + roof), f(o, z + roof - .12), f(o, z + roof - .06), f(i, z + roof + .08)])[::s], mat=mat, crease=30))
        k = np.arange(2, n - 2, 3)
        p.append(bars(f(i + (o - i) * .95, z)[k], f(i + (o - i) * .95, z + roof - .1)[k], .035, 4, mat))
    return join(p)


def draught_marks(hull, x, z0=-3.0, z1=2.0, step=.61, h=.3, first=20, mat="@white", sides=(1, -1)):
    """columns of draught figures at the stem or stern; first: the number at z0, then two more at every step"""
    return join([lettering(hull, "%d" % (first + 2 * i), x, z, h, mat, None, sides, .012, t=.2) for i, z in enumerate(np.arange(z0, z1, step))])
