"""Aircraft carriers, and the ship's parts they share with submarines. See GUIDE_flattop.md.
All measures are METRES of the real ship: x forward from its middle, +y to port, z up from the waterline. Ship() brings it to the game's size.
Materials keep their patterns in metres too (the attribute "rest" is stored in metres)."""
import math, zlib
import numpy as np
from .core import *
from . import mat
from .figure import Figure, rig
from .mat import rgb, shade, toward


# ---------------------------------------------------------------- fast helpers
def stamp(p, at):
    """many copies of a part. at: rows (x, y, z[, turn about z in degrees[, size]]) or 4x4 matrices"""
    M = []
    for a in at:
        a = np.asarray(a, float)
        if a.shape != (4, 4):
            m = np.eye(4)
            m[:3, 3] = a[:3]
            if len(a) > 3:
                m[:3, :3] = rot("z", a[3]) * (a[4] if len(a) > 4 else 1)
            a = m
        M.append(a)
    if not M:
        return join([])
    M = np.array(M)
    n, k, l = len(M), len(p.v), len(p.lv)
    v = np.einsum("nij,kj->nki", M[:, :3, :3], p.v) + M[:, None, :3, 3]
    return Part(v.reshape(-1, 3), lv=(p.lv[None] + np.arange(n)[:, None] * k).ravel(), fs=np.concatenate([[0], (p.fs[None, 1:] + np.arange(n)[:, None] * l).ravel()]),
                uv=np.tile(p.uv, (n, 1)), mi=np.tile(p.mi, n), mats=p.mats, smooth=np.tile(p.sm, n), at={b: np.tile(x, (n,) + (1,) * (x.ndim - 1)) for b, x in p.at.items()})


def at(pos, x=(1, 0, 0), up=(0, 0, 1)):
    """4x4 matrix that puts a part modelled along +X at pos, pointing along x"""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = frame(x, up), pos
    return m


def mirror(p):
    """the part on the other side (fast)"""
    q = p.copy()
    q.v[:, 1] *= -1
    f = np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
    r = p.fs[f] + p.fs[f + 1] - 1 - np.arange(len(p.lv))
    q.lv, q.uv = p.lv[r], p.uv[r]
    return q


def pair(p):
    return join([p, mirror(p)])


def outward(p):
    """turns all faces if the closed part is inside out"""
    t, _ = p.tris()
    a, b, c = (p.v[p.lv[t[:, i]]] for i in range(3))
    if (a * np.cross(b, c)).sum() >= 0:
        return p
    q = mirror(p)
    q.v[:, 1] *= -1
    return q


def outward_from(p, c, away=True):
    """open skin: faces look away from the point c (or towards it)"""
    t, own = p.tris()
    a, b, d = (p.v[p.lv[t[:, i]]] for i in range(3))
    k = (np.cross(b - a, d - a) * ((a + b + d) / 3 - np.asarray(c, float))).sum()
    return p if (k > 0) == away else p.flip()


def bars(A, B, r=.04, seg=4, mat="fit", r2=None):
    """straight bars from points A to points B (n,3): rails, struts, rigging"""
    A, B = np.broadcast_arrays(np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float)))
    n = len(A)
    d = B - A
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    u = np.cross(np.where(np.abs(d[:, 2:3]) < .9, [[0, 0, 1.]], [[1., 0, 0]]), d)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    w = np.cross(d, u)
    t = (np.arange(seg) + .5) * 2 * np.pi / seg
    o = np.cos(t)[None, :, None] * u[:, None] + np.sin(t)[None, :, None] * w[:, None]
    ra, rb = (np.broadcast_to(np.asarray(x, float).reshape(-1, 1, 1), (n, 1, 1)) for x in (r, r if r2 is None else r2))
    V = np.concatenate([A[:, None] + o * ra, B[:, None] + o * rb], 1).reshape(-1, 3)
    i = np.arange(seg)
    j = (i + 1) % seg
    F = (np.stack([i, j, j + seg, i + seg], 1)[None] + np.arange(n)[:, None, None] * 2 * seg).reshape(-1, 4)
    return Part(V, F, mat=mat)


def wire(P, r=.02, mat="wire", seg=3):
    """thin line through points"""
    P = np.asarray(P, float)
    return bars(P[:-1], P[1:], r, seg, mat)


def _chamfer():
    S = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    I = lambda s, k: int(np.nonzero((S == s).all(1))[0][0]) * 3 + k
    V, E = np.repeat(S, 3, 0), np.tile(np.eye(3), (8, 1))
    F = []
    for k in range(3):
        a, b = [i for i in range(3) if i != k]
        for s in (-1, 1):
            q = []
            for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                v = np.zeros(3)
                v[k], v[a], v[b] = s, x, y
                q.append(I(v, k))
            F.append(q)
            for t in (-1, 1):                                   # edge between the faces k and a, running along b (each pair once)
                if k < a:
                    u, v = np.zeros(3), np.zeros(3)
                    u[k], u[a], u[b] = s, t, -1
                    v[k], v[a], v[b] = s, t, 1
                    F.append([I(u, k), I(v, k), I(v, a), I(u, a)])
                if k < b:
                    u, v = np.zeros(3), np.zeros(3)
                    u[k], u[b], u[a] = s, t, -1
                    v[k], v[b], v[a] = s, t, 1
                    F.append([I(u, k), I(v, k), I(v, b), I(u, b)])
    F += [[I(s, 0), I(s, 1), I(s, 2)] for s in S]
    X = V * (1 - .2 * (1 - E))
    out = []
    for f in F:
        c = X[f]
        n = np.cross(c[1] - c[0], c[2] - c[0])
        out.append(f if n @ c.mean(0) > 0 else f[::-1])
    return V, E, out


BOX = _chamfer()
CUBE = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float), np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]), np.array([0, 0, 1, 1, 2, 2])


def block(a, b, ch=.05, mat="fit"):
    """box from corner a to corner b with chamfered edges (ch = 0: plain); a and b may be lists of corners (many boxes)"""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    a, b = np.broadcast_arrays(a, b)
    c, h = (a + b) / 2, np.abs(b - a) / 2
    if not ch:
        v = c[:, None] + CUBE[0][None] * h[:, None]
        p = Part(v.reshape(-1, 3), (CUBE[1][None] + np.arange(len(c))[:, None, None] * 8).reshape(-1, 4), mat=mat, smooth=False)
        k, w = np.repeat(np.tile(CUBE[2], len(c)), 4), p.v[p.lv]
        p.uv = np.stack([np.where(k == 0, w[:, 1], w[:, 0]), np.where(k == 2, w[:, 1], w[:, 2])], 1)
        return p
    V, E, F = BOX
    q = np.minimum(ch, h.min(1) * .55)[:, None, None]
    v = c[:, None] + V[None] * (h[:, None] - q * (1 - E[None]))
    n = len(c)
    ln = np.array([len(f) for f in F])
    lv = np.array([i for f in F for i in f])
    fs = np.concatenate([[0], np.cumsum(np.tile(ln, n))])
    p = Part(v.reshape(-1, 3), lv=(lv[None] + np.arange(n)[:, None] * 24).ravel(), fs=fs, mat=mat, smooth=False)
    e = E[lv].argmax(1)                                         # uv of the big faces in metres
    w = p.v[p.lv]
    k = np.tile(e, n)
    p.uv = np.stack([np.where(k == 0, w[:, 1], w[:, 0]), np.where(k == 2, w[:, 1], w[:, 2])], 1)
    return p


def crisp(p, angle=38):
    """smooth shading with sharp corners wherever faces meet at more than `angle` degrees"""
    import bpy
    p = p.copy()
    p.sm[:] = True
    p = p.through(("EDGE_SPLIT", dict(split_angle=math.radians(angle), use_edge_angle=True, use_edge_sharp=False)))
    for m in p.mats:                                            # the empty materials that through() leaves would hide the real ones
        o = bpy.data.materials.get(m)
        if o and not o.get("kit"):
            bpy.data.materials.remove(o)
    return p


# ---------------------------------------------------------------- outlines in plan (x, y), counter-clockwise
def ccw(o):
    o = np.asarray(o, float)
    o = o[np.linalg.norm(o - np.roll(o, 1, 0), axis=1) > 2e-3]
    a = np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1])
    return o if a > 0 else o[::-1]


def plan(x0, x1, y0, y1=None, aft=0.0, fwd=0.0, n=6):
    """outline of a deckhouse or platform from above: x0..x1, y0..y1 (one y = half width), corner radii at both ends. Large radii give a round front"""
    if y1 is None:
        y0, y1 = -abs(y0), abs(y0)
    h = (y1 - y0) / 2
    out = []
    for cx, cy, r, a in ((x0, y0, aft, 180), (x1, y0, fwd, 270), (x1, y1, fwd, 0), (x0, y1, aft, 90)):
        r = min(r, h, (x1 - x0) / 2)
        if r < 1e-3:
            out.append([(cx, cy)])
            continue
        t = np.radians(np.linspace(a, a + 90, n))
        out.append(np.stack([cx + (r if cx == x0 else -r) + r * np.cos(t), cy + (r if cy == y0 else -r) + r * np.sin(t)], 1))
    return ccw(np.concatenate(out))


def circle(x, y, r, n=20, a0=0.0, a1=360.0):
    t = np.radians(np.linspace(a0, a1, n, endpoint=a1 - a0 < 360))
    return np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)


def offset(o, d, closed=True):
    """outline pushed outwards by d (inwards if negative); d may be one value per point"""
    o = np.asarray(o, float)
    a, b = np.roll(o, 1, 0), np.roll(o, -1, 0)
    if not closed:
        a[0], b[-1] = 2 * o[0] - o[1], 2 * o[-1] - o[-2]
    e, f = o - a, b - o
    e, f = (k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-9) for k in (e, f))
    m = np.stack([e[:, 1] + f[:, 1], -e[:, 0] - f[:, 0]], 1) / np.maximum(1 + (e * f).sum(1, keepdims=True), .35)
    return o + m * np.asarray(d, float).reshape(-1, 1)


def walk(line, step, closed=False, corner=25):
    """points about every `step` metres along a line, always hitting its corners; returns points and directions"""
    P = np.asarray(line, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    ok = L > 1e-9
    P, d, L = np.concatenate([P[:1], P[1:][ok]]), d[ok], L[ok]
    d = d / L[:, None]
    s = np.concatenate([[0], np.cumsum(L)])
    cut = [0] + [i for i in range(1, len(P) - 1) if d[i - 1] @ d[i] < math.cos(math.radians(corner))] + [len(P) - 1]
    t = [np.linspace(s[i], s[j], max(1, int(round((s[j] - s[i]) / step))) + 1)[:-1] for i, j in zip(cut[:-1], cut[1:])]
    t = np.concatenate(t + ([] if closed else [s[-1:]]))
    Q = np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)
    i = np.clip(np.searchsorted(s, t + 1e-6) - 1, 0, len(d) - 1)
    return Q, d[i]


def xyz(o, z):
    """plan points -> points at height z (number or one per point)"""
    o = np.asarray(o, float)
    return np.c_[o[:, :2], np.broadcast_to(np.asarray(z, float), (len(o),))]


# ---------------------------------------------------------------- built-up parts
def sheet(o, z, mat="fit", up=True):
    """flat face over a plan outline at height z"""
    p = Part(xyz(o, z), [tuple(range(len(o)))[::1 if up else -1]], mat=mat, smooth=False)
    p.uv = p.v[p.lv][:, :2]
    return p


_cap = sheet


def prism(o, z0, z1, ch=.06, mat="ship", top=None, bottom=True, lean=0.0):
    """walls and roof over an outline: deckhouses, platforms, blocks. top: material of the roof. lean: the roof outline is pushed in by this much"""
    o = ccw(o)
    p = grid(np.stack([xyz(o, z0), xyz(offset(o, -lean), z1 - ch), xyz(offset(o, -lean - ch), z1)]), wrap=True, mat=mat)
    return join([p, _cap(offset(o, -lean - ch), z1, top or mat)] + ([_cap(o, z0, mat, False)] if bottom else []))


def tub(o, z0, z1, t=.07, mat="ship", floor=.12, deck=None, flare=0.0, inside=None):
    """open box with a wall round it: gun tubs, bridges, sponsons. The floor lies `floor` above z0; flare: the wall leans out"""
    o = ccw(o)
    f = z0 + floor
    p = grid(np.stack([xyz(o, z0), xyz(offset(o, flare), z1), xyz(offset(o, flare - t), z1)]), wrap=True, mat=mat)
    q = grid(np.stack([xyz(offset(o, flare - t), z1), xyz(offset(o, -t), f)]), wrap=True, mat=inside or mat)
    return join([p, q, _cap(offset(o, -t), f, deck or mat), _cap(o, z0, mat, False)])


def sponson(o, z, wall=1.0, drop=2.5, y=0.0, x=.6, t=.07, mat="ship", deck=None, thick=.25):
    """gun platform outside the hull: a tub on a support that runs down and in to the side of the ship at |y|. drop: height of the support; x: its length at the lower end as a share"""
    o = ccw(o)
    c = (o.min(0) + o.max(0)) / 2
    side = 1 if c[1] > 0 else -1
    low = np.c_[c[0] + (o[:, 0] - c[0]) * x, np.where(o[:, 1] * side < y, o[:, 1], (y + (o[:, 1] * side - y) * .06) * side)]
    k = np.linspace(0, 1, 6)
    S = [np.c_[low + (o - low) * math.sin(a * np.pi / 2) ** .8, np.full(len(o), z - thick - drop * (1 - a))] for a in k]
    p = grid(np.array(S), wrap=True, mat=mat)
    return join([p, _cap(low, z - thick - drop, mat, False), tub(o, z - thick, z + wall, t, mat, thick, deck)])


def rail(line, h=1.05, step=2.0, wires=3, r=.03, mat="fit", closed=False, sag=0.0):
    """guard rail along points (x, y, z)"""
    P, _ = walk(line, step, closed)
    A, B = (P, np.roll(P, -1, 0)) if closed else (P[:-1], P[1:])
    out = [bars(P, P + (0, 0, h), r * 1.3, 4, mat)]
    for k in range(wires):
        z = np.array((0, 0, h * (k + 1) / wires))
        if sag:
            m = (A + B) / 2 + z - (0, 0, sag)
            out += [bars(A + z, m, r, 3, mat), bars(m, B + z, r, 3, mat)]
        else:
            out.append(bars(A + z, B + z, r, 3, mat))
    return join(out)


def ladder(a, b, w=.5, step=.32, r=.028, mat="fit", side=(0, 1, 0), steps=False):
    """from a (low) to b (high); side: direction of its width. steps: a stair with treads"""
    a, b, s = np.asarray(a, float), np.asarray(b, float), np.asarray(side, float) * w / 2
    n = max(2, int(np.linalg.norm(b - a) / step))
    P = a + (b - a) * (np.arange(1, n) / n)[:, None]
    out = [bars([a - s, a + s], [b - s, b + s], r * (1.6 if steps else 1), 4, mat)]
    if steps:
        d = np.array([b[0] - a[0], b[1] - a[1], 0.])
        d = d / max(np.linalg.norm(d), 1e-6) * .13
        out.append(bars(P - s, P + s, .07, 4, mat))
        out += [bars([a - s * k + (0, 0, .9)], [b - s * k + (0, 0, .9)], r, 4, mat) for k in (-1, 1)]
    else:
        out.append(bars(P - s, P + s, r, 3, mat))
    return join(out)


def lattice(a, b, w0=1.2, w1=.6, bays=6, r=.06, mat="fit", sides=4, up=(1, 0, 0), brace=.55, cross=True):
    """mast or crane jib of corner posts and diagonals from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = frame(b - a, up)
    t = np.pi / sides + np.arange(sides) * 2 * np.pi / sides
    o = np.cos(t)[:, None] * m[:, 1] + np.sin(t)[:, None] * m[:, 2]
    k = np.linspace(0, 1, bays + 1)
    q = w0 / max(w1, 1e-6)
    k = k if abs(q - 1) < .05 else (1 - q ** -k) / (1 - 1 / q)     # bays get lower as the mast gets narrower
    R = [a + (b - a) * x + o * (w0 + (w1 - w0) * x) / 2 * 1.414 for x in k]
    out = [bars(R[i], R[i + 1], r, 4, mat) for i in range(bays)]
    out += [bars(R[i], np.roll(R[i], -1, 0), r * brace, 3, mat) for i in range(1, bays + 1)]
    for i in range(bays):
        out.append(bars(R[i], np.roll(R[i + 1], -1, 0), r * brace, 3, mat))
        if cross:
            out.append(bars(np.roll(R[i], -1, 0), R[i + 1], r * brace, 3, mat))
    return join(out)


# ---------------------------------------------------------------- materials: functions that return the name of a material
def _define(fn, kind, kw):
    name = "%s %s ~%08x" % (kind, kw.get("c", ""), zlib.crc32(repr(sorted(kw.items())).encode()))
    if name not in mat.DEFINED:
        mat.define(name, lambda nm: fn(nm, **kw))
    return name


def _xyz(n, v=None):
    v = n.attr("rest") if v is None else v
    return [n.put("ShaderNodeSeparateXYZ", None, i, Vector=v) for i in range(3)]


def _vec(n, x=0.0, y=0.0, z=0.0):
    return n.put("ShaderNodeCombineXYZ", X=x, Y=y, Z=z)


def _brick(n, v, w, h, out=1, gap=.03, soft=.3, off=.5):
    kw = dict(Color1=(0, 0, 0, 1), Color2=(1, 1, 1, 1), Mortar=(.5, .5, .5, 1)) if out == 0 else {}
    return n.put("ShaderNodeTexBrick", {"offset": off, "squash": 1.0}, out, Vector=v, Scale=1.0, Mortar_Size=gap, Mortar_Smooth=soft, Bias=0.0, Brick_Width=w, Row_Height=h, **kw)


def _nooks(n, dist=.3, lo=.35, hi=.95):
    """1 in corners and under overhangs, 0 in the open"""
    ao = n.put("ShaderNodeAmbientOcclusion", {"samples": 6}, 1, Distance=dist)
    return n.ramp(ao, lo, hi, 1, 0)


def seapaint(c="#6d7880", boot="#1b1b1d", below="#64291f", wl=(-1.0, .6), camo=None, size=26.0, plates=(7.0, 2.1), rust=.35, salt=.3, dirt=.5, fade=.5, rough=.55, dent=.5, seed=0, top=None, slots=(), girth=False, rivets=None, spec=.42, wet=.5, grain=1.0):
    """paint of a ship's side: plates with seams, faded patches, rust and salt streaks, black boot-top between the heights wl, bottom colour below.
    camo: "#a,#b" more colours in soft blotches of `size` metres, or a list of (colour, [(x, z), ...]) polygons seen from the side.
    plates: length and height of a plate; rivets: (spacing, radius) along the seams; girth: plates follow the round of the hull (needs uv = x, girth: Shell has it);
    top: colour of everything that looks up; slots: rows of openings (key, x0, x1, place, height, pitch, length), key "z": place is a height, "d": metres below the edge of a casing deck;
    wet: height of the dark wet band above the water; grain: size of all stains (1 for big ships, .5 for submarines, .3 for small boats)"""
    return _define(_seapaint, "seapaint", dict(c=c, boot=boot, below=below, wl=wl, camo=camo, size=size, plates=plates, rust=rust, salt=salt, dirt=dirt, fade=fade, rough=rough, dent=dent, seed=seed, top=top, slots=slots, girth=girth, rivets=rivets, spec=spec, wet=wet, grain=grain))


def _seapaint(nm, c, boot, below, wl, camo, size, plates, rust, salt, dirt, fade, rough, dent, seed, top, slots, girth, rivets, spec, wet, grain):
    n = mat.Net(nm)
    P = n.attr("rest")
    x, y, z = _xyz(n)
    c = rgb(c)
    g = 1 / grain
    big, mid, fine = n.noise(.05 * g, 3, .55, seed=seed), n.noise(.45 * g, 5, .62, seed=seed + 1), n.noise(2.6 * g, 4, .6, seed=seed + 2)
    col = c
    if camo:
        if isinstance(camo, str):
            col = n.mix(0.0, c, c)
            for i, k in enumerate(camo.split(",")):
                m = n.put("ShaderNodeTexNoise", Vector=n.put("ShaderNodeMapping", Vector=P, Scale=(1, 0, 1.6), Location=(31 * i + seed, 0, 7 * i)), Scale=1 / size, Detail=1.0, Roughness=.4)
                col = n.mix(n.ramp(m, .53, .535), col, rgb(k))
        else:
            col = _painted(n, x, z, c, camo)
    old = toward(c, (.42, .44, .44), .35)
    col = n.mix(n.math("MULTIPLY", n.ramp(big, .35, .7), .30 * fade), col, old)
    if top:
        col = n.mix(n.ramp(n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.put("ShaderNodeNewGeometry", None, 1)), .62, .80), col, rgb(top))
    v = _vec(n, x, z)
    if girth:
        q = n.uv(1.0)
        v = _vec(n, *(n.put("ShaderNodeSeparateXYZ", None, i, Vector=q) for i in (0, 1)))
    tone = _brick(n, v, plates[0], plates[1], 0, 0.0, off=0.0 if rivets else .5)
    col = n.mix(n.math("MULTIPLY", tone, .22 * fade), col, n.mix(1.0, col, (.62, .64, .66), "MULTIPLY"))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .42, .75), .28 * fade), col, n.mix(1.0, col, (.55, .55, .55), "MULTIPLY"))
    seam = _brick(n, v, plates[0], plates[1], 1, .035 if not rivets else rivets[1] * .7, .5, 0.0 if rivets else .5)
    s = n.put("ShaderNodeMapping", Vector=P, Scale=(1.25 * g, 1.25 * g, .075 * g))
    st = n.noise(1.0, 5, .62, vec=s, seed=seed)
    s2 = n.noise(2.3, 4, .6, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(2.2 * g, 2.2 * g, .09 * g), Location=(17, 5, 3)))
    col = n.mix(n.math("MULTIPLY", n.ramp(st, .5, .72), .4 * dirt), col, n.mix(1.0, col, (.42, .40, .38), "MULTIPLY"))
    s3 = n.noise(2.0, 3, .55, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(1.9 * g, 1.9 * g, .06 * g), Location=(3, 9, 1)))
    low = n.ramp(z, 9.0 * grain, .5, .15, 1)
    col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(s3, .45, .80), n.ramp(mid, .35, .65)), low), .7 * salt), col, n.mix(.28, col, (.42, .45, .45)))
    w0 = (wl[1] if boot else 0) + wet * 1.1
    tide = n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.math("ADD", z, n.math("MULTIPLY", mid, .5 * grain)), w0 + .25 * grain)), .16 * grain, 0), n.ramp(fine, .35, .65))
    col = n.mix(n.math("MULTIPLY", tide, .45 * salt), col, (.46, .48, .47))
    ru = n.math("MULTIPLY", n.ramp(s2, .56, .70), n.ramp(mid, .48, .66))
    ru = n.math("ADD", n.math("MULTIPLY", ru, rust), n.math("MULTIPLY", n.attr("rust", "Fac"), n.math("MULTIPLY", n.ramp(st, .42, .60), n.ramp(s2, .38, .58, .35, 1))), clamp=True)
    ru = n.math("ADD", ru, n.math("MULTIPLY", n.math("MULTIPLY", seam, n.ramp(mid, .5, .62)), .7 * rust), clamp=True)
    col = n.mix(n.math("MULTIPLY", ru, .85), col, n.mix(n.ramp(fine, .35, .65), rgb("#3a2115"), rgb("#74492c")))
    nook = _nooks(n)
    col = n.mix(n.math("MULTIPLY", nook, .75 * dirt + .2), col, n.mix(1.0, col, (.22, .21, .20), "MULTIPLY"))
    col = n.mix(n.math("MULTIPLY", seam, .45), col, n.mix(1.0, col, (.35, .35, .35), "MULTIPLY"))
    if boot:
        e = n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", fine, .5), .10))
        slime = n.math("MULTIPLY", n.ramp(e, wl[1] + 1.4, wl[1], 0, 1), n.ramp(mid, .35, .6))
        col = n.mix(n.math("MULTIPLY", slime, .35 * dirt), col, rgb("#4c5146"))
        b = n.mix(n.ramp(mid, .4, .7), rgb(boot), toward(rgb(boot), rgb("#5b6152"), .30))
        col = n.mix(n.ramp(e, wl[1] + .06, wl[1] - .06), col, b)
        u = n.mix(n.ramp(mid, .35, .7), rgb(below), toward(shade(rgb(below), .6), rgb("#59604a"), .45))
        col = n.mix(n.ramp(e, wl[0] + .06, wl[0] - .06), col, u)
    hole = None
    if slots:
        hole, lip, streak = _slots(n, slots, x, z)
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", streak, n.ramp(s2, .40, .62, .15, 1)), .75 * max(rust, dirt * .6)), col, n.mix(n.ramp(fine, .4, .6), rgb("#2c211a"), rgb("#5f4430")))
        col = n.mix(lip, col, n.mix(1.0, col, (.30, .30, .30), "MULTIPLY"))
        col = n.mix(hole, col, (.004, .004, .005))
    nm = n.put("ShaderNodeBevel", {"samples": 3}, 0, Radius=.014)
    if dent:                                                    # plates sag a little between the frames
        d = n.math("ADD", n.math("MULTIPLY", n.wave(.42, _vec(n, x), "X", 1.0), .5), n.noise(.55 * g, 2, .5, seed=seed + 4))
        nm = n.bump(d, .22 * dent, .03, nm)
    nm = n.bump(n.math("SUBTRACT", 0, seam), .5, .008, nm)
    if hole:
        nm = n.bump(n.math("SUBTRACT", 0, hole), .8, .03, nm)
    if rivets:                                                  # (spacing, radius) in metres, two rows along every seam
        sp, rr = rivets
        a, c2 = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=v) for k in (0, 1))
        near = lambda q, w: n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("ADD", n.math("DIVIDE", q, w), .5)), .5)), w)
        hyp = lambda p, q: n.math("SQRT", n.math("ADD", n.math("MULTIPLY", p, p), n.math("MULTIPLY", q, q)))
        d = n.math("MINIMUM", hyp(n.math("SUBTRACT", near(c2, plates[1]), rr * 2.6), near(a, sp)), hyp(n.math("SUBTRACT", near(a, plates[0]), rr * 2.6), near(c2, sp)))
        nm = n.bump(n.ramp(d, rr, rr * .35), .9, rr * .8, nm)
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(d, rr * 1.7, rr * 1.0), n.ramp(d, rr * .6, rr * 1.0)), .5), col, n.mix(1.0, col, (.4, .38, .36), "MULTIPLY"))
    if wet:
        we = n.ramp(n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", s3, .5), wet * 1.2)), wet, wet * .35)
        col = n.mix(n.math("MULTIPLY", we, .55), col, n.mix(1.0, col, (.42, .44, .46), "MULTIPLY"))
    ro = n.math("ADD", rough - .1, n.math("ADD", n.math("MULTIPLY", mid, .2), n.math("MULTIPLY", ru, .25)), clamp=True)
    if wet:
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", we, .30), clamp=True)
    return n.finish(col, ro, 0, nm, Specular_IOR_Level=spec)


def _slots(n, rows, x, z):
    """rows of rounded openings painted into a skin. row: (key, x0, x1, place, height, pitch, length); key "z": place is a height, "d": metres below the edge of the casing deck"""
    drop = n.attr("drop", "Fac")
    H = L = S = 0.0
    for key, x0, x1, at_, h, pitch, l in rows:
        v = z if key == "z" else n.math("SUBTRACT", 0, drop)
        c = at_ if key == "z" else -at_
        r = min(h, l) / 2 * .92
        x1 = x0 + round((x1 - x0) / pitch) * pitch
        on = n.math("MULTIPLY", n.math("GREATER_THAN", x, x0), n.math("LESS_THAN", x, x1))
        u = n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", n.math("SUBTRACT", x, x0), pitch)), .5)), pitch)
        dx = n.math("MAXIMUM", n.math("SUBTRACT", u, l / 2 - r), 0)
        def dist(up):
            dz = n.math("MAXIMUM", n.math("SUBTRACT", n.math("ABSOLUTE", n.math("SUBTRACT", v, c + up)), h / 2 - r), 0)
            return n.math("SQRT", n.math("ADD", n.math("MULTIPLY", dx, dx), n.math("MULTIPLY", dz, dz)))
        a = n.math("MULTIPLY", n.ramp(dist(0), r + .008, r - .008), on)
        b = n.math("MULTIPLY", n.ramp(dist(h * .14), r + .008, r - .008), on)
        L = n.math("MAXIMUM", a, L)
        H = n.math("MAXIMUM", n.math("MULTIPLY", a, b), H)
        below = n.math("SUBTRACT", c - h / 2, v)
        S = n.math("MAXIMUM", n.math("MULTIPLY", n.math("MULTIPLY", on, n.ramp(below, 1.3, 0, 0, 1)), n.math("MULTIPLY", n.math("GREATER_THAN", below, -.03), n.ramp(u, l * .75, l * .3))), S)
    return H, L, S


def _painted(n, x, y, base, polys, px=(3000, 400), field=None):
    """a picture in memory with polygons (colour, points) over the coordinates x, y -> colour socket. field: x0, x1, y0, y1"""
    import bpy
    Q = np.concatenate([np.asarray(p, float) for _, p in polys])
    lo, hi = (Q.min(0) - 1, Q.max(0) + 1) if field is None else (np.array([field[0], field[2]], float), np.array([field[1], field[3]], float))
    A = np.ones((px[1], px[0], 4), np.float32)
    X, Y = np.meshgrid(lo[0] + (np.arange(px[0]) + .5) / px[0] * (hi[0] - lo[0]), lo[1] + (np.arange(px[1]) + .5) / px[1] * (hi[1] - lo[1]))
    A[..., :3] = base
    for c, p in polys:
        p = np.asarray(p, float)
        m = np.zeros(X.shape, bool)
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, 0)):
            if ay != by:
                m ^= ((ay > Y) != (by > Y)) & (X < (bx - ax) * (Y - ay) / (by - ay) + ax)
        A[m, :3] = rgb(c)
    im = bpy.data.images.new("painted", px[0], px[1], float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(A.ravel())
    im.pack()
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = im, "EXTEND"
    n.t.links.new(_vec(n, n.ramp(x, lo[0], hi[0], 0, 1, False), n.ramp(y, lo[1], hi[1], 0, 1, False)), t.inputs[0])
    return t.outputs[0]


def deckpaint(c="#6f6a5d", kind="wood", plank=.3, along=False, strips=0.0, stain=.5, tyres=.5, zone=(-105, -15, 9), worn=None, rough=.75, rust=.2, seed=0, joints=0.0, gap=.07):
    """surface of a flight deck or casing. kind: wood (planks across or along), steel (big plates, non-skid coat), tiles (heat plates of a jump-jet deck).
    strips: distance of the metal tie-down strips running across; joints: distance of expansion joints; gap: dark gap between planks as a share of the plank (.25 = open slats); zone: (x aft, x forward, half width) of the tyre marks; worn: colour of the bare wood that shows through"""
    return _define(_deckpaint, "deckpaint", dict(c=c, kind=kind, plank=plank, along=along, strips=strips, stain=stain, tyres=tyres, zone=zone, worn=worn, rough=rough, rust=rust, seed=seed, joints=joints, gap=gap))


def _deckpaint(nm, c, kind, plank, along, strips, stain, tyres, zone, worn, rough, rust, seed, joints, gap):
    n = mat.Net(nm)
    P = n.attr("rest")
    x, y, z = _xyz(n)
    c = rgb(c)
    big, mid, fine = n.noise(.07, 4, .6, seed=seed), n.noise(.5, 5, .65, seed=seed + 1), n.noise(3.5, 4, .65, seed=seed + 2)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .82), shade(c, 1.16))
    nm = None
    if kind == "wood":
        v = _vec(n, x, y) if along else _vec(n, y, x)
        a = _brick(n, v, plank * 26, plank, 0, 0.0)
        b = _brick(n, v, plank * 26 * 4, plank * 4, 0, 0.0)
        g = n.put("ShaderNodeTexNoise", Vector=n.put("ShaderNodeMapping", Vector=v, Scale=(.35, 5, 1)), Scale=1.0, Detail=4.0, Roughness=.6)
        t = n.math("ADD", n.math("MULTIPLY", a, .5), n.math("ADD", n.math("MULTIPLY", b, .2), n.math("MULTIPLY", g, .3)))
        col = n.mix(t, n.mix(1.0, col, (.72, .72, .72), "MULTIPLY"), n.mix(1.0, col, (1.24, 1.23, 1.20), "MULTIPLY"))
        if worn:
            col = n.mix(n.math("MULTIPLY", n.ramp(n.math("ADD", n.math("MULTIPLY", mid, .6), n.math("MULTIPLY", a, .4)), .48, .74), .45), col, rgb(worn))
        k = _brick(n, v, plank * 26, plank, 1, plank * gap, .3)
        col = n.mix(n.math("MULTIPLY", k, min(.96, .6 + gap * 1.5)), col, shade(c, .22 if gap < .15 else .06))
        h = n.math("SUBTRACT", 0, k)
    else:
        w = (9.0, 2.4) if kind == "steel" else (1.6, 1.6)
        v = _vec(n, x, y)
        a = _brick(n, v, w[0], w[1], 0, 0.0, off=.5 if kind == "steel" else 0.0)
        col = n.mix(n.math("MULTIPLY", a, .35 if kind == "steel" else .5), col, n.mix(1.0, col, (.72, .73, .74), "MULTIPLY"))
        if worn:
            col = n.mix(n.math("MULTIPLY", n.ramp(mid, .5, .7), .6), col, rgb(worn))
        k = _brick(n, v, w[0], w[1], 1, .03, .4, off=.5 if kind == "steel" else 0.0)
        col = n.mix(n.math("MULTIPLY", k, .55), col, shade(c, .3))
        h = n.math("SUBTRACT", n.math("MULTIPLY", fine, .3), k)
    if strips:
        f = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", x, strips)), .5))
        s = n.ramp(f, .06, .035)
        col = n.mix(n.math("MULTIPLY", s, .75), col, n.mix(n.ramp(mid, .4, .65), shade(c, .35), rgb("#5b4a3a")))
        h = n.math("SUBTRACT", h, s)
    if joints:
        f = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", n.math("ADD", x, joints * .3), joints)), .5))
        col = n.mix(n.math("MULTIPLY", n.ramp(f, .16 / joints, .08 / joints), .85), col, shade(c, .2))
    if stain:
        o = n.noise(.55, 6, .72, seed=seed + 5, dist=.6)
        col = n.mix(n.math("MULTIPLY", n.ramp(o, .50, .70), .62 * stain), col, shade(c, .3))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(.045, 3, .6, seed=seed + 9), .45, .65), .30 * stain), col, shade(c, .55))
        w = n.noise(.22, 5, .7, seed=seed + 6)
        col = n.mix(n.math("MULTIPLY", n.ramp(w, .52, .7), .35 * stain), col, toward(shade(c, 1.35), (.4, .39, .36), .4))
    if tyres:
        s = n.noise(1.0, 4, .62, vec=n.put("ShaderNodeMapping", Vector=P, Scale=(.035, 1.5, 0), Location=(seed, 0, 0)))
        f = n.math("MULTIPLY", n.ramp(x, zone[0] - 12, zone[0] + 12), n.ramp(x, zone[1] + 25, zone[1] - 25))
        f = n.math("MULTIPLY", f, n.ramp(n.math("ABSOLUTE", y), zone[2] * 1.25, zone[2] * .4))
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", f, n.ramp(s, .42, .62)), .85 * tyres), col, rgb("#171614"))
    if rust:
        col = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(mid, .58, .72), n.ramp(fine, .45, .65)), rust), col, rgb("#6b3d22"))
    col = n.mix(n.math("MULTIPLY", _nooks(n, .35), .6), col, n.mix(1.0, col, (.3, .29, .28), "MULTIPLY"))
    nm = n.bump(h, .35, .006)
    return n.finish(col, n.math("ADD", rough - .12, n.math("MULTIPLY", mid, .24), clamp=True), 0, nm, Specular_IOR_Level=.32)


def coat(c="#6d7880", rough=.5, metal=0.0, dirt=.55, var=.12, shiny=0.0, edge=.25, emit=0.0):
    """plain colour for fittings, guns, aircraft: a little uneven, dark in the nooks, light on sharp edges"""
    return _define(_coat, "coat", dict(c=c, rough=rough, metal=metal, dirt=dirt, var=var, shiny=shiny, edge=edge, emit=emit))


def _coat(nm, c, rough, metal, dirt, var, shiny, edge, emit):
    n = mat.Net(nm)
    c = rgb(c)
    a = n.noise(.9, 5, .65)
    col = n.mix(n.ramp(a, .3, .7), shade(c, 1 - var), shade(c, 1 + var))
    if edge:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .3, 1), edge), col, toward(shade(c, 1.6), (.5, .5, .5), .3))
    if dirt:
        col = n.mix(n.math("MULTIPLY", _nooks(n, .16), dirt), col, n.mix(1.0, col, (.25, .24, .23), "MULTIPLY"))
    k = dict(Emission_Color=c + (1,), Emission_Strength=emit) if emit else {}
    return n.finish(col, n.math("ADD", rough - .08, n.math("MULTIPLY", a, .16), clamp=True), metal, None, Specular_IOR_Level=.45, Coat_Weight=shiny, Coat_Roughness=.12, **k)


def marking(c="#dad8cf", worn=.3, rough=.7, seed=0):
    """painted lines and signs on a deck or side; worn away in places"""
    return _define(_marking, "marking", dict(c=c, worn=worn, rough=rough, seed=seed))


def _marking(nm, c, worn, rough, seed):
    n = mat.Net(nm)
    c = rgb(c)
    a, b = n.noise(1.1, 6, .75, seed=seed), n.noise(.16, 4, .6, seed=seed + 1)
    col = n.mix(n.ramp(b, .3, .7), shade(c, .78), shade(c, 1.05))
    k = n.math("ADD", n.math("MULTIPLY", a, .7), n.math("MULTIPLY", b, .3))
    return n.finish(col, rough, 0, None, Alpha=n.ramp(k, .28 + .30 * worn, .34 + .30 * worn, max(0, .5 - worn), 1), Specular_IOR_Level=.15)


def mesh_net(c="#4a4d4e", cell=.3, bar=.22, rough=.7):
    """nets, gratings, wire mesh: holes drawn by transparency on the uv (metres)"""
    return _define(_mesh_net, "net", dict(c=c, cell=cell, bar=bar, rough=rough))


def _mesh_net(nm, c, cell, bar, rough):
    n = mat.Net(nm)
    u, v, _ = _xyz(n, n.uv(1.0))
    f = [n.math("LESS_THAN", n.math("FRACT", n.math("DIVIDE", k, cell)), bar) for k in (u, v)]
    return n.finish(rgb(c), rough, 0, None, Alpha=n.math("MAXIMUM", f[0], f[1]))


def curtain(c="#5d666c", rib=.22, dirt=.6):
    """roller shutter: fine horizontal ribs"""
    return _define(_curtain, "curtain", dict(c=c, rib=rib, dirt=dirt))


def _curtain(nm, c, rib, dirt):
    n = mat.Net(nm)
    x, y, z = _xyz(n)
    c = rgb(c)
    a = n.noise(.6, 5, .65)
    col = n.mix(n.ramp(a, .3, .7), shade(c, .8), shade(c, 1.15))
    w = n.wave(1 / rib / 6.283 * 3.1416, _vec(n, 0, 0, z), "Z")
    s = n.noise(1.0, 4, .6, vec=n.put("ShaderNodeMapping", Vector=n.attr("rest"), Scale=(1.5, 1.5, .1)))
    col = n.mix(n.math("MULTIPLY", n.ramp(s, .5, .7), .5 * dirt), col, rgb("#3a3028"))
    col = n.mix(n.math("MULTIPLY", n.ramp(w, .35, .0), .5), col, shade(c, .4))
    col = n.mix(n.math("MULTIPLY", _nooks(n, .3), .8 * dirt), col, shade(c, .2))
    return n.finish(col, .6, 0, n.bump(w, .5, .015), Specular_IOR_Level=.4)


GLASS = "coat glass"
mat.define(GLASS, lambda nm: _coat(nm, "#10181d", .1, 0, 0, .2, 1.0, 0, 0))
mat.define("wire", lambda nm: _coat(nm, "#24272a", .5, .4, 0, .1, 0, 0, 0))
mat.define("dark", lambda nm: _coat(nm, "#0c0d0e", .9, 0, 0, .1, 0, 0, 0))
mat.define("gunsteel", lambda nm: _coat(nm, "#2e3134", .38, .6, .4, .15, 0, .5, 0))
mat.define("propbronze", lambda nm: _coat(nm, "#a8803e", .3, .9, .4, .2, 0, .5, 0))
for _k, _c in dict(ship="#6d7880", fit="#5d676e").items():
    mat.define(_k, lambda nm, c=_c: _coat(nm, c, .5, 0, .55, .12, 0, .25, 0))


# ---------------------------------------------------------------- hull
class Hull:
    """The skin of a ship from its lines. lines: one row per height, from the keel up:
    (z, x of the stern, x of the bow, half breadth, bow fullness, stern fullness[, bow roundness, stern roundness, transom]).
    fullness 1 = straight to the end, 2 = parabola, 4 = very full; roundness 0..1 makes the end round in plan; transom = share of the breadth at a flat stern.
    top: height of the deck edge, a number or points (x, z). mid: (x aft, x forward) between which the hull keeps its full breadth.
    tweak(x, z, y) -> y changes the half breadth by hand (bulges, knuckles)."""

    def __init__(self, lines, top, mid=(-15, 10), tweak=None):
        L = [tuple(r) + (0.0,) * (9 - len(r)) for r in lines]
        self.T = spline_table(L, 400)
        self.top = np.atleast_2d(np.asarray(top if np.ndim(top) else [(-1e3, top), (1e3, top)], float))
        self.mid, self.tweak = mid, tweak
        self.keel = L[0][0]

    def deck(self, x):
        return np.interp(x, self.top[:, 0], self.top[:, 1])

    def ends(self, z):
        return np.interp(z, self.T[:, 0], self.T[:, 1]), np.interp(z, self.T[:, 0], self.T[:, 2])

    def y(self, x, z):
        """half breadth at x and height z"""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        xs, xb, h, pb, pa, rb, ra, tr = (np.interp(z, self.T[:, 0], self.T[:, k]) for k in range(1, 9))
        a, f = self.mid
        t = np.clip((x - f) / np.maximum(xb - f, 1e-6), 0, 1)
        s = np.clip((a - x) / np.maximum(a - xs, 1e-6), 0, 1)
        fore = np.maximum(1 - t ** np.maximum(pb, .2), 0) ** (1 - rb / 2)
        rear = tr + (1 - tr) * np.maximum(1 - s ** np.maximum(pa, .2), 0) ** (1 - ra / 2)
        y = h * np.where(x > f, fore, np.where(x < a, rear, 1))
        return self.tweak(x, z, y) if self.tweak else y

    def on(self, x, z, side=1, out=0.0):
        """point on the side and the direction outwards"""
        e = .15
        y = float(self.y(x, z))
        n = np.array([-(float(self.y(x + e, z)) - float(self.y(x - e, z))) / (2 * e), 1, -(float(self.y(x, z + e)) - float(self.y(x, z - e))) / (2 * e)])
        n /= np.linalg.norm(n)
        return (np.array([x, y, z]) + n * out) * (1, side, 1), n * (1, side, 1)

    def edge(self, x0, x1, step=3.0, dz=0.0, out=0.0, side=1):
        """points along the deck edge"""
        x = np.linspace(x0, x1, max(2, int(abs(x1 - x0) / step) + 1))
        z = self.deck(x)
        return np.stack([x, (self.y(x, z - .02) + out) * side, z + dz], 1)

    def scuttles(self, z, x0, x1, step=2.4, side=0, r=.2, skip=.0, seed=1, rim="ship"):
        """rows of round windows on both sides (side = 1 or -1: one side); skip: share that is missing"""
        x = np.arange(x0, x1, step)
        x = x[np.random.default_rng(seed).random(len(x)) >= skip]
        q = [self.on(a, z, k) for a in x for k in ((1, -1) if not side else (side,))]
        return ports([p for p, n in q], [n for p, n in q], r, rim)

    def strake(self, z, x0, x1, r=.1, side=0, step=4.0, out=.02, seg=6, mat="ship"):
        """bar, cable or rubbing strip along the side; z: height, a number or points (x, z)"""
        x = np.linspace(x0, x1, max(3, int(abs(x1 - x0) / step)))
        zz = np.interp(x, *np.asarray(z, float).T) if np.ndim(z) else np.full(len(x), float(z))
        P = np.array([self.on(a, b, 1, out)[0] for a, b in zip(x, zz)])
        return join([bars(P[:-1] * (1, k, 1), P[1:] * (1, k, 1), r, seg, mat) for k in ((1, -1) if not side else (side,))])

    def sign(self, p, x, z, side=1, up=.03):
        """lays a flat part (letters, a crest; drawn in x, y round the origin) on the side"""
        y = float(self.y(x, z)) + 5
        s = np.array([[-side, 0, 0, x], [0, 0, side, side * y], [0, 1, 0, z], [0, 0, 0, 1.]])
        q = p.xf(s)
        for i, v in enumerate(q.v):
            a, n = self.on(v[0], v[2], side, up)
            q.v[i] = a
        return q

    def marks(self, x, side=0, z=(1, 2, 3, 4, 5, 6), h=.5, mat=None):
        """draught marks near the bow or stern"""
        return join([self.sign(letters(str(k * 2), h, None, .1, mat or marking("#c9c8c0", .2)), x, k * .8, s) for k in z for s in ((1, -1) if not side else (side,))])

    def part(self, mat="ship", deck=None, n=104, rows=20, knots=(), rust=()):
        """the closed skin. deck: material of the weather deck; knots: x where the mesh needs a line (steps of the deck); rust: spots (x, z, length down, width) with streaks"""
        t = np.linspace(0, 1, n)
        u = .45 * t + .55 * (1 - np.cos(np.pi * t)) / 2
        zt = self.deck(0.0)
        xs, xb = self.ends(zt)
        kn = np.array([k for k in list(knots) + [p[0] for p in self.top if xs < p[0] < xb]], float)
        if len(kn):
            u = np.unique(np.concatenate([u, (kn - xs) / (xb - xs)]))
        w = np.linspace(0, 1, rows) ** 1.25
        Z = self.keel + w[:, None] * (zt - self.keel) * np.ones(len(u))
        for _ in range(14):
            a, b = self.ends(Z)
            X = a + u * (b - a)
            Z = self.keel + w[:, None] * (self.deck(X) - self.keel)
        Y = self.y(X, Z)
        A = np.stack([X, Y, Z], -1)
        B = A * (1, -1, 1)
        R = np.concatenate([A[::-1], B])
        p = grid(R, wrap_rows=True, mat=mat)
        k = len(p.mi)
        if deck:
            p = p.mat(deck, np.arange(k) >= k - (len(u) - 1))
        if Y[:, 0].max() > .05:                                 # flat stern
            p = p + grid(np.stack([B[:, 0], A[:, 0]], 1), mat=mat)
        p = outward(p.weld(.004))
        p.uv = p.v[p.lv][:, [0, 2]]
        r = np.zeros(len(p.v))
        for x, z, dn, wd in rust:
            d = z - p.v[:, 2]
            r = np.maximum(r, np.exp(-((p.v[:, 0] - x) / wd) ** 2) * np.clip(1 - d / dn, 0, 1) * (d > -.4))
        p.at["rust"] = r
        return p


# ---------------------------------------------------------------- flight deck
class Deck:
    """Flight deck. port, star: points (x, y) of its edges from stern to bow, y counted outwards (star=None: as port). z: height amidships.
    stern, bow: (length, drop) of the rounded-down ends; slope: points (x, change of height); ski: (x where the jump starts, angle at its end in degrees)"""

    def __init__(self, port, star=None, z=17.0, thick=.6, stern=(0, 0), bow=(0, 0), slope=None, ski=None):
        fix = lambda l: np.array([(x + 1e-3 * i, abs(y)) for i, (x, y) in enumerate(l)], float)
        self.P, self.S = fix(port), fix(star if star is not None else port)
        self.h, self.thick, self.r0, self.r1, self.slope, self.ski = z, thick, stern, bow, slope, ski
        self.x0, self.x1 = max(self.P[0, 0], self.S[0, 0]), min(self.P[-1, 0], self.S[-1, 0])

    def y(self, x, side=1):
        """distance of the edge from the middle line"""
        l = self.P if side > 0 else self.S
        return np.interp(x, l[:, 0], l[:, 1])

    def z(self, x):
        x = np.asarray(x, float)
        z = np.full(x.shape, float(self.h))
        if self.slope is not None:
            z = z + np.interp(x, [p[0] for p in self.slope], [p[1] for p in self.slope])
        for (l, d), t in ((self.r0, self.x0 + self.r0[0] - x), (self.r1, x - self.x1 + self.r1[0])):
            if l:
                z = z - d * np.clip(t / l, 0, 1) ** 2
        if self.ski:
            a = math.radians(self.ski[1])
            t = np.maximum(x - self.ski[0], 0)
            z = z + t * t * a / (2 * (self.x1 - self.ski[0]))
        return z

    def part(self, mat="ship", rim="ship", under=None, step=5.0, across=5):
        xs = np.unique(np.round(np.concatenate([np.linspace(self.x0, self.x1, int((self.x1 - self.x0) / step) + 2), self.P[:, 0], self.S[:, 0]] +
                                               [np.linspace(a, b, 9) for a, b in ((self.x0, self.x0 + self.r0[0]), (self.x1 - self.r1[0], self.x1)) if b > a] + ([np.linspace(self.ski[0], self.x1, 14)] if self.ski else [])), 4))
        xs = xs[(xs >= self.x0) & (xs <= self.x1)]
        l, r, z = self.y(xs, 1), -self.y(xs, -1), self.z(xs)
        k = np.linspace(0, 1, across)
        c = .09
        top = r[:, None] + c + (l - r - 2 * c)[:, None] * k
        Y = np.concatenate([top, np.stack([l, l, r, r], 1)], 1)
        Z = z[:, None] + np.concatenate([np.zeros(across), [-c, -self.thick, -self.thick, -c]])
        p = grid(np.stack([np.repeat(xs[:, None], across + 4, 1), Y, Z], -1), wrap=True, mat=rim, caps=True)
        i = np.arange((len(xs) - 1) * (across + 4)) % (across + 4)
        m = np.zeros(len(p.mi), bool)
        m[:len(i)] = i < across - 1
        p = p.mat(mat, m)
        if under:
            m[:] = False
            m[:len(i)] = i == across + 1
            p = p.mat(under, m)
        return outward(p)

    def edge(self, side=1, x0=None, x1=None, step=4.0, out=0.0, dz=0.0):
        """points along an edge, `out` metres outside of it and dz above the deck"""
        x0, x1 = self.x0 if x0 is None else x0, self.x1 if x1 is None else x1
        l = self.P if side > 0 else self.S
        x = np.unique(np.concatenate([np.linspace(x0, x1, max(2, int((x1 - x0) / step) + 1)), [p for p in l[:, 0] if x0 < p < x1]]))
        return np.stack([x, (self.y(x, side) + out) * side, self.z(x) + dz], 1)

    def body(self, outline, z0, mat="ship", step=9.0, ch=.05):
        """closed hangar walls over an outline, from z0 (number or function of x) up to the underside of the flight deck"""
        o = ccw(walk(ccw(outline), step, True)[0])
        a = np.asarray(z0(o[:, 0]) if callable(z0) else np.full(len(o), float(z0)))
        return prism(o, a, self.z(o[:, 0]) - self.thick + .05, ch, mat)

    # ---- signs on the deck
    def lay(self, p, up=.03):
        """puts a flat part (made at z = 0) on the deck"""
        q = p.copy()
        q.v[:, 2] += self.z(q.v[:, 0]) + up
        return q

    def line(self, a, b, w=.3, dash=None, mat=None, up=.03):
        """stripe from a to b (x, y). dash: (length, gap)"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        s = np.array([-d[1], d[0]]) * w / 2
        on = [(0, L)] if not dash else [(k, min(k + dash[0], L)) for k in np.arange(0, L, sum(dash))]
        out = []
        for u, v in on:
            t = np.linspace(u, v, max(2, int((v - u) / 3) + 2))[:, None]
            out.append(grid(np.stack([xyz(a + d * t - s, 0), xyz(a + d * t + s, 0)], 1), mat=mat or marking()))
        return self.lay(outup(join(out)), up)

    def ring(self, x, y, r, w=.3, mat=None, up=.03, a0=0, a1=360, n=40):
        o, i = circle(0, 0, r, n, a0, a1), circle(0, 0, max(r - w, 0), n, a0, a1)
        g = grid(np.stack([xyz(i, 0), xyz(o, 0)], 1), mat=mat or marking(), wrap_rows=a1 - a0 >= 360)
        return self.lay(outup(g).move(x, y, 0), up)

    def shape(self, outline, mat=None, up=.03, step=5.0):
        """any flat area"""
        return self.lay(outup(_cap(ccw(outline), 0, mat or marking())), up)

    def text(self, s, x, y, h=10.0, w=None, look="fwd", stroke=None, mat=None, up=.03):
        """letters and digits, read by somebody who looks forward ("fwd", for the stern) or aft ("aft", for the bow)"""
        return self.lay(letters(s, h, w, stroke, mat or marking()).rot("z", -90 if look == "fwd" else 90).move(x, y, 0), up)

    def frame(self, x, y, l, w, t=.22, mat="dark", up=.012):
        """thin joint round a lift or hatch, centred at x, y"""
        o = np.array([(-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2)])
        g = grid(np.stack([xyz(offset(o, -t), 0), xyz(o, 0)], 1), mat=mat, wrap_rows=True)
        return self.lay(outup(g).move(x, y, 0), up)


def outup(p):
    """flat part: all faces look up"""
    t, own = p.tris()
    a, b, c = (p.v[p.lv[t[:, i]]] for i in range(3))
    return p if np.cross(b - a, c - a)[:, 2].sum() >= 0 else p.flip()


# ---- letters: strokes on a field of 4 x 6
FONT = {"0": "10 30 41 45 36 16 05 01 10", "1": "15 26 20", "2": "05 16 36 45 44 00 40", "3": "05 16 36 45 44 33 13|33 42 41 30 10 01", "4": "30 36 02 42", "5": "46 06 03 33 42 41 30 10 01",
        "6": "45 36 16 05 01 10 30 41 42 33 03", "7": "06 46 45 10", "8": "13 04 05 16 36 45 44 33 13 02 01 10 30 41 42 33", "9": "01 10 30 41 45 36 16 05 04 13 43",
        "A": "00 05 16 36 45 40|03 43", "B": "00 06 36 45 44 33 03|33 42 41 30 00", "C": "45 36 16 05 01 10 30 41", "D": "00 06 26 44 42 20 00", "E": "46 06 00 40|03 33", "F": "46 06 00|03 33", "G": "45 36 16 05 01 10 30 41 43 23",
        "H": "00 06|40 46|03 43", "I": "20 26", "J": "46 41 30 10 01", "K": "00 06|46 03|03 40", "L": "06 00 40", "M": "00 06 23 46 40", "N": "00 06 40 46", "O": "10 30 41 45 36 16 05 01 10", "P": "00 06 36 45 44 33 03",
        "Q": "10 30 41 45 36 16 05 01 10|22 40", "R": "00 06 36 45 44 33 03|23 40", "S": "45 36 16 05 04 13 33 42 41 30 10 01", "T": "06 46|26 20", "U": "06 01 10 30 41 46", "V": "06 20 46", "W": "06 10 24 30 46",
        "X": "00 46|06 40", "Y": "06 23 46|23 20", "Z": "06 46 00 40", "-": "13 33", ".": "20 21", "/": "00 46", "\u30a2": "06 46 45 33|24 22 11 00"}


def ribbon(P, w, mat="marking", closed=False):
    """flat stripe of width w along points (x, y) with sharp corners"""
    P = np.asarray(P, float)
    if closed or np.linalg.norm(P[0] - P[-1]) < 1e-6:
        P = P[:-1] if np.linalg.norm(P[0] - P[-1]) < 1e-6 else P
        closed = True
    g = np.stack([xyz(offset(P, w / 2, closed), 0), xyz(offset(P, -w / 2, closed), 0)], 1)
    return outup(grid(g, mat=mat, wrap_rows=closed))


def union(p):
    """flat part with overlapping pieces -> one clean layer without overlaps"""
    from mathutils.geometry import delaunay_2d_cdt
    F = [f.tolist() for f in p.faces()]
    v, _, tri, *_ = delaunay_2d_cdt([Vector(a[:2]) for a in p.v], [], F, 1, 1e-4, False)
    v = np.array([tuple(a) for a in v])
    T = np.array([t for t in tri])
    c = v[T].mean(1)
    ok = np.zeros(len(T), bool)
    for f in F:
        q = p.v[f][:, :2]
        d = np.roll(q, -1, 0) - q
        k = d[:, 0] * (c[:, None, 1] - q[:, 1]) - d[:, 1] * (c[:, None, 0] - q[:, 0])
        ok |= (k > -1e-9).all(1) | (k < 1e-9).all(1)
    T = T[ok]
    return outup(Part(xyz(v, 0), T.tolist(), mat=p.mats[0]))


def letters(s, h=1.0, w=None, stroke=None, mat="marking", gap=.35):
    """flat text in the plane z = 0, reading along +x, centred, letter height h"""
    w = w or h * .58
    st = stroke or h * .16
    out = []
    n = len(s)
    for i, ch in enumerate(s):
        if ch == " ":
            continue
        x0 = (i - (n - 1) / 2) * (w + st + h * gap * .4)
        for l in FONT[ch.upper()].split("|"):
            P = np.array([(int(a[0]) / 4 - .5, int(a[1]) / 6 - .5) for a in l.split()]) * (w - st, h - st)
            out.append(ribbon(P + (x0, 0), st, mat))
    return union(join(out))


# ---------------------------------------------------------------- the ship as a whole
RIGS = dict(AircraftCarrier=dict(length=57.4, main="ship", z=.42, guns=["gunsRow%d_%s" % (k, s) for k in (1, 3, 4, 9, 10, 11, 12) for s in ("left", "right")], live=["gunsRow5_right", "gunsRow6_right", "gunsRow7_right", "gunsRow8_right"], idle="AircraftCarrier_IdleA"),
            Submarine=dict(length=78.7, x=2.25, main="Submarine_Main", z=4.33, guns=["Submarine_MainGun", "Submarine_AntiAirGun"], live=[], idle="Nuclear_Submarine_IdleSurfacedA"))


class Ship:
    """Collects parts in metres and binds them to the game's skeleton.
    s = Ship("Enterprise", 252); s.add(part, "hull"); s.gun("bofors4", (x, y, z), az=-60, el=25); return s.figure(view="35:18")"""

    def __init__(self, name, loa, rig_name="AircraftCarrier", x0=0.0, sink=0.0, **paint):
        """loa: length over all in metres; x0: x of the model's middle; sink: metres that the model lies deeper than its waterline;
        paint: this ship's own materials for the kit's names, e.g. ship=seapaint(...), fit=coat(...), dark=..., wire=..., gunsteel=..."""
        self.paint, self.sink = paint, sink
        self.name, self.loa, self.rig_name, self.x0 = name, loa, rig_name, x0
        self.r = RIGS[rig_name]
        self.k = self.r["length"] / loa
        self.parts, self.place = [], {}
        self.free, self.live = list(self.r["guns"]), list(self.r["live"])
        r = rig(rig_name)["skeletons"][0]
        self.rest = {b: r["world"][i] for i, b in enumerate(r["names"])}

    def units(self, p):
        """metres -> units of the game"""
        return (np.asarray(p, float) - (self.x0, 0, self.sink)) * self.k + (self.r.get("x", 0), 0, self.r["z"])

    def add(self, part, label="ship", bone=None, pivot=None, soft=False):
        """part in metres. bone: a moving bone; pivot: the point (metres) it turns about; soft: all edges stay smooth (men, cloth)"""
        if bone and pivot is not None:
            self.place[bone] = tuple(self.units(pivot))
        for q in part if isinstance(part, (list, tuple)) else [part]:
            if q is not None and len(q.v):
                q = q.copy()
                q.at.setdefault("rest", q.v.copy())
                self.parts.append((q, label, bone or self.r["main"], soft))
        return self

    def gun(self, base, top, pos, az=0.0, el=10.0, h=1.4, bone=None, live=False, label="guns", size=1.0):
        """base: fixed foot (origin on the deck). top: the part that turns, modelled about its trunnion at the origin, barrels along +X; h: height of the trunnion.
        live: one of the guns that the game moves when aircraft are attacked (it then points as the game wants)"""
        pos = np.asarray(pos, float)
        piv = pos + (0, 0, h * size)
        if live and self.live:
            bone = self.live.pop(0)
        elif bone is None:
            bone = self.free.pop(0) if self.free else self.r["main"]
        m = np.eye(4)
        if live:
            m[:3, :3] = self.rest[bone][:3, :3]
        else:
            m[:3, :3] = rot("z", az) @ rot("y", -el)
        m[:3, :3] *= size
        m[:3, 3] = piv
        b = np.eye(4)
        yaw = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        b[:3, :3], b[:3, 3] = rot("z", yaw) * size, pos
        self.add(base.xf(b) if base is not None else None, label)
        if bone == self.r["main"]:
            self.add(top.xf(m), label)
        else:
            self.add(top.xf(m), label, bone, piv)
        return self

    def figure(self, angle=38, count=False, **show):
        """the finished Figure; count: prints the triangles of every label; show: hints for the picture (view, ground, anim)"""
        if count:
            n = {}
            for p, label, *_ in self.parts:
                n[label] = n.get(label, 0) + len(p.lv) - 2 * (len(p.fs) - 1)
            print("TRIANGLES", ", ".join("%s %d" % (k, v) for k, v in sorted(n.items(), key=lambda x: -x[1])))
        f = Figure(self.name, self.rig_name, place=self.place)
        groups = {}
        for p, label, bone, soft in self.parts:
            groups.setdefault((label, bone, soft), []).append(p)
        for (label, bone, soft), ps in groups.items():
            for q in ps:
                q.mats = [self.paint.get(m, m) for m in q.mats]
            p = join(ps)
            p.v = self.units(p.v)
            p.sm[:] = True
            f.add(p if soft else crisp(p, angle), label, bone)
        f.show = {**dict(ground="sea", anim=self.r["idle"], z=0), **show}
        return f


# ---------------------------------------------------------------- guns: every one gives (base, top, height of the trunnion) for Ship.gun / Ship.guns
def barrel(L, r0, r1=None, x0=0.0, jacket=.35, muzzle=0.0, seg=8, mat="gunsteel"):
    """gun tube along +X from x0; jacket: share of the length that is thicker; muzzle: length of a flash hider"""
    r1 = r1 or r0 * .6
    p = [(r0, x0), (r0, x0 + L * jacket), (r1 * 1.12, x0 + L * jacket + r0 * .7), (r1, x0 + L - muzzle)]
    p += [(r1 * 1.8, x0 + L), (r1 * .9, x0 + L), (r1 * .7, x0 + L - r1 * 2)] if muzzle else [(r1, x0 + L), (r1 * .6, x0 + L), (r1 * .55, x0 + L - r1 * 2)]
    return lathe(p, seg, mat, "x", caps=True)


def mount(tubes=((0, 0),), L=2.6, r=.07, r1=None, h=1.4, foot=(1.0, .3), breech=(.9, .4, .4), jacket=.35, muzzle=0.0, shield=None, feed=None, seats=1, deckplate=0.0, paint="fit", steel="gunsteel", seg=8, lite=False):
    """open gun mount. tubes: (y, z) of every barrel about the trunnion; L, r, r1: barrel; foot: radius and height of the ring; breech: length, width, height;
    shield: (x, width, height, gap in the middle[, sides folded back]); feed: "clips" "drum" "box"; seats: layers' seats at the sides; deckplate: radius of a turning platform; lite: few triangles, for small guns in numbers"""
    ys = [t[0] for t in tubes]
    w = max(ys) - min(ys) + breech[1]
    f, k = foot
    c1, c2 = (0, 0) if lite else (.05, .02)
    base = [lathe([(f, 0), (f * .6, k)], 8, paint)] if lite else [cyl(f, k, 18, paint), cyl(f * .8, k + .06, 14, paint)]
    if deckplate:
        base.append(cyl(deckplate, .08, 20, paint).move(0, 0, .1))
    side = w / 2 + .06
    c = min(.5, f * .5)
    cheek = np.array([(-c, k), (c * .9, k), (.22, h + .16), (-.22, h + .16)])
    for s in (-1, 1):
        base.append(plate(cheek, .09, paint).move(0, s * (side + .05), 0))
    base.append(block((-c * .8, -side * .8, k), (c * .8, side * .8, k + (h - k) * .4), c1, paint))
    if seats:
        for s in (-1, 1):
            y = s * (side + .42)
            base += [block((-.5, y - .2, h - .72), (-.1, y + .2, h - .65), .02, paint), block((-.55, y - .2, h - .65), (-.48, y + .2, h - .25), .02, paint), bars([(-.3, y, h - .7), (.35, s * side, h - .1)], [(-.1, s * side, k + .1), (.35, y + s * .1, h - .1)], .035, 4, paint),
                     cyl(.17, .04, 10, steel, "x").move(.33, y, h - .1)]
    b = breech
    top = [barrel(L, r, r1, .1, jacket, muzzle, seg, steel).move(0, y, z) for y, z in tubes]
    top.append(cyl(.12, 2 * side + .1, 6 if lite else 10, paint, "y").move(0, -side - .05, 0))
    groups = []
    for y in sorted(set(ys)):                                   # barrels close together share one breech
        if groups and y - groups[-1][-1] < b[1] * 1.05:
            groups[-1].append(y)
        else:
            groups.append([y])
    zs = [t[1] for t in tubes]
    for g in groups:
        y0, y1 = g[0] - b[1] / 2, g[-1] + b[1] / 2
        top.append(block((-b[0] * .7, y0, min(zs) - b[2] / 2), (b[0] * .3 + .1, y1, max(zs) + b[2] / 2), c1 * .8, paint))
        top.append(block((-b[0] * .95, y0 + b[1] * .2, min(zs) - b[2] * .25), (-b[0] * .7, y1 - b[1] * .2, max(zs) + b[2] * .25), c2, steel))
        for y in g:
            if feed == "clips":
                top.append(block((-b[0] * .5, y - .07, max(zs) + b[2] / 2), (-b[0] * .1, y + .07, max(zs) + b[2] / 2 + .38), c2, steel))
            elif feed == "drum":
                top.append(cyl(.2, .2, 8 if lite else 12, steel, "x").move(-.15, y, max(zs) + b[2] / 2 + .17))
            elif feed == "box":
                top.append(block((-.18, y - .05, max(zs) + b[2] / 2 - .02), (.08, y + .05, max(zs) + b[2] / 2 + .34), c2, steel))
    if shield:
        x, W, H, gap = shield[:4]
        sides = shield[4] if len(shield) > 4 else 0
        for s in (-1, 1):
            top.append(block((x, s * gap / 2, -H * .5), (x + .035, s * W / 2, H * .5), 0, paint))
            if sides:
                top.append(plate([(0, -H * .5), (-sides, -H * .35), (-sides, H * .35), (0, H * .5)], .035, paint).rot("z", -s * 18).move(x, s * W / 2, 0))
        top.append(block([(x, -gap / 2, H * .22), (x, -gap / 2, -H * .5)], [(x + .035, gap / 2, H * .5), (x + .035, gap / 2, -H * .22)], 0, paint))
    return join(base), join(top), h


def turret(tubes=((-.5, 0), (.5, 0)), L=4.0, r=.13, h=1.5, size=(4.6, 3.8, 2.1), front=.35, back=.12, round=.8, paint="fit", steel="gunsteel", dome=0.0, seg=8, hood=2):
    """closed gun house. size: length, width, height; front, back: how far the walls lean in towards the roof as a share of the length; round: corner radius; dome: roof bulge; hood: number of sighting hoods"""
    l, w, H = size
    o = plan(-l * .5, l * .5, w / 2, aft=round, fwd=round, n=5)
    lean = lambda x, k: np.where(x > 0, x * (1 - 2 * front * k), x * (1 - 2 * back * k))
    side = lambda k: 1 - .14 * k
    lev = [(.12, 0), (H * .42, .10), (H * .80, .55), (H * .96, .90), (H, 1.0)]
    S = [np.c_[lean(o[:, 0], k), o[:, 1] * side(k), np.full(len(o), z)] for z, k in lev]
    S.insert(0, S[0] * (.96, .96, 0) + (0, 0, .04))
    rf = S[-1] * (.90, .90, 1) + (0, 0, .05 + dome)
    base = [cyl(w * .44, .16, 24, paint), grid(np.array(S + [rf]), wrap=True, mat=paint), _cap(rf[:, :2], rf[0, 2], paint)]
    zr = H + .05 + dome
    base += [block((-l * .16, s * w * .2 - .3, zr - .04), (-l * .16 + .62, s * w * .2 + .3, zr + .07), .03, paint) for s in (-1, 1)]
    base += [cyl(.05, .5, 5, paint, "y").move(-l * .16 - .02, s * w * .2 - .25, zr + .05) for s in (-1, 1)]
    for s in (-1, 1)[:hood]:
        base.append(block([(l * .02, s * w * .36 - .24, H * .74)], [(l * .02 + .75, s * w * .36 + .24, H * 1.0 + .16)], .07, paint))
        base.append(block([(l * .02 + .74, s * w * .36 - .15, H * .84)], [(l * .02 + .77, s * w * .36 + .15, H * .95)], 0, "dark"))
    xb = float(lean(np.array([-l * .5]), .1)[0])
    base.append(door((xb - .02, w * .16, .22), (-1, 0, -.02), .62, H * .62, paint))
    xs = np.arange(-l * .25, l * .2, .42)
    if len(xs):
        base.append(pair(bars([(-l * .1, w * side(.4) / 2 + .1, .3)] * 2 + [(-l * .1 + .4, w * side(.4) / 2 + .1, .3)] * 0, [(-l * .1, w * side(.6) / 2 + .1, H * .8)] * 2, .02, 3, paint)))
        base.append(pair(bars([(-l * .1 - .2, w * .5 * side(z / H * .6) + .07, z) for z in np.arange(.35, H * .9, .33)], [(-l * .1 + .2, w * .5 * side(z / H * .6) + .07, z) for z in np.arange(.35, H * .9, .33)], .022, 3, paint)))
    top = []
    xf = l * .5 * (1 - 2 * front * min(h / H, 1) ** 1.6)
    for y, z in tubes:                                          # canvas bag, slot plate, tube
        base.append(block((xf - .5, y - r * 2.6, h - r * 3.2), (xf + .03, y + r * 2.6, min(h + r * 5.5, H * .96)), .03, "dark"))
        top += [barrel(L, r, None, l * .3, .25, 0, seg, steel).move(0, y, z), lathe([(r * 2.3, xf - .35), (r * 2.4, xf + .08), (r * 1.7, xf + .3), (r * 1.2, xf + .42)], 10, coat("#2b2d2e", .9), "x").move(0, y, z)]
    return join(base), join(top), h


def casemate(L=8.0, r=.32, R=2.0, H=2.6, h=1.4, paint="fit", steel="gunsteel", seg=10):
    """gun in the side of the hull: a round shield that shows half, with one barrel"""
    o = circle(0, 0, R, 18)
    base = [prism(o * 1.12, -.25, .05, .05, paint), prism(o, .05, H, .1, paint), prism(o * 1.12, H, H + .22, .05, paint)]
    base.append(block((R * .72, -r * 2.6, h - r * 3), (R * 1.02, r * 2.6, h + r * 4), .05, "dark"))
    return join(base), join([barrel(L, r, r * .62, R * .5, .4, 0, seg, steel), lathe([(r * 2.0, R * .8), (r * 2.1, R * 1.05), (r * 1.3, R * 1.3)], 12, coat("#3a3c3d", .9), "x")]), h


GUNS = dict(                                                    # (function, settings); real sizes in metres
    bofors4=(mount, dict(tubes=((-.74, 0), (-.5, 0), (.5, 0), (.74, 0)), L=2.6, r=.09, r1=.045, h=1.5, foot=(1.5, .3), breech=(1.2, .34, .5), muzzle=.18, feed="clips", deckplate=1.8, seg=6)),
    bofors2=(mount, dict(tubes=((-.12, 0), (.12, 0)), L=2.6, r=.09, r1=.045, h=1.5, foot=(1.0, .3), breech=(1.2, .34, .5), muzzle=.18, feed="clips", deckplate=1.3, seg=6)),
    bofors=(mount, dict(L=2.5, r=.09, r1=.045, h=1.3, foot=(.7, .25), breech=(1.1, .3, .45), muzzle=.18, feed="clips", shield=(.35, 1.7, 1.1, .3, .4), seg=6)),
    oerlikon=(mount, dict(L=1.6, r=.06, r1=.035, h=1.45, foot=(.32, .9), breech=(.8, .18, .2), jacket=.3, feed="drum", shield=(.2, 1.15, 1.0, .22), seats=0, seg=5, lite=True)),
    oerlikon2=(mount, dict(tubes=((-.12, 0), (.12, 0)), L=1.6, r=.06, r1=.035, h=1.45, foot=(.36, .9), breech=(.8, .2, .2), jacket=.3, feed="drum", shield=(.2, 1.3, 1.0, .5), seats=0, seg=5, lite=True)),
    type96x2=(mount, dict(tubes=((-.13, 0), (.13, 0)), L=1.7, r=.06, r1=.035, h=1.3, foot=(.7, .3), breech=(.8, .22, .26), muzzle=.2, feed="box", seg=5, lite=True)),
    type96x3=(mount, dict(tubes=((-.26, 0), (0, 0), (.26, 0)), L=1.7, r=.06, r1=.035, h=1.3, foot=(.75, .3), breech=(.8, .22, .26), muzzle=.2, feed="box", seg=5, lite=True)),
    pompom8=(mount, dict(tubes=tuple((y, z) for y in (-.9, -.3, .3, .9) for z in (-.17, .17)), L=1.7, r=.075, r1=.045, h=1.5, foot=(1.5, .35), breech=(1.3, .36, .4), muzzle=.2, deckplate=1.9, seg=6)),
    pompom4=(mount, dict(tubes=tuple((y, z) for y in (-.3, .3) for z in (-.17, .17)), L=1.7, r=.075, r1=.045, h=1.4, foot=(1.1, .35), breech=(1.3, .36, .4), muzzle=.2, deckplate=1.4, seg=6)),
    us5in38=(mount, dict(L=4.5, r=.21, r1=.115, h=2.0, foot=(1.35, .4), breech=(2.6, .75, .75), deckplate=1.7, seg=10)),
    us5in25=(mount, dict(L=2.9, r=.21, r1=.125, h=1.75, foot=(1.1, .35), breech=(2.2, .7, .7), seg=10)),
    jp12cm2=(mount, dict(tubes=((-.42, 0), (.42, 0)), L=4.9, r=.19, r1=.105, h=1.9, foot=(1.6, .4), breech=(2.2, .62, .7), deckplate=2.1, seg=10)),
    jp127x2=(mount, dict(tubes=((-.42, 0), (.42, 0)), L=4.6, r=.21, r1=.115, h=1.9, foot=(1.6, .4), breech=(2.4, .66, .75), deckplate=2.1, shield=(.7, 3.6, 2.0, 1.5, .9), seg=10)),
    de105x2=(mount, dict(tubes=((-.36, 0), (.36, 0)), L=6.0, r=.18, r1=.09, h=2.0, foot=(1.5, .4), breech=(2.2, .6, .7), deckplate=2.0, shield=(.9, 3.8, 2.2, 1.3, 1.2), seg=10)),
    uk4in2=(mount, dict(tubes=((-.36, 0), (.36, 0)), L=4.4, r=.17, r1=.09, h=1.8, foot=(1.5, .4), breech=(2.0, .6, .6), deckplate=1.9, shield=(.7, 3.4, 2.1, 1.3, 1.2), seg=10)),
    uk45in2=(turret, dict(L=4.4, r=.19, h=1.35, size=(5.0, 4.4, 1.9), front=.2, back=.15, round=1.5)),
    ak726=(turret, dict(L=3.6, r=.12, tubes=((-.35, 0), (.35, 0)), h=1.5, size=(4.6, 3.4, 2.4), front=.22, back=.2, round=1.5, dome=.25)),
    jp20cm=(casemate, dict(L=8.6, r=.34)), gun15cm=(casemate, dict(L=6.5, r=.26, R=1.7, H=2.3)),
    gun15cm2=(turret, dict(L=6.2, r=.24, tubes=((-.55, 0), (.55, 0)), h=1.5, size=(5.6, 4.4, 2.4), front=.15, back=.05, round=1.0)))


def gun(kind, paint=None, steel=None, **kw):
    """one of GUNS (settings can be changed by name) -> base, top, trunnion height"""
    f, d = GUNS[kind]
    return f(**{**d, **({"paint": paint} if paint else {}), **({"steel": steel} if steel else {}), **kw})


def _ship_guns(self, kind, spots, el=12, tub=None, wall=1.1, tubmat="ship", floor="fit", live=False, label="guns", **kw):
    """guns of one kind at spots (x, y, z of the platform, direction in degrees: 0 ahead, 90 to port, -90 to starboard[, elevation]).
    tub: radius of a round splinter shield; kw: settings for gun()"""
    if not hasattr(self, "_made"):
        self._made = {}
    key = repr((kind, sorted(kw.items())))
    if key not in self._made:
        self._made[key] = gun(kind, **kw)
    b, t, h = self._made[key]
    for q in spots:
        if tub:
            self.add(globals()["tub"](circle(q[0], q[1], tub, 18), q[2] - .12, q[2] + wall, .07, tubmat, .12, floor), "tubs")
        self.gun(b, t, q[:3], q[3], q[4] if len(q) > 4 else el, h, live=live, label=label)
    return self


Ship.guns = _ship_guns


# ---------------------------------------------------------------- deckhouses, windows, fittings
def windows(o, z, h=.9, w=.85, gap=.22, sel=None, glass=GLASS, frame="fit", closed=True, out=.0):
    """row of windows along an outline (x, y) at height z of the sill. sel(x, y, nx, ny) -> bool chooses the places"""
    P, T = walk(o, w + gap, closed)
    H, _ = walk(o, (w + gap) / 2, closed)
    D = (np.roll(P, -1, 0) - P) if closed else P[1:] - P[:-1]
    Q = (P + np.roll(P, -1, 0)) / 2 if closed else (P[:-1] + P[1:]) / 2
    Q = np.array([H[np.argmin(np.linalg.norm(H - q, axis=1))] if np.min(np.linalg.norm(H - q, axis=1)) < .2 else q for q in Q])
    M = []
    for q, d in zip(Q, D):
        l = np.linalg.norm(d)
        if l < w * .6:
            continue
        d = d / l
        n = np.array([d[1], -d[0]])
        if sel is None or sel(q[0], q[1], n[0], n[1]):
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 3] = (d[0], d[1], 0), (-n[0], -n[1], 0), (q[0] + n[0] * out, q[1] + n[1] * out, z)
            M.append(m)
    f, t = .07, .13
    one = join([block([(-w / 2 - f, -t, -f), (-w / 2 - f, -t, h), (-w / 2 - f, -t, 0), (w / 2, -t, 0)], [(w / 2 + f, .02, 0), (w / 2 + f, .02, h + f), (-w / 2, .02, h), (w / 2 + f, .02, h)], 0, frame),
                block((-w / 2, -.01, 0), (w / 2, .1, h), 0, glass)])
    return stamp(one, M)


def ports(P, N, r=.2, rim="fit", glass=GLASS):
    """round scuttles at points P with outward directions N"""
    one = join([lathe([(r * 1.4, 0), (r * 1.25, .06), (r * .95, .012)], 8, rim, "x"), lathe([(r, .015), (0, .02)], 8, glass, "x")])
    return stamp(one, [at(p, n) for p, n in zip(P, N)])


def scuttles(line, z, step=2.4, closed=False, skip=.15, seed=0, r=.2, rim="ship", side=0):
    """row of round windows along a wall in plan (x, y). z: number or function of x; skip: share that is missing"""
    P, T = walk(line, step, closed)
    Q = P + T * step / 2 if closed else P[:-1] + T[:-1] * step / 2
    T = T[:len(Q)]
    N = np.c_[T[:, 1], -T[:, 0], np.zeros(len(Q))]
    if not closed and (N[:, 1] * Q[:, 1]).sum() < 0:
        N = -N
    ok = np.random.default_rng(seed).random(len(Q)) >= skip
    return ports(xyz(Q[ok], z(Q[ok, 0]) if callable(z) else z), N[ok], r, rim)


def door(pos, n, w=.75, h=1.8, mat="fit"):
    """steel door on a wall at pos (foot), facing n"""
    one = join([block((-.02, -w / 2 - .07, -.07), (.05, w / 2 + .07, h + .07), .02, mat), block((.02, -w / 2, 0), (.085, w / 2, h), .03, mat), block([(.08, -w * .42, h * k) for k in (.15, .5, .85)], [(.13, -w * .1, h * k + .06) for k in (.15, .5, .85)], 0, "gunsteel")])
    return one.xf(at(pos, n))


def house(o, z0, z1, mat="ship", roof="fit", port=None, win=None, doors=(), wall=0.0, over=0.0, ch=.08, lean=0.0, belt=0.0, glass=GLASS):
    """deckhouse over an outline. port: (height above the floor, distance) row of scuttles; win: dict for windows(), with z above the floor;
    doors: list of points on the outline; wall: height of a bulwark on the roof; over: the roof hangs over by this much; belt: height of a rubbing strip"""
    o = ccw(o)
    out = [prism(o, z0, z1, ch, mat, roof, lean=lean)]
    if over:
        out.append(prism(offset(o, over), z1 - .12, z1 + .04, .03, mat, roof))
    if wall:
        out.append(tub(offset(o, over), z1 - .04, z1 + wall, .07, mat, .09, roof))
    if port:
        P, T = walk(o, port[1], True)
        N = np.c_[T[:, 1], -T[:, 0], np.zeros(len(P))]
        P2 = P + T * port[1] * .5
        ok = np.abs(T @ np.array([1., 0])) > .55
        for d in doors:
            ok &= np.linalg.norm(P2 - np.asarray(d[:2], float), axis=1) > .95
        out.append(ports(xyz(P2[ok], z0 + port[0]), N[ok]))
    if win:
        w = dict(win)
        out.append(windows(o, z0 + w.pop("z", 1.2), glass=glass, **w))
    for d in doors:
        i = np.argmin([np.linalg.norm(np.asarray(d[:2]) - (a + b) / 2) for a, b in zip(o, np.roll(o, -1, 0))])
        a, b = o[i], np.roll(o, -1, 0)[i]
        t = (b - a) / np.linalg.norm(b - a)
        q = a + t * np.clip((np.asarray(d[:2]) - a) @ t, .5, max(.5, np.linalg.norm(b - a) - .5))
        out.append(door((q[0], q[1], z0 + .15), (t[1], -t[0], 0)))
    if belt:
        out.append(prism(offset(o, .06), z0 + belt, z0 + belt + .12, .03, mat, mat, True))
    return join(out)


def balcony(o, z, wall=1.05, thick=.14, mat="ship", floor="fit", kind="wall", brackets=None, t=.06):
    """platform round a bridge or mast. kind: wall (bulwark), rail (open guard rail), none. brackets: outline of the wall below to hold it"""
    o = ccw(o)
    if kind == "wall":
        out = [tub(o, z - thick, z + wall, t, mat, thick, floor)]
    else:
        out = [prism(o, z - thick, z, .03, mat, floor)]
        if kind == "rail":
            out.append(rail(xyz(offset(o, -.08), z), wall, 1.6, closed=True))
    if brackets is not None:
        P, T = walk(o, 2.2, True)
        c = np.asarray(brackets, float)
        d = np.roll(c, -1, 0) - c
        B = []
        for p in P:
            t = np.clip(((p - c) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            q = c + d * t[:, None]
            i = np.argmin(np.linalg.norm(q - p, axis=1))
            if .35 < np.linalg.norm(q[i] - p) < 4:
                B.append((q[i], p))
        if B:
            a, b = np.array([x[0] for x in B]), np.array([x[1] for x in B])
            l = np.linalg.norm(b - a, axis=1)
            out.append(bars(xyz(a, z - thick - l * .7), xyz(a + (b - a) * .92, z - thick), .06, 4, mat))
    return join(out)


def funnel(x, y, l, w, z0, z1, rake=0.0, k=3.0, taper=.9, mat="ship", cap="#141516", lip=.18, seg=28, uptakes=3, pipes=2, grill=True, capdepth=1.6, rib=0.0, walkway=None):
    """smoke stack of length l and width w round (x, y). k: 2 oval .. 5 boxy; rake: how far the top lies aft; cap: colour of the top; uptakes: openings inside; pipes: steam pipes on the fore and aft side; rib: distance of upright stiffeners; walkway: height (0..1) of a gallery with a rail"""
    o = ring(seg, 1.0, k=k)
    H = z1 - z0
    f = lambda t, g=0.0: np.c_[x - rake * t + o[:, 0] * (l / 2 * (1 - (1 - taper) * t) + g), y + o[:, 1] * (w / 2 * (1 - (1 - taper) * t) + g), np.full(seg, z0 + H * t)]
    c = 1 - capdepth / H
    out = [grid(np.array([f(0), f(.33), f(.66), f(c)]), wrap=True, mat=mat), grid(np.array([f(c), f(1 - lip / H * 2), f(1 - lip / H * 1.5, lip * .5), f(1, lip * .5), f(1, -.1), f(c, -.12)]), wrap=True, mat=coat(cap, .7)), _cap(f(c, -.1)[:, :2], z0 + H * c, "dark")]
    out.append(grid(np.array([f(t, g) for t, g in ((.45, 0), (.45, .07), (.47, .07), (.47, 0))]), wrap=True, mat=mat))
    if grill:
        t = f(1, 0)
        i = np.arange(1, seg // 2)
        out.append(bars(t[i], t[-i] * (1, 1, 1), .05, 4, "dark"))
        out.append(bars([(x - rake - l * .4, y, z1)], [(x - rake + l * .4, y, z1)], .05, 4, "dark"))
    for j in range(uptakes - 1):
        u = x - rake + l * taper * ((j + 1) / uptakes - .5)
        out.append(block((u - .06, y - w * .42, z0 + H * c), (u + .06, y + w * .42, z1 - .25), 0, "dark"))
    for j in range(pipes):
        for s in (1, -1):
            yy = y + (j - (pipes - 1) / 2) * .55
            a = np.array([x + s * (l / 2 + .16), yy, z0])
            b = np.array([x - rake + s * (l / 2 * taper + .16), yy, z1 + .5])
            out.append(bars([a], [b], .12, 6, mat))
    if rib:
        P, T = walk(f(0)[:, :2], rib, True)
        q = (P - (x, y)) / (l / 2, w / 2)
        top_ = (P - (x, y)) * (1 - (1 - taper) * c) + (x - rake * c, y)
        out.append(bars(xyz(P, z0), xyz(top_, z0 + H * c), .07, 4, mat))
    if walkway:
        a, b = f(walkway, 0)[:, :2], f(walkway, .95)[:, :2]
        z = z0 + H * walkway
        out += [grid(np.stack([xyz(a, z), xyz(b, z), xyz(b, z - .09), xyz(a, z - .09)]), wrap=True, mat=mat), rail(xyz(b, z), 1.05, 1.8, closed=True), bars(xyz(a, z - .9)[::2], xyz(b, z - .06)[::2], .05, 4, mat)]
    s = np.linspace(.03, .97, max(4, int(H / .45)))                    # foot rungs
    A = np.c_[x - rake * s + l * .18, y + (w / 2 * (1 - (1 - taper) * s) + .1), z0 + H * s]
    out.append(pair(bars(A - (.2, y, 0), A + (.2, -y, 0), .022, 3, mat)).move(0, y, 0))
    return join(out)


def sidefunnel(x, y, z, l=16.0, w=4.6, reach=7.5, drop=5.0, side=-1, up=False, mat="ship", cap="#1a1b1c", rib=2.0, k=4.0, seg=28):
    """funnel that leaves the side of the ship at (x, y, z) and bends down (Japanese carriers) or up. l: its length along the ship, w: its thickness, reach: how far it stands out, drop: how far it goes down"""
    s = -1 if not up else 1
    ctl = np.array([(-1.5, 0), (reach * .45, .02 * s * drop), (reach * .82, s * drop * .22), (reach * 1.0, s * drop * .55), (reach * 1.04, s * drop)])
    t = np.linspace(0, 1, 5)
    u = np.linspace(0, 1, 13)
    P = np.stack([spline_table(np.c_[t, ctl], 60)[:, i] for i in (1, 2)], 1)
    P = np.stack([np.interp(u, np.linspace(0, 1, 60), P[:, i]) for i in (0, 1)], 1)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    o = ring(seg, 1.0, k=k)
    def loop(i, g=0.0, push=0.0):
        n = np.array([-T[i][1], T[i][0]])
        c = P[i] + T[i] * push
        b = o[:, 1] * (w / 2 + g)
        return np.stack([x + o[:, 0] * (l / 2 + g), side * (abs(y) + c[0] + n[0] * b), z + c[1] + n[1] * b], 1)
    S = [loop(i) for i in range(13)]
    out = [outward(grid(np.array(S[:-2] + [loop(10, .0)]), wrap=True, mat=mat)), outward(grid(np.array([loop(10, .02), loop(12, .02), loop(12, .22, -.35), loop(12, .22), loop(12, -.12), loop(10, -.15)]), wrap=True, mat=coat(cap, .7)))]
    e = loop(11, -.12)
    out.append(grid(np.array([[e[j], e[-j - 1]] for j in range(seg // 2)]), mat="dark"))
    j = np.arange(1, seg // 2 - 1)
    m = loop(12, -.05)
    q = np.arange(seg // 4 - 5, seg // 4 + 6)
    out.append(bars(m[1:seg // 2:2], m[-2:-seg // 2 - 1:-2], .06, 4, mat))
    if rib:
        out += [tube(loop(i, .06), .09, 4, mat, closed=True) for i in (3, 5, 7, 9)]
        for d in np.arange(-l * .36, l * .37, rib * 1.7):       # stiffeners along the duct
            i = int(np.argmin(np.abs(o[:, 0] * l / 2 - d) + (o[:, 1] < 0) * 99))
            out.append(tube(np.array([loop(a, .03)[i] for a in range(2, 11)]), .07, 4, mat))
    a, b = np.array([x - l * .3, x + l * .3]), side * (abs(y) + .2)
    out.append(bars(np.c_[a, [b] * 2, [z + s * (drop + .5) * (1 if not up else -.6)] * 2], np.c_[a, [side * (abs(y) + reach * .7)] * 2, [z + s * drop * .25 - w * .42] * 2], .16, 6, mat))
    return join(out)


def mantlets(line, z, h=.95, w=.36, t=.17, color="#cfc8b4", closed=False, out=.05):
    """rolled hammocks tied to a bulwark as splinter protection (Japanese bridges). line: plan points of the bulwark"""
    P, T = walk(line, w / 3, closed)
    N = np.c_[T[:, 1], -T[:, 0]]
    if not closed and (N * (P - P.mean(0))).sum() < 0:
        N = -N
    k = out + t * np.array([0, 1, 1])[np.arange(len(P)) % 3]
    a = lambda e, f: xyz(P + N * (k * f + (1 - f) * out)[:, None], z + e)
    m = coat(color, .9, var=.18)
    g = grid(np.stack([a(0, .2), a(.10 * h, 1), a(.9 * h, 1), a(h, .2)]), mat=m, wrap=closed)
    c = (P.mean(0)[0], P.mean(0)[1], z + h / 2)
    i = np.arange(1, len(P) - 1, 3)
    e = np.repeat([.3, .7], len(i)) * h + z
    q = np.concatenate([P[i] + N[i] * (out + t + .012)] * 2)
    v = np.concatenate([P[i + 1] + N[i + 1] * (out + t + .012)] * 2)
    return join([outward_from(g, c), bars(xyz(q, e), xyz(v, e), .02, 3, "wire")])


def crest(r=1.0, petals=16, mat=None):
    """round flower crest (the chrysanthemum on Japanese bows), facing +X"""
    m = mat or coat("#a8843c", .3, .9, .5)
    p = np.array([(0, .0), (.16, .20), (.20, .72), (.10, .93), (0, .98), (-.10, .93), (-.20, .72), (-.16, .20)]) * r
    one = join([_cap(ccw(p), .10 * r, m), grid(np.stack([xyz(p, 0), xyz(p, .10 * r)]), wrap=True, mat=m)])
    f = join([one.rot("z", 360 / petals * i) for i in range(petals)] + [cyl(r * .17, r * .18, 14, m)])
    return f.xf(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]))


def tripod(x, y, z0, z1, spread=(3.0, 2.2), r=.28, r2=.2, aft=True, mat="ship"):
    """mast with two raking legs; spread: (distance along, half distance across) of their feet"""
    s = -1 if aft else 1
    t = z0 + (z1 - z0) * .8
    return join([bars([(x, y, z0)], [(x, y, z1)], r, 10, mat, r2), bars([(x + s * spread[0], y + k * spread[1], z0) for k in (-1, 1)], [(x, y, t)] * 2, r * .75, 8, mat, r2 * .8)])


def yard(x, y, z, w=6.0, r=.07, gaffs=3, mat="fit", z1=None):
    """crosstree with signal halyards down to z1"""
    out = [bars([(x, y - w / 2, z)], [(x, y, z)], r * .6, 6, mat, r), bars([(x, y, z)], [(x, y + w / 2, z)], r, 6, mat, r * .6), bars([(x, y - w * .28, z), (x, y + w * .28, z)], [(x, y, z + w * .12)] * 2, r * .4, 3, mat)]
    if z1 is not None:
        k = np.array([-.46, -.36, -.26, .26, .36, .46][:2 * gaffs]) * w
        out.append(bars([(x, y + a, z) for a in k], [(x, y + a * .7, z1) for a in k], .02, 3, "wire"))
    return join(out)


def dish(r=1.2, depth=.32, mat="fit", feed=True, solid=False):
    """parabolic radar looking along +X, axis at the origin"""
    m = mat if solid else mesh_net("#5d666c", .16, .3)
    t = np.linspace(0, 1, 5)
    a = lathe([(r * x, -depth * r * (1 - x * x) * 1.0) for x in t], 16, m, "x")
    a.uv = a.v[a.lv][:, 1:]
    out = [a, tube(np.array([(0, r * math.cos(k), r * math.sin(k)) for k in np.linspace(0, 2 * np.pi, 16, endpoint=False)]), .035, 4, mat, closed=True),
           bars([(-depth * r, 0, 0)] * 2, [(-depth * r * .1, 0, r * .8), (-depth * r * .1, 0, -r * .8)], .03, 4, mat), block((-depth * r - .35, -.2, -.25), (-depth * r, .2, .25), .04, mat)]
    if feed:
        out += [bars([(0, 0, -r)] * 1 + [(0, 0, r)], [(r * .7, 0, 0)] * 2, .025, 4, mat), block((r * .62, -.07, -.09), (r * .8, .07, .09), .02, mat)]
    return join(out)


def mattress(w=5.2, h=4.6, cells=(8, 7), mat="fit", dipoles=True, depth=.45, curve=0.0):
    """flat lattice radar looking along +X, centred at the origin; curve: cylinder shape in plan (metres of depth)"""
    ny, nz = cells
    Y, Z = np.linspace(-w / 2, w / 2, ny + 1), np.linspace(-h / 2, h / 2, nz + 1)
    X = lambda y: curve * (y / (w / 2)) ** 2
    out = [bars([(X(y), y, -h / 2) for y in Y], [(X(y), y, h / 2) for y in Y], .035, 4, mat), bars([(X(a), a, z) for z in Z for a in Y[:-1]], [(X(b), b, z) for z in Z for b in Y[1:]], .035, 4, mat)]
    k = [-.3, .3]
    out.append(bars([(0, w * a, h * b) for a in k for b in k], [(-depth, 0, h * b * .5) for a in k for b in k], .05, 4, mat))
    out.append(block((-depth - .3, -.3, -h * .28), (-depth, .3, h * .28), .05, mat))
    n = mesh_net("#6a7277", .3, .16)
    g = grid([[(X(y), y, z) for y in Y] for z in (-h / 2, h / 2)], mat=n)
    g.uv = g.v[g.lv][:, 1:]
    out.append(g)
    if dipoles:
        yy, zz = np.meshgrid((Y[1:] + Y[:-1]) / 2, (Z[1:] + Z[:-1]) / 2)
        q = np.stack([np.array([X(a) for a in yy.ravel()]) + .22, yy.ravel(), zz.ravel()], 1)
        out.append(bars(q - (0, 0, h / nz * .36), q + (0, 0, h / nz * .36), .028, 3, mat))
        out.append(bars(q - (.22, 0, 0), q, .02, 3, mat))
    return join(out)


def bar_radar(w=4.0, h=1.0, mat="fit", depth=.6):
    """search radar with a long curved reflector, looking along +X"""
    t = np.linspace(-1, 1, 9)
    P = np.array([[(-depth * (1 - (z * 2) ** 2) * .25 + (abs(y) ** 2) * .22 * w * .3, y * w / 2, z * h) for y in t] for z in np.linspace(-.5, .5, 5)])
    g = grid(P, mat=mesh_net("#6a7277", .22, .3))
    out = [g, bars(P[0, :-1], P[0, 1:], .035, 4, mat), bars(P[-1, :-1], P[-1, 1:], .035, 4, mat), bars(P[0, ::2], P[2, ::2], .03, 4, mat), bars(P[2, ::2], P[-1, ::2], .03, 4, mat),
           bars([(-.2, 0, -h * .3)], [(depth * 1.3, 0, -h * .1)], .05, 4, mat), block((depth * 1.2, -.12, -h * .1 - .12), (depth * 1.4, .12, -h * .1 + .12), .03, mat), block((-.45, -.35, -h * .3), (-.1, .35, h * .25), .05, mat)]
    return join(out)


def director(mat="ship", size=(3.0, 2.6, 2.3), arms=4.6, ant=None):
    """gun director with range finder arms across; looks along +X; stands on z = 0. ant: a radar part on its roof"""
    l, w, h = size
    o = plan(-l / 2, l / 2, w / 2, aft=.5, fwd=.7, n=4)
    out = [cyl(w * .36, .5, 16, mat), prism(o, .5, .5 + h, .12, mat, lean=.12), cyl(.24, arms, 10, mat, "y").move(l * .08, -arms / 2, .5 + h * .62),
           block([(l * .3, -w * .32, .5 + h * .55), (l * .3, w * .1, .5 + h * .55)], [(l / 2 + .02, -w * .1, .5 + h * .78), (l / 2 + .02, w * .32, .5 + h * .78)], .02, GLASS)]
    out += [cyl(.32, .2, 10, mat, "y").move(l * .08, s * arms / 2 - .1, .5 + h * .62) for s in (-1, 1)]
    if ant is not None:
        out += [ant.move(0, 0, 1.2 + h), bars([(0, -.5, h + .4), (0, .5, h + .4)], [(-.2, -.3, h + 1.2), (-.2, .3, h + 1.2)], .06, 4, mat)]
    return join(out)


def searchlight(r=.45, mat="fit"):
    """looks along +X, stands on z = 0"""
    return join([cyl(r * .6, .3, 12, mat), bars([(0, -r * 1.1, .3), (0, r * 1.1, .3)], [(0, -r * 1.1, .3 + r * 1.2), (0, r * 1.1, .3 + r * 1.2)], .05, 4, mat), lathe([(0, -r * .9), (r * .7, -r * .8), (r, -r * .3), (r, r * .7), (r * .92, r * .7), (r * .9, r * .55)], 14, mat, "x").move(0, 0, .35 + r * 1.2),
                 lathe([(r * .9, r * .56), (0, r * .5)], 14, coat("#c9d2d4", .08, .3, 0, .05, 1.0, 0), "x").move(0, 0, .35 + r * 1.2)])


def raft(l=3.4, w=1.7, r=.24, mat=None, net="#5b5648"):
    """Carley float lying flat"""
    o = plan(-l / 2 + r, l / 2 - r, w / 2 - r, aft=w * .45, fwd=w * .45, n=4)
    g = _cap(offset(o, .02), 0, mesh_net(net, .22, .22)).move(0, 0, r * .8)
    return join([tube(xyz(o, r), r, 6, mat or "fit", closed=True), g])


def bollard(r=.2, h=.7, mat="fit"):
    one = lathe([(r * 1.5, 0), (r * 1.5, .06), (r, .1), (r, h * .8), (r * 1.25, h * .9), (r * 1.2, h), (0, h)], 10, mat)
    return join([one.move(-r * 2.2, 0, 0), one.move(r * 2.2, 0, 0), block((-r * 4.2, -r * 1.8, 0), (r * 4.2, r * 1.8, .06), .02, mat)])


def anchor(h=3.2, mat=None, hawse=True):
    """stockless anchor hanging in its hawse, flat against a wall: x outwards, z up along the shank, crown at the bottom"""
    m = mat or coat("#33363a", .6)
    f = np.array([(-.5, 0), (.5, 0), (.62, .2), (.52, .82), (.38, .30), (.12, .24), (-.12, .24), (-.38, .30), (-.52, .82), (-.62, .2)]) * h * .72
    out = [plate(f, h * .10, m, bevel=.03, plane="yz").move(h * .06, 0, 0), block((h * .02, -h * .05, h * .05), (h * .11, h * .05, h), .03, m), block((h * .0, -h * .2, -h * .05), (h * .13, h * .2, h * .08), .05, m)]
    if hawse:
        out.append(lathe([(h * .17, -.05), (h * .17, h * .05), (h * .11, h * .07), (h * .09, -.02)], 12, "ship", "x").scale((1, 1, 1.35)).move(0, 0, h * .98))
        out.append(lathe([(h * .11, h * .02), (0, h * .02)], 12, "dark", "x").scale((1, 1, 1.35)).move(0, 0, h * .98))
    return join(out)


def chain(P, r=.12, mat=None):
    """anchor chain along points: links turned by 90 degrees"""
    P, T = walk(P, r * 3.2)
    m = mat or coat("#3a3733", .7, .3)
    o = np.array([(math.cos(a) * r * 1.9, math.sin(a) * r * 1.2, 0) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)])
    one = tube(o, r * .42, 3, m, closed=True)
    return stamp(one, [at(p, t, (0, 0, 1) if i % 2 else (.02, 1, .1)) for i, (p, t) in enumerate(zip(P, T))])


def windlass(r=.7, mat="fit"):
    """capstan"""
    return lathe([(r * 1.3, 0), (r * 1.3, .15), (r * .9, .2), (r * .62, r * .7), (r * .75, r * 1.2), (r * 1.05, r * 1.35), (r * 1.05, r * 1.55), (r * .8, r * 1.65), (0, r * 1.7)], 16, mat)


def screw(D=4.0, blades=4, pitch=1.0, width=.32, skew=12.0, hub=.18, cap=1.0, mat="propbronze", left=False, hubmat=None):
    """ship's propeller, turning about X, looking aft (cap towards -X). pitch, hub: shares of D; width: widest chord as a share of D; skew: degrees that the tips lag; cap: length of the pointed cap in hub radii; left: turns the other way"""
    R, rh = D / 2, hub * D / 2
    S = []
    for k in (.12, .28, .48, .68, .85, .95, 1.0):
        r = max(k * R, rh * .7)
        c = width * D * (math.sin(math.pi * min(k * .92 + .06, 1) ** 1.25) ** .6 if k < 1 else .22)
        a = math.atan2(pitch * D, 2 * np.pi * max(r, .1 * D))
        t = .045 * D * (1 - .85 * k)
        u = np.array([.5, .25, -.1, -.42, -.5, -.42, -.1, .25]) * c
        h = np.array([0, .42, .55, .3, 0, -.3, -.45, -.36]) * t
        X, Y = u * math.sin(a) + h * math.cos(a), u * math.cos(a) - h * math.sin(a)
        w = Y / max(r, 1e-3) - math.radians(skew) * k * k
        S.append(np.stack([X - .03 * D * k, r * np.sin(w), r * np.cos(w)], 1))
    b = outward(loft(S, mat))
    out = [b.rot("x", 360 / blades * i) for i in range(blades)]
    out.append(lathe([(0, -rh * (1.1 + cap)), (rh * .45, -rh * (.95 + cap * .8)), (rh * .82, -rh * 1.1), (rh, -rh * .7), (rh * 1.05, rh * .9), (rh * .9, rh * 1.3), (0, rh * 1.3)], 14, hubmat or mat, "x"))
    p = join(out)
    return mirror(p) if left else p


def shaft(a, b, r=.25, strut=None, foot=None, mat="ship", sleeve=1.6):
    """propeller shaft from the stern tube a to the screw b (metres). strut: point on the shaft (0..1) with a V bracket to the hull points foot = [(x, y, z), (x, y, z)]"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = [bars([a], [b], r, 12, "gunsteel"), bars([a], [a + (b - a) * .18], r * sleeve, 12, mat, r * 1.15)]
    if strut is not None:
        c = a + (b - a) * strut
        d = (b - a) / np.linalg.norm(b - a)
        out.append(bars([c - d * r * 2.4], [c + d * r * 2.4], r * sleeve, 12, mat))
        for f in np.atleast_2d(np.asarray(foot, float)):
            m = at(c, d, f - c)
            l = np.linalg.norm(f - c)
            out.append(outward(loft([np.array([(x * r * 2.0 * k, y * r * .42, z) for x, y in ((1, 0), (.4, 1), (-.5, .8), (-1, 0), (-.5, -.8), (.4, -1))]) for z, k in ((0, 1), (l, 1.25))], mat)).xf(m))
    return join(out)


def rudder(chord=6.0, h=6.0, sweep=.8, taper=.75, t=.12, mat="ship", y=0.0):
    """balanced rudder: stock at the origin, blade hanging down by h, leading edge forward"""
    st = [(0, chord * .32, chord, 0, t), (h * .94, chord * .32 - sweep, chord * taper, 0, t), (h, chord * .32 - sweep * 1.4, chord * taper * .8, 0, t * .5)]
    return join([panel(st, mat).rot("x", -90), cyl(chord * t * .42, .5, 10, mat)]).move(0, y, 0)


def vent(r=.35, h=1.1, mat="fit"):
    """mushroom ventilator"""
    return lathe([(r * .7, 0), (r * .7, h * .7), (r * 1.3, h * .72), (r * 1.25, h * .88), (r * .6, h), (0, h * 1.02)], 12, mat)


def ribs(line, z0, z1, step=1.5, w=.1, d=.14, mat="ship", closed=True, inset=0.0):
    """upright stiffeners on a wall over an outline (closed) or line of plan points; d: how far they stand out"""
    P, T = walk(line, step, closed)
    N = np.c_[T[:, 1], -T[:, 0]] if closed else np.c_[T[:, 1], -T[:, 0]] * (1 if (P[:, 1].mean() > 0) == (T[0, 0] < 0) else -1)
    one = block((0, -w / 2, 0), (d, w / 2, 1), 0, mat)
    M = []
    for p, n in zip(P, N):
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (n[0], n[1], 0), (-n[1], n[0], 0), (0, 0, z1 - z0), (p[0] - n[0] * inset, p[1] - n[1] * inset, z0)
        M.append(m)
    return stamp(one, M)


def clutter(line, z=0.0, step=2.4, seed=0, closed=False, mat="fit", kinds="lvhbr", off=.45):
    """deck gear standing along a line of points (x, y[, z]): l locker, v ventilator, h hose reel, b box, r rolled net, p paravane. off: distance from the line to its left"""
    r = np.random.default_rng(seed)
    P = np.asarray(line, float)
    P, T = walk(P if P.shape[1] == 3 else xyz(P, z), step, closed)
    lib = dict(l=lambda: block((-.3, -.7, 0), (.3, .7, 1.0), .05, mat), v=lambda: vent(.26, .95, mat), b=lambda: block((-.35, -.4, 0), (.35, .4, .7), .05, mat),
               h=lambda: join([cyl(.42, .5, 10, coat("#8d8676", .8), "y").move(0, -.25, .55), cyl(.55, .05, 10, mat, "y").move(0, -.3, .55), cyl(.55, .05, 10, mat, "y").move(0, .25, .55), block((-.3, -.3, 0), (.3, .3, .1), 0, mat)]),
               r=lambda: cyl(.24, 1.7, 7, coat("#77705c", .9), "y").move(0, -.85, .26), p=lambda: join([lathe([(0, -1.6), (.18, -1.2), (.24, -.3), (.22, .8), (0, 1.5)], 8, coat("#8f7a2c", .5), "y").move(0, 0, .4), block((-.25, -.9, .35), (.25, -.5, .42), 0, mat)]))
    made, M = {}, {}
    for p, t in list(zip(P, T))[1:-1] if not closed else zip(P, T):
        k = kinds[r.integers(len(kinds))]
        t = t[:2] / max(np.linalg.norm(t[:2]), 1e-9)
        n = np.array([-t[1], t[0]])
        q = p + np.r_[t * r.uniform(-.3, .3) * step, 0] + np.r_[n * off, 0]
        M.setdefault(k, []).append((q[0], q[1], q[2], math.degrees(math.atan2(n[1], n[0]))))
    return join([stamp(lib[k](), m) for k, m in M.items()])


def boat(l=8.0, b=2.4, h=1.2, kind="open", hull="#8a9094", inside="#6b5a42", cover=None, seg=11):
    """ship's boat, keel at z = 0. kind: open (thwarts), launch (engine house and cabin), cover (canvas over it)"""
    x = np.linspace(-1, 1, 13)
    bw = np.where(x > -.6, (1 - np.abs(np.clip((x + .1) / 1.1, -1, 1)) ** 2.4), .0)
    bw = np.where(x < -.1, 1 - .28 * np.clip(-(x + .1) / .9, 0, 1) ** 2, bw)
    bw[-1] = .03
    S = []
    for u, w in zip(x, bw):
        t = np.linspace(-1, 1, seg)
        k = 1 - .55 * max(u - .3, 0) ** 1.5
        y = np.sign(t) * np.abs(t) ** .75 * w * b / 2
        z = h * (1 + .22 * max(u, 0) ** 2 + .06 * max(-u, 0)) * np.abs(t) ** (1.7 * k + .2)
        S.append(np.stack([np.full(seg, u * l / 2 + .04 * l * max(u, 0) ** 3 * np.abs(t)), y, z], 1))
    S = np.array(S)
    m = coat(hull, .5)
    p = grid(S, mat=m, flip=True)
    q = S.copy()                                                # inner skin
    q[:, :, 1] *= .955
    q[:, :, 0] *= .985
    q[:, 1:-1, 2] += .05
    out = [outward_from(p, (0, 0, h * 2.0), True), outward_from(grid(q, mat=coat(inside, .7)), (0, 0, h * 2.0), False), _cap(S[0][:, 1:], 0, m).xf(np.array([[0, 0, 1, -l / 2], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]))]
    out.append(join([tube(S[:, i], .06, 4, coat("#4a4038", .6)) for i in (0, -1)]))
    if kind == "cover" or cover:
        c = np.array([np.stack([s[[0, -1]].mean(0) + (0, 0, .0), s[-1], s[0]]) for s in S])
        R = np.array([[s[0], s[0] * (1, .55, 1) + (0, 0, .28 * h), s[0] * (1, 0, 1) + (0, 0, .4 * h), s[-1] * (1, .55, 1) + (0, 0, .28 * h), s[-1]] for s in S])
        out.append(outup(grid(R, mat=coat(cover or "#8b8674", .9))))
    else:
        fl = np.array([[s[2] * (1, .9, 1) + (0, 0, .12), s[-3] * (1, .9, 1) + (0, 0, .12)] for s in S[:-1]])
        out.append(outup(grid(fl, mat=coat(inside, .7))))
        out.append(block([(u * l / 2 - .12, -b * .45 * w, h * .72) for u, w in zip(x[2:-2:2], bw[2:-2:2])], [(u * l / 2 + .12, b * .45 * w, h * .78) for u, w in zip(x[2:-2:2], bw[2:-2:2])], 0, coat(inside, .7)))
        if kind == "launch":
            o = plan(-l * .06, l * .3, b * .32, fwd=b * .22)
            out += [prism(o, h * .5, h * 1.55, .06, m, coat(inside, .6)), windows(o, h * 1.12, .32, .5, .16), block((-l * .3, -b * .25, h * .3), (-l * .12, b * .25, h * .95), .05, coat(inside, .7))]
    return join(out)


def davit(h=3.4, reach=2.0, mat="fit"):
    """curved boat davit: foot at the origin, reaching along +X"""
    return tube(path([(0, 0, 0), (0, 0, h * .6), (reach * .25, 0, h * .92), (reach, 0, h)], 9), np.linspace(.13, .07, 9), 6, mat)


def crane(l=14.0, el=35.0, post=4.0, w=1.1, mat="fit", hook=6.0, r=.07):
    """jib crane: post at the origin, jib along +X raised by el degrees"""
    a = math.radians(el)
    b, e = np.array([.4, 0, post * .55]), np.array([.4 + l * math.cos(a), 0, post * .55 + l * math.sin(a)])
    out = [lathe([(.75, 0), (.7, .5), (.45, .7), (.4, post), (.3, post + .2), (0, post + .2)], 14, mat), lattice(b, e, w * .5, w * .35, 9, r, mat), lattice(b + (e - b) * .3, b + (e - b) * .7, w, w, 4, r, mat), wire([(0, 0, post + .1), e], .03), wire([(0, 0, post), b + (e - b) * .6], .03),
           wire([e, e - (0, 0, hook)], .03), block(e - (.14, .1, hook + .5), e - (-.14, -.1, hook), .04, "gunsteel"), block((-1.0, -.6, .7), (.6, .6, 2.2), .08, mat), cyl(.3, .16, 10, "gunsteel", "y").move(e[0], -.08, e[2])]
    return join(out)


def _flagcloth(name, d):
    n = mat.Net(name)
    u, v, _ = _xyz(n, n.uv(1.0))
    return n.finish(_painted(n, u, v, rgb(d[0][0]), d, (640, 400), (0, 1, 0, 1)), .85, 0, None, Sheen_Weight=.2)


def flag(design, l=3.0, h=1.9, wave=.35, turn=180):
    """flag with its hoist at the origin (top corner), flying towards `turn` degrees. design: list of (colour, polygon points 0..1) painted in order, or the name of one in FLAGS"""
    d = FLAGS[design]() if isinstance(design, str) else design
    nm = "flag %08x" % zlib.crc32(repr([(c, np.round(p, 3).tolist()) for c, p in d]).encode())
    mat.define(nm, lambda name: _flagcloth(name, d))
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 6))
    P = np.stack([u * l * .94, wave * u ** .7 * np.sin(u * 8.5 + v * 1.1) * .8, (v - 1) * h - .10 * l * u ** 1.6 + .04 * np.sin(u * 7) * h], -1)
    p = grid(P, mat=nm)
    p.uv = np.stack([u, v], -1).reshape(-1, 2)[p.lv]
    return p.rot("z", turn)


def star(cx, cy, r, turn=90, inner=.382, points=5, ry=None):
    t = np.radians(turn + np.arange(points * 2) * 180 / points)
    k = np.where(np.arange(points * 2) % 2, inner, 1.0)
    return np.stack([cx + np.cos(t) * k * r, cy + np.sin(t) * k * (ry or r)], 1)


def disc(cx, cy, r, ry=None, n=40):
    t = np.arange(n) * 2 * np.pi / n
    return np.stack([cx + np.cos(t) * r, cy + np.sin(t) * (ry or r)], 1)


def _box(a, b, c, d):
    return [(a, b), (c, b), (c, d), (a, d)]


def _us48():
    q = [("#b22234" if i % 2 == 0 else "#e8e4da", _box(0, i / 13, 1, (i + 1) / 13)) for i in range(13)] + [("#2b2f55", _box(0, 6 / 13, .4, 1))]
    return q + [("#e8e4da", star(.4 * (i + .7) / 8.4, 6 / 13 + 7 / 13 * (j + .7) / 6.4, .012, ry=.02)) for i in range(8) for j in range(6)]


def _ijn():
    r = [("#b3182a", [(.42, .5)] + [(.42 + 2 * math.cos(math.radians(a)), .5 + 3 * math.sin(math.radians(a))) for a in (k * 22.5 - 5.6, k * 22.5 + 5.6)]) for k in range(16)]
    return [("#e9e5da", _box(0, 0, 1, 1))] + r + [("#b3182a", disc(.42, .5, .17, .255))]


def _white_ensign():
    a = [("#e9e6dd", _box(0, 0, 1, 1)), ("#b3182a", _box(0, .44, 1, .56)), ("#b3182a", _box(.46, 0, .54, 1)), ("#23305f", _box(0, .56, .46, 1))]
    a += [("#e9e6dd", [(0, .56), (.05, .56), (.46, .95), (.46, 1), (.41, 1), (0, .61)]), ("#e9e6dd", [(.46, .56), (.41, .56), (0, .95), (0, 1), (.05, 1), (.46, .61)])]
    a += [("#e9e6dd", _box(0, .71, .46, .85)), ("#e9e6dd", _box(.17, .56, .29, 1)), ("#b3182a", _box(0, .74, .46, .82)), ("#b3182a", _box(.20, .56, .26, 1))]
    return a


FLAGS = dict(us48=_us48, ijn=_ijn, white_ensign=_white_ensign, spain=lambda: [("#b3182a", _box(0, 0, 1, 1)), ("#e8b32a", _box(0, .25, 1, .75)), ("#9c2a20", disc(.36, .5, .07, .11)), ("#d8c9a0", disc(.36, .5, .035, .06))],
             tricolour=lambda a="#23305f", b="#e9e6dd", c="#b3182a": [(a, _box(0, 0, 1 / 3, 1)), (b, _box(1 / 3, 0, 2 / 3, 1)), (c, _box(2 / 3, 0, 1, 1))])


# ---------------------------------------------------------------- aircraft
FOIL = np.array([(0, 0), (.02, .28), (.10, .46), (.28, .55), (.55, .43), (.8, .2), (1, .015), (1, -.015), (.75, -.13), (.4, -.33), (.12, -.36), (.02, -.22)])


def panel(st, mat="fit", foil=FOIL):
    """closed wing or fin through stations (y, x of the leading edge, chord, z, thickness / chord)"""
    return outward(loft([np.stack([x - foil[:, 0] * c, np.full(len(foil), y), z + foil[:, 1] * c * t], 1) for y, x, c, z, t in st], mat))


def _span(b, cr, ct, sweep, y0=0.0, tip="round", t=.13, dih=0.0, n=3, fine=1):
    """stations of a wing half from y0 to b"""
    out = []
    ch = (lambda k: cr * math.sqrt(max(1 - (k * .995) ** 2.3, 0))) if tip == "ellipse" else (lambda k: cr + (ct - cr) * k)
    le = (lambda k: -sweep * k - .25 * (cr - ch(k)) * .4) if tip == "ellipse" else (lambda k: -sweep * k)
    ks = list(np.linspace(y0 / b, 1, 8 if fine else 6)) if tip == "ellipse" else list(np.linspace(y0 / b, .93 if tip == "round" else 1, n))
    for k in ks:
        out.append((k * b, le(k), ch(k), k * b * math.tan(math.radians(dih)), t * (1 - .3 * k)))
    if tip == "round":
        for k, q in ((.975, .82), (.995, .5), (1.0, .2)) if fine else ((.985, .72), (1.0, .3)):
            out.append((k * b, le(k) - ch(k) * (1 - q) * .42, ch(k) * q, k * b * math.tan(math.radians(dih)), t * .7))
    return out


PLANES = dict(                                                  # L length, b span, R nose radius (or half width), w/up/dn body half width, height, depth; wing: x of the leading edge at the root, chords, sweep, height, dihedral
    hellcat=dict(L=10.2, b=13.06, nose="radial", R=.72, cowl=1.5, w=.68, up=1.0, dn=.95, wx=2.2, cr=2.95, ct=1.75, sw=.25, wz=-.55, dih=5, can=(2.75, 5.3, .50), D=3.99, fold=("back", 2.45), track=3.4, gx=2.6, gz=2.0, fin=(2.0, 1.9), stab=5.6),
    wildcat=dict(L=8.8, b=11.6, nose="radial", R=.68, cowl=1.2, w=.72, up=.95, dn=.95, wx=1.8, cr=2.4, ct=1.75, sw=.1, wz=.1, dih=3, can=(2.3, 4.4, .45), D=3.0, fold=("back", 2.2), track=2.0, gx=2.1, gz=1.75, fin=(1.6, 1.6), stab=4.2),
    corsair=dict(L=10.2, b=12.5, nose="radial", R=.7, cowl=1.5, w=.62, up=.85, dn=.75, wx=2.5, cr=2.75, ct=1.8, sw=.1, wz=-.3, dih=8, gull=-1.0, can=(3.9, 6.0, .5), D=4.0, fold=("up", 3.2), track=3.7, gx=3.0, gz=2.1, fin=(1.9, 1.7), stab=5.0),
    avenger=dict(L=12.2, b=16.5, nose="radial", R=.74, cowl=1.5, w=.8, up=1.0, dn=1.25, wx=3.0, cr=3.4, ct=1.9, sw=.9, wz=0, dih=4, can=(2.7, 7.6, .75), D=3.96, fold=("back", 3.0), track=3.4, gx=3.6, gz=2.35, fin=(2.3, 2.1), stab=6.3),
    helldiver=dict(L=11.2, b=15.2, nose="radial", R=.72, cowl=1.6, w=.75, up=1.0, dn=1.0, wx=2.5, cr=3.0, ct=1.9, sw=.2, wz=-.55, dih=5, can=(2.9, 7.3, .6), D=3.66, fold=("up", 3.0), track=3.8, gx=2.9, gz=2.0, fin=(2.4, 2.2), stab=5.6),
    dauntless=dict(L=10.1, b=12.7, nose="radial", R=.68, cowl=1.3, w=.62, up=.9, dn=.75, wx=2.1, cr=2.9, ct=1.4, sw=.7, wz=-.5, dih=6, can=(2.6, 6.2, .6), D=3.3, fold=None, track=3.6, gx=2.4, gz=1.8, fin=(1.7, 1.9), stab=4.8),
    zero=dict(L=9.06, b=12.0, nose="radial", R=.58, cowl=1.15, w=.52, up=.75, dn=.65, wx=1.75, cr=2.5, ct=1.35, sw=.12, wz=-.4, dih=6, can=(2.3, 4.7, .55), D=2.9, fold=("up", 5.5), track=3.5, gx=2.0, gz=1.75, fin=(1.6, 1.55), stab=4.4, spinner=.24),
    val=dict(L=10.2, b=14.4, nose="radial", R=.66, cowl=1.3, w=.6, up=.8, dn=.75, wx=2.2, cr=3.1, ct=1.1, sw=.35, wz=-.5, dih=6, tip="ellipse", can=(2.7, 6.0, .6), D=3.2, fold=None, track=3.2, gx=2.4, gz=1.85, fin=(2.1, 1.7), stab=4.8, spats=True, spinner=.2),
    kate=dict(L=10.3, b=15.5, nose="radial", R=.62, cowl=1.3, w=.58, up=.8, dn=.7, wx=2.1, cr=3.0, ct=1.6, sw=.6, wz=-.45, dih=6, can=(2.5, 6.9, .55), D=3.3, fold=("up", 4.2), track=4.2, gx=2.3, gz=1.8, fin=(1.9, 1.8), stab=5.2, spinner=.22),
    swordfish=dict(L=10.9, b=13.9, nose="radial", R=.7, cowl=.9, w=.6, up=.95, dn=.85, wx=2.5, cr=1.9, ct=1.9, sw=.1, wz=-.7, dih=2, can=None, D=3.5, fold=("swing", 1.6), track=2.6, gx=2.5, gz=2.1, fin=(1.9, 1.9), stab=4.6, biplane=2.1),
    fulmar=dict(L=12.2, b=14.1, nose="inline", R=.5, cowl=2.6, w=.55, up=.85, dn=.7, wx=3.2, cr=3.1, ct=1.8, sw=.4, wz=-.45, dih=4, can=(4.2, 8.0, .6), D=3.4, fold=("back", 2.4), track=3.6, gx=3.5, gz=1.9, fin=(1.9, 1.9), stab=5.0),
    firefly=dict(L=11.5, b=13.6, nose="inline", R=.52, cowl=2.4, w=.58, up=.9, dn=.75, wx=2.8, cr=3.2, ct=1.9, sw=.3, wz=-.45, dih=4, tip="ellipse", can=(3.6, 5.2, .5), D=3.9, fold=("back", 2.4), track=3.6, gx=3.0, gz=2.0, fin=(1.9, 1.9), stab=5.2),
    seafire=dict(L=9.2, b=11.2, nose="inline", R=.42, cowl=2.2, w=.46, up=.75, dn=.6, wx=2.6, cr=2.6, ct=1.2, sw=.25, wz=-.4, dih=6, tip="ellipse", can=(3.4, 5.2, .45), D=3.3, fold=("up", 2.4), track=1.8, gx=2.6, gz=1.65, fin=(1.6, 1.5), stab=3.6, blades=4),
    seafury=dict(L=10.6, b=11.7, nose="radial", R=.68, cowl=1.6, w=.6, up=.95, dn=.75, wx=2.4, cr=3.0, ct=1.4, sw=.3, wz=-.45, dih=5, can=(3.0, 4.7, .5), D=3.9, fold=("up", 2.6), track=3.2, gx=2.7, gz=2.0, fin=(1.9, 1.8), stab=5.0, blades=5, spinner=.34),
    stuka=dict(L=11.0, b=13.2, nose="inline", R=.5, cowl=2.0, w=.55, up=.85, dn=.75, wx=2.5, cr=3.2, ct=1.7, sw=.3, wz=-.4, dih=7, gull=-.55, can=(3.0, 6.4, .6), D=3.4, fold=("back", 3.0), track=3.6, gx=2.7, gz=2.1, fin=(1.9, 1.7), stab=5.0, spats=True),
    bf109=dict(L=8.8, b=11.1, nose="inline", R=.44, cowl=1.9, w=.45, up=.7, dn=.62, wx=2.2, cr=2.1, ct=1.1, sw=.2, wz=-.42, dih=6, can=(3.0, 4.5, .4), D=3.1, fold=None, track=2.0, gx=2.0, gz=1.75, fin=(1.4, 1.4), stab=3.0),
    alize=dict(L=13.9, b=15.6, nose="inline", R=.55, cowl=1.8, w=.7, up=1.0, dn=1.0, wx=4.2, cr=2.9, ct=1.8, sw=.2, wz=-.4, dih=5, can=(3.0, 5.6, .6), D=3.4, fold=("up", 3.0), track=4.4, gx=5.2, gz=2.0, ngx=2.2, fin=(2.4, 2.4), stab=6.4, blades=4),
    gannet=dict(L=13.1, b=16.6, nose="inline", R=.6, cowl=1.8, w=.85, up=1.2, dn=1.2, wx=4.2, cr=3.2, ct=1.7, sw=.5, wz=0, dih=2, can=(2.3, 6.0, .6), D=3.7, fold=("up", 3.0), track=4.4, gx=5.4, gz=2.3, ngx=2.0, fin=(2.6, 2.4), stab=6.2, blades=8),
    tracker=dict(L=13.3, b=22.1, nose="solid", R=.6, cowl=1.6, w=.95, up=1.2, dn=1.1, wx=4.2, cr=3.2, ct=1.6, sw=.6, wz=1.0, dih=1, can=(1.6, 3.8, .35), D=3.4, fold=("up", 4.4), track=5.6, gx=6.3, gz=2.1, ngx=1.6, fin=(3.4, 3.1), stab=8.2, engines=(2.9, 3.0, .6), blades=3),
    seahawk=dict(L=12.1, b=11.9, nose="jet", R=.5, cowl=2.6, w=.72, up=.75, dn=.7, wx=3.9, cr=3.2, ct=1.8, sw=.7, wz=0, dih=3, can=(2.5, 5.0, .55), fold=("up", 2.2), track=2.8, gx=6.2, gz=1.6, ngx=1.9, fin=(2.4, 1.9), stab=4.3, stabz=1.1),
    vampire=dict(L=11.6, b=11.6, nose="jet", R=.55, cowl=2.0, w=.85, up=.85, dn=.75, wx=3.2, cr=3.4, ct=1.5, sw=.9, wz=0, dih=2, can=(1.8, 4.2, .5), fold=("up", 3.0), track=3.4, gx=5.6, gz=1.3, ngx=1.7, fin=(1.7, 1.5), stab=3.4, stabz=.9, booms=1.75),
    seavixen=dict(L=16.9, b=15.5, nose="jet", R=.6, cowl=3.0, w=1.05, up=.95, dn=.85, wx=5.2, cr=5.8, ct=2.3, sw=5.0, wz=0, dih=0, tip="square", can=(3.0, 5.6, .5), fold=("up", 3.6), track=5.2, gx=9.6, gz=1.7, ngx=3.4, fin=(2.6, 2.6), stab=4.6, stabz=2.4, booms=2.3),
    buccaneer=dict(L=19.3, b=13.4, nose="jet", R=.6, cowl=4.2, w=1.15, up=.95, dn=.95, wx=7.2, cr=4.4, ct=2.2, sw=2.9, wz=0, dih=0, can=(4.0, 7.6, .55), fold=("up", 3.0), track=3.7, gx=11.0, gz=1.5, ngx=4.2, fin=(3.2, 3.0), stab=4.3, stabz=2.9),
    phantom=dict(L=17.8, b=11.7, nose="jet", R=.55, cowl=4.4, w=1.35, up=.95, dn=.75, wx=6.6, cr=6.6, ct=1.5, sw=5.6, wz=-.45, dih=0, tip="square", can=(4.2, 8.0, .6), fold=("up", 4.2), track=5.4, gx=10.6, gz=1.6, ngx=4.0, fin=(4.0, 1.9), finsw=2.4, stab=5.4, stabz=.2, intakes=True),
    skyhawk=dict(L=12.2, b=8.4, nose="jet", R=.42, cowl=3.0, w=.72, up=.8, dn=.65, wx=4.0, cr=4.7, ct=.9, sw=3.3, wz=-.4, dih=2, tip="square", can=(2.7, 4.8, .55), fold=None, track=2.4, gx=6.8, gz=2.0, ngx=2.7, fin=(2.8, 2.1), finsw=1.6, stab=3.4, stabz=.75, intakes=True),
    etendard=dict(L=14.4, b=9.6, nose="jet", R=.45, cowl=3.6, w=.72, up=.8, dn=.75, wx=4.6, cr=4.3, ct=1.5, sw=3.5, wz=0, dih=-2, tip="square", can=(3.2, 5.6, .55), fold=("up", 3.6), track=3.5, gx=8.0, gz=1.6, ngx=3.4, fin=(2.8, 2.2), finsw=1.8, stab=4.2, stabz=1.2, intakes=True),
    crusader=dict(L=16.5, b=10.9, nose="jet", R=.5, cowl=2.2, w=.72, up=.85, dn=.95, wx=5.2, cr=5.0, ct=1.4, sw=4.3, wz=.75, dih=-4, tip="square", can=(2.6, 5.0, .45), fold=("up", 3.6), track=2.9, gx=9.4, gz=1.8, ngx=4.4, fin=(4.4, 2.8), finsw=3.0, stab=5.4, stabz=-.3),
    seaharrier=dict(L=14.5, b=7.7, nose="jet", R=.42, cowl=3.2, w=.95, up=.85, dn=.8, wx=5.4, cr=3.8, ct=1.3, sw=2.9, wz=.65, dih=-11, tip="square", can=(2.6, 5.0, .65), fold=None, track=6.6, gx=8.4, gz=1.6, ngx=3.4, fin=(2.9, 1.9), finsw=1.6, stab=4.2, stabz=.4, intakes=True),
    yak38=dict(L=15.5, b=7.3, nose="jet", R=.42, cowl=3.4, w=.9, up=.85, dn=.75, wx=6.0, cr=3.6, ct=1.3, sw=2.8, wz=-.1, dih=-5, tip="square", can=(3.0, 5.2, .5), fold=("up", 2.2), track=2.8, gx=9.0, gz=1.6, ngx=3.4, fin=(3.0, 2.1), finsw=1.7, stab=3.8, stabz=.3, intakes=True),
    su33=dict(L=21.0, b=14.7, nose="jet", R=.6, cowl=6.0, w=1.5, up=.9, dn=.7, wx=8.0, cr=6.6, ct=1.9, sw=5.0, wz=-.05, dih=0, tip="square", can=(4.6, 8.2, .75), fold=("up", 3.7), track=4.4, gx=13.6, gz=2.0, ngx=6.6, fin=(4.0, 3.0), finsw=2.2, stab=7.4, stabz=-.05, fins=2.1, intakes=True))


def _blade(D, w, m, fine):
    """propeller or rotor blade along +z, its flat side ahead"""
    P = np.array([(.0, .12), (.10, .3), (.13, .6), (.11, .85), (.04, 1.0)] if fine else [(.02, .12), (.13, .55), (.05, 1.0)]) * (w, D / 2)
    S = [[(t, x * a, r) for a, t in ((-1, 0), (0, .035), (1, 0), (0, -.035))] for x, r in P]
    return outward(loft(S, m))


def aircraft(kind, fold=False, top="#2b3a4a", under=None, sign=None, sign2=None, code=None, spin="#141414", tips=None, stripe=None, frame=None, gear=True, detail=0, **change):
    """parked aircraft, wheels on z = 0, main wheels round the origin, nose to +X. kind: one of PLANES, or settings of your own by name; fold: wings folded.
    top, under: colours (under=None: one colour all over); sign: list of (colour, polygon points) in a field of -1..1 for wings, sign2 for the body (default the same), see INSIGNIA; code: text on the body;
    tips: colour of the propeller tips; stripe: (place 0..1 along the body, length, colour) band round the tail; detail: 0 for deck parks (about 900 triangles), 1 for close views"""
    q = {**dict(tip="round", t=.13, spinner=.16, blades=3, gull=0, biplane=0, engines=None, booms=0, fins=0, finsw=None, stabz=None, intakes=False, ngx=None, spats=False, fold=None, D=0, can=None), **PLANES.get(kind, {}), **change}
    g = type("P", (), q)
    m, u = coat(top, .45, dirt=.4), coat(under or top, .5, dirt=.4)
    L, hb = g.L, g.b / 2
    seg = 14 if detail else 9
    foil = FOIL if detail else FOIL[[0, 2, 4, 6, 8, 10]]
    wing_ = lambda st, m: panel(st, m, foil)
    jet = g.nose == "jet"
    # body: x from the nose backwards, z about the thrust line
    R, c = g.R, g.cowl
    if jet:
        rows = [(0, .03, -.03, .05), (-.25 * c, R * .5, -R * .5, R * .5), (-c * .7, R * .95, -R * .95, R * .95), (-c * 1.25, g.w * .8, -g.dn * .9, g.up * .8, 2.3), (-L * .5, g.w, -g.dn, g.up, 2.6), (-L * .72, g.w * .82, -g.dn * .85, g.up * .85, 2.3), (-L * .93, g.w * .52, -g.dn * .5, g.up * .62), (-L, g.w * .45, -g.dn * .42, g.up * .52)]
        if g.booms:
            rows = rows[:5] + [(-L * .62, g.w * .7, -g.dn * .7, g.up * .7), (-L * .68, g.w * .45, -g.dn * .45, g.up * .45)]
    else:
        n0 = {"radial": [(0, R * .8, -R * .8, R * .8), (-.1, R * .93, -R * .93, R * .93), (-.35, R, -R, R)], "inline": [(-.35, .3, -.3, .3), (-.8, R * .85, -R * .95, R * .8)], "solid": [(0, .06, -.2, .02), (-.3, R * .7, -R * .9, R * .5), (-1.0, R * 1.2, -R * 1.5, R * 1.1)]}[g.nose]
        rows = n0 + [(-c, max(R, g.w * .9), -max(R, g.dn * .92), R * 1.0, 2.1), (-L * .30, g.w, -g.dn, g.up, 2.3), (-L * .48, g.w * .95, -g.dn * .92, g.up * .95, 2.3), (-L * .7, g.w * .58, -g.dn * .5, g.up * .72), (-L * .9, g.w * .22, -g.dn * .1, g.up * .5), (-L, .05, g.up * .1, g.up * .34)]
    rows = np.array([tuple(r) + (2.0,) * (5 - len(r)) for r in rows])[::-1]
    f = body(spline_table(rows, 17 if detail else 9), seg, m)
    if g.nose == "radial":                                      # dark face of the engine
        f = f + cyl(R * .72, .06, 12 if detail else 8, "gunsteel", "x").move(-.02, 0, 0) + (cyl(R * .3, .25, 10, m, "x") if detail else join([]))
    parts, sg = [f], []
    # wings
    st = _span(hb, g.cr, g.ct, g.sw, 0, g.tip, g.t, g.dih, 3 if detail else 2, detail)
    y0 = g.w * .5
    st = [s for s in st if s[0] >= y0] if g.tip != "ellipse" else st[1:]
    st = [(y0, st[0][1], st[0][2], y0 * math.tan(math.radians(g.dih)), g.t)] + [s for s in st if s[0] > y0 + .05]
    if g.gull:                                                  # cranked wing: down to the knuckle, then up
        yk = hb * .3
        st = sorted(st + [(yk, np.interp(yk, [s[0] for s in st], [s[1] for s in st]), np.interp(yk, [s[0] for s in st], [s[2] for s in st]), 0, g.t)])
        st = [(y, x, k, g.gull * min(y / yk, 1) + max(y - yk, 0) * math.tan(math.radians(g.dih)), t) for y, x, k, z, t in st]
    st = [(y, x - g.wx, k, z + g.wz, t) for y, x, k, z, t in st]
    at_ = lambda y: tuple(np.interp(y, [s[0] for s in st], [s[i] for s in st]) for i in range(5))
    levels = [0.0] + ([g.biplane] if g.biplane else [])
    way, yf = g.fold if fold and g.fold else (None, 1e3)
    cell = []
    for lift in levels:
        W = [(y, x + .25 * (lift > 0), k, z + lift, t) for y, x, k, z, t in st]
        if lift:
            W[0] = (0.0,) + W[0][1:]
        w = root = wing_(W, m)
        if way:
            a = tuple(np.interp(yf, [s[0] for s in W], [s[i] for s in W]) for i in range(5))
            root = wing_([s for s in W if s[0] < yf - .05] + [a], m)
            parts.append(pair(root))
            w = wing_([a] + [s for s in W if s[0] > yf + .05], m)
            hinge = np.array([a[1] - a[2] * (.3 if way != "swing" else .75), yf, a[3]])
        cell.append(w)
        if sign and lift == levels[-1]:
            y = hb * .66
            a = at_(y)
            r = min(a[2] * .40, 1.15)
            on = way and yf > y
            for col, poly in sign:
                d = project(_cap(ccw(np.asarray(poly, float) * r), 0, coat(col, .5, dirt=.2)).rot("z", -90).move(a[1] - a[2] * .47, y, lift), root if on else w, (0, 0, -1), .02)
                parts.append(pair(d)) if on else cell.append(d)
        if detail and not way:
            a = at_(hb * .52)
            cell.append(block((a[1] - a[2] * .78, hb * .5, a[3] + lift - .02), (a[1] - a[2] * .755, hb * .92, a[3] + lift + a[2] * .035), 0, "dark"))
    if g.biplane:
        a, b = at_(hb * .36), at_(hb * .74)
        S = [(k[1] - k[2] * d, k[0], k[3]) for k in (a, b) for d in (.2, .7)]
        cell.append(bars(S, [(x + .25, y, z + g.biplane) for x, y, z in S], .05, 4, m))
        cell.append(bars([S[0], S[2]], [(S[2][0] + .25, S[2][1], S[2][2] + g.biplane), (S[0][0] + .25, S[0][1], S[0][2] + g.biplane)], .015, 3, "wire"))
        parts.append(pair(bars([(-g.wx + .1, g.w * .6, g.up * .7), (-g.wx - 1.2, g.w * .6, g.up * .7)], [(-g.wx + .15, .75, g.wz + g.biplane), (-g.wx - 1.1, .75, g.wz + g.biplane)], .05, 4, m)))
    cell = join(cell)
    if way:                                                     # back: leading edge down, tip aft, beside the body; swing: turned aft lying flat; up: over the body
        cell = cell.move(*-hinge)
        if way == "back":
            cell = cell.xf(rot("z", 3) @ np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float) @ rot("x", -g.dih)).move(-.15, .25, .45)
        elif way == "swing":
            cell = cell.rot("z", 86)
        else:
            cell = cell.rot("x", 118 if yf < hb * .7 else 88)
        cell = cell.move(*hinge)
    parts.append(pair(cell))
    # tail
    fc, fh = g.fin
    fs = g.finsw if g.finsw is not None else fc * .35
    zt, xt = g.up * (.5 if jet else .42), -L + (fc if jet else fc * .78)
    fin = wing_(_span(fh, fc, fc * .42, fs, 0, "round" if not jet else "square", .1, 0, 3 if detail else 2, detail), m).rot("x", 90)
    for y in ((-g.booms, g.booms) if g.booms else (-g.fins, g.fins) if g.fins else (0,)):
        parts.append(fin.move(xt, y, zt if not g.booms else .1))
    sb = g.stab / 2
    zs = g.stabz if g.stabz is not None else g.up * .42
    if g.booms:
        for y in (-g.booms, g.booms):
            parts.append(body([(-g.wx - g.cr * .3, .1, -.12, .12), (-g.wx - g.cr * .7, .22, -.24, .24), (-L * .8, .16, -.16, .18), (-L + .1, .08, -.02, .16)][::-1], 8, m).move(0, y, .05))
        parts.append(wing_([(-g.booms, -L + 1.3, 1.1, zs, .1), (g.booms, -L + 1.3, 1.1, zs, .1)], m))
    else:
        parts.append(pair(wing_(_span(sb, fc * .72, fc * .4, (fs * .7 if jet else .3), 0, "round" if not jet else "square", .1, 0, 3 if detail else 2, detail), m)).move(xt - fc * (.05 if not jet else .1) - (fs * .8 if zs > 2 else 0), 0, zs))
    # canopy
    if g.can:
        a, b, h = g.can
        z = lambda x: np.interp(-x, rows[::-1, 0] * -1, rows[::-1, 3])
        cr = [(-b, .05, z(-b) - .1, z(-b) + .04), (-b + .5, g.w * .45, z(-b + .5) - .15, z(-b + .5) + h * .72, 2.4), (-(a + b) / 2, g.w * .6, z(-(a + b) / 2) - .15, z(-(a + b) / 2) + h, 2.5), (-a - .55, g.w * .58, z(-a - .55) - .15, z(-a - .55) + h * .95, 2.6), (-a, g.w * .42, z(-a) - .12, z(-a) + .06, 2.4)]
        k = body(spline_table([tuple(r) + (2.0,) * (5 - len(r)) for r in cr], 9 if detail else 6), 10 if detail else 8, "canopy")
        parts.append(k)
        hoops = np.arange(-b + .6, -a - .3, .62 if detail else 1.0)
        T = spline_table([tuple(r) + (2.0,) * (5 - len(r)) for r in cr], 40)
        for x in hoops:
            w, zb, zu, kk = (np.interp(x, T[:, 0], T[:, i]) for i in range(1, 5))
            nh = 10 if detail else 6
            o = ring(nh, 1.0, k=kk, a0=-np.pi / 2)
            P = np.stack([np.full(nh, x), o[:, 0] * w * 1.03, (zb + zu) / 2 + o[:, 1] * (zu - zb) / 2 * 1.03], 1)
            parts.append(bars(P[1:-1], P[2:], .03, 3, coat(frame or top, .5)))
    if g.intakes:
        x = -g.cowl * 1.15
        parts.append(pair(block((x, g.w * .72, -g.dn * .55), (x - L * .22, g.w * 1.18, g.up * .5), .12, m)))
        parts.append(pair(block((x + .02, g.w * .80, -g.dn * .45), (x - .1, g.w * 1.12, g.up * .40), 0, "dark")))
    if jet:
        e = rows[0]
        for y in ((-.6, .6) if g.fins else (0,)):
            parts.append(cyl(min(e[1], .5) * .92, .3, 12, "dark", "x").move(e[0] - .06, y, (e[2] + e[3]) / 2))
        if g.nose == "jet" and not g.intakes and not g.booms and kind == "crusader":
            parts.append(body([(-c * 1.0, .5, -g.dn * .95, -.15), (-c * .45, .42, -g.dn * .8, -.2)], 10, "dark"))
    # propellers
    hubs = [(0, 0, 0)] if g.D and not g.engines else [(-g.wx + 1.4, s * g.engines[0], g.wz) for s in (-1, 1)] if g.engines else []
    for hx, hy, hz in hubs:
        if g.engines:
            parts.append(body([(-g.engines[1], .15, -.2, .1), (-g.engines[1] * .5, g.engines[2] * .8, -g.engines[2], g.engines[2] * .5), (-.4, g.engines[2], -g.engines[2], g.engines[2]), (0, g.engines[2] * .8, -g.engines[2] * .8, g.engines[2] * .8)], 12, m).move(hx, hy, hz))
        s = g.spinner
        x0 = .28 if g.nose == "radial" or g.engines else .05
        parts.append(lathe([(s, 0), (s * .85, s * .8), (s * .4, s * 1.6), (0, s * 1.8)] if g.nose != "inline" else [(.3, -.4), (.27, -.1), (.15, .3), (0, .42)], 10, coat(spin, .4), "x").move(hx + x0, hy, hz))
        bl = []
        nb = g.blades
        for i in range(nb):
            two = nb == 8 and i % 2
            b = _blade(g.D, 1, coat(spin, .5), detail)
            b = b.rot("z", 28).rot("x", 360 / nb * i + (12 if two else 20)).move(hx + x0 + .06 - (.25 if two else 0), hy, hz)
            bl.append(b)
            if tips:
                r = g.D / 2
                bl.append(block((-.03, -.1, r * .9), (.03, .06, r * 1.0), 0, coat(tips, .5)).rot("z", 28).rot("x", 360 / nb * i + 20).move(hx + x0 + .06, hy, hz))
        parts.append(join(bl))
    if stripe:
        k, l, col = stripe
        T = spline_table(rows, 60)
        xs = np.linspace(-L * k - l / 2, -L * k + l / 2, 3)
        parts.append(body([(x, np.interp(x, T[:, 0], T[:, 1]) + .015, np.interp(x, T[:, 0], T[:, 2]) - .015, np.interp(x, T[:, 0], T[:, 3]) + .015, np.interp(x, T[:, 0], T[:, 4])) for x in xs], seg, coat(col, .5)))
    p = join(parts)
    # signs are laid onto wings and body
    if sign2 is None:
        sign2 = sign
    if sign2:
        x = -L * (.64 if not jet else .6)
        r = min(g.up * .55, .62)
        for col, poly in sign2:
            o = _cap(ccw(np.asarray(poly, float) * r), 0, coat(col, .5, dirt=.2))
            sg.append((o.xf(np.array([[-1, 0, 0, x], [0, 0, 1, 3], [0, 1, 0, g.up * .15], [0, 0, 0, 1.]])), f))
    if code:
        o = letters(code, .62, .36, .1, marking("#dcd9d0", 0))
        sg.append((o.xf(np.array([[-1, 0, 0, -L * (.76 if not jet else .7)], [0, 0, 1, 3], [0, 1, 0, g.up * .2], [0, 0, 0, 1.]])), f))
    # two colours: faces that look down
    if under:
        t, own = p.tris()
        a, b, d = (p.v[p.lv[t[:, i]]] for i in range(3))
        nz = np.zeros(len(p.mi))
        np.add.at(nz, own, np.cross(b - a, d - a)[:, 2])
        ar = np.zeros(len(p.mi))
        np.add.at(ar, own, np.linalg.norm(np.cross(b - a, d - a), axis=1))
        i = p.mats.index(m) if m in p.mats else -1
        p = p.mat(u, (nz < -.45 * np.maximum(ar, 1e-9)) & (p.mi == i))
    if sg:
        down = [q for q, w in sg if abs(q.v[:, 2]).max() < 4 and np.ptp(q.v[:, 2]) < 1e-6]
        for q, w in sg:
            flat = np.ptp(q.v[:, 2]) < 1e-6
            d = (0, 0, -1) if flat else (0, -1, 0)
            for s in (1, -1):
                a = project(q, w, d, .018)
                p = p + (a if s == 1 else mirror(a) if not (code and q.mats[0].startswith("marking")) else project(q.xf(np.diag([-1, -1, 1, 1.])).move(2 * q.v[:, 0].mean(), 0, 0), w, (0, 1, 0), .018))
    # wheels
    if gear:
        r = .36 if L < 14 else .42
        gz = g.gz
        y, zw = g.track / 2, at_(min(g.track / 2, hb * .5))[3]
        leg = [bars([(-g.gx, y, min(zw, -g.dn * .3))], [(-g.gx + .05, y, -gz + r)], .07, 6, u)] if not g.spats else [body([(-.75, .06, -gz + r * .8, -gz + r * 1.9), (-.2, .24, -gz + r * .35, -gz + r * 2.4), (.35, .22, -gz + r * .5, -gz + r * 2.4), (.6, .05, -gz + r * 1.1, -gz + r * 1.7)], 8, m).move(-g.gx, y, 0), body([(-.3, .05, -gz + r * 1.6, zw), (.25, .12, -gz + r * 1.6, zw), (.45, .03, -gz + r * 1.6, zw)], 6, m).move(-g.gx, y, 0)]
        w = join([lathe([(r * .5, -.09), (r * .93, -.09), (r, -.03), (r, .03), (r * .93, .09), (r * .5, .09)] if detail else [(r * .5, -.09), (r, -.06), (r, .06), (r * .5, .09)], 12 if detail else 8, "tyre", "y"), cyl(r * .55, .16, 6, u, "y").move(0, -.08, 0)])
        parts = [pair(join(leg + [w.move(-g.gx + .05, y + (.12 if not g.spats else 0), -gz + r)] + ([] if g.spats else [block((-g.gx - .3, y - .1, -gz * .55), (-g.gx + .28, y - .06, min(zw, -g.dn * .3)), 0, u)])))]
        if g.ngx:
            n = join([w.scale((.7, .7, .7)).move(-g.ngx, 0, -gz + r * .7), bars([(-g.ngx, 0, -g.dn * .5)], [(-g.ngx, 0, -gz + r * .7)], .06, 6, u)])
            tilt = 0.0
        else:
            xt, zt2 = -L + .9, -g.dn * .1 - .55
            n = join([w.scale((.4, .5, .4)).move(xt, 0, zt2 + r * .4), bars([(xt + .15, 0, g.up * .1)], [(xt, 0, zt2 + r * .4)], .045, 4, u)])
            tilt = math.degrees(math.atan2(gz + zt2, -g.gx - xt))
        p = join([p] + parts + [n]).move(g.gx, 0, gz)
        if tilt:
            p = p.rot("y", -tilt)
        p = p.move(0, 0, -p.v[:, 2].min())
    return p


HELICOPTERS = dict(                                             # l, w, h of the cabin, tail: length of the boom, D rotor, n blades; coax: two rotors; tailD: tail rotor
    seaking=dict(l=11.0, w=2.1, h=2.3, tail=6.0, D=18.9, n=5, tailD=3.2, gear=1.0, sponsons=2.0, nose=.5), ka25=dict(l=7.4, w=1.9, h=2.0, tail=2.2, D=15.7, n=3, tailD=0, gear=1.1, coax=1.4, nose=.6),
    alouette=dict(l=4.2, w=2.2, h=2.0, tail=6.0, D=11.0, n=3, tailD=1.9, gear=.9, nose=.9, skeleton=True), whirlwind=dict(l=7.6, w=1.8, h=2.9, tail=7.2, D=16.2, n=3, tailD=2.6, gear=.9, nose=.35, high=True),
    sycamore=dict(l=5.6, w=1.7, h=1.9, tail=7.4, D=14.8, n=3, tailD=2.4, gear=.8, nose=.7), dragonfly=dict(l=5.4, w=1.6, h=1.8, tail=7.6, D=14.6, n=3, tailD=2.4, gear=.8, nose=.8))


def helicopter(kind, top="#5b6468", under=None, sign=None, fold=False, doors=True, spin="#2a2c2d", **change):
    """parked helicopter, wheels on z = 0, rotor head above the origin, nose to +X. fold: blades laid back over the tail"""
    g = type("H", (), {**dict(coax=0, sponsons=0, skeleton=False, high=False), **HELICOPTERS.get(kind, {}), **change})
    m, u = coat(top, .5, dirt=.4), coat(under or top, .5, dirt=.4)
    l, w, h, z = g.l, g.w / 2, g.h, g.gear
    a, b = l * .45, -l * .55
    rows = [(b, w * .45, z + h * .45, z + h * .9), (b + l * .2, w * .9, z + h * .12, z + h, 3), (a - l * .35, w, z, z + h, 3.2), (a - l * .14, w * .92, z + .05, z + h * .86, 2.7), (a - l * .04, w * .6, z + h * .14, z + h * .56), (a, w * .2, z + h * .24, z + h * .4)]
    f = body(spline_table([tuple(r) + (2.0,) * (5 - len(r)) for r in rows], 13), 14, m)
    parts = [f, body([(b - g.tail, .12, z + h * .78, z + h * .98), (b, w * .42, z + h * .45, z + h * .92)], 8, m) if not g.skeleton else lattice((b + .3, 0, z + h * .6), (b - g.tail, 0, z + h * .8), .7, .3, 7, .03, m, 3)]
    parts.append(body([(b + l * .12, w * .35, z + h * .9, z + h * 1.02), (-.3, w * .6, z + h * .9, z + h * 1.22, 3), (a - l * .28, w * .5, z + h * .9, z + h * 1.12, 3), (a - l * .22, w * .3, z + h * .88, z + h * 1.0)], 10, m))
    k = f.keep((f.centers()[:, 0] > a - l * .24) & (f.centers()[:, 2] > z + h * .46)).push(.015).mat("canopy")
    parts.append(k)
    if doors:
        parts.append(pair(block([(b + l * .32, w * .97, z + h * .1), (b + l * .28, w * .9, z + h * .6), (b + l * .5, w * .95, z + h * .6)], [(b + l * .52, w * 1.0, z + h * .78), (b + l * .22, w * .97, z + h * .74), (b + l * .56, w * 1.0, z + h * .74)], 0, "canopy")))
    top_ = z + h * 1.2 + .3
    for i in range(2 if g.coax else 1):
        zz = top_ + i * g.coax
        parts += [cyl(.12, zz - z - h, 8, "gunsteel").move(0, 0, z + h), cyl(.34, .22, 10, "gunsteel").move(0, 0, zz - .1)]
        for j in range(g.n):
            t = 360 / g.n * j + 30 * i + 17
            R = g.D / 2
            if fold:
                t = 180 + (j - (g.n - 1) / 2) * 5
            P = [np.array([(r, -.2, 0), (r, .24, 0), (r, .24, .035), (r, -.2, .05)]) * (1, .5 if r < 1.2 else 1, 1) - (0, 0, .35 * (r / R) ** 2 * R / 8) for r in np.linspace(.3, R, 6)]
            parts.append(outward(loft(P, coat(spin, .6))).rot("z", t).move(0, 0, zz))
    xt = b - g.tail
    fin = panel([(0, .8, 1.3, 0, .12), (h * .75, -.1, .8, 0, .1)], m, FOIL[[0, 2, 4, 6, 8, 10]]).rot("x", 90)
    if g.coax:
        parts += [fin.move(xt + 1.2, s * w * 1.0, z + h * .75) for s in (-1, 1)] + [block((xt + .4, -w, z + h * .78), (xt + 1.3, w, z + h * .86), .03, m)]
    else:
        parts.append(fin.move(xt + .6, 0, z + h * .85))
        r = g.tailD / 2
        parts.append(join([_blade(g.tailD, .5, coat(spin, .5), 0).rot("x", t) for t in (20, 140, 260)]).rot("z", 90).move(xt - .1, -.3, z + h * 1.5))
    r = .34
    t = lathe([(r * .5, -.1), (r, -.07), (r, .07), (r * .5, .1)], 10, "tyre", "y")
    legs = [(a - l * .22, w * .85), (b + l * .22, w * 1.35)] if not g.sponsons else [(.6, w + .7), (b - g.tail * .4, .12)]
    for x, y in legs:
        parts.append(pair(join([t.move(x, y, r), bars([(x, y * .7, z + .3)], [(x, y, r)], .06, 5, u)])))
    if g.sponsons:
        parts.append(pair(body([(-.4, .1, z + .1, z + .3), (.3, .38, z - .2, z + .5), (1.4, .38, z - .2, z + .5), (2.2, .1, z + .1, z + .3)], 8, m).move(0, w + .7, 0)))
        parts.append(pair(bars([(.6, w * .8, z + h * .5)], [(.6, w + .7, z + .3)], .12, 6, m)))
    p = join(parts)
    if sign:
        r = h * .3
        for col, poly in sign:
            o = _cap(ccw(np.asarray(poly, float) * r), 0, coat(col, .5, dirt=.2)).xf(np.array([[-1, 0, 0, b + l * .12], [0, 0, 1, 3], [0, 1, 0, z + h * .55], [0, 0, 0, 1.]]))
            p = p + pair(project(o, f, (0, -1, 0), .02))
    return p.move(0, 0, -p.v[:, 2].min())


mat.define("tyre", lambda nm: _coat(nm, "#1a1a19", .85, 0, .3, .1, 0, 0, 0))
mat.define("canopy", lambda nm: _coat(nm, "#16232a", .16, 0, 0, .15, .5, 0, 0))


def project(p, onto, way=(0, 0, -1), up=.02, far=60.0):
    """lays a flat part onto another one along a direction: signs on wings, numbers on hulls and towers. Points beside the surface go to its nearest place"""
    from mathutils.bvhtree import BVHTree
    t = BVHTree.FromPolygons([Vector(v) for v in onto.v], [f.tolist() for f in onto.faces()])
    d = Vector(way).normalized()
    q, miss, s = p.copy(), [], []
    for i, v in enumerate(p.v):
        h, n, _, _ = t.ray_cast(Vector(v) - d * far, d)
        if h is None:
            miss.append(i)
            continue
        s.append((h - Vector(v)).dot(d))
        q.v[i] = np.array(h) - np.array(d) * up
    for i in miss:
        h, n, _, _ = t.find_nearest(Vector(p.v[i]) + d * (float(np.mean(s)) if s else 0))
        q.v[i] = np.array(h) - np.array(d) * up
    return q


def roundel(*colors, sizes=None, r=1.0):
    """rings of colours from outside to inside, for sign="""
    s = sizes or np.linspace(1, 0, len(colors) + 1)[:-1]
    return [(c, disc(0, 0, r * k, n=16)) for c, k in zip(colors, s)]


INSIGNIA = dict(us1945=[("#2a3a55", disc(0, 0, .62, n=16)), ("#2a3a55", _box(-1.18, -.24, 1.18, .24)), ("#dcd9d0", _box(-1.1, -.16, 1.1, .16)), ("#2a3a55", disc(0, 0, .58, n=16)), ("#dcd9d0", star(0, 0, .58))],
                us1942=[("#2a3a55", disc(0, 0, .9, n=18)), ("#dcd9d0", star(0, 0, .88))], japan=roundel("#a8202a"), japan_white=roundel("#dcd9d0", "#a8202a", sizes=(1, .86)),
                britain=roundel("#26365f", "#dcd9d0", "#a8202a"), france=roundel("#a8202a", "#dcd9d0", "#26365f"), spain=roundel("#a8202a", "#e0b030", "#a8202a"), brazil=roundel("#2f7a3a", "#e0b030", "#26365f", sizes=(1, .8, .5)),
                india=roundel("#d9822b", "#dcd9d0", "#2f7a3a"), netherlands=roundel("#a8202a", "#dcd9d0", "#26365f"), italy=roundel("#2f7a3a", "#dcd9d0", "#a8202a"), germany=[("#dcd9d0", _box(-1, -.3, 1, .3)), ("#dcd9d0", _box(-.3, -1, .3, 1)), ("#161616", _box(-1, -.17, 1, .17)), ("#161616", _box(-.17, -1, .17, 1))],
                russia=[("#dcd9d0", star(0, 0, 1.0)), ("#a8202a", star(0, 0, .82))], china=[("#a8202a", _box(-1.1, -.2, 1.1, .2)), ("#e0b030", _box(-1.1, -.06, 1.1, .06)), ("#e0b030", star(0, 0, .66)), ("#a8202a", star(0, 0, .54))],
                turkey=[("#a8202a", _box(-1, -.8, 1, .8)), ("#dcd9d0", disc(-.2, 0, .5, n=16)), ("#a8202a", disc(-.06, 0, .4, n=16)), ("#dcd9d0", star(.42, 0, .26, 180))], argentina=roundel("#6fa3cf", "#dcd9d0", "#6fa3cf"), australia=roundel("#26365f", "#dcd9d0", "#a8202a"), peru=roundel("#a8202a", "#dcd9d0", "#a8202a"),
                mexico=[("#a8202a", star(0, 0, 1.0, 90, .55, 3)), ("#dcd9d0", star(0, 0, .62, 90, .55, 3)), ("#2f7a3a", star(0, 0, .32, 90, .55, 3))], colombia=roundel("#e0b030", "#26365f", "#a8202a"), ethiopia=roundel("#2f7a3a", "#e0b030", "#a8202a"), persia=roundel("#2f7a3a", "#dcd9d0", "#a8202a"), austria=[("#dcd9d0", _box(-1, -1, 1, 1)), ("#a8202a", _box(-1, -1, 1, -.33)), ("#a8202a", _box(-1, .33, 1, 1))])


def _ship_park(self, kind, spots, deck, fold=False, label="planes", **kw):
    """aircraft or helicopters on a Deck. spots: (x, y, heading in degrees: 0 = nose to the bow); kw: see aircraft() / helicopter()"""
    one = helicopter(kind, fold=fold, **kw) if kind in HELICOPTERS else aircraft(kind, fold, **kw)
    out = []
    for q in spots:
        x, y, a = (tuple(q) + (0,))[:3]
        g = math.degrees(math.atan((float(deck.z(x + 3)) - float(deck.z(x - 3))) / 6))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot("y", -g) @ rot("z", a), (x, y, float(deck.z(x)) + .02)
        out.append(m)
    return self.add(stamp(one, out), label)


Ship.park = _ship_park


def crew(spots, colors=("#c9a53a", "#8f2f2a", "#33598c", "#3f6b45", "#7a6a4a", "#d8d4c8"), seed=0, lite=True, poses=(0, 1, 2, 3, 5), hats=None, **kw):
    """men at spots (x, y, z[, turn[, pose]]); every one gets another colour and pose. Add with soft=True"""
    r = np.random.default_rng(seed)
    out = []
    for q in spots:
        x, y, z, a, po = (tuple(q) + (r.uniform(0, 360), None)[len(q) - 3:])[:5] if len(q) < 5 else q
        c = colors[r.integers(len(colors))]
        out.append(sailor(c, hat=hats or c, pose=int(poses[r.integers(len(poses))]) if po is None else po, h=r.uniform(1.7, 1.85), lite=lite, **kw).rot("z", a).move(x, y, z))
    return join(out)


# ---------------------------------------------------------------- hangar, galleries and deck gear
def bays(a, b, z0, z1, kinds, side=1, mat="ship", roller=None, post=.32, deep=.45, sill=.18, head=.45, brackets=1.2, inset=.28):
    """side of a hangar from the plan point a (aft) to b (forward), one letter for each bay from aft: o open, s shutter, h shutter half up, w wall, p wall with scuttles, d wall with a door, l louvres.
    Posts stand between the bays; brackets: reach of the knees that carry the overhanging deck; side: 1 port, -1 starboard"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    n = len(kinds)
    r = roller or curtain()
    w = L / n
    x = np.arange(n + 1) * w                                    # local: u along, v outwards, z up
    o = [block(np.c_[x - post / 2, np.full(n + 1, -deep), np.full(n + 1, z0)], np.c_[x + post / 2, np.zeros(n + 1), np.full(n + 1, z1)], .04, mat),
         block((0, -deep * .8, z1 - head), (L, .06, z1), .04, mat), block((0, -deep * .8, z0), (L, .04, z0 + sill), .03, mat)]
    if brackets:
        o.append(stamp(plate([(0, 0), (0, -brackets * 1.1), (brackets, 0)], .1, mat, plane="yz"), [(u, 0, z1) for u in x]))
    for i, k in enumerate(kinds):
        u0, u1 = x[i] + post / 2, x[i + 1] - post / 2
        zz = z1 - head
        if k in "sh":
            low = z0 + sill if k == "s" else z0 + (zz - z0) * .55
            o += [block((u0, -inset - .05, low), (u1, -inset, zz), 0, r), block((u0, -inset - .12, zz - .4), (u1, -inset + .1, zz), .06, mat)]
            if k == "s":
                c = np.arange(u0 + 1.3, u1 - .6, 1.6)
                o.append(block(np.c_[c - .035, 0 * c - inset, 0 * c + low], np.c_[c + .035, 0 * c - inset + .05, 0 * c + zz], 0, mat))
        elif k in "wpdl":
            o.append(block((u0, -inset - .05, z0 + sill), (u1, -inset, zz), 0, mat))
            c = np.arange(u0 + .9, u1 - .3, 1.15)
            if len(c) and k == "w":
                o.append(block(np.c_[c - .03, 0 * c - inset, 0 * c + z0 + sill], np.c_[c + .03, 0 * c - inset + .1, 0 * c + zz], 0, mat))
            if k == "p":
                c = np.arange(u0 + 1.0, u1 - .5, 1.9)
                o.append(ports(np.c_[c, 0 * c - inset, 0 * c + (z0 + zz) / 2 + .3], np.tile([(0, 1, 0)], (len(c), 1))))
            if k == "d":
                o.append(door(((u0 + u1) / 2, -inset, z0 + sill), (0, 1, 0)))
            if k == "l":
                c = np.arange(z0 + sill + .4, zz - .3, .32)
                o.append(block(np.c_[0 * c + u0 + .2, 0 * c - inset, c], np.c_[0 * c + u1 - .2, 0 * c - inset + .09, c + .14], 0, mat))
    p = join(o)
    d = (b - a) / L
    v = np.array([-d[1], d[0]]) * (1 if side > 0 else -1)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 3] = (d[0], d[1], 0), (v[0], v[1], 0), (a[0], a[1], 0)
    return p.xf(m) if side > 0 else outside_in(p, m)


def outside_in(p, m):
    """a part through a matrix that mirrors (fast)"""
    q = mirror(p)
    q.v = p.v @ m[:3, :3].T + m[:3, 3]
    return q


def catwalk(line, w=1.3, drop=1.6, wall=.55, high=1.05, knees=3.0, mat="ship", floor=None, reach=1.5, net=None):
    """walkway along the outside of a flight deck. line: points of the deck's edge (Deck.edge). drop: how far it lies below the deck; wall: height of its solid outer plate, high: height of the rail above it;
    knees: distance of the brackets below (0: none), reach: their height; net: colour of a safety net that leans outwards instead of a rail"""
    P = np.asarray(line, float)
    o = P[:, :2]
    s = 1 if o[:, 1].mean() > 0 else -1
    e = offset(o, -w * s, closed=False) if o[-1, 0] > o[0, 0] else offset(o, w * s, closed=False)
    z = P[:, 2] - drop
    m = floor or coat("#42484b", .7)
    out = [grid(np.stack([xyz(o, z), xyz(e, z), xyz(e, z - .1), xyz(o, z - .1)], 1), wrap=True, mat=m, caps=True)]
    if wall:
        out.append(grid(np.stack([xyz(e, z), xyz(e, z + wall), xyz(offset(e, .05, False), z + wall), xyz(offset(e, .05, False), z)], 1), wrap=True, mat=mat, caps=True))
    if net:
        f = offset(e, (1.6 if o[-1, 0] < o[0, 0] else -1.6) * s, closed=False)
        g = grid(np.stack([xyz(e, z + .5), xyz(f, z + .9)], 1), mat=mesh_net(net, .32, .24))
        out += [g, bars(xyz(f, z + .9)[:-1], xyz(f, z + .9)[1:], .035, 4, mat), bars(xyz(e, z + .3)[::2], xyz(f, z + .9)[::2], .03, 3, mat)]
    elif high > wall:
        out.append(rail(xyz(e, z), high, 2.4, 2 if wall else 3))
    if knees:
        Q, _ = walk(np.c_[P, e], knees)
        A, B = np.c_[Q[:, 0], Q[:, 1], Q[:, 2] - drop - reach], np.c_[Q[:, 3], Q[:, 4], Q[:, 2] - drop - .1]
        out += [bars(A, B, .07, 4, mat), bars(np.c_[Q[:, 0], Q[:, 1], B[:, 2]], B, .07, 4, mat), bars(A, np.c_[Q[:, :2], Q[:, 2] - .3], .07, 4, mat)]
    return join([outward(out[0])] + [outward(out[1])] + out[2:] if wall else [outward(out[0])] + out[1:])


def girders(deck, x0, x1, step=4.0, depth=.9, inset=.4, long=3, mat="ship"):
    """beams under an overhanging flight deck"""
    x = np.arange(x0, x1 + .01, step)
    z = deck.z(x) - deck.thick
    a, b = -deck.y(x, -1) + inset, deck.y(x, 1) - inset
    out = [block(np.c_[x - .08, a, z - depth], np.c_[x + .08, b, z + .05], 0, mat), block(np.c_[x - .22, a, z - depth - .06], np.c_[x + .22, b, z - depth], 0, mat)]
    for k in np.linspace(-.72, .72, long):
        y = np.where(k < 0, k * -a, k * b)
        out.append(bars(np.c_[x[:-1], y[:-1], z[:-1] - depth * .5], np.c_[x[1:], y[1:], z[1:] - depth * .5], depth * .42, 4, mat))
    return join(out)


def posts(foot, head, r=.22, mat="ship", brace=False, plate=True):
    """pillars from points foot to points head (n,3); brace: crossed rods between neighbours"""
    A, B = np.atleast_2d(np.asarray(foot, float)), np.atleast_2d(np.asarray(head, float))
    out = [bars(A, B, r, 8, mat)]
    if plate:
        out.append(block(A - (r * 1.8, r * 1.8, 0), A + (r * 1.8, r * 1.8, .1), 0, mat))
        out.append(bars(B - (B - A) * .12, B, r, 8, mat, r * 1.7))
    if brace and len(A) > 1:
        out += [bars(A[:-1] + (0, 0, .2), B[1:] - (0, 0, .2), r * .3, 3, mat), bars(A[1:] + (0, 0, .2), B[:-1] - (0, 0, .2), r * .3, 3, mat)]
    return join(out)


def arrestor(deck, xs, half=9.5, mat="wire", h=.14):
    """arrestor wires across a deck with their sheaves"""
    xs = np.asarray(xs, float)
    z = deck.z(xs)
    A, B = np.c_[xs, 0 * xs - half, z + h], np.c_[xs, 0 * xs + half, z + h]
    f = np.concatenate([np.c_[xs, 0 * xs + k * half, z] for k in (-.96, -.45, .45, .96)])
    return join([bars(A, B, .035, 4, mat), block(f - (.22, .16, 0), f + (.22, .16, .2), .03, "gunsteel")])


def barrier(deck, x, half=9.5, h=1.3, up=True):
    """crash barrier: two posts and three cables; up = False: folded on the deck"""
    z = float(deck.z(x))
    if not up:
        return join([bars([(x, s * half, z + .1)], [(x - 1.4, s * half, z + .12)], .12, 6) for s in (-1, 1)] + [bars([(x - .5 * k, -half, z + .08) for k in range(3)], [(x - .5 * k, half, z + .08) for k in range(3)], .03, 3, "wire")])
    return join([bars([(x, s * half, z)], [(x, s * half, z + h)], .13, 6) for s in (-1, 1)] + [bars([(x, -half, z + h * k) for k in (.35, .65, .95)], [(x, half, z + h * k) for k in (.35, .65, .95)], .03, 3, "wire")])


def lift(deck, x, y, l=14.0, w=13.0, down=0.0, top=None, cut=None):
    """aircraft lift. down = 0: a joint in the deck; else metres below the deck: returns the platform and its rails, and cut must be the deck's part, which is returned with the hole as second value"""
    if not down:
        return join([deck.frame(x, y, l, w, .2), deck.frame(x, y, l - .7, w - .7, .06)])
    z = float(deck.z(x))
    hole = block((x - l / 2, y - w / 2, z - deck.thick - 1), (x + l / 2, y + w / 2, z + 1), 0, "fit")
    p = [block((x - l / 2 + .12, y - w / 2 + .12, z - down - .4), (x + l / 2 - .12, y + w / 2 - .12, z - down), .05, top or "fit")]
    c = np.array([(x + i * (l / 2 - .3), y + j * (w / 2 + .0), 0) for i in (-1, 1) for j in (-1, 1)])
    p.append(bars(c + (0, 0, z - down - 2), c + (0, 0, z - .1), .14, 6))
    e = [(x - l / 2, y - w / 2), (x + l / 2, y - w / 2), (x + l / 2, y + w / 2), (x - l / 2, y + w / 2)]
    for i in range(4):                                          # walls of the well
        q, t = e[i], e[(i + 1) % 4]
        p.append(grid(np.array([[(q[0], q[1], z - deck.thick - 3.2), (t[0], t[1], z - deck.thick - 3.2)], [(q[0], q[1], z - deck.thick), (t[0], t[1], z - deck.thick)]]), mat="dark").solid(.05, 1))
    return join(p), cut.cut(hole) if cut is not None else None


def tractor(c="#b08a2a"):
    """deck tractor"""
    return join([block((-1.3, -.65, .3), (1.2, .65, .85), .08, coat(c, .5)), block((-1.2, -.6, .85), (-.3, .6, 1.1), .06, coat(c, .5)), block((-.25, -.3, .85), (.05, .3, 1.35), .05, "gunsteel"), pair(join([cyl(.32, .22, 10, "tyre", "y").move(x, .5, .32) for x in (-.85, .8)]))])


def sailor(jersey="#3a4a6a", trousers="#2f3a52", skin_="#a87c5c", hat="#d8d4c8", pose=0, h=1.75, lite=False, cap="cap", vest=None):
    """a man for scale; feet at the origin, looking along +X; about 480 triangles (lite: 215). Add him with soft=True.
    pose: 0 standing, 1 walking, 2 arms up (signals), 3 hands on a rail, 4 binoculars, 5 pointing; cap: "cap" (peaked), "sailor" (round, no peak), "helmet", "none"; vest: colour of a life jacket"""
    k = h / 1.75
    c = [coat(x, .85, dirt=.4, edge=0) for x in (jersey, trousers, skin_, hat)]
    f, b, lean = {0: (.05, -.03, 0), 1: (.30, -.28, .05), 2: (.06, -.06, 0), 3: (.16, -.20, .08), 4: (.05, -.05, -.03), 5: (.12, -.10, .02)}[pose]
    n = 6 if lite else 8
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    R = [(.88, .150, .100, 0), (1.02, .140, .098, .01), (1.18, .165, .118, .02), (1.34, .190, .122, .02), (1.44, .172, .092, .01), (1.50, .072, .062, .01), (1.56, .055, .055, .015)]
    R = R if not lite else [R[i] for i in (0, 1, 3, 4, 6)]
    T = np.array([np.stack([np.cos(a) * q[2] + q[3] + lean * (q[0] - .88) * 2, np.sin(a) * q[1], 0 * a + q[0]], 1) for q in R])
    top = lambda z: lean * (z - .88) * 2
    out = [grid(T, wrap=True, mat=c[0], caps=True)]
    for s_, x in ((1, f), (-1, b)):
        kn = (x * .55 + .06 + (.05 if x < 0 else 0), s_ * .10, .50)
        an = (x, s_ * .105, .09)
        out.append(tube(np.array([(0, s_ * .085, .95), kn, an]) if lite else path([(0, s_ * .085, .95), (kn[0] * .5 + .01, s_ * .095, .74), kn, (x * .85 + .01, s_ * .105, .30), an], 6), np.linspace(.095, .058, 3 if lite else 6), 5 if lite else 7, c[1]))
        out.append(block((x - .09, s_ * .105 - .045, 0), (x + .17, s_ * .105 + .045, .085), 0 if lite else .03, "dark"))
    sh = np.array([top(1.43), .205, 1.42])
    E, H = {0: ((.0, .27, 1.16), (.06, .25, .92)), 1: ((-.16, .27, 1.18), (-.10, .27, .93)), 2: ((.06, .46, 1.50), (.10, .50, 1.78)), 3: ((.14, .29, 1.18), (.36, .24, 1.08)), 4: ((.20, .30, 1.36), (.17, .10, 1.62)), 5: ((.02, .27, 1.16), (.07, .24, .94))}[pose]
    for s_ in (1, -1):
        e, w = np.array(E), np.array(H)
        if pose == 1 and s_ < 0:
            e, w = np.array((.10, .27, 1.17)), np.array((.32, .23, 1.06))
        if pose == 5 and s_ < 0:
            e, w = np.array((.24, .24, 1.42)), np.array((.52, .20, 1.46))
        P = np.array([sh - (0, .03, .0), e + (top(1.2), 0, 0), w + (top(1.0), 0, 0)]) * (1, s_, 1)
        out.append(tube(P if lite else path(P, 5), np.linspace(.060, .040, 3 if lite else 5), 5 if lite else 6, c[0]))
        out.append(ball(.052, c[2], 5 if lite else 6, (1.1, .75, 1.2)).move(*(P[2] + (P[2] - P[1]) * .12)))
    hx = top(1.6) + .02
    out.append(ball(.105, c[2], 6 if lite else 10, (.98, .80, 1.18)).move(hx, 0, 1.645))
    if not lite:
        out += [block((hx + .09, -.012, 1.60), (hx + .125, .012, 1.655), .008, c[2]), block((hx + .02, -.05, 1.555), (hx + .09, .05, 1.60), .015, c[2])]
    m = 7 if lite else 12
    if cap == "cap":
        out += [lathe([(.092, 0), (.095, .05), (.128, .085), (.10, .105), (0, .11)], m, c[3]).move(hx - .005, 0, 1.685), block((hx + .06, -.07, 1.688), (hx + .165, .07, 1.70), 0, "dark")]
    elif cap == "sailor":
        out.append(lathe([(.096, 0), (.105, .045), (.09, .075), (0, .08)], m, c[3]).move(hx - .01, 0, 1.70))
    elif cap == "helmet":
        out.append(lathe([(.135, 0), (.125, .03), (.10, .10), (.05, .135), (0, .14)], m, c[3]).move(hx, 0, 1.665))
    if vest:
        V = T[1:-2] * (1.22, 1.10, 1)
        out.append(grid(V, wrap=True, mat=coat(vest, .8), caps=True))
    if pose == 4:
        out.append(block([(hx + .12, y - .025, 1.62) for y in (-.035, .035)], [(hx + .26, y + .025, 1.67) for y in (-.035, .035)], 0, "dark"))
    p = join(out).scale(k)
    p.sm[:] = True
    return p


# ================================================================ whole carriers from a few numbers
def shiplines(loa, beam, draft, top, bow=7.0, stern=6.0, wide=None, fore=3.2, aft=3.4, roundbow=.3, transom=.9, fine=1.0, flare=.5, ends=None):
    """lines for Hull() of a big ship from its main measures. ends: x of stern and bow at the top (None: the whole length). top: height where the lines end (the highest edge of the hull); bow, stern: how far the ends reach out over the waterline;
    wide: half breadth at the top (None: half the beam); fore, aft: fullness of the deck edge at the ends (2 pointed, 5 blunt); fine: below 1 a sharper waterline; flare: 0 the bow widens early, 1 only just below the deck"""
    a, f = ends or (-loa / 2, loa / 2)
    b = beam / 2
    w0, w1 = a + stern, f - bow
    W = wide or b
    g = .25 + .5 * (1 - flare)
    mix = lambda p, q, t: p + (q - p) * t
    return [(-draft, w0 + .145 * loa, w1 - .036 * loa, b * .64, 1.35 * fine, 1.2), (-draft * .84, w0 + .085 * loa, w1 - .018 * loa, b * .93, 1.45 * fine, 1.4), (-draft * .4, w0 + .028 * loa, w1 - .006 * loa, b * 1.01, 1.55 * fine, 1.7),
            (0, w0, w1, b, 1.7 * fine, 2.1, 0, transom * .4), (top * .34, mix(w0, a, .55), w1 + bow * .27, mix(b, W, .2), mix(1.7 * fine, fore, g * .4), 2.7, 0, transom * .7),
            (top * .68, mix(w0, a, .85), w1 + bow * .6, mix(b, W, .6), mix(1.7 * fine, fore, g), mix(2.7, aft, .6), roundbow * .4, transom * .9), (top, a, f, W, fore, aft, roundbow, transom)]


def _round(x0, x1, z0, z1, r=.3, n=3):
    """box outline with round corners, for openings"""
    r = min(r, (x1 - x0) * .45, (z1 - z0) * .45)
    o = []
    for cx, cz, a in ((x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180), (x1 - r, z0 + r, 270)):
        t = np.radians(a + np.linspace(0, 90, n + 1))
        o += list(zip(cx + r * np.cos(t), cz + r * np.sin(t)))
    return np.array(o)


def openings(p, h, holes, mat="fit", rim="ship", r=.3):
    """cuts real openings into a hull (or any part with a Hull h). holes: (x0, x1, z0, z1, side 1/-1/0 both, depth). Returns the part and the frames round the holes"""
    tool, frames_ = [], []
    for x0, x1, z0, z1, side, deep in holes:
        for s in ((1, -1) if not side else (side,)):
            ys = [float(h.y(x, z)) for x in (x0, (x0 + x1) / 2, x1) for z in (z0, z1)]
            a, b = min(ys) - deep, max(ys) + 1.5
            o = _round(x0, x1, z0, z1, r)
            tool.append(outward(plate(o, b - a, mat).move(0, s * (a + b) / 2, 0)))
            q = _round(x0 - .1, x1 + .1, z0 - .1, z1 + .1, r + .1)
            frames_.append(tube(np.array([h.on(x, z, s, .01)[0] for x, z in q]), .07, 4, rim, closed=True))
    return p.cut(join(tool)), join(frames_)


def hole_row(x0, x1, z0, z1, l=3.0, gap=1.5, side=0, deep=2.0):
    """row of equal openings for openings()"""
    n = max(1, int((x1 - x0 + gap) / (l + gap)))
    return [(x0 + i * (l + gap), x0 + i * (l + gap) + l, z0, z1, side, deep) for i in range(n)]


def deckline(h, z, x0, x1, out=.3, step=6.0, least=0.0):
    """points (x, y) for Deck() that follow the hull at height z, `out` metres outside of it"""
    x = np.unique(np.concatenate([np.arange(x0, x1, step), np.linspace(x1 - 2 * step, x1, 9), np.linspace(x0, x0 + step, 4)]))
    return [(a, max(float(h.y(a, z)) + out, least)) for a in x]


def widen(line, *bumps):
    """deck edge with parts that stand out. bumps: (x0, x1, y[, length of the slope aft, forward])"""
    l = np.array(line, float)
    x = [l[:, 0]]
    for b in bumps:
        a, f = (tuple(b[3:]) + (2.0, 2.0))[:2] if len(b) != 4 else (b[3], b[3])
        x.append(np.array([b[0] - a, b[0], b[1], b[1] + f]))
    x = np.unique(np.concatenate(x))
    y = np.interp(x, l[:, 0], l[:, 1])
    for b in bumps:
        a, f = (tuple(b[3:]) + (2.0, 2.0))[:2] if len(b) != 4 else (b[3], b[3])
        y = np.maximum(y, np.interp(x, [b[0] - a, b[0], b[1], b[1] + f], [0, b[2], b[2], 0]))
    return [(p, q) for p, q in zip(x, y) if l[0, 0] <= p <= l[-1, 0]]


def overhang(h, d, side, x0, x1, drop=4.0, lip=.6, step=3.0, ribs=0.0, mat="ship"):
    """plated underside of a deck that stands out from the hull (angled decks, lifts, gun platforms), from the deck's edge down to the side of the hull; drop: greatest depth"""
    E = d.edge(side, x0, x1, step, -.12)
    x, y = E[:, 0], np.abs(E[:, 1])
    zt = d.z(x) - d.thick + .06
    hy = h.y(x, np.minimum(zt - 1.0, h.deck(x) - .05))
    dn = np.clip((y - hy) * .75, 0, drop)
    lp = np.minimum(lip, dn + .15)
    zz = np.minimum(zt - lp - dn, h.deck(x) - .1)
    iy = np.minimum(h.y(x, zz) - .25, y)
    R = np.stack([np.stack([x, y, zt], 1), np.stack([x, y, zt - lp], 1), np.stack([x, iy, zt - lp - dn], 1), np.stack([x, np.minimum(iy, hy) - .3, zt], 1)], 1)
    p = grid(R, wrap=True, mat=mat, caps=True)
    out = [outward(p)]
    if ribs:
        k = [i for i in range(len(x)) if y[i] - hy[i] > 1.2]
        out.append(bars(R[k, 1] + (0, .05, 0), R[k, 2] + (0, .05, 0), .09, 4, mat))
    p = join(out)
    return p if side > 0 else mirror(p)


def island(y, z, levels, mat="ship", roof="fit", reach=1.3):
    """bridge block of a carrier, level by level from the deck up. y: its middle line (negative = starboard), z: height of the deck. Returns the part and the height of every level's roof.
    levels: (x aft, x forward, width, height, flags[, dict]). flags: p scuttles, w windows in front, W windows all round, d doors towards the deck, D doors on both sides, b platform with a bulwark round its floor, r with an open rail,
    f the platform only in front, m rolled hammocks on it, o open bridge on top, R rail on its roof, v louvres, k ribs, L ladder at its back. dict: a, f corner radii aft and forward; y shift outboard; z own foot; out reach of the platform; h window height; ww window width"""
    out, tops, inn = [], [], 1 if y < 0 else -1
    for i, l in enumerate(levels):
        x0, x1, w, h, fl = l[:5]
        o = dict(l[5]) if len(l) > 5 else {}
        yc = y - inn * o.get("y", 0.0)
        z0 = z + o["z"] if "z" in o else (tops[-1] if tops else z)
        p = plan(x0, x1, yc - w / 2, yc + w / 2, aft=o.get("a", min(w * .22, 1.2)), fwd=o.get("f", w * .42), n=5)
        dr = []
        if "d" in fl or "D" in fl:
            n = max(1, int((x1 - x0) / 9))
            for k in range(n):
                xx = x0 + (x1 - x0) * (k + .5) / n
                dr.append((xx, yc + inn * w / 2))
                if "D" in fl:
                    dr.append((xx, yc - inn * w / 2))
        win = None
        if "w" in fl or "W" in fl:
            lim = x1 - max(w * .75, (x1 - x0) * .4)
            win = dict(z=h * .46, h=o.get("h", min(1.0, h * .4)), w=o.get("ww", .85), sel=(lambda x, y_, nx, ny, lim=lim: x > lim) if "w" in fl else None)
        out.append(house(p, z0 - (.05 if i else .1), z0 + h, mat, roof, port=(h * .62, o.get("step", 2.6)) if "p" in fl else None, win=win, doors=dr, wall=1.15 if "o" in fl else 0, belt=.0))
        if "b" in fl or "r" in fl:
            e = o.get("out", reach)
            q = plan((x0 + x1) / 2 if "f" in fl else x0 - e * .7, x1 + e * 1.1, yc - w / 2 - e, yc + w / 2 + e, aft=o.get("a", .6) + e * .4, fwd=o.get("f", w * .42) + e, n=5)
            out.append(balcony(q, z0, 1.05, mat=mat, floor=roof, kind="wall" if "b" in fl else "rail", brackets=p))
            if "m" in fl:
                out.append(mantlets(q, z0 - .05, closed=True))
        if "R" in fl:
            out.append(rail(xyz(offset(ccw(p), -.12), z0 + h), 1.0, 1.7, closed=True))
        if "v" in fl:
            for s in (1, -1):
                xs = np.arange(x0 + 1.6, x1 - 2.6, 3.4)
                for zz in np.arange(z0 + h * .3, z0 + h * .75, .26):
                    out.append(block(np.c_[xs, 0 * xs + yc + s * w / 2 - .04, 0 * xs + zz], np.c_[xs + 1.6, 0 * xs + yc + s * w / 2 + .09, 0 * xs + zz + .12], 0, mat))
        if "k" in fl:
            out.append(ribs(p, z0 + .1, z0 + h - .1, 1.6, .08, .12))
        if "L" in fl:
            out.append(ladder((x0 - .12, yc, z0), (x0 - .12, yc, z0 + h), .5))
        tops.append(z0 + h)
    return join(out), tops


def dressing(y, z, levels, tops, reach=1.3, seed=1):
    """what stands about on an island: lockers and ventilators on the free roofs, ladders, rafts on the walls, signal lamps on the wings, whip aerials"""
    out, inn = [], 1 if y < 0 else -1
    rng = np.random.default_rng(seed)
    for i, l in enumerate(levels):
        x0, x1, w, h = l[:4]
        o = dict(l[5]) if len(l) > 5 else {}
        yc, z1 = y - inn * o.get("y", 0.0), tops[i]
        up = levels[i + 1] if i + 1 < len(levels) else None
        if up is not None and "z" not in (up[5] if len(up) > 5 else {}):
            for a, b in ((x0 + .9, up[0] - 1.6), (up[1] + 1.6, x1 - 1.4)):
                if b - a > 1.5:
                    for k in (1, -1):
                        out.append(clutter([(a, yc + k * (w / 2 - .55)), (b, yc + k * (w / 2 - .55))], z1, 1.7, int(rng.integers(99)), kinds="lvb", off=0))
            out.append(ladder((up[0] - .14, yc + w * .2, z1), (up[0] - .14, yc + w * .2, tops[i + 1] + .1), .5))
        if h > 2.1 and x1 - x0 > 12 and "w" not in l[4] and "W" not in l[4]:
            q = np.arange(x0 + 3, x0 + (x1 - x0) * .55, 4.4)
            out.append(stamp(raft(2.7, 1.35).rot("x", 80 * inn), [(x, yc + inn * (w / 2 + .3), z1 - h * .30) for x in q]))
            out.append(stamp(raft(2.7, 1.35).rot("x", -80 * inn), [(x, yc - inn * (w / 2 + .3), z1 - h * .30) for x in q + 1.5]))
        if ("w" in l[4] or "W" in l[4]) and "b" in l[4]:
            for k in (1, -1):
                out.append(searchlight(.36).rot("z", k * 70).move(x1 - w * .55, yc + k * (w / 2 + o.get("out", reach) - .5), tops[i] - h))
    x0, x1, w, h = levels[0][:4]
    out.append(clutter([(x0 + 1, y + inn * (w / 2 + .35)), (x1 - 2, y + inn * (w / 2 + .35))], z, 3.4, 5, kinds="lhbh", off=0))
    x0, x1, w, h = levels[-1][:4]
    out += [bars([(x0 + .5, y + k * w * .4, tops[-1])], [(x0 + .3, y + k * w * .55, tops[-1] + 5.5)], .035, 4, "fit", .012) for k in (1, -1)]
    return join(out)


def mast(x, y, z0, z1, kind="tripod", w=2.6, w1=None, r=.28, top=3.0, yards=(), plats=(), mat="ship", halyards=None, gaff=False):
    """ready mast from z0 to z1 with a thin pole of length `top` on it. kind: pole, tripod, lattice (four legs), tower (plated, streamlined). w, w1: width at the foot and at the top;
    yards: (height, width); plats: (height, radius) round platforms with a rail; halyards: height where the signal lines end; gaff: spar aft for the flag"""
    H = z1 - z0
    w1 = w1 if w1 is not None else w * .4
    if kind == "tripod":
        out = [tripod(x, y, z0, z1, (w * 1.15, w * .7), r, r * .62)]
    elif kind == "lattice":
        out = [lattice((x, y, z0), (x, y, z1), w, w1, max(4, int(H / (w * .75))), r * .5, mat)]
    elif kind == "tower":
        f = lambda k, t: np.c_[(o := ring(18, 1.0, k=3.0))[:, 0] * k * .72 + x, o[:, 1] * k * .5 + y, np.full(18, z0 + H * t)]
        out = [grid(np.array([f(w + (w1 - w) * t, t) for t in (0, .35, .7, .98, 1)]), wrap=True, mat=mat, caps=True), ladder((x - w * .36 - .05, y, z0), (x - w1 * .36 - .05, y, z1), .45)]
    else:
        out = [bars([(x, y, z0)], [(x, y, z1)], r, 10, mat, r * .55), ladder((x - r - .06, y, z0), (x - r * .7 - .06, y, z1), .4, .4, .018)]
    if top:
        out.append(bars([(x, y, z1 - .1)], [(x, y, z1 + top)], r * .36, 6, "fit", r * .16))
    for h, l in yards:
        out.append(yard(x, y, h, l, z1=halyards))
    for q in plats:
        h, k = q if np.ndim(q) else (q, w * .55)
        out.append(balcony(circle(x, y, k, 14), h, .95, .1, kind="rail", floor=mat))
        out.append(bars([(x, y, h - k * .8)] * 6, [(x + k * .85 * math.cos(a), y + k * .85 * math.sin(a), h - .08) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)], .05, 4, mat))
    if gaff:
        g = z0 + H * .72
        out.append(bars([(x - r, y, g)], [(x - H * .22, y, g + H * .13)], .06, 5, "fit"))
    return join(out)


def radome(r=1.5, c="#d8d6cd", foot=.8):
    """white radar dome on a short foot, standing on z = 0"""
    t = np.linspace(-.9, np.pi / 2, 12)
    m = coat(c, .45, dirt=.35)
    return join([lathe([(r * .55, 0), (r * .6, foot)], 18, "fit"), lathe(np.stack([np.cos(t) * r, np.sin(t) * r + foot + r * .75], 1), 24, m), lathe([(r * 1.012, foot + r * .72), (r * 1.012, foot + r * .78)], 24, m)])


def _dustbin(r=2.2, l=3.6):
    """lens radar Type 984: a wide drum looking along +X with a dark lens in front"""
    m = coat("#8f979a", .5)
    return join([lathe([(0, -l * .5), (r * .55, -l * .5), (r * .8, -l * .3), (r, l * .1), (r, l * .42), (r * 1.06, l * .44), (r * 1.06, l * .5), (r * .95, l * .5)], 28, m, "x"), lathe([(r * .95, l * .47), (r * .6, l * .56), (0, l * .6)], 28, mesh_net("#55606a", .22, .55), "x"),
                 lathe([(r * .94, l * .44), (0, l * .46)], 28, "dark", "x"), block([(-.7, s * r * 1.05 - .16, -r * 1.35) for s in (-1, 1)], [(.7, s * r * 1.05 + .16, .5) for s in (-1, 1)], .06, m), block((-.8, -r * 1.2, -r * 1.5), (.8, r * 1.2, -r * 1.3), .06, m)])


def _double(p, gap=.5):
    return join([p.move(gap, 0, 0), p.rot("z", 180).move(-gap, 0, 0)])


ANTENNAS = dict(                                                # all look along +X, turning axis at the origin; half height above it
    cxam=lambda: mattress(5.2, 4.8), sk=lambda: mattress(4.6, 4.6, (7, 7)), sk2=lambda: dish(2.6), sps6=lambda: bar_radar(5.5, 1.7), sps40=lambda: bar_radar(5.4, 2.6, depth=1.2), sps49=lambda: bar_radar(7.3, 4.2, depth=1.6), sps10=lambda: bar_radar(3.2, .8), sm=lambda: dish(1.25), sg=lambda: bar_radar(1.3, .5),
    t79=lambda: join([bars([(0, y, -1.0) for y in (-.7, .7)], [(0, y, 1.0) for y in (-.7, .7)], .05, 5), bars([(0, -.9, 0)], [(0, .9, 0)], .06, 5)]), t281=lambda: join([mattress(3.4, 2.0, (4, 2), curve=0.0)]), t277=lambda: dish(1.2), t293=lambda: bar_radar(2.4, .7), t960=lambda: mattress(4.8, 2.4, (6, 3)),
    t965=lambda: mattress(7.9, 2.7, (8, 3), depth=.8), t965d=lambda: join([mattress(7.9, 2.7, (8, 3), depth=.8).move(0, 0, z) for z in (-1.4, 1.4)]), t982=lambda: bar_radar(4.6, 1.0), t983=lambda: bar_radar(1.5, 4.6), t984=lambda: _dustbin(), t992=lambda: bar_radar(6.3, .8), t1022=lambda: bar_radar(7.6, 2.6, depth=1.8),
    lw01=lambda: mattress(8.0, 3.4, (10, 4), depth=.8, curve=.6), lw02=lambda: bar_radar(7.2, 2.6, depth=1.8), da02=lambda: bar_radar(4.4, 1.3, depth=1.0), vi01=lambda: bar_radar(1.8, 4.8, depth=.9),
    drbv20=lambda: mattress(8.2, 3.6, (10, 4), depth=.9, curve=.5), drbv23=lambda: bar_radar(6.4, 2.2, depth=1.6), drbi10=lambda: bar_radar(2.2, 4.4, depth=1.0), freya=lambda: mattress(3.2, 4.4, (4, 6)), gufo=lambda: _double(mattress(1.8, .9, (3, 2), depth=.2), .2),
    topsail=lambda: mattress(7.6, 5.4, (10, 8), dipoles=False, depth=1.0, curve=.9).rot("y", -20), headnet=lambda: _double(bar_radar(6.0, 1.8, depth=1.2).rot("y", -12), .5), topsteer=lambda: _double(mattress(5.4, 3.2, (8, 5), dipoles=False, depth=.5, curve=.5).rot("y", -14), .4), headlight=lambda: join([dish(1.7).move(0, y, 0) for y in (-1.9, 1.9)] + [dish(.8).move(.2, y, 2.2) for y in (-1.0, 1.0)] + [block((-1.4, -1.2, -1.2), (-.4, 1.2, 1.6), .1)]),
    tacan=lambda: join([lathe([(.62, -.6), (.7, -.5), (.7, .4), (.5, .75), (0, .85)], 18, coat("#c9c8c0", .5)), cyl(.5, .3, 14).move(0, 0, -.9)]), nav=lambda: bar_radar(1.9, .32, depth=.25))


def antenna(kind):
    """a radar aerial by name (see ANTENNAS); looks along +X, axis at the origin"""
    return ANTENNAS[kind]()


# ---- modern weapons, for GUNS
def _phalanx(paint="fit", steel="gunsteel", white="#d3d2ca"):
    w = coat(white, .45)
    base = join([cyl(1.25, .35, 18, paint), block((-.9, -.75, .35), (.9, .75, .75), .08, paint), block([(-.45, s * .72 - .14, .7) for s in (-1, 1)], [(.45, s * .72 + .14, 2.1) for s in (-1, 1)], .08, paint)])
    top = join([block((-.55, -.42, -.32), (.75, .42, .42), .08, paint), lathe([(.5, .35), (.52, 1.5), (.42, 1.95), (.2, 2.2), (0, 2.26)], 18, w), barrel(1.7, .13, .12, .5, .5, 0, 8, steel).move(0, 0, -.02), cyl(.38, .5, 14, steel, "y").move(-.1, -.25, -.55)])
    return base, top, 1.75


def _ak630(paint="fit", steel="gunsteel"):
    t = np.linspace(0, np.pi / 2, 7)
    base = join([cyl(1.1, .25, 20, paint), lathe([(1.0, .25), (1.0, .85)] + [(1.0 * math.cos(a), .85 + 1.0 * math.sin(a)) for a in t], 22, paint), block((.55, -.3, .5), (1.12, .3, 1.35), .08, "dark"), block((-.2, .86, .5), (.3, 1.05, 1.2), .05, paint)])
    return base, join([barrel(1.6, .16, .15, .5, .6, 0, 8, steel), cyl(.24, .45, 10, paint, "x").move(.7, 0, 0)]), 1.0


def _goalkeeper(paint="fit", steel="gunsteel"):
    base = join([cyl(1.5, .4, 20, paint), prism(plan(-1.3, 1.0, 1.25, aft=.3, fwd=.5), .4, 1.9, .1, paint, lean=.12), dish(.55, mat=paint, solid=True).move(1.0, -.7, 2.5), bars([(0, -.7, 1.8)], [(.75, -.7, 2.5)], .15, 6, paint), bar_radar(1.6, .35).move(-.6, 0, 2.9), bars([(-.7, 0, 1.8)], [(-.7, 0, 2.8)], .13, 6, paint)])
    return base, join([block((-.4, -.35, -.3), (.9, .35, .35), .08, paint), barrel(2.9, .2, .17, .7, .6, 0, 9, steel)]), 1.6


def _samarm(paint="fit", steel="gunsteel", missile="#c9c8c0", l=6.1, d=.6, n=2):
    """twin arm launcher with missiles on its rails"""
    m = coat(missile, .45)
    one = join([lathe([(d * .32, 0), (d / 2, .15), (d / 2, l * .78), (d * .3, l * .92), (0, l)], 12, m, "x")] + [plate([(0, d * .45), (l * .02, d * 1.25), (l * .11, d * 1.25), (l * .16, d * .45)], .05, m).rot("x", a) for a in (45, 135, 225, 315)] + [plate([(l * .42, d * .45), (l * .45, d * 1.05), (l * .55, d * 1.05), (l * .62, d * .45)], .05, m).rot("x", a) for a in (45, 135, 225, 315)])
    base = join([cyl(1.5, .5, 20, paint), cyl(1.1, 1.0, 18, paint).move(0, 0, .5), block((-.6, -.7, 1.4), (.6, .7, 2.5), .12, paint)])
    ys = np.linspace(-1, 1, n) * 1.25 if n > 1 else [0]
    top = join([bars([(0, -1.5, 0)], [(0, 1.5, 0)], .28, 8, paint)] + [join([block((-l * .3, y - .13, -.2), (l * .42, y + .13, .12), .04, paint), one.move(-l * .42, y, -.2 - d * .62)]) for y in ys])
    return base, top, 2.4


def _tubes(rows=1, cols=2, l=11.7, r=.95, h=1.9, paint="ship", lid="fit", box=True):
    """fixed launching containers side by side, muzzles towards +X (big missiles of the Kiev class; small ones as a box of cells)"""
    w = 2.12 * r
    c = [(((i - (cols - 1) / 2) * w), j * w) for i in range(cols) for j in range(rows)]
    top = [join([cyl(r, l, 18, paint, "x").move(-l * .5, y, z)] + [cyl(r * 1.07, .25, 18, paint, "x").move(l * k - .12, y, z) for k in (-.48, -.2, .12, .36)] + [lathe([(r * 1.1, l * .5 - .1), (r * 1.1, l * .5 + .15), (r * .8, l * .5 + .35), (0, l * .5 + .42)], 18, lid, "x")]) for y, z in c]
    base = [block((x - .25, -cols * w / 2 + .1, 0), (x + .25, cols * w / 2 - .1, h - r * .6), .08, paint) for x in (-l * .33, l * .02)] + [bars([(l * .3, s * cols * w * .34, 0) for s in (-1, 1)], [(l * .3, s * cols * w * .34, h - r * .4) for s in (-1, 1)], .2, 8, paint)]
    return join(base), join(top), h


def _cells(ny=4, nz=2, a=.42, l=2.6, h=1.7, paint="fit", lid="#c9c8c0"):
    """small missile box: ny x nz square cells on a turning foot (Sea Cat, Crotale, Barak, short range missiles)"""
    m = coat(lid, .5)
    top = [block((-l / 2, -ny * a / 2, -nz * a / 2), (l / 2, ny * a / 2, nz * a / 2), .06, paint)] + [block([(l / 2 - .02, (i - ny / 2) * a + .05, (j - nz / 2) * a + .05) for i in range(ny) for j in range(nz)], [(l / 2 + .05, (i - ny / 2 + 1) * a - .05, (j - nz / 2 + 1) * a - .05) for i in range(ny) for j in range(nz)], .02, m)]
    return join([cyl(.8, .3, 16, paint), block((-.4, -.5, .3), (.4, .5, h - nz * a / 2 + .1), .1, paint)]), join(top), h


def _rbu(paint="fit", steel="gunsteel", l=1.9, r=.13, n=12):
    """RBU-6000: a horseshoe of tubes"""
    a = np.radians(np.linspace(-150, 150, n) + 90)
    top = [cyl(r, l, 8, steel, "x").move(-l * .45, .62 * math.cos(t), .62 * math.sin(t)) for t in a] + [cyl(.44, l * .5, 14, paint, "x").move(-l * .3, 0, 0), bars([(0, -.95, 0)], [(0, .95, 0)], .12, 6, paint)]
    return join([cyl(.9, .3, 16, paint), block([(-.3, s * .92 - .1, .3) for s in (-1, 1)], [(.3, s * .92 + .1, 1.6) for s in (-1, 1)], .06, paint)]), join(top), 1.45


GUNS.update(phalanx=(_phalanx, {}), ak630=(_ak630, {}), goalkeeper=(_goalkeeper, {}), sam2=(_samarm, {}), seadart=(_samarm, dict(l=4.4, d=.42)), bazalt=(_tubes, {}), seacat=(_cells, dict(ny=2, nz=2, a=.55, l=1.5)), crotale=(_cells, dict(ny=4, nz=2, a=.6, l=2.9)), sadral=(_cells, dict(ny=3, nz=2, a=.38, l=2.0)), hq10=(_cells, dict(ny=6, nz=3, a=.36, l=2.4)), rbu=(_rbu, {}),
            fr100=(turret, dict(tubes=((0, 0),), L=4.6, r=.14, h=1.6, size=(4.4, 3.2, 2.5), front=.18, back=.1, round=1.0)), us3in2=(mount, dict(tubes=((-.35, 0), (.35, 0)), L=3.4, r=.13, r1=.075, h=1.6, foot=(1.3, .35), breech=(1.9, .5, .6), deckplate=1.8, muzzle=.0, seg=8)),
            it135=(mount, dict(L=5.6, r=.2, r1=.12, h=1.9, foot=(1.4, .4), breech=(2.2, .6, .7), deckplate=1.8, shield=(.8, 3.2, 2.2, .7, 1.4), seg=10)), it65=(mount, dict(L=3.6, r=.12, r1=.07, h=1.7, foot=(1.0, .35), breech=(1.4, .4, .5), deckplate=1.3, seg=8)), it20x6=(mount, dict(tubes=tuple((y, z) for y in (-.3, 0, .3) for z in (-.12, .12)), L=1.5, r=.05, r1=.03, h=1.4, foot=(.9, .3), breech=(.8, .2, .2), feed="box", seg=5, lite=True)),
            de37x2=(mount, dict(tubes=((-.15, 0), (.15, 0)), L=2.9, r=.075, r1=.04, h=1.4, foot=(.9, .3), breech=(1.0, .24, .3), seg=6)))


# ---- flight deck of the jet age
def runway(d, a, b, w, mat=None, line=.35, dash=(6, 5), bars_=6, edge=True):
    """landing area of an angled (or straight) deck from a (x, y) aft to b forward: border lines, broken centre line, threshold bars"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    m = mat or marking()
    out = [d.line(a, b, line * 1.2, dash, m)]
    if edge:
        out += [d.line(a + n * s * w / 2, b + n * s * w / 2, line, None, m) for s in (1, -1)]
    for i in range(bars_):
        k = (i - (bars_ - 1) / 2) * w / (bars_ + 1)
        out.append(d.line(a + n * k + u * 1.0, a + n * k + u * 7.0, w / (bars_ + 1) * .35, None, m))
    return join(out)


def spots(d, xs, y=0.0, r=4.2, mat=None, numbers=True):
    """helicopter landing spots: rings with a number"""
    m = mat or marking()
    out = []
    for i, q in enumerate(xs):
        x, yy = q if np.ndim(q) else (q, y)
        out += [d.ring(x, yy, r, .35, m), d.line((x - r - 1.6, yy), (x - r, yy), .3, None, m), d.line((x + r, yy), (x + r + 1.6, yy), .3, None, m)] + ([d.text(str(i + 1), x, yy, 2.6, 1.7, "fwd", .4, m)] if numbers else [])
    return join(out)


def catapult(d, a, b, mat=None, blast=False):
    """catapult track from a (x, y) to b with its slot and shuttle; blast: raised jet blast deflector behind it"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = mat or coat("#4b4f50", .45, .6)
    out = [d.line(a, b, 1.5, None, m, .015), d.line(a, b, .14, None, "dark", .03)]
    u = (b - a) / np.linalg.norm(b - a)
    q = a + u * 6
    z = float(d.z(q[0]))
    out.append(block((q[0] - .5, q[1] - .16, z), (q[0] + .5, q[1] + .16, z + .26), .04, "gunsteel"))
    if blast:
        c = a - u * 4
        p = grid(np.array([[(0, y, 0) for y in (-3, 0, 3)], [(-1.9, y, 2.4) for y in (-3, 0, 3)]]), mat="fit").solid(.14, 0)
        out.append(p.rot("z", math.degrees(math.atan2(u[1], u[0]))).move(c[0], c[1], float(d.z(c[0]))))
        out.append(bars([(c[0] - 1.6, c[1] + k, z) for k in (-2, 0, 2)], [(c[0] - 1.2, c[1] + k, z + 1.5) for k in (-2, 0, 2)], .08, 5))
    return join(out)


def catchers(d, x, ys, l=7.0, down=2.6):
    """bridle catchers: beams that stand out over the bow in front of the catapults"""
    out = []
    for y in ys:
        z = float(d.z(x)) - .35
        out += [block((x - 2, y - .45, z - .35), (x + .2, y + .45, z + .2), .05), bars([(x - .5, y + k, z) for k in (-.4, .4)], [(x + l, y + k * .8, z - down) for k in (-.4, .4)], .16, 6), bars([(x - .5, y, z - 1.7)], [(x + l * .72, y, z - down * .72)], .14, 6),
                bars([(x + l * t, y - .4, z - down * t) for t in np.linspace(.1, 1, 7)], [(x + l * t, y + .4, z - down * t) for t in np.linspace(.1, 1, 7)], .07, 4), grid(np.array([[(x + l * t, y - .38, z - down * t + .1), (x + l * t, y + .38, z - down * t + .1)] for t in (.02, 1)]), mat=mesh_net(cell=.25))]
    return join(out)


def aerials(d, xs, side=1, h=10.0, out=1.6, tilt=0.0, w=.8, whip=3.5):
    """lattice wireless masts along the edge of a flight deck; tilt: degrees that they lean outwards (90 = laid down for flying)"""
    r = []
    for x in np.atleast_1d(np.asarray(xs, float)):
        a = np.array([x, side * (float(d.y(x, side)) + out), float(d.z(x)) - 1.2])
        t = math.radians(tilt)
        e = a + np.array([0, side * math.sin(t), math.cos(t)]) * h
        u = (e - a) / h
        r += [lattice(a, e, w, w * .35, max(5, int(h / 1.3)), .04), bars([e], [e + u * whip], .035, 4, "fit", .015), block(a - (.7, .7, .5), a + (.7, .7, .1), .05, "ship"), bars([a - (0, 0, .4)], [a - (0, side * (out + .4), 1.6)], .12, 5, "ship")]
    return join(r)


def canisters(line, step=1.6, l=1.35, r=.32, c="#d6d4ca", rows=1):
    """life raft canisters in cradles along points (x, y, z)"""
    P, _ = walk(np.asarray(line, float), step)
    one = join([lathe([(r * .8, 0), (r, .08), (r, l - .08), (r * .8, l)], 12, coat(c, .5), "x", caps=True).move(-l / 2, 0, r + .12), lathe([(r * 1.03, -.05), (r * 1.03, .05)], 12, "fit", "x").move(0, 0, r + .12), block((-l * .3, -r * .8, 0), (l * .3, r * .8, .2), .02)])
    return join([stamp(one, P + (0, 0, k * (2 * r + .16))) for k in range(rows)])


def sight(x, y, z, side=1):
    """mirror or lens landing sight on its platform, looking aft"""
    return join([balcony(plan(x - 2, x + 1.6, side * y - 1.6, side * y + 1.6, .3, .3), z, .9, kind="rail"), block((x - .3, side * y - 1.3, z + .3), (x + .1, side * y + 1.3, z + 1.7), .06), block((x - .36, side * y - .35, z + .35), (x - .28, side * y + .35, z + 1.65), .02, "coat #d9a43a shiny=.4 emit=.3" if False else coat("#c98a2a", .3, emit=.35)), bars([(x - .2, side * y - 1.3, z + .95)], [(x - .2, side * y + 1.3, z + .95)], .5 * .12, 5, coat("#7fae8a", .4, emit=.2))])


def under(s, shafts, D=4.6, blades=4, rudders=((-95, 0),), rud=(6.5, 5.6), depth=-2.2, run=16.0):
    """screws with shafts, brackets and rudders below the stern. shafts: (x of the screw, y, z) to port, mirrored to starboard (y = 0: one in the middle)"""
    for x, y, z in shafts:
        for k in ((1, -1) if y else (1,)):
            s.add([screw(D, blades, left=k < 0).move(x, k * y, z), shaft((x + run, k * y * .97, z + .25), (x + 1.0, k * y, z), .3, .72, [(x + run * .32, k * (y - 1.9), depth - .3), (x + run * .32, k * (y + 1.7), depth + .5)])], "screws")
    s.add([rudder(*rud).move(x, y, depth) for x, y in rudders], "screws")
    return s


def bowgear(s, h, x, z, size=1.0, chainx=None, anchors=(1, -1), open_=True):
    """anchors in the bow at x, z; open_: windlasses, bollards and a rail on an open fore deck"""
    for k in anchors:
        s.add(anchor(2.7 * size, coat("#4b5154", .55, .4)).xf(at(*h.on(x, z, k))), "gear")
    if open_:
        e = h.ends(h.deck(x))[1]
        zz = lambda a: float(h.deck(a))
        s.add([windlass(.8 * size).move(x - 8, k * 2.2, zz(x - 8)) for k in (1, -1)] + [pair(bollard(.24 * size, .8 * size).move(q, float(h.y(q, zz(q) - .1)) * .8, zz(q))) for q in (x - 3, x - 14)] +
              [rail(h.edge(x - 20, e - .8, 3.5, 0, -.15, k)) for k in (1, -1)] + [chain([(x - 8, k * 2.2, zz(x) + .25), (x - 1, k * 2.0, zz(x) + .2)], .13) for k in (1, -1)], "gear")
    return s


# ---------------------------------------------------------------- the assembler
def sides(*q):
    """the same places on both sides: rows (x, y, z, direction, ...) -> also (x, -y, z, -direction, ...)"""
    return [r for a in q for r in (tuple(a), (a[0], -a[1], a[2], -a[3], *a[4:]))]


def merged(a, b):
    """deep copy of dict a with the entries of b on top (inner dicts are merged, everything else is replaced)"""
    o = {k: (merged(v, {}) if isinstance(v, dict) else v) for k, v in a.items()}
    for k, v in b.items():
        o[k] = merged(o[k], v) if isinstance(v, dict) and isinstance(o.get(k), dict) else v
    return o


BASIC = dict(z=12.0, thick=.6, draft=7.5, mid=None, lines={}, top=None, deck={}, look={}, lifts=(), wires=None, barrier=(), cats=(), runway=None, lines_on=(), texts=(), spots=(), under=(), holes=(), ports=(), strakes=(), walks=(), house=(), island=None, blocks=(), funnels=(), masts=(), radars=(), directors=(), guns=(), aerials=(),
             rafts=(), boats=(), cranes=(), shafts=((-88, 4.6, -4.4),), screw=4.6, rudders=((-97, 0),), gear=None, sight=None, flag=None, sign=None, tower_sign=None, men=14, posts=(), girders=(), rust=(), cuts=(), air=(), dress=True, walls=(), bays=(), floats=(), areas=(), number_marks=True)


def carrier(name, kind=None, skip=(), **change):
    """A whole carrier (without aircraft) from a class in CARRIERS and your changes; returns the Ship with .h (Hull), .d (Deck) and .c (all settings). Add what is special with s.add / s.guns / s.park, then s.figure().
    skip: names of settings to leave out. Settings (all metres, x forward from the middle, y to port, z over the water):
    loa beam draft; z height of the flight deck; lines: settings of shiplines() or a list of rows; top: [(x, z)] edge of the hull, z None = up to the flight deck; cuts [(x0, x1, z)] open ends below the flight deck, with pillars; deck: dict(x=(aft, fwd), stern, bow, slope, ski, port, star: full edges, pbump, sbump: parts that stand out (x0, x1, y));
    look: dict(ship=, boot=, below=, camo=, deck=, kind=, mark=, fit= ...); lifts (x, y, l, w); wires (x0, x1, number, half); barrier [x]; cats [(a, b)]; runway (a, b, width); lines_on [(a, b, width, dash)]; texts [(text, x, y, height, "fwd"/"aft")]; spots [(x, y)] helicopter circles; areas [(outline, colour)] fields of heat plates;
    under [(side, x0, x1, drop)] plated overhangs; walls [(plan, z0)] closed hangar walls up to the deck; bays [(side, x0, x1, y, z0, z1, letters)] open hangar sides, see bays(); floats [(side, x0, x1, z, step[, rows])] Carley floats on the hull or hangar side; holes [(x0, x1, z0, z1, side, depth)]; ports [(z, x0, x1, step, skip)]; strakes [(z, x0, x1, r)]; walks [(side, x0, x1[, dict for catwalk])]; house [(plan, z0, z1, dict)] more deckhouses;
    island dict(y, levels, z); funnels, masts [settings of funnel(), mast()]; radars [(kind, x, y, z, direction[, True = turns with the game])]; directors [(x, y, z, direction[, dict])]; guns [(kind, places[, dict: tub, sponson, el, live])];
    aerials [(xs, side, tilt)]; rafts [(side, x0, x1)]; boats [(x, y, z, length, kind)]; cranes [(x, y, z, jib, elevation, direction)]; shafts [(x, y, z)]; screw diameter; rudders [(x, y)]; gear dict(x, z, open_) anchors; air [(kind, places (x, y, heading), dict for aircraft())]; dress: lockers, rafts, ladders and lamps on the island; sign (text, x, z, height[, colour]) on both bows; tower_sign (text, x, z, height)"""
    c = merged(BASIC, merged(CARRIERS[kind] if kind else {}, change))
    for k in skip:
        c[k] = BASIC.get(k)
    look, zd = c["look"], c["z"]
    grey = look.get("ship", "#6f7a80")
    paint = dict(ship=seapaint(grey, **{k: v for k, v in look.items() if k in ("boot", "below", "camo", "size", "wl", "plates", "rust", "salt", "dirt", "seed", "top", "fade", "rough")}), fit=coat(look.get("fit", grey), .5))
    s = Ship(name, c["loa"], **{**paint, **look.get("mats", {})})
    s.c = c
    ln, dk = c["lines"], c["deck"]
    x0, x1 = dk.get("x", (-c["loa"] / 2 + .5, c["loa"] / 2 - .8))
    dz = Deck([(x0, 5), (x1, 5)], None, zd, c["thick"], dk.get("stern", (0, 0)), dk.get("bow", (0, 0)), dk.get("slope"), dk.get("ski")).z
    up = lambda x: float(dz(np.clip(x, x0, x1))) - c["thick"] + .02
    top = []
    for (a, za), (b, zb) in zip(*(lambda t: (t[:-1], t[1:]))(c["top"] or [(-c["loa"] / 2 - 1, None), (c["loa"] / 2 + 1, None)])):
        top += [(x, up(x)) for x in np.linspace(a, b, max(2, int((b - a) / 1.5)))] if za is None and zb is None else [(a, up(a) if za is None else za), (b, up(b) if zb is None else zb)]
    if isinstance(ln, dict):
        ln = shiplines(c["loa"], c["beam"], c["draft"], max(z for x, z in top), **ln)
    s.h = h = Hull(ln, top, c["mid"] or (-.12 * c["loa"], .06 * c["loa"]))
    base = dk.get("line") or deckline(h, max(z for x, z in top) - .05, x0, x1, dk.get("out", .3), least=dk.get("least", 0))
    port = dk.get("port") or widen(base, *dk.get("pbump", ()))
    star = dk.get("star") or widen(base, *dk.get("sbump", ()))
    s.d = d = Deck(port, star, zd, c["thick"], dk.get("stern", (0, 0)), dk.get("bow", (0, 0)), dk.get("slope"), dk.get("ski"))
    # hull
    L = c["loa"]
    skin = h.part(deck="fit", rust=c["rust"] or [(.44 * L, 6, 6, 1.0), (-.2 * L, 5, 5, .9), (.1 * L, 5, 5, .8), (.25 * L, 6, 5, 1.0)])
    if c["holes"]:
        skin, fr = openings(skin, h, c["holes"], look.get("inside", "fit"))
        s.add(fr, "hull")
    for a, b, z in c["cuts"]:                                   # open quarterdeck or fore deck under the flight deck
        q = block((a, -60, z), (b, 60, z + 60), 0, "ship")
        skin = skin.cut(q.mat("fit", (q.centers()[:, 2] < z + .01)))
        X = h.top[:, 0]
        h.top = np.array([(x, zz) for x, zz in h.top if not a <= x <= b] + [(a, z), (b, z)] + [(a - .01, float(h.deck(a))), (b + .01, float(h.deck(b)))])
        h.top = h.top[np.argsort(h.top[:, 0])]
        e = a if a > h.ends(z)[0] else h.ends(z)[0]
        f_ = b if b < h.ends(z)[1] else h.ends(z)[1]
        P = [(x, k * (float(h.y(x, z)) - .55)) for x in np.arange(e + 2.2, f_ - 2, 5.2) for k in (1, -1) if x0 < x < x1 and float(h.y(x, z)) > 2]
        if P:
            s.add(posts([(x, y, z) for x, y in P], [(x, y * 1.0, float(dz(x)) - c["thick"] + .05) for x, y in P], .26), "hangar")
        w = b if a < 0 else a                                   # bulkhead with doors
        n = (-1, 0, 0) if a < 0 else (1, 0, 0)
        hy = float(h.y(w, z + .5))
        s.add([door((w, y, z + .1), n) for y in (-hy * .5, hy * .5)] + [ports([(w, y, z + 2.2) for y in (-hy * .75, -hy * .25, hy * .25, hy * .75)], [n] * 4)] + [rail(h.edge(e + .3, f_ - .3, 3.5, 0, -.12, k)) for k in (1, -1)], "hangar")
    s.add(skin, "hull")
    s.add([h.scuttles(z, a, b, st, skip=sk, seed=int(z * 10)) for z, a, b, st, sk in c["ports"]] + [h.strake(z, a, b, r) for z, a, b, r in c["strakes"]] + [h.marks(q) for q in (.455 * c["loa"] - .5, -.43 * c["loa"])], "hull")
    # deck
    s.add(d.part(look.get("deckmat") or deckpaint(look.get("deck", "#54595b"), look.get("kind", "steel"), **look.get("deckset", {})), "ship", "ship"), "deck")
    m = marking(look.get("mark", "#d5d3c9"), look.get("worn", .35))
    q = [lift(d, *l) for l in c["lifts"]] + [d.line(a, b, w, da, m) for a, b, w, da in c["lines_on"]] + [d.text(t, x, y, ht, None, lo, None, m) for t, x, y, ht, lo in c["texts"]]
    q += [d.shape(o, m_ if " " not in m_ and m_[0] != "#" else deckpaint(m_, "tiles") if m_[0] == "#" else m_, .018) for o, m_ in c["areas"]]
    if c["runway"]:
        q.append(runway(d, *c["runway"][:3], m, **(c["runway"][3] if len(c["runway"]) > 3 else {})))
    if c["spots"]:
        q.append(globals()["spots"](d, c["spots"], mat=m))
    s.add(q, "signs")
    s.add([catapult(d, *k) for k in c["cats"]] + [barrier(d, x, c["wires"][3] if c["wires"] else 9, up=False) for x in c["barrier"]], "gear")
    if c["wires"]:
        a, b, n, hw = c["wires"][:4]
        w = arrestor(d, np.linspace(a, b, n), hw)
        if c["runway"]:                                         # wires lie square to the landing area
            p, r = np.asarray(c["runway"][0], float), np.asarray(c["runway"][1], float)
            g = math.degrees(math.atan2(*(r - p)[::-1]))
            mid = np.array([(a + b) / 2, 0])
            w = w.rot("z", g, (mid[0], 0, 0)).move(0, p[1] + (mid[0] - p[0]) * math.tan(math.radians(g)), 0)
        s.add(w, "gear")
    s.add([overhang(h, d, *u) for u in c["under"]], "hull")
    s.add([girders(d, *g) for g in c["girders"]] + [posts(*p) for p in c["posts"]], "hangar")
    for w in c["walks"]:
        o = dict(w=1.3, drop=1.7, wall=.0, high=1.05, knees=3.6)
        o.update(w[3] if len(w) > 3 else {})
        s.add(catwalk(d.edge(w[0], w[1], w[2]), **o), "catwalk")
    for o, z in c["walls"]:
        s.add(d.body(o, z), "hangar")
    for sd, a, b, y, z0, z1, kinds in c["bays"]:
        s.add(bays((a, sd * y), (b, sd * y), z0, z1, kinds, sd, roller=curtain(look.get("roller", shade_hex(grey, .85)))), "hangar")
    for sd, a, b, z, st, *n in c["floats"]:
        for j in range(n[0] if n else 1):
            for x in np.arange(a, b, st):
                g = h if float(h.deck(x)) > z else None
                y = float(h.y(x, z)) if g else max([abs(q[3]) for q in c["bays"] if q[0] == sd] + [float(np.max(np.abs(np.asarray(o)[:, 1]))) for o, _ in c["walls"]] + [0])
                s.add(raft(3.0, 1.5).rot("x", 82 * -sd).move(x, sd * (y + .22), z - j * 1.9), "gear")
    for o, a, b, *k in c["house"]:
        s.add(house(o, a, b, **(k[0] if k else {})), "hangar")
    # island, funnels, masts
    if c["island"]:
        p, s.tops = island(c["island"]["y"], c["island"].get("z", zd), c["island"]["levels"], reach=c["island"].get("reach", 1.3))
        s.add(p, "island")
    s.add([funnel(**f) if isinstance(f, dict) else funnel(*f) for f in c["funnels"]], "funnel")
    s.add([mast(**f) if isinstance(f, dict) else mast(*f) for f in c["masts"]], "mast")
    for kd, x, y, z, a, *bone in c["radars"]:
        p = antenna(kd).rot("z", a).move(x, y, z) if isinstance(kd, str) else kd.rot("z", a).move(x, y, z)
        s.add(p, "antenna" if bone and bone[0] else "mast", *(("antenna", (x, y, z)) if bone and bone[0] else ()))
    for x, y, z, a, *k in c["directors"]:
        k = dict(k[0]) if k else {}
        s.add(director(k.pop("mat", "ship"), k.pop("size", (2.6, 2.4, 2.0)), k.pop("arms", 3.6), ant=antenna(k["ant"]) if "ant" in k else None).rot("z", a).move(x, y, z), "island")
    # weapons
    for kd, places, *k in c["guns"]:
        k = dict(k[0]) if k else {}
        r = k.pop("sponson", None)
        if r:
            for g in places:
                hy = float(h.y(g[0], min(g[2] - 1.5, float(h.deck(g[0])) - .1)))
                if abs(g[1]) + r > hy:
                    s.add(sponson(circle(g[0], g[1], r, 18), g[2], k.get("wall", 1.0), min(k.pop("drop", 2.7), .7 + (abs(g[1]) + r - hy) * .62), min(hy, abs(g[1])), .7), "sponsons")
                else:
                    s.add(tub(circle(g[0], g[1], r, 18), g[2] - .1, g[2] + k.get("wall", 1.0), deck="fit"), "sponsons")
            k.pop("wall", None)
        s.guns(kd, places, **k)
    # small things
    for xs, side, tilt, *k in c["aerials"]:
        s.add(aerials(d, xs, side, tilt=tilt, **(k[0] if k else {})), "mast")
    s.add([canisters(d.edge(sd, a, b, 2, 1.0, -1.5)) for sd, a, b in c["rafts"]] + [crane(j, e, 4.0).rot("z", a).move(x, y, z) for x, y, z, j, e, a in c["cranes"]], "gear")
    for x, y, z, l, kd in c["boats"]:
        s.add([boat(l, l * .28, l * .13, kd).move(x, y, z), block([(x + k * l * .28 - .12, y - l * .1, z - .5) for k in (-1, 1)], [(x + k * l * .28 + .12, y + l * .1, z + .25) for k in (-1, 1)], .03)], "boats")
    under(s, c["shafts"], c["screw"], rudders=c["rudders"], depth=-.3 * c["draft"])
    if c["gear"]:
        bowgear(s, h, **c["gear"])
    if c["sight"]:
        s.add(sight(*c["sight"]), "gear")
    if c["flag"]:
        f = c["flag"]
        s.add(flag(f[0], f[4] if len(f) > 4 else 4.5, (f[4] if len(f) > 4 else 4.5) * .62).move(*f[1:4]), "flag")
    if c["sign"]:
        t, x, z, ht, *col = c["sign"]
        s.add([h.sign(letters(t, ht, None, None, marking(col[0] if col else "#d5d3c9", .2)), x, z, k) for k in (1, -1)], "signs")
    if c["tower_sign"] and c["island"]:
        t, x, z, ht, *col = c["tower_sign"]
        i = c["island"]
        L = letters(t, ht, None, None, marking(col[0] if col else "#d5d3c9", .15))
        w = max(l[2] for l in i["levels"][:2]) / 2
        for k in (1, -1):
            s.add(L.xf(np.array([[-k, 0, 0, x], [0, 0, k, i["y"] + k * (w + .05)], [0, 1, 0, z], [0, 0, 0, 1.]])), "signs")
    if c["island"] and c["dress"]:
        lv, yi = c["island"]["levels"], c["island"]["y"]
        P = [((l[0] * .3 + l[1] * .7) + q, yi + v * l[2] * .28, s.tops[i], a, 4) for i, l in enumerate(lv) if "o" in l[4] for q, v, a in ((1.0, .6, 30), (.6, -.7, -40), (-2.0, 0, 170))]
        P += [(l[1] - l[2] * .6, yi + k * (l[2] / 2 + .6), s.tops[i] - l[3], k * 60, 3) for i, l in enumerate(lv) if "w" in l[4].lower() and "b" in l[4] for k in (1, -1)]
        if P:
            s.add(crew(P, ("#2a3346", "#39435a", "#d8d4c8"), 4), "crew", soft=True)
            s.add([join([cyl(.16, 1.1, 10), ball(.2, "propbronze", 8).move(0, 0, 1.2)]).move(q[0] + .9, q[1] * .5 + yi * .5, q[2]) for q in P[:1]], "island")
        s.add(dressing(c["island"]["y"], c["island"].get("z", zd), c["island"]["levels"], s.tops, c["island"].get("reach", 1.3)), "island")
    for kd, places, *k in c["air"]:
        k = dict(k[0]) if k else {}
        s.park(kd, places, d, **k)
    if c["men"]:
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        n = c["men"] if np.isscalar(c["men"]) else 0
        P = [(x, y) for x, y in zip(rng.uniform(d.x0 + 15, d.x1 - 15, n), rng.uniform(-.6, .8, n) * 9)] if n else c["men"]
        s.add(crew([(x, y, float(d.z(x)) + .02) for x, y, *_ in P], seed=len(name)), "crew", soft=True)
    return s


def shade_hex(c, f):
    """hex colour made darker (f < 1) or lighter"""
    return "#%02x%02x%02x" % tuple(int(min(255, int(c[i:i + 2], 16) * f)) for i in (1, 3, 5))


def rows(x0, x1, dx, ys, turn=0.0, stagger=0.0):
    """places for parked aircraft: rows from x0 to x1 every dx metres at the distances ys from the middle line; turn: heading, a pair (port, starboard) angles them; stagger: shift of every second column"""
    t = turn if np.ndim(turn) else (turn, turn)
    return [(x + (stagger if j % 2 else 0), y, t[0] if y > 0 else t[1]) for x in np.arange(x0, x1 + .01, dx) for j, y in enumerate(ys)]


_S = INSIGNIA
AIR = dict(                                                     # paint of naval aircraft, for s.park(kind, places, s.d, **AIR["rn1950"])
    usn1942=dict(top="#4f6272", under="#a9b0b0", sign=_S["us1942"], tips="#c8a63a"), usn1944=dict(top="#2f4256", under="#c4c8c4", sign=_S["us1945"], tips="#c8a63a"), usn1945=dict(top="#1d2c44", sign=_S["us1945"], tips="#c8a63a", frame="#1d2c44"), usn1956=dict(top="#8c9599", under="#d4d6d2", sign=_S["us1945"]),
    rn1940=dict(top="#4d5548", under="#8fa3a0", sign=_S["britain"]), rn1945=dict(top="#4d5452", under="#93a59a", sign=_S["britain"]), rn1950=dict(top="#4c5759", under="#a3aea6", sign=_S["britain"], stripe=(.62, 1.2, "#d8d4c8")), rn1965=dict(top="#4a5357", under="#d6d8d4", sign=_S["britain"]), rn1982=dict(top="#4e5659", sign=roundel("#26365f", "#8e2a30", sizes=(1, .5))),
    ijn=dict(top="#3c4d3c", under="#9da39a", sign=_S["japan_white"], tips="#a8202a"), ijn1941=dict(top="#a7aa9c", sign=_S["japan"], tips="#a8202a"), france=dict(top="#3d4c5c", under="#8d989c", sign=_S["france"]), dutch=dict(top="#4c5759", under="#a3aea6", sign=_S["netherlands"]), india=dict(top="#5a666c", under="#d4d6d2", sign=_S["india"]),
    brazil=dict(top="#7d868a", under="#c8cccb", sign=_S["brazil"]), spain=dict(top="#6d777c", under="#c5c9c8", sign=_S["spain"]), germany=dict(top="#4d5852", under="#8ea3ae", sign=_S["germany"], tips="#c8a63a"), italy=dict(top="#5c6248", under="#a5aaa3", sign=_S["italy"], stripe=(.66, .8, "#d8d4c8")), soviet=dict(top="#3f5d6d", under="#4d7a6a", sign=_S["russia"]), china=dict(top="#7f888c", under="#a3aaac", sign=_S["china"]),
    turkey=dict(top="#5a666c", under="#c5c9c8", sign=_S["turkey"]))


RN = dict(boot="#1b1c1e", below="#5e2a24", wl=(-1.0, .5), plates=(7.0, 2.2), rust=.35, salt=.35)
CARRIERS = {}
CARRIERS["colossus"] = dict(
    loa=211.8, beam=24.4, draft=7.1, z=12.8, lines=dict(bow=10.5, stern=6.0, wide=12.1, fore=2.9, aft=4.5, roundbow=.6, transom=.92, flare=.6, ends=(-104.6, 101.5)),
    cuts=[(-120, -94.5, 6.4)], deck=dict(x=(-105.4, 105.2), out=.25, stern=(9, 1.5), bow=(9, 1.1), least=7.2),
    look=dict(ship="#8b9499", deck="#565b5c", deckset=dict(tyres=.55, zone=(-95, -10, 8)), **RN),
    lifts=[(48, 0, 13.7, 10.4), (-36, 0, 13.7, 10.4)], wires=(-84, -26, 9, 10.2), barrier=(-18, -11), cats=[((44, 5.6), (99, 5.2))],
    lines_on=[((-101, 0), (100, 0), .45, (7, 5)), ((-94, 10.6), (74, 10.6), .3, None), ((-94, -10.6), (-12, -10.6), .3, None)],
    holes=[(-70, -58, 6.6, 9.8, 0, 3.6), (-52, -46, 7.0, 9.6, 0, 2.5), (-24, -12, 6.6, 9.8, 0, 3.6), (28, 40, 6.6, 9.8, 0, 3.6), (58, 63, 7.2, 9.6, 0, 2.2), (80, 84, 7.6, 9.4, 0, 2.0)],
    boats=[(x, k * 10.4, 7.2, 9.0, "launch" if x < -60 else "open") for x in (-64, -18, 34) for k in (1, -1)],
    ports=[(4.4, -92, 88, 2.8, .25), (7.4, 66, 94, 2.6, .3), (7.6, -44, -28, 2.6, .2), (7.6, -8, 24, 2.6, .25)], strakes=[(5.6, -100, 92, .09), (3.0, -98, 94, .06)],
    walks=[(1, -90, 76), (-1, -90, -12), (-1, 34, 76)], under=[(-1, -10, 32, 3.2)], rafts=[(1, -30, 10)],
    island=dict(y=-12.4, levels=[(-7, 28, 5.4, 2.6, "pd"), (-5, 27, 5.2, 2.5, "pdr"), (9, 26, 5.0, 2.5, "pb"), (11, 25, 4.8, 2.4, "wb"), (14.5, 24, 4.2, 1.2, "o")]),
    funnels=[dict(x=1.5, y=-12.4, l=9.5, w=4.2, z0=17.8, z1=27.8, rake=2.4, k=2.6, taper=.92, uptakes=3, walkway=.62)],
    masts=[dict(x=12.0, y=-12.4, z0=22.4, z1=42.0, kind="tripod", w=3.0, r=.3, yards=((33, 9.5), (38, 6)), plats=((29.5, 1.7), (35.5, 1.3)), halyards=24.4, gaff=True), dict(x=-5.5, y=-12.4, z0=17.8, z1=29, kind="pole", r=.18, top=2.5)],
    radars=[("t281", 12.0, -12.4, 44.6, 0, True), ("t277", 14.2, -12.4, 30.7, 20), ("t293", 13.6, -12.4, 36.6, -30)], directors=[(22.5, -12.4, 26.0, 0, dict(size=(1.8, 1.8, 1.4), arms=2.4))],
    guns=[("pompom4", sides((80, 12.6, 10.9, 35), (-78, 14.0, 10.9, 130)), dict(sponson=2.5)), ("bofors", sides((66, 13.9, 11.0, 70), (22, 14.0, 11.0, 90), (-6, 14.0, 11.0, 90), (-46, 14.0, 11.0, 100), (-88, 13.4, 11.0, 140)), dict(sponson=1.8))],
    aerials=[((-60, -44), 1, 0), ((-62, -46), -1, 0)], cranes=[(-13, -13.4, 12.8, 11, 55, 175)], shafts=[(-88, 5.2, -4.3)], rudders=[(-96.5, 0)], gear=dict(x=92, z=8.0, open_=False), flag=("white_ensign", -9.5, -12.4, 31))


def derive(name, base, **change):
    CARRIERS[name] = merged(CARRIERS[base], change)


derive("light_angled", "colossus",                              # the same hull rebuilt in the fifties: Melbourne, Vikrant, Minas Gerais, Karel Doorman, 25 de Mayo
       deck=dict(pbump=[(-20, 28, 18.8, 58, 12)]), runway=((-100, -2.6), (40, 13.2), 21.0), lines_on=[((8, 2.2), (101, 2.0), .3, (5, 5)), ((-100, -10.4), (-12, -10.4), .3, None), ((34, -10.6), (84, -10.2), .3, None)], wires=(-80, -44, 6, 9.6), barrier=(-24,), cats=[((24, 4.4), (99, 3.4))],
       under=[(1, -80, 38, 3.6), (-1, -10, 32, 3.2)], walks=[(1, -88, -30), (1, 42, 78), (-1, -90, -12), (-1, 34, 78)], rafts=[(1, -26, 24), (-1, 36, 70)], sight=(-34, 19.2, 12.2, 1), spots=[(72, -3.5), (-66, -8)],
       guns=[("bofors2", sides((78, 12.8, 10.9, 50), (-82, 14.0, 10.9, 130)), dict(sponson=2.0)), ("bofors", sides((62, 13.9, 11.0, 80), (-58, 14.4, 11.0, 100)), dict(sponson=1.7))],
       island=dict(y=-12.6, levels=[(-9, 27, 5.6, 2.6, "pd"), (-8, 26, 5.4, 2.5, "pdr"), (4, 26, 5.2, 2.5, "pb"), (8, 25.5, 5.0, 2.5, "p"), (10, 25, 5.0, 2.5, "Wb"), (13, 21, 4.2, 2.2, "p")]),
       funnels=[dict(x=-1.5, y=-12.6, l=10.5, w=4.2, z0=17.8, z1=30.0, rake=2.6, k=2.6, taper=.86, uptakes=3, walkway=.6)], masts=[dict(x=11.5, y=-12.6, z0=25.3, z1=43.5, kind="lattice", w=3.6, w1=1.7, yards=((36, 9), (41, 6.5)), plats=((32, 2.3), (38.5, 1.9), (43.5, 1.6)), halyards=25.6, gaff=True), dict(x=-7.0, y=-12.6, z0=17.8, z1=34, kind="lattice", w=1.8, w1=.9, top=3)],
       radars=[("lw02", 11.5, -12.6, 45.4, 0, True), ("t293", 13.4, -12.6, 39.8, 30), ("t277", 13.2, -12.6, 33.6, -20), ("da02", -7.0, -12.6, 35.2, 160)], directors=[(23.4, -12.6, 27.9, 0, dict(size=(1.8, 1.8, 1.4), arms=0, ant="sm"))], aerials=[((-62, -46), 1, 0), ((-64, -48), -1, 0), ((60,), -1, 0)])

CARRIERS["centaur"] = dict(                                     # Centaur 1965, Hermes 1959-84, Viraat
    loa=225.0, beam=27.4, draft=8.4, z=15.0, lines=dict(bow=13, stern=6, wide=13.8, fore=2.8, aft=4.6, roundbow=.6, transom=.92, flare=.65, ends=(-111, 107)), cuts=[(-120, -101, 8.0)],
    deck=dict(x=(-112, 111.6), out=.25, stern=(6, .8), bow=(8, .9), least=9.0, pbump=[(-28, 40, 23.5, 52, 16)], sbump=[(-26, 30, 19.6, 10, 10)]), look=dict(ship="#8e979b", deck="#54595b", deckset=dict(tyres=.6, zone=(-100, 10, 9)), **RN),
    lifts=[(54, -1, 16.5, 13.4), (-62, 0, 16.5, 13.4)], wires=(-84, -50, 5, 11), barrier=(-28,), cats=[((40, 8.6), (106, 6.2)), ((40, -5.4), (106, -5.0))], runway=((-108, -3.0), (52, 15.0), 25.0), lines_on=[((-106, -12.4), (-28, -12.4), .3, None), ((40, -12.6), (92, -11.6), .3, None)],
    under=[(1, -84, 56, 5.0), (-1, -36, 40, 4.4)], holes=[(-88, -76, 8.0, 11.6, 0, 4), (-66, -60, 8.4, 11.2, 0, 2.6), (-44, -32, 8.0, 11.6, 0, 4), (34, 46, 8.0, 11.6, 0, 4), (60, 63, 9, 11.4, 0, 2), (66, 69, 9, 11.4, 0, 2), (72, 75, 9, 11.4, 0, 2)], boats=[(x, k * 11.6, 8.6, 9.5, "launch" if x < -60 else "open") for x in (-82, -38, 40) for k in (1, -1)],
    ports=[(5.4, -98, 92, 2.9, .25), (9.0, 78, 98, 2.6, .3), (8.8, -28, 28, 2.8, .25)], strakes=[(6.8, -108, 98, .09), (3.6, -104, 100, .06)], walks=[(1, -98, -30), (1, 58, 88), (-1, -98, -40), (-1, 44, 86)], rafts=[(1, -26, 38), (-1, -90, -60)], sight=(-22, 24.6, 14.2, 1),
    island=dict(y=-15.4, levels=[(-24, 27, 7.0, 2.8, "pd"), (-22, 26, 6.8, 2.7, "pdr"), (-6, 25.5, 6.6, 2.6, "pb"), (2, 25, 6.4, 2.6, "p"), (6, 24.5, 6.4, 2.7, "Wb"), (9, 21, 5.6, 2.4, "pr")]), funnels=[dict(x=-9, y=-15.4, l=12.5, w=5.4, z0=20.4, z1=35, rake=2.8, k=2.8, taper=.86, uptakes=3, walkway=.62)],
    masts=[dict(x=1.6, y=-15.4, z0=25.8, z1=52, kind="lattice", w=4.2, w1=1.6, yards=((42, 10), (47, 7)), plats=((37, 2.8), (43.5, 2.2), (49, 1.7)), halyards=27, gaff=True, top=4), dict(x=15.5, y=-15.4, z0=30.8, z1=40.5, kind="lattice", w=3.4, w1=2.0, top=0, plats=((40.4, 2.0),))],
    radars=[("t965", 15.5, -15.4, 43.0, 0, True), ("t293", 3.4, -15.4, 44.6, 20), ("t982", 3.6, -15.4, 38.6, -30), ("t983", 22.0, -15.4, 33.6, 10)], directors=[(12, -15.4, 30.8, 0, dict(size=(1.8, 1.8, 1.4), arms=0, ant="sm"))],
    guns=[("bofors2", sides((88, 14.6, 13.0, 50), (-94, 15.4, 13.0, 140)), dict(sponson=2.1)), ("bofors2", [(-46, 22.6, 12.8, 90), (-32, -21.6, 12.8, -90)], dict(sponson=2.1))], aerials=[((-74, -58), 1, 0), ((-80, -66), -1, 0)], cranes=[(-29.5, -17.4, 15.0, 13, 50, 178)], shafts=[(-93, 6.0, -5.2)], screw=5.0, rudders=[(-101.5, 0)], gear=dict(x=97, z=9.6, open_=False), flag=("white_ensign", -.5, -15.4, 44, 5))
derive("hermes", "centaur", loa=226.9, lifts=[(44, 21.5, 16.5, 11), (-66, 0, 16.5, 13.4)], cats=[((38, 8.6), (106, 6.4)), ((38, -5.4), (106, -5.0))], deck=dict(pbump=[(-24, 54, 25.5, 56, 5)]), masts=[dict(x=1.6, y=-15.4, z0=25.8, z1=52, kind="lattice", w=4.2, w1=1.6, yards=((42, 10), (47, 7)), plats=((37, 2.8), (43.5, 2.2), (49, 1.7)), halyards=27, gaff=True, top=4), dict(x=17, y=-15.4, z0=30.8, z1=35.8, kind="tower", w=4.4, w1=3.4, top=0)],
       radars=[("t984", 17, -15.4, 39.4, 0, True), ("tacan", 1.6, -15.4, 56.6, 0), ("t293", 3.4, -15.4, 44.6, 20), ("t982", 3.6, -15.4, 38.6, -30)], guns=[("seacat", [(-97, 14.0, 13.6, 140), (-97, -14.0, 13.6, -140)], dict(sponson=1.8))])
derive("viraat", "hermes", cats=(), deck=dict(ski=(68, 12), bow=(0, 0), least=12.0, out=.6), runway=((-108, -3), (108, -1.0), 9.0, dict(bars_=0)), wires=None, barrier=(), spots=[(x, 11.5) for x in (-84, -62, -40, -18, 4)] + [(-96, -5)], radars=[("t1022", 17, -15.4, 38.4, 0, True), ("tacan", 1.6, -15.4, 56.6, 0), ("t992", 3.4, -15.4, 45.2, 20)], look=dict(ship="#9aa2a4", deck="#8a8a83", mark="#e0ddd2"))
CARRIERS["unicorn"] = dict(
    loa=195.1, beam=27.4, draft=7.3, z=17.0, lines=dict(bow=9, stern=12, wide=13.4, fore=3.0, aft=4.0, roundbow=.6, transom=.8, flare=.65, ends=(-95.5, 93.6)), cuts=[(-120, -74, 7.6)], deck=dict(x=(-97, 96.6), out=.3, stern=(6, .9), bow=(7, 1.0), least=8.0), look=dict(ship="#8d979a", deck="#54595b", camo=[("#4b565c", [(-60, -2), (-60, 9), (-34, 20), (4, 20), (-8, 8), (-10, -2)]), ("#4b565c", [(20, -2), (28, 12), (46, 20), (72, 20), (52, 6), (50, -2)])], **RN),
    lifts=[(44, 0, 13.7, 10), (-30, 0, 13.7, 14)], wires=(-78, -24, 8, 10.5), barrier=(-14, -6), cats=[((38, 5.4), (92, 5.0))], lines_on=[((-92, 0), (92, 0), .45, (7, 5)), ((-90, 11.6), (66, 11.6), .3, None)], holes=hole_row(-68, -40, 11, 14, 6, 2.2, 0, 3) + hole_row(28, 70, 11.4, 14, 3.4, 5, 0, 2.4) + [(-28, -16, 7.4, 10.6, 0, 3.6), (30, 42, 7.4, 10.2, 0, 3.6)],
    boats=[(x, k * 11.4, 8.0, 9, "open") for x in (-22, 36) for k in (1, -1)], ports=[(5.0, -86, 78, 2.7, .2), (9.4, -10, 26, 2.6, .2), (9.2, 48, 76, 2.6, .3), (12.6, -12, 24, 2.8, .3)], strakes=[(6.4, -92, 86, .09), (10.8, -72, 84, .08), (3.2, -88, 84, .06)], floats=[(k, -12, 22, 14.6, 3.6, 2) for k in (1, -1)], walks=[(1, -84, 70), (-1, -84, -16), (-1, 32, 70)], under=[(-1, -12, 30, 3.4)],
    island=dict(y=-13.6, levels=[(-9, 27, 5.6, 2.7, "pd"), (-7, 26, 5.4, 2.6, "pdr"), (8, 25.5, 5.2, 2.6, "pb"), (10, 24.5, 5.0, 2.5, "pb"), (12, 24, 4.8, 2.5, "wb"), (15, 23, 4.2, 1.2, "o")]), funnels=[dict(x=.5, y=-13.6, l=9, w=4.4, z0=22.2, z1=33, rake=.6, k=3, taper=.95, uptakes=3, walkway=.6)],
    masts=[dict(x=11.5, y=-13.6, z0=29.8, z1=48, kind="tripod", w=3.2, r=.32, yards=((41, 9), (45, 6)), plats=((36, 1.8), (43, 1.4)), halyards=30, gaff=True), dict(x=-7, y=-13.6, z0=22.2, z1=38, kind="tripod", w=2, r=.2)], radars=[("t281", 11.5, -13.6, 50.6, 0, True), ("t281", -7, -13.6, 40.5, 0), ("t277", 13.4, -13.6, 37.2, 15)], directors=[(21.5, -13.6, 30.9, 0), (-4.5, -13.6, 22.2, 180, dict(size=(2, 2, 1.6), arms=2.6))],
    guns=[("uk4in2", sides((62, 15.6, 14.0, 60), (-54, 16.2, 14.0, 120)), dict(sponson=2.9)), ("pompom4", sides((78, 13.6, 14.2, 50), (-70, 15.4, 14.2, 130)), dict(sponson=2.4)), ("oerlikon2", sides((8, 15.2, 15.2, 90), (-34, 15.2, 15.2, 90), (36, 15.0, 15.2, 90)), dict(sponson=1.5))], aerials=[((-62, -46, 50), 1, 0), ((-62, -46, 50), -1, 0)], cranes=[(-14, -15, 17, 13, 40, 178), (-68, 11, 17, 9, 40, 170)],
    shafts=[(-80, 5.6, -4.4)], rudders=[(-86, 0)], gear=dict(x=82, z=11.6, open_=False), flag=("white_ensign", -7.6, -13.6, 37, 4.5))
CARRIERS["arkroyal"] = dict(                                    # HMS Ark Royal 1938: tall, long round-down aft, guns level with the flight deck
    loa=243.8, beam=28.9, draft=8.4, z=20.0, lines=dict(bow=10, stern=16, wide=14.3, fore=2.8, aft=3.8, roundbow=.6, transom=.7, flare=.7, ends=(-114, 116)), cuts=[(-130, -96, 8.4)], deck=dict(x=(-121.6, 121.4), out=.25, stern=(26, 3.6), bow=(16, 1.7), least=7.5), look=dict(ship="#7f898d", deck="#5b6062", boot="#1b1c1e", below="#5e2a24", wl=(-1, .5)),
    lifts=[(56, 0, 13.7, 7.6), (6, 4.6, 13.7, 7.6), (-52, -4.6, 13.7, 6.7)], wires=(-92, -26, 8, 11), barrier=(-16,), cats=[((56, 6.6), (112, 6.0)), ((56, -6.6), (112, -6.0))], lines_on=[((-116, 0), (114, 0), .5, (8, 5)), ((-94, 12.4), (84, 12.4), .3, None), ((-94, -12.4), (-6, -12.4), .3, None)],
    holes=hole_row(-88, -8, 14.4, 17.2, 4.6, 3.6, 0, 2.8) + hole_row(34, 88, 14.4, 17.2, 4.6, 5.0, 0, 2.8) + [(-46, -30, 9.4, 13.0, 0, 4), (12, 26, 9.4, 13.0, 0, 4), (92, 96, 12, 14, 0, 2)], boats=[(x, k * 12.0, 10.0, 10.5, "open") for x in (-38, 19) for k in (1, -1)], ports=[(5.0, -104, 102, 2.8, .2), (7.6, -96, 104, 2.8, .25), (12.4, -92, -50, 2.7, .25), (12.4, 32, 88, 2.7, .3), (13.2, -4, 8, 2.7, .1)],
    strakes=[(6.4, -106, 106, .1), (13.8, -96, 106, .09), (3, -104, 104, .06)], walks=[(1, -56, 58, dict(drop=2.2)), (-1, -56, 0, dict(drop=2.2)), (-1, 32, 58, dict(drop=2.2))], under=[(-1, 0, 36, 3.4)],
    island=dict(y=-14.6, levels=[(3, 33, 5.0, 2.7, "pd"), (5, 32, 4.8, 2.6, "pdr"), (14, 31.5, 4.8, 2.6, "pb"), (17, 31, 4.6, 2.6, "pb"), (18, 30, 4.4, 2.5, "wb"), (20, 29, 4.0, 1.2, "o")]), funnels=[dict(x=10, y=-14.6, l=9.5, w=4.2, z0=25.3, z1=39.5, rake=.2, k=3, taper=.95, uptakes=3, walkway=.7)],
    masts=[dict(x=17.6, y=-14.6, z0=33, z1=52, kind="tripod", w=2.6, r=.32, yards=((44, 9), (49, 5)), plats=((38.5, 1.9), (46, 1.4)), halyards=33, gaff=True, top=5)], radars=[(join([cyl(1.3, 1.5, 16, "fit").move(0, 0, -.8), cyl(1.4, .1, 16, "fit").move(0, 0, .7)]), 17.6, -14.6, 53.2, 0, True)], directors=[(27, -14.6, 34.2, 0), (6.5, -14.6, 25.3, 180)],
    guns=[("uk45in2", sides((78, 15.6, 17.6, 60), (66, 16.4, 17.6, 70), (-66, 16.4, 17.6, 110), (-79, 16.0, 17.6, 120)), dict(sponson=3.1, wall=.35)), ("pompom8", [(38, -15.0, 17.8, -60), (-3, -15.4, 17.8, -110), (30, 16.0, 17.8, 80), (-24, 16.0, 17.8, 95)], dict(sponson=2.6)), ("oerlikon2", sides((52, 15.4, 18.0, 80), (-48, 15.4, 18.0, 100)), dict(sponson=1.5))], aerials=[((-44, -8, 46), 1, 0), ((-44, -14, 46), -1, 0)], cranes=[(-1, -15.4, 20, 12, 45, 178)],
    shafts=[(-90, 6.6, -5.4), (-98, 0, -5.6)], screw=4.9, rudders=[(-105, 0)], gear=dict(x=102, z=13.4, open_=False), flag=("white_ensign", 14, -14.6, 43, 5))
CARRIERS["eagle"] = dict(                                       # Eagle, Ark Royal R09
    loa=247.4, beam=34.4, draft=10.8, z=17.4, lines=dict(bow=13, stern=6, wide=17.2, fore=2.8, aft=4.8, roundbow=.6, transom=.92, flare=.6, ends=(-122, 118)), cuts=[(-130, -112, 9.4)], deck=dict(x=(-123, 122.6), out=.3, stern=(5, .6), bow=(7, .8), least=10.5, pbump=[(-34, 46, 28.5, 50, 16)], sbump=[(-34, 34, 24.5, 12, 12)]),
    look=dict(ship="#99a1a4", deck="#4c5153", deckset=dict(tyres=.6, zone=(-110, 10, 10)), **RN), lifts=[(58, -2, 16.5, 13.4), (-66, 2, 16.5, 13.4)], wires=(-88, -56, 4, 12), barrier=(-30,), cats=[((66, 7.4), (117, 7.0)), ((-2, 20), (58, 23.4))], runway=((-119, -4), (60, 20.5), 28), lines_on=[((-116, -15.5), (-36, -15.5), .35, None), ((44, -15.6), (100, -13.4), .35, None)],
    under=[(1, -80, 62, 6), (-1, -46, 46, 5.4)], holes=[(-98, -84, 9.4, 13.4, 0, 4.4), (-54, -40, 9.4, 13.4, 0, 4.4), (36, 50, 9.4, 13.4, 0, 4.4), (56, 60, 10.6, 13.2, 0, 2), (64, 68, 10.6, 13.2, 0, 2), (72, 76, 10.6, 13.2, 0, 2)], boats=[(x, k * 14.6, 10.0, 10.5, "launch" if x < -60 else "open") for x in (-91, -47, 43) for k in (1, -1)], ports=[(6.4, -108, 100, 2.9, .2), (10.4, 82, 106, 2.7, .3), (10.2, -30, 30, 2.9, .2)],
    strakes=[(7.8, -118, 108, .1), (4, -112, 108, .07)], walks=[(1, -108, -40), (1, 66, 96), (-1, -108, -50), (-1, 52, 96)], rafts=[(1, -30, 44), (-1, -100, -60)], sight=(-26, 29.6, 16.6, 1),
    island=dict(y=-20.0, levels=[(-32, 32, 7.8, 3.0, "pd"), (-30, 31, 7.6, 2.9, "pdr"), (-8, 30.5, 7.4, 2.8, "pb"), (2, 30, 7.2, 2.8, "p"), (8, 29.5, 7.2, 2.8, "Wb"), (12, 26, 6.4, 2.6, "pr")]), funnels=[dict(x=-12, y=-20, l=13.5, w=5.8, z0=23.3, z1=37.5, rake=1.2, k=3, taper=.94, uptakes=4, walkway=.7)],
    masts=[dict(x=1, y=-20, z0=28.9, z1=56, kind="lattice", w=4.6, w1=1.8, yards=((46, 11), (51, 8)), plats=((40, 3.2), (47.5, 2.4), (53, 1.8)), halyards=30, gaff=True, top=5), dict(x=-26, y=-20, z0=23.3, z1=46, kind="lattice", w=4, w1=2, top=0, plats=((46, 2.4),)), dict(x=20.5, y=-20, z0=34.3, z1=39, kind="tower", w=4.8, w1=3.8, top=0)],
    radars=[("t984", 20.5, -20, 42.8, 0, True), ("t965d", -26, -20, 50.2, 90), ("t293", 3, -20, 48.8, 20), ("t982", 3.2, -20, 41.6, -30)], guns=[("seacat", sides((96, 16.6, 15.4, 50), (-104, 17.4, 15.4, 130)), dict(sponson=2.0)), ("uk45in2", [(-92, 18.4, 14.6, 120), (-80, 18.8, 14.6, 110), (-92, -18.4, 14.6, -120), (-80, -18.8, 14.6, -110)], dict(sponson=3.0, wall=.3))],
    aerials=[((-70,), 1, 0), ((-76, -62), -1, 0)], cranes=[(-37, -22, 17.4, 15, 48, 178)], shafts=[(-98, 5.4, -6.8), (-88, 11, -6.6)], screw=5.2, rudders=[(-110, 5.4), (-110, -5.4)], gear=dict(x=106, z=11.8, open_=False), flag=("white_ensign", -1.4, -20, 48, 5.5))
CARRIERS["invincible"] = dict(
    loa=210.0, beam=27.5, draft=8.0, z=16.0, lines=dict(bow=15, stern=4, wide=15.4, fore=2.3, aft=5.0, roundbow=.35, transom=.95, flare=.45, ends=(-104, 104.6)), top=[(-106, None), (76, None), (79, 15.4), (106, 16.4)], cuts=[(-120, -98, 9.2)],
    deck=dict(x=(-104, 90), out=.3, stern=(0, 0), port=[(-104, 15.6), (-60, 16.4), (60, 16.4), (82, 13.2), (90, 11.2)], star=[(-104, 15.6), (-60, 17.6), (40, 17.6), (74, 9.0), (84, 1.0), (90, -1.6)], ski=(62, 12)), look=dict(ship="#a3abae", deck="#7d7c74", mark="#e2dfd4", below="#4a2622", boot="#1b1c1e", wl=(-1, .5), rust=.25),
    lifts=[(26, 1.4, 16.7, 9.7), (-56, -1.4, 16.7, 9.7)], lines_on=[((-100, 5.6), (89, 5.6), .5, None), ((-100, 12.4), (84, 10.6), .3, None), ((-100, -1.2), (70, -1.2), .3, None)], spots=[(x, 9.0) for x in (-86, -64, -42, -20, 2)], under=[(1, -100, 80, 3.0), (-1, -96, 62, 4.0)], holes=[(-84, -72, 9, 12.4, 0, 3.4), (-30, -22, 9, 12, 0, 3), (4, 12, 9, 12, 0, 3), (40, 44, 10, 12.4, 0, 2), (50, 53, 10.4, 12.4, 0, 2)],
    boats=[(-78, k * 12.4, 9.6, 9, "launch") for k in (1, -1)], ports=[(6.6, -94, 60, 3.4, .5)], strakes=[(7.6, -100, 90, .08)], walks=[(1, -92, 50), (-1, -92, -58)], rafts=[(1, -60, 20), (-1, -90, -60), (-1, 34, 58)],
    island=dict(y=-12.4, levels=[(-46, 38, 7.4, 3.0, "pd"), (-44, 36, 7.2, 2.9, "pdr"), (14, 35, 7.0, 2.8, "p"), (17, 34.5, 7.6, 2.8, "Wb"), (18, 30, 6.4, 2.6, "pr")]), funnels=[dict(x=x, y=-12.4, l=8.4, w=5.2, z0=21.9, z1=35, rake=.6, k=4, taper=.9, uptakes=2, pipes=0, walkway=None, cap="#1a1b1c") for x in (4, -22)],
    masts=[dict(x=23, y=-12.4, z0=30.1, z1=46, kind="tower", w=3.8, w1=1.6, yards=((40, 9), (43.5, 6)), top=5), dict(x=-10.5, y=-12.4, z0=21.9, z1=45, kind="tower", w=4.0, w1=1.8, yards=((39, 8), (43, 5)), top=5), dict(x=-37, y=-12.4, z0=21.9, z1=30, kind="tower", w=4, w1=3, top=0)],
    radars=[(radome(1.9), 31.0, -12.4, 33.0, 0), (radome(1.9), -31.5, -12.4, 21.9, 0), (radome(1.2), 27.5, -9.6, 33.0, 0), (radome(1.2), 27.5, -15.2, 33.0, 0), ("t1022", -37, -12.4, 32.4, 0, True), ("t992", 23, -12.4, 47.2, 20), ("tacan", -10.5, -12.4, 50, 0)], guns=[("phalanx", [(98, 0, 16.2, 0), (-98, 14.4, 16.1, 150), (-49, -14.4, 16.1, -120)], {})], aerials=[((86,), 1, 0)],
    cranes=[(-52, -14, 16, 12, 30, 178)], shafts=[(-86, 5.8, -4.6)], screw=5.0, rudders=[(-95, 5.0), (-95, -5.0)], gear=dict(x=92, z=9.6), sign=("R07", 84, 8.0, 3.2, "#1d2226"), flag=("white_ensign", -10.5, -12.4, 41, 4.5))
_oe = lambda x0, x1, dx, y, z: [(x, k * y, z, k * 90, 25) for x in np.arange(x0, x1, dx) for k in (1, -1)]
CARRIERS["clemenceau"] = dict(
    loa=265.0, beam=31.7, draft=8.6, z=17.0, lines=dict(bow=15, stern=6, wide=15.8, fore=2.5, aft=4.6, roundbow=.5, transom=.92, flare=.6, ends=(-130, 126)), cuts=[(-140, -119, 9.6)], deck=dict(x=(-131, 130.8), out=.3, stern=(5, .5), bow=(8, .9), least=10, pbump=[(-42, 30, 26.0, 62, 24)], sbump=[(-46, 32, 23.4, 12, 14)]),
    look=dict(ship="#7f898e", deck="#474d50", below="#5a2a24", boot="#1b1c1e", wl=(-1, .4), deckset=dict(tyres=.6, zone=(-115, 10, 10))), lifts=[(46, -7.5, 17, 13), (-34, -17.4, 16, 11)], wires=(-98, -62, 4, 12), barrier=(-40,), cats=[((72, 5.5), (123, 6.6)), ((-12, 14.4), (36, 21.2))], runway=((-127, -5), (38, 18.4), 29.0), lines_on=[((-124, -15.4), (-48, -15.4), .35, None), ((46, -14.8), (104, -12), .35, None)],
    under=[(1, -100, 54, 5.6), (-1, -58, 46, 5)], holes=[(-104, -90, 9.6, 13.4, 0, 4), (-76, -62, 9.6, 13.4, 0, 4), (50, 62, 9.8, 13.4, 0, 4)] + hole_row(-52, -20, 10.4, 13, 4, 6, 0, 2) + hole_row(0, 40, 10.4, 13, 3, 6, 0, 2), boats=[(x, k * 13.2, 10.2, 10, "launch") for x in (-97, -69, 56) for k in (1, -1)], ports=[(6.2, -114, 104, 3, .2), (9.2, 66, 112, 2.8, .3), (8, -112, 60, 3, .35)], strakes=[(7.4, -124, 114, .09)],
    walks=[(1, -88, -44), (1, 56, 72), (-1, -88, -60), (-1, 48, 72)], rafts=[(1, -40, 28), (-1, -84, -60)], sight=(-36, 27.0, 16.2, 1), island=dict(y=-18.6, levels=[(-24, 21, 7.2, 2.9, "pd"), (-22, 20.5, 7, 2.8, "pdr"), (-3, 20, 6.8, 2.7, "pb"), (4, 19.5, 6.8, 2.7, "Wb"), (6, 15, 5.6, 2.5, "pr")]),
    funnels=[dict(x=-9, y=-18.6, l=12, w=5, z0=22.6, z1=35.5, rake=3.6, k=2.6, taper=.78, uptakes=3, walkway=None)], masts=[dict(x=3.5, y=-18.6, z0=28, z1=52, kind="tripod", w=3.6, r=.42, yards=((40, 9), (46, 7)), plats=((35, 2.4), (43, 1.9), (49, 1.5)), halyards=29, gaff=True, top=5), dict(x=-18.5, y=-18.6, z0=22.6, z1=34, kind="lattice", w=3, w1=1.6, top=0)],
    radars=[(radome(2.7), 13.2, -18.6, 30.4, 0), ("drbv23", 3.5, -18.6, 52.4, 0, True), ("drbv20", -18.5, -18.6, 36.4, 180), ("drbi10", 9.4, -18.6, 33.6, 20), ("drbi10", -14.6, -18.6, 26.4, 200), ("tacan", 3.5, -18.6, 57.6, 0)],
    guns=[("fr100", sides((94, 15.2, 14.6, 45), (80, 16.8, 14.6, 60), (-98, 17.6, 14.6, 120), (-111, 17.2, 14.6, 135)), dict(sponson=3.0, wall=.3))], cranes=[(-28, -20, 17, 14, 45, 178)], shafts=[(-104, 6, -5.8)], screw=5.4, rudders=[(-117, 0)], gear=dict(x=111, z=11.4, open_=False), flag=("tricolour", 1.4, -18.6, 46, 5))
CARRIERS["bogue"] = dict(                                       # escort carriers on a merchant hull
    loa=151.1, beam=21.2, draft=7.8, z=16.2, lines=dict(bow=7, stern=6, wide=10.5, fore=2.5, aft=3.2, roundbow=.3, transom=.6), top=[(-76, 8.6), (49, 8.6), (52, 11.2), (76, 12.6)], look=dict(ship="#5c6b77", deck="#51606b", kind="wood", mark="#c9c8c0", deckset=dict(plank=.16, strips=1.22, tyres=.5, zone=(-66, -5, 7), worn="#8a7f6d"), boot="#17191b", below="#5a2a24", rust=.5, salt=.45),
    deck=dict(x=(-70.6, 62.6), stern=(4, .4), bow=(3, .3), port=[(-70.6, 10.4), (-66, 12.2), (55, 12.2), (62.6, 10.2)], star=widen([(-70.6, 10.4), (-66, 12.2), (55, 12.2), (62.6, 10.2)], (34, 47, 16.0, 3, 3))), walls=[(plan(-58, 45, 10.3, aft=2, fwd=3), 8.4)], house=[(plan(-66, -58, 7, aft=2), 8.6, 12.4, dict(port=(1.8, 2.4), doors=[(-66, 0)]))], bays=[(k, -30, -8, 10.36, 9.2, 14.8, "shw") for k in (1, -1)],
    posts=[([(x, k * 8.4, 8.5) for x in (-62, -68.5) for k in (1, -1)], [(x, k * 9.4, 15.4) for x in (-62, -68.5) for k in (1, -1)], .26), ([(x, k * y, z) for x, y, z in ((51, 7.2, 9.6), (58.5, 5.2, 11.6)) for k in (1, -1)], [(x, k * y * 1.2, 15.4) for x, y, z in ((51, 7.2, 9.6), (58.5, 5.2, 11.6)) for k in (1, -1)], .26)], girders=[(47, 61, 4.4, .9), (-69, -59, 4.4, .9)],
    lifts=[(37, 0, 12.8, 10.4), (-36, 0, 12.8, 10.4)], wires=(-63, -14, 9, 10.4), barrier=(-8, -3, 2), cats=[((16, 6), (59, 5.6))], lines_on=[((-68, 0), (60, 0), .3, (4, 4)), ((-66, 8.6), (56, 8.6), .25, (4, 4)), ((-66, -8.6), (56, -8.6), .25, (4, 4))], under=[(-1, 31, 50, 5)], ports=[(5.4, -66, 62, 2.7, .25), (7.4, -58, 66, 2.7, .35), (9.8, 54, 68, 2.4, .2)], strakes=[(6.6, -70, 66, .08)],
    walks=[(1, -64, 52), (-1, -64, 30)], floats=[(k, -52, -34, 13.4, 3.4) for k in (1, -1)] + [(k, 2, 26, 13.4, 3.4) for k in (1, -1)], island=dict(y=-13.9, reach=1.0, levels=[(35.5, 45, 3.6, 2.6, "pd"), (36, 44.6, 3.6, 2.5, "wb"), (38, 43.6, 3.2, 1.2, "o")]), masts=[dict(x=39.6, y=-13.9, z0=21.2, z1=34, kind="lattice", w=1.5, w1=.7, top=3, yards=((30, 5.6),), plats=((33.8, 1.2),), halyards=22)], radars=[("sk", 39.6, -13.9, 36.4, 0, True), ("sg", 40.8, -13.9, 31.6, 30)],
    funnels=[dict(x=-24, y=k * 13.0, l=2.6, w=1.4, z0=12.6, z1=18.2, rake=.2, k=3, uptakes=1, pipes=0, grill=False, capdepth=.8) for k in (1, -1)], guns=[("us5in25", sides((-71.4, 6.6, 9.6, 150)), dict(sponson=2.5)), ("bofors2", sides((57, 11.2, 14.0, 40), (28, 13.8, 14.2, 90), (-44, 13.8, 14.2, 100), (-60, 13.2, 14.2, 130)), dict(sponson=1.9)), ("oerlikon", _oe(-34, 24, 6.4, 13.1, 14.6), {})], boats=[(-64, k * 5, 9, 7.6, "open") for k in (1, -1)],
    shafts=[(-64, 0, -4.8)], screw=5.0, rudders=[(-69, 0)], gear=dict(x=66, z=8.6), flag=("us48", 38.6, -13.9, 33, 3.4), men=18)
CARRIERS["independence"] = dict(                                # light carriers on a cruiser hull, four small funnels
    loa=189.7, beam=21.8, draft=7.4, z=14.2, lines=dict(bow=5.5, stern=4, wide=10.6, fore=1.9, aft=3.0, roundbow=.1, transom=.5, fine=.95), top=[(-95, 6.8), (50, 6.8), (54, 8.4), (95, 10.4)], look=dict(ship="#5a6a78", deck="#4f5d69", kind="wood", mark="#c9c8c0", deckset=dict(plank=.16, strips=1.22, tyres=.5, zone=(-80, 0, 7), worn="#8a7f6d"), boot="#17191b", below="#5a2a24", rust=.35, salt=.4),
    deck=dict(x=(-88, 78), stern=(4, .5), bow=(3, .3), port=[(-88, 9.4), (-82, 11.2), (64, 11.2), (78, 8.8)], star=widen([(-88, 9.4), (-82, 11.2), (64, 11.2), (78, 8.8)], (28, 43, 15.0, 3, 3))), bays=[(k, -62, 46, 9.9, 6.8, 11.6, "wshosshwsohsw" if k > 0 else "wsswssshwwsww") for k in (1, -1)], house=[(plan(-64, 47, 10.0), 11.6, 13.7, dict(port=(1.2, 5))), (plan(-74, -62, 7.5, aft=3), 6.8, 13.7, dict(port=(2, 3), doors=[(-74, 0)])), (plan(47, 58, 7.2, fwd=3), 7.2, 13.7, dict(port=(3, 2.6), doors=[(52, 7.2)]))] + [(plan(x - 1.5, x + 1.5, -15.2, -9.4, .4, .4), 10.4, 13.0) for x in (-4, -13, -24, -33)],
    funnels=[dict(x=x, y=-14.0, l=2.9, w=2.3, z0=13.0, z1=20.4, rake=.3, k=2.4, uptakes=1, pipes=0, capdepth=1.2) for x in (-4, -13, -24, -33)], posts=[([(x, k * y, z) for x, y, z in ((63, 6, 8.8), (73, 4.2, 9.2), (-80, 7.4, 6.8), (-86, 6.6, 6.8)) for k in (1, -1)], [(x, k * y * 1.25, 13.3) for x, y, z in ((63, 6, 8.8), (73, 4.2, 9.2), (-80, 7.4, 6.8), (-86, 6.6, 6.8)) for k in (1, -1)], .26)], girders=[(58, 76, 5, .9), (-87, -75, 5, .9)],
    lifts=[(48, 0, 13.4, 12.8), (-32, 0, 13.4, 12.8)], wires=(-80, -26, 9, 9.4), barrier=(-18, -10), cats=[((26, 5.4), (75, 5.2))], lines_on=[((-84, 0), (75, 0), .3, (4, 4)), ((-82, 8.2), (66, 8.2), .25, (4, 4)), ((-82, -8.2), (66, -8.2), .25, (4, 4))], under=[(-1, 25, 46, 5)], ports=[(4.6, -82, 76, 2.7, .25), (7.0, 58, 84, 2.5, .25)], strakes=[(5.6, -90, 84, .08)],
    walks=[(1, -78, 58), (-1, -78, -40), (-1, 2, 24), (-1, 46, 58)], floats=[(k, -58, 40, 12.7, 7.4) for k in (1, -1)], island=dict(y=-13.1, reach=1.0, levels=[(29, 41.5, 3.6, 2.6, "pd"), (30, 41, 3.6, 2.5, "wb"), (32.4, 40, 3.2, 1.2, "o")]), masts=[dict(x=34, y=-13.1, z0=19.2, z1=33, kind="lattice", w=1.9, w1=.9, top=4, yards=((28.6, 6),), plats=((32.8, 1.4),), halyards=20), dict(x=-18.5, y=-13.2, z0=13.6, z1=31, kind="pole", r=.26, top=2, plats=((24, 1.2),))],
    radars=[("sk", 34, -13.1, 36.0, 0, True), ("sps10", -18.5, -13.2, 33.4, 0), ("sg", 35.4, -13.1, 30.2, 20)], cranes=[(45.5, -12.6, 14.2, 12, 40, 100)], guns=[("bofors4", [(86.5, 0, 10.2, 0, 14), (-91.6, 0, 7.4, 180, 14)], dict(tub=2.4)), ("bofors2", sides((67, 11.4, 12.2, 40), (56, 12.8, 12.2, 80), (14, 12.8, 12.2, 90), (-46, 12.8, 12.2, 95), (-72, 12.4, 12.2, 120)), dict(sponson=1.9)), ("oerlikon", _oe(-36, 10, 6, 12.1, 12.6)[::2], {})],
    boats=[], shafts=[(-76, 7.0, -4.4), (-84, 3.4, -4.6)], screw=3.9, rudders=[(-88, 0)], gear=dict(x=84, z=6.8), flag=("us48", 32.8, -13.1, 32, 3.8), men=18)
derive("saipan", "independence", loa=208.7, beam=23.4, z=14.8, top=[(-105, 6.8), (58, 6.8), (62, 8.6), (105, 10.8)], deck=dict(x=(-96, 90), port=[(-96, 9.8), (-90, 12.0), (74, 12.0), (90, 9.2)], star=widen([(-96, 9.8), (-90, 12.0), (74, 12.0), (90, 9.2)], (28, 43, 15.6, 3, 3))), gear=dict(x=94, z=7.0), shafts=[(-84, 7.4, -4.6), (-92, 3.6, -4.8)], rudders=[(-97, 0)], girders=[(58, 88, 5, .9), (-95, -75, 5, .9)],
       posts=[([(x, k * y, z) for x, y, z in ((70, 6.6, 8.9), (82, 4.4, 9.4), (-82, 8, 6.8), (-92, 6.8, 6.8)) for k in (1, -1)], [(x, k * y * 1.25, 13.9) for x, y, z in ((70, 6.6, 8.9), (82, 4.4, 9.4), (-82, 8, 6.8), (-92, 6.8, 6.8)) for k in (1, -1)], .28)], cats=[((30, 5.6), (86, 5.4)), ((30, -5.6), (86, -5.4))], guns=[("bofors4", [(95, 0, 10.6, 0, 14), (-101, 0, 7.4, 180, 14)], dict(tub=2.4)), ("bofors2", sides((76, 12.2, 12.8, 40), (62, 13.6, 12.8, 80), (14, 13.6, 12.8, 90), (-46, 13.6, 12.8, 95), (-80, 13.2, 12.8, 120)), dict(sponson=1.9))])
RED_DECK = "#6f3f35"
SOV = dict(ship="#7b878c", deck=RED_DECK, mark="#dcd9ce", below="#7a2b22", boot="#1a1b1c", wl=(-.5, .35), rust=.4, salt=.35, fit="#869296")
CARRIERS["kiev"] = dict(
    loa=273.0, beam=32.0, draft=9.5, z=15.6, lines=dict(bow=22, stern=6, wide=16.6, fore=2.2, aft=4.8, roundbow=.35, transom=.95, flare=.45, ends=(-134, 135.6)), look=SOV, cuts=[(-150, -126, 8.6)], deck=dict(x=(-134.6, 134.4), out=.1, stern=(0, 0), slope=[(-134, 0), (60, 0), (134, 2.4)], pbump=[(-70, 18, 26.5, 34, 34)], sbump=[(-60, 40, 21.0, 16, 16)]), under=[(1, -104, 54, 6), (-1, -78, 58, 4.4)],
    areas=[(np.array([(-130, -9), (-128, 9), (34, 24.5), (40, 12), (36, 4)]), "#48544f")], runway=((-128, 0), (34, 14.4), 20.7), spots=[(x, 9.0 + (x + 90) * .06) for x in (-104, -76, -48, -20, 8)], lifts=[(-10, 1, 19, 10), (-62, -11, 18, 5)], ports=[(6.0, -118, 100, 3, .25), (8.6, -112, 112, 3, .3), (11, 40, 112, 2.8, .3)], strakes=[(7.4, -126, 116, .1), (12.6, -124, 118, .08)], walks=[(1, -122, -104), (-1, -122, -80)], rafts=[(1, -66, 16), (-1, -58, 38)],
    island=dict(y=-15.2, levels=[(-46, 46, 9.6, 3.2, "pdk"), (-42, 42, 9.2, 3.0, "pdr"), (-24, 38, 9, 3.0, "pr"), (-8, 36, 8.8, 2.9, "pb"), (2, 34, 8.6, 2.9, "Wb"), (4, 28, 7.6, 3.0, "pr"), (6, 23, 6.6, 3.2, "r")]), funnels=[dict(x=-17, y=-15.2, l=15, w=7.6, z0=24.6, z1=33.5, rake=1.0, k=4.5, taper=.9, uptakes=4, pipes=0)],
    masts=[dict(x=14, y=-15.2, z0=36.6, z1=48, kind="tower", w=8.0, w1=3.6, yards=((42, 11), (45, 8)), top=0), dict(x=-3.5, y=-15.2, z0=27.6, z1=43, kind="tower", w=6.0, w1=3.0, yards=((38, 9),), top=0)], radars=[("topsail", 14, -15.2, 51.6, 0, True), ("topsteer", -3.5, -15.2, 45.6, 40), ("headlight", 31.5, -15.2, 33.0, 0), ("headlight", -30, -15.2, 24.4, 180), (radome(1.5), 21, -15.2, 36.6, 0)] + [(radome(.9, "#a3adaf"), x, -15.2 + k * 4.2, z, 0) for x, z in ((26, 33.4), (20, 33.4)) for k in (1, -1)],
    guns=[("bazalt", [(x, k * 5.8, 15.9 + (x - 60) * .032, k * 4, 9) for x in (66, 88) for k in (1, -1)], {}), ("sam2", [(52, 0, 15.7, 0, 20), (-54, -14, 15.7, 180, 20)], {}), ("ak726", [(104, 0, 17.0, 0, 8), (-66, -14.4, 15.7, 180, 8)], {}), ("rbu", [(116, k * 3.0, 17.4, 0, 20) for k in (1, -1)], {}), ("ak630", sides((58, 17.6, 15.7, 60), (46, 20, 15.7, 80)) + [(-124, 14, 15.7, 150), (-124, -14, 15.7, -150)], {})],
    cranes=[(-48, -9, 15.6, 13, 30, 170)], shafts=[(-104, 5.6, -6.4), (-94, 11, -6.2)], screw=5.0, rudders=[(-118, 5), (-118, -5)], gear=dict(x=118, z=11), sign=("051", 92, 8.6, 5.0), flag=("soviet_navy", 5, -15.2, 46, 6))
CARRIERS["moskva"] = dict(                                      # helicopter cruiser: missiles in front, pyramid in the middle, wide flight deck aft
    loa=189.0, beam=23.0, draft=7.7, z=11.6, lines=dict(bow=14, stern=7, wide=12.0, fore=2.0, aft=4.8, roundbow=.2, transom=.95, flare=.45, ends=(-93.5, 93.4)), look=SOV, deck=dict(x=(-93.8, 92.6), out=.05, slope=[(-94, 0), (30, 0), (93, 2.2)], pbump=[(-86, -14, 17.0, 6, 12)], sbump=[(-86, -14, 17.0, 6, 12)]), under=[(1, -92.5, -2, 5), (-1, -92.5, -2, 5)],
    areas=[(np.array([(-91, -13.6), (-91, 13.6), (-84, 16.4), (-15, 16.4), (-15, -16.4), (-84, -16.4)]), "#46564c")], spots=[(-82, 0), (-64, 8.6), (-64, -8.6), (-42, 0)], lines_on=[((-90, 0), (-18, 0), .35, None), ((-90, 13.6), (-18, 13.6), .3, None), ((-90, -13.6), (-18, -13.6), .3, None)], lifts=[(-28, 9, 16, 4.6), (-28, -9, 16, 4.6)], ports=[(4.6, -84, 72, 2.8, .2), (7.4, -20, 78, 2.7, .3)], strakes=[(6, -88, 82, .08), (9.2, -10, 84, .07)], holes=hole_row(-78, -30, 6.4, 8.6, 6, 4, 0, 2.2), rafts=[(1, -8, 30), (-1, -8, 30)],
    island=dict(y=0.0, levels=[(-13, 36, 16.5, 3.1, "pDk"), (-11, 31, 15, 3.0, "pD"), (-10, 26, 13.4, 2.9, "pr"), (-8, 21, 12, 2.9, "Wb"), (-8, 15, 10, 3.0, "pr"), (-7, 9, 8.2, 3.4, "r")]), masts=[dict(x=-1.5, y=0, z0=29.6, z1=39, kind="tower", w=8.4, w1=3.6, yards=((35, 12),), top=0)], funnels=[dict(x=-5.4, y=0, l=6, w=5.6, z0=29, z1=36.4, rake=1.6, k=4, taper=.85, uptakes=2, pipes=0)],
    radars=[("topsail", -.5, 0, 42.6, 0, True), ("headnet", 12, 0, 28.6, 0), ("headlight", 18.5, 0, 25.6, 0), ("headlight", 28.6, 0, 19.6, 0)] + [(radome(.9, "#a3adaf"), x, k * 5.0, z, 0) for x, z in ((12.6, 26.4), (-5, 26.4)) for k in (1, -1)], guns=[("sam2", [(44, 0, 12.1, 0, 20), (56, 0, 12.5, 0, 20)], {}), ("rbu", [(80, k * 2.6, 13.4, 0, 20) for k in (1, -1)], {}), ("bazalt", [(68, 0, 13.0, 0, 12)], dict(l=6.4, r=.5, h=1.5)), ("de37x2", [(20, k * 10.4, 11.7, k * 80, 20) for k in (1, -1)], {}), ("ak726", [(28, k * 10.2, 11.7, k * 60, 10) for k in (1, -1)], dict(size=(3.6, 2.8, 2.0)))],
    shafts=[(-76, 5, -4.8)], screw=4.4, rudders=[(-86, 0)], gear=dict(x=80, z=8.4), sign=("109", 58, 6.4, 4.0), flag=("soviet_navy", -5.6, 0, 40, 5), men=18)
CARRIERS["kuznetsov"] = dict(                                   # Kuznetsov, Liaoning: jump bow over the whole width
    loa=304.5, beam=35.4, draft=10.0, z=19.0, lines=dict(bow=26, stern=8, wide=17.6, fore=2.4, aft=4.8, roundbow=.5, transom=.95, flare=.5, ends=(-148, 148)), look=dict(ship="#8f9a9f", deck="#5b6265", mark="#dcd9ce", below="#5a2a24", boot="#1a1b1c", wl=(-.6, .3), rust=.25, deckset=dict(tyres=.5, zone=(-140, 20, 10))), cuts=[(-160, -138, 10.4)],
    deck=dict(x=(-149, 151), out=.6, ski=(98, 13), least=14.5, pbump=[(-60, 22, 36.0, 66, 60)], sbump=[(-84, 60, 33.0, 34, 40)]), under=[(1, -124, 78, 8), (-1, -114, 92, 8)], runway=((-145, -5), (66, 21), 26.0), lines_on=[((-10, -8), (148, 0), .5, None), ((10, 14), (148, 1), .5, None)], wires=(-108, -72, 4, 12), lifts=[(34, -25.6, 16, 14), (-52, -25.6, 16, 14)], spots=[(-30, -10), (-100, -14)],
    ports=[(7, -130, 112, 3.2, .35), (10, 60, 118, 3, .35)], strakes=[(8.6, -140, 124, .1), (13.2, -136, 126, .08)], holes=hole_row(-122, -100, 11, 14, 7, 4, 0, 3) + hole_row(84, 104, 12.4, 15, 4, 4, 0, 2.4), walks=[(1, -138, -112), (-1, -140, -112)], rafts=[(1, -50, 20), (-1, -36, 12)], sight=(-52, 37, 18.4, 1),
    island=dict(y=-25.4, levels=[(-38, 24, 13, 3.4, "pdk"), (-36, 23, 12.8, 3.2, "pd"), (-34, 22.4, 12.4, 3.2, "pr"), (-20, 22, 12.2, 3.0, "p"), (-6, 21.6, 12, 3.0, "Wb"), (-4, 18, 10.4, 6.0, "k"), (-2, 14, 8.4, 3.0, "r")]), funnels=[dict(x=-24, y=-25.4, l=16, w=9, z0=31.4, z1=41, rake=1.2, k=5, taper=.9, uptakes=4, pipes=0)],
    masts=[dict(x=6, y=-25.4, z0=43.8, z1=60, kind="tower", w=6.4, w1=2.4, yards=((50, 10), (55, 7)), top=5)], radars=[("topsteer", 6, -25.4, 62.6, 0, True), (radome(1.6), 12.4, -28.2, 43.8, 0), (radome(1.6), 12.4, -22.6, 43.8, 0), (radome(1.3), -12, -25.4, 31.4 + 3.4, 0)] + [(plate(circle(0, 0, 2.3, 8, 22.5, 382.5), .3, "coat #a7b0b4", plane="yz") if False else prism(circle(0, 0, 2.3, 8), 0, .25, .05, coat("#a9b1b4", .5)).rot("y", 90), x, y, 39.2, a) for x, y, a in ((18.05, -25.4, 0), (7, -20.25, 90), (7, -30.55, -90))],
    guns=[("hq10", [(-118, 27, 16.6, 130), (96, 21, 17.4, 40), (-104, -28.6, 16.6, -130), (72, -31, 17.4, -50)], dict(sponson=2.4)), ("ak630", [(-110, 28, 16.6, 120), (88, 23, 17.4, 50), (-96, -30, 16.6, -120)], dict(sponson=1.8))], shafts=[(-118, 6.4, -7), (-108, 12, -6.8)], screw=5.4, rudders=[(-132, 6), (-132, -6)], gear=dict(x=128, z=13.4, open_=False), sign=("16", 112, 11.6, 5.0), flag=("china_navy", 0, -25.4, 54, 6), men=20)
CARRIERS["zeppelin"] = dict(
    loa=262.5, beam=31.5, draft=7.6, z=18.6, lines=dict(bow=12, stern=6, wide=15.0, fore=2.2, aft=3.4, roundbow=.15, transom=.6, fine=.95), top=[(-132, 10.0), (-104, 10.0), (-101, 13.2), (96, 13.2), (99, 11.4), (132, 14.2)], look=dict(ship="#8b9395", deck="#83745c", kind="wood", mark="#d9d5c8", below="#5a2622", boot="#26282a", wl=(-1, .6), deckset=dict(plank=.2, along=False, joints=14, worn="#a08f72", tyres=.3)), deck=dict(x=(-122, 118), out=.3, stern=(12, 1.6), bow=(10, .9), port=[(-122, 10.5), (-108, 13.6), (96, 13.6), (118, 9.2)], star=widen([(-122, 10.5), (-108, 13.6), (96, 13.6), (118, 9.2)], (-38, 50, 17.8, 8, 8))),
    walls=[(plan(-100, 96, 12.6, aft=6, fwd=8), 13.0)], posts=[([(x, k * y, z) for x, y, z in ((104, 7.6, 11.8), (112, 5.4, 12.4), (-107, 9, 10), (-117, 7.6, 10)) for k in (1, -1)], [(x, k * y * 1.15, 17.2) for x, y, z in ((104, 7.6, 11.8), (112, 5.4, 12.4), (-107, 9, 10), (-117, 7.6, 10)) for k in (1, -1)], .4)], girders=[(97, 116, 5, 1), (-120, -101, 5, 1)], under=[(-1, -46, 58, 4.6)],
    lifts=[(66, 0, 14, 13), (4, 0, 14, 13), (-62, 0, 14, 13)], wires=(-100, -40, 4, 11), barrier=(-24, 20), cats=[((70, 4.6), (114, 6.4)), ((70, -4.6), (114, -6.4))], lines_on=[((-116, 0), (114, 0), .5, (8, 6)), ((-108, 12.4), (94, 12.4), .3, None)], holes=[(x, x + 12, 13.6, 16.4, 0, 3) for x in ()], bays=[(k, a, b, 12.66, 13.6, 17.4, q) for k in (1, -1) for a, b, q in ((-76, -46, "lwlw"), (28, 74, "wlwlwl"))], ports=[(5.4, -112, 108, 2.9, .2), (8.4, -108, 112, 2.9, .2), (11.4, -92, 90, 2.9, .3)], strakes=[(7, -118, 112, .1), (12.8, -100, 96, .1), (3.2, -112, 110, .07)],
    walks=[(1, -90, 90), (-1, -90, -48), (-1, 60, 90)], island=dict(y=-15.2, levels=[(-34, 46, 5.4, 2.8, "pd"), (-32, 45, 5.2, 2.7, "pdr"), (14, 44, 5.0, 2.7, "pb"), (22, 43, 4.8, 2.6, "Wb"), (28, 40, 4.4, 2.6, "pr")]), funnels=[dict(x=2, y=-15.2, l=17, w=5, z0=24, z1=35, rake=2, k=2.8, taper=.84, uptakes=5, walkway=.66)], masts=[dict(x=26, y=-15.2, z0=29.4, z1=50, kind="tripod", w=3, r=.38, yards=((42, 9), (46, 6)), plats=((38, 2), (47, 1.6)), halyards=30, gaff=True)],
    radars=[("freya", 26, -15.2, 50.8, 0, True)], directors=[(37, -15.2, 32, 0, dict(size=(3, 3, 2.4), arms=6)), (17, -15.2, 26.8, 0, dict(size=(2.4, 2.4, 1.8), arms=4)), (-29, -15.2, 24.1, 180, dict(size=(2.8, 2.6, 2.2), arms=5))], guns=[("de105x2", [(52, -15.6, 18.7, 0), (59, -15.4, 18.7, 0), (-42, -15.6, 18.7, 180), (-49, -15.4, 18.7, 180)], {}), ("gun15cm2", sides((90, 14.4, 10.4, 60), (78, 15.0, 10.4, 80), (-80, 15.0, 10.4, 100), (-92, 14.4, 10.4, 120)), dict(sponson=3.2, wall=.2, drop=2.2)), ("de37x2", sides((66, 15, 17.4, 80), (-60, 15, 17.4, 100), (30, 15, 17.4, 90)), dict(sponson=1.8))],
    boats=[(-112, k * 5, 10.3, 9, "launch") for k in (1, -1)], shafts=[(-104, 4.6, -5), (-94, 10, -4.8)], screw=4.4, rudders=[(-114, 2.6), (-114, -2.6)], gear=dict(x=116, z=10.6), flag=("germany_navy", 24, -15.2, 45, 5))
CARRIERS["aquila"] = dict(                                      # liner hull, tall round island with a huge funnel; laid up and rusty
    loa=231.5, beam=30.0, draft=7.4, z=18.4, lines=dict(bow=9, stern=9, wide=13.6, fore=2.2, aft=2.6, roundbow=.2, transom=.35), top=[(-116, 10.6), (-96, 10.6), (-93, 13.4), (92, 13.4), (95, 12.2), (116, 14.6)], look=dict(ship="#6c7171", deck="#5a5850", boot="#2a2624", below="#5c2f24", rust=.95, salt=.5, dirt=.8, fit="#6a6a66", worn=.7, deckset=dict(rust=.8, stain=.9)), deck=dict(x=(-109, 103), stern=(8, 1.4), bow=(5, .6), port=[(-109, 9), (-98, 12.6), (88, 12.6), (103, 9)], star=widen([(-109, 9), (-98, 12.6), (88, 12.6), (103, 9)], (-26, 34, 16.6, 8, 8))),
    walls=[(plan(-94, 92, 12.0, aft=6, fwd=8), 13.2)], posts=[([(x, k * y, z) for x, y, z in ((96, 7.4, 12.4), (-100, 8, 10.6), (-106, 6.6, 10.6)) for k in (1, -1)], [(x, k * y * 1.15, 17) for x, y, z in ((96, 7.4, 12.4), (-100, 8, 10.6), (-106, 6.6, 10.6)) for k in (1, -1)], .34)], girders=[(93, 102, 4.4, 1), (-108, -95, 4.4, 1)], under=[(-1, -34, 42, 4)], bays=[(k, a, b, 12.05, 13.6, 17.2, q) for k in (1, -1) for a, b, q in ((-80, -36, "pwlwp"), (38, 78, "wpwlw"))],
    lifts=[(48, 0, 15, 13.6), (-10, 0, 15, 13.6)], wires=(-92, -40, 5, 10.5), barrier=(-22,), cats=[((56, 5), (100, 5.4)), ((56, -5), (100, -5.4))], lines_on=[((-104, 0), (100, 0), .45, (7, 5))], ports=[(5, -98, 96, 2.6, .1), (7.8, -96, 98, 2.6, .1), (10.6, -88, 86, 2.6, .15), (12.4, -84, 82, 2.6, .3)], strakes=[(3.4, -84, 84, .5), (6.4, -104, 100, .1), (13, -92, 92, .1)], walks=[(1, -84, 84), (-1, -84, -36), (-1, 44, 84)],
    island=dict(y=-14.4, levels=[(-20, 28, 5.4, 2.8, "pd"), (-18, 27, 5.2, 2.7, "pdr"), (2, 26, 5.2, 2.7, "pb"), (10, 25, 5.0, 2.6, "Wb", dict(f=2.5, a=2)), (13, 23, 4.8, 2.6, "pb", dict(f=2.4, a=2.4)), (14.4, 21.6, 4.4, 2.6, "pb", dict(f=2.2, a=2.2)), (15.6, 20.4, 3.8, 2.4, "b", dict(f=1.9, a=1.9))]), funnels=[dict(x=-5, y=-14.4, l=16, w=5.2, z0=23.9, z1=38.5, rake=1.6, k=2.6, taper=.94, uptakes=4, walkway=.6)],
    masts=[dict(x=17.6, y=-14.4, z0=36.8, z1=47, kind="pole", r=.3, yards=((43, 7),), top=4, gaff=True)], radars=[("gufo", 17.6, -14.4, 39.6, 0, True)], directors=[(18, -14.4, 36.8, 0, dict(size=(2.6, 2.6, 1.8), arms=5)), (-16, -14.4, 23.9, 180)], guns=[("it135", sides((86, 14, 15.2, 50), (72, 14.6, 15.2, 70), (-74, 14.6, 15.2, 110), (-88, 14, 15.2, 130)), dict(sponson=2.7, wall=.6)), ("it65", sides((58, 14.4, 16, 80), (-60, 14.4, 16, 100)), dict(sponson=1.9)), ("it20x6", sides((30, 14.3, 16.6, 90), (-30, 14.3, 16.6, 90)), dict(sponson=1.7))],
    shafts=[(-92, 4.4, -4.8), (-84, 9.4, -4.6)], screw=4.2, rudders=[(-102, 0)], gear=dict(x=100, z=10.6), flag=("italy_navy", 15.6, -14.4, 44, 4), men=6)
FLAGS.update(soviet_navy=lambda: [("#dcd9d0", _box(0, 0, 1, 1)), ("#5b8fc0", _box(0, 0, 1, .16)), ("#a8202a", star(.3, .58, .15, 90, ry=.24)), ("#a8202a", disc(.68, .58, .09, .14)), ("#dcd9d0", disc(.71, .61, .065, .1))], china_navy=lambda: [("#b3182a", _box(0, .4, 1, 1)), ("#dcd9d0", _box(0, 0, 1, .4)), ("#2a4a86", _box(0, .07, 1, .13)), ("#2a4a86", _box(0, .2, 1, .26)), ("#e0b030", star(.17, .76, .09, 90, ry=.14))],
             germany_navy=lambda: [("#dcd9d0", _box(0, 0, 1, 1)), ("#161616", _box(0, .42, 1, .58)), ("#161616", _box(.42, 0, .52, 1)), ("#161616", _box(0, .86, .4, 1)), ("#dcd9d0", _box(0, .73, .4, .86)), ("#a8202a", _box(0, .6, .4, .73))], italy_navy=lambda: [("#2f7a3a", _box(0, 0, 1 / 3, 1)), ("#dcd9d0", _box(1 / 3, 0, 2 / 3, 1)), ("#a8202a", _box(2 / 3, 0, 1, 1)), ("#26365f", _box(.44, .36, .56, .64)), ("#dcd9d0", _box(.46, .4, .54, .6))],
             turkey=lambda: [("#b3182a", _box(0, 0, 1, 1)), ("#e9e6dd", disc(.36, .5, .16, .25)), ("#b3182a", disc(.40, .5, .128, .2)), ("#e9e6dd", star(.56, .5, .08, 180, ry=.125))], india=lambda: [("#d9822b", _box(0, 2 / 3, 1, 1)), ("#e9e6dd", _box(0, 1 / 3, 1, 2 / 3)), ("#2f7a3a", _box(0, 0, 1, 1 / 3)), ("#26365f", disc(.5, .5, .09, .14)), ("#e9e6dd", disc(.5, .5, .065, .1)), ("#26365f", disc(.5, .5, .02, .03))],
             brazil=lambda: [("#2f8a43", _box(0, 0, 1, 1)), ("#e8c12a", np.array([(.08, .5), (.5, .1), (.92, .5), (.5, .9)])), ("#26365f", disc(.5, .5, .17, .26))], netherlands=lambda: [("#a8202a", _box(0, 2 / 3, 1, 1)), ("#e9e6dd", _box(0, 1 / 3, 1, 2 / 3)), ("#26458a", _box(0, 0, 1, 1 / 3))], peru=lambda: [("#b3182a", _box(0, 0, 1 / 3, 1)), ("#e9e6dd", _box(1 / 3, 0, 2 / 3, 1)), ("#b3182a", _box(2 / 3, 0, 1, 1))])
