"""Clothes of South Asia, 1500-1947: Mughal, Maratha, Bengal, the Company's sepoys, the Indian Army, rebels and volunteers. See GUIDE_india.md.
o = Outfit(Body()); churidar(o); jama(o, "cotton #e6dfcf"); patka(o); o.dress(f)        every garment is one call and returns its Cloth
wear(o, "banduqchi") dresses a whole man (names: LOOKS), wear(o, "banduqchi", coat="cotton #7a8fae") changes single things.
Lengths and widths in cm, heights as names or units, angles in degrees round the body (0 front, 90 his left, 180 back), as in garment.py."""
import math
import numpy as np
from . import mat
from .core import *
from .skin import neighbours, spread, step
from .drape import Cloth, clip, crisp, FABRIC
from .drapery import wob
from .garment import Z, lin, thicken, hull2, weld_at
UP = np.array([0, 0, 1.0])
WHITE, KHAKI, RED = "cotton #ddd5c3", "cotton #9a8259", "broadcloth #8e1f22"


# ================================================================ folds
def noise2(u, v, seed=0):
    """smooth random field -1..1, one blob per unit"""
    u, v = np.broadcast_arrays(np.asarray(u, float) + 1000.31, np.asarray(v, float) + 1000.77)
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    f, g = u - i, v - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)

    def h(a, b):
        n = (a * 374761393 + b * 668265263 + seed * 1440662683) & 0xffffffff
        n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
        return ((n ^ (n >> 16)) & 0xffff) / 32767.5 - 1
    return (h(i, j) * (1 - f) + h(i + 1, j) * f) * (1 - g) + (h(i, j + 1) * (1 - f) + h(i + 1, j + 1) * f) * g


def folds(v, U, seed=0, soft=2.0, gaps=.6, warp=.4, n=None, lean=.0):
    """single folds side by side, 0..1: v counts across them, U = two coordinates along them, so that each one swells and dies away by itself; n = their number if v runs once round the body;
    soft: 1 = round tubes with sharp valleys (gathers), 2 = soft waves, 3 = narrow ridges on flat cloth (tension folds); lean -1..1: the ridge tips over to one side"""
    a, b = U
    p = v + warp * noise2(a * .9 + 7, b * .9 + (0 if n else .21) * v, seed)
    k = np.floor(p)
    x = p - k
    k = k % n if n else k
    if lean:
        x = x + lean * .8 * np.sin(2 * np.pi * x) / (2 * np.pi)
    e = np.clip(1 - gaps + gaps * 1.7 * noise2(a + k * 3.713, b + k * 5.391, seed + 1), 0, 1)
    return np.sin(np.pi * np.clip(x, 0, 1)) ** soft * e


def refine(p, where, size):
    """splits the triangles of a region (where(part) -> true per point) until their edges are shorter than size (units); no cracks"""
    for _ in range(4):
        t, own = p.tris()
        T, uv, mi = p.lv[t], p.uv[t], p.mi[own]
        m = where(p)
        e = np.sort(np.stack([T, np.roll(T, -1, 1)], 2), 2)
        key = e[..., 0].astype(np.int64) * len(p.v) + e[..., 1]
        ids, first, back = np.unique(key, return_index=True, return_inverse=True)
        back = back.reshape(key.shape)
        a, b = e.reshape(-1, 2)[first].T
        cut = (m[a] | m[b]) & (np.linalg.norm(p.v[a] - p.v[b], axis=1) > size)
        if not cut.any():
            break
        new = np.where(cut, len(p.v) + np.cumsum(cut) - 1, -1)
        a, b = a[cut], b[cut]
        mix = lambda x: np.concatenate([x, (x[a] + x[b]) / 2])
        c = cut[back]
        n = c.sum(1)
        F, W, I = [T[n == 0]], [uv[n == 0]], [mi[n == 0]]
        for k in (1, 2, 3):
            s = np.nonzero(n == k)[0]
            if not len(s):
                continue
            r = np.argmax(c[s], 1) if k == 1 else (np.argmin(c[s], 1) + 1) % 3 if k == 2 else np.zeros(len(s), int)
            g = (r[:, None] + np.arange(3)) % 3
            V, u, M = T[s][np.arange(len(s))[:, None], g], uv[s][np.arange(len(s))[:, None], g], new[back[s]][np.arange(len(s))[:, None], g]
            h = (u + np.roll(u, -1, 1)) / 2
            q = [[(V, 0), (M, 0), (V, 2)], [(M, 0), (V, 1), (V, 2)]] if k == 1 else [[(M, 0), (V, 1), (M, 1)], [(V, 0), (M, 0), (M, 1)], [(V, 0), (M, 1), (V, 2)]] if k == 2 else \
                [[(V, 0), (M, 0), (M, 2)], [(M, 0), (V, 1), (M, 1)], [(M, 2), (M, 1), (V, 2)], [(M, 0), (M, 1), (M, 2)]]
            for z in q:
                F.append(np.stack([x[:, i] for x, i in z], 1))
                W.append(np.stack([(u if x is V else h)[:, i] for x, i in z], 1))
                I.append(mi[s])
        F = np.concatenate(F)
        p = Part(mix(p.v), lv=F.ravel(), fs=np.arange(0, 3 * len(F) + 1, 3), uv=np.concatenate(W).reshape(-1, 2), mi=np.concatenate(I), mats=p.mats, w={k: mix(x) for k, x in p.w.items()}, at={k: mix(x) for k, x in p.at.items()})
    return p


SOFT = dict(silk=.85, linen=1, cotton=1, wool=.65, broadcloth=.4, canvas=.6, quilt=.25, velvet=.5, brocade=.45, felt=.2, leather=.2, suede=.3)


def rumple(o, c, k=1.0, churi=None, ring=(2.3, 1.0), belt=None, elbow=1.3, drag=.9, knee=1.2, seed=0):
    """the small folds that the simulation is too coarse for, on a garment made with wear=False (call o.wear(c) afterwards): rings of a long tight sleeve or trouser leg
    (churi = share of the limb where they begin, ring = distance and height in cm), creases at elbow and knee, drag lines from the armpits, gathers above a belt (belt = its height)"""
    p = c.part
    k = k * SOFT.get(c.fabric, 1)
    limb = "arm" if c.axes.get("arm") is not None else "leg" if c.axes.get("leg") is not None else None
    on = (lambda P: o.b.arm(P) > .5) if limb == "arm" else (lambda P: P[:, 2] < 6)
    if churi is not None and limb:
        p = refine(p, lambda q: on(q.at["base"]) & (o.limb_place(q.at["base"], limb)[0] > churi - .05), ring[0] * CM / 3.6)
        p.v = np.where((on(p.at["base"]) & (o.limb_place(p.at["base"], limb)[0] > churi))[:, None], spread(neighbours(p), p.v, 2), p.v)
    B = p.at["base"]
    d = np.zeros(len(B))
    sd = np.where(B[:, 1] < 0, 1.0, 0.0)
    if limb:
        ax = o.arm_axis() if limb == "arm" else o.leg_axis()
        L = (np.linalg.norm(ax[1] - ax[0]) + np.linalg.norm(ax[2] - ax[1])) / CM
        t, a, r = o.limb_place(B, limb)
        w = step(o.b.arm(B), .5, .9) if limb == "arm" else step(B[:, 2], 6.3, 5.6)
        s, a = t * L, np.radians(a)
        U = np.cos(a) * 1.1 + sd * 11.3, np.sin(a) * 1.1
        joint = np.exp(-((t - .49) / .085) ** 2)
        d += w * joint * (elbow if limb == "arm" else knee) * folds((s + 3.2 * np.sin(a) + sd * 1.1) / 3.6, (U[0] * 1.3, U[1] * 1.3), seed, 2.0, .75, lean=.4) * (.55 + .45 * np.cos(a + .3))
        d += w * step(t, .04, .14) * (1 - step(t, .36, .5)) * 1.2 * drag * folds(6 * a / (2 * np.pi) + s / 16 + sd * .4, (s / 20 + sd * 9, 0 * s), seed + 3, 2.2, .8, n=6, lean=.5)
        if churi is not None:
            d += w * step(t, churi - .02, churi + .14) * ring[1] / max(k, .2) * folds((s + 1.0 * np.sin(a * 1.0 + sd * 2.1) + .5 * np.sin(2 * a)) / ring[0], (U[0] * 1.2, U[1] * 1.2), seed + 5, 1.15, .42, .7, lean=.35)
    z = B[:, 2]
    up = (1 - (step(o.b.arm(B), .3, .8) if limb != "leg" else 1)) * (z > 7)
    if up.any() if hasattr(up, "any") else up:
        y, x = 1.30 - np.abs(B[:, 1]), z - 9.2
        q, th, fb = np.hypot(x, y), np.arctan2(x, -y), step(B[:, 0], .75, -.35)      # 0 = straight down the flank
        th = th - .30 * q * np.sin(np.clip(th, -1.6, 1.6))                                # they sag
        d += up * drag * .75 * step(np.abs(B[:, 1]), .06, .5) * step(q, .15, .7) * (1 - step(q, 1.0, 2.3)) * (1 - step(th, 1.7, 2.3)) * folds(th / .40 + .25 * np.sin(q * 1.7 + sd * 3), (q * .45 + sd * 9.1, fb * 2.3), seed + 7, 2.4, .75, .3, lean=.5)
        if belt is not None:
            zb = Z(belt)
            A = o.angle(B) / 360
            d += up * np.where(z > zb, np.exp(-np.clip(z - zb, 0, 9) / .5), 1) * .7 * folds(A * 26, (z * .8, 0 * z), seed + 9, 1.6, .7, n=26)
    p.v = o.env.out(p.v + p.normals() * (d * k * CM)[:, None], .1 * CM)
    c.part, c._t = p, None
    return c


def dye(p, f, mat_):
    """another colour where f < 0 (one value for each point of p), with a clean border: woven edges, stripes, dyed ends. It follows every fold because it is the cloth itself"""
    if not (f < 0).any():
        return p
    m = lambda q: q.mat(mat_) if len(q.mats) == 1 else q.mat(mat_, np.ones(len(q.mi), bool))
    if (f < 0).all():
        return m(p)
    return weld_at(clip(p, -f) + m(clip(p, f)))


def woven(c, border, width=2.0, edges=("hem", "cuff", "ends"), inset=0.0):
    """woven border along the edges of a garment made with wear=False (before put_on): material and width in cm, or a list of (material, from cm, to cm) for several stripes"""
    if border is None:
        return c
    for e in edges:
        if e in c.cuts:
            for m, a, b in (border if isinstance(border, (list, tuple)) else [(border, inset, inset + width)]):
                f = -c.cuts[e](c.part.at["base"])
                c.part = dye(c.part, np.maximum(f - b * CM, a * CM - f) if a else f - b * CM, m)
    c._t = None
    return c


def thin(p, ratio):
    """fewer triangles; borders between two materials stay where they are"""
    if ratio >= 1 or len(p.v) < 6000:
        return p
    if len(p.mats) == 1:
        return p.decimate(ratio)
    import bpy
    own = np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
    lo, hi = np.full(len(p.v), 999), np.full(len(p.v), -1)
    np.minimum.at(lo, p.lv, p.mi[own])
    np.maximum.at(hi, p.lv, p.mi[own])
    me = p.mesh("tmp")
    for m in p.mats:
        me.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m))
    ob = bpy.data.objects.new("tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    for k in p.w:
        me.attributes.new("w:" + k, "FLOAT", "POINT").data.foreach_set("value", p.w[k].astype(np.float32))
    ob.vertex_groups.new(name="hold").add(np.nonzero(hi > lo)[0].tolist(), 1.0, "REPLACE")
    md = ob.modifiers.new("d", "DECIMATE")
    md.ratio, md.use_collapse_triangulate, md.vertex_group, md.vertex_group_factor = ratio, True, "hold", 1000
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    m2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    q = Part.of(m2, p.mats)
    q.w = {k[2:]: q.at.pop(k) for k in list(q.at) if k.startswith("w:")}
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(m2)
    bpy.data.meshes.remove(me)
    return q


def put_on(o, c, cover=True, slim=.5, back=4):
    """like o.wear(c), but the inside of the cloth is made only near the edges and the mesh is thinned out afterwards (slim = share of triangles that stay)"""
    p = o.weights(c.part.copy(), at=c.part.at["base"], smooth=5)
    c.part, c._t = p, None
    s = thin(thicken(p, c.thick, back), slim)
    face = p.copy()
    face.v = p.v + p.normals() * c.thick
    o.layer(s, c.label, c, cover, face)
    return s


# ================================================================ layers and edges
def round_(o):
    """angle round the trunk as it is now (the clothes put on later do not change it)"""
    zz, m = o.zz.copy(), (o.g[:, 0] + o.g[:, 1]) / 2
    return lambda P: np.degrees(np.arctan2(P[:, 1], P[:, 0] - np.interp(P[:, 2], zz, m)))


def seam(o, pts, side=1, R=1.25, arms=False):
    """a line drawn on the body, pts = [(angle, height), ...] -> fn(places) = distance from it in units, < 0 on its right hand (side=-1: on its left) seen along the line"""
    q = np.array([(np.radians(a) * R, Z(z)) for a, z in pts])
    ang = round_(o)

    def fn(P):
        x = np.stack([np.radians(ang(P)) * R, P[:, 2]], 1)
        best, sg = np.full(len(x), 9e9), np.ones(len(x))
        for a, b in zip(q[:-1], q[1:]):
            e = b - a
            t = np.clip(((x - a) @ e) / (e @ e), 0, 1)
            f = x - a - t[:, None] * e
            d = np.linalg.norm(f, axis=1)
            m = d < best
            best, sg = np.where(m, d, best), np.where(m, np.sign(e[0] * f[:, 1] - e[1] * f[:, 0]), sg)
        return np.where(o.is_arm(P) & (not arms), 9, best * np.where(sg == 0, 1, sg) * side)
    return fn


def lap(o, c, fn, fade=6.0, lift=.1, thick=None, mat=None, label=None, border=None, width=2.0):
    """the edge of a second layer of the same cloth on c, where fn(places) < 0; after fade cm it sinks into the garment (None: the whole region). For crossed fronts, plackets, facings, wraps, patches.
    border, width: woven edge. Returns it as a Cloth with the edge "lap", for trims and buttons"""
    q = clip(c.part, fn(c.part.at["base"]))
    if fade:
        q = clip(q, -fn(q.at["base"]) - fade * CM)
    if mat:
        q = q.mat(mat)
    if border:
        q = dye(q, -fn(q.at["base"]) - width * CM, border)
        q.mats, q.mi = (q.mats[::-1], 1 - q.mi) if len(q.mats) == 2 else (q.mats, q.mi)     # the rim takes the first material
    x = np.clip(-fn(q.at["base"]) / (fade * CM), 0, 1) if fade else np.zeros(len(q.v))
    tk = c.thick if thick is None else thick * CM
    q.v = q.v + q.normals() * ((c.thick + lift * CM) * (1 - step(x, .25, .9)) - (tk + .1 * CM) * step(x, .5, 1))[:, None]
    d = Cloth(q, dict(lap=fn), c.axes)
    d.fabric, d.thick, d.label = c.fabric, tk, label or c.label
    s = thicken(q, tk, 3)
    face = q.copy()
    face.v = q.v + q.normals() * tk
    o.layer(s, d.label, None, False, grow=face)
    return d


def region(o, *ellipses):
    """fn for lap(): inside of ellipses drawn on the body: (angle, height, half width cm, half height cm)"""
    ang = round_(o)

    def fn(P):
        d = np.full(len(P), 9.0)
        A = ang(P)
        for a, z, w, h in ellipses:
            u, v = np.radians((A - a + 180) % 360 - 180) * 1.25, (P[:, 2] - Z(z)) / (h * CM)
            if abs(a) < 35 or abs(a) > 145:                     # on the flat front or back: true width
                fr = abs(a) < 35
                u = np.where((np.abs(A) < 88) == fr, P[:, 1] - (math.radians(a) if fr else math.radians(math.copysign(180, a) - a)) * 1.25, 9)
            u = u / (w * CM)
            d = np.minimum(d, (np.hypot(u, v) - 1) * min(w, h) * CM)
        return np.where(o.is_arm(P), 9, d)
    return fn


def patches(o, c, n=5, mats=("cotton #8a7a5c", "cotton #6d6a58", "cotton #a08a62"), size=(3.5, 6), seed=0, z=(6, 10)):
    """sewn-on patches of other cloth, with big stitches"""
    r = np.random.default_rng(seed)
    ang = round_(o)
    for i in range(n):
        a, h, w, t = r.uniform(-180, 180), r.uniform(*[Z(q) for q in z]), r.uniform(*size), r.uniform(-.3, .3)

        def fn(P, a=a, h=h, w=w, t=t):
            u, v = np.radians((ang(P) - a + 180) % 360 - 180) * 1.25 / CM, (P[:, 2] - h) / CM
            u, v = u * np.cos(t) - v * np.sin(t), u * np.sin(t) + v * np.cos(t)
            return np.where(o.is_arm(P), 9, (np.maximum(np.abs(u) / w, np.abs(v) / (w * 1.2)) - 1) * w * CM)
        if (fn(c.part.at["base"]) < 0).sum() > 12:
            d = lap(o, c, fn, None, .02, .12, mats[i % len(mats)], label="patches")
            for P, N, cl in d.edges("lap", n=.12)[:1]:
                stitches(o, P, N, "linen #d8cdb4")


def stitches(o, P, N, mat="linen #d8cdb4", every=.9, long=.55, r=.06, lift=.16, label="stitches"):
    """a row of hand stitches along points P with normals N"""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    q = []
    for x in np.arange(.2, s[-1] / CM - long, every) * CM:
        a, b = (np.array([np.interp(y, s, P[:, k] + N[:, k] * lift * CM) for k in range(3)]) for y in (x, x + long * CM))
        q.append(tube([a, (a + b) / 2 + N[min(np.searchsorted(s, x), len(N) - 1)] * r * CM, b], r * CM, 4, mat))
    if q:
        o.layer(o.weights(join(q), smooth=0), label, None, False, grow=False)


def bind(o, c, border=None, width=1.6, edges=("hem", "cuff", "neck", "lap"), hem=True):
    """border along the edges of a garment: a material, or None: a plain turned hem of the same cloth"""
    for e in edges:
        if e in c.cuts:
            o.trim(c, e, border or c.part.mats[0], width, inset=0, thick=.1 if border else .06, lift=.03)


def bow(o, at, length=9, w=.9, mat=WHITE, loop=2.6, seed=0, label="ties"):
    """a tied pair of cloth ribbons at a point on the clothes: small knot, one loop, two hanging ends"""
    r = np.random.default_rng(seed)
    q = [ball(.75, mat, 10, (.6, 1, .8)).move(.35, 0, 0)]
    for s in (1, -1):
        l = length * r.uniform(.8, 1.1)
        t = np.linspace(0, 1, 14)
        P = np.stack([.35 + .5 * np.sin(t * 3 + r.uniform(0, 6)) * t, s * (.5 + (1.6 + r.uniform(0, 1.2)) * t ** .7) + .35 * np.sin(t * 6 + r.uniform(0, 6)) * t, -l * t], 1)
        a = np.linspace(.2, 2.9, 14) * s
        O = np.stack([.4 + .5 * np.sin(np.abs(a)), s * loop * .95 * np.sin(np.abs(a)) ** .8 * .9, -loop * .55 * (1 - np.cos(a)) * .8 + .2], 1)
        for R in (P, O):
            T = np.gradient(R, axis=0)
            S = np.cross((1.0, 0, 0), T)
            S /= np.linalg.norm(S, axis=1, keepdims=True)
            ww = w / 2 * np.clip(.55 + 2 * np.linspace(0, 1, 14), 0, 1)[:, None]
            n = np.cross(T, S)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            n *= np.where(n[:, :1] < 0, -1, 1)
            g = grid(np.stack([R - S * ww, R + n * .05 + S * 0, R + S * ww], 1), mat=mat)
            q.append((g if g.normals()[:, 0].sum() > 0 else g.flip()).solid(.08))
    return o.put(join(q).scale(CM), at=at, label=label, lift=.05, upright=.8)[0]


# ================================================================ skirts and coats
def figure_out(o):
    """front, back and half width of the trunk with its clothes, without points of cuffs and hands that hang beside the hips"""
    xf, xb, yw = (o.g[:, k].copy() for k in range(3))
    v = o.b.part.v
    bare = np.array([np.abs(v[(np.abs(v[:, 2] - z) < .1) & (o.b.arm(v) < .5), 1]).max(initial=0) for z in o.zz])
    bare = np.maximum.accumulate(np.where(o.zz < 8.2, bare, 0)[::-1])[::-1]
    return xf, xb, np.where(o.zz < 8.2, np.minimum(yw, np.maximum(bare, 1.2) + .45), yw)


def pleats(o, mat=WHITE, waist="waist", hem="knee", number=18, flare=16, depth=3.2, gather=4, points=None, arc=None, over=.5, swing=.5, ragged=0.0, ease=.6, rows=32, per=20, box=2.2, seed=0, label="skirt", fabric=None, thick=None, cover=True, stiff=0.0,
           wear=True):
    """the full skirt of jama and angarkha, gathered into a waist seam: small gathers at the waist run together into larger and larger folds. number = folds at the hem, gather = small folds at the waist for each of them (4 or 2, 1 = stitched pleats),
    flare = cm it stands out at the hem, depth of the folds in cm; points = (number, cm): hanging corners of the chakdar jama; arc = (from, to) angles for an open front; ragged: cm of torn hem; stiff 0..1: regular pressed pleats"""
    zw, zh = Z(waist), Z(hem)
    z_ = o.zz
    xf, xb, yw = figure_out(o)
    i = np.nonzero(z_ < 6.75)[0][::-1]
    for q, s in ((xf, 1), (xb, -1), (yw, 1)):                   # hangs straight down from the hips
        q[i] = np.maximum.accumulate(q[i] * s) * s
    e_ = lin(z_, [(zh, ease + .6), (6.75, ease + .4), (zw, ease)]) * CM
    k7 = np.ones(7) / 7
    xf, xb, yw = (np.convolve(np.pad(q, 3, "edge"), k7, "valid") for q in (xf + e_, xb - e_, yw + e_))
    r = np.random.default_rng(seed)
    vary = .5 * (1 - stiff)
    a0, a1 = np.radians(arc or (-180, 180))
    m = number * per + (1 if arc else 0)
    n3 = number * gather
    w = r.uniform(1 - vary, 1 + vary, n3) * np.repeat(r.uniform(1 - vary, 1 + vary, number), gather)
    e = np.concatenate([[0], np.cumsum(w)]) / w.sum()           # borders of the smallest gathers
    x = np.arange(m) / (number * per) * n3
    a = a0 + np.interp(x, np.arange(n3 + 1), e) * (a1 - a0)
    t = np.linspace(0, 1, rows)[:, None] ** 1.05
    T = t * (zw - zh) / 3.4                                     # so that short and long skirts fold alike
    A, H, S = np.repeat(a[None], rows, 0), 0, 0
    lv, g_ = [], gather
    while g_ > 1:
        lv.append(g_)
        g_ //= 2
    lv = [1] + lv[::-1]                                         # hem .. waist
    for j, q in enumerate(lv):
        n = number * q
        p = x * q / gather
        i = np.minimum(p.astype(int), n - 1)
        u = p - i
        wi = (e[(i + 1) * gather // q] - e[i * gather // q]) * (a1 - a0)
        rnd = lambda s, f=1.0, i=i: noise2(T * 1.6 * f + i * 3.71, i * 7.13 + 0 * T, seed + s + 10 * j)
        if j == 0:
            A = A + wi[None] * swing * (1 - stiff) * rnd(1) * np.clip(T * 2, 0, 1)
            on = step(T, .10, .62) if len(lv) > 1 else step(T, -.2, .4)
        elif j == len(lv) - 1:
            on = 1 - step(T, .02, .45)
        else:
            on = step(T, .0, .22) * (1 - .8 * step(T, .3, 1.0))
        d = depth * CM / q ** .85 * on * (1 + (1 - stiff) * (np.clip(-.1 + .75 * rnd(2), -.8, .7)))
        ph = 2 * np.pi * u[None]
        H = H + d * ((.5 - .5 * np.cos(ph)) ** (.8 if j == 0 else 1) - .12)
        S = S - over * d * np.sin(2 * ph) * .8
    zend = zh + 0 * a
    if points:
        zend = zend - points[1] * CM * np.clip(1 - np.abs(((a / (2 * np.pi) * points[0] + .5) % 1) - .5) * 3, 0, 1) ** 1.2
    if ragged:
        zend = zend + ragged * CM * np.clip(noise2(x * 1.6 / gather, 0, seed + 5) + .6 * noise2(x * 5 / gather, 0, seed + 6), 0, 1.5)
    i = np.minimum((x / gather).astype(int), number - 1)
    zend = zend + .5 * CM * np.interp(x / gather, np.arange(number + 1), r.uniform(-1, 1, number + 1) * (np.arange(number + 1) % number > 0))
    z = zw + (zend[None] - zw) * t
    f = lambda q: np.interp(z.ravel(), z_, q).reshape(z.shape)
    c, h, y = (f(xf) + f(xb)) / 2, (f(xf) - f(xb)) / 2, f(yw)
    R = ((np.abs(np.cos(A)) / h) ** box + (np.abs(np.sin(A)) / y) ** box) ** (-1 / box)
    out, tan = np.stack([np.cos(A), np.sin(A), 0 * A], -1), np.stack([-np.sin(A), np.cos(A), 0 * A], -1)
    sway = 1 + .22 * (1 - stiff) * (noise2(np.cos(a) * 1.3 + 3, np.sin(a) * 1.3 + 5, seed + 8) + .5 * noise2(np.cos(a) * 3 + 3, np.sin(a) * 3 + 5, seed + 9))
    base = np.stack([c, 0 * c, z], -1) + out * (R + flare * CM * sway * t ** (1.0 + .25 * (1 - stiff)))[..., None]
    V = base + out * H[..., None] + tan * S[..., None]
    g = grid(V[::-1], wrap=not arc, mat=mat)
    g = g if (g.normals() * out[::-1].reshape(-1, 3)).sum() > 0 else g.flip()
    g.at["base"] = base[::-1].reshape(-1, 3)
    g.at["skirt"] = np.ones(len(g.v))
    nb = neighbours(g)
    for k_ in (3, 1):                                           # clear of the body, without bumps
        q = o.core.out(g.v, .25 * CM) - g.v
        q *= np.minimum(1, .5 / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9))
        g.v = g.v + np.maximum(1, np.linalg.norm(q, axis=1, keepdims=True) * 0 + 1) * spread(nb, q, k_) * 1.4
    fabric = fabric or (mat.split()[0] if mat.split()[0] in FABRIC else "cotton")
    lo = np.interp(np.linspace(-np.pi, np.pi, 361), a, zend) if not arc else None
    hm = (lambda P: zh - P[:, 2]) if not points and not ragged else (lambda P: np.interp(np.arctan2(P[:, 1], P[:, 0] - .3), np.linspace(-np.pi, np.pi, 361), lo) - P[:, 2])
    k = Cloth(g, dict(waist=lambda P: P[:, 2] - zw, hem=hm), dict(mid=lambda z: z * 0 + .3, R=1.3))
    k.fabric, k.thick, k.label = fabric, (FABRIC[fabric][4] if thick is None else thick) * CM, label
    if wear:
        put_on(o, k, cover, 1.0)
    return k


def trunk_coat(o, mat, label="coat", waist=7.85, ease=(1.2, 1.0, 1.6), neck=(7.6, 9), sleeve=.99, arm=(2.0, 1.4, .8), churi=.56, ring=(2.3, 1.0), k=1.3, long=1.08, seed=0, **kw):
    """the close upper part of the Indian coats, with long sleeves pushed into rings (churi = share of the arm where they begin; None: plain sleeve)"""
    c = o.top(label, mat, hem=waist, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=0, arm=arm, full=(1.05, 1.07, 1.03), slack=(1.0, long), sleeve=sleeve, neck=neck, pins=("neck", "cuff", "hem") if sleeve else ("neck", "armhole", "hem"), wear=False, **kw)
    rumple(o, c, k, churi if sleeve and sleeve > .7 else None, ring, belt=8.1, seed=seed)
    put_on(o, c)
    return c


def crossing(o, c, side=-1, depth=9, edge=None, width=1.1, ties=3, tie_mat=None, end=8.0, seed=0, length=10):
    """the crossed front of a jama: its upper layer runs from the neck to the armpit on the tying side (-1 his right, as Muslims wore it; 1 his left, as Hindus did) and is tied there"""
    s = side
    zb = 10.75 - depth * CM
    d = lap(o, c, seam(o, [(-44 * s, 10.95), (-26 * s, 10.62), (0, zb), (38 * s, 9.52), (74 * s, 9.02), (80 * s, end)], side=s), 7)
    if edge:
        o.trim(d, "lap", edge, width, inset=0, thick=.1)
        o.trim(c, "neck", edge, width, inset=0, thick=.1)
    else:
        bind(o, d, None, 1.2, ("lap",))
        bind(o, c, None, 1.2, ("neck",))
    for i, z in enumerate(np.linspace(9.0, 8.35, ties)):
        P, N = o.spot(74 * s - 4 * s * i, z)
        bow(o, P, length, 1.0, tie_mat or edge or c.part.mats[0], seed=seed + i)
    return d


def jama(o, mat=WHITE, hem="calf", tie="right", edge=None, pleat=18, flare=15, depth=3.2, points=None, sleeve=1.0, churi=.56, ties=3, border=None, waist="waist", seed=0, k=1.0, label="jama", ragged=0.0, **kw):
    """the Mughal court and soldier's coat: crossed over the chest and tied under one arm (right: Muslim, left: Hindu), tight long sleeves in rings, full gathered skirt.
    hem: knee (1560-1600), calf (1620-1700), ankle (after 1700); points=(4, 16) the chakdar jama of Akbar's time; edge: piping, border: along the hem. Returns (upper part, skirt)"""
    c = trunk_coat(o, mat, label, sleeve=sleeve, churi=churi, seed=seed, k=k, **kw)
    s = pleats(o, mat, waist, hem, pleat, flare, depth, points=points, seed=seed + 1, label=label, ragged=ragged)
    crossing(o, c, 1 if tie == "left" else -1, edge=edge, ties=ties, seed=seed)
    bind(o, s, border, 2.5 if border else 1.6, ("hem",))
    if sleeve:
        bind(o, c, border or edge, 1.4, ("cuff",))
    return c, s


def angarkha(o, mat=WHITE, hem="calf", tie="left", edge=None, parda=None, opening=(0, 10.05, 10.5, 11.5), width=1.2, pleat=18, flare=14, depth=3.0, sleeve=1.0, churi=.56, border=None, waist=8.25, seed=0, k=1.0, label="angarkha", ragged=0.0, ties=True, skirt=True, **kw):
    """the coat of the 18th and 19th century (Peshwa, Lucknow, Delhi): a round opening on the chest, filled with an inner panel (parda = its material), closed with bows, high waist, gathered skirt.
    opening = (angle, height, half width, half height in cm); hem "thigh" .. "ankle"; edge: piping, border: hem and cuffs. skirt=False: only the upper part, to the height in waist. Returns (upper part, skirt)"""
    sd = 1 if tie == "left" else -1
    a, z, w, h = opening
    hole = region(o, (a, z, w, h))
    low_ = kw.pop("low", waist)
    hz = waist if skirt else Z(low_)
    c = trunk_coat(o, mat, label, waist=hz - (.2 if skirt else 0), sleeve=sleeve, churi=churi, seed=seed, k=k, neck=kw.pop("neck", (8.4, 1.5)), **({"areas": [(hole, parda)]} if parda else {}), **kw)
    d = lap(o, c, lambda P: -hole(P), 6)
    low = Z(z) - h * CM * .82
    x = a + sd * 22
    e = lap(o, c, seam(o, [(x, low), (x + sd * 4, hz - .4)], side=-sd), 4)
    for q in (d, e):
        o.trim(q, "lap", edge or mat, width, inset=0, thick=.1)
    if edge:
        o.trim(c, "neck", edge, width, inset=0, thick=.1)
    if ties:
        for i, (b, y) in enumerate(((x, low + .05), (x + sd * 3, hz + .18), (-sd * 24, 10.62))):
            bow(o, o.spot(b, y)[0], 8, 1.0, edge or mat, seed=seed + i)
    s = pleats(o, mat, waist, hem, pleat, flare, depth, seed=seed + 1, label=label, ragged=ragged) if skirt else None
    if s:
        bind(o, s, border, 2.5 if border else 1.6, ("hem",))
    if sleeve:
        bind(o, c, border or edge, 1.4, ("cuff",))
    return c, s


# ================================================================ things wound and hung
def girdle(o, mat="cotton #8a2a22", z="waist", height=11, folds_=6, depth=.8, tilt=1.0, seed=0, label="sash", lift=.12, n=132, slant=1.0):
    """kamarband: a long cloth wound several times round the waist, with creases that run slightly crosswise; tilt: cm lower in front. Returns the Part"""
    a = np.linspace(-180, 180, n, endpoint=False)
    m = folds_ * 8 + 1
    u = np.linspace(-.5, .5, m)
    r = np.radians(a)
    c1, s1 = np.cos(r), np.sin(r)
    h = height * (1 + .10 * noise2(c1 * 1.2, s1 * 1.2, seed) + .05 * s1)[:, None] * CM
    zz = Z(z) - (c1 * tilt * CM * .5)[:, None] + u[None] * h
    P, _ = o.spot(np.repeat(a[:, None], m, 1), zz)
    for j in range(m):
        H = hull2(P[:, j, :2])
        P[:, j, :2] = P[:, j, :2] * .15 + H * .85
    R = P[:, :, :2] - np.array([.35, 0])
    R /= np.linalg.norm(R, axis=2, keepdims=True)
    N = np.concatenate([R, np.zeros(R.shape[:2] + (1,))], 2)
    rr = np.random.default_rng(seed + 3)
    v = u[None] * folds_
    H = 0
    for i, (sl, f, am) in enumerate(((.9 * slant, 1.0, .75), (-1.3 * slant, 1.55, .45), (.4 * slant, 2.6, .22))):
        q = v * f + sl * np.sin(r * rr.integers(1, 3) + rr.uniform(0, 6))[:, None] * folds_ / 6 * 1.4
        H = H + am * folds(q, (c1[:, None] * 1.1 + i * 7, s1[:, None] * 1.1), seed + i, 1.7 - .2 * i, .7, .7, lean=.5)
    e = np.clip((.5 - np.abs(u)) * 9, 0, 1)[None] ** .6
    V = P + N * ((lift + depth * (.15 + H) * e) * CM)[..., None]
    g = grid(V.transpose(1, 0, 2), wrap=True, mat=mat)
    g = g if (g.normals() * N.transpose(1, 0, 2).reshape(-1, 3)).sum() > 0 else g.flip()
    g = o.weights(g, smooth=4)
    o.layer(g, label, None, False, grow=True)
    return g


def tail(o, angle, z, length=40, width=11, mat="silk #8a2a22", end=None, end_len=13, n=4, depth=1.0, grow=1.25, fringe=0.0, sway=0.0, lift=.3, slant=0.0, seed=0, label="sash", rows=None, stripes=(), edge=None, zig=0.0, thick=.12, stiff=.4):
    """a cloth end hanging down from (angle, z) in n standing folds: patka and turban ends, dhoti fronts, scarves. end: material of its last end_len cm (the flowered border of a patka); stripes = [(cm from the end, cm wide, material)]; edge: material of the side borders;
    grow: how much wider it is below; sway: cm sideways; slant: cm one lower corner hangs deeper; zig: cm of steps along the lower edge (stacked pleats); fringe: cm"""
    k, m = rows or max(12, int(length / 1.3)), n * 9 + 1
    t, u = np.linspace(0, 1, k), np.linspace(0, 1, m)
    c = np.array([.35, 0])
    an = np.radians(angle)
    out, side = np.array([np.cos(an), np.sin(an)]), np.array([-np.sin(an), np.cos(an)])
    w = width * CM * (1 + (grow - 1) * t ** .8)
    off = (u - .5)[None] * w[:, None] + (sway * CM * t ** 1.4 + .5 * CM * t * noise2(t * 2.5, 0, seed))[:, None]
    ph = u[None] * n + .16 * noise2(t[:, None] * 2.2, u[None] * 2, seed + 1) * np.clip(t * 4, 0, 1)[:, None]
    i = np.clip(np.floor(ph), 0, n - 1)
    x = ph - i
    hem = length * (1 + 0 * u) + slant * (u - .5) * 2 + zig * (np.abs(((u * n) % 1) - .5) * 2 - .5) + .8 * noise2(u * 3, 0, seed + 2)
    zz = Z(z) - t[:, None] * hem[None] * CM
    tree = o.core.tree
    R = np.full((k, m), -9.0)
    for a in range(k):
        for b in range(m):
            q = np.array([*(c + side * off[a, b]), zz[a, b]])
            hh = tree.ray_cast(q + np.array([*(out * 5), 0]), (-out[0], -out[1], 0), 5)
            R[a, b] = 5 - hh[3] if hh[0] is not None else -9
    r = np.maximum(R, R.max(1, keepdims=True) - .4 - .5 * (1 - stiff))
    for a in range(1, k):
        r[a] = np.maximum(r[a], r[a - 1] - .03)
    for _ in range(4):
        r[1:-1] = r[1:-1] * .5 + (r[:-2] + r[2:]) * .25
        r = np.maximum(r, np.where(R > -5, R, r))
    size = np.clip(.7 + .6 * noise2(t[:, None] * 1.4 + i * 3.7, i * 5.1, seed + 3), .2, 1.4)
    f = np.clip(np.sin(np.pi * x), 0, 1) ** 1.3 * size
    off = off - .22 * w[:, None] / n * np.sin(2 * np.pi * x) * size
    r = r + (lift + depth * (.35 + .65 * np.clip(t * 3, 0, 1))[:, None] * f + (.6 * t * (1 + noise2(t * 3, 5, seed + 4)))[:, None]) * CM
    V = np.concatenate([c[None, None] + out[None, None] * r[..., None] + side[None, None] * off[..., None], zz[..., None]], 2)
    N = np.array([*out, 0])
    g = grid(V, mat=mat)
    L = np.linalg.norm(np.diff(V[:, m // 2], axis=0), axis=1).sum()
    W = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(V, axis=1), axis=2).mean(0))])
    if (g.normals() @ N).sum() < 0:
        g = g.flip()
    d = np.repeat((1 - (t[1:] + t[:-1]) / 2) * length, m - 1)
    uc = np.tile((u[1:] + u[:-1]) / 2, k - 1)
    if edge:
        g = g.mat(edge, (uc < .07) | (uc > .93))
    if end:
        g = g.mat(end, d < end_len)
    for a, b, q in stripes:
        g = g.mat(q, (d > a) & (d < a + b))
    q = [thicken(g, thick * CM, 0)]
    if fringe:
        q.append(o.fringe(V[-1], fringe, end or mat, N, seed=seed))
    q = o.weights(join(q), smooth=6)
    o.layer(q, label, None, False, grow=False)
    return q


def patka(o, mat="silk #a33a24 rough=.62", ends=None, length=46, width=9, z="waist", height=8, at=(4, -7), knot=True, under=None, fringe=2.5, stripes=None, seed=0, tilt=1.5, **kw):
    """the Mughal sash: under = a broad plain kamarband below it, then the narrow patka with two patterned ends hanging in front (ends = their material). at: angles of the two ends"""
    if under:
        girdle(o, under, z, height + 7, 8, .8, tilt, seed + 5)
    g = girdle(o, mat, z, height, 4, .6, tilt, seed)
    ends = ends or mat
    zz = Z(z) - (height * .30 + tilt * .5) * CM
    st = stripes if stripes is not None else ((14, .8, "silk #d8b25a"), (0, .8, "silk #d8b25a")) if ends != mat else ()
    for i, a in enumerate(at):
        tail(o, a, zz + (.0 if i else .1), length * (1 - .12 * i), width, mat, ends, 14, 2, .7, 1.12, fringe, sway=(2, -3)[i % 2], seed=seed + i, stripes=st, **kw)
    if knot:
        o.knot(sum(at) / len(at), zz + .06, 6, mat, seed=seed)
    return g


def cummerbund(o, mat="cotton #8a2a22", height=13, end=None, side=70, length=30, width=12, fringe=5, seed=0, n=7, tilt=1.0, **kw):
    """broad waist cloth of soldiers and riders; its fringed end hangs at the angle side (None: tucked in)"""
    g = girdle(o, mat, "waist", height, n, .8, tilt, seed)
    if side is not None:
        tail(o, side, Z("waist") - height * .3 * CM, length, width, mat, end, 9, 4, 1.0, 1.2, fringe, seed=seed, **kw)
    return g


def swag(o, P, width=14, n=5, depth=1.0, mat=WHITE, taper=None, lift=.25, closed=False, seed=0, hug=.8, label="shawl", tight=10, thick=.13, edge=None, end=None, end_len=12, soft=1.6, gather=1.0, shape=None):
    """a wide cloth laid in lengthwise folds along points near the body: shawls, sari ends, bandoliers of cloth. taper = [(share, factor of the width), ...]; gather: more = narrower folds bunched up; edge / end: borders. Returns (Part, points, normals)"""
    Q, N, T, S = o.lineup(P, lift, closed, tight=tight, shape=shape)
    m = n * 8 + 1
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]) / CM
    u = np.linspace(-.5, .5, m)
    W = width * CM * (np.ones(len(Q)) if taper is None else np.interp(s / s[-1], *zip(*taper)))
    V = Q[:, None] + S[:, None] * (u[None] * W[:, None])[..., None]
    sh = shape or o.env
    for _ in range(2):
        c, nn, d = sh.near(V.reshape(-1, 3))
        d = d.reshape(V.shape[:2])
        go = np.where(d < lift * CM, lift * CM - d, -hug * np.clip(d - lift * CM, 0, 4 * CM))
        go = np.where(np.abs(d) > 1.5, 0, go)
        V = V + (nn.reshape(V.shape) * go[..., None])
        for _ in range(2):
            V[:, 1:-1] = V[:, 1:-1] * .6 + (V[:, :-2] + V[:, 2:]) * .2
            V[1:-1] = V[1:-1] * .6 + (V[:-2] + V[2:]) * .2
    g = grid(V, mat=mat, wrap_rows=closed)
    M = g.normals().reshape(V.shape)
    if (M * N[:, None]).sum() < 0:
        g, M = g.flip(), -M
    if closed:
        U = np.cos(s / s[-1] * 2 * np.pi) * s[-1] / 90, np.sin(s / s[-1] * 2 * np.pi) * s[-1] / 90
    else:
        U = s / 22, 0 * s
    v = u[None] * n + .35 * noise2(U[0] * 1.5, U[1] * 1.5 + 3, seed)[:, None]
    H = folds(v, (U[0][:, None], U[1][:, None]), seed, soft, .5, .5, lean=.5) + .4 * folds(v * 1.9 + .3, (U[0][:, None] * 1.4, U[1][:, None] + 4), seed + 4, soft, .8, .5)
    e = np.clip((.5 - np.abs(u)) * 10, .25, 1)[None]
    V = V + M * (H * depth * CM * e)[..., None]
    q = Part(V.reshape(-1, 3), lv=g.lv, fs=g.fs, uv=g.uv, mi=g.mi, mats=g.mats)
    d = np.repeat(s[-1] - (s[1:] + s[:-1]) / 2, m - 1) if not closed else None
    uc = np.tile(np.arange(m - 1) / (m - 2), len(Q) - (0 if closed else 1))
    if edge:
        q = q.mat(edge, (uc < .06) | (uc > .94))
    if end and not closed:
        q = q.mat(end, (d < end_len) | (d > s[-1] - end_len))
    top = q.copy()
    q = o.weights(thicken(q, thick * CM, 3), smooth=4)
    top.w = o.weights(top, smooth=4).w
    o.layer(q, label, None, False, grow=top)
    return q, Q, N


# ================================================================ dhoti, lungi, trousers
def fan_folds(o, c, amp=1.0, seed=0, hang=0.0, high=7.95, small=.4, pull=1.0, rays=.17, sag=.10):
    """long folds of a cloth that is wound round hips and thighs and tucked in at the middle of front and back: they spread like a fan from the front tuck down over the thigh, and from the tuck behind, and meet on the outside.
    amp: depth in cm; high: height of the tucks; rays: angle between two folds (radians); sag: how much they bend down; pull: folds that run together in the crotch; hang: cm of steep folds on the lower legs"""
    p = c.part
    B = p.at["base"]
    x, y, z = B[:, 0], np.abs(B[:, 1]), B[:, 2]
    sd = np.where(B[:, 1] < 0, 1.0, 0.0)
    t, a, r = o.limb_place(B, "leg")
    m = np.interp(z, o.zz, (o.g[:, 0] + o.g[:, 1]) / 2)
    ph = np.degrees(np.arctan2(y, x - m))
    leg = step(z, 6.7, 5.7)
    ph = np.radians(ph * (1 - leg) + np.clip(45 + .75 * a, 0, 180) * leg)
    inner = leg * step(a, -35, -95)
    Y = high - z
    d = 0
    for fb, X in ((0, ph * 1.3), (1, (np.pi - ph) * 1.3)):      # from the front tuck, from the back tuck
        q, th = np.hypot(X, Y), np.arctan2(X, Y - sag * X * X)
        on = (step(X, 2.9, 2.0) if not fb else step(X, 2.0, 1.1)) * step(q, .25, 1.3) * step(Y, .15, .8) * (1 - .55 * step(q, 3.2, 5.2)) * (1 - step(th, 1.45, 1.75))
        for w, k, f in ((rays, 1.0, 0), (rays * .42, small, 5)):
            d = d + on * k * np.clip(q * w / .32, 0, 1.15) * folds(th / w + .3 * np.sin(q * .9 + sd * 2 + f) + sd * .37, (q * .30 + sd * 9.3 + fb * 4, 0 * q), seed + 1 + f + fb, 2.3 if not f else 1.8, .55, .35, lean=.6)
    d = d * (1 - inner)
    if pull:                                                    # cloth drawn through between the legs
        q, th = np.hypot(z - 6.25, y), np.arctan2(y, 6.25 - z)
        fb = step(x - m, .2, -.2)
        d = d * (1 - .7 * pull * step(q, 1.1, .4)) + pull * .7 * step(q, .12, .45) * step(q, 1.6, .7) * folds(th / .34 + sd * .3, (q * .4 + sd * 5.1, fb * 2.3), seed + 11, 2.2, .5, .2)
    if hang:
        n = 8
        d = d * (1 - .75 * step(t, .42, .62)) + hang / amp * step(t, .38, .6) * folds(n * np.radians(a) / (2 * np.pi) + .5 * t + sd * .4, (t * 1.2 + sd * 9, 0 * t), seed + 9, 1.7, .5, .45, n=n, lean=.5)
    p.v = o.env.out(p.v + p.normals() * (d * amp * CM)[:, None], .1 * CM)
    c._t = None
    return c


DHOTI = dict(fighting=dict(length=.46, crotch=6, ease={0: 3.0, .12: 5.0, .28: 5.0, .46: 2.4}, front="through", slant=.09),
             short=dict(length=.57, crotch=9, ease={0: 3.0, .14: 5.5, .35: 5.5, .57: 3.6}, front=26, slant=.10),
             soldier=dict(length=.66, crotch=9, ease={0: 2.8, .14: 5.0, .40: 5.0, .66: 3.2}, front=30, slant=.07),
             maratha=dict(length=.72, crotch=8, ease={0: 2.6, .14: 4.8, .35: 4.2, .55: 2.4, .72: 1.4}, front="through", slant=.05),
             long=dict(length=.86, crotch=11, ease={0: 2.8, .15: 5.5, .5: 5.5, .86: 4.2}, front=56, slant=.07, hang=1.6),
             bengali=dict(length=.93, crotch=9, ease={0: 2.6, .15: 4.6, .6: 4.6, .93: 3.4}, front=72, slant=.06, hang=1.5, fan=1.9))


def dhoti(o, style="short", mat=WHITE, border=None, width=2.2, length=None, front=None, amp=1.5, seed=0, label="dhoti", waist=8.0, under=None, roll=True, **over):
    """the uncut cloth wound round hips and legs and tucked in at the back. style: fighting (above the knee, pleats drawn through between the legs: wrestlers, lathials, rowers), short (to the knee, pleats hanging in front: villagers, runners),
    soldier (below the knee: sepoys of 1857), maratha (tight to the calf), long (to the shin), bengali (to the ankle with a long pleated front). border: colour of the woven edge; front: cm the pleats hang, "through" or None;
    under: height of the hem of the coat worn over it (nothing thick is made above it); roll: the cloth rolled over at the waist"""
    q = {**DHOTI[style], **over}
    n = length or q["length"]
    ease = {(k if k < .13 else k * n / q["length"]): v for k, v in q["ease"].items()}
    c = o.legs(label, mat, waist=waist, length=min(n + .05, .99), ease=ease, crotch=q["crotch"], full=(1.12, 1.30), slack=1.08, pins=("waist",), wear=False, seat=3.0 if not under else 1.8)
    fan_folds(o, c, amp, seed, hang=q.get("hang", 0))
    A = o.leg_axis()
    L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])

    def ends(P):                                                # the edge climbs round the outside to the back, where the cloth is tucked in
        t, a, r = o.limb_place(P, "leg")
        a = np.radians(a)
        return np.where(P[:, 2] < 5.6, (t - n + q["slant"] * (.5 - .5 * np.cos(a - 2.3)) ** 1.5 + .012 * np.sin(3 * a + np.where(P[:, 1] > 0, 0, 2))) * L, -1)
    p = clip(c.part, ends(c.part.at["base"]))
    c.part, c._t = crisp(p), None
    c.cuts["ends"] = ends
    woven(c, border, width, ("ends",))
    put_on(o, c)
    for s in (1, -1):                                           # the outer turn of the cloth: its edge runs from the front over the thigh to the outside
        def edge(P, s=s):
            t, a, r = o.limb_place(P, "leg")
            f = (t * L - n * L * (.10 + .92 * np.clip((a + 40) / 150, 0, 1) ** .9)) * .8
            f = np.where(f < 0, f - .9 * np.maximum(step(a, 74, 108), step(P[:, 2], 6.25, 6.8)) * step(-f, 0, .35), f)       # sinks into the lower layer before it ends
            return np.where((P[:, 1] * s > .02) & (P[:, 2] < 6.9) & (a > -75) & (a < 118), f, 9)
        lap(o, c, edge, 8, .42, label=label, border=border, width=width)
    f = q["front"] if front is None else front
    top = waist if under is None else Z(under) + .35
    if f == "through":
        pts = [o.spot(0, h)[0] for h in (7.98, 7.4, 6.8, 6.4)] + [np.array([.30, 0, 6.02 - q["crotch"] * CM * .55]), np.array([-.35, 0, 6.05 - q["crotch"] * CM * .4])] + [o.spot(180, h)[0] for h in (6.6, 7.2, 7.95)]
        swag(o, pts, 10, 5, 1.0, mat, taper=[(0, 1.1), (.3, .8), (.5, .45), (.62, .42), (1, .8)], label=label, seed=seed + 3, tight=5, hug=.4, edge=border)
    elif f:
        tail(o, 0, top - .02, f - (waist - top) / CM, 8, mat, n=5, depth=2.0, grow=q.get("fan", 1.35), edge=border, zig=2.5, seed=seed, label=label, slant=3 if style == "bengali" else 0, sway=2 if style == "bengali" else 0)
        if under is None:
            pts = [o.spot(180, h)[0] for h in (7.95, 7.3, 6.7, 6.3)]
            swag(o, pts, 7, 4, .8, mat, taper=[(0, 1), (1, .5)], label=label, seed=seed + 4, tight=4, hug=.4)
    if roll and under is None:
        girdle(o, mat, waist - .06, 4.5, 3, .55, 1.0, seed + 6, label=label)
    return c


def langot(o, mat="cotton #b0432a", flap=16, seed=0, label="langot"):
    """loincloth of wrestlers, rowers and hill men: a tight strip between the legs, tied at the waist, with a short flap in front (cm; 0: none)"""
    def slit(P):
        z = P[:, 2]
        w = np.interp(z, [5.8, 6.2, 6.9, 7.6, 7.9], [.42, .50, .85, 1.6, 3])
        return np.where((np.abs(P[:, 1]) > w), np.abs(P[:, 1]) - w, -1)
    c = o.tight(label, mat, "trunk", z=(5.6, 7.95), thick=.35, sag=.25, slits=dict(leg=lambda P: np.maximum(slit(P), 5.75 - P[:, 2])))
    bind(o, c, None, .8, ("leg",))
    girdle(o, mat, 7.9, 4.5, 3, .7, 1.5, seed, label=label)
    if flap:
        tail(o, 0, 7.85, flap, 12, mat, n=3, depth=1.0, grow=1.1, seed=seed, label=label)
    return c


def lungi(o, mat="cotton #46607a", hem="shin", border=None, tucked=False, seed=0, label="lungi", **kw):
    """checked or plain cloth tube knotted at the navel. tucked=True: folded up to above the knees, as worn for work and fighting"""
    k = pleats(o, mat, 7.9, "knee" if tucked and hem == "shin" else hem, 11, 4.5, 2.0, 2, seed=seed, label=label, ease=.8, over=.3, **kw)
    if tucked:                                                  # the upper layer
        pleats(o, mat, 7.95, 5.0, 11, 4.0, 1.8, 2, seed=seed + 4, label=label, ease=1.0, over=.3)
    bind(o, k, border, 1.6, ("hem",))
    tail(o, 3, 7.95, 26, 9, mat, n=4, depth=1.8, grow=1.5, seed=seed, label=label, edge=border)
    girdle(o, mat, 7.93, 4, 3, .7, 1.0, seed, label=label)
    o.knot(4, 7.9, 6, mat, label=label)
    return k


def churidar(o, mat="cotton #d9d0bc", t=.30, seed=0, ring=(2.3, 1.0), k=1.0, label="churidar", full=False):
    """tight trousers with many rings above the ankle, worn below jama and angarkha; only the part below the skirt is made (from the share t of the leg), full=True: the whole garment"""
    c = o.legs(label, mat, waist=8.0, length=.99, ease={0: 1.8, .25: 1.6, .45: 1.0, .6: .7, .99: .45}, full=(1.04, 1.06), slack=1.03, wear=False)
    if not full:
        A = o.leg_axis()
        c.part = clip(c.part, np.where(c.part.at["base"][:, 2] < 6.3, (t - o.limb_place(c.part.at["base"], "leg")[0]), 1.0))
    rumple(o, c, k, .60, ring, seed=seed, knee=1.0, drag=.7)
    put_on(o, c)
    bind(o, c, None, .9, ("ends",))
    return c


def shalwar(o, mat=WHITE, wide=9, length=.96, cuff=4, border=None, seed=0, label="shalwar", crotch=12, **kw):
    """wide trousers gathered at the ankle; wide = looseness in cm at the knee (Punjabi 6, Pathan 9-12)"""
    c = o.legs(label, mat, waist=8.05, length=length, ease={0: 3, .2: wide * .75, .5: wide, .8: wide * .9, length - .05: wide * .55, length: 1.2}, crotch=crotch, full=(1.12, 1.2), slack=1.08, wear=False, **kw)
    B = c.part.at["base"]
    t, a, r = o.limb_place(B, "leg")
    sd = np.where(B[:, 1] < 0, 1.0, 0.0)
    a = np.radians(a)
    d = folds(12 * a / (2 * np.pi) + .5 * np.sin(t * 5 + sd), (t * 2.4 + sd * 9, 0 * t), seed, 1.7, .5, .6, n=12, lean=.4) * step(t, .08, .3) * 1.6
    d += folds(26 * a / (2 * np.pi), (t * 6 + sd * 9, 0 * t), seed + 1, 1.3, .3, .3, n=26) * step(t, length - .20, length - .03) * 1.0
    c.part.v = o.env.out(c.part.v + c.part.normals() * (d * CM)[:, None], .1 * CM)
    c._t = None
    fan_folds(o, c, .8, seed + 3)
    woven(c, border, cuff, ("ends",))
    put_on(o, c)
    bind(o, c, None, 2, ("ends",)) if not border else None
    return c


def pyjama(o, mat=WHITE, length=.94, wide=4.5, border=None, seed=0, label="pyjama", waist=8.05, k=1.0):
    """straight cotton trousers with drawstring: volunteers, sepoys of the 1840s, Prati Sarkar"""
    c = o.legs(label, mat, waist=waist, length=length, ease={0: 2.4, .25: wide * .8, .5: wide, .8: wide, length: wide}, crotch=4, full=(1.06, 1.12), slack=1.06, pins=("waist",), wear=False)
    fan_folds(o, c, .7 * k, seed, hang=.7)
    rumple(o, c, k, None, seed=seed, knee=1.4, drag=.6)
    woven(c, border, 2.2, ("ends",))
    put_on(o, c)
    bind(o, c, None, 2.2, ("ends",)) if not border else None
    return c


def drawers(o, mat=WHITE, length=.36, wide=2.6, vandyke=None, seed=0, label="drawers", band=2.0):
    """short trousers: janghia of the Company's sepoys (vandyke = colour of the toothed edge, blue), knee breeches of Mavalas (length=.56, wide=1.4), shorts"""
    c = o.legs(label, mat, waist=8.0, length=length, ease={0: 2.2, .2: wide, length: wide}, crotch=2, full=(1.05, 1.10), slack=1.03, pins=("waist",), wear=False)
    fan_folds(o, c, .7, seed)
    put_on(o, c)
    if vandyke:
        A = o.leg_axis()
        L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])

        def teeth(P):
            t, a, r = o.limb_place(P, "leg")
            saw = np.abs(((a / 360 * 14) % 1) - .5) * 2
            return np.where(P[:, 2] < 6.0, (length - t) * L - (1.2 + 3.4 * saw) * CM, 9)
        lap(o, c, teeth, None, -.02, .10, vandyke, label=label)
    bind(o, c, vandyke, 1.0 if vandyke else band, ("ends",))
    return c


# ================================================================ upper clothes
def waistcoat(o, mat="cotton #7a2a22", hem="waist", open_=3.0, edge=None, neck=(8, 6), seed=0, label="waistcoat", buttons=None, **kw):
    """sadri, nimcha, mirzai without sleeves: an open or closed waistcoat over a shirt or the bare chest. open_: half gap in front in cm (0 closed)"""
    c = o.top(label, mat, hem=hem, ease=dict(chest=1.0, waist=1.2, hip=1.8), straight=.3, sleeve=None, armhole=1.0, neck=neck, front=[("neck", open_), ("chest", open_), ("waist", open_ * 1.2), ("hip", open_ * 1.8)] if open_ else [("neck", .05), ("hip", .05)],
              full=(1.04, 1.0, 1.06), pins=("neck", "armhole"), wear=False, **kw)
    rumple(o, c, .8, seed=seed, drag=.6)
    put_on(o, c)
    for e in ("front", "hem", "neck", "armhole"):
        o.trim(c, e, edge or mat, 1.1 if edge else .9, inset=0, thick=.1)
    if buttons:
        o.row(c, -.8, 10.0, 8.4, 6, buttons, .6)
    return c


def bandi(o, mat=WHITE, hem="hip", sleeve=.98, tie="left", edge=None, churi=None, seed=0, label="bandi", flare=2, ease=(1.6, 1.8, 2.2), depth=7, closing="cross", waist_belt="waist", ragged=0.0, k=1.2, **kw):
    """the short jacket of the common soldier (bandi, mirzai, angarkhi): to the hip, tied with bows over the chest. closing: cross, front (bows in the middle), sleeve=.5 short sleeves"""
    zh = Z(hem)
    ang = round_(o)
    cuts = dict(hem=lambda P: np.where(o.is_arm(P), -1, zh + ragged * CM * np.clip(noise2(ang(P) / 14, 0, seed) + .5 * noise2(ang(P) / 5, 0, seed + 1), 0, 2) - P[:, 2])) if ragged else None
    c = o.top(label, mat, hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.3, flare=flare, sleeve=sleeve, arm=(2.2, 1.8, 1.1), neck=(8.2, depth), full=(1.08, 1.10, 1.12), slack=(1.0, 1.07), vents=[(90, 7.6, .8), (-90, 7.6, .8)],
              cinch=(waist_belt,) if waist_belt else (), cuts=cuts, wear=False, **kw)
    rumple(o, c, k, churi, belt=waist_belt or None, seed=seed)
    put_on(o, c)
    s = 1 if tie == "left" else -1
    if closing == "cross":
        crossing(o, c, s, depth, edge, 1.0, 2, seed=seed, end=7.2)
    else:
        d = lap(o, c, seam(o, [(3, 10.75 - depth * CM), (3, zh - .2)], side=-1), 4)
        bind(o, d, edge, 1.0, ("lap",))
        bind(o, c, edge, 1.0, ("neck",))
        for i, z in enumerate((9.9, 9.1, 8.5)):
            bow(o, o.spot(3, z)[0], 7, .9, edge or mat, seed=seed + i)
    bind(o, c, edge, 1.4, ("hem", "cuff") if sleeve else ("hem", "armhole"))
    return c


def kurta(o, mat=WHITE, hem="knee", collar=0.0, placket=17, vents=6.6, sleeve=.97, ease=(2.6, 3.4, 4.0), arm=(3.2, 2.8, 2.6), flare=6, buttons="brass", nb=4, cuff=None, pockets=0, straps=False, border=None, belt=None, seed=0, k=1.2, label="kurta", neck=(8.5, 1), full=(1.10, 1.15, 1.16), trim=None, ragged=0.0, **kw):
    """long loose shirt, slit at the sides (vents = height of the slits). collar: cm of a standing band; placket: cm of buttoned opening in front; cuff: cm of a sewn cuff; pockets: 0, 1 or 2 on the chest; straps: shoulder straps; belt: height of a belt that will be worn over it.
    khaki_kurta() is the Indian Army's version"""
    zh = Z(hem)
    ang = round_(o)
    cuts = dict(hem=lambda P: np.where(o.is_arm(P), -1, zh + ragged * CM * np.clip(noise2(ang(P) / 14, 0, seed) + .5 * noise2(ang(P) / 5, 0, seed + 1), 0, 2) - P[:, 2])) if ragged else None
    c = o.top(label, mat, hem=hem, ease=dict(chest=ease[0], waist=ease[1] if not belt else 1.4, hip=ease[2]), straight=.7 if not belt else .1, flare=flare, sleeve=sleeve, arm=arm, neck=neck, full=full, slack=(1.02, 1.08), vents=[(90, vents, 1.2), (-90, vents, 1.2)] if vents else (),
              cinch=(belt,) if belt else (), cuts=cuts, wear=False, **kw)
    rumple(o, c, k, belt=belt, seed=seed)
    put_on(o, c)
    if placket:
        z1 = 10.75 - neck[1] * CM - placket * CM
        w = 1.7
        d = lap(o, c, lambda P, g=region_box(o, 0, (z1, 11.2), w): g(P), None, .02, .16, trim)
        bind(o, d, None, .5, ("lap",))
        if buttons:
            o.row(c, 0, 10.60 - neck[1] * CM, z1 + .22, nb, buttons, .65, lift=.35)
    if collar:
        o.collar(c, collar, mat=trim or mat, lean=.10)
    else:
        bind(o, c, trim, 1.2, ("neck",))
    if cuff:
        o.cuffs(c, cuff, trim or mat, out=.15, flare=.1, buttons=1, button=buttons or "brass")
    bind(o, c, border, 2.6 if border else 1.8, ("hem", "vent0", "vent1") + (() if cuff else ("cuff",)))
    for s in ((1, -1) if pockets == 2 else (1,) if pockets else ()):
        o.pocket(c, s * 9, 9.62, 11.5, 12.5, 4.6, trim or mat, button=buttons or mat, swell=.5, point=1.2)
    if straps:
        shoulder_straps(o, trim or mat, buttons or "brass")
    return c


def region_box(o, a, z, w):
    """fn for lap(): an upright strip at angle a, heights z = (low, high), half width w cm"""
    ang = round_(o)
    lo, hi = Z(z[0]), Z(z[1])

    def fn(P):
        u = np.abs(np.radians((ang(P) - a + 180) % 360 - 180)) * np.hypot(P[:, 0] - .3, P[:, 1])
        return np.where(o.is_arm(P), 9, np.maximum(u - w * CM, np.maximum(lo - P[:, 2], P[:, 2] - hi)))
    return fn


def shoulder_straps(o, mat=KHAKI, button="brass", width=4.6, label="straps"):
    """shoulder straps with a button near the neck"""
    for s in (1, -1):
        P = [o.env.near([[.10, s * y, z]])[0][0] for y, z in ((.66, 11.2), (.95, 11.0), (1.3, 10.8), (1.55, 10.6))]
        p, Q, N = o.lay(P, width, mat, .22, label=label, tight=4, taper=[(0, .72), (.06, .86), (1, 1)])
        if button:
            b = lathe([(.55, 0), (.6, .1), (.5, .3), (0, .38)], 12, button).rot("y", 90).scale(CM)
            o.put(b, at=Q[2], label="buttons", upright=0)


def khaki_kurta(o, mat=KHAKI, hem=4.4, collar=3.0, belt="waist", pockets=2, straps=True, **kw):
    """service dress of the Indian infantry about 1895-1920: drill kurta to above the knee, five buttons to the waist, two pockets, shoulder straps"""
    return kurta(o, mat, hem, collar, placket=30, nb=5, belt=belt, pockets=pockets, straps=straps, **{**dict(cuff=6, flare=7, vents=6.4, ease=(2.0, 2.4, 3.2), arm=(2.6, 2.4, 2.0), k=1.0, label="tunic"), **kw})


def bush_shirt(o, mat=KHAKI, sleeve=.97, rolled=False, hem="hip", tucked=True, pockets=2, straps=True, buttons="horn #3a2c20", seed=0, k=1.2, open_neck=True, label="shirt", **kw):
    """khaki drill or jungle green shirt of 1935-1950 with turned-down collar and two chest pockets, tucked into the trousers (put these on afterwards) or worn over them. rolled=True: sleeves turned up above the elbow"""
    sl = .44 if rolled else sleeve
    c = o.top(label, mat, hem=hem, ease=dict(chest=2.4, waist=1.8 if tucked else 2.8, hip=1.2 if tucked else 3), straight=.4, sleeve=sl, arm=(2.8, 2.6, 2.2), neck=(8.4, 6 if open_neck else 1), full=(1.08, 1.12, 1.05), slack=(1.03, 1.06), cinch=("waist",) if tucked else (), wear=False, **kw)
    rumple(o, c, k, belt="waist" if tucked else None, seed=seed)
    put_on(o, c)
    z0 = 10.72 - (6 if open_neck else 1) * CM
    d = lap(o, c, region_box(o, 0, (Z(hem) - .1, z0 + .1), 1.7), None, .02, .16)
    bind(o, d, None, .5, ("lap",))
    o.row(c, 0, z0 - .12, 8.3, 4, buttons, .6, lift=.35)
    o.collar(c, 2.6, 6.0, mat, spread=.9, point=1.6)
    for s in ((1, -1) if pockets == 2 else ()):
        o.pocket(c, s * 9, 9.62, 12, 13, 5, mat, button=buttons, swell=.6, point=1.4)
    if straps:
        shoulder_straps(o, mat, buttons)
    if rolled:
        o.cuffs(c, 6, mat, out=.5, flare=.3)
    else:
        o.cuffs(c, 6, mat, out=.15, flare=.1, buttons=1, button=buttons)
    return c


def quilted(o, c, size=5.0, depth=.7, kind="diamond", studs=None, stud=.55, seed=0):
    """padding sewn through in lines on a garment made with wear=False: kind diamond, rows (upright channels), rings (lines across), squares; studs: metal of nail heads on the crossings (coat of a thousand nails). Returns the places of the crossings"""
    p = c.part
    B = p.at["base"]
    arm = o.b.arm(B) > .5
    ang = round_(o)
    t, a, r = o.limb_place(B, "arm")
    u = np.where(arm, np.radians(a) * 5.2, np.radians(ang(B)) * 1.32 / CM)
    v = np.where(arm, t * 58, B[:, 2] / CM)
    n = np.maximum(1, np.round(np.where(arm, 32.7, 60.8) / size / 2)) * 2
    u = u / np.where(arm, 32.7, 60.8) * n * np.pi
    v = v / size * np.pi
    if kind == "diamond":
        x, y = (u + v) / 2 * 1.0, (u - v) / 2 * 1.0
    else:
        x, y = u, v
    f, g = np.abs(np.sin(x)), np.abs(np.sin(y))
    h = dict(diamond=np.minimum(f, g), squares=np.minimum(f, g), rows=f, rings=g)[kind] ** .55
    p.v = p.v + p.normals() * (h * depth * CM)[:, None]
    c._t = None
    return u, v


def chihilta(o, mat="quilt #7a2f2a", hem=4.7, sleeve=.62, size=5.0, depth=.8, kind="diamond", studs="brass", edge="cotton #c9a052", collar=4, front=True, split=True, seed=0, label="chihilta", ease=(2.6, 2.4, 3.4), flare=9, plates=None, **kw):
    """the thick quilted war coat of Mughal troopers (chihilta hazar masha: "coat of a thousand nails"): closed in front, sleeves to below the elbow, skirts split for riding. studs: metal of the nail heads or None; plates: steel for four breast plates (char aina) or None"""
    c = o.top(label, mat, "quilt", hem=hem, ease=dict(chest=ease[0], waist=ease[1], hip=ease[2]), straight=.35, flare=flare, sleeve=sleeve, arm=(3.0, 2.8, 2.8), neck=(8.4, 0), front=[("neck", .05), ("waist", .05), ("hip", .6), (hem, 2.2)] if front else None,
              full=(1.03, 1.03, 1.10), slack=(1, 1.03), vents=[(180, "hip", 2)] if split else (), wear=False, thick=1.0, **kw)
    quilted(o, c, size, depth, kind)
    put_on(o, c)
    for e in ("hem", "cuff", "front", "vent0", "neck"):
        o.trim(c, e, edge, 1.8, inset=0, thick=.12)
    if collar:
        o.collar(c, collar, mat=mat, thick=.7, lean=.05)
    if studs:
        P = []
        for z in np.arange(Z(hem) + .35, 10.4, size * CM * .98):
            j = int(round(z / (size * CM)))
            for a in np.arange(-180 + (j % 2) * 9, 180, 18):
                if z < 9.35 or abs(abs(a) - 90) > 32:
                    P.append((a, z))
        a, z = np.array(P).T
        xf, xb, yw = o.girth(z)
        m, h = (xf + xb) / 2, (xf - xb) / 2
        B = np.stack([m + h * np.cos(np.radians(a)), np.minimum(yw, 1.6) * np.sin(np.radians(a)), z], 1)
        o.buttons(c, B, studs, .62, lift=-.1, label="studs")
        S = []
        for s in (1, -1):
            for i, t in enumerate(np.arange(.1, sleeve - .03, size / 58)):
                S.append(o.on_arm(c, t, np.arange(-150 + 30 * (i % 2), 180, 60), s))
        if S:
            o.buttons(c, np.concatenate(S), studs, .55, lift=-.1, label="studs")
    return c


def farzi(o, mat="brocade #8a2f3a", hem="calf", sleeve=.34, collar="fur", edge="silk #d8b25a rough=.6", lining="silk #d8c48a rough=.65", gap=(4, 5, 7, 13), flare=12, seed=0, label="farzi", fur_color="#5a4028", **kw):
    """the open overcoat with short sleeves, worn over the jama by officers and nobles (farzi, with fur: postin, qaba). gap: half opening in cm at neck, chest, waist, hem"""
    c = o.top(label, mat, hem=hem, ease=dict(chest=3.2, waist=3.8, hip=5), straight=.6, flare=flare, sleeve=sleeve, arm=(3.6, 4.2, 4.6), neck=(8.5, 0), front=[("neck", gap[0]), ("chest", gap[1]), ("waist", gap[2]), (hem, gap[3])],
              vents=[(180, "hip", 2)], full=(1.06, 1.08, 1.22), slack=(1, 1.02), wear=False, **kw)
    rumple(o, c, 1.0, seed=seed, drag=.7)
    put_on(o, c)
    for e in ("front", "hem", "cuff"):
        o.trim(c, e, edge, 2.2, inset=0, thick=.1)
        o.trim(c, e, edge, .5, inset=3.2, thick=.06)
    if collar == "fur":
        P, N, cl = c.edge("neck", n=.1)
        fur(o, P, 2.6, fur_color, seed=seed)
        for s in (1, -1):
            P, N, cl = c.edge("cuff", side=s, n=.1)
            fur(o, P, 2.2, fur_color, closed=True, seed=seed + 1)
    elif collar:
        o.collar(c, 3.0, 7, collar, spread=1.4, point=2)
    return c


def fur(o, P, r=2.4, color="#5a4028", n=900, length=1.9, closed=False, seed=0, label="fur"):
    """fur edge along points on the clothes; r: cm"""
    g = o.bundle(P, "hide %s" % color, r * .8, folds=7, closed=closed, label=label, lift=0, flat=.8, seed=seed)
    rg = np.random.default_rng(seed)
    N = g.normals()
    i = rg.integers(0, len(g.v), n * max(1, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 4)))
    p, d = g.v[i], N[i] + rg.normal(0, .38, (len(i), 3)) + (0, 0, -.35)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    l = length * CM * rg.uniform(.6, 1.2, len(i))[:, None]
    s = np.cross(d, rg.normal(0, 1, (len(i), 3)))
    s = s / np.linalg.norm(s, axis=1, keepdims=True) * .13 * CM
    tip = p + d * l + (0, 0, -1) * l * .25
    V = np.stack([p - d * .1 * CM + s, p - d * .1 * CM - s, tip], 1).reshape(-1, 3)
    q = Part(V, lv=np.arange(len(V)), fs=np.arange(0, len(V) + 1, 3), mat="hair %s" % color)
    q.w = {b: np.repeat(x[i], 3) for b, x in g.w.items()}
    o.layer(q, label, None, False, grow=False)
    return g


def alkhalak(o, mat="broadcloth #c9942e", hem="knee", edge="silk #e8d9a8 rough=.7", plastron=None, lace=3, collar=4.0, cuffs=True, tie="left", opening=(0, 9.75, 9.5, 14), flare=9, sleeve=.98, seed=0, belt="waist", label="alkhalak", back=True, k=1.0, **kw):
    """long coat of the irregular cavalry (Skinner's Horse yellow, others red, blue, green), about 1800-1890: an oval of braid on the chest, standing collar, pointed cuff braid, wide skirts. plastron: material inside the oval; lace: rows of braid"""
    a, z, w, h = opening
    hole = region(o, opening)
    c = o.top(label, mat, hem=hem, ease=dict(chest=1.6, waist=1.4, hip=3.0), straight=.05, flare=flare, sleeve=sleeve, arm=(2.0, 1.8, 1.2), neck=(8.3, 0), full=(1.05, 1.08, 1.24), slack=(1.0, 1.06), vents=[(90, 6.4, 1.2), (-90, 6.4, 1.2)],
              cinch=(belt,) if belt else (), wear=False, areas=[(hole, plastron)] if plastron else (), **kw)
    rumple(o, c, k, belt=belt, seed=seed)
    put_on(o, c)
    d = lap(o, c, lambda P: -hole(P), 5)
    o.trim(d, "lap", edge, 1.0, inset=0, thick=.12)
    B = np.radians(np.linspace(0, 360, 40))
    for i in range(1, lace):
        g = 1.3 * i
        o.lace(c, o.front(c, (a / 57.3 * 1.25 / CM + (w + g) * np.sin(B)) * CM, np.minimum(Z(z) + (h + g) * np.cos(B) * CM, 10.72)), edge, .55, .14, lift=.32)
    if collar:
        o.collar(c, collar, mat=mat)
        o.trim(c, "neck", edge, .8, inset=.2, thick=.12)
    for e in ("hem", "vent0", "vent1", "cuff"):
        o.trim(c, e, edge, 1.1, inset=0, thick=.1)
    if cuffs:
        point_lace(o, c, edge, 11, rows=2)
    return c


def point_lace(o, c, mat, height=11, width=.6, rows=2, at=90, sleeve=None):
    """braid that rises to a point on the outside of both sleeves"""
    f = c.part.at["base"]
    a = o.b.arm(f) > .5
    end = np.percentile(o.limb_place(f[a])[0], 99) - .012
    for s in (1, -1):
        for i in range(rows):
            u = np.linspace(-150, 150, 41)
            t = end - (3 + (height - 3) * np.clip(1 - np.abs(u) / 85, 0, 1) ** 1.1 - 1.5 * i) / 60
            o.lace(c, o.on_arm(c, t, at + u, s), mat, width, .14, lift=.1)


def coatee(o, mat=RED, facing="broadcloth #d8b23a", lace="linen #e4ddc9", style="1845", bars=None, collar=None, cuffs=8, wings=None, seed=0, label="coatee", sleeve=.96, open_=None, lapels=None, buttons="tin", tails=None, turnback=None, k=1.0, **kw):
    """the red coat of the Company's sepoys. style: "1760" (first sepoys: short plain jacket, open over the shirt, coloured cuffs), "1785" (short jacket with coloured lapels, cut away), "1800" (closed, white lace loops, short tails), "1845" (closed, white bars of lace across the
    chest, high collar, tails: also the mutineers of 1857). facing: collar, cuffs, lapels; tails: their lower end behind; wings: material of shoulder wings"""
    S = {"1760": dict(collar=0, open_=3.4, bars=0, tails=6.7, lapels=False, sleeve=.96), "1785": dict(collar=2.6, open_=2.6, bars=0, tails=6.2, lapels=True), "1800": dict(collar=4.5, open_=.05, bars=9, tails=6.0, lapels=False), "1845": dict(collar=5.2, open_=.05, bars=9, tails=5.7, lapels=False)}[style]
    bars = S["bars"] if bars is None else bars
    collar, gap, tails = S["collar"] if collar is None else collar, S["open_"] if open_ is None else open_, Z(S["tails"] if tails is None else tails)
    lapels = S["lapels"] if lapels is None else lapels
    ang = round_(o)
    zf = 7.72 if style in ("1845", "1800") else 7.3

    def hem(P):
        a = np.abs(ang(P))
        z = tails + (zf - tails) * (1 - step(a, 92, 112)) if style != "1760" else zf + (tails - zf) * step(a, 40, 110)
        return np.where(o.is_arm(P), -1, z - P[:, 2])
    c = o.top(label, mat, hem=tails, ease=dict(chest=1.5, waist=1.1, hip=2.0), straight=.05, flare=4, sleeve=sleeve, arm=(1.9, 1.7, 1.5), neck=(8.3, 0), front=[("neck", gap * .8), ("chest", gap), ("waist", gap * 1.3 + (0 if gap < 1 else 2)), (tails, gap + 4)],
              full=(1.04, 1.07, 1.10), slack=(1.0, 1.05), vents=[(180, "hip", 1.5)] if style != "1760" else (), cuts=dict(hem=hem), wear=False, **kw)
    rumple(o, c, k, seed=seed, drag=1.2, elbow=2.0)
    put_on(o, c)
    if collar:
        o.collar(c, collar, mat=facing if style != "1760" else mat, open_=.4)
    if bars:
        for i, z in enumerate(np.linspace(10.42, 7.98, bars)):
            w = np.interp(z, [7.9, 9.4, 10.45], [4.2, 8.2, 6.4])
            y = np.linspace(-w, w, 21)
            for dz in ((-.42, .42) if style == "1845" else (0,)):
                o.lace(c, o.front(c, y * CM, z - .012 * np.abs(y) * CM + dz * CM), lace, .75, .1, label=label + "_lace")
        o.row(c, 0, 10.42, 7.98, bars, buttons, .8, lift=.25)
    if lapels:
        for s in (1, -1):
            o.flat(c, s * (gap * 1.1 + .4), (s * 5.2, s * 8.0), 8.15, 10.55, facing, thick=.3)
            o.row(c, (s * 7.0, s * 4.4), 10.4, 8.3, 8, buttons, .7, lift=.35)
    if cuffs:
        o.cuffs(c, cuffs, facing, out=.35, flare=.25, buttons=3, button=buttons, dip=3 if style == "1845" else 0)
    for e in ("front", "hem"):
        o.trim(c, e, lace if style != "1760" else facing, .8, inset=.1, thick=.08)
    if style in ("1785", "1845", "1800"):                       # white turnbacks of the tails
        for s in (1, -1):
            o.flat(c, (s * 1.2, s * 1.2), (s * 7, s * 2.0), tails + .1, 7.25, turnback or lace, back=True, thick=.15)
    if wings:
        for s in (1, -1):
            wing(o, c, s, wings, lace)
    if style in ("1785", "1845", "1800"):
        shoulder_straps(o, facing if style != "1845" else mat, buttons, 4.2)
    return c


def wing(o, c, s, mat, lace):
    """crescent on the shoulder seam (flank companies)"""
    u = np.linspace(-1, 1, 15)
    rows = [o.on_arm(c, .035 + (.10 - .02 * np.abs(u)) * x, 90 + 78 * u, s) for x in np.linspace(0, 1, 6)]
    o.panel(c, np.array(rows), mat, lift=.5, thick=.35, swell=.8)
    o.lace(c, rows[-1], lace, 1.2, .2, lift=.7)


# ================================================================ shawls, blankets, women
def over_shoulder(o, side=1, front=(18, 7.6), back=(150, 7.4), y=.85):
    """points from the hip in front over a shoulder (side 1 = left) down the back; front, back = (angle, height), angles counted to the side"""
    f, b = o.spot(front[0] * side, Z(front[1]))[0], o.spot(back[0] * side, Z(back[1]))[0]
    top = o.env.near([[.12, y * side, 11.1]])[0][0]
    m1 = o.spot(np.degrees(np.arctan2((f[1] * .45 + top[1] * .55), 1.0)), Z(front[1]) * .4 + 10.2 * .6)[0]
    m2 = o.spot(180 - np.degrees(np.arctan2((b[1] * .45 + top[1] * .55), 1.0)), Z(back[1]) * .4 + 10.3 * .6)[0]
    return np.array([f, m1, top, m2, b])


def shawl(o, style="shoulder", mat="cotton #a8442a", side=1, width=15, n=5, depth=1.1, edge=None, end=None, seed=0, fringe=3.0, label="shawl", length=34, **kw):
    """chadar, uttariya, dupatta, gamcha. style: shoulder (folded lengthwise over one shoulder, hanging in front and behind), cross (from one shoulder across the chest to the other hip, knotted there), neck (round the neck, both ends in front), wrap (round the back and over both forearms' side, for cold weather),
    waist (tied round the hips over the coat)"""
    if style == "shoulder":
        P = over_shoulder(o, side, (30, 9.0), (150, 9.0), .95)
        p = swag(o, P, width, n, depth, mat, seed=seed, label=label, edge=edge, tight=6, taper=[(0, 1), (.5, .72), (1, 1)], **kw)
        tail(o, 30 * side, 9.12, length, width * .95, mat, end, 9, n - 1, depth, 1.1, fringe, seed=seed, label=label, edge=edge)
        tail(o, 150 * side, 9.12, length * 1.05, width * .95, mat, end, 9, n - 1, depth, 1.1, fringe, seed=seed + 1, label=label, edge=edge)
    elif style == "cross":
        lo = -62 * side
        a = o.spot(lo, 7.75)[0]
        top = o.env.near([[.08, .80 * side, 11.1]])[0][0]
        f1, f2 = o.spot(-28 * side, 8.55)[0], o.spot(20 * side, 9.7)[0]
        b1, b2 = o.spot(180 - 18 * side, 9.8)[0], o.spot(180 + 32 * side, 8.7)[0]
        p = swag(o, [a, f1, f2, top, b1, b2, a], width, n, depth, mat, seed=seed, label=label, closed=False, tight=8, edge=edge, taper=[(0, .45), (.15, .9), (.42, .75), (.6, .9), (.88, .9), (1, .45)], **kw)
        o.knot(lo, 7.72, 7, mat, label=label, seed=seed)
        tail(o, lo + 4 * side, 7.7, length * .7, 8, mat, end, 8, 3, .9, 1.4, fringe, seed=seed, label=label, edge=edge)
    elif style == "neck":
        t = o.env.near([[-.42, 0, 10.95]])[0][0]
        P = [o.spot(26, 9.2)[0], o.spot(27, 10.0)[0], o.env.near([[.30, .72, 10.95]])[0][0], t, o.env.near([[.30, -.72, 10.95]])[0][0], o.spot(-27, 10.0)[0], o.spot(-26, 9.2)[0]]
        p = swag(o, P, width * .75, n, depth, mat, seed=seed, label=label, tight=5, edge=edge, taper=[(0, 1), (.35, .7), (.65, .7), (1, 1)], **kw)
        for s in (1, -1):
            tail(o, 26 * s, 9.3, length * (1 if s > 0 else .85), width * .72, mat, end, 8, n - 1, depth, 1.15, fringe, seed=seed + 1 + s, label=label, edge=edge)
    elif style == "waist":
        p = girdle(o, mat, 7.7, width, n + 1, depth, -2, seed, label)
        o.knot(20 * side, 7.55, 8, mat, label=label)
        tail(o, 22 * side, 7.5, length * .7, width * .7, mat, end, 8, n - 1, depth, 1.3, fringe, seed=seed, label=label, edge=edge)
    return p


def ghongadi(o, style="shoulder", mat="wool #2a241f", border="wool #6a5a44", side=1, seed=0, label="blanket"):
    """the coarse black blanket of the Deccan hills. style: shoulder (folded, over one shoulder), roll (rolled, slung across the body), cape (over the back against the rain)"""
    if style == "roll":
        P = [o.spot(a, z)[0] for a, z in ((-70 * side, 7.7), (-20 * side, 8.7), (18 * side, 9.9))] + [o.env.near([[.1, .9 * side, 11.1]])[0][0]] + [o.spot(180 - a, z)[0] for a, z in ((18 * side, 9.9), (-20 * side, 8.8))]
        return o.bundle(P, mat, 4.2, folds=6, closed=True, seed=seed, label=label, flat=.8)
    if style == "cape":
        c = o.cape(label, mat, hem="knee", side=100, front=30, flare=8, full=(1.05, 1.2))
        bind(o, c, border, 2.5, ("hem", "front"))
        return c
    p = over_shoulder(o, side, (38, 8.7), (145, 8.7), .98)
    g = swag(o, p, 24, 4, 1.3, mat, seed=seed, label=label, edge=border, tight=6, taper=[(0, 1), (.5, .62), (1, 1)], thick=.3)
    tail(o, 38 * side, 8.8, 26, 24, mat, border, 3, 3, 1.4, 1.0, 2.0, seed=seed, label=label, edge=border, thick=.3)
    tail(o, 145 * side, 8.8, 30, 24, mat, border, 3, 3, 1.4, 1.0, 2.0, seed=seed + 1, label=label, edge=border, thick=.3)
    return g


def choli(o, mat="cotton #7a2440", border="silk #d0a040 rough=.6", hem=8.75, sleeve=.42, seed=0, label="choli"):
    """short close blouse of the women of the Deccan"""
    c = o.top(label, mat, hem=hem, ease=dict(chest=.7, rib=.6), straight=0, sleeve=sleeve, arm=(1.4, 1.0, .7), neck=(8.5, 5), full=(1.03, 1.05, 1.0), pins=("neck", "cuff", "hem"), wear=False)
    rumple(o, c, .9, seed=seed)
    put_on(o, c)
    bind(o, c, border, 1.6, ("hem", "cuff", "neck"))
    return c


def nauvari(o, mat="cotton #6a2a4a", border="silk #d0a040 rough=.6", length=.92, pallu="shoulder", seed=0, label="sari", waist=8.15):
    """the nine-yard sari of Maharashtra, drawn between the legs like trousers (kashta), as the women fighters of Jhansi wore it; pallu: shoulder (its end over the left shoulder, tucked into the belt behind), waist (wound round the waist), None"""
    c = dhoti(o, "long", mat, border, 3.5, length=length, front=length * 62, seed=seed, label=label, waist=waist, crotch=6, ease={0: 2.4, .3: 3.2, .6: 3.4, .86: 2.6})
    if pallu == "shoulder":
        a = o.spot(-72, 8.0)[0]
        top = o.env.near([[.1, .82, 11.1]])[0][0]
        P = [a, o.spot(-34, 8.55)[0], o.spot(6, 9.35)[0], o.spot(24, 10.1)[0], top, o.spot(160, 9.9)[0], o.spot(172, 9.0)[0], o.spot(178, 8.1)[0]]
        swag(o, P, 21, 6, .9, mat, seed=seed + 1, label=label, edge=border, end=border, end_len=5, tight=6, taper=[(0, .8), (.3, 1.0), (.55, .62), (1, .7)])
    girdle(o, mat, waist - .08, 7, 4, .7, 0, seed, label=label)
    return c


# ================================================================ jewellery, bells, badges
def necklace(o, drop=16, r=.45, mat="pearl", mats=None, pendant=None, stone="coral", seed=0, spread_=.62, label="beads", gap=1.03):
    """a string of beads round the neck, drop = cm it hangs down on the chest. mats: several kinds in turn; pendant: metal of a pendant, "amulet" a small silver box"""
    z = 10.72 - drop * CM * .55
    f = np.linspace(0, 1, 9)
    P = [o.env.near([[-.42, 0, 11.0]])[0][0]]
    ys = np.sin(f * np.pi)
    for q in np.linspace(-1, 1, 11):                            # left shoulder .. front .. right shoulder
        y = -q * spread_ * (1.0 + .10 * (1 - q * q))
        h = 10.98 - (10.98 - (10.72 - drop * CM)) * (1 - abs(q) ** 2.2)
        P.append(o.env.near([[1.6 if abs(q) < .75 else .45, y, h]])[0][0])
    g = o.beads(P, r, mat, gap, True, label, mats=mats, tight=3)
    if pendant:
        c = P[6] - np.array([0, 0, (r + 1.0) * CM])
        if pendant == "amulet":
            q = box(.6, 3.2, 1.5, "silver", bevel=.12).move(.3, 0, 0) + cyl(.35, 1.0, 10, "silver", "y").move(.3, 1.2, .85) + cyl(.35, 1.0, 10, "silver", "y").move(.3, -1.2, .85)
        else:
            q = lathe([(1.35, 0), (1.45, .15), (1.2, .35), (.9, .35)], 20, pendant).rot("y", 90) + ball(.8, stone, 12, (.6, 1, 1)).move(.35, 0, 0) + ball(.4, "pearl", 8).move(.2, 0, -1.8)
        o.put(q.scale(CM), at=c, label=label, upright=.3)
    return g


def sepoy_beads(o, mat="shell #e8e2d2", r=.7):
    """the close string of large white beads that the Company's sepoys wore round the neck"""
    return necklace(o, 4.5, r, mat, spread_=.55)


def bazuband(o, side=1, t=.22, metal="gold", stone="#8a1420", thread="silk #7a1a1c"):
    """armlet with stones, tied round the upper arm"""
    b = "LArm" if side > 0 else "RArm"
    p, P, N = o.band(b, t, 1.2, thread, thick=.25, label="jewels")
    a = np.array([P[k] for k in range(len(P))])
    c = a[np.argmax(a[:, 0] * .8 + a[:, 1] * side * .6)]
    q = join([lathe([(1.0, 0), (1.05, .15), (.8, .35), (.55, .35)], 16, metal).rot("y", 90).move(0, y, 0) + ball(.6, "lacquer %s" % stone, 12, (.6, 1, 1)).move(.32, y, 0) for y in (-2.1, 0, 2.1)])
    o.put(q.scale(CM), at=c, label="jewels", upright=.6)


def bangle(o, side=1, t=.955, metal="silver", r=.35, n=1, limb="Arm", label="jewels"):
    """kara and bangles at the wrist (limb "Arm") or ankle rings (limb "Leg", t .93)"""
    for i in range(n):
        o.band(("L" if side > 0 else "R") + limb, t - i * .014, r * 2, metal, thick=r * 1.5, crown=r * .4, label=label, edge=.6)


def janeu(o, mat="linen #d8cdb0"):
    """the sacred thread: a thin cord from the left shoulder to the right hip"""
    for d in (0, .035):
        P = [o.spot(a, z)[0] for a, z in ((-78, 7.9 - d), (-30, 8.6), (8, 9.5 - d))] + [o.env.near([[.12, .74 + d, 11.0]])[0][0]] + [o.spot(180 - a, z)[0] for a, z in ((8, 9.8), (-28, 8.8 - d))]
        o.cord(P, .11, mat, False, closed=True, label="thread", tight=8)


def bell(r=1.3, mat_="brass"):
    """round bell with a slit (ghungroo), back on x = 0"""
    b = ball(r, mat_, 16).move(r, 0, -r) + tube([(r + .38 * r * math.cos(a), 0, .15 * r + .38 * r * math.sin(a)) for a in np.linspace(0, 6.28, 11)[:-1]], .13 * r, 6, mat_, closed=True)
    return b + box(.16 * r, 1.3 * r, .2 * r, "iron #1c1712").move(r, 0, -1.97 * r) + lathe([(1.03 * r, -.06 * r), (1.08 * r, 0), (1.03 * r, .06 * r)], 20, mat_).move(r, 0, -r)


def bells(o, where="belt", n=9, r=1.2, mat="brass", leather="leather #4a2a18", z="waist"):
    """bells of runners: where = belt (all round a strap), ankles, knees"""
    b = bell(r, mat).scale(CM)
    if where == "belt":
        p, P, N = o.belt(z, 3.2, leather)
        o.string(b, P, N, n, 0, 1 - 1 / n, label="bells")
        return p
    for s in "LR":
        p, P, N = o.band(s + "Leg", .93 if where == "ankles" else .47, 3, leather, label="bells")
        o.string(b, P, N, max(5, n // 2 + 2), 0, .88, label="bells")


def chapras(o, angle=-35, z=9.1, mat="brass", strap="leather #6a3a22", w=8.5, h=6):
    """brass badge of messengers and guards (chaprasi) on a shoulder belt"""
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    k = plate(np.stack([w / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .8, h / 2 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .8], 1), .25, mat, plane="yz", bevel=.06).move(.2, 0, 0)
    k = k + tube(np.stack([0 * t + .34, w * .42 * np.cos(t), h * .40 * np.sin(t)], 1), .13, 6, mat, closed=True)
    for i, l in enumerate((3.6, 5.0, 4.0)):
        k = k + box(.10, l, .42, mat).move(.36, 0, 1.3 - 1.3 * i)
    return o.put(k.scale(CM), angle, Z(z), lift=.1, label="badge")[0]


def letter_bag(o, side=-1, mat="canvas #9a7a4c", strap="leather #5a3420", w=26, h=22, z=7.0, seed=0):
    """the runner's mail bag on a shoulder strap"""
    p, P, N = o.sling(-side, 75 * side, 7.5, 3.6, strap, label="bag")
    o.put(soft_bag(w, h, mat, seed).scale(CM), 78 * side, z + h * .5 * CM, label="bag", lift=.3)


def soft_bag(w, h, mat, seed=0):
    """soft bag with flap, back on x = 0, top edge at z = 0"""
    a = np.linspace(0, 2 * np.pi, 44, endpoint=False)
    rows = []
    for t in np.linspace(0, 1, 14):
        d = 2.2 + 5.0 * np.sin(np.pi * min(1, t * .8 + .12)) * (1 if t < 1 else .3)
        ww = w / 2 * (1 - .06 * np.sin(np.pi * t)) * (.96 if t in (0, 1) else 1)
        c, s = np.cos(a), np.sin(a)
        x = d / 2 + d / 2 * np.sign(c) * np.abs(c) ** .8
        y = ww * np.sign(s) * np.abs(s) ** .45
        x = x * (1 + .18 * noise2(y / 4 + 3, t * 3 + 0 * y, seed)) + .3
        rows.append(np.stack([np.maximum(x, .05), y, 0 * a - h * t + .6 * noise2(y / 6, 0 * y, seed + 1) * t], 1))
    b = grid(np.array(rows), wrap=True, mat=mat, caps=True)
    if (b.normals() * (b.v - b.v.mean(0))).sum() < 0:
        b = b.flip()
    v, u = np.meshgrid(np.linspace(0, 1, 12), np.linspace(-1, 1, 21), indexing="ij")
    L = h * .62 * (1 - .10 * np.abs(u) ** 3)
    f = np.stack([3.0 + 3.6 * np.sin(np.clip(v * 1.6, 0, 1.57)) + .35 * noise2(u * 3, v * 2, seed + 2), u * w * .515, .5 - v * L], 2)
    f[0, :, 0], f[0, :, 2] = .3, .4
    g = grid(f, mat=mat)
    g = (g if g.normals()[:, 0].sum() > 0 else g.flip()).solid(.35, offset=1)
    k = box(.5, 1.6, 5.5, "leather #5a3420", bevel=.1).move(7.0, w * .22, -h * .55) + box(.5, 1.6, 5.5, "leather #5a3420", bevel=.1).move(7.0, -w * .22, -h * .55)
    r = join([tube([(7.35, s * w * .22 - 1.1, -h * .5), (7.35, s * w * .22 + 1.1, -h * .5), (7.35, s * w * .22 + 1.1, -h * .5 - 1.9), (7.35, s * w * .22 - 1.1, -h * .5 - 1.9)], .16, 6, "brass", closed=True) for s in (1, -1)])
    return b + g + k + r


# ================================================================ whole men
def leather_jack(o, mat="leather #4a2c1a", hem=6.3, rows=5, studs="brass", edge="leather #2a1810", seed=0, label="jack", sleeve=None):
    """body armour of thick hide in overlapping bands, laced at the sides: the Paiks of Bengal, forest and hill fighters"""
    c = o.top(label, mat, "leather", hem=hem, ease=dict(chest=1.6, waist=1.8, hip=2.4), straight=.45, sleeve=sleeve, neck=(9, 2), full=(1.01, 1, 1.03), slack=(1, 1), armhole=.5, wear=False, thick=.5)
    put_on(o, c)
    top, low = 9.35, Z(hem)
    h = (top - low) / rows
    for i in range(rows):                                       # from the lowest band upwards, each lies over the one below
        z = low + i * h
        d = lap(o, c, lambda P, z=z: np.where(o.is_arm(P), 9, np.maximum(z - .06 - P[:, 2], P[:, 2] - z - h * 1.05)), None, .10 + .02 * i, .35, label=label)
        bind(o, d, edge, .9, ("lap",))
        if studs:
            a = np.arange(-168, 180, 24) + 12 * (i % 2)
            P, N = o.spot(a, np.full(len(a), z + h * .5))
            o.buttons(d, P, studs, .7, lift=.05, label="studs")
    bind(o, c, edge, 1.2, ("neck", "armhole"))
    return c


def robe(o, mat="cotton #b5652e", hem="calf", sleeve=.92, patch=6, mats=("cotton #8a4a24", "cotton #c98a4a", "cotton #6d5a48", "cotton #a03a28"), wide=5.0, ragged=5.0, open_=0.0, seed=0, label="robe", neck=(9, 5), **kw):
    """the loose gown (alfi, khirqa) of fakirs and sannyasis, patched and torn"""
    zh = Z(hem)
    ang = round_(o)
    cuts = dict(hem=lambda P: np.where(o.is_arm(P), -1, zh + ragged * CM * np.clip(noise2(ang(P) / 14, 0, seed) + .6 * noise2(ang(P) / 5, 0, seed + 1), 0, 2) - P[:, 2])) if ragged else None
    c = o.top(label, mat, hem=hem, ease=dict(chest=wide * .7, waist=wide, hip=wide), straight=.8, flare=9, sleeve=sleeve, arm=(wide, wide * 1.2, wide * 1.2), neck=neck, full=(1.14, 1.18, 1.25), slack=(1.02, 1.06), cinch=("waist",), cuts=cuts,
              front=[("neck", open_), ("waist", open_), (hem, open_ * 3)] if open_ else None, wear=False, **kw)
    rumple(o, c, 1.3, belt="waist", seed=seed)
    put_on(o, c)
    if patch:
        patches(o, c, patch, mats, (4, 7.5), seed + 2, (max(zh, 3.4) + .6, 9.9))
    bind(o, c, None, 1.4, ("neck", "cuff") + (() if ragged else ("hem",)))
    return c


LOOKS = {}


def look(*names):
    def put(fn):
        for n in names:
            LOOKS[n] = fn
        return fn
    return put


def wear(o, name, **over):
    """dresses a whole man, without hat, hands, shoes and weapons. over: other values for the look's colours (see the parameters of the function in LOOKS)"""
    if name not in LOOKS:
        raise ValueError("no look '%s'. Known: %s" % (name, " ".join(sorted(LOOKS))))
    return LOOKS[name](o, **over)


SILK = " rough=.62"


# ---------------------------------------------------------------- Mughal
@look("banduqchi", "mughal matchlock man")
def banduqchi(o, coat="cotton #6f86a6", trousers="cotton #5f8a5a", sash="cotton #b8431f", edge="cotton #a3341f", hem="knee", **kw):
    churidar(o, trousers)
    c = jama(o, coat, hem, "right", edge, pleat=15, flare=9, depth=2.6, **kw)
    cummerbund(o, sash, 12, side=-40, length=22)
    shawl(o, "cross", sash, 1, 13)
    return c


@look("shamsherbaz", "mughal swordsman")
def shamsherbaz(o, coat="cotton #a8482c", trousers="cotton #ddd5c3", sash="silk #3f5a44" + SILK, ends="brocade #c9a45a", edge="silk #d8b25a" + SILK, points=(4, 13), hem="knee", **kw):
    churidar(o, trousers)
    c = jama(o, coat, hem, "right", edge, points=points, border=edge, **kw)
    patka(o, sash, ends, under="cotton #d8cba8")
    return c


@look("jama noble", "mughal officer")
def noble(o, coat=WHITE, trousers="silk #a8542c" + SILK, sash="silk #9c3322" + SILK, ends="brocade #c9a45a", edge="silk #d8b25a" + SILK, over="brocade #7a2436", hem="calf", **kw):
    churidar(o, trousers)
    c = jama(o, coat, hem, "right", edge, **kw)
    patka(o, sash, ends)
    if over:
        farzi(o, over)
    necklace(o, 20, .45, "pearl", pendant="gold")
    return c


@look("ahadi", "chihilta trooper")
def ahadi(o, coat="quilt #7a2f2a", under="cotton #ddd5c3", trousers="cotton #8a5a34", sash="cotton #35523f", **kw):
    churidar(o, trousers, t=.42)
    o.tight("sleeves", under, "arm", (.55, 1.0), sag=.5)
    c = chihilta(o, coat, **kw)
    cummerbund(o, sash, 9, side=50, length=24)
    return c


@look("najib")
def najib(o, coat="cotton #2c4468", edge="cotton #d8ccb0", trousers=WHITE, sash="cotton #8a2a22", **kw):
    shalwar(o, trousers, 5, cuff=0)
    c = angarkha(o, coat, 4.0, "right", edge, pleat=14, flare=9, border=edge, **kw)
    cummerbund(o, sash, 11, side=60)
    return c


@look("mewati", "mewati skirmisher")
def mewati(o, coat=WHITE, trousers=WHITE, sash="cotton #ddd5c3", belt="leather #6a3a22", **kw):
    shalwar(o, trousers, 8)
    c = jama(o, coat, 2.9, "right", None, pleat=20, flare=13, depth=2.8, **kw)
    girdle(o, sash, height=10)
    o.sling(1, -70, 7.3, 7, "brocade #a8492c")
    return c


@look("harkara", "mughal runner")
def harkara(o, coat="cotton #c9a24a", cloth=WHITE, sash="cotton #a3341f", belt=True, **kw):
    drawers(o, cloth, .46, 2.0)
    c = angarkha(o, coat, 5.3, "right", "cotton #7a2a1c", pleat=13, flare=6, depth=2.2, **kw)
    girdle(o, sash, height=10)
    if belt:
        bells(o, "belt", 9, z=7.9)
    letter_bag(o)
    return c


@look("village levy", "zamindar levy", "gadkari")
def levy(o, coat="cotton #c4b592", cloth="cotton #cfc4a8", sash="cotton #7a3a2a", blanket=None, border="cotton #8a3a2a", hem="hip", **kw):
    dhoti(o, "short", cloth, border)
    c = bandi(o, coat, hem, **kw)
    girdle(o, sash, height=9)
    if blanket:
        ghongadi(o, "shoulder", blanket)
    return c


@look("mutineer", "sepoy 1857")
def mutineer(o, coat=RED, facing="broadcloth #d8b23a", cloth=WHITE, belts="leather #ddd6c6", coat_open=1.6, border="cotton #3a4a6a", **kw):
    dhoti(o, "soldier", cloth, border)
    o.tight("shirt", WHITE, "trunk", z=(7.6, 10.7), sag=.4)
    c = coatee(o, coat, facing, style="1845", open_=coat_open, bars=kw.pop("bars", 8), **kw)
    if belts:
        crossbelts(o, belts)
    return c


def crossbelts(o, mat="leather #ddd6c6", plate="brass", width=5.2, waist=None):
    """two white shoulder belts crossing on the chest, with plate"""
    o.sling(1, -78, 7.3, width, mat, label="belts")
    p, P, N = o.sling(-1, 78, 7.3, width, mat, label="belts")
    if plate:
        q = box(.35, 5.4, 6.6, plate, bevel=.12).move(.3, 0, 0)
        o.put(q.scale(CM), 0, 9.05, label="plate", lift=.6, upright=.3)
    if waist:
        o.belt("waist", width, waist)


# ---------------------------------------------------------------- Company sepoys and European-drilled troops
@look("telinga", "sepoy 1770")
def telinga(o, coat=RED, facing="broadcloth #24365e", shorts=WHITE, sash="cotton #24365e", belts="leather #1e1814", vandyke="cotton #24365e", style="1760", shirt=WHITE, **kw):
    drawers(o, shorts, .36, 2.6, vandyke)
    o.tight("shirt", shirt, "trunk", z=(7.4, 10.5), sag=.4)
    c = coatee(o, coat, facing, style=style, **kw)
    girdle(o, sash, height=12, tilt=2)
    sepoy_beads(o)
    if belts:
        o.sling(1, -78, 7.3, 5, belts, label="belts")
    return c


@look("de boigne", "maratha regular")
def de_boigne(o, coat=RED, facing="broadcloth #24365e", trousers=WHITE, belts="leather #1e1814", sash="cotton #24365e", style="1785", **kw):
    drawers(o, trousers, .60, 1.8)
    o.tight("shirt", WHITE, "trunk", z=(7.4, 10.6), sag=.4)
    c = coatee(o, coat, facing, style=style, **kw)
    girdle(o, sash, height=10)
    crossbelts(o, belts)
    return c


@look("irregular cavalry", "purbiya rider", "skinner")
def irregular(o, coat="broadcloth #c9942e", sash="cotton #8a2424", edge="silk #e8d9a8" + SILK, trousers="cotton #ddd5c3", plastron=None, belt="leather #1e1814", **kw):
    churidar(o, trousers, t=.42, ring=(2.6, .5))
    c = alkhalak(o, coat, "knee", edge, plastron, **kw)
    cummerbund(o, sash, 13, side=65, length=26)
    if belt:
        o.sling(1, -75, 7.4, 5, belt, label="belts")
    return c


# ---------------------------------------------------------------- Marathas
@look("mavala")
def mavala(o, coat="cotton #c9b68c", breeches="cotton #a8895c", sash="cotton #a83a22", edge="cotton #7a2a1c", hem=5.0, necklace_=True, **kw):
    drawers(o, breeches, .58, 1.3)
    c = angarkha(o, coat, hem, "left", edge, pleat=14, flare=9, depth=2.6, **kw)
    cummerbund(o, sash, 10, side=-30, length=20, width=10)
    if necklace_:
        necklace(o, 9, .5, "wood #3a2416")
    return c


@look("dhalait", "peshwa soldier")
def dhalait(o, coat="cotton #b0542c", trousers=WHITE, sash="silk #7a1f2a" + SILK, ends="brocade #c9a45a", edge="silk #d8b25a" + SILK, **kw):
    churidar(o, trousers)
    c = angarkha(o, coat, "knee", "left", edge, parda=WHITE, border=edge, **kw)
    patka(o, sash, ends)
    necklace(o, 13, .42, "pearl", pendant="gold")
    return c


@look("peshwa", "sardar")
def peshwa(o, coat=WHITE, trousers=WHITE, sash="silk #b0502a" + SILK, ends="brocade #d0a850", edge="silk #a3341f" + SILK, shawl_="wool #8a2a3a", **kw):
    churidar(o, trousers)
    c = angarkha(o, coat, 2.0, "left", edge, parda="silk #d8a848" + SILK, pleat=20, flare=15, border=edge, **kw)
    patka(o, sash, ends)
    necklace(o, 15, .45, "pearl", pendant="gold")
    necklace(o, 22, .45, "pearl")
    if shawl_:
        shawl(o, "shoulder", shawl_, -1, 18, end="brocade #c9a45a")
    return c


@look("hetkari", "konkan marksman")
def hetkari(o, cloth="cotton #cfc4a8", vest="cotton #7a2f24", sash="cotton #b8862f", border="cotton #a3341f", **kw):
    dhoti(o, "fighting", cloth, border)
    c = waistcoat(o, vest, "waist", 3.5, "cotton #d8b25a", **kw)
    girdle(o, sash, height=9)
    necklace(o, 7, .5, "wood #3a2416")
    return c


@look("naik scout", "ramoshi")
def naik(o, coat="cotton #a8946c", cloth="cotton #b8a884", blanket="wool #2a241f", sash="cotton #7a3a2a", **kw):
    drawers(o, cloth, .46, 1.8)
    c = bandi(o, coat, "hip", .55, **kw)
    girdle(o, sash, height=8)
    ghongadi(o, "shoulder", blanket)
    return c


@look("bargir", "maratha horseman")
def bargir(o, coat=WHITE, trousers="cotton #8a3a2a", sash="cotton #c9a03a", edge="cotton #a3341f", **kw):
    churidar(o, trousers, t=.42)
    c = angarkha(o, coat, 3.4, "left", edge, pleat=16, flare=14, **kw)
    cummerbund(o, sash, 13, side=-50, length=26)
    return c


@look("rani's soldier", "jhansi woman")
def jhansi(o, sari="cotton #7a2440", border="silk #d0a040" + SILK, blouse="cotton #2f4a3a", sash="cotton #c9a03a", **kw):
    choli(o, blouse, border)
    c = nauvari(o, sari, border, **kw)
    girdle(o, sash, height=8)
    necklace(o, 9, .4, "pearl")
    necklace(o, 15, .5, "gold", pendant="gold", stone="lacquer #8a1420")
    for s in (1, -1):
        bangle(o, s, .955, "gold", n=3)
    return c


# ---------------------------------------------------------------- Bengal
@look("barqandaz")
def barqandaz(o, coat=WHITE, cloth=WHITE, sash="cotton #8a2a22", border="cotton #8a2a22", hem=6.2, **kw):
    dhoti(o, "short", cloth, border)
    c = bandi(o, coat, hem, flare=4, **kw)
    cummerbund(o, sash, 11, side=40, length=22)
    o.sling(1, -75, 7.4, 4, "leather #4a2a18", label="belts")
    return c


@look("paik")
def paik(o, armour="leather #4a2c1a", cloth="cotton #b9a27a", sash="cotton #a3241c", border="cotton #7a2a1c", **kw):
    dhoti(o, "fighting", cloth, border)
    c = leather_jack(o, armour, **kw)
    cummerbund(o, sash, 10, side=25, length=26)
    bazuband(o, 1, metal="brass"), bangle(o, 1, .93, "brass"), bangle(o, -1, .93, "brass")
    return c


@look("lathial")
def lathial(o, cloth=WHITE, border="cotton #a3241c", sash="cotton #a3241c", scarf=None, thread=True, vest=None, **kw):
    c = dhoti(o, "fighting", cloth, border, **kw)
    if vest:
        singlet(o, vest)
    girdle(o, sash, height=8)
    if thread and not vest:
        janeu(o)
    if scarf:
        shawl(o, "shoulder", scarf, 1, 10, length=24)
    return c


@look("dak runner")
def dak(o, coat="cotton #8a7a4a", cloth="cotton #cfc4a8", sash="cotton #a3241c", **kw):
    dhoti(o, "fighting", cloth, "cotton #7a2a1c")
    c = bandi(o, coat, 6.5, .5, closing="front", **kw)
    girdle(o, sash, height=8)
    letter_bag(o)
    chapras(o)
    bells(o, "belt", 7, z=7.75)
    return c


@look("fakir", "fakir rebel")
def fakir(o, gown="cotton #a8592c", cloth="cotton #a8693a", rope="wool #3a2c20", **kw):
    langot(o, cloth, 0)
    c = robe(o, gown, **kw)
    o.cord([o.spot(a, 7.95)[0] for a in range(-180, 180, 30)], .55, rope, closed=True, label="rope")
    necklace(o, 17, .75, "wood #4a2416")
    necklace(o, 26, .6, mats=["wood #4a2416", "wood #4a2416", "bone", "coral"])
    return c


@look("naga sannyasi", "sannyasi")
def sannyasi(o, cloth="cotton #b5652e", shawl_="cotton #b5652e", **kw):
    c = langot(o, cloth, 22)
    if shawl_:
        shawl(o, "shoulder", shawl_, 1, 16)
    necklace(o, 14, .8, "wood #4a2416")
    necklace(o, 24, .8, "wood #4a2416")
    for s in (1, -1):
        o.beads(ring_places(o, s, .24), .6, "wood #4a2416")
    return c


def ring_places(o, side, t, limb="arm"):
    """points round an arm or leg"""
    P, D = o.ring_out(o.arm_axis() if limb == "arm" else o.leg_axis(), [t], np.arange(0, 360, 30), side)
    return P[0]


# ---------------------------------------------------------------- Indian Army, volunteers, 20th century
@look("indian infantry 1914", "punjabi rifleman", "sikh 1914", "49th bengalee")
def infantry14(o, mat=KHAKI, trousers=None, puttees="wool #8a7a58", collar=3.0, belt=None, **kw):
    breeks(o, trousers or mat)
    if puttees:
        o.puttees(puttees, (.53, .99))
    c = khaki_kurta(o, mat, collar=collar, **kw)
    if belt:
        o.belt("waist", 5, belt)
    return c


@look("indian infantry 1942", "sikh 1942", "maratha light infantry", "vickers crew")
def infantry42(o, mat=KHAKI, shorts=None, rolled=True, hose="knit #8a7a58", puttees="wool #8a7a58", belt="canvas #a8986c", **kw):
    if hose:
        o.tight("hose", hose, "leg", (.56, .97), thick=.35, sag=.25)
    if puttees:
        o.puttees(puttees, (.86, 1.0), 4)
    c = bush_shirt(o, mat, rolled=rolled, hem=7.3, **kw)
    drawers(o, shorts or mat, .43, 5.0, label="shorts", band=3.0)
    if belt:
        o.belt("waist", 5.6, belt)
    return c


@look("jungle green", "bren crew", "burma 1944")
def jungle(o, mat="cotton #55603f", trousers=None, belt="canvas #6b7050", gaiters="canvas #7a7d5c", rolled=True, **kw):
    c = bush_shirt(o, mat, rolled=rolled, hem=7.3, **kw)
    pyjama(o, trousers or mat, .95, 4.0, waist=8.1, label="trousers")
    if gaiters:
        o.tight("gaiters", gaiters, "leg", (.86, 1.02), thick=.5)
    if belt:
        o.belt("waist", 5.6, belt)
    return c


@look("khaksar")
def khaksar(o, mat="cotton #a08a5c", trousers=None, badge="cotton #a3241c", belt="leather #4a2c1a", **kw):
    shalwar(o, trousers or mat, 5, cuff=0, crotch=6)
    c = kurta(o, mat, 5.2, 0, 16, belt="waist", pockets=2, straps=True, **kw)
    o.collar(c, 2.6, 6, mat, point=1.5)
    o.belt("waist", 5, belt)
    if badge:                                                   # red armband with the word of brotherhood
        o.band("RArm", .27, 8, badge, thick=.12, label="badge")
        o.band("RArm", .27, 1.2, "cotton #e8e2d2", thick=.18, label="badge")
    return c


@look("prati sarkar", "congress volunteer")
def prati(o, mat=WHITE, cloth=WHITE, legs="dhoti", belt=None, waistcoat_=None, **kw):
    if legs == "dhoti":
        dhoti(o, "long", cloth, None)
    else:
        pyjama(o, cloth)
    c = kurta(o, mat, 5.0, 2.2, 18, buttons="bone", **kw)
    if waistcoat_:
        waistcoat(o, waistcoat_, "hip", .4, buttons="horn")
    if belt:
        o.belt("waist", 4.5, belt)
    return c


@look("mukti bahini")
def mukti(o, lungi_="cloth", shirt="cotton #7a8468", vest=None, scarf="cotton #a3341f", **kw):
    c = lungi(o, "cotton #3f5570" if lungi_ == "cloth" else lungi_, tucked=kw.pop("tucked", True))
    if vest:
        singlet(o, vest)
    else:
        c = bush_shirt(o, shirt, rolled=True, tucked=False, hem=6.9, straps=False, **kw)
    if scarf:
        shawl(o, "waist", scarf, 1, 9, length=22)
    return c


@look("shikari")
def shikari(o, mat="cotton #6f7048", trousers="cotton #7a6a48", shawl_=None, belt="leather #4a2c1a", **kw):
    breeks(o, trousers)
    o.puttees("wool #6b6040", (.53, .99))
    c = kurta(o, mat, 5.0, 3, 16, belt="waist", pockets=2, **kw)
    o.belt("waist", 5, belt)
    if shawl_:
        shawl(o, "shoulder", shawl_)
    return c


def breeks(o, mat=KHAKI, length=.62, wide=4.0, seed=0, label="trousers"):
    """loose drill knickerbockers, tucked into the puttees"""
    c = o.legs(label, mat, waist=8.0, length=length, ease={0: 2.6, .25: wide, .48: wide, .56: 1.6, length: .6}, crotch=4, full=(1.06, 1.12), slack=1.06, wear=False)
    fan_folds(o, c, .7, seed)
    rumple(o, c, 1.2, seed=seed, knee=1.6)
    put_on(o, c)
    return c


def singlet(o, mat="cotton #ddd8ca", seed=0, label="vest"):
    """knitted sleeveless vest (ganji)"""
    c = o.top(label, mat, hem=7.4, ease=dict(chest=.5, waist=.9, hip=1.0), straight=.2, sleeve=None, armhole=-1.5, neck=(11, 5), full=(1.02, 1, 1.02), pins=("neck", "armhole", "hem"), wear=False)
    rumple(o, c, .8, belt=7.9, seed=seed, drag=.6)
    put_on(o, c)
    bind(o, c, None, .8, ("neck", "armhole", "hem"))
    return c
