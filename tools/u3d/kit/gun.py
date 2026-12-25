"""Artillery from 1450 to 1960: barrels, reliefs, wheels, carriages, beds, modern guns, tools. How to use it: GUIDE_gun.md.
In a gun file EVERY length is in CENTIMETRES, also when you use the shapes of core (box, tube, plate ...). The rig functions at the end
(field_gun, bombard, modern_gun) turn the finished gun into units; units(part) does it for a loose piece.
Muzzle +X, left +Y, up +Z. x = 0 of a barrel is the rear edge of its base ring (breech face of a modern gun)."""
import math
import bpy
import numpy as np
from . import mat
from .core import *
from .core import box as _box, plate as _plate
from .figure import Figure
from .sdf import Sculpt

IRON = "castiron"                                               # black painted ironwork of carriages
AGED = "oak #6f5a40 rough=.8 dirt=.6 wear=.5"                   # weathered bare timber


def units(p):
    """centimetres -> units (points and texture)"""
    q = p.scale(CM)
    q.uv = q.uv * CM
    return q


def lerp(a, b, t):
    return a + (b - a) * t


def V(*a):
    return np.array(a, float)


def crisp(p, angle=26, narrow=1.3):
    """hard edges for machined parts: smooth shading stops where the surface bends more than angle. Only strips narrower than narrow (cm) keep their worn edge, wide faces stay clean"""
    from .figure import curvature
    q = p.copy()
    q.v = q.v * CM
    e, c = curvature(q)
    q.v = p.v.copy()
    q.at["edge"], q.at["cav"] = np.maximum(e, q.at.get("edge", 0)), np.maximum(c, q.at.get("cav", 0))
    q.sm[:] = True
    q = q.through(("EDGE_SPLIT", dict(split_angle=math.radians(angle), use_edge_sharp=False)))
    lab, ln = np.arange(len(q.v)), np.diff(q.fs)                # patches of faces that hang together
    own = np.repeat(np.arange(len(ln)), ln)
    for _ in range(60):
        f = np.minimum.reduceat(lab[q.lv], q.fs[:-1])
        new_ = lab.copy()
        np.minimum.at(new_, q.lv, f[own])
        new_ = new_[new_]
        if (new_ == lab).all():
            break
        lab = new_
    t, o = q.tris()
    A = np.linalg.norm(np.cross(q.v[q.lv[t[:, 1]]] - q.v[q.lv[t[:, 0]]], q.v[q.lv[t[:, 2]]] - q.v[q.lv[t[:, 0]]]), axis=1) / 2
    area = np.bincount(lab[q.lv[t[:, 0]]], A, len(q.v))
    lo, hi = np.full((len(q.v), 3), 1e9), np.full((len(q.v), 3), -1e9)
    np.minimum.at(lo, lab, q.v)
    np.maximum.at(hi, lab, q.v)
    wide = area / np.maximum(np.linalg.norm(hi - lo, axis=1), 1e-6) > narrow
    q.at["edge"] = np.where(wide[lab], 0, np.maximum(q.at["edge"], .35))
    return q


def box(x, y, z, mat="steel", bevel=0.0, center=True):
    """core.box with crisp edges"""
    p = _box(x, y, z, mat, bevel, center)
    return crisp(p) if bevel else p


def plate(outline, thick=.5, mat="steel", holes=(), bevel=0.0, plane="xz", center=True, seg=1):
    """core.plate with crisp edges"""
    o = np.asarray(outline, float)
    o = o[np.linalg.norm(o - np.roll(o, 1, 0), axis=1) > 1e-6]
    p = _plate(o, thick, mat, holes, bevel, plane, center, seg)
    return crisp(p) if bevel else p


# ================================================================ finishes
def patch(m):
    """a mat.Net around an existing material"""
    n = object.__new__(mat.Net)
    n.m, n.t, n.memo = m, m.node_tree, {}
    n.shader = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")
    return n


def define(name, fn):
    """mat.define, but the material exists at once (else a bevel makes an empty one of that name first)"""
    mat.define(name, fn)
    if name not in bpy.data.materials or not bpy.data.materials[name].get("kit"):
        old = bpy.data.materials.get(name)
        if old:
            old.name = "old"
        mat.make(name)
    return name


def weathered(base, earth="#6b5a44"):
    """the same material that also shows the attributes mud and soot (0-1 per point)"""
    name = "%s |%s" % (base, earth)

    def fn(nm):
        m = mat.make(base).copy()
        n = patch(m)
        a, b = n.noise(1.6, 7, .7, seed=5), n.noise(13, 5, .75, seed=6)
        mu, so = n.attr("mud", "Fac"), n.attr("soot", "Fac")
        k = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", a, .5), 1.5), n.math("MULTIPLY", n.math("SUBTRACT", b, .5), .7))
        f = n.math("MULTIPLY", n.ramp(n.math("ADD", mu, n.math("MULTIPLY", k, n.ramp(mu, 0, .25))), .22, .88), .93)
        g = n.math("MULTIPLY", n.ramp(n.math("ADD", so, n.math("MULTIPLY", k, n.math("MULTIPLY", so, .8))), .15, .95), .88)
        s = n.shader

        def over(sock, dirt, black):
            i = s.inputs[sock]
            old = i.links[0].from_socket if i.links else (tuple(i.default_value) if hasattr(i.default_value, "__len__") else i.default_value)
            if sock == "Base Color":
                new = n.mix(g, n.mix(f, old, dirt), black)
            else:
                new = n.put("ShaderNodeMapRange", None, 0, i0=f, i1=0, i2=1, i3=old, i4=dirt)
                new = n.put("ShaderNodeMapRange", None, 0, i0=g, i1=0, i2=1, i3=new, i4=black)
            n.t.links.new(new, i)
        e = mat.rgb(earth)
        over("Base Color", n.mix(n.ramp(b, .3, .7), mat.shade(e, .7), mat.shade(e, 1.3)), (.008, .007, .006))
        over("Roughness", .95, .75)
        over("Metallic", 0.0, 0.0)
        for k in ("Coat Weight",):
            over(k, 0.0, 0.0)
        return m
    return define(name, fn)


def bronze(color="#a87a42", patina=.25, polish=.4, rough=.36, green="#86937e", tarnish=.35, seed=0):
    """gun metal. tarnish: brown oxide 0-1; patina: green 0 (in use) - .5 (neglected) - 1 (old monument); polish: bright worn edges. Returns a material name"""
    name = "gunbronze %s %s %s %s %s %s %s" % (color, patina, polish, rough, green, tarnish, seed)

    def fn(nm):
        n = mat.Net(nm)
        c, gr = mat.rgb(color), mat.rgb(green)
        ox = mat.toward(mat.toward(mat.shade(c, .30), (.03, .022, .014), .45), mat.shade(gr, .16), min(1, patina * 1.3))
        a, b, fi = n.noise(.9, 7, .68, dist=.5, seed=seed), n.noise(4.5, 6, .72, seed=seed + 2), n.noise(26, 4, .7, seed=seed + 1)
        run = n.noise(2.6, 5, .7, vec=n.rest((1.5, 1.5, .18), seed))
        cav, ed = n.attr("cav", "Fac"), n.attr("edge", "Fac")
        rub = n.math("SUBTRACT", 1, n.math("MULTIPLY", n.ramp(ed, .08, .45), polish))
        mixn = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", a, .5), 1.2), n.math("MULTIPLY", n.math("SUBTRACT", b, .5), .8))
        t = n.math("MULTIPLY", n.ramp(n.math("ADD", mixn, min(1.0, tarnish + .75 * patina)), .15, .85), rub, clamp=True)
        k = n.math("ADD", mixn, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", run, .5), .8), n.math("MULTIPLY", n.ramp(cav, .02, .4), .6)))
        f = n.math("MULTIPLY", n.ramp(n.math("ADD", k, patina * 1.3), .32, .85), n.mix(min(1, max(0, patina * 2 - 1)), rub, 1) if patina > .5 else rub, clamp=True)
        col = n.mix(n.ramp(a, .3, .72), mat.shade(c, 1.12), mat.shade(c, .62))
        col = n.mix(n.math("MULTIPLY", t, .92), col, n.mix(n.ramp(b, .3, .7), mat.shade(ox, .7), mat.shade(ox, 1.7)))
        col = n.mix(n.math("MULTIPLY", n.ramp(ed, .06, .45), polish), col, mat.toward(mat.shade(c, 1.5), (.95, .8, .5), .25))
        pc = n.mix(n.ramp(b, .3, .75), mat.shade(gr, .55), mat.shade(gr, 1.1))
        pc = n.mix(n.math("MULTIPLY", n.ramp(a, .40, .75), .7), pc, mat.toward(mat.shade(gr, .7), (.16, .14, .08), .6))
        pc = n.mix(n.math("MULTIPLY", n.ramp(run, .48, .75), .55), pc, mat.shade(gr, .28))
        col = n.mix(n.math("MULTIPLY", f, .95), col, pc)
        col = n.mix(n.math("MULTIPLY", n.ramp(cav, .03, .4), .7), col, (.012, .011, .008))
        ro = n.math("ADD", n.math("ADD", rough - .16, n.math("MULTIPLY", a, .26)), n.math("ADD", n.math("ADD", n.math("MULTIPLY", f, .4), n.math("MULTIPLY", t, .1)), n.math("MULTIPLY", n.math("SUBTRACT", fi, .5), .12)), clamp=True)
        nm_ = n.bump(n.math("ADD", n.math("MULTIPLY", fi, .4), n.math("MULTIPLY", b, .6)), .12 + .2 * patina, .02)
        return n.finish(col, ro, n.math("SUBTRACT", 1, n.ramp(f, .05, .5, 0, .92)), nm_)
    return define(name, fn)


def painted(color="#5f6b3e", wear=.45, dirt=.35, rough=.68, grain=1.0, bare="#75644b", seed=0, fade=.35):
    """oil paint on wood: grain shows through, edges rubbed to the wood, sun-bleached on top. Returns a material name"""
    name = "woodpaint %s %s %s %s %s %s %s %s" % (color, wear, dirt, rough, grain, bare, seed, fade)

    def fn(nm):
        n = mat.Net(nm)
        c, w = mat.rgb(color), mat.rgb(bare)
        v = n.uv((.12, 1))
        ring_, fib = n.noise(6, 6, .65, vec=v, dist=1.6), n.noise(38, 3, .6, vec=v)
        a, b = n.noise(1.0, 6, .65, seed=seed), n.noise(8, 6, .75, seed=seed + 4)
        col = n.mix(n.ramp(a, .3, .7), mat.shade(c, .72), mat.toward(mat.shade(c, 1.2), (.5, .5, .45), .05))
        up = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.put("ShaderNodeNewGeometry", None, "Normal"))
        col = n.mix(n.math("MULTIPLY", n.ramp(up, .3, 1), n.math("MULTIPLY", n.ramp(b, .3, .7), fade)), col, mat.toward(mat.shade(c, 1.4), (.45, .43, .37), .25))
        col = n.mix(n.math("MULTIPLY", n.ramp(fib, .5, .75), .3 * grain), col, mat.shade(c, .35))
        ch = n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .16, .5), 1.3), n.ramp(ring_, .66, .8, 0, .5)), n.ramp(b, .42, .6))
        ch = n.math("MULTIPLY", ch, min(1, wear * 1.6), clamp=True)
        col = n.mix(ch, col, n.mix(n.ramp(fib, .4, .7), mat.shade(w, 1.1), mat.shade(w, .5)))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .7), col, (.012, .011, .008))
        col = mat.grime(n, col, dirt, seed)
        nm_ = n.bump(n.math("SUBTRACT", n.math("ADD", n.math("MULTIPLY", fib, .5), n.math("MULTIPLY", ring_, .5)), n.math("MULTIPLY", ch, .8)), .28 * grain, .015)
        return n.finish(col, n.math("ADD", rough - .1, n.math("MULTIPLY", a, .25), clamp=True), 0, nm_, Specular_IOR_Level=.3)
    return define(name, fn)


def dab(p, name, fn):
    """paints an attribute (mud, soot, cav, edge) on the points: fn(points in cm) -> 0..1"""
    q = p.copy()
    q.at[name] = np.maximum(q.at.get(name, 0), np.clip(np.asarray(fn(q.v), float) * np.ones(len(q.v)), 0, 1))
    return q


# ================================================================ small ironwork
def ease(P, b=.25, support=True, angle=28, mid=True):
    """rounds the corners (sharper than angle) of a line (n,2) or (n,3) by b. support: points that keep flat faces flat (convex: only at corners that stick out of a turned part); mid=False: plain chamfers"""
    P = np.asarray(P, float)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > min(.03, b * .15)]
    keep[-1] = True
    P = P[keep]
    out = [P[0]]
    for i in range(1, len(P) - 1):
        p = P[i]
        d0, d1 = P[i - 1] - p, P[i + 1] - p
        l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1)
        u0, u1 = d0 / l0, d1 / l1
        if -u0 @ u1 > math.cos(math.radians(angle)):
            out.append(p)
            continue
        e = min(b, l0 * .42, l1 * .42)
        flat = support is True or support == "convex" and d0[0] * d1[1] - d0[1] * d1[0] > 0
        if flat and l0 > 6 * e:
            out.append(p + u0 * e * 2.6)
        out += [p + u0 * e, p + (u0 + u1) * e * .27, p + u1 * e] if mid else [p + u0 * e * .8, p + u1 * e * .8]
        if flat and l1 > 6 * e:
            out.append(p + u1 * e * 2.6)
    return np.array(out + [P[-1]])


def turned(profile, seg=32, mat=IRON, axis="x", b=.2, caps=False, mid=True):
    """lathe with eased corners: profile [(position along the axis, radius), ...]; mid=False: chamfers only (fewer triangles)"""
    return lathe(ease(np.asarray(profile, float), b, mid=mid)[:, ::-1], seg, mat, axis, caps)


def rod(P, r, mat=IRON, seg=10, caps=True, up=None):
    """round bar with the grain along it"""
    p = tube(np.asarray(P, float), r, seg, mat, caps, up=up)
    p.uv = p.uv[:, ::-1]
    return p


def beam(a, b, w, h, mat, bevel=.5, up=(0, 0, 1)):
    """squared timber from a to b, w wide, h high, grain along it"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    return slab([(L, h / 2), (0, h / 2)], [(L, -h / 2), (0, -h / 2)], w, mat, min(bevel, w * .2, h * .2), 1).aim(a, b, up)


def slab(E, F, t, mat="oak", b=.7, rows=5):
    """solid plank of thickness t (across Y) between an upper line E and a lower line F [(x, z)], equal numbers of points, from the front to the rear; eased, rubbed edges, grain along"""
    E, F = np.asarray(E, float), np.asarray(F, float)
    for k in (0, 1):                                            # a row close to each end keeps the worn edge narrow
        d = np.linalg.norm(E[1] - E[0])
        if d > 5 * b:
            E, F = (np.insert(q, 1, lerp(q[0], q[1], 2.6 * b / d), 0) for q in (E, F))
        E, F = E[::-1], F[::-1]
    l = np.linalg.norm(F - E, axis=1)[:, None]
    v = np.concatenate([np.array([b, b * 3.2]) / l, np.linspace(.2, .8, rows) * np.ones((len(E), 1)), 1 - np.array([b * 3.2, b]) / l], 1)
    v = np.sort(np.clip(v, 0, 1), 1)
    n, h = v.shape[1], t / 2
    i = max(0, h - 3.2 * b)                                     # across the narrow sides
    y = np.concatenate([[i, h - b], np.full(n, h), [h - b, i, -i, -h + b], np.full(n, -h), [-h + b, -i]])
    w = np.concatenate([0 * l, 0 * l, v, 0 * l + 1, 0 * l + 1, 0 * l + 1, 0 * l + 1, v[:, ::-1], 0 * l, 0 * l], 1)
    ed = np.zeros(len(y))
    ed[[1, 2, n + 1, n + 2, n + 5, n + 6, 2 * n + 5, 2 * n + 6]] = .6
    Q = np.zeros((len(E), len(y), 3))
    Q[..., 1] = y
    Q[..., 0::2] = E[:, None] + (F - E)[:, None] * w[..., None]
    c = Q.mean(1, keepdims=True)
    k = 1 - 2 * b / np.maximum(np.ptp(Q, axis=1, keepdims=True), 4 * b)
    j = min(2, len(E) - 1)
    d = lambda i, j: (Q[i] - Q[j]).mean(0) / max(1e-6, np.linalg.norm((Q[i] - Q[j]).mean(0)))
    Q = np.concatenate([(c + (Q - c) * k)[:1] + d(0, j) * b, Q, (c + (Q - c) * k)[-1:] + d(-1, -1 - j) * b])
    p = grid(Q, wrap=True, mat=mat, caps=True)
    m = len(E) + 1
    p.uv[:m * len(y) * 4] = p.uv[:m * len(y) * 4, ::-1]
    e = np.tile(ed, (len(Q), 1))
    e[[0, 1, -2, -1]] = .6
    p.at["edge"] = np.concatenate([e.ravel(), np.full(len(p.v) - e.size, .25)])
    return p


HEAD = {}


def bolt(d=2.0, kind="dome", mat=IRON):
    """head of a bolt, nut or nail standing on z = 0 (kind dome flat hex square rose nut, boss = dome on a washer plate)"""
    k = (round(d, 3), kind, mat)
    if k not in HEAD:
        r = d / 2
        if kind in ("dome", "flat"):
            h = d * (.45 if kind == "dome" else .18)
            p = lathe(([(r, 0), (r * .92, h * .5), (r * .55, h * .9), (0, h)] if d > 2 else [(r, 0), (r * .75, h * .8), (0, h)]) if kind == "dome" else [(r, 0), (r * .95, h), (0, h)], 10 if d > 3 else 8 if d > 2 else 6, mat)
        elif kind == "boss":
            p = lathe([(r, 0), (r * .96, d * .09), (r * .56, d * .13), (r * .52, d * .28), (r * .3, d * .37), (0, d * .39)], 14, mat)
        elif kind == "rose":
            p = lathe([(r, 0), (r * .92, d * .14), (r * .5, d * .36), (0, d * .46)], 6, mat).flat()
        else:
            n = 4 if kind == "square" else 6
            h = d * .55
            p = lathe([(r * 1.12, 0), (r * 1.12, h * .8), (r * .95, h), (0, h)], n, mat).flat()
            if kind == "nut":
                p = lathe([(r * 1.35, 0), (r * 1.35, d * .1), (0, d * .1)], 12, mat).flat() + p.move(0, 0, d * .1) + lathe([(r * .55, 0), (r * .55, d * .95), (r * .4, d * 1.02), (0, d * 1.02)], 8, mat)
        HEAD[k] = p
    return HEAD[k]


def studs(P, normal=(0, 0, 1), d=2.0, kind="dome", mat=IRON, turn=0.0):
    """bolt heads at many points; normal: one for all or one each"""
    P = np.asarray(P, float).reshape(-1, 3)
    N = np.asarray(normal, float) * np.ones((len(P), 1))
    b = bolt(d, kind, mat)
    out = []
    for i, (p, n) in enumerate(zip(P, N)):
        n = n / np.linalg.norm(n)
        f = frame(n, (0, 0, 1) if abs(n[2]) < .9 else (1, 0, 0))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1) @ rot("z", turn + 37 * i * (kind != "square")), p
        out.append(b.xf(m))
    return join(out)


def along(P, step, inset=0.0):
    """points every step cm along a line (evenly, inset from both ends)"""
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(1, int(round((s[-1] - 2 * inset) / step)))
    t = np.linspace(inset, s[-1] - inset, n + 1)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


def strap(P, up, w=5.0, t=.6, mat=IRON, nails=0.0, nail=1.8, kind="dome", end=0.0, closed=False):
    """flat iron along the points P, up = direction (or directions) away from the wood. nails: distance between nails. end: > 0 rounded ends"""
    P = np.asarray(P, float)
    n = len(P)
    U = np.asarray(up, float) * np.ones((n, 1))
    o = np.array([(-.5, 0), (.5, 0), (.5, .7), (.42, 1), (-.42, 1), (-.5, .7)]) * (w, t)
    sc = np.ones((n, 2))
    if end and not closed:
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        e = np.minimum(s, s[-1] - s) / (w * .5)
        sc[:, 0] = np.sqrt(np.clip(1 - (1 - np.clip(e, 0, 1)) ** 2, .06, 1))
    p = sweep(P, o, mat, up=U, scale=sc, closed=closed)
    if nails:
        q = along(P if not closed else np.concatenate([P, P[:1]]), nails, nails * .5 if not closed else 0)
        q = q[:-1] if closed else q
        ix = [int(np.argmin(np.linalg.norm(P - k, axis=1))) for k in q]
        p = p + studs(q + U[ix] / np.linalg.norm(U[ix], axis=1, keepdims=True) * t * .95, U[ix], nail, kind, mat)
    return p


def hoop(center, axis, w, h, width=5.0, t=.7, mat=IRON, r=1.0, nails=0, nail=1.8, kind="dome"):
    """iron band round a squared timber w wide, h high; axis = direction of the timber"""
    f = frame(axis)
    q = rrect(w, h, r)
    P = np.asarray(center, float) + q[:, :1] * f[:, 1] + q[:, 1:] * f[:, 2]
    d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    N = d[:, 1:] * f[:, 1] - d[:, :1] * f[:, 2]
    p = strap(P, N, width, t, mat, closed=True)
    if nails:
        out = []
        for s in (-1, 1):
            for i in range(nails):
                y = (i + .5) / nails - .5
                out.append((np.asarray(center, float) + f[:, 1] * s * (w / 2 + t) + f[:, 2] * y * h * .8, f[:, 1] * s))
        p = p + studs([a for a, _ in out], np.array([b for _, b in out]), nail, kind, mat)
    return p


def rrect(w, h, r, n=4):
    """rounded rectangle, counter-clockwise"""
    out = []
    for cx, cy, a in ((w / 2 - r, -h / 2 + r, -90), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180)):
        for t in np.radians(np.linspace(a, a + 90, n)):
            out.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return np.array(out)


def ringbolt(at, normal, d=9.0, wire=1.4, mat=IRON, hang=(0, 0, -1), plate_d=5.0):
    """eye bolt with a loose ring hanging from it"""
    at, n = np.asarray(at, float), np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    f = frame(n)
    t = np.linspace(0, 2 * np.pi, 13)[:-1]
    e = d * .24
    eye = tube(at + n * (e + .3) + np.cos(t)[:, None] * n * e + np.sin(t)[:, None] * f[:, 1] * e, wire * .48, 7, mat, closed=True)
    h = np.asarray(hang, float)
    h = h - n * (h @ n) * .55
    h = h / np.linalg.norm(h)
    c = at + n * (e * 1.75 + .3) + h * (d / 2 - wire * .3)
    s = f[:, 1] if abs(h @ f[:, 1]) < .5 else f[:, 2]
    t = np.linspace(0, 2 * np.pi, 21)[:-1]
    r = tube(c + np.cos(t)[:, None] * h * d / 2 + np.sin(t)[:, None] * np.cross(h, n if abs(h @ n) < .9 else s) * d / 2, wire * .5, 7, mat, closed=True)
    return eye + r + studs([at], n, plate_d, "flat", mat)


def cord(P, r=1.5, mat="rope", pitch=9.0):
    """twisted rope of three strands as one light mesh along the points P; r: radius, pitch: length of a twist in radii"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    n = max(8, int(L / (r * pitch / 6.5)))
    P = along(path(P, 4 * n) if len(P) < 30 else P, L / n)
    a = np.arange(9) * 2 * np.pi / 9
    q = np.where(np.arange(9) % 3 == 0, .66, 1.04) * r
    p = sweep(P, np.stack([np.cos(a) * q, np.sin(a) * q], 1), mat, twist=360 * L / (r * pitch))
    c = np.tile(np.where(np.arange(9) % 3 == 0, .55, 0.0), len(P))
    p.at["cav"] = np.concatenate([c, np.zeros(len(p.v) - len(c))])
    return p


def chain(P, link=5.0, wire=.8, mat=IRON):
    """links along a line of points"""
    P = path(P, 40) if len(P) < 40 else np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    pitch = link - 2 * wire
    n = max(2, int(round(L / pitch)))
    Q = path(P, n + 1)
    a, w = link / 2, link * .34
    t = np.linspace(0, 2 * np.pi, 11)[:-1]
    o = np.stack([np.sign(np.cos(t)) * (np.abs(np.cos(t)) ** .7) * (a - wire / 2), np.sin(t) * (w - wire / 2) * 1.0, 0 * t], 1)
    one = tube(o, wire / 2, 6, mat, closed=True)
    return join([one.rot("x", 90 * (i % 2) + 20).aim((Q[i] + Q[i + 1]) / 2, Q[i + 1] + (Q[i + 1] - Q[i]) * .5) for i in range(n)])


def hook(at, d=(1, 0, 0), up=(0, 0, 1), size=8.0, wire=1.4, mat=IRON):
    """open hook growing from at in direction d, tip turned to up"""
    f = frame(d, up)
    Q = path([(-.05, 0), (.45, -.05), (.85, .05), (1.0, .38), (.8, .66), (.55, .62)], 18) * size
    return tube(np.asarray(at, float) + Q[:, :1] * f[:, 0] + Q[:, 1:] * f[:, 2], np.linspace(1, .55, 18) * wire * .55, 8, mat)


def threaded(d=5.0, L=30.0, pitch=1.4, mat="steel", seg=14):
    """screw spindle along +Z from 0 to L"""
    n = max(4, int(L / pitch * 4))
    z = np.linspace(0, L, n)
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    w = np.abs(((z[:, None] / pitch - t[None] / 2 / np.pi) % 1) * 2 - 1)
    r = d / 2 * (1 - .13 * np.clip((w - .25) * 2, 0, 1))
    P = np.stack([r * np.cos(t), r * np.sin(t), np.repeat(z[:, None], seg, 1)], -1)
    return grid(P, wrap=True, mat=mat, caps=True)


def handwheel(d=30.0, spokes=4, rim=2.2, mat=IRON, handle=True, dish=.12, grip="walnut"):
    """hand wheel in the yz plane, axis +X, handle towards +X"""
    t = np.linspace(0, 2 * np.pi, 41)[:-1]
    R = d / 2 - rim / 2
    p = [tube(np.stack([0 * t + d * dish, R * np.cos(t), R * np.sin(t)], 1), rim / 2, 10, mat, closed=True), turned([(-d * .08, 0), (-d * .08, d * .085), (d * .06, d * .085), (d * .06, 0)], 16, mat)]
    for i in range(spokes):
        a = 2 * np.pi * i / spokes + .3
        e = V(0, math.cos(a), math.sin(a))
        p.append(tube(path([e * d * .06, e * R * .5 + V(d * dish * .25, 0, 0), e * R + V(d * dish, 0, 0)], 7), np.linspace(1.1, .75, 7) * rim * .48, 8, mat))
    if handle:
        p.append(turned([(0, 0), (0, rim * .5), (1, rim * .62), (d * .16, rim * .78), (d * .3, rim * .6), (d * .32, 0)], 12, grip).move(d * dish, R * math.cos(1.1), R * math.sin(1.1)))
    return join(p)


def gear(r=20.0, w=3.0, a0=0.0, a1=360.0, tooth=2.0, depth=1.4, rim=4.0, mat="steel"):
    """toothed ring or arc in the xz plane round the origin (thickness w along Y), angles in degrees from +X upwards"""
    n = max(3, int(round(math.radians(a1 - a0) * r / tooth)))
    a = np.radians(np.linspace(a0, a1, n * 4 + 1))
    out = np.stack([np.cos(a), np.sin(a)], 1) * np.where(np.isin(np.arange(n * 4 + 1) % 4, (1, 2)), r, r - depth)[:, None]
    full = a1 - a0 > 359.9
    if full:
        inner = np.stack([np.cos(a[:-1]), np.sin(a[:-1])], 1)[::4] * (r - depth - rim)
        return plate(out[:-1], w, mat, holes=[inner])
    b = a[::-4]
    return plate(np.concatenate([out, np.stack([np.cos(b), np.sin(b)], 1) * (r - depth - rim)]), w, mat)


# ================================================================ drawings in relief: coats of arms, scrolls, letters
class Shape:
    """a drawing made of swelling lines and areas; y up, x to the right. Used by relief() to raise or engrave metal and wood.
    line(points, w): w = full width, one number or several from start to end. area(points): filled outline. h: height 0-1. cut=True engraves"""

    def __init__(self):
        self.seg, self.areas = [], []

    def line(self, P, w=.1, h=1.0, cut=False, n=0, closed=False):
        P = np.asarray(P, float)
        P = path(P, n or max(8, len(P) * 5), closed) if len(P) > 2 or closed else P
        if closed:
            P = np.concatenate([P, P[:1]])
        w = np.atleast_1d(np.asarray(w, float))
        r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(w)), w) / 2 if len(w) > 1 else np.full(len(P), w[0] / 2)
        self.seg.append(np.c_[P[:-1], P[1:], r[:-1], r[1:], np.full(len(P) - 1, h), np.full(len(P) - 1, float(cut))])
        return self

    def area(self, P, h=.6, edge=.06, cut=False, smooth=0):
        """P: one outline or a list of outlines (holes by the even-odd rule). edge = width of the rounded border"""
        L = [np.asarray(q, float) for q in (P if np.ndim(P[0][0]) else [P])]
        self.areas.append(([path(q, smooth, True) if smooth else q for q in L], h, edge, cut))
        return self

    def disc(self, c, r, h=1.0, cut=False):
        self.seg.append(np.array([[c[0], c[1], c[0] + 1e-6, c[1], r, r, h, float(cut)]]))
        return self

    def circle(self, c, r, w=.05, h=1.0, cut=False, a0=0, a1=360):
        t = np.radians(np.linspace(a0, a1, max(8, int((a1 - a0) / 15)) + 1))
        P = np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)
        k = len(P) - 1
        self.seg.append(np.c_[P[:-1], P[1:], np.full((k, 2), w / 2), np.full(k, h), np.full(k, float(cut))])
        return self

    def add(self, o, at=(0, 0), scale=1.0, turn=0.0, flip=False, h=1.0):
        """another drawing put into this one"""
        a = math.radians(turn)
        M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.diag([-1 if flip else 1, 1]) * scale
        f = lambda q: q @ M.T + np.asarray(at, float)
        for s in o.seg:
            self.seg.append(np.c_[f(s[:, :2]), f(s[:, 2:4]), s[:, 4:6] * scale, s[:, 6:7] * h, s[:, 7:]])
        for L, hh, e, c in o.areas:
            self.areas.append(([f(q) for q in L], hh * h, e * scale, c))
        return self

    def warp(self, fn):
        """bends the drawing: fn(points (n, 2)) -> points"""
        o = Shape()
        o.seg = [np.c_[fn(s[:, :2]), fn(s[:, 2:4]), s[:, 4:]] for s in self.seg]
        o.areas = [([fn(np.asarray(q, float)) for q in L], h, e, c) for L, h, e, c in self.areas]
        return o

    def both(self):
        """mirrored left and right"""
        o = Shape()
        o.seg, o.areas = list(self.seg), list(self.areas)
        return self.add(o, flip=True)

    def bounds(self):
        P = [np.concatenate([s[:, :2] - s[:, 4:5], s[:, :2] + s[:, 4:5], s[:, 2:4] - s[:, 5:6], s[:, 2:4] + s[:, 5:6]]) for s in self.seg] + [q for a in self.areas for q in a[0]]
        P = np.concatenate(P)
        return P.min(0), P.max(0)

    def fit(self, height=None, width=None):
        """scaled to a height or width and centred on the origin"""
        lo, hi = self.bounds()
        s = height / (hi[1] - lo[1]) if height else width / (hi[0] - lo[0])
        return Shape().add(self, -(lo + hi) / 2 * s, s)

    def height(self, X, Y, far):
        """height 0-1 at points; below 0 outside; second result: engraved depth 0-1"""
        Q = np.stack([X.ravel(), Y.ravel()], 1)
        H, C = np.full(len(Q), -9.0), np.zeros(len(Q))
        near = lambda P, m: np.nonzero(((Q > P.min(0) - m) & (Q < P.max(0) + m)).all(1))[0]

        def dist(A, D, m):                                      # nearest point on a few pieces, only for points close to them
            i = near(np.concatenate([A, A + D]), m)
            q = Q[i][:, None]
            t = np.clip(((q - A) * D).sum(2) / np.maximum((D * D).sum(1), 1e-12), 0, 1)
            return i, t, np.linalg.norm(q - A - t[..., None] * D, axis=2)
        S = np.concatenate(self.seg) if self.seg else np.zeros((0, 8))
        for g in range(0, len(S), 12):
            part = S[g:g + 12]
            i, t, e = dist(part[:, :2], part[:, 2:4] - part[:, :2], part[:, 4:6].max() + 1.5 * far)
            if not len(i):
                continue
            r = np.maximum(part[:, 4] + (part[:, 5] - part[:, 4]) * t, far * .3)
            k = 1 - (e / r) ** 2
            k = np.where(k < 0, np.maximum(k, (r - e) / far), k)
            cut = part[:, 7] > 0
            if (~cut).any():
                H[i] = np.maximum(H[i], np.where(k > 0, k * part[:, 6], k)[:, ~cut].max(1))
            if cut.any():
                C[i] = np.maximum(C[i], (np.clip(k, 0, 1) * part[:, 6])[:, cut].max(1))
        for L, h, edge, cut in self.areas:
            d, inside = np.full(len(Q), 1e9), np.zeros(len(Q), bool)
            m = max(edge, 1.5 * far)
            for q in L:
                a, b = q, np.roll(q, -1, 0)
                for g in range(0, len(a), 8):
                    A, D = a[g:g + 8], (b - a)[g:g + 8]
                    i, _, e = dist(A, D, m)
                    if len(i):
                        d[i] = np.minimum(d[i], e.min(1))
                    y0, y1 = A[:, 1], A[:, 1] + D[:, 1]
                    i = np.nonzero((Q[:, 1] >= min(y0.min(), y1.min())) & (Q[:, 1] <= max(y0.max(), y1.max())))[0]
                    c = (y0 > Q[i, 1:]) != (y1 > Q[i, 1:])
                    x = A[:, 0] + (Q[i, 1:] - y0) / np.where(np.abs(D[:, 1]) < 1e-12, 1e-12, D[:, 1]) * D[:, 0]
                    inside[i] ^= (c & (Q[i, :1] < x)).sum(1) % 2 == 1
            u = np.where(inside, 1 - (1 - np.minimum(d / edge, 1)) ** 2, -d / far)
            if cut:
                C = np.maximum(C, np.clip(u, 0, 1) * h)
            else:
                H = np.maximum(H, np.where(u > 0, u * h, u))
        return H.reshape(X.shape), C.reshape(X.shape)


def relief(shape, place, h=.8, cell=.4, mat="bronze", ground=False, limit=0, keep_=None):
    """raises a drawing from a surface: place(u, v, height) -> points (all in cm). h = height of the relief; cell: size of the grid; keep_: share of the triangles that stays (None: .4, or all if there are flat fields).
    Drawings with only engraved lines get a skin so thin that only the dark lines are seen"""
    lo, hi = shape.bounds()
    lo, hi = lo - 1.5 * cell, hi + 1.5 * cell
    n = np.maximum(3, np.ceil((hi - lo) / cell).astype(int) + 1)
    limit = limit or (6000 if any(a[1] <= .5 for a in shape.areas) else 14000)
    if n[0] * n[1] > limit:
        cell *= math.sqrt(n[0] * n[1] / limit)
        n = np.maximum(3, np.ceil((hi - lo) / cell).astype(int) + 1)
    u, v = np.meshgrid(np.linspace(lo[0], hi[0], n[0]), np.linspace(lo[1], hi[1], n[1]))
    H, C = shape.height(u, v, cell)
    only = H.max() <= 0 or ground
    if only:
        H = np.maximum(H, np.where(C > .0, .06, -1) if not ground else .06)
        Z = np.where(H > 0, H * h if ground else .04 + 0 * H, -.05)
        keep = np.maximum(H, C) > 0
    else:
        Z = np.where(H > 0, H * h, np.maximum(H, -1) * cell * .8)
        keep = H > 0
    Z = Z - C * h * (.5 if not only else 0)
    P = place(u, v, Z)
    k = keep[:-1, :-1] | keep[1:, :-1] | keep[:-1, 1:] | keep[1:, 1:]
    m = 4                                                       # flat fields: 4 x 4 cells become one face, except next to an edge
    big = []
    for i in range(0, k.shape[0] - m, m):
        for j in range(0, k.shape[1] - m, m):
            if k[i:i + m, j:j + m].all():
                q = Z[max(0, i - 1):i + m + 2, max(0, j - 1):j + m + 2]
                if np.ptp(q) < h * .012:
                    big.append((i, j))
                    k[i:i + m, j:j + m] = False
    i, j = np.nonzero(k)
    B = np.array(big, int).reshape(-1, 2)
    f = lambda i, j, m: np.stack([i * n[0] + j, i * n[0] + j + m, (i + m) * n[0] + j + m, (i + m) * n[0] + j], 1)
    F = np.concatenate([f(i, j, 1), f(B[:, 0], B[:, 1], m)])
    p = Part(P.reshape(-1, 3), F, uv=np.stack([u.ravel(), v.ravel()], 1)[F.ravel()], mat=mat)
    p.at["cav"] = np.clip(np.maximum(C * 1.2, 0 if only else .55 - H * 2.2), 0, 1).ravel()          # dirt in the lines and round the foot
    p.at["edge"] = np.clip(H.ravel() - .75, 0, 1) * (0 if only else .8)
    p = p.keep(np.ones(len(F), bool))
    c = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0])           # faces look away from the metal
    e = place(u[:1, :1], v[:1, :1], Z[:1, :1] + 1)[0, 0] - P[0, 0]
    p = p if c @ e > 0 else p.flip()
    keep_ = keep_ or (1 if only or any(a[1] <= .5 for a in shape.areas) else .4)
    return p.decimate(keep_) if keep_ < 1 and len(p.mi) > 90 else p


def on_plane(o, right, up):
    """place for relief() on a flat surface"""
    o, r, w = np.asarray(o, float), np.asarray(right, float), np.asarray(up, float)
    r, w = r / np.linalg.norm(r), w / np.linalg.norm(w)
    n = np.cross(r, w)
    return lambda u, v, z: o + u[..., None] * r + v[..., None] * w + z[..., None] * n


def writing(text, font=None, bold=0.0, narrow=1.0):
    """letters as a Shape, 1 high. Uses Blender's own text object; font: part of a font file name that Blender brings along
    ("CJK", "Devanagari", "Bengali", "Ethiopic", "Javanese" ...). Arabic, Persian, Ottoman, Urdu text: use arabic()"""
    import glob, os
    c = bpy.data.curves.new("text", "FONT")
    c.body, c.size, c.resolution_u, c.fill_mode, c.offset = text, 1.0, 4, "NONE", bold
    if font or any(ord(k) > 0x2E80 for k in text):
        f = glob.glob(os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "fonts", "*%s*" % (font or "CJK")))
        c.font = bpy.data.fonts.load(f[0], check_existing=True)
    o = bpy.data.objects.new("text", c)
    bpy.context.scene.collection.objects.link(o)
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    v = np.array([k.co[:2] for k in me.vertices], float).reshape(-1, 2) * (narrow, 1)
    nx = {}
    for e in me.edges:
        a, b = e.vertices
        nx.setdefault(a, []).append(b)
        nx.setdefault(b, []).append(a)
    bpy.data.objects.remove(o)
    bpy.data.curves.remove(c)
    bpy.data.meshes.remove(me)
    loops, seen = [], set()
    for s in nx:
        if s in seen:
            continue
        L, a = [s], s
        seen.add(s)
        while True:
            a = next((b for b in nx[a] if b not in seen), None)
            if a is None:
                break
            seen.add(a)
            L.append(a)
        if len(L) > 2:
            loops.append(v[L])
    s = Shape()
    return s.area(loops, 1.0, .05) if loops else s


def arabic(text, tall=1.7, slant=.10, bold=.03):
    """Arabic, Persian, Ottoman or Urdu words (normal Unicode text) as a Shape 1 high: letters joined, right to left, uprights stretched as in thuluth inscriptions"""
    import unicodedata
    form = {}
    for c in list(range(0xFB50, 0xFDF3)) + list(range(0xFE80, 0xFEFD)):
        d = unicodedata.decomposition(chr(c)).split()
        if d and d[0][0] == "<":
            form.setdefault("".join(chr(int(k, 16)) for k in d[1:]), {}).setdefault(d[0][1:-1], chr(c))
    out, i, prev = [], 0, False
    T = text.replace("\u06a9", "\u0643").replace("\u06cc", "\u064a")
    while i < len(T):
        k = 2 if T[i] == "\u0644" and T[i + 1:i + 2] in tuple("\u0627\u0622\u0623\u0625") else 1
        f = form.get(T[i:i + k])
        if not f:
            out.append(T[i])
            prev, i = False, i + 1
            continue
        nxt = form.get(T[i + k:i + k + 1], {})
        go = "initial" in f and "final" in nxt
        out.append(f.get("medial" if prev and go else "final" if prev else "initial" if go else "isolated") or f.get("isolated") or T[i])
        prev, i = go, i + k
    s = writing("".join(out[::-1]), "Arabic", bold)
    return s.warp(lambda q: np.stack([q[:, 0] + q[:, 1] * slant, np.where(q[:, 1] > .22, .22 + (q[:, 1] - .22) * tall, q[:, 1])], 1)).fit(1)


# ---------------------------------------------------------------- a stock of drawings, each about 1 high
def fleur():
    s = Shape().area([(0, 1), (.09, .84), (.17, .62), (.13, .42), (.06, .24), (-.06, .24), (-.13, .42), (-.17, .62), (-.09, .84)], .9, .12, smooth=40)
    h = Shape().line([(.05, .24), (.14, .42), (.28, .59), (.42, .57), (.46, .43), (.37, .36)], [.05, .11, .17, .15, .09, .04], .8).line([(.03, .2), (.13, .06), (.24, .10)], [.07, .06, .02], .7)
    return s.add(h.both()).line([(-.21, .23), (.21, .23)], .075, 1).line([(0, .2), (0, -.02)], [.12, .02], .8)


def crown(kind="royal"):
    """royal, imperial (closed, high), mural, coronet"""
    s = Shape().line([(-.46, .08), (0, .02), (.46, .08)], .15, .7)
    for i in np.linspace(-.38, .38, 7):
        s.disc((i, .02 + .28 * i * i), .035, 1)
    top = dict(royal=.62, imperial=.86, coronet=0, mural=0)[kind]
    if kind == "mural":
        for i in np.linspace(-.42, .42, 5):
            s.area([(i - .07, .1), (i + .07, .1), (i + .08, .4), (i + .03, .4), (i + .03, .34), (i - .03, .34), (i - .03, .4), (i - .08, .4)], .7, .03)
        return s
    for i, h in ((-.46, .34), (-.23, .26), (0, .36), (.23, .26), (.46, .34)):
        s.add(fleur(), (i, .1), h, -28 * i)
    if top:
        for x in (.46, .22, 0, -.22, -.46):
            s.line([(x, .3), (x * 1.18, lerp(.3, top, .55)), (x * .5, top * .96), (0, top)], .05, .75)
            for t in np.linspace(.15, .9, 6):
                q = path([(x, .3), (x * 1.18, lerp(.3, top, .55)), (x * .5, top * .96), (0, top)], 21)[int(t * 20)]
                s.disc(q, .026, 1)
        s.disc((0, top + .05), .07, 1).line([(0, top + .1), (0, top + .27)], .045).line([(-.07, top + .2), (.07, top + .2)], .045)
    return s


def arms(charge=None, n=1, kind="heater", border=True):
    """coat of arms on a shield: charge (a Shape) once or three times. kind heater, french (square), oval, baroque"""
    o = dict(heater=[(-.42, 1), (.42, 1), (.42, .55), (.34, .28), (0, 0), (-.34, .28), (-.42, .55)], french=[(-.42, 1), (.42, 1), (.42, .2), (.36, .10), (.12, .07), (0, 0), (-.12, .07), (-.36, .10), (-.42, .2)],
             oval=[(math.cos(a) * .40, .5 + .5 * math.sin(a)) for a in np.linspace(0, 6.1, 24)], baroque=[(-.38, .96), (-.2, 1.02), (0, .97), (.2, 1.02), (.38, .96), (.46, .8), (.38, .6), (.42, .35), (.25, .12), (0, 0), (-.25, .12), (-.42, .35), (-.38, .6), (-.46, .8)])[kind]
    P = path(o, 60, True) if kind in ("oval", "baroque") else np.asarray(o, float)
    s = Shape().area(P, .30, .05)
    if border:
        s.line(P, .055, .75, closed=True, n=80 if kind in ("oval", "baroque") else 0) if kind in ("oval", "baroque") else [s.line([P[i], P[(i + 1) % len(P)]], .055, .75) for i in range(len(P))]
    if charge is not None:
        c = charge.fit(1)
        for x, y, k in ([(0, .52, .62)] if n == 1 else [(-.2, .74, .34), (.2, .74, .34), (0, .33, .34)]):
            lo, hi = c.bounds()
            s.add(c, (x, y), min(k, k * .95 / (hi[0] - lo[0])))
    return s


def eagle(heads=1, wings="up", crowned=False):
    """heraldic eagle, one or two heads; wings up, down (German) or napoleon (perched)"""
    s = Shape()
    h = Shape()
    n = 8
    for i in range(n):                                          # flight feathers
        a = math.radians(lerp(78, -48, i / (n - 1)) if wings != "down" else lerp(48, -72, i / (n - 1)))
        r = lerp(.52, .34, (i / (n - 1)) ** 1.5)
        b = V(.20, .60) + V(.20, .05) * math.sin(math.pi * min(1, i / 5)) * .8
        e = b + V(math.cos(a), math.sin(a)) * r
        h.line([b, (b + e) / 2 + V(-math.sin(a), math.cos(a)) * -.03, e], [.05, .095, .03], .75)
    for i in range(5):
        a = math.radians(lerp(60, -40, i / 4))
        h.line([(.12, .62), (.12 + math.cos(a) * .26, .62 + math.sin(a) * .2)], [.10, .09, .05], .95)
    h.line([(.09, .74), (.26, .80), (.36, .74)], [.12, .10, .05], .9)
    h.line([(.07, .36), (.17, .25), (.15, .16)], [.13, .08, .05], .85)
    for k in (-.09, 0, .08):
        h.line([(.15, .17), (.16 + k, .10), (.17 + k * 1.3, .06)], [.045, .03, .015], .9)
    for i in range(3):
        h.line([(.02 + i * .02, .30), (.04 + i * .07, .10), (.04 + i * .10, -.03 + i * .03)], [.06, .09, .03], .75)
    s.add(h.both())
    s.area([(0, .9), (.13, .76), (.14, .55), (.07, .34), (-.07, .34), (-.14, .55), (-.13, .76)], .95, .13, smooth=30)
    for y in (.72, .62, .52, .43):                              # breast feathers
        for x in (-.07, 0, .07):
            s.circle((x, y), .035, .012, .5, True, 200, 340)
    hd = Shape().line([(.0, .80), (.05, .92), (.10, .98)], [.13, .12, .11], .95).line([(.12, 1.0), (.20, .985), (.215, .935)], [.07, .05, .015], 1).disc((.10, 1.0), .014, .9, True)
    s.add(hd) if heads == 1 else s.add(hd.both())
    if crowned:
        s.add(crown("imperial"), (0 if heads == 2 else .07, 1.08), .3)
    return s


def wreath(open_=True, leaf=.13):
    """laurel wreath round an empty middle, 1 high"""
    h = Shape()
    a = np.radians(np.linspace(-90, 70 if open_ else 88, 40))
    P = np.stack([np.cos(a) * .42, .5 + np.sin(a) * .46], 1)
    h.line(P, [.03, .025, .015], .6)
    for i in range(3, 40, 4):
        d = P[min(i + 1, 39)] - P[i - 1]
        d /= np.linalg.norm(d)
        m = V(-d[1], d[0])
        for k in (1, -1, 0):
            e = d * leaf * .85 + m * k * leaf * .55
            h.line([P[i], P[i] + e * .5 + m * k * .012, P[i] + e], [.012, .05, .008], .85)
    return h.both().line([(-.06, .0), (.06, .08)], .03).line([(.06, .0), (-.06, .08)], .03)


def cypher(text="N", crowned="imperial", laurel=True, font=None):
    """monogram of a ruler with crown and wreath"""
    s = Shape()
    w = writing(text, font, .02).fit(.46 if laurel else .62)
    lo, hi = w.bounds()
    s.add(w, (0, .42 if laurel else .31), min(1, .56 / (hi[0] - lo[0])))
    if laurel:
        s.add(wreath(), (0, 0), .86)
    if crowned:
        s.add(crown(crowned), (0, .82 if laurel else .68), .42)
    return s


def sun(rays=16, face=True):
    s = Shape()
    for i in range(rays):
        a = 2 * np.pi * i / rays
        d, m = V(math.cos(a), math.sin(a)), V(-math.sin(a), math.cos(a))
        s.line([d * .24, d * .36 + m * (.03 if i % 2 else 0), d * .42 - m * (.03 if i % 2 else 0), d * (.5 if i % 2 else .47)], [.075, .055, .035, .008], .8)
    s.disc((0, 0), .25, .9)
    if face:
        h = Shape().line([(.04, .07), (.10, .10), (.16, .07)], .018, .8, True).disc((.095, .045), .022, .9, True).line([(0, -.10), (.06, -.115), (.10, -.085)], .018, .8, True).line([(0, .06), (.02, -.03), (0, -.045)], .014, .6, True)
        s.add(h.both())
    return s


def lion_and_sun():
    """emblem of Persia"""
    return Shape().add(sun(16), (-.12, .78), .9, h=.8).add(beast("lion"), (0, 0), .8).line([(.62, .10), (.70, .52), (.62, .92)], [.03, .045, .01], .9)


def star(n=5, r=.45, core=False):
    a = np.pi / 2 + np.arange(2 * n) * np.pi / n
    k = np.where(np.arange(2 * n) % 2, .40 if n < 7 else .62, 1) * r
    return Shape().area(np.stack([np.cos(a) * k, np.sin(a) * k], 1), .9, r * .42)


def crescent(star_=True):
    a, b = np.radians(np.linspace(38, 322, 40)), np.radians(np.linspace(318, 42, 36))
    s = Shape().area(np.concatenate([np.stack([np.cos(a) * .5, np.sin(a) * .5], 1), np.stack([.13 + np.cos(b) * .40, np.sin(b) * .40], 1)]), .9, .08)
    return s.add(star(5, .17), (.30, 0)) if star_ else s


def tughra(name="محمود خان"):
    """monogram of an Ottoman sultan"""
    s = Shape()
    for i, x in enumerate((.06, .19, .32)):
        s.line([(x - .01, .30), (x, .65), (x, 1 - i * .03)], [.045, .05, .035], .9)
        s.line([(x + .01, .98 - i * .03), (x + .12, .84), (x + .06, .70), (x + .15, .56)], [.012, .035, .03, .01], .8)
    s.line([(.40, .36), (.10, .30), (-.30, .16), (-.72, .24), (-.78, .50), (-.45, .66), (-.05, .52), (.35, .40), (.90, .44)], [.03, .045, .055, .05, .045, .05, .045, .035, .01], .85, n=60)
    s.line([(.34, .34), (.02, .33), (-.28, .27), (-.52, .33), (-.50, .48), (-.25, .52), (.08, .44), (.50, .34), (.86, .37)], [.02, .035, .04, .04, .035, .035, .03, .025, .01], .8, n=50)
    return s.add(arabic(name).fit(.30), (.02, .14), 1.0)


def palmette(leaves=5):
    """fan of leaves over two volutes, for friezes"""
    s = Shape()
    for i in range(leaves):
        a = math.radians(90 + (i - (leaves - 1) / 2) * 140 / leaves)
        r = .62 - .16 * abs(i - (leaves - 1) / 2) / leaves * 2
        s.line([(0, .30), (math.cos(a) * r * .55, .30 + math.sin(a) * r * .6), (math.cos(a + .1 * np.sign(math.pi / 2 - a)) * r * .9, .32 + math.sin(a) * r)], [.05, .11, .10], .85)
    h = Shape().line([(.0, .02), (.20, .04), (.36, .14), (.34, .28), (.22, .27), (.24, .19)], [.05, .055, .06, .055, .045, .05], .8, n=30)
    return s.add(h.both()).disc((0, .25), .075, 1)


def trefoil():
    """three-lobed leaf with stalk loops (Ottoman and Mughal friezes)"""
    s = Shape().area([(0, 1), (.10, .86), (.17, .72), (.09, .60), (.24, .62), (.31, .50), (.22, .37), (.07, .40), (0, .30), (-.07, .40), (-.22, .37), (-.31, .50), (-.24, .62), (-.09, .60), (-.17, .72), (-.10, .86)], .85, .08, smooth=64)
    s.add(Shape().line([(.0, .32), (.10, .20), (.32, .16), (.44, .34), (.42, .62), (.5, .8)], [.05, .055, .06, .05, .04, .03], .7, n=26).line([(.0, .02), (.24, .04), (.5, .0)], .05, .6).both())
    return s.disc((0, .66), .035, .8, True)


def vine(leaf=True):
    """one wave of a leafy tendril, 1 high and 2 wide; joins on to itself: use band(..., gap=0)"""
    x = np.linspace(-1, 1, 41)
    s = Shape().line(np.stack([x, .5 + .30 * np.sin(x * np.pi)], 1), .055, .7, n=41)
    for d in (1, -1):
        q = lambda *P: [(d * a, .5 + d * b) for a, b in P]
        s.line(q((.12, .16), (.38, .06), (.62, -.04), (.60, -.24), (.42, -.26), (.40, -.12)), [.05, .05, .055, .05, .045, .05], .75, n=26)
        s.disc(q((.46, -.15))[0], .055, .9)
        if leaf:
            s.line(q((.30, .27), (.18, .42), (.0, .44)), [.03, .13, .01], .8).line(q((.72, .22), (.86, .38), (.98, .32)), [.03, .12, .01], .8).line(q((.75, -.02), (.90, -.14), (.92, -.32)), [.02, .10, .01], .75)
    return s


def cloud():
    """Chinese ruyi cloud"""
    h = Shape().line([(.0, .16), (.18, .10), (.38, .20), (.42, .42), (.26, .54), (.12, .44), (.20, .32), (.27, .38)], [.05, .06, .07, .075, .07, .06, .05, .05], .8, n=40).line([(.03, .62), (.0, .86), (.18, .96), (.28, .82), (.18, .72), (.12, .80)], [.06, .07, .07, .06, .05, .04], .85, n=30)
    return h.both().line([(0, .16), (0, 0)], [.06, .02], .7)


def lotus():
    s = Shape()
    for i in range(-3, 4):
        a = math.radians(90 - i * 26)
        r = .78 - abs(i) * .05
        s.line([(i * .03, .12), (math.cos(a) * r * .6 + i * .02, .12 + math.sin(a) * r * .65), (math.cos(a) * r, .12 + math.sin(a) * r)], [.05, .17, .01], .9 - abs(i) * .08)
    return s.line([(-.28, .10), (0, .02), (.28, .10)], .08, .9)


def bubri():
    """tiger stripe of Tipu Sultan's Mysore"""
    return Shape().line([(-.22, .98), (.02, .74), (-.10, .48), (.12, .26), (-.02, .02)], [.01, .17, .20, .17, .01], .8, n=30)


def grenade():
    s = Shape().disc((0, .28), .27, .95)
    for i, (x, h) in enumerate(((0, 1), (-.13, .88), (.13, .88), (-.24, .72), (.24, .72))):
        s.line([(x * .25, .5), (x * .9 + .03, .68), (x * .7 - .03, .80), (x, h)], [.07, .10, .07, .01], .8)
    return s.line([(-.08, .52), (.08, .52)], .07, 1)


def cannons():
    """crossed gun barrels over balls"""
    s = Shape()
    for d in (1, -1):
        a, b = V(-.62 * d, .12), V(.62 * d, .82)
        t = (b - a) / np.linalg.norm(b - a)
        s.line([a, b], [.17, .10], .7)
        for k, w in ((.02, .19), (.32, .17), (.6, .15), (.97, .15)):
            m = lerp(a, b, k)
            s.line([m - t * .012, m + t * .012], w, 1)
        s.disc(a - t * .07, .045, .9)
    for i, y in ((-.09, .0), (.09, .0), (0, .15)):
        s.disc((i, y), .085, .9)
    return s


def anchor():
    return Shape().line([(0, .02), (0, .84)], .07).circle((0, .92), .07, .04).line([(-.2, .74), (.2, .74)], .06).line([(-.36, .30), (-.26, .10), (0, .02), (.26, .10), (.36, .30)], [.02, .06, .08, .06, .02]).line([(-.42, .22), (-.36, .34), (-.25, .27)], .04).line([(.42, .22), (.36, .34), (.25, .27)], .04)


def broad_arrow():
    """mark of the British Board of Ordnance"""
    return Shape().line([(0, 0), (0, .95)], [.05, .10], .9).line([(0, .97), (-.33, .12)], [.12, .05], .9).line([(0, .97), (.33, .12)], [.12, .05], .9)


def beast(kind="lion"):
    """walking lion or tiger looking to the right, 1 high and 1.7 long"""
    s = Shape()
    s.line([(-.62, .54), (-.30, .60), (.10, .57), (.40, .60)], [.33, .29, .32, .40], .85)
    for x, k, n_ in ((-.40, .08, .6), (.24, -.05, .6), (-.62, -.10, .95), (.46, .16, .95)):
        s.line([(x, .50), (x - .02 + k * .4, .28), (x + k, .11), (x + k + .02, .04), (x + k + .11, .035)], [.27, .17, .10, .09, .085], n_)
    s.line([(-.74, .58), (-.92, .66), (-.86, .88), (-.98, 1.0)], [.05, .05, .045, .07], .8)
    s.disc((.60, .74), .15, 1).line([(.64, .72), (.76, .69)], [.15, .11], 1).disc((.65, .78), .02, 1, True).line([(.70, .655), (.79, .66)], .018, 1, True)
    s.line([(.50, .85), (.53, .91)], .06, 1).line([(.63, .87), (.66, .92)], .05, 1)
    if kind == "lion":
        for a in np.radians(np.arange(95, 300, 22)):
            s.line([(.56 + math.cos(a) * .08, .72 + math.sin(a) * .10), (.52 + math.cos(a) * .22, .70 + math.sin(a) * .22), (.52 + math.cos(a + .25) * .33, .69 + math.sin(a + .25) * .34)], [.10, .11, .02], .95)
    else:
        for x in np.linspace(-.66, .36, 8):
            s.line([(x, .72), (x + .03, .60), (x - .02, .48)], [.01, .04, .008], 1, True)
    return s


def dragon():
    """Asian dragon flying to the right after a pearl, 1 high and 2.6 long"""
    x = np.linspace(-1.22, .72, 60)
    y = .46 + .24 * np.sin((x + 1.2) * 4.1) * np.interp(x, [-1.2, -.8, .5, .72], [.5, 1, 1, .5])
    P = np.stack([x, y], 1)
    w = np.interp(x, [-1.22, -.9, -.2, .5, .72], [.02, .10, .19, .17, .12])
    s = Shape().line(P, w, .75, n=60)
    N = normals2(P)
    for i in range(6, 56, 2):
        s.line([P[i] + N[i] * w[i] * .45, P[i] + N[i] * (w[i] * .5 + .06) - V(.03, 0)], [.045, .008], .8)
        s.circle(P[i], w[i] * .30, .014, .45, True, 100, 260)
    h = V(.86, y[-1] + .06)
    s.disc(h, .13, 1).line([h, h + V(.14, .03), h + V(.24, .06)], [.18, .11, .09], 1).line([h + V(.02, -.06), h + V(.13, -.10), h + V(.21, -.07)], [.10, .06, .04], .9)
    s.disc(h + V(.04, .06), .028, 1, True).line([h + V(.08, -.035), h + V(.24, .0)], .022, 1, True)
    for a, b, c in ((-.02, .12, .32), (-.04, .08, .26)):        # horns, whiskers, mane
        s.line([h + V(a, b), h + V(a - .14, b + .10), h + V(a - .30, c)], [.045, .035, .01], .9)
    s.line([h + V(.23, .06), h + V(.34, .14), h + V(.30, .26)], [.03, .02, .008], .8)
    for k in range(5):
        a = math.radians(150 + k * 22)
        s.line([h + V(math.cos(a), math.sin(a)) * .10, h + V(math.cos(a) * .2, math.sin(a) * .2 + .02), h + V(math.cos(a + .4), math.sin(a + .4)) * .30], [.05, .035, .008], .75)
    for i, d in ((18, -1), (42, -1), (30, 1), (52, 1)):         # legs with claws
        q = P[i]
        e = q + V(.10, d * .22)
        s.line([q, q + V(-.05, d * .13), e], [.11, .07, .05], .8)
        for k in (-40, 0, 40, 150):
            a = math.radians(k + d * 25)
            s.line([e, e + V(math.cos(a), math.sin(a)) * .10], [.035, .01], .85)
    s.disc((1.22, .62), .07, 1)
    for k in range(3):
        s.line([(1.20 - k * .02, .70), (1.12 - k * .05, .80 + k * .02), (1.14 - k * .08, .90)], [.03, .025, .006], .7)
    return s


def ribbon(text, width=2.6, font=None):
    """name scroll with curled ends, letters engraved; 1 high"""
    x = np.linspace(-1, 1, 25)
    f = lambda u: .16 * (1 - u * u)
    w = width / 2
    up, lo = np.stack([x * w, .82 + f(x)], 1), np.stack([x * w, .18 + f(x)], 1)
    s = Shape().area(np.concatenate([lo, up[::-1]]), .5, .05)
    h = Shape().area([(w - .02, .30), (w + .26, .10), (w + .16, .36), (w + .34, .62), (w - .02, .80)], .35, .05).line([(w, .22), (w - .16, .16), (w - .10, .32)], [.03, .05, .02], .6)
    s.add(h.both())
    t = writing(text, font, .012).fit(.36)
    a, b = t.bounds()
    k = min(1, (width - .25) / (b[0] - a[0]))
    t = Shape().add(t, (0, .5), k).warp(lambda q: np.stack([q[:, 0], q[:, 1] + f(q[:, 0] / w)], 1))
    for L, hh, e, c in t.areas:
        s.areas.append((L, 1.0, e, True))
    return s


# ================================================================ barrels
def arc(x, y, r, a0, a1, n=7):
    """points of a circle arc in degrees"""
    t = np.radians(np.linspace(a0, a1, n))
    return [(x + r * math.cos(k), y + r * math.sin(k)) for k in t]


def moulding(kind, n=8):
    """cross-section of a moulding: position 0-1 along the barrel, height 0-1"""
    a = np.linspace(0, np.pi, n)
    half = lambda x0, x1, y0, y1: [(lerp(x0, x1, .5 - .5 * math.cos(t)), lerp(y0, y1, math.sin(t))) for t in a]
    ogee = [(.3 + .7 * t, .5 + .5 * math.cos(math.pi * t)) for t in np.linspace(0, 1, n)]
    return dict(band=[(0, 0), (0, 1), (1, 1), (1, 0)], ring=half(0, 1, 0, 1),
                astragal=[(0, 0), (0, .38), (.2, .38)] + half(.2, .8, .38, 1) + [(.8, .38), (1, .38), (1, 0)],
                ogee=[(0, 0), (0, 1), (.3, 1)] + ogee[1:], ogee2=[(1 - x, y) for x, y in ([(0, 0), (0, 1), (.3, 1)] + ogee[1:])][::-1],
                cove=[(0, 0), (0, 1), (.16, 1)] + [(lerp(.16, .84, t), 1 - .8 * math.sin(math.pi * t)) for t in np.linspace(0, 1, n)] + [(.84, 1), (1, 1), (1, 0)],
                double=half(0, .46, 0, 1) + half(.54, 1, 0, 1), groove=[(0, 0)] + [(t, -math.sin(math.pi * t)) for t in np.linspace(0, 1, n)] + [(1, 0)])[kind]


def outline(knots, rings=()):
    """turned line [(x, radius)] with mouldings [(kind, x of the middle, width, height)] laid on it"""
    K = np.asarray(knots, float)
    step = np.nonzero(np.diff(K[:, 0]) <= 0)[0]                 # steps: the same x twice
    K[:, 0] += np.arange(len(K)) * 1e-5
    f = lambda x: np.interp(x, K[:, 0], K[:, 1])
    out, last = [], -1e9
    for kind, x, w, h in sorted(rings, key=lambda r: r[1]):
        a, b = x - w / 2, x + w / 2
        out += [k for k in K.tolist() if last < k[0] < a]
        out += [(a + t * w, float(lerp(f(a), f(b), t)) + y * h) for t, y in moulding(kind)]
        last = b
    out += [k for k in K.tolist() if k[0] > last]
    return np.array(out)


TAIL = dict(                                                    # cascabels in calibres, from the tip to the base ring; R = radius of the breech
    button=lambda R: [(-1.50, 0)] + arc(-1.14, 0, .36, 172, 40, 9) + [(-.80, .22), (-.72, .25), (-.68, .40), (-.60, .40), (-.58, .47), (-.50, .47), (-.44, R * .55), (-.32, R * .78), (-.16, R * .92), (-.02, R * .96)],
    knob=lambda R: [(-1.30, 0)] + arc(-.98, 0, .32, 172, 45, 9) + [(-.72, .19), (-.62, .22), (-.55, .34), (-.42, R * .52), (-.27, R * .76), (-.10, R * .93), (0, R)],
    ball=lambda R: [(-1.15, 0)] + arc(-.70, 0, .45, 172, 38, 9) + [(-.28, .3), (-.24, R * .86), (-.16, R * .9), (-.14, R)],
    vase=lambda R: [(-1.75, 0)] + arc(-1.60, 0, .15, 172, 60, 5) + [(-1.46, .10), (-1.38, .26), (-1.20, .38), (-1.02, .36), (-.88, .24), (-.80, .22), (-.78, .42), (-.68, .42), (-.66, .5), (-.52, R * .62), (-.36, R * .8), (-.18, R * .9), (-.16, R)],
    acorn=lambda R: [(-1.6, 0), (-1.55, .06), (-1.38, .2), (-1.15, .33), (-.98, .36), (-.96, .42), (-.86, .42), (-.82, .25), (-.70, .24), (-.62, .36), (-.5, R * .58), (-.3, R * .8), (-.1, R * .92), (0, R)],
    dome=lambda R: [(-.52, 0)] + [(-.52 * math.cos(t), R * .97 * math.sin(t)) for t in np.linspace(.12, 1.45, 9)] + [(0, R)],
    flat=lambda R: [(-.10, 0), (-.10, R * .93), (-.04, R)],
    cone=lambda R: [(-1.3, 0), (-1.28, .2), (-1.15, .28), (-.9, .32), (-.25, R * .85), (0, R)],
    socket=lambda R: [(-2.7, 0), (-2.7, .50), (-2.62, .60), (-2.34, .60), (-2.28, .47), (-.62, .50), (-.52, .62), (-.40, .62), (-.30, R * .80), (-.1, R * .94), (0, R)],   # for a wooden tiller: swivel guns
    none=lambda R: [(0, 0), (0, R)])
SWELL = dict(                                                   # muzzles: (calibres before the muzzle, 0 = neck ... 1 = widest)
    tulip=[(1.3, 0), (1.05, .06), (.8, .24), (.58, .58), (.42, .88), (.36, .93), (.36, 1), (.17, 1), (.17, .9), (.07, .82), (0, .60)],
    bell=[(2.4, 0), (1.7, .07), (1.1, .25), (.6, .58), (.3, .9), (.24, 1), (.05, 1), (0, .92)],
    cup=[(.9, 0), (.8, .3), (.62, .66), (.4, .92), (.2, 1), (.06, .94), (0, .8)],
    ring=[(.62, 0), (.58, .45), (.46, .82), (.4, 1), (.07, 1), (0, .9)],
    collar=[(.75, 0), (.75, .8), (.68, 1), (.08, 1), (0, .92)],
    lip=[(.5, 0), (.36, .1), (.24, .55), (.2, 1), (.04, 1), (0, .9)], plain=[(.06, 0), (0, -.06)])
# walls: outer radii in calibres at breech, end of 1st reinforce, start of 2nd, its end, start of the chase, neck. at: where the reinforces end.
# rings: (fraction of the length, or -calibres from the muzzle; kind; width; height)
STYLE = dict(
    french=dict(walls=(1.29, 1.24, 1.20, 1.14, 1.09, .88), at=(.30, .52), muzzle=1.12, swell="tulip", tail="button", base=(.42, .07), trunnion=.445, drop=.08, handles="plain", vent="plain",
                rings=[(.045, "ogee", .3, .05), (.30, "ogee", .34, .055), (.52, "ogee", .34, .055), (-1.55, "astragal", .26, .05)]),
    british=dict(walls=(1.36, 1.28, 1.22, 1.12, 1.06, .87), at=(.27, .52), muzzle=1.16, swell="tulip", tail="button", base=(.36, .09), trunnion=.43, drop=.2, handles="dolphin", vent="patch",
                 rings=[(.035, "ogee", .26, .06), (.095, "astragal", .2, .05), (.27, "ogee", .3, .07), (.52, "ogee", .3, .07), (.60, "astragal", .2, .05), (-1.75, "astragal", .24, .06)]),
    napoleon=dict(walls=(1.28, 1.27, 1.27, 1.13, 1.13, .87), at=(.24, .42), muzzle=1.08, swell="cup", tail="knob", base=None, trunnion=.40, drop=0, handles=None, vent="plain", rings=[]),
    mountain=dict(walls=(1.0, 1.0, 1.0, .98, .84, .80), at=(.30, .52), muzzle=.92, swell="ring", tail="knob", base=(.2, .05), trunnion=.46, drop=0, handles=None, vent="plain", rings=[(.52, "band", .16, .04)]),
    howitzer=dict(walls=(1.02, 1.0, 1.06, 1.04, .92, .82), at=(.22, .58), muzzle=.98, swell="ring", tail="button", base=(.24, .07), trunnion=.45, drop=.05, handles="plain", vent="plain",
                  rings=[(.22, "ogee2", .2, .06), (.58, "ogee", .22, .06), (-.8, "astragal", .16, .05)]),
    carronade=dict(walls=(.98, .95, .95, .90, .86, .74), at=(.3, .55), muzzle=.86, swell="cup", tail="knob", base=(.16, .06), trunnion=.45, drop=.7, handles=None, vent="patch",
                   rings=[(.30, "band", .14, .035), (.55, "band", .14, .035), (-.62, "ring", .12, .05)]),
    mortar=dict(walls=(.72, .72, .80, .80, .76, .72), at=(.33, .62), muzzle=.84, swell="collar", tail="flat", base=(.12, .05), trunnion=.06, drop=0, handles=("plain", .52, .55, 0), vent="pan",
                rings=[(.33, "ogee2", .10, .06), (.62, "band", .08, .04), (.45, "band", .06, .03)]),
    renaissance=dict(walls=(1.36, 1.26, 1.20, 1.10, 1.04, .84), at=(.30, .56), muzzle=1.22, swell="bell", tail="vase", base=(.5, .12), trunnion=.43, drop=.25, handles="dolphin", vent="pan",
                     rings=[(.055, "astragal", .4, .1), (.12, "ring", .16, .05), (.30, "double", .5, .10), (.345, "band", .2, .05), (.56, "double", .5, .10), (.61, "ring", .16, .05), (.78, "astragal", .3, .06), (-2.6, "astragal", .34, .08)]),
    siege=dict(walls=(1.42, 1.32, 1.26, 1.15, 1.08, .86), at=(.28, .52), muzzle=1.18, swell="tulip", tail="vase", base=(.42, .10), trunnion=.43, drop=.25, handles="dolphin", vent="shell",
               rings=[(.03, "ogee", .3, .08), (.085, "astragal", .26, .06), (.28, "ogee", .4, .09), (.32, "ring", .14, .04), (.52, "ogee", .4, .09), (.56, "ring", .14, .04), (-3.2, "ring", .14, .04), (-1.7, "astragal", .32, .08)]),
    ottoman=dict(walls=(1.32, 1.24, 1.20, 1.08, 1.05, .90), at=(.25, .50), muzzle=1.14, swell="collar", tail="ball", base=(.3, .10), trunnion=.44, drop=.1, handles=None, vent="pan",
                 rings=[(.06, "ring", .22, .07), (.25, "astragal", .36, .09), (.375, "ring", .16, .05), (.50, "astragal", .36, .09), (.64, "ring", .16, .05), (.78, "astragal", .3, .07), (.90, "ring", .16, .05)]),
    indian=dict(walls=(1.42, 1.36, 1.34, 1.22, 1.20, 1.04), at=(.22, .5), muzzle=1.32, swell="bell", tail="acorn", base=(.36, .14), trunnion=.46, drop=.1, handles="tiger", vent="pan",
                rings=[(.05, "double", .5, .10), (.13, "band", .3, .06), (.22, "double", .5, .11), (.36, "ring", .2, .06), (.5, "double", .5, .11), (.64, "ring", .2, .06), (.78, "double", .44, .1), (.9, "ring", .2, .06)]),
    chinese=dict(walls=(1.62, 1.46, 1.44, 1.22, 1.20, .94), at=(.25, .52), muzzle=1.14, swell="ring", tail="ball", base=(.4, .16), trunnion=.44, drop=.1, handles=None, vent="pan",
                 rings=[(.07, "astragal", .44, .12), (.16, "band", .26, .08), (.25, "double", .5, .12), (.38, "astragal", .36, .10), (.52, "double", .5, .12), (.66, "astragal", .36, .10), (.80, "double", .44, .10), (-1.5, "band", .24, .07)]),
    malay=dict(walls=(1.40, 1.32, 1.24, 1.18, 1.14, 1.02), at=(.20, .46), muzzle=1.62, swell="bell", tail="socket", base=(.45, .16), trunnion=.46, drop=0, handles=("dolphin", .46, 3.4, 0), vent="pan",
               rings=[(.05, "double", .6, .12), (.12, "band", .3, .08), (.20, "double", .6, .12), (.30, "ring", .22, .07), (.46, "band", .9, .10), (.60, "ring", .22, .07), (.72, "double", .5, .10), (.86, "ring", .22, .07)]),
    bombard=dict(walls=(.86, .86, .74, .74, .74, .74), at=(.34, .35), muzzle=.84, swell="collar", tail="flat", base=(.12, .04), trunnion=None, drop=0, handles=None, vent="pan",
                 rings=[(.12, "ring", .08, .035), (.23, "ring", .08, .035), (.345, "astragal", .16, .07), (.5, "ring", .08, .035), (.62, "ring", .08, .035), (.74, "ring", .08, .035), (.86, "ring", .08, .035)]))


class Barrel:
    """a gun barrel in cm along +X, x = 0 at the rear of the base ring, bore axis at y = z = 0.
    L length to the muzzle, cal calibre, r(x) outer radius, trun (x, z) of the trunnion axis, tr their radius, tl (y from, to). add() puts more parts on it"""

    def __init__(self, line, cal, mat="gunbronze", trun=None, seg=64, depth=.8, chamber=None, face=.12, soft=.22, rough=0.0, mid=True):
        """line: outer outline [(x, r)] from the tail to the muzzle. chamber (diameter, length): narrower powder chamber. rough: hand-forged surface (cm)"""
        P = np.asarray(line, float)
        self.cal, self.mat, self.seg, self.soft = cal, mat, seg, soft
        self.L, self.x0 = P[-1, 0], P[0, 0]
        self.trun, self.tr, self.tl = trun or (0.0, 0.0), 0.0, (0.0, 0.0)
        e = ease(P, soft, "convex", mid=mid)
        o = np.argsort(e[:, 0], kind="stable")
        self._x, self._r = e[o, 0], e[o, 1]
        b, D = cal / 2, self.L * depth
        inn = [(self.L, b + cal * face * .5), (self.L - cal * face * .35, b), (self.L - D, b)]
        if chamber:
            inn += [(self.L - D - (b - chamber[0] / 2) * .6, chamber[0] / 2), (self.L - D - chamber[1], chamber[0] / 2)]
        inn += [(inn[-1][0] - .5, 0)]
        n = len(e)
        q = np.concatenate([e, ease(np.concatenate([P[-1:], inn]), soft)[1:]])
        self.tube = lathe(q[:, ::-1], seg, mat, "x")
        self.tube.at["soot"] = np.repeat(np.concatenate([np.clip(1 - (self.L - q[:n, 0]) / (cal * 1.1), 0, 1) * .55, np.where(np.arange(len(q) - n) < 2, .75, 1.0)]), seg)
        if rough:
            v = self.tube.v
            a = np.arctan2(v[:, 1], v[:, 2])
            h = sum(np.sin(v[:, 0] * k / cal * 2.1 + p) * np.sin(a * m + p * 2) for k, m, p in ((1, 3, .4), (2.3, 5, 1.7), (4.1, 9, 3.1), (7.7, 14, 5.2))) * rough / 3
            R = np.maximum(np.hypot(v[:, 1], v[:, 2]), 1e-6)
            v[:, 1:] *= (1 + h / R * (R > .1))[:, None]
        self.parts = [self.tube]
        self.extra = {}                                         # parts that move on their own: "hatch" (swinging breech block), "lever"
        self.fixed, self.hinge = [], None                       # fixed: cradle, sights ... tilt with the barrel but do not recoil

    def r(self, x):
        return np.interp(x, self._x, self._r)

    def add(self, p, mat=None):
        self.parts.append(p.mat(mat) if mat else p)
        return self

    def fix(self, p, mat=None):
        """a part in barrel space that tilts with the gun but does not recoil"""
        self.fixed.append(p.mat(mat) if mat else p)
        return self

    def frame(self, x, angle=0.0, out=0.0):
        """4x4 place on the surface: X to the muzzle, Z away from the metal; angle in degrees from the top towards the left side"""
        a = math.radians(angle)
        n = V(0, math.sin(a), math.cos(a))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (1, 0, 0), np.cross(n, (1, 0, 0)), n, V(x, 0, 0) + n * (float(self.r(x)) + out)
        return m

    def put(self, p, x, angle=0.0, out=0.0, mat=None):
        """a part modelled on the ground (z = 0 is the metal, X forwards) set on the barrel"""
        return self.add(p.xf(self.frame(x, angle, out)), mat)

    def relief(self, shape, x, angle=0.0, size=None, h=None, up="fwd", cell=None, mat=None, ground=False):
        """a Shape on the metal, middle at x. size: its height in cm. up: where its top points: fwd back left right, top (for the flanks)"""
        s = shape.fit(size) if size else shape
        lo, hi = s.bounds()
        c = (lo + hi) / 2
        a0 = math.radians(angle)
        up = ("right" if angle > 0 else "left") if up == "top" else up

        def place(u, v, z):
            u, v = u - c[0], v - c[1]
            dx, arc_ = dict(fwd=(v, -u), back=(-v, u), left=(u, v), right=(-u, -v))[up]
            X = x + dx
            R = self.r(X)
            f = a0 + arc_ / R
            return np.stack([X, np.sin(f) * (R + z), np.cos(f) * (R + z)], -1)
        hh = (hi - lo)[1]
        return self.add(relief(s, place, h or max(.25, hh * .045), cell or max(.12, hh / 52), mat or self.mat, ground))

    def band(self, shape, x, n=0, size=10.0, h=None, up="fwd", cell=None, mat=None, gap=.06, budget=10000):
        """a drawing repeated n times round the barrel; n = 0: as often as it fits; gap = 0: stretched so that the pieces join (vine).
        budget: about how many cells all copies may have together"""
        s = shape.fit(size)
        lo, hi = s.bounds()
        U = 2 * math.pi * float(self.r(x))
        if not n:
            n = max(1, int(round(U * (1 - gap) / (hi[0] - lo[0]))))
        if gap == 0:                                            # runs on without a gap
            k = U / n / (hi[0] - lo[0] - .02 * size)
            s = s.warp(lambda q: q * (k, 1))
        cell = max(cell or max(.12, size / 60), math.sqrt(n * size * (hi[0] - lo[0]) / budget))
        q = Barrel.relief(_Ghost(self), s, x, 0, None, h, up, cell, mat)
        for i in range(n):
            self.parts.append(q.rot("x", 360 * i / n))
        return self

    def face(self, shape, r, angle=0.0, size=4.0, h=None, cell=None, mat=None):
        """a drawing bent round the muzzle face, its foot on the circle of radius r"""
        s = shape.fit(size)
        lo, hi = s.bounds()
        a0 = math.radians(angle)

        def place(u, v, z):
            R = r + (v - lo[1])
            f = a0 + u / (r + size / 2)
            return np.stack([self.L + .02 + z, np.sin(f) * R, np.cos(f) * R], -1)
        return self.add(relief(s, place, h or size * .06, cell or size / 26, mat or self.mat))

    def trunnions(self, x=None, d=None, l=None, drop=0.0, shoulder=1.25, mat=None):
        """x from the base ring, d diameter, l length outside the shoulders, drop below the bore axis"""
        c = self.cal
        x, d, l = self.L * .44 if x is None else x, d or c, l or c * .95
        R = float(self.r(x))
        y0 = R + c * .05
        z = -drop
        b = d * .05
        p = turned([(R * .3, 0), (R * .3, d / 2), (y0 + l, d / 2), (y0 + l, 0)], 28, mat or self.mat, "y", b)
        if shoulder:
            p = p + turned([(R * .3, 0), (R * .3, d / 2 * shoulder), (y0, d / 2 * shoulder), (y0, d / 2)], 28, mat or self.mat, "y", b)
        self.trun, self.tr, self.tl = (x, z), d / 2, (y0, y0 + l)
        return self.add(p.move(x, 0, z).both())

    def handles(self, kind="plain", x=None, l=None, angle=33, h=None, mat=None):
        """two lifting handles over the balance point (angle=0: one in the middle). kind: plain dolphin tiger dragon ring"""
        c, m = self.cal, mat or self.mat
        x = self.trun[0] + c * .1 if x is None else x
        l, h = l or c * 2.0, h or c * .62
        for s in (1, -1) if angle else (0,):
            self.add(handle(kind, l, h, m, min(c, l * .55)).xf(self.frame(x, s * angle, -.02 * c) if kind != "ring" else self.frame(x, s * 60)))
        return self

    def vent(self, kind="plain", x=None, mat=None):
        """touch hole. kind: plain (copper bush), patch (raised block), pan (square pan with lid), shell"""
        c, m = self.cal, mat or self.mat
        x = c * .75 if x is None else x
        d = c * .05
        hole = turned([(0, 0), (0, d * 1.1), (.12, d), (-.2, d * .5), (-2, d * .45), (-2.05, 0)], 12, "copper dirt=.6", "z", .02)
        hole.at["soot"] = np.full(len(hole.v), .55)
        top = 0.0
        if kind == "patch":
            top = c * .06
            q = body([(-c * .5, .01, -c * .1, -c * .02, 3), (-c * .46, c * .1, -c * .1, top * .8, 5), (-c * .3, c * .13, -c * .1, top, 6), (c * .2, c * .13, -c * .1, top, 6), (c * .36, c * .1, -c * .1, top * .8, 5), (c * .4, .01, -c * .1, -c * .02, 3)], 20, m)
            self.put(q, x)
        elif kind == "pan":
            top = c * .07
            w = c * .3
            o = np.array([(-w * .8, -w), (w * .8, -w), (w, 0), (w * .8, w), (-w * .8, w), (-w, 0)]) * .62
            self.put(plate(o, c * .14, m, plane="xy", holes=[o * .62], bevel=c * .012).move(0, 0, 0) + plate(o * .7, c * .1, m, plane="xy").move(0, 0, -c * .03), x)
            top = c * .02
        elif kind == "shell":
            s = Shape()
            for i in range(-3, 4):
                a = math.radians(90 + i * 25)
                s.line([(0, -.1), (math.cos(a) * .8, math.sin(a) * .8)], [.12, .30], h=.75)
            s.disc((0, -.16), .16)
            self.relief(s, x - c * .1, size=c * .55, h=c * .08)
            top = c * .05
        self.put(hole, x, 0, top)
        s = np.abs(self.tube.v[:, 0] - x) / (c * .7)
        t = np.hypot(self.tube.v[:, 1], np.minimum(self.tube.v[:, 2], 0) * 9) / (c * .5)
        self.tube.at["soot"] = np.maximum(self.tube.at["soot"], np.clip(1.1 - np.hypot(s, t), 0, 1) * .5 * (self.tube.v[:, 0] < self.L * .9))
        return self

    def loop(self, d=None, x=None, mat=None):
        """breeching ring above the neck of the cascabel (ship guns)"""
        c = self.cal
        d = d or c * .85
        t = np.linspace(0, 2 * np.pi, 25)[:-1]
        x = -c * .75 if x is None else x
        return self.add(tube(np.stack([0 * t + x, np.sin(t) * d / 2, np.cos(t) * d / 2 + c * .25 + d * .32], 1), c * .13, 12, mat or self.mat, closed=True))

    def sight(self, x=None, h=None, mat=None, kind="bead"):
        c = self.cal
        x = self.L - c * .25 if x is None else x
        h = h or c * .12
        p = ball(h * .5, mat or self.mat, 10).scale((1.6, .7, 1.2)) if kind == "bead" else body([(-h, h * .2, -h, h * .7, 4), (h * .6, h * .2, -h, h, 4), (h, h * .15, -h, 0, 4)], 10, mat or self.mat)
        return self.put(p.move(0, 0, h * .2), x)

    def part(self):
        """everything that is fixed to the tube, the origin at the trunnions"""
        return join(self.parts).move(-self.trun[0], 0, -self.trun[1])

    def moved(self, p):
        return p.move(-self.trun[0], 0, -self.trun[1])


class _Ghost:
    """lets band() borrow relief() without adding the part"""

    def __init__(self, b):
        self.b, self.mat, self.r = b, b.mat, b.r

    def add(self, p):
        return p


def handle(kind="plain", l=24.0, h=7.0, mat="gunbronze", c=12.0):
    """a lifting handle standing on z = 0 along X, muzzle side at +X"""
    if kind == "ring":
        return ringbolt((0, 0, -.1), (0, 0, 1), l * .5, c * .11, mat, (-1, 0, -.2), c * .4)
    if kind == "plain":                                         # squared bow, thicker in the middle
        P = path([(-l / 2, 0, -h * .35), (-l / 2, 0, h * .45), (-l * .41, 0, h * .86), (-l * .2, 0, h), (l * .2, 0, h), (l * .41, 0, h * .86), (l / 2, 0, h * .45), (l / 2, 0, -h * .35)], 27)
        s = np.abs(np.linspace(-1, 1, 27))
        o = ring(12, 1.0, k=3.4, a0=np.pi / 12)
        return sweep(P, o, mat, up=np.tile((0, 1, 0), (27, 1)), scale=np.stack([lerp(c * .15, c * .12, s), lerp(c * .15, c * .12, s)], 1))
    s = Sculpt()
    u = lambda *a: V(*a) * (l / 2, h, h)
    if kind == "dolphin":                                       # arched back, beak on the barrel, tail curled
        P = path([u(1.02, 0, -.05), u(.92, 0, .42), u(.62, 0, .82), u(.2, 0, 1.0), u(-.25, 0, .95), u(-.62, 0, .66), u(-.84, 0, .28), u(-.92, 0, -.1)], 15)
        r = np.interp(np.linspace(0, 1, 15), [0, .1, .28, .55, .85, 1], [.11, .2, .23, .19, .12, .10]) * c
        s.line(P, r, k=.03 * c)
        s.ell(P[2] + V(0, 0, .02 * c), V(.27, .21, .22) * c, .08 * c, rot("y", 55))
        s.cap(P[1], u(1.12, 0, -.02), .13 * c, .07 * c, .05 * c)
        for y in (1, -1):
            s.ball(P[2] + V(.08, .19 * y, .06) * c, .055 * c, .02 * c)
            s.line(path([P[2] + V(.16, .1 * y, .14) * c, P[2] + V(.02, .2 * y, .15) * c, P[2] + V(-.12, .17 * y, .06) * c], 6), .035 * c, .03 * c)
            s.ell(P[4] + V(.02, .19 * y, -.09) * c, V(.17, .035, .08) * c, .03 * c, rot("y", -35))
            s.line(path([P[-2], P[-1] + V(-.10, .16 * y, .10) * c, P[-1] + V(-.26, .26 * y, .06) * c], 6), np.array([.09, .1, .11, .1, .07, .03]) * c, .04 * c, flat=((0, 0, 1), .6))
        for i in range(3, 11):                                  # comb along the back
            s.ell(P[i] + V(.0, 0, 1) * r[i] * .9, V(.10, .03, .11) * c, .03 * c, rot("y", -np.degrees(np.arctan2(*(P[i + 1] - P[i - 1])[[2, 0]]))))
    elif kind == "tiger":                                       # crouching beast: head to the muzzle, back forms the grip
        P = path([u(.70, 0, .62), u(.4, 0, .92), u(0, 0, .86), u(-.45, 0, .92), u(-.8, 0, .55), u(-.95, 0, .0)], 13)
        s.line(P, np.interp(np.linspace(0, 1, 13), [0, .3, .5, .8, 1], [.17, .2, .15, .19, .08]) * c, .05 * c)
        s.ell(u(.88, 0, .72), V(.24, .2, .19) * c, .06 * c)
        s.ell(u(.88, 0, .72) + V(.2, 0, -.05) * c, V(.13, .13, .10) * c, .05 * c)
        s.cut("ell", u(.88, 0, .72) + V(.28, 0, -.10) * c, V(.14, .09, .035) * c, k=.02 * c)
        for y in (1, -1):
            s.ball(u(.88, 0, .72) + V(-.05, .14 * y, .18) * c, .06 * c, .02 * c)
            s.ball(u(.88, 0, .72) + V(.13, .10 * y, .08) * c, .035 * c, .01 * c)
            s.line(path([u(.5, 0, .7) + V(0, .13 * y, 0) * c, u(.62, 0, .3) + V(0, .19 * y, 0) * c, u(.72, 0, -.02) + V(0, .18 * y, 0) * c, u(.9, 0, -.04) + V(0, .18 * y, 0) * c], 8), .075 * c, .04 * c)
            s.line(path([u(-.62, 0, .7) + V(0, .13 * y, 0) * c, u(-.5, 0, .32) + V(0, .21 * y, 0) * c, u(-.75, 0, .05) + V(0, .2 * y, 0) * c, u(-.55, 0, -.04) + V(0, .2 * y, 0) * c], 8), .09 * c, .04 * c)
    else:                                                       # dragon: snaking body with horns and mane
        t = np.linspace(0, 1, 24)
        P = np.stack([lerp(.95, -1.0, t) * l / 2, np.sin(t * 9.5) * .12 * c * np.sin(t * np.pi), (np.sin(np.pi * np.clip(t * 1.02, 0, 1)) ** .55 * (.86 + .12 * np.cos(t * 12.6))) * h], 1)
        r = np.interp(t, [0, .12, .5, .85, 1], [.12, .16, .15, .1, .05]) * c
        s.line(P, r, k=.02 * c)
        a = P[3] + V(.05, 0, .05) * c
        s.ell(a, V(.24, .16, .16) * c, .05 * c, rot("y", 25))
        s.cap(a, a + V(.32, 0, -.12) * c, .12 * c, .08 * c, .05 * c)
        s.cut("ell", a + V(.32, 0, -.19) * c, V(.17, .12, .025) * c, k=.02 * c)
        for y in (1, -1):
            s.ball(a + V(.1, .12 * y, .09) * c, .045 * c, .01 * c)
            s.line(path([a + V(0, .08 * y, .12) * c, a + V(-.2, .13 * y, .26) * c, a + V(-.36, .1 * y, .27) * c], 7), np.linspace(.045, .012, 7) * c, .02 * c)
            for i in range(3):
                s.line(path([a + V(-.05 - .06 * i, .14 * y, .04 - .07 * i) * c, a + V(-.22 - .06 * i, .24 * y, .05 - .08 * i) * c, a + V(-.34 - .05 * i, .2 * y, .10 - .08 * i) * c], 6), np.linspace(.04, .012, 6) * c, .02 * c)
        for i in range(5, 21):
            s.cap(P[i] + V(0, 0, r[i] * .7), P[i] + V(-.05 * c, 0, r[i] + .07 * c), .035 * c, .008 * c, .02 * c)
    p = s.mesh(c * .032, mat=mat, snap=1)
    return p.decimate(.4)


def muzzle_beast(b, kind="tiger", size=1.0, mat=None, long=None, fine=1.0):
    """open-mouthed head round the muzzle; the gun looks out of its throat (Indian, Malay, Chinese, Vietnamese and some European guns). kind: tiger, lion, dragon, makara (crocodile with a curled snout).
    size: against the muzzle; long: how far the snout stands out, in muzzle radii"""
    R, mat = float(b.r(b.L - b.cal * .25)) * size, mat or b.mat
    n = long or dict(tiger=.80, lion=.80, dragon=1.35, makara=1.45)[kind]
    s = Sculpt(sym=True)
    p = lambda x, y, z: V(x, y, z) * R
    q = lambda *a: V(*a) * R
    s.cap(p(-2.9, 0, 0), p(-1.3, 0, .02), 1.06 * R, 1.26 * R, .2 * R)
    s.ell(p(-1.0, 0, .42), q(.95, 1.20, 1.08), .25 * R)
    s.ell(p(-.72, .90, -.10), q(.72, .46, .82), .22 * R)
    s.ell(p(-.10 + n * .38, 0, 1.06), q(.62 + n * .50, .74, .42), .16 * R, rot("y", -4))
    s.ell(p(-.30 + n * .30, 0, -1.10), q(.72 + n * .46, .60, .30), .16 * R, rot("y", 7))
    if kind != "makara":
        s.ell(p(n * .98, 0, 1.24), q(.25, .34, .22), .10 * R)
        s.cut("ball", p(n * .98 + .22, .17, 1.24), .085 * R, k=.04 * R)
    s.ell(p(n * .82, .34, 1.02), q(.36, .30, .27), .08 * R)
    s.cap(p(n * .74, 0, -1.10), p(n * .80, .24, -1.10), .25 * R, .21 * R, .1 * R)
    s.cut("cap", p(-.45, 0, -.04), p(3.4, 0, -.04), .985 * R, 1.02 * R, k=.05 * R)
    s.cut("ell", p(.86 + n * .1, 0, -.06), q(1.18, 2.0, .80), k=.10 * R)
    s.line(path([p(-.36, 1.02, .34), p(.10, .93, .76), p(n * .62, .66, .90), p(n * 1.02, .22, .94)], 14), .10 * R, .06 * R)          # lips
    s.line(path([p(-.36, 1.00, -.42), p(.10, .86, -.80), p(n * .60, .56, -.95), p(n * .92, .16, -.93)], 14), .09 * R, .06 * R)
    fang = dict(tiger=1, lion=1, dragon=.9, makara=.8)[kind]
    s.cap(p(n * .86, .42, .96), p(n * .93, .40, .96 - .52 * fang), .125 * R, .02 * R, .03 * R)
    s.cap(p(n * .74, .38, -.96), p(n * .82, .36, -.96 + .44 * fang), .115 * R, .02 * R, .03 * R)
    for i in range(3):
        s.cap(p(n * 1.02 - .02 * i, .07 + .12 * i, .92), p(n * 1.04 - .02 * i, .07 + .12 * i, .76), .062 * R, .035 * R, .02 * R)
        s.cap(p(n * .60 - .22 * i, .56 + .10 * i, .90 - .02 * i), p(n * .60 - .22 * i, .55 + .10 * i, .72 - .03 * i), .085 * R, .04 * R, .02 * R)
        s.cap(p(n * .52 - .20 * i, .50 + .11 * i, -.92 + .03 * i), p(n * .52 - .20 * i, .49 + .11 * i, -.75 + .04 * i), .08 * R, .04 * R, .02 * R)
    s.ball(p(-.20, .56, 1.44), .20 * R, .05 * R)
    s.cut("ball", p(-.02, .66, 1.50), .055 * R, k=.02 * R)
    s.line(path([p(.16, .24, 1.52), p(-.16, .52, 1.72), p(-.58, .82, 1.58)], 10), np.linspace(.12, .09, 10) * R, .06 * R)
    s.line(path([p(.10, .74, 1.24), p(-.22, .86, 1.24), p(-.46, .84, 1.36)], 8), .055 * R, .06 * R)
    for i in range(3):                                          # folds on the bridge of the nose
        s.line(path([p(n * .62 - .15 * i, 0, 1.50 + .03 * i), p(n * .58 - .15 * i, .20, 1.45 + .03 * i), p(n * .50 - .15 * i, .34, 1.32 + .03 * i)], 8), .055 * R, .05 * R)
    if kind in ("tiger", "lion"):
        s.ell(p(-1.16, .86, 1.36), q(.17, .32, .36), .08 * R, rot("x", -28))
        s.cut("ell", p(-1.02, .90, 1.40), q(.14, .20, .23), k=.05 * R, R=rot("x", -28))
    if kind == "tiger":
        for x0, a0, a1 in ((-1.55, 12, 80), (-1.95, 4, 62), (-2.35, 14, 84), (-2.72, 4, 60), (-1.75, 96, 150), (-2.2, 92, 140), (-2.6, 100, 160)):
            a = np.radians(np.linspace(a0, a1, 12))
            r = np.interp(x0, [-2.9, -1.3], [1.06, 1.30])
            s.cut("line", np.stack([x0 + .10 * np.sin(a * 6), np.sin(a) * r, np.cos(a) * r], 1) * R, np.interp(np.linspace(0, 1, 12), [0, .4, 1], [.02, .09, .015]) * R, k=.04 * R)
        for i in range(3):
            s.cut("line", path([p(-.62 - .16 * i, .92, 1.10 - .32 * i), p(-.50 - .16 * i, 1.16, .86 - .34 * i), p(-.52 - .18 * i, 1.32, .52 - .30 * i)], 8), np.array([.02, .05, .07, .07, .06, .05, .03, .015]) * R, k=.03 * R)
    if kind == "lion":
        for j, (x0, r0, r1, x1) in enumerate(((-1.0, 1.24, 1.62, -2.0), (-1.7, 1.24, 1.50, -2.8))):
            for i in range(13):
                a = math.radians(6 + 14.2 * i + 7 * j)
                u = V(0, math.sin(a), math.cos(a) * 1.04)
                s.line(path([V(x0 * R, 0, .06 * R) + u * r0 * R, V(lerp(x0, x1, .45) * R, 0, 0) + u * r1 * R, V(x1 * R, 0, 0) + rot("x", -9) @ u * 1.12 * R], 8), np.array([.12, .17, .18, .17, .15, .12, .08, .03]) * R, .05 * R)
    if kind in ("dragon", "makara"):
        if kind == "dragon":
            s.line(path([p(-.80, .40, 1.55), p(-1.35, .62, 2.10), p(-2.05, .72, 2.12), p(-2.7, .66, 2.36)], 16), np.linspace(.16, .03, 16) * R, .08 * R)
            s.line(path([p(-1.35, .62, 2.08), p(-1.6, .82, 2.42), p(-2.0, .86, 2.52)], 8), np.linspace(.08, .025, 8) * R, .05 * R)
            s.line(path([p(n * .86, .52, 1.14), p(n * 1.08, .96, 1.30), p(n * .72, 1.34, 1.05), p(n * .30, 1.52, 1.22)], 16), np.linspace(.085, .02, 16) * R, .06 * R)
            for i in range(4):
                s.line(path([p(n * (.5 - .2 * i), .20 + .10 * i, -1.26), p(n * (.4 - .2 * i), .24 + .12 * i, -1.66), p(n * (.16 - .2 * i), .20 + .12 * i, -1.86)], 8), np.linspace(.10, .02, 8) * R, .05 * R)
        else:
            s.line(path([p(n * .20, 0, 1.24), p(n * .66, 0, 1.36), p(n * 1.0, 0, 1.68), p(n * 1.02, 0, 2.14), p(n * .74, 0, 2.34), p(n * .56, 0, 2.10)], 20), np.linspace(.40, .13, 20) * R, .12 * R)
        for i in range(6):                                      # fins behind the cheeks
            a = math.radians(38 + 21 * i)
            u = V(0, math.sin(a), math.cos(a))
            s.line(path([V(-1.0 * R, 0, 0) + u * 1.22 * R, V(-1.55 * R, 0, 0) + u * 1.52 * R, V(-2.15 * R, 0, 0) + u * 1.60 * R], 8), np.array([.12, .14, .14, .12, .10, .08, .05, .02]) * R, .05 * R)

        def scales(P):
            t = np.arctan2(P[:, 1], P[:, 2]) * 6
            x = P[:, 0] / R * 4.6
            k = np.clip((-1.25 - P[:, 0] / R) * 3, 0, 1)
            return k * .045 * R * (np.maximum(np.cos(t), 0) * (1 - (x % 1)) + np.maximum(-np.cos(t), 0) * (1 - ((x + .5) % 1)))
        s.bump(scales)
    m = s.mesh(R * .062 / fine, mat=mat, snap=1).decimate(.38)
    m.at["soot"] = np.clip(1.2 - np.hypot(m.v[:, 1], m.v[:, 2]) / R, 0, .6) * (m.v[:, 0] > -.5 * R)
    return b.add(m.move(b.L, 0, 0))


def tail_fist(b, size=None, mat=None):
    """cascabel shaped as a clenched fist with the thumb between the fingers (Si Jagur of Batavia). size: length of the hand"""
    R = float(b.r(b.cal * .3))
    c, mat = size or max(b.cal * 1.5, R * 1.35), mat or b.mat
    s = Sculpt()
    p = lambda x, y, z: V(x, y, z) * c
    s.cap(p(.25, 0, 0), p(-.30, 0, .02), .34 * c, .27 * c, .05 * c)
    s.ell(p(-.60, 0, .06), V(.36, .37, .30) * c, .10 * c)
    for i, y in enumerate((-.265, -.09, .09, .265)):
        f = (.92, 1.0, 1.02, .97)[i]
        s.line([p(-.60, y * .9, .20), p(-.86 * f, y, .20), p(-1.04 * f, y, -.02), p(-.93 * f, y, -.24), p(-.66, y * .95, -.24)], np.array([.10, .112, .105, .10, .09]) * c, .022 * c)
        s.ball(p(-.86 * f, y, .235), .095 * c, .03 * c)
        s.ell(p(-.70, y * .95, -.325), V(.055, .062, .02) * c, .012 * c)
    s.line(path([p(-.34, .33, .02), p(-.62, .43, -.14), p(-.88, .33, -.12), p(-1.12, .18, -.05)], 12), np.interp(np.linspace(0, 1, 12), [0, .4, .8, 1], [.12, .115, .10, .085]) * c, .025 * c)
    s.ell(p(-1.185, .15, -.01), V(.03, .05, .06) * c, .012 * c)
    q = s.mesh(c * .028, mat=mat, snap=1).decimate(.45)
    q = q + turned([(-.10 * c, .20 * c), (-.10 * c, .36 * c), (-.04 * c, .40 * c), (.06 * c, .40 * c), (.12 * c, .36 * c), (.12 * c, .2 * c)], 40, mat, "x", .02 * c)
    k = max(.12 * c, R * .55)                                   # breech narrows down to the wrist
    b.add(turned([(b.x0 - k, 0), (b.x0 - k, .38 * c), (b.x0 - k * .72, lerp(.40 * c, R, .22)), (b.x0 - k * .40, lerp(.40 * c, R, .55)), (b.x0 - k * .12, R * .93), (b.x0 + .2, R * .97), (b.x0 + .3, 0)], 56, mat, "x", .02 * c))
    b.add(q.move(b.x0 - k + .06 * c, 0, 0))
    b.x0 -= k + 1.1 * c
    return b


def mug_breech(b, l=None, mat=None, iron="iron dirt=.5"):
    """open trough behind the barrel with a loose powder chamber like a beer mug, held by a wedge: swivel and ship guns of 1400-1650, Japanese furanki. Use a barrel with tail="none" """
    c, mat = b.cal, mat or b.mat
    R, l = float(b.r(c * .3)), l or b.cal * 6.5
    a = np.radians(np.linspace(172, 368, 23))
    o = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1) * R, np.stack([np.cos(a), np.sin(a)], 1)[::-1] * R * .80])
    b.add(crisp(plate(o, l, mat, plane="yz", bevel=.25).move(-l / 2, 0, 0)))
    b.add(turned([(-l - c * .5, 0), (-l - c * .5, R * .86), (-l - c * .35, R), (-l + c * .1, R), (-l + c * .1, 0)], 40, mat, "x", .3))
    r = R * .74
    q = turned([(-l * .84, 0), (-l * .84, r * .90), (-l * .82, r), (-l * .77, r), (-l * .75, r * .88), (-l * .30, r * .84), (-l * .28, r * .94), (-l * .22, r * .94), (-l * .20, r * .82), (-l * .06, r * .78), (c * .1, r * .56), (c * .1, 0)], 36, iron, "x", .15)
    q = q + tube(path([(-l * .72, 0, r * .7), (-l * .73, 0, r * 1.55), (-l * .62, 0, r * 1.95), (-l * .44, 0, r * 1.85), (-l * .36, 0, r * 1.3), (-l * .36, 0, r * .7)], 22), c * .11, 10, iron)
    b.add(q.move(0, 0, R * .10))
    b.add(plate(tidy([(-R * 1.45, -c * .16), (R * 1.35, -c * .24), (R * 1.5, c * .24), (-R * 1.45, c * .16)], .2), c * .45, iron, plane="yz", bevel=.12).rot("x", 0).move(-l * .84 - c * .26, 0, R * .22))
    b.x0 = -l - c * .5
    return b


def barrel(style="french", length=211.0, cal=12.1, mat=None, **kw):
    """muzzle-loading barrel in one of the STYLEs; every entry of the style can be given anew: walls at muzzle swell tail base trunnion drop handles vent rings.
    length from the rear of the base ring to the muzzle. trunnion: fraction of the length (None = no trunnions). Also: seg, chamber, rough, soft, depth, trun_d, trun_l (cm)"""
    s = {**STYLE[style], **kw}
    c, L = cal, float(length)
    w, (t1, t2), base = np.array(s["walls"]) * c, s["at"], s["base"]
    mat = mat or bronze()
    R0 = s["walls"][0] + (base[1] if base else 0)
    K = [(x * c, r * c) for x, r in TAIL[s["tail"]](R0)]
    if base:
        K += [(0, R0 * c), (base[0] * c, R0 * c), (base[0] * c, w[0])]
    else:
        K += [(.02 * c, w[0])]
    K += [(t1 * L, w[1]), (t1 * L, w[2]), (t2 * L, w[3]), (t2 * L, w[4])]
    m, n = s["muzzle"] * c, w[5]
    K += [(L - x * c, n + f * (m - n)) for x, f in SWELL[s["swell"]]]
    R = [(k, (t * L if t >= 0 else L + t * c), a * c, h * c) for t, k, a, h in s["rings"]]
    b = Barrel(outline(K, R), c, mat, None, s.get("seg", 64), s.get("depth", .8), s.get("chamber"), soft=s.get("soft", c * .018), rough=s.get("rough", 0))
    b.style = style
    if s["trunnion"] is not None:
        b.trunnions(s["trunnion"] * L, s.get("trun_d", c * (1 if c < 25 else .6)), s.get("trun_l", c * (.95 if c < 25 else .5)), s["drop"] * c)
    else:
        b.trun = (L * .42, 0.0)
    if s["handles"]:                                            # a kind, or (kind, place as a fraction of the length, length in calibres, angle)
        k = s["handles"]
        b.handles(k) if isinstance(k, str) else b.handles(k[0], k[1] * L, k[2] * c, k[3], k[2] * c * .42)
    if s["vent"]:
        b.vent(s["vent"], None if base is None else (base[0] + .55) * c)
    return b


def stacked(spec, r, cal, mat=None, posts=16, seg=64, chamber=None, depth=.85, uneven=0.0, seed=0, soft=.35, rough=0.0, trun=None):
    """barrel built from zones, breech to muzzle: great bombards (screwed halves with capstan sockets) and forged iron guns of staves and hoops.
    spec: [(kind, width, radius factor)], the factor may be left out. Kinds: smooth 1.0, disc 1.18, flange 1.18, ring 1.07 (half round), band 1.0 (for a frieze), step 1.09,
    posts (recess with bars, sockets for capstan levers), hoops (width, number of hoops, factor), taper (width, radius factor at its front end).
    r body radius. uneven: differences between hoops. b.zones[kind] lists the (x from, x to, radius) of the zones, for friezes"""
    rng = np.random.default_rng(seed)
    P, x, k, Z = [], 0.0, 1.0, {}
    std = dict(smooth=1.0, disc=1.18, flange=1.18, ring=1.07, band=1.0, step=1.09, posts=.93, taper=1.0)
    add = lambda *q: P.extend(q)
    for z in spec:
        kind, w = z[0], float(z[1])
        if kind == "hoops":
            n, f = z[2], z[3] if len(z) > 3 else 1.12
            for i in range(n):
                a, b = x + w * i / n, x + w * (i + 1) / n
                R = r * k * (f + uneven * rng.uniform(-1, 1))
                add((a, R * .965), (a + (b - a) * .10, R), (b - (b - a) * .10, R), (b, R * .965), (b, r * k * .97), (b + .01, r * k * .97))
            Z.setdefault(kind, []).append((x, x + w, r * k * f))
        elif kind == "taper":
            add((x, r * k), (x + w, r * z[2]))
            Z.setdefault(kind, []).append((x, x + w, r * k))
            k = z[2]
        else:
            R = r * k * (z[2] if len(z) > 2 else std[kind])
            if kind == "ring":
                add(*[(x + w * (.5 - .5 * math.cos(t)), r * k * .99 + (R - r * k * .99) * math.sin(t)) for t in np.linspace(0, np.pi, 7)])
            else:
                add((x, R), (x + w, R))
            Z.setdefault(kind, []).append((x, x + w, R))
        x += w
    P = np.array([(0, 0)] + [(a + i * 1e-5, b) for i, (a, b) in enumerate(P)])
    b = Barrel(P, cal, mat or bronze(patina=.5), trun or (x * .42, 0.0), seg, depth, chamber, soft=soft, rough=rough, mid=False)
    b.zones, b.style = Z, "stacked"
    for a, e, R in Z.get("posts", []):
        d = 2 * np.pi * r * 1.12 / posts * .46
        q = turned([(a - 1, d * .5), (e + 1, d * .5)], 14, b.mat, "x").move(0, 0, r * k * 1.04)
        for i in range(posts):
            b.add(q.rot("x", 360 * (i + .5) / posts))
    return b


# ================================================================ wheels: axle along Y, outer side +Y, centre at the origin
def spin(p, n, a0=0.0):
    """n copies round the axle"""
    return join([p.rot("y", a0 + 360 * i / n) for i in range(n)])


def wheel(d=150.0, spokes=14, width=7.5, felloe=9.5, dish=4.0, hub=(40.0, 29.0), tyre="hoop", wood="oak", iron=IRON, hub_kind="wood", spoke=(4.2, 6.2), felloes=0, tyre_t=1.3, nails=2, hub_wood=None, seg=8, ornament=None):
    """spoked wooden wheel. d over the tyre; width, felloe: section of the wooden rim; dish: spokes lean outwards; hub (length, diameter).
    tyre: hoop (one iron ring), strakes (old: nailed plates). hub_kind: wood (turned nave with iron bands) or steel (flanges and bolts, after 1870).
    spoke (thickness, depth along the axle). felloes: pieces of the rim (0 = one for two spokes). ornament(R): a Part added to every felloe, at its middle on +X"""
    R = d / 2 - tyre_t
    r1 = R - felloe
    nf = felloes or max(4, spokes // 2)
    out = []
    # rim pieces with small gaps
    a = np.radians(np.linspace(-180 / nf, 180 / nf, seg + 1)) * (1 - .10 / R * nf / np.pi)
    P = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    o = ease(np.array([(-width / 2, 0), (-width / 2, felloe), (width / 2, felloe), (width / 2, 0), (-width / 2, 0)]), min(.7, width * .1))[1:-1]
    o = np.concatenate([[(-width / 2 + .8, 0)], o, [(width / 2 - .8, 0)]])
    Q = P[:, None] * (r1 + o[None, :, 1:]) + V(0, 1, 0) * o[None, :, :1]
    f = grid(Q, wrap=True, mat=wood, caps=True, flip=True)
    f.uv = f.uv[:, ::-1]
    e = np.zeros(Q.shape[:2])
    e[:, np.abs(np.abs(o[:, 0]) - width / 2) + np.minimum(np.abs(o[:, 1]), np.abs(o[:, 1] - felloe)) < 1.1] = .55
    e[[0, -1]] = .4
    f.at["edge"] = np.concatenate([e.ravel(), np.full(len(f.v) - e.size, .2)])
    out.append(spin(f, nf, 180 / nf))
    # spokes
    hl, hd = hub
    y0 = -dish
    rh = hd / 2
    t = np.array([0, .06, .14, .3, .5, .72, .9, .965, 1.0])
    w = np.interp(t, [0, .06, .14, .3, .72, .9, 1], [1.25, 1.22, 1.1, 1.0, .93, .92, .98]) * spoke[0]
    h = np.interp(t, [0, .06, .14, .3, .72, .9, 1], [1.1, 1.1, 1.08, .95, .78, .74, .74]) * spoke[1]
    S = np.stack([lerp(rh * .8, r1 + .6, t), lerp(y0, 0, t), 0 * t], 1)
    p = sweep(S, ring(10, .5, k=2.7, a0=np.pi / 10), wood, up=(0, 1, 0), scale=np.stack([w, h], 1))
    p.uv = p.uv[:, ::-1]
    out.append(spin(p, spokes, 180 / spokes))
    # tyre
    if tyre == "hoop":
        c = np.array([(R - .05, -width / 2), (R + tyre_t, -width / 2), (R + tyre_t, width / 2), (R - .05, width / 2)])
        c = ease(np.concatenate([c, c[:1]]), .22)
        out.append(lathe(c, 72, iron).xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)))
        if nails:
            q = []
            for i in range(nf):
                for k in range(nails):
                    b = 2 * np.pi * (i + (k + .5) / nails) / nf
                    q.append(V(math.cos(b), 0, math.sin(b)))
            q = np.array(q)
            out.append(studs(q * (R + tyre_t - .1), q, 2.4, "flat", iron))
            out.append(studs(q * (r1 + .05), -q, 2.0, "nut", iron))
    else:
        ts = tyre_t * 1.3
        a = np.radians(np.linspace(-180 / nf, 180 / nf, seg + 1)) * .965
        c = ease(np.array([(-width / 2 - .2, -.1), (-width / 2 - .2, ts), (width / 2 + .2, ts), (width / 2 + .2, -.1), (-width / 2 - .2, -.1)]), .3, False)[:-1]
        P = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        s = grid(P[:, None] * (R + c[None, :, 1:]) + V(0, 1, 0) * c[None, :, :1], wrap=True, mat=iron, caps=True, flip=True)
        q = np.array([(math.cos(b), y, math.sin(b)) for i, b in enumerate(np.radians(np.linspace(-180 / nf + 5, 180 / nf - 5, 7))) for y in ((-width * .26, width * .26) if i % 2 == 0 else (0,))])
        N = q * (1, 0, 1)
        out.append(spin(s + studs(N * (R + ts - .05) + q * (0, 1, 0), N, 2.9, "rose", iron), nf, 0))
        out.append(spin(join([strap(np.stack([lerp(r1 - .2, R, np.linspace(0, 1, 3)), np.full(3, k * (width / 2)), np.full(3, 0.0)], 1), (0, k, 0), 3.2, .4, iron, end=0) for k in (1, -1)]), nf, 180 / nf))
    # nave
    if hub_kind == "wood":
        y = lambda k: y0 + k * hl
        prof = [(y(-.46), rh * .42), (y(-.46), rh * .80), (y(-.20), rh * .90), (y(-.13), rh * 1.0), (y(.13), rh * 1.0), (y(.20), rh * .88), (y(.54), rh * .66), (y(.54), rh * .40), (y(.50), rh * .38)]
        k = turned(prof, 32, hub_wood or wood, "y", .4)
        k.uv = k.uv[:, ::-1]
        out.append(k)
        for u, v, z in ((-.46, -.39, .815), (-.19, -.14, 1.0), (.14, .19, .985), (.46, .545, .70)):
            r = rh * z + .55
            out.append(turned([(y(u), r - 1.2), (y(u), r), (y(v), r), (y(v), r - 1.2)], 32, iron, "y", .18))
        out.append(turned([(y(.50), rh * .40), (y(.56), rh * .40), (y(.56), rh * .24), (y(.40), rh * .22)], 20, iron, "y", .2))
    else:
        y = lambda k: y0 + k * hl
        t = spoke[1] * .62
        prof = [(y(-.42), rh * .3), (y(-.42), rh * .52), (y0 - t - 3, rh * .56), (y0 - t - 1.2, rh), (y0 - t, rh), (y0 - t, rh * .9)]
        out.append(turned(prof, 32, iron, "y", .25))
        out.append(turned([(y0 - t, rh * .97), (y0 + t, rh * .97)], 32, wood, "y"))
        prof = [(y0 + t, rh * .9), (y0 + t, rh), (y0 + t + 1.2, rh), (y0 + t + 1.8, rh * .62), (y(.36), rh * .52), (y(.40), rh * .44), (y(.40), rh * .47), (y(.48), rh * .45), (y(.50), rh * .36), (y(.50), 0)]
        out.append(turned(prof, 32, iron, "y", .25))
        b = 2 * np.pi * (np.arange(spokes) + .5) / spokes
        q = np.stack([np.cos(b) * rh * .80, np.full(spokes, y0 + t + 1.1), np.sin(b) * rh * .80], 1)
        out.append(studs(q, (0, 1, 0), 2.1, "nut", iron))
        out.append(studs(q * (1, 0, 1) + V(0, y0 - t - 1.1, 0), (0, -1, 0), 2.1, "hex", iron))
        b = np.radians(np.arange(6) * 60 + 20)
        out.append(studs(np.stack([np.cos(b) * rh * .34, np.full(6, y(.44)), np.sin(b) * rh * .34], 1), (0, 1, 0), 1.3, "hex", iron))
    if ornament is not None:
        out.append(spin(ornament(R - felloe / 2) if callable(ornament) else ornament, nf, 0))
    p = join(out)
    q = np.hypot(p.v[:, 0], p.v[:, 2])
    p.at["mud"] = np.clip((q - r1 * .80) / (d / 2 - r1 * .80), 0, 1) ** 1.6
    return p


def solid_wheel(d=95.0, width=14.0, planks=3, wood="oak", iron=IRON, hub=(30.0, 26.0), band=True, nails=20, straps=True):
    """wheel of thick planks held by iron: ox carts, bombards, ship and fort carriages (small ones: truck())"""
    R, w = d / 2 - (1.4 if band else 0), width
    out = []
    e = np.linspace(-R, R, planks + 1)
    for i in range(planks):
        z = np.linspace(e[i] + .15, e[i + 1] - .15, 14)
        x = np.sqrt(np.maximum(R * R - z * z, 0))
        o = np.concatenate([np.stack([x, z], 1), np.stack([-x, z], 1)[::-1]])
        o = o[np.r_[True, np.linalg.norm(np.diff(o, axis=0), axis=1) > .05]]
        out.append(plate(o, w, wood, bevel=.4))
    if band:
        c = np.array([(R - .1, -w / 2 + .3), (R + 1.4, -w / 2 + .3), (R + 1.4, w / 2 - .3), (R - .1, w / 2 - .3)])
        out.append(lathe(ease(np.concatenate([c, c[:1]]), .25), 64, iron).xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)))
        b = 2 * np.pi * (np.arange(nails) + .5) / nails
        N = np.stack([np.cos(b), 0 * b, np.sin(b)], 1)
        out.append(studs(N * (R + 1.35) + V(0, 1, 0) * (np.where(np.arange(nails) % 2, 1, -1) * w * .22)[:, None], N, 2.8, "rose", iron))
    if straps:
        for s in (1, -1):
            for x in (-R * .52, R * .52):
                z = math.sqrt(R * R - x * x) * .9
                out.append(strap([(x, s * w / 2, -z), (x, s * w / 2, z)], (0, s, 0), 4.5, .6, iron, nails=max(9, z * .42), nail=2.2, kind="rose"))
    hl, hd = hub
    k = turned([(-w / 2 - hl * .25, hd * .22), (-w / 2 - hl * .25, hd * .40), (-w / 2, hd * .5), (w / 2, hd * .5), (w / 2 + hl * .3, hd * .36), (w / 2 + hl * .3, hd * .2), (w / 2 + hl * .1, hd * .18)], 24, wood, "y", .4)
    k.uv = k.uv[:, ::-1]
    r = hd * .38
    out += [k, turned([(w / 2 + hl * .18, r), (w / 2 + hl * .18, r + 1.0), (w / 2 + hl * .31, r + .7), (w / 2 + hl * .31, r - .8)], 24, iron, "y", .15)]
    p = join(out)
    p.at["mud"] = np.clip((np.hypot(p.v[:, 0], p.v[:, 2]) - R * .55) / (R * .45), 0, 1) ** 1.3
    return p


def truck(d=36.0, width=11.0, wood="oak", iron=IRON, cast=False):
    """small wheel of a ship or fort carriage"""
    if cast:
        R = d / 2
        p = turned([(-width / 2, R * .2), (-width * .6, R * .34), (-width / 2, R * .36), (-width * .2, R * .42), (-width * .2, R * .78), (-width / 2, R * .84), (-width / 2, R), (width / 2, R), (width / 2, R * .84), (width * .2, R * .78), (width * .2, R * .42), (width / 2, R * .36), (width * .62, R * .32), (width * .62, R * .18)], 36, iron, "y", .4)
        return dab(p, "mud", lambda v: np.clip(np.hypot(v[:, 0], v[:, 2]) / R - .7, 0, 1) * 2.4)
    return solid_wheel(d, width, 2, wood, iron, (width * .3, d * .34), False, 0, False) + join([strap(np.array([(math.cos(a) * d * .36, s * width / 2, math.sin(a) * d * .36) for a in np.linspace(0, 2 * np.pi, 25)[:-1]]), (0, s, 0), 2.6, .5, iron, closed=True, nails=d * .36, nail=1.8, kind="rose") for s in (1, -1)])


def tyre(d=90.0, width=24.0, rim=42.0, tread="lug", n=22, mat="rubber", lug=2.2, skew=0.0, fine=1.0):
    """rubber tyre. rim: diameter of the metal rim; tread: lug (military cross-country), bar (tractor, arrow pattern), block, rib (road), smooth, solid (narrow, for metal wheels). fine: .5 = half the triangles (guns with many wheels)"""
    R, r0, w = d / 2, rim / 2, width / 2
    if tread == "solid":
        c = [(-w, r0), (-w, R - w * .35), (-w * .8, R - w * .1), (-w * .4, R), (w * .4, R), (w * .8, R - w * .1), (w, R - w * .35), (w, r0)]
        return turned(c, 64, mat, "y", .4)
    H = R - r0 - (lug if tread in ("lug", "bar", "block") else 0)
    seg, m = max(36, int(60 * fine)), max(5, int(6 * fine))
    a = np.radians(np.linspace(-128, 128, max(13, int(12 * fine) * 2 + 1)))
    y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8 * w * .97
    z = r0 + H * .47 + np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (.62) * H * np.where(np.cos(a) > 0, .53, .60)
    if tread == "rib":
        k = np.abs(y) < w * .78
        fine = np.linspace(-w * .74, w * .74, 41)
        yy = np.concatenate([y[~k & (a < 0)], fine, y[~k & (a > 0)]])
        zz = np.concatenate([z[~k & (a < 0)], np.interp(fine, y[k], z[k]) - (np.abs(((fine / w * 3.4 + .5) % 1) - .5) < .10) * 1.0, z[~k & (a > 0)]])
        y, z = yy, zz
    p = turned(np.stack([y, z], 1), seg, mat, "y", .1)
    # line of the maker and the bead
    out = [p] + [lathe(np.array(arc(r0 + H * q, 0, .25, 0, 360, 4)), seg, mat).xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)).move(0, s * w * k, 0) for s in (1, -1) for q, k in ((.36, .955), (.70, .93))]
    if tread in ("lug", "bar", "block"):
        T, Nn = np.gradient(np.stack([y, z], 1), axis=0), None
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N2 = np.stack([-T[:, 1], T[:, 0]], 1)
        N2 *= np.sign((N2 * np.stack([y, z - r0 - H * .45], 1)).sum(1))[:, None]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.stack([y, z], 1), axis=0), axis=1))])
        mid = L[-1] / 2
        cw = 2 * math.pi * R / n
        rows = dict(lug=[(-.5, w * 1.42, .46, 0.0), (-.5, w * 1.42, .46, .5)], bar=[(-.6, w * 1.35, .30, 0.0), (-.6, w * 1.35, .30, .5)], block=[(-w * .24, w * .24, .62, 0.0), (w * .36, w * .86, .62, .5), (w * .36, w * .86, .62, .5), (w * .98, w * 1.4, .5, 0.0), (w * .98, w * 1.4, .5, 0.0)])[tread]
        side = dict(lug=(1, -1), bar=(1, -1), block=(1, 1, -1, 1, -1))[tread]
        for (s0, s1, cover, ph), sd in zip(rows, side):
            j = m if tread != "block" or s1 > w else 3
            s = np.linspace(s0, s1, j) * sd + mid
            yy, zz = np.interp(s, L, y), np.interp(s, L, z)
            nn = np.stack([np.interp(s, L, N2[:, i]) for i in (0, 1)], 1)
            off = (np.abs(s - mid) / w) * (skew or (12 if tread == "bar" else 0)) / R
            P = np.stack([zz * np.sin(off), yy, zz * np.cos(off)], 1)
            U = np.stack([nn[:, 1] * np.sin(off), nn[:, 0], nn[:, 1] * np.cos(off)], 1)
            b = cw * cover
            o = np.array([(-b / 2, -.3), (b / 2, -.3), (b / 2 * .88, lug * .82), (b / 2 * .74, lug), (-b / 2 * .74, lug), (-b / 2 * .88, lug * .82)])
            sc = np.ones((j, 2))
            sc[-1, 1] = .25 if s1 > w else 1
            sc[-2, 1] = .8 if s1 > w else 1
            out.append(spin(sweep(P, o, mat, up=U, scale=sc), n, 360 / n * ph))
    p = join(out)
    p.at["mud"] = np.clip((np.hypot(p.v[:, 0], p.v[:, 2]) - lerp(r0, R, .35)) / (R - r0) * 1.1, 0, 1)
    return p


def disc_wheel(d=90.0, width=24.0, rim=42.0, tread="lug", n=22, disc="dish", bolts=8, holes=0, paint="paint #5b6348", hub=(16.0, 15.0), dish=5.0, lug=2.2, skew=0.0, split=True, fine=1.0):
    """pressed steel wheel with a rubber tyre. disc: dish, cone, flat, spokes (cast, few thick spokes); holes: round lightening holes"""
    r0, w = rim / 2, width / 2
    sg = lambda q: max(18, int(q * fine))
    out = [tyre(d, width, rim, tread, n, lug=lug, skew=skew, fine=fine)]
    f = w * .72
    out.append(turned([(-f, r0 - 2.2), (-f, r0 + 2.2), (-f + .9, r0 + 2.4), (-f + 1.4, r0 + .3), (-f * .3, r0 - 1.0), (f * .3, r0 - 1.0), (f - 1.4, r0 + .3), (f - .9, r0 + 2.4), (f, r0 + 2.2), (f, r0 - .6), (f - 2.0, r0 - 2.6), (-f + 2, r0 - 2.6), (-f, r0 - 2.2)], sg(48), paint, "y", .2, mid=False))
    y1 = f * .25
    g = dict(dish=lambda r: y1 + dish * np.sin(np.clip((r0 - 2 - r) / (r0 * .62), 0, 1) * np.pi * .5), cone=lambda r: y1 + dish * (r0 - r) / r0, flat=lambda r: y1 + 0 * r, spokes=lambda r: y1 + dish * (r0 - r) / r0)[disc]
    rr = np.linspace(r0 - 2.4, hub[1] * .4, 12)
    if disc == "spokes":
        for i in range(max(5, holes)):
            P = np.stack([rr, g(rr), 0 * rr], 1)
            out.append(sweep(P, ring(10, .5, k=3), paint, up=(0, 1, 0), scale=np.stack([np.linspace(6, 9, 12), np.linspace(4, 6, 12)], 1)).rot("y", 360 * i / max(5, holes)))
    elif holes:
        c = np.radians(np.linspace(0, 360, 65)[:-1])
        ro, ri, rh = r0 - 2.2, hub[1] * .4, (r0 - hub[1] * .5) * .27
        rm = lerp(hub[1] * .5, r0, .56)
        hs = [np.stack([math.cos(2 * np.pi * i / holes) * rm + np.cos(c[::4]) * rh, math.sin(2 * np.pi * i / holes) * rm + np.sin(c[::4]) * rh], 1) for i in range(holes)]
        p = plate(np.stack([np.cos(c), np.sin(c)], 1) * ro, .8, paint, holes=hs + [np.stack([np.cos(c[::3]), np.sin(c[::3])], 1) * ri], bevel=.12)
        p.v[:, 1] += g(np.hypot(p.v[:, 0], p.v[:, 2]))
        out.append(p)
        for h in hs:
            q = np.stack([h[:, 0], g(np.hypot(h[:, 0], h[:, 1])) + .4, h[:, 1]], 1)
            out.append(tube(q, .55, 6, paint, closed=True))
    else:
        out.append(turned(np.concatenate([np.stack([g(rr) + .5, rr], 1), np.stack([g(rr) - .5, rr], 1)[::-1]]), sg(56), paint, "y", .1, mid=False))
    if split and bolts:
        b = 2 * np.pi * np.arange(bolts * 2) / bolts / 2
        out.append(turned([(y1 + .4, r0 - 6), (y1 + 1.5, r0 - 5.8), (y1 + 1.5, r0 - 2.4), (y1 + .4, r0 - 2.2)], sg(44), paint, "y", .2, mid=False))
        out.append(studs(np.stack([np.cos(b) * (r0 - 4), np.full(len(b), y1 + 1.45), np.sin(b) * (r0 - 4)], 1), (0, 1, 0), 1.7, "nut", paint))
    hl, hd = hub
    yh = float(g(np.array([hd * .45]))[0])
    out.append(turned([(-w * .9, hd * .30), (-w * .9, hd * .55), (-w * .5, hd * .6), (yh - 1, hd * .62), (yh + 1.2, hd * .62), (yh + 1.4, hd * .46), (yh + hl * .45, hd * .42), (yh + hl * .5, hd * .36), (yh + hl * .5, hd * .30), (yh + hl * .62, hd * .27), (yh + hl * .66, hd * .2), (yh + hl * .66, 0)], 26, paint, "y", .25, mid=False))
    b = 2 * np.pi * (np.arange(6) + .3) / 6
    out.append(studs(np.stack([np.cos(b) * hd * .54, np.full(6, yh + 1.1), np.sin(b) * hd * .54], 1), (0, 1, 0), 1.8, "nut", "steel dirt=.6"))
    p = join(out)
    p.at["mud"] = np.maximum(p.at.get("mud", 0), np.clip(1.1 - np.abs(np.hypot(p.v[:, 0], p.v[:, 2]) - r0) / 7, 0, .55))
    return p


# ================================================================ carriages before 1880
class Carriage:
    """a carriage in cm, standing on z = 0, axle at x = 0. body: everything fixed to the trail; mount: follows the barrel (elevating screw);
    ground: stays on the ground; wheels: [(Part of the left wheel, (x, y, z), both sides, axle number)]; trun: (x, z) where the trunnions lie"""

    def __init__(self, trun=(0.0, 110.0)):
        self.body, self.mount, self.ground, self.wheels, self.trun = [], [], [], [], trun
        self.gap = lambda x: 20.0

    def add(self, p, to="body"):
        getattr(self, to).append(p)
        return self


def normals2(P):
    """directions to the left of a line in the xz plane"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], 1)


def xz(P, y=0.0):
    """points (x, z) -> (x, y, z)"""
    P = np.asarray(P, float)
    return np.stack([P[:, 0], np.broadcast_to(np.asarray(y, float), (len(P),)), P[:, 1]], 1)


def cap_square(at, tr=6.0, t=10.0, iron=IRON, normal=(0.0, 1.0), chain_=True):
    """iron cap over a trunnion of radius tr lying at (x, z) on a cheek t thick (middle of the cheek at y = 0), with eye bolts, keys and chain. normal: away from the edge"""
    x, z = at
    R, w = tr + 1.0, V(*normal)
    u = V(w[1], -w[0])
    a = np.radians(np.linspace(8, 172, 15))
    q = [(R + 10, .7), (R + 5, .7), (R + 1.2, .7)] + [(R * math.cos(b), max(.7, R * math.sin(b))) for b in a] + [(-R - 1.2, .7), (-R - 5, .7), (-R - 10, .7)]
    P = np.array([V(x, z) + u * i + w * j for i, j in q])
    M = -normals2(P)
    M *= np.sign((M * w).sum(1))[:, None]
    out = [strap(xz(P), xz(M), t * .72, .9, iron)]
    W = V(w[0], 0, w[1])
    for i in (R + 7, -R - 7):                                   # eye bolts with keys
        c = V(x, z) + u * i + w * 1.5
        c = V(c[0], 0, c[1])
        out.append(tube([c, c + W * 5.2], 1.25, 8, iron))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (0, 1, 0), (-u[0], 0, -u[1]), W, c + W * 2.6
        out.append(body([(-4.2, .3, -.25, .25, 4), (-3.6, .9, -.3, .3, 4), (3.4, .7, -.3, .3, 4), (3.9, .2, -.2, .2, 4)], 8, iron).xf(m))
    if chain_:
        c = V(x, z) + u * (-R - 7)
        out.append(chain(path([(c[0], t * .5 - .5, c[1] + 4.0), (c[0] - 2, t * .5 + 1.4, c[1] - 1), (c[0] - 5, t * .5 + 1.6, c[1] - 9), (c[0] - 9, t * .5 + 1.0, c[1] - 6)], 24), 2.6, .42, iron))
    return join(out)


def cheeks(top, depth, t=10.0, gap=lambda x: 18.0, wood="oak", iron=IRON, notches=(), tr=6.0, caps=True, plates=True, shoe=.24, bolts=(.08, .30, .52, .74), bolt_d=4.6, nail=2.0, end_r=.7, bevel=.7, bottom=None, flange=0.0, rivets_=9.0, front=.3):
    """the two side pieces of a carriage. top: upper edge [(x, z)] from the front to the trail end; depth: [(x, height of the cheek)];
    gap(x): distance of the inner face from the middle; notches: x of the trunnion holes, the first one gets the cap square; shoe: part of the length shod with iron at the trail end;
    bolts: places (0-1) of the cross bolts. flange > 0: riveted steel plates instead of timber (t about 1.2). Returns the Part of both sides"""
    top, dp = np.asarray(top, float), np.asarray(depth, float)
    T = path(top, 90) if len(top) > 2 else np.stack([np.linspace(top[0, k], top[1, k], 60) for k in (0, 1)], 1)
    N = -normals2(T)                                            # upwards (the line runs to -x)
    N *= np.sign(N[:, 1:])
    D = np.interp(-T[:, 0], -dp[:, 0], dp[:, 1])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))])
    L = s[-1]
    B = T - N * D[:, None]
    dl = float(D[-1])
    k = s > L - dl * end_r                                      # round heel of the trail
    q = (s[k] - (L - dl * end_r)) / (dl * end_r)
    B[k] += N[k] * (dl * (1 - np.sqrt(np.maximum(1 - q ** 2.2, 0))))[:, None] * .78
    k = s < D[0] * front                                        # eased lower front corner
    q = 1 - s[k] / (D[0] * front)
    B[k] += N[k] * (D[0] * front * (1 - np.sqrt(np.maximum(1 - q ** 2, 0))))[:, None]
    E, sE = T.copy(), s.copy()                                  # upper edge with trunnion holes
    parts = []
    for x in notches:
        z = float(np.interp(-x, -T[:, 0], T[:, 1]))
        R = tr + (.5 if plates else .2)
        a = np.radians(np.linspace(0, -180, 13))
        c = np.stack([x + R * np.cos(a), z + R * np.sin(a) * .96], 1)
        c = np.concatenate([[(x + R + .05, float(np.interp(-x - R, -T[:, 0], T[:, 1])))], c, [(x - R - .05, float(np.interp(-x + R, -T[:, 0], T[:, 1])))]])
        f, g = E[:, 0] > x + R + .4, E[:, 0] < x - R - .4
        sE = np.concatenate([sE[f], np.interp(-c[:, 0], -T[:, 0], s), sE[g]])
        E = np.concatenate([E[f], c, E[g]])
    F = np.stack([np.interp(sE, s, B[:, k]) for k in (0, 1)], 1)
    p = slab(E, F, t, wood, bevel)
    parts.append(p)
    EN = -normals2(E)
    EN[EN[:, 1] < -.2] *= -1
    if flange:                                                  # angle iron along the edges
        for P_, M in ((T, N), (B, -N)):
            for y in (-1, 1):
                if y * flange > 0:
                    Q = P_ - M * abs(flange) / 2
                    parts.append(strap(xz(Q, y * t / 2), (0, y, 0), abs(flange), .8, wood, nails=rivets_, nail=1.7))
            parts.append(strap(xz(P_, abs(flange) * .32), xz(M), abs(flange) * .8, .8, wood))
    if plates and len(notches):
        x0, x1 = notches[0] + tr + 16, (notches[-1]) - tr - 16
        k = (E[:, 0] < x0) & (E[:, 0] > x1)
        parts.append(strap(xz(E[k] + EN[k] * .02), xz(EN[k]), t * .92, .7, iron))
        for x in (x0 - 4, x1 + 4):
            z = float(np.interp(-x, -T[:, 0], T[:, 1]))
            m = N[int(np.argmin(np.abs(T[:, 0] - x)))]
            parts.append(studs([(x, y, z + .7) for y in (-t * .25, t * .25)], (m[0], 0, m[1]), nail * 1.3, "rose", iron))
    if caps and len(notches):
        m = N[int(np.argmin(np.abs(T[:, 0] - notches[0])))]
        parts.append(cap_square((notches[0], float(np.interp(-notches[0], -T[:, 0], T[:, 1]))), tr, t, iron, m))
    if shoe:
        k = s > L * (1 - shoe)
        J = np.concatenate([B[k], T[-1:] + (0, .3)])
        J = path(J, 26)
        M = normals2(J)
        M *= np.sign(((J - (T[-1] * .35 + B[k][0] * .65 + N[-1] * dl * .5)) * M).sum(1))[:, None]
        parts.append(strap(xz(J), xz(M), t * .92, .8, iron, nails=11, nail=nail * 1.2, kind="rose"))
    for f in bolts:
        i = int(np.argmin(np.abs(s - f * L)))
        c = T[i] - N[i] * D[i] * .5
        parts.append(studs([(c[0], t / 2 - .1, c[1])], (0, 1, 0), bolt_d * (1 if flange else 1.7), "nut" if flange else "boss", iron))
        parts.append(studs([(c[0], -t / 2, c[1])], (0, -1, 0), bolt_d * .7, "hex", iron))
    p = join(parts)
    p.v[:, 1] += t / 2 + gap(p.v[:, 0])
    return p.both()


def transom(x, z, w, h, gap, wood="oak", tilt=0.0, bevel=.6):
    """cross timber between the cheeks: w along the gun, h high"""
    g = float(gap(x)) + .6
    return beam((x, -g, z), (x, g, z), w, h, wood, bevel).rot("y", tilt, (x, 0, z))


def axletree(track=150.0, hub=(40.0, 29.0), dish=4.0, z=75.0, w=15.0, h=17.0, arm=8.0, wood="oak", iron=IRON, inner=.46, outer=.56, x=0.0, straps_=(), pins=True):
    """axle: timber body (w 0 = a bare iron bar) between the wheels, iron arms through the hubs, washers and linch pins. track: middle to middle of the tyres"""
    y0 = track / 2 - dish - hub[0] * inner
    y1 = track / 2 - dish + hub[0] * outer
    out = []
    if w:
        b = box(2 * y0 - 2, w, h, wood, 1.0).rot("z", 90)
        out.append(b.move(x, 0, z))
        out += [hoop((x, s * (y0 - 4), z), (0, 1, 0), w, h, 5, .7, iron, 1.2) for s in (1, -1)]
        out += [hoop((x, s * k, z), (0, 1, 0), w, h, 4.5, .7, iron, 1.2) for k in straps_ for s in (1, -1)]
        out.append(strap([(x, -y0 + 2, z - h / 2), (x, y0 - 2, z - h / 2)], (0, 0, -1), w * .5, 1.2, iron))
    else:
        out.append(turned([(-y0, arm * .62), (y0, arm * .62)], 20, iron, "y").move(x, 0, z))
    for s in (1, -1):
        a = turned([(y0 - 5, arm * .55), (y0 - 1.6, arm * .55), (y0 - 1.6, arm * 1.25), (y0 - .1, arm * 1.25), (y0 - .1, arm * .56), (y1, arm * .42), (y1, arm * .72), (y1 + .8, arm * .72), (y1 + .8, arm * .40), (y1 + 5, arm * .38), (y1 + 5.6, arm * .3), (y1 + 5.6, 0)], 20, iron, "y", .15)
        if pins:                                                # linch pin with its curl
            a = a + rod(path([(0, y1 + 2.6, -arm * .85), (0, y1 + 2.6, arm * .7), (0, y1 + 3.8, arm * 1.05), (0, y1 + 3.0, arm * 1.25), (0, y1 + 1.8, arm * 1.1)], 14), .62, iron, 7)
        out.append(a.scale((1, s, 1)).move(x, 0, z))
    return join(out)


def elevating_screw(at, L=34.0, d=5.0, kind="cross", brass="brass dirt=.5 rough=.45", iron="iron dirt=.5", w=0.0, arm=13.0):
    """screw under the breech, its top at the point at. kind: cross (four arms on the screw), wheel (nut with a hand wheel). Returns (screw, nut with its bed)"""
    at = np.asarray(at, float)
    s = threaded(d, L, d * .3, iron).move(0, 0, -L) + turned([(-1.6, 0), (-1.6, d * .62), (-.3, d * .72), (.4, d * .55), (.6, 0)], 18, iron, "z", .2)
    z = -L * .30
    hub = turned([(-1.8, d * .5), (-1.8, d * .86), (1.8, d * .86), (1.8, d * .5)], 18, iron, "z", .3).move(0, 0, z)
    for i in range(4):
        hub = hub + rod(path([(0, 0, z), (arm * .6, 0, z), (arm, 0, z + 1.4)], 6), np.array([1.1, 1.0, .9, .95, 1.2, 1.3]), iron, 8).rot("z", 90 * i + 30) + ball(1.5, iron, 10).move(arm, 0, z + 1.4).rot("z", 90 * i + 30)
    nut = turned([(-3.5, d * .5), (-3.5, d * .95), (-.6, d * 1.0), (-.6, d * 1.5), (.6, d * 1.5), (.6, d * .9), (1.6, d * .75), (1.6, d * .5)], 24, brass, "z", .25).move(0, 0, -L * .55)
    if kind == "wheel":
        nut = nut + handwheel(arm * 2, 4, 2.0, iron, False, 0).rot("y", -90).move(0, 0, -L * .55 + 2.5)
        return s.move(at), nut.move(at)
    return (s + hub).move(at), nut.move(at)


def towing_eye(at, d=11.0, wire=3.0, neck=12.0, iron=IRON, turn=0.0, tilt=0.0):
    """ring at the end of a trail, lying flat, opening behind the point at"""
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    r = d / 2 + wire / 2
    p = tube(np.stack([-neck - r + np.cos(t) * r, np.sin(t) * r, 0 * t], 1), wire / 2 * 1.1, 10, iron, closed=True)
    p = p + body([(-neck - wire * .2, wire * .55, -wire * .5, wire * .5, 3), (-neck * .4, wire * .8, -wire * .6, wire * .6, 3), (1, wire * 1.2, -wire * .7, wire * .7, 4)], 14, iron)
    return p.rot("x", turn).rot("y", tilt).move(at)


def chest(l=75.0, w=36.0, h=26.0, mat="oak", iron=IRON, lid="roof", handles_=True):
    """ammunition chest standing on z = 0, long side along X; lid: roof, flat, round"""
    b = box(l, w, h, mat, .6).move(0, 0, h / 2)
    if lid == "roof":
        o = [(-w / 2 - 1.5, 0), (w / 2 + 1.5, 0), (w / 2 + 1.5, 1.6), (0, w * .24), (-w / 2 - 1.5, 1.6)]
    elif lid == "round":
        o = [(-w / 2 - 1.5, 0), (w / 2 + 1.5, 0)] + [(math.cos(a) * (w / 2 + 1.5), 1.4 + math.sin(a) * w * .16) for a in np.linspace(0, np.pi, 9)]
    else:
        o = [(-w / 2 - 1.5, 0), (w / 2 + 1.5, 0), (w / 2 + 1.5, 3), (-w / 2 - 1.5, 3)]
    r = plate(o, l + 3, mat, plane="yz", bevel=.4).move(0, 0, h + .3)
    r.uv = r.uv[:, ::-1]
    top = max(z for _, z in o) + h
    out = [b, r]
    for x in (-l * .36, l * .36):
        out.append(strap([(x, y, z) for y, z in ((-w / 2, 2), (-w / 2, h * .5), (-w / 2, h - 1))], (0, -1, 0), 4, .5, iron, nails=8, nail=1.5))
        out.append(strap([(x, y, z) for y, z in ((w / 2, 2), (w / 2, h * .5), (w / 2, h - 1))], (0, 1, 0), 4, .5, iron, nails=8, nail=1.5))
        q = np.array([(x, y, z + h + .3) for y, z in (o[2:] if lid != "flat" else o[2:])])
        n = -normals2(q[:, 1:]) if len(q) > 1 else None
        n = n * np.sign(n[:, 1:] + 1e-6)
        out.append(strap(q, np.stack([0 * n[:, 0], n[:, 0], n[:, 1]], 1), 4, .5, iron))
    for x in (-1, 1):
        for y in (-1, 1):                                       # corner irons
            out.append(strap([(x * l / 2, y * (w / 2 - 2.6), 1), (x * l / 2, y * (w / 2 - 2.6), h - 1)], (x, 0, 0), 4.5, .4, iron, nails=8, nail=1.4))
        if handles_:
            out.append(tube(path([(x * l / 2, -7, h * .62), (x * (l / 2 + 2.5), -6.5, h * .55), (x * (l / 2 + 2.8), 0, h * .5), (x * (l / 2 + 2.5), 6.5, h * .55), (x * l / 2, 7, h * .62)], 14), .8, 8, iron))
    out.append(strap([(0, w / 2 + .2, h * .95), (0, w / 2 + .6, h * .8), (0, w / 2 + .3, h * .55)], (0, 1, 0), 3.4, .6, iron) + ringbolt((0, w / 2, h * .58), (0, 1, 0), 3.4, .7, iron, plate_d=2.4))
    return join(out)


def as_wheel(w, **kw):
    """a wheel Part, or the arguments for wheel()"""
    return w if isinstance(w, Part) else wheel(**{**kw, **(w or {})})


def field_carriage(b, kind="bracket", axis=112.0, x=2.0, trail=250.0, wheel_=None, track=150.0, wood="oak", iron=IRON, t=None, front=44.0, depth=None, slope=9.0, travel=0.0, axle=(16.0, 17.0), hub=None, dish=4.0,
                   screw="cross", chest_=False, eye=True, tools=True, hooks=True, chain_=True, caps=True, bolts=None, gap=None, shoe=.22, bucket_=True, plates_=True):
    """two-wheeled carriage for a Barrel. kind: bracket (two long cheeks, 1450-1850 and most Asian guns), block (one trail beam with two short cheeks: Britain 1792, USA, most after 1830),
    iron (riveted steel plates, 1860-1900). axis: height of the trunnions, x: trunnions in front of (+) the axle, trail: from the axle to the trail end, front: cheeks in front of the axle,
    depth: heights of the cheeks [(x, h)], slope: fall of the cheeks at the gun in degrees, travel: second trunnion hole so far behind the first, axle: timber section (0, 0 = iron bar),
    tools: True or a list of Parts lying along the cheeks. Returns a Carriage"""
    c = b.cal
    w = as_wheel(wheel_, wood=wood, iron=iron)
    zw = w.size()[1][2]
    hub = hub or (wheel_.get("hub", (40.0, 29.0)) if isinstance(wheel_, dict) else (40.0, 29.0))
    dish = wheel_.get("dish", dish) if isinstance(wheel_, dict) else dish
    C = Carriage((x, axis))
    C.wheels.append((w, (0, track / 2, zw), True, 0))
    tr = b.tr or c * .5
    g0 = b.tl[0] + .3 if b.tl[0] else float(b.r(b.trun[0])) + 1
    gb = max(float(b.r(k)) for k in np.linspace(0, c, 9)) + 1.4
    tan = math.tan(math.radians(slope))
    if kind == "bracket":
        gap = gap or (lambda q, k=max(0, gb - g0) / max(20, b.trun[0]): g0 + k * (x - np.asarray(q, float)))
        t = t or c * .86
        dp = depth or [(front, c * 2.9), (x, c * 2.95), (-trail * .36, c * 2.6), (-trail * .72, c * 2.1), (-trail, c * 1.95)]
        de = dp[-1][1]
        xb = -trail * .30
        top = [(front, axis + (front - x) * tan), (x, axis), (xb * .55, axis + (xb * .55 - x) * tan * 1.05), (xb, axis + (xb - x) * tan * 1.18)]
        end = V(-trail, de * .94)
        top += [tuple(lerp(np.array(top[-1]), end, f) + V(0, 1) * h) for f, h in ((.36, -c * .10), (.68, -c * .14), (1.0, 0))]
        N = [x] + ([x - travel] if travel else [])
        C.body.append(cheeks(top, dp, t, gap, wood, iron, N, tr, caps, True, shoe, bolts or (.12, .335, .52, .72), c * .36, front=.3))
        line = path(top, 60)
        C.top = lambda q: np.interp(-np.asarray(q, float), -line[:, 0], line[:, 1])
        dq = lambda q: float(np.interp(-q, [-a for a, _ in dp], [h for _, h in dp]))
        for f, h, wd in ((front - c * 1.1, 1.3, c * .9), (-trail * .335, 1.25, c * .95), (-trail * .60, 1.1, c * 1.0)):
            if f == -trail * .335 and screw:
                continue
            C.body.append(transom(f, float(C.top(f)) - dq(f) * .52, wd, c * h, gap, wood, 10))
        xe = -trail + de * .95                                  # trail plank with the hole for the limber pin
        ze = float(C.top(xe)) - de * .42
        q = transom(xe, ze, c * 2.6, c * .85, gap, wood, 0)
        q = q + turned([(-.4, c * .30), (-.4, c * .62), (.5, c * .62), (.9, c * .36), (.9, c * .30), (-1, c * .28), (-3, 0)], 24, iron, "z", .15).move(xe - c * .2, 0, ze + c * .43)
        q = q + strap([(xe + c * 1.1, 0, ze + c * .43), (xe - c * 1.1, 0, ze + c * .43)], (0, 0, 1), c * 1.5, .5, iron, nails=c * .55, nail=1.6)
        tilt = math.degrees(math.atan2(top[-1][1] - top[-3][1], top[-1][0] - top[-3][0])) - 180
        C.body.append(q.rot("y", -tilt, (xe, 0, ze)))
        ax, ah = axle
        zt = float(C.top(0)) - dq(0)
        if ax:                                                  # clamps that hold the axle to the cheeks
            y = float(gap(0)) + t / 2
            C.body.append(join([hoop((0, s * y, (zt + 6 + zw - ah / 2) / 2), (0, 1, 0), ax + .6, zt + 6 - zw + ah / 2, 5, .8, iron, 1.0) for s in (1, -1)]))
            if zt > zw + ah / 2 - 2:
                C.body.append(join([beam((-ax * .5, s * y, (zt + 3 + zw + ah / 2) / 2), (ax * .5, s * y, (zt + 3 + zw + ah / 2) / 2), t, max(2, zt + 3 - zw - ah / 2), wood, .5) for s in (1, -1)]))
    else:
        steel = kind == "iron"
        t = t or (1.3 if steel else c * .72)
        gap = gap or (lambda q, a=g0: np.where(np.asarray(q, float) > -60, a, a - (np.minimum(-60 - np.asarray(q, float), trail) * (a - c * .75) / trail if steel else 0)))
        if steel:
            dp = depth or [(front, c * 2.4), (x, c * 3.6), (-trail * .4, c * 3.0), (-trail * .8, c * 1.9), (-trail, c * 1.7)]
            de = dp[-1][1]
            top = [(front, axis + 1), (x, axis), (-trail * .2, axis - 6), (-trail * .36, axis - 16)]
            end = V(-trail, de * .95)
            top += [tuple(lerp(np.array(top[-1]), end, f)) for f in (.5, 1.0)]
            C.body.append(cheeks(top, dp, t, gap, wood, iron, [x], tr, caps, True, 0, bolts or (.1, .3, .5, .7, .86), 3.2, flange=5.0, bevel=.2, end_r=.5))
            line = path(top, 60)
            C.top = lambda q: np.interp(-np.asarray(q, float), -line[:, 0], line[:, 1])
            dq = lambda q: float(np.interp(-q, [-a for a, _ in dp], [h for _, h in dp]))
            for f in (.16, .42, .7):
                xx = lerp(front * .4, -trail, f)
                C.body.append(turned([(-float(gap(xx)), 2.6), (float(gap(xx)), 2.6)], 14, wood, "y").move(xx, 0, float(C.top(xx)) - dq(xx) * .5))
            xe = -trail + 14
            C.body.append(transom(xe, float(C.top(xe)) - de * .45, 24, de * .5, gap, wood, 0, .4))
            zb = float(C.top(xe)) - dq(xe) * .86                # shoe plate under the trail
            q = path([(-trail - 4, 5), (-trail + 2, .6), (-trail + 22, .4), (-trail + 36, 4)], 14)
            C.body.append(strap(xz(q), (0, 0, 1), 2 * float(gap(-trail)) + 2 * t + 4, 1.0, iron, nails=0))
            C.body.append(join([slab([(xe + 8, zb + 8), (xe - 8, zb + 8)], [(xe + 14, .8), (xe - 12, .8)], 1.0, iron, .15).move(0, y, 0) for y in (-float(gap(xe)) + 1, float(gap(xe)) - 1)]))
        else:
            xf = -c * 6.6
            top = [(front, axis + 2.0), (x, axis), (xf * .5, axis - c * .5), (xf * .85, axis - c * 1.35), (xf * 1.15, axis - c * 2.5)]
            dp = depth or [(front, c * 2.2), (x, c * 3.0), (xf * .5, c * 2.9), (xf * 1.15, c * 1.7)]
            C.body.append(cheeks(top, dp, t, gap, wood, iron, [x], tr, caps, True, 0, bolts or (.16, .42, .68, .88), c * .34, end_r=.9, front=.5))
            line = path(top, 40)
            C.top = lambda q: np.interp(-np.asarray(q, float), -line[:, 0], line[:, 1])
            z0 = zw + axle[1] * .5 + c * .9                     # the trail beam
            S = path([(front * .5, z0 + 2), (0, z0), (-trail * .45, lerp(z0, 13, .47)), (-trail * .86, 15), (-trail, 14)], 40)
            wd = np.interp(-S[:, 0], [-front, 0, trail * .32, trail * .5, trail], [g0, g0, g0, c * .80, c * .66])
            hd = np.interp(-S[:, 0], [-front, 0, trail * .4, trail], [c * 1.0, c * 1.05, c * .92, c * .66])
            T_, S_, N_ = frames(xz(S), (0, 0, 1))
            o = ease(np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]) * 1.0, .12, False)[:-1]
            q = sweep(xz(S), o, wood, up=(0, 0, 1), scale=np.stack([wd, hd], 1))
            q.uv = q.uv[:, ::-1]
            C.body.append(q)
            k = S[:, 0] < -trail * .80
            C.body.append(strap(np.concatenate([xz(S[k]) - N_[k] * hd[k][:, None], [[-trail - .4, 0, S[-1, 1] + hd[-1] * .6]]]), np.concatenate([-N_[k], [[-1, 0, 0]]]), c * 1.1, .8, iron, nails=10, nail=2.4, kind="rose"))
            C.body.append(strap(xz(S[k]) + N_[k] * hd[k][:, None], N_[k], c * .8, .7, iron, nails=12, nail=2.0))
            for f in (.36, .62, .8):
                i = int(f * 39)
                C.body.append(hoop((S[i, 0], 0, S[i, 1]), T_[i], wd[i] * 2, hd[i] * 2, 4.5, .7, iron, 1.5, nails=1))
            i = 33                                              # handles at the trail
            for s in (1, -1):
                y = s * wd[i]
                C.body.append(tube(path([(S[i, 0] - 12, y, S[i, 1]), (S[i, 0] - 11, y + s * 6, S[i, 1] + 1), (S[i, 0] + 11, y + s * 6, S[i, 1] + 4), (S[i, 0] + 12, y, S[i, 1] + 4)], 16), 1.2, 8, iron))
            xe = -trail
            dq = lambda q: float(np.interp(-q, -S[:, 0], hd)) * 2
            C.beam = (S, wd, hd)
            C.body.append(join([ringbolt((S[i, 0], s * wd[i], S[i, 1] + 2), (0, s, 0), 7, 1.3, iron) for i in (24,) for s in (1, -1)]))
        if eye:
            C.body.append(towing_eye((-trail + 3, 0, 14 if not steel else float(C.top(-trail + 14)) - dp[-1][1] * .4), iron=iron))
        ax, ah = axle
        if ax:
            y = g0 + t / 2
            zt = float(C.top(0)) - (dq(0) if steel else 0) if steel else axis - c * 3.0
            C.body.append(join([hoop((0, s * y, lerp(zw - ah / 2, axis - c * 1.4, .5)), (0, 1, 0), ax + .6, axis - c * 1.4 - zw + ah / 2, 4.6, .8, iron, 1.0) for s in (1, -1)]))
    C.gap = gap
    C.body.append(axletree(track, hub, dish, zw, axle[0], axle[1], c * .62 if axle[0] else 8.0, wood, iron))
    if screw:                                                   # under the breech
        xs = x - b.trun[0] * (.93 if kind != "iron" else .8)
        zs = axis - b.trun[1] - float(b.r(b.trun[0] + (xs - x))) - .4
        floor = float(np.interp(-xs, -C.beam[0][:, 0], C.beam[0][:, 1] + C.beam[2])) if kind == "block" else float(C.top(xs)) - c * 2.1
        if kind == "bracket":
            L = min(max(24.0, zs - floor + 14), 46)
            sc, nut = elevating_screw((xs, 0, zs - 4.4), L, c * .4, screw, arm=min(13, float(gap(xs)) - 5))
            C.mount.append(sc)
            C.mount.append(box(c * 4.4, c * 1.6, 3.6, wood, .5).move(xs + c * 1.5, 0, zs - 2.2))
            C.body += [nut, transom(xs, zs - 4.4 - L * .55 - 5.5, c * 1.3, 9, gap, wood, 0)]
        else:
            L = max(20.0, (zs - floor) * 1.5)
            sc, nut = elevating_screw((xs, 0, zs), L, c * .4, screw, arm=12)
            nut.v[:, 2] += floor + 1.5 - (zs - L * .55 - 1.0)
            C.mount.append(sc)
            C.body.append(nut)
            if kind == "iron":
                C.body.append(transom(xs, floor - 5, c * 1.2, 8, gap, wood, 0, .3))
    if hooks:                                                   # drag hooks at the cheeks
        for s in (1, -1):
            xx = front - c * .9
            yy = float(gap(xx)) + t
            C.body.append(hook((xx, s * yy, float(C.top(xx)) - c * 1.5), (-.5, s, 0), (0, 0, 1), 9, 1.7, iron) + studs([(xx, s * (yy - .1), float(C.top(xx)) - c * 1.5)], (0, s, 0), 7, "flat", iron))
    if kind == "bracket" and hooks:                             # rings and pointing irons at the trail
        for s in (1, -1):
            for f in (.55, .80):
                xx = -trail * f
                C.body.append(ringbolt((xx, s * (float(gap(xx)) + t), float(C.top(xx)) - dq(xx) * .35), (0, s, 0), 9, 1.5, iron))
    if chest_:
        q = chest(trail * .30, 2 * float(gap(-trail * .48)) - 1.5, c * 1.9, wood, iron) if chest_ is True else chest_
        xx = -trail * .485
        zz = float(C.top(xx))
        C.body.append(q.rot("y", -math.degrees(math.atan2(float(C.top(xx + 20)) - float(C.top(xx - 20)), 40)), (0, 0, 0)).move(xx, 0, zz - c * .9))
    if tools:
        T = tools if isinstance(tools, (list, tuple)) else [sponge(min(trail * .88, b.L * 1.05), c), handspike(min(170, trail * .62))]
        for i, p in enumerate(T):
            s = -1 if i % 2 == 0 else 1
            xa, xb = -trail * .16, -trail * .82
            side = (lambda q: float(gap(q)) + t) if kind != "block" else (lambda q: float(np.interp(-q, -C.beam[0][:, 0], C.beam[1])) + (t if q > xf * .9 else 0))
            f = (lambda q: float(C.top(q)) - (c * .75 if kind == "bracket" else dq(q) * .4)) if kind != "block" else (lambda q: float(np.interp(-q, -C.beam[0][:, 0], C.beam[0][:, 1])))
            if kind == "block":
                xa, xb = xf * 1.25, -trail * .70
            y = max(side(xa), side(xb)) + 4.2
            a, e = V(xa, s * y, f(xa) + 2), V(xb, s * y, f(xb) + 2)
            d = (a - e) / np.linalg.norm(a - e)
            lo, hi = p.size()[0][0], p.size()[1][0]
            q = p.move(-lo, 0, 0)
            m = V(-c * 1.15, a[1], a[2]) + d * ((-c * 1.15 - a[0]) / d[0] * V(0, 1, 1)) - d * (hi - lo) if kind != "block" else e - d * min(c * 2.2, (e[0] + trail) * .7)
            C.body.append(q.aim(m, m + d))
            for h in (a, e):
                k = h - d * 2
                yb = side(k[0])
                C.body.append(rod(path([(k[0], s * yb, k[2] - 4.5), (k[0], s * (y - .5), k[2] - 3.2), (k[0], s * (y + 2.6), k[2] - 1.5), (k[0], s * (y + 3.0), k[2] + 2.4)], 12), .75, iron, 7) + studs([(k[0], s * yb, k[2] - 4.5)], (0, s, 0), 4, "flat", iron))
    if bucket_:
        q = bucket(27, 24, wood, iron, tar=True) if bucket_ is True else bucket_
        h = q.size()[1][2]
        C.body.append(q.move(axle[0] * .15, track * .285, zw - axle[1] * .5 - 6 - h) + hook((axle[0] * .15 - 3, track * .285, zw - axle[1] * .5 - .5), (.2, 0, -1), (1, 0, 0), 7, 1.8, iron))
    if plates_ and kind != "block":                             # iron where the tyre rubs in a tight turn
        xx = -math.sqrt(max(1, zw ** 2 - (float(C.top(-zw * .8)) - dq(-zw * .8) * .5 - zw) ** 2)) + 3
        zz = float(C.top(xx)) - dq(xx) * .5
        q = rrect(c * 1.5, dq(xx) * .72, 1.0, 3)
        a = math.atan2(float(C.top(xx + 5)) - float(C.top(xx - 5)), 10)
        q = plate(q, .6, iron, bevel=.12) + studs([(i * c * .6, .3, j * dq(xx) * .29) for i in (-1, 1) for j in (-1, 1)], (0, 1, 0), 2.2, "rose", iron)
        C.body.append(q.rot("y", -math.degrees(a)).move(xx, float(gap(xx)) + t + .2, zz).both())
    if chain_:
        xx, s = -trail * .22, 1
        yy = float(gap(xx)) + t + .8
        z = float(C.top(xx)) - dq(xx) * .8 if kind != "block" else float(C.top(-20)) - c * 2.0
        if kind == "block":
            xx = -c * 1.4
        C.body.append(chain(path([(xx + 4, s * yy, z), (xx - 6, s * (yy + 1), z - 15), (xx - 20, s * (yy + 1.2), z - 17), (xx - 32, s * (yy + .6), z - 4)], 40), 5.4, .95, iron) + ringbolt((xx + 4, s * (yy - .8), z + 3), (0, s, 0), 6, 1.2, iron) + ringbolt((xx - 32, s * (float(gap(xx - 32)) + t), z - 1), (0, s, 0), 6, 1.2, iron))
    return C


def limber(kind="chest", wheel_=None, track=150.0, wood="oak", iron=IRON, pole=250.0, axle=(14.0, 15.0), mat=None):
    """two-wheeled front carriage that a gun is hooked on for the march: a Part, axle over x = 0, pole towards +X, hook behind the axle. kind: chest (ammunition box to sit on, 1800-1900), bolster (pivot block only, older),
    steel (box of sheet steel with doors, 1900-1950: wheel_ with rim= for rubber tyres, mat = its paint)"""
    steel = kind == "steel"
    mat = mat or STEELPAINT
    if isinstance(wheel_, Part):
        w = wheel_
    elif isinstance(wheel_, dict) and "rim" in wheel_:
        w = disc_wheel(**{**dict(paint=mat), **wheel_})
    else:
        w = wheel(**{**dict(d=128, spokes=12, wood=wood, iron=iron), **(wheel_ or {})})
    zw = float(w.size()[1][2])
    fr = mat if steel else wood
    out = [w.move(0, track / 2, zw).both()]
    a = wheel_ if isinstance(wheel_, dict) else {}
    out.append(axletree(track, a.get("hub", (40, 29)) if "rim" not in a else (20, 20), a.get("dish", 4), zw, 0 if steel else axle[0], 0 if steel else axle[1], 7.5, wood, iron, pins="rim" not in a))
    zt = zw + (7 if steel else axle[1] * .5 + 5)
    for s in (1, -1):                                           # hounds that run together to the pole
        out.append(beam((-34, s * 30, zt), (40, s * 27, zt), 7.5, 10, fr, .6))
        out.append(beam((38, s * 27, zt), (78, s * 7, zt - 2), 7.0, 9, fr, .6))
        out.append(hoop((36, s * 27, zt), (1, 0, 0), 7.6, 10.2, 5, .6, iron, .8, nails=2, nail=1.8))
    out.append(beam((-30, -36, zt), (-30, 36, zt), 8, 8, fr, .6))
    out.append(body([(60, 4.6, zt - 7, zt + 3, 6), (110, 4.4, zt - 7, zt + 2, 5), (150, 4.0, zt - 6, zt + 2, 3), (60 + pole - 12, 3.0, zt - 4, zt + 2, 2), (60 + pole, 2.8, zt - 3.8, zt + 1.8, 2)], 18, fr))
    out.append(turned([(60 + pole - 9, 3.2), (60 + pole + 1, 3.0), (60 + pole + 2, 0)], 18, iron, "x", .3).move(0, 0, zt - 1) + ringbolt((60 + pole - 6, 0, zt - 4), (0, 0, -1), 7, 1.3, iron))
    out.append(beam((82, -62, zt + 6), (82, 62, zt + 6), 7, 8, fr, .8))       # splinter bar with swingletrees
    for s in (1, -1):
        out.append(rod([(88, s * 58, zt + 4), (89, s * 36, zt + 4), (88, s * 14, zt + 4)], np.array([1.8, 2.6, 1.8]), "ash", 12))
        out += [tube(path([(83, s * k, zt + 6), (87, s * k, zt + 8), (89.5, s * k, zt + 4), (87, s * k, zt + 1), (83, s * k, zt + 4)], 12), .7, 7, iron) for k in (36,)]
        out += [hook((88.5, s * k, zt + 4), (1, 0, 0), (0, 0, 1), 6, 1.1, iron) for k in (57, 15)]
    out.append(tube(path([(-34, 0, zt), (-48, 0, zt + 1), (-55, 0, zt + 5), (-55, 0, zt + 13)], 16), np.linspace(3.2, 1.8, 16), 14, iron) + plate(tidy(rrect(18, 12, 1), .1), 1.2, iron, plane="yz", bevel=.2).move(-34.5, 0, zt) + studs([(-35.2, y, zt + z) for y in (-6.5, 6.5) for z in (-3.5, 3.5)], (-1, 0, 0), 2.2, "square", iron))
    if kind == "chest":
        out.append(chest(104, 50, 40, wood, iron).rot("z", 90).move(4, 0, zt + 5))
        for s in (1, -1):
            out.append(rod(path([(-16, s * 54, zt + 20), (-16, s * 58, zt + 52), (14, s * 58, zt + 56), (26, s * 54, zt + 30)], 18), 1.1, iron, 8))
        out.append(slab([(74, zt + 12), (46, zt + 2)], [(74, zt + 9.4), (46, zt - .6)], 92, wood, .5, 1))
        out.append(join([strap([(76, s * 34, zt + 13), (58, s * 34, zt + 7), (40, s * 34, zt + 1)], (0, 0, 1), 4, .7, iron, nails=9) for s in (1, -1)]))
    elif kind == "bolster":
        out.append(slab([(12, zt + 17), (-12, zt + 17)], [(15, zt + 4), (-15, zt + 4)], 72, wood, 1.2, 2) + turned([(0, 4.5), (1, 4.5), (2, 3.0), (17, 2.4), (18.5, 1.2), (18.5, 0)], 18, iron, "z", .3).move(0, 0, zt + 16.8))
    else:
        l, wd, h = 72, min(track - 46, 118), 56
        o = [(-l / 2, zt + 5), (l / 2, zt + 5), (l / 2, zt + h * .82), (l / 2 - 13, zt + h), (-l / 2 + 13, zt + h), (-l / 2, zt + h * .82)]
        out.append(crisp(plate(o, wd, mat, bevel=.5).move(4, 0, 0)))
        for y in (-1, 1):                                       # doors at the rear with hinges and latches
            out.append(plate(tidy(rrect(wd * .46, h * .62, 1.5, 3), .1), 1.2, mat, plane="yz", bevel=.25).move(4 - l / 2 - .4, y * wd * .24, zt + 6 + h * .36))
            out.append(join([strap([(4 - l / 2 - 1.2, y * wd * .47, zt + z), (4 - l / 2 - 1.2, y * wd * .30, zt + z)], (-1, 0, 0), 3, .5, mat, nails=5, nail=1.5) for z in (14, 38)]))
            out.append(tube(path([(4 - l / 2 - 1, y * 5, zt + 22), (4 - l / 2 - 5, y * 5, zt + 23), (4 - l / 2 - 5, y * 5, zt + 32), (4 - l / 2 - 1, y * 5, zt + 33)], 12), .8, 8, mat))
        for s in (1, -1):
            e = np.array([(x_ + 4, s * wd / 2, z) for x_, z in o])
            out.append(studs(np.concatenate([along(np.array([e[i], e[(i + 1) % 6]]) * (1, 1, 1) + (e.mean(0) - (e[i] + e[(i + 1) % 6]) / 2) * .07, 6.5) for i in range(6)]), (0, s, 0), 1.7, "dome", mat))
    return join(out)


# ---------------------------------------------------------------- beds: bombards, siege and ship guns, mortars
def saddle(R, w, h, zc, t=20.0, mat="oak", bevel=1.0):
    """cross timber cut out for a round barrel: w wide, h high from z = 0, centre of the barrel at height zc, t thick along X"""
    s = min(.98, max(0.0, (zc - h) / R))
    a0 = math.asin(s)
    a = np.linspace(-a0, -np.pi + a0, 17)
    o = [(-w / 2, 0), (w / 2, 0), (w / 2, h)] + [(math.cos(k) * R, zc + math.sin(k) * R) for k in a] + [(-w / 2, h)]
    return plate(o, t, mat, plane="yz", bevel=bevel)


def lashing(x, R, zc, half, z0, turns=3, d=3.4, mat="rope", ring_=True, iron=IRON):
    """rope drawn over a barrel (radius R, axis at height zc) from the point (half, z0) on one side to the other"""
    out = []
    D = math.hypot(half, zc - z0)
    a = math.atan2(z0 - zc, half) + math.acos(min(1, (R + d * .5) / D))
    for i in range(turns):
        X = x + (i - (turns - 1) / 2) * d * 1.02
        t = np.linspace(a, math.pi - a, 26)
        P = [(X * 1.0, half, z0 + d * .3)] + [(X, math.cos(k) * (R + d * .5), zc + math.sin(k) * (R + d * .5)) for k in t] + [(X, -half, z0 + d * .3)]
        out.append(cord(path(P, 80), d / 2, mat))
    if ring_:
        out += [ringbolt((x, s * (half + .3), z0 - 3), (0, s * .25, 1), d * 2.6, d * .5, iron, hang=(0, -s * .3, 1)) for s in (1, -1)]
    return join(out)


def quoin(l=46.0, w=16.0, h=14.0, mat="oak", grip=True):
    """wedge under the breech, thin end at +X, standing on z = 0"""
    p = slab([(l, h * .16), (0, h)], [(l, 0), (0, 0)], w, mat, .5, 2)
    return p + turned([(-13, 0), (-13, 1.4), (-11, 2.1), (-6, 1.6), (0, 2.0), (1, 2)], 14, mat, "x", .4).move(0, 0, h * .5) if grip else p


def bed(b, length=430.0, width=110.0, beam_=(30.0, 34.0), back=70.0, axis=110.0, elev=4.0, wheels="solid", wheel_=None, axles=(.18, .80), saddles=4, lash=2, wood=AGED, iron=IRON, irons=3, floor=True, stop=True, ball_=None, tools=True, ropes=True, sides=None):
    """heavy timber bed for guns without a field carriage. length, width of the timbers; beam_ (thickness, height) of the two long beams; back: how far they reach behind the breech; axis: height of the bore
    over the middle of the bed; elev degrees. wheels: solid, spoked (wheel_ = arguments), truck, rollers (logs), None (lies on the ground); axles: their places along the bed 0 (rear) - 1.
    saddles, lash: number of cross timbers and rope lashings; stop: baulk behind the breech; ball_: a stone ball (diameter) on the tail. sides: height of plank walls (box carriages)"""
    c = b.cal
    C = Carriage((0.0, axis))
    x0 = -b.trun[0] - back                                      # rear end; x = 0 is the reference point of the barrel
    x1 = x0 + length
    tw, th = beam_
    tan = math.tan(math.radians(elev))
    Zc = lambda x: axis - b.trun[1] + (x) * tan                 # bore axis over x
    Rr = lambda x: float(b.r(b.trun[0] + x / math.cos(math.radians(elev))))
    d = {"solid": 95.0, "truck": 45.0, "rollers": 34.0, "spoked": 120.0, None: 0.0}[wheels]
    a = dict(wheel_ or {})
    d = a.pop("d", d)
    ys = width / 2 - tw / 2
    Rm = max(Rr(k) for k in np.linspace(max(x0 + back, -b.trun[0]), min(x1, b.L - b.trun[0]), 30))
    zb = min(axis - Rm * .55, axis - 8)                         # top of the beams
    lo = zb - th
    n = 24
    X = np.linspace(x1, x0, n)
    E = np.stack([X, np.full(n, zb)], 1)
    F = np.stack([X, np.full(n, lo)], 1)
    for s_, e in ((X > x1 - th * 1.1, 1), (X < x0 + th * .8, 0)):
        k = np.abs(X[s_] - (x1 - th * 1.1 if e else x0 + th * .8)) / (th * (1.1 if e else .8))
        F[s_, 1] += th * .55 * k ** 2
    B = slab(E, F, tw, wood, 1.2)
    y0 = ys
    C.body.append(B.move(0, y0, 0).both())
    for i in range(irons):                                      # iron bands with big nails
        x = lerp(x1 - th * .4, x0 + th * .4, i / max(1, irons - 1))
        k = float(np.interp(-x, -X, F[:, 1]))
        C.body.append(hoop((x, y0, (zb + k) / 2), (1, 0, 0), tw, zb - k, 6.5, 1.0, iron, 1.5, nails=3, nail=3.0, kind="rose").both())
    xs = np.linspace(max(x0 + back + 24, -b.trun[0] + 24), min(x1 - 26, b.L - b.trun[0] - 30), saddles)
    for i, x in enumerate(xs):
        h = zb + th * .22 - lo - th * .35
        z = lo + th * .35
        C.body.append(saddle(Rr(x) + .6, width - 2 * tw + 3, h, Zc(x) - z, 22, wood).move(x, 0, z))
        C.body.append(studs([(x + k, s * (ys + tw / 2), (zb + lo) / 2) for k in (-6, 6) for s in (1, -1)], np.array([(0, s, 0) for k in (-6, 6) for s in (1, -1)]), 5.0, "rose", iron))
    if floor:                                                   # planks between the beams
        m = max(3, int((width - 2 * tw) / 22))
        w = (width - 2 * tw) / m
        for i in range(m):
            C.body.append(slab([(x1 - 12, lo + 5), (x0 + 6, lo + 5)], [(x1 - 12, lo), (x0 + 6, lo)], w - .5, wood, .5, 1).move(0, -width / 2 + tw + w * (i + .5), 0))
    if sides:
        for s in (1, -1):
            m = max(2, int(sides / 20))
            for i in range(m):
                h = sides / m
                C.body.append(slab([(x1 - 4, zb + h * (i + 1) - .4), (x0 + 4, zb + h * (i + 1) - .4)], [(x1 - 4, zb + h * i), (x0 + 4, zb + h * i)], 5, wood, .5, 2).move(0, s * (width / 2 - 4), 0))
            for x in np.linspace(x1 - 14, x0 + 14, 5):
                C.body.append(strap([(x, s * (width / 2 - 1.5), zb - 4), (x, s * (width / 2 - 1.5), zb + sides * .5), (x, s * (width / 2 - 1.5), zb + sides - 1)], (0, s, 0), 7, .9, iron, nails=sides / 3, nail=2.6, kind="rose"))
    if stop:                                                    # baulk that takes the recoil
        x = -b.trun[0] + b.x0 - 13
        C.body.append(beam((x, -width / 2 + 4, zb + 13), (x, width / 2 - 4, zb + 13), 24, 30, wood, 1.2))
        for s in (1, -1):
            C.body.append(beam((x - 12, s * ys, zb + 20), (x - 12 - min(46, back * .5), s * ys, zb - 2), 14, 15, wood, .8))
            C.body.append(hoop((x, s * (ys - 2), zb + 8), (0, 1, 0), 24.5, 42, 6, 1.0, iron, 1.2, nails=3, nail=2.6, kind="rose"))
    if ball_:
        x = x0 + ball_ * .5 + 2
        C.body.append(stone_ball(ball_).move(x, 0, lo + 5) + join([quoin(20, 24, 12, wood, False).rot("z", 90 + 90 * k).move(x + (ball_ * .36 + 4) * (1 if k == 1 else 0), (ball_ * .36 + 4) * (0 if k == 1 else (-1 if k == 0 else 1)), lo + 5) for k in (0, 1, 2)]))
    if wheels:
        if wheels == "solid":
            w = solid_wheel(d, **{**dict(width=16, planks=3, wood=wood, iron=iron, hub=(34, 30)), **a})
        elif wheels == "truck":
            w = truck(d, **{**dict(width=14, wood=wood, iron=iron), **a})
        elif wheels == "spoked":
            w = wheel(d, **{**dict(spokes=10, width=11, felloe=13, dish=3, hub=(46, 34), wood=wood, iron=iron, tyre="strakes", spoke=(7, 9)), **a})
        else:
            w = turned([(-width / 2 - 12, 0), (-width / 2 - 12, d * .47), (0, d * .5), (width / 2 + 12, d * .47), (width / 2 + 12, 0)], 30, wood, "y", 1.5)
            w.uv = w.uv[:, ::-1]
            w = w + join([turned([(k - 3, d * .48), (k - 3, d * .53), (k + 3, d * .53), (k + 3, d * .48)], 30, iron, "y", .3) for k in (-width / 2 - 6, width / 2 + 6)])
        lohi = w.size()
        for i, f in enumerate(axles):
            x = lerp(x0, x1, f)
            if wheels == "rollers":
                C.wheels.append((w, (x, 0, d / 2), False, 1 if i == 0 else 0 if i == len(axles) - 1 else 1 + i))
            else:
                y = width / 2 + 4 - lohi[0][1]
                C.wheels.append((w, (x, y, lohi[1][2]), True, 1 if i == 0 else 0 if i == len(axles) - 1 else 1 + i))
                z = lohi[1][2]
                ah = max(16.0, lo - z + 2)                      # axle timber reaches up to the beams
                C.body.append(beam((x, -width / 2 - 2, (lo + z) / 2 - 2), (x, width / 2 + 2, (lo + z) / 2 - 2), 24, min(ah + 14, 46), wood, 1.0))
                for s in (1, -1):
                    yy = y + lohi[1][1]
                    C.body.append(turned([(width / 2 - 4, 6.4), (yy, 5.4), (yy, 9.0), (yy + 1.6, 9.0), (yy + 1.6, 5.2), (yy + 7, 5.0), (yy + 8, 3.6), (yy + 8, 0)], 20, iron, "y", .2).scale((1, s, 1)).move(x, 0, z))
                    C.body.append(rod([(x, s * (yy + 4), z - 9), (x, s * (yy + 4), z), (x, s * (yy + 4), z + 9)], 1.2, iron, 8))
                    C.body.append(hoop((x, s * (width / 2 - 10), (lo + z) / 2 - 2), (0, 1, 0), 24, min(ah + 14, 46), 6, .9, iron, 1.4, nails=2, nail=2.6, kind="rose"))
    for i in range(lash):
        f = (i + .5) / lash
        x = lerp(xs[0], xs[-1], f) if saddles > 1 else 0
        C.body.append(lashing(x + 16, Rr(x + 16), Zc(x + 16), width / 2 - 5, zb, 3, max(2.2, min(4.6, Rm * .10))))
    if ropes:                                                   # draught ropes at the front, ring bolts along the sides
        for s in (1, -1):
            C.body.append(ringbolt((x1 - .5, s * ys, zb - th * .45), (1, 0, 0), 17, 3.2, iron, plate_d=11))
            for f in (.36, .60):
                C.body.append(ringbolt((lerp(x0, x1, f), s * (ys + tw / 2), zb - th * .3), (0, s, 0), 14, 2.6, iron, plate_d=9))
            C.body.append(rope_coil(16, 4, 3.2).rot("x", 90 * s).move(lerp(x0, x1, .60), s * (ys + tw / 2 + 4), zb - th * .3 - 18))
    if tools:
        T = tools if isinstance(tools, (list, tuple)) else [sponge(min(b.L * .9, length * .92), min(c, 26), d=5), rod([(0, 0, 0), (120, 0, 0), (250, 0, 0)], 3.2, "ash", 12)]
        for i, p in enumerate(T):
            s = -1 if i % 2 == 0 else 1
            q = p.move(-(p.size()[0][0] + p.size()[1][0]) / 2, 0, -p.size()[0][2])
            C.body.append(q.move((x0 + x1) / 2, s * (ys - (0 if i < 2 else 9)), zb + .2))
    C.elev, C.top, C.zb, C.lo = elev, (lambda x: zb), zb, lo
    return C


def rope_coil(r=18.0, turns=5, d=3.0, mat="rope"):
    """coil of rope lying on z = 0"""
    t = np.linspace(0, 1, 40 * turns)
    a = t * turns * 2 * np.pi
    R = r + np.sin(a * .37) * d * .3
    return cord(np.stack([np.cos(a) * R, np.sin(a) * R, d * .5 + (t * turns) * d * .8 + np.sin(a * 1.7) * d * .12], 1), d / 2, mat)


def notched(E, x, tr):
    """cuts a trunnion hole (radius tr) into an upper edge E [(x, z)] that runs from the front to the rear"""
    E = np.asarray(E, float)
    f = lambda q: float(np.interp(-q, -E[:, 0], E[:, 1]))
    a = np.radians(np.linspace(0, -180, 13))
    c = np.stack([x + tr * np.cos(a), f(x) + tr * np.sin(a) * .96], 1)
    return np.concatenate([E[E[:, 0] > x + tr + .3], [(x + tr + .05, f(x + tr))], c, [(x - tr - .05, f(x - tr))], E[E[:, 0] < x - tr - .3]])


def truck_carriage(b, axis=None, steps=4, wood=AGED, iron=IRON, trucks=None, t=None, elev=2.0, metal=False, rear=True, breeching=True, quoin_=True, tools=False, length=None, slide=False):
    """carriage of ship, fort and garrison guns: stepped cheeks on four small wheels. axis: height of the trunnions; trucks: diameters (front, rear); metal: cast-iron carriage;
    rear=False: chock instead of the rear trucks; breeching: heavy rope round the breech; slide=True: no wheels at all (upper part of a slide_carriage)"""
    c = b.cal
    tr = b.tr or c * .5
    d = trucks or (c * 2.7, c * 2.4)
    axis = axis or c * 5.6
    C = Carriage((0.0, axis))
    C.elev = elev
    t = t or (4.5 if metal else c * .85)
    g0 = b.tl[0] + .4
    back = b.trun[0] * .97
    x1, x0 = c * 1.9, -(length or back)
    lo = (0 if slide else max(d) * .5 + c * .55)
    h = axis - lo
    gb = float(b.r(c)) + 2
    k = (gb - g0) / max(20, b.trun[0])
    gap = lambda q: g0 + max(0, k) * (0 - np.asarray(q, float))
    E = [(x1, axis + .2), (-c * 1.6, axis)]
    for i in range(steps):                                      # steps for the handspikes
        x = lerp(-c * 1.6, x0, i / steps)
        z = axis - h * .62 * (i + 1) / steps
        E += [(x - .01, z), (lerp(-c * 1.6, x0, (i + 1) / steps), z)]
    E = notched(ease(E, c * .09), 0, tr + .5)
    f = np.clip((E[:, 0] - x0) / (x1 - x0), 0, 1)
    F = np.stack([E[:, 0], lo + (0 if slide else c * .75) * np.clip(np.sin(np.clip((f - .24) / .44, 0, 1) * np.pi), 0, 1) ** .55], 1)
    p = slab(E, F, t, iron if metal else wood, .8 if not metal else .4)
    if metal:
        p = p + strap(xz(E), xz(-normals2(E) * np.sign(-normals2(E)[:, 1:] + 1e-9)), t * 1.9, 1.6, iron) + strap(xz(F), (0, 0, -1), t * 1.9, 1.6, iron)
    p = p + cap_square((0, axis), tr, t if not metal else 9, iron)
    for q in (.16, .5, .84):                                    # cross bolts, ring bolts
        x = lerp(x1, x0, q)
        z = lo + (float(np.interp(-x, -E[:, 0], E[:, 1])) - lo) * .62
        p = p + studs([(x, t / 2, z)], (0, 1, 0), c * .42, "rose" if not metal else "hex", iron) + studs([(x, -t / 2, z)], (0, -1, 0), c * .36, "hex", iron)
    p = p + ringbolt((lerp(x1, x0, .30), t / 2, lo + h * .36), (0, 1, 0), c * .75, c * .13, iron, plate_d=c * .45) + ringbolt((lerp(x1, x0, .70), t / 2, lo + h * .26), (0, 1, 0), c * .6, c * .11, iron, plate_d=c * .4)
    p.v[:, 1] += t / 2 + gap(p.v[:, 0])
    C.body.append(p.both())
    m = iron if metal else wood
    C.body.append(transom(x1 - c * .7, lo + h * .42, c * .75, h * .55, gap, m, 0))
    w = c * 1.05
    xs = (x1 - c * .9, x0 + c * 1.1)
    if not slide:
        for i, x in enumerate(xs):
            if i and not rear:
                C.body.append(beam((x, -gap(x) - t, (lo + c * .3) / 2), (x, gap(x) + t, (lo + c * .3) / 2), c * 1.6, lo + c * .3 - 1, m, .8))
                continue
            y = float(gap(x)) + t
            tw = c * .8
            C.body.append(beam((x, -y, d[i] / 2 + c * .16), (x, y, d[i] / 2 + c * .16), w, c * 1.05, m, .7))
            C.body.append(turned([(y - 2, c * .36), (y + tw + 3.5, c * .34), (y + tw + 4, c * .26), (y + tw + 4, 0)], 20, m, "y", .2).move(x, 0, d[i] / 2).both())
            C.body.append(rod([(x, y + tw + 2.4, d[i] / 2 - c * .5), (x, y + tw + 2.4, d[i] / 2), (x, y + tw + 2.4, d[i] / 2 + c * .55)], .9, iron, 7).both())
            q = truck(d[i], tw, wood, iron, metal)
            C.wheels.append((q, (x, y + tw / 2 + .8, d[i] / 2), True, i))
            C.body.append(join([hoop((x, s * (y - t / 2), (lo + d[i] / 2) / 2 + c * .3), (0, 1, 0), w + .3, c * 1.3, c * .3, .7, iron, .8) for s in (1, -1)]))
    if quoin_:                                                  # stool bed and quoin
        xq = -b.trun[0] + c * 1.2
        rb = float(b.r(b.trun[0] + xq))
        zb = axis - b.trun[1] - rb + (xq) * math.tan(math.radians(elev))
        hq = c * 1.0
        W = 2 * float(gap(xq)) - 3
        C.body.append(slab([(-c * 1.4, zb - hq), (x0 - c * .5, zb - hq)], [(-c * 1.4, zb - hq - c * .4), (x0 - c * .5, zb - hq - c * .4)], W, m if not metal else wood, .5, 2))
        C.body.append(quoin(c * 3.0, W * .62, hq + c * .30, wood).move(xq - c * 1.5, 0, zb - hq))
        C.body.append(beam((x0 + c * 1.0, 0, zb - hq - c * .3), (x0 + c * 1.0, 0, lo - c * .2 if not slide else 2), c * 1.0, c * 1.4, wood, .5, up=(1, 0, 0)))
    if breeching:
        x = -b.trun[0] - c * .72
        z = axis + (x * math.tan(math.radians(elev)))
        r = c * .16
        xr, zr = lerp(x1, x0, .30), lo + h * .36
        s_ = lambda s: [(xr, s * (float(gap(xr)) + t + c * .5), zr - c * .5), (lerp(xr, x0, .5), s * (float(gap(x0)) + t + c * .55), lerp(zr, z, .30)), (x0 - c * .1, s * (float(gap(x0)) + t + c * .3), lerp(zr, z, .75)), (x + c * .1, s * c * .75, z + c * .25)]
        C.body.append(cord(path(s_(1) + [(x, 0, z + c * .52)] + s_(-1)[::-1], 90), r, "rope #7d6b4c"))
    if tools:
        C.body.append(handspike(min(170, b.L * .8)).rot("y", -8).move(x0 - 10, float(gap(x0)) * .4, axis - h * .55))
    C.gap, C.lo, C.ends = gap, lo, (x0, x1)
    return C


def slide_carriage(b, length=230.0, z=34.0, slope=5.0, wood=AGED, iron=IRON, kind="carronade", elev=2.0, rollers=True, base=True, breeching=True, d=26.0):
    """gun on a slide that turns round a pivot at the front: carronades (block bed, lug bolt) or fort guns (kind="cheeks"). z: height of the slide in front, d: rollers under its rear end"""
    c = b.cal
    tan = math.tan(math.radians(slope))
    up_ = c * 1.15 if kind == "carronade" else 0
    x1, x0 = c * 4.2, c * 4.2 - length
    Z = lambda x: z + (x1 - x) * tan
    W = c * 1.55
    top = Z(0) + c * .7
    if kind == "carronade":
        axis = top + up_ + float(b.r(b.trun[0])) + c * .1 + b.trun[1]
        C = Carriage((0.0, axis))
        C.elev = elev
        q = slab([(c * 2.5, up_), (-c * 4.4, up_)], [(c * 2.5, 0), (-c * 4.4, 0)], W * 1.25, wood, .9, 2)
        q = q + hoop((c * 1.7, 0, up_ / 2), (1, 0, 0), W * 1.25, up_, c * .3, .8, iron, 1.0, 2, 2.4, "rose") + hoop((-c * 3.6, 0, up_ / 2), (1, 0, 0), W * 1.25, up_, c * .3, .8, iron, 1.0, 2, 2.4, "rose")
        C.body.append(q.move(0, 0, top))
        for s in (1, -1):                                       # lug under the gun and its bolt
            C.body.append(plate([(-c * .5, top + up_ - 1), (c * .5, top + up_ - 1), (c * .34, axis - b.trun[1] - float(b.r(b.trun[0])) * .8), (-c * .34, axis - b.trun[1] - float(b.r(b.trun[0])) * .8)], c * .22, iron, bevel=.4).move(0, s * c * .42, 0))
        C.body.append(turned([(-c * .85, 0), (-c * .85, c * .22), (-c * .7, c * .22), (-c * .7, c * .15), (c * .7, c * .15), (c * .7, c * .22), (c * .85, c * .22), (c * .85, 0)], 18, iron, "y", .2).move(0, 0, top + up_ + c * .16))
        xs = -b.trun[0] - c * .5
        zs = axis - b.trun[1] + xs * math.tan(math.radians(elev))
        sc, nut = elevating_screw((xs, 0, zs + c * .35), zs + c * .35 - top - up_ + 8, c * .28, "cross", arm=c * .7)
        C.body += [sc, nut.move(0, 0, 0)]
        ends = (-c * 4.4, c * 2.5)
    else:
        q = truck_carriage(b, top + c * 3.4, wood=wood, iron=iron, elev=elev, slide=True, breeching=False)
        k = top                                                 # the cheeks stand on the slide
        C = truck_carriage(b, c * 3.4, wood=wood, iron=iron, elev=elev, slide=True, breeching=False)
        C.body = [p.move(0, 0, k) for p in C.body]
        C.trun = (0.0, c * 3.4 + k)
        ends = C.ends
    for s in (1, -1):
        C.body.append(slab([(x1, Z(x1) + c * .7), (x0, Z(x0) + c * .7)], [(x1, Z(x1)), (x0, Z(x0))], c * .62, wood, .7, 2).move(0, s * W * .5, 0))
        C.body.append(strap([(x1 - 4, s * W * .5, Z(x1 - 4) + c * .7), (0, s * W * .5, Z(0) + c * .7), (x0 + 4, s * W * .5, Z(x0 + 4) + c * .7)], (0, 0, 1), c * .3, .5, iron, nails=16, nail=1.8))
    for x in (x1 - c * .5, lerp(x1, x0, .5), x0 + c * .5):
        C.body.append(beam((x, -W * .5 - c * .5, Z(x) + c * .1), (x, W * .5 + c * .5, Z(x) + c * .1), c * .9, c * .55, wood, .6))
        C.body.append(join([studs([(x, s * W * .5, Z(x) + c * .7 + .4)], (0, 0, 1), c * .3, "rose", iron) for s in (1, -1)]))
    if rollers:
        x = x0 + c * .5
        for s in (1, -1):
            y = s * W * .62
            C.body.append(turned([(-3.5, 0), (-3.5, d * .5), (3.5, d * .5), (3.5, 0)], 28, iron, "x", .6).move(x, y, d / 2) + turned([(-7, d * .14), (7, d * .14)], 12, iron, "x", caps=True).move(x, y, d / 2))
            C.body.append(join([slab([(3.4, Z(x) - d / 2), (-3.4, Z(x) - d / 2)], [(2.6, -4), (-2.6, -4)], 1.6, iron, .2, 1).rot("z", 90).move(x + k, y, d / 2) for k in (-6, 6)]))
    if base:                                                    # sill with the pivot bolt
        C.body.append(beam((x1 - c * .5, -W * 1.05, (z - 2) / 2), (x1 - c * .5, W * 1.05, (z - 2) / 2), c * 2.0, z - 3, wood, 1.0))
        C.body.append(turned([(z - 6, c * .2), (z + c * .8, c * .2), (z + c * .8, c * .42), (z + c * 1.0, c * .42), (z + c * 1.0, 0)], 20, iron, "z", .2).move(x1 - c * .5, 0, 0))
    if breeching:
        x = -b.trun[0] - c * .8
        zz = C.trun[1] - b.trun[1] + x * math.tan(math.radians(elev))
        g = lambda s: [(x1 - c * 1.2, s * (W * .5 + c * .5), Z(x1) + c * .2), (0, s * (W * .5 + c * .8), Z(0) + c * .3), (x + c * 1.4, s * (W * .5 + c * .5), lerp(Z(x), zz, .6)), (x + c * .1, s * c * .6, zz + c * .2)]
        C.body.append(cord(path(g(1) + [(x, 0, zz + c * .4)] + g(-1)[::-1], 90), c * .15, "rope #7d6b4c"))
        C.body.append(join([ringbolt((x1 - c * 1.2, s * (W * .5 + c * .32), Z(x1) + c * .35), (0, s, 0), c * .6, c * .12, iron, plate_d=c * .4) for s in (1, -1)]))
    return C


def mortar_bed(b, angle=45.0, length=None, h=None, t=None, wood=AGED, iron=IRON, metal=False, wheels=None, base=0.0, tools=True, handles_=True):
    """bed of a mortar with trunnions at its rear end (barrel("mortar")): two low cheeks bolted together, wedge under the chase. angle: elevation; base: height of a plank platform below it;
    wheels: None or "truck" (four small wheels, so that it can roll in the run animation)"""
    c = b.cal
    tr, R = b.tr or c * .3, float(b.r(b.L * .3))
    L = length or b.L * 1.05 + c * 1.2
    dw = max(24.0, c * .8) if wheels else 0
    lo = base + (dw * .62 if wheels else 0)
    h = h or max(c * 1.25, R + 6)
    t = t or (5 if metal else c * .62)
    axis = lo + h
    C = Carriage((0.0, axis))
    C.elev = angle
    g0 = b.tl[0] + .5
    x1, x0 = L * .62, -L * .38
    E = ease([(x1, lo + h * .52), (x1 - L * .10, lo + h * .60), (tr * 2.6, axis), (-tr * 2.4, axis), (x0 + L * .09, lo + h * .56), (x0, lo + h * .50)], c * .10)
    E = notched(E, 0, tr + .4)
    F = np.stack([E[:, 0], np.full(len(E), lo)], 1)
    m = iron if metal else wood
    p = slab(E, F, t, m, 1.0 if not metal else .5)
    U = -normals2(E)
    U *= np.sign(U[:, 1:] + 1e-9)
    p = p + strap(xz(E), xz(U), t * (.8 if not metal else 1.8), 1.0, iron)
    p = p + cap_square((0, axis), tr, t if not metal else 9, iron, chain_=False)
    for x in (x1 - L * .16, 0, x0 + L * .14):
        zt = float(np.interp(-x, -E[:, 0], E[:, 1]))
        p = p + studs([(x, t / 2, lerp(lo, zt, .5))], (0, 1, 0), c * .26, "rose", iron)
        p = p + strap([(x, t / 2, lo + 2), (x, t / 2, zt - (tr + 2 if abs(x) < 1 else 2))], (0, 1, 0), c * .20, .8, iron, nails=c * .28, nail=2.4)
    if handles_:                                                # bolts for the handspikes
        for x in (x1 - L * .07, x0 + L * .06):
            p = p + turned([(t / 2, c * .09), (t / 2 + c * .34, c * .09), (t / 2 + c * .34, c * .14), (t / 2 + c * .40, c * .14), (t / 2 + c * .40, 0)], 16, iron, "y", .2).move(x, 0, lo + h * .30)
    C.body.append(p.move(0, g0 + t / 2, 0).both())
    gap = lambda q: g0
    C.body += [transom(x1 - L * .09, lo + h * .26, c * .5, h * .5, gap, m), transom(x0 + L * .09, lo + h * .24, c * .5, h * .46, gap, m)]
    a = math.radians(angle)                                     # wedge under the belly
    s_ = b.L * .52 - b.trun[0]
    q = V(math.cos(a), math.sin(a)) * s_ + V(math.sin(a), -math.cos(a)) * (float(b.r(b.L * .52)) + b.trun[1])
    q = V(q[0], axis + q[1])
    C.body.append(plate([(q[0] + c * .12, q[1] + c * .12), (q[0] - c * .28, q[1] - c * .28 * math.tan(a) - c * .04), (q[0] - c * .28, lo + 2), (q[0] + c * .75, lo + 2), (q[0] + c * .75, lo + h * .3)], 2 * g0 - 1, wood, bevel=.8))
    if wheels:
        q = truck(dw, max(8, c * .28), wood, iron, metal)
        for i, x in enumerate((x1 - L * .2, x0 + L * .2)):
            y = g0 + t + max(8, c * .28) / 2 + 1
            C.wheels.append((q, (x, y, dw / 2 + base), True, i))
            C.body.append(turned([(-y - 8, dw * .13), (y + 8, dw * .13)], 18, iron, "y", caps=True).move(x, 0, dw / 2 + base))
            C.body.append(beam((x, -g0 - t, dw / 2 + base), (x, g0 + t, dw / 2 + base), dw * .5, dw * .42, m, .6))
    if base:
        n = max(4, int((L + 60) / 26))
        for i in range(n):
            x = lerp(x1 + 30, x0 - 30, (i + .5) / n)
            C.ground.append(beam((x, -g0 - t - 34, base / 2), (x, g0 + t + 34, base / 2), (L + 60) / n - .8, base - .3, wood, .5))
    if tools:
        C.body.append(handspike(150).rot("y", -4).move(x0 - 18, g0 + t + c * .16, lo + h * .30 + 8))
    return C


def swivel(b, h=20.0, base="socket", tiller=0.0, iron="iron dirt=.5", w=3.4, t=1.5):
    """iron fork for a swivel gun, in the space of Barrel.part(): the trunnions at the origin, its foot at z = -h. base: socket (plate, collar and pin, to be nailed on wood), spike (pin only, for a wall or rail),
    None. tiller: length of a steering bar behind the breech"""
    y0 = b.tl[0] + t * .5 + .3
    tr = b.tr
    arm = path([(0, y0, tr * .4), (0, y0, -tr * 1.6), (0, y0 * .92, -h * .42), (0, y0 * .5, -h * .60), (0, 0, -h * .66)], 18)
    k = np.linspace(0, 1, 18)
    N = np.gradient(arm, axis=0)
    U = np.stack([0 * k, N[:, 2], -N[:, 1]], 1) * -1
    out = []
    for s in (1, -1):
        q = sweep(arm, rrect(w, t, t * .3, 3), iron, up=U, scale=np.stack([lerp(.95, 1.25, k), lerp(1, 1.5, k)], 1))
        q = q + turned([(y0 - t * .55, tr + .15), (y0 - t * .55, tr + 1.3), (y0 + t * .55, tr + 1.3), (y0 + t * .55, tr + .15)], 24, iron, "y", .12)
        out.append(q if s > 0 else q.mirror("y"))
    out.append(turned([(-h * .56, 0), (-h * .56, w * .55), (-h * .70, w * .72), (-h * .78, w * .72), (-h * .80, w * .42), (-h - 6, w * .36), (-h - 9, w * .2), (-h - 9, 0)][::-1], 22, iron, "z", .2))
    if base == "socket":
        out.append(turned([(-h - .1, 0), (-h - .1, w * 1.5), (-h + .5, w * 1.5), (-h + .7, w * .95), (-h * .83, w * .8), (-h * .81, w * .8), (-h * .81, w * .4)], 24, iron, "z", .15))
        out.append(studs([(math.cos(a) * w * 1.22, math.sin(a) * w * 1.22, -h + .45) for a in np.arange(6) * np.pi / 3], (0, 0, 1), 1.3, "rose", iron))
    if tiller:
        x = -b.trun[0] + b.x0
        z = -b.trun[1]
        q = rod(path([(x + b.cal * .8, 0, z), (x - tiller * .3, 0, z - tiller * .02), (x - tiller, 0, z - tiller * .16)], 14), np.linspace(1.5, .9, 14), iron, 10)
        out += [q, ball(1.7, iron, 12).move(x - tiller, 0, z - tiller * .16)]
    return join(out)


def camel_saddle(l=74.0, r=30.0, hang=52.0, wood="walnut", leather="leather #5a3621 wear=.5", pad="felt #7d2f24", trim="wool #c9a24a", iron="iron dirt=.5", horn=True):
    """pack saddle for a camel gun; the animal's back is a half pipe of radius r along X, its top at z = 0. Front arch with an iron plate for swivel() at (l/2 - 6, 0, 13.4); horn: tall board at the rear"""
    out = []

    def skin(R, a, x0, x1, low, mat, t, nx=16, na=30, wave=0.0):
        """sheet over the back, hanging straight down below the widest point"""
        s = np.linspace(-1, 1, na)
        S = s * (np.pi / 2 * R + low)
        y = np.where(np.abs(S) < np.pi / 2 * R, R * np.sin(S / R), np.sign(S) * (R + (np.abs(S) - np.pi / 2 * R) * .10))
        z = np.where(np.abs(S) < np.pi / 2 * R, R * np.cos(S / R) - r, -r - (np.abs(S) - np.pi / 2 * R) * .995)
        X = np.linspace(x0, x1, nx)
        P = np.stack([np.repeat(X[:, None], na, 1), np.repeat(y[None], nx, 0), np.repeat(z[None], nx, 0)], -1)
        P[..., 1] += np.sign(S) * wave * np.sin(X[:, None] * .5 + 1) * np.clip(np.abs(s) - .5, 0, 1) * 2
        return grid(P, mat=mat, flip=True).solid(t, 1), P
    q, P = skin(r + .3, 1, -l / 2 - 9, l / 2 + 9, hang * .72, pad, 2.6, wave=1.0)
    out.append(q)
    for e in (P[:, 0], P[:, -1]):                               # fringe
        for i, k in enumerate(along(e, 2.4, 1)):
            out.append(tube([k + (0, np.sign(k[1]) * 1.2, .5), k + (.3 * (-1) ** i, np.sign(k[1]) * 1.8, -4), k + (0, np.sign(k[1]) * 1.4, -8)], [.8, 1.0, .5], 5, trim))
    for e in (P[0], P[-1], P[:, 0], P[:, -1]):
        out.append(tube(e + (np.sign(e[:, :1] + 1e-9) * (0, 1, 0)) * 0 + (0, 0, .2), 1.3, 7, trim))
    q, P = skin(r + 3.6, 1, -l / 2 + 7, l / 2 - 14, hang * .52, leather, .9)
    out.append(q)
    for e in (P[0], P[-1], P[:, 0], P[:, -1]):
        out.append(tube(e, .75, 7, leather))
    for x, w, hh, u in ((l / 2 - 6, 11, 8.0, 0), (-l / 2 + 2, 8, 6.4, 0)):          # arches of bent wood
        a = np.linspace(-1.62, 1.62, 31)
        R = r + 3.4 + hh / 2
        Q = np.stack([0 * a + x, np.sin(a) * R, np.cos(a) * R - r], 1)
        q = sweep(Q, rrect(w, hh, 1.6, 4), wood, up=np.stack([0 * a, np.sin(a), np.cos(a)], 1), scale=np.stack([lerp(1, .8, np.abs(a) / 1.62), 1 - .35 * (np.abs(a) / 1.62) ** 2], 1))
        q.uv = q.uv[:, ::-1]
        out.append(q)
        for s in (-1, 1):
            m = along(Q, 5.2, 4)
            n = m - (x, 0, -r)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            out.append(studs(m + n * (hh / 2 - 1.0 - np.abs(m[:, 1:2]) * .02) + (s * w * .36, 0, 0), n, 1.5, "dome", "brass"))
    x = l / 2 - 6
    out.append(plate(rrect(15, 19, 2, 4), .9, iron, plane="xy", bevel=.15).move(x, 0, 12.4) + box(14, 11, 3.5, wood, .6).move(x, 0, 11))
    if horn:
        o = tidy([(-13, 0), (13, 0), (11, 12), (7, 26), (6, 33), (0, 37), (-6, 33), (-7, 26), (-11, 12)], 3)
        out.append(plate(o, 5, wood, plane="yz", bevel=.8).rot("y", -14).move(-l / 2 + 2, 0, 8))
        out.append(studs([(-l / 2 + 2 + 2.6 - k * .24, 0, 8 + k) for k in (10, 17, 24, 31)], (1, 0, .24), 2.0, "dome", "brass"))
    for x in (l / 2 - 22, -l / 2 + 18):                         # girths
        s = np.linspace(-1, 1, 31)
        S = s * (np.pi / 2 * (r + 4.9) + hang * .95)
        R = r + 4.9
        y = np.where(np.abs(S) < np.pi / 2 * R, R * np.sin(S / R), np.sign(S) * (R - (np.abs(S) - np.pi / 2 * R) * .06))
        z = np.where(np.abs(S) < np.pi / 2 * R, R * np.cos(S / R) - r, -r - (np.abs(S) - np.pi / 2 * R))
        Q = np.stack([0 * s + x, y, z], 1)
        T = np.gradient(Q, axis=0)
        out.append(strap(Q, np.stack([0 * s, -T[:, 2], T[:, 1]], 1), 5, .7, leather))
        for k in (1, -1):
            i = 4 if k < 0 else 26
            t = np.linspace(0, 2 * np.pi, 13)[:-1]
            out.append(tube(Q[i] + np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .5 * 3.6, 0 * t + k * 1.2, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .5 * 2.6], 1), .45, 6, "brass", closed=True))
    return join(out)


# ================================================================ guns after 1880, barrel side. All in barrel space: x = 0 breech face, bore axis y = z = 0
STEELPAINT = "paint #5b6348 wear=.35 dirt=.4"


def tidy(P, r=.6):
    """closed outline (n, 2) with rounded corners"""
    P = np.asarray(P, float)
    m = (P[0] + P[-1]) / 2
    return ease(np.concatenate([[m], P, [m]]), r, False)[:-1]


def rifle(length=230.0, cal=8.0, steps=None, mat=STEELPAINT, trun=None, seg=48, depth=.9, grooves=28, face="steel dirt=.4 rough=.4"):
    """rifled steel barrel. steps: [(x, radius)] in cm from the breech face to the muzzle, the same x twice = shoulder (None: a common field gun). trun (x, z) of the trunnions"""
    c = cal
    S = list(steps or [(0, c * 1.35), (length * .28, c * 1.35), (length * .28, c * 1.1), (length * .52, c), (length * .52, c * .9), (length - c * .6, c * .72), (length - c * .6, c * .82), (length, c * .82)])
    b = Barrel([(0, 0)] + S, cal, mat, trun or (length * .27, 0.0), seg, depth, face=.05, soft=.18)
    b.style = "rifle"
    if grooves:
        a = np.arange(grooves * 4) * 2 * np.pi / grooves / 4
        r = c / 2 * np.where(np.arange(grooves * 4) % 4 < 2, .995, .955)
        x = np.linspace(length - c * .06, length - c * 2.2, 7)
        t = a[None] - (length - x[:, None]) * 2 * np.pi / (25 * c)
        q = grid(np.stack([np.repeat(x[:, None], len(a), 1), np.sin(-t) * r, np.cos(t) * r], -1), wrap=True, mat=face, flip=True)
        q.at["soot"] = np.repeat(np.linspace(.35, 1, 7), len(a))
        b.add(q)
    return b


def breech(b, kind="wedge", l=26.0, w=24.0, h=26.0, mat=None, metal="steel dirt=.5 rough=.4", side=-1, back=6.0, open_=False):
    """breech ring behind the barrel face. kind: wedge (block slides sideways), vwedge (slides down), screw (round block on a hinge: bone Hatch), nordenfelt (French 75),
    krupp (1864-1880, square block, wedge with a round back), armstrong (1859, vent piece and hollow screw), recoilless (wide chamber with nozzles). l, w, h: size of the ring,
    back: how far it reaches behind the barrel face; side: +1 handle and hinge on the left, -1 on the right"""
    c, mat = b.cal, mat or b.mat
    x = l / 2 - back
    if kind in ("wedge", "vwedge"):
        turn = 0 if kind == "wedge" else 90 * side
        W, H = (w, h) if kind == "wedge" else (h, w)
        r = plate(tidy(rrect(W, H, min(W, H) * .16, 5), .1), l, mat, plane="yz", bevel=.5).move(x, 0, 0)
        sx, st = -back + l * .36, l * .30
        r = r.cut(box(st + .5, W + 4, c * 1.75, metal).move(sx, 0, 0))
        way = turned([(-back - 1, c * .78), (sx, c * .60), (sx, 0)], 28, metal, "x") + cyl(c * .78, .01, 28, metal, "x").move(-back - 1, 0, 0)
        r = r.cut(lathe([(0, -back - 1), (c * .80, -back - 1), (c * .62, sx), (0, sx)], 28, metal, "x"))
        r = crisp(r.cut(box(sx + back + 1, W * .5 + 3, c * 1.2, metal).move((sx - back - 1) / 2, side * (W * .25 + 1.5), 0)))
        out = [r]
        off = side * (c * 1.5 if open_ else 0)
        out.append(box(st, W * .96, c * 1.70, metal, .5).move(sx, off, 0))
        out.append(turned([(0, 0), (0, c * .16), (-.3, c * .16), (-.3, c * .1), (-.6, c * .08), (-.6, 0)], 16, "steel dirt=.6 rough=.5", "x", .05).flip().move(sx - st / 2 - .2, off, 0))
        out.append(studs([(x + k * l * .32, s * W / 2, j * H * .36) for k in (-1, 1) for s in (1, -1) for j in (-1, 1)], np.array([(0, s, 0) for k in (-1, 1) for s in (1, -1) for j in (-1, 1)]), 2.2, "hex", mat))
        a = V(sx, side * (W / 2 + 1.5), H * .30)                # crank with its spring box
        out.append(turned([(-1.6, 0), (-1.6, 2.6), (1.2, 2.6), (1.6, 2.0), (1.6, 0)], 20, mat, "y", .2).move(a))
        out.append(body([(-1, 1.0, -1.5, 1.5, 4), (6, .9, -1.2, 1.2, 4), (15, .8, -.9, .9, 4)], 14, mat).rot("y", -160).move(a + V(0, side * 1.6, 0)))
        out.append(turned([(0, 0), (0, 1.0), (1, 1.4), (7, 1.7), (10, 1.2), (10.5, 0)], 14, "steel dirt=.4", "y", .2).scale((1, side, 1)).move(a + V(-15 * math.cos(math.radians(20)), side * 1.8, 15 * math.sin(math.radians(20)))))
        q = join(out)
        b.add(q.rot("x", turn))
    elif kind == "screw":
        R = h / 2
        b.add(turned([(-back + c * .2, 0), (-back + c * .2, c * .98), (-back, c * 1.05), (-back, R * .94), (-back + .8, R), (l - back - 2, R), (l - back, R * .9), (l - back, 0)], 48, mat, "x", .35))
        hy = side * R * .92
        H = [turned([(-back - 2.6, 0), (-back - 2.6, c * .55), (-back - 1.8, c * .62), (-back - 1.8, c * .90), (-back + .3, c * .94), (-back + 5, c * .86), (-back + 5, 0)], 40, metal, "x", .25)]
        H.append(body([(0, 2.4, -c * .45, c * .45, 4), (abs(hy) * .55, 2.0, -c * .60, c * .60, 3), (abs(hy) * 1.0, 2.2, -c * .34, c * .34, 4)], 20, mat).rot("z", 90 * side).move(-back - 2.4, 0, 0))
        H.append(turned([(-c * .55, 0), (-c * .55, 2.2), (c * .55, 2.2), (c * .55, 0)], 18, mat, "z", .3).move(-back - 1.6, hy, 0))
        for z in (-c * .62, c * .62):
            b.add(turned([(z - 1.6, 0), (z - 1.6, 2.8), (z + 1.6, 2.8), (z + 1.6, 0)], 18, mat, "z", .3).move(-back - 1.2, hy, 0) + box(4, 3, 3.2, mat, .3).move(-back + 1, hy * .96, z))
        H.append(rod(path([(-back - 4.6, side * c * .1, -c * .1), (-back - 6, -side * c * .5, c * .35), (-back - 6.4, -side * c * 1.05, c * .6), (-back - 8, -side * c * 1.25, c * .66)], 16), np.linspace(1.6, 1.1, 16), metal, 10))
        H.append(turned([(0, 0), (0, 1.3), (2, 1.8), (8, 1.9), (10, 1.2), (10, 0)], 14, metal, "x", .3).rot("z", 180).move(-back - 7, -side * c * 1.25, c * .66))
        H.append(studs([(-back - 2.7, c * .74 * math.cos(k), c * .74 * math.sin(k)) for k in np.arange(6) * np.pi / 3 + .3], (-1, 0, 0), 1.5, "hex", metal))
        b.extra["hatch"] = H
        b.hinge = V(-back - 1.6, hy, 0)
    elif kind == "krupp":                                       # Krupp 1864-1880: square block, wedge with a round back pushed in from the side
        r = plate(tidy(rrect(w, h, min(w, h) * .30, 6), .1), l, mat, plane="yz", bevel=.6).move(x, 0, 0)
        st, zz = c * 1.35, c * 1.66
        sx = -back + l * .50
        D = lambda k: np.array([(sx + st * .5 * k, -zz / 2 * k), (sx + st * .5 * k, zz / 2 * k)] + [(sx + math.cos(a) * zz / 2 * k, math.sin(a) * zz / 2 * k) for a in np.radians(np.linspace(90, 270, 17))])
        r = r.cut(plate(D(1.0), w + 6, metal))
        r = crisp(r.cut(lathe([(0, -back - 1), (c * .72, -back - 1), (c * .60, sx), (0, sx)], 32, metal, "x")))
        q = [r, turned([(-back - .9, c * .70), (-back - .9, c * .92), (-back + .1, c * .98), (-back + .1, c * .70)], 36, mat, "x", .15)]
        q.append(plate(D(.985), w * 1.02, metal, bevel=.25).move(0, side * w * .02, 0))
        ye = side * w * .555
        q.append(plate(D(1.10), 2.4, metal, bevel=.4).move(0, ye, 0))
        q.append(turned([(0, 0), (0, c * .46), (1.2, c * .46), (1.8, c * .34), (5.0, c * .30), (5.6, c * .22), (5.6, 0)], 26, metal, "y", .2).scale((1, side, 1)).move(sx - c * .1, ye + side * 1.1, 0))
        y = ye + side * 5.4
        q.append(rod([(sx - c * .1, y, -c * .95), (sx - c * .1, y, 0), (sx - c * .1, y, c * .95)], np.array([1.0, 1.5, 1.0]), metal, 10) + join([turned([(-1.8, 0), (-1.8, 1.3), (0, 1.9), (1.8, 1.3), (1.8, 0)], 14, metal, "z", .2).move(sx - c * .1, y, k * c * 1.0) for k in (1, -1)]))
        q.append(studs([(sx + i * c * .52, ye + side * 1.2, j * c * .62) for i in (.8, -.9) for j in (1, -1)], (0, side, 0), 1.9, "flat", metal))
        q.append(chain(path([(sx, ye + side * 1.4, -zz * .5), (sx - 2, ye + side * 3, -zz * .5 - 5), (sx - 5, side * w * .5, -h * .5 + 1)], 16), 3.0, .55, metal))
        b.add(join(q))
    elif kind == "armstrong":                                   # 1859: vent piece dropped in from above, hollow screw with tappet lever
        R = max(w, h) / 2
        b.add(turned([(-l * .60, c * .60), (-l * .60, R * .95), (-l * .58, R), (.5, R), (.5, c * .60)], 48, mat, "x", .3))
        b.add(turned([(-l * .98, c * .56), (-l * .98, R * .60), (-l * .60, R * .60), (-l * .60, c * .56)], 40, metal, "x", .25))
        b.add(join([turned([(k - .5, R * .58), (k, R * .67), (k + .5, R * .58)], 36, metal, "x", .1) for k in np.arange(-l * .72, -l * .60, 1.5)]))
        b.add(plate(np.stack([np.cos(np.arange(8) * np.pi / 4 + .39), np.sin(np.arange(8) * np.pi / 4 + .39)], 1) * R * .92, l * .12, metal, plane="yz", holes=[np.stack([np.cos(np.arange(24) * np.pi / 12), np.sin(np.arange(24) * np.pi / 12)], 1) * c * .58], bevel=.3).move(-l * .92, 0, 0))
        b.add(turned([(-l * .84, R * .6), (-l * .84, R * .86), (-l * .77, R * .86), (-l * .77, R * .6)], 40, metal, "x", .25))
        for s_ in (1, -1):
            u = V(0, s_ * math.cos(.5), s_ * math.sin(.5))
            b.add(rod([V(-l * .805, 0, 0) + u * R * .8, V(-l * .805, 0, 0) + u * R * 1.45, V(-l * .82, 0, 0) + u * R * 2.05], np.array([1.5, 1.2, 1.1]), metal, 10) + ball(c * .24, metal, 16).move(V(-l * .82, 0, 0) + u * R * 2.12))
        vx = -l * .26
        b.add(box(c * .55, c * 1.16, c * .9, metal, .35).move(vx, 0, R + c * .02) + plate(tidy(rrect(c * 1.0, c * 1.7, 1.2, 4), .1), 1.0, metal, plane="xy", bevel=.2).move(vx, 0, R - .1))
        for s_ in (1, -1):
            b.add(tube(path([(vx, s_ * c * .16, R + c * .4), (vx, s_ * c * .20, R + c * .85), (vx, s_ * c * .46, R + c * .98), (vx, s_ * c * .58, R + c * .70), (vx, s_ * c * .46, R + c * .4)], 16), .95, 10, metal))
        b.x0 = -l
    elif kind == "recoilless":                                  # chamber wider than the bore, vents and nozzles in the breech ring
        R = max(w, h) / 2
        b.add(turned([(-back, c * .55), (-back, R * .92), (-back + 1.2, R), (-back + l * .16, R), (-back + l * .16, R * .92), (l * .62 - back, R * .92), (l * .62 - back, R), (l * .78 - back, R), (l - back, float(b.r(l - back)) + .3), (l - back, float(b.r(l - back)) - .3)], 48, mat, "x", .3))
        b.add(turned([(-back - 3, 0), (-back - 3, c * .42), (-back - 1.6, c * .56), (-back + 1, c * .56), (-back + 1, 0)], 30, metal, "x", .2))
        for a in np.radians((45, 135, 225, 315)):
            n_ = V(-1, math.cos(a) * .30, math.sin(a) * .30)
            o_ = V(-back - .5, math.cos(a) * R * .70, math.sin(a) * R * .70)
            b.add(turned([(0, R * .20), (0, R * .26), (c * .55, R * .36), (c * .55, R * .31), (.2, R * .17)], 22, metal, "x", .12).aim(o_, o_ + n_))
        b.add(rod(path([(-back - 3, 0, 0), (-back - 4.4, side * R * .5, -c * .1), (-back - 3.6, side * R * 1.15, -c * .25), (-back - 1, side * R * 1.45, -c * .3)], 12), 1.0, metal, 9) + ball(1.7, "rubber", 12).move(-back - 1, side * R * 1.48, -c * .3))
        b.add(turned([(-R * .30, 0), (-R * .30, 1.7), (R * .30, 1.7), (R * .30, 0)], 14, mat, "z", .2).move(-back + .6, -side * R * 1.04, 0))
        b.x0 = -back - 4
    else:                                                       # eccentric screw in a rounded block, loading gutter, crank on the right
        o = tidy([(-w * .5, -h * .30), (-w * .30, -h * .5), (w * .30, -h * .5), (w * .5, -h * .30), (w * .5, h * .26), (w * .28, h * .5), (-w * .28, h * .5), (-w * .5, h * .26)], 2.2)
        r = plate(o, l, mat, plane="yz", bevel=.4).move(x, 0, 0)
        r = crisp(r.cut(cyl(min(w, h) * .43, 6, 40, metal, "x").move(-back - 1.6, 0, -c * .10)))
        k = plate(tidy([(math.cos(a) * min(w, h) * .42, math.sin(a) * min(w, h) * .42) for a in np.radians(np.arange(118, 118 + 304, 8))] + [(c * .50, c * .42), (c * .46, -c * .05), (0, -c * .38), (-c * .46, -c * .05), (-c * .50, c * .42)], .4), 7, metal, plane="yz", bevel=.25).move(-back + 1.4, 0, -c * .10)
        b.add(r).add(k)
        a = V(-back - 2.3, 0, -c * .62)
        b.add(turned([(0, 0), (0, 2.6), (-1.6, 2.6), (-2.2, 1.8), (-2.2, 0)], 18, metal, "x", .2).flip().move(a))
        e = a + V(-1.0, side * w * .56, -h * .22)
        b.add(rod(path([a + V(-1.0, 0, 0), lerp(a, e, .5) + V(-1.2, 0, 1), e], 9), np.linspace(1.7, 1.2, 9), metal, 10))
        b.add(turned([(0, 0), (0, 1.1), (1.5, 1.7), (7, 1.8), (9, 1.1), (9, 0)], 14, "brass dirt=.5", "x", .3).rot("z", 180).move(e))
        b.add(studs([(-back - .1, s * w * .40, j * h * .30) for s in (1, -1) for j in (1, -1)], (-1, 0, 0), 2.0, "hex", mat))
    return b


def brake(b, kind="double", l=None, r=None, mat=None, front="gunmetal dirt=.6 rough=.6"):
    """muzzle device in front of the barrel. kind: single, double (baffles with side windows), slots (two long windows a side), ports (round holes: 25-pounder), pepper (rows of small holes),
    t (T-shaped), funnel (flash hider), rollers (pair of rollers under the muzzle: French 75)"""
    c, mat = b.cal, mat or b.mat
    L, rb = b.L, float(b.r(b.L - .3))
    r = r or c * dict(single=1.05, double=1.05, slots=.95, ports=1.05, pepper=.82, t=.95, funnel=.95, rollers=.8).get(kind, 1)
    l = l or c * dict(single=2.0, double=3.0, slots=3.0, ports=3.2, pepper=4.0, t=2.0, funnel=2.4, rollers=0).get(kind, 3)
    i = c * .54
    if kind == "rollers":
        for s in (1, -1):
            for x in (L - c * .7, L - c * 1.7):
                q = turned([(0, 0), (0, c * .30), (c * .12, c * .34), (c * .45, c * .34), (c * .52, c * .26), (c * .52, 0)], 24, front, "y", .12)
                b.add(q.scale((1, s, 1)).move(x, s * rb * .55, -rb * 1.12))
        return b.add(beam((L - c * 2.1, 0, -rb * .95), (L - c * .3, 0, -rb * .95), rb * 1.15, rb * .5, mat, .3))
    if kind == "funnel":
        o = [(L - c, rb), (L - c, rb * 1.12), (L, rb * 1.12), (L + l, r), (L + l, r - c * .08), (L + .2, i), (L - .3, i)]
        q = turned(o, 40, mat, "x", .1)
        b.L += l
        return b.add(dab(q, "soot", lambda v: np.clip((v[:, 0] - L) / l, 0, 1) * .6))
    if kind == "ports":
        w, h = r, r * .92
        q = body([(L - c * .5, rb * 1.02, -rb * 1.02, rb * 1.02, 2), (L, rb * 1.05, -rb * 1.05, rb * 1.05, 2.2), (L + l * .10, w, -h, h, 3.4), (L + l * .9, w, -h, h, 3.4), (L + l, w * .93, -h * .93, h * .93, 3.2)], 40, mat)
        tool = [cyl(c * .60, r * 4, 28, front, "y").move(L + l * k, -r * 2, 0) for k in (.34, .72)] + [cyl(i, l + c, 32, front, "x").move(L - c * .4, 0, 0)]
    else:
        o = dict(single=[(0, rb), (.05, r * .8), (.18, r * .8), (.24, r), (1, r), (1, 0)], double=[(0, rb), (.03, r * .82), (.12, r * .82), (.15, r), (.52, r), (.56, r * .93), (.94, r * .93), (1, r * .85), (1, 0)],
                 slots=[(0, rb), (.03, r * .9), (.08, r), (.94, r), (1, r * .93), (1, 0)], pepper=[(0, rb), (.02, r), (.97, r), (1, r * .93), (1, 0)], t=[(0, rb), (.04, r), (.98, r), (1, r * .96), (1, 0)])[kind]
        q = turned([(L - c * .5, 0), (L - c * .5, rb * 1.06)] + [(L + k * l, j) for k, j in o], 44, mat, "x", .15)
        if kind == "t":
            q = body([(L + l * .15, r * .95, -r * .9, r * .9, 3), (L + l * .3, r * 1.75, -r * .8, r * .8, 6), (L + l * .92, r * 1.75, -r * .8, r * .8, 6), (L + l, r * 1.6, -r * .72, r * .72, 5)], 36, mat)
        win = dict(single=[(.38, .92, .9)], double=[(.20, .48, .95), (.60, .90, .95)], slots=[(.14, .48, .62), (.56, .90, .62)], pepper=[], t=[(.38, .86, .82)])[kind]
        tool = [box(l * (k1 - k0), r * 6, 2 * r * z, front, .25).move(L + l * (k0 + k1) / 2, 0, 0) for k0, k1, z in win]
        if kind == "pepper":
            tool = [cyl(c * .13, r * 3, 10, front, "y").move(0, -r * 1.5, 0).rot("x", a + 11 * (j % 2)).move(L + l * (.14 + .115 * j), 0, 0) for j in range(7) for a in range(0, 180, 30)]
        tool.append(cyl(i, l + c, 32, front, "x").move(L - c * .4, 0, 0))
    q = q.cut(join(tool), solver="EXACT") if kind != "pepper" else q.cut(join(tool[:-1]), solver="EXACT").cut(tool[-1])
    q = crisp(q.bevel(.12, 1, 40), 30)
    q.at["soot"] = np.clip(1.25 - np.hypot(q.v[:, 1], q.v[:, 2]) / r, 0, 1) * .9
    b.L += l
    return b.add(q)


def cylinder(b, x0, x1, y=0.0, z=0.0, r=5.0, mat=None, front="dome", rear="nut", bands=2, moving=False, metal="steel dirt=.4", yoke=True):
    """recoil or recuperator cylinder along the barrel. ends: dome, nut, flat, rod (thin piston rod that runs on). yoke: every band is joined to a collar round the barrel"""
    mat = mat or b.mat
    end = dict(dome=[(1.4, .90), (2.6, .66), (3.2, .3), (3.3, 0)], flat=[(.4, .92), (.4, 0)], nut=[(0, .82), (1.2, .82), (1.2, .50), (3.2, .50), (3.6, .40), (3.6, 0)], rod=[(0, .82), (1.4, .82), (1.4, .32), (1.41, 0)])
    k = r / 5
    P = [(x0 - a * k, f * r) for a, f in end[rear][::-1]] + [(x0, r), (x1, r)] + [(x1 + a * k, f * r) for a, f in end[front]]
    q = turned(P, 32, mat, "x", .15)
    for e, x, d in ((front, x1, 1), (rear, x0, -1)):
        if e == "rod":
            q = q + turned([(0, r * .30), (r * 2.2, r * .30), (r * 2.2, r * .5), (r * 2.8, r * .5), (r * 2.8, 0)], 16, metal, "x", .1).scale((d, 1, 1)).move(x + d * k, 0, 0)
    for i in range(bands):
        x = lerp(x0, x1, (i + .5) / bands)
        q = q + turned([(x - 1.6, r - .1), (x - 1.6, r + .6), (x + 1.6, r + .6), (x + 1.6, r - .1)], 32, mat, "x", .15)
        R, d = float(b.r(x)), math.hypot(y, z)
        if yoke and d - r > R + .6:                             # web between the two tubes, with bolts
            u = V(0, y, z) / d
            q = q + beam(V(x, 0, 0) - u * (r * .6), V(x, 0, 0) - u * (d - R * .8), 2.6, min(r, R) * 1.7, mat, .3, up=np.cross((1, 0, 0), u))
            q = q + turned([(x - 1.9, R + .25), (x - 1.9, R + 1.5), (x + 1.9, R + 1.5), (x + 1.9, R + .25)], 40, mat, "x", .15).move(0, -y, -z)
    q = q.move(0, y, z)
    return b.add(q) if moving else b.fix(q)


def cradle(b, kind="box", x0=-5.0, x1=150.0, w=17.0, h=16.0, z=None, mat=None, straps=3, nails=0.0, cap=True, rails=True, top=2.0):
    """what the barrel slides on (tilts, does not recoil). kind: box (closed box below the barrel), trough (riveted U round its lower half, w x h outside), sleeve (tube round the barrel).
    z: middle of the box (None: just below the barrel); straps: bands round it; nails: distance of the rivets; cap: front end with bolts; top: how far a trough rises above the bore axis"""
    mat = mat or b.mat
    R = max(float(b.r(k)) for k in np.linspace(max(0, x0), x1, 12))
    L = x1 - x0
    if kind == "sleeve":
        r = max(w / 2, R + 1.4)
        ra, rc = max(float(b.r(x0)), float(b.r(x0 - 3))) + .5, max(float(b.r(x1)), float(b.r(x1 + 3))) + .5
        q = turned([(x0 + 3, ra), (x0, ra), (x0, r + 1.2), (x0 + w * .06, r + 1.2), (x0 + w * .06, r), (x1 - w * .06, r), (x1 - w * .06, r + 1.2), (x1, r + 1.2), (x1, rc + 1.5), (x1 + 1.2, rc + 1.2), (x1 + 1.2, rc), (x1 - 3, rc)], 56, mat, "x", .25)
        a = np.arange(16) * np.pi / 8
        for x, d in ((x1, 1), (x0, -1)):
            m = lerp(max(ra, rc) + 1, r, .6)
            q = q + studs(np.stack([0 * a + x, np.cos(a) * m, np.sin(a) * m], 1), (d, 0, 0), w * .035, "hex", mat)
        for i in range(straps):
            x = lerp(x0, x1, (i + 1) / (straps + 1))
            q = q + turned([(x - 2.4, r - .1), (x - 2.4, r + .7), (x + 2.4, r + .7), (x + 2.4, r - .1)], 56, mat, "x", .15)
        return b.fix(q)
    if kind == "box":
        z = -(R + h / 2 + .8) if z is None else z
        S = [(x0, w * .46, z - h * .46, z + h * .46, 7), (x0 + .8, w / 2, z - h / 2, z + h / 2, 8), (x1 - h * .30, w / 2, z - h / 2, z + h / 2, 8), (x1 - h * .10, w * .47, z - h * .44, z + h * .48, 6), (x1, w * .36, z - h * .28, z + h * .44, 5)]
        b.fix(body(S, 40, mat))
        if rails:
            for s in (1, -1):
                b.fix(beam((x0 + 1, s * (w / 2 + 1.2), z + h / 2 - .4), (x1 - h * .3, s * (w / 2 + 1.2), z + h / 2 - .4), 4.4, 1.8, mat, .25))
        for i in range(straps):
            x = lerp(x0 + L * .08, x1 - L * .14, i / max(1, straps - 1))
            b.fix(hoop((x, 0, z), (1, 0, 0), w, h, 3.4, .7, mat, 1.4, nails=2, nail=1.5))
        if cap:
            b.fix(turned([(x1 - 1.4, 0), (x1 - 1.4, h * .24), (x1 + .8, h * .24), (x1 + 1.0, h * .21), (x1 + 1.0, 0)], 24, mat, "x", .15).move(0, 0, z + h * .08) + studs([(x1 + .9, 0, z + h * .08)], (1, 0, 0), h * .22, "hex", mat))
            b.fix(studs([(x1 - h * .12, i * w * .30, z + h * j) for i in (1, -1) for j in (.34, -.12)], (1, 0, 0), 1.8, "hex", mat))
    else:
        z = 0.0 if z is None else z
        t, r = 1.0, min(w, h) * .32
        arc_ = lambda q, u: [(math.cos(a) * u + (w / 2 - q - u) * np.sign(math.cos(a)), -h + top + q + u + math.sin(a) * u) for a in np.radians(np.linspace(180, 360, 14))]
        o = np.array([(-w / 2, top)] + arc_(0, r) + [(w / 2, top), (w / 2 - t, top)] + arc_(t, r - t)[::-1] + [(-w / 2 + t, top)]) + (0, z)
        P = np.array([(x0, 0, 0), (x0 + 1, 0, 0), (lerp(x0, x1, .5), 0, 0), (x1 - 1, 0, 0), (x1, 0, 0)], float)
        b.fix(sweep(P, o, mat, up=(0, 0, 1)))
        for s in (1, -1):                                       # rim angles
            b.fix(beam((x0 + .5, s * (w / 2 + 1.0), z + top - .7), (x1 - .5, s * (w / 2 + 1.0), z + top - .7), 3.0, 1.6, mat, .25))
        n = nails or 5.0
        for s in (1, -1):
            for zz in (z + top - 3.4, z - h + top + r * .9):
                b.fix(studs(along([(x0 + 2, s * w / 2, zz), (x1 - 2, s * w / 2, zz)], n), (0, s, 0), 1.7, "dome", mat))
        for i in range(straps):
            x = lerp(x0 + L * .06, x1 - L * .06, i / max(1, straps - 1))
            Q = np.array([(x, a, c_) for a, c_ in [(-w / 2, top - 1.4)] + arc_(0, r) + [(w / 2, top - 1.4)]]) + (0, 0, z)
            N = np.gradient(Q, axis=0)
            b.fix(strap(Q, np.stack([0 * N[:, 0], N[:, 2], -N[:, 1]], 1), 4.6, .7, mat, nails=6, nail=1.5))
        if cap:
            b.fix(plate(tidy(np.array([(-w / 2 - .6, top)] + arc_(-.6, r)[1:-1] + [(w / 2 + .6, top)]) + (0, z), .3), 1.6, mat, plane="yz", bevel=.2, holes=[np.stack([np.cos(k) * (R + .8), np.sin(k) * (R + .8)], 1) for k in [np.linspace(0, 2 * np.pi, 33)[:-1]]] if top > R + 1.5 else ()).move(x1, 0, 0))
    return b


def sight(kind="panoramic", mat="gunmetal", side=1):
    """gun sight standing on its bracket at the origin, looking to +X; about 45 cm high. kind: panoramic, telescope"""
    g = "glass"
    out = [box(3.4, 3.4, 9, mat, .3).move(0, 0, 4.5), turned([(-2.6, 0), (-2.6, 3.4), (2.6, 3.4), (2.6, 0)], 20, mat, "y", .2).move(0, 0, 11)]
    out += [turned([(0, 1.4), (1.0, 2.1), (2.6, 2.1), (2.6, 0)], 14, mat, "y", .15).scale((1, side, 1)).move(k, side * 2.6, 11 + j) for k, j in ((0, 0),)]
    if kind == "telescope":
        out.append(turned([(-13, 1.4), (-13, 2.1), (-9, 2.1), (-8, 1.7), (6, 1.8), (9, 2.6), (16, 2.6), (16, 2.0)], 22, mat, "x", .15).move(0, 0, 17) + cyl(2.0, .3, 20, g, "x").move(15.2, 0, 17) + cyl(1.4, .3, 16, g, "x").move(-12.8, 0, 17) + box(4, 4, 4, mat, .4).move(0, 0, 14.6))
        return join(out)
    out += [turned([(12, 2.6), (16, 2.8), (16, 2.2), (30, 1.7), (31, 2.6), (37, 2.8), (38, 1.6), (38, 0)], 22, mat, "z", .2), box(6.4, 4.4, 5.6, mat, .5).move(1.0, 0, 35), cyl(1.6, .4, 18, g, "x").move(4.0, 0, 35)]
    out += [turned([(0, 1.5), (-9, 1.3), (-10, 2.2), (-13, 2.4), (-13, 0)], 18, "rubber", "x", .15).flip().rot("y", 12).move(-1, 0, 15.5), box(5, 4.4, 5, mat, .5).move(-.6, 0, 15.5)]
    out += [turned([(0, 1.2), (.4, 1.9), (2.2, 1.9), (2.2, 0)], 14, mat, "y", .12).scale((1, side, 1)).move(0, side * 2.4, z) for z in (24, 32)]
    return join(out)


# ---------------------------------------------------------------- carriage side of modern guns. In the space of the carriage: axle over x = 0, ground z = 0
def clip2(P, a, b, c):
    """part of the outline P with a*x + b*y <= c"""
    out = []
    P = [np.asarray(q, float) for q in P]
    f = lambda q: a * q[0] + b * q[1] - c
    for p, q in zip(P, P[1:] + P[:1]):
        if f(p) <= 1e-9:
            out.append(p)
        if (f(p) < 0) != (f(q) < 0) and abs(f(p) - f(q)) > 1e-12:
            out.append(p + (q - p) * f(p) / (f(p) - f(q)))
    return np.array(out) if len(out) > 2 else None


def shield(outline_, holes=(), x=0.0, lean=12.0, t=.7, mat=STEELPAINT, top=None, bottom=None, wings=None, nails=9.0, nail=1.8, edge=2.0, rows=(), ribs=(), both=True):
    """gun shield of bent armour plate. outline_: [(y, z)] seen from the front; both: only the left half is given (y >= 0, from the bottom middle round to the top middle). holes: outlines [(y, z)].
    lean: slope backwards in degrees round the lower edge; top = (z, degrees), bottom = (z, degrees), wings = (y, degrees): folds, positive bends to the rear; nails: distance of the rivets along the edge (0 none);
    rows: further rivet lines [((y, z), (y, z)), ...]; ribs: angle irons on the back along such lines"""
    P = np.asarray(outline_, float)
    if both:
        P = np.concatenate([P, (P * (-1, 1))[::-1]])
        holes = [np.asarray(h, float) for h in holes]
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]
    z0 = P[:, 1].min()
    pan = [(P, None)]
    for key, cut in (("top", top), ("bottom", bottom), ("wing", wings)):
        if not cut:
            continue
        new_ = []
        for Q, fold in pan:
            k, d = cut
            half = [((0, -1, -k), (0, 1, k))] if key == "top" else [((0, 1, k), (0, -1, -k))] if key == "bottom" else [((-1, 0, -k), (1, 0, k)), ((1, 0, -k), (-1, 0, k))]
            for (o, i) in half:
                if Q is None:
                    break
                c = clip2(Q, *o)
                if c is not None:
                    new_.append((c, (fold or []) + [(key, o, d)]))
                Q = clip2(Q, *i)
            if Q is not None:
                new_.append((Q, fold))
        pan = new_

    def fold_(v, fold):
        for key, o, d in reversed(fold or []):
            if key == "wing":
                y = -o[2] * (1 if o[0] < 0 else -1)
                v = (v - (0, y, 0)) @ rot("z", d * (1 if y > 0 else -1)).T + (0, y, 0)
            else:
                z = -o[2] if key == "top" else o[2]
                v = (v - (0, 0, z)) @ rot("y", -d if key == "top" else d).T + (0, 0, z)
        return v
    out = []
    for Q, fold in pan:
        Q = Q[np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > .05]]
        lo, hi = Q.min(0), Q.max(0)
        hs = [h for h in holes if (h.mean(0) > lo).all() and (h.mean(0) < hi).all()]
        q = plate(Q, t, mat, holes=hs, plane="yz", bevel=.12)
        if nails:
            m = Q.mean(0)
            A = np.sign(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
            pts = []
            for a, b in zip(Q, np.roll(Q, -1, 0)):
                L = np.linalg.norm(b - a)
                if L < nails * .8:
                    continue
                n = V(-(b - a)[1], (b - a)[0]) / L * A * edge
                pts.append(along(np.array([a, b]) + n, nails, nails * .4))
            for a, b in rows:
                e = along(np.array([a, b], float), nails)
                pts.append(e[(e > lo).all(1) & (e < hi).all(1)] if len(e) else e)
            pts = np.concatenate([k for k in pts if len(k)])
            pts = pts[[all(np.abs(pts[i] - h.mean(0)).max() > np.ptp(h, axis=0).max() * .5 for h in hs) for i in range(len(pts))]] if hs else pts
            n = len(pts)
            q = q + studs(np.concatenate([np.c_[np.full(n, t / 2 - .05), pts], np.c_[np.full(n, -t / 2 + .05), pts]]), np.repeat([(1, 0, 0), (-1, 0, 0)], n, 0), nail, "dome", mat)
        q.v = fold_(q.v, fold)
        out.append(q)
    p = join(out)
    for a, b in ribs:
        p = p + beam((-t / 2 - 1.6, a[0], a[1]), (-t / 2 - 1.6, b[0], b[1]), 3.6, 3.2, mat, .2)
    return p.rot("y", -lean, (0, 0, z0)).move(x, 0, 0)


def hole(kind, y, z, w=10.0, h=10.0):
    """outline for shield(holes=): round, hex, rect"""
    if kind == "rect":
        return rrect(w, h, min(w, h) * .15, 3) + (y, z)
    n = 6 if kind == "hex" else 24
    a = np.arange(n) * 2 * np.pi / n + (0 if kind == "hex" else 0)
    return np.stack([np.cos(a) * w / 2 + y, np.sin(a) * h / 2 + z], 1)


def box_trail(P, sec, mat=STEELPAINT, nails=9.0, ribs=0, lid=(), r=1.2, nail=1.8, sides=2):
    """hollow riveted trail of sheet steel. P: middle line [(x, z)] from the front to the end, sec: [(width, height)] at the same points; ribs: number of outside bands; lid: [(from, to)] parts 0-1 with a box lid on top"""
    n = 48
    P, sec = np.asarray(P, float), np.asarray(sec, float)
    S = path(np.c_[P, sec], n)
    Q = xz(S[:, :2])
    o = ease(np.array([(0, -.5), (.5, -.5), (.5, .5), (-.5, .5), (-.5, -.5), (0, -.5)]), .055)[:-1]
    p = sweep(Q, o, mat, up=(0, 0, 1), scale=S[:, 2:4])
    ed = np.zeros(len(o))
    ed[(np.abs(np.abs(o) - .5) < .035).all(1)] = .5
    p.at["edge"] = np.concatenate([np.tile(ed, n), np.full(len(p.v) - n * len(o), .2)])
    T, B, N = frames(Q, (0, 0, 1))
    out = [p]
    if nails:
        for s in (1, -1):
            for k in ((.5, -.5) if sides == 2 else (.5,)):
                L = along(Q + B * (s * S[:, 2:3] / 2) + N * (S[:, 3:4] * k - np.sign(k) * 2.2), nails, 4)
                out.append(studs(L, (0, s if B[0, 1] > 0 else -s, 0), nail, "dome", mat))
    for i in range(ribs):
        k = int(lerp(2, n - 3, (i + .5) / ribs))
        out.append(hoop(Q[k], T[k], S[k, 2], S[k, 3], 3.6, .7, mat, 1.0))
    for a, b in lid:
        i, j = int(a * (n - 1)), int(b * (n - 1))
        m = (i + j) // 2
        L = np.linalg.norm(Q[j] - Q[i])
        q = box(L, S[m, 2] * .82, 2.2, mat, .4) + turned([(-S[m, 2] * .3, .8), (S[m, 2] * .3, .8)], 10, mat, "y", caps=True).move(-L / 2, 0, .8) + box(2.4, 4, 3.4, mat, .3).move(L / 2, 0, .4)
        c = Q[m] + N[m] * (S[m, 3] / 2 + .8)
        out.append(q.aim(c, c - T[m]))
    C = join(out)
    return C


def spade(w=44.0, h=26.0, mat=STEELPAINT, ribs=3, lean=20.0):
    """trail spade: its hinge edge at the origin, blade down and back (towards -X)"""
    o = tidy([(-w / 2, 0), (w / 2, 0), (w * .46, -h * .75), (w * .30, -h), (-w * .30, -h), (-w * .46, -h * .75)], 1.5)
    p = plate(o, 1.4, mat, plane="yz", bevel=.25)
    for i in range(ribs):
        y = lerp(-w * .34, w * .34, i / max(1, ribs - 1))
        p = p + plate([(-.5, 0), (-h * .34, 0), (-.5, -h * .8)], 1.4, mat, bevel=.2).move(0, y, 0)
    p = p + turned([(-w * .42, 1.8), (w * .42, 1.8)], 14, mat, "y", caps=True)
    return dab(p.rot("y", lean), "mud", lambda v: np.clip(-v[:, 2] / h * 1.4, 0, 1))


def seat(d=34.0, stem=(16.0, 0.0, -26.0), mat=STEELPAINT, holes=True):
    """pressed steel seat, its middle at the origin; stem: where the support ends"""
    n, m = 9, 28
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    P = []
    for i in range(n):
        r = i / (n - 1)
        x, y = np.cos(a) * d * .46 * r, np.sin(a) * d * .5 * r
        z = r ** 2.4 * (2.6 + 4.0 * np.clip(-np.cos(a), 0, 1) ** 2 - 1.4 * np.clip(np.cos(a), 0, 1) ** 2 * np.abs(np.cos(a)))
        P.append(np.stack([x, y, z], 1))
    p = grid(P, wrap=True, mat=mat).solid(.5) + tube(np.concatenate([P[-1]]) + (0, 0, -.2), .45, 6, mat, closed=True)
    e = V(*stem)
    return p + strap(path([(0, 0, -.6), tuple(e * (.45, .45, .35)), tuple(e)], 14), (0, 0, 1) if abs(e[0]) > abs(e[2]) else (1, 0, 0), 4.6, 1.2, mat) + studs([(0, 0, .1)], (0, 0, 1), 2.4, "flat", mat)


def strut(a, b, r=2.0, mat=STEELPAINT, eye=True, sleeve=0.0, metal="steel dirt=.4"):
    """round stay or equilibrator from a to b with an eye at each end; sleeve > 0: outer spring case of this radius over two thirds"""
    a, b = V(*a), V(*b)
    L = np.linalg.norm(b - a)
    q = turned([(1, 0), (1, r * .8), (3, r), (L - 3, r), (L - 1, r * .8), (L - 1, 0)], 14, metal if sleeve else mat, "x", .1)
    if sleeve:
        q = q + turned([(L * .08, 0), (L * .08, sleeve * .8), (L * .10, sleeve), (L * .68, sleeve), (L * .70, sleeve * .8), (L * .70, 0)], 24, mat, "x", .2)
    if eye:
        for x in (0, L):
            q = q + turned([(-r * 1.1, 0), (-r * 1.1, r * 1.5), (r * 1.1, r * 1.5), (r * 1.1, 0)], 16, mat, "y", .15).move(x, 0, 0)
    return q.aim(a, b)


def brackets(trun, base, gap, t=2.2, foot=36.0, mat=STEELPAINT, r=8.0, holes=1, cap=True):
    """two upright side plates that carry the trunnions at trun (x, z), standing on base (x, z), gap apart, foot long"""
    x, z = trun
    bx, bz = base
    a = np.radians(np.linspace(0, 180, 11))
    o = [(bx + foot / 2, bz), (bx + foot / 2, bz + (z - bz) * .15)] + [(x + math.cos(k) * r, z + math.sin(k) * r) for k in a] + [(bx - foot / 2, bz + (z - bz) * .15), (bx - foot / 2, bz)]
    hs = [hole("round", lerp(bx, x, .42), lerp(bz, z, .40), min(foot, 60) * .34, abs(z - bz) * .30)] if holes and z - bz > 26 else []
    p = plate(o, t, mat, holes=hs, bevel=.3)
    p = p + strap(xz(np.array(o[1:-1])), xz(np.array(o[1:-1]) - np.array(o[1:-1]).mean(0)), t + 3.2, .8, mat)
    p = p.move(0, gap / 2 + t / 2, 0)
    if cap:
        p = p + turned([(gap / 2 - 3, 0), (gap / 2 - 3, r * .5), (gap / 2 + t, r * .5), (gap / 2 + t, r * .78), (gap / 2 + t + 2.6, r * .78), (gap / 2 + t + 3.0, r * .6), (gap / 2 + t + 3.0, 0)], 24, mat, "y", .2).move(x, 0, z)
        p = p + studs([(x + math.cos(k) * r * .6, gap / 2 + t + 2.6, z + math.sin(k) * r * .6) for k in np.arange(6) * np.pi / 3], (0, 1, 0), 1.6, "hex", mat)
    return p.both()


def split_trail(L=260.0, spread=26.0, x=-12.0, y=32.0, z=52.0, w=13.0, h=17.0, end=11.0, mat=STEELPAINT, spade_=(40.0, 28.0), nails=8.0, kind="box", eye=True):
    """two trail legs opened by spread degrees each; kind box (riveted) or tube. x, y, z: hinge"""
    one = [turned([(-h * .8, 0), (-h * .8, w * .42), (h * .8, w * .42), (h * .8, 0)], 20, mat, "z", .3)]
    if kind == "box":
        one.append(box_trail([(4, 0), (-L * .3, -(z - end) * .26), (-L * .75, -(z - end) * .78), (-L, -(z - end))], [(w, h), (w, h * .95), (w * .85, h * .72), (w * .8, h * .62)], mat, nails, 3))
    else:
        one.append(tube([(2, 0, 0), (-L * .5, 0, -(z - end) * .5), (-L, 0, -(z - end))], [w * .5, w * .48, w * .42], 20, mat))
    one.append(spade(*spade_, mat=mat).move(-L + 3, 0, -(z - end) + 2))
    if eye:
        one.append(towing_eye((-L - 1, 0, -(z - end) + 3), 6.5, 2.4, 7, mat))
    for q in (-L * .52, -L * .86):
        zz = -(z - end) * (-q / L)
        one.append(tube(path([(q - 9, w * .42, zz + h * .25), (q - 9, w * .42 + 6, zz + h * .3), (q + 9, w * .42 + 6, zz + h * .3), (q + 9, w * .42, zz + h * .25)], 14), 1.0, 8, mat))
    p = join(one).rot("z", -spread).move(x, y, z)
    return p.both()


def platform(d=178.0, width=15.0, spokes=16, z=1.0, h=7.0, mat=STEELPAINT, teeth=24, hub=26.0):
    """round firing platform of the 25-pounder lying on the ground: sloped rim with a scalloped edge, spokes, centre"""
    R = d / 2
    a = np.linspace(0, 2 * np.pi, teeth * 8 + 1)[:-1]
    w = np.abs(((a * teeth / 2 / np.pi) % 1) * 2 - 1) ** 1.5
    c, s = np.cos(a), np.sin(a)
    row = lambda r, zz: np.stack([c * r, s * r, 0 * a + zz], 1)
    P = [row(R - width, z + h * .35), row(R - width, z + h), row(R - width + 1, z + h + .6), row(R - 3, z + h + .6), row(R - 1, z + h), row(R + 2.5 - w * 0, z + 1.8 + 1.4 * w), row(R + 2.0, z + 1.0 + 1.4 * w), row(R - 2, z + h - 1.2), row(R - width + 1, z + h - 1.0), row(R - width + .8, z + h * .35)]
    out = [grid(P, wrap=True, mat=mat, flip=True)]
    out.append(turned([(z + h * .1, R - width - .2), (z + h * .1, R - width + 1), (z + h + 2.2, R - width + 1), (z + h + 2.2, R - width - .2)], 72, mat, "z", .2))
    for i in range(spokes):
        k = 2 * np.pi * (i + .5) / spokes
        d_ = V(math.cos(k), math.sin(k), 0)
        out.append(beam(d_ * hub * .42 + (0, 0, z + h * .72), d_ * (R - width + .5) + (0, 0, z + h * .62), 4.2, 3.2, mat, .3))
        out.append(studs([d_ * (R - width * .5) + (0, 0, z + h + .5)], (0, 0, 1), 2.0, "hex", mat))
    out.append(turned([(z + h * .2, 0), (z + h * .2, hub * .5), (z + h * 1.1, hub * .5), (z + h * 1.1, hub * .34), (z + h * 1.7, hub * .28), (z + h * 1.7, 0)], 32, mat, "z", .3))
    p = join(out)
    return dab(p, "mud", lambda v: np.clip(1 - (v[:, 2] - z) / h, 0, 1) * .9)


def pedestal(h=90.0, d0=110.0, d1=50.0, mat=STEELPAINT, bolts=16):
    """cone mount bolted to a floor: coast, ship and anti-aircraft guns; the top at height h"""
    p = turned([(0, 0), (0, d0 / 2), (3, d0 / 2), (3.6, d0 * .42), (h * .12, d0 * .36), (h * .5, lerp(d0 * .36, d1 * .46, .7)), (h * .86, d1 * .46), (h * .86, d1 * .5), (h, d1 * .5), (h, 0)], 56, mat, "z", .5)
    a = 2 * np.pi * np.arange(bolts) / bolts
    p = p + studs(np.stack([np.cos(a) * d0 * .46, np.sin(a) * d0 * .46, 0 * a + 3], 1), (0, 0, 1), 4.4, "nut", mat)
    for k in range(8):
        p = p + plate([(d0 * .30, 2), (d0 * .455, 2), (d0 * .455, 4), (d0 * .33, h * .32), (d0 * .28, h * .32)], 2.0, mat, bevel=.3).rot("z", 45 * k + 11)
    return p


def tripod(h=60.0, spread=95.0, legs=3, r=3.2, mat=STEELPAINT, front=False, feet=True):
    """tube legs from a head at height h; front: one leg points forwards"""
    out = [turned([(h - 8, 0), (h - 8, r * 1.8), (h - 2, r * 2.4), (h + 3, r * 2.4), (h + 4, r * 1.6), (h + 4, 0)], 24, mat, "z", .3)]
    for i in range(legs):
        k = 2 * np.pi * i / legs + (0 if front else np.pi / legs)
        e = V(math.cos(k), math.sin(k), 0)
        out.append(tube([e * r + (0, 0, h - 3), e * spread * .5 + (0, 0, h * .5), e * spread + (0, 0, 2)], [r, r * .95, r * .85], 14, mat))
        out.append(turned([(-r * 1.6, 0), (-r * 1.6, r * 1.3), (r * 1.6, r * 1.3), (r * 1.6, 0)], 16, mat, "y", .2).rot("z", math.degrees(k)).move(e * r * 2 + (0, 0, h - 4)))
        if feet:
            out.append(turned([(-9, 0), (-1, 1.2), (0, r * 1.2), (.4, r * 2.2), (1.2, r * 2.2), (2.6, r)], 16, mat, "z", .2).move(e * spread + (0, 0, 1)))
    return join(out)


# ---------------------------------------------------------------- whole carriages after 1880
def width_at(b, x0=-1e9, x1=1e9, z0=-1e9, z1=1e9, fixed=True):
    """largest half width (y) of a gun between two places along the barrel"""
    v = join(b.parts + (b.fixed if fixed else [])).v
    k = (v[:, 0] > x0) & (v[:, 0] < x1) & (v[:, 2] > z0) & (v[:, 2] < z1)
    return float(np.abs(v[k, 1]).max()) if k.any() else 0.0


def on_wood(mat, **kw):
    """the same colour as a steel paint, on wooden wheels"""
    h = [t for t in mat.split() if t.startswith("#")]
    return painted(h[0], **{**dict(wear=.45, rough=.58), **kw}) if h and mat.startswith("paint") else mat


def shield_outline(kind, w, z0, z1, hw, zc, wheel_top=0.0, over=0.0, hood=None):
    """left half of a shield for shield(): w half width, z0 - z1 lower and upper edge, hw half width of the opening for the gun, zc its lower end, hood: its upper end (None: open to the top).
    kind: flat (rounded corners, WW1), square, step (upper part reaches out over the wheels by over), arch (round top), low (sloping corners, anti-tank), saw (wavy top edge)"""
    c = (z1 - z0) * .14
    side = dict(flat=[(w, z0), (w, z1 - c * 1.6), (w - c * .8, z1)], square=[(w, z0), (w, z1 - 1), (w - 1, z1)], low=[(w * .72, z0), (w, z0 + c * 1.4), (w, z1 - c * 2.4), (w - c * 1.8, z1)],
                step=[(w, z0), (w, wheel_top), (w + over, wheel_top + c * .5), (w + over, z1 - c * 1.3), (w + over - c * 1.3, z1)], arch=[(w, z0)] + [(w * math.cos(a), z1 - c * 2.6 + c * 2.6 * math.sin(a)) for a in np.radians((0, 14, 28, 42, 56, 68))],
                saw=[(w, z0), (w, z1 - c)] + [(w - (w - hw) * f, z1 - c * (.5 - .5 * math.cos(f * math.pi * 4))) for f in (.08, .25, .42, .5, .58, .75, .92)])[kind]
    side = [(y, z) for y, z in side if y > hw + 1]
    zt = np.interp(hw, [side[-1][0] - 1e-3, side[-1][0]], [side[-1][1]] * 2)
    if hood is None:
        return [(0, z0)] + side + [(hw, float(zt)), (hw, zc + 1.5), (hw - 1.5, zc), (0, zc)]
    return [(0, z0)] + side + [(0, side[-1][1])]


def modern_carriage(b, trail="box", axis=100.0, x=0.0, L=250.0, wheel_=None, track=150.0, elev=12.0, mat=None, iron=IRON, shield_="flat", heavy=None, gap=None, spread=26.0, end=14.0, equil=None, seats=1,
                    sight_="panoramic", twin=0.0, bogie=0.0, jack=False, arc_=True, apron=False, spade_=None, tools=True, nails=7.0, base=None, legs="box", drums=True, recoil=43.0, cranks=2):
    """whole carriage for a rifle() with breech and cradle; everything is fitted to their size. Give the same elev to modern_gun() (it is kept in C.elev).
    trail: box (one riveted box), open (two girders that meet behind the breech), pole (one tube), split (two legs, legs="box" or "tube", spread degrees each), three (2-pounder: three legs on the ground), pedestal, tripod,
    bed (riveted block on the ground, siege howitzers). axis: height of the trunnions; x: trunnions in front of the axle; L: axle to trail end; end: height of the trail end.
    wheel_: arguments of disc_wheel() (if it has rim or tread) or of wheel(), or a Part. track: middle to middle of the tyres. twin: distance of a second tyre beside the first; bogie: distance of a second axle.
    shield_: None, a kind of shield_outline, "small" (two plates beside the gun) or dict(kind=, w=, z0=, z1=, hw=, zc=, x=, and all options of shield()); apron: plate below the axle.
    equil: None, front (two spring cylinders from the carriage to the cradle) or upright (standing beside the gun); jack: firing pedestal under the axle; cranks: number of hand wheels on the left; base: height of the pedestal"""
    mat = mat or b.mat
    tx, tz = b.trun
    T, R = V(x, 0, axis), rot("y", -elev)
    at = lambda q: T + R @ (V(*q) - V(tx, 0, tz))
    C = Carriage((x, axis))
    C.elev = elev
    S = "steel dirt=.5 rough=.42"
    gh = width_at(b, tx - 14, tx + 14) + .8 if gap is None else gap / 2
    g = 2 * gh
    k = heavy or min(1.7, max(.6, g / 27))
    tb = 1.2 + .9 * k
    P0 = join(b.parts).v
    U = (P0 - V(tx, 0, tz)) @ R.T + T
    B0 = U[P0[:, 0] < max(20.0, tx * .5)]                       # breech end in rest and in recoil
    B0 = np.concatenate([B0 - R @ V(recoil * f, 0, 0) for f in (0, .5, 1)])
    under = lambda q: min([float(p[2]) for p in B0[np.abs(B0[:, 0] - q) < 9]] or [1e9])
    yb = float(np.abs(B0[:, 1]).max())
    # ---- wheels and axle
    zw, wi = 0.0, 1e9
    if trail in ("box", "open", "pole", "split"):
        rubber = isinstance(wheel_, dict) and ("rim" in wheel_ or "tread" in wheel_)
        a = dict(wheel_) if isinstance(wheel_, dict) else {}
        if isinstance(wheel_, Part):
            w = wheel_
        elif rubber:
            a = {**dict(d=90, width=20, rim=44, paint=mat, fine=.55 if twin and bogie else .75 if twin or bogie else 1), **a}
            w = disc_wheel(**a)
        else:
            a = {**dict(d=130, spokes=12, width=7.0, felloe=8.6, dish=4, hub=(36, 25), hub_kind="steel", wood=on_wood(mat), iron=iron, spoke=(4.2, 5.6)), **a}
            w = wheel(**a)
        zw = float(w.size()[1][2])
        if twin:
            w = w + w.move(0, -twin, 0)
        wi = track / 2 + float(w.size()[0][1])
        for i, xx in enumerate((bogie / 2, -bogie / 2) if bogie else (0,)):
            C.wheels.append((w, (xx, track / 2, zw), True, i))
            if rubber or not isinstance(wheel_, dict):
                r = 5.4 * k
                C.add(turned([(-track / 2, r), (track / 2, r)], 24, mat, "y", caps=True).move(xx, 0, zw))
                if drums:
                    rd, q = a.get("rim", 40) / 2 - 3.5, wi + (w.size()[1][1] - w.size()[0][1] - (twin or 0)) * .18
                    d = turned([(q - 7.5 * k, 0), (q - 7.5 * k, rd * .86), (q - 6 * k, rd), (q, rd), (q + 1.2, rd * .97), (q + 1.2, 0)], 36, mat, "y", .3) + studs([(math.cos(j) * rd * .62, q - 7.5 * k, math.sin(j) * rd * .62) for j in np.arange(8) * np.pi / 4], (0, -1, 0), 2.0, "hex", mat)
                    C.add(d.move(xx, 0, zw) + d.mirror("y").move(xx, 0, zw))
            else:
                C.add(axletree(track, a["hub"], a["dish"], zw, 0, 0, 8.4 * k ** .5, mat, iron, .42, .5).move(xx, 0, 0))
        if bogie:                                               # rocking beams between the two axles
            for s in (1, -1):
                C.add(box_trail([(bogie / 2 + 9 * k, zw), (0, zw + 3 * k), (-bogie / 2 - 9 * k, zw)], [(9 * k, 13 * k), (10 * k, 20 * k), (9 * k, 13 * k)], mat, nails, 2).move(0, s * (wi - 8 * k), 0))
    # ---- trail
    hub_z = zw
    top_of = None
    sp = spade_ or (40 * k ** .5, 26 * k ** .5)
    if trail in ("box", "pole"):
        h0, w0 = 16.5 * k, g + 2 * tb + 1.5
        F = np.array([-14 * k / L, .16, .34, .52, .76, 1.0])
        Z = np.array([lerp(zw, end, f) for f in (0, .03, .20, .42, .76, 1.0)])
        H = h0 * np.array([1, 1.08, 1.02, .92, .74, .62])
        W = w0 * np.array([1, 1, .92, .80, .62, .50])
        if trail == "pole":
            H = W = 12.5 * k * np.array([1, 1, 1, .98, .9, .84])
        Z = np.array([min(z, under(-f * L) - h * .5 - 2.0) if f > 0 else z for f, z, h in zip(F, Z, H)])
        Z[2:-1] = np.minimum(Z[2:-1], [lerp(Z[i - 1], Z[i + 1], .5) + 4 * k for i in range(2, len(Z) - 1)])
        P = np.stack([-F * L, Z], 1)
        if trail == "box":
            C.add(box_trail(P, np.stack([W, H], 1), mat, nails, 4, lid=[(.50, .64)]))
        else:
            C.add(tube(path(xz(P), 40), np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, 6), H / 2), 26, mat))
            C.add(join([turned([(0, H[0] * .5), (0, H[0] * .58), (3, H[0] * .58), (3, H[0] * .5)], 26, mat, "x", .2).aim(xz(P)[i], xz(P)[i + 1]) for i in (1, 2, 3, 4)]))
            C.add(box(26 * k, w0, H[0] * .9, mat, .8).move(x - 3 * k, 0, zw + H[0] * .2))
        line = path(np.c_[P, W, H], 40)
        top_of = lambda f: (V(*line[int(f * 39)][:2]), line[int(f * 39)][2], line[int(f * 39)][3])
        zb = float(np.interp(-(x - 3 * k), -line[:, 0], line[:, 1] + line[:, 3] / 2)) - .6
        if trail == "pole":
            zb = zw + H[0] * .65 - .6
    elif trail == "open":
        h0, wg = 16 * k, 9.5 * k
        y0 = max(gh + tb + wg * .5 + .5, yb + wg * .5 + 3)
        F = np.array([-14 * k / L, .14, .34, .54, .74])
        P = np.stack([-F * L, [lerp(zw + 2, end, f) for f in (0, .0, .16, .42, .66)]], 1)
        side = box_trail(P, [(wg, h0), (wg, h0 * 1.1), (wg, h0 * 1.06), (wg, h0 * .92), (wg, h0 * .76)], mat, nails, 3)
        side.v[:, 1] += np.interp(-side.v[:, 0], np.array([0, .16, .5, .74]) * L, [y0, y0, y0 * .86, wg * .62])
        C.add(side.both())
        C.add(box_trail([(-.60 * L, P[-1][1] + (P[-2][1] - P[-1][1]) * .7), (-.74 * L, P[-1][1]), (-.9 * L, lerp(P[-1][1], end, .7)), (-L, end)], [(y0 * 1.5, h0 * .5), (wg * 2.5, h0 * .7), (wg * 2.0, h0 * .72), (wg * 1.5, h0 * .62)], mat, nails, 1))
        for f in (.24, .46):
            y = float(np.interp(f, [.16, .5, .74], [y0, y0 * .86, wg * .62])) - wg * .4
            C.add(turned([(-y, 3.2 * k), (y, 3.2 * k)], 18, mat, "y").move(-f * L, 0, float(np.interp(f, F, P[:, 1])) - 1 * k))
        top_of = lambda f: (V(-f * L, float(np.interp(f, F, P[:, 1])) if f < .74 else lerp(P[-1][1], end, (f - .74) / .26)), 2 * float(np.interp(f, [.16, .5, .74, 1], [y0, y0 * .86, wg * 1.0, wg * .75])) + (wg if f < .7 else 0), h0 * .8)
        zb = zw + 2 + h0 * .5 - .6
        C.add(box(30 * k, 2 * y0, 5 * k, mat, .6).move(x - 3 * k, 0, zb - 2 * k))
    elif trail == "split":
        yh, ch, cd = max(gh + tb + 6 * k, yb + 5 * k), 13 * k, 25 * k
        C.add(beam((0, -yh - 7 * k, zw), (0, yh + 7 * k, zw), cd, ch, mat, 1.4))
        C.add(studs([(s * cd / 2, y, zw + j * ch * .32) for s in (1, -1) for y in np.linspace(-yh, yh, 7) for j in (-1, 1)], np.repeat([(1, 0, 0), (-1, 0, 0)], 14, 0), 1.9, "dome", mat))
        C.add(split_trail(L - cd * .3, spread, -cd * .34, yh, zw, 11.5 * k, 15 * k, end - 2, mat, sp, nails, legs))
        zb = zw + ch / 2 + 6 * k
        C.add(turned([(zw + ch / 2 - .5, 0), (zw + ch / 2 - .5, gh + tb + 4 * k), (zw + ch / 2 + 2.4 * k, gh + tb + 4.6 * k), (zw + ch / 2 + 3 * k, gh + tb + 2 * k), (zb, gh + tb + 2 * k), (zb, 0)], 44, mat, "z", .35).move(x - 3 * k, 0, 0))
    elif trail == "three":                                      # low platform on three legs, wheels taken off
        hz = 16 * k
        C.add(turned([(6, 0), (6, 24 * k), (hz + 4 * k, 24 * k), (hz + 6 * k, 20 * k), (hz + 9 * k, 20 * k), (hz + 9 * k, 0)], 44, mat, "z", .5), "ground")
        for j in (0, 126, -126):
            q = box_trail([(18 * k, hz), (L * .5, hz * .9), (L, 7)], [(12 * k, 13 * k), (11 * k, 11 * k), (9 * k, 7 * k)], mat, nails, 2) + turned([(0, 0), (0, 12 * k), (2, 12.5 * k), (3.4, 9 * k), (6, 4 * k), (hz, 3.4 * k), (hz, 0)], 28, mat, "z", .2).move(L - 4 * k, 0, 0)
            C.add(q.rot("z", j), "ground")
        zb = hz + 9 * k
    elif trail == "pedestal":
        h = base or axis - 34 * k
        C.add(pedestal(h, 92 * k, 46 * k, mat))
        zb = h
        C.add(turned([(h - .5, 0), (h - .5, gh + tb + 5 * k), (h + 3 * k, gh + tb + 5 * k), (h + 3 * k, 0)], 44, mat, "z", .4).move(x - 3 * k, 0, 0))
    elif trail == "tripod":
        h = base or axis - 16 * k
        C.add(tripod(h, L, 3, 3.0 * k, mat, True))
        zb = h
    else:                                                       # bed
        h, lb, wb = base or 42 * k, L, g + 2 * tb + 34 * k
        for z0, z1, ll, ww in ((0, h * .55, lb, wb), (h * .55, h, lb * .8, wb * .86)):
            C.add(box(ll, ww, z1 - z0, mat, 1.2).move(-lb * .06, 0, (z0 + z1) / 2))
            for s in (1, -1):
                for z in (z0 + 3.5, z1 - 3.5):
                    C.add(studs(along([(-lb * .06 - ll / 2 + 4, s * ww / 2, z), (-lb * .06 + ll / 2 - 4, s * ww / 2, z)], nails), (0, s, 0), 2.6, "dome", mat))
                    C.add(studs(along([(-lb * .06 + s * ll / 2, -ww / 2 + 4, z), (-lb * .06 + s * ll / 2, ww / 2 - 4, z)], nails), (s, 0, 0), 2.6, "dome", mat))
                for q in np.linspace(-.42, .42, 5):
                    C.add(plate([(0, z0 + 1), (5 * k, z0 + 1), (1.5 * k, z1 - 2), (0, z1 - 2)], 2.2, mat, plane="yz", bevel=.3).scale((1, s, 1)).move(-lb * .06 + q * ll, s * ww / 2, 0))
        zb = h
        C.add(turned([(h - .5, 0), (h - .5, wb * .44), (h + 3 * k, wb * .44), (h + 3 * k, wb * .38), (h + 5 * k, wb * .38), (h + 5 * k, 0)], 64, mat, "z", .4).move(x - 3 * k, 0, 0))
        zb = h + 5 * k
    # ---- the two brackets that carry the gun
    foot = max(40 * k, min(80 * k, (axis - zb) * .95)) if axis - zb > 20 * k else 26 * k
    deep = max([zb + (3 if trail in ("bed", "pedestal", "three") else -14 * k) - float(q[2]) for q in B0 if abs(q[0] - x) < (L * .4 if trail == "bed" else 24 * k)] or [0])
    if deep > 1:
        print("WARNING modern_carriage: the breech reaches %.0f cm into the carriage when it recoils: raise axis, or lower elev" % deep)
    C.add(brackets(C.trun, (x - 4 * k, zb), g, tb * (1.3 if axis - zb > 45 * k else 1), foot, mat, 6.6 * k + max(0, axis - zb - 40) * .04, holes=1 if axis - zb > 30 else 0))
    C.add(turned([(-gh - tb, 2.6 * k), (gh + tb, 2.6 * k)], 18, mat, "y").move(x - 4 * k - foot * .36, 0, zb + 3.6 * k))
    C.add(join([studs([(x - 4 * k + j * foot, s * (gh + tb + .8), zb + 2.6) for j in (-.36, -.12, .12, .36)], (0, s, 0), 2.2 * k, "hex", mat) + beam((x - 4 * k - foot / 2, s * (gh + tb + 1.6 * k), zb + .8), (x - 4 * k + foot / 2, s * (gh + tb + 1.6 * k), zb + .8), 4.4 * k, 1.6, mat, .3) for s in (1, -1)]))
    low = float(np.min((join(b.fixed or [b.tube]).v)[:, 2])) - tz
    if arc_ and trail not in ("tripod",):                       # toothed arcs under the cradle
        r = max(-low + 5 * k, min(axis - zb - 1, 40 * k))
        for s in (1, -1):
            b.fix(gear(r, 2.6 * k, 196, 276, 2.2 * k ** .5, 1.4, 4.5 * k, mat).move(tx, s * gh * .55, tz))
    # ---- laying gear
    ys = gh + tb + 2
    wx = (-15 * k, -29 * k)
    for i in range(cranks):
        s = 1 if i < 2 else -1
        q = V(x + wx[i % 2] - 4 * k, s * ys, max(zb + 9 * k, axis - (12 if i % 2 == 0 else 27) * k))
        o = V(0, s * (8 * k + 5 * (i % 2)), 0)
        C.add(box(9 * k, 8 * k, 9 * k, mat, .8).move(q + V(0, s * 3 * k, 0))).add(studs([q + V(a_ * 3 * k, s * 7 * k, c_ * 3 * k) for a_ in (-1, 1) for c_ in (-1, 1)], (0, s, 0), 1.5 * k, "hex", mat))
        C.add(beam(q + V(foot * .1, 0, 0), q + V(foot * .35, 0, 0), 5 * k, 5 * k, mat, .4))
        C.add(rod([q + V(0, s * 5 * k, 0), q + V(0, s * 7 * k, 0) + o], 1.3 * k ** .5, S))
        C.add(handwheel((22 + 4 * (i % 2)) * k ** .5, 4, 2.0 * k ** .5, mat).rot("z", 90 * s).move(q + V(0, s * 7 * k, 0) + o))
    if sight_:
        q = V(x - 5 * k, ys + 8 * k, axis + 4 * k)
        C.add(beam((x - 5 * k, gh, axis + 2 * k), (x - 5 * k, ys + 10 * k, axis + 2 * k), 5 * k, 5 * k, mat, .5) if axis - zb > 14 * k else beam((x - 5 * k, ys, axis), (x - 5 * k, ys + 10 * k, axis), 5 * k, 5 * k, mat, .5))
        C.add(sight(sight_).scale(max(.75, min(1.15, k ** .5))).move(q))
    if equil:
        for s in (1, -1):
            if equil == "front":
                e = at((tx + 62 * k, s * gh * .72, tz + low * .72))
                C.add(strut((x + 12 * k, s * gh * .8, zb + 3 * k), e, 2.2 * k, mat, True, 4.6 * k))
            else:
                y = gh + tb + 9 * k
                C.add(strut((x + 8 * k, s * y, zb + 2 * k), (x + 16 * k, s * y, axis + 46 * k), 2.4 * k, mat, True, 5.2 * k))
                C.add(rod([(x + 16 * k, s * y, axis + 46 * k), tuple(at((tx + 34 * k, s * gh, tz)))], 2.0 * k, mat, 12))
    if jack and zw:
        r = 15 * k
        C.add(turned([(0, 0), (0, r * 1.5), (2.5, r * 1.55), (4, r * 1.2), (6, r * .5), (zw * .45, r * .40), (zw * .45, r * .52), (zw - 4 * k, r * .52), (zw - 4 * k, 0)], 34, mat, "z", .3).move(0, 0, 0))
        C.add(join([plate([(r * .4, 3), (r * 1.35, 3), (r * .4, zw * .4)], 1.6, mat, bevel=.2).rot("z", a_) for a_ in (45, 135, 225, 315)]))
    # ---- shield
    if shield_:
        o = dict(shield_) if isinstance(shield_, dict) else dict(kind=shield_)
        kind = o.pop("kind", "flat")
        xs = o.pop("x", max(x + 14 * k, zw * .28))
        lean = o.pop("lean", {"low": 24}.get(kind, 10))
        w = o.pop("w", min(wi - 3, 95 * k) if wi < 1e8 else 60 * k)
        z0, z1 = o.pop("z0", zw + 5 * k if zw else zb + 6 * k), o.pop("z1", axis + 44 * k)
        hw = o.pop("hw", max(width_at(b, tx + (xs - x) - 12, tx + (xs - x) + 24) + 2.4, 7 * k))
        zc = o.pop("zc", max(z0 + 5, axis - 24 * k))
        hood = o.pop("hood", None)
        over = o.pop("over", (track / 2 - wi) * 1.15 if wi < 1e8 else 0)
        n = o.pop("nails", nails)
        holes = list(o.pop("holes", [hole("rect", (hw + w) / 2 * .98, axis + 20 * k, 13 * k ** .5, 7 * k ** .5)]))
        O_ = np.array(shield_outline("flat" if kind == "small" else kind, w, z0, z1, hw, zc, zw * 2 + 3, over, hood))
        edge = lambda y: [lerp(a_[1], c_[1], (y - a_[0]) / (c_[0] - a_[0])) for a_, c_ in zip(O_, np.roll(O_, -1, 0)) if min(a_[0], c_[0]) <= y <= max(a_[0], c_[0]) and abs(a_[0] - c_[0]) > .2]
        rib = lambda y: ((y, min(edge(y)) + 3), (y, max(edge(y)) - 4))
        ribs = list(o.pop("ribs", [tuple((s * q[0], q[1]) for q in rib(y)) for y in (hw + 6 * k, w - 7 * k) for s in (1, -1)] if w - hw > 20 * k else []))
        if kind == "small":
            P = tidy([(hw + 1, zc), (w, zc + 6 * k), (w, z1 - 12 * k), (w - 10 * k, z1), (hw + 1, z1)], 1.0)
            q = shield(P, holes, 0, 0, .8, mat, nails=n, both=False, ribs=[r_ for r_ in ribs if r_[0][0] > 0 and r_[0][1] >= zc], **o)
            q = q.both().rot("y", -lean, (0, 0, zc)).move(xs, 0, 0)
        else:
            q = shield(shield_outline(kind, w, z0, z1, hw, zc, zw * 2 + 3, over, hood), holes + ([rrect(hw * 2, hood - zc, 3, 4) + (0, (hood + zc) / 2)] if hood else []), xs, lean, o.pop("t", .8), mat, nails=n, ribs=ribs, **o)
        C.add(q)
        zs = z1 - 14 * k
        fx = lambda z: xs - (z - (z0 if kind != "small" else zc)) * math.tan(math.radians(lean)) - 2.4
        for s in (1, -1):                                       # stays that hold it
            y = hw + 6 * k
            C.add(strut((fx(zs), s * y, zs), (x - 14 * k, s * (gh + tb + 1), zb + 8 * k), 1.3 * k, mat))
            if kind == "small":
                C.add(strut((fx(zc + 12 * k), s * y, zc + 12 * k), (x + foot * .16, s * (gh + tb + 1), lerp(zb, axis, .45)), 1.6 * k, mat))
            elif zw:
                C.add(strut((fx(max(z0, zc) + 6 * k), s * (w * .82), max(z0, zc) + 6 * k), (2, s * min(w * .82, wi - 4), zw + 2 * k), 1.3 * k, mat))
        if apron and zw:
            C.add(shield([(0, zw * .42), (w * .8, zw * .42), (w * .92, zw * .42 + 8), (w * .92, z0 - 2), (0, z0 - 2)], x=xs - 8, lean=-13, mat=mat, nails=n))
            C.add(join([turned([(y - 4, 1.3), (y + 4, 1.3)], 10, mat, "y", caps=True).move(xs - .5, 0, z0 - 1) for y in (-w * .7, -w * .25, w * .25, w * .7)]))
    # ---- trail end, seats, tools
    if trail in ("box", "open", "pole"):
        (xe, ze), we, he = top_of(.985)
        we = 11 * k if trail == "open" else we
        C.add(spade(*sp, mat, 3, 14).move(xe + 8 * k, 0, ze - 1)).add(towing_eye((xe - 1, 0, ze), 7.6, 3.0, 9 * k, mat))
        for f in (.90, .62) if trail != "pole" else (.90,):
            (xh, zh), wh, hh = top_of(f)
            if trail == "open":
                wh = wh if f < .7 else 19 * k
            for s in (1, -1):
                C.add(tube(path([(xh + 9 * k, s * (wh / 2 - 1), zh + 1), (xh + 8 * k, s * (wh / 2 + 5 * k), zh + 2), (xh - 8 * k, s * (wh / 2 + 5 * k), zh + .5), (xh - 9 * k, s * (wh / 2 - 1), zh - 1)], 14), 1.0, 8, iron))
        (xh, zh), wh, hh = top_of(.88)
        C.add(tube(path([(xh, 4 * k, zh + hh * .5 + 1), (xh - 26 * k, 4 * k, zh + hh * .5 + 6 * k), (xh - 58 * k, 4 * k, zh + hh * .5 + 21 * k)], 18), np.linspace(1.9, 1.5, 18) * k ** .5, 12, "ash dirt=.4") + turned([(-3, 1.6 * k), (-3, 2.6 * k), (3, 2.6 * k), (3, 1.6 * k)], 14, iron, "x", .2).move(xh - 5 * k, 4 * k, zh + hh * .5 + 1.6 * k))
        for i in range(seats):
            s = 1 if i == 0 else -1
            xq = min(x - 34 * k, float(U[:, 0].min()) + 26 * k)
            (_, zh), wh, hh = top_of(min(.6, max(.1, -xq / L)))
            C.add(seat(30, (13 * k, -s * (13 * k), -14 * k), mat).move(xq, s * (max(wh / 2, yb) + 13 * k), max(zh + hh * .5 + 12 * k, 44)))
        if tools:
            T_ = tools if isinstance(tools, (list, tuple)) else [sponge(L * .62, min(b.cal, 9), d=2.6)]
            for i, p in enumerate(T_):
                s = -1 if i % 2 == 0 else 1
                (xa, za), wa, ha = top_of(.30)
                (xc, zc_), wc, hc = top_of(.86 if trail != "open" else .66)
                y = max(wa, wc) / 2 + 4
                a_, e = V(xc, s * (wc / 2 + 4), zc_ + hc * .1), V(xa, s * (wa / 2 + 4), za + ha * .1)
                C.add(p.move(-p.size()[0][0], 0, 0).aim(a_, e))
                for f in (.16, .74):
                    m = lerp(a_, a_ + (e - a_) / np.linalg.norm(e - a_) * (p.size()[1][0] - p.size()[0][0]), f)
                    C.add(hoop(m, e - a_, 4, 4, 3, .5, iron, 1.4) + beam(m, m - V(0, s * 4, .6), 2.6, 1.2, iron, .1))
    elif trail == "split" and seats:
        xq = min(x - 40 * k, -zw * .72 - 17)
        f = min(.9, (-xq - 12 * k) / L)
        q = V(xq, yh + math.tan(math.radians(spread)) * (-xq - cd * .34) + 1, max(zw + 13 * k, 42))
        for s in (1, -1)[:seats]:
            C.add(seat(29, (10 * k, 0, -q[2] + zw - (zw - end) * f * .85 + 6 * k), mat).move(q * (1, s, 1)))
    elif seats and trail in ("three", "pedestal", "bed"):
        q = V(x - 34 * k, gh + tb + 22 * k, max(zb + 2 * k, 40))
        C.add(seat(30, (26 * k, -18 * k, -6 * k), mat).move(q))
    if trail == "split" and tools:                              # staves strapped to the legs
        d_, Lt, drop = rot("z", -spread) @ V(-1, 0, 0), L - cd * .3, zw - end + 2
        yl = max(gh + tb + 6 * k, yb + 5 * k)
        on = lambda f: V(-cd * .34, yl, zw) + d_ * Lt * f + V(0, 0, -drop * np.interp(f, [0, .3, .75, 1], [0, .26, .78, 1]) + 7.5 * k * (np.interp(f, [0, .3, .75, 1], [1, .95, .72, .62]) if legs == "box" else .76) + 1.9)
        q = rod([on(f) for f in (.30, .45, .60, .74)], 1.5, "ash dirt=.4", 10) + join([hoop(on(f), d_, 3.4, 3.4, 2.6, .5, iron, 1.3) for f in (.33, .52, .71)])
        C.add(q.both())
    return C


def stencil(text, at, right, up, size=6.0, color="#e4dfd0", font=None, bold=.02):
    """painted letters or a painted Shape on a flat plate"""
    s = (writing(text, font, bold) if isinstance(text, str) else text).fit(size)
    n = np.cross(np.asarray(right, float), np.asarray(up, float))
    return relief(s, on_plane(np.asarray(at, float) + n / np.linalg.norm(n) * .06, right, up), .05, size / 22, "paint %s wear=.4 dirt=.4" % color)


def shell(cal=7.5, L=None, kind="he", case=0.0, body_="paint #4c5240 dirt=.3", band="copper", brass="brass dirt=.3"):
    """round standing on z = 0. kind: he, shrapnel, ap; case: length of the brass cartridge (0: shell alone)"""
    c = cal / 2
    L = L or cal * dict(he=4.2, shrapnel=3.4, ap=3.2)[kind]
    z = case
    nose = dict(he=.46, shrapnel=.34, ap=.42)[kind] * L
    t = np.linspace(0, 1, 10)
    P = [(z, 0), (z, c * .86), (z + L * .08, c)] + [(z + L - nose + nose * k, c * math.sqrt(max(0, 1 - k ** 2.1)) if kind != "he" else c * (1 - k ** 1.8 * .82)) for k in t]
    p = turned(P + ([(z + L, 0)] if P[-1][1] > .01 else []), 28, body_, "z", .06)
    p = p + turned([(z + L * .11, c * .98), (z + L * .115, c * 1.04), (z + L * .165, c * 1.04), (z + L * .17, c * .98)], 28, band, "z", .03)
    if kind != "ap":
        p = p + turned([(z + L * .93, c * .32), (z + L * .93, c * .36), (z + L * 1.01, c * .24), (z + L * 1.03, 0)], 20, brass, "z", .05)
    if case:
        p = p + turned([(0, 0), (0, c * 1.18), (.5, c * 1.18), (.6, c * 1.04), (.9, c * 1.10), (case * .82, c * 1.06), (case * .88, c * 1.0), (case + .3, c * 1.0), (case + .3, c * .9)], 28, brass, "z", .05)
    return p


def case(cal=7.5, L=35.0, brass="brass dirt=.45"):
    """empty cartridge case lying along +X"""
    c = cal / 2
    return turned([(0, 0), (0, c * 1.18), (.5, c * 1.18), (.6, c * 1.04), (.9, c * 1.10), (L * .84, c * 1.06), (L * .9, c), (L, c), (L, c * .93), (1.2, c * .9), (1.2, 0)], 28, brass, "x", .05).move(0, 0, c * 1.18)


def crate(l=70.0, w=34.0, h=26.0, mat="pine #8d7450 dirt=.5", iron=IRON, text=None, open_=False, load=None, boards=3, rope_=True, color="#22211e"):
    """ammunition box of boards with battens and rope handles; load: a Part (a standing or lying shell); an open box is filled with as many copies as fit"""
    t = 1.8
    out = []
    for s in (1, -1):
        for i in range(boards):
            z0, z1 = h * i / boards + .15, h * (i + 1) / boards - .15
            out.append(slab([(l / 2, z1), (-l / 2, z1)], [(l / 2, z0), (-l / 2, z0)], t, mat, .25, 1).move(0, s * (w / 2 - t / 2), 0))
            out.append(slab([(w / 2 - t, z1), (-w / 2 + t, z1)], [(w / 2 - t, z0), (-w / 2 + t, z0)], t, mat, .25, 1).rot("z", 90).move(s * (l / 2 - t / 2 - .6), 0, 0))
        out.append(beam((s * (l / 2 + 1.0), -w / 2 + 1, h * .74), (s * (l / 2 + 1.0), w / 2 - 1, h * .74), 2.6, 5, mat, .3))
        if rope_:
            out.append(rope(path([(s * (l / 2 + 2), -6, h * .74), (s * (l / 2 + 4), -5, h * .60), (s * (l / 2 + 4.6), 0, h * .52), (s * (l / 2 + 4), 5, h * .60), (s * (l / 2 + 2), 6, h * .74)], 40), .8))
        for x in (-l * .3, l * .3):
            out.append(beam((x, s * (w / 2 + .9), .5), (x, s * (w / 2 + .9), h - .5), 6, 1.8, mat, .3, up=(0, 1, 0)))
            out.append(studs([(x, s * (w / 2 + 1.8), h * (i + .5) / boards) for i in range(boards)], (0, s, 0), 1.1, "flat", iron))
    out.append(slab([(l / 2, t), (-l / 2, t)], [(l / 2, 0), (-l / 2, 0)], w - 2 * t, mat, .2, 1))
    if not open_:
        for i in range(2):
            out.append(slab([(l / 2 + .5, h + t), (-l / 2 - .5, h + t)], [(l / 2 + .5, h), (-l / 2 - .5, h)], w / 2 - .2, mat, .25, 1).move(0, (i - .5) * w / 2, 0))
        out += [beam((x, -w / 2, h + t + .8), (x, w / 2, h + t + .8), 6, 1.7, mat, .3) for x in (-l * .3, l * .3)]
    elif load is not None:
        a, b = load.size()
        q = load.move(-(a[0] + b[0]) / 2, -(a[1] + b[1]) / 2, t - a[2])
        i, j = max(1, int((l - 2 * t - 1) / (b[0] - a[0] + .6))), max(1, int((w - 2 * t) / (b[1] - a[1] + .3)))
        out += [q.move((x + .5 - i / 2) * (l - 2 * t - 1) / i, (y + .5 - j / 2) * (w - 2 * t) / j, 0) for x in range(i) for y in range(j)]
    if text:
        a, b = writing(text).bounds()
        k = min(h * .2, (l * .6 - 9) / (b[0] - a[0]))
        out += [stencil(text, (0, s * (w / 2 + .03), h * .5), (-s, 0, 0), (0, 0, 1), k, color) for s in (1, -1)]
    return join(out)


# ================================================================ tools and ammunition (lying along +X or standing on z = 0)
def sponge(L=240.0, cal=12.0, wood="ash", both=True, wool="wool #8a7e68 dirt=.8", d=3.2):
    """sheepskin sponge at the front end, rammer head at the other"""
    rng = np.random.default_rng(3)
    h, r = cal * 2.1, cal * .40
    p = rod([(0, 0, 0), (L * .5, 0, 0), (L, 0, 0)], d / 2, wood, 12)
    s = np.linspace(0, 1, 20)
    f = lambda t: np.minimum(1, np.sqrt(np.maximum(0, 1 - (2 * t - 1) ** 14))) * r
    q = lathe(np.stack([f(s), L - 3 + s * h], 1), 24, wool, "x")
    q.at["cav"] = np.full(len(q.v), .5)
    n = 150                                                     # tufts of wool, close together at the front
    t = np.sqrt(np.linspace(.002, 1, n) * 1.0)
    t = np.where(t > .93, .93 + (t - .93) * 1.0, t)
    a = np.arange(n) * 2.39996
    R = f(.02 + t * .98)
    c = np.stack([L - 3 + h * (.02 + t * .98), np.sin(a) * R, np.cos(a) * R], 1)
    N = np.stack([np.where(t > .9, (t - .9) * 25, 0) - .3 * (t < .1), np.sin(a), np.cos(a)], 1)
    e = r * .36
    u = lathe([(e, -.2 * e), (e * .9, e * .25), (0, e * .62)], 6, wool)
    out = []
    for i in range(n):
        m = np.eye(4)
        g = frame(N[i] + rng.normal(0, .22, 3), rng.normal(0, 1, 3))
        m[:3, :3], m[:3, 3] = np.stack([g[:, 1], g[:, 2], g[:, 0]], 1) * rng.uniform(.75, 1.25), c[i]
        k = u.xf(m)
        k.at["cav"] = np.where(np.arange(len(k.v)) < 6, .6, 0.0)
        out.append(k)
    q = join([q] + out)
    q.at["soot"] = np.full(len(q.v), .40)
    p = p + q
    if both:
        p = p + turned([(-cal * .9, 0), (-cal * .9, cal * .40), (-cal * .75, cal * .44), (-cal * .2, cal * .44), (0, d * .7), (4, d * .55)], 20, wood, "x", .4)
        p = p + turned([(-cal * .22, cal * .43), (-cal * .22, cal * .47), (-cal * .1, cal * .43)], 20, "copper", "x", .1)
    p.v[:, 0] += cal * .9 if both else 0
    return p


def worm(L=240.0, cal=12.0, wood="ash", iron="iron"):
    """double iron spiral on a pole, to draw old cartridges"""
    p = rod([(0, 0, 0), (L * .5, 0, 0), (L, 0, 0)], 1.5, wood, 12) + turned([(L - 8, 1.7), (L - 8, 2.2), (L + 1, 2.0), (L + 3, .8)], 14, iron, "x", .2)
    t = np.linspace(0, 1, 40)
    for a in (0, np.pi):
        p = p + tube(np.stack([L + t * cal * 1.5, np.cos(a + t * 9) * cal * (.12 + .28 * t), np.sin(a + t * 9) * cal * (.12 + .28 * t)], 1), np.linspace(.7, .25, 40), 7, iron)
    return p


def handspike(L=170.0, wood="ash", iron=IRON, shod=True):
    """lever: square foot at the origin, round grip"""
    n = 14
    t = np.linspace(0, 1, n)
    p = sweep(np.stack([t * L, 0 * t, 0 * t], 1), ring(12, 1, k=4), wood, up=(0, 0, 1), scale=np.interp(t, [0, .3, .5, 1], [3.8, 3.4, 2.4, 1.9]))
    p.uv = p.uv[:, ::-1]
    return p + (hoop((8, 0, 0), (1, 0, 0), 7.7, 7.7, 4, .5, iron, 1.4) + body([(-6, .3, -3.6, -2.9, 6), (-5, 3.2, -3.9, -2.4, 6), (6, 3.4, -4.1, -3.4, 6), (14, 3.0, -4.0, -3.5, 6)], 12, iron) if shod else Part(np.zeros((0, 3)), lv=[], fs=[0]))


def bucket(d=26.0, h=24.0, wood="oak", iron=IRON, bail=True, lid=False, water=True, staves=14, tar=False):
    """staved bucket with hoops and bail"""
    r0, r1 = d * .42, d * .5
    out = []
    a = 2 * np.pi / staves
    for i in range(staves):
        t = np.linspace(-a / 2 + .012, a / 2 - .012, 4) + a * i
        R = lambda z, o: lerp(r0, r1, z / h) - o
        P = [np.concatenate([np.stack([np.cos(t) * R(z, 0), np.sin(t) * R(z, 0), 0 * t + z], 1), np.stack([np.cos(t[::-1]) * R(z, 1.6), np.sin(t[::-1]) * R(z, 1.6), 0 * t + z], 1)]) for z in (0, h * .5, h)]
        p = grid(P, wrap=True, mat=wood, caps=True)
        p.uv = p.uv[:, ::-1]
        out.append(p)
    out.append(cyl(r0 - 1, 1.6, 24, wood).move(0, 0, 1.5))
    for z in (h * .14, h * .52, h * .9):
        r = lerp(r0, r1, z / h)
        out.append(turned([(z - 1.4, r - .1), (z - 1.4, r + .35), (z + 1.4, r + .45), (z + 1.4, r)], 36, iron, "z", .1))
    if water and not lid:
        out.append(cyl(lerp(r0, r1, .8) - 1.4, .2, 24, "plain #16130f rough=.08 coat=1 bumpy=.03").move(0, 0, h * .78))
    if lid:
        out.append(turned([(h, 0), (h, r1 + .5), (h + 1.8, r1 + .5), (h + 1.8, 0)], 32, wood, "z", .3) + ringbolt((0, 0, h + 1.8), (0, 0, 1), 6, 1.0, iron, (1, 0, 0)))
    if bail:
        t = np.linspace(-1, 1, 21)
        out.append(tube(np.stack([0 * t + (1 - t * t) * r1 * .35, t * (r1 + .6), h * .93 + (1 - np.abs(t) ** 2.4) * h * .62], 1), .55, 8, iron))
        out.append(join([studs([(0, s * (r1 + .2), h * .92)], (0, s, 0), 4, "flat", iron) for s in (1, -1)]))
    p = join(out)
    return dab(p, "soot", lambda v: .5) if tar else p


def linstock(L=95.0, wood="ash", iron="iron"):
    """slow match wound round a forked staff, standing"""
    p = rod([(0, 0, 0), (0, 0, L * .5), (0, 0, L)], 1.5, wood, 10) + turned([(-9, 0), (-1, 1.0), (4, 1.8), (6, 1.6)], 10, iron, "z", .1)
    for s in (1, -1):
        p = p + tube(path([(0, 0, L - 2), (0, s * 5, L + 4), (0, s * 7, L + 11), (0, s * 4, L + 15)], 14), np.linspace(1, .5, 14), 8, iron)
    t = np.linspace(0, 1, 70)
    q = cord(np.stack([np.cos(t * 44) * 2.0, np.sin(t * 44) * 2.0, L * (.55 + .4 * t)], 1), .8, "rope #b5a47c")
    return p + q + cord(path([(1.8, 0, L * .95), (3, 3, L + 3), (1, 5, L + 11), (0, 5.5, L + 17)], 40), .75, "rope #6b5f48") + ball(1.0, "fire", 8).move(0, 5.5, L + 17)


def shot_pile(cal=12.0, n=4, mat="castiron", kind="square", seed=0):
    """pyramid of balls; n along the foot; kind: square, triangle, row"""
    r = cal * .485
    b = ball(r, mat, 18)
    out = []
    if kind == "row":
        P = [((i - (n - 1) / 2) * 2 * r, 0, r) for i in range(n)]
    elif kind == "square":
        P = [((i - (k - 1) / 2) * 2 * r, (j - (k - 1) / 2) * 2 * r, r + (n - k) * r * 1.4142) for k in range(n, 0, -1) for i in range(k) for j in range(k)]
    else:
        P = [((i + j / 2 - (k - 1) / 2 + 0 * k) * 2 * r - (k - 1) * r * .5 + (0), (j - (k - 1) / 3) * r * 1.732, r + (n - k) * r * 1.633) for k in range(n, 0, -1) for j in range(k) for i in range(k - j)]
        P = [(x + (kk - 1) * r * .5, y, z) for (x, y, z), kk in zip(P, [k for k in range(n, 0, -1) for j in range(k) for i in range(k - j)])]
    rng = np.random.default_rng(seed)
    for p in P:
        out.append(b.rot("x", rng.random() * 360).rot("z", rng.random() * 360).move(p))
    return join(out)


def stone_ball(d=60.0, mat="stone #a59a86", seed=0, rough=.012, seg=40):
    """hand-dressed stone shot standing on z = 0"""
    p = ball(d / 2, mat, seg)
    rng = np.random.default_rng(seed)
    n = p.v / np.maximum(np.linalg.norm(p.v, axis=1, keepdims=True), 1e-9)
    F = rng.normal(0, 1, (46, 3))                               # flats left by the chisel
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    h = np.max(n @ F.T, axis=1)
    W = sum(np.sin(n @ rng.normal(0, k, 3) + rng.random() * 6) for k in (3, 6, 11, 19)) / 4
    p.v = n * (d / 2 * (1 - rough * (1 - h) * 14 + rough * W * .8))[:, None]
    return p.move(0, 0, d / 2 * .985)


# ================================================================ earthworks and shelter, standing on z = 0
EARTH = "earth #6f5c42"


def gabion(d=55.0, h=78.0, seed=0, fill=EARTH, mat="wood #8c7350 rough=.8 dirt=.5"):
    """basket of woven twigs filled with earth, standing on z = 0: breastworks of siege batteries"""
    rng = np.random.default_rng(seed)
    n, R = 14, d / 2
    m = int(h / 3.4)
    a = np.linspace(0, 2 * np.pi, n * 4, endpoint=False)
    P = []
    for i in range(m):
        for f, o in ((.12, -.5), (.5, .55), (.88, -.5)):
            z = (i + f) / m * h * .93
            r = R * (1 + .05 * math.sin(math.pi * z / h)) + 1.25 * np.sin(a * n / 2 + math.pi * (i % 2)) + o * 1.1 + .25 * np.sin(a * 5 + i * 2.1)
            P.append(np.stack([np.cos(a) * r, np.sin(a) * r, z + .5 * np.sin(a * 2 + i * .7)], 1))
    p = grid(P, wrap=True, mat=mat)
    out = [p]
    for k in range(n):
        t = 2 * np.pi * (k + .5) / n
        e = h * rng.uniform(1.0, 1.10)
        r = R * 1.0
        out.append(tube([(math.cos(t) * r, math.sin(t) * r, 0), (math.cos(t) * r, math.sin(t) * r, h * .9), (math.cos(t) * r * .99, math.sin(t) * r * .99, e)], [1.5, 1.4, .7], 7, mat))
    if fill:
        q = grid([np.stack([np.cos(a) * R * f, np.sin(a) * R * f, h * .84 + (1 - f ** 2) * d * .16 + rng.normal(0, .8, len(a))], 1) for f in (.98, .8, .55, .3, .05)], wrap=True, mat=fill)
        out.append(q)
    return join(out)


def fascine(L=180.0, d=24.0, seed=0, mat="wood #7d6646 rough=.85 dirt=.5"):
    """bundle of long twigs lying along +X"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(24):
        r, t = d * .5 * math.sqrt((i + .5) / 24), i * 2.4
        y, z = math.cos(t) * r, math.sin(t) * r + d / 2 + 1
        a = np.linspace(-rng.uniform(0, 9), L + rng.uniform(0, 9), 6)
        out.append(tube(np.stack([a, y + rng.normal(0, .6, 6), z + rng.normal(0, .6, 6)], 1), np.linspace(1.9, 1.2, 6) if i % 2 else np.linspace(1.3, 1.9, 6), 6, mat))
    for f in (.12, .5, .88):
        t = np.linspace(0, 2 * np.pi, 25)
        out.append(tube(np.stack([L * f + 0 * t, np.cos(t) * (d * .5 + 1.6), np.sin(t) * (d * .5 + 1.6) + d / 2 + 1], 1), .9, 6, "rope"))
    return join(out)


def sandbag(l=52.0, w=28.0, h=15.0, seed=0, mat="sack #8b7a58 dirt=.6"):
    """one filled sack lying along X on z = 0"""
    rng = np.random.default_rng(seed)
    n = 20
    t = np.linspace(-1, 1, 13)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    f = (1 - np.abs(t) ** 3.4) ** .42
    P = []
    for x, k in zip(t, f):
        y = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8 * w / 2 * max(k, .42 if abs(x) > .98 else k)
        z = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * h / 2 * max(k, .05)
        u = 1 + .05 * np.sin(a * 3 + x * 4 + seed) + .035 * np.sin(a * 5 - x * 7 + seed * 2)
        P.append(np.stack([np.full(n, x * l / 2), y * u, z * u + h / 2 - (1 - abs(x)) * .6], 1))
    p = grid(P, wrap=True, mat=mat, caps=True)
    p.v += rng.normal(0, .18, p.v.shape)
    p.v[:, 2] = np.maximum(p.v[:, 2], .1)
    return p


def sandbags(n=5, rows=4, l=50.0, w=28.0, h=14.0, bend=0.0, gap=None, seed=0, mat=None, thick=1):
    """wall of sandbags along Y, its middle at the origin, front to +X. n bags long; bend: radius of a curved wall round (-bend, 0); gap: (from y, to y, from row): an opening; thick: bags one behind the other"""
    rng = np.random.default_rng(seed)
    kinds = [sandbag(l * 1.04, w, h * 1.12, k, mat or "sack #8b7a58 dirt=.6") for k in range(5)]
    out = []
    for r in range(rows):
        for d in range(thick):
            for i in range(n + r % 2):
                y = (i - (n - 1 + r % 2) / 2) * l
                if gap and gap[0] < y < gap[1] and r >= gap[2]:
                    continue
                q = kinds[rng.integers(5)].rot("z", 90 + rng.normal(0, 3)).rot("x", rng.normal(0, 1.5)).move(-r * w * .07 - d * w * .95 + rng.normal(0, .8), 0, r * h * .93)
                if bend:
                    t = math.degrees(y / bend)
                    q = q.rot("z", t, (-bend, 0, 0))
                else:
                    q = q.move(0, y, 0)
                out.append(q)
    return join(out)


def parapet(l=520.0, h=95.0, d=150.0, gap=62.0, sill=48.0, seed=0, mat=EARTH, splay=1.7):
    """bank of rammed earth along Y with an embrasure for the gun: inner foot at x = 0, slopes down to +X. gap: width of the opening at the inner side, sill: its height, splay: how much wider it is outside"""
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(np.concatenate([[0, .5], np.linspace(3, d * 2.1, 44)]), np.linspace(-l / 2, l / 2, 90), indexing="ij")
    f = np.interp(X, [0, .5, 14, d * .62, d * 2.1], [0, .55, 1, 1, 0])
    g = np.interp(X, [0, d], [gap, gap * splay]) / 2
    o = np.clip((np.abs(Y) - g) / 13, 0, 1)
    top = np.where(f * h > sill, lerp(np.minimum(sill, f * h), f * h, o * o * (3 - 2 * o)), f * h)
    e = np.clip((l / 2 - np.abs(Y)) / (h * .9), 0, 1)
    Z = top * e ** .7
    for k, amp in ((.021, 3.2), (.05, 1.6), (.12, .8), (.27, .5)):
        a, b_ = rng.uniform(0, 6, 2)
        Z = Z + amp * np.sin(X * k * 1.3 + a + np.sin(Y * k * .7)) * np.sin(Y * k + b_) * np.clip(Z / 20, 0, 1)
    Z = Z + rng.normal(0, .35, Z.shape) * (Z > 2)
    return grid(np.stack([X, Y, np.maximum(Z, -.5)], -1), mat=mat, flip=False)


def palisade(l=320.0, h=240.0, d=15.0, seed=0, mat="wood #6f5a41 rough=.85 dirt=.5", gap=None):
    """wall of upright pointed logs along Y at x = 0, tied by a rail behind. gap: (from y, to y): left out"""
    rng = np.random.default_rng(seed)
    out, y = [], -l / 2
    while y < l / 2:
        r = d / 2 * rng.uniform(.8, 1.12)
        y += r
        if not (gap and gap[0] < y < gap[1]):
            e = h * rng.uniform(.93, 1.05)
            q = rod([(0, 0, 0), (rng.normal(0, 1.2), 0, e * .5), (0, 0, e - r * 2.4), (0, 0, e - r * 2.2), (rng.normal(0, .5), 0, e)], r * np.array([1.05, 1, .96, .93, .08]), mat, 10)
            out.append(q.rot("z", rng.uniform(0, 90)).move(rng.normal(0, 1.0), y, 0))
        y += r * .98
    for z in (h * .28, h * .74):
        for a, b_ in ([(-l / 2, l / 2)] if not gap else [(-l / 2, gap[0]), (gap[1], l / 2)]):
            out.append(rod([(-d * .85, a, z), (-d * .85, (a + b_) / 2, z + 1), (-d * .85, b_, z)], d * .36, mat, 10))
    return join(out)


def floor(l=300.0, w=220.0, t=5.0, plank=26.0, mat=AGED, across=True, nails=True, seed=0):
    """platform of planks lying on z = 0 round the origin (batteries, ramparts)"""
    rng = np.random.default_rng(seed)
    out = []
    n = max(2, round(l / plank))
    for i in range(n):
        x, e = -l / 2 + l * (i + .5) / n, rng.uniform(-3, 3)
        q = beam((x, -w / 2 + e, t * .5 + 3), (x, w / 2 + e, t * .5 + 3), l / n - .7, t, mat, .5)
        out.append(q)
        if nails:
            out.append(studs([(x + j * l / n * .26, k * (w / 2 - 12), t + 3) for j in (-1, 1) for k in (-1, 1)], (0, 0, 1), 1.8, "rose", IRON))
    out += [beam((-l / 2 + 2, k * (w / 2 - 12), 1.8), (l / 2 - 2, k * (w / 2 - 12), 1.8), 12, 3.6, mat, .4) for k in (-1, 0, 1)]
    p = join(out)
    return p if across else p.rot("z", 90)


# ================================================================ rigs: the finished gun in units on the game's skeleton
def dressed(p, mud, earth, z0=48.0, scale=1.0):
    """last step for every part: mud from below, materials that can show mud and soot, centimetres -> units"""
    p = p.copy()
    low = np.clip((z0 - p.v[:, 2]) / z0, 0, 1) ** 1.4
    p.at["mud"] = np.maximum(p.at.get("mud", 0), low * .75) * mud * 1.35
    p.mats = [m if m.split()[0] in ("fire", "light", "glass", "picture") or "|" in m else weathered(m, earth) for m in p.mats]
    q = units(p)
    return q.scale(scale) if scale != 1 else q


def ry(deg):
    return rot("y", deg)


def field_gun(name, b, C, elev=3.0, play=.25, mud=.4, earth="#6b5a44", scale=1.0, show=None):
    """Figure on the rig FieldCannon_A. b: Barrel, C: Carriage. elev: elevation in idle in degrees; play: how much of the game's strong nodding the barrel takes (0-1).
    Bones: main (all, rolls back in the attack), stand (trail, lifted 20 degrees in the run), cannon (barrel), leftWheel, rightWheel"""
    T, zw = V(C.trun[0], 0, C.trun[1]), C.wheels[0][1][2]
    A = V(C.wheels[0][1][0], 0, zw)
    I, U = np.eye(3), ry(-15)                                   # the idle pose turns the bone 15 degrees up
    M = np.linalg.inv(play * U + (1 - play) * I)
    back = lambda v, P: (v - play * (P - U @ P)) @ M.T          # where a point must rest to be at v in idle
    run = lambda v, P: play * (P + ry(36.5) @ (v - P)) + (1 - play) * (A + ry(21) @ (v - A))
    goal = A + ry(21) @ (T - A)
    err = lambda P: (run(back(T, P), P) - goal)[[0, 2]]
    J = np.stack([err(T + V(1, 0, 0)) - err(T), err(T + V(0, 0, 1)) - err(T)], 1)
    d = np.linalg.solve(J, -err(T))
    P = T + V(d[0], 0, d[1])
    k = CM * scale
    f = Figure(name, "FieldCannon_A", place={"main": A * k, "stand": A * k, "cannon": P * k, "leftWheel": V(*C.wheels[0][1]) * k, "rightWheel": V(C.wheels[0][1][0], -C.wheels[0][1][1], zw) * k})
    top = b.part().rot("y", -elev).move(T)
    if C.mount:
        m = join(C.mount)
        lever = T[0] - float((m.size()[0][0] + m.size()[1][0]) / 2)
        top = top + m.move(0, 0, -lever * math.sin(math.radians(elev)))
    q = dressed(top, mud * .5, earth, scale=1)
    q.v = back(q.v / CM, P) * k
    f.add(q.skin({"cannon": play, "stand": 1 - play}), "barrel")
    f.add(dressed(join(C.body), mud, earth, scale=scale), "carriage", "stand")
    w = C.wheels[0][0]
    f.add(dressed(w.move(*C.wheels[0][1]), mud, earth, 1, scale), "wheel_left", "leftWheel")
    f.add(dressed(w.move(*C.wheels[0][1]).mirror("y"), mud, earth, 1, scale), "wheel_right", "rightWheel")
    if C.ground:
        f.add(dressed(join(C.ground), mud, earth, 20, scale), "ground", "Root")
    f.show = dict(ground="grass", anim="FieldCannon_IdlePoseA", **(show or {}))
    return f


def bombard(name, b, C, mud=.4, earth="#6b5a44", scale=1.0, shift=0.0, show=None):
    """Figure on the rig BombardCannon. C: bed(), truck_carriage(), mortar_bed() or field_carriage(). shift: moves everything forwards (cm), so that the crew has room behind a long gun.
    Bones: Main (all but wheels, recoils), WheelsFront, WheelsRear (axle 0 and 1), Root (ground parts), FX_Cannon at the muzzle"""
    e = getattr(C, "elev", 0.0)
    k = CM * scale
    S = V(shift, 0, 0)
    T = V(C.trun[0], 0, C.trun[1]) + S
    bones = {0: "WheelsFront", 1: "WheelsRear"}
    place = {"FX_Cannon": (T + ry(-e) @ V(b.L - b.trun[0], 0, -b.trun[1])) * k}
    for w, at, both, ax in C.wheels:
        if ax in bones:
            place[bones[ax]] = (V(at[0], 0, at[2]) + S) * k
    f = Figure(name, "BombardCannon", place=place)
    top = b.part().rot("y", -e).move(T)
    if C.mount:
        top = top + join(C.mount).move(S)
    f.add(dressed(top, mud * .5, earth, scale=scale), "barrel", "Main")
    f.add(dressed(join(C.body).move(S), mud, earth, scale=scale), "carriage", "Main")
    for w, at, both, ax in C.wheels:
        q = w.move(V(*at) + S)
        f.add(dressed(q.both() if both else q, mud, earth, 1, scale), "wheels_%d" % ax, bones.get(ax, "Main"))
    if C.ground:
        f.add(dressed(join(C.ground).move(S), mud, earth, 20, scale), "ground", "Root")
    f.show = dict(ground="dry", anim="BombardCannon_IdleA", **(show or {}))
    return f


def turn_bone(f, name, deg, about):
    """turns the rest direction of a bone and all its children round the Y axis at the point about; the game's movements (recoil, breech) follow the new direction"""
    sk = dict(f.sk)
    W, P, N = sk["world"].copy(), sk["parent"], f.names
    k = N.index(name)
    kids = {k}
    for i in range(len(N)):
        if P[i] in kids:
            kids.add(i)
    M = np.eye(4)
    M[:3, :3] = ry(deg)
    M[:3, 3] = np.asarray(about, float) - M[:3, :3] @ np.asarray(about, float)
    for i in kids:
        W[i] = M @ W[i]
    sk["world"] = W
    f.sk = sk
    return f


def modern_gun(name, b, C, elev=None, mud=.35, earth="#6b5a44", scale=1.0, show=None):
    """Figure on the rig ArtilleryA. b: rifle() with breech, brake, cradle; C: Carriage. elev: elevation in rest (None: C.elev or 12; the skeleton's own is 33 degrees, any other is made by turning its bone).
    Bones: Artillery_Body (carriage, shield, cradle), Artillery_Barrel (tube and breech, recoils 43 cm along itself), Artillery_Hatch (swinging breech block), wheels on Left/RightWheelRotate,
    Root (C.ground); Artillery_Lever carries nothing"""
    k = CM * scale
    elev = getattr(C, "elev", 12.0) if elev is None else elev
    T = V(C.trun[0], 0, C.trun[1])
    R = ry(-elev)
    at = lambda q: (T + R @ (np.asarray(q, float) - V(b.trun[0], 0, b.trun[1]))) * k
    w, (x, y, z), both, _ = C.wheels[0] if C.wheels else (None, (0, 60, 40), True, 0)
    hinge = b.hinge if b.hinge is not None else V(0, 0, 0)
    f = Figure(name, "ArtilleryA", place={"Artillery_Body": V(x, 0, z) * k, "Artillery_Barrel": at((b.trun[0], 0, 0)), "Artillery_Hatch": at(hinge), "Artillery_HatchLever": at(hinge),
                                          "Artillery_LeftWheelRotate": V(x, y, z) * k, "Artillery_RightWheelRotate": V(x, -y, z) * k, "Artillery_LeftWheelGround": V(x, y, 0) * k, "Artillery_RightWheelGround": V(x, -y, 0) * k})
    turn_bone(f, "Artillery_Barrel", 33.2 - elev, at((b.trun[0], 0, 0)))
    up = lambda L: join(L).move(-b.trun[0], 0, -b.trun[1]).rot("y", -elev).move(T)
    f.add(dressed(up(b.parts), mud * .4, earth, scale=scale), "barrel", "Artillery_Barrel")
    if b.fixed:
        f.add(dressed(up(b.fixed), mud * .5, earth, scale=scale), "cradle", "Artillery_Body")
    if b.extra.get("hatch"):
        f.add(dressed(up(b.extra["hatch"]), mud * .4, earth, scale=scale), "breech", "Artillery_Hatch")
    f.add(dressed(join(C.body + C.mount), mud, earth, scale=scale), "carriage", "Artillery_Body")
    for i, (w, p, both, ax) in enumerate(C.wheels):
        q = w.move(*p)
        if ax == 0:
            f.add(dressed(q, mud, earth, 1, scale), "wheel_left", "Artillery_LeftWheelRotate")
            f.add(dressed(q.mirror("y"), mud, earth, 1, scale), "wheel_right", "Artillery_RightWheelRotate")
        else:
            f.add(dressed(q.both() if both else q, mud, earth, 1, scale), "wheels_%d" % ax, "Artillery_Body")
    if C.ground:
        f.add(dressed(join(C.ground), mud * 1.4, earth, 14, scale), "ground", "Root")
    f.show = dict(ground="grass", anim="Artillery_IdleA", **(show or {}))
    return f
