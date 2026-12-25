"""Cloth: cuts a shell into a garment, lets it fall on the body with Blender's cloth simulation, and trims it cleanly afterwards.
Everything is designed on the smooth shell (the 'base'), and carried over to the draped cloth: Cloth.at(points on the base) -> points on the cloth."""
import hashlib
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from .core import Part, CM, join
from .sdf import grad
from .skin import cached, neighbours, spread
M = .1346                                                       # metres per unit
# mass kg/m2, stretch, bending, damping of bending, thickness cm
FABRIC = dict(silk=(.12, 10, .04, .1, .12), linen=(.20, 14, .15, .3, .16), cotton=(.22, 14, .25, .4, .18), wool=(.42, 22, 1.6, 1, .30), broadcloth=(.50, 30, 3.5, 2, .34), canvas=(.45, 45, 5, 2, .25),
              velvet=(.45, 20, .8, 1, .30), brocade=(.45, 30, 3.0, 2, .28), felt=(.70, 40, 12, 4, .5), quilt=(.60, 35, 10, 4, .9), leather=(.95, 70, 14, 5, .28), suede=(.70, 45, 4, 3, .25), mail=(3.0, 60, .02, .1, .35), hide=(1.0, 60, 9, 4, .4))


def bvh(p):
    """search tree over the faces, without slivers (their direction is random); .lim[i]: the open edges of face i"""
    t, own = p.tris()
    a, b, c = (p.v[p.lv[t[:, i]]] for i in range(3))
    big = np.zeros(len(p.fs) - 1)
    np.maximum.at(big, own, np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(np.maximum(((b - a) ** 2).sum(1), ((c - a) ** 2).sum(1)), 1e-12))
    use = np.nonzero(big > .04)[0]
    F = p.faces()
    tree = BVHTree.FromPolygons(p.v.tolist(), [F[i].tolist() for i in use])
    nx = np.arange(1, len(p.lv) + 1)
    nx[p.fs[1:] - 1] = p.fs[:-1]
    e = np.sort(np.stack([p.lv, p.lv[nx]], 1), axis=1)
    k = e[:, 0].astype(np.int64) * (len(p.v) + 1) + e[:, 1]
    _, back, n = np.unique(k, return_inverse=True, return_counts=True)
    face = np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
    lim = {}
    for i in np.nonzero(n[back.reshape(-1)] == 1)[0]:
        lim.setdefault(int(face[i]), []).append((p.v[e[i, 0]], p.v[e[i, 1]]))
    return tree, {j: lim[f] for j, f in enumerate(use.tolist()) if f in lim}


def on_rim(c, i, lim, tol=4e-3):
    """True where the nearest point c (on face i) lies on an open edge of the layer"""
    out = np.zeros(len(i), bool)
    for j, f in enumerate(i):
        for a, b in lim.get(f, ()):
            d = b - a
            t = min(max((c[j] - a) @ d / max(d @ d, 1e-12), 0), 1)
            if np.linalg.norm(c[j] - a - d * t) < tol:
                out[j] = True
    return out


class Shape:
    """the outside of everything worn so far: the body and each garment's outer face as separate layers"""

    def __init__(self, layers, trees=None):
        self.layers = list(layers) if isinstance(layers, (list, tuple)) else [layers]
        self.trees = list(trees or [])
        self.trees += [bvh(p) for p in self.layers[len(self.trees):]]
        self._part = self._tree = None

    def plus(self, part):
        return Shape(self.layers + [part], self.trees)

    @property
    def part(self):
        if self._part is None:
            self._part = join([Part(p.v, lv=p.lv, fs=p.fs, w=p.w) for p in self.layers]) if len(self.layers) > 1 else self.layers[0]
        return self._part

    @property
    def tree(self):
        if self._tree is None:
            self._tree = self.trees[0][0] if len(self.trees) == 1 else bvh(self.part)[0]
        return self._tree

    def near(self, P):
        """nearest point of the outermost layer, its outward normal and the signed distance to it"""
        P = np.asarray(P, float).reshape(-1, 3)
        C, N, D = None, None, None
        for i, t in enumerate(self.trees):
            t, lim = t
            q = [t.find_nearest(p) for p in P]
            c, n = np.array([a[0] for a in q]), np.array([a[1] for a in q])
            d = ((P - c) * n).sum(1)
            if i:                                               # beside a hem the layer does not count
                d = np.where(on_rim(c, [a[2] for a in q], lim) | (d < -1.3), 1e3, d)
                m = d < D
                C, N, D = np.where(m[:, None], c, C), np.where(m[:, None], n, N), np.where(m, d, D)
            else:
                C, N, D = c, n, d
        return C, N, D

    def out(self, P, gap):
        """points that lie less than gap outside are moved out"""
        P = np.asarray(P, float).copy()
        for _ in range(2 if len(self.trees) > 1 else 1):
            c, n, d = self.near(P)
            P = P + n * np.maximum(gap - d, 0)[:, None]
        return P


BODY, CQ = 7000, 2


def outside(shape):
    """what the cloth can touch: faces of inner layers that lie well inside an outer one are left out"""
    if len(shape.layers) < 2:
        return shape.part
    out = []
    for i, p in enumerate(shape.layers):
        c = p.centers()
        n = p.normals()
        m = np.maximum.reduceat(n[p.lv], p.fs[:-1], axis=0)
        m = np.add.reduceat(n[p.lv], p.fs[:-1], axis=0)
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        hid = np.zeros(len(c), bool)
        for t, _ in shape.trees[i + 1:]:
            q = np.nonzero(~hid)[0]
            hid[q] = [t.ray_cast(a + b * .01, b, .5)[0] is not None for a, b in zip(c[q], m[q])]
        if not hid.all():
            r = p.keep(~hid)
            out.append(Part(r.v, lv=r.lv, fs=r.fs))
    return join(out)


def simulate(p, rest, pin, shape, fabric="linen", frames=36, quality=4, wind=0.0, gravity=1.0, selfhit=False, hold=.6, gap=.35):
    """p: target shell (Part), rest: positions with the true size of the cloth, pin: 0..1 per vertex (pinned ones travel from rest to p.v) -> draped positions"""
    mass, st, be, bd, th = FABRIC[fabric]
    key = hashlib.md5(b"".join(np.round(a, 3).astype(np.float32).tobytes() for a in (p.v, rest, pin, shape.part.v)) + repr((p.lv.tobytes(), fabric, frames, quality, wind, gravity, selfhit, hold, gap, BODY, CQ, FABRIC[fabric])).encode()).hexdigest()
    v = cached("cloth", key, lambda: _run(p, rest, pin, shape, mass, st, be, bd, frames, quality, wind, gravity, selfhit, hold, gap))
    return unsnag(p, v)


def unsnag(p, v):
    """single points caught in the body underneath go back to their neighbours"""
    st, b = neighbours(p)
    n = np.diff(np.concatenate([st, [len(b)]]))[:, None]
    e = np.linalg.norm(p.v[b] - np.repeat(p.v, n[:, 0], 0), axis=1)
    lim = np.maximum(np.add.reduceat(e, st) / n[:, 0] * .8, .06)
    rim = np.zeros(len(v), bool)
    for l in rims(p):
        rim[l] = True
    lim = np.where(rim, lim * 1.7, lim)
    v = v.copy()
    for _ in range(12):
        m = np.add.reduceat(v[b], st, axis=0) / n
        bad = np.linalg.norm(v - m, axis=1) > lim
        if not bad.any():
            break
        v[bad] = m[bad]
    return v


def crisp(p, rounds=8, rings=4):
    """irons the cut edges: rims become smooth lines (corners stay), the cloth beside them follows"""
    D, on = np.zeros((len(p.v), 3)), np.zeros(len(p.v), bool)
    b = p.at.get("base", p.v)
    for l in rims(p):
        if len(l) < 14:
            continue
        closed = np.linalg.norm(b[l[0]] - b[l[-1]]) < .4
        g = lambda x, k: np.roll(x, k, 0) if closed else x[np.clip(np.arange(len(x)) - k, 0, len(x) - 1)]
        a, c = b[l] - g(b[l], 4), g(b[l], -4) - b[l]
        t = (a * c).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1), 1e-9)
        corner = t < .55
        keep = corner.astype(float)
        for k in (1, 2):
            keep = np.maximum(keep, np.maximum(g(corner, k), g(corner, -k)) * (1 - k / 3))
        q = p.v[l].copy()
        for _ in range(rounds):
            q = q + ((g(q, 1) + g(q, -1)) / 2 - q) * (.6 * (1 - keep))[:, None]
        D[l], on[l] = q - p.v[l], True
    if not on.any():
        return p
    nb = neighbours(p)
    X = D.copy()
    for _ in range(rings):
        Y = spread(nb, X, 1, 0) * .85
        X = np.where(on[:, None], D, Y)
    out = p.copy()
    out.v = p.v + X
    return out


def _run(p, rest, pin, shape, mass, st, be, bd, frames, quality, wind, gravity, selfhit, hold, gap):
    sc = bpy.data.scenes.new("cloth")
    sc.gravity = (0, 0, -9.81 * gravity)
    body = outside(shape)
    if len(body.fs) > BODY * 1.2:
        body = body.decimate(BODY / len(body.fs))
    bo = bpy.data.objects.new("under", Part(body.v * M, lv=body.lv, fs=body.fs).mesh("under"))
    q = Part(rest * M, lv=p.lv, fs=p.fs)
    ob = bpy.data.objects.new("cloth", q.mesh("cloth"))
    for o in (bo, ob):
        sc.collection.objects.link(o)
    bo.modifiers.new("Collision", "COLLISION")
    bo.collision.thickness_outer, bo.collision.cloth_friction, bo.collision.damping = gap * .01, 10, .5
    ob.shape_key_add(name="Basis")
    k = ob.shape_key_add(name="to")
    k.data.foreach_set("co", (p.v * M).astype(np.float32).ravel())
    k.value = 0
    k.keyframe_insert("value", frame=1)
    k.value = 1
    k.keyframe_insert("value", frame=max(2, int(frames * hold)))
    vg = ob.vertex_groups.new(name="pin")
    for x in np.unique(np.round(pin, 2)):
        if x > 0:
            vg.add(np.nonzero(np.round(pin, 2) == x)[0].tolist(), float(x), "REPLACE")
    md = ob.modifiers.new("Cloth", "CLOTH")
    c = md.settings
    c.quality, c.mass, c.air_damping = quality, mass, 1.5
    c.tension_stiffness = c.compression_stiffness = st
    c.shear_stiffness, c.bending_stiffness = st * .35, be
    c.tension_damping = c.compression_damping = c.shear_damping = 6
    c.bending_damping = bd
    if pin.max() > 0:
        c.vertex_group_mass, c.pin_stiffness = "pin", 1
    co = md.collision_settings
    co.collision_quality, co.distance_min, co.use_self_collision = CQ, gap * .01, selfhit
    if selfhit:
        co.self_distance_min, co.self_friction = .004, 3
    sc.frame_start, sc.frame_end = 1, frames
    md.point_cache.frame_start, md.point_cache.frame_end = 1, frames
    if wind:
        w = bpy.data.objects.new("wind", None)
        sc.collection.objects.link(w)
        w.field.type, w.field.strength, w.field.flow = "WIND", abs(wind), .5
        w.rotation_euler = (0, np.pi / 2 * np.sign(wind), 0)
    for i in range(1, frames + 1):
        sc.frame_set(i)
    ev = ob.evaluated_get(sc.view_layers[0].depsgraph)
    me = ev.to_mesh()
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    ev.to_mesh_clear()
    v = v.reshape(-1, 3).astype(float) / M
    for o in list(sc.collection.objects):
        d = o.data
        bpy.data.objects.remove(o)
        if d is not None:
            bpy.data.meshes.remove(d)
    bpy.data.scenes.remove(sc)
    bad = ~np.isfinite(v).all(1) | (np.linalg.norm(v - p.v, axis=1) > 6)
    v[bad] = p.v[bad]
    return v


def clip(p, f):
    """keeps the side f <= 0 (one value per vertex), with a clean cut through the faces"""
    f = np.where(np.abs(f) < 1e-7, -1e-7, f)
    inside = f < 0
    ln = np.diff(p.fs)
    ok = np.add.reduceat(inside[p.lv].astype(int), p.fs[:-1])
    whole, mixed = ok == ln, (ok > 0) & (ok < ln)
    if not mixed.any():
        return p.keep(whole)
    t, own = p.tris()
    s = mixed[own]
    t, own = t[s], own[s]
    c = inside[p.lv[t]]
    n = c.sum(1)
    new_e, rows, uvs, mi = [], [], [], []

    def cross(a, b):                                            # loops a (in), b (out) -> edge key and share
        i, j = p.lv[a], p.lv[b]
        k = f[i] / (f[i] - f[j])
        return i, j, k, p.uv[a] + (p.uv[b] - p.uv[a]) * k[:, None]
    for want in (1, 2, 3):
        m = n == want
        if not m.any():
            continue
        q, cc = t[m], c[m]
        if want == 3:
            rows.append(("t", p.lv[q[:, 0]], p.lv[q[:, 1]], p.lv[q[:, 2]])), uvs.append((p.uv[q[:, 0]], p.uv[q[:, 1]], p.uv[q[:, 2]]))
            mi.append((p.mi[own[m]], p.sm[own[m]]))
            continue
        first = np.argmax(cc, 1) if want == 1 else (np.argmin(cc, 1) + 1) % 3
        r = np.arange(len(q))
        a, b, d = q[r, first], q[r, (first + 1) % 3], q[r, (first + 2) % 3]
        if want == 1:                                           # a in, b d out
            e1, e2 = cross(a, b), cross(a, d)
            rows.append(("t", p.lv[a], e1, e2)), uvs.append((p.uv[a], e1[3], e2[3]))
        else:                                                   # a b in, d out
            e1, e2 = cross(b, d), cross(a, d)
            rows.append(("q", p.lv[a], p.lv[b], e1, e2)), uvs.append((p.uv[a], p.uv[b], e1[3], e2[3]))
        mi.append((p.mi[own[m]], p.sm[own[m]]))
    I = np.concatenate([e[0] for r in rows for e in r if isinstance(e, tuple)])
    J = np.concatenate([e[1] for r in rows for e in r if isinstance(e, tuple)])
    K = np.concatenate([e[2] for r in rows for e in r if isinstance(e, tuple)])
    key = I.astype(np.int64) * len(p.v) + J
    _, at, back = np.unique(key, return_index=True, return_inverse=True)
    nv = len(p.v)
    mix = lambda x: np.concatenate([x, x[I[at]] + (x[J[at]] - x[I[at]]) * (K[at] if x.ndim == 1 else K[at][:, None])])
    lv, fs, uv, m_, s_ = [], [], [], [], []
    o = 0
    ids = nv + back.reshape(-1)
    for r, u, (mm, ss) in zip(rows, uvs, mi):
        cols = []
        for x in r[1:]:
            if isinstance(x, tuple):
                cols.append(ids[o:o + len(x[0])])
                o += len(x[0])
            else:
                cols.append(x)
        q = np.stack(cols, 1)
        lv.append(q.ravel()), fs.append(np.full(len(q), q.shape[1])), uv.append(np.stack(u, 1).reshape(-1, 2)), m_.append(mm), s_.append(ss)
    lm = np.repeat(whole, ln)
    LV = np.concatenate([p.lv[lm]] + lv)
    out = Part(mix(p.v), lv=LV, fs=np.concatenate([[0], np.cumsum(np.concatenate([ln[whole]] + fs))]), uv=np.concatenate([p.uv[lm]] + uv), mi=np.concatenate([p.mi[whole]] + m_), mats=p.mats,
               smooth=np.concatenate([p.sm[whole]] + s_), w={k: mix(x) for k, x in p.w.items()}, at={k: mix(x) for k, x in p.at.items()})
    return out.keep(np.ones(len(out.fs) - 1, bool))


def rims(p):
    """ordered vertex loops of the open edges (surface on the left)"""
    nx = p.lv.copy()
    nx[:-1] = p.lv[1:]
    nx[p.fs[1:] - 1] = p.lv[p.fs[:-1]]
    k = p.lv.astype(np.int64) * len(p.v) + nx
    r = nx.astype(np.int64) * len(p.v) + p.lv
    op = ~np.isin(k, r)
    go = {}
    for a, b in zip(p.lv[op].tolist(), nx[op].tolist()):
        go.setdefault(a, []).append(b)
    out = []
    while go:
        a = next(iter(go))
        loop = [a]
        while loop[-1] in go:
            b = go[loop[-1]].pop()
            if not go[loop[-1]]:
                del go[loop[-1]]
            if b == loop[0]:
                break
            loop.append(b)
        out.append(np.array(loop))
    return sorted(out, key=lambda l: -len(l))


class Cloth:
    """a draped garment: part (one layer, attributes base = place on the shell), cuts = {name: fn(base) > 0 where cut away}"""

    def __init__(self, part, cuts, axes=None):
        self.part, self.cuts, self.axes = part, cuts, axes
        self._t = None

    def _tree(self):
        if self._t is None:
            t, own = self.part.tris()
            tri = self.part.lv[t]
            self._t = BVHTree.FromPolygons(self.part.at["base"].tolist(), tri.tolist()), tri, self.part.normals()
        return self._t

    def at(self, Q, lift=0.0):
        """points on (or near) the shell -> (points on the draped cloth, normals)"""
        tree, tri, N = self._tree()
        Q = np.asarray(Q, float).reshape(-1, 3)
        r = [tree.find_nearest(q) for q in Q]
        c, i = np.array([a[0] for a in r]), np.array([a[2] for a in r])
        A, B, C = (self.part.at["base"][tri[i, k]] for k in range(3))
        n = np.cross(B - A, C - A)
        d = np.maximum((n * n).sum(1), 1e-12)
        wb, wc = (np.cross(c - A, C - A) * n).sum(1) / d, (np.cross(B - A, c - A) * n).sum(1) / d
        w = np.clip(np.stack([1 - wb - wc, wb, wc], 1), 0, 1)
        w /= w.sum(1, keepdims=True)
        P = sum(self.part.v[tri[i, k]] * w[:, k:k + 1] for k in range(3))
        m = sum(N[tri[i, k]] * w[:, k:k + 1] for k in range(3))
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        return P + m * (np.asarray(lift, float)[..., None] if np.ndim(lift) else lift), m

    def edge(self, name, side=None, n=None, inset=0.0):
        """the rim made by a cut (its longest run), as ordered points and normals. side: +1 left (y>0) / -1 right. inset: moved into the cloth (units)"""
        r = self.edges(name, side, n, inset)
        if not r:
            raise ValueError("no edge '%s' (side %s)" % (name, side))
        return r[0]

    def edges(self, name, side=None, n=None, inset=0.0, least=.5, base=False):
        """all runs of the rim made by a cut, longest first: [(points, normals, closed), ...]; base: on the smooth shell instead of the draped cloth"""
        b, found = self.part.at["base"], []
        N = self.part.normals()
        if getattr(self, "_rims", None) is None:                # which cut made which rim point
            self._rims = []
            names = list(self.cuts)
            for l in rims(self.part):
                f = np.abs(np.stack([self.cuts[k](b[l]) for k in names]))
                self._rims.append((l, [names[i] if x < .15 else "" for i, x in zip(f.argmin(0), f.min(0))]))
        for l, lab in self._rims:
            on = np.array([x == name for x in lab])
            if side:
                on &= b[l][:, 1] * side > -1e-3
            if on.sum() < 2:
                continue
            if on.all():
                found.append((l, True))
                continue
            k = np.argmin(on)
            l2, on2 = np.roll(l, -k), np.roll(on, -k)
            e = np.nonzero(np.diff(np.concatenate([[0], on2.astype(int), [0]])))[0].reshape(-1, 2)
            found += [(l2[a:c], False) for a, c in e if c - a > 2]
        out = []
        for l, closed in found:
            P, m = (b if base else self.part.v)[l], N[l]
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            if L < least:
                continue
            if n:
                from .core import path
                s = path(P, n if n > 1 else max(6, int(L / n)), closed)
                d = np.linalg.norm(P[None] - s[:, None], axis=2).argmin(1)
                P, m = s, m[d]
            if inset:
                t = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0)
                i = np.cross(m, t)
                P = P + i / np.maximum(np.linalg.norm(i, axis=1, keepdims=True), 1e-9) * inset
            out.append((L, P, m, closed))
        return [o[1:] for o in sorted(out, key=lambda o: -o[0])]
