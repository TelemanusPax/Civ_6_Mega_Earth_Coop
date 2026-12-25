"""Mesh toolkit. 1 unit = 13.46 cm (a man of 175 cm is 13 units high); people face +X, left is +Y, up is +Z.
A Part is a mesh in numpy arrays: build, move, mirror, join (+), then hand it to a Figure (see figure.py)."""
import math
import numpy as np
import bpy, bmesh
from mathutils import Matrix, Vector
CM = 1 / 13.46


def cm(*a):
    """centimetres -> units; cm(10) or cm(1, 2, 3)"""
    return a[0] * CM if len(a) == 1 and not hasattr(a[0], "__len__") else np.asarray(a[0] if len(a) == 1 else a, float) * CM


def rot(axis, deg):
    """3x3 rotation about 'x', 'y', 'z' or a vector"""
    if isinstance(axis, str):
        axis = dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1))[axis]
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


def frame(x, up=(0, 0, 1)):
    """3x3 whose columns are (x direction, side, up-ish)"""
    x = np.asarray(x, float)
    x = x / np.linalg.norm(x)
    u = np.asarray(up, float)
    y = np.cross(u, x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross((0, 1, 0), x)
    y = y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


class Part:
    """v (n,3); lv vertex of every face corner; fs start of every face (+ end); uv per corner (in units); mi material number per face; mats names"""

    def __init__(self, v, faces=None, lv=None, fs=None, uv=None, mat="steel", mi=None, mats=None, smooth=True, w=None, at=None):
        self.v = np.asarray(v, float).reshape(-1, 3)
        if faces is not None:
            if isinstance(faces, np.ndarray) and faces.ndim == 2:
                self.lv = faces.reshape(-1).astype(int)
                self.fs = np.arange(len(faces) + 1) * faces.shape[1]
            else:
                self.lv = np.array([i for f in faces for i in f], int)
                self.fs = np.concatenate([[0], np.cumsum([len(f) for f in faces])]).astype(int)
        else:
            self.lv, self.fs = np.asarray(lv, int), np.asarray(fs, int)
        n = len(self.fs) - 1
        self.uv = np.zeros((len(self.lv), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2)
        self.mi = np.zeros(n, int) if mi is None else np.asarray(mi, int)
        self.mats = list(mats) if mats else [mat]
        self.sm = np.full(n, bool(smooth)) if np.isscalar(smooth) else np.asarray(smooth, bool)
        self.w = dict(w or {})                  # bone -> weight per vertex
        self.at = dict(at or {})                # name -> values per vertex (n,) or (n,3): stored as attributes for materials

    # ---- basics
    def copy(self):
        return Part(self.v.copy(), lv=self.lv.copy(), fs=self.fs.copy(), uv=self.uv.copy(), mi=self.mi.copy(), mats=self.mats, smooth=self.sm.copy(),
                    w={k: x.copy() for k, x in self.w.items()}, at={k: x.copy() for k, x in self.at.items()})

    def move(self, x=0, y=0, z=0):
        p = self.copy()
        p.v += np.asarray(x if hasattr(x, "__len__") else (x, y, z), float)
        return p

    def rot(self, axis, deg, about=(0, 0, 0)):
        p = self.copy()
        a = np.asarray(about, float)
        p.v = (p.v - a) @ rot(axis, deg).T + a
        return p

    def scale(self, s, about=(0, 0, 0)):
        p = self.copy()
        a, s = np.asarray(about, float), np.asarray(s, float) * np.ones(3)
        p.v = (p.v - a) * s + a
        return p.flip() if np.prod(s) < 0 else p

    def xf(self, m):
        """4x4 or 3x3 matrix"""
        m = np.asarray(m, float)
        p = self.copy()
        p.v = p.v @ m[:3, :3].T + (m[:3, 3] if m.shape == (4, 4) else 0)
        return p.flip() if np.linalg.det(m[:3, :3]) < 0 else p

    def aim(self, a, b, up=(0, 0, 1)):
        """puts a part modelled along +X from the origin at a, pointing to b"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = frame(b - a, up), a
        return self.xf(m)

    def flip(self):
        p = self.copy()
        for i in range(len(p.fs) - 1):
            a, b = p.fs[i], p.fs[i + 1]
            p.lv[a:b], p.uv[a:b] = p.lv[a:b][::-1].copy(), p.uv[a:b][::-1].copy()
        return p

    def mirror(self, axis="y"):
        """the mirrored copy; bones L.. and R.. change sides"""
        s = np.ones(3)
        s["xyz".index(axis)] = -1
        p = self.scale(s)
        if axis == "y":
            p.w = {("R" if k[0] == "L" else "L") + k[1:] if k[:1] in "LR" and k[1:2].isupper() else k: x for k, x in p.w.items()}
        return p

    def both(self, axis="y"):
        return self + self.mirror(axis)

    def __add__(self, o):
        if not isinstance(o, Part):
            return self.copy()
        mats = list(self.mats)
        re = []
        for m in o.mats:
            if m not in mats:
                mats.append(m)
            re.append(mats.index(m))
        n, k = len(self.v), len(o.v)
        w = {b: np.concatenate([self.w.get(b, np.zeros(n)), o.w.get(b, np.zeros(k))]) for b in {**self.w, **o.w}}
        at = {}
        for b in {**self.at, **o.at}:
            s = (self.at.get(b) if b in self.at else o.at.get(b)).shape[1:]
            at[b] = np.concatenate([self.at.get(b, np.zeros((n,) + s)), o.at.get(b, np.zeros((k,) + s))])
        return Part(np.concatenate([self.v, o.v]), lv=np.concatenate([self.lv, o.lv + n]), fs=np.concatenate([self.fs, o.fs[1:] + len(self.lv)]),
                    uv=np.concatenate([self.uv, o.uv]), mi=np.concatenate([self.mi, np.array(re, int)[o.mi] if len(o.mi) else o.mi]), mats=mats,
                    smooth=np.concatenate([self.sm, o.sm]), w=w, at=at)
    __radd__ = __add__

    def mat(self, name, faces=None):
        """gives all faces (or those of a boolean mask over faces) a material"""
        p = self.copy()
        if faces is None:
            p.mats, p.mi = [name], np.zeros(len(p.mi), int)
        else:
            if name not in p.mats:
                p.mats.append(name)
            p.mi[faces] = p.mats.index(name)
        return p

    def flat(self):
        p = self.copy()
        p.sm[:] = False
        return p

    def skin(self, bone):
        """moves rigidly with one bone (or a dict bone -> weight)"""
        p = self.copy()
        p.w = {b: np.full(len(p.v), float(x)) for b, x in (bone.items() if isinstance(bone, dict) else [(bone, 1)])}
        return p

    def faces(self):
        return [self.lv[a:b] for a, b in zip(self.fs[:-1], self.fs[1:])]

    def centers(self):
        return np.add.reduceat(self.v[self.lv], self.fs[:-1]) / np.diff(self.fs)[:, None]

    def keep(self, mask):
        """only the faces of a boolean mask"""
        ln = np.diff(self.fs)
        lm = np.repeat(mask, ln)
        used = np.zeros(len(self.v), bool)
        used[self.lv[lm]] = True
        new = np.cumsum(used) - 1
        return Part(self.v[used], lv=new[self.lv[lm]], fs=np.concatenate([[0], np.cumsum(ln[mask])]), uv=self.uv[lm], mi=self.mi[mask], mats=self.mats, smooth=self.sm[mask],
                    w={k: x[used] for k, x in self.w.items()}, at={k: x[used] for k, x in self.at.items()})

    def tris(self):
        """triangle corners (as loop numbers) and the face each belongs to"""
        ln = np.diff(self.fs)
        out, own = [], []
        for n in np.unique(ln):
            f = np.nonzero(ln == n)[0]
            for k in range(1, n - 1):
                out.append(np.stack([self.fs[f], self.fs[f] + k, self.fs[f] + k + 1], 1))
                own.append(f)
        return (np.concatenate(out), np.concatenate(own)) if out else (np.zeros((0, 3), int), np.zeros(0, int))

    def normals(self):
        """area-weighted vertex normals"""
        t, _ = self.tris()
        a, b, c = (self.v[self.lv[t[:, i]]] for i in range(3))
        n = np.cross(b - a, c - a)
        out = np.zeros_like(self.v)
        for i in range(3):
            np.add.at(out, self.lv[t[:, i]], n)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def push(self, d):
        """moves the surface along its normals by d (number or per vertex)"""
        p = self.copy()
        p.v += self.normals() * (np.asarray(d, float)[..., None] if np.ndim(d) else d)
        return p

    def bend(self, fn):
        """fn(points (n,3)) -> points"""
        p = self.copy()
        p.v = np.asarray(fn(p.v.copy()), float)
        return p

    def uvs(self, fn):
        """fn(points of all corners (L,3)) -> uv (L,2)"""
        p = self.copy()
        p.uv = np.asarray(fn(p.v[p.lv]), float)
        return p

    def size(self):
        return self.v.min(0), self.v.max(0)

    # ---- through Blender
    def mesh(self, name="part"):
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(self.v))
        me.vertices.foreach_set("co", self.v.astype(np.float32).ravel())
        me.loops.add(len(self.lv))
        me.loops.foreach_set("vertex_index", self.lv.astype(np.int32))
        me.polygons.add(len(self.fs) - 1)
        me.polygons.foreach_set("loop_start", self.fs[:-1].astype(np.int32))
        me.polygons.foreach_set("material_index", self.mi.astype(np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", self.sm)
        u = me.uv_layers.new(name="UVMap")
        u.data.foreach_set("uv", self.uv.astype(np.float32).ravel())
        for k, x in self.at.items():
            if x.ndim == 1:
                me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", x.astype(np.float32))
            else:
                me.attributes.new(k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", x.astype(np.float32).ravel())
        return me

    @staticmethod
    def of(me, mats=None, w=None):
        """back from a Blender mesh"""
        n, l, f = len(me.vertices), len(me.loops), len(me.polygons)
        v, lv, st, mi, sm = np.empty(n * 3, np.float32), np.empty(l, np.int32), np.empty(f, np.int32), np.empty(f, np.int32), np.empty(f, bool)
        me.vertices.foreach_get("co", v)
        me.loops.foreach_get("vertex_index", lv)
        me.polygons.foreach_get("loop_start", st)
        me.polygons.foreach_get("material_index", mi)
        me.polygons.foreach_get("use_smooth", sm)
        uv = np.zeros(l * 2, np.float32)
        if me.uv_layers:
            me.uv_layers[0].data.foreach_get("uv", uv)
        at = {}
        for a in me.attributes:
            if a.domain == "POINT" and a.name not in ("position",) and not a.name.startswith("."):
                if a.data_type == "FLOAT":
                    x = np.empty(n, np.float32)
                    a.data.foreach_get("value", x)
                    at[a.name] = x.astype(float)
                elif a.data_type == "FLOAT_VECTOR":
                    x = np.empty(n * 3, np.float32)
                    a.data.foreach_get("vector", x)
                    at[a.name] = x.reshape(-1, 3).astype(float)
        return Part(v.reshape(-1, 3), lv=lv, fs=np.concatenate([st, [l]]), uv=uv.reshape(-1, 2), mi=mi, mats=mats, smooth=sm, w=w, at=at)

    def through(self, *mods):
        """applies Blender modifiers: through(("BEVEL", dict(width=.02, segments=2)), ("SUBSURF", dict(levels=1))); weights travel along"""
        me = self.mesh("tmp")
        for m in self.mats:
            me.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m))
        ob = bpy.data.objects.new("tmp", me)
        bpy.context.scene.collection.objects.link(ob)
        keys = list(self.w)
        for k in keys:                                          # weights as float attributes survive every modifier
            me.attributes.new("w:" + k, "FLOAT", "POINT").data.foreach_set("value", self.w[k].astype(np.float32))
        for ty, kw in mods:
            md = ob.modifiers.new(ty, ty)
            for a, b in kw.items():
                setattr(md, a, b)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = ob.evaluated_get(dg)
        m2 = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        p = Part.of(m2, self.mats)
        p.w = {k[2:]: p.at.pop(k) for k in list(p.at) if k.startswith("w:")}
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(m2)
        bpy.data.meshes.remove(me)
        return p

    def bevel(self, w=0.02, seg=2, angle=30):
        """rounds sharp edges; makes metal and wood look real"""
        return self.through(("BEVEL", dict(width=w, segments=seg, limit_method="ANGLE", angle_limit=math.radians(angle), harden_normals=False, miter_outer="MITER_ARC", use_clamp_overlap=True)))

    def subsurf(self, n=1, simple=False):
        return self.through(("SUBSURF", dict(levels=n, render_levels=n, subdivision_type="SIMPLE" if simple else "CATMULL_CLARK")))

    def solid(self, t=0.03, offset=-1, rim=True):
        """thickness for a single layer; offset -1 inwards, 1 outwards"""
        return self.through(("SOLIDIFY", dict(thickness=t, offset=offset, use_rim=rim, use_even_offset=True, thickness_clamp=0)))

    def decimate(self, ratio):
        return self.through(("DECIMATE", dict(ratio=ratio, use_collapse_triangulate=True)))

    def remesh(self, voxel=0.05, smooth=True):
        return self.through(("REMESH", dict(mode="VOXEL", voxel_size=voxel, use_smooth_shade=smooth)))

    def cut(self, tool, op="DIFFERENCE", solver="EXACT"):
        """boolean with another closed part: DIFFERENCE, UNION, INTERSECT"""
        t = Part(tool.v, lv=tool.lv, fs=tool.fs, uv=tool.uv, mi=tool.mi, mats=tool.mats, smooth=tool.sm).mesh("tool")
        for m in tool.mats:
            t.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m))
        o = bpy.data.objects.new("tool", t)
        bpy.context.scene.collection.objects.link(o)
        for m in tool.mats:
            if m not in self.mats:
                self.mats.append(m)
        try:
            return self.through(("BOOLEAN", dict(object=o, operation=op, solver=solver)))
        finally:
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(t)

    def weld(self, d=1e-4):
        return self.through(("WELD", dict(merge_threshold=d)))


def join(parts):
    """fast join of many parts"""
    parts = [p for p in parts if p is not None and len(p.v)]
    if not parts:
        return Part(np.zeros((0, 3)), lv=[], fs=[0])
    mats, w, at = [], {}, {}
    for p in parts:
        for m in p.mats:
            if m not in mats:
                mats.append(m)
        for b in p.w:
            w[b] = 1
        for b, x in p.at.items():
            at[b] = x.shape[1:]
    nv = np.cumsum([0] + [len(p.v) for p in parts])
    nl = np.cumsum([0] + [len(p.lv) for p in parts])
    return Part(np.concatenate([p.v for p in parts]), lv=np.concatenate([p.lv + o for p, o in zip(parts, nv)]),
                fs=np.concatenate([[0]] + [p.fs[1:] + o for p, o in zip(parts, nl)]), uv=np.concatenate([p.uv for p in parts]),
                mi=np.concatenate([np.array([mats.index(m) for m in p.mats], int)[p.mi] for p in parts]), mats=mats, smooth=np.concatenate([p.sm for p in parts]),
                w={b: np.concatenate([p.w.get(b, np.zeros(len(p.v))) for p in parts]) for b in w},
                at={b: np.concatenate([p.at.get(b, np.zeros((len(p.v),) + s)) for p in parts]) for b, s in at.items()})


# ---------------------------------------------------------------- shapes
def grid(P, wrap=False, mat="steel", caps=False, uv=None, flip=False, smooth=True, wrap_rows=False):
    """surface over an array of points P (rows, columns, 3). wrap: columns close into a ring. caps: fan at both ends.
    Columns running counter-clockwise when rows go up (+Z) give outward faces."""
    P = np.asarray(P, float)
    r, c = P.shape[:2]
    if uv is None:                                              # real lengths along both ways
        Q = np.concatenate([P, P[:, :1]], 1) if wrap else P
        du = np.linalg.norm(np.diff(Q, axis=1), axis=2).mean(0)
        dv = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        U, V = np.concatenate([[0], np.cumsum(du)]), np.concatenate([[0], np.cumsum(dv)])
        if wrap_rows:
            V = np.append(V, V[-1] + (V[-1] - V[-2] if r > 1 else 0))
        uv = np.stack(np.meshgrid(U, V), -1)
    i, j = np.meshgrid(np.arange(r if wrap_rows else r - 1), np.arange(c if wrap else c - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    i2, j2 = (i + 1) % r, (j + 1) % c
    f = np.stack([i * c + j, i * c + j2, i2 * c + j2, i2 * c + j], 1)
    t = np.stack([uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]], 1)
    if flip:
        f, t = f[:, ::-1], t[:, ::-1]
    p = Part(P.reshape(-1, 3), f, uv=t.reshape(-1, 2), mat=mat, smooth=smooth)
    if caps:
        for k, rev in ((0, True), (r - 1, False)):
            ring = np.arange(c) + k * c
            if np.ptp(P[k], axis=0).max() < 1e-6:
                continue
            ring = ring[::-1] if rev != flip else ring
            q = Part(P[k], [tuple((ring - k * c).tolist())], mat=mat, smooth=False)
            e = P[k] - P[k].mean(0)
            a, b = np.linalg.svd(e, full_matrices=False)[2][:2]
            q.uv = np.stack([e @ a, e @ b], 1)[q.lv]
            p = p + q
    return p


def ring(n=24, r=1.0, a0=0.0, k=2.0, ry=None):
    """unit outline in 2D, counter-clockwise; k = 2 ellipse, larger = boxier"""
    t = a0 + np.arange(n) * 2 * np.pi / n
    c, s = np.cos(t), np.sin(t)
    q = 2.0 / k
    return np.stack([np.sign(c) * np.abs(c) ** q * r, np.sign(s) * np.abs(s) ** q * (ry or r)], 1)


def lathe(profile, seg=32, mat="steel", axis="z", caps=False, arc=360, sharp=False):
    """turned part: profile = [(radius, height), ...] from bottom to top"""
    pr = np.asarray(profile, float)
    if sharp:                                                   # doubled points keep corners crisp
        pr = np.repeat(pr, 2, 0)[1:-1]
    full = arc >= 360
    t = np.linspace(0, math.radians(arc), seg + (0 if full else 1), endpoint=not full)
    P = np.stack([pr[:, :1] * np.cos(t), pr[:, :1] * np.sin(t), np.repeat(pr[:, 1:2], len(t), 1)], -1)
    p = grid(P, wrap=full, mat=mat, caps=caps)
    return p if axis == "z" else p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)) if axis == "x" else p.xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float))


def cyl(r, h, seg=32, mat="steel", axis="z", bevel=0.0, r2=None):
    """solid cylinder from 0 to h along axis"""
    r2 = r if r2 is None else r2
    b = min(bevel, r * .45, r2 * .45 if r2 else 1, h * .45)
    pr = [(0, 0), (r - b, 0), (r, b), (r2, h - b), (r2 - b, h), (0, h)] if b else [(0, 0), (r, 0), (r, 0), (r2, h), (r2, h), (0, h)]
    if not b:
        a = lathe([(r, 0), (r2, h)], seg, mat, axis, caps=True)
        return a
    return lathe(pr, seg, mat, axis)


def ball(r=1.0, mat="steel", seg=24, squash=(1, 1, 1)):
    t = np.linspace(-np.pi / 2, np.pi / 2, seg // 2 + 1)
    return lathe(np.stack([np.cos(t) * r, np.sin(t) * r], 1), seg, mat).scale(squash)


def box(x, y, z, mat="steel", bevel=0.0, center=True):
    """box of size x, y, z round the origin (center=False: from the origin, y centred)"""
    v = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * (x, y, z)
    if not center:
        v += (x / 2, 0, z / 2)
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    p = Part(v, f, mat=mat, smooth=bevel > 0)
    n = np.array([(1, 2), (1, 2), (0, 2), (0, 2), (0, 1), (0, 1)])
    p.uv = np.stack([p.v[p.lv, np.repeat(n[:, 0], 4)], p.v[p.lv, np.repeat(n[:, 1], 4)]], 1)
    return p.bevel(bevel) if bevel else p


def path(pts, n=None, closed=False):
    """smooth curve (Catmull-Rom) through points, n samples evenly spaced"""
    p = np.asarray(pts, float)
    if len(p) < 3 and not closed:
        t = np.linspace(0, 1, n or 2)[:, None]
        return p[0] + (p[-1] - p[0]) * t
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for i in range(len(q) - 3):
        a, b, c, d = q[i:i + 4]
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.concatenate(out + [q[-2:-1]])
    n = n or len(p) * 6
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    at = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(at, s, out[:, k]) for k in range(p.shape[1])], 1)


def frames(P, up=None, closed=False):
    """steady frames along a line: tangent, side, up"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0) if not closed else (np.roll(P, -1, 0) - np.roll(P, 1, 0))
    T = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    if up is not None:
        u = np.asarray(up, float)
        u = u if u.ndim == 2 else np.repeat(u[None], len(P), 0)
        S = np.cross(u, T)
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        return T, S, np.cross(T, S)
    n = np.array([0, 0, 1.0]) if abs(T[0][2]) < .9 else np.array([0, 1.0, 0])
    N = np.zeros_like(P)
    n = n - T[0] * (n @ T[0])
    N[0] = n / np.linalg.norm(n)
    for i in range(1, len(P)):
        n = N[i - 1] - T[i] * (N[i - 1] @ T[i])
        N[i] = n / max(np.linalg.norm(n), 1e-9)
    return T, np.cross(N, T), N


def sweep(P, outline, mat="steel", up=None, scale=None, closed=False, caps=True, twist=0.0, smooth=True):
    """drags a 2D outline (counter-clockwise: side, up) along the points P. scale: number per point or (n,2)"""
    P, o = np.asarray(P, float), np.asarray(outline, float)
    T, S, N = frames(P, up, closed)
    sc = np.ones((len(P), 2)) if scale is None else (np.asarray(scale, float).reshape(len(P), -1) * np.ones((1, 2)))
    a = np.linspace(0, math.radians(twist), len(P))
    ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
    x, y = o[None, :, 0] * sc[:, :1], o[None, :, 1] * sc[:, 1:]
    x, y = x * ca - y * sa, x * sa + y * ca
    Q = P[:, None] + S[:, None] * x[..., None] + N[:, None] * y[..., None]
    return grid(Q, wrap=True, mat=mat, caps=caps and not closed, wrap_rows=closed, smooth=smooth, flip=False)


def tube(P, r=0.1, seg=12, mat="steel", caps=True, closed=False, up=None, ry=None):
    """round bar along points; r a number or one per point"""
    r = np.asarray(r, float)
    o = ring(seg, 1.0, ry=(ry / float(np.max(r)) if ry else None))
    return sweep(P, o, mat, up=up, scale=np.repeat(r.reshape(-1, 1) if r.ndim else np.full((len(P), 1), float(r)), 2, 1), closed=closed, caps=caps)


def loft(sections, mat="steel", caps=True, wrap=True, flip=False):
    """skin over outlines with equal point counts (each (n,3))"""
    return grid(np.asarray(sections, float), wrap=wrap, mat=mat, caps=caps and wrap, flip=flip)


def body(stations, seg=24, mat="wood", caps=True, axis="x"):
    """streamlined solid along +X from cross-sections, for stocks, hulls, fuselages.
    stations: [(x, half width, bottom z, top z, boxiness=2, y centre=0), ...]; boxiness 2 round, 4 nearly square"""
    S = []
    for s in stations:
        x, w, b, t = s[:4]
        k = s[4] if len(s) > 4 else 2
        yc = s[5] if len(s) > 5 else 0
        o = ring(seg, 1.0, k=k, a0=-np.pi / 2)
        S.append(np.stack([np.full(seg, x), yc + o[:, 0] * w, (b + t) / 2 + o[:, 1] * (t - b) / 2], 1))
    return loft(S, mat, caps)


def spline_table(rows, n, key=0):
    """smoothly fills a table (first column rising) up to n rows"""
    r = np.asarray(rows, float)
    x = np.linspace(r[0, key], r[-1, key], n)
    out = np.zeros((n, r.shape[1]))
    for c in range(r.shape[1]):
        h = np.diff(r[:, key])
        d = np.diff(r[:, c]) / h
        m = np.zeros(len(r))                                    # monotone cubic: no overshoot
        m[0], m[-1] = d[0], d[-1]
        for i in range(1, len(r) - 1):
            m[i] = 0 if d[i - 1] * d[i] <= 0 else 3 * (h[i - 1] + h[i]) / ((2 * h[i] + h[i - 1]) / d[i - 1] + (h[i] + 2 * h[i - 1]) / d[i])
        k = np.clip(np.searchsorted(r[:, key], x, side="right") - 1, 0, len(r) - 2)
        t = (x - r[k, key]) / h[k]
        out[:, c] = (1 + 2 * t) * (1 - t) ** 2 * r[k, c] + t * (1 - t) ** 2 * h[k] * m[k] + t * t * (3 - 2 * t) * r[k + 1, c] + t * t * (t - 1) * h[k] * m[k + 1]
    return out


def tessellate(outline, holes=()):
    from mathutils.geometry import tessellate_polygon
    loops = [np.asarray(outline, float)] + [np.asarray(h, float) for h in holes]
    t = tessellate_polygon([[Vector((p[0], p[1], 0)) for p in l] for l in loops])
    return np.concatenate(loops), t


def plate(outline, thick=0.05, mat="steel", holes=(), bevel=0.0, plane="xz", center=True, seg=2):
    """flat piece cut from an outline in 2D (any order), thickness across. plane 'xz': seen from the side, thickness along Y; 'xy': lying; 'yz': seen from the front"""
    def area(l):
        l = np.asarray(l, float)
        return .5 * np.sum(l[:, 0] * np.roll(l[:, 1], -1) - np.roll(l[:, 0], -1) * l[:, 1])
    o = np.asarray(outline, float)
    o = o if area(o) > 0 else o[::-1]
    hs = [np.asarray(h, float) if area(h) < 0 else np.asarray(h, float)[::-1] for h in holes]
    pts, tri = tessellate(o, hs)
    n = len(pts)
    lo, hi = (-thick / 2, thick / 2) if center else (0, thick)
    v = np.concatenate([np.c_[pts, np.full(n, lo)], np.c_[pts, np.full(n, hi)]])
    f = []
    if not hs:
        f += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    else:
        for t in tri:
            a = pts[list(t)]
            s = (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (a[1, 1] - a[0, 1])
            t = t if s > 0 else t[::-1]
            f += [tuple(x for x in t[::-1]), tuple(x + n for x in t)]
    k = 0
    for l in [o] + hs:
        m = len(l)
        f += [(k + i, k + (i + 1) % m, k + (i + 1) % m + n, k + i + n) for i in range(m)]
        k += m
    p = Part(v, f, mat=mat, smooth=False)
    p.uv = np.stack([p.v[p.lv, 0], p.v[p.lv, 1]], 1)
    if plane == "xz":
        p = p.xf(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float))
    elif plane == "yz":
        p = p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))
    if bevel:
        p.sm[:] = True
        p = p.bevel(bevel, seg)
    return p


def rivets(points, r=0.03, mat="steel", normals=None, h=0.5):
    """small domes at many points"""
    d = lathe([(r, 0), (r * .8, r * h * .7), (0, r * h)], 8, mat)
    out = []
    N = np.repeat([[0, 0, 1.0]], len(points), 0) if normals is None else np.asarray(normals, float)
    for p, n in zip(np.asarray(points, float), N):
        m = np.eye(4)
        fr = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
        m[:3, :3], m[:3, 3] = np.stack([fr[:, 1], fr[:, 2], fr[:, 0]], 1), p
        out.append(d.xf(m))
    return join(out)


def rope(P, r=0.06, strands=3, turns=None, seg=6, mat="rope"):
    """twisted rope along points"""
    P = path(P, max(12, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (r * 1.2)))) if len(P) < 40 else np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    T, S, N = frames(P)
    a = np.linspace(0, 2 * np.pi * (turns or L / (r * 7)), len(P))
    out = []
    for k in range(strands):
        t = a + k * 2 * np.pi / strands
        out.append(tube(P + (S * np.cos(t)[:, None] + N * np.sin(t)[:, None]) * r * .5, r * .56, seg, mat))
    return join(out)


def braid(P, w=0.2, strands=3, period=0.5, r=None, mat="hair", seg=8):
    """plaited cord or hair along points; w may be one value per point"""
    P = np.asarray(P, float)
    T, S, N = frames(P)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    w = np.broadcast_to(np.asarray(w, float), (len(P),))
    out = []
    for k in range(strands):
        t = 2 * np.pi * (s / period + k / strands)
        q = P + S * (np.sin(t) * w * .3)[:, None] + N * (np.sin(2 * t) * w * .13)[:, None]
        out.append(tube(q, np.maximum(w * (r or .27), 1e-3), seg, mat))
    return join(out)


def scatter(rng, n, lo, hi):
    return rng.random((n, len(lo))) * (np.asarray(hi, float) - np.asarray(lo, float)) + np.asarray(lo, float)
