"""Hair, beards, brows and lashes as real strands (Blender hair curves), plaits and knots as mesh locks with strands on top.
Everything is made on the base head in centimetres (see head.py), moved to the person by head.morph and bound to the bones.
style(name, ...) and beard(name, ...) return a Hair; Hair.put(figure, face) hangs it on a Figure. See GUIDE_faces.md"""
import math
import numpy as np
from . import head, mat
from .core import Part, rot, CM, path, frames, tube, sweep, ring, join, ball, plate, lathe, frame, grid
from .head import bell, step, curve, half, form, azimuth, morph, place


# ---------------------------------------------------------------- strands
class Hair:
    """groups of strands and mesh parts in base head centimetres"""

    def __init__(self):
        self.groups, self.parts, self.scalp, self.shave = [], [], None, 0.0

    def add(self, P, r=.016, mat="hair", tip=.3, root=.8, body=False):
        """P (n, k, 3); r thickness in cm (one number or one per strand); mat a colour of the style ("hair", "grey") or a material text; body: hangs on neck and chest"""
        P = np.asarray(P, float)
        if len(P):
            u = np.linspace(0, 1, P.shape[1])
            R = np.interp(u, (0, .25, .6, 1), (root, 1, 1, tip))[None] * np.broadcast_to(np.asarray(r, float).reshape(-1, 1), (len(P), 1))
            self.groups.append([P, R, mat, body])
        return self

    def mesh(self, part, label="hair", body=False):
        """a mesh part in base cm"""
        self.parts.append([part, label, body])
        return self

    def __add__(self, o):
        h = Hair()
        h.groups, h.parts = self.groups + o.groups, self.parts + o.parts
        h.scalp = self.scalp if o.scalp is None else o.scalp if self.scalp is None else np.maximum(self.scalp, o.scalp)
        h.shave = max(self.shave, o.shave)
        return h

    def count(self):
        return sum(len(g[0]) for g in self.groups)

    def put(self, f, face=None, color="#1c1410", grey=0.0, white="#a9a49b", label="hair", seed=0):
        """on the Figure f: mesh parts at once, strands when the figure is built"""
        look = colors(color, grey, white)
        for part, lab, body in self.parts:
            q = part.copy()
            b = q.v.copy()
            q.v = place(morph(b, face))
            q.mats = [look["dark"] if m in ("hair", "dark") else look.get(m, m) for m in q.mats]
            q.w = weights(b, body)
            f.add(q, lab)
        rng = np.random.default_rng(seed + 77)
        out = []
        for P, R, m, body in self.groups:
            n, k = P.shape[:2]
            Q = place(morph(P.reshape(-1, 3), face)).reshape(n, k, 3)
            if m == "hair" and grey > 0:                         # grey first at the temples
                g = grey * (1 + .8 * bell((azimuth(P[:, 0]) - 65) / 35) * step(P[:, 0, 2], 7, 3))
                w = rng.random(n) < (g if grey < 1 else 1)
                out += [(Q[~w], R[~w] * CM, look["hair"], body, P[~w]), (Q[w], R[w] * CM * 1.08, look["grey"], body, P[w])]
            else:
                out.append((Q, R * CM, look.get(m, m), body, P))
        out = [o for o in out if len(o[0])]
        if out:
            f.hairs.append(lambda fig: strands(fig, out, "%s_%s" % (fig.name, label)))
        return f


def weights(b, body):
    """bone weights for hair that hangs down: head, neck, chest (b in base cm)"""
    z = b[:, 2]
    if not body:
        return {"Head": np.ones(len(b))}
    h, c = step(z, -13, -5), step(z, -9, -17)
    return {"Head": h, "Neck": np.maximum(1 - h - c, 0), "Ribcage": c}


def strand_material(name, c, rough=.32, coat=0.0, vary=.35):
    n = mat.Net(name)
    info = n.put("ShaderNodeHairInfo", None, 5)
    t = n.put("ShaderNodeHairInfo", None, 1)
    c = mat.rgb(c) if isinstance(c, str) else c
    l = .21 * c[0] + .72 * c[1] + .07 * c[2]
    c = tuple((x * .9 + l * .1) * (.34 + .50 * min(1, l / .45)) for x in c)               # dense hair scatters a lot of light back
    a = n.math("ADD", n.math("MULTIPLY", info, .65), n.math("MULTIPLY", n.noise(5, 3, vec=n.put("ShaderNodeNewGeometry")), .35))
    col = n.mix(a, mat.shade(c, 1 - vary), (min(1, c[0] * (1 + vary * 1.15)), min(1, c[1] * (1 + vary)), min(1, c[2] * (1 + vary * .85))))
    col = n.mix(n.math("MULTIPLY", n.ramp(t, .5, 1), .18), col, (min(1, c[0] * 1.7), min(1, c[1] * 1.5), min(1, c[2] * 1.25)))
    s = n.put("ShaderNodeBsdfHairPrincipled", None, 0, Color=col, Roughness=rough, Radial_Roughness=.42, Coat=coat, IOR=1.5, Random_Roughness=.2)
    n.t.links.new(s, n.out.inputs[0])
    return n.m


def base_material(name, c):
    """dull, streaky stuff below the strands"""
    n = mat.Net(name)
    c = mat.rgb(c)
    a = n.noise(9, 4, .7)
    return n.finish(n.mix(n.ramp(a, .35, .7), mat.shade(c, .5), mat.shade(c, 1.1)), .85, 0, n.bump(a, .6, .03), tint=False, Specular_IOR_Level=.15)


def colors(color="#1c1410", grey=0.0, white="#a9a49b"):
    """names of the materials for one hair colour"""
    def strand(c, **kw):
        nm = "strand %s %s" % (c, " ".join("%s=%s" % x for x in kw.items()))
        if nm not in mat.DEFINED:
            mat.define(nm, lambda n: strand_material(n, c, **kw))
        return nm
    c = mat.rgb(color)
    def base(c):
        nm = "hair base %s" % c
        if nm not in mat.DEFINED:
            mat.define(nm, lambda n: base_material(n, c))
        return nm
    dark = "#%02x%02x%02x" % tuple(int(255 * max(0, min(1, (x * .45)) ** (1 / 2.2))) for x in (c if grey < .5 else mat.rgb(white)))
    return dict(hair=strand(color), grey=strand(white), dark=base(dark), oiled=strand(color, coat=.35, rough=.2))


def blend(a, b, t):
    """colour between two #hex colours"""
    h = lambda c: np.array([int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], float)
    return "#%02x%02x%02x" % tuple(int(round(x)) for x in h(a) * (1 - t) + h(b) * t)


def strands(f, groups, name):
    """one Curves object from [(points (n, k, 3) in units, radii, material, body, base points)]"""
    import bpy
    for tag, gs in (("", [g for g in groups if not g[3]]), ("_long", [g for g in groups if g[3]])):
        if not gs:
            continue
        cu = bpy.data.hair_curves.new(name + tag)
        cu.add_curves([g[0].shape[1] for g in gs for _ in range(len(g[0]))])
        cu.position_data.foreach_set("vector", np.concatenate([g[0].reshape(-1, 3) for g in gs]).astype(np.float32).ravel())
        cu.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", np.concatenate([np.broadcast_to(g[1], g[0].shape[:2]).ravel() for g in gs]).astype(np.float32))
        ms = []
        for g in gs:
            if g[2] not in ms:
                ms.append(g[2])
                cu.materials.append(mat.make(g[2]))
        cu.attributes.new("material_index", "INT", "CURVE").data.foreach_set("value", np.concatenate([np.full(len(g[0]), ms.index(g[2])) for g in gs]).astype(np.int32))
        ob = bpy.data.objects.new(name + tag, cu)
        bpy.context.scene.collection.objects.link(ob)
        if not tag:                                             # rigid with the head
            hang(ob, f.arm, "Head")
        else:
            ob.parent = f.arm
            w = weights(np.concatenate([g[4].reshape(-1, 3) for g in gs]), True)
            for b, x in w.items():
                cu.attributes.new("w_" + b, "FLOAT", "POINT").data.foreach_set("value", x.astype(np.float32))
            follow(ob, f.arm, list(w))
        f.objects[ob.name] = ob


def hang(ob, arm, bone):
    """binds an object rigidly to a bone without moving it"""
    from mathutils import Matrix
    ob.parent, ob.parent_type, ob.parent_bone = arm, "BONE", bone
    b = arm.data.bones[bone]
    ob.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()


def follow(ob, arm, bones):
    """lets hair curves bend with several bones (weights in the attributes w_<bone>)"""
    import bpy
    g = bpy.data.node_groups.new("follow bones", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links
    i, o, sp, ps = N.new("NodeGroupInput"), N.new("NodeGroupOutput"), N.new("GeometryNodeSetPosition"), N.new("GeometryNodeInputPosition")
    tot = None
    for b in bones:
        e = bpy.data.objects.new("%s_%s" % (ob.name, b), None)   # sits still at the origin in the rest pose
        bpy.context.scene.collection.objects.link(e)
        e.hide_render = e.hide_viewport = False
        e.empty_display_size = .01
        hang(e, arm, b)
        oi, tp, at, sc = N.new("GeometryNodeObjectInfo"), N.new("FunctionNodeTransformPoint"), N.new("GeometryNodeInputNamedAttribute"), N.new("ShaderNodeVectorMath")
        oi.transform_space = "RELATIVE"
        oi.inputs["Object"].default_value = e
        at.data_type = "FLOAT"
        at.inputs["Name"].default_value = "w_" + b
        sc.operation = "SCALE"
        L.new(ps.outputs[0], tp.inputs["Vector"])
        L.new(oi.outputs["Transform"], tp.inputs["Transform"])
        L.new(tp.outputs[0], sc.inputs[0])
        L.new(at.outputs["Attribute"], sc.inputs["Scale"])
        if tot is None:
            tot = sc.outputs[0]
        else:
            ad = N.new("ShaderNodeVectorMath")
            L.new(tot, ad.inputs[0])
            L.new(sc.outputs[0], ad.inputs[1])
            tot = ad.outputs[0]
    L.new(i.outputs[0], sp.inputs["Geometry"])
    L.new(tot, sp.inputs["Position"])
    L.new(sp.outputs[0], o.inputs[0])
    ob.modifiers.new("follow", "NODES").node_group = g


# ---------------------------------------------------------------- growing
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def roots(density, n, seed=0, box=None):
    """n points spread over the base head where density(points) (0..1) allows; returns points, normals"""
    t = head.template(1.0)
    v, f, no = t["v"], t["f"], t["n"]
    d = np.clip(density(v) if callable(density) else density, 0, None)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    w = np.linalg.norm(np.cross(b - a, c - a), axis=1) * d[f].mean(1)
    if w.sum() <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    cw = np.cumsum(w) / w.sum()
    i = np.searchsorted(cw, (np.arange(n) + rng.random(n)) / n).clip(0, len(f) - 1)            # stratified: no holes
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    B = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[:, :, None]
    o = rng.permutation(n)
    return (v[f[i]] * B).sum(1)[o], unit((no[f[i]] * B).sum(1))[o]


_mem = {}


def solid(P, cloth=1.4):
    """distance to the head with ears and nose and to a torso with cloth cm of clothes on it (from grids kept on disk)"""
    if "grid" not in _mem:
        A = [np.arange(-13.8, 12.91, .3), np.arange(0, 9.91, .3), np.arange(-15.3, 13.91, .3)]
        B = [np.arange(-27, 14.1, 1.), np.arange(0, 28.1, 1.), np.arange(-78, -5.9, 1.)]

        def make():
            from . import human
            full = lambda X: np.stack(np.meshgrid(*X, indexing="ij"), -1).reshape(-1, 3)
            s, b = head.sculpt(), human.body({})
            return dict(a=np.concatenate([s(q) for q in np.array_split(full(A), 12)]).reshape([len(x) for x in A]).astype(np.float32),
                        b=np.concatenate([b(place(q)) / CM for q in np.array_split(full(B), 6)]).reshape([len(x) for x in B]).astype(np.float32))
        g = head.store("solid", (head._source(), 2), make)
        _mem["grid"] = [(g["a"], np.array([x[0] for x in A]), .3), (g["b"], np.array([x[0] for x in B]), 1.0)]

    def look(D, lo, h, Q):
        f = (Q - lo) / h
        c = np.clip(f, 0, np.array(D.shape) - 1.001)
        out = np.linalg.norm(f - c, axis=1) * h * .7                # beyond the grid: farther away
        i = c.astype(int)
        f = c - i
        for k in range(8):
            a, b, d = k >> 2 & 1, k >> 1 & 1, k & 1
            out = out + D[i[:, 0] + a, i[:, 1] + b, i[:, 2] + d] * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if d else 1 - f[:, 2])
        return out
    Q = half(P)
    (D, lo, h), (D2, lo2, h2) = _mem["grid"]
    a = look(D, lo, h, Q)
    m = Q[:, 2] < -7
    if m.any():
        a[m] = np.minimum(a[m], look(D2, lo2, h2, Q[m]) - cloth * step(Q[m][:, 2], -10, -15))
    return a


def normal(P, fn=None, e=.12):
    fn = fn or solid
    d = fn(P)
    return unit(np.stack([fn(P + np.eye(3)[i] * e) - d for i in range(3)], 1)), d


def outside(C, gap=0.0, rounds=4):
    """pushes points out of head and torso until they are gap (number or per point) away"""
    C = np.array(C, float)
    S = C.shape
    C = C.reshape(-1, 3)
    g = np.broadcast_to(np.asarray(gap, float), S[:-1]).ravel()
    for _ in range(rounds):
        n, d = normal(C)
        C = C + n * np.maximum(g - d, 0)[:, None]
    return C.reshape(S)


def halved(field):
    """a field for the left half, mirrored exactly: gives a sharp centre parting"""
    def fn(P):
        t = field(half(P))
        return t * np.stack([np.ones(len(P)), np.where(P[:, 1] < 0, -1, 1), np.ones(len(P))], 1)
    return fn


def comb(anchors, rho=3.4, mirror=True, sharp=False):
    """direction of the hair from a few combed places [(x, y, z, dx, dy, dz)]; both sides unless mirror=False; sharp: with a centre parting"""
    A = np.array(anchors, float)
    A[:, 3:] = unit(A[:, 3:])
    if mirror and sharp:
        return halved(comb(A, rho, False))
    if mirror:
        A = np.concatenate([A, A * (1, -1, 1, 1, -1, 1)])

    def fn(P):
        d2 = ((P[:, None] - A[None, :, :3]) ** 2).sum(2)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * rho ** 2))
        return unit((w @ A[:, 3:]) / w.sum(1, keepdims=True))
    return fn


NATURAL = [(0, 0, 13, 1, 0, 0), (4, 2, 11.5, 1, .15, -.2), (8, 1, 8.8, .8, .1, -.6), (-4, 1, 12.5, .7, .3, -.1), (0, 5.5, 10.5, .5, .6, -.7), (6, 5, 7.5, .4, .5, -.8), (0, 7.4, 6, .15, .1, -1),
           (5, 6, 4.5, -.1, .1, -1), (2, 6.8, 1, -.05, 0, -1), (-4, 6.5, 3, -.25, 0, -1), (-7.5, 1.5, 10, -.6, .3, -.9), (-8, 4, 6, -.3, .2, -1), (-9.7, 1, 4, 0, .1, -1), (-7.5, 2, -4, .1, -.15, -1)]
BACK = [(8, 0, 8.6, -.8, 0, .7), (7, 3, 8.2, -.9, .1, .3), (4, 0, 11.8, -1, 0, .2), (0, 0, 13, -1, 0, 0), (0, 5, 10.5, -1, .3, -.4), (6, 5.3, 6, -1, .3, -.1), (0, 7.4, 5, -1, 0, -.45), (3.5, 6.6, 3, -.9, .2, -.5), (-5, 0, 12, -1, 0, -.6),
        (-5, 6, 4, -.6, -.1, -.8), (-8.5, 0, 8.5, -.5, 0, -1), (-9.7, 0, 3.5, 0, 0, -1), (-7.5, 2.5, -3.5, .1, -.2, -1)]


def grow(p, n, L, field, k=7, lift=.35, layer=.6, stiff=.45, droop=.0, noise=.08, hold=.35, seed=0, solid_=None, ramp=1.6):
    """strands from the points p with normals n and lengths L (cm) along a combing field, over the solid head.
    lift: how steep they rise, layer: thickness of the hair (number or per strand), hold: 1 = lies flat on its layer, droop: gravity"""
    rng = np.random.default_rng(seed)
    N = len(p)
    fn = solid_ or solid
    L = np.broadcast_to(np.asarray(L, float), (N,))
    lift = np.broadcast_to(np.asarray(lift, float), (N,))[:, None]
    seg = L / (k - 1)
    t = field(p)
    t = unit(t - n * (t * n).sum(1, keepdims=True))
    d = unit(n * lift + t * (1 - lift) + rng.normal(0, noise, (N, 3)))
    lay = np.broadcast_to(np.asarray(layer, float), (N,)) * (.12 + .88 * rng.random(N) ** .8)
    P = np.empty((N, k, 3))
    P[:, 0] = p - n * .06
    c, gone, g = p.copy(), np.zeros(N), n
    for i in range(1, k):
        t = field(c)
        t = unit(t - g * (t * g).sum(1, keepdims=True))
        w = t + np.array([0, 0, -1.0]) * droop * i / (k - 1) + rng.normal(0, noise, (N, 3))
        d = unit(d * stiff + unit(w) * (1 - stiff))
        q = c + d * seg[:, None]
        gone = gone + seg
        g, s = normal(q, fn)
        want = lay * np.clip(gone / np.maximum(lay * ramp, .05), 0, 1)
        push = np.where(s < want, want - s, (want - s) * hold * np.minimum(1, gone / 1.5))
        q = q + g * push[:, None]
        d = unit(d * .4 + unit(q - c) * .6)
        c = q
        P[:, i] = c
    return P


def clump(P, size=30, amount=.6, power=1.3, seed=0, spread=.0):
    """strands of a tuft run together towards the tip. size: strands per tuft"""
    if len(P) < size:
        return P
    rng = np.random.default_rng(seed + 5)
    m = max(2, len(P) // size)
    c = rng.choice(len(P), m, replace=False)
    R = P[:, 0]
    a = np.concatenate([((q[:, None] - R[c][None]) ** 2).sum(2).argmin(1) for q in np.array_split(R, max(1, len(R) * m // 4000000 + 1))])
    G = P[c][a]
    u = np.linspace(0, 1, P.shape[1])[None, :, None] ** power
    am = np.broadcast_to(np.asarray(amount, float), (len(P),)) * rng.uniform(.7, 1.0, len(P))
    off = P - G
    if spread:
        G = G + (rng.normal(0, spread, (m, 1, 3)))[a] * u
    return G + off * (1 - am[:, None, None] * u)


def along(P):
    """length from the root to every point"""
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)


def curl(P, amp=.3, wave=2.0, seed=0, tuft=25, start=.6, flat=.0, loose=.25):
    """waves or ringlets: amp radius in cm, wave length of one turn in cm; tufts of strands curl together; flat 1 = wave in one plane"""
    rng = np.random.default_rng(seed + 9)
    n, k = P.shape[:2]
    m = max(1, n // tuft)
    c = P[rng.choice(n, m, replace=False), 0]
    a = np.concatenate([((q[:, None] - c[None]) ** 2).sum(2).argmin(1) for q in np.array_split(P[:, 0], max(1, n * m // 4000000 + 1))])
    ph, wv, am, sg = (rng.random(m) * 6.28)[a] + rng.normal(0, loose, n), (wave * rng.uniform(.75, 1.3, m))[a], (amp * rng.uniform(.7, 1.25, m))[a] * rng.uniform(.8, 1.2, n), np.where(rng.random(m) < .5, -1, 1)[a]
    s = along(P)
    T = unit(np.gradient(P, axis=1))
    A = unit(np.cross(T, np.broadcast_to([.3, .2, 1.0], T.shape)))
    B = np.cross(T, A)
    f = 2 * np.pi * s / wv[:, None] + ph[:, None]
    r = am[:, None] * step(s, 0, start)
    return P + A * (r * np.cos(f))[..., None] + B * (r * np.sin(f) * sg[:, None] * (1 - flat))[..., None]


def frizz(P, amp=.1, seed=0, power=1.0):
    """irregular bends, stronger towards the tip"""
    rng = np.random.default_rng(seed + 3)
    u = np.linspace(0, 1, P.shape[1])[None, :, None] ** power
    return P + rng.normal(0, amp, P.shape) * u


def shorten(P, frac):
    """keeps the first part (0..1) of every strand"""
    n, k = P.shape[:2]
    x = np.clip(np.asarray(frac, float).reshape(-1, 1) * np.linspace(0, 1, k)[None] * (k - 1), 0, k - 1 - 1e-6)
    i = x.astype(int)
    f = (x - i)[..., None]
    r = np.arange(n)[:, None]
    return P[r, i] * (1 - f) + P[r, np.minimum(i + 1, k - 1)] * f


def cut_at(P, z, jitter=.4, seed=0):
    """cuts all strands at the height z (cm; number or function of the points)"""
    rng = np.random.default_rng(seed + 13)
    zz = (z(P.reshape(-1, 3)).reshape(P.shape[:2]) if callable(z) else np.full(P.shape[:2], float(z))) + rng.normal(0, jitter, (len(P), 1))
    below = P[:, :, 2] < zz
    k = P.shape[1]
    first = np.where(below.any(1), below.argmax(1), k - 1)
    return shorten(P, np.maximum(first, 1) / (k - 1))


# ---------------------------------------------------------------- hats
def cover_line(cover, P):
    """height of the hat's edge (cm) at the points"""
    a = azimuth(P)
    s = .5 - .5 * np.cos(np.radians(np.clip(a, 0, 180) * 2))
    return np.where(a < 90, cover["front"] * (1 - s) + cover["side"] * s, cover["back"] * (1 - s) + cover["side"] * s)


def under(P, cover, thick=.22, margin=.35):
    """hair under a hat: strands that never come out are left out, the others lie flat on the head above the edge"""
    if cover is None or not len(P):
        return P
    n, k = P.shape[:2]
    Q = P.reshape(-1, 3)
    z = Q[:, 2] - cover_line(cover, Q)
    out = (z.reshape(n, k) < -.1).any(1) | (z.reshape(n, k)[:, 0] < margin)
    P, Q, z = P[out], Q.reshape(n, k, 3)[out].reshape(-1, 3), z.reshape(n, k)[out].ravel()
    if not len(P):
        return P
    g, s = normal(Q, form())
    Q = Q - g * (np.maximum(s - thick, 0) * step(z, -.5, .25))[:, None]
    return Q.reshape(P.shape)


# ---------------------------------------------------------------- locks, plaits, rolls
def bundle(C, R, n=300, k=None, seed=0, twist=0.0, flat=1.0, hollow=.55, up=None, ends=.12, fuzz=.03):
    """strands that run along the line C (m, 3) inside a lock of radius R (number or per point). hollow: 1 = only on the surface"""
    rng = np.random.default_rng(seed)
    C = np.asarray(C, float)
    k = k or len(C)
    R = np.broadcast_to(np.asarray(R, float), (len(C),))
    T, S, N = frames(C, up)
    a = rng.random(n) * 2 * np.pi
    q = (hollow + (1 - hollow) * rng.random(n)) ** .5 * rng.uniform(.93, 1.05, n)
    s0, s1 = rng.random(n) * ends * .4, 1 - rng.random(n) * ends
    x = (s0[:, None] + (s1 - s0)[:, None] * np.linspace(0, 1, k)[None]) * (len(C) - 1)
    i = np.minimum(x.astype(int), len(C) - 2)
    f = (x - i)
    lerp = lambda A: A[i] * (1 - f[..., None]) + A[i + 1] * f[..., None]
    r = R[i] * (1 - f) + R[i + 1] * f
    t = a[:, None] + np.radians(twist) * x / (len(C) - 1)
    P = lerp(C) + lerp(S) * (np.cos(t) * r * q[:, None])[..., None] + lerp(N) * (np.sin(t) * r * q[:, None] * flat)[..., None]
    return P + rng.normal(0, fuzz, P.shape) * np.linspace(.3, 1, k)[None, :, None]


def lock(h, C, R, n=300, mat="hair", body=False, core=.86, seg=10, **kw):
    """one solid lock on Hair h: dark tube inside, strands outside"""
    C = np.asarray(C, float)
    R = np.broadcast_to(np.asarray(R, float), (len(C),))
    h.mesh(tube(C, np.maximum(R * core, .02), seg, "dark"), body=body)
    return h.add(bundle(C, R, n, **kw), .017, mat, body=body)


def plait(h, C, w, period=None, n=150, strands_=3, mat="hair", body=False, seed=0, depth=.13, r=.27, fuzz=.035, tail=0):
    """a plait along C, w wide (number or per point; cm); tail: loose end of that length"""
    C = np.asarray(C, float)
    L = along(C[None])[0]
    m = max(24, int(L[-1] / .28))
    w = np.interp(np.linspace(0, L[-1], m), L, np.broadcast_to(np.asarray(w, float), (len(C),)))
    C = path(C, m)
    T, S, N = frames(C)
    s = np.linspace(0, L[-1], m)
    period = period or float(np.mean(w)) * 2.1
    for j in range(strands_):
        t = 2 * np.pi * (s / period + j / strands_)
        q = C + S * (np.sin(t) * w * .30)[:, None] + N * (np.sin(2 * t) * w * depth)[:, None]
        h.mesh(tube(q, np.maximum(w * r, .02) * .93, 8, "dark"), body=body)
        h.add(bundle(q, w * r * 1.04, n, k=min(m, 48), seed=seed + j, twist=160, hollow=.9, fuzz=fuzz, ends=.7), .015, mat, body=body)
    if tail:
        e = unit(C[-1] - C[-4])
        q = np.stack([C[-1] + e * x for x in np.linspace(0, tail, 6)])
        h.add(bundle(q, np.interp(np.linspace(0, 1, 6), (0, .15, .5, 1), (.5, .4, .55, .25)) * w[-1] * .55, n, seed=seed + 9, hollow=0, fuzz=.05, ends=.5), .015, mat, body=body)
    return h


def roll(h, c, axis, length, r=.9, n=260, mat="hair", turns=1.25, seed=0):
    """a horizontal curl (18th century side curl) round the axis at c"""
    rng = np.random.default_rng(seed)
    A = frame(axis)
    x = (rng.random(n) - .5) * length
    a0 = rng.random(n) * 6.28
    k = 14
    t = a0[:, None] + np.linspace(0, turns * 2 * np.pi, k)[None]
    rr = r * rng.uniform(.80, 1.02, n)[:, None] * np.linspace(.97, 1.02, k)[None]
    P = np.stack([np.repeat(x[:, None], k, 1) + rng.normal(0, .02, (n, k)), np.cos(t) * rr, np.sin(t) * rr], -1) @ A.T + c
    pr = [(r * .45, -length / 2), (r * .80, -length / 2), (r * .84, -length * .2), (r * .84, length * .2), (r * .80, length / 2), (r * .45, length / 2), (r * .45, -length / 2)]
    h.mesh(lathe(pr, 20, "dark", axis="x").xf(A).move(*c))
    return h.add(P, .017, mat)


def gather(p, n, T, k=10, r=.8, lay=.5, seed=0, fuzz=.02, over=True, field=None):
    """hair combed tight over the head from the roots to a tie at T (cm); r: radius of the bunch there; over: passes above the ears; field: combed that way first"""
    rng = np.random.default_rng(seed)
    f = form()
    T = np.asarray(T, float)
    a, b = unit(p - f.c), unit((T - f.c)[None])
    q = rng.random(len(p)) ** .5 * r
    t = rng.random(len(p)) * 6.28
    A = frame(T - f.c)
    end = T + A[:, 1] * (np.cos(t) * q)[:, None] + A[:, 2] * (np.sin(t) * q)[:, None]
    ly = np.broadcast_to(np.asarray(lay, float), (len(p),)) * (.15 + .85 * rng.random(len(p)) ** .8)
    m = unit(a + b)
    if field is not None:
        m = unit(a * .55 + field(p) * .75 + b * .25)
    elif over and T[2] < 6:                                     # hair in front of the ears goes round above them
        w = (step(azimuth(p), 125, 85) * step(p[:, 2], 8, 4))[:, None]
        m = unit(m * (1 - w) + unit(np.stack([0 * t - 2.6, np.sign(p[:, 1]) * 7.4, 0 * t + 5.0], 1) - f.c) * w)
    m = 2 * m - .5 * (a + b)
    out = np.empty((len(p), k, 3))
    for i, x in enumerate(np.linspace(0, 1, k)):
        d = unit(a * (1 - x) ** 2 + m * 2 * x * (1 - x) + b * x * x)
        R = f.look(f.T, np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2], -1, 1)))
        P = f.c + d * (R + ly * np.sin(min(1, x * 1.6) * np.pi / 2))[:, None]
        w = step(x, .62, 1.0)
        out[:, i] = P * (1 - w) + end * w + (rng.normal(0, fuzz, P.shape) if 0 < i < k - 1 else 0)
    out[:, 0] = p - n * .06
    return out


# ---------------------------------------------------------------- brows and lashes
def brows(thick=1.0, n=620, length=.8, seed=0, angry=0.0, r=.0095, mat="hair"):
    rng = np.random.default_rng(seed)
    p, no = roots(lambda q: head.brow_mask(q, thick)[0], n, seed)
    _, s, t = head.flat(p, head.BROW)
    C = path(head.BROW, 60)
    D = unit(np.gradient(C, axis=0))
    d = D[np.clip((t * 59).astype(int), 0, 59)] * np.stack([np.ones(len(p)), np.sign(p[:, 1]), np.ones(len(p))], 1)
    a = np.radians(np.interp(t, (0, .12, .35, .65, 1), (66, 40, 18, 5, -8)) - s * 50 + rng.normal(0, 9, len(p)))
    up = np.cross(no, d) * np.sign(p[:, 1:2])
    up = np.where(up[:, 2:] < 0, -up, up)
    d = unit(d * np.cos(a)[:, None] + up * np.sin(a)[:, None])
    L = length * np.interp(t, (0, .2, .6, 1), (.75, 1.0, .95, .6)) * rng.uniform(.65, 1.1, len(p))
    k = 4
    u = np.linspace(0, 1, k)
    lift = rng.uniform(.10, .30, len(p))
    P = p[:, None] + (d * L[:, None])[:, None] * u[None, :, None] + no[:, None] * (L * lift)[:, None, None] * np.sin(u * 2.2)[None, :, None] - no[:, None] * .03 * (u[None, :, None] == 0)
    P[:, :, 2] -= (np.abs(L) * .18)[:, None] * u[None] ** 2 * step(t, .1, .5)[:, None]
    return Hair().add(P, r, mat, tip=.35, root=.9)


def lashes(length=1.0, seed=0, color="#0d0908"):
    rng = np.random.default_rng(seed)
    out = []
    E, EW = head.E, head.EW
    for s in (-1, 1):
        for up, n, l in ((1, 80, .72 * length), (0, 30, .30 * length)):
            q = np.linspace(-.80, .97, n) + rng.normal(0, .01, n)
            y, z = q * EW, (head.LU(q) + .015 if up else head.LL(q) - .015)
            x = np.sqrt(np.maximum((1.375 if up else 1.335) ** 2 - y * y - z * z, .05))
            b = np.stack([x, y, z], 1)
            f = unit(b * (1.0, .55, .2) + (.45, 0, 0))
            g = unit(f + np.stack([0 * q, .35 * q + rng.normal(0, .10, n), np.full(n, .18 if up else -.65) + rng.normal(0, .08, n)], 1))
            L = l * rng.uniform(.65, 1.1, n) * np.interp(q, (-.8, -.3, .5, 1), (.55, .9, 1.05, .9))
            u = np.linspace(0, 1, 5)
            P = b[:, None] + (g * L[:, None])[:, None] * u[None, :, None] + np.array([0, 0, 1.0]) * ((.55 if up else -.10) * L)[:, None, None] * u[None, :, None] ** 2.2
            P[:, :, 0] -= (.12 * L)[:, None] * u[None] ** 3
            out.append((P + E) * (1, s, 1))
    return Hair().add(np.concatenate(out), .0070, colors(color)["hair"], tip=.15, root=1.0)


# ---------------------------------------------------------------- hair styles
class Opt:
    """what a style needs to know"""

    def __init__(self, seed=0, cover=None, line=0.0, recede=0.0, bald=0.0, length=1.0, dense=1.0, **kw):
        self.seed, self.cover, self.line, self.recede, self.bald, self.length, self.dense, self.kw = seed, cover, line, recede, bald, length, dense, kw
        self.rng = np.random.default_rng(seed + 1)

    def get(self, k, d):
        v = self.kw.get(k)
        return d if v is None else v

    def density(self, q):
        m = head.scalp_mask(q, self.line, self.recede)
        if self.bald:                                           # thin crown, the fringe stays
            top = 13.6 - 7.4 * self.bald + 1.6 * step(azimuth(q), 100, 170)
            m = m * (1 - step(q[:, 2], top - 1.2, top + 1.0) * min(1, .6 + self.bald * .5))
        return m

    def show(self, q, margin=1.0):
        """1 where a hat lets the hair out"""
        return 1.0 if not self.cover else step(q[:, 2] - cover_line(self.cover, q), margin + .5, margin - .3)

    def roots(self, n, zone=None, margin=1.0):
        """roots on the scalp (fewer where a hat hides them)"""
        z = zone or (lambda q: 1.0)
        v = head.template(1.0)["v"]
        a, b = (self.density(v) * z(v)).sum(), (self.density(v) * z(v) * self.show(v, margin)).sum()
        return roots(lambda q: self.density(q) * z(q) * self.show(q, margin), int(n * self.dense * np.clip(b / max(a, 1e-6), .03, 1)), self.seed)

    def add(self, h, P, r=.016, mat="hair", **kw):
        return h.add(under(P, self.cover), r, mat, **kw)

    def cap(self, h, thick, zone=None):
        """dark underlayer in thick hair, so that nothing shines through. thick: cm, number or function of base points"""
        t = head.template(1.0)
        v, f = t["v"], t["f"]
        m = self.density(v) * (zone(v) if zone else 1) * self.show(v, .8)
        g = (m[f] > .3).all(1)
        if g.any():
            th = (thick(v) if callable(thick) else thick) * step(m, .35, .95) * step(head.scalp_depth(v, self.line, self.recede), .1, 2.4)
            h.mesh(Part(v + t["n"] * (th + .012)[:, None], f, mat="dark").keep(g), "hair base")
        return h

    def tint(self, amount=.8, zone=None):
        q = head.template(1.0)["v"]
        return self.density(q) * amount * (zone(q) if zone else 1)


FORWARD = comb(NATURAL)
SLICK = comb(BACK)
DOWN = [(0, 0, 13.2, 0, 1, 0), (6, .5, 10.8, .25, 1, -.15), (8.4, .8, 8.6, .1, 1, -.35), (7.4, 3.5, 7.6, -.3, .75, -1), (3, 3, 12, .05, 1, -.35), (-4, 1.5, 12.5, -.35, .7, -.35), (-7.5, 1, 9.8, -.6, .25, -1), (5.8, 5.4, 6.4, -.35, .3, -1),
        (0, 5.8, 10, -.05, .75, -1), (0, 7.4, 6, -.15, .1, -1), (3.6, 6.6, 3.0, -.25, .1, -1), (-4.5, 6.4, 6, -.1, 0, -1), (-8, 4, 6, -.2, .1, -1), (-9.7, 1, 4, 0, 0, -1), (-7.5, 3, -4, 0, .1, -1), (0, 7.6, -6, 0, 0, -1), (0, 10, -20, 0, 0, -1), (-12, 5, -20, 0, 0, -1), (3, 10, -30, 0, 0, -1)]
PARTED = comb(DOWN, sharp=True)


def side_part(at=3.0, side=1, up=.25, back=.3):
    """combed over from a parting on the left (side=1) or right"""
    A = comb([(8.4, 1.8, 8.5, -back, -1, up + .15), (8.0, -1.5, 8.6, -back, -1, up), (6.6, -4.4, 8.0, -.6, -.6, -.5), (3, 1.5, 12.2, -.15, -1, .12), (3, -3, 11.6, -.25, -1, -.4), (-2, 0, 13, -.4, -1, -.05), (0, -5.6, 10, -.35, -.5, -1), (-6, 0, 11.6, -.7, -.5, -.6),
              (4.6, -6.0, 5.0, -.65, -.1, -.8), (0, -7.4, 5, -.5, 0, -1), (-5, -6, 6, -.4, .1, -1), (-9, -2, 7.5, -.3, 0, -1), (-9.7, 0, 3.5, 0, 0, -1), (-7.5, -2, -4, .1, .15, -1), (2, -6.8, 0, -.1, 0, -1)], mirror=False)
    B = comb([(8.0, 3.6, 8.0, -.5, .8, -.4), (5, 5.0, 8.6, -.45, .6, -.8), (0, 5.4, 10.5, -.4, .7, -.9), (4.6, 6.0, 5.0, -.65, .1, -.8), (0, 7.4, 5, -.5, 0, -1), (-6, 3.4, 10.4, -.6, .4, -.9), (-5, 6, 6, -.4, -.1, -1), (-9.2, 2.5, 6, -.2, 0, -1), (-7.5, 3, -4, .1, -.15, -1),
              (2, 6.8, 0, -.1, 0, -1)], mirror=False)

    def fn(P):
        Q = P * (1, side, 1)
        w = step(Q[:, 1] - at - .12 * np.minimum(Q[:, 0], 0), -.05, .05) * step(Q[:, 0], -6.5, -4.5)
        t = A(Q) * (1 - w)[:, None] + B(Q) * w[:, None]
        return unit(t) * (1, side, 1)
    return fn


def short(o, top=4.0, side=2.4, nape=None, field=FORWARD, n=9500, z=(4.6, 9.0), lift=.34, layer=1.4, clumps=.55, size=22, messy=.12, stiff=.45, hold=.3, droop=0.0, r=.0155, base=.4, scalp=.8, wave=None, k=7, mat="hair", burns=0.0, tip=.4):
    """cut hair: lengths in cm on top, at the sides and at the nape; z: where sides turn into top; wave=(radius, length of a turn)"""
    nape = side * .6 if nape is None else nape
    zone = None

    def lengths(q):
        a = azimuth(q)
        l = side + (top - side) * step(q[:, 2], *z)
        l = l + (nape - l) * step(a, 105, 140) * step(q[:, 2], 2.5, -3.5)
        l = l * (.45 + .55 * step(o.density(q), .3, 1)) * o.length
        return l * (1 + burns * bell((a - 80) / 14) * step(q[:, 2], 3.5, 1))
    h = Hair()
    p, no = o.roots(int(n), zone)
    L = lengths(p) * o.rng.uniform(.75, 1.12, len(p))
    P = grow(p, no, L, field, k=k, lift=lift, layer=np.minimum(layer, .7 * L), noise=messy, stiff=stiff, hold=hold, droop=droop, seed=o.seed)
    if wave:
        P = curl(P, wave[0], wave[1], o.seed, start=1.5, loose=.35)
    P = clump(P, size, clumps, 1.1, o.seed, spread=.05 * messy * 10)
    o.add(h, frizz(P, .10 * messy, o.seed), r, mat, tip=tip)
    if base * layer > .12:
        o.cap(h, lambda q: base * np.minimum(lengths(q), layer))
    h.scalp = o.tint(scalp)
    return h


def shaved(o, L=.12, tone=.30):
    h = Hair()
    p, no = o.roots(6500)
    h.scalp = o.tint(tone)
    if not len(p):
        return h
    P = grow(p, no, L * o.rng.uniform(.6, 1.2, len(p)), FORWARD, k=3, lift=.5, layer=.1, seed=o.seed)
    return o.add(h, P, .008, root=1, tip=.8)


def coils(o, thick=.7, n=15000, amp=.09, wave=.34, tuft=5, base=.55, side=None, zone=None, scalp=.9, k=11, shape=None):
    """tightly coiled hair standing thick cm off the head"""
    def th(q):
        t = thick if side is None else side + (thick - side) * step(q[:, 2], 4, 9)
        t = t * (.35 + .65 * step(o.density(q), .4, 1)) * o.length
        return t * (shape(q) if shape else 1)
    h = Hair()
    p, no = o.roots(n, zone)
    t = th(p) * o.rng.uniform(.72, 1.06, len(p))
    c = clump_dirs(p, no, 12, .35, o.seed)
    u = np.linspace(0, 1, k)[None, :, None]
    P = p[:, None] - no[:, None] * .05 + c[:, None] * t[:, None, None] * u
    P[:, :, 2] -= .10 * thick * u[:, :, 0] ** 2 * step(thick, 2, 6)
    P = curl(P, amp, wave, o.seed, tuft=tuft, start=.25, loose=.5)
    o.add(h, frizz(P, amp * .45, o.seed), .0135, tip=.7, root=1)
    o.cap(h, lambda q: base * th(q), zone)
    h.scalp = o.tint(scalp, zone)
    return h


def clump_dirs(p, n, size, amount, seed):
    """normals bent a little, the same way within every tuft"""
    rng = np.random.default_rng(seed + 21)
    m = max(2, len(p) // size)
    c = p[rng.choice(len(p), m, replace=False)] if len(p) else p
    if not len(p):
        return n
    a = np.concatenate([((q[:, None] - c[None]) ** 2).sum(2).argmin(1) for q in np.array_split(p, max(1, len(p) * m // 4000000 + 1))])
    return unit(n + rng.normal(0, amount, (m, 3))[a] + rng.normal(0, amount * .25, n.shape))


# ---------------------------------------------------------------- pieces for tied hair
def hang_line(a, L, out=(0, 0, 0), k=26, gap=1.0, sway=0.0, cloth=1.4):
    """a line that falls from the point a (cm) for L cm over neck, back or chest, gap cm off the body; out: first direction"""
    P = [np.asarray(a, float)]
    d = unit(np.asarray(out, float) + (0, 0, -.25))
    s = L / (k - 1)
    for i in range(1, k):
        d = unit(d * .55 + np.array([0, sway * np.sin(i * .5), -1.0]) * .45)
        q = P[-1] + d * s
        n, e = normal(q[None], lambda X: solid(X, cloth))
        if e[0] < gap:
            q = q + n[0] * (gap - e[0])
        d = unit(q - P[-1])
        P.append(q)
    P = np.array(P)
    for _ in range(3):
        P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
    return P


def tied(o, h, T, n=8500, r=.8, lay=.45, front=0.0, zone=None, scalp=.75, base=.22, messy=.02, mat="hair", line=.55):
    """all hair combed tight to a tie at T (cm); front: extra height of the hair over the forehead"""
    p, no = o.roots(n, zone)
    if len(p):
        ly = lay + front * bell((azimuth(p)) / 42) * step(p[:, 2], 6, 9)
        P = gather(p, no, T, r=r, lay=ly, seed=o.seed, fuzz=messy)
        P = clump(P, 26, .35, .8, o.seed)
        o.add(h, P, .0165, mat, tip=.9)
    if base:
        o.cap(h, lambda q: base + .6 * front * bell(azimuth(q) / 42) * step(q[:, 2], 6, 9), zone)
    h.scalp = np.maximum(h.scalp if h.scalp is not None else 0, o.tint(scalp, zone))
    return h


def cord(h, C, r=.25, mat="silk #17130f", turns=None, body=False, seg=6):
    """a tie: ring of cord round the hair at C[0] with direction C[1]-C[0] and radius given by turns=(number, radius)"""
    n, R = turns or (3, 1.0)
    A = frame(np.asarray(C[1], float) - C[0])
    t = np.linspace(0, 2 * np.pi * n, 22 * n)
    x = (t / (2 * np.pi) - n / 2) * r * 1.8
    P = np.stack([x, np.cos(t) * R, np.sin(t) * R], 1) @ A.T + C[0]
    return h.mesh(tube(P, r, seg, mat), "hair tie", body)


def bow(h, at, back, mat="silk #17130f", size=3.2, width=1.7, tails=9.0, body=True, up=(0, 0, 1)):
    """ribbon tied in a bow at the point at; back: direction it faces"""
    A = np.stack([np.cross(np.asarray(up, float), unit(np.asarray(back, float))), np.asarray(up, float), unit(np.asarray(back, float))], 1)      # side, up, out
    def strip(P, w, up2):
        T = unit(np.gradient(P, axis=0))
        S = unit(np.cross(T, up2))
        w = np.broadcast_to(w, (len(P),))
        G = np.stack([P + S * (w * x)[:, None] + up2 * (.05 * np.cos(x * 5))[..., None] if False else P + S * (w * x)[:, None] for x in np.linspace(-.5, .5, 5)], 1)
        return grid(G, mat=mat).solid(.05, 0)
    for s in (-1, 1):
        L = path([(0, 0, .15), (.55 * s * size, .25 * size, .75), (1.02 * s * size, .16 * size, .75), (1.1 * s * size, -.06 * size, .5), (.6 * s * size, -.10 * size, .25), (0, 0, .3)], 22)
        h.mesh(strip(L @ A.T + at, np.interp(np.linspace(0, 1, 22), (0, .3, .5, .75, 1), (.45, 1, 1.05, 1, .45)) * width, A[:, 2] * .3 + A[:, 1]), "ribbon", body)
        q = hang_line(np.asarray(at) + A @ np.array([.25 * s, -.1, .35]), tails * (1 + .15 * s), out=A @ np.array([.5 * s, -.3, .4]), k=16, gap=.45)
        h.mesh(strip(q, np.interp(np.linspace(0, 1, 16), (0, .25, 1), (.45, .9, 1.0)) * width, A[:, 2]), "ribbon", body)
    k = ball(.62, mat, 14, (.75, 1.0, .85)).xf(np.stack([A[:, 2], A[:, 0], A[:, 1]], 1)).move(*(np.asarray(at) + A[:, 2] * .35))
    return h.mesh(k, "ribbon", body)


def coil(h, at, axis, R=1.7, r=.85, turns=1.75, n=420, mat="hair", seed=0, rise=.75):
    """hair wound into a knot at the point at, standing along axis"""
    A = frame(axis)
    t = np.linspace(0, turns * 2 * np.pi, int(26 * turns))
    u = t / t[-1]
    rr = R - r * .75 + (.10 - R + r) * u ** 1.6 * .8
    P = np.stack([.25 * r + u * rise * r * 1.6, np.cos(t) * rr, np.sin(t) * rr], 1) @ A.T + at
    w = np.interp(u, (0, .1, .7, 1), (.75, 1, .95, .55)) * r
    h.mesh(tube(P, w * .90, 10, "dark"), "knot")
    h.mesh(ball(1.0, "dark", 14, (r * 1.0, R * .72, R * .72)).xf(A).move(*(np.asarray(at) + A[:, 0] * r * .5)), "knot")
    return h.add(bundle(P, w, n, k=len(P), seed=seed, hollow=.92, fuzz=.02, twist=120), .017, mat, tip=.9)


def rope_(h, C, r, n=46, period=1.5, mat="hair", body=False, seed=0, seg=6, fuzz=.03, tip=.5):
    """one thin plait or twist along C, r thick (number or per point)"""
    C = np.asarray(C, float)
    s = along(C[None])[0]
    m = max(8, int(s[-1] / (period * .22)))
    x = np.linspace(0, s[-1], m)
    Q = np.stack([np.interp(x, s, C[:, i]) for i in range(3)], 1)
    R = np.interp(x, s, np.broadcast_to(np.asarray(r, float), (len(C),))) * (.86 + .20 * np.abs(np.sin(np.pi * x / period)))
    h.mesh(tube(Q, R * .9, seg, "dark"), "plaits", body)
    a = bundle(Q, R, n // 2, k=min(m, 40), seed=seed, hollow=.95, fuzz=fuzz, twist=360 * s[-1] / period / 2.2, ends=.25)
    b = bundle(Q, R, n - n // 2, k=min(m, 40), seed=seed + 1, hollow=.95, fuzz=fuzz, twist=-360 * s[-1] / period / 2.2, ends=.25)
    return h.add(np.concatenate([a, b]), .0135, mat, tip=tip, body=body)


def spread_out(p, d, seed=0, most=200):
    """picks roots that keep d cm distance from each other"""
    keep = []
    for i in range(len(p)):
        if all(((p[i] - p[j]) ** 2).sum() > d * d for j in keep):
            keep.append(i)
            if len(keep) >= most:
                break
    return np.array(keep, int)


def feather(h, a, d, L=14.0, w=2.6, color="#141210", tip="#e8e2d4", at=.78, curve=.12, face=(1, 0, 0), seed=0, body=False, n=150):
    """a real feather: quill at a (cm) in direction d; the last part has the colour tip from at on; barbs are strands"""
    rng = np.random.default_rng(seed)
    d, f = unit(np.asarray(d, float)), np.asarray(face, float)
    side = unit(np.cross(d, f))
    f = np.cross(side, d)
    u = np.linspace(0, 1, 18)
    C = np.asarray(a, float) + d * (u * L)[:, None] + f * (curve * L * u ** 2)[:, None]
    h.mesh(tube(C, np.interp(u, (0, .6, 1), (.10, .07, .02)), 5, "plain #cfc6b0 rough=.4"), "feather", body)
    for c, lo, hi in ((color, .14, at), (tip, at, 1.0)):
        for s in (-1, 1):
            m = max(8, int(n * (hi - lo) * 1.3))
            t = np.linspace(lo, hi, m) + rng.normal(0, .002, m)
            W = w * .5 * np.interp(t, (.12, .22, .6, .85, .95, 1.0), (.35, .8, 1, .9, .55, .12)) * rng.uniform(.95, 1.03, m) * (1 if s > 0 else .8)
            B = np.stack([np.interp(np.clip(t, 0, 1), u, C[:, i]) for i in range(3)], 1)
            k = np.linspace(0, 1, 5)[None, :, None]
            P = B[:, None] + side * s * k * W[:, None, None] + d * k * (W * .75)[:, None, None] - f * (.10 * W)[:, None, None] * k ** 2
            h.add(P, .05, colors(c)["hair"], tip=.5, root=1, body=body)
    return h


def band(h, front=6.6, side=5.6, back=3.6, w=2.6, mat="wool #7a1f22", gap=.45, thick=.16, tie=0.0):
    """a cloth band round the head at the given heights; tie: length of hanging ends at the back"""
    a = np.linspace(0, 2 * np.pi, 73)[:-1]
    f = form()
    s = .5 - .5 * np.cos(2 * a)
    z = np.where(np.cos(a) > 0, front, back) * (1 - s) + side * s
    rows = []
    for e in np.linspace(-.5, .5, 5):
        zz = z + e * w
        lo, hi = np.zeros(72), np.full(72, 16.0)
        U = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        for _ in range(16):
            m = (lo + hi) / 2
            i = f(U * m[:, None] + (-.6, 0, 0) + np.stack([0 * a, 0 * a, zz], 1)) < gap + .10 * np.cos(e * 3)
            lo, hi = np.where(i, m, lo), np.where(i, hi, m)
        rows.append(U * lo[:, None] + (-.6, 0, 0) + np.stack([0 * a, 0 * a, zz], 1))
    h.mesh(grid(np.array(rows), wrap=True, mat=mat).solid(thick, 1), "band")
    if tie:
        b = np.array(rows)[2][36]
        h.mesh(ball(.7, mat, 12, (.6, 1.2, .9)).move(*(b + (-.35, 0, 0))), "band")
        for s in (-1, 1):
            q = hang_line(b + (-.5, .5 * s, -.2), tie * (1 + .12 * s), out=(-.4, .5 * s, -.3), k=14, gap=.6)
            G = np.stack([q + np.array([0, 1.0, 0]) * w * .42 * x + np.array([.10, 0, 0]) * np.cos(x * 6) for x in np.linspace(-1, 1, 5)], 1)
            h.mesh(grid(G, mat=mat).solid(.1, 0), "band", True)
    return h


# ---------------------------------------------------------------- the styles
def loose(o, L=48, n=8500, field=PARTED, layer=1.5, wave=None, cut=None, r=.021, size=46, clumps=.72, messy=.05, front=1.0, base=.45, k=15, zone=None):
    """long hair that falls over ears, shoulders and back"""
    h = Hair()
    p, no = o.roots(n, zone)
    l = L * o.length * o.rng.uniform(.82, 1.06, len(p))
    P = grow(p, no, l, field, k=k, lift=.25, layer=layer, noise=messy, stiff=.5, hold=.45, droop=1.2, seed=o.seed, ramp=1.3)
    if cut is not None:
        P = cut_at(P, cut, .5, o.seed)
    if wave:
        P = curl(P, wave[0], wave[1], o.seed, tuft=size, start=8, loose=.25)
    P = clump(P, size, clumps, .9, o.seed, spread=.25)
    P = outside(P, .10)
    o.add(h, P, r, body=True, tip=.35)
    o.cap(h, base * layer, zone)
    h.scalp = o.tint(.85, zone)
    return h


def mids(o, z=-5.0, n=9000, field=None, L=24, layer=1.6, wave=None, inward=.6, size=40, clumps=.65, r=.019, fringe=None, messy=.05, base=.45, k=13):
    """hair cut at the height z (cm; ear lobe -3, chin -9.5, shoulder -13); inward: ends turn in; fringe: height of a straight cut over the forehead"""
    h = Hair()
    p, no = o.roots(n)
    f0 = field or PARTED
    fr = lambda q: step(azimuth(q), 52, 40) * step(q[:, 2], 5, 7) if fringe is not None else 0 * q[:, 0]

    def f(q):
        t = f0(q)
        c = np.stack([-q[:, 0] - 1, -q[:, 1], 0 * q[:, 0]], 1)
        t = unit(t + unit(c) * (inward * step(q[:, 2], z + 3.5, z + .5))[:, None])
        if fringe is None:
            return t
        w = (step(azimuth(q), 48, 36) * step(q[:, 0], 1, 3))[:, None]
        return unit(t * (1 - w) + FORWARD(q) * w)
    P = grow(p, no, L * np.ones(len(p)), f, k=k, lift=.28, layer=layer, noise=messy, stiff=.5, hold=.4, droop=.8, seed=o.seed, ramp=1.4)
    zz = z if fringe is None else (lambda q: np.where((azimuth(q) < 50) & (q[:, 0] > 0), fringe, z))
    P = cut_at(P, zz, .22, o.seed)
    if wave:
        P = curl(P, wave[0], wave[1], o.seed, tuft=size, start=5, loose=.25)
    P = outside(clump(P, size, clumps, 1.0, o.seed, spread=.12), .08)
    o.add(h, P, r, body=z < -9, tip=.55)
    o.cap(h, base * layer)
    h.scalp = o.tint(.85)
    return h


def soldier_queue(o, tail=24, rolls=1, ribbon="silk #15120f", front=.9, wrap=True, bag=False, bowsize=3.0):
    """18th century: combed back, side curls over the ears, tail in black ribbon on the back"""
    T = np.array([-10.3, 0, -3.2])
    h = tied(o, Hair(), T, 9000, r=.9, lay=.55, front=front, base=.3)
    for i in range(int(rolls)):
        for s in (-1, 1):
            c = np.array([-.2 - .3 * i, 8.35 - .35 * i, 3.2 + 1.75 * i])
            if not o.cover or c[2] < cover_line(o.cover, c[None])[0] + .2:
                roll(h, c * (1, s, 1), (1, 0, .12), 4.6, .98, 240, seed=o.seed + i)
    C = hang_line(T + (-.1, 0, .2), tail * o.length, (-.5, 0, -.6), gap=1.1)
    if bag:                                                     # hair in a black silk bag
        u = np.linspace(0, 1, 14)
        c2 = path(C[:14], 14)
        w = np.interp(u, (0, .12, .5, .9, 1), (1.0, 1.6, 3.6, 3.9, 3.4))
        h.mesh(sweep(c2, ring(16), "silk #15120f", up=(1, 0, 0), scale=np.stack([w, w * .32], 1)), "hair bag", True)
    else:
        R = np.interp(np.linspace(0, 1, len(C)), (0, .1, .75, 1), (.95, .9, .72, .5))
        lock(h, C, R, 320, body=True, seed=o.seed, fuzz=.05)
        if wrap:                                                # ribbon wound round it
            i = int(len(C) * .72)
            t = np.linspace(0, 1, 150)
            K = path(C[:i], 150)
            _, S, N = frames(K)
            a = t * 2 * np.pi * 13
            rr = np.interp(t, (0, 1), (1.02, .84))
            Q = K + S * (np.cos(a) * rr)[:, None] + N * (np.sin(a) * rr)[:, None]
            h.mesh(tube(K, rr * .98, 12, ribbon), "ribbon", True)
            h.mesh(sweep(Q, [(-.42, -.03), (.42, -.03), (.42, .05), (-.42, .05)], ribbon, up=K - Q), "ribbon", True)
    if bowsize:
        bow(h, T + (-1.0, 0, -.2), (-1, 0, .1), ribbon, bowsize, tails=8 if not bag else 5)
    return h


def chonmage(o, length=9.5):
    """samurai: shaved crown, sides and back oiled up into a folded topknot"""
    pate = lambda q: 1 - step(5.0 - np.abs(q[:, 1]), -.25, .25) * step(q[:, 0], -5.0, -4.2) * step(q[:, 2], 5.0, 5.6)
    h = Hair()
    h.scalp = o.tint(.24, lambda q: 1 - pate(q))
    T = np.array([-6.6, 0, 12.3])
    tied(o, h, T, 8000, .75, .55, 0, pate, base=.25, mat="oiled")
    C = path([T, T + (-.9, 0, 1.5), T + (-.3, 0, 2.7), T + (1.9, 0, 2.75), T + (4.6, 0, 1.75), T + (7.2, 0, 1.15)], 26)
    C[8:] = outside(C[8:], .75)
    R = np.interp(np.linspace(0, 1, 26), (0, .15, .5, 1), (.72, .78, .85, 1.15))
    if not o.cover:
        lock(h, C, R, 420, "oiled", seed=o.seed, fuzz=.012, ends=.03, flat=.8, seg=12)
        cord(h, [T + (-.25, 0, .5), T + (-.7, 0, 1.3)], .10, "linen #e4dfd0", (5, .84))
    return h


def topknot(o, T=(-4.2, 0, 13.4), R=1.75, r=.85, tie="silk #17130f", front=.25, axis=(-.35, 0, 1), turns=1.75, mat="hair", lay=.5):
    """all hair up into a knot on top (Korean sangtu, Japanese, Sikh, Maori)"""
    T = np.asarray(T, float)
    h = tied(o, Hair(), T, 9000, r * .9, lay, front, mat=mat)
    if not o.cover:
        cord(h, [T, T + np.asarray(axis)], .16, tie, (2, r * 1.02))
        coil(h, T + unit(np.asarray(axis, float)) * .5, axis, R, r, turns, mat=mat, seed=o.seed)
    return h


def putiki(o, feathers=2, comb_="bone #d9cfb4", long=False):
    """Maori topknot with huia feathers and a comb"""
    T = np.array([-4.6, 0, 13.0])
    h = tied(o, Hair(), T, 9000, .9, .7, .3, messy=.05)
    if o.cover:
        return h
    ax = np.array([-.45, 0, 1.0])
    cord(h, [T, T + ax], .17, "linen #b9a47a", (3, .95))
    coil(h, T + ax * .55, ax, 2.0, 1.05, 1.6, seed=o.seed)
    for i in range(int(feathers)):
        feather(h, T + (-.2 + .5 * i, .9 - 1.5 * i, .8), (-.45 + .25 * i, .35 - .55 * i, 1), 15 - i, 3.0, face=(1, .2, .25), seed=i)
    if comb_:                                                   # heru: a comb stuck in from the side
        n = 9
        a = np.linspace(-1, 1, n)
        top = [(1.55 * np.sin(x * 1.4), 2.4 + 1.25 * np.cos(x * 1.4)) for x in np.linspace(-1, 1, 13)]
        c = plate(top + [(1.45, 1.3), (-1.45, 1.3)], .28, comb_, bevel=.05, plane="xz") + join([tube([(x * 1.3, 0, 1.5), (x * 1.2, 0, -2.0)], [.09, .04], 5, comb_) for x in a])
        c = c + ball(.24, "paua #3f7f86" if False else "plain #2f6f78 rough=.15 coat=1", 10, (1, .6, 1)).move(0, .12, 2.75)
        h.mesh(c.rot("z", 62).rot("x", -14).move(*(T + (.4, -1.5, 1.2))), "comb")
    return h


def qing(o, L=62, w=2.5, tie="silk #7a1a1c"):
    """Qing queue: front half shaved, one long plait down the back"""
    back = lambda q: step(-q[:, 0] + .10 * (q[:, 2] - 8), 1.4, 1.9) * step(azimuth(q), 88, 96)
    h = Hair()
    h.scalp = o.tint(.24, lambda q: 1 - back(q))
    T = np.array([-10.5, 0, 3.2])
    tied(o, h, T, 7500, 1.0, .5, 0, back, base=.28)
    C = hang_line(T + (-.2, 0, .1), L * o.length, (-.8, 0, -.4), k=44, gap=.9)
    plait(h, C, np.interp(np.linspace(0, 1, 44), (0, .1, .7, 1), (.9, 1, .75, .5)) * w, n=170, body=True, seed=o.seed)
    e = unit(C[-1] - C[-3])
    cord(h, [C[-1], C[-1] + e], .13, tie, (6, .62), True)
    h.add(bundle(np.stack([C[-1] + e * x for x in np.linspace(.6, 10, 8)]), np.interp(np.linspace(0, 1, 8), (0, .3, 1), (.4, .75, .5)), 260, seed=3, hollow=0, fuzz=.06, ends=.4), .03, colors("#5a1416")["hair"], body=True)
    return h


def nape_bun(o, T=(-10.2, 0, 3.6), R=2.2, r=1.05, sharp=False, front=.25, axis=(-1, 0, .1), pin=None, turns=1.6, lay=.55, wave=None):
    """hair drawn back into a knot at the back of the head (T: where); sharp: parted in the middle and smoothed over the ears"""
    T = np.asarray(T, float)
    h = tied(o, Hair(), T, 9000, r, lay, front)
    if not o.cover or T[2] < o.cover["back"] - 1:
        coil(h, T + unit(np.asarray(axis, float)) * .2, axis, R, r, turns, seed=o.seed)
        if pin:
            a = T + unit(np.asarray(axis, float)) * 1.1
            h.mesh(tube([a + (0, -4.6, -.5), a + (.2, 4.8, .7)], [.10, .17], 8, pin) + ball(.42, pin, 12).move(*(a + (.2, 5.0, .75))), "pin")
    return h


def isicoco(o):
    """Zulu head ring of a married man, polished black, sewn into short hair"""
    h = coils(o, .32, 13000, amp=.07, wave=.3, scalp=.75, base=.5)
    if o.cover:
        return h
    A = rot("y", -13)
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    C = np.stack([np.cos(a) * 6.5, np.sin(a) * 5.7, 0 * a], 1) @ A.T + (-1.9, 0, 11.0)
    C[:, 2] += .15 * np.cos(2 * a)
    h.mesh(tube(C, .92, 14, "plain #0e0b09 rough=.22 coat=.5 bumpy=.5", closed=True, up=(0, 0, 1)), "head ring")
    return h


def braids(o, L=34, w=2.3, wrap="otter", hairpipes=False, tie="wool #8a1d1c", feather_=None):
    """Plains style: parted in the middle, a braid over each shoulder; wrap: otter, cloth, none"""
    h = Hair()
    p, no = o.roots(8500)
    for s in (-1, 1):
        T = np.array([-1.2, 8.9 * s, -4.4])
        m = p[:, 1] * s > 0
        if m.any():
            P = gather(p[m], no[m], T, r=.85, lay=.55, seed=o.seed + s, over=False, field=PARTED)
            o.add(h, clump(outside(P, .06), 26, .35, .8, o.seed), .0165, tip=.9)
        C = path([T, (.6, 9.6 * s, -9), (3.4, 8.6 * s, -15), (6.0, 7.4 * s, -22), (7.4, 6.8 * s, -4.4 - L * o.length)], 30)
        C = outside(C, 1.2)
        if wrap in ("none", None, ""):
            plait(h, C, np.interp(np.linspace(0, 1, 30), (0, .8, 1), (1, .85, .6)) * w, n=150, body=True, seed=o.seed + s)
            cord(h, [C[-1], C[-1] + (C[-1] - C[-3])], .13, tie, (5, .7), True)
            e = unit(C[-1] - C[-3])
            h.add(bundle(np.stack([C[-1] + e * x for x in np.linspace(.3, 4, 6)]), (.5, .6, .65, .6, .45, .3), 160, seed=5, hollow=0, fuzz=.06, ends=.5), .016, body=True)
        else:
            i = 7
            plait(h, C[:i + 2], np.full(i + 2, w * .95), n=130, body=True, seed=o.seed + s)
            cord(h, [C[i], C[i + 1]], .15, tie, (4, w * .46), True)
            K = path(C[i:], 26)
            K = np.concatenate([K, K[-1] + (K[-1] - K[-2]) * np.arange(1, 5)[:, None] * 1.1])
            R = np.interp(np.linspace(0, 1, len(K)), (0, .08, .8, 1), (.95, 1.15, 1.0, .5)) * w * .52
            if wrap == "otter":
                h.mesh(tube(K, R, 10, "plain #2a1a10 rough=.9"), "braid wraps", True)
                F = bundle(K, R * 1.0, 10, k=len(K), seed=1)     # frame for the fur
                T_, S, N = frames(K)
                rng = np.random.default_rng(o.seed + s)
                q = 5200
                x, a = rng.random(q) * (len(K) - 1.01), rng.random(q) * 6.28
                j = x.astype(int)
                f = (x - j)[:, None]
                c, t = K[j] * (1 - f) + K[j + 1] * f, unit(T_[j])
                nn = S[j] * np.cos(a)[:, None] + N[j] * np.sin(a)[:, None]
                rr = (R[j] * (1 - f[:, 0]) + R[j + 1] * f[:, 0])[:, None]
                u = np.linspace(0, 1, 4)[None, :, None]
                l = rng.uniform(.7, 1.25, q)[:, None, None]
                P = (c + nn * rr * .98)[:, None] + (t[:, None] * u * .9 + nn[:, None] * (u * .55 - .25 * u * u) + rng.normal(0, .07, (q, 1, 3)) * u) * l
                h.add(P, .014, colors("#3d2616")["hair"], tip=.2, root=1, body=True)
            else:
                t = np.linspace(0, 1, 160)
                Q = path(K, 160)
                _, S, N = frames(Q)
                a = t * 2 * np.pi * 11
                rr = np.interp(t, np.linspace(0, 1, len(R)), R)
                h.mesh(tube(Q, rr * .97, 12, tie), "braid wraps", True)
                h.mesh(sweep(Q + S * (np.cos(a) * rr)[:, None] + N * (np.sin(a) * rr)[:, None], [(-.7, -.03), (.7, -.03), (.7, .06), (-.7, .06)], tie, up=S * np.cos(a)[:, None] * -1 + N * -np.sin(a)[:, None]), "braid wraps", True)
        if hairpipes:                                           # a string of long bone beads beside the braid
            q = outside(path([T + (1.5, .3 * s, 1.5), (2.2, 9.4 * s, -9), (5.2, 9.2 * s, -16), (6.6, 8.8 * s, -23)], 40), .8)
            for b in range(5):
                i = 5 + b * 7
                h.mesh(tube(path(q[i:i + 7], 7), np.array([.18, .28, .33, .34, .33, .28, .18]), 8, "bone #e2d8c0"), "hair pipes", True)
                h.mesh(ball(.3, "brass", 10).move(*q[i]), "hair pipes", True)
    o.cap(h, .25)
    h.scalp = o.tint(.85, lambda q: 1 - .8 * bell(q[:, 1] / .16))
    if feather_ and not o.cover:
        feather(h, (-8.6, 1.5, 9.0), (-.35, .25, 1), 24, 4.2, "#e9e4d6", "#17120e", .80, .10, (-1, 0, .3))
        h.mesh(tube([(-9.0, 1.4, 8.2), (-8.7, 1.5, 10.2)], .34, 8, "wool #8a1d1c"), "feather")
    return h


def crest(o, L=5.5, w=1.7, n=5200, lean=(-.35, 0, 0), sides=.18, long_=0.0, mat="hair", roach=False):
    """shaved sides with a stiff ridge of hair from forehead to nape; roach: ornament of red and black deer hair on it"""
    strip = lambda q: step(w * (1 - .25 * step(q[:, 0], 0, -8)) - np.abs(q[:, 1]), -.12, .12) * step(azimuth(q), 0, 1)
    h = Hair()
    h.scalp = np.maximum(o.tint(sides), o.tint(.9, strip))
    p, no = o.roots(3500)
    if len(p):
        o.add(h, grow(p, no, .14 * np.ones(len(p)), FORWARD, k=3, lift=.5, layer=.1, seed=1), .008, tip=.8)
    if o.cover:
        return h
    p, no = o.roots(n, strip)
    u = np.linspace(0, 1, 6)[None, :, None]
    l = L * o.length * (.62 + .38 * bell((p[:, 0] - 1) / 7)) * o.rng.uniform(.82, 1.05, len(p)) * (1 - .35 * (np.abs(p[:, 1]) / w) ** 2)
    d = unit(no + np.stack([0 * l + lean[0], -.10 * p[:, 1], 0 * l], 1) + o.rng.normal(0, .07, p.shape))
    P = p[:, None] + d[:, None] * l[:, None, None] * u + np.array([-.16, 0, -.03]) * l[:, None, None] * u ** 2
    h.add(clump(P, 18, .5, 1.2, o.seed), .017, mat, tip=.3)
    o.cap(h, 1.3, strip)
    if roach:                                                   # long red-dyed hair outside, black guard hair in the middle
        rng = o.rng
        f = form()
        for c, l0, m, wd, r in (("#8a1c18", 6.5, 2600, 1.5, .02), ("#1a1512", 10.5, 1700, .45, .026)):
            e = np.radians(rng.uniform(62, 176, m))
            D = np.stack([np.cos(e), 0 * e, np.sin(e)], 1)
            b = np.array([1.0, 0, 1.0]) + D * (f.look(f.T, np.arctan2(0 * e, D[:, 0]), np.arcsin(D[:, 2])) + .4)[:, None]
            y = rng.normal(0, .5, m) * wd
            b[:, 1] += y
            dd = unit(D + np.stack([0 * e - .25, y * .30, 0 * e], 1) + rng.normal(0, .06, (m, 3)))
            q = b[:, None] + dd[:, None] * (l0 * rng.uniform(.75, 1.05, m))[:, None, None] * u + np.array([-.9, 0, -.2]) * u ** 2
            h.add(q, r, colors(c)["hair"], tip=.25, root=1)
    return h


def rows(o, count=9, w=.95, end="nape", tails=0.0, scalp=.45, thick=.26):
    """cornrows from forehead to nape; tails: loose ends hanging down (cm)"""
    h = Hair()
    f = form()
    c = np.array([-.4, 0, 3.4])
    ph = np.radians(np.linspace(-80, 80, count))
    L = []
    for i, a in enumerate(ph):
        t = np.radians(np.linspace(8, 190, 110))
        D = np.stack([np.cos(t), np.sin(t) * np.sin(a), np.sin(t) * np.cos(a)], 1)
        lo, hi = np.zeros(110), np.full(110, 17.0)
        for _ in range(18):
            m = (lo + hi) / 2
            k = f(c + D * m[:, None]) < .14
            lo, hi = np.where(k, m, lo), np.where(k, hi, m)
        P = c + D * lo[:, None]
        g = o.density(P) > .55
        g &= (P[:, 2] - cover_line(o.cover, P) < .5) if o.cover else True
        if g.sum() < 12:
            continue
        P = P[np.nonzero(g)[0][0]:np.nonzero(g)[0][-1] + 1]
        L.append(P)
        W = np.interp(np.linspace(0, 1, len(P)), (0, .08, .9, 1), (.55, 1, 1, .8)) * w
        plait_flat(h, P, W, seed=o.seed + i, thick=thick)
        if tails:
            C = hang_line(P[-1], tails * o.length * o.rng.uniform(.8, 1.1), unit(P[-1] - P[-4]), 18, .5)
            rope_(h, C, np.linspace(.34, .20, 18), 40, 1.3, body=True, seed=i)
    if L:                                                       # hair drawn from the partings into the rows
        A = np.concatenate(L)
        p, no = o.roots(5200)
        j = np.concatenate([((q[:, None] - A[None]) ** 2).sum(2).argmin(1) for q in np.array_split(p, 6)])
        e = A[j]
        dist = np.linalg.norm(e - p, axis=1)
        p, no, e, j = p[dist < 1.3], no[dist < 1.3], e[dist < 1.3], j[dist < 1.3]
        fwd = unit(A[np.minimum(j + 4, len(A) - 1)] - A[j])
        u = np.linspace(0, 1, 4)[None, :, None]
        P = p[:, None] * (1 - u) + (e + fwd * .5)[:, None] * u + no[:, None] * .12 * np.sin(u * 2.6)
        h.add(P, .013, tip=.8)
    h.scalp = o.tint(scalp)
    return h


def plait_flat(h, C, w, seed=0, thick=.26, seg=5, step_=.42):
    """plait lying on the head"""
    s = along(C[None])[0]
    m = max(10, int(s[-1] / step_))
    x = np.linspace(0, s[-1], m)
    Q = np.stack([np.interp(x, s, C[:, i]) for i in range(3)], 1)
    W = np.interp(x, s, w)
    n, _ = normal(Q, form())
    T = unit(np.gradient(Q, axis=0))
    S = unit(np.cross(n, T))
    per = float(np.mean(w)) * 1.7
    for j in range(3):
        t = 2 * np.pi * (x / per + j / 3)
        q = Q + S * (np.sin(t) * W * .27)[:, None] + n * (np.sin(2 * t) * thick * .42 + .05)[:, None]
        h.mesh(tube(q, W * .235, seg, "dark"), "plaits")
        h.add(bundle(q, W * .25, 26, k=min(m, 44), seed=seed * 3 + j, twist=140, hollow=.95, fuzz=.02, ends=.25), .0135, tip=.8)


def locks(o, count=95, L=20.0, r=.36, field=None, gap=1.25, twist=1.6, lift=.35, k=14, droop=1.4, taper=.7, n=34, scalp=.7, layer=1.6, fuzz=.05, zone=None, body=True):
    """many single twists or dreadlocks"""
    h = Hair()
    p, no = o.roots(1600, zone, margin=.6)
    i = spread_out(p, gap, o.seed, count)
    p, no = p[i], no[i]
    l = L * o.length * o.rng.uniform(.78, 1.08, len(p))
    P = grow(p, no, l, field or FORWARD, k=k, lift=lift, layer=np.minimum(layer * o.rng.uniform(.5, 1.4, len(p)), l * .6), noise=.10, stiff=.5, hold=.35, droop=droop, seed=o.seed)
    P = outside(P, r * .9)
    P[:, 0] = p - no * .1
    P = P if not o.cover else P[(P[:, :, 2] < cover_line(o.cover, P.reshape(-1, 3)).reshape(P.shape[:2]) - .3).any(1)]
    for j, C in enumerate(P):
        rope_(h, C, np.interp(np.linspace(0, 1, k), (0, .15, 1), (.75, 1, taper)) * r * o.rng.uniform(.85, 1.15), n, twist, body=body, seed=j, seg=5, fuzz=fuzz)
    h.scalp = o.tint(scalp, zone)
    return h


def mapuche(o, L=36, band_="wool #7a1f22"):
    h = loose(o, L, wave=(.25, 9), cut=lambda q: -13 - 1.5 * step(q[:, 0], 0, -8))
    if band_ and not o.cover:
        squeeze(h, 6.9, 6.0, 4.2, 3.0, .42)
        band(h, 6.9, 6.0, 4.2, 3.0, band_, .50, tie=0)
    return h


def squeeze(h, front, side, back, w, gap):
    """presses all hair under a band"""
    c = dict(front=front, side=side, back=back)
    for g in h.groups:
        P = g[0]
        Q = P.reshape(-1, 3)
        z = np.abs(Q[:, 2] - cover_line(c, Q))
        m = z < w
        if m.any():
            n, d = normal(Q[m], form())
            Q[m] = Q[m] - n * (np.maximum(d - gap * .8, 0) * step(z[m], w, w * .55))[:, None]
        g[0] = Q.reshape(P.shape)
    for p in h.parts:
        if p[1] == "hair base":
            v = p[0].v
            z = np.abs(v[:, 2] - cover_line(c, v))
            n, d = normal(v, form())
            p[0].v = v - n * (np.maximum(d - gap * .45, 0) * step(z, w, w * .55))[:, None]


def one_plait(o, L=40, w=3.0, T=(-10.3, 0, -1.5), front=.35, tie="silk #5a1f1c", sway=0.0):
    """combed back into one plait down the back"""
    T = np.asarray(T, float)
    h = tied(o, Hair(), T, 9000, 1.2, .55, front)
    C = hang_line(T, L * o.length, (-.6, 0, -.5), k=34, gap=1.0, sway=sway)
    plait(h, C, np.interp(np.linspace(0, 1, 34), (0, .1, .75, 1), (.8, 1, .8, .5)) * w, n=190, body=True, seed=o.seed, tail=5)
    return cord(h, [C[-1], C[-1] + (C[-1] - C[-3])], .14, tie, (4, .8), True)


def ponytail(o, L=34, T=(-10.4, 0, -1.8), r=1.7, tie="linen #d8d0bc", wave=(.35, 11), front=.4, high=False):
    """loose tail tied at the nape"""
    T = np.asarray(T, float)
    h = tied(o, Hair(), T, 9000, .9, .6, front, messy=.05)
    C = hang_line(T, L * o.length, (-.8, 0, -.3), k=22, gap=.5)
    R = np.interp(np.linspace(0, 1, 22), (0, .06, .35, .8, 1), (.75, .85, 1, .85, .35)) * r
    n = 1500
    P = bundle(C, R, n, seed=o.seed, hollow=.05, fuzz=.10, ends=.45)
    P = outside(clump(curl(P, wave[0], wave[1], o.seed, tuft=60, start=6), 40, .6, .8, o.seed), .08)
    h.mesh(tube(C[:-3], R[:-3] * .55, 8, "dark"), "tail", True)
    h.add(P, .021, body=True, tip=.35)
    return cord(h, [C[0], C[1]], .16, tie, (4, .98))


def crown(o, w=2.4):
    """two plaits laid round the head"""
    T = np.array([-9.6, 0, 5.0])
    h = tied(o, Hair(), T, 9000, 1.0, .5, .35)
    a = np.linspace(0, 2 * np.pi, 70)[:-1]
    d = np.stack([np.cos(a), np.sin(a), .42 + .22 * np.cos(a)], 1)
    c = np.array([-.8, 0, 5.2])
    lo, hi = np.zeros(69), np.full(69, 16.0)
    d = unit(d)
    for _ in range(18):
        m = (lo + hi) / 2
        k = form()(c + d * m[:, None]) < .95
        lo, hi = np.where(k, m, lo), np.where(k, hi, m)
    C = c + d * lo[:, None]
    if not o.cover:
        plait(h, np.concatenate([C, C[:3]]), w, n=170, seed=o.seed)
    return h


def victory(o):
    """1940s: rolled up at the temples, set curls to the collar"""
    h = mids(o, -9.5, 8500, side_part(2.6), 24, 1.7, (.55, 5.5), .8, 60, .75)
    for s in (-1, 1):
        roll(h, np.array([4.6, 4.3 * s, 10.6]), (.85, .30 * s, .25), 5.0, 1.45, 420, turns=1.6, seed=o.seed + s)
    return h


def scalplock(o, L=30, at=(-5.5, 1.5, 12.0), w=1.7, down=(-.4, .75, -.1), plaited=True):
    """shaved head with one lock or plait from the crown (Pandurs, Cossacks)"""
    at = np.asarray(at, float)
    spot = lambda q: step(np.linalg.norm(q - at, axis=1), 2.9, 2.3)
    h = Hair()
    h.scalp = np.maximum(o.tint(.26), o.tint(.85, spot))
    p, no = o.roots(5000)
    if len(p):
        o.add(h, grow(p, no, .14 * np.ones(len(p)), FORWARD, k=3, lift=.5, layer=.1, seed=1), .008, tip=.8)
    if o.cover and o.cover["back"] > 9:
        return h
    n0, _ = normal(at[None], form())
    T = at + n0[0] * .7 + unit(np.asarray(down, float)) * 1.5
    p, no = roots(lambda q: spot(q) * head.scalp_mask(q), 1500, 4)
    u = np.linspace(0, 1, 6)[None, :, None]
    e = T + o.rng.normal(0, .28, (len(p), 3))
    h.add(outside(p[:, None] * (1 - u) + e[:, None] * u + no[:, None] * .55 * np.sin(u * np.pi), .05), .017, tip=.9)
    C = hang_line(T, L * o.length, down, k=30, gap=.7)
    if plaited:
        plait(h, C, np.interp(np.linspace(0, 1, 30), (0, .8, 1), (1, .85, .6)) * w, n=140, body=True, seed=o.seed, tail=4)
        cord(h, [C[-1], C[-1] + (C[-1] - C[-3])], .12, "leather #2a1a12", (4, .55), True)
    else:
        P = bundle(C, np.interp(np.linspace(0, 1, 30), (0, .2, .7, 1), (.6, 1, .9, .4)) * w * .6, 900, seed=2, hollow=0, fuzz=.08, ends=.4)
        h.add(outside(clump(P, 40, .5, 1, 2), .06), .019, body=True)
    return h


def swept(o, L=26, wave=(.5, 8), cut=-12.5, layer=1.9, part=2.8):
    """17th century: waves to the shoulders"""
    return mids(o, cut, 9000, side_part(part, up=.4), L, layer, wave, .15, 46, .72, k=14)


STYLES = {
    # short, all peoples
    "none": lambda o: Hair(),
    "shaved": shaved,
    "bald": lambda o: short(setattr(o, "bald", .92) or o, 1.4, 1.5, field=SLICK, n=6500, messy=.10, base=0, scalp=.5),
    "cropped": lambda o: short(o, 1.5, .8, z=(4.6, 9.2), lift=.5, layer=.9, clumps=.3, size=12, messy=.10, base=.3),
    "short": lambda o: short(o, 4.4, 2.6, 1.6, side_part(2.9, up=.3, back=.15), lift=.42, layer=1.7, clumps=.6, size=26, messy=.16),
    "tousled": lambda o: short(o, 5.5, 3.4, 2.4, comb([(8, 1, 8.6, .35, -.8, .5), (5, 3, 10.4, .1, .9, .2), (0, 1, 13, -.2, -.9, .2), (-5, 2, 11.8, -.8, .5, 0), (0, 6, 9.5, -.3, .5, -.8), (4.6, 6, 5, -.4, .2, -.9), (-8, 3, 7, -.4, .2, -1), (-7.5, 2, -4, 0, .2, -1)]),
                               lift=.5, layer=2.1, clumps=.72, size=34, messy=.22, wave=(.22, 4)),
    "parted": lambda o: short(o, 9, 3.4, 1.6, side_part(3.0), z=(5.2, 8.6), lift=.30, layer=1.35, clumps=.5, size=30, messy=.05, hold=.5, k=8),
    "slick": lambda o: short(o, 11, 6, 2.2, SLICK, z=(3.5, 8), lift=.22, layer=.95, clumps=.5, size=30, messy=.03, hold=.65, k=9, mat="oiled"),
    "swept back": lambda o: short(o, 9, 6, 3.4, SLICK, z=(3.5, 8), lift=.45, layer=2.2, clumps=.62, size=36, messy=.10, hold=.35, k=9, wave=(.18, 7)),
    "army 1914": lambda o: short(o, 5.0, .45, .3, side_part(3.1, up=.2), z=(6.3, 8.6), lift=.34, layer=1.1, clumps=.5, size=24, messy=.07, scalp=.62),
    "army 1945": lambda o: short(o, 4.2, .9, .5, side_part(3.2, up=.45, back=.7), z=(5.2, 8.8), lift=.42, layer=1.3, clumps=.5, size=22, messy=.10, scalp=.68),
    "crew cut": lambda o: short(o, 1.7, .4, .25, FORWARD, z=(6.0, 9.0), lift=.86, layer=1.5, clumps=.2, size=10, messy=.06, stiff=.8, scalp=.66, base=.3),
    "titus": lambda o: short(o, 5.2, 3.4, 2.2, FORWARD, lift=.40, layer=1.7, clumps=.78, size=42, messy=.14, wave=(.42, 4.2), burns=.5),
    "wavy": lambda o: short(o, 10, 7, 5, side_part(2.8, up=.55, back=.6), z=(3.5, 8.5), lift=.42, layer=2.2, clumps=.7, size=44, messy=.08, wave=(.42, 5), k=11, burns=.2),
    "curly": lambda o: short(o, 8, 6.5, 4.5, FORWARD, n=10500, lift=.62, layer=2.5, clumps=.72, size=26, messy=.16, wave=(.50, 2.5), k=14, base=.5, hold=.2),
    "bowl": lambda o: mids(o, -1.8, field=FORWARD, L=16, layer=1.5, fringe=5.2, inward=.25, size=30, clumps=.5),
    "moptop": lambda o: short(o, 9, 7, 5, FORWARD, z=(3, 8), lift=.34, layer=1.9, clumps=.58, size=32, messy=.07, k=9, burns=.4),
    # Europe, 1500-1900
    "shoulder": swept,
    "cavalier": lambda o: swept(o, 34, (.75, 6), -17, 2.4, 0.4),
    "queue": soldier_queue,
    "wig": lambda o: soldier_queue(o, rolls=2, front=1.3, bag=o.get("bag", True), bowsize=2.6),
    "victorian": lambda o: short(o, 12, 9, 5.5, side_part(3.1, up=.35), z=(4, 8.5), lift=.36, layer=1.9, clumps=.62, size=40, messy=.06, k=10, wave=(.16, 7), burns=.4, hold=.4),
    "pandur": lambda o: scalplock(o, 30),
    "cossack": lambda o: scalplock(o, 24, (.5, 1.5, 12.8), 2.6, (.35, 1, .1), False),
    # Africa
    "coils": lambda o: coils(o, .75, side=.5),
    "coils short": lambda o: coils(o, .35, 14000, amp=.06, wave=.28, base=.45, scalp=.75),
    "afro": lambda o: coils(o, 3.4, 15000, amp=.20, wave=.85, tuft=9, base=.72, side=2.6, k=14, shape=lambda q: .55 + .45 * step(q[:, 2], -2, 6)),
    "gofere": lambda o: coils(o, 7.0, 16000, amp=.30, wave=1.2, tuft=12, base=.76, side=5.6, k=16, shape=lambda q: .45 + .55 * step(q[:, 2], -3, 7)),
    "cornrows": rows,
    "cornrow tails": lambda o: rows(o, 9, tails=11),
    "twists": lambda o: locks(o, 170, 3.8, .30, gap=1.0, twist=.9, lift=.7, k=7, droop=.5, n=30, layer=2.2, body=False),
    "dreadlocks": lambda o: locks(o, 105, 24, .40, PARTED, 1.2, 2.2, fuzz=.08),
    "oromo": lambda o: locks(o, 150, 15, .27, PARTED, 1.0, .85, taper=.75, n=30, fuzz=.02, layer=1.3),
    "ringlets": lambda o: locks(o, 140, 13, .42, FORWARD, 1.05, 1.0, lift=.55, layer=2.6, fuzz=.10, n=40),
    "isicoco": isicoco,
    # Asia
    "chonmage": chonmage,
    "samurai loose": lambda o: ponytail(o, 26, (-7.6, 0, 11.2), 1.5, "linen #e4dfd0", (.25, 12), .5),
    "topknot": topknot,
    "qing": qing,
    "viet bun": lambda o: nape_bun(o, (-9.9, 0, 5.0), 2.0, .95),
    "joora": lambda o: topknot(o, (1.0, 0, 13.6), 2.3, 1.15, None or "cotton #3a3a3a", .3, (.1, 0, 1)),
    # Pacific and the Americas
    "putiki": putiki,
    "braids": braids,
    "braids cloth": lambda o: braids(o, wrap="cloth"),
    "braids plain": lambda o: braids(o, wrap="none"),
    "mohawk": crest,
    "roach": lambda o: crest(o, 3.5, 1.9, roach=True),
    "long": loose,
    "mapuche": mapuche,
    "long tied": lambda o: ponytail(o, 30, tie="leather #3a2415"),
    "andean plait": lambda o: one_plait(o, 34, 2.2, tie="wool #a3261f"),
    # women
    "low bun": lambda o: nape_bun(o, (-9.9, 0, -.6), 2.5, 1.15, True, .45, (-1, 0, -.1)),
    "high bun": lambda o: nape_bun(o, (-6.6, 0, 11.6), 2.3, 1.1, front=.7, axis=(-.7, 0, .75)),
    "plait": one_plait,
    "plaits": lambda o: braids(o, 38, 2.6, "none", tie="silk #8a2a26"),
    "crown plaits": crown,
    "bob": lambda o: mids(o, -6.4, field=side_part(2.6, up=.35), layer=1.7, inward=.9),
    "bob fringe": lambda o: mids(o, -5.6, layer=1.6, inward=.7, fringe=4.6),
    "victory rolls": victory,
    "ponytail": ponytail,
}
ALIAS = {"sideparting": "parted", "side parting": "parted", "tight coils": "coils", "powdered wig": "wig", "mohican": "mohawk", "long loose": "long", "headring": "isicoco", "ethiopian afro": "gofere", "sangtu": "topknot", "crop": "cropped", "shaved front": "qing",
         "dreads": "dreadlocks", "locs": "dreadlocks", "braids otter": "braids", "afar": "ringlets", "crewcut": "crew cut", "army1914": "army 1914", "army1945": "army 1945"}


def find(name, table, alias=()):
    k = str(name or "none").lower().replace("_", " ").replace("-", " ").strip()
    k = dict(alias).get(k, k)
    if k not in table:
        raise KeyError("no style '%s'; there are: %s" % (name, ", ".join(table)))
    return k


def style(name, **kw):
    """a haircut by name (see STYLES). Options: seed, cover (hat edge), line (front hairline up, cm), recede 0..1, bald 0..1, length (factor), dense (factor)"""
    k = find(name, STYLES, ALIAS)
    o = Opt(**kw)
    h = STYLES[k](o)
    if o.cover:                                                 # knots and feathers under the hat are left out
        h.parts = [p for p in h.parts if p[1] == "hair base" or (p[0].v[:, 2] < cover_line(o.cover, p[0].v) + .4).mean() > .5]
    return h


# ---------------------------------------------------------------- beards
JAW = curve([0, 15, 30, 45, 60, 72, 80, 90], [-9.75, -9.5, -9.0, -8.2, -7.2, -6.3, -5.4, -4.6])           # lower edge of the jaw by azimuth
CHINWARD = comb([(10.9, .3, -3.7, .15, .5, -1), (10.3, 1.8, -4.0, 0, .75, -1), (9.4, 3.1, -5.4, 0, .15, -1), (10.0, 0, -7.0, .25, 0, -1), (10.3, 0, -8.7, .30, 0, -1), (9.2, 2.2, -8.4, .22, -.08, -1), (8.2, 3.6, -5.5, .12, 0, -1), (7.0, 4.4, -7.2, .3, -.05, -1),
                 (5, 5.3, -6.5, .35, 0, -1), (3, 6.2, -3.5, .12, .05, -1), (2.0, 6.8, -.3, .05, 0, -1), (6, 3, -9.4, .8, 0, -.7), (3, 3.2, -9, .8, 0, -.5), (1.6, 5.4, -7.4, .5, 0, -.8), (3, 0, -11, .5, 0, -1), (12, 0, -16, 0, 0, -1), (9, 5, -14, 0, 0, -1)], 2.3)


def lip_zone(q):
    """where a moustache grows"""
    h = half(q)
    return step(h[:, 0], 7.9, 8.5) * step(h[:, 2], -5.9, -5.2) * step(h[:, 1] + .8 * (h[:, 2] + 4.8), 3.0, 2.5)


def whiskers(o, tache=0.0, cheek=0.0, jaw=0.0, chin=0.0, neck=0.0, burns=0.0, soul=None, n=5200, line=0.0, layer=1.0, lift=.36, clumps=.45, size=16, messy=.12, wave=None, droop=.5, r=.0145, width=26, base=.35, k=7, stiff=.45, shave=.28, tip=.35, cut=None, field=CHINWARD, dense=None, sharp=.0):
    """a beard by the length of its zones in cm: moustache, cheek, jaw, chin, neck, side whiskers, tuft below the lip.
    line: cheek line up (+) or down (-) in cm; width: half width of the chin part in degrees; wave=(radius, length); cut: height where long beards end (number or function)"""
    soul = chin if soul is None else soul
    dense = dense or (lambda q: 1.0)

    def lengths(q):
        a, z, x = azimuth(q), q[:, 2], q[:, 0]
        j = JAW(np.clip(a, 0, 90))
        l = jaw + (cheek - jaw) * step(z - j, .8, 3.0)
        l = l + (chin - l) * step(a, width + 5, width - 5) * step(z, -5.6, -6.6)
        l = np.where((np.abs(q[:, 1]) < 1.3) & (z > -7.6) & (x > 8.5), l + (soul - l) * step(np.abs(q[:, 1]), 1.3, .9), l)
        l = l + (neck - l) * step(z - j, -.1, -1.0)
        l = l + (burns - l) * step(a, 58, 70) * step(z, -4.6, -3.6)
        l = l + (tache - l) * step(lip_zone(q), .3, .7)
        if line:                                                # shaved down to a lower cheek line, or left higher
            l = l * step(np.interp(x, (2.6, 4.5, 6.5, 8.0), (-1.2, -2.7, -3.4, -3.35)) + min(line, 0) - z, -.2, .2 + sharp) ** (step(a, 72, 62) * (1 - step(lip_zone(q), .2, .6)))
        return l
    h = Hair()
    q0 = head.template(1.0)["v"]
    mask = lambda q: head.beard_mask(q) * step(lengths(q), .03, .12) * dense(q)
    a = mask(q0).sum() / max(head.beard_mask(q0).sum(), 1e-6)
    p, no = roots(mask, int(n * o.dense * min(1, a * 1.25)), o.seed + 40)
    h.shave = shave
    if not len(p):
        return h
    L = lengths(p) * o.rng.uniform(.70, 1.12, len(p)) * o.length
    t = lip_zone(p) > .5
    P = grow(p, no, L, field, k=k, lift=np.where(t, lift * .8, lift), layer=np.minimum(layer, .55 * L), noise=messy, stiff=stiff, hold=.12, droop=droop, seed=o.seed + 41, ramp=1.3)
    if cut is not None:
        P = cut_at(P, cut, .35, o.seed)
    if wave:
        P = curl(P, wave[0], wave[1], o.seed, tuft=size, start=1.2, loose=.4)
    P = clump(P, size, clumps, 1.0, o.seed, spread=.10)
    h.add(outside(frizz(P, .05 * messy * 10, o.seed), .02), r, "hair", tip=tip, root=.85, body=chin * o.length > 7)
    if base:                                                    # dark layer below
        t_ = head.template(1.0)
        v, f = t_["v"], t_["f"]
        l = lengths(v) * mask(v)
        th = base * np.minimum(l * .55, layer) * step(l, .5, 1.4)
        g = (th[f] > .06).all(1)
        if g.any():
            h.mesh(Part(v + t_["n"] * th[:, None] - (0, 0, .0), f, mat="dark").keep(g), "beard base")
    h.tone = lambda q: step(lengths(q), .1, .7)
    return h


LIP = [(10.95, .12, -3.95), (10.80, .9, -4.05), (10.25, 2.0, -4.40), (9.70, 2.9, -5.00)]        # line of a moustache from the middle to the corner of the mouth


def tache(o, tail=((9.35, 3.35, -5.75),), R=((0, .30), (.35, .42), (.6, .36), (1, .10)), n=1500, reach=(.55, 1.0), start=0.0, gap=.0, r=.0135, mat="hair", fuzz=.03, body=False, shave=.28, zone=None, twist=0, k=12, core=True):
    """a moustache whose hairs run together along a line: LIP and then the points tail (left side). R: ((how far 0..1, radius cm), ...); reach: how far the hairs go; gap: bare middle in cm"""
    h = Hair()
    h.shave = shave
    m = zone or (lambda q: lip_zone(q) * head.beard_mask(q) * step(np.abs(q[:, 1]), gap - .1, gap + .1))
    p, no = roots(m, int(n * o.dense), o.seed + 60)
    if not len(p):
        return h
    T = [LIP[-1]] + [(LIP[-1][0] + (t[0] - LIP[-1][0]) * 1.0, LIP[-1][1] + (t[1] - LIP[-1][1]) * o.length, LIP[-1][2] + (t[2] - LIP[-1][2]) * o.length) for t in tail]
    C = path(LIP[:-1] + T, 40)
    C = outside(C, .12)
    s = along(C[None])[0] / along(C[None])[0][-1]
    rad = np.interp(s, *np.array(R, float).T)
    q = half(p)
    t0 = s[((q[:, None] - C[None]) ** 2).sum(2).argmin(1)]
    t1 = np.maximum(o.rng.uniform(*reach, len(p)), np.minimum(t0 + .12, 1))
    u = np.linspace(0, 1, k)[None]
    t = t0[:, None] + (t1 - t0)[:, None] * u ** .85
    F, S, N = frames(C)
    lerp = lambda A: np.stack([np.interp(t, s, A[:, i]) for i in range(3)], -1)
    a, w = o.rng.random(len(p)) * 6.283, o.rng.random(len(p)) ** .5
    ang = a[:, None] + np.radians(twist) * t
    rr = np.interp(t, s, rad)
    G = lerp(C) + lerp(S) * (np.cos(ang) * w[:, None] * rr)[..., None] + lerp(N) * (np.sin(ang) * w[:, None] * rr)[..., None]
    b = step(u, 0, .45)[..., None]
    P = (q[:, None] + half(p + no * .2)[:, None] * 0 + (no * (1, 1, 1) * np.stack([np.ones(len(p)), np.sign(p[:, 1]), np.ones(len(p))], 1))[:, None] * (.30 * np.sin(np.minimum(u, .5) * np.pi))[..., None]) * (1 - b) + G * b
    P = P + o.rng.normal(0, fuzz, P.shape) * u[..., None]
    P[:, 0] = q
    P = outside(P, .03)
    P[:, 0] = q - (no * np.stack([np.ones(len(p)), np.sign(p[:, 1]), np.ones(len(p))], 1)) * .05
    P[:, :, 1] *= np.where(p[:, 1] < 0, -1, 1)[:, None]
    h.add(P, r, mat, tip=.5, root=.9, body=body)
    if core:                                                    # dark core of the waxed part
        i = int(np.searchsorted(s, .12))
        for sg in (1, -1):
            h.mesh(tube(C[i:] * (1, sg, 1), np.maximum(rad[i:] * .72, .015), 8, "dark"), "beard base", body)
    return h


def mix(*hs):
    h = hs[0]
    for x in hs[1:]:
        tones = [t for t in (getattr(h, "tone", None), getattr(x, "tone", None)) if t]
        h = h + x
        if tones:
            h.tone = (lambda q, tones=tones: np.max([t(q) for t in tones], 0))
    return h


UPTURN = ((9.60, 3.7, -5.05), (9.45, 4.6, -4.75), (9.35, 5.3, -4.10), (9.45, 5.65, -3.35))
WAXED = ((9.65, 3.8, -5.0), (9.35, 5.1, -4.85), (9.0, 6.4, -4.35), (8.9, 7.3, -3.55))
KAISER = ((9.65, 3.5, -4.85), (9.35, 4.4, -4.05), (9.05, 5.1, -2.85), (8.95, 5.5, -1.55))
DROOP = ((9.45, 3.35, -5.9), (9.25, 3.55, -7.2), (9.35, 3.55, -8.8), (9.6, 3.4, -10.6))
THIN = ((9.55, 3.25, -5.7), (9.45, 3.55, -7.2), (9.6, 3.6, -9.6), (9.9, 3.5, -12.2))
point = lambda z, w=1.0: (lambda q: z + w * np.abs(q[:, 1]) + .25 * (10.5 - q[:, 0]))                      # lower edge that runs to a point

BEARDS = {
    "none": lambda o: Hair(),
    "stubble": lambda o: whiskers(o, .20, .16, .20, .20, .16, .25, n=6500, layer=.2, lift=.5, base=0, k=3, r=.0085, shave=.50, tip=.8, clumps=0),
    "heavy stubble": lambda o: whiskers(o, .45, .35, .45, .50, .30, .45, n=8000, layer=.35, lift=.45, base=0, k=4, r=.0095, shave=.62, tip=.7, clumps=.1),
    # moustaches
    "moustache": lambda o: whiskers(o, 1.7, n=2600, layer=.55, lift=.30, base=.4, messy=.10, field=comb([(10.9, .2, -3.6, .1, .6, -1), (10.6, 1.0, -3.8, 0, .9, -1), (10.0, 2.2, -4.2, -.1, 1, -.8), (9.4, 3.2, -5.2, 0, .5, -1)], 1.0)),
    "chevron": lambda o: whiskers(o, 2.1, n=3400, layer=.8, lift=.40, base=.5, messy=.09, clumps=.35, field=comb([(10.9, .2, -3.6, .15, .35, -1), (10.5, 1.4, -3.9, .05, .55, -1), (9.6, 2.9, -4.8, 0, .4, -1)], 1.2)),
    "pencil": lambda o: whiskers(o, .55, n=2200, layer=.18, lift=.25, base=0, r=.012, dense=lambda q: step(np.abs(q[:, 2] - (head.MZ + head.ZL(np.minimum(np.abs(q[:, 1]), 3.4)) + head.HU(np.minimum(np.abs(q[:, 1]), 3.4)) + .42)), .34, .22) * step(np.abs(q[:, 1]), .10, .25), shave=.22),
    "walrus": lambda o: whiskers(o, 3.2, n=4200, layer=1.25, lift=.50, base=.55, messy=.10, clumps=.55, k=9, field=comb([(10.9, .2, -3.6, .35, .25, -1), (10.5, 1.4, -3.9, .15, .55, -1), (9.6, 2.9, -4.8, .05, .5, -1), (9.4, 3.6, -6, 0, .1, -1)], 1.2)),
    "handlebar": lambda o: tache(o, UPTURN, ((0, .32), (.3, .50), (.5, .42), (.75, .20), (1, .06)), 1900),
    "hungarian": lambda o: tache(o, WAXED, ((0, .30), (.25, .48), (.42, .36), (.7, .17), (1, .05)), 2100, (.6, 1.0)),
    "kaiser": lambda o: tache(o, KAISER, ((0, .32), (.3, .52), (.5, .42), (.75, .24), (1, .07)), 2100),
    "drooping": lambda o: tache(o, DROOP, ((0, .30), (.25, .46), (.45, .40), (.75, .28), (1, .10)), 1900, (.4, 1.0), fuzz=.05),
    "horseshoe": lambda o: whiskers(o, 1.9, n=5200, layer=.7, dense=lambda q: np.maximum(lip_zone(q), step(np.abs(np.abs(q[:, 1]) - 3.25), .75, .5) * step(q[:, 2], -9.3, -8.9) * (q[:, 0] > 7.5)), jaw=1.5, cheek=1.5, chin=1.5, width=5, soul=0, clumps=.4),
    "thin": lambda o: tache(o, THIN, ((0, .13), (.2, .17), (.5, .12), (1, .03)), 260, (.35, 1.0), fuzz=.05, core=False, gap=.35, shave=.10),
    "french": lambda o: tache(o, ((9.5, 3.5, -5.15), (9.4, 4.1, -4.9)), ((0, .26), (.4, .36), (.7, .22), (1, .05)), 1300),
    # chin
    "soul patch": lambda o: whiskers(o, soul=1.3, chin=0, n=5200, layer=.4),
    "goatee": lambda o: whiskers(o, 1.3, chin=2.6, width=20, n=5600, layer=.75, cut=point(-12.2), shave=.32),
    "chin beard": lambda o: whiskers(o, chin=3.4, width=20, soul=1.0, n=5200, layer=.8, cut=point(-13.0), shave=.24),
    "vandyke": lambda o: mix(tache(o, ((9.55, 3.6, -5.1), (9.4, 4.4, -4.75), (9.4, 4.9, -4.3)), ((0, .24), (.3, .36), (.6, .22), (1, .05)), 1400), whiskers(o, chin=5.0, width=13, soul=1.6, n=5200, layer=.7, cut=point(-13.6, 1.6), clumps=.6, shave=.24)),
    "imperial": lambda o: mix(tache(o, WAXED[:3], ((0, .28), (.3, .42), (.6, .22), (1, .05)), 1700), whiskers(o, chin=4.2, width=7, soul=2.0, n=6000, layer=.6, cut=point(-13.2, 2.2), clumps=.7, shave=.24)),
    "tuft": lambda o: whiskers(o, .9, chin=2.6, width=11, soul=.7, n=2800, layer=.5, cut=point(-12.4, 1.2), clumps=.5, shave=.12, base=.15),
    "wispy": lambda o: mix(tache(o, THIN[:3], ((0, .14), (.3, .18), (1, .04)), 240, (.4, 1.0), fuzz=.05, core=False, gap=.3, shave=.08), whiskers(o, chin=8.5, width=11, soul=.8, n=1700, layer=.6, droop=1.2, clumps=.6, size=10, base=0, k=9, shave=.08, wave=(.10, 5))),
    # whole beards
    "short boxed": lambda o: whiskers(o, 1.1, .75, 1.2, 1.7, .25, .9, n=9000, layer=.65, line=-.5, sharp=.1, clumps=.3, messy=.08, shave=.55),
    "short": lambda o: whiskers(o, 1.5, 1.1, 1.7, 2.3, .6, 1.2, n=9500, layer=.85, clumps=.4, shave=.55),
    "full": lambda o: whiskers(o, 2.0, 2.0, 3.6, 4.8, 1.6, 1.8, n=11000, layer=1.6, clumps=.55, size=22, wave=(.14, 2.6), k=9, shave=.6, cut=lambda q: -14.0 + .22 * np.abs(q[:, 1]) + .2 * (10 - q[:, 0])),
    "curly full": lambda o: whiskers(o, 1.5, 1.7, 2.6, 3.4, 1.2, 1.5, n=12000, layer=1.6, lift=.5, clumps=.5, size=9, wave=(.17, .85), k=14, shave=.65, base=.5, cut=-13.4),
    "coiled": lambda o: whiskers(o, .7, .6, 1.0, 1.7, .4, .6, n=11000, layer=.8, lift=.6, clumps=.3, size=6, wave=(.07, .36), k=11, shave=.55, base=.45),
    "square": lambda o: whiskers(o, 2.0, 2.2, 6.5, 8.0, 2.2, 1.8, n=12500, layer=2.0, clumps=.5, size=26, wave=(.16, 1.8), k=12, shave=.7, base=.45, cut=lambda q: -15.6 + 0 * q[:, 0], droop=.9),
    "pointed": lambda o: whiskers(o, 1.7, 1.3, 2.6, 6.0, .9, 1.3, n=10500, layer=1.1, clumps=.5, size=20, k=9, shave=.6, cut=point(-15.2, 1.15), droop=.8, wave=(.10, 2.4)),
    "long": lambda o: whiskers(o, 2.6, 2.6, 9, 16, 3.5, 2.0, n=12500, layer=2.1, clumps=.62, size=34, wave=(.28, 5), k=14, shave=.7, base=.45, droop=1.3, r=.0165, cut=point(-25, .9)),
    "patriarch": lambda o: whiskers(o, 3.0, 3.0, 13, 24, 5, 2.4, n=13500, layer=2.6, clumps=.66, size=46, wave=(.42, 7), k=17, shave=.7, base=.45, droop=1.3, r=.018, cut=point(-33, .8)),
    "chin curtain": lambda o: whiskers(o, 0, .5, 2.8, 4.2, 1.6, 1.8, soul=0, n=9500, layer=1.2, line=-2.2, sharp=.4, clumps=.5, wave=(.12, 2.6), k=8, dense=lambda q: 1 - lip_zone(q) * .999, shave=.3, cut=-13.6),
    "side whiskers": lambda o: whiskers(o, burns=1.6, n=7000, layer=.8, clumps=.4, shave=.25),
    "mutton chops": lambda o: whiskers(o, 0, 2.6, 2.4, 0, 0, 2.4, n=9500, layer=1.4, clumps=.5, size=20, wave=(.14, 2.6), k=8, dense=lambda q: step(azimuth(q), 27, 35) * (1 - lip_zone(q) * .999), shave=.25, cut=lambda q: JAW(np.clip(azimuth(q), 0, 90)) - 1.2, soul=0),
    "friendly chops": lambda o: whiskers(o, 2.2, 2.6, 2.4, 0, 0, 2.2, n=10500, layer=1.4, clumps=.5, size=20, wave=(.14, 2.6), k=8, dense=lambda q: np.maximum(step(azimuth(q), 23, 30), lip_zone(q)), shave=.25, cut=lambda q: np.where(q[:, 0] > 8.6, -7.0, JAW(np.clip(azimuth(q), 0, 90)) - 1.2), soul=0),
    # peoples
    "pathan": lambda o: whiskers(o, 1.1, 2.0, 5.0, 8.5, 1.8, 1.5, n=12000, layer=1.7, clumps=.55, size=26, wave=(.18, 3.2), k=11, shave=.65, droop=1.0, cut=point(-17.5, .55)),
    "sikh": lambda o: mix(tache(o, ((9.6, 3.6, -5.2), (9.3, 4.7, -5.0), (9.0, 5.6, -4.4), (8.9, 6.1, -3.7)), ((0, .34), (.3, .50), (.55, .34), (.8, .18), (1, .05)), 1700), whiskers(o, 0, 2.4, 5.5, 8.5, 2.2, 1.8, n=11500, layer=1.8, clumps=.5, size=30, wave=(.16, 3.4), k=11, shave=.65, droop=1.0, cut=point(-17.0, .35), dense=lambda q: 1 - lip_zone(q) * .999)),
    "arab": lambda o: whiskers(o, .8, .7, 1.5, 3.8, .25, .9, n=9000, layer=.7, line=-.7, sharp=.1, width=17, clumps=.4, shave=.5, cut=point(-13.2, 1.1), messy=.07),
    "ottoman": lambda o: mix(tache(o, WAXED[:3], ((0, .36), (.3, .62), (.55, .46), (.8, .22), (1, .06)), 2400), whiskers(o, 0, .22, .22, .22, .18, .3, n=5000, layer=.2, k=3, r=.0085, base=0, shave=.45, dense=lambda q: 1 - lip_zone(q) * .999)),
}
BEARD_ALIAS = {"": "none", "clean": "none", "shaved": "none", "clean shaven": "none", "unshaven": "stubble", "natural moustache": "moustache", "short moustache": "moustache", "boxed": "short boxed", "short beard": "short", "full beard": "full", "long beard": "long", "van dyke": "vandyke",
               "qing thin": "thin", "qing": "thin", "waxed": "hungarian", "hungarian waxed": "hungarian", "mexican": "horseshoe", "cossack": "drooping", "sideburns": "side whiskers", "whiskers": "side whiskers", "chops": "mutton chops", "persian": "square", "omani": "arab", "amish": "chin curtain"}


def beard(name, **kw):
    """a beard by name (see BEARDS). Options: seed, length (factor), dense (factor)"""
    return BEARDS[find(name, BEARDS, BEARD_ALIAS)](Opt(**kw))
