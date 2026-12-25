"""Field dress 1940-1975 and special forces: fatigues, jump smocks, parkas, overalls, guerrilla clothes, commandos. See GUIDE_field.md.
got = dress(o, "us jungle", mat=..., sleeves="rolled")     a whole set by name (SETS); returns {name: Cloth}
jacket(o, mat, cut) trousers(o, mat, cut) overall(o, mat, cut)   one garment, returns the Cloth
pocket() leaf() lapels() placket() rolled() zipper() straps() seam() badge() hood() ...  the tailoring, for own garments too
Sizes in cm, heights in units or names, angles in degrees, exactly as in garment.py."""
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from . import mat as MT
from .core import Part, CM, join, grid, path, lathe, tube, box, ball, rot, frame, sweep, plate, ring
from .garment import Z, lin, thicken, weld_at
from .skin import step, spread, neighbours
from .drape import rims, clip, FABRIC
OLIVE, KHAKI, JUNGLE, BLACK, WHITE = "cotton #575c3f wear=.35 dirt=.3", "cotton #a08a5c wear=.35 dirt=.3", "cotton #46523a wear=.35 dirt=.3", "cotton #1d1d20 wear=.3 dirt=.35", "cotton #d9d8d0 wear=.1 dirt=.3"
HORN = "plain #2c2f22 rough=.45"
G3 = np.array([(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1), (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1)], float)


# ---------------------------------------------------------------- small helpers
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def noise(P, seed=0):
    """smooth random field of points (n, 3), about -1..1"""
    P = np.asarray(P, float) + seed * np.array([19.19, 7.77, 31.31])
    i = np.floor(P).astype(np.int64)
    f = P - i
    w = f ** 3 * (f * (f * 6 - 15) + 10)
    out = np.zeros(len(P))
    for c in np.ndindex(2, 2, 2):
        q = i + c
        h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
        h = ((h ^ (h >> 13)) * 1274126177) & 0x7fffffff
        g = G3[(h ^ (h >> 16)) % 12]
        k = np.prod(np.where(np.array(c) == 1, w, 1 - w), 1)
        out += k * (g * (f - np.array(c))).sum(1)
    return out


def hexof(text, other="#6a6a50"):
    """the colour named in a material text"""
    return next((x for x in str(text).split() if x[0] == "#" and len(x) == 7), other)


def net(m):
    """a Net to add nodes to a finished material: (net, shader, colour, normal)"""
    n = MT.Net.__new__(MT.Net)
    n.m, n.t, n.memo = m, m.node_tree, {}
    b = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")
    get = lambda k: b.inputs[k].links[0].from_socket if b.inputs[k].is_linked else b.inputs[k].default_value
    return n, b, get("Base Color"), (b.inputs["Normal"].links[0].from_socket if b.inputs["Normal"].is_linked else None)


def worn(text=OLIVE, crumple=.5, stitch=None, rib=0.0, wet=0.0):
    """any cloth material (also a camouflage from textile.py) with the small creases of worn cotton and with rows of stitches on sewn pieces.
    stitch: colour of the thread; rib: cm from rib to rib on knitted cuffs and collars; wet 0..1: shines"""
    if "^" in text:
        return text
    if text[0] == "#":
        text = "cotton %s wear=.35 dirt=.3" % text
    name = "%s ^%.2g,%s,%.2g,%.2g" % (text, crumple, stitch or "", rib, wet)
    c = MT.rgb(hexof(text))
    thread = MT.rgb(stitch) if stitch else MT.toward(MT.shade(c, 1.7), (.30, .28, .20), .25)

    def fn(nm_):
        old = bpy.data.materials.get(nm_)
        m = MT.make(text).copy()
        if old:                                                 # an empty stand-in made while the cloth was cut
            old.name = "old"
            old.user_remap(m)
            bpy.data.materials.remove(old)
        m.name = nm_
        n, b, col, nm = net(m)
        if crumple:
            h = None
            for sc, am, s in ((1.0, 1.0, 1), (2.4, .55, 2), (5.2, .22, 3)):
                a = n.noise(sc, 2, .45, dist=.8, seed=s)
                r = n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", a, .5)), .12, 0), am)
                h = r if h is None else n.math("ADD", h, r)
            h = n.math("MULTIPLY", h, n.ramp(n.noise(.55, 2, .5, seed=9), .36, .62, .3, 1))
            nm = n.bump(h, min(.75 * crumple, 1), .085, nm)
            col = n.mix(n.math("MULTIPLY", h, .28 * crumple), col, (1.45, 1.42, 1.35), "MULTIPLY")
        if rib:
            x = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0))
            r = n.math("SINE", n.math("MULTIPLY", x, 2 * np.pi / (rib * CM)))
            nm = n.bump(n.ramp(r, -.9, .5), .8, .03, nm)
            col = n.mix(n.ramp(r, .0, -.9), col, (.55, .55, .55), "MULTIPLY")
        sa = n.attr("sa", "Fac")
        groove, line = None, None
        for i in range(2):
            d = n.math("ABSOLUTE", n.put("ShaderNodeSeparateXYZ", None, i, Vector=n.attr("sd")))
            l = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("sd"))
            g = n.ramp(d, .16, .04)
            t = n.math("MULTIPLY", n.ramp(d, .070, .035), n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", l, .34)), .5)), .38, .28))
            groove = g if groove is None else n.math("MAXIMUM", groove, g)
            line = t if line is None else n.math("MAXIMUM", line, t)
        groove, line = n.math("MULTIPLY", groove, sa), n.math("MULTIPLY", line, sa)
        col = n.mix(n.math("MULTIPLY", groove, .45), col, (.35, .35, .35), "MULTIPLY")
        col = n.mix(n.math("MULTIPLY", line, .55), col, thread)
        nm = n.bump(n.math("SUBTRACT", n.math("MULTIPLY", line, .5), groove), .6, .014, nm)
        n.set(b.inputs["Base Color"], col)
        n.set(b.inputs["Normal"], nm)
        if wet:
            n.set(b.inputs["Coat Weight"], wet * .5)
            n.set(b.inputs["Coat Roughness"], .28)
        return m
    if name not in MT.DEFINED:
        MT.define(name, fn)
    MT.make(name)
    return name


# ---------------------------------------------------------------- what wear does to a garment
def calm(p, lim=.22):
    """the neck end of the body mesh has a flat brim that throws the corners of open collars up: such points go back beside their neighbours"""
    B = p.at["base"]
    D = p.v - B
    bad = (B[:, 2] > 10.2) & ((D[:, 2] > lim) | (np.linalg.norm(D, axis=1) > .55))
    if bad.any():
        nb = neighbours(p)
        bad = spread(nb, bad.astype(float), 2, .5) > .02
        D[bad] = 0
        for _ in range(60):
            D = np.where(bad[:, None], spread(nb, D, 1, 0), D)
        p.v = B + D
    return p


def rumple(o, c, amount=1.0, seed=0, belt=None, zones=None):
    """breaks the smooth simulated folds into the creases of real cotton: rings at elbows, knees and boot tops, slanting folds on sleeves and thighs, rays from armpits and crotch, folds bagging over a belt.
    zones: factors for elbow knee sleeve thigh ends armpit crotch waist all. Call it on a garment made with wear=False, then o.wear(c)"""
    k = {**dict(elbow=1.0, knee=1.0, sleeve=1.0, thigh=1.0, ends=1.0, armpit=1.0, crotch=1.0, waist=1.0, all=1.0), **(zones or {})}
    if not amount:
        return c
    p = c.part
    B, n = p.at["base"], p.normals()
    half = np.where(B[:, 1] < 0, 40.0, 0.0)
    crest = lambda Q, s, w=.34: np.clip(1 - np.abs(noise(Q + half[:, None], seed + s)) / w, 0, 1) ** 1.3
    d, rest = np.zeros(len(B)), np.ones(len(B))
    ends = {n_: np.abs(f(B)) for n_, f in c.cuts.items()}
    if c.axes.get("arm") is not None:
        m = step(o.b.arm(B), .35, .75)
        t, a, r = o.limb_place(B, "arm")
        a = np.radians(a)
        q = np.stack([r * np.cos(a), r * np.sin(a), t * 4.58], 1)
        elbow = np.exp(-((t - .47) / .10) ** 2) * (.55 + .45 * np.cos(a))
        x = .85 * k["elbow"] * elbow * crest(q * (.7, .7, 2.3), 1)
        x += .50 * k["sleeve"] * (1 - .6 * elbow) * step(t, .05, .2) * crest(np.stack([q[:, 0] * .8, q[:, 1] * .8, (q[:, 2] + .9 * q[:, 0] + .4 * q[:, 1]) * 1.35], 1), 2)
        if "cuff" in ends:
            x += .45 * k["ends"] * np.exp(-(ends["cuff"] / .42) ** 2) * crest(q * (.9, .9, 3.0), 3)
        d += m * x
        rest *= 1 - m
    if c.axes.get("leg") is not None:
        m = step(B[:, 2], 6.4, 5.5) * rest
        t, a, r = o.limb_place(B, "leg")
        a = np.radians(a)
        q = np.stack([r * np.cos(a), r * np.sin(a), t * 5.59], 1)
        knee = np.exp(-((t - .50) / .085) ** 2) * (.6 - .4 * np.cos(a))
        x = .95 * k["knee"] * knee * crest(q * (.6, .6, 1.9), 4)
        x += .55 * k["thigh"] * (1 - .6 * knee) * crest(np.stack([q[:, 0] * .6, q[:, 1] * .6, (q[:, 2] + .8 * q[:, 0] - .5 * q[:, 1]) * .95], 1), 5)
        if "ends" in ends:
            x += .70 * k["ends"] * np.exp(-(ends["ends"] / .55) ** 2) * crest(q * (.7, .7, 2.3), 6)
        d += m * x
        w = np.arctan2(B[:, 2] - 6.0, np.abs(B[:, 1]) + .12)
        ro = np.hypot(B[:, 2] - 6.0, B[:, 1])
        d += .60 * k["crotch"] * step(ro, .15, .5) * step(ro, 2.0, .9) * crest(np.stack([w * 2.6, ro * .55, np.sign(B[:, 0]) * 3], 1), 7) * (1 - m * .3)
        rest *= 1 - m
    if c.axes.get("arm") is not None:
        w, ro = np.arctan2(B[:, 2] - 9.2, 1.75 - np.abs(B[:, 1])), np.hypot(B[:, 2] - 9.2, 1.75 - np.abs(B[:, 1]))
        d += .55 * k["armpit"] * rest * step(ro, .1, .5) * step(ro, 1.9, .7) * crest(np.stack([w * 2.4, ro * .5, np.sign(B[:, 0]) * 3], 1), 8)
    if belt is not None:
        z = B[:, 2] - Z(belt)
        d += .75 * k["waist"] * rest * np.exp(-((z - .40) / .33) ** 2) * crest(B * (.75, .75, 2.4), 9)
        d += .45 * k["waist"] * rest * np.exp(-((z + .45) / .35) ** 2) * crest(B * (2.0, 2.0, .6), 10)
    d += .32 * k["all"] * rest * crest(B * (.9, .9, .75), 11)
    near = np.zeros(len(B))
    rs = rims(p)
    if rs:
        near[np.concatenate(rs)] = 1
    nb = neighbours(p)
    near = np.clip(spread(nb, near, 7) * 3.2, 0, 1)
    d = spread(nb, d, 1) * (1 - near)
    v = p.v + n * (d * amount * CM)[:, None]
    w = o.env.out(v, (FABRIC[c.fabric][4] * .35 + .08) * CM)
    p.v = np.where((np.linalg.norm(w - v, axis=1) > .3)[:, None], v, w)
    c._t = None
    return c


def tone(o, c, sweat=0.0, mud=0.0, seed=0, color="#5d4a34", fade=0.0):
    """paints sweat (armpits, back, chest), mud (knees, elbows, seat, shins) and sun-bleached shoulders on a garment"""
    p = c.part if hasattr(c, "part") else c
    B = p.at.get("base", p.v)
    T = p.at.get("tint", np.zeros((len(p.v), 3))) + 1
    n1 = .55 * noise(B * 1.3, seed + 21) + .3 * noise(B * 3.1, seed + 22)
    if fade:
        T = T * (1 + fade * .5 * step(B[:, 2], 8.6, 10.6) * (1 + n1))[:, None]
    if sweat:
        ball_ = lambda c_, r: np.linalg.norm((B - np.array(c_)) * (1, np.sign(B[:, 1:2]).ravel() if False else 1, 1), axis=1) / r
        Q = np.stack([B[:, 0], np.abs(B[:, 1]), B[:, 2]], 1)
        f = np.maximum.reduce([1.25 - np.linalg.norm((Q - (.0, 1.55, 9.2)) / (1.0, .8, 1.05), axis=1), 1.0 - np.linalg.norm((Q - (1.4, 0, 9.7)) / (1.2, .75, 1.0), axis=1),
                               1.15 - np.linalg.norm((Q - (-1.2, 0, 9.0)) / (1.2, .9, 1.7), axis=1), .9 - np.linalg.norm((Q - (.4, .9, 8.0)) / (2.0, 1.4, .35), axis=1)])
        f = f - .75 + .55 * sweat + n1 * .75
        T = T * (1 - (.42 * step(f, 0, .10) + .10 * step(f, .1, .6)))[:, None]
    if mud:
        z = B[:, 2]
        knee = 1.1 - np.linalg.norm((np.stack([B[:, 0], np.abs(B[:, 1]), z], 1) - (.95, .95, 3.75)) / (1.0, .75, 1.0), axis=1)
        f = np.maximum.reduce([knee, .95 - z / 3.4, 1 - np.linalg.norm((np.stack([B[:, 0], np.abs(B[:, 1]), z], 1) - (-1.2, .5, 6.3)) / (.8, .9, .8), axis=1),
                               1 - np.abs(o.limb_place(B, "arm")[0] - .5) / .3 - 2 * (o.b.arm(B) < .5)])
        w = np.clip(step(f - .55 + .5 * mud + n1 * .8, 0, .5) * (.35 + .6 * mud), 0, .95)[:, None]
        m, g = np.array(MT.rgb(color)), np.maximum(np.array(MT.rgb(hexof(p.mats[0]))), .02)
        T = T * (1 - w) + np.minimum(m / g, 6) * w
    p.at["tint"] = T - 1
    return c


# ---------------------------------------------------------------- places on a garment
def on_limb(o, c, limb, t, a, side=1):
    """like o.on_arm, also for legs: share t of the way, a degrees round it (0 front, 90 outer side, 180 back)"""
    if limb == "arm":
        return o.on_arm(c, t, a, side)
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
    s = t[..., None] * (l1 + l2)
    d = np.where(s < l1, (B - A) / l1, (C - B) / l2)
    k = np.where(s < l1, A + (B - A) / l1 * s, B + (C - B) / l2 * (s - l1))
    u = unit(np.cross(d, (1.0, 0, 0)))
    u = u * np.where(u[..., 1:2] < 0, -1, 1)
    f = np.cross(u, d)
    f = f * np.where(f[..., :1] < 0, -1, 1)
    e = f * np.cos(a)[..., None] + u * np.sin(a)[..., None]
    tree, out = c._tree()[0], []
    m = np.array((1, side, 1))
    for q, v, r in zip((k * m).reshape(-1, 3), (e * m).reshape(-1, 3), (np.interp(t, *o.leg_r) + 1.6).ravel()):
        h = tree.ray_cast(q + v * .05, v, r)
        out.append(np.array(h[0]) if h[0] is not None else np.array(tree.find_nearest(q + v * (r - .9))[0]))
    return np.array(out).reshape(t.shape + (3,))


def around(o, c, angle, z):
    """places on the trunk or skirt of c at angles (degrees) and heights (units), seen from the middle of the body"""
    a, z = np.broadcast_arrays(np.radians(np.asarray(angle, float)), np.asarray(z, float))
    tree, out = c._tree()[0], []
    xf, xb, _ = o.girth(z.ravel())
    for x, m, h in zip(a.ravel(), (xf + xb) / 2, z.ravel()):
        d = np.array([np.cos(x), np.sin(x), 0])
        q = np.array([m, 0, h])
        hit = tree.ray_cast(q, d, 2.6)
        out.append(np.array(hit[0]) if hit[0] is not None else np.array(tree.find_nearest(q + d * 1.3)[0]))
    return np.array(out).reshape(a.shape + (3,))


def on_top(o, c, x, y):
    """places on the shoulders of c seen from above: x cm in front of the ridge of the shoulder, y units from the middle"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    tree = c._tree()[0]
    hit = lambda px, py: tree.ray_cast((px, py, 13), (0, 0, -1), 4)[0]
    ys = np.unique(np.round(y, 3))
    top = {}
    for v in ys:
        h = [(q.z, px) for px in np.linspace(-.7, .8, 31) for q in [hit(px, v)] if q is not None]
        top[v] = max(h)[1] if h else .1
    keys = np.array(sorted(top))
    vals = np.convolve(np.pad([top[k] for k in keys], 2, "edge"), np.ones(5) / 5, "valid") if len(keys) > 4 else np.array([top[k] for k in keys])
    out = []
    for a, b in zip(x.ravel(), y.ravel()):
        px = np.interp(b, keys, vals) + a * CM
        q = hit(px, b)
        out.append(np.array(q) if q is not None else np.array(tree.find_nearest((px, b, 10.6))[0]))
    return np.array(out).reshape(x.shape + (3,))


def where(o, c, y=0.0, z=9.5, on="front", t=.4, a=90, side=1, turn=0.0):
    """-> fn(u, v): places on the shell of c, u cm sideways (away from the body's middle on the front and back, towards the back on limbs) and v cm upwards from a point.
    on: front or back (y cm sideways, height z), arm or leg (share t, a degrees, side), top (shoulder: y = cm from the middle; u forwards, v outwards)"""
    k, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    H = Z(z)

    def fn(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        u, v = u * k - v * s, u * s + v * k
        if on in ("front", "back"):
            f = np.sign(y) if y else 1
            return o.front(c, (y + u * f) * CM, H + v * CM, on == "back")
        if on == "top":
            return on_top(o, c, u, (abs(y) + v) * CM * side)
        L = 61.7 if on == "arm" else 75.3
        r = fn.r
        return on_limb(o, c, on, t - v / L, a + np.degrees(u / r), side)
    if on in ("arm", "leg"):
        q = on_limb(o, c, on, np.array([t]), np.array([float(a)]), side)
        fn.r = max(float(o.limb_place(q, on)[2][0]) / CM, 4)
    return fn


# ---------------------------------------------------------------- tailoring
def sewn(o, c, B, mat=None, up=0.0, lift=.05, thick=.18, rows=(.3,), wall=0.0, shift=(0, 0), label=None, uv=None, strength=1.0, wear=True):
    """a piece of cloth sewn on c. B: places on the shell (rows, columns, 3); up: relief in cm (same shape); rows: distances of the stitches from the border; wall: height of its border (bellows)"""
    r, k = B.shape[:2]
    up = np.broadcast_to(np.asarray(up, float), (r, k)).copy()
    if wall:
        up = up + wall
        B = np.pad(B, ((1, 1), (1, 1), (0, 0)), "edge")
        up = np.pad(up, 1)
        r, k = r + 2, k + 2
    P, N = c.at(B.reshape(-1, 3), (lift + up.ravel()) * CM + c.thick)
    V = P.reshape(r, k, 3)
    g = grid(V, mat=mat or c.part.mats[0])
    if (g.normals() * N).sum() < 0:
        g = g.flip()
    g.at["base"] = B.reshape(-1, 3)
    su = np.concatenate([np.zeros((r, 1)), np.cumsum(np.linalg.norm(np.diff(V, axis=1), axis=2), 1)], 1) / CM
    sv = np.concatenate([np.zeros((1, k)), np.cumsum(np.linalg.norm(np.diff(V, axis=0), axis=2), 0)], 0) / CM
    e = np.stack([su, su[:, -1:] - su, sv, sv[-1:] - sv])
    i, d = e.argmin(0), e.min(0)
    rw = list(rows) + [99] * (2 - len(rows))
    g.at["sd"] = np.stack([d - rw[0], d - rw[1], np.where(i < 2, sv, su)], 2).reshape(-1, 3)
    g.at["sa"] = np.full(r * k, float(strength if len(rows) else 0))
    if uv is None:
        g.uv = o.unroll(g, c.axes) + np.array(shift, float)
    elif uv == "own":
        g.uv = np.stack([np.tile(np.linspace(0, 1, k), r), np.repeat(np.linspace(0, 1, r), k)], 1)[g.lv]
    g.w = o._from(c, P)
    if c.part.at.get("tint") is not None:
        g.at["tint"] = c.part.at["tint"][np.array([c.kd.find(q)[1] for q in P])]
    s = thicken(g, thick * CM, 0)
    if wear:
        o.layer(s, label or c.label + "_trim", None, False, grow=False)
    return s


def seam(o, c, B, width=.9, mat=None, rows=(.16,), up=.05, label=None):
    """a flat-felled seam (or a tape) along places B (n, 3) on the shell"""
    B = path(np.asarray(B), max(6, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / .1)))
    for _ in range(3):
        B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
    M = o._shell_normals(c, B)
    S = unit(np.cross(M, np.gradient(B, axis=0))) * width * CM / 2
    return sewn(o, c, np.stack([B - S, B - S * .4, B + S * .4, B + S], 1), mat, up=np.array([[0, up, up, 0]]), lift=.0, thick=.04, rows=rows, label=label or c.label + "_seams")


def seams(o, c, what="all"):
    """the usual seams: armholes, sides, shoulders, back yoke of a jacket; out- and inseams of trousers"""
    if c.axes.get("arm") is not None:
        tree = c._tree()[0]
        for s in (1, -1):
            q, B = np.array([.02, s * 1.14, 9.75]), []
            for w in np.radians(np.linspace(-138, 138, 40)):
                d = np.array([np.sin(w), s * .291 * np.cos(w), .957 * np.cos(w)])
                h = tree.ray_cast(q, d, 2.5)
                if h[0] is not None:
                    B.append(h[0])
            if len(B) > 20:
                seam(o, c, np.array(B))
        z0 = min(9.0, 8.9)
        hem = c.part.at["base"][:, 2].min()
        if hem < 8.2:
            for a in (92, -92):
                seam(o, c, around(o, c, a, np.linspace(8.75, hem + .06, 24)))
        seam(o, c, o.front(c, np.linspace(-1.02, 1.02, 24), 9.95 + .05 * np.cos(np.linspace(-1.5, 1.5, 24)), True))
    if c.axes.get("leg") is not None:
        t1 = float(np.percentile(o.limb_place(c.part.at["base"][c.part.at["base"][:, 2] < 5.8], "leg")[0], 99.5)) - .01
        for s in (1, -1):
            seam(o, c, on_limb(o, c, "leg", np.linspace(.03, t1, 44), np.full(44, 92.0), s))


def pocket(o, c, y=9.0, z=9.55, w=14.0, h=15.0, flap=5.5, point=1.5, shape="point", turn=0.0, pleat=True, full=.7, bellows=0.0, corner=1.6, cut=0.0, button=HORN, studs=1, br=.8, mat=None, on="front", t=.4, a=90, side=1, label=None, lift=.05, ajar=0.0):
    """patch pocket with flap. Place: middle of its upper edge, see where(). flap 0: open pocket. shape of the flap: square, point, scallop, round, slant; point: how far its middle reaches lower.
    pleat: box pleat down the middle; full: cm it bulges; bellows: height of its folded sides; corner: cm of the cut lower corners; cut: cm its outer upper corner is lower (slash opening);
    studs: 0 hidden, 1 or 2 buttons; turn: slanted (degrees, upper edge leans to the arm); ajar: cm the flap stands off"""
    m = mat or c.part.mats[0]
    at = where(o, c, y, z, on, t, a, side, turn)
    n = max(8, int(h / 1.1))
    u = np.linspace(-1, 1, 13)
    if pleat:
        u = np.sort(np.concatenate([u[np.abs(u) > .3], [-.21, -.18, -.06, .06, .18, .21]]))
    v = np.linspace(0, h, n)
    q = np.clip((v - h + corner) / max(corner, .01), 0, 1)
    hw = w / 2 - corner * (1 - np.sqrt(np.clip(1 - q * q, 0, 1))) * .85
    V = -v[:, None] - cut * np.clip(u, -1, 1)[None] * .5 * (1 - v[:, None] / h) - cut * .5 * (1 - v[:, None] / h)
    bulge = lambda uu, vv: full * np.sin(np.pi * np.clip((uu + 1) / 2, .02, .98)) ** .6 * np.sin(np.pi * np.clip(vv / h * .82 + .14, 0, 1)) ** .8
    up = bulge(u[None], v[:, None]) + (np.interp(np.abs(u), [0, .06, .18, .21, 1], [.10, .10, .16, 0, 0])[None] if pleat else 0)
    sewn(o, c, at(u[None] * hw[:, None], V), m, up, lift, wall=bellows, shift=(.37, .61), label=label)
    if not flap:
        return at
    fu = np.linspace(-1, 1, 15)
    e = np.abs(fu)
    low = flap + {"square": 0 * e, "point": point * (1 - e), "scallop": point * (.5 + .5 * np.cos(np.pi * np.clip(e * 1.25, 0, 1))) - .25 * point * (e > .8), "round": -point * np.clip(e - .55, 0, 1) ** 2 * 5, "slant": -point * fu}[shape]
    s = np.linspace(-.07, 1, max(5, int(flap / .9)))
    fv = s[:, None] * low[None]
    lid = lift + bellows + bulge(fu[None] * .96, np.clip(fv, 0, h)) + .24 + (.16 + ajar) * np.clip(s, 0, 1)[:, None] ** 2
    lid[0] = lift + .10
    sewn(o, c, at(fu[None] * w * .52, -fv - cut * .5 * (1 + fu[None])), m, lid, 0, thick=.2, rows=(.35,), shift=(.83, .27), label=label)
    if studs and button:
        x = [0.0] if studs == 1 else [-w * .33, w * .33]
        z_ = np.interp(np.array(x) / (w / 2), fu, low) - 1.5
        o.buttons(c, at(np.array(x), -z_), button, br, lift=lift + bellows + float(bulge(0, flap)) + .55 + ajar * .6, kind="flat", label="buttons")
    return at


def neckline(c, step_=.085):
    """the whole neck edge on the shell (also where garment.py loses its corners): points from the left front end round the back to the right one, closed?"""
    c.edges("neck")
    l, lab = max(c._rims, key=lambda r: sum(x == "neck" for x in r[1]))
    b = c.part.at["base"][l]
    lab = np.array(lab)
    on = (lab == "neck") | ((lab == "") & (b[:, 2] > 10.2))
    closed = bool(on.all())
    if closed:
        P = np.roll(b, -int(np.argmax(b[:, 0] - np.abs(b[:, 1]))), 0)
        P = np.concatenate([P, P[:1]])
    else:
        k = int(np.argmin(on))
        b, on = np.roll(b, -k, 0), np.roll(on, -k)
        e = np.nonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))[0].reshape(-1, 2)
        i, j = max(e, key=lambda q: q[1] - q[0])
        P = b[i:j]
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    P = path(P, max(16, int(L / step_)))
    if not closed:                                              # the edge may run on down the front: only its level part carries a collar
        T = unit(np.gradient(P, axis=0))
        low = P[:, 2] < np.percentile(P[:, 2], 30) - .12
        ok = np.nonzero((np.abs(T[:, 2]) < .72) & ~low)[0]
        P = P[ok[0]:ok[-1] + 1]
    return (P[::-1] if P[len(P) // 5, 1] < 0 else P), closed


def fallen(near, F, out, f, tq, lift, closed=False, lo=-84, hi=26, calmer=.2):
    """cloth that hangs from points F, goes outwards (unit vectors out) and lies down on what is below. near(P) -> nearest point, normal, distance;
    f: its length in units at every point, tq: shares of it for the rows, lift(x): distance to the ground at share x. Returns rows of points"""
    pos, rows, was = F.copy(), [], 0.0
    for x in tq:
        ds, L = f * (x - was), np.broadcast_to(lift(x), len(F))
        was, new, todo, best = x, pos.copy(), np.arange(len(F)), np.full(len(F), -9.0)
        for a in np.radians(np.arange(lo, hi + 1, 10)):
            q = pos[todo] + (out[todo] * np.cos(a) + np.array([0, 0, np.sin(a)])) * ds[todo, None]
            D = near(q)[2]
            m = D > best[todo] + 1e-3
            new[todo[m]], best[todo[m]] = q[m], D[m]
            todo = todo[D < L[todo] * .92]
            if not len(todo):
                break
        for _ in range(2):
            a, b = (np.roll(new, 1, 0), np.roll(new, -1, 0)) if closed else (np.concatenate([new[:1], new[:-1]]), np.concatenate([new[1:], new[-1:]]))
            m = new * (1 - 2 * calmer) + (a + b) * calmer
            new = m if closed else np.concatenate([new[:1], m[1:-1], new[-1:]])
        _, N, D = near(new)
        new = new + N * np.clip(L - D, 0, .15)[:, None]
        rows.append(new)
        pos = new
    return np.array(rows)


def nearest(c, body=None):
    """near() for the outside of a draped garment"""
    t, own = c.part.tris()
    tree, N = BVHTree.FromPolygons(c.part.v.tolist(), c.part.lv[t].tolist()), c.part.normals()
    tri = c.part.lv[t]
    rim = np.unique(np.concatenate(rims(c.part)))
    kd = KDTree(len(rim))
    for i, q in enumerate(c.part.v[rim]):
        kd.insert(q, i)
    kd.balance()

    def near(P):
        r = [tree.find_nearest(q) for q in P]
        C, i = np.array([a[0] for a in r]), np.array([a[2] for a in r])
        n = unit(N[tri[i]].sum(1))
        d, e = P - C, np.linalg.norm(P - C, axis=1)
        D = (d * n).sum(1)
        edge = np.array([kd.find(q)[2] for q in C]) < .07       # beside or above an open edge the plain distance counts
        w = edge & (D > -.55 * e)
        return C, np.where((w & (e > .02))[:, None], unit(d), n), np.where(w, e, D)
    return near


def leaf(o, c, stand=3.0, fall=7.0, tip=1.5, ahead=2.0, mat=None, puff=.25, front=.35, rows=(.5,), thick=.22, label=None, lean=.10, soft=0.0, back=None, roll=.34, folds=0.0, seed=0, line=None):
    """a turned-down collar: stands up from the neck edge, folds over and lies on the shoulders. stand: height at the back, front: share of it left at the ends; fall: depth of the leaf from the fold;
    tip: cm more at the front corners; ahead: cm the corners point forwards; puff: how far it stands off; soft: waviness; roll: radius of the fold.
    back = (fall, puff, roll) in the middle of the back, growing from the front values: hoods lying down, sailor collars; line: own places instead of the neck edge"""
    B, closed = line if line is not None else neckline(c)
    for _ in range(8):
        B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
    k = len(B)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]) / CM
    P, _ = c.at(B, c.thick * .5)
    for _ in range(4):
        P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
    end = np.full(k, 99.0) if closed else np.minimum(s, s[-1] - s)
    e = np.clip(np.minimum(s, s[-1] - s) / (s[-1] / 2), 0, 1)
    h = stand * (front + (1 - front) * step(e, 0, .55)) if not closed else np.full(k, float(stand))
    f = fall + tip * np.clip(1 - end / 7, 0, 1) ** 1.4
    rr, pf = np.full(k, float(roll)), np.full(k, float(puff))
    if back:
        g = step(e, .12, .95) ** 1.25
        f, pf, rr = f + (back[0] - f) * g, pf + (back[1] - pf) * g, rr + (back[2] - rr) * g
    out = unit(np.concatenate([P[:, :2] - (.18, 0), np.zeros((k, 1))], 1))
    for _ in range(6):
        out[1:-1] = unit(out[1:-1] * .5 + (out[:-2] + out[2:]) * .25)
    up = unit(np.array([[.10, 0, 1.0]]) - out * lean)
    R = [P + up * (h * x * CM)[:, None] - out * .01 for x in np.linspace(-.15, .92, 5)]
    for a in (35, 90, 145):
        a = np.radians(a)
        R.append(P + up * ((h + np.sin(a) * rr * .8) * CM)[:, None] + out * ((1 - np.cos(a)) * rr * CM)[:, None])
    k0 = len(R)
    nq = max(9, int(f.max() / 1.3))
    tq = np.linspace(1 / nq, 1, nq)
    wav = np.abs(soft * noise(np.stack([s * .22, 0 * s, 0 * s], 1), 5 + seed))
    lift = lambda x: c.thick + (thick * .6 + .10 + (pf + soft * .5) * np.sin(np.pi * min(x * .9 + .1, 1)) ** .8 + wav * x) * CM
    T = np.gradient(P, axis=0) * (1, 1, 0)
    go = np.where(s < s[-1] / 2, -1, 1)[:, None] * unit(T)
    gap = np.linalg.norm(P[0] - P[-1])
    if gap < .22:                                               # closed collars: the points spread to the sides
        go = go * (1, -1, 1)
    go = go * (ahead * np.clip(1 - end / 6.5, 0, 1) ** 1.2)[:, None]
    near = nearest(c)
    W = fallen(near, R[-1] + out * (.08 * CM), out, f * CM, tq, lift, closed)
    if ahead and not closed:
        for i, x in enumerate(tq):
            q = W[i] + go * (x ** 1.3) * CM
            _, N, D = near(q)
            W[i] = q + N * np.clip(lift(x) - D, -.10, .3)[:, None] * (np.abs(go).sum(1) > 1e-6)[:, None]
    V = np.concatenate([np.stack(R), W])
    for _ in range(2):
        V[k0 - 1:-1] = V[k0 - 1:-1] * .5 + (V[k0 - 2:-2] + V[k0:]) * .25
    if folds:                                                   # slack cloth of a hood: creases running down from the opening
        Q = np.stack([np.tile(s * .30, len(V)), np.repeat(np.concatenate([np.zeros(k0), tq * 1.3]), k), 0 * np.tile(s, len(V))], 1)
        cr = np.clip(1 - np.abs(noise(Q, seed + 2)) / .3, 0, 1).reshape(V.shape[:2]) * folds * e[None] ** .5
        cr[:k0 - 3] = 0
        V = V + (out[None] * .7 + np.array([0, 0, .7])) * (cr * CM)[..., None]
    g = grid(V, mat=mat or c.part.mats[0])
    nn = g.normals().reshape(V.shape)[k0 + 4]
    if (nn * (out + (0, 0, 1))).sum() < 0:
        g = g.flip()
    r = len(V)
    qd = np.concatenate([np.full((k0, k), 99.0), (1 - tq)[:, None] * f[None]])
    ed = np.where(np.arange(r)[:, None] >= k0, end[None] * np.ones((r, 1)), 99.0)
    d = np.minimum(qd, ed)
    g.at["sd"] = np.stack([d - rows[0] if rows else d * 0 + 99, d * 0 + 99, np.where(qd < ed, s[None] * np.ones((r, 1)), qd)], 2).reshape(-1, 3)
    g.at["sa"] = np.ones(r * k)
    i = np.array([_kd(c).find(q)[1] for q in np.concatenate([np.repeat(P[None], k0, 0).reshape(-1, 3), W.reshape(-1, 3)])])
    g.at["base"] = c.part.at["base"][i]
    g.uv = np.stack([np.tile(s * CM, r), np.repeat(np.concatenate([np.linspace(0, .3, k0), .3 + tq * fall * CM]), k)], 1)[g.lv]
    x = np.repeat(np.concatenate([np.linspace(0, 1, k0 - 1), np.linspace(1, .1, nq + 1)]) * .32, k)
    g.w = {b: w[i] * (1 - x) for b, w in c.part.w.items() if w[i].max() > .004}
    g.w["Neck"] = g.w.get("Neck", 0) + x
    if c.part.at.get("tint") is not None:
        g.at["tint"] = c.part.at["tint"][i]
    p = thicken(g, thick * CM, 0)
    o.layer(p, label or c.label + "_collar", None, False, grow=False)
    return p


def _kd(c):
    if getattr(c, "kd", None) is None:
        c.kd = KDTree(len(c.part.v))
        for i, q in enumerate(c.part.v):
            c.kd.insert(q, i)
        c.kd.balance()
    return c.kd


def lapels(o, c, top=10.35, low=9.55, gap=(.3, 3.4), width=(.8, 7.0), mat=None, corner=1.0, label=None):
    """the turned-out upper corners of an open front, below the collar. gap, width: half opening and breadth in cm at the lower and upper end"""
    t = np.linspace(0, 1, 12)
    for s in (1, -1):
        g, w = np.interp(t, [0, 1], gap), np.interp(t, [0, .85, 1], [width[0], width[1], width[1] - corner])
        u = np.array([-.04, 0, .06, .2, .4, .6, .8, 1.0])
        Y = s * (g[:, None] + w[:, None] * u[None])
        up = np.array([-.2, .25, .42, .36, .28, .24, .20, .16])[None] * np.clip(t * 3, .3, 1)[:, None]
        B = o.front(c, Y * CM, low + (top - low) * t[:, None] + (.05 * u[None] * t[:, None] ** 3))
        sewn(o, c, B, mat, up, .10, thick=.2, rows=(.5,), shift=(1.3, .4), label=label or c.label + "_collar")


def placket(o, c, z0, z1, width=3.6, y=0.0, buttons=5, button=HORN, mat=None, r=.8, rows=(.35,), first=None, back=False, up=.10):
    """the strip down a closed front, with its buttons (0: hidden under a fly)"""
    z0, z1 = Z(z0), Z(z1)
    n = max(8, int(abs(z0 - z1) / .12))
    zz = np.linspace(z1, z0, n)
    u = np.array([-.5, -.46, -.25, 0, .25, .46, .5]) * width + y
    sewn(o, c, o.front(c, u[None] * CM, zz[:, None], back), mat, np.array([[0, up, up, up, up, up, 0]]), .08, thick=.16, rows=rows, shift=(.2, .9))
    if buttons:
        t = np.linspace(first if first is not None else .04, .97, buttons)
        o.buttons(c, o.front(c, np.full(buttons, y * CM), z0 + (z1 - z0) * t, back), button, r, lift=.42 + up, kind="flat")


def rolled(o, c, height=6.5, turns=3, out=.75, mat=None, seed=0, sides=(1, -1)):
    """rolled-up sleeves: a thick uneven band round the end of a short sleeve"""
    f = c.part.at["base"]
    a = o.b.arm(f) > .5
    end = np.percentile(o.limb_place(f[a])[0], 99) - .006
    ang = np.linspace(-180, 180, 48, endpoint=False)
    x = np.array([0, .02, .05] + [v for i in range(1, turns) for v in (i / turns - .05, i / turns, i / turns + .03)] + [.93, .985, 1.0, .99, .95])
    lev = np.zeros(len(x))
    lev[0], lev[1:3] = .1, (.55, .72)
    k = 3
    for i in range(1, turns):
        lev[k:k + 3] = (.78 + .18 * (i - 1), .84 + .18 * (i - 1), 1.02 + .18 * (i - 1))
        k += 3
    lev[k:] = (1.0 + .18 * (turns - 1), .92 + .15 * turns, .5, .0, -.35)
    for s in sides:
        q = np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0 * ang], 1)
        slip = .9 * noise(q * 1.1, seed + 3 * s + 5)
        V, N_ = [], []
        for j, (xx, l) in enumerate(zip(x, lev)):
            wob = noise(np.c_[q[:, :2] * 1.6, np.full(48, xx * 2.2)], seed + s + 7)
            t = end - (height * (1 - xx) + slip * (1 - xx) * np.clip(xx * 8, 0, 1) + .5 * wob * (0 < xx < 1)) / 61.7
            P, N = c.at(o.on_arm(c, t, ang, s), 0)
            C = P.mean(0)
            r = np.linalg.norm(P - C, axis=1)
            rm = np.maximum(r, r.mean() * .97) + (l * out * (1 + .28 * wob) + .12) * CM
            V.append(C + (P - C) / r[:, None] * rm[:, None])
        g = grid(np.array(V), wrap=True, mat=mat or c.part.mats[0])
        ce = np.repeat(np.array(V).mean(1), 48, 0)
        if (g.normals() * (g.v - ce)).sum() < 0:
            g = g.flip()
        g.uv = np.stack([np.tile(ang / 57.3 * .55, len(x)), np.repeat(x * height * CM, 48)], 1)[g.lv]
        i = [c.kd.find(v)[1] for v in g.v] if getattr(c, "kd", None) else None
        g.w = o._from(c, g.v)
        if c.part.at.get("tint") is not None:
            g.at["tint"] = c.part.at["tint"][np.array([c.kd.find(v)[1] for v in g.v])]
        o.layer(g, c.label + "_rolls", None, False, grow=False)


def shirtcuffs(o, c, height=6.0, button=HORN, mat=None, slit=150):
    """buttoned shirt cuffs"""
    o.cuffs(c, height, mat, out=.22, flare=.05, slit=None)
    f = c.part.at["base"]
    end = np.percentile(o.limb_place(f[o.b.arm(f) > .5])[0], 99) - .012
    for s in (1, -1):
        if button:
            o.buttons(c, o.on_arm(c, np.array([end - height * .5 / 61.7]), np.array([float(slit)]), s), button, .7, lift=.75, kind="flat")


def straps(o, c, width=(4.6, 3.6), length=11.5, outer=19.0, mat=None, button=HORN, point=1.2, sides=(1, -1)):
    """shoulder straps, buttoned near the neck"""
    v = np.append(np.linspace(0, 1, 9), 1.0)
    for s in sides:
        u = np.linspace(-1, 1, 7)
        w = np.interp(v, [0, 1], width) / 2
        w[-1] *= .25
        Y = outer - v[:, None] * length - np.where(np.arange(10) == 9, point, 0)[:, None] + 0 * u[None]
        B = on_top(o, c, u[None] * w[:, None], s * Y * CM)
        sewn(o, c, B, mat, .12 * np.ones((10, 7)), .10, thick=.2, rows=(.35,), shift=(.9, .1), label=c.label + "_straps")
        if button:
            o.buttons(c, on_top(o, c, np.array([0.0]), np.array([s * (outer - length + 1.0) * CM])), button, .75, lift=.65, kind="flat")


def zipper(o, c, B, mat="brass", tape=None, width=2.4, pull=True, every=.36, label=None):
    """a zip along places B (n, 3) on the shell: tape, teeth, slider at the first point"""
    B = path(np.asarray(B, float), max(8, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / .09)))
    seam(o, c, B, width, tape or "canvas %s wear=.3" % ("#%02x%02x%02x" % tuple(int(int(hexof(c.part.mats[0])[i:i + 2], 16) * .7) for i in (1, 3, 5))), (.35,), .03, label or c.label + "_zip")
    P, N = c.at(B, c.thick + .16 * CM)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.arange(0, s[-1], every * CM / 2)
    Q, M = (np.stack([np.interp(t, s, X[:, i]) for i in range(3)], 1) for X in (P, N))
    M, T = unit(M), unit(np.gradient(Q, axis=0))
    S = unit(np.cross(M, T))
    q = box(every * .8, .34, .16, mat).scale(CM)
    out = []
    W = o._from(c, Q)
    for i in range(len(Q)):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([T[i], S[i], M[i]], 1), Q[i] + S[i] * (.10 * CM if i % 2 else -.10 * CM)
        out.append(q.xf(m).skin({b: x[i] for b, x in W.items() if x[i] > .02}))
    if pull:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([T[0], S[0], M[0]], 1), Q[0]
        p = box(1.1, .85, .45, mat, bevel=.1) + (box(2.6, .55, .12, mat, bevel=.05).move(1.5, 0, .35))
        out.append(p.scale(CM).xf(m).skin({b: x[0] for b, x in W.items() if x[0] > .02}))
    o.layer(join(out), label or c.label + "_zip", None, False, grow=False)


# ---------------------------------------------------------------- garments
def shoes(o, part, top=20.0, label="boots"):
    """puts finished shoes or boots on (a Part from limbs.shoe) and takes away the foot inside them, up to top cm"""
    o.layer(part, label, None, True, grow=False)
    o.b.part = o.b.part.keep(o.b.part.centers()[:, 2] > top * CM)


def simulated(o, kind, label, mat, crumple=1.0, seed=0, belt=None, sweat=0.0, mud=0.0, fade=0.0, zones=None, cover=True, trunk_only=False, shape=None, torn=0, **k):
    """one of o.top, o.legs, o.skirt ... with creases, sweat and mud. shape(c): own change to c.part before it is worn"""
    MT.make(mat)
    c = getattr(o, kind)(label, mat, wear=False, **k)
    if kind == "top":
        calm(c.part)
    rumple(o, c, crumple, seed, belt, zones)
    tone(o, c, sweat, mud, seed, fade=fade)
    if shape:
        shape(o, c)
    if torn:
        ragged(o, c, torn, seed=seed)
    o.wear(c, cover=cover, trunk_only=trunk_only)
    if torn and getattr(c, "threads", None) is not None:
        o.layer(o.weights(c.threads, smooth=0), label + "_threads", None, False, grow=False)
    c.sweat, c.mud = sweat, mud
    return c


def tuck_in(o, c, z=8.12, w=.26):
    """presses the lower end of a top against what it is sewn to or stuck into; the cloth above bags over it"""
    p = c.part
    x = step(p.at["base"][:, 2], z, z - w)
    i = np.nonzero((x > 0) & (o.b.arm(p.at["base"]) < .5))[0]
    C, N, D = o.env.near(p.v[i])
    p.v[i] = p.v[i] * (1 - x[i, None]) + (C + N * (.12 * CM)) * x[i, None]
    c._t = None


def boot_share(height):
    """share of the leg at a height in cm (upper edge of the boots)"""
    z = height * CM
    return float(np.interp(-z, [-6.62, -3.82, -1.06, 0], [0, .5, 1, 1.19]))


LEGS = dict(fatigue=dict(ease={0: 2.0, .25: 2.1, .5: 2.0, .75: 1.8, 1: 1.8}, full=(1.07, 1.16)), jungle=dict(ease={0: 2.4, .25: 2.7, .5: 2.6, .75: 2.3, 1: 2.3}, full=(1.08, 1.20)), slim=dict(ease={0: 1.4, .25: 1.4, .5: 1.3, .75: 1.3, 1: 1.3}, full=(1.05, 1.12)),
            wide=dict(ease={0: 3.0, .25: 3.4, .5: 3.6, .75: 3.8, 1: 4.2}, full=(1.08, 1.16)), shorts=dict(ease={0: 2.6, .25: 3.2, .5: 4.2}, full=(1.06, 1.12)))


def trousers(o, mat=OLIVE, cut="fatigue", ends="bloused", boot=27, length=None, waist=8.15, cargo=None, hip=None, slash=True, knees=False, band=None, fly=False, seamed=True, crumple=1.0, sweat=0.0, mud=0.0, seed=0, label="trousers", flapped=dict(), **k):
    """field trousers. cut: fatigue jungle slim wide shorts. ends: bloused (gathered over boots of height boot cm), straight, tucked (into long boots, puttees, gaiters up to boot cm), rolled, drawn (cord at the ankle), cut (ragged).
    cargo: None, 'square', 'slant', 'point' or a dict for pocket(); hip: back pockets (default: only with band); slash: front pockets; knees: patches; band: height of a visible waistband (shirt worn inside)"""
    m = worn(mat)
    hip = bool(band) if hip is None else hip                    # under a jacket nobody sees them
    waist = 8.0 if band and waist == 8.15 else waist
    s = {**dict(slack=1.05), **LEGS[cut]}
    if cut == "shorts":
        ends, length = "straight" if ends == "bloused" else ends, length or .37
        s["pins"] = ("waist",)
    top = boot_share(boot)
    e = s["ease"]
    if ends in ("bloused", "drawn"):
        top = top if ends == "bloused" else .955
        s.update(length=length or top + .025, slack=1.10, ease={**{a: b for a, b in e.items() if a < top - .13}, top - .10: lin(top - .1, e.items()), top - .02: 1.7 if ends == "bloused" else 1.0, 1.0: 1.7 if ends == "bloused" else .7})
    elif ends == "tucked":
        s.update(length=length or .9, tuck=top)
    elif ends in ("straight", "rolled"):
        s.update(length=length or (.975 if ends == "straight" else .80), pins=("waist",))
    s.update(k)
    c = simulated(o, "legs", label, m, crumple, seed, None, sweat, mud, waist=waist, **s)
    if seamed:
        seams(o, c)
    zw = Z(waist)
    if band:
        B = around(o, c, np.linspace(-180, 180, 73), np.linspace(zw - band * CM, zw, 4)[:, None])
        sewn(o, c, B, m, .10, .06, thick=.16, rows=(.3,), label=label + "_band")
        if fly is not None:
            o.buttons(c, o.front(c, [0.0], [zw - band * CM * .5]), HORN, .8, lift=.45, kind="flat")
    if slash:
        for s_ in (1, -1):
            a = np.linspace(48, 80, 8) * s_
            seam(o, c, around(o, c, a, np.linspace(zw - .32, zw - 1.45, 8)), 1.1, up=.14)
    if cut != "shorts" or length:
        if hip:
            for s_ in (1, -1):
                pocket(o, c, s_ * 8.2, 7.15, 13, 13, 5, on="back", side=s_, pleat=False, full=.35, corner=1.2, **flapped)
    if cargo:
        q = dict(square=dict(shape="square", point=0, studs=2), point=dict(shape="point", studs=1), slant=dict(shape="square", point=0, turn=12, studs=2))[cargo if isinstance(cargo, str) else "square"]
        q = {**dict(w=17, h=19, flap=6, bellows=.55, full=.9, t=.335, a=86, corner=.6), **q, **flapped, **(cargo if isinstance(cargo, dict) else {})}
        for s_ in (1, -1):
            pocket(o, c, on="leg", side=s_, **q)
    if knees:
        for s_ in (1, -1):
            at = where(o, c, on="leg", t=.50, a=4, side=s_)
            sewn(o, c, at(np.linspace(-8, 8, 13)[None], np.linspace(-11, 11, 15)[:, None]), m, .05, .06, rows=(.35, 1.0), shift=(.5, .3), label=label + "_trim")
    if ends == "rolled":
        turnups(o, c)
    if ends == "drawn":
        for s_ in ("L", "R"):
            o.band(s_ + "Leg", .945, 1.0, m, label=label + "_ties", thick=.35)
    return c


def turnups(o, c, height=5.0, out=.5, sides=(1, -1)):
    """trouser legs rolled or turned up at the end"""
    f = c.part.at["base"]
    end = np.percentile(o.limb_place(f[f[:, 2] < 5.5], "leg")[0], 99) - .006
    ang = np.linspace(-180, 180, 45)
    x = np.array([0, .03, .5, .96, 1.0, .97])
    l = np.array([.1, .7, .8, .9, .5, -.2]) * out
    for s in sides:
        B = np.stack([on_limb(o, c, "leg", end - height * (1 - v) / 75.3, ang, s) for v in x])
        sewn(o, c, B, None, l[:, None] * (1 + .4 * noise(np.stack([np.cos(np.radians(ang)) * 2, np.sin(np.radians(ang)) * 2, 0 * ang + s * 3], 1), 4)[None]), .05, .15, rows=(), shift=(.4, .2), label=c.label + "_trim")


SLEEVES = dict(long=dict(sleeve=.96), buttoned=dict(sleeve=.965), rolled=dict(sleeve=.385), short=dict(sleeve=.40, pins=("neck",)), none=dict(sleeve=None), pushed=dict(sleeve=.70, slack=(1.02, 1.25)), knit=dict(sleeve=.915), wide=dict(sleeve=.955, pins=("neck",)))
_P = lambda y, z, w=14, h=15, flap=5.5, **k: dict(y=y, z=z, w=w, h=h, flap=flap, **k)
PLAN = dict(none=[], two=[_P(9.2, 9.55)], open=[_P(9.2, 9.5, 12, 13, 0)], low=[_P(10.0, 7.3, 16, 17, 0)], four=[_P(9.2, 9.55), _P(10.0, 7.55, 16.5, 17, 6)], jungle=[_P(10.4, 9.62, 13.5, 15.5, turn=11), _P(11.2, 7.62, 15.5, 17, 6, turn=11)],
            snaps=[_P(9.8, 9.45, 15, 17, 6.5, shape="square", point=0, studs=2, turn=7, pleat=False), _P(10.8, 7.3, 18, 19, 7, shape="square", point=0, studs=2, pleat=False)],
            tap=[_P(9.9, 9.55, 14.5, 17, 6, shape="square", point=0, studs=2, turn=20, pleat=False), _P(11.0, 7.35, 18, 20, 7, shape="square", point=0, studs=2, bellows=.5, pleat=False)],
            plain=[_P(9.6, 9.45, 16, 18, 6.5, studs=1, pleat=False), _P(10.8, 7.3, 18.5, 20, 7, studs=1, pleat=False)], slashes=[_P(9.6, 9.3, 13, 15, 5, shape="square", point=0, turn=20, pleat=False, studs=1)],
            zips=[dict(y=9.2, z=9.35, w=15, turn=62, zip=True), dict(y=12.2, z=7.35, w=16, turn=66, zip=True)], chestzips=[dict(y=8.6, z=9.4, w=17, turn=58, zip=True)], flight=[dict(y=8.8, z=9.25, w=16, turn=48, zip=True)],
            pouch=[_P(0, 8.75, 26, 19, 8, shape="square", point=0, studs=2, pleat=False, one=True)], lowflaps=[_P(10.6, 7.25, 16, 17, 7, pleat=False, studs=1)])
# what a jacket has besides its cut; every value can be given to jacket()
BASE = dict(collar="open", close=9.6, sleeves="long", pockets="none", buttons=5, button=HORN, zip=None, low=None, shoulder=False, belt=None, flapped={}, seamed=True, crumple=1.0, sweat=0.0, mud=0.0, fade=0.0, seed=0, label="jacket", leafs={},
            elbows=False, knit=(), rib=None, hood=None, hoods={}, ruff=None, tail=0, drawn=(), under=None, fur=None)
STUD = "steel #4a4a42 rough=.35"
_smock = dict(straight=.85, flare=1, full=(1.13, 1.2, 1.1), slack=(1.03, 1.12), pockets="snaps", button=STUD, buttons=None)
CUTS = dict(
    # shirts and blouses
    jungle=dict(hem=6.2, ease=dict(chest=1.8, waist=1.9, hip=2.2), straight=.6, flare=2, arm=(2.6, 2.3, 1.1), full=(1.13, 1.2, 1.14), slack=(1.02, 1.11), pockets="jungle"),
    fatigue=dict(hem=6.75, ease=dict(chest=1.7, waist=1.6, hip=1.8), straight=.5, flare=1, arm=(2.4, 2.1, 1.0), full=(1.12, 1.18, 1.10), slack=(1.02, 1.10), pockets="two"),
    tucked=dict(hem=7.45, ease=dict(chest=2.0, waist=.9, hip=.6), straight=.3, arm=(2.4, 2.1, 1.0), full=(1.13, 1.18, 1.04), slack=(1.06, 1.10), cinch=(8.0,), pockets="two"),
    belted=dict(hem=6.2, ease=dict(chest=2.0, waist=.9, hip=2.2), straight=.2, flare=3, arm=(2.4, 2.1, 1.1), full=(1.13, 1.18, 1.18), slack=(1.04, 1.10), cinch=(8.05,), pockets="two"),
    loose=dict(hem=6.4, ease=dict(chest=2.6, waist=3.2, hip=3.2), straight=.9, flare=3, arm=(3.4, 3.2, 3.0), full=(1.14, 1.2, 1.2), slack=(1.02, 1.05)),
    legion=dict(hem=7.45, ease=dict(chest=1.0, waist=.6, hip=.5), straight=.1, arm=(1.6, 1.5, .8), full=(1.07, 1.10, 1.02), slack=(1.04, 1.06), cinch=(8.0,), pockets="two", sleeves="rolled", close=8.9, shoulder=True, buttons=4, crumple=.8),
    # jump smocks
    denison=dict(_smock, hem=5.8, ease=dict(chest=3.4, waist=3.2, hip=3.4), arm=(3.2, 2.9, 1.7), collar="part", close=9.95, zip="half", low=8.7, sleeves="knit", shoulder=True, tail=24, knit=("cuff",)),
    lizard=dict(_smock, hem=6.05, ease=dict(chest=3.0, waist=2.6, hip=3.0), arm=(3.0, 2.7, 1.5), collar="part", close=9.9, zip="full", sleeves="buttoned", shoulder=True, pockets="tap", tail=16),
    windproof=dict(_smock, hem=5.9, ease=dict(chest=3.2, waist=2.4, hip=3.4), arm=(3.2, 2.9, 1.6), collar="part", close=9.9, zip="half", low=8.9, pockets="plain", button=HORN, hood="down", drawn=("waist",)),
    german=dict(_smock, hem=6.0, ease=dict(chest=2.8, waist=2.6, hip=2.4), arm=(2.9, 2.6, 1.4), collar="closed", zip="full", pockets="zips", shoulder=True, sleeves="buttoned"),
    raider=dict(_smock, hem=4.75, ease=dict(chest=3.8, waist=3.4, hip=4.0), straight=.9, flare=0, arm=(3.4, 3.1, 1.9), collar="closed", buttons=7, pockets="chestzips", sleeves="buttoned", crotch=5.35),
    # hooded coats and pullovers for snow and wind
    parka=dict(_smock, hem=5.3, ease=dict(chest=4.6, waist=3.6, hip=4.4), flare=4, arm=(4.0, 3.6, 2.4), collar="part", close=9.95, zip="full", buttons=5, pockets="lowflaps", hood="down", ruff="wool #a58f6a", drawn=("waist",)),
    overwhite=dict(_smock, hem=5.2, ease=dict(chest=5.0, waist=3.4, hip=4.8), flare=4, arm=(4.4, 4.0, 2.6), collar="part", close=9.9, zip="half", low=8.8, pockets="slashes", hood="down", ruff="wool #cfc6b2", drawn=("waist",), button=HORN),
    anorak=dict(_smock, hem=6.0, ease=dict(chest=3.6, waist=3.2, hip=3.4), arm=(3.4, 3.1, 1.8), collar="part", close=9.8, pockets="pouch", hood="down", laced=True),
    maskhalat=dict(_smock, hem=5.7, ease=dict(chest=5.4, waist=5.0, hip=5.2), flare=5, arm=(5.0, 4.8, 2.4), full=(1.16, 1.24, 1.14), collar="part", close=9.9, pockets="none", hood="up", laced=True, drawn=(), seamed=True),
    # knitwear and undershirts, pulled over the head
    jersey=dict(hem=7.05, ease=dict(chest=1.5, waist=1.5, hip=1.2), straight=.6, arm=(1.9, 1.7, .9), full=(1.07, 1.12, 1.04), slack=(1.04, 1.07), sleeves="knit", collar="crew", knit=("cuff", "hem"), rib=1.0, fabric="wool", buttons=None, crumple=.7, seamed=False),
    commando=dict(like="jersey", collar="draw", shoulder=True, elbows=True, rib=None, button=None), rollneck=dict(like="jersey", collar="roll"),
    tee=dict(hem=7.3, ease=dict(chest=1.0, waist=1.0, hip=.8), straight=.4, arm=(1.5, 1.6, 1.6), full=(1.05, 1.08, 1.03), slack=(1.03, 1.03), sleeves="short", collar="crew", buttons=None, crumple=.7, seamed=False, cinch=(8.0,)),
    telnyashka=dict(like="tee", sleeves="long", arm=(1.2, 1.1, .5), cuffs=False), singlet=dict(like="tee", sleeves="none", neck=(11.5, 2.5), collar="bound"),
    # leather
    a2=dict(hem=7.35, ease=dict(chest=2.6, waist=2.4, hip=1.6), straight=.7, arm=(2.6, 2.3, 1.2), full=(1.07, 1.12, 1.05), slack=(1.03, 1.07), fabric="leather", collar="closed", zip="full", buttons=None, sleeves="knit", knit=("cuff", "hem"), shoulder=True, pockets=[_P(10.4, 8.45, 15, 15, 6, pleat=False, studs=1)], button="brass", crumple=.6),
    irvin=dict(hem=7.0, ease=dict(chest=4.4, waist=3.6, hip=2.6), straight=.6, arm=(4.2, 3.6, 2.4), full=(1.06, 1.10, 1.04), slack=(1.03, 1.05), fabric="leather", collar="part", close=9.9, zip="full", buttons=None, sleeves="wide", fur="wool #c9ad7c", leafs=dict(fall=11, stand=4.5, puff=1.0, tip=.5), crumple=.5),
    leathercoat=dict(hem=4.6, ease=dict(chest=3.2, waist=2.2, hip=3.4), straight=.4, flare=7, arm=(2.9, 2.6, 2.0), full=(1.06, 1.09, 1.10), slack=(1.02, 1.04), fabric="leather", collar="open", close=9.5, buttons=5, sleeves="wide", pockets=[_P(12.0, 7.0, 17, 6, 6, pleat=False, studs=0, shape="square", point=0)], belt="waist", crumple=.5, leafs=dict(fall=8, stand=3.4)),
    # civil and guerrilla
    work=dict(hem=6.7, ease=dict(chest=2.2, waist=2.4, hip=2.4), straight=.8, arm=(2.3, 2.1, 1.6), full=(1.07, 1.10, 1.05), slack=(1.02, 1.05), pockets=[_P(9.0, 9.4, 12, 13, 0), _P(10.6, 7.6, 16, 17, 0)], sleeves="wide", buttons=4),
)


def spec(table, name, over=()):
    """a row of a table with what it inherits (like=) and what is changed; dicts are merged"""
    if name not in table:
        import difflib
        raise KeyError("no '%s'. Similar: %s. All: %s" % (name, ", ".join(difflib.get_close_matches(name, table, 4, .4)), ", ".join(table)))
    a = dict(table[name])
    if "like" in a:
        a = {**spec(table, a.pop("like")), **a}
    for k, v in dict(over).items():
        a[k] = {**a[k], **v} if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def jacket(o, mat=OLIVE, cut="jungle", **over):
    """shirts, blouses, jump smocks, parkas, jerseys, leather jackets: every cut of CUTS. Everything in BASE can be changed, all else goes to o.top (hem, ease, arm, flare, full, slack ...).
    collar: open (turned out down to height close, lapels), part (open to close, no lapels), closed, stand, none; pulled over the head: crew, roll, draw, bound. zip: full, half (down to low). laced: cord instead of buttons
    sleeves: long buttoned rolled short pushed wide knit none. pockets: a name of PLAN or a list of dicts for pocket() (zip=True: a slanting zip, one=True: only one). knit: ribbed bands at cuff, hem. rib: cm between the ribs of knitted cloth
    hood: down, up; ruff: fur on its edge; drawn: heights of drawstrings; tail: cm of the flap behind; under: material of a shirt seen in the open neck; shoulder: straps; elbows: patches; buttons: number, 0 hidden, None no strip"""
    s = {**BASE, **spec(CUTS, cut, over)}
    laced, crotch, cuffs = s.pop("laced", False), s.pop("crotch", None), s.pop("cuffs", True)
    b = {k: s.pop(k) for k in BASE}
    m = worn(mat, .5 if not b["rib"] else .25, None, b["rib"] or 0.0)
    col, sl, button, seed, label = b["collar"], b["sleeves"], b["button"], b["seed"], b["label"]
    if b["under"]:
        undershirt(o, b["under"])
    s = {**s, **{k: v for k, v in SLEEVES[sl].items() if k not in over}}
    zc = Z(b["close"])
    hem = Z(s["hem"])
    pull = col in ("crew", "roll", "draw", "bound")
    end = Z(b["low"] or 8.8) if b["zip"] == "half" or laced and b["zip"] is None else hem - .3
    tail = [(end, .05)] + ([(end - .06, -1.0)] if end > hem else [])
    if pull:
        s.setdefault("neck", (dict(crew=8.6, draw=9.0, roll=8.0).get(col, 9.0), 0))
    else:
        s["front"] = dict(open=[("neck", 4.2), (10.4, 3.3), (zc, .05)], part=[("neck", 2.9), (10.5, 2.0), (zc, .05)], none=[("neck", .05)]).get(col, [("neck", .25), (10.3, .05)]) + tail
        s.setdefault("neck", (dict(open=8.2, part=8.3, none=8.6).get(col, 8.0), 0))
    s.update({k: over[k] for k in ("front", "neck") if k in over})
    if b["belt"]:
        s["cinch"], s["ease"] = (Z(b["belt"]),), {**s["ease"], "waist": .9}
    c = simulated(o, "top", label, m, b["crumple"], seed, b["belt"] or (s["cinch"][0] if s.get("cinch") else None), b["sweat"], b["mud"], b["fade"], **s)
    z0 = zc if col in ("open", "part") else 10.45
    if not pull:
        if b["buttons"] is not None and end < hem:
            placket(o, c, z0 - .02, hem + .06, buttons=b["buttons"], button=button)
        if b["zip"] and b["buttons"] is None:
            zipper(o, c, o.front(c, np.zeros(40), np.linspace(z0, max(end, hem + .08) + .04, 40)), mat="steel" if b["zip"] == "half" else "brass", label=label + "_zip")
        if laced:
            lacing(o, c, z0 + .45, end + .10)
    if b["knit"]:
        km = "wool %s wear=.3 dirt=.3" % (hexof(mat) if " #" in mat else "#4c4a34")
        for at in b["knit"]:
            knitted(o, c, at, 6.5 if at == "hem" else 6.0, km)
    if col == "open":
        lapels(o, c, 10.45, zc, (.3, 3.4))
        k_ = dict(stand=2.6, fall=6.6, tip=1.8, ahead=1.6)
    elif col == "part":
        k_ = dict(stand=2.8, fall=7.0, tip=1.6, ahead=1.0, front=.5)
    elif col == "closed":
        k_ = dict(stand=3.2, fall=6.2, tip=2.0, ahead=.6, front=.8)
    elif pull and col != "bound":
        k_ = dict(crew=dict(stand=1.2, fall=1.5, puff=.1, roll=.22), roll=dict(stand=5.5, fall=5.0, puff=.4, roll=.45), draw=dict(stand=1.6, fall=1.8, puff=.35, roll=.35, soft=.5))[col]
        k_.update(tip=0, ahead=0, rows=(), mat=worn(mat, .2, None, .75) if b["rib"] else None)
    else:
        k_ = None
        if col == "stand":
            o.collar(c, 3.6, mat=m)
        elif col in ("none", "bound"):
            seam(o, c, neckline(c)[0], 1.6, up=.08, rows=(.3,))
    if b["hood"] == "down":
        hood(o, c, edge=b["ruff"], seed=seed, **b["hoods"])
    elif b["hood"] == "up":
        hood_up(o, c, edge=b["ruff"], seed=seed, **b["hoods"])
    elif k_ is not None:
        p = leaf(o, c, **{**k_, **b["leafs"]})
        if b["fur"]:
            n = p.normals()
            o.layer(fur(p, 1.9, .42, b["fur"], only=np.minimum.reduceat((p.v[p.lv] - 0)[:, 2], p.fs[:-1]) > 0, seed=seed), label + "_fur", None, False, grow=False)
    if b["fur"] and sl != "none":
        for e in ("cuff", "hem"):
            for P, N, closed in c.edges(e, n=.12):
                furline(o, P, N, 3.0, 1.6, b["fur"], label + "_fur", closed, seed)
    for q in (PLAN[b["pockets"]] if isinstance(b["pockets"], str) else b["pockets"]):
        q = dict(q)
        for s_ in ((1,) if q.pop("one", False) else (1, -1)):
            if q.get("zip"):
                at = where(o, c, q["y"] * s_, q["z"], turn=q.get("turn", 60) - 90)
                zipper(o, c, at(np.zeros(16), np.linspace(q["w"] / 2, -q["w"] / 2, 16)), mat="steel #8a8a84 rough=.35", label=label + "_zip")
            else:
                pocket(o, c, **{**dict(side=s_, button=button), **b["flapped"], **q, "y": q["y"] * s_})
    if sl == "rolled":
        rolled(o, c, seed=seed)
    elif sl in ("long", "buttoned") and not pull and cuffs:
        shirtcuffs(o, c, button=button)
    if b["shoulder"]:
        straps(o, c, button=button)
    if b["elbows"] and s.get("sleeve") and s["sleeve"] > .8:
        for s_ in (1, -1):
            at = where(o, c, on="arm", t=.47, a=165, side=s_)
            sewn(o, c, at(np.linspace(-6, 6, 11)[None], np.linspace(-9, 9, 13)[:, None]), m, .05, .06, rows=(.35,), shift=(.5, .3), label=label + "_trim")
    if b["seamed"]:
        seams(o, c)
    for z in b["drawn"]:
        cinched(o, c, z)
    if crotch:                                                  # legs of a long jump smock: the middle is sewn together between the thighs
        for back in (False, True):
            seam(o, c, o.front(c, np.zeros(14), np.linspace(crotch, hem + .05, 14), back), 2.4, up=.25)
    if b["tail"]:
        o.hang(180, hem + .10, b["tail"], 13, m, 1, .35, grow=.8, label=label + "_tail", seed=seed, thick=.3)
    return c


smock = parka = jersey = jacket


def lacing(o, c, z0, z1, n=5, mat="cotton #8d8668"):
    """a cord laced through eyelets over the slit of a pullover smock"""
    z = np.linspace(z0, z1, n)
    for s in (1, -1):
        P, N = c.at(o.front(c, np.full(n, s * 1.5 * CM), z), .12 * CM + c.thick)
        for q, m in zip(P, N):
            o.layer(o.weights(ring_(.55, .16, "steel").scale(CM).aim(q, q + m), at=np.repeat(q[None], 1, 0).repeat(ring_(.55, .16, "steel").v.shape[0], 0), smooth=0), c.label + "_lace", None, False, grow=False)
    x = np.tile([1.5, -1.5], n)[:n] * CM
    for k in (1, -1):
        P, _ = c.at(o.front(c, k * x, z), .35 * CM + c.thick)
        g = tube(path(P, n * 5), .2 * CM, 6, mat)
        o.layer(o.weights(g, smooth=1), c.label + "_lace", None, False, grow=False)
    tie(o, P[0], 9, .6, mat=mat)


def ring_(r, d, mat):
    """a small eyelet lying in the plane x = 0"""
    a = np.linspace(0, 2 * np.pi, 13)
    return tube(np.stack([0 * a, np.cos(a) * r, np.sin(a) * r], 1), d, 6, mat)


def undershirt(o, mat="cotton #d9d6cc", z=(8.0, 10.98), label="undershirt"):
    """what one sees of a shirt or jersey in an open collar (close to the skin, no simulation)"""
    return o.tight(label, worn(mat, .3) if "^" not in mat else mat, "trunk", z=z, thick=.25, lift=.12, cover=True)


OVERALLS = dict(
    tank=dict(legs=dict(cut="fatigue", ends="straight", length=.965), top=dict(collar="closed", pockets="two", buttons=6)),
    flight=dict(legs=dict(cut="slim", ends="bloused"), top=dict(collar="closed", pockets="flight", zip="full", buttons=None, sleeves="buttoned"), thighs="zip", shins=True),
    klmk=dict(legs=dict(cut="jungle", ends="bloused"), top=dict(collar="part", close=9.8, pockets="none", buttons=6, ease=dict(chest=4.0, waist=1.0, hip=.6), arm=(4, 3.6, 1.6)), thighs="flap"),
    mono=dict(legs=dict(cut="wide", ends="straight", length=.955), top=dict(collar="open", close=9.9, pockets="two", buttons=6)),
    mechanic=dict(legs=dict(cut="fatigue", ends="rolled"), top=dict(collar="open", close=9.7, pockets="open", buttons=5, sleeves="rolled")),
    jump=dict(legs=dict(cut="jungle", ends="bloused", cargo="slant"), top=dict(collar="closed", pockets="tap", buttons=5, button=STUD)),
)


def overall(o, mat=OLIVE, cut="tank", belt=4.0, legs={}, top={}, label="overall", **both):
    """one-piece suits: tank flight klmk mono mechanic jump. legs, top: changes for trousers() and jacket(); belt: cm of the cloth belt over the seam in the waist (0: only the seam); all else goes to both (sweat, mud, seed ...)"""
    s = spec(OVERALLS, cut)
    m = worn(mat)
    t = trousers(o, mat, **{**dict(hip=True, slash=True, waist=8.12, label=label), **s["legs"], **both, **legs})
    c = jacket(o, mat, "tucked", **{**dict(hem=7.93, pins=("neck", "cuff", "hem"), ease=dict(chest=2.4, waist=.9, hip=.8), cinch=(), full=(1.12, 1.18, 1.05), slack=(1.05, 1.1), label=label, shape=tuck_in), **s["top"], **both, **top})
    if s["top"].get("zip") == "full":
        zipper(o, t, o.front(t, np.zeros(16), np.linspace(7.85, 6.5, 16)), pull=False, label=label + "_zip")
    else:
        placket(o, t, 6.55, 7.85, buttons=3)
    for s_ in (1, -1):
        if s.get("thighs") == "zip":
            at = where(o, t, on="leg", t=.30, a=22, side=s_, turn=-12)
            zipper(o, t, at(np.linspace(-8, 8, 16), np.zeros(16)), mat="steel #8a8a84 rough=.35", label=label + "_zip")
            sewn(o, t, at(np.linspace(-9, 9, 11)[None], np.linspace(-20, 1.5, 14)[:, None]), m, .05, .03, rows=(.3,), label=label + "_trim")
        elif s.get("thighs") == "flap":
            pocket(o, t, on="leg", side=s_, t=.32, a=70, w=17, h=18, flap=6, pleat=False)
        if s.get("shins"):
            at = where(o, t, on="leg", t=.66, a=20, side=s_)
            zipper(o, t, at(np.zeros(14), np.linspace(7, -7, 14)), mat="steel #8a8a84 rough=.35", label=label + "_zip")
    if belt:
        o.belt("waist", belt, m, label=label + "_belt", thick=.3, lift=.10)
    return t, c


# ---------------------------------------------------------------- patterns and knitted cloth
SAME = dict(tiger="tigerstripe", windproof="denison", duck="duck_hunter", kamysh="klmk", darah="darah_mengalir", katanga="lizard_katanga", leaf="leafcamo", snow_blots="snowcamo", turkish="leaf_turkish", iranian="leaf_iranian", afghan="leaf_afghan", indian="india_para", us="erdl")


def camo(name="lizard", colors=None, wear=.3, dirt=.3, fade=.1, **kw):
    """camouflage cloth from textile.py by name (textile.names()); a colour or a finished material text stays what it is"""
    if " " in name or name[0] == "#":
        return name if " " in name else "cotton %s wear=%.2g dirt=%.2g" % (name, wear, dirt)
    from . import textile
    return textile.cloth(SAME.get(name, name), colors, wear=wear, dirt=dirt, fade=fade, **kw)


def knitted(o, c, at="cuff", height=6.0, mat=None, tight=.45, rib=.7, label=None):
    """knitted band on the sleeve ends (cuff), round the hips (hem) or the neck (neck) of c"""
    m = worn(mat or "wool #4d4f38 wear=.3 dirt=.3", .15, None, rib)
    a = np.linspace(-180, 180, 48, endpoint=False)
    f = c.part.at["base"]
    if at == "cuff":
        end = np.percentile(o.limb_place(f[o.b.arm(f) > .5])[0], 99) - .008
        for s in (1, -1):
            P0, _ = c.at(o.on_arm(c, np.full(48, end), a, s), 0)
            C0, Q = P0.mean(0), [P0]
            for x in np.linspace(.10, 1, 8):
                t = min(end + x * height / 61.7, 1.02)
                r = np.interp(t, *o.b_arm) if hasattr(o, "b_arm") else np.interp(t, *o.arm_r)
                A, B, C = o.arm_axis()
                l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
                k = B + (C - B) / l2 * (t * (l1 + l2) - l1)
                d = (C - B) / l2
                u = unit(np.cross(d, (1.0, 0, 0)))
                u = u * (-1 if u[1] < 0 else 1)
                g = np.cross(u, d)
                g = g * (-1 if g[0] < 0 else 1)
                e = g[None] * np.cos(np.radians(a))[:, None] + u[None] * np.sin(np.radians(a))[:, None]
                q = (k + e * (r + (tight + .35 * np.sin(np.pi * x)) * CM)) * (1, s, 1)
                Q.append(P0 * max(1 - x * 3.2, 0) + q * min(x * 3.2, 1))
            V = np.stack(Q + [Q[-1] * .9 + Q[-1].mean(0) * .1])
            g = grid(V, wrap=True, mat=m)
            ce = np.repeat(V.mean(1), 48, 0)
            g = g if (g.normals() * (g.v - ce)).sum() > 0 else g.flip()
            g.uv = np.stack([np.tile(np.arange(48) / 48 * 21 * CM, len(V)), np.repeat(np.linspace(0, height * CM, len(V)), 48)], 1)[g.lv]
            q = o.weights(g, smooth=2)
            o.layer(q, label or c.label + "_knit", None, False, grow=False)
        return
    z0 = f[:, 2].min() + .02 if at == "hem" else None
    if at == "hem":
        n = 96
        a = np.linspace(-180, 180, n, endpoint=False)
        P0, _ = c.at(around(o, c, a, np.full(n, z0 + .03)), 0)
        Q = [P0]
        for x in np.linspace(.12, 1, 7):
            z = z0 - x * height * CM
            P, N = o.spot(a, np.full(n, z))
            q = P + unit(N * (1, 1, 0)) * (tight + .25 + .5 * np.sin(np.pi * x)) * CM
            q[:, 2] = z
            Q.append(P0 * (1, 1, 0) * max(1 - x * 2.4, 0) + q * (1, 1, 0) * min(x * 2.4, 1) + np.array([0, 0, z]))
        V = np.stack(Q + [Q[-1] * (.96, .96, 1) + Q[-1].mean(0) * (.04, .04, 0)])
        g = grid(V, wrap=True, mat=m)
        ce = np.repeat(V.mean(1), n, 0)
        g = g if (g.normals() * (g.v - ce)).sum() > 0 else g.flip()
        g.uv = np.stack([np.tile(np.arange(n) / n * 92 * CM, len(V)), np.repeat(np.linspace(0, height * CM, len(V)), n)], 1)[g.lv]
        o.layer(o.weights(g, smooth=3), label or c.label + "_knit", None, False, grow=True)
    else:
        leaf(o, c, stand=height * .5, fall=height * .5, tip=0, ahead=0, mat=m, puff=.2, front=1.0, rows=(), label=label or c.label + "_knit")


def fur(part, length=2.0, every=.55, mat="wool #cfc3a6", lie=(0, 0, -.6), wild=.55, seed=0, only=None):
    """tufts of fur on the faces of a finished part (with weights); only: mask of its faces. Returns a Part"""
    t, own = part.tris()
    tri = part.lv[t]
    if only is not None:
        tri = tri[only[own]]
    A, B, C = (part.v[tri[:, i]] for i in range(3))
    ar = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
    n = int(ar.sum() / (every * CM) ** 2)
    q = np.random.default_rng(seed)
    i = q.choice(len(tri), n, p=ar / ar.sum())
    u = np.sort(q.random((n, 2)), 1)
    w = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], 1)
    P = A[i] * w[:, :1] + B[i] * w[:, 1:2] + C[i] * w[:, 2:]
    N = part.normals()
    N = unit(sum(N[tri[i, k]] * w[:, k:k + 1] for k in range(3)))
    L = length * CM * q.uniform(.6, 1.15, n)[:, None]
    D = unit(N * .8 + np.array(lie, float) * .8 + q.normal(0, wild, (n, 3)) * .6)
    S = unit(np.cross(D, q.normal(0, 1, (n, 3)))) * .16 * CM * (1 + length * .12)
    M = P + D * L * .5 + N * L * .08
    T = P + D * L + np.array(lie, float) * L * .35
    V = np.stack([P - S, P + S, M + S * .8, M - S * .8, T], 1).reshape(-1, 3)
    k = np.arange(n)[:, None] * 5
    lv = np.concatenate([k + [0, 1, 2, 3], k + [3, 2, 4]], 1).ravel()
    fs = np.concatenate([[0], np.cumsum(np.tile([4, 3], n))])
    g = Part(V, lv=lv, fs=fs, mat=mat)
    v0 = np.repeat(tri[i, 0], 5)
    g.w = {b: x[v0] for b, x in part.w.items()}
    g.at["tint"] = np.repeat(q.normal(-.02, .16, n), 5)[:, None] * np.ones(3) - np.tile([.45, .45, .1, .1, -.12], n)[:, None]
    return g


def furline(o, P, N, width=3.5, length=2.2, mat="wool #cfc3a6", label="fur", closed=False, seed=0, every=.5):
    """a strip of fur along points P with normals N (edges of sheepskin coats, rims of hoods)"""
    P = np.asarray(P, float)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
    S = unit(np.cross(N, T))
    w = width * CM / 2
    a = np.linspace(-90, 90, 6)
    V = np.stack([P + S * np.sin(np.radians(x)) * w + N * np.cos(np.radians(x)) * w * .55 for x in a], 1)
    g = grid(V, mat=mat, wrap_rows=closed)
    g = g if (g.normals() * np.repeat(N, 6, 0)).sum() > 0 else g.flip()
    g = o.weights(g, smooth=2)
    o.layer(g + fur(g, length, every, mat, (0, 0, -.45), .7, seed), label, None, False, grow=False)
    return g


def hood(o, c, depth=19.0, stand=4.5, puff=2.6, mat=None, edge=None, cord=True, seed=0, folds=1.3):
    """a hood lying on the back, sewn to the neck edge of c. edge: material of a fur rim"""
    p = leaf(o, c, stand=stand, fall=4.5, tip=.5, ahead=.4, mat=mat, puff=.7, front=.55, rows=(1.6,), thick=.26, soft=.35, back=(depth, puff, 1.5), roll=.5, folds=folds, seed=seed, label=c.label + "_hood")
    P, _ = neckline(c, .12)
    Q, _ = c.at(P, 0)
    out = unit(np.concatenate([Q[:, :2] - (.18, 0), np.zeros((len(Q), 1))], 1))
    s = np.linspace(0, 1, len(Q))
    e = np.clip(np.minimum(s, 1 - s) * 2, 0, 1)
    h = stand * (.55 + .45 * step(e, 0, .55))
    R = Q + out * ((.5 + 1.0 * step(e, .12, .95)) * CM)[:, None] + np.array([.10, 0, 1.0]) * ((h + .3) * CM)[:, None]
    if edge:
        furline(o, R, unit(out + (0, 0, .8)), 4.0, 3.0, edge, c.label + "_fur", seed=seed)
    if cord:
        for s_, i in ((1, 1), (-1, -2)):
            tie(o, Q[i] + out[i] * .10, length=11, sway=.5 * s_, mat="cotton #6b6748")
    return p


def hood_up(o, c, mat=None, size=1.0, edge=None, open_=58, brow=46, peak=.10, folds=1.0, seed=0, head=(.62, 0, 12.18), label=None):
    """a hood worn over head, cap or helmet (size 1.0 over a cap, 1.12 over a helmet). open_: degrees from the middle to its edge at the cheeks, brow: elevation of the edge over the forehead"""
    P, closed = neckline(c)
    Q, _ = c.at(P, c.thick)
    H = np.array(head, float)
    n = 61
    E = np.concatenate([np.linspace(-52, 60, 20), np.linspace(66, 90, 5)])
    u = np.linspace(-1, 1, n)
    V = []
    for el in E:
        x = np.clip((el + 30) / (brow + 30), 0, 1)
        a0 = open_ * np.sqrt(max(1 - x ** 2.2, 0)) * (1 - .25 * step(-el, 15, 45))
        a = np.radians(180 - u * (180 - a0))
        ce, se = np.cos(np.radians(el)), np.sin(np.radians(el))
        d = np.stack([np.cos(a) * ce, np.sin(a) * ce, np.full(n, se)], 1)
        ax = np.where(d[:, 0] > 0, .98, 1.02)
        r = 1 / np.sqrt((d[:, 0] / ax) ** 2 + (d[:, 1] / .80) ** 2 + (d[:, 2] / (1.06 if se > 0 else .95)) ** 2)
        r = r * size * (1 + peak * np.exp(-((np.abs(np.degrees(a)) - 180) / 55) ** 2 - ((el - 48) / 26) ** 2))
        V.append(H + d * r[:, None])
    V = np.array(V)
    k = np.linspace(0, len(Q) - 1, n)                           # its lower edge is sewn to the neck edge
    N0 = np.stack([np.interp(k, np.arange(len(Q)), Q[:, i]) for i in range(3)], 1)
    N0 = N0 if N0[0, 1] * V[0, 0, 1] > 0 else N0[::-1]
    low = [N0 * (1 - x) + V[0] * x for x in (0, .3, .65)]
    V = np.concatenate([np.array(low), V])
    for _ in range(3):
        V[1:8] = V[1:8] * .5 + (V[:7] + V[2:9]) * .25
    m = V.shape[0]
    B = V.reshape(-1, 3)
    ang = np.degrees(np.arctan2(B[:, 1], B[:, 0] - H[0]))
    row = np.repeat(np.arange(m), n)
    d = unit(B - H)
    cr = np.clip(1 - np.abs(noise(np.stack([B[:, 0] * 1.0, B[:, 1] * 1.0, B[:, 2] * 1.7], 1), seed + 1)) / .3, 0, 1) * .8 + np.clip(1 - np.abs(noise(np.stack([ang / 26, B[:, 2] * .5, 0 * ang], 1), seed + 2)) / .3, 0, 1) * step(12.4 - B[:, 2], 0, .9)
    B = B + d * (cr * folds * CM * (row > 0) * step(90 - np.abs(np.interp(row, np.arange(m), np.concatenate([[-60] * 3, E]))), 0, 20))[:, None]
    g = grid(B.reshape(m, n, 3), mat=mat or c.part.mats[0])
    if (g.normals() * d).sum() < 0:
        g = g.flip()
    x = step(B[:, 2], 11.0, 12.0)
    w0 = o._from(c, np.repeat(N0[None], m, 0).reshape(-1, 3))
    g.w = {b: y * (1 - x) for b, y in w0.items()}
    g.w["Head"] = g.w.get("Head", 0) + x * .85
    g.w["Neck"] = g.w.get("Neck", 0) + x * .15
    g.at["sd"], g.at["sa"] = np.stack([np.minimum(np.tile(np.arange(n), m), n - 1 - np.tile(np.arange(n), m)) * 1.6 - 1.6, np.full(m * n, 99.0), row * 1.5], 1), np.ones(m * n)
    p = thicken(g, .26 * CM, 0)
    o.layer(p, label or c.label + "_hood", None, False, grow=False)
    G = g.v.reshape(m, n, 3)
    top = 3 + int(np.searchsorted(E, brow))
    rim = np.concatenate([G[2:top, 0], G[2:top, -1][::-1]])
    nn = unit(rim - H + np.array([.55, 0, 0]))
    if edge:
        R = path(rim, 60)
        furline(o, R, unit(R - H + np.array([.6, 0, 0])), 4.2, 3.4, edge, c.label + "_fur", seed=seed)
        o.layers[-1]["part"].w = dict(Head=np.full(len(o.layers[-1]["part"].v), .9), Neck=np.full(len(o.layers[-1]["part"].v), .1))
    return p


def tie(o, P, length=10.0, sway=0.0, r=.22, mat="cotton #6b6748", knot=True, label="cords", bone=None):
    """the hanging end of a drawstring from the point P: falls along the clothes, knot at the end"""
    P = np.asarray(P, float)
    t = np.linspace(0, 1, 7)
    Q = P + np.stack([.02 + 0 * t, sway * CM * t * 2, -length * CM * t], 1)
    Q = o.env.out(Q, (r + .1) * CM)
    Q[0] = P
    g = tube(path(Q, max(8, int(length / .8))), r * CM, 7, mat)
    if knot:
        g = g + ball(r * 2.1 * CM, mat, 10).scale((1, 1, 1.35)).move(*Q[-1])
    o.layer(o.weights(g, at=np.repeat(P[None], len(g.v), 0), smooth=0), label, None, False, grow=False)


def cinched(o, c, z="waist", ends=True, mat=None, width=2.4, length=12):
    """a casing with drawstring round the trunk"""
    a = np.linspace(-180, 180, 90)
    seam(o, c, around(o, c, a, np.full(90, Z(z))), width, up=.18, rows=(.25,))
    if ends:
        for s in (1, -1):
            P, _ = c.at(o.front(c, [s * 1.2 * CM], [Z(z)]), .3 * CM)
            tie(o, P[0], length, sway=.8 * s, mat=mat or "cotton #6b6748")


def badge(o, c, w=5.0, h=6.0, colors=("#7a1f22",), shape="square", on="arm", t=.14, a=90, y=9.0, z=9.9, side=1, picture=None, border=None, turn=0.0, raised=.12, label=None):
    """cloth badge, flag, name tape or shoulder title. colors: bands from top to bottom (or left to right with shape 'vertical'); shape: square, shield, round, tab (curved title), vertical;
    picture: a file in art/ or a whole material text; border: colour of the rim"""
    at = where(o, c, y=y, z=z, on=on, t=t, a=a, side=side, turn=turn)
    r, k = 13, 13
    v, u = np.linspace(1, -1, r), np.linspace(-1, 1, k)
    U, V = np.meshgrid(u, v)
    if shape == "round":
        U = U * np.sqrt(np.clip(1 - (V * .985) ** 2, 0, 1))
    elif shape == "shield":
        U = U * np.where(V > -.1, 1, np.sqrt(np.clip(1 - ((-.1 - V) / .93) ** 2, 0, 1)))
    dz = -(U ** 2) * w * .16 if shape == "tab" else 0
    B = at(U * w / 2, V * h / 2 + dz)
    m = [("wool %s wear=.15 dirt=.2" % x if x[0] == "#" else x) for x in colors]
    if picture:
        m = [picture if " " in picture else "picture file=" + picture]
    s = sewn(o, c, B, m[0], .02 + raised * np.clip(np.minimum(1 - np.abs(U), 1 - np.abs(V)) * 6, 0, 1), .06, .12, rows=(.18,), uv="own", label=label or "badges", wear=False)
    if len(m) > 1:
        x = s.uv[s.fs[:-1]] if False else np.add.reduceat(s.uv[s.lv * 0 + np.arange(len(s.lv))], s.fs[:-1]) / np.diff(s.fs)[:, None]
        q = np.clip(x[:, 0 if shape == "vertical" else 1], 0, .999)
        i = (q * len(m)).astype(int)
        for j in range(1, len(m)):
            s = s.mat(m[j], i == j)
    o.layer(s, label or "badges", None, False, grow=False)
    return s


def brassard(o, t=.24, width=9, colors=("#d9d6cc",), side=1, label="armband"):
    """an armband, in bands of colour one above the other"""
    bone = "LArm" if side > 0 else "RArm"
    w = width / len(colors)
    for i, x in enumerate(colors):
        o.band(bone, t + (i - (len(colors) - 1) / 2) * w / 61.7, w * 1.02, "cotton %s wear=.2 dirt=.25" % x if x[0] == "#" else x, label=label, thick=.18)


def patches(o, c, n=5, mats=("cotton #6e6a55 wear=.5 dirt=.5", "cotton #4c4a44 wear=.5 dirt=.5"), size=(6, 10), seed=0):
    """mended places: small pieces of other cloth sewn on by hand at random"""
    q = np.random.default_rng(seed + 11)
    for i in range(n):
        w, h = q.uniform(*size, 2)
        u, v = np.meshgrid(np.linspace(-w / 2, w / 2, 8), np.linspace(h / 2, -h / 2, 8))
        sk = q.uniform(-.12, .12, 2)
        s = 1 if q.random() < .5 else -1
        if c.axes.get("leg") is not None:
            at = where(o, c, on="leg", t=q.uniform(.2, .75), a=q.uniform(-20, 170), side=s, turn=q.uniform(-20, 20))
        elif q.random() < .4 and c.axes.get("arm") is not None:
            at = where(o, c, on="arm", t=q.uniform(.15, .8), a=q.uniform(0, 180), side=s, turn=q.uniform(-20, 20))
        else:
            at = where(o, c, y=s * q.uniform(4, 13), z=q.uniform(7.2, 9.8), on="front" if q.random() < .5 else "back", turn=q.uniform(-20, 20))
        sewn(o, c, at(u + v * sk[0], v + u * sk[1]), worn(mats[i % len(mats)]), .04, .05, .12, rows=(.4,), label=c.label + "_patches")


def ragged(o, c, depth=4.0, edges=("ends", "hem", "cuff"), seed=0, threads=True):
    """tears the lower edges of a draped garment: notches up to depth cm and loose threads. jacket(torn=5), trousers(torn=6) call it"""
    p = c.part
    B = p.at["base"]
    gone = np.zeros(len(B), bool)
    for e in edges:
        if e in c.cuts:
            d = -c.cuts[e](B) / CM
            near = d < depth * 1.3
            n1 = .5 + .62 * noise(B * (3.1, 3.1, .5), seed + 51) + .45 * noise(B * (7.3, 7.3, .9), seed + 52)
            gone |= near & (d < depth * n1)
    m = np.minimum.reduceat(~gone[p.lv], p.fs[:-1])
    from .garment import big_piece
    c.part = big_piece(p.keep(m), .02)
    c._t = c._rims = c.kd = None
    if threads:
        q = np.random.default_rng(seed)
        out = []
        N = c.part.normals()
        for r in rims(c.part):
            r = r[c.part.at["base"][r][:, 2] < (9 if "neck" in c.cuts else 6)]
            for v in r[q.random(len(r)) < .35]:
                P = c.part.v[v]
                k = P + np.cumsum(np.concatenate([[[0, 0, 0]], q.normal(0, .035, (3, 3)) + (0, 0, -.07)]), 0) + N[v] * .02
                g = tube(k, .045 * CM, 4, p.mats[0])
                out.append(g.skin({b: 1.0 for b in ["Pelvis"]}) if not c.part.w else g.skin({b: float(x[v]) for b, x in c.part.w.items() if x[v] > .05}))
        c.threads = join(out) if out else None


# ---------------------------------------------------------------- scarves, snow capes
def shemagh(o, mat=None, front=21, back=8, turn=0, end=24, roll=2.3, folds=1.0, seed=0, fringe=1.6, label="scarf"):
    """a square head cloth (shemagh, keffiyeh, camouflage veil, neckerchief) worn round the neck: loose folds, the point on the chest. front, back: cm it reaches down; turn: degrees the point is turned to his left;
    end: cm of the hanging end (0: none); roll: thickness of the wound part (0: a flat neckerchief)"""
    from . import textile
    m = mat or textile.cloth("shemagh_sand", wear=.35, dirt=.35)
    m = m if m[0] != "#" else "cotton %s wear=.3 dirt=.3" % m
    sh = o.env
    for l in o.layers:
        if l["label"].endswith(("_collar", "_hood")):
            sh = sh.plus(l["part"])
    n = 132
    a = np.linspace(-np.pi, np.pi, n, endpoint=False)
    ca = np.cos(a - np.radians(turn))
    out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    F = np.array([.16, 0, 11.10]) + out * [[.74, .80, 0]] - np.stack([0 * a, 0 * a, .20 * np.cos(a)], 1)
    f = (back + (front - back) * np.clip(ca, 0, 1) ** 1.5) * (1 + .06 * noise(np.stack([a * 1.5, 0 * a, 0 * a], 1), seed + 3))
    nq = 16
    tq = np.linspace(1 / nq, 1, nq)
    V = fallen(sh.near, F, out, f * CM, tq, lambda x: (.45 + .5 * np.sin(np.pi * x) ** .7) * CM, True, calmer=.15)
    V = np.concatenate([F[None] - out[None] * .06 - [[[0, 0, .10]]], F[None], V])
    q = np.concatenate([[0, 0], tq])
    A, X = np.meshgrid(a, q)
    cr = np.clip(1 - np.abs(noise(np.stack([np.cos(A) * 2.6, np.sin(A) * 2.6, X * 1.1 + A * .25], 2).reshape(-1, 3), seed + 5)) / .30, 0, 1)
    cr = cr + .5 * np.clip(1 - np.abs(noise(np.stack([np.cos(A) * 5.2, np.sin(A) * 5.2, X * 2.2], 2).reshape(-1, 3), seed + 6)) / .30, 0, 1)
    g = grid(V, wrap=True, mat=m)
    N = g.normals()
    if (N * np.tile(out + (0, 0, .6), (len(V), 1))).sum() < 0:
        g, N = g.flip(), -N
    g.v = g.v + N * (cr * folds * .85 * CM * np.repeat(np.clip(q * 4 + .25, 0, 1), n))[:, None]
    u = np.stack([np.repeat(np.linspace(0, 1, n + 1)[None, :-1], len(V), 0), np.repeat(q[:, None], n, 1)], 2).reshape(-1, 2)
    g.uv = np.stack([u[:, 0][g.lv] * 5.2, (u[:, 1] * front * CM)[g.lv]], 1)
    lo = g.uv[:, 0].reshape(-1, 4) if len(g.lv) == 4 * (len(g.fs) - 1) else None
    if lo is not None:                                          # the last column closes the ring
        w = lo.max(1) - lo.min(1) > 2.6
        lo[w] = np.where(lo[w] < 1, lo[w] + 5.2, lo[w])
        g.uv[:, 0] = lo.ravel()
    e = g.v.reshape(len(V), n, 3)[-1]
    g = o.weights(thicken(g, .22 * CM, 0), smooth=3)
    o.layer(g, label, None, False, grow=False)
    if fringe:
        o.layer(o.weights(o.fringe(np.concatenate([e, e[:1]]), fringe, m, (.6, 0, 0), .5, .10, seed), smooth=0), label, None, False, grow=False)
    if roll:
        for i in range(2):
            b = a * 1.0
            P = np.array([.15, 0, 11.10 + .13 * i]) + out * [[.80 - .05 * i, .86 - .06 * i, 0]] - np.stack([0 * b, 0 * b, (.24 - .30 * i) * np.cos(b + i * 1.2 + seed)], 1)
            o.bundle(P[::3], m, roll * (1 - .18 * i), 5, .5, label, True, seed + i)
    if end:
        o.hang(turn + 14, 10.55, end, 11, m, 3, .6, fringe=2.5 if fringe else 0, label=label, seed=seed, lift=.9)


def khan_ran(o, mat=None, ends=(34, 26), **kw):
    """the checked scarf of the Mekong delta round the neck (also kramas and gamchas); from wear_sea.py"""
    from . import textile, wear_sea
    return wear_sea.neck_scarf(o, mat or textile.cloth("khan_ran", wear=.3, dirt=.3), ends, **kw)


def snow_cape(o, mat=WHITE, hem=4.6, front=16, side=70, flare=14, hood_=True, cap=1.04, seed=0, label="cape", ties=True, **k):
    """a white cape with the hood pulled over cap or helmet (cap: its size), closed at the neck, open in front; for the shot a man throws it back: side = angle of its front edges"""
    c = o.cape(label, worn(mat), hem=hem, front=front, side=side, flare=flare, **k)
    if hood_:
        hood_up(o, c, size=cap, seed=seed)
    if ties:
        P, _ = neckline(c)
        for i, sg in ((2, 1), (-3, -1)):
            tie(o, c.at(P[i][None], .3 * CM)[0][0], 16, .4 * sg)
    return c


def wizar(o, mat=None, hem="calf", tucked=0, seed=0, label="wizar", **k):
    """the wrapped cloth of Oman, Yemen and the Swahili coast (lungi, futa): overlaps in front, held by a rolled edge. tucked: cm one side is pulled up into the waist"""
    from . import textile
    m = mat or textile.cloth("kikoi", wear=.35, dirt=.35)
    m = m if m[0] != "#" else "cotton %s wear=.35 dirt=.35" % m
    c = simulated(o, "skirt", label, worn(m), .5, seed, None, 0, 0, **{**dict(waist=8.05, hem=hem, ease=1.4, flare=5, full=(1.0, 1.16), vents=((24, "knee", 5),)), **k})
    a = np.linspace(-180, 180, 40, endpoint=False)
    P, N = o.spot(a, np.full(40, 8.0))
    o.bundle(P, m, 1.5, 4, .2, label, True, seed)
    seam(o, c, around(o, c, np.linspace(26, 22, 24), np.linspace(7.9, c.part.at["base"][:, 2].min() + .1, 24)), 1.6, up=.25)
    return c


# ---------------------------------------------------------------- on the bare skin
def _skins(f, parts):
    c = np.maximum(np.array(MT.rgb(hexof(f.P.skin if hasattr(f, "P") else f.parts["skin"].mats[0], "#b98463"))), .02)
    for k, p in f.parts.items():
        if k in parts:
            T = p.at.get("tint")
            yield k, p, (np.zeros((len(p.v), 3)) if T is None else np.asarray(T, float).reshape(len(p.v), -1) * np.ones(3)) + 1, c


def mud(f, amount=.7, color="#5a4733", parts=("skin", "hands", "feet", "face"), seed=0, clean=.12, low=0.0):
    """mud, dust or river clay on the bare skin of a finished man (call it after done()). clean: share of the skin that shows through; low 0..1: more towards the ground"""
    m = np.array(MT.rgb(color))
    for k, p, T, c in _skins(f, parts):
        q = p.v + (0, 0, 0)
        x = .5 + .42 * noise(q * .9, seed + 31) + .30 * noise(q * 2.3, seed + 32) + .20 * noise(q * 5.5, seed + 33)
        w = step(x, 1.02 - amount, 1.22 - amount * .8) * (1 - low * step(q[:, 2], 3, 9))
        w = np.clip(w, 0, 1 - clean) * (.8 if k == "face" else 1)
        d = 1 + .28 * noise(q * 3.7, seed + 34) + .16 * noise(q * 9, seed + 35)
        p.at["tint"] = T * (1 - w[:, None]) + np.minimum(m / c, 6) * (w * d)[:, None] - 1
    return f


def cream(f, colors=("#3a4a2c", "#262320"), amount=.6, parts=("face", "hands"), seed=0, slant=.6):
    """camouflage paint on face and hands of a finished man (after done()): slanting smears of these colours"""
    for k, p, T, c in _skins(f, parts):
        q = np.stack([p.v[:, 0] * .8, p.v[:, 1] * 1.1 + slant * p.v[:, 2], p.v[:, 2] * 2.1 - slant * p.v[:, 1]], 1)
        for i, x in enumerate(colors):
            v = noise(q * 1.05, seed + 41 + 7 * i) + .35 * noise(q * 3.1, seed + 42 + 7 * i)
            w = step(v, .30 - .42 * amount, .46 - .42 * amount) * .86
            T = T * (1 - w[:, None]) + np.array(MT.rgb(x)) / c * (w * (1 + .2 * noise(q * 4, seed + 9)))[:, None]
        p.at["tint"] = T - 1
    return f


# ---------------------------------------------------------------- things of swimmers and sappers
def fin(l=56, w=21, mat="rubber #1b1d1e rough=.55 wear=.4", strap=True):
    """a rubber swim fin (cm), heel up, blade down, sole on the plane x = 0"""
    st = [(-3, 4.6, 7.2, 3.0), (-7, 5.0, 7.0, 2.4), (-14, 5.3, 6.0, 2.2), (-20, 5.6, 4.2, 2.6), (-24, 6.3, 2.0, 3.2), (-30, 7.4, 1.5, 4), (-40, 8.8, 1.2, 5), (-l + 3, w * .5, .8, 6), (-l, w * .47, .5, 6)]
    r = ring(28, 1.0)
    S = []
    for z, hw, d, k in st:
        x, y = np.sign(r[:, 0]) * np.abs(r[:, 0]) ** (2 / k), np.sign(r[:, 1]) * np.abs(r[:, 1]) ** (2 / k)
        S.append(np.stack([d / 2 + x * d / 2, y * hw, np.full(28, z) - .10 * (y * hw) ** 2 * (z < -l + 4) * .2], 1))
    g = [loft(np.array(S)[::-1], mat)]
    for y in (-.94, -.33, .33, .94):
        zz = np.linspace(-18 if abs(y) > .5 else -25, -l + 2, 14)
        hw = np.interp(-zz, [-q[0] for q in st], [q[1] for q in st])
        dd = np.interp(-zz, [-q[0] for q in st], [q[2] for q in st])
        g.append(tube(np.stack([dd * .85, y * hw, zz], 1), np.linspace(.75, .35, 14), 7, mat))
    if strap:
        a = np.linspace(-100, 100, 15)
        P = np.stack([3.4 - 2.2 * np.cos(np.radians(a)), 4.6 * np.sin(np.radians(a)) * 1.02, -5 + 8.5 * np.cos(np.radians(a)) ** 1.0], 1)
        g.append(sweep(P, [(-.9, -.18), (.9, -.18), (.9, .18), (-.9, .18)], mat, up=(1, 0, 0)))
    g.append(box(.3, 7.6, 8.5, "rubber #0d0e0f").move(7.0, 0, -9).rot("y", 0))
    return join(g)


def fins(o, angle=-104, z=7.85, l=56, w=21, label="fins", **k):
    """a pair of swim fins hanging from the belt, one over the other"""
    a = fin(l, w, **k)
    p = join([a.rot("x", 5), a.copy().rot("x", -7).move(3.4, 1.0, -1.5)]).scale(CM)
    return o.put(p, angle, z, lift=.4, upright=1, label=label)


def limpet(r=12, d=7.5, mat="paint #3d4234 wear=.5 dirt=.4"):
    """limpet mine (cm): shallow steel dish with six magnets round its rim and a time fuse; magnets on the plane x = 0"""
    g = [lathe([(0, 2.0), (r * .82, 2.0), (r * .98, 2.4), (r, 3.2), (r * .97, 4.2), (r * .80, d * .82), (r * .45, d * .97), (0, d)], 40, mat, axis="x"),
         lathe([(2.1, d - .4), (2.1, d + 1.3), (1.7, d + 1.7), (0, d + 1.8)], 20, "brass dirt=.5", axis="x"), box(.5, 1.0, 6.5, mat, .1).move(d + .3, 5.6, 0)]
    for a in np.arange(6) * 60 + 30:
        g.append((box(2.4, 5.4, 2.6, "iron rough=.5", .25).move(1.2, 0, r * .92) + box(1.0, 1.1, 1.2, "steel", .1).move(2.9, 0, r * .92)).rot("x", a))
    return join(g)


def mine_on(o, z=8.75, cloth=None, angle=0, seed=0, **k):
    """a limpet mine tied to the belly or chest with a gamcha (naval commandos of 1971)"""
    from . import textile
    p, m = o.put(limpet(**k).scale(CM), angle, z, lift=.2, upright=.6, label="mine", grow=True)
    m = cloth or textile.cloth("gamcha", wear=.3, dirt=.3)
    o.sash(z + .05, 9, m, 5, 1.0, seed=seed, label="gamcha")
    o.knot(angle + 58, z + .02, 4.6, m, label="gamcha")
    o.hang(angle + 58, z - .10, 24, 9, m, 3, .6, fringe=2, label="gamcha", seed=seed, lift=.6)
    return p


def mask(f, up=True, mat="rubber #1d2022 rough=.5"):
    """a diver's mask, pushed up on the forehead (up) or before the face; f: the Figure (call it after done())"""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    y, z = 7.9 * np.cos(a), 5.0 * np.sin(a) + 1.0 * np.exp(-(np.cos(a) / .30) ** 2) * (np.sin(a) < 0)
    S = np.array([np.stack([np.full(48, x) - q * (y / 8) ** 2, y * k, z * k], 1) for x, k, q in ((0, 1.02, 2.4), (.4, 1.06, 2.2), (2.2, .98, .8), (3.6, 1.0, 0), (4.6, 1.02, 0), (4.6, .93, 0), (3.4, .90, 0), (.5, .90, 1.8))])
    rim = grid(S, wrap=True, mat=mat)
    rim = rim if (rim.normals() * (rim.v - rim.v.mean(0)))[:96].sum() > 0 else rim.flip()
    band = grid(np.array([np.stack([np.full(48, x), y * k, z * k], 1) for x, k in ((3.5, 1.03), (3.6, 1.07), (4.5, 1.07), (4.65, 1.02))]), wrap=True, mat="alu rough=.35")
    band = band if (band.normals() * (band.v - band.v.mean(0))).sum() > 0 else band.flip()
    lens = grid(np.stack([np.stack([np.full(48, 4.25), y * k, z * k], 1) for k in (1e-3, .5, .92)]), wrap=True, mat="glass #9fb4b8")
    p = join([rim, band, lens]).scale(CM).rot("y", -30 if up else -4).move(*((1.36, 0, 12.70) if up else (1.30, 0, 12.32)))
    b = np.linspace(38, 322, 40)
    r = np.radians(b)
    P = np.stack([.55 + 1.02 * np.cos(r), .84 * np.sin(r), (12.62 if up else 12.30) + .10 * np.cos(r)], 1)
    s_ = sweep(P, np.array([(-1.1, -.15), (1.1, -.15), (1.1, .15), (-1.1, .15)]) * CM, mat, up=None)
    f.add(join([p, s_]), "mask", "Head")
    return f


def leaves(o, places=((40, 9.6), (-50, 9.4), (150, 9.7), (-150, 9.5), (90, 10.1), (-90, 10.1)), n=9, size=9, colors=("#46592a", "#5c6b32", "#6b6a38"), seed=0, label="leaves", at=None):
    """sprigs of leaves stuck into belts and straps, on shoulders and back. places: (angle, height); at: points instead"""
    q = np.random.default_rng(seed + 5)
    for i, a in enumerate(places if at is None else at):
        g = []
        for j in range(n):
            d = unit(np.array([q.uniform(.35, 1.0), q.normal(0, .7), q.normal(.55, .6)]))
            l, w = size * q.uniform(.6, 1.2), size * q.uniform(.16, .26)
            t, u = np.linspace(0, 1, 7), np.linspace(-1, 1, 3)
            tw, b = q.uniform(0, 3.1), q.uniform(.1, .5)
            sd = unit(np.cross(d, (np.cos(tw), np.sin(tw), .3)))
            nn = np.cross(sd, d)
            C = d * (size * .5 + l * t[:, None]) + (nn * (-b * l * t[:, None] ** 2) - np.array([0, 0, .25 * l]) * t[:, None] ** 2)
            W = w * np.sin(np.pi * np.clip(t * .93 + .05, 0, 1)) ** .8
            V = C[:, None] + sd * (W[:, None] * u[None])[..., None] + nn * (.18 * W[:, None] * np.abs(u)[None])[..., None]
            m = "leaf %s" % colors[q.integers(len(colors))]
            k = grid(V, mat=m)
            g += [k, tube(path([d * 0, d * size * .3, C[0]], 5), .14, 5, "oak")]
        p = join(g).scale(CM)
        o.put(p, *(a if at is None else (None, None)), **({} if at is None else dict(at=a)), lift=.1, upright=.7, label=label)


# ---------------------------------------------------------------- whole sets
_j = lambda mat, cut="jungle", **k: ("jacket", dict(mat=mat, cut=cut, **k))
_t = lambda mat, cut="fatigue", **k: ("trousers", dict(mat=mat, cut=cut, **k))
_s = lambda do, feet, hat=None, gear=None, **man: dict(do=do, feet=feet if isinstance(feet, tuple) else (feet, None, {}), hat=hat if isinstance(hat, tuple) or hat is None else (hat, {}), gear=gear if isinstance(gear, tuple) or gear is None else (gear, {}), man=man)
_leg = lambda kind, color: dict(legs=dict(kind=kind, color=color))
KD, OD, BROWN = "cotton #b39b69 wear=.45 dirt=.35", "cotton #5a5e3c wear=.4 dirt=.3", "cotton #7d6a47 wear=.45 dirt=.35"
SETS = {
    # Britain, the Commonwealth
    "sas desert": _s([_j(KD, "tucked", sleeves="rolled", close=9.5, sweat=.35, fade=.5, shoulder=True), _t(KD, "shorts", band=4), ("shemagh", {})], ("ammunition boot", None, _leg("anklets", "#a3946a")), "beret sas", ("british 1937", dict(pack=False, gas=False)), who="English", hair="tousled", beard="full", fights="rifle", weapon="thompson"),
    "sas windproof": _s([_t("denison", "jungle", cargo="square"), _j("denison", "windproof", under="wool #7a7350")], ("ammunition boot", None, _leg("anklets", "#6f7450")), "beret sas", ("british 1937", dict(pack=False, gas=False)), who="Scottish", beard="moustache", fights="sniper", weapon="sten"),
    "commando jersey": _s([_t("wool #6b6445 wear=.35", "fatigue", ends="tucked", boot=22, cargo=dict(t=.31, a=60)), _j("#6b6440", "commando")], ("ammunition boot", None, _leg("anklets", "#8c8160")), "cap comforter", ("british 1937", dict(pack=False, gas=False)), who="English", fights="sniper", weapon="thompson"),
    "denison para": _s([_t("wool #6b6445 wear=.35", "fatigue", ends="tucked", boot=22, cargo=dict(t=.31, a=60)), _j("denison", "denison", under="wool #7a7350")], ("ammunition boot", None, _leg("anklets", "#8c8160")), "beret para", ("british 1937", dict(pack=False, gas=False)), who="English", beard="moustache", fights="sniper", weapon="sten"),
    "nzsas": _s([_t(JUNGLE, "jungle", cargo="square"), _j(JUNGLE, "jungle", sleeves="rolled", close=9.55, sweat=.55)], "jungle boot", "jungle hat", ("british 1937", dict(color="green", pack=False, gas=False)), who="Maori", fights="sniper", weapon="l1a1"),
    "recce": _s([_j(BROWN, "tucked", sleeves="short", close=9.6, sweat=.35, fade=.4), _t(BROWN, "jungle", cargo="square", band=4)], ("canvas boot", "#6b5a3c", {}), ("bush hat", dict(color="#7d6a47")), ("type 56 rig", dict(color="khaki")), who="Zulu", beard="short", fights="sniper", weapon="fal"),
    "ghana un": _s([_j("#6f6d45", "tucked", sleeves="rolled", close=9.7, shoulder=True, sweat=.3), _t("#6f6d45", "fatigue", ends="tucked", boot=22, band=4), ("un_band", {})], ("ammunition boot", None, _leg("anklets", "#8c8160")), "beret un", ("british 1937", dict(pack=False, gas=False)), who="Akan", fights="sniper", weapon="l1a1"),
    "nigerian": _s([_t(OLIVE, "jungle", cargo="square"), _j(OLIVE, "jungle", close=9.75, shoulder=True, sweat=.3), ("un_band", {})], "black boot", "beret un", ("us 1956", {}), who="Hausa", beard="moustache", fights="sniper", weapon="fal"),
    "para commando": _s([_t("#6a6843", "fatigue", ends="tucked", boot=22), _j("india_para", "denison", under="#7a7350")], ("ammunition boot", None, _leg("anklets", "#6f7450")), "beret para", ("british 1937", dict(color="green", pack=False, gas=False)), who="North Indian", beard="moustache", fights="sniper", weapon="l1a1"),
    "para maratha": _s([_t("#6a6843", "fatigue", ends="tucked", boot=22), _j("india_para", "denison", sleeves="pushed", knit=(), collar="open", close=9.6, sweat=.3)], ("ammunition boot", None, _leg("anklets", "#6f7450")), "beret para", ("british 1937", dict(color="green", pack=False, gas=False)), who="Maratha", beard="chevron", fights="sniper", weapon="sten"),
    # France, Spain, Germany, Austria
    "french para": _s([_t("lizard", "jungle", cargo="square"), _j("lizard", "lizard", under="#7a7350")], "jump boot", "bigeard cap", ("us 1944", dict(kind="para")), who="French", beard="stubble", fights="sniper", weapon="m1 carbine"),
    "legion": _s([_j("#64785a", "legion"), _t("#64785a", "slim", band=4), ], "black boot", "gorrillo", ("german 1940", dict(color="brown", kind="rifle", gas=False)), who="Spanish", beard="side whiskers", fights="sniper", weapon="cetme"),
    "fallschirmjager": _s([_t("#5f6352", "fatigue", cargo="square"), _j("splinter_smock", "german")], "jump boot", ("beret para", {}), ("us 1956", dict(color="olive")), who="German", fights="sniper", weapon="g3"),
    "jagdkommando": _s([_t("#5b5f42", "fatigue", cargo="square"), _j("#5b5f42", "fatigue", hem=6.3, collar="closed", pockets="four", shoulder=True, under="#4c5a3a"), ("cream", {})], "black boot", "beret olive", ("us 1956", dict(color="olive")), who="Austrian", fights="sniper", weapon="stg 58"),
    # Russia, Kazakhstan, Turkey, Iran, Afghanistan
    "spetsnaz": _s([_t("klmk", "jungle", ends="tucked", boot=34), _j("klmk", "loose", collar="part", close=9.55, under="telnyashka", hem=6.1, buttons=5, sleeves="pushed")], "russian boot", "beret spetsnaz", ("soviet 1941", dict(kind="ak", roll=False, gas=False)), who="Russian", fights="sniper", weapon="aks"),
    "kazakh para": _s([_j("telnyashka_vdv", "telnyashka"), _t("ttsko", "jungle", ends="tucked", boot=34, band=4)], "russian boot", "beret spetsnaz", ("type 56 rig", dict(color="khaki")), who="Kazakh", fights="sniper", weapon="aks"),
    "bordo bereli": _s([_t("leaf_turkish", "jungle", cargo="square"), _j("leaf_turkish", "fatigue", collar="part", close=9.8, pockets="four", hem=6.2, shoulder=True, under="#4a5638")], "black boot", "beret para", ("us 1956", {}), who="Turkish", beard="moustache", fights="sniper", weapon="g3"),
    "iranian para": _s([_t("leaf_iranian", "jungle", cargo="square"), _j("leaf_iranian", "jungle", collar="part", close=9.75)], "black boot", "beret green", ("us 1956", {}), who="Persian", beard="moustache", fights="sniper", weapon="g3"),
    "afghan commando": _s([_t("leaf_afghan", "jungle"), _j("leaf_afghan", "belted", collar="closed", pockets="four", belt="waist")], "black boot", "beret para", ("soviet 1941", dict(kind="ak", roll=False, gas=False)), who="Pathan", beard="moustache", fights="sniper", weapon="ak"),
    # Africa, Arabia
    "kagnew": _s([_t("#6d6a45", "fatigue", cargo="square"), _j("#6d6a45", "fatigue", pockets="four", hem=6.3, collar="open", close=9.8, under="#7b6e4a"), ("lion", {})], "combat boot", "m1", ("us 1944", {}), who="Ethiopian", fights="rifle", weapon="garand"),
    "firqa": _s([_j("#8f8a6a", "loose", collar="part", close=9.6, sleeves="pushed", pockets="open", hem=6.7, sweat=.3, fade=.5), ("wizar", dict(tucked=0))], "bare", "omani", ("crossed cartridge belts", dict(one=True)), who="Omani", beard="arab", fights="sniper", weapon="fal"),
    "katangese": _s([_t("lizard_katanga", "jungle", cargo="square"), _j("lizard_katanga", "lizard", tail=0, close=9.7), ("shemagh", dict(mat="#8f2a22", front=13, back=6, roll=1.4, end=0, fringe=0))], "jungle boot", ("french bush hat", dict(color="#8a7b52")), ("us 1956", dict(color="khaki")), who="Lunda", fights="sniper", weapon="fal"),
    # Asia
    "teishin": _s([_t("#7a7048", "fatigue", ends="tucked", boot=30), _j("#7b7650", "raider")], ("ankle boot", None, _leg("puttees", "#7a7048")), "stahlhelm para", ("japanese type 30", dict(pack=False)), who="Japanese", fights="sniper", weapon="arisaka 99"),
    "x force": _s([_j("#a8925f", "tucked", sleeves="rolled", close=9.6, sweat=.4), _t("#8f7f55", "fatigue", ends="tucked", boot=30, band=4)], ("service shoe", None, _leg("canvas leggings", "#8c875c")), "m1", ("us 1944", dict(kind="smg")), who="Han Chinese", fights="sniper", weapon="thompson"),
    "dac cong": _s([_t("#2a2a24", "shorts", length=.20, hip=False, slash=False, band=3, mud=.6), ("leaves", dict(places=((150, 9.4), (-150, 9.3), (178, 9.8)))), ("mud", dict(amount=.75))], "bare", None, None, who="Vietnamese", build="lean", fights="sniper", weapon="ak"),
    "kopassus": _s([_t("darah_mengalir", "jungle", cargo="square"), _j("darah_mengalir", "denison", tail=0, under="#4c5a3a")], "black boot", ("beret para", dict(color="#b3231d")), ("us 1956", {}), who="Javanese", fights="sniper", weapon="ak"),
    "naval commando": _s([_t("#1f2c46", "shorts", length=.13, hip=False, slash=False, seamed=False, band=3, ease={0: .8, .25: 1.6, .5: 2}, crumple=.4), ("mine_on", {}), ("fins", {}), ("mask", {})], "bare", None, None, who="Bengali", build="lean", hair="short", fights="knife", weapon="knife"),
    "mukti bahini": _s([("wizar", dict(mat="lungi", hem=5.0)), _j("#a89c78", "loose", sleeves="rolled", collar="open", close=9.5, pockets="open", hem=6.8, sweat=.4), ("shemagh", dict(mat="gamcha", front=12, back=7, roll=1.5, end=30))], "bare", None, ("crossed cartridge belts", dict(one=True)), who="Bengali", build="lean", fights="rifle", weapon="lee enfield no 4"),
    "bo doi": _s([_t("cotton #596440 wear=.5 dirt=.35", "wide", ends="straight", length=.93), _j("cotton #596440 wear=.5 dirt=.35", "fatigue", collar="closed", pockets="two", hem=6.5, sweat=.4)], "tyre sandal", "mu_coi", ("type 56 rig", {}), who="Vietnamese", build="lean", fights="sniper", weapon="ak"),
    "vietcong": _s([_t(BLACK, "wide", ends="straight", length=.90), _j(BLACK, "loose", collar="none", pockets="low", sleeves="long", hem=6.7, buttons=5, cuffs=False), ("khan_ran", {})], "tyre sandal", "boonie hat", ("type 56 rig", dict(color="olive")), who="Vietnamese", build="lean", fights="sniper", weapon="ak"),
    # the Americas
    "green beret": _s([_t("tigerstripe", "jungle", cargo="square"), _j("tigerstripe", "jungle", close=9.65, sweat=.3), ("cream", {})], "jungle boot", "beret green", ("us 1956", {}), who="Anglo-American", fights="sniper", weapon="colt commando"),
    "jungle fatigues": _s([_t(OLIVE, "jungle", cargo="square"), _j(OLIVE, "jungle", close=9.65, sweat=.5)], "jungle boot", "m1 vietnam", ("us 1956", {}), who="African American", fights="sniper", weapon="m16"),
    "og 107": _s([_j(OD, "tucked", close=9.8, sleeves="long", under="#e0ddd2"), _t(OD, "fatigue", ends="bloused", band=4)], "combat boot", "patrol cap", ("us 1956", {}), who="Anglo-American", fights="sniper", weapon="m14"),
    "castner": _s([_t("canvas #6f6b4c wear=.4", "fatigue", ends="tucked", boot=26), _j("#75704e", "parka", under="wool #6f3a2c")], ("shoepac", None, {}), "pile cap", ("us 1944", {}), who="Tlingit", fights="rifle", weapon="springfield 1903"),
    "code talker": _s([_t("wool #6b6244 wear=.35", "fatigue", ends="tucked", boot=30), _j("#857a56", "fatigue", hem=6.7, collar="part", close=9.7, zip="full", buttons=5, pockets=[_P(10.5, 7.6, 14, 15, 0)], under="wool #6f6442")], ("service shoe", None, _leg("canvas leggings", "#8c875c")), "m1 net", ("us 1944", dict(kind="radio")), who="Lakota", fights="rifle", weapon="m1 carbine"),
    "mexican para": _s([_t("duck_hunter", "jungle", cargo="square"), _j("duck_hunter", "jungle", collar="part", close=9.75)], "jump boot", "beret para", ("us 1956", {}), who="Mexican", beard="moustache", fights="sniper", weapon="fal"),
    "lancero": _s([_j(OD, "tucked", close=9.7, sleeves="rolled", sweat=.45), _t(OD, "jungle", cargo="square", band=4)], "jungle boot", "boonie hat", ("us 1956", {}), who="Llanero", fights="sniper", weapon="g3"),
    "chavin": _s([_t("lizard_portuguese", "jungle", cargo="square"), _j("lizard_portuguese", "lizard", under="#2a2a28"), ("cream", {})], "black boot", "beret para", ("us 1956", {}), who="Quechua", fights="sniper", weapon="fal"),
    "amazon": _s([_t("lizard_greek", "jungle", cargo="square"), _j("lizard_greek", "jungle", sleeves="rolled", close=9.6, sweat=.6)], "jungle boot", "jungle hat", ("us 1956", {}), who="Brazilian", fights="sniper", weapon="fal"),
    "caupolican": _s([_t("woodland", "jungle", cargo="square"), _j("woodland", "fatigue", collar="part", close=9.8, pockets="four", hem=6.2, shoulder=True, under="#23231f"), ("cream", {})], "black boot", ("beret", dict(color="#1a1a1d")), ("us 1956", {}), who="Mapuche", fights="knife", weapon="corvo"),
    # snow
    "snow suit": _s([_t(WHITE, "wide", ends="drawn"), _j(WHITE, "maskhalat", hoods=dict(size=1.16))], "valenki", "ushanka", ("soviet 1941", dict(roll=False, gas=False)), who="Kazakh", fights="rifle", weapon="mosin 91/30"),
    "snow cape": _s([("modern", dict(name="soviet winter")), ("snow_cape", {})], "valenki", "ushanka", None, who="Kazakh", fights="rifle", weapon="mosin 91/30"),
    "overwhites": _s([_t(WHITE, "wide", ends="straight"), _j(WHITE, "overwhite", under="wool #6f3a2c")], "shoepac", "pile cap", ("us 1944", {}), who="Tlingit", fights="rifle", weapon="m1 carbine"),
    "scout suit": _s([_t("amoeba", "wide", ends="tucked", boot=34), _j("amoeba", "maskhalat", hood="down")], "russian boot", "pilotka", ("soviet 1941", dict(kind="scout", roll=False)), who="Russian", fights="sniper", weapon="ppsh"),
    # crews and pilots
    "tank crew soviet": _s([("overall", dict(mat="#3a4048", cut="tank"))], "russian boot", "tank helmet", None, who="Russian", fights="pistol", weapon=None),
    "tank crew us": _s([("overall", dict(mat="#7d7852", cut="tank"))], "combat boot", "tank helmet us", None, who="Anglo-American", fights="pistol", weapon=None),
    "flight suit": _s([("overall", dict(mat="#6d7350", cut="flight"))], "jump boot", "pilot helmet us", None, who="Anglo-American", fights="pistol", weapon=None),
    "pilot a2": _s([_t("#8a7c55", "fatigue", ends="straight", length=.95), _j("leather #3d2617 wear=.6 rough=.5", "a2", under="#a08a5c")], "service shoe", None, None, who="Anglo-American", fights="pistol", weapon=None),
    "pilot irvin": _s([_t("wool #4a5468 wear=.3", "fatigue", ends="tucked", boot=36), _j("leather #4a2c19 wear=.65 rough=.5", "irvin", under="wool #d8d2bc")], "soft boot", "pilot helmet raf", None, who="English", beard="moustache", fights="pistol", weapon=None),
    "mechanic": _s([("overall", dict(mat="#4f5a6b", cut="mechanic", mud=.3))], "ankle boot", "beret basque", None, who="English", fights="fists", weapon=None),
    # partisans
    "partisan leather": _s([_t("wool #4a4438 wear=.4", "fatigue", ends="tucked", boot=36), _j("leather #1f1a18 wear=.55 rough=.45", "leathercoat", under="#6b6a50")], "russian boot", "flat cap", None, who="Russian", beard="heavy stubble", fights="sniper", weapon="ppsh"),
    "maquis": _s([_t("wool #5a4a38 wear=.4", "wide", ends="straight", length=.95), _j("#39465e", "work", under="wool #8a7d62"), ("shemagh", dict(mat="#8f2a22", front=9, back=5, roll=1.3, end=0, fringe=0)), ("ffi", {})], "ankle boot", "beret basque", None, who="French", beard="stubble", fights="sniper", weapon="sten"),
}
UNITS = dict(BRITAIN_SO="sas desert", FRANCE_SO="french para", SPAIN_SO="legion", PRUSSIA_SO="fallschirmjager", AUSTRIA_HUNGARY_SO="jagdkommando", RUSSIA_SO="spetsnaz", OTTOMANS_SO="bordo bereli", SOKOTO_SO="nigerian", ASHANTI_SO="ghana un", ETHIOPIA_SO="kagnew", ZANZIBAR_SO="firqa",
             LUNDA_SO="katangese", ZULU_SO="recce", PERSIA_SO="iranian para", DURRANI_SO="afghan commando", MUGHAL_SO="para commando", MARATHAS_SO="para maratha", BENGAL_SO="naval commando", KAZAKHS_SO="kazakh para", QING_SO="x force", JAPAN_SO="teishin", VIETNAM_SO="dac cong", JAVA_SO="kopassus",
             MAORI_SO="nzsas", TLINGIT_SO="castner", LAKOTA_SO="code talker", COMANCHE_SO="code talker", UNITED_STATES_SO="green beret", MEXICO_SO="mexican para", GRAN_COLOMBIA_SO="lancero", PERU_SO="chavin", BRAZIL_SO="amazon", MAPUCHE_SO="caupolican", KAZAKHS_MG="snow cape", KAZAKHS_AT="snow suit",
             TLINGIT_MG="overwhites", TLINGIT_AT="castner", BENGAL_M3="mukti bahini", BENGAL_AT="mukti bahini", BENGAL_MG="mukti bahini", VIETNAM_MG="bo doi", VIETNAM_M3="vietcong", FRANCE_M3="maquis")
AFTER = ("mud", "cream", "mask")                                # these need the finished man


def un_band(o, **k):
    """light blue brassard of the United Nations"""
    brassard(o, .26, 11, ("#5f8ec4",), k.get("side", 1))


def lion(o, c=None, t=.13):
    """the lion badge of the Kagnew battalion on the left sleeve"""
    badge(o, c or [l["cloth"] for l in o.layers if l["cloth"] is not None and l["cloth"].axes.get("arm") is not None][-1], 6, 7, ("#2f6b3a", "#d3ab2e", "#a3231d"), "shield", t=t, border="#d3ab2e")


def ffi(o, **k):
    """armband of the French Resistance"""
    brassard(o, .27, 9, ("#2f4a86", "#d9d6cc", "#a3231d"), 1)


def modern(o, name, **k):
    """a set of wear_modern.py without its shoes and hat"""
    from . import wear_modern
    return wear_modern.wear(o, name, **k)


def dress(s, name, mat=None, look=None, gear=True, feet=True, hat=True, **over):
    """a whole set of SETS (or for a unit: "FRANCE_SO") on a Soldier: clothes, shoes, hat, equipment. mat: other cloth for jacket, trousers and overall; look: dict(sweat=, mud=, fade=, crumple=) for all of them;
    over: changes by the name of the function: jacket=dict(sleeves="rolled"), shemagh=None (left out). gear, feet, hat: False leaves them out, a tuple (name, options) replaces them. Returns {function: Cloth}"""
    from . import textile
    a = spec(SETS, UNITS.get(name, name))
    got, late = {}, []
    for fn, k in a["do"]:
        x = over.get(fn, {})
        if x is None:
            continue
        k = {**k, **x}
        if fn in ("jacket", "trousers", "overall"):
            k = {**k, **{i: j for i, j in (look or {}).items()}}
            k["mat"] = camo(mat or k["mat"])
            if k.get("under"):
                k["under"] = camo(k["under"], **(dict(turn=90) if "telny" in k["under"] else {}))
        elif fn in ("shemagh", "wizar") and k.get("mat"):
            k["mat"] = camo(k["mat"])
        if fn in AFTER:
            late.append((fn, k))
            continue
        got[fn] = globals()[fn](s, **k)
    for fn, k in over.items():                                  # more pieces than the set has
        if fn not in [f for f, _ in a["do"]] and k is not None:
            (late.append((fn, k)) if fn in AFTER else got.__setitem__(fn, globals()[fn](s, **k)))
    if gear and a["gear"]:
        from . import gear as G
        g = a["gear"] if gear is True else gear
        got["gear"] = G.wear(s, g[0], **g[1])
    if hasattr(s, "shoes"):
        if feet:
            kind, color, k = a["feet"] if feet is True else feet
            s.shoes(kind, color, **k)
        if hat and a["hat"]:
            n, k = a["hat"] if hat is True else hat
            s.hat(n, **k)
        if late:                                                # paint and mud come when the man is finished
            done = s.done

            def finish(*x, **y):
                r = done(*x, **y)
                for fn, k in late:
                    globals()[fn](s, **k)
                return r
            s.done = finish
    return got


def soldier(name, title=None, weapon=True, man={}, at=None, **over):
    """a whole man from a set, ready for s.done(): person, clothes, equipment, weapon. man: changes for Soldier(...) such as variant=3, age=40, beard="none", fights="rifle"; weapon: False or another name; over: as in dress()"""
    from .soldier import Soldier
    m = {**spec(SETS, UNITS.get(name, name))["man"], **man}
    gun = m.pop("weapon", None)
    s = Soldier(title or name, m.pop("fights", "sniper"), m.pop("who", "English"), at=at, **m)
    s.got = dress(s, name, **over)
    if weapon and (gun or weapon is not True):
        s.weapon(gun if weapon is True else weapon)
    return s

