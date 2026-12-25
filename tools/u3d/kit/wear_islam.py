"""Clothes of the Ottoman world, Persia, Afghanistan, Central Asia, Arabia and the Swahili coast, 1450-1930. See GUIDE_islam.md.
o = Outfit(Body("average")); shalvar(o, "wool #2f4668"); c = kaftan(o, "broadcloth #a02a22", tuck=True); sash(o, "silk #d9b45a"); o.dress(f)
wear(o, "janissary") dresses a whole man (names(): all sets). Every garment is one call that takes the Outfit and returns the Cloth, so that others can add trims.
Widths and looseness in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py. Dress from the inside to the outside."""
import contextlib
import functools
import hashlib
import importlib
import inspect
import numpy as np
import bpy
from . import drape, garment, mat
from .core import *
from .skin import cached, neighbours, spread, step
from .drape import Cloth, Shape, FABRIC, bvh, clip, rims
from .garment import Z, lin, thicken, hull2, weld_at
from .drapery import wob as _wob
RNG = np.random.default_rng
UP = np.array([0, 0, 1.0])


def wob(x, seed=0, n=5):
    return _wob(x, abs(int(seed)), n)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ================================================================ the cutting table: what o.top(), o.legs(), o.skirt() lack
def sew(o, cut, shape=None, slits=None, grow=None, lifted=(), pin=None, **kw):
    """cut = o.top, o.legs or o.skirt with hooks. shape(hull) -> other hull; slits {name: fn(P) > 0 open}; grow(fn) -> other size of the cloth; pin(base) -> 0..1 held in place;
    lifted = [(take(base) -> True for the points taken, [fn(base points) -> places, ...] the way they are carried)]: a second simulation takes them up (corners tucked into the sash)"""
    make, sim, box = o.make, garment.simulate, {}

    def make_(label, mat_, fabric, hull, lo, hi, cut_, sl, gr, pn, *a, **k):
        def pins(P):
            box["base"] = P
            return pn(P) if pin is None else np.maximum(pn(P), pin(P))
        return make(label, mat_, fabric, shape(hull) if shape else nochin(hull), lo, hi, cut_, {**sl, **(slits or {})}, grow(gr) if grow else gr, pins, *a, **k)

    def sim_(p, rest, pn, env, fabric, *a, **k):
        v = sim(p, rest, pn, env, fabric, *a, **k)
        return lift(p, v, rest, box["base"], lifted, env, fabric) if lifted else v
    o.make, garment.simulate = make_, sim_
    try:
        return cut(**kw)
    finally:
        del o.make
        garment.simulate = sim


def nochin(hull):
    """the body's field reaches up to the chin of the head: no cloth round that"""
    def fn(P):
        return np.maximum(hull(P), np.minimum(P[:, 2] - 10.98, P[:, 0] - .80))
    return fn


def lift(p, v, rest, base, moves, shape, fabric, frames=34, above=8.0):
    """second simulation: starts from the draped cloth v, holds everything above the height and carries points along places"""
    v = np.asarray(v, float)
    keep = base[:, 2] > above
    n = max(len(w) for _, w in moves)
    K = [v.copy() for _ in range(n)]
    pin = keep * 1.0
    for take, way in moves:
        m = take(base)
        pin[m] = 1
        for i in range(n):
            K[i][m] = way[min(i, len(way) - 1)](base[m])
    key = hashlib.md5(b"".join(np.round(a, 3).astype(np.float32).tobytes() for a in (v, rest, pin, shape.part.v, *K)) + repr((p.lv.tobytes(), fabric, frames, FABRIC[fabric], 3)).encode()).hexdigest()
    return drape.unsnag(Part(v, lv=p.lv, fs=p.fs), cached("cloth", key, lambda: _lift(p, v, rest, pin, K, shape, fabric, frames)))


def _lift(p, v, rest, pin, K, shape, fabric, frames):
    M = drape.M
    mass, st, be, bd, _ = FABRIC[fabric]
    sc = bpy.data.scenes.new("lift")
    body = drape.outside(shape)
    if len(body.fs) > drape.BODY * 1.2:
        body = body.decimate(drape.BODY / len(body.fs))
    bo = bpy.data.objects.new("under", Part(body.v * M, lv=body.lv, fs=body.fs).mesh("under"))
    ob = bpy.data.objects.new("cloth", Part(v * M, lv=p.lv, fs=p.fs).mesh("cloth"))
    for x in (bo, ob):
        sc.collection.objects.link(x)
    bo.modifiers.new("Collision", "COLLISION")
    bo.collision.thickness_outer, bo.collision.cloth_friction, bo.collision.damping = .0035, 8, .5
    ob.shape_key_add(name="Basis")
    r = ob.shape_key_add(name="rest")
    r.data.foreach_set("co", (rest * M).astype(np.float32).ravel())
    r.value = 0
    t = np.linspace(1, frames * .72, len(K) + 1).astype(int)
    for i, w in enumerate(K):
        k = ob.shape_key_add(name="k%d" % i)
        k.data.foreach_set("co", (w * M).astype(np.float32).ravel())
        for f, x in ((t[i], 0), (t[i + 1], 1)) + (((t[i + 2], 0),) if i + 1 < len(K) else ()):
            k.value = x
            k.keyframe_insert("value", frame=int(f))
    vg = ob.vertex_groups.new(name="pin")
    vg.add(np.nonzero(pin > .5)[0].tolist(), 1.0, "REPLACE")
    md = ob.modifiers.new("Cloth", "CLOTH")
    c = md.settings
    c.quality, c.mass, c.air_damping = 5, mass, 1.5
    c.tension_stiffness = c.compression_stiffness = st
    c.shear_stiffness, c.bending_stiffness = st * .35, be
    c.tension_damping = c.compression_damping = c.shear_damping = 6
    c.bending_damping = bd
    c.vertex_group_mass, c.pin_stiffness, c.rest_shape_key = "pin", 1, r
    co = md.collision_settings
    co.collision_quality, co.distance_min, co.use_self_collision = 3, .0035, True
    co.self_distance_min, co.self_friction = .005, 2
    sc.frame_start, sc.frame_end = 1, frames
    md.point_cache.frame_start, md.point_cache.frame_end = 1, frames
    for i in range(1, frames + 1):
        sc.frame_set(i)
    ev = ob.evaluated_get(sc.view_layers[0].depsgraph)
    me = ev.to_mesh()
    q = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", q)
    ev.to_mesh_clear()
    for x in (bo, ob):
        d = x.data
        bpy.data.objects.remove(x)
        bpy.data.meshes.remove(d)
    bpy.data.scenes.remove(sc)
    return q.reshape(-1, 3).astype(float) / M


def ready(o):
    """from now on the outfit measures its trunk with settle(); every function of this file calls it"""
    if "_measure" not in o.__dict__:
        o._measure = lambda: settle(o)
        settle(o)
    return o


def settle(o):
    """measures again what is worn, without the wide sleeves that droop beside the trunk (belts and sashes would run over them)"""
    type(o)._measure(o)
    old = getattr(o, "_cores", {})
    new, t = {}, []
    for p in o.env.layers:
        if id(p) in old:
            new[id(p)] = old[id(p)]
            continue
        b = p.at["base"] if "base" in p.at else p.v
        m = np.maximum.reduceat(o.b.arm(b)[p.lv], p.fs[:-1]) < .5
        q = p.keep(m) if m.any() else None
        new[id(p)] = (p, q, bvh(q) if q is not None else None)
    o._cores = new
    k = [x for x in new.values() if x[1] is not None]
    o._core = Shape([x[1] for x in k], [x[2] for x in k])
    v = np.concatenate([x[1].v for x in k])
    g = np.zeros((len(o.zz), 3))
    for i, z in enumerate(o.zz):
        s = v[np.abs(v[:, 2] - z) < .10]
        g[i] = (s[:, 0].max(), s[:, 0].min(), np.abs(s[:, 1]).max()) if len(s) else (np.nan,) * 3
    for j in range(3):
        ok = np.isfinite(g[:, j])
        g[:, j] = np.interp(o.zz, o.zz[ok], g[ok, j])
    o.g = g


def lined(p, t, lining=None, back=10):
    """cloth with a thickness whose inside may be of another material"""
    s = thicken(p, t, back)
    if lining:
        near = np.ones(len(p.v), bool)
        if back:
            near = np.zeros(len(p.v))
            near[np.concatenate(rims(p))] = 1
            near = spread(neighbours(p), near, back) > 1e-5
        a = len(p.fs) - 1
        m = np.zeros(len(s.fs) - 1, bool)
        m[a:a + int(np.minimum.reduceat(near[p.lv], p.fs[:-1]).sum())] = True
        s = s.mat(lining, m)
    return s


def slim(p, dense=170):
    """fewer triangles where the cloth is flat: about `dense` for a square unit (13 x 13 cm)"""
    tr, _ = p.tris()
    A, B, C = (p.v[p.lv[tr[:, k]]] for k in range(3))
    k = np.linalg.norm(np.cross(B - A, C - A), axis=1).sum() / 2 * dense / len(tr)
    return p.decimate(k) if k < .9 else p


def don(o, c, lining=None, back=10, cover=True, hang=False, skirt=True):
    """puts a finished garment on: weights, thickness, lining; belts and later clothes lie over it. hang: cloaks, the arms do not move them"""
    p = c.part.copy()
    if skirt:
        p.at["skirt"] = np.ones(len(p.v))
    p = o.weights(p, at=p.at["base"], smooth=5)
    B = p.at["base"]
    if hang:
        z, low = step(B[:, 2], 8.6, 9.8), step(B[:, 2], 8.4, 5.0) * .55
        for b in [b for b in p.w if b[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Twist" in b or "Finger" in b]:
            x = p.w.pop(b)
            p.w["Ribcage"] = p.w.get("Ribcage", 0) + x * z
            p.w["Spine1"] = p.w.get("Spine1", 0) + x * (1 - z)
        for b in [b for b in p.w if b[1:] in ("Leg", "Shin", "Foot", "Toe1")]:
            x = p.w[b] * low
            p.w[b] = p.w[b] - x
            p.w["Pelvis"] = p.w.get("Pelvis", 0) + x
    c.part, c.kd, c._t = p, None, None
    s = lined(p, c.thick, lining and stuff(lining), back)
    face = p.copy()
    face.v = p.v + p.normals() * c.thick
    o.layer(slim(s), c.label, c, cover, face)
    return c


def spot1(o, a, z):
    """one point on the outside and its normal"""
    P, N = o.spot([a], [z])
    return np.reshape(P, (-1, 3))[0], np.reshape(N, (-1, 3))[0]


def crease(o, c, arm=.35, waist=.3, z="waist", rough=.12, seed=0, wave=5.0):
    """the small wrinkles a simulation is too coarse for, in cm: rings round elbow and wrist, gathers above and below the belt at z, fine unevenness"""
    p = c.part
    B, n = p.at["base"], p.normals()
    d = rough * wob(B[:, 0] * 5 + B[:, 2] * 3.1, seed) * wob(B[:, 1] * 5.3 - B[:, 2] * 2.3, seed + 1) * 1.6
    on = step(o.b.arm(B), .3, .9)
    if arm and on.max() > 0:
        t, a, r = o.limb_place(B, "arm")
        s, a = t * 4.5 / CM, np.radians(a)
        side = np.where(B[:, 1] > 0, 0, 3.7)
        ph = 2.4 * wob(a * 1.1 + side, seed + 2) + 1.3 * wob(s * .09 + side, seed + 3) + .9 * np.cos(a - .4)
        f = np.abs(np.sin(s * np.pi / wave + ph)) ** .75 - .62
        g = np.exp(-((t - .50) / .13) ** 2) * (.65 + .5 * np.cos(a + .5)) + .8 * np.exp(-((t - .90) / .10) ** 2) + .22
        d = d + on * arm * f * g
    if waist:
        a, zz = np.radians(o.angle(B)), B[:, 2] - Z(z)
        f = np.abs(np.sin(a * 15 + 3.2 * wob(a * 3, seed + 4) + .6 * wob(zz * 2 + a, seed + 5))) ** .8 - .6
        g = np.where(zz > 0, np.exp(-zz / .55), np.exp(zz / .9)) * step(np.abs(zz), 0, .12)
        d = d + (1 - on) * waist * f * g
    p.v = p.v + n * (d * CM)[:, None]
    return c


# ================================================================ long clothes
def robe(o, label="robe", mat="wool #8c2a24", hem="calf", front="centre", gap=2.0, part=5.0, until="waist", lap=None, over=1.3, neck=(8, 0), slit=0, ease=None, straight=.1, flare=12, sleeve=.97, arm=(2.6, 3, 2.2), full=(1.05, 1.14, 1.3),
         slack=(1.02, 1.05), belt="waist", vents=(), tuck=None, lining=None, back=10, wrinkles=1.0, sleeve_slit=None, slits=None, cover=True, hang=False, **kw):
    """every coat, robe and jacket of this file. front: centre (edges meet down to `until`, the skirts part by `part` cm at the hem), cross (left over right along lap = [(height, cm sideways)]), open (hangs open by gap), pull (no opening, slit cm at the neck);
    belt: height where a sash or belt will hold it (None: hangs free); tuck: front corners taken up into the sash: True or dict(at=angle, z=height, side=(1, -1)); lining: material inside; sleeve_slit = (share where it opens, angle, cm): sleeves cut open"""
    ready(o)
    zh = Z(hem)
    ease = ease or (dict(chest=2, rib=1.8, waist=.8, navel=1.4, hip=3) if belt else dict(chest=2.5, waist=3, hip=4))
    sl, lifted = dict(slits or {}), []
    fr = None
    edge = lambda z: 0 * z
    if front == "centre":
        fr = [("neck", .05), (until, .05), (hem, max(part, .05))] if Z(until) > zh + .1 else [("neck", .05), (hem, .05)]
    elif front == "open":
        fr = [(11, gap * .7), ("chest", gap), (hem, gap + part)]
    elif front not in ("pull", "cross"):
        fr = front
    if front == "cross":
        lap = lap or [(10.8, 1.5), (10.2, 0), ("chest", -4), ("waist", -10), ("hip", -10), (hem, -8)]
        edge = lambda z: lin(z, [(Z(a), b * CM) for a, b in lap])
        sl["front"] = lambda P: np.where(P[:, 0] > .15, .05 * CM - np.abs(P[:, 1] - edge(P[:, 2])), -1)
    if slit:
        sl["placket"] = lambda P: np.where(P[:, 0] > .15, np.minimum(.05 * CM - np.abs(P[:, 1]), P[:, 2] - (10.7 - slit * CM)), -1)
    if sleeve_slit and sleeve:
        t0, a0, g0 = sleeve_slit

        def fn(P):
            t, a, r = o.limb_place(P, "arm")
            d = np.abs((a - a0 + 180) % 360 - 180) * np.pi / 180 * r
            return np.where(o.is_arm(P), np.minimum(.05 * CM + g0 * CM * np.clip((t - t0) / max(sleeve - t0, .1), 0, 1) - d, (t - t0) * 4.5), -1)
        sl["slit"] = fn
    if tuck:
        T = {**dict(at=72, z=7.95, side=(1, -1), size=5, out=26), **(tuck if isinstance(tuck, dict) else {})}
        for s in T["side"]:
            tip, nn = (q[0] for q in o.spot([T["at"] * s], [Z(T["z"])]))
            nn = unit(nn * (1, 1, 0))
            tip = tip + nn * .9 * CM
            fwd = unit(np.cross(nn, UP))                        # along the waist towards the front
            fwd = fwd if fwd[0] > 0 else -fwd
            y0 = edge(np.array([zh]))[0] * s if front == "cross" else lin(zh, [(Z(a), g * CM) for a, g in fr])

            def take(B, s=s, y0=y0):
                return (B[:, 0] > .15) & (B[:, 1] * s > y0 - .1) & (np.hypot(B[:, 1] * s - y0, np.maximum(B[:, 2] - zh, 0)) < T["size"] * CM)

            def there(B, s=s, y0=y0, tip=tip, fwd=fwd):
                u, w = np.maximum(B[:, 1] * s - y0, 0), np.maximum(B[:, 2] - zh, 0)
                return tip + (-UP * .75)[None] * (u + w)[:, None] + fwd[None] * ((w - u) * .6)[:, None]

            def out(B, there=there, nn=nn):
                a = there(B)
                return (B + a) / 2 + unit(nn + np.array([1.2, 0, 0])) * T["out"] * CM
            lifted.append((take, [out, there]))
    kw.setdefault("pins", ("neck", "cuff") if arm[2] <= 3 else ("neck",))
    kw.setdefault("fabric", fab(mat, "wool"))
    c = sew(o, o.top, slits=sl, lifted=lifted, label=label, mat=stuff(mat), hem=hem, flare=flare, ease=ease, straight=straight, sleeve=sleeve, arm=arm, neck=neck, front=fr, vents=vents, full=full, slack=slack, cinch=(belt,) if belt else (), wear=False, **kw)
    if front in ("cross", "centre"):                            # the left edge lies over the right one
        p, B = c.part, c.part.at["base"]
        n, d = p.normals(), B[:, 1] - edge(B[:, 2])
        k, wide = (over, 4) if front == "cross" else (min(over, .9), 2.5)
        w = np.where((B[:, 0] > .15) & (d > 0) & ~o.is_arm(B), np.clip(1 - d / (wide * CM), 0, 1), 0)
        if front == "centre":
            w = w * step(B[:, 2], Z(until) - .9, Z(until) - .1)
        side = unit(np.array([0, -1.0, 0]) - n * (n @ np.array([0, -1.0, 0]))[:, None])
        p.v = p.v + side * (k * CM * w)[:, None] + n * ((c.thick * 1.4 + .1 * CM) * step(w, 0, .5))[:, None]
        c.over = edge
    if wrinkles:
        crease(o, c, arm=.35 * wrinkles, waist=(.3 * wrinkles if belt else 0), z=belt or "waist", rough=.12 * wrinkles, seed=o.seed)
    return don(o, c, lining, back if not tuck else 0, cover, hang)


# ================================================================ trousers
LEGS = dict(
    shalvar=dict(length=.97, ease={0: 4, .25: 9, .5: 9.5, .75: 8, .9: 5, .96: 1.0, 1: .6}, crotch=12, full=(1.2, 1.25), slack=1.08),              # wide, gathered at the ankle
    potur=dict(length=.96, ease={0: 5, .2: 10, .34: 11, .44: 8, .50: 1.6, .56: .7, 1: .5}, crotch=7, full=(1.2, 1.28), slack=1.03),               # wide to the knee, tight below
    cakshir=dict(length=.96, ease={0: 4, .25: 7, .45: 5, .56: 1.6, .66: .8, 1: .6}, crotch=6, full=(1.12, 1.16), slack=1.04),                       # Ottoman, narrower
    sarbaz=dict(length=.80, ease={0: 3.5, .3: 5, .55: 5.6, .68: 5.2, .77: 1.2, .8: .8}, crotch=2, full=(1.14, 1.24), slack=1.08),                    # gathered into the boots
    tunban=dict(length=.88, ease={0: 5, .3: 7, .6: 7, .9: 6}, crotch=6, full=(1.2, 1.3), slack=1.03, pins=("waist",)),                               # Afghan, open at the bottom
    baluchi=dict(length=.94, ease={0: 6, .3: 10, .6: 10.5, .86: 8, .93: 1.2, 1: .8}, crotch=12, full=(1.28, 1.4), slack=1.12),
    straight=dict(length=.98, ease={0: 2.2, .3: 3, .6: 3.2, 1: 3.6}, crotch=1, full=(1.05, 1.08), slack=1.03),                                      # European cut
    breeches=dict(length=.62, ease={0: 2.5, .22: 5.5, .42: 3, .5: 1.4, .62: .7}, crotch=2, full=(1.08, 1.12), slack=1.03),
    shorts=dict(length=.47, ease={0: 3, .47: 5}, crotch=1, full=(1.06, 1.1), slack=1.0, pins=("waist",)),
    zeybek=dict(length=.44, ease={0: 4, .25: 6, .44: 5}, crotch=5, full=(1.15, 1.2), slack=1.03, pins=("waist",)))


def trousers(o, mat="wool #2f4668", kind="shalvar", waist=8.2, tuck=None, cuff=None, braid=None, stripe=None, label="trousers", wrinkles=1.0, **over):
    """kinds: LEGS. tuck: share of the leg from where they disappear in boots or puttees; stripe = (cm, material) down the side; braid = (cm, material) round the lower edge"""
    ready(o)
    k = {**LEGS[kind], **over}
    ez, L = k["ease"], k["length"]
    if tuck:
        k["length"] = min(L, tuck + .16)
        k["ease"] = {**{a: b for a, b in ez.items() if a < tuck - .05}, tuck - .05: lin(tuck - .05, list(ez.items())), tuck + .02: .6, 1: .4}
    zc = 6.05 - k["crotch"] * CM
    if stripe:
        k["areas"] = list(k.get("areas", ())) + [(o.stripe(stripe[0]), stuff(stripe[1]))]

    def split(hull):                                            # wide legs stay two legs
        def fn(P):
            return garment.smax(hull(P), .10 - np.abs(P[:, 1]) - np.clip((P[:, 2] - zc + .3) * 2, 0, 9), .12)
        return fn
    k.setdefault("fabric", fab(mat, "wool"))
    c = sew(o, o.legs, shape=split, label=label, mat=stuff(mat), waist=waist, wear=False, **k)
    if wrinkles:
        p = c.part
        B = p.at["base"]
        t, a, r = o.limb_place(B, "leg")
        a, s, sd = np.radians(a), t * 6.0 / CM, np.where(B[:, 1] > 0, 0, 2.9)
        ph = 2.2 * wob(a * 1.2 + sd, 7) + 1.2 * wob(s * .06 + sd, 8)
        e = k["length"]
        g = np.exp(-((t - .5) / .09) ** 2) * (.5 - .5 * np.cos(a)) + np.exp(-((t - e + .07) / .07) ** 2) + .2
        f = np.abs(np.sin(s * np.pi / 6.5 + ph)) ** .75 - .62
        p.v = p.v + p.normals() * ((.32 * f * g * step(B[:, 2], 6.6, 5.4) + .12 * wob(B[:, 0] * 4 + B[:, 2] * 3, 9) * wob(B[:, 1] * 5 - B[:, 2] * 2, 10)) * wrinkles * CM)[:, None]
    don(o, c, skirt=False)
    if braid:
        o.trim(c, "ends", stuff(braid[1]), braid[0])
    return c


# ================================================================ cloth kinds of this file: "striped #8c2a24,#d9c48c w=3,1", "fleece #d8ccb0", "pelt #c98f4a spots=#2a1a10", "wadded #4a2c44"
OWN, FAB = {}, dict(fleece="hide", pelt="hide", wadded="quilt")


def kind(fn):
    OWN[fn.__name__[2:]] = fn
    return fn


def stuff(text, base="wool"):
    """registers a material text of this file with mat.py and returns it; a bare colour gets the kind in base; everything else passes through"""
    if not isinstance(text, str):
        return text
    if text[0] == "#":
        text = base + " " + text
    if text.startswith("silk #") and "rough=" not in text:
        text += " rough=.62"                                    # plain silk is no plastic
    w = text.split()
    if w[0] in OWN and text not in mat.DEFINED:
        c, kw = [x for x in w[1:] if x[0] == "#"], {}
        for x in w[1:]:
            if "=" in x:
                k, v = x.split("=", 1)
                try:
                    v = float(v)
                except ValueError:
                    pass
                kw[k] = v
        mat.define(text, lambda nm: fresh(nm, lambda: OWN[w[0]](nm, **({"c": c[0]} if c else {}), **kw)))
    return text


def fresh(name, make):
    """a material in the place of the empty one of the same name that a modifier may have left"""
    old = bpy.data.materials.get(name)
    if old is not None:
        old.name = "old"
    m = make()
    if old is not None:
        old.user_remap(m)
        bpy.data.materials.remove(old)
    return m


def fab(text, other=None):
    """the cloth a material behaves like (garment.FABRIC)"""
    k = text.split()[0]
    return k if k in FABRIC else FAB.get(k, other or ("silk" if "silk" in text else "cotton"))


def woven(n, col, base="cotton", wear=.25, dirt=.25, seed=0, rough=None, quilt=0.0, bump=None):
    """the look of mat.cloth over any colour socket; quilt: cm between the seams of wadded cloth"""
    r, sheen, dens, wb, fz = dict(silk=(.45, .35, 220, .05, .1), cotton=(.85, .15, 150, .25, .3), wool=(.95, .5, 170, .25, .5), brocade=(.55, .25, 200, .3, .15), velvet=(.8, 1.0, 200, .1, .4), felt=(.97, .45, 120, .3, .7), linen=(.85, .12, 120, .35, .3), leather=(.5, .02, 200, 0, .3))[base]
    big, fine = n.noise(.55, 4, .6, seed=seed), n.noise(9, 4, .7, seed=seed + 1)
    dark = lambda f, k: n.mix(f, col, n.mix(1.0, col, (k, k, k), "MULTIPLY"))
    col = dark(n.ramp(big, .7, .3), .80)
    col = dark(n.math("MULTIPLY", n.ramp(fine, .35, .75), .22), .7)
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, n.mix(.35, col, (.5, .46, .4)))
    col = dark(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .45), .5)
    col = mat.grime(n, col, dirt, seed)
    u = n.uv(1.0)
    h = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", n.wave(dens / 20, u, "X", .6), n.wave(dens / 20, u, "Y", .6)), .35 * wb), n.math("MULTIPLY", n.noise(60, 3, .7, seed=seed), .5 * fz))
    nm = n.bump(h, .35, .012)
    if bump is not None:
        nm = n.bump(bump, .5, .03, nm)
    if quilt:                                                   # soft channels between seams
        x = n.put("ShaderNodeSeparateXYZ", Vector=u)
        f = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", x, np.pi / (quilt * CM))))
        nm = n.bump(n.math("POWER", f, .45), .9, .07, nm)
    nm = n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .22, .1, nm)
    return n.finish(col, r if rough is None else rough, 0, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Specular_IOR_Level=.3 if base != "silk" else .55)


def bars(n, x, colors, widths):
    """stripes across x (units): colours and widths in cm"""
    w = np.array([widths[i % len(widths)] for i in range(len(colors))], float)
    s = np.concatenate([[0], np.cumsum(w)[:-1]]) / w.sum()
    f = n.math("FRACT", n.math("DIVIDE", x, w.sum() * CM))
    node = n.t.nodes.new("ShaderNodeValToRGB")
    e = node.color_ramp
    e.interpolation = "CONSTANT"
    while len(e.elements) < len(colors):
        e.elements.new(.5)
    for k, (p, c) in enumerate(zip(s, colors)):
        e.elements[k].position = float(p)
    for k, c in enumerate(colors):
        e.elements[k].color = (*mat.rgb(c), 1)
    n.t.links.new(f, node.inputs[0])
    return node.outputs[0]


@kind
def m_striped(name, c="#8c2a24,#d9c48c", w="3,1", base="silk", across=0, wave=0.0, quilt=0.0, **kw):
    """stripes along the garment (across=1: round it); w: widths in cm; wave: uneven, ikat-like edges; quilt: wadded, seams every so many cm"""
    n = mat.Net(name)
    x, y, _ = xyz(n, n.uv(1.0))
    a = y if across else x
    if wave:
        a = n.math("ADD", a, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(3.0, 3, .6, vec=n.uv((9, 1.2) if not across else (1.2, 9))), .5), wave * CM * 4))
    return woven(n, bars(n, a, c.split(","), [float(v) for v in str(w).split(",")]), base, quilt=quilt, **{k: v for k, v in kw.items() if k in ("wear", "dirt", "seed", "rough")})


@kind
def m_wadded(name, c="#4a2c44", gap=2.6, base="cotton", **kw):
    """quilted cotton coat with long parallel seams"""
    n = mat.Net(name)
    return woven(n, n.mix(0.0, mat.rgb(c), (0, 0, 0)), base, quilt=gap, **{k: v for k, v in kw.items() if k in ("wear", "dirt", "seed", "rough")})


def xyz(n, v):
    s = n.t.nodes.new("ShaderNodeSeparateXYZ")
    n.t.links.new(v, s.inputs[0])
    return s.outputs[0], s.outputs[1], s.outputs[2]


@kind
def m_fleece(name, c="#d8ccb0", size=1.0, dirt=.3, seed=0, **kw):
    """curly lambskin"""
    n = mat.Net(name)
    k = mat.rgb(c)
    v = n.voronoi(9 / size, n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest(), i1=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(), Scale=6, Detail=2)), "SMOOTH_F1")
    h = n.math("SINE", n.math("MULTIPLY", v, 26))
    col = n.mix(n.ramp(v, .05, .55), mat.shade(k, 1.15), mat.shade(k, .55))
    col = n.mix(n.math("MULTIPLY", n.ramp(h, -.2, -1), .4), col, mat.shade(k, .4))
    col = mat.grime(n, col, dirt, seed)
    return n.finish(col, .95, 0, n.bump(n.math("ADD", n.math("MULTIPLY", v, -2.2), n.math("MULTIPLY", h, .25)), .9, .06), Sheen_Weight=.4, Specular_IOR_Level=.2)


@kind
def m_pelt(name, c="#8a7458", spots=None, back=None, seed=0, dirt=.15, size=1.0, **kw):
    """short fur lying flat; spots: colour of leopard rosettes; back: darker colour along the spine"""
    n = mat.Net(name)
    k = mat.rgb(c)
    x, y, z = xyz(n, n.rest())
    col = n.mix(n.ramp(n.noise(1.2, 4, .6, seed=seed), .3, .7), mat.shade(k, .75), mat.shade(k, 1.2))
    if back:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", y), .9, .1), .75), col, mat.rgb(back))
    if spots:
        q = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest(), i1=n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(), Scale=5, Detail=2), Scale=.10))
        v = n.voronoi(3.4 / size, q, "F1", rand=.75)
        r = n.math("MULTIPLY", n.ramp(v, .13, .20), n.ramp(v, .40, .31))
        r = n.math("MULTIPLY", r, n.ramp(n.noise(5, 2, .5, seed=seed + 4), .36, .46))
        col = n.mix(n.math("MULTIPLY", n.ramp(v, .22, .1), .45), col, mat.shade(k, .55))
        col = n.mix(r, col, mat.rgb(spots))
    hair = n.noise(16, 4, .7, vec=n.rest((3, 3, .5), seed))
    col = n.mix(n.math("MULTIPLY", n.ramp(hair, .35, .7), .35), col, mat.shade(k, .4))
    col = mat.grime(n, col, dirt, seed)
    return n.finish(col, .8, 0, n.bump(hair, .6, .05), Sheen_Weight=.5, Sheen_Roughness=.4, Specular_IOR_Level=.25)


# ================================================================ hair and fur
def hairs(P, D, L, N, W=None, w=.3, seg=2, fall=.15, curl=0.0, mt="hair #3a281c", seed=0, tint=.18, taper=.15):
    """many flat hairs: roots P, directions D, lengths L (cm), N out of the surface, W weights of the roots"""
    r = RNG(seed)
    n = len(P)
    L = np.broadcast_to(np.asarray(L, float), (n,)) * CM
    s = np.linspace(0, 1, seg + 1)
    D = unit(D)
    S = unit(np.cross(D, unit(N + r.normal(0, .5, (n, 3)))) + 1e-7)
    a = r.uniform(0, 6.28, (n, 1))
    Q = P[:, None] + D[:, None] * (L[:, None] * s)[..., None] - UP * (fall * L[:, None] * s ** 2)[..., None]
    if curl:
        Q = Q + (S[:, None] * np.sin(a + s * 5)[..., None] + N[:, None] * np.cos(a + s * 5)[..., None]) * (curl * L[:, None] * s)[..., None]
    hw = (w * CM / 2 * (1 - (1 - taper) * s ** 1.5))[None, :, None] * r.uniform(.7, 1.3, (n, 1, 1))
    V = np.stack([Q - S[:, None] * hw, Q + S[:, None] * hw], 2).reshape(-1, 3)
    i = (np.arange(n)[:, None] * (seg + 1) + np.arange(seg)[None]) * 2
    F = np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4)
    p = Part(V, F, mat=mt)
    b = r.normal(0, tint, (n, 1)).clip(-.4, .4) + (.25 * s[None] - .18)
    p.at["tint"] = np.repeat(np.repeat(b.reshape(-1), 2)[:, None], 3, 1)
    if W is not None:
        p.w = {k: np.repeat(np.asarray(x), (seg + 1) * 2) for k, x in W.items()}
    return p


def fur(o, c, length=3.0, n=7000, color="#d8ccb0", where=None, flow=(0, 0, -1), lift=.6, w=.45, curl=.25, label=None, seed=0, seg=2, inside=False):
    """hair on a finished garment or any weighted Part. where(base places) -> 0..1 how dense; curl .3 = lamb, 0 = wolf; inside: on its inner face"""
    p, t = (c.part, c.thick) if isinstance(c, Cloth) else (c, 0)
    r = RNG(seed + 11)
    tr, own = p.tris()
    tri = p.lv[tr]
    A, B, C = (p.v[tri[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(B - A, C - A), axis=1)
    base = p.at.get("base", p.v)
    if where is not None:
        area = area * np.clip(where(base[tri].mean(1)), 0, 1)
    if area.sum() <= 0:
        return None
    s = np.cumsum(area)
    i = np.searchsorted(s, r.random(n) * s[-1]).clip(0, len(tri) - 1)
    u, v = r.random((2, n))
    m = u + v > 1
    u, v = np.where(m, 1 - u, u), np.where(m, 1 - v, v)
    k = np.stack([1 - u - v, u, v], 1)
    mix = lambda X: (X[tri[i]] * (k[..., None] if X.ndim > 1 else k)).sum(1)
    P, N = mix(p.v), unit(mix(p.normals()))
    W = {b: mix(x) for b, x in p.w.items()}
    f = np.broadcast_to(np.asarray(flow, float), P.shape)
    f = unit(f - N * (f * N).sum(1, keepdims=True) + 1e-6)
    if inside:
        N, t = -N, 0
    D = f * (1 - lift) + N * lift + r.normal(0, .28, (n, 3))
    q = hairs(P + N * t * .7, D, length * r.uniform(.6, 1.2, n), N, W, w, seg, .2, curl, "hair %s rough=.7" % color, seed)
    o.layer(q, label or "fur", None, False, grow=False)
    return q


def fur_edge(o, c, edge, color="#d8ccb0", width=3.0, length=2.2, thick=1.1, side=None, which=None, curl=.3, n=9, above=None, below=None, label=None, seed=0):
    """a fur border rolled round a cut edge of c: neck hem cuff front armhole vent0 ...; the fleece of a sheepskin coat that shows at the edges. n: hairs per cm"""
    out = []
    for B, N, closed in edges(c, edge, side, which, above, below):
        for _ in range(4):
            B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
        T = np.roll(B, -1, 0) - np.roll(B, 1, 0) if closed else np.gradient(B, axis=0)
        I = unit(np.cross(o._shell_normals(c, B), T))
        P0, n0 = c.at(B, 0)
        P1, n1 = c.at(B + I * width * CM, 0)
        J = unit(P1 - P0)
        sg = np.arange(len(B)) * .1
        rows = []
        for x, h in ((1.0, .0), (.85, .75), (.5, 1.0), (.1, .95), (-.22, .55), (-.30, .1), (-.15, -.45), (.25, -.6), (.6, -.35)):
            k = 1 + .22 * wob(sg * 9 + x * 3, seed + int(x * 10)) + .12 * wob(sg * 23 + x * 7, seed + 3)
            rows.append(P0 + J * (width * x * CM) + unit(n0 + (n1 - n0) * max(x, 0)) * ((c.thick if h > 0 else 0) + thick * h * CM * k)[:, None])
        g = grid(np.stack(rows, 1), mat=stuff("fleece " + color), wrap_rows=closed)
        nn = np.repeat(n0, 9, 0).reshape(-1, 9, 3)
        g = g if (g.normals().reshape(-1, 9, 3)[:, 2] * nn[:, 2]).sum() > 0 else g.flip()
        g.w = o._from(c, g.v)
        o.layer(g, label or c.label + "_fur", None, False, grow=False)
        out.append(g)
        if n:
            L = np.linalg.norm(np.diff(P0, axis=0), axis=1).sum() / CM
            fur(o, g, length, int(L * n), color, lift=.75, w=.40, curl=curl, label=label or c.label + "_fur", seed=seed)
    return out


# ================================================================ trims
def edges(c, edge, side=None, which=None, above=None, below=None, n=.1, least=.5):
    """runs of a cut edge as places on the shell: [(points, normals, closed)]. which: the over or under edge of a crossing front; above, below: only that part"""
    out = []
    for B, N, closed in c.edges(edge, side, n=n, base=True, least=least):
        m = np.ones(len(B), bool)
        if which and hasattr(c, "over"):
            d = B[:, 1] - c.over(B[:, 2])
            m &= d > 0 if which == "over" else d <= 0
        if above is not None:
            m &= B[:, 2] > Z(above)
        if below is not None:
            m &= B[:, 2] < Z(below)
        if m.all():
            out.append((B, N, closed))
            continue
        k = np.argmin(m) if closed else 0
        B, N, m = np.roll(B, -k, 0), np.roll(N, -k, 0), np.roll(m, -k)
        e = np.nonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))[0].reshape(-1, 2)
        out += [(B[a:b], N[a:b], False) for a, b in e if b - a > 6]
    return out


def trim(o, c, edge, mt="gold", width=1.2, side=None, which=None, above=None, below=None, **kw):
    """binding, braid or a facing along an edge: o.trim with the choices of edges()"""
    if which is None and above is None and below is None:
        return o.trim(c, edge, stuff(mt), width, side, **kw)
    found = edges(c, edge, side, which, above, below)
    c.edges = lambda *a, **k: found
    try:
        return o.trim(c, edge, stuff(mt), width, None, **kw)
    finally:
        del c.edges


def around(P, n=10, closed=False):
    return path(np.asarray(P, float), max(6, len(P) * n), closed)


def spiral(r=1.0, turns=1.4, start=0.0, hand=1, at=(0, 0), n=26, inner=.12):
    a = np.linspace(0, turns * 2 * np.pi, n)
    q = r * (1 - (1 - inner) * a / a[-1])
    return np.stack([at[0] + q * np.cos(start + hand * a), at[1] + q * np.sin(start + hand * a)], 1)


def motif(name):
    """line drawings for braid and embroidery, about 1 high, middle at (0, 0): horn (Kazakh ram's horns), boteh (almond), scroll, knot (trefoil of braid), sun, leaf, tulip, wave"""
    m = lambda q: np.asarray(q, float)
    both = lambda q: [m(q), m(q) * (-1, 1)]
    if name == "horn":
        return both(np.concatenate([[(0, -.5), (.02, -.15), (.10, .12)], spiral(.24, 1.25, np.pi * .95, -1, (.34, .14))])) + both(np.concatenate([[(.0, -.32), (.12, -.42)], spiral(.13, 1.1, np.pi * 1.0, 1, (.30, -.36), 18)]))
    if name == "boteh":
        a = np.linspace(0, 2 * np.pi, 40)
        q = np.stack([.26 * np.sin(a) * (1 - .25 * np.cos(a)), -.12 - .34 * np.cos(a)], 1)
        q[:, 0] += np.clip(q[:, 1] + .05, 0, 1) ** 1.6 * 1.1
        return [q, q * .55 + (-.01, -.08), q * .22 + (0, -.13)]
    if name == "scroll":
        return [m(np.concatenate([spiral(.22, 1.3, np.pi, 1, (.22, .28))[::-1], [(-.02, .05), (.02, -.05)], spiral(.22, 1.3, 0, 1, (-.22, -.28))]))]
    if name == "knot":
        a = np.linspace(0, 2 * np.pi, 60)
        return [np.stack([(.30 + .2 * np.cos(3 * a)) * np.sin(a) * 1.0, (.30 + .2 * np.cos(3 * a)) * np.cos(a)], 1)]
    if name == "sun":
        a = np.linspace(0, 2 * np.pi, 73)
        return [np.stack([(.38 + .10 * np.abs(np.sin(a * 6))) * np.cos(a), (.38 + .10 * np.abs(np.sin(a * 6))) * np.sin(a)], 1), spiral(.24, 1, inner=.98), spiral(.10, 1, inner=.95)]
    if name == "leaf":
        t = np.linspace(0, 1, 16)
        q = np.stack([.2 * np.sin(np.pi * t) ** .8, t - .5], 1)
        return both(q) + [m([(0, -.5), (0, .3)])]
    if name == "tulip":
        return both(around([(0, -.5), (.02, -.2), (.22, .05), (.20, .35), (.10, .5), (.08, .2), (0, .42)], 4)) + both(around([(0, -.35), (.2, -.3), (.32, -.05)], 5))
    if name == "wave":
        x = np.linspace(-.5, .5, 30)
        return [np.stack([x, .12 * np.sin(x * 4 * np.pi)], 1)]
    raise KeyError("no motif '%s': horn boteh scroll knot sun leaf tulip wave" % name)


def places(o, c, u, v, on="front", at=(0, 9)):
    """cm to the side (u) and up (v) from the middle of a drawing -> places on the shell. on: front, back (at = (cm to the left, height)), arm or leg (at = (share of the way, degrees)) with side 1 / -1 as "arm1", "arm-1" """
    if on in ("front", "back"):
        return o.front(c, (at[0] + u) * CM, Z(at[1]) + v * CM, on == "back")
    side = -1 if on.endswith("-1") else 1
    if on.startswith("arm"):
        return o.on_arm(c, at[0] - v / 60, at[1] + np.degrees(u * CM / .62), side)
    A = o.leg_axis()
    q, _ = o.ring_out(A, [at[0]], [at[1]], side)
    P, _ = c.at(q.reshape(-1, 3))
    s, a, r = o.limb_place(P, "leg")
    out = []
    for x, y in zip(np.ravel(u), np.ravel(v)):                  # legs: rays from the axis
        k, _ = o.ring_out(A, [at[0] - y / 80], [at[1] + np.degrees(x * CM / max(r[0], .3))], side)
        out.append(k[0, 0])
    tree = c._tree()[0]
    T, _ = np.array(out), 0
    near = garment.BVHTree.FromPolygons(c.part.v.tolist(), [f.tolist() for f in c.part.faces()]) if getattr(c, "_drape", None) is None else c._drape
    c._drape = near
    F = c.part.faces()
    B = c.part.at["base"]
    return np.array([B[F[near.find_nearest(q)[2]]].mean(0) for q in T])


def embroider(o, c, what="scroll", at=(0, 9), size=10, mt="gold", width=.5, on="front", both=True, turn=0, thick=.10, label=None):
    """a motif (name, or a list of lines (n, 2) about 1 high) in braid or thread on a garment. size: cm; both: mirrored on the other side"""
    lines = motif(what) if isinstance(what, str) else what
    a = np.radians(turn)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for s in ((1, -1) if both else (1,)):
        for l in lines:
            q = np.asarray(l) @ R.T * size * (s, 1)
            if on in ("front", "back"):
                B = places(o, c, q[:, 0], q[:, 1], on, (at[0] * s, at[1]))
            else:
                B = places(o, c, q[:, 0] * s, q[:, 1], on + ("-1" if s < 0 else "1"), at)
            o.lace(c, B, stuff(mt), width, thick, label=label or c.label + "_embroidery")


def braid_fronts(o, c, mt="gold", z=("chest", "waist"), y=(9, 7), size=9, motifs=("scroll",), width=.55, back=True, sleeves=True, edge=1.0):
    """the braided fronts, back and sleeves of a cebken, salta or yelek"""
    z0, z1 = Z(z[0]), Z(z[1])
    n = max(1, int(round((z0 - z1) / (size * CM * 1.08))))
    for i in range(n):
        t = (i + .5) / n
        embroider(o, c, motifs[i % len(motifs)], (y[0] + (y[1] - y[0]) * t, z0 + (z1 - z0) * t), size, mt, width)
    if back:
        embroider(o, c, motifs[0], (6.5, 9.4), size * 1.3, mt, width, "back")
        embroider(o, c, "knot", (0, 8.75), size * 1.1, mt, width, "back", both=False)
    if sleeves and "cuff" in c.cuts:
        embroider(o, c, "knot", (.86, 90), size * .8, mt, width, "arm")
        embroider(o, c, motifs[0], (.55, 180), size, mt, width, "arm")
    if edge:
        for e in ("front", "neck", "hem", "cuff", "armhole"):
            if e in c.cuts:
                o.trim(c, e, stuff(mt), edge, inset=.2)


def closures(o, c, n=8, z=("neck", "waist"), width=5, mt="silk #caa24a", button="gold", kind="loops", r=.28, br=.8):
    """how a front is held: loops (short braids with a knot button, one side), bars (braid right across), frogs (hussar), knots (buttons only)"""
    z0, z1 = Z(z[0]) - .12, Z(z[1]) + .1
    if kind in ("frogs", "bars"):
        return o.frogs(c, n, z, (width, width * .8), r, stuff(mt), button, loops=kind == "frogs", br=br, double=kind == "frogs")
    zz = np.linspace(z0, z1, n)
    y0 = c.over(zz) if hasattr(c, "over") else 0 * zz
    if kind == "loops":
        for h, y in zip(zz, y0):
            for d in (.35, -.35):
                u = np.linspace(-width * .55, width, 12)
                o.lace(c, o.front(c, y + u * CM, h + (d + .12 * np.cos(u)) * CM), stuff(mt), r * 1.8, r * 1.1, label=c.label + "_loops")
    return o.buttons(c, o.front(c, y0 - .3 * CM, zz), stuff(button), br, lift=.2, kind="knot")


# ================================================================ under the coat
def undershirt(o, mt="linen #e6dfcc", low="rib", high=10.88, label="shirt"):
    """a thin shirt that only shows in the neck opening of what is worn over it (no simulation)"""
    return ready(o).tight(label, stuff(mt), "trunk", z=(low, high), thick=.2, lift=.12)


def sleeves(o, mt="silk #8a2f58", t=(.2, .97), folds=.8, label="sleeves", cuff=None, buttons=0, button="silver"):
    """close sleeves that show below short, open or hanging sleeves (no simulation)"""
    c = ready(o).tight(label, stuff(mt), "arm", t=t, thick=.25, lift=.35, sag=folds)
    if cuff:
        o.trim(c, "ends", stuff(cuff), 1.6, inset=.1)
    if buttons:
        for sd in (1, -1):
            o.buttons(c, o.on_arm(c, np.linspace(t[1] - .16, t[1] - .02, buttons), 150, sd), button, .5, kind="knot")
    return c


def shirt(o, mt="linen #e2dac6", neck=(7.6, 12), sleeve="wide", hem="hip", label="shirt", collar=0, **kw):
    """the collarless shirt of every man between Bosnia and Bengal; sleeve wide, long, short, None"""
    a = dict(wide=(.93, (4.5, 7, 8)), long=(.97, (3, 3.5, 2)), short=(.45, (3.5, 5, 6)))
    sl, arm = a[sleeve] if sleeve else (None, (3, 3, 3))
    c = robe(o, label, mt, hem, "pull", belt="waist", neck=neck, sleeve=sl, arm=arm, full=(1.14, 1.22, 1.14), slack=(1.03, 1.04), flare=3, **kw)
    o.trim(c, "neck", stuff(mt), 1.0, inset=0)
    if collar:
        o.collar(c, collar)
    return c


# ================================================================ sashes and what sticks in them
def tuck_in(o, what="yatagan", at=12, z=8.05, lean=35, up=12, lift=0.0, flip=False, label="arms", **kw):
    """a weapon behind the sash (call it before sash()): a name of blade.py (with scabbard) or firearm.py, or a Part in hand space (grip at the origin, along +X).
    at: angle on the body, lean: degrees the hilt leans to the man's right, up: cm of the grip above the height z"""
    if isinstance(what, str):
        from . import blade, firearm
        if "pistol" in what or what in ("revolver", "webley", "nagant", "mauser c96"):
            p = firearm.make(what, **kw)
        else:
            p = blade.make(what, **{**dict(scabbard=True), **kw}) if what in blade.SWORDS else blade.make(what, **kw)
    else:
        p = what
    p = Part.copy(p)
    p.v = p.v @ np.array([[0, 0, -1.0], [1, 0, 0], [0, -1, 0]]) if not flip else p.v @ np.array([[0, 0, -1.0], [-1, 0, 0], [0, 1, 0]])
    p = p.move(0, 0, up * CM)
    m = np.abs(p.v[:, 2]) < 6 * CM
    p = p.move(-(p.v[m, 0].min() if m.any() else p.v[:, 0].min()), 0, 0)
    return ready(o).put(p, at, z, turn=lean, lift=.3 + lift, upright=.7, label=label, grow=True)[0]


ARMS = dict(yatagan=dict(at=8, lean=38), khanjar=dict(at=20, lean=25), jambiya=dict(at=4, lean=8, up=8), kindjal=dict(at=10, lean=42, up=11), pesh_kabz=dict(at=14, lean=30), khyber=dict(at=16, lean=34, up=13), choora=dict(at=14, lean=30))


def sash(o, mt="silk #b8862e", z="waist", height=14, bulk=1.4, tilt=1.0, folds=7, arms=(), ends=0, at=62, end_width=9, fringe=0, fringe_mat=None, second=None, label="sash", seed=0):
    """kuşak, shal, kamarband: a long cloth wound round the waist. arms = names, or (name, dict(at, lean, up ...)): stuck behind it; ends: cm of the hanging ends, knotted at angle at;
    second = material of a narrower cloth wound over it"""
    ready(o)
    seen = 0
    for a in arms:
        n, k = (a, {}) if not isinstance(a, tuple) else a
        d = dict(ARMS.get(n, {})) if isinstance(n, str) else {}
        if isinstance(n, str) and "pistol" in n:
            d = dict(at=-16 - 17 * seen, lean=-32 - 6 * seen, up=9, flip=True)
            seen += 1
        tuck_in(o, n, **{**d, **k})
    m = stuff(mt)
    g = o.sash(z, height, m, folds, bulk, tilt, seed=seed, label=label)
    if second:
        o.sash(Z(z) - .1, height * .45, stuff(second), 3, bulk * .7, tilt + 1.5, seed=seed + 5, label=label)
    if ends:
        o.knot(at, Z(z) - .05, 6.5 if bulk > 1 else 5, m, label=label, turn=20)
        for i, (l, w) in enumerate(((ends, end_width), (ends * .8, end_width * .85))):
            o.hang(at + 5 - 12 * i, Z(z) - .15, l, w, m, folds=3, fringe=fringe, fringe_mat=fringe_mat and stuff(fringe_mat), sway=3 - 5 * i, seed=seed + i, label=label, lift=.4 + .5 * i)
    return g


def silahlik(o, mt="leather #5a2616", z=7.95, height=17, arms=("yatagan", "ottoman pistol", "ottoman pistol"), trim_="leather #c9a25a", leaves=3, label="silahlik"):
    """the leather weapon belt of irregulars, zeybeks and Albanians: leaves over each other in front, full of weapons"""
    ready(o)
    m = stuff(mt)
    o.belt(z, height * .55, m, tilt=1, thick=.35, label=label)
    n = len(arms)
    k = 0
    for i in range(leaves):
        while k < n and k < (i + 1) * n / leaves:
            a, kw = (arms[k], {}) if not isinstance(arms[k], tuple) else arms[k]
            d = dict(ARMS.get(a, {})) if isinstance(a, str) else {}
            if isinstance(a, str) and "pistol" in a:
                d = dict(at=-8 - 22 * k, lean=-26 - 8 * k, up=9, flip=True)
            tuck_in(o, a, **{**d, **kw})
            k += 1
        w = height * (1 - .2 * i)
        a = np.linspace(-64 + 6 * i, 64 - 6 * i, 40)
        h = Z(z) - (height - w) * .5 * CM - .10 * np.cos(np.radians(a * 1.3))
        P = o.spot(a, h)[0]
        tp = [(0, .55), (.18, .92), (.5, 1), (.82, .92), (1, .55)]
        p, Q, N = o.lay(P, w, m, thick=.3, lift=.25, taper=tp, label=label, crown=.2)
        S = unit(np.cross(N, np.gradient(Q, axis=0)))
        up = S if S[:, 2].mean() > 0 else -S
        half = np.interp(np.linspace(0, 1, len(Q)), *zip(*tp)) * w * CM / 2
        o.lay(Q + up * (half - .7 * CM)[:, None], .9, stuff(trim_), thick=.14, lift=.05, label=label)
    return o


# ================================================================ Ottoman
def neckband(o, c, mt=None, height=0, width=1.0):
    """finishes the neck: a narrow binding, or a small standing collar"""
    if height:
        return o.collar(c, height, mat=mt and stuff(mt), lean=.10)
    return o.trim(c, "neck", stuff(mt or c.part.mats[0]), width, inset=0)


KAFTAN = dict(long=(.97, (2.6, 3, 1.8)), elbow=(.50, (3, 4.5, 5)), short=(.34, (3, 5, 6)), wide=(.92, (4, 6, 9)))


def kaftan(o, mt="broadcloth #a02a22", lining="cotton #c9b27a", hem="calf", sleeve="long", under=None, front="centre", tuck=False, collar=0, edge=None, n=0, clasp="silk #d9b45a", button="gold", bars=6, kind="loops", hanging=None, shirt="linen #e6dfcc", label="kaftan", **kw):
    """Ottoman kaftan or dolama, Safavid tunic: fitted above, wide skirts, held by a sash. sleeve: long elbow short wide; under: close sleeves of another cloth below it; front: centre, or cross (left over right);
    tuck: skirts taken up into the sash at the sides (True or dict, see robe); n clasps down the chest, bars cm wide; edge: binding; hanging: material of long empty sleeves down the back"""
    ready(o)
    if shirt:
        undershirt(o, shirt)
    if under:
        sleeves(o, under)
    sl, arm = KAFTAN[sleeve]
    kw = {**dict(flare=15, part=3 if tuck else 4), **kw}
    c = robe(o, label, mt, hem, front, sleeve=sl, arm=arm, tuck=tuck, lining=lining, **kw)
    neckband(o, c, edge, collar)
    if edge:
        for e in ("hem", "cuff"):
            o.trim(c, e, stuff(edge), 1.2, inset=0)
        trim(o, c, "front", edge, 1.1, which="over", inset=0)
    if n:
        closures(o, c, n, ("neck", "waist"), bars, clasp, button, kind)
    if hanging:
        false_sleeves(o, hanging, lining=lining)
    return c


def entari(o, mt="striped #b8a06a,#7a2a2a,#d8c89a w=1.6,.5,.7", hem="shin", collar=2.5, vents=((90, "thigh", 1.5), (-90, "thigh", 1.5)), label="entari", **kw):
    """long narrow gown of striped cloth, crossing in front, open at the sides"""
    kw = {**dict(flare=6, full=(1.05, 1.1, 1.12), shirt="linen #e6dfcc", lining="cotton #d8ceb4", vents=vents), **kw}
    return kaftan(o, mt, hem=hem, front="cross", collar=collar, label=label, **kw)


def cebken(o, mt="broadcloth #5a1a1e", braid="gold", sleeve="long", hem=8.2, gap=4.5, rounded=7, lining="silk #8a3a2a", motifs=("scroll", "leaf"), size=8, width=.5, collar=0, label="cebken", fur_=None, **kw):
    """short open jacket of irregulars, zeybeks, sailors (cepken, salta, fermele). sleeve: long, open (slit along the inside), hanging (empty, down the back), None;
    braid: material of the arabesques, None for plain; rounded: cm the fronts are cut away below"""
    h = Z(hem)
    fr = [(11, gap * .5), ("chest", gap), ("rib", gap + .5), (h + .4, gap + 1 + rounded * .3), (h, gap + 1 + rounded)]
    sl = dict(long=(.95, None), open=(.95, (.42, -70, 4.5))).get(sleeve, (None, None))
    kw = {**dict(ease=dict(chest=1.8, rib=2.2, waist=2.5), straight=.35, flare=0, full=(1.03, 1.06, 1.02), slack=(1.0, 1.03), arm=(2.4, 2.6, 2.4 if sleeve == "long" else 3.5), wrinkles=.6), **kw}
    c = robe(o, label, mt, hem, fr, belt=None, sleeve=sl[0], sleeve_slit=sl[1], lining=lining, back=14, **kw)
    if braid:
        braid_fronts(o, c, braid, ("chest", h + .35), (gap + 5.5, gap + 7), size, motifs, width, sleeves=sleeve == "long")
        if sleeve == "open":
            o.trim(c, "slit", stuff(braid), .9, inset=.2)
    if collar:
        o.collar(c, collar)
    if sleeve == "hanging":
        false_sleeves(o, mt, length=52, width=12, lining=lining, at=112, edge=braid)
    if fur_:
        for e in ("front", "neck", "armhole"):
            fur_edge(o, c, e, fur_, 2.2, 1.8, .8)
    return c


def yelek(o, mt="velvet #3a1a24", braid="gold", hem=7.7, gap=1.5, cross=False, n=10, motifs=("scroll",), size=7, width=.4, button="gold", label="yelek", lining="cotton #8a6a4a", **kw):
    """waistcoat: open by gap cm, closed with n small buttons (gap 0), or crossing (cross=True)"""
    front = "cross" if cross else "centre" if not gap else [(11, 3.5), ("chest", gap), ("waist", gap), (hem, gap + 2)]
    lap = [(10.9, 2.5), (10.2, 0), ("chest", -5), ("rib", -8), (hem, -9)]
    kw = {**dict(ease=dict(chest=1.2, rib=1.1, waist=1.0, hip=1.8), straight=.1, flare=0, full=(1.02, 1, 1.02), slack=(1.0, 1), wrinkles=.6), **kw}
    c = robe(o, label, mt, hem, front, lap=lap, belt=None, sleeve=None, lining=lining, until=hem, part=0, **kw)
    if braid:
        if cross:
            trim(o, c, "front", braid, 1.6, which="over", inset=.2)
            for e in ("neck", "armhole", "hem"):
                o.trim(c, e, stuff(braid), .9, inset=.2)
        else:
            braid_fronts(o, c, braid, ("chest", Z(hem) + .25), (gap + 6, gap + 6), size, motifs, width, sleeves=False, edge=.9)
    if n and not gap and not cross:
        closures(o, c, n, ("neck", Z(hem) + .1), 0, button=button, kind="knots", br=.55)
    return c


def false_sleeves(o, mt="broadcloth #a02a22", length=70, width=12, at=140, top=10.1, lining=None, edge=None, thick=2.0, sway=0.0, label="false_sleeves", seed=0):
    """long empty sleeves hanging from the shoulders, down the back (at 140) or beside the arms (at 105)"""
    ready(o)
    n, m = max(16, int(length / 1.6)), 26
    t = np.linspace(0, 1, n)
    out = []
    for s in (1, -1):
        z = top - t * length * CM
        a = (at + sway * t) * s
        P, N = o.spot(np.broadcast_to(a, z.shape), np.minimum(z, 9.6))
        k = np.clip((z - 9.6) / .5, 0, 1)[:, None]
        sh, _, _ = o.env.near([[-.25 if at > 120 else 0, s * 1.75, 10.6]])
        P = P * (1 - k) + (P * .35 + sh * .65) * k
        P[:, 2] = np.where(k[:, 0] > 0, z, P[:, 2])
        N = unit(N * (1, 1, .15))
        r = np.linalg.norm(P[:, :2] - (.1, 0), axis=1)          # falls straight, away from the hollow of the back
        r = np.maximum.accumulate(r - np.arange(n) * .012) + np.arange(n) * .012
        P[:, :2] = np.array([.1, 0]) + unit(P[:, :2] - (.1, 0)) * r[:, None]
        for _ in range(6):
            P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
            N[1:-1] = N[1:-1] * .5 + (N[:-2] + N[2:]) * .25
        S = unit(np.cross(N, UP))
        b = np.linspace(0, 2 * np.pi, m, endpoint=False)
        w = width * CM * .5 * np.interp(t, [0, .06, .2, 1], [.55, .95, 1, .74]) * (1 + .06 * wob(t * 9, seed + s))
        th = thick * CM * .5 * np.interp(t, [0, .1, 1], [.5, 1, 1.15])
        f = 1 + .22 * np.sin(b[None] * 3 + 2.5 * wob(t * 3, seed + 2 + s)[:, None]) + .14 * wob(t[:, None] * 22 + b[None] * 2, seed + 7)
        mid = P + N * (th + c_thick(o) * .3 + .25 * CM)[:, None] + S * (.8 * CM * wob(t * 5, seed + 3 * s))[:, None]
        V = mid[:, None] + S[:, None] * (w[:, None] * np.cos(b))[..., None] + N[:, None] * (th[:, None] * f * np.sin(b))[..., None]
        g = grid(V, wrap=True, mat=stuff(mt))
        g = g if (g.normals() * (g.v - np.repeat(mid, m, 0))).sum() > 0 else g.flip()
        g.at["base"] = g.v.copy()
        q = lined(g, .25 * CM, lining and stuff(lining), 5)
        q = o.weights(q, smooth=6)
        q = steady(q)
        o.layer(q, label, None, False, grow=False)
        if edge:
            e = V[-2]
            o.layer(steady(o.weights(tube(np.concatenate([e, e[:1]]) - UP * .0, .35 * CM, 8, stuff(edge), closed=False), smooth=2)), label, None, False, grow=False)
        out.append(q)
    return out


def c_thick(o):
    return .3 * CM


def steady(p, legs=.5):
    """things that hang from the shoulders: the arms do not move them, the legs only partly"""
    z = p.v[:, 2]
    for b in [b for b in p.w if b[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Twist" in b and "Leg" not in b or "Finger" in b]:
        x = p.w.pop(b)
        k = step(z, 8.6, 9.8)
        p.w["Ribcage"] = p.w.get("Ribcage", 0) + x * k
        p.w["Spine1"] = p.w.get("Spine1", 0) + x * (1 - k)
    for b in [b for b in p.w if b[1:] in ("Leg", "Shin", "Foot", "Toe1", "LegTwist01")]:
        x = p.w[b] * (1 - legs)
        p.w[b] = p.w[b] - x
        p.w["Pelvis"] = p.w.get("Pelvis", 0) + x
    return p



# ================================================================ small tools
def kit(name):
    """a sibling module, loaded when it is needed"""
    return importlib.import_module("." + name, __package__)


def pat(name, *a, **kw):
    """patterned cloth of textile.py as a material text: pat("ikat_blue"), pat("ottoman", colors=[...])"""
    return kit("textile").cloth(name, *a, **kw)


def hexof(mt, other="#23201e"):
    return next((w for w in str(mt).split() if w[0] == "#" and "," not in w), other)


@contextlib.contextmanager
def like(o, fabric):
    """inside this block every cloth hangs like this fabric, whatever its material (for o.cape, o.mantle, o.poncho)"""
    o._fabric = lambda *a, **k: fabric
    try:
        yield
    finally:
        del o._fabric


def cloak(o, label, mt, fabric=None, **kw):
    with like(o, fabric or fab(mt, "wool")):
        return o.cape(label, stuff(mt), **kw)


def seams(o, c, sides=True, arms=.17, back=False, w=.34, thick=.07):
    """ridges of the side seams, the sleeve seams (share of the arm) and the middle of the back of a long garment"""
    B = c.part.at["base"]
    B = B[~o.is_arm(B)]
    m = c.part.mats[0]
    lo = B[:, 2].min() + .12
    if sides:
        zz = np.arange(lo, 9.2, .3)
        for s in (1, -1):
            P = []
            for z in zz:
                q = B[np.abs(B[:, 2] - z) < .12]
                if len(q):
                    P.append(q[(q[:, 1] * s).argmax()])
            if len(P) > 4:
                P = np.array(P)
                for _ in range(3):
                    P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
                o.lace(c, P, m, w, thick, 0, label=c.label + "_seams")
    if arms and "cuff" in c.cuts:
        for s in (1, -1):
            o.lace(c, o.on_arm(c, np.full(26, arms), np.linspace(-70, 230, 26), s), m, w, thick, 0, label=c.label + "_seams")
    if back:
        z = np.linspace(10.7, lo, 30)
        o.lace(c, o.front(c, 0 * z, z, True), m, w, thick, 0, label=c.label + "_seams")


def boss(r=1.0, mt="silver", stone=None):
    """round plaque or button, back on x = 0"""
    p = lathe([(r, 0), (r * 1.04, .16 * r), (r * .86, .30 * r), (r * .8, .22 * r), (r * .5, .42 * r), (0, .52 * r)], 16, mt)
    if stone:
        p = p + ball(r * .42, stone, 10).move(0, 0, .42 * r)
    return p.rot("y", 90).scale(CM)


def ribbons(o, at, mt="silk #d9b45a", length=11, width=1.3, label="ties", seed=0):
    """a tied pair of cloth ribbons at (angle, height)"""
    a, z = at
    o.knot(a, z, 1.7, stuff(mt), label=label, seed=seed)
    for i, s in enumerate((-1, 1)):
        o.hang(a + s * 2.5, z - .04, length * (1 - .18 * i), width, stuff(mt), folds=1, depth=.25, sway=s * 1.4, label=label, seed=seed + i)


def lines(o, c, edge, mt, at=(2.6, 3.6), width=.45, side=None, which=None, above=None, below=None):
    """rows of stitching or cord running beside an edge, cm from it"""
    for x in at:
        trim(o, c, edge, mt, width, side, which, above, below, inset=x)


def tassel(length=6, mt="silk #8a2a24", head="gold", r=.7):
    """hangs down from the origin, in units, back on x = 0"""
    k = [lathe([(r * .75, -1.6), (r, -1.0), (r * .8, -.2), (.2, 0)], 12, mt)]
    g = RNG(3)
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        q = np.array([[np.cos(a) * r * .7, np.sin(a) * r * .7, -1.5], [np.cos(a) * r * .95, np.sin(a) * r * .95, -1.5 - length * .5], [np.cos(a) * r * g.uniform(.8, 1.4), np.sin(a) * r * g.uniform(.8, 1.4), -1.5 - length * g.uniform(.9, 1.05)]])
        k.append(tube(path(q, 6), .16, 5, mt))
    k.append(ring_(r * 1.02, .22, head).move(0, 0, -1.5))
    return join(k).move(r, 0, 0).scale(CM)


def ring_(R, r, mt, seg=18):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    return tube(np.stack([R * np.cos(a), R * np.sin(a), 0 * a], 1), r, 7, mt, closed=True)


# ================================================================ tight jackets, waistcoats
def mintan(o, mt="broadcloth #9c2620", braid="silk #1d2136", hem=7.55, collar=3.4, n=13, cuff=None, motifs=None, facing=None, button="brass", gap=0, belt="waist", lining="cotton #b9a888", label="jacket", **kw):
    """close jacket with a low collar and a row of small buttons (mintan, dolama of the new army, Kurdish and Albanian jackets). cuff: (cm, material), facing: material of the collar, motifs: braid figures on the breast"""
    kw = {**dict(ease=dict(chest=1.6, rib=1.4, waist=1.0, hip=2), straight=.12, flare=1, full=(1.02, 1.08, 1.03), arm=(2.2, 2.4, 1.6), slack=(1.0, 1.05), wrinkles=.8), **kw}
    c = robe(o, label, mt, hem, [("neck", .05), (hem, .05)] if not gap else [(11, gap), ("chest", gap), (hem, gap + 1)], until=hem, part=0, belt=belt, lining=lining, back=8, **kw)
    if collar:
        o.collar(c, collar, mat=stuff(facing or c.part.mats[0]), lean=.12)
    if braid:
        for e in ("front", "hem", "cuff"):
            o.trim(c, e, stuff(braid), .8, inset=.15)
    if cuff:
        o.cuffs(c, cuff[0], stuff(cuff[1]), out=.35, flare=.2)
    if n:
        closures(o, c, n, ("neck", Z(hem) + (.5 if belt else .15)), 0, button=button, kind="knots", br=.6)
    if motifs:
        braid_fronts(o, c, braid, ("chest", 8.4), (7, 6.5), 7, motifs, .4, sleeves=True, edge=0)
    seams(o, c, sides=False)
    return c


def waskat(o, mt="velvet #2b1f36", braid="gold", gap=4, hem=7.45, motifs=("boteh", "scroll"), size=8, n=0, fringe=False, label="waskat", **kw):
    """Afghan and Pashtun waistcoat, worn open over the long shirt, breast covered with needlework"""
    c = yelek(o, mt, braid, hem, gap, False, n, motifs, size, .38, label=label, **{**dict(ease=dict(chest=1.6, rib=1.8, waist=2.2, hip=3)), **kw})
    if braid:
        lines(o, c, "front", braid, (1.7, 2.6), .35)
        embroider(o, c, "horn", (4.6, 10.15), 5, braid, .35)
    return c


# ================================================================ Persia, Caucasus
def qaba(o, mt="silk #7d2a26", lining="cotton #c9b27a", hem="knee", edge=None, ties="silk #d9b45a", sleeve="long", collar=0, label="qaba", **kw):
    """Persian coat: close above, crossing over to the right side where ribbons hold it, narrow waist, full skirts"""
    kw = {**dict(flare=17, full=(1.03, 1.16, 1.45), lap=[(10.9, 2.0), (10.3, 0), ("chest", -5), ("rib", -9), ("waist", -12), ("hip", -12), (hem, -10)]), **kw}
    c = kaftan(o, mt, lining, hem, sleeve, front="cross", collar=collar, edge=edge, label=label, **kw)
    seams(o, c)
    if ties:
        for i, (a, z) in enumerate(((-34, 9.2), (-50, 8.75))):
            ribbons(o, (a, z), ties, 9, seed=i)
    return c


def sardari(o, mt="broadcloth #2a2826", hem="knee", collar=3.4, n=9, button="brass", edge="silk #17171c", lining="cotton #6a5a48", label="sardari", **kw):
    """Qajar frock of 1870-1920: buttoned to the waist, skirts in deep pleats all round the back"""
    kw = {**dict(ease=dict(chest=2, rib=1.6, waist=1.2, navel=2, hip=4), flare=12, full=(1.02, 1.08, 1.55), arm=(2.4, 2.8, 2.4), belt="waist"), **kw}
    c = robe(o, label, mt, hem, "centre", lining=lining, part=2.5, **kw)
    o.collar(c, collar, mat=c.part.mats[0], lean=.10)
    if edge:
        trim(o, c, "front", edge, .8, which="over", inset=.2)
        o.trim(c, "cuff", stuff(edge), .8, inset=.2)
    closures(o, c, n, ("neck", "waist"), 0, button=button, kind="knots", br=.8)
    seams(o, c, back=True)
    return c


def cherkeska(o, mt="broadcloth #26221f", under="silk #7a2420", lining=None, hem=2.6, gap=5.5, collar=4.2, turned=8, tubes="ivory", n=9, belt="black", dagger="kindjal", braid="silver", flask=False, label="cherkeska", **kw):
    """collarless coat of the Caucasus and the Cossacks, open on the breast over the beshmet (under), wide sleeves turned back, cartridge tubes on both sides, narrow silver belt with the dagger"""
    ready(o)
    b = robe(o, "beshmet", under, 7.0, [("neck", .05), (7.0, .05)], belt="waist", part=0, neck=(6.4, 0), ease=dict(chest=1.0, rib=.8, waist=.6, hip=1), arm=(1.6, 1.8, 1.0), full=(1.0, 1.05, 1.0), sleeve=.985, wrinkles=.6)
    o.collar(b, collar, mat=b.part.mats[0], lean=.12)
    closures(o, b, 8, ("neck", "waist"), 0, button="silk " + hexof(under), kind="knots", br=.5)
    fr = [(11, gap), (10.3, gap), ("chest", gap * .85), ("rib", gap * .45), (8.25, .3), ("waist", .05), ("hip", .6), (hem, 6)]
    kw = {**dict(ease=dict(chest=2, rib=1.6, waist=1.0, navel=1.6, hip=3.5), flare=17, full=(1.02, 1.08, 1.38), arm=(3, 5.5, 7), sleeve=1.0, neck=(8.8, 0), belt="waist"), **kw}
    c = robe(o, label, mt, hem, fr, lining=lining or under, **kw)
    if turned:
        o.cuffs(c, turned, stuff(lining or under), out=.5, flare=1.0)
    if braid:
        trim(o, c, "neck", braid, .7, inset=.15)
        trim(o, c, "front", braid, .7, above=8.2, inset=.15)
    seams(o, c, back=True)
    if dagger:
        tuck_in(o, dagger, at=6, z=7.75, lean=24, up=11, lift=.2)
    kit("gear").wear(o, "cossack", color=belt, tube=tubes, n=n, cloth=hexof(mt), flask=flask, metal="silver", belt=bool(belt)) if tubes else None
    return c


@kind
def m_chogha(name, c="#d9cfb8", ink="#23253a", w=2.6, dirt=.3, seed=0, **kw):
    """the coat of the Bakhtiari and the Lurs: white wool with narrow dark stripes that climb in steps"""
    n = mat.Net(name)
    x, y, _ = xyz(n, n.uv(1.0))
    X, _, z = xyz(n, n.rest())
    k = n.math("DIVIDE", x, w * CM)
    i, f = n.math("FLOOR", k), n.math("FRACT", k)
    step_ = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MODULO", n.math("ABSOLUTE", i), 8.0), 4.0))       # 4 .. 0 .. 4
    top = n.math("ADD", 8.0, n.math("MULTIPLY", step_, .33))
    dark = n.math("MULTIPLY", n.math("LESS_THAN", f, .46), n.math("LESS_THAN", z, top))
    low = n.math("SUBTRACT", 10.9, n.math("MULTIPLY", step_, .26))
    dark = n.math("MAXIMUM", dark, n.math("MULTIPLY", n.math("LESS_THAN", f, .46), n.math("GREATER_THAN", z, low)))
    col = n.mix(dark, mat.rgb(c), mat.rgb(ink))
    return woven(n, col, "wool", dirt=dirt, seed=seed)


def chogha(o, mt="chogha #d6ccb4 ink=#23253a", hem="knee", sleeve=.30, gap=4.5, edge="wool #23253a", label="chogha", **kw):
    """straight open felt coat with half sleeves of the Bakhtiari and Lurs"""
    kw = {**dict(ease=dict(chest=3.5, waist=5, hip=6), straight=.85, flare=5, full=(1.02, 1.03, 1.05), arm=(4, 5, 5.5), slack=(1.0, 1.0), wrinkles=.4), **kw}
    c = robe(o, label, mt, hem, [(11, gap * .8), ("chest", gap), ("waist", gap + .5), (hem, gap + 2)], belt=None, sleeve=sleeve, fabric="felt", thick=.45, **kw)
    for e in ("front", "neck", "hem", "cuff"):
        o.trim(c, e, stuff(edge), .8, inset=0)
    return c


# ================================================================ Afghanistan
def perahan(o, mt="cotton #d6cfbe", hem="knee", collar=0, needlework=None, cuff=4, loose=1.0, belt="waist", label="perahan", **kw):
    """long wide shirt of Afghans, Pashtuns and Baluch, with side slits. needlework: material of the embroidered breast; loose: scale of its width; belt=None hangs free"""
    ease = dict(chest=3 * loose, rib=3 * loose, waist=1.2, navel=2, hip=4 * loose) if belt else dict(chest=3 * loose, waist=5 * loose, hip=6 * loose)
    kw = {**dict(flare=14 * loose, slit=16, neck=(7.3, 0), vents=[(90, "thigh", 2.5), (-90, "thigh", 2.5)], full=(1.2, 1.26, 1.45), ease=ease, arm=(5, 8 * loose, 4.5), sleeve=.95, slack=(1.03, 1.08)), **kw}
    c = robe(o, label, mt, hem, "pull", belt=belt, **kw)
    m = c.part.mats[0]
    if collar:
        o.collar(c, collar, mat=m, lean=.1)
    else:
        o.trim(c, "neck", m, 1.3, inset=0)
    o.trim(c, "placket", m, 1.4, inset=.1)
    if cuff:
        o.cuffs(c, cuff, m, out=.15, flare=0)
    if needlework:
        for x in (1.8, 3.0, 6.6, 7.4):
            for s in (1, -1):
                z = np.linspace(10.45, 9.1 - (0 if x < 6 else .12), 14)
                o.lace(c, o.front(c, s * x * CM + 0 * z, z), stuff(needlework), .4, .08, label=label + "_embroidery")
        for z in (10.1, 9.75, 9.4):
            embroider(o, c, "sun", (4.8, z), 3.4, needlework, .3)
        o.lace(c, o.front(c, np.linspace(-7.4, 7.4, 20) * CM, np.full(20, 8.98)), stuff(needlework), .5, .08, label=label + "_embroidery")
    seams(o, c)
    return c


def postin(o, mt="suede #b58a4e", wool="#ddd0b2", hem="knee", sleeve="long", gap=3.5, needlework="silk #a4481f", second="silk #c9962e", outside=False, belt=None, hair=2.2, thick=.8, collar=0, label="postin", **kw):
    """sheepskin coat with the wool inside: it shows at all edges; the yellow leather is embroidered. sleeve long, short, None (the waistcoat postincha: hem="hip", sleeve=None); outside=True: the fur outside (wolf, fox)"""
    sl, arm = dict(long=(.93, (4, 4.5, 4)), short=(.36, (4, 5, 5))).get(sleeve, (None, (3, 3, 3)))
    kw = {**dict(ease=dict(chest=4, waist=4.5, hip=5.5) if not belt else dict(chest=4, rib=3.5, waist=2, hip=5), straight=.7, flare=7, full=(1.0, 1.03, 1.05), slack=(1.0, 1.02), wrinkles=.7), **kw}
    c = robe(o, label, mt if not outside else "pelt " + wool, hem, [(11, gap * .8), ("chest", gap), ("waist", gap if not belt else .6), (hem, gap + 2.5)], belt=belt, sleeve=sl, arm=arm, fabric="hide", lining="fleece " + wool, back=12, thick=thick, **kw)
    if collar:
        o.collar(c, collar * .3, collar, stuff("fleece " + wool), thick=.9, spread=1.2)
    for e in ("front", "hem", "neck", "cuff", "armhole"):
        if e in c.cuts and not (e == "neck" and collar):
            fur_edge(o, c, e, wool, 2.4 if e != "cuff" else 3.2, hair, 1.0, n=7)
    if outside:
        fur(o, c, hair * 1.5, 16000, wool, lift=.45, w=.5, curl=.05)
        needlework = None
    if needlework:
        a, b = stuff(needlework), stuff(second or needlework)
        lines(o, c, "front", a, (3.4, 6.2), .55)
        lines(o, c, "front", b, (4.8,), 1.3)
        lines(o, c, "hem", a, (3.4, 6.2), .55)
        lines(o, c, "hem", b, (4.8,), 1.3)
        embroider(o, c, "sun", (10, 9.55), 7, a, .45)
        embroider(o, c, "boteh", (11, 8.75), 8, b, .45)
        embroider(o, c, "sun", (0, 9.6), 13, a, .55, "back", both=False)
        embroider(o, c, "boteh", (8, 8.7), 10, b, .5, "back")
        embroider(o, c, "leaf", (0, 8.6), 9, a, .45, "back", both=False)
        if sl:
            embroider(o, c, "leaf", (.62, 90), 8, a, .45, "arm")
            for t in (.80, .84):
                for s in (1, -1):
                    o.lace(c, o.on_arm(c, np.full(24, t), np.linspace(-180, 176, 24), s), a, .5, .1, label=label + "_embroidery")
    return c


def chapan(o, mt=None, lining="cotton #8a2c26", hem="shin", edge="silk #2a1a30", border=None, width=5.5, worn="on", gap=4, long=1.0, wide=1.0, collar=0, horns=None, turned=0, fur_=None, belt=None, quilt=False, label="chapan", **kw):
    """the long wide coat of Central Asia (chapan, choga, khalat). mt: default blue ikat; worn: on, or shoulders (hung over the shoulders, sleeves empty); border: material of broad borders; horns: material of ram's horn ornament;
    long: length of the sleeves (1.02 over the wrist); belt="waist": held by a sash; fur_: colour of a fur border; turned: cm of the sleeves turned back"""
    mt = mt or pat("ikat_blue")
    if quilt:
        mt = stuff("wadded %s gap=3" % hexof(mt, "#4a2c44"))
    if worn == "shoulders":
        ready(o)
        kw = {**dict(side=84, front=22, ease=4, flare=17, full=(1.08, 1.3)), **kw}
        c = cloak(o, label, mt, hem=hem, **kw)
        if edge:
            for e in ("front", "hem", "neck"):
                o.trim(c, e, stuff(edge), 1.2, inset=0)
        false_sleeves(o, mt, 66 * long, 14 * wide, 84, 10.1, lining=lining, edge=edge, sway=6, label=label + "_sleeves")
        return c
    ease = dict(chest=4 * wide, waist=5.5 * wide, hip=7 * wide) if not belt else dict(chest=3.5 * wide, rib=3 * wide, waist=1.2, navel=2.4, hip=5 * wide)
    kw = {**dict(ease=ease, straight=.8 if not belt else .2, flare=12 * wide, full=(1.08, 1.14, 1.25), arm=(5 * wide, 6 * wide, 4 * wide), slack=(1.01, 1.12)), **kw}
    fr = "cross" if belt else [(11, gap * .9), ("chest", gap), ("waist", gap + .5), (hem, gap + 3)]
    if belt:
        kw.setdefault("lap", [(10.9, 5), (10.2, 3.5), ("chest", 0), ("waist", -7), ("hip", -6), (hem, -3)])
    c = robe(o, label, mt, hem, fr, belt=belt, sleeve=long, lining=lining, **kw)
    if border:
        for e in ("hem", "cuff", "front", "neck"):
            trim(o, c, e, border, width if e != "neck" else width * .6, which="over" if e == "front" and belt else None, inset=.2, thick=.12)
    if edge:
        for e in ("hem", "cuff", "front", "neck"):
            trim(o, c, e, edge, 1.0, which="over" if e == "front" and belt else None, inset=0)
    if collar:
        o.collar(c, collar, mat=stuff(border or edge or mt), lean=.05)
    if turned:
        o.cuffs(c, turned, stuff(lining), out=.5, flare=.8)
    if horns:
        embroider(o, c, "horn", (11, 9.3), 10, horns, .7)
        embroider(o, c, "horn", (0, 9.35), 17, horns, .8, "back", both=False)
        embroider(o, c, "horn", (.80, 90), 8, horns, .6, "arm")
        if Z(hem) < 4:
            embroider(o, c, "horn", (13, Z(hem) + 1.25), 12, horns, .7)
            embroider(o, c, "horn", (12, Z(hem) + 1.25), 12, horns, .7, "back")
    if fur_:
        for e in ("front", "neck", "hem", "cuff"):
            fur_edge(o, c, e, fur_, 3.4, 2.6, 1.3, which="over" if e == "front" and belt else None, curl=.05, n=8)
    seams(o, c, back=True)
    return c


def patu(o, how="shoulder", mt="wool #6b5a44", border=None, **kw):
    """the woollen blanket of the hills: shoulder (folded over one shoulder), cross (across the breast), wrap (round both shoulders), toga (big, under the right arm)"""
    mt = stuff(mt)
    if how == "toga":
        c = o.mantle("patu", mt, shoulder=1, hem="seat", flare=6, full=(1.06, 1.16, 1.25), **kw)
        if border:
            o.trim(c, "hem", stuff(border), 2.2, inset=.6)
        return c
    return kit("wear_india").shawl(o, how, mt, **{**dict(width=19, n=5, depth=1.5, length=42, end=border and stuff(border), label="patu"), **kw})


# ================================================================ the steppe
def kebenek(o, mt="felt #cabd9f", hem="calf", edge="wool #5a2a22", horns="wool #5a2a22", collar=5, side=86, front=16, label="kebenek", **kw):
    """Kazakh and Turkmen cloak of thick felt, stands stiff and wide"""
    ready(o)
    c = cloak(o, label, mt, "felt", hem=hem, side=side, front=front, thick=.7, **{**dict(ease=4, flare=24, full=(1.0, 1.05)), **kw})
    if edge:
        for e in ("front", "hem"):
            o.trim(c, e, stuff(edge), 1.6, inset=0)
    if collar:
        o.collar(c, collar, mat=stuff(mt), thick=.7, lean=-.1)
    o.cord([spot1(o, a, z)[0] for a, z in ((16, 10.2), (0, 10.05), (-16, 10.2))], .35, stuff("wool #5a2a22"), label=label)
    if horns:
        embroider(o, c, "horn", (0, 9.0), 20, horns, 1.0, "back", both=False)
        embroider(o, c, "horn", (15, Z(hem) + 1.5), 14, horns, .8, "back")
    return c


def shalbar(o, mt="suede #a87842", horns="silk #c9962e", tuck=None, edge="silk #7a2420", **kw):
    """leather trousers of the Kazakhs, wide, embroidered from the knee down"""
    c = trousers(o, mt, "straight", tuck=tuck, fabric="hide", **{**dict(ease={0: 4, .3: 6, .6: 6.5, 1: 6}, crotch=4, full=(1.02, 1.05)), **kw})
    if not tuck:
        if edge:
            o.trim(c, "ends", stuff(edge), 1.6, inset=.1)
        if horns:
            embroider(o, c, "horn", (.80, 80), 11, horns, .6, "leg")
            embroider(o, c, "tulip", (.62, 80), 8, horns, .5, "leg")
    return c


def pelt(o, mt="pelt #bb8742 spots=#24160e", side=100, hem="seat", paws=20, hair=1.4, label="pelt", **kw):
    """the skin of a leopard, wolf or bear over the shoulders, paws hanging down"""
    c = kit("wear_africa").kaross(ready(o), stuff(mt), side=side, hem=hem, front=26, fur_=0, paws=paws, label=label, **kw)
    fur(o, c, hair, 5200, hexof(mt), lift=.35, w=.5, curl=.02, label=label)
    return c


def wings(o, n=10, length=52, color="#4d3a28", tip="#251a12", bars="#7a6246", at=(158, 9.75), spread_=78, lean=0, label="wings"):
    """a pair of eagle's wings fixed to the back"""
    F = kit("headgear").feather
    for s in (1, -1):
        k = []
        for i in range(n):
            a = 6 + spread_ * (i / (n - 1)) ** .9
            L = length * (1 - .36 * (i / (n - 1)) ** 1.5) * (.92 if i == 0 else 1)
            k.append(F(L=L, w=6.2, bend=.10, color=color, tip=tip, bars=bars, seed=i + 20 * s, seg=9, point=.55).move(.25 * (i % 2), 0, 0).rot("x", a * s).move(0, -s * i * .9, -i * .8))
        for i in range(8):
            a = 10 + spread_ * i / 7
            k.append(F(L=length * .40, w=6.5, bend=.06, color=bars, tip=color, seed=i + 50 + 20 * s, seg=7, point=.1).rot("x", a * s).move(1.0 + .2 * (i % 2), -s * i * 1.1, -i * .95))
        for i in range(6):
            a = 14 + spread_ * i / 6
            k.append(F(L=length * .21, w=6, bend=.05, color=color, tip=bars, seed=i + 80 + 20 * s, seg=6, point=0).rot("x", a * s).move(1.7, -s * i * 1.3, -i * 1.1))
        k.append(tube(path([(.8, 1.5 * s, 2.5), (1.6, -4 * s, -3), (1.4, -8.5 * s, -8.5)], 14), 1.0, 8, "leather #4a2c1a wear=.6"))
        o.put(join(k).move(1.2, 0, 0).scale(CM), at[0] * s, at[1], turn=0, lift=.2, upright=.9, label=label)


# ================================================================ Arabia, the coast
def kanzu(o, mt="cotton #ddd7c8", hem="ankle", piping="silk #7a2a28", tassel_=False, collar=0, belt=None, slit=22, loose=1.0, label="kanzu", **kw):
    """the long white shirt of the Swahili coast and Oman (kanzu, dishdasha). piping: thread round the neck and the slit; tassel_: Omani tassel at the neck; belt="waist": girded"""
    ease = dict(chest=4 * loose, waist=6 * loose, hip=6.5 * loose) if not belt else dict(chest=3, rib=3, waist=1.2, navel=2, hip=4)
    kw = {**dict(flare=9, slit=slit, neck=(7.0, 0), straight=.75 if not belt else .2, ease=ease, sleeve=.97, arm=(4.5, 5.5, 5), full=(1.12, 1.16, 1.28)), **kw}
    c = robe(o, label, mt, hem, "pull", belt=belt, **kw)
    m = c.part.mats[0]
    o.trim(c, "neck", m, 1.4, inset=0)
    if piping:
        o.trim(c, "neck", stuff(piping), .35, inset=1.5)
        o.trim(c, "placket", stuff(piping), .35, inset=1.1)
    if collar:
        o.collar(c, collar, mat=m, lean=.1)
    o.trim(c, "placket", m, .9, inset=.05)
    for e in ("hem", "cuff"):
        o.trim(c, e, m, .5, inset=2.6, thick=.05)
    o.buttons(c, o.front(c, 0 * np.zeros(3), np.array([10.45, 10.1, 9.75])), "linen #c9c0ac", .55)
    if tassel_:
        P = spot1(o, -8, 10.0)[0]
        o.cord([spot1(o, -3, 10.45)[0], spot1(o, -6, 10.25)[0], P], .22, stuff(piping or "silk #7a2a28"), label=label)
        o.put(tassel(5, stuff(piping or "silk #7a2a28")), at=P, lift=.1, upright=1, label=label)
    seams(o, c)
    return c


def bisht(o, mt="wool #2a221d", edge="gold", hem="shin", worn="on", gap=6, cords=True, label="bisht", **kw):
    """the wide cloak of Arabia (bisht, joho, aba): arms through short wide openings, gold round neck and breast. worn="shoulders": hangs open from the shoulders like a cape"""
    ready(o)
    if worn == "shoulders":
        c = cloak(o, label, mt, "cotton", hem=hem, side=78, front=20, **{**dict(ease=5, flare=20, full=(1.12, 1.4)), **kw})
        if edge:
            trim(o, c, "front", edge, 2.0, above=6.5, inset=.1)
        return c
    kw = {**dict(ease=dict(chest=6, waist=9, hip=11), straight=1, flare=21, full=(1.12, 1.12, 1.3), arm=(8, 13, 16), slack=(1.0, 1.0), fabric="cotton", pins=("neck",), neck=(8.4, 0)), **kw}
    c = robe(o, label, mt, hem, [(11, gap * .7), ("chest", gap), ("waist", gap + 1), (hem, gap + 3)], belt=None, sleeve=kw.pop("sleeve", .84), wrinkles=.5, **kw)
    if edge:
        trim(o, c, "neck", edge, 2.2, inset=.1)
        trim(o, c, "front", edge, 2.2, above=7.6, inset=.1)
        trim(o, c, "front", edge, .6, below=7.6, inset=0)
        o.trim(c, "cuff", stuff(edge), .8, inset=0)
    if cords and edge:
        for s in (1, -1):
            P = o.front(c, np.full(3, s * (gap + 2.2) * CM), np.array([9.35, 9.1, 8.7]))
            o.put(tassel(4.5, stuff(edge), edge, .55), at=c.at(P[:1], .1)[0][0], lift=.1, upright=1, label=label)
    return c


def khanjar_belt(o, what="khanjar", z=7.95, band="striped #cdc7b6,#2f4a42,#cdc7b6,#8a2c26 w=.55,.3,.55,.3 across=1", metal="silver", at=2, lean=6, rounds=0, label="belt"):
    """the Omani belt of silver wire and silk with the dagger in the middle. rounds: cartridges in loops on it"""
    ready(o)
    tuck_in(o, what, at=at, z=z, lean=lean, up=9, lift=.6)
    p, P, N = o.belt(z, 5.2, stuff(band), thick=.35, label=label)
    o.put(join([boss(1.9, metal).move(0, y * CM, 0) for y in (-3.4, 3.4)] + [box(.5, 5.4, 3.6, metal, .15).scale(CM)]), 24, z, lift=.1, upright=.5, label=label)
    if rounds:
        kit("gear").cartridges(o, P, N, .16, .84, pitch=1.6)
    return p, P, N


def futa(o, mt=None, hem="shin", roll="self", end=24, side=16, label="futa", **kw):
    """waist cloth of the coast and Dhofar (kikoi, futa, izar), rolled at the waist"""
    mt = stuff(mt or pat("kikoi"))
    return kit("wear_africa").wrap(ready(o), mt, hem=hem, end=end, side=side, label=label, **kw)


def plaque_belt(o, mt="leather #35221a", metal="silver", z="waist", width=4.2, n=16, size=1.35, stone=None, hang_=(), tilt=.6, label="belt"):
    """leather belt with metal plaques (Kazakh kise, Ottoman and Durrani belts). hang_: names of gear.py hung from it: ("bullet bag", "powder flask", ...) or (name, angle)"""
    ready(o)
    p, P, N = o.belt(z, width, stuff(mt), tilt=tilt, label=label)
    o.string(boss(size, metal, stone), P, N, n, label=label)
    o.put(join([boss(size * 1.7, metal, stone), box(.35, 7.5, width * .95, metal, .12).scale(CM)]), 0, Z(z) - .03, lift=.25, upright=.4, label=label)
    for i, h in enumerate(hang_):
        h, a = h if isinstance(h, tuple) else (h, (-48, 58, -78, 84)[i % 4])
        kit("gear").hang(o, h, a, Z(z) - .25, upright=.9)
    return p, P, N


def tozluk(o, mt="broadcloth #5a1a1e", braid="gold", t=(.52, .965), label="leggings", motifs=True):
    """braided cloth leggings of zeybeks, Albanians and bashi-bazouks, buttoned on the outside"""
    c = ready(o).tight(label, stuff(mt), "leg", t=t, thick=.35, lift=.5, sag=.4)
    o.trim(c, "ends", stuff(braid), .9, inset=.1)
    if motifs:
        embroider(o, c, "scroll", (.62, 70), 7, braid, .4, "leg")
        embroider(o, c, "leaf", (.80, 70), 8, braid, .4, "leg")
    return c


def leg_wraps(o, mt="striped #26365c,#d2c7a8 w=2.6,1.3 across=1", t=(.50, .96), label="leg_wraps"):
    """cloth wound or striped stockings from knee to ankle; a "striped ... across=1" text makes rings"""
    return ready(o).tight(label, stuff(mt), "leg", t=t, thick=.4, lift=.3, sag=.9)


# ================================================================ whole men
LOOKS = {}
LINEN, WHITE, INDIGO, MADDER, OCHRE, BLACK = "linen #dcd4c0", "cotton #ddd6c5 dirt=.35", "broadcloth #2b3c5e", "broadcloth #8f2720", "broadcloth #b07a2c", "broadcloth #1f1d1c"


def look(names_, man, hat=None, shoes=None, weapon=None, shield=None, hint=""):
    """registers the dress of a whole man. man = (way of fighting, people, {options of Soldier})"""
    def put(fn):
        fn.man, fn.hat, fn.shoes, fn.weapon, fn.shield, fn.hint = man, hat, shoes, weapon, shield, hint
        for n in names_.split("|"):
            LOOKS[n.strip()] = fn
        return fn
    return put


def names():
    """{name: hint} of the whole dresses for wear() and man()"""
    return {n: (f.__doc__ or "").strip() for n, f in LOOKS.items()}


def _find(name):
    k = name.lower().replace("_", " ").replace("-", " ").strip()
    if k not in LOOKS:
        raise KeyError("no dress '%s'. There are: %s" % (name, ", ".join(LOOKS)))
    return LOOKS[k]


def wear(s, name, hat=True, shoes=True, **over):
    """the whole dress of a man by name on a Soldier or an Outfit; over: other colours or pieces (parameters of the function in LOOKS). A Soldier also gets headgear and shoes: hat=None / shoes=None for none, or ("name", dict(color=...)). Returns {piece: Cloth}"""
    fn = _find(name)
    o = s.__dict__.get("o", s)
    out = fn(ready(o), **over)
    if o is not s:
        for what, put in ((fn.hat if hat is True else hat, s.hat), (fn.shoes if shoes is True else shoes, s.shoes)):
            if what:
                a = what if isinstance(what, tuple) else (what,)
                put(*[x for x in a if not isinstance(x, dict)], **{k: v for x in a if isinstance(x, dict) for k, v in x.items()})
    return out


def man(name, label=None, weapon=True, hat=True, shoes=True, dress=None, **person):
    """a whole Soldier by name: person, dress, headgear, shoes, weapon; add more, then .done("grass"). person: options of Soldier (fights, who, variant, age, build, beard ...); dress: options of wear()"""
    S = kit("soldier").Soldier
    fn = _find(name)
    f, w, k = fn.man
    k = {**k, **person}
    s = S(label or name.title(), k.pop("fights", f), k.pop("who", w), **k)
    s.worn = wear(s, name, hat, shoes, **(dress or {}))
    if weapon:
        for q, h in ((fn.weapon, "R"), (fn.shield, "L")):
            if q:
                q = q if isinstance(q, tuple) else (q, {})
                if q[1].get("back"):
                    carry(s, q[0], *q[1]["back"])
                else:
                    s.weapon(q[0], **{"hand": h, **q[1]})
    return s


def carry(o, what="dhal", angle=178, z=9.1, turn=0, sling="leather #4a2c1a wear=.5", label="shield"):
    """a shield (or another thing of blade.py) hung on the back"""
    p = kit("blade").make(what) if isinstance(what, str) else what.copy()
    lo, hi = p.v.min(0), p.v.max(0)
    ax = int(np.argmin(hi - lo))                                # the flat side against the back, the face outwards
    if ax != 0:
        p = p.rot("z", -90 if ax == 1 else 0) if ax == 1 else p.rot("y", 90)
    q = p.v[:, 0]
    r = np.hypot(p.v[:, 1] - p.v[:, 1].mean(), p.v[:, 2] - p.v[:, 2].mean())
    if q[r < r.max() * .3].mean() < q[r > r.max() * .8].mean():
        p = p.rot("z", 180)
    lo, hi = p.v.min(0), p.v.max(0)
    p = p.move(-lo[0], -(lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2)
    if sling:
        o.sling(1, -88, 7.9, 3.2, stuff(sling), label="shield_belt")
    return o.put(p, angle, z, turn=turn, lift=.2, upright=.6, label=label)


# ---------------------------------------------------------------- Ottomans
@look("janissary", ("musket", "turkish", dict(beard="moustache")), "janissary", ("turkish boot", "#b3842e"), "ottoman tufek", hint="yatagan in the sash, powder horn")
def l_janissary(o, coat=MADDER, lining="cotton #d8cdb2", legs=INDIGO, band="silk #b98c34", arms=("yatagan",), under="linen #dcd4c0"):
    """red dolama with the front corners taken up into the sash, wide blue trousers"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = kaftan(o, coat, lining, "calf", tuck=True, n=7, bars=6, clasp=band, shirt=under)
    seams(o, c)
    sash(o, band, arms=arms)
    return dict(legs=t, coat=c)


@look("solak", ("bow", "turkish", dict(beard="full", age=42)), "solak", ("turkish boot", "#34507c"), "turkish_bow", hint="quiver, kilij; or a halberd")
def l_solak(o, coat=None, sleeve="silk #9c3a5c", lining="silk #c98a9a", legs="silk #6a3560", skirt_="linen #e2dccc", belt="gold"):
    """guard of the Sultan: yellow brocade kaftan with half sleeves, skirts taken up over the white shirt, close sleeves of another silk"""
    t = trousers(o, legs, "cakshir", tuck=.62)
    k = kit("wear_india").pleats(o, stuff(skirt_), "waist", "shin", number=22, flare=9, depth=2.0, label="skirt")
    c = kaftan(o, coat or pat("ottoman", colors=["#b8862c", "#8e1b23", "#e2d0a0", "#7a4a1c"]), lining, "calf", "short", sleeve, tuck=dict(at=84, size=7, out=30), n=7, bars=5, clasp="silk #8e2a2a")
    seams(o, c)
    plaque_belt(o, "velvet #6e1620", belt, width=4.5, n=18)
    return dict(legs=t, coat=c, skirt=k)


@look("akinci|deli", ("sabre", "turkish", dict(beard="long moustache", build="wiry")), ("borik", dict(color="#7a1f1c")), ("turkish boot", "#b98a30"), "kilij", "kalkan", hint="lance or bow, leopard horse blanket")
def l_akinci(o, coat="wool #7a2a22", sleeve="cotton #b98f44", legs="wool #3a4a3a", skin_="pelt #bb8742 spots=#24160e", band="wool #b98f44", feathers=True):
    """raider: short kaftan, leopard skin over the shoulders, a pair of eagle's wings on the back"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = kaftan(o, coat, "cotton #a88a5a", "knee", "elbow", sleeve, n=6, bars=7, clasp="silk #c99a3a")
    seams(o, c)
    sash(o, band, height=11, arms=("khanjar",))
    p = pelt(o, skin_)
    if feathers:
        wings(o)
    return dict(legs=t, coat=c, pelt=p)


@look("azap", ("spear", "turkish", dict(age=19, beard="none", build="wiry")), "azap", ("slipper", "#8a2a20"), "neyze", hint="bow or boarding pike, short sword")
def l_azap(o, coat="cotton #35506e", lining="cotton #c9b48a", legs="cotton #cfc3a6 dirt=.45", band="cotton #a5401f", shirt_=LINEN, arms=("yatagan",)):
    """young volunteer and marine: short coat with tucked skirts, wide linen trousers to the calf, bare shins"""
    t = trousers(o, legs, "shalvar", length=.76, ease={0: 4, .25: 8, .5: 8.5, .66: 7, .74: 1.0, .76: .6})
    c = kaftan(o, coat, lining, "knee", "long", tuck=dict(at=70), n=5, bars=4, clasp="cotton #c9b48a", button="linen #c9b48a", shirt=shirt_)
    seams(o, c)
    sash(o, band, height=12, arms=arms, ends=26, at=58)
    return dict(legs=t, coat=c)


@look("nizam|nizam i cedid", ("line", "turkish", dict(beard="moustache")), "nizam", ("slipper", "#9a2a22"), "charleville", hint="cartridge box on the white belt, bayonet")
def l_nizam(o, coat=MADDER, facing=INDIGO, legs="broadcloth #34507c", band="wool #c9b88a", belt="leather #ddd5c2", leggings="broadcloth #3c5a86", braid="wool #17181f"):
    """Selim III's new army: short red jacket, wide blue breeches to the calf, blue leggings, white cross-belt"""
    g = leg_wraps(o, leggings, (.56, .97), "leggings")
    embroider(o, g, "scroll", (.86, 70), 6, braid, .4, "leg")
    t = trousers(o, legs, "shalvar", length=.72, ease={0: 4, .25: 9, .5: 9.5, .62: 8, .70: 1.2, .72: .9}, braid=(2.4, braid))
    c = mintan(o, coat, braid, 7.55, 3.6, 14, cuff=(6, facing), facing=facing)
    sash(o, band, height=12, bulk=1.2)
    o.sling(1, -80, 7.2, 6.2, stuff(belt))
    return dict(legs=t, coat=c)


@look("hamidiye|circassian", ("sabre", "circassian", dict(beard="moustache")), "kalpak", ("riding boot", "#1d1815"), "shashka", hint="carbine across the back")
def l_hamidiye(o, coat="broadcloth #33363c", under="cotton #a89a80", legs="broadcloth #26282c", tubes="ivory", belt="black"):
    """Hamidiye cavalry in Circassian dress: long coat with cartridge tubes, dagger, lambskin cap"""
    t = trousers(o, legs, "straight", tuck=.56, ease={0: 3, .3: 5, .55: 3})
    c = cherkeska(o, coat, under, hem=3.0, tubes=tubes, belt=belt, braid=None)
    return dict(legs=t, coat=c)


@look("kurdish rider|kurd", ("rider", "kurdish", dict(beard="big moustache")), "kurdish", ("turkish boot", "#7a2a1c"), "mauser 1871", hint="dagger, lance with tuft")
def l_kurd(o, shirt_="cotton #cfc5ae", vest="broadcloth #5a1e1c", legs="striped #3a3230,#8a7a5c,#3a3230,#6a2420 w=2.6,.5,1.4,.4 base=wool", band=None, braid="gold", n=9):
    """Hamidiye rider of the Kurdish tribes: braided jacket, flowered sash, wide striped trousers, crossed cartridge belts"""
    t = trousers(o, legs, "straight", ease={0: 4, .3: 7, .6: 8, 1: 8}, crotch=6, full=(1.1, 1.18), tuck=None)
    s_ = shirt(o, shirt_, sleeve="long")
    c = cebken(o, vest, braid, "long", 8.0, 5)
    sash(o, band or pat("boteh_wool"), height=17, bulk=1.8, arms=("khanjar",))
    kit("gear").wear(o, "crossed cartridge belts", color="brown", one=False)
    return dict(legs=t, shirt=s_, coat=c)


@look("sipahi", ("lancer", "turkish", dict(beard="full")), "sipahi_helmet", ("turkish boot", "#8e2a20"), "neyze", "kalkan", hint="kilij, bow case; GUIDE_armour for more mail")
def l_sipahi(o, coat=None, legs="silk #2f4a7a", band="silk #c9a24a", mail=True):
    """fief-holding cavalryman: mail with a great steel disc over a silk kaftan"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = kaftan(o, coat or pat("ottoman", colors=["#8e1b23", "#d9b866", "#223a72", "#e2d8c2"]), "silk #c9a24a", "calf", "long", shirt=None, collar=0)
    if mail:
        m = kit("armour").mail_and_plate(o, style="krug", hem="seat")
    sash(o, band, height=9, bulk=1.0)
    return dict(legs=t, coat=c)


@look("bashi bazouk|albanian", ("musket", "albanian", dict(beard="long moustache", age=40)), "bashi_bazouk", ("slipper", "#8a2a20"), "ottoman tufek", hint="everything sharp that fits into the belt")
def l_bashi(o, shirt_="linen #ddd5c2", vest="broadcloth #5a1a1e", jacket="broadcloth #23304e", legs="broadcloth #3a4a36", braid="gold", skirt_=None, belt="leather #5a2616", arms=("yatagan", "ottoman pistol", "ottoman pistol")):
    """irregular: wide-sleeved shirt, braided waistcoat and jacket, weapon belt, braided leggings. skirt_="cotton #ddd6c6": the white pleated kilt of the Albanians instead of trousers"""
    tozluk(o, vest, braid)
    if skirt_:
        t = kit("wear_india").pleats(o, stuff(skirt_), "waist", "knee", number=34, flare=17, depth=3.0, label="fustanella")
    else:
        t = trousers(o, legs, "potur", length=.60, ease={0: 5, .2: 10, .34: 11, .46: 8, .56: 1.2, .6: .8})
    s_ = shirt(o, shirt_, sleeve="wide")
    c = cebken(o, jacket, braid, None, 8.1, 4.5, lining=vest)
    false_sleeves(o, jacket, 50, 11, 118, lining=vest, edge=braid)
    silahlik(o, belt, arms=arms)
    return dict(legs=t, shirt=s_, coat=c)


@look("zeybek|efe", ("rifle", "turkish", dict(beard="long moustache")), "fez_wrapped", ("slipper", "#6a2a1c"), "martini henry", hint="cartridge belts, yatagan")
def l_zeybek(o, jacket="broadcloth #27406a", braid="silk #15161c", legs="broadcloth #27406a", shirt_="striped #d8cfba,#8a3a34 w=1.4,.3 base=cotton", belt="leather #5a2616", arms=("yatagan", "ottoman pistol")):
    """Aegean mountain fighter: short breeches, bare knees, braided leggings, jacket with loose sleeves"""
    tozluk(o, jacket, braid, (.60, .965))
    t = trousers(o, legs, "zeybek", braid=(1.2, braid))
    s_ = shirt(o, shirt_, sleeve="long")
    c = cebken(o, jacket, braid, None, 8.3, 5.5)
    false_sleeves(o, jacket, 44, 11, 122, lining="silk #7a2420", edge=braid)
    silahlik(o, belt, arms=arms, height=19)
    return dict(legs=t, shirt=s_, coat=c)


@look("topcu", ("crew_left", "turkish", dict(beard="moustache")), "fez", ("ankle boot", "#1c1613"), None, hint="crew of a Krupp gun")
def l_topcu(o, coat="navy", facing="scarlet", legs="navy"):
    """gunner of 1877: dark blue tunic with red collar, piped trousers, fez"""
    L = kit("wear_line")
    t = L.trousers(o, legs, cut="straight", stripe=("#8f2720", 1.6))
    c = L.tunic(o, coat, facing, rows=1, buttons=8, hem=5.7, pipe="red")
    p, P, N = o.belt("waist", 4.6, "leather #1d1714 wear=.5")
    o.put(join([box(.6, 6, 4.6, "brass wear=.4", .2).scale(CM)]), 0, 8.02, lift=.2)
    return dict(legs=t, coat=c)


@look("redif", ("line", "turkish", dict(beard="big moustache", age=44)), "fez", ("ankle boot", "#1c1613"), "martini henry", hint="cartridge pouches, blanket roll")
def l_redif(o, coat="grey", legs="navy", belt="leather #221a16"):
    """reservist of 1877 in a greatcoat, fez"""
    L = kit("wear_line")
    t = L.trousers(o, legs, cut="straight")
    c = L.greatcoat(o, coat, hem=3.6, rows=2, collar=7.0)
    p, P, N = o.belt("waist", 4.8, stuff(belt))
    g = kit("gear")
    for a in (24, -24):
        g.hang(o, "cartridge box", a, 7.9)
    return dict(legs=t, coat=c)


@look("kuvayi|kuva yi milliye", ("rifle", "turkish", dict(beard="moustache")), "kalpak", ("riding boot", "#1f1916"), "mauser 1893", hint="binoculars for the leader, blanket roll")
def l_kuvayi(o, shirt_="striped #cfc6b2,#5a5f6a w=1.0,.35 base=cotton", vest="broadcloth #34302c", jacket="wool #4a443a", legs="wool #2c2a28", band=None, belts="brown"):
    """fighter of the war of independence: homespun jacket over striped shirt, breeches in boots, crossed cartridge belts, lambskin cap"""
    t = trousers(o, legs, "potur", tuck=.56)
    s_ = shirt(o, shirt_, sleeve="long", neck=(7.0, 0), slit=12, collar=3)
    v = yelek(o, vest, None, 7.7, 0, False, 7, button="brass")
    c = cebken(o, jacket, None, "long", 7.6, 5, rounded=2, lining="cotton #6a5f4c")
    if band:
        sash(o, band, height=12)
    kit("gear").wear(o, "crossed cartridge belts", color=belts, one=False)
    return dict(legs=t, shirt=s_, coat=c, vest=v)


# ---------------------------------------------------------------- Persia
@look("shatir", ("staff", "persian", dict(beard="moustache", build="wiry", age=24)), ("qizilbash", dict(color="#8e2320")), ("cloth shoe", "#cfc6b0"), "staff", hint="feathers in the cap, a small axe")
def l_shatir(o, coat=None, legs="silk #c9b48a", wraps="striped #7a2420,#d8ccac w=2.2,1.2 across=1", band="silk #2f5a4a", bells=True):
    """royal runner: short coat with the skirts taken up, bells round the waist and below the knees"""
    leg_wraps(o, wraps)
    t = trousers(o, legs, "breeches")
    c = qaba(o, coat or pat("buti_red"), "silk #c9a24a", "thigh", tuck=dict(at=68, size=4, out=18), ties=None)
    sash(o, band, height=8, bulk=1.0)
    if bells:
        w = kit("wear_india")
        w.bells(o, "belt", n=17, r=1.5)
        w.bells(o, "knees", n=9, r=1.1)
    return dict(legs=t, coat=c)


@look("tofangchi", ("musket", "persian", dict(beard="moustache", age=26)), "tofangchi", ("slipper", "#cdbf9c"), "persian matchlock", hint="powder horn and bag at the sash")
def l_tofangchi(o, coat="cotton #7d2426", legs="wool #a8662a", wraps="striped #26365c,#d2c7a8 w=2.6,1.3 across=1", band=None, gear_=True):
    """Safavid musketeer after Reza Abbasi: close dark red coat, brown breeches, ringed stockings, flowered sash with long ends"""
    leg_wraps(o, wraps)
    t = trousers(o, legs, "breeches", length=.56, ease={0: 4, .22: 7.5, .42: 6, .5: 2.4, .56: 1.2}, crotch=4)
    c = qaba(o, coat, "cotton #b9a47c", "thigh", ties=None, flare=8, full=(1.02, 1.16, 1.2), neck=(7.4, 4))
    sash(o, band or pat("buti", colors=["#cfc4a8", "#8e2a22", "#3d6a5a", "#c79a3a", "#26365c"]), height=10, bulk=1.2, ends=34, at=20, end_width=11)
    if gear_:
        g = kit("gear")
        g.hang(o, "ram horn", -46, 7.5)
        g.hang(o, "bullet bag", 52, 7.55)
    return dict(legs=t, coat=c)


@look("safavid|safavid spearman", ("spear_shield", "persian", dict(beard="full")), "kulah_khud", ("persian boot", "#5a3a22"), "neyze", "sipar", hint="GUIDE_armour: char_aina, bazuband over it")
def l_safavid(o, coat=None, legs="silk #34507c", band="silk #c9a24a", mirrors=True):
    """spearman of the Shah: flowered coat, four steel mirrors, helmet"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = qaba(o, coat or "cotton #345a4c", "silk #b9853a", "knee", ties=None)
    if mirrors:
        kit("armour").char_aina(o)
        kit("armour").bazuband(o)
    sash(o, band, height=9, bulk=1.1, ends=30, at=24)
    return dict(legs=t, coat=c)


@look("qizilbash", ("lancer", "persian", dict(beard="long moustache")), "qizilbash", ("persian boot", "#7a5a2a"), "neyze", "sipar", hint="shamshir, bow case and quiver")
def l_qizilbash(o, coat="silk #b0562a", sleeve="silk #2f4a7a", legs="silk #6a2a4a", band="silk #d3bd84", edge="gold", mail=False):
    """red-cap horseman: bright silk coat with half sleeves over a close-sleeved one"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = qaba(o, coat, "silk #d3bd84", "calf", edge, None, "elbow", under=sleeve)
    if mail:
        kit("armour").mail_and_plate(o, style="bagtar", hem="seat")
    sash(o, band, height=9, bulk=1.2, ends=30, at=-30, arms=("khanjar",))
    return dict(legs=t, coat=c)


@look("eelat|lur|bakhtiari", ("musket", "bakhtiari", dict(beard="moustache")), ("kolah", dict(color="#1c1a19")), ("cloth shoe", "#d2cab6"), "persian rifle", hint="powder horn, knobbed stick")
def l_eelat(o, coat="chogha #d6ccb4 ink=#23253a", shirt_="cotton #b9b09a", legs="cotton #232326", band="cotton #cfc4a6", arms=("khanjar",)):
    """tribal levy of the Zagros: striped felt coat, very wide black trousers, black felt cap"""
    t = trousers(o, legs, "straight", ease={0: 6, .3: 11, .6: 13, 1: 13}, crotch=8, full=(1.2, 1.32), length=.96)
    s_ = shirt(o, shirt_, sleeve="long", neck=(7.0, 0), slit=10)
    sash(o, band, height=17, bulk=1.7, arms=arms)
    c = chogha(o, coat)
    return dict(legs=t, shirt=s_, coat=c)


@look("sarbaz", ("line", "persian", dict(beard="full")), "qajar", ("riding boot", "#1d1815", dict(height=26)), "india pattern", hint="cartridge box, bayonet, cross-belts")
def l_sarbaz(o, coat="blue", facing="red", legs="cotton #d8d1c0 dirt=.4", lace="#d8cfb4", belts="white"):
    """infantry of Abbas Mirza: blue jacket with red facings and white loops, wide white trousers in short boots, lambskin hat"""
    L = kit("wear_line")
    t = trousers(o, legs, "sarbaz")
    c = L.coatee(o, coat, facing, tails="none", collar=5, cuff="round", buttons=9, shoulder="wings", lace=dict(m="cotton " + lace, kind="square", n=9, length=6, w=.8))
    if belts:
        L.crossbelts(o, belts, plate=None)
    return dict(legs=t, coat=c)


@look("persian cossack", ("sabre", "persian", dict(beard="moustache")), "papakha", ("riding boot", "#191614"), "shashka", hint="carbine, medals")
def l_persian_cossack(o, coat="broadcloth #1c1b1d", under="cotton #cfc8b6", legs="broadcloth #26304a", lining="silk #7a2420", tubes="silver", belt="black", stripe="#7a2420"):
    """Cossack brigade of the Shah: black Caucasian coat with silver cartridge tubes, white under-coat"""
    t = trousers(o, legs, "straight", tuck=.56, ease={0: 3, .3: 5, .55: 3}, stripe=(2.5, "broadcloth " + stripe))
    c = cherkeska(o, coat, under, lining, tubes=tubes, belt=belt)
    return dict(legs=t, coat=c)


@look("zamburakchi", ("crew_left", "persian", dict(beard="long moustache")), ("kolah", dict(color="#8e2320")), ("persian boot", "#5a3a22"), None, hint="linstock, shamshir")
def l_zamburakchi(o, coat="broadcloth #9a2a22", trim_="silk #c99a3a", legs="cotton #cfc5ae", band="wool #c9b48a"):
    """camel gunner: red coat with yellow braid across the breast"""
    t = trousers(o, legs, "sarbaz")
    c = kaftan(o, coat, "cotton #c9a24a", "knee", collar=4, edge=trim_, n=8, bars=8, clasp=trim_, button="brass", kind="bars", flare=13)
    sash(o, band, height=10, bulk=1.2)
    return dict(legs=t, coat=c)


@look("jazayerchi", ("musket", "persian", dict(beard="full")), "jazayerchi", ("persian boot", "#4a2c1c"), "persian rifle", hint="very long heavy gun, fork rest, shamshir")
def l_jazayerchi(o, coat="broadcloth #2f4a72", lining="silk #a5562a", legs="broadcloth #7a2420", band=None, edge="silk #c99a3a"):
    """Nader Shah's guard with the heavy musket: blue coat, one skirt corner taken up, shawl sash, four-peaked cap"""
    t = trousers(o, legs, "potur", tuck=.60)
    c = qaba(o, coat, lining, "calf", edge, None, tuck=dict(at=66, side=(1,)), full=(1.02, 1.14, 1.3))
    sash(o, band or pat("boteh"), height=14, bulk=1.6, ends=24, at=54, arms=("khanjar",))
    o.sling(1, -78, 7.2, 4.5, stuff("leather #5a3420"))
    return dict(legs=t, coat=c)


@look("tofangdar|mojahed", ("rifle", "persian", dict(beard="big moustache")), "qajar_short", ("cloth shoe", "#d2cab6"), "mauser 1893", hint="binoculars, pistol")
def l_tofangdar(o, coat="wool #4a4138", legs="cotton #26262a", band="cotton #b9ab8c", belts="brown", wraps="wool #7a6f5a"):
    """fighter of the constitutional years: pleated frock, crossed cartridge belts and one round the waist, wide black trousers in leg wraps"""
    t = trousers(o, legs, "shalvar", length=.72, ease={0: 5, .3: 9, .5: 9, .64: 7, .70: 1.4, .72: .9}, crotch=9)
    o.puttees(stuff(wraps), (.64, .97), 9)
    c = sardari(o, coat)
    kit("gear").wear(o, "crossed cartridge belts", color=belts, one=False)
    return dict(legs=t, coat=c)


@look("tangestani", ("rifle", "persian", dict(beard="moustache", build="lean")), ("turban", dict(color="#cfc7b2")), ("leather sandal", "#5a3a22"), "martini henry", hint="belt of cartridges, dagger")
def l_tangestani(o, robe_="cotton #cdc4ae dirt=.45", legs="cotton #222225", band="cotton #8a6a3c", cloak="wool #5a4632", belts="tan"):
    """coast of Bushehr: long pale robe crossing in front, wide black trousers, sash and cartridge belts, brown cloak over one shoulder"""
    t = trousers(o, legs, "straight", ease={0: 6, .3: 10, .6: 12, 1: 12}, crotch=8, full=(1.18, 1.3), length=.93)
    c = kaftan(o, robe_, None, "calf", "wide", front="cross", vents=[(90, "thigh", 2), (-90, "thigh", 2)], flare=8, full=(1.08, 1.18, 1.22))
    seams(o, c)
    sash(o, band, height=13, bulk=1.4, arms=("jambiya",))
    kit("gear").wear(o, "crossed cartridge belts", color=belts, one=False)
    if cloak:
        patu(o, "shoulder", cloak, side=1)
    return dict(legs=t, coat=c)


# ---------------------------------------------------------------- Afghanistan
CHAPLI = ("leather sandal", "#6a4326")


@look("kuchi", ("staff", "pashtun", dict(beard="full")), "afghan", CHAPLI, "staff", hint="lead rope of the camel, long knife")
def l_kuchi(o, shirt_="cotton #b9b09a dirt=.5", legs="cotton #b9b09a dirt=.5", coat="suede #b58a4e", wool="#d8caa8", band="cotton #7a2a24", blanket="wool #7a2a24"):
    """nomad guide: embroidered sheepskin coat with half sleeves over the long shirt, wide trousers"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem="knee")
    sash(o, band, height=10, arms=("khyber",))
    c = postin(o, coat, wool, 4.6, "short")
    return dict(legs=t, shirt=s_, coat=c)


@look("ghilzai", ("musket", "pashtun", dict(beard="full", hair="black, to the shoulder")), "pathan", CHAPLI, "jezail", hint="matchlock, powder flask")
def l_ghilzai(o, shirt_=WHITE, legs=WHITE, vest="cotton #3a3026", band="cotton #6a5a40", needlework="silk #8a2a24"):
    """matchlock man: loose white shirt and trousers, dark waistcoat, belt with powder flask and pouches"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem=3.6)
    c = waskat(o, vest, needlework, 4.5, 7.5, ("boteh",), 7) if vest else None
    plaque_belt(o, "leather #4a2c1a wear=.6", "brass", n=9, size=1.1, hang_=(("bullet bag", -48), ("powder flask", 60), ("ram horn", -80)))
    return dict(legs=t, shirt=s_, coat=c)


@look("khyber|khyber knifeman", ("sword_shield", "afridi", dict(beard="full", build="wiry")), "afghan_dark", CHAPLI, "khyber", "dhal", hint="jezail on the back")
def l_khyber(o, shirt_="cotton #56606a dirt=.5", legs="cotton #b3aa94 dirt=.5", coat="suede #a87a42", wool="#cbbd9c", band="cotton #7a6a4c"):
    """hillman: indigo-grey shirt, sheepskin waistcoat, ragged turban, long knife"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem="knee")
    sash(o, band, height=11, bulk=1.3)
    c = postin(o, coat, wool, 7.0, None, gap=3)
    return dict(legs=t, shirt=s_, coat=c)


@look("lashkar", ("musket", "pashtun", dict(beard="long", age=45)), "afghan", CHAPLI, "jezail", hint="mixed weapons: jezail, axe, spear, sword")
def l_lashkar(o, shirt_="cotton #a89a7c dirt=.5", legs="cotton #cbc2ae dirt=.5", blanket="wool #5c4a38", band="cotton #4a5a48", border="wool #8a2a24"):
    """tribal levy: homespun shirt, blanket over the shoulder, knife in the sash"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem="knee")
    sash(o, band, height=12, arms=("pesh_kabz",), ends=20, at=50)
    patu(o, "cross", blanket, border)
    return dict(legs=t, shirt=s_)


@look("highland guard|amirs highland guard", ("line", "pashtun", dict(beard="full")), "durrani_lambskin", ("ankle boot", "#2a1d15"), "snider", hint="white belts, pouch, bayonet")
def l_highland(o, coat="scarlet", facing="yellow", tartan="shepherd_check", legs="cotton #d8d1c0 dirt=.4", belts="white"):
    """the Amir's regulars in copied Highland dress: red tunic, checked kilt over white trousers"""
    L = kit("wear_line")
    t = trousers(o, legs, "tunban", ease={0: 3, .3: 4, .6: 4.5, .9: 4.5}, crotch=3)
    k = o.skirt("kilt", pat(tartan), waist=8.2, hem="knee", pleats=(34, 1.6, 50, 310))
    c = L.tunic(o, coat, facing, rows=1, buttons=8, hem=6.7, flare=4)
    p, P, N = o.belt("waist", 5, "leather #ded6c4")
    o.put(join([box(.6, 6.2, 5, "brass wear=.4", .2).scale(CM)]), 0, 8.02, lift=.2)
    o.sling(1, -80, 7.3, 5.5, "leather #ded6c4")
    return dict(legs=t, kilt=k, coat=c)


@look("afghan regular|kabul gunner", ("crew_left", "pashtun", dict(beard="full")), "durrani_lambskin", ("ankle boot", "#2a1d15"), None, hint="mountain gun crew; with a snider: infantry")
def l_afghan_regular(o, coat="navy", facing="scarlet", legs="cotton #d3ccba dirt=.45", belt="leather #4a2c1a"):
    """the Amir's regulars and gunners about 1880: dark blue tunic, loose white trousers, lambskin cap"""
    L = kit("wear_line")
    t = trousers(o, legs, "tunban", ease={0: 3, .3: 4.5, .6: 5, .9: 5}, crotch=3)
    c = L.tunic(o, coat, facing, rows=1, buttons=7, hem=5.9, pipe="red")
    o.belt("waist", 5, stuff(belt))
    o.put(join([box(.6, 6.2, 5, "brass wear=.4", .2).scale(CM)]), 0, 8.02, lift=.2)
    return dict(legs=t, coat=c)


@look("ghulam|ghulam horseman", ("lancer", "afghan", dict(beard="full")), "durrani_helmet", ("persian boot", "#4a2f1e"), "neyze", "dhal", hint="carbine, sabre")
def l_ghulam(o, coat="wadded #7a3a2a gap=3", lining="cotton #b98f44", legs="wool #3a4458", band=None, edge="silk #c9a24a"):
    """bodyguard horseman: long quilted coat held by a shawl sash, high boots"""
    t = trousers(o, legs, "sarbaz", tuck=.60)
    c = chapan(o, coat, lining, "calf", edge, belt="waist", collar=0)
    sash(o, band or pat("boteh_blue"), height=14, bulk=1.6, ends=26, at=56)
    return dict(legs=t, coat=c)


@look("durrani chieftain|durrani chief", ("sabre", "afghan", dict(beard="full", age=45)), "durrani_helmet", ("persian boot", "#5a3420"), "shamshir", "dhal", hint="GUIDE_armour: mail, bazuband")
def l_durrani(o, coat="silk #7a2430", legs="silk #cbbd98", band=None, mail=True, cloak=None):
    """chieftain: mail and plate over a silk coat, arm guards, shawl"""
    t = trousers(o, legs, "sarbaz", tuck=.60)
    c = qaba(o, coat, "silk #c9a24a", "knee", "gold", None)
    if mail:
        kit("armour").mail_and_plate(o, style="bagtar", hem="seat")
        kit("armour").bazuband(o)
    sash(o, band or pat("boteh"), height=11, bulk=1.4, ends=28, at=50)
    return dict(legs=t, coat=c)


@look("jezailchi", ("musket", "pashtun", dict(beard="full", build="wiry")), "pathan", CHAPLI, "jezail", hint="forked rest, powder flask; kneels on a rock (fights=hunter)")
def l_jezailchi(o, shirt_="cotton #c3b99f dirt=.5", legs="cotton #d0c8b4 dirt=.5", coat="wool #6a5138", needlework="silk #b98a34", band="cotton #8a2f28"):
    """marksman with the long gun: loose shirt, brown choga over the shoulders, pouches and flask on the belt"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem="knee", needlework=needlework)
    plaque_belt(o, "leather #4a2c1a wear=.6", "brass", n=7, size=1.0, hang_=(("bullet bag", -50), ("powder flask", 62)))
    c = waskat(o, coat, needlework, 4, 7.4, ("horn", "boteh"), 7) if coat else None
    return dict(legs=t, shirt=s_, coat=c)


@look("ghazi", ("sword_shield", "pashtun", dict(beard="full", hair="black, to the shoulder")), ("turban", dict(color="#d9d3c2")), "bare", "talwar", "dhal", hint="green banner")
def l_ghazi(o, shirt_=WHITE, legs=WHITE, band="cotton #35593c", ragged=True):
    """fighter for the faith: all in white, green sash across breast and waist"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem=3.4, loose=1.15)
    sash(o, band, height=11, ends=34, at=48, arms=("pesh_kabz",))
    return dict(legs=t, shirt=s_)


@look("mangal|mangal rebel", ("rifle", "pashtun", dict(beard="full")), "pathan", CHAPLI, "lee metford", hint="cross-belts full of cartridges")
def l_mangal(o, shirt_="cotton #cfc7b4 dirt=.45", legs="cotton #cfc7b4 dirt=.45", coat="wool #6a6452", belts="brown"):
    """rebel of 1924: pale shirt, short drab coat, crossed cartridge belts"""
    t = trousers(o, legs, "tunban")
    s_ = perahan(o, shirt_, hem=3.7, belt="waist")
    c = waskat(o, coat, None, 3.5, 7.4) if coat else None
    kit("gear").wear(o, "crossed cartridge belts", color=belts, one=False)
    return dict(legs=t, shirt=s_, coat=c)


# ---------------------------------------------------------------- Kazakhs
KZ = ("kazakh boot", "#2f2018")


@look("eagle hunter|berkutchi", ("sabre", "kazakh", dict(beard="moustache", age=48)), "tymak", KZ, None, hint="golden eagle on the glove, wooden arm rest")
def l_eagle(o, coat=None, legs="suede #a87842", border=None, belt="leather #35221a", fur_="#6a4630", horns="silk #d2a648"):
    """hunter with the eagle: velvet coat with ram's horns and fur edges, belt with silver plaques, embroidered leather trousers"""
    t = shalbar(o, legs, tuck=.60)
    c = chapan(o, coat or "velvet #232b4a", "cotton #7a2a26", "knee", None, None, belt="waist", fur_=fur_, horns=horns, wide=.8, arm=(3.5, 4, 3))
    plaque_belt(o, belt, "silver", stone="glass #8a2018", n=15, size=1.6, hang_=(("bullet bag", -46), ("powder flask", 62)))
    return dict(legs=t, coat=c)


@look("myltyk|myltyk gunner", ("musket", "kazakh", dict(beard="thin")), "felt_kalpak", KZ, "tibetan matchlock", hint="fork rest, horn and bullet bag")
def l_myltyk(o, coat="striped #6a2a26,#c9a55a,#2f3a4a,#c9a55a w=2.6,.5,1.8,.5 base=cotton quilt=3.2", lining="cotton #b98f44", legs="suede #8a6238", belt="leather #3a2418"):
    """matchlock man of the horde: striped quilted coat, leather trousers in high boots, white felt hat"""
    t = shalbar(o, legs, tuck=.60)
    c = chapan(o, coat, lining, "knee", "cotton #26221f", belt="waist", wide=.85)
    plaque_belt(o, belt, "brass", n=11, size=1.1, hang_=(("bullet bag", -46), ("ram horn", 62), ("powder flask", -78)))
    return dict(legs=t, coat=c)


@look("naiza|naiza spearman", ("spear", "kazakh", dict(beard="thin")), "mongol", KZ, "naiza", hint="sword, round shield")
def l_naiza(o, coat="wadded #2c3a58 gap=3.4", cloak="broadcloth #3a4664", border=None, lining="cotton #b5512a", legs="suede #6a4a2e", studs=True):
    """guard with the long spear: blue quilted coat with steel plates, coat hung over the shoulders with ornamented borders"""
    t = shalbar(o, legs, tuck=.60)
    c = chapan(o, coat, "cotton #8a2c26", 4.3, "leather #3a2418", belt="waist", wide=.6, long=.97)
    if studs:
        plates(o, c)
    plaque_belt(o, "leather #35221a", "brass", n=12, size=1.2)
    k = None
    if cloak:
        k = chapan(o, cloak, lining, "calf", None, worn="shoulders")
        for e in ("front", "hem"):
            o.trim(k, e, stuff(border or pat("kazakh_border")), 6, inset=.2)
    return dict(legs=t, coat=c, cloak=k)


@look("aul guard|herdsman", ("club_shield", "kazakh", dict(beard="thin", age=38)), "tymak", ("valenki", "#5a5248"), "staff", hint="club (soyil), lasso (uurga)")
def l_aul(o, coat="suede #a98a5c", wool="#d6cab0", legs="wool #3a3632", band="cotton #7a2f26"):
    """herdsman: sheepskin coat with the wool inside, held by a cloth sash"""
    t = trousers(o, legs, "straight", tuck=.60)
    c = postin(o, coat, wool, 3.5, "long", needlework=None, belt="waist", collar=8)
    sash(o, band, height=7, bulk=1.2, ends=20, at=20, end_width=6)
    return dict(legs=t, coat=c)


@look("alash|alash foot", ("rifle", "kazakh", dict(beard="moustache")), "papakha", ("riding boot", "#1d1815"), "mosin 1891", hint="cartridge pouches, armband")
def l_alash(o, coat="wool #5f594a", legs="wool #4a483c", belt="leather #4a2c1a", band="cotton #ddd6c5"):
    """soldier of the Alash autonomy 1918: belted homespun coat, breeches in boots, lambskin cap, white armband"""
    t = trousers(o, legs, "breeches", tuck=.56)
    c = mintan(o, coat, None, 5.6, 4.2, 7, facing=None, button="horn #4a3a2a", flare=6, full=(1.02, 1.08, 1.12), lining="cotton #6a6250")
    p, P, N = o.belt("waist", 4.6, stuff(belt))
    for a in (22, -22):
        kit("gear").hang(o, "mosin pouch", a, 7.95)
    if band:
        o.band("LArm", .42, 8, stuff(band), label="armband")
    return dict(legs=t, coat=c)


@look("batyr", ("lancer", "kazakh", dict(beard="long moustache", build="strong")), "batyr", KZ, "naiza", "kalkan", hint="GUIDE_armour: mirror, mail; mace, sabre")
def l_batyr(o, coat="wadded #6a2420 gap=3.2", legs="suede #5a3f28", edge="silk #c99a3a", armour=True, belt="leather #35221a"):
    """champion: quilted coat, mail and round mirrors over it, belt with silver plaques"""
    t = shalbar(o, legs, tuck=.60)
    c = chapan(o, coat, "cotton #c99a3a", "knee", edge, belt="waist", wide=.7)
    if armour:
        A = kit("armour")
        A.mail_shirt(o, hem="seat", sleeve=.5)
        A.mirror(o)
    plaque_belt(o, belt, "silver", n=13, size=1.6)
    return dict(legs=t, coat=c)


@look("mergen", ("hunter", "kazakh", dict(beard="thin", age=50)), "malakhai", KZ, "berdan", hint="fork rest on the gun, binocular case, snow")
def l_mergen(o, fur_="#7d7260", legs="suede #7a5a38", belt="leather #35221a", over=None):
    """marksman and hunter: wolfskin coat with the fur outside, leather trousers, cartridge belt"""
    t = shalbar(o, legs, tuck=.60)
    c = postin(o, wool=fur_, hem="knee", outside=True, belt="waist", collar=7)
    p, P, N = plaque_belt(o, belt, "brass", n=9, size=1.1)
    return dict(legs=t, coat=c)


@look("rebel of 1916|sarbaz 1916", ("spear", "kazakh", dict(beard="moustache")), "felt_kalpak", KZ, "naiza", hint="forged sword, berdan rifle, banner")
def l_rebel(o, coat="cotton #4a4a52", legs="wool #3a342c", band="cotton #8a2f26", vest="velvet #2a2436"):
    """rebel: dark padded coat belted with red cloth, trousers in boots"""
    t = trousers(o, legs, "straight", tuck=.60)
    c = chapan(o, coat, "cotton #7a6a50", "knee", "cotton #1f1d1c", belt="waist", wide=.85)
    sash(o, band, height=8, bulk=1.2, ends=22, at=26, end_width=7)
    return dict(legs=t, coat=c)


@look("camel gunner|steppe gunner", ("crew_left", "kazakh", dict(beard="moustache")), "tymak", KZ, None, hint="linstock, sabre")
def l_camel_gunner(o, coat=None, legs="suede #7a5a38", cloak="felt #cabd9f"):
    """gunner of the camel gun: ikat coat, felt cloak"""
    t = shalbar(o, legs, tuck=.60)
    c = chapan(o, coat or pat("ikat_yellow"), "cotton #7a2a26", "knee", "silk #2a1a30", belt="waist", wide=.85)
    plaque_belt(o, "leather #35221a", "brass", n=11, size=1.2)
    k = kebenek(o, cloak) if cloak else None
    return dict(legs=t, coat=c, cloak=k)


# ---------------------------------------------------------------- Oman and Zanzibar
SANDAL = ("thong sandal", "#5a3a22")


@look("caravan guide", ("staff", "omani", dict(beard="full", age=45)), "omani", SANDAL, "staff", hint="walking gun, bundle, amulet")
def l_caravan(o, robe_=WHITE, cloak="wool #3a2f28", band=None, dagger="khanjar"):
    """guide of Tippu Tip's caravans: white kanzu, dark cloak with gold edge, dagger belt"""
    c = kanzu(o, robe_, belt="waist", hem="shin")
    khanjar_belt(o, dagger)
    k = bisht(o, cloak, hem="calf") if cloak else None
    return dict(coat=c, cloak=k)


@look("baluchi|baluchi guard", ("musket", "baluchi", dict(beard="full", hair="black, to the shoulder")), ("baluchi", dict(color="#8e2a22")), SANDAL, "omani matchlock", ("dhal", dict(back=())), hint="straight sword, powder bottles")
def l_baluchi(o, shirt_="cotton #cbc3ae dirt=.4", legs="cotton #cbc3ae dirt=.4", vest="striped #5a1f22,#c9a24a,#26304a w=1.6,.35,1.2 base=cotton", belt="leather #6a2a1c", arms="jambiya"):
    """hired soldier of the Sultan: long hair, wide trousers, girded shirt, red leather belts with cartridge boxes"""
    t = trousers(o, legs, "baluchi")
    s_ = perahan(o, shirt_, hem="knee")
    c = waskat(o, vest, "silk #c9a24a", 4, 7.6, ("boteh",), 7) if vest else None
    p, P, N = plaque_belt(o, belt, "silver", n=11, size=1.2, hang_=(("bullet bag", -52), ("powder flask", 64)))
    q, P, N = o.sling(1, -84, 7.4, 4.2, stuff(belt))
    o.string(boss(1.1, "silver"), P, N, 9, .04, .46)
    if arms:
        tuck_in(o, arms, at=6, z=7.9, lean=10, up=8, lift=.5)
    return dict(legs=t, shirt=s_, coat=c)


@look("omani|omani swordsman", ("sword_shield", "omani", dict(beard="full")), "omani", SANDAL, "kattara", "dhal_hide", hint="small round shield, spear")
def l_omani(o, robe_="cotton #b98f56 dirt=.4", cloth_=None, wrap="cotton #2c3450", bands=True):
    """swordsman of the interior: girded brown dishdasha, waist cloth, dagger belt, cloth over the shoulder"""
    c = kanzu(o, robe_, hem=3.2, belt="waist", piping="silk #7a2a28", tassel_=True)
    sash(o, wrap, height=13, bulk=1.2)
    khanjar_belt(o)
    patu(o, "shoulder", cloth_ or pat("shemagh_red" if False else "keffiyeh"), width=13, length=34, side=1)
    return dict(coat=c)


@look("swahili|swahili town guard", ("spear", "swahili", dict(beard="none", build="lean")), "kofia", "bare", "swahili_spear", hint="dagger, small shield")
def l_swahili(o, cloth_=None, over="cotton #ddd6c5 dirt=.35", vest=None, belt="leather #5a3420"):
    """guard of the coast towns: striped waist cloth, white cloth over one shoulder, embroidered cap"""
    k = futa(o, cloth_, hem="calf")
    m = o.mantle("shoulder_cloth", stuff(over), shoulder=1, hem="seat", flare=5, full=(1.06, 1.18, 1.28))
    o.belt("waist", 3.6, stuff(belt), label="belt")
    tuck_in(o, "jambiya", at=-10, z=7.95, lean=18, up=8, lift=.3)
    return dict(wrap=k, cloth=m)


@look("mathews|mathews regular|palace gunner", ("line", "swahili", dict(beard="none")), ("fez", dict(color="#9a2420")), ("ankle boot", "#1c1613"), "snider", hint="black belts, pouch, bayonet; Palace Battery: fights=crew_left")
def l_mathews(o, coat="linen #dcd6c8", facing="linen #dcd6c8", legs="linen #dcd6c8", belts="leather #1f1a17", pipe="#8f2720", stripe=None):
    """the Sultan's regulars under Lloyd Mathews: white drill uniform with red piping, red fez"""
    L = kit("wear_line")
    t = trousers(o, legs, "straight", stripe=stripe)
    c = mintan(o, coat, "broadcloth " + pipe if pipe else None, 5.9, 4.0, 6, facing=facing, flare=4, full=(1.02, 1.08, 1.06), lining="linen #c9c2b0", wrinkles=1.1)
    for s_ in (1, -1):
        o.pocket(c, s_ * 8.5, 9.35, 9.5, 10, 4, back=False)
    p, P, N = o.belt("waist", 4.8, stuff(belts))
    o.put(join([box(.6, 6, 4.8, "brass wear=.4", .2).scale(CM)]), 0, 8.02, lift=.2)
    kit("gear").hang(o, "cartridge box", -62, 7.9)
    kit("gear").hang(o, "cap pouch", 34, 7.95)
    return dict(legs=t, coat=c)


@look("omani rider|omani camel rider", ("rider", "bedouin", dict(beard="full", build="lean")), ("omani", dict(color="#2a3454")), "bare", "martini henry", hint="camel stick, water skin; camel: GUIDE_horse")
def l_omani_rider(o, robe_="cotton #8a7350 dirt=.5", cloth_="cotton #27304c", rounds=9):
    """camel rider of the interior: short girded shirt, indigo cloth across the breast, cartridge belt with the dagger"""
    c = kanzu(o, robe_, hem="knee", belt="waist", piping=None, slit=26)
    patu(o, "cross", cloth_, width=14)
    khanjar_belt(o, rounds=rounds)
    return dict(coat=c)


@look("muscat horseman", ("lancer", "omani", dict(beard="full")), "keffiyeh", SANDAL, "rumh", hint="mail shirt from GUIDE_armour, sword")
def l_muscat(o, robe_="cotton #cfc6b0 dirt=.4", cloak="wool #4a2f22", mail=True):
    """horseman of Muscat: mail over the white robe, brown cloak with gold hanging from the shoulders"""
    c = kanzu(o, robe_, hem="shin", belt="waist")
    if mail:
        kit("armour").mail_shirt(o, hem="seat", sleeve=.5)
    khanjar_belt(o)
    k = bisht(o, cloak, hem="calf", worn="shoulders") if cloak else None
    return dict(coat=c, cloak=k)


@look("ruga ruga", ("rifle", "nyamwezi", dict(beard="none", build="wiry")), "ruga_ruga", "bare", "dane gun", hint="powder horn, spear, knives")
def l_ruga(o, cloth_="cotton #a02a20 dirt=.4", wrap="cotton #8a2620 dirt=.45", skin_="pelt #b98a4a spots=#24160e", beads=True):
    """Mirambo's young fighters: red cloth over the shoulders like a cloak, red loin cloth, leopard skin, beads, bells"""
    A = kit("wear_africa")
    k = futa(o, wrap, hem=4.6, end=30, side=8)
    A.tails(o, (-70, -40, 70, 100, 150, 200), z=7.6, length=26)
    m = cloak(o, "red_cloth", cloth_, "cotton", hem=4.4, side=95, front=24, ease=2, flare=12, full=(1.1, 1.3))
    if skin_:
        q, P, N = o.sling(-1, 80, 7.5, 9, stuff(skin_), label="skin_band")
    o.belt("waist", 5.5, "leather #4a2c1a wear=.6")
    if beads:
        A.bead_strings(o, drops=(2, 4, 7))
    kit("wear_india").bells(o, "knees", n=9, r=1.3)
    g = kit("gear")
    g.hang(o, "powder horn", -52, 7.6)
    g.hang(o, "calabash", 80, 7.5)
    return dict(wrap=k, cloth=m)


@look("askari", ("line", "swahili", dict(beard="none")), "fez_askari", ("ankle boot", "#2a1d15", dict(legs="puttees")), "martini henry", hint="gear.wear \"zulu war 1879\" or a cartridge belt")
def l_askari(o, coat="cotton #8f7d58 dirt=.35", legs="cotton #8f7d58 dirt=.35", belt="leather #4a2c1a", rounds=True):
    """soldier of about 1895-1910: khaki drill jacket and knickerbockers, puttees, cartridge belt, fez"""
    t = trousers(o, legs, "breeches", tuck=.56)
    c = mintan(o, coat, None, 6.0, 3.6, 6, facing=None, button="brass", flare=4, full=(1.02, 1.08, 1.06), lining="cotton #7a6a4a", wrinkles=1.1)
    for s_ in (1, -1):
        o.pocket(c, s_ * 8.5, 9.35, 10, 11, 4.5)
    p, P, N = o.belt("waist", 6.5, stuff(belt))
    if rounds:
        kit("gear").cartridges(o, P, N, .10, .90, pitch=1.75)
    return dict(legs=t, coat=c)


@look("firqa", ("sniper", "omani", dict(beard="short", build="lean")), ("keffiyeh", dict(color="#6a6a4a")), "bare", "fal", hint="belt pouches, water bottle, bandolier")
def l_firqa(o, shirt_="cotton #6f6a4a dirt=.45", cloth_="cotton #2c3a4a dirt=.45", belt="canvas #6a6a48"):
    """fighter of the Dhofar hills, 1973: faded green shirt, dark waist cloth to the knee, webbing belt, headcloth"""
    k = futa(o, cloth_, hem="knee", end=0)
    c = mintan(o, shirt_, None, 6.6, 0, 6, belt=None, button="linen #5a553a", lining=None, neck=(7.5, 6), arm=(3, 4, 4), sleeve=.72, full=(1.06, 1.12, 1.08), wrinkles=1.2)
    o.collar(c, 2.5, 5.0, spread=.8)
    p, P, N = o.belt(7.6, 5.4, stuff(belt))
    g = kit("gear")
    for a in (34, 56, -34, -56):
        g.hang(o, "ammo pouch" if False else "web pocket", a, 7.62)
    g.hang(o, "canteen british", 110, 7.5)
    return dict(wrap=k, coat=c)


def plates(o, c, mt="steel wear=.5", w=5.2, h=7.0, cols=3, z=(9.55, 8.25), rows=3, label="plates"):
    """small steel plates sewn on the breast and back of a coat, four rivets each"""
    for back in (False, True):
        for i in range(rows):
            for j in range(cols):
                y = (j - (cols - 1) / 2) * (w + .7)
                zz = z[0] + (z[1] - z[0]) * i / max(rows - 1, 1)
                p, N = c.at(o.front(c, np.array([y * CM]), np.array([zz]), back), .05)
                q = box(.35, w, h, stuff(mt), .12)
                for a in (-1, 1):
                    for b in (-1, 1):
                        q = q + ball(.35, "brass", 8).move(.2, a * (w / 2 - .8), b * (h / 2 - .8))
                o.put(q.scale(CM), at=p[0], lift=.15, upright=.35, label=label)


# ================================================================ every function also takes a Soldier
def _open(fn):
    @functools.wraps(fn)
    def g(o, *a, **k):
        return fn(ready(o.__dict__.get("o", o)), *a, **k)
    return g


for _n, _f in list(globals().items()):
    if inspect.isfunction(_f) and _f.__module__ == __name__ and _n[0] != "_" and _n[:2] != "l_" and _n not in ("ready", "settle", "sew", "wear", "man") and next(iter(inspect.signature(_f).parameters), "") == "o":
        globals()[_n] = _open(_f)
