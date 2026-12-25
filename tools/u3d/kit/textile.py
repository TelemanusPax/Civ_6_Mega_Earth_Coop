"""Patterned cloth, badges, marks and flags. See GUIDE_textile.md.
cloth("black_watch") or cloth("serape", colors=[...], base="wool", size=60, wear=.4) gives a material name for every garment function.
Patterns are painted by textile_weave (woven), textile_print (printed, brocaded, dyed, embroidered), textile_camo, badges by textile_marks, flags by textile_flags;
each picture is painted once and kept in build/u3d/cache/textile. The clothes' uv is in units along and round the body, so sizes are real."""
import hashlib, importlib, inspect, json, math, os
import numpy as np
import bpy
from . import mat, textile_canvas as cv
from .core import Part, CM, grid, join, tube, lathe, rope
from .figure import OUT
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(OUT, "cache", "textile")
FLAGDIR = os.path.normpath(os.path.join(HERE, "..", "art", "flags"))
PAT, ALIAS, ART, FLAGS, SHAPE = {}, {}, {}, {}, {}
_HASH = {}
for _m in ("textile_weave", "textile_print", "textile_asia", "textile_native", "textile_camo", "textile_marks", "textile_flags"):
    if os.path.exists(os.path.join(HERE, _m + ".py")):
        _k = importlib.import_module("." + _m, __package__)
        _HASH[_k.__name__] = hashlib.md5(open(_k.__file__, "rb").read()).hexdigest()[:8]
        for _a, _b in (("PAT", PAT), ("ALIAS", ALIAS), ("ART", ART), ("FLAGS", FLAGS), ("SHAPE", SHAPE)):
            _b.update(getattr(_k, _a, {}))
# as in mat.cloth: roughness, sheen, threads, relief of the weave, nap
SURF = dict(broadcloth=(.93, .35, 220, .12, .35), brocade=(.55, .25, 200, .3, .15), hide=(.8, .15, 90, .2, .8), wool=(.95, .5, 170, .25, .5), felt=(.97, .45, 120, .3, .7), linen=(.85, .12, 120, .35, .3), cotton=(.85, .15, 150, .25, .3), canvas=(.88, .1, 60, .6, .25),
            silk=(.47, .35, 220, .05, .1), velvet=(.8, 1.0, 200, .1, .4), knit=(.95, .4, 34, 1.0, .6), sack=(.95, .1, 36, 1.0, .5), quilt=(.8, .2, 140, .25, .3), beads=(.38, .0, 1, 0, 0), leather=(.6, .02, 40, .0, .5), suede=(.95, .4, 40, .0, .9))
ROUND = dict(trunk=1.3, cape=1.8)                               # the uv of garment.py round the body: angle x this
ARM = 4.58                                                      # length of the arm, shoulder to wrist, in units
SLEEVE = 2 * math.pi * .5 / CM                                  # cm round a sleeve in the uv of garment.py (trunk 2.6 x, legs 1.5 x as much)


# ---------------------------------------------------------------- pictures on disk
class Pic:
    """a painted picture: color (file), maps (file or None: relief, gloss, metal), w, h in cm, alpha"""

    def __init__(self, stem, d):
        self.color, self.maps = stem + ".png", stem + "_m.png" if d["maps"] else None
        self.w, self.h, self.alpha, self.base = d["w"], d["h"], d["alpha"], d.get("base")


def _plain(v):
    """options in a form that always looks the same as text"""
    if isinstance(v, np.ndarray):
        return cv.hexa(v) if v.ndim == 1 and len(v) == 3 else v.round(4).tolist()
    if isinstance(v, dict):
        return tuple((k, _plain(v[k])) for k in sorted(v))
    if isinstance(v, (list, tuple)):
        return tuple(_plain(x) for x in v)
    return v


def paint(name, fn, base, /, **kw):
    """paints once: fn(**kw) -> Canvas; gives the Pic"""
    key = hashlib.md5(repr((_HASH.get(fn.__module__), fn.__name__, _plain(kw))).encode()).hexdigest()[:10]
    stem = os.path.join(CACHE, "%s_%s" % (name[:28], key))
    if not os.path.exists(stem + ".json"):
        c = fn(**kw)
        cv.save_png(stem + ".png", c.image())
        maps = any(x is not None and x.max() > 0 for x in (c.hi, c.gl, c.me))
        if maps:
            z = np.zeros((c.H, c.W), np.float32)
            cv.save_png(stem + "_m.png", np.dstack([z if x is None else x for x in (c.hi, c.gl, c.me)]))
        t = stem + ".%d" % os.getpid()
        json.dump(dict(w=c.w, h=c.h, alpha=c.al is not None, maps=bool(maps), base=base), open(t, "w"))
        os.replace(t, stem + ".json")
    return Pic(stem, json.load(open(stem + ".json")))


def names(kind="pattern"):
    """all names: kind pattern, badge or flag"""
    return sorted(dict(pattern={**PAT, **ALIAS}, badge=ART, flag=FLAGS)[kind])


def find(table, name, kind):
    if name not in table:
        import difflib
        raise ValueError("unknown %s '%s'. Similar: %s. All: textile.names('%s')" % (kind, name, ", ".join(difflib.get_close_matches(name, table, 6, .4)) or "-", kind))
    return table[name]


# ---------------------------------------------------------------- the look: mat.cloth with a picture instead of one colour
def surface(name, pic, kind="wool", at=(0, 0), turn=0.0, wear=.25, dirt=.25, fade=0.0, rough=None, seed=0, relief=1.0, marks=(), fit=False, scale=1.0, tone=None, size=None):
    """at: cm the pattern is shifted (round, up); fit: one picture on a uv from 0 to 1; size: (w, h) cm of the repeat"""
    n = mat.Net(name)
    r, sheen, dens, wb, fz = SURF.get(kind, SURF["wool"])
    r = r if rough is None else rough
    uv = n.put("ShaderNodeUVMap", {"uv_map": "UVMap"})
    mul = lambda c, f: n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=c, Scale=f)

    def image(file, vec, data=False, ext="REPEAT"):
        t = n.t.nodes.new("ShaderNodeTexImage")
        t.image, t.extension = bpy.data.images.load(file, check_existing=True), ext
        if data:
            t.image.colorspace_settings.name = "Non-Color"
        n.t.links.new(vec, t.inputs[0])
        return t.outputs

    def spot(x, y, deg, w, h):
        return n.put("ShaderNodeMapping", {"vector_type": "TEXTURE"}, Vector=uv, Location=(x, y, 0), Rotation=(0, 0, math.radians(deg)), Scale=(w, h, 1))
    alpha, hi, gl, me = None, None, None, None
    if pic is None:
        c = n.mix(0.0, mat.rgb(tone), mat.rgb(tone))
    else:
        w, h = size or (pic.w, pic.h)
        v = spot(0, 0, turn, 1, 1) if fit else spot(at[0] * CM, at[1] * CM, turn, w * CM, h * CM)
        o = image(pic.color, v, ext="EXTEND" if fit else "REPEAT")
        c, alpha = o[0], o[1] if pic.alpha else None
        if pic.maps:
            q = image(pic.maps, v, True, "EXTEND" if fit else "REPEAT")[0]
            hi, gl, me = (n.put("ShaderNodeSeparateColor", None, i, Color=q) for i in range(3))
    for m in marks:                                             # pictures printed, painted or sewn on at one place
        p = m["pic"]
        v = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=spot(*m["uv"], m["turn"], (-1 if m["flip"] else 1) * m["w"] * CM, m["w"] * p.h / p.w * CM), i1=(.5, .5, 0))
        o = image(p.color, v, ext="CLIP")
        f = o[1]
        if m["on"]:                                             # only on the trunk, or only on the sleeves
            s = n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.attr("rest"))
            z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest"))
            line = n.ramp(z, 7.0, 10.6, 3.15, 1.35, False)
            arm = n.math("GREATER_THAN", n.math("SUBTRACT", n.math("ABSOLUTE", s), line), 0)
            arm = n.math("MULTIPLY", arm, n.math("GREATER_THAN", z, 6.0))
            f = n.math("MULTIPLY", f, arm if m["on"] == "arm" else n.math("SUBTRACT", 1, arm))
            if m["side"]:
                f = n.math("MULTIPLY", f, n.math("GREATER_THAN", n.math("MULTIPLY", s, m["side"]), 0))
        f = n.math("MULTIPLY", f, n.ramp(n.noise(5, 5, .7, seed=seed + 7), .35, .5, 1 - m["worn"], 1)) if m["worn"] else f
        c = n.mix(f, c, o[0])
        if p.maps:
            q = image(p.maps, v, True, "CLIP")[0]
            hi = n.math("ADD", hi if hi is not None else 0.0, n.math("MULTIPLY", n.put("ShaderNodeSeparateColor", None, 0, Color=q), f))
    if fade:
        c = n.mix(fade * .6, c, (.40, .37, .31))
    big = n.noise(.55 * scale, 4, .6, seed=seed)
    fine = n.noise(9 * scale, 4, .7, seed=seed + 1)
    col = n.mix(n.ramp(big, .3, .7), mul(c, .84), mul(c, 1.12))
    col = n.mix(n.math("MULTIPLY", n.ramp(fine, .35, .75), .2), col, mul(c, .7))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, n.mix(.25, mul(c, 1.35), (.5, .46, .4)))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .45), col, mul(c, .5))
    col = mat.grime(n, col, dirt, seed)
    h = n.math("MULTIPLY", n.noise(60 * scale, 3, .7, seed=seed), .5 * fz)
    if wb and not fit:
        u = n.uv(1.0)
        h = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", n.wave(dens / 20, u, "X", .6), n.wave(dens / 20, u, "Y", .6)), .35 * wb), h)
    nm = n.bump(h, .35, .012)
    if hi is not None and relief:
        nm = n.bump(hi, min(1, .75 * relief), .011 * relief, nm)
    if kind == "quilt":
        a, b = (n.wave(1 / .45 / 2, n.uv(1.0, .785), k) for k in "XY")
        nm = n.bump(n.math("POWER", n.math("MULTIPLY", a, b), .35), .9, .09, nm)
    wr = n.noise(2.2 * scale, 5, .55, dist=.6, seed=seed + 5)
    nm = n.bump(wr, {"silk": .12, "beads": .06}.get(kind, .25), .1, nm)
    ro = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", fine, .5), .15), r, clamp=True)
    if gl is not None:
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", gl, max(r - .28, 0)), clamp=True)
    metal = 0.0
    if me is not None:
        metal = n.math("MULTIPLY", me, .8)
        ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", me, max(r - .38, 0)), clamp=True)
    kw = {} if alpha is None else dict(Alpha=alpha)
    if sheen:
        kw.update(Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Sheen_Tint=n.mix(.35, mul(c, 1.4), (.8, .8, .8)))
    return n.finish(col, ro, metal, nm, Specular_IOR_Level=.55 if kind in ("silk", "beads") else .25, **kw)


def _register(label, kind, key, fn):
    nm = "%s %s~%s" % (kind, label[:34], hashlib.md5(repr(key).encode()).hexdigest()[:8])

    def make(name):                                             # the mesh tools leave an empty material of the same name behind: it is replaced
        old = bpy.data.materials.get(name)
        if old:
            old.name = "old"
        m = fn(name)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    return mat.define(nm, make)


def _resolve(pattern, colors, kw):
    o = {}
    if pattern in ALIAS:
        pattern, o = ALIAS[pattern]
    fn, base = find({**PAT, **{k: 0 for k in ALIAS}}, pattern, "pattern")
    kw = {**o, **kw}
    if colors is not None:
        old = o.get("colors")
        kw["colors"] = {**(old or {}), **colors} if isinstance(colors, dict) else [c if c is not None else (old[i] if old is not None and i < len(old) else None) for i, c in enumerate(colors)] + list((old or ())[len(colors):])
    return pattern, fn, kw.pop("base", base), kw


def cloth(pattern, colors=None, base=None, size=None, wear=.25, dirt=.25, turn=0, at=(0, 0), fade=0.0, relief=1.0, rough=None, seed=0, marks=(), snap=True, scale=1.0, **kw):
    """material name of a patterned cloth. pattern: a name (textile.names()) or a colour "#7a1f22" (plain ground for marks);
    colors: list, None keeps the pattern's own colour at that place; base: kind of cloth (wool cotton linen silk brocade velvet felt canvas knit quilt beads leather);
    size: cm of one repeat across (None = real size); turn: degrees (90: upright stripes lie); at: cm it is shifted round the body and up;
    wear, dirt, fade 0..1; marks: list of mark(...); snap: small change of size so that the repeats meet round the sleeves; other options go to the painter"""
    marks = [q for m in marks for q in (m if isinstance(m, list) else [m])]
    for m in list(marks):                                       # a picture across the seam at the back is drawn at both ends of the uv
        if m["round"] and abs(m["uv"][0]) + m["w"] * CM * .75 > m["round"] / 2:
            marks.append(dict(m, uv=(m["uv"][0] - math.copysign(m["round"], m["uv"][0] or 1), m["uv"][1])))
    if pattern.startswith("#"):
        label, pic, tone, base = "plain", None, pattern, base or "wool"
        wh = None
    else:
        label, tone = pattern, None
        k, fn, b, kw = _resolve(pattern, colors, kw)
        base = base or b
        pic = paint(pattern, fn, b, **kw)
        f = size / pic.w if size else 1.0
        wh = [pic.w * f, pic.h * f]
        if snap and turn % 90 == 0:
            i = int(turn // 90 % 2)
            if wh[i] < SLEEVE / 1.9:
                g = SLEEVE / round(SLEEVE / wh[i]) / wh[i]
                wh = [x * g for x in wh]
    o = dict(kind=base, at=tuple(at), turn=turn, wear=wear, dirt=dirt, fade=fade, relief=relief, rough=rough, seed=seed, scale=scale, size=wh, tone=tone)
    key = (pic.color if pic else tone, sorted(o.items(), key=str), [(m["pic"].color, sorted((k, v) for k, v in m.items() if k != "pic")) for m in marks])
    return _register(label, base, key, lambda nm: surface(nm, pic, marks=marks, **o))


def art(name, /, **kw):
    """picture of a badge, crest or figure (textile.names("badge")) or flag"""
    if isinstance(name, Pic):
        return name
    if name in FLAGS:
        return Pic(flag_file(name, **kw)[:-4], dict(maps=False, w=100 * FLAGS[name][1], h=100, alpha=False))
    return paint(name, find(ART, name, "badge"), None, **kw)


def mark(what, /, at=(0, "chest"), w=20, turn=0, on="trunk", side=0, uv=None, worn=.35, flip=False, **kw):
    """a picture printed, painted or appliquéd on the cloth itself (follows every fold): for cloth(marks=[...]). at = (degrees round the body, height as name or units);
    on: trunk (coats, shirts, robes, skirts), cape (capes and ponchos), arm (at = degrees round the sleeve with 90 = outside, share of its length), leg; 180 = middle of the back; side: 1 / -1 only the left / right arm or half; w: cm; worn 0..1"""
    from .garment import Z
    if on == "arm" and uv is None and not side:                 # both sleeves; the right one is a mirror image in the uv
        return [mark(art(what, **kw), at=at, w=w, turn=turn, on=on, side=i, worn=worn, flip=flip) for i in (1, -1)]
    if uv is None:
        a = math.radians(at[0])
        b = a - math.pi if a > 0 else a + math.pi
        uv = (b * .5, 10 - at[1] * ARM) if on == "arm" else (b * .75, 10 - at[1] * 5.95) if on == "leg" else (a * ROUND[on], Z(at[1]))
        flip = flip != (on == "arm" and side < 0)
    return dict(pic=art(what, **kw), uv=(float(uv[0]), float(uv[1])), w=float(w), turn=float(turn), on=on if on in ("trunk", "arm") else None, side=side, worn=worn, flip=flip, round=ROUND.get(on, 0) * 2 * math.pi)


def picture(what, /, base="wool", wear=.2, dirt=.2, fade=0.0, relief=1.0, rough=None, **kw):
    """material that shows a badge or flag once on a uv from 0 to 1 (for your own panels, helmets, saddle cloths)"""
    p = art(what, **kw)
    o = dict(kind=base, wear=wear, dirt=dirt, fade=fade, relief=relief, rough=rough)
    return _register(what if isinstance(what, str) else "picture", base, (p.color, sorted(o.items(), key=str)), lambda nm: surface(nm, p, fit=True, **o))


# ---------------------------------------------------------------- parts of a garment in another cloth: for areas=[...]
def belt_zone(z0, z1, material):
    """(function, material) for areas=: everything between two heights (names or units)"""
    from .garment import Z
    a, b = Z(z0), Z(z1)
    return lambda P: np.maximum(a - P[:, 2], P[:, 2] - b), material


def border(hem, width, pattern, on="trunk", **kw):
    """(function, material) for areas=: a patterned border width cm high along the lower hem (height or name) of a robe, skirt or shirt; on="arm": round the end of the sleeves (hem = share of the arm)"""
    from .garment import Z
    k, fn, b, kw2 = _resolve(pattern, kw.pop("colors", None), {k: v for k, v in kw.items() if k not in ("wear", "dirt", "fade", "seed", "base")})
    p = paint(pattern, fn, b, **kw2)
    o = {k: v for k, v in kw.items() if k in ("wear", "dirt", "fade", "seed", "base")}
    f = width / p.h
    if on == "arm":
        z = 10 - hem * ARM
        m = cloth(pattern, size=p.w * f, at=(0, z / CM), snap=False, **{**kw2, **o})
        return lambda P: np.where(_arm(P) > 0, (hem - width * CM / ARM) - _arm_share(P), 1) * ARM, m
    z = Z(hem)
    m = cloth(pattern, size=p.w * f, at=(0, z / CM), snap=False, **{**kw2, **o})
    return lambda P: np.maximum(P[:, 2] - z - width * CM, _arm(P) * 1.0), m


def _arm(P):
    """> 0 on the arms (rest pose)"""
    return np.where(P[:, 2] > 6.0, np.abs(P[:, 1]) - np.interp(P[:, 2], [7.0, 10.6], [3.15, 1.35]), -1)


def _arm_share(P):
    from . import human
    A, B, C = (human.J0[k] * (1, 1, 1) for k in ("LArm", "LForearm", "LHand"))
    Q = np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1)
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    s, t = (Q - A) @ (B - A) / l1, (Q - B) @ (C - B) / l2
    return np.where(t > 0, l1 + t, np.minimum(s, l1)) / (l1 + l2)


def yoke(depth=22, steps=5, back=True):
    """function for areas=: the stepped yoke of an Inca tunic (point down), depth in cm"""
    def fn(P):
        y = np.abs(P[:, 1]) / CM
        s = np.floor(y / (depth / steps)) * (depth / steps)
        d = (10.55 - (depth - s) * CM) - P[:, 2]
        return np.where(P[:, 2] > 6, np.maximum(d, y * CM - 1.9), 1)
    return fn


def strip(pattern, width, thick=.3, turn=None, **kw):
    """material for straps, belts, slings, sashes (o.lay, o.belt, o.sling, o.sash width cm wide): the pattern lies in the middle of the strap; borders (taniko, tilet, cross_stitch, ribbonwork ...) run along it"""
    k, fn, b, kw2 = _resolve(pattern, kw.get("colors"), {k: v for k, v in kw.items() if k not in ("wear", "dirt", "fade", "seed", "base", "colors", "relief", "rough", "size")})
    p = paint(pattern, fn, b, **kw2)
    if "height" in inspect.signature(fn).parameters if turn is None else turn:
        return cloth(pattern, turn=90, at=(thick + width, 0), snap=False, **{**kw, "size": p.w * width / p.h})
    f = (kw.get("size") or p.w) / p.w
    return cloth(pattern, at=(thick + width / 2 - p.w * f / 2, 0), snap=False, **kw)


def flat_uv(o, label=None, back=False):
    """after o.poncho() or o.cape(): lays the pattern flat, as woven (stripes stay parallel over the arms instead of fanning out). Works on the last layer, or all layers called label.
    back=True: the sheet is right way round seen from behind (robes and blankets with a picture on the back); then place pictures with mark(what, on="", uv=(units to the right, height))"""
    for l in ([l for l in o.layers if l["label"] == label] if label else o.layers[-1:]):
        p = l["part"]
        if "base" not in p.at:
            continue
        B = p.at["base"][p.lv]
        own = np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
        cen = np.add.reduceat(B, p.fs[:-1]) / np.diff(p.fs)[:, None]
        front = cen[own, 0] > np.interp(cen[own, 2], [6, 9, 11], [.25, .2, .1])
        x, y, z = B.T
        a = np.abs(y)
        # over the shoulder line the way across the cloth is longer than y: it falls along the arm
        s = np.interp(a, [0, 1.3, 2.2, 3.2, 4.5], [0, 1.35, 2.75, 4.6, 7.0])
        top = 11.0
        p.uv = np.stack([np.sign(y) * s * (-1 if back else 1), np.where(front != back, z, 2 * top - z)], 1)
    return o


# ---------------------------------------------------------------- badges and bands sewn on
def _unit_uv(s):
    a = s.uv.min(0)
    s.uv = (s.uv - a) / np.maximum(np.ptp(s.uv, axis=0), 1e-6)
    return s


def patch(o, c, what, y=0, z="chest", w=8, back=False, turn=0, base="wool", lift=.1, thick=.16, label=None, wear=.2, dirt=.2, **kw):
    """badge, cross, crest or any picture sewn on the front (or back) of garment c: middle at sideways y (cm, + = his left) and height z, w cm wide"""
    from .garment import Z
    p = art(what, **kw)
    h = w * p.h / p.w
    r, k = max(4, int(h / 1.1) + 1), max(4, int(w / 1.1) + 1)
    U, V = np.meshgrid(np.linspace(-.5, .5, k) * w, np.linspace(-.5, .5, r) * h)
    a = math.radians(turn)
    U, V = U * math.cos(a) - V * math.sin(a), U * math.sin(a) + V * math.cos(a)
    B = o.front(c, (y + (-U if back else U)) * CM, Z(z) + V * CM, back)
    s = _unit_uv(o.panel(c, B, picture(p, base, wear, dirt), lift=lift, thick=thick, wear=False))
    o.layer(s, label or c.label + "_badge", None, False, grow=False)
    return s


def sleeve(o, c, what, t=.22, a=90, w=7, side=(1, -1), turn=0, base="wool", lift=.1, thick=.16, label=None, wear=.2, dirt=.2, **kw):
    """the same on the sleeves: middle at share t of the arm and a degrees round it (90 = outside); side 1 left, -1 right, (1, -1) both"""
    p = art(what, **kw)
    h = w * p.h / p.w
    r, k = max(4, int(h / 1.1) + 1), max(4, int(w / 1.1) + 1)
    out = []
    for s_ in np.atleast_1d(side):
        U, V = np.meshgrid(np.linspace(-.5, .5, k) * w, np.linspace(-.5, .5, r) * h)
        q = math.radians(turn * s_)
        U, V = U * math.cos(q) - V * math.sin(q), U * math.sin(q) + V * math.cos(q)
        rad = np.linalg.norm(o.on_arm(c, [t], [a], s_)[0] - o.on_arm(c, [t], [a + 180], s_)[0]) / 2
        B = o.on_arm(c, t - V * CM / ARM, a + np.degrees(U * CM / max(rad, .3)) * s_, s_)
        s = _unit_uv(o.panel(c, B, picture(p, base, wear, dirt), lift=lift, thick=thick, wear=False))
        o.layer(s, label or c.label + "_badge", None, False, grow=False)
        out.append(s)
    return out


def armband(o, c, material="wool #a01c1c", t=.3, height=9, side=1, what=None, w=None, lift=.12, thick=.2, slack=.25, label="armband", a=90, **kw):
    """cloth band round the sleeve of c; what: badge or letters in its middle (w cm wide), e.g. armband(o, c, "cotton #d8d2c0", what="title", text="LDV")"""
    if what is not None:
        m = mark(what, on="", uv=(0, 0), w=w or height * 1.2, worn=.1, **kw)
        tone = next((x for x in material.split() if x[0] == "#"), "#d8d2c0")
        material = cloth(tone, base=material.split()[0], marks=[m])
    out = []
    for s_ in np.atleast_1d(side):
        n, r = 41, max(5, int(height / 1.2))
        A = np.linspace(a - 180, a + 180, n)
        V = np.linspace(-.5, .5, r) * height
        B = o.on_arm(c, t - V[:, None] * CM / ARM, np.repeat((a + (A - a) * s_)[None], r, 0), s_)
        s = o.panel(c, B, material, lift=lift + slack, thick=thick, wear=False)
        s.uv = s.uv - (s.uv.min(0) + s.uv.max(0)) / 2
        o.layer(s, label, None, False, grow=False)
        out.append(s)
    return out


# ---------------------------------------------------------------- flags
def flag_file(name, /, **kw):
    """art/flags/<name>.png, painted when it is missing or its drawing has changed"""
    fn, ratio = find(FLAGS, name, "flag")
    f = os.path.join(FLAGDIR, name + ".png")
    tag = os.path.join(CACHE, "flag_%s_%s" % (name, _HASH.get(fn.__module__)))
    if not (os.path.exists(f) and os.path.exists(tag)):
        cv.save_png(f, fn().image()[..., :3])
        os.makedirs(CACHE, exist_ok=True)
        open(tag, "w").close()
    return f


def flag_mat(name, base="cotton", wear=.3, dirt=.3, fade=.1):
    """material showing the flag once on a uv from 0 to 1. Ships and tanks can use the text "picture file=flags/NAME.png" after flag_file(NAME)"""
    return picture(name, base, wear, dirt, fade)


def flag(name, hoist=90, fly=None, wave=1.0, droop=.25, base="cotton", pole=None, cut=None, torn=0.0, fringe=None, seed=0, wear=.3, dirt=.3, fade=.1, n=44, m=16, material=None):
    """waving flag as a free Part in units: hoist cm along the pole, which runs up +Z at the origin; the cloth flies to -X (turn it with .rot). fly: cm (None = correct proportions);
    droop 0..1 hangs down; pole = (length below, above, radius) cm adds a staff; cut "swallow", "point" or "" (None = as this flag was); torn 0..1 ragged fly end; fringe: material of a fringe; material: any cloth instead of the picture (then fly must be given)"""
    ratio = find(FLAGS, name, "flag")[1] if name else 1.5
    cut = SHAPE.get(name) if cut is None else cut
    L = (fly or hoist * ratio) * CM
    H = hoist * CM
    g = np.random.default_rng(seed)
    ph = g.uniform(0, 6, 4)
    u, v = np.linspace(0, 1, n)[None], np.linspace(0, 1, m)[:, None]
    end = 1.0
    if cut == "swallow":
        end = 1 - .3 * (1 - np.abs(2 * v - 1))
    elif cut == "point":
        end = 1 - .96 * np.abs(2 * v - 1)
    if torn:
        end = end * (1 - torn * .22 * np.abs(np.interp(v, np.linspace(0, 1, 23), g.random(23))))
    s = u * end
    a = droop * 1.25 * s ** .8                                  # the cloth sinks more and more below the level
    ds = np.diff(s, axis=1, prepend=0) * L
    x = np.cumsum(np.cos(a) * ds, 1)
    z = v * H * (1 - .05 * droop * s) - np.cumsum(np.sin(a) * ds, 1) * (.75 + .25 * (1 - v)) + .012 * H * np.sin(v * 9 + ph[3]) * s
    y = wave * L * (.050 * np.sin(s * 7.5 + v * 1.1 + ph[0]) * s ** .55 + .020 * np.sin(s * 15 + v * 2.3 + ph[1]) * s + .02 * np.sin(v * 5 + s * 3 + ph[2]) * s ** .7) * (1 + .8 * droop)
    x = x * (1 - .06 * wave)
    P = np.stack(np.broadcast_arrays(-x, y, z), -1)
    q = grid(P, mat=material or flag_mat(name, base, wear, dirt, fade), uv=np.stack(np.broadcast_arrays(s, v), -1), flip=True).solid(.11 * CM, 0)
    out = [q]
    if fringe:
        from .drapery import Drapery
        out.append(Drapery.fringe(P[:, -1], 5, fringe, (-1, 0, -.4), .5, .12, seed))
    e = np.linspace(-.02, 1.02, 5) * H
    out.append(tube(np.stack([0 * e, 0 * e, e], 1), 1.1 * CM, 10, "cotton #cfc8b4 dirt=.4"))
    if pole:
        lo, up, r = pole
        out.append(tube([(0, 0, -lo * CM), (0, 0, H * .5), (0, 0, H + up * CM)], r * CM, 14, "ash wear=.4"))
    return join(out)


def cockade(colors="france", r=3.0, button="brass", **kw):
    """ribbon rosette of a nation or in given colours (from the middle outwards), facing +x, size in cm as in hats.py"""
    from . import hats
    c = COCKADE.get(colors, colors) if isinstance(colors, str) else colors
    return hats.cockade(r, c.split(",") if isinstance(c, str) else c, button=button, **kw)


COCKADE = dict(france="#27406f,#b3262b,#e2ddd0", france_old="#e6e2d6", britain="#17181b", spain="#b3231f", spain_new="#b3231f,#d9a832,#b3231f", prussia="#17181b,#e2ddd0,#17181b", austria="#17181b,#d6a63a", russia="#17181b,#d07a26,#17181b", mexico="#2f6a40,#e2ddd0,#a8262a",
               usa="#17181b", colombia="#d9a832,#27406f,#b3262b", peru="#b3262b,#e2ddd0,#b3262b", brazil="#2f6a40,#d9a832", chile="#27406f,#e2ddd0,#b3262b", germany="#17181b,#e2ddd0,#b3262b", hungary="#2f6a40,#e2ddd0,#b3262b", argentina="#7fb0d0,#e2ddd0,#7fb0d0", ottoman="#b3231f,#e2ddd0")
