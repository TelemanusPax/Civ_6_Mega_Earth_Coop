"""European-type sailing ships, 1450-1870: hulls, spars, sails, rigging, flags. See GUIDE_sail.md.
All sizes are METRES in ship space: bow +X, port (left) +Y, up +Z, z = 0 is the waterline, x = 0 is amidships.
Places on the hull are (X, o): X along the ship, o = height amidships. The sheer (the rise towards both ends) is added by itself,
so a wale, a row of gun ports or a stripe is one number."""
import math, os
import numpy as np
from . import mat
from .core import *
from .figure import Figure, ROOT
from .sdf import Sculpt

RIGS = dict(                                                    # long: length of the game's model, water: how much the animations lower the hull, turn: the rest pose faces -X
    Frigate=dict(body="Body", long=63.0, water=1.15, turn=1, idle="Frigate_IdleA", guns=("CannonLeft", "CannonRight", "GFEDCBA")),
    PrivateerA=dict(body="Base", long=47.5, water=1.45, turn=1, idle="Privateer_IdleA", guns=("CannonLeft", "CannonRight", "FEDCBA")),
    Caravel=dict(body="Body", long=53.0, water=1.62, turn=0, idle="Caravel_IdleA", guns=(None, None, ("CannonFront%s", "CannonBack%s"))),
    IroncladA=dict(body="Body", long=31.2, water=.6, turn=1, idle="Ironclad_IdleA", guns=("CannonLeft", "CannonRight", "CBA")))


# ---------------------------------------------------------------- small helpers
def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def curve(rows, straight=False):
    """function through (key, value, ...) points, flat beyond the ends; straight = with corners"""
    r = np.asarray(sorted(rows), float)
    t = r if straight or len(r) < 3 else spline_table(r, 400)
    if r.shape[1] == 2:
        return lambda x: np.interp(x, t[:, 0], t[:, 1])
    return lambda x: tuple(np.interp(x, t[:, 0], t[:, k]) for k in range(1, r.shape[1]))


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def both(p):
    """the part and its mirror image on the other side"""
    return p + p.scale((1, -1, 1))


def skin(P, mt, uv=None, keep=None, flip=False, name=None):
    """surface over an array of points (rows, columns, 3); keep: mask of cells (rows-1, columns-1); mt: a name or an array of names per cell"""
    p = grid(P, uv=uv, flip=flip, mat=mt if isinstance(mt, str) else "x")
    if not isinstance(mt, str):
        a = np.asarray(mt).ravel()
        p.mats = list(dict.fromkeys(a.tolist()))
        p.mi = np.array([p.mats.index(x) for x in a.tolist()], int)
    return p if keep is None else p.keep(np.asarray(keep).ravel())


def bar(P, w, h=None, mt="oak", up=(0, 0, 1), cut=.18, scale=None, caps=True):
    """squared timber along points, crisp edges, grain along it; w across, h along up; cut: chamfer of the edges (0 = none, fewer triangles)"""
    h = w if h is None else h
    c = cut * min(w, h)
    a, b = w / 2, h / 2
    o = np.array([(a, -b), (a, b), (-a, b), (-a, -b)] if not cut else [(a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b), (a - c, -b)])
    P = np.asarray(P, float)
    u = np.asarray(up, float)
    if u.ndim == 1 and abs(unit(P[-1] - P[0]) @ unit(u)) > .98:
        u = np.array([1.0, 0, 0])
    T, S, N = frames(P, u)
    k = np.ones((len(P), 2)) if scale is None else np.asarray(scale, float).reshape(len(P), -1) * np.ones((1, 2))
    Q = P[:, None] + S[:, None] * (o[None, :, 0] * k[:, :1])[..., None] + N[:, None] * (o[None, :, 1] * k[:, 1:])[..., None]
    n = len(o)
    i = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1).ravel()    # every long face has its own points, so the edges stay sharp
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    g = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(o, -1, 0) - o, axis=1))])
    v = np.stack([g[:-1], g[1:]], 1).ravel()
    p = grid(Q[:, i], uv=np.stack(np.broadcast_arrays(d[:, None], v[None]), -1), mat=mt)
    p = p.keep(np.tile(np.arange(2 * n - 1) % 2 == 0, len(P) - 1))
    if caps:
        for e, r in ((0, -1), (-1, 1)):
            q = Part(Q[e], [tuple(range(n))[::r]], mat=mt, smooth=False)
            q.uv = o[q.lv]
            p = p + q
    return p


def brick(x, y, z, mt="oak", c=.012, center=True):
    """box with chamfered long edges, cheap: 28 triangles"""
    a = np.array([x, y, z], float)
    k = int(np.argmax(a))
    e = np.eye(3)[k]
    w, h = (y, z) if k == 0 else (x, z) if k == 1 else (y, x)
    p = bar([-e * a[k] / 2, e * a[k] / 2], w, h, mt, cut=min(c / min(w, h), .3), up=(0, 0, 1) if k < 2 else (1, 0, 0))
    return p if center else p.move(x / 2, 0, z / 2)


def line(a, b=None, r=.03, mt=None, sag=0.0, seg=5, n=None):
    """rope from a to b (or along the points a); sag in metres"""
    if b is None:
        P = np.asarray(a, float)
    else:
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0, 1, n or (2 if not sag else 7))[:, None]
        P = a + (b - a) * t - np.array([0, 0, 1.0]) * sag * 4 * t * (1 - t)
    return tube(P, r, seg, mt or TAR, caps=False)


def spar(P, r, mt=None, seg=12, caps=True):
    """round tapered pole through points with radii, grain along it"""
    p = tube(np.asarray(P, float), np.asarray(r, float), seg, mt or PINE, caps=caps)
    p.uv = p.uv[:, ::-1].copy()
    return p


def wood(c):
    """colour or material of a pole -> material"""
    return tim(c, pole)


def block(at, size=.2, d=(0, 0, 1), mt=None):
    """pulley block"""
    b = ball(1, mt or "wood #4a3220 scale=3", 8, (size * .5, size * .3, size * .62))
    f = frame(d)
    return b.xf(np.stack([f[:, 1], f[:, 2], f[:, 0]], 1)).move(*at)


# ---------------------------------------------------------------- materials (uv in metres)
def _xy(n, v):
    s = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=v).node.outputs
    return s[0], s[1], s[2]


def _rnd(n, a, b=0.0):
    return n.put("ShaderNodeTexWhiteNoise", {"noise_dimensions": "2D"}, 0, Vector=n.put("ShaderNodeCombineXYZ", X=a, Y=b))


def _stripes(n, x, w):
    """number of the strip of width w, and distance to its nearest edge"""
    q = n.math("DIVIDE", x, w)
    f = n.math("FRACT", q)
    return n.math("FLOOR", q), n.math("MULTIPLY", n.math("MINIMUM", f, n.math("SUBTRACT", 1, f)), w), f


def _own(fn):
    """turns fn(name, colour, **options) into a function that returns the name of a ready material"""
    def make(c="#808080", *a, **kw):
        kw.update(zip(fn.__code__.co_varnames[2:], a))
        nm = fn.__name__ + " " + c + "".join(" %s=%s" % (k, kw[k]) for k in sorted(kw))
        nm = nm if len(nm) < 60 else nm[:48] + "%08x" % (hash(nm) & 0xffffffff)
        if nm not in mat.DEFINED:
            mat.define(nm, lambda t: fn(t, mat.rgb(c), **kw))
            mat.make(nm)
        return nm
    make.__doc__, make.__name__ = fn.__doc__, fn.__name__
    return make


@_own
def planks(nm, c, w=.28, seam=.022, tone=.22, grain=.35, streak=.35, rough=.55, wear=.3, butt=6.5, pegs=0.0, gloss=0.0, weed="#4a5038", under="#8a7050", seed=0):
    """planked side or deck, bare or painted. w plank width, seam width of the dark joint, tone difference from plank to plank, streak rain and rust marks, pegs treenails, under: wood below worn paint"""
    n = mat.Net(nm)
    u, v, _ = _xy(n, n.uv(1.0))
    i, ev, fv = _stripes(n, v, w)
    s = n.math("ADD", u, n.math("MULTIPLY", _rnd(n, i, seed), butt * 3.7))
    j, eu, fu = _stripes(n, s, butt)
    sm = n.ramp(n.math("MINIMUM", ev, eu), seam * .3, seam * .8, 1, 0)
    t = _rnd(n, i, n.math("ADD", j, seed + .5))
    col = n.mix(t, mat.shade(c, 1 - tone), mat.shade(c, 1 + tone))
    g = n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", s, .5), Y=n.math("MULTIPLY", v, 9.0), Z=n.math("MULTIPLY", i, 3.3))
    fib = n.noise(2.4, 6, .65, vec=g, dist=.7)
    col = n.mix(n.math("MULTIPLY", n.ramp(fib, .42, .72), grain), col, mat.shade(c, .5))
    big = n.noise(.35, 5, .62, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(big, .4, .75), .3), col, mat.toward(mat.shade(c, 1.25), (.5, .47, .42), .25))
    if pegs:
        _, pu, _ = _stripes(n, u, .55)
        d = n.math("ADD", n.math("POWER", n.math("SUBTRACT", pu, .1), 2), n.math("POWER", n.math("SUBTRACT", ev, w * .26), 2))
        col = n.mix(n.math("MULTIPLY", n.ramp(d, .0002, .0005, 1, 0), pegs), col, mat.shade(c, .3))
    if streak:
        q = n.noise(1.3, 5, .7, vec=n.rest((1.6, 1.6, .16), seed + 2))
        col = n.mix(n.math("MULTIPLY", n.ramp(q, .5, .74), streak), col, mat.toward(mat.shade(c, .45), mat.rgb("#4a3a2c"), .5))
        q2 = n.noise(1.9, 5, .7, vec=n.rest((1.6, 1.6, .13), seed + 9))
        col = n.mix(n.math("MULTIPLY", n.ramp(q2, .56, .78), streak * .45), col, mat.toward(mat.shade(c, 1.5), (.6, .58, .52), .5))
    if wear:
        ch = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .03, .35), n.ramp(n.noise(5, 6, .75, seed=seed + 4), .36, .6))
        col = n.mix(n.math("MULTIPLY", ch, wear, clamp=True), col, mat.rgb(under))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(c, .18))
    wet = n.math("MULTIPLY", n.attr("wet", "Fac"), n.ramp(n.noise(.9, 5, .7, seed=seed + 6), .25, .65, .45, 1))
    col = n.mix(n.math("MULTIPLY", wet, .75), col, mat.toward(mat.shade(c, .5), mat.rgb(weed), .45))
    col = n.mix(n.math("MULTIPLY", sm, .8), col, mat.shade(c, .1))
    nm2 = n.bump(n.math("SUBTRACT", n.math("MULTIPLY", fib, .25), sm), .55, .05)
    ro = n.math("SUBTRACT", n.math("ADD", rough - .08, n.math("MULTIPLY", big, .2)), n.math("MULTIPLY", wet, .3), clamp=True)
    return n.finish(col, ro, 0, nm2, Coat_Weight=gloss, Coat_Roughness=.2)


@_own
def canvas(nm, c, w=.6, seam=.045, stain=.4, glow=.38, rough=.92, seed=0):
    """sailcloth: strips of width w sewn together, rain stains, light shining through (glow)"""
    n = mat.Net(nm)
    u, v, _ = _xy(n, n.uv(1.0))
    i, e, f = _stripes(n, u, w)
    sm = n.ramp(e, seam * .35, seam * .6, 1, 0)
    col = n.mix(_rnd(n, i, seed), mat.shade(c, .9), mat.shade(c, 1.07))
    a = n.noise(.22, 6, .62, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .42, .72), stain), col, mat.toward(mat.shade(c, .62), mat.rgb("#7a6242"), .4))
    st = n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", u, 2.2), Y=n.math("MULTIPLY", v, .16), Z=seed * 3.1)
    b = n.noise(1.0, 6, .7, vec=st, dist=.4)
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .5, .78), stain * .7), col, mat.toward(mat.shade(c, .6), mat.rgb("#6a5a48"), .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(.8, 7, .75, seed=seed + 3), .62, .74), stain * .5), col, mat.shade(c, .5))
    col = n.mix(n.math("MULTIPLY", n.attr("hem", "Fac"), .22), col, mat.shade(c, .62))
    thin = n.mix(n.math("MULTIPLY", sm, .55), col, mat.shade(c, .3))
    wr = n.noise(1.0, 5, .55, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", u, 1.5), Y=n.math("MULTIPLY", v, .5), Z=seed), dist=.8)
    nm2 = n.bump(n.math("ADD", n.math("MULTIPLY", sm, .12), n.math("MULTIPLY", wr, .8)), .35, .12)
    m = n.finish(n.mix(n.math("MULTIPLY", sm, .3), col, mat.shade(c, .5)), rough, 0, nm2, Sheen_Weight=.15, Specular_IOR_Level=.15)
    if glow:
        t = n.t.nodes.new("ShaderNodeBsdfTranslucent")
        n.set(t.inputs[0], thin)
        n.t.links.new(nm2, t.inputs["Normal"])
        x = n.t.nodes.new("ShaderNodeMixShader")
        x.inputs[0].default_value = glow
        n.t.links.new(n.shader.outputs[0], x.inputs[1])
        n.t.links.new(t.outputs[0], x.inputs[2])
        n.t.links.new(x.outputs[0], n.out.inputs[0])
    return m


@_own
def copper(nm, c, w=1.2, h=.36, green=.45, seed=0):
    """copper plates of a ship's bottom, brown to green"""
    n = mat.Net(nm)
    u, v, _ = _xy(n, n.uv(1.0))
    i, ev, _ = _stripes(n, v, h)
    j, eu, _ = _stripes(n, n.math("ADD", u, n.math("MULTIPLY", i, w * .5)), w)
    sm = n.ramp(n.math("MINIMUM", ev, eu), .008, .022, 1, 0)
    col = n.mix(_rnd(n, i, j), mat.shade(c, .6), mat.shade(c, 1.2))
    a = n.noise(.8, 6, .7, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .42, .68), green), col, mat.rgb("#5f8a78"))
    col = n.mix(n.math("MULTIPLY", sm, .7), col, mat.shade(c, .15))
    return n.finish(col, n.math("ADD", .3, n.math("MULTIPLY", a, .4)), n.ramp(a, .4, .7, .8, .2), n.bump(sm, -.4, .02))


@_own
def pane(nm, c, warm=0.0):
    """window glass seen from outside: dark, with a wavy shine; warm = lamp light inside"""
    n = mat.Net(nm)
    a = n.noise(1.4, 3, .5)
    col = n.mix(a, mat.shade(c, .5), mat.shade(c, 1.6))
    kw = dict(Emission_Color=mat.rgb("#ffb65c") + (1,), Emission_Strength=warm) if warm else {}
    return n.finish(col, .08, 0, n.bump(n.noise(1.1, 2, .4), .25, .05), Specular_IOR_Level=.8, Coat_Weight=.6, Coat_Roughness=.03, **kw)


@_own
def pole(nm, c, grain=.45, rough=.42, gloss=.25, wear=.25, seed=0):
    """scraped and oiled (or painted) spar: grain, checks and dark patches along it"""
    n = mat.Net(nm)
    u, v, _ = _xy(n, n.uv(1.0))
    q = lambda a, b, s: n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", u, a), Y=n.math("MULTIPLY", v, b), Z=s)
    a, b = n.noise(1.0, 6, .7, vec=q(.7, 16, seed), dist=.5), n.noise(1.0, 4, .6, vec=q(.35, 1.6, seed + 3))
    col = n.mix(n.ramp(b, .3, .7), mat.shade(c, .78), mat.shade(c, 1.18))
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .45, .75), grain), col, mat.shade(c, .42))
    ck = n.ramp(n.noise(1.0, 3, .5, vec=q(.5, 9, seed + 7), dist=.3), .7, .76)
    col = n.mix(n.math("MULTIPLY", ck, .6), col, mat.shade(c, .15))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(3, 6, .75, seed=seed), .55, .7), wear), col, mat.toward(mat.shade(c, 1.5), (.45, .38, .3), .4))
    return n.finish(col, n.math("ADD", rough - .06, n.math("MULTIPLY", b, .14)), 0, n.bump(n.math("SUBTRACT", n.math("MULTIPLY", a, .4), ck), .4, .02), Coat_Weight=gloss, Coat_Roughness=.25)


@_own
def motif(nm, c, c2="#d8c890", c3="", kind="diamond", w=.9, h=.6, wear=.3, seed=0):
    """painted pattern of old ships on a band whose uv starts at its lower edge: kind diamond, chevron, stripe (slanting), check, wave, zigzag. w, h size of one repeat"""
    n = mat.Net(nm)
    u, v, _ = _xy(n, n.uv(1.0))
    x = n.math("FRACT", n.math("DIVIDE", u, w))
    y = n.math("FRACT", n.math("DIVIDE", v, h))
    tri = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MULTIPLY", x, 2), 1))
    ty = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MULTIPLY", y, 2), 1))
    e = .02
    if kind == "diamond":
        f = n.ramp(n.math("ADD", tri, ty), 1 - e, 1 + e)
    elif kind == "chevron":
        f = n.ramp(n.math("FRACT", n.math("ADD", n.math("DIVIDE", u, w), n.math("MULTIPLY", ty, .5))), .5 - e, .5 + e)
    elif kind == "stripe":
        f = n.ramp(n.math("FRACT", n.math("ADD", n.math("DIVIDE", u, w), y)), .5 - e, .5 + e)
    elif kind == "check":
        f = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.ramp(x, .5 - e, .5 + e), n.ramp(y, .5 - e, .5 + e))), .4, .6)
    elif kind == "wave":
        f = n.ramp(n.math("SUBTRACT", y, n.math("ADD", .5, n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", n.math("DIVIDE", u, w), 6.2832)), .3))), -e, e)
    else:
        f = n.ramp(n.math("SUBTRACT", y, tri), -e, e)
    col = n.mix(f, c, mat.rgb(c2))
    if c3:
        col = n.mix(n.ramp(n.math("ADD", tri, ty), .45, .4), col, mat.rgb(c3))
    a = n.noise(.5, 6, .7, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .5, .75), .4), col, mat.rgb("#4a3a2c"))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(4, 6, .75, seed=seed), .55, .7), wear), col, mat.rgb("#8a7050"))
    return n.finish(col, .6, 0, n.bump(n.noise(6, 4, .6), .15, .02))


TAR, HEMP = "rope #1f1914 scale=2", "rope #9a835c scale=2"
BLACK, IRON, GILT = "paint #1d1c1c under=wood wear=.25 dirt=.1 scale=2 streak=.1", "iron #2a2825 rough=.6 scale=3", "gold #c8963a rough=.34 scale=3 tarnish=.35"
def timber(c, **kw):
    """plain timber or painted moulding: planks() without seams"""
    return planks(c, **{**dict(w=9, butt=90, tone=.1), **kw})


def tim(m, f=None, **kw):
    """a colour becomes painted timber, a material stays as it is"""
    return (f or timber)(m, **kw) if m.startswith("#") else m


PINE = pole("#a87038")
DECK = planks("#b59a6c", w=.2, seam=.02, tone=.12, grain=.3, streak=0, wear=0, butt=5.5, rough=.75)
CLOTH = canvas("#cfc3a4")
DARK = "plain #070606 rough=1 bumpy=0 var=0"


# ---------------------------------------------------------------- the ship: shape of the hull and collection of parts
class Ship:
    """s = Ship("Hermione", "Frigate", L=44.2, B=11.2, D=4.9, long=66); s.lines(...); s.hull(...); ...; return s.figure()
    L hull length (stem to sternpost on the gun deck), B beam, D draught, long: length over all (bowsprit to boom end), which fills the length of the game's model"""

    def __init__(s, name, rig="Frigate", L=44.2, B=11.2, D=4.9, long=None):
        s.name, s.model, s.R = name, rig, RIGS[rig]
        s.L, s.B, s.D = L, B, D
        s.k = s.R["long"] / (long or L * 1.45)
        s.u = .95 / s.k                                         # size of mesh cells: coarser for large ships
        s.parts, s.place, s.masts, s.yards, s.sails, s.decks, s.stayline = {}, {}, {}, {}, {}, [], {}
        s.xa, s.xf = -L / 2, L / 2
        s.lines()

    # ---- collecting
    def add(s, part, label="hull", bone=None):
        """a part in metres; without a bone it belongs to the hull. Parts with weights keep them"""
        for p in part if isinstance(part, (list, tuple)) else [part]:
            if p is not None and len(p.v):
                s.parts.setdefault(label, []).append(p.skin(bone or s.R["body"]) if bone or not p.w else p)
        return s

    def units(s, P):
        t = -1.0 if s.R["turn"] else 1.0
        return (np.asarray(P, float) - (s.mid, 0, 0)) * s.k * (t, t, 1) + (0, 0, s.R["water"])

    def figure(s, fig=None, mid=None):
        """hands everything to a Figure (a new one, or an existing one of another builder)"""
        x = np.concatenate([p.v[:, 0] for q in s.parts.values() for p in q])
        s.mid = (x.min() + x.max()) / 2 if mid is None else mid
        f = fig or Figure(s.name, s.model, place={b: tuple(s.units(p)) for b, p in s.place.items()})
        sag = {b: d for b, d in drift(s.model, s.R["body"], s.R["idle"]).items() if b.startswith("Sail")} if s.sails and fig is None else {}
        for label, q in s.parts.items():
            p = join(q)
            p.at["rest"] = p.v * 2.5
            p.v = s.units(p.v)
            for b in p.w:                                       # so that the sails have their modelled shape in the middle of the idle animation
                if b in sag:
                    p.v = p.v - p.w[b][:, None] * sag[b]
            f.add(p, label)
        if fig is None:
            f.show = dict(ground="sea", anim=s.R["idle"])
        return f

    # ---- shape
    def lines(s, sheer=(.6, 1.0), x0=0.0, flat=(-.06, .08), breadth=None, full=.5, tumble=None, bow=None, stem=None, stern=None, post=None, top=None, drag=0.0, sid=.17, wale=1.2):
        """the shape. All heights o are those amidships.
        sheer: rise of the lines at stem and stern; x0: place of the lowest point (part of L); flat: the part of L with full breadth
        breadth: height of the greatest beam; full: 0 sharp floor (clipper) .. 1 boxy (merchantman); tumble: [(o, metres narrower on each side)] above it
        bow: [(o, a, b)] roundness of the bow at several heights: a 1.5 long and fine .. 3.5 full, b 1.1 pointed .. .5 round
        stem: [(o, metres forward of the stem)]; stern: [(o, breadth of the stern as part of the full breadth, k 1.4 long run .. 3 short)]
        post: [(o, metres aft of the sternpost, negative = aft)]: post, counter and raking stern; top: [(from X, height of the rail)] from stern to bow, or a function
        drag: how much deeper the stern lies; sid: half thickness of stem and keel; wale: from this height on the lines follow the whole sheer"""
        L, D = s.L, s.D
        s.sheer, s.xs, s.flat, s.full = sheer, x0 * L, (flat[0] * L, flat[1] * L), full
        s.ob = .08 * D if breadth is None else breadth
        s.drag, s.sid, s.o1 = drag, sid, wale
        T = top or [(-99, L * .11), (-.16 * L, L * .1)]
        s.top = T if callable(T) else (lambda X, T=T: T[0][1] + sum((b[1] - a[1]) * smooth((np.asarray(X, float) - b[0]) / (b[2] if len(b) > 2 else 1.0) + .5) for a, b in zip(T[:-1], T[1:])))
        s.steps = [] if callable(T) else [(t[0], t[2] if len(t) > 2 else 1.0) for t in T[1:]]
        H = max(float(np.max(s.top(np.linspace(s.xa, s.xf, 60)))), 1.0)
        s.H0 = H
        s._tum = curve(([(s.ob, 0)] + [t for t in tumble]) if tumble else [(s.ob, 0), (s.ob + (H - s.ob) * .5, s.B * .025), (H, s.B * .085)])
        s._bow = curve(bow or [(-D, 1.5, 1.15), (-.5 * D, 1.9, .85), (0, 2.3, .66), (.3 * H, 2.8, .54), (.6 * H, 3.0, .5), (H, 3.0, .5)])
        if stem is None:
            zc, R = .5 * H, .9 * D
            stem = [(o, -R * (1 - math.sqrt(max(0, 1 - max(0, (zc - o) / (zc + D)) ** 2))) + max(0, o - zc) * .12) for o in np.linspace(-D, H, 24)]
        s._stem = curve(stem)
        s._stern = curve(stern or [(-D, 0, 1.4), (-.4 * D, .0, 1.6), (0, .02, 2.0), (.17 * H, .08, 2.4), (.3 * H, .28, 2.9), (.4 * H, .56, 3.0), (.46 * H, .64, 2.9), (H, .62, 2.8)])
        s._post = curve(post or [(-D, .5), (.42 * H, 0), (.45 * H, -.7), (.52 * H, -1.2), (.62 * H, -1.6), (H, -2.6)], True)
        r = max(.3 * L, 2.2 * -min(float(s._stem(-D)), 0))
        s.xc, s.xq = s.xf - min(r, .55 * L), s.xa + .14 * L

    def S(s, X):
        """sheer at X"""
        X = np.asarray(X, float)
        return np.where(X > s.xs, s.sheer[0] * np.clip((X - s.xs) / (s.xf - s.xs), 0, 1.2) ** 2, s.sheer[1] * np.clip((s.xs - X) / (s.xs - s.xa), 0, 1.2) ** 2)

    def H(s, X, o, out=0.0):
        """point on the port side; out: metres off the surface"""
        X, o = np.broadcast_arrays(np.asarray(X, float), np.asarray(o, float))
        X = np.clip(X, s.xa, s.xf)
        x = X + s._stem(o) * np.clip((X - s.xc) / (s.xf - s.xc), 0, 1) ** 2 + s._post(o) * np.clip((s.xq - X) / (s.xq - s.xa), 0, 1) ** 2
        z = np.where(o >= 0, o + s.S(X) * np.clip(o / s.o1, 0, 1), o * (s.D - s.drag * X / s.L) / s.D)
        h = np.clip((s.ob - o) / (s.ob + s.D), 0, 1)
        ym = s.B / 2 * (1 - h ** (1.6 + 1.8 * s.full)) ** (1 / (1.3 + 1.7 * s.full)) - s._tum(o) * (o > s.ob)
        a, b = s._bow(o)
        q, k = s._stern(o)
        tf, ta = np.clip((X - s.flat[1]) / (s.xf - s.flat[1]), 0, 1), np.clip((s.flat[0] - X) / (s.flat[0] - s.xa), 0, 1)
        y = s.sid + np.maximum(ym - s.sid, 0) * np.maximum(1 - tf ** a, 0) ** b * (1 - (1 - q) * ta ** k)
        P = np.stack([x, y, z], -1)
        return P + s.N(X, o) * np.asarray(out)[..., None] if np.any(out) else P

    def N(s, X, o):
        """outward direction on the port side"""
        e = .03
        X = np.asarray(X, float)
        return unit(np.cross(s.H(X, np.asarray(o) + e) - s.H(X, np.asarray(o) - e), s.H(X + e, o) - s.H(X - e, o)))

    def side(s, X, o, out=0.0, level=True):
        """4x4 frame on the port side: x forward along the planks, y outward, z up"""
        t, n = unit(s.H(X + .05, o) - s.H(X - .05, o)), s.N(X, o)
        if level:
            t, n = unit(t * (1, 1, 0)), unit(n * (1, 1, 0))
        u = unit(np.cross(t, n))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(n, u), n, u, s.H(X, o, out)
        return m

    def inner(s, X, o, t=.3):
        """half breadth inside the planking"""
        return s.H(X, o)[..., 1] - t

    def z(s, X, o):
        return float(s.H(X, o)[..., 2])

    def oz(s, X, z):
        """the o of the place on the side at X that lies z metres above the water"""
        o = np.linspace(-s.D, s.H0 * 1.4, 90)
        return float(np.interp(z, s.H(np.full(90, float(X)), o)[:, 2], o))

    # ---- shell
    def hull(s, paint=(("#8a6540", 99),), ports=(), marks=(), bottom=None, thick=.28, inside="#8c2a20", cap="#3a2a1c", rows=.6, stem=.25):
        """planked sides with real gun ports, stem, keel, rudder and cap rail.
        paint: [(colour or material, up to height o)] from the bottom upwards; bottom: material below the water; ports: rows made by ports(...); marks: extra heights o where the mesh gets a line
        inside: colour inside the bulwarks and of the port edges; cap: colour of the rail on top; rows: height of the mesh cells; stem: how far the stem stands over the rail"""
        s.thick, s.ports = thick, list(ports)
        s.inside = tim(inside, planks, w=.22, streak=.1)
        s.paint = [(tim(c, planks), o) for c, o in paint]
        cuts = sorted({round(a + d * k, 3) for a, w in s.steps for d, k in ((w * .5, i / 3) for i in range(-3, 4))})
        base = [x for x in s.spacing() if all(abs(x - c) > .3 for c in cuts)]
        s.X = np.array(sorted(set(base) | set(cuts)))
        ls = sorted({round(o, 3) for _, o in s.paint if o < s.H0} | {round(e, 3) for p in ports for e in (p["o"], p["o"] + p["h"])} | {round(m, 3) for m in marks})
        ls = [o for i, o in enumerate(ls) if i == 0 or o - ls[i - 1] > .035] + [s.H0]
        lo = min(ls[0], .1)
        side = [bottom or s.paint[0][0]] + [m for m, _ in s.paint]
        ends = np.array([lo - 1e-6] + [o for _, o in s.paint])
        s.holes = lambda X, o: np.any([(np.abs(X - x) < p["w"] / 2) & (o > p["o"]) & (o < p["o"] + p["h"]) for p in s.ports for x in p["x"]] + [np.zeros(np.shape(X), bool)], 0)
        s.O = [-s.D]
        for a, b in zip([-s.D, lo] + [o for o in ls if o > lo + .01][:-1], [lo] + [o for o in ls if o > lo + .01]):
            n = max(1, int(round((b - a) / rows / s.u)))        # one strip of the side between two lines
            O = -s.D + (lo + s.D) * (1 - np.cos(np.pi / 2 * np.arange(8) / 7)) if a == -s.D else a + (b - a) * np.arange(n + 1) / n
            s.O += list(O[1:])
            X = s.columns(a, b)
            ot = np.minimum(O[:, None], s.top(X)[None])
            keep = ((ot[1:, :-1] - ot[:-1, :-1] > 1e-4) | (ot[1:, 1:] - ot[:-1, 1:] > 1e-4)) & ~s.holes((X[:-1] + X[1:])[None] / 2 * np.ones((len(O) - 1, 1)), (O[:-1] + O[1:])[:, None] / 2 * np.ones((1, len(X) - 1)))
            if not keep.any():
                continue
            m = side[min(int(np.searchsorted(ends, (a + b) / 2)), len(side) - 1)]
            q = skin(s.H(X[None], ot), m, np.stack(np.broadcast_arrays(X[None], s.girth(O)[:, None]), -1), keep, flip=True)
            q.at["wet"] = np.clip(1 - q.v[:, 2] / .55, 0, 1) ** 1.5
            s.add(both(q))
        s.O = np.array(s.O)
        s.backbone(bottom or s.paint[0][0], up=s.paint[0][0] if bottom else None, over=stem)
        s.rail(cap)
        for p in s.ports:
            s.port(p)
        return s

    def spacing(s, e=.012, far=2.6):
        """columns of the mesh: close together where the side is curved; e: error in metres"""
        x = np.linspace(s.xa, s.xf, 500)
        d = np.full(500, 1 / (far * s.u))
        for o in (-.35 * s.D, 0, .35 * s.H0, .7 * s.H0, .95 * s.H0):
            P = s.H(x, o)
            g = np.linalg.norm(np.gradient(P, x, axis=0), axis=1)
            k = np.linalg.norm(np.gradient(unit(np.gradient(P, axis=0)), axis=0), axis=1) / np.maximum(g * (x[1] - x[0]), 1e-6)
            d = np.maximum(d, np.minimum(np.sqrt(k / (8 * e * s.u)) * g, 3.0 / s.u))
        c = np.concatenate([[0], np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(x))])
        return np.interp(np.linspace(0, c[-1], int(np.ceil(c[-1])) + 1), c, x)

    def columns(s, a, b, x0=-1e9, x1=1e9):
        """columns for a strip of the side from height a to b: the common ones and the edges of the ports in it"""
        gaps = [(x - p["w"] / 2, x + p["w"] / 2) for p in s.ports for x in p["x"] if p["o"] < b - 1e-3 and p["o"] + p["h"] > a + 1e-3]
        cut = [round(e, 3) for g in gaps for e in g]
        X = [x for x in s.X if x in (s.X[0], s.X[-1]) or (all(abs(x - c) > .16 for c in cut) and not any(p < x < q for p, q in gaps))]
        X = np.array(sorted(set(X) | set(cut)))
        return X[(X > x0) & (X < x1)]

    def girth(s, o):
        """length round the section amidships, for the planks"""
        t = np.linspace(-s.D, s.H0, 300)
        g = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(s.H(np.zeros(300), t), axis=0), axis=1))])
        return np.interp(o, t, g)

    def backbone(s, mt, front=.38, rudder=True, up=None, over=.25):
        """stem, keel, sternpost and rudder; mt: below the water, up: above it"""
        up = up or (s.paint[1][0] if len(s.paint) > 1 else mt)
        o = np.linspace(-s.D, float(s.top(s.xf)) + over, 24)
        F = s.H(s.xf, np.minimum(o, s.H0))
        F[:, 2] += np.maximum(o - s.H0, 0)
        F = F[:, [0, 2]]
        t = unit(np.gradient(F, axis=0))
        s.stemline = F + np.stack([t[:, 1], -t[:, 0]], 1) * front
        zk = lambda x: -(s.D - s.drag * x / s.L)
        ow = s.wing()
        A = s.H(s.xa, np.linspace(-s.D, ow, 7))[:, [0, 2]]
        x = np.linspace(F[0, 0] - .4, A[0, 0] - .25, 12)
        C = np.concatenate([F[::-1], np.c_[x, zk(x)]])          # down the stem and aft along the keel
        t = unit(np.gradient(C, axis=0))
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        C = C + n * (front / 2 - .12)
        z3 = lambda q: np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]]
        it = [bar(z3(C), s.sid * 2, front + .24, mt, up=z3(n)), bar(z3(A - (.16, 0)), s.sid * 2, .5, mt, up=(-1, 0, 0))]
        if rudder:
            a, b = A[0] - (.42, .2), A[-1] - (.42, 0)
            h = b[1] - a[1]
            f = np.array([0, .04, .14, .3, .4, .43, .6, .8, 1, 1 + .5 / h])
            w = np.array([.15, .165, .165, .15, .135, .105, .095, .085, .075, .07]) * h
            P = a + (b - a) * f[:, None]
            it.append(bar(z3(P - np.c_[w / 2, 0 * w]), s.sid * 1.6, 1.0, mt, up=(1, 0, 0), scale=np.c_[np.ones(10), w], cut=.05))
            for e in (.12, .36, .62, .88):                      # iron straps of the hinges
                c, v = a + (b - a) * e, np.interp(e, f, w)
                it += [box(v * .7 + .5, s.sid * 2.02, .1, IRON).move(c[0] - v * .35 + .25, 0, c[1]), cyl(.09, .26, 8, IRON).move(c[0] + .04, 0, c[1] - .13)]
        for q in it:
            q = q.mat(up, (q.centers()[:, 2] > (.12 if up == s.paint[0][0] else s.paint[0][1])) & (np.array(q.mats)[q.mi] == mt))
            q.at["wet"] = np.clip(1 - q.v[:, 2] / .55, 0, 1)
            s.add(q)

    def wing(s):
        """height of the wing transom: where the counter starts"""
        o = np.linspace(-s.D * .5, s.H0, 200)
        d = s._post(o)
        return float(o[np.nonzero(d > -.02)[0][-1]])

    def rail(s, mt="#3a2a1c", x=None, over=.09, h=.1, drop=0.0):
        """cap rail along the top of the side"""
        mt = tim(mt, streak=.1)
        X = s.X if x is None else s.X[(s.X >= x[0] - 1e-6) & (s.X <= x[1] + 1e-6)]
        P = s.H(X, s.top(X) - drop)
        P[:, 1] -= s.thick / 2
        P[:, 1] = np.maximum(P[:, 1], .02)
        P[:, 2] += h / 2 - .01
        s.add(both(bar(P, s.thick + 2 * over, h, mt)))

    def band(s, o0, o1, t=.1, mt="#1d1c1c", x=None, gaps=(), label="hull", round_=.35):
        """strake that follows the side: wale, moulding, painted frieze. o0, o1: heights or functions of X; t: how far it stands out; gaps: [(X0, X1)] left free (gun ports are left free anyway)"""
        mt = tim(mt, planks)
        f0, f1 = [(lambda X, v=v: np.full(len(X), float(v))) if not callable(v) else v for v in (o0, o1)]
        x = x or (s.xa, s.xf)
        gaps = list(gaps) + [(q - p["w"] / 2 - .05, q + p["w"] / 2 + .05) for p in s.ports for q in p["x"] if x[0] < q < x[1] and p["o"] < f1(np.array([q]))[0] - .01 and p["o"] + p["h"] > f0(np.array([q]))[0] + .01]
        cut = [x[0]] + [e for g in sorted(gaps) for e in g] + [x[1]]
        out = []
        for a, b in zip(cut[::2], cut[1::2]):
            X = np.concatenate([[a], s.X[(s.X > a + .05) & (s.X < b - .05)], [b]])
            if b - a < .1:
                continue
            A, B = f0(X), f1(X)
            hi = np.minimum(.4, t * round_ / np.maximum(B - A, 1e-6))
            R = [(0, -.02), (0, t * (1 - round_)), (hi, t), (1 - hi, t), (1, t * (1 - round_)), (1, -.02)] if t > .08 else [(0, -.02), (.12, t), (.88, t), (1, -.02)]
            P = np.stack([s.H(X, A + (B - A) * f, d) for f, d in R])
            u = X - s.xa
            v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, len(X) // 2], axis=0), axis=1))])
            q = skin(P, mt, np.stack(np.broadcast_arrays(u[None], v[:, None]), -1), flip=True)
            for k, rv in ((0, 0), (-1, 1)):                     # closed ends
                e = Part(P[:, k], [tuple(range(len(R)))[::1 if rv else -1]], mat=mt, smooth=False)
                q = q + e
            out.append(q)
        q = join(out)
        q.at["wet"] = np.clip(1 - q.v[:, 2] / .55, 0, 1) ** 1.5
        s.add(both(q), label)
        return s

    def rib(s, X, o0, o1, w=.16, t=.14, mt="#8a6540", lean=0.0):
        """upright timber on the side (skids, fenders); lean: how far its foot is moved aft"""
        mt = tim(mt)
        o = np.linspace(o0, o1, 9)
        P = s.H(X + lean * (o - o1) / max(o1 - o0, .1), o, t * .4)
        s.add(both(bar(P, w, t, mt, up=s.N(np.full(9, X), o))))

    def ladder(s, X, o0, o1, w=.75, mt="#8a6540"):
        """boarding steps on the side"""
        mt = tim(mt)
        st = brick(w, .16, .07, mt)
        s.add(both(join([st.xf(s.side(X, o, .07)) for o in np.arange(o0, o1, .34)])))

    # ---- ports and guns
    def port(s, p):
        """edges, dark inside, lid and gun of one row of ports"""
        red, d = p["line"] or s.inside, p["deep"]
        w, h, o = p["w"], p["h"], p["o"]
        for sd in (1, -1):
            out, lids, guns = [], [], {}
            for x in p["x"]:
                c = s.H(np.array([x - w / 2, x + w / 2, x + w / 2, x - w / 2]), np.array([o, o, o + h, o + h]))
                m = s.side(x, o + h * .5)
                n = m[:3, 1]
                e = c - n * d
                q = Part(np.concatenate([c, e]), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], mat=red, smooth=False)
                q.uv = np.tile([[0, 0], [w, 0], [w, d], [0, d]], (4, 1))
                out.append(q)
                if p["dark"]:
                    out.append(Part(e, [(0, 1, 2, 3)[::-1]], mat=DARK, smooth=False))
                if p["frame"]:
                    out.append(tube(np.concatenate([c + n * .01]), .035, 4, p["frame"], closed=True))
                if p["lid"]:
                    lids.append(lid(w, h, p["lid"], p["lidin"] or red, p["swing"]).xf(s.side(x, o + h, .02)))
                if p["gun"]:
                    a = unit(n * .35 + np.array([0, .65, 0]))
                    y = s.H(x, o + h * .42)
                    guns.setdefault(s.gunbone(x, sd), []).append((p["gun"], y, a))
            g = s.R["body"]
            q = join(out + lids)
            s.add(q if sd > 0 else q.scale((1, -1, 1)), "hull")
            for b, l in guns.items():
                q = join([gu.aim(y - a * (gu.v[:, 0].max() - p["reach"]), y + a) for gu, y, a in l])
                s.add(q if sd > 0 else q.scale((1, -1, 1)), "guns", b)
                if b:
                    y = np.mean([y for _, y, _ in l], 0)
                    s.place.setdefault(b, tuple(y * (1, sd, 1)))
        return s

    def near(s, x):
        """letter of the gun bone that serves the place x: the bones share the battery between them"""
        xs = [v for p in s.ports for v in p["x"] if p["gun"]] + getattr(s, "gunx", [])
        c = s.R["guns"][2]
        return c[::-1][min(int((x - min(xs)) / (max(xs) - min(xs) + 1e-6) * len(c)), len(c) - 1)] if len(xs) > 1 else c[0]

    def gunbone(s, x, sd):
        """cannon bone for a gun at x; sd: 1 port, -1 starboard"""
        R = s.R["guns"]
        if not R:
            return None
        b = s.near(x)
        return b % ("Left" if sd > 0 else "Right") if "%" in b else R[0 if sd > 0 else 1] + b


def method(fn):
    """makes _name(s, ...) the method Ship.name"""
    setattr(Ship, fn.__name__[1:], fn)
    return fn


def ports(o, x, w=.86, h=.8, lid=None, lidin=None, swing=102, gun=None, reach=1.25, deep=.5, dark=True, line=None, frame=None):
    """a row of gun ports: o height of the sill, x list of places. lid: material outside (None = no lids), lidin inside, swing: 0 closed .. 102 open; gun: a Part from gun(); reach: how far it looks out;
    deep: depth of the edges; dark: black room behind (False in open bulwarks); line: colour of the edges; frame: colour of a moulding round it"""
    lid, lidin, line, frame = [tim(m) if m else m for m in (lid, lidin, line, frame)]
    return dict(o=o, x=list(np.atleast_1d(np.asarray(x, float))), w=w, h=h, lid=lid, lidin=lidin, swing=swing, gun=gun, reach=reach, deep=deep, dark=dark, line=line, frame=frame)


def spread(a, b, n):
    """n places from a to b"""
    return list(np.linspace(a, b, n))


def lid(w, h, out, inn, swing=102, t=.09, battens=False):
    """gun port lid hinged at its upper edge (local: x forward, y outward, z up)"""
    b = box(w + .02, t, h, out).move(0, t / 2, -h / 2)
    b = b.mat(inn, b.centers()[:, 1] < .004)
    it = [b] + [box(.07, .03, h * .8, IRON).move(x, t + .012, -h * .42) for x in (-w * .28, w * .28)]
    if battens:
        it += [box(w * .8, .03, .06, inn).move(0, -.012, -h * f) for f in (.25, .75)]
    q = join(it).rot("x", swing)
    e = rot("x", swing) @ np.array([0, t, -h * .85])
    return q + join([line((x, e[1], e[2]), (x, .02, .55), .016, HEMP, seg=3) for x in (-w * .28, w * .28)]) if swing > 40 else q


def gun(cal=.12, length=22, mt="castiron #23211f scale=3", part=1.0, seg=12, rings=True, short=False):
    """ship's gun along +X, breech ring at 0. cal bore in metres, length in calibres; part: only the front part of it (for ports); rings False: simpler, for many or small guns; short: carronade"""
    c = cal
    if short:
        pr = [(0, -1.5), (.5, -1.5), (.55, -1.1), (.3, -.8), (.4, -.5), (1.25, 0), (1.35, .1), (1.35, .9), (1.2, 1.0), (1.1, 4.2), (.95, 4.4), (.9, 7), (.98, 7.2), (.98, 7.7), (.72, 7.8), (.62, 7.7), (.5, 7), (.5, 5)]
    else:
        n = length
        pr = [(0, -2.2), (.42, -2.15), (.55, -1.8), (.42, -1.45), (.3, -1.2), (.45, -.8), (1.45, -.25), (1.72, 0), (1.72, .5), (1.6, .6), (1.55, n * .27), (1.62, n * .275), (1.62, n * .29), (1.42, n * .3), (1.3, n * .45), (1.37, n * .455), (1.37, n * .47), (1.22, n * .48),
              (.93, n - 3), (1.04, n - 2.9), (1.04, n - 2.6), (.95, n - 2.5), (1.0, n - 1.6), (1.24, n - .55), (1.26, n - .35), (1.12, n - .05), (1.05, n), (.62, n), (.5, n - .1), (.5, n - 3)]
        if not rings:
            pr = [(0, -2.2), (.5, -1.9), (.35, -1.3), (.5, -.8), (1.6, -.1), (1.72, .5), (1.55, n * .28), (1.4, n * .3), (1.25, n * .47), (1.12, n * .5), (.95, n - 2.6), (1.0, n - 1.6), (1.26, n - .4), (1.05, n), (.6, n), (.5, n - 2)]
    pr = np.array(pr, float) * c
    if part < 1:
        e = pr[:, 1].max() * (1 - part)
        i = int(np.argmax(pr[:, 1] > e))
        a, b = pr[i - 1], pr[i]
        pr = np.concatenate([[a + (b - a) * (e - a[1]) / max(b[1] - a[1], 1e-6)], pr[i:]])
    b = lathe(pr[:, ::1], seg, mt, "x")
    dk = b.centers()
    r = np.hypot(dk[:, 1], dk[:, 2])
    b = b.mat(DARK, (r < .57 * c) & (dk[:, 0] > pr[:, 1].max() - 2.9 * c) & (np.abs(dk[:, 0] - pr[:, 1].max()) > .02 * c))
    if part == 1 and not short:
        b = b + cyl(.5 * c, 3.6 * c, 10, mt, "y").move(length * .42 * c, -1.8 * c, -.3 * c)
    return b


def carriage(g, cal=.12, length=22, mt="#8c2a20", h=.62):
    """gun on a truck carriage, muzzle to +X, standing on z = 0 with the bore at height h"""
    m = tim(mt, streak=.1)
    c, n = cal, length
    x = n * .42 * c
    ch = plate([(-1.5 * c + x - 5 * c, .16), (x + 2.2 * c, .16), (x + 2.2 * c, h - .02), (x - .9 * c, h), (x - 1.3 * c, h - .11), (x - 3 * c, h - .13), (x - 3.2 * c, h - .24), (x - 5 * c, h - .26), (x - 5.2 * c, h - .37), (x - 6.5 * c, h - .4)], .62 * c, m)
    it = [ch.move(0, y, 0) for y in (-1.35 * c, 1.35 * c)]
    for wx, r in ((x + 1.2 * c, .16), (x - 5.4 * c, .14)):
        it.append(brick(.12, 4.6 * c, .12, m).move(wx, 0, r))
        it += [cyl(r, .1, 10, m, "y").move(wx, sy * 2.35 * c - .05, r) for sy in (-1, 1)]
    it.append(brick(2.4 * c, 1.6 * c, .1, m).move(x - 5 * c, 0, h - .32))
    return join(it) + g.move(0, 0, h + .3 * c)


# ---------------------------------------------------------------- decks, walls, rails
@method
def _deck(s, o, x0, x1, hole=None, mt=None, camber=.022, inside=True, coaming="#7a5a38"):
    """planked deck between X = x0 and x1 with the inside of the bulwarks above it. hole: (X0, X1, half width) open waist or hatch"""
    mt = mt or DECK
    s.decks.append((x0, x1, o))
    X = np.array(sorted({x0, x1} | {x for x in s.X if x0 + .2 < x < x1 - .2 and all(abs(x - h) > .2 for h in (hole or ())[:2])} | ({hole[0], hole[1]} if hole else set())))
    A = s.H(X, o)
    ye = np.maximum(A[:, 1] - s.thick, .02)
    t = np.linspace(-1, 1, 13)
    if hole:
        hw, f = hole[2], .5
        t = np.array([-1, -.83, -.66, -.5, -.25, 0, .25, .5, .66, .83, 1])
        k = np.abs(t)[None]
        w = np.minimum(hw, ye * .8)[:, None]
        Y = np.sign(t)[None] * np.where(k <= f, k / f * w, w + (k - f) / (1 - f) * (ye[:, None] - w))
    else:
        Y = t[None] * ye[:, None]
    Z = A[:, 2:3] + camber * ye[:, None] * (1 - (Y / ye[:, None]) ** 2)
    P = np.stack([np.repeat(A[:, :1], len(t), 1), Y, Z], -1)
    c = (P[:-1, :-1] + P[1:, 1:]) / 2
    keep = None
    if hole:
        xc = (X[:-1] + X[1:]) / 2
        keep = ~((xc[:, None] > hole[0]) & (xc[:, None] < hole[1]) & (np.abs((t[:-1] + t[1:]) / 2)[None] < .5))
    s.add(skin(P, mt, np.stack([P[..., 0], P[..., 1]], -1), keep, flip=True))
    if hole:
        cm_ = tim(coaming)
        i = (X >= hole[0] - 1e-6) & (X <= hole[1] + 1e-6)
        q = P[i][:, 7]
        s.add(both(bar(q + (0, 0, -.1), .16, .42, cm_)))
        for r in (q[0], q[-1]):
            s.add(bar([r * (1, -1, 1) + (0, 0, -.1), r * (1, 0, 1) + (0, 0, -.06), r + (0, 0, -.1)], .16, .42, cm_))
    if inside:
        rows = sorted({round(e, 3) for p in s.ports for e in (p["o"], p["o"] + p["h"]) if o + .02 < e} | {o - .05})
        for a, b in zip(rows, rows[1:] + [s.H0]):
            C = np.concatenate([[x0], s.columns(a, b, x0 + .05, x1 - .05), [x1]])
            ot = np.minimum(np.array([[a], [b]]), np.maximum(s.top(C) - .02, o)[None])
            Q = s.H(C[None], ot)
            Q[..., 1] = np.maximum(Q[..., 1] - s.thick, .01)
            k = ((ot[1:, :-1] - ot[:-1, :-1] > 1e-4) | (ot[1:, 1:] - ot[:-1, 1:] > 1e-4)) & ~s.holes((C[:-1] + C[1:])[None] / 2, np.full((1, len(C) - 1), (a + b) / 2))
            if k.any():
                s.add(both(skin(Q, s.inside, np.stack([Q[..., 0], ot], -1), k)))
        W = P[:, -1] + (0, -.1, .05)
        s.add(both(bar(W, .24, .14, s.inside)))
    return s


@method
def _floor(s, X, o, y=0.0, up=0.0, camber=.022):
    """point on a deck"""
    a = s.H(X, o)
    ye = max(a[1] - s.thick, .1)
    return np.array([a[0], y, a[2] + camber * ye * (1 - min(1, abs(y) / ye) ** 2) + up])


@method
def _wall(s, X, o0, o1, face=1, mt="#c08a4a", trim="#e0c070", doors=(-.5, .5), dw=.7, dh=1.65, windows=0, beam=.2):
    """bulkhead across the ship at a break of the decks; face: 1 looks forward, -1 aft; doors: places as parts of the half breadth; windows: panes in the doors"""
    mt, trim = [tim(m, planks, w=.24) for m in (mt, trim)]
    o = np.linspace(o0, o1, 5)
    A = s.H(X, o)
    A[:, 1] = np.maximum(A[:, 1] - s.thick * .9, .05)
    t = np.linspace(-1, 1, 9)
    P = np.stack([np.repeat(A[:, :1], 9, 1) + .0, A[:, 1:2] * t[None], np.repeat(A[:, 2:3], 9, 1)], -1)
    P[..., 0] = np.linspace(P[0, 0, 0], P[0, 0, 0], 5)[:, None]
    s.add(skin(P, mt, np.stack([P[..., 2], P[..., 1]], -1), flip=face < 0))
    x, z0, z1, w = P[0, 0, 0], A[0, 2], A[-1, 2], A[:, 1].min()
    f = lambda y, z, dx=0.0: (x + face * dx, y, z)
    for d in doors:
        y = d * w
        q = [box(.06, dw, dh, trim).move(*f(y, z0 + dh / 2, .03)), box(.05, dw * .36, dh * .34, mt).move(*f(y - dw * .21, z0 + dh * .26, .06)), box(.05, dw * .36, dh * .34, mt).move(*f(y + dw * .21, z0 + dh * .26, .06))]
        for sy in (-1, 1):
            q.append(box(.04, dw * .36, dh * .38, pane("#1a2228") if windows else mt).move(*f(y + sy * dw * .21, z0 + dh * .7, .065)))
        s.add(q)
    n = max(2, int(w / 1.1))
    for y in np.linspace(-w * .96, w * .96, 2 * n + 1):         # posts
        if all(abs(y - d * w) > dw * .7 for d in doors):
            s.add(box(.1, .12, z1 - z0, trim).move(*f(y, (z0 + z1) / 2, .05)))
    if beam:
        s.add(bar([f(-w * 1.02, z1 - beam * .4, .1), f(0, z1 - beam * .4 + .1, .1), f(w * 1.02, z1 - beam * .4, .1)], .24, beam, trim))
    return s


def baluster(h, r=.045, mt="#d8b050", seg=6):
    """turned post"""
    mt = tim(mt)
    return lathe([(r, 0), (r, h * .1), (r * .55, h * .15), (r * 1.2, h * .38), (r * .5, h * .76), (r, h * .86), (r, h)], seg, mt)


def balustrade(P, h=.9, gap=.35, post="turned", mt="#d8b050", top=.12, ends=True, up=None):
    """railing along points: post turned, square, plain (thin iron) or rope"""
    mt = tim(mt)
    mt = tim(mt, streak=.1)
    P = np.asarray(P, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(1, int(round(d[-1] / gap)))
    Q = np.stack([np.interp(np.linspace(0, d[-1], n + 1), d, P[:, k]) for k in range(3)], 1)
    b = baluster(h, mt=mt) if post == "turned" else brick(.08, .08, h, mt, center=False).move(-.04) if post == "square" else tube([(0, 0, 0), (0, 0, h)], .022, 5, IRON)
    it = [b.move(*q) for q in (Q if ends else Q[1:-1])]
    if post == "rope":
        return join(it + [line(P + (0, 0, h * f), r=.022, mt=HEMP, seg=4) for f in (.5, .98)])
    return join(it + [bar(P + (0, 0, h), top * 1.4, top, mt)] + ([bar(P + (0, 0, .04), top, top * .6, mt)] if post != "plain" else []))


def grating(l, w, mt="#a08458", gap=.19, t=.05):
    """hatch grating lying at z = 0, dark below"""
    mt = tim(mt)
    ns = lambda e: np.linspace(-e / 2 + t / 2, e / 2 - t / 2, max(2, int(e / gap)))
    b = lambda p, q, z: bar([p, q], t, t, mt, cut=0, caps=False).move(0, 0, z)
    return join([b((-l / 2, y, 0), (l / 2, y, 0), 0) for y in ns(w)] + [b((x, -w / 2, 0), (x, w / 2, 0), .012) for x in ns(l)] + [box(l, w, .01, DARK, bevel=0).move(0, 0, -.08)])


def hatch(l, w, h=.28, mt="#7a5a38", cover="grating"):
    """hatch with a raised edge; cover: grating, boards, tarp or none; stands on z = 0"""
    m = tim(mt)
    it = [bar([(-l / 2, y, h / 2), (l / 2, y, h / 2)], .12, h, m) for y in (-w / 2, w / 2)] + [bar([(x, -w / 2, h / 2), (x, w / 2, h / 2)], .12, h, m) for x in (-l / 2, l / 2)]
    if cover == "grating":
        it.append(grating(l - .1, w - .1).move(0, 0, h - .04))
    elif cover == "boards":
        it += [brick(l, w / 4 - .02, .06, m).move(0, (i - 1.5) * w / 4, h + .02) for i in range(4)]
    elif cover == "tarp":
        it.append(brick(l + .1, w + .1, .12, canvas("#6d6048", glow=0)).move(0, 0, h + .02))
    else:
        it.append(box(l, w, .01, DARK).move(0, 0, .02))
    return join(it)


# ---------------------------------------------------------------- stern
def window(F, nx=3, nz=4, mt="#e8dcb8", depth=.09, bars=.032, edge=.075, glass=None):
    """window in the surface F(a, b, out), a and b from 0 to 1"""
    g = lambda a, b, d: F(np.asarray(a, float), np.asarray(b, float), d)
    c = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    it = [Part(np.concatenate([g(c[:, 0], c[:, 1], 0.0), g(c[:, 0], c[:, 1], -depth)]), [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], mat=mt, smooth=False)]
    a, b = np.meshgrid([0, .5, 1], [0, .5, 1])
    p = g(a[::2, ::2], b[::2, ::2], -depth)
    q = skin(p, glass or pane("#1c2830"))
    n = np.cross(q.v[1] - q.v[0], q.v[3] - q.v[0])
    it.append(q if n @ (g(.5, .5, 1.0) - g(.5, .5, 0.0)) > 0 else q.flip())
    m = g(.5, .5, 1.0) - g(.5, .5, 0.0)
    it += [bar(g([i / nx] * 2, [0, 1], -depth + .02), bars, bars, mt, up=m, cut=0, caps=False) for i in range(1, nx)]
    it += [bar(g([0, 1], [j / nz] * 2, -depth + .02), bars, bars, mt, up=m, cut=0, caps=False) for j in range(1, nz)]
    it += [bar(g(x, y, .015), edge, .06, mt, up=m, cut=0) for x, y in (([-.02] * 2, [-.05, 1.05]), ([1.02] * 2, [-.05, 1.05]))]
    it += [bar(g([-.08, 1.08], [y] * 2, .025), edge * 1.1, .09, mt, up=m, cut=0) for y in (-.02, 1.02)]
    return join(it)


@method
def _T(s, t, o, out=0.0):
    """point on the stern: t -1 (starboard) .. 1 (port), o height"""
    t, o = np.broadcast_arrays(np.asarray(t, float), np.asarray(o, float))
    a = s.H(s.xa, o)
    g = smooth((o - s.ow) / 1.2)
    e = np.clip((o - s.ocrown) / max(s.otaff - s.ocrown, .1), 0, 1)
    P = np.stack([a[..., 0] - s.bulge * (1 - t ** 2) * g, a[..., 1] * t, a[..., 2] + s.scamber * (1 - t ** 2) * g + e * s.crown(t)], -1)
    if np.any(out):
        d = .02
        n = unit(np.cross(s.T(t, o + d) - s.T(t, o - d), s.T(np.clip(t + d, -1, 1), o) - s.T(np.clip(t - d, -1, 1), o)))
        P = P + n * np.asarray(out)[..., None]
    return P


@method
def _stern(s, paint=None, windows=(), taff=.5, crown=.5, arch=2.0, bulge=.45, camber=.22, trim="#d8b050", ledges=(), pilasters=True, corner=.2, deck=None, light=None, span=.9):
    """closes the hull aft. windows: [(o sill, height, number, width as part of the pitch)] rows of lights; taff: height of the taffrail over the side rails; crown: rise of its middle in metres
    (arch: 2 round, higher = flatter with quick ends); bulge: how much the stern curves out; ledges: heights of the mouldings across; pilasters: posts between the windows; corner: size of the carved corner posts; deck: height of the deck behind it (inner side); light: colour of the window frames"""
    trim = tim(trim, streak=.1, gloss=.2)
    s.ow, s.bulge, s.scamber, s.otaff = s.wing(), bulge, camber, float(s.top(s.xa)) + taff
    s.crown = lambda t: crown * (1 - np.abs(t) ** arch)
    s.ocrown = max([w[0] + w[1] for w in windows] + [s.ow + .3]) + .15
    s.trim, s.light = trim, (tim(light, streak=.1)) if light else trim
    pt = [(tim(c, planks), o) for c, o in paint] if paint else s.paint
    tl, ol = set(np.round(np.linspace(-1, 1, 15), 3)), {round(o, 3) for _, o in pt if -1 < o < s.otaff} | {round(o, 3) for o in ledges} | {round(o, 4) for o in s.O if -1.2 < o < s.top(s.xa) - .02} | {round(float(s.top(s.xa)), 4), s.otaff}
    rects = []
    for o, h, n, f in windows:
        ol |= {round(o, 3), round(o + h, 3)}
        p = 2 * span / n
        for i in range(n):
            m = -span + p * (i + .5)
            rects.append((round(m - p * f / 2, 3), round(m + p * f / 2, 3), round(o, 3), round(o + h, 3)))
    ed = sorted({e for r in rects for e in r[:2]})
    tl = np.array(sorted({t for t in tl if all(abs(t - e) > .03 for e in ed)} | set(ed)))
    ol = sorted(ol)
    O = np.array(sorted(set(ol) | {round(a + (b - a) * k / n, 3) for a, b in zip(ol[:-1], ol[1:]) for n in [int(np.ceil((b - a) / .6 / s.u))] for k in range(1, n)}))
    P = s.T(tl[None], O[:, None])
    tc, oc = np.meshgrid((tl[:-1] + tl[1:]) / 2, (O[:-1] + O[1:]) / 2)
    keep = ~np.any([(tc > a) & (tc < b) & (oc > c) & (oc < d) for a, b, c, d in rects] + [np.zeros(tc.shape, bool)], 0)
    names = np.array([m for m, _ in pt], object)[np.searchsorted([o for _, o in pt], oc.ravel()).clip(0, len(pt) - 1)].reshape(oc.shape)
    uv = np.stack([P[..., 1], np.broadcast_to(O[:, None], P.shape[:2])], -1)
    q = skin(P, names, uv, keep, flip=True)
    q.at["wet"] = np.clip(1 - q.v[:, 2] / .55, 0, 1) ** 1.5
    s.add(q)
    for a, b, c, d in rects:
        s.add(window(lambda u, v, w: s.T(a + (b - a) * u, c + (d - c) * v, w), *((2, 3) if s.u > 1.3 else ()), mt=s.light))
    if pilasters:
        for o, h, n, f in windows:
            for t in np.linspace(-span, span, n + 1):
                s.add(bar(s.T(np.full(3, t), np.linspace(o - .12, o + h + .12, 3), .04), .12, .07, trim, up=(-1, 0, 0), cut=0))
    tt = np.linspace(-1, 1, 13)
    for o in ledges:
        s.add(bar(s.T(tt, o, .05), .16, .12, trim, cut=.3))
        if s.u < 1.3:
            s.add(bar(s.T(tt, o - .09, .02), .1, .07, trim, cut=0))
    tt = np.linspace(-1, 1, 21)
    top = s.T(tt, s.otaff, 0.0)
    s.add(bar(top + (.1, 0, .05), .42, .13, trim))
    s.add(bar(top + (-.03, 0, -.1), .14, .1, trim))
    if corner:
        o = np.linspace(s.ow + .05, s.otaff + .05, 14)
        e = 1 + .35 * np.sin(np.linspace(0, 3 * np.pi, 14))
        s.add(both(bar(s.T(np.full(14, .985), o, .04), corner, corner * .8, trim, up=(-1, 0, 0), scale=np.stack([e, np.ones(14)], 1))))
    if deck is not None:
        o = np.linspace(deck - .05, s.otaff, 4)
        t2 = np.linspace(-.97, .97, 11)
        Q = s.T(t2[None], o[:, None]) + (.24, 0, 0)
        s.add(skin(Q, s.inside, np.stack([Q[..., 1], Q[..., 2]], -1)))
    return s


@method
def _on_stern(s, part, t=0.0, o=None, out=0.02):
    """lays a flat ornament (x outward, y across, z up) on the stern round the point (t, o)"""
    o = s.otaff - .6 if o is None else o
    def f(v):
        oo = o + v[:, 2]
        w = np.maximum(s.H(s.xa, oo)[:, 1], .1)
        return s.T(np.clip(t + v[:, 1] / w, -1, 1), oo, v[:, 0] + out)
    return s.add(part.scale((1, -1, 1)).bend(f).flip().flip(), "hull")


@method
def _on_side(s, part, X, o, out=0.02, sides=(1, -1)):
    """lays a flat ornament (x forward, y outward, z up) on the hull side round (X, o)"""
    q = part.bend(lambda v: s.H(X + v[:, 0], o + v[:, 2], v[:, 1] + out))
    for d in sides:
        s.add(q if d > 0 else q.scale((1, -1, 1)))
    return s


@method
def _gallery(s, length=2.9, out=.95, floor=2.6, ceil=4.6, low=1.4, roof=.9, windows=(), paint=None, trim=None, ledges=(), rows=.35, pilasters=True):
    """quarter gallery: the glazed bay on both sides of the stern. floor, ceil: heights of the full bay, low: where its lower end meets the hull, roof: height of the domed top; windows: [(o, h, n)] rows"""
    trim = (tim(trim, streak=.1, gloss=.2)) if trim else s.trim
    pt = [(tim(c, planks), o) for c, o in paint] if paint else s.paint
    pro = curve([(low, 0), (low + (floor - low) * .45, .32), (floor, .92), (floor + .15, 1), (ceil, .98), (ceil + roof * .45, .72), (ceil + roof, .0)])
    sh = lambda u: np.sqrt(np.clip(1 - (1 - np.clip(u / .55, 0, 1)) ** 2, 0, 1)) * (.86 + .14 * u)

    def G(u, o, d=0.0):
        u, o = np.broadcast_arrays(np.asarray(u, float), np.asarray(o, float))
        f = lambda u, o: s.H(s.xa + (1 - u) * length, o) + np.stack([0 * u, out * pro(o) * sh(u), 0 * u], -1)
        P = f(u, o)
        if np.any(d):
            e = .02
            P = P + unit(np.cross(f(u, o + e) - f(u, o - e), f(np.maximum(u - e, 0), o) - f(np.minimum(u + e, 1), o))) * np.asarray(d)[..., None]
        return P

    def A(a, o, d=0.0):                                         # the face that looks aft
        p, q = s.H(s.xa, np.asarray(o, float)), G(1.0, o)
        a = np.asarray(a, float)[..., None]
        return p + (q - p) * a + np.array([-1.0, 0, 0]) * np.asarray(d)[..., None]
    rects = []
    for o, h, n in windows:
        for i in range(n):
            rects.append((round(.2 + .78 * (i + .12) / n, 3), round(.2 + .78 * (i + .9) / n, 3), o, round(o + h, 3)))
    ul = np.array(sorted(set(np.round([0, .02, .06, .12, .2, .3, .45, .6, .8, 1], 3)) | {e for r in rects for e in r[:2]}))
    ed = {e for r in rects for e in r[:2]}
    ul = np.array([u for u in ul if u in ed or u in (0, 1) or all(abs(u - e) > .03 for e in ed)])
    ol = sorted({low, floor, ceil, ceil + roof} | {round(e, 3) for r in rects for e in r[2:]} | {round(o, 3) for _, o in pt if low < o < ceil + roof})
    O = np.array(sorted(set(ol) | {a + (b - a) * k / n for a, b in zip(ol[:-1], ol[1:]) for n in [int(np.ceil((b - a) / rows / s.u))] for k in range(1, n)}))
    P = G(ul[None], O[:, None])
    uc, oc = np.meshgrid((ul[:-1] + ul[1:]) / 2, (O[:-1] + O[1:]) / 2)
    keep = ~np.any([(uc > a) & (uc < b) & (oc > c) & (oc < d) for a, b, c, d in rects] + [np.zeros(uc.shape, bool)], 0)
    pick = lambda oc: np.array([m for m, _ in pt], object)[np.searchsorted([o for _, o in pt], oc.ravel()).clip(0, len(pt) - 1)].reshape(oc.shape)
    it = [skin(P, pick(oc), np.stack([P[..., 0], P[..., 2]], -1), keep)]
    a = np.array([0, .16, .84, 1])
    Q = A(a[None], O[:, None])
    ac, oc = np.meshgrid((a[:-1] + a[1:]) / 2, (O[:-1] + O[1:]) / 2)
    keep = ~np.any([(ac > .16) & (ac < .84) & (oc > o) & (oc < o + h) for o, h, n in windows] + [np.zeros(ac.shape, bool)], 0)
    it.append(skin(Q, pick(oc), np.stack([Q[..., 1], Q[..., 2]], -1), keep, flip=True))
    for r in rects:
        it.append(window(lambda u, v, w: G(r[0] + (r[1] - r[0]) * u, r[2] + (r[3] - r[2]) * v, w), 2, 3 if s.u > 1.3 else 4, s.light))
    for o, h, n in windows:
        it.append(window(lambda u, v, w: A(.16 + .68 * u, o + h * v, w), 2, 3 if s.u > 1.3 else 4, s.light))
        if pilasters:
            it += [bar(G(np.full(3, .2 + .78 * i / n), np.linspace(o - .1, o + h + .1, 3), .03), .1, .06, trim, up=(0, 1, 0), cut=0) for i in range(n + 1)]
    u = np.array([0, .03, .09, .2, .34, .55, 1])
    for o in sorted(set(ledges) | {floor, ceil}):
        L = np.concatenate([G(u, o, .04), A(np.array([.98, .5, 0]), np.full(3, o), .05)])
        it += [bar(L, .16, .12, trim, cut=.3)] + ([bar(L + (0, -.03, -.09), .1, .07, trim, cut=0)] if s.u < 1.3 else [])
    it.append(ball(.13, trim, 10, (1, 1, 1.5)).move(*(G(.7, low + .1) + (0, .05, -.05))))
    s.add(both(join(it)))
    s.G, s.aft = G, s.xa + length + .3
    return s


def lantern(h=1.1, mt=None, lit=.6, sides=6):
    """stern lantern standing on z = 0"""
    mt = mt or GILT
    r = h * .24
    gl = lathe([(r * .72, h * .16), (r, h * .62)], sides, pane("#d8b878", warm=lit)).flat()
    ribs = [tube([(r * .74 * math.cos(a), r * .74 * math.sin(a), h * .15), (r * 1.03 * math.cos(a), r * 1.03 * math.sin(a), h * .63)], .02, 4, mt) for a in np.arange(sides) * 2 * np.pi / sides]
    return join([gl, lathe([(.02, 0), (r * .3, .02), (r * .4, h * .08), (r * .8, h * .12), (r * .85, h * .16), (r * .7, h * .17)], sides + 2, mt),
                 lathe([(r * 1.0, h * .61), (r * 1.12, h * .63), (r * 1.05, h * .67), (r * .75, h * .78), (r * .4, h * .84), (r * .42, h * .88), (r * .1, h * .95), (0, h)], sides + 2, mt)] + ribs)


def writing(text, h=.3, mt=None, thick=.03):
    """raised letters (x outward, y across to the left, z up), centred; read from outside"""
    c = bpy.data.curves.new("text", "FONT")
    c.body, c.size, c.extrude, c.align_x, c.align_y, c.resolution_u, c.space_character = text, h * 1.35, thick / 2, "CENTER", "CENTER", 2, 1.15
    ob = bpy.data.objects.new("text", c)
    bpy.context.scene.collection.objects.link(ob)
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    p = Part.of(me, [mt or GILT])
    p.mi[:] = 0
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    p.sm[:] = False
    return p.xf(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float))


# ---------------------------------------------------------------- carved work
def volute(p, d, size, turns=1.4, r=.16, side=1, plane=((0, 1, 0), (0, 0, 1)), mt=None, seg=5, n=19):
    """tapering scroll that starts at p in direction d (angle in degrees) in a plane (default the stern's: y across, z up) and curls in; r: thickness as part of the size"""
    t = np.linspace(0, 1, n)
    a = math.radians(d) + side * turns * 2 * np.pi * t ** 1.15
    st = size * 3.6 * (1 - t) ** 1.25 / n + size * .012
    q = np.concatenate([[[0, 0]], np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * st[:, None], 0)[:-1]])
    e1, e2 = np.asarray(plane[0], float), np.asarray(plane[1], float)
    P = np.asarray(p, float) + q[:, :1] * e1 + q[:, 1:] * e2
    rr = size * r * (.35 + .65 * np.sin(np.pi * np.clip(t * .8 + .12, 0, 1))) * (1 - .45 * t)
    rr[-3:] = rr[-3] * np.array([1.25, 1.35, .6])
    return tube(P, rr, seg, mt or GILT, up=np.cross(e1, e2))


def scrollwork(w, h, n=3, mt=None, leaf=True):
    """symmetrical running scrolls for a taffrail or frieze (x outward, y across, z up), centred"""
    it = []
    st = w / 2 / n
    for i in range(n):
        y, sg = st * (i + .15), 1 if i % 2 == 0 else -1
        k = 1 - .25 * i / n
        it.append(volute((0, y, -sg * h * .18), 35 * sg, min(st, h) * .9 * k, 1.35, .17, sg, mt=mt, n=16))
        it.append(volute((0, y + st * .1, -sg * h * .2), -20 * sg, min(st, h) * .55 * k, 1.1, .17, -sg, mt=mt, seg=4, n=11))
        if leaf:
            it.append(ball(1, mt or GILT, 8, (h * .05, h * .16 * k, h * .06)).rot("x", 35 * sg).move(0, y + st * .55, sg * h * .3))
    q = join(it)
    return q + q.scale((1, -1, 1))


def shield(w=.9, h=1.1, mt="#2a4a9a", rim=None, crown=True, charge=None, pic=None):
    """oval coat of arms with a rim and a crown (x outward, y across, z up), centred; charge: a Part of the same kind laid on it; pic: painting from art()"""
    mt = tim(mt, streak=0)
    rim = rim or GILT
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    o = np.stack([np.cos(t) * w / 2 * (1 - .12 * (np.sin(t) < 0) * np.abs(np.sin(t))), np.sin(t) * h / 2], 1)
    L = [np.stack([np.full(24, d), o[:, 0] * k, o[:, 1] * k], 1) for k, d in ((1, 0), (.97, .05), (.6, .09), (.02, .1))]
    L = np.array(L)
    f = grid(L, wrap=True, mat=pic or mt)
    if pic:
        f.uv = np.c_[f.v[f.lv, 1] / w + .5, f.v[f.lv, 2] / h + .5]
    it = [f, tube(np.stack([np.full(24, .05), o[:, 0], o[:, 1]], 1), .045 * h, 6, rim, closed=True)]
    if charge is not None:
        it.append(charge.move(.1))
    if crown:
        z = h * .53
        it.append(lathe([(w * .24, 0), (w * .26, .05 * h), (w * .24, .1 * h)], 14, rim).scale((.5, 1, 1)).move(.04, 0, z))
        for a in (-.98, -.5, .5, .98):
            it.append(tube(path([(.05, a * w * .24, z + .09 * h), (.06, a * w * .33, z + .2 * h), (.05, a * w * .2, z + .285 * h), (.045, 0, z + .26 * h)], 9), .014 * h, 5, rim))
        it += [ball(.018 * h, rim, 6).move(.07, a * w * .31, z + .2 * h) for a in (-.98, 0, .98)] + [ball(.03 * h, rim, 8).move(.045, 0, z + .28 * h), brick(.02 * h, .02 * h, .075 * h, rim).move(.045, 0, z + .33 * h), brick(.02 * h, .06 * h, .02 * h, rim).move(.045, 0, z + .34 * h)]
    return join(it)


# ---------------------------------------------------------------- ropes in bulk
def ropes(A, B, r=.02, mt=None, seg=4, sag=0.0, n=1):
    """many ropes at once from the points A to the points B; sag in metres, n pieces each"""
    A, B = np.broadcast_arrays(np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float)))
    n = max(n, 5) if np.any(sag) else n
    t = np.linspace(0, 1, n + 1)
    P = A[:, None] + (B - A)[:, None] * t[None, :, None]
    P[..., 2] -= np.broadcast_to(np.asarray(sag, float), (len(A),))[:, None] * 4 * t * (1 - t)
    d = unit(B - A)
    e = unit(np.cross(d, np.where(np.abs(d[:, 2:]) > .9, [[1.0, 0, 0]], [[0, 0, 1.0]])))
    f = np.cross(d, e)
    a = 2 * np.pi * np.arange(seg) / seg
    V = P[:, :, None] + r * (np.cos(a)[None, :, None] * e[:, None] + np.sin(a)[None, :, None] * f[:, None])[:, None]
    m = len(A)
    i, j, k = [x.ravel() for x in np.meshgrid(np.arange(m), np.arange(n), np.arange(seg), indexing="ij")]
    ix = lambda i, j, k: (i * (n + 1) + j) * seg + k % seg
    L = np.linalg.norm(B - A, axis=1)[i] / n
    u, w = j * L, 2 * np.pi * r / seg
    uv = np.stack([np.stack([u, k * w], 1), np.stack([u, (k + 1) * w], 1), np.stack([u + L, (k + 1) * w], 1), np.stack([u + L, k * w], 1)], 1)
    return Part(V.reshape(-1, 3), np.stack([ix(i, j, k), ix(i, j, k + 1), ix(i, j + 1, k + 1), ix(i, j + 1, k)], 1), uv=uv.reshape(-1, 2), mat=mt or TAR)


def beads(P, n, r=.14, t=.1, mt=None, seg=8):
    """many round blocks (deadeyes, sheaves) at the points P with their axes along n"""
    d = lathe([(r * .92, -t / 2), (r * .92, t / 2)], min(seg, 7), mt or "wood #2a2018 scale=3", caps=True)
    n = np.broadcast_to(np.asarray(n, float), (len(P), 3))
    out = []
    for p, q in zip(P, n):
        f = frame(q, (0, 0, 1) if abs(unit(q)[2]) < .9 else (1, 0, 0))
        out.append(d.xf(np.stack([f[:, 1], f[:, 2], f[:, 0]], 1)).move(*p))
    return join(out)


@method
def _least(s, r, u):
    """radius r in metres, but never thinner than u units in the finished model"""
    return max(r, u / s.k)


# ---------------------------------------------------------------- masts and yards
class Mast:
    """poles of one mast: at(z) = axis at a height, front(z) = its fore side, rad(z) = radius"""

    def __init__(m, x, foot, z, hound, d, rake, heads=None):
        m.x, m.foot, m.t, m.z, m.d = x, foot, math.tan(math.radians(rake)), [float(a) for a in z], d
        n = len(z)
        L = [z[0] - foot + .15 * z[0]] + [(z[i] - z[i - 1]) * 1.14 for i in range(1, n)]
        m.heads = heads or [.135 * L[i + 1] for i in range(n - 1)]
        m.lvl = [z[i] - m.heads[i] for i in range(n - 1)]       # height of the top and the crosstrees
        m.r = [d / 2 * q for q in (1, .6, .37, .22)[:n]]
        m.off = [0.0]
        for i in range(1, n):
            m.off.append(m.off[-1] + m.r[i - 1] * .66 + m.r[i] + .05)
        m.hound = hound or (m.lvl[-1] + (z[-1] - m.lvl[-1]) * (.72 if n > 1 else 1) if n > 1 else z[0] * .9)

    def pole(m, z):
        return int(np.searchsorted(m.lvl, z - 1e-6))

    def at(m, z, i=None):
        i = m.pole(z) if i is None else i
        return np.array([m.x + m.off[i] - m.t * (z - m.foot), 0.0, z])

    def rad(m, z):
        i = m.pole(z)
        lo = m.foot if i == 0 else m.lvl[i - 1]
        hi = m.lvl[i] if i < len(m.lvl) else m.z[-1]
        return m.r[i] * (1 - (.2 if i < len(m.lvl) else .55) * np.clip((z - lo) / (hi - lo), 0, 1) ** 1.5)

    def front(m, z):
        return m.at(z) + (m.rad(z), 0, 0)


def hoops(m, z, h=.1, out=.025, mt=None, seg=12):
    """rings round a mast at the heights z"""
    it = []
    for a in np.atleast_1d(z):
        r = m.rad(a)
        it.append(lathe([(r * .98, -h / 2), (r + out, -h / 2 * .8), (r + out, h / 2 * .8), (r * .98, h / 2)], min(seg, 10), mt or IRON).move(*m.at(a)))
    return join(it)


def platform(kind="D", w=4.6, l=3.6, mt=None, rail=True, rim=1.25, mt2=None):
    """top of a mast lying at z = 0, the mast at the origin. kind D (1700 on), round (flat disc, 1600s), tub (crow's nest of 1500, side height rim, pattern mt2)"""
    mt = mt or planks("#8a6a42", w=.2)
    if kind == "tub":
        a, b = w * .33, w * .5
        n = 20
        p = lathe([(a, 0), (a * 1.06, .05), (b * .98, rim * .88)], n, mt2 or mt)
        q = lathe([(b * .98, rim * .88), (b * 1.06, rim * .9), (b * 1.06, rim), (b * .92, rim), (b * .92, rim * .88), (a * .94, .12), (.05, .1)], n, mt)
        z = lathe([(.05, -.05), (a * 1.08, -.05), (a * 1.1, .02), (a * 1.02, .06)], n, mt)
        t = np.arange(8) * np.pi / 4
        r = join([bar([(math.cos(e) * a * 1.02, math.sin(e) * a * 1.02, .02), (math.cos(e) * b * 1.02, math.sin(e) * b * 1.02, rim * .9)], .09, .05, mt, up=(math.cos(e), math.sin(e), 0), cut=0) for e in t])
        return p + q + z + r
    if kind == "round":
        o = [(w / 2 * math.cos(a), w / 2 * math.sin(a)) for a in np.arange(24) * np.pi / 12]
    else:
        a = np.linspace(-np.pi / 2, np.pi / 2, 13)
        o = [(l * .02 + l * .5 * abs(math.cos(e)) ** .75, w / 2 * math.sin(e) ** 1 if abs(math.sin(e)) < 1 else w / 2 * math.sin(e)) for e in a] + [(-l * .42, w / 2 * .98), (-l * .42, -w / 2 * .98)]
    h = [(-l * .2, -w * .17), (l * .16, -w * .17), (l * .16, w * .17), (-l * .2, w * .17)]
    it = [plate(o, .09, mt, holes=[h], plane="xy")]
    e = np.array([(x, y, .09) for x, y in o[:13] if True]) if kind == "D" else np.array([(x, y, .09) for x, y in o + o[:1]])
    it.append(bar(e * (.985, .985, 1), .1, .12, mt, cut=0))
    for y in np.linspace(-w * .42, w * .42, 8):
        it.append(bar([(-l * .4, y, .07), (l * (.36 - .5 * (y / w) ** 2 * 1.6), y, .07)], .07, .05, mt, cut=0) if abs(y) > w * .17 else bar([(l * .17, y, .07), (l * .44, y, .07)], .07, .05, mt, cut=0))
    if rail and kind == "D":
        x = -l * .4
        ys = np.linspace(-w * .46, w * .46, 5)
        it += [bar([(x, y, 0), (x, y, 1.0)], .07, .07, mt, cut=0) for y in ys] + [bar([(x, -w * .47, 1.02), (x, w * .47, 1.02)], .11, .07, mt, cut=0)]
        m = np.linspace(-w * .46, w * .46, 17)
        it.append(ropes(np.c_[np.full(16, x), m[:-1], np.full(16, .05)], np.c_[np.full(16, x), m[1:], np.full(16, 1.0)], .012, HEMP, 3))
        it.append(ropes(np.c_[np.full(16, x), m[1:], np.full(16, .05)], np.c_[np.full(16, x), m[:-1], np.full(16, 1.0)], .012, HEMP, 3))
    return join(it)


@method
def _mast(s, name, X, z, deck, d=None, rake=0.0, hound=None, top="D", topw=None, mt="#a87038", mt2=None, black=None, bands="iron", gap=None, heads=None, truck=True, pattern=None):
    """a mast. X: place on deck, deck: height of its foot, z: heights above the water of the caps of lower mast, topmast .. and of the truck at the very top: (23.4, 37.7, 47.5); one height = pole mast
    d: thickness at the deck, rake: degrees aft, hound: where the topgallant rigging sits, top: D, round, tub, cross or None, topw: its width; mt, mt2: wood of lower mast and the upper poles, black: colour of heads, caps and tops
    bands: iron, rope or None; gap: distance of the bands"""
    d = d or .028 * (z[0] + .12 * s.L)
    m = s.masts[name] = Mast(X, deck, z, hound, d, rake, heads)
    w = wood
    mt, mt2, black = w(mt), w(mt2 or mt), w(black) if black else BLACK
    n = len(z)
    it = []
    for i in range(n):
        lo = deck - .8 if i == 0 else m.lvl[i - 1] - .35
        hi = m.lvl[i] if i < n - 1 else m.z[-1]
        zz = np.linspace(lo, hi, 7)
        r = [m.r[i] * (1 - (.2 if i < n - 1 else .55) * max(0, (a - max(lo, deck)) / (hi - max(lo, deck))) ** 1.5) for a in zz]
        it.append(spar([m.at(a, i) for a in zz], r, mt if i == 0 else mt2, 14 if i == 0 else 10))
        if i < n - 1:                                           # squared head, cap and trees
            q = m.r[i] * 1.18
            it.append(bar([m.at(m.lvl[i] - .1, i), m.at(m.z[i], i)], q, q, black, up=(1, 0, 0)))
            f = m.off[i + 1] - m.off[i]
            r1 = m.r[i + 1]
            c = [(-q * .75, -r1 * 1.2), (f, -r1 * 1.45), (f + r1 * 1.1, -r1 * 1.0), (f + r1 * 1.5, 0), (f + r1 * 1.1, r1 * 1.0), (f, r1 * 1.45), (-q * .75, r1 * 1.2)]
            it.append(plate(c, max(.22, m.r[i] * .55), black, plane="xy").move(*(m.at(m.z[i], i) - (0, 0, .05))))
            wt = (topw or .165 * (z[0] - deck) + 1.1) if i == 0 else (.075 * (z[0] - deck) + .5)
            lt = wt * (.76 if i == 0 else .62)
            P = m.at(m.lvl[i], i)
            sz = .16 if i == 0 else .09
            it += [bar([P + (-lt * .4, e * (q / 2 + sz * .6), -sz), P + (lt * .46, e * (q / 2 + sz * .6), -sz)], sz, sz * 1.5, black) for e in (-1, 1)]
            it += [bar([P + (x, -wt * .5, -sz * .1 - .06 * (i > 0)), P + (x, 0, .02), P + (x, wt * .5, -sz * .1 - .06 * (i > 0))], sz * .8, sz * .8, black) for x in ((-q * .8, f + r1 + .1) if i == 0 else (-q * .8, f * .5, f + r1 + .06))]
            if i == 0 and top in ("D", "round", "tub"):
                it.append(platform(top, wt, lt, black if black != BLACK else planks("#2a2623", w=.2), mt2=pattern).move(*(P + (f * .35, 0, .06))))
            if i == 0:                                          # cheeks under the top
                ch = plate([(-q * .5, 0), (lt * .36, 0), (q * .7, -1.0), (q * .4, -2.3), (-q * .2, -2.3)], .12, black)
                it += [ch.move(*(P + (0, e * (m.rad(m.lvl[0]) + .03), -.2))) for e in (-1, 1)]
            m.tops = getattr(m, "tops", []) + [(wt, lt, f)]
    if n == 1 or not hasattr(m, "tops"):
        m.tops = []
    if bands:
        gap = gap or 1.25 * s.u
        zz = np.arange(deck + 1.2, (m.lvl or [m.z[-1] * .8])[0] - 2.4, gap)
        it.append(hoops(m, zz, .1 if bands == "iron" else .28, .02 if bands == "iron" else .03, BLACK if bands == "iron" else HEMP, 10 if s.u < 1.3 else 8))
    if n > 1:
        it.append(hoops(m, [m.hound], .12, .05, black, 8))
    if truck:
        it.append(lathe([(.01, -.02), (.11, 0), (.15, .06), (.11, .12), (.01, .15)], 10, black).move(*m.at(m.z[-1])))
    c = lathe([(m.r[0] * 1.55, 0), (m.r[0] * 1.5, .14), (m.r[0] * 1.05, .3)], 14, HEMP).move(*m.at(deck))   # wedges and coat at the partners
    s.add(it + [c], "spars")
    return m


class Yard:
    """arm(t): point on the axis, t from -1 (starboard end) to 1 (port end); n: forward direction"""

    def __init__(y, c, half, r, brace=0.0, tilt=0.0):
        b, e = math.radians(brace), math.radians(tilt)
        y.c, y.half, y.r = np.asarray(c, float), half, r
        y.a = np.array([math.sin(b) * math.cos(e), math.cos(b) * math.cos(e), math.sin(e)])
        y.n = np.array([math.cos(b), -math.sin(b), 0.0])

    def arm(y, t, out=0.0, up=0.0):
        t = np.asarray(t, float)
        return y.c + t[..., None] * y.half * y.a + y.n * out + np.array([0, 0, up])

    def rad(y, t):
        return y.r * np.interp(np.abs(t), [0, .25, .5, .75, 1], [1, .97, .88, .7, .42])


@method
def _yard(s, mast, i, z, half, d=None, brace=13, tilt=0.0, mt=None, booms=False, ropes_=True, slings=True):
    """yard number i (0 lowest) on a mast at height z; half: half its length; brace: degrees, port arm forward; booms: studding-sail booms"""
    m = s.masts[mast]
    d = d or .0215 * 2 * half
    r = d / 2
    y = s.yards[mast + str(i)] = Yard(m.front(z) + (r * 1.15, 0, 0), half, r, brace, tilt)
    y.mast, y.i, y.z = mast, i, z
    mt = wood(mt or "#2a2420")
    t = np.array([-1, -.75, -.5, -.25, 0, .25, .5, .75, 1])
    it = [spar(y.arm(t), y.rad(t), mt, 9)]
    if half > 3.5:
        it.append(tube(y.arm(np.array([-.13, -.12, .12, .13])), [r * .9, r * 1.14, r * 1.14, r * .9], 8, mt))
    it += [tube(y.arm(np.array([e - .006, e + .006])), y.rad(e) * 1.25, 8, IRON) for e in (-.93, .93)]
    c = m.at(z)
    q = m.rad(z)
    it.append(tube([c + (math.cos(a) * (q + .05) + .02, math.sin(a) * (q + .05), .02) for a in np.linspace(.3, 2 * np.pi - .3, 8)], s.least(.035, .03), 4, TAR, caps=False))   # truss
    if slings:
        up = m.lvl[min(m.pole(z), len(m.lvl) - 1)] if m.lvl else z + 1
        if up - z < .6 and m.lvl:
            up = m.z[min(m.pole(z), len(m.z) - 1)] - .3
        k = (-.35, .35) if i == 0 else (0,)
        a = [y.c + (0, e * d * 1.2, r) for e in k]
        it += [ropes(a, [m.at(up) + (m.rad(up) * .9, e * d * .8, 0) for e in k], s.least(.035, .03), TAR), join([block(p + (0, 0, .25), .26) for p in a])]
    if booms:
        for e in (-1, 1):
            b = np.array([.42, .7, 1.0, 1.3]) * e
            o = y.n * (r * .9 + .1) + np.array([0, 0, r * .55 + .06])
            it.append(spar(y.arm(b) + o, np.array([.9, 1, .9, .6]) * r * .42, mt, 8))
            it += [tube(np.array([y.arm(np.array(f * e)) + o * k for k in (0, 1)]), .03, 5, IRON) + tube(y.arm(np.array([f * e - .008, f * e + .008])) + o, r * .55, 8, IRON) for f in (.68, .985)]
    if ropes_ and half > 3:                                     # footropes with stirrups
        for e in (-1, 1):
            t = np.linspace(.03, .95, 9)
            dp = .95 * min(1, half / 8) * np.sin(np.pi * np.clip(t * .92 + .1, 0, 1)) ** .6
            P = y.arm(t * e, -.06) - np.c_[np.zeros(9), np.zeros(9), dp]
            it.append(tube(P, s.least(.018, .016), 4, TAR, caps=False))
            it.append(ropes(P[2:8:2], y.arm(t[2:8:2] * e), s.least(.012, .012), TAR, 3))
    s.add(it, "spars")
    return y


# ---------------------------------------------------------------- sails
POOL = dict(                                                    # bones for each sail, by name; other names take the next free ones of their kind
    Frigate=dict(fore0=["Sail9A", "Sail9B"], fore1=["Sail8A", "Sail8B"], fore2=["Sail7A", "Sail7B"], main0=["Sail6A", "Sail6B"], main1=["Sail5A", "Sail5B"], main2=["Sail4A", "Sail4B"], mizzen0=["Sail3A", "Sail3B"], mizzen1=["Sail2A", "Sail2B"],
                 mizzen2=["Sail1A", "Sail1B"], jib0=["SailFrontA"], jib1=["SailFrontB"], jib2=["SailFrontC"], spanker=["SailRearB", "SailRearA"], lateen=["SailRearB", "SailRearA"], sprit0=["Sail3A", "Sail3B"]),
    PrivateerA=dict(fore0=["SailMainLowA", "SailMainLowB"], fore1=["SailMainMidA", "SailMainMidB"], fore2=["SailMainTopA", "SailMainTopB"], main0=["SailMainLowC", "SailMainLowD"], main1=["SailMainMidC", "SailMainMidD"], main2=["SailMainTopC", "SailMainTopD"],
                    jib0=["SailFrontB"], jib1=["SailFrontA"], foresail=["SailMidA", "SailMidC"], stay1=["SailMidB", "SailMidE"], stay2=["SailMidD", "SailMidF", "SailMidG"], spanker=["SailRearC", "SailRearB"], gafftop=["SailRearA"],
                    lateen=["SailRearC", "SailRearB"], lateen_main=["SailMidA", "SailMidC"], lateen_fore=["SailFrontB", "SailFrontA"], sprit0=["SailMainLowC", "SailMainLowD"]),
    Caravel=dict(fore0=["SailFrontUpRight", "SailFrontUpLeft"], fore1=["SailFrontDownRight", "SailFrontDownLeft"], main0=["SailMainUpRight", "SailMainUpLeft"], main2=["SailMainDownRight", "SailMainDownLeft"], main1=["SailTopDownLeft", "SailTopDownRight"], lateen=["SailRearBase"], lateen2=["SailRearUpRight"], spanker=["SailRearBase"], sprit0=["SailFrontDownRight", "SailFrontDownLeft"], sprit=["SailFrontDownRight", "SailFrontDownLeft"]),
    IroncladA={})


class Sail:
    """cloth between four corners: a tack (fore or port, low), b clew, c peak, d throat (= c for a three-cornered sail). at(u, v, out): u from a to b, v from the foot up; loose(u, v): 0 fixed .. 1 free"""

    def __init__(q, a, b, c, d, lee, belly=.13, edge=(.6, .3, .0, .3), curve=(0, 0, 0, 0), deep=.44, fold=1.0, seed=0, flap=0.0):
        """lee: where the wind blows; belly: depth as part of the width; edge: how much foot, leech (b-c), head and luff (a-d) follow the belly; curve: metres the edges are cut outwards (+) or hollow (-); deep: height of the deepest point"""
        q.a, q.b, q.c, q.d = [np.asarray(p, float) for p in (a, b, c, d)]
        q.lee, q.edge, q.curve, q.deep, q.fold, q.seed, q.flap = unit(lee), edge, curve, deep, fold, seed, flap
        q.w = max(np.linalg.norm(q.b - q.a), np.linalg.norm(q.c - q.d))
        q.h = max(np.linalg.norm(q.c - q.b), np.linalg.norm(q.d - q.a))
        q.belly = belly * min(q.w, q.h * 1.3)
        q.rob = max(2, int(round(q.w / .75)))
        q.rnd = np.random.default_rng(seed).random(8)

    def loose(q, u, v):
        ef, el, eh, er = q.edge
        s = lambda t: 1 - np.abs(2 * np.clip(t, 0, 1) - 1) ** 2.4
        g = math.log(.5) / math.log(q.deep)
        side = (1 - v) * ef * s(u) + v * eh * s(u) + u * el * s(v) + (1 - u) * er * s(v)
        return side + (1 - .5 * (ef + el + eh + er)) * s(u) * s(np.clip(v, 1e-6, 1) ** g)

    def at(q, u, v, out=0.0):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        P = q._at(u, v)
        if np.any(out):
            P = P + q.normal(u, v) * np.asarray(out)[..., None]
        return P

    def normal(q, u, v):
        e = .01
        n = np.cross(q._at(np.clip(u + e, 0, 1), v) - q._at(np.clip(u - e, 0, 1), v), q._at(u, np.clip(v + e, 0, 1)) - q._at(u, np.clip(v - e, 0, 1)))
        n = np.where(np.linalg.norm(n, axis=-1, keepdims=True) < 1e-7, q.lee, n)
        return unit(n * np.sign((n * q.lee).sum(-1, keepdims=True) + 1e-9))

    def _at(q, u, v):
        U, V = u[..., None], v[..., None]
        P = (1 - V) * ((1 - U) * q.a + U * q.b) + V * ((1 - U) * q.d + U * q.c)
        arch = lambda t: 4 * t * (1 - t)
        x, y = unit(q.b - q.a + q.c - q.d), unit(q.c - q.b + q.d - q.a)
        cf, cl, ch, cr = q.curve
        P = P + y * (-(1 - V) * cf * arch(U) + V * ch * arch(U)) + x * (U * cl * arch(V) - (1 - U) * cr * arch(V))
        f = q.belly * q.loose(u, v)
        if q.fold:
            for k, (cu, r) in enumerate(((0, u), (1, 1 - u))):  # creases that spread from the two lower corners
                dx, dy = r * q.w, v * q.h
                D = np.hypot(dx, dy) + 1e-6
                f = f + q.fold * .032 * np.minimum(D, 3.0) * np.exp(-(D / (.42 * q.h)) ** 2) * np.cos(np.arctan2(dy, dx) * 11 + q.rnd[k] * 6)
            hd = (1 - v) * q.h
            f = f + q.fold * .05 * np.exp(-hd / 1.3) * (np.abs(np.sin(np.pi * u * q.rob)) - .5) * (hd > .02)
            f = f + q.fold * .02 * q.belly * np.sin(u * 7 + q.rnd[2] * 6 + v * 3) * arch(u) * arch(v)
        P = P + q.lee * f[..., None]
        P[..., 2] += .02 * q.fold * np.abs(np.sin(np.pi * u * q.rob)) * (v > .995) * -4.0
        return P


def _bones(s, key, bones):
    pool = POOL[s.model]
    if bones is not None:
        return list(np.atleast_1d(bones)) if len(np.atleast_1d(bones)) else []
    used = s.__dict__.setdefault("used", {})
    if key in pool:
        used[key] = 1
        return pool[key]
    kind = key[:3]
    for k in pool:
        if k not in used and (k[:3] == kind or (k[0] in "js") == (key[0] in "jsg")):
            used[k] = 1
            return pool[k]
    return []


@method
def _hang(s, key, q, mt=None, bones=None, size=.72, bolt=None, reefs=(), points=.75, bunt=0, cut="up", bands=True, label="sails", rope=None, loose=.5, decal=None, emblem=()):
    """sews a Sail and binds it to its bones. mt: material from canvas(); reefs: heights (parts of the height) of the reef bands, points: distance of the reef points (size, points: metres on a ship of 45 m, larger ships get coarser ones); bunt: number of buntlines on the fore side;
    cut: seams run "up" (parallel to the sides) or along the "leech"; decal: material of a painted picture, or (material, u0, u1, v0, v1); emblem: [(material, four-cornered pieces in metres, (u, v) of their middle)], see cross()"""
    s.sails[key] = q
    mt = mt or CLOTH
    names = _bones(s, key, bones)
    q.bones = names
    k = len(names)
    spots = [(.5, .45)] if k == 1 else [(.27, .45), (.73, .45)] if k == 2 else [(.5, .2 + .3 * i) for i in range(k)]
    for b, (u, v) in zip(names, spots):
        s.place.setdefault(b, tuple(q.at(np.array(u), np.array(v))))
    top = float(np.max(q.loose(*np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 15)))))

    def bind(p, u, v):
        u, v = [np.broadcast_to(np.asarray(e, float).ravel(), (len(p.v),)) if np.size(e) in (1, len(p.v)) else np.repeat(np.asarray(e, float).ravel(), len(p.v) // np.size(e)) for e in (u, v)]
        w = loose * q.loose(u, v) / top
        if not k:
            return p.skin(s.R["body"])
        g = np.stack([np.exp(-((u - a) * 2.6) ** 2 - ((v - b) * 1.6) ** 2) for a, b in spots])
        g = g / g.sum(0) * w
        p.w = {n: e for n, e in zip(names, g)}
        p.w[s.R["body"]] = 1 - g.sum(0)
        return p
    q.bind = bind
    size, points = size * s.u, points * s.u
    nu, nv = max(5, int(round(q.w / size))), max(5, int(round(q.h / size)))
    us, vs = np.linspace(0, 1, nu + 1), np.array(sorted(set(np.round(np.concatenate([np.linspace(0, 1, nv + 1), [.02, .98]]), 4))))
    U, V = np.meshgrid(us, vs)
    P = q.at(U, V)
    if cut == "leech":                                          # seams parallel to the after edge
        t = unit(q.c - q.b)
        x = unit((q.b - q.a) - t * ((q.b - q.a) @ t))
        uv = np.stack([(P - q.b) @ x, (P - q.b) @ t], -1)
    else:
        uv = np.stack([(U - .5) * q.w, V * q.h], -1)
    p = skin(P, mt, uv)
    if q.normal(np.array(.5), np.array(.5)) @ np.cross(P[1, 1] - P[1, 0], P[2, 0] - P[1, 0]) < 0:
        p = p.flip()
    d = np.minimum(np.minimum(U * q.w, (1 - U) * q.w), np.minimum(V * q.h, (1 - V) * q.h))
    p.at["hem"] = (d.ravel() < .3).astype(float)
    it = [bind(p, U.ravel(), V.ravel())]
    r = bolt or s.least(.028, .028)
    n1, n2 = nu + 1, nv + 1
    eu = np.concatenate([np.linspace(0, 1, n1)[:-1], np.ones(n2 - 1), np.linspace(1, 0, n1)[:-1], np.zeros(n2 - 1)])
    ev = np.concatenate([np.zeros(n1 - 1), np.linspace(0, 1, n2)[:-1], np.ones(n1 - 1), np.linspace(1, 0, n2)[:-1]])
    E = q.at(eu, ev)
    ok = np.concatenate([[True], np.linalg.norm(np.diff(E, axis=0), axis=1) > 1e-3])
    it.append(bind(tube(E[ok], r, 4 if s.u < 1.3 else 3, rope or HEMP, closed=True), eu[ok], ev[ok]))
    for v in reefs:                                             # reef bands with their short lines
        u = np.linspace(.012, .988, nu + 1)
        dv = .16 / q.h
        for o in (.018, -.018):
            B = np.stack([q.at(u, np.full(len(u), v - dv), o), q.at(u, np.full(len(u), v + dv), o)])
            it.append(bind(skin(B, mt, np.stack([np.tile(u * q.w * 0 + .3, (2, 1)), np.tile(u[None] * q.w, (2, 1))], -1), flip=o < 0), np.tile(u, 2), np.repeat([v - dv, v + dv], len(u))))
        if points:
            u = np.arange(points / 2, q.w - points / 4, points) / q.w
            vv = np.full(len(u), v)
            for sd in (.03, -.03):
                a, c = q.at(u, vv, sd), q.at(u + .05 / q.w, vv - .55 / q.h, sd * 1.7)
                it.append(bind(ropes(a, c, s.least(.013, .013), HEMP, 3), np.repeat(u, 6), np.repeat(vv, 6)))
    for i in range(bunt):
        u = np.full(8, (i + .8) / (bunt + .6))
        v = np.linspace(0, .99, 8)
        it.append(bind(tube(q.at(u, v, .05), s.least(.014, .013), 3, HEMP, caps=False), u, v))
    if decal:
        dm, u0, u1, v0, v1 = decal if isinstance(decal, tuple) else (decal, 0, 1, 0, 1)
        a, b = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 13))
        for o in (.022, -.022):
            uu, vv = u0 + (u1 - u0) * a, v0 + (v1 - v0) * b
            x = skin(q.at(uu, vv, o), dm, np.stack([1 - a, b], -1), flip=o < 0)
            it.append(bind(x, uu.ravel(), vv.ravel()))
    for dm, quads, (u0, v0) in emblem:
        for Q in np.asarray(quads, float):
            a, b = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))
            xz = ((1 - a) * (1 - b))[..., None] * Q[0] + (a * (1 - b))[..., None] * Q[1] + (a * b)[..., None] * Q[2] + ((1 - a) * b)[..., None] * Q[3]
            vv = v0 + xz[..., 1] / q.h
            uu = u0 + xz[..., 0] / (np.linalg.norm(q.b - q.a) * (1 - vv) + np.linalg.norm(q.c - q.d) * vv)
            it += [bind(skin(q.at(uu, vv, o), dm, xz, flip=o < 0), uu.ravel(), vv.ravel()) for o in (.025, -.025)]
    s.add(it, label)
    return q


def cross(h=4.0, w=None, arm=.13, flare=.42, low=0.0):
    """cross for a sail: height, width, arm: thickness in the middle and flare: breadth of the ends as parts of h; low: metres the lower arm is longer"""
    a, b, H, W = arm * h / 2, flare * h / 2, h / 2, (w or h) / 2
    return [[(-a, -a), (a, -a), (a, a), (-a, a)], [(-a, a), (a, a), (b, H), (-b, H)], [(-b, -H - low), (b, -H - low), (a, -a), (-a, -a)], [(a, -a), (W, -b), (W, b), (a, a)], [(-W, -b), (-a, -a), (-a, a), (-W, b)]]


@method
def _square(s, mast, i, foot=None, width=None, belly=.15, lift=.3, slack=0.0, **kw):
    """square sail on yard i of a mast; it reaches down to the yard below, or to the height foot with the half width at the foot; belly: depth as part of the width; other options as in hang()"""
    y = s.yards[mast + str(i)]
    o = y.rad(.9) + .04
    d, c = y.arm(np.array(.925), o, -.04), y.arm(np.array(-.925), o, -.04)
    lo = s.yards.get(mast + str(i - 1))
    if foot is None and lo is not None:
        a, b = lo.arm(np.array(.93), lo.rad(.9) + .05, lift), lo.arm(np.array(-.93), lo.rad(.9) + .05, lift)
        cv = -.05 * (y.z - lo.z)
    else:
        w = width or y.half * .95
        z = foot if foot is not None else y.z * .4
        a, b = y.c + y.a * w + y.n * o, y.c - y.a * w + y.n * o
        a, b = np.array([a[0], a[1], z]), np.array([b[0], b[1], z])
        cv = -.05 * (y.z - z)
    q = Sail(a, b, c, d, y.n + np.array([0, 0, .12]), belly, edge=(.62, .34, 0, .34), curve=(cv, -.02 * y.half, 0, -.02 * y.half), seed=i + len(mast))
    kw = {**dict(reefs={0: (.88,), 1: (.88, .77, .66)}.get(i, ()), bunt={0: 4, 1: 4}.get(i, 2)), **kw}
    return s.hang(mast + str(i), q, **kw)


@method
def _staysail(s, key, a, b, clew, t0=.08, t1=.9, belly=.1, lee=(.25, -1, .05), sheet=True, **kw):
    """three-cornered sail on the stay from a (low) to b (high): the luff uses the part t0 .. t1 of it; clew: its free corner; sheet: its ropes to the rails"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p, h = a + (b - a) * t0, a + (b - a) * t1
    q = Sail(p, clew, h, h, lee, belly, edge=(.55, .35, 0, .06), curve=(.035 * np.linalg.norm(np.subtract(clew, p)), -.02 * np.linalg.norm(np.subtract(h, clew)), 0, 0), deep=.36, seed=len(s.sails), fold=.8)
    s.hang(key, q, cut="leech", **kw)
    v = np.linspace(.03, .97, max(4, int(np.linalg.norm(h - p) / 1.1)))
    L = p + (h - p) * v[:, None]
    f = frame(h - p)
    s.add(join([tube([x + (f[:, 1] * math.cos(e) + f[:, 2] * math.sin(e)) * s.least(.05, .05) for e in np.arange(6) * np.pi / 3], s.least(.012, .013), 4, "wood #5a4630", closed=True) for x in L]), "rigging")
    if sheet:
        c = q.b
        x = max(c[0] - .11 * s.L, s.xa + .5)
        r = [s.H(x, float(s.top(x)) + .05) * (1, e, 1) - (0, e * s.thick * .5, 0) for e in (-1, 1)]
        n = unit(np.array(r) - c)
        s.add([ropes([c + n[0] * .5, c + n[0] * .5 + (0, .05, 0)], [r[0], r[0] + (.3, 0, 0)], s.least(.014, .02), HEMP, 3), ropes([c, c], c + n * .4, s.least(.016, .022), HEMP, 3), ropes([c + n[1] * .5], [r[1]], s.least(.014, .02), HEMP, 3, sag=.05 * np.linalg.norm(r[1] - c))] + [block(c + v * .5, .24, v) for v in n], "rigging")
    return q


@method
def _gaff(s, key, mast, boom=None, gaff=None, low=None, high=None, swing=8, peak=38, rise=4, belly=.09, foot=None, mt=None, sail=True, hoop=.9, lee=(.1, -1, 0), jaws=True, d=None, cloth=None, tackle=True, vangs=True, **kw):
    """fore-and-aft sail behind a mast on a gaff and a boom. low, high: heights of boom and gaff at the mast; boom, gaff: their lengths; swing: degrees to leeward (starboard); peak, rise: slope of gaff and boom; mt: wood, cloth: canvas; foot: clew without a boom: length of the foot; tackle: halyards, topping lifts and sheet, vangs: ropes from the end of the gaff to the quarters"""
    m = s.masts[mast]
    mt = wood(mt or "#a0672f")
    a0, g = math.radians(swing), []
    A, D = m.at(low, 0) - (m.rad(low) + .12, 0, 0), m.at(high, 0) - (m.rad(high) + .12, 0, 0)
    dr = lambda ang, k=1.0: np.array([-math.cos(a0 * k) * math.cos(math.radians(ang)), -math.sin(a0 * k) * math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    B = A + dr(rise) * (boom or foot)
    C = D + dr(peak, 1.35) * gaff
    r = lambda L: (d or .0125 * L + .03)
    it = [spar([D + (C - D) * t for t in (0, .3, .7, 1.06)], np.array([.95, 1, .8, .5]) * r(gaff), mt, 9)]
    if boom:
        it.append(spar([A + (B - A) * t for t in (0, .35, .7, 1.05)], np.array([.8, 1, .95, .6]) * r(boom), mt, 10))
    if jaws:
        for p, q in ((D, C),) + (((A, B),) if boom else ()):
            t = unit(q - p)
            sd = unit(np.cross(t, (0, 0, 1)))
            w = m.rad(p[2]) + .05
            it += [bar([p + t * .5 + sd * e * .1, p + t * .1 + sd * e * w, p - t * (w * 1.7) + sd * e * w], .1, .16, mt) for e in (-1, 1)]
    s.add(it, "spars")
    s.yards[key] = dict(A=A, B=B, C=C, D=D)
    if tackle:
        k = s.least(.016, .02)
        h = m.z[0] - .1 if len(m.z) > 1 else min(m.hound, high + .45 * gaff)
        h = max(h, high + .7)
        M = m.at(h, 0) - (m.rad(h) + .1, 0, 0)
        P = [D + (C - D) * f for f in (.12, .5, .88)]
        a, b, c = [P[0], P[1], P[2]], [M - (0, 0, .5), M, M + (0, 0, .15)], [block(M + (-.05, 0, -.12), .28), block(P[0] + (0, 0, .2), .26), block(P[1] + (0, 0, .15), .22)]
        if vangs:
            x = max(s.xa + .5, C[0] - 1.5)
            a += [C, C]
            b += [s.H(x, float(s.top(x)) + .05) * (1, e, 1) for e in (1, -1)]
        E = A + (B - A) * (.78 if boom else 1.0)
        if boom:
            a += [A + (B - A) * .93 + (0, e * r(boom), 0) for e in (1, -1)]
            b += [M + (0, e * .12, -.1) for e in (1, -1)]
        x = min(max(E[0] - (0 if boom else .5), s.xa + .35), E[0] + 3)
        z = s.deckz(x) + .25 if x > s.xa + 1.2 else float(s.top(s.xa)) + s.sheer[1] + .1
        F = np.array([x, 0 if boom else E[1] - .6, z])
        d = unit(E - F)
        a += [E - (0, 0, .1), E + (.12, 0, -.1), E + (-.12, 0, -.1)]
        b += [F, F + (.12, 0, 0), F + (-.12, 0, 0)]
        s.add([ropes(a, b, k, HEMP, 3)] + c + [block(E - d * .35, .28, d), block(F + d * .3, .28, d)], "rigging")
    if not sail:
        return None
    q = Sail(A + (B - A) * .03 + (0, 0, .25), A + (B - A) * .97 + (0, 0, .28), D + (C - D) * .95 - (0, 0, .15), D + (C - D) * .03 - (0, 0, .15), lee, belly, edge=(.45 if boom else .6, .4, .1, .0), curve=((.03 if boom else -.03) * (boom or foot), .1, 0, 0), deep=.42, seed=len(s.sails), fold=.8)
    s.hang(key, q, mt=cloth, cut="leech", **kw)
    if hoop:
        z = np.arange(low + .6, high - .3, hoop)
        P = [tube([m.at(a, 0) + ((m.rad(a) + .07) * math.cos(e) - .03, (m.rad(a) + .07) * math.sin(e), .1 * math.cos(e)) for e in np.arange(10) * np.pi / 5], s.least(.022, .02), 4, "wood #6a5236", closed=True) for a in z]
        s.add(P, "rigging")
    return q


@method
def _gafftop(s, key, mast, gaff="spanker", head=None, belly=.06, side=-1, **kw):
    """three-cornered topsail between a gaff and the topmast. gaff: key of the gaff sail below; head: height of its upper corner"""
    m, g = s.masts[mast], s.yards[gaff]
    h = head or m.z[-1] * .955
    a, b, c = g["D"] + (0, side * .32, .55), g["C"] + (.1, side * .15, .12), m.at(h) + (-m.rad(h) - .06, side * .1, 0)
    q = Sail(a, b, c, c, (.1, side, 0), belly, edge=(.4, .45, 0, .08), curve=(-.03 * np.linalg.norm(b - a), -.03 * np.linalg.norm(c - b), 0, 0), deep=.4, seed=len(s.sails), fold=.8)
    return s.hang(key, q, cut="leech", **kw)


@method
def _studding(s, mast, i, sides=(1,), mt=None, **kw):
    """studding sails beside square sail i, set on the booms of the yard below (booms=True there). sides: 1 port, -1 starboard"""
    y, lo = s.yards[mast + str(i)], s.yards[mast + str(i - 1)]
    k = 1.34 - .02 * i
    for e in sides:
        d, c = [y.arm(np.array(e * f), .3, h) for f, h in ((.97, .1), (k, .3))]
        a, b = lo.arm(np.array(e * 1.02), .35, .35), lo.arm(np.array(e * 1.285), .35, .4)
        q = Sail(a, b, c, d, y.n + np.array([0, 0, .1]), .1, edge=(.5, .35, 0, .3), curve=(-.02 * y.half, -.02 * y.half, 0, 0), seed=i * 3 + e)
        nm = s.sails[mast + str(i)].bones if mast + str(i) in s.sails else []
        s.hang("stun%s%d%s" % (mast, i, "p" if e > 0 else "s"), q, mt=mt, bones=nm[:1] if e < 0 else nm[1:], bunt=0, **kw)
        s.add(spar([d - (c - d) * .06, c + (c - d) * .06], [.09, .07], "pine", 7), "spars")
        s.add(ropes([(c + d) / 2, b], [y.arm(np.array(e * .955)), lo.arm(np.array(e * 1.3), .2)], s.least(.016, .018), HEMP, 3), "rigging")


def furl(y, n=1.0, mt=None, t0=-.92, t1=.92, seg=9, seed=0):
    """sail rolled up on top of a yard with its gaskets; n: how fat"""
    t = np.linspace(t0, t1, 41)
    rng = np.random.default_rng(seed)
    r = y.r * n * (1.05 - .45 * np.abs(t) ** 1.5) * (1 + .12 * np.sin(t * 23 + seed) + .06 * rng.normal(size=41))
    r[[0, -1]] *= .35
    P = y.arm(t, y.r * .55, y.r * .75)
    a = np.arange(seg) * 2 * np.pi / seg
    e = np.array([0, 0, 1.0])
    k = 1 + .1 * np.sin(np.outer(np.arange(41), [1.7] * seg) + a * 3)
    Q = P[:, None] + (r[:, None] * k)[..., None] * (np.cos(a)[None, :, None] * y.n + np.sin(a)[None, :, None] * e * .85)
    b = np.linspace(2, 38, 13).astype(int)
    for i in b:
        Q[i] = P[i] + (Q[i] - P[i]) * .84
    it = [grid(Q, wrap=True, mat=mt or CLOTH, caps=True)]
    it += [tube(P[i] + (Q[i] - P[i]) * 1.06, .022, 4, HEMP, closed=True) for i in b]
    return join(it)


# ---------------------------------------------------------------- standing rigging
@method
def _channel(s, x0, x1, o, out=.7, mt="#2a2420", knees=True):
    """board on the side that spreads the shrouds, from X = x0 to x1 at height o, out metres wide"""
    mt = tim(mt)
    X = np.linspace(x0, x1, max(3, int((x1 - x0) / .9)))
    w = np.full(len(X), 1.0)
    P = s.H(X, o, .0) + unit(s.N(X, o) * (1, 1, 0)) * (out / 2 - .02)
    it = [bar(P, out + .04, .1, mt)]
    if knees:
        for x in np.linspace(x0 + .3, x1 - .3, max(2, int((x1 - x0) / 1.4))):
            a = s.H(x, o) + unit(s.N(x, o) * (1, 1, 0)) * out * .85
            it.append(bar([a - (0, 0, .06), s.H(x, o - .55, .05)], .09, .09, mt, cut=0))
    s.add(both(join(it)))


@method
def _shrouds(s, mast, x0, x1, n=7, o=3.6, out=.7, upper=4, gallant=3, back=2, gap=None, board=True, chains=1.1, dead=.15, r=None, mt=None, col="#2a2420", top=None, pull=.0, plain=False):
    """shrouds with ratlines, deadeyes, chains and channel for both sides. x0, x1: X of the last and the first shroud at the hull; n, upper, gallant: number for lower mast, topmast, topgallant; back: backstays; gap: distance of the ratlines (0 = none, None = fitting)
    o, out: height and width of the channel; board False: chains straight on the hull; plain: pole mast without top"""
    m = s.masts[mast]
    r = r or s.least(.018 + .036 * m.d, .042)
    rr, mt, gap = s.least(.009, .0125), mt or TAR, max(.42, .4 / s.k) if gap is None else gap
    x0 = max(x0, getattr(s, "aft", s.xa + .4) + .7 * back + .2)
    X = np.linspace(x1, x0, n)
    N = unit(s.N(X, o) * (1, 1, 0))
    if board:
        s.channel(x0 - .4 - .7 * back, x1 + .4, o, out, col)
    F = s.H(X, o) + N * out
    zt = top or (m.lvl[0] + .2 if m.lvl else m.hound)
    T = np.tile(m.at(zt, 0), (n, 1)) + np.c_[np.linspace(.6, -.6, n) * m.rad(zt), np.full(n, m.rad(zt) * .8), -np.linspace(0, .25, n)]
    d = unit(T - F)
    lo, up = F + d * (dead + .04), F + d * (dead * 3.1 + .45)
    it = [ropes(up + d * dead * .5, T, r, mt, 4), beads(lo, N, dead, dead * .7, seg=6 if s.u > 1.3 else 8), beads(up, N, dead, dead * .7, seg=6 if s.u > 1.3 else 8)]
    tw = unit(np.cross(d, N))
    for e in (-.5, 0, .5):
        it.append(ropes(lo + tw * dead * e, up + tw * dead * e, rr * 1.2, HEMP, 3))
    if chains:
        G = s.H(X - .25 * (X - m.x) / max(abs(x0 - m.x), 1) * -1, o - chains, .05)
        it += [ropes(lo, F - (0, 0, .05), .03, IRON, 4), ropes(F - (0, 0, .05) + tw * .04, G, .022, IRON, 4), ropes(F - (0, 0, .05) - tw * .04, G, .022, IRON, 4)]
        it.append(ropes(G + (0, 0, .12), s.H(X, o - chains - .28, .05), .045, IRON, 4))
    it.append(tube(up + d * dead * 1.7, max(rr * 1.6, .025), 5, mt))

    def rat(A, B, z0, z1, gap):
        z = np.arange(z0, z1, gap)
        k = lambda P, Q: P[None] + (Q - P)[None] * ((z[:, None] - P[None, :, 2]) / (Q - P)[None, :, 2])[..., None]
        i = np.unique(np.linspace(0, len(A) - 1, 2 + (len(A) > 3) + (len(A) > 7)).astype(int))
        L = k(A[i], B[i])
        it.append(ropes(L[:, :-1].reshape(-1, 3), L[:, 1:].reshape(-1, 3), rr, mt, 3))
    if gap:
        rat(up, T, float(up[:, 2].max()) + .45, zt - .9, gap)
    P = m.at(m.lvl[0], 0) if m.lvl and not plain else None
    if upper and P is not None and len(m.tops):
        wt, lt, f = m.tops[0]
        yy = wt * .455
        xx = P[0] + f * .35 + np.linspace(lt * .16, -lt * .34, upper)
        R = np.c_[xx, np.full(upper, yy), np.full(upper, P[2] + .1)]
        q = m.at(m.lvl[1] if len(m.lvl) > 1 else m.hound, 1)
        rt = m.rad(q[2])
        U = np.tile(q, (upper, 1)) + np.c_[np.linspace(.6, -.6, upper) * rt, np.full(upper, rt * .8), np.zeros(upper)]
        d1 = unit(U - R)
        dd = dead * .7
        it += [ropes(R + d1 * dd * 4, U, r * .7, mt, 4), beads(R + d1 * dd * 1.2, (0, 1, 0), dd, dd * .7, seg=6), beads(R + d1 * dd * 4, (0, 1, 0), dd, dd * .7, seg=6), ropes(R + d1 * dd * 1.2, R + d1 * dd * 4, rr * 2, HEMP, 3)]
        zf = m.lvl[0] - .13 * (m.lvl[0] - m.foot)               # futtock shrouds
        C = m.at(zf, 0) + (0, m.rad(zf) + .42, 0)
        it.append(ropes(R - (0, 0, .05), np.tile(C, (upper, 1)) + np.c_[np.linspace(.5, -.5, upper), np.zeros((upper, 2))], r * .7, mt, 4))
        it.append(ropes([C + (.7, 0, 0)], [C - (.7, 0, 0)], r * 1.2, mt, 5))
        if gap:
            rat(R + d1 * dd * 4, U, P[2] + 1.0, q[2] - .8, gap)
    B, E, Q = [], [], []
    if len(m.lvl) > 1 and gallant:
        wt, lt, f = m.tops[1]
        p, h = m.at(m.lvl[1], 1), m.at(m.hound)
        for x in np.linspace(.2, -.3, gallant):
            B.append(p + (x * lt + f * .4, wt * .5, 0)), E.append(h + (0, m.rad(m.hound), 0)), Q.append(r * .5)
    it.append(ropes(B, E, s.least(r * .5, .025), mt, 4) if B else None)
    if back and m.lvl:
        hi = [(m.lvl[1] if len(m.lvl) > 1 else m.hound, .8), (m.hound, .55), (m.z[-1] - .8, .45)]
        for i in range(min(back, 3)):
            z, k = hi[i]
            x = x0 - .7 - .7 * i
            f0 = s.H(x, o) + unit(s.N(x, o) * (1, 1, 0)) * out
            t0 = m.at(z) + (0, m.rad(z), 0)
            e = unit(t0 - f0)
            it += [ropes([f0 + e * .7], [t0], s.least(r * k, .028), mt, 4), beads([f0 + e * .15, f0 + e * .7], N[-1], dead * .75, dead * .5, seg=6), ropes([f0 + e * .15], [f0 + e * .7], rr * 2, HEMP, 3)]
            it.append(ropes([f0], [s.H(x + .1, o - chains, .05)], .028, IRON, 4) if chains else None)
    s.add(both(join(it)), "rigging")


@method
def _stay(s, a, b, r=.05, mt=None, sag=.0, heart=True, two=0.0):
    """stay from a (low end) to b (mast); heart: heart blocks and lashing at the low end; two: distance of a second (preventer) stay above it"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r, mt = s.least(r, .04), mt or TAR
    it = []
    for e in (0, two) if two else (0,):
        p, q = a + (0, 0, e), b + (0, 0, e)
        d = unit(q - p)
        if heart:
            it += [beads([p + d * .2, p + d * 1.0], np.cross(d, (0, 1, 0)) * 0 + (0, 1, 0), r * 3.2, r * 2.2, seg=8), ropes([p + d * .2 + (0, y, 0) for y in (-.05, .05)], [p + d * 1.0 + (0, y, 0) for y in (-.05, .05)], r * .5, HEMP, 3)]
            p = p + d * 1.0
        it.append(line(p, q, r, mt, sag, 6, 9 if sag else 2))
        if heart and r > .035:
            it.append(ball(1, mt, 8, (r * 3, r * 2, r * 2)).aim(q - d * 1.3, q - d * .3))
    s.add(it, "rigging")
    return a, b


# ---------------------------------------------------------------- bowsprit and head
class Bow:
    pass


@method
def _bowsprit(s, z, out, steeve=22, d=None, jib=0, fly=0, mt="#a87038", mt2=None, striker=0.0, sprit=0.0, gammon=(.9, 1.7), bob=2, guys=True, inside=3.5, horses=True, net=False, black=None, x=None, foot=1.6):
    """bowsprit over the stem at height z, out metres outboard, rising steeve degrees; jib, fly: how far jibboom and flying jibboom reach beyond it; striker: length of the dolphin striker; sprit: half length of a spritsail yard; gammon: places of the lashings; bob: bobstays; net: net under it"""
    b = s.bow = Bow()
    a = math.radians(steeve)
    u, n = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
    x = float(np.interp(z, s.stemline[:, 1], s.stemline[:, 0])) if x is None else x
    p0 = np.array([x, 0, z])
    d = d or .062 * out + .12
    w = wood
    mt, mt2, black = w(mt), w(mt2 or mt), w(black) if black else BLACK
    R = lambda t: d / 2 * np.interp(t, [-inside, 0, out], [.95, 1, .72])
    b.at = lambda t, up=0.0: p0 + np.asarray(t, float)[..., None] * u + up * n
    b.u, b.n, b.out, b.d = u, n, out, d
    t = np.array([-inside, 0, out * .33, out * .66, out])
    it = [spar(b.at(t), R(t), mt, 14)]
    r1 = d * .3
    up = d * .36 + r1 + .04
    b.jat = lambda t: b.at(t, up if jib else 0.0)
    b.end = b.at(np.array(out))
    b.jend = b.jat(np.array(out + jib))
    if jib:
        t = np.array([out * .55, out * .8, out, out + jib * .6, out + jib])
        it.append(spar(b.jat(t), r1 * np.array([.9, 1, 1, .85, .5]), mt2, 10))
        c = b.at(np.array(out - .05), up * .5)
        it.append(brick(.26, d * 1.05, up + d * 1.15, black).xf(np.stack([u, (0, 1, 0), n], 1)).move(*c))
        it += [tube([b.jat(np.array(e - .05)), b.jat(np.array(e + .05))], r1 * 1.25, 10, IRON) for e in (out * .58, out * .8)]
        it += [brick(1.1, .1, d * .34, black).xf(np.stack([u, (0, 1, 0), n], 1)).move(*(b.at(np.array(out - .9), .0) + (0, e * d * .42, 0))) for e in (-1, 1)]   # bees
    if fly:
        f = np.array([out + jib * .35, out + jib, out + jib + fly])
        g = r1 * .9 + .1
        it.append(spar(b.jat(f) + n * g, r1 * np.array([.6, .6, .3]), mt2, 8))
        it.append(tube([b.jat(np.array(out + jib - .05)) + n * g * .5, b.jat(np.array(out + jib + .05)) + n * g * .5], r1 * 1.3, 8, IRON, ry=None))
        b.fend = b.jat(np.array(out + jib + fly)) + n * g
    else:
        b.fend = b.jend
    s.add(it, "spars")
    it, tar = [], TAR
    r = s.least(.04, .036)
    xs = lambda z: float(np.interp(z, s.stemline[:, 1], s.stemline[:, 0]))
    for i in range(bob):
        zz = .35 + .5 * i
        q = getattr(s, "knee", None)
        a0 = np.array([(q(zz) if q else xs(zz)) - .12, 0, zz])
        e = b.at(np.array(out * (.95 - .28 * i)), -d * .33)
        it.append(ropes([a0], [e], r, tar, 5))
        it.append(beads([e + unit(a0 - e) * .5, e + unit(a0 - e) * .95], (0, 1, 0), .13, .09))
    for tg in gammon:
        P = b.at(np.array(float(tg)))
        for k in range(5):
            c = P + u * (k - 2) * r * 2.1
            w2, h = d / 2 + r, max(.6, d * 1.15)
            it.append(tube([c + n * w2, c + n * w2 * .6 + (0, w2 * .8, 0), c + (0, w2, 0), c + (.1, .12, -h), c + (.1, -.12, -h), c + (0, -w2, 0), c + n * w2 * .6 - (0, w2 * .8, 0)], r, 4, HEMP, closed=True))
    side = both(ropes([s.H(s.xf - 1.5, z - s.S(s.xf) - .8, .02)], [b.at(np.array(out * .9)) + (0, d * .3, 0)], r * .9, tar, 5))
    it.append(side)
    tip = None
    if striker:
        c = b.at(np.array(out + .12))
        tip = c - n * striker + u * striker * .12
        s.add(spar([c, tip], [.1, .06], mt2, 8), "spars")
        it += [ropes([b.jend, b.jat(np.array(out + jib * .6))], [tip + (0, 0, .05), tip + (0, 0, .3)], r * .7, tar, 4)]
        it.append(both(ropes([tip + (0, 0, .1)], [s.H(s.xf - .8, min(z - s.S(s.xf) - 1.4, 2.4), .02)], r * .7, tar, 4)))
    if sprit:
        y = Yard(b.at(np.array(out * .62), -d * .5 - .012 * sprit - .06), sprit, .0105 * 2 * sprit, 0)
        s.yards["sprit0"] = y
        y.z, y.mast, y.i = y.c[2], "bow", 0
        e = np.array([-1, -.75, -.5, -.25, 0, .25, .5, .75, 1])
        s.add(spar(y.arm(e), y.rad(e), mt2, 8), "spars")
        it.append(both(ropes([y.arm(np.array(.94)), y.arm(np.array(.5))], [b.end, b.end], r * .5, tar, 3)))
        g = y.arm(np.array(.8))
    else:
        g = b.at(np.array(out * .75)) + (0, 1.4, -.2)
    if jib and guys:
        it.append(both(ropes([b.jend, g], [g, s.H(s.xf - 2.6, z - s.S(s.xf) - .2, .03)], r * .6, tar, 4)))
    if horses and jib:
        t = np.linspace(out, out + jib * .95, 7)
        P = b.jat(t) + np.c_[np.zeros(7), np.full(7, .22), -.75 * np.sin(np.linspace(.15, np.pi - .1, 7)) ** .7]
        it.append(both(tube(P, s.least(.018, .016), 4, tar, caps=False)))
    if net:
        t = np.linspace(.5, out + jib * .75, 26)
        w2 = .95 * np.sin(np.linspace(.35, 2.6, 26)) + .1
        A = b.at(t, -.05) + np.c_[np.zeros(26), w2, np.zeros(26)]
        M = b.at(t, -.55) * (1, 1, 1)
        q = s.least(.012, .012)
        it += [both(tube(A, s.least(.022, .02), 4, tar, caps=False)), both(ropes(A[:-1], M[1:], q, HEMP, 3)), both(ropes(A[1:], M[:-1], q, HEMP, 3)), ropes(M[:-1], M[1:], q, HEMP, 3)]
    s.add(it, "rigging")
    b.tip = tip
    return b


@method
def _head(s, reach=3.3, nose=3.2, root=-2.0, top=None, rails=2, timbers=4, mt="#6a4a2a", trim="#d0a040", width=.3, back=2.6, figure=None, tilt=8, grating_=True, board=None, hawse=.3, thick=.24, cheeks=2):
    """the knee before the stem with its rails. reach: how far it stands out, nose: height of its tip, top: height where the main rail meets the hull (None = no rails); rails: how many a side; timbers: uprights between them; back: where the rails start on the side, metres aft of the stem
    figure: figurehead (a Part looking to +X, its base at the origin); board: material of the trail boards between the cheeks; hawse: radius of the hawse holes (0 = none)"""
    mt, trim = tim(mt, planks, w=.35), tim(trim, streak=.1, gloss=.2)
    xs = lambda z: float(np.interp(z, s.stemline[:, 1], s.stemline[:, 0]))
    F = path([(xs(root) - .06, root), (xs(root * .5) + .05 * reach, root * .5), (xs(0) + .13 * reach, 0), (xs(.35 * nose) + .27 * reach, .35 * nose), (xs(.7 * nose) + .55 * reach, .68 * nose), (xs(nose) + .97 * reach, nose - .05)], 22)
    s.knee = lambda z: float(np.interp(z, F[:, 1], F[:, 0]))
    B = [(xs(nose) + reach, nose + .22), (xs(nose) + .72 * reach, nose + .2), (xs(nose) + .4 * reach, nose + .3), (xs(nose) + .15 * reach, nose + .5), (xs(nose + .6), nose + .75)]
    K = np.array([(xs(z) - .1, z) for z in np.linspace(nose + .7, root, 14)])
    p = plate(np.concatenate([F, B, K]), width, mt, bevel=.035)
    x0, x1 = xs(0), xs(nose) + reach
    p = p.bend(lambda v: v * (1, 1, 1) * np.c_[np.ones(len(v)), 1 - .5 * np.clip((v[:, 0] - x0) / (x1 - x0), 0, 1), np.ones(len(v))])
    p.at["wet"] = np.clip(1 - p.v[:, 2] / .55, 0, 1)
    it = [p]
    tip = np.array([xs(nose) + reach * .97, 0, nose + .1])
    kx = lambda f, z: xs(z) + reach * f
    side, L = [], []
    dz = s.S(s.xf)
    for j in range(cheeks):
        o = nose * (.9 - .18 * j)
        P = [s.H(s.xf - x, s.oz(s.xf - x, o - .04 * x), .06) for x in (back * .9, back * .45, .3)]
        P += [np.array([kx(.3 - .06 * j, o), width * .62, o + .02]), np.array([kx(.66 - .1 * j, o), width * .42, o + .035 * nose + .03 * nose * j]), np.array([kx(.95 - .13 * j, o), width * .3, o + .12 * nose + .065 * nose * j])]
        Q = path(P, 15)
        side.append(bar(Q, thick, thick * .8, trim, scale=np.linspace(1, .45, 15)))
        L.append(Q)
    if board and cheeks > 1:
        n = 14
        i = np.linspace(6, 14, n).astype(int)
        A = np.stack([L[1][i] + (0, .03, .06), L[0][i] + (0, .03, -.06)])
        side.append(skin(A, board, np.stack(np.broadcast_arrays(np.linspace(0, 1, n)[None], np.array([[0], [1]])), -1), flip=True))
    R = []
    if top is not None:
        e = min(1.0, .3 * nose)
        for j in range(rails):
            o, f = top - .17 * top * j, 1 - .09 * j
            zt = nose + e * (1.3 - .75 * j)
            X1 = s.xf - back * .42
            A = [s.H(x, q, .07) for x, q in ((s.xf - back - .3 * j, o), (s.xf - back * .72, o - .06 * e), (X1, o - .22 * e))]
            c = np.array([kx(.9 * f, zt), .17 * e, zt])         # from the side a smooth sweep down and up again to the back of the figurehead
            d = np.linalg.norm(c - A[2])
            t0, t1 = unit(A[2] - A[1]) * d * 1.05, unit([1, -.12, .62]) * d * .95
            u = np.linspace(0, 1, 13)[1:, None]
            h = (2 * u ** 3 - 3 * u ** 2 + 1) * A[2] + (u ** 3 - 2 * u ** 2 + u) * t0 + (3 * u ** 2 - 2 * u ** 3) * c + (u ** 3 - u ** 2) * t1
            Q = np.concatenate([A, h])
            side.append(bar(Q, thick * .8, thick, trim, scale=np.linspace(1, .5, len(Q))))
            side.append(volute(Q[0] + (.02, 0, 0), 200, thick * 2.2, 1.1, .3, -1, ((1, 0, 0), (0, 0, 1)), trim, n=11))
            R.append(Q)
        for f in np.linspace(.12, .74, timbers):
            x = kx(f, nose)
            at = lambda Q: np.array([np.interp(x, Q[:, 0], Q[:, k]) for k in range(3)])
            low = at(L[0]) if L else np.array([x, width * .5, nose])
            P = [low + (0, .02, 0)] + [at(q) + (0, -.02, 0) for q in R[::-1]]
            P = path([P[0] * (1, .7, 1) - (0, 0, .1)] + P, 7)
            side.append(bar(P, thick * .66, thick * .5, trim, up=(0, 1, 0), cut=0))
        if grating_:
            X = np.arange(xs(nose) + .1, kx(.72, nose), .2)
            Y = np.interp(X, R[0][:, 0], R[0][:, 1]) - .05
            Z = np.interp(X, R[0][:, 0], R[0][:, 2]) - .12
            it += [bar([(x, -y, z), (x, y, z)], .07, .07, "#a08458" if 0 else mt, cut=0) for x, y, z in zip(X, Y, Z)]
            it += [bar(np.c_[X, Y * e, Z + .05], .07, .05, mt, cut=0) for e in (-.75, -.25, .25, .75)]
    if hawse:
        for x in (1.0, 1.0 + hawse * 3.4):
            m = s.side(s.xf - x, nose - dz - .15, .02)
            q = lathe([(hawse * .62, 0), (hawse * .62, .09), (hawse, .09), (hawse * 1.12, .05), (hawse * 1.15, -.05)], 14, trim) + cyl(hawse * .66, .03, 14, DARK).move(0, 0, .0)
            side.append(q.xf(rot("x", -90)).xf(m))
            s.__dict__.setdefault("hawse", []).append(m[:3, 3])
    s.add(it + [both(join(side))])
    if figure is not None:
        s.add(figure.rot("y", tilt).move(*tip), "fittings")
    s.headrails = R
    return tip


@method
def _cathead(s, X, o, out=1.5, w=.32, mt="#2a2420", trim=None, anchor_=None, cable=True, fluke=None):
    """beam that carries the anchor, on both sides; anchor_: a Part from anchor(), stowed along the side behind it; fluke: height o where its crown is lashed"""
    mt = tim(mt)
    n = unit(s.N(X, o) * (1, 1, 0) + (.35, 0, .28))
    p = s.H(X, o)
    e = p + n * out
    it = [bar([p - n * .9, e], w, w * 1.1, mt), bar([p + n * out * .75 - (0, 0, w * .5), s.H(X - .1, o - .9, .05)], w * .7, w * .7, mt)]
    it.append(ball(1, trim or GILT, 10, (.05, w * .42, w * .42)).aim(e - n * .02, e + n * .06))
    if anchor_ is not None:
        L = float(np.ptp(anchor_.v[:, 0]))
        r = e + (0, 0, -.55)
        c = s.H(X - L * .98, (o - .5) if fluke is None else fluke, .34)
        ax = unit(r - c)
        az = unit(np.array([0, 0, 1.0]) - ax * ax[2])
        q = anchor_.xf(np.stack([ax, np.cross(az, ax), az], 1)).move(*r)
        it += [q, ropes([e - (0, 0, .1)] * 2, [r + (.05, 0, 0), r - (.05, 0, 0)], .035, HEMP, 4), block(r + (0, 0, .2), .34)]
        it.append(ropes([c + (.6, .05, .1), c + (.3, .05, .1)], [s.H(X - L * .8, float(s.top(X - L)), .02)] * 2, .03, HEMP, 4))
        if cable and getattr(s, "hawse", None):
            h = s.hawse[0]
            it.append(line(h, r, .075, HEMP, .6, 6, 9))
    s.add(both(join(it)), "fittings")


def anchor(L=4.6, mt=None, wood="#4a3422"):
    """anchor with a wooden stock: ring at the origin, shank along -X, stock along Z, arms along Y"""
    mt, wood = mt or "castiron #1f1e1c scale=3", timber(wood)
    q = L * .045
    it = [bar([(-.05 * L, 0, 0), (-.95 * L, 0, 0)], q, q * 1.1, mt, scale=np.array([.8, 1.15]))]
    a = np.linspace(-1, 1, 13)
    P = np.c_[-L * (1 - .20 * np.abs(a) ** 1.7), a * L * .34, np.zeros(13)]
    it.append(bar(P, q * 1.2, q * 1.2, mt, scale=1.25 - .75 * np.abs(a)))
    for e in (-1, 1):                                           # palms
        d = unit(P[-1] - P[-3]) if e > 0 else unit(P[0] - P[2])
        c = P[-2 if e > 0 else 1]
        n = unit(np.cross(d, (0, 0, 1)) * -e)
        n = n if n[0] > 0 else -n
        o = [(-.13 * L * .9, 0), (-.05 * L, .075 * L), (.02 * L, .07 * L), (.075 * L, 0), (.02 * L, -.07 * L), (-.05 * L, -.075 * L)]
        it.append(plate(o, q * .35, mt, plane="xy").xf(np.stack([d, np.cross(n, d), n], 1)).move(*(c + n * q * .5)))
    it.append(tube([(.02 * L + .05 * L * math.cos(e), .05 * L * math.sin(e), 0) for e in np.arange(12) * np.pi / 6], q * .3, 6, mt, closed=True))
    st = bar([(-.1 * L, 0, z * L * .46) for z in (-1, -.35, 0, .35, 1)], q * 1.9, q * 2.1, wood, up=(1, 0, 0), scale=np.array([.5, .95, 1.05, .95, .5]))
    it += [st] + [box(q * 2.2 * k, q * 2.0 * k, .05, mt).move(-.1 * L, 0, z * L * .46) for z, k in ((-.75, .72), (-.4, .97), (.4, .97), (.75, .72), (-.14, 1.08), (.14, 1.08))]
    return join(it)


# ---------------------------------------------------------------- running rigging
@method
def _running(s, lead=None, braces=True, lifts=True, sheets=True, falls=3, r=.017):
    """lifts, braces, sheets, tacks and halyards for all square yards. lead: {yard: (point for the port brace)} where the automatic place does not suit"""
    r, lead = s.least(r, .021), lead or {}
    order = sorted(s.masts.values(), key=lambda m: -m.x)
    A, B, C = [], [], []
    for key, y in s.yards.items():
        if not isinstance(y, Yard) or y.mast not in s.masts:
            continue
        m = s.masts[y.mast]
        k = order.index(m)
        arms = [y.arm(np.array(e * .955)) for e in (1, -1)]
        if lifts:
            z = m.z[y.i] - .15 if y.i < len(m.z) - 1 else min(m.hound + .3, m.z[-1] - .3) if y.i < len(m.z) else m.z[-1] - .4
            z = max(z, y.z + .8) if y.z + .8 < m.z[-1] else m.z[-1] - .1
            h = m.at(z)
            for e, p in zip((1, -1), arms):
                A.append(p), B.append(h + (0, e * m.rad(z), 0))
                if y.i == 0:
                    A.append(p + (.05, -e * .5, 0)), B.append(h + (.1, e * m.rad(z), -.2))
        if braces and y.half > 2.2:
            for e, p in zip((1, -1), arms):
                if key in lead:
                    q = np.asarray(lead[key], float) * (1, e, 1)
                elif k + 1 < len(order) and not (k > 0 and y.i == 0):
                    n = order[k + 1]
                    z = min(y.z * (.93 if y.i else .8), (n.lvl[min(y.i, len(n.lvl) - 1)] if n.lvl else n.hound))
                    q = n.at(z) + (n.rad(z), e * n.rad(z), 0)
                elif k == 0 or y.i == 0 and k < len(order) - 1:
                    x = s.xa + .06 * s.L
                    q = s.H(x, float(s.top(x)) + .05) * (1, e, 1)
                elif k == len(order) - 1 and k > 0:             # the last mast's braces lead forward
                    n = order[k - 1]
                    z = min(y.z * .97, n.lvl[min(y.i, len(n.lvl) - 1)] if n.lvl else n.hound)
                    q = n.at(z) + (-n.rad(z), e * n.rad(z), 0)
                d = unit(q - p)
                C.append(block(p + d * 1.0, .24, d))
                A.append(p), B.append(p + d * .9)
                A += [p + d * 1.1, p + d * 1.1 + (0, 0, .07)]
                B += [q, q + (0, 0, -.45)]
        sail = s.sails.get(key)
        if sheets and sail is not None:
            for e, p in ((1, sail.a), (-1, sail.b)):
                lo = s.yards.get(y.mast + str(y.i - 1))
                if lo is not None and isinstance(lo, Yard):
                    A.append(p), B.append(lo.arm(np.array(e * .955)))
                    A.append(lo.arm(np.array(e * .9), -.1)), B.append(lo.arm(np.array(e * .06), -.12, -.1))
                else:
                    C.append(block(p + (0, 0, -.12), .3))
                    for dx, o in ((-.22 * s.L, 0), (.13 * s.L, 0)):
                        x = float(np.clip(p[0] + dx * (1.0 if y.mast != order[0] else .8), s.xa + 1, s.xf - .4))
                        q = s.H(x, float(s.top(x)) + .02)
                        A.append(p), B.append(q * (1, e, 1))
                A.append(p + (-.12, 0, .1)), B.append(y.arm(np.array(e * .28), -y.r - .05, -.1))   # clew line
    for m in order:                                             # halyards and falls down to the deck
        for i in range(falls):
            for e in (1, -1):
                z = (m.lvl + [m.hound])[min(i, len(m.lvl))]
                x = m.x - .5 - .55 * i
                y = max(float(s.H(x, m.foot)[1]) - s.thick - .12, .3)
                A.append(m.at(z) + (-.05, e * m.rad(z), 0)), B.append(np.array([x, e * y, s.z(x, min(m.foot + .85, float(s.top(x))))]))
    s.add([ropes(A, B, r, HEMP, 3)] + C, "rigging")


# ---------------------------------------------------------------- fittings
def coil(r=.28, n=4, d=.035, mt=None):
    """coil of rope lying at z = 0"""
    return join([tube([(k * math.cos(e), k * math.sin(e), d + z) for e in np.arange(9) * 2 * np.pi / 9], d, 4, mt or HEMP, closed=True) for k, z in [(r, 0), (r * .72, 0), (r * .98, d * 1.6), (r * .78, d * 1.7), (r * .88, d * 3.1)][:n]])


def wheel(r=.75, double=True, mt="mahogany", spokes=10):
    """steering wheel with drum and stands, axle along X, standing on z = 0"""
    mt = tim(mt)
    z = r + .3
    it = [cyl(.17, 1.0 if double else .6, 12, mt, "x").move(-.5 if double else -.3, 0, z)]
    for x in (-.62, .62) if double else (.42,):
        it.append(tube([(x, r * .72 * math.cos(e), z + r * .72 * math.sin(e)) for e in np.arange(20) * np.pi / 10], .045, 6, mt, closed=True))
        e = np.arange(spokes) * 2 * np.pi / spokes
        c, d = np.c_[np.full(spokes, x), 0 * e, 0 * e + z], np.c_[0 * e, np.cos(e), np.sin(e)]
        it += [ropes(c, c + d * r * .8, .024, mt, 5), ropes(c + d * r * .8, c + d * r, .034, mt, 5), cyl(.12, .1, 10, "brass", "x").move(x - .05, 0, z)]
    it += [brick(.12, .3, z + .1, mt, center=False).move(x - .06, -.15, 0) for x in ((-.42, .3) if double else (-.36, .16))]
    return join(it)


def binnacle(mt="mahogany"):
    """compass cupboard, looking aft (-X)"""
    mt = tim(mt)
    it = [brick(.55, 1.3, 1.05, mt).move(0, 0, .55), brick(.68, 1.45, .08, mt).move(0, 0, 1.1)]
    it += [box(.02, .3, .34, pane("#d8b878", warm=.3)).move(-.285, y, .74) for y in (-.4, 0, .4)] + [box(.02, .42, .3, timber("#5a3018")).move(-.285, y, .28) for y in (-.3, .3)]
    return join(it + [lathe([(.14, 0), (.12, .1), (.05, .2), (.05, .3), (.08, .3), (.02, .38)], 10, "brass").move(0, 0, 1.14)])


def capstan(r=.62, h=1.15, bars=0, mt="#8a5a34"):
    """capstan on z = 0; bars: number of bars put in"""
    m = tim(mt)
    it = [lathe([(r * .95, 0), (r * .95, .1), (r * .5, .14), (r * .42, h * .5), (r * .5, h * .72), (r * .98, h * .74), (r, h * .78), (r, h * .95), (r * .94, h), (0, h * 1.02)], 16, m)]
    for e in np.arange(6) * np.pi / 3:
        it.append(brick(r * .3, .11, h * .58, m).move(r * .52, 0, h * .43).rot("z", math.degrees(e)))
    for e in np.arange(12) * np.pi / 6:
        it.append(box(.02, .1, .09, DARK).move(r * .995, 0, h * .865).rot("z", math.degrees(e)))
    it += [spar([(r * .7, 0, h * .865), (r * 4.2, 0, h * .865)], [.05, .035], "pine", 6).rot("z", 360 / bars * i) for i in range(bars)]
    return join(it)


def belfry(h=2.2, w=1.1, mt="#8a5a34", trim=None):
    """ship's bell under its little roof, on z = 0, seen from fore and aft"""
    m, tr = tim(mt), trim or GILT
    it = [bar([(0, y, 0), (0, y, h * .74)], .16, .16, m) for y in (-w / 2, w / 2)]
    a = np.linspace(-1, 1, 9)
    P = np.c_[0 * a, a * w * .72, h * (.98 - .22 * a ** 2 * (1.2 - .2 * a ** 2))]
    it += [bar(P, .62, .08, m), bar([(0, -w * .55, h * .73), (0, w * .55, h * .73)], .14, .14, m)]
    it += [lathe([(.24, 0), (.2, .05), (.15, .16), (.13, .28), (.08, .34), (0, .36)], 14, "brass").move(0, 0, h * .73 - .46), ball(.06, tr, 8).move(0, 0, h + .02)]
    return join(it)


def skylight(l=1.8, w=1.2, h=.75, mt="#7a4a2a"):
    m = tim(mt)
    g = pane("#26333a")
    it = [brick(l, w, h * .5, m).move(0, 0, h * .25)]
    for e in (-1, 1):
        F = lambda a, b, d, e=e: np.stack([l * (np.asarray(a) - .5), e * w * .5 * (1 - np.asarray(b)) + e * np.asarray(d) * .7, h * .5 + h * .45 * np.asarray(b) + np.asarray(d) * .7], -1)
        it.append(window(F, 5, 1, m, depth=.02))
    it += [Part([(x, -w / 2, h * .5), (x, w / 2, h * .5), (x, 0, h * .95)], [(0, 1, 2) if x > 0 else (2, 1, 0)], mat=m, smooth=False) for x in (-l / 2, l / 2)]
    return join(it + [bar([(-l * .53, 0, h * .97), (l * .53, 0, h * .97)], .12, .08, m)])


def stairs(h=1.8, run=1.3, w=.9, mt="#8a6540", rail=True):
    """ladder rising from the origin to +X"""
    m = tim(mt)
    n = max(3, int(h / .24))
    it = [bar([(0, y, 0), (run, y, h)], .06, .2, m) for y in (-w / 2, w / 2)] + [brick(.24, w, .05, m).move(run * (i + .5) / n, 0, h * (i + .5) / n) for i in range(n)]
    if rail:
        it += [ropes([(0, y, 0), (run, y, h)], [(0, y, .95), (run, y, h + .95)], .025, IRON, 5) + line((0, y, .95), (run, y, h + .95), .025, HEMP, .08, 5) for y in (-w / 2, w / 2)]
    return join(it)


def boat(L=8.0, B=2.3, D=1.0, mt="#d8d0bc", inside="#8a6540", rail="#3a2a1c", oars=True, thwarts=5, transom=.5):
    """open ship's boat, keel at z = 0, bow to +X"""
    mt, inside, rail = [tim(m, planks, w=.16) for m in (mt, inside, rail)]
    t = np.array([0, .12, .26, .4, .54, .66, .77, .86, .93, .975, 1])
    b = B / 2 * np.where(t < .5, transom + (1 - transom) * np.sin(np.pi * np.clip(t, 0, .5)) ** .8, np.clip(1 - ((t - .5) / .5) ** 2.6, 0, 1) ** .8) + .02
    zk, zs = D * .5 * np.clip((t - .72) / .28, 0, 1) ** 2.2, D * (1 + .7 * (t - .42) ** 2)
    x = L * (t - .5) + .1 * L * 0
    a = np.array([0, .22, .42, .6, .8, 1])

    def S(i, e, d):
        y = np.maximum(b - d, .0)[:, None] * (np.sin(a * np.pi / 2) ** .75)[None] * e
        z = zk[:, None] + d + (zs - zk - d * (i > 0))[:, None] * (1 - np.cos(a * np.pi / 2)) ** .9
        return np.stack([np.repeat(x[:, None], 6, 1) + (.06 * L * (a ** 1.5)[None] - .03 * L) * np.clip((t[:, None] - .7) / .3, 0, 1), y, z], -1)
    it = [skin(S(0, e, 0), mt, flip=e > 0) for e in (1, -1)] + [skin(S(1, e, .05), inside, flip=e < 0) for e in (1, -1)]
    for e in (1, -1):
        it.append(bar((S(0, e, 0)[:, -1] + S(1, e, .05)[:, -1]) / 2 + (0, 0, .02), .13, .08, rail))
        it.append(bar(S(0, e, -.02)[:, -2], .05, .09, rail, cut=0))
    it.append(bar(np.c_[x, 0 * x, zk - .04], .09, .14, rail))
    e = S(0, 1, 0)[0]
    it.append(Part(np.concatenate([e, e[::-1] * (1, -1, 1)]), [tuple(range(12))[::-1]], mat=mt, smooth=False))
    e = S(1, 1, .05)[0] + (.05, 0, 0)
    it.append(Part(np.concatenate([e, e[::-1] * (1, -1, 1)]), [tuple(range(12))], mat=inside, smooth=False))
    for f in np.linspace(.16, .78, thwarts):
        w = np.interp(f, t, b) * .93
        it.append(brick(.26, 2 * w, .05, inside).move(L * (f - .5), 0, np.interp(f, t, zs) - D * .28))
    if oars:
        for k in range(4):
            y = (k - 1.5) * .15
            it.append(spar([(-L * .4, y, D * .9), (L * .16, y * .8, D * .93)], [.035, .03], "pine", 5) + box(L * .1, .03, .15, "pine").move(L * .2, y * .8, D * .93))
    return join(it)


@method
def _pinrail(s, x0, x1, h=.85, gap=.32, mt="#6a4a2a", coils=True):
    """rail with belaying pins and hanging coils inside the bulwark, both sides, h above the deck"""
    mt = tim(mt)
    X = np.linspace(x0, x1, max(2, int((x1 - x0) / 1.2) + 1))
    o = np.array([s.deckz(x) for x in X])
    P = np.array([s.H(x, s.oz(x, z + h)) - (0, s.thick + .12, 0) for x, z in zip(X, o)])
    q = np.arange(x0 + gap / 2, x1, gap)
    C = np.stack([np.interp(q, P[:, 0], P[:, k]) for k in range(3)], 1)
    it = [bar(P, .2, .07, mt), ropes(C - (0, 0, .2), C + (0, 0, .17), .022, "wood #8a5c34", 4)]
    if coils:
        a = np.arange(7) * 2 * np.pi / 7
        it += [tube(c + np.c_[.12 * np.cos(a), np.full(7, -.09), -.2 + .2 * np.sin(a)], .035, 3, HEMP, closed=True) for c in C[1::2]]
    s.add(both(join(it)), "fittings")


@method
def _stanchions(s, x0, x1, gap=1.1, w=.14, mt=None, h=None):
    """timbers inside the bulwark from the deck to the rail, both sides (h: only so high)"""
    mt = (tim(mt)) if mt else s.inside
    it = []
    for x in np.arange(x0, x1 + .01, gap):
        if any(abs(x - p) < q["w"] / 2 + w * .7 for q in s.ports for p in q["x"]):
            continue
        a = s.oz(x, s.deckz(x))
        b = float(s.top(x)) if h is None else a + h
        P = s.H(np.full(3, x), np.linspace(a, b - .02, 3))
        it.append(bar(P - (0, s.thick + w * .35, 0), w, w, mt, up=(0, 1, 0), cut=0, caps=False))
    s.add(both(join(it)))


@method
def _arcade(s, x0, x1, o, h=.9, gap=.42, mt="#c9a66a", back=None, sides=True):
    """row of little arches on the side between two mouldings (castles of 1450-1650); o, h: height and size; back: colour behind it. Also usable across the stern with sides=False: x0, x1 are then t from -1 to 1"""
    mt = tim(mt, streak=.1)
    f = (lambda x, z, d: s.H(x, z, d)) if sides else (lambda x, z, d: s.T(x, z, d))
    g = gap if sides else gap / float(s.H(s.xa, o)[1])
    n = max(1, int(round((x1 - x0) / g)))
    e = np.linspace(x0, x1, n + 1)
    a = np.linspace(0, np.pi, 6)
    it = [bar(f(np.full(3, x), np.linspace(o, o + h * .62, 3), .03), .07, .06, mt, up=(0, 1, 0) if sides else (-1, 0, 0), cut=0, caps=False) for x in e]
    it += [bar(f((p + q) / 2 - np.cos(a) * (q - p) / 2, o + h * .62 + np.sin(a) * min(gap / 2, h * .33), .03), .055, .06, mt, up=(0, 1, 0) if sides else (-1, 0, 0), cut=0, caps=False) for p, q in zip(e, e[1:])]
    x = np.linspace(x0, x1, max(3, int(abs(x1 - x0) / (1.2 if sides else .15))))
    it += [bar(f(x, np.full(len(x), z), .05), .1, .09, mt) for z in (o - .02, o + h + .02)]
    if back:
        q = np.stack([f(x, np.full(len(x), z), .012) for z in (o, o + h)])
        it.append(skin(q, tim(back), flip=True))
    q = join(it)
    s.add(both(q) if sides else q)
    return s


@method
def _pavises(s, x0, x1, pics, h=.95, w=.55, up=.12, gap=.62):
    """row of painted shields on the rail, both sides; pics: materials or colours used in turn; up: how far they stand over the rail"""
    pics = [tim(c, streak=.1) for c in pics]
    v = np.linspace(0, 1, 6)
    k = np.array([1, 1.0, .97, .85, .56, .06])
    for i, x in enumerate(np.arange(x0, x1, gap)):
        P = np.stack([np.stack([k * w / 2 * e, .06 * (1 - abs(e)) + 0 * v, up + (v * -h)], -1) for e in (-1, -.5, 0, .5, 1)], 1)
        q = skin(P, pics[i % len(pics)], np.stack([P[..., 0] / w + .5, 1 + (P[..., 2] - up) / h], -1))
        q = (q + q.move(0, -.05, 0).flip()).xf(s.side(x, float(s.top(x)), .05))
        s.add(both(q))


def lombard(L=1.9, mt="castiron #2a2725 scale=3", wood="#6a4a2c"):
    """hooped wrought-iron gun of 1450-1550 on its wooden bed with two wheels, muzzle to +X, on z = 0"""
    m = timber(wood)
    r = L * .062
    pr = [(0, 0), (r * .75, 0), (r * .75, L * .3), (r * 1.3, L * .3)]
    for z in np.linspace(.32, .96, 9):
        pr += [(r * 1.3, z * L), (r * 1.55, z * L + .005), (r * 1.55, z * L + .045), (r * 1.3, z * L + .05)]
    pr += [(r * 1.3, L), (r * .7, L), (r * .6, L * .8)]
    g = lathe(pr, 10, mt, "x").move(0, 0, .52)
    it = [g, brick(L * 1.05, r * 3.6, r * 2.2, m).move(L * .4, 0, .52 - r * 1.7), brick(.14, r * 3.6, .34, m).move(-L * .06, 0, .6)]
    it += [bar([(x, -r * 2, .52), (x, -r * 1.5, .52 + r * 1.45), (x, r * 1.5, .52 + r * 1.45), (x, r * 2, .52)], .05, .03, HEMP, up=(1, 0, 0), cut=0) for x in (L * .2, L * .5, L * .72)]
    return join(it + [cyl(.2, .08, 12, m, "y").move(L * .55, y, .2) for y in (-r * 2.7 - .04, r * 2.7 - .04)] + [brick(.1, r * 5.4, .1, m).move(L * .55, 0, .2)])


def windlass(w=2.4, mt="#7a5230"):
    """horizontal windlass across the ship on z = 0"""
    m = tim(mt)
    it = [plate([(-.3, 0), (.34, 0), (.24, .5), (.1, .95), (-.14, .95), (-.2, .5)], .16, m).move(0, y, 0) for y in (-w * .36, w * .36)]
    for a, b in ((-w / 2, -w * .4), (-w * .34, -.12), (.12, w * .34), (w * .4, w / 2)):
        it.append(lathe([(.16, a), (.2, a + .04), (.17, (a + b) / 2), (.2, b - .04), (.16, b)], 8, m, "y").flat().move(0, 0, .62))
    it += [cyl(.09, w, 8, IRON, "y").move(0, -w / 2, .62), brick(.2, .2, 1.25, m, center=False).move(.32, 0, 0), brick(.1, .5, .1, m).move(.32, 0, 1.1)]
    return join(it + [spar([(0, y, .62), (-.55, y, 1.35)], [.035, .03], "pine", 5) for y in (-w * .2, w * .22)])


def companion(l=1.6, w=1.1, h=1.1, mt="#7a4a2a"):
    """hood over a stair down, doors to -X, on z = 0"""
    m = planks(mt, w=.2)
    e = [(-l / 2, 0), (l / 2, 0), (l / 2, h * .82), (-l / 2, h)]
    it = [plate(e, .06, m).move(0, y, 0) for y in (-w / 2, w / 2)] + [bar([(l / 2, 0, 0), (l / 2, 0, h * .82)], .06, w, m, up=(0, 1, 0))]
    a = np.linspace(-1, 1, 5)
    P = np.c_[0 * a, a * w * .58, .07 - .07 * a ** 2]
    it.append(skin(np.stack([P + (-l * .55, 0, h), P + (l * .55, 0, h * .82)]), m) + skin(np.stack([P + (-l * .55, 0, h - .05), P + (l * .55, 0, h * .82 - .05)]), m, flip=True))
    return join(it + [brick(.05, w * .46, h * .9, m).move(-l / 2 - .01, y, h * .47) for y in (-w * .24, w * .24)] + [box(.02, w * .4, h * .34, DARK).move(-l / 2 - .035, w * .24 * e, h * .68) for e in (-1, 1)])


def barrel(h=.85, r=.3, mt="#8a6238"):
    """cask standing on z = 0"""
    m = planks(mt, w=.11, streak=0)
    p = lathe([(0, h * .97), (r * .8, h * .97), (r * .84, h), (r * .95, h * .75), (r, h / 2), (r * .95, h * .25), (r * .84, 0)], 12, m)
    return p + join([lathe([(k * r, z * h - .025), (k * r + .012, z * h - .02), (k * r + .012, z * h + .02), (k * r, z * h + .025)], 12, IRON) for z, k in ((.1, .885), (.3, .965), (.7, .965), (.9, .885))])


def bitts(w=1.0, h=.9, mt="#6a4a2a", pins=True):
    """two posts with a cross beam (at the foot of a mast, for the anchor cable) on z = 0, across the ship"""
    m = tim(mt)
    it = [brick(.2, .2, h, m, center=False).move(-.1, y, 0) for y in (-w / 2, w / 2)] + [brick(.16, w * 1.5, .16, m).move(.12, 0, h * .68)]
    y = np.linspace(-w * .66, w * .66, 6)
    return join(it + ([ropes(np.c_[0 * y + .12, y, 0 * y + h * .45], np.c_[0 * y + .12, y, 0 * y + h * .95], .022, "wood #8a5c34", 4)] if pins else []))


def swivel(L=1.0, mt="brass #8a6a34"):
    """small gun in its fork: the fork's pivot at the origin, the muzzle to +X"""
    c = L / 24
    it = [gun(c, 20, mt, seg=8, rings=False).move(-8 * c, 0, .16), spar([(-8.6 * c, 0, .16), (-17 * c, 0, .1)], [.018, .014], IRON, 5)]
    return join(it + [tube([(0, 0, -.12), (0, 0, .03)], .025, 6, IRON), tube([(0, -2.2 * c, .19), (0, -2.0 * c, .05), (0, 0, .03), (0, 2.0 * c, .05), (0, 2.2 * c, .19)], .014, 5, IRON)])


def tiller(L=2.2, mt="#8a5a34", tip=None):
    """tiller from the rudder head at the origin to +X, with a carved end"""
    p = spar([(0, 0, 0), (L * .5, 0, .1), (L, 0, .28)], [.09, .07, .045], wood(mt), 8)
    return p + ball(.075, tip or GILT, 8).move(L, 0, .29)


def davits(w, out=1.2, h=1.6, mt=None):
    """two curved iron arms for a boat, standing on z = 0 at y = +-w/2, reaching out to -X"""
    P = path([(0, 0, 0), (0, 0, h * .7), (-out * .3, 0, h * .97), (-out, 0, h)], 9)
    a = tube(P, .05, 6, mt or IRON) + ropes([(-out, -.05, h), (-out, .05, h)], [(-out, -.05, h * .45), (-out, .05, h * .45)], .015, HEMP, 3) + block((-out, 0, h - .12), .22) + block((-out, 0, h * .5), .22)
    return join([a.move(0, y, 0) for y in (-w / 2, w / 2)])


@method
def _hammocks(s, x0, x1, h=.42, w=.4, mt="#cfc8b6", o=None, gap=1.3):
    """rolled hammocks under canvas in the nettings along the rail, both sides"""
    X = np.linspace(x0, x1, max(3, int((x1 - x0) / .65 / s.u)))
    P = s.H(X, s.top(X) if o is None else o)
    P[:, 1] -= s.thick / 2
    P[:, 2] += h / 2 + .08
    m = canvas(mt, w=.45, glow=0, stain=.5)
    k = 1 + .07 * np.sin(np.arange(len(X)) * 2.4) * np.cos(np.arange(len(X)) * 1.1)
    a = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    o2 = np.c_[np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6 * w / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .7 * h / 2]
    it = [sweep(P, o2, m, up=(0, 0, 1), scale=np.c_[k, k])]
    Q = np.arange(x0, x1, gap)
    R = s.H(Q, s.top(Q) if o is None else o)
    for e in (.02, s.thick + .0):
        it.append(ropes(R - np.c_[0 * Q, 0 * Q + e, 0 * Q], R - np.c_[0 * Q, 0 * Q + e, 0 * Q - h - .12], .025, IRON, 4))
    s.add(both(join(it)), "fittings")


@method
def _guns(s, xs, o, g=None, cal=.09, length=20, reach=.9, mt="#8c2a20", h=.6):
    """guns on their carriages on the open deck at height o, one pair at every X"""
    c = carriage(g or gun(cal, length, rings=False, seg=9), cal, length, mt, h)
    s.gunx = getattr(s, "gunx", []) + [float(x) for x in xs]
    for x in xs:
        p = s.floor(x, o)
        y = float(s.H(x, o)[1]) + reach - float(c.v[:, 0].max())
        y, z = max(y, .3), s.z(x, o) + .03
        for sd in (1, -1):
            b = s.gunbone(x, sd)
            s.add(c.rot("z", 90).move(p[0], y, z).scale((1, sd, 1)), "guns", b)
            if b:
                s.place.setdefault(b, (p[0], y * sd, z + h))
        w = float(s.H(x, o + h * .8)[1]) - s.thick - .03       # breeching rope from the side round the breech, and the tackles
        r = s.least(.02, .018)
        b = tube([(p[0] + a, q, z + e) for a, q, e in ((-.62, w, h * .8), (-.42, y + .2, h * .62), (0, y - 2.2 * cal, h), (.42, y + .2, h * .62), (.62, w, h * .8))], r, 4, HEMP, caps=False)
        s.add(both(b + ropes([(p[0] + a * .55, w, z + h * .6) for a in (-1, 1)], [(p[0] + a * .24, y + .25, z + h * .45) for a in (-1, 1)], r * .8, HEMP, 3)), "guns")


# ---------------------------------------------------------------- flags
def art(name, ratio, ops, h=360):
    """draws a flag once into tools/u3d/art/sail_<name>.png and returns its material. x runs from the hoist (0) to the fly (ratio), y from 0 (bottom) to 1. ops, painted one over the other:
    ("fill", c) ("stripes", [colours from the top], n or None, "h"|"v") ("rect", c, x0, y0, x1, y1) ("cross", c, width, x, y) ("saltire", c, width) ("disc", c, x, y, r) ("star", c, x, y, r, points, inner, turn) ("poly", c, [(x, y)..]) ("on", x0, y0, x1, y1, ops) = ops in a corner"""
    f = os.path.join(ROOT, "tools", "u3d", "art", "sail_%s.png" % name)
    if not os.path.exists(f):
        k = 2
        H, W = h * k, int(round(h * k * ratio))
        im = np.zeros((H, W, 3))
        im[:] = 1
        X, Y = np.meshgrid((np.arange(W) + .5) / W * ratio, 1 - (np.arange(H) + .5) / H)
        _draw(im, X, Y, ratio, ops)
        im = im[:H // k * k, :W // k * k].reshape(H // k, k, W // k, k, 3).mean((1, 3))
        _png(f, (im * 255 + .5).astype(np.uint8))
    return flagcloth("#ffffff", file="sail_%s.png" % name)


def _inside(P, X, Y):
    P = np.asarray(P, float)
    r = np.zeros(X.shape, bool)
    for (a, b), (c, d) in zip(P, np.roll(P, -1, 0)):
        if b != d:
            r ^= ((b > Y) != (d > Y)) & (X < (c - a) * (Y - b) / (d - b) + a)
    return r


def _srgb(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def _draw(im, X, Y, W, ops):
    for op in ops:
        k, a = op[0], op[1:]
        if k == "on":
            x0, y0, x1, y1, sub = a
            m = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
            i, j = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
            sl = (slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1))
            _draw(im[sl], (X[sl] - x0) / (y1 - y0), (Y[sl] - y0) / (y1 - y0), (x1 - x0) / (y1 - y0), sub)
            continue
        if k == "stripes":
            c, n = a[0], (a[1] if len(a) > 1 and a[1] else len(a[0]))
            i = np.clip(((X / W) if len(a) > 2 and a[2] == "v" else 1 - Y) * n, 0, n - 1e-6).astype(int)
            im[:] = np.array([_srgb(q) for q in c])[i % len(c)]
            continue
        if k == "fill":
            m = np.ones(X.shape, bool)
        elif k == "rect":
            m = (X >= a[1]) & (Y >= a[2]) & (X < a[3]) & (Y < a[4])
        elif k == "cross":
            cx, cy = (a[2] if len(a) > 2 else W / 2), (a[3] if len(a) > 3 else .5)
            m = (np.abs(X - cx) < a[1] / 2) | (np.abs(Y - cy) < a[1] / 2)
        elif k == "saltire":
            L = math.hypot(W, 1)
            m = (np.abs(X - Y * W) / L < a[1] / 2) | (np.abs(X - (1 - Y) * W) / L < a[1] / 2)
        elif k == "patrick":                                    # the red saltire of the Union Jack, set off to one side
            L = math.hypot(W, 1)
            d1, d2 = (Y * W - X) / L, (Y * W - (W - X)) / L
            g = np.where(X < W / 2, -1, 1)
            m = ((d1 * g > 0) & (d1 * g < a[1]) & ((X < W / 2) == (Y < .5))) | ((d2 * g > 0) & (d2 * g < a[1]) & ((X < W / 2) == (Y > .5)))
        elif k == "disc":
            m = np.hypot(X - a[1], Y - a[2]) < a[3]
        elif k == "star":
            n, q, u = (list(a[4:]) + [5, .382, 0][len(a) - 4:])[:3]
            e = np.arange(2 * n) * np.pi / n + np.pi / 2 + math.radians(u)
            r = np.where(np.arange(2 * n) % 2, a[3] * q, a[3])
            m = _inside(np.c_[a[1] + r * np.cos(e), a[2] + r * np.sin(e)], X, Y)
        elif k == "poly":
            m = _inside(a[1], X, Y)
        im[m] = _srgb(a[0])


def _png(f, a):
    import struct, zlib
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], 1).tobytes()
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    tmp = f + ".%d" % os.getpid()
    open(tmp, "wb").write(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw, 9)) + c(b"IEND", b""))
    os.replace(tmp, f)


@_own
def flagcloth(nm, c, file="", glow=.35, dirt=.2):
    n = mat.Net(nm)
    q = n.t.nodes.new("ShaderNodeTexImage")
    q.image, q.extension = bpy.data.images.load(os.path.join(ROOT, "tools", "u3d", "art", file), check_existing=True), "EXTEND"
    n.t.links.new(n.uv(1.0), q.inputs[0])
    a = n.noise(.6, 5, .65)
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .42, .7), dirt), q.outputs[0], (.09, .075, .055))
    m = n.finish(col, .85, 0, n.bump(n.noise(1.6, 4, .6), .25, .08), Sheen_Weight=.2, Specular_IOR_Level=.2)
    t = n.t.nodes.new("ShaderNodeBsdfTranslucent")
    n.set(t.inputs[0], col)
    x = n.t.nodes.new("ShaderNodeMixShader")
    x.inputs[0].default_value = glow
    n.t.links.new(n.shader.outputs[0], x.inputs[1])
    n.t.links.new(t.outputs[0], x.inputs[2])
    n.t.links.new(x.outputs[0], n.out.inputs[0])
    return m


R_, W_, B_ = "#a81c22", "#e8e4d8", "#1c2c5c"
JACK = [("fill", B_), ("saltire", W_, .2), ("patrick", R_, .0667), ("cross", W_, 1 / 3), ("cross", R_, .2)]
JACK_OLD = [("fill", B_), ("saltire", W_, .2), ("cross", W_, 1 / 3), ("cross", R_, .2)]
_st = lambda n, rows, r: [("star", W_, x, y, r) for x, y in rows]
CASTLE = [(.28, .1), (.72, .1), (.72, .55), (.78, .55), (.78, .78), (.68, .78), (.68, .68), (.62, .68), (.62, .9), (.56, .9), (.56, .8), (.53, .8), (.53, .95), (.47, .95), (.47, .8), (.44, .8), (.44, .9), (.38, .9), (.38, .68), (.32, .68), (.32, .78), (.22, .78), (.22, .55), (.28, .55)]
LION = [(.2, .12), (.34, .12), (.36, .3), (.46, .4), (.5, .2), (.46, .12), (.62, .12), (.64, .36), (.6, .52), (.7, .56), (.82, .5), (.84, .58), (.72, .66), (.8, .7), (.84, .8), (.74, .92), (.6, .92), (.5, .8), (.42, .66), (.3, .5), (.24, .56), (.28, .72), (.36, .84), (.3, .92), (.2, .84), (.14, .62), (.18, .44), (.28, .38), (.24, .24)]
FLAGS = dict(                                                   # name: (length : height, drawing)
    jack=(2, JACK), jack_old=(1.6, JACK_OLD), white_ensign=(2, [("fill", W_), ("cross", R_, .14), ("on", 0, .5, 1, 1, JACK)]), red_ensign=(2, [("fill", R_), ("on", 0, .5, 1, 1, JACK)]), red_ensign_old=(1.8, [("fill", R_), ("on", 0, .5, .8, 1, JACK_OLD)]),
    blue_ensign=(2, [("fill", B_), ("on", 0, .5, 1, 1, JACK)]), france=(1.5, [("stripes", ["#22356e", W_, R_], None, "v")]), france_white=(1.5, [("fill", W_)]),
    usa15=(1.6, [("stripes", [R_, W_], 15), ("rect", B_, 0, 7 / 15, .68, 1)] + _st(15, [(.08 + .13 * i + .065 * (j % 2), .55 + .095 * j) for j in range(5) for i in range(5 if j % 2 == 0 else 4)][:23][::1], .036)),
    usa13=(1.6, [("stripes", [R_, W_], 13), ("rect", B_, 0, 6 / 13, .7, 1)] + _st(13, [(.35 + .19 * math.cos(a), .73 + .19 * math.sin(a)) for a in np.arange(13) * 2 * np.pi / 13], .04)),
    netherlands=(1.5, [("stripes", [R_, W_, "#24408a"])]), prince=(1.5, [("stripes", ["#c8641c", W_, "#24408a"])]), england=(1.6, [("fill", W_), ("cross", R_, .2)]), burgundy=(1.5, [("fill", W_), ("saltire", R_, .12)]),
    spain=(1.5, [("fill", "#c8a02a"), ("rect", R_, 0, 0, 9, .25), ("rect", R_, 0, .75, 9, 1)]), portugal=(1.5, [("fill", W_), ("cross", R_, .16)]), denmark=(1.35, [("fill", R_), ("cross", W_, .16, .5)]), sweden=(1.6, [("fill", "#24508a"), ("cross", "#d8b030", .2, .55)]),
    russia=(1.5, [("fill", W_), ("saltire", "#24407a", .14)]), prussia=(1.6, [("fill", W_), ("cross", "#1a1a1a", .07, .62)]), ottoman=(1.5, [("fill", R_), ("disc", W_, .62, .5, .25), ("disc", R_, .69, .5, .2), ("star", W_, .93, .5, .13, 5, .382, 90)]),
    austria=(1.5, [("stripes", [R_, W_, R_])]), genoa=(1.5, [("fill", W_), ("cross", R_, .2)]), venice=(1.6, [("fill", "#8a1c20")]), brazil=(1.5, [("fill", "#2a6a3a"), ("poly", "#d8b030", [(.08, .5), (.75, .93), (1.42, .5), (.75, .07)]), ("disc", B_, .75, .5, .2)]),
    castile=(1.25, [("on", 0, 0, 1.25, 1, [("rect", W_, 0, 0, 2, 1), ("rect", R_, 0, .5, .625, 1), ("rect", R_, .625, 0, 2, .5)]), ("on", .06, .5, .56, 1, [("poly", "#d8a830", CASTLE)]), ("on", .69, 0, 1.19, .5, [("poly", "#d8a830", CASTLE)]), ("on", .69, .5, 1.19, 1, [("poly", "#7a1c4a", LION)]), ("on", .06, 0, .56, .5, [("poly", "#7a1c4a", LION)])]),
    gold=(1.4, [("fill", "#c8a040")]), black=(1.5, [("fill", "#161616")]), red=(1.5, [("fill", R_)]))


def ensign(name):
    """(length : height, material) of a flag from FLAGS"""
    k, ops = FLAGS[name]
    return k, art(name, k, ops)


def _wave(L, h, to=(-1, 0, 0), wave=.1, waves=1.7, droop=.16, nu=26, nv=8, taper=0.0, fork=0.0, phase=0.0):
    """points (nv+1, nu+1, 3) of a flying flag; the upper corner at the mast is the origin"""
    t, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    d = unit(np.asarray(to, float))
    n = np.array([-d[1], d[0], 0])
    k = 1 - taper * t
    y = -h * (.5 + (v - .5) * k)
    y = y - droop * L * t ** 1.7 * (.75 + .5 * v)
    a = wave * L * t ** .8
    s = a * np.sin(2 * np.pi * (waves * t + .13 * v) + phase) + .25 * a * np.sin(2 * np.pi * (2.3 * waves * t - .3 * v) + 1 + phase)
    x = L * t * (1 - 1.6 * wave ** 2 * waves ** 2) * (1 - .25 * droop * t)
    if fork:
        x = x - L * fork * np.clip((t - 1 + fork) / fork, 0, 1) * (1 - np.abs(2 * v - 1))
    return d * x[..., None] + n * s[..., None] + np.array([0, 0, 1.0]) * y[..., None], t, v


@method
def _flag(s, pic, at, h=2.0, to=(-.75, -.66, 0), bones=None, sway=None, staff=0.0, **kw):
    """flag at the point at (its upper corner). pic: a name from FLAGS, or (ratio, material); to: where it flies; bones: "auto" = the flag bones of the rig (they stream aft in the rest pose); sway: a sail bone that lets the fly swing; staff: length of a flagstaff below at"""
    k, m = ensign(pic) if isinstance(pic, str) else pic
    L = h * k
    B = [b for b in ("FlagBase", "FlagA", "FlagB", "FlagC", "FlagD") if b in dict(PrivateerA="FlagBase FlagA FlagB", Caravel="FlagA FlagB FlagC FlagD").get(s.model, "")] if bones == "auto" else []
    if B:
        kw = {**dict(wave=.05, droop=.04), **kw}
        to = (-1, 0, 0)
    P, t, v = _wave(L, h, to, **kw)
    P = P + np.asarray(at, float)
    p = skin(P, m, np.stack([t, 1 - v], -1), flip=True)
    if B:
        n = len(B)
        f = t.ravel() * n
        for i, b in enumerate(B):
            p.w[b] = np.clip(1 - np.abs(np.maximum(f, .5) - .5 - i), 0, 1) if i < n - 1 else np.clip(f - .5 - (i - 1), 0, 1)
            c = P[:, int(i * (P.shape[1] - 1) / n)]
            s.place[b] = tuple(c[len(c) // 2])
    elif sway and sway in [b for q in POOL[s.model].values() for b in q]:
        w = .3 * t.ravel() ** 1.5
        p.w = {sway: w, s.R["body"]: 1 - w}
    s.add(p, "flags")
    if staff:
        a = np.asarray(at, float) + (.05, 0, .12)
        s.add(spar([a - (0, 0, staff), a], [.07, .04], PINE, 8) + ball(.11, GILT, 8).move(*(a + (0, 0, .06))), "spars")
        s.add(ropes([a + (-.08, .05, -.1)], [a + (-.02, .08, -staff)], .012, HEMP, 3), "flags")


def drift(rig_name, body, anim):
    """mean offset of every bone against the hull while an animation runs (in the rest pose's axes)"""
    import civrig, extract, gr2
    from .figure import rig
    sk = rig(rig_name)["skeletons"][0]
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    T, names, par = np.linspace(0, a["Duration"], 24), sk["names"], sk["parent"]
    loc = {n: np.repeat(np.asarray(sk["local"][i], float)[None], len(T), 0) for i, n in enumerate(names)}
    for q in a["TrackGroups"][0]["TransformTracks"]:
        if q["Name"] in loc:
            g = lambda k, n, d, **kw: gr2.sample(civrig.fix(q[k], a["TimeStep"]), T, n, d, **kw)
            M = loc[q["Name"]]
            M[:, :3, :3] = np.array([extract.quat(x / np.linalg.norm(x)) for x in g("OrientationCurve", 4, (0, 0, 0, 1), quat=True)])
            M[:, :3, 3] = g("PositionCurve", 3, (0, 0, 0))
    out = {}
    for i, n in enumerate(names):
        j, M = i, np.eye(4)
        while j >= 0 and names[j] != body:
            M, j = loc[names[j]] @ M, par[j]
        if j >= 0 and i != j:
            out[n] = ((sk["world"][j] @ M)[:, :3, 3] - sk["world"][i][:3, 3]).mean(0)
    return out


def man(coat="#7a1c1c", breeches="#cfc7b2", hat="#1c1a18", kind="sailor", left=(.12, .3, .95), right=(.12, -.3, .95), h=1.72, lean=0.0, skin_="#b98a68", stockings=None):
    """a man of the crew, standing on z = 0 and looking to +X. kind: sailor, officer (long coat, cocked hat), cap (knitted cap, 1500s), marine (cross belts, tall hat); left, right: where the hands are (metres, at 1.72 m)"""
    c = lambda x: "wool %s scale=6" % x
    f = "plain %s rough=.55 scale=5" % skin_
    it = []
    for e in (1, -1):
        g = tube([(.02 * e, .10 * e, .05), (.01, .098 * e, .44), (0, .088 * e, .88)], [.05, .062, .088], 5, c(breeches))
        it += [g.mat(c(stockings or breeches), g.centers()[:, 2] < .4), box(.26, .095, .08, "leather #1a1512").move(.05 + .02 * e, .105 * e, .04)]
        p, q = np.array([0, .165 * e, 1.405]), np.array(left if e > 0 else right, float)
        m = (p + q) / 2
        d = np.linalg.norm(q - p)
        m = m + unit(np.array([-.25, .55 * e, -.6])) * math.sqrt(max(.29 ** 2 - (min(d, .57) / 2) ** 2, 0))
        it += [tube([p, m, q], [.066, .052, .04], 5, c(coat), caps=False), ball(.047, f, 5).move(*q)]
    rows = [(.80, .115, .155), (.95, .115, .15), (1.08, .11, .145), (1.25, .125, .18), (1.38, .115, .195), (1.45, .075, .12), (1.49, .05, .055)]
    a = np.arange(8) * np.pi / 4
    it.append(grid(np.array([np.c_[x * np.cos(a), y * np.sin(a), 0 * a + z] for z, x, y in rows]), wrap=True, mat=c(coat), caps=True))
    if kind in ("officer", "marine"):
        b = np.linspace(.35, 2 * np.pi - .35, 9)
        it.append(grid(np.array([np.c_[x * np.cos(b) - .01, y * np.sin(b), 0 * b + z] for z, x, y in ((.62, .19, .21), (.85, .15, .185), (1.02, .125, .16))]), mat=c(coat)))
    it += [tube([(0, 0, 1.46), (.005, 0, 1.56)], .05, 6, f), ball(1, f, 7, (.098, .078, .122)).move(.012, 0, 1.62), ball(.018, f, 4).move(.112, 0, 1.615), ball(1, "hair #3a2618", 6, (.098, .086, .1)).move(-.018, 0, 1.655)]
    H = "felt %s scale=6" % hat
    if kind == "sailor":
        it.append(lathe([(.17, 0), (.165, .015), (.1, .02), (.092, .1), (.06, .115), (0, .117)], 8, H).move(0, 0, 1.68))
    elif kind == "officer":
        it.append(lathe([(.02, 0), (.12, .0), (.17, .06), (.16, .09), (.1, .04), (.09, .1), (0, .12)], 9, H).scale((.75, 1.25, 1)).move(0, 0, 1.68))
    elif kind == "marine":
        it.append(lathe([(.11, 0), (.1, .02), (.09, .16), (.095, .18), (0, .19)], 9, H).move(0, 0, 1.68))
        it += [tube([(.125, .13 * e, 1.4), (.14, 0, 1.2), (.12, -.12 * e, 1.0)], .022, 4, "leather #d8d2c0") for e in (1, -1)]
    else:
        it.append(ball(1, H, 8, (.105, .09, .09)).move(-.01, 0, 1.69))
    q = join(it).scale(h / 1.72)
    return q.rot("y", lean) if lean else q


@method
def _crew(s, places, seed=1, **kw):
    """men on deck: places = [(X, y, o, turn, options)], turn 0 looks forward, 90 to port; without colours they are mixed"""
    rng = np.random.default_rng(seed)
    co, br = ["#6a1c1c", "#22304e", "#d5cdb8", "#5a4630", "#7d2a22", "#33475e"], ["#cfc7b2", "#b8ad92", "#3b4250", "#8d7a5a"]
    for p in places:
        X, y, o, turn = p[:4]
        op = {**dict(coat=co[rng.integers(len(co))], breeches=br[rng.integers(len(br))], h=rng.uniform(1.64, 1.78)), **kw, **(p[4] if len(p) > 4 else {})}
        s.add(man(**op).rot("z", turn).move(*s.floor(X, o, y, .01)), "crew")


@method
def _lateen(s, key, mast, z, L, angle=42, f=.42, swing=10, clew=None, belly=.09, side=-1, mt=None, d=None, sail=True, luff=0.0, vangs=True, cloth=None, **kw):
    """three-cornered sail on a long slanting yard slung at height z beside the mast. L: length of the yard, f: the part of it before the mast, angle: its slope, swing: degrees to leeward, side: -1 starboard, clew: free corner; luff: metres of a short fore edge (settee sail); mt: wood, cloth: canvas"""
    m = s.masts[mast]
    a, b = math.radians(angle), math.radians(swing)
    u = np.array([-math.cos(a) * math.cos(b), side * math.cos(a) * math.sin(b), math.sin(a)])
    r = (d or .015 * L + .06) / 2
    c = m.at(z) + (0, side * (m.rad(z) + r + .03), 0)
    t = np.linspace(0, 1, 11)
    P = c + u * ((t - f) * L)[:, None] - np.array([0, 0, 1.0]) * (.035 * L * (t - f) ** 2 * 2)[:, None]
    mt = wood(mt or "#8a5c34")
    it = [spar(P, r * np.interp(t, [0, .35, .6, 1], [.6, 1, .9, .35]), mt, 9)]
    it += [tube(P[i] + (P[i + 1] - P[i]) * np.array([[-.08], [.08]]), r * 1.25, 8, HEMP) for i in (3, 4, 5)]
    s.add(it, "spars")
    A, C = P[0] + u * .02 * L, P[-1] - u * .02 * L
    if clew is None:                                            # the foot is about as long as the upper part of the yard is wide
        x = C[0] + .1 * (A[0] - C[0])
        clew = (x, side * .06 * L, max(A[2] - luff + .02 * L, s.deckz(max(x, s.xa + .5)) + 2.2))
    q = np.array(clew, float)
    y = np.array([C, A, m.at(m.z[-1] - .4)])
    g = [ropes([c], [m.at(m.hound)], s.least(.03, .03), HEMP, 4), ropes([A], [A * (1, .3, 0) + (.4, 0, s.deckz(A[0]) + .3)], s.least(.02, .02), HEMP, 3)]
    if vangs:
        x = max(s.xa + .4, C[0] - .5)
        g.append(ropes([C - u * .15 * L] * 2, [s.H(x, float(s.top(x))) * (1, e, 1) for e in (1, -1)], s.least(.016, .018), HEMP, 3))
    s.add(g, "rigging")
    if not sail:
        return None
    lo = A - np.array([0, 0, luff])
    k = Sail(lo, q, C, A, (.12, side, .02), belly, edge=(.6, .38, .05, .1 if luff else 0), curve=(.02 * L, -.015 * L, 0, 0), deep=.5, seed=len(s.sails), fold=.8)
    return s.hang(key, k, **{**dict(cut="leech", mt=cloth), **kw})


@method
def _deckz(s, X):
    """height of the highest deck at X"""
    o = [d[2] for d in s.decks if d[0] - .1 <= X <= d[1] + .1]
    return s.z(X, max(o)) if o else s.z(X, float(s.top(X)) - 1.0)


@method
def _crossed(s, name, x, H, n=3, set_="012", furled="", deck=None, foot=None, wide=1.0, parts=None, rake=0.0, brace=13, booms="01", shrouds=None, channel=(3.6, .7), spread=.1, top="D", d=None, cloth=None, yard_mt=None, widths=None, sail={}, each={}, shroud={}, **kw):
    """a whole square-rigged mast from its height H (truck above the water): poles, n yards, sails, shrouds. x: place in metres; set_: numbers of the yards whose sails are set, furled: rolled up; foot: height of the foot of the course; wide: width of the yards;
    parts: heights of the caps as parts of H; shrouds: how many a side; channel: (o, width); spread: how far aft the shrouds reach as part of L; widths: half lengths of the yards as parts of H; sail, shroud: options for square() and shrouds(), each: {number of the yard: options for that sail}; other options go to mast()"""
    deck = s.deckz(x) if deck is None else deck
    q = parts or {1: (1,), 2: (.6, 1)}.get(n, (.492, .793, 1))
    m = s.mast(name, x, [H * a for a in q], deck, d=d, rake=rake, top=top if len(q) > 1 else None, **{**dict(hound=H * (.925 if n > 2 else .9)), **kw})
    z = [(m.lvl[0] if m.lvl else m.hound) - .013 * H]
    if n == 2:
        z.append(m.hound - .02 * H)
    if n > 2:
        z += [m.lvl[1] - .04 * H, m.hound - .02 * H] + ([(m.hound + H) / 2] if n > 3 else [])
    w = widths or ([.255, .186, .116, .08] if n > 2 else [.27, .17])
    for i in range(n):
        s.yard(name, i, z[i], H * w[i] * wide, brace=brace, booms=str(i) in booms, mt=yard_mt)
        if str(i) in set_:
            s.square(name, i, **{**dict(foot=(foot if foot is not None else deck + .1 * H) if i == 0 else None), **(dict(mt=cloth) if cloth else {}), **sail, **each.get(i, {})})
        elif str(i) in furled:
            s.add(furl(s.yards[name + str(i)], mt=cloth, seed=i), "sails")
    k = shrouds or int(np.clip(round(H / 6), 3, 10))
    s.shrouds(name, x - spread * s.L, x - .15, k, channel[0], channel[1], **{**dict(upper=max(3, k // 2 + 1), gallant=3 if n > 2 else 0, back=min(n, 3) if n > 1 else 0), **shroud})
    return m


@method
def _allstays(s, jibs=("foretop", "jib"), between=(), low=None, double=True, cloth=None, clews={}, **kw):
    """stays for all masts, from each one to the bowsprit or to the mast before it, and the sails on them. Names: fore, foretop, jib, foregallant, foreroyal; main, maintop, maingallant ..; jibs, between: names of the stays that carry a sail; low: foot of the main stay"""
    names = sorted(s.masts, key=lambda k: -s.masts[k].x)
    b, S = getattr(s, "bow", None), s.stayline
    f = lambda m, z: m.at(z) + (m.rad(z), 0, 0)
    big = .012 + .06 * s.masts["main" if "main" in names else names[0]].d
    for k, nm in enumerate(names):
        m = s.masts[nm]
        hi = [(m.lvl[0] if m.lvl else m.hound) + .3] + ([m.lvl[1]] if len(m.lvl) > 1 else [m.hound] if m.lvl else []) + ([m.hound] if len(m.lvl) > 1 else [])
        if k == 0:
            if b is None:
                continue
            jl = float((b.jend - b.end) @ b.u)
            to = [b.at(np.array(b.out * .56), b.d * .4), b.end + b.n * b.d * .4, b.fend]
            if len(hi) < 3 and jl < .5:
                to = [to[0], b.end]
        else:
            p = s.masts[names[k - 1]]
            x = p.x + (.62 * (s.xf - p.x) if k == 1 else .3)
            to = [np.array(low if low is not None and k == 1 else (x, .45 if k == 1 else 0, s.deckz(x) + (.5 if k == 1 else 1.6)), float), f(p, p.lvl[0] - .4 if p.lvl else p.hound * .9), f(p, p.lvl[1] if len(p.lvl) > 1 else p.hound)]
        for i, (h, q) in enumerate(zip(hi, to)):
            S[nm + ("", "top", "gallant")[i]] = s.stay(q, f(m, h), big * (1, .72, .5)[i], heart=i < 2, two=.45 if double and i == 0 and m.d > .5 else 0)
        if k == 0 and jl > 1 and len(hi) > 1:
            S["jib"] = s.stay(b.jat(np.array(b.out + jl * (.55 if len(hi) > 2 else .97))), f(m, hi[1] + .5), big * .55, heart=False)
    if not all(j in S for j in jibs):                           # one-masted and other rigs without a fore topmast
        jibs = tuple(j for j in (names[0], names[0] + "top", "jib") if j in S)
    for i, j in enumerate(list(jibs) + [j for j in between if j in S]):
        a, h = S[j]
        fore = j in jibs
        m = s.masts[names[0] if fore else [n for n in names if j.startswith(n)][0]]
        t0, t1 = kw.get("t0", .07), kw.get("t1", .88)
        p = a + (h - a) * t0
        x = m.x + ((.26 + .04 * i) * (p[0] - m.x) if fore else .9)
        c = clews.get(j) or (x, -.02 * s.L - 1.2, max(p[2] * .72, s.deckz(min(x, s.xf - 1)) + 1.6) if fore else p[2] + .1 * (h[2] - p[2]))
        s.staysail(("jib%d" % jibs.index(j)) if fore else "stay_" + j, a, h, c, t0, t1, **{**(dict(mt=cloth) if cloth else {}), **{k: v for k, v in kw.items() if k not in ("t0", "t1")}})


@method
def _gaffed(s, name, x, H, n=0, rake=5, key="spanker", boom=None, foot=None, gaff=None, low=None, high=None, peak=35, cap=.64, topsail=None, wide=1.0, brace=13, shrouds=4, channel=(1.6, .3), spread=.055, d=None, mt="#a86a30", yard_mt=None, cloth=None, top="cross", sail={}, square={}, shroud={}, **kw):
    """a whole mast with a gaff sail (schooner, cutter, ketch) from its height H (truck above the water). n: square topsails above it; boom or foot: length of the boom, or of the foot of a sail without one; gaff: length, low, high: heights of boom and throat;
    cap: height of the lower mast as part of H; topsail: key of a gaff topsail; sail, square, shroud: options for gaff(), square() and shrouds(); other options go to mast()"""
    deck = s.deckz(x)
    m = s.mast(name, x, (cap * H, H), deck, **{**dict(d=d or .0165 * H, rake=rake, hound=(.875 if n else .8) * H, top=top, topw=.09 * H, mt=mt, mt2=mt, black=mt, bands=None), **kw})
    s.shrouds(name, x - spread * s.L - .02 * H, x - .02 * H, shrouds, *channel, **{**dict(upper=2 if n else 0, gallant=0, back=1, dead=.09, chains=.6 * channel[0], col="#1d1c1c"), **shroud})
    for i in range(n):
        s.yard(name, i, H * (.565, .795, .915)[i], H * (.222, .15, .092)[i] * wide, brace=brace, mt=yard_mt or mt)
        if i:
            s.square(name, i, **{**dict(mt=cloth, reefs=(.84,) if i == 1 else (), belly=.15), **square})
    if gaff != 0:
        s.gaff(key, name, boom, **{**dict(gaff=gaff or .26 * H, low=low or deck + 1.8, high=high or m.lvl[0] - .035 * H, peak=peak, foot=foot, cloth=cloth, mt=mt), **sail})
        if topsail:
            s.gafftop(topsail, name, key, mt=cloth)
    return m


@method
def _latin(s, name, x, H, L=None, z=None, key="lateen", rake=-2, angle=None, f=.42, side=-1, swing=9, tack=2.4, clew=None, shrouds=3, channel=None, spread=.05, d=None, mt="#a86a30", yard_mt=None, cloth=None, sail={}, shroud={}, **kw):
    """a whole mast with a lateen sail (nao, galleon, xebec). L: length of the yard (real ones were as long as the hull), z: height where it crosses the mast, f: part of it before the mast, angle: its slope (default: so that its low end hangs tack metres above the deck), channel: (o, width) or None for chains on the bare side; sail, shroud: options for lateen() and shrouds()"""
    deck = s.deckz(x)
    m = s.mast(name, x, (H,), deck, **{**dict(d=d or .021 * H, rake=rake, hound=.92 * H, top=None, mt=mt, black=mt, bands=None), **kw})
    o, w = channel or (float(s.top(x)) - .25, .05)
    if shrouds:
        s.shrouds(name, x - spread * s.L, x, shrouds, o, w, **{**dict(upper=0, gallant=0, back=0, dead=.09, board=channel is not None, chains=.6, gap=0, plain=True), **shroud})
    z, L = z or .86 * H, L or 1.62 * H
    if angle is None:
        xt = min(x + .7 * f * L, s.xf - 1)
        angle = math.degrees(math.asin(np.clip((z - s.deckz(xt) - tack) / (f * L), .6, .83)))
    s.lateen(key, name, z, L, angle, f, swing, clew, side=side, mt=yard_mt or mt, **{**(dict(cloth=cloth) if cloth else {}), **sail})
    return m


SHIPS = dict(                                                   # masts: name, place as part of L, height as part of H, kind, number of yards, rake
    ship=(("fore", .33, .9, "square", 3, 0), ("main", -.05, 1, "square", 3, 1.5), ("mizzen", -.35, .748, "square", 3, 3)), bark=(("fore", .33, .92, "square", 3, 0), ("main", -.05, 1, "square", 3, 1), ("mizzen", -.35, .72, "gaff", 0, 3)),
    brig=(("fore", .27, .92, "square", 3, 1), ("main", -.13, 1, "square", 3, 3)), brigantine=(("fore", .27, .95, "square", 3, 1), ("main", -.13, 1, "gaff", 0, 4)), schooner=(("fore", .17, .95, "gaff", 0, 4), ("main", -.12, 1, "gaff", 0, 5)),
    topsail=(("fore", .18, 1, "gaff", 3, 6), ("main", -.1, .95, "gaff", 0, 8)), cutter=(("main", .1, 1, "gaff", 0, 3),), ketch=(("main", .12, 1, "gaff", 0, 1), ("mizzen", -.32, .66, "gaff", 0, 2)),
    nao=(("fore", .3, .74, "square", 1, 0), ("main", -.02, 1, "square", 2, 1), ("mizzen", -.36, .7, "lateen", 0, 3)), galleon=(("fore", .3, .86, "square", 2, 0), ("main", -.03, 1, "square", 2, 1), ("mizzen", -.33, .66, "lateen", 0, 3)),
    caravel=(("main", .1, 1, "lateen", 0, 0), ("mizzen", -.33, .74, "lateen", 0, 2)), xebec=(("fore", .3, .88, "lateen", 0, -8), ("main", -.04, 1, "lateen", 0, 0), ("mizzen", -.37, .78, "lateen", 0, 3)))


@method
def _rig(s, kind="ship", H=None, sails="full", yards=3, cloth=None, masts={}, aft="gaff", spanker={}, stays={}, channel=None, **kw):
    """complete rig in one call. kind: ship, bark, brig, brigantine, schooner, topsail (schooner), cutter, ketch, nao, galleon, caravel, xebec; H: height of the main truck above the water (default from the size of the hull);
    sails: full, easy (courses rolled up), topsails, none (all rolled up) or {mast: (set, furled)}; yards: 3 or 4 (royals) on each square mast; masts: {name: options for crossed(), gaffed() or latin()}, also x, H, rake;
    aft: gaff or lateen (before 1750) under the mizzen topsail, None = nothing; spanker: its options; stays: options for allstays(); all other options go to every mast"""
    H = H or 1.715 * (s.L + s.B) / 2
    way = dict(full=("0123", ""), easy=("123", "0"), topsails=("1", "02"), none=("", "0123"))
    rows = SHIPS[kind]
    lat = [r[0] for r in rows if r[3] == "lateen"]
    for j, (name, x, k, form, n, rake) in enumerate(rows):
        mine = masts.get(name, {})
        o = {**dict(x=x * s.L, H=k * H, rake=rake, cloth=cloth), **({} if channel is None else dict(channel=channel)), **kw, **mine}
        if form == "gaff":
            nx = rows[j + 1][1] * s.L if j + 1 < len(rows) else None
            o = {**dict(n=n, key="spanker" if nx is None else "foresail"), **(dict(boom=1.25 * (o["x"] - s.xa)) if nx is None else dict(foot=1.12 * (o["x"] - nx))), **o}
            s.gaffed(name, **o)
        elif form == "lateen":
            s.latin(name, **{**dict(key="lateen" if name == lat[-1] else "lateen_" + name), **o})
        else:
            a, b = sails.get(name, ("0123", "")) if isinstance(sails, dict) else way[sails]
            if name == "mizzen":
                a, b = a.replace("0", ""), b.replace("0", "")
                o = {**dict(booms="", shrouds=max(3, int(H * k / 7)), spread=.065), **o}
            if kind in ("nao", "galleon"):
                big = n > 1 and kind == "nao"                   # one great course and a small topsail over the crow's nest
                o = {**dict(booms="", parts=((.8, 1) if big else (.62, 1)) if n > 1 else (1,), top="tub" if kind == "nao" else "round", widths=(.33, .1) if big else None, each={1: dict(foot=.8 * k * H + .1, width=.17 * k * H, reefs=(), bunt=0)} if big else {}), **o}
            s.crossed(name, **{**dict(n=min(n, yards) if yards < 3 else n + (yards > 3 and n > 2 and name != "mizzen"), set_=a, furled=b, channel=(3.6, .7)), **o})
    if form == "square" and aft:
        m = s.masts[name]
        room = m.x - s.xa
        if aft == "lateen":
            s.lateen("lateen", name, **{**dict(z=m.lvl[0] - .06 * m.z[-1], L=.78 * m.z[-1], cloth=cloth), **spanker})
        else:
            low = max(s.deckz(m.x) + 2.3, float(s.T(0, s.otaff)[2]) + .5 - .07 * room) if hasattr(s, "otaff") else s.deckz(m.x) + 2.3       # the boom clears the taffrail
            s.gaff("spanker", name, **{**dict(boom=room * 1.12, gaff=room * .86, low=low, high=m.lvl[0] - .035 * m.z[-1], cloth=cloth), **spanker})
    if len(lat) < len(rows):
        s.allstays(**{**dict(cloth=cloth, **(dict(jibs=()) if lat else {})), **stays})
    s.running()
    return s


# ---------------------------------------------------------------- figureheads: base at the origin, looking to +X
def _carve(q, h, mt, size=.026, keep=.42):
    p = q.mesh(size, mat=mt)
    return p.decimate(keep).scale(h)


def statue(h=1.9, dress="#d8d0bc", skin_="#c89a78", hair="#4a2e18", male=False, crown=False, hands="chest", gilt=False, sash=None):
    """carved human figure; male: tunic instead of a gown; hands: chest, side or front (holding something); gilt: all gold"""
    P = lambda c: GILT if gilt else c if " " in c else "paint %s under=wood wear=.12 scale=4 rough=.45" % c
    a = Sculpt(sym=True)
    a.line([(-.08, 0, -.02), (-.05, 0, .16), (-.01, 0, .34), (.01, 0, .53)], [.085, .13, .118, .078], k=.04)
    a.ell((.02, .0, .665), (.072, .1, .115), k=.05)
    if not male:
        a.ball((.075, .04, .69), .038, k=.03)
    a.cap((.005, .095, .735), (.02, .15, .61), .037, .03, k=.03)
    a.bump(lambda p: np.where(p[:, 2] < .52, .011 * np.sin(np.arctan2(p[:, 1], p[:, 0] + .05) * 11 + p[:, 2] * 5), .004 * np.sin(p[:, 2] * 60)) * np.clip((.8 - p[:, 2]) * 8, 0, 1))
    b = Sculpt(sym=True)
    b.cap((.02, 0, .75), (.035, 0, .84), .034, .031, k=.02)
    b.ell((.052, 0, .9), (.056, .05, .07), k=.02)
    b.cap((.103, 0, .905), (.112, 0, .888), .008, .011, k=.012)
    b.ell((.075, .0, .855), (.03, .028, .025), k=.02)
    e, d = dict(chest=((.02, .15, .61), (.10, .045, .66)), side=((.02, .15, .61), (.05, .17, .45)), front=((.03, .15, .61), (.17, .07, .62)))[hands]
    b.cap(e, d, .029, .021, k=.02).ball(d, .026, k=.02)
    c = Sculpt(sym=True)
    c.ell((.036, 0, .925), (.062, .058, .062), k=.02).line([(-.02, .02, .92), (-.045, .025, .84), (-.05, .04, .72)] if not male else [(-.01, .02, .9), (-.015, .025, .86), (-.02, .03, .83)], [.035, .032, .015], k=.02)
    c.bump(lambda p: .005 * np.sin(p[:, 2] * 75 + p[:, 1] * 30))
    it = [_carve(a, h, P(dress)), _carve(b, h, P(skin_), .019, .45), _carve(c, h, P(hair), .022, .4)]
    if sash:
        it.append(tube(np.array([(.09, .075, .74), (.105, .0, .66), (.085, -.075, .56)]) * h, .018 * h, 5, P(sash)))
    if crown:
        it.append(lathe([(.05 * h, 0), (.058 * h, .02 * h), (.052 * h, .045 * h)], 12, GILT).move(.04 * h, 0, .965 * h))
    return join(it)


def putto(h=1.1, sash="#24408a", side=1, gilt=False):
    """winged cherub that leans on something at its side (side 1: to its right)"""
    P = lambda c: GILT if gilt else "paint %s under=wood wear=.12 scale=4 rough=.45" % c
    a = Sculpt()
    a.ell((0, 0, .47), (.13, .135, .17), k=.05).ball((.02, 0, .78), .125, k=.03).ball((.115, .035, .75), .035, k=.03).ball((.115, -.035, .75), .035, k=.03).ball((.145, 0, .775), .014, k=.012)
    for e in (1, -1):
        a.line([(.02, .07 * e, .36), (.10, .10 * e, .2), (.02, .09 * e, .03)] if e == side else [(.0, .07 * e, .36), (.02, .1 * e, .18), (-.06, .1 * e, .02)], [.075, .06, .045], k=.04).ell((.05 if e == side else -.03, .09 * e, .01), (.06, .035, .03), k=.02)
        a.line([(0, .12 * e, .6), (.05, .2 * e, .52), (.05, .3 * e, .56)] if e == -side else [(0, .12 * e, .6), (.09, .15 * e, .5), (.15, .05 * e, .45)], [.05, .042, .034], k=.03)
    b = Sculpt(sym=True).ell((-.01, 0, .84), (.125, .125, .09), k=.02).bump(lambda p: .012 * np.sin(p[:, 0] * 45) * np.sin(p[:, 1] * 45))
    w = Sculpt(sym=True)
    for i in range(5):
        w.line([(-.12, .06, .58), (-.2, .16 + .02 * i, .72 - .05 * i), (-.22, .24 + .035 * i, .86 - .13 * i)], [.03, .04, .015], k=.012, flat=((1, 0, 0), .5))
    it = [_carve(a, h, P("#d0a282"), .034), _carve(b, h, P("#a8742c"), .034), _carve(w, h, P("#ddd6c4"), .03, .4)]
    it.append(tube(np.array([(.1, .1 * side, .6), (.15, 0, .47), (.1, -.11 * side, .34), (-.05, -.13 * side, .33), (-.13, 0, .45), (-.06, .12 * side, .6)]) * h, .03 * h, 5, P(sash), closed=True))
    return join(it)


def lion(h=2.2, mt=None, shield_=None):
    """seated lion with a mane, its paws on a shield"""
    a = Sculpt(sym=True)
    a.ell((-.06, .10, .17), (.17, .10, .16), k=.06).line([(-.08, 0, .2), (.02, 0, .42), (.10, 0, .62)], [.15, .145, .14], k=.06).ell((.16, 0, .55), (.12, .13, .17), k=.06)
    a.ell((.13, 0, .74), (.17, .165, .19), k=.05)                                       # mane
    a.bump(lambda p: .021 * np.sin(np.arctan2(p[:, 1], p[:, 2] - .78) * 9 + p[:, 0] * 22) * np.sin(p[:, 0] * 30 + p[:, 2] * 14) * np.clip((p[:, 2] - .42) * 7, 0, 1) * np.clip((.27 - p[:, 0]) * 14, 0, 1))
    a.ell((.25, 0, .835), (.105, .088, .095), k=.03).cap((.30, 0, .81), (.375, 0, .795), .055, .047, k=.03).cap((.29, .0, .765), (.355, 0, .745), .035, .03, k=.02)
    a.ell((.41, 0, .82), (.018, .026, .016), k=.012).ball((.30, .055, .885), .024, k=.02).ball((.13, .115, .93), .035, k=.02)
    a.line([(.15, .11, .55), (.27, .125, .43), (.37, .105, .42)], [.062, .048, .042], k=.04).ell((.40, .10, .425), (.055, .042, .036), k=.02)
    a.line([(-.02, .14, .15), (.13, .15, .13), (.10, .14, .02)], [.09, .06, .045], k=.04).ell((.17, .14, .015), (.075, .045, .035), k=.02)
    b = Sculpt().line([(-.2, 0, .1), (-.34, .05, .2), (-.33, .1, .42), (-.22, .09, .52), (-.2, .06, .62)], [.03, .028, .026, .026, .024], k=.02).ell((-.2, .055, .68), (.045, .045, .075), k=.03)
    m = mt or GILT
    it = [_carve(a, h, m, .024, .42), _carve(b, h, m, .024, .4)]
    it.append((shield_ if shield_ is not None else shield(.3 * h, .42 * h, crown=False, rim=m)).move(.43 * h, 0, .24 * h))
    return join(it)


def eagle(h=1.5, mt=None, wing=1.0):
    """eagle leaning forward with wings swept back along the bow"""
    a = Sculpt(sym=True)
    a.line([(-.12, 0, .05), (.02, 0, .32), (.14, 0, .62), (.19, 0, .78)], [.07, .15, .12, .075], k=.05).ell((.235, 0, .85), (.095, .068, .07), k=.03).line([(.3, 0, .855), (.355, 0, .84), (.37, 0, .795)], [.036, .026, .008], k=.02)
    a.ball((.275, .045, .885), .018, k=.012).line([(.05, .07, .2), (.1, .085, .08), (.15, .085, .0)], [.06, .035, .02], k=.03)
    a.bump(lambda p: .009 * np.abs(np.sin(p[:, 2] * 34 + np.abs(np.sin(np.arctan2(p[:, 1], p[:, 0]) * 7)) * 1.6)) * np.clip((.8 - p[:, 2]) * 9, 0, 1))
    w = Sculpt(sym=True)
    for i in range(9):
        w.line([(.06 - .03 * i, .13 + .008 * i, .66 - .02 * i), (-.12 - .06 * i, .19 + .012 * i, .74 - .055 * i), (-.42 * wing - .055 * i, .23 + .008 * i, .80 - .115 * i)], [.05, .042, .02], k=.01, flat=((0, 1, 0), .4))
    m = mt or GILT
    return join([_carve(a, h, m, .024, .42), _carve(w, h, m, .026, .35)])


def billet(h=1.2, mt=None, w=.24):
    """fiddle or billet head: a scroll that curls over at the end of the knee"""
    return join([volute((0, y, 0), 62, h, 1.35, .16, -1, ((1, 0, 0), (0, 0, 1)), mt, 7, 26) for y in (-w * .28, w * .28)] + [ball(1, mt or GILT, 8, (h * .1, w * .7, h * .1)).move(h * .43, 0, h * .47)])



# ---------------------------------------------------------------- whole ships by type
def _liner(n):
    """ship of the line with n closed gun decks"""
    z = [1.38 + 2.23 * i for i in range(n + 1)]
    up, L = z[n] - .95, 46 + 3.7 * n
    rows = [dict(o=z[i], x=(-.405 * L, .375 * L), n=13 + (i % 2 == 0) + (n > 2), w=1.05 - .07 * i, h=.86 - .02 * i, cal=(.163, .148, .125, .117)[i]) for i in range(n)]
    rows.append(dict(o=z[n] - .28, x=(-.43 * L, -.17 * L), n=6, w=.85, h=.75, cal=.117, open=True))
    lights = range(1, n)
    return dict(model="Frigate", size=(L, L * .275, L * .14), long=1.72, black=True,
                lines=dict(sheer=(1.1, 1.7), breadth=1.6, full=.75, top=[(-99, up + 3.9), (-.27 * L, up + 2.2), (-.03 * L, up + 1.0), (.22 * L, up + 1.3)], tumble=[(3, .25), (5, .8), (7, 1.35), (9, 1.8), (12, 2.1)],
                           bow=[(-8, 1.6, 1.0), (-4, 2.0, .75), (0, 2.6, .56), (4, 3.1, .5), (14, 3.2, .5)], stern=[(-8, 0, 1.4), (-3, .0, 1.7), (0, .03, 2.2), (1.4, .16, 2.8), (2.3, .5, 3.1), (3, .66, 3.0), (14, .68, 2.8)],
                           post=[(-8, 1.0), (2.3, 0), (2.45, -.5), (2.8, -1.0), (3.3, -1.45), (3.7, -1.6), (11.6, -3.6), (14, -4.2)]),
                wales=[(.35, 1.12, .12)] + [(z[i] + 1.37, z[i] + 1.9, .1) for i in range(n - 1)], line=z[n - 1] + 1.2, rows=rows,
                decks=[(up, -.499 * L, .495 * L, (-.03 * L, .2 * L, 3.6)), (up + 2, -.499 * L, -.275 * L), (up - 2.15, -.1 * L, .25 * L)], walls=[(-.275 * L, up + .05, up + 2, 1), (-.033 * L, up - 2.1, up - .1, 1), (.208 * L, up - 2.1, up - .1, -1)],
                stern=dict(windows=[(z[i] + .3, 1.15 - .05 * i, 9 if n == 3 else 7, .64) for i in lights] + [(up + 1.15, 1.05, 9 if n == 3 else 7, .64)], ledges=[z[1] - .35] + [e for i in lights for e in (z[i] + .08, z[i] + 1.75)] + [up + .9, up + 2.5], taff=1.1, crown=.45, arch=2.6, bulge=.6, camber=.3, deck=up + 2),
                gallery=dict(length=3.6, out=1.15, floor=z[1] - .3, ceil=up + 2.3, low=2.0, roof=1.1, windows=[(z[i] + .3, 1.15, 3 if n < 4 else 2) for i in lights] + [(up + 1.15, 1.0, 3 if n < 4 else 2)], ledges=[e for i in lights for e in (z[i] + .08, z[i] + 1.75)] + [up + .9]),
                lanterns=(1.7, -.6, 0, .6), head=dict(reach=5.0, nose=z[1] + 2.0, root=-3, top=up + .8, timbers=5, width=.42, back=3.6, thick=.36, hawse=.36, tilt=12),
                bowsprit=dict(z=up + 1.9, out=.27 * L, steeve=30, d=1.0, jib=.18 * L, fly=.09 * L, striker=3.6, gammon=(1.2, 2.6), inside=5), cathead=dict(X=.395 * L, o=up + .9, out=2.0, w=.45, size=6.2),
                rig=dict(kind="ship", H=(L * 1.275) / 2 * 1.715 + (n - 3) * 1.5, channel=(up - .05, .85), gap=2.1 if n < 4 else 3, shroud=dict(dead=.2, gap=.8 if n < 4 else 1.0), sail=dict(points=1.6), masts=dict(mizzen=dict(channel=(up + 1.8, .6)))),
                fit=lambda s, p: [boat(10.0, 2.7, 1.1, "#d8d0bc").move(*p(.085 * L, 1.7, up, .35)), boat(9.4, 2.5, 1.1, "#c9963c").move(*p(.09 * L, -1.7, up, .35)), belfry(2.6, 1.3).move(*p(.225 * L, 0, up)), wheel(.95).move(*p(-.25 * L, 0, up)), binnacle().move(*p(-.215 * L, 0, up)),
                                  capstan(.75, 1.2).move(*p(-.15 * L, 0, up)), hatch(2.4, 1.8).move(*p(-.1 * L, 0, up)), hatch(1.8, 1.6).move(*p(.27 * L, 0, up)), skylight(2.2, 1.6).move(*p(-.4 * L, 0, up + 2))]
                + [stairs(1.95, 1.5).move(*p(-.3 * L, y, up)) for y in (3.0, -3.0)] + [bar([p(x * L, -3.7, up, .15), p(x * L, 3.7, up, .15)], .34, .32, s.paint[1][0]) for x in (.01, .06, .11, .16)],
                men=[(-.26, 0, up), (-.19, 3, up), (-.18, 3.6, up), (-.35, -3, up + 2), (-.37, 2, up + 2), (.25, 2, up)], nets=((-.255, -.035), (-.014, .2), (.23, .37)) if n < 4 else (), size_flag=4.4)


TYPES = dict(                                                   # numbers of a real ship of each kind in metres; vessel() stretches them to other sizes
    caravel=dict(model="Caravel", size=(20.0, 6.4, 2.2), long=1.45, lines=dict(sheer=(1.7, 1.5), x0=-.02, breadth=.8, full=.6, wale=3.4, top=[(-99, 3.9), (-3.4, 2.05, 1.4), (6.2, 2.7, 1.2)], tumble=[(1.6, .06), (2.6, .25), (4, .5)], bow=[(-2.2, 1.6, 1.0), (0, 2.3, .66), (2, 2.8, .56), (4, 2.9, .55)],
                 stem=[(-2.2, -3.6), (-1.6, -1.9), (-.8, -.7), (0, 0), (1.4, .55), (3, 1.0), (4.2, 1.3)], stern=[(-2.2, 0, 1.4), (-.8, 0, 1.7), (.2, .1, 2.4), (1.1, .5, 2.8), (1.8, .62, 2.8), (4.2, .66, 2.8)], post=[(-2.2, .4), (1.3, 0), (1.5, -.2), (4.2, -.8)]),
                 wales=[(.55, .75, .1), (1.2, 1.4, .1), (1.85, 2.0, .09)], line=2.0, ribs=(-7, 4.6, 1.3, .4, 1.95), decks=[(1.25, -9.7, 9.6), (2.9, -9.8, -3.7)], walls=[(-3.7, 1.25, 2.9, 1)], stern=dict(windows=[(2.55, .6, 2, .3)], ledges=(1.3, 2.35, 3.3), taff=.1, crown=.1, bulge=.12, camber=.1, pilasters=False, corner=.12, deck=2.9),
                 gallery=None, head=None, bowsprit=None, cathead=dict(X=7.4, o=2.7, out=.7, w=.16, size=2.2), rig=dict(kind="caravel", H=15.0, channel=(1.7, .35), masts=dict(main=dict(L=25), mizzen=dict(L=15))), rail=(2.9, -9.6, -3.8),
                 fit=lambda s, p: [hatch(1.7, 1.4).move(*p(2.4, 0, 1.25)), boat(3.9, 1.45, .6, "#6b4a2c", thwarts=3).move(*p(2.4, 0, 1.25, .4)), stairs(1.55, 1.1, .7).rot("z", 180).move(*p(-3.8, 1.5, 1.25)), barrel(.8, .27).move(*p(-2.7, -1.4, 1.25)), barrel(.75, .25).move(*p(-2.3, -1.7, 1.25)), windlass(2.0).move(*p(6.4, 0, 1.25)), tiller(1.7).rot("z", 0).move(*p(-9.3, 0, 2.9, .75))],
                 deckguns=dict(o=1.25, x=(-1.2, 1.0), n=2, cal=.06, length=16, h=.45, reach=.3), men=[(-.42, .3, 2.9), (-.3, 1.1, 2.9), (.02, -1.5, 1.25), (.2, 1.4, 1.25), (.36, .3, 1.25)], cap=True, size_flag=1.4),
    galleon=dict(model="Frigate", size=(34.0, 9.8, 4.0), long=1.62, lines=dict(sheer=(1.2, 3.0), x0=.06, breadth=1.0, full=.6, wale=2.6, top=[(-99, 8.6), (-11.0, 7.0, 1.2), (-3.4, 5.0, 1.2), (8.4, 6.6, 1.2)], tumble=[(2.4, .25), (4, .9), (6, 1.6), (8.6, 2.1)], bow=[(-4, 1.5, 1.05), (0, 2.4, .62), (3, 3.0, .52), (9, 3.1, .5)],
                 stem=[(-4, -7), (-3, -3.8), (-1.6, -1.6), (0, -.3), (2, .4), (5, .8), (9, .9)], stern=[(-4, 0, 1.4), (-1.4, 0, 1.7), (.6, .1, 2.4), (1.6, .46, 3.0), (2.4, .62, 3.0), (9, .6, 2.8)], post=[(-4, .8), (1.9, 0), (2.2, -.5), (9, -2.4)]),
                 wales=[(.7, 1.05, .13), (1.75, 2.05, .12), (3.2, 3.42, .1)], line=4.3, rows=[dict(o=2.2, x=(-12.4, 10.4), n=9, w=.72, h=.7, cal=.11), dict(o=4.9, x=(-14.4, -5.6), n=4, w=.55, h=.55, cal=.07, open=True), dict(o=4.85, x=(10.2, 12.0), n=2, w=.55, h=.55, cal=.07, open=True)],
                 decks=[(3.85, -16.8, 16.4, (-2.4, 7.4, 1.7)), (5.75, -16.8, -4.0), (7.6, -16.8, -11.6), (5.5, 8.8, 16.4), (1.6, -5, 9)], walls=[(-3.9, 3.85, 5.75, 1), (-11.5, 5.75, 7.6, 1), (8.9, 3.85, 5.5, -1)], stern=dict(windows=[(4.9, 1.0, 4, .6), (7.0, .75, 3, .5)], ledges=(2.6, 4.5, 6.3, 8.1), taff=1.2, crown=.7, bulge=.25, camber=.2, deck=7.6), balcony=(4.4, 1.0),
                 gallery=None, head=dict(reach=6.2, nose=5.1, root=.4, top=5.4, rails=2, timbers=4, back=1.8, width=.3, tilt=2, hawse=.2), bowsprit=dict(z=6.9, out=10.5, steeve=30, d=.6, sprit=5.0, gammon=(.9, 2.0), bob=0, guys=False), cathead=dict(X=13.4, o=5.6, out=1.2, w=.26, size=3.8),
                 rig=dict(kind="galleon", H=37.5, channel=(3.5, .6), masts=dict(mizzen=dict(channel=(5.6, .4)))), rail=(7.6, -16.6, -11.7), lanterns=(1.5, 0),
                 fit=lambda s, p: [boat(6.6, 2.1, .9, "#6b4a2c", thwarts=4).move(*p(2.2, 0, 3.85, .1)), capstan(.55, 1.1).move(*p(-6.4, 0, 5.75)), stairs(1.8, 1.4).rot("z", 180).move(*p(-4.1, 2.2, 3.85)), stairs(1.6, 1.3).rot("z", 180).move(*p(-11.8, 1.7, 5.75)), belfry(1.9, .9).move(*p(9.4, 0, 5.5)), hatch(1.5, 1.3).move(*p(-8.6, 0, 5.75))] + [bar([p(x, -2.0, 3.85, .05), p(x, 2.0, 3.85, .05)], .24, .22, "oak scale=4") for x in (.2, 2.4, 4.6)],
                 men=[(-.4, .6, 7.6), (-.42, -.8, 7.6), (-.25, 1.6, 5.75), (-.14, -1.8, 5.75), (.31, 1.2, 5.5), (.4, -.6, 5.5)], cap=True, size_flag=3.0),
    dutch=dict(model="Frigate", size=(33.0, 8.6, 3.4), long=1.6, lines=dict(sheer=(1.5, 2.9), x0=.04, breadth=.9, full=.7, wale=2.4, top=[(-99, 6.7), (-11.6, 5.6, 1.0), (-4.2, 4.05, 1.0), (9.0, 4.7, 1.0)], tumble=[(2.2, .25), (3.6, .8), (5, 1.25), (7, 1.7)], bow=[(-3.4, 1.7, 1.0), (0, 2.8, .55), (2.5, 3.3, .48), (7, 3.3, .48)],
               stem=[(-3.4, -5.4), (-2.6, -3.0), (-1.4, -1.1), (0, 0), (2, .7), (5, 1.0), (7, 1.1)], stern=[(-3.4, 0, 1.6), (-1.2, .02, 2.0), (.4, .14, 2.8), (1.4, .56, 3.3), (2.1, .7, 3.2), (7, .62, 2.9)], post=[(-3.4, .5), (1.7, 0), (2.0, -.35), (7.5, -1.5)]),
               wales=[(.65, .95, .13), (1.5, 1.78, .12), (3.05, 3.2, .09)], line=3.2, rows=[dict(o=1.95, x=(-12.6, 11.6), n=10, w=.74, h=.7, cal=.105), dict(o=4.0, x=(-13.4, -6.0), n=4, w=.55, h=.5, cal=.075, open=True)],
               decks=[(3.05, -16.3, 15.8, (-3.0, 7.6, 1.6)), (4.75, -16.3, -4.8), (1.3, -5, 9)], walls=[(-4.7, 3.05, 4.75, 1)], stern=dict(windows=[(4.0, 1.05, 4, .62)], ledges=(2.25, 3.0, 3.75, 5.3), taff=1.9, crown=1.1, arch=1.7, bulge=.22, camber=.2, deck=4.75),
               gallery=dict(length=2.3, out=.7, floor=3.2, ceil=5.2, low=2.2, roof=1.0, windows=[(3.95, 1.05, 2)], ledges=(3.75,)), head=dict(reach=4.4, nose=4.6, root=-.6, top=4.2, rails=2, timbers=4, back=2.2, width=.28, tilt=10, hawse=.22),
               bowsprit=dict(z=5.0, out=9.6, steeve=32, d=.56, sprit=5.0, gammon=(.8, 1.8), bob=1, guys=False), cathead=dict(X=12.9, o=4.0, out=1.1, w=.25, size=3.6), lanterns=(1.4, -.5, .5),
               rig=dict(kind="ship", H=37.0, aft="lateen", channel=(3.3, .55), masts=dict(fore=dict(top="round"), main=dict(top="round"), mizzen=dict(top="round", n=2, channel=(4.5, .4))), stays=dict(jibs=("foretop",))),
               fit=lambda s, p: [boat(6.4, 2.0, .85, "#8a6540", thwarts=4).move(*p(2.3, 0, 3.05, .1)), capstan(.52, 1.1).move(*p(-7.4, 0, 4.75)), hatch(1.4, 1.3).move(*p(-9.6, 0, 4.75)), belfry(1.8, .9).move(*p(8.8, 0, 3.05)), stairs(1.6, 1.3).rot("z", 180).move(*p(-5.0, 1.9, 3.05)), wheel(.6, False).move(*p(-12.4, 0, 4.75)), bitts(1.1, .9).move(*p(10.6, 0, 3.05)), skylight(1.4, 1.1, .6).move(*p(-14.2, 0, 4.75))] + [bar([p(x, -1.9, 3.05, .05), p(x, 1.9, 3.05, .05)], .22, .2, "oak scale=4") for x in (.2, 2.4, 4.6)],
               men=[(-.4, .4, 4.75), (-.3, 1.6, 4.75), (-.2, -1.8, 4.75), (.3, 1.4, 3.05), (.4, -.8, 3.05), (.25, -2, 3.05)], size_flag=3.0),
    frigate=dict(model="Frigate", size=(44.2, 11.24, 4.9), long=1.51, lines=dict(sheer=(.7, 1.2), top=[(-99, 5.1), (-9.5, 4.85), (10.5, 5.05)], tumble=[(2.5, .12), (4, .5), (5.2, .9)], post=[(-4.9, .6), (2.2, 0), (2.35, -.5), (2.6, -.95), (2.95, -1.3), (3.35, -1.55), (5.6, -2.35), (6.5, -2.6)]),
                 wales=[(1.25, 2.1, .1)], line=4.4, rows=[dict(o=2.3, x=(-17.2, 15.2), n=13, w=.88, h=.8, cal=.12)], decks=[(3.75, -22.1, 22.1, (-3.5, 8.6, 2.6)), (1.55, -9, 10)], walls=[(-3.8, 1.6, 3.7, 1), (8.9, 1.6, 3.7, -1)], stern=dict(windows=[(3.62, 1.05, 5, .66)], ledges=(2.95, 3.5, 4.9), deck=3.75),
                 gallery=dict(floor=3.0, ceil=5.0, low=2.0, windows=[(3.62, 1.05, 2)], ledges=(3.5,)), lanterns=(1.35, -.55, 0, .55), head=dict(reach=3.4, nose=3.4, top=4.75), bowsprit=dict(z=5.7, out=11.5, steeve=27, d=.72, jib=8, striker=2.2), cathead=dict(X=17.6, o=4.7, size=4.6),
                 rig=dict(kind="ship", H=47.5, channel=(4.05, .65), masts=dict(mizzen=dict(channel=(4.6, .5)))), deckguns=dict(o=3.75, x=(-16.0, -7.6), n=4, cal=.095, length=20),
                 fit=lambda s, p: [boat(9.4, 2.6, 1.05, "#d8d0bc").move(*p(2.6, 0, 3.75, .35)), capstan(.6).move(*p(-6.2, 0, 3.75)), belfry().move(*p(9.6, 0, 3.75)), wheel(.8).move(*p(-12.6, 0, 3.75)), binnacle().move(*p(-11.0, 0, 3.75)), grating(2.4, 1.7).move(*p(-8.6, 0, 3.75, .12)), hatch(1.6, 1.4).move(*p(11.8, 0, 3.75)), stairs(2.1, 1.5).rot("z", 180).move(*p(-1.6, 1.6, 1.55))] + [bar([p(x, -2.7, 3.75, .2), p(x, 2.7, 3.75, .2)], .26, .24, "oak scale=4") for x in (-1.2, 1.4, 4.0, 6.4)],
                 men=[(-.31, 0, 3.75), (-.23, 1.6, 3.75), (-.36, -2, 3.75), (.22, 2.6, 3.75), (.285, -2.2, 3.75), (-.11, 3.4, 3.75), (-.15, -3.2, 3.75)], nets=((-.33, -.08), (.21, .37)), size_flag=3.4),
    steamer=dict(model="Frigate", size=(54.0, 13.6, 5.8), long=1.5, black=True, lines=dict(sheer=(.8, .9), breadth=1.2, full=.55, top=[(-99, 6.6), (0, 6.6)], tumble=[(3, .1), (5, .3), (7, .5)], bow=[(-5.8, 1.4, 1.15), (-2, 1.7, .9), (1, 2.1, .7), (4, 2.6, .58), (7, 2.8, .55)],
                 stem=[(-5.8, -5.0), (-4.6, -2.4), (-2, -.7), (0, 0), (2.5, .4), (4.5, 1.1), (7, 2.3)], post=[(-5.8, .5), (2.6, 0), (2.9, -.6), (3.6, -1.6), (4.4, -2.2), (7.5, -2.8)]),
                 wales=[(1.0, 2.0, .08)], line=5.7, rows=[dict(o=2.75, x=(-22.0, 19.0), n=15, w=.95, h=.85, cal=.16), dict(o=5.35, x=(-23.0, 20.0), n=13, w=.85, h=.72, cal=.12, open=True)], decks=[(4.75, -26.9, 26.7)], walls=[], stern=dict(windows=[(3.75, 1.05, 7, .6)], ledges=(3.2, 3.6, 5.1), taff=.1, crown=.05, bulge=1.1, camber=.15, deck=4.75),
                 gallery=dict(length=2.6, out=.55, floor=3.3, ceil=5.0, low=2.6, roof=.6, windows=[(3.75, 1.05, 2)], ledges=(3.6,)), head=dict(reach=3.0, nose=4.6, top=5.6, rails=1, timbers=2, back=2.0, tilt=-4, width=.24), bowsprit=dict(z=7.4, out=11.5, steeve=18, d=.85, jib=8.5, fly=4, striker=2.8, net=True), cathead=dict(X=22.3, o=6.3, out=1.4, size=5.0),
                 rig=dict(kind="ship", H=52.0, yards=4, channel=(5.9, .45), brace=16), deckguns=dict(o=4.75, x=(-20.0, 17.0), n=0, cal=.12, length=18), davits=(-17.5, 7.2),
                 fit=lambda s, p: [boat(9.0, 2.5, 1.0, "#e0dcd0").move(*p(4.2, 1.5, 4.75, .5)), boat(8.4, 2.3, 1.0, "#e0dcd0").move(*p(4.2, -1.5, 4.75, .5)), capstan(.7).move(*p(16.0, 0, 4.75)), wheel(.9).move(*p(-19.6, 0, 4.75)), binnacle().move(*p(-18.0, 0, 4.75)), skylight(2.4, 1.6).move(*p(-14.6, 0, 4.75)), companion().move(*p(-22.6, 0, 4.75)), hatch(2.6, 2).move(*p(-6.4, 0, 4.75)), hatch(2.4, 2).move(*p(11.6, 0, 4.75)), belfry(2.0, 1.0).move(*p(20.4, 0, 4.75))],
                 men=[(-.35, 0, 4.75), (-.3, 2.6, 4.75), (-.18, -3, 4.75), (.0, 4, 4.75), (.27, 2.5, 4.75), (.4, -.8, 4.75)], nets=((-.46, .44),), size_flag=3.6),
    sloop=dict(model="PrivateerA", size=(32.0, 8.8, 3.8), long=1.55, lines=dict(sheer=(.75, .95), breadth=.8, full=.45, top=[(-99, 3.5), (0, 3.5)], tumble=[(2, .1), (3.6, .4)], bow=[(-3.8, 1.5, 1.15), (0, 2.2, .68), (2, 2.8, .54), (4, 3.0, .5)], stern=[(-3.8, 0, 1.4), (-1.5, 0, 1.6), (0, .03, 2.0), (.8, .2, 2.6), (1.5, .6, 3.0), (2.0, .68, 2.9), (4, .68, 2.8)], post=[(-3.8, .6), (1.5, 0), (1.7, -.4), (2.2, -1.0), (4.5, -1.9)]),
               wales=[(.75, 1.5, .1)], line=2.95, rows=[dict(o=2.45, x=(-12.6, 11.4), n=9, w=.72, h=.68, cal=.11, open=True)], decks=[(1.95, -15.9, 15.8)], walls=[], stern=dict(windows=[(2.0, .75, 5, .62)], ledges=(1.55, 1.9, 2.9), taff=.45, crown=.3, bulge=.3, camber=.15, deck=1.95), gallery=None,
               head=dict(reach=2.3, nose=2.7, root=-1.2, top=3.0, rails=1, timbers=2, back=1.8, width=.22, thick=.16, hawse=.18), bowsprit=dict(z=4.1, out=8.4, steeve=22, d=.5, jib=6.0, striker=1.8, bob=2), cathead=dict(X=13.0, o=3.3, out=1.0, w=.22, size=3.0), rig=dict(kind="brig", H=35.0, channel=(2.9, .45)),
               fit=lambda s, p: [boat(6.4, 1.9, .85, "#d8d0bc", thwarts=4).move(*p(1.4, 0, 1.95, .45)), hatch(2.0, 1.7).move(*p(1.4, 0, 1.95)), capstan(.5, 1.0).move(*p(-8.4, 0, 1.95)), wheel(.7, False).move(*p(-13.2, 0, 1.95)), binnacle().scale(.85).move(*p(-12.0, 0, 1.95)), skylight(1.6, 1.1).move(*p(-10.4, 0, 1.95)), companion().move(*p(-6.4, 0, 1.95)), hatch(1.3, 1.2).move(*p(6.0, 0, 1.95)), belfry(1.6, .8).move(*p(10.4, 0, 1.95)), bitts().move(*p(11.6, 0, 1.95)), barrel().move(*p(-2.3, 1.4, 1.95))],
               deckguns=dict(cal=.1, length=14, h=.55, reach=.75), men=[(-.42, .5, 1.95), (-.3, 1.9, 1.95), (-.12, -2.4, 1.95), (.09, 2.3, 1.95), (.23, -1.8, 1.95), (.38, .7, 1.95)], pins=((-.13, -.02), (.2, .3)), davits=(-15.4, 0), size_flag=2.4),
    schooner=dict(model="PrivateerA", size=(27.4, 7.0, 2.9), long=1.57, lines=dict(sheer=(.95, .75), x0=-.12, flat=(-.02, .04), breadth=.75, full=.06, drag=1.5, top=[(-99, 2.35), (0, 2.35)], tumble=[(1.6, .05), (2.6, .16)], bow=[(-2.9, 1.3, 1.25), (-1.4, 1.5, 1.05), (0, 1.8, .85), (1.2, 2.2, .7), (2.6, 2.5, .62)],
                  stem=[(-2.9, -7.4), (-2.3, -4.6), (-1.6, -2.7), (-.8, -1.3), (0, -.45), (1, .1), (2.6, .55)], stern=[(-2.9, 0, 1.3), (-1.2, .0, 1.35), (-.2, .03, 1.5), (.5, .24, 2.1), (1.0, .6, 2.6), (1.4, .7, 2.6), (2.6, .7, 2.6)], post=[(-2.9, 2.2), (.6, .1), (.75, -.3), (1.2, -.95), (2.35, -1.75), (3, -2.0)]),
                  wales=[(.55, .95, .06), (1.34, 1.44, .06)], line=2.02, rows=[dict(o=1.46, x=(-9.2, 7.6), n=6, w=.62, h=.52, cal=.085, open=True)], decks=[(1.08, -13.6, 13.4)], walls=[], stern=dict(ledges=(1.5, 2.02), taff=.15, crown=.12, bulge=.22, camber=.12, corner=.1, deck=1.08), gallery=None,
                  head=dict(reach=1.9, nose=2.1, root=-1.0, top=2.0, rails=1, timbers=2, width=.2, back=1.6, thick=.12, hawse=.13, tilt=-6, grating_=False), bowsprit=dict(z=3.35, out=6.0, steeve=17, d=.42, jib=5.2, striker=1.5, gammon=(.6,), bob=1, inside=3, net=True), cathead=dict(X=11.3, o=2.35, out=.75, w=.18, size=2.2),
                  rig=dict(kind="topsail", H=29.0, channel=(1.95, .22), stays=dict(jibs=("fore", "foretop", "jib"))), deckguns=dict(cal=.085, length=17, h=.56, reach=.55),
                  fit=lambda s, p: [hatch(1.7, 1.5).move(*p(1.0, 0, 1.08)), boat(5.4, 1.7, .75, "#d6cba8", thwarts=4).move(*p(1.0, 0, 1.08, .42)), windlass(2.0).move(*p(8.6, 0, 1.08)), companion().move(*p(-6.6, 0, 1.08)), skylight(1.5, 1.0, .65).move(*p(-8.9, 0, 1.08)), binnacle().scale(.8).move(*p(-10.6, 0, 1.08)), wheel(.6, False).move(*p(-11.7, 0, 1.08)), hatch(1.0, 1.0, cover="boards").move(*p(6.4, 0, 1.08)), barrel().move(*p(-5.0, 1.1, 1.08))],
                  men=[(-.45, 0, 1.08), (-.37, 1.3, 1.08), (-.05, 1.9, 1.08), (-.17, -1.7, 1.08), (.13, 1.5, 1.08), (.36, .5, 1.08)], pins=((.11, .17), (-.18, -.12)), size_flag=2.0),
    cutter=dict(model="PrivateerA", size=(18.6, 6.0, 2.3), long=1.85, lines=dict(sheer=(.9, .7), x0=-.08, breadth=.7, full=.35, drag=.6, top=[(-99, 2.0), (0, 2.0)], tumble=[(1.4, .06), (2.2, .2)], bow=[(-2.3, 1.6, 1.1), (0, 2.4, .66), (2.2, 3.0, .54)], stem=[(-2.3, -3.2), (-1.6, -1.4), (-.6, -.4), (0, 0), (2.2, .3)], stern=[(-2.3, 0, 1.4), (-.8, 0, 1.6), (.2, .1, 2.2), (.8, .56, 2.9), (1.2, .7, 2.9), (2.2, .7, 2.8)], post=[(-2.3, .7), (.8, 0), (1.0, -.4), (2.4, -1.1)]),
                wales=[(.45, .85, .07), (1.25, 1.35, .06)], line=1.6, rows=[dict(o=1.25, x=(-5.6, 4.4), n=4, w=.52, h=.46, cal=.07, open=True)], decks=[(.9, -9.2, 9.1)], walls=[], stern=dict(ledges=(1.25, 1.7), taff=.2, crown=.15, bulge=.2, camber=.1, corner=.1, deck=.9), gallery=None,
                head=dict(reach=1.0, nose=1.75, root=-.8, top=None, rails=0, timbers=0, width=.18, thick=.12, hawse=.1, cheeks=1, grating_=False), bowsprit=dict(z=2.6, out=7.6, steeve=12, d=.36, jib=4.4, gammon=(.5,), bob=1, inside=2.5, striker=0), cathead=dict(X=7.2, o=1.95, out=.5, w=.15, size=1.8),
                rig=dict(kind="cutter", H=25.0, channel=(1.5, .2), masts=dict(main=dict(n=1, topsail="gafftop", x=2.0, boom=13.5, gaff=8.2)), stays=dict(jibs=("main", "maintop", "jib"))), deckguns=dict(cal=.07, length=16, h=.45, reach=.4),
                fit=lambda s, p: [hatch(1.4, 1.2).move(*p(-.6, 0, .9)), companion(1.4, 1.0, 1.0).move(*p(-3.0, 0, .9)), skylight(1.2, .9, .55).move(*p(-5.0, 0, .9)), windlass(1.7).move(*p(5.6, 0, .9)), tiller(2.0).move(*p(-8.6, 0, .9, .7)), barrel(.7, .25).move(*p(-1.8, 1.2, .9)), boat(3.6, 1.35, .55, "#d8d0bc", thwarts=3).move(*p(-.6, 0, .9, .32))],
                men=[(-.38, .7, .9), (-.2, 1.4, .9), (.0, -1.6, .9), (.3, .9, .9)], pins=((.02, .16),), size_flag=1.6),
    xebec=dict(model="PrivateerA", size=(30.0, 7.4, 2.5), long=1.5, lines=dict(sheer=(.9, 1.5), x0=.04, breadth=.8, full=.3, top=[(-99, 3.9), (-8.0, 2.75, 1.4)], tumble=[(1.4, .0), (2.2, .1), (4, .35)], bow=[(-2.5, 1.4, 1.2), (0, 1.8, .92), (1.4, 2.2, .76), (3, 2.4, .68)], stem=[(-2.5, -4.8), (-1.8, -2.4), (-.9, -.8), (0, 0), (1.6, .7), (3, 1.5)],
               stern=[(-2.5, 0, 1.3), (-.8, 0, 1.4), (.3, .06, 1.8), (1.0, .34, 2.4), (1.6, .5, 2.4), (4, .52, 2.4)], post=[(-2.5, .7), (1.1, 0), (1.4, -.9), (2.2, -2.4), (4.4, -4.6)]),
               wales=[(.5, .85, .09), (1.35, 1.5, .08)], line=2.35, rows=[dict(o=1.95, x=(-9.8, 9.6), n=8, w=.62, h=.56, cal=.09, open=True)], decks=[(1.45, -14.9, 14.4), (3.0, -14.9, -8.3)], walls=[(-8.2, 1.45, 3.0, 1)], stern=dict(windows=[(2.55, .7, 3, .5)], ledges=(1.8, 2.35, 3.4), taff=.7, crown=.5, bulge=.15, camber=.12, corner=.12, deck=3.0), gallery=None,
               head=dict(reach=5.6, nose=3.5, root=.5, top=2.7, rails=1, timbers=3, back=1.6, width=.24, thick=.14, hawse=.13, tilt=4), bowsprit=None, cathead=dict(X=11.6, o=2.6, out=.8, w=.18, size=2.4), rig=dict(kind="xebec", H=19.0, channel=(2.3, .3), masts=dict(fore=dict(L=28), main=dict(L=33), mizzen=dict(L=21))), deckguns=dict(cal=.085, length=20, h=.55, reach=.6),
               fit=lambda s, p: [hatch(1.8, 1.5).move(*p(3.0, 0, 1.45)), boat(5.0, 1.6, .7, "#d8d0bc", thwarts=4).move(*p(3.2, 0, 1.45, .4)), hatch(1.3, 1.2, cover="boards").move(*p(-3.6, 0, 1.45)), windlass(1.8).move(*p(8.8, 0, 1.45)), stairs(1.5, 1.1, .7).rot("z", 180).move(*p(-8.4, 1.6, 1.45)), binnacle().scale(.8).move(*p(-11.2, 0, 3.0)), wheel(.6, False).move(*p(-12.4, 0, 3.0)), barrel(.8, .27).move(*p(-6.0, -1.5, 1.45))],
               men=[(-.42, .5, 3.0), (-.33, -1.2, 3.0), (-.1, 1.7, 1.45), (.05, -1.9, 1.45), (.25, 1.4, 1.45), (.38, 0, 1.45)], rail=(3.0, -14.6, -8.4), size_flag=2.2))
for _n in (2, 3, 4):
    TYPES["liner%d" % _n] = _liner(_n)


def _stretch(t, l, b, h):
    """the numbers of a type for another length, beam and height"""
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in t.items()}
    n = q["lines"]
    d = lambda k, f: n.__setitem__(k, f(n[k])) if k in n else None
    d("top", lambda v: [(a[0] if a[0] < -90 else a[0] * l, a[1] * h, *a[2:]) for a in v])
    d("tumble", lambda v: [(o * h, m * b) for o, m in v])
    d("sheer", lambda v: (v[0] * h, v[1] * h))
    for k in ("stem", "post"):
        d(k, lambda v: [(o * h, m * l) for o, m in v])
    for k in ("bow", "stern"):
        d(k, lambda v: [(o * h, *r) for o, *r in v])
    for k in ("breadth", "wale", "drag"):
        d(k, lambda v: v * h)
    win = lambda v: [(o * h, a * h, *r) for o, a, *r in v]
    q["wales"], q["line"] = [(a * h, c * h, e) for a, c, e in t["wales"]], t["line"] * h
    q["rows"] = [{**r, "o": r["o"] * h, "x": (r["x"][0] * l, r["x"][1] * l)} for r in t.get("rows", ())]
    q["decks"] = [(o * h, a * l, c * l, *[(x * l, y * l, w * b) for x, y, w in r]) for o, a, c, *r in t["decks"]]
    q["walls"] = [(x * l, a * h, c * h, f) for x, a, c, f in t["walls"]]
    for k in ("stern", "gallery"):
        g = q.get(k)
        if g:
            g.update({e: g[e] * h for e in ("deck", "floor", "ceil", "low", "roof", "taff", "crown") if e in g}, ledges=[o * h for o in g.get("ledges", ())], windows=win(g.get("windows", ())))
    for k, zs, xs in (("head", ("nose", "root", "top"), ("reach", "back")), ("bowsprit", ("z",), ("out", "jib", "fly", "striker", "sprit", "inside")), ("cathead", ("o",), ("X", "size")), ("deckguns", ("o",), ())):
        g = q.get(k)
        if g:
            g.update({e: g[e] * h for e in zs if g.get(e)}, **{e: g[e] * l for e in xs if g.get(e)})
    if "x" in (q.get("deckguns") or {}):
        q["deckguns"]["x"] = tuple(x * l for x in q["deckguns"]["x"])
    if "ribs" in q:
        q["ribs"] = tuple(v * (l if i < 3 else h) for i, v in enumerate(q["ribs"]))
    if "rail" in q:
        q["rail"] = (q["rail"][0] * h, q["rail"][1] * l, q["rail"][2] * l)
    ch = lambda g: {**g, "channel": (g["channel"][0] * h, g["channel"][1])} if "channel" in g else g
    r = ch(q["rig"])
    r["H"], r["masts"] = r["H"] * (l + b) / 2, {m: {**ch(g), **{e: g[e] * l for e in ("x", "L", "boom", "gaff") if e in g}} for m, g in r.get("masts", {}).items()}
    q["rig"] = r
    return q


def vessel(name, kind="frigate", model=None, L=None, B=None, D=None, high=1.0, paint={}, stripes=(), guns=None, figure=None, flag=None, title="", cloth=None, crew=True, seed=1, **over):
    """a whole ship of a usual kind (a key of TYPES: caravel galleon dutch frigate liner2 liner3 liner4 steamer sloop schooner cutter xebec), fitted out and rigged; add your own things and return s.figure().
    L, B, D: length, beam, draught in metres (default: those of a real ship of the kind), high: factor for the height of the hull; model: the game's skeleton
    paint: colours or materials: bottom (below the water), wale (up to the main wales), side, upper (above the last moulding), stripe (a band along every closed gun deck, None = none), trim (mouldings, carvings), inside, lid, lidin, stern, frame (window bars), cap, mast, yard
    stripes: more painted bands [(o0, o1, colour or motif())]; guns: number of ports a side for each row; figure: figurehead Part, "none", or None = what is usual; flag: a name from FLAGS or (ratio, material), also {"ensign": .., "jack": .., "top": ..}; title: name on the stern
    over: options that replace those of the type for one step, or None to leave it out: lines hull stern gallery head bowsprit cathead rig decks walls rows fit deckguns men lanterns nets pins davits. A dict is merged, anything else replaces.
    fit: function (s, p) -> parts, p(X, y, o, up) = point on a deck; men: [(X as part of L, y, o)]"""
    t = TYPES[kind]
    L0, B0, D0 = t["size"]
    L = L or L0
    B, D = B or B0 * L / L0, D or D0 * L / L0
    l, b = L / L0, B / B0
    h = high * l ** .6
    q = _stretch(t, l, b, h)
    for k, v in over.items():
        if k not in q and k not in ("hull", "lanterns", "nets", "pins", "davits", "rail", "ribs", "deckguns", "balcony", "long", "men", "cap"):
            raise ValueError("vessel(): unknown option '%s'" % k)
        q[k] = {**(q.get(k) or {}), **v} if isinstance(v, dict) and k != "fit" else v
    black = q.get("black")
    c = {**(dict(bottom=copper("#8a5a3c"), wale="#1c1c1d", side="#1c1c1d", stripe="#c9963c", upper="#1c1c1d", trim="#d2a044", inside="#c9963c", mast="#c9963c", yard="#1c1c1d") if black else
            dict(bottom="#cbc3ae", wale="#231c17", side="#8a5f38", stripe=None, upper="#6d4527", trim="#c9a05a", inside="#8c2a20", mast="#9a6532", yard="#2a2420")), **paint}
    if kind == "schooner" and "stripe" not in paint:
        c["stripe"] = "#d6cba8"
    P = lambda m, **k: tim(m, planks, **k) if m else None
    side, wale, upper, stripe, bottom = P(c["side"]), P(c["wale"]), P(c["upper"]), P(c["stripe"]), P(c["bottom"])
    trim = tim(c["trim"], gloss=.2)
    s = Ship(name, model or q["model"], L=L, B=B, D=D, long=L * q["long"])
    s.type, s.colours = q, c
    s.lines(**q["lines"])
    # paint from the water upwards
    rows = [dict(r) for r in q["rows"]]
    top = [o1 for _, o1, _ in q["wales"]]
    closed = [r for r in rows if not r.get("open")]
    lay = [(wale, max([o for o in top if o < (closed or rows or [dict(o=9)])[0]["o"]] or [top[0]]) + .02)]
    if stripe and (closed or kind == "schooner"):
        for r in closed or rows[:1]:
            m = .4 * r["h"] if closed else .03
            lay += [(side, r["o"] - m), (stripe, r["o"] + r["h"] + m)]
    lay = [x for i, x in enumerate(lay) if i == 0 or x[1] > lay[i - 1][1] + .04]
    lay += [(side, q["line"])] if q["line"] > lay[-1][1] + .05 else []
    lay.append((upper, 99))
    n = guns if isinstance(guns, (list, tuple)) else [guns] + [None] * 9
    pr = []
    for i, r in enumerate(rows):
        k = (n[i] if i < len(n) else None) or r["n"]
        op = r.get("open")
        xs = spread(r["x"][0], r["x"][1], k)
        if op and "deckguns" in q and q["deckguns"] is not None and "o" not in q["deckguns"]:
            r["g"] = xs
        elif not op or r["cal"]:
            big = len(rows) > 2
            r["g"] = None
            pg = gun(r["cal"], 20, part=.32 if big else .45, seg=(5 if len(rows) > 4 else 6) if big else 9, rings=not big)
        pr.append(ports(r["o"], xs, r["w"], r["h"], lid=None if op or not (black or c.get("lid")) else tim(c.get("lid") or c["side"]), lidin=tim(c.get("lidin") or "#8a241c"), gun=None if r.get("g") else pg, dark=not op, deep=.25 if op else .45, line=tim(c.get("lidin") or "#8a241c") if black else None, reach=.8 if op else 1.2))
    s.hull(**{**dict(paint=lay, ports=pr, bottom=bottom, cap=c.get("cap") or c["trim"], inside=c["inside"], thick=.2 if B < 9 else .28), **(q.get("hull") or {})})
    for a, e, w in q["wales"]:
        s.band(a, e, w, wale if black or e <= lay[0][1] else trim)
    s.band(q["line"] - .04, q["line"] + .08, .07, trim if not black or c["trim"] != "#d2a044" else P(c["stripe"] or c["trim"]))
    s.band(lambda X: s.top(X) - .1, lambda X: s.top(X) - .02, .05, trim)
    for a, e, m in stripes:
        s.band(a, e, .025, m if isinstance(m, str) and " " in m else tim(m))
    x = -.012 * L
    s.ladder(x, .25 * float(s.top(x)), float(s.top(x)) - .1, .6 if B < 9 else .75, side)
    if q.get("ribs"):
        a, e, g, o0, o1 = q["ribs"]
        for X in np.arange(a, e, g):
            s.rib(float(X), o0, o1, .13, .15, trim)
    # decks
    for d in q["decks"]:
        s.deck(d[0], max(d[1], s.xa + .02), min(d[2], s.xf - .1), hole=d[3] if len(d) > 3 else None, inside=d[0] > .55 * float(s.top(0)))
    for w in q["walls"]:
        s.wall(*w, mt=c.get("wall") or c["side"] if not black else c["stripe"] or c["side"], trim=trim)
    st = q["stern"]
    if st is not None:
        s.stern(**{**dict(paint=[(P(c.get("stern") or c["upper"]), 99)], trim=trim, light=c.get("frame")), **st})
        if title:
            i = st.get("ledges") or [s.ow + .8]
            s.on_stern(writing(title.upper(), min(.4, .62 * (i[1] - i[0]) if len(i) > 1 else .3), "paint #e0b850 wear=0"), 0, (i[0] + i[1]) / 2 if len(i) > 1 else i[0] - .3)
        if st.get("taff", 0) > .3:
            w = float(s.H(s.xa, s.otaff - .5)[1])
            s.on_stern(shield(.75 * min(1, B / 11), .95 * min(1, B / 11)) + scrollwork(w * 1.25, .5 + .5 * st["taff"], 3), 0, s.otaff - .1)
    if q.get("gallery"):
        s.gallery(**{**dict(paint=[(P(c.get("stern") or c["upper"]), 99)], trim=trim), **q["gallery"]})
    if q.get("balcony"):
        s.balcony(*q["balcony"], mt=trim)
    lt = q.get("lanterns")
    if lt:
        s.add([lantern(lt[0]).move(*(s.T(t, s.otaff) + (-.35 * lt[0], 0, .12))) for t in lt[1:]], "fittings")
    if q.get("rail"):
        o, x0, x1 = q["rail"]
        X = np.linspace(x0, x1, max(3, int((x1 - x0) / .8)))
        s.add(both(balustrade(s.H(X, s.top(X)) - (0, .1, 0), .55, .5, "square", trim, .1)))
    # bow
    if q.get("head"):
        k = min(1.0, L / 40)
        f = figure if isinstance(figure, Part) else None if figure == "none" or q["head"].get("rails") == 0 and figure is None else dict(galleon=lambda: lion(1.5), dutch=lambda: lion(1.9), schooner=lambda: billet(.7, w=.16), sloop=lambda: billet(.9, w=.2), xebec=lambda: billet(.9, w=.2), steamer=lambda: billet(1.5, w=.26)).get(kind, lambda: statue(1.9 * k ** .5))()
        s.head(**{**dict(mt=wale, trim=trim, figure=f), **q["head"]})
    if q.get("bowsprit"):
        s.bowsprit(**{**dict(mt=c["mast"]), **q["bowsprit"]})
    ca = dict(q.get("cathead") or {})
    if ca:
        s.cathead(ca.pop("X"), ca.pop("o"), anchor_=anchor(ca.pop("size")), mt=wale, **ca)
    # rig
    if q.get("rig"):
        r = dict(q["rig"])
        s.rig(r.pop("kind"), r.pop("H"), **{**dict(cloth=cloth, mt=c["mast"], yard_mt=c["yard"]), **r})
    # deck
    dg = q.get("deckguns")
    if dg is not None:
        dg = dict(dg)
        for r in rows:
            if r.get("g"):
                o = max(d[0] for d in q["decks"] if d[1] - 1 <= r["g"][0] and d[0] < r["o"] + .05)
                s.guns(r["g"], o, **{k: v for k, v in dg.items() if k not in ("x", "n")})
        if dg.get("n"):
            s.guns(spread(*dg.pop("x"), dg.pop("n")), dg.pop("o"), **dg)
    p = lambda X, y=0, o=None, up=0: s.floor(X * l, o * h if o is not None else s.decks[0][2], y * b, up)
    if q.get("fit"):
        s.add(q["fit"](s, p), "fittings")
    for a, e in q.get("nets", ()):
        s.hammocks(a * L, e * L, w=.45, h=.42)
    for a, e in q.get("pins", ()):
        s.pinrail(a * L, e * L)
    if q.get("davits"):
        x, z = q["davits"]
        if z:
            for sd in (1, -1):
                P0 = s.H(x * l, float(s.top(x * l)))
                s.add([davits(5.0, 1.7, 2.4).rot("z", -90).move(P0[0], P0[1] - .2, P0[2] - .3).scale((1, sd, 1)), boat(7.6, 2.0, .9, "#e0dcd0").move(P0[0], (P0[1] + 1.5) * sd, P0[2] + .2)], "fittings")
    if flag:
        F = flag if isinstance(flag, dict) else dict(ensign=flag, top=flag)
        k = q.get("size_flag", 3.0) * l ** .7
        sp = s.yards.get("spanker")
        if F.get("ensign"):
            if kind in ("schooner", "cutter") and sp:
                s.flag(F["ensign"], sp["C"] + (-.25, -.2, -.1), k, to=(-.8, -.6, 0), sway=s.sails["spanker"].bones[-1] if "spanker" in s.sails and s.sails["spanker"].bones else None)
            else:
                s.flag(F["ensign"], s.T(0, s.otaff) + (-.2 - .13 * k, 0, 1.75 * k), k, staff=1.8 * k, sway=(s.sails["spanker"].bones[-1:] or [None])[0] if "spanker" in s.sails else None)
        m = max(s.masts.values(), key=lambda m: m.z[-1])
        if F.get("top"):
            s.flag(F["top"], m.at(m.z[-1] - .2), k * .45, bones="auto")
        if F.get("jack") and getattr(s, "bow", None):
            s.flag(F["jack"], s.bow.end + (.2, 0, .95 * k), k * .45, staff=.9 * k)
        for g, e in F.items():
            if g in s.masts:
                s.flag(e, s.masts[g].at(s.masts[g].z[-1] - .2), k * .4)
    if crew and q.get("men"):
        rng = np.random.default_rng(seed)
        off = dict(kind="officer", coat="#22304e") if not q.get("cap") else dict(kind="officer", coat="#6a1c20")
        s.crew([(x * L, y * b, o * h, float(rng.uniform(-90, 90)), *([off] if i < 1 else [])) for i, (x, y, o) in enumerate(q["men"])], seed, **(crew if isinstance(crew, dict) else dict(kind="cap") if q.get("cap") else {}))
    return s


@method
def _balcony(s, o, h=1.0, out=1.1, side=3.2, mt="#c9a05a", post="turned"):
    """open gallery round the stern at height o (1550-1700), running side metres forward along both sides"""
    mt = tim(mt)
    t = np.linspace(-1, 1, 9)
    X = np.linspace(s.xa, s.xa + side, 5)
    a = s.T(t, o)
    A = np.concatenate([(s.H(X[::-1], o) * (1, -1, 1)), a[1:-1], s.H(X, o)])
    n = np.concatenate([unit(s.N(X[::-1], o) * (1, 1, 0)) * (1, -1, 1), np.repeat([[-1.0, 0, 0]], 7, 0), unit(s.N(X, o) * (1, 1, 0))])
    n[4], n[-5] = unit([-1, -.8, 0]) * 1.25, unit([-1, .8, 0]) * 1.25
    e = np.interp(np.arange(len(A)), [0, 1, len(A) - 2, len(A) - 1], [.35, 1, 1, .35])[:, None] * out
    O = A + n * e
    s.add([skin(np.stack([A, O]), mt), skin(np.stack([A, O]) - (0, 0, .1), mt, flip=True), bar(O, .12, .16, mt), balustrade(O + (0, 0, .06), h, .3, post, mt, .11)])
    for i in range(0, len(A), 2):                               # brackets
        s.add(bar([A[i] - (0, 0, .75) + n[i] * .05, A[i] - (0, 0, .4) + n[i] * e[i] * .45, O[i] - (0, 0, .1)], .1, .12, mt, cut=0))
    return s
