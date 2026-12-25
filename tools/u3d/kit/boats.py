"""Boats of Asia, Africa, the Americas and Oceania. See GUIDE_boats.md.
Everything here is in METRES and in ship space: bow +X, left side (port) +Y, up +Z, the water surface is z = 0, x = 0 is the middle of the ship.
A Vessel (a Figure) turns this into the game's size and pose. Parts may carry at["sail"] = (across, up, looseness): Vessel.sail() makes bone weights of it."""
import math, os
import numpy as np
from . import figure, mat
from .core import *
from .sdf import Sculpt
M = 100 / 13.46                                                 # units per metre at man's scale: all patterns keep their real size
RAW = set()                                                     # materials whose uv is not in lengths (planks, ropes, sails): left as it is
RIGS = dict(                                                    # long: length of the game's model; lift: how much the animations lower the hull; turn: rest pose faces -X
    Caravel=dict(long=53.0, lift=1.65, turn=0, hull="Body", idle="Caravel_IdleA", run="Caravel_RunA", attack=("Caravel_Attack_Cannons_L", "Caravel_Attack_Cannons_R"), death="Caravel_Death",
                 guns=dict(L=["CannonFrontLeft", "CannonBackLeft"], R=["CannonFrontRight", "CannonBackRight"]), flag=["FlagA", "FlagB", "FlagC", "FlagD"], swing=["AnchorChain"],
                 sails=dict(main=["SailMainUpLeft", "SailMainDownRight", "SailMainUpRight", "SailMainDownLeft"], front=["SailFrontUpLeft", "SailFrontDownRight", "SailFrontUpRight", "SailFrontDownLeft"],
                            top=["SailTopUpLeft", "SailTopDownRight", "SailTopUpRight", "SailTopDownLeft"], rear=["SailRearUpMid", "SailRearBottomMid", "SailRearUpLeft", "SailRearUpRight", "SailRearBase"])),
    Frigate=dict(long=63.0, lift=1.15, turn=1, hull="Body", idle="Frigate_IdleA", run="Frigate_RunA", attack=("Frigate_AttackL", "Frigate_AttackR"), death="Frigate_DeathA",
                 guns=dict(L=["CannonLeft" + c for c in "GFEDCBA"], R=["CannonRight" + c for c in "GFEDCBA"]), flag=[], swing=[],
                 sails=dict({"sq%d" % i: ["Sail%dA" % i, "Sail%dB" % i] for i in range(1, 10)}, jib=["SailFrontA", "SailFrontB", "SailFrontC"], rear=["SailRearA", "SailRearB"])),
    PrivateerA=dict(long=47.5, lift=1.45, turn=1, hull="Base", idle="Privateer_IdleA", run="Privateer_RunA", attack=("Privateer_Attack_L", "Privateer_Attack_R"), death="Privateer_Death",
                    guns=dict(L=["CannonLeft" + c for c in "FEDCBA"], R=["CannonRight" + c for c in "FEDCBA"]), flag=["FlagBase", "FlagA", "FlagB"], swing=[],
                    sails=dict(low=["SailMainLow" + c for c in "ABCD"], mid=["SailMainMid" + c for c in "ABCD"], top=["SailMainTop" + c for c in "ABCD"],
                               stay=["SailMid" + c for c in "ABCDEFG"], rear=["SailRearA", "SailRearB", "SailRearC"], jib=["SailFrontA", "SailFrontB"])))


class Vessel(figure.Figure):
    """V = Vessel("War Baghlah", "PrivateerA", length=40): a ship of 40 m on the game's Privateer. V.add(part, "hull") binds to the hull, V.sail(...), V.gun(...), V.flag(...) to the moving bones"""

    def __init__(self, name, rig_name, length, x=0.0, ground="sea", crisp=2.2):
        """length: over all, in metres. x: the metre mark that comes to the middle of the model. crisp: how strongly edges are worn and hollows darkened"""
        super().__init__(name, rig_name)
        self.R = RIGS[rig_name]
        self.k, self.x0, self.crisp = self.R["long"] / length, x, crisp
        self.sk = dict(self.sk, world=self.sk["world"].copy())
        self.show = dict(ground=ground, anim=self.R["idle"], frame=0)
        self.bin = {}

    # ---- places
    def rest(self, P):
        """metres in ship space -> the game's units in the rest pose"""
        P = np.asarray(P, float)
        s = -1.0 if self.R["turn"] else 1.0
        return (P - (self.x0, 0, 0)) * self.k * (s, s, 1) + (0, 0, self.R["lift"])

    def put(self, bone, at):
        """moves a bone to a point (metres); its children go along"""
        i = self.names.index(bone)
        W, par = self.sk["world"], self.sk["parent"]
        d = self.rest(at) - W[i, :3, 3]
        for j in range(len(par)):
            q = j
            while q >= 0 and q != i:
                q = par[q]
            if q == i:
                W[j, :3, 3] += d
        return self

    def add(self, part, label="hull", bone=None):
        """a Part or a list of them, in metres; without a bone it belongs to the hull. Parts that carry weights keep them"""
        parts = [p for p in (part if isinstance(part, (list, tuple)) else [part]) if p is not None and len(p.v)]
        out = []
        for p in parts:
            p = p.copy()
            p.at.pop("sail", None)
            if bone or not p.w:
                p = p.skin(bone or self.R["hull"])
            p.at["rest"] = p.v * M
            f = np.array([1.0 if m in RAW or m.startswith("picture") else M for m in p.mats])
            p.uv = p.uv * np.repeat(f[p.mi], np.diff(p.fs))[:, None]
            p.v = self.rest(p.v)
            out.append(p)
        if out:
            self.bin.setdefault(label, []).extend(out)
        return self

    def build(self, collection=None):
        for label, ps in self.bin.items():
            for p in ps:                                        # a joined part needs its attributes everywhere
                p.at.setdefault("tint", np.zeros((len(p.v), 3)))
            super().add(join(ps), label)
        self.bin = {}
        if os.environ.get("BOATS_COUNT"):
            print("TRIS", {k: int((np.diff(p.fs) - 2).sum()) for k, p in self.parts.items()})
        super().build(collection)
        for label, p in self.parts.items():                     # wear is judged at real size, not at the size of the small model
            e, c = figure.curvature(p.scale(M / self.k / self.crisp))
            me = self.objects[label].data
            for n, x in (("edge", e), ("cav", c)):
                me.attributes[n].data.foreach_set("value", x.astype(np.float32))
        return self

    # ---- moving things
    def sail(self, parts, bones, gain=.6, label="sails", spread=.32):
        """binds a sail and what hangs on it to a group of sail bones (a key of RIGS[..]["sails"] or a list of bones), which are moved into the sail.
        gain: how much the loose cloth follows the bones (0-1)"""
        parts = [p for p in (parts if isinstance(parts, (list, tuple)) else [parts]) if p is not None and len(p.v)]
        bones = self.R["sails"][bones] if isinstance(bones, str) else bones
        n = len(bones)
        seat = [(.5, .5)] if n == 1 else [(.32, .5), (.68, .45)] if n == 2 else [(.3, .7), (.7, .62), (.5, .25)] if n == 3 else [(.3, .72), (.7, .28), (.7, .72), (.3, .28)] if n == 4 else \
            [(.25 + .5 * ((i * .618) % 1), (i + .5) / n) for i in range(n)]
        big = max((p for p in parts if "sail" in p.at), key=lambda p: len(p.v))
        for b, (u, v) in zip(bones, seat):
            q = big.at["sail"]
            self.put(b, big.v[np.argmin((q[:, 0] - u) ** 2 + (q[:, 1] - v) ** 2)])
        for p in parts:
            p = p.copy()
            if "sail" in p.at:
                q = p.at.pop("sail")
                W = np.stack([np.exp(-((q[:, 0] - u) ** 2 + (q[:, 1] - v) ** 2) / (2 * spread ** 2)) for u, v in seat], 1)
                W = W / W.sum(1, keepdims=True) * np.clip(q[:, 2] * gain, 0, 1)[:, None]
                p.w = {b: W[:, i] for i, b in enumerate(bones)}
                p.w[self.R["hull"]] = 1 - W.sum(1)
            self.add(p, label)
        return self

    def gun(self, part, side, i, at, mount=None, turn=0, label="guns"):
        """part: a gun modelled along +X, side "L" or "R", i: number from the bow; it points straight out of that side (turn: degrees towards the bow).
        Frigate, PrivateerA: the whole gun with its carriage recoils in the attack, origin on the deck. Caravel: the bones are swivel guns that hang 40 degrees down and rise to fire: V.gun(*swivel(...)), origin at the pivot.
        mount: what stays fast on the hull"""
        b = self.R["guns"][side][i]
        self.put(b, at)
        a = 90 - turn if side == "L" else turn - 90
        if mount is not None:
            self.add(mount.rot("z", a).move(*at), label)
        return self.add(part.rot("z", a).move(*at), label, b)

    def flag(self, part, label="flags"):
        """a flag made by flag(), as it shall fly in the animations: forwards (to = about (1, 0, 0), the ships run before the wind). It hangs down in the idle animation and waves in the run"""
        bs = self.R["flag"]
        if not bs or "sail" not in part.at:
            return self.add(part, label)
        q = part.at["sail"]
        n = len(bs)
        base = part.v[np.argmin(q[:, 0] + abs(q[:, 1] - .5) * .01)]
        p = part.rot("z", 180, base)                            # the animations turn the first bone by half a turn
        q = p.at.pop("sail")
        tip = p.v[np.argmin(1 - q[:, 0] + abs(q[:, 1] - .5) * .01)]
        for i, b in enumerate(bs):
            self.put(b, base + (tip - base) * i / n)
        f = np.clip(q[:, 0] * n, 0, n - 1)
        for i, b in enumerate(bs):
            p.w[b] = np.clip(1 - np.abs(f - i), 0, 1)
        return self.add(p, label)

    def man(self, part, at, turn=0, label="crew", bone=None):
        """puts a person (made at man's scale: 13 units high, feet at the origin, facing +X) on a place of the ship"""
        return self.add(part.scale(1 / M).rot("z", turn).move(*at), label, bone)


# ---------------------------------------------------------------- small helpers
def curve(rows, n=300):
    """smooth function through [(x, value), ...]; a number gives a constant"""
    if callable(rows):
        return rows
    if np.isscalar(rows):
        return lambda x: np.full(np.shape(x), float(rows))
    r = np.array(sorted(tuple(q) for q in rows), float)
    t = r if len(r) < 3 else spline_table(r, n)
    return lambda x: np.interp(x, t[:, 0], t[:, 1])


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vary(p, rng, amount=.12, hue=.03):
    """its own shade for one piece (works on every material)"""
    p = p.copy()
    p.at["tint"] = np.repeat((rng.normal(0, amount) + rng.normal(0, hue, 3))[None], len(p.v), 0)
    return p


def turned(p):
    """swaps the uv so that wood grain runs along a tube or sweep"""
    p = p.copy()
    p.uv = p.uv[:, ::-1].copy()
    return p


def resample(P, n):
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


# ---------------------------------------------------------------- materials
def _own(name, fn, raw=True):
    mat.define(name, fn)
    if raw:
        RAW.add(name)
    mat.make(name)
    return name


def _name(kind, *a):
    return kind + " " + "_".join(str(x) for x in a).replace(" ", "").replace("'", "")


def _xy(n, v):
    s = n.t.nodes.new("ShaderNodeSeparateXYZ")
    n.t.links.new(v, s.inputs[0])
    return s.outputs[0], s.outputs[1], s.outputs[2]


def _rand(n, a, b=0.0):
    return n.put("ShaderNodeTexWhiteNoise", {"noise_dimensions": "2D"}, 0, Vector=n.put("ShaderNodeCombineXYZ", X=a, Y=b))


def _near(n, x):
    """distance of x to the nearest whole number"""
    f = n.math("FRACT", x)
    return n.math("MINIMUM", f, n.math("SUBTRACT", 1.0, f))


def planks(c="#6b4a2e", painted=0.0, zones=(), wide=.25, long=6.0, vary=.2, wear=.3, dirt=.3, rough=.62, gloss=0.0, seam=1.0, nails=.55, wet=.5, streak=.35, wood="#7a6248", seed=0):
    """planked timber for uv = (metres along, plank number): every plank has its own shade, butts, seams, nails, streaks and a wet band at the waterline.
    c: colour; painted 0-1 hides the grain. zones: [(colour, painted), ...] laid where the attributes zone0, zone1, ... of the part are positive (crisp borders)"""
    name = _name("planks", c, painted, zones, wide, long, vary, wear, dirt, rough, gloss, seam, nails, wet, streak, wood, seed)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        row = n.math("FLOOR", y)
        fy = n.math("FRACT", y)
        lx = n.math("ADD", n.math("DIVIDE", x, long), n.math("MULTIPLY", _rand(n, row, seed + .5), 9.7))
        col_ = n.math("FLOOR", lx)
        r, r2 = _rand(n, row, n.math("ADD", col_, seed * 3.1)), _rand(n, n.math("ADD", row, 57.3), col_)
        gv = n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, .9), Y=n.math("ADD", n.math("MULTIPLY", y, wide * 26), n.math("MULTIPLY", r, 91)), Z=n.math("MULTIPLY", r2, 13))
        g1 = n.noise(1.0, 5, .62, vec=gv, dist=1.1)
        g2 = n.noise(1.0, 3, .6, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, 3.2), Y=n.math("MULTIPLY", y, wide * 150), Z=n.math("MULTIPLY", r, 33)))
        base, p = mat.rgb(c) + (1,), float(painted)
        for i, (zc, zp) in enumerate(zones):
            m = n.ramp(n.attr("zone%d" % i, "Fac"), -.012, .012)
            base = n.mix(m, base, mat.rgb(zc))
            p = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1.0, m), p), n.math("MULTIPLY", m, float(zp)))
        bare = n.math("SUBTRACT", 1.0, p)
        k = n.math("ADD", 1 - vary * .55, n.math("MULTIPLY", r, vary * 1.1))           # shade of each plank
        k = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", k, 1.0), n.math("ADD", .3, n.math("MULTIPLY", bare, .7))), 1.0)
        col = n.mix(1.0, base, k, "MULTIPLY")
        col = n.mix(n.math("MULTIPLY", n.ramp(g1, .3, .72), n.math("ADD", .12, n.math("MULTIPLY", bare, .5))), col, n.mix(1.0, col, (.42, .38, .35), "MULTIPLY"))
        col = n.mix(n.math("MULTIPLY", n.ramp(g2, .48, .72), n.math("MULTIPLY", bare, .45)), col, n.mix(1.0, col, (.4, .37, .35), "MULTIPLY"))
        big = n.noise(.33 / M, 5, .6, seed=seed)
        col = n.mix(n.ramp(big, .35, .75, 0, .35), col, n.mix(1.0, col, (.55, .52, .5), "MULTIPLY"))
        old = n.math("MULTIPLY", n.ramp(n.noise(1.0, 7, .72, vec=n.rest((.18, .18, .45), seed + 5)), .42, .72), n.math("MULTIPLY", p, .25 + wear * .5))
        col = n.mix(old, col, n.mix(.55, col, (.36, .30, .25)))      # sun and salt make paint pale
        if wear:                                                # rubbed edges and flaked paint show grey wood
            ch = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .35), n.ramp(n.noise(5, 6, .75, seed=seed + 4), .35, .6))
            fl = n.math("MULTIPLY", n.ramp(n.math("ADD", n.math("MULTIPLY", g2, .5), n.math("MULTIPLY", n.noise(.9, 6, .7, seed=seed + 8), .6)), .585, .66), n.math("MULTIPLY", p, .85))
            col = n.mix(n.math("MULTIPLY", n.math("MAXIMUM", ch, fl), wear), col, n.mix(1.0, mat.rgb(wood) + (1,), n.math("ADD", .7, n.math("MULTIPLY", g1, .6)), "MULTIPLY"))
        d = n.math("MULTIPLY", n.math("MINIMUM", fy, n.math("SUBTRACT", 1.0, fy)), wide)
        b = n.math("MULTIPLY", _near(n, lx), long)
        gap = n.math("MULTIPLY", n.math("MAXIMUM", n.ramp(d, .014, .004), n.ramp(b, .01, .003)), n.math("SUBTRACT", 1.0, n.math("MULTIPLY", p, .55)))
        col = n.mix(n.math("MULTIPLY", gap, .8 * seam), col, (.012, .010, .008))
        h = n.math("ADD", n.math("MULTIPLY", gap, -1.0 * seam), n.math("MULTIPLY", n.math("MULTIPLY", g2, bare), .35))
        if nails:
            a = n.math("MULTIPLY", _near(n, n.math("DIVIDE", x, nails)), nails)
            e = n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("ABSOLUTE", n.math("SUBTRACT", fy, .5)), .28)), wide)
            q = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", a, a), n.math("MULTIPLY", e, e)))
            v = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", p, .8))
            col = n.mix(n.math("MULTIPLY", n.ramp(q, .055, .008, 0, .45), v), col, (.03, .02, .014))
            col = n.mix(n.math("MULTIPLY", n.ramp(q, .016, .012, 0, .8), v), col, (.02, .016, .014))
        if streak:
            s = n.noise(1.0, 5, .7, vec=n.rest((.5, .5, .035), seed + 2))
            col = n.mix(n.math("MULTIPLY", n.ramp(s, .5, .78), streak), col, n.mix(1.0, col, (.36, .31, .27), "MULTIPLY"))
            t = n.noise(1.0, 5, .7, vec=n.rest((.7, .7, .05), seed + 9))
            col = n.mix(n.math("MULTIPLY", n.ramp(t, .6, .82), streak * .4), col, (.42, .40, .36))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .65), col, n.mix(1.0, col, (.2, .18, .16), "MULTIPLY"))
        ro = n.math("ADD", n.math("ADD", rough - .12, n.math("MULTIPLY", g1, .2)), n.math("MULTIPLY", gap, .2))
        if wet:
            z = _xy(n, n.attr("rest"))[2]
            z = n.math("ADD", n.math("DIVIDE", z, M), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(.25, 4, .6), .5), .5))
            w = n.ramp(z, .42, .12, 0, wet)
            col = n.mix(w, col, n.mix(1.0, col, (.30, .30, .26), "MULTIPLY"))
            col = n.mix(n.ramp(z, .16, -.05, 0, wet * .8), col, (.035, .045, .022))
            ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", w, .5), clamp=True)
        col = mat.grime(n, col, dirt * .5, seed)
        nm_ = n.bump(h, .8, .06)
        return n.finish(col, ro, 0, nm_, Specular_IOR_Level=.4, Coat_Weight=gloss, Coat_Roughness=.12)
    return _own(name, fn)


def adzed(c="#5a3a26", painted=0.0, size=.16, zones=(), depth=1.0, wear=.35, wet=.5, cracks=.5, dirt=.35, rough=.62, wood="#6b5038", seed=0):
    """one-piece timber worked with the adze (dugouts, big carvings) for uv = metres along, metres across: facets, long grain, drying cracks. zones as in planks()"""
    name = _name("adzed", c, painted, size, zones, depth, wear, wet, cracks, dirt, rough, wood, seed)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        g1 = n.noise(1.0, 6, .62, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, .7), Y=n.math("MULTIPLY", y, 9), Z=seed), dist=.9)
        g2 = n.noise(1.0, 4, .6, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, 2.5), Y=n.math("MULTIPLY", y, 60), Z=seed))
        base, p = mat.rgb(c) + (1,), float(painted)
        for i, (zc, zp) in enumerate(zones):
            m = n.ramp(n.attr("zone%d" % i, "Fac"), -.012, .012)
            base = n.mix(m, base, mat.rgb(zc))
            p = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1.0, m), p), n.math("MULTIPLY", m, float(zp)))
        bare = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", p, .7))
        col = n.mix(n.math("MULTIPLY", n.ramp(g1, .35, .75), n.math("MULTIPLY", bare, .6)), base, n.mix(1.0, base, (.42, .38, .35), "MULTIPLY"))
        col = n.mix(n.math("MULTIPLY", n.ramp(g2, .5, .75), n.math("MULTIPLY", bare, .4)), col, n.mix(1.0, col, (.45, .40, .36), "MULTIPLY"))
        old = n.noise(1.0, 7, .7, vec=n.rest((.16, .16, .3), seed + 5))
        col = n.mix(n.math("MULTIPLY", n.ramp(old, .42, .74), wear), col, n.mix(.5, col, mat.rgb(wood)))
        ch = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .3), n.ramp(n.noise(5, 6, .75, seed=seed + 4), .35, .6))
        col = n.mix(n.math("MULTIPLY", ch, wear), col, mat.shade(mat.rgb(wood), 1.2))
        v = n.put("ShaderNodeCombineXYZ", X=n.math("DIVIDE", x, size * 3.2), Y=n.math("DIVIDE", y, size), Z=0.0)
        f = n.put("ShaderNodeTexVoronoi", {"feature": "SMOOTH_F1"}, 0, Vector=v, Scale=1.0, Randomness=.85, Smoothness=.25)
        ck = n.noise(1.0, 2, .5, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, .35), Y=n.math("MULTIPLY", y, 7), Z=seed + 3), dist=.6)
        ck = n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", ck, .5)), .012, .002), cracks)
        col = n.mix(n.math("MULTIPLY", ck, .85), col, (.02, .014, .01))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .35), .75), col, n.mix(1.0, col, (.18, .15, .13), "MULTIPLY"))
        ro = n.math("ADD", rough - .1, n.math("MULTIPLY", g1, .2))
        if wet:
            z = n.math("ADD", n.math("DIVIDE", _xy(n, n.attr("rest"))[2], M), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(.25, 4, .6), .5), .25))
            w = n.ramp(z, .24, .05, 0, wet)
            col = n.mix(w, col, n.mix(1.0, col, (.36, .34, .30), "MULTIPLY"))
            ro = n.math("SUBTRACT", ro, n.math("MULTIPLY", w, .5), clamp=True)
        col = mat.grime(n, col, dirt * .5, seed)
        h = n.math("ADD", n.math("MULTIPLY", f, .45 * depth), n.math("ADD", n.math("MULTIPLY", ck, -1.0), n.math("MULTIPLY", g2, .12)))
        return n.finish(col, ro, 0, n.bump(h, .7, .12), Specular_IOR_Level=.4)
    return _own(name, fn)


def carved(c="#5a2418", deep="#1a0f0b", lines=3, step=.045, wear=.4, light=None, rough=.5, seed=0):
    """carved ribbons for uv = (metres along, part of the breadth 0-1): parallel ridges with rows of notches between them (Maori, Pacific and Northwest Coast work). light: colour rubbed on the ridges"""
    name = _name("carved", c, deep, lines, step, wear, light, rough, seed)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        cc = mat.rgb(c)
        r = n.math("MULTIPLY", _near(n, n.math("MULTIPLY", y, float(lines))), 2.0)              # 0 in the groove, 1 on the ridge
        k = n.math("FRACT", n.math("DIVIDE", x, step))
        nt = n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", k, n.math("ADD", .3, n.math("MULTIPLY", r, .4)))), .22, .06), n.ramp(r, .25, .5))
        gr = n.ramp(r, .30, .08)
        col = n.mix(n.ramp(n.noise(.8, 5, .65, seed=seed), .3, .7), mat.shade(cc, .8), mat.shade(cc, 1.2))
        ed = n.math("MULTIPLY", n.ramp(r, .6, .95), n.ramp(n.noise(3, 5, .7, seed=seed + 1), .3, .65))
        col = n.mix(n.math("MULTIPLY", ed, wear), col, mat.rgb(light) if light else mat.shade(cc, 2.0))
        col = n.mix(n.math("MULTIPLY", n.math("MAXIMUM", gr, nt), .85), col, mat.rgb(deep))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .35), .6), col, mat.rgb(deep))
        h = n.math("SUBTRACT", r, n.math("ADD", n.math("MULTIPLY", nt, .8), gr))
        return n.finish(col, rough, 0, n.bump(h, .8, .08), Specular_IOR_Level=.4)
    return _own(name, fn)


def reed(c="#9c8654", wet=.85, old=.35, rough=.72, seed=0):
    """papyrus, totora, palm ribs or cane for uv = metres along, metres across: fibres, brown spots, soaked and mossy at the waterline"""
    name = _name("reed", c, wet, old, rough, seed)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        cc = mat.rgb(c)
        g = n.noise(1.0, 4, .6, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, 1.6), Y=n.math("MULTIPLY", y, 190), Z=seed))
        b = n.noise(1.0, 5, .65, vec=n.put("ShaderNodeCombineXYZ", X=n.math("MULTIPLY", x, 5), Y=n.math("MULTIPLY", y, 35), Z=seed + 3))
        col = n.mix(n.ramp(g, .3, .7), mat.shade(cc, .74), mat.shade(cc, 1.14))
        col = n.mix(n.math("MULTIPLY", n.ramp(b, .55, .75), .6), col, mat.shade(mat.rgb("#6b4c2b"), .8))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(.35 / M, 5, .65, seed=seed + 5), .4, .7), old), col, mat.rgb("#6f6147"))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .7), col, n.mix(1.0, col, (.25, .2, .14), "MULTIPLY"))
        ro = rough
        if wet:
            z = n.math("ADD", n.math("DIVIDE", _xy(n, n.attr("rest"))[2], M), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(.45, 4, .6), .5), .2))
            w = n.ramp(z, .27, .07, 0, wet)
            col = n.mix(w, col, n.mix(1.0, col, (.42, .36, .25), "MULTIPLY"))
            col = n.mix(n.ramp(z, .06, -.04, 0, wet * .7), col, (.03, .04, .018))
            ro = n.math("SUBTRACT", rough, n.math("MULTIPLY", w, .4))
        return n.finish(col, ro, 0, n.bump(g, .5, .03), Specular_IOR_Level=.35)
    return _own(name, fn)


def rope_mat(c="#8d774f", strands=3, dark=.45):
    """twisted rope for uv = (part of the way round, length / pitch), as line() and lash() make it"""
    name = _name("ropeline", c, strands, dark)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        s = _near(n, n.math("ADD", n.math("MULTIPLY", x, float(strands)), y))
        cc = mat.rgb(c)
        col = n.mix(n.ramp(s, .0, .3), mat.shade(cc, 1 - dark * 1.4), mat.shade(cc, 1.12))
        col = n.mix(n.ramp(n.noise(.6, 4, .6), .3, .7, 0, .5), col, mat.shade(cc, .62))
        return n.finish(col, .9, 0, n.bump(n.ramp(s, 0, .4), .8, .03))
    return _own(name, fn)


def sailcloth(c="#cbbd9c", kind="canvas", cloth=.62, across=False, glow=.35, stain=.45, piece=(1.1, 1.6), seed=0, stripes=None):
    """sail material for uv in metres (x along the foot, y up). kind "canvas": sewn cloths of the width `cloth` (across=True: lying cloths); "mat": plaited matting sewn of pieces.
    glow: how much light shines through; stripes: a second colour for every other cloth"""
    name = _name("sail", c, kind, cloth, across, glow, stain, piece, seed, stripes)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        a, b = (y, x) if across else (x, y)
        cc = mat.rgb(c)
        if kind == "mat":
            pw, ph = piece
            j = n.math("FLOOR", n.math("DIVIDE", b, ph))
            aa = n.math("ADD", n.math("DIVIDE", a, pw), n.math("MULTIPLY", n.math("MODULO", j, 2.0), .5))
            i = n.math("FLOOR", aa)
            r = _rand(n, i, n.math("ADD", j, seed * 7.0))
            ed = n.math("MINIMUM", n.math("MULTIPLY", _near(n, aa), pw), n.math("MULTIPLY", _near(n, n.math("DIVIDE", b, ph)), ph))
            st = .035                                           # strips of the weave
            u, v = n.math("DIVIDE", a, st), n.math("DIVIDE", b, st)
            od = n.math("MODULO", n.math("ABSOLUTE", n.math("ADD", n.math("FLOOR", u), n.math("FLOOR", v))), 2.0)
            hu, hv = n.math("SINE", n.math("MULTIPLY", n.math("FRACT", u), math.pi)), n.math("SINE", n.math("MULTIPLY", n.math("FRACT", v), math.pi))
            we = n.math("ADD", n.math("MULTIPLY", od, hu), n.math("MULTIPLY", n.math("SUBTRACT", 1.0, od), hv))
            rs = _rand(n, n.math("ADD", n.math("MULTIPLY", n.math("FLOOR", u), od), n.math("MULTIPLY", n.math("SUBTRACT", 1.0, od), 400.0)), n.math("MULTIPLY", n.math("FLOOR", v), n.math("SUBTRACT", 1.0, od)))
            f = n.math("ADD", n.math("ADD", .82, n.math("MULTIPLY", r, .2)), n.math("MULTIPLY", n.math("SUBTRACT", rs, .5), .3))
            col = n.mix(1.0, cc + (1,), f, "MULTIPLY")
            col = n.mix(n.ramp(we, .5, .0, 0, .6), col, mat.shade(cc, .3))
            seam = n.ramp(ed, .035, .02)
            h = n.math("ADD", n.math("MULTIPLY", we, .5), n.math("MULTIPLY", seam, .6))
            col = n.mix(n.math("MULTIPLY", n.ramp(ed, .012, .004), .8), col, mat.shade(cc, .25))
        else:
            i = n.math("FLOOR", n.math("DIVIDE", a, cloth))
            ed = n.math("MULTIPLY", _near(n, n.math("DIVIDE", a, cloth)), cloth)
            r = _rand(n, i, seed + .5)
            col = n.mix(1.0, cc + (1,), n.math("ADD", .93, n.math("MULTIPLY", r, .12)), "MULTIPLY")
            if stripes:
                col = n.mix(n.math("MODULO", n.math("ABSOLUTE", i), 2.0), col, n.mix(1.0, mat.rgb(stripes) + (1,), n.math("ADD", .88, n.math("MULTIPLY", r, .2)), "MULTIPLY"))
            seam = n.ramp(ed, .032, .026)
            st = n.math("MULTIPLY", n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", ed, .022)), .006, .002), n.ramp(_near(n, n.math("DIVIDE", b, .05)), .1, .2))
            col = n.mix(n.math("MULTIPLY", seam, .3), col, n.mix(1.0, col, (.62, .58, .52), "MULTIPLY"))
            col = n.mix(n.math("MULTIPLY", st, .5), col, mat.shade(cc, .35))
            h = n.math("ADD", n.math("MULTIPLY", seam, .5), n.math("MULTIPLY", n.noise(9, 4, .7), .35))
        s1, s2 = n.noise(1.0, 5, .55, vec=n.rest((.03, .03, .012), seed + 1)), n.noise(1.0, 7, .7, vec=n.rest((.35, .35, .07), seed + 2))
        col = n.mix(n.math("MULTIPLY", n.ramp(s1, .35, .75), stain), col, n.mix(1.0, col, (.70, .62, .50), "MULTIPLY"))
        col = n.mix(n.math("MULTIPLY", n.ramp(s2, .52, .8), stain * .7), col, n.mix(1.0, col, (.62, .56, .47), "MULTIPLY"))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .35), col, n.mix(1.0, col, (.45, .4, .35), "MULTIPLY"))
        nm_ = n.bump(n.noise(.5, 5, .6, dist=.5, seed=seed + 3), .25, .5, n.bump(h, .5, .05))
        m = n.finish(col, .85, 0, nm_, Specular_IOR_Level=.2, Sheen_Weight=.1)
        if glow:                                                # light shining through
            tr = n.put("ShaderNodeBsdfTranslucent", Color=n.mix(1.0, col, (1.0, .9, .74), "MULTIPLY"), Normal=nm_)
            n.t.links.new(n.put("ShaderNodeMixShader", None, 0, i0=glow, i1=n.shader.outputs[0], i2=tr), n.out.inputs[0])
        return m
    return _own(name, fn)


# ---------------------------------------------------------------- timbers and ropes
def prism(P, outline, mt="oak", up=(0, 0, 1), scale=None, caps=True, twist=0.0):
    """drags an outline with sharp corners (counter-clockwise: side, up) along points: smooth along the piece, crisp across; the grain runs along"""
    P, o = np.asarray(P, float), np.asarray(outline, float)
    T, S, N = frames(P, up)
    sc = np.ones((len(P), 2)) if scale is None else np.asarray(scale, float).reshape(len(P), -1) * np.ones((1, 2))
    a = np.linspace(0, math.radians(twist), len(P)) if np.isscalar(twist) else np.radians(twist)
    x, y = o[None, :, 0] * sc[:, :1], o[None, :, 1] * sc[:, 1:]
    x, y = x * np.cos(a)[:, None] - y * np.sin(a)[:, None], x * np.sin(a)[:, None] + y * np.cos(a)[:, None]
    Q = P[:, None] + S[:, None] * x[..., None] + N[:, None] * y[..., None]
    n, m = len(P), len(o)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    e = np.linalg.norm(np.roll(o, -1, 0) - o, axis=1)
    A = np.concatenate([[0], np.cumsum(e)])
    j2 = (np.arange(m) + 1) % m
    V = np.stack([Q, Q[:, j2]], 2)                              # n, m, 2: every side has its own points
    ix = np.arange(n * m * 2).reshape(n, m, 2)
    F = np.stack([ix[:-1, :, 0], ix[:-1, :, 1], ix[1:, :, 1], ix[1:, :, 0]], -1).reshape(-1, 4)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    uv = np.stack([np.stack([L[i], A[j]], -1), np.stack([L[i], A[j + 1]], -1), np.stack([L[i + 1], A[j + 1]], -1), np.stack([L[i + 1], A[j]], -1)], 2).reshape(-1, 2)
    p = Part(V.reshape(-1, 3), F, uv=uv, mat=mt)
    if caps:
        for k, ring_ in ((0, np.arange(m)[::-1]), (n - 1, np.arange(m))):
            c = Part(Q[k], [tuple(ring_.tolist())], mat=mt, smooth=False)
            c.uv = o[c.lv]
            p = p + c
    return p


def squared(w, h, cut=.18):
    """outline of a squared timber with chamfered edges"""
    w, h, c = w / 2, h / 2, min(w, h) * cut
    return np.array([(w, -h + c), (w, h - c), (w - c, h), (-w + c, h), (-w, h - c), (-w, -h + c), (-w + c, -h), (w - c, -h)])


def timber(P, w, h=None, mt="oak", up=(0, 0, 1), cut=.18, scale=None, caps=True, twist=0.0):
    """squared beam along points (metres): w across, h along `up`"""
    P = np.asarray(P, float)
    return prism(P, squared(w, w if h is None else h, cut), mt, up, scale, caps, twist)


def stick(P, w, h=None, mt="oak", up=(0, 0, 1)):
    """thin square bar without ends, for lattices and small rails (8 triangles)"""
    w, h = w / 2, (w if h is None else h) / 2
    return prism(P, [(w, -h), (w, h), (-w, h), (-w, -h)], mt, up, caps=False)


def wrap(part, A, B, x=0.0, h=None):
    """lays a flat part (x to the right, y up, z towards you) on the wall between the lines A (bottom) and B (top), both given from left to right as you look at it; x: metres along A; h: metres of y between A and B"""
    p = part.copy()
    A, B = resample(A, 60), resample(B, 60)
    L = np.linalg.norm(np.diff(A, axis=0), axis=1).sum()
    h = h or float(np.linalg.norm(B - A, axis=1).mean())
    t, g = np.clip((p.v[:, 0] + x) / L, -.02, 1.02) * 59, p.v[:, 1] / h
    f = lambda Q: np.stack([np.interp(t, np.arange(60), Q[:, i]) for i in range(3)], 1)
    N = np.cross(np.gradient(A + B, axis=0), B - A)
    p.v = f(A) * (1 - g)[:, None] + f(B) * g[:, None] + unit(f(N)) * p.v[:, 2:3]
    return p


def spar(P, r, mt="pine", seg=10, n=None, knob=False):
    """round pole along points (two are enough); r: a number, (start, end), (start, middle, end) or one per point"""
    P = np.asarray(P, float)
    if n or len(P) == 2:
        P = resample(P, n or 6)
    r = np.atleast_1d(np.asarray(r, float))
    r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(r)), r)
    T = unit(np.gradient(P, axis=0))
    P = np.concatenate([[P[0] - T[0] * r[0] * .25], P, [P[-1] + T[-1] * r[-1] * .25]])      # rounded ends
    r = np.concatenate([[r[0] * .7], r, [r[-1] * .7]])
    return turned(tube(P, r, seg, mt))


def bamboo(P, r=.04, node=.38, mt="bamboo", seg=7, taper=.75):
    """bamboo pole with nodes"""
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    k = max(2, int(L / node))
    t = np.concatenate([[0]] + [[(i + .5) / k - .012 / L, (i + .5) / k, (i + .5) / k + .012 / L] for i in range(k)] + [[1]])
    f = np.concatenate([[1]] + [[1.0, 1.16, 1.0]] * k + [[1]]) * (1 + (taper - 1) * t)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    Q = np.stack([np.interp(t * L, s, P[:, i]) for i in range(3)], 1)
    return turned(tube(Q, r * f, seg, mt))


def line(P, r=.018, sag=0.0, mt=None, seg=5, n=None):
    """rope through points (metres). Two points: it hangs through by sag (part of its length)"""
    P = np.asarray(P, float)
    if len(P) == 2:
        t = np.linspace(0, 1, n or (9 if sag else 3))[:, None]
        L = np.linalg.norm(P[1] - P[0])
        P = P[0] + (P[1] - P[0]) * t - np.array([0, 0, 1.0]) * 4 * sag * L * t * (1 - t)
    elif n:
        P = path(P, n)
    p = tube(P, r, seg, mt or rope_mat())
    p.uv = p.uv / (2 * math.pi * r, 2 * math.pi * r * 1.4)
    return p


def lash(at, axis, r, wide=.12, rope=.016, mt=None, seg=5, turns=None, squash=1.0):
    """turns of rope round something of radius r; axis: direction of that thing; squash flattens it along the second side direction"""
    F = frame(axis)
    k = turns or max(2, int(wide / (rope * 2.0)))
    a = np.linspace(0, k * 2 * np.pi, k * 11 + 1)
    P = np.asarray(at, float) + F[:, 0] * ((a / a[-1] - .5) * (wide - rope * 2))[:, None] + (F[:, 1] * np.cos(a)[:, None] + F[:, 2] * np.sin(a)[:, None] * squash) * (r + rope * .75)
    return line(P, rope, mt=mt, seg=seg)


def band(at, axis, r, wide=.06, thick=.014, mt="rope", seg=8):
    """cheap lashing or ring round a pole (for places that are seen from far)"""
    p = lathe([(r, -wide / 2), (r + thick, -wide * .3), (r + thick, wide * .3), (r, wide / 2)], seg, mt)
    m = np.eye(4)
    F = frame(axis)
    m[:3, :3], m[:3, 3] = np.stack([F[:, 1], F[:, 2], F[:, 0]], 1), at
    return p.xf(m)


def coil(at, r=.3, rope=.025, turns=5, layers=2, mt=None):
    """a coil of rope lying flat"""
    out = []
    for k in range(layers):
        a = np.linspace(0, turns * 2 * np.pi, turns * 11)
        q = r * (.42 + .58 * a / a[-1]) * (1 - .06 * k)
        out.append(line(np.stack([np.cos(a + k) * q, np.sin(a + k) * q, 0 * a + rope * (1 + 1.8 * k)], 1), rope, mt=mt, seg=4))
    return join(out).move(*at)


def block(at, axis=(0, 0, 1), size=.22, mt="wood #5a3a20", side=(0, 1, 0)):
    """pulley block with a sheave and its strop; axis: direction of the pull"""
    F = frame(axis, side)
    s = size
    p = lathe([(0, -.5 * s), (.24 * s, -.42 * s), (.38 * s, 0), (.24 * s, .42 * s), (0, .5 * s)], 8, mt).scale((1, .55, 1))
    p = p + cyl(.09 * s, .46 * s, 6, "iron", "y").move(0, -.23 * s, 0)
    a = np.linspace(0, 2 * np.pi, 9)
    p = p + line(np.stack([np.sin(a) * .41 * s, 0 * a, np.cos(a) * .58 * s], 1), .035 * s, seg=4)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([F[:, 1], F[:, 2], F[:, 0]], 1), at
    return p.xf(m)


def tackle(a, b, r=.016, size=.2, parts=3, mt=None):
    """two blocks and the rope running between them"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    F = frame(d)
    out = [block(a + d * size * .6, d, size), block(b - d * size * .6, -d, size)]
    for k in range(parts):
        o = F[:, 1] * (k - (parts - 1) / 2) * size * .3
        out.append(line([a + d * size * .8 + o, b - d * size * .8 + o], r, mt=mt))
    return join(out)


# ---------------------------------------------------------------- planked skins and hulls
def planked(S, n=12, mt="oak", inner=None, th=.05, groove=.012, lap=0.0, nt=60, holes=(), fine=None, zones=(), out=1, clamp=None, rims=True, width=None):
    """planks over a surface S(t, g) -> points (len t, len g, 3); t runs along the planks, g across them (0-1). Outside is where g x t points (t forward, g up: the left side), out=-1 turns it.
    n planks; th thickness; groove depth of the seams; lap > 0: clinker, each plank overlaps the next lower one by that thickness; inner: material of the inside (None = no inside);
    holes: [(t0, t1, first plank, last plank + 1)] cut out; fine: (first, last) planks with modelled seams, the others flat; zones: functions of points -> signed distance (see planks()). uv: metres, plank number"""
    base = list(np.linspace(0, 1, nt))
    ed = sorted({round(q, 6) for h in holes for q in h[:2]})
    t = np.array(sorted([b for b in base if all(abs(b - e) > .3 / nt for e in ed) or b in (0, 1)] + ed))
    G, D, V, step = [], [], [], []
    for j in range(n):
        f = fine is None or fine[0] <= j < fine[1]
        q = ([(0, lap), (.5, lap * .55), (.985, lap * .1)] if f else [(0, lap * .5)]) if lap else [(0, -groove), (.09, 0), (.91, 0)] if f else [(0, -groove * .5)]
        for a, d in q:
            G.append((j + a) / n), D.append(d), V.append(j + min(a, .999) + (.001 if a == 0 else 0)), step.append(False)
        step[-1] = bool(lap)
    G.append(1.0), D.append(0), V.append(n - .001)
    G, D, V = np.array(G), np.array(D), np.array(V)
    if D[0] < 0:
        D[0] = 0
    e = 1e-3
    P = S(t, G)
    A = S(np.clip(t + e, 0, 1), G) - S(np.clip(t - e, 0, 1), G)
    B = S(t, np.clip(G + e, 0, 1)) - S(t, np.clip(G - e, 0, 1))
    N = unit(np.cross(B, A)) * out
    for bad in np.argwhere(~(np.linalg.norm(N, axis=2) > .5)):  # degenerate points take the neighbour's direction
        i, k = bad
        N[i, k] = N[min(max(i, 1), len(t) - 2), min(max(k, 1), len(G) - 2)]
    cl = clamp or (lambda Q: Q)
    Po, Pi = cl(P + N * D[None, :, None]), cl(P - N * th)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, len(G) // 2], axis=0), axis=1))])
    keep = np.ones((len(t) - 1, len(G) - 1), bool)
    tm, vm = (t[1:] + t[:-1]) / 2, (G[1:] + G[:-1]) / 2 * n
    for t0, t1, j0, j1 in holes:
        keep[np.ix_((tm > t0) & (tm < t1), (vm > j0) & (vm < j1))] = False
    nt_, ng = len(t), len(G)
    ix = np.arange(nt_ * ng).reshape(nt_, ng)
    i, k = np.nonzero(keep)
    F = np.stack([ix[i, k], ix[i, k + 1], ix[i + 1, k + 1], ix[i + 1, k]], 1)
    va, vb = V[k], np.where(np.floor(V[k + 1]) > np.floor(V[k]), np.floor(V[k]) + .999, V[k + 1])
    uv = np.stack([np.stack([L[i], va], 1), np.stack([L[i], vb], 1), np.stack([L[i + 1], vb], 1), np.stack([L[i + 1], va], 1)], 1)
    if out < 0:
        F, uv = F[:, ::-1], uv[:, ::-1]
    p = Part(Po.reshape(-1, 3), F, uv=uv.reshape(-1, 2), mat=mt)
    p.sm = ~np.array(step)[k] if lap else p.sm
    for z, fn in enumerate(zones):
        p.at["zone%d" % z] = np.asarray(fn(P.reshape(-1, 3)), float)
    parts = [p]
    if inner:                                                   # inside: one face per plank
        ks = np.array([k for k in range(ng) if abs(G[k] * n - round(G[k] * n)) < 1e-6])
        Q = Pi[:, ks]
        m = keep[:, ks[:-1] + (0 if not len(ks) else 0)]
        iy = np.arange(nt_ * len(ks)).reshape(nt_, len(ks))
        i, k = np.nonzero(m)
        F = np.stack([iy[i + 1, k], iy[i + 1, k + 1], iy[i, k + 1], iy[i, k]], 1)
        uv = np.stack([np.stack([L[i + 1], k + .001], 1), np.stack([L[i + 1], k + .999], 1), np.stack([L[i], k + .999], 1), np.stack([L[i], k + .001], 1)], 1)
        if out < 0:
            F, uv = F[:, ::-1], uv[:, ::-1]
        q = Part(Q.reshape(-1, 3), F, uv=uv.reshape(-1, 2), mat=inner)
        parts.append(q)
    if rims:
        K = np.pad(keep, 1)
        R = []
        c = K[1:-1, 1:-1]
        for di, dk in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i, k = np.nonzero(c & ~K[1 + di:K.shape[0] - 1 + di, 1 + dk:K.shape[1] - 1 + dk])
            if di:
                a = ix[i + (di > 0), k]
                b = ix[i + (di > 0), k + 1]
            else:
                a = ix[i, k + (dk > 0)]
                b = ix[i + 1, k + (dk > 0)]
            f = np.stack([a, b, b + nt_ * ng, a + nt_ * ng], 1)
            R.append(f if (di > 0 or dk < 0) == (out > 0) else f[:, ::-1])
        R = np.concatenate(R)
        r = Part(np.concatenate([Po.reshape(-1, 3), Pi.reshape(-1, 3)]), R, mat=mt, smooth=False)
        r.uv = np.stack([np.tile(np.repeat(L, ng), 2)[r.lv], np.tile(np.array([.2, .3, .7, .8]), len(R))], 1)
        for z, fn in enumerate(zones):
            r.at["zone%d" % z] = np.asarray(fn(r.v), float)
        parts.append(r.keep(np.linalg.norm(np.cross(r.v[R[:, 1]] - r.v[R[:, 0]], r.v[R[:, 3]] - r.v[R[:, 0]]), axis=1) > 1e-9))
    return join(parts)


def wall(A, B, n=8, mt="oak", inner=None, th=.05, nt=None, holes=(), out=1, zones=(), groove=.01, lap=0.0, bulge=0.0):
    """planked wall between the bottom line A and the top line B (points, metres), planks along the lines. Holes: [(from, to along the wall in metres, first plank, last plank + 1)]. Outside: left of the way when A runs forward"""
    A, B = resample(A, 80) if len(A) > 2 else np.asarray(A, float), resample(B, 80) if len(B) > 2 else np.asarray(B, float)
    a, b = np.linspace(0, 1, len(A)), np.linspace(0, 1, len(B))
    L = np.linalg.norm(np.diff(A, axis=0), axis=1).sum()

    def S(t, g):
        P, Q = (np.stack([np.interp(t, w, X[:, i]) for i in range(3)], 1) for w, X in ((a, A), (b, B)))
        R = P[:, None] + (Q - P)[:, None] * np.asarray(g)[None, :, None]
        if bulge:
            d = unit(np.cross(Q - P, np.gradient(P, axis=0) if len(P) > 2 else (P[-1] - P[0])[None]))
            R = R + d[:, None] * (np.sin(np.pi * np.asarray(g)) * bulge)[None, :, None] * out
        return R
    return planked(S, n, mt, inner, th, groove, lap, nt or max(2, min(60, int(L / .35)) if len(A) > 2 or holes else 2), [(h[0] / L, h[1] / L, h[2], h[3]) for h in holes], None, zones, out)


class Hull:
    """The lines of a boat, read from a plan in metres. Everything else hangs on them: h.shell(), h.deck(), h.rail(), h.wale(), h.on(part, x, z) ..."""

    def __init__(self, stern, stem, sheer, keel, beam, full=2.2, floor=0.0, rise=0.0, tumble=0.0, thick=.09):
        """stern, stem: side view of the two ends [(x, z), ...] from the keel up to the top edge (raked, curved, upright)
        sheer, keel: heights of the top edge and of the bottom between the ends [(x, z), ...]
        beam: half breadth [(x, y), ...]; more than 0 at an end makes a flat end (transom, junk bow)
        full: roundness of the cross-section, a number or [(x, p)]: 1 = V, 2 = half ellipse, 4 = nearly a box, below 1 = hollow
        floor: flat bottom as a part of the breadth; rise: slope of that floor; tumble: how much narrower the top edge is (negative: flaring)"""
        f = lambda e: curve([((z - e[0][1]) / (e[-1][1] - e[0][1]), x) for x, z in e])
        self.X0, self.X1 = f(stern), f(stem)
        ins = lambda rows, a, b: curve([a] + [r for r in rows if a[0] + 1e-6 < r[0] < b[0] - 1e-6] + [b])
        self.zs, self.zk = ins(sheer, tuple(stern[-1]), tuple(stem[-1])), ins(keel, tuple(stern[0]), tuple(stem[0]))
        self.b, self.p, self.f, self.r, self.tu = (curve(q) for q in (beam, full, floor, rise, tumble))
        self.th, self.x0, self.x1 = thick, stern[-1][0], stem[-1][0]

    # ---- the surface
    def xz(self, t, s):
        """t 0 stern - 1 bow, s 0 keel - 1 top edge -> x, z"""
        a, b, c, d = self.X0(s), self.X1(s), self.X0(0.), self.X0(1.)
        k, h = self.zk(c + (self.X1(0.) - c) * t), self.zs(d + (self.X1(1.) - d) * t)
        return a + (b - a) * t, k + (h - k) * s, k, h

    def _form(self, t):
        d = self.X0(1.)
        x = d + (self.X1(1.) - d) * t
        _, _, k, h = self.xz(t, 0 * t)
        b, f, p, u = self.b(x), np.clip(self.f(x), 0, .98), self.p(x), self.tu(x)
        return b, f, p, u, np.clip(self.r(x) * f * b / np.maximum(h - k, 1e-3), 0, .9)

    def half(self, t, s):
        """half breadth at t, s"""
        b, f, p, u, sf = self._form(t)
        q = np.clip((s - sf) / (1 - sf), 0, 1)
        lo = np.where(sf > 1e-6, np.clip(s / np.maximum(sf, 1e-6), 0, 1), 1)
        return b * np.where(s < sf, f * lo, f + (1 - f) * (1 - (1 - q) ** p) ** (1 / p)) * (1 - u * smooth(s, .4, 1))

    def S(self, t, g):
        """left side: t along, g = part of the way round from keel to top edge (planks run at constant g)"""
        t, g = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(g, float))
        b, f, p, u, sf = (q[:, None] for q in self._form(t))
        a, w = np.linspace(0, 1, 7)[None, :-1], np.linspace(0, np.pi / 2, 48)[None]
        s = np.concatenate([sf * a, sf + (1 - sf) * (1 - np.abs(np.cos(w)) ** (2 / p))], 1)
        y = np.concatenate([b * f * a, b * (f + (1 - f) * np.sin(w) ** (2 / p))], 1) * (1 - u * smooth(s, .4, 1))
        x, z, _, _ = self.xz(t[:, None] * np.ones_like(s), s)
        c = np.concatenate([0 * t[:, None], np.cumsum(np.hypot(np.diff(y, axis=1), np.diff(z, axis=1)), 1)], 1)
        c = c / c[:, -1:]
        out = np.zeros((len(t), len(g), 3))
        for i in range(len(t)):
            out[i] = np.stack([np.interp(g, c[i], q[i]) for q in (x, y, z)], 1)
        return out

    def ts(self, x, z):
        """t, s of the place at x, z"""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        s = np.full(x.shape, .5)
        for _ in range(25):
            t = np.clip((x - self.X0(s)) / (self.X1(s) - self.X0(s)), 0, 1)
            _, _, k, h = self.xz(t, s)
            s = np.clip((z - k) / np.maximum(h - k, 1e-3), 0, 1)
        return t, s

    def y(self, x, z):
        """half breadth (outside) at x and height z"""
        return self.half(*self.ts(x, z))

    def side(self, x, z, out=0.0):
        """points on the left side and their outward normals"""
        t, s = self.ts(x, z)
        F = lambda t, s: np.stack([*self.xz(t, s)[:2], self.half(t, s)], -1)[..., [0, 2, 1]]
        e = 2e-3
        N = unit(np.cross(F(t, np.clip(s + e, 0, 1)) - F(t, np.clip(s - e, 0, 1)), F(np.clip(t + e, 0, 1), s) - F(np.clip(t - e, 0, 1), s)))
        return F(t, s) + N * np.asarray(out, float)[..., None] if np.ndim(out) else F(t, s) + N * out, N

    def on(self, part, x, z, out=0.0, sides="both"):
        """puts a part made flat (x forward, y up, z out of the wall) on the hull. sides: both, L or R"""
        P, N = self.side(x, z, out)
        up = np.array([0, 0, 1.0]) - N * N[2]
        u = unit(up)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([np.cross(u, N) * (1, 1, 1), u, N], 1), P
        left = part.scale((-1, 1, 1)).xf(m)
        return left if sides == "L" else left.mirror("y") if sides == "R" else left.both("y")

    def lay(self, part, x, z, sides="both", out=0.0):
        """bends a flat part (x forward, y up, z out of the wall, metres) round the hull with its origin at x, z; a height as text ("-.6") follows the top edge"""
        p = part.copy()
        X = x + p.v[:, 0]
        Z = (self.zs(X) + float(z) if isinstance(z, str) else float(z)) + p.v[:, 1]
        p.v, _ = self.side(X, Z, p.v[:, 2] + out)
        r = p.mirror("y")
        return p if sides == "L" else r if sides == "R" else p + r

    def lay_end(self, part, which="stern", z=0.0, out=0.0, curved=0.0):
        """the same on a flat end: x to the right as you look at it, y up, z towards you"""
        p = part.copy()
        o = -1 if which == "stern" else 1
        zz = np.linspace((p.v[:, 1] + z).min() - .01, (p.v[:, 1] + z).max() + .01, 24)
        F = [self._end(which, q) for q in zz]
        P, N = np.array([f[0] for f in F]), np.array([f[2] for f in F])
        Z = p.v[:, 1] + z
        g = lambda A: np.stack([np.interp(Z, zz, A[:, i]) for i in range(3)], 1)
        w = np.maximum(self.half(np.full(len(Z), 0. if o < 0 else 1.), np.clip((Z - float(self.zk(self.X0(0.) if o < 0 else self.X1(0.)))) / (float(self.zs(self.x0 if o < 0 else self.x1)) - float(self.zk(self.X0(0.) if o < 0 else self.X1(0.)))), 0, 1)), .05)
        p.v = g(P) + g(N) * (p.v[:, 2] + out + curved * (1 - np.clip(p.v[:, 0] / w, -1, 1) ** 2))[:, None] + np.array([0, 1.0, 0]) * (p.v[:, 0] * o)[:, None]
        return p

    # ---- timbers
    def shell(self, n=16, mt=None, inner=None, nt=72, ports=(), lap=0.0, groove=.012, th=None, zones=(), top=1.0, low=-.6):
        """both sides planked. ports: [(x, z of the middle, width, height)] cut out at the nearest seams (their corners are kept in self.holes); low: below this height the seams are not modelled"""
        g = np.linspace(0, 1, n + 1)
        H, self.holes = [], []
        for x, z, w, h in ports:
            t, _ = self.ts(x, z)
            zz = self.S(t, g)[0, :, 2]
            j0, j1 = int(np.argmin(abs(zz - (z - h / 2)))), int(np.argmin(abs(zz - (z + h / 2))))
            j1 = max(j1, j0 + 1)
            t0, t1 = self.ts(x - w / 2, z)[0], self.ts(x + w / 2, z)[0]
            H.append((float(t0), float(t1), j0, j1))
            self.holes.append(self.S(np.array([t0, t1]), np.array([g[j0], g[j1]])))
        zz = self.S(np.array([.5]), g)[0, :, 2]
        f0 = int(np.sum(zz < low))
        cl = lambda P: P * (1, 0, 1) + np.maximum(P * (0, 1, 0), (0, .004, 0))
        p = planked(self.S, n, mt or planks(), inner, th or self.th, groove, lap, nt, H, (f0, n), zones, 1, cl)
        return p.both("y")

    def log(self, mt=None, g0=0.0, g1=1.0, m=14, nt=72, th=None, inner=None, out=0.0, zones=(), rough=0.0, seed=0, uneven=.3):
        """one-piece skin (dugout, bark, hide, clay) between g0 and g1 of the girth, both sides, with its inside and rim; out: metres in front of the lines (washstrakes); rough: small bumps of the hand-worked surface (metres)"""
        t, g = np.linspace(0, 1, nt), np.linspace(g0, g1, m)
        th = th or self.th
        P = self.S(t, g)
        e = 1e-3
        N = unit(np.cross(self.S(t, np.clip(g + e, 0, 1)) - self.S(t, np.clip(g - e, 0, 1)), self.S(np.clip(t + e, 0, 1), g) - self.S(np.clip(t - e, 0, 1), g)))
        for i in range(len(g)):                                 # the ends have no clear direction
            bad = ~(np.linalg.norm(N[:, i], axis=1) > .5)
            N[bad, i] = (0, 1, 0)
        mask = lambda Q: Q * (1, 0, 1) + np.maximum(Q * (0, 1, 0), (0, .003, 0))
        if rough:
            r = np.random.default_rng(seed)
            f = r.uniform(.5, 1.6, (6, 2)) * (3.1, 6.0)
            a = r.random(6) * 6
            w = sum(np.sin(P[..., 0] * f[i, 0] + g[None] * f[i, 1] * 6 + a[i]) for i in range(6)) / 6
            P = P + N * (w * rough)[..., None]
        A, B = mask(P + N * out), mask(P + N * (out - th))
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A[:, m // 2], axis=0), axis=1))])
        G = np.concatenate([np.zeros((nt, 1)), np.cumsum(np.linalg.norm(np.diff(A, axis=1), axis=2), 1)], 1)
        uv = np.stack([np.repeat(L[:, None], m, 1), G], -1)
        tr = lambda Q: Q.transpose(1, 0, 2)
        o, i_ = grid(tr(A), mat=mt or adzed(), uv=tr(uv), flip=True), grid(tr(B), mat=inner or mt or adzed(wet=0), uv=tr(uv))
        for z, fn in enumerate(zones):
            o.at["zone%d" % z] = np.asarray(fn(o.v), float)
        ps = [o, i_]
        for k in ([m - 1] if g0 <= 0 else [m - 1, 0]):
            q = grid(np.stack([A[:, k], (A[:, k] + B[:, k]) / 2 + (0, 0, th * .12 if k else -th * .12), B[:, k]]), mat=mt or adzed(), flip=not k, uv=np.stack([np.repeat(L[None], 3, 0), np.repeat(np.array([[0], [.5], [1]]) * th, nt, 1)], -1))
            for z, fn in enumerate(zones):
                q.at["zone%d" % z] = np.asarray(fn(q.v), float)
            ps.append(q)
        return join(ps).both("y")

    def stalks(self, n=34, h=.016, mt=None, bind=.4, g0=0.0, g1=1.0, nt=56, inside=False, cord=.008, cord_mt=None, colors=None, seed=0, pinch=.022, out=0.0, first=.5, var=.10, ends=.45, hue=.02):
        """skin of single stalks laid along the lines (papyrus, totora, split bamboo) on both sides, tied every `bind` metres. n: stalks per side; h: how far they stand out; inside: the other face, for the inner lining (out: negative, inwards);
        colors: materials that are mixed, the first ones most; ends: how often a stalk ends at a cord and the next one starts there (0-1). Let the stem and stern lines be short and the keel rise to them: the stalks are drawn together to a neck"""
        r = np.random.default_rng(seed)
        t = np.linspace(0, 1, nt)
        G = np.linspace(g0, g1, n + 1)
        S = self.S(t, G)
        mid = self.S(t, (G[1:] + G[:-1]) / 2)
        Nm = unit(np.cross(S[:, 1:] - S[:, :-1], np.gradient(mid, axis=0)))
        bad = ~(np.linalg.norm(Nm, axis=2) > .5)
        Nm[bad] = (0, 1, 0)
        d = -1 if inside else 1
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid[:, n // 2], axis=0), axis=1))])
        cuts = np.arange(bind * first, L[-1], bind) if bind else np.array([])
        w = sum(np.exp(-((L - c) / (bind * .10)) ** 2) for c in cuts) if len(cuts) else 0 * L
        at = [int(np.argmin(abs(L - c))) for c in cuts]
        a = np.radians((180, 118, 62, 0))
        k = np.linspace(2, .4, len(colors)) if colors else None
        ps = []
        for i in range(n):
            A, B = S[:, i], S[:, i + 1]
            W = (B - A) * .5
            hw = np.linalg.norm(W, axis=1)
            for s in (1, -1):                                   # the two sides are not twins
                j = r.normal(0, .10) + .16 * np.sin(L * r.uniform(1, 2.2) + r.random() * 6)
                c = (A + B) / 2 + W * j[:, None] * .6
                stops = [0] + [q for q in at if 1 < q < nt - 2 and r.random() < ends] + [nt - 1]
                for e0, e1 in zip(stops[:-1], stops[1:]):       # like tiles: every stalk starts on top and ends under the next one
                    if e1 - e0 < 1:
                        continue
                    q = slice(e0, e1 + 1)
                    f = np.linspace(0, 1, e1 - e0 + 1)
                    hh = np.minimum(hw[q] * 1.5, h * r.uniform(.8, 1.2)) * (1 - .5 * w[q])
                    li = (.35 - .55 * f) * h * (1 if len(stops) > 2 else 0)
                    P = c[None, q] + W[None, q] * 1.12 * np.cos(a)[:, None, None] + Nm[None, q, i] * d * (np.sin(a)[:, None] * hh[None] - pinch * w[None, q] - .004 + li[None] + out * d)[..., None]
                    P[..., 1] = np.maximum(P[..., 1], .001)
                    if inside:                                  # stays above the bottom
                        P[..., 2] = np.maximum(P[..., 2], self.zk(P[..., 0]) - out * .8)
                    m = (mt or reed()) if colors is None else colors[r.choice(len(colors), p=k / k.sum())]
                    ps.append(vary(grid(P * (1, s, 1), mat=m, flip=(s * d) < 0, uv=np.stack([np.repeat(L[None, q], 4, 0) + r.random() * 9, np.repeat(np.linspace(0, .04, 4)[:, None], e1 - e0 + 1, 1)], -1)), r, var, hue))
        for c in cuts:                                          # cords round the skin
            Q = self.S(np.array([np.interp(c, L, t)]), np.linspace(g0, g1, 16))[0]
            Nn = Nm[int(np.interp(c, L, np.arange(nt)))][np.linspace(0, n - 1, 16).astype(int)]
            Q = Q + Nn * d * (h * .55 - pinch + cord * .6 + out * d)
            Q = Q * (1, 0, 1) + np.maximum(Q * (0, 1, 0), 0)
            ps.append(line(np.concatenate([Q[::-1] * (1, -1, 1), Q[1:]]), cord, mt=cord_mt, seg=4))
        return join(ps)

    def port(self, i, frame_=.07, deep=.04, mt="oak", lid=None, angle=75):
        """frame round the hole i of shell(); lid: material of an open port lid hinged at its top edge"""
        q = self.holes[i]
        a, b, c, d = q[0, 0], q[1, 0], q[1, 1], q[0, 1]         # corners: aft low, fore low, fore top, aft top
        N = unit(np.cross(d - a, b - a))
        P = np.stack([a, b, c, d]) + N * deep * .3
        out = [timber([P[k] + unit(P[k] - P[k - 1]) * frame_ * .0, P[(k + 1) % 4]], frame_, deep * 2.2, mt, up=N) for k in range(4)]
        if lid:
            w, h = np.linalg.norm(c - d), np.linalg.norm(d - a)
            l = box(w, h, .05, lid, .012).move(0, h / 2, .03) + timber([(-w * .3, 0, .06), (-w * .3, h * .8, .06)], .05, .02, "iron", (0, 0, 1)) + timber([(w * .3, 0, .06), (w * .3, h * .8, .06)], .05, .02, "iron", (0, 0, 1))
            u = unit(d - a)
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = np.stack([np.cross(u, N), u, N], 1), (c + d) / 2 + N * deep * 1.4
            ln = (c + d) / 2 + u * .5 + N * .05
            out.append(l.rot("x", 180 - angle).xf(m))
        return join(out).both("y")

    def strip(self, x0, x1, z, w=.12, h=.16, mt="oak", out=0.0, n=40, cut=.25, taper=None):
        """timber following the outside (wale, rubbing strake, moulding) between x0 and x1; z: height, a number or a function of x, or "-.3" as text: measured down from the top edge; taper: scale along it (default: thin ends, 1.0 = none)"""
        x = np.linspace(x0, x1, n)
        zz = self.zs(x) + float(z) if isinstance(z, str) else curve(z)(x) if not np.isscalar(z) else np.full(n, float(z))
        P, N = self.side(x, zz, w / 2 - .01 + out)
        T = unit(np.gradient(P, axis=0))
        if taper is None:
            q = np.linspace(0, 1, n)
            taper = .35 + .65 * np.minimum(1, np.minimum(q, 1 - q) / .035) ** .6
        taper = np.ones(n) * taper
        return timber(P - N * ((1 - taper) * w * .5)[:, None], w, h, mt, up=np.cross(T, N), cut=cut, scale=taper).both("y")

    def rail(self, w=.22, h=.09, mt="oak", x0=None, x1=None, lift=0.0, inn=.5, n=44, ends=True):
        """cap along the top edge; inn: which part of the wall thickness its middle lies inwards; closes over flat ends"""
        x = np.linspace(self.x0 if x0 is None else x0, self.x1 if x1 is None else x1, n)
        t = (x - self.x0) / (self.x1 - self.x0)
        P = self.S(t, [1.0])[:, 0] + (0, 0, lift + h / 2)
        P[:, 1] = np.maximum(P[:, 1] - self.th * inn, 0)
        p = timber(P, w, h, mt).both("y")
        for k, x in ((0, x0), (-1, x1)):
            if ends and x is None and P[k][1] > .15:
                p = p + timber([P[k] * (1, -1, 1) - (0, w * .3, 0), P[k] + (0, w * .3, 0)], w, h, mt)
        return p

    def deck(self, z, x0=None, x1=None, camber=.04, wide=.2, mt=None, n=50, m=9, gap=0.0):
        """deck planks at the height z (number or [(x, z)]) between the sides"""
        zf = curve(z)
        a, b = self.x0 if x0 is None else x0, self.x1 if x1 is None else x1
        x = np.linspace(a, b, n)
        s = self.ts(x, zf(x))
        ok = np.abs(self.xz(*s)[0] - x) < .02                   # stays inside raked ends
        x = np.linspace(x[ok].min(), x[ok].max(), n)
        y = np.maximum(self.y(x, zf(x)) - self.th * .8 - gap, .01)
        v = np.linspace(-1, 1, m)
        P = np.stack([np.repeat(x[:, None], m, 1), y[:, None] * v, zf(x)[:, None] + camber * y[:, None] * (1 - v ** 2)], -1)
        p = grid(P.transpose(1, 0, 2), mat=mt or planks("#8a7a60", wide=wide, wet=0), flip=False, uv=np.stack([np.repeat(x[None], m, 0), (P[..., 1].T) / wide + 40.5], -1))
        return p

    def litter(self, z, x0, x1, n=60, r=.013, long=(.8, 1.8), mt=None, seed=0, turn=4, gap=.05, across=False):
        """loose reeds, bamboo or sticks as a floor inside the hull at the height z (above the water, or the water shows): n pieces of the lengths long, turned a little at random; across: laid from side to side"""
        rng, zf, out = np.random.default_rng(seed), curve(z), []
        mt = mt or [reed(c, 0) for c in ("#7d6540", "#937a4c", "#5f4b2f")]
        for i in range(n):
            l = rng.uniform(*long)
            x = rng.uniform(x0 + l / 2 * (not across), x1 - l / 2 * (not across))
            w = lambda q: max(float(self.y(q, zf(q))) - self.th - gap, .02)
            a = math.radians(rng.normal(0, turn))
            if across:
                X, Y = np.array([x - math.sin(a) * w(x), x + math.sin(a) * w(x)]), np.array([-w(x), w(x)])
            else:
                y = rng.uniform(-1, 1)
                X = np.array([x - l / 2, x, x + l / 2])
                Y = np.clip(y * w(x) + (X - x) * math.tan(a), [-w(q) for q in X], [w(q) for q in X])
            out.append(vary(turned(tube(np.stack([X, Y, zf(X) + rng.uniform(0, 2.2) * r], 1), r * rng.uniform(.8, 1.15), 5, mt[i % len(mt)])), rng, .14, .02))
        return join(out)

    def end(self, which="stern", n=8, mt=None, inner=None, th=None, zones=(), groove=.012, top=1.0, curved=0.0):
        """planked flat end (needs a beam there); curved: how far its middle bulges out"""
        t = 0.0 if which == "stern" else 1.0
        o = 1 if which == "stern" else -1

        def S(a, g):
            g = np.asarray(g, float) * top
            y = self.half(np.full(len(g), t), g)
            x, z, _, _ = self.xz(np.full(len(g), t), g)
            v = np.asarray(a) * 2 - 1
            return np.stack([x[None] - o * curved * (1 - v[:, None] ** 2), y[None] * v[:, None], np.repeat(z[None], len(a), 0)], -1)
        return planked(S, n, mt or planks(), inner, th or self.th, groove, 0, 14, (), None, zones, o)

    def on_end(self, part, which="stern", z=1.0, y=0.0, out=0.0):
        """puts a flat part (x to the right as you look at it, y up, z towards you) on a flat end of the hull"""
        F = self._end(which, z)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([np.cross(F[1], F[2]), F[1], F[2]], 1), F[0] + F[2] * out
        return part.xf(m).move(0, y, 0)

    def _end(self, which, z):
        """point, up and outside direction on the middle line of an end"""
        X, x = (self.X0, self.x0) if which == "stern" else (self.X1, self.x1)
        k, h = float(self.zk(X(0.))), float(self.zs(x))
        q = np.clip((z - k) / (h - k), 0, 1)
        a, b = max(q - .02, 0), min(q + .02, 1)
        u = unit(np.array([float(X(b) - X(a)), 0, (b - a) * (h - k)]))
        n = np.cross(u, (0, 1, 0)) * (1 if which == "stern" else -1)
        return np.array([float(X(q)), 0, z]), u, n

    def end_picture(self, which, file, z0, z1, fit=.94, out=.015, curved=0.0, w=None, nx=14, nz=14, **kw):
        """a picture (art/<file>) over a flat end between two heights; fit: part of the breadth, or give the half breadth w"""
        v = np.linspace(-1, 1, nx)
        rows = []
        for z in np.linspace(z0, z1, nz):
            p, u, n = self._end(which, z)
            b = float(self.half(0. if which == "stern" else 1., (z - float(self.zk(self.X0(0.) if which == "stern" else self.X1(0.)))) / (float(self.zs(self.x0 if which == "stern" else self.x1)) - float(self.zk(self.X0(0.) if which == "stern" else self.X1(0.))))))
            y = v * (b * fit if w is None else min(w, b * fit)) * (-1 if which == "stern" else 1)
            rows.append(p + n * (out + curved * (1 - v[:, None] ** 2)) + y[:, None] * np.array([0, 1.0, 0]))
        g = np.stack(np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz)), -1)
        return grid(np.array(rows), mat="picture file=%s" % file + "".join(" %s=%s" % q for q in kw.items()), uv=g)

    def wings(self, which="stem", long=1.1, rise=.3, low=.7, n=4, mt=None, zones=(), th=None, cap="oak"):
        """the sides run on beyond the flat end like two ears (junks). low: from which part of the side upwards"""
        a, d = (1.0, 1) if which == "stem" else (0.0, -1)

        def S(t, g):
            q = low + (1 - low) * np.asarray(g, float)
            P, Q = self.S(np.array([a]), q)[0], self.S(np.array([a - d * .05]), q)[0]
            e = unit(P - Q)
            l = long * (.02 + .98 * smooth(np.asarray(g, float), -.25, 1.05) ** 1.3)
            t = np.asarray(t, float)[:, None, None]
            return P[None] + e[None] * l[None, :, None] * t + np.array([0, 0, 1.0]) * rise * t ** 2 * np.asarray(g, float)[None, :, None]
        p = planked(S, n, mt or planks(), mt or planks(), th or self.th, .012, 0, 10, (), None, zones, d)
        top = S(np.linspace(-.05, 1.03, 10), np.array([1.0]))[:, 0]
        end = S(np.array([1.0]), np.linspace(0, 1, 9))[0]
        return (p + timber(top + (0, 0, .03), .2, .09, cap) + timber(end, .13, .1, cap)).both("y")

    def post(self, which="stem", w=.18, d=.3, mt="oak", more=(), n=40, out=.4, low=0.0, taper=None, cut=.25):
        """stem or stern post: a timber along the end; more: further points [(x, z), ...] above the top edge (tall prow, scroll); d: depth in the side view, out: part of it outside the planks"""
        s = np.linspace(low, 1, n)
        X, t = (self.X1, 1.0) if which == "stem" else (self.X0, 0.0)
        x, z, _, _ = self.xz(np.full(n, t), s)
        P = np.stack([x, 0 * x, z], 1)
        if len(more):
            q = path(np.concatenate([P[-8:-1:3], P[-1:], np.array([(a, 0, b) for a, b in more], float)]), 40)
            P = np.concatenate([P[:-8], q])
        P = resample(P, max(n, int(n * 1.3)))
        T = unit(np.gradient(P, axis=0))
        sd = 1 if which == "stem" else -1
        N = np.cross(T, (0, 1, 0)) * sd                         # forward (stem) or aft (stern)
        P = P + N * d * (out - .5)
        return timber(P, w, d, mt, up=N, cut=cut, scale=taper)

    def keel(self, w=.2, d=.3, mt="oak", n=30):
        x = np.linspace(self.X0(0.), self.X1(0.), n)
        return timber(np.stack([x, 0 * x, self.zk(x) - d * .35], 1), w, d, mt)

    def rib(self, x, w=.09, d=.09, mt="oak", top=1.0, n=22, low=0.0, sides=True):
        """a frame inside the hull at x, from the bottom up to the part `top` of the side"""
        z = np.linspace(self.zk(x) + self.th * .9, self.zk(x) + (self.zs(x) - self.zk(x)) * top, n)
        z = z[0] + (z - z[0]) ** 2 / max(z[-1] - z[0], 1e-6)    # more points in the bilge
        y = np.maximum(self.y(np.full(n, x), z) - self.th - d * .5, .0)
        P = np.stack([np.full(n, x), y, z], 1)
        P[0, 1] = 0
        P = resample(P, n)
        P = np.concatenate([P[::-1] * (1, -1, 1), P[1:]])
        return timber(P, w, d, mt, up=np.cross(unit(np.gradient(P, axis=0)), (1, 0, 0)))

    def stanchions(self, xs, z, w=.11, d=.13, mt="oak", drop=.05):
        """upright timbers inside the bulwark from the deck z (number or [(x, z)]) to the rail"""
        zf, out = curve(z), []
        for x in xs:
            a, b = float(zf(x)), float(self.zs(x)) - drop
            q = np.linspace(a, b, 4)
            y = self.y(np.full(4, x), q) - self.th - d * .45
            out.append(timber(np.stack([np.full(4, x), y, q], 1), w, d, mt, (0, 1, 0)))
        return join(out).both("y")

    def studs(self, xs, z0, z1, w=.14, d=.12, mt="oak", out=0.0, n=2, heads=None):
        """upright timbers on the outside of the wall between two heights (numbers, or text: measured down from the top edge); heads: metal of a stud at both ends"""
        f = lambda z, x: float(self.zs(x)) + float(z) if isinstance(z, str) else float(z)
        o = []
        for x in xs:
            z = np.linspace(f(z0, x), f(z1, x), n)
            P, N = self.side(np.full(n, x), z, d / 2 + out)
            o.append(timber(P, w, d, mt, up=N, cut=.12))
            if heads:
                o.append(rivets(P[[0, -1]] + N[[0, -1]] * d / 2, w * .42, heads, N[[0, -1]]))
        return join(o).both("y")

    def thwart(self, x, z=None, drop=.2, w=.22, h=.05, mt="oak", over=0.0):
        """seat or beam from side to side; z: height, or drop below the top edge; over: sticks out through the sides"""
        z = float(self.zs(x)) - drop if z is None else z
        y = float(self.y(x, z)) - (self.th if over <= 0 else -over)
        return timber([(x, -y, z), (x, y, z)], w, h, mt)


# ---------------------------------------------------------------- sails, masts, rigging, flags
class Sail:
    """One class for every rig, defined by its corners (metres): tack (fore, low), clew (aft, low), peak (aft, top), throat (fore, top).
    Lateen and settee: throat a little above the tack, spar on the head. Junk: battens. Tanja: tilted rectangle, spars on head and foot. Crab claw: throat = peak, spars on luff and foot. Square: normal along X, spar on the head. Jib: throat = peak.
    s.cloth(), s.spar(edge), s.battens(), s.ties(edge), s.sheet(...) return parts for V.sail() or V.add()"""

    def __init__(self, tack, clew, peak, throat, belly=.1, wind=(.4, -1, 0), hold=("head",), luff=0.0, leech=0.0, head=0.0, foot=0.0, nu=34, nv=28, battens=0, panel=.05, twist=0.0, flutes=0, folds=.03, about=None, swing=0.0, fan=None, off=None, mast=None):
        """belly: depth as a part of the sail's width; wind: where it blows to. hold: edges fixed to a spar or stay (corners always are)
        luff, leech, head, foot: how far that edge curves outwards (part of its length, negative = hollow) or a list of points
        battens: number of battens between foot and head, panel: extra bulge between them (metres); twist: degrees the head falls off
        flutes: small folds along the head (number); folds: depth of the tension folds; swing: turns the whole sail round the mast about=(x, y), positive: its after end goes to the right
        mast: a Mast; the cloth lies against its weather side (off < 0, default) or its lee side (off > 0) and never goes through it; off: distance from its middle
        fan: heights of the battens as [(part of the luff, part of the leech), ...]"""
        c = [np.asarray(p, float) for p in (tack, clew, peak, throat)]
        if swing:
            o = np.array([*(about if about is not None else mast.foot[:2] if mast is not None else c[0][:2]), 0.0])
            c = [(p - o) @ rot("z", swing).T + o for p in c]
        n = unit(np.cross(c[2] - c[0], c[3] - c[1]))
        n = n if n @ np.asarray(wind, float) >= 0 else -n
        mid = sum(c) / 4
        if battens:
            nv = (battens + 1) * max(3, int(round(nv / (battens + 1)))) + 1

        def edge(a, b, sag, k):
            if np.ndim(sag):
                return resample(path(np.asarray(sag, float), 60), k)
            t = np.linspace(0, 1, k)[:, None]
            L = np.linalg.norm(b - a)
            o = np.cross(b - a, n)
            o = unit(o) * (1 if o @ ((a + b) / 2 - mid) > 0 else -1) if L > 1e-6 else o * 0
            return a + (b - a) * t + o * sag * L * 4 * t * (1 - t)
        E = dict(foot=edge(c[0], c[1], foot, nu), head=edge(c[3], c[2], head, nu), luff=edge(c[0], c[3], luff, nv), leech=edge(c[1], c[2], leech, nv))
        u, v = np.linspace(0, 1, nu)[None, :, None], np.linspace(0, 1, nv)[:, None, None]
        vl = v
        if fan:                                                 # battens at their own heights on luff and leech
            f = np.array([(0, 0)] + list(fan) + [(1, 1)], float)
            k = np.linspace(0, 1, len(f))
            for name, col in (("luff", 0), ("leech", 1)):
                q = np.interp(np.linspace(0, 1, nv), k, f[:, col])
                E[name] = np.stack([np.interp(q, np.linspace(0, 1, nv), E[name][:, i]) for i in range(3)], 1)
            vl = np.interp(np.linspace(0, 1, nv), k, f.mean(1))[:, None, None]
        P = (1 - u) * E["luff"][:, None] + u * E["leech"][:, None] + (1 - vl) * E["foot"][None] + vl * E["head"][None] - ((1 - u) * (1 - vl) * c[0] + u * (1 - vl) * c[1] + u * vl * c[2] + (1 - u) * vl * c[3])
        fix = np.zeros((nv, nu), bool)
        for e in hold:
            fix[dict(foot=(0, slice(None)), head=(-1, slice(None)), luff=(slice(None), 0), leech=(slice(None), -1))[e]] = True
        fix[[0, 0, -1, -1], [0, -1, 0, -1]] = True
        about = mast.foot[:2] if about is None and mast is not None else about
        ax = np.array([*about, 0.0]) if about is not None else None
        off = (-(mast.r.max() + .14) if mast is not None else 0.0) if off is None else off
        P = P + n * off
        if twist:                                               # the upper part falls off to the lee side
            a = np.radians(twist) * v[..., 0] ** 1.3 * np.ones((1, nu))
            o = ax if ax is not None else P[:, :1] * (1, 1, 0)
            r = P - o
            q = np.sign(np.cross((0, 0, 1), P[nv // 2, -1] - P[nv // 2, 0]) @ n) or 1
            P = np.stack([r[..., 0] * np.cos(a) - q * r[..., 1] * np.sin(a), q * r[..., 0] * np.sin(a) + r[..., 1] * np.cos(a), r[..., 2]], -1) + o
        E = dict(foot=P[0].copy(), head=P[-1].copy(), luff=P[:, 0].copy(), leech=P[:, -1].copy())
        if mast is not None:                                    # the mast holds the cloth
            q = P - mast.foot
            h = np.clip(q @ mast.d, 0, mast.h)
            d = np.linalg.norm((q - h[..., None] * mast.d) - ((q - h[..., None] * mast.d) @ n)[..., None] * n, axis=-1)
            if off < 0:
                fix |= (d < np.maximum(mast.r.max(), 1.01 * d.min(1, keepdims=True))) & (d.min(1, keepdims=True) < .6)
        w = self._membrane(P, fix)
        width = np.linalg.norm(P[nv // 2, -1] - P[nv // 2, 0])
        self.loose, self.nu, self.nv, self.n, self.c, self.nb = w, nu, nv, n, c, battens
        U, W = u[..., 0], v[..., 0]
        d = w * belly * width
        if battens:
            q = (W * (battens + 1)) % 1.0
            q[-1] = 0
            d = d + panel * np.sin(np.pi * q) ** .8 * np.sin(np.pi * np.clip(U * .92 + .06, 0, 1)) ** .6
        if flutes:
            d = d + .035 * np.sin(2 * np.pi * U * flutes) * np.exp(-(1 - W) / .10) * np.minimum(1, (1 - W) * 12)
        if folds:                                               # tension folds run out of the corners
            for k, (i, j) in enumerate(((0, 0), (0, -1), (-1, -1), (-1, 0))):
                r = P - P[i, j]
                e1 = unit(P[nv // 2, nu // 2] - P[i, j])
                r1, r2 = r @ e1, r @ np.cross(n, e1)
                R = np.hypot(r1, r2)
                d = d + folds * np.sin(np.arctan2(r2, r1) * (17 + 5 * k) + k) * np.exp(-R / (width * .33)) * np.minimum(1, R / (width * .06)) * (.25 + np.minimum(w * 2, 1)) * (~fix)
        nn = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
        nn = nn * (1 if nn[nv // 2, nu // 2] @ n > 0 else -1)
        P = P + (nn if twist else n) * d[..., None]
        self.P, self.base = P, E
        self.N = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
        self.N *= 1 if self.N[nv // 2, nu // 2] @ n > 0 else -1  # towards the lee side
        self.fixed, self.kind, self.mast = tuple(hold), None, mast

    @staticmethod
    def _membrane(P, fix):
        """shape of loose cloth under even pressure, held at the points fix: 0-1"""
        nv, nu = fix.shape
        hu = np.maximum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1e-3)
        hv = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=2), 1e-3)
        mv = np.concatenate([hv[:1], (hv[1:] + hv[:-1]) / 2, hv[-1:]], 0)
        mu = np.concatenate([hu[:, :1], (hu[:, 1:] + hu[:, :-1]) / 2, hu[:, -1:]], 1)
        n = nu * nv
        ix = np.arange(n).reshape(nv, nu)
        A = np.zeros((n, n))

        def link(a, b, w):
            np.add.at(A, (a, b), -w), np.add.at(A, (b, a), -w), np.add.at(A, (a, a), w), np.add.at(A, (b, b), w)
        wu = (mv[:, 1:] + mv[:, :-1]) / 2 / hu
        wv = (mu[1:] + mu[:-1]) / 2 / hv
        wu[[0, -1]] *= 3
        wv[:, [0, -1]] *= 3                                     # bolt ropes pull the free edges tight
        link(ix[:, :-1].ravel(), ix[:, 1:].ravel(), wu.ravel())
        link(ix[:-1].ravel(), ix[1:].ravel(), wv.ravel())
        b = (mu * mv * np.linspace(1.25, .8, nu)[None]).ravel()
        f = fix.ravel()
        w = np.zeros(n)
        w[~f] = np.linalg.solve(A[np.ix_(~f, ~f)], b[~f])
        return (w / w.max()).reshape(nv, nu)

    # ---- places on the sail
    def at(self, u, v, out=0.0):
        """point at u (0 luff - 1 leech), v (0 foot - 1 head), out metres to the lee side"""
        x, y = np.clip(np.asarray(u, float), 0, 1) * (self.nu - 1), np.clip(np.asarray(v, float), 0, 1) * (self.nv - 1)
        i, j = np.minimum(x.astype(int), self.nu - 2), np.minimum(y.astype(int), self.nv - 2)
        a, b = (x - i)[..., None], (y - j)[..., None]
        g = lambda Q: (1 - a) * (1 - b) * Q[j, i] + a * (1 - b) * Q[j, i + 1] + (1 - a) * b * Q[j + 1, i] + a * b * Q[j + 1, i + 1]
        return g(self.P) + g(self.N) * out

    def tag(self, part, end=None):
        """makes a part move with the nearest cloth; end: a point where it is fast (a rope's end on deck): it follows less towards it"""
        p = part.copy()
        G = self.P.reshape(-1, 3)
        q = np.empty((len(p.v), 3))
        U, V = np.meshgrid(np.linspace(0, 1, self.nu), np.linspace(0, 1, self.nv))
        F = np.stack([U.ravel(), V.ravel(), self.loose.ravel()], 1)
        for k in range(0, len(p.v), 2000):
            X = p.v[k:k + 2000]
            d = (X ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * X @ G.T
            q[k:k + 2000] = F[np.argmin(d, 1)]
        if end is not None:
            d = np.linalg.norm(p.v - np.asarray(end, float), axis=1)
            q = np.repeat(q[np.argmax(d)][None], len(d), 0) * np.stack([0 * d + 1, 0 * d + 1, d / d.max()], 1)
        p.at["sail"] = q
        return p

    def cloth(self, mt=None, th=.03, uv=None, edge=.025, rope=None):
        """the sail itself: two layers with a rim and a bolt rope"""
        P, N = self.P, self.N
        nv, nu = self.nv, self.nu
        U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        w, h = np.linalg.norm(P[nv // 2, -1] - P[nv // 2, 0]), np.linalg.norm(P[-1, nu // 2] - P[0, nu // 2])
        g = np.stack([U * w, V * h], -1) if uv is None else uv(P) if callable(uv) else uv
        s = 1 if np.cross(P[1, nu // 2] - P[0, nu // 2], P[0, nu // 2 + 1] - P[0, nu // 2]) @ N[0, nu // 2] < 0 else -1
        a = grid(P + N * th / 2, mat=mt or sailcloth(), uv=g, flip=s < 0)
        b = grid(P - N * th / 2, mat=mt or sailcloth(), uv=g, flip=s > 0)
        q = np.stack([U, V, self.loose], -1).reshape(-1, 3)
        a.at["sail"], b.at["sail"] = q.copy(), q.copy()
        out = [a, b]
        if edge:
            R = np.concatenate([P[0], P[1:, -1], P[-1, -2::-1], P[-2:0:-1, 0]])
            Q = np.concatenate([q.reshape(nv, nu, 3)[0], q.reshape(nv, nu, 3)[1:, -1], q.reshape(nv, nu, 3)[-1, -2::-1], q.reshape(nv, nu, 3)[-2:0:-1, 0]])
            ok = np.concatenate([[True], np.linalg.norm(np.diff(R, axis=0), axis=1) > 1e-4])
            R, Q = R[ok], Q[ok]
            e = tube(R, edge, 5, rope or rope_mat(), closed=True)
            e.at["sail"] = np.repeat(Q, 5, 0)
            out.append(e)
        return join(out)

    def spar(self, edge="head", r=(.10, .14, .05), over=(.3, .3), mt="pine", out=None, lift=.0, kind="spar", n=30, fish=0.0):
        """pole along an edge; over: metres it sticks out at both ends; kind: spar or bamboo; fish: part of its length that is doubled with a second lashed spar (dhows); out: offset to the lee side (default: the pole lies against the weather side)"""
        E = self.base[edge]
        P = resample(E, n)
        rr = np.max(r)
        P = np.concatenate([[P[0] - unit(P[1] - P[0]) * over[0]], P, [P[-1] + unit(P[-1] - P[-2]) * over[1]]])
        i = dict(foot=0, head=-1).get(edge)
        inn = unit(self.P[self.nv // 2, self.nu // 2] - P[len(P) // 2])
        P = P + self.n * (-rr * .3 if out is None else out) - inn * (rr + lift)
        self.last, self.lastr = P, np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(r)), np.atleast_1d(np.asarray(r, float)))
        if kind == "bamboo":
            return bamboo(P, rr, mt=mt, taper=np.min(r) / rr)
        p = spar(P, r, mt)
        if fish:                                                # long yards are made of several pieces lashed together
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            k = len(P)
            q = P[int(k * (.5 - fish / 2)):int(k * (.5 + fish / 2)) + 1] - inn * rr * 1.15
            p = p + spar(q, (rr * .45, rr * .85, rr * .45), mt)
            for v in np.linspace(.5 - fish / 2 + .02, .5 + fish / 2 - .02, max(3, int(L * fish / 1.9))):
                j = min(int(v * (k - 1)), k - 2)
                c = P[j] + (P[j + 1] - P[j]) * (v * (k - 1) - j)
                p = p + band(c - inn * rr * .55, P[j + 1] - P[j], rr * 1.5, .2, .016, "rope #6f5f42", seg=9)
        return p

    def ties(self, edge="head", step=.7, r=None, rope=.014, mt=None):
        """robands: small loops that hold the edge to the spar made last (or a pole of radius r)"""
        E = self.last if hasattr(self, "last") else self.base[edge]
        R = self.lastr if r is None else np.full(len(E), float(r))
        L = np.linalg.norm(np.diff(E, axis=0), axis=1).sum()
        k = max(2, int(L / step))
        Q = resample(E, k * 6 + 1)
        a = np.linspace(0, 2 * np.pi, 9)
        inn = unit(self.P[self.nv // 2, self.nu // 2] - Q[len(Q) // 2])
        out = []
        for i in range(3, k * 6 - 1, 6):
            F = frame(unit(Q[i + 1] - Q[i - 1]), self.n)
            s = np.sign(F[:, 1] @ inn) or 1
            r = float(np.interp(i / (len(Q) - 1), np.linspace(0, 1, len(R)), R))
            c = Q[i] + inn * r * .28
            out.append(line(c + F[:, 1] * s * (np.cos(a) * (r * 1.32))[:, None] + F[:, 2] * (np.sin(a) * (r * 1.06 + rope))[:, None], rope, mt=mt, seg=4))
        return join(out)

    def battens(self, r=.045, mt="bamboo", over=(.12, .25), both=False, ends=True, kind="bamboo"):
        """battens on the weather side (both: on both sides) with lashings"""
        out = []
        for k in range(1, self.nb + 1):
            v = k / (self.nb + 1)
            u = np.linspace(0, 1, 16)
            for s in ((-1, 1) if both else (-1,)):
                P = self.at(u, np.full(16, v), s * (r + .015))
                P = np.concatenate([[P[0] - unit(P[1] - P[0]) * over[0]], P, [P[-1] + unit(P[-1] - P[-2]) * over[1]]])
                out.append(bamboo(P, r, 1.3, mt, 5, .8) if kind == "bamboo" else turned(tube(P, r, 6, mt)))
            if ends:
                for q in np.linspace(.04, .96, max(4, int(np.linalg.norm(self.P[0, -1] - self.P[0, 0]) / 1.4))):
                    p = self.at(q, v, 0 if both else -r * .4)
                    out.append(band(p, self.at(min(q + .02, 1), v) - self.at(max(q - .02, 0), v), r * (2.1 if both else 1.3), .07, seg=6))
        return self.tag(join(out))

    def parrels(self, mast, r=.018, wide=.35, mt=None):
        """rope collars that hold every batten to the mast"""
        out = []
        for k in range(1, self.nb + 1):
            v = k / (self.nb + 1)
            Q = self.at(np.linspace(0, 1, 60), np.full(60, v))
            c = mast.foot + mast.d * ((Q[:, 2] - mast.foot[2]) / mast.d[2])[:, None]
            i = int(np.argmin(np.linalg.norm(Q - c, axis=1)))
            c, q = c[i], Q[i]
            e, f = unit(self.at(min(i / 59 + .03, 1), v) - self.at(max(i / 59 - .03, 0), v)), unit((q - c) * (1, 1, 0))
            R = mast.rad(c[2] - mast.foot[2]) + .05
            a = np.linspace(-.5, np.pi + .5, 9)
            P = np.concatenate([[q - e * wide], c - f * (np.sin(a) * R)[:, None] - e * (np.cos(a) * R)[:, None], [q + e * wide]])
            out.append(line(P, r, mt=mt, seg=4))
        return join(out)

    def lifts(self, mast, n=3, h=None, r=.012, mt=None):
        """topping lifts (lazy jacks) from the masthead under the foot, on both sides of the sail"""
        a, out = mast.at(h or mast.h * .97), []
        for s in (-1, 1):
            for u in np.linspace(.35, .92, n):
                b = self.at(u, 0) + self.n * s * .16
                w = self.at(np.full(13, u), np.linspace(0, 1, 13))
                t = np.linspace(0, 1, 13)[:, None]
                L = b + (a - b) * t
                k = (w[:, 2] - b[2]) / max(a[2] - b[2], 1e-3)       # leaves the cloth free: pushed off to its side of the sail
                side = np.interp(np.clip(t[:, 0], 0, 1), np.clip(k, 0, 1), (w - b) @ self.n) - (a - b) @ self.n * t[:, 0]
                L = L + self.n * np.where(side * s > -.12, side + s * .12, 0)[:, None] * np.minimum(1, (1 - t) * 4)
                out.append(line(L, r, mt=mt, seg=4))
        return join(out)

    def sheet(self, places, to, r=.014, gather=.55, fall=1, wood="wood #5a3a20", mt=None):
        """ropes from points of the sail [(u, v), ...] that run together in a wooden spreader and go down to `to`"""
        A = np.array([self.at(u, v) for u, v in places])
        to = np.asarray(to, float)
        if len(A) == 1:
            return self.tag(line([A[0], to], r, .01, mt), to)
        J = A.mean(0) + (to - A.mean(0)) * gather
        d = unit(A[-1] - A[0])
        w = min(.5, .12 * len(A))
        out = [spar([J - d * w / 2, J + d * w / 2], (.03, .05, .03), wood, 6)]
        for i, a in enumerate(A):
            out.append(line([a, J + d * w * ((i + .5) / len(A) - .5)], r, .012, mt))
        for k in range(fall):
            out.append(line([J + d * w * .1 * (k - (fall - 1) / 2) * 2, to + (0, .06 * k, 0)], r * 1.25, .004, mt))
        return self.tag(join(out), to)


class Mast:
    """mast(at the deck, height): .at(h) gives the point h metres up, .part the timber"""

    def __init__(self, foot, height, r=(.24, .20, .11), rake=0.0, lean=0.0, mt="pine", seg=14, bands=0, band="iron", truck=True, top_mt=None, top_from=.5):
        """rake: degrees leaning aft (negative: forward); lean: to the left; bands: number of iron or rope bands; top_mt: other material (paint) from the part top_from up"""
        self.foot, self.h, self.r = np.asarray(foot, float), height, np.atleast_1d(np.asarray(r, float))
        self.d = unit(np.array([-math.sin(math.radians(rake)), math.sin(math.radians(lean)), 1.0]) * (1, 1, math.cos(math.radians(rake))))
        self.top = self.at(height)
        out = [spar([self.foot - self.d * .6, self.top], self.r, mt, seg, 14)] if not top_mt else \
            [spar(np.linspace(self.foot - self.d * .6, self.at(height * top_from), 8), [self.rad(height * q) for q in np.linspace(0, top_from, 8)], mt, seg), spar(np.linspace(self.at(height * top_from), self.top, 8), [self.rad(height * q) for q in np.linspace(top_from, 1, 8)], top_mt, seg)]
        for i in range(bands):
            h = height * (i + 1) / (bands + 1)
            out.append(lash(self.at(h), self.d, self.rad(h) * .99, .22, .022) if band == "rope" else lathe([(self.rad(h) + .001, -.05), (self.rad(h) + .015, -.045), (self.rad(h) + .015, .045), (self.rad(h) + .001, .05)], seg, band).aim((0, 0, 0), (0, 0, 1)).rot("y", 90).rot("y", -90).move(*self.at(h)))
        if truck == "dhow":                                     # squared head with sheaves
            q, a = self.r[-1], self.top
            e = unit(np.cross(self.d, (0, 1, 0)))
            out += [timber([a - self.d * .5, a + self.d * q * 3.5], q * 1.9, q * 3.4, mt, up=e), timber([a + self.d * q * 3.4, a + self.d * q * 5.0], q * 1.5, q * 2.2, mt, up=e, scale=[1, .7])]
            out += [cyl(q * .8, q * 2.4, 14, "wood #2b1c12", "y", .02).move(*(a + self.d * q * 1.6 - (0, q * 1.2, 0)))]
        elif truck:
            out.append(ball(self.r[-1] * 1.25, mt if not top_mt else top_mt, 12, (1, 1, .6)).move(*(self.top + self.d * .05)))
        self.part = join(out)

    def at(self, h):
        return self.foot + self.d * h

    def rad(self, h):
        return float(np.interp(h / self.h, np.linspace(0, 1, len(self.r)), self.r))

    def stays(self, h, feet, r=.02, eye=True, mt=None, sag=0.0):
        """shrouds and stays from the height h to points on the hull. eye: True = lanyard and wooden eyes at the lower end, "tackle" = two blocks (dhows), False = just made fast"""
        out, a = [lash(self.at(h), self.d, self.rad(h), .16, r * 1.3)], self.at(h)
        for f in feet:
            f = np.asarray(f, float)
            d = unit(a - f)
            if eye == "tackle":
                b = f + d * min(2.2, np.linalg.norm(a - f) * .25)
                out += [tackle(f, b, r * .6, .26, 3, mt), line([b, a], r, sag, mt)]
            elif eye:
                b = f + d * .95
                e = lathe([(0, -.035), (.075, -.035), (.095, 0), (.075, .035), (0, .035)], 10, "wood #2b1f18")
                F = frame(d, (0, 1, 0))
                m = np.eye(4)
                m[:3, :3] = np.stack([F[:, 0], F[:, 1], F[:, 2]], 1)
                out += [e.xf(m).move(*(f + d * .12)), e.xf(m).move(*b)] + [line([f + d * .12 + F[:, 1] * q, b + F[:, 1] * q], r * .55, mt=mt, seg=4) for q in (-.045, 0, .045)]
                out.append(line([b, a], r, sag, mt))
            else:
                out.append(line([f, a], r, sag, mt))
        return join(out)


def flag(at, w=2.0, h=1.3, to=(1, -.35, 0), mt="cotton #a01818", wave=.12, waves=1.6, droop=.12, cut=0.0, taper=0.0, th=.015, nu=26, nv=9, teeth=0, seed=0, pole=(0, 0, 1)):
    """waving cloth fastened along a vertical edge that starts at `at` (upper corner by the pole) and blows towards `to`.
    pole: direction of a raked pole; cut: depth of a swallow tail (part of w); taper: narrower at the end (1 = pointed pennant); teeth: serrated border (number, Chinese flags); uv 0-1, also for pictures"""
    d = unit(np.array([to[0], to[1], 0.0]))
    s = np.array([-d[1], d[0], 0])
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    f = np.random.default_rng(seed).random(3) * 6
    x = u * (1 - cut * (1 - np.abs(2 * v - 1)) * u ** 6) * w * .96
    if teeth:
        x = x + (np.arange(nv)[:, None] % 2) * u ** 20 * w * .06
    hh = h * (1 - taper * u)
    y = wave * w * np.sin(2 * np.pi * waves * u - f[0] + v * .9) * u ** .7 * (1 - .25 * v) + wave * w * .25 * np.sin(2 * np.pi * waves * 2.3 * u + f[1] - v * 2) * u
    z = -(hh * (v - .5) + h * .5)
    if teeth:
        z[[0, -1]] += np.array([[1], [-1]]) * (np.arange(nu)[None] % 2) * h * .045
    P = np.asarray(at, float) + d * x[..., None] + s * y[..., None] + unit(pole) * z[..., None] - np.array([0, 0, 1.0]) * (droop * w * u ** 1.6)[..., None]
    N = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    g = np.stack([u, 1 - v], -1) * ((1, 1) if mt.startswith("picture") else (w, h))
    out = []
    for q, fl in ((1, False), (-1, True)):
        p = grid(P + N * th / 2 * q, mat=mt, uv=g, flip=fl)
        p.at["sail"] = np.stack([u, v, u], -1).reshape(-1, 3)
        out.append(p)
    return join(out)


# ---------------------------------------------------------------- guns
def barrel(L=1.8, bore=.09, style="iron", mt=None, seg=11):
    """gun barrel along +X, trunnions at the origin. style: iron, bronze (mouldings, dolphins), chinese (many hoops), lantaka (Malay and Philippine swivel gun with flaring muzzle and tiller)"""
    b = bore
    mt = mt or dict(iron="castiron", bronze="bronze", chinese="iron #4a4540 tarnish=.8 rough=.6", lantaka="oldbronze #7d6a3e")[style]
    a = -.43 * L
    if style == "chinese":
        pr = [(b * 1.3, a), (b * 1.42, a + .04 * L)]
        for i in range(7):
            x = a + L * (.05 + i * .135)
            r = b * (1.32 - .08 * i)
            pr += [(r, x), (r * 1.14, x + .006 * L), (r * 1.14, x + .03 * L), (r, x + .036 * L)]
        pr += [(b * .86, a + L * .94), (b * 1.0, a + L * .96), (b * 1.0, a + L)]
    elif style == "lantaka":
        pr = [(b * 1.5, a), (b * 1.5, a + .03 * L), (b * 1.25, a + .05 * L), (b * 1.3, a + .22 * L), (b * 1.5, a + .24 * L), (b * 1.5, a + .26 * L), (b * 1.15, a + .28 * L), (b * 1.05, a + .5 * L), (b * 1.25, a + .52 * L), (b * 1.0, a + .54 * L), (b * .86, a + .86 * L), (b * 1.1, a + .88 * L), (b * .95, a + .9 * L), (b * 1.35, a + .97 * L), (b * 1.5, a + L)]
    else:
        pr = [(b * 1.45, a), (b * 1.62, a + .01 * L), (b * 1.62, a + .035 * L), (b * 1.42, a + .05 * L), (b * 1.38, a + .28 * L), (b * 1.5, a + .29 * L), (b * 1.5, a + .31 * L), (b * 1.24, a + .33 * L), (b * 1.18, a + .5 * L), (b * 1.3, a + .51 * L), (b * 1.3, a + .525 * L), (b * 1.1, a + .54 * L),
              (b * .88, a + .88 * L), (b * 1.02, a + .89 * L), (b * .9, a + .905 * L), (b * 1.12, a + .965 * L), (b * 1.12, a + .985 * L), (b * 1.0, a + L)]
    m = a + L
    p = lathe(pr + [(b * .5, m), (b * .5, m - .02)], seg, mt, "x") + lathe([(b * .5, m - .02), (b * .47, m - .25 * L), (0, m - .25 * L)], 14, "plain #060505 rough=1", "x")
    if style == "lantaka":
        p = p + lathe([(b * 1.5, 0), (b * .7, -.05 * L), (b * .55, -.12 * L), (0, -.13 * L)], 14, mt, "x").move(a, 0, 0) + spar([(a - .1 * L, 0, 0), (a - .1 * L - .28, 0, -.03)], (.022, .02), "wood #3a2416", 8)
    else:
        p = p + lathe([(b * 1.45, 0), (b * .9, -.018 * L), (b * .4, -.03 * L), (b * .42, -.045 * L), (b * .62, -.06 * L), (b * .55, -.085 * L), (0, -.095 * L)], 14, mt, "x").move(a, 0, 0)
    p = p + cyl(b * .5, b * 4.0, 12, mt, "y", .006).move(0, -b * 2.0, -b * .15)
    if style == "bronze":
        h = lathe([(b * .16, -b * .5), (b * .26, 0), (b * .16, b * .5)], 8, mt)
        for s in (-1, 1):
            t = np.linspace(0, np.pi, 9)
            p = p + tube(np.stack([-.02 * L + np.cos(t) * b * .9, 0 * t + s * b * .55, b * 1.05 + np.sin(t) * b * .75], 1), b * .17, 7, mt)
    return p


def muzzle(L=1.2, bore=.09, mt="bronze", seg=10, carriage=None):
    """only the front half of a barrel along +X, for guns that look out of ports (240 triangles); the origin is where the wall is; carriage: wood of the bed end that shows in the port"""
    b, m = bore, L * .62
    p = lathe([(b * 1.32, m - L), (b * 1.22, m - .62 * L), (b * 1.34, m - .60 * L), (b * 1.34, m - .56 * L), (b * 1.14, m - .54 * L), (b * .95, m - .14 * L), (b * 1.1, m - .12 * L), (b * .98, m - .10 * L), (b * 1.22, m - .03 * L), (b * 1.18, m), (b * .55, m), (b * .5, m - .03 * L)], seg, mt, "x")
    p = p + lathe([(b * .5, m - .03 * L), (b * .47, m - .3 * L), (0, m - .3 * L)], seg, "plain #060505 rough=1", "x")
    return p + join([timber([(m - L, s * b * 1.7, -b * 1.4), (-.02, s * b * 1.7, -b * 1.4)], b * .9, b * 2.2, carriage) for s in (-1, 1)]) if carriage else p


def gun(L=1.8, bore=.09, style="iron", mount="truck", wood="wood #5b3a24", tilt=0, **kw):
    """a gun on its mount, along +X; the origin lies on the deck under the trunnions (fork: at the foot of the pivot). mount: truck (four small wheels), bed (Chinese timber bed), slide (bow gun of a galley), fork (swivel), None"""
    b = bore
    g = barrel(L, bore, style, **kw).rot("y", -tilt)
    if mount is None:
        return g
    if mount == "fork":
        g, f = swivel(L, bore, style, 0, wood, **kw)
        return (g.rot("y", -tilt) + f).move(0, 0, .34)
    h = max(.34, bore * 5)
    a = -.43 * L
    w = b * 1.7
    out = [g.move(0, 0, h)]
    if mount == "truck":
        side = [(a * .95, .16), (a * .95, h * .62), (a * .55, h * .62), (a * .55, h * .82), (a * .2, h * .82), (a * .2, h * 1.02), (.16, h * 1.02), (.2, .16)]
        for s in (-1, 1):
            out.append(plate(side, .07, wood, bevel=.01).move(0, s * w, 0))
            for x in (a * .75, .05):
                out.append(lathe([(0, -.05), (.12, -.05), (.13, 0), (.12, .05), (0, .05)], 11, wood, "y").move(x, s * (w + .1), .13))
                out.append(cyl(.03, .05, 6, "iron", "y").move(x, s * (w + .13) - .025, .13))
        for x in (a * .75, .05):
            out.append(timber([(x, -w - .1, .13), (x, w + .1, .13)], .09, .09, wood))
        out.append(timber([(a * .8, 0, h * .55), (a * .3, 0, h * .62)], w * 1.6, .06, wood))
    elif mount == "bed":
        for s in (-1, 1):
            out.append(timber([(a * 1.3, s * w, .1), (.42, s * w, .1)], .1, .2, wood))
            out.append(plate([(a * .5, .18), (a * .35, h * .95), (.14, h * 1.02), (.2, .18)], .09, wood, bevel=.012).move(0, s * w, 0))
        for x in (a * 1.1, a * .4, .32):
            out.append(timber([(x, -w - .12, .12), (x, w + .12, .12)], .1, .1, wood))
        out.append(timber([(a * .8, 0, .2), (a * .8, 0, h - b * 1.5)], w * 1.2, .12, wood, (1, 0, 0)))
    elif mount == "slide":
        for s in (-1, 1):
            out.append(timber([(a * 1.5, s * w, h * .45), (.5, s * w, h * .45)], .11, .22, wood))
        for x in (a * 1.3, a * .5, .3):
            out.append(timber([(x, -w * 1.3, h * .2), (x, w * 1.3, h * .2)], .14, .16, wood))
        out += [lash((a * .5, 0, h), (1, 0, 0), b * 1.35, .12, .02), lash((.15, 0, h), (1, 0, 0), b * 1.15, .12, .02)]
    return join(out)


def swivel(L=1.1, bore=.045, style="lantaka", post=.6, wood="wood #4a3322", **kw):
    """swivel gun for the rail: (barrel, mount), both with the origin at the pivot. post: length of the wooden post under the iron fork (0 = none)"""
    b = bore
    y = b * 1.6
    f = [timber([(0, s * y, -.2), (0, s * y, b * .5)], .022, .05, "iron", (1, 0, 0)) for s in (-1, 1)] + [timber([(0, -y - .01, -.2), (0, y + .01, -.2)], .05, .03, "iron"), spar([(0, 0, -.42), (0, 0, -.2)], (.02, .03), "iron", 7)]
    if post:
        f += [timber([(0, 0, -.34 - post), (0, 0, -.3)], .16, .16, wood, (1, 0, 0), cut=.25), lathe([(.112, -.39), (.118, -.38), (.118, -.34), (.112, -.33)], 8, "iron")]
    return barrel(L, bore, style, **kw), join(f)


# ---------------------------------------------------------------- oars, paddles
BLADES = dict(                                                  # outline of the blade: (part of its length, part of its half width)
    leaf=[(0, .16), (.15, .5), (.45, 1), (.75, .82), (1, .05)], spade=[(0, .16), (.18, .75), (.5, 1), (.9, .95), (1, .7)], square=[(0, .2), (.12, .8), (.25, 1), (1, 1)], maori=[(0, .2), (.2, .62), (.42, 1), (.7, .78), (.9, .36), (1, .04)],
    diamond=[(0, .16), (.45, 1), (1, .04)], round=[(0, .15), (.2, .8), (.5, 1), (.8, .8), (1, .1)], long=[(0, .3), (.3, .8), (.8, 1), (1, .8)], beaver=[(0, .3), (.4, .7), (.85, 1), (1, .75)])


def oar(L=4.5, blade=(1.1, .2), r=.035, style="leaf", mt="pine", grip=.3, knob="t", paint=None, bend=0.0, fine=True):
    """oar or paddle along +X, the handle end at the origin; blade: (length, breadth); style: see BLADES; knob: t, ball or None; paint: material of the blade; bend: curve of the shaft (metres); fine=False: few triangles, for long rows"""
    l, w = blade
    a = L - l
    s = [(0, r * .75), (grip, r * .85), (a * .5, r * 1.05), (a - .02, r * .95), (a + l * .25, r * .5), (L - l * .1, r * .12)]
    P = resample(np.array([(x, 0, 0) for x, _ in s]), 14 if fine else 7)
    P[:, 2] += bend * np.sin(np.pi * np.clip(P[:, 0] / L, 0, 1))
    out = [turned(tube(P, np.interp(P[:, 0], *np.array(s).T), 8 if fine else 5, mt))]
    n, m = (14, 5) if fine else (8, 3)
    x = np.linspace(0, 1, n)
    q = np.array(BLADES[style])
    h = (curve(BLADES[style])(x) if style in ("leaf", "round", "maori", "spade") else np.interp(x, q[:, 0], q[:, 1])) * w / 2
    h = np.maximum(h, .004)
    t = np.interp(x, (0, .3, 1), (r * .7, r * .42, .006))
    y = np.linspace(-1, 1, m)
    X = np.repeat((a + x * l)[:, None], m, 1)
    for sgn in (1, -1):
        Z = sgn * t[:, None] * (1 - np.abs(y) ** 1.5) + bend * np.sin(np.pi * X / L)
        out.append(grid(np.stack([X, h[:, None] * y, Z], -1), mat=paint or mt, flip=sgn > 0, uv=np.stack([X - a, h[:, None] * y], -1) if not (paint or "").startswith("picture") else np.stack([x[:, None] + 0 * y, (h[:, None] * y / w + .5)], -1)))
    if knob == "t":
        out.append(spar([(.01, -.06, 0), (.01, .06, 0)], (.016, .02, .016), mt, 7 if fine else 5, 3))
    elif knob:
        out.append(ball(r * 1.7, knob if knob != "ball" else mt, 10 if fine else 6))
    return join(out)


def paddles(hull, xs, L=1.75, sides="LR", reach=.12, dip=.62, lean=12, rake=-8, rng=None, make=None, z=None, **kw):
    """a row of paddles at the sides of a canoe, held nearly upright with the blade in the water. reach: distance of the shaft from the side; dip: how deep; lean: degrees the blade stands out; rake: degrees the blade points aft (negative: forward, ready for the stroke).
    make: function(index) -> paddle along +X. at["pull"] for Vessel.row(); the hands are at the top end and a little above the side"""
    kw.setdefault("fine", False)
    o = make or (lambda i: oar(L, **{**dict(blade=(L * .42, .15), r=.02, style="leaf"), **kw}))
    out = []
    for i, x in enumerate(xs):
        for s in sides:
            j = rng.normal(0, 1, 4) if rng is not None else np.zeros(4)
            h = float(hull.zs(x)) if z is None else z
            y = float(hull.y(x, h - .05)) + reach
            a, b = math.radians(lean + j[0] * 2), math.radians(rake + j[1] * 3)
            d = unit(np.array([-math.sin(b), math.sin(a), -math.cos(b) * math.cos(a)]))
            g = np.array([x, y, h])                             # here the shaft passes the side
            tip = (h + dip + j[2] * .04) / -d[2]
            q = o(i).rot("x", 90).aim(g - d * (L - tip), g, (0, 1, 0))
            q.at["pull"] = np.clip((q.v - g) @ d / L + 1 - tip / L, 0, 1)      # turns round the upper hand
            out.append(q if s == "L" else q.mirror("y"))
    return join(out)


def bank(hull, xs, L=5.0, z=None, drop=.05, dip=.25, sweep=0.0, inboard=.28, thole=True, sides="LR", rng=None, make=None, out=.0, **kw):
    """a row of oars over the side of a hull: pivots at the stations xs on the height z (or drop below the top edge), blades dip metres under water, sweep: degrees the blades point aft.
    make: function(index) -> oar part (default oar(L, **kw)). Returns the oars with at["pull"] for Vessel.row(); rng: small differences between the oars"""
    parts = []
    o = make or (lambda i: oar(L, **kw))
    for i, x in enumerate(xs):
        zz = float(hull.zs(x)) - drop if z is None else float(curve(z)(x)) if not np.isscalar(z) else z
        p, n = hull.side(np.array([x]), np.array([zz]), out)
        p = p[0]
        for s in sides:
            j = rng.normal(0, 1, 3) if rng is not None else np.zeros(3)
            Lo = L * (1 - inboard)
            a = math.asin(np.clip((p[2] + dip + j[0] * .05) / Lo, -.9, .9))
            b = math.radians(sweep + j[1] * 2.0)
            d = np.array([-math.sin(b) * math.cos(a), math.cos(b) * math.cos(a), -math.sin(a)])
            q = o(i).rot("x", 90 + j[2] * 6).aim(p - d * L * inboard, p, (0, 0, 1))
            q.at["pull"] = np.clip((q.v - p) @ d / Lo, 0, 1)
            if thole:
                t = join([spar([p + (.09 * k, 0, -.12), p + (.09 * k, 0, .14)], (.022, .018), "wood #4a3020", 6) for k in (-1, 1)] + [lash(p, d, .045, .07, .012, turns=2, seg=4)])
                t.at["pull"] = np.zeros(len(t.v))
                q = q + t
            parts.append(q if s == "L" else q.mirror("y"))
    return join(parts)


def _row(self, part, bone, gain=1.0, label="oars"):
    """oars or paddles made by bank(): the blades follow a bone that moves along X (they sweep in the run), the pivots stay on the hull"""
    p = part.copy()
    q = np.clip(p.at.pop("pull") * gain, 0, 1)
    p.w = {bone: q, self.R["hull"]: 1 - q}
    m = q > .8
    if m.any():
        self.put(bone, p.v[m].mean(0))
    return self.add(p, label)


Vessel.row = _row


# ---------------------------------------------------------------- roofs, houses, shields
def hoop_roof(x0, x1, half, z, rise, mats=4, hoops=.7, mt=None, frame_mt="bamboo #7d6a3c", shape=2.2, th=.05, over=.18, seed=3, ends=None, rods=5, sag=.03, r=.028, n=20):
    """arched roof of mats over bamboo hoops, along X. half (half breadth), z (height of its lower edge) and rise: numbers or [(x, value)]. mats: number of sheets laid over each other like tiles; shape: 2 = half ellipse, larger = boxier; ends: material of closed ends"""
    rng = np.random.default_rng(seed)
    hf, zf, rf = curve(half), curve(z), curve(rise)
    mt = mt or sailcloth("#8a7347", "mat", piece=(.9, .6), glow=0)

    def arc(x, u, d=0.0):                                       # u -1 (right) .. 1 (left)
        a = np.asarray(u) * np.pi / 2
        y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / shape) * (hf(x) + d)
        return np.stack([np.broadcast_to(x, y.shape), y, zf(x) + np.abs(np.cos(a)) ** (2 / shape) * (rf(x) + d)], -1)
    out = []
    k = max(2, int(round((x1 - x0) / hoops)) + 1)
    hx = np.linspace(x0 + .05, x1 - .05, k)
    for x in hx:
        out.append(bamboo(arc(x, np.linspace(-1, 1, 21)), r, .8, frame_mt, 5, 1))
    for u in np.linspace(-.92, .92, rods):
        q = np.linspace(x0, x1, 12)
        out.append(bamboo(np.array([arc(a, u, -r * 1.6) for a in q]), r * .8, .9, frame_mt, 5, 1))
    L = (x1 - x0 + 2 * over) / mats
    for i in range(mats):
        a, b = x0 - over + i * L - .12, x0 - over + (i + 1) * L + .12
        nx = max(6, int((b - a) / .24))
        x = np.linspace(a, b, nx)
        lift = .035 + .045 * (x - a) / (b - a) + rng.random() * .015
        u = np.linspace(-1.0 - rng.random() * .03, 1.0 + rng.random() * .03, n)
        w = np.min(np.abs(x[:, None] - hx[None]), 1)            # hangs a little between the hoops
        d = lift - sag * np.minimum(w / hoops * 2, 1) ** 1.5 + .012 * np.sin(x * 5 + i)
        P = np.array([arc(q, np.clip(u, -1, 1), e) - np.array([0, 0, 1.0]) * np.maximum(np.abs(u) - 1, 0)[:, None] * 3 for q, e in zip(x, d)])
        P[[0, -1], :, 0] += rng.normal(0, .02, (2, n))
        P[:, [0, -1], 2] += rng.normal(0, .02, (nx, 2))
        G = np.stack(np.meshgrid(np.linspace(0, 1, n) * np.pi / 2 * (float(hf(a)) + float(rf(a))), x), -1)
        S = grid(P, mat=mt, uv=G, flip=True)
        N = S.normals()
        S2 = S.flip()
        S2.v = S2.v - N * th
        out += [S, S2]
        for e in (P[0], P[-1], P[:, 0], P[:, -1]):              # bound edges
            out.append(tube(e + (0, 0, -th / 2), th * .62, 6, "straw #8f7a4a"))
    for u in np.linspace(-.8, .8, rods):                        # rods that hold the mats down
        q = np.linspace(x0 - over * .5, x1 + over * .5, 14)
        out.append(bamboo(np.array([arc(a, u, .09) for a in q]), r * .8, .9, frame_mt, 5, 1))
        for x in hx[::2]:
            out.append(band(arc(x, np.array(u), .075), (1, 0, 0), r * 1.5, .07))
    if ends:
        for x, o in ((x0, -1), (x1, 1)):
            c = arc(x, np.linspace(-1, 1, 25), -.02)
            out.append(Part(c, [tuple(range(25)) if o < 0 else tuple(range(24, -1, -1))], mat=ends, smooth=False).uvs(lambda q: q[:, [1, 2]]))
    return join(out)


def tile_roof(x0, x1, y0, y1, z, rise=1.2, over=.7, ridge=None, mt="plain #3b4148 rough=.55 var=.3", wood="wood #3a2a20", pitch=.28, curve_=.35, corner=.18, trim="plain #8d8f90 rough=.6"):
    """East Asian tiled roof over the rectangle x0..x1, y0..y1 whose walls end at z. ridge: length of the ridge along X (hipped roof with gables), or (x0, x1, y0, y1) of an upper storey (a skirt roof round it)"""
    a, b, c, d = x0 - over, x1 + over, y0 - over, y1 + over
    if ridge is None or np.isscalar(ridge):
        r = (x1 - x0) * .55 if ridge is None else ridge
        m = (x0 + x1) / 2
        u = (m - r / 2, m + r / 2, (y0 + y1) / 2 - .001, (y0 + y1) / 2 + .001)
    else:
        u = ridge
    drop = rise * over / ((d - c) / 2 - (u[3] - u[2]) / 2) * .55
    lo, hi = z - drop, z + rise
    C0 = np.array([(a, c), (b, c), (b, d), (a, d)], float)      # eaves, counter-clockwise
    C1 = np.array([(u[0], u[2]), (u[1], u[2]), (u[1], u[3]), (u[0], u[3])], float)
    out = []

    def slope(p0, p1, q0, q1, s, t):                            # s along the eave 0-1, t from the eave up 0-1
        e = p0 + (p1 - p0) * s[..., None]
        f = q0 + (q1 - q0) * s[..., None]
        xy = e + (f - e) * t[..., None]
        zz = lo + (hi - lo) * ((1 - curve_) * t + curve_ * t ** 2) + corner * np.abs(2 * s - 1) ** 4 * (1 - t) ** 2
        return np.concatenate([xy, zz[..., None]], -1)
    for k in range(4):
        p0, p1, q0, q1 = C0[k], C0[(k + 1) % 4], C1[k], C1[(k + 1) % 4]
        L = np.linalg.norm(p1 - p0)
        S, T = np.meshgrid(np.linspace(0, 1, max(8, int(L / .4))), np.linspace(0, 1, 9))
        P = slope(p0, p1, q0, q1, S, T)
        out += [grid(P, mat=mt), grid(P - (0, 0, .10), mat=wood, flip=True)]
        e = P[0]
        out.append(timber(e - (0, 0, .055), .05, .13, trim, cut=.1))
        w1 = np.linalg.norm(q1 - q0)
        dirn = unit(p1 - p0)
        nr = int(L / pitch)
        nn = np.append(np.array([dirn[1], -dirn[0]]), 0)
        for i in range(nr):                                     # rolls of round tiles from the eave to the ridge or to the hip
            at = (i + .5) / nr * L
            q = p0 + dirn * at
            l0, l1 = (q0 - p0) @ dirn, (q1 - p0) @ dirn
            tm = 1.0
            if at < l0:
                tm = at / l0
            if at > l1:
                tm = (L - at) / (L - l1)
            if tm < .06:
                continue
            t = np.linspace(-.02, tm, max(3, int(6 * tm) + 1))
            den = (l0 * t, L + (l1 - L) * t)
            s = np.clip((at - den[0]) / np.maximum(den[1] - den[0], 1e-6), 0, 1)
            G = slope(p0, p1, q0, q1, s, np.clip(t, 0, 1)) - nn * (t < 0)[:, None] * -.03
            a, d3 = np.radians((180, 120, 60, 0)), np.append(dirn, 0)
            R = lambda a, k: d3 * (np.cos(a) * pitch * k)[:, None] + np.array([0, 0, 1.0]) * (np.sin(a) * pitch * k)[:, None]
            out.append(grid(G[None] + R(a, .29)[:, None] + (0, 0, .005), mat=mt, flip=True))
            e = R(np.linspace(0, 2 * np.pi, 9)[:-1], .31) + G[0] + (0, 0, .03) + nn * .02
            out.append(Part(e, [tuple(range(8))[::-1]], mat=trim, smooth=False))
    for k in range(4):                                          # hips
        t = np.linspace(0, 1, 9)
        s = np.zeros(9)
        G = slope(C0[k], C0[(k + 1) % 4], C1[k], C1[(k + 1) % 4], s, t) + (0, 0, .09)
        G[0] += (0, 0, .05)
        out.append(prism(G, squared(.2, .2, .3), trim))
        out.append(box(.2, .16, .26, trim, .03).move(*(G[0] + (0, 0, .04))))
    if ridge is None or np.isscalar(ridge):
        G = np.array([(u[0] - .18, 0, hi), (u[0], 0, hi - .02), ((u[0] + u[1]) / 2, 0, hi - .05), (u[1], 0, hi - .02), (u[1] + .18, 0, hi)]) + (0, (y0 + y1) / 2, .16)
        out.append(prism(path(G, 12), squared(.24, .36, .2), trim))
        for x in (u[0] - .2, u[1] + .2):
            out.append(box(.12, .3, .5, trim, .03).move(x, (y0 + y1) / 2, hi + .2))
    return join(out)


def gable_roof(x0, x1, y0, y1, z, rise=1.0, over=.4, along="x", mt="planks", ridge_mt="wood #3a2a20", ends=None, wide=.28, sag=.0, th=.06, seed=0):
    """plain roof with two slopes over the rectangle x0..x1, y0..y1, walls end at z. along: direction of the ridge; mt: "planks" (boards down the slope with battens), "thatch" (reeds in layers) or any material; ends: material of the gables"""
    if along == "y":
        return gable_roof(y0, y1, -x1, -x0, z, rise, over, "x", mt, ridge_mt, ends, wide, sag, th, seed).rot("z", 90)
    rng, out, w, ym = np.random.default_rng(seed), [], (y1 - y0) / 2, (y0 + y1) / 2
    a, b, k = x0 - over, x1 + over, 1 + over / w
    top = lambda x: z + rise - sag * 4 * ((x - a) / (b - a)) * (1 - (x - a) / (b - a))
    p = lambda x, t, s, d=0.0: np.array([x, ym + s * w * k * t, top(x) - rise * k * t + d])
    for s in (-1, 1):
        if mt == "thatch":
            for i in range(6):                                  # every layer lies over the next lower one
                t0, t1 = max(i / 6 - .02, 0), (i + 1) / 6 + .05
                x = np.linspace(a, b, max(8, int((b - a) / .12)))
                e = rng.normal(0, .02, len(x))
                up = np.stack([p(q, t0, s, .05 + .02 * (5 - i) / 5) for q in x])
                lo = np.stack([p(q, t1 + f, s, .14) for q, f in zip(x, e)])
                out.append(grid(np.stack([lo - (0, 0, .11), lo, (lo + up) / 2 + (0, 0, .02), up]), mat="straw #8a7347", flip=s > 0))
        else:
            m = planks("#5b4a38", wet=0, wear=.5) if mt == "planks" else mt
            n = max(2, int((b - a) / wide))
            for i in range(n):
                x = a + (b - a) * (i + .5) / n
                out.append(vary(timber([p(x, 0, s, .01 * (i % 2)), p(x, 1 + rng.normal(0, .012), s, .01 * (i % 2))], (b - a) / n * .97, th, m if m not in RAW else "wood #5b4a38", (0, 0, 1), cut=.12), rng))
            for t in (.25, .62, .93):
                out.append(timber([p(a - .03, t, s, th), p(b + .03, t, s, th)], .07, .06, ridge_mt))
        for x in (a + .02, b - .02):                            # barge boards
            out.append(timber([p(x, -.01, s, -.02), p(x, 1.02, s, -.02)], .07, .2, ridge_mt))
    out.append(timber(np.stack([p(q, 0, 1, th + .05) for q in np.linspace(a - .06, b + .06, 7)]), .24, .13, ridge_mt))
    if ends:
        for x, o in ((x0, -1), (x1, 1)):
            q = np.array([(x, y0, z), (x, y1, z), (x, ym, z + rise * .98)])
            out.append(Part(q, [(0, 1, 2) if o > 0 else (2, 1, 0)], mat=ends, smooth=False).uvs(lambda v: v[:, [1, 2]]))
    return join(out)


def shield(r=.42, style="rattan", mt="straw #9b7c46", face=None, dome=.28, n=22, strips=None, rim="wood #4a2f1c"):
    """round shield lying in the XY plane, face up +Z. style: rattan (coiled rings), plain (wood, metal, hide) or boss (hide with a raised rim and a boss: Ethiopia, Arabia, India); face: a picture file; strips: metal of ornaments (boss, crossed bands, studs)"""
    q = np.linspace(0, 1, 26)
    z = dome * r * (1 - q ** 2)
    if style == "rattan":
        z = z + .008 * np.abs(np.sin(q * np.pi * 9))
    elif style == "boss":
        z = r * (dome * (1 - q ** 1.5) + .16 * np.exp(-(q / .2) ** 2) + .05 * np.exp(-((q - .62) / .05) ** 2) + .07 * smooth(q, .86, 1))
    p = lathe(np.stack([q[::-1] * r, z[::-1]], 1), n, mt)
    if face:
        p = p.mat("picture file=%s" % face)
        p.uv = p.v[p.lv][:, :2] / (2 * r) + .5
    b = lathe(np.stack([q[::-1] * r * .98, z[::-1] - .03], 1), n, mt).flip()
    p = p + b + tube(np.stack([np.cos(a := np.linspace(0, 2 * np.pi, n + 1)[:-1]) * r, np.sin(a) * r, 0 * a + z[-1] - .005], 1), .05 * r, 6, rim, closed=True)
    if strips:
        f = lambda t: np.interp(t, q, z) + .006
        p = p + lathe([(r * .16, f(.16)), (r * .1, f(.1) + .012), (0, f(0) + .03)], 12, strips)
        for k in range(4):
            t = np.linspace(.2, .84, 15)
            c, d = np.array([math.cos(k * np.pi / 2 + .4), math.sin(k * np.pi / 2 + .4)]), np.array([-math.sin(k * np.pi / 2 + .4), math.cos(k * np.pi / 2 + .4)])
            p = p + grid(np.stack([np.c_[c * (t * r)[:, None] + d * (e * r * .045 * (1.7 - t[:, None])), f(t)] for e in (1, 0, -1)]), mat=strips)
            p = p + rivets([np.r_[(c * math.cos(b) + d * math.sin(b)) * r * .74, f(.74)] for b in (.35, .6, .97, 1.22)], .012, strips)
    return p


def spear(L=2.1, head=(.34, .075), r=.014, mt="wood #6b4a2c", metal="iron", butt=True, tuft_=None):
    """spear, lance or harpoon along +X, the point at x = L; head: (length, breadth); tuft_: material of feathers or hair below the head"""
    l, w = head
    a = L - l
    t = np.linspace(0, 1, 9)
    h = np.maximum(np.interp(t, (0, .15, .4, 1), (.18, .3, 1, .03)) * w / 2, .003)
    y = np.array([-1, 0, 1.0])
    p = turned(tube(resample(np.array([(0, 0, 0), (a + l * .2, 0, 0)]), 5), r, 6, mt))
    for s in (1, -1):
        p = p + grid(np.stack([np.repeat((a + t * l)[:, None], 3, 1), h[:, None] * y, s * np.array([0, 1, 0]) * np.minimum(h, .008)[:, None]], -1), mat=metal, flip=s > 0)
    p = p + lathe([(r * 1.3, a - .1), (r * 1.7, a), (r * 1.2, a + l * .22)], 7, metal, "x")
    if butt:
        p = p + lathe([(r * 1.2, .16), (r * 1.4, .02), (.002, -.05)], 7, metal, "x")
    return p + tuft(9, .16, .03, tuft_, 170, .1).rot("y", -90).move(a - .1, 0, 0) if tuft_ else p


def fish(L=.4, mt="leather #6a6a60 rough=.35", n=9):
    """a fish along +X, lying on its side"""
    t = np.linspace(0, 1, n)
    h = np.interp(t, (0, .08, .3, .6, .86, 1), (.012, .07, .13, .10, .03, .025)) * L
    p = sweep(np.stack([t * L * .84, 0 * t, 0 * t], 1), ring(8), mt, up=(0, 0, 1), scale=np.stack([h, h * .45], 1))
    return p + plate([(.8, 0), (1.0, .11), (.95, 0), (1.0, -.11)], .008, mt, plane="xy").scale(L) + plate([(.3, .11), (.45, .19), (.62, .09)], .006, mt, plane="xy").scale(L)


def faggot(L=1.1, r=.16, n=24, mt="wood #5b4632", cut="wood #a98a60", seed=0):
    """tied bundle of firewood or poles along X, lying on z = 0"""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        a, q = i * 2.4 + rng.normal(0, .2), r * math.sqrt((i + .5) / n)
        c, d = np.array([math.cos(a), math.sin(a)]) * q, rng.normal(0, .016, 2)
        l, o, w = L * rng.uniform(.8, 1.1), rng.normal(0, .05), r * rng.uniform(.12, .23)
        P = path([(o - l / 2, *(c - d)), (o - l * .15, *(c + rng.normal(0, .012, 2))), (o + l * .2, *(c + rng.normal(0, .012, 2))), (o + l / 2, *(c + d))], 7)
        k = 6
        p = turned(tube(P, w * np.linspace(1.1, .85, 7) * rng.uniform(.94, 1.06, 7), k, mt, caps=False))
        for e, f in ((0, list(range(k))), (6, list(range(k))[::-1])):
            p = p + Part(p.v[e * k:e * k + k], [tuple(f)], mat=cut, smooth=False).uvs(lambda q: q[:, 1:])
        out.append(vary(p, rng, .2))
    return join(out + [lash((s * L * .28, 0, 0), (1, 0, 0), r * 1.1, .05, .012, turns=2) for s in (-1, 1)]).move(0, 0, r)


# ---------------------------------------------------------------- reeds, logs, hides
def bundle(P, r, n=30, stalk=.014, mt=None, bind=.5, rope=.012, seed=0, fray=.0, layers=1, flat=1.0, bind_mt=None, jitter=.25, up=(0, 0, 1), first=.5):
    """a bundle of reeds along points: n visible stalks round a core. r: radius, a number or one per point; flat: height / breadth; bind: distance of the ropes round it (0 = none); fray: how far the ends splay (metres)"""
    rng, mt = np.random.default_rng(seed), mt or reed()
    P = np.asarray(P, float)
    r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(r)), np.atleast_1d(np.asarray(r, float)))
    T, S, N = frames(P, up)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    cuts = np.arange(bind * first, L[-1], bind) if bind else np.array([])
    pinch = np.ones(len(P))
    for c in cuts:
        pinch -= .10 * np.exp(-((L - c) / (bind * .12)) ** 2)
    R, tail = r * pinch, []
    core = R * .93
    if fray:                                                    # no core shows in the brush at the end
        core = core * (1 - smooth(L, L[-1] - fray * 4, L[-1] - fray * 1.5) * .97)
        for i in range(n // 2):
            a, k = rng.random() * 6.28, max(2, int(np.searchsorted(L, L[-1] - fray * 5)))
            q = np.clip((L[k:] - L[k]) / (L[-1] - L[k]), 0, 1)
            e = R[k:] * rng.uniform(.1, .75) * (1 + .6 * q ** 2)
            stub = P[k:] + S[k:] * (np.cos(a) * e)[:, None] + N[k:] * (np.sin(a) * e * flat)[:, None] + T[k:] * (q * fray * rng.uniform(-.9, .5))[:, None]
            if len(stub) > 1:
                tail.append(vary(turned(tube(stub, stalk * rng.uniform(.8, 1.1), 4, mt)), rng, .16, .03))
    out = [turned(sweep(P, ring(12), mt, up=up, scale=np.stack([core, core * flat], 1)))] + tail
    for i in range(n):
        a = 2 * np.pi * (i + rng.normal(0, jitter) * .5) / n
        w = np.minimum(stalk, 2 * np.pi * R / n * .62) * rng.uniform(.8, 1.15)
        d = R + stalk * rng.uniform(-.5, .5)
        a = a + .03 * np.sin(L / L[-1] * rng.uniform(4, 9) + rng.random() * 6)
        Q = P + S * (np.cos(a) * d)[:, None] + N * (np.sin(a) * d * flat)[:, None]
        if fray:
            e = np.clip((L - (L[-1] - fray * 4)) / (fray * 4), 0, 1) ** 2 * fray * rng.uniform(.3, 1.2)
            Q = Q + S * (np.cos(a) * e)[:, None] + N * (np.sin(a) * e * flat)[:, None] + T * (e * rng.uniform(-.6, .8))[:, None]
        out.append(vary(turned(tube(Q, w, 5, mt)), rng, .16, .035))
    for c in cuts:
        i = np.interp(c, L, np.arange(len(L)))
        k = int(i)
        f = i - k
        at = P[k] * (1 - f) + P[min(k + 1, len(P) - 1)] * f
        rr = float(np.interp(c, L, R)) + stalk * .7
        a = np.linspace(0, 2 * np.pi * 2, 2 * max(14, n // 2))
        s, u_, t = S[k], N[k], T[k]
        out.append(line(at + s * (np.cos(a) * rr)[:, None] + u_ * (np.sin(a) * rr * flat)[:, None] + t * ((a / a[-1] - .5) * rope * 3)[:, None], rope, mt=bind_mt, seg=5))
    return join(out)


# ---------------------------------------------------------------- carving: curves in the XY plane, raised by relief(), laid on the hull by Hull.lay(), Hull.lay_end() or .xf()
def spiral(x=0, y=0, r=.3, turns=1.6, a0=0.0, sign=1, end=.1, n=None, tail=()):
    """scroll from the radius r inwards; tail: points that lead to it"""
    n = n or int(14 * turns) + 4
    a = np.linspace(0, turns * 2 * np.pi, n)
    q = r * (1 - (1 - end) * (a / a[-1]) ** .9)
    P = np.stack([x + np.cos(math.radians(a0) + sign * a) * q, y + np.sin(math.radians(a0) + sign * a) * q], 1)
    if len(tail):
        t = path(np.concatenate([np.asarray(tail, float), P[:3]]), max(8, 4 * len(tail)))
        P = np.concatenate([t[:-2], P[2:]])
    return P


def vine(w, h, n=4, curl=1.3, leaves=True, both=True):
    """running scroll in a band w wide and h high, from the middle outwards when both: [(points, breadth), ...] for relief()"""
    out = []
    k = w / 2 if both else w
    L = k / n
    for s in ((-1, 1) if both else (1,)):
        x = np.linspace(0, k, n * 8 + 1)
        f = lambda q: np.stack([s * q + (0 if both else -w / 2), h * .30 * np.sin(q / L * np.pi)], 1)
        out.append((f(x), (h * .13, h * .09)))
        for i in range(n):
            u = 1 if i % 2 == 0 else -1
            c = f(np.array([(i + .5) * L]))[0]
            out.append((spiral(c[0], c[1] - u * h * .33, h * .27, curl, 90 * u, -s * u), (h * .11, h * .05)))
            if leaves:
                for d in (-.33, .33):
                    a = f(np.array([(i + .5 + d) * L]))[0]
                    out.append((np.array([a, a + (s * d * L * .35, u * h * .14), a + (s * d * L * .5, u * h * .27)]), (h * .04, h * .16, h * .02)))
    return out


def rosette(r=.2, petals=8, x=0, y=0):
    """flower or star of petals"""
    out = [(np.array([(x - r * .13, y), (x + r * .13, y)]), (r * .2, r * .34, r * .2))]
    for a in np.arange(petals) * 2 * np.pi / petals:
        d = np.array([math.cos(a), math.sin(a)])
        out.append((np.array([(x, y) + d * r * .26, (x, y) + d * r * .62, (x, y) + d * r]), (r * .1, r * 1.9 / petals, r * .06)))
    return out


def arch(w, h, kind="persian", n=17, foot=0.0):
    """outline of an arched opening, from the left foot over the top to the right foot. kind: persian (pointed, keeled), round, ogee, lobed (Indian)"""
    t = np.linspace(0, np.pi, n)
    r = w / 2
    s = h - r * dict(persian=1.15, round=1.0, ogee=1.35, lobed=1.1)[kind]
    q = np.stack([-np.cos(t) * r, np.sin(t) * r], 1)
    if kind == "persian":
        q[:, 1] = r * 1.15 * (1 - np.abs(np.cos(t)) ** 1.6) ** .72
    elif kind == "ogee":
        q[:, 1] = r * (np.sin(t) ** .9 * .95 + .4 * np.exp(-((t - np.pi / 2) / .22) ** 2))
    elif kind == "lobed":
        q *= (1.1 - .10 * np.abs(np.cos(t * 5)))[:, None]
    return np.concatenate([[(-r, foot)], q + (0, s), [(r, foot)]])


def relief(curves, h=.03, mt="wood #8a6238", cross="round"):
    """raised carving on a flat ground (XY plane, +Z out). curves: [(points, breadth), ...]; breadth: a number or several from start to end. cross: section, round, flat or ridge (cheapest)"""
    out = []
    v, z = [np.array(q) for q in dict(round=((-1, -.6, 0, .6, 1), (0, .78, 1, .78, 0)), flat=((-1, -.8, .8, 1), (0, 1, 1, 0)), ridge=((-1, 0, 1), (0, 1, 0)))[cross]]
    for P, w in curves:
        P = np.asarray(P, float)
        P = path(P, 4 if cross == "ridge" else 7) if len(P) == 3 else P
        w = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(w)), np.atleast_1d(np.asarray(w, float)))
        T = unit(np.gradient(P, axis=0))
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        Q = P[None] + N[None] * (v[:, None] * w / 2)[..., None]
        Z = z[:, None] * h * np.minimum(1, w / w.max() * 1.4) ** .6
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        out.append(grid(np.concatenate([Q, Z[..., None]], -1), mat=mt, uv=np.stack([np.repeat(L[None], len(v), 0), v[:, None] * w[None] / 2], -1)))
    return join(out)


def takarangi(x=0, y=0, r=.4, turns=1.6, w=.07, a0=0.0, sign=1, links=5):
    """Maori double spiral: two ribbons that run into each other, joined by small bridges; curves for relief() and openwork()"""
    out = [(spiral(x, y, r, turns, a0 + q, sign, .12, int(26 * turns)), (w, w, w * .7)) for q in (0, 180)]
    a = np.linspace(.12, turns * .82, int(links * turns))
    f = lambda q: r * (1 - .88 * (q / turns) ** .9)
    for q in a:
        r0, r1 = f(q), f(min(q + .5, turns))
        for b in (0, np.pi):
            t = math.radians(a0) + b + sign * q * 2 * np.pi
            d = np.array([math.cos(t), math.sin(t)])
            out.append((np.array([(x, y) + d * r0, (x, y) + d * r1]), w * .55))
    return out


def openwork(curves, th=.08, mt=None):
    """pierced carving that is seen from both sides, standing in the XZ plane: every curve [(x, z), ...] becomes a ribbon; th: thickness across"""
    out = []
    for P, w in curves:
        P = np.asarray(P, float)
        w = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(w)), np.atleast_1d(np.asarray(w, float)))
        Q = np.stack([P[:, 0], 0 * P[:, 0], P[:, 1]], 1)
        T, S, N = frames(Q, (0, 1, 0))                          # S lies in the panel, N across it
        k = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        L = np.concatenate([[0], np.cumsum(k)])
        for s in (1, -1):
            o = np.array([(-.5, 0), (-.42, .5), (0, .62), (.42, .5), (.5, 0)]) * (1, s)
            R = Q[:, None] + S[:, None] * (o[None, :, :1] * w[:, None, None]) + N[:, None] * (o[None, :, 1:] * th)
            out.append(grid(R.transpose(1, 0, 2), mat=mt or carved(), flip=s < 0, uv=np.stack([np.repeat(L[None], 5, 0), np.repeat(np.linspace(0, 1, 5)[:, None], len(P), 1)], -1)))
    return join(out)


def panel(A, B, r=.45, w=.07, turns=1.4, ribs=2, frame_=.09, links=4):
    """curves that fill the space between two edge lines A and B (points (x, z)) with a chain of double spirals, a frame and ribs running through (canoe sternposts, prows, transoms)"""
    A, B = path(A, 40), path(B, 40)
    out = [(A, frame_), (B, frame_), (np.stack([A[-1], (A[-1] + B[-1]) / 2 + (A[-1] - A[-4]) * .15, B[-1]]), frame_), (np.stack([A[0], B[0]]), frame_)]
    out[2] = (path(out[2][0], 7), frame_)
    for k in range(ribs):
        q = .5 + (k - (ribs - 1) / 2) * .16
        out.append((A * (1 - q) + B * q, w * .7))
    C, W = (A + B) / 2, np.linalg.norm(A - B, axis=1)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    s, i = .02, 0
    while True:
        wd = float(np.interp(s, L, W))
        rr = wd * r
        if s + rr * 2 > L[-1]:
            break
        c = [np.interp(s + rr * 1.05, L, C[:, j]) for j in (0, 1)]
        out += takarangi(c[0], c[1], float(np.interp(s + rr, L, W)) * r, turns, w, 90 * i, 1 if i % 2 else -1, links)
        s += rr * 2.08
        i += 1
    return out


def mask(style="maori", size=.45, mt=None, h=.055, dark="#140d0a", eye="pearl #7fa79c", ratio=.6, deep=1.0):
    """carved head, size metres high, facing +X, the origin in its middle, to be joined to a post or slab behind it. style: maori (ridged brows, shell eyes, tongue out), beast (snout with fangs, African, Indian and Malay prows), bird (hooked beak, Northwest Coast, Garuda).
    mt: carved() draws ridges round the eyes and the mouth; or any other material. deep: stretches it forward"""
    s = Sculpt(sym=True)
    s.ell((-.08, 0, .02), (.32, .41, .49), .05)
    if style == "maori":
        s.line([(.27, .03, .24), (.25, .20, .36), (.06, .37, .38)], (.08, .095, .06), .035)
        s.line([(.20, .10, -.02), (.25, .24, -.06), (.12, .38, .06), (-.02, .41, .28)], (.04, .055, .05, .04), .03)
        s.ball((.19, .205, .14), .105, .02)
        s.ell((.30, 0, .02), (.13, .095, .15), .04).ball((.30, .10, -.07), .07, .03)
        s.line([(.31, 0, -.17), (.29, .17, -.13), (.13, .35, -.22)], (.05, .06, .05), .025)
        s.line([(.29, 0, -.47), (.24, .19, -.43), (.12, .35, -.28)], (.055, .06, .05), .025)
        s.cut("ell", (.29, 0, -.30), (.20, .23, .09), k=.02)
        s.cap((.12, 0, -.32), (.50, 0, -.56), .085, .06, .02, flat=((.5, 0, .86), .45))
        eyes, mid = [(.255, .215, .145, .06)], [(.25, .21, .14), (.28, 0, -.30)]
    elif style == "bird":
        s.ell((.30, 0, .02), (.42, .20, .24), .08).line([(.45, 0, .12), (.78, 0, .06), (.88, 0, -.14), (.80, 0, -.30)], (.15, .12, .08, .03), .05)
        s.line([(.35, 0, -.20), (.68, 0, -.20)], (.10, .05), .04)
        s.line([(.22, .12, .30), (.04, .34, .30), (-.20, .38, .16)], (.06, .08, .05), .03)
        s.ball((.13, .30, .14), .11, .02)
        eyes, mid = [(.19, .375, .15, .055)], [(.17, .33, .14), (.6, 0, 0)]
    else:
        s.ell((.34, 0, -.05), (.40, .22, .20), .08).ell((.66, 0, .02), (.12, .14, .11), .05)
        s.line([(.22, .08, .28), (.03, .30, .32), (-.15, .36, .20)], (.07, .09, .05), .03)
        s.ball((.14, .24, .17), .10, .02)
        s.line([(.12, .20, -.36), (.47, .10, -.34), (.64, 0, -.28)], (.10, .08, .06), .05)
        s.cut("ell", (.50, 0, -.19), (.34, .20, .05), k=.02)
        s.line([(-.14, .28, .34), (-.26, .36, .62)], (.10, .03), .04)
        s.cap((.62, .10, -.17), (.64, .10, -.28), .03, .008, .01).cap((.47, .13, -.27), (.47, .13, -.14), .03, .008, .01)
        eyes, mid = [(.20, .305, .18, .055)], [(.2, .3, .18), (.6, 0, -.2)]
    mt = mt or carved("#54200f", "#140d0a", 1, .05)
    p = s.mesh(h, mat=mt)
    p = p.decimate(ratio) if ratio < 1 else p
    if mt in RAW:
        def rings(P):                                           # the ridges run round the nearest eye or the mouth
            Q = P * (1, 0, 1) + np.abs(P) * (0, 1, 0)
            D = np.stack([np.linalg.norm(Q - m, axis=1) for m in mid], 1)
            k = np.repeat(np.argmin(D.reshape(-1, 3, len(mid)).mean(1), 1), 3) if len(P) % 3 == 0 else np.argmin(D, 1)
            q = Q - np.array(mid)[k]
            r = D[np.arange(len(P)), k]
            return np.stack([np.arctan2(q[:, 2], q[:, 1]) * r * size, r / .075], 1)
        p = p.uvs(rings)
    for x, y, z, r in eyes:
        p = p + join([ball(r, eye, 10).move(x, q * y, z) + ball(r * .45, "plain " + dark, 8).move(x + r * .7, q * y * 1.03, z) for q in (-1, 1)])
    return p.scale((size * deep, size, size))


def tuft(n=7, L=.12, w=.022, mt="feather #d3cec1", spread=80, lift=.5, seed=0):
    """small bunch of feathers at the origin, spreading round +Y in the XY plane and standing off it (+Z)"""
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        a = math.radians(90 + (i / max(n - 1, 1) - .5) * 2 * spread + r.normal(0, 6))
        d, l = np.array([math.cos(a), math.sin(a), 0]), L * r.uniform(.75, 1.1)
        q = np.array([[0, 0, 0], d * l * .55 + (0, 0, l * lift), d * l + (0, 0, l * lift * .9)])
        s = np.array([-d[1], d[0], 0]) * w / 2
        out.append(grid(np.stack([q - s * np.array([[.3], [1], [.15]]), q + s * np.array([[.3], [1], [.15]])]), mat=mt, uv=np.stack([np.repeat([[0, .5, 1.0]], 2, 0), np.repeat([[-1.0], [1.0]], 3, 1)], -1)))
    return join(out)


def feathers(P, L=.22, step=.05, w=.05, mt="feather #d9d5c9", angle=40, both=True, seed=0, cord=.012):
    """string of feathers along points (streamers, fringes): every feather leaves the line at angle degrees, hanging; both: on two sides"""
    P = np.asarray(P, float)
    K = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    n = max(2, int(K / step))
    Q, r = resample(P, n), np.random.default_rng(seed)
    T = unit(np.gradient(Q, axis=0))
    S = unit(np.cross(T, (0, 0, 1.0)) + 1e-6)
    out = [tube(P, cord, 4, "rope")]
    A = []
    for i in range(n):
        for s in ((-1, 1) if both else (1,)):
            a = math.radians(angle + r.normal(0, 9))
            d = T[i] * math.cos(a) + S[i] * s * math.sin(a) + r.normal(0, .12, 3)
            d = unit(d)
            u = unit(np.cross(d, S[i] + T[i] * .3))
            l = L * r.uniform(.7, 1.15)
            q = np.array([Q[i], Q[i] + d * l * .5, Q[i] + d * l - (0, 0, l * .15)])
            A.append(grid(np.stack([q - u * w / 2 * np.array([[.3], [1], [.1]]), q + u * w / 2 * np.array([[.3], [1], [.1]])]), mat=mt, uv=np.stack([np.repeat([[0, .5, 1.0]], 2, 0), np.repeat([[-1.0], [1.0]], 3, 1)], -1)))
    return join(out + A)


def crest(kind="wheel", r=1.0, n=9):
    """signs of families, lords and pirates as flat curves for relief(crest(..), .03, mt, "flat"). kind: wheel (ring in four arcs with six petals), tomoe (three commas in a ring), sun (rays), star, crescent, cross"""
    a = lambda a0, a1, q, n=n: np.stack([np.cos(t := np.radians(np.linspace(a0, a1, n))) * q * r, np.sin(t) * q * r], 1)
    if kind == "wheel":
        return [(a(90 * i + 9, 90 * i + 81, .92), .14 * r) for i in range(4)] + [(np.array([(0, 0), (.42, 0), (.70, 0)]) @ rot("z", 60 * i + 30)[:2, :2].T * r + a(60 * i + 30, 60 * i + 30, .10, 1), (.05 * r, .33 * r, .20 * r)) for i in range(6)]
    if kind == "tomoe":
        return [(np.stack([np.cos(t := np.radians(np.linspace(0, 165, 14) + 120 * i)) * (q := np.linspace(.36, .74, 14)) * r, np.sin(t) * q * r], 1), np.array([.30, .46, .40, .28, .16, .02]) * r) for i in range(3)] + [(a(0, 360, .94, 37), .09 * r)]
    if kind == "sun":
        return [(a(0, 360, .28, 25), .50 * r)] + [(a(22.5 * i, 22.5 * i, .62, 1) * [[1]] + np.array([[-.12], [.0], [.36 if i % 2 else .2]]) * a(22.5 * i, 22.5 * i, 1, 1), (.09 * r, .11 * r, .01 * r)) for i in range(16)]
    if kind == "star":
        return [(np.stack([a(72 * i + 90, 72 * i + 90, .0, 1)[0], a(72 * i + 90, 72 * i + 90, .45, 1)[0], a(72 * i + 90, 72 * i + 90, 1, 1)[0]]), (.42 * r, .30 * r, .01 * r)) for i in range(5)]
    if kind == "crescent":
        return [(a(55, 305, .72, 26), np.array([.02, .30, .50, .56, .50, .30, .02]) * r)]
    return [(np.array([(-1, 0), (0, 0), (1, 0)]) * r, (.42 * r, .26 * r, .42 * r)), (np.array([(0, -1), (0, 0), (0, 1)]) * r, (.42 * r, .26 * r, .42 * r))]


def clouds(w=2.0, h=1.0, n=9, seed=0, r=(.16, .34)):
    """heap of scrolling clouds or waves (East Asia) filling a field w x h: curves for relief(); r: sizes of the curls as a part of h"""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        q = h * rng.uniform(*r)
        x, y = w * ((i + .5) / n - .5) + rng.normal(0, .02) * w, (h - q * 2) * (((i * .618) % 1) - .5)
        s = 1 if rng.random() < .5 else -1
        out.append((spiral(x, y, q, 1.35, 90 - 90 * s, s, .15, 20, tail=[(x + s * q * 2.3, y - q * .95), (x + s * q * 1.5, y - q * .75)]), (.04 * h, q * .5, q * .42, q * .22)))
    return out


def lock(p, d, L=.4, w=.1, side=(0, 1, 0), curl=.16, mt="gold #8a6a30 rough=.5", th=.4, n=6):
    """one flame-like tuft (mane, fins, flames) from p along d, bent to `side`"""
    d, side, t = unit(d), unit(side), np.linspace(0, 1, n)
    P = np.asarray(p, float) + d * L * t[:, None] + side * (np.sin(t * 4.2) * curl * L)[:, None]
    return prism(P, np.array([(.5, 0), (0, .5 * th), (-.5, 0), (0, -.5 * th)]) * w, mt, up=np.cross(d, side), scale=np.interp(t, (0, .25, 1), (.7, 1, .04)))


def strands(p, d, L=.6, n=16, w=.03, mt="hair #d6d1c6", fall=1.0, spread=.35, seed=0, k=7):
    """hair, yak tail or fibres from a point along d that fall over (plumes, tassels, beards, fringes)"""
    rng, out, t = np.random.default_rng(seed), [], np.linspace(0, 1, k)[:, None]
    for i in range(n):
        e = unit(unit(d) + rng.normal(0, spread, 3))
        l = L * rng.uniform(.75, 1.1)
        P = np.asarray(p, float) + e * l * t * (1 - .3 * t * fall) - np.array([0, 0, 1.0]) * fall * l * .75 * t ** 2
        s = unit(np.cross(np.gradient(P, axis=0), unit(rng.normal(0, 1, 3)))) * w / 2 * np.interp(t, (0, .3, 1), (.5, 1, .15))
        out.append(vary(grid(np.stack([P - s, P + s]), mat=mt, uv=np.stack([np.stack([0 * t[:, 0], t[:, 0] * l], 1), np.stack([0 * t[:, 0] + w, t[:, 0] * l], 1)])), rng, .08, .01))
    return join(out)


def dragon_head(size=1.0, mt="gold #7f6230 rough=.5", red="lacquer #6d1610", hair="gold #5d4722 rough=.6", bone="ivory #b8ab88", h=.034, ratio=.55, horns=True, whiskers=True, mane=16, open_=1.0):
    """dragon's head facing +X, about `size` long from the nape to the nose, the neck joins at (-.3, 0, -.1) * size. horns: branched antlers (False for a naga or serpent); mane: number of flame locks; bone: teeth"""
    s = Sculpt(sym=True)
    o = .045 * open_
    s.ell((-.12, 0, .06), (.27, .21, .22), .05).ell((.20, 0, .03), (.30, .14, .11), .08).ell((.43, 0, .06), (.10, .125, .08), .05)
    s.ball((.46, .078, .085), .058, .025).cut("ball", (.53, .09, .09), .026, k=.012)
    s.line([(.54, .02, -.02), (.42, .13, -.04), (.18, .165, -.04), (-.02, .23, -.09)], (.03, .038, .034, .03), .025)
    s.line([(.27, .045, .13), (.15, .12, .22), (-.03, .215, .26), (-.25, .27, .31)], (.03, .062, .07, .015), .025)
    s.ball((-.05, .185, -.07), .11, .05).ball((.10, .13, .125), .08, .025)
    s.line([(-.14, .15, -.18 - o), (.10, .12, -.26 - o), (.32, .06, -.245 - o * 1.6), (.40, 0, -.225 - o * 1.7)], (.09, .058, .045, .05), .04)
    s.ell((.10, 0, -.27 - o), (.26, .10, .04), .04).cut("ell", (.27, 0, -.135 - o * .5), (.37, .16, .06 + o), k=.02)
    s.line([(.30, .10, .07), (.20, .135, .03), (.06, .17, .0)], (.018, .02, .015), .015)
    s.bump(lambda P: .010 * np.sin(P[:, 0] * 58) * (P[:, 2] > .02) * smooth(np.abs(P[:, 1]), .11, .02) + .006 * np.sin(P[:, 0] * 45 + np.abs(P[:, 1]) * 50) * (P[:, 0] < -.02))
    p = s.mesh(h, mat=mt)
    out = [p.decimate(ratio) if ratio < 1 else p]
    t2 = lambda x, y, z, l, r: spar([(x, y, z), (x + l * .12, y, z - l)], (r, r * .12), bone, 6, 3)
    side = [t2(x, float(np.interp(x, (.1, .3, .5), (.155, .125, .06))), -.05, .045, .016) for x in np.linspace(.10, .46, 7)] + [t2(.41, .10, -.045, .14, .024), t2(.33, .085, -.215 - o * 1.4, -.10, .02)] + [t2(x, .10, -.215 - o * 1.3, -.04, .013) for x in (.08, .16, .24)]
    side += [ball(.058, "pearl #c9a23c", 12).move(.135, .155, .13), ball(.028, "plain #0c0806 rough=.2", 8).move(.172, .18, .145)]
    side += [plate([(0, 0), (.10, .055), (.24, .02), (.12, -.045)], .02, mt, plane="xy", bevel=.004).rot("y", 25).rot("z", 150).move(-.14, .20, .12)]
    if horns:
        side += [spar(path([(-.14, .12, .24), (-.32, .19, .38), (-.50, .21, .46), (-.70, .18, .62)], 9), (.042, .034, .012), hair, 7), spar(path([(-.34, .19, .39), (-.40, .23, .54), (-.36, .25, .68)], 6), (.03, .01), hair, 6)]
    if whiskers:
        side.append(tube(path([(.46, .11, .02), (.62, .30, .06), (.56, .46, .22), (.74, .60, .36)], 13), np.linspace(.013, .004, 13), 5, hair))
    r = np.random.default_rng(3)
    for i in range(mane // 2):
        a = math.radians(-70 + 150 * i / max(mane // 2 - 1, 1))
        side.append(lock((-.24, .20 * math.cos(a), .06 + .22 * math.sin(a)), (-.8, .55 * math.cos(a), .5 * math.sin(a)), r.uniform(.30, .48), .12, (0, -math.sin(a), math.cos(a)), .16, hair))
    out.append(join(side).both("y"))
    out.append(tube(path([(-.05, 0, -.17), (.18, 0, -.18 - o * .5), (.38, 0, -.15 - o), (.52, 0, -.20 - o), (.60, 0, -.15 - o)], 12), np.linspace(.05, .012, 12), 7, red, ry=.02))
    out += [lock((.28 - .09 * i, 0, -.29 - o), (-.25, 0, -1), .22, .08, (1, 0, 0), .15, hair) for i in range(3)]
    return join(out).scale(size)


def dragon(P, r, head=1.6, belly=(1, 0, 0), mt="gold #7f6230 rough=.5", red="lacquer #6d1610", fin="gold #5d4722 rough=.6", scales=(34, 13), plates=34, fins=26, turn=0, **kw):
    """neck and head of a dragon or naga along the points P (metres) from the ship up to the head; r: radius (number or several); belly: the side of the ribbed belly; head: length of the head (0 = none), turn: degrees it looks up; scales: (rings, scales per ring). More in dragon_head()"""
    P = path(np.asarray(P, float), 72)
    r = np.interp(np.linspace(0, 1, 72), np.linspace(0, 1, np.size(r)), np.atleast_1d(np.asarray(r, float)))
    T, S, _ = frames(P, (0, 1, 0))
    B = S * (1 if (S @ np.asarray(belly, float)).sum() > 0 else -1)
    C = np.cross(T, B)
    x = np.linspace(0, 1, 72)
    at = lambda t, a, k=1.0: (lambda f: f(P) + f(B) * (np.cos(a) * f(r) * k * 1.12)[..., None] + f(C) * (np.sin(a) * f(r) * k * .88)[..., None])(lambda Q: np.interp(t, x, Q) if Q.ndim == 1 else np.stack([np.interp(t, x, Q[:, i]) for i in range(3)], -1))
    A, Q = np.meshgrid(np.linspace(0, 2 * np.pi, 17)[:-1], np.linspace(0, 1, 40))
    out = [grid(at(Q, A, .95), True, fin, caps=True)]
    A, k = np.radians(np.linspace(-58, 58, 7)), plates
    for i in range(k):                                          # ribbed belly
        q = np.array([(i + 1.05) / k, (i + .75) / k, (i + .1) / k, i / k])
        out.append(grid(np.stack([at(np.full(7, min(t, 1)), A, m) for t, m in zip(q, (.96, 1.08, 1.13, .98))]), mat=red, flip=True))
    n, m = scales
    V, F = [], []
    for i in range(n):
        for j in range(m):
            a = np.radians(62 + 236 * (j + .25 + .5 * (i % 2)) / m)
            w = np.radians(236 / m * .56)
            t, d = (i + .6) / n, 1.0 / n
            q = [at(np.array(min(t + d * .7, 1.)), a, .99), at(np.array(t), a + w, 1.02), at(np.array(max(t - d * 1.05, 0.)), a, 1.10), at(np.array(t), a - w, 1.02), at(np.array(max(t - d * .1, 0.)), a, 1.12)]
            b = len(V)
            V += q
            F += [(b, b + 1, b + 4), (b + 1, b + 2, b + 4), (b + 2, b + 3, b + 4), (b + 3, b, b + 4)]
    out.append(Part(np.array(V), F, mat=mt, smooth=False))
    for i in range(fins):
        t = np.array((i + .5) / fins)
        c, o = at(t, np.pi, .97), unit(at(t, np.pi, 1.2) - at(t, np.pi, .9))
        T1 = np.array([np.interp(t, x, T[:, q]) for q in range(3)])
        out.append(lock(c, o - T1 * .7, float(np.interp(t, x, r)) * .75, float(np.interp(t, x, r)) * .42, -T1, .12, fin, .35, 5))
    if head:
        d = unit(P[-1] - P[-3])
        out.append(dragon_head(head, mt, red, fin, **kw).rot("y", -turn).move(*(P[-1] + d * head * .05 + np.array([.28, 0, .10]) * head)))
    p = join(out)
    return p


def standard(kind="bell", h=4.0, size=.9, mt="gold #6f5528 rough=.5", hair="hair #d6d1c6", pole="lacquer #1d1512 rough=.5", plume=True):
    """commander's standard on a pole, foot at the origin. kind: bell, gourd, cross, disc, trident, parasol (umbrella of honour), tug (horse tail with a ball, Ottoman and steppe), lantern"""
    k, z = size, h
    out = [spar([(0, 0, 0), (0, 0, h)], (.045, .035), pole, 7, 4)]
    if kind == "bell":
        out.append(lathe(np.array([(.50, 0), (.49, .04), (.40, .12), (.35, .22), (.325, .24), (.33, .27), (.31, .52), (.28, .70), (.17, .86), (.05, .92), (0, .93)]) * k, 20, mt).move(0, 0, h - k * .9))
    elif kind == "gourd":
        out.append(lathe(np.concatenate([[(0, 0)]] + [np.stack([np.sin(a := np.linspace(.25, 2.9, 9)) * q * k, c * k - np.cos(a) * q * k * .9], 1) for q, c in ((.28, .26), (.22, .68), (.16, 1.0))] + [[(0, 1.15 * k)]]), 16, mt).move(0, 0, h - k * 1.1))
    elif kind == "cross":
        e = np.array([(.06, .06), (.36, .05), (.42, .14), (.62, 0)])
        q = np.concatenate([(e if i % 2 == 0 else e) @ rot("z", 90 * i)[:2, :2].T for i in range(4) for e in (np.concatenate([[(.36, -.05)], [(.42, -.14)], [(.62, 0)], [(.42, .14)], [(.36, .05)], [(.05, .05)]]),)])
        out.append(plate(q * k, .05, mt, bevel=.01).move(0, 0, h - k * .3))
    elif kind == "disc":
        out.append(lathe(np.array([(0, -.05), (.42, -.05), (.46, 0), (.42, .05), (0, .05)]) * k, 24, mt, "x").move(0, 0, h))
    elif kind == "trident":
        for s in (-1, 0, 1):
            out.append(spar(path([(0, 0, 0), (0, s * .22, .05), (0, s * .24, .30), (0, s * .16, .60 + .15 * (s == 0))], 9) * k + (0, 0, h), (.03, .028, .006), mt, 6))
    elif kind == "parasol":
        a = np.linspace(0, 2 * np.pi, 33)
        out.append(lathe(np.array([(1, 0), (.97, .10), (.6, .30), (.25, .42), (0, .46)]) * k, 32, mt).move(0, 0, h - .1 * k))
        out.append(grid(np.stack([np.stack([np.cos(a) * k, np.sin(a) * k, 0 * a - .1 * k], 1), np.stack([np.cos(a) * k * 1.0, np.sin(a) * k * 1.0, -.1 * k - (.16 + .05 * (np.arange(33) % 2)) * k], 1)]) + (0, 0, h), mat=hair, flip=False))
        out += [spar([(0, 0, h - .5 * k), (math.cos(t) * k * .9, math.sin(t) * k * .9, h - .02 * k)], .01, pole, 4, 2) for t in a[:-1:4]]
        out.append(lathe(np.array([(.05, .30), (.09, .40), (.03, .50), (.05, .56), (0, .66)]) * k, 10, mt).move(0, 0, h))
    elif kind == "tug":
        out += [ball(.13 * k, mt, 14).move(0, 0, h), lathe(np.array([(.05, .1), (.02, .2), (0, .42)]) * k, 8, mt).move(0, 0, h), strands((0, 0, h - .1 * k), (0, 0, 1), 1.3 * k, 46, .035, hair, 1.6, .7)]
    elif kind == "lantern":
        out.append(lantern(.24 * k, .6 * k, mt if mt.startswith("paper") else "paper #c9b48a").move(.0, 0, h - .3 * k))
    if plume and kind in ("bell", "gourd"):
        out.append(strands((0, 0, h - k * .02), (0, 0, 1), .85 * k, 26, .06 * k, hair, 1.25, .32))
    return join(out)


def banner(w=.8, h=1.9, pole=3.6, mt="cotton #d8d2c4", wave=.05, seed=0, wood="lacquer #1d1512 rough=.5", loops=6):
    """upright banner of Japan and China (nobori): cloth held by loops on the pole and on a cross bar, foot of the pole at the origin, the cloth to +X; mt: a cloth or a picture (upright)"""
    c = flag((.03, 0, pole - .06), w, h, (1, 0, 0), mt, wave, .8, 0.0, seed=seed, nu=7, nv=12)
    c.at.pop("sail")
    out = [c, spar([(0, 0, 0), (0, 0, pole)], (.03, .024), wood, 7, 4), spar([(-.05, 0, pole - .03), (w + .06, 0, pole - .03)], .016, wood, 5, 3)]
    out += [band((0, 0, z), (0, 0, 1), .028, .06, .01, "cotton #d8d2c4", 6) for z in np.linspace(pole - .12, pole - h + .02, loops)] + [band((x, 0, pole - .03), (1, 0, 0), .017, .05, .01, "cotton #d8d2c4", 6) for x in np.linspace(.1, w - .04, 4)]
    return join(out)


def spear_rack(n=10, w=2.2, L=3.6, lean=22, cover="wool #7a1a14", post="lacquer #1d1512 rough=.5", head=(.30, .06), seed=0):
    """row of spears leaning against a beam (across the ship, points up and aft), covers of red cloth or hair on their points"""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        y = w * ((i + .5) / n - .5)
        out.append(spear(L * rng.uniform(.97, 1.03), head, .02, post, "steel", False).rot("y", -90 - lean + rng.normal(0, 1)).move(0, y, 0))
    a = math.radians(lean)
    q = lambda f: np.array([-math.sin(a) * L * f, 0, math.cos(a) * L * f])
    for f in (.25, .62):
        out.append(timber([q(f) + (.05, -w / 2 - .1, 0), q(f) + (.05, w / 2 + .1, 0)], .07, .09, post))
    out += [timber([(q(f)[0] + .05, s * (w / 2 + .05), 0), (q(f)[0] + .05, s * (w / 2 + .05), q(f)[2])], .08, .08, post, (1, 0, 0)) for s in (-1, 1) for f in (.25, .62)]
    if cover:                                                   # a fringed cloth hung over the points
        y = np.linspace(-w / 2 - .1, w / 2 + .1, 25)
        P = [q(f)[None] + np.stack([0 * y + d, y, .02 * np.sin(y * 17 + f * 9) - (np.arange(25) % 2) * e], 1) for f, d, e in ((.74, .09, .10), (.86, .07, 0), (.90, .0, 0), (.86, -.07, 0), (.72, -.11, .10))]
        out.append(grid(np.stack(P), mat=cover).solid(.02))
    return join(out)


def window(w=.6, h=1.1, kind="persian", frame_="wood #7a5430", pane="lattice", deep=.05, glass="plain #0d0b09 rough=.6", bar="wood #4a3020"):
    """arched window or false gun port with a carved frame, flat (y up from its sill, z out). pane: lattice, shutter or None (dark opening)"""
    a = arch(w, h, kind, 11)
    out = [Part(np.c_[a, np.full(len(a), .004)], [tuple(range(len(a) - 1, -1, -1))], mat=glass, smooth=False)]
    P = np.c_[np.concatenate([[a[0] - (0, .02)], a[1:-1], [a[-1] - (0, .02)]]), np.full(len(a), 0)]
    f = w * .07
    out.append(prism(P[::-1], [(f, 0), (f * .5, deep * 1.3), (-f * .5, deep * 1.3), (-f, 0)], frame_, up=(0, 0, 1), caps=False))
    out.append(timber([(-w * .66, -.03, deep * .7), (w * .66, -.03, deep * .7)], w * .13, deep * 2.0, frame_, up=(0, 0, 1)))
    if pane == "lattice":
        for i in range(-3, 4):
            for s in (-1, 1):
                q = np.array([(i * w * .3 + s * t * w, t * w * 1.0 + 0) for t in np.linspace(0, h / w, 24)])
                q = q[(np.abs(q[:, 0]) < w * .47) & (q[:, 1] < np.interp(q[:, 0], a[1:-1, 0], a[1:-1, 1]) - .01)]
                if len(q) > 1:
                    out.append(stick(np.c_[q[[0, -1]], np.full(2, .015)], .022, .018, bar))
    elif pane == "shutter":
        for s in (-1, 1):
            out.append(timber([(s * w * .24, 0, .02), (s * w * .24, h * .8, .02)], w * .46, .03, bar, up=(0, 0, 1)))
    return join(out)


def gallery(hull, x0, x1, z0, z1, out=.6, n=3, mt=None, frame_="wood #7a5430", roof="wood #4a3020", kind="persian", pane="lattice", under=.9):
    """closed quarter gallery: a small oriel with arched windows on the hull's side (both sides)"""
    m = 9
    x = np.linspace(x0, x1, m)
    bump = np.sin(np.pi * np.clip((x - x0) / (x1 - x0), 0, 1)) ** .35
    line_ = lambda z, k: hull.side(x, np.full(m, z), 0)[0] + np.array([0, 1.0, 0]) * (out * k * np.maximum(bump, .02))[:, None]
    A, B = line_(z0, .92), line_(z1, 1.0)
    A[:, 2], B[:, 2] = z0, z1
    res = [wall(A, B, 5, mt or planks(wet=0), None, .05, nt=m * 2)]
    C = hull.side(x, np.full(m, z1 + .45), 0)[0]
    res.append(grid(np.stack([B + (0, .12, .02), (B + C) / 2 + (0, 0, .08), C + (0, .02, 0)]), mat=roof))
    res.append(grid(np.stack([B + (0, .12, -.06), B + (0, .12, .02)]), mat=roof))
    K = hull.side(np.linspace(x0 + (x1 - x0) * .3, x1 - (x1 - x0) * .3, m), np.full(m, z0 - under), 0)[0]
    D = np.stack([K * (1 - t) + A * t + np.array([0, 1.0, 0]) * np.sin(np.pi * t) * out * .12 for t in np.linspace(0, 1, 7)])
    res.append(grid(D, mat=roof))
    for P, h in ((A, .1), (B, .1), (A + (0, 0, .28), .05)):
        res.append(timber(P + (0, .03, 0), .1, h, frame_))
    L = np.linalg.norm(np.diff(A, axis=0), axis=1).sum()
    for i in range(n):
        w = window(L / n * .6, (z1 - z0) * .66, kind, frame_, pane)
        res.append(wrap(w, A[::-1], B[::-1], L * (i + .5) / n, z1 - z0))
        res[-1].v += (0, .035, 0)
        res[-1].v[:, 2] += (z1 - z0) * .17
    return join(res).both("y")


# ---------------------------------------------------------------- things on deck
def jar(h=.6, r=.2, mt="clay #7a4a32", neck=.45, rim=.6, lid=None):
    p = lathe([(r * .55, 0), (r * .8, h * .12), (r, h * .42), (r * .93, h * .66), (r * neck * 1.15, h * .86), (r * neck, h * .92), (r * rim, h), (r * rim * .85, h), (r * neck * .8, h * .9), (r * .6, h * .7)], 20, mt)
    return p + (lathe([(r * rim * 1.02, h), (r * rim, h + .03), (0, h + .05)], 16, lid) if lid else lathe([(r * .7, h * .75), (0, h * .75)], 16, "plain #0c0a08"))


def basket(h=.4, r=.28, mt="straw #8d6f3c", fill=None, rings=7, flare=1.15):
    q = np.linspace(0, 1, rings * 2 + 1)
    rr = r * (.75 + (flare - .75) * q ** .7) + .008 * (np.arange(len(q)) % 2)
    p = lathe(np.stack([rr, q * h], 1), 18, mt) + lathe(np.stack([rr - .02, q * h], 1)[::3], 18, mt).flip()
    a = np.linspace(0, 2 * np.pi, 25)[:-1]
    p = p + tube(np.stack([np.cos(a) * rr[-1], np.sin(a) * rr[-1], 0 * a + h], 1), .018, 6, mt, closed=True)
    return p + lathe([(rr[-3] - .01, h * .86), (r * .5, h * 1.0), (0, h * 1.06)], 18, fill or "plain #1a140e")


def barrel_cask(h=.8, r=.28, mt="oak", hoop="iron"):
    q = np.linspace(0, 1, 9)
    p = turned(lathe(np.stack([r * (.86 + .14 * np.sin(np.pi * q)), q * h], 1), 20, mt)) + lathe([(r * .84, h - .03), (0, h - .03)], 20, mt) + lathe([(r * .84, .03), (0, .03)], 20, mt).flip()
    for z in (.1, .3, .7, .9):
        k = r * (.86 + .14 * math.sin(math.pi * z)) + .006
        p = p + lathe([(k, z * h - .025), (k + .004, z * h), (k, z * h + .025)], 20, hoop)
    return p


def crate(x=.8, y=.5, z=.45, mt="pine", rope=True):
    p = box(x, y, z, mt, .012).move(0, 0, z / 2)
    for s in (-1, 1):
        p = p + timber([(s * x * .42, -y / 2 - .015, z / 2), (s * x * .42, y / 2 + .015, z / 2)], .07, z + .03, mt, cut=.05)
        if rope:
            c = np.array([(-x / 2, s * y * .22, 0), (-x / 2, s * y * .22, z), (x / 2, s * y * .22, z), (x / 2, s * y * .22, 0)]) * (1.03, 1, 1.03)
            p = p + line(c, .012)
    return p


def sack(x=.8, y=.45, z=.28, mt="sack #a08a62", seed=0, neck=True):
    """full sack or hide bag lying along X, slack and wrinkled; neck: tied at its end"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 15)
    r = (1 - np.abs(2 * t - 1) ** 3.2) ** .5
    if neck:
        r = np.where(t > .5, np.interp(t, (.5, .72, .84, .90, .95, 1), (1, .86, .48, .22, .30, .36)), r)
    a = np.linspace(0, 2 * np.pi, 23)[:-1]
    f, g = rng.random(4) * 6, rng.uniform(.8, 1.2, 4)
    w = 1 + .05 * np.sin(3 * a[None] + 5 * t[:, None] + f[0]) + .035 * np.sin(5 * a[None] * 1 - 7 * t[:, None] * g[1] + f[1]) + (.16 * np.cos(9 * a + f[2]))[None] * np.exp(-((t[:, None] - .9) / .13) ** 2) * neck + .07 * np.cos(7 * a + f[3])[None] * np.exp(-(t[:, None] / .12) ** 2)
    c, s_ = np.cos(a), np.sin(a)
    q = lambda v: np.sign(v) * np.abs(v) ** .8
    Z = q(s_)[None] * w * r[:, None] * z / 2
    Z = np.maximum(Z, -z * .33)                                 # lies flat on the ground
    Y = q(c)[None] * w * r[:, None] * y / 2
    X = (t[:, None] - .5) * x + .03 * x * np.sin(2 * a[None] + f[1]) * r[:, None]
    p = grid(np.stack([X + 0 * Y, Y, Z + z * .33], -1), True, mt, caps=True)
    return p + lash((x * .41, 0, z * .33), (1, 0, 0), y * .12, .03, .010, turns=2) if neck else p


def tabernacle(mast, h=1.6, w=.16, mt="wood #4a3322", wedge="wood #7a6144"):
    """two cheeks and a collar that hold the foot of a mast on deck; the Mast must start on the deck"""
    r = mast.rad(0) + w * .55
    out = [timber([mast.at(-.3) + (0, s * r, 0), mast.at(h) + (0, s * r, 0)], w, r * 1.7, mt, (1, 0, 0)) for s in (-1, 1)]
    out += [spar([mast.at(h * v) - (0, r + w, 0), mast.at(h * v) + (0, r + w, 0)], .045, "iron", 7) for v in (.35, .85)]
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    q = mast.rad(0) + .05
    out += [box(.09, .07, .22, wedge, .012).rot("z", math.degrees(t)).move(*(mast.at(.08) + (math.cos(t) * q, math.sin(t) * q, 0))) for t in a]
    return join(out)


def hatch(x0, x1, w, z, h=.35, mt="wood #6b5138", cover=None, n=6, tarp=None):
    """cargo hatch on deck: coaming, cover boards with battens; tarp: material of a cloth lashed over it"""
    c = (x0 + x1) / 2
    out = [timber([(x, -w / 2, z + h / 2), (x, w / 2, z + h / 2)], .1, h, mt) for x in (x0, x1)] + [timber([(x0, s * w / 2, z + h / 2), (x1, s * w / 2, z + h / 2)], .1, h, mt) for s in (-1, 1)]
    ys = np.linspace(-w / 2 - .02, w / 2 + .02, n + 1)
    rng = np.random.default_rng(5)
    for a, b in zip(ys[:-1], ys[1:]):
        out.append(vary(timber([(x0 - .06 + rng.normal(0, .02), (a + b) / 2, z + h + .025), (x1 + .06 + rng.normal(0, .02), (a + b) / 2, z + h + .025)], b - a - .02, .05, cover or mt), rng))
    for x in (x0 + (x1 - x0) * .18, x1 - (x1 - x0) * .18):
        out.append(timber([(x, -w / 2 - .05, z + h + .075), (x, w / 2 + .05, z + h + .075)], .12, .05, mt))
    if tarp:
        u, v = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
        X, Y = c + u * ((x1 - x0) / 2 + .25), v * (w / 2 + .25)
        d = np.maximum(np.maximum((np.abs(X - c) - (x1 - x0) / 2 - .06), (np.abs(Y) - w / 2 - .06)), 0)
        Z = z + h + .11 - np.minimum(d * 1.7, h * .8) + .015 * np.sin(X * 6 + Y * 3) + .012 * np.sin(Y * 9)
        out.append(grid(np.stack([X, Y, Z], -1), mat=tarp).solid(.02))
    return join(out)


def halyard(mast, sail, u=.4, foot=None, h=None, parts=3, r=.02, side=.35, mt=None):
    """the tackle that carries the yard: from the masthead to the place u on the sail's head spar, and its fall down to foot (default: beside the mast)"""
    y = sail.base["head"]
    y = y[int(u * (len(y) - 1))]
    top = mast.at((h or mast.h * .95)) + unit((y - mast.at(h or mast.h * .95)) * (1, 1, 0)) * mast.r[-1] * 1.1
    out = [tackle(top, y + (0, 0, .15), r, .3, parts, mt), band(y, unit(sail.base["head"][-1] - sail.base["head"][0]), .2, .16, .03)]
    a = mast.at(.4) + np.array([0, side, 0]) if foot is None else np.asarray(foot, float)
    out.append(line([top, a], r, .004, mt))
    return join(out)


def anchor_wood(L=2.6, mt="wood #4a3220", stock=True):
    """Chinese and Malay wooden anchor (two arms, stock near the crown), lying along X with the crown at the origin"""
    out = [timber([(0, 0, 0), (L, 0, 0)], .14, .16, mt)]
    for s in (-1, 1):
        out.append(timber(path([(0, 0, 0), (L * .16, s * L * .11, 0), (L * .42, s * L * .2, 0)], 8), .11, .12, mt, scale=np.linspace(1.1, .5, 8)))
        out.append(lash((L * .06, s * L * .035, 0), (1, s * .7, 0), .1, .12, .014))
    if stock:
        out.append(spar([(L * .3, 0, -L * .3), (L * .3, 0, L * .3)], (.04, .06, .04), mt, 8))
        out.append(lash((L * .3, 0, 0), (0, 0, 1), .1, .16, .014))
    return join(out)


def anchor_iron(h=1.6, mt="iron #3a3733", flukes=2, wood="wood #3d2a1c"):
    """iron anchor (flukes=2, with a wooden stock) or grapnel (4), upright, crown at the origin"""
    out = [spar([(0, 0, 0), (0, 0, h)], (.05, .035), mt, 8), tube(np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 15)[:-1]) * .09, 0 * a, h + .08 + np.sin(a) * .09], 1), .016, 6, mt, closed=True)]
    for k in range(flukes):
        t = 2 * np.pi * k / flukes
        d = np.array([np.cos(t), np.sin(t), 0])
        q = np.linspace(0, 1.15, 9)
        P = d * (np.sin(q)[:, None]) * h * .36 + np.array([0, 0, 1.0]) * ((1 - np.cos(q)) * h * .36)[:, None]
        out.append(spar(P, (.05, .03, .015), mt, 7))
        f = unit(P[-1] - P[-2])
        out.append(plate([(-.10, 0), (0, .2), (.10, 0), (0, -.05)], .02, mt, bevel=.004).aim((0, 0, 0), np.cross(d, (0, 0, 1)), f).move(*(P[-1] - f * .08)))
    if flukes == 2:
        out.append(timber([(0, -h * .42, h * .92), (0, h * .42, h * .92)], .1, .1, wood, scale=[.6, .6]))
        out.append(timber([(0, -.2, h * .92), (0, .2, h * .92)], .13, .13, wood))
    return join(out)


def windlass(w=2.2, r=.13, mt="wood #5b3d25", z=.6):
    """horizontal windlass across the ship with its posts, bars and turns of cable"""
    out = [spar([(0, -w / 2, z), (0, w / 2, z)], r, mt, 12)]
    for s in (-1, 1):
        out.append(timber([(0, s * w * .42, 0), (0, s * w * .42, z + .3)], .14, .2, mt, (1, 0, 0)))
        for k in range(2):
            a = math.radians(40 + 90 * k)
            d = np.array([math.cos(a), 0, math.sin(a)])
            out.append(spar([np.array([0, s * w * .27, z]) - d * .55, np.array([0, s * w * .27, z]) + d * .55], (.03, .035, .03), mt, 7))
    out.append(lash((0, 0, z), (0, 1, 0), r, .5, .03))
    return join(out)


def lantern(r=.16, h=.4, mt="paper #c8442c", wood="wood #2b1a12"):
    q = np.linspace(0, 1, 13)
    p = lathe(np.stack([r * (.55 + .45 * np.sin(np.pi * q) ** .6) + .006 * (np.arange(13) % 2), q * h], 1), 18, mt)
    return p + cyl(r * .6, .04, 14, wood).move(0, 0, -.02) + cyl(r * .6, .04, 14, wood).move(0, 0, h - .02) + line([(0, 0, h), (0, 0, h + .2)], .008)


def drum(r=.4, h=.6, mt="paint #7a1a14 under=wood", skin="leather #c9b48a", stand=True):
    q = np.linspace(0, 1, 9)
    p = lathe(np.stack([r * (.86 + .14 * np.sin(np.pi * q)), q * h], 1), 22, mt)
    for z, f in ((h, 1), (0, -1)):
        d = lathe([(r * .87, 0), (r * .8, .012), (0, .014)], 22, skin)
        p = p + (d.move(0, 0, h) if f > 0 else d.scale((1, 1, -1)))
        p = p + rivets([(math.cos(a) * r * .885, math.sin(a) * r * .885, z - f * .035) for a in np.linspace(0, 2 * np.pi, 19)[:-1]], .012, "brass", [(math.cos(a), math.sin(a), 0) for a in np.linspace(0, 2 * np.pi, 19)[:-1]])
    return p.move(0, 0, .0)


def gong(r=.3, mt="bronze", wood="wood #4a2418"):
    p = lathe([(r, 0), (r, .07), (r * .97, .08), (r * .3, .085), (r * .22, .12), (0, .13)], 26, mt, "x")
    f = [timber([(0, s * r * 1.35, -r * 1.9), (0, s * r * 1.35, r * 1.35)], .06, .06, wood, (1, 0, 0)) for s in (-1, 1)] + [timber([(0, -r * 1.6, r * 1.3), (0, r * 1.6, r * 1.3)], .06, .08, wood)]
    return join([p] + f + [line([(.03, s * r * .5, r * .85), (0, s * r * .5, r * 1.3)], .008) for s in (-1, 1)])


# ---------------------------------------------------------------- walls, cabins, rails, ladders, rudders
def bulkhead(hull, x, z0, z1, n=6, mt=None, doors=(), th=.06, face=1, frame_mt=None, gap=0.0):
    """planked wall across the hull at x between two heights, fitted to the sides. doors: [(y of the middle, width, planks high)]; face: 1 looks forward, -1 aft"""
    def S(t, g):
        z = z0 + (z1 - z0) * np.asarray(g, float)
        y = np.maximum(hull.y(np.full(len(z), x), z) - hull.th * .7 - gap, .02)
        v = 1 - np.asarray(t, float) * 2
        return np.stack([np.full((len(t), len(z)), float(x)), v[:, None] * y[None] * face, np.repeat(z[None], len(t), 0)], -1)
    w = float(hull.y(x, (z0 + z1) / 2)) - hull.th * .7 - gap
    H = [tuple(sorted(((.5 - (y * face + b / 2) / 2 / w), (.5 - (y * face - b / 2) / 2 / w)))) + (0, k) for y, b, k in doors]
    p = planked(S, n, mt or planks(wet=0), mt or planks(wet=0), th, .008, nt=12, holes=H)
    out = [p]
    for y, b, k in doors:
        h = z0 + (z1 - z0) * k / n
        f = frame_mt or "wood #4a2f1e"
        out += [timber([(x + .03 * face, y + s * (b / 2 + .03), z0), (x + .03 * face, y + s * (b / 2 + .03), h + .06)], .1, .08, f, (1, 0, 0)) for s in (-1, 1)] + [timber([(x + .03 * face, y - b / 2 - .1, h + .04), (x + .03 * face, y + b / 2 + .1, h + .04)], .1, .08, f)]
    return join(out)


def cabin(x0, x1, y0, y1, z0, z1, n=6, mt=None, holes=None, post="wood #4a2f1e", size=.14, th=.06, flare=0.0, sill=True, skip=""):
    """four planked walls with corner posts and beams. holes: dict(F=.., B=.., L=.., R=..) of [(from, to in metres along that wall, first plank, last plank + 1)] (F faces the bow; F and B run from left to right as you look at them from outside).
    flare: metres the top stands out; skip: walls to leave out, e.g. "B" """
    m = mt or planks(wet=0)
    c0 = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)     # right-aft, right-fore, left-fore, left-aft
    s = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * flare
    lo = [np.array([*p, z0]) for p in c0]
    hi = [np.array([*p, z1]) for p in c0 + s]
    out = []
    for k, (a, b) in dict(R=(0, 1), F=(1, 2), L=(2, 3), B=(3, 0)).items():
        if k in skip:
            continue
        A, B = np.stack([lo[a], lo[b]]), np.stack([hi[a], hi[b]])
        out.append(wall(A, B, n, m, m, th, holes=(holes or {}).get(k, ()), out=-1))
        if sill:
            for P, q in ((A, z0), (B, z1)):
                out.append(timber(P, size, size, post))
        for h in (holes or {}).get(k, ()):                      # frames round the openings
            d = unit(A[1] - A[0])
            e = lambda t, g: A[0] + d * t + (B[0] - A[0]) * g / n + (B[1] - B[0] - A[1] + A[0]) * (t / np.linalg.norm(A[1] - A[0])) * g / n
            q = [e(h[0], h[2]), e(h[1], h[2]), e(h[1], h[3]), e(h[0], h[3])]
            nn = np.cross(d, (0, 0, 1))
            out += [timber([q[i] + nn * .02, q[(i + 1) % 4] + nn * .02], .07, .09, post, up=nn) for i in range(4)]
    for k in range(4):
        out.append(timber([lo[k] - (0, 0, .02), hi[k] + (0, 0, .02)], size, size, post, (1, 0, 0)))
    return join(out)


def lattice(w, h, nx=6, ny=4, t=.022, mt="wood #6a2017", diagonal=False):
    """window grille in the XZ plane, centred, for cabin walls (or lying as a grating with .rot("x", 90))"""
    out = [timber([(-w / 2, 0, s * h / 2), (w / 2, 0, s * h / 2)], .05, .05, mt) for s in (-1, 1)] + [timber([(s * w / 2, 0, -h / 2), (s * w / 2, 0, h / 2)], .05, .05, mt, (1, 0, 0)) for s in (-1, 1)]
    if diagonal:
        k = nx + ny
        for i in range(1, k):
            a = i / k * (w + h)
            for s in (-1, 1):
                p, q = (min(a, w), max(0, a - w)), (max(0, a - h), min(a, h))
                out.append(timber([(s * (p[0] - w / 2), 0, p[1] - h / 2), (s * (q[0] - w / 2), 0, q[1] - h / 2)], t, t, mt, (0, 1, 0)))
    else:
        out += [stick([(x, 0, -h / 2), (x, 0, h / 2)], t, t, mt, (1, 0, 0)) for x in np.linspace(-w / 2, w / 2, nx + 1)[1:-1]] + [stick([(-w / 2, 0, z), (w / 2, 0, z)], t, t, mt) for z in np.linspace(-h / 2, h / 2, ny + 1)[1:-1]]
    return join(out)


def fence(P, h=.8, step=.55, mt="wood #6d1d14", rails=(1.0, .5), post=.07, style="square", top=None, panel=None):
    """railing along a line on deck: posts and rails. rails: heights as parts of h; style: square, round or turned posts; panel: material of boards behind it; top: material of the top rail"""
    P = np.asarray(P, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = max(1, int(round(L[-1] / step)))
    at = np.linspace(0, L[-1], k + 1)
    Q = np.stack([np.interp(at, L, P[:, i]) for i in range(3)], 1)
    out = []
    for q in Q:
        if style == "square":
            out.append(timber([q, q + (0, 0, h)], post, post, mt, (1, 0, 0)))
        else:
            r = post / 2
            pr = [(r, 0), (r, h)] if style == "round" else [(r, 0), (r, .08 * h), (r * .5, .14 * h), (r * 1.1, .35 * h), (r * .5, .62 * h), (r * .45, .8 * h), (r, .88 * h), (r, h)]
            out.append(lathe(pr, 8, mt).move(*q))
    for r in rails:
        out.append(timber(P + (0, 0, h * r), post * (1.5 if r == max(rails) else .8), post * .8, top if top and r == max(rails) else mt))
    if panel:
        out.append(wall(P + (0, 0, .03), P + (0, 0, h * .95), 3, panel, panel, .025, nt=max(2, k)))
    return join(out)


def ladder(a, b, w=.6, mt="wood #6b4a2e", step=.27):
    """steps from a (low) to b (high)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit((b - a) * (1, 1, 0))
    s = np.array([-d[1], d[0], 0])
    k = max(2, int((b - a)[2] / step))
    out = [timber([a + s * q * w / 2, b + s * q * w / 2], .05, .2, mt) for q in (-1, 1)]
    for i in range(1, k + 1):
        p = a + (b - a) * (i - .3) / k
        out.append(timber([p - s * w / 2, p + s * w / 2], .22, .035, mt))
    return join(out)


def clip(poly, p, n):
    """the part of a convex or slightly hollow outline on the side of the line through p to which n points"""
    q, out = np.asarray(poly, float), []
    d = (q - p) @ np.asarray(n, float)
    for i in range(len(q)):
        j = (i + 1) % len(q)
        if d[i] >= 0:
            out.append(q[i])
        if d[i] * d[j] < 0:
            out.append(q[i] + (q[j] - q[i]) * d[i] / (d[i] - d[j]))
    return np.array(out)


def boards(outline, th=.08, mt="oak", along=(0, 1), wide=.3, gap=.008, seed=0, notch=0, size=(.09, .15), bevel=.012, var=.1):
    """a flat piece (rudder, door, leeboard, shutter) made of single boards; outline in the XZ plane, along: direction of the boards. notch: number of lozenge holes cut along every seam (Chinese rudders)"""
    o, rng = np.asarray(outline, float), np.random.default_rng(seed)
    d = unit(np.asarray(along, float))
    c = np.array([-d[1], d[0]])
    a, b = (o @ c).min(), (o @ c).max()
    k = max(1, int(round((b - a) / wide)))
    e = np.linspace(a, b, k + 1)
    out = []
    for i in range(k):
        q = clip(clip(o, c * (e[i] + gap / 2), c), c * (e[i + 1] - gap / 2), -c)
        if len(q) < 3:
            continue
        if notch:
            r = []
            for j in range(len(q)):
                p0, p1 = q[j], q[(j + 1) % len(q)]
                r.append(p0)
                side = next((s for s, w in ((1, e[i] + gap / 2), (-1, e[i + 1] - gap / 2)) if 0 < (i if s > 0 else k - 1 - i) and abs(p0 @ c - w) < 1e-6 and abs(p1 @ c - w) < 1e-6), 0)
                if side:
                    L = np.linalg.norm(p1 - p0)
                    u = (p1 - p0) / L
                    lo, hi = sorted((p0 @ d, p1 @ d))
                    zs = [z for z in np.linspace((o @ d).min(), (o @ d).max(), notch + 2)[1:-1] if lo + size[1] * 1.5 < z < hi - size[1] * 1.5]
                    for z in sorted(zs, key=lambda z: (z - p0 @ d) * (u @ d)):
                        m = p0 + u * abs(z - p0 @ d)
                        r += [m - u * size[1], m + c * side * size[0], m + u * size[1]]
            q = np.array(r)
        p = plate(q, th, mt, bevel=bevel, seg=1)
        p.uv = np.stack([p.v[p.lv][:, [0, 2]] @ d, p.v[p.lv][:, [0, 2]] @ c], 1)
        out.append(vary(p, rng, var))
    return join(out)


def rudder(profile, th=.16, mt="wood #4a3526", holes=0, stock=.24, straps="iron", tiller=None, wide=.34):
    """rudder from its side view [(x, z), ...]: the first two points are the foot and the head of its stock, the others the outline of the blade. holes: lozenges per seam (Chinese); tiller: end point (x, y, z) of the tiller"""
    q = np.asarray(profile, float)
    a, b, o = q[0], q[1], q[2:]
    d = unit(b - a)
    c = np.array([-d[1], d[0]])
    out = [boards(o, th, mt, d, wide, notch=holes), timber([(a[0], 0, a[1]), (b[0], 0, b[1])], stock, stock, mt, (1, 0, 0), cut=.3)]
    for v in (.16, .84):                                        # cross timbers and straps
        z = (o @ d).min() + ((o @ d).max() - (o @ d).min()) * v
        k = clip(clip(o, d * (z - .01), d), d * (z + .01), -d) @ c
        p, r = d * z + c * k.min() * .97 + c * k.max() * .03, d * z + c * k.max()
        for s in (-1, 1):
            out.append(timber([(p[0], s * (th / 2 + .02), p[1]), (r[0], s * (th / 2 + .02), r[1])], .07, .14, mt, up=(d[0], 0, d[1])))
    if straps:
        for v in np.linspace(.3, .8, 3):
            m = a + (b - a) * v
            out.append(timber([(m[0] - d[0] * .05, 0, m[1] - d[1] * .05), (m[0] + d[0] * .05, 0, m[1] + d[1] * .05)], stock * 1.12, stock * 1.12, straps, (1, 0, 0), cut=.3))
    if tiller is not None:
        out.append(timber([(b[0], 0, b[1] - .1), tiller], .12, .14, mt, scale=np.linspace(1.2, .7, 2)))
    return join(out)


def oculus(r=.4, style="qing", mt=None):
    """eye for the bow, lying in the XY plane (x towards the bow) facing +Z, for Hull.on(). qing: round, white with a black pupil; viet: long almond; ring: plain painted roundel (r, colours)"""
    if style == "viet":
        t = np.linspace(-1, 1, 20)
        o = np.concatenate([np.stack([t * r * 1.9, r * .62 * (1 - np.abs(t) ** 1.8) + .12 * r * t], 1), np.stack([t[::-1] * r * 1.9, -r * .62 * (1 - np.abs(t[::-1]) ** 1.8) + .12 * r * t[::-1]], 1)[1:-1]])
        p = plate(o * 1.16, .05, "paint #101010 under=wood wear=.1", plane="xy", bevel=.012) + plate(o, .08, "paint #d8d2c0 under=wood wear=.15", plane="xy", bevel=.012)
        return p + lathe([(r * .5, .03), (r * .48, .06), (0, .075)], 24, "paint #0c0c0c under=wood gloss=.4 wear=.05").move(r * .15, 0, .0)
    a = lathe([(r * 1.12, -.03), (r * 1.12, .05), (r * 1.06, .075), (r * .98, .075), (r * .96, .055)], 36, mt or "paint #151313 under=wood wear=.2")
    b = lathe([(r * .97, .05), (r * .7, .085), (0, .10)], 36, "paint #d9d4c4 under=wood wear=.12 dirt=.2")
    c = lathe([(r * .52, .075), (r * .5, .125), (r * .3, .15), (0, .155)], 32, "paint #0b0a0a under=wood wear=.05 rough=.35").move(r * .12, 0, 0)
    return a + b + c


def decal(hull, x0, x1, z0, z1, file, out=.012, nx=30, nz=10, sides="both", up=False, **kw):
    """a picture (art/<file>, transparent where empty) laid on the hull between x0 and x1; z0, z1: lower and upper edge, numbers or functions of x (or text: measured from the top edge). Its right end points to the bow on both sides"""
    z = lambda q, x: hull.zs(x) + float(q) if isinstance(q, str) else curve(q)(x) if not np.isscalar(q) else np.full(np.shape(x), float(q))
    x = np.linspace(x0, x1, nx)
    v = np.linspace(0, 1, nz)
    Z = z(z0, x)[None] + (z(z1, x) - z(z0, x))[None] * v[:, None]
    P, _ = hull.side(np.repeat(x[None], nz, 0), Z, out)
    g = np.stack(np.meshgrid(np.linspace(0, 1, nx), v), -1)
    m = "picture file=%s" % file + "".join(" %s=%s" % q for q in kw.items())
    p = grid(P, mat=m, uv=g, flip=True)
    r = p.mirror("y")
    return p if sides == "L" else r if sides == "R" else p + r


def crew_row(hull, xs, pose, y=None, drop=.45, z=None, turn=0, sides="LR"):
    """places for rowers or paddlers: [(x, y, z, turn, pose), ...] in metres; y: distance from the middle line (default: just inside the side)"""
    out = []
    for x in xs:
        h = float(hull.zs(x)) - drop if z is None else z
        w = float(hull.y(x, h)) - .45 if y is None else y
        out += [(round(float(x), 2), round(w if s == "L" else -w, 2), round(h, 2), turn, pose + "-" + ("left" if s == "L" else "right")) for s in sides]
    return out


# ---------------------------------------------------------------- ready lines of many types: plan(kind, L, B)
PLANS = dict(                                                   # about: type and typical use. All in metres at a typical size
    junk=dict(about="South Chinese junk: flat bow, high stern, wings", stern=[(-11.0, -1.1), (-11.9, .6), (-12.9, 2.8), (-13.9, 5.2)], stem=[(9.4, -1.0), (11.2, .6), (12.8, 2.6), (13.9, 4.5)], sheer=[(-13.9, 5.2), (-10.5, 4.05), (-6.5, 2.85), (-1.5, 2.2), (4, 2.25), (8.5, 3.0), (13.9, 4.5)],
              keel=[(-11.0, -1.1), (-6, -1.7), (0, -1.85), (5, -1.65), (9.4, -1.0)], beam=[(-13.9, 2.0), (-9, 2.95), (-3, 3.6), (3, 3.55), (8, 2.85), (11.5, 2.05), (13.9, 1.5)], full=[(-13, 1.9), (0, 3.0), (9, 2.0), (13, 1.5)], floor=[(-13, .2), (0, .42), (13, .32)], rise=.1, thick=.1),
    warjunk=dict(about="war junk, pirate junk: taller stern in steps, broad open bow", stern=[(-10.6, -1.3), (-11.9, 1.2), (-13.4, 4.2), (-14.9, 7.4)], stem=[(9.8, -1.2), (12.0, .9), (13.7, 3.0), (15.0, 5.3)], sheer=[(-14.9, 7.4), (-11.2, 5.9), (-7, 4.1), (-2, 3.0), (4, 2.85), (9, 3.6), (15.0, 5.3)],
                 keel=[(-10.6, -1.3), (-4, -2.05), (3, -2.05), (9.8, -1.2)], beam=[(-14.9, 2.5), (-10, 3.5), (-3, 4.2), (4, 4.1), (9, 3.2), (12.6, 2.3), (15.0, 1.8)], full=[(-14, 1.8), (0, 3.0), (10, 2.0), (14, 1.5)], floor=[(-14, .2), (0, .42), (14, .32)], rise=.1, tumble=[(-14, .08), (0, .04), (10, 0)], thick=.12),
    ghebau=dict(about="Vietnamese coaster: pointed at both ends, spoon-shaped, often a woven bottom", stern=[(-6.2, -.65), (-7.2, .5), (-8.2, 2.5)], stem=[(5.8, -.65), (7.2, .6), (8.6, 2.7)], sheer=[(-8.2, 2.5), (-4, 1.55), (0, 1.25), (4, 1.6), (8.6, 2.7)], keel=[(-6.2, -.65), (0, -.9), (5.8, -.65)],
                beam=[(-8.2, .3), (-6, 1.25), (0, 1.95), (4.5, 1.45), (7.4, .55), (8.6, .07)], full=[(-7, 1.7), (0, 2.4), (7, 1.6)], floor=.2, rise=.2, thick=.07),
    redseal=dict(about="Japanese red seal ship: junk hull with the high stern of a galleon", stern=[(-11.5, -1.8), (-12.4, .6), (-14.0, 6.4)], stem=[(10, -1.6), (12.4, 1), (14.6, 4.4)], sheer=[(-14, 6.4), (-9, 5.1), (-5, 4.0), (2, 3.1), (8, 3.4), (14.6, 4.4)], keel=[(-11.5, -1.8), (0, -2.0), (10, -1.6)],
                 beam=[(-14, 2.4), (-9, 3.6), (-2, 4.2), (5, 3.9), (10, 2.8), (13, 1.5), (14.6, .7)], full=[(-13, 1.8), (0, 2.8), (13, 1.5)], floor=[(-12, .1), (0, .3), (12, .1)], rise=.2, tumble=[(-14, .10), (0, .05), (8, 0)], thick=.12),
    kobaya=dict(about="Japanese rowing boat (kobaya, hayabune, wokou): flat bottom, hard corners, long pointed stem, open flat stern", stern=[(-6.6, -.35), (-7.2, .3), (-7.9, 1.5)], stem=[(5.6, -.35), (7.0, .5), (8.6, 2.2)], sheer=[(-7.9, 1.5), (-4, 1.0), (0, .85), (4, 1.05), (8.6, 2.2)],
                keel=[(-6.6, -.35), (0, -.45), (5.6, -.35)], beam=[(-7.9, .75), (-4, 1.25), (1, 1.35), (5, .85), (7.2, .32), (8.6, .05)], full=[(-8, 1.5), (0, 1.5), (8, 1.15)], floor=[(-8, .6), (0, .6), (8, .2)], thick=.06),
    baghlah=dict(about="baghlah, ghanjah: long raked stem, high carved transom", stern=[(-12.8, -2.3), (-13.7, 0), (-14.8, 2.6), (-16.4, 5.9)], stem=[(6.5, -2.2), (10.2, -.75), (13.8, 1.5), (17.0, 4.3)], sheer=[(-16.4, 5.9), (-12.5, 4.95), (-7.2, 3.95), (-1, 2.95), (5, 2.75), (11, 3.3), (17.0, 4.3)], keel=[(-12.8, -2.3), (0, -2.35), (6.5, -2.2)],
                 beam=[(-16.4, 2.75), (-13, 3.6), (-6, 4.35), (0, 4.5), (6, 3.95), (11, 2.55), (15, .95), (17.0, .16)], full=[(-16, 1.75), (-9, 2.1), (0, 2.5), (8, 1.75), (17, 1.3)], floor=[(-13, .05), (0, .2), (10, .05)], rise=.35, tumble=[(-16, .10), (-4, .05), (8, 0)], thick=.13),
    sambuk=dict(about="sambuk, small dhow: stem curved like a sabre, low waist, small transom", stern=[(-8.2, -1.1), (-8.9, .4), (-9.8, 2.8)], stem=[(4.6, -1.0), (7.4, -.35), (9.2, .9), (10.0, 2.5)], sheer=[(-9.8, 2.8), (-6, 1.95), (0, 1.35), (5, 1.5), (10, 2.5)], keel=[(-8.2, -1.1), (0, -1.2), (4.6, -1.0)],
                beam=[(-9.8, 1.15), (-7, 1.9), (-2, 2.5), (3, 2.3), (6.5, 1.35), (9, .5), (10, .08)], full=[(-9, 1.6), (0, 2.2), (9, 1.3)], floor=[(-8, .05), (0, .15), (8, .03)], rise=.35, tumble=[(-9, .06), (0, 0)], thick=.09),
    boom=dict(about="boom, double-ended dhow: straight stem far out over the water", stern=[(-10.6, -1.5), (-11.6, .6), (-12.6, 3.3)], stem=[(6.8, -1.5), (10.2, 1.3), (13.4, 4.2)], sheer=[(-12.6, 3.3), (-6, 2.3), (0, 1.9), (6, 2.3), (13.4, 4.2)], keel=[(-10.6, -1.5), (0, -1.6), (6.8, -1.5)],
              beam=[(-12.6, .08), (-11, 1.35), (-7, 2.9), (0, 3.4), (6, 2.6), (10.5, 1.0), (13.4, .08)], full=[(-11, 1.5), (0, 2.2), (11, 1.4)], floor=[(-9, .05), (0, .18), (9, .03)], rise=.35, thick=.11),
    mtepe=dict(about="sewn ships of East Africa: straight raked ends, long projecting bow", stern=[(-7.4, -.9), (-8.5, .8), (-9.6, 2.6)], stem=[(4.6, -.9), (7.2, 1.0), (9.9, 3.0)], sheer=[(-9.6, 2.6), (-5, 1.7), (0, 1.45), (5, 1.75), (9.9, 3.0)], keel=[(-7.4, -.9), (0, -.95), (4.6, -.9)],
               beam=[(-9.6, .08), (-7.6, 1.1), (-3, 2.15), (2, 2.1), (6, 1.1), (9.9, .07)], full=[(-8, 1.4), (0, 2.0), (8, 1.3)], floor=[(-7, .05), (0, .15), (7, .03)], rise=.4, thick=.07),
    grab=dict(about="ghurab, grab of India: broad stern, long low overhanging prow without bowsprit", stern=[(-12.0, -1.5), (-12.9, .6), (-14.2, 4.6)], stem=[(8.4, -1.1), (11.4, .2), (15.6, 2.0)], sheer=[(-14.2, 4.6), (-9, 3.6), (-5, 2.7), (3, 2.2), (10, 2.1), (15.6, 2.3)], keel=[(-12.0, -1.5), (0, -1.6), (8.4, -1.1)],
              beam=[(-14.2, 2.0), (-10, 3.2), (-3, 3.9), (3, 3.4), (8, 2.1), (12, .9), (15.6, .12)], full=[(-13, 1.7), (0, 2.4), (13, 1.4)], floor=[(-12, .05), (0, .2), (10, .05)], rise=.3, tumble=[(-14, .12), (0, .06), (8, 0)], thick=.12),
    galley=dict(about="gallivat, kayik, half galley: low and long, overhanging bow", stern=[(-8.6, -.65), (-9.4, .6), (-10.2, 2.0)], stem=[(6.4, -.6), (8.6, .35), (11, 1.6)], sheer=[(-10.2, 2.0), (-6, 1.45), (0, 1.1), (6, 1.15), (11, 1.75)], keel=[(-8.6, -.65), (0, -.75), (6.4, -.6)],
                beam=[(-10.2, .5), (-7, 1.7), (0, 2.3), (5, 1.7), (8.5, .75), (11, .06)], full=[(-9, 1.6), (0, 2.3), (9, 1.4)], floor=[(-8, .05), (0, .22), (8, .05)], rise=.25, thick=.08),
    raider=dict(about="garay, lancaran, korakora: long and narrow, both ends swept up", stern=[(-9.8, -.45), (-11.0, .5), (-12.2, 2.5)], stem=[(8.8, -.45), (10.8, .5), (12.8, 2.8)], sheer=[(-12.2, 2.5), (-7.5, 1.35), (0, 1.0), (7, 1.35), (12.8, 2.8)], keel=[(-9.8, -.45), (0, -.7), (8.8, -.45)],
                beam=[(-12.2, .30), (-9, 1.4), (-2, 2.3), (4, 2.1), (8.5, 1.15), (11, .45), (12.8, .05)], full=[(-10, 1.6), (0, 2.3), (10, 1.45)], floor=[(-9, .05), (0, .2), (9, .05)], rise=.2, thick=.07),
    jong=dict(about="Javanese jong: huge, tub-shaped, pointed at both ends, several layers of planks", stern=[(-17, -4.2), (-20.5, 1.5), (-24, 8.5)], stem=[(15.5, -4.2), (20, 1.8), (25, 8.2)], sheer=[(-24, 8.5), (-12, 6.2), (0, 5.2), (12, 5.9), (25, 8.2)], keel=[(-17, -4.2), (0, -4.6), (15.5, -4.2)],
              beam=[(-24, 1.4), (-18, 4.8), (-6, 7.2), (6, 7.2), (16, 5.0), (21, 2.6), (25, .15)], full=[(-20, 1.5), (0, 2.1), (20, 1.4)], floor=[(-16, .05), (0, .12), (16, .05)], rise=.5, tumble=.04, thick=.22),
    dugout=dict(about="plain dugout of Africa, America, Asia", stern=[(-6.6, -.02), (-7.1, .2), (-7.5, .60)], stem=[(6.7, -.02), (7.2, .2), (7.6, .64)], sheer=[(-7.5, .60), (-4, .45), (0, .41), (4, .45), (7.6, .64)], keel=[(-6.6, -.02), (-4, -.2), (0, -.24), (4, -.2), (6.7, -.02)],
                beam=[(-7.5, .16), (-6.4, .36), (-3, .52), (2, .55), (6, .42), (7.6, .10)], full=[(-7, 2.0), (0, 2.5), (7, 1.9)], floor=.2, thick=.055),
    surfcanoe=dict(about="sea canoe of the Gold Coast, Indian Ocean surf boats: high pointed ends, round", stern=[(-4.6, -.05), (-5.1, .35), (-5.5, 1.10)], stem=[(4.5, -.05), (5.1, .4), (5.6, 1.25)], sheer=[(-5.5, 1.10), (-3, .70), (0, .56), (3, .74), (5.6, 1.25)], keel=[(-4.6, -.05), (-2, -.2), (0, -.22), (2, -.2), (4.5, -.05)],
                   beam=[(-5.5, .05), (-4.6, .42), (-2, .80), (1, .82), (4, .55), (5.6, .05)], full=[(-5, 1.7), (0, 2.3), (5, 1.7)], floor=.12, thick=.05),
    nwcanoe=dict(about="Northwest Coast cedar canoe: upright cutwater, high flaring bow that runs out in a snout", stern=[(-6.6, -.10), (-6.95, .30), (-7.3, .80), (-8.1, 1.50)], stem=[(6.3, -.10), (6.45, .45), (6.9, 1.10), (8.5, 2.10)], sheer=[(-8.1, 1.50), (-6.6, 1.08), (-5, .82), (0, .60), (4.4, .84), (6.4, 1.38), (8.5, 2.10)], keel=[(-6.6, -.10), (-4, -.22), (0, -.26), (4, -.22), (6.3, -.10)],
                 beam=[(-8.1, .05), (-6.8, .45), (-3.5, .95), (0, 1.05), (3.5, .92), (6.2, .50), (8.5, .06)], full=[(-7, 1.5), (0, 2.2), (7, 1.35)], floor=.12, tumble=[(-7, -.18), (0, -.06), (7, -.25)], thick=.05),
    waka=dict(about="Maori war canoe", stern=[(-11.1, -.32), (-11.75, .2), (-12.3, 1.08)], stem=[(10.0, -.34), (10.8, .15), (11.5, 1.05)], sheer=[(-12.3, 1.08), (-8, .84), (0, .74), (7, .82), (11.5, 1.05)], keel=[(-11.1, -.32), (-6, -.5), (0, -.55), (6, -.5), (10.0, -.34)],
              beam=[(-12.3, .04), (-12.0, .26), (-11.2, .43), (-9, .68), (-3, .92), (3, .92), (8, .72), (10.4, .46), (11.2, .27), (11.5, .04)], full=[(-11, 1.7), (0, 2.3), (11, 1.6)], thick=.07),
    vaka=dict(about="one hull of a Polynesian double canoe: deep and narrow", stern=[(-8.2, -.65), (-8.8, .2), (-9.4, 1.7)], stem=[(7.6, -.65), (8.7, .3), (9.8, 1.9)], sheer=[(-9.4, 1.7), (-6, 1.05), (0, .85), (6, 1.1), (9.8, 1.9)], keel=[(-8.2, -.65), (-4, -.92), (0, -.98), (4, -.92), (7.6, -.65)],
              beam=[(-9.4, .06), (-7.5, .34), (-3, .58), (3, .58), (7.5, .32), (9.8, .05)], full=[(-8, 1.4), (0, 1.8), (8, 1.4)], thick=.06),
    kosha=dict(about="Bengal war boat, race boat: very long and low, stern sweeping up", stern=[(-9.4, -.08), (-10.8, .45), (-12.6, 2.4)], stem=[(9.0, -.08), (10.6, .35), (12.0, 1.25)], sheer=[(-12.6, 2.4), (-9.8, 1.2), (-5, .72), (2, .58), (8, .78), (12, 1.25)], keel=[(-9.4, -.08), (0, -.30), (9.0, -.08)],
               beam=[(-12.6, .10), (-10, .6), (-4, 1.05), (3, 1.05), (8.5, .65), (12, .07)], full=[(-11, 1.6), (0, 2.4), (11, 1.6)], floor=.15, thick=.05),
    indus=dict(about="Indus and Punjab river boats (zohrak, dundhi): flat box, bluff bow, very high stern", stern=[(-5.4, -.35), (-7.4, 1.2), (-9.4, 3.6)], stem=[(5.8, -.35), (7.4, .6), (8.8, 1.9)], sheer=[(-9.4, 3.6), (-6, 2.1), (-2, 1.3), (3, 1.15), (8.8, 1.9)], keel=[(-5.4, -.35), (0, -.45), (5.8, -.35)],
               beam=[(-9.4, 1.5), (-6, 2.1), (0, 2.4), (5, 2.1), (8.8, 1.25)], full=5, floor=.75, tumble=-.06, thick=.08),
    barge=dict(about="champan, flat river barge with overhanging square ends", stern=[(-9.8, -.2), (-11, .2), (-12.2, .95)], stem=[(9.8, -.2), (11, .2), (12.2, .9)], sheer=[(-12.2, .95), (-7, .66), (0, .6), (7, .66), (12.2, .9)], keel=[(-9.8, -.2), (0, -.3), (9.8, -.2)], beam=[(-12.2, .55), (-8, 1.05), (0, 1.25), (8, 1.05), (12.2, .5)], full=3.5, floor=.6, thick=.06),
    keelboat=dict(about="Missouri keelboat: pointed at both ends, flat floor", stern=[(-7.6, -.45), (-8.0, .2), (-8.3, 1.1)], stem=[(7.2, -.45), (7.9, .3), (8.4, 1.25)], sheer=[(-8.3, 1.1), (-4, .85), (0, .8), (4, .88), (8.4, 1.25)], keel=[(-7.6, -.45), (0, -.55), (7.2, -.45)],
                  beam=[(-8.3, .25), (-7, 1.2), (-3, 1.75), (3, 1.75), (6.6, 1.15), (8.4, .07)], full=[(-7, 2.2), (0, 3.0), (7, 2.0)], floor=[(-7, .2), (0, .5), (7, .15)], thick=.08),
    strug=dict(about="chaika, kusovaya, nasad: clinker boats, pointed and high at both ends", stern=[(-6.4, -.6), (-7.4, .3), (-8.1, 2.1)], stem=[(6.2, -.6), (7.4, .4), (8.3, 2.4)], sheer=[(-8.1, 2.1), (-4, 1.3), (0, 1.1), (4, 1.35), (8.3, 2.4)], keel=[(-6.4, -.6), (0, -.75), (6.2, -.6)],
               beam=[(-8.1, .07), (-6.6, 1.0), (-3, 1.9), (2, 1.95), (6, 1.15), (8.3, .06)], full=[(-7, 1.6), (0, 2.3), (7, 1.6)], floor=.12, rise=.2, thick=.07),
    dalca=dict(about="Chilote and Mapuche boat of three or five sewn planks: sharp chines, swept ends", stern=[(-2.9, .10), (-3.4, .45), (-3.9, 1.0)], stem=[(2.9, .10), (3.5, .5), (4.1, 1.1)], sheer=[(-3.9, 1.0), (-2, .62), (0, .52), (2, .64), (4.1, 1.1)], keel=[(-2.9, .10), (-1.5, -.12), (0, -.17), (1.5, -.12), (2.9, .10)],
               beam=[(-3.9, .12), (-2.5, .5), (0, .68), (2.5, .5), (4.1, .1)], full=1.12, floor=.5, thick=.035))


def plan(kind, L=None, B=None, high=None, **change):
    """ready hull lines of a type (names in PLANS), stretched to the hull length L and the full breadth B (metres) and heights times `high` (default: grows a little slower than the length). change: any argument of Hull in final metres"""
    q = {k: v for k, v in PLANS[kind].items() if k != "about"}
    L0, b0 = q["stem"][-1][0] - q["stern"][-1][0], 2 * max(y for _, y in q["beam"])
    kx = (L or L0) / L0
    ky = B / b0 if B else kx ** .9
    kz = high or (kx * ky) ** .4
    f = lambda rows, k: [(x * kx, v * k) for x, v in rows] if hasattr(rows, "__len__") else rows
    out = {k: f(v, dict(stern=kz, stem=kz, sheer=kz, keel=kz, beam=ky).get(k, 1)) for k, v in q.items() if k != "thick"}
    return Hull(**{**out, "thick": q["thick"] * kz ** .7, **change})


# ---------------------------------------------------------------- sails by their measures; V.hoist() rigs them completely
def _sail(kind, m_, corners, kw, **default):
    s = Sail(*corners, **{**default, **kw})
    s.kind, s.mast = kind, m_
    return s


def junk_sail(mast, w, h, foot=1.8, fore=.22, high=.54, lean=.29, battens=7, swing=22, **kw):
    """battened sail: w breadth, h height of the peak over the foot (metres), foot: height of the foot over the mast's foot; fore: part of the breadth in front of the mast; high: height of the fore edge as a part of h; lean: how far the peak stands in from the after edge; swing: degrees let out to the right.
    South China: high .5, leech .10 (round), North China and Japan: high .9, lean .05, leech .02 (tall rectangle), Vietnam: battens 4-6, high .45"""
    x, y, z = mast.at(foot)
    X = mast.at(foot + high * h)[0]
    a, c = (x + fore * w, y, z), (x - (1 - fore) * w, y, z + .05 * h)
    k = battens + 1
    fan = [((i / k) ** 1.04, (i / k) ** (1.2 if high < .8 else 1.04)) for i in range(1, k)]
    return _sail("junk", mast, (a, c, (c[0] + lean * w, y, z + h), (X + fore * w * .9, y, z + high * h)), kw, belly=.05, hold=("head", "foot"), leech=.10, battens=battens, panel=.009 * w, twist=8, mast=mast, swing=swing, nv=4 * k, nu=30, fan=fan)


def lateen_sail(mast, yard, slope=42, cross=.92, part=.43, settee=.075, foot_=.56, clew=0.0, swing=17, **kw):
    """lateen or settee sail: yard = its length (metres; dhows: as long as the hull), slope of the yard in degrees; it crosses the mast at the part `cross` of the mast's height and `part` of its own length from the fore end.
    settee: length of the short fore edge as a part of the yard (0.01 = true lateen, Mediterranean, India), foot_: length of the foot as a part of the yard, clew: how much higher the clew is than the tack (metres)"""
    a = math.radians(slope)
    d = np.array([-math.cos(a), 0, math.sin(a)])
    p = mast.at(mast.h * cross)
    t, q = p - d * yard * part, p + d * yard * (1 - part)
    k = t - (0, 0, max(settee, .008) * yard)
    return _sail("lateen", mast, (k, k + (-foot_ * yard, 0, clew), q, t), kw, belly=.10, hold=("head",), foot=-.05, leech=-.035, head=.03, mast=mast, off=mast.r.max() + .16, swing=swing, flutes=max(8, int(yard / 2)), nu=38, nv=28)


def tanja_sail(mast, w, h, foot=1.2, fore=.42, tilt=20, lean=.20, swing=14, **kw):
    """Malay and Javanese canted sail between two spars: w along the foot, h along the fore edge; tilt: slope of the upper spar in degrees (the lower one has a third of it); lean: how far the sail leans aft as a part of h"""
    x, y, z = mast.at(foot)
    a = np.array([x + fore * w, y, z])
    t, u = math.tan(math.radians(tilt)), math.tan(math.radians(tilt * .35))
    b = a + (-lean * h, 0, h)
    return _sail("tanja", mast, (a, a + (-w, 0, w * u), b + (-w * .97, 0, w * .97 * t), b), kw, belly=.09, hold=("head", "foot"), leech=-.03, luff=-.02, mast=mast, off=mast.r.max() + .14, swing=swing, nu=34, nv=28)


def claw_sail(mast, h, w, foot=.4, style="hawaii", hollow=.24, swing=16, **kw):
    """Pacific sails, h high and w wide. style hawaii: apex down at the mast, a boom that curves up aft, deeply hollow top (Hawaii, Tahiti, Marquesas); rarawa: triangle standing on its tip with nearly straight sides (Maori); oceanic: crab claw with the tip at the bow and two long spars (Micronesia, Fiji, Tonga)"""
    x, y, z = mast.at(foot)
    r = mast.r.max() + .06
    if style == "oceanic":
        a, b, c = np.array([x + w * .52, y, z]), np.array([x - w * .48, y, z + h]), np.array([x - w * .60, y, z + h * .20])
        return _sail("oceanic", mast, (a, c, b, b), kw, belly=.10, hold=("luff", "foot"), luff=.07, foot=.06, leech=-hollow, mast=mast, off=mast.r.max() + .12, swing=swing, nu=30, nv=30)
    a, b = np.array([x - r, y, z]), mast.at(foot + h) - (r, 0, 0)
    if style == "rarawa":
        c, d = a + (-w * .5, 0, h * .5), a + (-w, 0, h * 1.02)
        E = dict(foot=.03, leech=.03)
    else:
        c, d = a + (-w * .66, 0, h * .26), a + (-w * .98, 0, h * 1.02)
        E = dict(foot=[a, a + (-w * .32, 0, h * .06), c], leech=[c, a + (-w * .90, 0, h * .58), d])
    return _sail("claw", mast, (a, c, d, b), kw, belly=.10, hold=("luff", "foot", "leech"), head=-hollow, about=(x, y), swing=swing, nu=28, nv=30, **E)


def square_sail(mast, w, h, foot=1.6, top=.96, turn=10, **kw):
    """square sail across the ship: w breadth of the foot, h height, top: breadth of the head as a part of w; turn: degrees the yard is braced round"""
    x, y, z = mast.at(foot)
    X = mast.at(foot + h)[0] + mast.r.max() + .1
    return _sail("square", mast, ((X, y + w / 2, z), (X, y - w / 2, z), (X, y - w * top / 2, z + h), (X, y + w * top / 2, z + h)), kw, belly=.13, wind=(1, 0, 0), hold=("head",), foot=-.05, leech=-.02, luff=-.02, about=(x, y), swing=turn, nu=30, nv=24)


def lug_sail(mast, w, h, foot=1.4, fore=.25, high=.66, lean=.06, swing=18, **kw):
    """loose four-cornered sail under a slanting yard (Vietnam, Korea, Japan, Bengal): measures as in junk_sail(), without battens"""
    x, y, z = mast.at(foot)
    a, c = (x + fore * w, y, z), (x - (1 - fore) * w, y, z + .03 * h)
    return _sail("lug", mast, (a, c, (c[0] + lean * w, y, z + h), (mast.at(foot + high * h)[0] + fore * w, y, z + high * h)), kw, belly=.10, hold=("head",), leech=-.03, foot=-.05, mast=mast, off=mast.r.max() + .14, swing=swing, nu=32, nv=26)


def tri_sail(mast, w, foot=1.0, high=.97, rise=.4, boom=True, swing=14, **kw):
    """triangular sail laced to its mast (jangada, Bermuda, small canoes): w breadth of the foot, rise: how much higher the clew is"""
    x, y, z = mast.at(foot)
    r = mast.r.max() + .03
    a, t = np.array([x - r, y, z]), mast.at(mast.h * high) - (mast.r.min() + .03, 0, 0)
    return _sail("tri", mast, (a, a + (-w, 0, rise), t, t), kw, belly=.12, hold=("luff", "foot") if boom else ("luff",), leech=.05, about=(x, y), swing=swing, nu=28, nv=30)


def sprit_sail(mast, w, h, foot=1.0, high=1.32, swing=16, **kw):
    """four-cornered sail laced to the mast and stretched by a diagonal pole (West Africa, small coasters): h along the mast, high: height of the peak as a part of h"""
    x, y, z = mast.at(foot)
    r = mast.r.max() + .03
    return _sail("sprit", mast, ((x - r, y, z), (x - w, y, z + .06 * h), (x - w * .92, y, z + h * high), tuple(mast.at(foot + h) - (r, 0, 0))), kw, belly=.11, hold=("luff",), head=-.03, leech=-.03, foot=-.04, about=(x, y), swing=swing, nu=28, nv=26)


def jib_sail(tack, head, clew, **kw):
    """fore sail on a stay from tack to head (points)"""
    h = np.asarray(head, float)
    return _sail("jib", None, (tack, clew, tuple(h - (.1, 0, 0)), tuple(h)), kw, belly=.09, hold=("luff",), foot=.05, leech=-.05, nu=20, nv=24, folds=.02)


def _hoist(self, s, bones, cloth=None, to=None, r=None, wood="wood #6b4d2f", label=None, gain=None, fall=None, line_=None, step=.75, halyards=True, u=None):
    """rigs a sail made by junk_sail(), lateen_sail(), tanja_sail(), claw_sail(), square_sail(), lug_sail(), tri_sail(), sprit_sail() or jib_sail(): cloth on the sail bones, its spars, ties, battens, sheets, lifts and halyard.
    to: where the sheet is made fast (x, y, z), square: the left side, the right one is mirrored; r: thickness of the main spar (default from its length); fall: where the halyard comes down; u: place of the halyard along the yard"""
    k, m, c = s.kind, s.mast, cloth or sailcloth()
    label = label or "sail " + (bones if isinstance(bones, str) else bones[0])
    q = lambda e: float(np.linalg.norm(np.diff(s.base[e], axis=0), axis=1).sum())
    H = q("head") if k not in ("claw", "tri", "jib", "oceanic") else q("luff")
    r = r or max(.03, .0068 * H + .012)
    ln = line_ or max(.012, min(.026, .0012 * H))
    moving, fast = [s.cloth(c)], []
    if to is not None and k not in ("junk", "square"):
        moving.append(s.sheet([(1, 0)] if k != "oceanic" else [(.93, 0)], to, ln))
    if k == "junk":
        n = s.nb
        moving.append(s.battens(max(.028, r * .36), "bamboo #5f4d2c", both=True))
        if to is not None:
            t = [(1, i / (n + 1)) for i in range(1, n + 1)]
            h = max(2, n // 2)
            moving += [s.sheet(t[:h], to, ln * .8), s.sheet(t[h:], np.add(to, (0, .4, .1)), ln * .8, gather=.7)]
        fast += [s.spar("head", (r * .9, r, r * .5), (.35, .25), wood, out=r), s.ties("head", step), s.spar("foot", (r * .55, r * .75, r * .55), (.2, .3), "bamboo #5f4d2c", kind="bamboo", out=r * .5), s.parrels(m), s.lifts(m)]
    elif k == "lateen":
        fast += [s.spar("head", (r * .5, r, r * .34), (.035 * H, .02 * H), wood, out=0, fish=.5), s.ties("head", step)]
        fast.append(line([tuple(s.last[1]), (float(s.last[1][0]) + .4, float(m.foot[1]), float(m.foot[2]) + .3)], ln))
    elif k in ("tanja", "oceanic"):
        fast += [s.spar("head" if k == "tanja" else "luff", (r * .7, r, r * .6), (.03 * H, .05 * H), wood, out=0, kind="bamboo" if "bamboo" in wood else "spar"), s.ties("head" if k == "tanja" else "luff", step)]
        fast += [s.spar("foot", (r * .7, r * .9, r * .6), (.03 * H, .05 * H), wood, out=0, kind="bamboo" if "bamboo" in wood else "spar"), s.ties("foot", step)]
        if to is not None and k == "tanja":                     # brace of the upper spar
            fast.append(line([tuple(s.at(1, 1)), np.add(to, (-.3, -.5, .2))], ln * .8, .01))
    elif k == "square":
        fast += [s.spar("head", (r * .6, r, r * .6), (.04 * H, .04 * H), wood, out=0), s.ties("head", step)]
        a, b = s.last[1], s.last[-2]
        fast += [line([tuple(m.at(m.h * .97)), tuple(p)], ln * .8) for p in (a, b)]
        if to is not None:
            to = np.asarray(to, float)
            moving += [s.sheet([(e, 0)], to * (1, f, 1), ln) for e, f in ((0, 1), (1, -1))]
            fast += [line([tuple(p), tuple((to + (-1.2, 0, .15)) * (1, f, 1))], ln * .8, .01) for p, f in ((a, 1), (b, -1))]
    elif k == "lug":
        fast += [s.spar("head", (r * .6, r, r * .5), (.04 * H, .04 * H), wood, out=0), s.ties("head", step), line([tuple(s.at(0, 0)), (float(s.at(0, 0)[0]) + .3, float(m.foot[1]), float(m.foot[2]) + .2)], ln)]
    elif k == "claw":
        s.base["boom"] = np.concatenate([s.base["foot"], s.base["leech"][1:]])
        fast += [s.spar("luff", (r, r * .9, r * .5), (.1, .3), wood, out=0), s.ties("luff", step), s.spar("boom", (r, r * .9, r * .45), (.1, .3), wood, out=0), s.ties("boom", step)]
        fast.append(line([tuple(s.last[-2]), tuple(m.at(m.h * .97))], ln * .8, .03))
    elif k in ("tri", "sprit"):
        fast.append(join([lash(m.at(h), m.d, m.rad(h) + .035, .05, ln * .8, turns=2, seg=4) for h in np.linspace((s.base["luff"][0][2] - m.foot[2]) + .2, s.base["luff"][-1][2] - m.foot[2] - .2, max(4, int(H / step)))]))
        if "foot" in s.fixed:
            fast += [s.spar("foot", (r, r * 1.05, r * .7), (.05, .25), wood, out=0), s.ties("foot", step)]
        if k == "sprit":
            fast.append(spar([tuple(m.at(float(s.base["luff"][0][2] - m.foot[2]) + .25) - s.n * (m.r.max() + r)), tuple(s.at(1, 1) - s.n * r)], (r, r * 1.1, r * .6), wood, 8, 9))
    elif k == "jib":
        fast.append(line([tuple(s.base["luff"][0]), tuple(s.base["luff"][-1])], ln * 1.3))
    if halyards and k in ("junk", "lateen", "tanja", "lug", "square"):
        fast.append(halyard(m, s, u if u is not None else .5 if k == "square" else float(np.argmin(np.linalg.norm((s.base["head"] - m.at(m.h * .95)) * (1, 1, .2), axis=1))) / (len(s.base["head"]) - 1), fall, parts=3 if H > 7 else 2, r=ln))
    self.sail(moving, bones, gain=gain if gain is not None else dict(junk=.35, claw=.5, tanja=.55, oceanic=.55).get(k, .65), label=label)
    return self.add(fast, "rigging")


Vessel.hoist = _hoist


def _picture(self, file, u=(.2, .8), v=(.25, .8), out=.028, sides=2, n=16, **kw):
    """a drawn emblem on the sail between u and v (parts of its breadth from the fore edge and of its height), seen the right way round from both sides; goes to V.sail() with the cloth or V.hoist(..., ) as V.sail([s.picture(..)], ..., spare bones not needed: use the same bones)"""
    U, W = np.meshgrid(np.linspace(*u, n), np.linspace(*v, n))
    x, y = U * (self.nu - 1), W * (self.nv - 1)
    i, j = np.clip(x.astype(int), 0, self.nu - 2), np.clip(y.astype(int), 0, self.nv - 2)
    a, b = x - i, y - j
    L = (1 - a) * (1 - b) * self.loose[j, i] + a * (1 - b) * self.loose[j, i + 1] + (1 - a) * b * self.loose[j + 1, i] + a * b * self.loose[j + 1, i + 1]
    m, ps = "picture file=%s" % file + "".join(" %s=%s" % q for q in kw.items()), []
    for s in (1, -1)[:sides]:
        P = self.at(U, W, s * out)
        nn = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0])
        f = nn @ self.N[self.nv // 2, self.nu // 2] * s < 0
        g = np.stack(np.meshgrid(np.linspace(1, 0, n) if f else np.linspace(0, 1, n), np.linspace(0, 1, n)), -1)
        p = grid(P, mat=m, uv=g, flip=f)
        p.at["sail"] = np.stack([U, W, L], -1).reshape(-1, 3)
        ps.append(p)
    return join(ps)


Sail.picture = _picture


def _stalks(self, n=46, r=.03, mt=None, cords=6, cord=.012, seed=0, colors=("#a78f58", "#957c48", "#b39c68", "#836b40")):
    """a sail of reeds or split bamboo (totora): stalks from the foot to the head, held by lying cords; use in place of cloth()"""
    rng, out = np.random.default_rng(seed), []
    m = [mt] if mt else [reed(c, 0) for c in colors]
    v = np.linspace(-.012, 1.012, 14)
    for i in range(n):
        u = np.full(14, (i + .5) / n)
        P = self.at(u, v) + (0, 0, 1) * (np.where(v < 0, -.05, np.where(v > 1, .07, 0)) * rng.uniform(.2, 1.6))[:, None]
        W = float(np.linalg.norm(self.at(1, .5) - self.at(0, .5))) / n
        p = vary(turned(tube(P, max(r, W * .56) * rng.uniform(.9, 1.1), 5, m[rng.integers(len(m))])), rng, .12, .02)
        p.at["sail"] = np.repeat(np.stack([u, np.clip(v, 0, 1), np.interp(np.clip(v, 0, 1), np.linspace(0, 1, self.nv), self.loose[:, int(u[0] * (self.nu - 1))])], 1), 5, 0)
        out.append(p)
    for w in np.linspace(.04, .96, cords):
        for s in (-1, 1):
            out.append(self.tag(line(self.at(np.linspace(0, 1, 24), np.full(24, w), s * max(r, W * .56) * 1.0), cord, mt=rope_mat("#5d4a30"), seg=4)))
    return join(out)


Sail.stalks = _stalks


def tripod(foot, height, r=(.14, .12, .08), spread=1.1, third=2.4, mt="bamboo #8d7745", **kw):
    """Malay and Philippine mast of three legs: two side by side (spread: half their distance), the third one stands `third` metres in front (negative: aft). Use it like a Mast"""
    m = Mast(foot, height, r, mt=mt, **{**dict(truck=False), **kw})
    f = m.foot
    legs = [spar([f + (0, s * spread, -.3), m.at(height * .55) + (0, s * spread * .42, 0), m.top + (0, s * .05, 0)], r, mt, 9, 14) for s in (-1, 1)] + [spar([f + (third, 0, -.3), m.top + (m.r[-1] * 2, 0, -.15)], r, mt, 9, 14)]
    steps = [spar([m.at(height * h) + (0, -spread * (1 - h) * .98, 0), m.at(height * h) + (0, spread * (1 - h) * .98, 0)], .035, mt, 6, 3) for h in np.arange(.12, .9, .11)]
    m.part = join(legs + steps + [lash(m.top - m.d * .25, m.d, m.r[-1] * 2.6, .3, .02), lash(m.top - m.d * .9, m.d, m.r[-1] * 2.9, .16, .02)])
    return m


# ---------------------------------------------------------------- sewn seams, woven skins, floats, double hulls, rafts, hide boats
def woven(c="#7d6844", strip=.04, tar=.4, wet=.7, rough=.6, seed=0):
    """basket work of split bamboo or cane for uv = metres along, metres across (Hull.log, hideboat): twill of strips, smeared with dark resin (tar 0-1)"""
    name = _name("woven", c, strip, tar, wet, rough, seed)

    def fn(nm):
        n = mat.Net(nm)
        x, y, _ = _xy(n, n.uv(1.0))
        cc = mat.rgb(c)
        u, v = n.math("DIVIDE", x, strip), n.math("DIVIDE", y, strip)
        fu, fv = n.math("FLOOR", u), n.math("FLOOR", v)
        od = n.math("LESS_THAN", n.math("MODULO", n.math("ADD", n.math("ADD", fu, fv), 4000.0), 4.0), 1.9)
        hu, hv = n.math("SINE", n.math("MULTIPLY", n.math("FRACT", u), math.pi)), n.math("SINE", n.math("MULTIPLY", n.math("FRACT", v), math.pi))
        h = n.math("ADD", n.math("MULTIPLY", od, hu), n.math("MULTIPLY", n.math("SUBTRACT", 1.0, od), hv))
        r = _rand(n, n.math("ADD", n.math("MULTIPLY", fu, od), n.math("MULTIPLY", n.math("SUBTRACT", 1.0, od), n.math("ADD", fv, 700.0))), seed)
        col = n.mix(1.0, cc + (1,), n.math("ADD", .72, n.math("MULTIPLY", r, .5)), "MULTIPLY")
        col = n.mix(n.ramp(h, .55, .1, 0, .8), col, mat.shade(cc, .22))
        t = n.math("MULTIPLY", n.ramp(n.noise(.5, 6, .7, seed=seed + 2), .72 - tar * .5, .80 - tar * .4), .85)
        col = n.mix(t, col, n.mix(1.0, col, (.30, .21, .14), "MULTIPLY"))
        z = n.math("ADD", n.math("DIVIDE", _xy(n, n.attr("rest"))[2], M), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(.25, 4, .6), .5), .2))
        w = n.ramp(z, .26, .05, 0, wet)
        col = n.mix(w, col, n.mix(1.0, col, (.38, .36, .30), "MULTIPLY"))
        ro = n.math("SUBTRACT", rough, n.math("ADD", n.math("MULTIPLY", w, .3), n.math("MULTIPLY", t, .2)), clamp=True)
        return n.finish(mat.grime(n, col, .2, seed), ro, 0, n.bump(h, .9, .10), Specular_IOR_Level=.4)
    return _own(name, fn)


def _sewn(self, seams=8, step=.14, size=.055, r=.008, x0=None, x1=None, mt="rope #6a5638", strip="rope #4a3a26", cross=True, sides="both"):
    """stitches of cord over the seams of a sewn boat (mtepe, dalca, Niger and Indian boats). seams: number of planks, or a list of parts of the girth (0 keel - 1 top edge); step: distance of the stitches; cross: X stitches; strip: the wadding under them (None = none)"""
    gs, out, t = np.linspace(0, 1, seams + 1)[1:-1] if np.isscalar(seams) else seams, [], np.linspace(.004, .996, 90)
    for g in gs:
        P = self.S(t, [g])[:, 0]
        ok = (P[:, 0] > (x0 if x0 is not None else -1e9)) & (P[:, 0] < (x1 if x1 is not None else 1e9)) & (P[:, 1] > .02)
        A = unit((self.S(t, [min(g + .01, 1)]) - self.S(t, [g - .01]))[:, 0])
        P, A = P[ok], A[ok]
        if len(P) < 4:
            continue
        T = unit(np.gradient(P, axis=0))
        N = unit(np.cross(A, T))
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        if strip:
            out.append(prism(P + N * .004, [(size * .45, -.004), (size * .3, .012), (-size * .3, .012), (-size * .45, -.004)], strip, up=N, caps=False))
        s = np.arange(step / 2, L[-1], step)
        f = lambda Q: np.stack([np.interp(s, L, Q[:, i]) for i in range(3)], 1)
        p, a, e, n = f(P), f(A), f(T), f(N)
        for k in ((-1, 1) if cross else (0,)):
            d = a * size + e * k * step * .36
            C = np.stack([p - d - n * .002, p - d * .55 + n * r * 1.5, p + d * .55 + n * r * 1.5, p + d - n * .002], 1)   # 4 points over the seam
            w = unit(np.cross(d, n)) * r
            V = np.stack([C + w[:, None], C - w[:, None]], 2)                                                              # stitch, point, side
            ix = np.arange(len(s) * 8).reshape(-1, 4, 2)
            F = np.concatenate([np.stack([ix[:, i, 0], ix[:, i + 1, 0], ix[:, i + 1, 1], ix[:, i, 1]], 1) for i in range(3)])
            q = Part(V.reshape(-1, 3), F, mat=mt)
            out.append(q if (q.normals() * np.repeat(n, 8, 0)).sum() > 0 else q.flip())
    p = join(out)
    return p if sides == "L" else p.both("y")


Hull.sewn = _sewn


def twin(parts, y):
    """both hulls of a double canoe: the parts of one hull (made round y = 0) at +y and -y"""
    p = join(parts) if isinstance(parts, (list, tuple)) else parts
    return p.move(0, y, 0) + p.move(0, -y, 0)


def crossbeams(hull, xs, y, r=.09, over=.35, mt="wood #6a4c30", lift=.02, rope=.013):
    """round beams over two hulls at +y and -y, lashed down to every gunwale"""
    out = []
    for x in xs:
        z = float(hull.zs(x))
        w = float(hull.y(x, z - .03))
        z += r + lift
        out.append(spar([(x, -(y + w + over), z), (x, y + w + over, z)], (r * .85, r, r * .85), mt, 9, 7))
        for s in (-1, 1):
            for c, o in ((y - w, -1), (y + w, 1)):
                out.append(lash((x, s * (c - o * hull.th * .4), z), (0, 1, 0), r, .13, rope, turns=4, seg=4))
                out += [line([(x + d, s * (c + o * .015), z - r * .4), (x + d * 1.7, s * (c + o * .02), z - r - .26)], rope, seg=4) for d in (-r, r)]
                out.append(line([(x - r * 1.75, s * (c + o * .025), z - r - .25), (x + r * 1.75, s * (c + o * .025), z - r - .25)], rope * 1.2, seg=4))
    return join(out)


def platform(x0, x1, y, z, wide=.22, mt="wood #7a6347", th=.045, gap=.014, seed=0, across=False):
    """deck of loose boards on beams, from -y to y; across: boards from side to side"""
    rng = np.random.default_rng(seed)
    a, b = (-y, y) if not across else (x0, x1)
    n = max(1, int(round((b - a) / wide)))
    out = []
    for i in range(n):
        c, e = a + (b - a) * (i + .5) / n, rng.normal(0, .03, 2)
        P = [(x0 + e[0], c, z), (x1 + e[1], c, z)] if not across else [(c, -y + e[0], z), (c, y + e[1], z)]
        out.append(vary(timber(P, (b - a) / n - gap, th, mt, cut=.15), rng, .14))
    return join(out)


def outrigger(hull, y=3.0, L=None, r=.12, xs=(-1.7, 1.7), x=0.0, side="L", style="pegs", rise=.18, mt="wood #8a7452", boom="wood #5d4329", boom_r=.05, over=.3):
    """float beside a canoe on booms lashed to its gunwales. y: distance of the float from the middle; L: its length (default .55 of the hull); side: L, R or LR (double outriggers of Java and the Philippines).
    style: pegs (straight booms, crossed sticks down to the float: Oceania) or bent (booms bend down to it: Indonesia, East Africa, Madagascar); boom: any material, bamboo gets nodes"""
    L = L or (hull.x1 - hull.x0) * .55
    u = np.linspace(-1, 1, 25)
    pole = (lambda P, q: bamboo(P, q, .45, boom, 7, .9)) if boom.startswith("bamboo") else (lambda P, q: spar(P, (q, q * .95, q * .8), boom, 8))
    zf, out = r * .6, []
    for s in ([1, -1] if side == "LR" else [1] if side == "L" else [-1]):
        P = np.stack([x + u * L / 2, 0 * u + s * y, zf + np.abs(u) ** 5 * L * .055], 1)
        out.append(turned(tube(P, r * (1 - .62 * np.abs(u) ** 5), 11, mt)))
        for k in xs:
            zg = float(hull.zs(k)) + boom_r
            w = float(hull.y(k, zg - .06))
            if style == "pegs":
                B = path([(k, -s * (w + over), zg), (k, 0, zg + .02), (k, s * (w + (y - w) * .55), zg + rise), (k, s * (y + over), zg + rise * .8)], 16)
                e = B[np.argmin(abs(B[:, 1] - s * y))]
                for a in (-.22, .22):
                    for b in (-.07, .07):
                        out.append(spar([(k + a, s * y + b * 1.2, zf + r * .55), (k + a * .10 - b * .5, s * y - b, e[2] + .12)], (.016, .014), boom if not boom.startswith("bamboo") else "wood #5d4329", 5, 3))
                out.append(lash(e, (0, 1, 0), boom_r, .14, .011, turns=4, seg=4))
            else:
                B = path([(k, -s * (w + over), zg), (k, 0, zg + .02), (k, s * (w + (y - w) * .4), zg + rise), (k, s * (y - .28), zg * .72), (k, s * (y - .02), zf + r + boom_r * .7), (k, s * (y + .16), zf + r + boom_r * .7)], 22)
                out.append(lash((k, s * y, zf + boom_r * .4), (1, 0, 0), r * 1.1, .12, .012, turns=3, seg=4, squash=1.2))
            out.append(pole(B, boom_r))
            out += [lash((k, q * (w - hull.th * .5), zg), (0, 1, 0), boom_r, .12, .012, turns=4, seg=4) for q in (-1, 1)]
    return join(out)


def raft(L=6.6, W=1.75, n=6, r=.15, nose=.34, mt="wood #8f7a58", cross=4, lashed=False, seed=0, wood="wood #5b432b", close=.24, tail=.05):
    """raft of tapered logs side by side with turned-up noses; the tops of the logs are at z = r + .05. lashed: ropes round the cross poles (Peru, Coromandel), else wooden pins (jangada of Brazil); close: how much the logs run together at the bow"""
    rng, out = np.random.default_rng(seed), []
    u = np.linspace(0, 1, 22)
    for i in range(n):
        v = (i + .5) / n * 2 - 1
        l0, l1 = -L / 2 + rng.uniform(0, .10) + .18 * abs(v) ** 2, L / 2 - abs(v) ** 1.6 * L * .075 - rng.uniform(0, .05)
        q = r * (1.10 if i in (0, n - 1) else rng.uniform(.93, 1.04))
        x = l0 + (l1 - l0) * u
        P = np.stack([x, v * W / 2 * (n / (n + .0)) * (1 - close * smooth(u, .45, 1)) + .012 * np.sin(x * 2 + i), .05 + nose * smooth(u, .62, 1.05) ** 1.5 + tail * smooth(1 - u, .8, 1.1) + (r - q)], 1)
        R = q * (1 - .42 * smooth(u, .72, 1.02) - .12 * smooth(1 - u, .85, 1)) * (1 + rng.normal(0, .012, 22))
        out.append(vary(turned(tube(P, R, 11, mt)), rng, .12))
    for k, x in enumerate(np.linspace(-L * .38, L * .30, cross)):
        w = W / 2 * (1 - close * float(smooth((x + L / 2) / L, .45, 1)))
        z = .05 + r + .045 + nose * float(smooth((x + L / 2) / L, .62, 1.05)) ** 1.5
        out.append(spar([(x, -w - .12, z), (x, w + .12, z)], .045, wood, 7, 5))
        if lashed:
            for i in range(n):
                y = ((i + .5) / n * 2 - 1) * w
                out.append(lash((x, y, z - .02), (0, 1, 0), .055, .05, .012, turns=2, seg=4))
                out += [line([(x + s * .055, y, z), (x + s * .10, y + W / n * .5, z - r * .8)], .011, seg=4) for s in (-1, 1)]
        else:
            out += [spar([(x, ((i + .5) / n * 2 - 1) * w, z - .1), (x, ((i + .5) / n * 2 - 1) * w, z + .085)], (.016, .013), "wood #3f2d1c", 5, 2) for i in range(n)]
    return join(out)


def hideboat(r=.85, h=.62, draft=.16, long=1.06, mt="hide #35261a", inner="leather #7d6243 rough=.8", rods=7, hoops=2, wood="wood #8a7350", lace="leather #a08a62 rough=.7", tail=True, fur=True, seed=0):
    """round boat of one hide over a basket of willow rods (bull boat of the Missouri, hair outside, the tail left on), floats at z = 0 with the origin in its middle. Other skins: mt=woven() basket boat of Vietnam or Iraq, "leather ..." coracle. long: a little oval"""
    rng = np.random.default_rng(seed)
    pr = path([(0, 0), (.42, .005), (.74, .05), (.93, .22), (1.0, .50), (.985, .80), (.96, 1.0)], 22) * (r, h)
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    f = rng.random(5) * 6
    wob = lambda q: 1 + q[:, None] ** 2 * (.018 * np.sin(3 * a + f[0]) + .012 * np.sin(5 * a + f[1])) + smooth(q, .55, 1)[:, None] * .010 * np.sin(17 * a + 3 * np.sin(2 * a + f[2]))
    q = np.linspace(0, 1, 22)
    dz = lambda q: (q[:, None] ** 3) * (.030 * np.sin(2 * a + f[3]) + .012 * np.sin(5 * a + f[4]))

    def skin(pr, q, k=0.0):
        R = np.maximum(pr[:, 0] - k, 0)[:, None] * wob(q)
        return np.stack([R * np.cos(a) * long, R * np.sin(a) / long ** .5, pr[:, 1:2] + dz(q) - draft + (k if k else 0) * (1 - q[:, None])], -1)
    over = np.array([(pr[-1][0] * .985, h * 1.035), (pr[-1][0] * .955, h * 1.04), (pr[-1][0] * .935, h * .99), (pr[-1][0] * .925, h * .88)])
    A, B = skin(np.concatenate([pr, over]), np.concatenate([q, np.ones(4)])), skin(pr, q, .022)
    A[-1, :, 2] += rng.normal(0, .018, 48)                      # ragged edge of the hide, folded inwards
    U = lambda P: np.stack([np.repeat((a * r)[None], len(P), 0), np.repeat(np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1))])[:, None], 48, 1)], -1)
    wrap_ = lambda P: np.concatenate([U(P), U(P)[:, :1] + (2 * np.pi * r, 0)], 1)
    out = [grid(A, True, mt, uv=wrap_(A)), grid(B, True, inner, uv=wrap_(B), flip=True)]
    I = skin(pr, q, .040)
    rho, zz = pr[:, 0] - .040, pr[:, 1] + .04 * (1 - q) - draft
    for y0 in np.linspace(-.74, .74, rods) * r:                 # two layers of rods that cross
        for k in (0, 1):
            m = rho > abs(y0) + .01
            x = np.sqrt(rho[m] ** 2 - y0 ** 2)
            P = np.concatenate([np.stack([-x[::-1], 0 * x + y0, zz[m][::-1]], 1), np.stack([x, 0 * x + y0, zz[m]], 1)]) + (0, 0, .013 * k)
            P = P if k else P[:, [1, 0, 2]]
            P = resample(P * (long, 1 / long ** .5, 1), 26)
            P[[0, -1], 2] = h - draft + .02 + rng.random(2) * .05
            out.append(vary(turned(tube(P, .0125, 5, wood)), rng))
    ring_ = lambda i, d, e=0.0: np.stack([I[i][:, 0] * (1 - d), I[i][:, 1] * (1 - d), I[i][:, 2] + e], 1)
    for i in np.linspace(12, 19, hoops).astype(int) if hoops else ():
        out.append(turned(tube(ring_(i, .035), .013, 5, wood, closed=True)))
    out += [turned(tube(ring_(21, .045 + d, .01), .019, 6, wood, closed=True)) for d in (0, .035)]
    t = np.linspace(0, 2 * np.pi, 341)                          # lacing over the rim
    c = np.stack([np.interp(t, np.append(a, 2 * np.pi), np.append(I[21][:, i], I[21][0, i])) for i in range(3)], 1) * (.985, .985, 1) + (0, 0, .015)
    o = unit(c * (1, 1, 0))
    out.append(line(c + o * (np.cos(t * 34) * .062)[:, None] + np.array([0, 0, 1.0]) * (np.sin(t * 34) * .040)[:, None], .0065, mt=lace, seg=4))
    if fur:                                                     # long hair of the hump and the edge
        for i in range(60):
            b = rng.uniform(0, 2 * np.pi)
            j = rng.integers(9, 21)
            p = np.array([np.interp(b, a, A[j][:, i_]) for i_ in range(3)])
            out.append(strands(p, unit(p * (1, 1, 0)) * .6 - (0, 0, 1), .11, 5, .016, mt.replace("hide", "hair") if mt.startswith("hide") else "hair #2a1d14", .5, .28, int(rng.integers(1e6)), 4))
    if tail:
        P = path([(-r * long * 1.0, .02, h * .55 - draft), (-r * long * 1.10, .03, h * .30 - draft), (-r * long * 1.22, .0, .03), (-r * long * 1.45, -.05, .02)], 14)
        out += [tube(P, np.linspace(.03, .012, 14), 6, mt), strands(P[-1], (-1, 0, .05), .3, 16, .022, "hair #1d140e", .15, .22, seed, 5)]
    return join(out)


# ---------------------------------------------------------------- galleries for rowers, walking boards, rudders at the side, sun roofs
def apostis(hull, x0, x1, out=.9, drop=.15, z=None, step=1.2, mt="wood #5f452c", floor="bamboo #8d7a48", rails=(.5, 1.0), struts=True, w=.10):
    """rowing and fighting gallery along both sides (Lanun, Moluccan and Javanese raiders, galleys): beams through the hull `drop` metres below the top edge (or at the height z), long timbers at the parts `rails` of its breadth `out`, a floor of poles. The oars go over its edge: bank(..., out=out, z=...)"""
    X = np.linspace(x0, x1, max(8, int((x1 - x0) / .6)))
    f = lambda x: (hull.zs(x) - drop) if z is None else curve(z)(x) if not np.isscalar(z) else np.full(np.shape(x), float(z))
    Y = lambda x, q: hull.y(x, f(x)) + out * q * np.minimum(1, np.minimum(x - x0 + .5, x1 - x + .5) / 1.0) ** .5
    L = lambda q, d=0.0: np.stack([X, Y(X, q), f(X) + d], 1)
    ps = [timber(L(q, .09), .09 if q < 1 else .12, .10, mt) for q in rails]
    for x in np.arange(x0 + .1, x1, step):
        a, b, h = float(hull.y(x, f(np.array(x)))), float(Y(np.array(x), 1.0)), float(f(np.array(x)))
        ps.append(timber([(x, a - .35, h), (x, b + .16, h)], w, w * .9, mt))
        if struts:
            g = h - out * .75
            ps.append(spar([(x, float(hull.y(x, g)) - .02, g), (x, a + (b - a) * .8, h - w * .3)], .032, mt, 6, 3))
    if floor:
        n = max(3, int(out / .13))
        ps += [bamboo(L(q, .055), .038, .5, floor, 5, .95) if floor.startswith("bamboo") else timber(L(q, .06), out / n * .85, .03, floor) for q in (np.arange(n) + .5) / n * .94 if min(abs(q - k) for k in rails) > .05]
    return join(ps).both("y")


def runway(hull, x0, x1, w=.45, inside=False, lift=.03, cleats=.5, mt="wood #8a7452", th=.05):
    """walking boards along both sides for the men who push the boat with poles (keelboat, champan), with cleats for their feet; inside: lies inside the top edge"""
    X = np.linspace(x0, x1, max(6, int((x1 - x0) / .5)))
    P = np.stack([X, hull.y(X, hull.zs(X) - .02) + w / 2 * (-1 if inside else 1), hull.zs(X) + lift + th / 2], 1)
    ps = [timber(P + (0, w / 4 * s, 0), w / 2 - .012, th, mt, cut=.12) for s in (-1, 1)]
    for x in np.arange(x0 + .3, x1 - .2, cleats):
        p = np.array([np.interp(x, X, P[:, i]) for i in range(3)])
        ps.append(timber([p + (0, -w * .44, th * .5 + .018), p + (0, w * .44, th * .5 + .018)], .05, .04, mt))
    for x in np.arange(x0 + .2, x1, 1.4):
        p = np.array([np.interp(x, X, P[:, i]) for i in range(3)])
        ps.append(timber([p + (0, -w * .7 * (1 if not inside else -1), -th), p + (0, w * .5 * (1 if not inside else -1), -th)], .08, .06, mt))
    return join(ps).both("y")


def side_rudder(hull, x, L=4.4, blade=(2.0, .55), side="R", r=.055, rake=16, out=.16, mt="wood #5a4028", beam=True, style="spade", top=.36):
    """quarter rudder of Southeast Asia: a blade on a round post, lashed to a beam at the side of the stern. side: R, L or LR; top: part of its length above the beam"""
    ps, z = [], float(hull.zs(x)) + .10
    w = float(hull.y(x, z - .15))
    a = math.radians(rake)
    d = np.array([-math.sin(a), 0, -math.cos(a)])
    for s in ([1, -1] if side == "LR" else [1] if side == "L" else [-1]):
        p = np.array([x, s * (w + out + r), z])
        ps.append(oar(L, blade, r, style, mt, knob=None).rot("x", 90).aim(p - d * L * top, p, (0, 1, 0)))
        ps += [lash(p + d * q, d, r, .16, .015) for q in (-.08, .12)]
        ps.append(spar([p - d * (L * top - .15), p - d * (L * top - .15) + (.75, -s * .25, .06)], (.032, .022), mt, 7, 3))
    if beam:
        ps.append(timber([(x + r * 2, -(w + .45), z), (x + r * 2, w + .45, z)], .13, .15, mt))
    return join(ps)


def fender(hull, x0, x1, z, r=.17, n=16, bind=.55, mt=None, stalk=.018, out=0.0):
    """thick reed bundles along both sides (Cossack chaika, marsh boats): they keep a swamped boat afloat; z: height of their middle, number or [(x, z)]"""
    X = np.linspace(x0, x1, 44)
    Z = curve(z)(X) if not np.isscalar(z) else np.full(44, float(z))
    P, N = hull.side(X, Z, 0)
    q = np.minimum(1, np.minimum(X - x0, x1 - X) / ((x1 - x0) * .09)) ** .6
    R = np.maximum(r * q, .035)
    return bundle(P + N * (R + out)[:, None], R, n, stalk, mt or reed("#8d7a4a"), bind, .012, bind_mt=rope_mat("#5d4a30"), up=(0, 0, 1)).both("y")


def awning(x0, x1, y, z, rise=.25, mt="cotton #a8956c", style="arch", deck=None, posts=3, post="wood #5b4028", r=.032, fringe=.20, teeth=.16, sag=.05, trim=None, th=.015, seed=0):
    """sun roof of cloth over x0..x1, -y..y, its edge at the height z. style: arch, ridge (tent) or flat; deck: height of the deck under it (then posts stand there); fringe: depth of the scalloped border, trim: its material"""
    u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(-1, 1, 17))
    f = np.random.default_rng(seed).random(3) * 6
    s = dict(arch=np.sqrt(np.maximum(1 - (v * .98) ** 2, 0)), ridge=1 - np.abs(v) ** 1.15, flat=1 - v ** 4)[style]
    k = max(posts - 1, 1)
    Z = z + rise * s - sag * np.sin(np.pi * u * k) ** 2 * (.45 + .55 * np.abs(v)) + .012 * np.sin(u * 23 + v * 5 + f[0]) + .008 * np.sin(v * 13 + u * 7 + f[1])
    P = np.stack([x0 + (x1 - x0) * u, v * y, Z], -1)
    g = np.stack([u * (x1 - x0), v * y], -1)
    out = [grid(P, mat=mt, uv=g), grid(P - (0, 0, th), mat=mt, uv=g, flip=True)]
    if fringe:
        R = np.concatenate([P[0], P[1:, -1], P[-1, -2::-1], P[-2:0:-1, 0]])
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([R, R[:1]]), axis=0), axis=1))])
        n = max(16, int(L[-1] / teeth)) * 4
        t = np.linspace(0, L[-1], n + 1)
        E = np.stack([np.interp(t, L, np.append(R[:, i], R[0, i])) for i in range(3)], 1)
        d = fringe * (.62 + .38 * np.abs(np.sin(np.arange(n + 1) * np.pi / 4)))
        o = unit((E - (np.array([(x0 + x1) / 2, 0, 0]))) * (1 / (x1 - x0), 1 / (2 * y), 0))
        F = np.stack([E, E + o * .02 - np.array([0, 0, 1.0]) * d[:, None]])
        out += [grid(F, mat=trim or mt, flip=True), grid(F - o * .01, mat=trim or mt)]
        out.append(tube(E[:-1:2], .014, 5, trim or "rope", closed=True))
    if deck is not None:
        for x in np.linspace(x0 + .06, x1 - .06, posts):
            for s_ in (-1, 1):
                out.append(spar([(x, s_ * (y - .06), deck), (x, s_ * (y - .06), z + .02)], r, post, 7, 3))
            out.append(spar(np.stack([np.full(9, x), np.linspace(-y, y, 9), np.interp(np.linspace(-1, 1, 9), v[:, 0], P[:, int(np.clip((x - x0) / (x1 - x0), 0, 1) * 30), 2]) - r - th], 1), r * .8, post, 6))
        out += [spar([(x0, s_ * (y - .05), z - .03), (x1, s_ * (y - .05), z - .03)], r * .8, post, 6) for s_ in (-1, 1)]
    return join(out)


def pavilion(x0, x1, y, z, h=1.9, roof="bangla", arches=3, ends=2, mt="paint #7a2a1a under=wood wear=.3", trim="paint #b08a3c under=wood wear=.35", tiles="paint #3f5a3c under=wood wear=.4", kind="lobed", rise=.75, over=.35, rail=.45):
    """Indian deck house of slender columns with cusped arches (state barges, sterns of Mughal and Bengal ships) over x0..x1, -y..y from the deck z. roof: bangla (curved like a bent bamboo hut), dome (onion dome over flat eaves) or flat; rail: height of a railing between the columns (0 = none)"""
    out = []

    def side(A, B, n):
        A, B = np.asarray(A, float), np.asarray(B, float)
        L, d = np.linalg.norm(B - A), unit(B - A)
        w = L / n
        o = arch(w * .86, h * .90, kind, 21, h * .52)
        q = np.concatenate([[(-w / 2, h * .98), (-w / 2, h * .52)], o, [(w / 2, h * .52), (w / 2, h * .98)]])
        t = math.degrees(math.atan2(d[1], d[0]))
        for i in range(n):
            c = A + d * w * (i + .5)
            out.append(plate(q, .05, mt, bevel=.008, seg=1).rot("z", t).move(*c))
            out.append(relief([(o[2:-2] * (1.0, 1.0) + (0, .035), .035)], .02, trim, "ridge").rot("x", 90).move(0, -.025, 0).both("y").rot("z", t).move(*c))
            if rail:
                out.append(lattice(w * .92, h * rail * .5, 7, 3, .016, trim, True).rot("z", t).move(*(c + (0, 0, h * rail * .30))))
    c = [(x0, -y, z), (x1, -y, z), (x1, y, z), (x0, y, z)]
    for k, n in ((0, arches), (1, ends), (2, arches), (3, ends)):
        side(c[k], c[(k + 1) % 4], n)
    P = [np.array(c[k]) + (np.array(c[(k + 1) % 4]) - c[k]) * i / n for k, n in ((0, arches), (1, ends), (2, arches), (3, ends)) for i in range(n)]
    r = .055 * h / 1.9
    col = lathe([(r * 1.5, 0), (r * 1.5, h * .05), (r * .9, h * .08), (r * 1.25, h * .16), (r * .8, h * .24), (r * .72, h * .48), (r * 1.2, h * .51), (r * .8, h * .54), (r * .8, h * .97)], 9, trim)
    out += [col.move(*p) for p in P]
    zt = z + h * .96
    for k in range(4):
        out.append(timber([np.array(c[k]) * (1, 1, 0) + (0, 0, zt), np.array(c[(k + 1) % 4]) * (1, 1, 0) + (0, 0, zt)], .12, .12, trim))
    u, v = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 15))
    X, Y = (x0 + x1) / 2 + u * ((x1 - x0) / 2 + over), v * (y + over)
    if roof == "bangla":
        Z = zt + .10 + rise * (1 - np.abs(v) ** 1.9) - .30 * u ** 2 * rise - .28 * rise * np.abs(v) ** 3 * u ** 2
        R = np.stack([X, Y, Z], -1)
        out += [grid(R, mat=tiles), grid(R - (0, 0, .06), mat=mt, flip=True)]
        for E in (R[0], R[-1], R[:, 0], R[:, -1]):
            out.append(timber(E - (0, 0, .03), .06, .13, trim))
        out.append(timber(R[7] + (0, 0, .03), .10, .08, trim))
        out += [lathe(np.array([(.05, 0), (.09, .07), (.04, .14), (.06, .20), (0, .34)]) * h / 1.9, 9, "brass").move(*(R[7, i] + (0, 0, .05))) for i in (3, 12, 21)]
    else:
        Z = zt + .10 - .10 * np.maximum(np.abs(u), np.abs(v)) ** 8
        R = np.stack([X, Y, Z], -1)
        out += [grid(R, mat=mt), grid(R - (0, 0, .06), mat=mt, flip=True)] + [timber(E - (0, 0, .03), .05, .10, trim) for E in (R[0], R[-1], R[:, 0], R[:, -1])]
        if roof == "dome":
            q = min((x1 - x0) / 2, y) * .74
            pr = np.array([(.92, 0), (.94, .10), (1.0, .30), (.99, .55), (.86, .85), (.60, 1.10), (.30, 1.30), (.10, 1.44), (.03, 1.52)]) * q
            a = np.linspace(0, 2 * np.pi, 49)[:-1]
            g = path(pr, 20)
            out.append(grid(np.stack([np.stack([r_ * (1 + .035 * np.abs(np.cos(8 * a))) * np.cos(a), r_ * (1 + .035 * np.abs(np.cos(8 * a))) * np.sin(a), 0 * a + z_], 1) for r_, z_ in g]), True, tiles).move((x0 + x1) / 2, 0, zt + .1))
            out.append(lathe(np.array([(.10, 0), (.16, .06), (.05, .13), (.10, .21), (.03, .28), (.05, .33), (0, .52)]) * q, 10, "brass").move((x0 + x1) / 2, 0, zt + .1 + 1.48 * q))
    return join(out)
