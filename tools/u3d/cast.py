"""The game's own units in full dress (body, armour, hat, weapon, horse, rider) with the game's textures and tints, as figures for the stage.
System Python: python cast.py Redcoat Huszar ...   takes the needed textures out of the packages first.
In Blender:    cast.cast("Redcoat", seed=1, civ="#7a1f22") -> Figure-like object with .arm .objects .riders .play()"""
import json, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract
from extract import INDEX
A = json.load(open(os.path.join(extract.OUT, "artdefs.json"), encoding="utf8"))
M, B, T = A["UnitMemberTypes"], A["UnitAttachmentBins"], A["UnitTintTypes"]
NAMES = {k.lower(): k for k in INDEX}


def model(n):
    return n if n in INDEX else NAMES.get(n.lower()) or next((k for k in INDEX if k.split(":")[-1].lower() == n.lower()), None)


def assets(path, culture="Any"):
    """a bin such as "Armor/Redcoat" or "Weapons/InfantryWeapons/#/AT_Crew_PistolA" -> [(model, scale)], tint of the bin"""
    p = path.split("/")
    g = B.get(p[0], {}).get("Groups", {}).get(p[1])
    if not g:
        return [], ""
    c = g["Cultures"].get(culture) or g["Cultures"].get("Any") or next(iter(g["Cultures"].values()))
    x = [(model(v["_f"]["Asset"][1]), float(v["_f"].get("Scale", 1)), k) for k, v in c["Assets"].items() if v["_f"].get("Asset")]
    if len(p) > 3:
        x = [v for v in x if v[2] == p[3]] or [v for v in x if v[0] and v[0].lower() == p[3].lower()]
    return [(a, s) for a, s, _ in x if a], (c["_f"].get("Tint") or ("", ""))[1]


def variations(member, culture="Any"):
    c = M[member]["Cultures"]
    return (c.get(culture) or c.get("Any") or next(iter(c.values())))["Variations"]


def plan(member, var=None, culture="Any", seed=0, pick=None):
    """which models make up a unit member: {"scale", "assets": [(label, model, point, tint name, scale)], "riders": [(point, variation)]}"""
    v = variations(member, culture)
    var = var or next(k for k, q in v.items() if str(q["_f"].get("IsAttachment")).lower() != "true")
    rng = random.Random("%s %s %s" % (member, var, seed))
    out = dict(name=member + "_" + var, scale=float(v[var]["_f"].get("Scale", 1)), assets=[], riders=[])
    for label, z in v[var]["Attachments"].items():
        bins = [b for b in z["Bins"] if not b.startswith("Status_FX")]
        if not bins:
            continue
        b = rng.choice(bins)
        pt, tint = z["_f"]["Point"], z["_f"]["Tint"][1]
        if b.startswith("V:"):
            out["riders"].append((pt, b[2:]))
            continue
        a, bt = assets(b, culture)
        if a:
            m, s = (pick or {}).get(label) or rng.choice(a)
            out["assets"].append((label, m, pt, tint or bt, s))
    return out


def tint(name, civ, rng):
    if name == "USE_CIV_COLOR" and civ:
        h = civ.lstrip("#")
        c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        c = [v["_f"]["Color"] for v in T.get(name, {}).get("Colors", {}).values()]
        if not c:
            return None
        c = rng.choice(c)
        if "SkinColor" in name and "Caucasian" not in name:     # the skin textures are reddish; dark tints would turn them brick red
            m = .3 * c[0] + .59 * c[1] + .11 * c[2]
            c = [x + (m - x) * .42 for x in c]
    return tuple((x / 255 / 12.92 if x <= 10 else ((x / 255 + .055) / 1.055) ** 2.4) for x in c)


class Actor:
    def __init__(self, member, var=None, culture="Any", seed=0, civ=None, pick=None, at=None, turn=0):
        import bpy, civrig
        from kit.figure import rig
        p = plan(member, var, culture, seed, pick)
        rng = random.Random(str(seed) + p["name"])
        self.name, self.scale, self.objects, self.riders, self.show, self.parts, self.moves, self.on_spot, self.rig_name = p["name"], p["scale"], {}, [], {}, {}, {}, False, member
        roots = [a for a in p["assets"] if a[2] in ("Root", "")]
        main = max(roots, key=lambda a: (len(set(INDEX[a[1]]["anims"])), a[0] in ("Armor", "Body")))
        r = rig(main[1])
        self.sk, self.names, self.points, self.anims = r["skeletons"][0], r["skeletons"][0]["names"], dict(r["points"]), list(r["anims"])
        pts = {k: (self.names[b], o) for k, (b, o) in self.points.items()}
        for a in roots:
            q = rig(a[1])
            for k, (b, o) in q["points"].items():
                if q["skeletons"][0]["names"][b] in self.names:
                    pts.setdefault(k, (q["skeletons"][0]["names"][b], o))
        self.arm = civrig.armature(self.name, self.sk)
        self.arm.hide_render = True
        for label, m, pt, tn, s in p["assets"]:
            u = extract.unit(m)
            col = tint(tn, civ, rng)
            for i, me in enumerate(u["meshes"]):
                mt = civrig.game_material("%s_%s_%d" % (self.name, label, i), u["materials"][min(me["material"], len(u["materials"]) - 1)], col)
                if pt in ("Root", ""):
                    ob = civrig.game_mesh(u, i, self.arm, mt)
                else:
                    if pt not in pts:
                        continue
                    ob = civrig.game_mesh(u, i, None, mt)
                    civrig.ride(ob, self.arm, pts[pt][0], pts[pt][1], s)
                self.objects["%s%d" % (label, i)] = ob
        for pt, v in p["riders"]:
            if pt in pts:
                k = Actor(member, v, culture, seed + 1, civ)
                civrig.ride(k.arm, self.arm, pts[pt][0], pts[pt][1], k.scale)
                k.point = pt
                self.riders.append(k)
        if at is not None:
            self.arm.location = at
        self.arm.rotation_euler[2] = np.radians(turn)

    def play(self, anim, start=0, name=None):
        """as Figure.play: a game animation or one of the own moves (idle run attack death)"""
        import civrig
        anim = self.moves.get(anim, anim).lstrip("!")
        act, n = civrig.action(self.arm, anim, name, start, not (self.on_spot or "RiderAttach" in self.points))
        for fc in [] if "Death" in anim else act.layers[0].strips[0].channelbag(act.slots[0]).fcurves:
            if len(fc.keyframe_points) > 1:
                fc.modifiers.new("CYCLES")
        return act, n


def cast(member, **k):
    return Actor(member, **k)


def textures(member, culture="Any"):
    import tex
    n = 0
    for v in variations(member, culture):
        for label, z in variations(member, culture)[v]["Attachments"].items():
            for b in z["Bins"]:
                if b.startswith(("V:", "Status_FX")):
                    continue
                for m, _ in assets(b, culture)[0]:
                    for md in INDEX[m]["mats"]:
                        for k, t in md.items():
                            if t and k in ("DiffuseTint", "Roughness", "LeanMap0", "Metalness", "Opacity", "AOMap"):
                                try:
                                    tex.save(t, INDEX[m]["path"])
                                    n += 1
                                except Exception as e:
                                    print(member, m, t, repr(e))
    print(member, n, "textures")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        textures(n)
