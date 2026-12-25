"""Bones, sizes, attachment points and animations of the game's ships, guns, tanks, planes and horses, and which bones each animation moves -> build/u3d/machines.txt. Needs the installed game and index_units.py."""
import contextlib, glob, os
import numpy as np
import extract, gr2
from civ6_blp import GAME
NAMES = "Caravel Frigate PrivateerA IroncladA Battleship DestroyerA AircraftCarrier Submarine BiplaneA FighterA Bomber HelicopterA TANKA FieldCannon_A BombardCannon ArtilleryA Trader_CamelA Horse_Medium_BodyA Cavalry_HorseArmor_A".split()


def anim(name):
    for d in [GAME + r"\Base\Platforms\Windows\BLPs\SHARED_DATA"] + glob.glob(GAME + r"\DLC\*\Platforms\Windows\BLPs\SHARED_DATA"):
        p = os.path.join(d, "ANIMATION_" + name)
        if os.path.exists(p):
            return gr2.GR2(open(p, "rb").read()).root["Animations"][0]


def moving(A):
    """bones with a real movement (more than nine key values in one of their curves)"""
    for t in A["TrackGroups"][0]["TransformTracks"]:
        cd = [t[c]["CurveData"] or {} for c in ("PositionCurve", "OrientationCurve", "ScaleShearCurve")]
        if max((len(d[k]) for d in cd for k in ("Knots", "KnotsControls", "Controls") if k in d), default=0) > 9:
            yield t["Name"]


def show(n):
    u = extract.unit(n)
    s, co = u["skeletons"][0], np.concatenate([m["co"] for m in u["meshes"]])
    print("=====", n, "size", co.min(0).round(1), co.max(0).round(1), "tris", sum(len(m["tri"]) for m in u["meshes"]), "mats", len(u["materials"]))
    for i, b in enumerate(s["names"]):
        w, p = s["world"][i], s["parent"][i]
        print("  ", i, b, "<-", s["names"][p] if p >= 0 else "-", w[:3, 3].round(2), "x", w[:3, 0].round(2), "z", w[:3, 2].round(2))
    print("   points", {k: (s["names"][v[0]], (s["world"][v[0]] @ v[1])[:3, 3].round(1).tolist()) for k, v in u["points"].items()})
    for a in sorted(set(u["anims"])):
        try:
            A = anim(a)
        except Exception as e:
            print("   anim", a, repr(e))
            continue
        m = list(moving(A)) if A else []
        print("   anim", a, "%.2f s, moves %d %s" % (A["Duration"], len(m), m[:14]) if A else "missing")


if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=200)
    f = os.path.join(extract.OUT, "..", "machines.txt")
    with open(f, "w", encoding="utf8") as h, contextlib.redirect_stdout(h):
        for n in NAMES:
            show(n)
    print(os.path.normpath(f))
