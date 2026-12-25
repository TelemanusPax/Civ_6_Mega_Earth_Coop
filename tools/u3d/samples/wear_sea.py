"""Clothes of Vietnam, Java and Aotearoa on finished men: python look.py samples/wear_sea.py --arg what=wirabraja (names: MEN; several with commas; default: a row of men; what=vietnam java maori all)"""
from kit.core import *
from kit.figure import Figure
from kit.garment import Outfit
from kit.skin import Body
from kit import limbs
from kit.wear_sea import *
V, J, M = "skin #b98d62", "skin #96683f", "skin #8f6342"
# name: (skin, body, set, options, shoes)
MEN = {
    "linh tap": (V, "lean", "linh tap", {}, None), "hoa mai": (V, "lean", "hoa mai", {}, None), "montagnard": (V, "lean", "montagnard", {}, None), "can vuong": (V, "lean", "can vuong", {}, None),
    "du kich": (V, "lean", "du kich", {}, "tyre sandal"), "tay son": (V, "lean", "tay son", {}, None), "giao": (V, "lean", "giao spearman", {}, None),
    "wirabraja": (J, "lean", "wirabraja", {}, "buckle shoe"), "istinggar": (J, "lean", "istinggar", {}, None), "laskar": (J, "lean", "laskar", {}, None), "regent": (J, "lean", "regent", {}, None),
    "desa guard": (J, "lean", "desa guard", {}, None), "dhaeng": (J, "lean", "dhaeng", {}, "buckle shoe"),
    "tutei": (M, "strong", "tutei", {}, None), "nga puhi": (M, "strong", "nga puhi", {}, None), "kingitanga": (M, "strong", "kingitanga", {}, None), "pa defender": (M, "strong", "pa defender", {}, None), "te kooti rider": (M, "strong", "te kooti rider", {}, None)}
GROUPS = dict(vietnam="hoa mai,giao,tay son,montagnard,linh tap,can vuong,du kich", java="istinggar,wirabraja,dhaeng,laskar,regent,desa guard", maori="tutei,nga puhi,pa defender,kingitanga,te kooti rider",
              row="hoa mai,montagnard,can vuong,wirabraja,laskar,tutei,kingitanga")
GROUPS["all"] = ",".join(MEN)


def man(name, at=None, rig="Musketman_ArmorA"):
    skin, build_, set_, kw, shoes = MEN[name]
    f = Figure(name, rig, place=limbs.place(), at=at)
    o = Outfit(Body(build_, feet=False))
    o.b.part.mats = [skin]
    wear(o, set_, **kw)
    o.dress(f)
    f.add(limbs.hands(skin), "hands")
    f.add(limbs.shoe(shoes) if shoes else limbs.feet(skin), "feet")
    if set_ in ("tutei", "nga puhi", "pa defender"):
        f.add(headband(feathers=2 if set_ == "tutei" else 0), "headband")
    return f


def build(what="row", gap=6.2):
    n = GROUPS.get(what, what).split(",")
    return [man(x, (0, -i * float(gap), 0) if len(n) > 1 else None) for i, x in enumerate(n)]


SHOW = dict(ground="none")
