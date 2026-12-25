"""bare men for kit/flesh.py: python look.py samples/flesh.py --views hero --arg who=zulu,maori (names below; who=all: the whole row)"""
import time
from kit.soldier import *
from kit import flesh

# name: how he fights, people, body, person, options of flesh.undress, waist cloth, weapon
MEN_ = dict(
    zulu=("spear_shield", "zulu", "strong", dict(variant=1, age=28), dict(sweat=.45, dust=.5), ("cotton #6a4a30", "thigh"), "iklwa"),
    maori=("two_hand", "maori", "strong", dict(variant=2, age=34, hair="putiki"), dict(tattoo="puhoro;koru", sweat=.3), ("cotton #8a7450", "seat"), "taiaha"),
    lakota=("sword", "sioux", "wiry", dict(variant=1, age=27, hair="braids"), dict(paint="hail;lightning side=1;war #1c1816 style=eyes"), ("suede #b08a58", "thigh"), "tomahawk"),
    luba=("spear", "lunda-kongo", "average", dict(variant=2, age=32), dict(paint="baluba", tattoo="scarification"), ("cotton #7a3b24", "thigh"), "assegai"),
    java=("spear", "javanese-malay", "lean", dict(variant=1, age=30), dict(paint="boreh"), ("cotton #4a3424", "calf"), "tombak"),
    sapper=("knife", "vietnamese", "wiry", dict(variant=2, age=23), dict(paint="mud", sweat=.5), ("cotton #2b2a26", "thigh"), "machete"),
    gunner=("fists", "english", "average", dict(variant=3, age=36, beard="moustache"), dict(tan="shirt", tattoo="sailor", sweat=.7, scars=3, paint="soot"), None, None),
    elder=("staff", "rajput", "old", dict(variant=1, age=68, beard="long"), dict(paint="ash on=chest+arms+face amount=.5", dust=.4), ("cotton #d8b26a", "knee"), "staff"),
    wife=("fists", "javanese-malay", "woman", dict(variant=3, age=28, female=True), dict(), "wrap", None),
)


def man(key, y=0.0, rig=None):
    fights, who, shape, person, opt, cloth, arm = MEN_[key]
    s = Soldier(key, fights, who, build=shape, at=(0, y, 0), **person)
    if cloth == "wrap":
        s.skirt("kemben", "cotton #6d3a26", waist="chest", hem="thigh", ease={"chest": .2, "waist": 1, "hip": 1.5}, flare=2, full=(1.0, 1.02))
        s.skirt("sarong", "cotton #3f3a4a", waist="waist", hem="shin", ease=2, flare=4, full=(1.02, 1.06))
    elif cloth is None:
        s.legs("trousers", "canvas #6b6f62 dirt=.4", length=1, ease={0: 4, .5: 5, 1: 5})
        s.belt("waist", 5, "leather #3a2618")
    else:
        s.skirt("loincloth", cloth[0], waist="hip", hem=cloth[1], ease=1.5, flare=6, full=(1.02, 1.08))
        s.belt("hip", 3, "leather #4a2f1c")
    flesh.undress(s, **opt)
    s.shoes("bare")
    if arm:
        try:
            s.weapon(arm)
        except KeyError as x:
            print("no weapon", x)
    return s.done("dry", anim="ready")


def build(who="zulu", **kw):
    names = list(MEN_) if who == "all" else who.split(",")
    out = []
    for i, k in enumerate(names):
        t = time.time()
        out.append(man(k, -i * float(kw.get("gap", 6.5))))
        print("%s: %.1f s, %d triangles, bare skin %d" % (k, time.time() - t, sum(len(p.lv) - 2 * (len(p.fs) - 1) for p in out[-1].parts.values()), len(out[-1].parts["skin"].fs) - 1))
    return out
