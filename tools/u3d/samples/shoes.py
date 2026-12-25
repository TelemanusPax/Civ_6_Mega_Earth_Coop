"""Contact sheet of all footwear and leg wear, the left foot from the outer side.
python look.py samples/shoes.py --views=0:8 --size 1600x1500   (--arg kinds="riding boot,brogan" for single ones, --arg rows=run --anim Redcoat_RunFwdA for running men)"""
import numpy as np
from kit.core import *
from kit import limbs
from kit.figure import Figure

LEGS = [("buckle shoe", dict(kind="gaiters")), ("buckle shoe", dict(kind="long gaiters")), ("brogan", dict(kind="half gaiters")), ("ankle boot", dict(kind="spats")), ("ammunition boot", dict(kind="anklets")), ("service shoe", dict(kind="canvas leggings")),
        ("ammunition boot", dict(kind="leather leggings")), ("ammunition boot", dict(kind="puttees")), ("lapti", dict(kind="leg wraps")), ("waraji", dict(kind="kyahan")), ("ankle boot", dict(kind="botas"))]
SPURS = [("riding boot", "steel"), ("hussar boot", "brass"), ("cavalier boot", dict(metal="iron", leather="leather #5a3a22 grain=.25 scale=2", guard=7.5, rowel=2.4, neck=4.5, points=8)), ("top boot", dict(metal="silver", chain=True, rowel=0, guard=2.2))]


def one(F, kind, legs=None, angle=-60, **kw):
    """a single left shoe on its own at the origin"""
    p = limbs.shoe(kind, side="L", legs=legs, F=F, **kw)
    return p.bend(lambda v: F.local(v) * CM).rot("z", angle)


def build(kinds="", rows="kinds,spurs,legs", per="12", **kw):
    if "run" in rows:
        return run()
    F, n, out = limbs.Foot(), int(per), []
    todo = [(k, None, {}) for k in (kinds.split(",") if kinds else [k for k in limbs.SHOES if k != "cossack boot"])]
    if not kinds:
        todo += [(k, None, dict(spurs=s)) for k, s in SPURS] * ("spurs" in rows) + [(k, l, {}) for k, l in LEGS] * ("legs" in rows)
    for i, (k, l, o) in enumerate(todo):
        out.append(one(F, k, l, -118 if o else -60, **o).move(0, (i % n) * 2.25, -(i // n) * 4.7))
    return out


def run(rig="Redcoat_ArmorA"):
    from kit.skin import Body
    F, out = limbs.Foot(rig), []
    for i, (k, l) in enumerate([("riding boot", None), ("buckle shoe", "gaiters"), ("ammunition boot", "puttees"), ("moccasin", None), ("mongol boot", None)]):
        f = Figure("Run%d" % i, rig, place=limbs.place(rig), at=(0, -5 * i, 0))
        f.add(Body(feet=False).part, "body").add(limbs.shoe(k, F=F, legs=l), "shoes").add(limbs.hands(rig_name=rig), "hands")
        f.show = dict(anim="Redcoat_RunFwdA")
        out.append(f)
    return out


SHOW = dict(ground="none")
