"""Contact sheet of bare feet: people of all kinds from several sides, painted soles, and bare feet in motion.
python look.py samples/feet.py --views=0:12 --size 1600x900   (--arg rows=run --views=-60:8 --frames 0,4,8,12 for a barefoot runner)"""
import numpy as np
from kit.core import *
from kit import limbs
from kit.figure import Figure

PEOPLE = [dict(), dict(age=1.0, skin="skin #8a5a3c", dirt=.8), dict(female=1.0, skin="skin #d9a988", paint=dict(color="#7a2413", on="edge"), nail="#a8352a"), dict(skin="skin #4a2c1e", dirt=.6)]
ANGLES = (-60, 0, 60, 120, 180)


def build(rows="sheet", **kw):
    if rows == "run":
        from kit.skin import Body
        f = Figure("Runner", "Redcoat_ArmorA", place=limbs.place("Redcoat_ArmorA"))
        f.add(Body(feet=False).part, "body").add(limbs.feet(rig_name="Redcoat_ArmorA"), "feet").add(limbs.hands(rig_name="Redcoat_ArmorA"), "hands")
        f.show = dict(anim="Redcoat_RunFwdA")
        return f
    F, out = limbs.Foot(), []
    for i, o in enumerate(PEOPLE):
        p = limbs.feet(F=F, side="L", **o).bend(lambda v: F.local(v) * CM)
        for j, a in enumerate(ANGLES):
            out.append(p.rot("z", a).move(0, j * 2.3 + (i % 2) * 11.8, -(i // 2) * 2.3))
    return out


SHOW = dict(ground="none")
