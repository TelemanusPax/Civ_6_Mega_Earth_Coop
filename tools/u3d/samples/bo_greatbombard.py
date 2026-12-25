"""OTTOMANS_BO: the Great Bombard cast by Munir Ali in 1464, two screwed halves, 17 tonnes, on a siege bed."""
from kit.gun import *


def build():
    end = [("disc", 9), ("posts", 13), ("flange", 8), ("ring", 3), ("band", 25), ("ring", 4)]
    chamber = end + [("smooth", 28), ("ring", 4), ("smooth", 28), ("ring", 4), ("band", 25), ("step", 8), ("flange", 8), ("posts", 13), ("flange", 9)]
    front = end + [("smooth", 52), ("ring", 4), ("smooth", 52), ("ring", 4), ("smooth", 40), ("ring", 4), ("band", 25), ("step", 8), ("flange", 8), ("posts", 13), ("flange", 12)]
    k = 1.045
    front = [(a, w, {"ring": 1.07, "step": 1.09, "posts": .93}.get(a, 1.18 if a in ("disc", "flange") else 1.0) * k) for a, w in front]
    b = stacked(chamber + front, 44, 63.5, bronze("#8f6b3f", patina=.7, polish=.4, rough=.5, tarnish=.9), 16, 56, chamber=(24, 150), depth=.61)
    for x0, x1, r in b.zones["band"]:
        b.band(trefoil(), (x0 + x1) / 2, 16, 19, 1.5)
    for i, t in enumerate(("نصر من الله السلطان محمد خان", "بن مراد عمل منير علي", "في شهر رجب سنة ٨٦٨")):
        b.face(arabic(t), 37, 120 * i, 9.5, .7)
    C = bed(b, length=450, width=128, beam_=(28, 36), back=92, axis=118, elev=3, ball_=62)
    return bombard("GreatBombard", b, C, mud=.45, earth="#75644a", shift=70)
