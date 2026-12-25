"""Soldier of the Ottoman New Order troops, about 1800. Reference: tools/units/ref/OTTOMANS_LI.jpg (coloured engraving):
tall red cap with a tail, red jacket that crosses over with a blue neckband, white belts with a brass plate, wide blue breeches gathered below the knee, tight blue lower legs, bare ankles, red slippers,
flintlock with a curved bayonet, curved sword."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from patterns import *
import fit, mh, persons

RED, BLUE, DARK = "#680f12", "#26344c", "#1b1a1c"
BELT, HEM = 108.0, 90.0
WHITE = ("leather", dict(color="#cbc3b0", polish=.25, wear=.12, dust=.12, grain=.5))
BRASS = ("metal", dict(kind="brass", tarnish=.3))

CROSS = (10.4, 148.5), (-17.0, 98.5), 6.0                      # crossbelt: both ends in the front view, width

def make():
    H = persons.load()
    who = H["turk"]
    m = Man(who["shape"], dict(l=fit.REST, r=fit.REST), ("ottoman", "stand"))
    blue = ("wool", dict(color=BLUE, coarse=.5, fuzz=.3, dust=.12))
    black = ("wool", dict(color=DARK, coarse=.1, fuzz=.2))
    if "shoes" in sys.argv:                                     # the shoes alone, in clay
        import relief
        L, _ = slippers(m, sole=.45, welt=.16)
        return relief.shots(L, "-28:16:26:14,16,4/80:6:36:6,16,4/-10:85:36:6,16,4/-60:30:20:18,18,4", os.path.join(mh.OUT, "look", "shoes.png"))
    shoes, feet = slippers(m, sole=.45, welt=.16, mat=("leather", dict(color="#6e1210", polish=.38, wear=.22, dust=.07)), sole_mat=("leather", dict(color="#3d2817", polish=.2, dust=.3, wear=.5)))
    l = leggings(m, mat=blue, low=14.5, gap=.16, wrinkle=.03)
    t = breeches(m, [l], mat=blue)
    k = coat(m, [t], hem=HEM, belt=BELT, pad=.25, sleeve=.45, cuff=.45, folds=1.2, skirt=.6, ease=.5, flare=.25, gather=.7, straps=[CROSS], name="jacket", mat=("wool", dict(color=RED, coarse=.35, fuzz=.35, dust=.05)))
    line = lambda z: np.interp(z, [88, 108, 140, 150], [12.5, 11.0, .4, -.6])                            # his right side crosses over the left one
    c = overlap(k.piece, line, side=-1, thick=.16)
    neck = vneck(m, c.A["x0"], deep=141.8, slope=.62, x0=.6, round_=7.4, back=148.8)
    # crossbelt to the cartridge pouch, wide waist belt over it: the jacket is pressed in under both
    q = sash(c, *CROSS)
    strap = strip(q, 6.0, .30, WHITE, r=.10, step=.35); strap.name = "crossbelt"
    waist, g = belt(c, BELT, 6.6, .32, WHITE, stitch="#a89c80", on=[strap])
    tuck(strap, g, 6.6, above=8.0)
    press(c, [strap])
    b, bare = finish_coat(m, c, HEM, open_=neck, wrist=-3.4)
    L = shoes + [l.piece.layer(-.02, .10, r=.05, lining=1.0), unseen(t.piece, HEM + 7.5).layer(-.02, .12, r=.06), b]
    # black bands round the ankles
    for h in (16.4, 18.6):
        L.append(panel(l.piece, np.abs(l.piece.A["x0"][:, 2] - h) - .42, .13, .23, black, flat=3, name="band"))
    # blue neckband and cuffs with black edges
    L.append(panel(c, np.maximum(neck, -2.4 - neck), .14, .30, blue, name="neckband"))
    L += edge_cord(c, neck + 2.4, .15, black, up=.24) + edge_cord(c, neck + .05, .25, black, up=.14)
    for s in "LR":
        u, v = cuffxy(c, m, s)
        on = np.abs(v) < 30
        L.append(panel(c, np.where(on, np.maximum(v + .4, -3.65 - v), 9), .12, .28, blue, name="cuff"))
        L += edge_cord(c, np.where(on, v + .4, 9), .10, black, up=.24)
    # the crossing edge is braided
    q = c.cut(np.maximum.reduce([HEM + .1 - c.A["x0"][:, 2], neck + 2.3, .5 - c.A["x0"][:, 0], c.A["arm"] - .5]))
    x = q.A["x0"]
    L += edge_cord(q, x[:, 1] - line(x[:, 2]), .13, black, up=.24)
    L += [strap] + waist
    P, N, W = bearing(g, 8)
    L += upon([tablet(7.4, 6.4, hole=(1.3, 0, 1.15))], P, N, W, lift=.36)
    P, N, W = bearing(g, -93)                                    # it hangs at the lowest place of the crossbelt and covers its end
    L += upon(pouch(np.zeros(3), np.array([0, 0, 1.0]), W, 18.0, 12.0, 4.6, ("leather", dict(color="#17120f", polish=.55, wear=.25)), flap=.85, flat=True), P + [0, 0, -9.5], N, W, lift=.4)
    P, N, W = bearing(g, 92)
    sword = sheathed("kilij", P + [1.0, 0, -3.5], N, (-.62, .16, -.78), out=2.2, metal="brass wear=.3")
    look = json.loads(json.dumps(who["look"]))
    skin = dict(tone=look["tone"], blood=look["blood"])
    return tailor.dump("ottoman", m, L, look, dict(covers=cover(bare), bare=dict(L=dict(skin=skin), R=dict(skin=skin), footL=dict(skin=skin, shoe=feet["L"]), footR=dict(skin=skin, shoe=feet["R"])), props=[sword],
                                                  hats=[dict(kit="headgear", name="barata", opts=dict(color="felt #6c1115"))], gun=dict(name="charleville", bayonet="yataghan", sling=False, wood="walnut #3a2114 gloss=.3 wear=.4")))


if __name__ == "__main__":
    import time
    t = time.time()
    print(make(), "%.1f s" % (time.time() - t))
