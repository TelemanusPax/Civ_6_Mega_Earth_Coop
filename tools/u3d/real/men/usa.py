"""Infantryman of the 4th US Colored Infantry in full dress, 1865. Reference: tools/units/ref/UNITED_STATES_LI.jpg (photograph) and the uniform rules of 1861:
dark-blue frock coat with sky-blue piping and nine eagle buttons, brass shoulder scales, sky-blue trousers, black belts, forage cap, rifle musket of 1861."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from patterns import *
import fit, mh, persons, trims

BLUE, SKY, PIPE = "#171c2c", "#667083", "#7f9cc0"
BELT, HEM = 103.0, 60.0
BLACK = ("leather", dict(color="#0f0d0c", polish=.65, wear=.18, dust=.05))
BRASS = ("metal", dict(kind="brass", tarnish=.25))

CROSS = (10.2, 148.5), (-18.5, 96.0), 5.4                      # crossbelt: both ends in the front view, width

def make():
    H = persons.load()
    who = H["afro"]
    m = Man(who["shape"], dict(l=fit.REST, r=fit.REST), ("usa", "stand"))
    shoes = boots(m, 13.5, heel=1.9, toe=1.1, mat=("leather", dict(color="#120e0b", polish=.40, wear=.18, dust=.10)), strap=False, crease=1.1, slack=.0)
    t = trousers(m, [solid(shoes, 1.0)], room=1.3, calf=.6, folds=2.4, stack=.13, bend=80, hem=10.0, cut=7.5, mat=("wool", dict(color=SKY, coarse=.7, fuzz=.3, dust=.2)))
    k = coat(m, [t], hem=HEM, belt=BELT, flare=.36, sleeve=.50, cuff=.60, folds=1.5, skirt=1.2, pad=.35, ease=.7, straps=[CROSS], loose=.045, name="frock coat", mat=("wool", dict(color=BLUE, coarse=.35, fuzz=.35, dust=.04)))
    c = overlap(k.piece, -1.6)
    # crossbelt from the left shoulder to the cartridge box, waist belt over it: the coat is pressed in under both
    neck = collar(m, c, height=4.3, gap=.9, mat=c.mat)            # the collar is sewn on first: it draws the coat up to the neck
    x = sash(c, *CROSS)
    strap = strip(x, 5.4, .28, BLACK, r=.09, step=.35); strap.name = "crossbelt"
    waist, g = belt(c, BELT, 4.6, .30, BLACK, stitch=None, on=[strap])
    tuck(strap, g, 4.6, above=6.0)
    press(c, [strap], thick=.28)
    b, bare = finish_coat(m, c, HEM, neck)
    trims.hidden(t.piece, c, m, HEM)
    shoes = [under(q, t.piece, 2.0) if q.name == "boots" else q for q in shoes]
    trims.clear(t.piece, trims.join([q for q in shoes if q.name in ("boots", "soles")]), .30, man=m, soft=10)      # the heel stays inside the trouser leg as he stands
    pipe = ("wool", dict(color=PIPE, coarse=.1, fuzz=.2))
    L = shoes + [hemmed(unseen(t.piece, HEM + 9), .12, 2.4, .12, 2.6, where=lambda x: x[:, 2] < 40), b]
    # collar with piping all round
    K = c.collar
    K.mat = ("wool", dict(color=BLUE, coarse=.35, fuzz=.35))
    L.append(finish(K, .30))
    u, v = K.A["uvw"][:, 0], K.A["uvw"][:, 1]
    L += edge_cord(K, np.maximum.reduce([.25 - np.abs(u), .15 - v, v - (v.max() - .22)]), .12, pipe, up=.30)
    # nine buttons down the front, pointed piping and small buttons on the cuffs
    k = along(x, (-1.5, 128))
    zs = [(0, z) for z in np.linspace(143.2, 108.6, 9)]
    L.append(buttons(c, [q for q in free(zs, x, 3.4) if np.hypot(q[0] - x["P"][k][1], q[1] - x["P"][k][2]) > 3.9], 1.0, .62, up=.20, kind=eagle(.62), mat=BRASS))
    for h in "LR":
        u, v = cuffxy(c, m, h)
        L += edge_cord(c, np.where(np.abs(v) < 30, v - 5.6 - 4.2 * np.exp(-(u / 2.6) ** 2), 9), .12, pipe, up=.20)
        for w in (1.0, 3.6):
            i = np.argsort((u - 7.4) ** 2 + (v - w) ** 2)[:10]
            L.append(place(button(.72, .42, kind=eagle(.45), mat=BRASS), c.P[i].mean(0) + unit(c.N[i].mean(0)) * .2, c.N[i].mean(0), W=c.W[i].mean(0)))
            L[-1].name = "cuff buttons"
    # brass shoulder scales
    for sg in (1, -1):
        L += scales(c, (1.2, 8.6 * sg, 160), (.4, 21.6 * sg, 160), 6.0, 7, BRASS)
    L += [strap] + waist
    L += on_curve([disc(3.1, .42, .14, BRASS, "breast plate", relief=eagle())], x, k, .30)
    P, N, W = buckle(g, 0)
    L += upon([disc(2.75, .40, .14, BRASS, "belt plate", oval=1.55, relief=letters("US"))], P, N, W, lift=.32)
    # cartridge box behind the right hip, cap box in front, bayonet scabbard on the left
    P, N, W = bearing(g, -108)
    L += upon(pouch(np.zeros(3), np.array([0, 0, 1.0]), W, 17.5, 13.5, 4.6, BLACK, flap=.72, flat=True), P + [0, 0, -7.5], N, W, lift=.35)
    L += upon([disc(2.4, .35, .12, BRASS, "box plate", oval=1.5, relief=letters("US"))], P + [0, 0, -8.2], N, W, lift=5.3)
    P, N, W = bearing(g, -46)
    L += upon(pouch(np.zeros(3), np.array([0, 0, 1.0]), W, 7.6, 7.0, 3.2, BLACK, flap=.6, flat=True), P, N, W, lift=.32)
    P, N, W = bearing(g, 104)
    D = np.array([-.24, .08, -1])
    L += frog(P, D, N, W, 5.4, 10.0, BLACK, BRASS)
    L += scabbard(P + N * 1.35 - unit(D) * -1.0, D, N, W, 47, 3.0, 1.5, BLACK, "brass", 5.0, 0.0, taper=.45, name="bayonet scabbard")
    look = json.loads(json.dumps(who["look"]))
    look["brown"] = .8
    skin = dict(tone=look["tone"], blood=look["blood"])
    return tailor.dump("usa", m, L, look, dict(covers=cover(bare), bare=dict(L=dict(skin=skin), R=dict(skin=skin)),
                                              hats=[dict(kit="hats", name="forage cap us", opts=dict(wear=.12, color="#141926", pipes=[(1, "#141926"), (3, "#141926")]))], gun=dict(name="springfield 1861", bayonet=False, sling=False)))


if __name__ == "__main__":
    import time
    t = time.time()
    print(make(), "%.1f s" % (time.time() - t))
