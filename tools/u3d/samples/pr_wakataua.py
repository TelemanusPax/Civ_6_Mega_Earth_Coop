"""MAORI_PR Waka Taua, the war canoe: a hull of one totara log with lashed washstrakes, pierced prow (tauihu) and tall sternpost (taurapa), red ochre, white feathers on every lashing"""
from kit.boats import *

L = 27.0
XS = np.arange(-8.6, 8.1, .86)                                  # stations of the paddlers
H = Hull(stern=[(-11.1, -.32), (-11.75, .2), (-12.3, 1.08)], stem=[(10.0, -.34), (10.8, .15), (11.5, 1.05)], sheer=[(-12.3, 1.08), (-8, .84), (0, .74), (7, .82), (11.5, 1.05)], keel=[(-11.1, -.32), (-6, -.5), (0, -.55), (6, -.5), (10.0, -.34)],
         beam=[(-12.3, .04), (-12.0, .26), (-11.2, .43), (-9, .68), (-3, .92), (3, .92), (8, .72), (10.4, .46), (11.2, .27), (11.5, .04)], full=[(-11, 1.7), (0, 2.3), (11, 1.6)], thick=.07)
CREW = [(-10.3, .28, .55, 0, "steersman with the long steering paddle, both hands"), (.4, 0, .78, 0, "chief standing on the thwart with a taiaha, calling the stroke")] + crew_row(H, XS - .12, "kneeling paddler, inner hand on top of the paddle, outer hand above the side", drop=.72)


def build():
    V = Vessel("Waka Taua", "PrivateerA", L, x=-.4)
    ochre, dark, black, h = "#532318", "#3a170f", "#15100e", H
    log, inn = adzed(ochre, .55, .15), adzed("#5a3a28", 0, .13, wet=0)
    cv = carved("#5a2317", black, 3, .05)
    V.add([h.log(log, 0, .70, 12, 80, inner=inn, rough=.008), h.log(adzed(dark, .5, .12, seed=2), .68, 1.0, 6, 80, .045, inn, .03)])
    V.add([h.strip(-11.9, 11.2, "-.33", .05, .075, "wood #1d1511", n=60), h.rail(.13, .055, "wood #2a1a13", n=60)], "timbers")
    V.add([h.post("stem", .13, .2, "wood #2a1712"), h.post("stern", .13, .2, "wood #2a1712")], "timbers")
    V.add([decal(h, 5.2, 11.0, -.02, .52, "boats_puhoro.png", .012, 40, 6), decal(h, -11.4, -6.2, -.02, .50, "boats_puhoro.png", .012, 40, 6)], "timbers")
    # lashings with feathers along the seam, thwarts tied to the gunwale, floor
    lx = np.arange(-11.5, 11.0, .58)
    V.add([h.lay(join([stick([(d, -.06, .035), (d, .06, .035)], .02, .02, "rope #6a5a3e", (0, 0, 1)) for d in (-.026, .0, .026)] + [tuft(6, .17, .03, seed=i, spread=26, lift=.16).rot("z", 90).move(-.03, 0, .045)]), x, "-.33") for i, x in enumerate(lx)], "lashings")
    # carved washstrakes
    module = lambda i: relief([(spiral(0, 0, .105, 1.5, 90 + q, 1 if i % 2 else -1, .15, 24), (.03, .02)) for q in (0, 180)] + [(np.array([(s * .13, -.12), (s * .155, 0), (s * .13, .12)]), (.012, .03, .012)) for s in (-1, 1)] + [(np.array([(s * .19, -.12), (s * .215, 0), (s * .19, .12)]), (.012, .03, .012)) for s in (-1, 1)], .022, cv, "ridge")
    V.add([h.lay(module(i), x, "-.165", out=.028) for i, x in enumerate(lx[1:-1] + .29)], "washstrakes")
    V.add([h.thwart(x, drop=-.06, w=.17, h=.04, mt="wood #4a3222", over=.02) for x in XS + .36] + [band((x, s * (float(h.y(x, float(h.zs(x)))) - .02 + d), float(h.zs(x)) + .035), (0, 1, 0), .068, .024, .012, "rope #6a5a3e") for x in XS + .36 for s in (-1, 1) for d in (-.035, 0, .035)], "thwarts")
    V.add([h.deck([(-11, -.02), (0, -.12), (10, -.02)], -10.6, 9.6, .0, mt=planks("#6b563f", wide=.12, wet=0, wear=.5))], "thwarts")
    # sternpost
    A, B = [(-12.25, .75), (-12.72, 1.9), (-13.1, 3.1), (-13.25, 4.35)], [(-11.25, .85), (-11.95, 1.95), (-12.45, 3.1), (-12.78, 4.35)]
    V.add(openwork(panel(A, B, .40, .055, 1.5, 2, .085, 4), .07, cv), "carving")
    V.add([mask("maori", .42).move(-11.18, 0, 1.28)] + [tuft(8, .2, .035, seed=i).rot("x", 90).rot("z", 180).rot("y", -70).move(*p) for i, p in enumerate(np.c_[path(A, 16)[3:, 0] - .02, np.zeros(13), path(A, 16)[3:, 1]])], "carving")
    # prow: base board, pierced panel with double spirals, cross slab, head with the tongue out
    V.add(plate([(-1.0, .24), (.2, .33), (1.1, .24), (1.75, .10), (1.75, -.10), (1.1, -.24), (.2, -.33), (-1.0, -.24)], .08, "wood #45190f", plane="xy", bevel=.015).rot("y", -9).move(11.35, 0, 1.06), "carving")
    V.add(openwork(panel([(11.15, 1.10), (12.0, 1.17), (12.95, 1.36)], [(11.15, 2.12), (12.0, 2.02), (12.90, 1.74)], .47, .075, 1.6, 0, .09, 6), .09, cv), "carving")
    slab = panel([(-.44, 0), (-.50, .6), (-.36, 1.16)], [(-.02, 0), (-.02, .6), (-.02, 1.16)], .46, .07, 1.3, 0, .085, 4)
    slab += [(np.asarray(P) * (-1, 1), w) for P, w in slab]
    V.add([openwork(slab, .08, cv).rot("z", 90).move(11.10, 0, 1.03), mask("maori", .52).rot("z", 180).move(11.0, 0, 1.62), mask("maori", .50, deep=1.35).move(13.05, 0, 1.52)], "carving")
    V.add([turned(tube(path([(12.95, s * .15, 1.42), (12.4, s * .26, 1.32), (11.7, s * .33, 1.17), (11.3, s * .30, 1.12)], 12), np.linspace(.075, .05, 12), 7, cv)) for s in (-1, 1)], "carving")
    # wands with feathers at the prow, streamers from the sternpost
    for s in (-1, 1):
        P = path([(12.3, s * .08, 1.9), (13.3, s * .35, 2.9), (14.6, s * .75, 3.35), (15.7, s * 1.1, 3.1)], 24)
        V.add([turned(tube(P, np.linspace(.022, .008, 24), 5, "wood #4a3020"))] + [tuft(6, .14, .03, seed=i).rot("x", 40 * s).move(*P[i]) for i in range(4, 24, 3)], "feathers")
    V.add([feathers(path([(-13.2, 0, 4.25), (-13.75, .12, 3.2), (-14.2, .28, 1.7), (-14.9, .3, .12)], 30), .24, .05, .05, "feather #2a211c"), feathers(path([(-13.15, 0, 4.1), (-13.55, -.15, 3.0), (-13.9, -.3, 1.5), (-14.5, -.35, .1)], 30), .22, .055, .05, "feather #cfc9ba")], "feathers")
    # paddles, steering paddle, gear
    rng = np.random.default_rng(1)
    V.row(paddles(h, XS, 1.75, blade=(.72, .15), style="maori", mt="wood #6a4a30", knob=None, rng=rng, dip=.27), "SailMainLowC")
    V.add(oar(3.2, (1.15, .24), .03, "maori", "wood #6a4a30", knob=None).rot("x", 90).aim((-10.4, .55, 1.75), (-11.7, .72, -.55), (0, 1, 0)), "paddles")
    # gear between the thwarts
    V.add([basket(.32, .24, fill="clay #6d4a2c").move(-9.6, .05, -.05), basket(.3, .22, fill="straw #7a6a40").move(9.0, 0, 0), jar(.34, .17, "wood #6a4322", .3, .32).move(8.4, .12, .0), jar(.30, .15, "wood #5a3a1e", .3, .32).move(8.35, -.2, .0), coil((9.7, 0, .12), .2, .02, 4, 2),
           ball(.2, "stone #5d5850", 12, (1, .8, .7)).move(10.1, .02, .25)] + [spar([(-7.5 + .1 * i, -.12 + .06 * i, -.02 + .05 * (i % 2)), (-5.1 + .13 * i, -.2 + .08 * i, .0 + .05 * (i % 2))], (.022, .016, .035), "wood #3a2015", 6) for i in range(6)], "gear")
    return V
