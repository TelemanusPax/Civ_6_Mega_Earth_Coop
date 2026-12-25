"""ETHIOPIA_CA Tankwa, papyrus boat of Lake Tana, here a large one for a war party: hull of single stalks tied with bark string and drawn together to a bound neck, rolled sides, shields, spears and provisions"""
from kit.boats import *

L = 8.9
CREW = [(-2.55, 0, .33, 0, "sitting boatman with the long bamboo pole across his knees"), (-1.45, .2, .10, 0, "kneeling warrior with musket"), (.1, -.18, .10, 0, "standing spearman with shield"), (1.5, .1, .10, 0, "kneeling lookout")]


def build():
    V = Vessel("Tankwa", "Caravel", L, x=.15, ground="river")
    new = [reed(c) for c in ("#a08a5a", "#927a4a", "#ab986c", "#806b43", "#89834f", "#685432")]
    old = [reed(c, 0) for c in ("#7d6540", "#6c5534", "#8a7046", "#54412a", "#937a4c")]
    h = Hull(stern=[(-4.05, .30), (-4.15, .42)], stem=[(3.45, .52), (3.6, .66)], sheer=[(-4.15, .44), (-3, .40), (0, .385), (2.0, .42), (3.6, .66)], keel=[(-4.05, .30), (-3.2, .02), (-2, -.14), (0, -.18), (1.6, -.12), (2.6, .08), (3.45, .52)],
             beam=[(-4.15, .06), (-3.7, .24), (-2.6, .50), (-.8, .66), (.8, .64), (2.0, .48), (3.0, .22), (3.6, .075)], full=2.5, floor=.25, thick=.10)
    cord = rope_mat("#4f3d26")
    V.add([h.stalks(38, .017, colors=new, bind=.42, cord_mt=cord), h.stalks(28, .017, colors=old, bind=.42, inside=True, out=-.09, cord_mt=cord, seed=4, nt=48)])
    # rolled sides, neck and tail
    x = np.linspace(-4.0, 3.5, 40)
    P = h.S((x - h.x0) / (h.x1 - h.x0), [1.0])[:, 0] + (0, 0, .02)
    P[:, 1] = np.maximum(P[:, 1] - .05, .02)
    r = np.interp(x, (-4.0, -3, 0, 2.4, 3.5), (.03, .062, .07, .062, .035))
    V.add([bundle(P * (1, s, 1), r, 11, .015, new[0], .42, .009, seed=5 + s, bind_mt=cord, first=.42) for s in (-1, 1)], "rolls")
    neck = path([(2.95, 0, .42), (3.5, 0, .60), (3.95, 0, .80), (4.32, 0, 1.08), (4.62, 0, 1.44)], 34)
    V.add(bundle(neck, np.interp(np.linspace(0, 1, 34), (0, .3, .6, .92, 1), (.11, .10, .075, .047, .055)), 18, .013, new[1], .085, .009, seed=8, fray=.06, bind_mt=cord, first=7), "rolls")
    V.add(bundle(path([(-3.7, 0, .33), (-4.15, 0, .37), (-4.5, 0, .47), (-4.72, 0, .60)], 20), np.linspace(.10, .045, 20), 16, .013, new[3], .10, .009, seed=9, fray=.06, bind_mt=cord, first=5), "rolls")
    # floor above the water, load
    V.add([h.deck([(-4, .16), (0, .10), (3.4, .18)], -3.8, 3.1, .0, mt=reed("#4d3c26", 0)), h.litter([(-4, .17), (0, .11), (3.4, .19)], -3.7, 3.0, 110, .014, seed=2)], "floor")
    hide, brass = "leather #33231a rough=.8", "brass #7d6835 tarnish=.7 rough=.45"
    V.add([faggot(1.15, .16, 26, seed=1).move(-2.95, .0, .17), faggot(1.0, .12, 18, "wood #6b5338", seed=2).rot("z", 4).move(-2.9, .02, .45)] + [basket(.34, .24, "straw #8f6f3a", "straw #b59a55").move(2.35, .05, .15), basket(.24, .19, "straw #7a4a2a", "clay #5b3d24").move(1.95, -.22, .13), jar(.42, .19, "clay #3b2a22", .4, .5).move(1.93, .2, .12), sack(.7, .4, .26, "leather #7a5a3a", 3).move(-.75, .22, .12)], "load")
    V.add([shield(.31, "boss", hide, dome=.34, strips=brass, rim=hide).rot("x", a).rot("z", b).move(x, y, z) for x, y, z, a, b in ((.95, -.36, .52, 72, 4), (-.3, -.42, .52, 72, -3), (.85, .34, .50, -68, -5))], "load")
    V.add([spear(2.3, (.36, .08), .014).rot("y", -t).rot("z", b).move(x, y, z) for x, y, z, t, b in ((-.9, .40, .16, 8, -3), (-.8, .33, .17, 9, -5), (-1.0, .27, .16, 8.5, -2))], "load")
    V.add(join([fish(.40 + .04 * (i % 3)).rot("x", 20 * i).rot("z", 80 + 8 * i).move(1.05 + .06 * i, -.05 + .02 * i, .18 + .02 * (i % 2)) for i in range(6)]), "load")
    V.add([bamboo([(-2.45, -1.35, .60), (-2.15, 1.35, .59)], .024, .33, "bamboo #a58f55", 8, .9), coil((2.9, 0, .26), .16, .014, 4, 2, cord), line(path([(3.7, 0, .74), (3.5, .06, .60), (3.2, .05, .42), (2.95, .1, .30)], 14), .012, mt=cord)], "load")
    return V
