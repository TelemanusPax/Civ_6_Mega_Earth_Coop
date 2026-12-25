"""QING_CA Red-headed Junk (hongtou chuan), Guangdong and Fujian, 18th-19th century: bow and mast tops painted red by law, round eyes, white bottom, mat sails"""
from kit.boats import *

L = 28.0
# places for people: x, y, z of the feet (metres), heading in degrees, pose
CREW = [(-12.0, .55, 4.05, 0, "helmsman, both hands on the tiller"), (-9.6, -1.6, 3.5, 0, "captain with telescope"), (-3.9, 2.4, 1.2, 180, "sailor hauling a sheet"), (3.4, -1.6, 1.1, -90, "gunner"),
        (3.4, 1.6, 1.1, 90, "gunner"), (10.6, .9, 2.75, 0, "sailor at the windlass"), (10.6, -.9, 2.75, 0, "sailor at the windlass"), (12.6, 0, 3.1, 0, "lookout")]


def build():
    V = Vessel("Red-headed Junk", "Caravel", L)
    red, dark, brown = "#5a1c14", "#31261e", "wood #3d2c20"
    trim, green = "paint #571d15 under=wood wear=.45 dirt=.4", "paint #34503f under=wood wear=.45 dirt=.4"
    h = Hull(stern=[(-11.0, -1.1), (-11.9, .6), (-12.9, 2.8), (-13.9, 5.2)], stem=[(9.4, -1.0), (11.2, .6), (12.8, 2.6), (13.9, 4.5)],
             sheer=[(-13.9, 5.2), (-10.5, 4.05), (-6.5, 2.85), (-1.5, 2.2), (4, 2.25), (8.5, 3.0), (13.9, 4.5)], keel=[(-11.0, -1.1), (-6, -1.7), (0, -1.85), (5, -1.65), (9.4, -1.0)],
             beam=[(-13.9, 2.0), (-9, 2.95), (-3, 3.6), (3, 3.55), (8, 2.85), (11.5, 2.05), (13.9, 1.5)], full=[(-13, 1.9), (0, 3.0), (9, 2.0), (13, 1.5)], floor=[(-13, .2), (0, .42), (13, .32)], rise=.1, thick=.1)
    zones = (lambda P: .5 - P[:, 2] + .012 * P[:, 0], lambda P: P[:, 0] - (8.6 - (P[:, 2] - 1) * .5))
    m = planks(dark, zones=(("#a39b88", 1), (red, 1)), wide=.24, vary=.3, wear=.6, streak=.5)
    inn, dk = planks("#5f4a34", wet=0), planks("#7d6c54", wide=.2, wet=0)
    V.add([h.shell(22, m, inn, 56, [(3.4, 1.62, .66, .55), (-4.4, 1.75, .66, .55)], zones=zones), h.end("stern", 13, m, inn, zones=zones), h.end("stem", 12, m, inn, zones=zones), h.wings("stem", 1.2, .45, .62, 5, m, zones, cap=trim), h.wings("stern", 1.3, .55, .66, 5, m, zones, cap=trim)])
    V.add([h.rail(.26, .1, trim), h.strip(-13.6, 13.4, "-.62", .16, .2, brown), h.strip(-13.4, 9.7, "-1.15", .14, .17, brown), h.strip(-13.6, 13.4, "-.33", .05, .07, green), h.port(0, .1, .05, "wood #3a2317", "wood #5e1a12"), h.port(1, .1, .05, "wood #3a2317", "wood #5e1a12")], "timbers")
    V.add([h.deck([(-13.6, 4.15), (-9, 3.3)], -13.7, -8.9, mt=dk), h.deck([(-9.2, 1.9), (-6, 1.35), (0, 1.0), (6, 1.2), (8, 1.6)], -9.3, 7.6, mt=dk), h.deck([(7.4, 2.15), (13.6, 3.3)], 7.4, 13.7, mt=dk),
           bulkhead(h, -8.95, 1.7, 3.36, 6, planks("#6a3a22", wet=0), [(1.3, .75, 5), (-1.3, .75, 5)]), bulkhead(h, 7.45, 1.35, 2.2, 3, inn, face=-1),
           timber([(-8.85, -2.75, 3.36), (-8.85, 2.75, 3.36)], .16, .16, trim), timber([(7.4, -2.8, 2.2), (7.4, 2.8, 2.2)], .16, .14, brown)], "deck")
    V.add([h.stanchions(np.arange(-8.2, 7.2, 1.45), [(-9.2, 1.9), (-6, 1.35), (0, 1.0), (6, 1.2), (8, 1.6)], mt=brown), h.stanchions((8.6, 10.2, 11.8, 13.2), [(7.4, 2.15), (13.6, 3.3)], mt=brown)], "deck")
    # painted ornament
    V.add([h.on(oculus(.46), 11.2, 2.35, .02), h.end_picture("stern", "boats_phoenix.png", 1.7, 4.6, w=1.9), decal(h, -13.2, -8.2, "-1.05", "-.7", "boats_lotus.png")], "ornament")
    # masts and sails
    top = dict(top_mt="paint %s under=wood wear=.35" % red, top_from=.5, mt="wood #6d5a42")
    main = Mast((1.0, 0, 1.0), 22, (.36, .32, .17), rake=1, bands=5, **top)
    fore = Mast((9.4, 0, 2.4), 13.8, (.26, .23, .12), rake=-11, bands=3, **top)
    miz = Mast((-10.4, .9, 3.5), 9.7, (.16, .14, .08), rake=3, bands=2, **top)
    V.add([main.part, fore.part, miz.part], "masts")
    V.add([tabernacle(main, 2.2, .2, brown), tabernacle(fore, 1.7, .16, brown), tabernacle(miz, 1.1, .1, brown)], "masts")
    c, bat = sailcloth("#7d6343", "mat", glow=.3, piece=(1.0, 1.5)), "bamboo #5f4d2c"
    fan = [(.115, .10), (.235, .20), (.36, .31), (.49, .43), (.62, .56), (.75, .70), (.88, .85)]
    s = Sail((3.4, 0, 4.0), (-9.2, 0, 5.0), (-5.6, 0, 23.1), (2.9, 0, 14.0), belly=.05, hold=("head", "foot"), leech=.10, battens=7, panel=.12, twist=9, mast=main, swing=24, nv=32, fan=fan)
    f = Sail((11.4, 0, 4.9), (4.2, 0, 5.5), (6.3, 0, 15.6), (11.7, 0, 10.5), belly=.05, hold=("head", "foot"), leech=.10, battens=6, panel=.10, twist=8, about=(9.8, 0), mast=fore, swing=30, nv=28, nu=28, fan=fan[:3] + fan[4:])
    z = Sail((-9.2, .9, 5.7), (-14.4, .9, 6.1), (-13.2, .9, 13.0), (-9.5, .9, 9.7), belly=.05, hold=("head", "foot"), leech=.09, battens=5, panel=.08, twist=6, mast=miz, swing=20, nv=24, nu=22, fan=[(.17, .13), (.34, .27), (.51, .42), (.68, .58), (.85, .77)])
    for q, mast, bones, end, r in ((s, main, "main", (-9.3, -1.6, 4.0), .15), (f, fore, "front", (-.5, -2.6, 2.3), .11), (z, miz, "rear", (-14.9, .3, 5.6), .08)):
        k = q.nb
        t = [(1, i / (k + 1)) for i in range(1, k + 1)]
        V.sail([q.cloth(c), q.battens(.05 if r > .1 else .035, bat, both=True), q.sheet(t[:3], end), q.sheet(t[3:], np.add(end, (0, .5, .1)), gather=.7)], bones, gain=.35, label="sail " + bones)
        V.add([q.spar("head", (r * .9, r, r * .5), (.35, .25), "wood #6b4d2f", out=r), q.ties("head", .65), q.spar("foot", (r * .55, r * .75, r * .55), (.2, .3), bat, kind="bamboo", out=r * .5), q.parrels(mast), q.lifts(mast), halyard(mast, q, .42)], "rigging")
    # stern: rudder, tiller, gallery, lanterns, flags
    V.add([rudder([(-12.1, -2.3), (-13.75, 5.7), (-12.2, -2.3), (-14.2, -2.2), (-15.0, .4), (-14.7, 1.9), (-13.2, 1.7)], .18, "wood #46362a", holes=6, stock=.28, tiller=(-10.2, 0, 5.0)),
           timber([(-14.1, -1.9, 4.75), (-14.1, 1.9, 4.75)], .22, .26, trim), timber([(-14.7, -2.0, 5.1), (-14.7, 2.0, 5.1)], .16, .18, trim)], "stern")
    for y in (-1, 1):
        V.add(fence([(-13.9, y * 1.95, 5.3), (-12, y * 2.38, 4.6), (-10.4, y * 2.7, 4.15), (-9.0, y * 2.9, 3.75)], .55, .45, trim, (1.0,), style="turned", top=green), "stern")
    V.add([spar([(-14.5, 1.6, 4.6), (-15.2, 1.7, 10.2)], (.06, .03), "bamboo"), flag((-15.15, 1.7, 10.0), 2.6, 1.9, (.55, -1, 0), "cotton #6e1a14", wave=.06, taper=.9, teeth=9)], "flags")
    V.flag(flag(main.at(21.9), 6.5, .5, (1, -.3, 0), "cotton #6e1a14", wave=.07, waves=2.4, taper=.7, cut=.2, nu=40, nv=5))
    V.add([lantern(.28, .62, "paper #7d3322").move(-14.6, y, 5.35) for y in (-1.3, 1.3)], "stern")
    # bow: beam, windlass, anchors
    V.add([timber([(13.75, -2.0, 4.3), (13.75, 2.0, 4.3)], .3, .32, trim), windlass(2.6, .17, brown, .75).move(11.4, 0, 2.95), coil((12.6, .9, 3.2), .38, .04)], "bow")
    for y in (-1, 1):
        V.add(anchor_wood(3.4, "wood #3d2b1e").rot("x", 90).rot("y", 14).rot("z", 180 + y * 12).move(14.9, y * 1.15, 3.95), "bow")
    # waist: hatch, house, guns, gear
    V.add([hatch(-4.2, -1.2, 2.4, 1.1, .4, tarp="canvas #6b5f48"), cabin(-8.7, -5.7, -1.5, 1.5, 1.45, 2.85, 5, planks("#6a4a30", wet=0), dict(F=[(.35, 1.05, 0, 5)], L=[(1.0, 2.0, 2, 4)], R=[(1.0, 2.0, 2, 4)]), brown),
           hoop_roof(-9.0, -5.5, 1.75, 2.85, .75, 3)], "house")
    V.add([lattice(1.0, .55, 6, 3).move(-7.2, y * 1.5, 2.3) for y in (-1, 1)], "house")
    for y, side in ((1, "L"), (-1, "R")):
        for i, (x, zz) in enumerate(((5.6, 1.18), (-3.2, 1.2))):                # swivel guns on the rail: these are the ones that fire
            V.gun(*swivel(1.5, .055, "lantaka", .9, brown)[:1], side, i, (x, y * (float(h.y(x, 2.2)) - .2), 3.0), swivel(1.5, .055, "lantaka", .9, brown)[1])
        for x, zz in ((3.4, 1.14), (-4.4, 1.27)):
            V.add(gun(1.9, .085, "chinese", "bed", "wood #4f3322").rot("z", 90 * y).move(x, y * 2.75, zz), "guns")
    V.add([jar(.75, .27, "clay #4d3524").move(-.3 + i * .6, 2.6 - .1 * (i % 2), 1.05) for i in range(3)] + [basket(.45, .32, fill="straw #6d5a30").move(.6, -2.6, 1.05), crate(.9, .6, .5).rot("z", 12).move(5.9, -1.6, 1.2), sack(.9, .5, .3).move(5.7, 1.5, 1.2),
           sack(.9, .5, .3, seed=1).rot("z", 70).move(6.5, 1.3, 1.22), coil((2.2, -1.2, 1.12), .36, .035), coil((-4.9, .2, 1.3), .34, .035), barrel_cask(.85, .3).move(6.6, -.5, 1.25)], "gear")
    return V
