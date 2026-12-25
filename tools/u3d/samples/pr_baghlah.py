"""ZANZIBAR_PR War Baghlah of the Sultan of Oman and Zanzibar, 1650-1880: long raked stem, high carved transom with quarter galleries, two settee sails on yards as long as the hull, plain red flag"""
from kit.boats import *

L = 41.0                                                        # stern to the end of the bowsprit
CREW = [(-14.6, .6, 4.75, 0, "nakhoda at the tiller, both hands"), (-11.5, -2.2, 4.1, 0, "officer with a curved dagger and a telescope"), (-9.0, 2.4, 3.75, 90, "matchlock man at the rail"), (-9.0, -2.4, 3.75, -90, "matchlock man at the rail"),
        (4.7, 2.0, 1.55, 90, "gunner with linstock"), (4.7, -2.0, 1.55, -90, "gunner with linstock"), (-1.5, .8, 1.5, 180, "sailor hauling"), (-2.4, .8, 1.5, 180, "sailor hauling"), (9.5, 0, 2.2, 0, "sailor at the anchor"), (13.0, .3, 3.1, 0, "lookout")]


def build():
    V = Vessel("War Baghlah", "PrivateerA", L, x=2.8)
    teak, carved, dk = "wood #3f2a1b", "wood #87623a wear=.5", planks("#8a7759", wide=.2, wet=0)
    h = Hull(stern=[(-12.8, -2.3), (-13.7, 0), (-14.8, 2.6), (-16.4, 5.9)], stem=[(6.5, -2.2), (10.2, -.75), (13.8, 1.5), (17.0, 4.3)],
             sheer=[(-16.4, 5.9), (-12.5, 4.95), (-7.2, 3.95), (-1, 2.95), (5, 2.75), (11, 3.3), (17.0, 4.3)], keel=[(-12.8, -2.3), (0, -2.35), (6.5, -2.2)],
             beam=[(-16.4, 2.75), (-13, 3.6), (-6, 4.35), (0, 4.5), (6, 3.95), (11, 2.55), (15, .95), (17.0, .16)], full=[(-16, 1.75), (-9, 2.1), (0, 2.5), (8, 1.75), (17, 1.3)], floor=[(-13, .05), (0, .2), (10, .05)], rise=.35, tumble=[(-16, .10), (-4, .05), (8, 0)], thick=.13)
    band_ = lambda P: .27 - np.abs(P[:, 2] - .62 - np.maximum(P[:, 0] - 6, 0) * .10)
    low = lambda P: .35 - P[:, 2] + np.maximum(P[:, 0] - 6, 0) * .10
    zones = (low, band_)
    m = planks("#33241a", zones=(("#6b3a2a", .8), ("#b3ab98", 1)), wide=.26, vary=.35, wear=.5, streak=.5)
    inn = planks("#6a5036", wet=0)
    px = (8.2, 5.0, 1.8, -1.4, -4.6, -7.8)
    V.add([h.shell(24, m, inn, 60, [(x, 2.1 + .0 * abs(x), .7, .62) for x in px], zones=zones), h.end("stern", 16, m, inn, zones=zones)])
    V.add([h.port(i, .11, .05, teak, "wood #5b2119") for i in range(6)] + [h.rail(.26, .11, teak), h.strip(-15.6, 15.5, "-.5", .12, .14, carved), h.strip(-15.4, 15, "-1.45", .17, .24, teak), h.strip(-14.8, 14.0, "-2.05", .14, .18, teak),
           h.post("stem", .3, .55, teak, [(17.8, 5.15), (18.0, 5.9), (17.55, 6.5)], taper=np.linspace(1, .75, 52)), h.post("stern", .3, .4, teak), h.keel(.3, .45, teak)], "timbers")
    V.add([h.lay(relief(rosette(.2, 7), .05, carved, "ridge"), x, "-.98") for x in np.arange(-5.8, 10.8, 1.6)], "carving")
    # decks
    V.add([h.deck([(-16.2, 5.0), (-7, 3.55)], -16.2, -6.6, mt=dk), h.deck([(-7, 1.6), (0, 1.45), (10, 1.6)], -7, 9.9, mt=dk), h.deck([(9.8, 2.25), (16, 3.5)], 9.7, 16.4, mt=dk),
           bulkhead(h, -6.65, 1.55, 3.6, 7, inn, [(1.5, .8, 6), (-1.5, .8, 6), (0, .8, 6)], frame_mt=carved), bulkhead(h, 9.75, 1.6, 2.3, 3, inn, face=-1),
           timber([(-6.6, -3.9, 3.62), (-6.6, 3.9, 3.62)], .2, .2, carved), timber([(9.7, -2.9, 2.32), (9.7, 2.9, 2.32)], .18, .18, teak), h.stanchions(np.arange(-5.8, 9.2, 1.6) , [(-7, 1.6), (0, 1.45), (10, 1.6)], mt=teak)], "deck")
    # carved stern: windows, scrolls, galleries
    y = np.linspace(-1.9, 1.9, 5)
    V.add([h.lay_end(window(.52, 1.15, "persian", carved).move(a, 0, 0), "stern", 3.05, .02) for a in y] + [h.lay_end(relief([(np.array([(a, 0), (a, 1.3)]), .13)], .09, carved), "stern", 3.0) for a in (y[1:] + y[:-1]) / 2], "carving")
    V.add([h.lay_end(relief(vine(4.7, .62, 5), .06, carved), "stern", 4.95), h.lay_end(relief(vine(3.8, .72, 4), .06, carved), "stern", 2.35), h.lay_end(relief(rosette(.42, 12), .09, carved), "stern", 2.35)], "carving")
    for z, b in ((5.4, .2), (4.5, .22), (2.86, .22), (1.85, .18)):
        w = float(h.y(h.X0((z + 2.3) / 8.2) + .02, z)) + .06
        V.add(h.lay_end(timber(np.stack([np.linspace(-w, w, 9), 0 * np.zeros(9), np.full(9, .05)], 1), .14, b, carved, up=(0, 1, 0)), "stern", z), "carving")
    V.add(gallery(h, -14.6, -10.9, 2.95, 4.35, .62, 3, inn, carved, teak), "carving")
    V.add([h.lay(relief(vine(3.6, .5, 4), .05, carved, "ridge"), -8.6, "-.98"), h.lay(relief(vine(3.4, .42, 4), .05, carved, "ridge"), 13.2, "-1.0")], "carving")
    # masts, yards, sails
    wood_ = "wood #7a6042"
    main = Mast((3.2, 0, 1.5), 17.2, (.38, .34, .2), rake=-13, mt=wood_, bands=6, band="rope", truck="dhow")
    miz = Mast((-6.2, 0, 3.6), 11.8, (.26, .23, .14), rake=-3, mt=wood_, bands=4, band="rope", truck="dhow")
    V.add([main.part, miz.part], "masts")
    c = sailcloth("#c9b795", "canvas", .75, glow=.3, stain=.55)
    a = Sail((15.2, 0, 4.4), (-3.4, 0, 4.2), (-9.6, 0, 28.4), (15.6, 0, 6.9), belly=.10, hold=("head",), foot=-.05, leech=-.035, head=.035, mast=main, off=.55, swing=17, flutes=16, nu=40, nv=30)
    b = Sail((2.6, 0, 6.3), (-11.4, 0, 6.2), (-15.9, 0, 23.0), (2.9, 0, 8.2), belly=.10, hold=("head",), foot=-.05, leech=-.035, head=.035, mast=miz, off=.4, swing=19, flutes=12, nu=34, nv=26, folds=.025)
    j = Sail((22.4, 0, 5.3), (13.6, -1.2, 5.6), tuple(main.at(16.6) + (.35, 0, 0)), tuple(main.at(16.6) + (.45, 0, .1)), belly=.09, hold=("luff",), foot=.06, leech=-.05, nu=20, nv=26, folds=.02)
    V.sail([a.cloth(c), a.sheet([(1, 0)], (-9.2, -2.2, 3.9), .03)], "stay", gain=.7, label="sail main")
    V.sail([b.cloth(c), b.sheet([(1, 0)], (-15.4, -1.8, 5.8), .025)], "rear", gain=.7, label="sail mizzen")
    V.sail([j.cloth(c), j.sheet([(1, 0)], (9.6, -2.6, 3.2), .02)], "jib", gain=.7, label="sail jib")
    V.add([a.spar("head", (.12, .24, .08), (1.4, .8), wood_, out=0, fish=.55), a.ties("head", .8), b.spar("head", (.09, .17, .06), (1.0, .6), wood_, out=0, fish=.5), b.ties("head", .75)], "yards")
    V.add([halyard(main, a, .43, (-4.6, .5, 1.7), parts=4, r=.03), halyard(miz, b, .43, (-11.6, .4, 4.3), parts=3, r=.025), line([tuple(a.last[1]), (15.9, .1, 4.6)], .03), line([tuple(b.last[1]), (3.4, .1, 1.7)], .025)], "rigging")
    V.add([main.stays(16.4, [(x, float(h.y(x, 2.9)) - .15, 3.0) for x in (4.0, 2.0, 0, -2.0, -4.0)], .026, "tackle"), miz.stays(11.2, [(x, float(h.y(x, 4.2)) - .15, 4.35 + (-7 - x) * .12) for x in (-7.2, -9.0, -10.8, -12.4)], .022, "tackle")], "rigging")
    V.add([spar([(11.8, .28, 3.3), (22.9, 0, 5.35)], (.17, .16, .08), wood_, 10, 8), lash((16.4, .1, 4.25), (1, 0, .18), .2, .4, .03), line([(22.4, 0, 5.2), (13.4, 0, .9)], .03), line([(22.6, 0, 5.45), tuple(main.at(16.5))], .022)], "rigging")
    # stern: rudder, rails, flag
    V.add(rudder([(-13.2, -2.5), (-16.0, 4.3), (-13.2, -2.5), (-15.6, -2.4), (-16.5, .8), (-15.9, 2.6), (-15.2, 2.4)], .2, teak, stock=.3), "stern")
    for s in (-1, 1):
        q = [(x, s * (float(h.y(x, float(h.zs(x)) - .05)) - .12), float(h.zs(x)) + .1) for x in (-16.2, -14, -11.5, -9, -7.0)]
        V.add(fence(q, .75, .55, "wood #4a3020", (1.0, .5), .08, "turned", carved), "stern")
        V.add(cabin(-15.9, -14.9, *sorted((s * 3.05, s * 3.95)), 5.35, 6.6, 4, planks("#5b4129", wet=0), post=teak, size=.08, th=.04), "stern")      # zuli, the sailors' privy over the side
    V.add([fence([(-16.3, -2.6, 6.0), (-16.3, 2.6, 6.0)], .75, .52, "wood #4a3020", (1.0, .5), .08, "turned", carved), spar([(-16.0, 0, 4.9), (-19.4, 0, 12.2)], (.10, .05), wood_, 9), spar([(-15.6, 0, 5.35), (-12.6, 0, 5.9)], (.08, .06), teak, 8)], "stern")
    V.flag(flag((-19.35, 0, 12.0), 4.4, 2.7, (1, -.4, 0), "cotton #74160f", wave=.07, waves=1.3, nu=30, nv=11, pole=(-3.4, 0, 7.3)))
    # guns and gear
    for s, side in ((1, "L"), (-1, "R")):
        for i, x in enumerate(px):
            V.gun(gun(2.3, .115, "iron", "truck", "wood #5a3c25"), side, i, (x, s * (float(h.y(x, 2.1)) - .85), 1.5))
    V.add([hatch(-1.6, 1.2, 2.4, 1.45, .35), hatch(6.6, 8.2, 1.8, 1.55, .3), windlass(2.6, .16, teak, .7).move(11.3, 0, 2.55), coil((-3.6, -1.6, 1.55), .42, .04), coil((12.6, -.7, 3.0), .36, .04), coil((-8.0, 1.8, 3.8), .36, .035)] + [jar(.9, .3, "clay #6d4a34").move(-5.4 + i * .66, -.35 + .1 * (i % 2), 1.58) for i in range(3)]
          + [barrel_cask(.95, .34).move(5.9, 1.1 - i * .75, 1.5) for i in range(2)] + [crate(1.0, .6, .5).rot("z", 90).move(-3.3, 2.2, 1.5)], "gear")
    for s in (-1, 1):
        V.add(anchor_iron(2.2, flukes=4).rot("y", 100).rot("z", s * 12).move(14.4, s * 1.55, 3.7), "gear")
    return V
