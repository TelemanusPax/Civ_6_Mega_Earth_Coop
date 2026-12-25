"""Akagi in April 1942: closed hangars, funnel bent down on the starboard side, small bridge to port, long planked deck"""
from kit.flattop import *

RED = "#4d261d"
GREY = seapaint("#596164", boot=RED, below=RED, wl=(-.3, .0), rust=.4, salt=.4, plates=(6.5, 1.9))
FIT = coat("#555c5e", .5)
WOOD = deckpaint("#85765e", plank=.18, along=True, joints=12.0, stain=.95, tyres=.8, zone=(-112, 60, 9), worn="#a59a86")
STEEL = deckpaint("#5b6163", "steel", stain=.3, tyres=0)
LINO = coat("#6b4a38", .6)
LINES = [(-8.7, -95, 112, 10.5, 1.4, 1.25), (-7.2, -108, 118, 14.2, 1.5, 1.5), (-3.5, -119, 122, 15.7, 1.6, 1.8), (0, -124.5, 125, 15.3, 1.7, 2.2, 0, .5),
         (4, -127, 127.6, 14.8, 1.9, 2.8, 0, .7), (8.5, -129, 130.4, 14.6, 2.3, 3.2, .1, .8), (12, -129.5, 131.8, 14.6, 2.8, 3.4, .2, .8)]
SUN = dict(sign=INSIGNIA["japan"], stripe=(.68, .45, "#a8202a"), tips="#a8202a", spin="#8b8f8c")


def build(planes=1):
    s = Ship("Akagi", 262.0, ship=GREY, fit=FIT)
    h = Hull(LINES, [(-130, 8.0), (-104, 8.0), (86, 8.6), (89, 10.6), (132, 12.2)])
    s.add(h.part(deck=STEEL, rust=[(116, 8.5, 6, 1.1), (-40, 6, 5, 1), (30, 7, 6, 1), (70, 6, 5, 1), (-90, 6, 5, 1)]), "hull")
    s.add([h.strake([(-124, 7.0), (80, 7.4), (122, 9.6)], -124, 122, .1), h.strake(1.9, -112, 112, .16), h.scuttles(5.2, -112, 104, 3.0, skip=.2), h.scuttles(7.9, 92, 118, 2.5, skip=.2), h.marks(118), h.marks(-118)], "hull")

    # flight deck
    side = [(-123, 11.0), (-112, 14.2), (-95, 15.25), (84, 15.25), (126, 9.3)]
    d = Deck(side, None, 19.5, stern=(7, 1.4), bow=(3, .3), slope=[(-123, -2.95), (-10, 0), (126, -1.2)])
    s.add([d.part(WOOD, "fit", "dark"), girders(d, 90, 124, 4.5, 1.2), girders(d, -121, -104, 4.5, 1.2)], "deck")
    white, red = marking("#dcd8cc", .3), marking("#a5262c", .3)
    s.add([d.line((-112, 0), (125.8, 0), .9, mat=white)] + [d.line((-108, k * 9), (124, k * 8.2), .7, (2.4, 1.6), white) for k in (1, -1)] + [d.line((112, k * .5), (92, k * y), .35, mat=white) for k in (1, -1) for y in (3.2, 7.5)] +
          [d.line((-121.8 + i * 1.5, -12.0 - i * .2), (-121.8 + i * 1.5, 12 + i * .2), 1.5, mat=red if i % 2 == 0 else white) for i in range(6)] + [d.text("\u30a2", -98, 10.5, 6.5, 5.5, "fwd", 1.1, white)] +
          [lift(d, x, 0, l, w) for x, l, w in ((62, 11.8, 16), (-8, 11.8, 13), (-68, 12.8, 8.4))], "signs")
    s.add([arrestor(d, np.arange(-104, -20, 10), 11.0), barrier(d, 22, 10.5, up=False)], "gear")

    # closed hangars under it
    wall = plan(-103, 88, 14.4, aft=7, fwd=11, n=5)
    s.add([d.body(wall, 7.9), prism(plan(-104, 89, 14.75, aft=7, fwd=11), 11.2, 11.4, .04), prism(plan(-104, 89, 14.75, aft=7, fwd=11), 14.6, 14.8, .04)], "hangar")
    for k in (1, -1):
        w = [(80, k * 14.4), (-98, k * 14.4)]
        s.add([scuttles(w, 9.7, 3.0, seed=k + 1, skip=.25), scuttles(w, 12.9, 3.0, seed=k + 2, skip=.3), scuttles(w, 15.6, 3.4, seed=k + 5, skip=.4), ribs(w, 8.4, 11.2, 5.2, .12, .2, closed=False), ribs(w, 11.4, 14.6, 5.2, .12, .2, closed=False)], "hangar")
        s.add([door((x, k * 14.42, 11.45), (0, k, 0)) for x in (-90, -52, -22, 26, 50, 74)], "hangar")
        for a, b in ((-94, -62), (-48, -22), (40, 84)) if k > 0 else ((-94, -60), (-44, -24), (44, 84)):
            s.add(catwalk(d.edge(k, a, b), 1.4, 1.7, .5, 1.05, 3.4), "catwalk")
        s.add([posts([(x, k * y, h.deck(x)) for x, y in ((100, 8.5), (113, 5.6))], [(x, k * y * 1.2, d.z(x) - 1.6) for x, y in ((100, 8.5), (113, 5.6))], .38), posts([(-112, k * 9, 8)], [(-112, k * 10, d.z(-112) - 1.5)], .38), posts([(-121, k * 6, 8)], [(-120, k * 7, d.z(-120) - 1.4)], .34)], "hangar")
        s.add(bars([(95, k * 9, h.deck(95))], [(108, k * 9.6, d.z(108) - 1.4)], .25, 8, "ship"), "hangar")

    # funnels to starboard
    s.add([sidefunnel(4, 14.0, 15.2, 17, 5.0, 7.5, 5.2), sidefunnel(-15.5, 14.2, 13.4, 6.5, 3.4, 4.2, 3.6, up=True, rib=0)], "funnel")

    # bridge to port
    b = plan(-3.5, 5.0, 15.0, 19.6, aft=1.2, fwd=1.9)
    s.add([sponson(plan(-6, 8.5, 14.2, 20.6, aft=2, fwd=2.6), 19.3, .2, 6, 14.4, .7), house(b, 19.3, 22.0, port=(1.6, 1.8), doors=[(-1, 15.0)]), house(plan(-3.0, 5.0, 15.1, 19.5, aft=1.2, fwd=1.9), 22.0, 24.6, win=dict(z=1.1, sel=lambda x, y, nx, ny: x > 1), doors=[(-2, 15.1)]),
           house(plan(-2.6, 4.4, 15.4, 19.2, aft=1, fwd=1.7), 24.6, 27.0, win=dict(z=1.1, w=.7, sel=lambda x, y, nx, ny: x > 0)), balcony(plan(-4.6, 6.0, 14.2, 20.5, aft=1.6, fwd=2.6), 22.0, 1.0, brackets=b), balcony(plan(-4.4, 5.6, 14.5, 20.1, aft=1.4, fwd=2.4), 24.6, 1.0, brackets=b),
           balcony(plan(-3.8, 5.2, 14.7, 19.9, aft=1.4, fwd=2.3), 27.0, 1.0, brackets=plan(-2.6, 4.4, 15.4, 19.2, aft=1, fwd=1.7), floor=LINO)], "island")
    s.add([mantlets(o, z, closed=True) for o, z in ((plan(-4.6, 6.0, 14.2, 20.5, aft=1.6, fwd=2.6), 21.95), (plan(-4.4, 5.6, 14.5, 20.1, aft=1.4, fwd=2.4), 24.55), (plan(-3.8, 5.2, 14.7, 19.9, aft=1.4, fwd=2.3), 26.95))], "island")
    s.add([house(circle(1.6, 17.3, 1.25), 27.0, 28.6), searchlight(.5).move(3.9, 15.8, 27.0), searchlight(.5).move(3.9, 18.8, 27.0), searchlight(.7).rot("z", 180).move(-2.4, 18.6, 27.0), ladder((-3.6, 17.0, 19.4), (-3.6, 17.0, 27))], "island")
    s.add(director("fit", (2.3, 2.0, 1.7), 4.5).move(1.6, 17.3, 28.5), "antenna", "antenna", (1.6, 17.3, 28.5))
    s.add([tripod(-1.6, 17.3, 27.0, 40.5, (2.0, 1.6), .24, .12), yard(-1.6, 17.3, 34.5, 8.5, z1=27.6), yard(-1.6, 17.3, 38.0, 5, gaffs=0), balcony(circle(-1.6, 17.3, 1.1, 10), 32.4, .9), flag("ijn", 4.8, 3.2).move(-2.4, 17.3, 38)], "mast")

    # guns: 12 cm amidships, 20 cm aft, 25 mm along the deck
    for k, X in ((1, (28, 39, 50)), (-1, (26, 37, 48))):
        for x in X:
            s.add(sponson(circle(x, k * 18.0, 3.0), 12.0, .8, 3.6, 14.4, .75), "sponsons")
        s.guns("jp12cm2", [(x, k * 18.0, 12.0, k * 75, 12) for x in X])
        s.guns("jp20cm", [(x, k * 14.3, 5.6, k * a, 3) for x, a in ((-66, 80), (-78, 95), (-90, 110))])
        s.add(sponson(plan(-95, -61, k * 14.4, k * 17.3, aft=2, fwd=2), 5.4, .3, 2.2, 14.4, .95), "sponsons")
        Y = [(-116, 12.6), (-100, 16.6), (-57, 17.2), (-52.5, 17.2), (-19 if k > 0 else -52, 17.2), (14 if k > 0 else 18, 17.2), (35, 17.2), (88, 16.0)]
        for x, y in Y:
            s.add(sponson(circle(x, k * y, 1.75, 16), float(d.z(x)) - 1.7, .95, 1.8, 14.4, .7), "sponsons")
        s.guns("type96x2", [(x, k * y, float(d.z(x)) - 1.7, k * 90, 30) for i, (x, y) in enumerate(Y) if k > 0 or i not in (1, 2, 5, 6)])
        if k < 0:
            s.guns("type96x2", [(x, k * y, float(d.z(x)) - 1.7, k * 90, 30) for i, (x, y) in enumerate(Y) if i in (1, 2, 5, 6)], live=True)
        # folded wireless masts
        for x in ((-84, -34, 66) if k > 0 else (-76, -36, 72)):
            s.add([lattice((x, k * 15.6, d.z(x) - .9), (x, k * 32, d.z(x) - .2), 1.0, .35, 9, .05, "fit", 3), bars([(x - 3, k * 27, d.z(x) - .1)], [(x + 3, k * 27, d.z(x) - .1)], .06, 5), block((x - .8, k * 15 - .7, d.z(x) - 1.8), (x + .8, k * 15 + .7, d.z(x) - .4), .06, "fit")], "mast")

    # bow and stern
    s.add([crest(.8).move(*(h.ends(10.4)[1] - .15, 0, 10.4)), pair(anchor(3.6).xf(at(*h.on(119, 7.8)))), pair(chain(path([(121, 1.6, 11.85), (112, 1.8, 11.6), (104, 2.2, 11.3)], 9), .2)), pair(windlass(.8).move(103, 2.2, 11.1)), pair(bollard().move(123, 3.0, 11.8)), pair(bollard().move(108, 7.6, 11.35)),
           rail(np.concatenate([h.edge(92, 130, 3.5, .05, -.2), h.edge(130, 92, 3.5, .05, -.2, -1)])), rail(np.concatenate([h.edge(-106, -128, 3.5, .05, -.2), h.edge(-128, -106, 3.5, .05, -.2, -1)]))], "gear")
    s.add([boat(11, 3.0, 1.4, kind="launch").move(-112, y, 8.8) for y in (4.6, -4.6)] + [boat(9, 2.5, kind="cover").move(-111, 0, 8.8), boat(9, 2.5).move(-121, 0, 8.6), bars([(-128, 0, 8)], [(-131, 0, 14.5)], .07, 6)] + [block([(x, -7, 8.0) for x in (-115, -109)], [(x + .3, 7, 8.9) for x in (-115, -109)], .03)], "gear")

    # aircraft spotted for the launch
    if planes:
        z = dict(top="#a3a58e", under="#a3a58e", frame="#6d6f5c", **SUN)
        s.park("zero", [(x, y, 0) for x, y in ((-34, 0), (-44, 6.8), (-44, -6.8), (-54, 0), (-64, 7), (-64, -7))], d, **z)
        s.park("val", [(-77, 6.8, 0), (-77, -6.8, 0)], d, **{**z, "top": "#4c5a41", "under": "#a3a58e"})
        s.park("kate", [(-91, 6.2, 0), (-91, -6.2, 0), (-103, 0, 0)], d, True, **{**z, "top": "#46543c", "under": "#9b9e90"})
        s.add(crew([(x, y, float(d.z(x)) + .02) for x, y in ((-28, 4), (-30, -5), (-26, 9), (-49, 1), (-59, 2), (-38, 11), (-37, -10), (-70, 0), (-71, 1.5), (-84, .5), (10, 12), (12, 11), (30, -9), (55, 10), (-20, -11))], ("#d8d4c8", "#cfc9b4", "#4a4f58", "#d8d4c8"), 5, trousers="#cfc9b4"), "crew", soft=True)
    for k in (1, -1):
        s.add([screw(4.3, 3, left=k < 0).move(-111, k * 4.3, -5.8), screw(4.3, 3, left=k < 0).move(-98, k * 9.6, -5.6), shaft((-90, k * 4.3, -5.4), (-110, k * 4.3, -5.8), .32, .75, [(-104, k * 2, -3), (-104, k * 6, -2.6)]), shaft((-76, k * 9.4, -5.2), (-97, k * 9.6, -5.6), .32, .75, [(-91, k * 7, -3.6), (-91, k * 11, -3.2)])], "screws")
    s.add(rudder(8, 6.6).move(-117, 0, -1.4), "screws")
    return s.figure(view="14:16", count=True)
