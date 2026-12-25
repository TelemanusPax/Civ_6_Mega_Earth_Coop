"""USS Enterprise CV-6 in September 1945: open hangar, planked deck, dark navy blue all over"""
from kit.flattop import *

NAVY = seapaint("#4a5a70", boot="#15171a", below="#5a2a24", wl=(-1.0, .9), rust=.35, salt=.35, plates=(7.5, 2.2))
FIT = coat("#46566b", .5)
ROLL = curtain("#4a596e")
DECKS = deckpaint("#465463", "steel", stain=.3, tyres=0)
PLANK = deckpaint("#4c5a68", plank=.16, strips=1.22, worn="#8a7f6d", stain=.55, tyres=.6, zone=(-105, 10, 8))
LINES = [  # z, stern, bow, half breadth, fullness bow, stern, roundness bow, stern
    (-7.9, -84, 109, 8.6, 1.35, 1.2), (-6.6, -96, 113, 12.6, 1.45, 1.4), (-3.0, -111, 115.6, 13.8, 1.55, 1.7), (0.0, -117.3, 117.0, 13.6, 1.7, 2.1, 0, .4),
    (4.0, -120.3, 118.6, 13.1, 2.0, 2.8, 0, .7), (8.3, -122.3, 120.7, 13.0, 2.7, 3.4, .1, .9), (12.5, -123.3, 123.0, 13.0, 3.5, 3.6, .3, 1)]
BLUE = dict(top="#1d2c44", sign=INSIGNIA["us1945"], tips="#c8a63a", frame="#1d2c44")


def build(planes=1):
    s = Ship("USS Enterprise CV-6", 250.0, ship=NAVY, fit=FIT)
    h = Hull(LINES, [(-124, 8.3), (71, 8.3), (74, 11.2), (124, 12.3)])
    s.add(h.part(deck=DECKS, rust=[(108, 9.5, 7, 1.2), (-60, 6, 5, 1), (20, 5, 5, .8), (60, 6, 5, 1.2)]), "hull")

    s.add([h.strake([(-118, 7.2), (70, 7.2), (116, 9.6)], -118, 116, .09), h.strake(4.4, -100, 92, .07), h.scuttles(6.0, -108, -70, 2.6, skip=.25), h.scuttles(6.2, 76, 104, 2.6, skip=.3), h.marks(111), h.marks(-108)], "hull")

    # flight deck with everything on it
    d = Deck([(-121, 11.5), (-113, 13.1), (86, 13.1), (122.5, 10.8)], [(-121, 11.5), (-113, 13.1), (-31, 13.1), (-28, 15.6), (31, 15.6), (34, 13.1), (86, 13.1), (122.5, 10.8)], 16.9, stern=(6, 1.0), bow=(4, .6))
    s.add([d.part(PLANK, "fit", "dark"), girders(d, 76, 119, 5.5, 1.0), girders(d, -119, -94, 5.5, 1.0)], "deck")
    white = marking("#c9c8c0", .45)
    s.add([d.text("6", 108, 0, 15, 9.5, "aft", 2.6, marking("#0c1016", .15)), d.text("6", -106, 0, 15, 9.5, "fwd", 2.6, marking("#0c1016", .15)), d.line((-116, 0), (96, 0), .35, (4, 4), white),
           d.line((-116, 8.8), (90, 8.8), .3, (4, 4), white), d.line((-116, -8.8), (90, -8.8), .3, (4, 4), white)] + [lift(d, x, 0, 14.6, 13.4) for x in (73, 4, -52)], "signs")
    s.add([arrestor(d, np.arange(-108, -44, 7.5), 10.5), barrier(d, -26, 10.5, up=False), barrier(d, -18, 10.5, up=False)], "gear")

    # hangar sides, galleries
    for k in (1, -1):
        s.add(bays((-96, k * 11.2), (71, k * 11.2), 8.3, 13.4, "wpshoosohhoopw" if k > 0 else "wpsoohsspwoopw", k, roller=ROLL), "hangar")
        for a, b in ((-92, -60), (-44, 28), (44, 70)) if k > 0 else ((-92, -60), (44, 70)):
            s.add(catwalk(d.edge(k, a, b), 1.7, 1.5, .9, 0, 4), "catwalk")
    s.add([house(plan(-97, 72, 11.6), 13.4, 16.3, port=(1.7, 6), roof="ship"), house(plan(-110, -97, 10.2, aft=3), 8.3, 16.3, port=(4.5, 4)), house(plan(72, 88, 9.5, fwd=4), 11.2, 16.3, port=(2.0, 3), doors=[(80, 9.5), (80, -9.5)])], "hangar")
    for k in (1, -1):
        s.add(ribs([(70, k * 11.6), (-96, k * 11.6)], 13.5, 16.2, 2.4, .1, .22, closed=False), "hangar")
        s.add([raft(3.2, 1.6).rot("x", 78 * -k).move(x, k * 12.1, 14.9) for x in (-84, -66, 50, 64)], "gear")
    s.add([posts([(x, y, h.deck(x)) for y in (-w, w)], [(x, y * 1.12, 16.0) for y in (-w, w)], .28) for x, w in ((96, 8), (107, 5.2), (-113, 8.0), (-118.5, 5.0))], "hangar")

    # island
    base = plan(-28, 17, -15.4, -10.6, aft=1.2, fwd=2.2)
    s.add(house(base, 16.9, 19.7, port=(1.7, 2.6), doors=[(-20, -10.6), (4, -10.6), (12, -10.6)]), "island")
    s.add(house(plan(-26, 15, -15.2, -11.0, aft=1.2, fwd=2.0), 19.7, 22.4, port=(1.6, 2.6)), "island")
    b2 = plan(4, 16, -15.4, -10.8, fwd=2.2)
    s.add([house(b2, 22.4, 25.0, win=dict(z=1.1, sel=lambda x, y, nx, ny: x > 7), doors=[(6, -10.8)]), balcony(plan(2, 18.5, -17.2, -9.2, aft=1, fwd=3.6), 22.4, brackets=b2),
           balcony(plan(1, 18, -16.8, -9.6, aft=1, fwd=3.4), 25.0, brackets=b2), house(plan(5, 13.5, -14.8, -11.4, fwd=1.6), 25.0, 27.3, doors=[(8, -11.4)]), balcony(plan(4, 15.5, -16.0, -10.2, fwd=2.8), 27.3, brackets=plan(5, 13.5, -14.8, -11.4, fwd=1.6))], "island")
    s.add([funnel(-9, -13.1, 20, 4.4, 22.4, 32.5, 1.0, 4.5, .94, uptakes=5, rib=2.2, walkway=.72), balcony(plan(-28, 2.5, -16.2, -10.0, aft=2), 22.4, .95, brackets=base)], "island")
    s.add([director("ship", ant=dish(1.0)).move(13.0, -13.1, 27.3), director("ship", ant=dish(1.0)).rot("z", 180).move(-23.5, -13.1, 24.8), house(circle(-23.5, -13.1, 1.6), 22.4, 24.8)], "island")
    s.add([clutter([(-17.5, -10.35), (0, -10.35)], 22.4, 2.2, 1, kinds="lbv", off=-.5), clutter([(-26, -10.6), (14, -10.6)], 16.9, 3.1, 4, kinds="lhb", off=.4), clutter([(-27.5, -16.0), (1, -16.0)], 22.4, 2.2, 3, kinds="lbr", off=.4),
           ladder((-6, -10.55, 16.9), (-6, -10.55, 22.4), .5, side=(1, 0, 0)), ladder((1.7, -12, 22.4), (1.7, -12, 25)), searchlight(.6).rot("z", 60).move(2.6, -10.2, 25.0), searchlight(.6).rot("z", -60).move(2.6, -16.0, 25.0)], "island")
    s.add([raft(3.0, 1.5).rot("x", 80).move(x, z_y, z) for x, z_y, z in ((-13, -10.72, 21.1), (-9.4, -10.72, 21.1), (-2, -10.72, 21.1), (-16, -15.5, 21.1), (-10, -15.5, 21.1), (-4, -15.5, 21.1))], "gear")
    # mast
    s.add([tripod(5.5, -13.1, 27.3, 42, (3.2, 1.8), .32, .2), yard(5.4, -13.1, 38.0, 9.5, z1=26.5), yard(5.3, -13.1, 40.4, 5, gaffs=0), balcony(circle(5.4, -13.1, 1.9, 12), 34.5, .9, brackets=None), bars([(5.5, -13.1, 42)], [(5.5, -13.1, 47)], .12, 6, "fit", .05),
           bar_radar(3.0, .9).move(5.5, -13.1, 43.2), bars([(-20.5, -13.1, 31)], [(-20.5, -13.1, 41.5)], .22, 8, "fit", .12), dish(1.3).move(-20.0, -13.1, 41.6), wire([(5.5, -13.1, 46), (-20.5, -13.1, 41.3)], .025)], "mast")
    s.add([cyl(.32, 1.6, 10, "fit").move(9.4, -13.1, 29.6), mattress(5.2, 4.8).move(9.8, -13.1, 33.4)], "antenna", "antenna", (9.8, -13.1, 33.4))
    s.add([bars([(7.6, -13.1, 27.3)], [(9.8, -13.1, 29.6)], .3, 8, "ship"), ], "mast")
    s.add(flag("us48", 5.5, 3.3).move(-21.5, -13.1, 40.5), "flag")

    # guns
    for x, a in ((92, 40), (99, 30), (-99, 150), (-106, 160)):
        for k in (1, -1):
            y = 14.6 if abs(x) < 97 or x < 0 else 13.2
            s.add(sponson(circle(x, k * y, 3.2), 13.6, .9, 3.5, h.y(x, 9.0) if x > 0 else 10.0, .7), "sponsons")
            s.guns("us5in38", [(x, k * y, 13.6, k * a, 14)], label="guns")
    for x, z in ((25.5, 17.0), (20.5, 19.8)):
        s.add([tub(circle(x, -13.2, 2.6), z - .2 if z > 18 else 16.9, z + 1.2, floor=.2, deck="fit")] + ([house(circle(x, -13.2, 2.0), 16.9, z)] if z > 18 else []), "sponsons")
        s.guns("bofors4", [(x, -13.2, z, 0)], live=True)
    for x, z in ((-37, 17.0), (-31.8, 19.8)):
        s.add([tub(circle(x, -13.2, 2.6), z - .2 if z > 18 else 16.9, z + 1.2, floor=.2, deck="fit")] + ([house(circle(x, -13.2, 2.0), 16.9, z)] if z > 18 else []), "sponsons")
        s.guns("bofors4", [(x, -13.2, z, 180)], live=True)
    s.add(sponson(plan(33, 41, 11, 16.5, aft=2.6, fwd=2.6), 13.4, 1.1, 5.0, 12.9, .8), "sponsons")
    s.guns("bofors4", [(37, 13.9, 13.4, 90, 15)])
    s.guns("bofors4", [(113, 3.2, 12.0, 12, 10), (113, -3.2, 12.0, -12, 10)], tub=2.5)
    for k in (1, -1):
        xs = list(np.arange(-88, -60, 5)) + list(np.arange(48, 70, 5)) + (list(np.arange(-40, 26, 5.5)) if k > 0 else [])
        s.guns("oerlikon", [(x, k * (13.1 + .95), 15.4, k * 90, 25) for x in xs])
        s.add(catwalk(d.edge(k, -60, -44) if k > 0 else d.edge(k, -60, -31), 1.4, 1.5, 0, 0, 4, net="#6c7276"), "catwalk")
        s.add(catwalk(d.edge(k, 70, 88), 1.4, 1.5, 0, 0, 4, net="#6c7276"), "catwalk")

    # deck park
    if planes:
        s.park("hellcat", [(x, y, 180 + a) for x, y, a in ((62, 7.5, 0), (62, -7.5, 0), (74, 7.6, 0), (74, -7.6, 0), (86, 7.2, 0), (86, -7.2, 0))], d, True, **BLUE)
        s.park("avenger", [(-76, 6.4, 0), (-76, -6.4, 0), (-90, 6.4, 0), (-90, -6.4, 0)], d, True, **BLUE)
        s.park("helldiver", [(-62, 6.4, 0), (-62, -6.4, 0)], d, True, **BLUE)
        s.park("hellcat", [(-36, 0, 0)], d, **BLUE)
        s.add([aircraft("hellcat", True, **BLUE).rot("z", a).move(x, y, 8.35) for x, y, a in ((-20, 4, 90), (-8, 4, 90), (20, 4, 90), (32, 4, 90), (44, -4, -90))], "planes")
        s.add(crew([(x, y, 16.92) for x, y in ((56, 3), (57, -2), (69, 3), (70, -3.5), (40, 9), (41, 10), (32, -8.5), (-29, 2.5), (-32, -3), (-39, 1.4), (-45, 8), (-46, 6.5), (-70, 1), (-82, -1.5), (-83, 2), (18, -8), (12, -8.6), (95, 2))], seed=3), "crew", soft=True)
        s.add([tractor("#5a6470").rot("z", 160).move(44, -9, 16.92), tractor("#5a6470").move(-28, -7.6, 16.92)], "gear")
    # boats, crane, stern
    s.add([crane(13, 40, 5.0).rot("z", -120).move(-33.5, -16.8, 15.0), boat(9, 2.7, kind="launch").rot("z", 90).move(-114.5, 1.5, 9.0), block([(-115.8, y - .1, 8.3) for y in (-1.2, 3.8)], [(-113.2, y + .1, 9.3) for y in (-1.2, 3.8)], 0, "fit"),
           rail(np.concatenate([h.edge(-104, -121.5, 3, .05, -.2), h.edge(-121.5, -104, 3, .05, -.2, -1)])), pair(bollard().move(-112, 8.2, 8.3)), windlass().move(-119, 0, 8.3), bars([(-121.6, 0, 8.3)], [(-123.2, 0, 14)], .07, 6)], "gear")
    s.guns("bofors4", [(-117.5, 4.4, 8.8, 160, 15), (-117.5, -4.4, 8.8, 200, 15)], tub=2.3)
    s.add([pair(anchor(3.4).xf(at(*h.on(113.5, 7.6)))), pair(bollard().move(117, 3.5, 12.1)), windlass().move(103, 2.5, 11.8), windlass().move(103, -2.5, 11.8), rail(h.edge(99, 122, 4, .05, -.2)), rail(h.edge(99, 122, 4, .05, -.2, -1))], "gear")
    # below the water
    for k in (1, -1):
        s.add([screw(4.4, 4, left=k < 0).move(-104, k * 4.2, -5.6), screw(4.4, 4, left=k < 0).move(-92, k * 9.2, -5.6), shaft((-84, k * 4.2, -5.4), (-103, k * 4.2, -5.6), .3, .75, [(-97, k * 2, -3), (-97, k * 6, -2.6)]), shaft((-70, k * 9.0, -5.4), (-91, k * 9.2, -5.6), .3, .75, [(-85, k * 6.5, -3.4), (-85, k * 10.5, -3)])], "screws")
    s.add(rudder(7, 6.2).move(-110, 0, -1.6), "screws")
    return s.figure(view="35:18", count=True)
