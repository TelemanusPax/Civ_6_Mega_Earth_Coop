"""BRITAIN_FR: Ship of the Line - HMS Victory, 104 guns, as at Trafalgar (1805)"""
from kit.sail import *

SHOW = dict(ground="sea", anim="Frigate_IdleA")


def build():
    s = Ship("Ship of the Line", "Frigate", L=57, B=15.8, D=8.0, long=99)
    s.lines(sheer=(1.1, 1.7), breadth=1.6, full=.75, top=[(-99, 11.0), (-15.2, 9.3), (-1.5, 8.1), (12.5, 8.4)], tumble=[(3, .25), (5, .8), (7, 1.4), (9, 1.8), (11, 2.0)],
            bow=[(-8, 1.6, 1.0), (-4, 2.0, .75), (0, 2.6, .56), (4, 3.1, .5), (12, 3.2, .5)],
            stern=[(-8, 0, 1.4), (-3, .0, 1.7), (0, .03, 2.2), (1.4, .16, 2.8), (2.3, .5, 3.1), (3, .66, 3.0), (12, .68, 2.8)],
            post=[(-8, 1.0), (2.3, 0), (2.45, -.5), (2.8, -1.0), (3.3, -1.45), (3.7, -1.6), (11.6, -3.6), (13, -3.9)])
    black, ochre = planks("#1c1c1d", rough=.5, tone=.12, w=.32), planks("#c9963c", tone=.1, w=.32, streak=.45)
    red, gold = planks("#8a241c", w=9), planks("#d2a044", w=9, gloss=.2)
    xs = spread(-23, 21.6, 15)
    s1, s2, s3 = xs, spread(-21.4, 20.0, 14), xs
    o = dict(lid=black, lidin=red, line=red)
    g = lambda c: gun(c, 18, part=.3, seg=5, rings=False)
    s.hull(paint=[(black, 1.1), (ochre, 2.55), (black, 3.35), (ochre, 4.75), (black, 5.6), (ochre, 6.95), (black, 99)], bottom=copper("#8a5a3c"), cap="#1c1c1d", inside="#c9963c",
           ports=[ports(1.38, s1, 1.05, .86, gun=g(.163), **o), ports(3.6, s2, .95, .84, gun=g(.148), **o), ports(5.85, s3, .9, .8, gun=g(.117), **o),
                  ports(7.75, [-24.4, -21.4, -18.4, -15.6, -12.6, -9.6], .85, .75, gun=g(.117), dark=False, deep=.28, line=red), ports(7.6, [18.6], 1.0, .75, gun=gun(.2, short=True), dark=False, deep=.28, line=red)])
    for a, b, t in ((.35, 1.12, .12), (2.75, 3.3, .1), (4.9, 5.4, .07)):
        s.band(a, b, t, black)
    s.band(7.05, 7.2, .08, ochre)
    s.band(lambda X: s.top(X) - .16, lambda X: s.top(X) - .02, .07, black)
    for x in (3.4, 5.6):
        s.rib(x, 1.0, 7.9, .2, .14, black)
    s.ladder(1.0, .4, 7.9, .8, ochre)
    # decks
    s.deck(7.1, -28.4, 28.2, hole=(-1.5, 11.6, 3.6))
    s.deck(9.1, -28.4, -15.6)
    s.deck(4.95, -6, 14, inside=False)
    s.wall(-15.6, 7.15, 9.1, mt=ochre, trim="#e0d8c0", windows=1)
    s.wall(-1.8, 5.0, 7.0, mt=ochre, trim=black)
    s.wall(11.9, 5.0, 7.0, face=-1, mt=ochre, trim=black)
    a = np.array([s.floor(-15.5, 9.1, y) for y in np.linspace(-5.2, 5.2, 7)])
    s.add(balustrade(a, .95, .7, mt=ochre))
    # stern with its three rows of lights
    white = planks("#ddd6c2", w=9, streak=.1)
    s.stern(paint=[(black, 2.5), (black, 3.2), (ochre, 99)], windows=[(3.95, 1.15, 9, .64), (6.1, 1.15, 9, .64), (8.25, 1.05, 9, .64)], ledges=(3.25, 3.7, 5.35, 5.85, 7.5, 8.0, 9.6), trim=gold, light=white, taff=1.1, crown=.45, arch=2.6, bulge=.6, camber=.3, deck=9.1)
    s.gallery(3.6, 1.15, 3.3, 9.4, 2.0, 1.1, windows=[(3.95, 1.15, 3), (6.1, 1.15, 3), (8.25, 1.0, 3)], paint=[(black, 3.2), (ochre, 9.5), (black, 99)], ledges=(3.7, 5.35, 5.85, 7.5, 8.0), trim=gold)
    s.on_stern(writing("VICTORY", .5, "paint #dcae4a wear=0"), 0, 2.85)
    s.on_stern(scrollwork(8, 1.0, 4) + shield(.9, 1.0, crown=False), 0, 11.2)
    s.add([lantern(1.9 if t == 0 else 1.6).move(*(s.T(t, s.otaff) + (-.6, 0, .15))) for t in (-.6, 0, .6)], "fittings")
    # head
    arms = shield(1.5, 1.75, pic=art("royalarms", 1, [("fill", "#9a1f1f"), ("rect", "#c8982c", .5, .5, 1, 1), ("rect", "#22407c", 0, 0, .5, .5), ("rect", "#9a1f1f", .5, 0, 1, .5), ("star", "#e0b848", .25, .75, .16, 7, .5), ("star", "#a02020", .75, .75, .16, 7, .5), ("star", "#e0b848", .25, .25, .17, 6, .4), ("star", "#e0b848", .75, .25, .16, 7, .5), ("disc", "#d8d0c0", .5, .5, .13)]))
    fig = (arms.move(.5, 0, 1.5) + putto(1.6, "#24408a", 1).rot("z", 20).move(.0, .85, .15) + putto(1.6, "#8a2020", -1).rot("z", -20).move(.0, -.85, .15) + scrollwork(1.6, .6, 2).move(.45, 0, .45)).decimate(.55)
    s.head(5.0, 5.6, root=-3, top=7.9, rails=2, timbers=5, mt=black, trim=ochre, width=.42, back=3.6, thick=.36, hawse=.36, figure=fig, tilt=12)
    s.bowsprit(9.0, 15.5, 30, 1.02, jib=10.5, fly=5.0, mt="#c9963c", striker=3.6, gammon=(1.2, 2.6), bob=2, inside=5)
    s.cathead(22.6, 8.0, out=2.0, w=.45, anchor_=anchor(6.4), mt=black)
    # rig
    s.rig("ship", 62.5, channel=(7.05, .85), black="#1c1c1d", mt="#c9963c", yard_mt="#1c1c1d", gap=2.4, shroud=dict(dead=.2, gap=.9), sail=dict(points=2.0),
          masts=dict(fore=dict(x=19.6, shrouds=9), main=dict(x=-3.0, shrouds=10), mizzen=dict(x=-19.0, channel=(8.9, .6), shrouds=6)), stays=dict(jibs=("foretop", "jib")), spanker=dict(boom=14.5, gaff=10.5, peak=36))
    # deck works
    p = lambda X, y=0, o=7.1, up=0: s.floor(X, o, y, up)
    s.add([bar([p(x, -3.7, 7.25), p(x, 3.7, 7.25)], .34, .32, ochre) for x in (.6, 3.4, 6.2, 9.0)])
    s.add([boat(10.4, 2.8, 1.15, "#d8d0bc").move(*p(5.0, 1.75, 7.45)), boat(9.6, 2.5, 1.1, "#c9963c").move(*p(5.2, -1.75, 7.45)), belfry(2.6, 1.3).move(*p(13.0)), wheel(.95).move(*p(-14.2)), binnacle().move(*p(-12.2)),
           capstan(.75, 1.2).move(*p(-8.4)), hatch(2.4, 1.8).move(*p(-5.8)), hatch(1.8, 1.6).move(*p(15.6)), skylight(2.2, 1.6).move(*p(-22.5, 0, 9.1)), stairs(1.95, 1.5).move(*p(-17.3 + .2, 3.2, 7.1)), stairs(1.95, 1.5).move(*p(-17.3 + .2, -3.2, 7.1))], "fittings")
    s.hammocks(-14.6, -2.0, w=.5, h=.5)
    s.hammocks(-.8, 11.6, w=.5, h=.5)
    s.hammocks(13.2, 21.4, w=.5, h=.5)
    s.flag("white_ensign", s.T(0, s.otaff) + (-1.4, 0, 7.6), 4.6, staff=8.2, sway="SailRearA")
    s.flag("jack", s.bow.end + (.2, 0, 4.4), 2.0, staff=4.0)
    s.flag("white_ensign", s.masts["main"].at(62.3), 1.8, droop=.08)
    blue, coat = dict(kind="officer", coat="#1c2848", breeches="#d8d2c0"), dict(kind="marine", coat="#8a1c1c", breeches="#d8d2c0")
    s.crew([(-15.0, .0, 7.1, 0, dict(right=(.35, -.2, 1.2), left=(.35, .2, 1.2))), (-11, 3, 7.1, 20, blue), (-10.4, 3.6, 7.1, 200, blue), (-20, -3, 9.1, 90, coat), (-20, -1.6, 9.1, 90, coat), (-20, 3, 9.1, 0, blue)])
    return s.figure()
