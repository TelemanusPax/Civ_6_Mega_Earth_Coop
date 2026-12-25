"""SPAIN_CA: the nao Santa Maria (1492), after the replica of 1892"""
from kit.sail import *

SHOW = dict(ground="sea", anim="Caravel_IdleA")


def build():
    s = Ship("Santa Maria", "Caravel", L=22.6, B=7.9, D=3.0, long=35.5)
    s.lines(sheer=(2.1, 1.2), x0=-.05, flat=(-.05, .04), breadth=.9, full=.75, wale=4.5, top=[(-99, 5.0), (-7.7, 4.15, 1.0), (-3.9, 2.8, 1.6), (5.6, 5.0, 1.5)],
            tumble=[(2, .12), (3.2, .5), (5, .85), (6, .95)],
            stem=[(-3, -4.0), (-2.2, -2.0), (-1.2, -.8), (0, 0), (1.9, .75), (2.8, 1.85), (3.35, 3.1), (3.6, 3.75), (3.8, 3.95), (5.2, 4.05)],
            bow=[(-3, 1.6, 1.0), (-1.5, 2.1, .75), (0, 2.6, .58), (2, 3.0, .52), (2.9, 2.8, .62), (3.6, 2.3, .95), (5.2, 2.2, 1.0)],
            stern=[(-3, 0, 1.5), (-1.2, .0, 1.8), (0, .04, 2.2), (.8, .22, 2.8), (1.5, .6, 3.0), (2.2, .72, 3.0), (5.2, .74, 2.8)],
            post=[(-3, .5), (1.4, 0), (1.6, -.15), (5.4, -.9)])
    tar, oak, castle = planks("#2b211a", tone=.15), planks("#6b4a2c", pegs=.4, streak=.45), planks("#74492b", w=.24, streak=.4)
    pale, white = planks("#b8935c", w=9, streak=.35), planks("#c9c1aa", streak=.5)
    s.hull(paint=[(tar, 1.35), (oak, 3.0), (castle, 99)], bottom=white, cap="#8a6236", inside="#8a6236", thick=.24, marks=(.25,), ports=[ports(3.65, [-6.2, -5.0], .42, .42, dark=True, deep=.24, line=pale)])
    for a, b, t in ((.5, .72, .12), (1.28, 1.52, .14), (2.05, 2.27, .13)):
        s.band(a, b, t, pale)
    s.band(2.72, 2.9, .12, pale, x=(-11.2, 11.2))
    s.band(3.62, 3.76, .1, pale, x=(5.9, 11.2))
    s.band(4.2, 4.3, .08, pale, x=(5.9, 11.2))
    s.band(3.42, 3.56, .1, pale, x=(-11.2, -4.2))
    for x in np.arange(-8.6, 5.2, 1.42):
        s.rib(float(x), .35, float(min(s.top(x), 3.4)) - .02, .17, .2, pale)
    s.ladder(-.9, .6, 2.7, .6, pale)
    # decks and castles
    s.deck(1.72, -11, 8.6)
    s.deck(3.3, -11, -4.3)
    s.deck(4.95, -11.1, -7.9, inside=False)
    s.deck(4.1, 5.9, 11.2)
    s.wall(-4.2, 1.72, 3.3, mt=castle, trim=pale, doors=(-.45, .45), dh=1.35)
    s.wall(-7.9, 3.3, 4.95, mt=castle, trim=pale, doors=(-.5, .5), dh=1.4)
    s.wall(5.9, 1.72, 4.05, face=-1, mt=castle, trim=pale, doors=(-.4, .4), dh=1.6)
    s.stern(paint=[(tar, 1.6), (oak, 3.0), (castle, 99)], windows=[(3.85, .7, 2, .3)], taff=.05, crown=.05, bulge=.12, camber=.1, trim=pale, ledges=(1.6, 2.95, 3.5), pilasters=False, corner=.16, deck=4.95)
    # galleries of the castles
    s.arcade(-11.0, -8.3, 4.35, .55, .42, pale, back="#2a1c14")
    s.arcade(6.2, 10.9, 3.86, .34, .4, pale, back="#2a1c14")
    # rig
    pine, cloth, red = "#8a5a30", canvas("#d9cdaf", w=.62, stain=.5), "plain #8e1f1c rough=.9 bumpy=0"
    s.bowsprit(4.6, 7.6, 34, .44, mt=pine, sprit=3.3, gammon=(.7,), bob=0, guys=False, inside=2.5)
    s.rig("nao", 24.6, cloth=cloth, mt=pine, yard_mt=pine, channel=(2.62, .5),
          masts=dict(fore=dict(x=7.2, H=19.6, shrouds=4, foot=6.6, channel=(3.9, .12), sail=dict(emblem=[(red, cross(4.6), (.5, .5))], reefs=())),
                     main=dict(x=-.4, shrouds=7, foot=4.6, topw=2.5, pattern=motif("#3a2418", "#d8cba6", kind="zigzag", w=.55, h=1.1), sail=dict(emblem=[(red, cross(7.4), (.5, .52))], reefs=()), each={1: dict(foot=19.9, width=3.4, emblem=[(red, cross(2.0), (.5, .5))], reefs=(), bunt=0)}),
                     mizzen=dict(x=-8.6, H=18.6, L=16.8, z=12.6, f=.33, angle=50, clew=(-15.6, -1.2, 7.4), channel=(3.9, .12))))
    s.add(spar([(-10.8, 0, 7.0), (-15.9, -1.1, 7.2)], [.11, .06], wood(pine)), "spars")
    s.flag("castile", s.masts["main"].at(24.4), 1.5, bones="auto")
    s.flag("castile", s.masts["fore"].at(19.4), 1.0)
    s.flag((7, art("castile_pennant", 7, [("stripes", ["#a81c22", "#e8e4d8"])])), s.masts["mizzen"].at(18.4), .5, taper=.8, wave=.08)
    # deck
    p = lambda X, y=0, o=1.72, up=0: s.floor(X, o, y, up)
    s.add([hatch(2.2, 1.9).move(*p(2.6)), boat(5.0, 1.75, .75, "#6b4a2c", rail="#b8935c", thwarts=4).rot("z", 4).move(*p(2.6, 0, up=.42)), windlass(2.6).move(*p(-2.6)), bitts(1.2, .95).move(*p(.6)),
           stairs(1.55, 1.2, .7).rot("z", 180).move(*p(-4.3, 1.9)), stairs(1.6, 1.2, .7).rot("z", 180).move(*p(-8.0, 1.7, 3.3)), binnacle("#7a5230").scale(.8).move(*p(-7.2, 0, 3.3)), barrel(.8, .28).move(*p(4.6, 1.2)), barrel(.8, .28).move(*p(4.9, .5)), barrel(.7, .25).move(*p(-3.7, -1.9))]
          + [coil().move(*p(x, y)) for x, y in ((1.2, 2.3), (-1.4, -2.4), (4.3, -1.8))], "fittings")
    s.guns([-1.9, .3], 1.72, g=None, cal=.07, length=16, h=.5, reach=.35, mt="#6a4a2c")
    s.add(lantern(1.0, "bronze #6a5232").move(*(s.T(0, s.otaff) + (.1, 0, .25))), "fittings")
    for x, o in ((-10.0, 5.6), (-8.6, 5.6), (7.4, 4.7), (9.4, 4.7)):
        a = s.H(x, float(s.top(x)))
        s.add(both(swivel(.9, "castiron #2a2725 scale=3").rot("z", 90).move(a[0], a[1] - .1, a[2] + .16)), "guns")
    s.crew([(-9.6, .6, 4.95, 0, dict(kind="officer", coat="#7a1c20", hat="#3a1418")), (-10.2, -.9, 4.95, 40), (-6.0, 1.2, 3.3, 90), (-2.0, -1.4, 1.72, -60), (1.3, 1.6, 1.72, 10), (4.4, -.9, 1.72, 180), (8.6, .8, 4.1, 0, dict(left=(.3, .2, 1.62))), (7.9, -1.4, 4.1, -30)], kind="cap", stockings="#b98a68")
    return s.figure()
