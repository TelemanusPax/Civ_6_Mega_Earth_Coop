"""UNITED_STATES_PR: Baltimore Clipper - a topsail schooner of the War of 1812 (after Pride of Baltimore)"""
from kit.sail import *

SHOW = dict(ground="sea", anim="Privateer_IdleA")


def build():
    s = Ship("Baltimore Clipper", "PrivateerA", L=27.4, B=7.0, D=2.9, long=43)
    s.lines(sheer=(.95, .75), x0=-.12, flat=(-.02, .04), breadth=.75, full=.06, drag=1.5, top=[(-99, 2.35), (0, 2.35)], tumble=[(1.6, .05), (2.6, .16)],
            bow=[(-2.9, 1.3, 1.25), (-1.4, 1.5, 1.05), (0, 1.8, .85), (1.2, 2.2, .7), (2.6, 2.5, .62)],
            stem=[(-2.9, -7.4), (-2.3, -4.6), (-1.6, -2.7), (-.8, -1.3), (0, -.45), (1, .1), (2.6, .55)],
            stern=[(-2.9, 0, 1.3), (-1.2, .0, 1.35), (-.2, .03, 1.5), (.5, .24, 2.1), (1.0, .6, 2.6), (1.4, .7, 2.6), (2.6, .7, 2.6)],
            post=[(-2.9, 2.2), (.6, .1), (.75, -.3), (1.2, -.95), (2.35, -1.75), (3, -2.0)])
    black, cream, var = planks("#17171a", rough=.38, tone=.1, w=.2, gloss=.2), planks("#d6cba8", tone=.06, w=.2, rough=.45), planks("#7d4a22", w=9, gloss=.35, rough=.35)
    s.hull(paint=[(black, 1.42), (cream, 2.02), (black, 99)], bottom=copper("#8a5a3c"), cap="#7d4a22", inside="#d6cba8", thick=.2,
           ports=[ports(1.46, [-9.2, -5.6, -2.9, 2.4, 5.0, 7.6], .62, .52, dark=False, deep=.2, line=planks("#a8301c", w=9))])
    s.band(1.34, 1.44, .06, var)
    s.band(2.0, 2.08, .05, black)
    s.band(.55, .95, .06, black)
    s.deck(1.08, -13.6, 13.4, mt=planks("#c8b088", w=.16, tone=.1, streak=0, wear=0))
    s.stern(paint=[(black, 99)], taff=.15, crown=.12, bulge=.22, camber=.12, trim=var, ledges=(1.5, 2.02), corner=.1, deck=1.08)
    s.on_stern(writing("BALTIMORE", .3, "paint #e0b850 wear=0 rough=.4"), 0, 1.76)
    s.head(1.9, 2.1, root=-1.0, top=2.0, rails=1, timbers=2, mt=black, trim=var, width=.2, back=1.6, thick=.12, hawse=.13, figure=billet(.7, w=.16), tilt=-6, grating_=False, board=motif("#141414", "#d8a83a", kind="wave", w=.5, h=1.0, wear=.05))
    s.bowsprit(3.35, 6.0, 17, .42, jib=5.2, mt="#8a5c34", striker=1.5, gammon=(.6,), bob=1, inside=3, net=True)
    s.cathead(11.3, 2.35, out=.75, w=.18, anchor_=anchor(2.2), mt=black)
    # rig
    pine, cloth = "#8a5c34", canvas("#d8ccae", w=.5, stain=.3)
    s.rig("topsail", 29.0, cloth=cloth, mt=pine, channel=(1.95, .22), masts=dict(fore=dict(x=4.9, H=29.0, rake=9, foot=8.6, gaff=7.4), main=dict(x=-2.7, H=27.2, rake=13, boom=15.8, gaff=8.4, topsail="gafftop", sail=dict(rise=6, reefs=(.15, .29), swing=9))),
          stays=dict(jibs=("fore", "foretop", "jib")))
    # deck
    p = lambda X, y=0, o=1.08, up=0: s.floor(X, o, y, up)
    s.guns([-5.6, -2.9, 2.4, 5.0, 7.6], 1.08, cal=.085, length=17, h=.56, reach=.55)
    s.stanchions(-12.4, 11.6, 1.0)
    s.pinrail(3.0, 4.6)
    s.pinrail(-5.0, -3.4)
    long = boat(5.6, 1.7, .75, "#d6cba8", rail="#7d4a22", thwarts=4)
    s.add([hatch(1.7, 1.5).move(*p(1.0)), long.move(*p(1.0, 0, up=.42)), windlass(2.0).move(*p(8.6)), companion().move(*p(-6.6)), skylight(1.5, 1.0, .65).move(*p(-8.9)), binnacle().scale(.8).move(*p(-10.6)), wheel(.6, double=False).move(*p(-11.7)),
           bitts(.9, .85).move(*p(4.1)), bitts(.9, .85).move(*p(-3.6)), hatch(1.0, 1.0, cover="boards").move(*p(6.4)), barrel().move(*p(-5.0, 1.1)), barrel().move(*p(-5.3, .45)), belfry(1.3, .6).move(*p(7.4))] + [coil().move(*p(x, y)) for x, y in ((3.4, 2.0), (2.9, -2.0), (-4.4, 2.2), (-7.7, -1.9), (9.8, 1.2))], "fittings")
    g = s.yards["spanker"]
    s.flag("usa15", g["C"] + (-.25, -.2, -.1), 2.0, to=(-.8, -.6, 0), sway="SailRearB")
    s.flag((3.2, ensign("usa15")[1]), s.masts["main"].at(27.1), .55, bones="auto")
    s.crew([(-12.4, 0, 1.08, 0, dict(right=(.45, -.2, 1.15), left=(.45, .2, 1.1))), (-10.2, 1.3, 1.08, 30, dict(kind="officer", coat="#22304e")), (-1.5, 1.9, 1.08, 80), (-4.6, -1.7, 1.08, -60), (3.6, 1.5, 1.08, 100), (6.4, -1.4, 1.08, 200), (9.9, .5, 1.08, 10), (-7.8, 1.9, 1.08, 90)])
    return s.figure()
