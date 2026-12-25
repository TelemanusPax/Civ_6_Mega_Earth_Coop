"""FRANCE_FR: the frigate Hermione (1779), as rebuilt in Rochefort"""
from kit.sail import *

SHOW = dict(ground="sea", anim="Frigate_IdleA")


def build():
    s = Ship("Hermione", "Frigate", L=44.2, B=11.24, D=4.9, long=67)
    s.lines(sheer=(.7, 1.2), top=[(-99, 5.1), (-9.5, 4.85), (10.5, 5.05)], tumble=[(2.5, .12), (4, .5), (5.2, .9)],
            post=[(-4.9, .6), (2.2, 0), (2.35, -.5), (2.6, -.95), (2.95, -1.3), (3.35, -1.55), (5.6, -2.35), (6.5, -2.6)])
    white, navy, ochre = planks("#d3ccb8"), planks("#182136", rough=.5), planks("#bf9054", pegs=.3)
    blue, gold = planks("#22408f", rough=.45), planks("#cf9f3c", w=9, gloss=.2)
    s.hull(paint=[(white, .16), (navy, 2.1), (ochre, 4.4), (blue, 99)], cap=gold, inside="#8c2a20",
           ports=[ports(2.3, spread(-17.2, 15.2, 13), .88, .8, gun=gun(.12, 22, part=.45, seg=10))])
    s.band(1.25, 2.1, .1, navy)
    s.band(4.36, 4.48, .07, gold)
    s.band(lambda X: s.top(X) - .1, lambda X: s.top(X) - .02, .05, gold)
    s.ladder(-.6, 1.0, 4.9, mt=ochre)
    for x in (2.0, 4.4):
        s.rib(x, 1.9, 4.9, .14, .12, ochre)
    s.deck(3.75, -22.1, 22.1, hole=(-3.5, 8.6, 2.6))
    s.deck(1.55, -9, 10, inside=False)
    s.wall(-3.8, 1.6, 3.7)
    s.wall(8.9, 1.6, 3.7, face=-1)
    # stern
    s.stern(paint=[(navy, 2.3), (gold, 2.95), (blue, 99)], windows=[(3.62, 1.05, 5, .66)], ledges=(2.95, 3.5, 4.9), trim=gold, deck=3.75)
    s.gallery(floor=3.0, ceil=5.0, low=2.0, windows=[(3.62, 1.05, 2)], paint=[(navy, 2.3), (gold, 3.0), (blue, 99)], ledges=(3.5,))
    s.on_stern(shield() + scrollwork(4.5, .9, 3), 0, 5.55)
    s.on_stern(writing("HERMIONE", .34, "paint #e0b850 wear=0"), 0, 3.22)
    s.add([lantern(1.35).move(*(s.T(t, s.otaff) + (-.45, 0, .12))) for t in (-.55, 0, .55)], "fittings")
    # bow
    s.head(3.7, 3.9, top=4.8, mt=gold, trim=gold, board=timber("#22408f"), figure=lion(2.5))
    s.bowsprit(5.7, 11.5, 31, .72, jib=8, mt="#2c2622", mt2="#8a5a30", striker=2.2, sprit=6.5)
    s.cathead(17.6, 4.7, anchor_=anchor(4.6))
    # rig
    s.rig("ship", 47.5, mt="#d5cbb2", mt2="#8a5a30", bands="rope", channel=(4.05, .65), shroud=dict(col="#22408f"), masts=dict(mizzen=dict(x=-15.6, channel=(4.6, .5))), stays=dict(jibs=("foretop", "jib")))
    # deck
    p = lambda X, y=0, o=3.75, up=0: s.floor(X, o, y, up)
    boatw = boat(9.4, 2.6, 1.05, "#d8d0bc", oars=True)
    s.add([bar([p(x, -2.7, 3.95), p(x, 2.7, 3.95)], .26, .24, ochre) for x in (-1.2, 1.4, 4.0, 6.4)])
    s.add([boatw.move(*p(2.6, .0, 4.1)), capstan(.6).move(*p(-6.2)), belfry().move(*p(9.6)), wheel(.8).move(*p(-12.6)), binnacle().move(*p(-11.0)), grating(2.4, 1.7).move(*p(-8.6, 0, up=.12)), hatch(1.6, 1.4).move(*p(11.8)), stairs(2.1, 1.5).rot("z", 180).move(*p(-1.6, 1.6, 1.55))], "fittings")
    s.guns([-10.5, -13.4, 12.4], 3.75, cal=.095, length=20)
    s.flag("france", s.T(0, s.otaff) + (-.9, 0, 6.2), 3.4, staff=6.4, sway="SailRearA")
    s.flag("france", s.masts["main"].at(47.3), 1.0, to=(-.8, -.6, 0), droop=.05, taper=.5)
    s.crew([(-13.4, 0, 3.75, 0, dict(right=(.35, -.2, 1.2), left=(.35, .2, 1.2))), (-10.2, 1.6, 3.75, 20, dict(kind="officer", coat="#22304e")), (-15.8, -2, 3.75, 80, dict(kind="officer", coat="#22304e")), (9.8, 2.6, 3.75, 0), (12.6, -2.2, 3.75, 40), (14.2, 1.7, 3.75, 170), (-5, 3.4, 3.75, 60), (-6.6, -3.2, 3.75, -70), (18.5, .8, 3.75, 10)])
    return s.figure()
