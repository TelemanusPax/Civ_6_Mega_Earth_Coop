"""VIETNAM_FI: MiG-17F 'Fresco-C' of the 923rd Fighter Regiment, North Vietnam 1966-72, bare metal, number 2047"""
from kit.plane import *

DURAL = "#aeb3b6"


def build():
    P = Plane("MiG17", "FighterA", length=11.3)
    P.scheme(top=DURAL, under=None, finish="metal", rough=.40, tone=.03, dirt=.4, wear=.1, fade=.10, joint=.8)
    h = P.fuselage([(0, .425, -.43, .42), (-.07, .455, -.46, .45), (-.35, .52, -.53, .52), (-.9, .60, -.61, .62), (-1.7, .675, -.68, .71), (-2.8, .715, -.72, .76), (-4.2, .725, -.725, .765), (-5.6, .725, -.725, .745), (-6.9, .69, -.69, .71),
                    (-8.2, .61, -.59, .64), (-9.3, .52, -.47, .56), (-10.15, .45, -.38, .49)], caps=(False, False), seg=72, nx=110)
    P.hull("spine", [(-3.75, .36, .45, 1.09, .6, 2.1, 2), (-4.2, .335, .45, 1.04, .6), (-5.0, .28, .45, .94, .6), (-6.0, .20, .45, .83, .6), (-7.2, .07, .45, .69, .55)], seg=40, nx=30)
    P.wing("wing", [(0, -2.95, 4.0, -.08, 1), (.72, -3.80, 3.32, -.11, 1), (1.3, -4.46, 2.86, -.14, 1), (2.3, -5.60, 2.44, -.19, .5), (4.815, -8.16, 1.62, -.32, -1)], foil=("lam11", "lam9"), tip=.24, tip_k=2.2, tip_x=.25, flaps=[("aileron", 2.95, 4.6, .74, 0)], step=.24)
    P.fin("fin", [(.40, -6.75, 3.35), (.62, -7.18, 2.95), (2.42, -9.80, 1.38)], foil="lam8", tip=.18, tip_x=.3, flaps=[("rudder", .72, 2.20, (-9.38, -10.62), 0, "Rudder")])
    P.wing("tail", [(0, -8.78, 1.46, 1.60), (1.575, -10.32, .78, 1.60)], foil="lam8", tip=.14, tip_x=.3, flaps=[("elevator", .10, 1.45, .70, 0)], step=.16)
    P.fin("ventral", [(-.74, -8.95, .95), (-.66, -8.72, 1.22), (-.36, -8.10, 1.9)], foil="0004", smooth=False)
    P.fillet("wing", (.05, .16), tail=.35, rise=.03)
    P.fillet("fin", (.10, .06))

    # skin
    P.panels("fuselage", [-.10, -.52, -1.15, -1.9, -2.75, -3.6, -4.5, -5.3, -5.98, -6.8, -7.6, -8.45, -9.3, -10.1], [0, .17, .36, .52, .70, .86, 1], rivets=.04)
    P.lines("fuselage", [[(-5.98, 0), (-5.98, 1)]], screws=.07, width=.007)
    P.panels("spine", [-3.8, -4.7, -5.6, -6.6], [0, .5], rivets=.04)
    for s in ("wing.top", "wing.bot"):
        P.panels(s, [.75, 1.45, 2.15, 2.95, 3.7, 4.55], [0, .15, .38, .56, .74, 1], rivets=.04)
    P.panels("tail.top", [.1, .6, 1.1, 1.45], [0, .2, .45, .70], rivets=.045)
    P.panels("fin", [.72, 1.15, 1.55, 2.1], [0, .16, .40, .62], rivets=.045)
    P.lines("wing.bot", [[(.80, .30), (2.15, .36), (2.15, .56), (.80, .60)]], screws=.08)
    P.hatch("fuselage", -8.15, .47, .62, .56, round=.12, screws=0, line=.008)                       # air brakes
    for x, f, w, a in ((-1.45, .30, .55, .30), (-3.25, .48, .42, .30), (-4.9, .30, .34, .34), (-6.5, .62, .40, .28), (-7.3, .32, .30, .22), (-5.2, .80, .5, .3), (-2.35, .62, .36, .26)):
        P.hatch("fuselage", x, f, w, a, round=.25)
    P.zone("fuselage", "metal", "#85807a", -10.2, -9.62, rough=.42)
    P.band("fin", "#55665a", 2.21, 9, rough=.55)                                                    # aerial under plastic
    P.smoke("fuselage", -.55, .84, 2.4, .10, .34, strength=.6)
    P.leak("fuselage", [(-5.3, .82), (-6.4, .9), (-3.4, .85), (-7.4, .8)], .6, .012)

    # markings
    P.mark(text("2047", "#a8261f", stroke=.15), "fuselage", x=-1.62, z=.04, size=.44)
    P.mark("vietnam", "fuselage", x=-7.10, z=.10, size=.50)
    P.mark("vietnam", "wing.top", y=3.45, c=.46, size=.50)
    P.mark("vietnam", "wing.bot", y=3.45, c=.46, size=.50)

    # intake, jet pipe, guns
    P.intake("fuselage", split=("v", .10, .07), depth=1.25, lip=.022, mat="alu %s rough=.34 tarnish=.2 wear=.2" % DURAL)
    P.nozzle("fuselage", l=.10, scale=.90, depth=1.1)
    for f, s in ((.80, "l"), (.945, "l"), (.86, "r")):
        P.bulge("fuselage", -1.25, f, 1.9, .20, .055, nose=.4, side=s)
    P.add(gun("cannon", .62).move(-.36, .385, -.45), "guns").add(gun("cannon", .62).move(-.36, .145, -.565), "guns").add(gun("heavy", .85).move(-.05, -.27, -.535), "guns")

    # cockpit
    P.cockpit(-3.72, -2.45, .31, floor=-.30, w0=.31, seat_at=(-3.36, .06), crew="jet", color="#7c8b86", column="grip", dash_h=.36)
    g = P.canopy([(-2.70, .335, .3, 1.16, .70, 2.2), (-3.1, .35, .3, 1.27, .72, 2.2), (-3.5, .355, .3, 1.245, .72, 2.2), (-3.78, .355, .3, 1.11, .68, 2.1)], .655, -3.77, -2.76, hoops=[-3.62], color="#8f9598")
    P.add(windscreen((-2.02, .13, .735), [(-2.20, .235, .70), (-2.74, .338, .655)], (g, -2.74), .155, sill=.655, frame="alu %s rough=.4 wear=.2" % DURAL), "canopy")

    # wings, tail, gear
    for y in (1.72, 2.95, 3.95):
        P.fence("wing", y, 0, .86, h=.105)
    P.gear((-5.45, 1.92, -.19), 1.02, .66, .16, fold="in", stand=False, color="#9ba1a3", hub="#4d6a55", style="bolt", door=[(-.15, .02), (.16, .02), (.17, -.55), (.12, -.78), (-.12, -.78), (-.16, -.5)], well=("wing", .012))
    P.add(pitot(.70, .004).move(-7.74, 4.30, -.275), "aerial", both=True)
    P.add(mast(.30, .10, 32, "alu %s rough=.4" % DURAL).move(-4.6, -.12, 1.02), "aerial")
    P.add(lamp(.022, .10).move(-8.42, 4.80, -.32), "lamps").add(lamp(.022, .10, "#1f6a38").move(-8.42, -4.80, -.32), "lamps")
    for b, x, y, z in (("GunLeft", -.2, .27, -.5), ("GunRight", -.05, -.27, -.53), ("WingGunLeft", -.2, .145, -.56), ("WingGunRight", -.05, -.27, -.53), ("FuelPod", -5, 0, -.8), ("Propeller", 0, 0, 0), ("FX_Propeller", 0, 0, 0), ("WheelRear", -9.4, 0, -.7)):
        P.bone(b, x, y, z)
    return P.done()


SHOW = dict(ground="air", anim="Fighter_IdleA")
