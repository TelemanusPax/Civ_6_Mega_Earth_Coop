"""BRITAIN_FI: Supermarine Spitfire LF Mk IX of 1943-44 (codes ZD-B, serial MH434)"""
from kit.plane import *


def build():
    P = Plane("Spitfire", "FighterA", length=9.47)
    P.scheme(top="#626a72", camo=[("#484d3c", bands(1.75, 58, .5, 3))], under="#8f999e", low=.24, dirt=.4, wear=.3, fade=.25)
    h = P.fuselage([(-.64, .345, -.345, .345, 0, 2, 2), (-1.0, .375, -.43, .385, -.02, 2.1, 2.2), (-1.6, .405, -.54, .43, -.05, 2.2, 2.4), (-2.3, .425, -.61, .475, -.08, 2.2, 2.5), (-2.95, .445, -.645, .525, -.1, 2.15, 2.5),
                    (-3.55, .46, -.655, .575, -.1, 2.1, 2.4), (-4.2, .465, -.645, .615, -.08, 2.0, 2.3), (-4.7, .45, -.61, .67, -.06, 1.95, 2.2), (-5.2, .415, -.545, .735, 0, 1.9, 2.1), (-5.6, .375, -.48, .68, .03, 1.9, 2.1),
                    (-6.5, .28, -.32, .545, .08, 1.95, 2.1), (-7.5, .175, -.135, .41, .12, 2, 2.1), (-8.3, .095, -.03, .325, .15, 2, 2), (-8.82, .042, .025, .28, .16, 2, 2)])
    LE, y1 = -2.3, 5.615
    P.wing("wing", [(0, LE, 2.54, -.49, 2), (.62, LE - .004, 2.52, -.49, 2), (2, -2.342, 2.373, -.345, 1.4), (4, -2.489, 1.783, -.134, .3), (5.1, -2.67, 1.062, -.019, -.3), (y1, -2.935, .02, .036, -.5)], foil=("2213", "2209"), smooth=True,
           flaps=[("aileron", 3.35, 5.0, (-4.02, -3.46), 0)])
    P.wing("tail", [(0, -7.80, 1.36, .30), (.8, -7.92, 1.2, .30), (1.3, -8.06, .94, .30), (1.6, -8.5, .1, .30)], foil="0009", smooth=True, flaps=[("elevator", .12, 1.6, (-8.52, -8.52), 0, None, 1.36)])
    P.fin("fin", [(.02, -8.75, .28), (.05, -8.7, .46), (.10, -8.5, .77), (.18, -8.2, 1.15), (.30, -7.86, 1.565), (.55, -8.06, 1.41), (.8, -8.25, 1.19), (1.05, -8.44, .90), (1.2, -8.58, .62), (1.3, -8.86, .06)], foil="0008", smooth=True,
          flaps=[("rudder", .02, 1.3, (-8.84, -8.84), 0, "Rudder", 1.08)])
    P.fillet("wing", (.03, .27), tail=.50, rise=.09, low=.05)
    P.fillet("tail", (.02, .05))
    P.fillet("fin", (.10, .05))

    # skin
    P.panels("fuselage", [-.66, -1.0, -1.9, -2.95, -3.5, -4.1, -4.72, -5.2, -5.7, -6.2, -6.75, -7.3, -7.85, -8.35, -8.8], [0, .22, .5, .78, 1])
    P.panels("wing.top", [.6, 1.2, 1.9, 2.6, 3.35, 4.2, 5.0], [0, .25, .45, .65, .78, 1])
    P.panels("wing.bot", [.6, 1.2, 1.9, 2.6, 3.35, 4.2, 5.0], [0, .25, .45, .65, .78, 1])
    P.band("fuselage", "#c4cbb0", -7.86, -7.32)
    P.mark("raf_c1", "fuselage", x=-5.9, z=.12, size=.91)
    P.mark(text("ZD", "#c9ccb4"), "fuselage", x=-5.0, z=.13, size=.61, side="l")
    P.mark(text("B", "#c9ccb4"), "fuselage", x=-6.58, z=.13, size=.61, side="l")
    P.mark(text("B", "#c9ccb4"), "fuselage", x=-6.58, z=.13, size=.61, side="r")
    P.mark(text("ZD", "#c9ccb4"), "fuselage", x=-5.0, z=.13, size=.61, side="r")
    P.mark(text("MH434", "#16181a"), "fuselage", x=-7.3, z=.17, size=.2)
    P.mark("raf_b", "wing.top", y=3.95, c=.5, size=1.42)
    P.mark("raf_c", "wing.bot", y=3.95, c=.5, size=.81)
    P.mark("raf_flash", "fin", x=-8.53, z=.62, size=.61)
    P.band("wing.top", "#c39a32", 3.0, 5.6, 0, .02)
    P.band("wing.bot", "#c39a32", 3.0, 5.6, 0, .02)

    P.mark(text("Mylcraine", "#d8a63a", slant=.3), "fuselage", x=-3.40, z=.20, size=.14, side="l", turn=6)
    P.mark(Art(*[("#d9d6c2", rect(.34, .34, ((i % 5 - 2) * .5, .25 - .5 * (i // 5)))) for i in range(9)], w=2.5), "fuselage", x=-3.46, z=.06, size=.13, side="l", turn=6)
    for y in (2.98, 3.32):
        P.band("wing.top", "#a3322a", y - .05, y + .05, 0, .035)
        P.band("wing.bot", "#a3322a", y - .05, y + .05, 0, .035)
    P.lines("fin", [[(.28, .955), (.28, .87), (.78, .84), (.78, .955)]])
    P.lines("tail.top", [[(.30, .96), (.30, .88), (.78, .87), (.78, .96)]])
    P.hatch("fuselage", -3.22, 0, .24, .24, round=1)
    P.hatch("fuselage", -4.05, .37, .62, .36, round=.2, side="l", screws=0)
    P.hatch("fuselage", -5.62, .42, .42, .36, round=.25, side="l")
    P.hatch("fuselage", -1.5, .72, .8, .2, round=.2)
    P.hatch("wing.top", 2.05, .40, .42, .55, round=.2)
    P.hatch("wing.top", 3.15, .34, .66, .34, round=.2)
    P.hatch("wing.bot", 2.75, .42, .3, .5, round=.2)
    P.bulge("wing.top.l", 2.05, .30, .62, .16, .055)
    P.bulge("wing.top.l", 1.28, .30, .42, .30, .03)

    # nose
    P.prop(-.42, d=3.28, blades=4, spinner=(.68, .46, .21, .88), color="#c4cbb0", chord=.125)
    P.exhausts(6, -1.06, .162, .05, l=.19, r=.032, out=.085)
    P.smoke("fuselage", -1.9, .52, 2.2, .06, .22, rise=-.05)

    # cockpit
    P.cockpit(-4.64, -3.66, .30, floor=-.38, w0=.29, seat_at=(-4.30, -.02), color="#7b8765")
    g = P.canopy([(-3.9, .285, .0, .955, .62, 2.3, 2.2), (-4.25, .315, .0, 1.005, .62, 2.3, 2.2), (-4.7, .30, .0, .975, .60, 2.3, 2.2)], [(-4.7, .47), (-3.9, .44)], -4.66, -3.99, bars=[])
    P.canopy([(-4.66, .295, .0, .972, .60, 2.3, 2.2), (-4.95, .275, .0, .90, .52, 2.2, 2.2), (-5.25, .27, .0, .745, .35, 2.0, 2.2)], [(-5.22, .56), (-4.66, .47)], -5.2, -4.70, bars=[.33])
    P.add(windscreen((-3.55, .155, .545), [(-3.62, .215, .505), (-3.80, .272, .46), (-3.985, .29, .44)], (g, -3.985), .13, sill=.44, frame="paint #6a727b wear=.35 dirt=.2 streak=0"), "canopy")

    # wings
    P.gear((-2.76, .62, -.575), 1.40, .61, .18, lean=15, off=.10, door_y=-.045, fold="out", well=("wing", .012), door=[(-.10, .02), (.12, .02), (.15, -.55), (.17, -1.0), (.12, -1.32), (0, -1.42), (-.13, -1.32), (-.15, -1.0), (-.12, -.5)])
    P.tail_wheel(-8.02)
    P.add(gun("long", 1.0).move(-1.52, 2.05, -.36), "guns", both=True)
    P.add(scoop(1.15, .60, .19, color="#8f999e").move(-3.32, 1.28, -.50), "radiator", both=True)
    P.add(mast(.52).move(-5.32, 0, .70), "aerial")
    P.add(scoop(1.3, .26, .13, core=0, flap=0, boat=.15, color="#8f999e").move(-1.45, 0, -.50), "intake")
    for b, x, y, z in (("GunRight", -1.52, -2.05, -.36), ("GunLeft", -1.52, 2.05, -.36), ("WingGunLeft", -2.3, 3.1, -.25), ("WingGunRight", -2.3, -3.1, -.25), ("FuelPod", -3, 0, -.8)):
        P.bone(b, x, y, z)
    return P.done()


SHOW = dict(ground="air", anim="Fighter_IdleA")
