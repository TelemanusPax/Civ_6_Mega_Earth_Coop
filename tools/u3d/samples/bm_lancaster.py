"""BRITAIN_BM: Avro Lancaster B.I PA474 in night bomber paint, codes AR-L (460 Squadron RAAF)"""
from kit.plane import *

EARTH, GREEN, NIGHT = "#7a6040", "#4b4d36", "#2c2d2f"


def nacelle(P, key, y, z, prop, bone, tail):
    """Merlin power egg with chin radiator; tail: rows behind the wing"""
    R = lambda *q: [(x, w, z + b, z + t, z - .06, 2.2, k) for x, w, b, t, k in q]
    P.hull(key, R((prop - .12, .40, -.42, .40, 2.1), (prop - .35, .44, -.62, .46, 2.3), (prop - .8, .49, -.82, .52, 2.6), (prop - 1.5, .52, -.90, .56, 2.6), (prop - 2.2, .53, -.90, .56, 2.6), *tail), y=y, both=True, seg=40, nx=42)
    P.scheme(key, low=.52)
    P.panels(key, [prop - .16, prop - .55, prop - 1.75, prop - 2.15], [0, .30, .52, .74, 1])
    P.prop(prop, y, z, bone, True, d=3.96, blades=3, spinner=(.80, .52, .13, .72), color=NIGHT, shape="paddle", chord=.125, angle=20)
    P.exhausts(6, prop - .62, .155, z + .20, key=key, l=.17, r=.030, out=.07, both=True)
    P.add(scoop(1.75, .86, .34, top=.30, square=3, boat=.5, color=NIGHT, flap=.26).move(prop - .30, y, z - .58), "radiator", both=True)
    P.smoke(key, prop - 1.5, .36, 1.3, .10, .20, rise=-.02, strength=.5)
    for d in (-.36, .36):                                       # two trails over the wing
        P.smoke("wing.top", y + d, .015, 3.6, .10, .42, strength=.55, color="#2a2420", light="#8a8274")


def build():
    P = Plane("Lancaster", "Bomber", length=21.18)
    P.scheme(top=EARTH, camo=[(GREEN, bands(4.6, 52, .7, 5, share=.5))], under=NIGHT, low=[(0, .30), (-2.2, .42), (-12, .50), (-20, .56)], soft=.05, dirt=.4, wear=.1, fade=.3, rough=.68)
    h = P.fuselage([(0, .01, -.29, -.27, -.28), (-.03, .165, -.445, -.115, -.28), (-.13, .33, -.61, .05, -.28), (-.30, .45, -.73, .17, -.28), (-.55, .53, -.82, .24, -.26), (-.85, .60, -.90, .28, -.2), (-1.15, .66, -.97, .34, -.1),
                    (-1.38, .70, -1.02, .62, 0, 2.6), (-1.52, .73, -1.05, .98, 0, 2.6, 2.6), (-1.8, .76, -1.09, 1.04, 0, 2.5, 2.8), (-2.4, .82, -1.16, 1.08, .0, 2.4, 3.0), (-3.6, .86, -1.23, 1.12, .0, 2.4, 3.2), (-6, .865, -1.25, 1.14, 0, 2.4, 3.2), (-10, .865, -1.25, 1.14, 0, 2.4, 3.2),
                    (-13.4, .83, -1.21, 1.08, 0, 2.3, 3.0), (-15.2, .73, -1.01, 1.02, .05, 2.2, 2.6), (-17.2, .60, -.72, .95, .12, 2.2, 2.4), (-19.0, .50, -.47, .88, .18, 2.3, 2.3), (-20.0, .47, -.36, .82, .2, 2.5, 2.4), (-20.3, .46, -.33, .78, .2, 2.5, 2.4)], seg=60, nx=104)
    P.wing("wing", [(0, -6.0, 4.88, .04, 2), (3.7, -6.0, 4.88, .06, 2), (15.55, -7.2, 2.25, 1.44, 0)], foil=("23018", "23010"), tip=1.5, tip_k=2.3, tip_x=.42, step=.6, flaps=[("aileron", 9.3, 14.4, .77, 0)])
    P.wing("tail", [(0, -16.35, 2.75, .80), (5.05, -16.75, 1.95, .80)], foil="0012", flaps=[("elevator", .55, 4.95, .55, 0)], step=.4)
    P.fin("fin", [(-.92, -18.25, .05), (-.80, -17.6, 1.22), (-.5, -17.2, 1.78), (0, -16.95, 2.14), (.65, -16.85, 2.3), (1.3, -16.98, 2.18), (1.9, -17.3, 1.82), (2.4, -17.8, 1.2), (2.68, -18.45, .05)], foil="0010", smooth=True, y=5.05, both=True, flaps=[("rudder", -.92, 2.68, (-18.02, -18.02), 0)], step=.26)
    P.scheme("fin", top=NIGHT, camo=[])
    P.fillet("wing", (.05, .30), tail=.55, rise=.05, reach=3)
    P.fillet("tail", (.03, .08), reach=2)

    # nacelles: the inner ones run on behind the wing and hold the wheels
    nacelle(P, "inner", 3.55, -.14, -4.0, "propeller_L_01", [(-7.6, .52, -.86, .50, 2.6), (-9.4, .47, -.74, .30, 2.4), (-11.0, .32, -.42, .22, 2.2), (-12.2, .06, -.02, .16, 2)])
    nacelle(P, "outer", 7.42, .32, -4.35, "propeller_L_02", [(-7.6, .45, -.62, .34, 2.4), (-8.9, .26, -.30, .14, 2.2), (-9.7, .05, -.06, .04, 2)])
    P.lines("inner", [[(-6.35, 1), (-6.35, .74), (-10.1, .74), (-10.1, 1)], [(-6.35, 1), (-10.1, 1)]])

    # skin
    P.panels("fuselage", [-1.55, -2.5, -3.6, -4.8, -6.0, -7.5, -9.0, -10.5, -12.0, -13.45, -14.9, -16.3, -17.7, -19.0, -20.2], [0, .2, .42, .64, .78, 1])
    P.lines("fuselage", [[(-3.62, 1), (-3.62, .76), (-13.4, .76), (-13.4, 1)], [(-3.62, .995), (-13.4, .995)]], width=.009)
    for s in ("wing.top", "wing.bot"):
        P.panels(s, [.9, 2.3, 3.55, 5.0, 6.2, 7.42, 8.6, 9.8, 11.0, 12.3, 13.4, 14.4], [0, .12, .34, .56, .77, 1])
        P.panels(s.replace("wing", "tail"), [.55, 1.6, 2.7, 3.8, 4.95], [0, .28, .55, 1])
    P.panels("fin", [-.6, .1, .8, 1.5, 2.2], [0, .28, .52], rivets=.045)
    P.hatch("wing.top", 5.5, .30, .7, .9, round=.2)
    P.hatch("wing.top", 10.3, .34, .6, .7, round=.2)
    P.hatch("fuselage", -16.2, .42, .72, 1.1, round=.35, side="r")

    # markings
    RED = "#9c2f28"
    for s, a in (("l", (-12.9, -14.62, -15.9)), ("r", (-15.95, -14.0, -12.75))):
        P.mark(text("AR", RED), "fuselage", x=a[0], z=.0, size=1.12, side=s)
        P.mark("raf_c1", "fuselage", x=a[1], z=.0, size=1.32, side=s)
        P.mark(text("L", RED), "fuselage", x=a[2], z=.0, size=1.12, side=s)
    P.mark(text("PA474", RED), "fuselage", x=-17.45, z=.12, size=.20)
    P.mark("raf_b", "wing.top", y=11.9, c=.44, size=2.2)
    P.mark("raf_flash", "fin", x=-17.42, z=.62, size=.62)
    P.mark(bombs(30, "#d2a63c", 10), "fuselage", x=-4.15, z=.08, size=.40, side="l")
    P.mark(text("LEADER", "#d8d4c4", slant=.12), "fuselage", x=-2.12, z=.02, size=.17, side="l")
    P.mark(kangaroo(), "fuselage", x=-3.1, z=-.16, size=.66, side="l")
    P.leak("wing.bot", [(3.4, .5), (7.3, .45), (3.8, .62)], 1.2, .03)
    for q in ("inner", "outer"):
        P.leak(q, [(P.geo[q].x1 - 1.3, .8), (P.geo[q].x1 - 1.7, .9)], .9, .03)

    # nose, turrets
    P.glass("fuselage", -.42, 0, w=.05, color=NIGHT, back=.9)
    P.add(airman("raf", True, .2).rot("y", 38).move(-1.22, 0, -.66), "crew")
    P.add(box(.16, .12, .20, "paint #1c1d1c wear=.4", .02).move(-.40, .05, -.52) + cyl(.045, .18, 14, "steel", "x").move(-.38, -.10, -.42), "cockpit")
    P.turret(-.98, .72, kind="drum", r=.55, l=.44, tilt=2, color=NIGHT, out=[(0, -.90), (.70, -.86), (.95, -.68), (1.0, -.40), (1.0, 0), (.99, .36), (.92, .70), (.74, .92), (.42, 1.02), (0, 1.05)], glass=(-.55, 2), hoops=(-.55, .0, .56), solid=(140, 220))
    P.turret(-12.35, 1.13, kind="dome", face=-1, r=.60, l=.55, color=NIGHT)
    P.turret(-20.52, .24, kind="drum", face=-1, r=.53, guns=4, l=.42, tilt=0, color=NIGHT, out=[(0, -1.02), (.70, -.98), (.95, -.80), (1.0, -.50), (1.0, 0), (.99, .40), (.92, .74), (.74, .96), (.42, 1.06), (0, 1.09)], solid=(125, 235))
    P.bulge("fuselage", -12.35, 0, 2.3, 1.62, .13, nose=.42, flat=.55)

    # cockpit
    P.cockpit(-5.2, -2.42, .50, floor=.12, w0=.44, seat_at=[(-3.05, .62, .24), (-3.55, .60, -.25)], column="wheel", color="#4c5548", ribs=.5, rim=None, dash_h=.42)
    g = P.canopy([(-2.55, .53, .6, 1.70, 1.2, 3.2), (-3.0, .56, .6, 1.78, 1.2, 3.2), (-4.4, .55, .6, 1.76, 1.2, 3.0), (-5.2, .48, .6, 1.62, 1.15, 2.6), (-5.95, .34, .6, 1.15, 1.0, 2.2)], [(-5.95, 1.10), (-5.0, 1.07), (-2.5, 1.045)], -5.9, -2.62, hoops=[-3.05, -3.5, -3.95, -4.4, -4.85, -5.3], bars=[.40, .72], w=.032)
    P.add(windscreen((-1.92, .20, 1.045), [(-2.08, .38, 1.035), (-2.62, .53, 1.045)], (g, -2.62), .22, sill=1.045, mid=7, w=.036, frame=P.tint()), "canopy")

    # small things
    P.tail_wheel(-17.0, d=.72, w=.30, z=-1.22, lean=-10, color="#2b2c2d", style="disc")
    P.add(mast(.55, .10, 14).move(-6.35, 0, 1.13), "aerial")
    P.antenna((-6.48, 0, 1.68), (-17.2, 5.05, 2.60)).antenna((-6.48, 0, 1.68), (-17.2, -5.05, 2.60))
    P.add(pitot(.42, .16).rot("x", 78).move(-1.75, .74, .25), "aerial")
    P.add(lamp(.04, .16).move(-7.45, 15.42, 1.42), "lamps")
    P.add(lamp(.04, .16, "#1f6a38").move(-7.45, -15.42, 1.42), "lamps")
    return P.done()


def kangaroo(c="#c79a4e", e="#3a2a18"):
    """the squadron's nose art, facing the nose"""
    s = poly([(-.42, .40), (-.30, .50), (-.24, .47), (-.20, .36), (-.12, .22), (.06, .10), (.18, -.10), (.34, -.30), (.52, -.36), (.62, -.34), (.50, -.44), (.30, -.44), (.12, -.30), (.05, -.38), (-.10, -.46), (-.24, -.46), (-.06, -.38), (-.06, -.22), (-.14, -.08), (-.20, .06), (-.32, .02), (-.36, .08), (-.24, .16), (-.28, .32), (-.40, .34)], 4)
    return Art((e, grow(s, .025)), (c, s), (e, disc(.018, (-.31, .42))), w=1.15)


SHOW = dict(ground="air", anim="Bomber_IdleA")
