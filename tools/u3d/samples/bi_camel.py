"""BRITAIN_BI: Sopwith F.1 Camel of 1917-18 (D1851 'X' of 70 Squadron)"""
from kit.plane import *

DOPE, LINEN, PLY = "#43392a", "#b3a07a", "#a5552a"


def build():
    P = Plane("Camel", "BiplaneA", length=5.72)
    P.scheme(top=DOPE, under=LINEN, finish="cloth", low=.0, rough=.7, dirt=.45, fade=.25, wear=0, spec=.18)
    P.scheme("cowl", top="#35312c", under="#35312c", rough=.32, spec=.4, wear=.35)
    ribs = np.linspace(.35, 4.05, 12)

    # body
    h = P.fuselage([(-.64, .475, -.475, .475, 0, 2, 2), (-.80, .465, -.465, .50, 0, 2.3, 2.4), (-1.15, .43, -.44, .56, .02, 2.6, 3.5), (-1.45, .425, -.435, .61, .04, 2.3, 4.5), (-1.75, .42, -.43, .57, .05, 2.2, 5), (-2.35, .39, -.40, .47, .05, 2.2, 6),
                    (-3.2, .30, -.33, .33, .03, 2.2, 7), (-4.2, .175, -.24, .21, .0, 2.4, 7), (-5.0, .05, -.165, .115, -.02, 2.4, 7), (-5.15, .022, -.15, .10, -.02, 2.4, 7)])
    P.hull("cowl", [(-.70, .487, -.487, .487), (-.50, .49, -.49, .49), (-.32, .485, -.485, .485), (-.235, .465, -.465, .465), (-.185, .425, -.425, .425), (-.17, .375, -.375, .375)], caps=(False, False), nx=30)
    P.mouth("cowl", .012, .52, taper=1.2)
    P.mouth("cowl", .008, .05, rear=True, end=False)

    # wings and tail
    P.wing("upper", [(0, -.80, 1.37, 1.08, 1.5), (4.265, -.80, 1.37, 1.08, 1.5)], foil="raf15", tip=.55, tip_k=2.4, tip_x=.25, ribs=ribs, sag=.010, scallop=.02, flaps=[("aileron", 2.55, 4.0, .78, 0)])
    P.wing("lower", [(0, -1.26, 1.37, -.42, 1.5), (.45, -1.26, 1.37, -.42, 1.5), (4.265, -1.26, 1.37, -.09, 1.5)], foil="raf15", tip=.55, tip_k=2.4, tip_x=.25, ribs=ribs, sag=.010, scallop=.02, flaps=[("aileron", 2.55, 4.0, .78, 0)])
    P.wing("tail", [(0, -4.30, 1.02, .10), (1.25, -4.52, .80, .10)], foil="0005", tip=.45, tip_k=2.2, tip_x=.3, flaps=[("elevator", .03, 1.25, (-4.95, -4.95), 0)])
    P.fin("fin", [(-.20, -5.10, .20), (-.12, -5.06, .45), (.05, -4.98, .64), (.13, -4.62, 1.05), (.30, -4.70, 1.02), (.5, -4.83, .88), (.68, -5.00, .66), (.76, -5.12, .46), (.81, -5.32, .10)], foil="0005", smooth=True, flaps=[("rudder", -.20, .80, (-5.17, -5.17), 0, "Rudder")])
    P.cut("upper", prism([(-1.28, -.17), (-1.28, .17), (-1.78, .17), (-1.78, -.17)], .9, 1.4, "ash #7a5a34", round=.03))

    # skin
    P.zone("fuselage", "metal", "#4a4238", -1.16, 0, rough=.45)
    P.zone("fuselage", "ply", PLY, -2.18, -1.16)
    P.cloth("fuselage", [-2.22, -2.75, -3.3, -3.85, -4.4, -4.9], along=[.33, .66])
    P.lines("fuselage", [[(-1.16, 0), (-1.16, 1)], [(-2.18, 0), (-2.18, 1)], [(-1.62, .36), (-1.62, 1)], [(-.92, .1), (-.92, .9)]], screws=.09)
    for w in ("upper", "lower"):
        P.cloth(w, ribs, along=[.06])
    P.cloth("tail", [.3, .6, .9], along=[.05])
    P.cloth("fin", [.2, .45], width=.03)
    P.mark(text("X", "#d8d5c8"), "fuselage", x=-2.50, z=.0, size=.52)
    P.mark("raf_ww1", "fuselage", x=-3.12, z=.0, size=.54)
    for i in range(3):
        P.mark(Art(("#d8d5c8", rect(.16, 1))), "fuselage", x=-3.70 - .13 * i, z=-.01, size=.40, turn=8)
    P.mark(text("D1851", "#d8d5c8"), "fin", x=-4.93, z=.30, size=.13)
    for i, c in enumerate(("#26365c", "#d8d5c8", "#9c302a")):
        P.mark(Art((c, rect(.21, 2))), "fin", x=-5.27 - .2 * i, z=.3, size=.95)
    P.mark("raf_ww1", "upper.top", y=3.45, c=.45, size=1.05)
    P.mark("raf_ww1", "lower.bot", y=3.45, c=.45, size=1.05)

    # engine and guns
    P.add(rotary(.445).move(-.27, 0, 0), "engine", "Propeller")
    P.prop(-.09, d=2.59, blades=2, shape="wood", chord=.165, pitch=.95, angle=35)
    P.add(gun("vickers").move(-.78, .115, .56), "guns", both=True)
    for b, s in (("FX_GunLeft", 1), ("FX_GunRight", -1)):
        P.bone(b, -.78, s * .115, .575)

    # cockpit
    P.cockpit(-2.36, -1.72, .27, floor=-.33, w0=.23, seat_at=(-2.12, -.17), crew="ww1", color="#a07846", rim="leather", sight=False, rest=False, console=False, dash_h=.3)

    # struts, wires, gear
    P.bay(2.87, inner=(.62, .44), c=(.12, .67), mat="ash #a86430")
    P.cabane([(-1.0, .36), (-1.80, .33)], c=(.12, .67), y=.62, mat="ash #a86430")
    P.axle_gear([(-.82, .30), (-1.62, .33)], (-.98, .71, -1.13), .70, .09, color="#4b4234", mat="ash #2f2a22")
    P.skid(-4.72, l=.48, drop=.25)
    P.add(join([cyl(.024, .66, 16, "blued", "x", .002), cyl(.030, .05, 16, "blued", "x", .003), cyl(.030, .05, 16, "blued", "x", .003).move(.61, 0, 0)] + [box(.02, .02, .09, "steel", .003).move(q, 0, -.05) for q in (.14, .46)]).move(-1.58, 0, .735), "guns")
    P.cables([((-2.45, .36, .10), (-4.96, .42, .19)), ((-2.45, .37, -.02), (-4.96, .42, .02)), ((-3.0, .33, .02), (-5.19, .10, .06))])
    P.add(join([wire((-4.75, .0, .55), (-4.80, .80, .13)), wire((-4.95, .02, -.14), (-4.80, .80, .09))]), "struts", both=True)
    return P.done()


SHOW = dict(ground="air", anim="Biplane_IdleA")
