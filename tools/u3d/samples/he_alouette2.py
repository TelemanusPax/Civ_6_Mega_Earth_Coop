"""Sud Aviation Alouette II (SE 3130, SA 318) of the Ethiopian air force, about 1965. alouette2(...) can be painted for every other user."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from he_alouette import *

TOP = [(2.90, .95), (2.86, 1.12), (2.72, 1.36), (2.5, 1.56), (2.2, 1.73), (1.9, 1.85), (1.6, 1.925), (1.25, 1.955), (.98, 1.93), (.76, 1.85), (.60, 1.72), (.50, 1.55), (.46, 1.42)]
BOTTOM = [(2.90, .95), (2.87, .79), (2.74, .61), (2.5, .49), (2.0, .405), (1.4, .375), (.8, .38), (.46, .41)]
WIDTH = [(2.90, 0), (2.88, .20), (2.8, .38), (2.6, .575), (2.3, .70), (1.9, .775), (1.4, .80), (.9, .79), (.6, .755), (.46, .72)]


def lattice_tail(x0, x1, top, low, w0, w1, n=8, r=.019, mat="paint"):
    """open triangular boom with two upper and one lower tube; top, low: heights at x0 and x1; w0, w1: half widths"""
    X = np.linspace(x0, x1, n)
    q = lambda a, x: np.interp(x, (x1, x0), a[::-1])
    return lattice(lambda x: [(x, q((w0, w1), x), q(top, x)), (x, -q((w0, w1), x), q(top, x)), (x, 0, q(low, x))], X, r, mat, .55)


def alouette2(name, paint, crew_kw=None, men=2, metal="paint #4d5138 rough=.55 wear=.4", dark="paint #1d1f22 rough=.6 wear=.3", blade_mat="paint #2b2d2c rough=.6 wear=.2", tips="paint #c9a02a",
              tail_bands=((.30, .55, "paint #c9a02a"), (.55, .72, "paint #a8281e"), (.72, .905, "paint #d9d6ca")), guard_mat="paint #c9a02a rough=.45", seats="canvas #4a4c48", litters=False):
    """paint(cabin, tank, box): draws on the three canvases; litters: two stretchers in covers beside the cabin"""
    h = Heli(name, x=(2.90, -6.45), mast=(0, 2.52), tilt=1, turns="right", tail=(-5.55, .14, 1.68), body=(0, 1.2))
    f = hull(TOP, BOTTOM, WIDTH, widest=[(2.9, .95), (2, 1.0), (.46, .95)], kt=[(2.9, 2.0), (2, 2.3), (.9, 2.6), (.46, 2.8)], kb=[(2.9, 2.0), (2, 2.5), (.46, 3)], name=name, step=.09, inner="paint #3d4034 rough=.7")
    bar = block(z=(1.135, 1.175), x=(1.9, 9), r=0)
    front = poly([(3, .62), (2.32, .62), (2.26, 1.15), (2.10, 1.42), (1.86, 1.62), (1.55, 1.74), (1.30, 1.79), (1.30, 2.2), (3, 2.2)], "through", .03) - block(ay=(-1, .018), r=0) - bar
    roof = poly([(1.24, 1.80), (.74, 1.74), (.74, 2.2), (1.24, 2.2)], "through", .03)
    f.window(front | roof, frame=.014, high=.006, rim=metal, glass="pane")
    for s, v in ((1, "left"), (-1, "right")):
        d = poly([(2.255, .62), (1.32, .62), (1.32, 1.735), (1.56, 1.69), (1.84, 1.575), (2.06, 1.385), (2.205, 1.14)], v, .04)
        f.door(d, windows=(d + -.03) - block(z=(1.135, 1.175), r=0), inner=metal, frame=.012, rim=metal, extra=[latch(.09).xf(rot("x", -90 * s)).move(*(f.at(1.44, .72, v)[0] + (0, s * .004, 0)))])
        f.window(poly([(1.25, .64), (.66, .64), (.60, 1.0), (.63, 1.34), (.74, 1.56), (.95, 1.70), (1.25, 1.74)], v, .05), frame=.018, high=.007, rim=metal)
    tank = hull([(.44, 1.44), (-.36, 1.44)], [(.44, .42), (-.36, .42)], [(.44, .60), (-.36, .60)], kt=9, kb=9, name=name + "_tank", step=.10)
    box_ = hull([(-.52, 1.43), (-1.62, 1.41)], [(-.52, .56), (-.90, .62), (-1.62, .90)], [(-.52, .42), (-.9, .40), (-1.62, .22)], kt=8, kb=8, name=name + "_box", step=.10)
    paint(f, tank, box_)
    h.add(f).add(tank).add(box_)
    # ---- frame of tubes, deck, engine, mast
    T = lambda *p: tube(p, .019, 8, metal)
    for s in (1, -1):
        y = s * .56
        h.add([T((-.44, y, 1.46), (-.44, y, .40)), T((.40, s * .62, .44), (-.44, y, 1.40)), T((-.44, y, .44), (-1.62, s * .24, 1.42)), T((.44, s * .62, 1.46), (-.44, y, 1.46), (-1.66, s * .24, 1.45)), T((.44, s * .60, .42), (-.44, y, .42), (-1.62, s * .16, .90))])
        h.add([lathe([(.0, 0), (.055, 0), (.06, .02), (.06, .30), (.04, .33), (0, .33)], 14, "paint #7a7d74").move(-.62, s * .47, .62)])
    h.add([T((x, -.55, 1.46), (x, .55, 1.46)) for x in (.42, -.44)] + [tin(1.98, .62, .03, metal, .008).move(-.62, 0, 1.465)])
    h.add(lathe([(.21, 1.47), (.21, 1.56), (.16, 1.58), (.16, 1.72), (.185, 1.73), (.185, 1.78), (.12, 1.84), (.085, 1.98), (.085, 2.14), (0, 2.14)], 26, "paint #7f8890 rough=.45") + bolts(.172, 12, .007, 1.78))
    h.add([strut((x, s * .22, 1.48), (x * .5, s * .10, 2.02), .013, mat=metal, ends=.6) for x in (.20, -.24) for s in (1, -1)])
    rotor(h, 2.52, 2.12, 5.10, blade_mat, tips, .30)
    h.add(artouste(-.42, 1.84, 1.10, .19, .62, drop=-.02))
    h.add([cyl(.035, .32, 14, "forged", "x").move(-.45, 0, 1.84), tin(.20, .24, .22, "paint #6e716a rough=.5", .03).move(-.38, 0, 1.80), tin(.12, .16, .14, "alloy", .02).move(-.36, .20, 1.82), cyl(.08, .26, 18, metal, "y", .02).move(-.22, .20, 1.62), hose([(-.3, .3, 1.62), (-.5, .32, 1.66), (-.75, .22, 1.70)], .012), hose([(-.2, -.24, 1.52), (-.3, -.3, 1.7), (-.55, -.24, 1.86)], .015, "forged")])
    # ---- tail
    h.add(lattice_tail(-1.55, -5.40, (1.44, 1.655), (.90, 1.50), .24, .10, 9, .019, metal))
    h.add([tube([(-1.0, 0, 1.52), (-5.5, 0, 1.70)], .020, 10, "alloy")] + [tin(.05, .10, .07, metal, .01).move(x, 0, 1.52 + (-1 - x) * .04 - .03) for x in (-2.0, -3.0, -3.9, -4.8)])
    st = fin([((-4.55, .06, 1.52), (-4.95, .06, 1.52), .05), ((-4.55, .72, 1.52), (-4.92, .72, 1.52), .04)], name=name + "_st", paint=metal, step=.12)
    h.add(st).add([place(p, np.diag([1, -1, 1, 1])) for p, l in st.parts()], "hull")
    h.add(turned([(-.12, .0), (-.11, .06), (0, .085), (.08, .08), (.13, .04)], (-5.55, 0, 1.68), (-5.55, 1, 1.68), 22, paint=metal, step=.05, name="g90a"))
    h.tail(tail_rotor(2, .905, .175, .19, "yoke", blade_mat, tail_bands, .10, side=1, k=.8))
    h.add(guard([(-4.55, 0, 1.36), (-4.95, 0, 1.02), (-5.25, 0, .74), (-5.50, 0, .66), (-5.85, 0, .78), (-6.22, 0, 1.12), (-6.42, 0, 1.40), (-6.35, 0, 1.55), (-6.05, 0, 1.60), (-5.55, 0, 1.56)], .018, guard_mat, stays=[((-5.38, 0, 1.52), (-5.48, 0, .67)), ((-5.15, 0, 1.50), (-5.30, 0, .72))]))
    # ---- skids
    h.add(skids(2.95, -.95, 1.02, ((1.75, .42), (-.46, .44)), .038, .24, .50, .52, metal, .028))
    h.add([T((-.46, s * .50, .44), (.2, s * .96, .16)) for s in (1, -1)])
    # ---- cabin
    z = .56
    h.add([f.floor(z, (.50, 2.62), mat="paint #4d504e rough=.7 wear=.7")], "inside")
    for y in (-.38, .38):
        h.add(seat("sling", .46, seats, metal, .28, .52).move(1.52, y, z + .28), "inside")
        h.add([cyclic(.46, .10).move(1.98, y, z), pedals(.17).move(2.28, y, z + .09), collective(.45).move(1.50, y + .26, z + .08)], "inside")
    h.add([bench(1.35, seats, metal, .32, .46).move(.98, 0, z + .32), dash(.62, .34, 6, 4, .16).move(2.36, 0, z + .30), console(.32, .24, .28, .03).move(2.40, 0, z)], "inside")
    kw = {**dict(helmet="headset", helmet_mat="cotton #4a4d38", suit="cotton #575a40 dirt=.15", vest=None, harness=True), **(crew_kw or {})}
    for i, y in enumerate((-.38, .38)[:men]):
        h.add(crew("pilot", seed=21 + i, turn=(10, -16)[i], detail=.75, lean=9, **kw).move(1.54, y, z + .28), "crew")
    if litters:
        for s in (1, -1):
            h.add([hull([(1.9, .74), (1.75, .92), (1.2, .98), (.2, .94), (-.1, .74)], [(1.9, .74), (1.75, .66), (.2, .66), (-.1, .74)], [(1.9, 0), (1.75, .20), (1.2, .27), (.2, .25), (-.1, 0)], paint=metal, name=name + "_lit%d" % s, step=.1)], where=(0, s * 1.10, 0))
    # ---- small things
    h.add([lathe([(.0, 1.99), (.32, 1.985), (.34, 1.97), (.32, 1.965), (0, 1.97)], 30, metal).move(1.20), lathe([(.03, 1.93), (.03, 1.98)], 10, metal).move(1.2), beacon("#c02018", .035, .09).move(1.20, 0, 1.985)])
    h.add([pitot(.36).move(2.45, .16, 1.60 - .02), whip(.8, lean=(-.3, 0)).move(-2.4, .05, 1.48), lamp(.08, metal, lit=.4).rot("y", 12).move(2.55, .22, .44), lamp(.08, metal, lit=.4).rot("y", 12).move(2.55, -.22, .44)])
    h.add([f.on(nav_light(c, mat=metal), 1.9, .54, v) for c, v in (("#c02018", "left"), ("#1f8a3a", "right"))] + [f.on(wiper(.36, turn=70), .24, 1.25, "front", lift=.010)])
    h.add([f.on(handle(.14), 1.10, .56, v) for v in ("left", "right")])
    h.point(exhaust=(-2.2, 0, 1.9), FX_Hitloc_01=(2.4, 0, 1.0), FX_Hitloc_05=(-2.6, 0, 1.3), FX_Hitloc_07=(-5.4, .1, 1.6))
    return h


def lines2(f, tank, box_):
    """panel lines and rivets of the Alouette II"""
    c = f.canvas
    c.rivets(f.trace([(2.35, .58), (.55, .58)]), pitch=.04).line(abs(plane((1.29, 0, 0), (1, 0, 0)) & block(z=(0, .62), r=0))).line(f.trace([(2.6, .50), (.5, .45)]))
    for s, q in ((tank, (rect(-.22, .60, .28, 1.05, r=.04), rect(-.22, 1.12, .28, 1.38, r=.03))), (box_, (rect(-1.35, .95, -.72, 1.32, r=.04),))):
        for p in q:
            s.canvas.panel(p, fasteners=12)
        s.canvas.rivets(rect(-1.55, .72, -.56, 1.40, r=.02) if s is box_ else rect(-.33, .46, .40, 1.41, r=.02), side=0, pitch=.04)


def ethiopia(code="702"):
    def paint(f, tank, box_):
        for s in (f, tank, box_):
            s.canvas.base("#4d5138", .52, fade=.35, dirt=.4, streak=.3, chips=.35, soil="#8a6a48")
        lines2(f, tank, box_)
        f.canvas.text("ETHIOPIAN AIR FORCE", 1.45, .485, .075, "#dcd9cc", stroke=.16, width=.62)
        tank.canvas.text(code, .04, 1.25, .20, "#dcd9cc", stroke=.16, width=.6)
        box_.canvas.mark("ethiopia", -1.06, 1.12, .34)
        box_.canvas.soot([(-1.2, 0, 1.45), (-1.62, 0, 1.40)], .2, .3, .5)
    return paint


def build(**a):
    return alouette2("AlouetteII", ethiopia()).figure(ground="dry")
