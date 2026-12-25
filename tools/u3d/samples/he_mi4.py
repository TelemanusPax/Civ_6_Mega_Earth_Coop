"""Mil Mi-4AV of the Soviet air force, about 1968: gun gondola, rocket pods on outriggers, clamshell doors. mi4(...) can be painted and equipped for every other user (Z-5 too, see GUIDE_heli.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.heli import *
from kit import livery as lv

TOP = [(4.12, 2.18), (4.07, 2.46), (3.92, 2.75), (3.62, 3.04), (3.2, 3.30), (2.75, 3.52), (2.36, 3.68, 0), (2.02, 4.24), (1.84, 4.40), (1.55, 4.51), (1.1, 4.57), (.6, 4.58), (.1, 4.54), (-.4, 4.45), (-.9, 4.31), (-1.4, 4.16), (-1.9, 4.05), (-2.5, 4.01), (-4, 4.0), (-6, 3.97), (-8, 3.93), (-10, 3.89), (-11.2, 3.87), (-12.0, 3.84)]
BOTTOM = [(4.12, 2.18), (4.07, 1.92), (3.93, 1.68), (3.65, 1.49), (3.2, 1.35), (2.7, 1.28), (2.0, 1.24), (1, 1.22), (0, 1.22), (-1.5, 1.22), (-2.4, 1.24), (-3.0, 1.30), (-3.5, 1.42), (-3.95, 1.64), (-4.28, 1.96), (-4.48, 2.34), (-4.60, 2.72), (-4.72, 2.98), (-4.95, 3.08), (-5.5, 3.13), (-7, 3.24), (-9, 3.39), (-11.2, 3.57), (-12.0, 3.68)]
WIDTH = [(4.12, 0), (4.10, .24), (4.02, .45), (3.85, .63), (3.55, .79), (3.1, .90), (2.5, .97), (1.6, 1.02), (.6, 1.05), (-.6, 1.075), (-2, 1.08), (-3, 1.05), (-3.5, 1.0), (-4.0, .89), (-4.4, .75), (-4.8, .58), (-5.3, .505), (-6.6, .44), (-8, .36), (-9.5, .28), (-11.2, .16), (-12.0, .08)]
SCREEN = [(.035, 3.66), (.50, 3.62), (.62, 4.18), (.50, 4.30), (.035, 4.36)]
DOOR = (-2.30, 1.40, -1.32, 3.02)
HOLDS = ((.62, 2.55), (-.36, 2.55))                             # portholes


def mi4(name, paint, gondola=True, arms=False, door="closed", clamshell="closed", square=False, crew_kw=None, men=2, metal="paint #56603f rough=.55 wear=.45", dark="paint #20221f rough=.65 wear=.3", blade_mat="paint #26281f rough=.6 wear=.2", tips="paint #b9962a",
        belly_mat=None, tail_blade="paint #3a3d30 rough=.55 wear=.2", inside="quilt #6d7a70", seats="leather #3a3026 rough=.6", scoops=True):
    """paint(hull, fin, stabiliser, gondola, scoop): draws on the canvases. arms: two rocket pods on an outrigger at each side; door: closed, open (left cabin door slid back); clamshell: closed, open;
    square: the square windows of the passenger version (Mi-4P); belly_mat: paint of the landing gear"""
    gear = belly_mat or metal
    h = Heli(name, x=(4.12, -13.75), mast=(0, 5.05), tilt=3, turns="right", tail=(-13.42, -.36, 5.50), body=(0, 2.4))
    f = hull(TOP, BOTTOM, WIDTH, widest=[(4.12, 2.18), (3, 2.30), (1, 2.45), (-2, 2.5), (-4, 2.75), (-4.8, 3.45), (-12, 3.76)], kt=[(4.12, 2), (3, 2.1), (2, 2.5), (1, 2.7), (-1, 2.5), (-3, 2.3), (-5, 2.05), (-12, 2)], kb=[(4.12, 2), (3, 2.2), (1.5, 2.9), (-2, 3.2), (-3.5, 2.8), (-4.8, 2.1), (-12, 2)],
             lean=[(4.12, 0), (2.6, .04), (1.8, .16), (.6, .15), (-1, .08), (-3, 0), (-12, 0)], bow=[(4.12, 0), (2.7, .05), (2.2, .30), (1.7, .22), (1.2, 0), (-12, 0)], name=name, inner=inside, step=.15, ppm=190)
    two = lambda p, r=.05: poly(p, "front", r) | poly([(-a, b) for a, b in p], "front", r)
    f.window(two(SCREEN) & block(x=(1.6, 2.6), r=0), frame=.026, high=.009, rim=metal)
    for s, v in ((1, "left"), (-1, "right")):
        f.window(poly([(2.08, 3.64), (1.52, 3.60), (1.52, 4.23), (1.74, 4.25)], v, .05) & block(ay=(.50, 3), r=0), frame=.022, high=.008, rim=metal)
        f.window(poly([(1.42, 3.62), (.86, 3.62), (.86, 4.18), (1.42, 4.22)], v, .05), frame=.026, high=.012, rim=metal)
        for x, z in () if square else HOLDS:
            f.window(disc(x, z, .175, v), frame=.045, high=.012, rim=metal)
        for x in np.arange(1.0, -1.2, -.50) if square else ():
            f.window(rect(x - .17, 2.32, x + .17, 2.74, v, .06), frame=.030, high=.009, rim=metal)
        x0, z0, x1, z1 = DOOR
        d = rect(x0, z0, x1, z1, v, .09)
        w = rect(-1.98, 2.32, -1.64, 2.74, v, .06) if square else disc((x0 + x1) / 2, 2.55, .175, v)
        if s > 0:
            f.door(d, windows=w, inner=inside, frame=.04, rim=metal, off=door == "off", move=slide(-1.02, .10, 4, (x0, 1, 0)) if door == "open" else None, seal=.025 if door == "open" else 0, extra=[handle(.18).xf(rot("x", -90)).move(*(f.at(-1.44, 2.10, v)[0]))])
            f.strip(f.trace([(-1.25, 3.08), (-3.30, 3.08)], v), .035, .022, metal)
        else:
            f.window(w, frame=.045, high=.012, rim=metal)
        # intake slots of the engine cooling, exhaust stub
        for i, x in enumerate((2.98, 2.70)):
            for y0, y1 in ((.07, .25), (.29, .47), (.51, .68)):
                f.hole(poly([(x, s * y0), (x + .21, s * y0), (x + .21 - .03, s * y1), (x - .03, s * y1)], "top", .025), .012, .006, metal, .06)
    for y in (-.21, -.07, .07, .21):
        f.hole(rect(y - .042, 2.34, y + .042, 2.80, "front", .03), .012, .008, metal, .06)
    rear = block(x=(-9, -2.95), z=(0, 3.03), r=.08)
    if clamshell == "open":
        for s in (1, -1):
            f.door(rear & block(y=(0, 3) if s > 0 else (-3, 0), r=.01), inner=inside, move=swing((-2.95, s * 1.05, 0), (-2.95, s * 1.05, 1), -s * 118))
    if clamshell == "open" or door != "closed":
        f.ribs(np.arange(.9, -2.8, -.52), .05, .05).ribs([-2.88], .08, .08, metal)
    fin_ = fin([((-10.85, 0, 3.66), (-11.95, 0, 3.66), .20), ((-11.25, 0, 3.98), (-12.22, 0, 3.80), .20), ((-12.55, 0, 5.06), (-13.22, 0, 4.86), .17), ((-13.05, 0, 5.48), (-13.66, 0, 5.40), .19)], name=name + "_fin", step=.12, ppm=160)
    stab = fin([((-9.72, .10, 3.63), (-10.42, .10, 3.63), .085), ((-9.80, 1.10, 3.63), (-10.38, 1.10, 3.63), .06)], name=name + "_stab", step=.12, ppm=160)
    gond = hull([(1.98, 1.12), (1.90, 1.27), (0, 1.27), (-.28, 1.27)], [(1.98, 1.12), (1.93, .92), (1.72, .79), (1.3, .74), (.35, .74), (.05, .84), (-.28, 1.16)], [(1.98, 0), (1.94, .22), (1.7, .40), (1.2, .45), (.3, .44), (-.28, .30)], widest=1.06, kt=5, kb=2.8, name=name + "_gond", step=.10, ppm=160)
    scoop = turned([(0, .20), (.015, .245), (.06, .268), (.25, .275), (.55, .25), (.85, .15), (1.02, .03)], (1.72, .98, 2.86), (0, .98, 2.86), 48, name=name + "_scoop", step=.09, ppm=160)
    if gondola:
        gond.window(poly([(1.86, .93), (1.60, .86), (1.42, .86), (1.42, 1.10), (1.88, 1.10)], "both", .03) | rect(.95, .90, 1.30, 1.08, "both", .04), frame=.018, rim=metal)
    paint(f, fin_, stab, gond, scoop)
    h.add(f).add(fin_).add(stab)
    M = np.diag([1, -1, 1, 1])
    h.add([place(p, M) for p, l in stab.parts()], "hull")
    if gondola:
        h.add(gond)
        g = gun("a127", can=None, rear="none", belted=False).rot("y", 6)
        h.add(g.move(2.02, 0, .93), "guns").add(ball(.10, "rubber", 16, (.8, 1, 1)).move(1.93, 0, .96))
    if scoops:
        for p, l in scoop.parts():
            h.add([p, place(p, M)], l)
        h.add([lathe([(0, .10), (.10, .09), (.20, .0)], 24, "soot", "x").rot("y", 180).move(1.74, s * .98, 2.86) + join([box(.012, .40, .012, metal).move(1.725, s * .98, 2.86 + k) for k in (-.10, 0, .10)]) for s in (1, -1)])
    h.add([box(.02, 1.55, 1.5, "soot").move(2.32, 0, 2.55), box(1.2, 1.3, .02, "soot").move(2.9, 0, 2.62)], "inside")          # black space behind the grilles
    for s in (1, -1):
        h.add(exhaust([(2.70, s * .52, 1.42), (2.86, s * .58, 1.24), (2.92, s * .60, 1.06), (2.88, s * .61, .94)], .085, flare=1.1, cone=False))
    # ---- rotors
    t, x = head_hinged(4, 5.05, 4.50, e1=.19, e2=.44, root=1.30, k=1.15, mast=.075, damper="drum", cap="dome", ring_r=.26, mat="paint #4a4e44 rough=.5 wear=.4", dark="park")
    b = blade(1.30, 10.5, [(1.3, .54), (4, .54), (10.5, .52)], .12, -5, 7, 1.6, -.10, blade_mat, bands=[(10.12, 10.5, tips)], doubler=1.4, cut=(1.2, .35), n=30).move(0, 0, 5.05)
    h.main(t + star(b, 4), x)
    h.add(lathe([(.42, 4.42), (.42, 4.55), (.36, 4.60), (.20, 4.62), (.12, 4.62)], 32, metal) + bolts(.39, 16, .010, 4.585))
    h.tail(tail_rotor(3, 1.80, .26, .36, "star", tail_blade, [(1.62, 1.80, tips)], .34, side=-1, k=1.35))
    h.add(turned([(-.20, 0), (-.18, .10), (-.05, .145), (.10, .13), (.24, .09), (.30, .05)], (-13.42, .06, 5.46), (-13.42, -1, 5.46), 26, paint=metal, step=.07, name="g90"))
    # ---- landing gear
    for s in (1, -1):
        w = V(-1.20, s * 1.91, .40)
        i = w - (0, s * .20, 0)
        h.add(wheel(.40, .23, .50, gear, "ribs").xf(np.diag([1, s, 1])).move(w))
        top = f.touch(-.92, s * 1.08, 3.02)
        h.add([oleo(top, i + (0, 0, .05), .052, .60, (-.10, 0, 0), gear), strut(f.touch(.30, s * .72, 1.24), i, .040, mat=gear), strut(f.touch(-2.35, s * .72, 1.26), i, .034, mat=gear), cyl(.035, .30, 14, "forged", "y").move(w - (0, .15, 0)), tin(.22, .10, .22, gear, .02).move(top + (0, s * .02, 0))])
        w = V(2.55, s * .765, .24)
        k = V(2.62, s * .66, 1.42)
        fork = V(2.62, s * .70, .46)
        h.add([wheel(.24, .13, .52, gear, kind="plain").xf(np.diag([1, s, 1])).move(w), oleo(k, fork, .036, .58, None, gear), cyl(.022, .20, 12, "forged", "y").move(w - (0, .10, 0))] + [strut(fork + (0, e * .088, 0), w + (0, e * .088, 0), .018, 1.6, gear, 0, (0, 0, 1)) for e in (1, -1)] + [tin(.07, .22, .05, gear, .01).move(fork)])
        h.add([strut((2.62, s * .68, .86), f.touch(1.72, s * .62, 1.25), .022, mat=gear), strut((2.62, s * .67, 1.02), f.touch(3.30, s * .30, 1.36), .018, mat=gear)])
    h.add([tube([(2.62, -.68, .92), (2.62, .68, .92)], .020, 10, gear), tube([(2.62, -.66, 1.22), (2.62, .68, .95)], .014, 8, gear)])
    # ---- outriggers with rocket pods
    if arms:
        for s in (1, -1):
            a, b_ = V(-.15, s * 1.85, 1.72), V(-1.35, s * 1.85, 1.72)
            tb = lambda p, q, r=.026: strut(p, q, r, mat="paint #6b6a35 rough=.5 wear=.4", ends=.6)
            h.add([tb(f.touch(.40, s * 1.02, 1.62), a), tb(f.touch(.40, s * 1.02, 2.85), a), tb(f.touch(-1.12, s * 1.06, 1.62), b_), tb(f.touch(-.62, s * 1.06, 3.12), b_), tb(a, b_, .032), tb(f.touch(-1.12, s * 1.06, 1.62), a, .018), tb(f.touch(.40, s * 1.02, 2.85), b_, .018)], "guns")
            h.add([tin(1.0, .09, .10, "paint #6b6a35 rough=.5 wear=.4", .012).move(-.75, y, 1.66) for y in (s * 1.62, s * 2.08)] + [tube([(-.75, s * 1.55, 1.72), (-.75, s * 2.15, 1.72)], .03, 10, "paint #6b6a35")], "guns")
            h.add([pod(16, 1.70, .325, .062, "alu rough=.42 wear=.3 tarnish=.4", "cone", tip="paint #5a5f4a").move(-.72, y, 1.42) for y in (s * 1.62, s * 2.08)], "guns")
        h.point(rockets=(.2, 1.85, 1.42))
    # ---- inside
    zc = 2.98
    h.add([f.floor(1.42, (-2.85, 2.25), mat="paint #6a7068 rough=.6 wear=.6"), f.floor(zc, (.35, 2.24), mat=dark), f.wall(.36, (1.42, 5), mat=inside)], "inside")
    if clamshell == "open" or door != "closed":
        for s in (1, -1):
            h.add(bench(2.6, "canvas #6b6d4f", "alloy", .42, .5).rot("z", -90 * s).move(-.6, s * .55, 1.84), "inside")
    for y in (-.42, .42):
        h.add([seat("bucket", .46, seats, "paint #59645c", .30, .58).move(1.18, y, zc + .30), cyclic(.52, .12).move(1.64, y, zc), collective(.48).move(1.18, y + .27, zc + .10), pedals(.18).move(1.96, y, zc + .10)], "inside")
    h.add([dash(1.25, .40, 9, 3, .18).move(2.02, 0, zc + .32), console(.45, .24, .34, .05).move(2.02, 0, zc)], "inside")
    kw = {**dict(helmet="leather", helmet_mat="leather #2b2019", suit="cotton #4d5240 dirt=.15", vest=None, gloves="leather #2a221b", visor=None), **(crew_kw or {})}
    for i, y in enumerate((.42, -.42)[:men]):
        h.add(crew("pilot", seed=31 + i, turn=(14, -8)[i], detail=.5, lean=9, **kw).move(1.20, y, zc + .30), "crew")
    # ---- small things
    st = strut
    h.add([st((-9.95, s * .16, 3.40), (-10.60, 0, 2.50), .020, mat=gear, ends=0) for s in (1, -1)] + [st((-10.75, 0, 3.50), (-10.60, 0, 2.50), .022, mat=gear, ends=0), tin(.20, .07, .035, "forged", .012).move(-10.60, 0, 2.49)])
    h.add([tube([(x, 0, z), (x, 0, z - .20)], .010, 8, metal) + tube([(x, -.18, z - .20), (x, .18, z - .20)], .009, 6, metal) for x, z in ((-6.2, 3.18), (-8.3, 3.34))])
    h.add([tube([(-3.10, .10, 4.0), (-3.42, .10, 4.55)], .013, 8, "paint #2b2d28"), tube([(-3.42, .10, 4.55), (.05, .30, 4.56)], .003, 4, "iron"), tube([(-3.42, .10, 4.55), (-11.7, 0, 4.40)], .003, 4, "iron"), beacon("#c02018", .05, .09).move(-4.2, 0, 4.0), whip(.9, lean=(-.3, 0)).move(-1.8, -.2, 4.07)])
    h.add([f.on(nav_light(c, mat=metal), -.62, 1.42, v) for c, v in (("#c02018", "left"), ("#1f8a3a", "right"))] + [nav_light("#e8e4d4", .024, .06, metal).rot("y", -90).move(-13.66, 0, 5.36)])
    h.add([f.on(handle(.24, .06, .010), x, z, "left") for x, z in ((1.22, 3.02), (1.40, 2.28), (-1.05, 3.00))] + [f.on(step_plate(.24, .10, .05, metal), x, z, v) for x, z in ((1.30, 1.95), (1.30, 2.55)) for v in ("left", "right")])
    h.add([f.on(pitot(.40), 2.30, s * .60, "top") for s in (1, -1)] + [f.on(wiper(.40, turn=70), s * .28, 3.72, "front", lift=.012) for s in (1, -1)] + [lamp(.10, metal, lit=.4).rot("y", 10).move(3.55, 0, 1.44), lamp(.08, metal, lit=.4).move(3.86, .22, 1.62)])
    a = f.touch(-1.35, 1.05, 1.42), f.touch(-2.25, 1.05, 1.42)
    h.add(tube(path([a[0], (-1.40, 1.16, .92), (-1.45, 1.18, .88), (-2.15, 1.18, .88), (-2.20, 1.16, .92), a[1]], 20), .014, 8, gear))      # boarding step
    h.point(exhaust=(2.9, .6, .9), guns=(3.1, 0, .85), FX_Hitloc_01=(3.6, 0, 2.3), FX_Hitloc_05=(-4, 0, 3), FX_Hitloc_07=(-12.9, 0, 5))
    return h


def lines_of(f, fin_, stab, gond, scoop):
    """panel lines and rivets every Mi-4 has"""
    c = f.canvas
    X = lambda x: plane((x, 0, 0), (1, 0, 0))
    c.line(abs(X(3.42)), w=.010, depth=1.2).rivets(X(3.42), side=.03, pitch=.06, r=.006).line(abs(X(2.36) & block(z=(0, 3.55), r=0)) & block(x=(2.2, 2.6), r=0))
    c.line(abs(plane((0, 0, 0), (0, 1, 0)) & block(x=(2.4, 4.2), r=0)) & block(x=(2.4, 4.2), r=0)).line(f.trace([(4.0, 2.42), (2.40, 2.62)])).line(f.trace([(3.40, 1.80), (2.40, 1.70)]))
    for x in (.36, -.86, -4.86):
        c.line(abs(X(x))).rivets(X(x), side=.022).rivets(X(x), side=-.022)
    c.line(f.trace([(2.36, 3.52), (.36, 3.38), (-2.6, 3.20), (-4.8, 3.42)])).rivets(f.trace([(2.30, 3.48), (.36, 3.34), (-2.6, 3.16), (-4.8, 3.38)]), pitch=.045)
    c.rivets(f.trace([(2.30, 2.02), (-3.6, 1.98)]), f.trace([(2.30, 1.42), (-2.9, 1.40)]), pitch=.045)
    for x in np.arange(-5.4, -11.0, -.55):
        c.rivets(X(x), side=0, pitch=.036)
    c.line(abs(X(-8.1)), abs(X(-10.9)))
    for k in (.2, .5, .8):
        c.rivets(f.trace([(x, np.interp(x, (-11, -5), (3.55, 3.09)) * (1 - k) + np.interp(x, (-11, -5), (3.87, 3.985)) * k) for x in np.linspace(-5, -10.9, 8)]), pitch=.04)
    rear = block(x=(-9, -2.95), z=(0, 3.03), r=.08)
    c.line(rear, w=.010, depth=1.2).rivets(rear, side=.04, pitch=.05).line(abs(plane((0, 0, 0), (0, 1, 0)) & block(x=(-4.9, -2.95), z=(0, 3.03), r=0)) & (rear + -.01), w=.012, depth=1.4)
    c.rivets(X(-3.75) & block(z=(0, 3), r=0), pitch=.045)
    c.panel(rect(2.42, 1.88, 3.30, 2.50, r=.06), fasteners=14).panel(rect(1.62, 1.62, 2.24, 2.36, r=.05), fasteners=12).panel(rect(-.10, 1.52, .26, 1.86, r=.04), fasteners=8).panel(rect(-2.80, 2.20, -2.45, 2.62, r=.04), fasteners=8).panel(rect(-.95, 3.30, .25, 3.92, r=.06), fasteners=16)
    c.area(rect(1.72, 1.98, 1.92, 2.26, r=.02), "#141513", rough=.8)
    c.panel(rect(DOOR[0], DOOR[1], DOOR[2], DOOR[3], "right", .09), rivets=False)
    k = fin_.canvas
    for a in (.25, .55, .85, 1.15, 1.45):
        k.rivets(plane((-11.4 - a * 1.0, 0, 3.7 + a * 1.1), (-.70, 0, .72)), side=0, pitch=.036)
    k.line(fin_.trace([(-11.55, 3.75), (-13.35, 5.40)]))
    for y in (.4, .7, 1.0):
        stab.canvas.rivets(plane((0, y, 0), (0, 1, 0)), side=0, pitch=.036)
    gond.canvas.rivets(plane((.62, 0, 0), (1, 0, 0)), side=0, pitch=.04).line(gond.trace([(1.7, 1.17), (-.2, 1.19)]))


def soviet(number="35", camo=True):
    def paint(f, fin_, stab, gond, scoop):
        under = "#8b9ca0"
        for s in (f, fin_, stab, gond, scoop):
            s.canvas.base("#5a6e3c", .55, fade=.35, dirt=.38, streak=.38, chips=.4, soil="#6e5c42", low=(1.2, 2.0))
            if camo:
                s.canvas.camo([("#3f4834", lv.blotches(2.3, .47, 4, (1.35, 1)))], .06)
        f.canvas.area(block(z=(0, 1.36), x=(-4.6, 9), r=0) | (block(x=(-13, -4.0), r=0) & F(lambda P, N: N[..., 2] + .45, 0)), under, .10)
        gond.canvas.base(under)
        stab.canvas.area(F(lambda P, N: N[..., 2] + .2, 0), under, .02)
        lines_of(f, fin_, stab, gond, scoop)
        c = f.canvas
        c.mark("soviet", -3.62, 2.42, .86).text(number, -.95, 3.62, .58, "#d8b43a", stroke=.17, width=.62, gap=.2)
        f.canvas.mark("soviet", -6.9, 3.60, .42)
        c.soot([(2.86, .62, 1.35), (1.4, .85, 1.32), (-.6, .9, 1.30)], .10, .30, .8).soot([(2.86, -.62, 1.35), (1.4, -.85, 1.32), (-.6, -.9, 1.30)], .10, .30, .8)
        c.soot([(0, 0, 4.6), (-1.6, 0, 4.15), (-4.0, .1, 4.0)], .25, .4, .35).soot([(1.6, .95, 2.75), (.6, 1.05, 2.5)], .05, .2, .45, "#241b12", .4)
        c.bare(rect(*DOOR, "left", .09), .35, reach=.05).bare(block(x=(3.42, 9), r=0), .2, reach=.03)
    return paint


def build(**a):
    return mi4("Mi-4", soviet(), arms=True).figure()
