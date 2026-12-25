"""Bell UH-1D/H "Huey", US Army, Vietnam 1967: doors open, two M60D door gunners. huey(...) can be painted for every other user of the type (see GUIDE_heli.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.heli import *
from kit import livery as lv

TOP = [(3.64, 1.15), (3.56, 1.35), (3.42, 1.50), (3.25, 1.585), (3.04, 1.64, 0), (2.50, 2.23), (2.35, 2.29), (2.0, 2.30), (1.5, 2.28), (1.0, 2.25), (.5, 2.22), (0, 2.19), (-.7, 2.15), (-1.2, 2.08), (-1.8, 1.97), (-2.42, 1.80), (-3.0, 1.755), (-5, 1.80), (-7.5, 1.87), (-7.95, 1.85)]
BOTTOM = [(3.64, 1.15), (3.6, 1.0), (3.4, .85), (3.2, .74), (3.0, .68), (2.8, .645), (2.5, .59), (2.0, .54), (1.5, .49), (1.0, .46), (.5, .44), (0, .43), (-.5, .45), (-1, .50), (-1.5, .56), (-2, .64), (-2.55, .83), (-3.5, .92), (-5, 1.14), (-6, 1.3), (-7.5, 1.57), (-7.95, 1.68)]
WIDTH = [(3.64, 0), (3.62, .3), (3.58, .42), (3.3, .72), (3.0, .90), (2.7, .96), (2.3, 1.0), (1.85, 1.06), (1.6, 1.12), (1.3, 1.2), (.8, 1.28), (.1, 1.30), (-.5, 1.23), (-1, 1.07), (-1.5, .88), (-2, .66), (-2.4, .45), (-2.65, .36), (-5, .27), (-7.95, .13)]
COWL = [(-.17, 2.40), (-.20, 2.49), (-.35, 2.515), (-.8, 2.53), (-1.5, 2.52), (-2.0, 2.46), (-2.3, 2.38), (-2.36, 2.30)]
WINDSCREEN = [(.035, 1.55), (.40, 1.50), (.84, 1.35), (.82, 2.04), (.72, 2.09), (.035, 2.17)]
DOOR = [(1.85, .88), (2.55, .88), (2.80, 1.02), (2.78, 1.40), (2.36, 2.07), (1.85, 2.07)]
CARGO = (-.72, .70, 1.55, 2.05)


def huey(name, paint, doors="open", gunners=True, crew_kw=None, metal="paint #4a4a32 rough=.6 wear=.35", dark="paint #1d1e1c rough=.7 wear=.3", blade_mat="paint #24251f rough=.6 wear=.2", tips="paint #b98a1e", tail_bands=((.42, .56, "paint #d6d3c6"), (.70, .84, "paint #d6d3c6"), (.98, 1.12, "paint #d6d3c6")), inside="quilt #5c604c", seats="canvas #55573d", belts="canvas #6b6a4c"):
    """paint(hull, cowl, boom fin, elevator): draws on the four canvases. doors: open, closed, off"""
    h = Heli(name, x=(3.64, -9.05), mast=(0, 3.88), tilt=2.5, tail=(-8.72, .34, 3.13), body=(0, 1.55))
    # ---- fuselage and boom
    f = hull(TOP, BOTTOM, WIDTH, widest=[(3.64, 1.15), (3.0, 1.12), (2, 1.2), (0, 1.2), (-1.5, 1.25), (-2.6, 1.32), (-5, 1.47), (-7.95, 1.77)], kt=[(3.64, 2.1), (3.1, 2.4), (2.4, 4.2), (1.5, 5), (0, 5), (-1.5, 4), (-2.6, 2.6), (-7.95, 2.4)],
             kb=[(3.64, 2.1), (3.1, 2.6), (2.4, 3.6), (1.5, 4.6), (0, 4.6), (-1.5, 3.6), (-2.6, 2.6), (-7.95, 2.4)], lean=[(3.6, 0), (2.5, .10), (0, .10), (-2, .06), (-3, 0)], bow=[(3.64, 0), (3.3, .12), (3.0, .3), (2.5, .22), (1.9, 0), (-7.95, 0)], name=name, inner=inside, step=.12)
    two = lambda p, r=.05: poly(p, "front", r) | poly([(-a, b) for a, b in p], "front", r)
    f.window(two(WINDSCREEN), frame=.024, high=.008)
    f.window(poly([(1.90, .33), (2.38, .33), (2.30, .92), (1.92, .95)], "top", .06) | poly([(1.90, -.33), (2.38, -.33), (2.30, -.92), (1.92, -.95)], "top", .06), glass="pane_green")
    f.window(poly([(2.92, .74), (3.32, .80), (3.56, 1.0), (3.42, 1.14), (3.05, 1.17), (2.88, 1.05)], "both", .09) & block(ay=(.26, 2)), frame=.02)
    f.window(poly([(2.87, 1.30), (3.02, 1.40), (3.00, 1.58), (2.90, 1.62), (2.80, 1.48)], "both", .035) & block(ay=(.86, 2)), frame=.016)
    for s, v in ((1, "left"), (-1, "right")):
        d = poly(DOOR, v, .06)
        w = (d + -.075) & rect(1.0, 1.33, 3.2, 2.3, v, .03)
        f.door(d, windows=w - rect(2.355, 1, 2.385, 3, v, 0), inner=dark, extra=[latch().xf(rot("x", 90 * -s) @ rot("z", 0)).move(*(f.at(1.95, 1.18, v)[0] + (0, s * .004, 0)))])
        x0, z0, x1, z1 = CARGO
        c = rect(x0, z0, x1, z1, v, .05)
        slidedoor = rect(x0, z0, 1.10, z1, v, .05)
        win = rect(.28, 1.26, .97, 1.87, v, .08) | rect(-.53, 1.22, .07, 1.83, v, .08)
        if doors == "closed":
            f.door(slidedoor, windows=win, extra=[handle(.14).xf(rot("x", -90 * s)).move(*(f.at(1.02, 1.12, v)[0]))])
            f.door(c - (slidedoor + .012))
        else:
            f.door(slidedoor, opening=c, windows=win, inner=metal, off=doors == "off", move=slide(-1.86, s * .065), seal=.03, extra=[handle(.14).xf(rot("x", -90 * s)).move(*(f.at(1.02, 1.12, v)[0]))])
    f.strip(f.trace([(-.74, .665), (-2.3, .80)]), .028, .022).strip(f.trace([(1.6, 2.085), (-.7, 2.085), (-1.9, 1.93)]), .03, .02)      # door rails
    f.ribs([1.70, -.80], .05, .03, metal)
    # ---- cowling, tail
    pylon = hull([(.98, 2.18), (.92, 2.28), (.70, 2.40), (.35, 2.50), (0, 2.54), (-.26, 2.54)], [(.98, 2.12), (-.26, 2.02)], [(.98, .18), (.90, .33), (.6, .47), (.2, .52), (-.26, .52)], widest=2.12, kt=2.9, kb=6, lean=.12, name=name + "_pylon", step=.08)
    cowl = hull(COWL, [(-.17, 2.05), (-1.2, 1.95), (-2.36, 1.85)], [(-.17, .46), (-.22, .485), (-.9, .495), (-1.6, .43), (-2.1, .34), (-2.36, .27)], widest=2.12, kt=3.0, kb=6, lean=.10, name=name + "_cowl", step=.08)
    shaft = hull([(-2.0, 1.99), (-2.3, 1.965), (-5, 1.93), (-7.05, 2.0), (-7.4, 2.02)], [(-2.0, 1.70), (-7.4, 1.72)], [(-2.0, .10), (-7.4, .085)], widest=[(-2, 1.86), (-7.4, 1.88)], kt=2.6, kb=8, name=name + "_shaft", step=.10)
    tail = fin([((-7.02, 0, 1.80), (-7.78, 0, 1.70), .20), ((-7.12, 0, 2.05), (-8.05, 0, 1.92), .19), ((-8.02, 0, 2.90), (-8.56, 0, 2.70), .16), ((-8.34, 0, 3.17), (-8.86, 0, 3.08), .17)], name=name + "_fin", step=.08)
    wing = fin([((-5.36, .20, 1.56), (-6.10, .20, 1.56), .10), ((-5.38, 1.42, 1.56), (-6.08, 1.42, 1.56), .075)], name=name + "_wing", step=.09)
    paint(f, pylon, cowl, shaft, tail, wing)
    h.add(f).add(pylon).add(cowl).add(shaft).add(tail).add(wing)
    h.add([place(p, np.diag([1, -1, 1, 1])) for p, l in wing.parts()], "hull")
    h.add([p for l in cowl.lines(outside(f)) + pylon.lines(outside(f)) for p in [ribbon(l, .035, .006, 0, metal)]])
    h.add(mesh_screen([(-.17, -.42), (.17, -.42), (.17, .42), (-.17, .42)], .035, .0035, "iron").xf(rot("y", -78)).move(-.19, 0, 2.40))
    h.add(exhaust([(-2.10, 0, 2.12), (-2.38, 0, 2.17), (-2.62, 0, 2.24)], .20, flare=1.06))
    gear90 = turned([(-.17, .0), (-.16, .10), (0, .125), (.10, .11), (.16, .075), (.24, .06)], (-8.72, 0, 3.13), (-8.72, 1, 3.13), 28, paint=metal, step=.06, name="g90")
    h.add(gear90).add(cyl(.075, .20, 18, metal, bevel=.01).rot("y", 38).move(-8.60, 0, 2.99)).add(turned([(-.12, 0), (-.10, .09), (.05, .12), (.16, .09), (.20, 0)], (-7.62, 0, 1.98), (-8.6, 0, 2.6), 24, paint=metal, step=.06, name="g42"))
    h.tail(tail_rotor(2, 1.295, .213, .24, "yoke", blade_mat, tail_bands, .16, side=1))
    h.add(hose([(-7.75, 0, 1.62), (-8.2, 0, 1.50), (-8.75, 0, 1.44), (-9.05, 0, 1.52)], .024, metal, 16))                                     # tail skid
    # ---- rotor
    t, x = head_bell(3.88, 2.52, plate_z=2.78)
    b = blade(.66, 7.32, .533, .12, -9, 8, 2.2, .10, blade_mat, bands=[(7.16, 7.32, tips)], doubler=1.3, cut=(.42, .52)).move(0, 0, 3.88)
    h.main(t + b + b.rot("z", 180), x)
    h.add(lathe([(.23, 2.46), (.23, 2.53), (.17, 2.57), (.12, 2.58), (.12, 2.52)], 28, metal) + bolts(.20, 12, .008, 2.55))
    # ---- skids
    h.add(skids(2.56, -1.20, 1.27, ((1.70, .47), (-.57, .41)), .046, mat=metal, belly=.52, step=0))
    # ---- cockpit and cabin
    z = .70
    h.add([f.floor(z, (-.80, 2.72), mat="paint #54584a rough=.7 wear=.7"), f.floor(z - .1, (2.60, 3.35), mat=dark)], "inside")
    h.add(f.wall(-.78, (z, 3), mat=inside), "inside").add(box(.62, .92, 1.44, inside, .04).move(-.44, 0, z + .72), "inside")
    for y in (.50, -.50):
        h.add([seat("armour", mat=seats, frame=metal).move(1.92, y, z + .34), cyclic(.60).move(2.38, y, z), collective().move(1.95, y + .29, z + .14), pedals().move(2.70, y, z + .10)], "inside")
    h.add([dash(1.16, .50, 11, 4, .24, gap=()).move(2.80, 0, z + .26), console(.95, .30, .33).move(2.76, 0, z)], "inside")
    h.add(bench(1.7, seats).move(.30, 0, z + .42), "inside")
    # ---- crew
    kw = {**dict(helmet_mat="paint #46472f rough=.45"), **(crew_kw or {})}
    h.add([crew("pilot", seed=1, turn=12, detail=.7, **kw).move(1.92, .50, z + .34), crew("pilot", seed=2, turn=-6, visor="up", detail=.7, **kw).move(1.92, -.50, z + .34)], "crew")
    if gunners:
        for s in (1, -1):
            m = np.eye(4)
            a = math.radians(66 * s)
            m[:3, :3], m[:3, 3] = rot("z", 66 * s), V(-.30, s * .72, z + .42)
            h.add(crew("gun", seed=5 + s, visor="up" if s > 0 else "down", nod=6, **kw), "crew", where=m)
            g = gun("m60", collector=True)
            q = np.eye(4)
            q[:3, :3], q[:3, 3] = rot("z", 66 * s) @ rot("y", 8), m[:3, :3] @ V(.42 + .10 + .36 * .62, 0, .37) + m[:3, 3]
            h.add(g, "guns", where=q)
            p = q[:3, 3]
            h.add([tube([p - (0, 0, .06), p - (0, 0, .16)], .022, 10, "park"), tin(.09, .05, .10, "park", .008).move(p - (0, 0, .11)), tube(path([p - (0, 0, .15), p * (1, .97, 1) - (0, 0, .42), (p[0], s * 1.10, z + .10), (p[0], s * 1.02, z + .02)], 12), .026, 10, "park"), tin(.20, .16, .03, "park", .005).move(p[0], s * 1.05, z + .02)], "guns")
            h.add([bench(.62, seats).xf(rot("z", 90 * s)).move(-.42, s * .92, z + .32)], "inside")
            if s > 0:
                h.point(guns=p + q[:3, :3] @ V(.75, 0, 0))
    # ---- small things
    P, N = f.at(1.0, .12, "top")
    h.add([blade_antenna(.30, .17).move(1.35, .30, 2.27), whip(.9, lean=(-.35, 0)).move(-1.0, .15, 2.52), beacon().move(-1.45, 0, 2.52), beacon("#e8e4d4", .03, .05).move(.95, -.55, 2.22)])
    h.add([pitot(.40).move(2.30, s * .62, 2.24) for s in (1,)] + [f.on(wiper(.50, turn=68 if s > 0 else 112), s * .30, 1.57, "front", lift=.012) for s in (1, -1)])
    h.add([lamp(.10, metal).rot("y", 35).move(2.35, 0, .555), lamp(.085, metal).rot("y", 20).move(2.62, -.30, .60)])
    h.add([f.on(nav_light(c, mat=metal), 1.62, 2.02, v) for c, v in (("#c02018", "left"), ("#1f8a3a", "right"))] + [f.on(nav_light(c, mat=metal), -.80, .62, v) for c, v in (("#c02018", "left"), ("#1f8a3a", "right"))] + [nav_light("#e8e4d4", .022, .05, metal).rot("y", -90).move(-8.842, 0, 3.13)])
    h.add([f.on(handle(.16), 1.72, 1.55, v, 90) for v in ("left", "right")] + [f.on(step_plate(.20), 2.10, .74, v) for v in ()] + [tin(.05, .04, .05, "steel", .006).move(0, 0, .40), tube(path([(0, -.02, .38), (0, .03, .33), (0, 0, .29), (0, -.035, .32)], 12), .012, 8, "steel")])
    h.add([hose([(3.52, s * .10, 1.38), (3.62, s * .16, 1.62), (3.60, s * .20, 1.86)], .006, "plain #26272a") for s in (1, -1)])
    h.add([tube([(-2.05, s * .50, 1.94), (-5.42, s * 1.34, 1.63)], .0025, 4, "iron") + tube([(-2.03, s * .44, 1.87), (-2.05, s * .50, 1.96)], .010, 6, "plain #d8d4c8") for s in (1, -1)])
    h.point(exhaust=(-2.65, 0, 2.25), rockets=(.8, 1.3, .8), FX_Hitloc_01=(3.2, 0, 1.2), FX_Hitloc_05=(-3, 0, 1.6), FX_Hitloc_07=(-8, .1, 2.5))
    return h


def lines_of(f, pylon, cowl, shaft, tail, wing):
    """the panel lines and rivets every Huey has"""
    c = f.canvas
    X = lambda x: plane((x, 0, 0), (1, 0, 0))
    for x in (3.10, 1.68, -.78, -1.88):
        c.line(abs(X(x))).rivets(X(x), side=.02).rivets(X(x), side=-.02)
    c.line(abs(X(-2.52)), w=.012, depth=1.6).rivets(X(-2.52), side=.03, r=.006, pitch=.05).rivets(X(-2.52), side=-.03, r=.006, pitch=.05)
    for x in np.arange(-3.05, -7.2, -.52):
        c.rivets(X(x), side=0, pitch=.028)
    c.line(abs(X(-4.62))).line(abs(X(-6.7)))
    for k in (.18, .5, .82):                                    # stringers of the boom
        g = lambda x: np.interp(x, (-7.4, -5, -2.6), (1.57, 1.14, .83)) * (1 - k) + np.interp(x, (-7.4, -5, -2.6), (1.86, 1.80, 1.77)) * k
        c.rivets(f.trace([(x, g(x)) for x in np.linspace(-2.6, -7.3, 9)]), pitch=.032)
    c.line(f.trace([(1.66, .63), (-.76, .60)])).rivets(f.trace([(1.66, .60), (-.76, .57)])).line(f.trace([(3.05, 1.20), (2.86, 1.18)]))
    for q in (rect(-1.80, 1.52, -.82, 1.96, r=.04, slant=.0), rect(-1.78, 1.05, -.84, 1.46, r=.04), rect(-1.72, .74, -.84, 1.0, r=.04), rect(-2.42, 1.06, -1.92, 1.42, r=.04), rect(-.60, .50, -.10, .62, r=.02), rect(.3, .50, 1.2, .64, r=.02)):
        c.panel(q, fasteners=14)
    c.panel(poly([(3.42, .30), (3.0, .62), (3.0, -.62), (3.42, -.30)], "top", .06), rivets=False, fasteners=10)
    c.line(abs(plane((0, 0, 0), (0, 1, 0)) & block(x=(2.5, 4), z=(0, 1.1), r=0)))
    for z in (0,):
        c.rivets(X(2.45), side=0).rivets(X(.45), side=0)
    for s in (pylon, cowl):
        k = s.canvas
        k.line(abs(plane((0, 0, 0), (0, 1, 0))))
    k = cowl.canvas
    k.line(abs(X(-.95)), abs(X(-1.72))).rivets(X(-.95), side=.02).rivets(X(-1.72), side=.02)
    k.grille(rect(-.80, 2.18, -.42, 2.42, r=.02), .045).line(rect(-.82, 2.16, -.40, 2.44, r=.02))
    k.panel(rect(-1.62, 2.12, -1.08, 2.36, r=.05), fasteners=10)
    p = pylon.canvas
    p.line(abs(X(.30))).rivets(X(.30), side=.02).panel(rect(-.16, 2.22, .20, 2.42, r=.03), fasteners=8)
    s = shaft.canvas
    for x in np.arange(-2.6, -7.0, -.88):
        s.line(abs(X(x)), w=.006).dots(np.concatenate([l.dense(.05)[2] for l in shaft.lines(X(x + .05))]), .008, .4)
    q = tail.canvas
    n = V(1.0, 0, .9)
    for a in (.35, .70, 1.05):
        o = V(-7.3, 0, 1.9) + V(-.75, 0, .80) * a
        q.rivets(plane(o, V(-.75, 0, .80)), side=0, pitch=.028)
    q.line(abs(plane((-7.55, 0, 2.05), (-.75, 0, .80)))).rivets(tail.trace([(-7.35, 2.0), (-8.42, 3.05)]), pitch=.028).rivets(tail.trace([(-7.85, 1.98), (-8.62, 3.02)]), pitch=.028)
    w = wing.canvas
    for y in (.45, .75, 1.05):
        w.rivets(plane((0, y, 0), (0, 1, 0)), side=0, pitch=.028)
    w.line(abs(plane((0, .30, 0), (0, 1, 0)))).rivets(wing.trace([(-5.55, .3), (-5.55, 1.38)], "top"), wing.trace([(-5.85, .3), (-5.85, 1.38)], "top"), pitch=.028)


def cavalry():
    """shoulder badge of the 1st Cavalry Division: yellow shield, black bend and horse's head"""
    sh = lv.poly([(-.36, .42), (0, .46), (.36, .42), (.38, .10), (.25, -.28), (0, -.48), (-.25, -.28), (-.38, .10)], 8)
    bend = lv.both_in(sh, lv.stroke([(-.45, .40), (.40, -.40)], .13))
    horse = lv.poly([(.02, .36), (.10, .30), (.24, .20), (.27, .12), (.21, .09), (.13, .14), (.15, .04), (.19, -.03), (.04, .06), (-.01, .20)], 6)
    return lv.Art(("#17160f", lv.grow(sh, .03)), ("#c79a2a", sh), ("#17160f", bend), ("#17160f", horse), w=.85)


def us_army(serial="66-16579"):
    def paint(f, pylon, cowl, shaft, tail, wing):
        for s in (f, pylon, cowl, shaft, tail, wing):
            s.canvas.base("#46462e", .55, fade=.35, dirt=.4, streak=.35, chips=.35, soil="#7a5236")
        c = f.canvas
        c.area(block(x=(2.98, 4), z=(1.02, 1.8), r=.04), "#1b1c1a", rough=.75)
        lines_of(f, pylon, cowl, shaft, tail, wing)
        c.rivets(poly(WINDSCREEN, "front", .05) | poly([(-a, b) for a, b in WINDSCREEN], "front", .05), side=-.020, pitch=.07)
        c.text("UNITED STATES ARMY", -4.02, 1.43, .185, "#d4d1c4", stroke=.17, width=.60, gap=.16)
        tail.canvas.text(serial[1:].replace("-", ""), -7.98, 2.28, .13, "#c9a53a")
        c.mark(cavalry(), 2.18, 1.10, .26)
        c.text("RESCUE", 1.33, 1.9, .05, "#c9a53a").text("NO STEP", -3.6, 1.70, .035, "#c9a53a")
        c.mark(lv.Art(("#c79a2a", lv.poly([(-.5, -.45), (.5, -.45), (0, .5)]))), -1.30, 1.25, .30)
        wing.canvas.area(block(y=(1.0, 2), r=0), "#a23a18", rough=.6)
        c.soot([(-2.35, 0, 2.0), (-3.6, .02, 1.85), (-5.2, .03, 1.82)], .16, .30, .75).soot([(-2.35, 0, 2.0), (-3.2, .28, 1.7), (-4.4, .3, 1.6)], .10, .24, .45).soot([(-2.35, 0, 2.0), (-3.2, -.28, 1.7), (-4.4, -.3, 1.6)], .10, .24, .45)
        shaft.canvas.soot([(-2.1, 0, 2.0), (-5.0, 0, 1.95)], .2, .3, .8)
        cowl.canvas.soot([(-2.36, 0, 2.2), (-1.7, 0, 2.5)], .2, .3, .6).soot([(-1.0, .5, 2.15), (-1.7, .45, 1.95)], .03, .12, .7, "#241b12", .35)
        c.bare(rect(*CARGO, view="both"), .5, primer="#8a8b5c", reach=.06).bare(poly(DOOR, "both", .06), .3, primer="#8a8b5c", reach=.03)
    return paint


def build(**a):
    return huey("Huey", us_army()).figure()
