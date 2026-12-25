"""Sud Aviation Alouette III of the French Navy (Aeronavale), about 1965. alouette(...) can be painted and armed for every other user (see GUIDE_heli.md)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.heli import *
from kit import livery as lv

TOP = [(2.66, 1.14), (2.62, 1.38), (2.52, 1.60), (2.36, 1.77), (2.16, 1.90), (1.92, 2.00), (1.68, 2.05), (1.30, 2.08), (.9, 2.075), (.4, 2.06), (0, 2.045), (-.4, 2.01), (-.8, 1.94), (-1.2, 1.84), (-1.5, 1.76), (-1.9, 1.70), (-2.4, 1.695), (-2.9, 1.72), (-4, 1.765), (-5.5, 1.84), (-6.25, 1.875), (-6.62, 1.85)]
BOTTOM = [(2.66, 1.14), (2.64, .95), (2.55, .76), (2.40, .63), (2.16, .54), (1.92, .495), (1.6, .468), (1.2, .46), (.4, .465), (-.4, .47), (-.72, .485), (-.96, .52), (-1.2, .57), (-1.44, .655), (-1.68, .765), (-1.92, .86), (-2.2, .91), (-2.9, 1.01), (-4, 1.18), (-5.5, 1.41), (-6.25, 1.53), (-6.62, 1.63)]
WIDTH = [(2.66, 0), (2.64, .28), (2.6, .43), (2.5, .63), (2.3, .80), (2.0, .905), (1.7, .955), (1.4, .99), (1.1, 1.005), (.8, 1.005), (.5, .99), (.2, .965), (-.1, .92), (-.4, .865), (-.7, .785), (-1.0, .69), (-1.3, .565), (-1.6, .435), (-1.85, .345), (-2.1, .31), (-2.5, .29), (-3.1, .262), (-4, .215), (-5, .165), (-5.6, .13), (-6.25, .095), (-6.62, .07)]
GLASS = [(2.9, .84), (2.00, .84), (1.965, 1.20), (1.935, 1.42), (1.87, 1.58), (1.71, 1.74), (1.50, 1.85), (1.22, 1.885), (.30, 1.885), (.30, 1.91), (.9, 1.99), (1.28, 2.04), (1.28, 2.3), (2.9, 2.3)]
DOOR = [(1.945, .58), (1.485, .58), (1.46, .80), (1.235, 1.84), (1.46, 1.81), (1.67, 1.70), (1.83, 1.54), (1.895, 1.40)]
SLIDE = [(1.425, .82), (1.20, 1.85), (.235, 1.85), (.335, .82)]
BAR = block(z=(1.405, 1.46), r=0)


def artouste(x, z, l=1.15, r=.19, pipe=.74, mat_="alloy", drop=.0):
    """bare Artouste or Astazou turbine lying on a deck: front end at x, axis at height z; pipe: length of the exhaust"""
    c = x - l / 2
    p = engine(l, r, mat_, 7, 3).move(c, 0, z)
    d = turned([(-.19, r * .8), (-.18, r * 1.18), (-.14, r * 1.36), (.14, r * 1.36), (.18, r * 1.18), (.19, r * .8)], (x - .42, 0, z), (x + 1, 0, z), 48, paint="paint #6e716a rough=.5", step=.05, name="plenum")
    d.hole(rect(x - .52, z - r * .85, x - .32, z + r * .85, "both", .07), .022, .012, "paint #c4c3bb rough=.45")     # air intakes at both sides
    p = p + join([q for q, _ in d.parts()]) + cyl(r * 1.2, .34, 24, "soot", "x").move(x - .59, 0, z)
    p.at.pop("nrm", None)
    e = x - l
    p = p + exhaust([(e + .12, 0, z), (e - pipe * .5, 0, z + .005), (e - pipe, 0, z + .03)], r * .84, flare=1.16, rings=(0, .45, 1))
    p = p + join([tube([(x - .60, s * .10, z - .05), (x - .55, s * .22, z - r - .16 - drop)], .012, 8, "forged") + tube([(x - .60, s * .10, z - .05), (x - .85, s * .20, z - r - .22 - drop)], .012, 8, "forged") + tube([(x - 1.05, s * .12, z - .05), (x - .90, s * .20, z - r - .22 - drop)], .012, 8, "forged") for s in (1, -1)])
    p = p + hose([(x - .1, .12, z + .10), (x + .10, .16, z - .02), (x + .18, .12, z - r - .06 - drop)], .012) + hose([(x - .25, -.16, z + .12), (x - .05, -.22, z - .02), (x + .05, -.20, z - r - .08 - drop)], .014, "forged")
    return p


def turned_part(line, p, m, axis=(1, 0, 0), seg=28):
    return right(lathe(line, seg, m, "x")).aim(A(p, float), A(p, float) + A(axis, float))


def rotor(h, z, base, r=5.51, blade_mat="paint #2b2d2c rough=.6 wear=.2", tips="paint #a8281e", chord=.35):
    """three-bladed Alouette rotor with drag cables"""
    t, x = head_hinged(3, z, base, e1=.09, e2=.20, root=.62, k=.66, mast=.045, damper="cables", cap="ring", ring_r=.13)
    b = blade(.62, r, chord, .12, -6.5, 8, 2.6, .10, blade_mat, bands=[(r - .16, r, tips)], doubler=.7, cut=(.35, .55)).move(0, 0, z)
    return h.main(t + star(b, 3), x)


def alouette(name, paint, doors="closed", gun_=None, rockets=0, winch_=False, floats=None, men=2, crew_kw=None, metal="paint #5a5f5c rough=.5 wear=.3", dark="paint #1d1f22 rough=.6 wear=.3", blade_mat="paint #2b2d2c rough=.6 wear=.2", tips="paint #a8281e",
             tail_bands=((.42, .60, "paint #d9d6ca"), (.60, .78, "paint #a8281e"), (.78, .956, "paint #d9d6ca")), guard_mat="paint #d9d6ca rough=.4", inside="quilt #6a6c68", seats="canvas #4a4c48", belts="canvas #6b6a4c"):
    """paint(hull, stabiliser, end plate): draws on the canvases. doors: closed, open (the left sliding door), off; gun_: a kind of gun(...) in the left door with its gunner (the South African machines: mg151);
    rockets: tubes per pod (7, 18, 36) on both sides; floats: colour of the emergency floats; men: 1 or 2 in front"""
    h = Heli(name, x=(2.66, -7.40), mast=(0, 2.80), tilt=2, turns="right", tail=(-6.53, .17, 1.79), body=(0, 1.3))
    f = hull(TOP, BOTTOM, WIDTH, widest=[(2.66, 1.14), (2, 1.2), (0, 1.2), (-1.2, 1.25), (-2.2, 1.32), (-3, 1.37), (-6.62, 1.74)], kt=[(2.66, 2.1), (2.2, 2.6), (1.5, 3.3), (0, 3.4), (-1.2, 2.8), (-2.2, 2.1), (-6.62, 2.0)], kb=[(2.66, 2.1), (2.2, 2.6), (1.5, 3.2), (0, 3.2), (-1.2, 2.6), (-2.2, 2.3), (-6.62, 2.1)],
             lean=[(2.66, 0), (1.5, .04), (0, .04), (-2, 0)], name=name, inner=inside, step=.10)
    f.window(poly(GLASS, "through", .03) - block(ay=(.29, .345), r=0) - BAR, frame=.016, high=.006, rim=dark)
    for s, v in ((1, "left"), (-1, "right")):
        d = poly(DOOR, v, .05)
        f.door(d, windows=(d + -.05) & block(z=(.87, 9), r=.04) - BAR, inner=dark, frame=.014, rim=dark, extra=[latch(.11).xf(rot("x", -90 * s)).move(*(f.at(1.52, .74, v)[0] + (0, s * .004, 0)))])
        d2 = poly(SLIDE, v, .05)
        w = poly([(1.285, 1.50), (1.215, 1.80), (.285, 1.80), (.325, 1.50)], v, .05)
        go = doors == "open" and s > 0 or gun_ and s > 0
        k = [handle(.14).xf(rot("x", -90 * s)).move(*(f.at(1.24, 1.30, v)[0])), handle(.14).xf(rot("x", -90 * s)).move(*(f.at(.42, 1.30, v)[0]))]
        f.door(d2, windows=w, inner=inside, frame=.016, off=doors == "off" or bool(gun_ and s > 0), move=slide(-1.03, s * .06, s * 5, (.2, s, 0)) if go else None, extra=k, seal=.02 if go else 0)
        f.strip(f.trace([(1.24, 1.862), (-.80, 1.862)], v), .035, .016, metal).strip(f.trace([(1.40, .795), (-.80, .795)], v), .04, .018, metal)
    paint_skins = [f]
    wing = fin([((-5.21, .12, 1.66), (-5.77, .12, 1.66), .075), ((-5.21, 1.10, 1.66), (-5.75, 1.10, 1.66), .065)], tip=False, name=name + "_wing", step=.10)
    end = fin([((-5.10, 1.115, 1.35), (-5.55, 1.115, 1.35), .02), ((-5.00, 1.115, 1.41), (-5.64, 1.115, 1.41), .034), ((-4.98, 1.115, 1.62), (-5.66, 1.115, 1.62), .038), ((-5.00, 1.115, 1.80), (-5.64, 1.115, 1.80), .034), ((-5.10, 1.115, 1.86), (-5.55, 1.115, 1.86), .02)], tip=False, name=name + "_end", step=.10)
    paint(f, wing, end)
    h.add(f).add(wing).add(end).add([place(p, np.diag([1, -1, 1, 1])) for q in (wing, end) for p, l in q.parts()], "hull")
    # ---- mast, engine deck
    rotor(h, 2.80, 2.42, blade_mat=blade_mat, tips=tips)
    h.add(lathe([(.17, 1.98), (.17, 2.10), (.135, 2.12), (.135, 2.22), (.155, 2.23), (.155, 2.27), (.10, 2.34), (.08, 2.44), (0, 2.44)], 26, "paint #6e716a rough=.5") + bolts(.145, 12, .007, 2.27))
    h.add([strut((x, s * .20, 2.02), (x * .55, s * .13, 2.46), .014, mat=metal, ends=.6) for x in (.22, -.22) for s in (1, -1)] + [tube(path([(.13 * math.cos(a), .13 * math.sin(a), 2.47) for a in np.arange(16) * np.pi / 8], 32, True), .014, 8, metal, closed=True)])
    h.add(artouste(-.90, 2.05, 1.12, .185, .72))
    h.add([cyl(.035, .74, 14, "forged", "x").move(-.92, 0, 2.05), tin(.20, .22, .20, "paint #6e716a rough=.5", .03).move(-.80, 0, 2.04), tin(.10, .16, .12, "alloy", .02).move(-.76, .17, 2.06), cyl(.05, .13, 16, "iron", bevel=.008).move(-.80, 0, 2.12)])
    h.add(hull([(-.30, 2.045), (-.42, 2.10), (-.62, 2.12), (-.98, 2.02), (-1.2, 1.90)], [(-.30, 1.95), (-1.2, 1.72)], [(-.30, .20), (-.42, .27), (-.7, .28), (-1.2, .24)], kt=3, kb=6, name=name + "_deck", paint=metal, step=.09))
    # ---- tail
    h.tail(tail_rotor(3, .956, .185, .19, "star", blade_mat, tail_bands, .12, side=1, k=.85))
    h.add(turned([(-.13, .0), (-.12, .07), (0, .095), (.10, .09), (.16, .05)], (-6.53, 0, 1.79), (-6.53, 1, 1.79), 24, paint=metal, step=.05, name="g90"))
    h.add([guard([(-5.68, 0, 1.42), (-5.95, 0, 1.06), (-6.20, 0, .78), (-6.45, 0, .715), (-6.80, 0, .84), (-7.18, 0, 1.17), (-7.36, 0, 1.45), (-7.28, 0, 1.60), (-7.02, 0, 1.63), (-6.5, 0, 1.55), (-6.0, 0, 1.47)], .020, guard_mat, stays=[((-6.0, 0, 1.47), (-5.70, 0, 1.46)), ((-6.40, 0, 1.56), (-6.22, 0, .77))])])
    # ---- landing gear
    for s in (1, -1):
        w = V(-1.11, s * 1.23, .21)
        h.add(wheel(.21, .125, .5, metal).xf(np.diag([1, s, 1])).move(w))
        i = w - (0, s * .10, 0)
        h.add([oleo((-.93, s * .80, 1.26), i, .034, .62, (-.05, 0, 0), metal), strut(f.touch(-.55, s * .72, .56), i, .024, mat=metal, ends=.55), strut(f.touch(-1.30, s * .45, .64), i, .020, mat=metal, ends=.55), cyl(.022, .20, 12, "forged", "y").move(w - (0, .10, 0)), tin(.10, .05, .14, metal, .012).move(-.93, s * .79, 1.27), cyl(.07, .02, 16, metal, "y", .004).move(w - (0, s * .075 + .01, 0))])
        a, b = f.touch(1.64, s * .86, .53), f.touch(1.34, s * .86, .53)
        h.add(tube(path([a, (1.64, s * .99, .29), (1.60, s * 1.01, .25), (1.38, s * 1.01, .25), (1.34, s * .99, .29), b], 24), .014, 8, metal))
    w = V(1.84, 0, .18)
    h.add([wheel(.18, .10, .5, metal, kind="plain").move(w), oleo((2.03, 0, .56), (2.12, 0, .29), .040, .6, None, metal), lathe([(0, -.06), (.05, -.05), (.055, 0), (.05, .05), (0, .06)], 16, metal).move(2.125, 0, .285), cyl(.018, .17, 10, "forged", "y").move(1.84, -.085, .18)] + [strut((2.12, s * .05, .285), (1.84, s * .075, .18), .018, 1.4, metal, 0, (0, 0, 1)) for s in (1, -1)])
    # ---- cockpit
    z = .80
    h.add([f.floor(z, (-.62, 2.45), mat="paint #4d504e rough=.7 wear=.7"), f.wall(-.60, (z, 3), mat=inside)], "inside")
    for y in (-.55, .0, .55):
        h.add(seat("bucket", .44, seats, "paint #55595a", .24, .56).move(1.10, y, z + .25), "inside")
    for y in (-.55, .55)[:max(men, 1)]:
        h.add([cyclic(.50, .12).move(1.58, y, z), collective(.48).move(1.12, y + .27, z + .08), pedals(.18).move(1.86, y, z + .10)], "inside")
    h.add([dash(.74, .36, 7, 4, .20).move(2.02, 0, z + .34), console(.42, .34, .30, .06).move(2.06, 0, z)], "inside")
    h.add(bench(1.55, seats, h=.36).move(.10, 0, z + .36), "inside")
    kw = {**dict(helmet_mat="paint #d6d3c8 rough=.35", suit="cotton #3d4a5c dirt=.1", vest="life", harness=True, boots="leather #1d1b19 rough=.45"), **(crew_kw or {})}
    for i, y in enumerate((-.55, .55)[:men]):
        h.add(crew("pilot", seed=3 + i, turn=(8, -14)[i], visor=("down", "up")[i], detail=.75, lean=8, **kw).move(1.12, y, z + .25), "crew")
    # ---- arms
    if gun_:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot("z", 90), V(.62, -.02, z + .36)
        h.add(crew("gun", seed=11, visor="up", nod=8, detail=.75, **kw), "crew", where=m).add(seat("sling", .44, seats, h=.36).xf(m), "inside")
        q = np.eye(4)
        q[:3, :3], q[:3, 3] = rot("z", 90) @ rot("y", 12), V(.62, .86, z + .62)
        h.add(gun(gun_, can=None, rear="spade"), "guns", where=q)
        h.add([lathe([(.10, z), (.10, z + .02), (.035, z + .05), (.03, z + .50), (.05, z + .53)], 18, "park").move(.62, .86), tin(.14, .10, .10, "park", .012).move(.62, .86, z + .56), tin(.34, .26, .26, "paint #4b5034 wear=.5", .012).move(.98, .30, z + .14)], "guns")
        h.add(cartridges([(.98, .42, z + .27), (.90, .60, z + .50), (.75, .80, z + .66), (.68, .84, z + .66)], .11, .010), "guns")
        h.point(guns=(.62, 1.9, z + .45))
    if rockets:
        h.add(hull([(-.02, .60), (-.42, .60)], [(-.02, .52), (-.42, .52)], [(-.02, 1.42), (-.42, 1.42)], kt=5, kb=5, paint=metal, name=name + "_beam", step=.1))
        for s in (1, -1):
            h.add(pod(rockets, 1.35, .25 if rockets < 18 else .36, .076 if rockets < 18 else .062, mat=metal).move(-.05, s * 1.34, .40 if rockets < 18 else .34), "guns")
        h.point(rockets=(.65, 1.34, .40))
    # ---- small things
    if winch_:
        h.add(winch(.42, 1, metal, .18).move(.72, .80, 2.03))
    if floats:
        for s in (1, -1):
            q = Sculpt().box((.24, 0, 0), (.66, .13, .15), k=0, round=.115)       # folded bag, laced with cords
            q.bump(lambda P, s=s: .035 * (noise(P, (.30, .16, .16), 5 + s, 3) - .5) + .012 * (np.abs(np.sin(P[:, 0] * 9.0 + 2 * noise(P, .3, 2, 2))) ** .5 - .7))
            h.add(q.mesh(.024, mat=floats).decimate(.45).move(0, s * 1.03, 1.78))
            h.add([strap(q, [(x, 0, .3), (x, s * .3, .12), (x, s * .3, -.12), (x, 0, -.3)], .03, belts, .003, n=16).move(0, s * 1.03, 1.78) for x in (.74, .41, .07, -.26)])
            h.add([strut(f.touch(x, s * .95, 1.80), (x, s * 1.06, 1.78), .02, mat=metal, ends=0) for x in (.6, -.1)])
    h.add([lathe([(.05, 2.05), (.05, 2.26), (.04, 2.29), (0, 2.30)], 18, "paint #dcdad0 rough=.35").move(1.25, .10), beacon("#c02018", .045, .08).move(-4.3, 0, 1.775), whip(.75, lean=(-.35, 0)).move(-3.4, 0, 1.74)])
    h.add([pitot(.62).rot("x", 90).move(2.50, .42, .98), pitot(.30).rot("x", -90).move(2.52, -.40, .98)])
    h.add([f.on(wiper(.40, turn=70), s * .58, 1.02, "front", lift=.010) for s in (1, -1)] + [f.on(nav_light(c, mat=metal), 2.02, .70, v) for c, v in (("#c02018", "left"), ("#1f8a3a", "right"))] + [nav_light("#e8e4d4", .022, .05, metal).rot("y", -90).move(-6.63, 0, 1.74)])
    h.add([lamp(.075, metal, lit=.4).rot("y", 14).move(1.60, y, .43) for y in (.16, -.16)] + [blade_antenna(.16, .14).xf(rot("x", 180)).move(-2.6, 0, .97), tube(path([(-3.2, .02, 1.07), (-3.5, .02, .98), (-3.9, .02, 1.02), (-4.0, .02, 1.17)], 12), .008, 6, "forged"), tin(.06, .05, .06, "forged", .006).move(0, 0, .44)])
    h.add([mirror(.15, .09, ((0, 0, 0), (.20, .05, -.03), (.24, .06, -.02)), metal).move(2.40, .55, .70)])
    h.point(exhaust=(-2.75, 0, 2.08), FX_Hitloc_01=(2.2, 0, 1.2), FX_Hitloc_05=(-3, 0, 1.4), FX_Hitloc_07=(-6.4, .1, 1.7))
    return h


def lines_of(f, wing, end):
    """panel lines and rivets every Alouette III has"""
    c = f.canvas
    X = lambda x: plane((x, 0, 0), (1, 0, 0))
    for x in (.18, -.84, -2.88):
        c.line(abs(X(x))).rivets(X(x), side=.02).rivets(X(x), side=-.02)
    for x in np.arange(-3.4, -6.5, -.52):
        c.rivets(X(x), side=0, pitch=.026)
    low = lambda k: f.trace([(x, np.interp(x, (-6.4, -2.9, -1.9), (1.56, 1.01, .87)) * (1 - k) + np.interp(x, (-6.4, -2.9, -1.9), (1.76, 1.60, 1.56)) * k) for x in np.linspace(-1.95, -6.35, 9)])
    for k in (.25, .62, 1):
        c.rivets(low(k), pitch=.03)
    c.line(f.trace([(.15, 1.65), (-1.0, 1.63), (-1.95, 1.56), (-2.9, 1.60), (-5, 1.69), (-6.4, 1.76)]))
    c.line(f.trace([(2.45, .82), (1.98, .82)])).rivets(f.trace([(2.45, .79), (1.98, .79)]))
    c.line(abs(plane((0, 0, 0), (0, 1, 0)) & block(x=(-9, 1.2), z=(1.6, 3), r=0)))
    c.panel(rect(-1.75, .98, -1.08, 1.46, r=.05), fasteners=14).panel(rect(-.70, 1.20, -.10, 1.72, r=.04), fasteners=12).panel(rect(-.70, .56, -.05, .74, r=.03), fasteners=10).panel(rect(.35, .54, 1.20, .74, r=.03), fasteners=12)
    c.panel(rect(-2.6, 1.10, -2.1, 1.44, r=.04), fasteners=10)
    c.grille(rect(-1.60, 1.10, -1.24, 1.32, r=.02), .035)
    for q in (wing,):
        k = q.canvas
        for y in (.40, .70, 1.0):
            k.rivets(plane((0, y, 0), (0, 1, 0)), side=0, pitch=.026)


def anchor(c="#1a2238"):
    """anchor of the naval roundel"""
    return [(c, lv.stroke([(0, .30), (0, -.34)], .075)), (c, lv.stroke([(-.15, .20), (.15, .20)], .06)), (c, lv.stroke([(-.27, -.12), (-.20, -.27), (0, -.36), (.20, -.27), (.27, -.12)], .07, smooth=6)), (c, lv.minus(lv.disc(.09, (0, .36)), lv.disc(.045, (0, .36))))]


def marine(code="100"):
    def paint(f, wing, end):
        for s in (f, wing, end):
            s.canvas.base("#202c46", .36, fade=.18, dirt=.22, streak=.25, chips=.25, coat=.35, soil="#8a8578")
        lines_of(f, wing, end)
        c = f.canvas
        c.mark(lv.Art(*(lv.rings("#b02c24", 1, "#e2dfd6", .74, "#28407c", .42).layers + anchor())), -1.42, 1.36, .50)
        c.text(code, -2.52, 1.355, .40, "#e2dfd6", stroke=.15, width=.58, gap=.16).text("MARINE", -3.62, 1.44, .25, "#e2dfd6", stroke=.15, width=.60, gap=.17)
        c.text("DANGER", -5.92, 1.68, .05, "#d8c23a").text("NE PAS MARCHER", -1.0, 1.80, .03, "#d8c23a")
        end.canvas.text("F-" + code, -5.32, 1.66, .08, "#e2dfd6", "left").text("F-" + code, -5.32, 1.66, .08, "#e2dfd6", "right").area(rect(-5.55, 1.50, -5.10, 1.53, "both", 0), "#d8c23a").area(rect(-5.55, 1.46, -5.10, 1.49, "both", 0), "#e2dfd6")
        c.soot([(-2.0, 0, 1.72), (-3.4, 0, 1.76), (-5.0, 0, 1.82)], .12, .26, .55)
        c.bare(poly(SLIDE, "both", .05), .2, reach=.04).bare(poly(DOOR, "both", .05), .15, reach=.03)
    return paint


def build(**a):
    return alouette("Alouette", marine(), floats="canvas #96482a dirt=.45").figure(ground="sea")
