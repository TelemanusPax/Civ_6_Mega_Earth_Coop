"""Submarine Peral, 1888: riveted spindle with electric motors, a torpedo tube in the bow, two brass screws and a tall double rudder"""
from kit.submarine import *

SHIP = seapaint("#56626d", boot=None, plates=(2.1, .60), girth=True, rivets=(.095, .013), rust=.30, salt=.35, dirt=.6, dent=.25, grain=.22, wet=.16, rough=.5)
FIT = coat("#4a555f", .5)
BRASS = "propbronze"
PLANKS = deckpaint("#8a7657", plank=.14, along=True, stain=.5, tyres=0, rust=0)
WOODEN = coat("#8a6a42", .5)


def build():
    s = Ship("Peral", 22.6, "Submarine", x0=-.1, sink=-.80, ship=SHIP, fit=FIT)
    a = -.85                                                    # height of the axis over the waterline
    r = [(-10.55, .10), (-10.2, .22), (-9.2, .50), (-7.6, .84), (-5.4, 1.14), (-2.8, 1.35), (0, 1.435), (2.6, 1.43), (5.0, 1.32), (7.2, 1.10), (8.9, .83), (10.0, .55), (10.6, .33), (10.86, .16)]
    h = Shell([(x, a - q * .965, a + q * .965, q, a, 2.05, 2.05) for x, q in r])
    top = lambda x: float(h.deck(x))
    s.add([h.part(n=130, seg=56, rust=[(4, .2, .7, .15), (-4.6, 0, .6, .12), (7.5, -.1, .6, .12)]), block((-6.2, -.09, a - 1.47), (6.4, .09, a - 1.0), .03, "ship")], "hull")
    for x in (-6.9, -4.6, -2.3, 0, 2.3, 4.6, 6.9):              # frames show as doubled butt straps
        P = h.girth(3, 56, *(((x + e - h.x0) / (h.x1 - h.x0)) for e in (-.06, .06)))
        c = np.array([0, 0, a])
        s.add(grid(np.stack([(q - c) * (1, 1 + .012, 1 + .012) + c for q in P]), wrap=True, mat="ship"), "hull")

    # conning tower with hatch, scuttles and periscope
    X = 1.25
    z = top(X) - .10
    ov = lambda k, zz: xyz(np.stack([X + 1.02 * k * np.cos(t := np.linspace(0, 2 * np.pi, 40, endpoint=False)), .66 * k * np.sin(t)], 1), zz)
    s.add([grid(np.stack([ov(1.12, z - .12), ov(1.12, z + .06), ov(1.02, z + .08), ov(.86, z + .52), ov(.80, z + .66), ov(.84, z + .67), ov(.84, z + .73), ov(.70, z + .75), ov(.62, z + .70)]), wrap=True, mat="ship"), sheet(ov(.70, 0)[:, :2], z + .71, "fit")], "tower")
    t = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    s.add(rivets(np.stack([X + 1.02 * 1.07 * np.cos(t), .66 * 1.07 * np.sin(t), 0 * t + z + .075], 1), .017, "ship"), "tower")
    for q in (0, 38, 142, 180, 218, 322):
        d = np.array([math.cos(math.radians(q)) / 1.02, math.sin(math.radians(q)) / .66, .55])
        d /= np.linalg.norm(d)
        s.add(join([lathe([(.118, -.02), (.118, .03), (.085, .045), (.075, .01)], 18, BRASS, "x"), lathe([(.08, .012), (0, .02)], 18, GLASS, "x")]).xf(at((X + 1.02 * .93 * math.cos(math.radians(q)), .66 * .93 * math.sin(math.radians(q)), z + .33), d)), "tower")
    s.add([hatch(.30, .10, True, "fit").rot("z", 180).move(X + .22, 0, z + .71), periscope(1.35, .048, .034, "attack", BRASS).move(X - .42, 0, z + .7), lathe([(.085, 0), (.075, .10), (.055, .12)], 14, "fit").move(X - .42, 0, z + .7),
           lathe([(.075, 0), (.05, .06), (.05, .30), (.10, .34), (.11, .44), (.06, .52), (0, .54)], 16, BRASS).move(X - .16, .28, z + .7), tube(np.array([(X + .75, -.38, z + .15), (X + .62, -.42, z + .45), (X + .5, -.36, z + .72)]), .014, 5, BRASS)], "tower")

    # along the back: eyes, vents, gratings of the vertical screws, hand rope
    s.add([liftring(.13, .026).rot("z", 90 * k).move(x, 0, top(x)) for x, k in ((-3.3, 0), (-2.85, 0), (4.3, 0), (4.75, 0), (-7.2, 1), (7.6, 1))], "deck")
    for x in (6.35, -5.7):
        s.add([lathe([(.36, -.05), (.36, .05), (.29, .06), (.28, -.05)], 26, "fit").move(x, 0, top(x) - .015), cyl(.29, .01, 26, "dark").move(x, 0, top(x) + .004), bars([(x - .3 * math.cos(math.asin(v / .3)), v, top(x) + .02) for v in (-.2, -.1, 0, .1, .2)], [(x + .3 * math.cos(math.asin(v / .3)), v, top(x) + .02) for v in (-.2, -.1, 0, .1, .2)], .016, 5, "fit")], "deck")
    s.add([lathe([(.07, 0), (.06, .10), (.04, .12), (.04, .26), (.075, .28), (.07, .34), (0, .36)], 14, BRASS).move(x, y, top(x) - .03) for x, y in ((3.0, .0), (-1.1, 0), (-1.45, 0))], "deck")
    X2 = np.array([-6.4, -4.9, -3.6, -2.0, -.6])
    s.add([rail(np.c_[X2, 0 * X2 + k * .34, [top(x) - .045 for x in X2]], .82, 1.6, 1, .013, BRASS, sag=.03) for k in (1, -1)] + [rail(np.c_[X3, 0 * X3 + k * .34, [top(x) - .045 for x in X3]], .82, 1.6, 1, .013, BRASS, sag=.03) for X3 in (np.array([2.8, 4.2, 5.6]),) for k in (1, -1)], "deck")
    for x0, x1 in ((-6.3, -.4), (2.6, 5.7)):                    # wooden footway
        for y in (-.21, -.07, .07, .21):
            x = np.linspace(x0, x1, 7)
            s.add(grid(np.stack([np.c_[x, 0 * x + y - .062, h.deck(x) + .035], np.c_[x, 0 * x + y + .062, h.deck(x) + .035]], 1), mat=PLANKS).solid(.03, -1), "deck")

    # bow: tube with its cap
    s.add([tubemouth(.24, .5, "fit", True).move(10.92, 0, a), rivets(np.stack([0 * t[::2] + 10.72, .30 * np.cos(t[::2]), a + .30 * np.sin(t[::2])], 1), .013, "ship", np.tile([(.8, 0, 0)], (13, 1))), bars([(10.95, 0, a + .27)], [(10.7, 0, a + .42)], .03, 6, BRASS)], "bow")

    # stern: rudders, planes, shafts, screws
    for k in (1, -1):
        w = plan(-10.75, -9.05, a + .30, a + 2.12, aft=.42, fwd=.16, n=6)
        blade = [plate(w, .075, "ship", bevel=.012, plane="xz")]
        for y in (.045, -.045):
            i = np.array([(-10.52, a + .55), (-9.24, a + .55), (-9.24, a + 1.92), (-10.38, a + 1.92), (-10.52, a + 1.78)])
            q = np.c_[i[:, 0], 0 * i[:, 0] + y, i[:, 1]]
            blade += [tube(q, .020, 5, "ship", closed=True), bars([q[0], ((q[0] + q[1]) / 2)], [q[3], (q[2] + q[3]) / 2], .016, 5, "ship")]
        blade += [bars([(-9.05, 0, a)], [(-9.05, 0, a + 2.2)], .055, 12, "fit"), lathe([(.09, 0), (.09, .14)], 14, "fit").move(-9.05, 0, a + 2.08), block([(-9.16, -.07, a + v) for v in (.62, 1.55)], [(-8.9, .07, a + v + .14) for v in (.62, 1.55)], .015, "fit")]
        b = join(blade)
        s.add(b if k > 0 else b.xf(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 2 * a], [0, 0, 0, 1.]])), "stern")
        y = k * .92
        s.add([bars([(-6.0, k * .80, a), (-10.4, y, a)], [(-10.4, y, a), (-10.98, y, a)], .075, 14, "ship"), lathe([(0, 0), (.10, .10), (.135, .35), (.135, 1.5), (.10, 1.65)], 16, "ship", "x").rot("z", 180 + k * -1.6).move(-5.6, k * .80, a), lathe([(.13, -.16), (.13, .16)], 14, "fit", "x").move(-10.35, y, a),
               bars([(-10.35, y, a)] * 2, [(-9.6, k * .30, a + .32), (-9.6, k * .30, a - .32)], .035, 8, "ship"), bars([(-8.0, k * .66, a + .34)], [(-8.0, k * .80, a + .05)], .03, 8, "ship")], "stern")
        s.add(screw(1.55, 3, 1.15, .26, 10, .14, 1.4, BRASS, left=k < 0).move(-11.1, y, a), "screws", "Submarine_Prop_01" if k > 0 else "Submarine_Prop_02", (-11.1, y, a))
        f = hydroplane(.95, 1.05, .07, .55, .35, "ship", stock=.045).move(-8.35, k * .0 + .56, a + .30)
        s.add([f if k > 0 else mirror(f)], "stern")
        f = hydroplane(.75, .8, .07, .6, .25, "ship", stock=.045).move(8.0, .95, a + .15)
        s.add([f if k > 0 else mirror(f), bars([(-7.0, k * .28, a + .92)], [(-9.0, k * .16, a + .62)], .016, 6, BRASS), block((-9.12, k * .0 - .20, a + .57), (-8.98, .20, a + .66), .01, "fit")], "stern")
    s.add([bars([(-7.9, 0, top(-7.9) - .05)], [(-8.05, 0, top(-7.9) + 2.25)], .024, 8, WOODEN, .014), ball(.035, BRASS, 10).move(-8.05, 0, top(-7.9) + 2.27), flag("spain", 1.45, .97, .12).move(-8.07, 0, top(-7.9) + 2.22)], "flag")

    # the commander in his hatch, a sailor aft
    s.add([sailor("#1f2738", "#1f2738", hat="#1f2738", pose=4, vest=None).rot("z", 12).move(X + .22, 0, z - .28), sailor("#26324c", "#cfcabb", hat="#26324c", pose=3, cap="sailor").rot("z", 28).move(-3.95, .05, top(-3.95) + .04)], "crew", soft=True)
    return s.figure(view="152:9", count=True)
