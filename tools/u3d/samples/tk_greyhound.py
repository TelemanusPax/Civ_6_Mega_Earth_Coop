"""LUNDA_TK: M8 Greyhound of the Katangese gendarmerie, 1961 (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def build():
    T = Tank("Greyhound of Katanga", 500, size=33.0)
    T.paint(color="#5d5636", dust=.5, mud=.5, mudline=60, wear=.45, fade=.45, seed=5, dust_color="#a8744c", mud_color="#6d3c22")
    AX = (162, -41, -163)

    # ---- wheels, axles, springs
    f = car_wheel(51, 23.5, 25.4, "ndt", "combat", nuts=6, hub=8)
    r = car_wheel(51, 23.5, 25.4, "ndt", "combat", nuts=6, hub=9.5) + yturn([(9, 6), (8.4, 13), (6.4, 14.5), (0, 14.5)], 20)
    T.axles([(AX[0], 51, f, -7), (AX[1], 51, r), (AX[2], 51, r)], 96.5)
    for x, sh in zip(AX, (120, 100, 90)):
        T.axle(axle(178, 5, 15, 0, x > 0, sh * (-1 if x > 0 else 1)).move(x, 0, 48), x)
        T.side(leaf_spring(108, 6.5, 9, .9, 9).move(x, 52, 60) + join([block(9, 8, 10, 1, back=True).move(x + q, 52, 66) for q in (-54, 54)]), "body")
        T.side(pipe([(x, 52, 44), (x + 9, 52, 62)], 3.0, 0, 8), "road", x)

    # ---- hull
    dy = 27 / 70                                                # slope of the sides
    P = dict(a=(243, 88, 106), g=(112, 100, 158), k=(-72, 100, 158), r=(-238, 100 + 12 * dy, 146), s=(-246, 127, 88), w=(98, 127, 88), v=(204, 118, 95),
             b=(228, 64, 50), c=(196, 60, 40), d=(-206, 60, 40), e=(-238, 66, 62), h=(-246, 88, 88), o=(198, 64, 96))
    H = Plates(P, dict(glacis="a g -g -a", roof="g k -k -g", deck="k r -r -k", side="g k r s w", fac1="a g v", fac2="g w v", front="a b -b -a", nose="b c -c -b", belly="c d -d -c", tail="d e -e -d", stern2="e h -h -e", stern="r s h -h -s -r"),
               t=1.6, b=.4, weld=.8, only=("glacis", "roof", "deck", "front", "nose", "belly", "tail", "stern2", "stern"), noweld=("w s", "a a", "v w", "a v"), keep=2, inside=(0, 0, 100))
    T.add(H)
    for s in (1, -1):                                           # inner walls and roofs of the wheel spaces, seen from below
        q = prism([(226, 52), (196, 40), (-206, 40), (-238, 62), (-240, 108), (232, 108)], 58, 61, .3) + block(470, 62, 1.4, .2, back=True).move(-4, 90, 106)
        q = q + prism([(106, 107), (102, 60), (96, 60), (96, 107)], 60, 124, .2) + prism([(18, 107), (18, 62), (13, 62), (13, 107)], 60, 122, .2)
        T.add(q if s > 0 else q.mirror("y"))
    # stowage panels with pressed ribs along the sides
    for s in ("side", "-side"):
        for x0, x1, nb in ((92, 16, 2), (12, -104, 2), (-108, -236, 2)):
            l, x = x0 - x1, (x0 + x1) / 2
            pn = slab(rounded(rect(43, l - 1.4), 2, 2), 1.6, .5, keep=2)
            pn = pn + join([block(4.6, l - 15, 2.0, 1.4).move(v, 0, 1.4) for v in ((-9, 7) if nb == 2 else (0,))])
            pn = pn + bolts([(v, q, 1.6) for v in (-19, 19) for q in np.linspace(-l / 2 + 5, l / 2 - 5, max(3, int(l / 16)))], .9, "flat")
            H.put(s, pn, x=x, z=109)
        H.put(s, join([hinge(12, 1.3, 5, 3).move(0, q, 0) for q in (-26, 26)]), x=54, z=130)
        H.put(s, join([block(6, 5, 1.6, .4).move(0, q, 0) + pipe([(-3, q, 1.6), (0, q, 4), (4, q, 1.6)], .7, 2, 5, "steelworn") for q in (-24, 24)]), x=54, z=91.5)
    # driver's hood with its flaps, one roof lid open
    S = stack([(122, [(176, 68), (74, 72)]), (174, [(150, 58), (82, 60)])], names=["hood", "hside", "hrear"], t=1.6, b=.4, weld=.7, keep=2)
    for y in (-29, 29):
        S.put("hood", visor(38, 21, 2.0), y=y, z=161)
    for q in ("hside", "-hside"):
        S.put(q, slit(15, 1.6, 3, 1.8), x=118, z=162)
    lo = rounded(rect(56, 50), 6, 3)
    for y in (-29, 29):
        S.put("roof", slab(inset(ccw(lo), -2.4), 1.2, .4, [inset(ccw(lo), 2)], keep=0, back=False), x=115, y=y)
    S.put("roof", lid(lo, 1.8, "flat", handle_=(-10, 0), pad=False).move(0, 0, 1.0) + join([hinge(12, 1.3, 6, 3).rot("z", 90).move(q, -26, 2) for q in (-16, 16)]) + periscope("m6").move(12, 0, 2.6), x=115, y=-29)
    S.put("roof", well(24, 40, inset(ccw(lo), 2.2)).move(0, 0, 1.0), x=115, y=29)
    S.put("roof", (lid(lo, 1.8, "flat", handle_=(-10, 0)).move(0, -26, 0).rot("x", -112).move(0, 27, 2.0) + join([hinge(12, 1.3, 6, 3).rot("z", 90).move(q, 27, 1.6) for q in (-16, 16)])), x=115, y=29)
    T.add(S)
    # glacis: headlights with guards, horn, tools
    for y in (-66, 66):
        H.put("glacis", block(12, 14, 3, .6), y=y, x=196)
        T.add(headlight(9.5, True, 9).move(196, y, 126))
    H.put("glacis", turned([(5, 0), (5, 5), (8.5, 9), (9, 17), (7.4, 17), (4, 10), (0, 9)], 20).rot("y", 65).move(0, 0, 9) + block(9, 9, 5, .8), y=42, x=190)
    H.put("glacis", shovel(96).rot("z", 90) + join([block(5, 6, 4, .5).move(0, q, 0) for q in (-22, 26)]), y=0, x=214)
    H.put("glacis", axe(82).rot("z", 90) + join([block(4, 5, 4, .5).move(0, q, 0) for q in (-20, 18)]), y=-4, x=200)
    H.put("glacis", eye(4, 1.3), y=74, x=228); H.put("glacis", eye(4, 1.3), y=-74, x=228)
    H.rivets("glacis", 15, 3.4, 1.0, "flat", ["a -a"])
    for y in (-44, 44):
        H.put("front", slab(rounded(rect(20, 15), 3, 2), 1.2, .4, keep=0) + tow_hook(15, 13, 5), y=y, z=84, turn=180)
    H.put("front", slab(rect(13, 48, 1), .8, .2, keep=0) + bolts([(0, q, .8) for q in (-21, 21)], .8, "hex"), y=0, z=66)
    # rear: engine doors with louvres, silencer, lamps, tow pintle, spare fuel
    for y in (-34, 34):
        H.put("deck", grille(92, 60, "louvre", 15, 3.2, frame_=4), x=-172, y=y)
        H.put("deck", join([hinge(12, 1.3, 6, 3).rot("z", 90).move(q, math.copysign(31, y), 2.6) for q in (-30, 30)]) + handle(13, 4, .8).move(-49, 0, .4), x=-172, y=y)
        H.put("stern", grille(48, 62, "louvre", 8, 3, frame_=4), y=y, z=117)
        H.put("stern", taillight(), y=math.copysign(88, y), z=128, turn=90)
    H.put("stern2", tow_hook(17, 14, 6) + slab(rounded(rect(24, 20), 3, 2), 1.4, .4, keep=0), y=0, z=76, turn=180)
    H.put("deck", muffler(104, 9).rot("z", 90).move(0, 0, 4) + join([block(24, 5, 6, .6).move(0, q, 0) for q in (-32, 32)]) + exhaust([(0, -52, 13), (0, -66, 13), (-14, -70, 13), (-32, -70, 11)], 3.8, 1.1, 8), x=-222, y=6)
    H.put("deck", turned([(8, 0), (7.6, 2.6), (0, 3)], 18) + handle(8, 3, .7).move(0, 0, 2.6), x=-96, y=80)
    for s in (1, -1):                                           # lifting rings, hand rails
        H.put("roof", eye(4.5, 1.4), x=92, y=s * 88)
        H.put("deck", eye(4.5, 1.4), x=-226, y=s * 92)
        H.put("side" if s > 0 else "-side", handle(40, 7, 1.0), x=60, z=147)

    # ---- load
    T.add(join([jerrycan().rot("z", 90).move(x, 90, 158) for x in (-28, -46)]) + pipe([(-18, 90, 182), (-56, 90, 182)], .8))
    T.add(roll(104, 10, "tarp", 3, seed=3).rot("z", 90).move(-198, -8, 153) + pack(34, 17, 32, "tarp", 6).rot("z", 100).move(-190, -76, 151) + pack(28, 15, 28, "strap", 7).rot("z", 80).move(-182, 66, 152))
    T.add(box_(46, 26, 24, ribs=3).move(-106, -84, 155))

    # ---- turret: open on top, two folding covers
    R, X, g = 159, 8, 187
    o0 = [(76, 24), (62, 50), (22, 72), (-26, 73), (-62, 60), (-78, 36)]
    o1 = [(74, 24), (59, 48), (20, 69), (-26, 70), (-64, 58), (-82, 35)]
    o2 = [(66, 22), (52, 44), (17, 63), (-26, 64), (-62, 53), (-79, 32)]
    rr = [16, 34, 46, 46, 30, 22] * 2
    shell = cast([(R + 2, half(o0), rr), (R + 26, half(o1), rr), (R + 54, half(o2), rr)], 5, 10, top=3, bottom=2, floor=True).move(X, 0, 0)
    hole = rounded(half([(26, 40), (-20, 52), (-58, 42)]), 14, 4)
    M = seat((X, 0, R + 54))
    left = lambda x, z, s=1, **k: on(shell, (x, s * 250, z), (0, -s, 0), **k)
    T.add(pit(shell, hole, M, 50), "turret")
    T.add(turned([(74, R - 1), (74, R + 4), (70, R + 5)], 56, "cast").move(X, 0, 0) + turned([(80, R - 1.4), (80, R + .8), (72, R + 1.2)], 56, "armour").move(X, 0, 0), "turret")
    T.add(slab(inset(ccw(hole), -3.4), 1.6, .5, [hole], keep=0, back=False).xf(M), "turret")
    # inside: gunner's seat, breech, ammunition
    T.add(barrel(52, 3.7, [(0, 7), (30, 7), (30, 5.4), (52, 5)], mat="gunmetal").move(X - 12, 0, g) + block(24, 16, 18, 1.5, mat="gunmetal", back=True).move(X - 14, 0, g - 9) + block(24, 26, 5, 1.5, mat="hide", back=True).move(X - 48, 22, R + 14) + stamp(turned([(2.1, 0), (2.1, 13), (1.7, 15), (1.7, 17), (0, 23)], 10, "shell"), [(X - 40 + 5 * i, -44 + 1.0 * i, R + 22) for i in range(7)]), "turret")
    for s, n in ((1, "hatchL"), (-1, "hatchR")):                # covers
        q = split(inset(ccw(hole), -2.2))[0 if s > 0 else 1]
        q = q[np.abs(q[:, 1]) > -1]
        T.add(lid(q, 1.4, "flat", handle_=(8, 0), pad=False, latch=False).xf(M @ seat((0, 0, 1.8))) + join([hinge(10, 1.4, 6, 3).rot("z", 90).move(X + v, s * 50, R + 56.6) for v in (-24, 0)]), n)
    for s in (1, -1):
        T.add(eye(4, 1.3).xf(left(X + 40, R + 46, s)) + eye(4, 1.3).xf(left(X - 58, R + 44, s)) + handle(26, 6, .9).xf(left(X - 6, R + 41, s)), "turret")
        T.add(seam(shell, [(X + 34, s * 250, R + 5), (X + 30, s * 250, R + 50)], (0, -s, 0), .8), "turret")
    m = left(X - 32, R + 22, -1, flat=6)
    T.add((slab(circle(9, 22), 2, .7, keep=0) + hinge(9, 1.4, 5, 3).move(9, 0, 1)).xf(m), "turret")
    T.add(aerial(180, bend=22).move(-52, -82, 158), "body")
    T.add(roll(84, 9, "strap", 2, seed=11).rot("z", 90).move(X - 92, 0, R + 20) + join([pipe([(X - 78, y, R + 18), (X - 104, y, R + 18), (X - 104, y, R + 34)], 1, 4, 6) for y in (-32, 0, 32)]), "turret")

    # ---- 37 mm gun with its small shield, coaxial machine gun
    px = X + 58
    T.add(snout([(px + 6, 36, g - 20, g + 20, 6), (px + 17, 36, g - 20, g + 20, 6), (px + 20, 33.5, g - 17.5, g + 17.5, 5)], 32) + snout([(px + 18, 12, g - 12, g + 12, 2.4), (px + 30, 10, g - 10, g + 10, 2.2), (px + 33, 8, g - 8, g + 8, 2)], 24), "pivot")
    T.add(port(2.6, 1.6, 2).rot("y", 90).move(px + 20, 20, g + 1) + mg("m1919", False, out=14).move(px + 18, 20, g - 2.4) + port(1.8, 1.4, 1.8).rot("y", 90).move(px + 20, -20, g + 5) + bolts([seat((px + 20, y, g + z), (1, 0, 0)) for y in (-29, 29) for z in (-13, 13)], 1.5, "flat", "cast"), "pivot")
    T.add(barrel(158, 3.7, [(0, 6.4), (28, 6.2), (28, 5.0), (62, 4.6), (62, 4.1), (158, 3.0)]).move(px + 24, 0, g), "gun")

    # ---- heavy machine gun on its pintle behind the opening
    ax, az = X - 62, R + 54
    T.add(turned([(6, 0), (5.6, 3), (3.2, 4), (3.0, 20)], 16).move(ax, 0, az) + prism(rounded([(-4, 0), (6, 0), (8, 9), (-5, 9)], 1.5, 2), -4.6, 4.6, .6).move(ax, 0, az + 18), "arm")
    T.add(mg("m2").move(ax, 0, az + 25), "mg")

    # ---- marks: the flag of Katanga with its copper crosses, the band of the squadron
    w, gr, re, cu = "#d9d4c4", "#3f7a4a", "#a8322b", "#b06a38"
    fl = [(bar(15, 10), w), (poly([(-7.5, 5), (-7.5, -5), (7.5, 5)]), re), (poly([(-7.5, -5), (-7.5, -2.6), (4.0, 5), (7.5, 5), (7.5, 2.6), (-4.0, -5)]), gr)]
    fl += [(cross("katanga", .95).move(*q), cu) for q in ((2.6, -3.3), (4.6, -1.9), (6.4, -.5))]
    flag = sign(*fl)
    badge = sign((disc(1), w), (disc(1) - disc(.86), gr), (cross("katanga", .40).move(0, .34) | cross("katanga", .40).move(-.36, -.26) | cross("katanga", .40).move(.36, -.26), cu))
    T.mark(flag, "body", (600, 62, 85), (-1, 0, 0), h=16, on=H.shell)
    T.mark(sign((text("K-21", 1.6), w)), "body", (600, 0, 66), (-1, 0, 0), h=8, on=H.shell)
    T.mark(badge, "turret", (X - 26, 300, R + 27), (0, -1, 0), h=30, both=True, on=shell)
    T.mark(badge, "body", (185, 0, 300), (0, 0, -1), h=26, on=H.shell, up=(1, 0, 0))
    T.mark(flag, "body", (-172, 300, 110), (0, -1, 0), h=20, both=True)
    T.count()
    return T.done(turret=(X, 0, R), pivot=(px, 0, g), gun=(px + 24, 0, g), ring=(X, 0, R + 54), hatchL=(X - 12, 50, R + 57), hatchR=(X - 12, -50, R + 57), arm=(ax, 0, az), mg=(ax, 0, az + 22), muzzle=px + 182, ground="red")
