"""UNITED_STATES_TK: M4A3(75)W Sherman of 1944 (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def build():
    T = Tank("M4 Sherman", 591)
    T.paint(color="#4a4a2f", dust=.42, mud=.42, mudline=44, wear=.42, seed=7, dust_color="#a08d6c", mud_color="#5a4832")

    mat.define("crate", "wood #75624a wear=.5 dirt=.7 planks=.7")

    # ---- running gear: three bogies a side
    tr = link("chevron", 42.1, 15.24)
    zw = 25.4 + tr.inn + tr.out
    rw = wheel(25.4, 22.9, "star", tyre=4.5, hub=6.5, hub_out=4, seg=26)
    B = (149, 0, -149)
    rolls = [(b - 28, 83.5, 8.0, wheel(8, 20, "disc", tyre=1.5, hub=3, hub_out=2, bolts_=None, seg=16)) for b in B]
    T.tracks(105.4, tr, (-257, 64, 27, wheel(27, 22, "holes", n=6, hole=(.5, .5), kind="window", tyre=3, hub=7, hub_out=5)),
             (257, 68, 29.2, sprocket(31.5, 13, 37, 4.6, 2.4, hub=8.5, hub_out=5, bolts_=(13, .80))), [(b + d, 25.4, rw) for b in B for d in (-37.5, 37.5)], rollers=rolls, links=79, sag=4)
    fix, arms = vvss(75, zw, 88, 17, -24, 31, 4, 8)
    for b in B:
        T.side(fix.move(b, 105.4, 0), "body")
        T.side(arms.move(b, 105.4, 0), "road", b)
    T.side(yturn([(24, 78), (24, 84), (20, 88), (13, 90), (13, 94)], 30, "cast").move(257, 0, 68) + stamp(bolt(1.4, "hex"), facing(around(18, 10, 88.4))).move(257, 0, 68), "body")
    T.side(yturn([(9, 78), (9, 94), (6, 97)], 20, "cast").move(-257, 0, 64) + block(26, 16, 12, 1.5, mat="cast", back=True).move(-246, 84, 60), "body")

    # ---- hull
    H = Plates(dict(f=(165, 131, 181), s=(246.5, 131, 105), k=(-62, 131, 181), r=(-262, 131, 153), t=(-281, 131, 105), m=(246.5, 81, 105), u=(-281, 81, 105), v=(-264, 81, 60), b=(-246, 81, 44), a=(222, 81, 44), n=(246.5, 81, 60)),
               dict(glacis="f s -s -f", side="f k r t s", roof="f k -k -f", deck="k r -r -k", stern="r t -t -r", shelf="s t u m", flank="m u v b a n", tail="u v -v -u", tail2="v b -b -v", belly="a b -b -a"),
               t=5, weld=1.1, noweld=("a b", "k -k", "m u", "a -a", "m n", "n a", "s t"))
    nose = bulge(rounded([(238, 108), (262, 106), (283, 95), (289, 78), (280, 60), (258, 47), (222, 45), (222, 100)], 14, 4), 166, 12)
    T.add(nose + block(5, 164, 6, .8, back=True).move(243, 0, 104) + bolts([seat((248.6, y, 107), (.75, 0, .66)) for y in np.linspace(-78, 78, 19)], 1.7, "hex", "cast"))
    for y in (-62, 62):                                         # towing eyes with shackles
        T.add(prism(rounded([(270, 92), (296, 88), (298, 78), (290, 73), (276, 74)], 4, 3), y - 2.4, y + 2.4, .7, "cast", 0) + ushackle(5.5, 2.2).rot("x", 0).rot("y", 24).move(293, y, 81))
    # front fenders over the sprockets
    for s in (1, -1):
        P = fillet([(244, 107), (262, 108), (292, 97), (303, 76)], 14, 5)
        f = sheet(P[::-1], 84, 128, .8, .25) + pipe([(x, 128, z) for x, z in P], .9, 0, 6) + bolts([(248, y, 108.6) for y in (90, 104, 118)], 1, "hex")
        f = f + prism([(244, 106), (262, 107), (278, 102), (250, 96)], 83.2, 84.2, .2, keep=0)
        T.add(f if s > 0 else f.mirror("y"))
    # drivers' hatches in the roof, periscopes, ventilator
    for s in (1, -1):
        o = rounded([(-31, -23), (24, -27), (31, 0), (24, 27), (-31, 23)], 8, 3) * (1, s)
        H.put("roof", slab(inset(ccw(o), -2.6), 1.6, .5, keep=0, back=False) + lid(o, 2.6, "dome", handle_=(-16, 0), pad=False).move(0, 0, 1.4) + hinge(16, 1.8, 8, 3).rot("z", 90).move(-4, s * 27, 3) + periscope("m6").rot("z", 0).move(10, 0, 4.6), x=128, y=s * 47)
    H.put("roof", mushroom(15, 11) + eye(3, 1).move(0, 0, 10).scale((.8, 1, .8)), x=140, y=0)
    # glacis: ball machine gun, headlights, lifting rings, spare track, travel lock
    H.put("glacis", ball_mount(14, "m1919", 24).rot("y", -40).move(-2, 0, -2), y=-52, z=141)
    H.put("glacis", turned([(24, -.5), (23, 3), (20, 6), (15, 8.4), (10, 9.2)], 36, "cast"), y=-52, z=141)
    for y in (-101, 101):
        H.put("glacis", eye(6.5, 2.0), y=y, z=167)
        T.add(headlight(8, True, 9).move(214, y * .98, 136.6 + (0 if y > 0 else 0)))
    H.put("glacis", turned([(5, 0), (4.5, 8), (8, 12), (8, 15), (0, 15)], 16).rot("y", -47), y=74, z=134)
    sp = spare_links(tr, 6)
    H.put("glacis", sp.scale((1, .92, 1)), y=34, z=140)
    H.put("glacis", spare_links(tr, 3).scale((1, .92, 1)), y=-6, z=120)
    H.put("glacis", join([block(3, 48, 1.4, .3).move(q, 0, 7.4) + bolts([(q, y, 8.6) for y in (-22, 22)], 1.4, "nut") for q in (-30, 30)]), y=34, z=140)
    H.put("glacis", join([block(3, 48, 1.4, .3).move(q, 0, 7.4) + bolts([(q, y, 8.6) for y in (-22, 22)], 1.4, "nut") for q in (-12, 12)]), y=-6, z=120)
    H.put("glacis", join([block(8, 7, 3, .6).move(-26, y, 0) + pipe([(-26, y, 3), (18, y * .35, 6), (26, y * .35, 6)], 1.7, 3, 7) for y in (-9, 9)]) + turned([(6, -3), (6, 3), (4.4, 3), (4.4, -3)], 18, axis="x").move(24, 0, 9), y=-4, z=158)
    # engine deck: grille doors, filler caps, splash rail
    for s in (1, -1):
        H.put("deck", grille(132, 84, "louvre", 22, 3.6, frame_=4), x=-178, y=s * 44)
        H.put("deck", grille(132, 26, "louvre", 22, 3.6, frame_=4), x=-178, y=s * 101)
        H.put("deck", join([hinge(14, 1.4, 6, 3).rot("z", 90).move(x, s * 1, 3.6) for x in (-45, 0, 45)]), x=-178, y=s * 87)
        H.put("deck", join([handle(14, 4, .9).move(x, 0, 3.6) for x in (-58, 58)]), x=-178, y=s * 22)
        H.put("roof", turned([(9, 0), (8.6, 2), (0, 2.4)], 20) + handle(9, 3, .7).move(0, 0, 2), x=-50, y=s * 112)
    H.extra.append(pipe([(-55, 108, 182), (-60, 100, 184), (-60, 0, 184), (-60, -100, 184), (-55, -108, 182)], 1.6, 10, 6))
    # hull sides: tow cable, clamps, foot steps
    T.add(tow_cable([(150, 133.5, 165), (100, 133.5, 158), (20, 133.5, 156), (-80, 133.5, 156), (-170, 133.5, 150), (-225, 133.5, 141)], 1.6))
    for x, z in ((118, 160), (20, 156), (-80, 156), (-175, 149.5)):
        H.put("side", block(9, 4, 4.4, .8), x=x, z=z, up=(0, 0, 1))
    # rear: idler plates, lamps, tools on the plate, exhaust deflector
    H.put("stern", block(20, 150, 3, .6) + join([block(17, 2, 6, .4).move(0, y, 2) for y in np.linspace(-70, 70, 9)]), z=117, y=0)
    for y in (-116, 116):
        H.put("stern", taillight() + pipe([(-6, -9, 0), (-6, -9, 10), (-6, 9, 10), (-6, 9, 0)], .8, 3, 6), y=y, z=140, turn=90)
    H.put("tail", slab(rect(38, 74, 4), 2, .6, keep=2) + join([hinge(9, 1.4, 6, 3).rot("z", 90).move(x, y, 2) for x in (-12, 12) for y in (-37, 37)]) + handle(12, 4, .9).move(0, 6, 2) + handle(12, 4, .9).move(0, -6, 2), z=82, y=0)
    H.put("tail2", tow_hook(18, 14, 6), y=0, z=53, turn=180)
    for y in (-60, 60):
        H.put("tail", prism(rounded([(-9, 0), (9, 0), (6, 13), (-6, 13)], 3, 2), -2, 2, .5, keep=0) + ushackle(5, 2).rot("x", 90).move(0, 0, 9), y=y, z=72)
    T.add(H)

    # ---- turret with high bustle, gun shield, cupola ring with its two lids
    R, X = 183, 38
    ring_ = turret_ring(87, 181, 2.4)
    T.add(ring_[0].move(X, 0, 0)).add(ring_[1].move(X, 0, 0), "turret")
    r = [16, 40, 60, 50, 30, 22] * 2
    L = [(0, [(90, 40), (70, 66), (10, 89), (-55, 76), (-84, 50), (-93, 25)]), (20, [(97, 50), (78, 76), (10, 97), (-62, 88), (-118, 66), (-133, 34)]), (44, [(92, 50), (72, 73), (8, 93), (-64, 86), (-120, 65), (-136, 34)]), (73, [(66, 42), (48, 60), (2, 75), (-60, 71), (-109, 54), (-122, 30)])]
    shell = cast([(R + z, half(o), r) for z, o in L], 5, 14, top=15, crown=2.5, floor=True).move(X, 0, 0)
    down = lambda x, y, **k: on(shell, (x, y, R + 200), (0, 0, -1), (1, 0, 0), **k)
    left = lambda x, z, s=1, **k: on(shell, (x, s * 250, z), (0, -s, 0), **k)
    g, px = 219, X + 62
    cx, cy = X - 14, -40
    cz = R + 73
    lx, ly = X + 6, 38
    lo = rounded(rect(38, 58), 18, 6)
    ML, MR = seat((lx, ly, cz - 1), (0, .10, 1), (1, 0, 0)), seat((cx, cy, cz))
    shell = pit(pit(shell, circle(27, 32), MR), lo, ML)
    T.add(shell, "turret")
    T.add(snout([(X + 60, 58, g - 30, g + 30, 7), (X + 92, 60, g - 30, g + 30, 6), (X + 95, 58, g - 28, g + 28, 6)], 40), "turret")
    # shield turning with the gun, collar, coaxial gun and sight
    a = np.radians(np.linspace(-62, 62, 13))
    T.add(bulge(np.concatenate([np.stack([px + 44 * np.cos(a), g + 30 * np.sin(a) / math.sin(math.radians(62))], 1), [(px + 6, g + 26), (px + 6, g - 26)]]), 118, 9), "pivot")
    T.add(snout([(px + 36, 24, g - 21, g + 21, 3), (px + 46, 21, g - 18, g + 18, 2.6), (px + 55, 14, g - 13.5, g + 13.5, 2), (px + 62, 12.5, g - 12, g + 12, 2), (px + 64, 11, g - 10.6, g + 10.6, 2)], 28), "pivot")
    T.add(join([port(3.2, 2.0, 2.4).rot("y", 90).move(px + 42.6, y, g + z) for y, z in ((33, 2), (-33, 5))]) + mg("m1919", False, out=16).move(px + 38, 33, g - 1.4), "pivot")
    T.add(stamp(eye(4.5, 1.5, "cast"), [(px + 30, y, g + 24) for y in (-30, 30)]) + bolts([seat((px + 44 * math.cos(q), y, g + 34 * math.sin(q)), (math.cos(q), 0, math.sin(q))) for y in (-52, 52) for q in (-.5, 0, .5)], 1.8, "flat", "cast"), "pivot")
    T.add(barrel(172, 7.5, [(0, 9.4), (40, 9.0), (150, 6.6), (160, 6.6), (172, 6.6)]).move(px + 58, 0, g), "gun")
    # roof fittings
    T.add(turned([(38, -3), (38, 5), (36, 6.4), (28, 6.4), (27, 5), (27, -3)], 48, "cast", crisp=40).move(cx, cy, cz) + bolts(around(33, 16, cz + 6.4), 1.2, "hex", "cast").move(0, 0, 0).move(cx, cy, 0) + block(26, 22, 6, 1, mat="cast").move(cx + 34, cy, cz - 1), "turret")
    T.add(pipe([(cx + 34 * math.cos(q), cy + 34 * math.sin(q), cz + 8.6) for q in np.linspace(-2.6, 2.6, 24)], 1.4, 0, 6, "cast"), "turret")
    hz = cz + 7.0
    for s, h, n in zip((1, -1), split(circle(29, 40)), ("hatchL", "hatchR")):
        T.add(lid(h, 2.6, "dome", handle_=(8, s * 2), pad=s > 0, latch=False, dome=3).move(cx, cy, hz) + join([hinge(9, 1.7, 8, 3).rot("z", 90).move(cx + q, cy + s * 30, hz + 1) for q in (-12, 12)]), n)
    T.add(periscope("m6").move(cx + 6, cy + 13, hz + 4.6), "hatchL")
    T.add((slab(rounded(rect(45, 65), 20, 6), 3, .8, [rounded(rect(38, 58), 18, 6)], "cast", keep=0) + lid(rounded(rect(39.6, 59.6), 19, 6), 2.4, "dome", handle_=(-9, 0), pad=False).move(0, 0, 2.6) + hinge(18, 1.6, 7, 4).rot("z", 90).move(0, 33, 3.4)).xf(ML), "turret")
    T.add(mushroom(17, 12).xf(down(X - 84, 0)) + eye(4, 1.4, "cast").move(X - 118, 0, down(X - 118, 0)[2, 3] - 1), "turret")
    T.add(periscope("m6").xf(down(X + 47, -36, lift=-1.5)) + periscope("m6").xf(down(X + 47, 36, lift=-1.5)), "turret")
    T.add(prism(rounded([(0, 0), (5, 0), (5, 10), (0, 10)], 1, 2), -.5, .5, .1, "gunmetal", 0).xf(down(X + 34, -8)), "turret")
    T.add(aerial(190, bend=24).move(X - 108, 46, down(X - 108, 46)[2, 3] - 1), "turret")
    # pistol port, stowage behind the bustle
    m = left(X - 40, R + 34, 1, flat=6)
    T.add((slab(circle(12, 24), 2.4, .8, mat="cast", keep=0) + hinge(11, 1.6, 6, 3, "cast").move(12, 0, 1) + handle(8, 3, .8).move(-3, 0, 2.2)).xf(m), "turret")
    T.add(roll(108, 9, seed=3).rot("z", 90).move(X - 143, 0, R + 34) + roll(92, 7.5, "strap", seed=5).rot("z", 90).move(X - 141, 3, R + 50), "turret")
    T.add(join([pipe([(X - 128, y, R + 30), (X - 154, y, R + 31), (X - 154, y, R + 62)], 1.0, 4, 6) for y in (-38, 0, 38)]) + pipe([(X - 154, -40, R + 62), (X - 154, 40, R + 62)], 1.0), "turret")
    # heavy machine gun
    ax, az = cx + 40, cz + 24
    T.add(turned([(5, 0), (4.6, 3), (2.8, 4), (2.6, 17)], 16, "armour").move(ax, cy, cz + 4) + prism(rounded([(-4, 0), (6, 0), (8, 9), (-5, 9)], 1.5, 2), -4.6, 4.6, .6).move(ax, cy, cz + 19), "arm")
    T.add(mg("m2").move(-6, 0, 0).move(ax + 6, cy, az + 3), "mg")

    # ---- load on the rear deck
    zd = lambda x: 181 + (x + 62) * .14 + 4.2
    T.add(join([jerrycan().rot("z", 90).move(x, 104, zd(x)) for x in (-232, -214, -196)]) + pipe([(-245, 122, zd(-240) + 26), (-183, 122, zd(-186) + 24)], .9))
    T.add(box_(70, 30, 26, "crate", wood=True).rot("y", -8).move(-206, -100, zd(-206)) + box_(30, 17, 19, latches=1).rot("y", -8).move(-150, -106, zd(-150)) + box_(30, 17, 19, latches=1).rot("y", -8).move(-150, -87, zd(-150)))
    T.add(roll(150, 12, "tarp", 3, seed=8).rot("z", 90).move(-246, 0, zd(-246)) + pack(32, 16, 32, "tarp", 4).rot("z", 90).rot("y", -8).move(-222, -46, zd(-222)) + pack(30, 15, 30, "strap", 9).rot("z", 70).rot("y", -8).move(-222, 34, zd(-222)))
    T.add(shovel(108).rot("y", -8).move(-150, 62, zd(-150)) + axe(90).rot("y", -8).move(-146, 44, zd(-146)))

    # ---- marks
    w = "#d6d3c6"
    st = sign((star(1), w))
    T.mark(st, "body", (-120, 300, 132), (0, -1, 0), h=40, both=True, on=H.shell)
    T.mark(sign((text("COUGAR", 1.5, .85), w)), "body", (40, 300, 137), (0, -1, 0), h=15, on=H.shell)
    T.mark(sign((text("COUGAR", 1.5, .85), w)), "body", (40, -300, 137), (0, 1, 0), h=15, on=H.shell)
    T.mark(sign((text("USA 30117713", 1.5, .8), w)), "body", (-205, 300, 128), (0, -1, 0), h=8, on=H.shell)
    T.mark(sign((text("USA 30117713", 1.5, .8), w)), "body", (-205, -300, 128), (0, 1, 0), h=8, on=H.shell)
    T.mark(sign((text("4", 1.6) | poly([(8.5, 0), (15, 0), (11.7, 7)]) - poly([(10.2, 1), (13.3, 1), (11.7, 4.4)]) | text("37", 1.6).move(18, 0) | poly([(34.5, 0), (41, 0), (37.7, 7)]) - poly([(36.2, 1), (39.3, 1), (37.7, 4.4)]), w)), "body", (400, -26, 97), (-1, 0, -.1), h=8.5, on=nose)
    T.mark(sign((text("C 13", 1.6), w)), "body", (400, 30, 97), (-1, 0, -.1), h=8.5, on=nose)
    n13 = sign((text("13", 1.8, .95), w))
    for s in (1, -1):
        T.mark(n13, "turret", (X - 88, s * 250, R + 40), (0, -s, 0), h=30, on=shell)
        T.mark(st, "turret", (X + 20, s * 250, R + 32), (0, -s, 0), h=32, on=shell)
    T.count()
    return T.done(turret=(X, 0, R), pivot=(px, 0, g), gun=(px + 58, 0, g), ring=(cx, cy, hz), hatchL=(cx, cy + 30, hz + 1), hatchR=(cx, cy - 30, hz + 1), arm=(ax, cy, cz + 5), mg=(ax + 2, cy, az), muzzle=px + 230)
