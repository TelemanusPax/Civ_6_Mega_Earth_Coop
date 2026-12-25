"""RUSSIA_TK: T-34-85 of 1944 with the flattened turret of factory 183 (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def build():
    T = Tank("T-34-85", 610)
    T.paint(color="#3d4631", dust=.32, mud=.6, mudline=62, wear=.4, seed=3)

    # ---- tracks and wheels
    tr = link("waffle", 50, 17.2)
    T.tracks(122.5, tr, (-271, 70, 31.7, roller_drive(27, 38, 6, 5.2, 28)), (262, 72, 25, twin(25, 13, 10, style="holes", n=6, tyre=0, hub=7)),
             [(x, 41.5, twin(41.5, 15, 8, style="spider", tyre=5.5, hub=9.5, hub_out=6)) for x in (186, 94, -14, -106.5, -199)], links=72, sag=7)
    for x in (186, 94, -14, -106.5, -199):                      # swing arms
        T.side(lever((x + 34, 62), (x, 46), 8, 7, 101, 8, False, 0), "road", x)
    T.side(yturn([(25, 88), (25, 97), (22, 100), (14, 101), (14, 104)], 32, "cast").move(-271, 0, 70) + stamp(bolt(1.3, "hex"), facing(around(21, 12, 100.4))).move(-271, 0, 70), "body")
    T.side(yturn([(13, 88), (13, 99), (9, 103)], 24, "cast").move(262, 0, 72), "body")

    # ---- hull
    H = Plates(dict(n=(296, 89, 84), m=(259.6, 89, 105), s=(259.6, 130, 105), f=(173, 88, 155), k=(-28, 88, 155), r=(-246, 95.6, 146), t=(-291.4, 130, 105), u=(-291.4, 89, 105), v=(-298, 89, 99), b=(-239, 89, 40), a=(228, 89, 40)),
               dict(glacis="n m s f -f -s -m -n", nose="n a -a -n", side="s f k r t", roof="f k -k -f", deck="k r -r -k", stern="r t u v -v -u -t -r", under="v b -b -v", flank="n m u v b a", shelf="m s t u", belly="a b -b -a"),
               t=4.5, weld=1.0, noweld=("a b", "m u", "s t", "k -k"))
    H.rivets("stern", 13, 4.5, 1.5, "cone", ["r -r"]).rivets("under", 13, 5, 1.5, "cone", ["v -v"]).rivets("deck", 15, 4, 1.3, "flat", ["r -r"])
    # driver's hatch
    dh = rounded(rect(62, 60), 9, 4)
    H.put("glacis", slab(rounded(rect(70, 68), 12, 4), 1.2, .5, keep=0, back=False), y=36, x=212)
    H.put("glacis", slab(dh, 4.2, 1.4, keep=2) + join([(hinge(13, 2.4, 9, 3) + block(12, 9, 2.4, .6).move(-5, 0, 0)).move(30, y, 3.2) for y in (-19, 19)]) +
          join([(slab(rounded(rect(15, 19), 3, 3), 3.4, 1, keep=0) + slab(rect(3.2, 13), .2, 0, mat="optic", keep=0).move(-3.6, 0, 3.3) + hinge(9, 1, 4, 3).move(8, 0, 2.2)).move(9, y, 3.6) for y in (-14, 14)]) +
          handle(14, 5, .9).move(-22, 0, 4), y=36, x=212)
    # bow machine gun
    H.put("glacis", cast([(-1, rect(64, 50), 24), (6, rect(56, 44, 0, x=1), 21), (13, rect(42, 36, 0, x=6), 17), (18, rect(26, 28, 0, x=9), 13)], 6, 8, top=4), y=-42, x=203)
    H.put("glacis", ball_mount(12.5, "dt", 22).rot("y", -58).move(-9, 0, 8), y=-42, x=203)
    # tow hooks, cable, spare links
    for y in (-62, 62):
        H.put("glacis", tow_hook(15, 13, 5), y=y, x=284, turn=180)
        H.put("under", tow_hook(15, 13, 5), y=y, x=-284, turn=180)
    for y in (-26, 27):
        H.put("glacis", spare_links(tr, 3).rot("z", 90), y=y, x=262)
        H.put("glacis", join([block(20, 2.6, 1.2, .3).move(0, y, 6.4) + bolt(1.5, "nut").move(0, y, 7.4) for y in (-13, 13)]), y=y, x=262)
    q = lambda x, y, h=2.0: (H.at("glacis", x=x, y=y) @ (0, 0, h, 1))[:3]
    H.extra.append(tow_cable([q(284, -52, 7), q(276, -40, 7), q(265, -26, 9.4), q(259, 0, 9.6), q(258, 30, 9.4), q(253, 60, 3), q(246, 84, 1.8), (224, 124, 113), (190, 133, 110), (90, 128, 109), (10, 129, 109.5)], 1.5))
    # fenders and front mudguards
    for s in (1, -1):
        f = sheet([(259, 107), (-296, 107), (-306, 101)][::-1], 127, 150, 1.0, .3) + pipe([(259, 150, 107), (-296, 150, 107), (-306, 150, 101)], .9, 4, 6)
        f += join([prism([(x - .5, 107), (x + .5, 107), (x + .5, 100), (x - .5, 100)], 130, 149, 0) for x in (180, 100, 10, -80, -170, -250)])
        G = Plates(dict(a=(252, 97, 111), b=(252, 150, 109), c=(302, 97, 106), d=(302, 150, 104), e=(325, 97, 76), f=(325, 150, 74), g=(252, 150, 96), h=(300, 150, 86), i=(252, 97, 104), j=(284, 97, 90)),
                   dict(top="a b d c", front="c d f e", skirt="b d f h g", inner="a c e j i"), t=1.0, b=.3, weld=.35, only=("top", "front", "skirt", "inner"), keep=2)
        G.rivets("top", 9, 2.2, .7, "flat", ["a c"], both=False)
        G.put("front", handle(12, 3.4, .7).rot("z", 90), y=123, z=92)
        f = f + G.part + hinge(12, 1.0, 5, 4).move(253, 112, 111.4) + hinge(12, 1.0, 5, 4).move(253, 138, 110.6)
        T.add(f if s > 0 else f.mirror("y"))
    # engine deck
    H.put("deck", slab(rect(100, 82, 6), 2.0, .6, keep=2) + slab(rect(76, 60, 5), 3.4, .8, keep=2).move(0, 0, 1.8) + join([handle(12, 5).rot("z", 90).move(x, y, 1.9) for x in (-44, 44) for y in (-26, 26)]) +
          stamp(block(3.4, 22, 3.0, .6, (.35, .95)), [(x, y, 5) for x in np.linspace(-30, 30, 9) for y in (-15, 15)]), x=-83, y=0)
    H.rivets("deck", 16, 6, 1.2, "flat", ["k -k"])
    for y in (-63, 63):
        H.put("deck", slab(rect(98, 32, 3), 1.6, .5, keep=2) + bolts([(x, v, 1.6) for x in np.linspace(-44, 44, 6) for v in (-13, 13)], 1.2, "cone"), x=-83, y=y)
    for s in ("side", "-side"):                                 # air intakes on the slope
        e = 1 if s == "side" else -1
        H.put(s, grille(40, 112, "bars", 9, 3.4, frame_=3).scale((1, 1, 1)) + net(38, 110, 5.2, .32, 4.0) + slab(rect(44, 116, 2), 5, .7, [rect(38, 110)], keep=0, back=False) + bolts([(x, y, 5) for x in (-20.5, 20.5) for y in np.linspace(-54, 54, 7)], .9, "flat"), x=-92, z=131)
    H.put("deck", grille(66, 168, "louvre", 9, 4.0, frame_=3) + net(62, 162, 5.0, .32, 4.6) + slab(rect(70, 172, 3), 5.4, 1, [rect(61, 163)], keep=0, back=False) + bolts([(x, y, 5.4) for x in (-32.6, 32.6) for y in np.linspace(-80, 80, 9)], 1, "flat"), x=-181, y=0)
    # rear plate
    H.put("stern", slab(circle(31, 36), 2.4, .8, keep=2) + slab(circle(24, 32), 1.6, .8, keep=0).move(0, 0, 2.3) + bolts(around(27.5, 12, 2.4), 1.5, "hex") + join([hinge(12, 2, 9, 3).move(33, y, 1) for y in (-12, 12)]), y=0, z=123)
    for y in (-51, 51):
        H.put("stern", cast([(0, rect(26, 26), 9), (5, rect(24, 24), 9), (13, rect(16, 19, 0, x=4), 8)], 5, 6, top=3) + bolts([(x, v, .2) for x in (-15, 15) for v in (-15, 15)], 1.6, "hex") + slab(rect(36, 36, 6), 1.4, .5, keep=0), y=y, z=124)
        m = H.at("stern", y=y, z=124)
        a, d = (m @ (-1, 0, 6, 1))[:3], m[:3, 0] * -1
        H.extra.append(exhaust([a, a + d * 11 + m[:3, 2] * 6, a + d * 27 + m[:3, 2] * 8], 6.2, 1.05, 7))
    H.put("stern", taillight(), y=-88, z=127, turn=90)
    # sides: drums, tool box, rails
    for s, x in ((1, -205), (-1, -205), (-1, -85)):
        y, z, c = 117, 141, 22
        d = fuel_drum(98, 19.5).rot("x", 0).move(x, 0, 0)
        d = d + join([block(5, 30, 2, .4).rot("x", 0).move(x + q, -4, -1) for q in (-26, 26)])
        d = d.move(0, 126, 113.5)
        T.add(d if s > 0 else d.mirror("y"))
    T.add(box_(96, 20, 20, latches=2, ribs=4).move(72, 139, 108))
    T.add(box_(62, 18, 17).mirror("y").move(95, -139, 108))
    T.add(saw(100).move(-30, -140, 108.6) + join([block(3, 12, 3.6, .3).move(x, -140, 108.2) for x in (-60, 0)]))
    for z, x in ((135, 118), (135, 30)):
        for s in ("side", "-side"):
            H.put(s, handle(44, 7, 1.0), x=x, z=z)
    H.put("side", headlight(8.5, False, 7), x=196, z=130, up=(1, 0, 0))
    H.put("-side", turned([(0, 0), (4, 0), (4.4, 8), (6.5, 13), (5.8, 13), (0, 9)], 14, "gunmetal", "x").move(-4, 0, 8) + block(6, 4, 5, .8), x=200, z=130, up=(1, 0, 0))
    T.add(H)

    # ---- turret (z above the roof)
    R = 155
    o0 = [(97, 40), (84, 62), (40, 88), (-20, 90), (-88, 74), (-112, 42)]
    o1 = [(118, 46), (100, 76), (42, 104), (-26, 105), (-122, 82), (-146, 52)]
    o2 = [(108, 47), (92, 74), (38, 98), (-28, 99), (-118, 78), (-142, 50)]
    o3 = [(80, 44), (66, 64), (26, 82), (-34, 83), (-108, 66), (-130, 44)]
    r = [18, 30, 60, 60, 34, 26] * 2
    body_ = cast([(R + 2, half(o0), r), (R + 24, half(o1), r), (R + 44, half(o2), r), (R + 86, half(o3), r)], 5, 14, top=7, bottom=4, floor=True, bend=lambda x, y, z: z - np.clip(z - R - 24, 0, 70) / 62 * np.clip(x - 28, 0, 90) ** 1.25 * .075).move(55, 0, 0)
    T.add(turned([(84, R - 1), (84, R + 4), (80, R + 5)], 60, "cast").move(55, 0, 0), "turret")
    down = lambda x, y, **k: on(body_, (x, y, R + 140), (0, 0, -1), (1, 0, 0), **k)
    left = lambda x, z, s=1, **k: on(body_, (x, s * 200, z), (0, -s, 0), **k)
    # seam of the casting, weld of the roof
    ro = rounded(half([(64, 37), (32, 65), (-32, 73), (-96, 59), (-121, 36)]), 16, 4)
    T.add(seam(body_, np.c_[ro + (55, 0), np.full(len(ro), R + 140)], (0, 0, -1), 1.0, closed=True), "turret")
    for s in (1, -1):
        T.add(seam(body_, [(97, s * 200, R + 6), (84, s * 200, R + 80)], (0, -s, 0), .9), "turret")
        for x, z in ((130, R + 66), (-35, R + 74)):
            T.add(eye(3.6, 1.2).xf(left(x, z, s)), "turret")
        T.add(handle(52, 7, 1.0).xf(left(20, R + 66, s)), "turret")
        T.add(turned([(6.5, -1), (6.2, 1.4), (4.6, 2.0), (4.2, 3.6), (0, 4.4)], 18, "cast").xf(left(28, R + 26, s)), "turret")
        T.add(slab(rounded(rect(4, 15), 1.5, 2), 1.2, .5, [rect(1.2, 11)], "cast", keep=0, back=False).xf(left(118, R + 52, s, lift=-.2)) + slab(rect(2, 12), .2, 0, mat="dark", keep=0, back=False).xf(left(118, R + 52, s)), "turret")
    T.add(handle(40, 7, 1.0).xf(on(body_, (-300, 0, R + 58), (1, 0, 0))), "turret")
    # cupola with the commander's lid, loader's hatch, ventilators, periscopes
    cx, cy, cz = 10, 37, down(10, 37)[2, 3]
    T.add(cupola(43, 24, 5, "drum", 41, 29, a0=0).move(cx, cy, cz - 1), "turret")
    hz = cz + 24.8
    T.add(lid(circle(33, 40), 2.4, "ribbed", pad=False).move(cx, cy, hz) + join([hinge(10, 1.6, 8, 3).rot("z", 90).move(cx + q, cy + 34, hz + 1) for q in (-13, 13)]) + periscope().move(cx + 14, cy - 8, hz + 2.8), "hatchL")
    lx, ly = 62, -40
    lz = down(lx, ly)[2, 3]
    T.add(slab(circle(31, 36), 3.4, .8, [circle(26, 32)], keep=0).move(lx, ly, lz - 1.6), "turret")
    T.add(lid(circle(28.5, 36), 2.2, "ribbed").move(lx, ly, lz + 1.8) + hinge(20, 1.5, 8, 5).rot("z", 90).move(lx, ly - 30, lz + 2.4), "hatchR")
    for y in (-22, 22):
        T.add(mushroom(15, 11, nb=0).xf(down(-52, y)), "turret")
    T.add(periscope().xf(down(108, 38, lift=-1)) + periscope().xf(down(106, -40, lift=-1)), "turret")
    T.add(aerial(150, bend=10).xf(seat(down(88, 2)[:3, 3])), "turret")

    T.add(pit(pit(body_, circle(29, 32), seat((cx, cy, cz))), circle(26, 32), seat((lx, ly, lz))), "turret")

    # ---- gun: mantlet moves with the pivot, the tube recoils
    g = 200
    T.add(snout([(150, 44, g - 28, g + 23, 5), (168, 45, g - 28, g + 23, 4.4), (178, 43, g - 26, g + 21.5, 3.8), (185, 38, g - 23, g + 19.5, 3.2), (189, 30, g - 19, g + 17, 2.8)], 32) +
          snout([(182, 21, g - 19, g + 19, 2.3), (200, 18.5, g - 17, g + 17, 2.2), (214, 15.5, g - 14.5, g + 14.5, 2), (219, 14.5, g - 13.5, g + 13.5, 2), (220.5, 12.6, g - 11.6, g + 11.6, 2)], 28), "pivot")
    T.add(port(3.0, 1.6, 2).rot("y", 90).move(187, -27, g + 2) + port(2.2, 1.4, 2).rot("y", 90).move(187, 27, g + 9), "pivot")
    T.add(turned([(1.1, 0), (1.0, 15), (.5, 15), (0, 12)], 8, "gunmetal", "x").move(185, -27, g + 2), "pivot")
    T.add(bolts([seat((x, s * 45.4, g + z), (0, s, 0)) for s in (1, -1) for x in (166,) for z in (-12, 10)], 1.6, "flat", "cast"), "pivot")
    T.add(barrel(305, 8.5, [(0, 11.2), (62, 10.6), (62, 9.6), (150, 8.2), (150, 7.9), (305, 6.8)], "").move(205, 0, g), "gun")
    T.add(stamp(turned([(7.9, 0), (8.3, .4), (8.3, 2.4), (7.7, 2.8)], 24, "steelworn", "x"), [(330, 0, g), (430, 0, g)]), "gun")

    # ---- marks: white band and number
    T.coat("white", color="#d9d6ca", dust=.35, wear=.5)
    n = sign((text("213", 1.75, .9, hand=.7) | text("л", 1.6, .9, hand=.6).move(-6.6, 0), "#dcd9cc"))
    band = sign((bar(8, 1.0), "#d9d6ca"))
    for s in (1, -1):
        T.mark(n, "turret", (-32, s * 200, R + 47), (0, -s, 0), h=33, on=body_)
    for a, b in ((40, 112), (150, 210), (248, 320)):
        T.add(wrap(body_, band, (55, 0), R + 47, 13, a, b), "turret")
    for i, (x, y, z, a, l, gr) in enumerate([(-6, 128, 110, 20, 74, "body"), (30, 126, 112, 160, 60, "body"), (62, 122, 116, 60, 50, "body"), (95, -122, 114, -35, 64, "body"), (330, 5, g + 6, 150, 66, "gun"), (290, -6, g + 7, 215, 60, "gun"), (420, 3, g + 6, 165, 56, "gun")]):
        T.add(branch(l, 40, 7.5, .3, i).rot("z", a).move(x, y, z), gr)
    T.count()
    return T.done(turret=(55, 0, R), pivot=(150, 0, g), gun=(205, 0, g), ring=(cx, cy, hz), hatchL=(cx, cy + 34, hz + 1), hatchR=(lx, ly - 30, lz + 2.4), muzzle=510, ground="mud")
