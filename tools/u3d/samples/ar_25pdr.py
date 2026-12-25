"""BRITAIN_AR: Ordnance QF 25-pounder Mark II on carriage Mark I with its firing platform, 1941-45."""
from kit.gun import *

G = "paint #5d684d wear=.55 dirt=.5 rough=.58"
S = "steel dirt=.5 rough=.42"


def build():
    b = rifle(236, 8.76, [(0, 11), (30, 11), (30, 9.8), (118, 9.2), (118, 10.4), (124, 10.4), (124, 7.9), (150, 7.6), (152, 8.4), (156, 8.4), (158, 7.4), (232, 6.3), (232, 7.2), (236, 7.2)], G, trun=(62, -13))
    breech(b, "vwedge", 30, 27, 32, side=-1, back=10)
    brake(b, "ports", mat=G)
    cradle(b, "trough", 14, 168, 24, 27, z=-6, mat=G, straps=4, nails=4.6, top=4.0)
    for y, z, r, o in ((0, -13, 6.4, 6), (-8, -21, 3.6, 4), (8, -21, 3.6, 4)):      # ends of buffer and recuperator
        b.fix(turned([(166, 0), (166, r), (169 + o, r), (170 + o, r * .7), (170 + o, r * .45), (173 + o, r * .42), (173 + o, 0)], 28, G, "x", .2).move(0, y, z))
        b.fix(studs([(169.6 + o, y + math.cos(a) * r * .72, z + math.sin(a) * r * .72) for a in np.arange(6) * np.pi / 3], (1, 0, 0), 1.3, "hex", G))
    b.fix(gear(34, 3, 195, 292, 2.6, 1.6, 5, G).move(62, 9, -13))
    C = Carriage((-6, 118))
    w = disc_wheel(91, 23, 43, "lug", 20, "dish", 8, paint=G, dish=6)
    base = 6.2
    C.wheels.append((w, (0, 89, base + 45.0), True, 0))
    zw = base + 45
    C.add(axletree(178, (30, 26), 2, zw, 0, 0, 9.5, G, G, .34, .3, pins=False))
    C.add(turned([(-60, 7), (60, 7)], 24, G, "y", caps=True).move(0, 0, zw))
    for s in (1, -1):                                           # brake drums
        C.add(turned([(62, 0), (62, 17), (64, 18.5), (74, 18.5), (75, 17), (75, 0)], 40, G, "y", .3).scale((1, s, 1)).move(0, 0, zw))
    C.add(brackets(C.trun, (-8, zw + 14), 33, 2.4, 46, G, 8.5))
    C.add(turned([(zw + 4, 0), (zw + 4, 30), (zw + 9, 31), (zw + 13, 31), (zw + 15, 28), (zw + 15, 0)], 48, G, "z", .4).move(-8, 0, 0))
    # trail: two girders that meet behind the breech, then one box
    side = box_trail([(16, zw + 6), (-40, zw + 9), (-95, zw + 2), (-140, 40), (-172, 27)], [(11, 17), (11, 19), (11, 19), (11, 16), (11, 13)], G, 6, 4)
    side.v[:, 1] += np.interp(-side.v[:, 0], [-20, 30, 100, 172], [29, 29, 24, 10])
    C.add(side.both())
    C.add(box_trail([(-134, 40), (-172, 27), (-205, 17), (-226, 15)], [(36, 7), (31, 11), (24, 12), (15, 10)], G, 6, 1))
    C.add(transom(-60, zw + 9, 9, 10, lambda x: 23, G)).add(transom(-112, zw - 6, 9, 9, lambda x: 18, G))
    C.add(spade(62, 25, G, 4, 8).move(-196, 0, 21)).add(towing_eye((-222, 0, 16), 8, 3.4, 9, G))
    C.add(tube(path([(-150, 13, 44), (-190, 9, 36), (-232, 4, 34), (-262, 3, 47)], 20), np.linspace(2.4, 1.9, 20), 12, G))          # handspike
    C.add(join([tube(path([(-186, s * 13, 26), (-188, s * 22, 28), (-206, s * 21, 26), (-208, s * 10, 22)], 14), 1.1, 8, G) for s in (1, -1)]))
    # shield
    slot = [(-17, 82), (17, 82), (17, 138), (12, 143), (-12, 143), (-17, 138)]
    C.add(shield([(0, 72), (17, 72), (25, 52), (72, 52), (75, 57), (66, 143), (57, 159), (19, 159), (14, 152), (0, 152)], [np.array(slot), hole("hex", 38, 131, 17, 17), hole("rect", -40, 134, 14, 6)], x=26, lean=19, mat=G, top=(147, 14), nails=8,
                 rows=[((-70, 98), (-19, 98)), ((19, 98), (70, 98)), ((25, 54), (25, 144)), ((-25, 54), (-25, 144))], ribs=[((30, 60), (30, 150)), ((-30, 60), (-30, 150)), ((60, 60), (54, 150)), ((-60, 60), (-54, 150))]))
    f = lambda y, z, o=0: (26 - (z - 52) * math.tan(math.radians(19)) * .945 + o, y, 52 + (z - 52) * math.cos(math.radians(19)))
    U = (-math.sin(math.radians(19)), 0, math.cos(math.radians(19)))
    C.add(box(7, 15, 17, G, .5).rot("y", -19).move(f(54, 128, 4))).add(studs([f(54 + i * 5, 128 + j * 6, 7.8) for i in (-1, 1) for j in (-1, 1)], (U[2], 0, -U[0]), 1.6, "hex", G))
    for y, c, z in ((-50, "#8f1d1d", 113), (-50, "#26408a", 104)):
        C.add(box(.3, 18, 9, "paint %s wear=.3 dirt=.4" % c, .05).rot("y", -19).move(f(y, z, .45)))
    C.add(stencil("42", f(-50, 108.5, .55), (0, 1, 0), U, 10)).add(stencil("C 4218", f(50, 72, .4), (0, 1, 0), U, 5)).add(stencil("TARE 35 CWT", f(-46, 62, .4), (0, 1, 0), U, 3))
    # layer's side: wheels, sight, seat
    C.add(beam((-14, 20, 112), (-14, 47, 112), 7, 8, G, .5)).add(sight("panoramic").move(-16, 44, 114))
    for x, z, d, t in ((-30, 100, 26, 90), (-46, 82, 30, 90)):
        C.add(rod([(x, 16, z), (x, 40, z)], 1.5, S)).add(handwheel(d, 4, 2.2, G).rot("z", t).move(x, 40, z))
        C.add(box(11, 9, 11, G, .8).move(x, 24, z)).add(studs([(x + i * 3.6, 28.6, z + j * 3.6) for i in (-1, 1) for j in (-1, 1)], (0, 1, 0), 1.5, "hex", G))
    C.add(turned([(0, 0), (0, 5), (.6, 5.4), (8, 3.4), (8.6, 0)], 40, "paint #b9b29c dirt=.7", "y", .2).move(-30, 44, 114))                 # range cone
    C.add(seat(33, (24, -10, -14), G).move(-86, 40, 76)).add(seat(30, (20, 8, -12), G).move(-92, -38, 74))
    C.add(join([rod([(-100, -36, 52), (-100, -36, 58), (-20, -38, 80), (-20, -38, 74)], 1.3, "ash"), rod([(-104, -41, 50), (-24, -43, 78)], 1.5, "ash")]))
    C.add(platform(203, 24, 16, 0, 5.6, G, 24), "ground")
    return modern_gun("QF25pdr", b, C, elev=33.2)
