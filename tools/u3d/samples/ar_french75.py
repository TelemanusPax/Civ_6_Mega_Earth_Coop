"""FRANCE_AR: Canon de 75 modele 1897 in the blue-grey of 1914."""
from kit.gun import *

G = "paint #8593a0 wear=.5 dirt=.45 rough=.5"
S = "steel dirt=.5 rough=.42"
W = painted("#8593a0", wear=.5, rough=.55)


def build():
    b = rifle(268, 7.5, [(0, 12.4), (34, 12.4), (34, 11.2), (126, 10.2), (126, 8.3), (252, 6.0), (252, 7.0), (268, 7.0)], G, trun=(132, -16))
    breech(b, "nordenfelt", 34, 27, 29, back=8)
    brake(b, "rollers", mat=G)
    cradle(b, "box", 6, 176, 18, 17, mat=G, straps=5)
    for s in (1, -1):                                           # roller guards along the barrel
        b.fix(beam((128, s * 9.3, -9), (172, s * 9.3, -9), 1.0, 7, G, .2)).fix(studs(along([(131, s * 9.8, -7), (169, s * 9.8, -7)], 7), (0, s, 0), 1.6, "dome", G))
    b.fix(gear(58, 3.4, 200, 262, 2.6, 1.6, 6, G).move(138, 0, -16))
    C = Carriage((0, 90))
    w = wheel(133.5, 14, 6.8, 8.6, 5, (36, 25), wood=W, hub_kind="steel", spoke=(4.0, 5.4), tyre_t=1.4)
    zw = 66.75
    C.wheels.append((w, (0, 75.5, zw), True, 0))
    C.add(axletree(151, (36, 25), 5, zw, 0, 0, 9.0, G, IRON, .42, .5))
    C.add(brackets(C.trun, (-4, zw + 2), 26, 2.0, 40, G, 7.5, holes=0))
    C.add(box_trail([(20, 63), (-40, 62), (-110, 51), (-190, 31), (-262, 16)], [(34, 15), (34, 18), (31, 18), (23, 14), (16, 11)], G, 7.5, 5, lid=[(.52, .66)]))
    C.add(spade(46, 24, G, 3, 14).move(-256, 0, 17)).add(towing_eye((-262, 0, 17), 8, 3.2, 26, G))
    C.add(tube(path([(-226, 6, 26), (-262, 6, 32), (-300, 6, 41), (-322, 6, 48)], 20), np.linspace(2.0, 1.5, 20), 12, "ash"))
    for s in (1, -1):
        C.add(tube(path([(-236, s * 9, 24), (-238, s * 16, 27), (-256, s * 16, 26), (-258, s * 8, 20)], 14), 1.0, 8, IRON))
        C.add(tube(path([(-150, s * 13, 44), (-152, s * 19, 46), (-172, s * 18, 42), (-174, s * 12, 38)], 14), 1.0, 8, IRON))
        # brake shoes that lift the wheels when the gun is in battery
        a = np.radians(np.linspace(196, 226, 9))
        C.add(sweep(np.stack([np.cos(a) * 69.5, 0 * a + s * 75.5, zw + np.sin(a) * 69.5], 1), rrect(8, 5, 1.0, 3), IRON, up=np.stack([np.cos(a), 0 * a, np.sin(a)], 1)))
        C.add(strut((-14, s * 34, zw - 10), (-60, s * 71, 34), 1.7, G)).add(strut((-60, s * 22, 53), (-62, s * 71, 40), 1.5, G))
        C.add(seat(30, (22, -s * 14, -10), G).move(-104, s * 34, 70))
    # shield in two halves with a bridge over the gun, apron below the axle
    C.add(shield([(0, 60), (64, 60), (64, 126), (57, 144), (17, 144), (17, 121), (0, 121)], [hole("rect", 0, 90, 27, 52), hole("rect", 38, 126, 15, 9)], x=20, lean=9, mat=G, nails=7, rows=[((-62, 84), (-18, 84)), ((18, 84), (62, 84))],
                 ribs=[((26, 66), (26, 138)), ((-26, 66), (-26, 138)), ((54, 66), (54, 124)), ((-54, 66), (-54, 124))]))
    C.add(shield([(0, 26), (52, 26), (60, 34), (60, 57), (0, 57)], x=8, lean=-14, mat=G, nails=7))
    C.add(join([turned([(y - 4, 1.4), (y + 4, 1.4)], 10, G, "y", caps=True).move(19, 0, 58.5) for y in (-48, -18, 18, 48)]))
    # laying gear on the left, elevation crank on the right
    C.add(beam((-46, 16, 84), (-46, 27, 84), 6, 7, G, .4)).add(sight("telescope").move(-46, 27, 88))
    C.add(rod([(-58, 14, 74), (-58, 31, 74)], 1.4, S)).add(handwheel(23, 4, 2.0, G).rot("z", 90).move(-58, 31, 74))
    C.add(rod([(-44, -14, 72), (-44, -30, 72)], 1.4, S)).add(handwheel(20, 3, 1.8, G).rot("z", -90).move(-44, -30, 72))
    C.add(sponge(186, 7.5, d=2.6).aim((-236, -16, 26), (-60, -21, 63)))
    C.add(join([hoop((x, y, z), (1, 0, 0), 5, 5, 3, .5, IRON, 1.5) + strap([(x, y, z - 2.5), (x, -11, z - 2.8)], (0, 0, 1), 3, .5, IRON) for x, y, z in ((-84, -20.3, 58), (-180, -17.6, 37.8))]))
    C.add(stencil("Mle 1897", (-85, 15.8, 60), (-1, 0, .16), (.16, 0, 1), 3.4))
    return modern_gun("Canon75", b, C, elev=10, mud=.45)
