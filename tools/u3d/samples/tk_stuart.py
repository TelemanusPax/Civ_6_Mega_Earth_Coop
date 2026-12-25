"""MARATHAS_TK: M3A3 Stuart of the Indian cavalry, Burma 1944, with its turbaned crew (all measures in cm). stuart() also serves for Mexico, Venezuela, Brazil and the Attu tank"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def stuart(title, paint, marks=None, load=True, commander=None, gunner=None, mid=-8, **show):
    """marks(T, H, shell, X, R) paints; commander, gunner: crewman() parts for the two hatches"""
    T = Tank(title, 460, mid=mid, size=33.5)
    T.paint(**paint)
    # ---- running gear: two bogies, big trailing wheel on the ground
    tr = link("chevron", 29.5, 14.0)
    zw = 25.4 + tr.inn + tr.out
    rw = wheel(25.4, 15, "spoke", tyre=4.5, hub=6.5, hub_out=4, n=5, seg=26)
    B, y = (74, -34), 97
    T.tracks(y, tr, (-134, 38 + tr.inn + tr.out, 38, wheel(38, 14, "spoke", n=5, tyre=4.5, hub=8, hub_out=4, seg=30)), (166, 66, 29, sprocket(31, 14, 25, 4.4, 2.2, holes=0, hub=8, hub_out=5, bolts_=(12, .8))),
             [(b + d, 25.4, rw) for b in B for d in (-33, 33)], rollers=[(x, 87, 7, wheel(7, 14, tyre=1.5, hub=3, hub_out=2, bolts_=None, seg=14)) for x in (104, 18, -66)], sag=3)
    fix, arms = vvss(66, zw, 82, 13, -18, 26, 3, None)
    for b in B:
        T.side(fix.move(b, y, 0), "body")
        T.side(arms.move(b, y, 0), "road", b)
    T.side(lever((-84, 62), (-134, 43), 9, 7, y - 9, 6, True, 0), "back").side(lever((-84, 62), (-134, 43), 9, 7, y + 15, 4, True, 3), "back")
    T.side(yturn([(20, 78), (20, 84), (16, 86), (10, 88), (10, 92)], 26, "cast").move(166, 0, 66), "body")

    # ---- hull
    H = Plates(dict(f=(114, 98, 152), s=(196, 114, 92), k=(-60, 98, 152), r=(-206, 101.7, 138), t=(-214, 114, 92), m=(196, 80, 92), u=(-214, 80, 92), v=(-204, 80, 54), b=(-182, 80, 44), a=(174, 80, 44), n=(196, 80, 58)),
               dict(glacis="f s -s -f", side="f k r t s", roof="f k -k -f", deck="k r -r -k", stern="r t u -u -t -r", shelf="s t u m", flank="m u v b a n", tail="u v -v -u", tail2="v b -b -v", belly="a b -b -a"),
               t=3.5, weld=.9, noweld=("a b", "k -k", "m u", "m n", "n a", "s t"), keep=2.5)
    nose = bulge(rounded([(190, 95), (206, 93), (219, 84), (220, 68), (208, 52), (180, 44), (180, 88)], 12, 4), 164, 10)
    T.add(nose + block(4, 162, 5, .8, back=True).move(194, 0, 92) + bolts([seat((200, q, 95.2), (.6, 0, .8)) for q in np.linspace(-76, 76, 17)], 1.4, "hex", "cast"))
    for q in (-58, 58):
        T.add(prism(rounded([(208, 84), (228, 80), (230, 72), (222, 68), (212, 69)], 3, 3), q - 2, q + 2, .6, "cast", 0) + ushackle(4.6, 1.8).rot("y", 24).move(226, q, 75))
    for s in (1, -1):                                           # sand guards over the sprockets, hatches, lamps
        f = fender(fillet([(236, 70), (224, 92), (194, 100), (186, 100)], 12, 5), 82, 116, .8, .8, 0, 9)
        T.add(f if s > 0 else f.mirror("y"))
        o = rounded(rect(44, 46), 8, 3)
        H.put("roof", slab(inset(ccw(o), -2.4), 1.4, .5, keep=0, back=False) + lid(o, 2.2, "dome", handle_=(-13, 0), pad=False).move(0, 0, 1.2) + hinge(14, 1.6, 7, 3).rot("z", 90).move(0, s * 23, 2.6) + periscope("m6").move(9, 0, 4), x=88, y=s * 38)
        H.put("glacis", headlight(7.5, True, 8).rot("y", -36), y=s * 84, z=122)
        H.put("glacis", eye(4.5, 1.5), y=s * 86, z=142)
        H.put("deck", grille(96, 58, "louvre", 16, 3, frame_=3.5), x=-134, y=s * 32)
        H.put("deck", join([hinge(11, 1.2, 5, 3).rot("z", 90).move(a, s * 1, 3) for a in (-32, 32)]), x=-134, y=s * 62)
        H.put("roof", turned([(8, 0), (7.6, 2), (0, 2.4)], 18) + handle(8, 3, .7).move(0, 0, 2), x=-44, y=s * 84)
        H.put("stern", taillight(), y=s * 92, z=126, turn=90)
        H.put("tail", prism(rounded([(-8, 0), (8, 0), (5, 11), (-5, 11)], 3, 2), -1.8, 1.8, .5, keep=0) + ushackle(4.4, 1.7).rot("x", 90).move(0, 0, 8), y=s * 56, z=74)
    H.put("glacis", ball_mount(12, "m1919", 22).rot("y", -38).move(-2, 0, -2), y=-40, z=126)
    H.put("glacis", spare_links(tr, 6), y=30, z=121); H.put("glacis", join([block(3, 34, 1.4, .3).move(q, 0, 7) + bolts([(q, v, 8.2) for v in (-15, 15)], 1.2, "nut") for q in (-28, 28)]), y=30, z=121)
    H.put("stern", slab(rect(36, 88, 4), 2, .6, keep=2) + join([hinge(8, 1.3, 6, 3).rot("z", 90).move(q, v, 2) for q in (-11, 11) for v in (-44, 44)]) + handle(12, 4, .9).move(0, 0, 2), y=0, z=113)
    H.put("tail2", tow_hook(16, 13, 5), y=0, z=50, turn=180)
    H.put("side", tow_cable([(-20, 110, 2.6), (-24, 60, 2.6), (-18, 0, 2.6), (-20, -80, 2.6), (-8, -150, 2.6)], 1.3), x=-10, z=128)
    for q in ("side", "-side"):
        H.put(q, handle(30, 6, 1.0), x=70, z=138); H.put(q, handle(30, 6, 1.0), x=-110, z=130)
    T.add(H)
    if load:
        zd = lambda x: 152 + (x + 60) * .096 + 3.2
        T.add(box_(120, 34, 30, latches=3, ribs=5).rot("z", 90).move(-190, 0, zd(-190)) + roll(112, 10, "tarp", 3, seed=3).rot("z", 90).move(-190, 0, zd(-190) + 30))
        T.add(join([jerrycan().rot("z", 90).move(x, 84, zd(x)) for x in (-88, -106)]) + pipe([(-78, 102, 172), (-116, 102, 169)], .8) + pack(34, 16, 34, "tarp", 5).rot("z", 8).move(-104, -84, zd(-104)) + pack(28, 15, 28, "strap", 8).move(-140, -84, zd(-140)))
        H.put("-side", shovel(90).rot("z", 90) + join([block(4, 5, 4, .5).move(0, q, 0) for q in (-20, 24)]), x=30, z=138)
        H.put("-side", pick(80).rot("z", 90) + join([block(4, 5, 4, .5).move(0, q, 0) for q in (-20, 20)]), x=30, z=118)

    # ---- turret with its radio bustle
    X, R, g = 24, 153, 181
    r = [14, 26, 44, 60, 18, 14] * 2
    L = [(0, [(58, 32), (46, 50), (8, 59), (-42, 57), (-92, 44), (-100, 30)]), (22, [(57, 32), (45, 49), (8, 58), (-42, 56), (-93, 43), (-101, 30)]), (48, [(50, 29), (39, 44), (6, 52), (-42, 50), (-90, 39), (-97, 27)])]
    shell = cast([(R + 2 + z, half(o), r) for z, o in L], 5, 8, top=3, bottom=2, floor=True, mat="armour").move(X, 0, 0)
    top = R + 50
    left = lambda x, z, s=1, **k: on(shell, (x, s * 250, z), (0, -s, 0), **k)
    ML, MR = seat((X - 26, 25, top)), seat((X - 26, -25, top))
    lo = rounded(rect(44, 42), 7, 3)
    shell = pit(pit(shell, lo, ML), lo, MR)
    T.add(shell, "turret").add(turned([(64, R - 1), (64, R + 3), (60, R + 4)], 52, "cast").move(X, 0, 0), "turret")
    lids = lambda s: lid(ccw(np.array([(-23, 0), (23, 0), (23, s * 22), (-23, s * 22)]) + (0, -s * 0)), 1.8, "flat", handle_=(8, 0), pad=False)
    for s, M, n in ((1, ML, "hatchL"), (-1, MR, "hatchR")):
        T.add((slab(inset(ccw(lo), -2.6), 1.4, .5, [lo], keep=0, back=False)).xf(M), "turret")
        T.add((lid(lo, 1.8, "flat", handle_=(9, 0), latch=True).move(0, 0, 1.6) + join([hinge(10, 1.4, 6, 3).rot("z", 90).move(q, s * 23, 2) for q in (-12, 12)])).xf(M), n)
        for a in (X - 60, X + 20):
            T.add(eye(3.6, 1.2).xf(left(a, R + 42, s)), "turret")
        T.add(seam(shell, [(X + 24, s * 250, R + 6), (X + 21, s * 250, R + 46)], (0, -s, 0), .8), "turret")
    m = left(X - 40, R + 26, 1, flat=6)
    T.add((slab(circle(9, 22), 2, .7, keep=0) + hinge(9, 1.4, 5, 3).move(9, 0, 1) + handle(7, 3, .7).move(-2, 0, 2)).xf(m), "turret")
    T.add(periscope("m6").move(X + 24, -26, top - .5) + mushroom(9, 6).move(X + 22, 18, top - .5) + aerial(170, bend=20).move(X - 88, 20, top - 1), "turret")
    px = X + 50
    T.add(snout([(px - 6, 38, g - 20, g + 20, 7), (px + 12, 38, g - 20, g + 20, 6), (px + 15, 35, g - 17.5, g + 17.5, 5)], 32) + snout([(px + 13, 12, g - 12, g + 12, 2.4), (px + 25, 10, g - 10, g + 10, 2.2), (px + 28, 8, g - 8, g + 8, 2)], 24), "pivot")
    T.add(port(2.6, 1.6, 2).rot("y", 90).move(px + 15, 21, g + 1) + mg("m1919", False, out=14).move(px + 13, 21, g - 2.4) + port(1.8, 1.4, 1.8).rot("y", 90).move(px + 15, -21, g + 5) + bolts([seat((px + 15, v, g + z), (1, 0, 0)) for v in (-30, 30) for z in (-13, 13)], 1.5, "flat", "cast"), "pivot")
    T.add(gun("37 m6").move(px + 20, 0, g), "gun")
    ax, ay = X - 58, -45                                        # machine gun on the right wall
    T.add(turned([(4, 0), (3.6, 3), (2.4, 4), (2.2, 34)], 14).move(ax, ay - 6, R + 34) + block(8, 14, 12, 1).move(ax, ay, R + 34) + prism(rounded([(-3, 0), (4, 0), (6, 7), (-4, 7)], 1.2, 2), -3.6, 3.6, .5).move(ax, ay - 6, R + 66), "arm")
    T.add(mg("m1919").move(ax + 2, ay - 6, R + 73), "mg")
    if commander is not None:
        T.add(commander.move(X - 30, -25, top + 2), "turret")
    if gunner is not None:
        T.add(gunner.move(X - 30, 25, top + 2), "turret")
    if marks:
        marks(T, H, shell, X, R)
    T.count()
    return T.done(turret=(X, 0, R), pivot=(px, 0, g), gun=(px + 20, 0, g), ring=(X - 26, 0, top), hatchL=(X - 26, 48, top + 2), hatchR=(X - 26, -48, top + 2), arm=(ax, ay - 6, R + 34), mg=(ax, ay - 6, R + 70), muzzle=px + 178, **show)


def build():
    def marks(T, H, shell, X, R):
        w = "#d8d3c4"
        e = sign((bar(10, 10), "#2f6b3a"), (bar(10, 4.6, 0, 2.7), "#9e2b25"), (text("52", 1.5, .8).scale(.42).move(-2.5, -1.9), w))
        T.mark(e, "body", (400, -70, 74), (-1, 0, 0), h=15)
        T.mark(sign((text("RANI", 1.6, .9), w)), "body", (60, 300, 113), (0, -1, 0), h=11, on=H.shell)
        T.mark(sign((text("RANI", 1.6, .9), w)), "body", (-90, -300, 113), (0, 1, 0), h=11, on=H.shell)
        for s in (1, -1):
            T.mark(sign((bar(3.4, 3.4), "#2a4f8a"), (bar(2.5, 2.5), "#4a4a2f")), "turret", (X - 66, s * 250, R + 24), (0, -s, 0), h=20, on=shell)
            T.mark(sign((star(1), w)), "body", (-160, s * 300, 113), (0, -s, 0), h=26, on=H.shell)
    drill = "cotton #6c6b45 dirt=.35"
    return stuart("Stuart of the Indian Cavalry", dict(color="#4d4c2e", dust=.45, mud=.5, mudline=52, wear=.42, seed=12, mud_color="#5b3d28", dust_color="#a08360"), marks,
                  commander=crewman("Rajput", "sikh_army", drill, "rim", look=22, beard=1, variant=1, hat_kw=dict(color="#7d7a55")),
                  gunner=crewman("Rajput", "rajput", drill, "point", look=-12, variant=4, turn=8, hat_kw=dict(color="#8c8456")), ground="jungle")
