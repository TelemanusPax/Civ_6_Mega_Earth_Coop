"""OTTOMANS_TK: Renault FT with the riveted turret and 37 mm gun, in Turkish service (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def build():
    T = Tank("Renault FT", 410, mid=-12, size=34.0)
    T.paint(color="#50544b", camo=[("#8c6e58", .46), ("#6d6a4a", .22)], size=62, soft=1.2, dust=.38, mud=.5, mudline=44, wear=.45, rust=.4, seed=9)

    # ---- tracks: 32 long plates a side round the big front wheel
    y, tr = 70, link("plate", 34, 25.4, spud=3.4, rivets=3, rail=.0 + 7.5, rh=5)
    idler = wheel(54, 22, "ribbed", tyre=0, hub=11, hub_out=9, nr=8, rib=(2.6, 2.4), recess=5, bolts_=(8, 1.3), flange=3.0)
    ro = wheel(9.5, 20, tyre=0, hub=4, hub_out=2, bolts_=None, seg=18, recess=1.5)
    X = np.linspace(92, -108, 9)
    line = lambda x: 98 + (x + 150) * 28 / 268                  # underside of the upper run
    up = [(x, line(x) - 6.6, 7, wheel(7, 18, tyre=0, hub=3, hub_out=2, bolts_=None, seg=14, recess=1.5)) for x in np.linspace(64, -104, 6)]
    T.tracks(y, tr, (-150, 64, 34, sprocket(35, 9, 17, 7, 3.2, holes=6, hub=9, hub_out=8)), (118, 74, 52, idler), [(x, 9.5, ro) for x in X], rollers=up, links=32, sag=2)
    # side girder with its plating, roller bogies, spindle of the front wheel
    o = rounded([(134, 64), (130, 86), (108, 86), (74, 56), (-104, 54), (-132, 80), (-160, 82), (-168, 62), (-138, 20), (98, 20)], [8, 10, 14, 26, 26, 12, 12, 14, 16, 16], 3)
    G = prism(o, 58, 84, 1.0) + upright(slab(inset(ccw(o), 7), 1.0, .4, keep=0, back=False)).move(0, 83.8, 0)
    G = G + bolts([seat((p[0], 84.6, p[1]), (0, 1, 0)) for p in spaced(inset(ccw(o), 3.4), 11, closed=True)], 1.35)
    G = G + upright(slab(rounded(rect(34, 15), 3, 2), 2.6, .8, keep=0)).move(20, 84.4, 37) + bolts([seat((20 + a, 87, 37 + b), (0, 1, 0)) for a in (-13, 0, 13) for b in (-4, 4)], 1.4, "hex")
    G = G + upright(slab(dogbone((118, 74), (76, 70), 12, 7), 3, .8, keep=0)).move(0, 84, 0) + tube([(74, 87, 69), (42, 87, 60)], 2.2, 10, "steelworn") + turned([(3.8, 0), (3.8, 5), (0, 5)], 6, axis="x").flat().rot("y", 16).move(60, 87, 65)
    G = G + yturn([(17, 84), (17, 88), (12, 90), (12, 94), (8, 96), (0, 96)], 26).move(-150, 0, 64) + stamp(bolt(1.5, "hex"), facing(around(14.5, 8, 88.6))).move(-150, 0, 64)
    for x in np.linspace(76, -92, 4):                           # carriers of the lower rollers
        G = G + upright(slab(rounded(rect(40, 9), 3, 2), 1.4, .4, keep=0)).move(x, 84.4, 23) + yturn([(3.4, 84), (3.4, 87.4), (0, 87.4)], 6).flat().move(x, 0, 23)
    T.side(G, "road", 0)
    # beam of the upper rollers on its coil spring
    b = [(82, line(82) - 13), (-124, line(-124) - 13)]
    bm = prism([(b[0][0], b[0][1]), (b[0][0], b[0][1] - 7), (b[1][0], b[1][1] - 6), (b[1][0], b[1][1])], 62, 78, .8)
    bm = bm + join([upright(slab(rounded([(-5, -4), (5, -4), (3.6, 9), (-3.6, 9)], 2, 2), 2, .6, keep=0)).move(x, yy, line(x) - 13) for x in np.linspace(64, -104, 6) for yy in (78, 58)])
    bm = bm + spring(7.5, line(56) - 78, 1.7, 6).move(56, 70, 58) + turned([(9.5, 0), (9.5, 3), (0, 3)], 18).move(56, 70, 55.5) + turned([(9.5, 0), (9.5, 2.4), (0, 2.4)], 18).move(56, 70, line(56) - 22) + tube([(56, 70, 50), (56, 70, line(56) - 14)], 2.4, 10, "steelworn")
    bm = bm + upright(slab(dogbone((-118, line(-118) - 16), (-140, 78), 6, 7), 3, .6, keep=0)).move(0, 76, 0)
    T.side(bm, "road", 0)
    for x, z in ((86, 62), (-96, 62)):                          # cross tubes to the hull
        T.side(yturn([(6, 38), (6, 60)], 16).move(x, 0, z) + yturn([(10, 38), (10, 41)], 16).move(x, 0, z), "body")

    # ---- hull of riveted plates
    s1, s2 = lambda x: 41.4 - .0427 * x, lambda x: 43.9 + .039 * x
    P = dict(a=(152, 46), b=(137, 92), c=(84, 124), d=(76, 152), e=(-30, 152), k=(-30, 46))
    P = {n: (x, s1(x), z) for n, (x, z) in P.items()}
    P.update({n: (x, s2(x), z) for n, (x, z) in dict(m=(-30, 143), g=(-150, 133), h=(-176, 98), i=(-168, 62), j=(-142, 46)).items()})
    H = Plates(P, dict(front="a b -b -a", door="b c -c -b", visor="c d -d -c", roof="d e -e -d", step="e m -m -e", hood="m g -g -m", louvre="g h -h -g", stern="h i -i -h", under="i j -j -i", side="a b c d e m k", eside="m g h i j k", belly="a k j -j -k -a"),
               t=1.6, b=.35, weld=0, keep=2, only=("front", "door", "visor", "roof", "step", "hood", "louvre", "stern", "under", "belly"))
    H.rivets("front stern visor under", 8.5, 3, 1.25).rivets("side eside", 9, 3, 1.25, "rivet", None, 3).rivets("hood roof louvre", 9, 3, 1.1)
    H.rivets("side", 9, 7.6, 1.1, "rivet", ["e k", "c d", "b c"], 6)
    # driver's doors: two wings below, a flap above; vision slits, hinges
    for s in (1, -1):
        w_ = np.array([(-31, 1), (31, 1), (31, 34), (-31, 31)]) * (1, s)
        H.put("door", slab(rounded(ccw(w_), 2, 2), 2, .5, keep=2) + bolts([(a, s * v, 2) for a in np.linspace(-27, 27, 7) for v in (4, 28)], 1.1) + join([hinge(9, 1.7, 7, 3).rot("z", 90).move(a, s * 32.5, 1.2) for a in (-20, 20)]) + handle(10, 4, .9).rot("z", 90).move(-4, s * 9, 2), y=0, z=108.5)
    H.put("visor", slab(rounded(rect(19, 60), 2, 2), 2.0, .5, keep=2) + join([slab(rect(1.4, 13), .2, 0, mat="dark", keep=0).move(1, v, 2) for v in (-18, 0, 18)]) + bolts([(-6, v, 2) for v in np.linspace(-26, 26, 7)], 1.1), y=0, z=139)
    H.put("visor", join([block(7, 5, 4, .8).move(-9, v, 0) for v in (-22, 22)]) + pipe([(-9, -28, 3), (-9, 28, 3)], 1.3, 0, 8, "steelworn"), y=0, z=135)
    for q, x in (("side", 40), ("-side", 40)):
        H.put(q, slit(11, 1.3, 3, 1.6) + bolts([(a, v, 1.6) for a in (-2.6, 2.6) for v in (-7.6, 7.6)], .6), x=x, z=138)
    H.put("front", slab(rounded(rect(12, 30), 3, 2), 1.4, .4, keep=0) + bolts([(0, v, 1.4) for v in (-12, 12)], 1.2), y=0, z=82)
    for v in (-26, 26):
        H.put("front", tow_hook(15, 13, 5), y=v, z=56, turn=180)
    # engine cover: hinged lids, filler caps, louvres, side doors
    for s in (1, -1):
        H.put("hood", slab(rounded(rect(96, 33), 2, 2), 1.4, .4, keep=2) + bolts([(a, v, 1.4) for a in np.linspace(-44, 44, 9) for v in (-13.5, 13.5)], .95) + join([hinge(12, 1.4, 6, 3).rot("z", 90).move(a, -s * 17.5, 1) for a in (-32, 32)]) + handle(11, 4, .8).rot("z", 90).move(0, s * 9, 1.4), x=-88, y=s * 18.5)
        q = "eside" if s > 0 else "-eside"
        H.put(q, slab(rounded(rect(50, 84), 3, 2), 1.4, .4, keep=2) + bolts([(a, v, 1.4) for a in (-21.5, 21.5) for v in np.linspace(-38, 38, 9)], .95) + bolts([(a, v, 1.4) for a in (-10, 0, 10) for v in (-38, 38)], .95) + join([hinge(12, 1.5, 6, 3).move(25, v, 1) for v in (-24, 24)]) + handle(11, 4, .8).move(-14, 0, 1.4), x=-88, z=106)
        H.put(q, stamp(prism([(-2.2, 1.0), (2.4, 1.0), (-1.0, 4.4), (-1.8, 4.2)], -13, 13, .2, keep=0), [(z_, v, 0) for z_ in (-3, 3, 9, 15) for v in (-17, 17)]), x=-88, z=104)
    H.put("louvre", grille(40, 64, "louvre", 8, 3, frame_=3.5), y=0, z=116)
    H.put("stern", slab(circle(8, 20), 2, .6, keep=0) + pipe([(0, 0, 2), (0, 0, 12), (15, 0, 12), (15, 0, 24)], 1.3, 2, 8, "steelworn") + turned([(2, 24), (2, 38), (0, 38)], 10, "ash").move(15, 0, 0), y=0, z=84)
    for v in (-25, 25):
        H.put("stern", tow_hook(14, 12, 5), y=v, z=74, turn=180)
    T.add(H)
    # silencer on the right, tool boxes and tools on the left, spare links
    T.add(muffler(92, 9.5).move(-72, -57, 118) + exhaust([(-118, -57, 127.5), (-134, -57, 127.5), (-146, -57, 122)], 3.6, 1.15, 6) + exhaust([(-26, -57, 127.5), (-14, -57, 127.5), (-10, -44, 127.5)][::-1], 3.2, 1.0, 5) + join([block(5, 24, 3, .5, back=True).move(x, -53, 115) for x in (-102, -42)]))
    T.add(box_(62, 21, 17, latches=2).move(-52, 56, 120) + join([block(5, 24, 3, .5, back=True).move(x, 53, 117) for x in (-74, -30)]))
    H.put("side", shovel(92).rot("z", 90) + join([block(4, 5, 4, .5).move(0, v, 0) for v in (-18, 26)]), x=22, z=117)
    H.put("-side", crowbar(96).rot("z", 90) + join([block(4, 5, 3.4, .5).move(0, v, 0) for v in (-30, 30)]), x=26, z=117)
    H.put("-side", spare_links(tr, 2).rot("z", 90).scale((1, 1, 1)), x=52, z=96)

    # ---- tail skid
    for s in (1, -1):
        a = rounded([(-160, 92), (-176, 60), (-160, 54), (-214, 46), (-262, 26), (-272, 32), (-268, 40), (-222, 62)], [3, 6, 8, 20, 4, 4, 4, 20], 3)
        T.add(prism(a, s * 25 - 1.2, s * 25 + 1.2, .4) + bolts([seat((x, s * 26.4, z), (0, s, 0)) for x, z in ((-170, 80), (-180, 62), (-200, 56), (-220, 54), (-240, 43))], 1.2))
    T.add(sheet(fillet([(-212, 47.5), (-262, 27.5), (-272, 32), (-268, 41)], 5, 5), -27, 27, 1.2) + join([tube([(x, -26, z), (x, 26, z)], 2.2, 10, "armour") for x, z in ((-222, 58), (-186, 66))]) + bolts([seat((x, v, z), (-.38, 0, .92)) for x, z in ((-226, 43.2), (-250, 33.6)) for v in (-20, -7, 7, 20)], 1.1))

    # ---- turret: eight riveted plates with covering strips, dome on top, doors behind
    c, R, H_, g = 22, 153, 46, 178
    oc = lambda r: [(c + r * math.cos(a), r * math.sin(a)) for a in np.radians((22.5, 67.5, 112.5, 157.5))]
    T.add(turned([(55, 0), (55, 3), (51, 3.4)], 48).move(c, 0, R - 1.4))
    U = stack([(R + 2, oc(54)), (R + H_, oc(33))], names=["tf", "t1", "t2", "t3", "tr"], t=2.2, b=.4, weld=0, keep=2, cut=dict(tr=[(dict(y=0, z=R + 24), np.array([(-19, -13), (19, -9), (19, 9), (-19, 13)]))]))
    for f in ("tf", "t1", "t2", "t3", "tr", "-t1", "-t2", "-t3"):
        U.extra.append(bolts(U.line(f, None, 7, 5.2 if f != "tr" else 2.4, 2), 1.05))
    U.rivets("roof", 9, 2.8, .9)
    for i in range(8):
        a = math.radians(22.5 + 45 * i)
        d = np.array([math.cos(a), math.sin(a), 0])
        p, q = d * 54 + (c, 0, R + 2), d * 33 + (c, 0, R + H_)
        n = np.array([d[0] * (H_ - 2), d[1] * (H_ - 2), 21])
        U.extra.append(sheet([(-3.4, -1.2), (0, .3), (3.4, -1.2)], -H_ * .52, H_ * .52, .8, .2).rot("z", 90).xf(seat((p + q) / 2, n, q - p)))
    for s in (1, -1):
        U.put("t2" if s > 0 else "-t2", slit(12, 1.3, 3, 1.8), x=c, z=R + 32)
        U.put("t1" if s > 0 else "-t1", slit(10, 1.3, 3, 1.8), z=R + 32)
        U.put("t3" if s > 0 else "-t3", eye(3.4, 1.2), z=R + 34)
    T.add(slab(circle(48, 32), .5, 0, mat="dark", keep=0).move(c, 0, R + 2) + barrel(26, 3.7, [(0, 6), (26, 6)], mat="gunmetal").move(c - 6, 0, g) + block(20, 11, 14, 1, mat="gunmetal", back=True).move(c - 8, 0, g - 7) + stamp(turned([(1.9, 0), (1.9, 10), (1.6, 11), (0, 16)], 9, "shell"), [(c - 20 + 4.6 * i, 34, R + 4) for i in range(5)]), "turret")
    T.add(U, "turret")
    for s, w_ in ((1, 172), (-1, 105)):                         # doors in the rear: open, one hanging further out
        m = U.at("tr", y=s * 14.5, z=R + 24)
        d = slab(rounded(ccw(np.array([(-20, 0), (20, 0), (20, -10 * s), (-20, -14 * s)])), 1, 1), 1.8, .5, keep=2) + bolts([(v, -2.6 * s, 1.8) for v in np.linspace(-17, 17, 6)] + [(v, -8 * s, 1.8) for v in (-16, 16)], .95) + handle(9, 3.4, .8).move(0, -7 * s, 1.8)
        T.add((d.rot("x", s * w_) + join([hinge(8, 1.5, 6, 3).rot("z", 90).move(v, 0, 0) for v in (-10, 10)])).xf(m), "turret")
    T.add(cupola(21.5, 15, 5, "dome", slit_w=13, flange=4, nb=12).move(c, 0, R + H_ - .4) + turned([(3, 0), (3, 2), (0, 2.6)], 12).move(c, 0, R + H_ + 14.8), "turret")

    # ---- 37 mm gun: square shield on the slope, ball, thick recoil sleeve
    M = U.at("tf", y=0, z=g)
    T.add((slab(rounded(rect(33, 37), 2, 2), 2.4, .7, [circle(12, 24)], keep=2) + bolts([(a, b, 2.4) for a in (-13.5, 0, 13.5) for b in (-15.5, 15.5)] + [(a, b, 2.4) for a in (-13.5, 13.5) for b in (-5, 5)], 1.4) + turned([(14.6, 2.2), (14.2, 3.6), (12, 3.8)], 28)).xf(M), "turret")
    px = M[0, 3] + 2
    T.add(ball(11.8, "cast", 26).move(px - 2.5, 0, g) + turned([(8.6, 6), (8.2, 13), (7.0, 14.5), (6.6, 14.5)], 24, "cast", "x").move(px, 0, g) + turned([(3.4, 0), (3.2, 15), (2.4, 15), (0, 11)], 12, "cast", "x").move(px + 2, 9.0, g + 5.5), "pivot")
    T.add(barrel(66, 3.7, [(0, 6.2), (30, 6.2), (30, 4.6), (52, 4.0), (57, 4.0), (57, 5.2), (66, 5.4)], mat="gunbarrel").move(px + 8, 0, g) + stamp(turned([(6.5, 0), (6.5, 2)], 24, "gunbarrel", "x"), [(px + 20, 0, g), (px + 33, 0, g)]), "gun")
    T.coat("gunbarrel", color="#4a4b46", wear=.7, rust=.25)

    # ---- marks: crescent and star
    w, r = "#ddd8c9", "#a32a26"
    moon = crescent(1, .80, .25) | star(.42, 5, .382, 180).move(.86, 0)
    fl = sign((bar(3.6, 2.4, .25, 0), r), (moon.scale(.72), w))
    for s in (1, -1):
        T.mark(sign((moon, w)), "turret", (c, s * 200, R + 15), (0, -s, 0), h=19, on=U.shell)
        T.mark(fl, "body", (-88, s * 200, 96), (0, -s, 0), h=17)
    T.mark(sign((moon, w)), "body", (400, 13, 67), (-1, 0, 0), h=15, on=H.shell)
    T.mark(sign((text("17", 1.7), w)), "body", (400, -13, 67), (-1, 0, 0), h=13, on=H.shell)
    T.count()
    return T.done(turret=(c, 0, R), pivot=(px, 0, g), gun=(px + 8, 0, g), ring=(c, 0, R + H_), muzzle=px + 74, ground="dry")
