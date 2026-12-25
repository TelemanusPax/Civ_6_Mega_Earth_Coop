"""PRUSSIA_TK: Sturmpanzerwagen A7V no. 506 "Mephisto", 1918 (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *


def devil():
    """the red devil that carries off a British tank"""
    r, d, g = "#b4493a", "#3a1c16", "#b9b19a"
    limb = lambda P, w: stroke(path(np.array(P, float), 12), w)
    b = poly([(-1.3, 9.2), (-.2, 10.2), (1.2, 9.6), (1.5, 7.6), (1.0, 5.4), (.2, 4.2), (-1.0, 4.4), (-1.6, 6.4)])
    b = b | disc(1.15, .5, 11.4) | poly([(-.4, 12.0), (-.9, 14.0), (.2, 12.5)]) | poly([(1.0, 12.4), (1.9, 13.9), (1.6, 11.8)])
    b = b | limb([(-1.0, 9.4), (-3.0, 9.0), (-3.6, 10.8)], .8) | limb([(1.2, 9.0), (3.2, 8.2), (3.4, 6.4), (1.8, 5.8)], .85) | limb([(.6, 4.8), (2.6, 3.6), (2.0, 1.6), (3.2, .3), (4.2, .5)], 1.0) | limb([(-.6, 4.8), (-1.6, 2.6), (-3.2, 1.2), (-4.4, 1.9)], 1.0)
    b = b | limb([(.8, 5.0), (3.6, 4.6), (5.0, 6.2), (4.4, 8.2)], .4) | poly([(3.7, 8.0), (5.0, 8.3), (4.2, 9.6)])
    tank = poly([(-5.2, 4.3), (-4.4, 6.6), (-1.0, 8.0), (2.4, 7.2), (2.0, 5.4), (-1.4, 4.0)])
    return sign((b.grow(.10), d), (b, r), (tank.grow(.12), d), (tank, g), (stroke([(-4.6, 5.2), (1.9, 6.6)], .25), d), (disc(.28, -2.6, 6.2), d), (limb([(1.2, 9.0), (3.0, 8.1), (3.0, 6.6), (.8, 6.2)], .7), r), (disc(.16, .15, 11.6) | disc(.16, .95, 11.6), d))


def coil_(r, z):
    """a coil of rope"""
    return join([cable([(math.cos(a) * (r - k * 2) , math.sin(a) * (r - k * 2), z + 2 + k * 2.4) for a in np.linspace(0, 6.4, 22)], 1.7, "rope", 3) for k in range(3)])


def build():
    T = Tank("A7V Mephisto", 734, size=36.9)
    T.paint(color="#4f5a40", camo=[("#776a43", .50), ("#5c4634", .34), ("#3b4635", .30)], size=105, soft=14, dust=.3, mud=.55, mudline=52, wear=.4, rust=.35, seed=11, dust_color="#9a8a68")

    # ---- tracks: only their lower half shows below the armour
    tr = link("plate", 50, 25.4, spud=3.2, rivets=2)
    T.tracks(106, tr, (-278, 58, 34, sprocket(37, 9, 30, 6, 3, hub=9, hub_out=4)), (278, 58, 34, wheel(34, 20, "spoke", n=8, tyre=0, hub=9)), [(x, 15, wheel(15, 26, "disc", tyre=0, hub=5, hub_out=3, seg=18, bolts_=None, back=False, recess=2)) for x in np.linspace(-210, 210, 15)], links=54, sag=6)
    for x in (-140, 0, 140):                                    # wheel carriers with their coil springs
        T.side(upright(slab(rounded([(x - 74, 14), (x + 74, 14), (x + 60, 30), (x - 60, 30)], 5, 2), 4, .8, keep=0)).move(0, 124, 0) + stamp(spring(5, 22, 1.4, 5), [(x - 40, 106, 30), (x + 40, 106, 30)]), "road", x)
        T.side(stamp(yturn([(5, 126), (5, 128.4), (2.6, 129.6), (0, 129.6)], 14, "link"), [(q, 0, 22.5) for q in (x - 60, x - 30, x, x + 30, x + 60)]) + stamp(bolt(1.2), facing([(q, 23, 128) for q in np.arange(x - 45, x + 46, 30)])), "road", x)
        T.side(block(120, 40, 5, .6, back=True).move(x, 106, 52), "body")

    # ---- armour box
    cx = lambda y, z: (8160720 - 8470 * abs(y) - 4588 * z) / 20868
    P = dict(a=(366, 0, 114), b=(320, 148, 50), c=(cx(0, 255), 0, 255), d=(cx(126.4, 255), 126.4, 255), g=(cx(0, 243), 0, 243), h=(cx(47, 243), 47, 243), i=(cx(47, 166), 47, 166), j=(cx(0, 166), 0, 166))
    P.update({k + "r": (-v[0], v[1], v[2]) for k, v in P.items()})
    P.update(p=(300, 130, 50), q=(-300, 130, 50))
    H = Plates(P, dict(front="a b d c g h i j", low="a b -b", side="b d dr br", back="ar br dr cr", backlow="ar br -br", roof="c d dr cr -dr -d", belly="b br -br -b"), t=3, b=.5, weld=0, keep=3, inside=(0, 0, 150))
    # rows of rivets along the seams
    R = lambda n, e, gap=11, i=4.2, r=1.45: H.rivets(n, gap, i, r, "rivet", e, 4)
    R("front", ["a b", "b d", "d c", "a j"]); R("front", ["a b"], 11, 10)
    R("low", ["a b", "a -b"]); R("low", ["a b", "a -b"], 11, 10); R("low", ["b -b"], 22)
    R("side", None); R("back", None); R("back", ["ar br"], 11, 10); R("backlow", None); R("roof", None, 12, 5, 1.2)
    # seams between the side plates: covering strips with rivets
    for x in (-215, -108, 0, 108, 215):
        m = H.at("side", x=x, z=152)
        s = block(196, 11, 1.1, .35) + bolts([(q, v, 1.1) for q in np.linspace(-93, 93, 18) for v in (-3.4, 3.4)], 1.15)
        H.extra.append((s if abs(x) < 200 else s).xf(m)); H.extra.append(s.xf(H.at("-side", x=x, z=152)))
    for s in ("side", "-side"):
        for z in (68, 158):
            H.put(s, bolts([(0, v, 0) for v in np.linspace(-290, 290, 46)], 1.05), x=0, z=z)
        for x in np.linspace(-270, 270, 7):                     # hinged skirts
            H.put(s, hinge(11, 1.5, 7, 3), x=x, z=70)
    # doors: right side at the front, left side at the rear
    for s, x in (("side", 262), ("-side", -262)):
        d = slab(rounded(rect(134, 56), 3, 2), 2.2, .6, keep=2) + bolts([(a, b, 2.2) for a in np.linspace(-62, 62, 12) for b in (-24.5, 24.5)], 1.2) + bolts([(a, b, 2.2) for a in (-63.5, 63.5) for b in (-16, -8, 0, 8, 16)], 1.2)
        d = d + handle(18, 5, 1.1).rot("z", 90).move(12, 19, 2.2) + handle(18, 5, 1.1).rot("z", 90).move(-34, 19, 2.2) + slit(12, 1.4, 2.5, 1.6).move(38, 0, 2) + join([hinge(14, 2, 9, 3).move(0, 0, 0).rot("z", 90).move(a, -29, 1) for a in (-42, 0, 42)])
        H.put(s, d, x=x * .955, z=150)
        H.put(s, block(5, 44, 1.2, .3).move(-78, 0, 0) + bolts([(-78, v, 1.2) for v in (-18, -6, 6, 18)], 1.1) + pipe([(-78, -15, 0), (-82, -15, 5), (-112, -15, 6), (-112, 15, 6), (-82, 15, 5), (-78, 15, 0)], 1.2, 4, 7), x=x * .955, z=150)
    # machine gun stands: two on every side, two at the rear
    def stand(r=17):
        o = slab(rounded(rect(64, 48), 4, 2), 1.6, .5, [rounded(rect(44, 28), 5, 3)], keep=2) + bolts([(a, b, 1.6) for a in (-28, -14, 0, 14, 28) for b in (-20, 20)], 1.3) + bolts([(a, b, 1.6) for a in (-28, 28) for b in (-9, 9)], 1.3)
        return o + yturn([(0, -13.8), (r - .4, -13.8), (r, -13.2), (r, 13.2), (r - .4, 13.8), (0, 13.8)], 30, "armour").rot("z", 90).scale((1, 1, .62)).move(0, 0, -5) + slab(rect(44, 28), .2, 0, mat="dark", keep=0).move(0, 0, .3)
    gun = mg("mg08", False, out=62).rot("y", -90)
    for s, xs in (("-side", (150, -52)), ("side", (96, -150))):
        for x in xs:
            H.put(s, stand() + gun.move(0, 0, 2), x=x, z=178, up=(0, 0, 1))
            H.put(s, pipe([(-6, 0, 40), (-16, 0, 30), (-15, 0, 12)], 1.0, 5, 6, "strap"), x=x, z=178)
    for y, f in ((66, "back"), (-66, "-back")):
        H.put(f, stand() + gun.move(0, 0, 2), y=y, z=182)
    # vision flaps in front, on the sides and at the rear
    flap = slab(rounded(rect(19, 42), 1.5, 2), 2, .5, keep=2) + bolts([(-6, a, 2) for a in (-17, 17)] + [(6, a, 2) for a in (-17, 17)], 1.2)
    vis = slab(rect(16, 40), .3, 0, mat="dark", keep=0) + slab(rounded(rect(24, 50), 2, 2), 1.2, .4, [rect(16, 40)], keep=0, back=False)
    for f, y, z in (("front", 72, 202), ("-front", -72, 202), ("back", 24, 200), ("-back", -24, 200)):
        H.put(f, vis + flap.move(0, 0, 0).rot("y", 100).move(12, 0, 9) + join([hinge(10, 1.7, 8, 3).move(12, a, 1.2) for a in (-13, 13)]) + flap.scale((.6, 1, 1)).rot("y", -78).move(-11.5, 0, 6) + join([hinge(10, 1.5, 6, 3).move(-12, a, 1.2) for a in (-13, 13)]), y=y, z=z)
    for s in ("side", "-side"):
        for x in (22, -205 if s == "side" else 205):
            H.put(s, flap.scale((.7, .7, 1)) + slit(13, 1.3, 2, 1.4).move(0, 0, 1.8) + join([hinge(8, 1.4, 6, 3).move(8, a, 1.0) for a in (-9, 9)]), x=x, z=205)
    # lower front: towing hooks, lamp scoop, brackets
    for f, sx in (("low", 1), ("backlow", -1)):
        for y in (-78, 78):
            H.put(f, tow_hook(20, 16, 6), y=y, z=60 + 6, turn=180)
    for y, f in ((88, "front"), (-88, "-front")):
        H.put(f, block(9, 22, 2, .5) + bolts([(0, a, 2) for a in (-7, 7)], 1.8, "hex") + block(14, 8, 3, .5).move(-10, 0, 0), y=y, z=138)
    c = turned([(12, 0), (11, 8), (6, 24), (2, 30), (0, 30)], 20)      # half cone: cover of a lamp
    H.put("-front", c.keep(c.centers()[:, 0] > -.1).rot("y", -90).rot("x", 180).rot("y", 180), y=-110, z=94)
    H.put("front", slab(rounded(rect(22, 104), 8, 3), 1.6, .5, keep=2) .scale((1, .5, 1)) + bolts([(a, b, 1.6) for a in (-7, 7) for b in (-20, -7, 7, 20)], 1.3), y=27, z=153)
    H.put("-front", slab(rounded(rect(22, 104), 8, 3), 1.6, .5, keep=2).scale((1, .5, 1)) + bolts([(a, b, 1.6) for a in (-7, 7) for b in (-20, -7, 7, 20)], 1.3), y=-27, z=153)
    T.add(H)
    T.add(slab(rect(76, 96), 2, 0, mat="dark", keep=0).xf(seat((292, 0, 205), (1, 0, 0))) + block(60, 94, 2, 0, mat="dark", back=True).move(296, 0, 163) + block(44, 94, 2, 0, mat="dark", back=True).move(290, 0, 243))

    # ---- cab on the roof
    C = stack([(255, [(84, 66), (-84, 66)]), (322, [(70, 52), (-70, 52)])], names=["cfront", "cside", "crear"], t=2.2, b=.5, weld=0, keep=2)
    C.rivets("cfront cside crear", 9, 3.4, 1.1).rivets("roof", 11, 3.6, 1.0)
    for f, w_, pos in (("cfront", 26, dict(y=30)), ("cfront", 26, dict(y=-30)), ("crear", 26, dict(y=30)), ("crear", 26, dict(y=-30)), ("cside", 28, dict(x=38)), ("cside", 28, dict(x=-38)), ("-cside", 28, dict(x=38)), ("-cside", 28, dict(x=-38))):
        C.put(f, visor(w_, 17, 1.8), z=298, **pos)
    C.put("cside", handle(30, 5, 1), x=0, z=272); C.put("-cside", handle(30, 5, 1), x=0, z=272)
    for y in (-26, 26):
        C.put("roof", slab(rounded(rect(96, 44), 3, 2), 2, .5, keep=2) + bolts([(a, b, 2) for a in np.linspace(-42, 42, 8) for b in (-18, 18)], 1) + handle(14, 4, .9).move(0, 0, 2) + join([hinge(12, 1.6, 8, 3).rot("z", 90).move(a, (24 if y > 0 else -24), 1) for a in (-30, 30)]), x=0, y=y)
    T.add(C)
    H2 = join([grille(70, 60, "louvre", 9, 3).move(x, y, 255) for x in (170, -170) for y in (-52, 52)] + [mushroom(11, 9).move(x, 0, 255) for x in (118, -118)] + [eye(5, 1.6).move(x, y, 255) for x in (240, -240) for y in (-90, 90)])
    H2 = H2 + exhaust([(-262, 118, 90), (-262, 158, 88), (-300, 160, 84)], 6, 1.1, 8)
    T.add(H2)

    # ---- gun: curved shield turns with the "turret" bone, whose pivot stands behind the opening
    X, g = 292, 204
    a = np.radians(np.linspace(-88, 88, 25))
    sh = np.array([np.stack([X + 52 * np.cos(a), 44 * np.sin(a), 0 * a + z], 1) for z in (168, 169, 239, 240)])
    shield = grid(sh, mat="armour").solid(2.5, -1)
    T.add(shield + slab(np.concatenate([np.stack([X + 51 * np.cos(a), 43 * np.sin(a)], 1)]), 2, .4, keep=0).move(0, 0, 239.5) + bolts([seat((X + 52.1 * math.cos(q), 44 * math.sin(q), z), (math.cos(q) * 44, math.sin(q) * 52, 0)) for q in np.linspace(-1.2, 1.2, 9) for z in (173, 235)], 1.3), "turret")
    T.add(slab(rounded(rect(30, 24), 3, 2), 2, .5, [rect(20, 13)], keep=0).xf(seat((X + 52, 0, g), (1, 0, 0))) + slab(rect(6, 14), 2, .4, [rect(2.5, 9)], keep=0).xf(seat((X + 50.6, 12, g + 24), (1, .25, 0))), "turret")
    T.add(snout([(X + 40, 10, g - 14, g + 14, 3.5), (X + 60, 10, g - 13, g + 13, 3.2), (X + 66, 9.4, g - 9.4, g + 9.4, 2)], 24, "armour") + snout([(X + 50, 5, g + 9, g + 17, 3), (X + 84, 4.6, g + 9.5, g + 16, 3)], 14, "armour"), "pivot")
    T.add(barrel(118, 5.7, [(0, 8.6), (52, 8.4), (52, 7.4), (108, 6.2), (108, 7.3), (118, 7.3)], mat="gunbarrel").move(X + 26, 0, g), "gun")
    T.coat("gunbarrel", color="#4d5245", wear=.7, rust=.2)

    # ---- marks
    w, y = "#d9d2bd", "#c9ba7c"
    k = cross("iron", 1, .42)
    ic = sign((k.grow(.075), y), (k, "#1a1815"))
    T.mark(ic, "body", (600, 0, 141), (-1, 0, 0), h=47, on=H.shell + H.extra[-2] + H.extra[-1])
    T.mark(ic, "body", (-600, 0, 146), (1, 0, 0), h=52, on=H.shell)
    for s in (1, -1):
        T.mark(ic, "body", (54, s * 400, 122), (0, -s, 0), h=54, on=H.shell)
        T.mark(ic, "body", (-161 * s, s * 400, 122), (0, -s, 0), h=54, on=H.shell)
    name, dv = sign((text("Mephisto", 1.5, font=True), w)), devil()
    T.mark(name, "body", (600, -92, 236), (-1, 0, 0), w=62, on=H.shell)
    T.mark(dv, "body", (600, 114, 205), (-1, 0, 0), h=48, on=H.shell)
    T.mark(dv, "body", (-600, -96, 128), (1, 0, 0), h=60, on=H.shell)
    T.add(roll(150, 12, "tarp", 3, seed=2).rot("z", 90).move(-208, 0, 256) + coil_(30, 256).move(222, 58, 0))
    T.count()
    return T.done(turret=(X, 0, 168), pivot=(X + 20, 0, g), gun=(X + 26, 0, g), muzzle=X + 146, ground="mud")
