"""Fletcher-class destroyer, USS Erben (DD-631) as in the photograph of the 1950s: five single 5-inch mounts, two funnels, one set of torpedo tubes, radar tripod."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.warship import *


def build():
    h = Hull(114.8, 12.1, 4.3, [(-57.4, 3.15), (-30, 3.05), (0, 3.45), (18, 4.0), (36, 4.85), (57.4, 6.75)], bow="raked", rake=2.6, stern="round", rake_aft=1.0, rise=(-22, -.9), full=4.2, flare=2.1, top=6.0,
             water=((.44, 2.0, .5), (.55, 1.75, 1.15)), deck=((.40, 2.3, .3), (.56, 2.2, .86)))
    s = Ship("Fletcher", 114.8, "DestroyerA", "usn_haze", hull=h, boot=(-.5, .4), plates=(5.0, 1.5), rivets=0, rust=.35, streak=.45, hungry=.8)
    D = h.zs                                                    # main deck; first superstructure deck
    D1 = lambda x: h.zs(x) + 2.4
    s.add([h.skin(), h.deck(), h.bulwark(-11, 19.5)])
    # ---- hull fittings
    s.add([hawse(h, 54.2, 5.55, 2.1, r=.34, rust=1.2), draught_marks(h, 55.0, -2.5, 1.5), draught_marks(h, -52, -1.5, 1.2)])
    s.add(lettering(h, "631", 50.2, 2.35, 2.9, shadow="@black", slope=.045, w=.58, t=.19, gap=.2))
    r = np.random.default_rng(4)
    h.stain(r.uniform(-55, 50, 46), D(r.uniform(-55, 50, 46)) - .15, length=1.8, width=.1, amount=.42)
    h.stain((28, 6.5, -9, -30, -41), 1.6, length=1.6, width=.16, amount=.5)
    s.add([h.patch(a, b, lambda x: D(x) - .16, lambda x: D(x) - .02, .05) for a, b in ((-57, -11), (19.5, 57))])
    x = np.array([-55, -47.5, -30, -14, 23, 33, 45, 52.5])     # closed chocks at the deck edge
    s.add([many(fairlead(.8), [spot(a, d * (h.y(a, D(a)) - .22), D(a), 0 if d > 0 else 180) for a in x]) for d in (1, -1)])
    # ---- 5-inch mounts
    T = lambda hat=(), **k: turret("usn5", 2.75, 1, 1, .127, 3.5, "slim", front=2.45, taper=(.3, .06, .14), crown=(.42, .34), ports=(.5, .42, 1.15), barbette=.12, extra=[bx(.62, .62, .5, .1, "@dark", (-.7, .75, 2.98))] + list(hat), **k)
    s.mount(T(), 39.6, z=float(D(39.6))).mount(T(), 32.3, z=float(D1(32.3)))
    s.mount(T(), -15.8, z=float(D1(-15.8)), elev=8).mount(T(), -27.2, z=float(D1(-27.2)), yaw=180, elev=20).mount(T(), -37.4, z=float(D(-37.4)), yaw=180, elev=18)
    # ---- deckhouses on the main deck
    fore = sym([(36.2, 0), (36.2, 1.5), (35.0, 3.0), (29.5, 3.9), (18.6, 3.9), (18.6, 0)])
    s.add(house(fore, 2.32, D, doors=[("side", 3), ("aft", 1)], ports=(2.6, 1.6), clutter=.45, seed=2, lip=0))
    s.add(house(rrect(31.4, 5.2, .25, 2, 3.0), 2.32, D, doors=[("side", 4)], ports=None, clutter=.6, seed=5, lip=0))
    s.add(house(sym([(-12.6, 0), (-12.6, 3.1), (-30.0, 3.1), (-31.4, 2.0), (-31.4, 0)]), 2.32, D, doors=[("side", 3), ("aft", 1)], ports=(3.0, 1.6), clutter=.5, seed=7, lip=0))
    wing = sym([(35.9, 0), (35.9, 1.7), (34.9, 3.3), (31.8, 4.0), (30.2, 5.35), (19.6, 5.35), (18.2, 4.1), (14.6, 3.6), (6.6, 3.2), (4.4, 5.5), (-1.6, 5.5), (-3.4, 3.2), (-12.6, 3.3), (-30.2, 3.4), (-31.8, 2.2), (-31.8, 0)])
    s.add(platform(wing, D1, .1, brackets=0))
    s.add(rail(lift(dense(inset(wing, .07)), lambda x, y: D1(x)), 1.05, 3, 1.6, True))
    post = [(x, d * y) for x, y in ((29.6, 5.2), (25, 5.2), (20.6, 5.2), (3.8, 5.3), (-1.2, 5.3)) for d in (1, -1)]
    s.add(bars([[x, y, D(x)] for x, y in post], [[x, y, D1(x)] for x, y in post], .06, 6))
    # ---- bridge
    B = 9.45
    s.add(house(sym([(28.6, 0), (28.6, 1.6), (27.4, 2.9), (18.9, 2.9), (18.9, 0)]), B - 6.45, 6.45, doors=[("side", 1), ("aft", 1)], ports=(2.0, 2.0), clutter=.5, seed=3, lip=0))
    deck = sym([(28.8, 0), (28.8, 1.8), (27.6, 3.1), (27.2, 5.1), (20.6, 5.1), (19.6, 3.4), (16.6, 3.4), (16.6, 0)])
    s.add(platform(deck, B, .12, brackets=1.0, r=(24, 0)))
    for d in (1, -1):
        w = np.array([(27.55, 3.2), (27.15, 5.05), (20.6, 5.05), (19.7, 3.5)])[::-1]
        w = w if d > 0 else w[::-1] * (1, -1)
        s.add(sheet(w, B, B + 1.2, .05)).add(many(bx(.05, .08, 1.1, 0), walls(w, B, 1.3, .2, out=-.1)))
        s.add([lights(.62, 1.25, yaw=d * 80, shutters=True).move(21.2, d * 4.2, B), pedestal(1.2, .12).move(25.6, d * 4.3, B), torus(.16, .05, "@dark", 12, 5).move(25.6, d * 4.3, B + 1.25)])
        s.add([locker(1.7, .75, 1.2).rot("z", 90 * d).move(17.6, d * 2.6, B), bx(1.5, .6, .28, .1, "@canvas", (17.6, d * 2.6, B + 1.18))])
    s.add(rail(np.array([(19.6, 3.35, B), (16.7, 3.35, B), (16.7, -3.35, B), (19.6, -3.35, B)]), 1.05, 3, 1.4))
    pilot = sym([(28.5, 0), (28.35, 1.05), (27.75, 2.0), (26.6, 2.72), (21.4, 2.72), (21.4, 0)])
    s.add(house(pilot, 2.3, B, windows=[dict(z=1.62, w=.62, h=.58, want=lambda n, p: p[:, 0] > 24.2, margin=.12)], doors=[("side", 1), ("aft", 1)], clutter=.25, seed=9, lip=.18))
    F = B + 2.36
    s.add(sheet(inset(pilot, .25)[(inset(pilot, .25)[:, 0] > 26)][np.argsort(inset(pilot, .25)[(inset(pilot, .25)[:, 0] > 26)][:, 1])], F, F + .95, .05, "@canvas"))
    s.add(rail(np.array([(26.4, 2.4, F), (21.5, 2.4, F), (21.5, -2.4, F), (26.4, -2.4, F)]), 1.05, 3, 1.3))
    s.add([pedestal(1.1, .14, "@brass").move(27.2, 0, F), lights(.4, 1.0, yaw=40).move(26.4, 1.9, F), lights(.4, 1.0, yaw=-40).move(26.4, -1.9, F), pole(6.5, .035, .015, 5, "@upper", False).move(27.3, 2.3, F)])
    s.add(spin([(1.7, 0), (1.62, 1.0)], 28).move(24.2, 0, F)).add(director("mk37").move(24.2, 0, F + .95))
    s.add(radar("dish", 1.9).rot("y", -12).move(24.0, 0, F + 4.35)).add(spin([(.3, 0), (.25, .9)], 10).move(23.7, 0, F + 3.05))
    # ---- hedgehogs, ready lockers, 40 mm guns
    for d in (1, -1):
        s.add(hedgehog().rot("z", d * 6).move(28.4, d * 4.0, float(D1(28.4))))
        s.add([locker(1.5, .8, 1.35).rot("z", 90 * d + 20 * d).move(31.2, d * 4.15, float(D1(31.2))), locker(1.2, .7, 1.1).rot("z", 90 * d).move(24.4, d * 4.6, float(D1(24.4))), reel(.36, .7).rot("z", 90 * d).move(22.4, d * 4.6, float(D1(22.4)))])
        z = float(D1(8.2))
        s.add([tub(1.75, 1.1, 2.6, 1.0).move(8.6, d * 2.35, z), aa("bofors2").part(14, d * 62).move(8.6, d * 2.35, z + 2.6), ladder(2.5).rot("z", 180).move(6.95 + .6, d * 2.35, z)])
        z = float(D1(1.4))
        s.add([tub(1.8, 1.1, .5, 1.5).move(1.4, d * 4.3, z), aa("bofors2").part(12, d * 75).move(1.4, d * 4.3, z + .5), solidhouse(rrect(2.6, 1.2, .1, 1, 1.4, d * 5.25), 2.3, float(D(1.4)))])
    # ---- funnels
    z = float(D1(15.2))
    s.add(funnel(14.3 - z, 3.7, 2.5, .5, k=2.3, cap="ring", black=1.75, bands=2, base=.5, pipes=((0, .17, 1.05), (180, .12, .95), (150, .09, .8), (-150, .09, .8)), stays=[(2.4, 3.2, .2), (2.4, -3.2, .2), (-3.0, 3.0, .2), (-3.0, -3.0, .2)]).move(15.0, 0, z))
    z = float(D1(1.6))
    s.add(funnel(14.0 - z, 3.7, 2.5, .5, k=2.3, cap="ring", black=1.75, bands=2, base=.5, pipes=((0, .17, 1.05), (180, .12, .95), (30, .09, .8), (-30, .09, .8)), stays=[(2.4, 3.2, .2), (2.4, -3.2, .2), (-3.0, 3.0, .2), (-3.0, -3.0, .2)]).move(1.8, 0, z))
    s.add([cowl(1.9, .32, a).move(x, y, float(D1(x))) for x, y, a in ((11.8, 1.9, 0), (11.8, -1.9, 0), (5.2, 2.0, 0), (5.2, -2.0, 0), (-2.4, 1.6, 180), (-2.4, -1.6, 180))])
    # ---- mast with its radars; small mast at the second funnel
    m, z = 20.2, float(D1(20.2))
    s.add(tripod(21.4 - z, .33, (6.6, 3.5), .5, r_leg=.17, braces=(8.6,)).move(m, 0, z)).add(pole(8.4, .22, .07, bands=(2.4,)).move(m - .1, 0, 20.6))
    s.add(platform(sym([(2.9, 0), (2.9, .75), (.4, 1.3), (-1.0, .9), (-1.0, 0)]), 21.4, .08, rails=.95, brackets=.9, r=(0, 0)).move(m, 0, 0)).add(platform(rrect(1.8, 1.6, .3, 2, .5), 24.6, .08, rails=.8, brackets=.6, r=(0, 0)).move(m, 0, 0))
    s.add(yard(8.6, .1, m - .3, 20.7, down=B + .8, halyards=5)).add(yard(4.4, .06, m - .3, 23.6, halyards=0, lifts=.8)).add(yard(2.4, .04, m - .3, 27.4, halyards=0, lifts=0, foot=False))
    s.radar(radar("truss", 5.6, 1.7), m + .7, 0, 25.0, 0).radar(radar("truss", 3.3, .75), m + 2.1, 0, 21.9, 1)
    s.add([spin([(.1, 0), (.1, .5), (.28, .55), (.28, 1.0), (0, 1.12)], 12, "@mast").move(m - .3, d * 3.6, 20.9) for d in (1, -1)] + [radar("yagi", .9, .5).move(m, d * 1.5, 23.6) for d in (1, -1)])
    s.add([stay((m - .3, d * .1, 27.6), (m - 5.6, d * 3.3, float(D1(14))), blocks=(.95,)) for d in (1, -1)] + [stay((m, 0, 26.5), (35.0, 0, float(D1(35)) + .2)), stay((m - .2, 0, 27.8), (3.4, 0, 17.4), sag_=.4)])
    s.add([pole(5.6, .12, .05).move(3.4, 0, 12.2), yard(3.6, .05, 3.2, 14.6, halyards=0, lifts=.7, foot=False), bars([[3.4, 0, 12.4]], [[2.8, 0, 12.4]], .08, 5, "@mast"), spin([(.12, 0), (.3, .1), (.3, .7), (.1, .8)], 12, "@dark").move(4.0, .5, 15.0), bars([[3.4, 0, 14.9]], [[4.0, .5, 15.0]], .05, 5, "@mast")])
    # ---- boats
    b = boat_out(7.9, 5.0, 1.3, "crescent", drop=1.9, stern="sharp", cover=True, hull="@upper")
    s.add([b.move(12.6, 4.35, float(D(12.6))), b.mirror("y").move(12.6, -4.35, float(D(12.6)))])
    # ---- torpedo tubes, after guns, depth charges
    s.add(torpedoes(5, shield=True).part(0, 180).move(-7.3, 0, float(D1(-7.3))))
    z = float(D1(-21.4))
    s.add(house(rrect(4.4, 3.4, .5, 3, -21.5), 2.5, z, doors=[("side", 1)], ports=None, clutter=.3, seed=6, lip=0)).add(platform(oval(2.75, 2.4, 24, -21.5), z + 2.5, .1, brackets=.9, r=(-21.5, 0))).add(bulwark(oval(2.75, 2.4, 28, -21.5), z + 2.5, 1.1))
    s.add([aa("bofors4").part(16, 125).move(-21.5, 0, z + 2.5), many(ladder(2.6), [spot(-21.5, d * 1.72, z, 90 * d) for d in (1, -1)])])
    for d in (1, -1):
        for x in (-22.5, -27.0, -31.5):
            k = k_gun()
            s.add((k if d > 0 else k.mirror("y")).move(x, d * 4.75, float(D(x))))
        s.add(depth_rack(8).move(-55.8, d * 1.9, float(D(-55)))).add(float_raft(3.0, 1.5).rot("x", d * 78).move(-9.6, d * 2.95, float(D(-9)) + 1.35))
        s.add([locker(1.6, .6, .8).rot("z", 90 * d).move(x, d * y, float(D(x))) for x, y in ((-41.8, 2.2), (-17.2, 3.3), (-36, 5.0))] + [bollards(.17, .5, .8).move(x, d * (h.y(x, D(x)) - .75), float(D(x))) for x in (-50.5, -34.5, -13.5, 25.5, 43.5, 51.0)])
        s.add([mushroom(.22, .7).move(x, d * y, float(D(x))) for x, y in ((46.8, 1.6), (44.6, 2.2), (-42.6, 3.2), (-45.4, 1.5))])
    s.add([tub(1.45, 1.0).move(-48.8, 0, float(D(-48.8))), aa("oerlikon2").part(15, 180).move(-48.8, 0, float(D(-48.8)))])
    s.add([hatch(1.6, 1.2, .5).move(x, y, float(D(x))) for x, y in ((46.8, 0), (-43.6, 0), (-46, -2.6), (-33.4, 1.6))] + [capstan(.42, .9).move(-52.6, 0, float(D(-52.6))), capstan(.45, .95).move(50.2, 0, float(D(50.2)))])
    s.add([chain([(53.4, d * .7, float(D(53.4)) + .08), (50.6, d * .45, float(D(50.6)) + .3)], .34) for d in (1, -1)] + [breakwater(43.4, 7.5, .55, z=float(D(43.4)))])
    # ---- rails and staffs
    s.add(rail(h.edge(56.6, 19.6, 34, inset=.12), 1.05, 3, 1.9).both()).add(rail(h.edge(-11.0, -56.6, 40, inset=.12), 1.05, 3, 1.9).both())
    s.add(pole(4.4, .06, .035).move(56.7, 0, float(D(56.7)))).add(pole(4.6, .06, .035, mat="@upper").rot("y", -5).move(-56.4, 0, float(D(-56.4)))).ensign("ws_us48.png", -56.8, 0, float(D(-56)) + 4.4, 2.9, 1.55)
    # ---- below the water
    for d in (1, -1):
        s.add(shaft((-30, d * 2.0, -2.8), (-49, d * 2.5, -3.1), .2, [(-48.3, d * 1.1, -1.2)]))
    s.propeller(propeller(3.5, 4), -49.3, 2.5, -3.1).add(rudder(3.1, 3.4, .35).move(-53.2, 0, -.9)).add(bilge_keel(h, -18, 20, -3.2, .6))
    # ---- crew
    men = [(x, d * (h.y(x, D(x)) - .55), float(D(x)), 90 * d, "rail") for x, d in ((-14.5, 1), (-16, 1), (-39, 1), (-44, 1), (24, 1), (-25, -1), (44, 1))] + [(-13.4, 4.3, float(D(-13)), 200), (-18.6, 4.5, float(D(-18)), 20), (-19.6, 4.9, float(D(-19)), 160), (-47, 3.2, float(D(-47)), 0), (-52, -2, float(D(-52)), 90), (47, -1.8, float(D(47)), 30), (9.8, 4.7, float(D(10)), 180), (22.6, 4.3, B, 60, "stand"), (24.2, 4.4, B, 70, "rail"), (26.9, -.9, F, 10, "ease"), (26.6, 1.1, F, 20, "point"), (-20.2, .6, z + 2.5, 120)]
    s.add(crew(men, 2, coat="#8fa0ad", legs="#33506e")).add(crew([(48.4, 1.0, float(D(48.4)), 160, "haul"), (-34.6, 3.6, float(D(-35)), 100), (-50.6, 1.6, float(D(-50)), 250, "haul")], 6, coat=None, legs="#33506e"))
    return s.finish()
