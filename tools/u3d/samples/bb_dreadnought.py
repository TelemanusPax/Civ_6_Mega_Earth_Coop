"""HMS Dreadnought, 1906: ten 12-inch guns in five twin turrets, tripod mast behind the fore funnel, torpedo nets along the side."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.warship import *


def build():
    h = Hull(160.6, 25.0, 8.6, [(-80.3, 5.5), (0, 5.4), (80.3, 5.6)], stern="cruiser", rake_aft=1.2, rise=(-46, -2.2), top=5.5, full=7,
             bow=[(-8.6, 12), (-8.1, 6), (-7.2, 2.4), (-5.6, .5), (-4.2, 0), (-2, .3), (0, .9), (3, 1.3), (6, 1.35), (9, 1.35)], water=((.44, 2.0, .85), (.46, 1.9, 1.0)), deck=((.45, 2.5, .72), (.46, 2.3, .92)))
    s = Ship("Dreadnought", 160.6, "Battleship", "rn1906", hull=h, boot=(-.6, .35), plates=(5.5, 1.35), rivets=.4, rust=.4, streak=.5)
    U, F = 5.5, 8.3                                             # upper deck and forecastle deck
    s.add([h.skin(), h.deck()])
    fc, zf, yf = h.raised(21, lambda x: F - h.zs(x) + .5 * np.clip((x - 40) / 40, 0, 1) ** 2, setback=[(21, 3.3), (36, 1.0), (43, 0)], slant=4.5)
    s.add(fc)
    # ---- the side: belt line, nets, scuttles, anchors
    s.add([h.patch(-76, 77, 2.15, 2.32, .06, mat="@dark"), h.patch(-60, 62, 5.25, 5.38, .08)])
    s.add(nets(h, 41, -72, 5.0, 1.9, n=13, l=10.0))
    s.add([scuttles(h, 38, 74, 3.95, 3.1, .17, stain=.8), scuttles(h, -70, 34, 3.95, 3.6, .17, skip=[(10, 14), (-16, -12)]), scuttles(h, 46, 72, 6.9, 4.4, .17, stain=.8)])
    x = np.arange(24, 41, 2.9)
    s.add([many(scuttle(.17, "@hull"), frames4(np.c_[x, d * (yf(x) + .02), 0 * x + 6.9], np.c_[0 * x + .06, 0 * x + d, 0 * x])) for d in (1, -1)])
    s.add([draught_marks(h, x, -3.2, 2.0) for x in (77.6, -71)])
    s.add([hawse(h, 70.5, 6.5, 3.0, rust=1.4), hawse(h, 66.0, 6.4, 3.0, sides=(-1,), rust=1.2), bilge_keel(h, -30, 34, -6.9, .9)])
    r = np.random.default_rng(8)
    h.stain(r.uniform(-74, 76, 60), 2.1, length=2.0, width=.16, amount=.5)
    h.stain(r.uniform(-74, 40, 46), 4.9, length=2.4, width=.13, amount=.45)
    # ---- main armament
    q = opengun(.076, 2.9, h=.75, shield=None)
    pair = lambda *p: [q.part(6, a).move(x, y, 2.45) for x, y, a in p]
    T = lambda b, roof=(), **k: turret("rn12", 2.25, 2, 2.2, .305, 9.4, front=2.05, barbette=b, base=4.0, hoods=[(1.3, 1.9), (1.3, -1.9), (-.4, 0)], extra=roof, crown=(.8, .16), **k)
    s.mount(T(.25, pair((-2.6, 1.3, 25), (-2.6, -1.3, -25))), 35.6, z=F)
    s.mount(T(1.0, pair((-2.4, 0, 0))), 12.8, 8.1, U).mount(T(1.0, pair((-2.4, 0, 0))), 12.8, -8.1, U)
    s.mount(T(.9, pair((-2.6, 1.3, 25), (-2.6, -1.3, -25))), -14.0, z=U, yaw=180).mount(T(.6, pair((-2.6, 1.3, 25), (-2.6, -1.3, -25))), -37.6, z=U, yaw=180)
    # ---- superstructure
    waist = sym([(21.5, 0), (21.5, 4.0), (4.6, 4.0), (2.0, 8.2), (-7.2, 8.2), (-7.2, 0)])
    s.add(house(waist, F - U, U, doors=[("port", 1), ("starboard", 1), ("aft", 2)], ports=2.6, roof="@deck", clutter=.7, seed=3))
    s.add(house(rrect(11.0, 6.2, (2.6, .4), 5, 25.3), 2.35, F, doors=[("side", 2)], ports=2.0, clutter=.3, seed=4))
    s.add(conning_tower(1.7, 1.6, 4.0).move(29.0, 0, F))
    s.add(house(rrect(6.0, 4.4, (1.5, .3), 4, 23.8), 2.1, F + 2.35, doors=[("side", 1)], ports=1.8, clutter=.2, lip=0))
    B = 12.75                                                   # bridge deck
    deck = sym([(31.6, 0), (31.6, 2.4), (29.2, 7.6), (26.6, 7.6), (25.4, 4.4), (20.6, 4.4), (20.6, 0)])
    s.add(platform(deck, B, .12, brackets=1.1, r=(26, 0)))
    s.add(bars([[x, d * y, F] for x, y in ((30.4, 2.6), (28.0, 6.6), (22, 4.0)) for d in (1, -1)], [[x, d * y, B] for x, y in ((30.4, 2.6), (28.0, 6.6), (22, 4.0)) for d in (1, -1)], .09, 6))
    s.add(rail(lift(inset(deck, .08), B), 1.25, 3, 1.6, True, canvas="@canvas", gaps=[(.45, .55)]))
    s.add(house(rrect(4.6, 4.2, (1.4, .2), 4, 28.6), 2.3, B, windows=dict(z=1.55, w=.62, h=.62, want=lambda n, p: n[:, 0] > -.3), clutter=0, lip=.25, doors=[("aft", 1)]))
    s.add(platform(rrect(5.0, 5.2, (1.6, .3), 4, 28.4), B + 2.42, .08)).add(rail(lift(rrect(4.9, 5.1, (1.6, .3), 4, 28.4), B + 2.42), 1.2, 3, 1.4, True, canvas="@canvas"))
    s.add([pedestal(1.1, .16, "@brass").move(28.9, 0, B + 2.42), bars([[29.8, 1.9, B + 2.4], [29.8, -1.9, B + 2.4]], [[29.8, 1.9, B + 6.2], [29.8, -1.9, B + 6.2]], .06, 6)])
    s.add([lights(.95, 1.35, yaw=d * 50).move(28.0, d * 6.6, B - 3.6) for d in (1, -1)] + [platform(rrect(2.2, 2.2, .4, 3, 28.0, d * 6.6), B - 3.6, .1) for d in (1, -1)] + [bars([[28.0, d * 6.6, F]], [[28.0, d * 6.6, B - 3.6]], .14, 6) for d in (1, -1)])
    s.add([lights(.95, 1.35, yaw=d * 60).move(24.6, d * 3.4, B) for d in (1, -1)])
    s.add(stair((20.4, 2.2, F), (21.6, 2.2, F + 2.35)))
    # ---- funnels
    s.add(funnel(10.2, 3.5, 2.7, cap="ring", bands=2, pipes=((0, .17, 1.03), (50, .1, .98), (-50, .1, .98), (180, .15, 1.0)), stays=[(3.5, 4.2, 0), (3.5, -4.2, 0), (-3.0, 5.0, 0), (-3.0, -5.0, 0)]).move(23.4, 0, F))
    s.add(funnel(10.4, 5.0, 3.9, cap="ring", bands=2, base=1.3, pipes=((0, .2, 1.03), (40, .11, .98), (-40, .11, .98), (180, .2, 1.03), (140, .1, .98)), stays=[(4, 6.8, 0), (4, -6.8, 0), (-5.4, 7.4, 0), (-5.4, -7.4, 0)]).move(-1.2, 0, F))
    # ---- masts
    m = 16.8
    s.add(tripod(22.0, .62, (8.4, 4.2), .8, forward=True, r_leg=.46).move(m, 0, F))
    s.add(top(1.5, .25, 0, k=6).move(m + .3, 0, 25.3)).add(top(1.95, 1.15, 1.1, k=8, windows=False).move(m, 0, 28.6)).add(pole(5.2, .5, .42, truck=False).move(m, 0, 24.5))
    s.add(pole(17.5, .24, .08, bands=(6.4,)).move(m - .3, 0, 29.8))
    s.add(yard(17.5, .16, m - 1.6, 28.2, down=12, halyards=5)).add(yard(11.5, .12, m - .55, 37.2, down=12, halyards=3))
    cone = spin([(.55, 0), (.02, 1.15)], 10, "@black") + face(lift(oval(.55, n=10), 0), "@black", False)
    s.add([cone.move(m - 2.4, d * 7.2, 21.5) for d in (1, -1)])
    n = -26.0
    s.add(tripod(10.4, .4, (4.2, 3.0), .6, r_leg=.28).move(n, 0, U)).add(top(1.9, 1.1, 1.0, k=8, windows=False).move(n, 0, 15.6)).add(pole(14.5, .2, .07).move(n - .3, 0, 17.0)).add(yard(6.5, .09, n - .4, 24.0, down=6, halyards=2))
    s.add(aerials((m - .3, 0, 45.5), (n - .3, 0, 30.6), 2, 1.0, .015, down=(-5.4, 0, 12.4)))
    s.add([stay((m - .3, 0, 44), (m + d * 8.0 - 4, e * 6.4, F)) for d in (-1, .2) for e in (1, -1)] + [stay((m, d * .5, 27.5), (8.5, d * 7.4, F + .1), blocks=(.94,)) for d in (1, -1)])
    # ---- boat deck round the aft funnel, boats, derrick
    s.add(platform(sym([(6.6, 0), (6.6, 6.8), (-7.2, 6.8), (-7.2, 0)]), F + 2.3, .12, top="@deck", rails=False))
    s.add(bars([[x, y, F] for x in (6.0, 2, -2.5, -6.6) for y in (6.4, 3.6, -3.6, -6.4)], [[x, y, F + 2.25] for x in (6.0, 2, -2.5, -6.6) for y in (6.4, 3.6, -3.6, -6.4)], .08, 5))
    Z = F + 2.3
    for L, x, y, kw in ((12.5, .2, 5.0, dict(cover=False, cabin=True)), (12.5, .2, -5.0, dict(cover=True)), (9.6, 8.6, 1.9, {}), (9.6, 8.6, -1.9, {}), (9.0, 7.4, 5.2, dict(cover=False)), (9.0, 7.4, -5.2, {})):
        z = Z if x < 5 else F
        s.add(cradle(L).move(x, y, z)).add(boat(L, **kw).move(x, y, z + .25))
    s.add(crane(8.5, 12.5, 14, 180, .3, lattice=False, hook=1.2).move(m - 1.8, 0, F))
    for d in (1, -1):                                           # tall ventilator posts, cowls, davits
        s.add([pole(8.6, .22, .22, 8, "@upper").move(-7.6, d * 7.2, F), pole(10.6, .2, .2, 8, "@upper").move(n + 1.6, d * 4.6, U), pole(10.4, .2, .2, 8, "@upper").move(n - 3.2, d * 5.2, U)])
        s.add([cowl(2.6, .42, 0).move(20.0, d * 3.2, F), cowl(2.2, .38, d * 30).move(-5.9, d * 5.4, F), cowl(2.2, .4, 180).move(n + 5, d * 4.2, U), cowl(1.9, .34, 0).move(n - 5.0, d * 3.4, U)])
        b = boat_out(8.4, 4.4, 2.4, drop=1.5, cover=True)
        s.add((b if d > 0 else b.mirror("y")).move(-49, d * (float(h.y(-49, U)) - .5), U))
        s.add([q.part(8, d * 90).move(x, d * 7.4, F) for x in (3.4, -6.2)] + [q.part(8, d * 60).move(20.4, d * 6.0, F)])
        s.add([locker(1.6, .7, .8).rot("z", 90 * d).move(x, d * y, U) for x, y in ((-20, 5.0), (-31, 6.2), (0, 8.4), (-4, 8.4))])
    # ---- decks: anchor gear, hatches, rails
    s.add([capstan(.55, 1.1).move(62, d * 2.2, zf(62)) for d in (1, -1)] + [chain([(70.3, d * 1.7, zf(70) + .1), (62.6, d * 2.2, zf(62) + .25)], .42) for d in (1, -1)] + [breakwater(50.5, 15, .8, z=float(zf(50)))])
    s.add([bollards(.2, .6, 1.1).move(x, d * (yf(x) - 1.1), zf(x)) for x in (72, 57, 46) for d in (1, -1)] + [bollards(.2, .6, 1.1).move(x, d * (h.y(x, U) - 1.4), U) for x in (-52, -66) for d in (1, -1)] + [capstan(.5, 1.0).move(-63, 0, U)])
    s.add([hatch(2.0, 1.6, .5).move(x, y, z) for x, y, z in ((55.5, 0, zf(55)), (46.5, 2.2, F), (46.5, -2.2, F), (-46.5, 0, U), (-55, 0, U), (-20.5, 2.6, U), (-20.5, -2.6, U))] + [skylight(3.2, 1.8, .8, "@upper").move(-58.5, 0, U)])
    s.add([mushroom(.3, .7).move(x, y, z) for x, y, z in ((59, 3.4, zf(59)), (59, -3.4, zf(59)), (52, 4.5, F), (52, -4.5, F), (-48.5, 5, U), (-48.5, -5, U), (-60, 4, U), (-60, -4, U))] + [reel().rot("z", 90 * d).move(66, d * 2.6, zf(66)) for d in (1, -1)])
    e = lambda x: np.c_[x, yf(x) - .15, zf(x)]
    s.add(rail(e(np.linspace(79.0, 22.5, 40)), 1.05, 3, 2.1).both())
    s.add(rail(h.edge(20, -79.0, 60, inset=.2), 1.05, 3, 2.1, gaps=[(.02, .17)]).both())
    # ---- poles and flags
    s.add([pole(6.6, .09, .04).move(78.9, 0, zf(79)), stay((78.9, 0, zf(79) + 4.4), (75.8, 0, zf(76)))])
    s.add(pole(6.4, .08, .04, mat="@spar").rot("y", -8).move(-78.3, 0, U)).ensign("ws_white_ensign.png", -79.1, 0, U + 6.2, 4.6, 2.3)
    # ---- stern walk
    s.add(stern_walk(h, -72.5, 3.2, 1.2, .9))
    # ---- below the water
    for y, x0, x1 in ((2.6, -48, -64), (6.0, -40, -58)):
        for d in (1, -1):
            s.add(shaft((x0, d * y * .92, -5.2), (x1, d * y, -5.6), .26, [(x1 + .8, d * y * .55, -2.9)]))
            p = propeller(2.7, 3)
            s.add((p if d > 0 else p.mirror("y")).move(x1 - .3, d * y, -5.6))
    s.add([rudder(5.4, 4.2, .45).move(-70.5, d * 2.6, -2.6) for d in (1, -1)])
    # ---- crew
    r = np.random.default_rng(5)
    men = [(float(r.uniform(-71, -58)), float(r.uniform(-5, 5)), U, float(r.uniform(0, 360))) for _ in range(16)] + [(x, d * (yf(x) - .6), float(zf(x)), 90 * d, "rail") for x, d in ((68, 1), (61, -1), (54, 1), (48, 1), (44.5, 1), (40, 1), (36.5, 1), (52, -1), (43, -1))]
    men += [(29.6, .8, B + 2.45, 0, "rail"), (29.0, -1.2, B + 2.45, 20, "stand"), (28.2, 6.9, B, 60, "rail"), (30.6, -.6, B, 0, "ease"), (-10.0, 8.6, U, 150), (-9.0, 9.4, U, 220), (-8.6, 8.0, U, 80), (16.6, .8, 28.7, 30, "rail")]
    s.add(crew(men, 3)).add(crew([(-24.5, 6.4, U, 200), (-29, 7.2, U, 90, "haul"), (-30.5, 7.3, U, 270, "haul"), (6.0, 11.2, U, 90)], 4, coat="#d9d5c8"))
    return s.finish()
