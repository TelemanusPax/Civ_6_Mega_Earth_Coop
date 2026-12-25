"""HMS Warrior, 1861: first iron-hulled armoured frigate. Long black hull with a row of gun ports, clipper bow with a warrior as figurehead, two buff funnels, full ship rig."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.warship import *


def build():
    h = Hull(127, 17.8, 7.9, [(-63.5, 7.1), (-40, 6.4), (36, 6.4), (52, 6.8), (63.5, 7.7)], bow="clipper", rake=8.6, stern="counter", rake_aft=3.4, full=5, flare=1.3, top=6.5, tumble=.97,
             water=((.40, 1.9, 1.05), (.40, 1.8, 1.2)), deck=((.30, 2.6, .5), (.36, 2.5, 1.35)), stem=.34, rows=(8, 10))
    s = Ship("Warrior", 134, "IroncladA", "victorian", paint=dict(boot="#8a3b2c", bottom="#7d3426", spar="plain #b07a3a rough=.5 var=.14 bumpy=0", roof="planks #a8946f"), hull=h, boot=(-9, .75), plates=(4.4, .95), rivets=.5, rust=.25, streak=.35, hungry=.4, sink=.35)
    D = h.zs
    side = lambda x, i=.0: float(h.y(x, D(x))) - i
    # ---- hull: bulwark, hammock nettings, white line, stern and head
    s.add([h.skin(), h.deck(margin=.5), h.bulwark(-62.6, 54.5, 1.15, slots=0, ends=.2, inside="@white", stays=2.6), h.hammocks(-59, 50.5, 1.12, .72, .62)])
    s.add([h.patch(-60, 54, .74, .82, .015, mat="@white", closed=False), h.patch(-62.5, 58, lambda x: D(x) - .32, lambda x: D(x) - .14, .07, mat="@hull"), h.patch(-60, 55, 5.0, 5.14, .05, mat="@hull")])
    s.add(gallery(h, -53.5, 5.0, 1.9, 1.5, .16, (.66, 1.05)))
    s.add([many(flourish(4.4, .62, 4, both=True), [spot(float(h.xs(6.9)) - .16, 0, 6.72, 180, 12)]), many(sign("WARRIOR", .42, "@gold"), [spot(float(h.xs(3.6)) - .05, 0, 3.55, 180, 26)])])
    trail = h.spots(56.6, 6.35, 1, .05)[0]
    s.add(many(flourish(5.6, .8, 5, "@white", .055), [trail @ spot(0, 0, 0)]).both())
    s.add([line(np.c_[x, h.y(x, z) + .1, z], .1, 6, "@hull").both() for x, z in ((np.linspace(51, 62.6, 14), np.linspace(6.1, 7.35, 14)), (np.linspace(52, 62.0, 14), np.linspace(5.0, 6.7, 14)))])
    s.add(figurehead("warrior", 3.7).move(63.6, 0, 8.05)).add(many(flourish(2.6, .7, 3, "@white", .06), [spot(62.4, .30, 7.0, 90) @ spot(0, 0, 0)]).both())
    s.add([cathead(h, 50.0, 1.9, 4.0), hawse(h, 53.6, 4.3, 2.6, None, .34, rust=1.0), hawse(h, 52.0, 4.2, 2.6, None, .34, rust=1.0), draught_marks(h, 52.5, -2, 1.9, first=24)])
    s.add([chain([(53.8, d * (float(h.y(53.6, 4.3)) + .1), 4.3), (52.2, d * (float(h.y(50, 3)) + 1.1), 3.4), (50.4, d * (float(h.y(50, 5)) + 1.8), 3.2)], .5) for d in (1, -1)])
    # ---- the battery: nineteen ports on each side
    q = []
    for x in np.linspace(37.5, -42.5, 19):
        P, n = h.at(x, 3.35)
        q.append((x, float(P[0, 1]) + .03, 3.35, math.degrees(math.atan2(n[0, 1], n[0, 0])), barrel(.206, 3.4, "smooth", 12).move(-.5, 0, 0)))
    s.battery(q, lid(1.0, 1.2, .10), port(.96, 1.16), .6)
    h.stain([a[0] for a in q], 2.7, length=1.5, width=.4, amount=.25, kind="dirt")
    s.add(scuttles(h, 44, 52, 3.5, 2.6, .17)).add(scuttles(h, -52, -46, 3.5, 2.6, .17))
    # ---- masts, yards, standing rigging
    M = []
    for x, H, r, yd, sh in ((32, 47, .52, (.65, .50, .28), 7), (-14.5, 49.5, .54, (.65, .50, .28), 7), (-40.5, 38, .40, (.56, .44, .26), 5)):
        z = float(D(x))
        p, k = shipmast(x, z, H, r, (side(x) + .45, 1.0), yd, sh, .15 if sh > 5 else .13, chains="@hull", mat="@spar")
        s.add(p)
        s.add([bx(.5, 2.6, .16, .04, "@wood", (x - 1.4, 0, z + .95)), many(bx(.16, .16, 1.0, .03, "@wood"), [spot(x - 1.4, y, z) for y in (-1.1, 1.1)])])
        M.append(k)
    F, A, Z = M
    b, B = bowsprit(54.0, 8.15, (16, 15.5), 21, .48, stem=(57.2, 2.6), cat=(51.5, side(51.5) - .3, 7.4))
    s.add(b)
    s.add([stay(F["cap"], B["cap"] - B["d"] * 1.2, .05), stay(F["topmast"], B["cap"], .035), stay(F["topmast"] + (0, 0, 1), B["mid"], .03), stay(F["topgallant"], B["end"] - B["d"] * .8, .025), stay(F["truck"] - (0, 0, 2), B["end"], .02)])
    for a, c, x in ((A, F, 27.0), (Z, A, -18.5)):
        s.add([stay(a["cap"], (x, 0, float(D(x)) + .4), .05), stay(a["topmast"], c["lower"], .032, .02), stay(a["topgallant"], c["topmast"], .024, .02), stay(a["truck"] - (0, 0, 2), c["topgallant"], .02, .03)])
    for a, c in ((F, A), (Z, A)):                               # braces lead to the main mast, those of the main mast to the mizzen
        s.add([stay(a["arm%d" % i], c[t] + (0, .5, dz), .018, .03, both=True) for i, t, dz in ((0, "lower", -1), (1, "cap", 0), (2, "topmast", 0))])
    s.add([stay(A["arm0"], (-49, side(-49), float(D(-49)) + 1.2), .018, .03, both=True), stay(A["arm1"], Z["lower"] + (0, .5, 0), .018, .03, both=True), stay(A["arm2"], Z["topmast"] + (0, .3, 0), .018, .03, both=True)])
    g, peak = gaffs(-41.2, float(D(-40)), 38, (13.5, 2.4), (9.5, 36), .17)
    s.add(g)
    # ---- funnels, ventilators, bridge, conning tower
    for x in (13.0, .5):
        z = float(D(x))
        s.add(house(rrect(6.4, 4.4, .5, 3, x), .95, z, ports=None, clutter=0, lip=.1, roof="@roof", mat="@white"))
        s.add(funnel(7.6, 3.0, 2.8, cap="crown", bands=3, base=.6, pipes=((180, .16, 1.04), (90, .11, .9), (-90, .11, .9)), flare=.05, stays=[(4, 5.5, -.8), (4, -5.5, -.8), (-4, 5.5, -.8), (-4, -5.5, -.8)]).move(x, 0, z + .95))
        s.add([cowl(2.7, .42, 0, "@funnel", "@white").move(x + 4.2, d * 2.7, z) for d in (1, -1)] + [cowl(2.4, .36, 0, "@funnel", "@white").move(x - 4.2, d * 3.0, z) for d in (1, -1)])
    z = float(D(-7))
    w = side(-7) + .1
    br = sym([(-6.0, 0), (-6.0, w), (-7.6, w), (-7.6, 2.0), (-9.0, 2.0), (-9.0, 0)])
    s.add(platform(br, z + 2.5, .1, "@white", "@deck", rails=1.05)).add(bars([[x, y, z] for x in (-6.3, -7.3) for y in (2, -2, 5, -5, 7.6, -7.6)], [[x, y, z + 2.45] for x in (-6.3, -7.3) for y in (2, -2, 5, -5, 7.6, -7.6)], .07, 6, "@white"))
    s.add([stair((-9.8, d * 1.4, z), (-8.7, d * 1.4, z + 2.45), .8, "@wood", "@deck") for d in (1, -1)] + [binnacle().move(-7.0, 0, z + 2.5)])
    z = float(D(-23))
    s.add([conning_tower(1.9, 1.6, 2.4, "@hull").move(-23.0, 0, z), helm(.95, 3).move(-32.5, 0, float(D(-32))), binnacle().move(-30.6, .9, float(D(-30))), binnacle().move(-30.6, -.9, float(D(-30)))])
    # ---- deck: guns, hatches, capstan, boats
    s.add([slidegun(.178, 3.9, "bl", True).part(4, a).move(x, y, float(D(x))) for x, y, a in ((46.5, 0, 0), (-56.5, 0, 180))])
    for x in (23.5, -28.0):
        for d in (1, -1):
            s.add(slidegun(.121, 3.2, "bl", True).part(3, d * 90).move(x, d * (side(x) - 2.0), float(D(x)))).add(many(port(1.0, .75), [spot(x, d * (side(x) + .02), float(D(x)) + 1.0 + .1, d * 90)]))
    s.add([grating(l, w).move(x, 0, float(D(x)) + .05) for x, l, w in ((36.0, 2.4, 2.0), (26.0, 3.0, 2.2), (19.6, 2.4, 2.2), (6.8, 2.2, 2.4), (-19.4, 3.0, 2.2), (-27.2, 2.4, 2.0))])
    s.add([skylight(3.4, 2.0, .9).move(-46.0, 0, float(D(-46))), skylight(2.8, 1.8, .9).move(-51.0, 0, float(D(-51))), hatch(1.8, 1.4, .6, "@wood").move(-36.6, 0, float(D(-37))), capstan(.75, 1.3, "@wood").move(40.6, 0, float(D(40.6))), capstan(.6, 1.2, "@wood").move(-37.6 + 3.0, 2.8, float(D(-35)))])
    s.add([boat(12.4, cover=False, hull="@white").move(6.8, 0, 9.4), cradle(12.4, 2.6, "@white").move(6.8, 0, 9.15), boat(9.2, cover=False, hull="@white").move(6.8, 3.6, 9.4), boat(9.2, cover=False, hull="@white").move(6.8, -3.6, 9.4)])
    s.add(bars([[x, -5.0, 9.05] for x in (3.6, 9.9)], [[x, 5.0, 9.05] for x in (3.6, 9.9)], .16, 6, "@white")).add(bars([[x, y, 6.4] for x in (3.6, 9.9) for y in (-4.9, 4.9, -1.7, 1.7)], [[x, y, 9.0] for x in (3.6, 9.9) for y in (-4.9, 4.9, -1.7, 1.7)], .10, 6, "@white"))
    for x, L in ((-25.5, 9.4), (-50.5, 8.2)):
        z = float(D(x)) + 1.1
        o = boat_out(L, 4.4, 2.5, "radial", stern="sharp" if L < 9 else "transom", cover=False, hull="@white")
        y = side(x) - .25
        s.add([o.move(x, y, z), o.mirror("y").move(x, -y, z)])
    ring_ = [(x, d * (side(x) - .75), float(D(x))) for x in (44, 29, 18, 8, -3, -20, -35, -45, -55) for d in (1, -1)]
    s.add([many(bollards(.18, .55, .8, "@hull"), [spot(*a) for a in ring_]), many(torus(.36, .11, "@rope", 14, 5) + torus(.24, .11, "@rope", 12, 5).move(0, 0, .12), [spot(a[0] + 1.6, a[1] * .97, a[2] + .1) for a in ring_])])
    # ---- crew, marines, flags
    r = np.random.default_rng(3)
    men = [(float(r.uniform(-58, 48)), float(r.choice([-1, 1]) * r.uniform(3.0, 6.0)), 0, float(r.uniform(0, 360))) for _ in range(22)]
    s.add(crew([(x, np.clip(y, -side(x) + 1.2, side(x) - 1.2), float(D(x)), a) for x, y, _, a in men], 3)).add(crew([(-6.8, 1.4, float(D(-7)) + 2.5, 0, "ease"), (-6.9, -3.6, float(D(-7)) + 2.5, 10, "stand"), (-33.2, .9, float(D(-33)), 0, "haul"), (-33.2, -.9, float(D(-33)), 0, "haul"), (-47, 4.2, float(D(-47)), 200, "ease")], 5))
    s.add(crew([(-43.5 - 1.1 * i, -4.6, float(D(-44)), 90, "stand") for i in range(6)], 7, coat="#9b2024", legs="#23262f", cap="#1c1d20"))
    s.add(pole(7.4, .10, .05, mat="@spar").rot("y", -14).move(-62.2, 0, float(D(-62)) + .6)).ensign("ws_white_ensign.png", -64.1, 0, float(D(-62)) + 7.6, 5.6, 2.9)
    s.add(line([F["truck"], F["truck"] + (0, 0, 1.2)], .04, 5)).add(line([A["truck"], A["truck"] + (0, 0, 1.2)], .04, 5))
    s.add(signals(A["arm2"] + (0, -.4, -.2), (-9.4, 6.5, float(D(-9)) + 3.6), 7, 1.7, 1.2, .01, seed=4))
    # ---- below the water
    s.smoke((13, 0, 15), (.5, 0, 15)).add([rudder(7.8, 3.2, .5, .05, kind="plate").move(-57.0, 0, .9), propeller(7.2, 2).move(-54.0, 0, -4.2), shaft((-48, 0, -4.2), (-54, 0, -4.2), .35), bilge_keel(h, -24, 24, -6.4, .6)])
    return s.finish()
