"""USS Monitor in the summer of 1862: a flat iron raft almost awash, in its middle a round riveted turret with two 11-inch Dahlgren guns, near the bow the small pilot house with its sloping iron sides."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kit.warship import *
from kit.warship import _plan


def build():
    F = .5                                                      # height of the deck above the water
    s = Ship("Monitor", 52.4, "Battleship", "black", size=31.2, plates=(3.0, 2.0), rivets=0, rust=.8, streak=.7, hungry=.5, boot=(-.75, -.1),
             paint=dict(hull="#3b3c3d", bottom="#5a3026", upper="#3d3e3f", gun="#3f4042", roof="steeldeck #40403e", deck="steeldeck #4b4741 rust=.6 plate=2.4,.9", funnel="#2b2b2c", boat="#8f8d86", mast="@wood"))
    s.add(raft(52.4, 12.6, 1.55, F, .25, 1.9, 1.9, dict(length=37.8, beam=10.4, depth=1.9, x=.6)))
    top_ = lambda y: F + .05 * (1 - (np.asarray(y) / 6.3) ** 2)
    half = lambda x: 6.3 * _plan((np.asarray(x) + 26.2) / 52.4, (.25, 1.9, .9, .015), (.25, 1.9, .9, .015))
    # ---- bolts of the deck plates
    x, y = [a.ravel() for a in np.meshgrid(np.arange(-24.6, 24.9, 1.2), np.arange(-5.4, 5.5, .9))]
    x, y = np.r_[x, x + .6], np.r_[y, y]
    k = (np.abs(y) < half(x) - .3) & (np.hypot(x - .6, y) > 3.7) & (np.abs(x - 17.4) + np.abs(y) * .2 > 3.0)
    s.add(studs(np.c_[x, y, top_(y) - .008][k], .035, "@deck"))
    # ---- turret: two Dahlgren smoothbores, roof of railway bars
    s.mount(ironturret(3.27, 2.74, 2, 1.95, .279, .42, "dahlgren", 4.1, port_=(.84, .6, .66)), .6, z=F + .04)
    # ---- pilot house of iron logs behind sloping plates
    P = 17.4
    s.add(armour_house(rrect(5.8, 5.0, .08, 1, P), .92, 1.62, F, "@upper", "@upper", rows=3))
    log = lambda l, w, z: [bx(l, .24, .22, .03, "@gun", (P, d * (w / 2 - .12), z)) for d in (1, -1)] + [bx(.24, w, .22, .03, "@gun", (P + d * (l / 2 - .12), 0, z)) for d in (1, -1)]
    s.add(log(2.1, 1.75, F + .78) + log(2.1, 1.75, F + 1.06) + [bx(1.7, 1.4, .3, 0, "@hole", (P, 0, F + .95)), bx(2.2, 1.85, .06, .02, "@gun", (P, 0, F + 1.28)), bx(.75, .75, .05, .02, "@gun", (P - .3, 0, F + 1.34)), torus(.09, .02, "@chain", 10, 4).move(P - .3, .2, F + 1.4)])
    s.add(studs(np.array([[P + a, d * .84, F + 1.345] for a in np.linspace(-1, 1, 7) for d in (1, -1)]), .035, "@gun"))
    # ---- funnel, blowers, hatches
    s.add([bx(1.7, 1.7, .22, .05, "@gun", (-7.6, 0, F + .02)), funnel(3.5, .92, .92, cap="ring", bands=2, pipes=(), rungs=False, cage=False, stays=[(2.4, 2.4, -.2), (2.4, -2.4, -.2), (-2.4, 2.4, -.2), (-2.4, -2.4, -.2)], n=24).move(-7.6, 0, F + .22)])
    for d in (1, -1):
        s.add([bx(1.0, .95, 1.5, .05, "@upper", (-12.4, d * .85, F)), bx(1.12, 1.07, .1, .03, "@upper", (-12.4, d * .85, F + 1.5)), bx(1.16, 1.11, .12, .03, "@upper", (-12.4, d * .85, F))] + [bx(.03, .72, .08, 0, "@black", (-11.89, d * .85, F + .35 + .17 * i)) for i in range(6)])
    s.add([hatch(1.3, 1.1, .32, "@gun").move(a, b, F + .02) for a, b in ((9.4, 0), (-16.4, 0), (-4.6, 2.2), (12.9, 1.5))])
    s.add([bx(.8, .95, .5, .04, "@gun", (-19.0, 0, F)), grating(2.2, 1.5, .12, "@gun").move(-21.6, 0, F + .03)])
    light = spin([(.24, 0), (.24, .04), (.17, .05), (.17, .03)], 12, "@gun") + face(np.c_[oval(.17, n=12), np.full(12, .035)], "@glass")
    s.add([many(light, [spot(a, d * b, float(top_(b))) for a in np.arange(6.2, 15, 1.5) for b in (2.5, 4.3) for d in (1, -1) if abs(a - P) > 3 or b > 3] + [spot(a, d * 3.2, float(top_(3.2))) for a in (-10.4, -14.2, -17.0) for d in (1, -1)])])
    plate_ = spin([(.34, 0), (.34, .03), (.30, .05), (0, .055)], 14, "@gun")
    s.add(many(plate_, [spot(a, d * 4.4, float(top_(4.4))) for a in (-3.0, -5.6, -8.2, 3.6) for d in (1, -1)]))
    # ---- anchor well, bitts, chain, staffs, life lines
    s.add([spin([(.95, 0), (.95, .10), (.85, .13), (.78, .10), (.78, .02)], 24, "@gun").move(22.6, 0, F + .02), face(np.c_[oval(.8, n=24) + (22.6, 0), np.full(24, F + .07)], "@hole"), chain([(22.6, 0, F + .12), (21.4, .1, F + .14), (20.9, .1, F + .1)], .3)])
    s.add([bars([[22.6 - .8, .3 * i, F + .10] for i in (-1.8, -.6, .6, 1.8)], [[22.6 + .8, .3 * i, F + .10] for i in (-1.8, -.6, .6, 1.8)], .04, 4, "@gun")])
    s.add([bollards(.14, .5, .75, "@gun").move(a, d * b, F + .02) for a, b in ((20.4, 2.0), (-20.8, 2.2), (6.4, 5.3), (-9.6, 5.3)) for d in (1, -1)])
    for d in (1, -1):
        a = np.linspace(-20.5, 20.5, 13)
        q = np.c_[a, d * (half(a) - .22), 0 * a + F]
        s.add([bars(q, q + (0, 0, .95), .03, 5, "@gun"), many(ball(.045, "@gun", 6), [spot(*(b + (0, 0, .97))) for b in q])] + [line(sag(u + (0, 0, h), v + (0, 0, h), .07, 5), .014, 3, "@rope") for h in (.9, .5) for u, v in zip(q, q[1:])])
    s.add(pole(3.0, .05, .03).move(25.5, 0, F)).add(pole(4.6, .06, .035).rot("y", -4).move(-25.3, 0, F)).ensign("ws_us34.png", -25.7, 0, F + 4.4, 2.9, 1.6)
    s.add([torus(.32, .06, "@rope", 14, 5).move(a, b, F + .08) + torus(.2, .06, "@rope", 12, 5).move(a, b, F + .14) for a, b in ((19.4, -2.6), (-19.6, 2.9), (-15.2, -3.2))])
    # ---- below the water
    s.add([propeller(2.7, 4).move(-20.2, 0, -2.0), shaft((-15, 0, -2.0), (-20.2, 0, -2.0), .16), rudder(1.7, 2.4, .2, .35).move(-22.6, 0, -1.05)]).smoke((-7.6, 0, F + 3.8))
    # ---- crew: officers in dark blue, men in shirts and straw hats
    s.add(crew([(5.2, 1.6, F, 200, "ease"), (6.0, .4, F, 170, "stand"), (5.6, -1.0, F, 140, "point"), (14.2, 3.4, F, 60, "ease"), (17.0, 0, F + 1.4, 0, "stand"), (-6.0, 3.6, F, 100, "rail")], 2, cap="#17181c"))
    s.add(crew([(-14.4, 2.8, F, 30, "haul"), (-15.6, 2.7, F, 20, "haul"), (-10.2, -2.4, F, 250), (-3.4, 4.3, F, 300, "ease"), (20.0, -1.4, F, 30, "stand"), (1.6, 1.2, F + 2.85, 90, "ease"), (-.4, -1.4, F + 2.85, 240, "stand"), (-22.4, 1.2, F, 180, "rail"), (9.2, -4.2, F, 270, "rail")], 4, coat=None, legs="#27303f", cap="#c9b27a"))
    return s.finish()
