"""JAPAN_FR Atakebune, the floating castle Atakemaru: black-lacquered hull of lapped planks, a second hull form as the box with white crests and gun ports, blue-roofed tower, dragon at the bow, sculls, banners and standards of the shogun"""
from kit.boats import *

L = 39.5
H = Hull(stern=[(-13.2, -1.5), (-14.8, .9), (-16.2, 3.7)], stem=[(11.0, -1.5), (13.8, .3), (16.0, 3.3)], sheer=[(-16.2, 3.7), (-8, 3.25), (0, 3.05), (8, 3.0), (16.0, 3.3)], keel=[(-13.2, -1.5), (0, -1.7), (11.0, -1.5)],
         beam=[(-16.2, 2.5), (-12, 4.0), (-4, 4.7), (4, 4.7), (10, 4.0), (14, 2.4), (16.0, .8)], full=[(-16, 2.2), (0, 3.2), (16, 1.7)], floor=.35, rise=.1, thick=.14)
B = Hull(stern=[(-14.9, 3.35), (-15.6, 7.7)], stem=[(14.0, 3.0), (14.3, 6.5)], sheer=[(-15.6, 7.7), (-12, 7.05), (-6, 6.6), (4, 6.4), (14.3, 6.5)], keel=[(-14.9, 3.45), (-9, 3.15), (0, 2.95), (14.0, 3.05)],
         beam=[(-15.6, 4.3), (-8, 5.2), (4, 5.2), (11, 4.8), (14.3, 4.1)], full=9, floor=.97, thick=.12)         # the castle
GX = [11.3, 7.9, 4.5, 1.1, -2.3, -5.7, -9.1]                    # guns
CX = [9.6, 6.2, 2.8, -.6, -4.0, -7.4]                           # crests between them
deck = curve([(-15.6, 6.85), (-12, 6.45), (-6, 6.1), (4, 5.95), (14.3, 6.0)])
CREW = [(12.6, 0, 6.0, 0, "samurai commander with war fan, standing"), (7.4, 0, 9.55, 0, "archer in the tower"), (-9.5, 1.4, 6.35, 180, "helmsman at the tiller"), (-2.5, 0, 6.1, 0, "drummer at the taiko")] + \
       [(x, s * 4.3, float(deck(x)), 90 * s, "ashigaru with matchlock at the railing") for x in (12.0, 2.6, .2, -3.2, -6.2) for s in (1, -1)]


def build():
    V = Vessel("Atakebune", "Frigate", L, x=1.6)
    black, blue, red, gold = "paint #171418 under=wood wear=.3 rough=.5", "#10183a", "paint #5c140e under=wood wear=.25", "gold #6f5428 rough=.55"
    hull = planks("#171318", .8, [("#33271f", .2)], .55, 9, wear=.3, streak=.4, rough=.5, wood="#4d3f32", nails=1.1)
    V.add([H.shell(10, hull, None, 44, lap=.05, zones=[lambda v: -.1 - v[:, 2]]), H.end("stern", 6, hull), H.post("stem", .5, .55, black), H.keel(.4, .5, black)])
    V.add([H.strip(-15.9, 15.4, z, .16, .2, black, n=40) for z in (curve([(-16, 2.6), (0, 1.7), (16, 2.3)]), curve([(-16, 3.35), (0, 2.65), (16, 2.95)]))], "hull")
    # the box: planks with blue fields, beams, posts, ports, crests
    wall_ = planks("#19151a", .75, [(blue, .92)], .28, 5, wear=.25, wood="#4d3f32", nails=.8, wet=0)
    low = lambda v: np.interp(v[:, 0], (-15, -9, 0, 14), (3.45, 3.15, 2.95, 3.05))
    zone = lambda v: .95 - np.abs((v[:, 2] - low(v)) / (B.zs(v[:, 0]) - low(v)) - .62) * 3.9
    V.add([B.shell(30, wall_, None, 34, [(x, float(low(np.array([[x, 0, 0]]))[0]) + .82, .62, .52) for x in GX], zones=[zone], low=99), B.end("stem", 12, wall_, zones=[zone]), B.end("stern", 12, wall_)], "castle")
    V.add([B.port(i, .09, .05, black) for i in range(7)], "castle")
    fr = lambda q: (lambda x: np.interp(x, (-15, -9, 0, 14), (3.45, 3.15, 2.95, 3.05)) * (1 - q) + B.zs(x) * q)
    V.add([B.strip(-15.3, 14.1, fr(q), w, h, black, n=30, taper=1.0) for q, w, h in ((.035, .22, .3), (.385, .12, .17), (.86, .12, .17), (.985, .24, .2))], "beams")
    V.add(B.studs([x for x in np.arange(-14.6, 14.2, 1.7 / 2) if min(abs(x - g) for g in GX) > .4 and min(abs(x - c) for c in CX) > .4] + [14.0, -15.2], "-3.3", "-.06", .13, .1, black, heads="brass #6d5a30 rough=.5"), "beams")
    V.add([B.on(relief(crest("wheel", .84), .04, "paint #c9c3b4 under=wood wear=.35", "flat"), x, float(fr(.62)(x)), .02) for x in CX], "crests")
    for y in np.linspace(-3.9, 3.9, 6):                         # front wall
        V.add(B.on_end(timber([(0, -1.65, .05), (0, 1.65, .05)], .15, .12, black, (0, 0, 1)), "stem", 4.75, y), "beams")
    V.add([B.on_end(timber([(-4.2, 0, .07), (4.2, 0, .07)], .17, .14, black, (0, 1, 0)), "stem", z) for z in (3.2, 4.3, 5.95, 6.42)] + [B.on_end(relief(crest("wheel", .72), .04, "paint #c9c3b4 under=wood wear=.35", "flat"), "stem", 5.12, y, .03) for y in (-2.35, 2.35)], "beams")
    # upper deck: planks, railing, open room with mats
    V.add([B.deck(deck, -15.2, 13.9, .02, .22, planks("#6d5a42", wide=.22, wet=0, wear=.5), n=30, m=3), B.deck(lambda x: deck(x) + .07, -8.4, 1.2, .0, 1.0, "straw #8d7a49", n=12, m=3, gap=2.7)] + [box(.06, 4.8, .012, "cotton #26262c").move(x, 0, float(deck(x)) + .075) for x in np.arange(-8.2, 1.3, .92)], "deck")
    P = np.stack([x := np.linspace(-15.2, 14.1, 24), B.y(x, B.zs(x)) - .1, B.zs(x) + .08], 1)
    V.add([fence(P * (1, s, 1), .85, 1.7, black, (1.0, .62, .25), .11) for s in (-1, 1)] + [fence([(14.1, -4.0, 6.58), (14.1, 4.0, 6.58)], .85, 1.6, black, (1.0, .62, .25), .11)], "deck")
    V.add([fence([(-8.4, s * 2.4, 6.22), (1.2, s * 2.4, 6.0)], .55, 1.2, red, (1.0, .5), .08) for s in (-1, 1)] + [fence([(x, -2.4, z), (x, 2.4, z)], .55, 1.2, red, (1.0, .5), .08) for x, z in ((-8.4, 6.22), (1.2, 6.0))], "deck")
    # tower
    tiles, wood, trim = "plain #121b36 rough=.5 var=.4", "wood #2b1c16", "plain #232c44 rough=.6 var=.3"
    side = lambda L_, n=3: [(L_ * (i + .5) / n - .42, L_ * (i + .5) / n + .42, 2, 6) for i in range(n)]
    wt = planks("#80765f", .8, wide=.3, wet=0, wear=.3)
    for x0, x1, y, z0, z1, n in ((4.6, 10.2, 2.6, 5.95, 8.3, 3), (5.9, 8.9, 1.55, 8.75, 10.75, 2)):
        V.add(cabin(x0, x1, -y, y, z0, z1, 7, wt, dict(R=side(x1 - x0, n), L=side(x1 - x0, n), F=side(2 * y, 2), B=side(2 * y, 2)), red, .2), "tower")
        g = lattice(.84, (z1 - z0) * 4 / 7, 5, 3, .03, "wood #3d2015")
        for h_, wd, f in ((x1 - x0, n, lambda q, s: ((x0 + x1) / 2 + q, s * (y - .03), 0)), (2 * y, 2, lambda q, s: ((x0 + x1) / 2 + s * ((x1 - x0) / 2 - .03), q, 90))):
            for i in range(wd):
                for s in (-1, 1):
                    a, b, t = f(h_ * ((i + .5) / wd - .5), s)
                    V.add(g.rot("z", t).move(a, b, z0 + (z1 - z0) * 4 / 7), "tower")
        V.add(box(x1 - x0 - .3, 2 * y - .3, z1 - z0 - .3, "plain #0d0a09").move((x0 + x1) / 2, 0, (z0 + z1) / 2), "tower")
    V.add([tile_roof(4.6, 10.2, -2.6, 2.6, 8.3, .75, .85, (5.8, 9.0, -1.65, 1.65), tiles, wood, .42, trim=trim), tile_roof(5.9, 8.9, -1.55, 1.55, 10.75, 1.35, .85, 1.7, tiles, wood, .42, trim=trim)], "roofs")
    for s in (-1, 1):                                           # golden dolphins on the ridge
        a = np.linspace(0, 1, 12)
        F = np.stack([7.4 + s * (.95 - .28 * np.sin(a * 2.6)), 0 * a, 12.2 + a * .85], 1)
        V.add([sweep(F, ring(8), gold, up=(0, 1, 0), scale=np.interp(a, (0, .25, .8, 1), (.10, .16, .05, .03))), lock(F[-1], (s * .5, 0, 1), .34, .2, (s, 0, 0), .2, gold), lock(F[-1], (-s * .7, 0, 1), .3, .18, (-s, 0, 0), .2, gold), lock(F[6], (s, 0, .5), .26, .14, (0, 0, 1), .1, gold)], "roofs")
    # high stern
    V.add([cabin(-15.1, -11.9, -2.3, 2.3, 6.6, 8.5, 6, wall_, dict(F=[(1.7, 2.9, 0, 5)]), black, .15), gable_roof(-15.1, -11.9, -2.3, 2.3, 8.55, 1.35, .5, mt="wood #2c2422", ends="wood #241c1c"), box(3.0, 4.3, 1.7, "plain #0c0a0a").move(-13.55, 0, 7.5)], "stern")
    V.add([spear_rack(11, 3.6, 3.9, 26, seed=1).move(-10.6, 0, 6.3), spear_rack(9, 3.0, 3.4, 30, seed=2).move(-15.0, 0, 8.6)], "stern")
    V.add([rudder([(-13.7, -1.9), (-16.4, 4.2), (-14.05, -1.75), (-17.7, -1.6), (-18.5, 2.3), (-15.7, 2.6)], .22, black, 0, .34, "iron", None, .55)], "stern")
    V.add([mask("beast", .95, "paint #cfc9bb under=wood wear=.25", eye="pearl #b8892c", ratio=.35).rot("z", 180 - s * 35).move(-15.5, s * 3.6, 3.75) for s in (-1, 1)], "stern")
    # dragon, clouds at the stem
    V.add(dragon([(14.7, 0, 2.6), (16.0, 0, 1.75), (17.6, 0, 2.2), (18.4, 0, 3.7), (17.7, 0, 5.4), (17.5, 0, 6.6)], (.95, .92, .85, .70, .52), 2.1, scales=(30, 12), plates=30, fins=22, mane=18), "dragon")
    for s in (-1, 1):
        V.add([relief(clouds(3.2, 1.7, 9, 3), .16, gold, "round").rot("x", 90).rot("z", 0 if s < 0 else 180).rot("z", s * 24).move(15.0, s * 1.35, 2.35)], "dragon")
        V.add([lock((15.6 - .35 * i, s * (.75 + .12 * i), 2.9), (-.35 + .1 * i, s * .35, 1), 1.5 - .1 * i, .34, (1, 0, 0), .16, "lacquer #6d1610" if i % 2 else gold) for i in range(4)], "dragon")
    # guns through the ports
    for side_, s in (("L", 1), ("R", -1)):
        for i, x in enumerate(GX):
            z = float(low(np.array([[x, 0, 0]]))[0]) + .82
            V.gun(muzzle(2.4, .13, "oldbronze #7a6236", 11, wood), side_, i, (x, s * (float(B.y(x, z)) - .12), z))
    # sculls
    rng = np.random.default_rng(4)
    xs = [x for x in np.arange(-11.6, 11.4, 1.13)]
    V.row(bank(H, xs, 9.0, 2.35, .35 * 0, .55, 30, .22, False, rng=rng, blade=(3.1, .30), r=.05, style="long", mt="wood #7a6041", knob=None, fine=False), "Sail1A", .8)
    V.add([H.on(box(.42, .30, .05, black, .01), x, 2.35, .01) for x in xs], "hull")
    # standards, banners
    V.add([standard(k, h_, s_, gold).move(x, y, z) for k, h_, s_, x, y, z in (("gourd", 4.6, .95, 12.6, -2.9, 6.0), ("cross", 4.4, .9, 12.0, 2.6, 6.0), ("bell", 4.5, 1.05, 2.4, -3.6, 5.95), ("bell", 4.5, 1.05, -1.2, 3.6, 5.95), ("cross", 4.6, .95, -6.8, -3.8, 6.1), ("trident", 4.8, .9, -9.6, 3.9, 6.2))], "standards")
    V.add([banner(1.0, 1.7, 4.3, "picture file=boats_%s.png" % f, seed=i).rot("z", -118 + 5 * i).move(x, y, z) for i, (f, x, y, z) in enumerate((("sunflag", 11.4, -3.7, 6.0), ("sunflag", 11.2, 4.0, 6.0), ("tomoeflag", -10.7, -3.6, 6.35), ("sunflag", -12.6, -3.8, 6.5), ("sunflag", -12.4, 4.2, 6.5), ("sunflag", -15.2, -3.1, 7.4), ("tomoeflag", -15.2, 3.4, 7.4)))], "standards")
    # deck gear
    V.add([drum(.55, .8).rot("y", 90).move(-2.9, 0, 6.75), box(.5, .9, .5, wood, .02).move(-2.5, 0, 6.4), anchor_iron(1.9, flukes=4).rot("y", 100).move(13.1, 1.9, 6.75), anchor_iron(1.9, flukes=4).rot("y", 100).move(13.1, -1.7, 6.75), coil((11.9, 0, 6.0), .5, .035, 5, 3), hatch(2.0, 3.6, 1.9, 5.95, .3, black), crate(.9, .6, .5, "wood #4a2a1c").move(-9.6, -1.5, 6.25), ladder((3.0, 0, 5.95), (4.5, 0, 7.0), .8, red)], "gear")
    return V
