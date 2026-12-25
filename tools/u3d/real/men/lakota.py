"""Hunkpapa Lakota rifleman, 1876. Reference: tools/units/ref/LAKOTA_LI.jpg (photograph, 1872): kerchief round the brow, stripped quills with horsehair, long hair in front of the shoulders, necklaces,
skin shirt with beaded strips over shoulders and arms and long fringes. Below: blue trade cloth leggings with beaded strips, red breechcloth, beaded moccasins. Brass-framed Winchester of 1866."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from trims import *
import fit, mh, pattern, persons

HIDE, RED, BLUE = "#a1825a", "#7d1f1b", "#1c2740"
BELT, HEM = 105.0, 67.0


def side(m, x, s=1.0):
    """leggings: cm across from the outer seam (forwards positive)"""
    ax = np.interp(x[:, 2], [14, 51, 89, 100], [1.5, 3.3, 2.0, 1.0])
    out = (np.abs(x[:, 1]) > np.interp(x[:, 2], [14, 51, 89], [16, 12.5, 9])) | (x[:, 2] > 92)
    return np.where(out, x[:, 0] - ax, np.where(x[:, 0] > ax, 99.0, -99.0))


def solid_shoe(L):
    """moccasins closed on top, for what falls over them"""
    P, T, k = [], [], 0
    for q in L:
        if q.name == "slippers":
            X, F = plugged(q.body.P, q.body.F4, 9.0)
            P.append(X), T.append(np.concatenate([F, q.body.F3]) + k)
            k += len(X)
    return np.concatenate(P), np.concatenate(T)


def make(quick=False):
    H = persons.load()
    who = H["lakota"]
    m = Man(who["shape"], dict(l=fit.REST, r=fit.REST), ("lakota", "stand"))
    skin_, stroud, red = ("hide", dict(color=HIDE, smoke=.8, dirt=.6, crumple=.4)), ("wool", dict(color=BLUE, coarse=.6, dust=.25)), ("wool", dict(color=RED, coarse=.6, dust=.1))
    strip_, broad, band_ = ("beads", dict(pic=pattern.lakota_strip(), w=42, h=168)), ("beads", dict(pic=pattern.lakota_strip(56, 224), w=56, h=224)), ("beads", dict(pic=pattern.lakota_band(), w=12, h=24))
    L = []
    # moccasins, leggings
    shoes, feet = slippers(m, open_=(7.5, 6.8, 8.5, 8.5), toe=1.5, square=2.2, heel=.1, point=0, sole=.4, mat=("hide", dict(color="#a57a48", dirt=.6, dust=.4)), sole_mat=("hide", dict(color="#6e5232", dirt=.7, dust=.5)))
    L += shoes
    for q in shoes:
        if q.name == "slippers":
            b = q.body
            X = b.P
            L.append(beadstrip(b, X[:, 2] - 1.35, X[:, 0] * np.where(X[:, 1] * np.sign(X[:, 1].mean()) > np.abs(X[:, 1].mean()), 1, -1), 1.0, band_, .10, .20, name="moccasin border"))
            top_ = X[:, 0] - (X[:, 0].max() - 7.4)
            mid = X[:, 1] - np.interp(X[:, 0], [X[:, 0].min(), X[:, 0].max()], [X[X[:, 0] < X[:, 0].min() + 6][:, 1].mean(), X[X[:, 0] > X[:, 0].max() - 5][:, 1].mean()])
            L.append(beadstrip(b, mid, top_, 2.5, strip_, .10, .20, np.maximum.reduce([np.hypot(mid, np.maximum(top_ - 2.0, 0) * .8) - 2.6, -5.5 - top_, 2.9 - X[:, 2], .3 - b.N[:, 2]]), name="moccasin toe"))
    t = trousers(m, [solid_shoe(shoes)], top=105, hem=8.0, room=1.2, calf=.6, folds=2.0, bend=95, stack=.10, cut=7.4, mat=stroud, name="leggings")
    x = t.piece.A["x0"]
    u = side(m, x)
    L[:] = [under(q, t.piece.cut(9.0 - x[:, 2]), 2.0) if q.name == "slippers" else q for q in L]
    legs = hull(m, [t] + [q for q in shoes if q.name == "slippers"])
    clear(t.piece, join([q.body for q in shoes if q.name == "slippers"]), .42, man=m, soft=16)      # no heel comes through as he stands
    L.append(hemmed(t.piece.cut(np.maximum(x[:, 2] - 84, 9.0 - x[:, 2])), .16, 1.6, .06, 2.5, where=lambda x: x[:, 2] < 30))
    L.append(beadstrip(t.piece, u - 1.0, x[:, 2], 3.3, strip_, .13, .27, np.maximum(9.8 - x[:, 2], x[:, 2] - 80), "leggings beadwork"))
    f = below(m, [t])
    for s in (1, -1):
        c = band_curve(t.piece, np.where(x[:, 1] * s > 0, u, 99.0), x[:, 2], -2.6, 13.0, 78)
        L.append(fringe(m, c, f, L=9.0, every=.62, width=.36, hang=(0, .16 * s, -1), mat=("hide", dict(color="#a8804e")), seed=5 + s, out=.2))
    # breechcloth: a flap in front and one behind, the rest is hidden
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    ring_ = path(np.stack([1.0 + 9.5 * np.cos(a), 17.5 * np.sin(a), 0 * a + 92], 1), np.stack([np.cos(a), np.sin(a), 0 * a], 1), closed=True)
    F = below(m, [legs])
    flaps = [ribbon(m, t.piece, ring_, F, deg, 50 - 2 * i, 25, red, up=.1, bend=280, point=0.01, seed=31 + i, name="breechcloth", pinch=1.0, thick=.18, wave=1.1) for i, deg in enumerate((0, 180))]
    # shirt
    k = coat(m, [legs], hem=HEM, belt=BELT, flare=.34, pad=.15, sleeve=1.3, cuff=1.1, folds=1.1, skirt=1.0, ease=.8, gather=.5, snug=.030, draw=.008, reach=24, gfront=.3, count=13, loose=.04, bend=230, g=.24, hang=.42, knee=.15, half=4.0, seam=False, name="shirt", mat=skin_)
    c = k.piece
    x = c.A["x0"]
    for q, half in zip(flaps, (4.0, 11.0)):
        r = q.raw
        r.A["x0"], r.A["arm"] = r.P.copy(), np.zeros(len(r.P))
        tailor.follow(r, m, half=half)                          # in front each half goes with its own leg, or the thigh comes through in a stride; behind both legs share it over its whole width, or it breaks down the middle
        v, e = (1 - r.A["v"]) * 49, 0.0
        clear(r, t.piece, .35, man=m, soft=14)                           # it lies on the leggings, also on the fold over the knee
        sink(r, c, step(r.A["x0"][:, 2], HEM - 3, HEM - .5), man=m)      # its upper end goes under the shirt
        r = r.cut(r.A["x0"][:, 2] - HEM - 10)                   # nobody sees more of it under the shirt
        v = (1 - r.A["v"]) * 49
        for hi, col in ((3.0, None), (4.6, "#c9a03c"), (5.6, None), (7.2, "#e6ddc8"), (8.2, None), (9.8, "#2f4f8a"), (99.0, None)):      # ribbons sewn into the cloth: laid on top they would sink in when it is stretched
            z = r.cut(np.maximum(e - v, v - hi)).layer(-.09, .09, r=.03)
            z.name, z.mat = "breechcloth", red if col is None else ("silk", dict(color=col, tile=None, shine=.3, crumple=.2))
            L.append(z)
            e = hi
    neck = vneck(m, x, deep=139.0, slope=.30, wide=.1)
    ragged = lambda q: HEM + .5 * noise(q, 4.0, 3) + 1.6 * np.cos(q[:, 1] * .18) ** 2
    b, bare = finish_coat(m, c, ragged, open_=neck, wrist=-2.6, thick=.20, lining=3.0)
    L.append(b)
    F = below(m, [legs, k])
    for q in sorted(iso(c, np.where(c.A["arm"] < .5, ragged(x) - x[:, 2] + .6, -9.0)), key=lambda q: -sew.length(q)[-1])[:2]:
        L.append(fringe(m, dict(even(q, .3, 1.0)), F, L=6.5, every=.60, width=.42, uneven=.35, mat=("hide", dict(color="#ad8551", dirt=.5)), seed=80, out=.10))
    # beadwork: over the shoulders and down the sleeves
    fur = ("hide", dict(color="#ad8551", dirt=.35))
    F = below(m, [legs, k])
    for s, sg in (("L", 1), ("R", -1)):
        u, v = over_shoulder(c, 11.6, sg)
        low = 125.5 - c.A["x0"][:, 2]                            # the strip ends level on chest and back
        L.append(beadstrip(c, u, v, 4.5, broad, .13, .29, np.maximum(low, neck + 1.0), "shoulder beadwork"))
        v = np.where(low > 0, 99.0, v)
        for lo, hi, ln, i in ((-26, -2, 30, 0), (2, 23, 21, 1)):
            q = band_curve(c, u, v, 4.8, lo, hi)
            L.append(fringe(m, q, F, L=ln, every=.46, width=.26, mat=fur, seed=40 + i + (sg > 0) * 2, out=.25, hang=(0, .18 * sg, -1)))
        a_ = armframe(m, s)[1]
        u, v = on_sleeve(c, m, s, -8)
        L.append(beadstrip(c, u, v, 4.5, broad, .13, .29, np.maximum(-1.2 - v, v - 41), "sleeve beadwork"))
        q = band_curve(c, u, v, -4.8, 1.0, 41)
        L.append(fringe(m, q, F, L=lambda P: 27.0 - 13.0 * step(P[:, 2], 118, 97), every=.44, width=.26, mat=fur, seed=50 + (sg > 0), out=.25, hang="pose"))
    # belt with brass tacks
    w, g = belt(c, BELT, 5.4, .42, ("leather", dict(color="#3b2415", polish=.5, wear=.55)), stitch=None)
    L += w
    L.append(tacks(g, "all", .40, (-1.75, 1.75), .30, lift=.42, every=1.5))
    L.append(tacks(g, "half", .40, (0,), .30, lift=.42, every=1.5))
    # necklaces
    F = below(m, [k])
    white, dark, ground = ("bone", dict(color="#ece4d0", polish=.8)), ("bone", dict(color="#1f3a78", polish=1.0, age=.1)), ("bone", dict(color="#a02420", polish=1.0, age=.1))
    L += choker(m, 146.6, 150.4, n=34, r=.40, open_=64, bare=bare)
    F = below(m, [k] + [(q.P, craft.tris(q.F4)) for q in L if q.name == "shoulder beadwork"])
    for ln, r, mats in ((60, .36, [white, white, white, dark]), (78, .30, [dark, dark, ground]), (94, .34, [white, white, dark])):
        q, F = necklace(c, F, ln, r, mats, seed=int(ln))
        L += q
    low = np.concatenate([q.P for q in L if q.name == "necklace"][-2:])
    low = low[low[:, 0] > 6][:, 2].min()
    P, N, W = [q[0] for q in spots(c, [(0.0, low - 2.6)])]
    L += upon([disc(2.9, .32, .10, ("bone", dict(color="#d9cdb4", polish=1.0, age=1.0)), "gorget")], P, N, W, lift=.62)
    L += upon([disc(.55, .16, .05, ("metal", dict(kind="brass", tarnish=.5)), "gorget stud")], P, N, W, (0, 1.9), lift=.80)
    # knife in a beaded case on the left side of the belt
    P, N, W = bearing(g, 47)                                    # worn in front of the belt, the hilt above it
    P, Y, D = on_belt(c, w, P, N, (-.05, .16, -1), 6.8, up=13.0, down=19.5)
    L += knife(c, P - D * 3.6, Y, D, beads=strip_)
    # hair: smooth locks from behind the ears, wrapped in red cloth in front of the shoulders
    sh = fit.head_move(m.V0)
    look = dict(json.loads(json.dumps(who["look"])), tone="#9c6b4b", skin=dict(under=.85))
    K = {1: np.array([-1.0, 7.7, 151.0]), -1: np.array([-1.0, -7.7, 151.0])}
    look["cutting"] = dict(knots=[K[1].tolist(), K[-1].tolist()], down=3.0, lead=[.55, .2, -.85])
    F = below(m, [k])
    hd = np.zeros((1, len(fit.BONES)))
    hd[0, fit.BONES.index("Head")] = 1
    for sg in (1, -1):
        z = np.linspace(141.5, 113, 24)
        P, N, _ = spots(c, [(sg * (9.6 - .9 * step(h, 135, 114)), h) for h in z])
        P = P + N * 1.7
        k0 = K[sg] + sh
        C = np.concatenate([[k0 + [-2.0, -1.0 * sg, 4.2], k0 + [-.6, 0, .8], k0 + [1.6, .7 * sg, -2.6]], P])      # it begins under the hair behind the ear
        C = tailor.curve(C, 6)
        far = np.interp(C[:, 2], [141, 150, 153, 156], [1.6, 1.0, .35, .05])
        for _ in range(60):
            d, gr = F.both(C)
            C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
            C += gr * np.maximum(far - d, 0)[:, None]
            C[0] = k0 + [-2.0, -1.0 * sg, 4.2]
        Nn = unit(F.both(C)[1])
        We = onto(c, C, 40)[2]
        q = step(C[:, 2], 143, 151)[:, None]
        We = We * (1 - q) + hd * q
        i = int(np.argmin(np.abs(C[:, 2] - 139.5)))
        j = int(np.argmin(np.abs(C[:, 2] - 118.5)))
        L.append(lock(C[:i + 6], Nn[:i + 6], We[:i + 6], r=1.45, hairs=1700, thick=.022, tail=.5, start=.22, loose=.42, seed=60 + sg))
        L.append(wound(C[i:j + 1], Nn[i:j + 1], We[i:j + 1], r=1.30, mat=red))
        L.append(lock(C[j - 4:], Nn[j - 4:], We[j - 4:], r=1.05, hairs=900, thick=.022, tail=5.0, loose=.45, seed=70 + sg))
    skin = dict(tone=look["tone"], blood=look["blood"])
    band = "cloth pat=flowers,#a87c30,#552a19,#dccfae kind=cotton scale=.42"
    return tailor.dump("lakota", m, L, look, dict(covers=cover(bare), bare=dict(L=dict(skin=skin), R=dict(skin=skin), footL=dict(skin=skin, shoe=feet["L"]), footR=dict(skin=skin, shoe=feet["R"])),
                       hats=[dict(kit="headgear", name="eagle_feather", opts=dict(band=band, band_w=5.0, snug=.12, band_at=(6.3, 4.9, 2.4), tails=(9, 7), crease=.20, band_folds=2.6, band_knot=98, at=((168, 60, 10, 12),), color="#8f2a22", trim="#2a100c", L=28.0)), dict(kit="headgear", name="stripped_quills", opts=dict(off=-1.7))],
                       gun=dict(name="winchester 1866", sling=False, wood="walnut #4a2a17 gloss=.3 wear=.5")))


if __name__ == "__main__":
    import time
    t = time.time()
    print(make(), "%.1f s" % (time.time() - t))
