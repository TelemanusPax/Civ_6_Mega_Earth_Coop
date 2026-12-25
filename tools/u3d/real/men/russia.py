"""Russian guard infantryman, about 1910. Reference: tools/units/ref/RUSSIA_LI.jpg"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from patterns import *
import cloth, fit, mh, persons, trims

GREEN, RED, CREAM, TROUSER = "#18201d", "#76100f", "#d6cbb0", "#1f2429"
BELT, HEM, SHAFT = 110.0, 77.0, 42.5


def trousers(m, B_):
    """loose breeches that bag over the boots"""
    s = m.shell("trousers", top=107, leg=12)
    s.form(lambda a, P: .45 + .75 * bump(P[:, 2], 49, 6) + .8 * step(P[:, 2], 52, 62) + .15 * step(P[:, 2], 70, 84) - .45 * step(P[:, 2], 90, 98), 25)
    X = s.X
    h = X[:, 2]
    n, n2 = noise(X, 8, 11), noise(X, 5, 17)
    off = step(h, 42.5, 43.5)
    long = off * (.03 + .15 * step(h, 42.6, 44) * step(h, 60, 52) * np.clip(1 + 1.8 * n2, 0, 3) + .10 * bump(h, 66, 7) * (1 + .8 * n2) + .08 * bump(h, 82, 6) * step(X[:, 0], -2, 4))
    wide = off * (.12 + .08 * n - .06 * bump(h, 45, 3)) * step(h, 101, 92)
    field = below(m, [solid(B_)])
    s.drop(field=field, gap=np.where(h < 42.6, .0, .16 + .25 * step(h, 50, 60)), long=long, wide=wide, bend=95, g=.38, mu=.6, fixed=(h > 104) | (h < 42.6), most=np.where(h > 94, .45, 1e3), pull=.3, steps=1500, ramp=650)
    s.wear(field, None)
    p = s.piece(name="trousers")
    p.P = p.P - p.N * (.60 * step(p.A["x0"][:, 2], 43.0, 41.6))[:, None]          # tucked into the boots: the end lies inside their rim
    x = p.A["x0"]
    ax = np.interp(x[:, 2], [14, 51, 89, 100], [1.5, 3.3, 2.0, 1.0])
    out = (np.abs(x[:, 1]) > np.interp(x[:, 2], [14, 51, 89], [16, 12.5, 9])) | (x[:, 2] > 92)
    p.A["d_pipe"] = np.where(out, np.abs(x[:, 0] - ax), 9.0) - .17
    p.A["d_edge"] = np.where(out, np.abs(np.abs(x[:, 0] - ax) - .17), 9.0)
    p.mat = ("wool", dict(color=TROUSER, coarse=.45, fuzz=.3, dust=.12, trim=[["d_pipe", RED]], seams=["d_edge"]))
    return Fall(s, p, True)


def coat_parts(m, c):
    """what the reference shows on the tunic, in cm on the front view"""
    x, arm = c.A["x0"], c.A["arm"]
    L = []
    red, gold, brass = ("wool", dict(color=RED, coarse=.15, fuzz=.4)), ("lace", dict(kind="gold")), ("metal", dict(kind="brass"))
    pipe = ("wool", dict(color=CREAM, coarse=.1, fuzz=.2))
    # plastron: wide at the shoulders, narrow at the belt
    half = [(0, 147.2), (6.5, 146.6), (13.2, 144.6), (14.3, 142.6), (12.2, 136), (9.6, 127), (7.6, 118), (6.6, 111.2), (6.4, 108.5)]
    V = np.array(half + [(-y, z) for y, z in half[::-1]])
    V = np.concatenate([V[:3], curve(V[3:9], 5), curve(V[9:15], 5), V[15:]])
    yz = x[:, 1:]
    f = (c.N[:, 0] > -.25) & (x[:, 0] > 2) & (arm < .75)
    d = np.where(f, polygon(yz, V), 20.0)
    pl = panel(c, d, -.02, .26, red, flat=3, name="plastron")
    L.append(pl)
    q = c.copy()
    q.A["d"] = d
    near = q.cut(np.where(np.abs(d) < 3, -1.0, 1.0))
    for o in outline(near, near.A["d"], .8, up=.20):
        t = tube(o, .17, pipe)
        t.name = "piping"
        L.append(t)
    # two rows of buttons
    rows = [(10.6, 141.6), (9.9, 136.2), (8.9, 130.8), (7.8, 125.4), (6.7, 120.0), (5.9, 114.8)]
    L.append(buttons(c, [(s * y, z) for y, z in rows for s in (1, -1)], 1.05, .45, up=.22, mat=brass))
    # collar with two gold bars at each end
    k = c.collar
    L.append(finish(k, .34))
    u, v = k.A["uvw"][:, 0], k.A["uvw"][:, 1]
    for lo, hi in ((.75, 1.85), (2.55, 3.65)):
        for s in (1, -1):
            d2 = polygon(np.stack([u * s, v], 1), [(.55, lo), (6.4, lo), (7.1, (lo + hi) / 2), (6.4, hi), (.55, hi)])
            L.append(panel(k, d2, .30, .42, gold, name="litzen"))
            d3 = polygon(np.stack([u * s, v], 1), [(1.0, lo + .42), (5.9, lo + .42), (5.9, hi - .42), (1.0, hi - .42)])
            L.append(panel(k, d3, .38, .45, red, name="litzen core"))
    # cuffs with a flap of three buttons
    for s in "LR":
        u, v = cuffxy(c, m, s)
        d4 = np.maximum(v - 7.6, -4 - v)
        L.append(panel(c, d4, -.02, .30, red, flat=2, name="cuff"))
        q = c.copy(); q.A["d"], q.A["u"], q.A["v"] = d4, u, v
        near = q.cut(np.where((np.abs(v - 7.6) < 2), -1.0, 1.0))
        for o in outline(near, near.A["v"] - 7.6, .6, up=.24):
            L.append(tube(o, .15, pipe)); L[-1].name = "piping"
        F = [(-2.3, -2.4), (2.3, -2.4), (2.8, .2), (2.3, 2.3), (2.8, 4.5), (2.3, 6.9), (-2.3, 6.9)]                       # stays on the cuff: above it the sleeve folds
        d5 = polygon(np.stack([u, v], 1), F)
        L.append(panel(c, d5, .2, .52, red, flat=2, name="flap"))
        q.A["d"] = d5
        near = q.cut(np.where(np.abs(d5) < 1.5, -1.0, 1.0))
        for o in outline(near, near.A["d"], .5, up=.46):
            L.append(tube(o, .13, pipe)); L[-1].name = "piping"
        for w in (-1.1, 2.2, 5.5):
            d6 = polygon(np.stack([u, v], 1), [(-1.9, w - .62), (1.7, w - .62), (2.1, w), (1.7, w + .62), (-1.9, w + .62)])
            L.append(panel(c, d6, .46, .60, gold, flat=2, name="litzen"))
            i = np.argsort((u + .9) ** 2 + (v - w) ** 2)[:10]
            L.append(place(button(.8, .36, mat=brass), c.P[i].mean(0) + unit(c.N[i].mean(0)) * .66, c.N[i].mean(0), W=c.W[i].mean(0)))
            L[-1].name = "cuff buttons"
        # open end of the sleeve
    # shoulder straps with two rows of lace
    for sg in (1, -1):
        g = board(c, (1.4, 8.6 * sg, 160), (.3, 20.8 * sg, 160), 5.6, lift=.06, mat=red, point=.0)
        q = g.layer(-.05, .28, r=.10); q.name, q.mat = "strap", red
        L.append(q)
        s_, w_ = g.A["uvw"][:, 0], g.A["uvw"][:, 1]
        for lo, hi in ((-2.3, -.45), (.45, 2.3)):
            L.append(panel(g, np.maximum.reduce([lo - w_, w_ - hi, .5 - s_, s_ - s_.max() + .1]), .24, .34, gold, name="strap lace"))
        i = np.argmin((s_ - 1.5) ** 2 + w_ ** 2)
        L.append(place(button(.95, .42, mat=brass), g.P[i] + g.N[i] * .3, g.N[i], W=g.W[i])); L[-1].name = "strap buttons"
    # belt with its plate, cartridge pouch on his right
    b, g = belt(c, BELT, 4.4, .34, ("leather", dict(color="#5a3118", polish=.5, wear=.3)))
    L += b
    P, N, W = buckle(g, 0)
    L.append(plate(P + N * .36, N, W, 6.6, 5.2, brass))
    P, N, W = bearing(g, -62)
    L += pouch(P + N * .30, N, W, 10.5, 7.6, 3.6)
    # white piping down the edge of the skirt, two buttons below the belt
    k = c.copy()
    k.A["d"] = np.where((x[:, 0] > 3) & (np.abs(x[:, 1]) < 7), x[:, 1] - 2.6, 20.0)
    near = k.cut(np.where((x[:, 2] < BELT - 2.6) & (x[:, 2] > HEM + .3) & (np.abs(k.A["d"]) < 2), -1.0, 1.0))
    for o in outline(near, near.A["d"], .8, up=.16):
        L.append(tube(o, .13, pipe)); L[-1].name = "piping"
    # star of the regiment on his right, its cord hangs to the belt; medal on his left
    white = ("linen", dict(color="#d8d4c8", weave=.05, slub=.1))
    L += pin(star(8, 2.5, 1.1, .4, .8, "silver", "#d8d6cc", 5), c, (-13.6, 135.5), .22, fall=False)
    A, _, _ = [q[0] for q in spots(c, [(-13.2, 134.2)])]
    E, _, _ = [q[0] for q in spots(c, [(-10.6, 113.6)])]
    L.append(hang(c, A, E, 1.5, .17, mat=white, name="cord"))
    A2, _, _ = [q[0] for q in spots(c, [(-14.4, 134.4)])]
    L.append(hang(c, A2, E, 4.5, .17, mat=white, name="cord"))
    for i, (y, z) in enumerate(((-10.8, 113.6), (-10.0, 113.4))):
        L += pin([tassel(4.6, .55, white)], c, (y, z), .30)
    L += pin(medal(("#35588f",), 1.45, 2.6, 3.3), c, (7.6, 139.6), .32)
    return L


def plate(P, N, W, w, h, mat, crown=.5):
    """rectangular belt plate, slightly bowed, with a raised rim and a sunburst"""
    n, k = 61, 49
    a, b = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, k), indexing="ij")
    x, y = b * h / 2, a * w / 2
    ed = np.maximum(np.abs(a) ** 1.0 * 1.0, np.abs(b))
    z = .22 + crown * .3 * (1 - a ** 2) + .12 * step(ed, .86, .92) - .22 * step(ed, .965, 1.0)
    r, t = np.hypot(x, y), np.arctan2(y, x)
    ray = .5 + .5 * np.cos(t * 16)
    z += .10 * step(r, 2.0, 1.7) * step(r, .75, 1.0) * ray + .16 * step(r, .85, .7) * (.7 + .3 * np.cos(r * 7))
    P0 = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij")
    F = np.stack([i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j], -1).reshape(-1, 4)
    p = sew.Piece(P0, F)
    if p.N[:, 2].mean() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    p = p.layer(-.3, 0, r=.05)
    p.mat = mat
    q = place(p, P, N, W=W)
    q.name = "belt plate"
    return q


def make():
    H = persons.load()
    m = Man(H["euro"]["shape"], dict(l=fit.REST, r=fit.REST), ("russia", "stand"))
    B_ = boots(m, SHAFT, mat=("leather", dict(color="#0d0c0b", polish=.80, wear=.10, dust=.05, grain=.45)), sole_mat=("leather", dict(color="#17110c", polish=.3, dust=.15, wear=.4)), crease=1.6, soft=.5, ankle=5.5, tube=.9)
    t = trousers(m, B_)
    c = coat(m, [t], hem=HEM, belt=BELT, name="tunic", mat=("wool", dict(color=GREEN, coarse=.3, fuzz=.3, dust=.04))).piece
    trims.hidden(t.piece, c, m, HEM)
    q = unseen(t.piece, HEM + 9)
    L = [q.cut(37.0 - q.A["x0"][:, 2])]                         # ends inside the boots
    # the tunic itself: hem, neck and sleeves cut to length
    v = np.minimum(cuffxy(c, m, "L")[1], cuffxy(c, m, "R")[1])
    x = c.A["x0"]
    c.collar, inside = collar(m, c, 4.7, gap=.85, mat=("wool", dict(color=RED, coarse=.15, fuzz=.4)))
    cut = np.maximum.reduce([HEM - x[:, 2], np.where(c.A["arm"] > .5, -4.0 - v, -9), inside])
    c.A["d"] = cut
    bare = c.cut(cut)
    b = hemmed(bare, .16, 1.8, .07, 3.0, where=lambda x: x[:, 2] < HEM + .6)
    b.name = "tunic"
    top = [q for q in B_ if q.name == "boots"]
    L += [b] + coat_parts(m, c) + [q.cut(q.P[:, 2] - SHAFT + 1.6 * step(q.A["sa"], -.25, .15)) if q in top else q for q in B_]           # in front and at the sides the rim of the boot hides under the bagging cloth, or it would come through at the bent knee; behind the trousers go in over it
    look = json.loads(json.dumps(H["euro"]["look"]))
    look.update(tone="#b57f64", blood=.8, eye="steel", hair=dict(melanin=.86, red=.25), beard_hair=dict(melanin=.86, red=.3), skin=dict(under=.6))
    skin = dict(tone=look["tone"], blood=look["blood"])
    return tailor.dump("russia", m, L, look, dict(
        covers=cover(bare),
        bare=dict(L=dict(skin=skin), R=dict(skin=skin)),
        hats=[dict(kit="hats", name="shako russian 1910", opts=dict(wear=.08))],
        gun=dict(name="mosin 1891", sling=False, bayonet=True, wood="walnut #4a2814 gloss=.3 wear=.4", plate_mat="iron #4a4744 wear=.25")))


if __name__ == "__main__":
    import time
    t = time.time()
    print(make(), "%.1f s" % (time.time() - t))
