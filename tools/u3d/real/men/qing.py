"""Guardsman of the Qianlong emperor, 1760. Reference: tools/units/ref/QING_RA.jpg (court portrait of an officer):
black hat with upturned brim, red top and peacock feather, dark green-black figured silk robe, blue neck ribbon, blue belt with plaques, sand-coloured figured chaps with black edge, black boots with thick white soles,
sabre in a green scabbard, bow, black bow case, quiver with striped arrows. Holds the bow in the left hand."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from patterns import *
import fit, mh, pattern, persons, trims

ROBE, FIG = "#343830", "#4d5343"
SAND, SANDFIG = "#bda078", "#9a7d56"
BLUE, TEAL, BLACK = "#253657", "#2a5c63", "#151417"
BELT, HEM = 107.0, 25.0


def frame(P, N, up=(0, 0, 1.0)):
    """matrix for things of the old kit that hang on a wall: X = away from it, Z = up"""
    N = unit(np.asarray(N, float) * (1, 1, 0))
    M = np.eye(4)
    Z = np.array(up, float)
    M[:3, :3] = np.stack([N, np.cross(Z, N), Z], 1)
    M[:3, 3] = P
    return M


def cord(c, way, r=.12, mat=None, up=.05, name="neck cord"):
    """a thin cord that lies on the front of a garment; way: places in the front view (cm to his left, height)"""
    P, N, W = spots(c, tailor.curve(np.array(way, float), 8))
    t = tube(even(path(P + N * (up + r), N, W=W), .15, .5), r, mat, twist=1.6)
    t.name = name
    return t


def make():
    H = persons.load()
    who = H["qing"]
    m = Man(who["shape"], dict(l=fit.REST, r=fit.REST), ("qing", "stand"))
    silk = lambda c, f=None, t=None, size=22.0, **k: ("silk", dict(color=c, figure=f or c, tile=pattern.tile(t) if t else None, size=size, **k))
    black, blue, teal = silk(BLACK, shine=.2, matte=.5), silk(BLUE, shine=.3, crumple=.35, matte=.75), silk(TEAL, shine=.3, crumple=.35, matte=.7)
    robe = silk(ROBE, FIG, "lozenges", 6.2, dust=.08, shine=.05, crumple=.35, fade=.35, dome=1.0, matte=.85, patch=1.0)
    sand = silk(SAND, SANDFIG, dust=.15, shine=.05, crumple=.35, fade=.35, matte=.7, stamps=[("st1", pattern.tile("one_roundel"), 8.4), ("st2", pattern.tile("one_cloud"), 4.0)])
    shoes = boots(m, 36.0, heel=.5, sole=2.9, toe=1.6, square=2.3, shaft=1.1, calf=1.3, point=.35, ankle=5.8, tube=1.1, crease=1.6, soft=.55, strap=False, high=1.06, mat=("silk", dict(color="#151417", tile=None, shine=.05, dust=.10, crumple=.9, matte=.6)), sole_mat=("linen", dict(color="#cfc8b8", dirt=.5, dust=.35)))
    t = breeches(m, knee=35.0, room=2.6, low=52, bag=.05, pleat=.3, folds=6, leg=13, into=solid(shoes, 1.0), mat=silk("#2a3340"))
    legs = hull(m, [q for q in shoes if q.name == "boots"] + [t])
    k = coat(m, [legs], hem=HEM, belt=BELT, slit=("front", "back"), sewn=84, flare=.42, pad=.2, sleeve=1.2, cuff=.7, folds=1.35, skirt=1.3, ease=.8, gather=.6, snug=.035, draw=.008, reach=27, gfront=.4, count=17, loose=.06, bend=80, g=.22, hang=.40, knee=.92, seam=False, name="robe", mat=robe)
    c = k.piece
    K = collar(m, c, height=2.7, gap=.8, front_drop=.4, open_=.03, mat=silk("#1f2d45", shine=.3, crumple=.3, matte=.8))       # narrow standing collar
    neck = K[1]
    q = K[0].P
    zf = float(q[(np.abs(q[:, 1]) < 1.5) & (q[:, 0] > 5)][:, 2].min()) + .25        # where it meets the robe in front
    sleeves(m, c)
    chap = lambda x, y, z: np.maximum.reduce([33.0 + 11.0 * step(y, 14.0, 2.0) ** 1.5 - z, .45 + .055 * np.maximum(BELT - z, 0) - np.where(x > 0, y, 99), (np.degrees(np.arctan2(y, x - 3)) - 118) * .28, z - BELT - 1])     # outline of the chaps (y: distance from the middle, the lower corner in front is round)
    P = c.P
    hidden = np.minimum.reduce([-4.0 - chap(P[:, 0], np.abs(P[:, 1]), P[:, 2]), 92 - P[:, 2], P[:, 2] - 40, np.where(c.A["arm"] < .3, 99, -9)])      # under them the robe ends: nothing there can come through
    b, bare = finish_coat(m, c, HEM, K, open_=hidden, wrist=-3.6, lining=3.0)
    ch = skirt(m, [drum([c], HEM - 1, BELT + 2)], top=BELT + 1.0, hem=33.0, flare=.50, wide=.14, folds=1.2, room=.45, bend=170, g=.42, knee=.92, gap=.65, mat=sand, name="chaps", worn=False)
    trims.clear(ch.piece, c, .40, man=m)                              # below the belt the robe would come through
    x = ch.piece.A["x0"]
    ch.piece.A["sl"] = np.zeros((len(x), 3))
    big = stamps(ch.piece, "st1", 8.4, 19.0, 17.5, (9.5, 44.0), where=np.abs(x[:, 1]) > 4)
    stamps(ch.piece, "st2", 4.0, 9.5, 8.75, (0.0, 44.0), taken=[(big[0], 7.6)])
    d = chap(x[:, 0], np.abs(x[:, 1]), x[:, 2])
    p = ch.piece.cut(d + .35)
    L = shoes + [t.piece.cut(t.piece.A["x0"][:, 2] - 86).layer(-.02, .10, r=.05), b, p.layer(-.02, .14, r=.06, lining=3.0)]
    L.append(panel(ch.piece, np.maximum(d, -.80 - d), -.05, .24, black, name="chaps edge"))       # bound with black on both sides
    # collar, wristbands turned up, side closing from the neck to the right arm with ball buttons
    L.append(finish(c.collar, .24))
    for s in "LR":
        u, v = cuffxy(c, m, s)
        on = np.abs(v) < 30
        L.append(panel(c, np.where(on, np.maximum(v + 1.2, -3.8 - v), 9), .13, .26, blue, name="cuff"))
    q = c.A["x0"]
    u = 17 * np.arctan2(q[:, 1], q[:, 0] - 2.0)                 # way round the trunk: seen from the front the line would smear where it reaches his side
    way = np.array([(-.2, zf + .6), (-1.6, zf - 1.3), (-5.5, 143.2), (-11.5, 139.5), (-16.2, 133.0), (-17.4, 122.0), (-17.4, 112.0)])
    fr = np.nonzero((q[:, 0] > 2) & (c.A["arm"] < .6))[0]
    way[:4, 0] = [u[fr[np.argmin(((q[fr, 1:] - w) ** 2).sum(1))]] for w in way[:4]]
    way[4:, 0] = -23.2, -24.0, -24.0
    dd = _dist(np.stack([u, q[:, 2]], 1), way)
    on = (c.A["arm"] < .6) & (neck < -.05)
    L.append(panel(c, np.where(on, np.abs(dd) - .32, 9), .13, .21, black, name="closing"))
    L.append(buttons(c, [(-2.0, zf - 1.4), (-8.6, 141.4), (-14.4, 136.4)], r=.52, h=.55, up=.2, kind="dome"))
    # belt with four plaques, ribbons at the hips
    w, g = belt(c, BELT, 4.2, .30, blue, stitch=None, on=[p])
    L += w
    for a in (-34, -12, 12, 34):
        P, N, W = bearing(g, a)
        L += trims.lie([disc(1.55, .30, .2, ("metal", dict(kind="gold", tarnish=.25)), "plaque"), disc(1.0, .20, .0, ("metal", dict(kind="silver", tarnish=.1, rough=.25)), "plaque stone")], w[0], P, N, W, 1.5)
    f = below(m, [legs, k, ch])
    for i, (a, col, l, wd) in enumerate(((-58, teal, 40, 3.2), (-67, blue, 33, 2.8), (45, teal, 36, 3.2))):
        q = ribbon(m, c, g, f, a, l, wd, col, seed=i * 3, slant=(-.05, .06, .04)[i], point=(2.0, -1.4, 2.0)[i])
        q = q.cut(q.P[:, 2] - BELT + 1.3)                          # tucked in behind the belt
        L.append(trims.wear_with(q, p, 40.0))                      # they lie on the chaps and go with them
    # thin cord tied at the throat: a small bow and two ends that hang on the chest
    q = ("silk", dict(color="#3c5a78", tile=None, matte=.6, crumple=.1))
    for way in ([(.3, zf + .3), (.1, zf - 4.0), (-.7, zf - 9.5)], [(.5, zf + .3), (.9, zf - 3.5), (1.6, zf - 7.6)]):
        L.append(cord(c, way, mat=q))
        P, N, W = spots(c, [way[-1]])
        L.append(buttons(c, (P, N, W), r=.24, h=.36, up=.05, kind="ball", mat=q, name="cord knot"))
    for sg in (1, -1):
        L.append(cord(c, [(.4 + sg * a, zf + b) for a, b in ((0, -1.0), (.9, -.75), (1.8, -.95), (1.95, -1.7), (1.1, -1.85), (0, -1.2))], mat=q, up=.14))
    L.append(buttons(c, [(.4, zf - 1.1)], r=.34, h=.52, up=.16, kind="ball", mat=q, name="cord knot"))
    # the plait
    zz = np.concatenate([np.linspace(147, 108, 40)])
    P, N = behind(c, zz, 0.0, 1.35)
    X = m.skin[0]
    nape = lambda z: float(X[(np.abs(X[:, 2] - z) < .7) & (np.abs(X[:, 1]) < 2)][:, 0].min())
    K = np.array([nape(162.5) - .5, 0, 162.5])
    top = np.array([K] + [[nape(h) - 1.35 - .10 * (162 - h), 0, h] for h in (160, 157, 154, 151.5, 149.5)])
    C = np.concatenate([top, P])
    NN = np.concatenate([np.tile([-1.0, 0, 0], (len(top), 1)), N])
    for _ in range(8):
        C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
    We = onto(c, C, 30)[2]
    k_ = step(C[:, 2], 150, 158)[:, None]
    hd = np.zeros((1, len(fit.BONES)))
    hd[0, fit.BONES.index("Head")] = 1
    L += plait(C, NN, r=1.45, pitch=4.8, W=We * (1 - k_) + hd * k_, tail=8.0, tie=blue)
    # weapons
    P, N, W = bearing(g, 93)                                    # worn hilt to the rear, so that it is out of the way of the bow
    sword = sheathed("dao", P + [0, 0, -4.5], N, (.86, -.27, -.43), out=2.6, share=dict(Pelvis=.72, LLeg=.28), metal="brass wear=.3", cover="shagreen #1d7a52")
    P, N, W = bearing(g, 70)
    case = dict(kind="blade", worn=True, name="qing_bowcase", label="bow case", at=frame(P + N * .4, N).tolist(), opts=dict(side="L", with_bow=False, gap=4.5, belt=4.2, bulge=2.2))      # the saber passes between the belt and the case
    P, N, W = bearing(g, -118)
    quiver = dict(kind="blade", worn=True, name="qing_quiver", label="quiver", at=frame(P + N * .5, N).tolist(), opts=dict(side="L", angle=66))
    look = json.loads(json.dumps(who["look"]))
    sh = fit.head_move(m.V0)
    look["cut"], look["cutting"] = "queue", dict(knot=[float(v) for v in K - sh], r=1.0)
    look["tash"] = dict(length=2.3, droop=.55, n=1700)
    look["beard"] = dict(goatee=1, length=2.5, n=1300)
    look["lines"] = dict(forehead=.20, frown=.32, crow=.24, bag=.42, naso=.42, marion=.25, corner=.32, lumps=.34)
    look["shave"] = .8
    look["hair"] = look["beard_hair"] = dict(melanin=1.0, red=.0)
    skin = dict(tone=look["tone"], blood=look["blood"])
    hands = dict(L=dict(skin=skin), R=dict(skin=skin))
    return tailor.dump("qing", m, L, look, dict(covers=cover(bare), bare=hands, props=[sword, case, quiver], hats=[dict(kit="headgear", name="qing_winter", opts=dict(feather_="peacock", height=14.0, up=5.4, lean=3.4))],
                                               held=[dict(kind="blade", name="manchu_bow", label="bow", how=dict(side="L", grip="bow", axis=2))]))


def _dist(p, V):
    """distance of points to a line of corners"""
    a, b = V[:-1], V[1:]
    d = b - a
    t = np.clip(((p[:, None] - a) * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.sqrt(((p[:, None] - a - d * t[..., None]) ** 2).sum(2).min(1))


if __name__ == "__main__":
    import time
    t = time.time()
    print(make(), "%.1f s" % (time.time() - t))
