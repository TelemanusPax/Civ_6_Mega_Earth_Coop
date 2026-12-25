"""Camouflage cloth, printed as the real patterns were: brush strokes, leaves, spots, splinters. One repeat per painter as a Canvas (cm); colours are a list, the ground first."""
from .textile_canvas import *
from .textile_weave import cols
from .textile_print import cloth_grain
PAT, ALIAS = {}, {}


def pat(base="cotton", **alias):
    def deco(f):
        k = f.__name__.rstrip("_")
        PAT[k] = (f, base)
        for a, o in alias.items():
            ALIAS[a] = (k, o)
        return f
    return deco


def blots(c, cells, seed, share, oct=3, keep=.5, bend=0.0, cell=0, edge=1.2, f=None):
    """mask of irregular patches that cover a share of the sheet. cells: patches along (height, width); bend: cm the outlines are pushed about; cell: cm of stepped edges"""
    H, W = c.H, c.W
    f = noise(H, W, cells, seed, oct, keep) if f is None else f
    if bend:
        f = warp(f, noise(H, W, (cells[0] * 3, cells[1] * 3), seed + 50, 2) * bend * c.kx, noise(H, W, (cells[0] * 3, cells[1] * 3), seed + 51, 2) * bend * c.ky)
    t = float(np.quantile(f[::3, ::3], 1 - share))
    if cell:
        k = max(2, int(round(cell * c.ky)))
        m = (f[k // 2::k, k // 2::k] > t)
        return np.repeat(np.repeat(m, k, 0), k, 1)[:H, :W].astype(F4) if H % k == 0 and W % k == 0 else grow(m.astype(F4)[..., None], W, H)[..., 0]
    g = np.hypot(*np.gradient(f[::4, ::4])) / 4
    e = float(np.median(g)) * edge
    return step(f, t - e, t + e)


def spread_places(c, n, rng):
    """n places spread evenly but without order"""
    i = np.arange(n)
    p = np.stack([(i * .754877666 + rng.random()) % 1, (i * .569840291 + rng.random()) % 1], 1)
    return (p + rng.normal(0, .25 / math.sqrt(n), (n, 2))) * (c.w, c.h)


def strokes(n, L, w, c, rng, angle=0, spread=10, bend=.12, dry=.35, hairs=13):
    """dry strokes of a broad brush: outlines. L, w = (from, to) length and width in cm; dry: how ragged the ends are"""
    out = []
    for p in spread_places(c, n, rng):
        a, l, b = angle + rng.normal(0, spread), rng.uniform(*L), rng.uniform(*w)
        q = curve([(-l / 2, rng.normal(0, bend) * l * .4), (-l / 6, rng.normal(0, bend) * l * .4), (l / 6, rng.normal(0, bend) * l * .4), (l / 2, rng.normal(0, bend) * l * .4)], 5, False)
        s = np.linspace(0, 1, len(q))
        k = max(5, int(hairs * b / np.mean(w)))
        e0, e1 = blur(rng.random(k)[:, None], 1, (0,))[:, 0], blur(rng.random(k)[:, None], 1, (0,))[:, 0]
        for j in range(k):
            t = (j + .5) / k * 2 - 1
            lo, hi = dry * .55 * e0[j] + .10 * abs(t) ** 3, 1 - dry * .85 * e1[j] - .10 * abs(t) ** 3
            m = (s >= lo) & (s <= hi)
            if m.sum() < 2:
                continue
            P = q[m] + np.stack([0 * s[m], t * b / 2 * (1 + .12 * np.sin(s[m] * 5 + p[0]))], 1)
            u = np.linspace(0, 1, m.sum())
            out += thick(turn2(P, a) + p, b / k * 1.45 * np.interp(u, [0, .10, .86, 1], [.35, 1, 1, .15]), dots=6)
    return out


def wisps(n, L, w, c, rng, angle=0, spread=8, bend=.10, fork=.5, lump=.25):
    """tapering, swelling stripes, some of them forked"""
    out = []
    for p in spread_places(c, n, rng):
        a, l, b = angle + rng.normal(0, spread), rng.uniform(*L), rng.uniform(*w)
        q = curve([(x * l, rng.normal(0, bend) * l * .3) for x in (-.5, -.25, 0, .25, .5)], 6, False)
        s = np.linspace(0, 1, len(q))
        v = b * np.sin(np.pi * np.clip(s, .02, .98)) ** .6 * (1 + lump * np.interp(s, np.linspace(0, 1, 7), rng.normal(0, 1, 7)))
        out += thick(turn2(q, a) + p, np.maximum(v, .08), dots=8)
        if rng.random() < fork:
            i, d = int(len(q) * rng.uniform(.35, .6)), rng.choice([-1, 1])
            r = curve([q[i], q[i] + (l * .16, d * b * .75), q[i] + (l * .36, d * b * 1.25)], 6, False)
            out += thick(turn2(r, a) + p, np.linspace(b * .75, .08, len(r)), dots=8)
    return out


def finish(c, seed=0, soft=1):
    c.img = blur(c.img, soft)
    return cloth_grain(c, .05, seed)


@pat("cotton", india_para=dict(colors=("#8b8559", "#3f4f35", "#5d3f2b"), seed=5), pakistan_ssg=dict(colors=("#a0905f", "#4a5a3a", "#6b4a30"), seed=6), darah_mengalir=dict(colors=("#b3a37b", "#5b6b45", "#7c3b29"), kind="flow"), turkish_brush=dict(colors=("#9c9468", "#4c5c3a", "#5f4430"), seed=7))
def denison(colors=None, size=62, kind="mop", seed=1):
    """British paratroop smock: broad mops of dark green and red-brown over sandy green, darker where they cross. kind="flow": Indonesian darah mengalir, thinner and longer, running down"""
    g, a, b = cols(colors, "#a1956a", "#4e5e3c", "#6e452f")[:3]
    c = Canvas(size, size, 15, g)
    r = np.random.default_rng(seed)
    c.lay(blots(c, (4, 3), seed + 9, .4, 2) * .22, shade(g, .82))
    if kind == "flow":
        c.fill(strokes(26, (16, 34), (2.6, 5.5), c, r, 78, 12, .20, .5), a), c.fill(strokes(24, (16, 36), (2.2, 5.0), c, r, 78, 12, .22, .55), b)
        m = np.minimum(np.abs(c.img - b).sum(2), 1)
        return finish(c, seed)
    A, B = Canvas(size, size, 15, "#000"), Canvas(size, size, 15, "#000")
    A.fill(strokes(17, (16, 34), (4.5, 9.0), A, r, 12, 28, .18, .42, 17), "#fff"), B.fill(strokes(15, (15, 32), (4.0, 8.5), B, r, -12, 30, .18, .42, 17), "#fff")
    m, n = A.img[..., 0], B.img[..., 0]
    c.lay(m * .96, a), c.lay(n * .92, b), c.lay(m * n * .75, blend(a, b, .5) * .72)
    return finish(c, seed)


@pat("cotton", lizard_portuguese=dict(colors=("#a39c66", "#4c5f3e", "#6e4430"), seed=8), lizard_katanga=dict(colors=("#a89a60", "#465a38", "#5f3c28"), seed=9), lizard_greek=dict(colors=("#9a9a72", "#55684a", "#5d4636"), seed=10), lizard_vietnam=dict(colors=("#8c9060", "#3d4d33", "#5a3f2c"), seed=11))
def lizard(colors=None, size=56, seed=2):
    """French TAP 47 and its many children: lying brush stripes of dark green and brown on pale khaki green, the ends streaked like lizards' tails"""
    g, a, b = cols(colors, "#98966b", "#4d5a3a", "#5c4030")[:3]
    c = Canvas(size, size, 16, g)
    r = np.random.default_rng(seed)
    A, B = Canvas(size, size, 16, "#000"), Canvas(size, size, 16, "#000")
    A.fill(strokes(30, (13, 34), (2.0, 4.8), A, r, 0, 7, .09, .62, 13), "#fff"), B.fill(strokes(28, (12, 32), (1.8, 4.6), B, r, 0, 7, .09, .62, 13), "#fff")
    m, n = A.img[..., 0], B.img[..., 0]
    c.lay(m, a), c.lay(n * .97, b), c.lay(m * n * .5, shade(blend(a, b, .5), .7))
    return finish(c, seed)


@pat("cotton", leopard_congo=dict())
def leopard(colors=None, size=46, seed=4):
    """leopard-spot cloth of the Congo paratroopers: brown patches ringed by broken black on sandy green"""
    g, a, k, l = cols(colors, "#a3955f", "#75502f", "#25231d", "#6d7446")[:4]
    c = Canvas(size, size, 17, g)
    r = np.random.default_rng(seed)
    c.lay(blots(c, (4, 4), seed, .38, 2), l)
    for p in spread_places(c, 74, r):
        R, t = r.uniform(1.3, 2.7), r.uniform(0, 360)
        c.fill(place([blob(1, 8, .25, r, 1.35)], p, R * .8, t), a)
        n = int(r.integers(3, 6))
        for j in range(n):
            u = np.radians(np.linspace(j * 360 / n + r.uniform(5, 16), (j + 1) * 360 / n - r.uniform(5, 20), 7))
            q = np.stack([np.cos(u) * 1.35, np.sin(u)], 1) * R * r.uniform(.92, 1.08)
            c.fill(place(thick(q, R * .42 * np.sin(np.linspace(.25, 2.9, 7)) ** .7 + .05, dots=8), p, 1, t), k)
    return finish(c, seed)


@pat("cotton", frogskin_beach=dict(colors=("#c2a878", "#d8c59a", "#8f6a44", "#6b4a30", "#a88254")), duck_hunter=dict(colors=("#b5a67a", "#7d8152", "#4d5736", "#5e4630", "#988a5a"), seed=7))
def frogskin(colors=None, size=52, seed=3):
    """US Marine Corps 1942: rounded spotted patches like a frog's back, green side (frogskin_beach: the brown side)"""
    g, l, d, b, o = cols(colors, "#9f9a70", "#717c4c", "#414c31", "#5e4632", "#87824f")[:5]
    c = Canvas(size, size, 18, g)
    r = np.random.default_rng(seed)
    big = spread_places(c, 48, r)
    for i, p in enumerate(big):
        k = [l, d, b, l, o, d][i % 6]
        R = r.uniform(2.6, 5.2)
        t = r.uniform(0, 360)
        c.fill(place([blob(1, 11, .26, r, r.uniform(1.0, 1.7))], p, R, t), k)
        for j in range(int(r.integers(3, 7))):                  # spots on and round the patch
            a, q = r.uniform(0, 6.28), r.uniform(.15, 1.45)
            e = [d, g, b, l, o][int(r.integers(5))] if q < .9 else k
            c.fill(place([blob(1, 7, .22, r, r.uniform(1, 1.4))], p + np.array([math.cos(a), math.sin(a)]) * R * q, r.uniform(.35, 1.05), r.uniform(0, 360)), e)
    for p in spread_places(c, 120, r):
        c.fill(place([blob(1, 7, .22, r, 1.25)], p, r.uniform(.25, .75), r.uniform(0, 360)), [d, b, l, g][int(r.integers(4))])
    return finish(c, seed)


@pat("cotton", erdl_brown=dict(colors=("#9a8f62", "#56613c", "#63462f", "#1f211c")), woodland=dict(size=100, colors=("#8f8d64", "#48573a", "#5c4433", "#22231f")), leaf_turkish=dict(size=84, colors=("#a09a70", "#47593a", "#6a4a35", "#24241f"), seed=12))
def erdl(colors=None, size=60, seed=5):
    """US jungle cloth of 1948 (Vietnam): interlocking leaf patches in light green, dark green and brown with black branches. woodland is the same drawing enlarged"""
    g, a, b, k = cols(colors, "#858d58", "#4a5a37", "#5f4631", "#1f211c")[:4]
    c = Canvas(size, size, 960 / size, g)
    q = size / 60
    c.lay(blots(c, (5, 4), seed, .46, 5, .52, 1.4 * q), a)
    c.lay(blots(c, (5, 4), seed + 21, .30, 5, .52, 1.4 * q), b)
    f, h = noise(c.H, c.W, (4, 5), seed + 40, 4, .5), noise(c.H, c.W, (6, 6), seed + 41, 3)
    n = np.abs(warp(f, noise(c.H, c.W, (14, 14), 4, 2) * 1.5 * q * c.kx, noise(c.H, c.W, (14, 14), 5, 2) * 1.5 * q * c.ky)) - .055 * (1 + 1.6 * h)
    c.lay(step(n, .012, -.004) * step(h, -.55, -.35), k)
    return finish(c, seed)


@pat("cotton", tigerstripe_gold=dict(colors=("#a3935c", "#5a6440", "#6b4c31", "#1d1e1b")), tigerstripe_sparse=dict(colors=("#878c60", "#50603f", "#5d4735", "#23241f"), seed=14), tigerstripe_thai=dict(colors=("#7f8a62", "#3f5a3c", "#5a4230", "#1d1e1b"), seed=15))
def tigerstripe(colors=None, size=58, seed=6):
    """Vietnam, 1960s: lying tapering stripes, black over brown and dark green on pale olive"""
    g, a, b, k = cols(colors, "#80845a", "#4a5a3a", "#5c4431", "#1d1e1b")[:4]
    c = Canvas(size, size, 16, g)
    r = np.random.default_rng(seed)
    c.fill(wisps(34, (14, 30), (2.2, 4.4), c, r, 0, 7, .12, .6), a)
    c.fill(wisps(28, (12, 26), (1.6, 3.6), c, r, 0, 7, .12, .6), b)
    c.fill(wisps(44, (12, 32), (1.0, 2.6), c, r, 0, 6, .14, .8, .35), k)
    return finish(c, seed)


@pat("cotton", amoeba_autumn=dict(colors=("#a8905e", "#5a3a22")), amoeba_scout=dict(colors=("#6d7446", "#2a2b22")))
def amoeba(colors=None, size=105, seed=8):
    """Soviet sniper and scout suits 1937-45: huge smooth dark amoebas on grass green"""
    g, a = cols(colors, "#767c4c", "#2f2c22")[:2]
    c = Canvas(size, size, 9, g)
    f = noise(c.H, c.W, (6, 5), seed, 1) + .35 * noise(c.H, c.W, (11, 10), seed + 5, 1)
    f = warp(f, noise(c.H, c.W, (8, 8), seed + 1, 1) * 6 * c.kx, noise(c.H, c.W, (8, 8), seed + 2, 1) * 6 * c.ky)
    c.lay(blots(c, (4, 4), seed, .40, f=f), a)
    return finish(c, seed)


@pat("cotton", klmk=dict(), berezka_yellow=dict(colors=("#5a6a44", "#c0ad62")))
def berezka(colors=None, size=60, seed=9):
    """Soviet "silver leaf" overall KLMK: pale leafy patches with stepped edges, like sun through birches"""
    g, l = cols(colors, "#656f4b", "#b5ae7e")[:2]
    n = 100
    c = Canvas(size, size, n * 9 / size, g)
    s = size / n
    q = noise(c.H, c.W, (12, 13), seed, 3, .62) - .8 * blur(noise(c.H, c.W, (12, 13), seed, 1), c.H / 14)
    m = blots(c, (7, 8), seed, .34, 4, .62, .5, s, f=q)
    e = blots(c, (30, 30), seed + 3, .16, 2, .5, 0, s)
    f = blots(c, (22, 26), seed + 5, .13, 2, .5, 0, s)
    c.lay(np.clip(m * (1 - e) + f * (1 - m) * blots(c, (6, 6), seed + 6, .45, 2, .5, 0, s), 0, 1), l)
    return finish(c, seed)


@pat("cotton", ttsko_desert=dict(colors=("#c2ab7c", "#8d9068", "#8a6848")))
def ttsko(colors=None, size=54, seed=10):
    """Soviet three-colour uniform cloth of the 1980s (Butan): ragged blue-green and brown drops on pale green"""
    g, a, b = cols(colors, "#a3a67c", "#5b6f58", "#6a4d3c")[:3]
    n = 180
    c = Canvas(size, size, n * 6 / size, g)
    s = size / n
    x = blots(c, (9, 7), seed, .36, 5, .72, .6, s)
    y = blots(c, (9, 7), seed + 7, .27, 5, .72, .6, s)
    c.lay(x, a), c.lay(y, b)
    return finish(c, seed)


@pat("canvas", splinter_smock=dict(base="cotton"), splinter_luft=dict(colors=("#8d927c", "#4c5f55", "#5d5142", "#3b4a42"), size=52, base="cotton"), zeltbahn_light=dict(colors=("#b3a57c", "#5f6b45", "#7a5636", "#4d5a3c")))
def splinter(colors=None, size=84, seed=11, rain=True):
    """German Splittermuster 31: hard-edged splinters of green and brown on field-grey tan, with short green rain lines"""
    g, a, b, k = cols(colors, "#a09678", "#50614a", "#6b4a34", "#46563f")[:4]
    c = Canvas(size, size, 1100 / size, g)
    r = np.random.default_rng(seed)

    def chips(n, R):
        out = []
        for p in spread_places(c, n, r):
            m = int(r.integers(4, 7))
            t = np.sort(r.uniform(0, 2 * np.pi, m) * .35 + np.arange(m) * 2 * np.pi / m * .9)
            q = np.stack([np.cos(t) * r.uniform(.5, 1.5, m), np.sin(t) * r.uniform(.45, 1.1, m)], 1) * r.uniform(*R)
            out.append(ccw(turn2(q, r.uniform(0, 360)) + p))
        return out
    c.fill(chips(26, (7, 14)), a), c.fill(chips(20, (6, 13)), b), c.fill(chips(9, (4, 8)), g), c.fill(chips(8, (4, 8)), a)
    if rain:
        L = [np.array([p, p + np.array([r.normal(0, .02), 1]) * r.uniform(2.0, 5.0)]) for p in spread_places(c, 330, r)]
        c.fill([q for l in L for q in thick(l, .13, cap="flat")], k, a=.9)
    return finish(c, seed)


@pat("cotton")
def flecktarn(colors=None, size=48, seed=12):
    """German spots since 1976: small dots of five colours that gather in clouds"""
    g, a, d, b, k = cols(colors, "#8f9168", "#5c6f45", "#3d4b34", "#6a4435", "#22241f")[:5]
    c = Canvas(size, size, 20, g)
    r = np.random.default_rng(seed)
    for k_, n, sh, i in ((a, 3000, .42, 0), (b, 1700, .22, 1), (d, 1900, .26, 2), (k, 800, .10, 3)):
        f = noise(200, 200, (10, 10), seed + i * 7, 2)
        t = np.quantile(f, 1 - sh)
        p = r.random((n * 4, 2))
        v = f[(p[:, 1] * 200).astype(int), (p[:, 0] * 200).astype(int)] - t
        on = r.random(len(p)) < 1 / (1 + np.exp(-v * 11))
        p, v = p[on][:n], v[on][:n]
        c.dots(p * size, np.clip(.20 + .36 * np.clip(v + .2, 0, 1) + r.normal(0, .07, len(p)), .13, .62), k_)
    return finish(c, seed)


def leaf_outline(r, lobes=3):
    """lobed leaf, about 1 high"""
    side = [(.06, -.42)]
    for i in range(lobes):
        y = -.30 + i * .62 / lobes
        w = .40 * math.sin(math.pi * (i + .8) / (lobes + .9)) * r.uniform(.85, 1.15)
        side += [(w * .55, y - .02), (w, y + .10), (w * .92, y + .17), (w * .38, y + .15)]
    pts = [(0, -.5, 1)] + side + [(0, .5, 1)] + [(-x * r.uniform(.85, 1.15), y) for x, y in side[::-1]]
    return curve(pts, 4)


@pat("cotton", leaf_iranian=dict(colors=("#a39a6a", "#5d6b40", "#6f4d30", "#3a4630")), leaf_afghan=dict(colors=("#8f9a5a", "#4a6238", "#7a5634", "#2f3a26"), seed=16), leaf_khaki=dict(colors=("#b3a478", "#7a7a4c", "#7d5a3a", "#54603c"), seed=17), mitchell=dict(colors=("#8f8c60", "#5c6a42", "#6b5236", "#b0a677"), base="canvas", seed=18, scale=.8))
def leafcamo(colors=None, size=56, seed=13, scale=1.0, n=62):
    """printed leaves thrown over each other: Iranian, Afghan and other Asian patterns; mitchell: the American helmet cover"""
    g, a, b, d = cols(colors, "#9c986a", "#57683f", "#6b4b31", "#36422c")[:4]
    c = Canvas(size, size, 17, g)
    r = np.random.default_rng(seed)
    c.lay(blots(c, (5, 5), seed, .30, 3), blend(g, a, .45))
    for i, p in enumerate(spread_places(c, int(n / scale ** 2), r)):
        k = [a, b, d, a, b][i % 5]
        s, t = r.uniform(7, 13) * scale, r.uniform(0, 360)
        q = place([leaf_outline(r, int(r.integers(2, 4)))], p, s, t)
        c.fill(q, k)
        c.fill(place(thick([(0, -.62), (0, .30)], [.035, .012]), p, s, t), k)
        if i % 3 == 0:
            c.fill(place(thick([(0, -.45), (0, .36)], [.03, .008]) + thick([(0, -.1), (.2, .12)], .012) + thick([(0, -.1), (-.2, .12)], .012), p, s, t), shade(g, 1.02))
    return finish(c, seed)


@pat("cotton", dpm_desert=dict(colors=("#c9b182", "#a08458", "#a08458", "#8a6d45"), seed=20), sa_police=dict(colors=("#a89c70", "#56683f", "#7a5a3a", "#2b2d25"), seed=21))
def dpm(colors=None, size=66, seed=14):
    """British disruptive pattern of 1968: swirling brown and green on sand, dotted rims, black twigs"""
    g, a, b, k = cols(colors, "#ab9d6e", "#5a6a41", "#5f422c", "#22221d")[:4]
    c = Canvas(size, size, 15, g)
    r = np.random.default_rng(seed)
    for k_, sh, i in ((a, .40, 0), (b, .27, 1)):
        f = noise(c.H, c.W, (6, 4.4), seed + 11 * i, 2, .5)
        f = warp(f, noise(c.H, c.W, (6, 6), seed + 60 + i, 2) * 2.6 * c.kx, noise(c.H, c.W, (6, 6), seed + 61 + i, 2) * 2.6 * c.ky)
        t = float(np.quantile(f[::3, ::3], 1 - sh))
        c.lay(blots(c, (4, 4), 0, sh, f=f), k_)
        p = r.random((26000, 2)) * (c.W, c.H)
        v = f[p[:, 1].astype(int), p[:, 0].astype(int)] - t
        m = (v < 0) & (v > -.16) & (r.random(len(p)) < .16)
        c.dots(p[m] / (c.kx, c.ky), .12 + .20 * (1 + v[m] / .16), k_)
    c.fill(wisps(24, (7, 17), (.5, 1.6), c, r, 20, 40, .22, 1.0, .5), k)
    return finish(c, seed)


@pat("cotton")
def chocolate_chip(colors=None, size=70, seed=15):
    """six-colour desert cloth: sand, two browns and black pebbles with a pale shadow"""
    g, l, a, b, k, w = cols(colors, "#c7aa80", "#d9c5a0", "#a3825a", "#77573c", "#26221e", "#e4dac6")[:6]
    c = Canvas(size, size, 14, g)
    r = np.random.default_rng(seed)
    c.lay(blots(c, (4, 3), seed, .30, 3, .5, 1), l), c.lay(blots(c, (5, 3), seed + 5, .26, 3, .5, 1), a), c.lay(blots(c, (5, 3), seed + 9, .13, 3, .5, 1), b)
    for p in spread_places(c, 34, r):
        s, t = r.uniform(.7, 1.6), r.uniform(-25, 25)
        q = blob(1, 7, .22, r, 1.4)
        c.fill(place([q], p + (.35, -.35), s, t), w), c.fill(place([q], p, s, t), k)
    return finish(c, seed)


@pat("cotton", snow=dict(), snow_brown=dict(colors=("#dcdcd6", "#7a6a58", "#a8a294")))
def snowcamo(colors=None, size=70, seed=16):
    """white winter over-suit with sparse twigs and shadows"""
    g, a, b = cols(colors, "#dfe1e0", "#7d8678", "#b3bab8")[:3]
    c = Canvas(size, size, 12, g)
    r = np.random.default_rng(seed)
    c.lay(blots(c, (5, 4), seed, .22, 4, .55, 1) * .8, b)
    c.fill(wisps(30, (6, 18), (.4, 1.6), c, r, 60, 45, .2, 1.0, .5), a, a=.9)
    return finish(c, seed)


@pat("cotton", brigade_mimetico=dict())
def mimetico(colors=None, size=80, seed=17):
    """Italian telo mimetico of 1929: large torn patches of green and brown on ochre"""
    g, a, b = cols(colors, "#b39a62", "#5a6b48", "#74492e")[:3]
    c = Canvas(size, size, 12, g)
    c.lay(blots(c, (4, 4), seed, .40, 4, .48, 2), a), c.lay(blots(c, (4, 4), seed + 8, .30, 4, .48, 2), b)
    return finish(c, seed)
