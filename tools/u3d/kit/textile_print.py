"""Printed, dyed, brocaded, embroidered and stitched cloth of Africa, Asia and the Pacific. One repeat per painter as a Canvas (cm); see textile_weave.py."""
from .textile_canvas import *
from .textile_weave import pat, cols, spun, ribs, tiled, woven_bands, PAT as _W, ALIAS as _A
from . import textile_weave as tw
PAT, ALIAS = {}, {}


def pat(base="cotton", **alias):
    def deco(f):
        k = f.__name__.rstrip("_")
        PAT[k] = (f, base)
        for a, o in alias.items():
            ALIAS[a] = (k, o)
        return f
    return deco


def cloth_grain(c, amp=.05, seed=0, k=2):
    """light unevenness of threads both ways, on any painted sheet"""
    c.img = np.clip(c.img * threads(c.W, amp, seed, 2)[None, :, None] * threads(c.H, amp, seed + 1, 2)[:, None, None], 0, 1)
    return c


def bleed(c, k=1.2, amp=1.5, seed=0):
    """dye that creeps along the threads: soft, slightly ragged borders"""
    n = noise(c.H, c.W, (c.H // 4, c.W // 4), seed)
    m = noise(c.H, c.W, (c.H // 4, c.W // 4), seed + 1)
    c.img = blur(warp(c.img, n * amp * 2, m * amp * 2), k)
    return c


def crackle(c, color, amount=.35, cells=7, seed=0):
    """fine broken veins of cracked wax"""
    a = np.abs(noise(c.H, c.W, (cells * c.h / 10, cells * c.w / 10), seed, 3, .6))
    m = step(a, .035, .0) * step(noise(c.H, c.W, (5, 5), seed + 1), -.1, .35) * amount
    return c.lay(m, color)


# ================================================================ Africa
KD = dict(R="#a3251f", G="#1f5a38", Y="#d9a21f", K="#17171b", B="#22408a", W="#e2dccb", O="#c8641c", P="#5a2450", M="#7a1a24")


def kente_design(k, w, h, c):
    """weft-faced figure no. k of w x h stitches; c = colours"""
    x, y = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    u, v, n = np.abs(x), np.abs(y), len(c)
    q = [lambda: (u // 2 + v // 2) // 2 % n, lambda: np.where((u // 2 - v // 2) % 8 < 4, 0, 1) + 2 * ((u // 2 + v // 2) % 8 < 2) % n, lambda: ((np.abs((y // 2 + 40) % 8 - 4) * 2 + x // 2 + 60) // 3) % n,
         lambda: ((x // 4 + y // 3) % 2 + (2 if n > 2 else 0) * ((x // 4 - y // 3) % 4 == 0)) % n, lambda: np.where(u * h < v * w, 0, 1) + (np.where((u // 2 + v // 2) % 5 == 0, 1, 0) if n > 2 else 0), lambda: (np.maximum(u // 3, v // 3)) % n,
         lambda: np.where((x + y * .999 + 80) // 5 % 2 < 1, 0, 1) + np.where(v < 2, 1, 0), lambda: ((v // 2) + (u < w * .18) * 2) % n][k % 8]()
    return np.array(c, F4)[np.asarray(q, int) % n]


@pat("silk", kente_gold=dict(kind="gold"), kente_red=dict(kind="oyokoman"), kente_blue=dict(kind="blue"), kente_old=dict(kind="cotton", base="cotton"), kente_full=dict(kind="adwinasa"), kente_green=dict(kind="green"))
def kente(kind="oyokoman", colors=None, strips=6, strip=9.0, seed=0, size=None):
    """Asante strips sewn edge to edge: striped plain parts and dense figures change places from strip to strip.
    kind: oyokoman (red, green, gold), gold, blue, green, adwinasa (figures everywhere), cotton (old blue and white)"""
    S = dict(oyokoman=("RRRRRGGYYGGRRRRR", "YRGK YGRW RYKG", "R"), gold=("YYYYYYGYYRYYGYYYYYY", "RYGK KYRG GYRW", "Y"), blue=("BBBBBYBBWBBYBBBBB", "YBRW GYBK WBYR", "B"), green=("GGGGGYGGRRGGYGGGGG", "YGRK RYGW KYGR", "G"),
             adwinasa=("YYRRGGYYKKYYGGRRYY", "RYGK YRGW KYRG GYKR WRYB", "Y"), cotton=("IIIWIIIIWWIIIIWIII", "WI IW WI", "I"))[kind]
    pal = {**KD, "I": "#25305c"}
    if colors:
        pal.update(colors if isinstance(colors, dict) else dict(zip(dict.fromkeys(S[0]), colors)))
    C_ = {k: rgb(v) for k, v in pal.items()}
    n, L = 36, 64                                               # stitches across a strip, along one round of plain + figure
    r = np.random.default_rng(seed + 5)
    out = []
    for i in range(strips):
        wa = np.array([C_[c] for c in S[0]], F4)
        plain = np.repeat(wa[(np.arange(n) * len(wa) // n)][None], L, 0)
        for j in (4, 5, 26, 27):                                # thin weft lines in the plain part
            plain[j] = C_[S[2]] if S[2] != "Y" else C_["R" if kind != "cotton" else "W"]
        fig = np.zeros((32, n, 3), F4)
        sets = S[1].split()
        s = [C_[c] for c in sets[(i * 2 + int(r.integers(9))) % len(sets)]]
        for a, b, c in ((0, 3, 0), (3, 5, 1), (5, 7, 2), (25, 27, 2), (27, 29, 1), (29, 32, 0)):
            fig[a:b] = s[c % len(s)]
        fig[7:25] = kente_design(int(r.integers(8)), n, 18, s if len(s) < 3 else s[:3])
        two = [plain[:32], fig]
        if kind == "adwinasa":
            f2 = fig.copy()
            s2 = [C_[c] for c in sets[int(r.integers(len(sets)))]]
            f2[7:25] = kente_design(int(r.integers(8)), n, 18, s2[:3])
            for a, b, c in ((0, 3, 1), (3, 5, 0), (5, 7, 3), (25, 27, 3), (27, 29, 0), (29, 32, 1)):
                f2[a:b] = s2[c % len(s2)]
            two = [f2, fig]
        x = np.concatenate(two if i % 2 else two[::-1])
        x[:, 0] = x[:, 0] * .55                                 # seam
        x[:, -1] = x[:, -1] * .8
        out.append(x)
    x = np.concatenate(out, 1)
    x = np.repeat(np.repeat(x, 5, 0), 5, 1)
    x = spun(spun(x, 5, False, .05, seed), 5, True, .025, seed)
    hi = ribs(*x.shape[:2], 5) * .5
    hi[:, ::n * 5] = 0
    return Canvas.of(x, strip * strips, hi=blur(hi, 1))


@pat("cotton", fugu_blue=dict(), fugu_white=dict(colors=("#d9d2bf", "#28345c", "#8d98ac")), fugu_red=dict(colors=("#7a2226", "#17181d", "#d9d2bf")), country_cloth=dict(colors=("#d6c9a6", "#5a3a22", "#2b3350")))
def fugu(colors=None, strip=9.5, seed=2):
    """narrow striped strips sewn together: smocks of the Dagomba and Mamprusi, and every West African country cloth"""
    c = cols(colors, "#232e58", "#ddd5c1", "#6d86ad")
    r = np.random.default_rng(seed)
    B = []
    for i in range(3):
        t = []
        while sum(t[j][0] for j in range(len(t))) < 32:
            t += [(int(r.choice([3, 5, 7])), c[0]), (int(r.choice([1, 1, 2, 3])), c[1 if r.random() < .65 else 2])]
        t += [(1, shade(c[0], .5))]
        B += t
    f = woven_bands(B, strip / 34, 6, seed, .5, .09)
    return f


@pat("cotton", tilet_green=dict(colors=("#1f5a38", "#d6a32c", "#a3251f", "#e6e0d2")), tilet_gold=dict(colors=("#c8962c", "#7a1f22", "#1f5a38", "#e6e0d2")), tilet_black=dict(colors=("#1b1b1f", "#d6a32c", "#a3251f", "#e6e0d2")), tilet_blue=dict(colors=("#274a8c", "#d6a32c", "#a3251f", "#e6e0d2")))
def tilet(colors=None, height=9.0, cross=True):
    """Ethiopian border (tibeb): bands of small rhombs and crosses between lines, on white cotton. For T.border(); one repeat is height cm high"""
    a, b, d, g = cols(colors, "#a3251f", "#d6a32c", "#1f5a38", "#e6e0d2")[:4]
    k = tw.stitch("rhomb", (a, b))
    m = tw.stitch("stepcross", (g, a)) if cross else k
    n = 90
    row = lambda h, c: np.zeros((h, n, 3), F4) + c
    z = lambda x: tiled(x, x.shape[0], n)
    y = np.arange(4)[:, None] + np.zeros(n)
    tooth = np.where(((np.arange(n)[None] % 6 - 3).__abs__() > y)[..., None], g, a).astype(F4)
    x = np.concatenate([row(3, g), row(2, b), row(2, d), row(1, b), row(2, a), z(k), row(2, a), row(1, b), row(3, d), row(1, b), row(2, g), z(m), row(2, g), row(1, a), tooth, row(4, g)])
    x = np.repeat(np.repeat(x, 6, 0), 6, 1)
    s = height / x.shape[0]
    f = np.abs(x - g).sum(2) > .15
    return Canvas.of(spun(spun(x, 3, False, .05, 1), 6, True, .03, 2), x.shape[1] * s, height, hi=blur(f.astype(F4), 1) * (.5 + .5 * ribs(*x.shape[:2], 3)))


@pat("cotton")
def shamma(colors=None, size=30, seed=0):
    """thin white hand-spun cotton of Ethiopia with slubs"""
    a = cols(colors, "#e4dfd2")[0]
    n = 300
    x = np.zeros((n * 2, n * 2, 3), F4) + a
    x = spun(spun(x, 2, True, .05, seed), 2, False, .07, seed + 1)
    c = Canvas.of(x, size)
    r = np.random.default_rng(seed)
    for i in range(90):
        p, l = r.uniform(0, size, 2), r.uniform(.6, 3)
        q = (0, l) if i % 2 else (l, 0)
        c.line([p, p + q], r.uniform(.04, .10), shade(a, r.choice([1.08, .90])), a=.6, hi=.8)
    return c


BOGO = 0


@pat("cotton", mudcloth_red=dict(colors=("#4a2118", "#d9cba8")), mudcloth_white=dict(colors=("#d6caa9", "#2b1c14")))
def mudcloth(colors=None, size=48, seed=1):
    """bogolan of the Bamana: hand-drawn white signs on mud-black strips"""
    g, w = cols(colors, "#221812", "#d3c6a4")[:2]
    c = Canvas(size, size, 14, g)
    r = np.random.default_rng(seed)
    j = lambda a=.12: r.normal(0, a)
    L = lambda P, t=.55: c.line([(x + j(), y + j()) for x, y in P], t * r.uniform(.8, 1.15), w)
    n = 4
    s = size / n
    for i in range(n):
        x0 = i * s
        L([(x0, -1), (x0, size * .3), (x0, size * .7), (x0, size + 1)], .35)
        y = 0
        k = i
        while y < size - .1:
            h = size / 4
            k += 1
            xm, ym = x0 + s / 2, y + h / 2
            t = (k * 3 + i) % 7
            if t == 0:                                          # zigzags
                for q in np.arange(1.2, h, 2.4):
                    L([(x0 + 1 + m * (s - 2) / 6, y + q + (1.3 if m % 2 else -.0)) for m in range(7)])
            elif t == 1:                                        # crosses in squares
                for a in range(2):
                    for b in range(2):
                        p, q = x0 + s * (.28 + .46 * a), y + h * (.26 + .46 * b)
                        L([(p - 1.6, q), (p + 1.6, q)], .7), L([(p, q - 1.6), (p, q + 1.6)], .7)
                        for e in (-1, 1):
                            for d in (-1, 1):
                                c.dots([(p + e * 1.3, q + d * 1.3)], .28, w)
            elif t == 2:                                        # rhombs one in another
                for e in (.95, .66, .36):
                    L([(xm - s * .45 * e, ym), (xm, ym + h * .47 * e), (xm + s * .45 * e, ym), (xm, ym - h * .47 * e), (xm - s * .45 * e, ym)], .6)
                c.dots([(xm, ym)], .5, w)
            elif t == 3:                                        # lying lines with dots
                for q in np.arange(1.0, h, 2.0):
                    L([(x0 + .8, y + q), (xm, y + q), (x0 + s - .8, y + q)], .5)
                c.dots([(x0 + 1.4 + a * 1.8, y + 2.0 + b * 4) for a in range(int(s / 1.9)) for b in range(int(h / 4))], .30, w)
            elif t == 4:                                        # combs
                L([(x0 + 1, ym), (x0 + s - 1, ym)], .7)
                for a in np.arange(1.4, s - .8, 1.25):
                    L([(x0 + a, ym), (x0 + a, ym + h * .32)], .42), L([(x0 + a + .6, ym), (x0 + a + .6, ym - h * .32)], .42)
            elif t == 5:                                        # rings
                for a in range(2):
                    for b in range(2):
                        p, q = x0 + s * (.27 + .46 * a), y + h * (.27 + .46 * b)
                        L(circle((p, q), 2.0, 12).tolist() + [circle((p, q), 2.0, 12)[0].tolist()], .5)
                        c.dots([(p, q)], .7, w)
            else:                                               # hatching both ways
                for a in np.arange(-h * .2, s, 2.2):
                    L([(x0 + max(a, .6), y + .8 + max(.6 - a, 0)), (x0 + min(a + h * .8, s - .6), y + .8 + min(h * .8, s - .6 - a))], .42)
            y += h
            L([(x0 + .2, y), (xm, y), (x0 + s - .2, y)], .45)
    c.img = blur(c.img, 1)
    c.lay(step(noise(c.H, c.W, (60, 60), 3, 2), -.1, .8) * .35, g)
    return cloth_grain(c, .07, seed)


@pat("velvet", kuba_dark=dict(colors=("#2a1c15", "#b58a4e")), kuba_red=dict(colors=("#7a2a20", "#c79a5a")))
def kuba(colors=None, size=42, seed=0):
    """raffia velvet of the Congo (Kuba, Kasai): interlaced angular bands in cut pile"""
    g, d = cols(colors, "#b98d50", "#33211a")[:2]
    n = 96                                                      # cells
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    p, q = (x + y) % 48, (x - y) % 48
    a, b = np.abs(p - 24), np.abs(q - 24)
    w = 5
    A, B = (a // w), (b // w)
    over = ((x + y) // 48 + (x - y) // 48) % 2 == 0            # which band lies on top
    l1, l2 = np.abs(p % 16 - 8), np.abs(q % 16 - 8)
    e1, e2 = l1 < 3.5, l2 < 3.5
    m = np.where(((p // 16) + (q // 16)) % 2 == 0, np.where(e1, 1, np.where(e2, 2, 0)), np.where(e2, 2, np.where(e1, 1, 0)))
    line1 = (l1 < 3.5) & (l1 > 1.4)
    line2 = (l2 < 3.5) & (l2 > 1.4)
    on = np.where(m == 1, line1, np.where(m == 2, line2, False))
    knot = (m == 0) & ((np.maximum(l1, l2) > 5) & (np.maximum(l1, l2) < 7))
    f = (on | knot).astype(F4)
    im = np.where(f[..., None] > .5, d, g)
    k = 8
    im = np.repeat(np.repeat(im, k, 0), k, 1)
    hi = blur(np.repeat(np.repeat(f, k, 0), k, 1), 2)
    im = im * (1 + .16 * noise(n * k, n * k, (300, 300), seed)[..., None] + .10 * noise(n * k, n * k, (9, 9), seed + 1)[..., None])
    return Canvas.of(np.clip(im, 0, 1), size, hi=hi)


@pat("linen", kongo_black=dict(colors=("#2a211b", "#c2a878")))
def kongo(colors=None, size=20):
    """fine raffia of the kingdom of Kongo: endless knots in relief between rows of rhombs"""
    g, d = cols(colors, "#c2a468", "#7d5a30")[:2]
    c = Canvas(size, size, 24, g)
    s = size / 2
    for i in range(2):
        for j in range(2):
            o = np.array([(i + .5) * s, (j + .5) * s])
            for r_ in (.44, .33):
                for t in (0, 90):
                    q = turn2(np.array([[-s * r_, -s * .12], [-s * .12, -s * r_], [s * r_, s * .12], [s * .12, s * r_]]), t) + o
                    c.line(q, .55, d, True, hi=1)
            c.fill(diamond(o, s * .16), d, hi=1)
    e = [(x * s, y * s) for x in range(2) for y in range(2)]
    for p in e:
        for k in (.34, .22, .10):
            c.line(diamond(p, s * k * 1.2), .4, d, True, hi=1)
    x, y = c.xy()
    c.img *= (.93 + .07 * np.sign(np.sin((x + y) * 14)))[..., None]
    return cloth_grain(c, .06, 1)


# adinkra signs, about 1 cm high round the origin
def adinkra_sign(k):
    T = thick
    if k == "gye_nyame":
        a = curve([(-.10, .48), (.10, .44), (.16, .30), (.30, .28), (.30, .12), (.42, .06), (.36, -.10), (.44, -.24), (.26, -.30), (.16, -.46), (-.06, -.42), (-.10, -.30), (.10, -.28), (.16, -.14), (.02, -.04), (-.12, .02), (-.16, .14), (-.02, .26), (-.12, .34)], 8)
        b = curve([(-.18, .40), (-.34, .34), (-.30, .20), (-.44, .10), (-.36, -.04), (-.42, -.20), (-.26, -.24), (-.20, -.38), (-.14, -.22), (-.26, -.10), (-.24, .06), (-.30, .16), (-.20, .26)], 8)
        return [ccw(a), ccw(b)]
    if k == "adinkrahene":
        return ring((0, 0), .48, .40) + ring((0, 0), .31, .23) + [circle((0, 0), .14)]
    if k == "sankofa":
        h = T(curve([(0, -.42), (-.40, .02), (-.36, .34), (-.12, .36), (-.06, .14), (-.20, .10)], 9, False), .11) + T(curve([(0, -.42), (.40, .02), (.36, .34), (.12, .36), (.06, .14), (.20, .10)], 9, False), .11)
        return h + T(curve([(-.20, -.34), (0, -.46), (.20, -.34)], 8, False), .09)
    if k == "dwennimmen":
        q = T(spiral((.22, .22), .22, 1.25, 215, .15), .10)
        return four(q) + [rect(-.07, -.42, .07, .42), rect(-.30, -.05, .30, .05)]
    if k == "akoma":
        return [ccw(curve([(0, -.46, 1), (-.42, .02), (-.36, .36), (-.12, .40), (0, .20, 1), (.12, .40), (.36, .36), (.42, .02)], 8))]
    if k == "aya":
        out = T([(0, -.48), (0, .46)], .07)
        for y in np.linspace(-.34, .34, 6):
            out += both(T([(0, y - .06), (.30 - abs(y) * .2, y + .06)], .06) + [circle((.32 - abs(y) * .2, y + .09), .055)])
        return out
    if k == "akofena":
        a = T([(-.34, -.36), (.26, .34)], .09) + T([(-.38, -.14), (-.14, -.36)], .07) + [circle((-.42, -.44), .07), ccw(curve([(.18, .26), (.44, .30), (.40, .48), (.24, .42)], 6))]
        return a + place(a, flip=True)
    if k == "nyame_dua":
        q = [ccw(curve([(0, 0, 1), (.13, .16), (.20, .40), (0, .48), (-.20, .40), (-.13, .16)], 8))]
        return rosette(q, 4) + [circle((0, 0), .1)]
    if k == "moon_star":
        return [ccw(curve([(-.44, .16), (-.30, -.30), (0, -.46), (.30, -.30), (.44, .16), (.26, -.08), (0, -.20), (-.26, -.08)], 9)), star(6, .22, .11, (0, .20))]
    if k == "nkyinkyim":
        return T([(-.36, -.40), (-.12, -.40), (-.12, -.14), (.12, -.14), (.12, .14), (-.12, .14), (-.12, .40), (.36, .40)], .12, cap="square")
    if k == "eban":
        return T(rect(-.42, -.42, .42, .42), .07, True) + T([(0, -.42), (0, .42)], .07) + T([(-.42, 0), (.42, 0)], .07) + four(T(rect(.12, .12, .32, .32), .05, True))
    r = [ccw(curve([(.03, .05), (.14, .40), (.36, .36), (.40, .14)], 7))]
    return rosette(r, 4) + [circle((0, 0), .09)]


ADINKRA = ("gye_nyame", "adinkrahene", "sankofa", "dwennimmen", "akoma", "aya", "akofena", "nyame_dua", "moon_star", "nkyinkyim", "eban", "flower")


@pat("cotton", adinkra_red=dict(colors=("#7d2a1e", "#17130f")), adinkra_white=dict(colors=("#ddd5c3", "#1d1713")), adinkra_dark=dict(colors=("#3a1f18", "#0f0c0a")))
def adinkra(colors=None, size=40, signs=("adinkrahene", "gye_nyame", "dwennimmen", "sankofa", "moon_star", "aya", "akofena", "nyame_dua")):
    """cloth of mourning, stamped with signs in black bark dye: fields of four by five, divided by combed lines"""
    g, d = cols(colors, "#a5502e", "#1a1310")[:2]
    c = Canvas(size, size, 22, g)
    r = np.random.default_rng(3)
    n = 4
    s = size / n
    w = noise(c.H, c.W, (120, 120), 2, 2)
    for i in range(n):
        for j in range(n):
            q = adinkra_sign(signs[(i * 2 + j * 3 + (j > 1)) % len(signs)])
            for a in range(3):
                for b in range(3):
                    p = ((i + .22 + a * .28) * s + r.normal(0, .06), (j + .22 + b * .28) * s + r.normal(0, .06))
                    c.fill(place(q, p, s * .25, r.normal(0, 3)), d, a=r.uniform(.72, .98))
    for i in range(n):                                          # the comb draws four lines at once
        for k in (-.45, -.15, .15, .45):
            for up in (0, 1):
                t = np.linspace(0, size, 30)
                y = i * s + k + .07 * np.sin(t * 2 * np.pi / size * 3 + i)
                c.line(np.stack([y, t] if up else [t, y], 1), .13, d, a=.85)
    c.lay(step(w, .1, .9) * .5, g)
    return cloth_grain(c, .05, 2)


@pat("cotton", kanga_blue=dict(colors=("#24407c", "#e6dfcf", "#17181d", "#d6a32c")))
def kanga(colors=None, size=36):
    """Swahili printed cotton: a field of cashew figures and dots"""
    a, w, k, y = cols(colors, "#a3251f", "#e6dfcf", "#17181d", "#d6a32c")[:4]
    c = Canvas(size, size, 16, a)
    b = curve([(0, -.5), (.34, -.30), (.36, .06), (.10, .34), (-.12, .50), (-.30, .40), (-.16, .32), (-.20, .10), (-.34, -.16), (-.26, -.42)], 8)
    for i in range(3):
        for j in range(3):
            o = ((i + .5 * (j % 2)) * size / 3, j * size / 3)
            t = 0 if (i + j) % 2 else 180
            c.fill(place(b, o, 9.4, t), k), c.fill(place(b, o, 8.0, t), w), c.fill(place(b, o, 5.6, t), y if j % 2 else a), c.fill(place(b, o, 2.6, t), k)
            c.dots([(o[0] + math.cos(q) * 6.2, o[1] + math.sin(q) * 6.2) for q in np.arange(0, 6.28, .449)], .42, w)
    return cloth_grain(c, .03)


@pat("cotton", adire_stripes=dict(kind="lines"))
def adire(colors=None, size=36, kind="rings", seed=0):
    """Yoruba and Hausa indigo, tied before dyeing: pale rings with soft rays, or lines"""
    g, w = cols(colors, "#1d2850", "#b9c4d2")[:2]
    c = Canvas(size, size, 14, g)
    x, y = c.xy()
    r = np.random.default_rng(seed)
    n = noise(c.H, c.W, (40, 40), seed, 2)
    m = np.zeros((c.H, c.W), F4)
    if kind == "lines":
        for k in range(6):
            d = np.abs((x - (k + .5) * size / 6 + .5 * n + size / 2) % size - size / 2)
            m = np.maximum(m, step(d, .55, .1) * (.5 + .5 * np.sin(y * 5 + n * 5)))
    else:
        for i in range(3):
            for j in range(3):
                ox, oy = (i + .5 * (j % 2)) * size / 3, j * size / 3
                dx, dy = (x - ox + size / 2) % size - size / 2, (y - oy + size / 2) % size - size / 2
                d, a = np.hypot(dx, dy) + n * .35, np.arctan2(dy, dx)
                for q in (1.0, 2.5, 4.1):
                    m = np.maximum(m, step(np.abs(d - q), .5, .1) * (.55 + .45 * np.sin(a * (8 + q * 5) + n * 3)))
    c.lay(m * .9, w)
    c.lay(step(n, .0, 1) * .25, shade(g, 1.6))
    return cloth_grain(c, .05, seed)
