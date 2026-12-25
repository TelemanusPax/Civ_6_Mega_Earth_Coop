"""Woven cloth, thread by thread or stitch by stitch: tartans, stripes, checks, blankets, ponchos, kente, borders, beadwork, quillwork.
Every painter gives one repeat as a Canvas (cm). Registered in PAT: name -> (painter, ground cloth); ALIAS: name -> (painter's name, options). Used through textile.cloth()."""
import re
from .textile_canvas import *
PAT, ALIAS = {}, {}


def pat(base="cotton", **alias):
    """registers a painter; alias: other names with fixed options"""
    def deco(f):
        k = f.__name__.rstrip("_")
        PAT[k] = (f, base)
        for a, o in alias.items():
            ALIAS[a] = (k, o)
        return f
    return deco


def cols(given, *default):
    """the painter's colours: what was given (None = keep the default), then the defaults"""
    g = [given] if isinstance(given, str) else list(given if given is not None else [])
    return [rgb(g[i]) if i < len(g) and g[i] is not None else rgb(x) for i, x in enumerate(default)] + [rgb(x) for x in g[len(default):]]


# ---------------------------------------------------------------- threads
THREAD = dict(K="#17181d", B="#24335c", G="#22452f", R="#a52a2a", Y="#d3a93e", W="#dad6cb", A="#6b95b5", N="#7c7b7f", T="#5e3f29", P="#4c2c55", O="#c06a2e", E="#e2d5b3", L="#8c9150", D="#741d22", I="#1e2643", S="#8c959c", C="#bd5566", M="#8d6a43")


def sett(text, colors=None):
    """thread count -> colours of the threads: "B/24 K4 B4 G/20" (slashes: mirrored at both ends) ; letters see THREAD, colors = {letter: colour} changes them"""
    pal = {**THREAD, **(colors or {})}
    q = [(t[0], int(re.sub(r"\D", "", t))) for t in text.split()]
    L = [c for c, n in q for _ in range(n)]
    if "/" in text:
        L += [c for c, n in q[-2:0:-1] for _ in range(n)]
    return np.array([rgb(pal[c]) for c in L], F4)


def spun(x, k, across=True, amp=.05, seed=0):
    """hand-spun look for a picture whose threads run upright (across=False: lying), k dots per thread: uneven yarn and dark gaps"""
    H, W = x.shape[:2]
    n = (W if across else H) // k
    r = threads(n, amp, seed)
    f = (np.arange(k) + .5) / k * 2 - 1
    g = np.repeat(r, k) * np.tile(1 - .24 * f * f, n)
    g = np.pad(g, (0, (W if across else H) - len(g)), "edge")
    g = g[None, :, None] if across else g[:, None, None]
    return np.clip(x * g, 0, 1).astype(F4)


def ribs(H, W, k, across=False):
    """relief of threads k dots thick"""
    n = W if across else H
    r = np.sqrt(np.clip(1 - ((np.arange(n) % k + .5) / k * 2 - 1) ** 2, 0, 1)).astype(F4)
    return np.broadcast_to(r[None] if across else r[:, None], (H, W)).copy()


TARTAN = dict(black_watch="B/22 K2 B2 K2 B2 K16 G16 K2 G16 K16 B16 K2 B/2", gordon="B/22 K2 B2 K2 B2 K16 G15 K1 Y3 K1 G15 K16 B16 K2 B/2", mackenzie="B/22 K2 B2 K2 B2 K16 G15 K2 W3 K2 G15 K16 B16 K1 R/4",
              cameron="B/16 R2 B4 R4 B20 K20 G20 R4 G4 R2 G14 Y/4", royal_stewart="R/52 B6 K8 Y2 K2 W2 K2 G12 R8 K2 R4 W/2", macdonald="G/14 R2 G4 R4 G20 K20 R2 B20 R4 B4 R2 B/14", rob_roy="R/24 K/24", campbell="B/22 K2 B2 K2 B2 K16 G16 K2 G16 K16 B16 K2 B/2",
              murray="B/22 K2 B2 K2 B2 K16 G16 R4 G16 K16 B16 R/4", fraser="R/36 B10 R4 G10 R20 W/3", macleod="Y/4 K10 B28 K14 G28 K3 R/4", shepherd="W/16 K/16", district="E/20 G6 E6 T10 R/2")


@pat("wool", **{k: dict(name=k) for k in TARTAN})
def tartan(name="black_watch", colors=None, size=None, k=3):
    """name (see TARTAN) or a thread count; colors = {letter: colour}. size: cm of the repeat"""
    t = sett(TARTAN.get(name, name), {**(dict(B="#3a4f86", G="#37633f") if name in ("campbell",) else {}), **(colors if isinstance(colors, dict) else {})})
    x, top = woven(t, t, "twill", k, .05)
    return Canvas.of(x, size or len(t) / 12.5, hi=ribs(*x.shape[:2], k) * .5)


@pat("cotton", pinstripe=dict(widths=(.12, 1.6), colors=("#c9c4b6", "#2b2e38")), telnyashka=dict(widths=(1.05, 1.05), colors=("#e4e2da", "#27355c"), k=1, base="knit"), telnyashka_vdv=dict(widths=(1.05, 1.05), colors=("#e4e2da", "#5b8cba"), base="knit"),
     mattress=dict(widths=(1.2, .3, .4, .3, 1.2, 2.2), colors=("#d9d2c0", "#3c4f78", "#d9d2c0", "#3c4f78", "#d9d2c0", "#3c4f78")), blanket_red=dict(widths=(17, 5, 2, 1.2, 2, 5), colors=("#8b8a86", "#9b2422", "#8b8a86", "#9b2422", "#8b8a86", "#9b2422"), base="wool"),
     kikoi=dict(widths=(16, 1.2, .5, 3, .5, 1.2), colors=("#e2dac6", "#a32a24", "#1d2433", "#c9952c", "#1d2433", "#a32a24")), landsknecht=dict(widths=(4.5, 4.5), colors=("#c9a13a", "#a02a26"), base="wool"))
def stripes(colors=("#d8d0bd", "#7a2a26"), widths=(2, 2), mirror=False, weft=None, kind="warp", k=3, per=12, seed=0, size=None):
    """upright stripes: widths in cm with their colours in turn; mirror: there and back; weft: colour of the crossing thread (default: the stripe's own); per = threads per cm. turn=90 gives lying stripes"""
    c = [rgb(x) for x in colors]
    q = [(c[i % len(c)], w) for i, w in enumerate(widths)]
    q = q + q[-2:0:-1] if mirror else q
    t = np.concatenate([np.repeat(a[None], max(1, int(round(w * per))), 0) for a, w in q]).astype(F4)
    n = max(24, len(t) // 4) // 12 * 12
    if weft is None:
        x = np.repeat(np.repeat(t[None], n * k, 0), k, 1)
        x = spun(spun(x, k, True, .05, seed), k, False, .025, seed + 1)
    else:
        x, _ = woven(t, np.repeat(rgb(weft)[None], n, 0), kind, k, .05, seed)
    return Canvas.of(x, size or len(t) / per, hi=ribs(*x.shape[:2], k, True) * .4)


@pat("cotton", gingham=dict(), buffalo=dict(colors=("#a32a28", "#17181d"), cell=7, base="wool"), checked_shirt=dict(colors=("#d8d2c2", "#7a2a2c"), cell=1.6, line="#2a3556"), shepherd_check=dict(colors=("#d9d3c4", "#26262a"), cell=.7, kind="twill", base="wool"),
     red_check=dict(colors=("#ded6c6", "#a3282a"), cell=1.4), blue_check=dict(colors=("#ded6c6", "#31477c"), cell=1.4))
def check(colors=("#dcd5c5", "#8f2a2a"), cell=1.2, line=None, kind="plain", k=3, per=14, size=None, seed=0):
    """squares of cell cm in two or more colours, warp and weft alike; line: colour of a thin over-check"""
    c = [rgb(x) for x in colors]
    n = max(2, int(round(cell * per)))
    t = np.concatenate([np.repeat(a[None], n, 0) for a in c])
    if line is not None:
        t = np.concatenate([t, t])
        t[n // 2 - 1:n // 2 + 1] = rgb(line)
    x, _ = woven(t, t, kind, k, .06, seed)
    return Canvas.of(x, size or len(t) / per, hi=ribs(*x.shape[:2], k) * .4)


@pat("cotton")
def madras(colors=None, size=30, seed=3, k=2):
    """bright plaid of hand-spun cotton, colours run into each other"""
    c = cols(colors, "#a33a2c", "#2c4a7a", "#d8b04a", "#3f6a4a", "#e2d8c0", "#7a2f4a")
    r = np.random.default_rng(seed)

    def th():
        t, last = [], None
        while len(t) < 300:
            i = r.integers(len(c))
            if i == last:
                continue
            last = i
            t += [c[i]] * int(r.choice([4, 6, 10, 18, 30, 40]))
        return np.array(t[:300], F4)
    a, b = th(), th()
    x, _ = woven(blur(a[:, None], 1, (0,))[:, 0], blur(b[:, None], 1, (0,))[:, 0], "plain", k, .09, seed)
    return Canvas.of(x, size)


@pat("cotton", gamcha_green=dict(colors=("#d9d3c0", "#2f6a48", "#a32c2a")))
def gamcha(colors=None, size=16):
    """Bengali cotton towel and headcloth: small red checks, crossed by broad stripes"""
    a, b, d = cols(colors, "#ddd5c0", "#a8292b", "#7d1c22")
    t = [a] * 8 + [b] * 5
    t = t * 9 + [a] * 6 + [d] * 22 + [a] * 6 + [b] * 10 + [a] * 6 + [d] * 22 + [a] * 6 + [b] * 5
    x, _ = woven(np.array(t, F4), np.array(t, F4), "plain", 3, .08, 2)
    return Canvas.of(x, size)


@pat("cotton", khan_ran_red=dict(colors=("#ddd8ca", "#8e2527")))
def khan_ran(colors=None, size=7.2):
    """Mekong scarf: fine black and white squares, dark lines at intervals"""
    a, b = cols(colors, "#dedacd", "#1d1d21")
    t = ([a] * 7 + [b] * 7) * 6 + [a] * 3 + [b] * 2 + [a] * 2
    x, _ = woven(np.array(t, F4), np.array(t, F4), "plain", 4, .05, 1)
    return Canvas.of(x, size)


@pat("cotton", shemagh=dict(colors=("#dfd9ca", "#9e2527"), kind="tooth"), shemagh_green=dict(colors=("#4c5238", "#17181a"), kind="tooth"), shemagh_sand=dict(colors=("#c2a878", "#3a2c20"), kind="tooth"))
def keffiyeh(colors=None, kind="net", size=None):
    """net: Palestinian black fishnet; tooth: the soldier's shemagh of small hooked checks"""
    a, b = cols(colors, "#e2ddd0", "#1b1b1e")
    if kind == "tooth":
        x = chart("ABAAABAA BBBAAABA AABBBBAA ABBBBAAA AABBBBAA AABBBBAA ABAAABBB AABAAABA", dict(A=a, B=b), (5, 5))
        return Canvas.of(x, size or 1.8, hi=blur((x.mean(2) < .5).astype(F4), 1))
    rows = "B......B. .B....B.. ..B..B... ...BB.... ...BB.... ..B..B... .B....B.. B......B. BB....BBB"
    x = chart(rows, {".": a, "B": b}, (5, 5))
    return Canvas.of(x, size or 2.0, hi=blur((x.mean(2) < .5).astype(F4), 1))


@pat("cotton", lurik_blue=dict(colors=("#20263a", "#b9b09a", "#5a6f8e", "#3b2c24")), lurik_green=dict(colors=("#26302a", "#a99a72", "#4f6a4a", "#3b2c24")))
def lurik(colors=None, size=9, seed=4):
    """Javanese home weave: narrow uneven stripes on dark ground"""
    c = cols(colors, "#33231b", "#c4b08a", "#7a5232", "#1f2233")
    r = np.random.default_rng(seed)
    t = []
    while len(t) < 170:
        t += [c[0]] * int(r.integers(4, 13)) + [c[1]] * int(r.choice([1, 2, 2, 3])) + [c[0]] * 2 + [c[r.integers(1, 4)]] * int(r.choice([2, 3, 6, 8]))
    t = np.array(t[:180], F4)
    x, _ = woven(t, np.repeat(c[0][None], 60, 0), "satin", 4, .09, seed)
    return Canvas.of(x, size)


@pat("wool", tweed_lovat=dict(colors=("#6f7358", "#8b8a6a", "#565d50", "#9a8a5a")), tweed_grey=dict(colors=("#6d6b66", "#8e8b84", "#4a4947", "#7a7468")), tweed_brown=dict(colors=("#6b5136", "#8a6d48", "#4b3826", "#a3642c")), herringbone=dict(kind="herring", colors=("#8b7f68", "#4f4436")),
     hodden=dict(colors=("#7a7466", "#8d8675", "#625c50", "#847a66")), covert=dict(kind="twill", colors=("#8a7a58", "#6b5f45")))
def tweed(colors=None, kind="twill", over=None, size=8, seed=5, k=4):
    """country wool: two mixed yarns with flecks of the other colours; kind herring; over = colour of a window-pane line"""
    c = cols(colors, "#7a6a4c", "#5b4e38")
    r = np.random.default_rng(seed)
    n = 128
    a, b = np.repeat(c[0][None], n, 0), np.repeat(c[1][None], n, 0)
    if over is not None:
        a[[0, 1]], b[[0, 1]] = rgb(over), rgb(over)
    x, _ = woven(a, b, kind, k, .10, seed)
    y = noise(n * k, n * k, (90, 90), seed, 2)
    x = x * (1 + .13 * y[..., None])
    c_ = Canvas.of(np.clip(x, 0, 1), size, hi=ribs(n * k, n * k, k) * .7)
    m = len(c)
    for i in range(420):
        p, q, s = r.uniform(0, size, 2), r.uniform(-.09, .09, 2), r.uniform(.02, .05)
        c_.line([p, p + q], s, c[r.integers(m)] * (1.25 if i % 3 else .7), a=.75)
    return c_


# ---------------------------------------------------------------- blankets of the Americas
def fade_band(a, b, n, steps):
    """n rows from colour a to b in steps"""
    t = np.floor(np.linspace(0, .9999, n) * steps) / max(steps - 1, 1)
    return a + (b - a) * t[:, None]


@pat("wool", serape_blue=dict(colors=("#1d2b54", "#e3d9c0", "#7f9cc0", "#a32c2a", "#17181d", "#d9a33c")), serape_brown=dict(colors=("#4a2f1e", "#e0d2b4", "#a87b4a", "#8a2c22", "#1c1714", "#c98f3a")), serape_green=dict(colors=("#1f4a34", "#e3d9c0", "#8fae6a", "#a32c2a", "#17181d", "#d9a33c")))
def serape(colors=None, size=62, seed=1, h=None):
    """Mexican blanket: lying bands that run from dark to light in small steps, with hard thin stripes between them. turn=90: upright bands"""
    c = cols(colors, "#8e1f22", "#e6dcc4", "#d98a5a", "#223a66", "#17181d", "#d9a63c", "#2f6a4a")
    r = np.random.default_rng(seed)
    q, H = [], 760
    main = [c[0], c[3], c[0], c[-1], c[0], c[5]]
    i = 0
    while sum(map(len, q)) < H:
        a, l = main[i % len(main)], c[1]
        n = int(r.integers(46, 80))
        q += [fade_band(a * .72, a, n // 3, 3), fade_band(a, blend(a, l, .55), n // 3, 5), fade_band(blend(a, l, .6), l, n // 4, 4), np.repeat(c[4][None], 3, 0), np.repeat(c[1][None], 3, 0), np.repeat(main[(i + 1) % len(main)][None], 5, 0), np.repeat(c[1][None], 3, 0), np.repeat(c[4][None], 3, 0)]
        i += 1
    x = np.concatenate(q)[:H]
    x = np.repeat(np.repeat(x[:, None], 2, 0), 256, 1).astype(F4)
    x = spun(x, 2, False, .07, seed)
    x = x * (1 + .05 * noise(x.shape[0], 256, (400, 40), seed, 1)[..., None])
    return Canvas.of(np.clip(x, 0, 1), size * 256 / 1520, size, hi=ribs(x.shape[0], 256, 4) * .6)


@pat("wool")
def saltillo(colors=None, size=70, seed=2):
    """classic Saltillo sarape: saw-edged diamond in the middle of a field of small figures, borders at both sides; one repeat = 70 x 105 cm (put its middle on the chest with at=)"""
    c = cols(colors, "#8e1f22", "#e6dcc4", "#223a66", "#d9a63c", "#17181d", "#2f6a4a", "#d98a6a")
    W, H = 140, 210                                             # stitches of 5 mm
    x, y = np.meshgrid(np.arange(W) - W / 2 + .5, np.arange(H) - H / 2 + .5)
    img = np.zeros((H, W, 3), F4)
    f = (np.abs(x) // 1 + (np.abs(y) % 10 - 5).__abs__()) // 2 % 7
    img[:] = c[0]
    for i, k in ((2, c[2]), (4, c[1]), (5, c[3])):              # field of little saw lines
        img[f == i] = k
    saw = (np.abs(y).astype(int) % 6 - 3).__abs__()
    d = (np.abs(x) + saw) / 46 + np.abs(y) / 74
    for lim, k in ((1.0, 4), (.95, 1), (.90, 0), (.80, 6), (.74, 1), (.70, 2), (.58, 1), (.54, 3), (.47, 0), (.34, 1), (.30, 5), (.20, 1), (.16, 0), (.07, 3)):
        img[d < lim] = c[k]
    b = np.abs(x)
    for lo, hi, a, e in ((56, 70, 2, 1), (57, 69, 0, 3)):
        m = (b >= lo) & (b < hi)
        z = ((np.abs((np.arange(H)[:, None] % 12) - 6) + b) // 3 % 4).astype(int)
        img[m & (z < 2)] = c[a]
        img[m & (z == 2)] = c[e]
    img[(b >= 54) & (b < 56)] = c[4]
    img = np.repeat(np.repeat(img, 6, 0), 6, 1)
    img = spun(img, 3, False, .06, seed)
    return Canvas.of(img, size, hi=ribs(*img.shape[:2], 6) * .6)


@pat("wool", point_blanket_blue=dict(colors=("#e4dfd0", "#24335c", "#24335c", "#24335c", "#24335c")))
def point_blanket(colors=None, size=110, seed=0):
    """trade blanket: cream with four broad bands and the short points"""
    c = cols(colors, "#e2dccb", "#28324f", "#c79a34", "#a12b2a", "#2f5a3c")
    a = Canvas(60, size, 8, c[0])
    for i, k in enumerate(c[1:5]):
        y = size * .30 + i * 11
        a.fill(rect(0, y, 60, y + 8.5), k)
    for i in range(3):
        a.fill(rect(4, size * .12 + i * 2.2, 14, size * .12 + i * 2.2 + .9), c[1])
    a.img *= (1 + .05 * noise(a.H, a.W, (a.H // 3, 40), seed, 2))[..., None]
    a.hi = blur(np.random.default_rng(seed).random((a.H, a.W)).astype(F4), 1)
    return a


# ---- stitch patterns written as text (first row on top)
MOTIF = dict(
    rhomb="....#.... ...###... ..##.##.. .##...##. ##..#..## .##...##. ..##.##.. ...###... ....#....",
    ess=".#####.. ##...##. ##...... .####... ....##.. ##...##. .#####.. ........",
    cross="...###... ...###... ...###... ######### ######### ######### ...###... ...###... ...###...",
    stepcross="....###.... ....###.... ..###.###.. ..###.###.. ###..#..### ###.###.### ###..#..### ..###.###.. ..###.###.. ....###.... ....###....",
    zig="#...#... ##.##... .###.... ..#...#. ........", bird="..##.... .####... ...##... ..#####. ..####.. ...##... ..#..#.. ........",
    llama=".#....... .##...... .#....... .#######. .#######. .#.#..#.. .#.#..#.. ......... ", star="...#...# ..###.## .####### ..#####. .####### ..###.## ...#...# ........",
    hook="######.. #....#.. #.##.#.. #.#..#.. #.####.. #....... ######.. ........", tri="#....... ##...... ###..... ####.... ##### .... ", bars="####.... ####.... ....#### ....####")


def stitch(name, colors, flip=False):
    """a motif of MOTIF as an array of colours; colors = (ground, figure)"""
    x = chart(MOTIF[name], {".": colors[0], "#": colors[1]})
    return x[:, ::-1] if flip else x


def tiled(x, h, w):
    return np.tile(x, (h // x.shape[0] + 1, w // x.shape[1] + 1, 1))[:h, :w]


def woven_bands(bands, cell=.28, px=5, seed=0, relief=.6, uneven=.05):
    """cloth of upright bands: each band = (width in stitches, colour) or an array of stitches (rows, columns, 3) repeated upwards"""
    n = 1
    for b in bands:
        if isinstance(b, np.ndarray):
            n = n * b.shape[0] // math.gcd(n, b.shape[0])
    n = n * max(1, int(math.ceil(60 / n))) if n < 60 else n
    q = [tiled(b, n, b.shape[1]) if isinstance(b, np.ndarray) else np.zeros((n, b[0], 3), F4) + rgb(b[1]) for b in bands]
    x = np.concatenate(q, 1)
    w = x.shape[1] * cell
    x = np.repeat(np.repeat(x, px, 0), px, 1)
    x = spun(spun(x, px, True, uneven, seed), px, False, .03, seed + 1)
    return Canvas.of(x, w, hi=ribs(*x.shape[:2], px, True) * relief)


@pat("wool", poncho_indigo=dict(colors=("#232b45", "#a3282a", "#e0d6bd", "#c98f30", "#3f6a4a", "#5a2a3a")), poncho_nut=dict(colors=("#6b4629", "#4a2f1c", "#d9c9a2", "#8a2c22", "#b98a4a", "#2c2a2a")), poncho_vicuna=dict(colors=("#a87c4c", "#8a6238", "#c9a878", "#6b4a2c", "#b98f60", "#5a3d24")))
def andean(colors=None, size=None, seed=0, plain=26):
    """Andean poncho or lliclla: plain fields between upright bands of woven figures (rhombs, hooks, birds). plain: width of the empty field in stitches"""
    g, a, w, y, e, d = cols(colors, "#7f1f24", "#1d2238", "#e4dac0", "#d29a34", "#2f6a4e", "#a8486a")[:6]
    B = [(plain, g), (1, w), (3, a), (1, y), stitch("rhomb", (a, w)), (1, y), (3, e), (1, w), (4, g), (1, w), (2, a), stitch("hook", (d, y)), (2, a), (1, w), (4, g), (1, w), (3, e), (1, y), stitch("rhomb", (a, w)), (1, y), (3, a), (1, w)]
    c = woven_bands(B, .3, 5, seed)
    if size:
        c.h *= size / c.w
        c.w = size
    return c


@pat("wool", mapuche_red=dict(colors=("#7a1c20", "#e3dcc8", "#1b1a1f")), mapuche_blue=dict(colors=("#1f2a4a", "#e3dcc8", "#8e2424")))
def mapuche(colors=None, size=None, big=False, seed=0):
    """Mapuche poncho (makuñ): dark ground with columns of stepped crosses between narrow stripes; big=True: the chief's large stepped crosses"""
    g, w, r = cols(colors, "#1b1a1f", "#e0d9c6", "#8e2424")[:3]
    if big:
        x, y = np.meshgrid(np.arange(-20, 20) + .5, np.arange(-20, 20) + .5)
        s = (np.abs(x) // 4 + np.abs(y) // 4).astype(int)
        im = np.zeros((40, 40, 3), F4) + g
        for i, k in ((4, w), (3, g), (2, w), (1, r), (0, w)):
            im[s <= i] = k
        im[(np.abs(x) < 2) & (np.abs(y) < 2)] = g
        B = [(4, g), im, (4, g), (2, r), (1, w), (3, r), (1, w), (2, r)]
    else:
        B = [(16, g), (1, w), (2, r), (1, w), (2, g), stitch("stepcross", (g, w)), (2, g), (1, w), (2, r), (1, w)]
    c = woven_bands(B, .42 if not big else .55, 6, seed)
    if size:
        c.h *= size / c.w
        c.w = size
    return c


@pat("wool")
def inca(colors=None, size=16, seed=0):
    """Inca soldier's tunic: black and white chequer (size = 2 squares). The red stepped yoke: areas=[(textile.yoke(...), red)]"""
    a, b = cols(colors, "#1a181b", "#ddd4bf")
    x = np.zeros((40, 40, 3), F4) + a
    x[:20, :20], x[20:, 20:] = b, b
    x = np.repeat(np.repeat(x, 8, 0), 8, 1)
    return Canvas.of(spun(spun(x, 4, True, .06, seed), 4, False, .05, seed + 1), size, hi=ribs(320, 320, 4) * .6)


def tocapu_cell(i, c, n=16):
    """one square of the royal Inca tunic: geometric sign no. i in colours c"""
    x, y = np.meshgrid(np.arange(n) - n / 2 + .5, np.arange(n) - n / 2 + .5)
    u, v, m = np.abs(x), np.abs(y), np.maximum(np.abs(x), np.abs(y))
    a, b, d, e = (c[(i * 3 + k * (1 + i % 3) + (k > 1)) % len(c)] for k in range(4))
    if np.allclose(a, b):
        b = c[(i * 3 + 2) % len(c)]
    o = np.zeros((n, n, 3), F4) + a
    k = i % 12
    f = [lambda: ((m // 2) % 2 == 0, b), lambda: ((x > 0) ^ (y > 0), b), lambda: ((u // 2 + v // 2) % 4 < 2, b), lambda: ((np.abs(u - v) < 1.6), b), lambda: ((u < 2) | (v < 2), b), lambda: ((x + y + n) // 3 % 2 == 0, b),
         lambda: ((u // 2 + v // 2) < 4, b), lambda: (((x // 4 + y // 4) % 2 == 0), b), lambda: ((y // 2) % 2 == 0, b), lambda: ((v > 3) & (u < v), b), lambda: ((u > 3) & (v > 3), b), lambda: (((u // 2 - v // 2) % 4) < 2, b)][k]
    q, z = f()
    o[q] = z
    if k in (0, 3, 4, 6, 9, 10):
        o[m < 2.2] = d
    if k in (1, 7):
        for sx in (-1, 1):
            for sy in (-1, 1):
                o[(np.abs(x - sx * 4) < 1.6) & (np.abs(y - sy * 4) < 1.6)] = d
    o[m > n / 2 - 1] = e if not np.allclose(e, a) else b
    return o


@pat("wool")
def tocapu(colors=None, size=36, n=6, seed=1):
    """royal Inca cloth: rows of small squares, each with its own sign; size = n squares"""
    c = cols(colors, "#7c1c22", "#d6a03a", "#e4dac0", "#1c1b26", "#2f5a4c", "#5a2140")
    r = np.random.default_rng(seed)
    x = np.concatenate([np.concatenate([tocapu_cell(int(r.integers(48)), c) for _ in range(n)], 1) for _ in range(n)])
    x = np.repeat(np.repeat(x, 6, 0), 6, 1)
    return Canvas.of(spun(x, 3, False, .05, seed), size, hi=ribs(*x.shape[:2], 6) * .6)
