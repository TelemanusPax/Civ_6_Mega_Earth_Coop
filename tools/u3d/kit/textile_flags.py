"""Flags, colours and banners of the 33 civilizations, drawn in cm on a sheet 100 high with the pole on the left. FLAGS: name -> (function, length : height). SHAPE: flags that end in two tails or in a point."""
from .textile_canvas import *
from .textile_asia import dragon, long_dragon, horns, tulip, rosebud, leaf
from .textile_native import crest_layers
from .textile_marks import eagle, lion, sunface, crescent, wreath, crown, fleur, cross_shape, crest, MON, beast, man_figure, globe
from .textile_marks import ART as MARKS
FLAGS, SHAPE = {}, {}
C = curve
W, R, B, Y, K, G = "#ded9cc", "#a5242a", "#24345f", "#d3a63a", "#1a1a1d", "#2f6a40"
SCOT, SKY, MAROON = "#2f5583", "#7fa9c9", "#6e1f28"


def fl(ratio, shape=None, **alias):
    def deco(f):
        def put(n, g, kw):
            r, s = kw.pop("ratio", ratio), kw.pop("shape", shape)
            FLAGS[n] = (g, r)
            if s:
                SHAPE[n] = s
        k = f.__name__.rstrip("_")
        put(k, lambda: f(new(ratio)), {})
        for a, kw in alias.items():
            r = kw.get("ratio", ratio)
            put(a, lambda r=r, o={x: y for x, y in kw.items() if x not in ("ratio", "shape")}: f(new(r), **o), dict(kw))
        return f
    return deco


def new(ratio, color=W):
    return Canvas(100 * ratio, 100, 7, color, tile=False)


def rows(c, colors, weights=None, x0=0):
    """stripes from the top"""
    e = np.cumsum([0] + list(weights or [1] * len(colors)))
    e = c.h * (1 - e / e[-1])
    for k, a, b in zip(colors, e, e[1:]):
        c.fill(rect(x0, b, c.w, a), k)
    return c


def uprights(c, colors, weights=None):
    e = np.cumsum([0] + list(weights or [1] * len(colors)))
    e = c.w * e / e[-1]
    for k, a, b in zip(colors, e, e[1:]):
        c.fill(rect(a, 0, b, c.h), k)
    return c


def clipped(s, box):
    """pieces of a shape inside a box (x0, y0, x1, y1)"""
    out = [clip_box(ccw(p), *box) for l in shapes(s) for p in (l if np.ndim(l) == 3 else [l])]
    return [l for l in out if len(l) > 2]


def all_over(c, k):
    return c.fill(rect(0, 0, c.w, c.h), k)


def big_cross(c, color, w, x=.5, y=.5, box=None):
    x0, y0, x1, y1 = box or (0, 0, c.w, c.h)
    X, V = x0 + (x1 - x0) * x, y0 + (y1 - y0) * y
    return c.fill([rect(X - w / 2, y0, X + w / 2, y1), rect(x0, V - w / 2, x1, V + w / 2)], color)


def saltire(c, color, w, box=None):
    x0, y0, x1, y1 = box or (0, 0, c.w, c.h)
    o, h = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([x1 - x0, y1 - y0]) * .6
    return c.fill([q for s in (1, -1) for q in clipped(thick([o - h * (1, s), o + h * (1, s)], w, cap="flat"), (x0, y0, x1, y1))], color)


def jack(c, box=None, old=False):
    """British union in a corner or on the whole sheet; old: 1606-1801 without the red diagonals"""
    x0, y0, x1, y1 = box = box or (0, 0, c.w, c.h)
    o, h = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), y1 - y0
    c.fill(rect(*box), SCOT if old else B), saltire(c, W, h / 5, box)
    if not old:
        for sx in (1, -1):
            for sy in (1, -1):
                d = np.array([sx * (x1 - x0), sy * h]) * .6
                n = np.array([-d[1], d[0]]) / np.hypot(*d) * h / 15
                c.fill([clip_box(ccw(np.array([o, o + d, o + d + n, o + n])), *box)], R)
    big_cross(c, W, h / 3, box=box), big_cross(c, R, h / 5, box=box)
    return c


def hem(c, color, w):
    return c.fill([rect(0, 0, c.w, w), rect(0, c.h - w, c.w, c.h), rect(0, 0, w, c.h), rect(c.w - w, 0, c.w, c.h)], color)


def flames(c, colors, d=11, step_=11, wavy=0.0):
    """border of flames that lick inwards, in turning colours"""
    for a, b, n in (((0, 0), (c.w, 0), (0, 1)), ((c.w, 0), (c.w, c.h), (-1, 0)), ((c.w, c.h), (0, c.h), (0, -1)), ((0, c.h), (0, 0), (1, 0))):
        a, b, n = np.array(a, float), np.array(b, float), np.array(n, float)
        k = max(2, int(round(np.hypot(*(b - a)) / step_)))
        e = (b - a) / k
        for i in range(k):
            o = a + e * i
            if wavy:
                q = C([tuple(o) + (1,), tuple(o + e * .30 + n * d * .5), tuple(o + e * (.5 + wavy) + n * d) + (1,), tuple(o + e * .75 + n * d * .4), tuple(o + e) + (1,)], 6)
            else:
                q = np.array([o, o + e, o + e / 2 + n * d])
            c.fill([ccw(q)], colors[i % len(colors)])
    return c


def put(c, layers, pal, x, y, s, turn=0, flip=False, **kw):
    c.draw(layers, pal, (x * c.w, y * c.h), s, turn, flip, **kw)
    return c


def say(c, text, h, x, y, color, **kw):
    c.fill(word(text, h, at=(x * c.w, y * c.h - h / 2), **kw), color)
    return c


def stars(c, pts, r, color=W, n=5, turn=0):
    return c.fill([q for p in pts for q in [star(n, r, None, p, turn)]], color)


def laurel(c, x, y, s, color=G, n=11, **kw):
    return c.fill(place(wreath(n, .44, -80, 62, .24, .15), (x * c.w, y * c.h), s), color, **kw)


def paste(c, m, x, y, h):
    """lays another drawing (Canvas with a clear ground) on the flag, h cm high, its middle at x, y (shares of the flag)"""
    H = int(h * c.ky)
    w = int(H * m.w / m.h)
    im = m.image()
    im = im if im.shape[2] == 4 else np.concatenate([im, np.ones(im.shape[:2] + (1,), F4)], 2)
    k = max(1, int(im.shape[0] / H))
    im = blur(im * np.concatenate([im[..., 3:]] * 3 + [np.ones_like(im[..., 3:])], 2), k / 2) if k > 1 else im * np.concatenate([im[..., 3:]] * 3 + [np.ones_like(im[..., 3:])], 2)
    q = im[(np.arange(H) * im.shape[0] // H)[:, None], (np.arange(w) * im.shape[1] // w)[None]]
    a, b = int(y * c.H - H / 2), int(x * c.W - w / 2)
    i0, j0 = max(0, -a), max(0, -b)
    q = q[i0:, j0:][:c.H - max(a, 0), :c.W - max(b, 0)]
    s = (slice(max(a, 0), max(a, 0) + q.shape[0]), slice(max(b, 0), max(b, 0) + q.shape[1]))
    c.img[s] = c.img[s] * (1 - q[..., 3:]) + q[..., :3]
    return c


def shield(c, x, y, s, fields, edge=Y, w=.05):
    """fields: painter(c, box) calls inside a shield s high"""
    o = np.array([x * c.w, y * c.h])
    q = place([C([(-.42, .5, 1), (.42, .5, 1), (.42, -.05), (.26, -.36), (0, -.5, 1), (-.26, -.36), (-.42, -.05)], 7)], o, s)
    old = c.img.copy()
    fields(o, s)
    m = c.mask(q)[..., None]
    c.img = old * (1 - m) + c.img * m
    c.line(q[0], s * w, edge, True)
    return c


# ================================================================ Britain
@fl(2, union_old=dict(ratio=1.5, old=True))
def union(c, old=False):
    return jack(c, None, old)


@fl(2, white_ensign=dict(kind="white"), blue_ensign=dict(kind="blue"), red_ensign_old=dict(ratio=1.7, old=True))
def red_ensign(c, kind="red", old=False):
    all_over(c, dict(red=R, white=W, blue=B)[kind])
    if kind == "white":
        big_cross(c, R, 13)
    return jack(c, (0, 50, c.w / 2, 100), old)


@fl(1.5)
def england(c):
    return big_cross(c, R, 20)


@fl(1.5)
def scotland(c):
    return saltire(all_over(c, SCOT), W, 18)


@fl(1.1, british_regiment=dict(facing="#26407c"), british_regiment_yellow=dict(facing="#c9a23c"), british_regiment_green=dict(facing="#2f5a40"), british_regiment_buff=dict(facing="#c9b083"), british_regiment_red=dict(facing="#9e2426"), british_regiment_white=dict(facing=W))
def british_king(c, facing=None):
    """king's colour of a foot regiment (union) or, with a facing colour, the regimental colour"""
    if facing:
        all_over(c, facing), jack(c, (0, 58, 46, 100))
    else:
        jack(c)
    laurel(c, .5, .47, 46, "#3f6a3c"), c.dots([(c.w / 2 + math.cos(a) * 19, 47 + math.sin(a) * 19) for a in np.arange(.3, 6.2, .62)], 2.1, "#c9484c"), c.dots([(c.w / 2 + math.cos(a) * 19, 47 + math.sin(a) * 19) for a in np.arange(.6, 6.2, .62)], 1.4, W)
    c.fill(circle((c.w / 2, 47), 12.5), R), c.line(circle((c.w / 2, 47), 12.5), 1.4, Y, True), say(c, "GR", 10, .5, .47, Y)
    return put(c, crown(5), [Y, R], .5, .72, 17)


@fl(1.2, new_model_red=dict(field="#9e2a28"), new_model_green=dict(field="#3f5f3c"))
def new_model(c, field="#2f4a78", n=3):
    """company colour of the Civil War: St George in the corner, a flaming pile and stars"""
    all_over(c, field)
    c.fill([ccw(C([(120, 50, 1), (94, 56), (74, 50), (54, 54), (40, 50, 1), (54, 46), (74, 42), (94, 46)], 6))], Y)
    c.fill(rect(0, 58, 50, 100), W), big_cross(c, R, 8.4, box=(0, 58, 50, 100))
    return stars(c, [(70 + i * 17, 80) for i in range(n)], 6, W, 6)


# ================================================================ France
@fl(1.5, free_france=dict(sign="lorraine"))
def france(c, sign=None):
    uprights(c, ["#26396e", W, R])
    if sign:
        c.fill(place(cross_shape("lorraine", .2), (75, 50), 62), R)
    return c


@fl(1)
def france_1804(c):
    """Napoleon's infantry 1804: white rhomb, red and blue corners"""
    for i, k in enumerate(("#26396e", R, "#26396e", R)):
        q = np.array([(0, 0), (50, 0), (0, 50)], float) - 50
        c.fill([ccw(turn2(q, -90 * i) + 50)], k)
        o = turn2(np.array([[-36, -36.]]), -90 * i)[0] + 50
        c.fill(place(wreath(8, .44, -80, 62, .26, .17), o, 21), Y), say(c, "9", 8, o[0] / 100, o[1] / 100, Y)
    for i, t in enumerate(("L EMPEREUR", "DES FRANCAIS", "AU 9 REGIMENT", "D INFANTERIE", "DE LIGNE")):
        say(c, t, 5.4, .5, .68 - i * .09, Y, width=.66)
    return c


@fl(1)
def france_1812(c):
    """imperial eagle colour of 1812: tricolour with gold bees, crowns and wreaths"""
    uprights(c, ["#26396e", W, R])
    for x in (.16, .84):
        put(c, crown(5), [Y, R], x, .87, 15), laurel(c, x, .66, 20, Y), say(c, "N", 8, x, .66, Y), put(c, eagle(1), [Y, Y, Y, Y], x, .38, 20), laurel(c, x, .14, 18, Y)
    for i, t in enumerate(("L EMPEREUR", "NAPOLEON", "AU 1 REGIMENT", "DES GRENADIERS", "A PIED")):
        say(c, t, 4.6, .5, .68 - i * .085, Y, width=.58)
    c.dots([(x, y) for y in np.arange(5, 100, 6) for x in (4, 29, 71, 96)], .8, Y)
    return hem(c, Y, 2)


@fl(1, france_guard=dict(field="#26396e", lily=True), france_champagne=dict(field="#2f5a40"), france_navarre=dict(field="#7a4a2a"), france_royal=dict(field=W, cross=W, lily=True), france_piemont=dict(field=K))
def france_picardie(c, field=R, cross=W, lily=False):
    """drapeau d'ordonnance: white cross on the colours of the regiment"""
    all_over(c, field)
    if lily:
        for i in range(12):
            for j in range(12):
                p = ((i + .5 * (j % 2) + .25) * 8.6, (j + .5) * 8.4)
                if abs(p[0] - 50) > 13 and abs(p[1] - 50) > 13 or cross == field:
                    c.draw(fleur(), [Y, Y], p, 6.4)
    big_cross(c, cross, 20)
    if lily and cross != field:
        for d in range(4):
            c.draw(fleur(), [Y, Y], np.array([50, 50]) + turn2(np.array([0, 40]), 90 * d), 13, 90 * d)
        put(c, crown(5), [Y, R], .5, .5, 15)
    return c


# ================================================================ Spain
@fl(1.3, burgundy_yellow=dict(field="#d3a63a"), burgundy_blue=dict(field="#3a5a8a"), burgundy_check=dict(field="check"))
def burgundy(c, field=W):
    """ragged cross of the tercios"""
    if field == "check":
        for i in range(6):
            for j in range(5):
                c.fill(rect(i * c.w / 6, j * 20, (i + 1) * c.w / 6, j * 20 + 20), (W, "#d3a63a", SKY)[(i + j) % 3])
    else:
        all_over(c, field)
    for s in (1, -1):
        d = np.array([c.w, 100 * s]) / math.hypot(c.w, 100)
        o, n, L = np.array([c.w / 2, 50]), np.array([-d[1], d[0]]), math.hypot(c.w, 100) * .455
        q = thick([o - d * L, o + d * L], 7.5)
        for i, t in enumerate(np.linspace(-.88, .88, 9)):
            if abs(t) > .1:
                for v in (1, -1):
                    p = o + d * L * (t + .03 * v)
                    q += thick([p, p + n * v * 7.6 + d * 5.5], [6, 4.2])
        c.fill([ccw(l) for l in q], R)
    return c


def castle(c, o, s, k=Y, d=K):
    c.fill(place([rect(-.42, -.45, .42, -.05), rect(-.40, -.1, -.18, .25), rect(.18, -.1, .40, .25), rect(-.13, -.1, .13, .42)] + [rect(x - .035, y, x + .035, y + .09) for x, y in ((-.365, .24), (-.29, .24), (-.215, .24), (.365, .24), (.29, .24), (.215, .24), (-.095, .41), (0, .41), (.095, .41))], o, s), k)
    c.fill(place([rect(-.09, -.45, .09, -.20, .08), rect(-.32, -.0, -.26, .12), rect(.26, -.0, .32, .12), rect(-.03, .12, .03, .26)], o, s), d)


@fl(1.25)
def castile(c):
    """castles and lions of Castile and Leon"""
    x = c.w / 2
    c.fill(rect(0, 50, x, 100), R), c.fill(rect(x, 0, c.w, 50), R)
    for o in ((x / 2, 75), (x * 1.5, 25)):
        castle(c, o, 40, Y, "#26396e")
    for o in ((x * 1.5, 77), (x / 2, 27)):
        c.draw(lion(crowned=True), ["#7a2a4a", "#d9a0a8", Y], o, 46)
    return c


@fl(1.5, spain_republic=dict(colors=(R, Y, "#4f2a55"), weights=(1, 1, 1)))
def spain(c, colors=(R, Y, R), weights=(1, 2, 1)):
    rows(c, colors, weights)

    def f(o, s):
        c.fill(rect(o[0] - s, o[1], o[0], o[1] + s), R), c.fill(rect(o[0], o[1], o[0] + s, o[1] + s), W), c.fill(rect(o[0] - s, o[1] - s, o[0], o[1]), "#c98f2e"), c.fill(rect(o[0], o[1] - s, o[0] + s, o[1]), R)
        castle(c, o + (-s * .21, s * .24), s * .36), c.draw(lion(), ["#7a2a4a", W, Y], o + (s * .21, s * .24), s * .38)
        c.fill([rect(o[0] - s * x, o[1] - s, o[0] - s * x + s * .05, o[1]) for x in (.38, .28, .18, .08)], R), c.line(circle(o + (s * .2, -s * .2), s * .12), s * .03, Y, True)
    shield(c, .34, .48, 34, f, "#8a5a1c")
    return put(c, crown(5), ["#b5741c", R], .34, .72, 18)


# ================================================================ Prussia and Germany
@fl(1.1, prussia_regiment_white=dict(field=W, rays="#c9a23c"), prussia_regiment_red=dict(field="#8e2a2c", rays=W), prussia_regiment_blue=dict(field="#2f4a78", rays=W))
def prussia_regiment(c, field="#d3a63a", rays=W):
    """infantry colour of Frederick the Great: eagle in a medallion, laurels, crown, flaming cross"""
    all_over(c, field)
    o = np.array([c.w / 2, 50])
    for sx in (1, -1):
        for sy in (1, -1):
            q = o + np.array([sx * c.w * .5, sy * 50])
            d = (q - o) / np.hypot(*(q - o))
            n = np.array([-d[1], d[0]])
            c.fill([ccw(np.array([o + n * 4, o - n * 4, q - n * 11, q, q + n * 11]))], rays)
            p = o + d * 50
            c.fill(place(wreath(8, .44, -80, 62, .28, .17), p, 19), G if rays != W else Y), say(c, "FR", 6, p[0] / c.w, p[1] / 100, Y if rays != Y else K), put(c, crown(5), [Y, R], p[0] / c.w, p[1] / 100 + .115, 8)
    c.fill(circle(o, 20), "#c98f2e" if field != "#d3a63a" else W), laurel(c, .5, .5, 48, G), c.line(circle(o, 20), 1.0, Y, True)
    c.draw(eagle(1, False), [K, "#c9a03a", Y, R], o - (0, 2), 27), c.fill(rect(o[0] - 15, 62, o[0] + 15, 67.5), "#3f5f8a"), say(c, "PRO GLORIA", 3.2, .5, .647, Y)
    return put(c, crown(5), [Y, R], .5, .78, 15)


@fl(1.5)
def prussia(c):
    """white with the black eagle between two narrow black stripes"""
    rows(c, (K, W, K), (1, 6, 1))
    return put(c, eagle(1), [K, "#c9a03a", Y, R], .42, .48, 62)


@fl(1.4)
def brandenburg(c):
    """red eagle of the Great Elector's ships and regiments"""
    return put(c, eagle(1), [R, W, Y, "#26396e"], .5, .47, 84)


@fl(1.5, germany=dict(colors=(K, R, Y)))
def german_empire(c, colors=(K, W, R)):
    return rows(c, colors)


@fl(1.67)
def german_war(c):
    """war flag 1867-1921"""
    big_cross(c, K, 13, .42), big_cross(c, W, 9, .42), big_cross(c, K, 6.5, .42)
    o = (c.w * .42, 50)
    c.fill(circle(o, 19.5), K), c.fill(circle(o, 18.2), W), c.draw(eagle(1), [K, W, Y, R], (o[0], 48), 31)
    for i, k in enumerate((K, W, R)):
        c.fill(rect(0, 100 - 13 * (i + 1), 52, 100 - 13 * i), k)
    q = cross_shape("patee", .22)
    return c.fill(place([ccw(l) for l in q], (26, 80.5), 33), W).fill(place([ccw(l) for l in q], (26, 80.5), 29), K)


# ================================================================ Austria-Hungary
@fl(1.25, austria_regiment_white=dict(field=W))
def austria_regiment(c, field="#d9ac3c"):
    """imperial colour with the double eagle and the flaming border"""
    all_over(c, field), flames(c, (K, R, W, Y if field == W else "#c98a2a"), 13, 9, .15)
    put(c, eagle(2, orb=True), [K, "#c9a03a", Y, R], .5, .47, 66)

    def f(o, s):
        c.fill(rect(o[0] - s, o[1] - s, o[0] + s, o[1] + s), R), c.fill(rect(o[0] - s, o[1] - s * .14, o[0] + s, o[1] + s * .14), W)
    return shield(c, .5, .46, 15, f)


@fl(1.5)
def habsburg(c):
    return rows(c, (K, "#d9ac3c"))


@fl(1.5)
def austria(c):
    """red, white, red with the crowned shield of the navy"""
    rows(c, (R, W, R))

    def f(o, s):
        c.fill(rect(o[0] - s, o[1] - s, o[0] + s, o[1] + s), R), c.fill(rect(o[0] - s, o[1] - s * .14, o[0] + s, o[1] + s * .14), W)
    shield(c, .4, .48, 34, f)
    return put(c, crown(5), [Y, R], .4, .73, 18)


@fl(1.5, austria_hungary=dict(half=True))
def hungary(c, half=False):
    """red, white, green with the old arms; austria_hungary: merchant flag of the double monarchy"""
    rows(c, (R, W, G))
    if half:
        c.fill(rect(c.w / 2, 0, c.w, 100), W), rows(c, (R, W, G), x0=c.w / 2), c.fill([rect(0, 0, c.w / 2, 33.3), rect(0, 66.7, c.w / 2, 100)], R)

    def f(o, s):
        c.fill(rect(o[0], o[1] - s, o[0] + s, o[1] + s), R)
        for i in range(4):
            c.fill(rect(o[0] - s, o[1] + s * (.5 - .25 * i - .125), o[0], o[1] + s * (.5 - .25 * i)), R), c.fill(rect(o[0] - s, o[1] + s * (.5 - .25 * i - .25), o[0], o[1] + s * (.5 - .25 * i - .125)), W)
        c.fill(place([ccw(C([(-.2, -.5), (-.12, -.22), (0, -.12), (.12, -.22), (.2, -.5)], 5))], o + (s * .21, 0), s), G), c.fill(place([rect(-.03, -.2, .03, .32), rect(-.12, .16, .12, .22), rect(-.09, .04, .09, .10)], o + (s * .21, 0), s), W)
    shield(c, .5 if not half else .73, .47, 40, f)
    return put(c, crown(5), [Y, R], .5 if not half else .73, .76, 20)


# ================================================================ Russia
@fl(1.5, russia_imperial=dict(colors=(K, "#d9ac3c", W)))
def russia(c, colors=(W, "#2a4582", R)):
    return rows(c, colors)


@fl(1, russia_regiment_red=dict(field=R), russia_regiment_white=dict(field=W, cross=G), russia_regiment_blue=dict(field="#26396e"))
def russia_regiment(c, field=G, cross=W, corner="#6a2a4a"):
    """infantry colour of 1803-1816: cross, corners, orange middle with the double eagle"""
    all_over(c, field)
    for d in range(4):
        q = turn2(np.array([[0, 0], [50, 36], [50, 50], [36, 50.]]), 90 * d) + 50
        c.fill([ccw(q)], corner)
        o = turn2(np.array([[33.5, 33.5]]), 90 * d)[0] + 50
        c.fill(place(wreath(7, .44, -80, 62, .28, .18), o, 15), Y), put(c, crown(5), [Y, R], o[0] / 100, o[1] / 100 + .10, 7), say(c, "A", 5, o[0] / 100, o[1] / 100, Y)
        c.fill([ccw(turn2(np.array([[0, 0], [16, 50], [-16, 50.]]), 90 * d) + 50)], cross)
    c.fill(circle((50, 50), 17.5), "#cf7f26"), laurel(c, .5, .5, 44, G)
    return put(put(c, eagle(2, orb=True), [K, Y, Y, R], .5, .48, 27), crown(5), [Y, R], .5, .76, 13)


@fl(1.5)
def st_andrew(c):
    return saltire(c, "#2f5a94", 11)


def sickle():
    t = np.radians(np.linspace(108, -122, 40))
    q = np.stack([np.cos(t) * .34, np.sin(t) * .34 + .03], 1)
    e = q[-1] - q[-4]
    e = e / np.hypot(*e)
    return thick(q, np.interp(np.linspace(0, 1, 40), [0, .3, .7, 1], [.008, .085, .085, .045])) + thick([q[-1], q[-1] + (e * .2 + (-.12, -.09))], .075) + thick([(.36, -.36), (-.18, .18)], .070, cap="flat") + place([np.array([(-.17, -.065), (.17, -.065), (.17, .0), (.10, .065), (-.17, .065)])], (-.20, .20), 1, 45)


@fl(2, kazakh_ssr=dict(band=True))
def ussr(c, band=False):
    all_over(c, "#a81f22")
    if band:
        c.fill(rect(0, 20, c.w, 42), "#3f8aa8")
    c.fill(place(sickle(), (36, 73), 27), Y), c.fill(star(5, 6.6, None, (36, 92)), Y)
    return c.fill(star(5, 4.2, None, (36, 92)), "#a81f22")


# ================================================================ Ottomans
@fl(1.5, ottoman_green=dict(field=G), egypt=dict(kind=3, field=R))
def ottoman(c, field=R, kind=1):
    """white crescent and star, 1793-1922; kind 3: three crescents"""
    all_over(c, field)
    for i in range(kind):
        o = np.array([c.w * .40, 50]) if kind == 1 else np.array([c.w * (.24 + .26 * i), 50])
        s = 56 if kind == 1 else 30
        c.fill(place([crescent(.5, .41, .13)], o, s), W), c.fill(star(5, s * .19, None, o + (s * .42, 0), 90), W)
    return c


@fl(1.6, "point", janissary=dict(two=True, ratio=1.4, shape=None))
def zulfikar(c, two=False):
    """old war flag with the double-bladed sword and moons; janissary: red over yellow"""
    rows(c, (R, "#d3a63a") if two else ("#8e1f24",)), hem(c, "#d3a63a" if not two else W, 4)
    x = c.w * .40
    bl = [ccw(C([(0, -.02, 1), (.20, -.05), (.48, -.16, 1), (.24, .02), (.10, .03)], 6)), ccw(C([(0, .02, 1), (.20, .05), (.48, .16, 1), (.24, -.02), (.10, -.03)], 6))]
    c.fill(place(bl + [rect(-.06, -.13, -.02, .13, .015), rect(-.24, -.025, -.04, .025)] + ring((-.27, 0), .045, .02), (x, 50), 86), W)
    for p in ((x - 8, 82), (x - 8, 18), (x + 30, 76), (x + 30, 24)):
        c.fill(place([crescent(.5, .40, .15, turn=0)], p, 17), W)
    c.fill([circle((x + 12, 80), 3.2), circle((x + 12, 20), 3.2)], W)
    return c


# ================================================================ Sokoto, Ashanti, Ethiopia, Zanzibar
def knot(w=.075):
    """northern knot of the Hausa (dagi)"""
    q = [place([rect(-.24, -.24, .24, .24)], turn=45)[0], rect(-.26, -.26, .26, .26)]
    return [l for p in q for l in thick(p, w, True)] + [l for d in range(4) for l in thick(place([circle((0, .37), .08)], turn=90 * d + 45)[0], w * .8, True)] + [l for d in range(4) for l in thick(place([np.array([(0, .12), (0, .30)])], turn=90 * d + 45)[0], w * .8)]


@fl(1.35, sokoto_green=dict(field="#2f5f3c", ink=W), sokoto_red=dict(field="#8e2a28", ink=W))
def sokoto(c, field=W, ink="#2f5f3c"):
    """flag given to an emir of the jihad: plain cloth, border and the northern knot"""
    all_over(c, field), hem(c, ink, 7), hem(c, field, 3)
    c.fill(place([ccw(l) for l in knot()], (c.w * .46, 50), 58), ink)
    return c.fill([diamond((c.w * .46 + s * 46, 50), 9, 16) for s in (1, -1)], ink)


@fl(1.5)
def nigeria(c):
    return uprights(c, ("#2f7a4a", W, "#2f7a4a"))


@fl(1.5)
def ashanti(c):
    """yellow, black, green with the Golden Stool"""
    rows(c, (Y, W, K, W, G), (6, .7, 6, .7, 6))
    s = [rect(-.42, -.40, .42, -.30, .02), rect(-.10, -.32, .10, .10), rect(-.30, -.32, -.22, .08), rect(.22, -.32, .30, .08), ccw(C([(-.52, .30, 1), (-.30, .12), (0, .07), (.30, .12), (.52, .30, 1), (.30, .22), (0, .18), (-.30, .22)], 6))]
    return c.fill(place(s, (c.w / 2, 49), 36), "#e0b84a").line(place(s[4:], (c.w / 2, 49), 36)[0], .5, K, True)


ASAFO = dict(elephant=(R, Y, (("elephant", .56, .40, 52, K, 0), ("man", .24, .36, 34, Y, 0), ("bird", .78, .80, 20, W, 1))),
             crocodile=("#24345f", W, (("crocodile", .52, .30, 62, "#2f7a4a", 0), ("fish", .36, .56, 22, W, 0), ("fish", .62, .60, 22, R, 0), ("fish", .84, .52, 20, Y, 1), ("bird", .80, .80, 24, W, 0))),
             leopard=("#d9ac3c", R, (("leopard", .60, .38, 56, K, 0), ("man", .20, .36, 40, R, 0), ("bird", .80, .82, 20, "#24345f", 0))),
             ship=(W, K, (("ship", .58, .40, 62, R, 0), ("man", .20, .34, 34, K, 0), ("fish", .52, .14, 20, "#24345f", 0), ("fish", .78, .13, 20, "#24345f", 1))),
             tree=("#2f6a40", W, (("tree", .52, .42, 60, Y, 0), ("man", .22, .32, 34, W, 0), ("man", .80, .32, 34, R, 1), ("bird", .82, .80, 22, W, 0))))


@fl(1.5, asafo_crocodile=dict(kind="crocodile"), asafo_leopard=dict(kind="leopard"), asafo_ship=dict(kind="ship"), asafo_tree=dict(kind="tree"))
def asafo(c, kind="elephant"):
    """appliqué company flag of the coast: cut-out figures, chequered border, the union in the corner"""
    g, e, F = ASAFO[kind]
    all_over(c, g)
    n = 22
    for i in range(n):
        for k, q in ((i, rect(i * c.w / n, 0, (i + 1) * c.w / n, 5)), (i + 1, rect(i * c.w / n, 95, (i + 1) * c.w / n, 100))):
            c.fill(q, e if k % 2 else (W if e != W else R))
    for i in range(14):
        c.fill(rect(c.w - 5, 5 + i * 90 / 14, c.w, 5 + (i + 1) * 90 / 14), e if i % 2 else (W if e != W else R))
    jack(c, (0, 64, 46, 100))
    X = dict(ship=[ccw(C([(-.5, -.10, 1), (.5, -.04, 1), (.40, -.32), (-.36, -.32)], 5))] + [rect(x - .012, -.12, x + .012, .5) for x in (-.22, .04, .28)] + [ccw(np.array([(x - .10, y), (x + .13, y), (x + .10, y + .17), (x - .07, y + .17)])) for x in (-.22, .04, .28) for y in (-.02, .20)],
             tree=[rect(-.035, -.5, .035, .1)] + [ellipse((x, y), .15, .11, t) for x, y, t in ((0, .34, 0), (-.2, .22, 20), (.2, .22, -20), (-.27, .03, 30), (.27, .03, -30), (-.09, .1, 0), (.1, .1, 0))])
    for f, x, y, s, k, flip in F:
        q = X.get(f) or (man_figure() if f == "man" else beast(f))
        q = place(q, (x * c.w, y * 100), s, 0, flip)
        c.lay(step(blur(c.mask(q), 5), .02, .12), W if k != W else K), c.fill(q, k)
    return c


@fl(1.5)
def ghana(c):
    return stars(rows(c, (R, Y, "#2f7a4a")), [(75, 50)], 17.5, K)


@fl(1.5, ethiopia_lion=dict(beast_=True), adwa=dict(colors=(R, Y, G)))
def ethiopia(c, colors=(G, Y, R), beast_=False):
    """green, yellow, red; adwa: the order of the 1890s with red on top"""
    rows(c, colors)
    return put(c, lion(staff=True, crowned=True), ["#8a5a1c", "#e8c868", "#8e2420"], .5, .46, 62) if beast_ else c


@fl(1.5)
def zanzibar(c):
    """plain red of Oman and Zanzibar"""
    return all_over(c, "#a01f24")


# ================================================================ Congo, South Africa
@fl(1.5)
def congo_free(c):
    return stars(all_over(c, "#2a4a8a"), [(75, 50)], 26, "#d9b23c")


@fl(1.5)
def congo(c):
    """1960-1963"""
    return stars(stars(all_over(c, "#2a4a8a"), [(80, 50)], 26, "#d9b23c"), [(9, 10 + i * 16) for i in range(6)], 5.5, "#d9b23c")


@fl(1.5)
def congo_1966(c):
    all_over(c, "#3a6aa8")
    c.fill([ccw(np.array([(-8, 0), (22, 0), (158, 100), (128, 100)], float))], Y), c.fill([ccw(np.array([(-1, 0), (15, 0), (151, 100), (135, 100)], float))], R)
    return stars(c, [(26, 74)], 17, Y)


@fl(1.5)
def katanga(c):
    """1960-1963: red and white, green band, three copper crosses"""
    c.fill([np.array([(0, 0), (150, 100), (0, 100)], float)], R), c.fill(thick([(-15, -10), (165, 110)], 13, cap="flat"), "#2f7a4a")
    x = [l for a in (0, 90) for l in place(thick([(0, -.42), (0, .42)], .15, cap="flat") + place([np.array([(-.13, .30), (.13, .30), (.17, .5), (-.17, .5)])]) + place([np.array([(-.13, .30), (.13, .30), (.17, .5), (-.17, .5)])], turn=180), turn=a + 45)]
    return c.fill([ccw(l) for p in ((78, 20), (105, 20), (132, 20)) for l in place(x, p, 23)], "#8a4a2a")


@fl(1.5)
def transvaal(c):
    """Vierkleur"""
    rows(c, (R, W, "#2a4a8a"))
    return c.fill(rect(0, 0, 38, 100), "#2f7a4a")


@fl(1.5)
def orange_free_state(c):
    rows(c, (W, "#cf7a2a") * 3 + (W,))
    for i, k in enumerate((R, W, "#2a4a8a")):
        c.fill(rect(0, 100 - 14.3 * (i + 1), 50, 100 - 14.3 * i), k)
    return c


@fl(1.5)
def south_africa(c):
    """1928-1994"""
    rows(c, ("#cf7a2a", W, "#26396e"))
    d = new(1.5)
    jack(c, (48, 41, 66, 59)), c.fill([rect(68, 41 + i * 2.57, 82, 41 + (i + 1) * 2.57) for i in (0, 2, 4, 6)], W), c.fill([rect(68, 41 + i * 2.57, 82, 41 + (i + 1) * 2.57) for i in (1, 3, 5)], "#cf7a2a"), c.fill(rect(68, 51, 76, 59), "#2a4a8a")
    c.fill(rect(84, 41, 102, 47), "#2a4a8a"), c.fill(rect(84, 53, 102, 59), R), c.fill(rect(84, 41, 89, 59), "#2f7a4a")
    return c


# ================================================================ Persia, Afghanistan, India
def sun_lion(c, x, y, s, k="#c98f2e", line="#5a3a14"):
    put(c, sunface(24, .27), ["#d9ac3c", line], x + .06 * s / c.w, y + .19 * s / 100, s * .78)
    return put(c, lion(sword=True), [k, line, W if k != W else Y], x, y - .06 * s / 100, s)


@fl(1.6)
def persia(c):
    """1907-1979 with lion and sun"""
    return sun_lion(rows(c, ("#2f7a4a", W, R)), .5, .5, 38)


@fl(1.5)
def persia_qajar(c):
    """white, green above, red below"""
    rows(c, ("#2f6a40", W, R), (1, 7, 1))
    return put(sun_lion(c, .5, .44, 66), crown(5), [Y, R], .56, .83, 13)


@fl(1.6, "point", persia_red=dict(field=R))
def persia_old(c, field="#2f5f3c"):
    """Safavid and Afsharid pennant"""
    return sun_lion(hem(all_over(c, field), Y, 4), .36, .5, 56)


@fl(1.4, "point", ghazi_white=dict(field=W, ink="#2f5f3c"), ghazi_black=dict(field=K, ink=W))
def ghazi(c, field="#2f5f3c", ink=W):
    """green cloth of the fighters for the faith"""
    hem(all_over(c, field), ink, 3.5)
    c.fill(place([crescent(.5, .41, .14, turn=90)], (40, 50), 34), ink)
    return c.fill(star(8, 7, 3.4, (40, 56)), ink)


def mosque(k=1):
    q = [rect(-.42, -.32, .42, .08), ccw(C([(-.26, .08, 1), (-.28, .22), (-.12, .36), (0, .46, 1), (.12, .36), (.28, .22), (.26, .08, 1)], 6)), rect(-.52, -.32, -.45, .34), rect(.45, -.32, .52, .34)] + [ccw(np.array([(x - .06, .34), (x + .06, .34), (x, .46)])) for x in (-.485, .485)]
    return [(q, 0), ([rect(x - .06, -.32, x + .06, -.06, .06) for x in (-.28, .28)] + [rect(-.10, -.32, .10, .0, .10)], 1)]


@fl(1.5, afghan_black=dict(colors=(K,)))
def afghanistan(c, colors=(K, R, "#2f6a40")):
    """upright black, red, green with the white emblem of 1930; afghan_black: 1901-1919"""
    uprights(c, colors)
    k = K if len(colors) == 1 else R
    put(c, mosque(), [W, k], .5, .52, 30)
    return c.fill(place(wreath(11, .44, -80, 58, .22, .13), (c.w / 2, 50), 58), W)


@fl(1.6, "swallow", mughal_red=dict(field="#a03a24"))
def mughal(c, field="#4a5f38"):
    """green field with lion and rising sun"""
    hem(all_over(c, field), Y, 4)
    put(c, sunface(28, .30), ["#d9ac3c", "#6a4416"], .42, .60, 58)
    return put(c, lion(), ["#d3a03a", "#5a3a14", Y], .40, .38, 58)


@fl(1.55, "swallow", maratha_red=dict(field="#a83a24"))
def maratha(c, field="#cf6a1e"):
    """Bhagwa, the saffron banner"""
    all_over(c, field)
    return hem(c, "#d9a23a", 1.6)


@fl(1.5, azad_hind=dict(sign="tiger"), congress=dict(sign="wheel"))
def india(c, sign="chakra"):
    rows(c, ("#cf7a2a", W, "#2f7a4a"))
    o = (75, 50)
    if sign == "tiger":
        put(c, lion(kind="tiger"), ["#c98f2e", K, Y], .5, .47, 50, 8)
        return say(say(c, "AZAD", 11, .5, .83, W), "HIND", 11, .5, .16, W)
    if sign == "wheel":
        c.line(circle((66, 48), 10), 1.8, "#26396e", True)
        for a in range(0, 180, 45):
            c.line(turn2(np.array([[-10, 0], [10, 0.]]), a) + (66, 48), 1.0, "#26396e")
        c.line([(66, 38), (92, 38)], 1.8, "#26396e"), c.line([(88, 38), (88, 47)], 1.6, "#26396e"), c.line([(80, 48), (96, 46)], 1.0, "#26396e")
        return c.line([(66, 58), (90, 48)], .7, "#26396e")
    c.line(circle(o, 13.5), 2.0, "#26396e", True), c.fill(circle(o, 2.6), "#26396e")
    for a in range(0, 360, 15):
        c.fill(thick(turn2(np.array([[2, 0], [13, 0.]]), a) + o, [1.0, .45]), "#26396e")
    return c


@fl(1.5)
def company(c):
    """East India Company: thirteen stripes with the union"""
    return jack(rows(c, (R, W) * 6 + (R,)), (0, 46.2, 60, 100))


@fl(1.4)
def rebel_1857(c):
    """green silk with lotus and chapati"""
    hem(all_over(c, "#2f6a40"), Y, 4)
    c.fill(place([leaf(.26)], (52, 52), .01), Y)
    for a in (-62, -38, -15, 15, 38, 62, 0):
        c.fill(place([C([(0, 0, 1), (.16, .24), (.11, .44), (0, .56, 1), (-.11, .44), (-.16, .24)], 6)], (50, 42), 46, a), "#c9788a" if a else "#d99aa8"), c.line(place([C([(0, 0, 1), (.16, .24), (.11, .44), (0, .56, 1), (-.11, .44), (-.16, .24)], 6)], (50, 42), 46, a)[0], .7, "#8e3a4a", True)
    c.fill(circle((104, 52), 14), "#d9c08a"), c.dots([(98, 56), (108, 48), (106, 60), (100, 46), (112, 55)], 1.6, "#9a6a34")
    return c


@fl(1.67, bangladesh=dict(map_=False))
def bangladesh_1971(c, map_=True):
    all_over(c, "#1f5a40"), c.fill(circle((c.w * .45, 50), 33), "#b3282a")
    if map_:
        c.fill(place([C([(-.20, .46), (-.02, .34), (.10, .24), (.30, .28), (.28, .10), (.16, .04), (.30, -.20), (.22, -.44), (.12, -.20), (.0, -.34), (-.22, -.30), (-.24, -.06), (-.34, .10), (-.26, .24)], 4)], (c.w * .45, 50), 44), Y)
    return c


@fl(1.5)
def pakistan(c):
    all_over(c, "#22543a"), c.fill(rect(0, 0, 37, 100), W), c.fill(place([crescent(.5, .44, .14, turn=40)], (92, 48), 60), W)
    return c.fill(star(5, 10, None, (106, 64), 22), W)


# ================================================================ Kazakhs
@fl(1.5, "swallow", kazakh_blue=dict(field="#2f5a8a", ink=Y), kazakh_white=dict(field=W, ink="#2f5a8a"))
def kazakh(c, field="#8e2426", ink=Y):
    """war banner of a sultan: ram's horns and a flaming edge"""
    all_over(c, field), hem(c, ink, 5), hem(c, field, 2.4)
    for t in range(4):
        c.draw(horns(), [ink], np.array([62, 50]) + turn2(np.array([0, 15.5]), t * 90), 29, t * 90)
    c.fill(diamond((62, 50), 9), ink)
    for x in (18, 106):
        c.draw(horns(), [ink], (x, 50), 24, 90 if x < 50 else -90)
    return c


@fl(1.5, alash=dict(field="#7a1f24"))
def kazakh_1916(c, field="#2f6a40"):
    """rebels' banner with moon and star"""
    all_over(c, field), hem(c, W, 3)
    c.fill(place([crescent(.5, .41, .14, turn=20)], (60, 50), 52), W)
    return c.fill(star(5, 9, None, (84, 57)), W)


@fl(2)
def kazakhstan(c):
    all_over(c, "#3f9fb0")
    put(c, sunface(32, .30, False), ["#d9b23c", "#d9b23c"], .5, .60, 56)
    c.fill(place([ccw(C([(0, -.10), (.20, .02), (.46, .20, 1), (.36, -.02), (.20, -.14), (.06, -.20), (0, -.30, 1), (-.06, -.20), (-.20, -.14), (-.36, -.02), (-.46, .20, 1), (-.20, .02)], 6))], (100, 38), 80), "#d9b23c")
    for i in range(9):
        c.draw(horns(), ["#d9b23c"], (8, 6 + i * 11), 9, 90 if i % 2 else -90)
    return c


# ================================================================ Qing
@fl(1.5, qing_old=dict(ratio=1.5, shape="point"))
def qing(c):
    """yellow dragon flag, 1862-1912"""
    all_over(c, "#d3a432")
    return put(c, long_dragon(), ["#3a6a94", "#d9c46a", "#2f7a6a", "#a5242a"], .5, .45, 84, 0, True)


BANNER = dict(yellow=("#d3a432", R), white=(W, R), red=(R, W), blue=("#2a4582", R))
for _k, (_a, _b) in BANNER.items():
    for _e in (None, _b):
        def _f(a=_a, e=_e, k=_k):
            c = all_over(new(1.25), a)
            if e:
                flames(hem(c, e, 7), (a,), 7, 9, .2)
            else:
                flames(c, (shade(a, .72),), 5, 8, .2)
            return put(c, long_dragon(), ["#c98f2e" if k == "blue" else ("#2f5a8a" if k != "red" else "#d9ac3c"), a, "#2f7a6a", "#d9ac3c" if k != "yellow" else R], .5, .47, 66, 0, True)
        FLAGS["banner_" + _k + ("_bordered" if _e else "")] = (_f, 1.25)


@fl(1.3, "point", order=dict(field="#2a4582", edge=Y, text="令"), black_flag=dict(field=K, edge="#3a3a3e", text="令"), green_standard=dict(field="#3f6a44", edge=R, text="勇"), taiping_flag=dict(field="#d3a432", edge=R, text="太平"), black_flag_square=dict(field=K, edge="#3a3a3e", text="令", ratio=1.2, shape=None))
def command(c, field=R, edge=Y, text="令"):
    """Chinese pennant with a flaming edge and a brushed sign"""
    all_over(c, field), hem(c, edge, 5), flames(c, (edge,), 9, 9, .2)
    n = len(text)
    s = 44 if n == 1 else 29
    for i, t in enumerate(text):
        c.fill(brush(t, s, (34, 50 + ((n - 1) / 2 - i) * s * 1.08)), W if field in (K, R, "#2a4582", "#3f6a44") else K)
    return c


@fl(.62, boxer=dict(text="義和團", field="#a5242a", ink="#1a1512"), taiping=dict(text="太平天国", field="#d3a432", ink=R), qing_army=dict(text="大清", field=W, ink="#1a1512"))
def signboard(c, text="練軍", field="#a5242a", ink=W, edge=None):
    """upright banner with a column of characters"""
    all_over(c, field), hem(c, edge or shade(field, .62), 3)
    n = len(text)
    s = min(c.w * .72, 86 / n)
    for i, t in enumerate(text):
        c.fill(brush(t, s, (c.w / 2, 50 + ((n - 1) / 2 - i) * 88 / n)), ink)
    return c


@fl(1.5)
def five_colours(c):
    """China 1912-1928"""
    return rows(c, (R, Y, "#2a4582", W, K))


@fl(1.5)
def china(c):
    """white sun on red, from 1928"""
    all_over(c, R), c.fill(rect(0, 50, 75, 100), "#2a4582")
    q = place([l for l, k in [(sunface(12, .28, False)[0][0], 0)] for l in l], (37.5, 75), 38)
    return c.fill([ccw(l) for l in q], W).line(circle((37.5, 75), 11.6), 1.5, "#2a4582", True)


@fl(1.4)
def wuchang(c):
    """iron-blood flag of 1911"""
    all_over(c, R), c.fill([ccw(star(9, 44, 14, (70, 50)))], K)
    c.dots([(70 + math.cos(math.radians(90 + 40 * i)) * 40, 50 + math.sin(math.radians(90 + 40 * i)) * 40) for i in range(9)] + [(70 + math.cos(math.radians(110 + 40 * i)) * 15, 50 + math.sin(math.radians(110 + 40 * i)) * 15) for i in range(9)], 2.8, Y)
    return c


# ================================================================ Japan
@fl(1.43)
def japan(c):
    return c.fill(circle((c.w / 2, 50), 30), "#a81f28")


@fl(1.2)
def japan_army(c):
    """regimental colour from 1870, sixteen rays"""
    o = np.array([c.w / 2, 50])
    for a in np.arange(0, 360, 22.5):
        c.fill([clip_box(ccw(np.array([o, o + turn2(np.array([120, -11.8]), a), o + turn2(np.array([120, 11.8]), a)])), 0, 0, c.w, 100)], "#a81f28")
    c.fill(circle(o, 22), "#a81f28")
    return hem(c, "#6a2a5a", 3)


@fl(.75)
def shinsengumi(c):
    """red with the sign for sincerity and the white mountain steps"""
    all_over(c, "#a5242a"), c.fill(brush("誠", 50, (c.w / 2, 60)), W)
    n = 5
    return c.fill([ccw(np.array([(i * c.w / n, -1), ((i + 1) * c.w / n, -1), ((i + .5) * c.w / n, 20)])) for i in range(n)], W)


@fl(.45)
def ikki(c):
    """straw mat or old cloth of rising farmers with the small ring (straw: flag("ikki", base="linen"))"""
    all_over(c, "#c2ab78")
    for y in np.arange(0, 100, 1.1):
        c.fill(rect(0, y, c.w, y + .35), "#a08a58")
    for x in (.2, .5, .8):
        c.fill(rect(c.w * x - .35, 0, c.w * x + .35, 100), "#6a5836")
    c.fill(ring((c.w / 2, 74), 13, 8.4), "#1f1a14")
    for i, t in enumerate("平民"):
        c.fill(brush(t, 22, (c.w / 2, 45 - i * 25)), "#1f1a14")
    return c


CLAN = dict(tokugawa=(W, "#26304a"), shimazu=("#26304a", W), takeda=("#a5242a", "#1a1512"), oda=("#d3a432", "#1a1512"), toyotomi=("#a5242a", "#d3a432"), tomoe=(W, "#26304a"), mori=("#26304a", W), hojo=("#d3a432", "#1a1512"), sanada=("#a5242a", "#d3a432"), ashikaga=(W, "#1a1512"), hosokawa=("#1a1512", W),
            maeda=("#26304a", "#d3a432"), date=("#1a1512", "#d3a432"), satake=(W, "#1a1512"), ii=("#a5242a", "#d3a432"), kuroda=("#1a1512", W), chrysanthemum=("#a5242a", "#d3a432"), sakura=(W, "#8e3a4a"), asano=("#6a2a3a", W), komaru=(W, "#1a1512"))
for _k, (_a, _b) in CLAN.items():
    def _n(k=_k, a=_a, b=_b):                                   # tall banner with three crests
        c = all_over(new(.30), a)
        for y in (83, 57, 31):
            crest(c, k, (15, y), 22, b, a)
        return c.fill(rect(0, 0, 30, 9), b)

    def _s(k=_k, a=_a, b=_b):                                   # small flag on the back
        c = all_over(new(.70), a)
        crest(c, k, (35, 58), 52, b, a)
        return c.fill([rect(0, 10, 70, 14), rect(0, 18, 70, 22)], b)
    FLAGS["nobori_" + _k], FLAGS["sashimono_" + _k] = (_n, .30), (_s, .70)


# ================================================================ Vietnam, Java
@fl(1.5, vietnam_nguyen=dict(kind="nguyen"), vietnam_south=dict(kind="south"), viet_cong=dict(kind="cong"), tayson=dict(kind="tayson"))
def vietnam(c, kind="north"):
    if kind == "nguyen":                                        # dragon star flag, 1890-1945
        return rows(c, (Y, R, Y))
    if kind == "south":
        return rows(c, (Y, R, Y, R, Y, R, Y), (6, 1.4, 1.4, 1.4, 1.4, 1.4, 6))
    if kind == "tayson":
        return all_over(c, R).fill(circle((75, 50), 29), Y)
    all_over(c, R)
    if kind == "cong":
        rows(c, (R, "#3a6aa0"))
    return stars(c, [(75, 48)], 30, Y)


@fl(1)
def five_elements(c):
    """square festival and army flag of Vietnam: five colours one in the other, flaming edge"""
    for i, k in enumerate(("#26396e", Y, R, W, "#2f6a40")):
        c.fill(rect(i * 10, i * 10, 100 - i * 10, 100 - i * 10), k)
    flames(c, (R,), 8, 8, .25)
    return c.fill(brush("令", 17, (50, 50)), W)


@fl(1.5, majapahit=dict(n=9))
def indonesia(c, n=2):
    return rows(c, [(R, W)[i % 2] for i in range(n)])


@fl(1.5)
def mataram(c):
    """crossed krisses on red with a white hem"""
    all_over(c, "#8e2426"), hem(c, W, 6)
    for s in (1, -1):
        kr = [ccw(C([(-.02, -.30, 1), (.045, -.16), (.0, -.02), (.05, .12), (.01, .26), (.02, .46, 1), (-.045, .28), (-.01, .12), (-.05, -.02), (-.01, -.16)], 6)), ccw(np.array([(-.13, -.33), (.07, -.33), (.05, -.27), (-.08, -.28)])), ccw(C([(-.03, -.32), (-.05, -.50), (.03, -.56), (.06, -.47), (.03, -.32)], 5))]
        c.fill(place(kr, (75, 50), 74, 38 * s, s < 0), Y)
    return c


@fl(1.5, voc=dict(sign="VOC"))
def netherlands(c, sign=None):
    rows(c, (R, W, "#2a4a8a"))
    if sign:
        c.line([(60, 62), (75, 34), (90, 62)], 5, K), c.line(circle((62, 52), 9), 3, K, True), c.line(circle((88, 52), 9)[4:33], 3, K), say(c, "A", 13, .5, .78, W)
    return c


@fl(1.4)
def peta(c):
    m = MARKS["peta"](140.0)
    return paste(c, m, .5, .5, 100.8)


# ================================================================ Maori, Tlingit, Alaska
@fl(1.7)
def united_tribes(c):
    """New Zealand 1834"""
    big_cross(c, R, 20)
    x = c.w / 2 - 10
    c.fill(rect(0, 60, x, 100), "#2a4a7a"), big_cross(c, K, 9, box=(0, 60, x, 100)), big_cross(c, R, 7, box=(0, 60, x, 100))
    return stars(c, [(x * a, 60 + 40 * b) for a in (.22, .78) for b in (.25, .77)], 6, W, 8)


@fl(1.9)
def kingitanga(c):
    """Maori King Movement: cross, stars and moon on red"""
    all_over(c, "#9e2428"), hem(c, W, 3)
    c.fill([ccw(l) for l in place(cross_shape("latin", .16), (38, 54), 62)], W), c.fill(place([crescent(.5, .41, .14, turn=20)], (92, 50), 42), W)
    return stars(c, [(132, 72), (146, 48), (132, 26)], 9, W, 6)


@fl(1.8, "swallow", pai_marire_white=dict(field=W, ink="#9e2428"), pai_marire_yellow=dict(field="#d3a432", ink="#9e2428", kind=1), pai_marire_long=dict(kind=1, ratio=3.2, shape="point"))
def pai_marire(c, field="#9e2428", ink=W, kind=0):
    """flags of the niu masts of 1864-66: crosses, moons, stars"""
    all_over(c, field), hem(c, ink, 3.5)
    if kind:
        c.fill(rect(0, 44, c.w, 56), ink), c.fill(circle((40, 50), 26), ink), c.fill(place([crescent(.5, .42, .15)], (38, 50), 40), field)
        return stars(c, [(86, 76), (86, 24), (116, 74)], 8, ink, 5)
    c.fill([ccw(l) for l in place(cross_shape("greek", .2), (34, 50), 46)], ink), c.fill(place([crescent(.5, .40, .15, turn=0)], (80, 50), 42), ink)
    return stars(c, [(122, 72), (122, 28), (106, 50)], 8.5, ink, 6)


@fl(2)
def new_zealand(c):
    all_over(c, B), jack(c, (0, 50, 100, 100))
    P = [(150, 80), (150, 22), (133, 56), (165, 61)]
    return stars(stars(c, P, 9, W), P, 6.6, R)


@fl(1.4, tlingit_raven=dict(kind="raven"), tlingit_eagle=dict(kind="eagle"), tlingit_whale=dict(kind="whale"))
def tlingit(c, kind="bear"):
    """crest banner of a clan house"""
    all_over(c, "#1f2740"), hem(c, R, 9)
    return put(c, crest_layers(kind), [K, R, W, "#3f7f7a"], .5, .49, 6.4)


@fl(1.5)
def russian_america(c):
    """Russian-American Company 1806"""
    rows(c, (W, "#2a4582", R), (2, 1, 1))
    return put(c, eagle(2, orb=True), [K, Y, Y, R], .30, .76, 34)


@fl(1.41)
def alaska(c):
    all_over(c, "#22356a")
    return stars(stars(c, [(24, 53), (38, 47), (49, 40), (60, 33), (62, 18), (82, 20), (84, 37)], 5.2, Y), [(118, 82)], 9, Y)


# ================================================================ United States
def star_places(n):
    if n == 13:
        return [(.5 + math.cos(a) * .32, .5 + math.sin(a) * .36) for a in np.arange(13) * 2 * np.pi / 13 + np.pi / 2]
    R_ = {15: (3, 3, 3, 3, 3), 34: (7, 7, 6, 7, 7), 35: (7, 7, 7, 7, 7), 38: (8, 7, 8, 7, 8), 45: (8, 7, 8, 7, 8, 7), 48: (8,) * 6}[n]
    m = max(R_)
    return [((j + .5 + (.5 if k < m or (n == 15 and i % 2) else 0)) / (m + (.5 if n == 15 else 0)), 1 - (i + .5) / len(R_)) for i, k in enumerate(R_) for j in range(k)]


@fl(1.7, usa13=dict(n=13), usa15=dict(n=15), usa34=dict(n=34), usa35=dict(n=35), usa38=dict(n=38), usa45=dict(n=45))
def usa(c, n=48):
    """stars by years: 13 from 1777, 15 from 1795, 34 from 1861, 35 from 1863, 38 from 1877, 45 from 1896, 48 from 1912 to 1959"""
    k = 15 if n == 15 else 13
    rows(c, [(R, W)[i % 2] for i in range(k)])
    x, y0 = c.w * .40, 100 - 100 * (7 if n != 15 else 8) / k
    c.fill(rect(0, y0, x, 100), B)
    return stars(c, [(x * a, y0 + (100 - y0) * b) for a, b in star_places(n)], {13: 4.6, 15: 5.4}.get(n, 3.5), W)


@fl(1.5, "swallow")
def guidon(c):
    """cavalry, 1862-1885: stars in two rings"""
    rows(c, [(R, W)[i % 2] for i in range(13)]), c.fill(rect(0, 46.1, 72, 100), B)
    o = np.array([36, 73])
    P = [o + (math.cos(a) * 28, math.sin(a) * 21) for a in np.arange(19) * 2 * np.pi / 19] + [o + (math.cos(a) * 17, math.sin(a) * 12.5) for a in np.arange(12) * 2 * np.pi / 12] + [(5, 95), (67, 95), (5, 51), (67, 51)]
    return stars(c, P, 3.1, Y)


@fl(1.25, us_cavalry=dict(field="#a5722a", text="CAVALRY"))
def us_infantry(c, field="#24345f", text="INFANTRY"):
    """regimental colour with the eagle"""
    all_over(c, field)
    put(c, eagle(1, False), ["#6a4a2a", "#d9b27a", Y, R], .5, .50, 62)

    def f(o, s):
        c.fill(rect(o[0] - s, o[1] - s, o[0] + s, o[1] + s), W), c.fill([rect(o[0] + (i - 6.5) * s * .066, o[1] - s, o[0] + (i - 5.5) * s * .066, o[1] + s) for i in range(1, 13, 2)], R), c.fill(rect(o[0] - s, o[1] + s * .22, o[0] + s, o[1] + s), B)
    shield(c, .5, .47, 22, f, "#6a4a2a", .03)
    q = C([(18, 24, 1), (34, 16), (62, 13), (90, 16), (107, 24, 1), (104, 12), (90, 5), (62, 3), (34, 5), (21, 12)], 7)
    c.fill([ccw(q)], R), say(c, text, 6, .5, .09, W)
    return stars(c, [(62.5 + math.cos(a) * 44, 58 + math.sin(a) * 34) for a in np.linspace(.35, np.pi - .35, 17)], 2.4, W)


@fl(1.5)
def gadsden(c):
    """rattlesnake of the marines and militia, 1775"""
    all_over(c, "#d3a432")
    q = C([(52, 34), (72, 27), (98, 30), (98, 40), (74, 41), (56, 46), (60, 54), (84, 53), (92, 60), (80, 66), (68, 64), (66, 72), (74, 78)], 8, False)
    w = np.interp(np.linspace(0, 1, len(q)), [0, .15, .7, 1], [1.5, 5, 5, 3.4])
    c.fill(thick(q, w + 1.2), K), c.fill(thick(q, w), "#8a8a4a"), c.fill([l for i in range(6, len(q) - 4, 5) for l in thick([q[i], q[i + 1]], w[i] * .9)], "#4a4a2a")
    c.fill(ellipse((77, 80), 5, 3, 20), "#8a8a4a"), c.dots([(78, 81)], .7, K), c.line([(81, 82), (86, 84)], .6, R), c.dots([(50 - i * 2, 34.5 + i * .6) for i in range(4)], 1.6, "#5a4a2a")
    return say(c, "DONT TREAD ON ME", 7, .5, .11, K)


# ================================================================ Mexico, Colombia, Peru, Brazil, Chile
def mexico_arms(c, x, y, s, k="#6a4a26", crown_=False):
    o = np.array([x * c.w, y * c.h])
    q = lambda l: [ccw(p) for p in place(l, o, s)]
    c.fill(q(wreath(12, .42, -88, 10, .24, .13)), "#3f6a3c"), c.fill(q([ellipse((0, -.33), .26, .07)]), "#4a7f9a"), c.fill(q([ellipse((0, -.29), .13, .06)]), "#8a7a5a")
    c.fill(q([ellipse(p, a, b, t) for p, a, b, t in (((0, -.18), .055, .09, 0), ((-.10, -.10), .045, .075, 35), ((.10, -.10), .045, .075, -35), ((.18, -.02), .035, .055, -20), ((-.18, -.02), .035, .055, 20))]), "#4f7a44"), c.dots(place([np.array([(-.21, .05), (.21, .05), (-.15, .0), (.15, .0)])], o, s)[0], s * .016, R)
    c.draw(eagle(1, False, turn=1), [k, shade(k, 1.7), Y, R], o + (0, s * .16), s * .66)
    c.fill(q(thick(C([(-.10, .30), (-.20, .24), (-.12, .14), (-.24, .06), (-.14, -.02), (-.05, -.06)], 7, False), np.linspace(.035, .010, 36))), "#5f7a3a")
    return put(c, crown(5), [Y, R], x, y + .50 * s / 100, s * .2) if crown_ else c


@fl(1.5, mexico_empire=dict(crown_=True))
def mexico(c, crown_=False):
    return mexico_arms(uprights(c, ("#2f6a40", W, R)), .5, .48, 46, crown_=crown_)


@fl(1.5, trigarante_pennant=dict(ratio=2, shape="swallow"))
def trigarante(c):
    """Army of the Three Guarantees 1821: slanting white, green, red with stars and crown"""
    q = 1.5 * c.w / 1.5 / 3
    s = c.w / 2
    c.fill([clip_box(ccw(np.array([(-300, -300 + 40), (300, 300 + 40), (300, 900), (-300, 900)], float) * 1.0), 0, 0, c.w, 100)], W)
    a, b = c.w * .22, c.w * .22 + c.w * .40
    c.fill([clip_box(ccw(np.array([(a - 100, -100), (b - 100 + 0, -100), (b + 200, 200), (a + 200, 200)], float) - (0, 0)), 0, 0, c.w, 100)], "#2f6a40")
    c.fill([clip_box(ccw(np.array([(b - 100, -100), (600, -100), (600, 200), (b + 200, 200)], float)), 0, 0, c.w, 100)], R)
    stars(c, [(c.w * .16, 72)], 8, Y, 6), stars(c, [(c.w * .5, 50 - 24)], 8, Y, 6), stars(c, [(c.w * .84, 28)], 8, Y, 6)
    return put(c, crown(5), [Y, R], .52, .60, 24)


@fl(1.2, zapata=dict(top="VIVA ZAPATA", low="TIERRA Y LIBERTAD", field=W), cristero=dict(top="VIVA CRISTO REY", low="Y SANTA MARIA DE GUADALUPE", field=W, three=True, ratio=1.5))
def guadalupe_banner(c, top="VIVA LA RELIGION", low="Y MUERA EL MAL GOBIERNO", field="#d9c9a4", three=False):
    """Our Lady of Guadalupe: Hidalgo 1810, Zapata 1911, the Cristeros 1926 (on the tricolour)"""
    uprights(c, ("#2f6a40", W, R)) if three else hem(all_over(c, field), "#8e2a2c" if top[5] != "Z" else "#2f6a40", 3)
    paste(c, MARKS["guadalupe"](46.0), .5, .52, 68 if not three else 58)
    k = "#3a1f1a" if not three else "#1f1a18"
    h = min(6.6, c.w * .9 / max(len(top), 1) / .80)
    say(c, top, h, .5, .925 if not three else .90, k), say(c, low, min(6, c.w * .9 / len(low) / .80), .5, .09 if not three else .12, k)
    return c


@fl(1.3)
def morelos(c):
    """Morelos 1812: chequered hem, crowned eagle on a bridge"""
    n = 26
    for i in range(n):
        for j in range(20):
            if i in (0, 1, n - 1, n - 2) or j in (0, 1, 18, 19):
                c.fill(rect(i * c.w / n, j * 5, (i + 1) * c.w / n, j * 5 + 5), "#5f8ab0" if (i + j) % 2 else W)
    mexico_arms(c, .5, .54, 58, crown_=True)
    c.fill([rect(40, 20, 90, 27)] + [rect(42 + i * 17, 13, 49 + i * 17, 21) for i in range(3)], "#9a8a6a")
    return c


def bolivar(c, x, y, s):
    """crossed horns of plenty with the bundle of rods"""
    o = (x * c.w, y * c.h)
    for f in (0, 1):
        c.fill([ccw(l) for l in place(thick(C([(-.05, -.28), (-.22, -.18), (-.30, .02), (-.22, .16)], 7, False), np.linspace(.03, .17, 22)), o, s, 0, f)], "#c98f2e")
        c.dots(place([np.array([(-.24, .24), (-.17, .27), (-.10, .22), (-.27, .17), (-.13, .15)])], o, s, 0, f)[0], s * .04, (R, "#3f7a44")[f])
    c.fill(place([rect(-.045, -.30, .045, .40)], o, s), "#8a5a2a"), c.fill(place([ccw(C([(.04, .22), (.15, .30), (.16, .16), (.04, .16)], 5))], o, s), W)
    return c.fill(place(wreath(10, .46, -84, 40, .24, .13), o, s), "#3f7a44")


@fl(1.5, colombia=dict(arms=False), venezuela=dict(arms=False, n=7, weights=(1, 1, 1)))
def gran_colombia(c, arms=True, n=0, weights=(2, 1, 1)):
    """yellow, blue, red with horns of plenty; venezuela: seven stars, privateers and army of 1817"""
    rows(c, (Y, "#2a4582", R), weights)
    if n:
        stars(c, [(75 + math.cos(a) * 24, 38 + math.sin(a) * 20) for a in np.linspace(.15, np.pi - .15, n)], 4, W)
    return bolivar(c, .5, .52, 44) if arms else c


@fl(1.5)
def peru(c):
    """1825: upright bands with the shield"""
    uprights(c, (R, W, R))

    def f(o, s):
        c.fill(rect(o[0] - s, o[1], o[0], o[1] + s), SKY), c.fill(rect(o[0], o[1], o[0] + s, o[1] + s), W), c.fill(rect(o[0] - s, o[1] - s, o[0] + s, o[1]), R)
        v = [ccw(C([(-.30, .02), (-.05, .06), (.20, .04), (.24, -.10), (-.02, -.12), (-.26, -.12)], 5))] + thick([(-.24, .0), (-.32, .28), (-.42, .27)], [.12, .08, .06]) + [rect(x, -.42, x + .05, -.05) for x in (-.24, -.14, .10, .18)]
        c.fill(place(v, o + (-s * .20, s * .24), s * .40), "#a06a34"), c.fill([rect(o[0] + s * .19, o[1] + s * .06, o[0] + s * .23, o[1] + s * .26)], "#6a4a2a"), c.fill(place([ellipse((0, 0), .11, .09), ellipse((-.06, .06), .08, .06), ellipse((.06, .06), .08, .06)], o + (s * .21, s * .30), s), "#3f7a44")
        c.fill(place(thick(C([(.22, .12), (.02, .10), (-.14, -.04), (-.20, -.16)], 6, False), np.linspace(.20, .03, 19)), o + (0, -s * .22), s * .8), Y), c.dots([o + (s * a, -s * b) for a, b in ((.20, .08), (.26, .14), (.24, .02))], s * .035, "#d9b23c")
    shield(c, .5, .48, 30, f, "#8a5a1c")
    c.fill(place(wreath(11, .46, -84, 58, .22, .14), (75, 50), 48), "#3f7a44")
    return c.fill([l for l in thick(place([circle((0, 0), .5)], (75, 71), 9)[0], 1.6, True)], "#3f7a44")


@fl(1.5)
def peru_1820(c):
    """San Martin's first flag"""
    all_over(c, W), c.fill([np.array([(0, 0), (75, 50), (0, 100)], float), np.array([(150, 0), (150, 100), (75, 50)], float)], R)
    c.fill([ellipse((75, 50), 21, 25)], SKY), put(c, sunface(20, .30), [Y, "#8a5a1c"], .5, .56, 28), c.fill([ccw(C([(54.5, 44), (64, 50), (72, 45), (80, 51), (88, 46), (95.4, 44), (90, 32), (75, 25), (60, 32)], 6))], "#6a5a4a")
    c.line(ellipse((75, 50), 21, 25), 1.4, Y, True)
    return c.fill(place(wreath(11, .5, -82, 60, .22, .13), (75, 50), 60), "#3f7a44")


@fl(1.5)
def peru_bolivia(c):
    """Confederation 1836-1839"""
    all_over(c, R), c.fill(place(wreath(12, .48, -86, 50, .22, .12), (75, 48), 76), "#3f7a44")
    for i, (x, k, s) in enumerate(((53, Y, "sun"), (75, "#3f7a44", "llama"), (97, W, "sun"))):
        c.fill(ellipse((x, 50), 10.5, 14), k), c.line(ellipse((x, 50), 10.5, 14), 1.2, Y if k != Y else "#8a5a1c", True)
        put(c, sunface(16, .3), [Y if k != Y else "#a5722a", "#7a4a14"], x / c.w, .54, 14)
    return c


def brazil_ground(c):
    all_over(c, "#2f7a44")
    return c.fill([ccw(np.array([(12, 50), (c.w / 2, 8.5), (c.w - 12, 50), (c.w / 2, 91.5)], float))], "#d9b23c")


@fl(1.43)
def brazil_empire(c):
    """1822-1889: green shield, sphere, cross of Christ, crown, coffee and tobacco"""
    brazil_ground(c)
    x = c.w / 2
    for s in (1, -1):
        st = C([(x + s * 2, 21), (x + s * 17, 27), (x + s * 23, 45), (x + s * 20, 62)], 8, False)
        c.line(st, .9, "#3f5a2c")
        for i in range(2, len(st) - 1, 3):
            for d in (35, -35):
                a = math.degrees(math.atan2(*(st[i + 1] - st[i - 1])[::-1])) - 90 + d
                c.fill(place([leaf(.26)], st[i] + turn2(np.array([0, 3.4]), a), 8, a), "#3f7a3c")
        c.dots(st[4::4] + (s * 1.5, 0), 1.1, R if s > 0 else "#c9788a")

    def f(o, s):
        c.fill(rect(o[0] - s, o[1] - s, o[0] + s, o[1] + s), "#2f7a44"), c.line(circle(o, s * .27), s * .10, "#2a4a8a", True)
        stars(c, [o + (math.cos(a) * s * .27, math.sin(a) * s * .27) for a in np.arange(19) * 2 * np.pi / 19], s * .022, W)
        c.fill([ccw(l) for l in place(cross_shape("patee", .24), o, s * .44)], R), c.line(circle(o, s * .15), s * .025, Y, True), c.line(ellipse(o, s * .15, s * .055, 25), s * .022, Y, True), c.line(ellipse(o, s * .055, s * .15, 0), s * .018, Y, True), c.line([o - (0, s * .19), o + (0, s * .19)], s * .018, Y)
    shield(c, .5, .47, 38, f)
    return put(c, crown(5), [Y, R], .5, .745, 20)


@fl(1.43)
def brazil(c):
    brazil_ground(c)
    o = np.array([c.w / 2, 50])
    c.fill(circle(o, 23.5), "#26396e")
    r = np.random.default_rng(6)
    S = [(-.62, .10), (-.42, -.20), (-.20, -.36), (.0, -.30), (.0, -.62), (.16, -.46), (-.14, -.50), (.30, -.30), (.45, -.40), (.55, -.18), (.40, -.10), (-.55, -.42), (-.36, -.60), (.28, -.68), (.0, -.82), (.62, .02), (-.70, -.10), (.70, -.32), (-.10, -.12), (.20, .52)]
    stars(c, [o + np.array(p) * 23.5 for p in S], 1.15, W)
    t = np.linspace(-1, 1, 40)
    f = lambda q: np.stack([o[0] + q * 24.5, 50 + 9.5 - 9.5 * (q + .55) ** 2 * .72], 1)
    band = [clip for clip in thick(f(t), 5.6, cap="flat")]
    m = c.mask(band) * c.mask(circle(o, 23.5))
    c.lay(m, W)
    w = word("ORDEM E PROGRESSO", 3.1, width=.56)
    lo, hi = min(l[..., 0].min() for l in w), max(l[..., 0].max() for l in w)
    q = lambda l: (lambda u, v: np.stack([o[0] + u * 24.5, 50 + 9.5 - 9.5 * (u + .55) ** 2 * .72 + v - 1.55], -1))((l[..., 0] - (lo + hi) / 2) / (hi - lo) * 1.72 - .02, l[..., 1])
    return c.fill([q(l) for l in w], "#2f7a44")


@fl(1.5)
def chile(c):
    rows(c, (W, R)), c.fill(rect(0, 50, 50, 100), "#26396e")
    return stars(c, [(25, 75)], 15, W)


@fl(1.5, mapuche_red=dict(field="#8e2426"))
def mapuche(c, field="#2a4a7a"):
    """star of Arauco (guñelve)"""
    all_over(c, field)
    return c.fill([ccw(star(8, 42, 19, (75, 50)))], W)


@fl(1.5)
def argentina(c):
    return put(rows(c, (SKY, W, SKY)), sunface(16, .30), [Y, "#8a5a1c"], .5, .5, 26)


# ================================================================ all the rest
@fl(1.5)
def un(c):
    all_over(c, "#6fa3cc")
    globe(c, np.array([75, 53]), 21)
    return c.fill(place(wreath(12, .37, -82, 50, .20, .11), (75, 51), 78), W)


@fl(1.25)
def red_cross(c):
    return c.fill([rect(c.w / 2 - 10, 20, c.w / 2 + 10, 80), rect(c.w / 2 - 30, 40, c.w / 2 + 30, 60)], R)


for _k, _a in dict(white=W, black=K, red=R, blue=B, yellow=Y, green=G, orange="#cf6a1e").items():
    FLAGS[_k] = ((lambda a=_a: all_over(new(1.4), a)), 1.4)
