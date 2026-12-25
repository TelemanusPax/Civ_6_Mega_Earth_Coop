"""Cloth of the Ottomans, Persia, India, Central Asia, China, Japan, Java, Vietnam: ikat, brocade, damask, batik, dyed and printed patterns. One repeat per painter as a Canvas (cm)."""
from .textile_canvas import *
from .textile_weave import cols, spun, ribs, tiled, woven_bands, stitch
from .textile_print import cloth_grain, bleed, crackle
PAT, ALIAS = {}, {}
C = curve


def pat(base="silk", **alias):
    def deco(f):
        k = f.__name__.rstrip("_")
        PAT[k] = (f, base)
        for a, o in alias.items():
            ALIAS[a] = (k, o)
        return f
    return deco


def half_drop(c, layers, pal, nx, ny, scale, flip=False, off=(0, 0), **kw):
    """motif in rows, every second column moved up by half a step"""
    for i in range(nx):
        for j in range(ny):
            c.draw(layers, pal, ((i + .5) * c.w / nx + off[0], (j + .25 + .5 * (i % 2)) * c.h / ny + off[1]), scale, 0, flip and i % 2 == 1, **kw)
    return c


# ================================================================ motifs: [(shape, colour key), ...], about 1 high round the origin
def tulip(k=(0, 1, 2)):
    side = [C([(0, -.42, 1), (.24, -.30), (.32, 0), (.27, .28), (.40, .50, 1), (.17, .36), (.06, .05)], 7)]
    mid = C([(0, -.42, 1), (.15, -.12), (.12, .22), (0, .52, 1), (-.12, .22), (-.15, -.12)], 7)
    return [(both(side), k[0]), (mid, k[1]), (thick([(0, -.25), (0, .2)], [.07, .01]), k[2])]


def carnation(k=(0, 1, 2), n=7):
    fan = []
    for a in np.linspace(14, 166, n):
        t = np.radians([a - 11, a - 7, a - 3.5, a, a + 3.5, a + 7, a + 11])
        r = np.array([.42, .52, .46, .54, .46, .52, .42])
        fan.append(ccw(np.concatenate([[[0, -.12]], np.stack([np.cos(t) * r, np.sin(t) * r - .02], 1)])))
    ribs_ = [q for a in np.linspace(24, 156, n - 1) for q in thick([(0, -.08), (math.cos(math.radians(a)) * .40, math.sin(math.radians(a)) * .40)], [.05, .02])]
    cup = C([(-.10, -.06), (.10, -.06), (.15, -.30), (0, -.44), (-.15, -.30)], 6)
    return [(fan, k[0]), (ribs_, k[1]), (cup, k[2])]


def rosebud(k=(0, 1, 2), n=8):
    """round open flower"""
    p = rosette([C([(0, 0, 1), (.13, .22), (.14, .40), (0, .48), (-.14, .40), (-.13, .22)], 6)], n)
    return [(p, k[0]), (rosette(thick([(0, .12), (0, .36)], [.05, .01]), n), k[1]), (circle((0, 0), .14), k[1]), (circle((0, 0), .08), k[2])]


def saz(k=(0, 1)):
    """long toothed leaf bent to the right"""
    a = C([(-.05, -.5, 1), (.16, -.34), (.10, -.24, 1), (.24, -.12), (.15, -.02, 1), (.28, .12), (.18, .20, 1), (.24, .34), (.10, .52, 1), (-.02, .25), (-.12, -.05), (-.12, -.3)], 5)
    return [(a, k[0]), (thick(C([(-.05, -.46), (.02, -.1), (.08, .2), (.10, .46)], 8, False), [.03] * 17 + [.02] * 8), k[1])]


def leaf(w=.22):
    return C([(0, -.5, 1), (w, -.12), (w * .7, .22), (0, .5, 1), (-w * .7, .22), (-w, -.12)], 7)


def boteh_shape():
    return C([(-.05, -.5), (.24, -.40), (.33, -.12), (.22, .14), (.02, .30), (-.10, .42), (-.27, .47), (-.36, .36), (-.24, .33), (-.20, .18), (-.32, -.02), (-.36, -.24), (-.26, -.42)], 8)


def ogee(w=.36, h=.5, tip=.0):
    """pointed oval"""
    return C([(0, h, 1), (w * .42, h * .62), (w, h * .16), (w * .92, -h * .26), (w * .40, -h * .74), (0, -h, 1), (-w * .40, -h * .74), (-w * .92, -h * .26), (-w, h * .16), (-w * .42, h * .62)], 8)


# ================================================================ Central Asia
def feather_warp(c, amp=1.0, bundle=.10, seed=0, soft=.12):
    """ikat: the dyed warp threads slip, so every upright edge is ragged"""
    r = np.random.default_rng(seed)
    n = max(8, int(c.w / bundle))
    a = r.normal(0, 1, n) * .55 + blur(r.normal(0, 1, n)[:, None], 2, (0,))[:, 0] * .9
    s = np.interp(np.arange(c.W) / c.W * n, np.arange(n) + .5, a, period=n)
    k = np.floor(np.arange(c.W) / c.W * n * 1.0).astype(int) % n
    s = (.35 * s + .65 * a[k]) * amp * c.ky
    j = np.round(np.arange(c.H)[:, None] + s[None]).astype(int) % c.H
    c.img = np.take_along_axis(c.img, np.repeat(j[..., None], 3, 2), 0)
    c.img = blur(c.img, soft * c.ky, (0,))
    return c


@pat("silk", ikat_blue=dict(colors=("#24407c", "#e6dcc6", "#a3251f", "#d9a63a", "#17181d")), ikat_yellow=dict(colors=("#d2a032", "#7a1f2a", "#e6dcc6", "#24407c", "#17181d")), ikat_green=dict(colors=("#1f5a48", "#e6dcc6", "#a3251f", "#d9a63a", "#17181d")), ikat_white=dict(colors=("#e2d8c2", "#a3251f", "#24407c", "#d9a63a", "#17181d")))
def ikat(colors=None, size=38, kind=0, seed=1):
    """abr silk of Bukhara and the steppe: large mirrored ovals, combs and horns with feathered edges. kind 0..2 changes the figures"""
    g, w, b, y, k = cols(colors, "#8e1b23", "#e6dcc6", "#24407c", "#d9a63a", "#17181d")[:5]
    h = size * 1.35
    c = Canvas(size, h, 16, g)
    mid, S = size / 2, size
    def nest(o, rx, ry, *q):
        for i, e in enumerate(q):
            f = 1 - i / len(q)
            c.fill(ellipse(o, rx * f, ry * f), e)
    for x, yy in ((mid, h * .25), (0, h * .75)):
        if kind % 3 == 0:                                       # great pomegranates under crescents, amulets between them
            c.fill(place(C([(-.5, -.02, 1), (-.40, -.30), (0, -.44), (.40, -.30), (.5, -.02, 1), (.30, -.18), (0, -.27), (-.30, -.18)], 7), (x, yy + h * .02), (S * .74, h * .50)), k)
            c.fill(place(C([(-.45, -.09, 1), (-.36, -.30), (0, -.41), (.36, -.30), (.45, -.09, 1), (.28, -.23), (0, -.31), (-.28, -.23)], 7), (x, yy + h * .02), (S * .74, h * .50)), y)
            nest((x, yy + h * .03), S * .235, h * .165, k, w, b, w, y, g, w)
            for s in (1, -1):
                c.fill(ellipse((x + s * S * .33, yy + h * .085), S * .050, h * .060), k), c.fill(ellipse((x + s * S * .33, yy + h * .085), S * .035, h * .045), w), c.fill(ellipse((x + s * S * .33, yy + h * .085), S * .018, h * .024), b)
            q = np.array([(-.5, 0), (.5, 0), (0, 1)], float)
            for f, e in ((1, k), (.80, w), (.52, b)):
                c.fill([q * (S * .22 * f, h * .13 * f) + (x, yy + h * .205 + h * .012 * (1 - f))], e)
            for i in range(5):
                c.line([(x + (i - 2) * S * .042, yy + h * .200), (x + (i - 2) * S * .042, yy + h * .180)], S * .014, y if i % 2 else w)
        elif kind % 3 == 1:                                     # stepped rhombs with combs
            for i, e in enumerate((k, w, b, w, y, g, k)):
                c.fill(diamond((x, yy), S * .78 * (1 - i * .145), h * .46 * (1 - i * .145)), e)
            for s in (1, -1):
                for t in (1, -1):
                    for j in range(6):
                        c.line([(x + s * S * (.10 + j * .045), yy + t * h * (.215 - j * .026)), (x + s * S * (.10 + j * .045), yy + t * h * (.250 - j * .026))], S * .018, w if j % 2 else y)
        else:                                                   # pairs of cones with rings between
            for s in (1, -1):
                for f, e in ((1, k), (.88, w), (.66, b if s > 0 else y), (.34, w), (.18, k)):
                    c.fill(place(boteh_shape(), (x + s * S * .155, yy), (h * .30 * f, h * .42 * f), 0, s > 0), e)
        for s in (1, -1):
            c.fill(ellipse((x + s * S * .25, yy + h * .25), S * .070, h * .055), k), c.fill(ellipse((x + s * S * .25, yy + h * .25), S * .054, h * .043), w), c.fill(ellipse((x + s * S * .25, yy + h * .25), S * .030, h * .025), y if s > 0 or kind else b)
        if kind:
            nest((x, yy + h * .25), S * .045, h * .05, k, w, y)
    feather_warp(c, .62, .16, seed)
    c.img = spun(c.img, 2, True, .05, seed)
    c.gl = np.full((c.H, c.W), .45, F4)
    return c


def horns(k=0):
    """koshkar muiiz: the double ram's horn of the steppe, 1 wide"""
    s = [thick(C([(0, -.48), (.015, -.20), (.10, .02), (.30, .10), (.43, -.04), (.36, -.20), (.24, -.16), (.25, -.06)], 9, False), np.concatenate([np.linspace(.13, .105, 40), np.linspace(.105, .07, 24)]))]
    return [(both(s[0]), k), (C([(0, .02, 1), (.11, .18), (0, .42, 1), (-.11, .18)], 7), k)]


@pat("felt", kazakh_blue=dict(colors=("#23365f", "#e2d6ba", "#a3251f")), kazakh_velvet=dict(colors=("#5a1420", "#d6ab4a", "#d6ab4a"), base="velvet"), kazakh_white=dict(colors=("#ddd3bc", "#7a1f22", "#2b4a7a")))
def kazakh(colors=None, size=26, gold=False):
    """steppe ornament of ram's horns, cut from felt or stitched in gold on velvet: four horns in each square, turned towards each other"""
    g, a, b = cols(colors, "#8e1f22", "#e2d6ba", "#1d1a1c")[:3]
    c = Canvas(size, size, 22, g)
    s = size / 2
    for i in range(2):
        for j in range(2):
            o = np.array([(i + .5) * s, (j + .5) * s])
            for t in range(4):
                c.draw(horns(), [a], o + turn2(np.array([0, s * .245]), t * 90), s * .50, t * 90, hi=1)
            c.fill(diamond(o, s * .13), b, hi=1)
            for t in range(4):
                c.fill(diamond(o + turn2(np.array([s * .5, 0]), t * 90), s * .12, s * .12), b, hi=1)
            for t in range(4):
                p = turn2(np.array([s * .5, s * .5]), t * 90) + o
                c.line(turn2(np.array([[-.5, 0], [.5, 0]]) * s * .30, 45 + t * 90) + p, s * .035, b, hi=1)
    c.hi = blur(c.hi, 2)
    return cloth_grain(c, .03)


@pat("felt", kazakh_border_gold=dict(colors=("#5a1420", "#d6ab4a", "#d6ab4a"), base="velvet"))
def kazakh_border(colors=None, height=8):
    """border of running horns, for T.border() and trims"""
    g, a, b = cols(colors, "#8e1f22", "#e2d6ba", "#1d1a1c")[:3]
    w = height * 1.1
    c = Canvas(w, height, 30, g)
    c.draw(horns(), [a], (w / 2, height * .47), height * .72, 0, hi=1)
    c.draw(horns(), [a], (0, height * .53), height * .72, 180, hi=1)
    for y in (.045, .955):
        c.fill(rect(0, (y - .022) * height, w, (y + .022) * height), a, hi=1)
        c.fill(rect(0, (y - .045) * height, w, (y - .03) * height) if y > .5 else rect(0, (y + .03) * height, w, (y + .045) * height), b)
    c.hi = blur(c.hi, 2)
    return c


@pat("cotton")
def suzani(colors=None, size=44):
    """Bukhara embroidery: large red flower discs in rings of leaves, on cream cotton"""
    g, r, d, b, y = cols(colors, "#ddd0b0", "#a3281f", "#5a1a20", "#2c4a5e", "#c99a3c")[:5]
    c = Canvas(size, size, 20, g)
    for o, s in (((size * .25, size * .25), 1), ((size * .75, size * .75), 1), ((size * .75, size * .25), .55), ((size * .25, size * .75), .55)):
        R = size * .19 * s
        c.fill(place(rosette([C([(0, .30, 1), (.17, .62), (0, 1, 1), (-.17, .62)], 6)], 14), o, R * 1.18), b, hi=1)
        for q, e in ((.82, d), (.70, r), (.42, y), (.34, d), (.22, r)):
            c.fill(circle(o, R * q), e, hi=1)
        c.fill(place(rosette([C([(0, .36, 1), (.10, .52), (0, .68, 1), (-.10, .52)], 6)], 12), o, R), y, hi=1)
    for o in ((.25, .25), (.75, .75), (.75, .25), (.25, .75)):  # winding stems with leaves from disc to disc
        for d in (0, 90, 180, 270):
            p = np.array(o) * size
            e = turn2(np.array([[.115, .035], [.17, .055], [.25, .0], [.31, -.055], [.36, -.03]]) * size, d) + p
            if o in ((.25, .25), (.75, .75)):
                c.line(C(e, 7, False), size * .010, b, hi=1)
                for i, a_, f in ((1, 65, 1), (2, 20, 1), (2, -110, .9), (3, -80, 1)):
                    c.fill(place([leaf(.26)], e[i] + turn2(np.array([[0, size * .035]]), d + a_ - 40)[0], size * .075 * f, d + a_ - 40), b if i % 2 else y, hi=1)
    x, y_ = c.xy()
    stitches = .5 + .5 * np.sin((x * 1.0 + y_ * .35) * 2 * np.pi / .16)
    c.hi = blur(c.hi, 2) * (.7 + .3 * stitches)
    c.img *= (1 - .10 * (1 - stitches) * (c.hi > .1))[..., None]
    return cloth_grain(c, .04)


# ================================================================ Ottoman, Persian, Indian
@pat("velvet", cintamani_blue=dict(colors=("#223a72", "#dcc07a", "#8e1b23")), cintamani_white=dict(colors=("#ddd3bc", "#8e1b23", "#223a72")))
def cintamani(colors=None, size=22, tiger=True):
    """Ottoman court silk and velvet: three balls above two tiger stripes"""
    g, a, b = cols(colors, "#8e1b23", "#dcbd6c", "#8e1b23")[:3]
    c = Canvas(size, size * 1.12, 22, g)
    R = size * .062
    balls = [(p, q) for p in ((-1.12, -.62), (1.12, -.62), (0, 1.28)) for q in (0,)]
    wave_ = lambda y: thick(C([(-3.3, y - .1), (-1.9, y + .62), (-.4, y), (1.0, y - .55), (2.2, y + .1), (3.3, y + .5)], 9, False), np.interp(np.linspace(0, 1, 46), [0, .15, .5, .85, 1], [.05, .62, .80, .62, .05]))
    for i in range(2):
        for j in range(2):
            o = np.array([(i + .5) * size / 2, (j + .25 + .5 * (i % 2)) * c.h / 2])
            for (x, y), _ in balls:
                p = o + np.array([x, y + (1.5 if tiger else 0)]) * R
                c.fill(circle(p, R), a, hi=1), c.fill(circle(p + (0, -.22 * R), R * .62), b, hi=.3), c.fill(circle(p + (0, -.38 * R), R * .36), a, hi=1)
            if tiger:
                for y in (-1.55, -3.0):
                    c.fill(place(wave_(y), o, R * 1.0), a, hi=1)
    c.me = (np.abs(c.img - a).sum(2) < .05).astype(F4) * .7
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .03)


@pat("brocade", ottoman_blue=dict(colors=("#223a72", "#d9b866", "#8e1b23", "#e2d8c2")), ottoman_green=dict(colors=("#1f4f3c", "#d9b866", "#8e1b23", "#e2d8c2")), ottoman_white=dict(colors=("#ddd3bc", "#8e1b23", "#223a72", "#c79a45")))
def ottoman(colors=None, size=24):
    """Ottoman brocade (kemha): pointed ovals framed by leaves, with tulips and carnations inside"""
    g, a, b, w = cols(colors, "#8e1b23", "#d9b866", "#223a72", "#e2d8c2")[:4]
    h = size * 1.5
    c = Canvas(size, h, 22, g)
    for x, y in ((size / 2, h / 2), (0, 0)):
        o, s = (x, y), h * .92
        f = np.array([size / h * 1.32, 1])
        c.fill(place(ogee(.40, .52), o, s * f), a, hi=1), c.fill(place(ogee(.355, .465), o, s * f), g), c.fill(place(ogee(.33, .435), o, s * f), b)
        t = np.linspace(0, 1, 9)[1:-1]
        q = place(ogee(.378, .492), o, s * f)[0]
        c.dots(resample(q, .9, True), .16, g)
        c.draw(carnation((0, 1, 2)), [w, g, a], (x, y + h * .15), size * .36, hi=.8)
        c.fill(thick(C([(x, y - h * .30), (x - .3, y - h * .1), (x, y + h * .10)], 8, False), .28), a, hi=1)
        for sg in (1, -1):
            c.draw(tulip((0, 1, 2)), [a, w, g], (x + sg * size * .145, y - h * .02), size * .23, -sg * 24, hi=.8)
            c.fill(thick(C([(x, y - h * .24), (x + sg * size * .10, y - h * .16), (x + sg * size * .13, y - h * .07)], 8, False), .20), a, hi=1)
            c.draw(saz((0, 1)), [a, b], (x + sg * size * .10, y - h * .20), size * .26, -sg * 38, sg < 0, hi=.8)
        c.draw(rosebud((0, 1, 2)), [a, g, w], (x, y - h * .33), size * .15, hi=.8)
    gold = (np.abs(c.img - a).sum(2) < .04).astype(F4)
    c.me, c.hi = gold * .75, blur(c.hi, 1)
    x, y = c.xy()
    c.img *= (1 - .10 * gold * (np.sin(x * 2 * np.pi / .22) > .2))[..., None]
    return cloth_grain(c, .03)


@pat("silk", damask_red=dict(colors=("#6e1620", "#8e2430")), damask_blue=dict(colors=("#1d2a52", "#2f4274")), damask_green=dict(colors=("#1f3f30", "#33604a")), damask_gold=dict(colors=("#7a1a22", "#d0a24c"), gold=True, base="brocade"), damask_white=dict(colors=("#d3cbb8", "#e6dfcd")))
def damask(colors=None, size=30, gold=False):
    """European silk of the 16th to 18th century: pomegranates in pointed ovals of leaves, tone on tone or brocaded with gold"""
    g, a = cols(colors, "#17181d", "#2b2c33")[:2]
    h = size * 1.6
    c = Canvas(size, h, 20, g)
    for x, y in ((size / 2, h / 2), (0, 0)):
        f = np.array([size / h * 1.30, 1]) * h * .95
        c.fill(place(ogee(.40, .52), (x, y), f), a, gloss=1), c.fill(place(ogee(.345, .455), (x, y), f), g, gloss=0)
        for sg in (1, -1):
            for t, e in ((.20, 30), (.02, 62), (-.18, 96)):
                c.draw(saz((0, 1)), [a, g], (x + sg * size * (.36 - abs(t) * .25), y + h * t), size * .22, -sg * e, sg < 0, gloss=1)
                c.draw(saz((0, 1)), [a, g], (x + sg * size * .13, y + h * (t - .10)), size * .20, -sg * (e * .5 + 14), sg < 0, gloss=1)
        c.fill(place(C([(0, -.5), (.34, -.34), (.40, .02), (.20, .30), (.26, .48, 1), (.10, .40), (0, .56, 1), (-.10, .40), (-.26, .48, 1), (-.20, .30), (-.40, .02), (-.34, -.34)], 7), (x, y + h * .10), size * .36), a, gloss=1)
        c.fill(place(C([(0, -.34), (.22, -.2), (.22, .06), (0, .24), (-.22, .06), (-.22, -.2)], 7), (x, y + h * .10), size * .36), g, gloss=0)
        c.dots([(x + i * size * .042 * (1 if j % 2 else 1), y + h * .10 + (j - 2.4) * size * .036) for j in range(6) for i in (-1.5, -.5, .5, 1.5) if abs(i) + abs(j - 2.5) * .7 < 2.6], size * .013, a, gloss=1)
        c.fill(thick(C([(x, y - h * .34), (x, y - h * .02)], 5, False), size * .02), a, gloss=1)
    m = blur(np.clip(c.gl, 0, 1), 1)
    c.gl, c.hi = m, m * .5
    if gold:
        c.me = m * .85
    x, y = c.xy()
    c.img *= (1 + .05 * np.sign(np.sin((x + y) * 38)) * (m - .5))[..., None]
    return cloth_grain(c, .025)


@pat("silk", boteh_white=dict(colors=("#ddd3bc", "#8e1f22", "#23365f", "#c79a3a", "#33553c")), boteh_blue=dict(colors=("#22305a", "#d9b866", "#a3281f", "#e2d8c2", "#6f8f6a")), boteh_wool=dict(colors=("#7a2222", "#e0cfa0", "#23365f", "#c98f3a", "#39583c"), base="wool"))
def boteh(colors=None, size=15):
    """Persian and Kashmiri cone figure filled with flowers, in rows that look left and right"""
    g, a, b, y, e = cols(colors, "#7a1a22", "#e2c884", "#22305a", "#d59a3c", "#4a6a48")[:5]
    c = Canvas(size, size * .8, 34, g)
    for i in range(2):
        for j in range(2):
            o = ((i + .5 * (j % 2) + .25) * size / 2, (j + .5) * c.h / 2)
            s, f = c.h * .42, j % 2 == 1
            c.fill(place(boteh_shape(), o, s * 1.0, 0, f), a, hi=1), c.fill(place(boteh_shape(), o, s * .86, 0, f), b), c.fill(place(boteh_shape(), o, s * .74, 0, f), g)
            k = -1 if f else 1
            for (x, y_), z in (((-.03, -.22), .34), ((.02, .06), .22), ((-.20, .34), .13)):
                c.draw(rosebud((0, 1, 2), 6), [a, b, y], (o[0] + k * x * s, o[1] + y_ * s), s * z, hi=1)
            c.dots([(o[0] + k * x * s, o[1] + y_ * s) for x, y_ in ((.17, -.10), (-.22, -.06), (.17, -.32), (-.24, -.30), (-.08, .20))], s * .035, y, hi=1)
            for q in (1, -1):
                c.fill(place([leaf(.2)], (o[0] + q * s * .13, o[1] - s * .60), s * .2, q * -60), e, hi=1)
    for i in range(4):
        c.draw(rosebud((0, 1, 2), 5), [y, a, b], ((i + .5) * size / 4 + size * .125, (0 if i % 2 else .5) * c.h), c.h * .07, hi=1)
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .04)


def sprig(k=(0, 1, 2, 3)):
    """Mughal flower plant, 1 high: petals, heart, stem and leaves, second blossom"""
    st = [thick(C([(0, -.5), (.02, -.15), (0, .18)], 8, False), .035), thick(C([(0, -.28), (.14, -.10), (.22, .06)], 8, False), .028), thick(C([(0, -.28), (-.14, -.12), (-.23, .02)], 8, False), .028)]
    lv = place([leaf(.2)], (.17, -.32), .30, -62) + place([leaf(.2)], (-.17, -.34), .30, 62) + place([leaf(.18)], (.11, -.02), .20, -35) + place([leaf(.18)], (-.11, -.04), .20, 35)
    top = [(place(s, (0, .30), .42), i) for s, i in rosebud(k[:2] + (1,), 6)]
    s1 = [(place(s, (.25, .14), .24, -30), i) for s, i in tulip((k[3], k[0], 1))]
    s2 = [(place(s, (-.26, .10), .24, 30), i) for s, i in tulip((k[3], k[0], 1))]
    return [(st, k[2]), (lv, k[2])] + s1 + s2 + top


@pat("cotton", buti_red=dict(colors=("#8e1f22", "#e2c884", "#d59a3c", "#6f8f5a", "#e2d8c2")), buti_blue=dict(colors=("#22305a", "#e0b9a0", "#d59a3c", "#6f8f5a", "#d9b866")), buti_gold=dict(colors=("#c39a4a", "#a3281f", "#e2d8c2", "#33553c", "#7a2f5a"), base="brocade", gold=True), jamdani=dict(colors=("#ddd8cc", "#efeadf", "#efeadf", "#efeadf", "#efeadf")), buti_green=dict(colors=("#24503c", "#e0b9a0", "#d59a3c", "#8fae6a", "#e2d8c2")), chintz=dict(colors=("#e2d8c2", "#a3281f", "#22305a", "#33553c", "#7a2f5a"), size=11),
     calico=dict(colors=("#5a1f24", "#e2d8c2", "#d59a3c", "#8a8a5a", "#e2d8c2"), size=6), calico_blue=dict(colors=("#26365f", "#e2d8c2", "#d59a3c", "#8fa08a", "#c9b0a0"), size=6), calico_brown=dict(colors=("#5e4028", "#e2d8c2", "#a3281f", "#8a8a5a", "#d9b866"), size=6))
def buti(colors=None, size=17, gold=False, lattice=False):
    """Mughal and Indian cotton or gold brocade with single flower plants; lattice: each in its pointed cell. Small sizes make trade calico"""
    g, a, b, e, d = cols(colors, "#e0d6c0", "#a3281f", "#d59a3c", "#4a6a42", "#7a2f5a")[:5]
    c = Canvas(size, size * 1.1, max(26, 420 / size), g)
    if gold:
        x, y = c.xy()
        c.me = np.full((c.H, c.W), .7, F4)
        c.img *= (1 - .10 * (np.sin(y * 2 * np.pi / .2) > 0))[..., None]
    if lattice:
        for x, y in ((size / 4, c.h / 4), (size * .75, c.h * .75), (size * .75, c.h / 4), (size / 4, c.h * .75)):
            q = place(ogee(.5, .5), (x, y), (size / 2, c.h / 2))[0]
            c.line(q, size * .022, b, True, hi=1), c.line(q, size * .008, g, True)
    s = c.h * (.36 if not lattice else .30)
    for x, y, f in ((.25, .25, False), (.75, .75, True)) if not lattice else ((.25, .25, False), (.75, .75, True), (.75, .25, False), (.25, .75, True)):
        c.draw(sprig((0, 1, 2, 3)), [a, b, e, d], (x * size, y * c.h), s, 0, f, hi=1, metal=0)
    if not lattice:
        for x, y in ((.75, .25), (.25, .75)):
            c.draw(rosebud((0, 1, 1), 5), [b, a], (x * size, y * c.h), s * .16, hi=1, metal=0)
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .045)


@pat("cotton", bandhani_blue=dict(colors=("#22305a", "#e2d8c2", "#d9b866")), bandhani_green=dict(colors=("#24503c", "#e2d8c2", "#d9b866")))
def bandhani(colors=None, size=20):
    """tie-dyed Indian cotton: rings and squares of tiny pale dots with a dark heart"""
    g, w, y = cols(colors, "#8e1b20", "#e2d8c2", "#d59a3c")[:3]
    c = Canvas(size, size, 34, g)
    P, Q = [], []
    for o in ((size * .25, size * .25), (size * .75, size * .75)):
        for r in (1.0, 2.2, 3.4):
            n = int(2 * math.pi * r / .62)
            P += [(o[0] + math.cos(t) * r, o[1] + math.sin(t) * r) for t in np.arange(n) * 2 * np.pi / n]
        Q.append(o)
    for o in ((size * .75, size * .25), (size * .25, size * .75)):
        Q += [(o[0] + i * .7, o[1] + j * .7) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) < 4]
    P += [(t, 0) for t in np.arange(0, size, .65)] + [(0, t) for t in np.arange(0, size, .65)]
    r = np.random.default_rng(1)
    for q, k in ((P, w), (Q, y)):
        q = np.array(q) + r.normal(0, .035, (len(q), 2))
        c.dots(q, .19, k, hi=1), c.dots(q, .06, shade(g, .8), hi=0)
    return cloth_grain(bleed(c, 1, .8), .05)


@pat("cotton", leheriya_green=dict(colors=("#24503c", "#e2d8c2", "#d59a3c")), leheriya_orange=dict(colors=("#c0561f", "#e8d9a8", "#8e1b20")))
def leheriya(colors=None, size=12):
    """Rajput and Maratha turban cloth: narrow slanting wave stripes from rolled tie-dye"""
    c_ = cols(colors, "#a3251f", "#e2d8c2", "#d59a3c")[:3]
    c = Canvas(size, size, 24, c_[0])
    x, y = c.xy()
    d = (y + np.abs((x % (size / 2)) - size / 4) * 1.0 + .10 * noise(c.H, c.W, (40, 40), 1)) % (size / 4)
    for a, b, k in ((0, .5, c_[1]), (.8, 1.1, c_[2]), (1.4, 1.7, c_[1])):
        c.lay(step(d, a - .05, a + .05) * step(d, b + .05, b - .05), k)
    return cloth_grain(bleed(c, 1, 1), .05)


@pat("silk")
def persian_stripe(colors=None, size=12):
    """Qajar moharramat: upright stripes with running flowers"""
    a, w, b, y = cols(colors, "#7a1a22", "#ddd0b0", "#22305a", "#c79a3a")[:4]
    c = Canvas(size, size * .5, 34, w)
    e = size / 4
    for i, k in enumerate((a, w, b, w)):
        x = i * e
        c.fill(rect(x, -1, x + e, c.h + 1), k)
        c.fill(rect(x - .05, -1, x + .05, c.h + 1), shade(a, .5)), c.fill(rect(x + .25, -1, x + .33, c.h + 1), y, hi=1), c.fill(rect(x + e - .33, -1, x + e - .25, c.h + 1), y, hi=1)
        t = np.linspace(0, c.h, 40)
        c.line(np.stack([x + e / 2 + .32 * np.sin(t / c.h * 4 * np.pi), t], 1), .07, y if i % 2 == 0 else "#4a6a42", hi=1)
        for j in range(4):
            s = 1 if j % 2 else -1
            c.draw(rosebud((0, 1, 2), 6), [w if i % 2 == 0 else a, y, a], (x + e / 2 - s * .42, (j + .75) * c.h / 4), .95, hi=1)
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .03)


# ================================================================ China and Vietnam
def ruyi(k=(0, 1)):
    """cloud head with curled lobes and a tail"""
    b = [circle((-.27, 0), .21), circle((.27, 0), .21), circle((0, .16), .25), circle((0, -.06), .16)]
    t = thick(C([(.30, -.12), (.62, -.20), (.86, -.08), (1.05, -.16)], 8, False), np.linspace(.17, .02, 25)) + thick(C([(-.30, -.14), (-.10, -.27), (.22, -.24)], 8, False), np.linspace(.03, .10, 17))
    l = thick(spiral((-.27, 0), .15, 1.1, 40, .1), .045) + thick(spiral((.27, 0), .15, 1.1, 140, .1, hand=-1), .045) + thick(spiral((0, .16), .18, 1.0, 250, .1), .05)
    return [(b + t, k[0]), (l, k[1])]


@pat("silk", clouds_blue=dict(colors=("#1f2f5e", "#5f7fae", "#a9bcd0")), clouds_red=dict(colors=("#8e1b20", "#c9593f", "#e0a860")), clouds_gold=dict(colors=("#b98a34", "#dcb866", "#7a5a20")), clouds_black=dict(colors=("#1b1b20", "#3a3b44", "#585a66")), clouds_green=dict(colors=("#1f4a38", "#5a8a6a", "#a9c4a0")))
def clouds(colors=None, size=24):
    """Chinese and Vietnamese silk with ruyi clouds; dark colours close together give court damask"""
    g, a, b = cols(colors, "#22355e", "#4f6d9c", "#8fa8c4")[:3]
    c = Canvas(size, size * .8, 24, g)
    half_drop(c, ruyi(), [a, b], 2, 2, size * .27, True, gloss=1)
    for i in range(2):
        for j in range(2):
            c.draw(ruyi(), [b, a], ((i + 1.0) * size / 2 - size * .02, (j + .25 + .5 * (i % 2)) * c.h / 2 + c.h * .25), size * .13, 0, i % 2 == 0, gloss=1)
    c.gl = blur(c.gl, 1)
    c.hi = c.gl * .4
    return cloth_grain(c, .02)


def shou():
    """round sign of long life"""
    o = ring((0, 0), .5, .45)
    q = [rect(-.03, -.40, .03, .40), rect(-.24, .30, .24, .35), rect(-.24, -.35, .24, -.30), rect(-.36, -.025, .36, .025), rect(-.30, .13, .30, .18), rect(-.30, -.18, .30, -.13)]
    for sx in (1, -1):
        q += [rect(sx * .33, .05, sx * .38, .22), rect(sx * .33, -.22, sx * .38, -.05), rect(sx * .12, .18, sx * .17, .30), rect(sx * .12, -.30, sx * .17, -.18)]
    return [(o + q, 0)]


@pat("silk", shou_red=dict(colors=("#8e1b20", "#c79a3a", "#b0352c")), shou_brown=dict(colors=("#4a3020", "#7a5838", "#5d402a")), shou_black=dict(colors=("#1b1b20", "#3f404a", "#2a2b32")))
def roundels(colors=None, size=26, dragon_=False):
    """silk with round signs of long life on a fine lattice; dragon_=True: coiled dragons"""
    g, a, b = cols(colors, "#1f2f5e", "#6f8ab0", "#2c4074")[:3]
    c = Canvas(size, size, 24, g)
    for i in range(13):
        for t in (45, -45):
            p = np.array([(i - 6) * size / 6.5, size / 2])
            c.line(turn2(np.array([[-size, 0], [size, 0]]), t) + p, .10, b, gloss=.6) if i % 2 == 0 else None
    for o in ((size * .25, size * .25), (size * .75, size * .75)):
        c.fill(circle(o, size * .20), g, gloss=0)
        c.draw(dragon() if dragon_ else shou(), [a, g, b, a] if dragon_ else [a], o, size * .37, gloss=1)
    c.gl = blur(c.gl, 1)
    c.hi = c.gl * .4
    return cloth_grain(c, .02)


def dragon(path=None, head=(-.02, .13), turn=-28, pearl=(0, 0), clouds=True):
    """coiled dragon round a flaming pearl, 1 in diameter; keys: 0 body, 1 lines (ground), 2 clouds and mane, 3 pearl and belly. path: points from the neck to the tail of another pose (see long_dragon)"""
    t = np.linspace(0, 1, 70)
    a = np.radians(118 - 395 * t)
    r = np.interp(t, [0, .15, .55, .8, 1], [.20, .30, .385, .36, .24])
    P = np.stack([np.cos(a) * r, np.sin(a) * r], 1)
    if path is not None:
        q = C(path, 12, False)
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        P = np.stack([np.interp(t * d[-1], d, q[:, i]) for i in (0, 1)], 1)
    w = np.interp(t, [0, .10, .45, .8, 1], [.085, .115, .125, .08, .012])
    n = np.gradient(P, axis=0)
    n = np.stack([-n[:, 1], n[:, 0]], 1) / np.hypot(*n.T)[:, None]          # points away from the middle
    fins = [np.array([P[i] + n[i] * w[i] * .45, P[i + 1] + n[i + 1] * w[i] * .45, P[i + 1] + n[i + 1] * w[i] * .5 + n[i] * .045 + (P[i + 1] - P[i]) * 1.5]) for i in range(4, 64, 2)]
    scale = [thick(np.stack([P[i] + n[i] * w[i] * s * .34 + (P[min(i + 1, 69)] - P[i]) * (1.6 * (1 - s * s)) for s in np.linspace(-1, 1, 7)]), .010) for i in range(5, 62, 2)]
    belly = thick(P[2:64] - n[2:64] * w[2:64, None] * .36, .014)
    legs, claws = [], []
    for i, d, f in ((16, 1.0, 1), (27, -1.0, 1), (43, 1.0, 1), (52, -1.0, 1)):
        o, q = P[i], n[i] * d * -1
        s = (P[i + 1] - P[i]) / np.hypot(*(P[i + 1] - P[i]))
        k = o + q * .10 + s * .05
        e = k + q * .06 - s * .09
        legs += thick([o, k, e], [.075, .05, .035])
        for v in (-1, -.35, .35, 1):
            m = e - s * .035 + q * v * .055 + s * abs(v) * .02
            claws += thick(C([e, (e + m) / 2 + q * v * .012, m - s * .02], 5, False), [.02] * 6 + [.012] * 4 + [.004])
    H = np.array(head)                                   # head, looking to the pearl in the middle
    skull = place([C([(-.13, .06), (-.10, .13), (.02, .14), (.09, .09), (.17, .07), (.19, .015), (.12, .0), (.15, -.045), (.05, -.06), (-.05, -.07), (-.13, -.02)], 6)], H, 1.0, turn)
    lines = place([circle((.02, .06), .020)] + thick(C([(.17, .0), (.08, .012), (.0, -.01)], 6, False), .012) + thick(C([(.13, .085), (.10, .05), (.13, .03)], 5, False), .010), H, 1.0, turn)
    horn = place(thick(C([(-.02, .12), (-.10, .21), (-.20, .22)], 7, False), np.linspace(.035, .01, 15)) + thick(C([(-.10, .19), (-.10, .26), (-.14, .30)], 7, False), np.linspace(.022, .008, 15)), H, 1.0, turn)
    mane = place(sum([thick(C([(-.10, .08 - i * .035), (-.20, .10 - i * .05), (-.27, .04 - i * .05)], 6, False), np.linspace(.035, .006, 13)) for i in range(4)], []), H, 1.0, turn)
    wh = place(thick(C([(.17, .05), (.27, .10), (.30, .02), (.36, .05)], 8, False), .010) + thick(C([(.13, -.05), (.20, -.10), (.16, -.16)], 8, False), .010), H, 1.0, turn)
    fire = [circle((.03, -.09), .055)] + thick(C([(.03, -.03), (-.02, .02), (.02, .05)], 5, False), np.linspace(.03, .006, 11)) + thick(C([(.08, -.07), (.13, -.03), (.12, .02)], 5, False), np.linspace(.03, .006, 11)) + thick(C([(-.02, -.07), (-.08, -.05), (-.09, .0)], 5, False), np.linspace(.03, .006, 11))
    cl = place(ruyi()[0][0], (.30, -.02), .10, 30) + place(ruyi()[0][0], (-.12, -.24), .11, -10) + place(ruyi()[0][0], (.12, -.22), .09, 10, True)
    tail = sum([thick(C([P[-1], P[-1] + turn2(np.array([.06, .02]), e), P[-1] + turn2(np.array([.12, .0]), e + 20)], 6, False), np.linspace(.022, .005, 13)) for e in (120, 165, 210)], [])
    fire = place(fire, pearl)
    return [(cl if clouds else [], 2), (fins, 2), (thick(P, w), 0), (scale, 1), (belly, 3), (legs + claws, 0), (mane, 2), (horn, 3), (skull, 0), (lines, 1), (wh, 3), (tail, 0), (fire, 3), (circle(np.add((.03, -.09), pearl), .026), 1)]


def long_dragon():
    """dragon flying to the right behind its pearl, 1.5 long, as on the yellow flag of the Qing"""
    return dragon([(.44, .10), (.30, .25), (.12, .12), (.02, -.14), (-.16, -.13), (-.24, .10), (-.42, .13), (-.54, -.06), (-.74, -.02)], (.50, .16), -12, (.66, .42), False)


@pat("brocade", dragon_yellow=dict(colors=("#c08f2c", "#e2c46a", "#7a5418", "#2f5a7a")), dragon_red=dict(colors=("#8e1b20", "#dcb050", "#4a0f14", "#4f7f8a")), dragon_brown=dict(colors=("#4a2c1c", "#c9a04a", "#22140d", "#5a7a80")))
def dragon_robe(colors=None, size=34):
    """Qing court silk: gold dragons in rings among clouds"""
    g, a, l, b = cols(colors, "#1d2a55", "#d9ac4c", "#101936", "#5f86a8")[:4]
    c = Canvas(size, size, 26, g)
    for o, f in (((size * .25, size * .25), False), ((size * .75, size * .75), True)):
        c.draw(dragon(), [a, l, b, a], o, size * .43, 0, f, hi=1)
    for o in ((size * .75, size * .25), (size * .25, size * .75)):
        for i, (x, y) in enumerate(((-.07, .07), (.05, 0), (-.05, -.08), (.12, .11), (.12, -.12), (-.16, 0))):
            c.draw(ruyi(), [b if i % 2 else shade(a, .85), shade(g, 1.5)], (o[0] + x * size, o[1] + y * size), size * .075, 0, i % 2 == 0, hi=.7)
    gold = (np.abs(c.img - a).sum(2) < .04).astype(F4)
    c.me, c.hi = gold * .7, blur(c.hi, 1)
    return cloth_grain(c, .03)


@pat("brocade")
def lishui(colors=None, height=26):
    """standing water below a Qing robe: slanting rainbow stripes, rolling waves and rocks, for T.border()"""
    pal = cols(colors, "#1d2a55", "#5f86a8", "#a9c0cc", "#7a1f2a", "#c97f5a", "#dcb050", "#2f5a48", "#8fb09a")
    w = height * .9
    c = Canvas(w, height, 24, pal[0])
    x, y = c.xy()
    f = np.abs((x / w * 2) % 2 - 1) * w / 2                     # mirrored stripes meet in points
    s = (y + f * .95 + .35 * np.sin(f * 2.2) + .25 * np.sin(y * 1.7)) % (height * .62)
    seq = [1, 2, 0, 4, 3, 5, 6, 7, 6, 0, 1, 2]
    d = height * .62 / len(seq)
    top = height * .60 + .10 * height * np.abs(np.sin(x / w * 2 * np.pi))
    for i, k in enumerate(seq):
        c.lay(((s >= i * d) & (s < (i + 1) * d) & (y < height * .56)).astype(F4), pal[k], hi=.6)
    for j in range(3):                                          # rows of round waves
        yy = height * (.70 - j * .055)
        for i in range(8):
            o = ((i + .5 * (j % 2)) * w / 8, yy - height * .05)
            for q, k in ((.075, 0), (.066, 2), (.052, 1), (.040, 2), (.026, 0)):
                c.fill(circle(o, height * q), pal[k], hi=.7)
    for i, (xx, h) in enumerate(((.5, .98), (.36, .84), (.64, .84), (.0, .90), (.12, .80), (.88, .80))):
        c.fill([np.array([(xx * w - height * .075, height * .58), (xx * w + height * .075, height * .58), (xx * w + height * .045, height * (h - .10)), (xx * w, height * h), (xx * w - height * .045, height * (h - .10))])], pal[5], hi=1)
        c.fill([np.array([(xx * w - height * .055, height * .58), (xx * w + height * .055, height * .58), (xx * w + height * .028, height * (h - .11)), (xx * w, height * (h - .04)), (xx * w - height * .028, height * (h - .11))])], pal[6 if i % 2 else 1], hi=.8)
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .03)


def tiger_stripe_shapes(w, h, seed=0, rows=9):
    """stripes of a tiger: pairs of thorns that run in from both sides and fork"""
    r = np.random.default_rng(seed)
    out = []
    for i in range(rows):
        y = (i + .5) * h / rows
        for s in (1, -1):
            x0 = w / 2 + s * w / 2
            L = w * r.uniform(.30, .47)
            j = lambda k=.02: r.normal(0, k) * w
            q = C([(x0, y + j()), (x0 - s * L * .4, y + h / rows * .22 + j(.012)), (x0 - s * L * .75, y + h / rows * .05 + j(.012)), (x0 - s * L, y - h / rows * .22)], 8, False)
            out += thick(q, np.interp(np.linspace(0, 1, len(q)), [0, .35, .7, 1], [.55, .42, .30, .03]) * h / rows)
            if r.random() < .7:
                q = C([(x0 - s * L * .25, y + h / rows * .14), (x0 - s * L * .55, y - h / rows * .22), (x0 - s * L * .85, y - h / rows * .36)], 7, False)
                out += thick(q, np.linspace(.30, .03, len(q)) * h / rows)
        if i % 2 == 0:
            q = C([(w / 2 - w * .10, y + h / rows * .4), (w / 2, y + h / rows * .56), (w / 2 + w * .10, y + h / rows * .4)], 7, False)
            out += thick(q, np.interp(np.linspace(0, 1, len(q)), [0, .5, 1], [.03, .34, .03]) * h / rows)
    return out


@pat("cotton")
def tiger(colors=None, size=36, seed=2):
    """yellow cotton with black tiger stripes: the suit of the Chinese tiger men"""
    g, k, w = cols(colors, "#c98f2e", "#1f1712", "#e0c890")[:3]
    c = Canvas(size, size * 1.1, 18, g)
    c.lay(step(noise(c.H, c.W, (4, 5), seed, 2), .1, .8) * .35, w)
    q = tiger_stripe_shapes(size, c.h, seed)
    c.fill(q, shade(g, .55), a=.8)
    c.fill(place(q, (0, .12)), k)
    return cloth_grain(bleed(c, 1, 1.2, seed), .05)


@pat("cotton", montagnard_red=dict(colors=("#7a1f22", "#17171c", "#ddd3bc", "#c9952c")))
def montagnard(colors=None, size=None, seed=0):
    """cloth of the Central Highlands (Ede, Bahnar, Jarai): black or indigo with upright bands of red, white and yellow figures. turn=90 for loincloth ends and skirts"""
    k, r, w, y = cols(colors, "#1a1a20", "#8e2424", "#ddd3bc", "#c9952c")[:4]
    B = [(34, k), (1, w), (1, k), (1, w), (3, r), (1, y), stitch("rhomb", (k, w)), (1, y), (3, r), (1, w), (4, k), stitch("star", (r, w)), (4, k), (1, w), (3, r), (1, y), (3, r), (1, w)]
    return woven_bands(B, .20, 6, seed, .6, .06)


# ================================================================ Japan
@pat("cotton", asanoha_red=dict(colors=("#8e2024", "#e0d8c6")), asanoha_white=dict(colors=("#ddd5c4", "#2b3a62")), asanoha_green=dict(colors=("#3a5a46", "#d9d3bf")))
def asanoha(colors=None, size=7.0, width=.10):
    """hemp leaf"""
    g, w = cols(colors, "#26365f", "#d9d3c2")[:2]
    h = size * math.sqrt(3)
    c = Canvas(size, h, 60, g)
    s = size
    r3 = math.sqrt(3)
    L = []
    for ox, oy in ((0, 0), (s / 2, h / 2)):
        for k in range(6):
            a, b = math.radians(60 * k), math.radians(60 * k + 60)
            A, B = np.array([math.cos(a), math.sin(a)]) * s, np.array([math.cos(b), math.sin(b)]) * s
            o = np.array([ox, oy])
            m = (A + B) / 3
            L += [(o, o + A), (o, o + m), (o + A, o + m)]
    for a, b in L:
        c.line([a, b], width * size / 7, w)
    return cloth_grain(c, .05)


@pat("cotton", seigaiha_red=dict(colors=("#8e2024", "#e0d8c6")), seigaiha_white=dict(colors=("#ddd5c4", "#2b3a62")))
def seigaiha(colors=None, size=6.0):
    """waves of the blue sea"""
    g, w = cols(colors, "#26365f", "#d9d3c2")[:2]
    c = Canvas(size, size / 2, 60, g)
    R = size / 2
    x, y = c.xy()
    im = np.zeros_like(c.img) + g
    done = np.zeros(x.shape, bool)
    for j in range(-3, 4):                                      # the lowest row lies on top
        for i in range(-1, 3):
            d = np.hypot(x - (i + .5 * (j % 2)) * size, y - j * size / 4) / R
            m = (d < 1) & ~done
            b = ((d * 4) % 1 > .72) | (d > .93)
            im[m] = np.where(b[m][:, None], w, g)
            done |= m
    c.img = blur(im.astype(F4), 1)
    return cloth_grain(c, .05)


@pat("cotton", shippo_red=dict(colors=("#8e2024", "#e0d8c6")))
def shippo(colors=None, size=5.0):
    """interlocking rings, the seven treasures"""
    g, w = cols(colors, "#33486e", "#d9d3c2")[:2]
    c = Canvas(size, size, 60, g)
    for x in (0, .5, 1):
        for y in (0, .5, 1):
            c.line(circle((x * size, y * size), size / 2 / math.sqrt(2), 60), size * .024, w, True)
    return cloth_grain(c, .05)


@pat("silk", uroko_red=dict(colors=("#8e2024", "#ddd5c4")))
def uroko(colors=None, size=5.0):
    """fish scales: rows of triangles"""
    g, w = cols(colors, "#ddd5c4", "#26282f")[:2]
    c = Canvas(size, size * .866, 50, g)
    for j in range(2):
        for i in range(-1, 3):
            x = (i + .5 * (j % 2)) * size / 1
            c.fill([np.array([(x, j * c.h / 2), (x + size / 1, j * c.h / 2), (x + size / 2, (j + 1) * c.h / 2)])], w)
    return cloth_grain(c, .04)


@pat("cotton", yagasuri_red=dict(colors=("#7a2430", "#ddd5c4")))
def yagasuri(colors=None, size=6.0):
    """arrow feathers, woven as ikat"""
    g, w = cols(colors, "#33305c", "#d9d3c2")[:2]
    h = size * 1.6
    c = Canvas(size, h, 40, g)
    e = size / 4
    for i in range(4):
        for j in range(-1, 2):
            y = j * h + (h / 2 if i // 2 % 2 else 0)
            y0, y1 = (y, y + e * .9) if i % 2 == 0 else (y + e * .9, y)
            q = np.array([(i * e, y0), (i * e + e, y1), (i * e + e, y1 + h / 2), (i * e, y0 + h / 2)])
            c.fill([ccw(q)], w)
    for i in (0, 2):
        c.fill(rect(i * e - .05, -1, i * e + .05, h + 1), shade(g, .7))
    return feather_warp(cloth_grain(c, .05), .10, .1, 3, .03)


@pat("cotton", kasuri_cross=dict(kind="cross"))
def kasuri(colors=None, size=6.0, kind="well"):
    """Japanese farm cotton: small white wells or crosses on indigo, blurred at the edges"""
    g, w = cols(colors, "#1f2947", "#c9cbc8")[:2]
    c = Canvas(size, size, 40, g)
    for o in ((size * .25, size * .25), (size * .75, size * .75)):
        s = size * .13
        q = [((-s, .4 * s), (s, .4 * s)), ((-s, -.4 * s), (s, -.4 * s)), ((.4 * s, -s), (.4 * s, s)), ((-.4 * s, -s), (-.4 * s, s))] if kind == "well" else [((-s, 0), (s, 0)), ((0, -s), (0, s))]
        for a, b in q:
            c.line([np.add(o, a), np.add(o, b)], size * .035, w, cap="flat")
    return feather_warp(bleed(cloth_grain(c, .06), 1, 2), .06, .1, 2, .03)


@pat("silk", kikko=dict(kind="hex"), tatewaku=dict(kind="wave"), karakusa=dict(kind="vine", base="cotton", colors=("#2f5a46", "#d9d3c2")), kanoko=dict(kind="dots", colors=("#8e2024", "#e0d8c6")), ichimatsu=dict(kind="check"))
def wagara(colors=None, size=6.0, kind="hex"):
    """further Japanese patterns: kikko (tortoise shell), tatewaku (rising steam), karakusa (vine scrolls), kanoko (fawn dots), ichimatsu (chequer)"""
    g, w = cols(colors, "#4a2a3a", "#cdb27a")[:2]
    if kind == "hex":
        c = Canvas(size, size * math.sqrt(3), 50, g)
        R = size / math.sqrt(3)
        for o in ((0, 0), (size / 2, c.h / 2), (size, 0), (0, c.h), (size, c.h)):
            q = [(o[0] + R * math.sin(math.radians(60 * k)), o[1] + R * math.cos(math.radians(60 * k))) for k in range(6)]
            c.line(q, size * .030, w, True, hi=1), c.line(np.array(q) * .74 + np.array(o) * .26, size * .018, w, True, hi=1)
            c.draw(rosebud((0, 1, 0), 6), [w, g], o, size * .42, hi=1)
    elif kind == "wave":
        c = Canvas(size, size * 1.5, 50, g)
        t = np.linspace(0, c.h, 60)
        for x, s in ((0, 1), (size / 2, -1)):
            for d in (-.05, .05):
                c.line(np.stack([x + (d + s * .15 * np.cos(t / c.h * 2 * np.pi)) * size, t], 1), size * .022, w, hi=1)
    elif kind == "vine":
        c = Canvas(size * 2.2, size * 2.2, 26, g)
        S = c.w
        for o, h in (((S * .25, S * .25), 1), ((S * .75, S * .75), 1), ((S * .75, S * .25), -1), ((S * .25, S * .75), -1)):
            c.line(spiral(o, S * .22, 1.7, 200, .1, hand=h), S * .018, w)
            for k in range(6):
                a = math.radians(k * 60 + 20)
                p = (o[0] + math.cos(a) * S * .235, o[1] + math.sin(a) * S * .235)
                c.fill(place([leaf(.3)], p, S * .085, math.degrees(a) - 90 + 35 * h), w)
    elif kind == "dots":
        c = Canvas(size * .5, size * .5, 90, g)
        s = c.w / 4
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    p = ((i + .5) * s, (j + .5) * s)
                    c.line(rect(p[0] - s * .42, p[1] - s * .42, p[0] + s * .42, p[1] + s * .42, s * .3), s * .20, w, True, hi=1), c.dots([p], s * .10, w, hi=1)
    else:
        c = Canvas(size * 1.4, size * 1.4, 20, g)
        c.fill([rect(0, 0, c.w / 2, c.h / 2), rect(c.w / 2, c.h / 2, c.w, c.h)], w)
    c.hi = blur(c.hi, 1)
    return cloth_grain(c, .035)


@pat("linen", dandara_red=dict(colors=("#8e2024", "#ddd5c4")))
def dandara(colors=None, height=17, n=1):
    """white mountain zigzag on the pale blue coat of the Shinsengumi, for T.border() at hem and sleeves: one mountain is as wide as high x .8"""
    g, w = cols(colors, "#6fa3b8", "#e4e0d4")[:2]
    s = height * .80
    c = Canvas(s, height, 26, g)
    c.fill([np.array([(-s * .02, -1), (s * 1.02, -1), (s * 1.02, 0), (s / 2, height * .90), (-s * .02, 0)])], w)
    return cloth_grain(c, .05)


# ================================================================ Java
SOGA, INDIGO, CREAM, DARK = "#7a4a26", "#1f2a44", "#d9c8a0", "#2a1a14"


@pat("cotton", parang_blue=dict(colors=("#1f2a4a", "#d9d0b8", "#5a6f92")), parang_red=dict(colors=("#6a1f1c", "#dcc89a", "#2a1a14")))
def parang(colors=None, size=20):
    """Javanese court batik: slanting rows of knives, split by lines of small rhombs"""
    g, w, b = cols(colors, DARK, CREAM, SOGA)[:3]
    c = Canvas(size, size, 30, g)
    L = size * math.sqrt(2)                                     # length along the diagonal that repeats
    rows = 4
    H = L / 2 / rows * 1.0
    n = 10
    e = L / n
    R = lambda P: turn2(np.asarray(P, float), 45)
    kn = C([(-.02, .47), (.22, .50), (.36, .36), (.30, .18), (.16, .06), (.10, -.08), (.16, -.26), (.10, -.44), (-.08, -.49), (-.26, -.40), (-.28, -.20), (-.16, -.06), (-.10, .08), (-.16, .28)], 6)
    inner = C([(.04, .38), (.20, .38), (.22, .26), (.08, .10), (.02, -.10), (.04, -.30), (-.08, -.38), (-.18, -.30), (-.10, -.08), (-.04, .08), (-.06, .26)], 6)
    for j in range(rows * 2):
        y = (j - rows) * H
        for i in range(n):
            x = (i + .5 * (j % 2)) * e
            o = R([[x, y + H * .46]])[0]
            c.fill(place([kn], o, (e * 1.18, H * .78), 45), w)
            c.fill(place([inner], o, (e * 1.18, H * .72), 45), b)
            c.dots([R([[x + e * .10, y + H * .60]])[0], R([[x - e * .06, y + H * .34]])[0]], e * .055, w)
            for d in (-.25, .25):
                p = R([[x + d * e, y - H * .04]])[0]
                c.fill(place([diamond((0, 0), e * .40, H * .13)], p, 1, 45), w)
        for d in (-.13, .05):
            c.line(R([[0, y + H * d], [L, y + H * d]]), H * .022, w)
    return cloth_grain(crackle(bleed(c, 1, .7), g, .25), .03)


@pat("cotton", kawung_blue=dict(colors=("#1f2a4a", "#d9d0b8", "#1f2a4a")))
def kawung(colors=None, size=9.6):
    """batik of palm fruits: four ovals round a small cross"""
    g, w, b = cols(colors, SOGA, CREAM, DARK)[:3]
    c = Canvas(size, size, 44, g)
    s = size / 2
    for i in range(2):
        for j in range(2):
            o = np.array([(i + .5) * s, (j + .5) * s])
            for k in range(4):
                d = turn2(np.array([[s * .335, 0]]), 45 + 90 * k)[0]
                c.fill(place([ellipse((0, 0), s * .29, s * .165)], o + d, 1, 45 + 90 * k), b), c.fill(place([ellipse((0, 0), s * .265, s * .142)], o + d, 1, 45 + 90 * k), w)
                c.line(o + turn2(np.array([[s * .22, 0], [s * .44, 0]]), 45 + 90 * k), s * .028, b)
                c.dots([o + turn2(np.array([[s * .30, s * .055 * q]]), 45 + 90 * k)[0] for q in (-1, 1)], s * .02, b)
            c.line([o - (s * .07, 0), o + (s * .07, 0)], s * .025, w), c.line([o - (0, s * .07), o + (0, s * .07)], s * .025, w)
            p = np.array([i * s, j * s])
            c.fill(diamond(p, s * .20), b), c.fill(diamond(p, s * .11), w)
    return cloth_grain(crackle(bleed(c, 1, .7), b, .25), .03)


@pat("cotton", mega_mendung_red=dict(colors=("#7a1a1e", "#e3c9a8")), mega_mendung_green=dict(colors=("#17402f", "#cfe0c4")))
def mega_mendung(colors=None, size=44, steps=7, seed=0):
    """Cirebon batik: heavy rain clouds in seven tones"""
    d, l = cols(colors, "#1a2c66", "#cfdbe6")[:2]
    c = Canvas(size, size * .75, 22, d)
    cl = C([(-1.0, -.20), (-.86, .02), (-.98, .20), (-.70, .34), (-.52, .20), (-.46, .44), (-.18, .58), (.06, .44), (.10, .26), (.34, .42), (.60, .30), (.56, .10), (.84, .12), (1.06, -.06), (.80, -.12), (.62, -.24), (.30, -.18), (.10, -.34), (-.22, -.24), (-.50, -.36), (-.74, -.22)], 9)
    for x, y, s, f in ((.26, .25, 1.08, 0), (.76, .75, 1.08, 1), (.76, .25, .62, 0), (.26, .75, .62, 1)):
        k = c.depth(place([cl], (x * c.w, y * c.h), size * .265 * s, 0, f), 8) / (size * .265 * s)
        for q in range(steps):                                  # seven dye baths: pale rim, dark heart
            e = [0, .028, .062, .102, .150, .205, .27][q]
            c.lay(step(k, e - .004, e + .004), blend(l, d, q / (steps - .4)))
        c.lay(step(np.abs(k + .035), .012, .004), l)
    return cloth_grain(crackle(bleed(c, 1, .6), "#e8e4da", .15), .03)


@pat("cotton", truntum_blue=dict(colors=("#1f2a44", "#d9d0b8", "#8a7a5a")))
def truntum(colors=None, size=8):
    """batik of small stars like the night sky"""
    g, w, b = cols(colors, DARK, CREAM, SOGA)[:3]
    c = Canvas(size, size, 48, g)
    for o in ((.25, .25), (.75, .75)):
        o = np.array(o) * size
        c.fill([q for k in range(8) for q in place([leaf(.17)], o + turn2(np.array([[0, size * .10]]), k * 45)[0], size * .15, k * 45)], w)
        c.fill(circle(o, size * .035), b)
        c.dots([o + turn2(np.array([[0, size * .20]]), k * 45 + 22.5)[0] for k in range(8)], size * .012, w)
    for o in ((.75, .25), (.25, .75)):
        o = np.array(o) * size
        c.fill([q for k in range(4) for q in place([leaf(.24)], o + turn2(np.array([[0, size * .05]]), k * 90 + 45)[0], size * .08, k * 90 + 45)], b)
        c.dots([o + turn2(np.array([[0, size * .10]]), k * 60)[0] for k in range(6)], size * .010, w)
    return cloth_grain(crackle(bleed(c, 1, .6), g, .2), .03)


def garuda(k=(0, 1)):
    """the double wing of Garuda with its tail (lar, sawat), 1 wide"""
    a, l = [], []
    for i, q in enumerate(np.linspace(0, 1, 6)):
        P = C([(.05, -.06 + q * .08), (.22 + q * .04, .05 + q * .10), (.47 - q * .10, .02 + q * .27)], 7, False)
        a += thick(P, np.interp(np.linspace(0, 1, len(P)), [0, .6, 1], [.05, .085, .02]))
        l += thick(P[2:-2], .012)
    b = C([(0, -.34, 1), (.08, -.16), (.07, .04), (0, .16, 1), (-.07, .04), (-.08, -.16)], 6)
    return [(both(a) + [b], k[0]), (both(l) + [circle((0, -.02), .025)], k[1])]


@pat("cotton", sogan_blue=dict(colors=("#1f2a44", "#d9d0b8", "#8a6a42")), sogan_white=dict(colors=("#d9c8a0", "#3a2418", "#1f2a44")))
def sogan(colors=None, size=22):
    """court batik of Solo and Yogya (sidomukti, semen): rhombs with garuda wings, shrines and tendrils on brown"""
    g, w, b = cols(colors, SOGA, CREAM, DARK)[:3]
    c = Canvas(size, size, 30, g)
    s = size
    for o in ((0, 0), (s / 2, s / 2)):
        for q in (1.0,):
            c.line(diamond(o, s, s), s * .030, b, True), c.line(diamond(o, s, s), s * .012, w, True)
            c.dots(resample(diamond(o, s * .90, s * .90), s * .035, True), s * .006, w)
    c.draw(garuda(), [w, b], (s / 2, s * .53), s * .66), c.draw(garuda(), [b, w], (s / 2, s * .37), s * .34, 180)
    for k in (1, -1):                                           # tree with leaves and tendrils
        for y, r, x in ((-.15, .045, .11), (-.03, .055, .16), (.10, .045, .10), (.19, .03, .05)):
            c.line(C([(0, (y - .06) * s), (k * x * .6 * s, (y - .05) * s), (k * x * s, y * s)], 7, False), s * .012, b)
            c.line(place([spiral((0, 0), s * r, 1.3, 200, .1, hand=k)], (k * s * x, y * s + s * r * .5))[0], s * .011, w)
            c.fill(place([leaf(.26)], (k * s * (x + .055), y * s - s * .02), s * .085, -k * 75), w), c.fill(place([leaf(.10)], (k * s * (x + .055), y * s - s * .02), s * .06, -k * 75), b)
    c.fill(thick([(0, -s * .28), (0, s * .24)], [s * .035, s * .012]), b), c.draw(tulip((0, 1, 1)), [w, b], (0, s * .28), s * .13), c.fill(place([leaf(.3)], (0, -s * .29), s * .14, 90), b)
    for o in ((s / 2, 0), (0, s / 2)):
        c.draw(rosebud((0, 1, 0), 8), [w, b], o, s * .13)
    return cloth_grain(crackle(bleed(c, 1, .6), b, .22), .03)


@pat("cotton")
def tumpal(colors=None, height=22):
    """border of tall triangles at the end of a sarong or headcloth, for T.border()"""
    g, w, b = cols(colors, "#6a1f1c", CREAM, DARK)[:3]
    e = height * .30
    c = Canvas(e, height, 30, g)
    for f, k in ((1, b), (.90, w), (.82, b)):
        c.fill([np.array([(e / 2 - e * .48 * f, height * .06), (e / 2 + e * .48 * f, height * .06), (e / 2, height * (.06 + .88 * f))])], k)
    for i, y in enumerate((.16, .28, .40, .52, .63, .73)):
        r = e * (.17 - i * .022)
        c.draw(rosebud((0, 1, 0), 6), [w, SOGA], (e / 2, height * y), r * 2)
    c.fill(rect(0, 0, e, height * .045), b), c.fill(rect(0, height * .015, e, height * .03), w)
    return cloth_grain(crackle(bleed(c, 1, .6), b, .2), .03)
