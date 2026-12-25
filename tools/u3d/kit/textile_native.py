"""Stitched, beaded, twined and pieced cloth: Maori taniko, Tlingit formline and Chilkat, Plains and Zulu beads, quillwork, quilts, folk embroidery. Painters as in textile_weave.py; ART: crests with a clear ground."""
from .textile_canvas import *
from .textile_weave import cols, spun, ribs, tiled, stitch
from .textile_print import cloth_grain, bleed
from .textile_asia import boteh_shape, rosebud, leaf
PAT, ALIAS, ART = {}, {}, {}
C = curve


def pat(base="wool", **alias):
    def deco(f):
        k = f.__name__.rstrip("_")
        PAT[k] = (f, base)
        for a, o in alias.items():
            ALIAS[a] = (k, o)
        return f
    return deco


def art(f):
    ART[f.__name__.rstrip("_")] = f
    return f


def uv_(n, m=None):
    """whole-number places round the middle of n x m stitches"""
    return np.meshgrid(np.arange(n) - (n - 1) / 2, np.arange(m or n) - ((m or n) - 1) / 2)


# ================================================================ Maori
@pat("linen", taniko_red=dict(kind="aronui", colors=("#1b1917", "#7a2a1c", "#ddd3b8", "#b98a3c")), taniko_diamond=dict(kind="patiki"), taniko_steps=dict(kind="poutama"), taniko_chevron=dict(kind="kaokao"))
def taniko(colors=None, height=10, kind="aronui"):
    """twined border of Maori cloaks: aronui (triangles), patiki (flounder rhombs), poutama (steps), kaokao (chevrons); black, red, white, gold. For T.border(), belts and headbands"""
    k, r, w, y = cols(colors, "#1b1917", "#8a3020", "#ddd3b8", "#b98a3c")[:4]
    n, m = 32, 36
    x, v = np.meshgrid(np.arange(n), np.arange(m))
    im = np.zeros((m, n, 3), F4) + k
    if kind == "aronui":
        for j, (a, b, d) in enumerate(((w, r, k), (r, k, w), (w, k, r))):
            q = v - j * 12
            on = (q >= 0) & (q < 12)
            f = np.abs((x + 8 * (j % 2)) % 16 - 7.5)
            im[on & (f < 8 - q * .66)] = a
            im[on & (f < 5 - q * .66)] = d
            im[on & (f >= 8 - q * .66)] = b
            im[on & ((q == 11))] = k
    elif kind == "patiki":
        f = np.abs(x % 32 - 15.5) + np.abs(v - 17.5) * .9
        for lim, e in ((99, k), (17, w), (14.5, r), (11, k), (8, w), (5, r), (2.2, w)):
            im[f < lim] = e
        im[(np.abs(v - 17.5) > 14.5)] = r
    elif kind == "poutama":
        q = ((x // 4 + v // 4) % 8)
        for i, e in enumerate((w, w, k, r, r, k, w, k)):
            im[q == i] = e
    else:
        f = (np.abs(x % 16 - 7.5) + v) // 2 % 9
        for i, e in enumerate((w, k, r, r, k, w, k, y, k)):
            im[f == i] = e
    im = np.repeat(np.repeat(im, 8, 0), 8, 1)
    im = spun(im, 4, False, .07, 1)
    h = ribs(m * 8, n * 8, 4) * (.6 + .4 * ribs(m * 8, n * 8, 8, True))
    return Canvas.of(im * (.80 + .20 * h[..., None]), height * n / m, height, hi=h)


@pat("linen", flax_dark=dict(colors=("#4a3524", "#6b4e34", "#1b1917")), korowai=dict(cords=True), flax_white=dict(colors=("#cfc19a", "#ddd3b4", "#1b1917")))
def flax(colors=None, size=18, cords=False, seed=0):
    """body of a Maori cloak: hanging flax fibre held by twined rows; cords: black rolled cords of the korowai"""
    g, t, k = cols(colors, "#b59a66", "#cdb88a", "#1b1917")[:3]
    c = Canvas(size, size, 30, g)
    x, y = c.xy()
    f = noise(c.H, c.W, (3, c.W // 5), seed, 2)
    c.img *= (1 + .22 * f)[..., None]
    c.hi = np.clip(.4 + .5 * f, 0, 1)
    for j in range(int(size / 1.5)):
        yy = (j + .5) * size / int(size / 1.5)
        p = np.arange(0, size, .30)
        c.fill([q for i, a in enumerate(p) for q in thick([(a, yy - .05), (a + .26, yy + .07)], .13, dots=6)], t, hi=1)
    if cords:
        r = np.random.default_rng(seed)
        for i in range(8):
            for j in range(3):
                a = ((i + .5 * (j % 2) + .25) * size / 8, (j + .9) * size / 3)
                L = r.uniform(.24, .32) * size
                q = C([(a[0], a[1]), (a[0] + r.normal(0, .15), a[1] - L * .5), (a[0] + r.normal(0, .3), a[1] - L)], 8, False)
                c.line(q, .20, k, hi=1)
                c.fill([z for e in (-.16, -.06, .06, .16) for z in thick([q[-1], q[-1] + (e * 1.6, -.6)], .05, dots=6)], k, hi=1)
    return c


# ================================================================ formline art of the Northwest Coast. Keys: 0 black, 1 red, 2 ground, 3 blue-green
def ovoid(w=1.0, h=1.0, at=(0, 0), turn=0.0):
    return ccw(place([C([(-.50, -.10), (-.45, .24), (-.24, .45), (0, .50), (.24, .45), (.45, .24), (.50, -.10), (.43, -.36), (.24, -.42), (0, -.36), (-.24, -.42), (-.43, -.36)], 6)], at, (w, h), turn)[0])


def uform(w=1.0, h=1.0, at=(0, 0), turn=0.0, t=.24, flip=False):
    """U with a thick crown and thin legs, open below"""
    a = C([(-.5, -.5, 1), (-.5, .05), (-.40, .38), (0, .5), (.40, .38), (.5, .05), (.5, -.5, 1)], 6, False)
    b = C([(.44, -.5, 1), (.5 - t, .0), (.5 - t * 1.4, .5 - t * 1.5), (0, .5 - t * 1.15), (-.5 + t * 1.4, .5 - t * 1.5), (-.5 + t, .0), (-.44, -.5, 1)], 6, False)
    return ccw(place([np.concatenate([a, b])], at, (w, h), turn, flip)[0])


def tongue(w=1.0, h=1.0, at=(0, 0), turn=0.0):
    """solid filler that fits into a U"""
    return ccw(place([C([(-.36, -.5, 1), (-.42, .02), (-.28, .36), (0, .46), (.28, .36), (.42, .02), (.36, -.5, 1), (0, -.22)], 6)], at, (w, h), turn)[0])


def split_u(w, h, at=(0, 0), turn=0.0, inner=1, t=.24):
    d = turn2(np.array([[0, -h * .10]]), turn)[0]
    return [(uform(w, h, at, turn, t), 0), (tongue(w * .56, h * .66, np.add(at, d), turn), inner)]


def joint(w, h, at=(0, 0), turn=0.0, inner=1):
    """ovoid with an ovoid inside: shoulders, hips, paws"""
    return [(ovoid(w, h, at, turn), 0), (ovoid(w * .74, h * .70, at, turn), 2), (ovoid(w * .50, h * .44, at, turn), inner)]


def eye_(w, h, at=(0, 0), turn=0.0):
    lid = place([C([(-.46, .0, 1), (-.20, .22), (.18, .24), (.46, .02, 1), (.18, -.20), (-.18, -.20)], 6)], at, (w, h), turn)
    return [(ovoid(w, h, at, turn), 0), (ovoid(w * .86, h * .80, at, turn), 2), (thick(lid[0], h * .06, True), 0), (ovoid(w * .40, h * .50, at, turn), 0)]


def feathers(n, w, h, at, step, turn=0.0, inner=1):
    out = []
    for i in range(n):
        out += split_u(w, h * (1 - .06 * i), np.add(at, np.array(step) * i), turn, inner if i % 2 == 0 else 3)
    return out


def claws(at, turn, n=4, s=.5, off=1.15):
    out = []
    for i in range(n):
        a = turn + (i - (n - 1) / 2) * 20
        d = turn2(np.array([[0, 1.0]]), a)[0]
        o = np.add(at, d * s * off)
        out += thick(C([o, o + d * s * .5, o + d * s * .95 + turn2(np.array([[s * .12, 0]]), a)[0]], 5, False), np.linspace(s * .30, .03, 11))
    return [(out, 0)]


def crest_layers(kind="bear"):
    """crest animal, about 10 x 10 round the origin"""
    L = []
    if kind == "bear":
        for s in (1, -1):                                       # ears, legs, arms
            L += split_u(1.9, 2.0, (s * 1.95, 5.0), -s * 14, 1, .26)
            arm = C([(s * 1.9, .1), (s * 3.3, -.35), (s * 4.2, .35), (s * 4.1, 1.5)], 8, False)
            L += [(thick(arm, np.interp(np.linspace(0, 1, len(arm)), [0, .4, 1], [1.5, .95, .7])), 0)]
            L += claws((s * 4.05, 2.15), -s * 4, 4, .72) + joint(1.75, 1.45, (s * 4.05, 2.1), 0, 1)
            leg = C([(s * 1.4, -3.0), (s * 2.9, -2.4), (s * 3.7, -3.2), (s * 3.6, -4.3)], 8, False)
            L += [(thick(leg, np.interp(np.linspace(0, 1, len(leg)), [0, .4, 1], [1.5, 1.05, .75])), 0)]
            L += claws((s * 3.7, -4.7), s * 176, 4, .70) + joint(1.75, 1.4, (s * 3.7, -4.6), 180, 1)
        L += [(ovoid(5.0, 4.6, (0, -1.9), 180), 0), (ovoid(3.9, 3.5, (0, -1.85), 180), 2)]
        L += joint(1.5, 1.2, (0, -1.2), 0, 1) + [(thick(C([(-1.5, -2.1), (0, -2.7), (1.5, -2.1)], 8, False), [.02] + [.30] * 15 + [.02]), 0), (thick(C([(-1.1, -2.75), (0, -3.2), (1.1, -2.75)], 8, False), [.02] + [.24] * 15 + [.02]), 1)]
        for s in (1, -1):
            L += split_u(.95, 1.1, (s * 1.35, -1.0), -s * 12, 3)
        L += [(ovoid(6.6, 5.1, (0, 2.45)), 0), (ovoid(5.6, 4.1, (0, 2.45)), 2)]
        for s in (1, -1):
            L += eye_(1.95, 1.45, (s * 1.35, 2.95), -s * 6)
            L += [(thick(C([(s * .45, 3.75), (s * 1.3, 4.15), (s * 2.3, 3.80)], 8, False), np.interp(np.linspace(0, 1, 17), [0, .5, 1], [.20, .52, .08])), 0)]
            L += [(tongue(.95, 1.1, (s * 2.35, 1.75), s * 160), 1)]
        L += [(C([(-.28, 3.2), (-.72, 2.1), (-.62, 1.72), (-.2, 1.85), (.2, 1.85), (.62, 1.72), (.72, 2.1), (.28, 3.2)], 6), 1), (circle((-.40, 1.98), .15), 2), (circle((.40, 1.98), .15), 2)]
        L += [(ovoid(3.7, 1.25, (0, 1.05), 180), 0), (ovoid(3.2, .80, (0, 1.05), 180), 1), ([rect(x - .20, .86, x + .20, 1.24, .1) for x in np.linspace(-1.1, 1.1, 5)], 2)]
    elif kind in ("raven", "eagle"):
        hook = kind == "eagle"
        L += [(C([(-1.9, 1.2), (-.2, 1.9), (1.8, .8), (3.4, -1.0), (4.4, -3.1), (3.3, -3.4), (1.2, -3.0), (-.8, -1.7), (-2.0, -.2)], 8), 0), (C([(-1.3, .8), (-.1, 1.25), (1.5, .25), (2.7, -1.1), (3.4, -2.6), (1.3, -2.4), (-.5, -1.3), (-1.4, -.1)], 8), 2)]
        for i in range(4):                                      # tail and wing
            L += split_u(.95, 2.4, (3.2 + i * .62, -3.9 + i * .52), 214 + i * 6, 1 if i % 2 == 0 else 3)
        for i in range(5):
            L += split_u(1.02, 3.5 - i * .30, (-.55 + i * .86, -2.4 + i * .18 - (.4 if i == 0 else 0)), 186 + i * 5, 1 if i % 2 == 0 else 3)
        L += joint(2.7, 2.0, (.35, -.15), -24, 1)
        L += [(thick([(-.6, -1.9), (-1.2, -3.7)], [.7, .42]), 0)] + claws((-1.35, -3.9), 168, 3, .95, .30) + joint(1.1, .9, (-1.3, -3.7), 0, 3)
        L += [(ovoid(4.0, 3.3, (-1.9, 3.1), 8), 0), (ovoid(3.15, 2.45, (-1.85, 3.1), 8), 2)]
        if hook:
            L += [(C([(-3.3, 4.3, 1), (-4.6, 4.1), (-5.6, 3.1), (-5.5, 1.7), (-5.1, 1.2, 1), (-4.8, 2.0), (-4.2, 2.5), (-3.2, 2.45, 1)], 7), 0), (C([(-3.4, 3.8), (-4.4, 3.65), (-4.95, 3.0), (-4.5, 2.95), (-3.5, 2.95)], 6), 1), (C([(-3.2, 2.2, 1), (-4.4, 2.1), (-4.6, 1.75, 1), (-3.0, 1.6, 1)], 6), 0)]
        else:
            L += [(C([(-3.2, 4.2, 1), (-4.8, 3.75), (-6.2, 2.75), (-6.6, 2.0, 1), (-5.2, 2.35), (-3.3, 2.75, 1)], 7), 0), (C([(-3.4, 3.7), (-4.7, 3.3), (-5.6, 2.7), (-4.6, 2.75), (-3.5, 3.0)], 6), 1), (C([(-3.2, 2.45, 1), (-4.8, 2.05), (-5.8, 1.75, 1), (-4.6, 1.55), (-3.0, 1.75, 1)], 6), 0)]
        L += eye_(1.85, 1.45, (-1.9, 3.35), 4) + [(thick(C([(-2.9, 4.25), (-1.9, 4.6), (-.7, 4.2)], 8, False), np.interp(np.linspace(0, 1, 17), [0, .5, 1], [.10, .5, .10])), 0)]
        L += split_u(1.1, 1.5, (-.2, 4.7), -38, 1, .28) + [(tongue(.8, .9, (-.75, 2.35), 200), 1)]
    else:                                                       # killer whale
        out = C([(-5.4, -.6, 1), (-4.6, 1.0), (-2.6, 1.9), (.4, 1.9), (2.6, .9), (4.0, -.2), (5.1, 1.5), (6.0, 2.2, 1), (5.9, .3), (5.3, -1.0), (5.7, -2.4), (5.4, -3.6, 1), (4.3, -2.6), (3.6, -1.5), (1.4, -1.8), (-1.4, -2.2), (-3.8, -1.9)], 8)
        L += [(out, 0), (C([(-4.6, -.6), (-3.9, .65), (-2.2, 1.3), (.3, 1.3), (2.3, .4), (3.5, -.5), (3.1, -.95), (1.2, -1.2), (-1.4, -1.6), (-3.6, -1.35)], 8), 2)]
        fin = C([(-.8, 1.7, 1), (.1, 3.6), (1.6, 5.6), (2.0, 5.4), (1.5, 3.6), (1.6, 1.5, 1)], 7)
        L += [(fin, 0), (C([(-.1, 1.9), (.5, 3.4), (1.45, 4.9), (1.1, 3.4), (1.1, 1.8)], 6), 1), (circle((.62, 2.55), .42), 2), (circle((.62, 2.55), .22), 0)]
        L += [(C([(-1.9, -1.6, 1), (-2.6, -3.2), (-1.6, -4.4), (-.5, -3.6), (-.2, -1.8, 1)], 7), 0)] + joint(1.15, .95, (-1.35, -2.5), 0, 1) + [(tongue(.7, 1.0, (-1.45, -3.45), 180), 3)]
        L += eye_(1.7, 1.25, (-3.0, .25), 6) + [(thick(C([(-3.9, .95), (-3.0, 1.35), (-1.9, 1.1)], 8, False), np.interp(np.linspace(0, 1, 17), [0, .5, 1], [.08, .40, .08])), 0)]
        L += [(thick(C([(-5.1, -.65), (-3.9, -.75), (-2.7, -1.05)], 8, False), .34), 0), ([rect(x - .13, -.80 - (x + 4.6) * .14, x + .13, -.52 - (x + 4.6) * .14, .06) for x in np.linspace(-4.7, -3.0, 6)], 2)]
        for i in range(4):
            L += split_u(.95, 1.15, (-.9 + i * .95, -.35 - i * .06), 180 + i * 4, 1 if i % 2 == 0 else 3)
        L += joint(1.15, .95, (3.1, -.45), -30, 1) + [(tongue(.65, 1.0, (5.25, .9), -30), 1), (tongue(.6, 1.0, (5.15, -2.4), 205), 1)]
        L += [(thick(C([(-4.0, 1.3), (-4.5, 2.4), (-5.4, 2.6)], 7, False), np.linspace(.30, .05, 15)) + thick(C([(-4.0, 1.3), (-3.8, 2.5), (-3.1, 3.0)], 7, False), np.linspace(.30, .05, 15)), 3)]
    return L


@art
def formline(kind="bear", colors=None, size=60, ground=False):
    """Tlingit crest in black, red and blue-green: bear, raven, eagle, whale"""
    k, r, g, t = cols(colors, "#17171a", "#a02a20", "#e0d8c4", "#3f7f7a")[:4]
    c = Canvas(size, size, 900 / size, g, tile=False, alpha=not ground)
    c.draw(crest_layers(kind), [k, r, g, t], (size * (.53 if kind in ("raven", "eagle") else .49), size * .48), size / 13.2)
    return c


@art
def button_crest(kind="raven", color="#a02420", ground="#1b2238", pearl="#dcdcd2", size=70):
    """crest cut from red cloth and outlined with mother-of-pearl buttons, for the back of a button blanket"""
    c = Canvas(size, size, 1000 / size, color, tile=False, alpha=True)
    s, o = size / 13.2, (size * (.53 if kind in ("raven", "eagle") else .49), size * .48)
    L = crest_layers(kind)
    c.draw([q for q in L if q[1] in (0, 2)], [color, None, ground], o, s, hi=.5)
    c.draw([q for q in L if q[1] in (1, 3)], [None, color, None, color], o, s, hi=.5)
    P = []
    for q, k in L:
        if k in (0, 2) and isinstance(q, np.ndarray):
            z = place(q, o, s)[0]
            if np.ptp(z, axis=0).max() > size * .16:
                P.append(resample(z, size * .0185, True))
    P = np.concatenate(P)
    keep = []
    for p in P:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > (size * .014) ** 2 for q in keep):
            keep.append(p)
    c.dots(keep, size * .0062, pearl, hi=1, gloss=1), c.dots(keep, size * .0020, shade(pearl, .55), hi=.6)
    return c


@pat("wool")
def chilkat(colors=None, size=110, seed=0):
    """Chilkat robe: crest faces in black, yellow and blue-green on white, black and yellow borders. One repeat goes once round the body, its middle belongs on the back: T.flat_uv(o, back=True) or at=(55, 0)"""
    k, y, w, b = cols(colors, "#1a1a1c", "#c9a63c", "#ddd6c2", "#4a8078")[:4]
    h = size * .78
    c = Canvas(size, h, 8, w)
    c.fill(rect(0, 0, size, h), k), c.fill(rect(size * .03, h * .02, size * .97, h * .96), y), c.fill(rect(size * .062, h * .055, size * .938, h * .92), k), c.fill(rect(size * .075, h * .072, size * .925, h * .905), w)
    P = [k, b, w, y]
    c.draw(crest_layers("bear"), P, (size / 2, h * .50), (size * .047, h * .069))
    for s in (1, -1):
        x = size / 2 + s * size * .365
        c.fill(rect(size / 2 + s * size * .283 - .5, h * .08, size / 2 + s * size * .283 + .5, h * .90), k)
        for i, yy in enumerate((.80, .56, .32)):
            c.draw(joint(1, .8, (0, 0), 0, 1), P, (x, h * yy), size * .092)
            c.draw(eye_(1, .74), P, (x - s * size * .052, h * (yy - .115)), size * .062)
            c.draw(split_u(1, 1.0, (0, 0), 0, 3 if i % 2 else 1), P, (x + s * size * .048, h * (yy - .118)), size * .068, 180 if i % 2 else 0)
        for i in range(4):
            c.draw(split_u(1, 1.1, (0, 0), 0, 1 if i % 2 else 3), P, (x + (i - 1.5) * size * .034, h * .135), size * .034)
    im = c.img
    n = int(size / .42)                                         # twined: stitches
    q = im[(np.arange(int(n * .78)) * c.H // int(n * .78) + 1)[:, None], (np.arange(n) * c.W // n + 1)[None]]
    q = np.repeat(np.repeat(q, 5, 0), 5, 1)
    return Canvas.of(spun(q, 5, False, .05, seed) * (.84 + .16 * ribs(*q.shape[:2], 5))[..., None], size, h, hi=ribs(*q.shape[:2], 5))


@pat("wool")
def ravenstail(colors=None, size=30):
    """older geometric twining of the Tlingit: black nets and yellow bars on white"""
    w, k, y = cols(colors, "#ddd6c2", "#1a1a1c", "#c9a63c")[:3]
    x, v = uv_(72)
    im = np.zeros((72, 72, 3), F4) + w
    d = (np.abs(x) + np.abs(v)) % 18
    im[(d < 2)] = k
    im[(np.abs(d - 9) < 2.1)] = k
    im[(np.abs(d - 9) < .9)] = w
    im[np.maximum(np.abs(x), np.abs(v)) < 5] = k
    im[np.maximum(np.abs(x), np.abs(v)) < 3] = y
    im[np.abs(v) > 33] = y
    im[(np.abs(v) > 31) & (np.abs(v) < 33.1)] = k
    q = np.repeat(np.repeat(im, 6, 0), 6, 1)
    return Canvas.of(spun(q, 6, False, .06, 1), size, hi=ribs(*q.shape[:2], 6))


# ================================================================ beads and quills
def beaded(x, bead=.20, px=9, lane=0, seed=0):
    """glass beads from a chart of colours (rows, columns, 3); lane: beads across one sewn lane, which arches up"""
    H, W = x.shape[:2]
    t = (np.arange(px) + .5) / px * 2 - 1
    a, b = np.meshgrid(t, t)
    d = np.clip(1 - (a / .98) ** 2 - (b / .88) ** 4, 0, 1)
    dome = np.sqrt(d).astype(F4)
    sh = np.tile(.30 + .70 * dome ** .6, (H, W))
    r = np.random.default_rng(seed)
    v = np.repeat(np.repeat(1 + r.normal(0, .07, (H, W, 1)), px, 0), px, 1)
    im = np.repeat(np.repeat(x, px, 0), px, 1) * v * sh[..., None]
    g = np.tile((np.hypot(a + .30, b - .35) < .24).astype(F4), (H, W))
    im = im + (1 - im) * g[..., None] * .35
    hi = np.tile(dome, (H, W))
    if lane:
        arch = np.sin(np.pi * ((np.arange(W * px) / px) % lane) / lane) ** .7
        hi = hi * .45 + .55 * arch[None]
        im = im * (.80 + .20 * arch[None, :, None])
    return Canvas.of(np.clip(im, 0, 1).astype(F4), W * bead, H * bead, hi=hi.astype(F4), gl=np.tile((dome > .3).astype(F4), (H, W)))


BEAD = dict(W="#ddd9cc", B="#1f3f8a", R="#9e1f22", Y="#d9b23c", G="#2f6a48", T="#4f9fb8", K="#17171b", P="#c9788a", O="#cf6a2a", S="#8fb3cf", N="#24284a")


@pat("beads", beadwork_blue=dict(ground="S"), beadwork_crow=dict(kind="crow", ground="S"), beadwork_stripe=dict(kind="bars"), beadwork_red=dict(ground="R"))
def beadwork(colors=None, kind="lakota", ground="W", lanes=5, bead=.20):
    """Plains lane stitch for strips on shirts, leggings, blankets and moccasins; one repeat is lanes x 1.6 cm wide. kind: lakota (stepped triangles with forks), crow (hourglass), bars.
    For a strap: o.lay(points, 8, T.strip("beadwork", 8))"""
    B = {k: rgb(v) for k, v in {**BEAD, **(colors if isinstance(colors, dict) else {})}.items()}
    n, m = lanes * 8, lanes * 14
    x, v = uv_(n, m)
    u, w = np.abs(x), np.abs(v)
    im = np.zeros((m, n, 3), F4) + B[ground]
    A = lambda q, k: im.__setitem__(q, B[k])
    if kind == "lakota":
        s = u // 2 + w // 3
        for lim, k in ((9.5, "N"), (8.5, "Y"), (7.5, "R"), (4.5, "G"), (3.5, "W"), (2.5, "N")):
            A(s < lim * n / 40, k)
        e = (m / 2 - w)
        s2 = (n / 2 - u) // 2 + e // 3
        for lim, k in ((7.5, "N"), (6.5, "R"), (3.5, "Y"), (1.5, "N")):
            A(s2 < lim * n / 40, k)
        for d in (0, 5):
            A((u >= n * .10 + d - .5) & (u < n * .10 + d + .6) & (w > m * .30) & (w < m * .38), "N")
        A(e < 1, "N")
    elif kind == "crow":
        A(u * m < w * n * .92, "R"), A(u * m < w * n * .92 - 90, "N"), A(u * m < w * n * .92 - 220, "Y"), A(u * m < w * n * .92 - 420, "G")
        A((u > n / 2 - 2.6), "N"), A((u > n / 2 - 1.6), "W"), A(w < 1, "W")
        A((u + w * .5 < 7), "N"), A((u + w * .5 < 5), "P")
    else:
        q = (v + m / 2) // 1 % 28
        for a, b, k in ((0, 5, "R"), (5, 6, "W"), (6, 8, "N"), (14, 16, "Y"), (16, 18, "R"), (18, 20, "Y")):
            A((q >= a) & (q < b), k)
        A((u > n / 2 - 2.6), "N")
    return beaded(im, bead, 9, 8, 1)


@pat("beads", zulu_blue=dict(ground="B"), zulu_red=dict(ground="R"), zulu_black=dict(ground="K"))
def zulu_beads(colors=None, ground="W", bead=.24, kind=0):
    """Zulu bead panels: triangles, rhombs and zigzags in white, red, black, green, blue and pink"""
    B = {k: rgb(v) for k, v in {**BEAD, **(colors if isinstance(colors, dict) else {})}.items()}
    n, m = 40, 64
    x, v = uv_(n, m)
    u = np.abs(x)
    im = np.zeros((m, n, 3), F4) + B[ground]
    q = v + m / 2
    a = (q < 40)
    f = u + np.abs(q - 20)
    for lim, k in ((20, "R" if ground != "R" else "W"), (16, "K"), (13, "G"), (9, "Y"), (5, "R"), (2.2, "W")):
        im[a & (f < lim)] = B[k]
    z = (np.abs(x % 10 - 5) + q) // 2 % 9
    for i, k in enumerate("KKRRPPGGW"):
        im[~a & (z == i)] = B[k]
    im[(q == 40) | (q == 63)] = B["K"]
    return beaded(im, bead, 9, 0, 2)


@pat("leather", quill_blue=dict(colors=("#3f6f96", "#9e2a24", "#d9b23c", "#ded8c6", "#4a2f4a")))
def quillwork(colors=None, lanes=4, lane=1.7, height=16):
    """dyed porcupine quills, folded and sewn in lanes: red with yellow, white and purple blocks; for strips"""
    r, w, y, p, b = cols(colors, "#a02a20", "#ded8c6", "#d3a63a", "#4a2f4a", "#3f6f96")[:5]
    c = Canvas(lanes * lane, height, 34, r)
    H = c.H
    blocks = [(0, .16, r), (.16, .20, y), (.20, .26, p), (.26, .30, w), (.30, .46, r), (.46, .50, w), (.50, .56, b), (.56, .60, y), (.60, 1.01, r)]
    x, yy = c.xy()
    f = yy / height
    i = (x // lane).astype(int)
    for a, b_, k in blocks:
        c.lay((((f + .5 * (i % 2 == 1) * 0) >= a) & (f < b_)).astype(F4), k)
    d = np.abs(x % (lane * 2) - lane) / lane + np.abs(f - .80) / .16
    for lim, k in ((1.0, y), (.66, p), (.33, w)):
        c.lay((d < lim).astype(F4), k)
    t = (yy + .10 * np.abs((x % lane) / lane - .5) * 2) * (2 * np.pi / .17)
    q = .5 + .5 * np.sin(t)
    arch = np.sin(np.pi * (x % lane) / lane) ** .5
    c.img *= (.66 + .34 * q ** .5 * arch)[..., None] * (1 + .06 * noise(c.H, c.W, (c.H // 6, lanes), 3))[..., None]
    c.hi = (q * .4 + arch * .6).astype(F4)
    c.gl = np.full((c.H, c.W), .7, F4)
    return c


@pat("leather", parfleche_blue=dict(colors=("#d6c49a", "#2f4a7a", "#a83a2a", "#c99a3a", "#2a211b")))
def parfleche(colors=None, size=34):
    """painted rawhide: triangles, rhombs and hourglasses with thin dark outlines"""
    g, r, b, y, k = cols(colors, "#d6c49a", "#a83a2a", "#2f5a7a", "#c99a3a", "#2a211b")[:5]
    c = Canvas(size, size * 1.4, 20, g)
    W, H = c.w, c.h
    T = lambda P, e: (c.fill([ccw(np.array(P, float) * (W, H))], e), c.line(np.array(P, float) * (W, H), .28, k, True))
    for x0 in (0, .5):
        T([(x0 + .02, .02), (x0 + .48, .02), (x0 + .48, .98), (x0 + .02, .98)], g)
        T([(x0 + .02, .5), (x0 + .25, .76), (x0 + .48, .5), (x0 + .25, .24)], r), T([(x0 + .12, .5), (x0 + .25, .64), (x0 + .38, .5), (x0 + .25, .36)], y), T([(x0 + .20, .5), (x0 + .25, .56), (x0 + .30, .5), (x0 + .25, .44)], b)
        for s, y0 in ((1, .02), (-1, .98)):
            T([(x0 + .02, y0), (x0 + .25, y0 + s * .20), (x0 + .48, y0)], b), T([(x0 + .12, y0), (x0 + .25, y0 + s * .12), (x0 + .38, y0)], y)
        for s, xx in ((1, x0 + .02), (-1, x0 + .48)):
            for q in (.30, .70):
                T([(xx, q - .10), (xx + s * .10, q), (xx, q + .10)], "#3f6a4a")
    c.img *= (1 + .10 * noise(c.H, c.W, (9, 7), 3, 4))[..., None]
    return c


# ================================================================ quilts and folk stitching
@pat("cotton", star_quilt_red=dict(colors=("#ded8c8", "#a3251f", "#d9a63a", "#23365f", "#e2c46a", "#7a1f22")))
def star_quilt(colors=None, size=120, n=6):
    """Lakota star quilt: one great eight-pointed star of small rhombs; middle of the picture = middle of the star"""
    c_ = cols(colors, "#ded8c8", "#a3251f", "#cf6a2a", "#d9a63a", "#e2c46a", "#4f8fae", "#23365f")
    g, P = c_[0], c_[1:]
    c = Canvas(size, size, 1150 / size, g)
    R = size * .485 / (1 + math.sqrt(.5)) / n * 1.0
    o = np.array([size / 2, size / 2])
    seams = []
    for k in range(8):
        a, b = turn2(np.array([[1.0, 0]]), 45 * k)[0] * R, turn2(np.array([[1.0, 0]]), 45 * k + 45)[0] * R
        for i in range(n):
            for j in range(n):
                q = np.array([o + i * a + j * b, o + (i + 1) * a + j * b, o + (i + 1) * a + (j + 1) * b, o + i * a + (j + 1) * b])
                c.fill([ccw(q)], P[(i + j) % len(P)])
                seams.append(q)
    x, y = c.xy()
    s = np.minimum(np.abs((x + y) % (size / 14) - size / 28), np.abs((x - y) % (size / 14) - size / 28))
    hi = step(s, 0, .5)
    m = Canvas(size, size, 1150 / size, "#fff")
    for q in seams:
        m.line(q, .22, "#000", True)
    c.hi = blur(np.minimum(hi, m.img[..., 0]), 2)
    c.img *= (.86 + .14 * c.hi)[..., None]
    return cloth_grain(c, .05)


@pat("cotton", lifida=dict(colors=("#a3251f", "#d9a63a", "#e0d6c0", "#1b1b20", "#26407c"), size=36, kind="diamond"), patchwork=dict(kind="block"), quilt_rags=dict(kind="rags", colors=("#6b6a60", "#8a7a5e", "#4a4f5c", "#7a4a3a", "#9a927e", "#54483a")))
def quilt(colors=None, size=42, kind="triangle", seed=1):
    """pieced quilts: triangle, block (squares of printed cotton), diamond (Hausa and Fulani horse armour, lifida), rags (a beggar's patched coat)"""
    P = cols(colors, "#a3251f", "#d9a63a", "#e0d6c0", "#23365f", "#4a6a42")
    c = Canvas(size, size, 24, P[0])
    r = np.random.default_rng(seed)
    n = 4 if kind != "rags" else 5
    s = size / n
    x, y = c.xy()
    H = np.ones((c.H, c.W), F4)
    for i in range(n):
        for j in range(n):
            o = np.array([i * s, j * s])
            sq = lambda *p: np.array(p, float) * s + o
            k = [P[int(v)] for v in r.permutation(len(P))[:4]]
            if kind == "triangle":
                c.fill(sq((0, 0), (1, 0), (0, 1)), k[0]), c.fill(sq((1, 0), (1, 1), (0, 1)), k[1])
            elif kind == "diamond":
                q = (i + j) % 2
                c.fill(sq((0, 0), (1, 0), (1, 1), (0, 1)), P[(i + 2 * j) % len(P)])
                c.fill(sq((.5, 0), (1, .5), (.5, 1), (0, .5)), P[(i + 2 * j + 2) % len(P)]), c.fill(sq((.5, .25), (.75, .5), (.5, .75), (.25, .5)), P[(i + 2 * j + 3 + q) % len(P)])
            elif kind == "block":
                c.fill(sq((0, 0), (1, 0), (1, 1), (0, 1)), k[0])
                z = int(r.integers(4))
                if z == 0:
                    c.dots([o + (a, b) for a in np.arange(.7, s, 1.4) for b in np.arange(.7, s, 1.4)], .24, k[1])
                elif z == 1:
                    for a in np.arange(.6, s, 1.2):
                        c.fill(rect(o[0] + a, o[1], o[0] + a + .4, o[1] + s), k[1])
                elif z == 2:
                    for a in np.arange(.9, s, 2.2):
                        for b in np.arange(.9, s, 2.2):
                            c.draw(rosebud((0, 1, 1), 5), [k[1], k[2]], o + (a, b), 1.3)
            else:
                c.fill([ccw(sq(*[(a + r.normal(0, .08), b + r.normal(0, .08)) for a, b in ((-.1, -.1), (1.1, -.05), (1.05, 1.1), (-.05, 1.05))]))], shade(k[0], r.uniform(.8, 1.2)))
                p = sq(*[(a + r.normal(0, .05), b + r.normal(0, .05)) for a, b in ((.02, .02), (.98, .05), (.95, .98), (.05, .95))])
                L = resample(p, .62, True)
                d = np.roll(L, -1, 0) - L
                c.fill([q for a, b in zip(L[::2], d[::2]) for q in thick([a, a + b * .7], .09, dots=6)], "#c9bfa6")
    e = np.minimum(np.abs((x + s / 2) % s - s / 2), np.abs((y + s / 2) % s - s / 2))
    q = np.minimum(np.abs((x + y) % (s / 2) - s / 4), np.abs((x - y) % (s / 2) - s / 4)) if kind != "rags" else e + 1
    c.hi = np.minimum(step(e, 0, .35), .35 + .65 * step(q, 0, .5))
    c.img *= (.82 + .18 * c.hi)[..., None]
    return cloth_grain(c, .06, seed)


FOLK = {"star": "#.......# ##.....## .##.#.##. ..#####.. .##.#.##. ##.....## #.......#", "bird": "...##...... ..####..... ...###..... ....####... ..########. ...######## ....#####.. .....#.#... ....##.##..", "rose": "...#.#.#... ..#######.. .##..#..##. ###.###.### .#.#####.#. ##.##.##.## .#.#####.#. ###.###.### .##..#..##. ..#######.. ...#.#.#..."}


@pat("linen", cross_stitch_blue=dict(colors=("#ded8c8", "#24407c", "#24407c")), cross_stitch_black=dict(colors=("#ded8c8", "#a3251f", "#1d1b1e")))
def cross_stitch(colors=None, height=8, motif="rose"):
    """red folk embroidery of eastern Europe on linen (rose, star, bird), a border for hems, cuffs, collars and shirt fronts"""
    g, r, k = cols(colors, "#ded8c8", "#a3251f", "#7a1a1c")[:3]
    m = chart(FOLK[motif], {".": (0, 0, 0), "#": (1, 1, 1)})[..., 0]
    w = m.shape[1] + 5
    top = np.zeros((4, w))
    top[1] = 1
    top[2, ::2] = 1
    top[3, ::4] = 1
    M = np.zeros((m.shape[0] + 12, w))
    M[6:6 + m.shape[0], 2:2 + m.shape[1]] = m
    M[M.shape[0] // 2, [0, w - 1]] = 1
    M[:4], M[-4:] = top, top[::-1]
    px = 12
    t = (np.arange(px) + .5) / px * 2 - 1
    a, b = np.meshgrid(t, t)
    X = np.clip(1.25 - np.minimum(np.abs(a - b), np.abs(a + b)) * 2.2, 0, 1) * (np.maximum(np.abs(a), np.abs(b)) < .96)
    s = np.tile(X, M.shape).astype(F4) * np.repeat(np.repeat(M, px, 0), px, 1)
    im = np.zeros(s.shape + (3,), F4) + g
    e = np.repeat(np.repeat(np.where((np.arange(M.shape[0])[:, None] < 4) | (np.arange(M.shape[0])[:, None] >= M.shape[0] - 4), 1, 0) * np.ones((1, w)), px, 0), px, 1)[..., None]
    im = im + ((r * (1 - e) + k * e) - im) * np.clip(s * 1.3, 0, 1)[..., None]
    return cloth_grain(Canvas.of(im.astype(F4), height * w / M.shape[0], height, hi=s), .05)


@pat("cotton", bandana_blue=dict(colors=("#22355f", "#ded8c8", "#17171b")), bandana_black=dict(colors=("#1b1b20", "#ded8c8", "#1b1b20")))
def bandana(colors=None, size=15):
    """printed neckerchief: white botehs, dots and small flowers on turkey red"""
    g, w, k = cols(colors, "#9e1f22", "#ded8c8", "#1b1b20")[:3]
    c = Canvas(size, size, 40, g)
    for o, t in (((.25, .25), 0), ((.75, .75), 180)):
        o = np.array(o) * size
        for f, e in ((1, w), (.88, k), (.74, w), (.62, g)):
            c.fill(place(boteh_shape(), o, size * .36 * f, t), e)
        c.draw(rosebud((0, 1, 0), 6), [w, g], o + turn2(np.array([[0, -size * .05]]), t)[0], size * .10)
        c.dots([o + turn2(np.array([[math.cos(a) * size * .17, math.sin(a) * size * .20 - size * .01]]), t)[0] for a in np.arange(0, 6.28, .39)], size * .010, w)
    for o in ((.75, .25), (.25, .75)):
        o = np.array(o) * size
        c.draw(rosebud((0, 1, 0), 8), [w, k], o, size * .20)
        c.dots([o + (math.cos(a) * size * .145, math.sin(a) * size * .145) for a in np.arange(0, 6.28, .5236)], size * .011, w)
    for x in np.arange(0, 1, .125):
        c.dots([(x * size, 0), (0, x * size), (x * size, size / 2), (size / 2, x * size)], size * .012, w)
    return cloth_grain(bleed(c, 1, .7), .05)


@pat("silk")
def ribbonwork(colors=None, height=9):
    """silk ribbons cut and sewn in mirrored steps, borders of Prairie and Plains blankets and skirts"""
    a, b, d, g = cols(colors, "#a3251f", "#2f5a7a", "#d9a63a", "#1d2038")[:4]
    c = Canvas(height * .9, height, 34, g)
    w = c.w
    for y0, y1, e in ((.04, .30, b), (.70, .96, d)):
        c.fill(rect(0, y0 * height, w, y1 * height), e, hi=.6)
    S = C([(.5, .5, 1), (.36, .62), (.42, .74), (.26, .70), (.14, .84), (.08, .66), (0, .60, 1), (0, .40, 1), (.08, .34), (.14, .16), (.26, .30), (.42, .26), (.36, .38)], 6)
    for f in (False, True):
        q = np.array(S) * (w, height)
        c.fill([ccw(q * (-1, 1) + (w, 0) if f else q)], a, hi=1)
    c.fill(diamond((w / 2, height / 2), w * .22, height * .30), d, hi=1), c.fill(diamond((0, height / 2), w * .16, height * .22), b, hi=1)
    c.hi = blur(c.hi, 2)
    return c
