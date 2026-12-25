"""Badges, crests, crosses and pictures for cloth. Every function of ART draws one picture as a Canvas (cm) with a clear ground; heraldic motifs are lists [(shape, colour key), ...] about 1 high round the origin."""
from .textile_canvas import *
from .textile_weave import cols
from .textile_asia import tulip, rosebud, leaf, ruyi, dragon, horns, carnation
from .textile_native import ART as _N
ART = {}
C = curve
RED, WHITE, BLUE, GOLD, BLACK, GREEN = "#a3251f", "#ded9cc", "#24407c", "#d3a63a", "#1a1a1d", "#2f6a40"


def art(f):
    ART[f.__name__.rstrip("_")] = f
    return f


def sheet(w, h=None, px=None):
    h = h or w
    return Canvas(w, h, px or min(60, 700 / max(w, h)), "#808080", tile=False, alpha=True)


def sew(c, step_=.09, amp=.13, turn=35):
    """satin stitches: fine slanting threads, raised where something was sewn"""
    x, y = c.xy()
    a = math.radians(turn)
    q = .5 + .5 * np.sin((x * math.cos(a) + y * math.sin(a)) * 2 * np.pi / max(step_, 2.6 / c.px))
    c.img *= (1 - amp * (1 - q))[..., None]
    al = c.al if c.al is not None else np.ones((c.H, c.W), F4)
    c.hi = np.clip(blur(np.maximum(c.hi, al * .5), max(1, c.px * .05)) * (.8 + .2 * q), 0, 1)
    return c


# ================================================================ motifs
def fleur():
    a = C([(0, .5, 1), (.13, .24), (.10, .02), (.05, -.12), (-.05, -.12), (-.10, .02), (-.13, .24)], 7)
    b = C([(.04, -.12), (.15, .10), (.30, .22), (.40, .08), (.33, -.06), (.27, .02), (.20, -.02), (.12, -.14)], 7)
    f = C([(.03, -.16), (.14, -.26), (.24, -.40), (.10, -.36), (0, -.5, 1), (-.10, -.36), (-.24, -.40), (-.14, -.26), (-.03, -.16)], 6)
    return [(both(b) + [a, f], 0), (rect(-.22, -.16, .22, -.09, .02), 1)]


def crown(n=5, arches=True):
    q = [rect(-.42, -.30, .42, -.14, .03)]
    for i in range(n):
        x = (i / (n - 1) - .5) * .92
        q += [ccw(np.array([(x * .86 - .085, -.16), (x * .86 + .085, -.16), (x, .10 + .06 * (1 - abs(x)))])), circle((x, .13 + .06 * (1 - abs(x))), .045)]
    if arches:
        q += both(thick(C([(.40, .10), (.30, .30), (0, .36)], 7, False), .05)) + [circle((0, .41), .055), rect(-.02, .42, .02, .56), rect(-.06, .48, .06, .52)]
    return [(q, 0), ([circle((x, -.22), .035) for x in (-.28, 0, .28)], 1)]


def eagle(heads=1, crowns=True, orb=False, turn=-1):
    """heraldic eagle; keys 0 bird, 1 lines, 2 beak, claws and crowns, 3 tongue"""
    w, ln = [], []
    for i in range(8):                                          # wing: feathers fan from upwards to downwards
        t = i / 7
        o = np.array([.09 + .05 * math.sin(t * 3), .14 - .10 * t])
        a = math.radians(74 - 118 * t)
        L = .40 + .13 * math.sin(t * math.pi * .8)
        d = np.array([math.cos(a), math.sin(a)])
        P = C([o, o + d * L * .55 + (.05, .03 * (1 - t)), o + d * L + (0, -.05 - .05 * t)], 6, False)
        w += thick(P, np.interp(np.linspace(0, 1, len(P)), [0, .5, .85, 1], [.07, .085, .07, .015]))
        ln += thick(P[3:-1], .010)
    w += thick(C([(.06, .16), (.20, .30), (.27, .46), (.20, .52)], 7, False), np.linspace(.13, .05, 22))
    for i in range(3):
        w += thick(C([(.02 + i * .02, -.18), (.05 + i * .07, -.34), (.04 + i * .10, -.48 + i * .035)], 6, False), np.linspace(.06, .045, 13))
    ln += thick([(.06, -.24), (.10, -.42)], .01)
    leg = thick(C([(.07, -.10), (.16, -.20), (.24, -.27)], 6, False), np.linspace(.09, .04, 13))
    cl = sum([thick(C([(.24, -.27), np.array((.24, -.27)) + turn2(np.array([.05, 0]), e), np.array((.24, -.27)) + turn2(np.array([.085, -.01]), e - 25)], 5, False), np.linspace(.028, .008, 11)) for e in (-95, -50, -5, 60)], [])
    body = C([(0, .26), (.09, .16), (.115, .0), (.08, -.16), (0, -.26), (-.08, -.16), (-.115, .0), (-.09, .16)], 7)
    head, beak, tong = [], [], []
    for s in ((1, -1) if heads == 2 else (-turn,)):
        n = thick(C([(0, .16), (s * .05, .26), (s * (.09 if heads == 2 else .02), .34), (s * (.10 if heads == 2 else .02), .39)], 7, False), np.linspace(.13, .075, 22)) + [ellipse((s * (.115 if heads == 2 else .03), .40), .058, .046)]
        head += n
        x = s * (.115 if heads == 2 else .03)
        beak += [ccw(C([(x + s * .04, .425, 1), (x + s * .12, .415), (x + s * .135, .365, 1), (x + s * .10, .385), (x + s * .04, .385, 1)], 5))]
        tong += thick([(x + s * .05, .37), (x + s * .13, .345)], .012)
        ln += [circle((x + s * .015, .408), .010)]
        if crowns:
            beak += place(crown(3, False)[0][0], (x - s * .005, .475), .13)
    out = [(both(w) + both(leg) + [body] + head, 0), (both(ln) + sum([thick(C([(-.07, y), (0, y - .03), (.07, y)], 5, False), .010) for y in (.12, .04, -.04, -.12)], []), 1), (both(cl) + beak, 2), (tong, 3)]
    if heads == 2 and crowns:
        out += [(q, 2 if k == 0 else 3) for q, k in [(place(s, (0, .58), .20), k) for s, k in crown(5)]]
    if orb:
        out += [([circle((.36, -.25), .055), rect(.35, -.20, .37, -.13), rect(.335, -.175, .385, -.155)] + thick([(-.20, -.36), (-.36, -.12)], .025) + [circle((-.37, -.105), .03)], 2)]
    return out


def lion(sword=False, staff=False, crowned=False, kind="lion"):
    """lion (or kind="tiger") walking to the left, 1 wide; keys 0 body, 1 lines, 2 what it carries"""
    k = .1
    P = lambda *p: [(q[0] * k, (q[1] - 3.6) * k) + tuple(q[2:]) for q in p]
    leg = lambda p, w: thick(C(P(*p), 6, False), np.interp(np.linspace(0, 1, (len(p) - 1) * 6 + 1), np.linspace(0, 1, len(w)), np.array(w) * k))
    cat = kind == "tiger"
    far = leg([(-1.2, 3.0), (-.9, 1.8), (-1.15, .85), (-1.1, .40), (-1.75, .27)], (1.5, .95, .62, .60, .46)) + leg([(2.3, 3.3), (2.7, 2.1), (2.1, 1.2), (2.3, .45), (1.65, .27)], (1.8, 1.05, .60, .56, .46))
    body = [ccw(C(P((-2.6, 3.3), (-2.0, 4.7), (-.4, 4.85), (1.2, 4.5), (2.8, 4.75), (3.8, 3.9), (3.5, 2.6), (2.2, 2.3), (.6, 2.75), (-1.0, 2.1), (-2.3, 2.2)), 7))]
    F1, W1, F2, W2 = [(-1.9, 3.3), (-3.1, 2.45), (-4.1, 3.0), (-4.95, 2.95)], (1.5, .95, .62, .66), [(2.9, 3.7), (3.9, 2.5), (3.4, 1.35), (3.8, .47), (3.1, .27)], (2.1, 1.15, .62, .58, .48)
    near = leg(F1, W1) + leg(F2, W2)
    toes = [ellipse(p, .24 * k, .17 * k) for p in P((-5.15, 2.78), (-5.2, 3.05), (-5.05, 3.28), (-2.0, .22), (-1.95, .42), (1.4, .22), (1.45, .42), (2.85, .22), (2.9, .42))]
    tail = leg([(3.5, 4.4), (4.7, 4.7), (4.9, 5.8), (3.95, 6.3), (3.75, 7.1)], (.62, .44, .38, .36, .34) if cat else (.55, .36, .30, .28, .26))
    tail += [circle(P((3.75, 7.1))[0], .22 * k)] if cat else [ccw(C(P((3.5, 6.8), (3.15, 7.3), (3.55, 8.0, 1), (4.15, 7.4), (4.0, 6.85)), 6))]
    face = [ccw(C(P((-2.4, 6.35), (-3.2, 6.6), (-3.85, 6.3), (-4.25, 5.9), (-4.95, 5.68), (-5.15, 5.32), (-4.95, 5.06), (-4.45, 4.96), (-4.80, 4.70), (-4.5, 4.38), (-3.8, 4.25), (-3.0, 4.35), (-2.2, 5.0)), 6))]
    ear = [ellipse(P((-2.75, 6.60))[0], .34 * k, .30 * k, 30)]
    c, rx, ry, n = np.array(P((-1.95, 5.05))[0]), 1.75 * k, 2.1 * k, 13
    at_ = lambda a, r: tuple(c + np.array([math.cos(math.radians(a)) * rx, math.sin(math.radians(a)) * ry]) * r)
    st = 262 / n
    mane = [ccw(C([q for i in range(n) for q in (at_(112 - i * st, .92) + (1,), at_(112 - (i + .45) * st, 1.05), at_(112 - (i + 1.15) * st, 1.20) + (1,))] + P((-3.2, 3.6), (-3.1, 5.0)), 5))] if not cat else [ccw(C(P((-3.0, 6.5), (-1.6, 5.9), (-.6, 4.9), (-1.0, 3.0), (-2.6, 2.9), (-3.4, 4.3)), 6))]
    L = thick(C(P((-4.95, 5.10), (-4.35, 5.02), (-3.95, 5.25)), 5, False), .013) + thick(C(P((-4.15, 6.02), (-3.75, 6.12), (-3.35, 5.95)), 5, False), .016) + [ccw(C(P((-3.98, 5.72), (-3.72, 5.86), (-3.45, 5.70), (-3.72, 5.62)), 5)), ccw(C(P((-5.12, 5.55), (-4.9, 5.68), (-4.72, 5.50), (-5.0, 5.36)), 4))]
    L += thick(C(P((-2.95, 6.55), (-2.72, 6.75), (-2.55, 6.5)), 5, False), .010) + [circle(p, .006) for p in P((-4.62, 5.28), (-4.42, 5.36), (-4.5, 5.18))]
    L += sum([thick(C(P((-.2 + i * .42, 2.95 + .1 * i), (-.05 + i * .42, 3.35 + .1 * i), (-.2 + i * .42, 3.75 + .1 * i)), 4, False), .008) for i in range(3 if not cat else 0)], [])
    if cat:
        tp = lambda p, w: thick(C(P(*p), 5, False), np.interp(np.linspace(0, 1, (len(p) - 1) * 5 + 1), [0, .3, 1], np.array([.6, 1, .1]) * w * k))
        for i, x in enumerate(np.linspace(-1.3, 3.3, 9)):
            L += tp([(x, 4.75), (x + .22, 4.1), (x + .02, 3.45 - .25 * (i % 2))], .24) + (tp([(x + .25, 2.55), (x + .32, 2.95), (x + .22, 3.3)], .17) if i % 2 else [])
        for a in ((-3.0, 2.45, .42), (-3.75, 2.8, .30), (3.75, 2.6, .5), (3.55, 1.7, .32), (3.5, 1.15, .28), (2.55, 1.9, .3), (-1.0, 1.9, .3), (-1.1, 1.35, .26)):
            L += tp([(a[0] - a[2], a[1] + .10), (a[0], a[1] - .04), (a[0] + a[2], a[1] + .10)], .15)
        L += tp([(-2.9, 5.2), (-2.4, 4.9), (-2.3, 4.3)], .2) + tp([(-2.5, 5.7), (-1.9, 5.3), (-1.7, 4.6)], .2) + tp([(-3.35, 6.5), (-3.2, 6.2), (-3.25, 5.95)], .14) + tp([(4.55, 4.55), (4.75, 4.75), (4.55, 5.0)], .2) + tp([(4.65, 5.5), (4.95, 5.6), (5.05, 5.75)], .2)
    else:
        for i in range(n):
            a = 112 - (i + .55) * st
            L += thick(C([at_(a + 10, .52), at_(a + 2, .78), at_(a - 12, 1.02)], 5, False), np.linspace(.006, .013, 11))
        L += sum([thick(C([at_(a, .16), at_(a - 10, .42), at_(a - 26, .62)], 5, False), .009) for a in np.linspace(80, -120, 8)], [])
        L += thick(C(P((-2.75, 6.2), (-2.35, 5.5), (-2.6, 4.7), (-3.2, 4.3)), 6, False), .012)
    out = [(far + tail + body + toes, 0), (leg(F1, np.add(W1, .16)) + leg(F2, np.add(W2, .16)), 1), (near, 0), (mane + ear, 0), (face, 0), (L, 1)]
    if sword:                                                   # curved sabre held upright
        out += [(thick(C(P((-5.0, 2.4), (-5.5, 4.6), (-5.0, 6.8), (-3.9, 8.1)), 8, False), np.linspace(.040, .010, 25)) + thick(P((-5.45, 3.35), (-4.7, 3.45)), .035), 2)]
    if staff:
        out += [(thick(P((-5.0, 1.2), (-5.0, 8.6)), .024) + thick(P((-5.4, 7.9), (-4.6, 7.9)), .026), 2)]
    if crowned:
        out += [(place(crown(5)[0][0], tuple(P((-3.0, 7.05))[0]), .20, 6), 2)]
    return out


def sunface(n=16, r=.30, face=True):
    rays = [np.array([turn2(np.array([r * .96, -.055]), a), turn2(np.array([.5, 0]), a), turn2(np.array([r * .96, .055]), a)]) for a in np.arange(n) * 360 / n]
    out = [([ccw(q) for q in rays] + [circle((0, 0), r)], 0)]
    if face:
        out += [([ellipse((s * r * .34, r * .18), r * .12, r * .07) for s in (1, -1)] + thick(C([(-r * .25, -r * .38), (0, -r * .50), (r * .25, -r * .38)], 5, False), r * .07) + thick([(0, r * .2), (-r * .04, -r * .16), (r * .06, -r * .18)], r * .05) + sum([thick(C([(s * r * .55, r * .34), (s * r * .3, r * .44), (s * r * .1, r * .32)], 5, False), r * .05) for s in (1, -1)], []), 1)]
    return out


def crescent(r=.5, r2=.40, shift=.14, c=(0, 0), turn=0.0, n=60):
    """new moon, horns to the right"""
    x = (r * r - r2 * r2 + shift * shift) / (2 * shift)
    h = math.sqrt(max(r * r - x * x, 0))
    a0, b0 = math.atan2(h, x), math.atan2(h, x - shift)
    t, u = np.linspace(a0, 2 * np.pi - a0, n), np.linspace(2 * np.pi - b0, b0, n)
    q = np.concatenate([np.stack([np.cos(t), np.sin(t)], 1) * r, np.stack([np.cos(u) * r2 + shift, np.sin(u) * r2], 1)])
    return ccw(turn2(q, turn) + np.asarray(c, float))


def wreath(n=9, r=.44, a0=-70, a1=55, leaf_w=.30, size_=.15):
    out = []
    for i in range(n):
        a = a0 + (a1 - a0) * i / (n - 1)
        o = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * r
        for d in (22, -28):
            out += place([leaf(leaf_w)], o + turn2(np.array([0, size_ * .42]), a + d), size_, a + d)
    t = np.radians(np.linspace(a0 - 8, a1, 24))
    return both(out + thick(np.stack([np.cos(t), np.sin(t)], 1) * r, .014))


def cross_shape(kind="latin", w=.2):
    """crosses about 1 high: latin, greek, patee, maltese, burgundy, santiago, lorraine, jerusalem, botonee, fleury"""
    return [ccw(l) for l in _cross(kind, w)]


def _cross(kind, w):
    if kind == "greek":
        return [rect(-w / 2, -.5, w / 2, .5), rect(-.5, -w / 2, .5, w / 2)]
    if kind == "patee":
        return rosette([C([(-w * .35, .04, 1), (-w * .5, .30), (-w * 1.05, .5, 1), (w * 1.05, .5, 1), (w * .5, .30), (w * .35, .04, 1)], 6)], 4) + [rect(-w * .4, -w * .4, w * .4, w * .4)]
    if kind == "maltese":
        return rosette([np.array([(-.03, .04), (-.20, .5), (0, .38), (.20, .5), (.03, .04)])], 4)
    if kind == "burgundy":                                      # two rough branches
        q = []
        for a in (45, -45):
            q += place(thick([(0, -.62), (0, .62)], w * .62), turn=a)
            for i, y in enumerate((-.48, -.28, .20, .40)):
                for s in (1, -1):
                    q += place(thick([(0, y + s * .03), (s * w * .72, y + .10 + s * .03)], [w * .45, w * .34]), turn=a)
        return q
    if kind == "santiago":
        a = C([(0, -.5, 1), (.07, -.20), (.055, .10), (-.055, .10), (-.07, -.20)], 6)
        return [a] + [q for d, o in ((0, (0, .32)), (-90, (.20, .11)), (90, (-.20, .11))) for q in place(fleur()[0][0], o, .40, d)] + [rect(-.20, .07, .20, .15), rect(-.04, .05, .04, .3)]
    if kind == "lorraine":
        return [rect(-w * .3, -.5, w * .3, .5), rect(-.22, .24, .22, .24 + w * .6), rect(-.34, .0, .34, w * .6)]
    if kind == "jerusalem":
        q = [rect(-.06, -.5, .06, .5), rect(-.5, -.06, .5, .06)] + [rect(-.16, y - .05, .16, y + .05) for y in (.45, -.45)] + [rect(x - .05, -.16, x + .05, .16) for x in (.45, -.45)]
        return q + [r for x in (.27, -.27) for y in (.27, -.27) for r in (rect(x - .03, y - .11, x + .03, y + .11), rect(x - .11, y - .03, x + .11, y + .03))]
    if kind == "botonee":
        return [rect(-w * .35, -.42, w * .35, .42), rect(-.42, -w * .35, .42, w * .35)] + [q for d in range(4) for q in place([circle((0, .43), .07), circle((.075, .38), .06), circle((-.075, .38), .06)], turn=90 * d)]
    if kind == "fleury":
        return [q for d in range(4) for q in place(fleur()[0][0], turn2(np.array([0, .27]), 90 * d), .46, 90 * d)] + [rect(-.05, -.3, .05, .3), rect(-.3, -.05, .3, .05)]
    return [rect(-w / 2, -.5, w / 2, .5), rect(-.34, .10, .34, .10 + w)]


# ================================================================ rank and titles
@art
def chevrons(n=3, color=GOLD, ground=None, up=False, rockers=0, w=8.0, bar=.95, gap=.35, angle=30, star_=False):
    """sleeve stripes; up: points up (American), rockers: arcs below, ground: colour of a cloth backing"""
    k = math.tan(math.radians(angle))
    st = bar + gap
    h = n * st + w / 2 * k + rockers * st * 1.1 + (2.2 if rockers else .3)
    c = sheet(w + .6, h + .6)
    x0, y0 = (w + .6) / 2, .3 + (rockers * st * 1.1 + (2.0 if rockers else 0))
    V = []
    for i in range(n):
        y = y0 + i * st
        P = [(-w / 2, 0), (0, w / 2 * k), (w / 2, 0), (w / 2, bar), (0, w / 2 * k + bar), (-w / 2, bar)]
        V.append(np.array([(x0 + a, y + (b if up else w / 2 * k + bar - b)) for a, b in P]))
    for i in range(rockers):
        t = np.linspace(0, 1, 15)
        top = np.stack([(t - .5) * w, .2 - np.sin(np.pi * t) * 1.5 - i * st * 1.1], 1)
        V.append(np.concatenate([top, top[::-1] - (0, bar)]) + (x0, y0 - .5))
    if ground:
        for v in V:
            c.fill(thick(v, .5, True), ground), c.fill([ccw(v)], ground)
        lo, hi = np.concatenate(V).min(0), np.concatenate(V).max(0)
        c.fill([ccw(np.concatenate([[(lo[0], y0)], [(x0, y0 + w / 2 * k)] if up else [], [(hi[0], y0), (hi[0], hi[1] - (w / 2 * k if up else 0)), (x0, hi[1]), (lo[0], hi[1] - (w / 2 * k if up else 0))]]))], ground)
    c.fill([ccw(v) for v in V], color, hi=1)
    if star_:
        c.fill(star(5, 1.1, None, (x0, y0 - .2)), color, hi=1)
    return sew(c, .10, .12, 90)


@art
def bars_(n=2, color=GOLD, w=4.0, h=.9, gap=.6, ground=None):
    """rank bars lying one above the other"""
    H = n * (h + gap) - gap + .8
    c = sheet(w + .8, H)
    if ground:
        c.fill(rect(0, 0, w + .8, H, .3), ground)
    c.fill([rect(.4, .4 + i * (h + gap), w + .4, .4 + i * (h + gap) + h) for i in range(n)], color, hi=1)
    return sew(c, .10, .12, 90)


@art
def title(text="CANADA", color=WHITE, ground="#2a2d22", h=1.5, arc=0, edge=None, pad=.35):
    """shoulder title with embroidered letters; arc: degrees it is bent; edge: colour of the border; ground None: letters only"""
    q = word(text, h)
    lo, hi = np.min([l.reshape(-1, 2).min(0) for l in q], 0), np.max([l.reshape(-1, 2).max(0) for l in q], 0)
    W, m = hi[0] - lo[0], h * pad
    if arc:
        R = W / math.radians(arc)
        bend = lambda l: np.stack([np.sin(l[..., 0] / R) * (R + l[..., 1]), np.cos(l[..., 0] / R) * (R + l[..., 1]) - R], -1)
    else:
        bend = lambda l: l
    b = resample(rect(lo[0] - m * 1.5, lo[1] - m, hi[0] + m * 1.5, hi[1] + m, m * .5), .3, True)
    b = bend(b)
    s, o = np.ptp(b, axis=0) + .3, b.min(0) - .15
    c = sheet(s[0], s[1])
    if ground:
        c.fill([ccw(b - o)], edge or ground, hi=.5)
        if edge:
            c.line(b - o, h * .16, edge, True, hi=1), c.fill([ccw((b - b.mean(0)) * (1 - h * .22 / s[0], 1 - h * .3 / s[1]) + b.mean(0) - o)], ground, hi=.4)
    c.fill([bend(l) - o for l in q], color, hi=1)
    return sew(c, .10, .10)


def patch_ground(c, shape, color, edge, ew=.32):
    """cloth of a badge with its stitched rim"""
    c.fill(shape, edge, hi=1)
    m = c.depth(shape, 2)
    c.lay(step(m, ew - .03, ew + .03), color, hi=.45)
    return c


# ================================================================ badges of units
@art
def thunderbird(w=8.0):
    """45th Infantry Division"""
    c = sheet(w)
    patch_ground(c, diamond((w / 2, w / 2), w * .98), "#a32420", "#a32420", .25)
    W = [(0, .11), (.12, .15), (.40, .15), (.40, .06), (.345, .06), (.345, -.01), (.29, -.01), (.29, .05), (.24, .05), (.24, -.06), (.185, -.06), (.185, .0), (.13, .0), (.13, -.05), (.05, -.08), (0, -.08)]
    q = both([np.array(W)]) + [np.array([(-.05, -.06), (.05, -.06), (.15, -.27), (.09, -.24), (.05, -.29), (0, -.25), (-.05, -.29), (-.09, -.24), (-.15, -.27)]), np.array([(.05, .10), (.05, .25), (-.10, .25), (-.13, .20), (-.05, .19), (-.05, .10)])]
    c.fill(place([ccw(l) for l in q], (w / 2, w * .50), w * 1.05), "#d6a63a", hi=1), c.dots([(w / 2 + .0, w * .50 + w * .235)], w * .012, "#a32420")
    return sew(c)


@art
def arrowhead(w=6.5):
    """36th Infantry Division, Texas and Oklahoma"""
    c = sheet(w, w * 1.35)
    q = C([(0, .5, 1), (.18, .20), (.33, -.16), (.36, -.34, 1), (.17, -.30), (.14, -.44), (0, -.5), (-.14, -.44), (-.17, -.30), (-.36, -.34, 1), (-.33, -.16), (-.18, .20)], 6)
    patch_ground(c, place([q], (w / 2, w * .675), w * 1.30), "#7f98a8", "#7f98a8", .2)
    c.fill(place([rect(-.19, .02, .19, .12), rect(-.05, -.32, .05, .06)], (w / 2, w * .68), w * 1.25), "#4c4a30", hi=1)
    return sew(c)


def ivy():
    return C([(0, -.5, 1), (.03, -.18), (.24, -.26, 1), (.30, -.05), (.46, .06, 1), (.24, .16), (.22, .34, 1), (.09, .28), (0, .5, 1), (-.09, .28), (-.22, .34, 1), (-.24, .16), (-.46, .06, 1), (-.30, -.05), (-.24, -.26, 1), (-.03, -.18)], 4)


@art
def ivy4(w=7.5):
    """4th Infantry Division"""
    c = sheet(w)
    patch_ground(c, diamond((w / 2, w / 2), w * .98), "#8a7a50", "#6f6240", .22)
    c.fill([q for a in range(4) for q in place([ivy()], np.array([w / 2, w / 2]) + turn2(np.array([0, w * .185]), a * 90), w * .32, a * 90)], "#2f5a36", hi=1)
    c.fill(ring((w / 2, w / 2), w * .05, w * .025), "#2f5a36", hi=1)
    return sew(c)


@art
def red_bull(w=6.8):
    """34th Infantry Division: red bull's skull on a black Mexican flask"""
    c = sheet(w, w * 1.05)
    q = C([(-.16, .5, 1), (.16, .5, 1), (.18, .38), (.40, .22), (.47, -.08), (.30, -.42), (0, -.5), (-.30, -.42), (-.47, -.08), (-.40, .22), (-.18, .38)], 7)
    patch_ground(c, place([q], (w / 2, w * .525), w * 1.0), BLACK, BLACK, .2)
    s = [C([(0, -.34), (.07, -.30), (.09, -.14), (.17, .02), (.14, .12), (0, .15), (-.14, .12), (-.17, .02), (-.09, -.14), (-.07, -.30)], 6)] + both(thick(C([(.10, .10), (.26, .12), (.32, .22), (.26, .30)], 6, False), np.linspace(.085, .015, 19)) + thick([(.14, .03), (.26, .0)], [.07, .02]))
    c.fill(place(s, (w / 2, w * .50), w * 1.05), "#a32420", hi=1)
    c.fill(place([ellipse((s_ * .065, -.0), .025, .035, s_ * 20) for s_ in (1, -1)] + [ellipse((s_ * .025, -.27), .012, .02) for s_ in (1, -1)], (w / 2, w * .50), w * 1.05), BLACK)
    return sew(c)


@art
def smoking_cobra(w=7.0):
    """Brazilian Expeditionary Force, Italy 1944"""
    c = sheet(w, w * 1.18)
    q = C([(-.44, .5, 1), (.44, .5, 1), (.45, .0), (.36, -.28), (0, -.5, 1), (-.36, -.28), (-.45, .0)], 7)
    patch_ground(c, place([q], (w / 2, w * .59), w * 1.14), "#cfa03a", "#a32420", .28)
    c.fill([l for l in place([rect(-.40, .30, .40, .43)], (w / 2, w * .59), w * 1.14)], "#24407c", hi=.6), c.fill(word("BRASIL", w * .095, at=(w / 2, w * .59 + w * .417)), WHITE, hi=1)
    P = C([(.24, -.26), (-.02, -.31), (-.22, -.22), (-.06, -.13), (.16, -.12), (.18, -.0), (.02, .04), (-.05, .12), (.0, .20)], 8, False)
    k = lambda s: place(s, (w / 2, w * .60), w * 1.10)
    c.fill(k(thick(P, np.interp(np.linspace(0, 1, len(P)), [0, .3, .8, 1], [.02, .085, .085, .07]))), "#2f5a36", hi=1)
    c.fill(k(thick(P[4:-8], .018)), "#d9c46a", hi=1)
    c.fill(k([C([(-.09, .03), (-.10, .14), (-.05, .22), (.03, .23), (.07, .14), (.05, .03)], 6), ellipse((-.06, .215), .085, .045, 12)]), "#2f5a36", hi=1), c.fill(k([circle((-.07, .235), .014)]), "#a32420")
    c.fill(k(thick([(-.12, .19), (-.20, .16)], .018) + [rect(-.255, .13, -.19, .20, .01)]), "#4a2a18", hi=1), c.fill(k(thick(C([(-.22, .21), (-.26, .24), (-.20, .26), (-.24, .285)], 6, False), .014)), "#e8e4da", hi=1)
    return sew(c)


@art
def territorial_guard(w=7.0):
    """Alaska Territorial Guard: gold stars of the Great Bear and the pole star on blue"""
    c = sheet(w)
    o = w / 2
    patch_ground(c, circle((o, o), w * .49), "#22356a", GOLD, .28)
    for x, y, r in ((-.27, .02, .040), (-.17, -.02, .038), (-.09, -.06, .038), (.0, -.10, .038), (.02, -.21, .038), (.16, -.20, .038), (.17, -.07, .040), (.24, .22, .065)):
        c.fill(star(5, w * r, None, (o + x * w, o + y * w)), GOLD, hi=1)
    c.fill(word("ALASKA", w * .10, at=(o - w * .03, o + w * .30)), GOLD, hi=1), c.fill(word("ATG", w * .10, at=(o, o - w * .345)), GOLD, hi=1)
    return sew(c)


@art
def kagnew(w=7.0):
    """Ethiopian battalions in Korea: the lion of Judah on green, yellow and red"""
    c = sheet(w, w * 1.15)
    q = C([(-.44, .5, 1), (0, .46), (.44, .5, 1), (.45, .02), (.30, -.32), (0, -.5, 1), (-.30, -.32), (-.45, .02)], 7)
    S = place([q], (w / 2, w * .575), w * 1.12)
    patch_ground(c, S, "#d3a63a", GOLD, .22)
    m = step(c.depth(S, 2), .25, .30)
    x, y = c.xy()
    c.lay(m * (y > w * .78), "#2f6a40"), c.lay(m * (y < w * .40), "#a32420")
    c.draw(lion(staff=True, crowned=True), ["#6a4416", "#e8c868", "#8e2420"], (w * .52, w * .57), w * .74, hi=1)
    return sew(c)


def globe(c, o, r, line="#e4e2da", land=None):
    for q in (1, .75, .5, .25):
        c.line(circle(o, r * q), r * .035, line, True, hi=1)
    for a in range(0, 360, 45):
        d = turn2(np.array([r, 0]), a)
        c.line([o + d * .08, o + d], r * .03, line, hi=1)
    g = np.random.default_rng(4)
    for x, y, s, k, t in ((-.30, .28, .26, 1.5, 30), (-.52, -.22, .20, 1.7, 70), (.12, .30, .16, 1.4, 0), (.42, .22, .30, 1.5, -30), (.22, -.28, .24, 1.3, 80), (.62, -.40, .13, 1.4, 20), (-.05, .55, .10, 1.8, 0)):
        c.fill(place([blob(1, 11, .32, g, k)], o + np.array([x, y]) * r, r * s, t), line, hi=1)


@art
def un(w=6.0, ground="#6fa3cc"):
    """United Nations"""
    c = sheet(w)
    o = np.array([w / 2, w / 2])
    if ground:
        patch_ground(c, circle(o, w * .49), ground, "#e4e2da", .16)
    globe(c, o + (0, w * .04), w * .235)
    c.fill(place(wreath(11, .37, -80, 50, .20, .115), o + (0, w * .02), w), "#e4e2da", hi=1)
    return sew(c)


@art
def spider(w=6.5):
    """81st West African Division: the spider Ananse on yellow"""
    c = sheet(w)
    o = np.array([w / 2, w / 2])
    patch_ground(c, circle(o, w * .49), "#d3a63a", BLACK, .25)
    q = [ellipse((0, -.07), .10, .13), circle((0, .10), .065)] + both(sum([thick(C([(.05, .06 - i * .035), (.20, .20 - i * .10), (.27, .16 - i * .15), (.33, .24 - i * .19)], 6, False), np.linspace(.038, .015, 19)) for i in range(4)], []))
    c.fill(place(q, o, w * 1.12), BLACK, hi=1)
    return sew(c)


@art
def highland51(w=6.5):
    """51st Highland Division"""
    c = sheet(w)
    o = np.array([w / 2, w / 2])
    patch_ground(c, circle(o, w * .49), "#23305a", "#a32420", .5)
    c.fill(place([rect(-.28, -.26, -.19, .26), rect(-.04, -.26, .05, .26), rect(-.2, -.045, .0, .045)] + ring((.05, 0), 0.0001, .00001), o, w), "#a32420", hi=1)
    c.fill(place([np.concatenate([[(.0, .26)], C([(.05, .26), (.24, .18), (.30, 0), (.24, -.18), (.05, -.26)], 7, False), [(.0, -.26), (.0, -.17)], C([(.05, -.17), (.17, -.12), (.20, 0), (.17, .12), (.05, .17)], 7, False), [(.0, .17)]])], o, w), "#a32420", hi=1)
    return sew(c)


@art
def big_red_one(w=5.5):
    c = sheet(w, w * 1.45)
    q = np.array([(-.42, .5), (.42, .5), (.42, -.18), (0, -.5), (-.42, -.18)])
    patch_ground(c, place([ccw(q)], (w / 2, w * .72), w * 1.42), "#4c4a30", "#4c4a30", .2)
    c.fill(place([rect(-.09, -.24, .09, .34), np.array([(-.09, .34), (-.09, .20), (-.20, .16), (-.20, .24)]), rect(-.20, -.28, .20, -.20)], (w / 2, w * .72), w * 1.42), "#a32420", hi=1)
    return sew(c)


@art
def allamerican(w=6.0):
    """82nd Airborne"""
    c = sheet(w)
    o = np.array([w / 2, w / 2])
    patch_ground(c, rect(.05, .05, w - .05, w - .05, .15), "#a32420", "#a32420", .2), c.fill(circle(o, w * .37), "#23305a", hi=.6)
    for s in (1, -1):
        c.fill([q for q in thick(place([np.array([(.045, -.20), (.045, .02), (.10, .15), (.20, .20)])], o, (w * s, w))[0], w * .05)] + thick(place([np.array([(.045, -.02), (.22, -.02)])], o, (w * s, w))[0], w * .045) + thick(place([C([(.20, .20), (.27, .06), (.27, -.10), (.20, -.22)], 6, False)], o, (w * s, w))[0], w * .05), WHITE, hi=1)
    return sew(c)


@art
def scorpion(w=5.0, color=GOLD, ground="#22231f"):
    """Long Range Desert Group"""
    c = sheet(w)
    o = np.array([w / 2, w / 2])
    patch_ground(c, circle(o, w * .49), ground, color, .22)
    q = [ellipse((0, -.02), .065, .14)] + thick(C([(0, -.14), (.02, -.27), (.14, -.30), (.20, -.20), (.14, -.12)], 7, False), np.linspace(.055, .02, 29)) + both(thick(C([(.04, .09), (.16, .14), (.17, .26), (.10, .31)], 6, False), [.03] * 12 + [.055] * 7) + sum([thick(C([(.05, .05 - i * .055), (.15, .06 - i * .075), (.21, -.01 - i * .085)], 5, False), .018) for i in range(3)], []))
    c.fill(place(q, o, w * 1.08), color, hi=1)
    return sew(c)


@art
def tab(text="AIRBORNE", color=GOLD, ground=BLACK, h=.9):
    """arched tab above a patch"""
    return title(text, color, ground, h, 70, color)


@art
def peta(w=9.0, ground="#5e7a3e"):
    """Javanese volunteers 1943-45: rising sun with rays, crescent and star"""
    c = sheet(w, w * .72)
    c.fill(rect(0, 0, w, w * .72), ground, hi=.4)
    o = np.array([w * .5, w * .36])
    for a in np.arange(0, 360, 22.5):
        c.fill([ccw(np.array([o + turn2(np.array([w * .10, 0]), a), o + turn2(np.array([w * .8, -w * .075]), a), o + turn2(np.array([w * .8, w * .075]), a)]))], "#a32420")
    c.fill(circle(o, w * .20), "#a32420", hi=.8), c.fill(place([crescent(.5, .42, .15, turn=90)], o - (0, w * .0), w * .30), WHITE, hi=1), c.fill(star(5, w * .055, None, o + (0, w * .035)), WHITE, hi=1)
    return sew(c)


@art
def mukti(w=9.0):
    """Bangladesh 1971: green, red disc and the golden map"""
    c = sheet(w, w * .6)
    c.fill(rect(0, 0, w, w * .6), "#1f5a40", hi=.4), c.fill(circle((w * .45, w * .3), w * .20), "#b3282a", hi=.6)
    q = C([(-.20, .46), (-.02, .34), (.10, .24), (.30, .28), (.28, .10), (.16, .04), (.30, -.20), (.22, -.44), (.12, -.20), (.0, -.34), (-.22, -.30), (-.24, -.06), (-.34, .10), (-.26, .24)], 4)
    c.fill(place([q], (w * .45, w * .3), w * .27), GOLD, hi=1)
    return sew(c)


@art
def lorraine(w=5.0, color="#a32420", ground=None):
    """cross of Lorraine of the Free French and the Maquis"""
    c = sheet(w, w * 1.3)
    if ground:
        c.fill(rect(0, 0, w, w * 1.3), ground)
    c.fill(place(cross_shape("lorraine", .22), (w / 2, w * .65), w * 1.22), color, hi=1)
    return sew(c)


# ================================================================ crosses and saints
@art
def cross(kind="latin", color=RED, w=9.0, edge=None, width=.2, gold=False):
    """cross sewn on: latin greek patee maltese burgundy santiago lorraine jerusalem botonee fleury"""
    c = sheet(w, w)
    q = cross_shape(kind, width)
    s, o = w * (.92 if kind != "burgundy" else .78), (w / 2, w / 2)
    if edge:
        for l in place(q, o, s):
            c.fill(thick(l, w * .055, True) if np.ndim(l) == 2 else l, edge, hi=1)
    c.fill(place(q, o, s), color, hi=1)
    return sew(c)


@art
def musketeer(w=34.0, cross_="#e2dfd4", ray="#d3a63a", flame="#a32420"):
    """cross on the tabard of the king's musketeers: white with lilies at its ends, silver and gold rays, red flames in the corners"""
    c = sheet(w, w * 1.12, 22)
    o, s = np.array([w / 2, w * .56]), w * .98
    for a in (45, 135, 225, 315):
        for d, L, k in ((-16, .30, flame), (0, .37, flame), (16, .30, flame)):
            c.fill(place([C([(0, .03, 1), (.035, .16), (.012, .26), (.035, .36), (0, .50, 1), (-.018, .36), (-.035, .24), (-.025, .12)], 6)], o, s * L / .5, a + d - 90), k, hi=.8)
        for d in (-30, 30, -8, 8):
            c.fill(thick([o, o + turn2(np.array([0, s * .33]), a - 90 + d)], [s * .012, .05]), ray, hi=.8, metal=.8)
    L = []
    for d in range(4):
        L += place([C([(-.045, .02, 1), (-.045, .26, 1), (-.075, .28), (-.045, .31, 1), (.045, .31, 1), (.075, .28), (.045, .26, 1), (.045, .02, 1)], 4)], o, s, 90 * d) + place(fleur()[0][0], o + turn2(np.array([0, s * .385]), 90 * d), s * .25, 90 * d)
    L = [ccw(l) for l in L] + [circle(o, s * .062)]
    c.fill([q for l in L for q in thick(l, s * .020, True)], ray, hi=1, metal=.8), c.fill(L, cross_, hi=1)
    return sew(c, .16, .08)


@art
def guadalupe(w=20.0, border="#d3a63a", h=1.5):
    """Our Lady of Guadalupe: a simple picture with a golden glory, star mantle and crescent"""
    H = w * h
    c = sheet(w, H, 30)
    X = lambda x, y: np.array([w / 2 + x * H, H / 2 + y * H])
    S = lambda s: [np.asarray(q) * H + X(0, 0) for q in shapes(s)]
    c.fill(rect(0, 0, w, H), border, hi=.5), c.fill(rect(w * .035, w * .035, w * .965, H - w * .035), "#d9ccae", hi=.3)
    rays = []
    for i, a in enumerate(np.arange(0, 360, 6)):
        t = math.radians(a)
        rx, ry = (.29, .445) if i % 2 == 0 else (.255, .405)
        q = np.array([math.cos(t) * rx, math.sin(t) * ry])
        n = np.array([-math.sin(t), math.cos(t)]) * .012
        rays.append(ccw(np.array([q * .45 + n, q * .45 - n, q])))
    c.fill(S([ellipse((0, 0), .235, .385)]), "#c98f3a"), c.fill(S(rays), "#d9a63a", hi=.8, metal=.6)
    c.fill(S([ellipse((0, .0), .195, .345)]), "#e6c878")
    mant = C([(0, .335), (.075, .30), (.095, .20), (.165, .06), (.175, -.10), (.135, -.235), (.10, -.33), (-.10, -.33), (-.135, -.235), (-.175, -.10), (-.165, .06), (-.095, .20), (-.075, .30)], 7)
    c.fill(S([mant]), "#2f6f74", hi=.7), c.line(S([mant])[0], H * .008, "#d9a63a", True, hi=1, metal=.6)
    robe = C([(0, .20), (.055, .17), (.085, .05), (.095, -.12), (.11, -.31), (0, -.335), (-.11, -.31), (-.095, -.12), (-.085, .05), (-.055, .17)], 7)
    c.fill(S([robe]), "#c08a80", hi=.7)
    for x in (-.05, -.018, .018, .05):
        c.fill(S(thick(C([(x * .5, .02), (x, -.12), (x * 1.5, -.31)], 7, False), .005)), "#8a5450")
    c.fill(S([ellipse((s * .034, .105), .040, .016, -s * 38) for s in (1, -1)]), "#c08a80", hi=.8), c.fill(S([C([(-.016, .10), (0, .155), (.016, .10), (0, .085)], 5)]), "#a9744f", hi=1), c.fill(S([rect(-.055, .048, .055, .060)]), "#2a2024")
    c.fill(S([ellipse((0, .245), .050, .062)]), "#3a241c"), c.fill(S([ellipse((-.003, .240), .034, .046)]), "#b98260", hi=.9)
    c.fill(S(thick([(-.018, .247), (-.007, .245)], .004) + thick([(.006, .245), (.017, .247)], .004) + thick([(-.008, .216), (.005, .216)], .004) + thick([(-.002, .240), (-.004, .229)], .003)), "#5a3226")
    g = np.random.default_rng(3)
    P = [(s * x, y) for s in (1, -1) for x, y in ((.075, .27), (.105, .17), (.13, .09), (.15, .0), (.155, -.09), (.13, -.17), (.125, -.25), (.112, .03), (.118, -.05))]
    c.fill([q for p in P for q in S([star(8, .011, .004, p)])], "#e6cf86", hi=1)
    c.fill(S([crescent(.105, .098, .035, (0, -.315), 90)]), "#2a2024", hi=1)
    c.fill(S([ellipse((s * .10, -.41), .075, .024, -s * 14) for s in (1, -1)]), "#a3392e", hi=.8), c.fill(S([ellipse((s * .11, -.42), .065, .014, -s * 14) for s in (1, -1)]), "#ded8c8", hi=.8)
    c.fill(S([circle((0, -.385), .032)]), "#b98260", hi=1), c.fill(S([ellipse((0, -.365), .034, .018)]), "#3a241c")
    return sew(c, .14, .05)


@art
def tudor_rose(w=10.0, outer=RED, inner="#e2ddd0"):
    c = sheet(w)
    o = (w / 2, w / 2)
    p = lambda r0, r1, tw: rosette([C([(0, r0, 1), (.15 * r1 / .4, r1 * .62), (.13 * r1 / .4, r1 * .96), (0, r1 * .90), (-.13 * r1 / .4, r1 * .96), (-.15 * r1 / .4, r1 * .62)], 6)], 5, tw)
    c.fill(place(rosette([np.array([(-.04, .30), (.04, .30), (0, .5)])], 5, 36), o, w), GREEN, hi=.8), c.fill(place(p(0, .47, 0), o, w), outer, hi=.7), c.fill(place(p(0, .26, 36), o, w), inner, hi=1), c.fill(circle(o, w * .075), GOLD, hi=1)
    return sew(c)


@art
def lily(w=8.0, color=GOLD):
    """fleur-de-lis"""
    c = sheet(w, w * 1.2)
    c.draw(fleur(), [color, color], (w / 2, w * .6), w * 1.15, hi=1, metal=.6)
    return sew(c)


@art
def heagle(heads=2, color=BLACK, line="#c9a03a", beak=GOLD, w=22.0, orb=True, crowns=True):
    """heraldic eagle: heads=2 Austria and Russia, 1 Prussia"""
    c = sheet(w, w * 1.12, 26)
    c.draw(eagle(heads, crowns, orb), [color, line, beak, RED], (w / 2, w * .48), w * (.86 if heads == 1 else .84), hi=1)
    return sew(c, .14, .07)


@art
def lion_badge(w=16.0, color=GOLD, line="#6a4416", carry=GOLD, sword=False, staff=False, sun=False, crowned=False):
    """walking lion; sword and sun: Persia; staff and crown: Ethiopia"""
    c = sheet(w, w * .95, 34)
    if sun:
        c.draw(sunface(24, .26), [color, line], (w * .60, w * .60), w * .66, hi=1)
    c.draw(lion(sword, staff, crowned), [color, line, carry], (w * .52, w * .42), w * .90, hi=1)
    return sew(c, .12, .07)


# ================================================================ China
@art
def yong(text="勇", ground="#ded6c0", ring_=RED, ink="#17150f", w=26.0, square=False, side=True):
    """round cloth sign of Qing soldiers with 勇 (brave), 兵 (soldier) or 卒 (foot): front and back of the jacket"""
    c = sheet(w, w, 26)
    o = np.array([w / 2, w / 2])
    a, b = (rect(.1, .1, w - .1, w - .1), rect(w * .06, w * .06, w * .94, w * .94)) if square else (circle(o, w * .495), circle(o, w * .43))
    c.fill([a], ring_, hi=.6), c.fill([b], ground, hi=.5)
    n = len(text)
    s = w * (.60 if n == 1 else .72 / n)
    for i, ch in enumerate(text):
        c.fill(brush(ch, s, o + (0, ((n - 1) / 2 - i) * s * 1.06)), ink, hi=.7)
    if side and n == 1 and not square:                          # small signs of the camp round the big one
        for k in range(8):
            c.fill(brush(("練", "軍", "清", "兵")[k % 4] if ("練", "軍", "清", "兵")[k % 4] in HAN else "平", w * .055, o + turn2(np.array([0, w * .375]), 22.5 + k * 45)), ink, hi=.6)
    return cloth_worn(c)


def cloth_worn(c, seed=3):
    c.img *= (1 + .06 * noise(c.H, c.W, (7, 7), seed, 3))[..., None]
    return sew(c, .2, .03)


@art
def dragon_badge(w=30.0, color=GOLD, ground=None, line="#6a4416", cloud="#5f86a8"):
    """coiled dragon for robes, shields and banners"""
    c = sheet(w, w, 28)
    if ground:
        c.fill(circle((w / 2, w / 2), w * .495), ground)
    c.draw(dragon(), [color, line, cloud, color], (w / 2, w / 2), w * .96, hi=1, metal=.5)
    return sew(c, .14, .06)


@art
def rank_square(w=28.0, ground="#1d2442", beast="tiger"):
    """embroidered square of a Chinese or Vietnamese officer: beast on a rock in the sea under a red sun"""
    c = sheet(w, w, 26)
    c.fill(rect(0, 0, w, w), "#c9a03a", hi=.6, metal=.5), c.fill(rect(w * .03, w * .03, w * .97, w * .97), ground)
    for x, y, s in ((.2, .82, .13), (.55, .88, .12), (.80, .62, .12), (.16, .55, .10), (.45, .66, .08), (.88, .84, .09)):
        c.draw(ruyi(), ["#5f86a8", "#c9d3d6"], (x * w, y * w), w * s * 1.2, hi=.8)
    c.fill(circle((w * .80, w * .80), w * .075), RED, hi=1)
    for j in range(3):
        for i in range(9):
            for q, k in ((.075, "#c9d3d6"), (.06, "#3f6a9a"), (.042, "#c9d3d6"), (.026, "#2f8a7a")):
                c.fill(circle(((i + .5 * (j % 2)) * w / 8, w * (.15 - j * .055)), w * q), k, hi=.7)
    c.fill(place([C([(-.30, -.2, 1), (-.22, .02), (-.10, .06), (.0, .12), (.12, .05), (.24, .03), (.30, -.2, 1)], 5)], (w * .47, w * .27), w), "#2f7a5a", hi=.8)
    c.draw(lion(kind="tiger"), ["#d3a63a", "#2a1c12", "#d3a63a"], (w * .48, w * .50), w * .66, hi=1)
    return sew(c, .14, .08)


# ================================================================ Japan: crests
def mon_shape(k):
    """layers [(shape, 1 or 0 = cut out), ...] of a house crest, 1 in diameter"""
    if k == "toyotomi":                                         # paulownia 5-3
        l = C([(0, .06, 1), (.14, -.04), (.21, -.20), (.12, -.24), (.09, -.38), (0, -.46, 1), (-.09, -.38), (-.12, -.24), (-.21, -.20), (-.14, -.04)], 5)
        s = C([(.04, .05, 1), (.24, .07), (.47, -.02), (.42, -.18), (.30, -.17), (.25, -.30), (.13, -.18)], 5)
        v = lambda *p: thick(C(p, 5, False), .012)
        f = lambda x, n: thick([(x, .03), (x * 1.18, .16 + .045 * n)], .020) + [ellipse((x * (1 + .16 * i / n) + s_ * .040 * (i < n), .12 + i * .072), .028, .038) for i in range(n + 1) for s_ in ((1, -1) if i < n else (0,))]
        return [(both(s), 1), (both(v((.10, .0), (.26, .0), (.42, -.06)) + v((.20, .0), (.26, -.10), (.25, -.22))), 0), (thick(l, .04, True) + [l], 0), (l, 1), (v((0, .0), (0, -.40)) + both(v((0, -.08), (.08, -.13), (.13, -.19)) + v((0, -.20), (.05, -.25), (.07, -.32))), 0), (f(0, 5) + f(.21, 3) + f(-.21, 3), 1)]
    if k == "asano":                                            # crossed hawk feathers in a ring
        a = C([(0, -.44, 1), (.05, -.30), (.13, -.10), (.13, .22), (0, .42, 1), (-.13, .22), (-.13, -.10), (-.05, -.30)], 6)
        g = thick([(0, -.44), (0, .40)], .018) + sum([both(thick([(0, y), (.15, y + .09)], .040)) for y in (-.10, .06, .20)], [])
        p = lambda q, t: place(q, (0, 0), .92, t)
        return [(ring((0, 0), .5, .455), 1), (p([a], -40), 1), (p(g, -40), 0), (p(thick(a, .05, True) + [a], 40), 0), (p([a], 40), 1), (p(g, 40), 0)]
    if k == "chrysanthemum":
        return [(rosette([C([(-.03, .08, 1), (-.092, .40), (-.062, .48), (0, .50), (.062, .48), (.092, .40), (.03, .08, 1)], 5)], 16), 1), (rosette(thick([(0, .09), (0, .47)], [.010, .020]), 16, 11.25), 0), (circle((0, 0), .10), 0), (circle((0, 0), .078), 1)]
    a, b = _mon(k)
    return [(a, 1), (b, 0)]


def _mon(k):
    r = lambda q, n, t=0: rosette(q, n, t)
    if k == "tokugawa":                                         # three hollyhock leaves in a ring
        q = C([(0, .02, 1), (.12, .05), (.21, .17), (.19, .30), (.09, .34), (0, .43, 1), (-.09, .34), (-.19, .30), (-.21, .17), (-.12, .05)], 6)
        v = thick([(0, .05), (0, .36)], .014) + both(thick(C([(0, .08), (.08, .16), (.14, .27)], 5, False), .012) + thick(C([(0, .16), (.04, .24), (.07, .33)], 5, False), .010))
        return ring((0, 0), .5, .445) + [ccw(l) for l in r([q], 3)], r(v, 3)
    if k == "shimazu":
        return ring((0, 0), .5, .40) + [rect(-.055, -.42, .055, .42), rect(-.42, -.055, .42, .055)], []
    if k == "takeda":
        return [diamond((x, y), .46, .46) for x, y in ((0, .255), (0, -.255), (.255, 0), (-.255, 0))], []
    if k == "oda":                                              # five-petal mokko
        q = C([(0, .10, 1), (.17, .20), (.21, .36), (.10, .47), (0, .44), (-.10, .47), (-.21, .36), (-.17, .20)], 6)
        return r([q], 5), r([C([(0, .17, 1), (.10, .24), (.13, .34), (.05, .40), (0, .38), (-.05, .40), (-.13, .34), (-.10, .24)], 6)], 5) + ring((0, 0), .12, .07)
    if k == "tomoe":                                            # three commas
        t = np.linspace(0, 1, 40)
        R = .180 + .185 * np.minimum(1, t * 1.15) ** .85
        q = thick(np.stack([np.cos(t * 2.75) * R, np.sin(t * 2.75) * R], 1), np.interp(t, [0, .08, .3, .7, 1], [.215, .215, .150, .070, .012]))
        return ring((0, 0), .5, .435) + r(q, 3), []
    if k == "mori":                                             # one line, three stars
        return [rect(-.40, .24, .40, .36, .03), circle((0, .02), .145), circle((-.19, -.27), .145), circle((.19, -.27), .145)], []
    if k == "hojo":
        T = np.array([(-.22, -.0), (.22, 0), (0, .38)])
        return [ccw(T + p) for p in ((0, .04), (-.23, -.36), (.23, -.36))], []
    if k == "sanada":                                           # six coins
        return [q for x in (-.33, 0, .33) for y in (.18, -.18) for q in ring((x, y), .15, .115) + [circle((x, y), .098)] + [rect(x - .035, y - .035, x + .035, y + .035)[::-1]]], []
    if k == "ashikaga":
        return ring((0, 0), .5, .43) + [rect(-.41, .06, .41, .17), rect(-.41, -.17, .41, -.06)], []
    if k == "hosokawa":
        return [circle((0, 0), .165)] + r([circle((0, .355), .115)], 8), []
    if k == "maeda":                                            # plum
        return r([circle((0, .32), .15)], 5) + [circle((0, 0), .10)], []
    if k == "date":
        return ring((0, 0), .5, .45) + [rect(-.42, .22, .42, .27), rect(-.42, .10, .42, .15), rect(-.42, -.15, .42, -.10), rect(-.42, -.27, .42, -.22)], []
    if k == "satake":                                           # fan with the moon
        t = np.radians(np.linspace(35, 145, 20))
        return [np.concatenate([[(0, -.42)], np.stack([np.cos(t), np.sin(t)], 1) * .80 + (0, -.42)]), circle((0, .10), .16)[::-1]], thick([(0, -.42), (0, .30)], .012) + both(thick([(0, -.42), (.24, .22)], .012))
    if k == "ii":                                               # orange with leaves
        return [circle((0, -.10), .20)] + both([C([(.02, .06, 1), (.22, .10), (.42, .02, 1), (.30, -.12), (.18, -.04)], 6)]) + [leaf_m() + (0, .28)] + both(thick(C([(.04, .10), (.15, .28), (.24, .36)], 5, False), [.05] * 5 + [.07] * 6)), []
    if k == "kuroda":                                           # wisteria ring, simplified
        return ring((0, 0), .5, .47) + r([ellipse((.36 * math.cos(a), .36 * math.sin(a)), .05, .035, math.degrees(a) + 60) for a in np.linspace(.2, 1.9, 7)], 3), []
    if k == "sakura":
        return r([C([(0, .04, 1), (.15, .22), (.14, .42), (.05, .49), (0, .42, 1), (-.05, .49), (-.14, .42), (-.15, .22)], 6)], 5), r(thick([(0, .07), (0, .24)], .012) + [circle((0, .25), .02)], 10) + [circle((0, 0), .04)]
    if k == "komaru":                                           # the peasants' ring
        return ring((0, 0), .5, .33), []
    raise ValueError("no such crest: %s. There are: %s" % (k, " ".join(MON)))


def leaf_m():
    return leaf(.20) * .42


MON = ("tokugawa", "shimazu", "takeda", "oda", "toyotomi", "tomoe", "mori", "hojo", "sanada", "ashikaga", "hosokawa", "maeda", "date", "satake", "ii", "kuroda", "chrysanthemum", "sakura", "asano", "komaru")


@art
def mon(kind="tokugawa", color="#ded8c8", ground=None, w=4.0, disc=False):
    """Japanese house crest (names: MON) 4 cm wide on coats, larger on banners; ground: colour of the lines cut into it and of a disc behind (disc=True)"""
    c = sheet(w, w, min(90, 600 / w))
    if disc:
        c.fill(circle((w / 2, w / 2), w * .5), ground or "#1b1b20")
    crest(c, kind, (w / 2, w / 2), w * (.74 if disc else .96), color, ground or ("#1b1b20" if disc else None))
    return c


def crest(c, kind, at, size, color, ground=None):
    """draws a house crest on any Canvas; ground: colour of the cut lines (None rubs out)"""
    for q, on in mon_shape(kind):
        if len(q):
            c.fill(place(q, at, size), color if on else ground, hi=.6 if on else 0)


@art
def han(text="誠", color="#17150f", w=10.0, across=False, bold=1.0):
    """Chinese characters written with the brush, one below the other (across: side by side); signs that exist: textile_canvas.HAN"""
    n = len(text)
    c = sheet(w * (n if across else 1), w * (1 if across else n))
    for i, ch in enumerate(text):
        c.fill(brush(ch, w * .92, ((i + .5) * w, w / 2) if across else (w / 2, (n - i - .5) * w), bold), color)
    return c


# ================================================================ Africa and the steppe
@art
def hausa(color="#e6e0d0", w=46.0, side=1):
    """embroidered breast of a Hausa and Fulani gown (riga): the eight knives, the drum ring and the neck, white or green silk. For the front: mark("hausa", at=(8, 9.2), w=46)"""
    c = sheet(w, w * 1.1, 20)
    k = lambda x, y: (w * (.5 + side * x), w * (.55 + y))
    for i, x in enumerate((-.13, -.03, .07, .17)):              # long knives below the neck
        for t, f in ((0, 1.0), (1, .55)):
            q = np.array([k(x - .042 * f, .18), k(x + .042 * f, .18), k(x, -.30 + .20 * (1 - f) + i * .02)])
            c.line(q, w * .008, color, True, hi=1)
        for y in np.linspace(.15, -.05, 5):
            f = (y + .30) / .48
            c.line([k(x - .032 * f, y), k(x + .032 * f, y)], w * .005, color, hi=1)
    o = np.array(k(-.33, .06))
    for r in (.125, .105, .06, .04):
        c.line(circle(o, w * r), w * .008, color, True, hi=1)
    for a in range(0, 360, 45):
        c.line(o + turn2(np.array([[w * .06, 0], [w * .105, 0]]), a), w * .006, color, hi=1)
    c.line([k(-.20, .20), k(.23, .20)], w * .014, color, hi=1), c.line([k(-.20, .225), k(.23, .225)], w * .006, color, hi=1)
    n = C([k(-.13, .52), k(-.10, .34), k(.02, .27), k(.14, .34), k(.17, .52)], 10, False)
    for d, t in ((0, .016), (.022, .006), (.036, .006)):
        c.line(n + np.array([0, -d * w]), w * t, color, hi=1)
    for x, y, r in ((-.33, -.17, .06), (.31, .05, .05), (.31, -.08, .05)):
        for t in (0, 45):
            c.line(place([rect(-r, -r, r, r) * w], k(x, y), 1, t)[0], w * .007, color, True, hi=1)
        c.dots([k(x, y)], w * .012, color, hi=1)
    return sew(c, .14, .12)


@art
def ram_horns(color=GOLD, w=18.0, knot=True):
    """Kazakh and Kyrgyz horn ornament for the back and corners of a coat"""
    c = sheet(w, w, 34)
    for t in range(4):
        c.draw(horns(), [color], np.array([w / 2, w / 2]) + turn2(np.array([0, w * .255]), t * 90), w * .48, t * 90, hi=1)
    if knot:
        c.fill(diamond((w / 2, w / 2), w * .16), color, hi=1)
    return sew(c, .12, .10)


def man_figure(gun=True):
    """small cut-out man with a gun, for appliqué and hide paintings"""
    q = [circle((0, .40), .075), ccw(C([(-.10, .30), (.10, .30), (.09, .02), (.12, -.08), (-.12, -.08), (-.09, .02)], 5))] + thick([(-.06, -.06), (-.10, -.28), (-.08, -.48), (-.15, -.48)], [.09, .075, .06, .05]) + thick([(.06, -.06), (.13, -.27), (.16, -.47), (.09, -.48)], [.09, .075, .06, .05]) + thick([(-.09, .26), (-.20, .14), (-.28, .20)], .05) + thick([(.09, .26), (.17, .12), (.02, .13)], .05)
    return q + (thick([(-.52, .245), (.16, .115)], [.02, .035]) if gun else [])


def beast(kind="elephant"):
    if kind == "elephant":
        return [ccw(C([(-.30, .12), (-.10, .26), (.20, .27), (.38, .14), (.38, -.04), (.20, -.10), (-.16, -.10), (-.30, -.02)], 6)), ellipse((-.32, .16), .13, .13)] + thick(C([(-.42, .12), (-.52, -.06), (-.50, -.26), (-.60, -.30)], 6, False), np.linspace(.12, .04, 19)) + [rect(x, -.40, x + .10, -.02, .03) for x in (-.22, -.08, .14, .27)] + thick([(-.42, .05), (-.60, .02)], [.04, .01]) + thick([(.38, .12), (.46, -.12)], .02)
    if kind == "crocodile":
        return [ccw(C([(-.52, .02, 1), (-.30, .09), (-.10, .13), (.16, .10), (.36, .04), (.56, .03, 1), (.36, -.05), (.16, -.10), (-.10, -.12), (-.30, -.06)], 6))] + thick([(-.16, .08), (-.20, .22)], .05) + thick([(.12, .06), (.14, .21)], .05) + thick([(-.16, -.08), (-.20, -.22)], .05) + thick([(.12, -.06), (.14, -.21)], .05)
    if kind == "fish":
        return [ccw(C([(-.40, 0, 1), (-.16, .17), (.12, .12), (.26, .02), (.44, .16, 1), (.38, 0), (.44, -.16, 1), (.26, -.02), (.12, -.12), (-.16, -.16)], 6))]
    if kind == "bird":
        return [ccw(C([(-.46, .16, 1), (-.32, .24), (-.22, .14), (.04, .14), (.44, .30, 1), (.30, .02), (.06, -.12), (-.16, -.06), (-.28, .08)], 6))] + thick([(-.02, -.08), (-.02, -.32), (-.10, -.32)], .03) + thick([(.08, -.08), (.08, -.32), (.0, -.32)], .03)
    # leopard
    return [q for q in lion()[0][0]] + lion()[1][0]


# ================================================================ the Plains: ghost shirts and painted hides. Laid on hide or muslin
def horse_figure(rider=True):
    h = [ccw(C([(-.30, .06), (-.10, .10), (.14, .10), (.30, .06), (.32, -.06), (.14, -.11), (-.12, -.10), (-.28, -.06)], 6)), ccw(C([(-.30, .06), (-.40, .26), (-.44, .32, 1), (-.52, .20), (-.57, .12), (-.50, .11), (-.42, .15), (-.30, -.02)], 5))]
    h += thick(C([(-.24, -.04), (-.40, -.16), (-.54, -.18)], 5, False), np.linspace(.07, .03, 11)) + thick(C([(-.20, -.05), (-.30, -.24), (-.42, -.34)], 5, False), np.linspace(.07, .03, 11)) + thick(C([(.24, -.03), (.36, -.18), (.52, -.26)], 5, False), np.linspace(.09, .03, 11)) + thick(C([(.20, -.05), (.26, -.24), (.38, -.36)], 5, False), np.linspace(.09, .03, 11)) + thick(C([(.30, .05), (.42, .10), (.56, .02)], 5, False), np.linspace(.05, .015, 11))
    m = [circle((-.02, .42), .055), ccw(C([(-.07, .36), (.05, .36), (.06, .14), (-.05, .12)], 4))] + thick([(0, .16), (-.08, .02), (-.05, -.13), (-.11, -.14)], [.075, .06, .04, .03]) + thick([(-.03, .32), (-.18, .25)], .04) + thick([(-.52, .36), (.30, .20)], .016) + sum([thick([(.02, .44), (.10 + i * .05, .50 - i * .05)], [.02, .03]) for i in range(4)], [])
    return h, m if rider else []


def war_bonnet(c, o, R, colors, n=28, rings=3):
    """feathered circle, the great sun design of painted robes"""
    a, b, d = colors
    for j in range(rings):
        r0, r1 = R * (1 - j * .30), R * (.74 - j * .28)
        k = max(10, int(n * r0 / R))
        for i in range(k):
            t = (i + .5 * (j % 2)) * 360 / k
            w = math.pi * r0 / k * 1.5
            q = np.array([(0, r1), (w * .55, r1 + (r0 - r1) * .45), (0, r0), (-w * .55, r1 + (r0 - r1) * .45)])
            c.fill(place([ccw(q)], o, 1, t), [a, b][i % 2], hi=.2), c.line(place([q], o, 1, t)[0], R * .008, d, True)
    c.fill(circle(o, R * .10), b), c.line(circle(o, R * .10), R * .010, d, True)


@art
def bonnet_robe(w=120.0, colors=("#a33a28", "#2c2a2a", "#2a211b", "#c99a3a")):
    """painting for the back of a man's buffalo robe: feathered sun, with horsemen round it"""
    c = sheet(w, w * .95, 8)
    o = np.array([w / 2, w * .50])
    war_bonnet(c, o, w * .30, [colors[0], colors[1], colors[2]])
    r = np.random.default_rng(5)
    for i, a in enumerate(np.arange(20, 380, 45)):
        p = o + np.array([math.cos(math.radians(a)) * w * .41, math.sin(math.radians(a)) * w * .38])
        h, m = horse_figure()
        k = [colors[1], colors[0], colors[3], "#4a5f7a"][i % 4]
        c.fill(place(h, p, w * .125, r.uniform(-8, 8), i % 2 == 0), k), c.fill(place(m, p, w * .125, 0, i % 2 == 0), colors[2] if k != colors[1] else colors[0])
    c.al *= .92 - .22 * step(noise(c.H, c.W, (30, 30), 2, 3), .0, .8)
    return c


@art
def war_record(w=50.0, seed=0, figures=9, colors=("#2a211b", "#a33a28", "#3a5a7a", "#c99a3a")):
    """hide painting of deeds: riders, bows, guns, hoof prints; for shirts, robes, tipi cloth"""
    c = sheet(w, w * .8, 16)
    r = np.random.default_rng(seed)
    n = int(math.ceil(math.sqrt(figures)))
    for i in range(figures):
        p = np.array([(i % n + .5 + r.uniform(-.12, .12)) * c.w / n, (i // n + .5 + r.uniform(-.12, .12)) * c.h / math.ceil(figures / n)])
        k, s, f = colors[i % len(colors)], c.w / n * .82, r.random() < .5
        if i % 4 == 3:
            c.fill(place(man_figure(), p, s * .75, 0, f), k)
        else:
            h, m = horse_figure()
            c.fill(place(h, p, s, r.uniform(-6, 6), f), k), c.fill(place(m, p, s, 0, f), colors[(i + 1) % len(colors)] if i % 2 else colors[0])
        for j in range(5):
            q = p + (s * (.62 + j * .10) * (1 if not f else -1), -s * .42 + r.normal(0, .2))
            c.fill(place([C([(-.5, -.4, 1), (-.5, .2), (0, .5), (.5, .2), (.5, -.4, 1), (.2, 0), (-.2, 0)], 4)], q, s * .05, 90 if not f else -90), colors[0])
    c.al *= .92 - .25 * step(noise(c.H, c.W, (20, 24), 2, 3), .0, .8)
    return c


def soaring(w=1.0):
    """eagle with spread wings seen from below"""
    f = []
    for i in range(9):
        t = i / 8
        o = np.array([.07 + .36 * t, .06 + .05 * math.sin(t * 3)])
        f += thick([o, o + turn2(np.array([0, -.20 + .06 * t]), 8 + 34 * t)], [.055, .035])
    return both(f + thick(C([(0, .06), (.22, .14), (.46, .08)], 6, False), np.linspace(.10, .04, 13))) + [ellipse((0, 0), .07, .15), circle((0, .18), .05), ccw(C([(-.04, .20), (0, .28), (.05, .20)], 3))] + sum([thick([(x * .5, -.10), (x, -.30)], [.04, .06]) for x in (-.09, -.045, 0, .045, .09)], [])


@art
def ghost_eagle(w=34.0, color="#2a2a30", tip="#ded6c0"):
    """eagle on the back or breast of a ghost shirt"""
    c = sheet(w, w * .66, 24)
    c.fill(place(soaring(), (w / 2, w * .35), w * .98), color)
    c.dots([(w * (.5 + s * (.12 + .36 * i / 7)), w * (.215 + .012 * i)) for s in (1, -1) for i in range(8)], w * .010, tip)
    return c


@art
def ghost_signs(w=70.0, seed=1, colors=("#a33a28", "#2f4f7a", "#c99a3a", "#2a2a30", "#3f6a4a")):
    """scattered signs of a ghost shirt: stars, moons, sun, birds, dragonflies, buffalo tracks, hail and tipis"""
    c = sheet(w, w * .9, 14)
    r = np.random.default_rng(seed)
    P = [(x + r.uniform(-.05, .05) + (.08 if j % 2 else 0), y + r.uniform(-.03, .03)) for j, y in enumerate(np.linspace(.10, .92, 5)) for x in np.linspace(.08, .84, 5)]
    for i, (x, y) in enumerate(P):
        p, k, s, z = np.array([x * w, y * w * .9]), colors[int(r.integers(5))], w * r.uniform(.050, .085), i % 7
        if z in (0, 4):
            c.fill(star(5, s * .55, None, p, r.uniform(-15, 15)), k)
        elif z == 1:
            c.fill(place([crescent(.5, .42, .18)], p, s, r.uniform(-30, 30)), k)
        elif z == 2:
            c.fill(place(beast("bird"), p, s * 1.5, 0, r.random() < .5), k)
        elif z == 3:                                            # dragonfly
            c.fill(place(thick([(0, -.5), (0, .38)], [.03, .07]) + both([ellipse((.24, .22), .24, .055, 8), ellipse((.21, .05), .21, .05, -10)]) + [circle((0, .42), .07)], p, s * 1.2, r.uniform(-25, 25)), k)
        elif z == 5:
            c.fill(ring(p, s * .42, s * .30), k), c.fill([thick([p + turn2(np.array([s * .5, 0]), a), p + turn2(np.array([s * .68, 0]), a)], s * .07)[0] for a in range(0, 360, 45)], k)
        else:
            c.fill([ccw(np.array([(-.34, -.4), (.34, -.4), (.05, .34), (-.05, .34)])) * s * 1.2 + p] + thick([p + (-.03 * s, .38 * s), p + (-.16 * s, .62 * s)], s * .05) + thick([p + (.03 * s, .38 * s), p + (.16 * s, .62 * s)], s * .05), k), c.fill([ccw(np.array([(-.10, -.4), (.10, -.4), (0, -.02)])) * s * 1.2 + p], "#e0d8c2")
    q = r.uniform(0, 1, (70, 2)) * (w, w * .9)
    c.dots(q, w * .0045, colors[1])
    c.al *= .92 - .25 * step(noise(c.H, c.W, (24, 24), 2, 3), .0, .8)
    return c


@art
def hail(w=60.0, color="#e6e2d6", n=90, seed=0, r=.9):
    """hail spots of the Heyoka and war shirts"""
    c = sheet(w, w, 12)
    g = np.random.default_rng(seed)
    c.dots(g.random((n, 2)) * w, g.uniform(.6, 1.2, n) * r, color)
    return c


@art
def lightning(w=10.0, h=60.0, color="#a33a28", n=6, t=1.1):
    """zigzag of lightning"""
    c = sheet(w, h, 14)
    c.line([((.18 + .64 * (i % 2)) * w, (.02 + .96 * i / n) * h) for i in range(n + 1)], t, color)
    return c


@art
def charro(w=40.0, color="#ded6c0", second=None):
    """scrolls and flowers in braid for the jackets of chinacos and charros"""
    c = sheet(w, w * .9, 20)
    s = w / 2
    for k in (1, -1):
        for y, r, x in ((.68, .16, .24), (.40, .13, .25), (.16, .10, .20)):
            o = np.array([s + k * x * w, y * w])
            c.line(spiral(o, r * w, 1.35, 90 if k > 0 else 90, .12, hand=-k), w * .013, color, hi=1)
            c.line(C([o + (-k * r * w, -.02 * w), o + (-k * (r + .05) * w, -.12 * w), o + (-k * r * .4 * w, -.17 * w)], 7, False), w * .011, color, hi=1)
            for a in (20, 80, 140):
                c.fill(place([leaf(.30)], o + turn2(np.array([k * r * w * 1.12, 0]), a * k), w * .055, a * k - 90 * k), second or color, hi=1)
            c.draw(rosebud((0, 1, 1), 6), [color, second or shade(color, .7)], o, w * .07, hi=1)
    return sew(c, .12, .12)


@art
def picture_boar(w=20.0):
    """white boar and rising sun, badge of Richard III's men; kept for livery coats"""
    c = sheet(w, w * .7)
    c.fill(place(beast("elephant")[:1], (w / 2, w * .35), w), WHITE, hi=.8)
    return sew(c)


del ART["picture_boar"]
ART.update(_N)
