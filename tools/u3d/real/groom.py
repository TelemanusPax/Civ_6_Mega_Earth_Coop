"""Hair as single strands: roots on the skin, growth along a combed direction, layers, locks, single loose hairs. Everything in cm.
Every function returns dict(P=(strands, points, 3), r=(root radius, tip radius), ...)"""
import numpy as np
import mh, geo, face, paint, field
from geo import unit


class Head:
    """a person's head ready for hair: V = coarse points"""

    def __init__(s, V, X=None):
        s.S, _ = face.head(2)
        s.X = s.S.up(V)
        s.R = paint._X(2)
        s.N = geo.normals(s.X, s.S.quads)
        s.z = paint.zones(2)
        q = s.S.quads
        s.area = np.linalg.norm(np.cross(s.X[q[:, 2]] - s.X[q[:, 0]], s.X[q[:, 3]] - s.X[q[:, 1]]), axis=1) / 2
        hair = s.z["hair"] > .5
        s.scale = (np.ptp(s.X[hair], 0) / np.ptp(s.R[hair], 0))
        s.c = s.X[hair].mean(0) + (paint.SKULL - s.R[hair].mean(0)) * s.scale
        lo, hi = s.X[q].reshape(-1, 3).min(0) - 1, s.X[q].reshape(-1, 3).max(0) + 5
        lo[:2], hi[:2] = np.maximum(lo[:2], s.c[:2] - 24), np.minimum(hi[:2], s.c[:2] + 24)
        s.field = field.Field(s.X, q, .45, 3, (lo - (3, 3, 0), hi + (2, 3, 0)))

    def height(s, P):
        """height above the skin and the outward direction"""
        return s.field.both(P)

    def ref(s, P):
        """place on the reference head for a place near this head"""
        return (P - s.c) / s.scale + paint.SKULL

    def roots(s, dens, n, rng):
        """n random places with the given density (value per fine point)"""
        w = np.clip(dens[s.S.quads].mean(1), 0, None) * s.area
        q = rng.choice(len(w), n, p=w / w.sum())
        a, b = rng.random(n), rng.random(n)
        st = s.S.st[q]
        k = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
        st = (st * k[..., None]).sum(1)
        f = s.S.face[q]
        g = lambda X: s.S.at(f, st[:, 0], st[:, 1], X)
        return dict(P=g(s.X), N=unit(g(s.N)), R=g(s.R), at=g)


def nearest(A, B, k=1):
    """number of the nearest of B for every A"""
    out = np.zeros(len(A), int)
    b2 = (B * B).sum(1)
    for c in np.array_split(np.arange(len(A)), max(1, len(A) * len(B) // 30000000)):
        out[c] = (b2 - 2 * A[c] @ B.T).argmin(1)
    return out


def flow(anchors, width=2.6, part=None):
    """combing direction from a few strokes: (view, a, b, side, (dx, dy, dz)), side 1 = the person's left, -1 = right, 0 = both (mirrored).
    part = (y at the front, y at the back, x where it ends) for a parting: strokes do not act across it"""
    A, D, G = [], [], []
    for v, a, b, side, d in anchors:
        p = paint.on(v, [(a, b)])[0]
        for g in ((1, -1) if side == 0 else (side,)):
            A.append(p * (1, g, 1))
            D.append(np.array(d, float) * ((1, g, 1) if side == 0 else (1, 1, 1)))
    A, D = np.array(A), unit(np.array(D))

    def halves(P):
        y = np.interp(P[:, 0], [part[2], 14], [part[1], part[0]])
        return np.where(P[:, 1] > y, 1, -1), paint.step(P[:, 0], part[2] - 1, part[2] + 2)

    def f(R):
        d2 = ((R[:, None] - A[None]) ** 2).sum(2)
        if part:
            g, w = halves(R)
            h, _ = halves(A)
            d2 = d2 + 160.0 * (g[:, None] != h[None]) * w[:, None] * paint.step(A[None, :, 2], 164, 168)
        k = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * width ** 2))
        return unit(k @ D)
    return f


def grow(H, ro, field, L, rng, n=12, lift=.8, stand=1.2, rise=.10, base=.05, grav=.0, swing=.0):
    """strands from the roots along the field, lying on the skull in layers. L: length per strand; lift: how upright they start; stand: cm until they lie down; rise: cm of height gained per cm of length"""
    N = len(ro["P"])
    P = np.zeros((N, n, 3))
    P[:, 0] = ro["P"]
    ds = L / (n - 1)
    u = rng.random(N)
    p, d = ro["P"].copy(), None
    for k in range(1, n):
        h, out = H.height(p)
        t = field(H.ref(p))
        t = unit(t - out * (t * out).sum(1, keepdims=True))
        s = (k - .5) * ds
        up = lift * np.exp(-s / stand)[:, None]
        g = unit(t + out * up + np.array([0, 0, -grav]))
        d = g if d is None else unit(.55 * d + .45 * g)
        p = p + d * ds[:, None]
        h, out = H.height(p)
        want = base + rise * k * ds * (.35 + 1.3 * u)
        low = h < want
        p = p + out * (np.where(low, want - h, (want - h) * .18))[:, None]
        P[:, k] = p
    return P


def locks(P, key, rng, size=.5, pull=.6, shape=1.4, keep=.25, wave=0.0, period=3.0, seed=0):
    """gathers strands into locks: size = distance between locks at the roots (cm), pull 0..1 at the tips; wave = cm of common waviness"""
    N, n = P.shape[:2]
    m = max(8, int(N / max(4.0, N * size ** 2 / 420.0)))
    c = rng.choice(N, min(m, N), replace=False)
    j = nearest(key, key[c])
    Lk = P[c][j]
    s = np.linspace(0, 1, n) ** shape
    w = pull * (.55 + .9 * rng.random(len(c)))[j, None] * s[None]
    w = np.clip(w, 0, .95)[..., None]
    off = (P[:, :1] - Lk[:, :1]) * keep
    Q = P * (1 - w) + (Lk + off) * w
    if wave:
        L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)
        t = unit(np.gradient(Q, axis=1))
        a = unit(np.cross(t, np.array([.3, .2, 1.0])))
        b = np.cross(t, a)
        ph, fr = rng.random(len(c)) * 6.28, 1 + .5 * (rng.random(len(c)) - .5)
        x = np.linspace(0, 1, n)[None] * L[:, None] / period * 6.28 * fr[j, None] + ph[j, None]
        x = x + .5 * rng.random((N, 1))
        amp = wave * np.minimum(1, np.linspace(0, 1, n) * 2.2)[None]
        Q = Q + (a * np.sin(x)[..., None] + b * np.cos(x * .9)[..., None] * .7) * amp[..., None]
    return Q


def frizz(P, rng, amount=.03, scale=3):
    """every hair a little different from its neighbour"""
    N, n = P.shape[:2]
    k = np.linspace(0, 1, n)
    out = np.zeros_like(P)
    for i in range(scale):
        a, f, ph = rng.normal(size=(N, 1, 3)), (1 + i) * (1 + .6 * rng.random((N, 1, 1))), rng.random((N, 1, 3)) * 6.28
        out += a * np.sin(k[None, :, None] * 6.28 * f * .5 + ph) / (1 + i)
        out -= (a * np.sin(ph) / (1 + i))
    return P + out * amount * np.minimum(1, k * 3)[None, :, None]


def coil(ro, L, rng, n=22, r=(.09, .16), pitch=(.13, .22), lean=.45, seedfield=None):
    """tight curls: every hair winds like a spring away from the skin; neighbours wind alike"""
    N = len(ro["P"])
    g = paint.noise(ro["R"], .35, 71), paint.noise(ro["R"], .35, 72), paint.noise(ro["R"], .5, 73)
    ax = unit(ro["N"] + lean * np.stack(g, 1) + .22 * rng.normal(size=(N, 3)))
    a = unit(np.cross(ax, (.31, .2, .93)))
    b = np.cross(ax, a)
    R = rng.uniform(*r, N) * (.75 + .5 * (g[0] * .5 + .5))
    pt = rng.uniform(*pitch, N)
    ph = 6.28 * (1.4 * g[1] + .25 * rng.random(N))
    sp = np.where(paint.noise(ro["R"], .8, 74) > 0, 1, -1)
    t = np.linspace(0, 1, n)[None]
    h = t * L[:, None]                                          # height along the axis
    q = h / pt[:, None] * 6.28 * sp[:, None] + ph[:, None]
    rad = R[:, None] * np.minimum(1, t * 5)
    P = ro["P"][:, None] + ax[:, None] * h[..., None] + a[:, None] * ((np.cos(q) - np.cos(ph)[:, None]) * rad)[..., None] + b[:, None] * ((np.sin(q) - np.sin(ph)[:, None]) * rad)[..., None]
    return P


def curls(H, rng, n=60000, length=1.0, fade=.55, recede=0.0, **o):
    """close cropped curly hair; fade: how much shorter the sides are"""
    R = H.R
    edge = H.z["hair"] - recede * paint.step(R[:, 0], 8, 12) + .12 * paint.noise(R, .8, 5)
    ro = H.roots(paint.step(edge, -.08, .5), n, rng)
    e = ro["at"](edge)
    L = length * (1 - fade * (1 - paint.step(ro["R"][:, 2], 160.5, 168))) * (.35 + .65 * paint.step(e, -.1, 1.3)) * (.75 + .4 * rng.random(n))
    return dict(P=outside(H, coil(ro, L, rng, **o)), r=(.0046, .0030))


def queue(H, rng, n=16000, knot=(-7.6, 0, 160.5), r=1.0, front=3.5, slope=.35, rise=.35, down=2.5):
    """Manchu and similar hair: shaved in front of a line over the crown, the rest combed tightly to the place where the plait begins. knot: that place (cm, in the head's own space); front: x of the line at the height of the ear, slope: how far it runs back per cm of height"""
    R = H.R
    dens = paint.step(H.z["hair"] + .15 * paint.noise(R, .8, 5), -.1, .9) * paint.step(R[:, 0], front - slope * (R[:, 2] - 160) + .25 + .25 * paint.noise(R, .5, 9), front - slope * (R[:, 2] - 160) - .4)
    ro = H.roots(dens, n, rng)
    K = np.array(knot, float) + rng.normal(size=(n, 3)) * r * .35
    m = 14
    t = np.linspace(0, 1, m)
    P = ro["P"][:, None] * (1 - t[None, :, None]) + K[:, None] * t[None, :, None]
    u = rng.random(n)
    for k in range(1, m):
        for _ in range(3):
            h, o = H.height(P[:, k])
            want = .06 + rise * t[k] * (.3 + u)
            P[:, k] += o * np.maximum(want - h, 0)[:, None]
    e = np.stack([K - (0, 0, .5 * down) + rng.normal(size=(n, 3)) * .1, K - (0, 0, down) + rng.normal(size=(n, 3)) * .1], 1)
    P = np.concatenate([P, e], 1)
    P[:, 1:-3] = (P[:, :-4] + 2 * P[:, 1:-3] + P[:, 2:-2]) / 4
    return dict(P=frizz(P, rng, .03), r=(.0048, .0040))


def combed(H, rng, n=60000, knots=((-1.8, 8.0, 152.5), (-1.8, -8.0, 152.5)), part=0.0, r=1.1, thick=1.0, low=.35, down=4.0, wisps=.02, recede=0.0, sweep=(2.8, 8.0, 159.3), lead=(0, 0, -1.0)):
    """long hair parted in the middle and combed smoothly over the ears to the places where the locks or plaits begin (cm, in the head's own space). part: y of the parting; thick: volume; low: how much it sags on its way;
    sweep: where hair from the brow passes above the ear; lead: where the locks go on from the knots (y outwards)"""
    R = H.R
    edge = H.z["hair"] - recede + .30 * paint.noise(R, 1.0, 5) + .2 * paint.noise(R, .4, 6)
    line = part + .10 * paint.noise(R * (1, 0, 1), 2.5, 3)
    dens = paint.step(edge, -.1, 1.1) * (.10 + .90 * paint.step(np.abs(R[:, 1] - line), .04, .22))
    dens = dens * (1 + 3.5 * np.exp(-((R[:, 1] - line) / 1.5) ** 2))     # beside the parting only the hair that grows there covers the skin
    ro = H.roots(dens, n, rng)
    left = ro["R"][:, 1] > ro["at"](line)
    K = np.where(left[:, None], knots[0], knots[1]) + rng.normal(size=(n, 3)) * r * (.30, .22, .30)
    m = 18
    t = np.linspace(0, 1, m)
    P = ro["P"][:, None] * (1 - t[None, :, None]) + K[:, None] * t[None, :, None]
    l = np.linalg.norm(K - ro["P"], axis=1)
    q = paint.step(ro["P"][:, 0], 1.5, 5.5)                     # what grows above the brow is first drawn back over the temple
    P[:, :, 2] -= (low * np.sin(np.pi * t)[None] * (l * (1 - q))[:, None] * .25)
    C = np.stack([np.full(n, sweep[0]) + rng.normal(size=n) * .8, np.where(left, 1, -1) * sweep[1], sweep[2] + 1.2 * (rng.random(n) - .5)], 1)
    B = ro["P"][:, None] * ((1 - t) ** 2)[None, :, None] + (2 * C - .5 * (ro["P"] + K))[:, None] * (2 * t * (1 - t))[None, :, None] + K[:, None] * (t ** 2)[None, :, None]
    P = P * (1 - q[:, None, None]) + B * q[:, None, None]
    u = rng.random(n)
    key = ro["R"]
    up = thick * (.10 + .75 * u * paint.step(l, 2, 14))         # what grows farther away lies on top
    for k in range(1, m):
        for _ in range(4):
            h, o = H.height(P[:, k])
            want = .05 + up * paint.step(t[k], 0, .35) + .15 * thick * t[k]
            P[:, k] += o * np.where(h < want, want - h, (want - h) * q * (1 - paint.step(t[k], .72, .95)))[:, None]      # hair that is swept back lies close to the skull
    for _ in range(2):
        P[:, 1:-1] = .5 * P[:, 1:-1] + .25 * (P[:, :-2] + P[:, 2:])
    for size, pull in ((1.0, .30), (.35, .45)):
        P = locks(P, key, rng, size, pull, 1.0, .25)
    lead = np.where(left[:, None], 1.0, np.array([1.0, -1.0, 1.0])) * lead
    e = np.stack([K + a * down * lead + rng.normal(size=(n, 3)) * .12 for a in (.4, 1.0)], 1)
    P = np.concatenate([P, e], 1)
    k = rng.random(n) < wisps                                   # single hairs that stand off
    P[k] += (H.height(P[k])[1] * rng.random((k.sum(), 1, 1)) * .5) * np.sin(np.pi * np.linspace(0, 1, P.shape[1]))[None, :, None]
    # short flat hair underneath: where the long strands part to go to different sides the skin would show
    k2 = n // 2
    back = paint.step(R[:, 0], 3.0, .0) * paint.step(R[:, 2], 159.0, 155.0) * np.exp(-((R[:, 1] - line) / 3.2) ** 2)          # the nape, from which everything is drawn to both sides
    r2 = H.roots(paint.step(edge, -.1, .9) * paint.step(np.abs(R[:, 1] - line), .02, .12) * (1 + 6 * back), k2, rng)
    kn = np.array(knots, float)

    def way(Q):
        g = Q[:, 1] > part
        q = np.where(g[:, None], kn[0], kn[1]) - Q
        side = np.exp(-((Q[:, 1] - part) / 2.0) ** 2) * np.linalg.norm(q, axis=1)
        return unit(q + np.stack([0 * side, np.where(g, .8, -.8) * side, 0 * side], 1))
    F2 = grow(H, r2, way, (3.2 + 3.0 * rng.random(k2)), rng, P.shape[1], .25, .5, .015, .03)
    P = np.concatenate([P, locks(F2, r2["R"], rng, .5, .35, 1.0, .3)])
    return dict(P=outside(H, frizz(P, rng, .03)), r=(.0048, .0038))


FACE = [("front", .12, 156.3, 0, (.25, .45, -1)), ("front", .7, 156.2, 0, (.2, 1, -.55)), ("front", 1.6, 156.0, 0, (-.1, 1, -.42)), ("front", 2.5, 155.5, 0, (-.45, .9, -.55)), ("front", 3.0, 154.8, 0, (-.5, .5, -.9)),
        ("left", 7.5, 158.5, 0, (.15, 0, -1)), ("left", 8.0, 155.0, 0, (.35, 0, -1)), ("left", 10.5, 156.5, 0, (.25, 0, -1)), ("left", 11.0, 153.0, 0, (.35, .1, -1)), ("front", 2.4, 153.0, 0, (.3, -.05, -1)), ("front", .6, 152.0, 0, (.35, 0, -1)), ("front", 0, 153.3, 0, (.3, 0, -1)), ("left", 9.0, 149.6, 0, (.5, 0, -.8))]


def tash(H, rng, n=2600, length=2.2, curl=.0, thick=1.0, droop=0.0, rise=.20, thin=1.0):
    """moustache, combed to both sides. curl > 0: tips turned up; droop: hangs beside the mouth"""
    y = np.abs(H.R[:, 1])
    ro = H.roots(H.z["tash"] * (1 - .55 * np.exp(-(y / .16) ** 2)) * thin, n, rng)
    r = ro["R"]
    L = length * (.55 + .55 * np.clip(np.abs(r[:, 1]) / 2.0, 0, 1)) * (.75 + .4 * rng.random(n)) * thick
    P = grow(H, ro, flow(FACE, .75), L, rng, 10, .9, .35, rise, .03, .0)
    t = np.linspace(0, 1, 10)[None, :, None] ** 2
    side = np.sign(r[:, 1])[:, None, None]
    P = P + t * np.array([0, 0, 1.0]) * (1.1 * curl - .9 * droop) * L[:, None, None] * .5 - t * side * np.array([0, 1.0, 0]) * .25 * droop * L[:, None, None]
    P = locks(P, r, rng, .30, .45, 1.2, .3)
    return dict(P=outside(H, frizz(P, rng, .02), .03), r=(.0048, .0018))


def beard(H, rng, n=16000, length=2.5, only=None, grav=.35, wave=.05, rise=.25, chin=1.0):
    """full beard; only: fn(place on the reference head) -> 0..1, e.g. just the chin"""
    d = np.clip(H.z["beard"], 0, 1) ** 1.2
    if only:
        d = d * only(H.R)
    ro = H.roots(d, n, rng)
    r = ro["R"]
    L = length * (.45 + .55 * paint.step(154.8 - r[:, 2] + .25 * (r[:, 0] - 10), -1.5, 2.5) * chin) * (.7 + .45 * rng.random(n))
    P = grow(H, ro, flow(FACE, 1.2), L, rng, 11, 1.0, .5, rise, .04, grav)
    P = locks(P, r, rng, .5, .5, 1.2, .3, wave, 1.8)
    return dict(P=outside(H, frizz(P, rng, .05), .02), r=(.0050, .0020))


def outside(H, P, least=.02):
    """no hair inside the skull"""
    for _ in range(8):                                          # deep inside the nearest way out is not the right one at once
        h, n = H.height(P)
        if (h > least - .01).all():
            break
        P = P + n * np.clip(least - h, 0, 1)[..., None]
    return P


# ---------------------------------------------------------------- hair cuts
def cut(H, style, rng, n=52000, **o):
    """hair of the head. style: a name of CUTS; o changes single values"""
    c = {**CUTS[style], **o}
    z, R = H.z, H.R
    edge = z["hair"] - c.get("recede", 0) * paint.step(R[:, 0], 8, 12) + .35 * paint.noise(R, 1.2, 5) + .25 * paint.noise(R, .4, 6)
    dens = paint.step(edge, -.15, c.get("soft", 1.5)) * (.88 + .12 * paint.noise(R, 2.0, 8))
    if "bald" in c:
        dens = dens * c["bald"](R)
    ro = H.roots(dens, n, rng)
    r = ro["R"]
    L = c["length"](r) * (1 + c.get("uneven", .10) * rng.normal(size=n)).clip(.55, 1.5)
    L = L * (.45 + .55 * paint.step(ro["at"](edge), -.1, 1.6))                                                 # shorter towards the hairline
    f = flow(c["comb"], c.get("width", 2.6), c.get("part"))
    P = grow(H, ro, f, L, rng, c.get("points", 12), c.get("lift", .8), c.get("stand", 1.2), c.get("rise", .1), c.get("base", .05), c.get("grav", 0))
    for size, pull, shape, wave, period in c.get("locks", []):
        P = locks(P, r, rng, size, pull, shape, .3, wave, period)
    P = frizz(P, rng, c.get("frizz", .035))
    k = rng.random(n) < c.get("loose", .02)                                                                     # single hairs that will not lie down
    if k.any():
        P[k] = P[k] + (H.height(P[k])[1] * rng.random((k.sum(), 1, 1)) * .55 + rng.normal(size=(k.sum(), 1, 3)) * .25) * (np.linspace(0, 1, P.shape[1]) ** 1.5)[None, :, None]
    return dict(P=outside(H, P), r=(.0042, .0016))


top = lambda r: paint.step(r[:, 2], 166.0, 169.5)
COMB_SIDE = [("front", .6, 169.5, 1, (-.15, -1, .25)), ("front", .5, 172.0, 1, (-.35, -1, .1)), ("front", .5, 169.0, -1, (-.25, -1, .15)), ("front", 3.0, 169.5, -1, (-.5, -1, -.5)), ("front", 3.0, 172.0, -1, (-.6, -1, -.25)), ("left", 4.0, 172.5, -1, (-.8, -.7, -.1)),
             ("front", 3.6, 170.0, 1, (-.55, .6, -.6)), ("front", 4.6, 168.8, 1, (-.7, .35, -.8)), ("left", 8.0, 169.5, 1, (-.7, .3, -.7)), ("left", 8.0, 169.5, -1, (-.6, -.3, -.8)), ("left", 9.8, 166.0, 0, (-.75, .1, -.65)), ("left", 8.0, 163.5, 0, (-.45, 0, -1)), ("left", 7.4, 160.8, 0, (-.1, 0, -1)),
             ("left", 4.0, 165.5, 0, (-.7, 0, -.8)), ("left", 2.0, 162.0, 0, (-.6, 0, -.9)), ("left", 0.0, 169.0, 0, (-.8, 0, -.7)), ("back", 1.0, 168.0, 0, (0, .05, -1)), ("back", 2.0, 163.0, 0, (0, .1, -1)), ("back", 2.0, 158.0, 0, (0, .05, -1)), ("back", .5, 172.0, 0, (-.9, 0, -.4))]
CUTS = dict(
    side=dict(comb=COMB_SIDE, part=(3.1, 2.4, 1.5), length=lambda r: 1.2 + 1.5 * paint.step(r[:, 2], 159, 164.5) + 1.0 * paint.step(r[:, 2], 164, 167.5) + 2.2 * top(r) * paint.step(r[:, 0], -1, 5), uneven=.22, rise=.10, lift=.9, stand=1.1, width=2.2,
              locks=[(1.1, .5, 1.1, .10, 6.0), (.42, .55, 1.5, .05, 3.0), (.2, .35, 1.8, .02, 1.7)], frizz=.05, loose=.035),
    crop=dict(comb=COMB_SIDE, length=lambda r: .7 + 1.3 * top(r) + .6 * paint.step(r[:, 2], 160, 166), rise=.25, lift=1.2, stand=1.4, uneven=.2, locks=[(.45, .4, 1.4, .03, 2.0)], frizz=.04, loose=.03))


# ---------------------------------------------------------------- brows, lashes, stubble
def brows(H, rng, n=520, length=.92, wild=.3, thick=1.0, meet=0.0):
    """eyebrows; meet: how much hair stands between them"""
    s, r0 = H.z["brows"], H.R
    d, _ = paint.line("front", paint.BROW, r0)
    d = d + .055 * paint.noise(r0, .28, 3) + .05 * paint.noise(r0, .9, 4)
    wid = np.interp(s, [0, .1, .35, .7, 1], [.22, .37, .36, .25, .10])
    w = np.exp(-(d / wid) ** 2 * 1.5) * (s > 0) * np.interp(s, [0, .10, .3, .75, 1], [.25, .75, 1.1, 1, .5]) + meet * paint.blob(r0, "front", (0, 163.1), (.9, .8, .35))
    ro = H.roots(np.where(w > .08, w, 0) * (.7 + .3 * paint.noise(r0, .4, 9)).clip(.15, 1), n * 2, rng)
    s, r, N = ro["at"](s.astype(float)), ro["R"], ro["N"]
    side = np.sign(r[:, 1])
    mid = paint.on("front", paint.smooth_path(paint.BROW, 40))  # above or below the middle line of the brow?
    q = np.stack([r[:, 0], np.abs(r[:, 1]), r[:, 2]], 1)
    over = q[:, 2] - mid[nearest(q[:, 1:], mid[:, 1:]), 2]
    a = np.interp(s, [0, .1, .3, .6, 1], [84, 64, 34, 10, -22]) - 55 * np.clip(over / .35, -1, 1) * np.interp(s, [0, .15, .5, 1], [.1, .5, .7, .35]) + rng.normal(size=len(s)) * 16 * (1 + wild)
    a = np.radians(a)
    d = np.stack([np.zeros(len(s)), side * np.cos(a), np.sin(a)], 1)
    L = length * np.interp(s, [0, .15, .5, .85, 1], [.7, .95, 1.0, .75, .5]) * (.55 + .7 * rng.random(len(s)))
    return dict(P=short(ro["P"], N, d, L, rng, .42, .45, 7), r=(.0037 * thick, .0008))


def short(P, N, d, L, rng, lift=.4, lie=.6, n=6, bend=(0, 0, 0)):
    """short hairs: they leave the skin with a lift and lie down along it"""
    t = unit(d - N * (d * N).sum(1, keepdims=True))
    k = np.linspace(0, 1, n)[None, :, None]
    L = np.asarray(L)[:, None, None]
    return P[:, None] + (t[:, None] * k + N[:, None] * (lift * k - lift * lie * k ** 2) + np.array(bend) * k ** 2) * L


def stubble(H, rng, n=7000, length=.075, zone="beard", only=1.0):
    d0 = np.clip(H.z[zone], 0, 1) ** 1.3 + (H.z["tash"] * .9 if zone == "beard" else 0)
    ro = H.roots(d0 * only, n, rng)
    r = ro["R"]
    d = np.stack([-.25 * np.ones(len(r)), .35 * np.sign(r[:, 1]) * paint.step(np.abs(r[:, 1]), .3, 1.5), -np.ones(len(r))], 1)
    return dict(P=short(ro["P"], ro["N"], d, length * (.5 + .8 * rng.random(len(r))), rng, .7, .5, 4), r=(.0034, .0020))


def lashes(V, rng, side="l", up=150, low=80):
    """along the lash strips of the body model"""
    out = []
    for g, n, L in (("2", up, 1.0), ("1", low, .8)):
        v, f, _ = mh.part(V, "helper-%s-eyelashes-%s" % (side, g))
        G = strip(f)                                            # (places along the lid, 5 points from the lid outwards)
        c = mh.part(V, "helper-%s-eye" % side)[0].mean(0)
        G = v[G]
        if np.linalg.norm(G[:, 0] - c, axis=1).mean() > np.linalg.norm(G[:, -1] - c, axis=1).mean():
            G = G[:, ::-1]
        if g == "2":
            out_ = G
        t = np.sort(rng.random(n)) * .94 + .03
        t = t + .012 * np.sin(t * 90 + rng.random() * 6)                                                       # little groups
        x = t * (len(G) - 1)
        i = np.clip(x.astype(int), 0, len(G) - 2)
        w = (x - i)[:, None, None]
        P = G[i] * (1 - w) + G[i + 1] * w
        r = P[:, :1]
        P = r + (P - r) * (L * (.62 + .5 * rng.random(n)) * np.interp(t, [0, .2, .8, 1], [.6, 1, 1, .7]))[:, None, None]
        P = P + rng.normal(size=(n, 1, 3)) * .035 * np.linspace(0, 1, 5)[None, :, None] ** 1.5
        out.append(dict(P=fine(P, 9), r=(.0048 if g == "2" else .0034, .0008)))
    return out


def fine(P, n):
    """more points on soft strands"""
    N, m = P.shape[:2]
    t = np.linspace(0, m - 1 - 1e-6, n)
    i = t.astype(int)
    u = (t - i)[None, :, None]
    q = np.concatenate([2 * P[:, :1] - P[:, 1:2], P, 2 * P[:, -1:] - P[:, -2:-1]], 1)
    a, b, c, d = q[:, i], q[:, i + 1], q[:, i + 2], q[:, i + 3]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def strip(f):
    """orders a strip of quads into a grid with 5 points across"""
    from collections import defaultdict
    e = defaultdict(list)
    for k, q in enumerate(f):
        for i in range(4):
            e[frozenset((q[i], q[(i + 1) % 4]))].append(k)
    nb = defaultdict(set)
    for q in f:
        for i in range(4):
            nb[q[i]].add(q[(i + 1) % 4])
            nb[q[(i + 1) % 4]].add(q[i])
    cnt = np.bincount(f.ravel())
    corner = [i for i in range(len(cnt)) if cnt[i] == 1]
    side = lambda a, b: len(e[frozenset((a, b))]) == 1
    # walk along the border from a corner until the next corner
    for first in [x for x in nb[corner[0]] if side(corner[0], x)]:
        row = [corner[0], first]
        while row[-1] not in corner:
            row.append(next(x for x in nb[row[-1]] if side(row[-1], x) and x != row[-2]))
        if len(row) == 5:
            break
    rows, used = [row], set(row)
    while True:
        nxt = []
        for a in rows[-1]:
            k = [x for x in nb[a] if x not in used]
            if not k:
                return np.array(rows)
            nxt.append(k[0])
        rows.append(nxt)
        used |= set(nxt)
