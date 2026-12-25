"""Things that a tailor, shoemaker and hatter add: collars, cuffs, panels, straps, belts, buttons, boots, hats. All of them sit on the fallen cloth of a Piece and get its weights.
Outlines are drawn in cm on the pattern: front view (y, z) seen on the man (his left is +y), or round the arm."""
import numpy as np
import craft, fit, geo, sew, tailor
from geo import unit
from sew import Piece, even, iso, join, lathe, path, place, strip, stitches, sweep, tube
from tailor import B, BONES, bump, curve, noise, polygon, step


def bone(n, **w):
    """weights of rigid things: bone(5, Head=1)"""
    r = np.zeros((n, len(BONES)), np.float32)
    for k, v in w.items():
        r[:, B[k]] = v
    return r


def rigid(p, **w):
    p.W = bone(len(p.P), **w)
    return p


# ------------------------------------------------------------------ places on the cloth
def spots(p, yz, view="front", arm=.5, smooth=None):
    """places given in the front (or back) view of the pattern: points, normals, weights"""
    x = p.A["x0"]
    yz = np.atleast_2d(np.asarray(yz, float))
    m = np.nonzero((p.N[:, 0] * (1 if view == "front" else -1) > -.2) & (p.A["arm"] < arm))[0] if view in ("front", "back") else np.arange(len(x))
    out = []
    for y, z in yz:
        d = (x[m, 1] - y) ** 2 + (x[m, 2] - z) ** 2
        k = m[np.argsort(d)[:12]]
        s = x[k, 0] * (1 if view == "front" else -1)
        k = k[s > s.max() - 3]
        w = 1 / (((x[k, 1] - y) ** 2 + (x[k, 2] - z) ** 2) + 1e-3)
        w = w[:, None] / w.sum()
        out.append(((p.P[k] * w).sum(0), unit((p.N[k] * w).sum(0)), (p.W[k] * w).sum(0)))
    return [np.array(c) for c in zip(*out)]


def drop_on(p, O, D=(0, 0, -1), up=0.0):
    """rays from O along D onto a piece: points, normals, weights (nan where nothing is hit)"""
    T = np.concatenate([p.F4[:, [0, 1, 2]], p.F4[:, [0, 2, 3]], p.F3])
    t, w, d = craft.rays(p.P, T, O, D)
    k = T[np.maximum(t, 0)]
    f = lambda A: (A[k] * w[..., None]).sum(1)
    X, N, W = f(p.P), unit(f(p.N)), f(p.W)
    X[t < 0] = np.nan
    return X + N * up, N, W


def onto(p, X, far=4.0):
    """nearest places on a piece"""
    T = np.concatenate([p.F4[:, [0, 1, 2]], p.F4[:, [0, 2, 3]], p.F3])
    t, w, d = craft.nearest(p.P, T, X, far)
    k = T[np.maximum(t, 0)]
    f = lambda A: (A[k] * w[..., None]).sum(1)
    return f(p.P), unit(f(p.N)), f(p.W), d


def iron(p, rounds=4, keep=None):
    """smooths a piece like a hot iron; keep: 0..1 per point, how much stays as it is"""
    E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (p.F4, p.F3) if len(F)])
    n = len(p.P)
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]
    q = p.copy()
    k = 0 if keep is None else np.asarray(keep)[:, None]
    edge = np.zeros(n, bool)
    edge[np.unique(p.rim())] = True
    for _ in range(rounds):
        m = np.stack([np.bincount(E.ravel(), q.P[E[:, ::-1]].reshape(-1, 3)[:, i], n) for i in range(3)], 1) / deg
        m[edge] = q.P[edge]
        q.P = q.P * k + m * (1 - k) if keep is not None else m
    q.N = q.normals()
    return q


def panel(p, d, lo=.0, hi=.25, mat=None, flat=0, name="panel", r=None, lining=0.0, base=0.0):
    """a second layer of cloth where d < 0 (d: distance to its outline per point of the garment)"""
    q = p.cut(d)
    if not len(q.F4) + len(q.F3):
        raise ValueError("nothing left of " + name + ": the garment's mesh is coarser than the outline")
    if flat:
        q = iron(q, flat)
    if base:
        q.P = q.P + q.N * base
    q = q.layer(lo, hi, r=r, lining=lining)
    q.mat, q.name = mat or p.mat, name
    return q


def outline(p, d, smooth=.4, step_=.25, up=0.0, least=2.0):
    """the line d = 0 as curves, smoothed"""
    C = [even(c, step_, smooth) for c in iso(p, d) if sew.length(c)[-1] > least]
    for c in C:
        c["P"] = c["P"] + c["N"] * up
    return C


# ------------------------------------------------------------------ round the arm
def armframe(man, side="L"):
    """axis of the forearm at the wrist: origin, along (to the hand), back of the hand, towards the thumb"""
    H = fit.civ()[side + "Hand"]
    e, w = man.J[side + "Forearm"], man.J[side + "Hand"]
    a = unit(w - e)
    w = w - a * 1.6                                             # the edge of a cuff lies on the wrist, a little above the joint
    b = unit(H[:3, 1] - a * (H[:3, 1] @ a))
    return w, a, b, np.cross(a, b) * (1 if side == "L" else -1)


def cuffxy(p, man, side="L", r=4.6):
    """coordinates on the lower sleeve: u = cm round the arm (0: back of the hand side, + towards the thumb), v = cm above the wrist"""
    o, a, b, t = armframe(man, side)
    x = p.A["x0"] - o
    v = -(x @ a)
    u = np.arctan2(x @ t, x @ b) * r
    far = (p.A["x0"][:, 1] * (1 if side == "L" else -1) < 10) | (p.A["arm"] < .5)
    return np.where(far, 99, u), np.where(far, 99, v)


# ------------------------------------------------------------------ collar
AXIS = lambda z: np.stack([np.interp(z, [142, 149, 156, 162], [1.0, 2.6, 4.4, 5.2]), 0 * z, z], -1)


def neckline(man, gap=.9, n=300, rows=36, z0=143.0, z1=158.0, iron_=14):
    """how far the neck reaches from its axis: angles, heights, radii (smooth as a stiff collar sees it)"""
    k = ("neck", gap, n, rows, z0, z1, iron_)
    if k in man.__dict__.setdefault("memo", {}):
        return man.memo[k]
    X, Q = man.skin
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z = np.linspace(z0, z1, rows)
    e = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    R = np.zeros((rows, n))
    for i, h in enumerate(z):
        o = AXIS(np.full(n, h))
        d = craft.rays(X, Q, o, e)[2]
        R[i] = np.clip(d, 4.5, 8.5)
    for _ in range(iron_):
        R = R * .5 + (np.roll(R, 1, 1) + np.roll(R, -1, 1)) * .25
        R[1:-1] = R[1:-1] * .5 + (R[2:] + R[:-2]) * .25
    man.memo[k] = a, z, R + gap
    return man.memo[k]


def collar(man, coat, height=4.6, gap=.9, slit=.10, mat=None, front_drop=.6, n=420, rows=36, name="collar", open_=0.0, flare=0.0, sink=.25):
    """standing collar on a coat, angle 0 is the front. Its sheet has uvw = (cm round from the front, cm up, 0). Also returns the cut of the coat: distance per point, positive inside the collar"""
    neckbed(man, coat, gap)
    a, z, R = neckline(man, gap)
    rad = lambda t, h: _grid(a, z, R, t, h)
    t = np.linspace(slit / 7.0 + open_, 2 * np.pi - slit / 7.0 - open_, n)
    e = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    zb = np.full(n, 149.0)
    for _ in range(6):                                          # where the wall of the collar meets the coat
        P = AXIS(zb) + e * rad(t, zb)[:, None]
        q = P.copy()
        q[:, 2] = 170
        h = drop_on(coat, q)[0][:, 2]
        h = np.where(np.isnan(h), 149.0, h).clip(143, 153)
        zb = zb * .4 + h * .6
    for _ in range(6):
        zb[1:-1] = zb[1:-1] * .5 + (zb[2:] + zb[:-2]) * .25
    C = np.stack([np.cos(k * t) for k in range(4)], 1)          # the seam is one even curve from the back down to the front
    w = np.ones(n)
    for _ in range(40):
        g = np.linalg.solve(C.T @ (C * w[:, None]) + 1e-6 * np.eye(4), C.T @ (zb * w))
        w = np.where(zb > C @ g, 1.0, .15)
    zb = C @ g
    T4 = craft.tris(coat.F4)
    o = AXIS(zb + .1) + e * 40
    f, w, d = craft.rays(coat.P, T4, o, -e)
    rb = np.where(f < 0, 0, 40 - d)
    wall = rad(t, zb)
    low = np.where((rb > wall) & (rb < wall + 2.0), rb + .06, wall)                          # the collar is sewn to the coat's edge
    for _ in range(40):
        low[1:-1] = np.maximum(low[1:-1], low[1:-1] * .5 + (low[2:] + low[:-2]) * .25)
    spread = low - wall
    qs = np.linspace(-sink / height, 1, rows)
    f, b_ = zb[[0, -1]].mean() + height - front_drop, zb[n // 2] + height
    top = f + (b_ - f) * (1 - np.cos(t)) / 2                    # the upper edge lies in one plane
    G = []
    for q in qs:
        h = zb + (top - zb) * q
        G.append(AXIS(h) + e * (rad(t, h) + flare * q + spread * (1 - step(q, -.05, .75)))[:, None])
    G = np.array(G)
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G[rows // 2], axis=0), axis=1))])
    l = np.where(l > l[-1] / 2, l - l[-1], l)
    p = sew.loft(G, closed=False, mat=mat)
    p.A = dict(uvw=np.stack([np.tile(l, rows), np.repeat(qs * height, n), np.zeros(rows * n)], 1), x0=p.P.copy())
    if (p.N * np.tile(e, (rows, 1))).sum() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    k = step(np.repeat(qs, n), .1, .9) * .75
    p.W = bone(rows * n, Neck=1.0) * k[:, None] + bone(rows * n, Ribcage=1.0) * (1 - k[:, None])
    p.name = name
    d = coat.P - AXIS(coat.P[:, 2])
    r, an = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    x = np.concatenate([t - 2 * np.pi, t, t + 2 * np.pi])
    of = lambda v: np.interp(an, x, np.tile(v, 3))
    w = rad(an, np.clip(coat.P[:, 2], 143, 158)) + of(spread) * (coat.P[:, 2] < of(zb) + 1)
    cut = np.maximum(np.minimum(w - .30 - r, coat.P[:, 2] - of(zb) + .12), np.minimum(coat.P[:, 2] - of(zb) - .22, w + 2.4 - r))
    return p, np.where((coat.P[:, 2] > 140) & (coat.A["arm"] < .3), cut, -9.0)


def neckbed(man, coat, gap=.9, reach=10.0, n=180, m=26):
    """a coat is stiffened round the neck: it bridges the hollows beside the throat and over the collar bones. The coat is lifted there, in place"""
    a, z, R = neckline(man, gap)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    o = AXIS(np.array([147.0]))[0]
    r0 = _grid(a, z, R, t, np.full(n, 147.0))
    rho = np.linspace(0, reach, m)
    H = np.zeros((m, n))
    for i, q in enumerate(rho):
        X = np.stack([o[0] + np.cos(t) * (r0 + q), np.sin(t) * (r0 + q), np.full(n, 170.0)], 1)
        h = drop_on(coat, X)[0][:, 2]
        ok = ~np.isnan(h) & (h > 125)
        H[i] = np.interp(t, t[ok], h[ok], period=2 * np.pi)
    C = np.stack([np.cos(k * t) for k in range(4)], 1)
    L = np.zeros((m, n))
    for i in range(m):
        w = np.ones(n)
        for _ in range(40):
            g = np.linalg.solve(C.T @ (C * w[:, None]) + 1e-6 * np.eye(4), C.T @ (H[i] * w))
            w = np.where(H[i] > C @ g, 1.0, .08)
        L[i] = np.maximum(C @ g - H[i], 0) * step(rho[i], reach, reach * .35)
    for _ in range(12):
        L = L * .5 + (np.roll(L, 1, 1) + np.roll(L, -1, 1)) * .25
        L[1:-1] = L[1:-1] * .5 + (L[2:] + L[:-2]) * .25
    d = coat.P - o
    an, r = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi), np.hypot(d[:, 0], d[:, 1])
    q = r - np.interp(an, np.append(t, 2 * np.pi), np.append(r0, r0[0]))
    x, y = an / (2 * np.pi) * n, np.clip(q / reach, 0, 1) * (m - 1.001)
    i, j = x.astype(int) % n, y.astype(int)
    u, v = x - np.floor(x), y - j
    k = (i + 1) % n
    up = L[j, i] * (1 - u) * (1 - v) + L[j, k] * u * (1 - v) + L[j + 1, i] * (1 - u) * v + L[j + 1, k] * u * v
    up = up * step(coat.P[:, 2], 131, 143)                      # chest and back below the shoulders stay as they hang: without a hard edge, or a row of the cloth is torn long
    on = (q < reach) & (coat.P[:, 2] > 131) & (coat.A["arm"] < .6)
    coat.P = coat.P.copy()
    coat.P[on, 2] += up[on]
    coat.N = coat.normals()


def neckbase(a):
    """height at which the neck grows out of the trunk, by angle (0 = front)"""
    return 146.4 + 3.8 * (1 - np.cos(a)) / 2


def under_collar(man, X, reach=1.3, gap=.85, low=.4):
    """points of a coat that lie below the collar"""
    a, z, R = neckline(man, gap)
    d = X - AXIS(X[:, 2])
    t = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    r = np.hypot(d[:, 0], d[:, 1]) - _grid(a, z, R, t, np.clip(X[:, 2], z[0], z[-1]))
    return (r < reach) & (X[:, 2] > neckbase(t) - low)


def neckdist(man, X, gap=.85):
    """cm from the neck's surface, measured sideways; below the root of the neck the height counts too"""
    a, z, R = neckline(man, gap)
    d = X - AXIS(X[:, 2])
    t = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    r = np.hypot(d[:, 0], d[:, 1]) - _grid(a, z, R, t, np.clip(X[:, 2], z[0], z[-1]))
    return np.hypot(np.maximum(r, 0), np.maximum(neckbase(t) - X[:, 2], 0) * .8)


def at_neck(man, X, gap=.85):
    """1 where a coat should follow the neck and its root closely, 0 elsewhere"""
    a, z, R = neckline(man, gap)
    d = X - AXIS(X[:, 2])
    t = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    r = np.hypot(d[:, 0], d[:, 1]) - _grid(a, z, R, t, np.clip(X[:, 2], z[0], z[-1]))
    return step(r, 4.5, 1.5) * step(X[:, 2], neckbase(t) - 5, neckbase(t) - 1.5)


def _grid(a, z, R, t, h):
    n = len(a)
    x = (np.asarray(t) % (2 * np.pi)) / (2 * np.pi) * n
    i = x.astype(int) % n
    u = x - np.floor(x)
    y = np.clip((np.asarray(h) - z[0]) / (z[1] - z[0]), 0, len(z) - 1.001)
    j = y.astype(int)
    v = y - j
    k = (i + 1) % n
    return (R[j, i] * (1 - u) + R[j, k] * u) * (1 - v) + (R[j + 1, i] * (1 - u) + R[j + 1, k] * u) * v


def finish(p, thick=.32, lining=1.2, r=.12, base=0.0):
    q = p.layer(base, base + thick, r=r, lining=lining)
    q.name = p.name
    return q


# ------------------------------------------------------------------ belt and straps
def girdle(p, height, smooth=5.0, up=.1, tilt=0.0, step_=.5, arm=.3, wide=0.0, on=None):
    """closed curve round the waist on the outside of a coat; height: number or fn(y, x); wide: cm over which nothing may be higher than the belt; on: pieces that lie under it as well (straps)"""
    x = p.A["x0"]
    h = height if not callable(height) else height(x)
    d = np.where(p.A["arm"] < arm, x[:, 2] - h - tilt * x[:, 0], 50.0)
    c = even(iso(p, d)[0], step_)
    P = c["P"].copy()
    c = even(c, step_, smooth, count=len(P))
    ctr = c["P"].mean(0)
    N = c["P"] - ctr
    N[:, 2] = 0
    T, _, _ = sew.frames(dict(c, N=unit(N)))
    N = np.cross(T, (0, 0, 1.0))
    N = unit(np.where((N * (c["P"] - ctr)).sum(1, keepdims=True) < 0, -N, N))
    # out over the highest folds
    d = ((P - c["P"]) * N).sum(1)
    m = np.zeros(len(P))
    if wide:
        Q, E = np.linspace(-.5, .5, 7) * wide, []
        for q in Q:
            O, h_ = c["P"] + [0, 0, q], np.full(len(P), -9.0)
            for w in [p] + list(on or []):
                X = drop_on(w, O + N * 6, -N)[0]
                e = ((X - c["P"]) * N).sum(1)
                h_ = np.maximum(h_, np.where(np.isnan(e) | (e > 3.0), -9.0, e))
            E.append(np.where(h_ > -8, h_, d))
        E = np.array(E)
        m = ((E - E.mean(0)) * Q[:, None]).sum(0) / (Q ** 2).sum()      # hips widen downwards: the belt leans with them instead of standing off at its upper edge
        for _ in range(250):
            m = m * .5 + (np.roll(m, 1) + np.roll(m, -1)) * .25
        m = np.clip(m, -.45, .30)
        d = np.maximum(d, (E - m * Q[:, None]).max(0))
    d = np.maximum.reduce([np.roll(d, k) for k in range(-3, 4)])
    for _ in range(20):
        d = d * .5 + (np.roll(d, 1) + np.roll(d, -1)) * .25
    c["P"], c["N"] = c["P"] + N * (np.maximum(d, 0) + up)[:, None], unit(N - m[:, None] * [0, 0, 1.0])
    return c


def tuck(p, g, width, above=2.2):
    """presses a strap under the belt that crosses it. g: curve of the belt (its inner side), width of the belt"""
    c = g["P"].mean(0)
    f = lambda P: np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    a, r, z = f(g["P"]), np.hypot(*(g["P"][:, :2] - c[:2]).T), g["P"][:, 2]
    k = np.argsort(a)
    t = f(p.P)
    lim, h = (np.interp(t, a[k], v[k], period=2 * np.pi) for v in (r, z))
    e = p.P[:, 2] - h
    q = step(e, width / 2 + above, width / 2 + .1) * step(e, -width / 2 - .6, -width / 2)
    d = p.P[:, :2] - c[:2]
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    x = np.maximum(n - (lim - .03), 0) * q
    p.P[:, :2] -= d / n[:, None] * x[:, None]
    return p


def press(c, straps, thick=.30, coat=.16, reach=6.0, rounds=16, fade=.88):
    """cloth yields to what is buckled over it: a raw garment is pushed in under belts and straps and bulges beside them. thick: of the straps, coat: of the garment"""
    X = c.P.copy()
    N = c.N.copy()
    E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (c.F4, c.F3) if len(F)])
    n = np.maximum(np.bincount(E.ravel(), minlength=len(X)), 1)
    mean = lambda v: (np.bincount(E[:, 0], v[E[:, 1]], len(X)) + np.bincount(E[:, 1], v[E[:, 0]], len(X))) / n
    for _ in range(12):
        N = unit(.5 * N + .5 * np.stack([mean(N[:, i]) for i in range(3)], 1))
    u = np.zeros(len(X))
    for s in straps:
        h = ((drop_on(s, X + N * reach, -N)[0] - X) * N).sum(1)
        ok = ~np.isnan(h) & (h > -4)
        u[ok] = np.maximum(u[ok], np.maximum(thick + coat - .03 - h[ok], 0))
    for _ in range(rounds):
        u = np.maximum(u, mean(u) * fade)
    X = X - N * u[:, None]
    c.P = X
    c.N = c.normals()
    for s in straps:                                            # a strap moves exactly as the cloth under it
        s.W = onto(c, s.P, 6)[2].astype(np.float32)
    return c


def upright(p, c):
    """keeps the weights of a curve on something close by"""
    c["W"] = onto(p, c["P"], 6)[2]
    return c


def buckle(c, y=0.0):
    """place and direction on a belt curve nearest to the front at y"""
    P = c["P"]
    k = np.argmin((P[:, 1] - y) ** 2 + 1e3 * (P[:, 0] < P[:, 0].mean()))
    return P[k], c["N"][k], None if c.get("W") is None else c["W"][k]


def bearing(c, deg):
    """place, normal and weights on a belt curve at an angle: 0 front, 90 his left, 180 back"""
    P = c["P"]
    m = P.mean(0)
    a = np.degrees(np.arctan2(P[:, 1] - m[1], P[:, 0] - m[0]))
    k = int(np.argmin(np.abs((a - deg + 180) % 360 - 180)))
    return P[k], c["N"][k], None if c.get("W") is None else c["W"][k]


def button(r=1.05, h=.42, kind="dome", seg=36, mat=("metal", dict(kind="brass"))):
    if callable(kind):                                          # stamped with a relief: button(kind=eagle(.7))
        return disc(r, h, .07, mat, "button", seg=max(36, seg), relief=kind)
    if kind == "dome":
        q = [(0, h), (r * .35, h * .97), (r * .62, h * .84), (r * .80, h * .62), (r * .86, h * .46), (r * .90, h * .43), (r * .97, h * .40), (r, h * .28), (r * .96, h * .12), (r * .8, 0)]
    elif kind == "ball":
        q = [(r * np.sin(a), h * .5 + h * .5 * np.cos(a)) for a in np.linspace(0, np.pi * .93, 9)]
    elif kind == "flat":
        q = [(0, h * .8), (r * .5, h * .8), (r * .72, h * .8), (r * .78, h), (r * .95, h), (r, h * .7), (r * .95, .02), (r * .8, 0)]
    return lathe(q, seg, mat)


def buttons(p, yz, r=1.05, h=.42, up=.0, kind="dome", mat=("metal", dict(kind="brass")), view="front", name="buttons", front=(0, 0, 1)):
    P, N, W = spots(p, yz, view) if not isinstance(yz, tuple) else yz
    q = place(button(r, h, kind, mat=mat), P + N * up, N, front=front, W=W)
    q.name = name
    return q


def board(p, a, b, width, thick=.3, lift=.05, mat=None, name="strap", smooth=14, point=0.0, taper=1.0, n=90, k=25, crown=.0, D=(0, 0, -1)):
    """a stiff strap that lies on the cloth from a to b (points above it), seen from above. uvw = (cm along, cm across, 0). point: how far its first end is pointed"""
    a, b, D = np.asarray(a, float), np.asarray(b, float), unit(np.asarray(D, float))
    ax = unit(b - a - D * ((b - a) @ D))
    cr = np.cross(-D, ax)
    L = np.linalg.norm(b - a - D * ((b - a) @ D))
    s, w = np.meshgrid(np.linspace(0, L, n), np.linspace(-.5, .5, k), indexing="ij")
    wid = width * (1 + (taper - 1) * s / L)
    O = a + ax * (s - point * (np.abs(w) * -2 + 0) * (1 - s / L))[..., None] + cr * (w * wid)[..., None]
    X, N, W = drop_on(p, (O - D * 30).reshape(-1, 3), D)
    h = ((X - O.reshape(-1, 3)) @ -D).reshape(n, k)
    m = np.isnan(h)
    if m.any():
        for i in range(n):
            q = np.isnan(h[i])
            if q.any() and not q.all():
                h[i, q] = np.interp(np.arange(k)[q], np.arange(k)[~q], h[i, ~q])
    hi = h.copy()
    for _ in range(smooth):
        h[1:-1] = h[1:-1] * .5 + (h[2:] + h[:-2]) * .25
        h[:, 1:-1] = h[:, 1:-1] * .5 + (h[:, 2:] + h[:, :-2]) * .25
    h += max(0.0, float(np.nanpercentile(hi - h, 90))) * .8 + crown * (1 - 4 * w ** 2)
    P = O + -D * h[..., None]
    q = sew.loft(P, closed=False)
    if (q.N @ -D).mean() < 0:
        q.F4, q.N = q.F4[:, ::-1], -q.N
    bad = np.isnan(X[:, 0]) | (W.sum(1) < .5)
    if bad.any():
        g = np.nonzero(~bad)[0]
        W[bad] = W[g[((P.reshape(-1, 3)[bad][:, None] - P.reshape(-1, 3)[g][None]) ** 2).sum(2).argmin(1)]]
    W = W.reshape(n, k, -1)
    for _ in range(10):
        W[1:-1] = W[1:-1] * .5 + (W[2:] + W[:-2]) * .25
        W[:, 1:-1] = W[:, 1:-1] * .5 + (W[:, 2:] + W[:, :-2]) * .25
    q.W = W.reshape(n * k, -1)
    q.A = dict(x0=q.P.copy(), uvw=np.stack([s.ravel(), (w * wid).ravel(), 0 * s.ravel()], 1))
    q.P = q.P + q.N * lift
    q.mat, q.name = mat, name
    q.thick = thick
    return q


# ------------------------------------------------------------------ boots
def last(man, side="L", heel=2.4, toe=1.2, wide=1.0, square=2.6, high=1.0, point=0.0):
    """the wooden foot a shoe is made on. Sections from heel to toe: place along the foot 0..1, shift inwards, half width, height, how square"""
    P = man.P[np.unique(man.F)]
    sg = 1 if side == "L" else -1
    m = (P[:, 1] * sg > 0) & (P[:, 2] < 6)
    f = P[m]
    c = f[:, :2].mean(0)
    t1 = man.J[side + "Toe1"] - man.J[side + "Foot"]
    ax = unit(t1[:2])
    q = (f[:, :2] - c) @ ax
    lo, L = q.min() - .5, q.max() - q.min() + .5 + toe
    inw = np.array([ax[1], -ax[0]]) * sg                        # towards the other foot
    wmid = (((f[:, :2] - c) @ inw).max() + ((f[:, :2] - c) @ inw).min()) / 2
    T = np.array([(0.0, -.90, .35, 4.6, 2.4), (.015, -.90, 1.7, 5.4, 2.4), (.05, -.95, 2.6, 6.2, 2.4), (.12, -1.0, 3.25, 7.0, 2.4), (.22, -1.0, 3.40, 7.8, 2.4), (.34, -.90, 3.45, 8.4, 2.3), (.45, -.62, 3.75, 7.9, 2.3), (.55, -.30, 4.30, 6.7, 2.3), (.66, 0, 4.80, 5.6, 2.35),      # the heel lies straight under the ankle, 1 cm further out than the ball (measured on the bare foot)
                  (.74, .20, 4.80, 5.0, 2.4), (.82, .38, 4.50, 4.5, 2.5), (.89, .55, 3.90, 4.05, 2.5), (.945, .70, 3.10, 3.6, 2.5), (.98, .80, 2.05, 3.1, 2.4), (.996, .85, .95, 2.5, 2.3), (1.0, .85, .15, 1.9, 2.3)])
    t = np.unique(np.concatenate([np.linspace(0, 1, 60), 1 - np.linspace(0, .12, 16) ** 1.5, np.linspace(0, .1, 12) ** 1.4]))
    S = np.stack([np.interp(t, *np.array([(x[0], x[i]) for x in T]).T) for i in range(1, 5)], 1)
    for _ in range(3):
        S[1:-1] = S[1:-1] * .5 + (S[2:] + S[:-2]) * .25
    if point:                                                   # 1 = the toe runs out into a point that turns up a little
        q = step(t, .74, 1.0)
        S[:, 1] = S[:, 1] * (1 - point) + point * np.interp(t, [0, .015, .05, .12, .22, .34, .45, .55, .66, .74, .82, .89, .945, .98, 1.0], [.35, 1.7, 2.6, 3.25, 3.35, 3.3, 3.55, 4.1, 4.6, 4.45, 3.75, 2.75, 1.75, .95, .12])
        S[:, 0] = S[:, 0] * (1 - point) + point * np.interp(t, [0, .55, .74, 1.0], [0, .15, .25, .30])
        k = t > .60                                             # and it gets flat there: a point as high as a round toe would look like a knob
        S[k, 2] = S[k, 2] * (1 - point) + point * np.minimum(S[k, 2], np.interp(t[k], [.60, .74, .82, .89, .945, .98, 1.0], [6.6, 4.7, 3.7, 2.85, 2.1, 1.45, .8]))
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rows = []
    for u, (off, w, h, k) in zip(t, S):
        k = square if k is None else k
        cs, sn = np.cos(a), np.sin(a)
        X = np.sign(cs) * np.abs(cs) ** (2 / k) * w * wide
        up = np.where(sn > 0, np.abs(sn) ** (2 / 2.05), -np.abs(sn) ** (2 / 5.0))
        mid = min(1.6, h * .42)
        Z = np.where(up > 0, mid + up * (h * high - mid), mid + up * mid)
        Z = Z + heel * step(u, .42, .12) + .55 * step(u, .72, 1.0) ** 1.5 + 1.1 * point * step(u, .84, 1.0) ** 2
        o = c + ax * (lo + L * u) + inw * (wmid + off)
        rows.append(np.concatenate([o + X[:, None] * inw, Z[:, None]], 1))
    p = sew.loft(np.array(rows), closed=True, caps=(True, True))
    if ((p.P - p.P.mean(0)) * p.N).sum() < 0:
        p.F4, p.F3, p.N = p.F4[:, ::-1], p.F3[:, ::-1], -p.N
    p.sec = dict(c=c, ax=ax, inw=inw, lo=lo, L=L, wmid=wmid, t=t, S=S, wide=wide, heel=heel, point=point)
    return p


def soles(l, side, sole=.75, mat=None, welt=.40, heel_len=.27, name="soles"):
    """sole with welt and heel block under a last"""
    s = l.sec
    c, ax, inw = s["c"], s["ax"], s["inw"]
    t = np.linspace(0, 1, 90)
    off, w = np.interp(t, s["t"], s["S"][:, 0]), np.interp(t, s["t"], s["S"][:, 1]) * s["wide"]
    A = np.stack([s["lo"] + s["L"] * t, s["wmid"] + off + w], 1)
    C = np.stack([s["lo"] + s["L"] * t, s["wmid"] + off - w], 1)
    O = np.concatenate([A, C[::-1][1:-1]])
    n = 160
    l_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([O, O[:1]]), axis=0), axis=1))])
    x = np.linspace(0, l_[-1], n, endpoint=False)
    OO = np.concatenate([O, O[:1]])
    O = np.stack([np.interp(x, l_, OO[:, i]) for i in (0, 1)], 1)
    T = unit(np.roll(O, -1, 0) - np.roll(O, 1, 0))
    N = np.stack([T[:, 1], -T[:, 0]], 1)
    if (N * (O - O.mean(0))).sum() < 0:
        N = -N
    for _ in range(3):
        N = unit(N * .5 + (np.roll(N, 1, 0) + np.roll(N, -1, 0)) * .25)
    u = lambda q: (q[:, 0] - s["lo"]) / s["L"]
    under = lambda q: s["heel"] * step(u(q), .42, .12) + .55 * step(u(q), .72, 1.0) ** 1.5 + 1.1 * s["point"] * step(u(q), .84, 1.0) ** 2      # a turned-up point takes the sole with it
    W = lambda q, z: np.concatenate([c + q[:, :1] * ax + q[:, 1:] * inw, np.asarray(z)[:, None]], 1)
    wl = welt * (.35 + .65 * step(u(O), .30, .45))[:, None]     # no welt round the heel
    rows = []
    for k, z in ((-1.2, .30), (.55, .28), (.92, .22), (1, .10), (1, -.10), (.88, -.18), (.80, -.20), (.86, -.24), (.84, -sole + .10), (.70, -sole)):
        q = O + N * (wl * k if k > 0 else k)
        rows.append(W(q, under(q) + z))
    L = [sew.loft(np.array(rows), closed=True, caps=(True, True))]
    if s["heel"] > .9:
        cut = s["lo"] + s["L"] * heel_len
        q = O + N * wl * .82
        m = q[:, 0] < cut
        k = np.nonzero(m)[0]
        j = np.nonzero(np.diff(np.concatenate([k, k[:1] + n])) > 1)[0]
        k = np.roll(k, -(j[0] + 1)) if len(j) else k                                       # in one run round the back
        H = q[k]
        a0, b0 = H[0], H[-1]
        f = np.linspace(0, 1, 14)[1:-1, None]
        br = b0 * (1 - f) + a0 * f
        br[:, 0] -= .35 * np.sin(np.pi * f[:, 0])
        H = np.concatenate([H, br])
        ctr = H.mean(0)
        zt = under(H) - sole + .04
        R = []
        for g_, sc in ((0, 1.0), (.04, 1.0), (.34, .985), (.36, .975), (.38, .985), (.66, .965), (.68, .955), (.70, .965), (.96, .95), (1, .93)):
            q2 = ctr + (H - ctr) * sc
            R.append(W(q2, zt * (1 - g_) + -sole * g_))
        L.append(sew.loft(np.array(R), closed=True, caps=(False, True)))
    for p in L:
        if ((p.P - p.P.mean(0)) * p.N).sum() < 0:
            p.F4, p.F3, p.N = p.F4[:, ::-1], p.F3[:, ::-1], -p.N
        p.A = dict(x0=p.P.copy(), rim=np.zeros(len(p.P)))
    q = join(L)
    f = step(u_of(q.P, s), .62, .74)[:, None]
    q.W = bone(len(q.P), **{side + "Foot": 1}) * (1 - f) + bone(len(q.P), **{side + "Toe1": 1}) * f
    q.mat, q.name = mat, name
    # stitches on the welt
    if welt > .25:
        k = (u(O) > .36)
        o = O + N * wl * .72
        i = np.nonzero(k)[0]
        j = np.nonzero(np.diff(i) > 1)[0]
        i = np.roll(i, -(j[0] + 1)) if len(j) else i
        st = path(W(o[i], under(o[i]) + .245), (0, 0, 1.0))
        f = step(u_of(st["P"], s), .62, .74)[:, None]           # they bend with the sole
        st["W"] = bone(len(i), **{side + "Foot": 1}) * (1 - f) + bone(len(i), **{side + "Toe1": 1}) * f
        z = stitches(st, ("linen", dict(color="#8a7350", dust=.5)), .30, .16, r=.035)
        z.name = "welt stitches"
        return [q, z]
    return [q]


def u_of(P, s):
    return ((P[:, :2] - s["c"]) @ s["ax"] - s["lo"]) / s["L"]


class Sheet(tailor.Shell):
    """leather or cloth given as rings of points (rows, n, 3), closed round; fine: values per point"""

    def __init__(s, man, R, W, fine, x0=None):
        m, n = R.shape[:2]
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
        b = (j + 1) % n
        s.Q = np.stack([i * n + j, i * n + b, (i + 1) * n + b, (i + 1) * n + j], -1).reshape(-1, 4)
        s.man, s.X, s.Wf, s.net, s.shape = man, R.reshape(-1, 3).copy(), W, None, (m, n)
        s.x0 = s.X.copy() if x0 is None else x0
        d = np.gradient(R, axis=0).reshape(-1, 3)
        s.fine = dict(fine, ax=unit(d))
        nn = geo.normals(s.X, s.Q)
        c = np.repeat(R.mean(1), n, 0)
        if ((s.X - c) * nn).sum() < 0:
            s.Q = s.Q[:, ::-1]

    def piece(s, mat=None, up=1, name=""):
        X, Q, at, W = s.Y, s.Q, dict(s.fine, x0=s.x0), s.Wf
        if up:
            S = geo.Surface(Q, len(X), up)
            X, W, at, Q = S.up(X), S.up(W), {k: S.up(v) for k, v in at.items()}, S.quads
        W = np.maximum(W, 0)
        return Piece(X, Q, None, geo.normals(X, Q), at, W / np.maximum(W.sum(1, keepdims=True), 1e-9), mat, name=name)


def bridge(z, r):
    """the tightest line over the points (z, r) that has no hollow: leather between heel and calf"""
    h = []
    for i in range(len(z)):
        while len(h) > 1 and (r[h[-1]] - r[h[-2]]) * (z[i] - z[h[-2]]) <= (r[i] - r[h[-2]]) * (z[h[-1]] - z[h[-2]]):
            h.pop()
        h.append(i)
    return np.interp(z, z[h], r[h])


def footrings(man, l, side, top, under=None, n=72, instep=.47, ankle=4.7, shaft=.5, calf=.9, step_=.45, lie=.05, throat=None, tube=.0):
    """rings of leather round a last and up the leg, from the toe tip to `top`: dict(R, W, u, zone 0 foot .. 1 leg, ang)"""
    s = l.sec
    c, ax, inw, lo, L = s["c"], s["ax"], s["inw"], s["lo"], s["L"]
    A3, I3, Z3 = np.array([*ax, 0.0]), np.array([*inw, 0.0]), np.array([0, 0, 1.0])
    off = lambda u: np.interp(u, s["t"], s["S"][:, 0])
    hgt = lambda u: np.interp(u, s["t"], s["S"][:, 2])
    base = lambda u: s["heel"] * step(u, .42, .12) + .55 * step(u, .72, 1.0) ** 1.5
    at = lambda u, z: np.array([*(c + ax * (lo + L * u) + inw * (s["wmid"] + off(u))), z])
    sg = 1 if side == "L" else -1
    X, Q = man.skin
    q = X[Q]
    m = (q[..., 2].min(1) > 6.0) & (q[..., 2].max(1) < top + 12) & (q[..., 1].mean(1) * sg > 0) & (np.abs(q[..., 1]).max(1) < 32)
    S = [(l.P, np.concatenate([craft.tris(l.F4), l.F3])), (X, craft.tris(Q[m]))]
    if under is not None:
        k = under[0][under[1]][..., 1].mean(1) * sg > 0
        S.append((under[0], craft.tris(under[1][k])))
    o = np.cumsum([0] + [len(a) for a, _ in S])
    P, T = np.concatenate([a for a, _ in S]), np.concatenate([b + k for (_, b), k in zip(S, o)])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    far = 45.0

    bare = craft.tris(Q[m & (q[..., 2].max(1) < 24)]) + o[1]
    T0 = np.concatenate([S[0][1], bare])                        # the foot alone, without what hangs above it

    def cast(ctr, D, foot=True):
        ctr, l_ = np.broadcast_to(ctr, D.shape), 15.0 if foot else 22.0
        t, w, d = craft.rays(P, T0 if foot else T, ctr + D * l_, -D)
        return np.where(t < 0, np.nan, l_ - d)
    rows, zone, U, gaps, ctrs, dirs = [], [], [], [], [], []

    def add(ctr, D, z, u, gap, foot=True):
        r = cast(ctr, D, foot)
        if np.isnan(r).any():
            ok = ~np.isnan(r)
            r = np.interp(np.arange(n), np.nonzero(ok)[0], r[ok], period=n)
        rows.append(r), zone.append(z), U.append(u), gaps.append(gap), ctrs.append(ctr), dirs.append(D)
    p = at(.87, base(.87) + hgt(.87) * .45)
    for b in np.radians(np.concatenate([[3, 8, 15], np.linspace(23, 90, 13)])):
        add(p, np.cos(b) * A3 + np.sin(b) * (np.cos(a)[:, None] * I3 + np.sin(a)[:, None] * Z3), 0, 1 - .13 * b / (np.pi / 2), lie)
    for u in np.linspace(.87, instep, int((.87 - instep) * L / step_) + 1)[1:]:
        add(at(u, base(u) + hgt(u) * .45), np.cos(a)[:, None] * I3 + np.sin(a)[:, None] * Z3, 0, u, lie)
    zp = 11.6 + s["heel"] * .35
    pv = at(instep, zp)
    k = 24
    B_ = np.radians(np.linspace(0, 90, k + 1)[1:])
    M = np.cos(B_)[:, None] * Z3 + np.sin(B_)[:, None] * A3
    d1 = craft.rays(P, T0, pv + M * 12, -M)[2] - 12             # from the bend in front of the ankle to the leather and to the heel
    d2 = far - craft.rays(P, T0, pv - M * far, M)[2]
    md = (d1 + d2) / 2
    for _ in range(6):
        md[1:-1] = md[1:-1] * .5 + (md[2:] + md[:-2]) * .25
    for i, b in enumerate(B_):
        add(pv - M[i] * md[i], np.cos(a)[:, None] * I3 + np.sin(a)[:, None] * M[i], (i + 1) / k * .5, instep * (1 - (i + 1) / k), lie + (shaft - lie) * step(i / k, .15, .8))
    last = ctrs[-1]
    zs = np.arange(zp + step_, top + 1.5, step_)
    ctr = last.copy()
    D = np.cos(a)[:, None] * I3 + np.sin(a)[:, None] * A3
    f0, k0 = man.J[side + "Foot"], man.J[side + "Shin"]
    for z in zs:
        q = f0 + (k0 - f0) * np.clip((z - f0[2]) / (k0[2] - f0[2]), 0, 1.2)
        r = cast(np.array([q[0], q[1], z]), D, False)
        r = np.where(np.isnan(r), np.nanmean(r), r)
        g = np.array([q[0], q[1], z]) + D * r[:, None]
        h = (g.max(0) + g.min(0)) / 2
        ctr = ctr * .8 + np.array([h[0], h[1], 0]) * .2
        ctr[2] = z
        add(ctr.copy(), D, .5 + .5 * step(z, zp, zp + 8), 0, shaft + (calf - shaft) * step(z, 18, top), False)
    R, zone, U, gaps, C, D = np.array(rows), np.array(zone), np.array(U), np.array(gaps), np.array(ctrs), np.array(dirs)
    # leather bridges hollows: smooth outwards only
    H = R.copy()
    leg = step(zone, .12, .45)[:, None]
    for _ in range(40):
        B = (np.roll(H, 1, 1) + np.roll(H, -1, 1)) * .25 + H * .5
        B[1:-1] = B[1:-1] * .5 + (B[2:] + B[:-2]) * .25
        H = np.maximum(R, B) * .9 + B * .1
    R = R * (1 - leg) + H * leg + gaps[:, None]
    R = np.maximum(R, ankle * leg * step(zone, .3, .55)[:, None])
    if tube:                                                    # a boot's shaft stands on its own: it does not follow every hollow of the leg
        i = np.nonzero(zone >= .36)[0]
        zz = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(ctrs)[i], axis=0), axis=1))]) + np.linspace(0, .1, len(i))
        H = np.stack([bridge(zz, R[i, j]) for j in range(n)], 1)
        k = (tube * step(zone[i], .36, .60))[:, None]
        R[i] = R[i] * (1 - k) + H * k
    for _ in range(30):
        B = R.copy()
        B[1:-1] = R[1:-1] * .5 + (R[2:] + R[:-2]) * .25
        k = leg * step(zone, 1.0, .7)[:, None] + .1 * leg
        R = R * (1 - k) + B * k
    blunt = 1 - .9 * s["point"]
    for i in range(12):                                          # round toe: near the tip every direction is equally far
        for _ in range(int(28 * blunt * (1 - i / 12) ** 1.5) + 1):
            R[i] = R[i] * .5 + (np.roll(R[i], 1) + np.roll(R[i], -1)) * .25
    for i in np.nonzero(zone < .05)[0]:                          # no star of little pleats at the tip: only broad shapes round every ring
        q = np.fft.rfft(R[i])
        q[int(np.interp(i, [0, 3, 8, 16, 26], [1, 2, 4, 8, 12])) + 1:] = 0
        R[i] = np.fft.irfft(q, n)
    X = C[:, None] + D * R[..., None]
    q = X[:22].copy()
    for _ in range(int(round(14 * blunt)) + 1):
        m = q.copy()
        m[1:-1] = (np.roll(q, 1, 1)[1:-1] + np.roll(q, -1, 1)[1:-1] + q[2:] + q[:-2]) * .25
        m[0] = q[1].mean(0) + (m[1] - q[1].mean(0)) * .30
        k = np.linspace(1, 0, len(q))[:, None, None] ** .7
        q = q * (1 - k) + m * k
    X[:22] = q
    f = X.reshape(-1, 3)
    W = onto(Piece(man.P, man.F, None, None, {}, man.W), f, 30)[2]
    t = step(np.repeat(U, n), .62, .74)[:, None]
    foot = bone(len(f), **{side + "Foot": 1}) * (1 - t) + bone(len(f), **{side + "Toe1": 1}) * t
    z = step(np.repeat(zone, n), .10, .45)[:, None]
    keep = [tailor.B[side + x] for x in ("Leg", "Shin", "Foot", "Toe1")]
    w = np.zeros_like(W)
    w[:, keep] = W[:, keep]
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    W = foot * (1 - z) + w * z
    return dict(R=X, W=W, u=np.repeat(U, n), zone=np.repeat(zone, n), ang=np.tile(a, len(R)), ring=np.repeat(np.arange(len(R)), n), last=l, n=n)


def closed_toe(p, tip, reach=1.2):
    """closes the small hole at the tip of a sock (or the open top of a boot)"""
    R = p.rim()
    c = p.P[R].mean(1)
    m = np.linalg.norm(c - tip, axis=1) < reach
    R = R[m]
    if not len(R):
        return p
    k = len(p.P)
    q = p.copy()
    i = np.unique(R)
    q.P = np.concatenate([p.P, p.P[i].mean(0, keepdims=True)])
    q.N = np.concatenate([p.N, unit(p.N[i].mean(0, keepdims=True))])
    q.W = np.concatenate([p.W, p.W[i].mean(0, keepdims=True)])
    q.A = {a: np.concatenate([b, b[i].mean(0, keepdims=True)]) for a, b in p.A.items()}
    q.F3 = np.concatenate([p.F3, np.stack([R[:, 1], R[:, 0], np.full(len(R), k)], 1)])
    return q


def solid(L, low=14.0):
    """the shafts of finished boots, closed on top: what breeches fall over. (points, triangles)"""
    X, T, k = [], [], 0
    for q in L:
        if q.name == "boots":
            u = q.body
            r = u.rim()
            r = r[u.P[r][..., 2].mean(1) > low + 8]
            u = closed_toe(u, u.P[np.unique(r)].mean(0), 14.0)
            t = np.concatenate([craft.tris(u.F4), u.F3])
            t = t[u.P[t][..., 2].min(1) > low]
            X.append(u.P), T.append(t + k)
            k += len(u.P)
    return np.concatenate(X), np.concatenate(T)


def ankle_folds(X, q0, front, side, seed, mid=2.6, up=5.6, down=3.4, every=2.7):
    """height (about -.6 .. .5) of the creases round the ankle of a high boot: round ridges, sharp valleys, deepest over the bend in front; they wander, meet and run out. q0: cm along the front of the boot, 0 at the bend, upwards positive"""
    n1, n2, n3 = noise(X, 8.0, seed), noise(X, 3.6, seed + 1), noise(X, 6.5, seed + 2)
    q = q0 + 1.5 * n1 + .45 * n2 + .8 * side + .9 * front
    h = np.abs(np.sin(np.pi * q / every)) ** .62 - .55
    e = q0 - mid
    a = np.exp(-(e / np.where(e > 0, up, down)) ** 2) * np.clip(.60 + .32 * front + 1.0 * n3, .05, 1.3)
    return h * a * np.clip(step(X[:, 2], 7.5, 11.5) + step(front, .1, .7), 0, 1)         # the counter round the heel is stiff


def bent_over(R, front, q0, zone, low=-6.0, high=5.5, full=.95):
    """rings of leather (rows, n, 3): between the instep and the shaft every line that runs along the boot becomes one soft curve, as thick leather bends; behind, over the heel, nothing changes. low, high: cm along the front, from the bend"""
    m, n = R.shape[:2]
    q = q0.reshape(m, n)[:, 0]
    a, b = int(np.argmin(np.abs(q - low))), int(np.argmin(np.abs(q - high)))
    A, B_ = R[a], R[b]
    t0, t1 = unit(R[a] - R[a - 3]), unit(R[b + 4] - R[b])
    l = np.linalg.norm(B_ - A, axis=1, keepdims=True)
    s = np.linspace(0, 1, b - a + 1)[:, None, None]
    H = (2 * s ** 3 - 3 * s ** 2 + 1) * A + (s ** 3 - 2 * s ** 2 + s) * t0 * l * full + (3 * s ** 2 - 2 * s ** 3) * B_ + (s ** 3 - s ** 2) * t1 * l * full
    w = step(front.reshape(m, n)[a:b + 1], -.30, .35)[..., None]
    X = R.copy()
    X[a:b + 1] = R[a:b + 1] * (1 - w) + H * w
    for _ in range(12):                                         # the two halves meet without an edge
        Y = X.copy()
        Y[1:-1] = X[1:-1] * .5 + (X[2:] + X[:-2]) * .25
        Y = .5 * Y + .25 * (np.roll(Y, 1, 1) + np.roll(Y, -1, 1))
        k = (step(q, low - 1, low + 1.5) * step(q, high + 3, high))[:, None, None] * step(front.reshape(m, n), -.80, -.15)[..., None]
        X = X * (1 - k) + Y * k
    return X


def boots(man, top=42.0, heel=2.4, sole=.75, toe=1.2, wide=1.0, square=2.6, shaft=.55, calf=1.0, ankle=4.8, mat=("leather", dict(color="#15120f", polish=.75, dust=.35)), sole_mat=("leather", dict(color="#2a1f16", polish=.2, dust=.6, wear=.6)),
          crease=1.0, slack=.03, stiff=3800, cutline=None, under=None, name="boots", say=True, high=1.0, thick=.2, strap=True, point=0.0, tube=.75, welt=.40, bent=1.0, soft=0.0):
    """leather boots on a last: the upper falls and creases like cloth, but stiff. The ground lies at -sole.
    soft: high boots of thick leather do not fall, they keep their tube; instead the ankle gets the creases that walking has pressed into them, `soft` cm deep"""
    L = []
    for sd in "LR":
        l = last(man, sd, heel, toe, wide, square, high, point)
        k = footrings(man, l, sd, top, under, shaft=shaft, calf=calf, ankle=ankle, tube=tube)
        if soft:
            R = k["R"]
            f = R[:, int(np.argmax(np.sin(k["ang"][:R.shape[1]])))]
            q0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))])
            zn = k["zone"].reshape(R.shape[:2])[:, 0]
            q0 = np.repeat(q0 - q0[np.argmin(np.abs(zn - .42) + 9 * (zn == 0))], R.shape[1])
            k["R"] = bent_over(R, np.sin(k["ang"]), q0, k["zone"])
        s = Sheet(man, k["R"], k["W"], dict(u=k["u"], zone=k["zone"], ca=np.cos(k["ang"]), sa=np.sin(k["ang"]), arm=np.zeros(len(k["u"]))))
        X, z, zone, front = s.X, s.X[:, 2], k["zone"], np.sin(k["ang"])
        F = craft.Dist(l.P, np.concatenate([craft.tris(l.F4), l.F3]), h=.35, band=4.0, box=(X.min(0) - 3, X.max(0) + 3))
        q = man.skin[0][man.skin[1]]
        m = (q[..., 2].min(1) > 7.0) & (q[..., 2].max(1) < top + 8) & (np.abs(q[..., 1].mean(1) - X[:, 1].mean()) < 14)
        F = F.join(man.skin[0], man.skin[1][m])
        if under is not None:
            kk = np.abs(under[0][under[1]][..., 1].mean(1) - X[:, 1].mean()) < 14
            F = F.join(under[0], under[1][kk])
        n5, n3 = noise(X, 5, 21 + (sd == "R")), noise(X, 2.6, 31 + (sd == "R"))
        long = crease * (.055 * bump(zone, .42, .16) * step(front, -.35, .5) + .05 * bump(z, 15, 3.0) * step(front, .3, -.5) + .03 * bump(z, 20, 4)) * (1 + .6 * n5) + slack * step(z, 16, 24) * (1 + .8 * n5)
        wd = crease * .02 * step(z, 12, 20)
        fixed = (zone < .10) | (z < 5.0) | (z > top + .3)
        if soft:
            s.Y = X + geo.normals(X, s.Q) * (soft * ankle_folds(X, q0, front, np.cos(k["ang"]), 41 + (sd == "R")))[:, None]
        else:
            s.drop(field=F, gap=np.where(zone < .1, .0, .12), long=long, wide=wd, bend=stiff * (1 + 1.5 * step(z, 26, 36)), weight=1400, g=.25, mu=.65, fixed=fixed, steps=1100, ramp=600, say=say, seed=3)
        kk = step(zone, .20, .08)[:, None]                       # over the foot the leather keeps the shape of the last exactly
        s.Y = s.Y * (1 - kk) + s.X * kk
        p = s.piece(name=name)
        p.mat = mat
        if bent:                                                # the creases across the ball of the foot, where every step bends the leather
            u, over, side_ = p.A["u"], np.clip(p.A["sa"], 0, 1), p.A["ca"]
            rng = np.random.default_rng(17 + (sd == "R"))
            h = np.zeros(len(u))
            for u0, dep in ((.655, .050), (.683, .095), (.712, .075), (.738, .040)):
                w0 = u0 + rng.uniform(-.006, .006) + .010 * side_ * rng.uniform(-1, 1) - .045 * (1 - over) ** 2 + .008 * noise(p.P, 2.2, int(rng.integers(99)))
                d_ = (u - w0) * l.sec["L"]
                h += dep * (.45 * np.exp(-((np.abs(d_) - .42) / .26) ** 2) - np.exp(-(d_ / .17) ** 2)) * step(over, .15, .75) * (p.A["zone"] < .05)
            p.P = p.P + p.N * (bent * h)[:, None]
            p.N = p.normals()
        tip = k["R"][0].mean(0)
        u = closed_toe(p.cut(p.P[:, 2] - (top if cutline is None else cutline(p.P))), tip)
        q = u.layer(-.10, thick * .5, r=.09, lining=2.5)
        q.name, q.mat = name, mat
        L.append(q)
        q.body = u
        L += soles(l, sd, sole, sole_mat, welt=welt)
        if strap:                                               # strap over the seam at the back
            q0 = np.arctan2(u.A["ca"], -u.A["sa"])                                          # 0 at the back
            d = np.where(np.abs(q0) < 1.2, q0 * 5.2, 9.0)
            dd = np.maximum(np.abs(d) - .75, 6.2 - u.P[:, 2])
            L.append(panel(u, dd, .08, .20, mat, name="back strap", r=.05))
            for e in (-.5, .5):
                c = [x for x in iso(u, np.where(np.abs(d) < 3, d - e, 9.0)) if sew.length(x)[-1] > 8]
                for x in c[:1]:
                    x = even(x, .3, .8)
                    zz = x["P"][:, 2] > 6.6
                    x = path(x["P"][zz] + x["N"][zz] * .20, x["N"][zz], W=x["W"][zz])
                    L.append(stitches(x, ("linen", dict(color="#4a3a28")), .24, .12, r=.022)); L[-1].name = "boot stitches"
    return L


# ------------------------------------------------------------------ belts, seams, cords, decorations
def belt(c, height, width=4.4, thick=.32, mat=("leather", dict(color="#5b3418", polish=.45, wear=.35)), up=.10, tilt=0.0, stitch="#b79a6a", name="belt", arm=.3, sag=0.0, on=None):
    """leather belt over a coat: (its parts, the curve it follows)"""
    g = girdle(c, height, up=up, tilt=tilt, wide=width, arm=arm, on=on)
    if sag:                                                     # hangs lower in front
        k = step(g["P"][:, 0], -4, 12)
        g["P"][:, 2] -= sag * k
    upright(c, g)
    if "W" in g:                                                # a belt gives way evenly, whatever lies under it
        for _ in range(200):
            g["W"] = .5 * g["W"] + .25 * (np.roll(g["W"], 1, 0) + np.roll(g["W"], -1, 0))
    b = strip(g, width, thick, mat, r=.10, step=.35)
    b.name = name
    L = [b]
    if stitch:
        T, N, S = sew.frames(g)
        for off in (-width / 2 + .35, width / 2 - .35):
            L.append(stitches(dict(g, P=g["P"] + S * off + N * thick), ("linen", dict(color=stitch)), .30, .16))
            L[-1].name = name + " stitches"
    return L, g


def seams(c, back=((146, 16.5), (138, 14.2), (128, 8.8), (118, 5.6), (111, 4.6), (100, 5.4), (70, 7.2)), hole=((152, 20.2), (146.5, 19.5), (141, 17.8), (136.5, 16.7), (133, 16.9), (130.5, 18.4), (129, 20.5)), front=None):
    """seams of a coat as signed distances for fabric.wool(seams=[...]): armholes, middle of the back, two curved side pieces. Returns the names"""
    x = c.A["x0"]
    y, z = np.abs(x[:, 1]), x[:, 2]
    h = np.array(sorted(hole))                                  # the armhole: down in front of the shoulder, then round under the arm
    far = np.full(len(x), 9.0)
    zz = np.linspace(h[0, 0], h[-1, 0], 200)
    yy = np.interp(zz, h[:, 0], h[:, 1])
    for _ in range(300):
        yy[1:-1] = .5 * yy[1:-1] + .25 * (yy[2:] + yy[:-2])
    c.A["d_hole"] = np.where((z > h[0, 0]) & (y < 30), (y - np.interp(z, zz, yy)) / np.hypot(1, np.interp(z, zz, np.gradient(yy, zz))), far)
    bk = (x[:, 0] < -1.0) & (c.A["arm"] < .7)
    end = lambda on, d: np.where(on, d, np.where(d < 0, -9.0, 9.0))     # where a seam ends its distance must not change sign, or a false seam appears across it
    c.A["d_spine"] = end(bk & (y < 5), x[:, 1])
    B_ = np.array(sorted(back))
    f = np.interp(z, B_[:, 0], B_[:, 1])
    c.A["d_side"] = end((x[:, 0] < -.5) & (c.A["arm"] < .6) & (z < back[0][0]) & ((c.A["d_hole"] < .1) | (z < h[0, 0])), y - f)
    out = ["d_hole", "d_spine", "d_side"]
    if front is not None:                                       # the edge where the coat closes, below the belt
        c.A["d_front"] = end((x[:, 0] > 3) & (z < front[1]) & (y < 6), x[:, 1] - front[0])
        out.append("d_front")
    return out


def hang(c, A, B_, sag, r=.16, n=60, mat=("lace", dict(kind="silver")), out=.25, twist=True, name="cord", far=.0):
    """a cord that hangs between two places (points on the cloth) and lies on what is below it. sag: cm"""
    A, B_ = np.asarray(A, float), np.asarray(B_, float)
    t = np.linspace(0, 1, n)[:, None]
    P = A * (1 - t) + B_ * t - np.array([0, 0, 1.0]) * sag * (1 - (2 * t - 1) ** 2) ** .8
    for _ in range(30):
        X, N, W, d = onto(c, P, 30.0)
        h = ((P - X) * N).sum(1)
        P = P + N * (np.maximum(out + r - h, 0) - np.maximum(h - out - r - far, 0) * .5)[:, None]
        P[1:-1] = P[1:-1] * .6 + (P[2:] + P[:-2]) * .2
    X, N, W, d = onto(c, P, 30.0)
    p = tube(path(P, N, W=W), r, mat)
    if twist:                                                   # two strands wound round each other
        T, Nn, S = sew.frames(path(P, N, W=W))
        s = sew.length(path(P, N, W=W))
        L = []
        for ph in (0, np.pi):
            q = s / r * .62 + ph
            L.append(tube(path(P + (Nn * np.cos(q)[:, None] + S * np.sin(q)[:, None]) * r * .55, N, W=W), r * .62, mat))
        p = join(L)
        p.mat = mat
    p.name = name
    return p


def star(points=8, r=2.6, inner=1.1, thick=.35, core=1.0, kind="silver", mid="#c23a2c", rays=5):
    """order star: rays of cut metal round a small round shield, facing +Z"""
    n = points * rays * 2
    a = np.arange(n) * 2 * np.pi / n
    k = np.abs(((a * points / (2 * np.pi)) % 1) - .5) * 2       # 1 at the tips .. 0 between
    R = inner + (r - inner) * k ** 1.2
    z1 = np.where(np.arange(n) % 2 == 0, 1.0, .45)
    ring = lambda q, z: np.stack([np.cos(a) * R * q, np.sin(a) * R * q, z], 1)
    c0 = np.stack([np.cos(a) * core, np.sin(a) * core, np.full(n, thick * 1.0)], 1)
    rows = [ring(1.0, 0 * a - .05), ring(1.0, .04 + .06 * z1), c0 * .5 + ring(1, .10 + thick * .7 * z1) * .5, c0]
    p = sew.loft(np.array(rows), closed=True)
    if p.N[:, 2].mean() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    p.mat, p.name = ("metal", dict(kind=kind, tarnish=.15)), "star"
    d = lathe([(0, thick + .28), (core * .55, thick + .26), (core * .86, thick + .18), (core * .9, thick + .05)], 28)
    d.mat = ("wool", dict(color=mid, coarse=0, fuzz=.0))
    e = lathe([(core * .84, thick + .16), (core * .92, thick + .26), (core * 1.05, thick + .22), (core * 1.1, thick - .1)], 28)
    e.mat = ("metal", dict(kind="gold"))
    return [p, d, e]


def medal(ribbon=("#2b4a86",), r=1.45, w=2.4, h=3.4, kind="gold"):
    """round medal on a folded ribbon, facing +Z, its upper edge at y = 0 (x across, y up)"""
    y = np.linspace(0, -h, 12)
    x = np.linspace(-w / 2, w / 2, 9)
    f = np.clip((-y - h * .55) / (h * .45), 0, 1)
    P = np.array([[(u * (1 - .72 * k), v, .10 + .05 * np.cos(u * 2.4) + .10 * k) for u in x] for v, k in zip(y, f)])
    q = sew.loft(P, closed=False)
    if q.N[:, 2].mean() < 0:
        q.F4, q.N = q.F4[:, ::-1], -q.N
    q = q.layer(0, .09, r=.03)
    q.mat, q.name = ("linen", dict(color=ribbon[0], weave=.05, slub=.1)), "ribbon"
    a = np.linspace(0, 2 * np.pi, 20)
    ring = tube(path(np.stack([.32 * np.cos(a), -h - .22 + .32 * np.sin(a), 0 * a + .22], 1), np.stack([np.cos(a), np.sin(a), 0 * a], 1)), .055, ("metal", dict(kind=kind)))
    d = lathe([(0, .30), (r * .35, .33), (r * .55, .24), (r * .78, .24), (r * .86, .32), (r * .96, .32), (r, .22), (r * .97, .08)], 40)
    d.P = d.P + [0, -h - .4 - r, .05]
    d.mat, d.name = ("metal", dict(kind=kind)), "medal"
    return [q, ring, d]


def pin(parts, c, yz, lift=.2, view="front", fall=True, n=41):
    """decorations (facing +Z, y up, their pin at the origin) on the cloth at a place of the front view. They hang straight down in front of whatever bulges below the pin; fall=False: they follow the cloth"""
    P, N, W = [q[0] for q in spots(c, [yz], view)]
    f = unit(N * (1, 1, 0))
    t = np.array([-f[1], f[0], 0])                              # towards his left
    A = np.concatenate([p.P for p in parts])
    ys = np.linspace(A[:, 1].max() + .1, A[:, 1].min() - .1, n)
    xs = np.linspace(A[:, 0].min(), A[:, 0].max(), 7)
    O = P + t * xs[:, None, None] + np.array([0, 0, 1.0]) * ys[None, :, None] + f * 25.0
    X = drop_on(c, O.reshape(-1, 3), -f)[0]
    h = ((X - P) @ f).reshape(len(xs), n)
    h = np.where(np.isnan(h) | (h < -6), -6.0, h).max(0)
    if fall:
        h = np.maximum.accumulate(np.where(ys > 0, np.minimum(h, 0), h))
    for _ in range(4):
        h[1:-1] = np.maximum(h[1:-1], (h[2:] + h[:-2]) / 2) if fall else h[1:-1] * .5 + (h[2:] + h[:-2]) * .25
    out = []
    for p in parts:
        q = p.copy()
        d = np.interp(-p.P[:, 1], -ys, h)
        q.P = P + t * p.P[:, 0:1] + np.array([0, 0, 1.0]) * p.P[:, 1:2] + f * (p.P[:, 2:3] + d[:, None] + lift)
        q.N = q.normals()
        if (q.N * (t * p.N[:, 0:1] + np.array([0, 0, 1.0]) * p.N[:, 1:2] + f * p.N[:, 2:3])).sum() < 0:
            q.N = -q.N
        q.W = np.tile(W, (len(q.P), 1)).astype(np.float32)
        out.append(q)
    return out


def tassel(l=4.5, r=.6, mat=("linen", dict(color="#d8d4c8")), n=16):
    """hangs down (-y) from the origin, facing +Z: a bound head and a skirt of cords"""
    a = lathe([(0, .5), (r * .35, .45), (r * .72, .1), (r * .8, -.5), (r * .5, -.9), (r * .62, -1.05), (r * .55, -1.25)], 16)
    a.P, a.N = a.P[:, [0, 2, 1]] * (1, 1, -1), a.N[:, [0, 2, 1]] * (1, 1, -1)
    a.mat, a.name = mat, "tassel"
    L = [a]
    rng = np.random.default_rng(3)
    for i in range(n):
        q = 2 * np.pi * i / n + rng.uniform(-.1, .1)
        t = np.linspace(0, 1, 9)[:, None]
        d = np.array([np.cos(q), 0, np.sin(q)])
        L.append(tube(path(d * (r * (.45 + .45 * t ** .7)) + np.array([0, -1.1, 0]) - np.array([0, l - 1.2, 0]) * t * rng.uniform(.94, 1.0), np.tile(d, (9, 1))), r * .17, mat))
    p = join(L)
    p.mat, p.name = mat, "tassel"
    return p


def box(w, h, d, r=.35, n=7, mat=None, name="box"):
    """rounded box: x across, y up, z from 0 to d"""
    a = np.linspace(-1, 1, 2 * n + 1)
    g = lambda s: np.sign(a) * (s - r + r * np.sin(np.clip((np.abs(a) * s - (s - r)) / r, 0, 1) * np.pi / 2)) * (np.abs(a) * s > s - r) + a * s * (np.abs(a) * s <= s - r)
    X, Y, Z = np.linspace(-w / 2, w / 2, 15), np.linspace(-h / 2, h / 2, 13), np.linspace(0, d, 7)
    P, F, k = [], [], 0
    for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        u, v = [(Y, Z), (Z, X), (X, Y)][ax]
        U, V = np.meshgrid(u, v, indexing="ij")
        W = np.full(U.shape, [(w / 2, -w / 2), (h / 2, -h / 2), (d, 0)][ax][0 if sg > 0 else 1])
        q = np.stack([W, U, V] if ax == 0 else [V, W, U] if ax == 1 else [U, V, W], -1)
        i, j = np.meshgrid(np.arange(len(u) - 1), np.arange(len(v) - 1), indexing="ij")
        f = np.stack([i * len(v) + j, (i + 1) * len(v) + j, (i + 1) * len(v) + j + 1, i * len(v) + j + 1], -1).reshape(-1, 4)
        P.append(q.reshape(-1, 3)), F.append((f if sg > 0 else f[:, ::-1]) + k)
        k += U.size
    P, F = np.concatenate(P), np.concatenate(F)
    c = np.array([0, 0, d / 2])
    lim = np.array([w / 2, h / 2, d / 2]) - r
    q = P - c
    m = np.clip(q, -lim, lim)
    e = q - m
    P = c + m + unit(e + 1e-9) * np.minimum(np.linalg.norm(e, axis=1), r)[:, None]
    p = Piece(P, F, None, None, {}, None, mat, name=name)
    p.N = unit(e + 1e-9)
    return p


def pouch(P, N, W, w=10.0, h=7.5, d=3.4, mat=("leather", dict(color="#5a3118", polish=.45, wear=.35)), metal="brass", flap=.62, flat=False):
    """cartridge pouch on a belt: box, lid with a stitched edge, strap and stud"""
    b = box(w, h, d, .45, mat=mat, name="pouch")
    lid = box(w + .35, h * flap, d + .28, .5, mat=mat, name="pouch lid")
    lid.P = lid.P + [0, h * (1 - flap) / 2 + .16, -.06]
    y0 = h / 2 - h * flap + .16
    f = path(np.array([(-w / 2 + .1, h / 2 - .4, d + .235), (-w / 2 + .1, y0 + .45, d + .235), (-w / 2 + .6, y0 + .28, d + .235), (w / 2 - .6, y0 + .28, d + .235), (w / 2 - .1, y0 + .45, d + .235), (w / 2 - .1, h / 2 - .4, d + .235)]), np.tile([0, 0, 1.0], (6, 1)))
    st = stitches(even(f, .2), ("linen", dict(color="#b79a6a")), .26, .14, r=.025)
    tab = box(1.7, h * .42, .24, .11, mat=mat, name="pouch strap")
    tab.P = tab.P + [0, y0 - .1, d + .22]
    stud = lathe([(0, d + .85), (.24, d + .80), (.32, d + .64), (.20, d + .5), (.20, d + .3)], 14)
    stud.mat, stud.P = ("metal", dict(kind=metal)), stud.P + [0, y0 - h * .16, 0]
    if flat:
        return [b, lid, st, tab, stud]
    return [upon([q], P, N, W, (0, -.6))[0] for q in (b, lid, st, tab, stud)]


def upon(parts, P, N, W, shift=(0, 0), lift=0.0, flat=1.0):
    """stands parts (facing +Z, y up) upright on a place: P point, N normal, W weights"""
    N = unit(np.asarray(N, float) * (1, 1, 1 - flat + 1e-9))
    U = np.array([0, 0, 1.0])
    M = np.stack([np.cross(U, N), U, N], 1)
    out = []
    for p in parts:
        q = p.copy()
        q.P = (p.P + [shift[0], shift[1], lift]) @ M.T + P
        q.N = p.N @ M.T
        q.W = np.tile(W, (len(q.P), 1)).astype(np.float32)
        out.append(q)
    return out


def slanted(X, a, b, turn=0.0):
    """distance to the slanting plane in which a crossbelt lies; a, b = (y, z) of its ends in the front view"""
    u = unit(np.asarray(b, float) - np.asarray(a, float))
    return (X[:, 1] - a[0]) * -u[1] + (X[:, 2] - a[1]) * u[0] + turn * (X[:, 0] - 2.0)


def sash(p, a, b, width=5.6, smooth=4.0, up=.08, arm=.45, turn=0.0):
    """closed curve over one shoulder and round the opposite hip; a, b = (y, z) of both ends in the front view. The strap lies on the cloth like a taut belt"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = unit(b - a)
    n = np.array([-u[1], u[0]])
    x = p.P
    d = (x[:, 1] - a[0]) * n[0] + (x[:, 2] - a[1]) * n[1] + turn * (x[:, 0] - 2.0)
    d = np.where(p.A["arm"] < arm, d, 50.0)
    C = [c for c in iso(p, d) if c["closed"]] or iso(p, d)
    c = even(C[0], .5)
    P = c["P"].copy()
    c = even(c, .5, smooth, count=len(P))
    T, _, _ = sew.frames(c)
    N = c["N"].copy()
    for _ in range(40):
        N = N * .5 + (np.roll(N, 1, 0) + np.roll(N, -1, 0)) * .25
    N = unit(N - T * (N * T).sum(1, keepdims=True))
    S = np.cross(T, N)
    h = ((P - c["P"]) * N).sum(1)
    for q in np.linspace(-.5, .5, 7) * width:
        X = drop_on(p, c["P"] + S * q + N * 7, -N)[0]
        e = ((X - c["P"]) * N).sum(1)
        h = np.maximum(h, np.where(np.isnan(e) | (e > 3.5), h, e))
    h = np.maximum.reduce([np.roll(h, k) for k in range(-3, 4)])
    for _ in range(25):
        h = h * .5 + (np.roll(h, 1) + np.roll(h, -1)) * .25
    c["P"], c["N"] = c["P"] + N * (h + up)[:, None], N
    return c


def along(c, yz, view="front"):
    """the place of a curve that is nearest to (y, z) in the front or back view: index"""
    P = c["P"]
    m = P[:, 0] > 2 if view == "front" else P[:, 0] < 2 if view == "back" else np.ones(len(P), bool)
    d = (P[:, 1] - yz[0]) ** 2 + (P[:, 2] - yz[1]) ** 2 + 1e6 * ~m
    return int(np.argmin(d))


def on_curve(parts, c, i, lift=.3, turn=0.0):
    """parts (facing +Z, y up) on a strap: they follow its direction. turn: degrees round the normal, 0 = upright"""
    P, N = c["P"][i], unit(c["N"][i])
    U = unit(np.array([0, 0, 1.0]) - N * N[2])
    M = np.stack([np.cross(U, N), U, N], 1) @ fit.about((0, 0, 1), np.radians(turn))
    out = []
    for p in parts:
        q = p.copy()
        q.P, q.N = (p.P + [0, 0, lift]) @ M.T + P, p.N @ M.T
        q.W = np.tile(c["W"][i], (len(q.P), 1)).astype(np.float32)
        out.append(q)
    return out


def disc(r, h=.35, rim=.12, mat=None, name="disc", oval=1.0, seg=48, relief=None):
    """round or oval plate with a raised rim, facing +Z. relief: fn(x, y in -1..1) -> height"""
    k = np.linspace(0, 1, 15) if relief is None else np.linspace(0, 1, max(24, min(90, int(r / .035))))
    seg = seg if relief is None else max(seg, min(300, int(2 * np.pi * r * oval / .045)))
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R, A = np.meshgrid(k, a, indexing="ij")
    X, Y = R * np.cos(A), R * np.sin(A)
    Z = h * (1 - R ** 2) * .55 + rim * step(R, .84, .90) * step(R, 1.0, .97)
    if relief is not None:
        Z = Z + relief(X, Y) * step(R, .84, .76)
    G = np.stack([X * r * oval, Y * r, Z], -1)
    S = np.stack([np.cos(a) * r * oval * .99, np.sin(a) * r * .99, np.full(seg, -.25)], -1)[None]
    p = sew.loft(np.concatenate([G, S]), closed=True)
    if p.N[:, 2].mean() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    p.mat, p.name = mat or ("metal", dict(kind="brass")), name
    return p


def strokes(S, x, y, flat=.0):
    """relief of rounded strokes (x0, y0, x1, y1, radius at both ends, height at both ends): the higher one counts. flat: share of the width that is flat on top"""
    z = np.zeros(np.shape(x))
    for x0, y0, x1, y1, r0, r1, h0, h1 in S:
        ux, uy = x1 - x0, y1 - y0
        l = ux * ux + uy * uy
        t = np.clip(((x - x0) * ux + (y - y0) * uy) / l, 0, 1) if l > 0 else 0 * x
        q = np.hypot(x - x0 - t * ux, y - y0 - t * uy) / (r0 + (r1 - r0) * t)
        q = np.clip((q - flat) / (1 - flat), 0, None)
        z = np.maximum(z, (h0 + (h1 - h0) * t) * np.sqrt(np.maximum(1 - q ** 2, 0)))
    return z


def eagle(k=1.0):
    """relief of a spread eagle with a striped shield, arrows and an olive branch, for disc()"""
    S = [(0, .20, 0, -.22, .15, .12, .95, .9), (0, .22, -.02, .42, .10, .075, .95, .95), (-.03, .45, -.05, .45, .085, .08, 1.0, 1.0), (-.10, .46, -.19, .41, .042, .012, .95, .6)]
    for s in (1, -1):
        sh, wr = np.array([.11, .20]), np.array([.41, .45])
        S.append((s * sh[0], sh[1], s * wr[0], wr[1], .075, .055, .95, .95))
        for tx, ty in ((.53, .57), (.64, .45), (.71, .31), (.74, .16), (.73, .01), (.67, -.12)):
            S.append((s * wr[0], wr[1], s * tx, ty, .045, .034, .72, .55))
        for f, tx, ty in ((.95, .60, -.21), (.78, .50, -.27), (.60, .40, -.30), (.42, .30, -.29), (.25, .22, -.23)):
            q = sh + (wr - sh) * f
            S.append((s * q[0], q[1], s * tx, ty, .048, .036, .70, .52))
        for f in np.linspace(.05, 1, 8):                         # short feathers over them
            q = sh + (wr - sh) * f
            e = q + np.array([.05 + .10 * f, -.17 + .06 * f])
            S.append((s * q[0], q[1], s * e[0], e[1], .045, .034, .90, .72))
        for x in (.08, .17):
            S.append((s * x * .4, -.2, s * x, -.64 + x * .25, .05, .05, .80, .62))
        S.append((s * .08, -.18, s * .23, -.40, .055, .030, .85, .8))
        for a in (-.05, 0, .05):                                 # talons
            S.append((s * .23, -.40, s * (.25 + a), -.47, .026, .012, .85, .7))
    S.append((0, -.2, 0, -.68, .05, .055, .85, .65))
    for a in (-.035, 0, .035):
        S.append((.10, -.455 + a, .50, -.44 + 2.2 * a, .014, .014, .55, .55))
        S.append((.50, -.44 + 2.2 * a, .55, -.438 + 2.4 * a, .030, .008, .6, .4))
    S.append((-.10, -.455, -.52, -.42, .013, .010, .5, .5))
    for i in range(6):
        x = -.18 - .06 * i
        for u in (1, -1):
            S.append((x, -.45, x - .05, -.45 + .055 * u, .020, .006, .55, .35))

    def f(x, y):
        z = strokes(S, x, y)
        w = .115 * step(y, -.27, -.10)
        on = (np.abs(x) < w) & (y < .16) & (y > -.27)
        z = np.where(on, 1.12 + np.where(y < .07, .07 * np.sign(np.cos(x * 2 * np.pi / .055)), 0), z)
        return k * .16 * z
    return f


def scales(p, a, b, width=6.2, count=7, mat=("metal", dict(kind="brass", tarnish=.25)), bell=8.6):
    """metal shoulder scales: stiff plates that overlap like roof tiles from a (neck) to b (shoulder), ending in an oval plate with a raised crescent. The whole is one even arch laid over the coat"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = 80
    t = np.linspace(0, 1, n)
    flat = unit((b - a) * (1, 1, 0))
    S = np.cross((0, 0, 1.0), flat)
    ws = np.linspace(-.5, .5, 9) * width
    H = []
    for w in ws:
        O = a + (b - a) * t[:, None] + S * w
        O[:, 2] = 178
        H.append(drop_on(p, O)[0][:, 2])
    H = np.array(H)
    ok = ~np.isnan(H).any(0)
    fit3 = lambda v, k: np.polyval(np.polyfit(t[ok], v[ok], k), t)
    top = np.nanmax(H[2:-2], 0)
    z = fit3(top, 3)
    z += np.nanpercentile((top - z)[ok], 85) + .10
    roll = fit3(np.nan_to_num((H[-1] - H[0]) / width), 1) * .8
    C = a + (b - a) * t[:, None]
    C[:, 2] = z
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    T = unit(np.gradient(C, axis=0))
    A = unit(S + np.outer(roll, (0, 0, 1.0)))
    A = unit(A - T * (A * T).sum(1, keepdims=True))
    N = np.cross(T, A)
    N = N * np.sign(N[:, 2:3])
    W = onto(p, C - N * .3, 12.0)[2]
    for _ in range(60):
        W[1:-1] = .5 * W[1:-1] + .25 * (W[2:] + W[:-2])
    L, at = s[-1], lambda V, x: np.stack([np.interp(x, s, V[:, i]) for i in range(V.shape[1])], -1)

    def lay(x, y, h, name):
        """a sheet given in cm along, across and above the arch"""
        m, k = x.shape
        q = x.ravel()
        P = at(C, q) + at(A, q) * y.reshape(-1, 1) + at(N, q) * (h.ravel() - 1.1 * (y.ravel() / width) ** 2)[:, None]
        i, j = np.meshgrid(np.arange(m - 1), np.arange(k - 1), indexing="ij")
        F = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], -1).reshape(-1, 4)
        r = sew.Piece(P, F, None, None, {}, at(W, q))
        if (r.N * at(N, q)).sum() < 0:
            r.F4, r.N = r.F4[:, ::-1], -r.N
        r = r.layer(-.13, 0.0, r=.05)
        r.mat, r.name = mat, name
        return r
    out = []
    end = L - bell * .72
    l = end / (count - .35)
    v = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 31))
    for k in range(count):
        u = np.linspace(0, 1, 15)[:, None]
        long = l * (.62 + .86 * np.sqrt(np.clip(1 - (.97 * v) ** 2, 0, 1)))[None]
        x = k * l + u * long
        y = np.broadcast_to(v * width / 2 * (1 - .02 * k / count), x.shape)
        h = .16 + .20 * (x - k * l) / (1.48 * l) + .05 * np.sin(np.pi * u) * (1 - v ** 2)
        out.append(lay(np.clip(x, 0, L), y, h, "scales"))
    # the oval plate over the shoulder, its middle raised, with a crescent round it
    g = np.radians(np.linspace(0, 360, 61))[None]
    u = np.linspace(.02, 1, 16)[:, None]
    ra, rb = bell * .5, bell * .53
    c = L - ra
    x, y = c + u * ra * np.cos(g), u * rb * np.sin(g)
    out.append(lay(np.clip(x, 0, L), y, .42 + .22 * (1 - u ** 2) + 0 * g, "scales"))
    g = np.radians(np.linspace(-118, 118, 80))
    r = .15 + .58 * np.cos(g / np.radians(118) * np.pi / 2) ** 1.4
    x, y = c + (ra * .93 - r * .6) * np.cos(g), (rb * .93 - r * .6) * np.sin(g)
    P = at(C, np.clip(x, 0, L)) + at(A, np.clip(x, 0, L)) * y[:, None] + at(N, np.clip(x, 0, L)) * (.62 - 1.1 * (y / width) ** 2)[:, None]
    q = sew.sweep(path(P, at(N, np.clip(x, 0, L)), W=at(W, np.clip(x, 0, L))), sew.ring(1.0, 16) * (1, .85), mat, scale=r)
    q.mat, q.name = mat, "crescent"
    return out + [q]


def oriented(parts, P, N, U, W, shift=(0, 0), lift=0.0):
    """places parts (facing +Z, y up): P point, N normal, U: where their y looks, W weights"""
    N = unit(np.asarray(N, float))
    U = np.asarray(U, float)
    U = unit(U - N * (U @ N))
    M = np.stack([np.cross(U, N), U, N], 1)
    out = []
    for p in parts:
        q = p.copy()
        q.P, q.N = (p.P + [shift[0], shift[1], lift]) @ M.T + P, p.N @ M.T
        q.W = np.tile(W, (len(q.P), 1)).astype(np.float32)
        out.append(q)
    return out


def frog(P, D, N, W, width=5.0, length=9.0, mat=("leather", dict(color="#14100e", polish=.6)), rivets=("metal", dict(kind="brass"))):
    """leather loop on the belt that carries a scabbard: P on the belt's outer side, D: where the scabbard points, N away from the body"""
    U = -unit(np.asarray(D, float))
    L = oriented([tablet(width, length, .34, 1.1, .0, .55, mat, "frog")], P, N, U, W, (0, -length * .34), .30)
    L += oriented([tablet(width * 1.02, 2.0, .26, .5, .0, .50, mat, "frog")], P, N, U, W, (0, -length * .62), .62)
    for x in (-.36, .36):
        for y in (-.62,):
            L += oriented([button(.32, .20, mat=rivets)], P, N, U, W, (x * width, y * length), .80)
    return L


def scabbard(P, D, N, W, length=48.0, width=2.6, thick=1.2, mat=("leather", dict(color="#14100e", polish=.7, wear=.2)), metal="brass", tip=6.0, throat=3.5, curve=0.0, taper=.35, name="scabbard"):
    """a scabbard that hangs from P in the direction D, its flat side facing N; curve: cm of bow towards the front edge"""
    D, N = unit(np.asarray(D, float)), np.asarray(N, float)
    N = unit(N - D * (N @ D))
    S = np.cross(D, N)
    t = np.linspace(0, 1, 60)
    X = P + np.outer(t * length, D) + np.outer(curve * 4 * t * (1 - t) - curve * 0, S)
    c = path(X, np.tile(N, (60, 1)), W=np.tile(W, (60, 1)))
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    O = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8 * width / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .9 * thick / 2], 1)
    f = 1 - taper * t
    b = sew.sweep(c, O, mat, scale=f)
    b.name = name
    out = [b]
    for lo, hi in ((0, throat / length), (1 - tip / length, 1.0)):
        if hi - lo <= 1e-6:
            continue
        i = (t >= lo - 1e-6) & (t <= hi + 1e-6)
        q = np.linspace(lo, hi, 12)
        X2 = np.stack([np.interp(q, t, X[:, j]) for j in range(3)], 1)
        m = sew.sweep(path(X2, np.tile(N, (12, 1)), W=np.tile(W, (12, 1))), O * 1.10, ("metal", dict(kind=metal)), scale=np.interp(q, t, f))
        m.name = name + " mount"
        out.append(m)
    return out


def overlap(c, at=-1.5, low=None, high=147.0, thick=.12, run=8.0, side=1):
    """the front edge of a buttoned coat: one side lies on the other. at: y of the edge; side: 1 his left lies on top"""
    x = c.A["x0"]
    y = (x[:, 1] - (at(x[:, 2]) if callable(at) else at)) * side                               # at: number or fn(height) for a front that crosses over
    on = (x[:, 0] > (2 if not callable(at) else -1)) & (c.A["arm"] < .5)
    h = thick * step(y, run, 0.0) * (y > 0) * on * step(x[:, 2], high, high - 1.0)
    if low is not None:
        h = h * (x[:, 2] > low)
    c.P = c.P + c.N * h[:, None]
    c.N = c.normals()
    c.A["d_front"] = np.where(on & (np.abs(y) < 5), y, 9.0)
    if isinstance(c.mat, tuple) and c.mat[0] == "wool":
        c.mat = ("wool", dict(c.mat[1], seams=list(c.mat[1].get("seams") or []) + ["d_front"]))
    return c


def edge_cord(p, d, r=.12, mat=None, smooth=.6, up=.12, name="piping", near=2.0, least=2.0):
    """piping along the line d = 0 of a piece"""
    q = p.copy()
    q.A = dict(d=np.asarray(d, float))
    q = q.cut(np.where(np.abs(q.A["d"]) < near, -1.0, 1.0))
    L = []
    for o in outline(q, q.A["d"], smooth, up=up, least=least):
        t = tube(o, r, mat)
        t.name = name
        L.append(t)
    return L


def letters(text="US", h=.62, w=.17, relief_=.16):
    """raised letters on a plate, for disc(); known: U S C A R M E X I O N"""
    from tailor import polygon
    a = np.radians(np.linspace(0, 360, 60))
    arc = lambda cx, cy, rx, ry, a0, a1: np.stack([cx + rx * np.cos(np.radians(np.linspace(a0, a1, 24))), cy + ry * np.sin(np.radians(np.linspace(a0, a1, 24)))], 1)
    F = dict(U=[np.concatenate([[(-.30, .5)], arc(0, -.2, .30, .30, 180, 360), [(.30, .5)]])], S=[np.concatenate([arc(0, .25, .28, .25, 30, 270), arc(0, -.25, .28, .25, 90, -150)])],
             C=[arc(0, 0, .32, .5, 50, 310)], A=[np.array([(-.32, -.5), (0, .5), (.32, -.5)]), np.array([(-.2, -.12), (.2, -.12)])], R=[np.array([(-.28, -.5), (-.28, .5)]), np.concatenate([[(-.28, .5)], arc(0, .24, .28, .26, 90, -90), [(-.28, -.02), (.3, -.5)]])],
             M=[np.array([(-.36, -.5), (-.36, .5), (0, -.1), (.36, .5), (.36, -.5)])], E=[np.array([(.28, .5), (-.28, .5), (-.28, -.5), (.28, -.5)]), np.array([(-.28, 0), (.2, 0)])], X=[np.array([(-.3, -.5), (.3, .5)]), np.array([(-.3, .5), (.3, -.5)])],
             I=[np.array([(0, -.5), (0, .5)])], O=[arc(0, 0, .32, .5, 0, 360)], N=[np.array([(-.3, -.5), (-.3, .5), (.3, -.5), (.3, .5)])])

    def f(x, y):
        s = np.zeros(x.shape)
        n = len(text)
        for i, t in enumerate(text):
            q = np.stack([(x * 1.0 - (i - (n - 1) / 2) * .62) / .62, y / h / 1.6], -1).reshape(-1, 2)
            for l in F.get(t, []):
                dd = polygon(q, l, closed=False).reshape(x.shape)
                s = np.maximum(s, step(dd, w, w * .45))
        return s * relief_
    return f


def free(places, curve, width, y=None):
    """places (y, z) on the front that no strap covers"""
    P = curve["P"][curve["P"][:, 0] > 0]
    return [q for q in places if np.sqrt(((P[:, 1:] - np.asarray(q, float)) ** 2).sum(1)).min() > width]


def tablet(w, h, thick=.35, corner=.6, rim=.14, crown=.25, mat=None, name="plate", hole=None, relief=None):
    """rectangular metal plate with round corners and a raised rim, facing +Z; hole: (x, y, r) of a sunk disc with a stud"""
    n, k = max(9, int(w / .12) | 1), max(9, int(h / .12) | 1)
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, n), np.linspace(-h / 2, h / 2, k), indexing="ij")
    q = np.stack([np.abs(x) - (w / 2 - corner), np.abs(y) - (h / 2 - corner)], -1)
    sd = np.hypot(np.maximum(q[..., 0], 0), np.maximum(q[..., 1], 0)) + np.minimum(q.max(-1), 0) - corner       # distance to the edge, negative inside
    out = np.maximum(sd, 0)
    s = np.maximum(1 - out / np.maximum(np.hypot(np.maximum(q[..., 0], 1e-6), np.maximum(q[..., 1], 1e-6)), 1e-6), 0)
    x = np.where((q > 0).all(-1) & (sd > 0), np.sign(x) * ((w / 2 - corner) + np.maximum(q[..., 0], 0) * s), x)
    y = np.where((q > 0).all(-1) & (sd > 0), np.sign(y) * ((h / 2 - corner) + np.maximum(q[..., 1], 0) * s), y)
    z = crown * (1 - (2 * x / w) ** 2) + rim * step(sd, -.42, -.30) * step(sd, -.02, -.12) - .06 * step(sd, -.10, 0)
    if hole:
        r = np.hypot(x - hole[0], y - hole[1])
        z = z - .12 * step(r, hole[2], hole[2] - .12) + .34 * step(r, hole[2] * .5, hole[2] * .36)
    if relief is not None:
        z = z + relief(2 * x / w, 2 * y / h) * step(sd, -.42, -.55)
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij")
    F = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], -1).reshape(-1, 4)
    p = sew.Piece(P, F)
    if p.N[:, 2].mean() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    p = p.layer(-thick, 0, r=.05)
    p.mat, p.name = mat or ("metal", dict(kind="brass")), name
    return p


def sheathed(name, P, N, D, out=1.2, label=None, bone="Pelvis", grip=8.0, share=None, **opts):
    """a sword of kit/blade.py in its scabbard at the belt: P = place where the scabbard's mouth hangs, N = away from the body, D = where the blade points; grip: cm from the middle of the grip to the mouth; share: {bone: part} instead of one bone"""
    D, N = unit(np.asarray(D, float)), np.asarray(N, float)
    N = unit(N - D * (N @ D))
    M = np.eye(4)
    M[:3, :3] = np.stack([D, N, np.cross(D, N)], 1)
    M[:3, 3] = np.asarray(P, float) + N * out - D * grip
    return dict(kind="blade", name=name, label=label or name, at=M.tolist(), bone=bone, share=share, opts=dict(scabbard=True, **opts))


def topline(P, x0, open_):
    """height of a low shoe's edge at places P. x0: where the ankle is (x); open_ = (height at the heel, at the side, cm in front of the ankle where the instep is covered again, height there)"""
    h0, h1, x1, h2 = open_
    x = P[:, 0] - x0
    low = h0 + (h1 - h0) * step(x, -5, 3)
    return np.where(x > x1 - 4, low + (h2 + 6 - low) * step(x, x1 - 2.2, x1 + .6), low)


def slippers(man, open_=(5.0, 3.4, 10.0, 6.0), toe=3.4, square=2.2, heel=.8, point=1.0, sole=.55, mat=("leather", dict(color="#7a1614", polish=.35, wear=.3, dust=.3)), rim=None, sole_mat=("leather", dict(color="#6a4a2c", polish=.15, dust=.7, wear=.6)), **k):
    """low shoes without laces -> (pieces, {side: what bare.foot needs to stay inside})"""
    at = {s: float(man.J[s + "Foot"][0]) for s in "LR"}
    line = lambda P: topline(P, np.where(P[:, 1] > 0, at["L"], at["R"]), open_)
    L = boots(man, 12.5, heel=heel, toe=toe, square=square, crease=.45, slack=.0, cutline=line, mat=mat, sole_mat=sole_mat, strap=False, name="slippers", stiff=2600, point=point, sole=sole, **k)
    out, feet = [], {}
    for q in L:
        out.append(q)
        if q.name == "slippers":
            for e in rims(q.body):
                if sew.length(e)[-1] > 12:
                    t = tube(even(e, .3, .6), .11, rim or mat)
                    t.name = "slipper edge"
                    out.append(t)
    for s in "LR":
        l = last(man, s, heel, toe, 1.0, square, 1.0, point)
        feet[s] = dict(P=l.P.astype(np.float32), F=np.concatenate([craft.tris(l.F4), l.F3]).astype(np.int32), x=at[s], line=open_)
    return out, feet


def rims(p, up=.0):
    """the open borders of a piece as closed curves"""
    E = p.rim()
    nx = {int(a): int(b) for a, b in E}
    L, seen = [], set()
    for a in list(nx):
        if a in seen:
            continue
        r = [a]
        seen.add(a)
        while nx.get(r[-1]) is not None and nx[r[-1]] not in seen:
            r.append(nx[r[-1]])
            seen.add(r[-1])
        i = np.array(r)
        if len(i) > 8:
            L.append(path(p.P[i] + p.N[i] * up, p.N[i], closed=nx.get(r[-1]) == a, W=p.W[i]))
    return L


def plait(C, N, r=1.2, pitch=4.4, taper=.62, hairs=24, thick=.085, tail=7.0, tie=("silk", dict(color="#15151a", tile=None)), mat=("tress", {}), W=None, seed=0, loose=.10, name="plait"):
    """three-strand plait as fine locks round three cores. C: its middle line from the top down, N: away from the body; tail: cm of loose hair below the tie -> list of pieces"""
    rng = np.random.default_rng(seed)
    c = even(path(np.asarray(C, float), np.asarray(N, float), W=W), .16, .6)
    P = c["P"]
    T, Nn, S = sew.frames(c)
    s = sew.length(c)
    s = s[:len(P)]
    e = s[-1] - tail                                             # where the tie sits
    k = np.clip(s / max(e, 1), 0, 1)
    R = r * (1 - (1 - taper) * k)
    ph = 2 * np.pi * np.cumsum(np.concatenate([[0], np.diff(s)]) / (pitch * (1 - .30 * k)))
    out = []
    j = s <= e + .1
    end = step(s, e, e - 1.6)                                    # the strands come together under the tie
    for q in range(3):
        f = ph + 2 * np.pi * q / 3
        M = P + S * (np.sin(f) * R * .56 * (.35 + .65 * end))[:, None] + Nn * (np.sin(2 * f) * R * .30 * end)[:, None]
        D = unit(np.gradient(M, axis=0))
        B2 = unit(np.cross(D, Nn))
        N2 = np.cross(B2, D)
        w, h = R * .46, R * .40
        core = path(M[j], N2[j], W=None if W is None else c["W"][j])
        out.append(sweep(core, sew.ring(.86, 12) * (.46, .40), mat, scale=R[j]))
        a0 = np.arange(hairs) * 2 * np.pi / hairs
        for i in range(hairs):
            a = a0[i] + .9 * s / pitch + .10 * np.sin(s * 1.7 + rng.random() * 6.3)
            g = 1 + .05 * np.sin(s * 2.1 + rng.random() * 6.3) + rng.normal() * .03
            X = M + B2 * (np.cos(a) * w * g)[:, None] + N2 * (np.sin(a) * h * g)[:, None]
            out.append(sweep(path(X[j], N2[j], W=None if W is None else c["W"][j]), sew.ring(thick * (.8 + .5 * rng.random()), 5), mat))
    # loose end
    j = s >= e - .3
    t = np.clip((s[j] - e) / tail, 0, 1)
    for i in range(hairs * 3):
        a, q = rng.random() * 6.283, np.sqrt(rng.random())
        g = R[-1] * (.40 + .45 * np.sin(np.pi * np.minimum(t * .8 + .08, 1))) * q
        n = int(np.count_nonzero(j) * (.6 + .4 * rng.random()))
        X = P[j] + S[j] * (np.cos(a) * g)[:, None] + Nn[j] * (np.sin(a) * g * .8)[:, None] + S[j] * (.10 * np.sin(t * 5 + a))[:, None]
        out.append(sweep(path(X[:n], Nn[j][:n], W=None if W is None else c["W"][j][:n]), sew.ring(thick, 5), mat, scale=np.linspace(1, .25, n)))
    i = int(np.argmin(np.abs(s - e)))
    ring_ = []
    for z in np.linspace(-.8, .8, 9):
        m = int(np.argmin(np.abs(s - e - z)))
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        X = P[m] + S[m] * (np.cos(a) * R[m] * .52)[:, None] + Nn[m] * (np.sin(a) * R[m] * .48)[:, None]
        ring_.append(tube(path(X, X - P[m], closed=True, W=None if W is None else np.repeat(c["W"][m][None], 28, 0)), .11, tie))
    a, b = sew.join(out), sew.join(ring_)
    a.name, b.name, a.mat, b.mat = name, name + " tie", mat, tie
    return [a, b]


def behind(c, z, y=0.0, out=0.0):
    """places on the back of a garment at the heights z, `out` cm off it -> places, normals"""
    z = np.asarray(z, float)
    O = np.stack([np.full(len(z), -60.0), np.full(len(z), float(y)), z], 1)
    r = drop_on(c, O, (1.0, 0, 0))
    N = unit(np.asarray(r[1], float) * (1, 1, 0) + (-.6, 0, 0))
    return r[0] + N * out, N


class Flat(tailor.Shell):
    """an open sheet of cloth given as rows of points (rows from the top, n, 3): ribbons, ends of sashes, flaps, loincloths"""

    def __init__(s, man, R, W, out):
        m, n = R.shape[:2]
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
        s.Q = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4)
        s.man, s.X, s.Wf, s.net = man, R.reshape(-1, 3).copy(), W, None
        s.x0 = s.X.copy()
        v = np.repeat(np.arange(m) / (m - 1.0), n)
        s.fine = dict(ax=unit(np.gradient(R, axis=0).reshape(-1, 3)), arm=np.zeros(m * n), sl=np.zeros((m * n, 3)), v=v, w=np.tile(np.arange(n) / (n - 1.0), m))
        if (geo.normals(s.X, s.Q) @ np.asarray(out, float)).sum() < 0:
            s.Q = s.Q[:, ::-1]

    piece = Sheet.piece


def ribbon(man, c, g, field, deg, length_, width, mat, up=.35, slant=0.0, bend=60, point=1.6, seed=0, name="ribbon", grav=.4, wave=.8, thick=.05, pinch=.55):
    """silk ribbon that hangs from a belt over everything that field knows. g: curve of the belt, deg: where (0 front, 90 his left); point: cm by which its middle is longer than its sides (negative: notched)"""
    P, N, _ = bearing(g, deg)
    D = unit(N * (1, 1, 0))
    S = np.cross((0, 0, 1.0), D)
    m, n = int(length_ / .5) + 1, max(5, int(round(width / .45)) + 1)
    v, w = np.linspace(0, 1, m)[:, None], np.linspace(-.5, .5, n)[None]
    z = P[2] + .8 - v * (length_ + .8)
    x = w * width * (pinch + (1 - pinch) * step(v, 0, .10)) + slant * v * length_
    # far enough out that nothing is touched at the start
    r = np.zeros((m, n))
    for _ in range(40):
        X = P + D * (up + r)[..., None] + S * x[..., None]
        X[..., 2] = z
        d = field.d(X.reshape(-1, 3)).reshape(m, n)
        r += np.maximum(.5 - d, 0) * .8 * (v > .02)
    r = np.maximum.accumulate(r.max(1))
    for _ in range(20):
        r[1:-1] = .5 * r[1:-1] + .25 * (r[2:] + r[:-2])
    a = noise(np.stack([v[:, 0] * length_ * .5, 0 * v[:, 0] + seed, 0 * v[:, 0]], 1), 3.0, seed)
    X = P + D * (up + r[:, None] + wave * step(v, 0, .3) * (.6 + a[:, None] + .8 * w * np.sin(v * 7 + seed)))[..., None] + S * x[..., None]
    X[..., 2] = z
    W = onto(c, np.repeat(X[:, n // 2], n, 0), 40)[2]
    s = Flat(man, X, W, D)
    s.drop(field=field, gap=.28, long=.02, wide=.0, bend=bend, weight=160, g=grav, mu=.35, fixed=s.fine["v"] < .022, steps=900, ramp=300, seed=seed + 2)
    q = s.piece(name=name, up=1)
    q.mat = mat
    e = (1 - q.A["v"]) * length_ - (point * np.abs(q.A["w"] - .5) * 2 if point > 0 else -point * (1 - np.abs(q.A["w"] - .5) * 2))
    raw = q.cut(-e)
    q = raw.layer(-thick / 2, thick / 2, r=min(.05, thick * .4))
    q.name, q.mat, q.raw = name, mat, raw
    return q
