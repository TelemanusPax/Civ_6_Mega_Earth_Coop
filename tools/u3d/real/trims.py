"""Trimmings of skin, beads, bone and hair: fringes that fall by themselves, beaded strips, necklaces, chokers, wrapped braids, tacks. All in cm.
  c = raw outer cloth of a garment (Fall.piece, before it is cut and given thickness)"""
import numpy as np
import craft, fit, geo, sew, tailor
from fit import step
from patterns import *
from patterns import _grid
from sew import sweep, frames, ring


# which way is down for arms that hold a weapon, seen from the rest pose (mean over the game's idle, fight, run and shooting animations). What hangs from a sleeve falls that way, so that it looks right in play
HANG = {"LForearm": (-.94, -.20, -.29), "LHand": (-.94, -.20, -.29), "LArm": (-.23, -.22, -.95), "RForearm": (-.79, .40, -.46), "RHand": (-.79, .40, -.46), "RArm": (-.21, .22, -.95)}


def down(W):
    """direction of gravity for points with these weights"""
    D = np.zeros((len(W), 3))
    for i, b in enumerate(fit.BONES):
        k = next((k for k in HANG if b.startswith(k)), None)
        D += W[:, i:i + 1] * np.array(HANG[k] if k else (0, 0, -1.0))
    return unit(D)


class Comb(tailor.Shell):
    """many narrow strips side by side, each two points wide: rows (rows, strips, 2, 3)"""

    def __init__(s, man, R, W, out):
        m, k = R.shape[:2]
        i, j = np.meshgrid(np.arange(m - 1), np.arange(k), indexing="ij")
        a = (i * k + j) * 2
        b = ((i + 1) * k + j) * 2
        s.Q = np.stack([a, a + 1, b + 1, b], -1).reshape(-1, 4)
        s.man, s.X, s.Wf, s.net = man, R.reshape(-1, 3).copy(), W, None
        s.x0 = s.X.copy()
        v = np.repeat(np.arange(m) / (m - 1.0), 2 * k)
        s.fine = dict(ax=unit(np.gradient(R, axis=0).reshape(-1, 3)), arm=np.zeros(m * k * 2), sl=np.zeros((m * k * 2, 3)), v=v, w=np.tile([0.0, 1.0], m * k))
        n = geo.normals(s.X, s.Q)
        o = np.tile(np.repeat(out, 2, 0), (m, 1))
        bad = ((n * o).sum(1) < 0).reshape(m, k, 2).mean((0, 2)) > .5
        flip = np.tile(bad, m - 1)
        s.Q[flip] = s.Q[flip][:, ::-1]

    piece = Sheet.piece


def fringe(man, c, field, L=20.0, every=.55, width=.34, hang=(0, 0, -1.0), uneven=.18, mat=None, seed=0, out=.12, bend=10, g=.45, name="fringe", thick=.10, gap=.14, steps=800, taper=.75, tangle=.35):
    """cut fringes along a curve (dict P, N, W): each strip falls by itself over everything the field knows. L: length, or a function of the places (k,3); hang: where "down" is,
    "pose": as the bones of its root are held in the game"""
    rng = np.random.default_rng(seed)
    q = even(c, .1)
    l = sew.length(q)
    l = l[:len(q["P"])]
    s = np.arange(every / 2, l[-1], every)
    s = s + rng.normal(size=len(s)) * every * .12
    i = np.clip(np.searchsorted(l, s), 1, len(l) - 2)
    P, N, T = q["P"][i], q["N"][i], unit(q["P"][i + 1] - q["P"][i - 1])
    k = len(s)
    if man.pose is not None:                                     # they fall in the pose in which he is seen; every strip moves as one with its root
        Wr = q["W"][i]
        P, N, T = man.pose.move(P, Wr, 1.0), man.pose.turn(N, Wr), man.pose.turn(T, Wr)
        field, hang = man.pose.field(field, 1.0), (0, 0, -1.0)
    H = down(q["W"][i]) if isinstance(hang, str) else unit(np.broadcast_to(np.asarray(hang, float), (k, 3)))
    if isinstance(hang, str):                                    # neighbours fall the same way
        for _ in range(20):
            H[1:-1] = .5 * H[1:-1] + .25 * (H[2:] + H[:-2])
        H = unit(H)
    Lk = (np.asarray(L(P), float) if callable(L) else np.full(k, float(L))) * (1 - uneven * rng.random(k))
    m = int(Lk.max() / .75) + 2
    t = np.linspace(0, 1, m)[:, None, None]
    Hn = unit(H - N * (H * N).sum(1, keepdims=True) * 0)
    side = unit(np.cross(Hn, N))                                # strips lie flat on the garment
    side = np.where(((side * T).sum(1) < 0)[:, None], -side, side)
    D = unit(N * (1, 1, .15))
    base = P[None] + N[None] * out + H[None] * (t * Lk[None, :, None]) + D[None] * (.25 * np.sqrt(np.minimum(t * Lk[None, :, None], 1.0)))
    wob = tangle * np.stack([noise(np.stack([t[:, 0, 0] * 4 + 9 * a, np.full(m, a * 3.1), np.full(m, seed)], 1), 2.0, seed) for a in range(k)], 1)
    base = base + side[None] * (wob * t[..., 0] ** .7 * 1.4)[..., None]
    r = np.zeros((m, k))
    for _ in range(40):
        X = base + D[None] * r[..., None]
        d = field.d(X.reshape(-1, 3)).reshape(m, k)
        r += np.maximum(gap + .15 - d, 0) * .8 * (t[..., 0] > .02)
    r = np.maximum.accumulate(r, 0)
    for _ in range(6):
        r[1:-1] = .5 * r[1:-1] + .25 * (r[2:] + r[:-2])
    X = base + D[None] * r[..., None]
    tw = (rng.random(k) - .5) * 1.6
    a = tw[None] * t[..., 0]
    S = side[None] * np.cos(a)[..., None] + D[None] * np.sin(a)[..., None]
    w = width * (.8 + .4 * rng.random(k))[None] * (1 - (1 - taper) * t[..., 0])
    R = np.stack([X - S * w[..., None] / 2, X + S * w[..., None] / 2], 2)
    W = np.tile(np.repeat(q["W"][i], 2, 0), (m, 1))
    f = Comb(man, R, W, D)
    f.drop(field=field, gap=gap, long=.0, wide=.0, bend=bend, weight=700, g=np.tile(np.repeat(H, 2, 0), (m, 1)) * g, mu=.35, fixed=f.fine["v"] < 1.4 / (m - 1), steps=steps, ramp=200, seed=seed + 1)
    p = f.piece(name=name, up=0).layer(-thick / 2, thick / 2, r=.02)
    p.name, p.mat = name, mat
    if man.pose is not None:
        p.P = man.pose.back(p.P, p.W)
        p.N = p.normals()
    return p


def clear(p, under, gap=.25, far=2.5, rounds=3, man=None, soft=4):
    """last check of an outer garment: wherever a finished layer below would come through, the outer one is lifted. man: checked as he stands, not in the rest pose. soft: how far the lift runs out, in rows of the net"""
    pose = man.pose if man is not None else None
    if pose is not None:
        rest, p.P, p.N = p.N, pose.move(p.P, p.W, 1.0), pose.turn(p.N, p.W)
        under = under.copy(P=pose.move(under.P, under.W, 1.0), N=pose.turn(under.N, under.W))
    X = p.P.copy()
    T = np.concatenate([p.F4[:, [i, (i + 1) % 4]] for i in range(4)])
    n = np.bincount(T[:, 0], minlength=len(X)).astype(float)
    for _ in range(rounds):
        q, N, W, d = onto(under, X, far)
        s = ((X - q) * N).sum(1)
        ok = (np.abs(d) < far) & ((N * p.N).sum(1) > .2)
        beside = np.sqrt(np.maximum(((X - q) ** 2).sum(1) - s * s, 0))           # beyond the edge of the lower layer: the lift runs out there, or its edge shows as a jagged ridge
        need = np.where(ok, np.clip(gap - s, 0, far) * paint.step(beside, 1.8, .2), 0)
        near = need > 1e-4
        for _ in range(soft):
            near[T[near[T[:, 1]], 0]] = True
        u = need
        for _ in range(8 * soft):                               # the lift runs out round about like a tent over its poles, without a step at its edge
            u = np.where(near, np.maximum(need, np.bincount(T[:, 0], u[T[:, 1]], len(X)) / np.maximum(n, 1)), 0)
        X = X + p.N * u[:, None]
    p.P = X
    if pose is not None:
        p.P, p.N = pose.back(X, p.W), rest
    else:
        p.N = geo.normals(X, p.F4)
    return p


def lie(parts, p, P, N, W, r):
    """stiff flat parts (facing +Z, y up) of radius r laid on a garment or belt with its real slope, so that no edge sinks in"""
    P, N = np.asarray(P, float), unit(np.asarray(N, float))
    k = (((p.P - P) ** 2).sum(1) < r * r) & (p.N @ N > .5)
    N = unit(p.N[k].mean(0))
    S = unit(np.cross((0, 0, 1.0), N))
    M = np.stack([S, np.cross(N, S), N], 1)
    P = P + N * float(((p.P[k] - P) @ N).max())
    out = []
    for q in parts:
        q = q.copy()
        q.P, q.N, q.W = q.P @ M.T + P, q.N @ M.T, np.tile(W, (len(q.P), 1)).astype(np.float32)
        out.append(q)
    return out


def sink(p, over, part, gap=.3, far=3.0, man=None, rounds=3):
    """the counterpart of clear: the hidden end of a lower layer is pressed in until the garment over it (raw cloth) lies free, instead of denting that one. part: 0..1 per point, where this may happen"""
    rest, X = p.N, man.pose.move(p.P, p.W, 1.0)
    N0, over = man.pose.turn(p.N, p.W), over.copy(P=man.pose.move(over.P, over.W, 1.0), N=man.pose.turn(over.N, over.W))
    T = np.concatenate([p.F4[:, [i, (i + 1) % 4]] for i in range(4)])
    n = np.bincount(T[:, 0], minlength=len(X)).astype(float)
    for _ in range(rounds):
        q, N, W, d = onto(over, X, far)
        u = np.where((np.abs(d) < far) & ((N * N0).sum(1) > .2), np.clip(((X - q) * N).sum(1) + gap, 0, far), 0) * part
        for _ in range(6):
            v = np.zeros(len(X))
            np.add.at(v, T[:, 0], u[T[:, 1]])
            u = np.maximum(u, v / np.maximum(n, 1) * .92)
        X = X - N0 * u[:, None]
    p.P, p.N = man.pose.back(X, p.W), rest
    return p


def beadstrip(p, u, v, half, mat, lo=.10, hi=.24, end=None, name="beadwork"):
    """a beaded strip on a garment: u = cm across its middle line, v = cm along it (both per point), half: half its width; end: more limits (distance, negative inside)"""
    p.A["bead"] = np.stack([np.clip(u, -99, 99), v, 0 * v], 1)
    d = np.abs(u) - half
    if end is not None:
        d = np.maximum(d, end)
    q = panel(p, d, lo, hi, mat, r=.07, name=name)
    return q


def over_shoulder(c, y, sg, wide=7.0):
    """coordinates of a strip that runs from the chest over the shoulder to the back in the plane |y| = y: (cm across, cm along from the top of the shoulder, forwards positive).
    The length is measured on seven sections side by side, because the shoulder falls off sideways"""
    from groom import nearest
    X = c.A["x0"]
    on = (X[:, 1] * sg > 0) & (c.A["arm"] < .9)
    g = np.where(on, X[:, 1] * sg - y, 30.0)
    flat = c.copy()
    flat.P = X.copy()
    j = np.nonzero(np.abs(g) < wide + 3)[0]
    G, V, top = np.linspace(-wide, wide, 7), [], None
    for h in sorted(G, key=abs):
        q = max(iso(flat, g - h), key=lambda q: (q["P"][:, 2] > 125).sum())
        L = q["P"][:, [0, 2]]
        L = L[np.r_[True, np.linalg.norm(np.diff(L, axis=0), axis=1) > .02]]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
        t = np.arange(0, s[-1], .1)
        L = np.stack([np.interp(t, s, L[:, i]) for i in (0, 1)], 1)
        k = int(np.argmax(L[:, 1])) if top is None else int(np.argmin(np.abs(L[:, 0] - top) + 99 * (L[:, 1] < L[:, 1].max() - 8)))
        top = L[k, 0] if top is None else top
        s = (t - t[k]) * (1 if L[-1, 0] > L[0, 0] else -1)         # forwards positive
        if L[np.argmax(s)][0] < L[np.argmin(s)][0]:
            s = -s
        n = nearest(np.c_[X[j][:, [0, 2]], 0 * j], np.c_[L, 0 * t])
        V.append((h, np.where(np.linalg.norm(X[j][:, [0, 2]] - L[n], axis=1) < 6, s[n], 999.0)))      # this section does not reach down there (it closes at the waist): no coordinate, or the strip goes on below the belt
    V = np.stack([w for _, w in sorted(V, key=lambda q: q[0])], 1)
    a = np.clip((g[j] - G[0]) / (G[1] - G[0]), 0, 6 - 1e-6)
    i = a.astype(int)
    r = np.arange(len(j))
    u, v = np.full(len(X), 99.0), np.zeros(len(X))
    v[j] = V[r, i] * (1 - a + i) + V[r, i + 1] * (a - i)
    u[j] = g[j]
    near = np.abs(g) < wide + 3
    u[near] = across(X, c.F4, near, g, sg)[near]
    return u, v


def across(X, F4, on, g, sg):
    """cm across a strip that runs in the plane |y| = const, measured along the cloth from its middle line (g = 0): where the chest turns to the side the distance from that plane alone would draw the pattern out into streaks"""
    N = geo.normals(X, F4)
    t = unit(np.cross(N, (0, 1.0, 0)))                          # along the strip
    a = unit(np.cross(N, t))
    a *= np.where(a[:, 1] * sg < 0, -1, 1)[:, None]
    E = np.concatenate([F4[:, [i, (i + 1) % 4]] for i in range(4)])
    E = E[on[E].all(1)]
    E = np.concatenate([E, E[:, ::-1]])
    du = ((X[E[:, 1]] - X[E[:, 0]]) * (a[E[:, 0]] + a[E[:, 1]])).sum(1) / 2
    u, got = np.full(len(X), 99.0), on & (np.abs(g) < .45)
    u[got] = (g / np.maximum(np.abs(a[:, 1]), .3))[got]
    for _ in range(400):
        k = got[E[:, 0]] & ~got[E[:, 1]]
        if not k.any():
            break
        j = E[k, 1]
        n = np.bincount(j, minlength=len(X))
        s = np.bincount(j, u[E[k, 0]] + du[k], len(X))
        new = n > 0
        u[new] = s[new] / n[new]
        got |= new
    k = got[E].all(1)
    e, d = E[k], du[k]
    n = np.maximum(np.bincount(e[:, 1], minlength=len(X)), 1)
    free = got & (np.abs(g) >= .45)
    for _ in range(60):                                         # small differences between the ways are evened out
        u = np.where(free, np.bincount(e[:, 1], u[e[:, 0]] + d, len(X)) / n, u)
    return u


def on_sleeve(c, man, s, deg, r=6.0):
    """coordinates on a sleeve: cm round it from the line at the angle deg (0 = back of the hand, 90 = thumb side), cm above the wrist"""
    o, a, b, t = armframe(man, s)
    X = c.A["x0"] - o
    v = -(X @ a)
    e = np.stack([X @ b, X @ t], 1)
    w = np.arctan2(e[:, 1], e[:, 0]) - np.radians(deg)
    far = (c.A["x0"][:, 1] * (1 if s == "L" else -1) < 10) | (c.A["arm"] < .35)
    return np.where(far, 99.0, ((w + np.pi) % (2 * np.pi) - np.pi) * r), v


def band_curve(c, u, v, at, lo=-1e3, hi=1e3):
    """the line u = at of a strip as a curve, between v = lo and hi: the longest stretch that really lies there"""
    best, most = None, 0
    for q in iso(c, np.where(np.abs(u) > 30, np.sign(u) * 9.0, u - at)):
        i = nearest_index(c, q["P"])
        k = np.concatenate([[False], (np.abs(u[i] - at) < 1.2) & (v[i] > lo) & (v[i] < hi), [False]])
        e = np.nonzero(k[1:] != k[:-1])[0].reshape(-1, 2)
        for x, y in e:
            l = np.linalg.norm(np.diff(q["P"][x:y], axis=0), axis=1).sum() if y - x > 3 else 0
            if l > most:
                best, most = path(q["P"][x:y], q["N"][x:y], W=q["W"][x:y]), l
    if best is None:
        raise ValueError("no line at %s between %s and %s" % (at, lo, hi))
    return best


def nearest_index(c, P):
    from groom import nearest
    return nearest(P, c.P)


def pearls(P, N, W, r, mats, long=1.0, hole=True, seg=12, name="beads", seed=0, uneven=.08):
    """beads along a line of points; mats: one material or a list that is repeated (letters of a pattern). long: length against thickness"""
    rng = np.random.default_rng(seed)
    T = unit(np.gradient(P, axis=0))
    a = np.linspace(-1, 1, 9)
    prof = np.stack([np.maximum(np.sqrt(np.maximum(1 - np.abs(a) ** 2.6, 0)), .28), a * long], 1)
    out = {}
    for i in range(len(P)):
        m = mats[i % len(mats)] if isinstance(mats, list) else mats
        b = sew.lathe(prof * r * (1 + uneven * (rng.random() - .5) * 2), seg)
        z = T[i]
        x = unit(N[i] - z * (N[i] @ z))
        M = np.stack([x, np.cross(z, x), z], 1)
        b.P, b.N = b.P @ M.T + P[i], b.N @ M.T
        b.W = np.tile(W[i], (len(b.P), 1))
        out.setdefault(repr(m), (m, []))[1].append(b)
    L = []
    for m, B in out.values():
        q = join(B, m)
        q.name = name
        L.append(q)
    return L


def chain(field, length, r=.35, n=150, nape=(-7.5, 151.0), chest=12.0, wide=11.0, steps=900, mu=.35, seed=0):
    """a closed string of the given length laid over the head: it falls until it hangs. -> its points (n,3)"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = .5 + .5 * np.cos(t)
    P = np.stack([nape[0] + (chest - nape[0]) * c, wide * np.sin(t), nape[1] - 7.0 * c], 1)
    for _ in range(200):                                        # first outside of everything
        d, g = field.both(P)
        P += g * np.maximum(r + .25 - d, 0)[:, None] * .7
        P = .8 * P + .1 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
    l = length / n
    V = np.zeros_like(P)
    i0, i1 = np.arange(0, n, 2), np.arange(1, n, 2)
    dt = 1 / 240.0
    for s in range(steps):
        V[:, 2] -= 981 * dt * .35
        V *= .985
        X = P + V * dt
        for _ in range(24):
            for a in (i0, i1):
                b = (a + 1) % n
                e = X[b] - X[a]
                k = np.linalg.norm(e, axis=1, keepdims=True)
                m = e * (.5 * np.maximum(k - l, 0) / np.maximum(k, 1e-9))
                X[a] += m
                X[b] -= m
        d, g = field.both(X)
        u = np.maximum(r + .06 - d, 0)
        X += g * u[:, None]
        on = u > 0
        D = X - P
        T = D - g * (D * g).sum(1, keepdims=True)
        q = np.linalg.norm(T, axis=1)
        X[on] -= (T * np.minimum(1, mu * u / np.maximum(q, 1e-9))[:, None])[on]
        V = np.clip((X - P) / dt, -60, 60)
        P = X
    for _ in range(3):
        P = .5 * P + .25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        d, g = field.both(P)
        P += g * np.maximum(r + .04 - d, 0)[:, None]
    return P


def necklace(c, field, length=62.0, r=.34, mats=("bone", {}), long=.9, step_=None, seed=0, name="necklace", **k):
    """beads on a string round the neck, hung by gravity over everything the field knows -> (pieces, the field with this string in it). c: garment that carries it"""
    P = chain(field, length, r, seed=seed, **k)
    q = even(path(P, field.both(P)[1], closed=True), step_ or 2 * r * long * 1.02)
    W = onto(c, q["P"], 30)[2]
    s = sweep(q, ring(r, 6))
    return pearls(q["P"], q["N"], W, r, mats, long, name=name, seed=seed), field.join(s.P, craft.tris(s.F4))


def skin_weights(man, bare, P, over=1.2):
    """weights of the skin next to points P as they are in the finished figure (bare: outer side of the garment round the neck), averaged over some cm"""
    V = man.V
    use = np.nonzero((V[:, 2] > P[:, 2].min() - 6) & (V[:, 2] < P[:, 2].max() + 6))[0]
    U = fit.with_cloth(V, fit.weights(fingers=False), cover(bare) if bare is not None else None)[use]
    d = ((P[:, None] - V[use][None]) ** 2).sum(2)
    w = np.exp(-(d - d.min(1, keepdims=True)) / (2 * over * over))
    W = w @ U
    return W / W.sum(1, keepdims=True)


def choker(man, z0=148.0, z1=152.0, n=26, r=.36, open_=70, tilt=.10, mat=("bone", {}), strap=("leather", dict(color="#3a2416", polish=.3)), out=.55, rows=1, bare=None):
    """tubes of bone or shell side by side round the neck, with skin straps between. open_: degrees left free at the nape, where thongs tie it; bare: the garment below it, see skin_weights"""
    a0 = np.radians(180 - open_ / 2)
    th = np.linspace(-a0, a0, n)
    A, Z, R = neckline(man, .0)
    def at(t, z):
        zz = z + tilt * 22 * (1 - np.cos(t)) * .5               # higher at the back
        c = AXIS(zz)
        rr = _grid(A, Z, R, t % (2 * np.pi), np.clip(zz, Z[0], Z[-1])) + out
        return np.stack([c[..., 0] + rr * np.cos(t), rr * np.sin(t), zz], -1)
    if bare is None:
        W0 = np.zeros((1, len(fit.BONES)))
        W0[0, fit.BONES.index("Neck")] = 1
        go = lambda P: np.tile(W0, (len(P), 1))
    else:                                                       # it lies on the skin: every tube goes with the skin behind it
        go = lambda P: skin_weights(man, bare, P)
    L, h = [], (z1 - z0) / rows
    Wm = go(at(th, np.full(n, (z0 + z1) / 2)))
    for k in range(rows):
        lo, hi = at(th, np.full(n, z0 + k * h + .12)), at(th, np.full(n, z0 + (k + 1) * h - .12))
        B = []
        for p, q, w in zip(lo, hi, Wm):
            m = np.linspace(0, 1, 7)[:, None]
            N = np.array([p[0] - 3, p[1], 0.0])
            B.append(sweep(path(p + (q - p) * m, np.tile(unit(N), (7, 1)), W=np.tile(w, (7, 1))), ring(r, 10), mat, scale=np.array([.72, .95, 1, 1, 1, .95, .72])))
        b = join(B, mat)
        b.name = "choker"
        L.append(b)
    t = np.linspace(a0 + .10, 2 * np.pi - a0 - .10, 40)           # thongs tied at the nape
    for k in range(rows + 1):
        mid = z0 + rows * h / 2                                  # they run together to one knot at the nape
        P = at(t, z0 + k * h + (mid - z0 - k * h) * np.sin(np.linspace(0, np.pi, 40)) ** .8)
        P = P - unit((P - AXIS(P[:, 2])) * (1, 1, 0)) * (out - .22)
        s = tube(path(P, unit((P - AXIS(P[:, 2])) * (1, 1, 0)), W=go(P)), .13, strap, up=.0)
        s.name = "choker thong"
        L.append(s)
    t = np.linspace(-a0 - .12, a0 + .12, 90)
    for k in range(rows + 1):
        P = at(t, np.full(90, z0 + k * h))
        N = unit((P - AXIS(P[:, 2])) * (1, 1, 0))
        s = strip(path(P + N * .05, N, W=go(P)), .55, .5, strap, r=.1)
        s.name = "choker strap"
        L.append(s)
    P = at(np.array([np.pi]), np.array([(z0 + z1) / 2]))[0]       # the knot and its two ends
    N = unit((P - AXIS(P[2:3])[0]) * (1, 1, 0))
    P = P - N * (out - .30)
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    w = go(P[None])
    K = P + N * .16 + np.stack([0 * a, .30 * np.cos(a), .26 * np.sin(a)], 1)
    s = tube(path(K, np.tile(N, (20, 1)), closed=True, W=np.tile(w, (20, 1))), .15, strap, up=0)
    s.name = "choker knot"
    L.append(s)
    for sg, ln in ((1, 4.6), (-1, 3.7)):
        q = np.linspace(0, 1, 14)[:, None]
        E = P + N * (.18 + .25 * np.sin(np.pi * q * .8)) + np.array([0, .35 * sg, -.2]) + q * np.array([-.5, 1.0 * sg, -ln])
        s = tube(path(E, np.tile(N, (14, 1)), W=go(E)), .11, strap, up=0)
        s.name = "choker end"
        L.append(s)
    return L


def wound(C, N, W, r=1.35, width=2.2, thick=.24, seed=0, mat=("wool", dict(color="#7a1a18")), name="hair wrap", bulge=.0):
    """a strip of cloth or fur wound round a braid: the turns overlap like shingles"""
    c = even(path(np.asarray(C, float), np.asarray(N, float), W=W), .10, .8)
    T, Nn, S = frames(c)
    P = c["P"]
    s = sew.length(c)[:len(P)]
    n = 56
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    K = np.stack([np.repeat(s, n), np.tile(np.cos(a), len(P)) * 1.3, np.tile(np.sin(a), len(P)) * 1.3], 1)
    g = s[:, None] / width + a[None] / (2 * np.pi) + .10 * noise(K, 3.0, 4 + seed).reshape(len(P), n)
    f = g % 1.0
    turn_ = np.floor(g)
    lie = noise(np.stack([turn_.ravel() * 7.7, 0 * turn_.ravel(), 0 * turn_.ravel() + seed], 1), 1.0, 9).reshape(len(P), n)       # every turn is pulled tight differently
    pull = noise(K * (1, 1, 1) + np.stack([turn_.ravel() * 3.1, 0 * turn_.ravel(), 0 * turn_.ravel()], 1), .55, 5 + seed).reshape(len(P), n)
    R = np.broadcast_to(np.asarray(r, float), (len(P),))[:, None] * (1 + .05 * lie) + thick * (1.2 - f) * step(f, 0, .05) + .055 * pull * np.sin(np.pi * f) + .06 * noise(K, 2.2, 4 + seed).reshape(len(P), n)
    R = R * (1 - .25 * np.exp(-((s[:, None] - s[-1]) / .4) ** 2) - .2 * np.exp(-(s[:, None] / .4) ** 2))
    X = P[:, None] + (Nn[:, None] * np.cos(a)[None, :, None] * .86 + S[:, None] * np.sin(a)[None, :, None]) * R[..., None]
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(n), indexing="ij")
    b = (j + 1) % n
    F = np.stack([i * n + j, i * n + b, (i + 1) * n + b, (i + 1) * n + j], -1).reshape(-1, 4)
    V = X.reshape(-1, 3)
    M = geo.normals(V, F)
    if ((V - np.repeat(P, n, 0)) * M).sum() < 0:
        F, M = F[:, ::-1], -M
    x0 = np.stack([np.repeat(s, n), np.tile(a, len(P)) * 1.4, np.zeros(len(V))], 1)
    return Piece(V, F, np.zeros((0, 3), int), M, dict(x0=x0), np.repeat(c["W"], n, 0), mat, name=name)


def lock(C, N, W, r=1.1, hairs=700, thick=.026, tail=3.0, start=1.0, mat=("tress", {}), seed=0, name="lock", loose=.25, flat=.7):
    """a hanging lock of smooth long hair as fine tubes. C: its middle line from the top down; start: its thickness at the top as a share of r (it grows out of the combed hair)"""
    rng = np.random.default_rng(seed)
    c = even(path(np.asarray(C, float), np.asarray(N, float), W=W), .6, .8)
    P = c["P"]
    T, Nn, S = frames(c)
    s = sew.length(c)[:len(P)]
    L = []
    for h in range(hairs):
        q, a = np.sqrt(rng.random()), rng.random() * 2 * np.pi
        end = s[-1] - tail * rng.random() ** 1.5
        k = s <= max(end, 4)
        w = noise(np.stack([s * .22 + 50 * h, np.full(len(s), h * 1.7), 0 * s], 1), 1.0, seed + 1)
        rr = r * q * (start + (1 - start) * step(s, 0, 7)) * (1 - .35 * step(s, s[-1] - 9, s[-1])) * (1 + loose * w)
        X = P + (S * np.cos(a + .3 * w)[:, None] + Nn * (np.sin(a + .3 * w) * flat)[:, None]) * rr[:, None]
        X = X[k]
        L.append(sweep(path(X, Nn[k], W=c["W"][k]), ring(thick * (.7 + .7 * rng.random()), 3), mat, scale=np.interp(np.arange(len(X)), [0, len(X) - 5, len(X) - 1], [1, 1, .2])))
    p = join(L, mat)
    p.name = name
    return p


def tacks(g, angles, r=.42, up=(0.0,), h=.32, mat=("metal", dict(kind="brass", tarnish=.3)), lift=.3, name="tacks", every=None):
    """brass tacks on a belt curve: heights `up` against the middle of the belt. angles: where, or (with every = cm) one start for each: "all" places, or "half" of them, between two of the others"""
    L = []
    if every:                                                   # equal distances along the belt, not equal angles: the waist is no circle
        n = 2 * int(round(sew.length(g)[-1] / every / 2))
        q = even(g, count=n)
        P, N, W = q["P"], q["N"], q["W"]
        if angles == "half":
            P, N, W = [(v[::2] + v[1::2]) / 2 for v in (P, N, W)]
        places = list(zip(P, unit(N), W))
    else:
        places = [bearing(g, a) for a in angles]
    for P, N, W in places:
        for u in up:
            L += upon([disc(r, h, .0, mat, name, seg=16)], P + [0, 0, u], N, W, lift=lift)
    q = join(L, mat)
    q.name = name
    return q


def lie_on(c, P, N, D, L, w, gap=.35, start=.5):
    """where a stiff flat thing that hangs from the belt at P comes to lie on the cloth below: -> (place of its top, normal, direction)"""
    D, N = unit(np.asarray(D, float)), unit(np.asarray(N, float) * (1, 1, 0))
    P = np.asarray(P, float) + N * start
    for _ in range(12):
        S = np.cross(D, N)
        t, u = np.meshgrid(np.linspace(.12, 1, 9), [-.5, 0, .5], indexing="ij")
        X = P + (t * L)[..., None] * D + (u * w * (1 - .4 * t))[..., None] * S
        q, M, _, _ = onto(c, X.reshape(-1, 3), 30)
        h = ((X.reshape(-1, 3) - q) * N).sum(1) - gap           # room under it, negative: it sticks in the cloth
        k = np.clip(-h / t.ravel(), -.3 * L, .5 * L).max()      # it swings round its top until one place touches
        D = unit(D * L + N * k * .8)
    return P, unit(N - D * (N @ D)), D


def on_belt(c, belts, P, N, D, w, up=9.5, down=20.0, gap=.35, soft=.5):
    """where a stiff flat thing lies that is worn over the belt: P: place on the belt, D: direction of its lower end, up/down: cm it reaches above and below P. -> (P moved outwards, normal, direction). soft: cloth may be pressed in by so much above and below the belt"""
    D, N = unit(np.asarray(D, float)), unit(np.asarray(N, float) * (1, 1, 0))
    D = unit(D - N * (D @ N))
    S = np.cross(D, N)
    t, u = np.meshgrid(np.linspace(-up, down, 60), np.linspace(-.5, .5, 7), indexing="ij")
    X = (np.asarray(P, float) + t[..., None] * D + (u * w * np.where(t < -1.5, .35, 1.0 - .35 * np.clip(t / down, 0, 1)))[..., None] * S).reshape(-1, 3)
    h = np.full(len(X), -9.0)
    for q, s in [(c, soft)] + [(b, 0.0) for b in belts]:
        y = ((drop_on(q, X + N * 8, -N)[0] - X) * N).sum(1) - s
        h = np.fmax(h, y)
    t = t.ravel()
    best = min(((lambda o: (o + 2.0 * abs(k), k, o))(float((h + gap - k * -t).max())) for k in np.linspace(-.30, .45, 76)))
    _, k, o = best
    D = unit(D - N * k)                                         # k: outwards per cm upwards
    return np.asarray(P, float) + N * o, unit(N - D * (N @ D)), D


def knife(c, P, N, D=(0, 0, -1), L=23.0, w=6.8, beads=None, hide=("hide", dict(color="#8a6638", dirt=.6)), wood=("bone", dict(color="#cbb68c", polish=.6, age=.9)), hilt=9.5, name="knife case"):
    """knife in a rawhide case with a beaded front that hangs from P in the direction D, front towards N, and moves with the garment c"""
    n, k = 45, 120
    u, t = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, k), indexing="ij")
    wd = w / 2 * np.interp(t, [0, .1, .45, .8, .93, .985, 1], [1, .98, .88, .66, .50, .30, .12])
    X = np.stack([u * wd, -t * L, .55 * (1 - np.abs(u) ** 2.6) * np.interp(t, [0, .75, 1], [1, .8, .25])], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij")
    F = np.stack([i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j], -1).reshape(-1, 4)
    p = Piece(X, F, A=dict(x0=X.copy(), bead=np.stack([X[:, 0], X[:, 1], 0 * X[:, 0]], 1)))
    if p.N[:, 2].mean() < 0:
        p.F4, p.N = p.F4[:, ::-1], -p.N
    edge = (np.abs(u) * wd - wd).ravel()
    case = p.copy().layer(-1.0, 0, r=.10)
    case.mat, case.name = hide, name
    front = panel(p, np.maximum(edge + .22, np.maximum(X[:, 1] + .3, -X[:, 1] - L + .8)), .02, .14, beads, r=.05, name=name + " beads")
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    O = np.stack([np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * 1.25, np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75 * .62], 1)
    y = np.linspace(-1.5, hilt, 40)
    q = path(np.stack([.35 * np.sin(y / hilt * 2.6), y, 0 * y - .25], 1), np.tile([0, 0, 1.0], (40, 1)))
    grip = sweep(q, O, wood, scale=np.interp(y, [-1.5, 0, 3.5, 6.5, 8.6, 9.2, hilt], [.86, .92, 1.04, .94, 1.12, 1.04, .72]))
    if (grip.N * (grip.P - [0, 4, -.25])).sum(1).mean() < 0:
        grip.F4, grip.F3, grip.N = grip.F4[:, ::-1], grip.F3[:, ::-1], -grip.N
    grip.name = "knife hilt"
    pins = join([place(disc(.20, .10, .0, ("metal", dict(kind="brass", tarnish=.4)), "pins", seg=12), [(.35 * np.sin(h / hilt * 2.6), h, .36)], [(0, 0, 1.0)]) for h in (1.8, 4.6, 7.4)], ("metal", dict(kind="brass", tarnish=.4)))
    pins.name = "knife pins"
    D, N = unit(np.asarray(D, float)), np.asarray(N, float)
    N = unit(N - D * (N @ D))
    M = np.stack([np.cross(-D, N), -D, N], 1)
    res = []
    for q in (case, front, grip, pins):
        q.P, q.N = q.P @ M.T + np.asarray(P, float), q.N @ M.T
        q.W = onto(c, q.P - N * .8, 14)[2].astype(np.float32)
        res.append(q)
    return res


def wear_with(q, c, low, half=None):
    """a piece that hangs under or over a skirt moves with it; below the hem (height low) it goes on as the hem does. half: a flap in the middle hangs free further down, both legs share it over 2 x half cm (else it would be pulled as wide as the legs stand)"""
    X = q.P * (1, 1, 0) + np.stack([0 * q.P[:, 2], 0 * q.P[:, 2], np.maximum(q.P[:, 2], low)], 1)
    q.W = onto(c, X, 30)[2].astype(np.float32)
    if half:
        k, y = step(q.P[:, 2], low, low - 16)[:, None], step(q.P[:, 1], -half, half)
        for n in ("Leg", "LegTwist01", "Shin", "Foot"):
            l, r = fit.BONES.index("L" + n), fit.BONES.index("R" + n)
            s = q.W[:, l] + q.W[:, r]
            q.W[:, [l, r]] = (1 - k) * q.W[:, [l, r]] + k * np.stack([s * y, s * (1 - y)], 1)
    return soften(q)


def hidden(q, c, man, hem, down=7.0):
    """the upper end of trousers moves with the coat that hides it (hem: its lower edge): in a long step the thigh would come through between the legs. He stands as before"""
    X = man.pose.move(q.P, q.W, 1.0)
    a = step(q.A["x0"][:, 2], hem - down, hem + 2)[:, None]
    q.W = ((1 - a) * q.W + a * onto(c, q.P, 30)[2]).astype(np.float32)
    q.P = man.pose.back(X, q.W)
    return q


def soften(q, rounds=50):
    """evens out the bone weights along a piece: the nearest place on the cloth under it jumps where that has folds"""
    E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (q.F4, q.F3) if len(F)])
    n, use = len(q.P), np.nonzero(q.W.max(0) > 1e-4)[0]
    deg, W = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None], q.W[:, use].astype(float)
    for _ in range(rounds):
        W = .4 * W + .6 * np.stack([np.bincount(E.ravel(), W[E[:, ::-1], i].ravel(), n) for i in range(len(use))], 1) / deg
    q.W = np.zeros_like(q.W)
    q.W[:, use] = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    return q
