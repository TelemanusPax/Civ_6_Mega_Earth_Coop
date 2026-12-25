"""Hands that really hold things. The thing is cut into slices and becomes a smooth handle; it is laid into the palm, then every finger joint bends until the finger touches it.
Everything in the space of the game's hand bone (cm): x along the hand, y out of its back, z towards the forefinger (left hand) or away from it (right hand).
  h = Hand(V0, "R")                       V0: unbent body of the person (mh.shape)
  D = handle(P, axis, lo, hi)             distance to a thing given by many of its points (in its own space)
  g = grasp(h, D, R, at=(0,0,0))          R: 3x3 the thing's axes in the space of the hand; at: the place of the thing that lies in the hand
  g["bends"] for fit.pose, g["T"] 4x4: thing -> hand bone"""
import numpy as np
import craft, fit, geo, mh
from geo import unit


class Hand:
    def __init__(s, V0, side="R"):
        s.side, s.V0 = side, V0
        s.sg = 1 if side == "L" else -1
        r, names, W = fit._rig()
        s.names = [n for n in names if n.endswith("." + side) and n.startswith(("wrist", "metacarpal", "finger"))]
        k = [names.index(n) for n in s.names]
        P, f, ix = mh.part(V0, "body")
        w = W[ix][:, k]
        on = w.sum(1) > .5
        s.i = np.nonzero(on)[0]
        s.P, s.w = P[s.i], w[s.i] / w[s.i].sum(1, keepdims=True)
        g = f[on[f].all(1)]
        s.F = np.searchsorted(s.i, g)
        s.B = fit.bones(V0)
        s.H = fit.civ()[side + "Hand"]
        s.S = geo.Surface(s.F, len(s.P), 1)                      # contact is measured on a finer skin
        s.relaxed = s._bones(fit.REST)
        s.Q = s._skin(s.relaxed, s.P)                            # the hand of the rest pose, relaxed; the finger bones bend it from there, exactly as in the finished figure
        X = s.S.up(s.Q)
        N = geo.normals(X, s.S.quads)
        s.rest, s.N = X, N
        up = s.S.up(s.w)
        s.up = s.S.up(np.eye(len(s.P)))
        part = lambda n: up[:, s.names.index(n + "." + side)]
        s.link = {(f, k): part("finger%d-%d" % (f, k)) for f in range(1, 6) for k in (1, 2, 3)}
        s.palm = (sum(part("metacarpal%d" % k) for k in range(1, 5)) + part("wrist") > .55) & (N[:, 1] < -.5) & (X[:, 0] > 5.0)

    def part(s, f):
        if f not in s.__dict__.setdefault("parts", {}):
            s.parts[f] = Finger(s, f)
        return s.parts[f]

    def _bones(s, bends):
        """bone -> (matrix, from, to) in the space of the hand bone"""
        side, sg = s.side, s.sg
        j = lambda n: s.B[n + "." + side][0]
        w0 = j("wrist")
        F0 = fit.frame(j("finger3-1") - w0, sg * (j("finger2-1") - j("finger5-1")))
        M = {n: (F0.T * fit.HAND, w0, np.zeros(3)) for n in s.names}
        fit.fingers(M, s.B, side, bends, sg)
        return M

    def _skin(s, M, P):
        out = np.zeros_like(P)
        for k, n in enumerate(s.names):
            m, a, b = M[n]
            out += s.w[:, k:k + 1] * ((P - a) @ m.T + b)
        return out

    def turns(s, bends):
        """how every finger joint moves from the relaxed hand to these bends: {name of our finger bone: 4x4 in the space of the hand bone}"""
        M, out = s._bones(bends), {}
        for f, name in fit.DIGITS.items():
            for k in (1, 2, 3):
                n = "finger%d-%d.%s" % (f, k, s.side)
                (m, _, b), (m0, _, b0) = M[n], s.relaxed[n]
                T = np.eye(4)
                T[:3, :3] = m @ np.linalg.inv(m0)
                T[:3, 3] = b - T[:3, :3] @ b0
                out[s.side + name + str(k)] = T
        return out

    def points(s, bends):
        """points of the hand in the space of its bone"""
        out, T = np.zeros_like(s.Q), s.turns(bends)
        for k, n in enumerate(s.names):
            m = T.get(s.side + fit.DIGITS[int(n[6])] + n[8]) if n.startswith("finger") else None
            out += s.w[:, k:k + 1] * (s.Q if m is None else s.Q @ m[:3, :3].T + m[:3, 3])
        return s.S.up(out)


class Finger:
    """one finger alone, for quick tries. points(bends) -> its fine points in the space of the hand bone; link: which of them belong to the joints 1, 2, 3"""

    def __init__(s, h, f):
        s.h, s.f, s.side, s.sg = h, f, h.side, h.sg
        share = np.stack([h.link[(f, i)] for i in (1, 2, 3)], 1)
        k = np.nonzero(share.sum(1) > .5)[0]
        s.link = [np.nonzero(share[k].argmax(1) == i)[0] for i in range(3)]
        A = h.up[k]
        c = np.nonzero(A.max(0) > 0)[0]
        s.A, s.Q = A[:, c], h.Q[c]
        s.n = ["finger%d-%d.%s" % (f, i, h.side) for i in (1, 2, 3)]
        w = np.stack([h.w[c][:, h.names.index(n)] for n in s.n], 1)
        s.w = w
        s.still = (1 - w.sum(1))[:, None] * s.Q
        side, sg = h.side, h.sg
        j = lambda n: h.B[n + "." + side][0]
        w0 = j("wrist")
        s.F0 = fit.frame(j("finger3-1") - w0, sg * (j("finger2-1") - j("finger5-1"))).T * fit.HAND
        s.w0 = w0
        across = unit(j("finger2-1") - j("finger5-1"))
        X = unit(j("finger3-1") - w0)
        s.across, s.X = unit(across - X * (X @ across)), X
        s.back = np.cross(s.across, X) * sg
        s.head = [h.B[n][0] for n in s.n]
        s.rest = [(np.linalg.inv(h.relaxed[n][0]), h.relaxed[n][2]) for n in s.n]

    def turns(s, b):
        """the same as fit.fingers for this finger alone"""
        T, a, to, out = s.F0, s.w0, np.zeros(3), []
        g = np.radians(b)
        if s.f == 1:
            x = unit(s.h.B[s.n[1]][1] - s.h.B[s.n[1]][0])
            root = fit.about(s.X * s.sg, g[0]) @ fit.about(s.back * s.sg, g[1])
            m = root.T @ (-s.across * .75 + s.X * .45 - s.back * .10)
            ax = np.cross(x, unit(m - x * (x @ m)))
            turn = [root, fit.about(ax, g[2]), fit.about(ax, g[3])]
        else:
            x = unit(s.h.B[s.n[0]][1] - s.h.B[s.n[0]][0])
            ax = unit(np.cross(x, -s.back))
            turn = [fit.about(ax, v) for v in g]
        for i in range(3):
            p = T @ (s.head[i] - a) + to
            T = T @ turn[i]
            a, to = s.head[i], p
            out.append((T, to))
        return out

    def points(s, b):
        q = s.still.copy()
        for i, (T, to) in enumerate(s.turns(b)):
            m, b0 = s.rest[i]
            q += s.w[:, i:i + 1] * ((s.Q - b0) @ (T @ m).T + to)
        return s.A @ q


def handle(P, axis=0, lo=None, hi=None, step=.8, n=40, grow=0.0, smooth=1):
    """a clean closed handle round points: the outline of every slice as seen by a taut thread. Returns its distance field in the space of the points"""
    P = np.asarray(P, float)
    o = [i for i in range(3) if i != axis]
    x = P[:, axis]
    lo, hi = x.min() if lo is None else lo, x.max() if hi is None else hi
    X = np.arange(lo, hi + 1e-6, step)
    a = np.arange(n) * 2 * np.pi / n
    D = np.stack([np.cos(a), np.sin(a)], 1)
    R, C = [], []
    for c in X:
        q = P[np.abs(x - c) < step * .8][:, o]
        if len(q) < 3:
            R.append(None), C.append(None)
            continue
        m = (q.max(0) + q.min(0)) / 2
        C.append(m)
        R.append(((q - m) @ D.T).max(0) + grow)                  # support lines
    k = [i for i, r in enumerate(R) if r is not None]
    if len(k) < 2:
        raise ValueError("no handle between %.1f and %.1f" % (lo, hi))
    X, S, C = X[k], np.array([R[i] for i in k]), np.array([C[i] for i in k])
    for _ in range(smooth):
        S[1:-1] = (S[:-2] + 2 * S[1:-1] + S[2:]) / 4
    c = np.cos(a[:, None] - a)
    r = np.where(c > .05, S[:, None] / np.maximum(c, .05), 99).min(2)      # the shape inside all support lines
    V = np.zeros((len(X), n, 3))
    V[..., axis] = X[:, None]
    V[..., o[0]], V[..., o[1]] = C[:, 0:1] + r * D[:, 0], C[:, 1:2] + r * D[:, 1]
    e0, e1 = V[0].mean(0), V[-1].mean(0)
    V = np.concatenate([V.reshape(-1, 3), [e0, e1]])
    i, j = np.meshgrid(np.arange(len(X) - 1), np.arange(n), indexing="ij")
    j1 = (j + 1) % n
    T = np.concatenate([craft.tris(np.stack([i * n + j, i * n + j1, (i + 1) * n + j1, (i + 1) * n + j], -1).reshape(-1, 4)),
                        np.stack([np.full(n, len(V) - 2), (np.arange(n) + 1) % n, np.arange(n)], 1), np.stack([np.full(n, len(V) - 1), (len(X) - 1) * n + np.arange(n), (len(X) - 1) * n + (np.arange(n) + 1) % n], 1)])
    N = geo.normals(V, T)
    if ((V - V.mean(0)) * N).sum() < 0:
        T = T[:, ::-1]
    d = craft.Dist(V, T, .15, 3.0, 4.0)
    d.V, d.T, d.axis, d.mid = V, T, axis, lambda c: np.array([np.interp(c, X, C[:, 0]), np.interp(c, X, C[:, 1])])
    return d


def descend(cost, g, step, low, high, rounds=7):
    """pattern search: every angle in turn a little up or down, then finer steps"""
    g, st = np.array(g, float), np.array(step, float)
    best = cost(g)
    for _ in range(rounds):
        moved = True
        while moved:
            moved = False
            for i in range(len(g)):
                for s in (st[i], -st[i]):
                    c = g.copy()
                    c[i] = np.clip(c[i] + s, low[i], high[i])
                    v = cost(c) if c[i] != g[i] else best
                    if v < best - 1e-7:
                        g, best, moved = c, v, True
        st = st * .5
    return g, best


NAMES = {2: "index", 3: "middle", 4: "ring", 5: "little"}


def grasp(h, D, R, at=(0, 0, 0), deep=(8.8, 9.5, 10.2, 10.9), press=.12, slide=0.0, thumb=None, say=False):
    """the thing is laid into the palm and pressed on, then every finger is wrapped round it so that all its three links touch, at last the thumb closes the ring.
    deep: how far from the wrist the middle of the thing may lie in the hand (the best place is taken); press: how far the flesh gives way"""
    R, at = np.asarray(R, float), np.asarray(at, float)
    f = lambda Y, t: D.d((Y - t) @ R)
    low4, high4 = np.array([-8.0, 4, 2]), np.array([92.0, 112, 72])

    def lay(x):
        t = np.array([x, 0, slide]) - R @ at
        Y = h.rest[h.palm]
        lo, hi = -9.0, 2.0                                       # it comes from the side of the palm until it touches
        for _ in range(24):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if np.sort(f(Y, t + [0, m, 0]))[:4].mean() > -press else (lo, m)
        return t + [0, lo, 0]

    def wrap(k, t):
        L = h.part(k)

        def cost(b):
            q = L.points(b)
            c = 6e-4 * (b[2] - .55 * b[1]) ** 2 + 1e-4 * (b[0] - 60) ** 2 + 1.5e-4 * max(0, 82 - b[1]) ** 2
            for i, w in enumerate((.8, 1.2, 1.0)):
                e = f(q[L.link[i]], t)
                c += w * max(0.0, np.sort(e)[:max(3, len(e) // 8)].mean() + .5 * press) ** 2 + 30 * np.square(np.minimum(e + press, 0)).mean()
            return c
        best = None
        for r in ((.72, 1, .55), (.9, 1, .5), (.55, 1, .6)):       # an open finger curls like a living one, all joints at once; what touches stops, the joints beyond go on: so it always comes round from outside
            b, r, free = np.array([-6.0, 6, 4]), np.array(r, float), np.ones(3, bool)
            while free.any() and (b[free] < high4[free]).any():
                c = np.minimum(b + 3.0 * r * free, high4)
                q = L.points(c)
                hit = [i for i in range(3) if free[:i + 1].any() and np.sort(f(q[L.link[i]], t))[:5].mean() < -.4 * press]
                if hit:
                    free[:max(hit) + 1] = False
                else:
                    b = c
            g = descend(cost, b, (5, 5, 5), np.maximum(b - 14, low4), np.minimum(b + 14, high4), 5)
            best = g if best is None or g[1] < best[1] else best
        return best
    tries = []
    for x in np.atleast_1d(deep):
        t = lay(x)
        B = {k: wrap(k, t) for k in NAMES}
        tries.append((sum(b[1] for b in B.values()) + .02 * (x - 9.6) ** 2, t, B))
    c, t, B = min(tries, key=lambda q: q[0])
    base = {n: list(v) for n, v in fit.REST.items()}
    for k, n in NAMES.items():
        base[n] = tuple(round(float(x), 1) for x in B[k][0])
    # the thumb comes round the other side: its pad presses on the thing or on the fingers that already lie there
    q = h.points(base)
    own = sum(h.link[(1, i)] for i in (1, 2, 3)) < .12
    me = craft.Dist(q, h.S.quads[own[h.S.quads].all(1)], .15, 2.0, 3.0)
    L = h.part(1)
    mid = t + R @ at
    ax = R[:, D.axis]
    g0 = np.array(thumb or fit.GRIP["thumb"], float)

    def cost(g):
        q = L.points(g)
        tip, m2, m1 = (q[L.link[i]] for i in (2, 1, 0))
        a, s = f(tip, t), me.d(tip)
        near = np.minimum(a, s)
        inn = lambda d: np.square(np.minimum(d + press, 0)).mean()
        c = 1.6 * max(0.0, np.sort(near)[:max(4, len(near) // 6)].mean()) ** 2 + .25 * max(0.0, np.sort(f(m2, t))[:max(4, len(m2) // 6)].mean()) ** 2
        c += 30 * (inn(a) + inn(f(m2, t)) + .4 * inn(f(m1, t))) + 40 * (inn(s) + inn(me.d(m2)))
        p = tip.mean(0) - mid                                    # seen along the thing the pad has come round to the side opposite the palm
        p = p - ax * (p @ ax)
        c += .10 * max(0.0, p[1] / max(np.linalg.norm(p), 1e-6) + .45) ** 2 * 4
        return c + 1.2e-4 * np.square((g - g0) * (1, 1, 1, .6)).sum()
    low, high = np.array([0.0, -45, -5, -5]), np.array([85.0, 40, 60, 80])
    G = [np.array(x, float) for x in np.stack(np.meshgrid((20, 45, 70), (-30, -8, 14), (5, 30), (10, 45)), -1).reshape(-1, 4)] + [g0]
    first = sorted(range(len(G)), key=lambda i: cost(G[i]))[:4]
    g, best = min((descend(cost, G[i], (12, 12, 12, 14), low, high) for i in first), key=lambda r: r[1])
    base["thumb"] = tuple(round(float(x), 1) for x in g)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    if say:
        d = f(h.points(base), t)
        print("GRASP %s %s  thing at %s  deepest %.2f  fingers %s thumb %.2f" % (h.side, {k: tuple(int(round(x)) for x in v) for k, v in base.items()}, mid.round(1), d.min(), [round(B[k][1], 2) for k in NAMES], best), flush=True)
    return dict(bends=base, T=T, side=h.side, cost=(c, best))
