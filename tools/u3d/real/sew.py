"""Pieces of a figure as plain numpy meshes, and what a tailor does with them: cut along a line, give thickness and a rolled edge, lay cords, straps and stitches on the cloth.
  p = Piece(P, F4, F3, N=normals, A=dict(name=values per point), W=weights, mat="wool navy")
  p.cut(g)            keeps the part with g < 0; g: one number per point, 0 on the line (cm, so that the line is smooth)
  p.layer(lo, hi)     lifts the piece to height hi above the cloth and closes the edge down to lo
  iso(p, g)           the line g = 0 on the surface as smooth curves: dict(P, N, closed)
  tube, strip, stitches, lathe, loft: small things"""
import numpy as np
import craft
from geo import unit


class Piece:
    def __init__(s, P, F4=None, F3=None, N=None, A=None, W=None, mat=None, slot=None, name="", uv=None):
        s.P = np.asarray(P, float)
        s.F4 = np.asarray(F4, int).reshape(-1, 4) if F4 is not None else np.zeros((0, 4), int)
        s.F3 = np.asarray(F3, int).reshape(-1, 3) if F3 is not None else np.zeros((0, 3), int)
        s.A, s.W, s.mat, s.name = dict(A or {}), W, mat, name
        s.uv = uv
        s.N = np.asarray(N, float) if N is not None else s.normals()

    def normals(s):
        P, n = s.P, np.zeros((len(s.P), 3))
        for F in (s.F4, s.F3):
            if len(F):
                k = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, -1]] - P[F[:, 1]]) if F.shape[1] == 4 else np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
                for i in range(3):
                    n[:, i] += np.bincount(F.ravel(), np.repeat(k[:, i], F.shape[1]), len(P))
        return unit(n)

    def copy(s, **k):
        q = Piece(s.P.copy(), s.F4, s.F3, s.N.copy(), {a: b.copy() for a, b in s.A.items()}, None if s.W is None else s.W.copy(), s.mat, name=s.name, uv=None if s.uv is None else s.uv.copy())
        for a, b in k.items():
            setattr(q, a, b)
        return q

    def _take(s, I, J, t):
        """new points between points I and J"""
        t = np.asarray(t, float)
        m = lambda x: None if x is None else np.concatenate([x, x[I] * (1 - t).reshape((-1,) + (1,) * (x.ndim - 1)) + x[J] * t.reshape((-1,) + (1,) * (x.ndim - 1))])
        q = s.copy()
        q.P, q.N, q.W, q.uv = m(s.P), unit(m(s.N)), m(s.W), m(s.uv)
        q.A = {a: m(b) for a, b in s.A.items()}
        return q

    def tidy(s):
        """drops points that no face uses"""
        u = np.zeros(len(s.P), bool)
        u[s.F4.ravel()], u[s.F3.ravel()] = True, True
        k = np.cumsum(u) - 1
        q = s.copy()
        q.P, q.N, q.W, q.uv = s.P[u], s.N[u], None if s.W is None else s.W[u], None if s.uv is None else s.uv[u]
        q.A = {a: b[u] for a, b in s.A.items()}
        q.F4, q.F3 = k[s.F4], k[s.F3]
        return q

    def keep(s, m4, m3=None):
        q = s.copy()
        q.F4, q.F3 = s.F4[m4], s.F3[m3] if m3 is not None else s.F3
        return q.tidy()

    def cut(s, g, eps=.02):
        g = np.where(np.abs(g) < eps, 0, np.asarray(g, float))
        i4, i3 = g[s.F4] <= 0, g[s.F3] <= 0
        full4, full3 = i4.all(1), i3.all(1)
        some4, some3 = i4.any(1) & ~full4, i3.any(1) & ~full3
        T = np.concatenate([s.F4[some4][:, [0, 1, 2]], s.F4[some4][:, [0, 2, 3]], s.F3[some3]])
        k = (g[T] <= 0).sum(1)
        F3, F4 = [s.F3[full3], T[k == 3]], [s.F4[full4]]
        n = len(s.P)
        I, J, base = [], [], []
        # one point inside: a small triangle; two inside: a quad
        t1 = T[k == 1]
        a = np.argmax(g[t1] <= 0, 1)
        t1 = np.take_along_axis(t1, (a[:, None] + np.arange(3)) % 3, 1)
        t2 = T[k == 2]
        a = np.argmax(g[t2] > 0, 1)
        t2 = np.take_along_axis(t2, (a[:, None] + np.arange(3)) % 3, 1)
        e = np.concatenate([t1[:, [0, 1]], t1[:, [0, 2]], t2[:, [1, 0]], t2[:, [2, 0]]])
        if len(e):
            lo, hi = e.min(1), e.max(1)
            u, inv = np.unique(lo.astype(np.int64) * n + hi, return_inverse=True)
            I, J = u // n, u % n
            t = g[I] / np.where(g[I] == g[J], 1, g[I] - g[J])
            q = s._take(I, J, np.clip(t, 0, 1))
            inv = inv + n
            a, b = len(t1), len(t2)
            F3.append(np.stack([t1[:, 0], inv[:a], inv[a:2 * a]], 1))
            F4.append(np.stack([inv[2 * a:2 * a + b], t2[:, 1], t2[:, 2], inv[2 * a + b:]], 1))
        else:
            q = s.copy()
        q.F3, q.F4 = np.concatenate(F3), np.concatenate(F4)
        # faces without area
        ar = np.linalg.norm(np.cross(q.P[q.F3[:, 1]] - q.P[q.F3[:, 0]], q.P[q.F3[:, 2]] - q.P[q.F3[:, 0]]), axis=1)
        q.F3 = q.F3[ar > 1e-9]
        return q.tidy()

    def rim(s):
        """border edges with the piece on their left"""
        E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (s.F4, s.F3) if len(F)])
        n = len(s.P)
        k = E.min(1).astype(np.int64) * n + E.max(1)
        u, i, c = np.unique(k, return_index=True, return_counts=True)
        return E[i[c == 1]]

    def outward(s, R=None):
        """points of the border, direction away from the piece within its surface, and the border edges numbered in these points"""
        R = s.rim() if R is None else R
        i, r = np.unique(R, return_inverse=True)
        r = r.reshape(-1, 2)
        d = unit(s.P[R[:, 1]] - s.P[R[:, 0]])
        b = np.cross(d, (s.N[R[:, 0]] + s.N[R[:, 1]]) / 2)
        o = np.zeros((len(i), 3))
        np.add.at(o, r[:, 0], b), np.add.at(o, r[:, 1], b)
        l = np.linalg.norm(o, axis=1, keepdims=True)
        o = o / np.maximum(l, 1e-9) * np.minimum(2 / np.maximum(l, 1e-9), 1.6)
        return i, o, r

    def layer(s, lo, hi, r=None, lining=0.0, seg=3, where=None):
        """hi above the cloth (number or per point), edge rolled with radius r and closed down to lo; lining: how far the inner side runs back in. where: fn(points) -> which border points get an edge"""
        q = s.copy()
        hi = np.broadcast_to(np.asarray(hi, float), (len(s.P),))
        q.P = s.P + s.N * hi[:, None]
        R = s.rim()
        if where is not None:
            m = where(s.P)
            R = R[m[R].all(1)]
        if not len(R):
            return q
        i, o, e = s.outward(R)
        r = min(.08, .5 * float(np.min(hi - lo))) if r is None else r
        P, N, H = s.P[i], s.N[i], hi[i][:, None]
        rows, nor = [], []
        for a in np.linspace(0, np.pi / 2, seg + 1)[1:]:
            rows.append(P + o * r * np.sin(a) + N * (H - r + r * np.cos(a)))
            nor.append(unit(o * np.sin(a) + N * np.cos(a)))
        if lining:
            for a in np.linspace(0, np.pi / 2, seg + 1):
                rows.append(P + o * r * np.cos(a) + N * (lo + r - r * np.sin(a)))
                nor.append(unit(o * np.cos(a) - N * np.sin(a)))
        else:
            rows.append(P + o * r + N * lo)
            nor.append(o)
        n, m = len(s.P), len(i)
        last = i
        F = []
        for k in range(len(rows)):
            now = n + k * m + np.arange(m)
            F.append(np.stack([last[e[:, 1]] if k else i[e[:, 1]], last[e[:, 0]] if k else i[e[:, 0]], now[e[:, 0]], now[e[:, 1]]], 1))
            last = now
        c = len(rows)
        q.P, q.N = np.concatenate([q.P] + rows), np.concatenate([q.N] + nor)
        if s.W is not None:
            q.W = np.concatenate([s.W] + [s.W[i]] * c)
        if s.uv is not None:
            q.uv = np.concatenate([s.uv] + [s.uv[i]] * c)
        q.A = {a: np.concatenate([b] + [b[i]] * c) for a, b in s.A.items()}
        q.A["rim"] = np.concatenate([np.zeros(n), np.ones(m * c)])
        q.F4 = np.concatenate([s.F4] + F)
        if lining:                                              # the inner side is the cloth's own mesh, so it can never come through
            E = np.concatenate([np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2) for f in (s.F4, s.F3) if len(f)])
            on = np.zeros(n, bool)
            on[i] = True
            near = E[on[E].any(1)]
            for _ in range(max(1, int(round(lining / np.linalg.norm(s.P[near[:, 0]] - s.P[near[:, 1]], axis=1).mean())))):
                k = on[E].any(1)
                on[E[k]] = True
            b, ix = len(q.P), np.cumsum(on) - 1
            q.P, q.N = np.concatenate([q.P, s.P[on] + s.N[on] * lo]), np.concatenate([q.N, -s.N[on]])
            if s.W is not None:
                q.W = np.concatenate([q.W, s.W[on]])
            if s.uv is not None:
                q.uv = np.concatenate([q.uv, s.uv[on]])
            q.A = {a: np.concatenate([v, np.ones(int(on.sum())) if a == "rim" else s.A[a][on]]) for a, v in q.A.items()}
            q.F4 = np.concatenate([q.F4, ix[s.F4[on[s.F4].all(1)]][:, ::-1] + b])
            if len(s.F3):
                q.F3 = np.concatenate([q.F3, ix[s.F3[on[s.F3].all(1)]][:, ::-1] + b])
        return q


def join(L, mat=None):
    """one piece from many with the same attributes"""
    L = [p for p in L if p is not None and len(p.P)]
    o = np.cumsum([0] + [len(p.P) for p in L])
    A = {a: np.concatenate([p.A[a] for p in L]) for a in L[0].A if all(a in p.A for p in L)}
    W = np.concatenate([p.W for p in L]) if all(p.W is not None for p in L) else None
    uv = np.concatenate([p.uv for p in L]) if all(p.uv is not None for p in L) else None
    return Piece(np.concatenate([p.P for p in L]), np.concatenate([p.F4 + k for p, k in zip(L, o)]), np.concatenate([p.F3 + k for p, k in zip(L, o)]), np.concatenate([p.N for p in L]), A, W, mat or L[0].mat, name=L[0].name, uv=uv)


def iso(p, g, eps=1e-4):
    """curves g = 0 on a piece, the longest first"""
    g = np.where(np.abs(g) < eps, eps, np.asarray(g, float))
    T = np.concatenate([p.F4[:, [0, 1, 2]], p.F4[:, [0, 2, 3]], p.F3])
    k = (g[T] < 0).sum(1)
    T, k = T[(k == 1) | (k == 2)], k[(k == 1) | (k == 2)]
    if not len(T):
        return []
    odd = np.where(k == 1, np.argmax(g[T] < 0, 1), np.argmax(g[T] > 0, 1))
    T = np.take_along_axis(T, (odd[:, None] + np.arange(3)) % 3, 1)
    n = len(p.P)
    e = np.concatenate([T[:, [0, 1]], T[:, [0, 2]]])
    u, inv = np.unique(e.min(1).astype(np.int64) * n + e.max(1), return_inverse=True)
    I, J = u // n, u % n
    t = (g[I] / (g[I] - g[J]))[:, None]
    P, N = p.P[I] * (1 - t) + p.P[J] * t, unit(p.N[I] * (1 - t) + p.N[J] * t)
    W = None if p.W is None else p.W[I] * (1 - t) + p.W[J] * t
    a, b = inv[:len(T)], inv[len(T):]
    nb = {}
    for x, y in zip(a, b):
        nb.setdefault(x, []).append(y)
        nb.setdefault(y, []).append(x)
    seen, out = set(), []
    for s in sorted(nb, key=lambda x: len(nb[x])):              # open ends first
        if s in seen:
            continue
        c, x = [s], s
        seen.add(s)
        while True:
            y = [z for z in nb[x] if z not in seen]
            if not y:
                break
            x = y[0]
            seen.add(x)
            c.append(x)
        closed = len(c) > 2 and s in nb[c[-1]] and len(nb[s]) == 2
        c = np.array(c)
        out.append(dict(P=P[c], N=N[c], W=None if W is None else W[c], closed=closed))
    return sorted(out, key=lambda c: -length(c)[-1])


def length(c):
    P = np.concatenate([c["P"], c["P"][:1]]) if c.get("closed") else c["P"]
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def even(c, step=.5, smooth=0, count=None):
    """the same curve with points at equal distances; smooth: how many cm of jitter are ironed out"""
    P, N, W, cl = c["P"], c["N"], c.get("W"), c.get("closed")
    if cl:
        P, N = np.concatenate([P, P[:1]]), np.concatenate([N, N[:1]])
        W = None if W is None else np.concatenate([W, W[:1]])
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = count or max(3, int(round(l[-1] / step)) + (0 if cl else 1))
    x = np.linspace(0, l[-1], n + 1)[:-1] if cl else np.linspace(0, l[-1], n)
    f = lambda A: np.stack([np.interp(x, l, A[:, i]) for i in range(A.shape[1])], 1)
    P, N, W = f(P), f(N), None if W is None else f(W)
    if smooth:
        k = max(1, int(round((smooth / (l[-1] / n)) ** 2)))
        for _ in range(k):
            for A in (P, N):
                a, b = np.roll(A, 1, 0), np.roll(A, -1, 0)
                if not cl:
                    a[0], b[-1] = A[0] * 2 - A[1], A[-1] * 2 - A[-2]
                A[:] = A * .5 + (a + b) * .25
    return dict(P=P, N=unit(N), W=W, closed=cl)


def path(P, N, closed=False, W=None):
    return dict(P=np.asarray(P, float), N=np.broadcast_to(np.asarray(N, float), np.shape(P)).copy(), W=W, closed=closed)


def frames(c):
    P, cl = c["P"], c.get("closed")
    a, b = np.roll(P, 1, 0), np.roll(P, -1, 0)
    if not cl:
        a[0], b[-1] = P[0], P[-1]
    T = unit(b - a)
    N = unit(c["N"] - T * (c["N"] * T).sum(1, keepdims=True))
    return T, N, np.cross(N, T)                                 # along, up, to the left


def sweep(c, S, mat=None, caps=True, scale=None, sides=None):
    """moves a closed outline S (k,2: sideways, up) along a curve"""
    S = np.asarray(S, float)
    T, N, B = frames(c)
    n, k = len(T), len(S)
    f = np.ones((n, 1)) if scale is None else np.asarray(scale, float).reshape(-1, 1)
    X = c["P"][:, None] + B[:, None] * (S[:, 0] * f)[..., None] + N[:, None] * (S[:, 1] * f)[..., None]
    d = np.roll(S, -1, 0) - np.roll(S, 1, 0)
    o = unit(np.stack([d[:, 1], -d[:, 0]], 1))
    if (o * (S - S.mean(0))).sum() < 0:
        o = -o
    M = B[:, None] * o[:, 0][None, :, None] + N[:, None] * o[:, 1][None, :, None]
    i, j = np.meshgrid(np.arange(n if c.get("closed") else n - 1), np.arange(k), indexing="ij")
    a, b = (i + 1) % n, (j + 1) % k
    F = np.stack([i * k + j, a * k + j, a * k + b, i * k + b], -1).reshape(-1, 4)
    q0 = np.cross(X[1, 0] - X[0, 0], X[0, 1] - X[0, 0])
    if (q0 * M[0, 0]).sum() < 0:
        F = F[:, ::-1]
    P, NN = X.reshape(-1, 3), M.reshape(-1, 3)
    W = None if c.get("W") is None else np.repeat(c["W"], k, 0)
    l = length(c)[:n]
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
    A = dict(along=np.repeat(l, k), over=np.tile(u, n))
    F3 = np.zeros((0, 3), int)
    if caps and not c.get("closed"):
        m = len(P)
        P = np.concatenate([P, c["P"][:1] + N[:1] * S[:, 1].mean() * f[0], c["P"][-1:] + N[-1:] * S[:, 1].mean() * f[-1]])
        NN = np.concatenate([NN, -T[:1], T[-1:]])
        r = np.arange(k)
        F3 = np.concatenate([np.stack([np.full(k, m), r, (r + 1) % k], 1), np.stack([np.full(k, m + 1), (n - 1) * k + (r + 1) % k, (n - 1) * k + r], 1)])
        W = None if W is None else np.concatenate([W, c["W"][:1], c["W"][-1:]])
        A = {x: np.concatenate([y, y[:1], y[-1:]]) for x, y in A.items()}
    return Piece(P, F, F3, NN, A, W, mat)


def ring(r, k=8):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 1) * r


def tube(c, r, mat=None, k=8, up=0.0, step=None, twist=0.0, strands=3):
    """a cord on the cloth; twist: turns per cm of a twisted cord of several strands"""
    c = even(c, step or max(.12, r * .8))
    if not twist:
        S = ring(r, k)
        S[:, 1] += up
        return sweep(c, S, mat)
    T, N, B = frames(c)
    l = length(c)[:len(T)]
    L = []
    for i in range(strands):
        a = l * twist * 2 * np.pi + i * 2 * np.pi / strands
        q = dict(c, P=c["P"] + (N * np.cos(a)[:, None] + B * np.sin(a)[:, None]) * r * .52 + N * up)
        L.append(sweep(q, ring(r * .55, 6), mat))
    return join(L, mat)


def band(w, t, r=None, k=3, crown=0.0):
    """outline of a strap: width w, thickness t, edges rounded with r, lying on the cloth"""
    r = min(t * .45, .12) if r is None else r
    q = []
    for cx, cy, a0 in ((w / 2 - r, r, -90), (w / 2 - r, t - r, 0), (-w / 2 + r, t - r, 90), (-w / 2 + r, r, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, k + 1)):
            q.append((cx + r * np.cos(a), cy + r * np.sin(a)))
        if a0 == 0 and w > 1:
            for x in np.linspace(w / 2 - r, -w / 2 + r, 8)[1:-1]:
                q.append((x, t + crown * (1 - (2 * x / w) ** 2)))
    return np.array(q)


def strip(c, w, t, mat=None, up=0.0, step=.4, r=None, crown=0.0, smooth=0):
    c = even(c, step, smooth)
    S = band(w, t, r, crown=crown)
    S[:, 1] += up
    return sweep(c, S, mat)


def stitches(c, mat=None, l=.28, gap=.14, r=.028, off=0.0, up=.0):
    """a row of threads along a curve, off: beside it"""
    c = even(c, (l + gap) / 4)
    T, N, B = frames(c)
    P = c["P"] + B * off + N * up
    n = len(P) // 4
    L = length(c)
    k = np.arange(n) * 4
    a, b = P[k], P[np.minimum(k + 3, len(P) - 1)]
    b = a + unit(b - a) * l
    m = (a + b) / 2 + N[k] * r * 1.2
    a, b = a - N[k] * r * .6, b - N[k] * r * .6
    S = ring(r, 5)
    X, M, F = [], [], []
    for j, (q, sc) in enumerate(((a, .55), (a * .7 + b * .3 + (m - (a + b) / 2) * .85, 1), (a * .3 + b * .7 + (m - (a + b) / 2) * .85, 1), (b, .55))):
        o = B[k][:, None] * S[None, :, :1] + N[k][:, None] * S[None, :, 1:]
        X.append(q[:, None] + o * sc)
        M.append(unit(o))
    X, M = np.stack(X, 1), np.stack(M, 1)                       # (n, 4, 5, 3)
    i, j, h = np.meshgrid(np.arange(n), np.arange(3), np.arange(5), indexing="ij")
    at = lambda j, h: i * 20 + j * 5 + h % 5
    F = np.stack([at(j, h), at(j, h + 1), at(j + 1, h + 1), at(j + 1, h)], -1).reshape(-1, 4)
    W = None if c.get("W") is None else np.repeat(c["W"][k], 20, 0)
    p = Piece(X.reshape(-1, 3), F, None, M.reshape(-1, 3), {}, W, mat)
    return p


def lathe(R, seg=24, mat=None):
    """turned shape from (radius, height) pairs, axis +Z; starts and ends on the axis when the radius is 0"""
    R = np.asarray(R, float)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = np.stack([R[:, 0, None] * np.cos(a), R[:, 0, None] * np.sin(a), np.broadcast_to(R[:, 1, None], (len(R), seg))], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(R) - 1), np.arange(seg), indexing="ij")
    F = np.stack([i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j], -1).reshape(-1, 4)
    p = Piece(P, F[:, ::-1] if R[-1, 1] < R[0, 1] or (R[-1, 1] == R[0, 1] and R[-1, 0] > R[0, 0]) else F, None, None, {}, None, mat)
    # same normals on the axis
    for k in (0, len(R) - 1):
        if R[k, 0] < 1e-6:
            p.N[k * seg:(k + 1) * seg] = unit(p.N[k * seg:(k + 1) * seg].mean(0))
    return p


def place(p, at, up, front=None, W=None, scale=1.0):
    """copies of a small piece (made lying on z = 0) at places on the cloth: at (n,3), up (n,3), front: where its +X looks"""
    at, up = np.atleast_2d(at).astype(float), unit(np.atleast_2d(up))
    n, m = len(at), len(p.P)
    fr = np.broadcast_to(np.asarray((0, 0, 1.0) if front is None else front, float), (n, 3))
    x = unit(fr - up * (fr * up).sum(1, keepdims=True))
    y = np.cross(up, x)
    R = np.stack([x, y, up], -1)                                # (n,3,3)
    P = np.einsum("nij,mj->nmi", R, p.P * scale) + at[:, None]
    N = np.einsum("nij,mj->nmi", R, p.N)
    o = (np.arange(n) * m)[:, None, None]
    A = {a: np.tile(b, (n,) + (1,) * (b.ndim - 1)) for a, b in p.A.items()}
    A["lp"] = np.tile(p.P, (n, 1))
    return Piece(P.reshape(-1, 3), (p.F4[None] + o).reshape(-1, 4), (p.F3[None] + o).reshape(-1, 3), N.reshape(-1, 3), A, None if W is None else np.repeat(np.atleast_2d(W), m, 0), p.mat)


def loft(R, closed=True, mat=None, caps=(False, False)):
    """surface through rings of points (rows, n, 3)"""
    R = np.asarray(R, float)
    m, n = R.shape[:2]
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n if closed else n - 1), indexing="ij")
    b = (j + 1) % n
    F = np.stack([i * n + j, i * n + b, (i + 1) * n + b, (i + 1) * n + j], -1).reshape(-1, 4)
    P, F3 = R.reshape(-1, 3), []
    for k, c in ((0, caps[0]), (m - 1, caps[1])):
        if c:
            x = len(P)
            P = np.concatenate([P, R[k].mean(0, keepdims=True)])
            r = np.arange(n)
            t = np.stack([np.full(n, x), k * n + (r + 1) % n, k * n + r], 1)
            F3.append(t if k == 0 else t[:, ::-1])
    return Piece(P, F, np.concatenate(F3) if F3 else None, None, {}, None, mat)
