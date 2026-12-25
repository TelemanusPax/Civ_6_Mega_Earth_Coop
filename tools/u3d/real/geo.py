"""Smooth surfaces from coarse quads, in numpy. One topology serves all people: what is measured or painted once fits every body.
  S = Surface(F, nv, level)       F: quads (n,4)
  X = S.up(V)                     values of the coarse points -> values of the fine points (Catmull-Clark, any number of columns)
  S.at(f, s, t, X)                value at a place on the surface: face number and position in the face 0..1
  S.quads, S.uv(corner values)    the fine mesh and its texture coordinates"""
import numpy as np


class Level:
    def __init__(s, F, nv):
        n = len(F)
        s.F, s.nv = F, nv
        a, b = F, np.roll(F, -1, 1)
        e = np.stack([np.minimum(a, b), np.maximum(a, b)], -1).reshape(-1, 2)
        k, s.fe = np.unique(e[:, 0].astype(np.int64) * nv + e[:, 1], return_inverse=True)
        s.fe = s.fe.reshape(n, 4)
        s.E = np.stack([k // nv, k % nv], 1)
        ne = len(s.E)
        cnt = np.bincount(s.fe.ravel(), minlength=ne)
        s.bd = cnt == 1
        s.ecnt = cnt
        s.vf = np.bincount(F.ravel(), minlength=nv)                                  # faces round a point
        s.ve = np.bincount(s.E.ravel(), minlength=nv)
        s.bv = np.zeros(nv, bool)
        s.bv[s.E[s.bd].ravel()] = True
        eo, fo = nv, nv + ne
        fi = fo + np.arange(n)
        c = [np.stack([F[:, i], eo + s.fe[:, i], fi, eo + s.fe[:, i - 1]], 1) for i in range(4)]
        s.child = np.stack(c, 1).reshape(-1, 4)                                     # children of face f: 4f .. 4f+3
        s.n2 = nv + ne + n

    def up(s, X):
        X = np.asarray(X, np.float64)
        one = X.ndim == 1
        X = X[:, None] if one else X
        d = X.shape[1]
        fp = X[s.F].mean(1)
        ne = len(s.E)
        add = lambda idx, val, n: np.stack([np.bincount(idx, val[:, j], n) for j in range(d)], 1)
        mid = X[s.E].mean(1)
        ef = add(s.fe.ravel(), np.repeat(fp, 4, 0), ne) / np.maximum(s.ecnt, 1)[:, None]
        ep = np.where(s.bd[:, None], mid, (mid + ef) / 2)
        n = np.maximum(s.vf, 1)[:, None]
        Fv = add(s.F.ravel(), np.repeat(fp, 4, 0), s.nv) / n
        Rv = add(s.E.ravel(), np.repeat(mid, 2, 0), s.nv) / np.maximum(s.ve, 1)[:, None]
        vp = (Fv + 2 * Rv + (n - 3) * X) / n
        if s.bd.any():
            b = s.E[s.bd]
            m = add(b.ravel(), np.repeat(X[b].mean(1), 2, 0), s.nv) / 2
            vp = np.where(s.bv[:, None], (m + X) / 2, vp)
        r = np.concatenate([vp, ep, fp])
        return r[:, 0] if one else r


class Surface:
    def __init__(s, F, nv, level=2):
        s.F, s.nv, s.level = np.asarray(F), nv, level
        s.levels, f, n = [], s.F, nv
        st = np.broadcast_to(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), (len(f), 4, 2)).copy()
        for _ in range(level):
            l = Level(f, n)
            s.levels.append(l)
            f, n = l.child, l.n2
            m, c = (st + np.roll(st, -1, 1)) / 2, st.mean(1)
            st = np.stack([np.stack([st[:, i], m[:, i], c, m[:, i - 1]], 1) for i in range(4)], 1).reshape(-1, 4, 2)
        s.quads, s.n, s.st = f, n, st
        s.m = 2 ** level
        s.face = np.repeat(np.arange(len(s.F)), 4 ** level)
        ij = np.rint(st * s.m).astype(int)
        s.grid = np.zeros((len(s.F), s.m + 1, s.m + 1), int)
        s.grid[s.face[:, None], ij[..., 0], ij[..., 1]] = f

    def up(s, X):
        for l in s.levels:
            X = l.up(X)
        return X

    def uv(s, C):
        """linear values from the four corners of every coarse face (nf,4,k) -> per corner of the fine quads (n,4,k)"""
        C = np.asarray(C)[s.face][:, None]
        a, b = s.st[..., 0:1], s.st[..., 1:2]
        return C[..., 0, :] * (1 - a) * (1 - b) + C[..., 1, :] * a * (1 - b) + C[..., 2, :] * a * b + C[..., 3, :] * (1 - a) * b

    def at(s, f, a, b, X):
        x, y = np.clip(np.asarray(a) * s.m, 0, s.m - 1e-6), np.clip(np.asarray(b) * s.m, 0, s.m - 1e-6)
        i, j = x.astype(int), y.astype(int)
        u, v = x - i, y - j
        g = s.grid
        w = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]
        k = [g[f, i, j], g[f, i + 1, j], g[f, i + 1, j + 1], g[f, i, j + 1]]
        if X.ndim > 1:
            w = [q[..., None] for q in w]
        return sum(q * X[z] for q, z in zip(w, k))


def normals(V, Q):
    k = Q.shape[1]
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]]) if k == 4 else np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]])
    r = np.stack([np.bincount(Q.ravel(), np.repeat(n[:, i], k), len(V)) for i in range(3)], 1)
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ortho(S, V, view="front", box=(-12, 12, 145, 178), px=60, over=2):
    """picture plane of a surface without Blender: for every pixel the face number, the place in it and the depth. box = left, right, low, high in cm of the picture (front: y, z; left: x, z)"""
    X = V
    w, h = int((box[1] - box[0]) * px), int((box[3] - box[2]) * px)
    N = normals(X, S.quads)
    if view == "front":
        U, D, sgn = X[:, 1], X[:, 0], 1
    elif view == "back":
        U, D, sgn = X[:, 1], -X[:, 0], 1
    elif view == "left":                                        # seen from the person's left side
        U, D, sgn = X[:, 0], X[:, 1], 1
    elif view == "top":
        U, D, sgn = X[:, 1], X[:, 2], 1
    W = X[:, 2] if view != "top" else X[:, 0]
    F, A, B, ID = [], [], [], []
    size = np.abs(np.stack([U[S.quads], W[S.quads]], -1) - np.stack([U[S.quads], W[S.quads]], -1)[:, :1]).max((1, 2)) * px
    n = np.clip(np.ceil(size * over), 1, 64).astype(int)
    mid = np.stack([U[S.quads].mean(1), W[S.quads].mean(1)], 1)
    ok = (mid[:, 0] > box[0] - 1) & (mid[:, 0] < box[1] + 1) & (mid[:, 1] > box[2] - 1) & (mid[:, 1] < box[3] + 1)
    best = np.full(w * h, -1e9)
    face, sa, sb = np.full(w * h, -1), np.zeros(w * h), np.zeros(w * h)
    for k in np.unique(n[ok]):
        q = np.nonzero(ok & (n == k))[0]
        g = (np.arange(k) + .5) / k
        a, b = [z.ravel() for z in np.meshgrid(g, g, indexing="ij")]
        w4 = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 0)
        for c in np.array_split(q, max(1, len(q) * k * k // 4000000)):
            Q = S.quads[c]
            u, v, d = [(z[Q] @ w4).ravel() for z in (U, W, D)]
            st = np.einsum("fcd,ck->fkd", S.st[c], w4).reshape(-1, 2)
            i, j = np.floor((u - box[0]) * px).astype(int), np.floor((box[3] - v) * px).astype(int)
            z = (i >= 0) & (i < w) & (j >= 0) & (j < h)
            p, d, st, f = (j * w + i)[z], d[z], st[z], np.repeat(S.face[c], k * k)[z]
            o = np.argsort(d, kind="stable")
            p, d, st, f = p[o], d[o], st[o], f[o]
            up = d > best[p]
            p, d, st, f = p[up], d[up], st[up], f[up]
            best[p], face[p], sa[p], sb[p] = d, f, st[:, 0], st[:, 1]              # the last one written is the nearest
    sh = (h, w)
    return dict(face=face.reshape(sh), s=sa.reshape(sh), t=sb.reshape(sh), depth=best.reshape(sh), box=box, px=px, N=N)


def shade(S, V, view="front", box=(-12, 12, 145, 178), px=60, light=(.55, -.45, .7), grid=1.0, name=None, X=None, marks=(), wire=False):
    """clay picture with a centimetre grid, without Blender"""
    from PIL import Image, ImageDraw
    R = ortho(S, V, view, box, px)
    m = R["face"] >= 0
    n = np.zeros(m.shape + (3,))
    n[m] = unit(S.at(R["face"][m], R["s"][m], R["t"][m], R["N"]))
    if view == "left":
        light = (light[0], abs(light[1]) + .5, light[2])
    if view == "back":
        light = (-light[0], light[1], light[2])
    L = unit(light)
    c = np.clip(n @ L, 0, 1) * .75 + .2 * (.5 + .5 * n[..., 2]) + .05
    c = np.where(m, c, .25)
    im = np.repeat((np.clip(c, 0, 1) ** (1 / 1.8) * 255)[..., None], 3, 2)
    if X is not None:                                           # a colour (r,g,b) or one mask of the fine points
        q = np.zeros(m.shape + (3,))
        z = S.at(R["face"][m], R["s"][m], R["t"][m], X if X.ndim > 1 else np.stack([X, X * 0, 1 - X], 1))
        q[m] = z
        im = im * (.35 + .65 * q)
    if wire:
        e = np.minimum(np.minimum(R["s"], 1 - R["s"]), np.minimum(R["t"], 1 - R["t"]))
        im[m & (e < .03)] = im[m & (e < .03)] * .55
    im = Image.fromarray(im.astype(np.uint8))
    d = ImageDraw.Draw(im)
    if grid:
        for x in np.arange(np.ceil(box[0] / grid) * grid, box[1], grid):
            k = (x - box[0]) * px
            d.line([(k, 0), (k, im.size[1])], fill=(210, 60, 40) if abs(x % 5) < 1e-6 else (120, 90, 70), width=1)
            d.text((k + 2, 2), "%g" % x, fill=(255, 255, 0))
        for z in np.arange(np.ceil(box[2] / grid) * grid, box[3], grid):
            k = (box[3] - z) * px
            d.line([(0, k), (im.size[0], k)], fill=(210, 60, 40) if abs(z % 5) < 1e-6 else (120, 90, 70), width=1)
            d.text((2, k + 1), "%g" % z, fill=(255, 255, 0))
    for p in marks:
        x, y = (p[0] - box[0]) * px, (box[3] - p[1]) * px
        d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(0, 255, 255))
    if name:
        im.save(name)
    return im
