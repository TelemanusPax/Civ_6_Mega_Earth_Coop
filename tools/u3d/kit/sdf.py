"""Sculpting with distance fields: add and carve soft shapes, then take the skin as a mesh.
s = Sculpt(); s.ball(c, r); s.cap(a, b, ra, rb, k=.1); s.ell(c, (rx, ry, rz), R); s.cut_...; part = s.mesh(h)
k = softness of the blend (0 = hard edge). sym=True mirrors in Y."""
import numpy as np
from .core import Part


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    k = k * 1.6
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k / 6


def smax(a, b, k):
    return -smin(-a, -b, k)


class Sculpt:
    def __init__(self, sym=False):
        self.ops, self.sym = [], sym
        self.lo, self.hi = np.full(3, 1e9), np.full(3, -1e9)

    def add(self, fn, k=0.05, mode="add", box=None, reach=None):
        """fn(P (n,3)) -> distance. box (lo, hi): only looked at near there"""
        self.ops.append((mode, k, fn, box))
        if mode == "add" and box is not None:
            self.lo, self.hi = np.minimum(self.lo, box[0]), np.maximum(self.hi, box[1])
            if self.sym:
                self.lo[1] = min(self.lo[1], -box[1][1])
                self.hi[1] = max(self.hi[1], -box[0][1])
        return self

    def ball(self, c, r, k=0.05, mode="add"):
        c = np.asarray(c, float)
        return self.add(lambda P: np.linalg.norm(P - c, axis=1) - r, k, mode, (c - r, c + r))

    def ell(self, c, r, k=0.05, R=None, mode="add"):
        """ellipsoid with half axes r, turned by the 3x3 matrix R"""
        c, r = np.asarray(c, float), np.asarray(r, float)
        R = np.eye(3) if R is None else np.asarray(R, float)

        def fn(P):
            q = (P - c) @ R
            a = np.linalg.norm(q / r, axis=1)
            b = np.linalg.norm(q / (r * r), axis=1)
            return a * (a - 1) / np.maximum(b, 1e-9)
        e = np.sqrt(((R * r) ** 2).sum(1))
        return self.add(fn, k, mode, (c - e, c + e))

    def cap(self, a, b, ra, rb=None, k=0.05, mode="add", flat=None):
        """capsule from a to b, radius ra to rb. flat=(direction, factor): squashed across that direction"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        rb = ra if rb is None else rb
        d = b - a
        L2 = max(d @ d, 1e-12)
        F = None
        if flat is not None:
            n = np.asarray(flat[0], float)
            n = n / np.linalg.norm(n)
            F = np.eye(3) + (1 / flat[1] - 1) * np.outer(n, n)

        def fn(P):
            q = P - a
            t = np.clip(q @ d / L2, 0, 1)
            e = q - t[:, None] * d
            r = ra + (rb - ra) * t
            if F is None:
                return np.linalg.norm(e, axis=1) - r
            g = np.linalg.norm(e @ F, axis=1)
            return (g - r) * np.where(g > 1e-9, np.linalg.norm(e, axis=1) / np.maximum(g, 1e-9), 1)
        m = max(ra, rb)
        return self.add(fn, k, mode, (np.minimum(a, b) - m, np.maximum(a, b) + m))

    def line(self, P, r, k=0.05, mode="add", flat=None):
        """chain of capsules through points with radii"""
        r = np.broadcast_to(np.asarray(r, float), (len(P),))
        P = np.asarray(P, float)
        A, B, ra, rb = P[:-1], P[1:], r[:-1], r[1:]
        F = None
        if flat is not None:
            n = np.asarray(flat[0], float)
            n = n / np.linalg.norm(n)
            F = np.eye(3) + (1 / flat[1] - 1) * np.outer(n, n)

        def fn(Q):
            best = np.full(len(Q), 1e9)
            for a, b, x, y in zip(A, B, ra, rb):
                d = b - a
                q = Q - a
                t = np.clip(q @ d / max(d @ d, 1e-12), 0, 1)
                e = q - t[:, None] * d
                g = np.linalg.norm(e if F is None else e @ F, axis=1)
                w = g - (x + (y - x) * t)
                if F is not None:
                    w = w * np.where(g > 1e-9, np.linalg.norm(e, axis=1) / np.maximum(g, 1e-9), 1)
                best = np.minimum(best, w)
            return best
        m = r.max()
        return self.add(fn, k, mode, (P.min(0) - m, P.max(0) + m))

    def box(self, c, half, k=0.05, R=None, round=0.0, mode="add"):
        c, half = np.asarray(c, float), np.asarray(half, float) - round
        R = np.eye(3) if R is None else np.asarray(R, float)

        def fn(P):
            q = np.abs((P - c) @ R) - half
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - round
        e = np.sqrt(((R * (half + round)) ** 2).sum(1)) + round
        return self.add(fn, k, mode, (c - e, c + e))

    def cut(self, kind, *a, k=0.05, **kw):
        """carves: s.cut('ball', c, r, k=.05)"""
        return getattr(self, kind)(*a, k=k, mode="cut", **kw)

    def warp(self, fn):
        """everything added so far is seen through fn(P) -> P (moves space)"""
        self.ops.append(("warp", 0, fn, None))
        return self

    def bump(self, fn):
        """fn(P) -> height added to the surface so far"""
        self.ops.append(("bump", 0, fn, None))
        return self

    def __call__(self, P):
        P = np.asarray(P, float)
        # warps act on what came before them: evaluate recursively from the last one
        for i in range(len(self.ops) - 1, -1, -1):
            if self.ops[i][0] == "warp":
                d = self._run(self.ops[:i], self.ops[i][2](P.copy()))
                return self._run(self.ops[i + 1:], P, d)
        return self._run(self.ops, P)

    def _run(self, ops, P, d=None):
        for i in range(len(ops) - 1, -1, -1):
            if ops[i][0] == "warp":
                d = self._run(ops[:i], ops[i][2](P.copy()), d)
                ops = ops[i + 1:]
                break
        Q = P * (1, 0, 1) + np.abs(P) * (0, 1, 0) if self.sym else P
        d = np.full(len(P), 1e3) if d is None else d
        ks = [o[1] if o[0] in ("add", "cut") else 0 for o in ops]
        for i, (mode, k, fn, bb) in enumerate(ops):
            if mode == "bump":
                d = d - fn(P)
                continue
            if bb is not None and len(P) > 64:
                far = np.maximum(np.maximum(bb[0] - Q, Q - bb[1]), 0)
                gap = np.sqrt((far ** 2).sum(1))
                m = gap < 1.7 * max(ks[i:]) + .1                # later blends reach this far
                if not m.any():
                    if mode == "add":
                        d = np.minimum(d, gap)
                    continue
                if not m.all():
                    e = fn(Q[m])
                    if mode == "add":
                        dd = np.minimum(d, gap)
                        dd[m] = smin(d[m], e, k)
                        d = dd
                    else:
                        d = d.copy()
                        d[m] = smax(d[m], -e, k)
                    continue
            e = fn(Q)
            d = smin(d, e, k) if mode == "add" else smax(d, -e, k)
        return d

    def grad(self, P, e=1e-3):
        return grad(self, P, e)

    def mesh(self, h=0.05, lo=None, hi=None, mat="skin", snap=2, iso=0.0):
        """surface at voxel size h (quads); snap: rounds that pull the points exactly onto the surface"""
        lo = (self.lo if lo is None else np.asarray(lo, float)) - 3 * h
        hi = (self.hi if hi is None else np.asarray(hi, float)) + 3 * h
        fn = self if iso == 0 else (lambda P: self(P) - iso)
        return mesh_of(fn, h, lo, hi, mat, snap)


def grad(fn, P, e=1e-3):
    """outward direction of any distance function"""
    g = np.stack([fn(P + np.eye(3)[i] * e) - fn(P - np.eye(3)[i] * e) for i in range(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def mesh_of(fn, h, lo, hi, mat="skin", snap=1):
    """the surface fn = 0 of any distance function as quads"""
    v, f = skin(fn, lo, hi, h)
    for _ in range(snap):
        v = v - grad(fn, v, h * .2) * np.clip(fn(v), -h, h)[:, None]
    return Part(v, f, mat=mat)


def skin(fn, lo, hi, h, block=16):
    """surface nets: fn (distance) -> vertices, quads. Works block by block, only where the surface passes."""
    lo = np.asarray(lo, float)
    n = np.ceil((np.asarray(hi, float) - lo) / h).astype(int) + 1
    ci = np.stack(np.meshgrid(*[np.arange(k) for k in (n + block - 1) // block], indexing="ij"), -1).reshape(-1, 3)
    F = np.full(tuple(n + 1), 1.0, np.float32)
    while True:                                                 # smaller and smaller blocks, only where the surface can pass
        cc = lo + (ci + .5) * block * h
        d = np.concatenate([fn(c) for c in np.array_split(cc, max(1, len(cc) // 40000))])
        near = np.abs(d) < block * h * (1.5 if block > 4 else 1.25)
        for a, b, c in ci[~near & (d < 0)] * block:             # solid inside
            F[a:a + block, b:b + block, c:c + block] = -1
        ci = ci[near]
        if block <= 4:
            break
        block //= 2
        ci = (ci[:, None] * 2 + np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])[None]).reshape(-1, 3)
        ci = ci[(ci * block < n).all(1)]
    o = np.stack(np.meshgrid(*[np.arange(block)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for part in np.array_split(ci, max(1, len(ci) * block ** 3 // 200000)):
        if not len(part):
            continue
        ix = (part[:, None] * block + o[None]).reshape(-1, 3)
        ix = ix[(ix < n).all(1)]
        F[ix[:, 0], ix[:, 1], ix[:, 2]] = fn(lo + ix * h)
    # cells with a sign change get one vertex at the mean of their edge crossings
    I = F < 0
    c = np.zeros(tuple(n), bool)
    s = np.zeros(tuple(n), np.uint8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                s += I[i:i + n[0], j:j + n[1], k:k + n[2]]
    c = (s > 0) & (s < 8)
    cell = np.stack(np.nonzero(c), 1)
    idx = np.full(tuple(n), -1, int)
    idx[c] = np.arange(len(cell))
    cor = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    val = np.stack([F[cell[:, 0] + a, cell[:, 1] + b, cell[:, 2] + e] for a, b, e in cor], 1).astype(float)
    acc, cnt = np.zeros((len(cell), 3)), np.zeros(len(cell))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(cor[a] - cor[b]).sum() == 1:
                x, y = val[:, a], val[:, b]
                m = (x < 0) != (y < 0)
                t = np.where(m, x / np.where(m, x - y, 1), 0)
                acc += np.where(m[:, None], cor[a] + (cor[b] - cor[a]) * t[:, None], 0)
                cnt += m
    v = lo + (cell + acc / np.maximum(cnt, 1)[:, None]) * h
    q = []
    for ax in range(3):
        b, e = (ax + 1) % 3, (ax + 2) % 3
        sl = [slice(0, n[i]) for i in range(3)]
        A = I[tuple(sl)]
        sl[ax] = slice(1, n[ax] + 1)
        B = I[tuple(sl)]
        p = np.stack(np.nonzero(A != B), 1)
        p = p[(p[:, b] > 0) & (p[:, e] > 0)]
        eb, ee = np.eye(3, dtype=int)[b], np.eye(3, dtype=int)[e]
        g = lambda z: idx[z[:, 0], z[:, 1], z[:, 2]]
        fq = np.stack([g(p - eb - ee), g(p - ee), g(p), g(p - eb)], 1)
        inside = A[p[:, 0], p[:, 1], p[:, 2]]
        fq[~inside] = fq[~inside][:, ::-1]
        q.append(fq[(fq >= 0).all(1)])
    return v, np.concatenate(q)
