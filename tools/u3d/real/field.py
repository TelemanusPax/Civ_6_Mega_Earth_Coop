"""Distance to a body for every place round it: keeps hair and cloth outside. Built once per body in a second or two."""
import numpy as np
import geo


class Field:
    """d(P): signed distance in cm (negative inside), n(P): outward direction. X, Q: closed or open mesh; h: grid step; pad: how far round the body"""

    def __init__(s, X, Q, h=.5, pad=4.0, box=None):
        N = geo.normals(X, Q)
        # points: corners and middles of the faces
        P = np.concatenate([X[np.unique(Q)], X[Q].mean(1)])
        fn = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]])
        M = np.concatenate([N[np.unique(Q)], fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)])
        lo, hi = (P.min(0) - pad, P.max(0) + pad) if box is None else (np.array(box[0], float), np.array(box[1], float))
        k = ((P > lo - pad) & (P < hi + pad)).all(1)
        P, M = P[k], M[k]
        s.lo, s.h = lo, h
        s.shape = tuple(np.ceil((hi - lo) / h).astype(int) + 1)
        near = np.full(s.shape, -1, np.int32)
        ijk = np.clip(np.round((P - lo) / h).astype(int), 0, np.array(s.shape) - 1)
        near[tuple(ijk.T)] = np.arange(len(P))
        G = np.stack(np.meshgrid(*[np.arange(n) for n in s.shape], indexing="ij"), -1) * h + lo

        def dist(i):
            return np.where(i >= 0, ((G - P[np.maximum(i, 0)]) ** 2).sum(-1), 1e9)
        best = dist(near)
        j = 2 ** int(np.ceil(np.log2(max(s.shape)))) // 2
        steps = []
        while j >= 1:
            steps.append(j)
            j //= 2
        for j in steps + [2, 1]:                                # jump flooding: neighbours hand on their nearest point
            for ax in range(3):
                for sg in (-j, j):
                    c = np.full_like(near, -1)
                    a, b = [slice(None)] * 3, [slice(None)] * 3
                    if j < s.shape[ax]:
                        a[ax], b[ax] = (slice(j, None), slice(None, -j)) if sg > 0 else (slice(None, -j), slice(j, None))
                        c[tuple(a)] = near[tuple(b)]
                    e = dist(c)
                    m = e < best
                    near[m], best[m] = c[m], e[m]
        i = np.maximum(near, 0)
        D = G - P[i]
        r = np.sqrt(best)
        side = (D * M[i]).sum(-1)
        close = np.clip(1 - r / (1.6 * h), 0, 1)                # near the skin the plane of the skin counts, further away the distance
        s.D = (np.where(side < 0, -1, 1) * r * (1 - close) + side * close).astype(np.float32)
        s.grad = np.stack(np.gradient(s.D, h), -1).astype(np.float32)

    def _w(s, P):
        q = (np.asarray(P, float) - s.lo) / s.h
        q = np.clip(q, 0, np.array(s.shape) - 1.001)
        i = q.astype(int)
        return i, q - i

    def _get(s, A, i, f):
        r = 0
        for c in range(8):
            o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1])
            w = np.prod(np.where(o, f, 1 - f), -1)
            v = A[i[..., 0] + o[0], i[..., 1] + o[1], i[..., 2] + o[2]]
            r = r + (w[..., None] * v if v.ndim > w.ndim else w * v)
        return r

    def d(s, P):
        return s._get(s.D, *s._w(P))

    def n(s, P):
        return geo.unit(s._get(s.grad, *s._w(P)))

    def both(s, P):
        i, f = s._w(P)
        return s._get(s.D, i, f), geo.unit(s._get(s.grad, i, f))
