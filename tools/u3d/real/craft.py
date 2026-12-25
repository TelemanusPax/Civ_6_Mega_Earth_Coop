"""The compiled tools of craft.cpp for numpy. bin/ holds the library ready for use; after a change of craft.cpp it is built by itself with the C++ compiler of Visual Studio (python craft.py puts the new one into bin/).
  nearest(P, T, Q)  -> triangle, weights of its corners, distance      rays(P, T, O, D) -> the same along rays (triangle -1: nothing hit)
  Dist(P, Q, h)     -> signed distance field with .d(X) and .both(X)   drape(...)       -> see cloth.py"""
import ctypes as C, glob, hashlib, os, subprocess, sys, time
import numpy as np
import mh

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "craft.cpp")
NAME = "craft_%s.dll" % hashlib.md5(open(SRC, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:10]        # one file per version of the source: builds that run side by side never replace a library in use
READY, DLL = os.path.join(HERE, "bin", NAME), os.path.join(mh.OUT, "bin", NAME)
THREADS = max(2, (os.cpu_count() or 8) - 4)


def build(out=DLL):
    sys.path.insert(0, os.path.join(HERE, ".."))
    import where
    v = where.vcvars()
    if not v:
        raise RuntimeError("craft.cpp was changed and has to be compiled: install the C++ tools of Visual Studio (Build Tools, workload \"Desktop development with C++\") or set VCVARS")
    d, t = os.path.dirname(out), "tmp%d" % os.getpid()
    os.makedirs(d, exist_ok=True)
    r = subprocess.run('cmd /c ""%s" >nul && cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /EHsc /MT /LD "%s" /Fo:%s.obj /Fe:%s.dll"' % (v, SRC, t, t), cwd=d, capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    try:
        os.replace(os.path.join(d, t + ".dll"), out)
    except PermissionError:                                     # another build was quicker and already uses the same library
        if not os.path.exists(out):
            raise
    for f in glob.glob(os.path.join(d, t + ".*")) + [x for x in glob.glob(os.path.join(d, "craft*.*")) if x != out]:
        try:
            os.remove(f)
        except OSError:
            pass


def lib():
    if not hasattr(lib, "x"):
        if not os.path.exists(READY) and not os.path.exists(DLL):
            build()
        try:
            lib.x = C.CDLL(READY if os.path.exists(READY) else DLL)
        except FileNotFoundError:
            raise RuntimeError("Windows lacks vcomp140.dll: install the Microsoft Visual C++ Redistributable (x64), https://aka.ms/vs/17/release/vc_redist.x64.exe") from None
    return lib.x


F, I = np.float32, np.int32


def a(x, t, shape=None):
    x = np.ascontiguousarray(x, t)
    return x if shape is None else x.reshape(shape)


def p(x):
    return x.ctypes.data_as(C.c_void_p)


def tris(Q):
    Q = np.asarray(Q)
    return Q if Q.shape[1] == 3 else np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def nearest(P, T, Q, far=1e4):
    P, T, Q = a(P, F), a(tris(T), I), a(Q, F)
    t, w, d = np.empty(len(Q), I), np.empty((len(Q), 3), F), np.empty(len(Q), F)
    lib().nearest(p(P), p(T), len(T), p(Q), len(Q), C.c_float(far), p(t), p(w), p(d), THREADS)
    return t, w, d


def rays(P, T, O, D, far=1e4):
    P, T, O = a(P, F), a(tris(T), I), a(O, F)
    D = a(np.broadcast_to(D, O.shape), F)
    t, w, d = np.empty(len(O), I), np.empty((len(O), 3), F), np.empty(len(O), F)
    lib().rays(p(P), p(T), len(T), p(O), p(D), len(O), C.c_float(far), p(t), p(w), p(d), THREADS)
    return t, w, d


def sided(X, Q):
    """(triangles, 7, 3): what is "outside" at each triangle's face, its three edges and its three corners, weighted by angle, so that the sign of the distance is right at sharp edges too.
    Nothing on the rim of an open surface: beyond its edge everything counts as outside"""
    T = np.asarray(tris(Q)).astype(np.int64)
    P = np.asarray(X, float)[T]
    e = P[:, [1, 2, 0]] - P
    n = np.cross(e[:, 0], -e[:, 2])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    e /= np.maximum(np.linalg.norm(e, axis=2, keepdims=True), 1e-20)
    w = np.arccos(np.clip(-(e * e[:, [2, 0, 1]]).sum(2), -1, 1))    # angle at each corner
    add = lambda i, v, m: np.stack([np.bincount(i, v[:, c], m) for c in range(3)], 1)
    V = add(T.ravel(), (n[:, None] * w[..., None]).reshape(-1, 3), len(X))
    a_, b_ = T.ravel(), T[:, [1, 2, 0]].ravel()
    u, k, c = np.unique(np.minimum(a_, b_) * len(X) + np.maximum(a_, b_), return_inverse=True, return_counts=True)
    k = k.ravel()
    E = add(k, np.repeat(n, 3, 0), len(u))
    r = u[c == 1]
    E[c == 1] = 0
    V[r // len(X)], V[r % len(X)] = 0, 0
    return np.concatenate([n[:, None], E[k].reshape(-1, 3, 3), V[T]], 1)


def parts(T, n):
    """number of the connected part for every point"""
    l = np.arange(n)
    while True:
        m = l[T].min(1)
        k = l.copy()
        for i in range(3):
            np.minimum.at(k, T[:, i], m)
        np.minimum.at(k, l[T].ravel(), np.repeat(m, 3))
        k = k[k]
        if (k == l).all():
            return l
        l = k


class Dist:
    """signed distance to a mesh (negative inside), exact up to `band` cm"""

    def __init__(s, X, Q, h=.4, band=4.0, pad=6.0, box=None, W=None):
        X = np.asarray(X, float)
        s.parts = [(X, np.asarray(Q), W, None)]                 # what it was made of, with the weights of the bones: worn.py moves it into another pose
        u = np.unique(Q)
        lo, hi = (X[u].min(0) - pad, X[u].max(0) + pad) if box is None else (np.array(box[0], float), np.array(box[1], float))
        s.h, s.org, s.dim = float(h), a(lo, F), a(np.ceil((hi - lo) / h).astype(int) + 1, I)
        T = a(tris(Q), I)
        N = a(sided(X, Q), F)
        s.D = np.empty(tuple(s.dim), F)
        lib().sdf(p(a(X, F)), p(N), p(T), len(T), p(s.dim), p(s.org), C.c_float(h), C.c_float(band), p(s.D), THREADS)

    def join(s, X, Q, band=4.0, fade=None, W=None):
        """adds another surface: the nearer one counts. Each connected part is measured by itself and only near it: an open mesh cannot tell inside from outside far away.
        fade=(z0, z1): between these heights the surface counts less and less, above z1 not at all (the top of trousers under a coat would be a ledge on which the cloth catches);
        fade=(z0, z1, gone): gone 0..1 per point of the surface does the same along any other line (padding that thins out down the sleeve)"""
        o = Dist.__new__(Dist)
        o.h, o.org, o.dim = s.h, s.org, s.dim
        X = np.asarray(X, float)
        if W is None and s.parts[0][2] is not None:             # goes with the nearest place of the body
            t, w, _ = nearest(s.parts[0][0], s.parts[0][1], X, 40.0)
            W = (s.parts[0][2][tris(s.parts[0][1])[np.maximum(t, 0)]] * w[..., None]).sum(1)
        o.parts = s.parts + [(X, np.asarray(Q), W, fade)]
        T, N, P = a(tris(Q), I), a(sided(X, Q), F), a(X, F)
        o.D = s.D.copy()
        l = parts(T, len(X))[T[:, 0]]
        n = np.bincount(l)
        big = np.nonzero(n)[0]
        big = big[np.argsort(-n[big])]
        for c in big[:12]:
            t, m = a(T[l == c], I), a(N[l == c], F)
            u = X[np.unique(t)]
            i0 = np.clip(np.floor((u.min(0) - band - s.org) / s.h).astype(int), 0, s.dim - 2)
            i1 = np.clip(np.ceil((u.max(0) + band - s.org) / s.h).astype(int) + 1, i0 + 2, s.dim)
            D, dim, org = np.empty(tuple(i1 - i0), F), a(i1 - i0, I), a(s.org + i0 * s.h, F)
            lib().sdf(p(P), p(m), p(t), len(t), p(dim), p(org), C.c_float(s.h), C.c_float(band), p(D), THREADS)
            j0 = np.clip(np.floor((u.min(0) - .5 - org) / s.h).astype(int), 0, dim)
            j1 = np.clip(np.ceil((u.max(0) + .5 - org) / s.h).astype(int) + 1, 0, dim)
            far = np.ones(D.shape, bool)
            far[j0[0]:j1[0], j0[1]:j1[1], j0[2]:j1[2]] = False
            D[far & (D < 0)] = band
            if fade is not None:
                z = org[2] + s.h * np.arange(dim[2])
                t_ = np.clip((z - fade[0]) / (fade[1] - fade[0]), 0, 1)
                D = np.minimum(D + (band * t_ * t_ * (3 - 2 * t_)).astype(F), np.where(t_ < 1, 1e3, band).astype(F))
                if len(fade) > 2:
                    g = np.asarray(fade[2], float)
                    f = t[(g[t] > .001).any(1)]                  # only round the faces that thin out; left and right by themselves
                    for q in (f[X[f][:, :, 1].mean(1) > 0], f[X[f][:, :, 1].mean(1) <= 0]):
                        if not len(q):
                            continue
                        v = X[np.unique(q)]
                        a0, a1 = np.clip(((v.min(0) - band - org) / s.h).astype(int), 0, dim), np.clip(((v.max(0) + band - org) / s.h).astype(int) + 2, 0, dim)
                        G = np.stack(np.meshgrid(*[org[c] + s.h * np.arange(a0[c], a1[c]) for c in range(3)], indexing="ij"), -1).reshape(-1, 3)
                        e, w, _ = nearest(P, t, G)
                        m_ = (g[t[np.maximum(e, 0)]] * w).sum(1).clip(0, 1).reshape(a1 - a0)
                        b_ = tuple(slice(x, y) for x, y in zip(a0, a1))
                        D[b_] = np.where(m_ > .97, band, np.minimum(D[b_] + band * m_, band))
            k = tuple(slice(x, y) for x, y in zip(i0, i1))
            o.D[k] = np.minimum(o.D[k], D)
        return o

    def both(s, P):
        Q = a(P, F)
        d, g = np.empty(len(Q), F), np.empty((len(Q), 3), F)
        lib().sample(p(s.D), p(s.dim), p(s.org), C.c_float(s.h), p(Q), len(Q), p(d), p(g), THREADS)
        return d.astype(float), g.astype(float)

    def d(s, P):
        return s.both(P)[0]


def drape(X, W, X0, D, La, Lb, Dk, B, Bw, Bk, goal, gk, field, gmin, gmax, gpull, mu, self_=.4, every=12, steps=1000, ramp=400, dt=1 / 900, grav=(0, 0, -981), damp=.004, vmax=150, layer=None, threads=None):
    n = len(X)
    full = lambda v, t=F: a(np.broadcast_to(np.asarray(v, t), (n,)), t)
    X = np.array(X, F, order="C")
    keep = [a(W, F), a(X0, F), a(D, I), a(La, F), a(Lb, F), a(Dk, F), a(B, I), a(Bw, F), a(Bk, F), a(goal, F), full(gk), full(gmin), full(gmax), full(gpull), full(mu), full(0 if layer is None else layer, I), a(np.broadcast_to(np.asarray(grav, F), (n, 3)), F)]
    W, X0, D, La, Lb, Dk, B, Bw, Bk, goal, gk, gmin, gmax, gpull, mu, layer, grav = keep
    st = np.zeros(4, F)
    f = C.c_float
    lib().drape(n, p(X), p(W), p(X0), len(D), p(D), p(La), p(Lb), p(Dk), len(B), p(B), p(Bw), p(Bk), p(goal), p(gk), p(field.D), p(field.dim), p(field.org), f(field.h), p(gmin), p(gmax), p(gpull), p(mu),
                f(self_), every, p(layer), steps, ramp, f(dt), p(grav), f(damp), f(vmax), threads or THREADS, p(st))
    return X.astype(float), st


if __name__ == "__main__":
    build(READY)
    print(READY)
