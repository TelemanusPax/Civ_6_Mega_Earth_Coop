"""Worn clothes. A garment first falls on the man in the game's rest pose, arms hanging away from the body. Then he moves step by step into the pose in which he is mostly seen; the cloth goes with him,
slides, is squeezed at the elbow and the knee and pulled over the shoulder, and hangs under its full weight. The result is brought back to the rest pose with the weights the game will use, so that in the game
the same folds appear when he stands like that, and nearly the same in every other pose.
  pose = Pose(who, "Musketman_IdleA:0")        from poses/<who>.npz (written by stand.py)
  pose.M(W, t)        matrices (points, 3, 4) of points with weights W after t = 0..1 of the way
  pose.field(f, t)    the distance field f (craft.Dist with .parts) when he stands like that
  wear(shell, W, pose, field, ...)"""
import copy
import functools, hashlib, inspect, os
import numpy as np
import cloth, craft, fit, geo, mh, tangle

BONES = fit.BONES


def _log(R):
    """axis times angle"""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(3)
    return v / n * a


def _exp(v):
    a = np.linalg.norm(v)
    return np.eye(3) if a < 1e-9 else fit.about(v / a, a)


class Pose:
    def __init__(s, who, shot):
        f = os.path.join(mh.POSES, who + ".npz")
        z = np.load(f)
        s.names, s.par, s.rest, s.goal = [str(n) for n in z["names"]], z["parent"], z["rest"].astype(float), z[shot].astype(float)
        s.key = hashlib.md5(s.goal.astype(np.float32).tobytes()).hexdigest()[:12]
        s.T = functools.lru_cache(None)(s._T)

    def _T(s, t):
        """bone matrices (BONES, 4, 4): place in the rest pose -> place after t of the way"""
        W = {}
        for i in range(len(s.names)):
            p = s.par[i]
            a = s.rest[i] if p < 0 else np.linalg.inv(s.rest[p]) @ s.rest[i]
            b = s.goal[i] if p < 0 else np.linalg.inv(s.goal[p]) @ s.goal[i]
            if t >= 1:
                m = b
            else:
                m = np.eye(4)
                m[:3, :3] = a[:3, :3] @ _exp(_log(a[:3, :3].T @ b[:3, :3]) * t)
                m[:3, 3] = a[:3, 3] * (1 - t) + b[:3, 3] * t
            W[i] = m if p < 0 else W[p] @ m
        return np.stack([W[s.names.index(b)] @ np.linalg.inv(s.rest[s.names.index(b)]) for b in BONES])

    def M(s, W, t):
        return np.einsum("nb,bij->nij", fit.four(np.asarray(W, float)), s.T(t)[:, :3])

    def move(s, P, W, t):
        M = s.M(W, t)
        return np.einsum("nij,nj->ni", M[:, :, :3], P) + M[:, :, 3]

    def back(s, P, W, t=1.0):
        """from the pose to the rest pose"""
        M = s.M(W, t)
        return np.einsum("nij,nj->ni", np.linalg.inv(M[:, :, :3]), P - M[:, :, 3])

    def turn(s, D, W, t=1.0):
        """directions: from the rest pose to the pose"""
        d = np.einsum("nij,nj->ni", s.M(W, t)[:, :, :3], D)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def normals(s, p):
        """the outward direction of every point of a piece when the man stands there, brought back to the rest pose. Folds are tighter in the rest pose; thickness and trimmings added along its own normals would turn inside out in them"""
        X = s.move(p.P, p.W, 1.0)
        n = np.zeros((len(X), 3))
        for F in (p.F4, p.F3):
            if len(F):
                k = np.cross(X[F[:, 2]] - X[F[:, 0]], X[F[:, -1]] - X[F[:, 1]]) if F.shape[1] == 4 else np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
                for i in range(3):
                    n[:, i] += np.bincount(F.ravel(), np.repeat(k[:, i], F.shape[1]), len(X))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n = np.einsum("nij,nj->ni", np.linalg.inv(s.M(p.W, 1.0)[:, :, :3]), n)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def field(s, f, t):
        """distance field of the man and all he wears after t of the way. Every part knows its weights (Dist.join(..., W=...))"""
        key = tuple(id(p[0]) for p in f.parts) + (round(t, 4),)
        C = s.__dict__.setdefault("cache", {})
        if key in C:
            return C[key]
        X, Q, W, _ = f.parts[0]
        body = (id(X), round(t, 4))
        g = C.get(body) or craft.Dist(tangle.crooks(s.move(X, W, t), Q, W, BONES), Q, h=f.h, band=5.0, pad=9.0)
        C[body] = g
        dz = s.T(t)[BONES.index("Pelvis")] @ [0, 0, 100.0, 1.0]
        for X, Q, W, fade in f.parts[1:]:
            g = g.join(s.move(X, W, t), Q, fade=None if fade is None else (fade[0] + dz[2] - 100, fade[1] + dz[2] - 100, *fade[2:]))
        if len(f.parts) > 1:
            for k in [k for k in C if len(k) > 2][:-9]:          # big grids: only the last garment's
                del C[k]
            C[key] = g
        return g


def room(field, P, gap, least=.10):
    """where two parts of the body press the cloth between them (inside of the elbow, armpit) there is no room for the usual distance"""
    d, g = field.both(P)
    e = np.maximum(gap - d, 0)
    d2, _ = field.both(P + g * e[:, None])
    tight = (e > 0) & (d2 < gap - .06)
    return np.where(tight, np.clip(.8 * np.maximum(d2, d), least, gap), gap)


def crisp(Y, Q, amount=.6, rounds=9, most=.22, hold=None):
    """folds with sharper backs and deeper valleys: what stands out from the evened surface stands out a little more"""
    n = len(Y)
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]
    mean = lambda v: np.stack([np.bincount(E.ravel(), v[E[:, ::-1], i].ravel(), n) for i in range(v.shape[1])], 1) / deg
    S = Y
    for _ in range(rounds):
        S = .5 * S + .5 * mean(S)
    N = geo.normals(S, Q)
    d = np.clip(((Y - S) * N).sum(1) * amount, -most, most)[:, None]
    d = .5 * d + .5 * mean(d)                                   # no noise between neighbouring threads
    if hold is not None:
        d = d * ~np.asarray(hold, bool)[:, None]
    return Y + N * d


def wear(s, W, pose, field, gap=None, g=1.0, steps=125, last=1000, K=14, mu=None, bend=None, say=True, seed=1, damp=.005, sharp=.6, light=.3, dt=1 / 1300, twins=None):
    """s: tailor.Shell after drop(); W: the weights its points will have; gap, bend, mu: other values than when it fell; g: weight of the cloth (1 = real).
    twins: (points, points) that lie side by side while he stands there: the edges of a slit. In the pose they are kept together, so that the slit is closed, though each edge hangs on a leg of its own and it opens when he walks.
    light: weight and stiffness are both reckoned with this factor: the folds stay the same, but the cloth stretches less (a chain of N links of the length L gives way by N * g * dt^2 / L)"""
    c, a = s.sim
    c = copy.copy(c)
    a = dict(a, grav=(0, 0, -981.0 * g * light), dt=dt)
    if gap is not None:
        a["gap"] = gap
    if mu is not None:
        a["mu"] = mu
    c.bend = np.asarray(c.bend if bend is None else bend, float) * light
    h = hashlib.md5()
    for x in [s.Y, s.X, s.Q, c.fe, c.fd, c.weight, c.bend, c.stretch, c.shear, W, pose.key, K, steps, last, damp] + [a[i] for i in sorted(a)] + [x for p in field.parts for x in p] + list(twins or ()):
        h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
    for f in (craft.SRC, __file__):
        h.update(open(f, "rb").read())
    h.update(inspect.getsource(tangle.crooks).encode())

    def run():
        Y, n = np.array(s.Y, float), len(s.Y)
        full = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
        def close(Y):
            if twins is not None:
                i, j = twins
                M = (Y[i] + Y[j]) / 2
                Y[i], Y[j] = M + (0, .05, 0), M - (0, .05, 0)
            return Y
        o = {k: v for k, v in a.items() if k not in ("gap", "steps", "ramp", "seed", "say", "goal", "hold", "start", "noise", "damp")}
        for k in range(1, K + 1):
            t = k / K
            Y = pose.move(pose.back(Y, W, (k - 1) / K) if k > 1 else Y, W, t)
            F = pose.field(field, t)
            Y = close(c.fall(F, start=close(Y), gap=room(F, Y, full(a["gap"])), steps=steps, ramp=50, damp=damp, noise=.004, seed=seed + k, **o))
        parts = 1 if twins is None else 6
        for k in range(parts):
            Y = close(c.fall(F, start=Y, gap=room(F, Y, full(a["gap"])), steps=last // parts, ramp=1, damp=damp, noise=0.0, seed=seed, say=say and k == parts - 1, **o))
        return Y.astype(np.float32)
    s.Z = mh.keep("worn_" + h.hexdigest()[:16], run).astype(float)          # the cloth in the pose
    s.Z = crisp(s.Z, s.Q, sharp, hold=a.get("fixed")) if sharp else s.Z
    s.Y = pose.back(s.Z, W)
    return s
