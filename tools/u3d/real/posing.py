"""Arms, hands and weapons: poses are worked out from the body, not copied from the game. A weapon is laid where a man would hold it, then the solver moves it by a few cm, shifts and turns both hands on it,
and moves shoulders and elbows until everything is as comfortable as it can be: straight wrists, elbows hanging, shoulders down, no arm inside the coat. The fingers are closed round the thing at the end (grasp.py).
All in cm. A pose is one 4x4 matrix per bone: from the rest pose to the pose (`D`), so nothing depends on the axes of the bones.
  s = Scene(V0, D, wall, thing, hands, G)     D: trunk, head and legs as they stand; wall: Wall(points) = what the arms may not enter; thing: from things.pkl
  s.solve(); s.D, s.fingers, s.G              G: 4x4, thing -> world
Angles in degrees. Wrist: ext(ension, towards the back of the hand), dev(iation, towards the thumb). Forearm: pron(ation) from "thumb up". Shoulder: raise, forward."""
import numpy as np
import fit, geo, grasp, mh
from fit import BONES

U = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
dot = lambda a, b: (a * b).sum(-1)
over = lambda x, a: np.maximum(np.abs(x) - a, 0)
mv = lambda R, p: np.einsum("...ij,...j->...i", R, p)
tr = lambda R: np.swapaxes(R, -1, -2)


def spin(ax, deg):
    """rotation about a unit axis, any number at once"""
    ax, a = np.asarray(ax, float), np.radians(np.asarray(deg, float))
    K = np.zeros(np.broadcast_shapes(ax.shape[:-1], a.shape) + (3, 3))
    x, y, z = ax[..., 0], ax[..., 1], ax[..., 2]
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -z, y, z, -x, -y, x
    return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * (K @ K)


def swing(a, b):
    """shortest turn from direction a to b"""
    a, b = np.broadcast_arrays(U(a), U(b))
    v, c = np.cross(a, b), dot(a, b)
    K = np.zeros(v.shape + (3,))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]
    return np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-6)[..., None, None]


def twist(Q, ax):
    """degrees of a rotation about an axis"""
    w = np.sqrt(np.maximum(1 + Q[..., 0, 0] + Q[..., 1, 1] + Q[..., 2, 2], 1e-9)) / 2
    v = np.stack([Q[..., 2, 1] - Q[..., 1, 2], Q[..., 0, 2] - Q[..., 2, 0], Q[..., 1, 0] - Q[..., 0, 1]], -1) / (4 * w[..., None])
    return np.degrees(2 * np.arctan2(dot(v, ax), w))


def frame(u, a):
    return np.stack([u, a, np.cross(u, a)], -1)


def rigid(R, a, b):
    """4x4: turns about the point a and brings it to b"""
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, np.asarray(b, float) - R @ np.asarray(a, float)
    return M


class Arm:
    """shoulder girdle, upper arm, forearm and hand of one side"""

    def __init__(s, side):
        at = lambda b: fit.at(side + b)
        s.side, s.sg = side, 1 if side == "L" else -1
        s.C, s.S, s.E, s.W = at("Shoulder"), at("Arm"), at("Forearm"), at("Hand")
        s.a, s.b = np.linalg.norm(s.E - s.S), np.linalg.norm(s.W - s.E)
        s.u0, s.f0 = U(s.E - s.S), U(s.W - s.E)
        s.n0 = U(np.cross(s.u0, s.f0))                           # axis of the elbow
        s.H0 = fit.civ()[side + "Hand"][:3, :3]
        s.X0, s.Y0, s.t0 = s.H0[:, 0], s.H0[:, 1], s.H0[:, 2] * s.sg      # along the hand, its back, towards the thumb
        p = -s.Y0 - s.f0 * (-s.Y0 @ s.f0)
        n = s.n0 * s.sg                                          # towards the middle of the body: there the palm looks when the thumb is up
        s.neutral = float(np.degrees(np.arctan2(np.cross(n, U(p)) @ s.f0, n @ U(p)))) * s.sg      # the rest pose against "thumb up"

    def reach(s, rib, W, Dh, phi, up, fwd):
        """n solutions at once. rib: (R, t) of the chest; W: places of the wrist; Dh: turns of the hand against the rest pose; phi: swivel of the elbow (0 = hanging, + outwards); up, fwd: shoulder girdle"""
        Rr, tr_ = rib
        x, z = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        Rc = Rr @ spin(z, -s.sg * np.asarray(fwd)) @ spin(x, s.sg * np.asarray(up))
        S = mv(Rr, s.C) + tr_ + mv(Rc, s.S - s.C)
        v = W - S
        d0 = np.linalg.norm(v, axis=-1)
        d = np.clip(d0, abs(s.a - s.b) + 2.0, (s.a + s.b) * .9985)
        k = U(v)
        q = mv(Rr, np.array([-.25, .30 * s.sg, -1.0]))
        q = U(q - k * dot(q, k)[..., None])
        e = mv(spin(k, s.sg * np.asarray(phi)), q)
        c = (s.a ** 2 - s.b ** 2 + d ** 2) / (2 * d)
        h = np.sqrt(np.maximum(s.a ** 2 - c ** 2, 0))
        E = S + k * c[..., None] + e * h[..., None]
        W1 = S + k * d[..., None]
        u, f = U(E - S), U(W1 - E)
        n = np.cross(e, k)
        Da = frame(u, n) @ frame(s.u0, s.n0).T
        Df = frame(f, n) @ frame(s.f0, s.n0).T
        Ds = swing(mv(Rc, s.u0), u) @ Rc                         # the upper arm without its turn about itself
        tau = twist(Da @ tr(Ds), u)
        Q = tr(Df) @ Dh
        psi = twist(Q, s.f0)
        Sw = tr(spin(s.f0, psi)) @ Q                             # what the wrist does
        X = mv(Sw, s.X0)
        ext, dev = (np.degrees(np.arctan2(dot(X, a), dot(X, s.X0))) for a in (s.Y0, s.t0))
        down = mv(Rr, np.array([0, 0, -1.0]))
        return dict(S=S, E=E, W=W1, Rc=Rc, Da=Da, Ds=Ds, Df=Df, Dh=Dh, u=u, f=f, tau=tau, psi=psi, ext=ext, dev=dev, pron=s.sg * psi + s.neutral, miss=np.abs(d0 - d), bend=np.degrees(np.arccos(np.clip(dot(u, f), -1, 1))),
                    lift=np.degrees(np.arccos(np.clip(dot(u, down), -1, 1))), phi=np.asarray(phi, float), up=np.asarray(up, float), fwd=np.asarray(fwd, float))

    def cost(s, r, lift=16.0, easy=(8.0, -4.0, 15.0), elbow=8.0, stretch=1.0):
        """how uncomfortable. easy: extension, deviation, pronation of a hand at ease; elbow: how far it swings outwards, degrees (0 = it hangs); stretch: 1 = as in a comfortable pose, 1.3 = to the limits of the joints"""
        a = np.clip(.26 * (r["lift"] - 38), -9, 26)             # the shoulder rises with the upper arm, hanging arms let it sink
        g = np.clip(22 * dot(r["u"], np.array([1.0, 0, 0])), -4, 18)
        return (((r["ext"] - easy[0]) / 15) ** 2 + ((r["dev"] - easy[1]) / 11) ** 2 + ((r["pron"] - easy[2]) / 42) ** 2 + ((r["phi"] - elbow) / 30) ** 2 + (np.maximum(r["lift"] - lift, 0) / 30) ** 2
                + ((r["up"] - a) / 4) ** 2 + ((r["fwd"] - g) / 7) ** 2 + (over(r["ext"] - 5, 38 * stretch) / 4) ** 2 + (over(r["dev"] + 5, 18 * stretch) / 3) ** 2 + (over(r["pron"], min(72 * stretch, 86)) / 5) ** 2 + (r["miss"] / .2) ** 2
                + (np.maximum(12 - r["bend"], 0) / 4) ** 2 + (np.maximum(r["bend"] - 128, 0) / 5) ** 2)

    def path(s, r):
        """points down the arm with their radii (sleeve included) for the test against the body"""
        S, E, W, Dh = r["S"], r["E"], r["W"], r["Dh"]
        P, R = [], []
        for t, q in ((.45, 5.9), (.65, 5.7), (.85, 5.4), (1.0, 5.2)):
            P.append(S + (E - S) * t), R.append(q)
        for t, q in ((.2, 5.2), (.4, 5.0), (.6, 4.6), (.8, 4.3), (1.0, 4.1)):
            P.append(E + (W - E) * t), R.append(q)
        X, t = mv(Dh, s.X0), mv(Dh, s.t0)
        for a, b, q in ((5, 0, 3.6), (9, 2, 2.6), (9, -2, 2.6), (12, 0, 2.6)):
            P.append(W + X * a + t * b), R.append(q)
        return np.stack(P, -2), np.array(R)

    def bones(s, r, i=0):
        """the solution number i as matrices"""
        g = {k: np.asarray(v)[i] for k, v in r.items()}
        n, D = s.side, {}
        C1 = g["S"] - g["Rc"] @ (s.S - s.C)
        D[n + "Shoulder"] = rigid(g["Rc"], s.C, C1)
        # the turn of the upper arm about itself is spread along it, that of the hand along the forearm: no wrung skin
        D[n + "Arm"] = rigid(spin(g["u"], .25 * g["tau"]) @ g["Ds"], s.S, g["S"])
        D[n + "ArmTwist01"] = rigid(spin(g["u"], .85 * g["tau"]) @ g["Ds"], s.S, g["S"])
        for b, k in (("Forearm", .12), ("ForearmTwist01", .45), ("ForearmTwist02", .80)):
            D[n + b] = rigid(g["Df"] @ spin(s.f0, k * g["psi"]), s.E, g["E"])
        D[n + "Hand"] = rigid(g["Dh"], s.W, g["W"])
        return D


class Wall:
    """the dressed trunk and legs as seen from their axis: how far out they reach at every height and bearing"""

    def __init__(s, P, z0=2.0, z1=151.0, dz=1.5, n=72, skip=None):
        s.z0, s.dz, s.n = z0, dz, n
        m = int((z1 - z0) / dz)
        P = P[(P[:, 2] > z0) & (P[:, 2] < z0 + m * dz)]
        i = ((P[:, 2] - z0) / dz).astype(int)
        c = P[(P[:, 2] > 95) & (P[:, 2] < 125)]
        s.c = (c[:, :2].max(0) + c[:, :2].min(0)) / 2
        d = P[:, :2] - s.c
        j = np.floor((np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * n).astype(int) % n
        R = np.zeros((m, n))
        np.maximum.at(R, (i, j), np.hypot(d[:, 0], d[:, 1]))
        R = np.maximum.reduce([R] + [np.roll(R, k, 1) for k in (-1, 1)])
        R = np.maximum.reduce([R, R[np.r_[0, 0:m - 1]], R[np.r_[1:m, m - 1]]])
        s.R = R

    def gap(s, P, r=0.0):
        """distance of balls to the wall, negative inside"""
        k = (P[..., 2] - s.z0) / s.dz
        i = np.clip(k.astype(int), 0, len(s.R) - 1)
        d = P[..., :2] - s.c
        t = np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) % 1 * s.n
        j = np.floor(t).astype(int) % s.n
        g = np.hypot(d[..., 0], d[..., 1]) - s.R[i, j]
        return np.where((k < 0) | (k > len(s.R)), 50.0, g * .92 - r)


class Grip:
    """a hand round the handle of a thing. axis: number of the thing's axis that runs along the handle, towards the thumb; base: where the hand lies seen from the handle, over: where `round` turns it to (both in the thing's space);
    along (cm), round, slant (angle between handle and fingers): (best, how loose, lowest, highest)"""
    deep = 9.6

    def __init__(s, side, thing, axis=0, along=(0, 1.0, -2, 2), round_=(0, 14, -40, 40), slant=(72, 10, 45, 95), base=(0, -1, 0), over=(0, 0, 1), flip=False, wide=11.0):
        s.side, s.sg, s.axis, s.flip = side, 1 if side == "L" else -1, axis, -1 if flip else 1
        s.free = dict(along=along, round=round_, slant=slant)
        s.base, s.over, s.wide = np.array(base, float), np.array(over, float), wide
        s.dots, s.o = thing["dots"], [i for i in range(3) if i != axis]
        s.lo, s.hi = along[2] - 4, along[3] + 4
        z = np.arange(s.lo, s.hi + .1, 1.0)
        A = np.radians(np.arange(0, 360, 10.0))
        D = np.stack([np.cos(A), np.sin(A)], 1)
        s.z, s.mid, s.sup = z, [], []
        for c in z:
            q = s.dots[np.abs(s.dots[:, axis] - c) < 1.2][:, s.o]
            q = q[np.abs(q - np.median(q, 0)).max(1) < 5.5]
            m = (q.max(0) + q.min(0)) / 2
            s.mid.append(m), s.sup.append(((q - m) @ D.T).max(0))
        s.mid, s.sup = np.array(s.mid), np.array(s.sup)
        s.mid = np.stack([np.convolve(np.pad(m, 2, "edge"), [.1, .2, .4, .2, .1], "valid") for m in s.mid.T], 1)
        s.palm = 1.9                                            # from the middle of the hand to its palm; measured by the real grasp afterwards
        s.off = np.zeros(3)

    def lay(s, along, round_, slant):
        """(turn of the hand, place of the wrist) in the thing's space"""
        along = np.asarray(along, float)
        C, T = np.zeros(along.shape + (3,)), np.zeros(along.shape + (3,))
        C[..., s.axis] = along
        T[..., s.axis] = 1.0
        for k, o in enumerate(s.o):
            C[..., o] = np.interp(along, s.z, s.mid[:, k])
            T[..., o] = np.interp(along + 3, s.z, s.mid[:, k]) / 6 - np.interp(along - 3, s.z, s.mid[:, k]) / 6
        a = U(T) * s.flip
        r = np.radians(np.asarray(round_, float))[..., None]
        Y = s.base * np.cos(r) + s.over * np.sin(r)
        Y = U(Y - a * dot(Y, a)[..., None])
        b = np.cross(Y, a) * s.sg
        q = np.radians(np.asarray(slant, float))[..., None]
        X = a * np.cos(q) + b * np.sin(q)
        H = np.stack([X, Y, np.cross(X, Y)], -1)
        y = Y[..., s.o]
        g = np.degrees(np.arctan2(y[..., 1], y[..., 0])) % 360 / 10
        i, j = np.clip(np.round(along - s.lo).astype(int), 0, len(s.z) - 1), np.floor(g).astype(int) % 36
        w = g - np.floor(g)
        rad = s.sup[i, j] * (1 - w) + s.sup[i, (j + 1) % 36] * w
        q = np.stack([np.full(along.shape, s.deep), -(rad + s.palm), np.zeros(along.shape)], -1) + s.off
        return H, C - mv(H, q)

    def close(s, hand, x, say=True):
        """closes the fingers for one solution (along, round, slant) and learns from it how thick the palm really is"""
        H, w = s.lay(*[np.array([v], float) for v in x])
        C = np.zeros(3)
        C[s.axis] = x[0]
        near = s.dots[np.abs(s.dots[:, s.axis] - x[0]) < s.wide + 1]
        m = [np.interp(x[0], s.z, s.mid[:, k]) for k in (0, 1)]
        near = near[(np.abs(near[:, s.o] - m) < 5.5).all(1)]
        C[s.o] = m
        D = grasp.handle(near, s.axis, x[0] - s.wide, x[0] + s.wide)
        C[s.o] = D.mid(x[0])
        g = grasp.grasp(hand, D, H[0].T, at=C, say=say)
        p = -g["T"][:3, :3].T @ g["T"][:3, 3]                    # the wrist in the thing's space
        s.off = s.off - H[0].T @ (p - w[0])
        g["wrist"] = (g["T"][:3, :3].T, p)
        return g


def evolve(f, x0, s0, lo, hi, rounds=220, pop=36, seed=1):
    """searches the lowest f (many points at once) with a cloud that learns its shape (CMA-ES)"""
    rng = np.random.default_rng(seed)
    n = len(x0)
    mu = pop // 2
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    me = 1 / (w ** 2).sum()
    cs, cc = (me + 2) / (n + me + 5), (4 + me / n) / (n + 4 + 2 * me / n)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    ds = 1 + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sig, C, ps, pc = np.zeros(n), 1.0, np.eye(n), np.zeros(n), np.zeros(n)
    x0, s0, lo, hi = (np.asarray(v, float) for v in (x0, s0, lo, hi))
    best, xb = np.inf, x0.copy()
    for g in range(rounds):
        L, B = np.linalg.eigh(C)
        L = np.sqrt(np.maximum(L, 1e-12))
        z = rng.standard_normal((pop, n))
        y = z * L @ B.T
        X = x0 + (m + sig * y) * s0
        Xc = np.clip(X, lo, hi)
        v = f(Xc) + (((X - Xc) / s0) ** 2).sum(1)
        o = np.argsort(v)
        if v[o[0]] < best:
            best, xb = v[o[0]], Xc[o[0]].copy()
        yw = w @ y[o[:mu]]
        m = m + sig * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / L))
        h = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * me) * yw
        C = (1 - c1 - cm) * C + c1 * (np.outer(pc, pc) + (1 - h) * cc * (2 - cc) * C) + cm * (y[o[:mu]].T * w) @ y[o[:mu]]
        sig *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
        if sig * L.max() < 1e-4:
            break
    return xb, best


class Scene:
    """V0: unbent body; D: {bone: 4x4} of trunk, head and legs; wall: Wall; thing: from things.pkl or None; hands: {"L": Grip(...) or dict(at=(x, y, z) of the wrist, to=(direction of the fingers), thumb=(direction), loose=(cm, degrees), bends=fit.REST)};
    G: 4x4 where the thing should be; loose: (cm forwards, sideways, up), (degrees about x, y, z of the world) by which it may be moved; ground: its lowest point stands on the floor of this height"""

    def __init__(s, V0, D, wall, hands, thing=None, G=None, loose=((3, 3, 3), (5, 5, 5)), ground=None, clear=1.2, lift=16.0, easy=None, elbow=None, stretch=1.0, more=None):
        s.V0, s.D, s.wall, s.hands, s.thing, s.G0, s.ground, s.clear, s.lift, s.more = V0, dict(D), wall, hands, thing, None if G is None else np.array(G, float), ground, clear, lift, more
        s.easy, s.elbow, s.stretch = easy or {}, elbow or {}, stretch
        s.arms = {k: Arm(k) for k in hands}
        s.rib = D["Ribcage"][:3, :3], D["Ribcage"][:3, 3]
        s.var = []                                              # (name, best, spread, lowest, highest)
        if s.G0 is not None:
            for i, a in enumerate("xyz"):
                if not (a == "z" and ground is not None):
                    s.var.append(("p" + a, 0, loose[0][i], -4 * loose[0][i], 4 * loose[0][i]))
            for i, a in enumerate("xyz"):
                s.var.append(("r" + a, 0, loose[1][i], -4 * loose[1][i], 4 * loose[1][i]))
            c = thing["core"]
            q = [c[np.argsort(c @ d)[-6:]] for d in U(np.random.default_rng(0).standard_normal((90, 3)))]
            s.ends = np.unique(np.concatenate(q), axis=0)        # the outermost points: enough to find the lowest one
            s.solid = c[np.random.default_rng(1).permutation(len(c))[:160]]
        for k, h in hands.items():
            if isinstance(h, Grip):
                for n in ("along", "round", "slant"):
                    b, l, lo, hi = h.free[n]
                    s.var.append((k + n, b, l, lo, hi))
            else:
                l = h.get("loose", (2.0, 8.0))
                s.var += [(k + "w" + a, 0, l[0], -4 * l[0], 4 * l[0]) for a in "xyz"] + [(k + "h" + a, 0, l[1], -4 * l[1], 4 * l[1]) for a in "xyz"]
            s.var += [(k + "phi", s.elbow.get(k, 8.0), 25, -70, 100), (k + "up", -4, 5, -12, 32), (k + "fwd", 0, 7, -14, 30)]
        s.held = {}                                             # fixed after the fingers are closed

    def look(s, X):
        """all solutions X (n, variables) -> dict of arms, the thing's places, cost"""
        n = len(X)
        g = {v[0]: X[:, i] for i, v in enumerate(s.var)}
        c, out = np.zeros(n), {}
        if s.G0 is not None:
            Rg = spin([0, 0, 1.0], g["rz"]) @ spin([0, 1.0, 0], g["ry"]) @ spin([1.0, 0, 0], g["rx"]) @ s.G0[:3, :3]
            tg = s.G0[:3, 3] + np.stack([g["px"], g["py"], g.get("pz", np.zeros(n))], 1)
            if s.ground is not None:
                tg[:, 2] = s.ground - (Rg[:, 2, :] @ s.ends.T).min(1)
            out["Rg"], out["tg"] = Rg, tg
            for v in s.var:
                if v[0][0] in "pr" and len(v[0]) == 2:
                    c += (g[v[0]] / v[2]) ** 2
            w = s.wall.gap(np.einsum("nij,pj->npi", Rg, s.solid) + tg[:, None])
            c += (np.maximum(s.clear - w, 0).max(1) / .4) ** 2
        for k, h in s.hands.items():
            A = s.arms[k]
            if isinstance(h, Grip):
                if k in s.held:
                    H, p = (np.broadcast_to(q, (n,) + q.shape) for q in s.held[k]["wrist"])
                else:
                    H, p = h.lay(g[k + "along"], g[k + "round"], g[k + "slant"])
                    for m in ("along", "round", "slant"):
                        c += ((g[k + m] - h.free[m][0]) / h.free[m][1]) ** 2
                Dh = Rg @ H @ A.H0.T
                W = mv(Rg, p) + tg
            else:
                x = U(np.array(h["to"], float))
                t = np.array(h["thumb"], float)
                t = U(t - x * (x @ t))
                H = np.stack([x, np.cross(t * A.sg, x), t * A.sg], -1)
                Dh = spin([0, 0, 1.0], g[k + "hz"]) @ spin([0, 1.0, 0], g[k + "hy"]) @ spin([1.0, 0, 0], g[k + "hx"]) @ H @ A.H0.T
                W = np.array(h["at"], float) + np.stack([g[k + "w" + a] for a in "xyz"], 1)
                l = h.get("loose", (2.0, 8.0))
                c += sum((g[k + "w" + a] / l[0]) ** 2 + (g[k + "h" + a] / l[1]) ** 2 for a in "xyz")
            r = A.reach(s.rib, W, Dh, g[k + "phi"], g[k + "up"], g[k + "fwd"])
            c += A.cost(r, s.lift, s.easy.get(k, (8.0, -4.0, 15.0)), s.elbow.get(k, 8.0), s.stretch)
            P, q = A.path(r)
            w = s.wall.gap(P, q)
            if isinstance(h, Grip):                             # the hand itself may touch: it lies on the thing that keeps its distance
                w[:, -4:] += 1.5
            c += (np.maximum(.3 - w, 0) ** 2).sum(1) / .5
            r["gap"] = w.min(1)
            out[k] = r
        if s.more is not None:
            c += s.more(out, s.wall)
        out["cost"] = c
        return out

    def search(s, tries=4, rounds=260, start=None):
        x0, sp, lo, hi = (np.array([v[i] for v in s.var], float) for i in (1, 2, 3, 4))
        R = [evolve(lambda X: s.look(X)["cost"], x0 if start is None else start, sp * (.8 if start is None else .3), lo, hi, rounds, seed=k + 1) for k in range(tries)]
        return min(R, key=lambda r: r[1])

    def solve(s, say=True, tries=4):
        x, c = s.search(tries)
        s.close = {}
        for k, h in s.hands.items():                            # the fingers are closed round the thing; the real hand lies a little differently than reckoned
            if isinstance(h, Grip):
                v = [x[[q[0] for q in s.var].index(k + m)] for m in ("along", "round", "slant")]
                s.held[k] = h.close(grasp.Hand(s.V0, k), v, say)
        if s.held:
            x, c = s.search(2, 200, x)
        s.x, s.cost = x, c
        o = s.look(x[None])
        for k, A in s.arms.items():
            s.D.update(A.bones(o[k]))
        s.G = None
        if s.G0 is not None:
            s.G = np.eye(4)
            s.G[:3, :3], s.G[:3, 3] = o["Rg"][0], o["tg"][0]
        s.fingers = {}
        for k, h in s.hands.items():
            b = s.held[k]["bends"] if k in s.held else h.get("bends", fit.REST)
            H = np.eye(4)
            H[:3, :3], H[:3, 3] = s.arms[k].H0, s.arms[k].W
            for n, T in grasp.Hand(s.V0, k).turns(b).items():
                s.fingers[n] = s.D[k + "Hand"] @ H @ T @ np.linalg.inv(H)
        if say:
            v = {q[0]: round(float(y), 1) for q, y in zip(s.var, x)}
            print("  cost %.2f" % c, {k: q for k, q in v.items() if k[0] in "pr" or k[1:] in ("along", "round", "slant") or k[1] in "wh"})
            for k in s.arms:
                r = {m: float(np.asarray(q)[0]) for m, q in o[k].items() if np.asarray(q).ndim == 1}
                print("   %s: shoulder raise %.0f forward %.0f | upper arm %.0f from hanging, turned %.0f | elbow %.0f, swivel %.0f | forearm pronation %.0f | wrist ext %.0f dev %.0f | nearest to the body %.1f, miss %.2f | hand at %s" % (
                    k, r["up"], r["fwd"], r["lift"], r["tau"], r["bend"], r["phi"], r["pron"], r["ext"], r["dev"], r["gap"], r["miss"], o[k]["W"][0].round(1)))
        return s
