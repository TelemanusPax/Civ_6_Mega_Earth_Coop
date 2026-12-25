"""Patterns: garments that many people share, cut to measure and dropped by physics. Heights in cm on the standing man (knee 51, hip joint 89, belt about 108, shoulder 146).
  t = trousers(man, shoes, ...)      -> Fall: t.piece (fine cloth with weights), t.solid (points, faces: what the next garment lies on)
  c = coat(man, [t], hem=, belt=, ...)
Settings are always the same few: room (cm of air), long / wide (surplus cloth), folds (how strong), bend (stiffness: 90 shirt, 200 uniform cloth, 600 thick wool, 2500 leather)."""
import numpy as np
import craft, geo, sew, tailor
from tailor import *
from gear import *
from gear import _grid


class Fall:
    def __init__(s, shell, piece, tube=False):
        s.shell, s.piece, s.tube = shell, piece, tube           # tube: all its open ends are ends of legs or sleeves, however crumpled
        if shell.man.pose is not None and piece.W is not None:
            piece.N = shell.man.pose.normals(piece)

    def solid(s, low=0.0, high=1e3):
        """what the next garment falls on, between two heights"""
        q = s.shell.Y[s.shell.Q][..., 2]
        k = (q.min(1) > low) & (q.max(1) < high)
        return plugged(s.shell.Y, s.shell.Q[k], 9.0 if s.tube else .16)

    def weights(s, P, T):
        """weights of the points of solid(): the plugs go with the ends they close"""
        W = getattr(s.shell, "Wn", None)
        if W is None:
            return None
        out = np.zeros((len(P), W.shape[1]))
        out[:len(W)] = W
        for i in range(len(W), len(P)):
            r = np.unique(T[(T == i).any(1)])
            out[i] = W[r[r < len(W)]].mean(0)
        return out


def plugged(X, Q, flat=.16):
    """closes the open ends of a garment (legs, sleeves, waist), so that what is worn over it cannot slip inside: -> (points, triangles)"""
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)])
    n = len(X)
    k, m = E[:, 0].astype(np.int64) * n + E[:, 1], E[:, 1].astype(np.int64) * n + E[:, 0]
    nx = {}
    for a, b in E[~np.isin(k, m)]:
        nx.setdefault(int(a), int(b))
    T, P, seen = [craft.tris(Q)], [X], set()
    for a in list(nx):
        r = []
        while a in nx and a not in seen:
            seen.add(a)
            r.append(a)
            a = nx[a]
        if len(r) < 12 or a != r[0]:
            continue
        i = np.array(r)
        c = X[i].mean(0)
        w = np.linalg.svd(X[i] - c, full_matrices=False)[1]
        if w[2] > flat * w[1]:                                  # hems with slits and open fronts are no ends of a tube
            continue
        T.append(np.stack([np.roll(i, -1), i, np.full(len(i), n + len(P) - 1)], 1))
        P.append(c[None])
    return np.concatenate(P), np.concatenate(T).astype(Q.dtype)


def hull(man, things, low=2.0, high=100.0, n=96, dz=.5, full=84.0):
    """one smooth closed surface round each leg with all it wears (boots, breeches that hang over them): long skirts fall on this, not into the gaps between. things: Falls or finished pieces -> (points, triangles, heights between which it fades out over the hips: if it ended at once, its upper edge would show as a line of dents across the skirt)"""
    P = np.concatenate([t.shell.Y if isinstance(t, Fall) else t.P for t in things])
    z = np.arange(low, high, dz)
    X, T, k0 = [], [], 0
    for s, sg in (("L", 1), ("R", -1)):
        J = np.array([man.J[s + b] for b in ("Foot", "Shin", "Leg")])
        cx, cy = np.interp(z, J[:, 2], J[:, 0]), np.interp(z, J[:, 2], J[:, 1])
        p = P[(P[:, 1] * sg > 0) & (P[:, 2] > low) & (P[:, 2] < high)]
        i = np.clip(((p[:, 2] - low) / dz).astype(int), 0, len(z) - 1)
        d = p[:, :2] - np.stack([np.interp(p[:, 2], J[:, 2], J[:, 0]), np.interp(p[:, 2], J[:, 2], J[:, 1])], 1)
        j = np.floor((np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * n).astype(int) % n
        R = np.zeros((len(z), n))
        np.maximum.at(R, (i, j), np.hypot(d[:, 0], d[:, 1]))
        for r in R:                                             # gaps between points
            g = r > 0
            if g.sum() > 5 and not g.all():
                a = np.nonzero(g)[0]
                r[~g] = np.interp(np.nonzero(~g)[0], np.concatenate([a - n, a, a + n]), np.tile(r[a], 3))
        R = np.maximum(R, np.maximum(np.roll(R, 1, 0), np.roll(R, -1, 0)) * (np.arange(len(z)) % (len(z) - 1) > 0)[:, None])
        S = R.copy()
        for _ in range(3):
            S = .5 * S + .125 * (np.roll(S, 1, 1) + np.roll(S, -1, 1) + S[np.r_[0, 0:len(z) - 1]] + S[np.r_[1:len(z), len(z) - 1]])
        R = np.maximum(S, R - .15)
        a = (np.arange(n) + .5) / n * 2 * np.pi
        Q = np.stack([cx[:, None] + R * np.cos(a), cy[:, None] + R * np.sin(a), np.repeat(z[:, None], n, 1)], -1).reshape(-1, 3)
        u, v = np.meshgrid(np.arange(len(z) - 1), np.arange(n), indexing="ij")
        q = np.stack([u * n + v, u * n + (v + 1) % n, (u + 1) * n + (v + 1) % n, (u + 1) * n + v], -1).reshape(-1, 4)
        V, t = plugged(Q, q, 9.0)
        X.append(V), T.append(t + k0)
        k0 += len(V)
    return np.concatenate(X), np.concatenate(T), (full, high - 2)


def drum(things, low=22.0, high=110.0, n=128, dz=.6, x0=2.0, soft=4):
    """one smooth closed surface round everything below the waist (a long skirt or robe with its slits closed): aprons and chaps fall on this. -> (points, triangles, heights between which it fades out at the top)"""
    P = np.concatenate([t.shell.Y[t.shell.fine["arm"] < .3] if isinstance(t, Fall) else t.P[t.A["arm"] < .3] if "arm" in t.A else t.P for t in things])
    z = np.arange(low, high, dz)
    p = P[(P[:, 2] > low) & (P[:, 2] < high)]
    i = np.clip(((p[:, 2] - low) / dz).astype(int), 0, len(z) - 1)
    j = np.floor((np.arctan2(p[:, 1], p[:, 0] - x0) / (2 * np.pi) % 1) * n).astype(int) % n
    R = np.zeros((len(z), n))
    np.maximum.at(R, (i, j), np.hypot(p[:, 0] - x0, p[:, 1]))
    for r in R:
        g = r > 0
        if g.sum() > 5 and not g.all():
            a = np.nonzero(g)[0]
            r[~g] = np.interp(np.nonzero(~g)[0], np.concatenate([a - n, a, a + n]), np.tile(r[a], 3))
    for _ in range(soft):
        S = .5 * R + .125 * (np.roll(R, 1, 1) + np.roll(R, -1, 1) + R[np.r_[0, 0:len(z) - 1]] + R[np.r_[1:len(z), len(z) - 1]])
        R = np.maximum(S, R - .12)
    a = (np.arange(n) + .5) / n * 2 * np.pi
    d = np.stack([np.cos(a), np.sin(a)], 1)
    for k, r in enumerate(R):                                   # what hangs over folds is held by their crests: every section is taut like a thread round it
        q = r[:, None] * d
        o = np.lexsort((q[:, 1], q[:, 0]))
        H = []
        for ix in (o, o[::-1]):
            h = []
            for i in ix:
                while len(h) > 1 and (q[h[-1], 0] - q[h[-2], 0]) * (q[i, 1] - q[h[-1], 1]) - (q[h[-1], 1] - q[h[-2], 1]) * (q[i, 0] - q[h[-1], 0]) <= 0:
                    h.pop()
                h.append(i)
            H += h[:-1]
        H = np.array(H)
        A, e = q[H], np.roll(q[H], -1, 0) - q[H]
        N = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)      # sides of the taut thread: outer normal and distance
        c = d @ N.T
        R[k] = np.where(c > 1e-6, (N * A).sum(1) / np.maximum(c, 1e-6), 1e3).min(1)
    for _ in range(8):
        R = .5 * R + .25 * (R[np.r_[0, 0:len(z) - 1]] + R[np.r_[1:len(z), len(z) - 1]])
    X = np.stack([x0 + R * np.cos(a), R * np.sin(a), np.repeat(z[:, None], n, 1)], -1).reshape(-1, 3)
    u, v = np.meshgrid(np.arange(len(z) - 1), np.arange(n), indexing="ij")
    q = np.stack([u * n + v, u * n + (v + 1) % n, (u + 1) * n + (v + 1) % n, (u + 1) * n + v], -1).reshape(-1, 4)
    V, T = plugged(X, q, 9.0)
    return V, T, (high - 9.0, high - 1.5)


def below(man, things, top=None, low=0.0, field=None):
    """distance field of the man with everything he already wears: Falls, (points, faces) or finished boots. top: height of the belt or waist line; the upper ends of trousers and skirts fade out below it, so that they are no ledge"""
    f = field or man.field
    for t in things:
        if isinstance(t, Fall):
            P, T = t.solid(low=low)
            f = f.join(P, T, fade=None if top is None else (top - 11, top - 1), W=t.weights(P, T))
        elif len(t) == 3:
            f = f.join(t[0], t[1], fade=t[2])
        elif t[0][:, 2].max() < 30:                             # low shoes: their upper edge is no ledge either
            h = t[0][:, 2].max()
            f = f.join(*t, fade=(h - 4.5, h - .4))
        else:
            f = f.join(*t)
    return f


def outseam(p, w=0.0):
    """distance to the seam down the outer side of the legs"""
    x = p.A["x0"]
    ax = np.interp(x[:, 2], [14, 51, 89, 100], [1.5, 3.3, 2.0, 1.0])
    out = (np.abs(x[:, 1]) > np.interp(x[:, 2], [14, 51, 89], [16, 12.5, 9])) | (x[:, 2] > 92)
    return np.where(out, np.abs(x[:, 0] - ax), 9.0) - w


def straight(s, man, hem=7.4, top=78.0, forward=1.6, n=48):
    """cuts trouser legs straight: from the thigh to a hem of the radius `hem` the cloth runs in straight lines, it does not follow the hollow of the knee and the calf. forward: cm by which the hem's middle lies in front of the ankle"""
    X = s.X.copy()
    for sd, sg in (("L", 1), ("R", -1)):
        i = np.nonzero((X[:, 1] * sg > 0) & (X[:, 2] < top))[0]
        P = X[i]
        r = P[P[:, 2] > top - 5]
        c0 = (r[:, :2].max(0) + r[:, :2].min(0)) / 2
        c1 = man.J[sd + "Foot"][:2] + (forward, 0)
        z1 = 8.0
        t = np.clip((top - P[:, 2]) / (top - z1), 0, 1.1)
        c = c0 + (c1 - c0) * t[:, None]
        d = P[:, :2] - c
        a, R = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
        k = np.nonzero(P[:, 2] > top - 5)[0]
        b = np.floor((a[k] / (2 * np.pi) % 1) * n).astype(int) % n
        T = np.array([np.mean(R[k][b == j]) if (b == j).any() else np.nan for j in range(n)])
        g = np.isnan(T)
        T[g] = np.interp(np.nonzero(g)[0], np.nonzero(~g)[0], T[~g], period=n)
        for _ in range(4):
            T = .5 * T + .25 * (np.roll(T, 1) + np.roll(T, -1))
        Rt = np.interp(a % (2 * np.pi), (np.arange(n) + .5) / n * 2 * np.pi, T, period=2 * np.pi)
        want = Rt * (1 - t) + hem * t
        want = np.maximum(want, R) * step(t, 0, .06) + R * (1 - step(t, 0, .06))
        X[i, :2] = c + d * (want / np.maximum(R, 1e-6))[:, None]
    s.X = X
    s.x0 = X.copy()
    return s


def trousers(man, over=(), top=107, hem=7.6, room=1.0, calf=2.0, folds=1.0, bend=190, g=.36, mat=None, flare=-.02, stack=.05, seed=11, up=1, pull=.3, steps=1400, name="trousers", foot=.85, cut=None):
    """straight trouser legs that break over the shoe. room: at the thigh, calf: below the knee; stack: surplus length above the shoe; foot: how much the lowest hand's breadth moves with the shoe; cut: radius of a straight cut hem"""
    s = man.shell("trousers", top=top, leg=14, hem=hem, flare=flare)
    f = below(man, over)
    s.form(lambda a, P: .40 + room * step(P[:, 2], 100, 84) + (calf - room) * step(P[:, 2], 62, 36), 45)                # the skin alone: the edge of a shoe would push the cloth upwards
    if cut:
        straight(s, man, cut)
    X = s.X
    h = X[:, 2]
    n, n2 = noise(X, 8, seed), noise(X, 5, seed + 6)
    if cut:
        long = .006 + folds * (stack * bump(h, 14, 8) * np.clip(1 + 1.1 * n, 0, 3) + .02 * bump(h, 50, 9) * (1 + n2) + .05 * bump(h, 82, 6) * step(X[:, 0], -2, 4))
    else:
        long = .02 + folds * (stack * bump(h, 13, 9) * np.clip(1 + 1.3 * n, 0, 3) + .05 * bump(h, 50, 9) * (1 + n2) + .07 * bump(h, 82, 6) * step(X[:, 0], -2, 4) + .05 * bump(h, 33, 9) * np.clip(1 + 2 * n2, 0, 3))
    wide = (.03 + .05 * folds * noise(X, 11, seed + 1)) * step(h, 101, 92) * (.4 if cut else 1.0)
    if cut:                                                     # the hem is turned up and sewn: stiffer, no frill
        e = h - np.where(X[:, 1] > 0, *(np.array([h[(X[:, 1] * q > 0)].min() for q in (1, -1)]))) - 3.5 * step(X[:, 0] - man.J["LFoot"][0], -2, 6)
        bend = bend * (1 + 9 * step(e, 4.0, 1.5))
        wide = wide * step(e, 1, 9)
    s.drop(field=f, gap=.22, long=long, wide=wide, bend=bend, g=g, mu=.6, fixed=h > 104, most=np.where(h > 95, .7, 1e3), pull=pull, steps=steps, ramp=650)

    def weights(p):
        x = p.A["x0"]
        k = foot * step(x[:, 2], man.J["LFoot"][2] + 6, man.J["LFoot"][2] - 4)
        p.W = p.W * (1 - k)[:, None]
        for sd, sg in (("L", 1), ("R", -1)):
            p.W[:, B[sd + "Foot"]] += k * (x[:, 1] * sg > 0)
    s.wear(f, weights)
    s.apart(*[(h < 82) & (X[:, 1] * sg > 0) for sg in (1, -1)])
    if cut:
        s.hems(f)
    p = s.piece(name=name, up=up)
    p.mat = mat
    weights(p)
    return Fall(s, p, True)


def waistband(s, low=95.0, reach=2.2):
    """points next to the upper edge of trousers: that ring dips in front, so a height alone does not catch all of it"""
    Q = s.Q
    E = np.sort(np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2), 1)
    u, c = np.unique(E[:, 0].astype(np.int64) * len(s.X) + E[:, 1], return_counts=True)
    r = np.unique(np.concatenate([u[c == 1] // len(s.X), u[c == 1] % len(s.X)]))
    R = s.X[r[s.X[r, 2] > low]]
    on = s.X[:, 2] > low - reach
    d = np.full(len(s.X), 99.0)
    i = np.nonzero(on)[0]
    for a in range(0, len(i), 2000):
        d[i[a:a + 2000]] = np.sqrt(((s.X[i[a:a + 2000], None] - R[None]) ** 2).sum(2).min(1))
    return d < reach


def puff(s, shape, field, rounds, axis, near=2.4):
    """forms a shell that stands far off the body. The distance field reaches only 4 cm, so what is wider goes straight outwards from an axis: axis(z, y) -> (x, y)"""
    low = lambda a, P: np.minimum(shape(a, P), near)
    s.form(low, rounds, field=field)
    X = s.X
    more = shape(s.fine, X) - low(s.fine, X)
    ax, ay = axis(X[:, 2], X[:, 1])
    r = np.stack([X[:, 0] - ax, X[:, 1] - ay], 1)
    r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1.5)
    s.X = X + np.concatenate([r * more[:, None], np.zeros((len(X), 1))], 1)
    s.x0 = s.X.copy()
    return s


def pleats(X, n, seed=0, front=.85, x0=4.0):
    """0..1: long folds round the trunk where a belt gathers cloth, irregular, hardly any over the closing in front"""
    t = np.arctan2(X[:, 1], X[:, 0] - x0)
    q = np.stack([np.cos(t) * 5, np.sin(t) * 5, X[:, 2] * .05], 1)
    r = (.5 + .5 * np.cos(n * t + 2.6 * noise(q, 2.5, seed))) ** 2.2
    return r * np.clip(.75 + .7 * noise(q, 1.8, seed + 1), 0, 1.5) * (1 - front * bump(X[:, 1], 0, 6) * (X[:, 0] > x0))


def breeches(man, over=(), top=107, knee=46.0, room=8.0, bag=.08, pleat=.45, folds=8, bend=130, g=.50, mat=None, seed=11, up=1, steps=1500, leg=16, low=62.0, name="breeches", into=None):
    """wide breeches that are gathered below the knee and hang over the gathering. room: cm of air at their widest place (height low); bag: surplus length above the gathering;
    pleat: depth of the long folds as a share of the room, folds: about how many go round one leg; into: gear.solid(boots) when the legs are tucked into boots whose upper edge lies at `knee`"""
    s = man.shell("trousers", top=top, leg=leg)
    f = below(man, over)

    def shape(a, P):
        z, x, y = P[:, 2], P[:, 0], P[:, 1]
        ay = np.interp(z, [44, 51, 89], [12.6, 12.4, 8.6])
        ax = np.interp(z, [44, 51, 89], [2.8, 3.3, 5.0])
        inner = step(np.abs(y) - ay, 1.5, -4.5)                 # between the legs there is less room
        w = .5 + 1.6 * step(z, 102, 95) + (room - 2.1) * step(z, 99, 72) * step(z, knee + .4, low - 4)
        if a is s.fine:                                         # long folds that fan out from the waistband and from the gathering
            sd = np.sign(y)
            t = np.arctan2(np.abs(y) - ay, x - ax)
            ph = folds * t + 1.3 * noise(np.stack([np.cos(t) * 4, np.sin(t) * 4 + 20 * sd, z * .10], 1), 3.0, seed) + 2.0 * (sd > 0)
            r = .5 + .5 * np.cos(ph)
            r = r ** 1.6                                        # wide valleys, narrow ridges
            deep = pleat * (.55 + .45 * step(z, 72, 92) + .30 * step(z, 62, 52)) * (1 + .45 * noise(np.stack([np.cos(t) * 3, np.sin(t) * 3 + 20 * sd, z * .05], 1), 2.0, seed + 3))
            w = w * (1 + deep * (r - .45))
        else:
            w = w * .75
        return np.maximum(w * (1 - .62 * inner), .3)
    puff(s, shape, f, 40, lambda z, y: (np.interp(z, [44, 51, 89], [2.8, 3.3, 5.0]), np.clip(y / 9, -1, 1) * np.interp(z, [44, 51, 89, 100], [12.6, 12.4, 8.6, 3.0])))
    if into is not None:
        f = f.join(*into)
    X = s.X
    h = X[:, 2]
    n = noise(X, 9, seed)
    mid = step(h, 98, 84) * step(h, knee + 1, knee + 5)
    s.drop(field=f, gap=np.where(h < knee + .6, .0, .22) if into is not None else .22, long=.015 + bag * mid * bump(h, low - 4, 13) * (1 + .3 * n), wide=.03 * mid * (1 + n), bend=bend, g=g, mu=.5, fixed=waistband(s) | (h > 104) | (h < knee), most=np.where(h > 96, 1.4, 1e3), pull=.3, steps=steps, ramp=750)
    s.wear(f, None)
    s.apart(*[(h < 82) & (X[:, 1] * sg > 0) for sg in (1, -1)])
    p = s.piece(name=name, up=up)
    p.mat = mat
    return Fall(s, p, True)


def stamps(p, name, R, across, up, start=(0.0, 0.0), where=None, taken=(), apart=2.05, tilt=0.0, seed=0):
    """places for single woven, printed or embroidered figures in staggered rows. Each lies flat on the cloth, nothing is stretched round the body. R: radius of the figure, across/up: cm between columns and rows,
    where: 0..1 per point (allowed place), taken: [(places, radius)] of figures already there. Writes the attribute `name` = (cm to the right, cm up, cm from its middle); returns (places, R) for `taken`"""
    X, sl = p.A["x0"], p.A.get("sl")
    arm = p.A["arm"] > .5
    if sl is None:
        sl = np.zeros((len(X), 3))
    N = geo.normals(X, p.F4)
    side = np.where(arm, np.where(X[:, 1] > 0, 1, 2), 0)
    u = np.where(arm, np.arctan2(sl[:, 1], sl[:, 0]) * 6.6, np.arctan2(X[:, 1], X[:, 0] - 3) * 17)
    v = np.where(arm, sl[:, 2], X[:, 2])
    got, big = [], [(np.asarray(c), r) for c, r in taken]
    rng = np.random.default_rng(seed)
    for s in (0, 1, 2):
        k = np.nonzero(side == s)[0]
        if not len(k):
            continue
        for j in range(int(np.floor((v[k].min() - start[1]) / up)), int(np.ceil((v[k].max() - start[1]) / up)) + 1):
            for i in range(-8, 9):
                a, b = start[0] + (i + .5 * (j % 2)) * across, start[1] + j * up
                q = (u[k] - a) ** 2 + (v[k] - b) ** 2
                n = k[np.argmin(q)]
                if q.min() > 1.2 or (where is not None and where[n] < .5):
                    continue
                if any(np.linalg.norm(X[n] - X[m]) < apart * R for m in got) or any(len(c) and np.linalg.norm(c - X[n], axis=1).min() < r + R * 1.05 for c, r in big):
                    continue
                got.append(n)
    out = np.full((len(X), 3), 99.0)
    ax = p.A.get("ax")
    for n in got:
        d = X - X[n]
        r = np.linalg.norm(d, axis=1)
        k = np.nonzero((r < np.minimum(R * 1.6, out[:, 2])) & (N @ N[n] > -.1))[0]
        w = np.array([0, 0, 1.0])
        if arm[n] and ax is not None:                           # on sleeves "up" is towards the shoulder
            w = ax[n] if (d[r < 4] @ ax[n]) @ (sl[r < 4, 2] - sl[n, 2]) > 0 else -ax[n]
        e2 = unit(w - N[n] * (w @ N[n]))
        e1 = np.cross(e2, N[n])
        t = tilt * (rng.random() - .5) * 2
        e1, e2 = e1 * np.cos(t) + e2 * np.sin(t), e2 * np.cos(t) - e1 * np.sin(t)
        q = np.stack([d[k] @ e1, d[k] @ e2], 1)
        q *= (r[k] / np.maximum(np.linalg.norm(q, axis=1), 1e-6))[:, None]
        out[k] = np.concatenate([q, r[k][:, None]], 1)
    p.A[name] = out
    return X[got], R


def leggings(man, over=(), high=50.0, low=15.0, gap=.22, wrinkle=.05, bend=160, mat=None, seed=4, name="leggings", leg=9, worn=False):
    """tight cloth on the lower legs, from below the knee to the ankle"""
    s = man.shell("trousers", top=107, leg=leg)
    f = below(man, over)
    s.form(lambda a, P: gap + 0 * P[:, 2], 30, field=f)
    h = s.X[:, 2]
    n = noise(s.X, 4, seed)
    s.drop(field=f, gap=gap * .8, long=.01 + wrinkle * np.clip(.6 + n, 0, 2) * (bump(h, low + 6, 7) + .5 * bump(h, 40, 8)), wide=.01, bend=bend, g=.2, mu=.6, fixed=(h > 60) | (h < low - 1), most=np.where(h > 60, .5, 1.2), pull=.3, steps=900, ramp=450)
    s.calm(h < low - 1, 6.0)                                    # an even hem instead of fine crimps above the held ring
    s.wear(f, None, worn)
    p = s.piece(name=name, up=1)
    p.mat = mat
    x = p.A["x0"][:, 2]
    p = p.cut(np.maximum(x - high, low - x))
    p.name, p.mat = name, mat
    return Fall(s, p)


def skirt(man, under=(), top=109.0, hem=34.0, flare=.28, room=.6, slit=("front", "back"), folds=1.0, bend=150, g=.36, mat=None, name="skirt", knee=.4, seed=3, steps=1300, up=1, wide=.10, most=1.0, gap=.35, sewn=None, worn=True, half=8.0):
    """hangs from the waist: aprons, chaps, over-skirts, kilts. Cut the finished piece into panels"""
    s = man.shell("skirt", top=top, low=man.waist - 8, hem=hem - 1.5, flare=flare, slit=slit, sewn=sewn)
    f = below(man, under, top, 30)
    s.form(lambda a, P: room + .4 * step(P[:, 2], top - 4, top - 25), 30, field=f)
    X = s.X
    z = X[:, 2]
    n, n2 = noise(X, 11, seed), noise(X, 6, seed + 2)
    h = np.clip((top - z) / (top - hem), 0, 1)
    band = waistband(s, low=top - 6, reach=1.6)
    s.drop(field=f, gap=gap, long=.01 + .02 * folds * (1 + n2) * bump(z, top - 8, 8), wide=folds * wide * h * (1 + .7 * n), bend=bend, g=g, mu=.5, fixed=band, most=np.where(z > top - 3, room + .5, 1e3), pull=.3, steps=steps, ramp=650)
    weights = lambda p: follow(p, man, knee=knee, most=most, top=101.0, half=half, open_=(sewn or top + 14) if slit else None)
    s.wear(f, weights, worn)
    p = s.piece(name=name, up=up)
    p.mat = mat
    weights(p)
    return Fall(s, p)


def sleeves(man, *L):
    """gives pieces the attribute "sl" (cos, sin, cm along the arm): woven figures lie round the sleeves"""
    for p in L:
        q = np.zeros((len(p.P), 3))
        for s in "LR":
            on = p.A["x0"][:, 1] * (1 if s == "L" else -1) > 0
            o, a, b, t = armframe(man, s)
            x = p.A["x0"][on] - o
            e = np.stack([x @ b, x @ t], 1)
            q[on] = np.concatenate([e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6), -(x @ a)[:, None]], 1)
        p.A["sl"] = q
    return L[0] if len(L) == 1 else L


def evened(c, f, cm=2.0):
    """a value per point of a piece, averaged over some cm of its surface"""
    n = len(c.P)
    F = c.F4
    E = np.concatenate([np.stack([F[:, i], F[:, (i + 1) % 4]], 1) for i in range(4)])
    m = np.maximum(np.bincount(E[:, 0], minlength=n) + np.bincount(E[:, 1], minlength=n), 1)
    l = float(np.median(np.linalg.norm(c.P[E[:, 0]] - c.P[E[:, 1]], axis=1)))
    f = np.asarray(f, float)
    for _ in range(int(2 * (cm / l) ** 2)):
        f = .4 * f + .6 * (np.bincount(E[:, 0], f[E[:, 1]], n) + np.bincount(E[:, 1], f[E[:, 0]], n)) / m
    return f


def vneck(man, X, deep=145.5, slope=.55, wide=.5, x0=0.0, round_=None, back=148.6, front=143.6, soft=3.0):
    """signed distance of an open neckline without a collar: positive inside. wide: cm between its edge and the root of the neck, deep: height of the point of the small V in front, x0: how far that point lies to the left"""
    n = wide - neckdist(man, X)
    if round_ is not None:                                      # an even round opening instead of a line that repeats every hollow: inside a cylinder of this radius (cm) about the neck and above a plane that falls from the nape (height back) to the pit of the throat (height front)
        d = X - AXIS(X[:, 2])
        n = round_ - np.hypot(d[:, 0] * .93, d[:, 1])
        h = X[:, 2] - np.interp(X[:, 0], [-6.0, 7.5], [back, front])
        n = .5 * (n + h - np.sqrt((n - h) ** 2 + soft ** 2)) + .25 * soft
    v = np.where(X[:, 0] > 4, ((X[:, 2] - deep) * slope - np.abs(X[:, 1] - x0)) * np.cos(np.arctan(slope)), -9.0)
    return np.where(X[:, 2] > min(deep, 146.0) - 14, np.maximum(n, v), -9.0)


def coat(man, under=(), hem=77.0, belt=108.0, flare=.24, slit=None, pad=.75, sleeve=.30, cuff=.55, folds=1.0, skirt=1.0, tight=True, bend=230, g=.20, hang=.42, mat=None, name="coat", neck=True, seam=True, waist=None, seed=5, steps=1400, up=1, chest=0.0, wrist=1.72, knee=0.0, most=1.0, bag=0.0, snug=.010, limp=.35, ease=0.0, gather=0.0, reach=22.0, gfront=.85, count=15, loose=0.0, straps=(), sewn=None, half=8.0, draw=.003):
    """coats, frock coats, tunics, jackets. belt: height at which it is held to the waist (None: hangs free); pad: padding of chest and shoulders; sleeve: extra room; skirt: fullness below the waist; knee: how much a long skirt goes with the shins; g, hang: weight of the cloth above and below the waist; ease: extra cm of air round the waist (0 = drawn in like a guardsman); gather: depth in cm of the folds that the belt draws together, reach: how far they run up, count: how many, gfront: how much weaker in front; loose: surplus of cloth over chest and back that falls into soft folds. straps: (a, b, width) of crossbelts as in gear.sash: the cloth falls with their pressure on it; sewn: height down to which the slits stay closed; draw: surplus of length that is left between belt and chest once the coat has been drawn down under the belt (.003 tailored, .02 loose, None = not drawn)"""
    s = man.shell("coat", top=1, low=man.waist - 8 if hem < man.waist - 12 else max(hem, man.waist - 8), hem=hem - 1.5 if hem < man.waist - 12 else None, flare=flare, slit=slit, sewn=sewn)
    f = below(man, under, belt if belt is not None else (waist or 108.0))
    low_ = lambda P: step(P[:, 2], (belt or 108) - 2, (belt or 108) - 14)                # from the coat's body to its skirt without a step: the folds would show it as a line across the back
    shape = lambda a, P: .6 + sleeve * step(a["arm"], .3, .8) + (pad + chest) * step(P[:, 2], 119, 127) * step(a["arm"], .9, .1) * ((.35 + .65 * step(neckdist(man, P), 1.5, 12)) if neck else 1) + ((.35 + ease * step(P[:, 2], (belt or 108) - 30, (belt or 108) - 6)) * low_(P) + ease * step(P[:, 2], 130, 119) * (1 - low_(P))) * step(a["arm"], .5, .1) + cuff * step(a["T"], 1.55, 1.72) * (a["arm"] > .5)
    if gather and belt is not None:
        plain = shape
        shape = lambda a, P: plain(a, P) + (0 if a is not s.fine else gather * pleats(P, count, seed + 9, gfront) * np.where(P[:, 2] > belt, step(P[:, 2] - belt, .8, 12.0), step(belt - P[:, 2], .8, 10.0)) * step(P[:, 2], belt + reach, belt + 7) * step(P[:, 2], belt - 34, belt - 9) * step(a["arm"], .5, .1))
    s.form(shape, 40, field=f, hug=(lambda P: at_neck(man, P)) if neck else None)
    X, a = s.X, s.fine
    T, arm, z = a["T"], a["arm"], X[:, 2]
    trunk = 1 - step(arm, .15, .6)
    w = belt if belt is not None else (waist or 108.0)
    part = (z > w + 2.5) & (arm < .9)
    field = padded(man, s, .30, part, (w + 24, w - 10), gone=step(arm, .25, .80))   # it runs out slowly from the chest to the small of the back: a short way shows as a line round the chest, a long pad makes the coat hang straight down and the belt nip it in
    field = below(man, under, w, 30, field)
    n5, n9 = noise(X, 5, seed + 1), noise(X, 9, seed)
    long = (.015 + folds * (.17 * bump(T, 1.02, .22) + .10 * bump(T, 1.50, .16) + .08 * bump(T, .12, .2)) * (1 + .5 * n9)) * (1 - trunk) * step(T, wrist, wrist - .1) + trunk * folds * (1.7 * bag * bump(z, w + 6, 5) * (1 + .6 * n5) - snug * step(z, w + .5, w + 3) * step(z, 127, 118) + .012 * step(z, 118, 127) + .012 * step(z, w, w - 4) + .05 * bump(z, 127, 7) * step(np.abs(X[:, 1]), 7, 14) * (1 + n9))
    wide = (1 - trunk) * .09 * folds * step(T, 1.7, 1.55) + trunk * (.015 + folds * .075 * bump(z, w + 3, 7) * (belt is not None) + skirt * (.07 * step(z, w, w - 5) + .14 * np.clip((w - z) / 45, 0, 1)) * (1 + .6 * n9)) * (1 - .8 * bump(X[:, 1], 0, 8) * (X[:, 0] > 0))
    if man.pose is not None:                                    # the elbow makes its own folds when the arm bends: little surplus
        long, wide = np.where(trunk < .5, long * limp, long), np.where(trunk < .5, wide * limp, wide)
    if loose:
        up_ = trunk * step(z, w + 1, w + 6) * step(z, 147, 138)
        wide = wide + loose * up_ * np.clip(1 + 1.1 * n9, 0, 2.2)
        long = long + .08 * loose * up_ * np.clip(1 + 1.3 * noise(X, 7, seed + 4), 0, 2.5)
    at = np.maximum(0, np.abs(z - w) - .7) + 99 * (arm > .3) + 99 * (belt is None)
    gap = np.where(at < 2.6, .78 + ease, shape(a, X) * .72)
    most_ = np.where(at < 2.6, .84 + ease, 1e3)
    for p0, p1, w_ in straps:                                   # a crossbelt lets the cloth bulge beside it, not under it
        q = np.abs(slanted(X, p0, p1)) + 99 * (arm > .4)
        lie = np.minimum(shape(a, X) * .8 + .1, .84 + ease)
        k = q < w_ / 2 + .5
        gap, most_ = np.where(k, np.minimum(gap, lie - .06), gap), np.where(k, np.minimum(most_, lie), most_)
    top = belt - 1 if belt is not None else 101.0
    stiff = bend * (1 + 4 * trunk * step(z, 118, 126) * (pad > .3) - .72 * trunk * step(z, w - 2, w - 8) * min(skirt, 1.0)) + 2500 * step(T, wrist - .1, wrist - .02) * (1 - trunk)
    weight = g + (hang - g) * trunk * step(z, w - 1, w - 7)
    fixed = (T > wrist) & (arm > .5)
    if neck:
        fixed = fixed | under_collar(man, X)
    if belt is not None:
        fixed = fixed | (at < .5)                               # the belt holds the cloth: what is too long above it bags over it
    s.drop(field=field, gap=gap, long=long, wide=wide, bend=stiff, g=weight, mu=.6, fixed=fixed, most=most_, pull=.3, steps=steps, ramp=700)
    held = under_collar(man, X) if neck else None
    if neck:
        s.calm(held)

    def weights(p):
        if hem < 92:
            follow(p, man, knee=knee, most=most, top=min(top, 101.0), half=half, open_=(sewn or top + 14) if slit else None)
        yoke(p)
    s.wear(field, weights, gap=np.where((arm > .5) & ~fixed, np.minimum(gap, .38), gap), twins=s.twins() if slit else None)
    if belt is not None and draw is not None:
        s.straighten(step(z, w + .4, w + 1.4) * step(z, 131, 121) * step(arm, .35, .1), field, draw, gap, near=step(z, w - 1.4, w - .2) * step(z, 139, 131) * step(arm, .55, .25))
    s.apart(*[(arm > .35) & (X[:, 1] * sg > 0) for sg in (1, -1)])
    s.ended(field, wrist)
    if slit and man.pose is not None:                           # the two edges of a slit push each other up: they are laid flat again
        o = sewn if sewn is not None else w
        s.Z = s.ironed(s.Z, step(np.abs(X[:, 1]), 3.6, 1.2) * step(z, o + 3, o - 1) * (arm < .3), 60)
        s.Y = man.pose.back(s.Z, s.Wn)
    if neck and man.pose is not None:
        s.calm(held)
    p = s.piece(name=name, up=up)
    weights(p)
    names = seams(p) if seam else []
    p.mat = (mat[0], dict(mat[1], seams=names)) if mat and mat[0] == "wool" else mat
    return Fall(s, p)


def finish_coat(man, c, hem, collar_=None, wrist=-4.0, open_=None, thick=.16, lining=3.0, cuffs=True, band=1.8, more=.07):
    """cuts a fallen coat along hem, wrists and neck; the lower edge is turned up `band` cm wide and stitched (0: a raw edge). collar_: settings for gear.collar, its finished result or None (then `open_` = signed distance, positive where the neckline is cut out). Returns (the coat, its bare outer side for masks)"""
    x = c.A["x0"]
    v = np.minimum(cuffxy(c, man, "L")[1], cuffxy(c, man, "R")[1])
    cut = [(hem(x) if callable(hem) else hem) - x[:, 2], np.where(c.A["arm"] > .5, wrist - v, -9)]
    c.collar = None
    if collar_ is not None:
        c.collar, inside = collar_ if isinstance(collar_, tuple) else collar(man, c, **collar_)
        cut.append(inside)
    if open_ is not None:
        cut.append(open_)
    bare = c.cut(np.maximum.reduce(cut))
    b = hemmed(bare, thick, band, more, lining, where=lambda x: x[:, 2] < (hem(x) if callable(hem) else hem) + .6) if band else bare.layer(-.02, thick, r=min(.10, thick * .55), lining=lining)
    b.name, b.mat = c.name, b.mat if band else c.mat
    return b, bare


def hemmed(p, hi=.12, band=2.2, more=.10, lining=2.0, lo=-.02, where=None, name="d_hem"):
    """gives cloth its thickness and turns up its edge: a band `band` cm wide is `more` cm thicker, and a stitched line runs along it (attribute `name`, drawn by the material "wool"). where: fn(points) -> which edges are hemmed; the others are plain"""
    E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (p.F4, p.F3) if len(F)])
    l = np.linalg.norm(p.P[E[:, 0]] - p.P[E[:, 1]], axis=1)
    R = p.rim()
    d = np.full(len(p.P), 9.0)
    r = np.unique(R)
    r = r if where is None else r[where(p.A["x0"][r])]
    d[r] = 0
    for _ in range(int(3 * (band + 1) / max(np.median(l), .05))):
        b = d.copy()
        np.minimum.at(b, E[:, 0], d[E[:, 1]] + l)
        np.minimum.at(b, E[:, 1], d[E[:, 0]] + l)
        if np.array_equal(b, d):
            break
        d = np.minimum(b, 9.0)
    p = p.copy()
    e = R[(d[R] == 0).all(1)]                                   # the cut leaves teeth of a millimetre along the edge: it is evened along itself
    e, n = np.concatenate([e, e[:, ::-1]]), len(p.P)
    c = np.bincount(e[:, 0], minlength=n)
    i = np.nonzero(c == 2)[0]
    mean = lambda: (np.stack([np.bincount(e[:, 0], p.P[e[:, 1], k], n) for k in range(3)], 1)[i] / 2 - p.P[i]) * .5
    for _ in range(12):
        p.P[i] += mean()
        p.P[i] -= mean() * 1.04
    p.A[name] = d - band
    q = p.layer(lo, hi + more * step(d, band + .10, band - .15), r=min(.12, .5 * (hi + more)), lining=lining)
    if q.mat and q.mat[0] == "wool":
        q.mat = ("wool", dict(q.mat[1], seams=list(q.mat[1].get("seams") or []) + [name]))
    return q


def unseen(p, above, legs=True):
    """cuts away trousers that a coat hides: nothing under it can come through and nothing is modelled in vain. above: height a hand's breadth over the hem"""
    return p.cut(p.A["x0"][:, 2] - above)


def under(q, leg, deep=3.0, slim=.45, fade=2.5):
    """cuts away the part of a shoe that lies more than `deep` cm above the hem of the trouser leg over it: when the foot bends, the heel would come through the cloth. The rim that is left is drawn in by `slim`, so that it does not show through"""
    sg = np.sign(q.P[:, 1].mean())
    X = leg.P[leg.P[:, 1] * sg > 0]
    top = q.P[q.P[:, 2] > q.P[:, 2].max() - 2.0]
    c, n = top[:, :2].mean(0), 48
    way = lambda P: (np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]) / (2 * np.pi) + 1) * n % n
    h = np.full(n, 99.0)
    np.minimum.at(h, way(X).astype(int) % n, X[:, 2])
    h = np.max([np.roll(h, i) for i in range(-2, 3)], 0)        # beside a notch in the hem the rim stays hidden as well
    for _ in range(4):
        h = .5 * h + .25 * (np.roll(h, 1) + np.roll(h, -1))
    e = q.P[:, 2] - np.interp(way(q.P), np.arange(-1, n + 1) + .5, h[np.arange(-1, n + 1) % n]) - deep
    q.P = q.P - q.N * (slim * step(e, -fade, 0) ** 2)[:, None]
    return q.cut(e)


def cover(*L):
    """outer sides of garments for dress.hide, with their weights: the skin at a neck opening moves with the cloth"""
    return [(b.P.astype(np.float32), (np.concatenate([craft.tris(b.F4), b.F3]) if len(b.F3) else craft.tris(b.F4)).astype(np.int32), b.W.astype(np.float32)) for b in L]
