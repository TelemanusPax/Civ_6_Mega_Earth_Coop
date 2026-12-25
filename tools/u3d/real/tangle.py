"""Cloth that has gone through itself. Where a limb bends sharply (crook of the elbow, armpit, hollow of the knee) the folds of both sides are pressed together and can slip through each other; from outside one sees a tongue of cloth with a dark hole beside it.
  caught(X, Q, zone)   which points lie behind another layer of the cloth
  freed(X, Q, zone)    irons those places, and only those, until the layers are apart
  python tangle.py usa [ottoman ...]   looks through all garments in the default pose"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np
import craft, geo


def edges(Q):
    return np.concatenate([Q[:, [i, (i + 1) % Q.shape[1]]] for i in range(Q.shape[1])])


def caught(X, Q, zone, eps=.05, N=None, reach=9.0):
    """zone: points of one tube (a sleeve, a trouser leg). From a point on the outside of a sound tube one sees nothing or the outside of other folds; if most looks end on the inner side of the cloth, the point is caught behind it"""
    F = Q[zone[Q].all(1)]
    T = craft.tris(F) if F.shape[1] == 4 else F
    N = geo.normals(X, Q) if N is None else N
    i = np.nonzero(zone)[0]
    n = N[i]
    a = np.cross(n, np.where(np.abs(n[:, :1]) > .8, (0, 1.0, 0), (1.0, 0, 0)))
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = np.cross(n, a)
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    votes = np.zeros(len(i))
    for u, v in ((0, 0), (.7, 0), (-.7, 0), (0, .7), (0, -.7)):
        d = n + u * a + v * b
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        t, _, l = craft.rays(X, T, X[i] + n * eps, d)
        votes += (t >= 0) & (l < reach) & ((fn[np.maximum(t, 0)] * d).sum(1) > 0)
    out = np.zeros(len(X), bool)
    out[i] = votes >= 3
    return out


def freed(X, Q, zone, rounds=30, still=None, eps=.05, name="", first=0, grow=2, wide=4, much=.6, say=True):
    """irons every tangled place little by little, `wide` meshes round it, until nothing is caught; the best state counts. zone: one tube. first: to begin with, an evenly stretched patch is laid over the place (skin in the crook of an elbow; cloth would show a slot there)"""
    X, n, E = np.array(X, float), len(X), edges(Q)
    test = lambda X: caught(X, Q, zone, eps)

    def iron(X, area, times, much):
        if still is not None:
            area = area * ~still
        e = E[(area[E] > 0).any(1)]
        v = np.unique(e)
        ix = np.full(n, -1)
        ix[v] = np.arange(len(v))
        e, Z, q = ix[e], X[v].copy(), (much * area[v])[:, None]
        dg = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1)[:, None]
        for _ in range(times):
            Z += (np.stack([np.bincount(e.ravel(), Z[e[:, ::-1], c].ravel(), len(v)) for c in range(3)], 1) / dg - Z) * q
        X = X.copy()
        X[v] = Z
        return X

    def wider(w, k):
        w = core = w.astype(float)
        for i in range(k):
            m = np.zeros(n)
            np.maximum.at(m, E.ravel(), core[E[:, ::-1]].ravel())
            core = np.maximum(core, m)
            w = np.maximum(w, core * (1 - (i + 1) / (k + 1)))
        return w
    bad = test(X)
    seen, best = [int(bad.sum())], (int(bad.sum()), X)
    for r in range(rounds):
        if not bad.any():
            break
        X = iron(X, (wider(bad, grow) > 0).astype(float), first, 1.0) if r == 0 and first else iron(X, wider(bad, wide), 8, much)
        bad = test(X)
        seen.append(int(bad.sum()))
        if seen[-1] < best[0]:
            best = seen[-1], X
        if r > 14 and min(seen[-10:]) >= min(seen[:-10]):
            break
    if seen[0] and say:
        print("  tangled %s: %d points were caught behind another layer, %d still are after %d rounds" % (name, seen[0], best[0], len(seen) - 1))
    return best[1]


def crooks(X, Q, W, bones):
    """the skin of a bent elbow or knee, for cloth to fall on: where the flesh of both sides would overlap (bones only turn it) it is bridged by a rounded web, as if it gave way. Cloth that is pressed into such an overlap has no place to go and slips through itself"""
    X = np.array(X, float)
    for sd in "LR":
        for part in (("Arm", "ArmTwist01", "Forearm", "ForearmTwist01", "ForearmTwist02"), ("Leg", "Shin")):
            z = W[:, [bones.index(sd + b) for b in part]].sum(1) > .5
            if z.sum() > 50:
                for _ in range(3):
                    b = caught(X, Q, z, .05)
                    if not b.any():
                        break
                    X = freed(X, Q, z, rounds=6, grow=2, first=150, say=False)
    return X


def tubes(p):
    """the sleeves and trouser legs of a piece: [(name, points)]"""
    A, x, out = p.A, p.A["x0"] if "x0" in p.A else p.P, []
    for sg, n in ((1, "left"), (-1, "right")):
        if "arm" in A:
            out.append((n + " sleeve", (A["arm"] > .35) & (x[:, 1] * sg > 0)))
    return [(n, z) for n, z in out if z.sum() > 100]


if __name__ == "__main__":
    import relief
    for who in sys.argv[1:] or ["usa", "russia", "ottoman", "lakota", "qing"]:
        for p in relief.load(who):
            if p.W is None or not getattr(p, "A", None):
                continue
            q = relief.posed(p, who, None)
            for n, z in tubes(p):
                if len(p.F4):
                    b = caught(q.P, np.asarray(p.F4), z)
                    if b.any():
                        c = q.P[b]
                        print("%-8s %-16s %-13s %5d of %6d caught, round (%.1f, %.1f, %.1f)" % (who, p.name, n, b.sum(), z.sum(), *c.mean(0)))
