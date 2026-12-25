"""Runs inside Blender: hats, caps, helmets and hair ornaments of kit/hats.py and kit/headgear.py on the heads of real people.
Both kits find the head by rays, in a frame of their own: cm round the ear canals, x forwards, eyes 1.75 cm above the canals. Here the measured head takes
the place of their old one, so every hat is made to measure.
  h = Hatter(V)                        V: points of the whole body mesh, the head where it is meant to be (cm)
  h.wear("hats", "shako russian", color="black")   -> object in the scene; h.cover = heights under which the hair stays free
  h.press(strands, head)               hair under the hat lies flat on the skull"""
import functools
import numpy as np
import bpy
import craft, eyes, face, geo, mh
from kit import figure, hats, headgear
from kit import head as old

CM = 1 / 13.46


@functools.lru_cache(None)
def ear_points():
    """points of the coarse mesh that belong to the ears"""
    T = mh.targets()
    m = np.zeros(len(mh.base()["v"]))
    for n in ("l-ear-trans-backward", "r-ear-trans-backward", "l-ear-trans-back", "r-ear-trans-back", "l-ear-trans-up", "r-ear-trans-up"):
        if n in T:
            i, d = T[n]
            d = np.linalg.norm(d, axis=1)
            m[i] = np.maximum(m[i], d / d.max())
    if not m.any():
        raise ValueError("no controls for the ears: %s" % [n for n in T if "ear-" in n and n.startswith("l-")][:20])
    return np.nonzero(m > .25)[0]


def earless(V):
    """the same head with a smooth patch of skin instead of the ears"""
    B = mh.base()
    f = B["f"][B["g"]["body"]]
    e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)])
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    k = np.zeros(len(V), bool)
    k[ear_points()] = True
    e = e[k[e].any(1)]
    X = V.copy()
    n = np.zeros(len(V))
    np.add.at(n, e.ravel(), 1)
    for _ in range(400):
        S = np.zeros_like(X)
        np.add.at(S, e[:, 0], X[e[:, 1]])
        np.add.at(S, e[:, 1], X[e[:, 0]])
        X[k] = S[k] / np.maximum(n[k], 1)[:, None]
    return X


class Hatter:
    def __init__(s, V, level=2):
        P = face.points(V)
        eye = (eyes.ball(V, "l")[0] + eyes.ball(V, "r")[0]) / 2
        s.o = np.array([P["t"][0] - .5, 0, P["t"][2] - .1])
        a = np.arctan2(eye[2] - s.o[2], eye[0] - s.o[0]) - np.arctan2(1.75, 7.8)
        c, q = np.cos(a), np.sin(a)
        s.M = np.array([[c, 0, -q], [0, 1, 0], [q, 0, c]])          # columns: their axes in our frame
        S, _ = face.head(level)
        s.Q, s.S = S.quads, S
        X = S.up(earless(V))
        s.X = s.back(X)
        s.D = craft.Dist(s.X, s.Q, .4, 6.0, 5.0)
        s.eye = s.back(eye[None])[0]
        s.cover, s.bodies = None, []
        s.fit()

    def back(s, P):
        """our cm -> head cm"""
        return (np.asarray(P, float) - s.o) @ s.M

    def put(s, P):
        return np.asarray(P, float) @ s.M.T + s.o

    def fit(s):
        """gives both kits this head"""
        D = s.D

        def flesh(P, key=()):
            return D.d(np.asarray(P, float).reshape(-1, 3))
        hats.flesh = flesh
        for m in (hats, headgear):
            m.functools = functools
        K = headgear.Skull
        out = lambda o, d: craft.rays(s.X, s.Q, o + d * 30.0, -d)[2]
        A, Z = np.meshgrid(K.ANG, K.Z)
        d = np.stack([np.cos(A), np.sin(A), 0 * A], -1).reshape(-1, 3)
        o = np.stack([np.full(A.shape, K.X), 0 * A, Z], -1).reshape(-1, 3)
        R = 30.0 - np.minimum(out(o, d), 29.8)
        B, E = np.meshgrid(K.ANG, K.E * headgear.RAD)
        e = np.stack([np.cos(B) * np.cos(E), np.sin(B) * np.cos(E), np.sin(E)], -1).reshape(-1, 3)
        S = 30.0 - np.minimum(out(np.broadcast_to(headgear.C0, e.shape), e), 29.8)
        T = dict(R=np.minimum(R.reshape(A.shape), 17.0), S=np.minimum(S.reshape(B.shape), 17.0))
        store = old.store
        old.store = lambda kind, key, make: T
        try:
            k = K(1, 1)
        finally:
            old.store = store
        headgear._skull = lambda w, d: k
        s.skull = k

    def wear(s, kit, name, label="hat", late=None, **k):
        """makes the hat, puts it on and remembers which hair it hides"""
        headgear.FINE = True
        p, cover = {"hats": hats, "headgear": headgear}[kit].make(name, **k)
        p = p.copy()
        p.v = s.put((p.v - old.O) / CM) * CM
        w = p.w
        o = figure.make_object(p, label)
        o["hat"] = 1
        s.w = w
        if cover and dict(cover).get("band"):                       # a band round the head: hair lies flat under it and is free above
            s.bands = getattr(s, "bands", []) + [dict(cover)]
        elif cover:
            c = {**dict(front=0, side=0, back=0), **dict(cover)}
            s.cover = c if s.cover is None else {a: min(c[a], s.cover[a]) for a in c}
        return o

    def line(s, H, c=None):
        """height of the edge of the hat (head cm) over places of the head"""
        a = np.abs(np.degrees(np.arctan2(H[..., 1], H[..., 0] + .8)))
        c = c or s.cover
        return np.interp(a, [0, 40, 90, 140, 180], [c["front"], .6 * c["front"] + .4 * c["side"], c["side"], .5 * c["side"] + .5 * c["back"], c["back"]])

    def press(s, h, head, gap=.22, free=.9):
        """strands: what is under the hat lies flat, strands that nobody sees are left out"""
        for c in getattr(s, "bands", []):
            P = np.array(h["P"], float)
            n, k = P.shape[:2]
            q = P.reshape(-1, 3)
            B = s.back(q)
            up = B[:, 2] - s.line(B, c)
            d, N = head.height(q)
            w = c["band"]
            most = np.interp(up, [-2.6, -.7, 0, w, w + .9, w + 3.2], [9.0, .55, .12, .12, .55, 9.0])
            u = np.clip(d - most, 0, None) * (d < 6)
            q = q - N * u[:, None]
            h = dict(h, P=q.reshape(n, k, 3))
        if s.cover is None:
            return h
        P = np.array(h["P"], float)
        H = s.back(P)
        up = H[..., 2] - s.line(H)                                 # cm above the edge
        keep = (up < .4).any(1)
        P, up = P[keep], up[keep]
        n, k = P.shape[:2]
        q = P.reshape(-1, 3)
        d, N = head.height(q)
        most = np.interp(up.ravel(), [-2.2, -.6, 0], [9.0, free, gap])
        q = (q - N * np.clip(d - most, 0, None)[:, None]).reshape(n, k, 3)
        ok = (np.linalg.norm(np.diff(q, axis=1), axis=2).max(1) < 2.5) & (d.reshape(n, k).max(1) < 25)      # no strand torn away
        return dict(h, P=q[ok])
