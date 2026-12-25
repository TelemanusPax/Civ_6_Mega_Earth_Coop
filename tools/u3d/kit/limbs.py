"""Hands, feet, shoes and boots for the people. See GUIDE_limbs.md.
hands(...), feet(...), shoe("riding boot", ...), over("puttees", ...), spurs(...) give Parts for both sides, in the rest pose, with weights. place() = new rest places of the finger bones for Figure(place=...)."""
import functools, hashlib, math, os, pickle, re
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import mat, human
from .core import *
from .sdf import Sculpt, smin, smax
from .figure import rig, OUT
RIG = "Musketman_ArmorA"
SIZE = 1.1                                                      # our hand against a real one of 19 cm
SKIN = "skin #b98463"
VERSION = 4                                                     # raise it when shapes change: old results on disk are then ignored


# ---------------------------------------------------------------- small helpers
def saved(kind, key, make):
    """keeps slow results on disk"""
    f = os.path.join(OUT, "cache", "limbs", "%s_%s.pkl" % (kind, hashlib.md5(repr((VERSION, key)).encode()).hexdigest()[:16]))
    if os.path.exists(f):
        try:
            return pickle.load(open(f, "rb"))
        except (EOFError, pickle.UnpicklingError):
            pass
    r = make()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t = f + ".%d" % os.getpid()
    pickle.dump(r, open(t, "wb"), protocol=4)
    os.replace(t, f)
    return r


def step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def basis(x, y):
    """3x3 with columns x, y made square to x, and the third"""
    x = unit(x)
    y = unit(np.asarray(y, float) - x * np.dot(x, y))
    return np.stack([x, y, np.cross(x, y)], 1)


@functools.lru_cache(None)
def bones(name=RIG):
    """rest matrices of a rig: name -> 4x4"""
    s = rig(name)["skeletons"][0]
    return {n: s["world"][i] for i, n in enumerate(s["names"])}


def ramps(rows, n=160):
    """smooth table rows (u, a, b, ...) -> fn(u) -> columns"""
    t = spline_table(rows, n)
    return lambda u: [np.interp(u, t[:, 0], t[:, i]) for i in range(1, t.shape[1])]


def seg(P, a, b):
    """distance to a line from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip((P - a) @ d / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * d, axis=1)


def boxof(A, R, lo, hi):
    """bounding box of a turned block"""
    q = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ np.asarray(R).T + A
    return q.min(0), q.max(0)


def drop(fn, P, d, n=40):
    """lets points fall along d until they lie on the surface fn = 0"""
    P, d = np.array(P, float), unit(d)
    for _ in range(n):
        P = P + d * np.clip(fn(P), -.5, .5)[:, None] * .9
    return P


def clip(p, g):
    """cuts a mesh along g = 0 (one value per point) and keeps the side g < 0. Returns the part and its new border as pairs of points (surface on the left)"""
    g = np.where(np.abs(g) < 1e-7, -1e-7, np.asarray(g, float))
    neg, n, ln = g < 0, len(p.v), np.diff(p.fs)
    c = np.add.reduceat(neg[p.lv].astype(int), p.fs[:-1])
    full = c == ln
    new, A, B, T, lv, uv, size, own, rim = {}, [], [], [], [], [], [], [], []
    for f in np.nonzero((c > 0) & ~full)[0]:
        a, m = p.fs[f], ln[f]
        ids, us, k0, way = p.lv[a:a + m], p.uv[a:a + m], len(lv), []
        for k in range(m):
            i, j = int(ids[k]), int(ids[(k + 1) % m])
            if neg[i]:
                lv.append(i), uv.append(us[k])
            if neg[i] != neg[j]:
                t = g[i] / (g[i] - g[j])
                key = (min(i, j), max(i, j))
                if key not in new:
                    new[key] = n + len(A)
                    A.append(i), B.append(j), T.append(t)
                lv.append(new[key]), uv.append(us[k] * (1 - t) + us[(k + 1) % m] * t)
                way.append((bool(neg[i]), new[key]))
        size.append(len(lv) - k0), own.append(f)
        for k, (leaves, i) in enumerate(way):
            if leaves:
                rim.append((i, way[(k + 1) % len(way)][1]))
    A, B, T = np.array(A, int), np.array(B, int), np.array(T, float)
    ext = lambda x: np.concatenate([x, x[A] * (1 - T).reshape((-1,) + (1,) * (x.ndim - 1)) + x[B] * T.reshape((-1,) + (1,) * (x.ndim - 1))])
    q = Part(ext(p.v), lv=np.concatenate([p.lv, np.array(lv, int)]), fs=np.concatenate([p.fs, len(p.lv) + np.cumsum(np.array(size, int))]), uv=np.concatenate([p.uv, np.array(uv, float).reshape(-1, 2)]),
             mi=np.concatenate([p.mi, p.mi[own]]) if own else p.mi, mats=p.mats, smooth=np.concatenate([p.sm, p.sm[own]]) if own else p.sm, w={k: ext(x) for k, x in p.w.items()}, at={k: ext(x) for k, x in p.at.items()})
    keep = np.concatenate([full, np.ones(len(own), bool)])
    used = np.zeros(len(q.v), bool)
    used[q.lv[np.repeat(keep, np.diff(q.fs))]] = True
    num = np.cumsum(used) - 1
    return q.keep(keep), num[np.array(rim, int).reshape(-1, 2)]


def hem(p, rim, t, inside=0.0, mat=None, lining=None, soft=.25, N=None):
    """gives the border from clip() a thickness: an edge of depth t, then a strip of lining that runs on for a while on the inner side"""
    if not len(rim):
        return p
    ids, r = np.unique(rim, return_inverse=True)
    r = r.reshape(-1, 2)
    N = (p.normals() if N is None else N)[ids]
    e = np.zeros((len(ids), 3))
    d = p.v[ids][r[:, 1]] - p.v[ids][r[:, 0]]
    np.add.at(e, r[:, 0], d), np.add.at(e, r[:, 1], d)
    back = unit(np.cross(N, unit(e)))
    o = p.v[ids]
    rows = [o, o - N * t * soft + back * -t * soft * .8, o - N * t * (1 - soft) - back * t * soft * .8, o - N * t]
    if inside:
        on = Surface(p)
        for k in (.5, 1):
            q, m = on.near(o + back * inside * k)
            m = np.where((m * N).sum(1, keepdims=True) < 0, -m, m)
            rows.append(q - m * t * 1.12)
    n, k = len(ids), len(rows)
    f = np.concatenate([np.stack([r[:, 1] + i * n, r[:, 0] + i * n, r[:, 0] + (i + 1) * n, r[:, 1] + (i + 1) * n], 1) for i in range(k - 1)])
    q = Part(np.concatenate(rows), f, mat=mat or p.mats[0], w={b: np.tile(x[ids], k) for b, x in p.w.items()}, at={b: np.tile(x[ids], (k,) + (1,) * (x.ndim - 1)) for b, x in p.at.items()})
    L = np.linalg.norm(d, axis=1)
    q.uv = np.tile(np.array([[1, 0], [0, 0], [0, 1], [1, 1]], float), (len(f), 1)) * np.repeat(np.tile(L, k - 1), 4)[:, None]
    if lining and inside:
        q = q.mat(lining, np.arange(len(f)) >= 3 * len(r))
    return p + q


def tubefield(A, R, rows, end, soft):
    """distance to a tapering finger: rows (u, half width, height above, depth below) along R[:,0] from A; rounded off from u = soft to end"""
    f = ramps(rows)

    def fn(P):
        q = (P - A) @ R
        u, v, w = q[:, 0], q[:, 1], q[:, 2]
        a, up, dn = f(u)
        t = np.clip((u - soft) / (end - soft), 0, 1)
        k = np.sqrt(np.maximum(1 - t ** 2.7, 0)) + 1e-3
        k = k * np.sqrt(np.maximum(1 - np.clip(-u / 1.5, 0, 1) ** 2, 0)) + 1e-3                                       # round at the root as well
        v = v - .10 * t * t
        b = np.where(v > 0, up, dn) * k
        a = a * k
        k0 = np.hypot(v / b, w / a)
        k1 = np.hypot(v / (b * b), w / (a * a))
        d = k0 * (k0 - 1) / np.maximum(k1, 1e-6)
        d = np.where(k1 < 1e-5, -np.minimum(a, b), d)
        d = np.where(u > end, np.hypot(np.maximum(d, 0), u - end), np.maximum(d, u - end))
        return np.where(u < -1.4, np.hypot(np.maximum(d, 0), -1.4 - u), d)
    return fn


# ---------------------------------------------------------------- the hand, in centimetres of a real hand of 19 cm; left hand: x to the fingertips, y back of the hand, z to the thumb
#            knuckle            phalanges         thickness  fan in the sculpt  yaw and roll in the rest pose
FINGER = dict(index=((8.95, 1.42, 2.62), (4.1, 2.4, 2.05), 1.04, 9, 0, -7), middle=((9.10, 1.55, .62), (4.35, 2.7, 2.1), 1.07, 2.5, 4.0, 0),
              ring=((8.70, 1.42, -1.32), (4.2, 2.55, 2.1), 1.01, -4.5, .5, 5), little=((8.05, 1.08, -3.12), (3.65, 1.95, 1.9), .90, -13, -4.5, 12))
THUMB = ((2.1, -.55, 2.25), (4.6, 3.3, 2.95))                   # root joint, lengths
DIP = 16                                                        # bend of the last joint, which has no bone


class Hand:
    """places of all joints of a left hand for one rig"""

    def __init__(self, rig_name=RIG, size=SIZE, spread=1.0, curl=None):
        """spread 0: fingers side by side in the sculpture (for mittens). curl: extra bends in degrees, dict(index=(knuckle, middle, tip), ..., thumb=(root, sideways, middle, tip)), see Grip"""
        B, curl = bones(rig_name), curl or {}
        self.rig, self.size, self.spread = rig_name, size, spread
        self.H = B["LHand"]
        d = {b[1:]: self.H[:3, :3].T @ B[b][:3, :3] for b in ("LFinger11", "LFinger12", "LFinger13", "LFinger21", "LFinger22", "LFinger31", "LFinger32")}
        self.dirs = d
        self.f = {}
        for n, (M, L, s, fan, yaw, roll) in FINGER.items():
            b1, b2 = ("Finger21", "Finger22") if n == "index" else ("Finger31", "Finger32")
            M = np.array(M)
            r1 = rot(d[b1][:, 1], -yaw) @ d[b1]
            bend = d[b1].T @ d[b2]                              # the bend of the middle joint, kept in the finger's own plane
            tilt = math.degrees(math.atan2(-bend[1, 0], bend[0, 0]))
            c = curl.get(n, (0, 0, 0))
            r1 = r1 @ rot("x", roll) @ rot("z", -c[0])
            bow = (tilt + c[1], DIP + c[2])
            r2 = r1 @ rot("z", -bow[0])
            r3 = r2 @ rot("z", -bow[1])
            r0 = rot("y", -fan * spread) @ d[b1] @ rot("x", roll)        # straight and fanned out, for the sculpting
            r0 = rot("y", math.degrees(math.atan2(d[b1][2, 0], d[b1][0, 0]))) @ r0
            P2 = M + r1[:, 0] * L[0]
            P3 = P2 + r2[:, 0] * L[1]
            self.f[n] = dict(M=M, L=L, s=s, R0=r0, R=(r1, r2, r3), J=(M, P2, P3), tip=P3 + r3[:, 0] * L[2], bow=bow)
        A, L = np.array(THUMB[0]), THUMB[1]
        r = [d["Finger1%d" % i] for i in (1, 2, 3)]
        J = [A, A + r[0][:, 0] * L[0]]
        J.append(J[1] + r[1][:, 0] * L[1])
        self.t = dict(L=L, R=r, J=J, tip=J[2] + r[2][:, 0] * L[2])
        c = curl.get("thumb", (0, 0, 0, 0))
        T0 = r[0] @ rot("z", -c[0]) @ rot("y", c[1]) @ r[0].T
        q1 = T0 @ r[1] @ rot("z", -c[2])
        q2 = q1 @ r[1].T @ r[2] @ rot("z", -c[3])
        K = [A, A + T0 @ (J[1] - A)]
        K.append(K[1] + q1[:, 0] * L[1])
        self.tc = dict(L=L, R=[T0 @ r[0], q1, q2], J=K, tip=K[2] + q2[:, 0] * L[2])                                 # the thumb after the extra bend
        w = np.array([.32, .38, .30])
        three = [self.f[n] for n in ("middle", "ring", "little")]
        self.J = dict(LFinger11=K[0], LFinger12=K[1], LFinger13=K[2], LFinger21=self.f["index"]["J"][0], LFinger22=self.f["index"]["J"][1],
                      LFinger31=sum(k * f["J"][0] for k, f in zip(w, three)), LFinger32=sum(k * f["J"][1] for k, f in zip(w, three)))

    def world(self, P, side="L"):
        """hand centimetres -> rest pose of the figure"""
        P = np.asarray(P, float) * self.size * CM
        if side == "R":
            P = P * (1, 1, -1)
        H = bones(self.rig)[side + "Hand"]
        return P @ H[:3, :3].T + H[:3, 3]

    def place(self):
        out = {}
        for b, p in self.J.items():
            out[b] = tuple(np.round(self.world(p), 4))
            out["R" + b[1:]] = tuple(np.round(self.world(p, "R"), 4))
        return out


    def settle(self, P):
        """from the sculpted, fanned out hand to the rest pose: new places (still hand centimetres) and the weights on the game's bones"""
        P = np.asarray(P, float)
        names = list(self.f)
        far = np.stack([seg(P, self.f[n]["M"], self.f[n]["M"] + self.f[n]["R0"][:, 0] * sum(self.f[n]["L"])) / self.f[n]["s"] for n in names], 1)
        T, tl = self.t["J"], self.t
        tip = tl["tip"]
        thumb = np.minimum(np.minimum(seg(P, T[0], T[1]), seg(P, T[1], T[2])), seg(P, T[2], tip))
        m = np.exp(-(far - far.min(1, keepdims=True)) / (.16 if self.spread else .7))
        m /= m.sum(1, keepdims=True)
        Q = P.copy()
        W = {b: np.zeros(len(P)) for b in ("LFinger11", "LFinger12", "LFinger13", "LFinger21", "LFinger22", "LFinger31", "LFinger32")}
        off = np.zeros_like(P)
        clear = step(thumb - far.min(1), -1.2, .2)              # the thumb does not belong to the fingers
        for i, n in enumerate(names):
            f = self.f[n]
            q = (P - f["M"]) @ f["R0"]
            u = q[:, 0]
            a, b, c = f["L"]
            w1, w2, w3 = step(u, -1.0, 1.1) * clear, step(u, a - .6, a + .6), step(u, a + b - .5, a + b + .5)
            R1 = f["R"][0]
            p = q.copy()
            for at, ang in ((a + b, f["bow"][1] * w3), (a, f["bow"][0] * w2)):                                      # bends like flesh: along an arc round the joint
                c_, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                x_, y_ = p[:, 0] - at, p[:, 1]
                p[:, 0], p[:, 1] = at + x_ * c_ + y_ * s_, y_ * c_ - x_ * s_
            p = p @ R1.T + f["J"][0]
            off += (p - P) * (m[:, i] * w1)[:, None]
            b1, b2 = ("LFinger21", "LFinger22") if n == "index" else ("LFinger31", "LFinger32")
            up = (self.J[b2] - f["J"][0]) @ R1[:, 0]              # where the game's bone bends this finger
            at = .6 * a + .4 * up
            k2 = step(u, at - .75, at + .75)
            W[b1] += m[:, i] * w1 * (1 - k2)
            W[b2] += m[:, i] * w1 * k2
        # thumb
        ip = seg(P, (2.4, .7, 1.45), self.f["index"]["M"])
        r = ip / np.maximum(ip + seg(P, T[0], T[1]), 1e-6)
        d1 = unit(T[1] - T[0])
        own = step(ip - thumb, -.4, 1.2)
        w1 = np.maximum(step(r, .22, .80), own) * step((P - T[0]) @ d1, -.9, 1.7) * step(far.min(1) * 1.0 + 2.2 - thumb, .2, 1.4)
        u = (P - T[1]) @ tl["R"][1][:, 0]
        w2 = step(u, -.8, .8) * own
        w3 = step((P - T[2]) @ tl["R"][2][:, 0], -.6, .6) * own
        free = 1 - sum(W.values())
        w1 = w1 * free
        W["LFinger11"], W["LFinger12"], W["LFinger13"] = w1 * (1 - w2), w1 * w2 * (1 - w3), w1 * w2 * w3
        for i, b in enumerate(("LFinger11", "LFinger12", "LFinger13")):
            off += ((P - T[i]) @ (self.tc["R"][i] @ tl["R"][i].T).T + self.tc["J"][i] - P) * W[b][:, None]
        rest = np.maximum(1 - sum(W.values()), 0)
        x = P[:, 0] * self.size                                 # behind the wrist the same weights as the skin of Body
        at = np.arange(-23, 3, 2.0)
        f, t1, t2 = (np.interp(x, at, v) for v in ((.65, .35, .12, .02, 0, 0, 0, 0, 0, 0, 0, 0, 0), (.35, .65, .88, .98, .98, .88, .63, .33, .11, .02, 0, 0, 0), (0, 0, 0, 0, .02, .12, .37, .67, .89, .96, .90, .72, .43)))
        k = step(x, -4, -1)
        k, hnd = k[:, None], step(x, -3.6, 2.3)
        low = np.stack([1 - f - t1 - t2, t2, t1, f], 1) * (1 - k) + np.stack([hnd, 1 - hnd, 0 * hnd, 0 * hnd], 1) * k
        for i, b in enumerate(("LHand", "LForearmTwist02", "LForearmTwist01", "LForearm")):
            W[b] = rest * low[:, i]
        return P + off, W


def digit_rows(L, s):
    a, b, c = L
    r = [(-1.4, .86, .74, .90), (0, .93, .88, 1.0), (.22 * a, .99, .86, 1.05), (.42 * a, .97, .80, 1.04), (.52 * a, .95, .79, .97), (.74 * a, .91, .80, 1.0), (a - .5, .93, .85, .93), (a, .99, .92, .82),
         (a + .5, .92, .82, .90), (a + .5 * b, .85, .70, .93), (a + b - .45, .83, .67, .83), (a + b, .86, .69, .74), (a + b + .4, .85, .60, .84), (a + b + .5 * c, .84, .52, .86), (a + b + .8 * c, .76, .46, .76), (a + b + c, .66, .40, .58)]
    return [(u, w * s, x * s, y * s) for u, w, x, y in r]


THUMB_ROWS = [(-1.6, 1.02, .85, 1.05), (0, 1.12, 1.0, 1.10), (.9, 1.0, .88, 1.02), (1.8, .95, .80, .97), (2.8, 1.04, .86, .90), (3.3, 1.10, .88, .80), (3.8, 1.10, .78, .92), (4.6, 1.13, .64, 1.0), (5.4, 1.02, .55, .90), (6.25, .85, .45, .62)]


def sheet(a, b, c, ra, rb, rc):
    """a web of skin: distance to a triangle whose thickness changes from corner to corner"""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    r = np.array([ra, rb, rc])
    e0, e1 = b - a, c - a
    d00, d01, d11 = e0 @ e0, e0 @ e1, e1 @ e1
    den = d00 * d11 - d01 * d01

    def fn(P):
        q = P - a
        x, y = q @ e0, q @ e1
        v, w = (d11 * x - d01 * y) / den, (d00 * y - d01 * x) / den
        best = np.full(len(P), 1e9)
        W = np.stack([1 - v - w, v, w], 1)
        ok = (W >= 0).all(1)
        best[ok] = np.linalg.norm(q[ok] - v[ok, None] * e0 - w[ok, None] * e1, axis=1) - W[ok] @ r
        for (p0, r0), (p1, r1) in (((a, ra), (b, rb)), ((b, rb), (c, rc)), ((c, rc), (a, ra))):
            d = p1 - p0
            t = np.clip((P - p0) @ d / (d @ d), 0, 1)
            best = np.minimum(best, np.linalg.norm(P - p0 - t[:, None] * d, axis=1) - (r0 + (r1 - r0) * t))
        return best
    m = max(ra, rb, rc)
    return dict(fn=fn, box=(np.minimum(np.minimum(a, b), c) - m, np.maximum(np.maximum(a, b), c) + m))


def handfield(h, age=.3, muscle=.5, female=0.0, cloth=False, mitten=False, reach=6.0):
    """the sculpture of the left hand in centimetres, fingers fanned out. cloth: without sinews, as a form for gloves"""
    s = Sculpt()
    f, t = h.f, h.t
    k = h.size * CM
    arm = human.body(dict(female=female), {b: m[:3, 3] for b, m in bones(h.rig).items()}, feet=False)
    R, o = h.H[:3, :3], h.H[:3, 3]
    s.add(lambda P: arm(np.where(P[:, :1] < 3, P, 3) * k @ R.T + o) / k, k=.3, box=(np.array([-reach - 1, -4, -4.5]), np.array([1, 3, 4.5])))
    # ---- wrist and palm
    slim = 1 - .10 * female
    s.ell((.9, .12, .0), (2.6, 1.75 * slim, 2.75 * slim), k=1.0)
    base = dict(index=(2.4, .70, 1.45), middle=(2.4, .82, .45), ring=(2.4, .72, -.60), little=(2.4, .45, -1.60))
    for n, b in base.items():
        s.cap(b, f[n]["M"] - (0, .15, 0), 1.02 * slim, .92 * f[n]["s"], k=.6)
    s.ell((6.2, -.02, -.25), (4.4, 1.02, 3.7 * slim), k=.9)
    for p, r in (((9.9, -.10, 1.75), .80), ((10.0, -.08, -.30), .80), ((9.3, -.12, -2.25), .74)):                    # pads between the fingers
        s.ell(p, (1.35, r, 1.05), k=.7)
    s.ell((4.3, -.50, -2.30), (3.7, 1.15 * slim, 1.45), k=.9, R=rot("y", 6))                                         # ball of the little finger
    T = t["J"]
    d1 = unit(T[1] - T[0])
    s.cap(T[0], T[1], 1.10 * slim, 1.05 * slim, k=.6)
    s.ell(T[0] + d1 * 2.2 + (.55, -.30, -.75), (3.0, (1.35 + .2 * muscle) * slim, 1.65), k=.9, R=basis(d1, (0, 1, 0)))  # ball of the thumb
    s.add(k=.8, **sheet((2.4, .15, 1.9), T[0] + d1 * 4.1 + (.1, .25, -.1), (7.6, .55, 2.9), .95, .62, .72))            # muscle and skin between thumb and index finger
    s.cut("ell", (6.7, -2.10, -.35), (2.7, 1.15 - .2 * cloth, 1.35), k=1.1)                                             # hollow of the palm
    s.cut("cap", (1.2, -2.0, -.45), (4.2, -2.0, -.55), .25, .30, k=1.0)
    # ---- fingers
    kf = 1.5 if mitten else .32
    for n in f:
        M, L, sc = f[n]["M"], f[n]["L"], f[n]["s"] * slim
        e = sum(L)
        s.add(tubefield(M, f[n]["R0"], digit_rows(L, sc), e, e - L[2] * .55), k=kf, box=boxof(M, f[n]["R0"], (-1.5, -1.3, -1.2), (e, 1.2, 1.2)))
    e = t["L"][1] + t["L"][2]
    s.add(tubefield(T[1], t["R"][1], [(u, w * slim, x * slim, y * slim) for u, w, x, y in THUMB_ROWS], e, 4.75), k=.45, box=boxof(T[1], t["R"][1], (-1.6, -1.4, -1.4), (e, 1.4, 1.4)))
    # ---- knuckles, sinews, bones of the wrist
    lean = (.35 + .8 * age) * (1 - .6 * female)
    for n in f:
        M, sc = f[n]["M"], f[n]["s"] * slim
        s.ell(M + (.05, .34 + .12 * lean, 0), (1.0 * sc, .64 * sc, .82 * sc), k=.45)
        if not cloth:
            b = np.array(base[n]) * (.45, 0, .55) + (0, 1.36 + .1 * lean, 0)
            s.line([b, b * .5 + (M + (0, .96 + .1 * lean, 0)) * .5 + (0, .12, 0), M + (-.2, (.92 + .1 * lean) * sc, 0)], [.13, .15, .13], k=.36)
    s.ball((-1.2, 1.0 + .1 * lean, -1.75), .72 * slim, k=.55)
    s.ball((-.2, .0, 2.0 * slim), .75, k=.7)
    return s


VEINS = [[(8.6, 1.70), (7.4, 1.38), (6.2, .85), (4.8, .60), (3.2, .95), (1.4, 1.3), (-.8, 1.5), (-3, 1.3), (-5.9, .9)], [(8.3, -.38), (7.2, -.36), (5.9, .02), (4.8, .60)],
         [(7.8, -2.25), (6.5, -1.95), (5.2, -1.38), (4.0, -1.2), (2.2, -.9), (0, -.6), (-2.5, -.8), (-5.9, -1.1)], [(5.2, -1.38), (4.9, -.45), (4.1, .25), (3.2, .95)], [(6.6, 2.7), (5.2, 2.3), (3.4, 1.9), (1.4, 1.3)]]


def near2(P, line, n=40):
    """distance of 2D points to a smooth drawn line, signed (left +), and how far along it (0-1)"""
    L = path(np.array(line, float), n)
    d = P[:, None] - L[None]
    i = np.argmin((d ** 2).sum(-1), 1)
    t = np.gradient(L, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    e = d[np.arange(len(P)), i]
    return (t[i, 0] * e[:, 1] - t[i, 1] * e[:, 0]), np.linalg.norm(e, axis=1), i / (n - 1)


def handmesh(h, res=.2, tris=7000, iso=0.0, reach=6.0, **kw):
    """the left hand as a mesh in centimetres, reduced to about so many triangles; with veins on the back"""
    key = (h.rig, h.size, h.spread, res, tris, iso, reach, sorted(kw.items()), sorted((k, str(v)) for k, v in {**FINGER, "t": THUMB, "d": DIP}.items()))

    def make():
        s = handfield(h, reach=reach + 1, **kw)
        p = s.mesh(res, lo=(-reach - .5, -8.5, -6.8), hi=(19.2, 3.6, 10.5), snap=2, iso=iso)
        p, _ = clip(p, -reach - p.v[:, 0])                        # clean end at the forearm
        n = p.normals()
        if not kw.get("cloth"):
            p.v -= n * (.16 * step(p.v[:, 0], 1.6 - reach, -reach))[:, None]                                            # runs into the skin of the body's arm
        vein = 0 if kw.get("cloth") else (.25 + .7 * kw.get("age", .3) + .5 * kw.get("muscle", .5)) * (1 - .8 * kw.get("female", 0))
        v = np.zeros(len(p.v))
        up = step(n[:, 1], .15, .6)
        m = np.nonzero(up > 0)[0]
        for l in VEINS:
            _, d, t = near2(p.v[m][:, (0, 2)], l)
            v[m] = np.maximum(v[m], np.exp(-(d / .17) ** 2) * step(t, 0, .25))
        v *= up * vein * step(p.v[:, 0], 9.0, 8.0)
        p.v += n * (.075 * v)[:, None]
        p.at["vein"] = v
        r = tris / 2 / max(1, len(p.lv) - 2 * (len(p.fs) - 1)) * 2
        if r < 1:
            p = p.decimate(r)
        return p.v, p.lv, p.fs, p.uv, p.at
    v, lv, fs, uv, at = saved("hand", key, make)
    return Part(v, lv=lv, fs=fs, uv=uv, mat="skin", at=at)


def nailcolor(skin):
    c = np.array([int(x, 16) for x in (skin[skin.index("#") + 1:][i:i + 2] for i in (0, 2, 4))]) if "#" in skin else np.array((185, 132, 99))
    c = c * .62 + np.array((205, 140, 122)) * .38
    return "#%02x%02x%02x" % tuple(int(min(255, x)) for x in c)


def fingernails(h, slim=1.0):
    return [(f["M"], f["R0"], sum(f["L"]), f["s"] * slim) for f in h.f.values()] + [(h.t["J"][2], h.t["R"][2], h.t["L"][2], 1.25 * slim)]


def nails(todo, s, color="#c98f7c", length=0.0, dirt=.4):
    """nails as thin bent plates on the sculpture s. todo: (a point of the finger's axis, frame with x forward and y up, distance of the tip, size); length: how far they stand over the fingertip (cm)"""
    out = []
    n = 9
    for A, R, e, sc in todo:
        a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, n), indexing="ij")
        u0, u1 = e - 1.32 * sc, e - .13 + length
        u = (u0 + .28 * b ** 2 * sc) * (1 - a) + (u1 - .26 * b ** 2) * a
        w = b * .62 * sc * (1 - .10 * (1 - a) ** 2)
        P = A + np.stack([u, np.full_like(u, 1.6), w], -1).reshape(-1, 3) @ R.T
        q = ((drop(s, P, -R[:, 1]) - A) @ R).reshape(n, n, 3)
        v = np.maximum(q[..., 1], q[:, n // 2:n // 2 + 1, 1] - .45 * sc)
        i = int(np.argmin(np.abs(u[:, n // 2] - (e - .48 * sc))))
        for j in range(i + 1, n):                               # beyond the flesh the plate runs on, a little bent
            v[j] = v[i] + (v[i] - v[i - 2]) / np.maximum(u[i] - u[i - 2], .05) * (u[j] - u[i]) - .10 * (u[j] - u[i]) ** 2
        v = v + .03 * sc + .012 - .05 * np.abs(b) ** 5 - .045 * (1 - a) ** 6
        q = np.stack([u, v, w], -1)
        q = np.concatenate([q, q[-1:] + (-.01, -.05, 0), q[-1:] + (-.22, -.09, 0)])
        g = grid((A + q.reshape(-1, 3) @ R.T).reshape(n + 2, n, 3), mat="plain %s rough=.42 coat=.05 sss=.15 var=.06 bumpy=.03" % color)
        t = np.zeros(((n + 2) * n, 3))
        rim = np.repeat(np.clip((np.linspace(0, 1, n) - .84) / .08, 0, 1), n)
        lun = np.exp(-(((a - .03) / .15) ** 2 + (b / .5) ** 2)).ravel()
        t[:n * n] = rim[:, None] * (np.array([.10, .18, .18]) - .4 * dirt) + lun[:, None] * np.array([.08, .14, .14])
        t[n * n:] = -.35 - .4 * dirt
        g.at["tint"] = t
        out.append(g)
    return join(out)


HEART = [(7.2, -4.1), (7.9, -2.6), (8.3, -1.0), (8.95, .5), (10.0, 1.4)]
HEAD = [(7.5, 3.6), (7.15, 2.0), (6.75, .5), (6.2, -1.2), (5.4, -2.7)]
LIFE = [(7.45, 3.6), (6.6, 2.05), (5.3, .95), (3.6, .30), (1.3, .15)]


def along(P, line):
    """signed distance to a drawn line in 2D (large beyond its ends)"""
    side, d, t = near2(P, line)
    return np.clip(np.where(side >= 0, 1, -1) * (d + np.clip(1 - np.minimum(t, 1 - t) * 6.5, 0, 1) * .05), -2, 2)


def lines(h, P, N, color, age=.3, paint=None):
    """what the skin shows but the mesh cannot: attributes for the wrinkles at the joints (jl, ja) and the lines of the palm (pl), colour of palms, knuckles and fingertips (tint)"""
    n = len(P)
    jl, ja = np.zeros(n), np.zeros(n)
    red = np.zeros(n)
    far = np.stack([seg(P, f["M"], f["M"] + f["R0"][:, 0] * sum(f["L"])) for f in h.f.values()], 1)
    tl = h.t
    sets = [(f["M"], f["R0"], f["L"], f["s"], far[:, i] < far.min(1) + 1e-6) for i, f in enumerate(h.f.values())]
    own = seg(P, tl["J"][1], tl["tip"]) < far.min(1)
    sets = [(A, R, L, sc, m & ~own) for A, R, L, sc, m in sets] + [(tl["J"][1], tl["R"][1], (0, tl["L"][1], tl["L"][2]), 1.2, own)]
    for A, R, L, sc, m in sets:
        q = (P - A) @ R
        u, v, w = q.T
        up = step(N @ R[:, 1], -.25, .45)
        a, b, c = L
        cur = .16 * (w / sc) ** 2
        for at, wide, dor, pal, bow in ((a, .52, .95, 1.0, 1), (a + b, .30, .75, .9, 1), (.52 * a, .15, 0, .9, 0)):
            if at <= 0:
                continue
            x = u - at
            top = np.exp(-((x + cur * bow * np.sign(-x)) / wide) ** 2) * up * dor
            low = np.exp(-(x / .17) ** 2) * (1 - up) * pal
            amp = np.maximum(top, low) * m * (.6 + .6 * age)
            jl = np.where(amp > ja, x / .19 + .5 * (1 - up), jl)
            ja = np.maximum(ja, amp)
            red = np.maximum(red, np.exp(-(x / (.7 * sc)) ** 2) * m * up * (.9 if at == a else .5))
        red = np.maximum(red, step(u, a + b + .5 * c, a + b + c) * m * .55 * (1 - .5 * up))
        red = np.maximum(red, np.exp(-(((u - .1) / .9) ** 2 + (w / .9) ** 2)) * m * up * .8 * (a > 0))
    low = step(-N[:, 1], -.25, .5) * step(P[:, 0], -.6, 1.2)      # palm side
    x = P[:, 0] - .55
    amp = np.exp(-(x / .55) ** 2) * step(-N[:, 1], -.1, .5) * .8
    jl = np.where(amp > ja, x / .62, jl)
    ja = np.maximum(ja, amp)
    c = np.array(mat.rgb(color))
    lum = c @ (.3, .6, .1)
    pale = np.clip(1 - lum / .22, 0, 1)
    palm = c * (1.10, 1.02, 1.05) + np.array((.27, .145, .10)) * pale
    knuckle = c * ((1.02, .80, .76) if pale < .3 else (.74, .70, .70))
    side = step(low, .1, .9)[:, None]
    inner = np.zeros(n)
    for A, R, L, sc, m in sets:
        inner = np.where(m & ((P - A) @ R[:, 0] > .3), step(-(N @ R[:, 1]), -.3, .5), inner)
    side = np.maximum(side, inner[:, None])
    col = c * (1 - side) + palm * side
    red = .42 * red[:, None] * (1 - side * .5)
    col = col * (1 - red) + knuckle * red
    if paint:                                                   # paint=dict(color, on="fingers|tips|back|all|bands", strength)
        k = dict(on="fingers", color="#5a1f12", strength=.85, **{}) | dict(paint)
        u = np.zeros(n)
        for A, R, L, sc, m in sets:
            q = (P - A) @ R[:, 0] / sum(L)
            u = np.where(m, np.maximum(u, q), u)
        x = P[:, 0]
        w = dict(fingers=step(u, .10, .14), tips=step(u, .66, .70), back=step(N[:, 1], .1, .3) * step(x, 1.5, 1.8), all=np.ones(n),
                 bands=step(np.sin(u * 28), .1, .3) * step(u, .1, .12) + step(np.sin(x * 2.6), .3, .5) * step(-x, -1, -.6))[k["on"]] * k["strength"]
        col = col * (1 - w[:, None]) + np.array(mat.rgb(k["color"])) * w[:, None]
    tint = col / c - 1
    pl = np.stack([along(P[:, (0, 2)], l) for l in (LIFE, HEAD, HEART)], 1)
    return dict(jl=jl, ja=ja, pl=pl, pa=step(-N[:, 1], .05, .5) * step(P[:, 0], .4, 1.4), tint=tint)


def patch(m):
    """a Net to add nodes to a finished material: (net, shader, colour, normal)"""
    n = mat.Net.__new__(mat.Net)
    n.m, n.t, n.memo = m, m.node_tree, {}
    b = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")
    get = lambda k: b.inputs[k].links[0].from_socket if b.inputs[k].is_linked else b.inputs[k].default_value
    return n, b, get("Base Color"), get("Normal")


def known(text):
    """registers material texts of other modules (mail, cloth pat=..., inlay) when they are used here"""
    if isinstance(text, str) and text.strip() and text not in mat.DEFINED and text.split()[0] not in mat.KINDS:
        from . import headgear
        headgear.know(text)
    return text


def boxuv(p, k=CM):
    """uv in real lengths, seen from the side each face looks to: for sculpted parts, so that woven and ringed materials show"""
    p, a, b = p.copy(), p.fs[:-1], p.fs[:-1] + 1
    n = np.cross(p.v[p.lv[b]] - p.v[p.lv[a]], p.v[p.lv[a + 2]] - p.v[p.lv[a]])
    ax = np.repeat(np.argmax(np.abs(n), 1), np.diff(p.fs))
    q = p.v[p.lv]
    p.uv = np.stack([np.where(ax == 0, q[:, 1], q[:, 0]), np.where(ax == 2, q[:, 1], q[:, 2])], 1) * k
    return p


def seamed(base, stitch="#b9a988", every=.28, gloss=0.0):
    """any material with rows of stitches on top. Attributes per point: sd (distance to three rows), sl (way along them), sa (strength); jl, ja: wrinkles as in lines(). All in centimetres"""
    def fn(name):
        m = mat.make(base).copy()
        m.name = name
        n, b, col, nm = patch(m)
        sa = n.attr("sa", "Fac")
        groove, thread = None, None
        for i in range(3):
            d = n.math("ABSOLUTE", n.put("ShaderNodeSeparateXYZ", None, i, Vector=n.attr("sd")))
            l = n.put("ShaderNodeSeparateXYZ", None, i, Vector=n.attr("sl"))
            g = n.ramp(d, .11, .03)
            dash = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", l, every)), .5)), .38, .30)
            t = n.math("MULTIPLY", n.ramp(d, .050, .026), dash)
            groove = g if groove is None else n.math("MAXIMUM", groove, g)
            thread = t if thread is None else n.math("MAXIMUM", thread, t)
        groove, thread = n.math("MULTIPLY", groove, sa), n.math("MULTIPLY", thread, sa)
        w = n.math("COSINE", n.math("MULTIPLY", n.math("ADD", n.attr("jl", "Fac"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(6, 3, .6), .5), 1.8)), 6.2832))
        w = n.math("MULTIPLY", n.ramp(w, -.2, 1.0), n.attr("ja", "Fac"))
        deep = n.math("MAXIMUM", groove, n.math("MULTIPLY", w, .8), clamp=True)
        col = n.mix(n.math("MULTIPLY", deep, .55), col, (.012, .009, .007))
        n.set(b.inputs["Base Color"], n.mix(n.math("MULTIPLY", thread, .8), col, mat.rgb(stitch)))
        n.set(b.inputs["Normal"], n.bump(n.math("SUBTRACT", n.math("MULTIPLY", thread, .6), deep), .6, .012, nm))
        if gloss:
            b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = gloss, .22
        return m
    return mat.define("%s, sewn %s %s %s" % (base, stitch, every, gloss), fn)


def fineskin(name, base):
    """the skin of the body with the wrinkles and palm lines of lines()"""
    kw = dict(x.split("=") for x in base.split()[1:] if "=" in x)
    kw = {k: float(v) if v.replace(".", "", 1).isdigit() else v for k, v in kw.items()}
    c = next((x for x in base.split() if x[0] == "#"), "#b98463")
    n, b, col, nm = patch(mat.skin(name, c, **kw))
    wob = n.noise(9, 3, .6)
    w = n.math("COSINE", n.math("MULTIPLY", n.math("ADD", n.attr("jl", "Fac"), n.math("MULTIPLY", n.math("SUBTRACT", wob, .5), 1.5)), 6.2832))
    w = n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(w, .3, 1.0), n.attr("ja", "Fac")), n.ramp(n.noise(14, 2, .5, seed=3), .35, .6, .25, 1))
    xyz = [n.put("ShaderNodeSeparateXYZ", None, i, Vector=n.attr("pl")) for i in range(3)]
    p = None
    for x in xyz:
        l = n.ramp(n.math("ABSOLUTE", n.math("ADD", x, n.math("MULTIPLY", n.math("SUBTRACT", wob, .5), .10))), .09, .02)
        p = l if p is None else n.math("MAXIMUM", p, l)
    deep = n.math("MAXIMUM", w, n.math("MULTIPLY", p, n.attr("pa", "Fac")))
    dark = mat.shade(mat.rgb(c), .42)
    n.set(b.inputs["Base Color"], n.mix(n.math("MULTIPLY", deep, .30), col, (dark[0], dark[1] * .8, dark[2] * .75)))
    cell = n.voronoi(17, feature="DISTANCE_TO_EDGE")              # the small lozenges of the skin
    h = n.math("SUBTRACT", n.math("MULTIPLY", n.ramp(cell, 0, .12), .10), deep)
    n.set(b.inputs["Normal"], n.bump(h, .5, .008, nm))
    return n.m


def skinmat(text=SKIN):
    """name of the hand and foot skin that goes with a body skin"""
    return mat.define("fine" + text, lambda name: fineskin(name, text))


def twosides(p, world, side="both"):
    """a left part with weights in its own centimetres -> one or both sides in the rest pose; world(P, "L"|"R") gives the places"""
    a, b = p.copy(), p.flip()
    a.v, b.v = world(p.v, "L"), world(p.v, "R")
    b.w = {("R" if k[0] == "L" else "L") + k[1:]: x for k, x in p.w.items()}
    return a + b if side == "both" else a if side == "L" else b


GLOVES = dict(plain=dict(t=.10, cuff=5, flare=.25), dress=dict(t=.07, cuff=4, flare=.12), work=dict(t=.17, cuff=8, flare=.7), gauntlet=dict(t=.16, cuff=16, flare=3.6),
              mitten=dict(t=.35, cuff=9, flare=.7, mitten=True), mail=dict(t=.22, cuff=5.5, flare=.25))


def glove(h, style="plain", material="leather #4a3020", fingerless=False, res=.22, tris=6500, lining=None, **over):
    """a glove over the hand, in hand centimetres (sculpting pose). GLOVES: thickness t, length of the cuff, how far it flares out"""
    g = {**dict(mitten=False), **GLOVES[style], **over}
    t = g["t"]
    p = handmesh(h, res, tris, iso=t, reach=g["cuff"] + .6, cloth=True, muscle=.35, age=0, mitten=g["mitten"])
    n = p.normals()
    a = lines(h, p.v, n, "#808080", .5)
    p.at = dict(jl=a["jl"], ja=a["ja"] * (0 if g["mitten"] else .6))
    x, y, z = p.v.T
    back = step(n[:, 1], .2, .6)
    pts = [near2(np.stack([x, z], 1), [(b[0] * .62 + m[0] * .38, b[2] * .62 + m[2] * .38), (m[0] - 1.0, m[2])]) for b, m in
           (((2.4, 0, 1.0), h.f["index"]["M"]), ((2.4, 0, .1), h.f["middle"]["M"]), ((2.4, 0, -.8), h.f["ring"]["M"]))]
    sd = np.stack([np.where(q[0] > 0, 1, -1) * q[1] for q in pts], 1)                                                    # three raised lines of stitching on the back
    p.at.update(sd=np.clip(sd, -2, 2), sl=np.stack([q[2] * 4 for q in pts], 1), sa=back * (style != "mail") * (not g["mitten"]))
    q = np.clip((-x - .8) / max(g["cuff"] - .8, .1), 0, 1)
    p.v = p.v + n * (1, .9, 1) * (g["flare"] * q ** 1.5)[:, None]
    p, r = clip(p, -g["cuff"] - p.v[:, 0] + .12 * p.v[:, 2])
    p = hem(p.mat(material), r, max(t, .14), 2.0, lining=lining)
    if fingerless:
        p, r = clip(p, bareness(h, p.v))
        p = hem(p, r, t + .05)
    return p


def bareness(h, P, cut=.66):
    """how far a point lies beyond the edge of a fingerless glove (cm, negative on the palm)"""
    c = np.full(len(P), -9.0)
    far = np.stack([seg(P, f["M"], f["M"] + f["R0"][:, 0] * sum(f["L"])) for f in h.f.values()], 1)
    th = seg(P, h.t["J"][1], h.t["tip"])
    for i, f in enumerate(h.f.values()):
        own = (far[:, i] <= far.min(1) + 1e-9) & (far[:, i] < th)
        c = np.where(own, (P - f["M"]) @ f["R0"][:, 0] - f["L"][0] * cut, c)
    return np.where(th < far.min(1), (P - h.t["J"][1]) @ h.t["R"][1][:, 0] - h.t["L"][1] * cut, c)


def fingerring(h, finger="ring", material="gold", stone=None, u=1.75, wide=.38):
    """a ring on a finger (in the sculpting pose)"""
    f = h.f[finger]
    rows = ramps(digit_rows(f["L"], f["s"]))
    a, up, dn = (float(x) for x in rows(u))
    t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    c = np.stack([np.full(28, u), np.where(np.sin(t) > 0, up, dn) * np.sin(t) * 1.03, a * np.cos(t) * 1.03], 1)
    p = sweep(c, ring(8, .09, ry=wide / 2), material, up=(1, 0, 0), closed=True)
    if stone:
        p = p + ball(.33, stone, 12, (1.15, .55, 1)).move(u, up + .16, 0) + lathe([(.30, 0), (.42, .06), (.42, .20), (.33, .22)], 16, material).xf(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)).move(u, up + .02, 0)
    return p.xf(np.block([[f["R0"], f["M"][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))


def hands(skin=SKIN, rig_name=RIG, size=SIZE, side="both", age=.3, muscle=.5, female=0.0, nail=None, nail_len=0.0, dirt=.4, paint=None, ring=None,
          gloves=None, style="plain", fingerless=False, tris=7000, res=.2, grip=None, **over):
    """both hands with wrists, in the rest pose of place(). grip: a Grip, closes the fingers round a weapon. skin: the text of the body's skin material. gloves: a material text, style: see GLOVES.
    ring: a metal, or dict(finger, material, stone). paint: dict(color, on='fingers|tips|back|all|bands'). age 0 young .. 1 old"""
    h = Hand(rig_name, size * (1 - .08 * female), 0.0 if style == "mitten" else 1.0)
    out = []
    if not gloves or fingerless:
        p = handmesh(h, res, tris, age=round(age, 2), muscle=round(muscle, 2), female=round(female, 2)).mat(skinmat(skin))
        p.at.update(lines(h, p.v, p.normals(), next((x for x in skin.split() if x[0] == "#"), "#b98463"), age, paint))
        if gloves:
            p = p.keep(np.maximum.reduceat(bareness(h, p.v)[p.lv], p.fs[:-1]) > -.6)
        out += [p, nails(fingernails(h, 1 - .10 * female), handfield(h, cloth=True, female=female), nail or nailcolor(skin), nail_len, dirt)]
    if gloves:
        gloves += " grain=.5 scale=1.7" if gloves.startswith("leather") and "grain" not in gloves else " #8f8c86 size=.6" if gloves == "mail" else ""
        out.append(boxuv(glove(h, style, known(gloves) if style == "mail" else seamed(known(gloves)), fingerless, **over), h.size * CM))
    if ring:
        out.append(fingerring(h, **(ring if isinstance(ring, dict) else dict(material=ring))))
    p = join(out)
    if not grip:
        p.v, p.w = h.settle(p.v)
        return twosides(p, h.world, side)
    both = []
    for s in "LR" if side == "both" else side:
        q, k = p.copy(), Hand(rig_name, h.size, h.spread, grip.curl.get(s))
        q.v, q.w = k.settle(p.v)
        both.append(twosides(q, k.world, s))
    return join(both)


def place(rig_name=RIG, size=SIZE, grip=None):
    """bone -> new rest place, for Figure(..., place=limbs.place())"""
    if not grip:
        return Hand(rig_name, size).place()
    return {b: p for s in "LR" for b, p in Hand(rig_name, size, 1.0, grip.curl.get(s)).place().items() if b[0] == s}


# ---------------------------------------------------------------- holding things
#            bends in degrees at knuckle, middle and last joint; thumb: root, sideways, middle, last joint (these four are added to the rest pose)
POSES = dict(flat=dict(fingers=(4, 6, 4), thumb=(-6, 6, -4, -4)), relaxed=dict(index=(18, 28, 14), middle=(26, 34, 18), ring=(32, 38, 20), little=(34, 38, 20), thumb=(6, 0, 6, 10)),
             fist=dict(index=(72, 98, 58), middle=(78, 100, 60), ring=(82, 100, 60), little=(84, 98, 58), thumb=(4, 3, 61, 63)), point=dict(index=(8, 12, 8), middle=(74, 98, 58), ring=(80, 98, 58), little=(82, 96, 56), thumb=(30, 34, 7, 43)),
             hook=dict(fingers=(30, 80, 45), thumb=(6, 0, 10, 10)), rod=dict(index=(48, 66, 38), middle=(54, 68, 38), ring=(58, 68, 38), little=(60, 66, 36), thumb=(20, -8, 18, 30)))


class Pose:
    """bends for hands(grip=...) without a thing to hold: Pose("fist"), Pose(L="point", R=dict(index=(10, 20, 5), ...)); names: see POSES. For hands that no animation moves (statues, drivers), or to add a bend to all animations"""

    def __init__(self, both=None, rig_name=RIG, size=SIZE, L=None, R=None):
        h = Hand(rig_name, size)
        self.curl, self.fit = {}, np.eye(4)
        for s, p in (("L", L or both), ("R", R or both)):
            p = POSES[p] if isinstance(p, str) else p
            if p:
                c = self.curl[s] = {}
                for n, f in h.f.items():
                    d = f["R"][0][:, 0]
                    k = p.get(n, p.get("fingers", (18, 28, 14)))
                    c[n] = (k[0] - math.degrees(math.atan2(-d[1], math.hypot(d[0], d[2]))), k[1] - f["bow"][0], k[2] - f["bow"][1])
                c["thumb"] = p.get("thumb", (0, 0, 0, 0))


def moves(rig_name=RIG):
    """the best animations of a rig: dict(idle, run, attack, death); a kind is missing when the rig has none"""
    names = rig(rig_name)["anims"]
    own = re.split("[_:]", rig_name.split(":")[-1])[0]
    out = {}
    for k, pats in dict(idle=("_IdleA$", "_Idle[B-D]$", "CombatIdle", "StandingIdle", "Idle"), run=("Run_?FwdA?$", "Run_?Fwd", "StrafeFwd", "RunA$", "Run_2Hand", "Walk_?F", "March"),
                        attack=("_(Attack|Shoot|Fire)(A|_?Melee.?)?$", "Attack(?!.*(Hero|Pose|Death))", "Shoot|Fire|Poke|Stab|Throw"), death=("(?<!Fly)Death_?A$", "Death")).items():
        for p in pats:
            hit = [n for n in names if re.search(p, n) and not re.search("Hero|NoArms|RunStop|FlipUnit", n)]
            if hit:
                out[k] = min(hit, key=lambda n: (not n.startswith(own), len(n), n))
                break
    return out


@functools.lru_cache(128)
def tracks(anim):
    import civrig, gr2
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    n = max(1, int(round(a["Duration"] * civrig.FPS)))
    T, ts, out = np.arange(n + 1) / civrig.FPS, a["TimeStep"], {}
    for t in a["TrackGroups"][0]["TransformTracks"]:
        c = [civrig.fix(t[k + "Curve"], ts) for k in ("Position", "Orientation", "ScaleShear")]
        out[t["Name"]] = gr2.sample(c[0], T, 3, (0, 0, 0)), gr2.sample(c[1], T, 4, (0, 0, 0, 1), quat=True), gr2.sample(c[2], T, 9, (1, 0, 0, 0, 1, 0, 0, 0, 1))
    return n, out


def posed(rig_name, anim, frame=0, places=None):
    """where all bones are in a frame of an animation (4x4 each, world), with bones moved as in Figure(place=places)"""
    sk = rig(rig_name)["skeletons"][0]
    n, tr = tracks(anim)
    i, old, new, out = min(frame, n), sk["world"], {}, {}
    for j, (b, p) in enumerate(zip(sk["names"], sk["parent"])):
        up = sk["names"][p] if p >= 0 else None
        w = old[j].copy()
        w[:3, 3] = places[b] if places and b in places else old[j][:3, 3] + (new[up][:3, 3] - old[p][:3, 3] if up else 0)
        new[b] = w
        l0 = np.linalg.inv(old[p]) @ old[j] if up else old[j]
        l1 = np.linalg.inv(new[up]) @ w if up else w
        if b in tr:
            x, y, z, c = tr[b][1][i]
            m = np.eye(4)
            m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * c), 2 * (x * z + y * c)], [2 * (x * y + z * c), 1 - 2 * (x * x + z * z), 2 * (y * z - x * c)],
                                  [2 * (x * z - y * c), 2 * (y * z + x * c), 1 - 2 * (x * x + y * y)]]) @ tr[b][2][i].reshape(3, 3).T
            m[:3, 3] = tr[b][0][i]
            l1 = l1 @ np.linalg.inv(l0) @ m
        out[b] = out[up] @ l1 if up else l1
    return out


PALM = np.array([(8.5, -.95, 2.1), (8.4, -1.0, .2), (7.8, -1.05, -1.8), (6.4, -.95, 1.2), (6.2, -.95, -.6), (5.6, -1.5, -2.4), (4.6, -1.6, -1.6), (4.8, -1.7, 1.6), (6.6, -.45, 3.0)])


class Grip:
    """how a thing lies in the hands: finds a small move of the thing so that it lies in the palms (.fit, a 4x4 in the space of the attachment point), and how far every finger closes on it (.curl)"""

    def __init__(self, thing, rig_name=RIG, point="WeaponPrimary", anims=None, size=SIZE, fit=1.0, side="both", reach=6.0, press=.06, slide=None, origin=(0, 0, 0)):
        """anims: names, or (name, frame, weight); without it idle, attack and run of the rig. slide: cm the thing is moved along its length; without it its grip (origin) goes to the palm, because every rig of the game
        has the weapon at another distance from the hand. fit: 0 = the thing stays as it is, 1 = up to about 3 cm and 6 degrees. reach: hands farther away than this (cm) do not hold"""
        self.rig, self.size, self.press, self.k = rig_name, size, press, size * CM
        r = rig(rig_name)
        b, off = r["points"][point] if isinstance(r["points"], dict) else dict(r["points"])[point]
        bone, best = r["skeletons"][0]["names"][b], moves(rig_name)
        if anims is None:
            anims = [(best[k], 0, w) for k, w in (("idle", 1.0), ("attack", .8), ("run", .5)) if k in best]
        self.on, self.shots = Surface(thing), []
        P0 = Hand(rig_name, size).place()
        for a in anims:
            a, i, w = (a, 0, 1.0) if isinstance(a, str) else (tuple(a) + (1.0,))[:3]
            W = posed(rig_name, a, i, P0)
            X = np.linalg.inv(W[bone] @ off)
            for s in "LR" if side == "both" else side:
                self.shots.append(dict(anim=a, frame=i, side=s, w=w, M=X @ W[s + "Hand"], W=W))
        self.fit, self.curl, self.start = np.eye(4), {}, np.zeros(3)
        ax, o = int(np.argmax(np.ptp(thing.v, axis=0))), np.array(origin, float)
        if slide is None:                                       # where the palm of the hand at the grip is along the thing: weighted median of the animations
            for s in "RL":
                at = [((q["M"][:3, :3] @ (np.array([7.45, -1.64, .9]) * self.k * (1, 1, 1 if s == "L" else -1)) + q["M"][:3, 3] - o), q["w"]) for q in self.shots if q["side"] == s]
                at = sorted((p[ax], w) for p, w in at if abs(p[ax]) < 3 and np.linalg.norm(np.delete(p, ax)) < .95)
                if at:
                    c = np.cumsum([w for _, w in at])
                    self.start[ax] = at[int(np.searchsorted(c, c[-1] / 2))][0]
                    break
        else:
            self.start[ax] = slide * CM
        self.fit[:3, 3] = self.start
        for q in self.shots:
            q["far"] = float(np.min(self.gap(q, PALM)))
        self.shots = [q for q in self.shots if q["far"] < reach]

        def solve():
            if fit and self.shots:
                self.fit = self.settle(fit)
            for s in "LR":
                mine = [q for q in self.shots if q["side"] == s]
                if mine:
                    self.curl[s] = self.close(mine)
            return self.fit, self.curl
        shape = hashlib.md5(np.round(thing.v, 3).astype(np.float32).tobytes()).hexdigest()
        self.fit, self.curl = saved("grip", (shape, rig_name, point, [(q["anim"], q["frame"], q["side"], q["w"]) for q in self.shots], tuple(np.round(self.start, 4)), size, fit, press, FINGER, THUMB, DIP), solve)

    def gap(self, q, P, r=0.0, T=None):
        """distance in cm of hand points from the surface of the thing (negative inside)"""
        X = np.asarray(P, float) * self.k * (1, 1, 1 if q["side"] == "L" else -1)
        X = X @ q["M"][:3, :3].T + q["M"][:3, 3]
        T = self.fit if T is None else T
        X = (X - T[:3, 3]) @ T[:3, :3]
        c, n = self.on.near(X)
        d = np.linalg.norm(X - c, axis=1)
        return np.where(((X - c) * n).sum(1) < 0, -d, d) / CM - r

    def settle(self, much):
        def cost(x):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rot("z", x[5]) @ rot("y", x[4]) @ rot("x", x[3]), self.start + x[:3] * CM
            c = (np.square(x[:3] / 1.6).sum() + np.square(x[3:] / 3.5).sum()) * .10 / much
            for q in self.shots:
                g = np.sort(self.gap(q, PALM, .05, T))
                c += q["w"] * (min(g[0], 4) ** 2 * (1 if g[0] > 0 else 2.5) + .10 * min(g[1:4].mean(), 4) ** 2)
            return c, T
        x, h = np.zeros(6), np.array([.8, .8, .8, 3, 3, 3], float)
        best = cost(x)
        for _ in range(9):
            for i in (0, 1, 2, 4, 5, 3):
                for d in (h[i], -h[i]):
                    y = x.copy()
                    y[i] += d
                    c = cost(y)
                    while c[0] < best[0] - 1e-6:
                        x, best = y, c
                        y = x.copy()
                        y[i] += d
                        c = cost(y)
            h = h * .62
        return best[1]

    def close(self, shots):
        """bends of all fingers of one hand: they close until they touch"""
        out, flip = {}, np.diag([1, 1, 1 if shots[0]["side"] == "L" else -1])
        h0 = Hand(self.rig, self.size)
        R0 = bones(self.rig)
        S = shots[0]["side"]
        P0 = h0.place()
        for q in shots:                                         # movement of every finger bone in the space of the hand (left hand, cm)
            q["D"] = {}
            for b in ("11", "12", "13", "21", "22", "31", "32"):
                b = "Finger" + b
                rest = R0[S + b].copy()
                rest[:3, 3] = P0[S + b]
                D = np.linalg.inv(q["W"][S + "Hand"]) @ q["W"][S + b] @ np.linalg.inv(rest) @ R0[S + "Hand"]
                q["D"][b] = flip @ D[:3, :3] @ flip, flip @ D[:3, 3] / self.k
        go = lambda q, b, P: P @ q["D"][b][0].T + q["D"][b][1]
        angle = lambda d: math.degrees(math.atan2(-d[1], math.hypot(d[0], d[2])))

        def finger(n, c):
            h = Hand(self.rig, self.size, 1.0, {n: c})
            f, (a, b, e), s = h.f[n], h.f[n]["L"], h.f[n]["s"]
            b1, b2 = ("Finger21", "Finger22") if n == "index" else ("Finger31", "Finger32")
            z, rows = 0, ramps(digit_rows(f["L"], s))
            P = [f["J"][i] + np.outer(np.array(t) * l, f["R"][i][:, 0]) for i, (l, t) in enumerate(((a, (.45, .65, .85)), (b, (.2, .5, .8)), (e, (.2, .5, .78))))]
            r = [rows(o + np.array(t) * l)[2] for o, l, t in ((0, a, (.45, .65, .85)), (a, b, (.2, .5, .8)), (a + b, e, (.2, .5, .78)))]
            for q in shots:
                g = [self.gap(q, go(q, b1, P[0]), r[0] - self.press), self.gap(q, go(q, b2, P[1]), r[1] - self.press), self.gap(q, go(q, b2, P[2]), r[2] - self.press)]
                g = np.concatenate(g) * np.repeat((.75, 1, 1.15), 3)
                z += q["w"] * (np.square(np.clip(g, 0, 2.2)).sum() + 7 * np.square(np.minimum(g, 0)).sum())
                d1, d2 = q["D"][b1][0] @ f["R"][0], q["D"][b2][0] @ f["R"][1]
                m = d1.T @ d2
                k, p = angle(d1[:, 0]), math.degrees(math.atan2(-m[1, 0], m[0, 0]))
                t = f["bow"][1]
                z += .02 * (max(0, -8 - k) ** 2 + max(0, k - 85) ** 2 + max(0, 4 - p) ** 2 + max(0, p - 105) ** 2) + .0012 * (t - 8 - .55 * p) ** 2 + .0007 * max(0, p - 20 - 1.3 * max(k, 0)) ** 2
            return z

        def descend(fn, starts, steps):
            best = min(((fn(c), tuple(c)) for c in starts), key=lambda v: v[0])
            for h in steps:
                again = True
                while again:
                    again = False
                    for i in range(len(best[1])):
                        for d in (h, -h):
                            c = list(best[1])
                            c[i] += d
                            v = fn(c)
                            if v < best[0] - 1e-6:
                                best, again = (v, tuple(c)), True
            return best[1]
        for n in FINGER:
            out[n] = descend(lambda c: finger(n, c), [(a, b, c) for a in (-15, 5, 25, 45) for b in (-15, 10, 35, 60) for c in (0, 25)], (8, 4, 2))
        self.done = Hand(self.rig, self.size, 1.0, out)

        def thumb(c):
            h = Hand(self.rig, self.size, 1.0, {"thumb": c})
            t, z, rows = h.tc, 0, ramps(THUMB_ROWS)
            a, b = t["L"][1:]
            P = [t["J"][1] + np.outer(np.array((.25, .6, .9)) * a, t["R"][1][:, 0]), t["J"][2] + np.outer(np.array((.2, .5, .8)) * b, t["R"][2][:, 0])]
            r = np.concatenate([rows(np.array((.25, .6, .9)) * a)[2], rows(a + np.array((.2, .5, .8)) * b)[2]])
            for q in shots:
                X = np.concatenate([go(q, "Finger12", P[0]), go(q, "Finger13", P[1])])
                g = self.gap(q, X, r - self.press) * (.6, .8, 1, 1.1, 1.2, 1.2)
                z += q["w"] * (np.square(np.clip(g, 0, 2.5)).sum() + 7 * np.square(np.minimum(g, 0)).sum())
                for n in ("index", "middle"):                   # keeps clear of the fingers
                    f = self.done.f[n]
                    b1, b2 = ("Finger21", "Finger22") if n == "index" else ("Finger31", "Finger32")
                    J = [go(q, b1, f["J"][0]), go(q, b2, f["J"][1]), go(q, b2, f["J"][2]), go(q, b2, f["tip"])]
                    d = np.minimum.reduce([seg(X, J[i], J[i + 1]) for i in range(3)]) - r - .74
                    z += 6 * np.square(np.minimum(d, 0)).sum()
            c = np.array(c)
            return z + .0012 * (c[0] ** 2 + c[1] ** 2) + .02 * (np.square(np.maximum(np.abs(c[:2]) - 38, 0)).sum() + max(0, -14 - c[2]) ** 2 + max(0, c[2] - 50) ** 2 + max(0, -12 - c[3]) ** 2 + max(0, c[3] - 65) ** 2)
        out["thumb"] = descend(thumb, [(a, b, c, d) for a in (-15, 5, 25) for b in (-25, 0, 25) for c in (0, 25) for d in (0, 30)], (8, 4, 2))
        return out


def hold(f, thing, point="WeaponPrimary", label="weapon", anims=None, side="both", fit=1.0, size=SIZE, reach=6.0, how=None, slide=None, **look):
    """puts a thing into the hands of a Figure: adds it, adds the hands with the fingers closed on it, and sets the finger bones. side: which hands.
    slide: cm along the thing when its grip should not simply lie in the palm. how: for things from blade.py a name of blade.HOLDS (sword spear pike axe shield bow left ...) instead of the point. look: options of hands(). Returns the Grip"""
    at = (0, 0, 0)
    if how:
        slide = 0 if "shield" in how and slide is None else slide
        from . import blade
        point, turn, at = blade.HOLDS[how]
        thing = (thing.rot("y", -90) if turn else thing).move(np.array(at, float))
    own = size * (1 - .08 * look.get("female", 0))
    g = Grip(thing, f.rig_name, point, anims, own, fit, side, reach, slide=slide, origin=at)
    f.hold(thing.xf(g.fit), point, label)
    f.add(hands(rig_name=f.rig_name, size=size, side=side, grip=g, **look), "hands")
    seat(f, place(f.rig_name, own, g), side)
    return g


def seat(f, places, side="both"):
    """moves finger bones of a Figure that exists already"""
    f.sk = dict(f.sk, world=f.sk["world"].copy())
    for b, p in places.items():
        if side == "both" or b[0] == side:
            f.sk["world"][f.names.index(b)][:3, 3] = p


# ================================================================ the foot, in centimetres; left foot: x to the toes, y to the little toe, z up from the ground, origin under the ankle
class Foot:
    """places of one rig, the shape of the bare leg, weights"""

    def __init__(self, rig_name=RIG, build=None):
        B = bones(rig_name)
        J = {b: m[:3, 3] for b, m in B.items()}
        A, T, K, H = (J["L" + n] for n in ("Foot", "Toe1", "Shin", "Leg"))
        d = unit((T - A) * (1, 1, 0))
        self.R, self.o = np.stack([d, (-d[1], d[0], 0), (0, 0, 1)], 1), A * (1, 1, 0)
        self.A, self.T, self.K, self.H = (self.local(x) for x in (A, T, K, H))
        self.rig, self.build, self.J = rig_name, dict(build or {}), J
        self.body = human.body(self.build, J, feet=False)
        self.table = saved("leg2", (rig_name, sorted(self.build.items())), self._table)

        t = self.table
        for _ in range(14):                                     # simpler shape for the shafts of boots
            t = (np.roll(t, 1, 1) + 2 * t + np.roll(t, -1, 1)) / 4
            t = (np.concatenate([t[:1], t[:-1]]) + 2 * t + np.concatenate([t[1:], t[-1:]])) / 4
        self.blur = np.maximum(t, self.table)

    def local(self, P):
        return (np.asarray(P, float) - self.o) @ self.R / CM

    def world(self, P, side="L"):
        return (np.asarray(P, float) * CM @ self.R.T + self.o) * (1, 1 if side == "L" else -1, 1)

    def leg(self, P):
        """distance to the bare leg (without the foot)"""
        return self.body(self.world(P)) / CM

    def axis(self, z):
        """middle of the leg at height z"""
        z = np.asarray(z, float)
        q = [np.interp(z, [self.A[2], self.K[2], self.H[2]], [0, self.K[i], self.H[i]]) for i in (0, 1)]
        return np.stack(q + [z], -1)

    def _table(self):
        z, a = np.meshgrid(np.arange(19, 93.0), np.arange(72) * np.pi / 36, indexing="ij")
        c = self.axis(z.ravel())
        e = np.stack([np.cos(a), np.sin(a), 0 * a], -1).reshape(-1, 3)
        return march(self.leg, c, e).reshape(z.shape)

    def radius(self, z, a, soft=False):
        """half thickness of the bare leg at height z (19-92 cm, below as at 19) in direction a (0 front, 90 degrees outside)"""
        i, j = np.clip(np.asarray(z, float) - 19, 0, 72.999), (np.asarray(a, float) * 36 / np.pi) % 72
        i0, j0 = i.astype(int), j.astype(int) % 72
        u, v, T, j1 = i - i0, j - np.floor(j), self.blur if soft else self.table, (j0 + 1) % 72
        return (T[i0, j0] * (1 - v) + T[i0, j1] * v) * (1 - u) + (T[i0 + 1, j0] * (1 - v) + T[i0 + 1, j1] * v) * u

    def weights(self, P):
        x, z = P[:, 0], P[:, 2]
        toe = step(x, self.T[0] - 3.2, self.T[0] + 3.2) * step(z, 10, 7)
        mid = self.A[2] - 1.4 - 3.2 * np.clip(-x / 3, 0, 1)
        shin = step(z - mid, -4.6, 4.6)
        thigh = step(z, self.K[2] - 5, self.K[2] + 6)
        return dict(LToe1=toe * (1 - shin), LFoot=(1 - toe) * (1 - shin), LShin=shin * (1 - thigh), LLeg=shin * thigh)

    def finish(self, p, side="both", pose=None):
        """centimetres -> both sides in the rest pose, with weights"""
        p = p.copy()
        if pose:
            p.v = pose(p.v)
        for k in ("s", "a", "nn"):
            p.at.pop(k, None)
        p.w = {b: w for b, w in self.weights(p.v).items() if w.max() > .004}
        return twosides(p, self.world, side)


def march(fn, c, e, t0=.6, n=36):
    """how far it is from the points c along e to the surface fn = 0"""
    t = np.full(len(c), float(t0))
    for _ in range(n):
        t = np.maximum(t - np.clip(fn(c + e * t[:, None]), -3, 3) * .92, .02)
    return t


#             root joint       middle joint      tip             half widths: root, middle, pad, end
TOES = dict(big=((12.6, -2.75, 2.3), (16.6, -2.75, 1.75), (20.2, -2.35, 1.15), (1.25, 1.18, 1.42, 1.05)), second=((13.0, -.55, 2.35), (17.0, -.42, 2.0), (19.9, -.30, .85), (.88, .80, .88, .68)),
            third=((12.6, .85, 2.2), (16.0, 1.05, 1.85), (18.65, 1.22, .80), (.82, .74, .83, .64)), fourth=((11.9, 2.15, 2.0), (14.9, 2.42, 1.7), (17.25, 2.62, .76), (.78, .72, .81, .62)),
            little=((10.8, 3.35, 1.8), (13.4, 3.75, 1.45), (15.35, 3.90, .72), (.78, .72, .82, .62)))


def footfield(F, age=.3, female=0.0, tabi=False):
    """sculpture of the left foot with the ankle, in centimetres; tabi: only the big toe stands apart"""
    s = Sculpt()
    s.add(F.leg, k=.3, box=(np.array([-9, -8, 13]), np.array([9, 8, 30])))
    n = 1 - .08 * female
    s.cap((.0, 0, 17.5), (-.5, 0, 8.5), 2.72 * n, 2.95 * n, k=1.6)
    s.cap((-3.4, 0, 18), (-4.7, 0, 6.5), 1.0, 1.35, k=1.7)                                         # achilles tendon
    s.ell((-2.7, .05, 3.1), (4.0, 3.05 * n, 3.3), k=1.4)                                           # heel
    s.ell((-3.2, .05, 1.5), (3.5, 2.85 * n, 1.6), k=.8)
    s.cap((.6, -.35, 6.6), (9.2, -.9, 3.35), 3.25 * n, 1.95 * n, k=1.6)                             # instep
    s.cap((-2.8, 1.25, 2.0), (9.2, 2.75, 1.75), 1.95 * n, 1.75 * n, k=1.0)                          # outer edge
    s.ell((9.8, .15, 2.35), (4.4, 4.3 * n, 1.75), k=1.2)
    s.cap((9.6, -2.35, 2.35), (12.9, -2.75, 2.05), 2.1 * n, 1.85 * n, k=.9)                         # ball of the big toe
    s.ball((10.3, -4.15, 2.3), .85, k=.8)
    s.ell((9.9, 3.55, 1.65), (2.2, 1.65 * n, 1.55), k=.8)
    s.ball((-.2, -3.0 * n, 8.7), 1.05, k=1.1)                                                       # ankle bones
    s.ball((-1.2, 3.0 * n, 7.6), 1.05, k=1.1)
    s.cut("ell", (-2.9, -3.7, 9.8), (1.1, 1.2, 3.0), k=1.5)
    s.cut("ell", (-3.4, 3.75, 10.0), (1.0, 1.2, 3.2), k=1.5)
    s.cut("ell", (3.9, -4.9, -.6), (6.0, 2.9, 3.0), k=1.6)                                          # arch
    if not tabi:
        for x, y, z0 in ((12.4, -2.75, 7.6), (12.6, -.55, 7.6), (12.2, .85, 7.4), (11.5, 2.15, 7.1), (10.4, 3.3, 6.8)):      # sinews to the toes
            P = path([(3.6, -.7 + .12 * y, 12), (6.8, .5 * y - .5, 12), (x - 2.0, y * .92, 12), (x, y, 12)], 9)
            s.line(drop(s, P, (0, 0, -1)) - (0, 0, .20 - .06 * age), [.05, .10, .14, .16, .16, .16, .16, .14, .10], k=.42)
    for i, (r, m, e, w) in enumerate(TOES.values()):
        r, m, e = (np.array(q, float) for q in (r, m, e))
        w = np.array(w) * n
        k = .9 if tabi and i else .16
        if tabi and i:
            r, m, e = r + (0, .1, 0), m + (0, .1, .1), e + (.1, .1, .35)
        pad = e - unit(e - m) * w[3] * 1.05
        s.line([r - (1.6, 0, 0), r, r * .5 + m * .5 + (0, 0, .12 if i else 0), m, m * .4 + pad * .6 + (0, 0, .05), pad], [w[0] * 1.05, w[0], (w[0] + w[1]) / 2, w[1], w[1] * .9, w[2] * .80], k=.5 if not tabi else k)
        s.ell(pad + (-.1, 0, -.02), (w[3] * 1.25, w[2], min(w[2] * .82, pad[2] + .02)), k=k + .1)
        if i == 0:
            s.ell((17.6, -2.7, 1.35), (2.2, 1.38 * n, 1.05), k=.3)
    if tabi:
        s.cut("cap", (14.6, -1.38, 5), (24, -1.05, 5), .20, .26, k=.12)
    fn = floor(s)

    def joined(P):                                              # runs over into the leg of the body, its border just below the skin there
        z = P[:, 2]
        w = step(z, 13, 18.4)
        i = w > 0
        d = fn(P)
        d[i] = d[i] * (1 - w[i]) + F.leg(P[i]) * w[i] + .16 * step(z[i], 18.8, 20.4)
        return d
    return joined


def floor(fn, k=.25):
    """cuts a form flat at z = 0"""
    return lambda P: smax(fn(P), -P[:, 2], k)


def footmesh(F, res=.24, tris=6500, iso=0.0, top=20.6, **kw):
    """the left foot as a mesh up to the height top"""
    from .sdf import mesh_of

    def make():
        fn = footfield(F, **kw)
        p = mesh_of(lambda P: fn(P) - iso, res, (-9, -7, -.6), (22, 7.5, top + 1), snap=2)
        p, _ = clip(p, p.v[:, 2] - top)
        r = tris / max(1, len(p.lv) - 2 * (len(p.fs) - 1))
        p = p.decimate(r) if r < 1 else p
        return p.v, p.lv, p.fs, p.uv
    v, lv, fs, uv = saved("foot", (F.rig, sorted(F.build.items()), res, tris, iso, top, sorted(kw.items()), sorted(TOES.items())), make)
    return Part(v, lv=lv, fs=fs, uv=uv, mat="skin")


def toenails():
    out = []
    for i, (r, m, e, w) in enumerate(TOES.values()):
        m, e = np.array(m), np.array(e)
        R = basis(e - m, (0, -.10 if i == 0 else .12, 1))
        out.append((m, R, np.linalg.norm(e - m) - .06, w[2] * (1.0 if i == 0 else .88)))
    return out


def footlines(P, N, color, age=.3, paint=None):
    """wrinkles at the toe joints and the ankle, colour of sole, heel and toes: attributes as in lines()"""
    n = len(P)
    x, y, z = P.T
    jl, ja, red = np.zeros(n), np.zeros(n), np.zeros(n)
    axes = [tuple(np.array(q, float) for q in t[:3]) for t in TOES.values()]
    far = np.stack([np.minimum(seg(P, r, m), seg(P, m, e)) for r, m, e in axes], 1)
    up = step(N[:, 2], -.1, .4)
    for i, (r, m, e) in enumerate(axes):
        own = far[:, i] <= far.min(1) + 1e-9
        for at, d, wide, amp in ((m, e - r, .36, .8), (m * .35 + e * .65, e - m, .2, .5 if i else 0)):
            u = (P - at) @ unit(d)
            a = np.exp(-(u / wide) ** 2) * own * up * amp * (.6 + .6 * age)
            jl = np.where(a > ja, u / .2, jl)
            ja = np.maximum(ja, a)
            red = np.maximum(red, np.exp(-(u / .7) ** 2) * own * up * .8)
        red = np.maximum(red, own * step((P - m) @ unit(e - m), .8, 2.4) * .6)
    u = np.hypot(x - 7.5, z - 12.5) - 5.6                        # bend of the ankle
    a = np.exp(-(u / 1.0) ** 2) * step(x, 0, 2.5) * .35
    jl, ja = np.where(a > ja, np.arctan2(12.5 - z, 7.5 - x) * 7, jl), np.maximum(ja, a)
    red = np.maximum(red, step(-x, 3.5, 5.5) * step(z, 6.0, 3.0) * .7)
    red = np.maximum(red, np.exp(-(np.linalg.norm(P - (-1.2, 3.4, 7.6), axis=1) / 1.5) ** 2) * .7)
    c = np.array(mat.rgb(color))
    pale = np.clip(1 - c @ (.3, .6, .1) / .22, 0, 1)
    sole = step(step(1.1 - z, 0, .9) + step(-N[:, 2], .3, .8), .3, 1)[:, None]
    red = .45 * red[:, None] * (1 - .5 * sole)
    col = c * (1 - sole) + (c * (1.05, .98, 1.0) + np.array((.22, .12, .08)) * pale) * sole
    col = col * (1 - red) + c * ((1.02, .78, .72) if pale < .3 else (.76, .72, .72)) * red
    if paint:
        k = dict(on="sole", color="#7d1a16", strength=.8) | dict(paint)
        w = dict(sole=step(z, 1.5, 1.2), edge=step(z, 2.3, 2.0), toes=step(x - .55 * np.abs(y + 1.5) * -1, 14.6, 15.2))[k["on"]] * k["strength"]
        col = col * (1 - w[:, None]) + np.array(mat.rgb(k["color"])) * w[:, None]
    return dict(jl=jl, ja=ja, tint=col / c - 1)


def feet(skin=SKIN, rig_name=RIG, side="both", build=None, age=.3, female=0.0, nail=None, dirt=.3, paint=None, lift=0.0, top=20.6, tris=6500, F=None, raw=False):
    """bare feet with toes, up to the height top (cm); use Body(feet=False) for the rest of the man. lift: stands so high (soles of sandals).
    paint: dict(color, on='sole|toes|edge')"""
    F = F or Foot(rig_name, build)
    p = footmesh(F, tris=tris, top=top, age=round(age, 2), female=round(female, 2)).mat(skinmat(skin))
    p.at.update(footlines(p.v, p.normals(), next((x for x in skin.split() if x[0] == "#"), "#b98463"), age, paint))
    p = p + nails(toenails(), footfield(F, female=female), nail or nailcolor(skin), 0, dirt)
    if lift:
        p.v[:, 2] += lift * step(p.v[:, 2], 12, 4)
    return p if raw else F.finish(p, side)


# ================================================================ footwear
class Surface:
    """quick projection onto any parts: straps, laces and buckles follow what lies below them"""

    def __init__(self, *parts):
        p = join(parts)
        self.tree = BVHTree.FromPolygons(p.v.tolist(), [f.tolist() for f in p.faces()])

    def near(self, P):
        r = [self.tree.find_nearest(Vector(q)) for q in np.asarray(P, float)]
        return np.array([x[0] for x in r], float), np.array([x[1] for x in r], float)

    def ray(self, O, D, far=60.0):
        out = []
        for o, d in zip(np.asarray(O, float), np.broadcast_to(np.asarray(D, float), np.shape(O))):
            h = self.tree.ray_cast(Vector(o), Vector(d), far)[0]
            out.append(o if h is None else h)
        return np.array(out, float)


def chains(rim):
    """border pairs -> ordered runs of points; the last point repeats the first in closed ones"""
    nx = {int(a): int(b) for a, b in rim}
    start = [a for a in nx if a not in set(nx.values())]
    out = []
    while nx:
        a = start.pop() if start else next(iter(nx))
        run = [a]
        while run[-1] in nx:
            run.append(nx.pop(run[-1]))
        out.append(run)
    return out


def sew(p, rim, rows=(.28,), reach=1.6):
    """marks up to three rows of stitches along a border, so many centimetres from it"""
    n = len(p.v)
    d, l = np.full(n, 9.0), np.zeros(n)
    for run in chains(rim):
        Q = p.v[run]
        if len(Q) < 3:
            continue
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        m = max(len(Q), int(L[-1] / .35))
        t = np.linspace(0, L[-1], m)
        Q = np.stack([np.interp(t, L, Q[:, i]) for i in range(3)], 1)
        for ix in np.array_split(np.arange(n), max(1, n * m // 2000000 + 1)):
            e = np.linalg.norm(p.v[ix][:, None] - Q[None], axis=2)
            j = e.argmin(1)
            e = e[np.arange(len(ix)), j]
            b = e < d[ix]
            d[ix[b]], l[ix[b]] = e[b], t[j[b]]
    k = [d - r for r in rows][:3] + [np.full(n, 9.0)] * (3 - len(rows))
    p.at.update(sd=np.clip(np.stack(k, 1), -reach, reach), sl=np.stack([l] * 3, 1), sa=np.ones(n))
    return p


class Q:
    """the coordinates of a part by name, to write conditions with: x y z (cm), s (way along the boot, 0 = ankle), a (degrees round it: 0 front, 90 outside, 180 back, -90 inside)"""

    def __init__(self, p):
        self.x, self.y, self.z = p.v.T
        self.s = p.at["s"]
        self.a = np.degrees(np.arctan2(p.at["ay"], p.at["ax"]))


#          x    inside outside  top   middle line    (form of a man's shoe on a flat sole, outside of the leather)
LAST = [(-7.4, 2.7, 2.7, 6.0, 0), (-5.5, 3.25, 3.25, 8.5, 0), (-3, 3.45, 3.5, 10.2, 0), (0, 3.4, 3.6, 11.0, 0), (3, 3.2, 3.75, 10.6, 0), (5.5, 3.35, 4.05, 9.3, 0), (8, 3.9, 4.65, 7.6, 0),
        (10.5, 4.7, 5.15, 6.1, -.05), (12.5, 5.05, 5.35, 5.2, -.1), (14.5, 4.95, 5.2, 4.6, -.15), (16.5, 4.5, 4.6, 4.2, -.3), (18.5, 3.75, 3.6, 3.9, -.45), (21.3, 2.6, 2.3, 3.5, -.7)]
#            length  width  roundness  height
TOE = dict(round=(21.4, 1.0, 2.3, 1.0), square=(21.2, 1.06, 5.0, 1.0), blunt=(21.3, 1.06, 2.9, 1.10), almond=(22.4, .86, 2.1, .95), point=(24.0, .50, 1.7, .9), wide=(21.0, 1.12, 3.2, 1.12), sharp=(26.0, .30, 1.5, .8))


class Boot:
    """a left shoe on a flat sole, in the centimetres of Foot. Cut pieces out of its form with cut(), add soles, straps, laces; done() gives the finished pair"""

    def __init__(self, height=12.0, toe="round", ease=(.6, .7, .8), sole=.8, heel=2.2, spring=.6, curl=0.0, soft=.4, slouch=0.0, fat=0.0, width=1.0, straight=False, rig_name=RIG, build=None, F=None, na=40, fine=.85):
        self.F = F or Foot(rig_name, build)
        self.length, self.tw, self.power, self.th = TOE[toe] if isinstance(toe, str) else toe
        self.height, self.ease, self.sole, self.heel, self.spring, self.curl, self.fat, self.width = height, ease, sole, heel, spring, curl, fat, width
        rows = np.array(LAST, float)
        if straight:                                            # both shoes alike, as they were before 1850
            rows[:, 1:3] = rows[:, 1:3].mean(1, keepdims=True)
            rows[:, 4] *= .4
        self.rows = ramps(rows)
        self.parts = []
        self.make(na, fine, soft, slouch)

    # ---- form
    def plan(self, x):
        """half widths inside and outside, height, middle line of the shoe at x, closed at both ends"""
        u = np.where(x > 14, 14 + (x - 14) * 7.3 / (self.length - 14), x)
        wi, wo, top, mid = self.rows(u)
        f = (1 + (self.tw - 1) * step(u, 13, 20)) * self.width
        e = np.where(u > 16.5, np.clip((u - 16.5) / 4.8, 0, 1), np.clip((-4.0 - u) / 3.4, 0, 1))
        p = np.where(u > 16.5, self.power, 2.1)
        k = np.maximum(1 - e ** p, 0) ** (1 / p) + 1e-3
        return wi * f, wo * f, top * (1 + (self.th - 1) * step(u, 8, 15)), mid, k

    def last(self, P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2] - self.sole
        x1 = self.length
        wi, wo, top, mid, k = self.plan(np.clip(x, -7.4, x1))
        zw = np.minimum(1.8, .42 * top)
        v, w = z - zw, y - mid
        a, b, n = np.where(w > 0, wo, wi) * k + self.fat, np.where(v > 0, (top - zw) * k + self.fat, zw * k ** .3), np.where(v > 0, 2.25, 5.0)
        p, q = np.abs(w) / a, np.abs(v) / b
        f = (p ** n + q ** n) ** (1 / n) + 1e-9
        g = np.hypot((p / f) ** (n - 1) / a, (q / f) ** (n - 1) / b)
        d = np.maximum((f - 1) / np.maximum(g, 1e-6), -6)
        end = np.maximum(x - x1 - self.fat, -7.4 - self.fat - x)
        return np.where(end > 0, np.hypot(np.maximum(d, 0), end), d)

    def shaft(self, P):
        c = self.F.axis(P[:, 2])
        q = P[:, :2] - c[:, :2]
        z = np.maximum(P[:, 2], 9)
        r = self.F.radius(z, np.arctan2(q[:, 1], q[:, 0]), True) + np.interp(z, (13, .5 * self.height + 8, max(self.height, 24)), self.ease) + self.fat
        return np.maximum((np.hypot(q[:, 0], q[:, 1]) - r) * .95, 6 - P[:, 2])

    def form(self, P):
        """distance to the smooth form"""
        return smin(self.last(P), self.shaft(P), 2.2)

    def make(self, na, fine, soft, slouch):
        """rings from the top of the shaft, round the ankle, out to the toe"""
        V, top, x1 = np.array([11.0, 0, 17.5]), max(self.height + 4.5, 19), self.length
        c, U = [], []
        z = [17.5]
        while z[-1] < top:
            z.append(z[-1] + (.75 if soft + slouch > .3 and z[-1] < 26 + 60 * slouch else 1.5) / fine)
        for h in z[:0:-1]:
            c.append(self.F.axis(h)), U.append((1, 0, 0))
        for t in np.linspace(0, 90, int(29 * fine)):
            u = np.array([math.cos(math.radians(t)), 0, math.sin(math.radians(t))])
            c.append(V - u * np.interp(t, (0, 45, 90), (V[0] - self.F.axis(17.5)[0], 13.7, 14.3 - self.sole))), U.append(u)
        for x in np.concatenate([np.arange(11.8, x1 - 5, .95 / fine), x1 - 5 + 5 * np.sin(np.linspace(0, np.pi / 2, int(9 * fine) + 1))[:-1]]):
            w = self.plan(np.array([x]))
            c.append((x, float(w[3][0]), self.sole + min(1.8, .42 * float(w[2][0])))), U.append((0, 0, 1))
        c, U = np.array(c, float), np.array(U, float)
        A = np.arange(na) * 2 * np.pi / na
        e = U[:, None] * np.cos(A)[None, :, None] + np.array([0, 1.0, 0]) * np.sin(A)[None, :, None]
        n, self.na = len(c), na
        o = np.repeat(c, na, 0)
        P = (o + e.reshape(-1, 3) * march(self.form, o, e.reshape(-1, 3))[:, None]).reshape(n, na, 3)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, na // 4], axis=0), axis=1))])
        s -= s[np.argmin(np.linalg.norm(c - (1.3, 0, 7.8), axis=1))]
        p = grid(P, wrap=True, mat="leather", flip=True)
        tip = np.array([x1, float(self.plan(np.array([x1]))[3][0]), c[-1][2]])
        k = (n - 1) * na
        cap = Part(np.concatenate([P[-1], tip[None]]), [((j + 1) % na, j, na) for j in range(na)], mat="leather")
        cap = cap if cap.normals()[:, 0].mean() > 0 else cap.flip()
        p = Part(np.concatenate([p.v, tip[None]]), lv=np.concatenate([p.lv, np.where(cap.lv == na, k + na, k + cap.lv)]), fs=np.concatenate([p.fs, len(p.lv) + cap.fs[1:]]), uv=np.concatenate([p.uv, cap.uv]), mat="leather")
        S, a = np.append(np.repeat(s, na), s[-1]), np.append(np.tile(A, n), 0)
        i0 = int(np.argmin(np.abs(s)))
        way = []
        for j in (0, na // 2):                                  # ways along the instep and down the heel
            l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, j], axis=0), axis=1))])
            way.append(np.append(np.repeat(l - l[i0], na), l[-1] - l[i0]))
        N = p.normals()
        p.v = p.v + N * self.folds(p.v, way, a, soft, slouch)[:, None]
        p.at = dict(s=S, ax=np.cos(a), ay=np.sin(a), nn=p.normals())
        self.base = p
        self.surface = Surface(p)

    def folds(self, P, way, a, soft, slouch):
        """creases of worn leather at the ankle, over the heel, across the toes; slouch: a shaft that sags"""
        B = np.abs((a + np.pi) % (2 * np.pi) - np.pi)           # 0 in front .. pi behind
        d = np.zeros(len(P))
        r = np.random.default_rng(7)

        def fold(s0, deep, w, back, spread, tilt=0.0):
            t = (way[back] - s0 - tilt * np.sin(a) - .25 * w * np.sin(2.3 * a + s0)) / w
            q = (np.pi - B if back else B) / spread
            return -deep * (np.exp(-t * t) - .55 * np.exp(-((np.abs(t) - 1.75) / .75) ** 2)) * np.exp(-q ** 4)
        for s0, k, w, t in ((-3.4, .30, .85, .5), (-1.2, .46, .80, -.4), (.9, .46, .80, .35), (3.0, .26, .80, -.3)):
            d += fold(s0, soft * k, w, 0, 1.3, t)
        for s0, k, w, t in ((-10.5, .26, 1.4, -.6), (-7.0, .40, 1.3, .5), (-3.6, .24, 1.2, -.4)):
            d += fold(s0, soft * k, w, 1, 1.2, t)
        x0 = way[0][np.argmin(np.abs(P[:, 0] - 12.2) + 3 * B)]
        for s0, k, w, t in ((x0 - 1.0, .18, .6, .5), (x0 + .7, .26, .6, .3), (x0 + 2.3, .14, .6, 0)):
            d += fold(s0, soft * k, w, 0, 1.2, t)
        if slouch:
            for i, h in enumerate(np.arange(20, self.height - 3, 3.1)):
                b = i % 2
                d += fold(way[b][np.argmin(np.abs(P[:, 2] - h) + 9 * (np.abs(B - np.pi * b) > .2))] + r.uniform(-.4, .4), slouch * r.uniform(.5, .95), 1.2, b, 1.9, r.uniform(-1.8, 1.8))
        return d * step(P[:, 2] - self.sole, .4, 2.2)

    # ---- pieces
    def cut(self, away, t=.16, mat=None, lift=0.0, rows=(.28,), inside=0.0, lining=None, stitch=None, bind=None, add=True):
        """a piece of thickness t, cut from the form: away(q) > 0 is cut off (q: see class Q; distances in cm). rows: stitches so far from its border;
        inside: width of the visible lining at the border; bind: material of a tape round the border"""
        p, r = clip(self.base, away(Q(self.base)))
        N = unit(p.at["nn"])
        p.v = p.v + N * (lift + t)
        p = sew(p, r, rows) if rows else p
        p = hem(p.mat(seamed(mat or self.mat, stitch or thread(mat or self.mat))), r, t + .04, inside, lining=lining, N=N)
        if bind:
            for run in chains(r):
                L = p.v[run] - N[run] * t * .5
                p = p + tube(L[:-1] if run[0] == run[-1] else L, .17 + t * .35, 6, bind, closed=run[0] == run[-1])
        return self.add(p) if add else p

    def add(self, p):
        self.parts.append(p)
        return p

    def on(self, z, y, lift=0.0):
        """point and normal of the form in front, where the instep has the height z, y centimetres to the outside"""
        p = self.base
        n = len(p.v) - 1
        na = int(np.argmax(np.diff(p.at["s"][:n]) != 0)) + 1
        P, N = p.v[:n].reshape(-1, na, 3), p.at["nn"][:n].reshape(-1, na, 3)
        Z = np.minimum.accumulate(P[:, 0, 2])
        i = int(np.clip(np.searchsorted(-Z, -z) - 1, 0, len(Z) - 2))
        u = np.clip((Z[i] - z) / max(Z[i] - Z[i + 1], 1e-6), 0, 1)
        j = np.arange(na // 4 + 1) if y >= 0 else -np.arange(na // 4 + 1)
        q = [[[np.interp(abs(y), np.abs(P[k, j, 1] - P[k, 0, 1]), M[k, j, c]) for c in range(3)] for k in (i, i + 1)] for M in (P, N)]
        q = [np.array(m[0]) * (1 - u) + np.array(m[1]) * u for m in q]
        m = unit(q[1])
        return q[0] + m * lift, m

    def laces(self, z0, z1, n=6, gap=1.3, mat="cotton #2a2019", r=.17, lift=.2, hooks=0, metal="brass", bow=True, ladder=False, ends=3.2):
        """eyelets on both sides of the instep between the heights z0 and z1, laces and a bow. hooks: so many of the upper ones are hooks"""
        zs = np.linspace(z0, z1, n)
        out, E = [], {}
        for side in (-1, 1):
            q = [self.on(z, side * (gap / 2 + .55), lift) for z in zs]
            E[side] = np.array([a for a, _ in q]), np.array([b for _, b in q])
            k = n - hooks
            out.append(eyelets(E[side][0][:k], E[side][1][:k], .27, metal))
            if hooks:
                P, N = E[side][0][k:], E[side][1][k:]
                out += [tube([a + (0, side * .35, 0) + m * .02, a + (0, side * .1, 0) + m * .28, a + (0, side * .5, 0) + m * .42], [.17, .13, .17], 6, metal) for a, m in zip(P, N)]
        def run(a, b, up):
            (za, ya), (zb, yb) = a, b
            t = np.linspace(0, 1, 7)
            P = [self.on(za + (zb - za) * u, ya + (yb - ya) * u, lift + r * .7 + up * 4 * u * (1 - u)) for u in t]
            P = np.array([x for x, _ in P])
            P[0] -= self.on(za, ya)[1] * r * 1.6
            return tube(P, r, 6, mat)
        w = gap / 2 + .55
        out.append(run((zs[0], -w), (zs[0], w), 0))
        for k in range(n - 1):
            if ladder:
                out.append(run((zs[k + 1], -w), (zs[k + 1], w), .05))
            else:
                out += [run((zs[k], -w), (zs[k + 1], w), .04), run((zs[k], w), (zs[k + 1], -w), .04 + 2.1 * r)]
        if bow:
            c, m = self.on(zs[-1] + .4, 0, lift + .35)
            up = unit(np.array([0, 0, 1.0]) - m * m[2])
            out.append(ball(r * 2.1, mat, 10, (1, 1.3, .9)).move(c))
            for sd in (-1, 1):
                out.append(run((zs[-1], sd * w), (zs[-1] + .4, 0), .1))
                Y = np.array([0, sd, 0])
                L = path([c, c + Y * 1.5 + up * .55 + m * .55, c + Y * 2.9 - up * .5 + m * .35, c + Y * 2.7 - up * 1.5 + m * .1, c + Y * 1.3 - up * .7 + m * .3, c], 18)
                q, nn = self.surface.near(L)
                h = ((L - q) * nn).sum(1)
                out.append(tube(L + nn * np.maximum(lift + r - h, 0)[:, None], r * .95, 6, mat))
                L = path([c, c + Y * .8 - up * .7 + m * .25, c + Y * 1.3 - up * (ends * .55), c + Y * 1.5 - up * ends], 10)
                q, nn = self.surface.near(L)
                h = ((L - q) * nn).sum(1)
                out.append(tube(L + nn * (lift + r - h)[:, None], r * .95, 6, mat))
        return self.add(join(out))

    def band(self, z, tilt=0.0, out=0.0, n=40):
        """points round the shaft at height z; tilt: higher in front by so many cm"""
        a = np.arange(n) * 2 * np.pi / n
        c = self.F.axis(z + tilt * np.cos(a) / 2)
        e = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        return self.surface.ray(c, e) + e * out

    def wrap(self, *parts, gap=.08, reach=2.4):
        """widens the form where other parts stick out of it: a gaiter over its shoe"""
        p, n = self.base, len(self.base.v) - 1
        N = unit(p.at["nn"])
        q = Surface(*parts).ray(p.v + N * reach, -N, reach + .5)
        d = ((q - p.v) * N).sum(1) + gap
        g = np.where(d > reach, 0, np.maximum(d, 0))[:n].reshape(-1, self.na)
        for _ in range(6):
            m = np.pad(g, ((1, 1), (0, 0)), "edge")
            g = np.maximum(g, (m[:-2] + m[2:] + np.roll(g, 1, 1) + np.roll(g, -1, 1) + 2 * g) / 6)
        p.v[:n] += N[:n] * g.reshape(-1, 1)
        p.at["nn"] = p.normals()
        self.surface = Surface(p)
        return self

    def top(self, shape="straight", k=1.0):
        """how much higher or lower the top line is, by angle"""
        A = lambda q: np.abs(q.a)
        return dict(straight=lambda q: 0 * q.a, front=lambda q: 1.6 * k * np.cos(np.radians(q.a)), back=lambda q: -1.6 * k * np.cos(np.radians(q.a)),
                    heart=lambda q: k * (2.4 * np.exp(-((A(q) - 32) / 24) ** 2) - 3.6 * np.exp(-(A(q) / 14) ** 2) - 1.2 * np.exp(-((A(q) - 180) / 40) ** 2) + .9 * np.cos(np.radians(q.a))),
                    knee=lambda q: k * 5.0 * step(np.cos(np.radians(q.a)), -.3, .55), notch=lambda q: -k * 4.0 * np.exp(-((A(q) - 180) / 16) ** 2))[shape]

    def turned(self, depth=8.0, mat="leather #9a6a3e", flare=.35, thick=.25, shape=None, rows=(.3,)):
        """the top of the shaft turned down"""
        H = self.height
        n = 48
        a = np.arange(n) * 2 * np.pi / n
        e = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        P = []
        prof = [(H - 5, -.32), (H - 2, -.27), (H - .3, -.1), (H + .25, .12), (H + .2, .45), (H - .5, .62)] + [(H - depth * u, .62 + flare * u) for u in np.linspace(.15, 1, 7)] + [(H - depth, .62 + flare - thick), (H - depth + 1.2, .35 + flare * .8 - thick)]
        for z, o in prof:
            zz = z - (shape(a, z) if shape else 0)
            c = self.F.axis(np.full(n, min(z, H)))
            c[:, 2] = z
            r = march(self.form, self.F.axis(np.full(n, min(z, H))), e)
            P.append(c + e * (r + o)[:, None])
        p = grid(np.array(P), wrap=True, mat=seamed(mat), flip=True)
        p = p if ((p.v - self.F.axis(p.v[:, 2])) * p.normals())[3 * n:9 * n].sum() > 0 else p.flip()
        m = len(p.v)
        z = p.v[:, 2]
        i = np.arange(m) // n
        p.at.update(sd=np.stack([np.where((i > 5) & (i < 13), z - (H - depth) - rows[0], 9), np.full(m, 9.0), np.full(m, 9.0)], 1), sl=np.repeat((np.arange(m) % n * 2 * np.pi / n * 6)[:, None], 3, 1), sa=np.ones(m))
        return self.add(p)

    def flank(self, zs, x=0.0, side=1):
        """points and normals down the outer side of leg and foot; x: so far in front of the middle line; side -1: inner side"""
        zs = np.asarray(zs, float)
        P = self.surface.ray(self.F.axis(zs) + (x, 0, 0), (0, side, 0))
        return P, smooth(self.surface.near(P)[1], 3)

    def loops(self, mat="leather #2a1a12", at=(90, -90), l=5.0, w=1.8):
        """pull straps at the top"""
        for a in at:
            e = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
            c = self.F.axis(self.height)
            r = march(self.form, c[None], e[None])[0]
            q = c + e * r
            P = path([q + e * .22 - (0, 0, l * .75), q + e * .30 - (0, 0, .3), q + e * .42 + (0, 0, .75), q + e * .05 + (0, 0, 1.05), q - e * .32 + (0, 0, .5), q - e * .42 - (0, 0, l * .5)], 16)
            side = np.cross((0, 0, 1), e)
            self.add(sweep(P, ring(8, .07, k=4, ry=w / 2), mat, up=side))

    def sock(self, mat="wool #ddd5c4", z=18.0, over=0.0, thin=.30, upto=12.5):
        """what shows above a low shoe, up to the height z: bare ankle (mat "skin ..."), sock, or a stocking to the knee (z=48)"""
        if mat.startswith("skin"):
            f = feet(mat, F=self.F, lift=self.sole * .8, raw=True)
            f.v = f.v - f.normals() * (.45 * step(f.v[:, 2] - self.sole, 6.0 + .25 * np.clip(f.v[:, 0], 0, 9), 3.6))[:, None]
            return self.add(f.keep(np.maximum.reduceat(((f.v[:, 0] < upto) & (f.v[:, 2] > 2.2))[f.lv].astype(int), f.fs[:-1]) > 0))
        b = self if z < 19 else Boot(z, ease=(.25, .2, .2), sole=self.sole, heel=self.heel, soft=.16, F=self.F)
        p = b.cut(lambda q: np.maximum(np.maximum(q.z - z, q.x - 12), 2.0 - q.z), .02, mat, over - (thin if b is self else 0), rows=(), add=False)
        if b is not self:
            p.v -= p.at["nn"] * (thin * step(p.v[:, 2], 14, 9))[:, None]
        return self.add(p)

    def straps(self, *lines, w=1.8, mat=None, metal="brass", at=None, lift=.0, box=5.0, t=.2):
        """buckled straps on everything built so far: each line is a list of points; at: number of the point that carries the buckle"""
        on = Surface(*self.parts)
        for L in lines:
            L = np.asarray(L, float)
            closed = np.allclose(L[0], L[-1])
            o = []
            self.add(strap(on, L[:-1] if closed else L, w, t, mat or self.mat, lift, closed, out=o))
            if at is not None:
                i = int(np.argmin(np.linalg.norm(o[0] - L[at], axis=1)))
                self.add(buckle(on, o[0][i], o[2][i], w, w * 1.05, metal, lift + t + .04, box=box))

    # ---- sole
    def edge(self, out=0.0, n=44):
        """points of the outline from the heel to the toe: inner and outer side"""
        x = np.concatenate([-7.4 + 3.4 * (1 - np.cos(np.linspace(0, np.pi / 2, 30))), np.linspace(-4, self.length - 5, 40)[1:-1], self.length - 5 + 5 * np.sin(np.linspace(0, np.pi / 2, 40))])
        wi, wo, _, mid, k = self.plan(x)
        k = np.where((x <= -7.4) | (x >= self.length), 0, k)
        i, o = mid - (wi * .93 * k + self.fat * .7), mid + wo * .93 * k + self.fat * .7
        loop = np.concatenate([np.stack([x, o], 1), np.stack([x, i], 1)[::-1]])
        loop = loop[np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1) > 1e-3]
        t = unit(np.roll(loop, -1, 0) - np.roll(loop, 1, 0))
        loop = loop - np.stack([t[:, 1], -t[:, 0]], 1) * out          # the loop runs clockwise
        j = [int(np.argmin(np.hypot(loop[:, 0] - (e + g * out), (loop[:, 1] - m) * .5))) for e, g, m in ((x[0], -1, mid[0]), (x[-1], 1, mid[-1]))]
        loop = np.roll(loop, -j[0], 0)
        m = (j[1] - j[0]) % len(loop)
        out_ = []
        for L in (np.concatenate([loop[m:], loop[:1]])[::-1], loop[:m + 1]):
            q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
            u = np.linspace(0, q[-1], n)
            out_.append(np.stack([np.interp(u, q, L[:, c]) for c in range(2)], 1))
        return out_

    def slab(self, z0, z1, out, mat, r=.08, upto=None, waist=0.0, n=44):
        """a layer of the sole between z0 and z1 that stands out by out; upto: ends at this x (heels). waist: narrower under the arch"""
        I, O = self.edge(out, n)
        if waist:
            f = (waist * np.exp(-((I[:, :1] - 3.0) / 3.6) ** 2))
            I, O = I + (O - I) * f * .55, O + (I - O) * f * .45
        if upto is not None:
            ends = []
            for L in (I, O):
                L = np.concatenate([L[L[:, 0] < upto - .05], [(upto, np.interp(upto, L[:, 0], L[:, 1]))]])
                q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
                u = np.linspace(0, q[-1], 22)
                ends.append(np.stack([np.interp(u, q, L[:, c]) for c in range(2)], 1))
            I, O = ends
        d = O - I
        w = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(w, 1e-9)
        z = lambda q, h: np.concatenate([q, np.full((len(q), 1), h)], 1)
        c = lambda k: np.minimum(k, .45 * w) * d
        h = np.minimum(r, (z1 - z0) * .4)
        ringp = [z(I, z1 - h), z(I + c(r), z1), z(O - c(r), z1), z(O, z1 - h), z(O, z0 + h), z(O - c(r), z0), z(O - c(w * .33), z0), z(I + c(w * .33), z0), z(I + c(r), z0), z(I, z0 + h)]
        p = grid(np.stack(ringp, 1), wrap=True, mat=mat, caps=upto is not None)
        return p if (p.normals() * (p.v - p.v.mean(0)))[:, 2].mean() > 0 else p.flip()

    def soles(self, mat="leather #3a2416 wear=.5", welt=.35, heel=None, breast=.8, taper=.06, lifts=True, stitch="#c8b48a", nails=None, tread=False, waist=.25, heelmat=None, layers=None, rope=None):
        """sole with welt and heel under the form. welt: how far it stands out; nails: 'hob' or a material; tread: rubber blocks; heel: height (default self.heel)"""
        t, H = self.sole, self.heel if heel is None else heel
        if layers:                                              # several materials on top of each other, from the ground up
            z = np.linspace(0, t + .05, len(layers) + 1)
            out = [self.slab(z[i] + .02, z[i + 1], welt - (.12 if i % 2 else 0), m, .09, waist=waist) for i, m in enumerate(layers)]
        elif rope:                                              # coiled jute cord with binding threads
            k = max(1, int(round(t / .72)))
            r = t / k / 2
            out = [self.slab(.12, t, -.35, rope, .1)]
            I, O = self.edge(-.25, 46)
            P = np.concatenate([O, I[::-1][1:-1]])
            for i in range(k):
                out.append(tube(np.c_[P, np.full(len(P), r + 2 * r * i)], r * 1.08, 8, rope, closed=True))
            Z = path(np.concatenate([P, P[:1]]), 58)[:-1]
            C = Z.mean(0)
            for q in Z:
                n = unit(q - C * (.2, 0) - (q[0] * .8, 0))
                out.append(tube([np.r_[q + n * r * .6, t + .02], np.r_[q + n * (r * 1.12), t * .75], np.r_[q + n * (r * 1.12), t * .25], np.r_[q + n * r * .6, .02]], .07, 4, "rope #e2d6b8"))
        else:
            out = [self.slab(0, t * (.55 if welt > .2 else 1), welt * .85, mat, .09, waist=waist)]
        if welt > .2 and not layers and not rope:                                           # the welt: a narrower strip on top, with its seam
            out.append(self.slab(t * .52, t + .06, welt, seamed(mat, stitch), .07, waist=waist * .7))
            I, O = self.edge(welt)
            q = out[-1]
            q.at.update(sd=np.full((len(q.v), 3), 9.0), sl=np.zeros((len(q.v), 3)), sa=np.ones(len(q.v)))
            out.append(self.weltseam(welt, t + .075, seamed(mat, stitch), waist * .7))
        if H > .05:
            m = heelmat or mat
            k = max(1, int(round(H / .62))) if lifts else 1
            hz = np.linspace(0, -H, k + 1)
            for i in range(k):
                f = taper * -hz[i]
                p = self.slab(hz[i + 1] + (.015 if i < k - 1 else 0), hz[i], welt * .55 - f * .5, m, .05, upto=breast - f, n=60)
                out.append(p)
        if nails:
            out.append(self.hobnails(nails if nails != "hob" else "iron wear=.8", H, breast))
        if tread:
            out.append(self.blocks(mat, H, breast, welt))
        return [self.add(p) for p in out]

    def weltseam(self, welt, z, mat, waist):
        """the visible strip on top of the welt with the stitches"""
        I, O = self.edge(welt - .03, 70)
        i, o = self.edge(-.12, 70)
        f = (waist * np.exp(-((I[:, :1] - 3.0) / 3.6) ** 2))
        I, O = I + (O - I) * f * .55, O + (I - O) * f * .45
        a, b = np.concatenate([I, O[::-1][1:]]), np.concatenate([i, o[::-1][1:]])
        t = np.linspace(0, 1, 4)[:, None, None]
        P = b * (1 - t) + a * t
        P = np.concatenate([P, np.broadcast_to(z - .05 * t, P.shape[:2] + (1,))], 2)
        p = grid(P, mat=mat)
        p = p if p.normals()[:, 2].mean() > 0 else p.flip()
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))])
        w = np.linalg.norm(a - b, axis=1)
        d = (1 - t[:, :, 0]) * w[None] - .13
        p.at.update(sd=np.stack([d.ravel(), np.full(d.size, 9.0), np.full(d.size, 9.0)], 1), sl=np.stack([np.tile(l, 4)] * 3, 1), sa=np.ones(d.size))
        return p

    def hobnails(self, mat, H, breast, gap=1.25):
        g = np.stack(np.meshgrid(np.arange(-7, self.length, gap), np.arange(-5.5, 6, gap)), -1).reshape(-1, 2)
        g[:, 0] += (np.round(g[:, 1] / gap) % 2) * gap / 2
        I, O = self.edge(-.75)
        ok = (g[:, 1] > np.interp(g[:, 0], I[:, 0], I[:, 1])) & (g[:, 1] < np.interp(g[:, 0], O[:, 0], O[:, 1])) & (g[:, 0] > I[0, 0]) & (g[:, 0] < I[-1, 0])
        g = g[ok & ((g[:, 0] < breast - .7) | (g[:, 0] > 8.2))]
        z = np.where(g[:, 0] < breast, -H, 0.0)
        return rivets(np.c_[g, z], .42, mat, np.tile((0, 0, -1.0), (len(g), 1)), .55)

    def blocks(self, mat, H, breast, welt):
        """rubber blocks along the edge of the sole"""
        I, O = self.edge(welt * .8, 30)
        out = []
        for L, M in ((I, O), (O, I)):
            for k in range(1, 28):
                x = L[k, 0]
                if breast < x < breast + 1.2:
                    continue
                t = L[min(k + 1, 29)] - L[k - 1]
                b = box(np.linalg.norm(t) * .36, 1.5, .42, mat).rot("z", math.degrees(math.atan2(t[1], t[0])))
                q = L[k] + unit(M[k] - L[k]) * .70
                out.append(b.move(q[0], q[1], (-H if x < breast else 0) - .10))
        return join(out)

    def spur(self, metal="steel", z=5.4, neck=3.2, rowel=1.5, points=10, leather=None, guard=4.4, chain=False, down=0.0):
        """a spur: heel band, neck, rowel (0: a blunt stud), strap over the instep with its guard. leather None: spur screwed to the heel"""
        on = Surface(*self.parts)
        P = path([(2.4, -4.2, z + .5), (-2.0, -3.9, z + .1), (-6.0, -2.4, z), (-7.8, 0, z), (-6.0, 2.4, z), (-2.0, 3.9, z + .1), (2.4, 4.2, z + .5)], 34)
        C, N = on.near(P)
        N = smooth(N, 6)
        N = unit(N * (1, 1, .1))
        out = [sweep(C + N * .14, ring(8, .13, k=3, ry=.42), metal, up=N)]
        h = C[17] + N[17] * .2
        e = h + (-neck, 0, .55 - down)
        out.append(tube(path([h, h + (-neck * .5, 0, .45), e], 8), np.linspace(.40, .26, 8), 8, metal))
        if rowel:
            for y in (-.22, .22):
                out.append(tube([e + (.5, y * .7, 0), e + (-.55, y, -.05)], .13, 6, metal))
            a = np.arange(points * 2) * np.pi / points
            q = np.where(np.arange(points * 2) % 2, rowel * .52, rowel)
            out.append(plate(np.stack([np.cos(a) * q, np.sin(a) * q], 1), .16, metal, bevel=.03, seg=1).move(e + (-.5, 0, -.05)))
            out.append(cyl(.16, .66, 8, metal, "y").move(e + (-.5, -.33, -.05)))
        else:
            out.append(ball(.36, metal, 10).move(e))
        for i in (0, 33):
            out.append(studs([C[i] + N[i] * .28], [N[i]], .42, metal, .5))
        self.add(join(out))
        if leather:
            a, b = C[0], C[33]
            q = []
            g = guard
            self.add(strap(on, [a, (5.2, -3.9, 7.2), (6.9, 0, 10.2), (5.2, 3.9, 7.4), b], (1.5, 1.6, g, g, 1.6, 1.5), .2, leather, .06, out=q))
            i = int(len(q[0]) * .80)
            self.add(buckle(Surface(*self.parts), q[0][i], q[2][i], 1.6, 1.7, metal, .28, .13))
            under = [a + (0, 0, -.2), (2.6, -4.3, .6), (2.8, -3.0, -.12), (2.8, 3.0, -.12), (2.6, 4.3, .6), b + (0, 0, -.2)]
            u = path(np.array(under, float), 24)
            self.add(sweep(u, ring(8, .5, k=4, ry=.09), leather, up=np.cross(np.gradient(u, axis=0), (1.0, 0, 0))) if not chain else tube(u, .16, 6, metal))

    # ---- finish
    def pose(self, P):
        """the flat shoe -> standing on its heel, toe turned up"""
        P = np.array(P, float)
        x, y, z = P.T
        lift = self.heel * step(x, 11.0, 1.2) * (1 - .93 * step(z, 2.0, 12.0))
        x0, L = 13.6, self.length - 13.6
        u = np.maximum(x - x0, 0)
        if self.curl:                                           # a real roll of the tip
            q = np.linspace(0, 1.25 * L, 200)
            f = self.spring / L * 1.2 * q / L + self.curl * np.maximum(q / L - .42, 0) ** 1.5 * 4.6
            cx, cz = np.concatenate([[0], np.cumsum(np.cos((f[1:] + f[:-1]) / 2) * np.diff(q))]), np.concatenate([[0], np.cumsum(np.sin((f[1:] + f[:-1]) / 2) * np.diff(q))])
            F, h = np.interp(u, q, f), z - self.sole
            nx, nz = x0 + np.interp(u, q, cx) - np.sin(F) * h, self.sole + np.interp(u, q, cz) + np.cos(F) * h
            return np.stack([np.where(u > 0, nx, x), y, np.where(u > 0, nz, z) + lift], 1)
        return np.stack([x, y, z + lift + self.spring * (u / L) ** 2 * step(z, 14, 6)], 1)

    def done(self, side="both"):
        return self.F.finish(join(self.parts), side, self.pose)


# ---------------------------------------------------------------- fittings; "on" is a Surface, points in the same space as that surface (centimetres here)
def smooth(N, k=3, closed=False):
    for _ in range(k):
        M = np.roll(N, 1, 0) + 2 * N + np.roll(N, -1, 0)
        if not closed:
            M[0], M[-1] = N[0] * 3 + N[1], N[-1] * 3 + N[-2]
        N = unit(M)
    return N


def taut(on, C, closed=False, n=12):
    """pulls a line on a surface tight: it bridges hollows"""
    for _ in range(n):
        M = (np.roll(C, 1, 0) + np.roll(C, -1, 0)) / 2
        if not closed:
            M[0], M[-1] = C[0], C[-1]
        D = C * .4 + M * .6
        q, N = on.near(D)
        C = np.where(((D - q) * N).sum(1, keepdims=True) < 0, q, D)
    return C


def thread(mat_):
    """colour of the sewing thread that suits a material"""
    c = np.array(mat.rgb(mat_[mat_.index("#"):][:7])) if "#" in mat_ else np.array((.2, .15, .1))
    c = c * .5 + np.array((.20, .15, .095)) * (.12 + min(1.6, float(c.mean()) * 14) * .5)
    return "#%02x%02x%02x" % tuple(int(255 * min(1, (x * 12.92 if x < .0031 else 1.055 * x ** (1 / 2.4) - .055))) for x in c)


def strap(on, pts, w=1.6, t=.2, mat="leather #2a1a12", lift=0.0, closed=False, rows=(.22,), stitch=None, gap=.6, taper=0, out=None, tight=12):
    """a strap laid over what is below it. pts: a few points near the surface; w: width (or one per point), lift: height over the surface, tight: how hard it is pulled (0: follows every hollow). taper: pointed end of so many cm. Returns the part;
    out (a list) receives the middle line and the normals"""
    pts = np.asarray(pts, float)
    L = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    P = path(pts, max(6, int(L / gap)), closed)
    C = taut(on, on.near(P)[0], closed, tight)
    N = smooth(on.near(C)[1], 4, closed)
    T = unit(np.roll(C, -1, 0) - np.roll(C, 1, 0) if closed else np.gradient(C, axis=0))
    S = unit(np.cross(N, T))
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    h = np.full(len(C), w / 2) if np.isscalar(w) else np.interp(l, np.linspace(0, l[-1], len(w)), w) / 2
    if taper:
        h = h * np.sqrt(np.clip((l[-1] - l) / taper, .02, 1))
    rowsP, us = [], np.array([-1, -1, -.82, 0, .82, 1, 1])
    zs = np.array([-.12, t * .6, t, t * 1.06, t, t * .6, -.12])
    H = {u: ((on.near(C + S * (u * h)[:, None])[0] - C) * N).sum(1) for u in (-1, 0, 1)}
    for u, z in zip(us, zs):
        q = H[-1] * max(-u, 0) + H[1] * max(u, 0)
        rowsP.append(C + S * (u * h)[:, None] + N * (np.clip(q, -h * .45, h * .35) + lift + z)[:, None])
    p = grid(np.stack(rowsP, 1), wrap=True, mat=seamed(mat, stitch or thread(mat)) if rows else mat, caps=not closed, wrap_rows=closed)
    if (p.normals()[3::7][:len(N)] * N).sum() < 0:
        p = p.flip()
    if rows:
        k = len(p.v) // 7 if not closed else len(C)
        n = len(p.v)
        sd, sl = np.full((n, 3), 9.0), np.zeros((n, 3))
        u = (np.abs(us)[None] * h[:, None]).ravel()
        for i, r in enumerate(rows[:3]):
            sd[:len(u), i] = u - np.repeat(h, 7) + r
        sl[:len(u)] = np.repeat(l, 7)[:, None]
        p.at.update(sd=np.clip(sd, -2, 2), sl=sl, sa=np.ones(n))
    if out is not None:
        out += [C + N * (lift + t)[..., None] if np.ndim(lift) else C + N * (lift + t), N, T, S]
    return p


def torus(at, n, r, wire, mat, up=(1, 0, 0), seg=16, side=6, stretch=1.0):
    """a ring lying flat on the normal n"""
    f = frame(n, up)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    return tube(np.asarray(at, float) + (np.cos(a) * r * stretch)[:, None] * f[:, 2] + (np.sin(a) * r)[:, None] * f[:, 1], wire, side, mat, closed=True)


def buckle(on, at, along, w=1.7, l=1.9, mat="brass", lift=.3, wire=.17, box=5.0, prong=True, flat=1.0, beads=None):
    """a buckle bent over the surface: w across the strap, l along it; box: 2 round, 5 square corners; flat > 1: broad frame (shoe buckles); beads: material of set stones"""
    C, N = on.near([at])
    C, N = C[0], N[0]
    T = unit(np.asarray(along, float) - N * np.dot(along, N))
    S = np.cross(N, T)

    def lay(u, v, h):
        P = C + np.asarray(u)[:, None] * T + np.asarray(v)[:, None] * S
        q, m = on.near(P + N * .5)
        k = np.clip((q - P) @ N, -1.6, .3)
        return P + N * (k + h)[:, None], smooth(m, 5)
    o = ring(28, 1.0, k=box) * (l / 2, (w / 2 + .15))
    P, m = lay(o[:, 0], o[:, 1], lift + wire * .8)
    out = [sweep(P, ring(8, wire * flat, ry=wire), mat, up=np.repeat(N[None], len(P), 0), closed=True)]
    P, m = lay(np.zeros(6), np.linspace(-w / 2 - .1, w / 2 + .1, 6), lift + wire * .4)
    out.append(tube(P, wire * .7, 6, mat))
    if prong:
        P, m = lay(np.linspace(-.05 * l, l * .55, 6), np.zeros(6), lift + wire * np.array([1.4, 1.7, 1.8, 1.8, 1.9, 2.1]))
        out.append(tube(P, np.linspace(wire * .75, wire * .55, 6), 6, mat))
    if beads:
        o = path(np.concatenate([o, o[:1]]), 25)[:-1]
        P, m = lay(o[:, 0], o[:, 1], lift + wire * 1.6)
        out.append(rivets(P, wire * flat * .8, beads, m, .8))
    return join(out)


def studs(P, N, r=.3, mat="brass", h=.5, base=None):
    """rivets, buttons or eyelets' plates at points"""
    p = rivets(P, r, mat, N, h)
    return p + rivets(np.asarray(P) - np.asarray(N) * .02, r * 1.25, base, N, .25) if base else p


def eyelets(P, N, r=.26, mat="brass"):
    d = lathe([(r * .45, -.05), (r * .5, .05), (r * .72, .10), (r, .06), (r * 1.05, -.02)], 12, mat)
    out = []
    for p, n in zip(P, N):
        f = frame(n, (0, 0, 1) if abs(n[2]) < .9 else (1, 0, 0))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p
        out.append(d.xf(m))
    return join(out)


def tassel(at, l=4.0, r=.45, mat="wool #c9a24a", knot=None, down=(0, 0, -1), n=16):
    """knob with a fringe hanging from a point"""
    d = unit(np.asarray(down, float))
    f = frame(d, (1, 0, 0) if abs(d[0]) < .9 else (0, 1, 0))
    at = np.asarray(at, float)
    out = [lathe([(0, 0), (r * .55, .05), (r * .9, .3), (r * .75, .6), (r * .45, .8), (r * .8, .95), (r * .85, 1.1)], 12, knot or mat).xf(np.stack([f[:, 1], f[:, 2], f[:, 0]], 1)).move(at)]
    for k in range(n):
        a = k * 2.399
        q = math.sqrt((k + .5) / n)
        s = (np.cos(a) * f[:, 1] + np.sin(a) * f[:, 2])
        t = np.linspace(0, 1, 4)[:, None]
        P = at + d * (1.0 + t * (l - 1.0) * (1 - .06 * q)) + s * r * (.75 * q + .5 * t * q)
        out.append(tube(P, [r * .2, r * .2, r * .22, r * .16], 4, mat))
    return join(out)


def fur(on, pts, w=3.0, l=1.4, mat="wool #cdbfa6", n=420, lift=0.0, closed=True, lean=(0, 0, -.5), seed=1):
    """a strip of fur: many thin tufts standing on the surface along a line"""
    r = np.random.default_rng(seed)
    P = path(pts, 80, closed)
    C, N = on.near(P)
    N = smooth(N, 4, closed)
    T = unit(np.roll(C, -1, 0) - np.roll(C, 1, 0) if closed else np.gradient(C, axis=0))
    S = np.cross(N, T)
    i = r.integers(0, len(C), n)
    j = (i + 1) % len(C) if closed else np.minimum(i + 1, len(C) - 1)
    f = r.random((n, 1))
    o = C[i] * (1 - f) + C[j] * f + S[i] * (r.uniform(-.5, .5, (n, 1)) * w) + N[i] * lift
    d = unit(N[i] + np.asarray(lean, float) + r.normal(0, .28, (n, 3)))
    L = l * r.uniform(.6, 1.15, (n, 1))
    side = unit(np.cross(d, r.normal(size=(n, 3))))
    oth = np.cross(d, side)
    b = l * .13
    A = np.arange(3) * 2 * np.pi / 3
    base = o[:, None] + b * (np.cos(A)[None, :, None] * side[:, None] + np.sin(A)[None, :, None] * oth[:, None]) - d[:, None] * .1
    mid = o[:, None] + d[:, None] * L[:, None] * .5 + (base - o[:, None]) * .75
    tip = o + d * L + np.array([0, 0, -.25]) * L
    v = np.concatenate([base.reshape(-1, 3), mid.reshape(-1, 3), tip])
    F = []
    for k in range(3):
        a, c = np.arange(n) * 3 + k, np.arange(n) * 3 + (k + 1) % 3
        F += [np.stack([a, c, c + 3 * n], 1), np.stack([a, c + 3 * n, a + 3 * n], 1), np.stack([a + 3 * n, c + 3 * n, np.arange(n) + 6 * n], 1)]
    p = Part(v, np.concatenate(F), mat=mat)
    t = np.concatenate([np.repeat(np.full(3 * n, -.35), 1), np.zeros(3 * n), np.full(n, .25)])
    p.at["tint"] = np.repeat((t + np.concatenate([np.repeat(r.normal(0, .12, n), 3)] * 2 + [r.normal(0, .12, n)]))[:, None], 3, 1)
    return p


# ---------------------------------------------------------------- kinds of footwear. Every maker gets the Boot b and the options o
def opening(q, back=6.6, throat=6.6, dip=1.1, k=.9):
    """the hole of a low shoe: positive where the foot goes in"""
    z = np.interp(q.x, (-8, -5.5, -1, 2.5, 5, 7), (back + .5, back, back - dip, back - dip * .7, back + .6, back + 2.6))
    return smin(q.z - z, throat - q.x, k)


def low(b, o):
    """low shoes: buckle shoe, slipper, cloth shoe, espadrille, clog"""
    hole = lambda q: opening(q, o["back"], o["throat"], o["dip"])
    if o["sock"]:
        b.sock(o["sock"], o["sock_to"], upto=o["throat"] + 1.2)
    if o["tongue"] and not o["covered"]:
        w, h = o["tongue"]
        b.cut(lambda q: np.maximum(np.maximum(np.abs(q.y) - w * (1 + .04 * (q.z - 9)), q.z - h - .10 * q.y ** 2), np.where(np.abs(q.a) > 85, 9, q.x - 9.5)), .15, lift=.02, rows=())
    b.cut(hole, o["t"], bind=o["bind"], rows=o["rows"], inside=1.2, lining=o["lining"])
    if o["quarter"]:
        b.cut(lambda q: np.maximum(hole(q), q.x - (4.9 - .45 * (q.z - 1))), .14, lift=o["t"], rows=(.25, .5))
    if o["vamp"]:                                               # a second colour or a seam over the toes
        x0, m, k = o["vamp"]
        b.cut(lambda q: np.maximum(hole(q), x0 + .10 * q.y ** 2 * k - q.x), .08, m or b.mat, lift=o["t"])
    if o["latchet"] and not o["covered"]:
        on = Surface(*b.parts)
        for sd, l in ((-1, .02), (1, .2)):
            b.add(strap(on, [(-.6, 4.1 * sd, 4.2), (2.6, 4.3 * sd, 6.4), (5.4, 2.8 * sd, 9.0), (6.5, -.3 * sd, 9.8), (6.4, -2.0 * sd, 9.4)], (2.0, 2.5, 2.7, 2.6, 2.2), .17, b.mat, l, taper=.8))
        w, l = o["latchet"]
        b.add(buckle(Surface(*b.parts), (6.5, 0, 10.2), (0, 1, 0), w, l, o["metal"], .16, .20, 4.0, False, o["frame"], o["stones"]))
    if o["ribbon"]:
        c, m = b.on(b.on(9.0, 0)[0][2] if o["throat"] < 6.8 else 7.4, 0, o["t"] + .1)
        b.add(ribbonbow(c, m, 3.4, 1.0, o["ribbon"]))


def laced(b, o):
    """laced ankle boots and combat boots: tongue, facings, eyelets, laces, cap, counter"""
    H, g, t = o["height"], o["gap"], o["t"]
    lining = o["lining"]
    if o["sock"] and H < 20:
        b.sock(o["sock"], max(H + 4, o["sock_to"]))
    b.cut(lambda q: np.maximum(q.z - H + 1.2, np.where(q.x < 9, np.where(np.abs(q.a) < 80, np.abs(q.y) - 3.4, 9), np.where(q.x > 10, 9, np.abs(q.y) - 3.4))), .10, o["tonguemat"], lift=-.02, rows=())
    throat = o["throat"]
    line = lambda q: q.x - (throat - .62 * np.maximum(throat + .2 - q.z, 0) - .06 * np.abs(q.y))          # front border of the quarters
    b.cut(lambda q: np.maximum(2.0 - q.x, throat - .9 - q.x - np.where(q.z > 6.0, 0, 9)), t, lift=0, rows=())
    slot = lambda q: np.where((np.abs(q.a) < 75) & (q.x < throat + 1) & (q.z > 5), g / 2 - np.abs(q.y), -9)
    upper = o["upper"] or b.mat
    f = b.top(o["topline"])
    b.cut(lambda q: np.maximum(np.maximum(q.z - H - f(q), line(q)), slot(q)), t, upper, lift=t * .9, rows=(.24, .48), inside=2.0, lining=lining)
    L = t * 1.9
    if o["facing"]:
        b.cut(lambda q: np.maximum(np.maximum(np.maximum(q.z - H - f(q) + .02, line(q) + .05), slot(q)), np.where((np.abs(q.a) < 80) & (q.x < throat + 1), np.abs(q.y) - g / 2 - 1.5, 9)), .10, o["facing"] if isinstance(o["facing"], str) else b.mat, lift=L, rows=(.2,))
        L += .1
    if o["counter"]:
        b.cut(lambda q: np.maximum(q.x + 1.8 - .14 * q.z, q.z - 7.8 - .10 * (q.x + 7)), .12, o["trim"] or b.mat, lift=t * 1.85, rows=(.24, .48))
    if o["backstay"]:
        b.cut(lambda q: np.maximum(np.abs(np.where(q.x < 1, q.y - .0, 9)) - 1.15, np.maximum(q.z - H - f(q) + .02, 5 - q.z)), .10, o["trim"] or b.mat, lift=t * 1.85, rows=(.22,))
    if o["cap"]:
        b.cut(lambda q: 15.3 + .035 * q.y ** 2 - q.x, .11, o["trim"] or b.mat, lift=t, rows=(.24, .48))
    if o["cuff"]:                                               # leather cuff with two buckles (US 1943)
        c, h = o["cuff"]
        b.cut(lambda q: np.maximum(q.z - H - f(q) - .05, H - h - q.z), .20, c, lift=t * 1.9, rows=(.25,))
        for z in (H - h * .30, H - h * .72):
            P = b.band(z, 0, .9)
            b.straps(np.concatenate([P[-3:], P[:18]]), w=1.6, mat=c, metal=o["metal"], at=16)
        H = H - h
    if o["eyelets"] and not 0 < o["covered"] < 6:
        n, z0 = o["eyelets"], o["z0"]
        b.laces(z0, (H if o["cuff"] else o["height"]) - 1.0, n, g, o["lace"], lift=L + .02, hooks=o["hooks"], metal=o["metal"], bow=o["knot"] and not o["covered"])


def pulled(b, o):
    """boots without laces: riding boots, jackboots, soft boots of the East, felt boots"""
    H, t = o["height"], o["t"]
    f = b.top(o["topline"], o["topk"])
    up = o["upper"] or b.mat
    b.cut(lambda q: q.z - H - f(q) + (1.2 if o["turned"] else 0), t, up, rows=(.28,) if o["sewn"] else (), inside=0 if o["turned"] else 2.4, lining=o["lining"], bind=o["bind"])
    if o["vamp"]:                                               # foot part sewn over the shaft
        x0, z0 = o["vamp"]
        b.cut(lambda q: np.maximum(q.z - (z0 + 1.3 - .9 * (np.abs(q.y) / 3.4) ** 2), x0 - q.x), .12, o["foot"] or b.mat, lift=t, rows=(.24, .48) if o["sewn"] else ())
    if o["counter"]:
        x0, z0 = (o["vamp"] or (1.2, 0))[0] - .15, o["counter"]
        b.cut(lambda q: np.maximum(q.x - x0, q.z - z0 - .12 * (q.x + 7)), .12, o["foot"] or b.mat, lift=t, rows=(.24, .48) if o["sewn"] else ())
    if o["cap"]:
        b.cut(lambda q: 15.4 + .035 * q.y ** 2 - q.x, .10, o["foot"] or b.mat, lift=t + (.12 if o["vamp"] else 0), rows=(.24, .48))
    if o["seam"]:                                               # raised seams up the sides
        for a in (90, -90) if o["seam"] == "sides" else (180,):
            zz = np.linspace(8.6, H - .1, 24)
            P = np.array([b.band(z)[int(a % 360 / 9)] for z in zz])
            b.add(strap(Surface(b.parts[0]), P, .4, .06, re.sub(r"wear=[\d.]+", "wear=0.05", up), rows=(), tight=0))
    if o["turned"]:
        b.turned(*o["turned"])
    if o["trim"]:                                               # braid along the top edge
        P = b.band(H, 0, t + .1, 72)
        q = np.degrees(np.arange(72) * 2 * np.pi / 72)
        P[:, 2] += f(type("A", (), dict(a=(q + 180) % 360 - 180))) - .35
        b.add(strap(Surface(b.parts[0]), P, .75, .14, o["trim"], closed=True, rows=(), tight=0))
        if o["tassel"]:
            b.add(tassel(P[0] + (.45, 0, -.1), 5.0, .5, o["tassel"]))
    if o["loops"]:
        b.loops(up)
    if o["ankle"]:                                              # strap round the ankle
        P = [(6.6, 0, 11.3), (5.0, 3.8, 9.2), (-1, 4.3, 7.4), (-6.8, 0, 8.6), (-1, -4.3, 7.4), (5.0, -3.8, 9.2), (6.6, 0, 11.3)]
        b.straps(P, w=o["ankle"], metal=o["metal"], at=1)
    for g, m in o["applique"]:
        b.cut(g, .10, m, lift=t + .13, rows=(.16,), stitch="#d8cba0")
    if o["fur"]:
        b.add(fur(Surface(b.parts[0]), b.band(H - 1.2, 0, t), 3.2, 1.5, o["fur"], 520))


def moccasin(b, o):
    """soft shoes sewn round the foot, with a puckered seam; flaps, beadwork, high leg"""
    H, t = o["height"], .16
    tall = H > 18
    if not tall:
        b.sock(o["sock"], o["sock_to"], upto=o["throat"] + 1.2)
    hole = (lambda q: q.z - H) if tall else (lambda q: opening(q, o["back"], o["throat"], .8))
    b.cut(hole, t, rows=(.3,) if tall else (), inside=1.6, bind=None if tall else b.mat)
    if o["plug"]:                                               # tongue piece on the toes with gathers round it
        plug = lambda q: np.hypot((q.x - 11.4) / 1.0, q.y * (1.75 + .04 * (q.x - 11))) - 5.6
        away = lambda q: np.maximum(np.maximum(plug(q), 3.4 - q.z), hole(q))
        p, r = clip(b.base, away(Q(b.base)))
        c = p.v[np.unique(r)]
        c = c[c[:, 0] > 6.5]
        N = unit(b.base.at["nn"])
        w = Q(b.base)
        d = plug(w)
        g = np.arctan2(w.y, w.x - 9.5)
        b.parts[0].at.setdefault("ja", np.zeros(len(b.parts[0].v)))
        u = Q(b.parts[0]) if "ax" in b.parts[0].at else None
        if u is not None:                                       # gathers as wrinkles of the material
            e = plug(u)
            b.parts[0].at["jl"] = np.arctan2(u.y, u.x - 9.5) * 6.5
            b.parts[0].at["ja"] = np.exp(-((e - .7) / .9) ** 2) * (u.z > 1.2) * .95
        b.cut(away, .12, o["plug"] if isinstance(o["plug"], str) else b.mat, lift=t * .7, rows=(.12,))
        k = np.linspace(-1.9, 1.9, 40)
        P = np.stack([11.4 + 5.6 * np.cos(k), 5.6 * np.sin(k) / (1.75 + .04 * 5.6 * np.cos(k)), 0 * k + 9], 1)
        P = Surface(b.base).ray(P, (0, 0, -1.0))
        b.add(strap(Surface(*b.parts), P, .42, .10, b.mat, rows=(), gap=.4, tight=0))
    if o["beads"]:
        away = lambda q: np.maximum(np.hypot((q.x - 11.6), q.y * 1.9) - 4.2, 3 - q.z)
        p = b.cut(away, .10, "wool #888888", lift=t + .12, rows=())
        p.mats = [beadwork(*o["beads"])]
        p.at["pat"] = np.stack([p.v[:, 0], p.v[:, 1], p.v[:, 2]], 1)
    if o["flap"]:                                               # collar turned over
        f = lambda q: np.maximum(opening(q, o["back"] + .1, o["throat"] - .2, .8), -opening(q, o["back"] - o["flap"], o["throat"] + 1.4, .8, 1.5))
        b.cut(f, .14, o["flapmat"] or b.mat, lift=t + .12, rows=(.3,) if not o["beads"] else ())
    for z in o["ties"]:
        P = b.band(z, 0, .2) if tall else np.array([(5.6, .8, 10.0), (4.2, 3.6, 8.2), (-1, 4.2, 6.0), (-6.9, 0, 6.0), (-1, -4.2, 6.0), (4.2, -3.6, 8.2), (5.6, -.8, 10.0)])
        b.add(strap(Surface(*b.parts), P, .7, .16, o["thong"] or b.mat, closed=True, rows=()))
        e = P[2] if tall else np.array([5.4, 0, 10.4])
        for dy in (-.35, .35):
            b.add(tube([e + (.45, dy * .3, 0), e + (.8, dy, -1.2), e + (.75, dy * 2.2, -3.4)], [.16, .14, .12], 6, o["thong"] or b.mat))
    if o["fur"]:
        b.add(fur(Surface(b.parts[0 if tall else 1]), b.band(H - 1.0, 0, t), 3.0, 1.6, o["fur"], 520))
    for z, m in o["stripes"]:
        b.add(strap(Surface(*b.parts), b.band(z, 0, .2, 60), 1.1, .07, m, closed=True, rows=()))


def potro(b, o):
    """boot from the skin of a colt's leg (gaucho): soft, open at the toes"""
    f = feet(o["skin"], F=b.F, lift=b.sole * .8, raw=True, dirt=o["dirt"] + .3)
    b.add(f.keep(np.maximum.reduceat((f.v[:, 0] > 9.5)[f.lv].astype(int), f.fs[:-1]) > 0))
    b.cut(lambda q: np.maximum(q.z - o["height"], q.x - o["open"] - .25 * q.y), o["t"], inside=1.6, lining=o["lining"], rows=())
    for z in o["ties"]:
        b.straps(np.concatenate([(P := b.band(z, 0, .1, 40)), P[:1]]), w=1.5, mat=o["thong"], metal=o["metal"], at=9)


STRAPS = dict(  # patterns of sandals: lists of points on the left foot (cm), width
    huarache=[([(13.8, 5.1, 1.3), (13.2, 2.4, 4.6), (10.4, -2.0, 6.0), (8.4, -4.9, 1.8)], 1.05), ([(11.2, 5.4, 1.3), (11.0, 2.6, 5.4), (8.4, -1.6, 7.2), (5.8, -4.7, 2.0)], 1.05), ([(8.6, 5.2, 1.4), (8.8, 2.8, 6.4), (6.6, -1.2, 8.4), (3.8, -4.4, 2.2)], 1.05),
              ([(14.0, -4.9, 1.5), (13.2, -2.4, 4.8), (10.4, 1.6, 5.9), (8.6, 5.2, 1.5)], 1.05), ([(11.2, -5.0, 1.6), (10.8, -2.4, 5.6), (8.2, 1.6, 7.0), (6.0, 4.9, 1.6)], 1.05), ([(8.6, -4.9, 1.7), (8.4, -2.4, 6.6), (6.4, 1.4, 8.2), (4.0, 4.6, 1.8)], 1.05),
              ([(1.8, 4.2, 1.8), (-1.6, 3.7, 6.4), (-6.4, 0, 7.4), (-1.6, -3.8, 6.6), (1.8, -4.2, 2.2)], 1.7)],
    chappal=[([(12.0, 5.4, 1.3), (11.0, 2.4, 5.3), (7.8, -2.0, 7.3), (4.8, -4.6, 2.0)], 3.0), ([(11.8, -5.0, 1.5), (10.8, -2.2, 5.4), (7.8, 2.0, 7.2), (4.8, 4.7, 1.8)], 3.0), ([(.8, 4.2, 1.8), (-1.6, 3.7, 6.2), (-6.5, 0, 7.0), (-1.6, -3.8, 6.4), (.8, -4.2, 2.2)], 2.3)],
    cross=[([(8.6, 5.2, 1.5), (9.6, 3, 5.5), (7.4, -1, 7), (4.6, -4.4, 2.2)], 2.1), ([(8.8, -5.0, 1.6), (9.8, -2.6, 5.4), (7.6, 1.5, 7), (4.4, 4.6, 2.0)], 2.1), ([(-5.2, 3.0, 4), (-3, 3.6, 7.5), (3.8, 1.0, 11.5), (3.4, -2.0, 11), (-3.4, -3.8, 7.5), (-5.4, -3.0, 4)], 1.5), ([(-6.6, 0, 6.8), (-5.0, 3.0, 6.2), (-3, 3.6, 7.0)], 1.5), ([(-6.6, 0, 6.8), (-5.0, -3.0, 6.2), (-3, -3.8, 7.0)], 1.5)],
    thong=[([(14.6, -1.6, 1.6), (13.2, -1.5, 4.6), (9.0, 1.4, 6.2), (5.4, 4.6, 2.0)], 1.1), ([(14.6, -1.6, 1.6), (13.2, -1.6, 4.6), (9.4, -3.0, 5.6), (5.6, -4.6, 2.0)], 1.1)],
    bands=[([(12.6, 5.4, 1.4), (12.4, 3, 4.6), (12.6, -1.5, 5.0), (12.4, -5.2, 1.8)], 2.6), ([(5.4, 4.8, 1.6), (6.6, 2.4, 7.4), (6.8, -.8, 8.6), (5.0, -4.4, 2.6)], 2.6), ([(1.6, 4.0, 3.0), (-1.2, 3.8, 7.8), (-6.0, 0, 9.4), (-1.2, -4.0, 8.2), (1.6, -4.2, 3.4)], 1.7), ([(-1.2, 3.8, 8.6), (3.6, 1.6, 11.6), (3.8, -1.2, 11.8), (-1.2, -4.0, 9.0)], 1.5)],
    roman=[([(13.4, 5.3, 1.3), (13.2, 2.6, 4.4), (13.4, -1.6, 4.8), (13.0, -5.0, 1.6)], 1.4), ([(9.6, 5.4, 1.4), (10.0, 2.8, 5.6), (10.2, -1.2, 6.2), (9.4, -5.0, 1.8)], 1.4), ([(5.6, 4.8, 1.6), (6.9, 2.4, 7.2), (7.1, -.8, 8.2), (5.4, -4.6, 2.4)], 1.4), ([(1.2, 4.0, 3.0), (3.6, 2.6, 10.0), (4.4, -.4, 11.2), (1.0, -4.0, 3.4)], 1.4), ([(13.6, -.4, 4.9), (10.1, 0, 6.3), (6.9, 0, 8.4), (3.9, 0, 11.4)], 1.0), ([(-6.4, 0, 2), (-6.8, 0, 6), (-5.2, 0, 11.2)], 1.6), ([(3.8, .8, 12.2), (-.6, 3.6, 11.4), (-5, 0, 11), (-.6, -3.6, 11.4), (3.8, -.8, 12.2)], 1.5)],
    toe=[([(16.8, -4.3, 1.6), (16.6, -2.6, 3.9), (16.6, -1.2, 1.8)], 1.0), ([(9.4, 5.4, 1.4), (9.8, 2.8, 5.6), (10.0, -1.2, 6.2), (9.2, -5.0, 1.8)], 2.8)],
    tyre=[([(12.8, 5.4, 1.2), (12.4, 2.5, 4.8), (9.0, -1.8, 6.4), (6.6, -4.6, 1.8)], 1.9), ([(12.6, -5.2, 1.4), (12.2, -2.2, 5.0), (9.2, 2.2, 6.0), (6.8, 5.0, 1.6)], 1.9), ([(.8, 4.2, 1.8), (-1.6, 3.7, 6.6), (-6.4, 0, 7.6), (-1.6, -3.8, 6.8), (.8, -4.2, 2.2)], 1.7), ([(-1.4, 3.8, 7.4), (3.0, 2.0, 11.2), (3.4, -1.4, 11.4), (-1.4, -3.9, 7.8)], 1.6)])


def sandal(b, o):
    """a sole with straps over the bare foot"""
    f = feet(o["skin"], F=b.F, lift=b.sole, raw=True, dirt=o["dirt"] + .3)
    b.add(f)
    m = o["strap"] or b.mat
    on = Surface(f)
    for i, (P, w) in enumerate(STRAPS[o["pattern"]]):
        P = np.array(P, float)
        P[:, 2] += b.sole * step(P[:, 2], 12, 4)
        q = []
        ends = [np.r_[P[0][:2] * 1.0, b.sole - .15]] if P[0][2] < 4 else []
        tail = [np.r_[P[-1][:2], b.sole - .15]] if P[-1][2] < 4 else []
        b.add(strap(on, np.array(ends + list(P) + tail), w * o["wide"], o["t"], m, .03 + .02 * i, rows=(.18,) if o["sewn"] else (), out=q))
        if o["buckle"] == i:
            k = int(len(q[0]) * .3)
            b.add(buckle(Surface(*b.parts), q[0][k], q[2][k], w * o["wide"], 1.5, o["metal"], .3, .13))
        if o["studs"] and w > 1.2:
            k = np.arange(2, len(q[0]) - 2, 3)
            b.add(studs(q[0][k], q[1][k], .2, o["studs"]))


def ribbonbow(c, m, w, h, mat, up=(0, 0, 1)):
    """a tied bow lying on the normal m"""
    f = frame(m, up)
    out = [ball(h * .32, mat, 10, (1, 1, .8)).move(c)]
    for s in (-1, 1):
        for t, k in ((np.array([[0, 0, .1], [.45, .32, .5], [1, .22, .35], [1.05, -.25, .25], [.5, -.3, .35], [0, 0, .1]]), 1), (np.array([[0, 0, .1], [.35, -.6, .25], [.62, -1.35, .12]]), .8)):
            P = c + (t[:, :1] * s * w * .5) * f[:, 1] + t[:, 1:2] * w * .5 * f[:, 2] + t[:, 2:] * h * f[:, 0]
            P = path(P, 14)
            out.append(sweep(P, ring(8, h * .5 * k, k=3, ry=.05), mat, up=np.cross(np.gradient(P, axis=0), m[None])))
    return join(out)


def beadwork(ground="#e9e4d8", *colors, size=.19):
    """rows of glass beads: stripes and triangles by the attribute pat (x along, y across, in centimetres)"""
    cs = list(colors) or ["#1f4e8c", "#b3261e", "#e0b030"]

    def fn(name):
        n = mat.Net(name)
        v = n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.attr("pat"), Scale=1 / size)
        cell = n.put("ShaderNodeVectorMath", {"operation": "FLOOR"}, Vector=v)
        x, y = (n.math("MULTIPLY", n.put("ShaderNodeSeparateXYZ", None, i, Vector=cell), size) for i in (0, 1))
        y = n.math("ABSOLUTE", y)
        col = n.mix(0.0, mat.rgb(ground), mat.rgb(ground))
        tri = n.math("PINGPONG", x, 1.1)
        col = n.mix(n.math("LESS_THAN", y, n.math("ADD", n.math("MULTIPLY", tri, 1.1), .25)), col, mat.rgb(cs[0]))
        col = n.mix(n.math("LESS_THAN", y, n.math("SUBTRACT", n.math("MULTIPLY", tri, 1.1), .15)), col, mat.rgb(cs[1 % len(cs)]))
        col = n.mix(n.math("LESS_THAN", y, n.math("SUBTRACT", n.math("MULTIPLY", tri, 1.1), .6)), col, mat.rgb(cs[2 % len(cs)]))
        f = n.put("ShaderNodeVectorMath", {"operation": "FRACTION"}, Vector=v)
        d = n.put("ShaderNodeVectorMath", {"operation": "DISTANCE"}, 1, i0=n.put("ShaderNodeVectorMath", {"operation": "MULTIPLY"}, i0=f, i1=(1, 1, 0)), i1=(.5, .5, 0))
        h = n.ramp(d, .62, .15)
        col = n.mix(n.ramp(d, .40, .6), col, (.02, .018, .015))
        return n.finish(col, .28, 0, n.bump(h, .9, .02), Coat_Weight=.4, Coat_Roughness=.1)
    return mat.define("beads %s %s %s" % (ground, " ".join(cs), size), fn)


def straw(b, o):
    """waraji: a sole woven of straw, cords between the toes and round the ankle; over bare feet or tabi"""
    if o["sock"]:
        f = tabifoot(b.F, o["sock"], b.sole * .85, 15.5)
    else:
        f = feet(o["skin"], F=b.F, lift=b.sole * .85, raw=True, dirt=.7)
    b.add(f)
    m = o["straw"]
    r = np.random.default_rng(3)
    I, O = b.edge(.1, 60)
    xs = np.linspace(-6.9, b.length - 1.6, 30)
    for i, x in enumerate(xs):                                  # wefts over and under the warps
        y0, y1 = np.interp(x, I[:, 0], I[:, 1]) * .97, np.interp(x, O[:, 0], O[:, 1]) * .97
        y = np.linspace(y0 - r.uniform(0, .35), y1 + r.uniform(0, .35), 9)
        z = b.sole * .5 + .17 * np.cos(np.arange(9) * np.pi + i * np.pi)
        z[0] = z[-1] = b.sole * .42
        b.add(tube(np.stack([x + .05 * r.normal(size=9), y, z], 1), [.24] + [.43] * 7 + [.24], 6, m))
    for y in (-2.4, 0, 2.4):
        b.add(tube([(-6.6, y * .7, b.sole * .5), (4, y, b.sole * .5), (b.length - 1.6, y * .8, b.sole * .5)], .26, 6, m))
    on = Surface(f)
    c = o["cord"] or m
    k = .33
    s_ = b.sole
    def go(P, lift=k * .8, n=26):
        P = path(np.array(P, float), n)
        q, N = on.near(P)
        h = ((P - q) * N).sum(1)
        b.add(rope(q + smooth(N, 3) * np.maximum(lift, np.minimum(h, 1.2))[:, None], k, 2, seg=5, mat=c))
    for sd in (-1, 1):
        go([(15.2, -1.55, s_ + .2), (14.0, -1.5, s_ + 3.4), (10.4, 1.2 * sd - .6, s_ + 5.4), (6.0, 4.2 * sd, s_ + 3.4), (3.2, 4.9 * sd, s_ + .5)])
        go([(3.2, 4.9 * sd, s_ + .6), (4.8, 2.6 * sd, 9.8), (5.0, -.4 * sd, 11.6), (1.4, -3.9 * sd, 10.6), (-4.2, -2.6 * sd, 10.4), (-5.9, 0, 10.4)])
        go([(-3.6, 3.8 * sd, s_ + .3), (-4.9, 3.0 * sd, 5.4), (-6.3, .6 * sd, 9.6)], n=12)
    go([(3.6, .4, 13.2), (.4, 3.7, 12.8), (-4.8, .4, 12.2), (-.4, -3.5, 12.6), (3.6, -.4, 13.2)], n=30)
    p, m2 = on.near([(3.4, .2, 13.2)])
    b.add(ribbonbow(p[0] + m2[0] * .4, m2[0], 3.6, .7, c))


def tabifoot(F, mat, lift=0.0, top=16.0, thick=.28, tris=5000):
    """a sock or boot with the big toe apart, in foot centimetres"""
    p = footmesh(F, .26, tris, thick, top, tabi=True)
    p.v[:, 2] += (lift + thick) * step(p.v[:, 2], 12, 4)
    p.at = dict(sd=np.stack([np.where(p.v[:, 0] > 9, p.v[:, 1] + 1.3, 9)] + [np.full(len(p.v), 9.0)] * 2, 1).clip(-2, 2), sl=np.repeat(p.v[:, :1], 3, 1), sa=np.ones(len(p.v)) * step(p.v[:, 2], 2, 3))
    return p.mat(seamed(mat))


def tabi(b, o):
    """jikatabi: cloth boots with a parted toe, rubber sole, clasps at the back of the leg"""
    H = o["height"]
    p = tabifoot(b.F, b.mat, b.sole * .7, 17.5, .32, 7000)
    b.add(p)
    leg = b.cut(lambda q: np.maximum(q.z - H, 13.5 - q.z), .16, lift=0, inside=1.5)
    I, O = b.edge(.15, 60)
    q, r = clip(p, p.v[:, 2] - (b.sole + 1.1 + .7 * step(p.v[:, 0], 13, 18) + .5 * step(-p.v[:, 0], 2, 5)))         # rubber: the foot itself, cut low and thicker, so that it follows the parted toe
    n = q.normals()
    q.v = q.v + n * (.16, .16, 0)
    q.v[:, 2] *= 1 - step(-n[:, 2], .05, .55)
    q.at = {}
    b.add(hem(q.mat(o["rubber"]), r, .22))
    P = np.array([b.band(z, 0, .16, 72)[33] for z in np.linspace(11, H - .5, 14)])
    on = Surface(*b.parts)
    b.add(strap(on, P, 1.5, .10, b.mat, tight=3))
    on = Surface(*b.parts)
    C, N = on.near(P[2:-1:2] + (-.3, .1, 0))
    for c, n in zip(C, smooth(N, 2)):                           # kohaze
        b.add(box(.10, .55, 1.0, o["metal"], .04).xf(frame(n)).move(c + n * .04))


def wooden(b, o):
    """clogs cut from one piece of wood"""
    hole = lambda q: opening(q, o["back"], o["throat"], o["dip"])
    b.sock(o["sock"], o["sock_to"])
    b.cut(hole, .9, b.mat, lift=-.35, rows=(), inside=1.4)
    p = b.parts[-1]
    g = b.slab(-.02, b.sole + .5, .30, b.mat, .3, waist=.1, n=40)
    b.add(g)


COMMON = dict(covered=0, stuff="leather", color="#1d1612", height=15.0, t=.16, sock=None, sock_to=18, lining="leather #8a6a48 dirt=.4", metal="brass", soles={}, bind=None, rows=(.28,), skin=SKIN, dirt=.25)
MAKERS = dict(
    low=(low, dict(back=6.6, throat=6.6, dip=1.1, tongue=None, quarter=False, vamp=None, latchet=None, frame=1.7, stones=None, ribbon=None, sock="wool #ddd5c4", soft=.35)),
    laced=(laced, dict(gap=1.3, throat=7.6, tonguemat=None, topline="straight", upper=None, facing=None, trim=None, counter=True, backstay=True, cap=False, cuff=None, eyelets=7, z0=8.4, hooks=0, lace="cotton #2a2019", knot=True, sock="wool #5a5648")),
    pulled=(pulled, dict(topline="straight", topk=1.0, upper=None, foot=None, vamp=None, counter=None, cap=False, seam="sides", turned=None, trim=None, tassel=None, loops=False, ankle=None, applique=(), fur=None, sewn=True)),
    moccasin=(moccasin, dict(back=5.6, throat=8.4, plug=False, beads=None, flap=0, flapmat=None, ties=(), thong=None, fur=None, stripes=(), sock="skin #b98463", stuff="suede")),
    sandal=(sandal, dict(pattern="cross", strap=None, wide=1.0, sewn=True, buckle=None, studs=None, t=.22)), straw=(straw, dict(straw="straw", cord=None, soles=None)),
    potro=(potro, dict(open=12.4, ties=(), thong="leather #4a2f1c grain=.25 scale=2")), tabi=(tabi, dict(rubber="rubber", soles=None)), wooden=(wooden, dict(back=5.6, throat=9.2, dip=.7, sock="wool #8a8478", soles=None)))
RUBBER = dict(mat="rubber #24211e", welt=.3, lifts=False, waist=.12)
SHOES = {
    "buckle shoe": ("low", dict(straight=True, heel=2.6, tongue=(2.7, 13.4), quarter=True, latchet=(3.2, 4.4), polish=.6)),
    "slipper": ("low", dict(toe="almond", curl=.35, spring=1.2, heel=0, sole=.5, back=4.4, throat=8.6, color="#b98a2e", sock="skin #b98463", soles=dict(welt=.1), soft=.5)),
    "curled shoe": ("low", dict(toe="sharp", curl=1.05, spring=1.6, heel=.5, sole=.5, back=5.8, throat=8.8, color="#7e2418", bind="gold", vamp=(10.4, None, -1.2), soles=dict(welt=.1), sock="cotton #e2dccb")),
    "cloth shoe": ("low", dict(stuff="cotton", color="#18181c", heel=0, sole=1.2, spring=.8, back=5.6, throat=8.0, bind="cotton #101013", rows=(), sock="cotton #e6e0d2", soles=dict(welt=.12, layers=["linen #cfc7b4", "linen #ded7c6"]))),
    "espadrille": ("low", dict(stuff="canvas", color="#d6ccb2", toe="wide", heel=0, sole=1.5, spring=.4, back=5.6, throat=8.6, sock="skin #b98463", soles=dict(rope="rope #b89a64"))),
    "clog": ("wooden", dict(stuff="wood", color="#a98352", toe="point", curl=.25, spring=2.2, heel=1.4, sole=1.4, fat=.35, soft=0)),
    "ankle boot": ("laced", dict(height=14.5, heel=2.4)),
    "brogan": ("laced", dict(height=12.5, toe="square", straight=True, eyelets=4, z0=8.6, heel=2.0, backstay=False, counter=False, soles=dict(nails="hob"))),
    "ammunition boot": ("laced", dict(height=15.5, toe="blunt", cap=True, heel=2.8, soles=dict(nails="hob", welt=.45), polish=.45)),
    "service shoe": ("laced", dict(height=14.5, toe="blunt", color="#5c3a20", heel=2.4, polish=.5, soles=dict(nails="hob"))),
    "jump boot": ("laced", dict(height=27, toe="blunt", cap=True, color="#4a2814", eyelets=12, heel=2.8, polish=.8, soft=.55, lace="cotton #3a2214", soles=dict(heelmat="rubber #2a2522", lifts=False))),
    "combat boot": ("laced", dict(height=27, stuff="suede", color="#5c4630", eyelets=7, toe="blunt", heel=2.4, cuff=("leather #4a3018 wear=.5 grain=.25 scale=2", 9.5), soft=.55, soles=RUBBER)),
    "black boot": ("laced", dict(height=25, toe="blunt", cap=True, eyelets=10, heel=2.4, polish=.6, soft=.5, lace="cotton #15120f", soles=RUBBER)),
    "jungle boot": ("laced", dict(height=26, toe="blunt", upper="canvas #4a5134", facing=True, eyelets=10, heel=2.0, sole=1.0, soft=.55, lace="cotton #23261a", soles=dict(RUBBER, tread=True, welt=.35))),
    "canvas boot": ("laced", dict(height=15, stuff="canvas", color="#5d5f41", upper="canvas #5d5f41", facing=True, cap=True, trim="rubber #3a3a30", eyelets=7, heel=0, sole=1.4, lace="cotton #6a6a4a", soles=dict(RUBBER, welt=.25, tread=True))),
    "riding boot": ("pulled", dict(height=41, topline="front", ease=(.9, .7, 1.0), soft=.35, heel=2.9, polish=.9, counter=7.4, loops=True)),
    "soft boot": ("pulled", dict(height=39, ease=(1.1, 1.0, 1.3), soft=1.0, slouch=.5, heel=2.4, polish=.45, counter=7.0)),
    "russian boot": ("pulled", dict(height=36, ease=(1.2, 1.1, 1.4), soft=1.15, slouch=.18, heel=2.4, polish=.55, vamp=(1.2, 10.2), counter=7.6, loops=True)),
    "top boot": ("pulled", dict(height=40, ease=(.9, .7, 1.0), soft=.35, heel=2.7, polish=.85, counter=7.2, turned=(8.5, "leather #9a6a3e wear=.4 grain=.2 scale=2"), loops=True)),
    "cavalier boot": ("pulled", dict(height=37, toe="square", straight=True, ease=(1.3, 1.5, 4.6), soft=.9, slouch=.35, heel=3.2, color="#4a2e1a", polish=.3, turned=(11, "leather #5a3a22 wear=.5 grain=.3 scale=2", 1.8), counter=7.4)),
    "hussar boot": ("pulled", dict(height=35, topline="heart", ease=(.9, .7, .9), soft=.4, heel=2.4, polish=.85, trim="wool #d8b04a", tassel="wool #d8b04a", counter=7.0)),
    "jackboot": ("pulled", dict(height=34, toe="blunt", ease=(1.1, 1.3, 1.7), soft=.7, slouch=.12, heel=2.6, vamp=(1.2, 9.8), counter=8.0, polish=.4, loops=True, soles=dict(nails="hob", welt=.42))),
    "heavy jackboot": ("pulled", dict(height=46, topline="knee", ease=(1.6, 1.7, 2.6), soft=.12, toe="square", straight=True, heel=3.8, polish=.6, counter=7.4, t=.26)),
    "turkish boot": ("pulled", dict(height=33, toe="almond", curl=.4, spring=1.3, topline="front", ease=(1.1, 1.1, 1.5), soft=.85, slouch=.3, heel=1.2, sole=.5, color="#b5852a", polish=.3, seam="sides", soles=dict(welt=.12))),
    "persian boot": ("pulled", dict(height=37, toe="point", curl=.55, spring=1.5, topline="front", ease=(1.0, 1.0, 1.3), soft=.7, slouch=.2, heel=3.4, sole=.5, color="#6e3320", polish=.4, soles=dict(welt=.12, taper=.16))),
    "mongol boot": ("pulled", dict(height=34, toe="almond", curl=.55, spring=1.6, ease=(1.8, 2.0, 2.6), soft=.3, heel=0, sole=2.1, color="#6b2a1c", polish=.35, bind="wool #2f5a3c", counter=9.5, foot="leather #2d5038 grain=.25 scale=2", vamp=(2.0, 9.5), soles=dict(welt=.15, layers=["leather #cbbf9f", "felt #e6dfca", "leather #cbbf9f", "felt #e6dfca"]))),
    "kazakh boot": ("pulled", dict(height=38, topline="knee", topk=.9, toe="point", curl=.3, spring=1.2, ease=(1.5, 1.5, 2.0), soft=.6, heel=3.4, color="#2b1a10", polish=.4, bind="felt #8a7a60", vamp=(1.6, 9.6), counter=8.2, soles=dict(welt=.2, taper=.12))),
    "chinese boot": ("pulled", dict(height=29, toe="blunt", stuff="velvet", color="#17181f", ease=(1.5, 1.5, 1.9), curl=.22, spring=1.4, soft=.45, heel=0, sole=2.2, sewn=False, seam="sides", bind="cotton #0e0e12", lining="cotton #4a5a7a", soles=dict(welt=.1, waist=.1, layers=["linen #d8d2c2", "linen #ece7da", "linen #ece7da"]))),
    "valenki": ("pulled", dict(height=33, toe="wide", stuff="felt", color="#6f685d", fat=.75, t=.45, ease=(1.0, 1.1, 1.3), soft=.75, slouch=.1, heel=.5, sole=.9, spring=.9, sewn=False, seam=None, lining="felt #5f594f", soles=dict(mat="felt #4d473e", welt=.05, lifts=False, waist=.05))),
    "moccasin": ("moccasin", dict(color="#a98456", beads=("#e9e4d8", "#1f4e8c", "#b3261e", "#e0b030"), heel=0, sole=.4, spring=.4, thong="suede #c9a878", soles=dict(mat="leather #a08058 rough=.8", welt=.08, waist=.1))),
    "woodland moccasin": ("moccasin", dict(color="#8a6238", plug=True, flap=3.0, heel=0, sole=.25, spring=.4, soles=dict(mat="suede #7a5630", welt=-.1, waist=.1), ties=(11.6,), thong="suede #c9a878")),
    "high moccasin": ("moccasin", dict(color="#b8935f", height=32, ease=(1.0, 1.0, 1.4), soft=.6, slouch=.45, heel=0, sole=.4, spring=.6, ties=(26.0,), thong="suede #8a6238", soles=dict(mat="leather #a08058 rough=.8", welt=.08, waist=.1))),
    "mukluk": ("moccasin", dict(color="#9a7b55", height=31, ease=(1.4, 1.4, 1.9), toe="wide", soft=.5, fat=.35, plug=True, heel=0, sole=.4, spring=.4, fur="wool #d8cdb8", ties=(13.0,), stripes=((27.0, "felt #7a2418"), (25.4, "felt #e0d8c4"), (23.8, "felt #243a55")), thong="suede #5c3f24", soles=dict(mat="suede #6a4c2c", welt=-.05, waist=.1))),
    "jikatabi": ("tabi", dict(stuff="canvas", color="#6a6040", height=21, ease=(.7, .7, .8), sole=1.0, heel=0, soft=.5, metal="brass")),
    "waraji": ("straw", dict(sole=1.1, heel=0, spring=0, toe="round", straight=True)),
    "leather sandal": ("sandal", dict(color="#6b4324", sole=1.0, heel=.5, spring=.3, buckle=2, soles=dict(welt=.35, waist=.1))),
    "thong sandal": ("sandal", dict(color="#5a3a20", pattern="thong", sole=.9, heel=.4, spring=.3, soles=dict(welt=.35, waist=.1))),
    "band sandal": ("sandal", dict(color="#7a4a26", pattern="bands", sole=1.0, heel=.5, spring=.3, buckle=3, soles=dict(welt=.35, waist=.1))),
    "roman sandal": ("sandal", dict(color="#6a4628", pattern="roman", sole=1.0, heel=0, spring=.3, soles=dict(welt=.35, waist=.1))),
    "toe sandal": ("sandal", dict(color="#4a2a18", pattern="toe", sole=1.0, heel=.6, spring=1.0, soles=dict(welt=.35, waist=.1))),
    "tyre sandal": ("sandal", dict(stuff="rubber", color="#1f1d1b", pattern="tyre", sole=1.4, heel=0, spring=.5, sewn=False, t=.26, soles=dict(RUBBER, welt=.3, tread=True)))}
SHOES.update({
    "latchet shoe": ("low", dict(toe="square", straight=True, heel=2.6, tongue=(2.6, 12.6), quarter=True, ribbon="silk #7a1f22", throat=6.4, polish=.5, color="#2a1a12")),
    "cow mouth shoe": ("low", dict(toe="wide", width=1.1, straight=True, heel=0, sole=.7, spring=.3, back=5.4, throat=10.4, color="#3a2618", polish=.3, vamp=(13.0, None, .4), sock="wool #8c2a22", soles=dict(welt=.2))),
    "lapti": ("low", dict(stuff="straw", color="#b99a5e", toe="blunt", heel=0, sole=.7, spring=.4, back=5.4, throat=8.4, rows=(), sock="linen #cdc3a8", bind="rope #a98a54", lining="straw", soles=dict(rope="straw #a98a52"))),
    "carik": ("moccasin", dict(color="#8a6238", plug=True, toe="almond", curl=.55, spring=1.2, heel=0, sole=.3, back=5.0, throat=8.8, ties=(11.6,), thong="leather #4a3018 grain=.25 scale=2", sock="wool #d8cfb8", soles=dict(mat="leather #7a5630 rough=.8", welt=.02, waist=.1))),
    "cavalry boot": ("laced", dict(height=38, toe="blunt", color="#5a341a", eyelets=15, hooks=6, heel=2.8, polish=.75, soft=.5, ease=(.7, .6, .8), lace="cotton #3a2414")),
    "shoepac": ("laced", dict(height=25, stuff="rubber", color="#2b2a24", upper="leather #7a5030 wear=.5 grain=.25 scale=2", eyelets=8, heel=1.0, sole=1.0, soft=.55, fat=.12, backstay=False, soles=dict(RUBBER, tread=True, welt=.25))),
    "cowboy boot": ("pulled", dict(height=34, toe="almond", topline="front", color="#5a3218", ease=(1.0, 1.0, 1.5), soft=.6, slouch=.12, heel=4.2, polish=.45, vamp=(1.4, 9.8), counter=8.0, loops=True, soles=dict(taper=.2))),
    "soft-soled boot": ("pulled", dict(height=35, toe="almond", color="#1c1613", ease=(.7, .7, .9), soft=.85, slouch=.3, heel=0, sole=.35, spring=.4, polish=.35, seam="back", counter=6.8, soles=dict(mat="leather #2a1d14 rough=.8", welt=.02, waist=.1))),
    "colt boot": ("potro", dict(color="#b39a78", height=33, ease=(.6, .6, .8), soft=.8, slouch=.35, heel=0, sole=.25, spring=0, polish=.1, ties=(29.5,), lining="suede #a08860", soles=None)),
    "huarache": ("sandal", dict(color="#8a5a30", pattern="huarache", sole=1.1, heel=0, spring=.3, soles=dict(welt=.35, waist=.1))),
    "chappal": ("sandal", dict(color="#3a2214", pattern="chappal", sole=1.3, heel=.5, spring=.4, buckle=2, soles=dict(welt=.4, waist=.1))),
    "zori": ("sandal", dict(stuff="cotton", color="#2a2a30", pattern="thong", sole=1.0, heel=0, spring=.1, sewn=False, soles=dict(rope="straw #c2a866")))})
SHOES["cossack boot"] = SHOES["russian boot"]


def stuff(kind, color, wear=.4, dirt=.25, polish=.4):
    if kind == "leather":
        return "leather %s wear=%.2f dirt=%.2f rough=%.2f grain=.25 scale=2" % (color, wear, dirt, .64 - .3 * polish)
    return "%s %s wear=%.2f dirt=%.2f" % (kind, color, wear, dirt)


def boot(kind="ammunition boot", color=None, wear=.4, polish=None, rig_name=RIG, build=None, F=None, spurs=None, **over):
    """like shoe(), but gives the unfinished Boot: add your own pieces to it, then .done()"""
    family, spec = SHOES[kind]
    fn, d = MAKERS[family]
    o = {**COMMON, **d, **spec, **over}
    b = Boot(rig_name=rig_name, build=build, F=F, **{k: o[k] for k in ("height", "toe", "ease", "sole", "heel", "spring", "curl", "soft", "slouch", "fat", "width", "straight", "na", "fine") if k in o})
    polish = o.get("polish", .4) if polish is None else polish
    b.mat = stuff(o["stuff"], color or o["color"], wear, o["dirt"], polish)
    for v in [b.mat] + [x for x in list(o.values()) + list((o["soles"] or {}).values()) if isinstance(x, str) and " " in x]:
        known(v)
    if o.get("tonguemat", 1) is None:
        o["tonguemat"] = b.mat
    for k in ("upper", "foot"):
        if isinstance(o.get(k), str) and o[k][0] == "#":
            o[k] = stuff(o["stuff"], o[k], wear, o["dirt"], polish)
    fn(b, o)
    if o["soles"] is not None:
        b.soles(**{**dict(mat="leather #35200f wear=.5 dirt=%.2f grain=.3 scale=2" % o["dirt"]), **o["soles"]})
    if spurs:
        b.spur(**(spurs if isinstance(spurs, dict) else dict(metal=spurs)))
    return b


def shoe(kind="ammunition boot", color=None, side="both", legs=None, **over):
    """a finished pair of shoes in the rest pose, with weights. kind: see SHOES; every value there and in MAKERS and Boot can be overridden, e.g. shoe("riding boot", "#2a1810", height=44, spurs="brass").
    legs: what is worn over it, a name from LEGWEAR or dict(kind="puttees", color="#7d7049", ...)"""
    if not legs:
        return boot(kind, color, **over).done(side)
    w = dict(legs) if isinstance(legs, dict) else dict(kind=legs)
    b = boot(kind, color, covered={**LEGDEF, **LEGWEAR[w["kind"]][1], **w}["low"] or 1, **over)
    c = legwear(under=b, raw=True, **w)
    out = join(c.parts)
    p = cull(join(b.parts), out)
    p.v, out.v = b.pose(p.v), b.pose(out.v)
    return b.F.finish(p + out, side)


# ---------------------------------------------------------------- worn over shoes and stockings
def footstrap(b, mat, x=4.4, w=1.7, y=4.8):
    P = path(np.array([(x, y, 3.2), (x, y + .1, 1.0), (x, y * .6, -.12), (x, -y * .6, -.12), (x, -y - .1, 1.0), (x, -y, 3.4)]), 24)
    b.add(sweep(P, ring(8, .09, k=4, ry=w / 2), mat, up=(1.0, 0, 0)))


def gaiter(b, o):
    """cloth gaiters buttoned, laced or buckled on the outer side"""
    H, t = o["height"], o["t"]
    f = b.top(o["topline"], o["topk"])
    lo, x0 = o["low"], o["front"]
    low_ = (lambda q: np.interp(q.x, (-8, -4, 0, 6, 10), (3.4, 2.7, 2.3, 2.6, 4.0)) - q.z) if lo is None else (lambda q: lo - q.z + .5 * np.sin(np.radians(q.a)) ** 2)
    away = lambda q: np.maximum(np.maximum(q.z - H - f(q), q.x - x0 + .05 * q.y ** 2), low_(q))
    b.cut(away, t, rows=(.3,), inside=1.5, bind=o["bind"], lining=o["lining"])
    z1, z0 = H - .3, (3.0 if lo is None else lo + .3)
    mid = lambda q: q.x - b.F.axis(q.z)[:, 0] - o["line"]
    def strip(x, w):                                            # a flap of cloth down the outer side
        b.cut(lambda q: np.maximum(away(q) + .06, np.where(q.y > 0, np.abs(mid(q) - x) - w / 2, 9)), .09, lift=t, rows=(.25,))
    if o["close"] == "buttons":
        strip(0, 2.3)
        n = max(2, int((z1 - z0) / o["every"]))
        P, N = b.flank(np.linspace(z1 - 1.1, z0 + .8, n), o["line"] - .1)
        b.add(studs(P + N * (t + .10), N, o["button"], o["metal"], .62))
    elif o["close"] == "laces":
        for x in (-1.35, 1.35):
            strip(x, 1.5)
        n = max(3, int((z1 - z0) / 2.6))
        z = np.linspace(z1 - 1.2, z0 + 1.0, n)
        a, b_ = b.flank(z, o["line"] - .95), b.flank(z, o["line"] + .95)
        for (Q_, M) in (a, b_):
            b.add(eyelets(Q_ + M * (t + .12), M, .27, o["metal"]))
        for i in range(n):
            for (Q_, M), (R, K) in ((a, b_),) if i == n - 1 else ((a, b_), (b_, a)):
                j = min(i + 1, n - 1)
                m = (Q_[i] + R[j]) / 2 + (M[i] + K[j]) / 2 * (t + .42)
                b.add(tube(path([Q_[i] + M[i] * (t + .1), m, R[j] + K[j] * (t + .1)], 7), .13, 5, o["lace"]))
    for z in o["straps"]:                                       # straps round the leg or over the side, with buckles
        P = b.band(z, 0, t, 48)
        P = np.concatenate([P, P[:1]]) if o["round"] else P[4:24]
        b.straps(P, w=o["strapw"], mat=o["strap"], metal=o["metal"], at=13 if o["round"] else 9)
    if o["under"]:
        footstrap(b, o["under"])


def puttee(b, o):
    """a band of cloth wound round the leg from the ankle up, with its tape at the top"""
    H, W, z0, t = o["height"], o["w"], o["low"], o["t"]
    n = 40
    a = np.arange(n) * 2 * np.pi / n
    zs = np.arange(z0 - 2, H + 4, .5)
    e = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    c = np.repeat(b.F.axis(zs), n, 0)
    e_ = np.tile(e, (len(zs), 1))
    R = ((b.surface.ray(c, e_) - c) * e_).sum(1).reshape(len(zs), n)
    pitch = o["pitch"]
    th = np.arange(int(((H - z0 - W) / pitch + 2.1) * n) + 1) * 2 * np.pi / n
    r = np.random.default_rng(5)
    k = np.arange(0, th[-1] + 7, 2.2)
    raw = pitch * (th / (2 * np.pi) - 1) + np.interp(th, k, r.normal(0, .07, len(k))) * pitch
    base = z0 + np.clip(raw, 0, H - z0 - W)                     # level at both ends
    grow = np.clip(raw / pitch, -1, 0) + np.clip((raw - (H - z0 - W)) / pitch, 0, 1.3)
    v = np.array([.012, 0, .03, .12, .45, .8, 1.0])
    off = np.array([0, .75, 1.0, 1.05, .75, .35, .05]) * t * 2.2
    P = []
    for i in range(len(th)):
        z = base[i] + v * W + .5 * np.cos(th[i] + .6) * o["tilt"] * (abs(grow[i]) < 1e-9)
        q = b.F.axis(z)
        P.append(q + e[i % n] * (np.interp(z, zs, R[:, i % n]) + off + grow[i] * t * 1.5 + .025 * np.sin(v * 9 + th[i] * 1.7))[:, None])
    p = grid(np.array(P), mat=b.mat)
    q = p.v - b.F.axis(p.v[:, 2])
    b.add(p if ((p.normals() * q * (1, 1, 0)).sum(1).mean() > 0) else p.flip())
    on = Surface(*b.parts)
    if o["cord"]:                                               # crossed cords instead of the plain band
        for s in (-1, 1):
            q = np.linspace(0, 2 * np.pi * (H - z0 - 3) / 9, 90)
            z = z0 + 1.5 + 9 * q / 2 / np.pi
            L = b.F.axis(z) + np.stack([np.cos(q), s * np.sin(q), 0 * q], 1) * 9
            L = on.near(L)[0]
            b.add(tube(L + (L - b.F.axis(z)) * .02, .2, 5, o["cord"]))
    for i in range(o["tapes"]):
        z = H - W * .28 + (i - 1) * 1.0
        b.add(strap(on, b.band(z, (-1) ** i * .9, t * 2, 44), 1.5, .06, o["tape"] or b.mat, .03 * i, closed=True, rows=(), tight=4))
    if o["tapes"]:
        P, N = b.flank([H - W * .28, H - W * .28 - 2.0, H - W * .28 - 4.4], -.6)
        b.add(strap(Surface(*b.parts), P, 1.3, .06, o["tape"] or b.mat, .05, rows=(), tight=2))


LEGDEF = dict(height=44, spring=.6, stuff="wool", color="#17171a", t=.13, ease=(.75, .5, .55), fat=.32, soft=.45, slouch=0, heel=2.5, low=None, front=10.6, topline="straight", topk=1.0, bind=None, lining="linen #a89a7e", line=-.4, close="buttons", every=2.6, button=.45,
               metal="brass", straps=(), strap="leather #15110e grain=.25 scale=2 rough=.5", strapw=1.7, round=True, under="leather #1c1511 grain=.25 scale=2", lace="cotton #3a3626", dirt=.35, w=8.6, pitch=4.3, tilt=1.0, tapes=3, tape=None, cord=None)
LEGWEAR = {
    "gaiters": (gaiter, dict(straps=(41.0,), topline="front")),
    "long gaiters": (gaiter, dict(height=60, color="#e2dccb", stuff="linen", topline="front", topk=1.6, metal="tin", straps=(45.0,), every=2.8)),
    "half gaiters": (gaiter, dict(height=24, every=2.3)),
    "spats": (gaiter, dict(height=16.5, stuff="canvas", color="#e6e1d4", every=2.1, metal="horn", topline="straight", front=10.0)),
    "anklets": (gaiter, dict(height=22.5, low=10.2, stuff="canvas", color="#8a7d55", t=.24, close=None, straps=(20.6, 12.6), strap="canvas #8a7d55", round=False, strapw=2.2, under=None, soft=.2, front=99)),
    "canvas leggings": (gaiter, dict(height=31, stuff="canvas", color="#8f8560", close="laces", soft=.35, front=9.6, under="leather #4a3018 grain=.25 scale=2")),
    "leather leggings": (gaiter, dict(height=41, low=11.5, stuff="leather", color="#4a2a16", t=.26, ease=(1.3, .8, .9), close=None, straps=(39.0, 14.0), strap="leather #3a2010 grain=.25 scale=2", under=None, soft=.05, topline="front", front=99)),
    "botas": (gaiter, dict(height=39, low=9.5, stuff="leather", color="#6b4424", t=.24, ease=(1.2, .8, 1.3), close=None, straps=(36.5,), strap="wool #8e2f22", strapw=1.4, metal="wool #8e2f22", under=None, soft=.4, topline="front", topk=.7, front=99, dirt=.4)),
    "puttees": (puttee, dict(height=44, low=9.5, color="#7d7049", stuff="wool", t=.11, soft=0)),
    "leg wraps": (puttee, dict(height=42, low=8.5, color="#c9bfa4", stuff="linen", t=.13, w=10, pitch=6.5, tapes=0, cord="rope #7a6240", soft=0)),
    "kyahan": (gaiter, dict(height=41, low=10.5, stuff="cotton", color="#1c2336", close=None, straps=(39.2, 13.0), strap="cotton #1c2336", strapw=1.1, metal="cotton #1c2336", under=None, front=99, soft=.3))}


def legwear(kind="gaiters", color=None, side="both", wear=.35, under=None, rig_name=RIG, build=None, F=None, raw=False, **more):
    """gaiters, puttees, spats, leggings. under: the Boot they are worn over (else heel=2.5 cm is taken). kind: see LEGWEAR; every value of LEGDEF can be overridden"""
    fn, spec = LEGWEAR[kind]
    o = {**LEGDEF, **spec, **(dict(heel=under.heel, spring=under.spring) if under else {}), **more}
    b = Boot(height=o["height"], ease=o["ease"], sole=.2, heel=o["heel"], spring=o["spring"], soft=o["soft"], slouch=o["slouch"], fat=o["fat"], rig_name=rig_name, build=build, F=under.F if under else F)
    b.mat = stuff(o["stuff"], color or o["color"], wear, o["dirt"], .5)
    if under:
        b.wrap(*under.parts)
    fn(b, o)
    return b if raw else b.done(side)


def cull(p, cover, reach=3.0):
    """drops the faces of a part that lie hidden under another one"""
    on, N = Surface(cover), p.normals()
    q = on.ray(p.v + N * .02, N, reach)
    hid = np.linalg.norm(q - p.v - N * .02, axis=1) > 1e-6
    return p.keep(np.minimum.reduceat(hid[p.lv].astype(int), p.fs[:-1]) == 0)


def spurs(metal="steel", leather="leather #1c1511 grain=.25 scale=2", side="both", rig_name=RIG, build=None, F=None, height=30, ease=(.95, .95, 1.2), heel=2.6, **kw):
    """spurs for boots that were not made with shoe(..., spurs=): give the ease and heel of the boot below"""
    b = Boot(height=height, ease=ease, heel=heel, soft=.2, fat=.1, rig_name=rig_name, build=build, F=F)
    b.mat = leather
    b.parts = [b.base]
    b.spur(metal, leather=leather, **kw)
    b.parts = b.parts[1:]
    return b.done(side)

