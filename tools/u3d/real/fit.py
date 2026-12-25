"""Bends a body from mh.shape into the rest pose of the game's skeleton and gives every point the game's bones. All in cm.
  V2 = pose(V)            the whole mesh (19158 points with the fitting shells for clothes) in the game's rest pose
  W = weights()           (points, bones) for the names BONES, the artists' weights of the body model brought to the game's bones
  head_move(V)            how far the head moved: faces and hair are built in place and shifted by this"""
import functools, json, os, pickle
import numpy as np
import body_pack, mh
from geo import unit

CM = 13.46                                                      # one unit of the game
RIG = "Human"                                                   # our own skeleton, see human.py: the bones of the game with the joints of a real body


@functools.lru_cache(None)
def civ(name=RIG):
    """bone -> 4x4 rest matrix with places in cm"""
    f = os.path.join(mh.OUT, "rigs", name + ".pkl")
    if name == "Human":
        import human
        if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(human.FILE):
            human.make()
    s = pickle.load(open(f, "rb"))["skeletons"][0]
    W = np.array(s["world"], float)
    W[:, :3, 3] *= CM
    return {n: W[i] for i, n in enumerate(s["names"])}


def at(b):
    return civ()[b][:3, 3]


@functools.lru_cache(None)
def _rig():
    r, w = (body_pack.data()[k] for k in ("rig", "weights"))
    names = [n for n in r if n in w]
    W = np.zeros((len(mh.base()["v"]), len(names)), np.float32)
    for j, n in enumerate(names):
        if len(w[n]):
            i, x = w[n].T
            W[i.astype(int), j] = x
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return r, names, W


def bones(V):
    """head and tail of every bone of the body model"""
    r, names, _ = _rig()
    J = mh.joints(V)

    def p(q):
        if q["strategy"] == "CUBE":
            return J[q["cube_name"].replace("joint-", "")]
        return V[q["vertex_indices"] if "vertex_indices" in q else [q["vertex_index"]]].mean(0)
    return {n: (p(b["head"]), p(b["tail"])) for n, b in r.items()}


def step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def turn(a, b):
    """smallest rotation that brings direction a to b"""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def about(ax, ang):
    ax = unit(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def along(d, s):
    """stretch by s in direction d"""
    d = unit(d)
    return np.eye(3) + (s - 1) * np.outer(d, d)


HAND = 1.06                                                     # our hand against the real one


SHOULDER = 139.8                                                # height of the shoulder joint before a body is bent to the skeleton: all men are brought to it, so that every pattern fits every man


def size(V):
    """brings a body to the height of the game's skeleton: the body is scaled from the soles up, the head keeps its own size and only moves with the neck. -> (points, scale, how far the head moved)"""
    V = np.array(V, float)
    B = bones(V)
    s = SHOULDER / B["upperarm01.L"][0][2]
    root = B["neck01"][0]
    off = root * (s - 1)
    k = step(V[:, 2], root[2] - 1, B["neck03"][0][2] + 5) * step(np.hypot(V[:, 0] - root[0], V[:, 1]), 19, 13)
    r, names, W = _rig()
    head = W[:, [_under(r, n, "head") for n in names]].sum(1)    # face and skull: whatever hangs on the head bone, however far it stands out in front
    lost = W.sum(1) < .5
    k = np.maximum(k, np.where(lost, V[:, 2] > B["head"][0][2] + 3, head))[:, None]
    return V * s * (1 - k) + (V + off) * k, s, off


def frame(x, z):
    """columns: along the hand, back of the hand, towards the forefinger"""
    x = unit(x)
    z = unit(z - x * (x @ z))
    return np.stack([x, np.cross(z, x), z], 1)


def pose(V, hands=None, arms=1.0, info=None):
    """hands: dict(l=..., r=...) finger bends in degrees, see fingers(); info: a dict that receives the bones (M: how each one moves, B: where it was)"""
    V, big, _ = size(V)
    r, names, W = _rig()
    B = bones(V)
    I = np.eye(3)
    up = lambda p: np.array([1.0 * step(p[2], 118, 158), 0, 1.4 * step(p[2], 96, 150)])                 # the trunk is a little longer
    M = {}                                                      # bone -> (matrix, from, to): p -> matrix (p - from) + to
    trunk = lambda n: M.__setitem__(n, None)                    # None: moves with the trunk
    for n in names:
        trunk(n)
    hm = up(np.array([0, 0, 162.0]))
    for n in names:
        b = n.split(".")[0]
        if b in ("head", "neck03", "neck02", "jaw", "eye") or r[n]["roll"] is None or _under(r, n, "head"):
            M[n] = (I, np.zeros(3), hm)
    # hands and fingers first with their own bends, then the arms
    for s, sg in (("L", 1), ("R", -1)):
        j = lambda n, e=0: B[n + "." + s][e]
        # shoulder girdle
        a0, a1 = j("clavicle"), j("upperarm01")
        A1 = at(s + "Arm")
        c0 = a0 + up(a0)
        R = turn(a1 - a0, A1 - c0) @ along(a1 - a0, np.linalg.norm(A1 - c0) / np.linalg.norm(a1 - a0))
        for n in ("clavicle", "shoulder01"):
            M[n + "." + s] = (R, a0, c0)
        # upper arm, forearm
        e0, w0 = j("lowerarm01"), j("wrist")
        E1, H = at(s + "Forearm"), civ()[s + "Hand"]
        W1 = H[:3, 3]
        R1 = turn(e0 - a1, E1 - A1)
        S1 = R1 @ along(e0 - a1, np.linalg.norm(E1 - A1) / np.linalg.norm(e0 - a1))
        for n in ("upperarm01", "upperarm02"):
            M[n + "." + s] = (S1, a1, A1)
        R2 = turn(R1 @ (w0 - e0), W1 - E1) @ R1
        k2 = along(w0 - e0, np.linalg.norm(W1 - E1) / np.linalg.norm(w0 - e0))
        F0 = frame(j("finger3-1") - w0, sg * (j("finger2-1") - j("finger5-1")))
        Rh = H[:3, :3] @ F0.T
        D = R2.T @ Rh                                           # what is left to turn: mostly a twist about the forearm
        ax = unit(w0 - e0)
        q = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
        tw = 2 * np.arctan2(float(q @ ax) / 2, 1 + np.trace(D)) if True else 0
        tw = twist(D, ax)
        M["lowerarm01." + s] = (R2 @ about(ax, tw * .30) @ k2, e0, E1)
        M["lowerarm02." + s] = (R2 @ about(ax, tw * .75) @ k2, e0, E1)
        for n in names:
            if n.endswith("." + s) and (n.startswith(("wrist", "metacarpal", "finger"))):
                M[n] = (Rh * HAND / big, w0, W1)
        if hands and hands.get(s.lower()):
            fingers(M, B, s, hands[s.lower()], sg)
        # legs
        h0, k0, f0 = j("upperleg01"), j("lowerleg01"), j("foot")
        H1 = at(s + "Leg")
        K1 = at(s + "Shin")
        d = unit(at(s + "Foot") - K1)
        A = K1 + d * ((f0[2] - K1[2]) / d[2])
        for n in ("upperleg01", "upperleg02"):
            M[n + "." + s] = (turn(k0 - h0, K1 - H1) @ along(k0 - h0, np.linalg.norm(K1 - H1) / np.linalg.norm(k0 - h0)), h0, H1)
        Rk = turn(f0 - k0, A - K1) @ along(f0 - k0, np.linalg.norm(A - K1) / np.linalg.norm(f0 - k0))
        for n in ("lowerleg01", "lowerleg02"):
            M[n + "." + s] = (Rk, k0, K1)
        t0 = j("toe3-1") - f0
        t1 = at(s + "Toe1") - at(s + "Foot")
        yaw = np.arctan2(t1[1], t1[0]) - np.arctan2(t0[1], t0[0])
        for n in names:
            if n.endswith("." + s) and n.startswith(("foot", "toe")):
                M[n] = (about((0, 0, 1), yaw), f0, A)
    if info is not None:
        info.update(M=M, B=B)
    P = V + np.stack([1.0 * step(V[:, 2], 118, 158), 0 * V[:, 2], 1.4 * step(V[:, 2], 96, 150)], 1)
    out = np.zeros_like(V)
    for k, n in enumerate(names):
        w = W[:, k:k + 1]
        i = np.nonzero(w[:, 0] > 0)[0]
        if M[n] is None:
            out[i] += w[i] * P[i]
        else:
            m, a, b = M[n]
            out[i] += w[i] * ((V[i] - a) @ m.T + b)
    # points without bones (joint cubes and the like) go with their nearest bone's movement: leave them with the trunk
    lost = W.sum(1) < .5
    out[lost] = P[lost]
    return out


def twist(D, ax):
    """angle of a rotation about an axis (swing-twist)"""
    w = np.sqrt(max(0.0, 1 + D[0, 0] + D[1, 1] + D[2, 2])) / 2
    if w < 1e-4:
        return np.pi
    v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (4 * w)
    return 2 * np.arctan2(float(v @ ax), w)


def _under(r, n, top):
    while n:
        if n == top:
            return True
        n = r[n].get("parent")
    return False


REST = dict(index=(22, 26, 14), middle=(28, 32, 18), ring=(34, 36, 20), little=(38, 36, 20), thumb=(14, 4, 10, 14))
HOOK = dict(index=(44, 62, 38), middle=(50, 70, 42), ring=(56, 74, 44), little=(60, 72, 42), thumb=(20, 8, 18, 26))      # free hand of an archer: the fingers that draw the string
GRIP = dict(index=(52, 74, 40), middle=(62, 78, 42), ring=(68, 78, 42), little=(72, 76, 40), thumb=(40, 8, 22, 34))
FIST = dict(index=(74, 98, 56), middle=(80, 100, 58), ring=(84, 100, 58), little=(86, 98, 56), thumb=(52, 22, 40, 46))
NUM = dict(index=2, middle=3, ring=4, little=5)


def fingers(M, B, s, bends, sg):
    """bends the fingers: three angles for every finger (knuckle, middle, last joint), four for the thumb: out in front of the palm, towards the fingers, middle joint, last joint"""
    S, w0, W1 = M["wrist." + s]
    j = lambda n: B[n + "." + s][0]
    across = unit(j("finger2-1") - j("finger5-1"))               # towards the forefinger
    X = unit(j("finger3-1") - w0)
    across = unit(across - X * (X @ across))
    back = np.cross(across, X) * sg                              # out of the back of the hand
    for f, k in NUM.items():
        b = ["finger%d-%d.%s" % (k, i, s) for i in (1, 2, 3)]
        x = unit(B[b[0]][1] - B[b[0]][0])
        ax = unit(np.cross(x, -back))                            # turning about it brings the finger to the palm
        T, a, to = S, w0, W1
        for n, g in zip(b, bends[f]):
            h = B[n][0]
            p = T @ (h - a) + to
            T = T @ about(ax, np.radians(g))
            a, to = h, p
            M[n] = (T, a, to)
    b = ["finger1-%d.%s" % (i, s) for i in (1, 2, 3)]
    x = unit(B[b[1]][1] - B[b[1]][0])
    T, a, to = S, w0, W1
    g = np.radians(bends["thumb"])
    root = about(X * sg, g[0]) @ about(back * sg, g[1])
    m = root.T @ (-across * .75 + X * .45 - back * .10)          # where the tip goes when the thumb bends: across the palm, however far the thumb stands out (it rolls on its way)
    m = unit(m - x * (x @ m))
    ax = np.cross(x, m)
    for i, n in enumerate(b):
        h = B[n][0]
        p = T @ (h - a) + to
        T = T @ (root if i == 0 else about(ax, g[i + 1]))
        a, to = h, p
        M[n] = (T, a, to)


BONES = ["Pelvis", "Spine1", "Ribcage", "Neck", "Head"] + [s + b for s in "LR" for b in ("Shoulder", "Arm", "ArmTwist01", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand", "Finger11", "Finger12", "Finger13", "Finger21", "Finger22", "Finger31", "Finger32", "Leg", "LegTwist01", "Shin", "Foot", "Toe1")]


def _to(n):
    b, s = (n.split(".") + [""])[:2]
    one = {"root": "Pelvis", "pelvis": "Pelvis", "spine05": "Pelvis", "spine04": "Spine1", "spine03": "Spine1", "spine02": "Ribcage", "spine01": "Ribcage", "breast": "Ribcage", "neck01": "Neck", "neck02": "Neck", "neck03": "Neck"}
    if b in one:
        return {one[b]: 1.0}
    side = {"clavicle": dict(Shoulder=1), "shoulder01": dict(Shoulder=1), "upperarm01": dict(Arm=1), "upperarm02": dict(ArmTwist01=1), "lowerarm01": dict(Forearm=.65, ForearmTwist01=.35), "lowerarm02": dict(ForearmTwist01=.3, ForearmTwist02=.7), "wrist": dict(Hand=1),
            "upperleg01": dict(Leg=1), "upperleg02": dict(LegTwist01=1), "lowerleg01": dict(Shin=1), "lowerleg02": dict(Shin=1), "foot": dict(Foot=1)}
    if b in side:
        return {s + k: v for k, v in side[b].items()}
    if b.startswith("metacarpal"):
        return {s + "Hand": 1.0}
    if b.startswith("finger"):
        f, k = int(b[6]), int(b[8])
        return {s + ("Finger1%d" % k if f == 1 else "Finger%d%d" % (2 if f == 2 else 3, 1 if k == 1 else 2)): 1.0}
    if b.startswith("toe"):
        return {s + "Toe1": 1.0}
    return {"Head": 1.0}


@functools.lru_cache(None)
def weights(fingers=True):
    """(points, BONES), at most four bones per point. fingers=False: the hands are one piece"""
    r, names, W = _rig()
    out = np.zeros((len(W), len(BONES)), np.float32)
    for k, n in enumerate(names):
        for b, x in _to(n).items():
            if not fingers and "Finger" in b:
                b = b[0] + "Hand"
            out[:, BONES.index(b)] += W[:, k] * x
    return four(out)


def four(W):
    """keeps the four strongest bones of every point"""
    W = np.where(W < 1e-3, 0, W)
    if W.shape[1] > 4:                                          # gradual, see kit/figure.four_bones
        t = -np.partition(-W, 4, axis=1)[:, 4:5]
        W = W * np.clip((W - t) / (.5 * t + 1e-4), 0, 1)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def head_move(V):
    """from the head as mh.shape makes it to the head of pose(V)"""
    return np.array([1.0, 0, 1.4]) + size(V)[2]


def with_cloth(P, W, covers, near=.6, far=6.0, most=.5, share=False):
    """weights of the body (its coarse points P): skin at the edge of a garment moves with it, some cm further on it is free again. Otherwise the neck would come through the neckband when the head bows"""
    import craft, face
    U, a = W.astype(float), np.zeros(len(P))
    for X, F, *V in covers or []:
        if V:
            t, w, r = craft.nearest(X, F, P, far)
            k = np.nonzero(t >= 0)[0]
            q = np.clip((far - r[k]) / (far - near), 0, 1)
            q = most * q * q * (3 - 2 * q)
            U[k] = U[k] * (1 - q[:, None]) + (V[0][F[t[k]]] * w[k][..., None]).sum(1) * q[:, None]
            a[k] = np.maximum(a[k], q)
    if a.any():                                                 # the nearest place jumps from one side of an opening to the other: even that out
        Q = face.head(1)[0].F
        E = np.concatenate([np.stack([Q[:, i], Q[:, (i + 1) % Q.shape[1]]], 1) for i in range(Q.shape[1])])
        n = np.bincount(E.ravel(), minlength=len(P))
        q = (.85 * (a > 0) * (n > 0))[:, None]
        use = np.nonzero(U.max(0) > 0)[0]
        Y = U[:, use]
        for _ in range(12):
            S = np.stack([np.bincount(E.ravel(), Y[E[:, ::-1]].reshape(-1, len(use))[:, i], len(P)) for i in range(len(use))], 1) / np.maximum(n, 1)[:, None]
            Y = Y + (S - Y) * q
        U[:, use] = Y
    U = U / np.maximum(U.sum(1, keepdims=True), 1e-9)
    return (U, a / most) if share else U


DIGITS = {1: "Thumb", 2: "Index", 3: "Middle", 4: "Ring", 5: "Little"}      # finger bones of our own: the game has two for the forefinger and two for the other three together


def finger_bones(V, hands):
    """every finger joint in the closed hand: {(side, name, joint): (from, to, back of the finger)} in cm"""
    q, out = {}, {}
    pose(V, hands, info=q)
    M, B = q["M"], q["B"]
    for s, sg in (("L", 1), ("R", -1)):
        j = lambda n: B[n + "." + s][0]
        across = unit(j("finger2-1") - j("finger5-1"))
        X = unit(j("finger3-1") - j("wrist"))
        back = np.cross(unit(across - X * (X @ across)), X) * sg
        for f, name in DIGITS.items():
            for k in (1, 2, 3):
                n = "finger%d-%d.%s" % (f, k, s)
                m, a, b = M[n]
                h, t = B[n]
                out[s, name, k] = m @ (h - a) + b, m @ (t - a) + b, unit(m @ back)
    return out


def finger_weights(s):
    """(points, 15): share of every finger joint of one hand, in the order of DIGITS"""
    r, names, W = _rig()
    return np.stack([W[:, names.index("finger%d-%d.%s" % (f, k, s))] for f in DIGITS for k in (1, 2, 3)], 1)


def finger_names(s):
    return [s + n + str(k) for n in DIGITS.values() for k in (1, 2, 3)]
