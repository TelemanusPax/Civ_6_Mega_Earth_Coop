"""The human body as numbers. Base: the MakeHuman mesh hm08 with its shape controls (CC0), see body_pack.py.
All in centimetres in our frame: the person looks along +X, left is +Y, up is +Z, feet at z = 0.
  V = shape(age=28, muscle=.7, weight=.5, height=.5, race=dict(caucasian=1), female=0, **{"nose-hump-incr": .4, "l-eye-..": ..})
  B = base()   faces, uv, groups, joints;  joints(V) -> name: point"""
import functools, hashlib, os, pickle
import numpy as np
import body_pack

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "build", "u3d"))
CACHE = os.path.join(OUT, "cache", "real")
POSES = os.path.join(HERE, "poses")                             # solved poses belong to the recipes: the clothes are folded in them


def keep(name, make):
    """the result of make(), remembered on disk"""
    f = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(f):
        with open(f, "rb") as h:
            return pickle.load(h)
    r = make()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t = f + ".%d" % os.getpid()
    with open(t, "wb") as h:
        pickle.dump(r, h, protocol=4)
    os.replace(t, f)
    return r


def key(*a):
    """short name for any settings"""
    return hashlib.md5(repr(a).encode()).hexdigest()[:14]


def turn(P):
    """MakeHuman (x left, y up, z forward, decimetres) to our frame in cm"""
    P = np.asarray(P, float)
    return np.stack([P[..., 2], P[..., 0], P[..., 1]], -1) * 10


def _read():
    d = body_pack.data()
    return dict(v=turn(d["v"]), uv=d["uv"], f=np.array(d["f"], int), t=np.array(d["t"], int), g={k: np.array(x, int) for k, x in d["g"].items()})


def _targets():
    out = {}
    for n, (i, d) in body_pack.data()["targets"].items():
        k = n if n.startswith("macrodetails") else n.split("/")[-1]
        out[k.replace("macrodetails/", "macro/")] = (i, turn(d).astype(np.float32))
    return out


@functools.lru_cache(None)
def base():
    return keep("base", _read)


@functools.lru_cache(None)
def targets():
    return keep("targets", _targets)


def mix(x, stops):
    """weights of named stops for a value, linear between neighbours"""
    w = {}
    for (a, n), (b, m) in zip(stops[:-1], stops[1:]):
        if a <= x <= b:
            t = (x - a) / (b - a)
            w = {n: 1 - t, m: t}
            break
    else:
        w = {stops[0][1] if x < stops[0][0] else stops[-1][1]: 1.0}
    return {k: v for k, v in w.items() if v > 1e-6}


def shape(age=28, muscle=.7, weight=.5, height=.5, ideal=.7, race=None, female=0.0, vault=0.0, **more):
    """points of the whole mesh; age in years; the others 0..1 with .5 = average; vault: cm by which the skull is higher above the brow (the face stays); more: single controls by name (negative numbers use the opposite control)"""
    B, T = base(), targets()
    V = B["v"].copy()
    race = race or dict(caucasian=1.0)
    s = sum(race.values())
    A = mix(age, [(1, "baby"), (10, "child"), (25, "young"), (90, "old")])
    G = {k: v for k, v in dict(male=1 - female, female=female).items() if v > 0}
    M = mix(muscle, [(0, "minmuscle"), (.5, "averagemuscle"), (1, "maxmuscle")])
    W = mix(weight, [(0, "minweight"), (.5, "averageweight"), (1, "maxweight")])
    H = mix(height, [(0, "minheight"), (.5, ""), (1, "maxheight")])
    P = mix(ideal, [(0, "uncommonproportions"), (.5, ""), (1, "idealproportions")])
    miss = []

    def add(n, w):
        if n in T:
            i, d = T[n]
            V[i] += d * w
        else:
            miss.append(n)
    for a, x in A.items():
        for g, y in G.items():
            for r, z in race.items():
                add("macro/%s-%s-%s" % (r, g, a), x * y * z / s)
            for m, p in M.items():
                for w, q in W.items():
                    add("macro/universal-%s-%s-%s-%s" % (g, a, m, w), x * y * p * q)
                    for h, k in H.items():
                        if h:
                            add("macro/height/%s-%s-%s-%s-%s" % (g, a, m, w, h), x * y * p * q * k)
                    for h, k in P.items():
                        if h:
                            add("macro/proportions/%s-%s-%s-%s-%s" % (g, a, m, w, h), x * y * p * q * k)
    for n, w in more.items():
        n = n.replace("_", "-")
        if not w:
            continue
        for m in both(n, T):
            m, w1 = resolve(m, w, T)
            add(m, w1)
    V[:, 2] -= V[B["f"][B["g"]["body"]].ravel(), 2].min()
    if vault:
        z0, z1 = V[B["f"][B["g"]["helper-l-eye"]].ravel(), 2].mean() + 3.0, V[B["f"][B["g"]["body"]].ravel(), 2].max()
        V[:, 2] += vault * np.clip((V[:, 2] - z0) / (z1 - z0), 0, 1.3)
    if miss:
        print("NO SUCH CONTROL:", miss)
    return V


def both(n, T):
    """a control of one half of the body stands for both halves: ear-scale -> l-ear-scale, r-ear-scale"""
    k = [n] + [n + "-" + a for p in PAIRS for a in p]
    return [n] if any(x in T for x in k) else ["l-" + n, "r-" + n]


PAIRS = [("incr", "decr"), ("up", "down"), ("out", "in"), ("forward", "backward"), ("convex", "concave"), ("uncompress", "compress")]


def opposite(n):
    for a, b in PAIRS:
        if n.endswith("-" + a):
            return n[:-len(a)] + b
        if n.endswith("-" + b):
            return n[:-len(b)] + a
    return n


def resolve(n, w, T):
    """a control without ending takes both directions: nose-hump=.5 -> nose-hump-incr .5, nose-hump=-.5 -> nose-hump-decr .5"""
    if n in T:
        return (n, w) if w > 0 else (opposite(n), -w)
    for a, b in PAIRS:
        if n + "-" + a in T or n + "-" + b in T:
            return (n + "-" + a, w) if w > 0 else (n + "-" + b, -w)
    return n, w


def joints(V):
    """centres of the joint cubes"""
    B = base()
    return {k[6:]: V[np.unique(B["f"][i])].mean(0) for k, i in B["g"].items() if k.startswith("joint-")}


def part(V, group="body"):
    """points and faces of one group, with the numbers of its points in the whole mesh"""
    B = base()
    f = B["f"][B["g"][group]]
    i, r = np.unique(f, return_inverse=True)
    return V[i], r.reshape(f.shape), i
