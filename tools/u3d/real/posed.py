"""Clay pictures of a pose in seconds: the bare body as the bones move it, with fingers and weapon, and on request the finished clothes.
  python posed.py usa stand "0:2:200:4,0,92/-90:2:200:4,0,92" out.png [--size=330x560] [--clothes]
  body(who, pose) -> (points, quads), thing(who, pose) -> (points, triangles)
places like h:R or h:L in a view aim at a hand, s:R at a shoulder: "-30:10:34:h:R" """
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np
import craft, fit, geo, mh, persons, relief, stand

LOOK = os.path.join(mh.OUT, "look")


load, moves = stand.load, stand.moves


def body(who, pose="stand", level=1, V0=None):
    z = load(who)
    M = moves(z, pose)
    V = fit.pose(mh.shape(**persons.load()[stand.HEAD[who]]["shape"]) if V0 is None else V0, dict(l=fit.REST, r=fit.REST))
    P, f, ix = mh.part(V, "body")
    W = fit.weights(fingers=False)[ix].astype(float)
    H = np.c_[P, np.ones(len(P))]
    X = np.zeros_like(P)
    for s in "LR":
        F = fit.finger_weights(s)[ix]
        k = fit.BONES.index(s + "Hand")
        F = F * np.minimum(1, W[:, k] / np.maximum(F.sum(1), 1e-9))[:, None]
        W[:, k] -= F.sum(1)
        for j, n in enumerate(fit.finger_names(s)):
            X += F[:, j:j + 1] * (H @ M[n].T)[:, :3]
    for i, b in enumerate(fit.BONES):
        X += W[:, i:i + 1] * (H @ M[b].T)[:, :3]
    S = geo.Surface(f, len(P), level)
    return S.up(X), S.quads


def thing(who, pose="stand"):
    t, z = stand.things()[who], load(who)
    G = z[pose + "/thing"]
    return t["P"] @ G[:3, :3].T + G[:3, 3], t["T"]


def pictures(who, pose, views, out, size=(330, 560), clothes=False, cols=6):
    z = load(who)
    M = moves(z, pose)
    P, Q = body(who, pose, 2 if any("h:" in v for v in views.split("/")) else 1)
    parts = [(P, craft.tris(Q), geo.normals(P, Q), (1, .92, .85))]
    if clothes:
        d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", who + ".pkl"), "rb"))
        for p in d["pieces"]:
            if p.get("W") is None:
                continue
            q = relief.posed(type("P", (), dict(p))(), who)
            parts.append((q.P, np.concatenate([craft.tris(q.F4), q.F3]) if len(q.F3) else craft.tris(q.F4), q.N, (.78, .86, 1)))
    if pose + "/thing" in z:
        X, T = thing(who, pose)
        n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        X, T, n = X[T].reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.repeat(n, 3, 0)
        parts.append((X, T, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), (1, .72, .40)))
    k, A = 0, [[], [], [], []]
    for X, T, N, c in parts:
        A[0].append(X), A[1].append(T + k), A[2].append(N), A[3].append(np.repeat(np.array([c], float), len(T), 0))
        k += len(X)
    X, T, N, C = (np.concatenate(a) for a in A)
    S = []
    for v in views.split("/"):
        v = v.split(":")
        if v[3] in "hs" and len(v) > 4:
            c = (M[v[4] + "Hand"] @ np.append(fit.at(v[4] + "Hand") + fit.civ()[v[4] + "Hand"][:3, 0] * 7, 1))[:3] if v[3] == "h" else (M[v[4] + "Arm"] @ np.append(fit.at(v[4] + "Arm"), 1))[:3]
            v = v[:3] + [",".join("%.2f" % x for x in c)]
        S.append(relief.shot(X, T, N, ":".join(v), size, C))
    rows = [np.concatenate(S[i:i + cols] + [np.full_like(S[0], 40)] * (cols - len(S[i:i + cols]) if i else 0), 1) for i in range(0, len(S), cols)]
    from PIL import Image
    out = out if os.sep in out or "/" in out else os.path.join(LOOK, out)
    Image.fromarray(np.concatenate(rows)).save(out)
    return out


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict((x[2:].split("=") + [""])[:2] for x in sys.argv[1:] if x.startswith("--"))
    size = tuple(int(x) for x in o.get("size", "330x560").split("x"))
    print(pictures(a[0], a[1], a[2], a[3], size, "clothes" in o, int(o.get("cols", 6))))
