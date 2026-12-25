"""Clay pictures straight from the meshes in seconds, without Blender (rays cast by craft.dll), in the rest pose:
  python relief.py usa coat "-20:25:15:3,-9,149/20:25:15:3,9,149" out.png     pieces whose name begins with one of a,b,c; "all" = everything
  relief.shots([Piece, ...], views, file)                                     from a recipe"""
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np
import craft, mh
from PIL import Image


def shot(P, T, N, view, size=(420, 420), col=None):
    a, e, h, c = view.split(":")
    a, e, h = np.radians(float(a)), np.radians(float(e)), float(h)
    c = np.array([float(x) for x in c.split(",")])
    D = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    L = np.array([-np.sin(a), np.cos(a), 0])                     # to the right in the picture
    U = np.cross(D, L)
    w, k = size
    px = h / k
    x, y = np.meshgrid((np.arange(w) - w / 2 + .5) * px, (k / 2 - np.arange(k) - .5) * px)
    O = c + D * 60 + x[..., None] * L + y[..., None] * U
    t, b, d = craft.rays(P, T, O.reshape(-1, 3), np.broadcast_to(-D, (w * k, 3)))
    hit = t >= 0
    n = (N[T[np.maximum(t, 0)]] * np.nan_to_num(b)[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    q = lambda *v: (lambda s: s / np.linalg.norm(s))(D * v[0] + L * v[1] + U * v[2])
    s = .10 + .74 * np.clip(n @ q(.5, -.75, .55), 0, 1) + .20 * np.clip(n @ q(.6, .8, .1), 0, 1)
    s = np.where((n @ D < 0) & hit, s * .5 + .05, s)              # the inner side is dark
    C = np.ones((len(s), 3)) if col is None else col[np.maximum(t, 0)]
    img = np.where(hit[:, None], s[:, None] * C, .20)
    return np.clip(img.reshape(k, w, 3) ** .8 * 255, 0, 255).astype(np.uint8)


def shots(pieces, views, out, size=(420, 420), cols=4):
    P, T, N, C, k = [], [], [], [], 0
    tints = np.array([[1, 1, 1], [1, .82, .7], [.75, .88, 1], [.85, 1, .8], [1, .95, .65], [.9, .8, 1]])
    for i, p in enumerate(pieces):
        P.append(np.asarray(p.P, float)), N.append(np.asarray(p.N, float))
        t = np.concatenate([craft.tris(p.F4), p.F3]) if len(p.F3) else craft.tris(p.F4)
        T.append(t + k), C.append(np.repeat(tints[i % 6][None], len(t), 0))
        k += len(p.P)
    P, T, N, C = map(np.concatenate, (P, T, N, C))
    S = [shot(P, T, N, v, size, C) for v in views.split("/")]
    rows = [np.concatenate(S[i:i + cols] + [np.full_like(S[0], 40)] * (cols - len(S[i:i + cols]) if i else 0), 1) for i in range(0, len(S), cols)]
    Image.fromarray(np.concatenate(rows)).save(out)
    return out


def posed(p, who, pose=None):
    """a copy of a piece as the skeleton moves it (rigtest.POSES), with at most four bones per point like in the game"""
    import fit, geo, rigtest, tailor
    T = rigtest.moved(who, pose, tailor.BONES)
    W = fit.four(np.asarray(p.W, float))
    H, X = np.c_[p.P, np.ones(len(p.P))], np.zeros((len(p.P), 3))
    for i in np.nonzero(W.max(0) > 1e-4)[0]:
        X += W[:, i:i + 1] * (H @ T[i].T)[:, :3]
    F = np.concatenate([craft.tris(p.F4), p.F3]) if len(p.F3) else craft.tris(p.F4)
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, i], 3), len(X)) for i in range(3)], 1)
    return type("P", (), dict(name=p.name, P=X, N=N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12), F4=p.F4, F3=p.F3, W=p.W, A=getattr(p, "A", {}), mat=p.mat))()


def load(name, want="all"):
    d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", name + ".pkl"), "rb"))
    w = want.split(",")
    return [type("P", (), dict(q, F3=q["F3"], F4=q["F4"]))() for q in d["pieces"] if want == "all" or any(q["name"].startswith(x) for x in w)]


if __name__ == "__main__":
    pose = next((a[7:] for a in sys.argv if a.startswith("--pose=")), None)                 # --pose=step: as the skeleton moves it; --pose= : default pose
    sys.argv = [a for a in sys.argv if not a.startswith("--pose=")]
    L = load(sys.argv[1], sys.argv[2])
    if pose is not None:
        L = [posed(p, sys.argv[1], pose or None) for p in L if p.W is not None]
    print([(p.name, len(p.P)) for p in L][:30])
    out = sys.argv[4] if len(sys.argv) > 4 else "relief.png"
    out = out if os.sep in out or "/" in out else os.path.join(mh.OUT, "look", out)
    print(shots(L, sys.argv[3], out))
