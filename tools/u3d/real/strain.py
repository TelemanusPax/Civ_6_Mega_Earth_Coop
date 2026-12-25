"""Moves every garment of a finished man through the game's animations and lists where cloth folds over itself or is pulled apart, in places of the unposed man (cm). Runs inside Blender (for the game's skeleton):
  blender -b --factory-startup -P strain.py -- qing [anim:percent,anim:percent ...]"""
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np
import fit, mh
from kit import figure, firearm as fa

CM = 1 / 13.46
POSES = dict(Musketman_ArmorA="Musketman_IdleA:0,Musketman_CombatIdlePoseA:0,Musketman_Shoot:40,Musketman_ShootAndReload:55,Musketman_RunStopA:10,Musketman_RunStopA:40,Conquistador_RunFwdA:30,Conquistador_BraceA:50",
             Archer_Armor_02="Archer_StandingIdleA:0,Archer_CombatIdleA:0,Archer_FireArrowStraightA:20,Archer_FireArrowStraightA:45,Archer_BraceA:50,Archer_DuckAndStepBackA:45,UnitMedium_RunCombat_BowAndArrowA:30")


def posed(P, W, T):
    """points moved by the bones; at most four per point, as in the game"""
    W = figure.four_bones(W / np.maximum(W.sum(1, keepdims=True), 1e-9))
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    H, out = np.c_[P * CM, np.ones(len(P))], np.zeros((len(P), 3))
    for i in np.nonzero(W.max(0) > 1e-4)[0]:
        out += W[:, i:i + 1] * (H @ T[i].T)[:, :3]
    return out / CM


def places(X, size=4.0, least=1, top=5):
    """gathers points to places: [(how many, middle)]"""
    out = []
    while len(X):
        c = np.median(X[np.linalg.norm(X - X[0], axis=1) < size], axis=0)
        near = np.linalg.norm(X - c, axis=1) < size * 1.2
        if not near.any():
            near[0] = True
        out.append((int(near.sum()), c))
        X = X[~near]
    return sorted([o for o in out if o[0] >= least], key=lambda o: -o[0])[:top]


def folded(Z, F, E, dg, rounds=8):
    """faces that look the other way than their surroundings (some mm wide)"""
    fn = np.cross(Z[F[:, 2]] - Z[F[:, 0]], Z[F[:, 3]] - Z[F[:, 1]])
    fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12
    V = np.stack([np.bincount(F.ravel(), np.repeat(fn[:, i], 4), len(Z)) for i in range(3)], 1)
    for _ in range(rounds):
        V = np.stack([np.bincount(E.ravel(), V[E[:, ::-1], i].ravel(), len(Z)) for i in range(3)], 1) / dg
    V /= np.linalg.norm(V, axis=1)[:, None] + 1e-12
    return (fn * V[F].mean(1)).sum(1) < 0


def check(who, poses=None, pull=5.0, least=25):
    d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", who + ".pkl"), "rb"))
    rig = d.get("rig", "Musketman_ArmorA")
    f = figure.Figure(who, rig)
    B = d["bones"]
    rest = [np.linalg.inv(np.asarray(f.bone(b), float)) for b in B]
    pieces = []
    for p in d["pieces"]:
        if p.get("W") is None or len(p["P"]) < 3000 or not len(p["F4"]) or p["name"] in ("lock", "plait", "fringe"):
            continue
        P, F = p["P"].astype(float), p["F4"]
        F = F[p["A"]["rim"][F].max(1) < .5] if "rim" in p["A"] else F                              # the rolled edges turn over by nature
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
        dg = np.maximum(np.bincount(E.ravel(), minlength=len(P)), 1)[:, None]
        pieces.append((p, P, F, E, dg, np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), folded(P, F, E, dg)))
    ok = True
    for q in (poses or POSES[rig]).split(","):
        n, _, t = q.partition(":")
        m = fa.Moves(f, n)
        k = min(int(m.n * float(t or 0) / 100), m.n - 1)
        T = [m.W[m.ix(b)][k] @ r for b, r in zip(B, rest)]
        for p, P, F, E, dg, a, was in pieces:
            Y = posed(P, p["W"].astype(float), T)
            r = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) / np.maximum(a, 1e-6)
            for name, X in (("folds over", P[F[folded(Y, F, E, dg) & ~was]].mean(1)), ("pulled apart", P[E[(r > pull) & (a > .5 * np.median(a))][:, 0]])):
                L = places(X, least=least) if len(X) else []
                if L:
                    ok = False
                    print("STRAIN %s | %s | %s %s: %s" % (who, q, p["name"], name, "; ".join("%d at (%.0f, %.0f, %.0f)" % (i, *c) for i, c in L)))
    print("STRAIN", who, "nothing found" if ok else "done")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    check(a[0], *a[1:2])
