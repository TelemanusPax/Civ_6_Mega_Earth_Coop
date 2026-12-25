"""Runs inside Blender: feet on the ground. In the game's animations a standing foot can hang a few cm above or below the floor (the game puts the feet on the terrain itself).
For pictures and clips the legs are bent so that a standing foot stands; lifted feet, the dead and the fallen stay as they are.
  Planted(f, pieces, floor)     f: Figure; from then on f.play(anim) does it"""
import numpy as np
from kit import firearm as fa

CM = 1 / 13.46


def step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def turned(M, old, new, at):
    """matrices M (n,4,4) turned the shortest way from direction old to new, moved to at"""
    o, n = fa._unit(old), fa._unit(new)
    c, k = (o * n).sum(1), np.cross(o, n)
    K = np.zeros((len(M), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    R = np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-3)[:, None, None]
    M = M.copy()
    M[:, :3, :3], M[:, :3, 3] = R @ M[:, :3, :3], at
    return M


class Planted:
    def __init__(s, f, bones, pieces, floor=-.75, say=True):
        """pieces: finished pieces as dictionaries (P, W); what lies near the floor in the rest pose is the sole"""
        s.f, s.floor, s.say = f, floor, say
        s.sole = {}
        for side, sg in (("L", 1), ("R", -1)):
            ix = [bones.index(side + b) for b in ("Foot", "Toe1") if side + b in bones]
            P, W = [], []
            for p in pieces:
                if p.get("W") is None or p["W"][:, [k for k, b in enumerate(bones) if "Foot" in b or "Toe" in b]].sum(1).mean() < .6:
                    continue                                    # no footwear
                k = (p["P"][:, 2] < floor + 1.6) & (p["P"][:, 1] * sg > 0) & (p["W"][:, ix].sum(1) > .5)
                P.append(p["P"][k][::5]), W.append(p["W"][k][::5][:, ix])
            P, W = np.concatenate(P), np.concatenate(W)
            W = W / W.sum(1, keepdims=True)
            q = np.c_[P * CM, np.ones(len(P))]
            s.sole[side] = [(np.einsum("ij,nj->ni", np.linalg.inv(np.asarray(f.bone(bones[i]), float)), q), bones[i]) for i in ix], W
        s.old = f.play
        f.play = s.play

    def low(s, m, side):
        """lowest point of a sole in every frame, cm above the floor"""
        L, W = s.sole[side]
        z = sum(np.einsum("nj,pj->np", m.W[m.ix(b)][:, 2], q) * W[:, i] for i, (q, b) in enumerate(L))
        return z.min(1) / CM - s.floor

    def play(s, name, start=0, title=None):
        act, n = s.old(name, start, title)
        m = fa.Moves(s.f, name)
        up = step(m.W[m.ix("Pelvis")][:, 2, 3] / CM, 32, 48)        # not for men who fall or lie
        h = {k: s.low(m, k) for k in "LR"}
        shift = {k: -np.where(h[k] < 0, h[k], h[k] * (1 - step(h[k], 3.5, 9))) * up for k in "LR"}
        if max(np.abs(shift[k]).max() for k in "LR") < .15:
            return act, n
        J = {k: [m.W[m.ix(k + b)].copy() for b in ("Leg", "Shin", "Foot")] for k in "LR"}
        drop = np.zeros(m.n)                                    # a straight leg cannot get longer: then the hips come down
        for k in "LR":
            H, K, A = [x[:, :3, 3] for x in J[k]]
            l = np.linalg.norm(K - H, axis=1) + np.linalg.norm(A - K, axis=1)
            T = A + np.array([0, 0, CM]) * shift[k][:, None]
            flat = ((T - H)[:, :2] ** 2).sum(1)
            most = np.sqrt(np.maximum((l * .996) ** 2 - flat, 1e-6))
            drop = np.maximum(drop, (H[:, 2] - T[:, 2]) - most)
        kern = np.hanning(7)[1:-1]
        drop = np.maximum(drop, np.convolve(np.pad(drop, 2, "edge"), kern / kern.sum(), "valid")) if m.n > 5 else drop
        P = m.W[m.ix("Pelvis")].copy()
        P[:, 2, 3] -= drop
        m.put("Pelvis", P)
        for k in "LR":
            U, S, F = J[k]
            H, K, A = U[:, :3, 3] - np.outer(drop, (0, 0, 1)), S[:, :3, 3], F[:, :3, 3]
            H0 = U[:, :3, 3]
            T = A + np.array([0, 0, CM]) * shift[k][:, None]
            a, b = np.linalg.norm(K - H0, axis=1), np.linalg.norm(A - K, axis=1)
            v = T - H
            d = np.linalg.norm(v, axis=1)
            u = v / d[:, None]
            d = np.clip(d, np.abs(a - b) + 1e-3, (a + b) * .9995)
            bend = K - H0
            bend = bend - (bend * u).sum(1, keepdims=True) * u
            bend = fa._unit(bend + .02 * U[:, :3, 0] * 0)
            x = (a * a - b * b + d * d) / (2 * d)
            e = H + u * x[:, None] + bend * np.sqrt(np.maximum(a * a - x * x, 0))[:, None]
            T = H + u * d[:, None]
            m.put(k + "Leg", turned(U, K - H0, e - H, H))
            m.put(k + "Shin", turned(S, A - K, T - e, e))
            G = F.copy()
            G[:, :3, 3] = T
            m.put(k + "Foot", G)
        m.bake(act)
        if s.say:
            print("  feet of %s: before %s, now %s cm above the floor, hips down %.1f" % (name, {k: (round(float(h[k].min()), 1), round(float(h[k][0]), 1)) for k in "LR"}, {k: (round(float(s.low(m, k).min()), 1), round(float(s.low(m, k)[0]), 1)) for k in "LR"}, drop.max() / CM))
        return act, n
