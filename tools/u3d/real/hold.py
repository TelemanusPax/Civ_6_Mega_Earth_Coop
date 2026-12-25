"""Runs inside Blender: puts a gun into the stiff real hands of a figure and keeps it there in every animation of the game. Both hands are closed round the gun by grasp.py;
the arms follow with their elbows, the gun points along the line between both fists as in the game's own animation.
  g = Held(f, V0, gun)       f: Figure (skeleton), V0: unbent body, gun: Part of kit/firearm.py; g.hands -> finger bends for fit.pose
  f.play(anim) then moves gun and hands together"""
import re
import numpy as np
import fit, grasp, mh
from kit import firearm as fa

CM = 1 / 13.46


def dots(p, step=.35):
    """points all over a Part, in cm, close enough together for slices"""
    v = p.v / CM
    out = [v]
    a = p.lv
    s, e = p.fs[:-1], p.fs[1:]
    n = np.repeat(np.arange(len(s)), e - s)
    nx = np.where(np.arange(len(a)) + 1 == e[n], s[n], np.arange(len(a)) + 1)
    A, B = v[a], v[a[nx]]
    l = np.linalg.norm(B - A, axis=1)
    k = l > step
    for i in np.nonzero(k)[0]:
        m = int(l[i] / step)
        t = (np.arange(1, m + 1) / (m + 1))[:, None]
        out.append(A[i] * (1 - t) + B[i] * t)
    return np.concatenate(out)


class Held:
    def __init__(s, f, V0, gun, core=None, right="wrist", left="fore", point="WeaponPrimary", say=True):
        """core: the gun without sling and bayonet, round which the hands close"""
        s.f, s.gun = f, gun
        m = {k: np.asarray(v, float) for k, v in gun.marks.items()}
        s.two = "left" in m
        s.bone, off = f.point(point)
        s.off = np.linalg.inv(f.bone(s.bone)) @ off
        s.lo, s.hi = m.get("fore0", m.get("left", np.array([3, 0, 0.0]))), m.get("fore1", m.get("left", np.array([4, 0, 0.0])))
        P = dots(core if core is not None else gun)
        s.T, s.hands = {}, {}
        # right hand round the wrist of the stock
        turn, _ = fa.grip_pose(right)
        near = lambda c, w, lo, hi: P[(P[:, 0] > c - w) & (P[:, 0] < c + w) & (P[:, 2] > lo) & (P[:, 2] < hi) & (np.abs(P[:, 1]) < 3.6)]
        D = grasp.handle(near(0, 11, -4.5, 5.0), 0, -11, 11)
        g = s.close(V0, "R", D, turn.T, (0, *D.mid(0.0)), say)
        s.T["R"], s.hands["r"] = g["T"], g["bends"]
        if s.two:
            turn, _ = fa.grip_pose(left)
            c = float((s.lo[0] + s.hi[0]) / 2 / CM)
            q = near(c, 12, -7, 5)
            D = grasp.handle(q, 0, c - 11, c + 11)
            g = s.close(V0, "L", D, turn.T, (c, *D.mid(c)), say)
            s.T["L"], s.hands["l"] = g["T"], g["bends"]
            s.c = c * CM
        for k in s.T:
            s.T[k][:3, 3] *= CM
        rest = f.bone("RHand") @ s.T["R"]                       # the gun in the rest pose: in the right hand
        s.part = fa.Part.copy(gun).xf(rest)
        s.place = np.linalg.inv(f.bone(s.bone) @ s.off) @ rest
        s.old = f.play
        f.play = s.play

    def close(s, V0, side, D, R, at, say):
        """closes a hand, remembered on disk"""
        import hashlib
        src = open(grasp.__file__, encoding="utf8").read() + open(fit.__file__, encoding="utf8").read()
        k = hashlib.md5(np.round(V0[::7], 3).tobytes() + np.round(D.V, 3).tobytes() + np.round(R, 4).tobytes() + repr((side, [round(float(x), 3) for x in at])).encode() + src.encode()).hexdigest()[:16]
        return mh.keep("grasp_" + k, lambda: grasp.grasp(grasp.Hand(V0, side), D, R, at=at, say=say))

    def play(s, name, start=0, title=None):
        act, n = s.old(name, start, title)
        m = fa.Moves(s.f, name)
        s.follow(m)
        m.bake(act)
        return act, n

    def follow(s, m):
        lo, hi = s.lo, s.hi
        M = m.W[m.ix(s.bone)] @ s.off
        R, L, r, l = fa._holds(m, M, s.two)
        r, l = fa._smooth(r), fa._smooth(l)
        cr, cl = m.fist("R"), m.fist("L")
        A = M.copy()
        A[:, :3, 3] += (cr - M[:, :3, 3]) * r[:, None]
        both = r * l
        if both.max() > .01:
            v = cl - cr
            d = np.linalg.norm(v, axis=1)
            x = np.clip(d, lo[0], hi[0])
            z = np.interp(x, (lo[0], max(hi[0], lo[0] + 1e-3)), (lo[2], hi[2]))
            X, up = fa._unit(v), M[:, :3, 2]
            Y = fa._unit(np.cross(up, X))
            Z = np.cross(X, Y)
            t = np.arctan2(z, np.maximum(d, x))
            B = A.copy()
            B[:, :3, 0], B[:, :3, 1], B[:, :3, 2] = X * np.cos(t)[:, None] - Z * np.sin(t)[:, None], Y, Z * np.cos(t)[:, None] + X * np.sin(t)[:, None]
            B[:, :3, 3] = cr
            A = fa._blend(A, B, both)
        # the right hand lies on the gun as it was closed round it, then the gun is fixed to the hand
        m.reach("R", A @ np.linalg.inv(s.T["R"]), r)
        A = fa._blend(A, m.W[m.ix("RHand")] @ s.T["R"], r)
        if s.two:
            q = np.einsum("nij,nj->ni", np.linalg.inv(A)[:, :3, :3], cl - A[:, :3, 3])
            x = np.clip(q[:, 0], lo[0], hi[0])
            G = A.copy()
            G[:, :3, 3] += A[:, :3, 0] * (x - s.c)[:, None]
            m.reach("L", G @ np.linalg.inv(s.T["L"]), l)
        m.put(s.bone, A @ np.linalg.inv(s.off @ s.place))


class OneHand:
    """bow, spear, sword ... in one hand. grip: how the hand lies on it (a name of firearm.GRIPS), axis: 0 for handles along X, 2 for bows; the thing goes with the hand in every animation"""

    def __init__(s, f, V0, part, side="R", grip="spear", axis=0, reach=9.0, core=None, say=True):
        turn, _ = fa.grip_pose(grip)
        P = dots(core if core is not None else part)
        o = [i for i in range(3) if i != axis]
        near = P[(np.abs(P[:, axis]) < reach) & (np.abs(P[:, o]).max(1) < 4.0)]
        D = grasp.handle(near, axis, -reach, reach)
        at = np.zeros(3)
        at[o] = D.mid(0.0)
        g = Held.close(s, V0, side, D, turn.T, at, say)
        T = np.array(g["T"], float)
        T[:3, 3] *= CM
        s.hands = {side.lower(): g["bends"]}
        s.bone = side + "Hand"
        s.part = fa.Part.copy(part).xf(f.bone(s.bone) @ T).skin(s.bone)
