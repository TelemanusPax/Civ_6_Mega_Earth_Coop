"""Bare skin that shows beside the clothes: hands (and arms, feet, chest). The body mesh gives the anatomy; creases over the joints, knuckles, tendons, veins, nails and palms
are laid on by measurement from its own joints. Everything in cm.
  hand(man, "L", up=9)   -> Piece with the skin's attributes (rest, z1 .. z4), a stiff thing on the bones of forearm and hand"""
import functools
import numpy as np
import fit, geo, mh, paint, sew
from fit import BONES, step
from geo import unit

B = {b: k for k, b in enumerate(BONES)}
noise = paint.noise
dot = lambda x, w: np.exp(-(np.asarray(x) / w) ** 2)


@functools.lru_cache(None)
def _share():
    """how much of every point belongs to which finger (points, 6): 0 = palm and wrist"""
    r, names, W = fit._rig()
    out = {}
    for s in "LR":
        G = np.zeros((len(W), 6))
        for k, n in enumerate(names):
            if n.endswith("." + s):
                if n.startswith("finger"):
                    G[:, int(n[6])] += W[:, k]
                elif n.startswith(("metacarpal", "wrist", "lowerarm")):
                    G[:, 0] += W[:, k]
        out[s] = G
    return out


def frame(J, s):
    """hand of the unbent body: wrist, direction along it, back of the hand, towards the forefinger"""
    j = lambda n: J["%s-%s" % (s.lower(), n)]
    w = j("hand")
    x = unit(j("finger-3-1") - w)
    z = j("finger-2-1") - j("finger-5-1")
    z = unit(z - x * (x @ z))
    y = np.cross(z, x) * (1 if s == "L" else -1)
    return w, x, unit(y), z


def relief(R, N, G, J, s):
    """lines and bumps of a hand. R, N: places and normals on the unbent hand; G: share of the fingers -> height in cm, dict of masks"""
    w, x, y, z = frame(J, s)
    j = lambda f, k: J["%s-finger-%d-%d" % (s.lower(), f, k)]
    n = len(R)
    H, red, dark, crease, nail = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    wob = noise(R, .55, 81) * .06 + noise(R, .2, 82) * .02
    own = G.argmax(1)
    back = N @ y                                                 # 1 back of the hand .. -1 palm
    for f in range(1, 6):
        P = [j(f, k) for k in (1, 2, 3, 4)]
        a = [unit(P[k + 1] - P[k]) for k in range(3)]
        if f == 1:                                               # the thumb lies turned: its nail looks to the side
            side = unit(np.cross(a[1], y))
            d = unit(np.cross(side, a[1]) * .45 + z * .55 * 1.0)
            d = unit(d - a[2] * (a[2] @ d))
        else:
            d = y
        b = N @ unit(d)
        m = G[:, f]
        wide = .92 if f == 1 else [0, 0, .80, .84, .78, .68][f]
        for k, (at, ax, lines, deep) in enumerate(((P[1], a[0] + a[1], (-.46, -.27, -.09, .09, .27, .46), .030), (P[2], a[1] + a[2], (-.17, .0, .17), .022))):
            if f == 1 and k == 0:
                lines, deep = (-.3, -.1, .1, .3), .022
            ax = unit(ax)
            t = (R - at) @ ax + wob
            on = m * step(b, .15, .6) * step(np.abs(t), 1.0, .5)
            H += .055 * on * dot(t, .55)                          # loose skin over the joint
            for i, c in enumerate(lines):
                q = (R @ unit(np.cross(ax, d)))
                bow = .10 * np.sin((q - at @ unit(np.cross(ax, d))) * 2.2 + i) * (1 if c > 0 else -1)
                g = dot(t - c - bow, .036) * on * (.65 + .5 * noise(R, .35, 90 + i + 7 * f))
                H -= deep * g
                crease = np.maximum(crease, np.clip(g, 0, 1) * .75)
            red += .55 * on * dot(t, .55)
            on = m * step(-b, .0, .45)                            # folds on the inner side
            for c in ((-.09, .10) if k == 0 else (0.0,)):
                g = dot(t - c, .045) * on
                H -= .045 * g
                crease = np.maximum(crease, np.clip(g, 0, 1) * .8)
        if f > 1:                                                 # where the finger leaves the palm
            t = (R - (P[0] + .52 * (P[1] - P[0]))) @ a[0] + wob
            g = dot(t, .05) * m * step(-b, .0, .4)
            H -= .05 * g
            crease = np.maximum(crease, np.clip(g, 0, 1) * .8)
        red += .5 * m * step((R - P[2]) @ a[2], .9, 1.9)              # finger tips
        # nail: a plate on the back of the last joint
        tip = P[3]
        u = (R - tip) @ a[2]
        v = (R - tip) @ unit(np.cross(a[2], d))
        el = np.hypot((u + .62) / .72, v / (.62 * wide))
        nail = np.maximum(nail, m * step(b, .1, .45) * step(el, 1.06, .94))
        H += .030 * m * step(b, .0, .4) * dot(el - 1.12, .10) - .018 * m * step(b, .1, .45) * dot(el - 1.0, .045)
        # knuckle
        if f > 1:
            r = np.linalg.norm(R - (P[0] + y * .9), axis=1)
            H += .10 * dot(r, .75) * step(back, .2, .7) * (1 - .4 * m)
            red += .45 * dot(r, .85) * step(back, .1, .6)
            q0, q1 = w + x * 1.2 + (P[0] - w) @ z * z * .30, P[0]            # tendon
            e = q1 - q0
            t = np.clip((R - q0) @ e / (e @ e), 0, 1)
            r = np.abs((R - q0 - t[:, None] * e) @ z)
            H += .075 * dot(r, .20) * step(back, .35, .8) * step(t, .0, .25) * step(t, 1.0, .75) * (1 - m)
    palm = step(-back, -.05, .45) * step((R - w) @ x + .5 * noise(R, 1.5, 63), -.8, 2.2)
    # veins on the back of the hand and the wrist
    u = (R - w) @ x
    vn = noise(R * (1, 1, 1) + noise(R, 2.0, 60)[:, None] * .5, 1.9, 61)
    g = dot(vn, .10) * step(back, .3, .75) * step(u, -9, -3) * step(u, 8.0, 5.5) * (.5 + .5 * noise(R, 3.0, 62))
    H += .045 * np.clip(g, 0, 1)
    dark += .45 * np.clip(g, 0, 1)
    # lines of the palm
    c5, c2 = J["%s-finger-5-1" % s.lower()], J["%s-finger-2-1" % s.lower()]
    p = lambda U, Vv: w + x * U + z * Vv
    L = (c2 - w) @ x
    zz = (c2 - w) @ z
    zl = (c5 - w) @ z
    for line in ([(L * .82, zz * 1.1), (L * .80, zz * .55), (L * .62, zz * .2), (L * .35, zz * .02), (L * .12, zz * .0)], [(L * .80, zz * 1.1), (L * .72, zz * .3), (L * .60, zl * .4), (L * .50, zl * 1.0)], [(L * .98, zz * .45), (L * .88, zz * .1), (L * .80, zl * .5), (L * .77, zl * 1.1)]):
        Q = np.array([p(*q) for q in line])
        best = np.full(n, 9.0)
        for q0, q1 in zip(Q[:-1], Q[1:]):
            e = q1 - q0
            t = np.clip((R - q0) @ e / (e @ e), 0, 1)
            r = R - q0 - t[:, None] * e
            best = np.minimum(best, np.linalg.norm(r - (r @ y)[:, None] * y, axis=1))
        g = dot(best + wob * .5, .085) * palm * G[:, 0]
        H -= .04 * g
        crease = np.maximum(crease, np.clip(g, 0, 1) * .7)
    H += .006 * noise(R, .16, 77) + .010 * noise(R, .5, 78)
    red += .25 * palm + .15 * noise(R, 1.6, 79)
    return H * (1 - nail), dict(red=np.clip(red, 0, 1), dark=np.clip(dark, 0, 1), crease=np.clip(crease, 0, 1), palm=np.clip(palm, 0, 1), nail=np.clip(nail, 0, 1), back=np.clip(back, 0, 1))


def hand(man, side="L", up=9.0, level=3, skin=None, V=None, name="hand"):
    """hand with wrist and `up` cm of forearm. V: other points of the whole body, e.g. with fingers closed round a weapon"""
    V = man.V if V is None else V
    P, f, ix = mh.part(V, "body")
    R0 = man.V0[ix]
    J = mh.joints(man.V0)
    w, x, y, z = frame(J, side)
    G = _share()[side][ix]
    near = (G.sum(1) > .5) & ((R0 - w) @ x > -up)
    ff = f[near[f].all(1)]
    S = geo.Surface(ff, len(P), level)
    use = np.unique(S.quads)
    X, R, W = S.up(P)[use], S.up(R0)[use], np.maximum(S.up(fit.weights(fingers=False)[ix]), 0)[use]
    Q = np.searchsorted(use, S.quads)
    G = S.up(G)[use]
    N, M = geo.normals(X, Q), geo.normals(R, Q)
    H, k = relief(R, M, G, J, side)
    X = X + N * H[:, None]
    o = np.zeros(len(X))
    A = dict(rest=R, x0=X, z1=np.stack([k["red"], k["dark"], o], 1), z2=np.stack([o, .25 + 0 * o, .25 + 0 * o], 1), z3=np.stack([.75 * k["back"], o, o], 1), z4=np.stack([k["crease"], k["palm"], k["nail"]], 1))
    p = sew.Piece(X, Q, None, geo.normals(X, Q), A, W / np.maximum(W.sum(1, keepdims=True), 1e-9), ("skin", dict(skin or {})), name=name)
    F = np.maximum(S.up(fit.finger_weights(side)[ix]), 0)[use]   # the finger joints take their share from the bone of the hand
    h = p.W[:, B[side + "Hand"]]
    F *= np.minimum(1, h / np.maximum(F.sum(1), 1e-9))[:, None]
    p.W[:, B[side + "Hand"]] -= F.sum(1)
    p.more = (fit.finger_names(side), F)
    return p


def foot(man, side="L", up=19.0, level=2, skin=None, name="foot", shoe=None):
    """bare foot and ankle up to a height above the ground. shoe = dict(P, F: the last of a low shoe, line: numbers of gear.topline): below that line the foot stays inside the shoe"""
    P, f, ix = mh.part(man.V, "body")
    R0 = man.V0[ix]
    on = (P[:, 2] < up) & (P[:, 1] * (1 if side == "L" else -1) > 0)
    ff = f[on[f].all(1)]
    S = geo.Surface(ff, len(P), level)
    use = np.unique(S.quads)
    X, R, W = S.up(P)[use], S.up(R0)[use], np.maximum(S.up(fit.weights(fingers=False)[ix]), 0)[use]
    Q = np.searchsorted(use, S.quads)
    if shoe:
        import craft, gear
        h = gear.topline(X, shoe["x"], shoe["line"]) - X[:, 2]    # inside the shoe the foot goes with the shoe, not with the shin
        i, j = fit.BONES.index(side + "Shin"), fit.BONES.index(side + "Foot")
        q = W[:, i] * step(h, -2.5, .3)
        W = W.copy()
        W[:, i] -= q
        W[:, j] += q
        D = craft.Dist(shoe["P"], shoe["F"], h=.25, band=4.0)
        h = gear.topline(X, shoe["x"], shoe["line"]) - X[:, 2]
        for _ in range(3):
            d, g = D.both(X)
            X = X - g * (np.maximum(d + .22, 0) * step(h, -1.2, .1))[:, None]
        for _ in range(4):                                       # smooth over the place where the shoe presses
            n = np.bincount(Q.ravel(), minlength=len(X))
            c = X[Q].mean(1)
            m = np.stack([np.bincount(Q.ravel(), np.repeat(c[:, i], 4), len(X)) for i in range(3)], 1) / n[:, None]
            X = X + (m - X) * (.6 * step(np.abs(h), 2.0, .5))[:, None]
        on = np.nonzero((h[Q] < 2.2).any(1))[0]                  # deep in the shoe nobody sees it
        use = np.unique(Q[on])
        Q = np.searchsorted(use, Q[on])
        X, R, W = X[use], R[use], W[use]
    o = np.zeros(len(X))
    red = .35 * step(X[:, 2], 7, 2) + .25 * dot(X[:, 2] - 8.5, 2.5)
    A = dict(rest=R, x0=X, z1=np.stack([red, .1 + o, o], 1), z2=np.stack([o, .2 + o, .15 + o], 1), z3=np.stack([.5 + o, o, o], 1), z4=np.stack([o, o, o], 1))
    return sew.Piece(X, Q, None, geo.normals(X, Q), A, W / np.maximum(W.sum(1, keepdims=True), 1e-9), ("skin", dict(skin or {})), name=name)
