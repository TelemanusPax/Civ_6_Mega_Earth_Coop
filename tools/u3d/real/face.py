"""Faces by measurement. Landmarks are places on the surface (the same for every person); norms are measured averages of men in mm (Farkas' tables);
fit() finds the shape controls that give a face the wanted measures, so nobody has to guess what a face looks like."""
import functools
import numpy as np
import mh, geo

REF = dict(age=33, muscle=.62, race=dict(caucasian=.4, african=.3, asian=.3))     # the head on which everything is measured and painted
# landmarks seen from the front (y, z) or from the left side (x, z) of the reference head, in cm
FRONT = dict(en=(1.66, 161.56), ex=(4.27, 161.72), al=(1.80, 157.85), ch=(2.42, 154.62), ls=(0, 155.72), li=(0, 153.62), sto=(0, 154.75), sn=(0, 156.95), cph=(.55, 155.85), lid=(3.1, 162.08), low=(3.1, 161.32),
             zy=(6.75, 160.2), go=(5.35, 153.2), fold=(1.95, 158.5), n=(0, 161.75), prn=(0, 158.1), sl=(0, 153.2), pg=(0, 152.1), gn=(0, 151.0), g=(0, 163.6), tr=(0, 167.4), ft=(5.35, 164.6))
LEFT = dict(v=(5.0, 172.6), op=(-4.95, 163.5), sa=(4.35, 162.45), sba=(5.25, 157.15), pra=(5.55, 160.2), pa=(3.0, 160.5), t=(5.75, 159.9), eu=(2.6, 165.5))
# means of men: distances in mm. height (z), width (left to right), from the ear to the midline
NORM = dict(
    european=dict(v_n=112, tr_n=67, n_gn=124, n_sn=54.5, sn_gn=71.5, sn_sto=22.3, ls_sto=7.8, sto_li=9.2, zy=139, go=106, eu=151, en=33.3, ex=91, al=34.9, ch=54.5, sn_prn=19.5, t_n=125, t_sn=131, t_gn=152, ear=62.7, eye=10.8, depth=197),
    african=dict(v_n=112, tr_n=68, n_gn=124, n_sn=51.5, sn_gn=74.5, sn_sto=24.5, ls_sto=12.5, sto_li=12.5, zy=139, go=106, eu=149, en=36, ex=95, al=44.0, ch=55.5, sn_prn=17.0, t_n=123, t_sn=134, t_gn=153, ear=59.5, eye=10.8, depth=198),
    westasian=dict(v_n=112, tr_n=64, n_gn=123, n_sn=55.5, sn_gn=69, sn_sto=21.5, ls_sto=8.0, sto_li=9.6, zy=138, go=106, eu=151, en=32.5, ex=91, al=36.5, ch=53.0, sn_prn=20.5, t_n=125, t_sn=131, t_gn=150, ear=62.0, eye=11.0, depth=192),
    southasian=dict(v_n=110, tr_n=63, n_gn=119, n_sn=52.5, sn_gn=68, sn_sto=21.5, ls_sto=8.6, sto_li=10.2, zy=133, go=102, eu=146, en=32.5, ex=91, al=37.5, ch=52.0, sn_prn=19.0, t_n=122, t_sn=128, t_gn=147, ear=62.0, eye=11.0, depth=190),
    eastasian=dict(v_n=114, tr_n=68, n_gn=122, n_sn=53.5, sn_gn=70, sn_sto=23.0, ls_sto=8.8, sto_li=10.0, zy=144, go=111, eu=156, en=36.8, ex=91.5, al=39.0, ch=50.0, sn_prn=17.3, t_n=123, t_sn=129, t_gn=151, ear=62.0, eye=9.4, depth=187),
    american=dict(v_n=112, tr_n=63, n_gn=127, n_sn=56.5, sn_gn=72, sn_sto=23.5, ls_sto=7.6, sto_li=9.2, zy=149, go=113, eu=154, en=35.0, ex=94, al=39.5, ch=55.0, sn_prn=20.0, t_n=126, t_sn=133, t_gn=155, ear=66.0, eye=9.8, depth=190))
HEAD_Z = 133.0


@functools.lru_cache(None)
def ref():
    return mh.shape(**REF)


@functools.lru_cache(None)
def head(level=2):
    """surface of head, neck and upper shoulders"""
    B, V = mh.base(), ref()
    f = B["f"][B["g"]["body"]]
    k = V[f][..., 2].min(1) > HEAD_Z
    return geo.Surface(f[k], len(V), level), B["g"]["body"][k]


@functools.lru_cache(None)
def spots():
    """landmark -> (face of head(), a, b)"""
    def find():
        S, _ = head()
        X = S.up(ref())
        out = {}
        for view, T, box in (("front", FRONT, (-1, 9, 149, 170)), ("left", LEFT, (-6, 18, 150, 173.5))):
            R = geo.ortho(S, X, view, box, 40)
            for n, (u, w) in T.items():
                i, j = int((box[3] - w) * 40), int((u - box[0]) * 40)
                if R["face"][i, j] < 0:
                    raise ValueError("landmark %s is not on the head" % n)
                out[n] = (int(R["face"][i, j]), float(R["s"][i, j]), float(R["t"][i, j]))
        return out
    return mh.keep("spots_%s" % mh.key(REF, FRONT, LEFT, HEAD_Z), find)


def points(V):
    """landmark name -> place (cm) on a person"""
    S, _ = head()
    X = S.up(V)
    return {n: S.at(np.array([f]), np.array([a]), np.array([b]), X)[0] for n, (f, a, b) in spots().items()}


@functools.lru_cache(None)
def pulls():
    """every shape control -> how far it moves the landmarks (landmarks, 3)"""
    def make():
        S, _ = head()
        T = mh.targets()
        names = [n for n in T if not n.startswith("macro") and (T[n][0] < 13380).any() and not n.startswith(("breast", "l-hand", "r-hand", "l-foot", "r-foot", "l-upperleg", "r-upperleg", "genital"))]
        N = spots()
        f, a, b = [np.array(z) for z in zip(*N.values())]
        out = {}
        for c in np.array_split(names, max(1, len(names) // 40)):
            D = np.zeros((S.nv, len(c) * 3))
            for i, n in enumerate(c):
                D[T[n][0], 3 * i:3 * i + 3] = T[n][1]
            R = S.at(f, a, b, S.up(D)).reshape(len(f), len(c), 3)
            for i, n in enumerate(c):
                if np.abs(R[:, i]).max() > 1e-4:
                    out[n] = R[:, i].astype(np.float32)
        return out
    return mh.keep("pulls_%s" % mh.key(REF, FRONT, LEFT, HEAD_Z), make)


def measures(P):
    """the measures of NORM in mm (straight distances, as with callipers on the living)"""
    z = lambda a, b: P[a][2] - P[b][2]
    d = lambda a, b: np.linalg.norm(P[a] - P[b])
    m = dict(v_n=z("v", "n"), tr_n=d("tr", "n"), n_gn=d("n", "gn"), n_sn=d("n", "sn"), sn_gn=d("sn", "gn"), sn_sto=z("sn", "sto"), ls_sto=z("ls", "sto"), sto_li=z("sto", "li"),
             sn_prn=d("sn", "prn"), t_n=d("t", "n"), t_sn=d("t", "sn"), t_gn=d("t", "gn"), ear=d("sa", "sba"), eye=z("lid", "low"), depth=P["g"][0] - P["op"][0])
    m.update({k: 2 * P[k][1] for k in ("zy", "go", "eu", "en", "ex", "al", "ch")})
    return {k: 10 * v for k, v in m.items()}


CONTROLS = """head-scale-depth head-scale-horiz head-scale-vert head-back-scale-depth forehead-scale-vert forehead-temple forehead-trans eye-trans-out eye-trans-up eye-scale eye-height1 eye-height2 eye-height3
nose-scale-vert nose-scale-horiz nose-scale-depth nose-trans-up nose-width1 nose-width2 nose-width3 nose-flaring nose-base-up nose-point-up nose-volume mouth-scale-horiz mouth-scale-vert mouth-trans-up mouth-trans-forward
mouth-upperlip-height mouth-lowerlip-height mouth-upperlip-volume mouth-lowerlip-volume chin-height chin-width chin-jaw-drop ear-scale ear-scale-vert""".split()


def fit(want, person, controls=CONTROLS, fixed=(), stiff=.5, rounds=6, limit=.9, say=True):
    """person: dict for mh.shape. want: measures in mm. Returns the person with controls added that bring the face to the measures. fixed: controls that keep the value given in person"""
    person = dict(person)
    names = [c for c in controls if c not in fixed]
    keys, N, L = list(want), list(spots()), pulls()
    base = {c: float(person.get(c, 0)) for c in names}
    P0 = points(mh.shape(**{k: v for k, v in person.items() if k not in names}))
    P0 = np.stack([P0[n] for n in N])

    def pull(c, sign):
        out = np.zeros_like(P0)
        for m in mh.both(c, L):
            n, _ = mh.resolve(m, sign, L)
            out = out + L.get(n, 0)
        return out
    up, dn = np.stack([pull(c, 1) for c in names]), np.stack([pull(c, -1) for c in names])
    scale = np.array([max(1.0, .03 * want[k]) for k in keys])                         # a deviation of 3 % counts as one step
    goal = np.array([want[k] for k in keys])

    def f(w):
        P = P0 + np.einsum("i,ijk->jk", np.maximum(w, 0), up) + np.einsum("i,ijk->jk", np.maximum(-w, 0), dn)
        m = measures(dict(zip(N, P)))
        return np.array([m[k] for k in keys])
    w = np.array([base[c] for c in names])
    first = f(w * 0)
    I = np.eye(len(w))
    for r in range(rounds):
        y = f(w)
        J = np.stack([(f(w + .15 * I[i]) - f(w - .15 * I[i])) / .3 for i in range(len(w))], 1)
        A = np.concatenate([J / scale[:, None], stiff * I])
        b = np.concatenate([(goal - y + J @ w) / scale, stiff * np.array([base[c] for c in names])])
        free, x = np.ones(len(w), bool), w.copy()
        for _ in range(20):                                     # least squares with limits: what hits a limit stays there
            z = np.where(free, 0, x)
            z[free] = np.linalg.lstsq(A[:, free], b - A[:, ~free] @ z[~free], rcond=None)[0]
            bad = free & (np.abs(z) > limit)
            x = np.clip(z, -limit, limit)
            if not bad.any():
                break
            free &= ~bad
        w = .3 * w + .7 * x if r < rounds - 1 else x
    y = f(w)
    person.update({c: round(float(v), 3) for c, v in zip(names, w) if abs(v) > .004})
    if say:
        print("  ".join("%s %.0f>%.0f(%.0f)" % (k, a, b, c) for k, a, b, c in zip(keys, first, y, goal)))
        print("off by %.1f mm before, %.1f mm after" % (np.abs(first - goal).mean(), np.abs(y - goal).mean()))
    return person
