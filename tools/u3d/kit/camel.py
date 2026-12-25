"""Camels with one or two humps, standing or couched, and everything they carry. Own frame: +X to the head, +Y to the left side, +Z up, ground at 0, 1 unit = 13.46 cm; the game's rig faces the same way.
Straps, cloths, bags, rolls, tassels and the materials of the tack are those of horse.py."""
from .horse import *

RIG = "Trader_CamelA"


# ================================================================ skeleton
def game_pose(anim, frame=0):
    """world matrices of the game's bones in one frame of an animation"""
    import civrig, gr2
    sk = rig(RIG)["skeletons"][0]
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    L, t = np.array(sk["local"]), np.array([frame / 30.0])
    for tr in a["TrackGroups"][0]["TransformTracks"]:
        if tr["Name"] in sk["names"]:
            i, d = sk["names"].index(tr["Name"]), a["TimeStep"]
            q = np.asarray(gr2.sample(civrig.fix(tr["OrientationCurve"], d), t, 4, (0, 0, 0, 1), quat=True))[0]
            x, y, z, w = q / np.linalg.norm(q)
            L[i, :3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            L[i, :3, 3] = np.asarray(gr2.sample(civrig.fix(tr["PositionCurve"], d), t, 3, (0, 0, 0)))[0]
    W = np.zeros_like(L)
    for i, p in enumerate(sk["parent"]):
        W[i] = L[i] if p < 0 else W[p] @ L[i]
    return W


# joints of the standing camel. The game's camel has short legs and a long back; these are the real proportions of an animal of 188 cm at the withers
STAND = dict(pelvis=(-2.9, 0, 11.7), bone_spine1=(-.8, 0, 11.5), bone_spine2=(.9, 0, 11.5), bone_spine3=(3.9, 0, 11.3), bone_hump1=(.1, 0, 14.2),
             bone_scapula_B=(-3.3, 1.7, 12.0), hip_B=(-4.0, 1.15, 10.6), knee_B=(-2.9, 1.3, 7.75), ankle_B=(-4.25, 1.05, 4.95), ball_B=(-4.05, .92, 1.15), toe_B=(-3.5, .92, .4),
             bone_scapula_F=(3.7, 1.4, 12.3), hip_F=(5.0, 1.25, 9.9), knee_F=(3.9, 1.3, 8.15), ankle_F=(4.15, 1.1, 4.55), ball_F=(4.15, .9, 1.15), toe_F=(4.65, .92, .45),
             neck1=(5.0, 0, 11.1), neck2=(6.6, 0, 10.75), neck3=(8.0, 0, 11.1), neck4=(9.2, 0, 12.2), neck5=(10.0, 0, 13.35), neck6=(10.65, 0, 14.5), head=(11.15, 0, 15.5),
             bone_tail1=(-5.75, 0, 11.3), bone_tail2=(-6.25, 0, 10.2), bone_tail3=(-6.5, 0, 9.1), bone_tail4=(-6.6, 0, 8.0))
LOW = 7.0                                                       # couched: the trunk keeps its place, the ground rises to here
KNEEL = dict(STAND, hip_F=(5.0, 1.25, 9.9), knee_F=(3.6, 1.5, 8.5), ankle_F=(6.85, 1.38, 7.46), ball_F=(3.5, 1.66, 7.30), toe_F=(2.7, 1.68, 7.35),
             hip_B=(-4.0, 1.15, 10.6), knee_B=(-1.9, 1.95, 8.6), ankle_B=(-4.75, 1.6, 7.48), ball_B=(-1.15, 1.86, 7.36), toe_B=(-.5, 1.9, 7.3))


# ================================================================ the body
PLAIN = dict(humps=1, hump=1, barrel=1, chest=1, neck=1, bone=1, head=1, muzzle=1, wool=.25, fat=0, size=1)
BREEDS = dict(dromedary={}, riding=dict(barrel=.92, chest=.95, bone=.93, neck=.92, hump=.86, wool=.12), pack=dict(barrel=1.07, chest=1.05, bone=1.08, neck=1.06, wool=.4, fat=.4),
              bactrian=dict(humps=2, barrel=1.1, chest=1.08, bone=1.12, neck=1.12, head=1.02, wool=1, fat=.7, size=.95))


def seg(s, a, b, rows, k=.3):
    """piece of a limb from joint a to joint b. rows: (place 0-1, behind, in front, outside, inside) in units"""
    a, b, R = np.asarray(a, float), np.asarray(b, float), np.array(rows, float)
    d = (b - a) * (1, 0, 1)
    L = np.linalg.norm(d)
    d /= L
    s.prof(np.c_[R[:, 0] * L, R[:, 1:5], a[1] + (b[1] - a[1]) * R[:, 0]], "t lo hi w wi yc", o=a * (1, 0, 1), a=d, u=(-d[2], 0, d[0]), k=k)


def foot(s, o, toe=(1, 0, 0), up=(0, 0, 1), drop=.90, k=1.0):
    """broad cushion with two toes; o: fetlock joint"""
    s.at(o, np.stack([toe, np.cross(up, toe), up], 1), k)
    s.cap((-.02, 0, 0), (.42, 0, -drop * .70), .36, .42, k=.25)
    s.ell((.42, 0, -drop - .02), (.95, .77, .34), k=.22)
    s.ell((.40, 0, -drop + .18), (.62, .56, .36), k=.3)
    for y in (1, -1):
        s.ell((1.02, .34 * y, -drop + .03), (.52, .36, .33), k=.12, R=rot("z", 10 * y))
    s.cut("cap", (1.8, 0, -drop + .12), (1.05, 0, -drop + .34), .10, .04, k=.16)
    s.at()


def trunk(s, o, kneel=False):
    R = np.array([(-6.0, 10.2, 11.0, .05, .5, 2, 2), (-5.75, 9.6, 11.6, .62, .5, 2, 2), (-5.2, 9.35, 12.15, 1.08, .5, 2, 2), (-4.4, 9.2, 12.65, 1.4, .52, 2, 2), (-3.5, 9.1, 12.95, 1.6, .55, 2, 2), (-2.6, 8.8, 13.1, 1.85, .55, 2, 2),
                  (-1.6, 8.3, 13.25, 2.2, .52, 1.95, 2), (-.6, 7.92, 13.35, 2.45, .5, 1.9, 2.05), (.4, 7.62, 13.4, 2.5, .48, 1.85, 2.1), (1.4, 7.42, 13.4, 2.36, .47, 1.8, 2.1), (2.4, 7.38, 13.2, 2.05, .46, 1.7, 2.1), (3.3, 7.5, 12.85, 1.72, .46, 1.7, 2.1),
                  (4.1, 7.85, 12.42, 1.45, .46, 1.8, 2), (4.8, 8.4, 11.95, 1.18, .46, 1.9, 2), (5.3, 9.0, 11.2, .8, .5, 2, 2), (5.6, 9.7, 10.5, .05, .5, 2, 2)])
    t, b = R[:, 0], bell(R[:, 0], 0, 3.0)
    R[:, 3] *= 1 + (o["barrel"] - 1) * b + (o["chest"] - 1) * bell(t, 3.8, 1.8)
    R[:, 1] -= (o["barrel"] - 1) * 2.0 * b + o["fat"] * .25 * bell(t, -2.4, 1.9)
    if kneel:
        g = sstep(t, -5.0, -3.2) * sstep(t, 4.6, 3.0)
        R[:, 1] = R[:, 1] * (1 - g) + g * np.minimum(R[:, 1], 7.16 + .28 * sstep(t, -1.0, -3.6))
        R[:, 3] *= 1 + .07 * g
        R[:, 6] += .5 * g
    s.prof(R, "t lo hi w mid nt nb", k=.2)
    # ---- humps
    h = o["hump"]

    def hump(x0, top, l, w, lean=0.0, k=.9):
        u = np.array([-1.0, -.78, -.52, -.25, 0, .25, .5, .76, 1.0])
        z = np.array([.0, .20, .55, .87, 1.0, .95, .70, .30, .0])
        g = np.array([.15, .62, .90, 1.0, 1.0, .96, .84, .55, .12])
        s.prof(np.c_[x0 + u * l, np.full(9, 12.0), 12.7 + z * top * h, w * g, np.full(9, .30), np.interp(z, [0, 1], [2, 1.72]), np.full(9, 2.0)], "t lo hi w mid nt nb", k=k)
    if o["humps"] == 1:
        hump(.0, 3.05, 3.1, 1.42)
    else:
        hump(2.45, 2.55, 1.75, 1.30, k=.7)
        hump(-1.75, 2.65, 1.95, 1.38, k=.7)
        s.cut("ell", (.35, 0, 14.75), (.85, 2.4, 1.0), k=.7)
    # ---- breast pad, belly
    s.ell((2.55, 0, 7.45), (.95, .52, .36), k=.3)
    s.ell((4.9, 0, 9.2), (.62, .5, 1.1), k=.6, R=rot("y", 18))


def neckline(o):
    """middle of the neck and its half height"""
    P = np.array([(3.5, 0, 11.35), (5.0, 0, 10.85), (6.4, 0, 10.62), (7.6, 0, 10.88), (8.7, 0, 11.68), (9.6, 0, 12.8), (10.3, 0, 13.95), (10.85, 0, 14.95), (11.25, 0, 15.6)])
    r = np.array([1.9, 1.72, 1.45, 1.22, 1.08, .98, .91, .86, .80]) * (1 + (o["neck"] - 1) * np.array([.4, .7, 1, 1, 1, 1, 1, .8, .5]))
    return P, r


def neck(s, o):
    P, r = neckline(o)
    s.line(path(P, 17), np.interp(np.linspace(0, 1, 17), np.linspace(0, 1, 9), r), k=.55, flat=((0, 1, 0), .62))
    s.cap((3.7, .75, 11.2), (6.6, .52, 10.45), .7, .42, k=.6)                                           # muscle from the shoulder
    s.cap((5.2, 0, 9.8), (8.0, 0, 10.35), .5, .34, k=.6)                                                 # lower edge with the windpipe
    s.cap((8.0, 0, 10.35), (10.9, 0, 14.6), .34, .30, k=.5)
    s.cap((7.4, .34, 11.35), (10.4, .34, 14.7), .30, .26, k=.45)
    s.cut("cap", (6.9, .84, 10.6), (9.9, .66, 13.3), .05, .04, k=.5)


HEAD_O = np.array([11.30, 0, 16.0])                             # poll; the head is drawn in centimetres: x down the face, y left, z out of the forehead
HEAD_B = rot("y", 24)
EYE = np.array([17.2, 7.0, -5.0])
EN = unit([.16, .94, .26])
EF = np.array([.97, -.1, -.10])
EF = unit(EF - EN * (EF @ EN))
EU = np.cross(EF, EN) * (1 if np.cross(EF, EN)[2] > 0 else -1)


def headspace(p, k=1.0):
    """centimetres of the head frame -> own frame"""
    return HEAD_O + CM * k * (np.asarray(p, float) @ HEAD_B.T)


def headlocal(P, k=1.0):
    return (P - HEAD_O) @ HEAD_B / CM / k


def facing(s, pts, sink=0.0):
    """moves places of the head frame sideways onto the skin made so far (their y is only a start value); sink: cm under it"""
    P = np.array(pts, float)
    y = np.full(len(P), 11.0)
    for _ in range(40):
        y = np.maximum(y - .8 * s(s._p(np.c_[P[:, 0], y, P[:, 2]])) / s.S, 0)
    return np.c_[P[:, 0], np.where(P[:, 1] > 0, np.maximum(y - sink, 0), 0), P[:, 2]]


def skull(s, o):
    s.at(HEAD_O, HEAD_B, CM * o["head"])
    m = o["muzzle"]
    s.prof([(-6.5, -11, -5, 1.0, .5, 2, 2), (-4.5, -14.5, -2.4, 4.6, .55, 2, 2), (0, -17.5, .1, 6.4, .6, 2.1, 2), (6, -19, 1.7, 7.1, .62, 2.2, 2), (11.5, -18.6, 2.2, 7.4, .62, 2.3, 2), (16.5, -17.4, 1.5, 7.1, .6, 2.3, 2), (21.5, -16.4, -.2, 6.1, .57, 2.2, 2),
            (26.5, -15.6, -1.9, 5.1, .53, 2.2, 2), (31.5, -15.0, -2.9, 4.5 * m, .5, 2.2, 2), (36.5, -14.4, -3.3, 4.2 * m, .5, 2.1, 2), (41, -13.8, -4.2, 4.1 * m, .5, 2, 2), (44.5, -13.2, -6.0, 3.5 * m, .5, 2, 2), (47.0, -12.4, -8.8, 1.5, .5, 2, 2)], "t lo hi w mid nt nb", k=1)
    # ---- jaw and cheek
    s.ell((10.5, 4.0, -17.0), (8.0, 2.4, 6.6), k=2.0)
    s.ell((12.8, 5.4, -13.4), (7.2, 2.2, 7.4), k=1.6)
    s.cap((13, 3.7, -21.0), (38, 2.4, -16.2), 2.6, 1.8, k=2.2)
    s.cut("cap", (3, 0, -26), (31, 0, -21.8), 2.2, 1.5, k=2.0)
    s.cut("ell", (28.0, 6.6, -9.0), (7.0, 1.5, 2.6), k=3.0)                                             # hollow of the cheek
    # ---- orbits stand out like roofs
    s.line([(11.0, 6.3, -2.0), (14.4, 7.6, -1.2), (18.2, 7.7, -1.5), (21.6, 6.2, -3.4)], [.9, 1.35, 1.3, .8], k=1.8)
    s.cap((20.0, 6.7, -9.0), (30, 4.6, -10.6), 1.0, .6, k=2.2)
    s.cap((14.0, 7.0, -8.6), (5.5, 6.0, -8.8), 1.0, 1.0, k=2.0)
    s.cut("ell", (7.6, 6.6, -2.6), (2.6, 1.3, 1.6), k=2.4)
    s.cut("cap", (19.5, 0, 2.3), (27, 0, -.4), .5, .5, k=2.6)                                         # dip below the forehead
    # ---- muzzle: long divided upper lip over a slack lower lip
    s.at(HEAD_O, HEAD_B @ np.diag([1, m, 1]), CM * o["head"])
    s.ell((38.6, 0, -8.6), (7.4, 4.35, 5.0), k=2.0)
    s.ell((41.8, 2.1, -11.8), (4.9, 2.4, 3.9), k=1.0, R=rot("y", 24))
    s.ell((38.2, 0, -16.4), (4.9, 2.9, 1.5), k=.7)
    s.ell((34.2, 0, -17.0), (4.6, 2.5, 1.9), k=1.6)
    s.cut("line", facing(s, [(32.8, 4, -14.6), (34.8, 4, -14.7), (37.8, 4, -15.1), (41.5, 3, -15.7), (44.2, 2, -16.0), (45.6, 0, -16.0)], .0), [.26, .28, .30, .28, .26, .24], k=.3)
    s.cut("cap", (47.9, 0, -9.0), (46.6, 0, -16.0), .15, .38, k=.7)                                       # cleft
    n = facing(s, [(36.6, 4, -5.2), (38.9, 4, -5.7), (41.1, 4, -7.0), (42.3, 3, -8.9)], .1)
    s.cut("line", n, [.16, .62, .78, .3], k=.35)                                                          # nostril: a slit
    s.line(n + [(-.9, -.15, -1.3), (-.7, -.1, -1.4), (-.6, -.1, -1.4), (-.6, -.1, -1.2)], [.35, .7, .75, .4], k=.6)
    s.line(n + [(.5, -.5, 1.2), (.9, -.5, 1.2), (1.1, -.5, .9), (1.0, -.5, .4)], [.4, .75, .75, .4], k=.7)
    s.at(HEAD_O, HEAD_B, CM * o["head"])
    # ---- eye under a heavy lid
    s.ell(EYE, (3.7, 3.05, 3.3), k=1.2)
    s.cut("line", [EYE + EF * -3.6 + EU * 1.2 + EN * 1.4, EYE + EU * 3.1 + EN * 1.6, EYE + EF * 3.2 + EU * 1.0 + EN * 1.0], [.06, .18, .06], k=.6)

    def slit(P):
        q = P - EYE
        f, u, n = q @ EF / 2.75, q @ EU, q @ EN
        t = np.clip(1 - f * f, 0, 1)
        d = np.maximum(np.maximum(u - 1.35 * t ** .62 - .05, -1.3 * t ** .8 - u), (np.abs(f) - 1) * 2)
        return np.maximum(d, .6 - n)
    O, B, k = s.O, s.B, s.S
    s.add(lambda P: slit((P - O) @ B / k) * k, k=.12 * CM, mode="cut", box=(s._p(EYE) - 3.9 * k, s._p(EYE) + 3.9 * k))
    s.at()


def limbs(s, o, J, kneel=False):
    b = o["bone"]
    f = lambda rows: [(t, *(x * (1 + (b - 1) * (.5 if i < 0 else 1)) for x in r)) for i, (t, *r) in enumerate(rows)]
    # ---- fore leg
    seg(s, J["knee_F"], J["ankle_F"], f([(-.16, -.35, .55, .5, .4), (0, -.72, .74, .62, .5), (.14, -.66, .74, .60, .5), (.35, -.50, .60, .49, .42), (.62, -.39, .46, .39, .37), (.86, -.36, .42, .37, .36), (.97, -.42, .50, .44, .42), (1.05, -.40, .50, .44, .42), (1.12, -.2, .3, .25, .25)]))
    seg(s, J["ankle_F"], J["ball_F"], f([(-.05, -.34, .44, .40, .39), (.03, -.44, .46, .43, .41), (.12, -.40, .34, .35, .34), (.25, -.32, .27, .27, .26), (.5, -.28, .26, .245, .24), (.78, -.29, .28, .26, .255), (.92, -.38, .34, .35, .34), (1.0, -.42, .36, .38, .37), (1.07, -.3, .28, .3, .3)]), k=.22)
    # ---- hind leg
    seg(s, J["hip_B"], J["knee_B"], f([(-.28, -.5, .6, .4, .4), (-.1, -1.05, 1.0, .72, .7), (.12, -1.22, 1.15, .80, .8), (.38, -1.12, 1.05, .78, .7), (.65, -.92, .88, .68, .58), (.86, -.76, .72, .58, .5), (1.0, -.62, .60, .52, .46), (1.12, -.3, .36, .3, .3)]), k=.5)
    seg(s, J["knee_B"], J["ankle_B"], f([(-.12, -.35, .30, .35, .3), (0, -.68, .52, .52, .46), (.18, -.70, .50, .52, .46), (.4, -.54, .42, .43, .38), (.65, -.40, .34, .34, .31), (.86, -.36, .32, .31, .30), (1.0, -.42, .36, .36, .34), (1.1, -.25, .25, .25, .25)]), k=.35)
    seg(s, J["ankle_B"], J["ball_B"], f([(-.10, -.32, .20, .28, .28), (-.02, -.52, .34, .38, .36), (.08, -.48, .36, .37, .35), (.2, -.36, .30, .29, .28), (.45, -.28, .26, .24, .235), (.78, -.28, .27, .25, .245), (.92, -.36, .33, .33, .32), (1.0, -.40, .35, .36, .35), (1.07, -.3, .27, .28, .28)]), k=.22)
    a, d = np.array(J["ankle_B"]), unit(np.array(J["knee_B"]) - J["ankle_B"])
    e = np.array([d[2], 0, -d[0]]) * (1 if not kneel else 1)
    s.cap(a - e * -.02 + d * .06 - np.array([d[2], 0, -d[0]]) * .40, a + d * .75 - np.array([d[2], 0, -d[0]]) * .44, .19 * b, .13 * b, k=.2)      # heel bone and sinew
    if kneel:
        foot(s, J["ball_F"], (-1, 0, 0), (0, 0, -1), .22, b * .98)
        foot(s, J["ball_B"], (1, 0, 0), (0, 0, 1), .16, b * .92)
    else:
        foot(s, J["ball_F"], k=b)
        foot(s, J["ball_B"], k=b * .93)
        s.add(lambda P: P[:, 2] - .02, k=.05, mode="cut", box=(np.array([-6.0, 0, -2]), np.array([7.0, 3, .03])))


def muscles(s, o, J, kneel=False):
    H, E = np.array(J["hip_F"]), np.array(J["knee_F"])
    s.cap((3.45, .95, 12.05), H + (-.25, .02, .1), .52, .62, k=.8)                                        # shoulder blade
    s.cap((2.7, 1.25, 11.9), H + (-.8, .1, -.3), .5, .6, k=.7)
    s.cut("cap", (3.05, 1.72, 12.2), (4.3, 1.86, 10.1), .04, .04, k=.6)
    s.ell(H + (.08, .02, -.05), (.52, .5, .62), k=.5)
    s.cap(H + (-.35, .1, -.3), E + (.1, .02, .25), .72, .62, k=.5)                                        # upper arm
    s.ell((E + H) / 2 + (-.62, .16, .05), (.62, .5, 1.05), k=.5, R=rot("y", 26))                         # triceps
    s.ball(E + (-.42, .06, .02), .34, k=.3)                                                              # elbow
    # ---- hips: the bones stand out under a short, steep croup
    s.ell((-3.25, 1.45, 12.0), (.5, .28, .42), k=.6, R=rot("y", 20))
    s.ell((-4.6, .85, 11.55), (1.0, .72, .8), k=.6, R=rot("y", 28))
    s.line([(-5.55, .62, 11.3), (-5.55, .72, 10.4), np.array(J["hip_B"]) * .55 + np.array(J["knee_B"]) * .45 + (-.95, .0, .1)], [.42, .55, .5], k=.5)
    s.cut("ell", (-2.5, 2.05, 11.0), (.9, .3, .8), k=.9)                                                # hollow of the flank
    if not kneel:
        s.cap((-2.7, 1.45, 9.7), (-2.35, 1.35, 8.6), .32, .22, k=.6)
    s.cut("cap", (-6.6, 0, 10.8), (-5.8, 0, 8.6), .16, .3, k=.5)


def flesh(o=None, kneel=False):
    o = {**PLAIN, **(o or {})}
    s, J = Flesh(), KNEEL if kneel else STAND
    trunk(s, o, kneel)
    limbs(s, o, J, kneel)
    muscles(s, o, J, kneel)
    neck(s, o)
    s.line([(-5.55, 0, 11.45), (-5.95, 0, 11.05), (-6.25, 0, 10.3), (-6.42, 0, 9.4)], [.40, .27, .19, .13], k=.3)       # root of the tail
    skull(s, o)
    return s


# ================================================================ skin weights
def weights_of(P, J, o, kneel=False):
    """bone weights of points of the resting camel, before smoothing"""
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    j = {k: np.array(v, float) for k, v in J.items()}

    def cross(a, b, c, r0, r1):
        """0 before the joint b of the line a-b-c, 1 behind it"""
        d = unit(unit((j[b] - j[a]) * (1, 0, 1)) + unit((j[c] - j[b]) * (1, 0, 1)))
        return sstep((np.stack([x, 0 * x, z], 1) - j[b] * (1, 0, 1)) @ d, r0, r1)
    pel, sp3 = 1 - sstep(x, -3.6, -1.4), sstep(x, .9, 3.6)
    mid = np.maximum(1 - pel - sp3, 0)
    s2 = sstep(x, -1.4, .6)
    W = dict(pelvis=pel, bone_spine1=mid * (1 - s2), bone_spine2=mid * s2, bone_spine3=sp3)
    hu = sstep(z, 13.6, 15.2) * bell(x, .0, 2.2) * .45
    # ---- neck: along its line
    N = ["bone_spine3", "neck1", "neck2", "neck3", "neck4", "neck5", "neck6", "head"]
    A, _ = neckline(o)
    A = path(A, 80)
    d = ((P[:, None, [0, 2]] - A[None, :, [0, 2]]) ** 2).sum(2)
    a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
    at = a[d.argmin(1)]
    jt = [a[((A - j[n]) ** 2).sum(1).argmin()] for n in N[1:]]
    front = sstep(x + (z - 11) * .15, 3.9, 5.4) * sstep(z - (x - 5) * -.9, 9.0, 10.0)
    st = [sstep(at, t - .75, t + .75) for t in jt]
    h = headlocal(P)
    hd = sstep(h[:, 0] - np.interp(-h[:, 2], [0, 14, 22, 30], [0, 1, 5, 14]), -7, 2.5) * (z > 13)
    st[-1] = np.where(x > 9.5, hd, 0)
    nk = {}
    up = np.ones(len(P))
    for i, n in enumerate(N):
        nk[n] = up * (1 - st[i]) if i < len(st) else up
        if i < len(st):
            up = up * st[i]
    for k in list(W):
        W[k] = W[k] * (1 - front)
    for k, v in nk.items():
        W[k] = W.get(k, 0) + v * front
    for k in ("bone_spine1", "bone_spine2", "pelvis", "bone_spine3"):
        W[k] = W[k] * (1 - hu)
    W["bone_hump1"] = hu
    if not kneel:
        low = sstep(z, 9.0, 7.9)
        F = np.maximum(low * sstep(y, .55, 1.0) * sstep(x, 2.5, 3.3), sstep(z, 7.2, 6.8))
        F = np.maximum(F, np.exp(-(((x - 4.3) * .85 + (z - 9.9) * .30) / 1.35) ** 2 - (((z - 9.9) * .8 - (x - 4.3) * .3) / 2.1) ** 2 * 1.2) * sstep(y, .5, 1.3) * .85) * (x > 0)
        H = np.maximum(sstep(z, 11.9, 9.6) * sstep(x - np.interp(z, [7.7, 8.6, 9.7, 11.5], [-1.75, -1.75, -2.2, -2.6]), .15, -.95) * sstep(y, .05, .6), sstep(z, 8.6, 7.8)) * (x <= 0)
        sc = cross("bone_scapula_F", "hip_F", "knee_F", -1.0, .6)
        el, ca = cross("hip_F", "knee_F", "ankle_F", -.8, .7), cross("knee_F", "ankle_F", "ball_F", -.42, .38)
        fe, to = cross("ankle_F", "ball_F", "toe_F", -.28, .22), sstep(z, .72, .45)
        kn, ho = cross("hip_B", "knee_B", "ankle_B", -.9, .7), cross("knee_B", "ankle_B", "ball_B", -.42, .38)
        hf, ht = cross("ankle_B", "ball_B", "toe_B", -.28, .22), sstep(z, .70, .43)
        rest = np.maximum(1 - F - H, 0)
        W = {k: v * rest for k, v in W.items()}
        for sg, c in ((1, "L"), (-1, "R")):
            m = P[:, 1] * sg >= 0
            a, b = F * m, H * m
            W["bone_scapula_F" + c], W["hip_F" + c], W["knee_F" + c] = a * (1 - sc) * (1 - el), a * sc * (1 - el), a * el * (1 - ca)
            W["ankle_F" + c], W["ball_F" + c], W["toe_F" + c] = a * el * ca * (1 - fe), a * el * ca * fe * (1 - to), a * el * ca * fe * to
            W["hip_B" + c], W["knee_B" + c], W["ankle_B" + c] = b * (1 - kn), b * kn * (1 - ho), b * kn * ho * (1 - hf)
            W["ball_B" + c], W["toe_B" + c] = b * kn * ho * hf * (1 - ht), b * kn * ho * hf * ht
    t = sstep(x, -5.75, -6.05) * sstep(z, 8.0, 9.0) * (y < .6)
    W = {k: v * (1 - t) for k, v in W.items()}
    u = [sstep(z, j["bone_tail%d" % i][2] + .4, j["bone_tail%d" % i][2] - .4) for i in (2, 3, 4)]
    W["bone_tail1"], W["bone_tail2"], W["bone_tail3"], W["bone_tail4"] = t * (1 - u[0]), t * u[0] * (1 - u[1]), t * u[1] * (1 - u[2]), t * u[2]
    return W


SRC = hashlib.md5("".join(inspect.getsource(x) for x in (Flesh, nets, seg, foot, trunk, neckline, neck, skull, limbs, muscles, flesh, weights_of, smooth_weights)).encode() + repr((STAND, KNEEL, EYE, HEAD_O, HEAD_B)).encode()).hexdigest()


def body_part(o, h, kneel):
    def make():
        s = flesh(o, kneel)
        L = [lens_ball(headspace(EYE + EN * 2), .55, .5), lens_ball(headspace((42, 0, -11)), .42, .95), lens_end((9.6, 0, 12.9), (.55, 0, .83), .4, 2.3, .45, (11.9, 0, 15.4))]
        if not kneel:
            L += [lens_low(6.5, 4.2, .75), lens_leg([(4.6, .92, .3), (4.2, .92, 1.2), (4.15, 1.0, 2.5), (4.15, 1.1, 4.5), (4.05, 1.2, 6)], .38, 1.2, 6.2, 5.0), lens_leg([(-3.6, .92, .3), (-4.0, .92, 1.2), (-4.15, 1.0, 3), (-4.25, 1.05, 4.9), (-3.7, 1.15, 6.2)], .38, 1.2, 6.4, 5.2)]
        p = s.skin(h, L)
        w = smooth_weights(p, weights_of(p.v, KNEEL if kneel else STAND, o, kneel), 26, keep=np.where((p.v[:, 2] < 5.8) & (not kneel), .6, 0))
        q = Field.of(s)
        return dict(v=p.v, lv=p.lv, fs=p.fs, w={k: x.astype(np.float32) for k, x in w.items() if x.max() > .003}, field=(q.D, q.lo, q.h))
    d = cached("camel %s %s %s %s" % (SRC, sorted(o.items()), h, kneel), make)
    p = Part(d["v"], lv=d["lv"], fs=d["fs"], mat="coat")
    p.w = {k: x.astype(float) for k, x in d["w"].items()}
    return Field(*d["field"]), p


# ================================================================ coat
COATS = dict(fawn=dict(base="#9b7c57", belly="#c0a784", dark="#6b5138"), sand=dict(base="#bf9f73", belly="#d9c4a0", dark="#97784f"), white=dict(base="#cdbd9f", belly="#ddd2bb", dark="#b09c7b"),
             red=dict(base="#8a5a35", belly="#b08558", dark="#623b22"), brown=dict(base="#6d4c31", belly="#8f6c4a", dark="#46301f"), dark=dict(base="#47331f", belly="#66503a", dark="#2a1d13"), black=dict(base="#2a211a", belly="#43372c", dark="#171210"))


def coat_mat(name, o):
    """dull, woolly coat; fields: shade (belly +, back -), wool (long curly hair), bare (skin and pads), legs"""
    n = mat.Net(name)
    c = lambda k, d=None: mat.rgb(o.get(k, d))
    A = lambda k: n.attr(k, "Fac")
    M = n.math
    base, belly, dark, skin = c("base"), c("belly"), c("dark"), c("skin", "#5b4a3c")
    big, mid, fine = n.noise(.5, 4, .55), n.noise(2.2, 5, .62), n.noise(9, 4, .7)
    col = n.mix(n.ramp(big, .3, .7), mat.shade(base, .84), mat.shade(base, 1.14))
    sh, wo = A("shade"), A("wool")
    col = n.mix(M("MULTIPLY", M("MAXIMUM", sh, 0), .75), col, belly)
    col = n.mix(M("MULTIPLY", M("ADD", wo, M("MULTIPLY", M("SUBTRACT", mid, .5), .9)), .85, clamp=True), col, dark)
    # curls: warped noise, long along the fall of the hair
    w = n.put("ShaderNodeVectorMath", {"operation": "SCALE"}, Vector=n.put("ShaderNodeTexNoise", None, 1, Vector=n.rest(), Scale=1.6, Detail=3), Scale=.8)
    v = n.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=n.rest((1.6, 1.6, .75)), i1=w)
    cu, tu = n.noise(3.6, 4, .62, vec=v), n.noise(1.35, 3, .6, vec=v)                                    # curls and the tufts they make
    st = n.noise(1.0, 3, .65, vec=n.rest((15, 15, 3.6), 11))
    wl = n.ramp(M("ADD", wo, M("MULTIPLY", M("SUBTRACT", tu, .5), .5)), .12, .5)
    hair = n.mix(wl, st, cu)
    col = n.mix(M("MULTIPLY", n.ramp(tu, .50, .72), M("ADD", .16, M("MULTIPLY", wl, .30))), col, mat.shade(dark, .8))
    col = n.mix(M("MULTIPLY", n.ramp(hair, .52, .72), .55), col, mat.shade(dark, .6))
    col = n.mix(M("MULTIPLY", n.ramp(hair, .48, .26), .42), col, mat.shade(belly, 1.10))
    bare = n.ramp(M("ADD", A("bare"), M("MULTIPLY", M("SUBTRACT", fine, .5), .45)), .25, .8)
    col = n.mix(M("MULTIPLY", bare, .85), col, skin)
    col = n.mix(M("MULTIPLY", n.ramp(A("cav"), .04, .5), .5), col, mat.shade(base, .25))
    col = mat.grime(n, col, o.get("dirt", .35), tone=o.get("mud", "#8a7454"))
    nm = n.bump(n.noise(1, 3, .7, vec=n.rest((34, 34, 9))), .35, .02)
    nm = n.bump(M("MULTIPLY", hair, M("ADD", .35, M("MULTIPLY", wl, .9))), .9, .11, nm)
    nm = n.bump(M("MULTIPLY", tu, M("ADD", M("MULTIPLY", wl, .8), .12)), .7, .30, nm)
    return n.finish(col, M("ADD", .80, M("MULTIPLY", bare, -.12)), 0, nm, Specular_IOR_Level=.2, Sheen_Weight=.35, Sheen_Roughness=.5, Sheen_Tint=mat.toward(belly, (.85, .8, .72), .4))


def wool_mat(name, o):
    """locks of wool: the colours of the coat under them, darker at the root"""
    n = mat.Net(name)
    base, dark, belly = (mat.rgb(o[k]) for k in ("base", "dark", "belly"))
    st, lo = n.noise(1.0, 4, .65, vec=n.uv((.5, 30))), n.noise(1.0, 2, .5, vec=n.uv((.2, 5)))
    col = n.mix(n.ramp(st, .3, .7), mat.toward(dark, base, .25), mat.toward(base, dark, .2))
    col = n.mix(n.math("MULTIPLY", n.ramp(lo, .45, .75), .5), col, mat.toward(base, belly, .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .3), .5), col, mat.shade(dark, .4))
    return n.finish(col, .85, 0, n.bump(st, .5, .03), Specular_IOR_Level=.15, Sheen_Weight=.3, Sheen_Tint=belly)


def paint_coat(p, J, o, kneel=False):
    P, N = p.v, p.normals()
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    h = headlocal(P, o["head"])
    on = (x > 10.6) & (h[:, 0] > 4)
    ed = np.linalg.norm(np.c_[h[:, 0], np.abs(h[:, 1]), h[:, 2]] - EYE, axis=1)
    lips = sstep(h[:, 0], 38, 46) * .75 + np.exp(-((h[:, 2] + 16.2) / 1.4) ** 2) * sstep(h[:, 0], 33, 37)
    nose = np.exp(-(((h[:, 0] - 42) / 3.4) ** 2 + ((h[:, 2] + 6.4) / 2.4) ** 2)) * .8
    b = on * np.clip(lips + nose + sstep(ed, 4.1, 3.1), 0, 1)
    pad = lambda c, r: np.clip(1.35 - np.linalg.norm((np.c_[x, y, z] - np.array(c)) / np.array(r), axis=1), 0, 1)
    b = np.maximum(b, pad((2.55, 0, 7.15), (1.0, .6, .42)))
    f, e = np.array(J["ankle_F"], float), np.array(J["knee_B"], float)
    b = np.maximum(b, pad(f + ((.42, 0, 0) if not kneel else (.3, 0, -.35)), (.32, .42, .62)))
    b = np.maximum(b, pad(np.array(J["knee_F"]) + (-.55, .1, -.15), (.3, .4, .42)))
    b = np.maximum(b, pad(e + (.52, .1, 0), (.24, .4, .5)))
    if not kneel:
        b = np.maximum(b, sstep(z, .42, .18) * .9)
    p.at["bare"] = np.clip(b, 0, 1)
    p.at["shade"] = np.clip(sstep(-N[:, 2], -.2, .75) * sstep(z, 5, 7) + .35 * sstep(z, 7, 4), 0, 1)
    A, r = neckline(o)
    A, r = path(A, 60), np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, 9), r)
    d = P[:, None, [0, 2]] - A[None, :, [0, 2]]
    i = (d ** 2).sum(2).argmin(1)
    T = unit(np.gradient(A, axis=0))[i]
    side = ((P[:, 0] - A[i, 0]) * -T[:, 2] + (P[:, 2] - A[i, 2]) * T[:, 0]) / r[i]                          # -1 throat, 1 crest
    nk = sstep(x, 4.6, 6.0) * (h[:, 0] < 4) * sstep(z, 9.0, 10.0)
    hump = sstep(z, 13.7, 15.2) * (x < 5) if o["humps"] == 1 else sstep(z, 13.5, 14.8) * (x < 5)
    sho = np.exp(-(((x - 3.9) / 1.5) ** 2 + ((z - 11.2) / 1.7) ** 2)) * sstep(y, .7, 1.4)
    top = (np.abs(h[:, 0] - 1) < 9) * sstep(h[:, 2], -5, -1) * (x > 10)
    p.at["wool"] = np.clip(np.maximum.reduce([hump * .9, nk * (.75 * sstep(side, .45, .95) + .85 * sstep(side, -.5, -.95)), sho * .55, top * .9]) * (.55 + .6 * o["wool"]) + .25 * o["wool"] * (z > 6), 0, 1)
    p.at["legs"] = np.clip(sstep(z, 8, 6), 0, 1)
    return p, side * nk, nk


# ================================================================ saddles
RUG = lambda c: fabric(c, "wool", border=[(.0, .10, "#1d1713"), (.16, .30, "#d9cdb2")], pattern=dict(kind="kilim", size=.62, colours=[c, "#d9c9a4", "#1f2a3f", "#b8762c"]), dirt=.35, hemline=False)
STRIPED = lambda c: fabric(c, "wool", pattern=dict(kind="stripes", size=.22, colours=[c, "#d8cbb0", c, "#2a211b", c, "#b98a3a"]), dirt=.35, hemline=False)
FELT = lambda c: fabric(c, "felt", border=[(.0, .12, "#3a2a1c")], dirt=.4)
_top = [(-1.55, 15.9, .6), (-1.15, 16.35, 1.0), (-.3, 16.42, 1.15), (.6, 16.38, 1.05), (1.25, 16.15, .75), (1.6, 15.7, .4)]
_mid = [(-.55, 14.35, .7), (-.30, 14.55, 1.0), (.2, 14.42, 1.12), (.75, 14.45, 1.0), (1.15, 14.55, .8), (1.35, 14.3, .5)]
# seat_at: (x, height) of the rider; see the table in GUIDE_horse.md
CAMEL_SADDLES = dict(
    shadad=dict(under=[dict(line=[(-3.0, 0), (2.9, 0)], drop=None, hem_z=[(0, 10.4), (1, 10.6)], mat="$rug", t=.10)],
                arches=[dict(x=1.95, h=.62, w=1.35, shape="peak", lean=8, mat="$wood", t=.26), dict(x=-1.85, h=.62, w=1.4, shape="peak", lean=-10, mat="$wood", t=.26)],
                seat=dict(rows=_top, mat="$leather"), extra="shadad", girth=[dict(x=1.7, w=.36, top=13.4), dict(x=-1.5, w=.36, top=13.4)], stirrup=False, colour="#8a2f22", seat_at=(-.1, 16.75), vals={"$rug": RUG, "$wood": "walnut wear=.5"}),
    military=dict(under=[dict(line=[(-2.8, 0), (2.8, 0)], drop=None, hem_z=[(0, 11.0), (1, 11.0)], mat="$cloth", t=.14)],
                  arches=[dict(x=1.95, h=.6, w=1.3, shape="peak", lean=8, mat="$wood", t=.24, trim="$metal"), dict(x=-1.85, h=.6, w=1.35, shape="peak", lean=-10, mat="$wood", t=.24, trim="$metal")],
                  seat=dict(rows=_top, mat="$leather"), flaps=[dict(line=[(-1.5, 0), (1.6, 0)], start=1.2, drop=[(0, 3.8), (1, 3.8)], corner=.5, mat="$leather")], extra="military", girth=[dict(x=1.7, w=.4, top=13.4), dict(x=-1.5, w=.4, top=13.4)], stirrup="iron", bar=(1.0, 1.35, 15.4), colour="#6d6a50", weave="felt", seat_at=(-.1, 16.7), vals={"$wood": "oak wear=.5"}),
    omani=dict(under=[dict(line=[(-5.0, 0), (2.7, 0)], drop=None, hem_z=[(0, 11.0), (.4, 10.4), (1, 10.8)], mat="$rug", t=.10)],
               arches=[dict(x=2.05, h=.5, w=1.2, shape="round", lean=6, mat="$wood", t=.22, trim="silver"), dict(x=.95, h=.35, w=1.15, shape="round", lean=-4, mat="$wood", t=.22, trim="silver")],
               seat=dict(rows=[(-4.4, 13.6, .7), (-4.0, 14.1, 1.15), (-3.2, 14.15, 1.3), (-2.5, 14.35, 1.25), (-2.0, 14.9, .9), (-1.7, 14.9, .5)], mat="$cloth"), extra="omani", girth=[dict(x=1.6, w=.36, top=13.0), dict(x=-2.6, w=.3, top=12.6)], stirrup=False, colour="#7a2a20", seat_at=(-3.0, 14.45), vals={"$rug": STRIPED, "$wood": "walnut wear=.4"}),
    tuareg=dict(under=[dict(line=[(1.2, 0), (4.5, 0)], drop=None, hem_z=[(0, 11.2), (1, 11.4)], mat="$rug", t=.10)], extra="tuareg", girth=[dict(x=2.3, w=.34, top=12.8)], stirrup=False, colour="#9a2a1e", metal="silver", seat_at=(2.75, 14.75), vals={"$rug": STRIPED}),
    gun=dict(under=[dict(line=[(-3.2, 0), (2.9, 0)], drop=None, hem_z=[(0, 10.2), (1, 10.2)], mat="$trimmed", t=.16)],
             flaps=[dict(line=[(-1.9, 0), (1.7, 0)], start=0, drop=[(0, 5.0), (1, 5.0)], corner=.7, mat="$leather", t=.09, hem=.2)],
             arches=[dict(x=1.95, h=.75, w=1.45, shape="round", lean=0, mat="$wood", t=.55), dict(x=-1.95, h=.45, w=1.4, shape="round", lean=0, mat="$wood", t=.4)], extra="gun", girth=[dict(x=1.3, w=.42, top=11.2), dict(x=-1.3, w=.42, top=11.2)], stirrup=False, colour="#7d2f24", weave="felt", seat_at=(-.3, 16.4), vals={"$wood": "walnut wear=.5"}),
    mongol=dict(under=[dict(line=[(-.75, 0), (1.35, 0)], drop=None, hem_z=[(0, 10.6), (1, 10.6)], mat="$felt", t=.14), dict(line=[(-.62, 0), (1.22, 0)], drop=None, hem_z=[(0, 11.1), (1, 11.1)], mat="$rug", t=.09)],
                arches=[dict(x=1.12, h=.85, w=1.1, lean=6, mat="$paint", trim="silver", t=.16), dict(x=-.38, h=.65, w=1.1, lean=-10, mat="$paint", trim="silver", t=.16)],
                seat=dict(rows=_mid, mat="$cloth"), girth=[dict(x=1.05, w=.3, top=11.4), dict(x=-.4, w=.3, top=11.4)], stirrup="ring", bar=(.45, 1.25, 13.8), colour="#a8481c", metal="silver", seat_at=(.35, 14.75), vals={"$felt": FELT("#cfc6b2"), "$rug": RUG}),
    pack=dict(under=[dict(line=[(-3.1, 0), (2.9, 0)], drop=None, hem_z=[(0, 10.4), (1, 10.6)], mat="$rug", t=.18)], extra="pack", girth=[dict(x=1.6, w=.4, top=13.0), dict(x=-1.6, w=.4, top=13.0)], stirrup=False, colour="#7a4a2c", seat_at=(0, 16.3), vals={"$rug": STRIPED}))


def post(h=1.0, r=.13, mat="walnut", knob="same", cap=.26):
    """turned upright post of a camel saddle, standing on the origin"""
    p = lathe([(r * 1.5, -.35), (r * 1.5, 0), (r * 1.15, .05), (r * .85, h * .22), (r * .8, h * .5), (r * 1.1, h * .68), (r * 1.25, h * .72), (r * .95, h * .77), (r * 1.2, h * .84)], 18, mat)
    k = mat if knob == "same" else knob
    return p + lathe([(r * 1.1, h * .84), (cap * .9, h * .87), (cap, h * .93), (cap * .8, h * 1.0), (cap * .3, h * 1.06), (0, h * 1.08)], 20, k)


# ================================================================ the animal
class Camel(Horse):
    SADDLES = CAMEL_SADDLES
    LOOSE = {}
    BACK = "bone_spine2"
    seat = 16.6
    FEET = ((1.9, 3.0, 12.2), (1.6, -3.0, 11.9))

    def __init__(self, name, s, skin, o, kneel=False, size=1.0):
        Mount.__init__(self, name, RIG, np.eye(3), s, skin, 1.0)
        self.o, self.size, self.kneel, self.low = o, size, kneel, LOW if kneel else 0.0
        G = cached("camel idle pose", lambda: game_pose("LandTrader_Camel_BreathingA"))
        J, sk = KNEEL if kneel else STAND, dict(self.sk)
        W, L = G.copy(), np.array(sk["local"], float)
        for i, n in enumerate(sk["names"]):
            p = sk["parent"][i]
            L[i] = np.linalg.inv(G[p]) @ G[i] if p >= 0 else G[i]
            k = n if n in J else n[:-1]
            if k in J and n not in ("Root", RIG):
                W[i, :3, 3] = (np.array(J[k], float) * (1, -1 if n[-1] == "R" and k != n else 1, 1) - (0, 0, self.low)) * size
        sk["world"], sk["local"] = W, L                          # the idle pose is the resting pose; the game's animations are read against it
        self.sk = sk

    def hd(self, *p):
        """centimetres in the head frame (x down the face, y left, z out of the forehead) -> own frame"""
        return headspace(p, self.o["head"])

    def hpart(self, p):
        """a part modelled in centimetres of the head frame -> own frame"""
        return p.xf(HEAD_B * CM * self.o["head"]).move(*HEAD_O)

    def neck_at(self, t):
        """middle and direction of the neck at the place t: 0 shoulder, 1 head"""
        P = path(neckline(self.o)[0], 80)
        i = int(round(np.clip(t, 0, 1) * 62)) + 14
        return P[i], unit(np.gradient(P, axis=0))[i]

    @property
    def rider_at(self):
        """where the rider's Figure must stand: Figure(..., at=c.rider_at); its seat then lies on the saddle"""
        return ((self.seat_x + .2) * self.size, 0, (self.seat - self.low) * self.size - 13.15)
    seat_x = -.1

    # ---------------------------------------------------------------- headstall
    def bridle(self, leather=None, metal="brass", w=.15, brow=True, face=False, throat=True, tassels=None, peg=False, reins="saddle", rein_mat="rope #5a4632", both=False, front=None, bosses=False):
        """halter. tassels: colour, or a list of ((x, y, z) in head cm, length, colour); peg: wooden peg in the nostril that holds the rein; reins: saddle (hanging on its front), hand (left hand of the rider), a point, None;
        both: a rein on each side; front: material of nose and brow band; bosses: metal ornaments"""
        lt, H = leather or self.leather, self.hd
        k = dict(t=.04, mat=lt, taut=10, label="bridle", on=self.s)
        L = lambda *q: [H(*p) for p in q]
        mir = lambda P: [p * (1, -1, 1) for p in P[::-1]]
        self.belt(H(28.8, 0, -8.6), HEAD_B @ np.array([1, 0, .10]), w * 1.25, .05, front or lt, .03, "bridle", 34, on=self.s)
        q = L((28.8, 5.2, -11.0), (20, 7.6, -12.8), (10, 8.0, -12.8), (1.0, 7.0, -9.4), (-5.0, 4.6, -5.0), (-6.8, 0, -3.0))
        self.strap(q + mir(q[:-1]), w, n=60, **k)
        if throat:
            q = L((7.6, 7.6, -13.0), (9.6, 5.6, -21), (11, 0, -25.5))
            self.strap(q + mir(q[:-1]), w * .85, n=34, **k)
        if brow:
            q = L((3.6, 7.4, -10.0), (5.2, 6.6, -1.4), (6.2, 0, 2.0))
            self.strap(q + mir(q[:-1]), w * 1.15, n=30, **{**k, "mat": front or lt}, off=.03)
        if face:
            self.strap(L((6.2, 0, 2.0), (17, 0, 1.2), (28.6, 0, -2.4)), w, n=18, **{**k, "mat": front or lt}, off=.03)
        for p in ((28.8, 5.2, -11.0), (7.6, 7.8, -13.0)):
            self.lay(wire_ring(.12, .025, metal, seg=14).rot("x", 90), H(*p), HEAD_B[:, 0], .06, "bridle", both=True, on=self.s)
        if bosses:
            for p in ((5.2, 6.6, -1.4), (20, 7.6, -12.8)):
                self.lay(boss(.12, .05, metal), H(*p), HEAD_B[:, 0], .06, "bridle", both=True, on=self.s)
        if tassels:
            for p, l, c in (tassels if isinstance(tassels, (list, tuple)) else [((12, 0, -26.5), 1.5, tassels), ((3.4, 7.8, -10.5), 1.1, tassels), ((3.4, -7.8, -10.5), 1.1, tassels), ((30, 0, -18.5), .8, tassels)]):
                e = snap(self.s, [H(*p)], .07)[0]
                self.put(tassel(l, .11, c, metal, seed=int(abs(p[1]) * 9)).move(*e), "bridle", "head")
        end = H(29.5, 1.6, -18.6)
        if peg:
            e = snap(self.s, [H(39.5, 4.4, -6.2)], .0)[0]
            self.put(cyl(.045, .5, 8, "oak", "y").move(*(e - (0, .2, 0))) + ball(.075, "oak", 10).move(*(e + (0, .30, 0))), "bridle", "head")
            end = e + (0, .22, -.04)
        self.bit_end = end
        if reins is not None:
            self.reins(reins, .045, rein_mat, both=both)
        return self

    def reins(self, to="saddle", w=.045, mat="rope #5a4632", start=None, both=False, knot=True):
        """cord from the head, hanging over the shoulder to the saddle, to the rider's hand or to a point"""
        a = np.array(self.bit_end if start is None else start, float)
        hand = np.array((self.seat_x + 1.92, 1.32, self.seat + 1.8))
        e = hand if isinstance(to, str) and to == "hand" else np.array((self.seat_x + 1.95, .28, self.back(self.seat_x + 1.95)[0] + .12)) if isinstance(to, str) else np.array(to, float)
        for sg in ((1, -1) if both else (1,)):
            P = path([a * (1, sg, 1), a * (.4, .5, .4) + np.array((8.9, 1.05, 11.9)) * (.6, .5, .6) + (0, 0, -.7), (7.7, 1.02, 11.35), (5.6, 1.55, 11.75), e * (.45, .5, .45) + np.array((3.6, 1.55, 12.9)) * (.55, .5, .55), e], 64) * (1, sg, 1)
            P[0] = a * (1, sg, 1)
            f = self.now()
            for _ in range(24):
                P = P + slope(f, P, .06) * np.maximum(w + .02 - f(P), 0)[:, None]
                P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
            q = rope(P, w, 3, None, 5, mat) if w < .08 else band(P, np.tile([0, sg * 1.0, .2], (len(P), 1)), w, .035, mat, both=True)
            lie = np.nonzero(self.s(P) < .25)[0]
            c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            i = ((q.v[:, None] - P[None]) ** 2).sum(2).argmin(1)
            k = c[lie[0]] if len(lie) else c[-1] * .6
            h = np.clip(1 - c[i] / k, 0, 1)
            W = self.weights(P)
            j = np.maximum(i, lie[0] if len(lie) else 0)
            q.w = {b: v[j] * (1 - h) for b, v in W.items()}
            q.w["head"] = q.w.get("head", 0) + h
            self.put(q, "reins")
        return self

    # ---------------------------------------------------------------- saddle
    def saddle(self, style="shadad", colour=None, leather=None, metal=None, stirrup=None, hang=None, girth=True, **o):
        """a whole saddle. style: shadad (Arabian frame on the hump with two posts and tasselled bags), omani (rider behind the hump), military, tuareg (before the hump), gun (swivel gun, see gun_at), mongol (between two humps), pack. The rest as for the horse"""
        d = {**self.SADDLES[style], **o}
        x, z = d["seat_at"]
        dz = 0.0
        if self.o["humps"] == 1 and d.get("seat") and abs(x) < 1:
            dz = float(self.s_top(0.0)) + d.get("cushion", .42) - d["seat"]["rows"][2][1]                  # hump of this animal
            o["seat"] = {**d["seat"], "rows": [(r[0], r[1] + dz, *r[2:]) for r in d["seat"]["rows"]]}
        self.seat_x, self.seat = x, z + dz
        return super().saddle(style, colour, leather, metal, stirrup, hang, girth, **o)

    def s_top(self, x):
        """height of the bare back"""
        return ray(self.s, [(x, 0, 10.2)], (0, 0, 1), 8.0)[0, 2]

    def stirrups(self, kind="iron", mat=None, leather=None, start=(1.0, 1.35, 15.4), feet=None, w=.2, hang=None):
        c = self.SADDLES
        d = np.array((self.seat_x + .2, 0, self.seat - 13.15))
        if hang is None and feet is None:
            feet = [np.array(q) + d for q in Horse.FEET]
        return super().stirrups(kind, mat, leather, start, feet, w, hang)

    def bars(self, x0, x1, y=1.35, z=14.0, r=.075, mat="walnut wear=.5"):
        """wooden bars along both sides from the front to the rear arch"""
        P = self.way([(x0, y, z), ((x0 + x1) / 2, y + .25, z), (x1, y, z)], r + .02, 16, 20, on=self.sd)[0]
        for sg in (1, -1):
            self.put(tube(P * (1, sg, 1), r, 8, mat), "saddle", self.BACK)
        return P

    def _shadad(self, lt, me, col, tops, bags=True, h=1.55, knob="same", wood="walnut wear=.5"):
        for t, l in zip(tops, (8, -10)):
            self.put(post(h, .13, wood, knob).rot("y", l).move(*t), "saddle", self.BACK)
        for z, y in ((14.0, 1.1), (12.9, 1.7)):
            self.bars(1.95, -1.85, y, z, .07, wood)
        self.sheepskin((-1.3, 1.3), [(0, self.seat - 1.35), (.2, self.seat - 1.75), (.8, self.seat - 1.75), (1, self.seat - 1.35)], "#2e2622", 520, l=.22)
        if bags:
            self.khurj(col)

    def khurj(self, c="#8a2f22", at=(-.1, 1.75, 13.3), w=2.7, h=2.5, tassels=7, length=1.7, colours=None):
        """pair of woven saddle bags with long tassels"""
        m = RUG(c)
        p = sack(w, h, .5, m, ties=0, lumpy=.03)
        u, v = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(0, 1, 9), indexing="ij")
        g = np.stack([u * w * .485, .5 + .03 - .16 * np.abs(u) ** 5 - .10 * (2 * v - 1) ** 6, -.06 - v * h * .86], -1)
        f = sheet(g, .04, m, .2, np.stack([u * w / 2, v * h], -1))
        for i, x in enumerate(np.linspace(-.46, .46, tassels)):
            f = f + tassel(length * (1 - .12 * (i % 2)), .13, "wool " + (colours or [c, "#1f1a17", "#c8a04a"])[i % 3], "wool #d8cbb0", i, 22).move(x * w, .30, -h * .94)
        return self.sling(p + f, at)

    def _military(self, lt, me, col, tops):
        self._shadad(lt, me, col, tops, False, 1.25, me, "oak wear=.5")
        self.bag((-1.6, 2.1, 12.4), 1.7, 1.6, .5, lt, metal=me)
        self.roll(-2.75, 3.4, .42, "wool " + col, "spiral", straps=2)

    def _omani(self, lt, me, col, tops):
        self.put(post(.75, .11, "walnut wear=.4", "silver", .2).rot("y", 6).move(*tops[0]), "saddle", self.BACK)
        self.bars(2.05, -2.2, 1.25, 13.7, .06)
        self.sheepskin((-4.3, -2.1), [(0, 13.1), (.2, 12.7), (.8, 12.7), (1, 13.3)], "#d5c7a8", 420, l=.28)
        self.khurj(col, (-3.2, 1.65, 12.3), 2.2, 2.0, 6, 1.5)

    def _tuareg(self, lt, me, col, tops):
        """low seat before the hump, a cross for pommel and a high back"""
        x, z = 2.75, self.back(2.75)[0]
        a = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        red = hide(col, "#e8dcc0", wear=.25)
        P = np.stack([np.c_[np.cos(a) * r * 1.12, np.sin(a) * r, np.full(30, q) + .16 * np.abs(np.cos(a)) * r] for q, r in ((0, .5), (.10, .78), (.20, .98), (.28, 1.0), (.32, .92), (.26, .5), (.24, .02))])
        out = [grid(P, wrap=True, mat=red, caps=False).move(x, 0, z + .28), self._cone(x, z)]
        cross = [(-.09, 0), (.09, 0), (.11, .9), (.52, .86), (.60, 1.0), (.52, 1.16), (.14, 1.12), (.17, 1.5), (0, 1.86), (-.17, 1.5), (-.14, 1.12), (-.52, 1.16), (-.60, 1.0), (-.52, .86), (-.11, .9)]
        rear = [(-.12, 0), (.12, 0), (.24, .5), (.52, 1.2), (.44, 1.75), (.18, 2.0), (0, 2.25), (-.18, 2.0), (-.44, 1.75), (-.52, 1.2), (-.24, .5)]
        for o, dx, l, t in ((cross, 1.02, 14, .13), (rear, -1.0, -16, .13)):
            o = np.array(o)
            out.append((plate(o, t, red, plane="yz", bevel=.035) + plate(o * .62 + (0, .30 * o[:, 1].max()), t + .03, me, plane="yz", bevel=.012)).rot("y", l).move(x + dx, 0, z + .48))
        for y in (.35, -.35):
            out.append(tassel(1.6, .10, "leather #2a4a3a", me, 3).move(x + .95, y * 2.2, z + .42))
        p = join(out)
        for q in p.at:
            pass
        self.put(p, "saddle", self.BACK)

    def _cone(self, x, z):
        a = np.linspace(0, 2 * np.pi, 26, endpoint=False)
        y = np.sin(a)
        lo = self.back(x + np.cos(a) * .85, y * .95) + .03
        return grid(np.stack([np.c_[x + np.cos(a) * .85, y * .95, lo], np.c_[x + np.cos(a) * .62, y * .66, np.maximum(lo, z + .30)], np.c_[x + np.cos(a) * .50, y * .5, np.full(26, z + .42)]]), wrap=True, mat="walnut wear=.5")

    def _gun(self, lt, me, col, tops):
        """arches of bent wood, an iron plate for the fork of the gun, a tall board behind it"""
        w = "walnut wear=.5"
        x, z = tops[0][0], tops[0][2]
        self.put(box(.95, .85, .34, w, bevel=.05).move(x, 0, z + .08) + box(.86, .76, .07, "iron dirt=.5", bevel=.015).move(x, 0, z + .28) + lathe([(.20, 0), (.20, .16), (.13, .18), (.11, .16)], 18, "iron dirt=.5").move(x, 0, z + .30)
                 + rivets([(x + i * .34, j * .29, z + .315) for i in (-1, 1) for j in (-1, 1)], .05, "iron"), "saddle", self.BACK)
        o = np.array([(-.95, 0), (.95, 0), (.86, .7), (.60, 1.4), (.50, 1.9), (.26, 2.35), (0, 2.5), (-.26, 2.35), (-.50, 1.9), (-.60, 1.4), (-.86, .7)])
        p = plate(path(np.r_[o, o[:1]], 60)[:-1], .24, w, plane="yz", bevel=.06)
        p = p.bend(lambda v: v - np.c_[.30 * v[:, 2] - .13 * v[:, 2] ** 2 + .05 * v[:, 2] ** 3, 0 * v[:, :2]])
        self.put(p.move(tops[1][0], 0, tops[1][2] - .25), "saddle", self.BACK)
        for y, z_ in ((1.2, 14.2), (1.85, 12.9)):
            self.bars(1.95, -1.95, y, z_, .09, w)
        self.gun_at = np.array([x, 0, z + .315])

    def _pack(self, lt, me, col, tops, wood="wood #7a5a38"):
        """stuffed ring round the hump and two crossed frames with bars for the load"""
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        P = np.stack([-.05 + 2.55 * np.cos(a), 1.30 * np.sin(a), 0 * a], 1)
        P[:, 2] = self.back(P[:, 0], P[:, 1]) + .30
        for _ in range(3):
            P[:, 2] = (np.roll(P[:, 2], 1) + 2 * P[:, 2] + np.roll(P[:, 2], -1)) / 4
        self.put(tube(P, .40 + .02 * np.sin(a * 13), 12, fabric("#8d7a58", "canvas", dirt=.55, hemline=False), closed=True), "saddle", self.BACK)
        self.bulk(lambda Q: np.linalg.norm(Q[:, None] - P[None, ::2], axis=2).min(1) - .40, "pad")
        for x in (1.55, -1.65):
            z = self.back(x)[0]
            for sg in (1, -1):
                b = np.array([(x + .08 * sg, -1.75 * sg, 13.0), (x + .08 * sg, .62 * sg, z + 1.35)])
                self.put(tube(np.linspace(b[0], b[1], 7), .105, 8, wood), "saddle", self.BACK)
            self.put(rope(np.array([(x + .13 * math.cos(q), .17 * math.sin(q * 2), z + .72 + .15 * math.sin(q)) for q in np.linspace(0, 12.6, 40)]), .045, 3, None, 5), "saddle", self.BACK)
        for sg in (1, -1):
            for y, z in ((1.62, 13.25), (1.0, 14.9)):
                self.put(tube([(2.35, sg * y, z), (0, sg * (y + .05), z + .03), (-2.45, sg * y, z)], .09, 8, wood), "saddle", self.BACK)

    # ---------------------------------------------------------------- straps round breast and tail
    def breast(self, start=(1.9, 1.5, 13.0), y=10.6, w=.26, mat=None, tassels=None, label="harness", off=.04, metal="brass", ornament=None, **kw):
        """band from the saddle round the breast; tassels: (colour, number, length)"""
        q = [np.array(start, float), np.array((3.9, 1.55, (start[2] + y) / 2 + .2)), np.array((5.35, 1.15, y + .05)), np.array((6.15, 0, y - .55))]
        P = self.strap(q + [p * (1, -1, 1) for p in q[:-1][::-1]], w, .05, mat, off, label, n=60, taut=20)
        self.hanging(P, tassels, w, off, label, metal)
        if ornament is not None:
            self.lay(ornament, P[len(P) // 2], (0, 0, -1), off + .05, label)
        return P

    def crupper(self, start=(-2.2, 1.35, 12.9), w=.24, mat=None, tassels=None, label="harness", off=.04, metal="brass", z=11.3, **kw):
        """band from the saddle round the haunches under the tail"""
        q = [np.array(start, float), np.array((-3.9, 1.72, (start[2] + z) / 2 + .15)), np.array((-5.35, 1.25, z)), np.array((-6.15, .35, z - .35))]
        for sg in (1, -1):
            P = self.strap([p * (1, sg, 1) for p in q], w, .05, mat, off, label, n=34, taut=10)
            self.hanging(P, tassels and (tassels[0], tassels[1] // 2, tassels[2]), w, off, label, metal)
        self.strap([q[-1], (-6.42, 0, z - .45), q[-1] * (1, -1, 1)], w * .8, .05, mat, off, label, n=12, taut=2)
        return P

    def hanging(self, P, tassels, w=.2, off=.04, label="harness", metal="brass"):
        """row of tassels (colour, number, length) under a band that runs along the points P"""
        if tassels:
            tc, n, l = tassels
            for i in np.linspace(3, len(P) - 4, n).round().astype(int):
                e = P[i] + slope(self.s, P[i:i + 1])[0] * (off + .08) - (0, 0, w * .4)
                g = tassel(l, .10, tc, metal, i)
                g.w = {b: np.full(len(g.v), v[0]) for b, v in self.weights(P[i:i + 1]).items()}
                self.put(g.move(*e), label)


def wool(m, mask, n, length, w=.14, seed=1, stiff=.45, sway=.22, lift=.05, out=.35, down=(0, 0, -1), mat="mane", tint=.3, seg_=5, flat=.4):
    """tufts of long hair rooted where the field mask (per point of the skin) is high"""
    p = m.skin_part
    r = np.random.default_rng(seed)
    q = np.clip(mask, 0, None) ** 1.2
    i = r.choice(len(q), n, p=q / q.sum())
    N = p.normals()[i]
    D = np.asarray(down, float) * (1 - out) + N * out + r.normal(size=(n, 3)) * .12
    L = length * r.uniform(.6, 1.15, n)
    P = hang(m.s, p.v[i] - N * .03, D, L, seg_, lift * r.uniform(.4, 1.6, n), stiff, sway, seed, down)
    o = np.lexsort((p.v[i][:, 2].round(1), p.v[i][:, 0].round(1)))
    P = clump(P[o], 5, .45)
    U = slope(m.s, P.reshape(-1, 3)).reshape(P.shape)
    return locks(P, w * r.uniform(.6, 1.4, n), flat, mat, up=U, tint=r.uniform(-tint, tint, n), tip=.15)


def nail():
    """short claw of a toe, its root at the origin, pointing to +X"""
    u, a = np.linspace(0, 1, 5), np.linspace(-1, 1, 7)
    P = np.array([[(.20 * q - .05, .13 * (1 - .35 * q * q) * np.sin(b * 1.5), .10 * (1 - .55 * q) * np.cos(b * 1.5) - .02) for b in a] for q in u])
    return rim_grid(P[:, ::-1], .05, mat="nail")


def camel(name="Camel", breed="dromedary", coat="fawn", kneel=False, seed=1, detail=1.0, eye="#1c0f07", size=None, tail=True, **shape):
    """a camel on the game's skeleton, ready to be dressed. breed: dromedary, riding, pack, bactrian; coat: COATS or dict(like="fawn", base="#...", belly=, dark=, skin=);
    kneel: couched, the legs folded under it; all places on the trunk, neck and head stay those of the standing camel (the ground is at m.low). shape: factors of PLAIN (humps, hump, barrel, chest, neck, bone, head, muzzle, wool 0-1, fat)"""
    o = {**PLAIN, **BREEDS[breed], **shape}
    size = size or o["size"]
    form = {k: v for k, v in o.items() if k not in ("size", "wool")}
    s, p = body_part(form, .235 / detail, kneel)
    c = dict(COATS[coat]) if isinstance(coat, str) else dict(COATS[coat.get("like", "fawn")], **coat)
    J = KNEEL if kneel else STAND
    p, side, nk = paint_coat(p, J, o, kneel)
    q = p.v * (1, 1, .55)
    lump = sum(np.sin(q @ (d * f) + g) for d, f, g in zip(unit(np.random.default_rng(3).normal(size=(12, 3))), np.linspace(4, 11, 12), np.arange(12) * 1.7)) / 3.5
    p.v = p.v + p.normals() * (np.clip(p.at["wool"], 0, 1) * (.05 + .07 * o["wool"]) * lump)[:, None]
    m = Camel(name, s, p, o, kneel, size)
    key = repr(sorted(c.items()))
    m.colours = c
    m.paint("coat", lambda n: coat_mat(n, c), "camel" + key)
    m.paint("mane", lambda n: wool_mat(n, c), "camel" + key)
    m.paint("nail", "horn #2e2620 rough=.6")
    m.paint("eye", lambda n: eye_mat(n, eye), eye)
    m.put(p, "coat")
    k = o["head"]
    r = np.random.default_rng(seed)
    # ---- ears
    B = rot("z", 34) @ rot("x", -30) @ rot("y", -34)
    e0 = (-.5, 4.9, -2.2)
    q = ear(10.5, 7.4, .2).xf(B * CM * k).move(*headspace(e0, k))
    n = 40
    u = np.stack([r.uniform(-1.6, .4, n), r.uniform(-2.3, 2.3, n), r.uniform(.5, 7, n)], 1)
    F = u[:, None] + unit(np.c_[np.full(n, .7), u[:, 1] * .2, np.full(n, 1.6)] + r.normal(size=(n, 3)) * .4)[:, None] * (np.linspace(0, 1, 4)[None, :, None] * r.uniform(2, 4, n)[:, None, None])
    fl = locks(F, r.uniform(.3, .6, n), .4, "mane", up=(1.0, 0, 0)).xf(B * CM * k).move(*headspace(e0, k))
    fl.at.pop("tint", None)
    for sg in (1, -1):
        g = q.copy() if sg > 0 else q.scale((1, -1, 1))
        inn = g.at.pop("inner")
        g.at.update(shade=.5 * inn, wool=.5 * (1 - inn), bare=.35 * inn)
        m.put(g, "coat", "head")
        m.put(fl if sg > 0 else fl.scale((1, -1, 1)), "hair", "head")
    # ---- eyes, long lashes
    U = -EU if np.cross(EF, EU) @ EN < 0 else EU
    b = eyeball(2.5).xf(HEAD_B @ np.stack([EF, U, EN], 1) * CM * k).move(*headspace(EYE - EN * .15, k))
    n = 34
    f = np.linspace(-.85, .8, n)
    a = EYE + np.outer(f * 2.55, EF) + np.outer(1.38 * (1 - f * f) ** .62 + .1, EU) + EN * 1.95
    d = unit(EN * 1.0 + np.outer(f * .5, EF) - HEAD_B.T @ np.array([0, 0, .9]) + r.normal(size=(n, 3)) * .10)
    L = a[:, None] + d[:, None] * (np.array([0, .8, 1.6, 2.4])[None, :, None] * r.uniform(.8, 1.15, n)[:, None, None]) + EU * (np.array([0, -.1, .0, .35])[None, :, None])
    L = np.array([headspace(v, k) for v in L])
    for g, ty in ((b, "eyes"), (locks(L, .022, .8, "hair #1a120c"), "hair")):
        g.at.pop("tint", None)
        m.put(g, ty, "head")
        m.put(g.scale((1, -1, 1)), ty, "head")
    # ---- nails
    for c_, (toe, up, drop, kf) in dict(F=((-1, 0, 0), (0, 0, -1), .22, .98) if kneel else ((1, 0, 0), (0, 0, 1), .90, 1.0), B=((1, 0, 0), (0, 0, 1), .16, .92) if kneel else ((1, 0, 0), (0, 0, 1), .90, .93)).items():
        B = np.stack([toe, np.cross(up, toe), up], 1)
        for y in (1, -1):
            g = nail().rot("y", 38).rot("z", 8 * y).move(1.42, .40 * y, -drop + .12).xf(B * o["bone"] * kf).move(*J["ball_" + c_])
            for sg, sd in ((1, "L"), (-1, "R")):
                m.put(g if sg > 0 else g.scale((1, -1, 1)), "nails", ("toe_" + c_ + sd) if not kneel else ("bone_spine3" if c_ == "F" else "pelvis"))
    # ---- hair
    v, wo = p.v, o["wool"]
    h = headlocal(v, k)
    hair = [wool(m, p.at["wool"] * (v[:, 2] > 13.4) * (v[:, 0] < 5), int(620 + 500 * wo), .30 + .5 * wo, .065 + .05 * wo, seed + 1, seg_=4),
            wool(m, nk * sstep(side, .62, .95) * (h[:, 0] < 3), int(480 + 350 * wo), .30 + .6 * wo, .06 + .04 * wo, seed + 2, seg_=4),
            wool(m, nk * sstep(side, -.55, -.95) * (h[:, 0] < 9), int(520 + 480 * wo), .42 + 1.5 * wo, .06 + .05 * wo, seed + 3, .35),
            wool(m, (np.abs(h[:, 0] + 1.5) < 4.6) * sstep(h[:, 2], -6, -1.5) * (np.abs(h[:, 1]) < 5.2) * (v[:, 0] > 10) * 1.0, int(330 + 160 * wo), .20 + .4 * wo, .045 + .03 * wo, seed + 4, .5, .12, out=.6, down=(.5, 0, -.45), seg_=4)]
    if wo > .3:
        x, y, z = v[:, 0], np.abs(v[:, 1]), v[:, 2]
        fore = np.exp(-(((x - 4.2) / .9) ** 2 + ((z - 7.6) / 1.1) ** 2)) * (y > 1.2) * (not kneel)
        hair += [wool(m, p.at["wool"] * (z > 9) * (x < 5.5) * (z < 14), int(900 * wo), .4 + .5 * wo, .12, seed + 6, .4, seg_=4), wool(m, fore + 1e-9, int(320 * wo), .5 + .9 * wo, .10, seed + 7, .35)]
    m.put(join(hair), "hair")
    if tail:
        t = np.linspace(0, 1, 9)
        C = path([(-6.42, 0, 9.5), (-6.55, 0, 8.7), (-6.6, 0, 7.6)] if not kneel else [(-6.42, 0, 9.5), (-6.5, 0, 8.7), (-6.75, 0, 7.8)], 12)
        n = 150
        q = r.uniform(0, 1, n) ** .8
        root = np.stack([np.interp(q, np.linspace(0, 1, 12), C[:, j]) for j in range(3)], 1) + np.c_[r.normal(size=n) * .03, r.uniform(-.1, .1, n), np.zeros(n)]
        l = np.interp(q, [0, .6, 1], [.7, 1.0, 1.3]) * r.uniform(.7, 1.1, n)
        d = np.c_[r.normal(size=n) * .10 - .05, r.normal(size=n) * .12, np.full(n, -1.0)]
        Q = root[:, None] + d[:, None] * (np.linspace(0, 1, 6)[None] * l[:, None])[..., None]
        g = locks(Q, r.uniform(.08, .16, n), .4, "mane", up=np.c_[-np.ones(n), r.normal(size=(n, 2)) * .5][:, None] + 0 * Q, tint=r.uniform(-.35, .1, n))
        g = g + tube(C, np.interp(np.linspace(0, 1, 12), [0, 1], [.13, .06]), 8, "mane")
        z = g.v[:, 2]
        a = sstep(z, 9.5, 8.7)
        b_ = sstep(z, 8.5, 7.5)
        g.w = {"bone_tail2": 1 - a, "bone_tail3": a * (1 - b_), "bone_tail4": a * b_}
        m.put(g, "hair")
    m.show = dict(ground="sand", anim="LandTrader_Camel_BreathingA")
    return m
