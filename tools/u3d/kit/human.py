"""The human body: anatomy as a distance field round the game's joints. A man of 175 cm = 13 units.
body(build) gives the Sculpt; build is a dict of proportions (see BUILD)."""
import functools, math, os, pickle
import numpy as np
from .core import Part, frame, rot, cm, join
from .sdf import Sculpt
from .figure import rig, OUT

R = rig("Musketman_ArmorA")["skeletons"][0]
J0 = {n: R["world"][i][:3, 3].copy() for i, n in enumerate(R["names"])}
BUILD = dict(muscle=.6, fat=.25, chest=1.0, waist=1.0, hips=1.0, arm=1.0, leg=1.0, neck=1.0, shoulder=1.0, belly=0.0, female=0.0)


def lerp(a, b, t):
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def body(b=None, J=None, feet=True):
    b = {**BUILD, **(b or {})}
    J = J or J0
    m, fat, fem = b["muscle"], b["fat"], b["female"]
    s = Sculpt(sym=True)
    Y = lambda p: np.array([p[0], abs(p[1]), p[2]], float)
    sh, el, wr = Y(J["LArm"]), Y(J["LForearm"]), Y(J["LHand"])
    hip, kn, an = Y(J["LLeg"]), Y(J["LShin"]), Y(J["LFoot"])
    c, w, h = b["chest"], b["waist"] * (1 + .12 * fat) * (1 - .10 * fem), b["hips"] * (1 + .10 * fem)
    soft = .28 + .25 * fat - .1 * m
    # ---- trunk
    s.ell((.20, 0, 9.42), (.80 * c, 1.12 * c, 1.42), k=.3)
    s.ell((.27, 0, 8.05), ((.62 + .1 * fat + .32 * b["belly"]) * w, .97 * w, 1.05), k=.55)
    s.ell((.36 + .25 * b["belly"], 0, 7.75), ((.55 + .1 * fat + .3 * b["belly"]) * w, .80 * w, .85), k=.5)
    s.ell((.20, 0, 6.98), (.72 * h, 1.20 * h, .86), k=.5)
    s.cap((.02, .55, 10.62), (.0, 1.25 * b["shoulder"], 10.55), .40, .36, k=.45)                    # shoulder girdle
    s.cap((.10, 0, 10.9), (.40, 0, 11.75), .47 * b["neck"], .43 * b["neck"], k=.3)                    # neck
    s.cap((-.12, .16, 11.55), (-.12, 1.28 * b["shoulder"], 10.72), .25 + .06 * m, .19, k=.38)        # trapezius
    s.cap((.36, .28, 10.72), (.14, 1.40 * b["shoulder"], 10.86), .085, .09, k=.13)                   # collar bone
    s.cap((.42, .10, 10.72), (-.02 + .28, .36, 11.72), .11, .13, k=.12)                               # neck muscle to behind the ear
    if fem < .5:
        s.ell((.60 * c, .56, 9.76), (.33 + .08 * m, .62 + .04 * m, .44), k=.26 + .12 * fat, R=rot("x", -10) @ rot("y", -12))  # chest muscle
        s.cap((.62 * c, .66, 9.92), (.20, 1.45, 10.35), .24 + .05 * m, .26, k=.32)
        s.ball((.985 * c, .64, 9.52), .035, k=.05)
    else:
        s.ell((.74, .50, 9.45), (.46, .47, .46), k=.25)
        s.ball((1.19, .53, 9.40), .04, k=.05)
    s.ell((-.02, .84, 9.42), (.38, .34 + .07 * m, 1.08), k=.5, R=rot("x", 9))
    s.cap((-.10, .98, 9.75), (-.02, 1.48, 10.25), .24, .24, k=.35)              # latissimus
    s.ell((-.36, .58, 10.05), (.22, .48, .60), k=.4, R=rot("x", 12))                                   # shoulder blade
    s.cap((-.42, .24, 7.4), (-.46, .24, 9.3), .24, .20, k=.25)                                          # back muscles
    s.ell((-.20 - .08 * fem, .55 * h, 6.74), (.52 + .05 * fem, .58 * h, .66), k=.42)                   # seat
    s.cut("cap", (-.86, 0, 7.5), (-.78, 0, 10.3), .10, .12, k=.32)                                      # spine
    s.cut("cap", (-.98, 0, 6.2), (-.86, 0, 6.95), .13, .06, k=.18)
    if m > .25 and fat < .6:
        a = (m - .25) * (1 - fat)
        for z in (7.62, 8.08, 8.52, 8.94):                                                             # belly muscles
            s.ell((.80 * w + (.05 if z < 8.3 else .03), .21, z), (.13 + .05 * a, .20, .22), k=.10 + .1 * (1 - a))
        s.cut("cap", (1.10 * w, 0, 7.4), (1.12, 0, 9.35), .05 + .05 * a, k=.16)
        s.ell((.46, .78 * w, 7.95), (.36, .24, .58), k=.32, R=rot("x", -8))
        for z in (8.85, 9.05, 9.25):                                                                   # serratus
            s.cap((.50, .93, z), (.72, .80, z - .10), .06, .04, k=.14)
    s.cut("ball", (.98 * w + .18 * b["belly"], 0, 7.76), .05, k=.06)                                    # navel
    # ---- arm
    ar = b["arm"] * (.92 + .16 * m)
    d = (el - sh) / np.linalg.norm(el - sh)
    front = np.cross(np.cross(d, (1, 0, 0)), d)
    front /= np.linalg.norm(front)
    if front[0] < 0:
        front = -front
    out = np.cross(d, front)
    out = out if out[1] > 0 else -out
    F = np.stack([front, out, d], 1)
    s.cap(sh + d * .1, el, .335 * ar, .265 * ar, k=.25)
    s.ell(sh + d * .30 + out * .13, (.40 * ar, .29 * ar + .04 * m, .66), k=.18, R=F)                   # deltoid
    s.ell(sh + d * 1.25 + front * .15, (.235 * ar, .235 * ar, .66), k=.16, R=F)                        # biceps
    s.ell(sh + d * 1.12 - front * .15 + out * .05, (.24 * ar, .25 * ar, .74), k=.16, R=F)              # triceps
    e = (wr - el) / np.linalg.norm(wr - el)
    L = np.linalg.norm(wr - el)
    s.ball(el - front * .02, .25 * ar, k=.2)
    s.cap(el, wr - e * .25, .255 * ar, .175 * ar ** .5, k=.18)
    s.cap(el + e * .30 + front * .07 + out * .10, el + e * 1.75 + front * .02 + out * .03, .20 * ar, .09, k=.22)      # forearm muscles, tapering to the wrist
    s.cap(el + e * .35 - out * .09, el + e * 1.65 - out * .03, .21 * ar, .10, k=.22)
    hn = Y(J["LFinger21"]) - wr
    hn /= np.linalg.norm(hn)
    th = Y(J["LFinger11"]) - wr
    wide = th - hn * (th @ hn)
    wide /= np.linalg.norm(wide)
    s.cap(wr - e * .7, wr, .185, .18, k=.25, flat=(np.cross(e, wide), .74))
    # ---- leg
    lg = b["leg"] * (.95 + .10 * m + .06 * fat)
    s.cap(hip + (.02, .0, -.15), kn + (.0, 0, .1), .60 * lg, .40, k=.30)
    s.ell(lerp(hip, kn, .40) + (.24, .06, 0), (.40 * lg, .46 * lg, 1.12), k=.25)                       # quadriceps
    s.ell(lerp(hip, kn, .22) + (.0, .26, 0), (.44, .32, .95), k=.3)
    s.ell(lerp(hip, kn, .46) + (-.20, .02, 0), (.38 * lg, .42 * lg, 1.05), k=.25)                      # hamstrings
    s.ell(lerp(hip, kn, .20) + (.02, -.24, 0), (.42 * lg, .34, .80), k=.25)                            # adductors
    s.ell(kn + (.17, -.20, .30), (.20, .18, .30), k=.16)                                                 # inner knee muscle
    s.ell(kn + (.20, .17, .38), (.18, .16, .30), k=.16)
    s.ell(kn + (.32, 0, .02), (.14, .20, .22), k=.10)                                                   # knee cap
    s.cap(kn + (.26, 0, -.2), kn + (.24, 0, -.42), .11, .10, k=.12)
    s.cap(kn, an + (.0, 0, .25), .345, .20, k=.2)
    s.ell(lerp(kn, an, .27) + (-.20, -.13, 0), (.28 * lg, .25 * lg, .72), k=.18)                       # calf
    s.ell(lerp(kn, an, .24) + (-.18, .14, 0), (.26 * lg, .24 * lg, .64), k=.18)
    s.cap(lerp(kn, an, .5) + (-.16, 0, 0), an + (-.27, 0, -.15), .16, .085, k=.18)                      # achilles tendon
    s.ell(lerp(kn, an, .35) + (.10, .06, 0), (.18, .16, .85), k=.18)
    if feet:
        foot(s, J)
    return s


def foot(s, J, k=.08):
    an, toe = np.array([J["LFoot"][0], abs(J["LFoot"][1]), 0]), np.array([J["LToe1"][0], abs(J["LToe1"][1]), 0])
    d = (toe - an) / np.linalg.norm(toe - an)
    o = np.array([-d[1], d[0], 0])                              # outwards = little toe side
    P = lambda f, side, z: an + d * f + o * side + np.array([0, 0, z])
    s.cap(P(0, 0, 1.0), P(-.03, 0, .60), .205, .23, k=.2)
    s.ball(P(-.02, -.165, .66), .09, k=.14)                      # ankle bones
    s.ball(P(-.08, .165, .58), .09, k=.14)
    s.ell(P(-.19, .0, .26), (.30, .235, .27), k=.2)             # heel
    s.cap(P(.0, -.02, .52), P(.85, -.05, .22), .27, .17, k=.2)
    s.cap(P(-.2, .12, .17), P(.8, .20, .13), .16, .14, k=.12)
    s.cap(P(.75, -.19, .17), P(1.02, -.20, .16), .175, .165, k=.12)
    s.cut("ell", P(.35, -.34, .0), (.42, .16, .20), k=.15)
    for i, (f, side, r, l) in enumerate(((1.12, -.21, .115, .28), (1.10, -.02, .085, .27), (1.05, .13, .08, .23), (.97, .25, .075, .19), (.87, .36, .07, .15))):
        s.cap(P(f - .12, side * .95, r + .06), P(f + l * .5, side, r + .035), r, r * .95, k=.05)
        s.cap(P(f + l * .5, side, r + .03), P(f + l, side, r - .005), r * .95, r * .88, k=.03)
