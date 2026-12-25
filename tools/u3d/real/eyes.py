"""Eyeballs that fit the lids of the body model: white with a bulging clear cornea, a hollow iris behind it and the pupil. cm"""
import numpy as np
import mh
from geo import unit

IRIS, PUPIL = .60, .185                                         # radius in cm


def ball(V, side="l"):
    """middle and radius that touch the inside of the lids"""
    v = mh.part(V, "helper-%s-eye" % side)[0]
    A = np.c_[2 * v, np.ones(len(v))]
    s = np.linalg.lstsq(A, (v ** 2).sum(1), rcond=None)[0]
    return s[:3], float((s[3] + s[:3] @ s[:3]) ** .5)


def frame(d):
    x = unit(np.asarray(d, float))
    y = unit(np.cross((0, 0, 1), x))
    return np.stack([x, y, np.cross(x, y)], 1)


def turned(rows, seg):
    """surface of revolution round +X from rows (x, radius): points, quads, (row, angle)"""
    a = np.arange(seg) / seg * 2 * np.pi
    rows = np.asarray(rows, float)
    P = np.stack([np.repeat(rows[:, 0], seg), (rows[:, 1:2] * np.cos(a)).ravel(), (rows[:, 1:2] * np.sin(a)).ravel()], 1)
    i, j = np.meshgrid(np.arange(len(rows) - 1), np.arange(seg), indexing="ij")
    k = (j + 1) % seg
    Q = np.stack([i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j], -1).reshape(-1, 4)
    return P, Q, np.repeat(np.arange(len(rows)), seg), np.tile(a, len(rows))


def make(V, side="l", look=(1, 0, 0), size=1.0, iris=IRIS, pupil=PUPIL, inset=.0, seg=96):
    """parts: white, cornea, iris, pupil -> dict(P, Q, eye) with the attribute the materials use"""
    c, r = ball(V, side)
    r = r * size - inset
    rc = .84
    xl = np.sqrt(r * r - iris * iris)
    xc = xl - np.sqrt(rc * rc - iris * iris)
    F = frame(look)
    out = {}

    def put(name, rows, attr):
        P, Q, k, a = turned(rows, seg)
        out[name] = dict(P=c + P @ F.T, Q=Q, eye=attr(P, k, a), rest=P * 1.0 + (0, 5 if side == "l" else -5, 0))
    t = np.concatenate([np.linspace(np.arcsin(iris / r), .75, 26), np.linspace(.75, np.pi, 24)[1:]])
    rows = np.stack([r * np.cos(t), np.maximum(r * np.sin(t), 1e-4)], 1)
    rows[0, 0] -= .008
    put("white", rows, lambda P, k, a: np.stack([1 - (t[k] - t[0]) / (np.pi * .5 - t[0]), P[:, 1] * (-1 if side == "l" else 1), P[:, 2]], 1))
    q = np.linspace(iris * 1.02, 1e-4, 26)
    put("cornea", np.stack([xc + np.sqrt(rc * rc - q * q), q], 1), lambda P, k, a: np.stack([q[k] / iris, 0 * a, 0 * a], 1))
    q = np.linspace(iris * 1.03, pupil, 40)
    x = xl - .035 - .055 * ((q - pupil) / (iris - pupil)) * 0 + .02 * np.cos((q - pupil) / (iris - pupil) * np.pi * .5) - .045
    s = (q - pupil) / (iris * 1.0 - pupil)
    put("iris", np.stack([x, q], 1), lambda P, k, a: np.stack([np.cos(a), np.sin(a), s[k]], 1))
    put("pupil", np.array([[x[-1] - .02, pupil * 1.15], [x[-1] - .03, 1e-4]]), lambda P, k, a: np.stack([a * 0, a * 0, a * 0], 1))
    return out
