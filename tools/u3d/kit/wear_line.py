"""Uniforms of Europe and the Americas 1715-1865: skirted coats, coatees, jackets, dolman and pelisse, kurtka, tunics, frock coats, waistcoats, breeches, trousers, belts, epaulettes. See GUIDE_line.md.
o = Outfit(Body()); legs = breeches(o, "white"); c = coatee(o, "madder", facing="blue", lace="white"); crossbelts(o); o.dress(f)      # single garments
wear(o, "union infantry")                                                                                                             # a whole man
Colours: names from DYE, "#rrggbb", or a finished material text. Widths in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py.
o.worn (0 parade .. 1 rags) rules wear, dirt, creases and tears of everything put on afterwards."""
import functools, inspect
import numpy as np
import bpy
from . import mat
from mathutils.bvhtree import BVHTree
from .core import *
from .skin import neighbours, spread, step
from .garment import Z, lin, thicken, hull2
from .drape import clip, rims, crisp
RNG = np.random.default_rng
UP = np.array([0, 0, 1.0])
LIGHT = .34                                                      # share of the triangles of the big garments that is kept
DYE = dict(scarlet="#8f1f1d", madder="#7b2a22", red="#86241f", crimson="#661c28", raspberry="#7c2a42", rose="#ab646a", pink="#ab6b62", orange="#ab5a26", aurora="#b86636",
           blue="#1f2a49", navy="#181e2f", prussian="#1a233b", royal="#263c72", cornflower="#466496", sky="#728799", light="#6484a4", kersey="#62768b",
           green="#263f2d", rifle="#1a261d", chasseur="#1f382b", grass="#3c5d38", white="#cfc7b3", cream="#cbbe9e", buff="#c4a26c", chamois="#c79f5c", straw="#ccb67d", yellow="#caa036", lemon="#d6bd58",
           natural="#c3b697", black="#1a191b", grey="#76746e", pearl="#a4a29a", pike="#8d9699", brown="#543a28", snuff="#6a4a30", tan="#94754f", butternut="#86673f", plum="#46293a")


# ================================================================ materials
def rgb(c):
    return mat.rgb(DYE.get(c, c))


def facecloth(name, c="#8a2c24", wear=.3, dirt=.3, seed=0, nap=1.0, **kw):
    """fulled woollen cloth: short nap, faded where the sun and the straps get at it, dusty hem"""
    n, c = mat.Net(name), mat.rgb(c)
    c = mat.toward(mat.shade(c, .94), (sum(c) / 3,) * 3, .15)      # dyes of the time are duller than our colours
    big, mid, fib = n.noise(.5, 4, .6, seed=seed), n.noise(3.0, 5, .62, dist=.5, seed=seed + 1), n.noise(34, 3, .8, seed=seed + 2)
    col = n.mix(n.ramp(big, .3, .7), mat.shade(c, .88), mat.shade(c, 1.10))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .42, .72), .20), col, mat.shade(c, .68))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(mid, .55, .30), wear * .20), col, mat.toward(mat.shade(c, 1.5), (.42, .38, .32), .30))
        e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .5), n.ramp(mid, .25, .6, .35, 1))
        col = n.mix(n.math("MULTIPLY", e, min(1, wear * 1.1)), col, mat.toward(mat.shade(c, 1.7), (.5, .46, .4), .30))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .55), .62), col, mat.shade(c, .38))
    col = n.mix(1.0, col, n.ramp(fib, .28, .72, 1 - .20 * nap, 1 + .20 * nap), "MULTIPLY")
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(fib, .38 * nap, .014)
    nm = n.bump(n.noise(3.4, 5, .6, vec=n.uv((1.0, 2.1)), dist=1.1), .30, .07, nm)
    return n.finish(col, .94, 0, nm, Sheen_Weight=.10, Sheen_Roughness=.5, Sheen_Tint=mat.toward(mat.shade(c, 1.3), (.7, .7, .7), .25), Specular_IOR_Level=.16)


def bullion(name, c="#c39a45", wear=.3, dirt=.3, seed=0, metal=.85, size=1.0, **kw):
    """lace woven of metal thread (metal=0: of worsted or silk)"""
    n, c = mat.Net(name), mat.rgb(c)
    a, b = n.wave(5.5 / size, n.uv(1.0, .785), "X", .3), n.wave(5.5 / size, n.uv(1.0, .785), "Y", .3)
    w = n.math("MULTIPLY", a, b)
    s = n.noise(4, 4, .6, seed=seed)
    col = n.mix(n.ramp(w, .05, .6), mat.shade(c, .45), c)
    col = n.mix(n.math("MULTIPLY", n.ramp(s, .4, .75), .25 + .4 * dirt), col, mat.shade(c, .42))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .5), .6), col, mat.shade(c, .3))
    return n.finish(col, .46 if metal else .8, metal, n.bump(w, .5, .02), Specular_IOR_Level=.4 if metal else .2)


def buffleather(name, c="#d8d1bf", wear=.35, dirt=.35, seed=0, **kw):
    """buff belts whitened with pipe clay: chalky, cracked where they bend, grey at the edges"""
    n, c = mat.Net(name), mat.rgb(c)
    big, sc = n.noise(1.3, 5, .65, seed=seed), n.noise(6, 6, .8, dist=1.4, seed=seed + 2)
    col = n.mix(n.ramp(big, .3, .7), mat.shade(c, .80), mat.shade(c, 1.06))
    col = n.mix(n.math("MULTIPLY", n.ramp(sc, .52, .74), .25 + .5 * wear), col, mat.toward(mat.shade(c, .6), (.30, .22, .13), .45))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .05, .5), wear), col, mat.toward(mat.shade(c, .62), (.33, .24, .15), .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .5), .6), col, mat.shade(c, .35))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(sc, .30, .035)
    nm = n.bump(n.noise(45, 3, .7, seed=seed), .25, .01, nm)
    return n.finish(col, .86, 0, nm, Specular_IOR_Level=.22)


OWN = dict(facecloth=facecloth, bullion=bullion, buffleather=buffleather)


def stuff(text):
    """makes mat.py know a description of one of the kinds above"""
    w = text.split()
    if w[0] not in OWN or text in mat.DEFINED:
        return text
    c, kw = [x for x in w[1:] if x[0] == "#"], {}
    for x in w[1:]:
        if "=" in x:
            k, v = x.split("=", 1)
            kw[k] = float(v)

    def build(nm):
        old = bpy.data.materials.get(nm)
        if old:                                                 # an empty one left by a modifier
            old.name = "old"
        m = OWN[w[0]](nm, **({"c": c[0]} if c else {}), **kw)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    return mat.define(text, build)


def worn(o):
    return getattr(o, "worn", .3)


def cl(c, o=None, kind="facecloth"):
    """the material text of a colour name, "#rrggbb" or a finished text, as worn as the man is"""
    if c is None:
        return None
    if " " not in c and (c in DYE or c[0] == "#"):
        c = kind + " " + DYE.get(c, c)
    w = worn(o) if o is not None else .3
    if " #" in c and "wear=" not in c and c.split()[0] not in mat.M:
        c += " wear=%.2g dirt=%.2g" % (.15 + .55 * w, .08 + .75 * w)
    return stuff(c)


LACES = dict(gold="bullion #c0963f", silver="bullion #b9b7b0", brass="brass", white="bullion #dcd6c6 metal=0", yellow="bullion #cda238 metal=0")


def lacecloth(c, o=None):
    """lace, braid and cord: gold, silver = metal thread; every other colour = worsted"""
    if c is None:
        return None
    if c in LACES:
        return stuff(LACES[c])
    return stuff("bullion %s metal=0" % DYE.get(c, c)) if " " not in c else stuff(c)


def tone(text, f=.7):
    """the same cloth, darker or lighter"""
    w = text.split()
    for i, x in enumerate(w):
        if x[0] == "#":
            w[i] = "#" + "".join("%02x" % int(max(0, min(255, int(x[k:k + 2], 16) * f))) for k in (1, 3, 5))
    return stuff(" ".join(w))


# ================================================================ creases, linings, seams
def soft(x, y, seed=0, wrap=0):
    """smooth noise, -1..1; wrap: period in x (whole number)"""
    G = RNG(seed).uniform(-1, 1, (64, 64))
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    f, g = x - i, y - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    at = lambda a, b: G[(a % wrap if wrap else a) % 64, b % 64]
    return (at(i, j) * (1 - f) + at(i + 1, j) * f) * (1 - g) + (at(i, j + 1) * (1 - f) + at(i + 1, j + 1) * f) * g


def fold(x, sharp=.8):
    """round folds, one per unit of x, with narrow valleys"""
    return np.abs(np.sin(np.pi * x)) ** sharp


def bell(x, w):
    return np.exp(-(x / w) ** 2)


def lengths(ax):
    l1, l2 = np.linalg.norm(ax[1] - ax[0]), np.linalg.norm(ax[2] - ax[1])
    return l1, l2, l1 + l2


def crumple(o, c, k=1.0, seed=0, elbow=1.0, cuff=1.0, waist=1.0, pits=1.0, zw=8.1, pleat=None):
    """creases of wear on a coat, jacket or shirt before it is put on: elbows, forearms, armpits, waist. k: strength; pleat = (angle, width in degrees, folds, depth cm, z top): pressed pleats in the skirts"""
    p = c.part
    B = p.at["base"]
    arm, d = o.b.arm(B), np.zeros(len(B))
    l1, l2, L = lengths(o.arm_axis())
    t, a, r = o.limb_place(B, "arm")
    s, ar = t * L, np.radians(a)
    for sd in (1, -1):
        m = B[:, 1] * sd > 0
        q = seed + (3 if sd > 0 else 40)
        w = step(arm, .45, .9) * m
        if w.max() > 0:
            e = bell(s - l1, .85) * (.18 + .82 * ((1 + np.cos(ar - .3)) / 2) ** 1.3)
            x = (s - l1) * 1.75 + .42 * np.sin(ar + .5) + .5 * soft(a / 70 + 9, s * 1.1, q)
            d += w * e * fold(x) * (.62 + .38 * soft(a / 50 + 9, s * 1.6, q + 1)) * .75 * elbow
            e = step(s, l1 - .1, l1 + .5) * (1 - .55 * step(s, L - .7, L - .2))
            x = s * 1.5 + a / 360 * sd + .55 * soft(a / 60 + 9, s * 1.2, q + 2)
            d += w * e * fold(x) * np.clip(.42 + .6 * soft(a / 55 + 9, s * .9, q + 3), 0, 1) * .42 * cuff
            x = s * 1.1 - a / 300 * sd + .5 * soft(a / 80 + 9, s, q + 4)
            d += w * step(s, .35, 1.0) * (1 - step(s, l1 - .6, l1)) * fold(x) * np.clip(.35 + .6 * soft(a / 70 + 9, s, q + 5), 0, 1) * .30
        w = (1 - step(arm, .15, .7)) * m
        for px, back in ((.45, 0), (-.55, 1)):                  # drag lines out of the armpits
            y, z = np.abs(B[:, 1]) - 1.30, B[:, 2] - 9.35
            rr, ph = np.hypot(y, z), np.arctan2(z, -y)
            on = step((B[:, 0] - .05) * (1, -1)[back], 0, .5)
            x = ph * 2.1 + .5 * soft(rr * 2.2, ph * 1.2 + 9, q + 6 + back)
            d += w * on * bell(rr - .42, .42) * fold(x) * np.clip(.5 + .6 * soft(ph * 2 + 9, rr * 2, q + 8 + back), 0, 1) * .34 * pits
    an, z = o.angle(B), B[:, 2]
    w = 1 - step(arm, .1, .5)
    e = bell(z - zw - .12, .42) * (.10 + .90 * np.clip(np.sin(np.radians(np.abs(an) * .62)), 0, 1) ** 1.5)
    x = (z - zw) * 2.4 + .5 * soft(an / 24 + 9, z * 1.5, seed + 11) + .25 * np.sin(np.radians(an * 2))
    d += w * e * fold(x) * np.clip(.5 + .6 * soft(an / 20 + 9, z * 2, seed + 12), 0, 1) * .42 * waist
    d += (soft(B[:, 1] * 1.9 + 9, z * 1.3 + 9, seed + 13) * .5 + soft(B[:, 1] * 3.6 + 9 + B[:, 0], z * 2.6 + 9, seed + 14) * .28 + .5) * .16
    if pleat:
        for a0, wd, n, dp, zt in (pleat if hasattr(pleat[0], "__len__") else [pleat]):
            u = (np.abs(an) - a0) / wd + .5
            f = np.where((u > 0) & (u < 1), (u * n) % 1, 0)
            saw = np.where(f < .78, f / .78, (1 - f) / .22) * np.clip(np.minimum(u, 1 - u) * 5, 0, 1)
            d += w * saw * dp / max(k, .3) * np.clip((zt - z) / .25, 0, 1) * (.45 + .55 * np.clip((zt - z) / 2.2, 0, 1))
    p.v = p.v + p.normals() * (d * k * CM)[:, None]
    return c


def crumple_legs(o, c, k=1.0, seed=0, knee=1.0, crotch=1.0, ankle=1.0, loose=.6):
    """creases of breeches and trousers: crotch, seat, knees, and the break over the shoe"""
    p = c.part
    B = p.at["base"]
    l1, l2, L = lengths(o.leg_axis())
    t, a, r = o.limb_place(B, "leg")
    s, ar, d, z = t * L, np.radians(a), np.zeros(len(B)), B[:, 2]
    low = step(z, 6.5, 5.7)
    end = s[low > .9].max() if (low > .9).any() else L
    for sd in (1, -1):
        m = B[:, 1] * sd > 0
        q = seed + (5 if sd > 0 else 50)
        back = (1 - np.cos(ar)) / 2
        e = bell(s - l1 - .05, .50) * back ** 1.4 + bell(s - l1 + .62, .40) * (1 - back) ** 1.6 * .60 + bell(s - l1 - .55, .3) * (1 - back) ** 1.6 * .35
        x = (s - l1) * 2.0 + .45 * np.sin(ar) + .5 * soft(a / 70 + 9, s * 1.2, q)
        d += m * low * e * fold(x) * (.6 + .4 * soft(a / 50 + 9, s * 1.5, q + 1)) * .70 * knee
        x = s * 1.15 + a / 330 * sd + .6 * soft(a / 70 + 9, s, q + 2)
        d += m * low * fold(x) * np.clip(.25 + .7 * soft(a / 60 + 9, s * .8, q + 3), 0, 1) * .40 * loose
        if end > l1 + 1.6:
            x = (end - s) * 2.0 + .35 * np.sin(ar + 1) + .45 * soft(a / 60 + 9, s * 1.4, q + 4)
            d += m * step(s, end - 1.25, end - .25) * fold(x) * np.clip(.6 + .5 * soft(a / 45 + 9, s * 2, q + 5), 0, 1) * .85 * ankle
        for x0, y0, z0, bk in ((.9, .12, 6.15, 0), (-.7, .10, 6.05, 1)):
            y, h = np.abs(B[:, 1]) - y0, z - z0
            rr, ph = np.hypot(y, h), np.arctan2(h, y)
            on = step((B[:, 0] - .2) * (1, -1)[bk], 0, .5)
            x = ph * 2.3 + .5 * soft(rr * 1.8 + 9, ph * 1.3 + 9, q + 6 + bk)
            d += m * on * bell(rr - .55, .55) * fold(x) * np.clip(.55 + .5 * soft(ph * 2 + 9, rr * 2, q + 8 + bk), 0, 1) * .50 * crotch
    d += (soft(B[:, 1] * 2.1 + 9, z * 1.2 + 9, seed + 13) * .6 + .5) * .14
    p.v = p.v + p.normals() * (d * k * CM)[:, None]
    return c


def calm(p, keep=.12):
    """coats, vests and collars sit on the breast and do not turn with the head"""
    for b in ("Head", "Neck"):
        if b in p.w:
            x = p.w[b] * (1 - keep)
            p.w[b] = p.w[b] - x
            p.w["Ribcage"] = p.w.get("Ribcage", 0) + x
    return p


def close(o, label, m, z, **k):
    """a quick vest close to the trunk"""
    c = o.tight(label, m, "trunk", z=z, **k)
    calm(c.part), calm(o.layers[-1]["part"])
    return c


def press(o, c, label="shirt", deep=.3):
    """clothes with that label stay under c instead of poking through it"""
    t = c._tree()[0] if False else BVHTree.FromPolygons(c.part.v.tolist(), [q.tolist() for q in c.part.faces()])
    for l in o.layers:
        if l["label"] != label or l["part"] is o.layers[-1]["part"]:
            continue
        p = l["part"] = l["part"].copy()
        for i, q in enumerate(p.v):
            h = t.find_nearest(q, 3.5 * CM)
            if h[0] is None:
                continue
            d, n = np.array(q) - np.array(h[0]), np.array(h[1])
            u = d @ n
            if u > -deep * CM and np.linalg.norm(d - n * u) < .5 * CM:
                p.v[i] = np.array(h[0]) - n * deep * CM
    return c


def ragged(o, k, hem=None, end=None, limb="arm", holes=(), seed=0):
    """cut for torn clothes (k 0..1): uneven, slit edges at the height hem and at the share end of the limbs, and holes [(place, cm)]"""
    G = RNG(seed)
    A, D = G.uniform(-180, 180, 9), G.uniform(.4, 1, 9)
    H = [(np.array(q), r * CM) for q, r in holes]

    def bite(a, q):
        d = 2.2 * k * (.5 + .5 * soft(a / 15 + 30, 0 * a + q, seed, 24)) + .7 * k * soft(a / 4 + 90, 0 * a + q, seed + 1, 90)
        x = np.abs((a[..., None] - A - q * 77 + 180) % 360 - 180)
        return (d + (np.clip(1 - x / (2.0 + 2.5 * k), 0, 1) * D * 9 * k).max(-1)) * CM

    def f(P):
        on, out = o.is_arm(P), np.full(len(P), -1.0)
        if hem is not None:
            out = np.where(on, out, hem + bite(o.angle(P), 0) - P[:, 2])
        if end is not None:
            t, a, r = o.limb_place(P, limb)
            L = lengths(o.arm_axis() if limb == "arm" else o.leg_axis())[2]
            w = on if limb == "arm" else (P[:, 2] < 5.5) & ~on
            out = np.where(w, np.maximum(out, (t - end) * L + bite(a, 3 + (P[:, 1] > 0))), out)
        for q, r in H:
            d = P - q
            e = np.arctan2(d[:, 2], d[:, 1] + d[:, 0])
            out = np.maximum(out, r * (1 + .25 * np.sin(3 * e + q[0] * 9) + .15 * np.sin(7 * e)) - np.linalg.norm(d * (1, 1, .75), axis=1))
        return out
    return f


def put_on(o, c, lining=None, cover=True, follow=.8, soft_=True):
    """what Outfit.wear does, with a lining of another colour inside and skirts that follow the legs only by the share follow"""
    B = c.part.at["base"]
    if soft_:
        c.part.at["skirt"] = np.ones(len(B))
    p = calm(o.weights(c.part, at=B, smooth=5))
    if soft_:                                                   # weights() looks at the draped heights; blend the two legs here
        for b in ("Leg", "Shin", "Foot", "Toe1"):
            for sd in "LR":
                if sd + b in p.w:
                    x = p.w[sd + b] * (1 - follow) * step(B[:, 2], 6.9, 6.2)
                    p.w[sd + b] = p.w[sd + b] - x
                    p.w["Pelvis"] = p.w.get("Pelvis", 0) + x
        p.at.pop("skirt")
    c.part = p
    s = thicken(p, c.thick)
    if lining and rims(p):
        near = np.zeros(len(p.v))
        near[np.concatenate(rims(p))] = 1
        n = int((np.minimum.reduceat((spread(neighbours(p), near, 9) > 1e-5)[p.lv], p.fs[:-1])).sum())
        f = np.zeros(len(s.fs) - 1, bool)
        f[len(p.fs) - 1:len(p.fs) - 1 + n] = True
        s = s.mat(lining, f)
    face = p.copy()
    face.v = p.v + p.normals() * c.thick
    o.layer(s.decimate(LIGHT) if LIGHT < 1 else s, c.label, c, cover, face)
    return c


def around(o, c, a, z):
    """places on the shell of c round the trunk and its skirts: angles a, heights z"""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
    tree, r_ = c._tree()[0], np.radians(a.ravel())
    xf, xb, yw = o.girth(z.ravel())
    out, R = np.zeros((a.size, 3)), np.full(a.size, np.nan)
    M = np.stack([(xf + xb) / 2, 0 * xf, z.ravel()], 1)
    D = np.stack([np.cos(r_), np.sin(r_), 0 * r_], 1)
    for i in range(a.size):
        h = tree.ray_cast(M[i], D[i], 5)
        if h[0] is not None:
            R[i] = h[3]
    bad = np.isnan(R)
    if bad.any():
        R[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], R[~bad]) if (~bad).any() else 1.6
    out = M + D * R[:, None]
    for i in np.nonzero(bad)[0]:
        out[i] = tree.find_nearest(out[i])[0]
    return out.reshape(a.shape + (3,))


def on_leg(o, c, t, a, side=1):
    """places on a leg of c: share t of the way (0 hip, 1 ankle), degrees a (0 front, 90 outer side)"""
    A = o.leg_axis()
    l1, l2, L = lengths(A)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
    s = t.ravel() * L
    d = np.where((s < l1)[:, None], (A[1] - A[0]) / l1, (A[2] - A[1]) / l2)
    k = np.where((s < l1)[:, None], A[0] + (A[1] - A[0]) / l1 * s[:, None], A[1] + (A[2] - A[1]) / l2 * (s - l1)[:, None])
    x = np.cross(d, (1.0, 0, 0))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x *= np.where(x[:, 1:2] < 0, -1, 1)
    f = np.cross(x, d)
    f *= np.where(f[:, :1] < 0, -1, 1)
    e = (f * np.cos(a.ravel())[:, None] + x * np.sin(a.ravel())[:, None]) * (1, side, 1)
    tree, k = c._tree()[0], k * (1, side, 1)
    out = []
    for m, v in zip(k, e):
        h = tree.ray_cast(m + v * 1.6, -v, 1.6)
        out.append(h[0] if h[0] is not None else tree.find_nearest(m + v * .7)[0])
    return np.array(out, float).reshape(t.shape + (3,))


def ontop(o, c, x, y):
    """places on the shell of c seen from above (shoulders)"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    tree = c._tree()[0]
    out = [tree.ray_cast((a, b, 13), (0, 0, -1), 5)[0] for a, b in zip(x.ravel(), y.ravel())]
    return np.array([q if q is not None else tree.find_nearest((a, b, 10.8))[0] for q, a, b in zip(out, x.ravel(), y.ravel())], float).reshape(x.shape + (3,))


def seam(o, c, B, m=None, w=.30, t=.05):
    """a seam along places B: a fine ridge with its shadow"""
    return o.lace(c, B, m or tone(c.part.mats[0], .62), w, t, 0.0, label=c.label + "_seams")


def seams(o, c, style="1800", bottom=8.05, sleeve=True):
    """the seams a tailor needs: back (1720: straight, 1800: narrow diamond), shoulders, sleeves"""
    w = dict([("1720", 1.05), ("1800", .52)]).get(style, .8)
    z = np.linspace(10.75, bottom, 22)
    seam(o, c, o.front(c, 0 * z, z, True))
    z = np.linspace(9.75, bottom, 16)
    u = np.linspace(0, 1, 16)
    for s in (1, -1):
        seam(o, c, o.front(c, s * (1.22 - (1.22 - w) * np.sin(u * np.pi / 2) ** .8), z, True))
        y = np.linspace(.62, 1.52, 9)
        seam(o, c, ontop(o, c, -.12 - .22 * (y - .62), s * y))
        if sleeve:
            t = np.linspace(.10, .86, 24)
            seam(o, c, o.on_arm(c, t, 158 + 14 * np.sin(t * 3), s))


def piece(o, c, B, m, lift=.10, thick=.24, pipe=None, pw=.34, sides="", label=None, **kw):
    """a stiff piece of cloth sewn on c over a grid of places B (rows, columns, 3); piping along sides: b first row, t last row, l first column, r last column, in one line in the order given"""
    q = o.panel(c, B, m, lift, thick, label or c.label + "_trim", **kw)
    if pipe:
        e = dict(b=B[0], t=B[-1], l=B[:, 0], r=B[:, -1])
        line = []
        for s in sides.split("+") if "+" in sides else [sides]:
            P = None
            for x in s:
                E = e[x]
                if P is None:
                    P = E if len(s) == 1 or min(np.linalg.norm(E[-1] - e[s[1]][i]) for i in (0, -1)) < min(np.linalg.norm(E[0] - e[s[1]][i]) for i in (0, -1)) + 1e-6 else E[::-1]
                else:
                    E = E if np.linalg.norm(P[-1] - E[0]) < np.linalg.norm(P[-1] - E[-1]) else E[::-1]
                    P = np.concatenate([P, E[1:]])
            o.lace(c, P, pipe, pw, .20, lift + thick * .55, label=(label or c.label + "_trim"))
    return q


def overlay(o, c, fn, m, lift=.2, thick=.25, flare=0.0, label=None, pipe=None, pw=.34, cover=False, only=None):
    """a second layer cut out of the garment c itself, where fn(places on the shell) < 0: turnbacks, yokes, capes, leather. It has all the folds of c. flare: cm it stands off more at its edge; piping goes along its rim (only: fn(points of the rim) -> bool)"""
    f = fn(c.part.at["base"])
    if not (f < 0).any():
        return None
    q = crisp(clip(c.part.copy(), f)) if (f > 0).any() else c.part.copy()
    n = q.normals()
    x = np.zeros(len(q.v))
    if flare:
        x = np.clip(1 + fn(q.at["base"]) / .8, 0, 1) ** 1.5 * flare
    q.v = q.v + n * (c.thick + (lift + x) * CM)[:, None] if np.ndim(x) and flare else q.v + n * (c.thick + lift * CM)
    s = thicken(q.mat(m) if len(q.mats) == 1 else q.mat(m, np.ones(len(q.mi), bool)), thick * CM, 5)
    o.layer(s, label or c.label + "_trim", None, cover, False)
    if pipe:
        n = q.normals()
        for l in rims(q):
            if len(l) < 8:
                continue
            P = q.v[l] + n[l] * thick * .6 * CM
            ok = np.ones(len(l), bool) if only is None else only(q.at["base"][l])
            if ok.sum() < 4:
                continue
            closed = ok.all() and np.linalg.norm(P[0] - P[-1]) < .4
            if not closed:
                k = np.argmin(ok) if not ok.all() else 0
                P, ok = np.roll(P, -k, 0), np.roll(ok, -k)
                P = P[ok]
            for _ in range(2):
                P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
            g = tube(P[::2] if len(P) > 24 else P, pw * .5 * CM, 6, pipe, caps=not closed, closed=closed)
            g.w = o._from(c, g.v)
            o.layer(g, label or c.label + "_trim", None, False, False)
    return q


# ================================================================ stiff pieces: collars and cuffs
def ribbon(P, N, m, w=1.0, t=.12):
    """flat braid along points P with outward normals N"""
    P, N = np.asarray(P, float), np.array(N, float)
    T = np.gradient(P, axis=0)
    S = np.cross(N, T)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    w, t = w * CM / 2, t * CM
    g = grid(np.stack([P - S * w, P - S * w * .75 + N * t, P + S * w * .75 + N * t, P + S * w], 1), mat=m)
    return g if (g.normals() * np.repeat(N, 4, 0)).sum() > 0 else g.flip()


def knobs(P, N, m="brass", r=.8, kind="dome"):
    """buttons at points P: dome, ball, flat (with a rim), ring (flat with a sunk middle)"""
    pr = dict(dome=[(r * .8, 0), (r, .14 * r), (r * .95, .34 * r), (r * .62, .56 * r), (0, .66 * r)], ball=[(r * .5, 0), (r * .95, .45 * r), (r, .8 * r), (r * .75, 1.3 * r), (0, 1.55 * r)],
              flat=[(r, 0), (r, .2 * r), (r * .9, .28 * r), (r * .8, .2 * r), (0, .24 * r)], ring=[(r, 0), (r, .24 * r), (r * .86, .32 * r), (r * .7, .16 * r), (0, .14 * r)])[kind]
    q, out = lathe(pr, 12, m).scale(CM), []
    for p, n in zip(np.atleast_2d(P), np.atleast_2d(N)):
        f = frame(n, UP)
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p
        out.append(q.xf(a))
    return out


class Sheet:
    """a stiff curved piece (collar, cuff): fn(u, v) -> points. Patches, braid and buttons can be laid on it: u along it (cm, or degrees round the arm), v up (cm)"""

    def __init__(self, o, fn, out, weigh, label, eps=(.05, .05)):
        self.o, self.fn, self.out, self.weigh, self.label, self.eps = o, fn, out, weigh, label, eps

    def at(self, u, v, lift=0.0):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        a, b = self.eps
        n = np.cross(self.fn(u + a, v) - self.fn(u - a, v), self.fn(u, v + b) - self.fn(u, v - b))
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        n = n * np.where((n * self.out(u, v)).sum(-1, keepdims=True) < 0, -1, 1)
        return self.fn(u, v) + n * (np.ones(u.shape) * lift)[..., None] * CM, n

    def put(self, g):
        g = self.weigh(g)
        self.o.layer(g, self.label, None, False, False)
        return g

    def patch(self, u, v, m, lift=.12, thick=.2, wrap=False):
        """u, v: arrays of the columns and rows, or full grids (rows, columns)"""
        U, V = np.meshgrid(u, v) if np.ndim(u) == 1 else (u, v)
        P, n = self.at(U, V, lift)
        g = grid(P, wrap=wrap, mat=m)
        g = g if (g.normals() * n.reshape(-1, 3)).sum() > 0 else g.flip()
        return self.put(thicken(g, thick * CM, 0))

    def line(self, uv, m, w=.34, thick=.2, lift=.2, step_=.5, smooth_=False):
        uv = np.asarray(uv, float)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.fn(uv[:, 0], uv[:, 1]), axis=0), axis=1) / CM)])
        s = np.unique(np.concatenate([np.linspace(0, d[-1], max(3, int(d[-1] / step_))), d]))
        P, n = self.at(np.interp(s, d, uv[:, 0]), np.interp(s, d, uv[:, 1]), lift)
        return self.put(ribbon(P, n, m, w, thick))

    def buttons(self, uv, m="brass", r=.8, lift=.3, kind="dome"):
        uv = np.asarray(uv, float).reshape(-1, 2)
        P, n = self.at(uv[:, 0], uv[:, 1], lift)
        out = []
        for q in knobs(P, n, m, r, kind):
            w = self.weigh(q)
            out.append(q.skin({b: float(x.mean()) for b, x in w.w.items() if x.mean() > .02}))
        self.o.layer(join(out), self.label, None, False, False)


def neckring(o, c, m=48):
    """the neck edge of c as radius and height at angles round the neck, evened out"""
    P = c.edge("neck")[0]
    q = P - np.array([.17, 0, 0])
    a = np.arctan2(q[:, 1], q[:, 0])
    k = np.argsort(a)
    a, r, z = a[k], np.hypot(q[k, 0], q[k, 1]), q[k, 2]
    t = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    ext = lambda y: np.interp(t, np.concatenate([a - 2 * np.pi, a, a + 2 * np.pi]), np.tile(y, 3))
    H = np.stack([f(j * t) for j in range(4) for f in (np.cos, np.sin)][:1] + [f(j * t) for j in range(1, 4) for f in (np.cos, np.sin)], 1)
    cr, cz = np.linalg.lstsq(H, ext(r), rcond=None)[0], np.linalg.lstsq(H, ext(z), rcond=None)[0]
    base = lambda x: np.stack([np.ones_like(x)] + [f(j * x) for j in range(1, 4) for f in (np.cos, np.sin)], -1)
    return (lambda x: base(x) @ cr), (lambda x: base(x) @ cz)


def necksize(o, ease=.9):
    """radius of the neck plus ease (cm) as fn(angle, z), measured on body and stock"""
    zs, an = np.linspace(10.8, 11.75, 12), np.linspace(-np.pi, np.pi, 37)
    R = np.zeros((12, 37))
    r = np.linspace(.95, .30, 40)
    for i, z in enumerate(zs):
        cx = .17 + (min(z, 11.35) - 10.95) * .30
        Q = np.stack([cx + r[None] * np.cos(an)[:, None], r[None] * np.sin(an)[:, None], np.full((37, 40), min(z, 11.35))], -1)
        f = o.b.field(Q.reshape(-1, 3)).reshape(37, 40)
        R[i] = r[np.argmax(f < 0, 1)]
    R = R + ease * CM

    def fn(a, z):
        i = np.clip((z - zs[0]) / (zs[1] - zs[0]), 0, 10.999)
        j = ((a + np.pi) % (2 * np.pi)) / (2 * np.pi) * 36
        i0, j0 = i.astype(int), np.minimum(j.astype(int), 35)
        f, g = i - i0, j - j0
        return (R[i0, j0] * (1 - f) + R[i0 + 1, j0] * f) * (1 - g) + (R[i0, j0 + 1] * (1 - f) + R[i0 + 1, j0 + 1] * f) * g
    return fn


def stand(o, c, height=5.0, m=None, front=None, gap=(.3, .9), ease=1.1, thick=.34, pipe=None, pw=.34, lace=None, lw=1.2, patch=None, bars=None, corner=0.0, lining=None, button=None, label=None):
    """standing collar. height, front: cm at the back and at the front; gap: half the opening at its foot and top; ease: cm of air round the neck at the top;
    pipe: piping; lace: edging of width lw; patch = (cloth, cm) coloured ends; bars = (lace, cm, number): Litzen; corner: cm its front corners are rounded. Returns the Sheet (u: cm from the right front end round the back)"""
    r0, z0 = neckring(o, c)
    rn = necksize(o, ease)
    hb, hf = height, front if front is not None else height * .88
    R = float(r0(np.array([0.0]))[0]) / CM
    size = 2 * np.pi * R * .97

    def fn(u, v):
        x = u / size                                            # 0 right front end .. 1 left front end
        q = np.clip(v / hb, -.2, 1.1)
        g = np.radians(np.degrees(np.arcsin(np.clip((gap[0] + (gap[1] - gap[0]) * np.clip(q, 0, 1)) / R, -.6, .8))))
        a = -g - (2 * np.pi - 2 * g) * x
        h = hb + (hf - hb) * ((1 + np.cos(a)) / 2) ** 1.4
        if corner:
            e = np.minimum(u, size - u)
            h = h - corner * (1 - np.sqrt(np.clip(1 - (1 - np.clip(e / corner, 0, 1)) ** 2, 0, 1)))
        z = z0(a) + np.clip(q, -.2, 1.1) * h * CM
        k = np.clip(q, 0, 1.1) ** .75
        r = r0(a) * (1 - k) + rn(a, z) * k - .10 * CM * (q < 0)
        cx = .17 + np.clip(z - 10.95, 0, .5) * .30 * k
        return np.stack([cx + r * np.cos(a), r * np.sin(a), z], -1)

    def out(u, v):
        P = fn(u, v)
        return (P - np.array([.22, 0, 0])) * (1, 1, 0)

    def weigh(p):
        q = p.v - np.array([.2, 0, 0])
        at = np.concatenate([q[:, :2] * 1.25 + (.2, 0), np.full((len(q), 1), 10.9)], 1)
        g = calm(o.weights(p, at=at, smooth=2), 0)
        x = np.clip((p.v[:, 2] - z0(np.arctan2(q[:, 1], q[:, 0]))) / (hb * CM), 0, 1) * .26
        for b in g.w:
            g.w[b] = g.w[b] * (1 - x)
        g.w["Neck"] = g.w.get("Neck", 0) + x
        return g
    s = Sheet(o, fn, out, weigh, label or c.label + "_collar")
    s.size, s.height = size, hb
    m = m or c.part.mats[0]
    us, vs = np.linspace(0, size, 52), np.linspace(-.08 * hb, hb, 7)
    U, V = np.meshgrid(us, vs)
    P = fn(U, V)
    g = grid(P, mat=m)
    g = g if (g.normals() * out(U, V).reshape(-1, 3)).sum() > 0 else g.flip()
    q = thicken(g, thick * CM, 0)
    if lining:
        f = np.zeros(len(q.fs) - 1, bool)
        f[len(g.fs) - 1:2 * (len(g.fs) - 1)] = True
        q = q.mat(lining, f)
    s.put(q)
    t = thick
    if patch:
        k = patch[1]
        for a in ((0, k), (size - k, size)):
            s.patch(np.linspace(a[0], a[1], 8), np.linspace(0, hb, 5), patch[0], t - .05, .16)
        t += .10
    if bars:
        n = bars[2] if len(bars) > 2 else 2
        for i in range(n):
            y = hb * (i + 1) / (n + 1) * .94
            for a, b in ((.4, bars[1]), (size - .4, size - bars[1])):
                s.line([(a, y), ((a + b) / 2, y), (b, y)], bars[0], min(1.5, hb / n * .62), .12, t)
    if lace:
        e = lw / 2 + .1
        s.line([(e, 0), (e, hb - e)] + [(x, hb - e) for x in np.linspace(e, size - e, 24)] + [(size - e, 0)], lace, lw, .12, t)
    if pipe:
        s.line([(0, 0), (.02, hb * .5), (0, hb)] + [(x, hb) for x in np.linspace(.4, size - .4, 40)] + [(size, hb), (size - .02, hb * .5), (size, 0)], pipe, pw, .26, t - .22)
    if button:
        s.buttons([(1.2, hb * .5), (size - 1.2, hb * .5)], button, .7, t)
    return s


def sleeve(o, c, side=1, reach=20.0):
    """the end of a sleeve, evened out: place(u degrees, v cm up from the end, lift cm) -> points"""
    A = o.arm_axis()
    l1, l2, L = lengths(A)
    B = c.part.at["base"]
    m = (o.b.arm(B) > .5) & (B[:, 1] * side > 0)
    end = np.percentile(o.limb_place(B[m])[0], 99.3)
    vs, an = np.linspace(.6, reach, 18), np.arange(0, 360, 15.0)
    P = c.at(o.on_arm(c, end - vs[:, None] * CM / L, an[None], side), 0)[0].reshape(18, 24, 3)
    d = (A[2] - A[1]) / l2
    x = np.cross(d, (1.0, 0, 0))
    x /= np.linalg.norm(x)
    x = x if x[1] > 0 else -x
    f = np.cross(x, d)
    f = f if f[0] > 0 else -f
    x, f, d = x * (1, side, 1), f * (1, side, 1), d * (1, side, 1)
    C = P.mean(1)
    C = np.stack([np.polyval(np.polyfit(vs, C[:, k], 2), vs) for k in range(3)], 1)
    q = P - C[:, None]
    r = np.hypot(q @ f, q @ x)
    a = np.radians(an)
    H = np.stack([np.ones(24), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], 1)
    K = np.linalg.lstsq(H, r.T, rcond=None)[0].T
    K[:, 0] += np.maximum((r - K @ H.T).max(1), 0) * .5
    k = np.array([.25, .5, .25])
    for _ in range(3):
        K = np.stack([np.convolve(np.pad(K[:, j], 1, "edge"), k, "valid") for j in range(5)], 1)

    def place(u, v, lift=0.0):
        u, v = np.broadcast_arrays(np.radians(np.asarray(u, float)), np.asarray(v, float))
        h = np.stack([np.ones(u.shape), np.cos(u), np.sin(u), np.cos(2 * u), np.sin(2 * u)], -1)
        w = np.clip(v, vs[0], vs[-1])
        R = sum(np.interp(w, vs, K[:, j]) * h[..., j] for j in range(5)) + c.thick + np.asarray(lift) * CM
        cc = np.stack([np.interp(w, vs, C[:, j]) for j in range(3)], -1) - d * ((v - w) * CM)[..., None]
        return cc + (f * np.cos(u)[..., None] + x * np.sin(u)[..., None]) * R[..., None]
    place.out = lambda u, v: f * np.cos(np.radians(u))[..., None] + x * np.sin(np.radians(u))[..., None]
    place.r = float(K[:6, 0].mean()) / CM
    return place


def cuffs(o, c, kind="round", height=9.0, m=None, out=.45, flare=.45, pipe=None, pw=.34, lace=None, lw=1.2, dip=0.0, slit=None, flap=None, buttons=0, button="brass", br=.8, bars=None, thick=None, open_=25, label=None):
    """cuffs of every date. kind round | boot (deep and wide, 1720-60) | slash or brandenburg (upright flap with buttons) | swedish (two buttons along the top) | pointed | turned (only the piping of a plain sleeve)
    height cm; out, flare: how far it stands off at the hand and more above; dip: height of the point; slit: angle where it is open (width open_ degrees); flap = dict(m, w, h, at, buttons, pipe, scallop);
    lace: edging; bars = dict(m, n, length, w, kind): loops on the cuff. Returns the Sheets (u: degrees, 90 = outer side; v: cm)"""
    d = dict(boot=dict(height=max(height, 13), out=.9, flare=1.7), pointed=dict(dip=dip or 6.5), swedish=dict(buttons=buttons or 2), turned=dict(out=.0, flare=0.0)).get(kind, {})
    height, out, flare, dip, buttons = (d.get(k, v) for k, v in (("height", height), ("out", out), ("flare", flare), ("dip", dip), ("buttons", buttons)))
    if kind in ("slash", "brandenburg") and flap is None:
        flap = {}
    base = m or c.part.mats[0]
    th, sheets = (c.thick / CM if thick is None else thick), []
    for side in (1, -1):
        S = sleeve(o, c, side)
        top = lambda u: height + dip * np.maximum(0, 1 - np.abs((u - 95 + 180) % 360 - 180) / 75) ** 1.15
        stand_ = lambda u, v: np.where(v <= top(u), out + flare * np.clip(v / height, 0, 1.4), 0.0)
        fn = lambda u, v, S=S, k=stand_: S(u, v, k(u, v))
        sh = Sheet(o, fn, S.out, lambda p: _from(o, c, p), label or c.label + "_cuffs", (1.0, .05))
        sh.side, sh.top, sh.r = side, top, S.r
        if kind != "turned":
            n = 40
            u = np.linspace(0, 360, n, endpoint=False) if slit is None else np.linspace(slit + open_ / 2, slit + 360 - open_ / 2, n)
            v = np.linspace(0, 1, 7)[:, None] * top(u)[None]
            v[0] = -.25
            U = np.repeat(u[None], 7, 0)
            P = fn(U, v)
            P[0] = P[0] * .5 + S(U[0], v[0], -.2) * .5
            g = grid(P, wrap=slit is None, mat=base)
            g = g if (g.normals() * S.out(U, v).reshape(-1, 3)).sum() > 0 else g.flip()
            sh.put(thicken(g, th * CM, 0))
        else:
            th = .02
        U = np.linspace(0, 360, 41) if slit is None else np.linspace(slit + open_ / 2, slit + 360 - open_ / 2, 41)
        if lace:
            sh.line(np.stack([U, top(U) - lw / 2 - .1], 1), lace, lw, .12, th)
        if pipe:
            sh.line(np.stack([U, top(U) - .1], 1), pipe, pw, .26, th - .2)
        if buttons and not flap:
            a = 90 + (np.arange(buttons) - (buttons - 1) / 2) * (3.4 / sh.r * 57.3)
            sh.buttons(np.stack([a, np.full(buttons, height - 1.6)], 1), button, br, th)
        if bars:
            b = {**dict(m="white", n=4, length=height - 2.4, w=1.0, kind="square", at=95, pitch=2.9, button=button), **bars}
            for i in range(b["n"]):
                a = b["at"] + (i - (b["n"] - 1) / 2) * b["pitch"] / sh.r * 57.3
                O = LOOP[b["kind"]](b["length"], b["pitch"] * .72, b["w"]) if b["kind"] != "bar" else np.array([(0, 0), (b["length"], 0)])
                sh.line([(a + y / sh.r * 57.3, .9 + x) for x, y in O], lacecloth(b["m"]), b["w"] if b["kind"] != "bar" else b["w"] * 1.6, .10, th)
                if b["button"]:
                    sh.buttons([(a, .9 + b["length"] * .72)], b["button"], br * .92, th + .1)
        if flap is not None:
            q = {**dict(m=base, w=5.0, h=height + 2.0, at=100, buttons=3, pipe=pipe, scallop=.35, v0=.6, bars=None), **flap}
            v = np.linspace(q["v0"], q["v0"] + q["h"], 13)
            x = np.linspace(-1, 1, 7)
            w = q["w"] / 2 * (1 + q["scallop"] * .5 * (np.abs(np.sin(np.linspace(0, 3, 13) * np.pi)) - .5))
            Uf = q["at"] + x[None] * w[:, None] / sh.r * 57.3
            V = np.repeat(v[:, None], 7, 1)
            lift = np.interp(V, [height - .4, height + 1.6], [out + flare + th + .1, .25])
            lift = np.where(V <= height, out + flare * V / height + th + .10, lift)
            sf = Sheet(o, lambda u, v, S=S: S(u, v, np.where(v <= height, out + flare * v / height + th + .08, np.interp(v, [height, height + 1.8], [out + flare + th + .08, .22]))), S.out, sh.weigh, sh.label, (1.0, .05))
            sf.patch(Uf, V, q["m"], 0, .22)
            if q["pipe"]:
                sf.line([(Uf[i, 0], v[i]) for i in range(13)] + [(Uf[-1, i], v[-1]) for i in range(1, 7)] + [(Uf[i, -1], v[i]) for i in range(12, -1, -1)] + [(Uf[0, i], v[0]) for i in range(5, -1, -1)], q["pipe"], pw, .22, .08)
            k = q["buttons"]
            at = [(q["at"], q["v0"] + q["h"] * (i + .5) / k) for i in range(k)]
            if q["bars"]:
                for a, z in at:
                    sf.line([(a - q["w"] * .40 / sh.r * 57.3, z), (a + q["w"] * .40 / sh.r * 57.3, z)], lacecloth(q["bars"]), 1.3, .1, .22)
            if k:
                sf.buttons(at, button, br, .22)
            sh.flap = sf
        sheets.append(sh)
    return sheets


def _from(o, c, p):
    p = p.copy()
    p.w = o._from(c, p.v)
    return p


# outlines of lace loops: (length, height, width of the lace) -> points (along, across) in cm, from the button outwards and back
LOOP = dict(square=lambda l, h, w: [(0, -h / 2 + w / 2), (l - w / 2, -h / 2 + w / 2), (l - w / 2, h / 2 - w / 2), (0, h / 2 - w / 2)],
            pointed=lambda l, h, w: [(0, -h / 2 + w / 2), (l - h * .45, -h / 2 + w / 2), (l, 0), (l - h * .45, h / 2 - w / 2), (0, h / 2 - w / 2)],
            bastion=lambda l, h, w: [(0, -h / 2 + w / 2), (l - h * .62, -h / 2 + w / 2), (l - h * .50, -h * .62), (l, 0), (l - h * .50, h * .62), (l - h * .62, h / 2 - w / 2), (0, h / 2 - w / 2)],
            round=lambda l, h, w: [(0, -h / 2 + w / 2)] + [(l - h / 2 + np.sin(a) * h / 2, -np.cos(a) * (h - w) / 2) for a in np.linspace(0, np.pi, 7)] + [(0, h / 2 - w / 2)])


# ================================================================ fronts, shoulders, skirts
def placket(o, c, z0, z1, m=None, y=-2.0, w=9.0, pipe=None, pw=.34, lift=.14, holes=()):
    """front edge of a buttoned coat: the man's left side laps over, its edge at y (cm). holes = heights of buttonholes"""
    n, x = max(6, int((Z(z1) - Z(z0)) / .12)), np.linspace(0, 1, 9)
    zs = np.linspace(Z(z0), Z(z1), n)
    B = o.front(c, (y + x ** 1.3 * w)[None] * CM, zs[:, None])
    m = m or c.part.mats[0]
    o.panel(c, B, m, np.tile(lift - x * (lift + .45), n), .24, c.label + "_trim")
    if pipe:
        o.lace(c, B[:, 0], pipe, pw, .2, lift + .06, label=c.label + "_trim")
    for z in holes:
        o.lace(c, o.front(c, np.linspace(.5, 2.7, 4) * CM, z + 0 * np.arange(4)), tone(m, .5), .28, .05, lift + .20, label=c.label + "_trim")


def plastron(o, c, m, top=10.0, waist=5.5, z=(8.0, 10.42), pipe=None, pw=.34, buttons=7, button="brass", br=.85, scallop=.0, lift=.12, drop=1.2, lace=None):
    """a closed breast in another colour (lapels buttoned across): half widths top and waist (cm), scallop: waves of its sides (cm)"""
    z0, z1 = Z(z[0]), Z(z[1])
    n = max(16, int((z1 - z0) / .10))
    t, x = np.linspace(0, 1, n), np.linspace(-1, 1, 21)
    w = waist + (top - waist) * step(t, -.05, .92) + scallop * (np.abs(np.sin(t * np.pi * max(buttons - 1, 1))) - .5)
    Y = x[None] * w[:, None]
    H = z0 + (z1 - z0) * t[:, None] - (drop * CM * np.abs(x[None]) ** 2.2) * t[:, None] ** 6
    B = o.front(c, Y * CM, H)
    piece(o, c, B, m, lift, .26, pipe, pw, "ltr")
    if lace:
        for s in (1, -1):
            o.lace(c, o.front(c, s * (w - 1.0) * CM, z0 + (z1 - z0) * t * .985), lace, 1.2, .1, lift + .24, label=c.label + "_lace")
    if buttons:
        k = np.linspace(.035, .94, buttons)
        ww = np.interp(k, t, w) - 1.5
        for s in (1, -1):
            o.buttons(c, o.front(c, s * ww * CM, z0 + (z1 - z0) * k), button, br, lift + .3)
    c.breast = lambda zz: np.interp(zz, z0 + (z1 - z0) * t, w)


def lapels(o, c, m, inner=None, outer=((8.05, 6.0), (9.2, 8.0), (10.35, 9.5)), z=(8.05, 10.45), rise=2.0, pipe=None, pw=.34, lace=None, lw=1.2, loops=None, buttons=7, button="brass", br=.95, lift=.12, scallop=0.0):
    """lapels buttoned back on an open or hooked front. outer = [(height, cm from the middle), ...] of the outer edge, inner likewise (default: the edge of the coat); rise: cm the upper edge climbs towards the neck;
    loops = dict(kind, m, length, h, w): lace round the buttonholes"""
    z0, z1 = Z(z[0]), Z(z[1])
    n = max(16, int((z1 - z0) / .10))
    t, u = np.linspace(0, 1, n), np.linspace(0, 1, 9)
    zz = z0 + (z1 - z0) * t
    a = lin(zz, inner) if inner else front_gap(c, zz) / CM + .15
    b = lin(zz, outer) + scallop * (np.abs(np.sin(t * np.pi * max(buttons - 1, 1))) - .5)
    for s in (1, -1):
        Y = a[:, None] * (1 - u) + b[:, None] * u
        H = zz[:, None] + (rise * CM * (1 - u))[None] * t[:, None] ** 4
        B = o.front(c, s * Y * CM, H)
        piece(o, c, B, m, lift, .26, pipe, pw, "rt" if not lace else "rt")
        if lace:
            q = o.front(c, s * np.concatenate([b - lw * .5 - .1, (Y[-1] - .4)[::-1][1:]]) * CM, np.concatenate([zz, (H[-1] - (lw * .5 + .1) * CM)[::-1][1:]]) - np.concatenate([(t > .98) * lw * .5 * CM, 0 * u[1:]]))
            o.lace(c, q, lace, lw, .1, lift + .24, label=c.label + "_lace")
        if buttons:
            k = np.linspace(.04, .93, buttons)
            y = np.interp(k, t, b) - 1.7
            if loops:
                L = {**dict(kind="square", m="white", length=6.0, h=2.4, w=.8), **loops}
                for y1, h, g in zip(y, z0 + (z1 - z0) * k, np.interp(k, t, a)):
                    chest_loop(o, c, s * y1, h, -s * min(L["length"], y1 - g - .3), L["kind"], L["m"], L["h"], L["w"], lift + .25)
            o.buttons(c, o.front(c, s * y * CM, z0 + (z1 - z0) * k), button, br, lift + .3)


def front_gap(c, z):
    """half the opening of the front at heights z (units)"""
    f = c.cuts.get("front")
    if f is None:
        return np.zeros(len(z))
    x = np.linspace(0, 1.6, 160)
    return np.array([x[np.argmax(f(np.stack([x * 0 + 1.5, x, x * 0 + h], 1)) < 0)] for h in z])


def chest_loop(o, c, y, z, length, kind="square", m="white", h=2.6, w=.95, lift=.12, line=None, back=False, thick=.1):
    """one lace loop round a buttonhole: from (y cm, z) sideways by length cm (negative: to the right). kind: bar square pointed bastion round; line: thin coloured stripe on it"""
    s, l = np.sign(length), abs(length)
    O = np.array([(0, 0), (l, 0)] if kind == "bar" else LOOP[kind](l, h, w), float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(O, axis=0), axis=1))])
    k = np.unique(np.concatenate([np.linspace(0, d[-1], max(3, int(d[-1] / .9))), d]))
    u, v = np.interp(k, d, O[:, 0]), np.interp(k, d, O[:, 1])
    B = o.front(c, (y + s * u) * CM, z + v * CM, back)
    P, N = c.at(B, c.thick + lift * CM)
    ww = w * 1.7 if kind == "bar" else w
    for q, r, e in ((m, ww, 0), (line, .22, thick * .9)):
        if q:
            g = ribbon(P + N * e * CM, N, lacecloth(q, o), r, thick)
            g.w = o._from(c, g.v)
            o.layer(g, c.label + "_lace", None, False, False)


def loops(o, c, zs, length=(9.0, 7.0), kind="square", m="white", y=.9, sides=(1, -1), **kw):
    """a ladder of lace loops across the breast at the heights zs; length: at the top and at the bottom; y: cm from the middle where they begin"""
    zs = np.asarray(zs, float)
    L = np.interp(zs, [zs.min(), zs.max()], [np.atleast_1d(length)[-1], np.atleast_1d(length)[0]])
    for z, l in zip(zs, L):
        for s in sides:
            chest_loop(o, c, s * y, z, s * l, kind, m, **kw)


def even_rows(z0, z1, n, pairs=False):
    """n heights from top z0 to bottom z1, evenly or in pairs"""
    if not pairs:
        return np.linspace(Z(z0), Z(z1), n)
    k = n // 2
    a = np.linspace(Z(z0), Z(z1), k * 3 - 1)
    return np.concatenate([a[0::3], a[1::3]])


def straps(o, c, m=None, pipe=None, w=(4.6, 5.4), point="round", button="brass", y=(.80, 1.70), lift=.30, x=-.02, lace=None, sides=(1, -1), label="straps", br=.75):
    """cloth shoulder straps from the sleeve seam to the collar. w: width at the collar and at the seam; point: round | pointed | square end"""
    n, k = 15, 7
    t, u = np.linspace(0, 1, n), np.linspace(-1, 1, k)
    ww = np.interp(t, [0, 1], [w[1], w[0]]) / 2
    for s in sides:
        yy = np.repeat((y[1] + (y[0] - y[1]) * t)[:, None], k, 1)
        e = dict(round=1 - np.sqrt(np.clip(1 - u ** 2, 0, 1)), pointed=np.abs(u), square=0 * u)[point]
        yy = yy + (e[None] * ww[-1] * .8 * CM) * (t[:, None] ** 3)
        B = ontop(o, c, x + (u[None] * ww[:, None]) * CM, s * yy)
        piece(o, c, B, m or c.part.mats[0], lift, .26, pipe, .34, "ltr", label)
        if lace:
            o.lace(c, np.concatenate([B[:-1, 1], B[-2, 1:-1], B[-2::-1, -2]]), lace, .9, .1, lift + .24, label=label)
        if button:
            o.buttons(c, ontop(o, c, [x], [s * (y[0] + 1.5 * CM)]), button, br, lift + .25, label=label)


def shoulderline(o, s, x0=0.0, y0=.70, y1=1.74, slope=-.62):
    """the line over the shoulder that stiff things follow: fn(t cm, across cm, up cm) -> points; T = cm to the shoulder point"""
    y = np.linspace(y0, y1, 24)
    z = []
    for a in y:
        h = [o.env.tree.ray_cast((x0 + b, s * a, 13), (0, 0, -1), 5)[0] for b in (-.15, 0, .15)]
        z.append(max(q[2] for q in h if q is not None))
    z = np.convolve(np.pad(z, 4, "edge"), np.ones(9) / 9, "valid")
    z = np.interp(y, y, z)
    e = np.linspace(0, 1.3, 14)[1:]
    q = max(min((z[-1] - z[-4]) / (y[-1] - y[-4]), -.25), slope)
    Y, H = np.concatenate([y, y1 + e / np.hypot(1, q)]), np.concatenate([z, z[-1] + q * e / np.hypot(1, q)])
    for _ in range(4):
        H[1:-1] = np.maximum(H[1:-1], (H[:-2] + H[2:]) / 2)
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(Y), np.diff(H)))]) / CM
    ny, nz = np.gradient(H, d), -np.gradient(Y, d)
    k = np.hypot(ny, nz)
    ny, nz = -ny / k, -nz / k

    def fn(t, a, u):
        t, a, u = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float), np.asarray(u, float))
        g = lambda v: np.interp(t, d, v)
        return np.stack([x0 + a * CM, s * (g(Y) + g(ny) * u * CM), g(H) + g(nz) * u * CM], -1)
    return fn, float(np.interp(y1, Y, d))


def on_shoulder(o, p, s, arm=.38):
    """weights for stiff things on the shoulder: they follow the collar bone and, further out, the arm a little"""
    S = "L" if s > 0 else "R"
    k = step(np.abs(p.v[:, 1]), .75, 1.7)
    p = p.copy()
    p.w = {"Ribcage": .45 * (1 - k), S + "Shoulder": .55 + (.45 - arm) * k, S + "Arm": arm * k}
    return p


def epaulettes(o, kind="fringe", m="red", board=None, crescent=None, fringe=6.5, size=(4.6, 6.0), w=5.4, button="brass", sides=(1, -1), count=1.0, lift=.35, trim=None, seed=0, label="epaulettes"):
    """kind: fringe (worsted), bullion (thick officers' cords), contre (without fringe), scale (brass scales). m: colour name, gold, silver ...; board: colour of the strap; trim: its edging; crescent: colour of the pad; size: half length and half width of the pad (cm)"""
    lace = lacecloth(m, o)
    metal = kind == "scale"
    if metal:
        lace = m if m in mat.M else "brass"
    strap_ = cl(board, o) if board else lace
    pad = lacecloth(crescent, o) if crescent else lace
    rng = RNG(seed)
    for s in sides:
        fn, T = shoulderline(o, s)
        q = []
        if metal:
            n = 8
            for i in range(n):                                  # overlapping scales, each a curved half disc
                x0 = (T + 1.0) * i / n
                a = np.linspace(-np.pi / 2, np.pi / 2, 11)
                r = np.linspace(0, 1, 4)[:, None]
                ln = (T + 1.0) / n * 1.7
                q.append(thicken(grid(fn(x0 - .3 + r * ln * np.cos(a) ** .7, r * w / 2 * np.sin(a) * (.92 + .08 * i / n) + 0 * r, lift + .55 - .35 * r * np.cos(a) - .12 * (r * np.sin(a)) ** 2 * 3), mat=lace), .12 * CM, 0))
        else:
            t, u = np.linspace(.0, T + 1.0, 18), np.linspace(-1, 1, 9)
            ww = np.minimum(w / 2, np.sqrt(np.maximum(t + .3, 0)) * w * .36) * (1 + .10 * t / T)
            g = grid(fn(t[:, None], u[None] * ww[:, None], lift + .12 * (1 - u[None] ** 2)), mat=strap_)
            q.append(thicken(g if g.normals()[:, 2].mean() > 0 else g.flip(), .28 * CM, 0))
            if trim or board:
                e = fn(np.concatenate([t[::-1], t]), np.concatenate([-ww[::-1], ww]) * .90, lift + .32)
                nn = np.repeat(np.array([[0, 0, 1.0]]), len(e), 0)
                q.append(ribbon(e, nn, lacecloth(trim, o) if trim else lace, .9, .14))
        a, b = size
        c0, ph = T + a * .62, np.linspace(0, 2 * np.pi, 40, endpoint=False)
        rho = np.array([0, .3, .55, .75, .9, 1.0, 1.0])
        up = lift + np.array([.75, .73, .66, .54, .36, .12, -.25])
        P = fn(c0 + rho[:, None] * a * np.cos(ph), rho[:, None] * b * np.sin(ph), up[:, None] + 0 * ph)
        g = grid(P, wrap=True, mat=pad)
        q.append(g if g.normals()[:, 2].mean() > 0 else g.flip())
        f = np.linspace(-2.25, 2.25, 34)
        for k, (rr, th) in enumerate(((1.0, .52), (.80, .40), (.63, .28)) if not metal else ((1.0, .30),)):      # the crescent: twisted cords
            line = fn(c0 + rr * a * np.cos(f), rr * b * np.sin(f), lift + (.35 if k == 0 else .72 + .1 * k - .1))
            q.append(rope(line, th * CM, 3, None, 6, lace) if not metal else tube(line, th * CM, 7, lace))
        q = [on_shoulder(o, join(q), s)]
        if kind in ("fringe", "bullion"):
            thick = kind == "bullion"
            n = int((44 if thick else 74) * count)
            rows = 1 if thick else 2
            for j in range(rows):
                f = np.linspace(-1.95, 1.95, n) + rng.normal(0, .012, n)
                p0 = fn(c0 + a * np.cos(f), b * np.sin(f), lift - .05 - .15 * j)
                o_ = fn(c0 + (a + 1) * np.cos(f), (b + 1) * np.sin(f), lift - .05 - .15 * j) - p0
                o_[:, 2] = 0
                o_ /= np.linalg.norm(o_, axis=1, keepdims=True)
                l = fringe * CM * rng.uniform(.93, 1.03, n)[:, None]
                p1 = p0 + o_ * .45 * CM - UP * l * .30
                p2 = p0 + o_ * .35 * CM - UP * l
                p1, p2 = o.env.out(p1, .02 + .012 * j), o.env.out(p2, .02 + .012 * j)
                p2[:, :2] += rng.normal(0, .010, (n, 2))
                r = (.30 if thick else .15) * CM
                q.append(on_shoulder(o, join([tube(path([x, y, z], 5), [r * .8, r, r, r, r * .92], 5 if thick else 4, lace) for x, y, z in zip(p0, p1, p2)]), s, .55))
        if button:
            P = fn(np.array([1.6]), np.array([0.0]), np.array([lift + .4]))
            q.append(on_shoulder(o, join(knobs(P, [UP], button, .75)), s))
        o.layer(join(q), label, None, False, False)


def wings(o, c, m=None, lace=None, pipe=None, fringe=None, out=4.2, stripes=0, label="wings"):
    """the stiff crescents over the sleeve heads of flank companies and light troops; stripes: bars of lace across; fringe: colour of a short woollen fringe"""
    A = o.arm_axis()
    d = (A[1] - A[0]) / np.linalg.norm(A[1] - A[0])
    m = m or c.part.mats[0]
    for s in (1, -1):
        a = np.linspace(-20, 200, 34)
        P, N = c.at(o.on_arm(c, -.012, a, s), c.thick + .12 * CM)
        dd = d * (1, s, 1)
        w = out * np.clip(np.sin(np.radians((a + 20) / 220 * 180)), 0, 1) ** .6
        v = np.linspace(0, 1, 7)
        P1, N1 = c.at(o.on_arm(c, -.012 + v[:, None] * w[None] * CM / lengths(A)[2], a[None], s), c.thick)
        P1, N1 = P1.reshape(7, 34, 3), N1.reshape(7, 34, 3)
        V = P1 + N1 * ((.12 + (.25 + .55 * v[:, None] ** 1.6) * (w / out)[None]) * CM)[..., None]
        g = grid(V, mat=m)
        g = g if (g.normals() * N1.reshape(-1, 3)).sum() > 0 else g.flip()
        n = g.normals().reshape(7, 34, 3)
        q = [thicken(g, .3 * CM, 0)]
        if lace:
            L = lacecloth(lace, o)
            q.append(ribbon(V[-1] * .85 + V[-2] * .15 + n[-1] * .30 * CM, n[-1], L, 1.1, .12))
            q.append(ribbon(V[0] + n[0] * .30 * CM, n[0], L, 1.0, .12))
            for i in np.linspace(4, 29, stripes).astype(int) if stripes else ():
                q.append(ribbon(V[:, i] + n[:, i] * .30 * CM, n[:, i], L, 1.0, .1))
        if pipe:
            q.append(tube(V[-1] + n[-1] * .1 * CM, .2 * CM, 6, pipe))
        if fringe:
            f = lacecloth(fringe, o)
            for i in np.linspace(1, 32, 100):
                k = int(i)
                p, e = V[-1, k] * (1 - i + k) + V[-1, min(k + 1, 33)] * (i - k), n[-1, k] * .4 + dd * .6
                q.append(tube([p, p + e * .5 * CM - UP * .7 * CM, p + e * .6 * CM - UP * 2.8 * CM], [.14 * CM, .15 * CM, .1 * CM], 4, f))
        o.layer(on_shoulder(o, join(q), s, .78), label, None, False, False)


def turnbacks(o, c, m, top=8.0, hem=6.0, front=None, wf=(0.5, 8.0), wb=(0.3, 7.0), back=None, meet=None, pipe=None, lace=None, orn=None, lift=.10, thick=.22):
    """the skirts turned back to show the lining. front, back = angles of the skirt's front and back edge as [(height, angle), ...]; wf, wb: width (cm) of the turned part along the front and the back edge at top and hem,
    or meet = angle at the hem where both corners are hooked together (18th century); orn: button or ornament there (a material)"""
    zt, zh = Z(top), Z(hem)

    def fn(P):
        z, a = P[:, 2], np.abs(o.angle(P))
        xf, xb, yw = o.girth(z)
        R = (xf - xb + 2 * yw) / 4 * np.pi / 180
        k = np.clip((zt - z) / max(zt - zh, .1), 0, 1.1)
        f0, b0 = lin(z, front) if front else 0 * z, lin(z, back) if back else 0 * z + 180
        if meet:
            f1, b1 = lin(z, [(zh, meet - 1.5), (zt, lin(zt, front) if front else 0)]), lin(z, [(zh, meet + 1.5), (zt, 180)])
        else:
            f1, b1 = f0 + (wf[0] + (wf[1] - wf[0]) * k) * CM / R, b0 - (wb[0] + (wb[1] - wb[0]) * k) * CM / R
        f = np.maximum(np.minimum((a - f1) * R, (b1 - a) * R), z - zt)
        return np.where(o.is_arm(P) & (z > 7), 1, f)
    q = overlay(o, c, fn, m, lift, thick, pipe=pipe)
    if lace and q is not None:
        for l in rims(q):
            B = q.at["base"][l]
            ok = (np.abs(fn(B)) < .03) & (np.abs(B[:, 2] - zh) > .08) & (B[:, 2] < zt - .1)
            e = np.nonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))[0].reshape(-1, 2)
            for a, b in e:
                if b - a > 6:
                    o.lace(c, B[a:b:3], lace, 1.0, .1, lift + thick - .02, label=c.label + "_lace")
    if orn:
        z = zh + 2.4 * CM
        xf, xb, yw = o.girth(zh)
        R = (xf - xb + 2 * yw) / 4 * np.pi / 180 / CM
        a = meet or ((lin(z, front) if front else 0) + wf[1] / R + 180 - wb[1] / R) / 2
        o.buttons(c, around(o, c, [a, -a], [z, z]), orn, 1.1, lift + thick, label=c.label + "_buttons")
    return q


# ================================================================ legs
def _legs(o, label, color, fabric="broadcloth", crease=1.0, seed=0, stripe=None, areas=(), lining=None, knee=1.0, crotch=1.0, ankle=1.0, loose=.6, sides=True, torn=0, **k):
    m = cl(color, o)
    if torn:
        A, K = o.leg_axis()[0], o.leg_axis()[1]
        G = RNG(seed + 7)
        rag = ragged(o, torn, end=k.get("length", .97) - .01, limb="leg", seed=seed + 3, holes=[(K * (1, s, 1) + (.62, 0, G.uniform(-.1, .35)), G.uniform(2.2, 4) * torn) for s in ((1, -1) if torn > .5 else (1,))])
    ar = list(areas)
    if stripe:
        for q in (stripe if isinstance(stripe, list) else [stripe]):
            ar.append((o.stripe(q[1], "leg", q[2] if len(q) > 2 else 90), cl(q[0], o)))
    c = o.legs(label, m, fabric=fabric, wear=False, areas=ar, **k)
    if torn:
        c.part = clip(c.part, rag(c.part.at["base"]))
    crumple_legs(o, c, crease * (.8 + .6 * worn(o)), seed, knee, crotch, ankle, loose)
    put_on(o, c, lining, soft_=False)
    if sides and not stripe:
        t = np.linspace(.12, k.get("length", .97) - .015, 40)
        for s in (1, -1):
            seam(o, c, on_leg(o, c, t, 92, s))
    return c


def breeches(o, color="white", length=.555, ease=None, stuff_=None, knee="band", button="brass", fall=True, crease=1.0, tight=False, knots=None, piping=None, label="breeches", **k):
    """knee breeches. knee: band (with buttons on the outer side) | None (tucked into boots or gaiters); tight: riding or hussar cut; fall: flap in front with two buttons; knots: colour of Hungarian knots on the thighs, piping: of a cord down the outer seams"""
    e = ease or ({0: .9, .25: .6, .45: .5, .56: .4, .75: .3, 1: .3} if tight else {0: 1.7, .25: 1.2, .45: 1.0, .56: .4})
    k = {**dict(full=(1.02, 1.02) if tight else (1.04, 1.06), slack=1.01 if tight else 1.03, waist=8.25), **k}
    c = _legs(o, label, color, stuff_ or "broadcloth", crease, length=length, ease=e, loose=.25 if tight else .45, **k)
    m = c.part.mats[0]
    if fall:
        fallfront(o, c, button)
    for s in (1, -1):
        if knots:
            knotwork(o, c, "thigh", legplace(o, c, s, 5.75, 8), knots, .26, 1.05)
        if piping:
            cordline(o, c, on_leg(o, c, np.linspace(.03, length - .02, 34), 92, s), lacecloth(piping, o), .24)
    if knee == "band":
        for s, b in ((1, "LLeg"), (-1, "RLeg")):
            o.band(b, length - .008, 2.6, tone(m, .92), thick=.28, lift=.05, label=label + "_trim")
            t = length - np.array([.008, .035, .062, .089])
            o.buttons(c, on_leg(o, c, t, 96, s), button, .62, .25, label=label + "_buttons")
    return c


def fallfront(o, c, button="brass", w=9.0, z=(7.05, 8.12)):
    """the buttoned flap of breeches and trousers before 1845"""
    m = tone(c.part.mats[0], .6)
    zz = np.linspace(z[0], z[1], 12)
    for s in (1, -1):
        seam(o, c, o.front(c, s * w * CM * (.72 + .28 * np.linspace(0, 1, 12) ** .5), zz), m, .3, .06)
    seam(o, c, o.front(c, np.linspace(-w, w, 14) * CM, z[1]), m, .3, .06)
    o.buttons(c, o.front(c, np.array([-w + 1.3, w - 1.3]) * CM, z[1] - .10), button, .8, .15, label=c.label + "_buttons")


def trousers(o, color="grey", length=.985, cut="straight", stripe=None, stuff_=None, fall=False, crease=1.0, label="trousers", button="brass", **k):
    """long trousers. cut: tight (pantaloons, gaiter trousers) | straight (1810-65) | wide (Cossack, sailor) | peg (wide at the hip, narrow below); stripe = (colour, width cm[, angle]) or a list of them"""
    e = dict(tight={0: 1.4, .25: 1.2, .5: .9, .75: .7, 1: .7}, straight={0: 1.8, .25: 1.9, .5: 1.7, .75: 2.1, 1: 2.6}, wide={0: 2.8, .25: 4.0, .5: 4.6, .75: 5, 1: 5.4}, peg={0: 3.5, .25: 4.0, .5: 2.6, .75: 1.8, 1: 1.2})[cut]
    f = dict(tight=((1.03, 1.03), 1.03), straight=((1.04, 1.05), 1.02), wide=((1.08, 1.12), 1.02), peg=((1.10, 1.10), 1.04))[cut]
    c = _legs(o, label, color, stuff_ or "broadcloth", crease, length=length, stripe=stripe, loose=dict(tight=.25, straight=.6, wide=.7, peg=.6)[cut], ankle=dict(tight=.5, straight=1, wide=.8, peg=.9)[cut],
              **{**dict(ease=e, full=f[0], slack=f[1], waist=8.25, pins=("waist", "ends") if cut in ("tight", "peg") else ("waist",)), **k})
    if fall:
        fallfront(o, c, button)
    return c


# ================================================================ coats
TAILS = dict(short=(6.15, 72, 118), mid=(5.45, 74, 124), long=(4.75, 76, 128))


def tail_cut(o, bottom, hem, a0, a1, dip=0.0):
    """what is missing below the waist of a coatee: everything in front of a line from the angle a0 at the waist to a1 at the hem; dip: cm the front hangs lower"""
    def f(P):
        z, a = P[:, 2], np.abs(o.angle(P))
        xf, xb, yw = o.girth(z)
        return np.where(o.is_arm(P), -1, np.minimum(bottom - dip * CM * bell(a, 30) - z, (lin(z, [(hem, a1), (bottom, a0)]) - a) * (xf - xb + 2 * yw) / 4 * np.pi / 180))
    return f


def _coat(o, label, color, hem, crease=1.0, seed=0, lining=None, pleat=None, zw=8.1, seams_="1800", bottom=8.05, follow=.8, fabric="broadcloth", **k):
    torn = k.pop("torn", 0)
    k = {**dict(ease=dict(chest=1.2, waist=.7, hip=1.2), straight=0, sleeve=.985, arm=(1.0, 1.0, .6), full=(1.03, 1.05, 1.10), slack=(1.0, 1.05), neck=(7.4, 0)), **k}
    if torn:
        A = o.arm_axis()
        G = RNG(seed + 11)
        k["cuts"] = {**(k.get("cuts") or {}), "rag": ragged(o, torn, Z(hem), k["sleeve"] - .01, seed=seed, holes=[(A[1] * (1, s, 1) + (-.45, 0, G.uniform(-.1, .1)), G.uniform(1.8, 3.2) * torn) for s in (1, -1)] + [((G.choice([1.1, -.75]), G.uniform(-.8, .8), G.uniform(8.4, 9.4)), 1.6 * torn)])}
    c = o.top(label, cl(color, o), fabric=fabric, hem=hem, wear=False, **k)
    crumple(o, c, crease * (.8 + .6 * worn(o)), seed, pleat=pleat, zw=zw)
    put_on(o, c, cl(lining, o), follow=follow)
    if seams_:
        seams(o, c, seams_, bottom)
    c.hem, c.bottom = Z(hem), bottom
    return c


def collar_(o, c, q, m):
    """q: height in cm, or a dict for stand(); dict(fall=...) makes a turned-down collar"""
    if q is None:
        return None
    q = dict(height=q) if np.isscalar(q) else dict(q)
    mm = cl(q.pop("m", None), o) or m
    for k in ("pipe", "lining"):
        if q.get(k):
            q[k] = cl(q[k], o)
    if q.get("lace"):
        q["lace"] = lacecloth(q["lace"], o)
    if "fall" in q:
        return o.collar(c, q.pop("height", 3.0), mat=mm, **{k: v for k, v in q.items() if k not in ("pipe",)})
    if q.get("patch"):
        q["patch"] = (cl(q["patch"][0], o), q["patch"][1])
    if q.get("bars"):
        q["bars"] = (lacecloth(q["bars"][0], o),) + tuple(q["bars"][1:])
    return stand(o, c, m=mm, **q)


def cuff_(o, c, q, m, button):
    if q is None:
        return None
    q = dict(kind=q) if isinstance(q, str) else dict(q)
    q["m"] = cl(q.get("m"), o) or m
    for k in ("pipe",):
        if q.get(k):
            q[k] = cl(q[k], o)
    if q.get("lace"):
        q["lace"] = lacecloth(q["lace"], o)
    if q.get("flap") is not None:
        f = dict(q["flap"])
        for k in ("m", "pipe"):
            if f.get(k):
                f[k] = cl(f[k], o)
        q["flap"] = f
    return cuffs(o, c, **{**dict(button=button), **q})


def shoulder_(o, c, q, m, button):
    """q: strap | wings | fringe ... or dict(kind=..., ...), or a list of them"""
    for x in (q if isinstance(q, list) else [q] if q else []):
        x = dict(kind=x) if isinstance(x, str) else dict(x)
        k = x.pop("kind")
        if k == "strap":
            x = {**dict(m=m, button=button), **x}
            x["m"], x["pipe"] = cl(x["m"], o), cl(x.get("pipe"), o)
            x["lace"] = lacecloth(x.get("lace"), o)
            straps(o, c, **x)
        elif k == "wings":
            x["m"], x["pipe"] = cl(x.get("m"), o), cl(x.get("pipe"), o)
            wings(o, c, **x)
        else:
            epaulettes(o, k, **{**dict(button=button), **x})


def laced(l):
    return dict(m=l) if isinstance(l, str) else dict(l) if l else None


def frontbands(o, c, z0, z1, m="yellow", w=3.0, line=None, lw=.7, gap=.25, lift=.12):
    """two bands of lace down a front closed with hooks, with a coloured stripe in each (line): heavy cavalry 1800-1860"""
    z = np.linspace(Z(z0), Z(z1), 30)
    for s in (1, -1):
        y = s * (gap + w / 2) * CM
        o.lace(c, o.front(c, y, z), lacecloth(m, o), w, .12, .30 if s < 0 else lift, label=c.label + "_lace")
        if line:
            o.lace(c, o.front(c, y, z), lacecloth(line, o), lw, .06, (.30 if s < 0 else lift) + .10, label=c.label + "_lace")


def coatee(o, color="madder", facing="blue", breast="single", tails="short", collar=None, cuff=None, lining="white", turn=True, pipe=None, lace=None, button="brass", buttons=10, br=.85, shoulder="strap", bottom=7.92, dip=0.0, back=True, edge=None, plast=None, label="coat", **k):
    """short-tailed coat of about 1795-1845.
    breast: single | double | plastron (lapels buttoned across, in the facing colour) | cutaway (lapels, open below the chest over the waistcoat, 1786-1811) | laced (hooks between two bands of lace, heavy cavalry; lace = dict(m, w, line))
    tails: none | short | mid | long | (hem height, front angle at the waist, at the hem); turn: turnbacks in the lining colour; lace = dict(m, kind, n, length, h, w, pairs, line): loops across the breast;
    collar: height or dict for stand(); cuff: name or dict for cuffs(); shoulder: strap, wings, fringe ... or dicts; edge, pipe: piping of the front and of collar, cuffs, lapels"""
    T = TAILS.get(tails, tails) if tails not in (None, "none") else None
    lace = laced(lace)
    P, F = cl(pipe, o), cl(facing, o)
    hem = T[0] if T else bottom - dip * CM - .02
    cut = {"tails": tail_cut(o, bottom, *T, dip)} if T else {}
    fr = dict(cutaway=[("neck", .5), (9.75, .3), (9.2, .9), (8.7, 3.0), (8.3, 5.2), (bottom, 7.0)]).get(breast)
    c = _coat(o, label, color, hem, lining=lining, cuts=cut, front=fr, vents=[(180, bottom - .03, 1.2)] if T else (), bottom=bottom + .05, flare=2.5 if T else 0, **k)
    m = c.part.mats[0]
    top = 10.62
    if breast == "single":
        z = even_rows(top - .10, bottom + .16, buttons, bool(lace and lace.get("pairs")))
        placket(o, c, bottom + .01, top, pipe=cl(edge, o), holes=() if lace else z)
        if lace:
            q = {k_: v for k_, v in lace.items() if k_ not in ("n", "pairs")}
            loops(o, c, z, y=1.0, lift=.40, **q)
        o.buttons(c, o.front(c, 0 * z, z), button, br, .40)
    elif breast == "double":
        z = even_rows(top - .32, bottom + .22, buttons)
        placket(o, c, bottom + .01, top - .05, y=-7.6, w=17, pipe=cl(edge, o))
        for s in (1, -1):
            o.buttons(c, o.front(c, s * np.linspace(7.2, 4.6, buttons) * CM, z), button, br, .30 if s < 0 else .12)
        if lace:
            for s in (1, -1):
                for y1, h in zip(np.linspace(7.2, 4.6, buttons), z):
                    chest_loop(o, c, s * y1, h, -s * (y1 - 1), lace.get("kind", "square"), lace.get("m", "white"), lace.get("h", 2.4), lace.get("w", .8), .28)
    elif breast == "plastron":
        plastron(o, c, F, pipe=P, buttons=buttons if buttons < 10 else 7, button=button, br=br, z=(bottom + .04, top - .22), **(plast or {}))
    elif breast == "laced":
        placket(o, c, bottom + .01, top, y=-.2, w=6)
        frontbands(o, c, bottom + .02, top - .02, **{**dict(m="yellow"), **{a: b for a, b in (lace or {}).items() if a in ("m", "w", "line", "lw")}})
    elif breast == "cutaway":
        lapels(o, c, F, z=(8.35, top - .12), outer=((8.35, 8.6), (8.8, 8.8), (9.5, 9.2), (10.4, 10.2)), pipe=P, buttons=buttons if buttons < 10 else 7, button=button, br=br, loops=lace, scallop=.4)
    if T and turn:
        turnbacks(o, c, cl(lining if turn is True else turn, o), bottom - .02, T[0], [(T[0], T[2]), (bottom, T[1])], pipe=P, orn=button)
    if back:
        o.buttons(c, o.front(c, np.array([-3.9, 3.9]) * CM, bottom + .02 * np.ones(2), True), button, br * 1.1, .1)
    collar_(o, c, {**dict(height=7.0, front=5.6, pipe=pipe), **(dict(height=collar) if np.isscalar(collar) else collar or {})}, F)
    cuff_(o, c, {**dict(pipe=pipe, out=.22, flare=.28), **(dict(kind=cuff) if isinstance(cuff, str) else cuff or dict(kind="round"))}, F, button)
    shoulder_(o, c, shoulder, m, button)
    o.proud = .5
    return c


# ================================================================ belts and neck
def stock(o, m="leather #17130f rough=.5", z=(10.88, 11.42), frill=False):
    """the stiff black stock round the neck, or a white cravat (a linen text); frill: shirt frill below it"""
    black = "leather" in m
    if frill:
        o.hang(0, 10.78, 13, 5.5, "linen #e4dfd2", folds=4, depth=1.1, grow=1.5, lift=.5, label="shirt", wave=.6)
    return o.neckcloth(z, m, folds=1 if black else 4, depth=.12 if black else .5, lift=.30, label="stock")


def taut(o, P, w, m, thick=.30, lift=.15, closed=True, plane=.55, label="belts", taper=None, grow=True, pull=26):
    """a strap pulled tight along points P round the body; plane 0..1: lies flat in its own plane instead of twisting with the cloth. Returns (part, points on its outside, normals)"""
    sh, t, g, w = o.core, thick * CM, lift * CM, w * CM
    Q = path(P, max(8, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .12)), closed)
    for _ in range(pull):
        q = (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) / 2
        if not closed:
            q[0], q[-1] = Q[0], Q[-1]
        Q = sh.out(Q + (q - Q) * .5, g)
    T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0) if closed else np.gradient(Q, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    c = Q.mean(0)
    e3 = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    F = np.cross(T, e3)
    F *= np.where((F * (Q - c)).sum(1, keepdims=True) < 0, -1, 1)
    N = sh.near(Q)[1]
    N = N * np.where((N * F).sum(1, keepdims=True) < -.2, -1, 1) * (1 - plane) + F * plane
    for _ in range(5):
        a, b = (np.roll(N, 1, 0), np.roll(N, -1, 0)) if closed else (np.concatenate([N[:1], N[:-1]]), np.concatenate([N[1:], N[-1:]]))
        N = N * .4 + (a + b) * .3
    N -= T * (N * T).sum(1, keepdims=True)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    S = np.cross(N, T)
    k = np.ones(len(Q)) if taper is None else np.interp(np.linspace(0, 1, len(Q)), *zip(*taper))
    l, r, mid = (np.clip(g - sh.near(Q + S * (w * x * k)[:, None])[2], 0, w * .8) for x in (-.5, .5, 0))
    up = np.maximum(mid - (l + r) / 2, 0)
    l, r = l + up, r + up
    for _ in range(4):
        f = (lambda x: x * .5 + (np.roll(x, 1) + np.roll(x, -1)) * .25) if closed else (lambda x: np.convolve(np.pad(x, 1, "edge"), (.25, .5, .25), "valid"))
        l, r = np.maximum(f(l), l * .6), np.maximum(f(r), r * .6)
    e = min(.3 * t, w * .2)
    prof = [(-w / 2, 0), (-w / 2, t * .55), (-w / 2 + e, t), (0, t * 1.08), (w / 2 - e, t), (w / 2, t * .55), (w / 2, 0)]
    rows = lambda pr: np.stack([Q + S * (x * k)[:, None] + N * (h + l * (.5 - x / w) + r * (.5 + x / w))[:, None] for x, h in pr], 1)
    p = grid(rows(prof), wrap=True, mat=m, wrap_rows=closed, caps=not closed)
    p = p if (p.normals()[3::7][:len(Q)] * N).sum() > 0 else p.flip()
    p = o.weights(p, smooth=2)
    top = False
    if grow:
        top = grid(rows([(-w / 2, t), (0, t), (w / 2, t)]), wrap_rows=closed)
        top = top if (top.normals() * np.repeat(N, 3, 0)).sum() > 0 else top.flip()
        top.w = {b: x[np.repeat(np.arange(len(Q)), 3) * 7 + 3] for b, x in p.w.items()}
    o.layer(p, label, None, False, top)
    return p, Q + N * (t + (l + r)[:, None] / 2), N


def slingpath(o, side=1, low=-95, z=6.75, over=.92):
    """the loop of a belt from one shoulder to the other hip"""
    lp, sp = o.spot(low, z)[0], np.array(o.core.near([[.05, over * side, 11.0]])[0][0])
    e1 = (sp - lp) / np.linalg.norm(sp - lp)
    e2 = np.array([1.0, 0, 0]) - e1 * e1[0]
    e2 /= np.linalg.norm(e2)
    c = (sp + lp) / 2
    c[0] = .2
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    D = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
    P = []
    for d in D:
        h = o.core.tree.ray_cast(c + d * 5, -d, 5)
        P.append(np.array(h[0]) if h[0] is not None else c + d)
    P = np.array(P) - c
    uv = hull2(np.stack([P @ e1, P @ e2], 1))
    return c + uv[:, :1] * e1 + uv[:, 1:] * e2


BELT = dict(white="buffleather", buff="buffleather #b8965e", natural="buffleather #a8814e", black="leather #17130f rough=.42 wear=.35", brown="leather #4a2f1c rough=.5 wear=.5", red="leather #6a1d18 rough=.45 wear=.4")


def beltcloth(o, m):
    m = BELT.get(m, m)
    if "=" not in m.replace("rough=", "") and m.split()[0] == "buffleather":
        m += "%s wear=%.2g dirt=%.2g" % ("" if "#" in m else " #cfc8b6", .15 + .5 * worn(o), .10 + .6 * worn(o))
    return stuff(m)


def crossbelt(o, side=1, low=-95, z=6.75, w=5.6, m="white", plate=None, stitch=True, lift=None, over=.92, label="crossbelt"):
    """shoulder belt over one shoulder (1 = left) to the other hip. m: white | buff | natural | black | brown or a material; plate: a Part from plate_() put where it crosses the breast. Returns (part, points, normals)"""
    m = beltcloth(o, m)
    q, P, N = taut(o, slingpath(o, side, low, z, over), w, m, lift=getattr(o, "proud", .15) if lift is None else lift, label=label)
    if stitch:
        edging(o, P, N, w, tone(m, .62) if "#" in m else m, label=label)
    if plate is not None:
        i = np.argmin(np.abs(P[:, 2] - 9.30) + 5 * (P[:, 0] < .3))
        o.put(plate, at=P[i] + N[i] * .02, lift=.05, upright=.15, label=label)
    return q, P, N


def edging(o, P, N, w, m, inset=.45, label="belts", r=.13):
    """a line of stitching along both edges of a strap"""
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    S = np.cross(N, T)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    n = len(P)
    if np.linalg.norm(P[0] - P[-1]) < .5:
        P, N, S = np.concatenate([P, P[:1]]), np.concatenate([N, N[:1]]), np.concatenate([S, S[:1]])
    g = join([ribbon(P + S * s * (w / 2 - inset) * CM + N * .01 * CM, N, m, r * 2, .07) for s in (1, -1)])
    o.layer(o.weights(g, smooth=2), label, None, False, False)


def crossbelts(o, m="white", plate=None, w=5.6, **k):
    """the two belts of the infantry: pouch on the right hip, bayonet on the left"""
    a = crossbelt(o, 1, -97, 6.8, w, m, **k)
    b = crossbelt(o, -1, 97, 6.9, w, m, plate=plate, **k)
    return a, b


# ================================================================ the skirted coat of 1715-1795
DATES = {1720: dict(hem=4.05, flare=15, full=1.30, waist=1.6, pleat=2.6, cuff=15), 1740: dict(hem=4.30, flare=12, full=1.25, waist=1.4, pleat=2.2, cuff=13), 1756: dict(hem=4.55, flare=10, full=1.20, waist=1.1, pleat=1.8, cuff=11),
         1775: dict(hem=4.85, flare=7, full=1.14, waist=.9, pleat=1.3, cuff=9), 1795: dict(hem=5.0, flare=4.5, full=1.08, waist=.7, pleat=.9, cuff=8)}


def of_date(date, key):
    return float(np.interp(date, list(DATES), [d[key] for d in DATES.values()]))


def pocketflap(o, c, a=60, z=7.15, w=15.0, h=6.5, points=3, m=None, pipe=None, lace=None, buttons=3, button="brass", br=.9, sides=(1, -1), lift=.15):
    """flap with a waved lower edge on the skirts; a: angle of its middle"""
    x, v = np.linspace(-1, 1, 19), np.linspace(0, 1, 6)
    d = h * (.80 + .20 * np.abs(np.cos(np.pi * (points - 1) / 2 * x)) ** .8) if points else h + 0 * x
    xf, xb, yw = o.girth(Z(z))
    R = (xf - xb + 2 * yw) / 4 / CM
    for s in sides:
        A = s * (a + np.degrees(x * w / 2 / R))
        B = around(o, c, np.repeat(A[None], 6, 0), Z(z) - v[:, None] * d[None] * CM)
        piece(o, c, B, m or c.part.mats[0], lift, .28, pipe, .34, "ltr" if 0 else "l+t+r")
        if lace:
            o.lace(c, np.concatenate([B[:, 1], B[-1, 2:-2] * .85 + B[-2, 2:-2] * .15, B[::-1, -2]]), lace, 1.1, .1, lift + .26, label=c.label + "_lace")
        if buttons:
            k = np.linspace(-.8, .8, buttons)
            o.buttons(c, around(o, c, s * (a + np.degrees(k * w / 2 / R)), Z(z) - (h * .72) * CM), button, br, lift + .3)


def coat(o, color="blue", facing="red", date=1756, breast="lapels", open_=1.0, collar=None, cuff=None, lining=None, turn=True, pipe=None, lace=None, button="brass", buttons=None, br=1.0, pockets=True, shoulder=None, skirts=True, edge=None, label="coat", crease=1.0, **k):
    """the full coat of 1715-1795, open over a waistcoat. date rules length, width of the skirts, pleats and cuffs.
    breast: lapels (buttoned back) | plain (buttons and buttonholes down the edge) | closed (buttoned to the waist); open_: 0 hooked together .. 1 well open;
    turn: skirts hooked back so that the lining shows (False: hanging, about 1715-40 and for officers); lace = dict(m, kind, n, length, h, w) round the buttonholes, or a colour for an edging (edge=)"""
    g = lambda q: of_date(date, q)
    lace = laced(lace)
    P, F, LL = cl(pipe, o), cl(facing, o), cl(lining or facing, o)
    hem, zb = k.pop("hem", g("hem")), 8.0
    w0 = [("neck", 1.2 + .8 * open_), (9.9, .4 + 2.4 * open_), (9.0, .5 + 3.6 * open_), (zb, 1.2 + 4.0 * open_)] if breast != "closed" else [("neck", .5), (9.6, .06), (zb, .3)]
    a0, a1 = 4 + 12 * open_, 48 + 6 * open_
    cut, vents = {}, [(180, 7.8, 15 if turn else 1.6)]
    if turn:
        cut["tails"] = tail_cut(o, zb, hem, a0, a1)
    else:
        w0 += [("hip", 3.0 + 3 * open_), (hem, 7 + 5 * open_)]
    pl = [(104, 44, 4 if date < 1770 else 3, g("pleat"), 7.95)] if not turn else [(108, 40, 3, g("pleat") * .8, 7.95)]
    c = _coat(o, label, color, hem, crease, lining=lining or facing, front=w0, cuts=cut, vents=vents, flare=g("flare"), pleat=pl, seams_="1720" if date < 1765 else "1800", zw=8.15,
              **{**dict(ease=dict(chest=1.7, waist=g("waist"), hip=2.2), full=(1.04, 1.07, g("full")), arm=(1.3, 1.5, 1.3), sleeve=.95, neck=(7.8, 0)), **k})
    m = c.part.mats[0]
    if turn:
        turnbacks(o, c, LL, 7.98, hem, [(hem, a1), (zb, a0)], meet=94, back=[(hem, 180 - np.degrees(15 * CM / 1.75)), (7.8, 180)], pipe=P, orn=button, lace=lacecloth(edge, o))
    n = buttons or (7 if breast == "lapels" else 11)
    L = dict(lace) if lace else None
    if breast == "lapels":
        lapels(o, c, F, pipe=P, buttons=n, button=button, br=br, loops=L, lace=lacecloth(edge, o), z=(zb + .1, 10.42), outer=((8.1, 7.0 + 3 * open_), (9.2, 8.8 + 2 * open_), (10.4, 10.6 + open_)))
    else:
        z = even_rows(10.42, zb + .05, n, bool(L and L.pop("pairs", 0))) if L is None or "n" not in L else even_rows(10.42, zb + .05, L.pop("n"), bool(L.pop("pairs", 0)))
        G = front_gap(c, z) / CM
        for s in (1, -1):
            if L:
                for y1, h in zip(G, z):
                    chest_loop(o, c, s * (y1 + 1.2), h, s * L.get("length", 8), **{q: v for q, v in L.items() if q != "length"})
            else:
                for y1, h in zip(G, z):
                    o.lace(c, o.front(c, s * (y1 + np.linspace(1.5, 6.0, 5)) * CM, h + 0 * np.arange(5)), tone(m, .55), .45, .08, .05, label=c.label + "_trim")
            if s < 0 or breast != "closed":
                o.buttons(c, o.front(c, s * (G + 1.4) * CM, z), button, br, .22)
        if edge:
            o.trim(c, "front", lacecloth(edge, o), 1.6, inset=.2)
    if edge and not turn:
        o.trim(c, "hem", lacecloth(edge, o), 1.6, inset=.2)
    if pockets:
        q = pockets if isinstance(pockets, dict) else {}
        pocketflap(o, c, **{**dict(a=64 if turn else 58, button=button, pipe=P, lace=lacecloth(edge, o), br=br), **q})
    o.buttons(c, around(o, c, [104, -104], [7.95, 7.95]), button, br * 1.1, .3)
    if collar is not False:
        q = dict(height=collar) if np.isscalar(collar) and collar is not None else collar
        collar_(o, c, q or (dict(height=2.5, front=2.2, gap=(2.5, 2.8), pipe=pipe) if date < 1765 else dict(height=3.2, fall=4.6, point=.8, open_=1.0)), F)
    cuff_(o, c, {**dict(pipe=pipe, lace=edge), **(dict(kind=cuff) if isinstance(cuff, str) else cuff or dict(kind="boot" if date < 1745 else "round", height=g("cuff"), out=.7, flare=.8, buttons=3))}, F, button)
    shoulder_(o, c, shoulder, m, button)
    o.proud = .5
    return c


def waistcoat(o, color="white", date=1775, buttons=10, button="brass", br=.75, flaps=True, lace=None, edge=None, sim=None, hem=None, vee=3.0, collar=None, label="waistcoat", crease=.8, **k):
    """date: 1720 (to the thigh) .. 1760 .. 1780 (two points at the hip) .. 1800 (straight, to the waist). sim: draped (needed when its skirts show, default before 1770), else close to the body and quick; vee: cm its neck is open"""
    m = cl(color, o)
    h = hem or float(np.interp(date, [1720, 1745, 1760, 1780, 1800], [4.6, 5.3, 5.9, 6.65, 7.75]))
    sim = date < 1770 if sim is None else sim
    k0 = 0 if date >= 1795 else float(np.interp(date, [1720, 1760, 1780], [4.0, 6.0, 9.0]))
    zc = 7.75
    slit = lambda P: np.where((P[:, 0] > .2) & (P[:, 2] < 9.9), np.where(P[:, 2] < zc, np.clip((zc - P[:, 2]) / max(zc - h, .2), 0, 1.3) * k0 * CM, -.3) - np.abs(P[:, 1]), -1)
    v_ = lambda P: np.where(P[:, 0] > .15, np.minimum((P[:, 2] - (10.75 - vee * CM)) * .8, vee * 1.2 * CM) - np.abs(P[:, 1]), -1)
    if sim:
        c = o.top(label, m, fabric="broadcloth", hem=h, sleeve=None, armhole=-1.0, ease=dict(chest=1.0, waist=.9, hip=1.4), straight=.1, flare=5 if date < 1750 else 3, full=(1.03, 1.05, 1.12), neck=(7.2, 0), cuts={"front": slit, "v": v_}, pins=("neck", "v", "armhole"), vents=[(180, 7.4, 2.0)], wear=False, **k)
        crumple(o, c, crease, 7, pits=.5)
        put_on(o, c)
    else:
        c = close(o, label, m, (h, 10.80), thick=.34, lift=.30, fabric="broadcloth", slits={"front": slit, "v": v_} if k0 else {"v": v_}, **k)
    press(o, c)
    n = c.part.mats[0]
    z0, z1 = zc + .02, 10.62 - vee * CM
    zz = np.linspace(z1, z0, buttons)
    placket(o, c, z0, z1 + .08, y=-1.4, w=6, holes=zz)
    o.buttons(c, o.front(c, 0 * zz, zz), button, br, .36)
    if lace:
        q = dict(m=lace) if isinstance(lace, str) else dict(lace)
        loops(o, c, zz, y=.8, lift=.40, **{**dict(kind="bar", length=(6, 6), w=.8), **q})
    if flaps and h < 7.4:
        zf = max(h + .75, 7.0) if date >= 1770 else 7.05
        for s in (1, -1):
            o.pocket(c, s * 9.5, zf, 11.5, .1, 5.0, m, button=None)
            o.buttons(c, o.front(c, s * np.array([5.5, 9.5, 13.0]) * CM, zf - 3.6 * CM), button, br, .85)
    if edge:
        e = lacecloth(edge, o)
        for x in ("front", "hem"):
            o.trim(c, x, e, 1.4, inset=.15)
        for s in (1, -1):
            o.lace(c, o.front(c, s * 1.6 * CM, np.linspace(z0, z1, 20)), e, 1.3, .1, .12)
    if collar:
        o.collar(c, collar, mat=n, open_=1.0)
    return c


# ================================================================ braid, knots, fur, fringes
def on_cloth(o, c, g, label=None):
    """binds a free part to the cloth below it and puts it on"""
    g = _from(o, c, g)
    o.layer(g, label or c.label + "_lace", None, False, False)
    return g


def cordline(o, c, B, m, r=.24, lift=.0, twist=False, closed=False, label=None):
    """a round cord sewn on along places B on the shell"""
    n = max(4, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / .075))
    P, N = c.at(path(B, n, closed), c.thick + (lift + r * .75) * CM)
    for _ in range(2):
        N[1:-1] = N[1:-1] * .5 + (N[:-2] + N[2:]) * .25
    g = rope(P, r * CM * .62, 3, None, 5, m) if twist else tube(P, r * CM, 6, m, closed=closed, caps=not closed)
    return on_cloth(o, c, g, label)


def braid(o, c, rows=13, z=(10.45, 8.15), width=(11.0, 6.0), m="white", columns=3, r=.26, gap=.95, ends="loop", button="brass", br=.75, kind="dome", rise=0.0, lift=.05):
    """hussar braid: rows of double cord across the breast, buttons in 3 or 5 columns (1: only the middle). width: half width (cm) at top and bottom; ends: loop | trefoil | none; rise: cm the ends are higher"""
    L = lacecloth(m, o)
    for t in np.linspace(0, 1, rows):
        h, w = Z(z[0]) + (Z(z[1]) - Z(z[0])) * t, width[0] + (width[1] - width[0]) * t
        y = np.linspace(-w, w, 21)
        up = rise * CM * (np.abs(y) / w) ** 1.5
        for d in (.5, -.5):
            cordline(o, c, o.front(c, y * CM, h + up + d * gap * CM), L, r, lift)
        for s in (1, -1):
            k = gap * .9
            if ends == "loop":
                a = np.linspace(-2.4, 2.4, 9)
                cordline(o, c, o.front(c, s * (w + k * .75 + k * np.cos(a)) * CM, h + up[-1] + k * 1.05 * np.sin(a) * CM), L, r, lift)
            elif ends == "trefoil":
                a = np.linspace(-2.6, 2.6, 25)
                q = k * (1.0 + .55 * np.cos(3 * a))
                cordline(o, c, o.front(c, s * (w + k * .9 + q * np.cos(a)) * CM, h + up[-1] + q * np.sin(a) * CM), L, r, lift)
        ys = dict([(0, []), (1, [0]), (3, [-w, 0, w]), (5, [-w, -w * .52, 0, w * .52, w])])[columns]
        if len(ys):
            ys = np.array(ys, float)
            o.buttons(c, o.front(c, ys * CM, h + rise * CM * (np.abs(ys) / w) ** 1.5), button, br, .45, kind, label=c.label + "_buttons")


# braid figures as points (across, up) in cm; mirrored halves are added by knotwork()
KNOT = dict(austrian=[(-9.5, 0), (-5.5, 3.6), (-1.0, 8.0), (.7, 9.8), (-.4, 11.2), (-2.6, 10.2), (-3.6, 11.8), (-2.4, 13.4), (-.6, 12.4), (.4, 13.0), (-.9, 15.0), (-1.2, 16.6), (0, 18.2)],
            small=[(-7.5, 0), (-4.0, 3.0), (-.6, 6.2), (.5, 7.6), (-1.4, 8.4), (-2.2, 9.8), (-1.0, 10.8), (0, 12.0)],
            thigh=[(-8, 14), (-7, 7), (-4.6, 2.4), (-1.6, 4.4), (-2.6, 7.6), (-5.4, 7.4), (-5.6, 3.6), (-2.6, -1.6), (0, -5.5)])


def knotwork(o, c, fig, place, m="white", r=.24, k=1.0, twice=0.0, lift=.05):
    """a figure from KNOT laid on c in cord. place(across cm, up cm) -> places on the shell; twice: cm to a second cord inside the first"""
    L = lacecloth(m, o)
    F = np.array(KNOT[fig] if isinstance(fig, str) else fig, float) * k
    F = path(np.c_[F, 0 * F[:, 0]], 60)[:, :2]
    F = np.concatenate([F, F[-2::-1] * (-1, 1)])
    cordline(o, c, place(F[:, 0], F[:, 1]), L, r, lift)
    if twice:
        T = np.gradient(F, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        G = F + np.stack([T[:, 1], -T[:, 0]], 1) * twice
        cordline(o, c, place(G[:, 0], G[:, 1]), L, r, lift)


def armplace(o, c, side, base=0.0, at=92):
    """place() for knotwork on a sleeve: up from base cm above the cuff end"""
    l = lengths(o.arm_axis())[2]
    B = c.part.at["base"]
    end = np.percentile(o.limb_place(B[o.b.arm(B) > .5])[0], 99.3)

    def f(x, y):
        t = end - (base + y) * CM / l
        r = np.interp(t, *o.arm_r) + .08
        return o.on_arm(c, t, at + np.degrees(x * CM / r), side)
    return f


def legplace(o, c, side, z=5.6, at=12):
    """place() for knotwork on a thigh round the height z"""
    l1, l2, L = lengths(o.leg_axis())
    t0 = (o.leg_axis()[0][2] - z) / L

    def f(x, y):
        t = np.clip(t0 - y * CM / L, .02, 1)
        return on_leg(o, c, t, at + np.degrees(x * CM / (np.interp(t, *o.leg_r) + .08)), side)
    return f


def furstrip(o, P, N, m="#2a2320", w=4.0, l=1.6, dens=1.0, seed=0, closed=False, thick=.9):
    """fur edging along points P with normals N: a soft roll full of tufts (free part). w: width, l: length of the hair (cm)"""
    n = max(4, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .12))
    i = np.linspace(0, len(P) - 1, n)
    P, N = (np.stack([np.interp(i, np.arange(len(P)), q[:, k]) for k in range(3)], 1) for q in (P, N))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    T = np.gradient(P, axis=0)
    S = np.cross(N, T)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    m = m if " " in m else "hair " + DYE.get(m, m)
    a = np.linspace(-.25, np.pi + .25, 9)
    V = P[:, None] + S[:, None] * (np.cos(a)[None, :, None] * w / 2 * CM) + N[:, None] * (np.sin(a)[None, :, None] * thick * CM)
    g = grid(V, mat=m)
    g = g if (g.normals() * np.repeat(N, 9, 0)).sum() > 0 else g.flip()
    r = RNG(seed)
    k = int(n * .12 / CM * w * .85 * dens)
    x, b = r.uniform(0, n - 1.001, k), r.uniform(0, np.pi, k)
    j, f = x.astype(int), (x % 1)[:, None]
    p, nn, ss, tt = (q[j] * (1 - f) + q[j + 1] * f for q in (P, N, S, T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)))
    d = ss * np.cos(b)[:, None] + nn * np.sin(b)[:, None] * .9
    p = p + ss * (np.cos(b) * w / 2 * CM * .92)[:, None] + nn * (np.sin(b) * thick * CM * .9)[:, None]
    d = d + r.normal(0, .35, (k, 3)) - UP * .45
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = p + d * (l * CM * r.uniform(.6, 1.1, k))[:, None]
    e1 = np.cross(d, r.normal(0, 1, (k, 3)))
    e1 *= (.20 * CM / np.maximum(np.linalg.norm(e1, axis=1), 1e-9))[:, None]
    e2 = np.cross(d, e1)
    v = np.stack([p + e1, p - e1 * .5 + e2 * .87, p - e1 * .5 - e2 * .87, q], 1).reshape(-1, 3)
    o_ = np.arange(k)[:, None] * 4
    tri = np.concatenate([o_ + (0, 1, 3), o_ + (1, 2, 3), o_ + (2, 0, 3)])
    return g + Part(v, lv=tri.ravel(), fs=np.arange(len(tri) + 1) * 3, uv=np.zeros((len(tri) * 3, 2)), mat=m)


def furred(o, c, edge, m="#2a2320", w=4.0, l=1.6, inset=.4, side=None, **k):
    """fur along a cut edge of c: neck, hem, cuff, front ..."""
    for P, N, closed in c.edges(edge, side, n=.12):
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
        I = np.cross(N, T)
        I /= np.maximum(np.linalg.norm(I, axis=1, keepdims=True), 1e-9)
        P = P + I * (w / 2 - inset) * CM + N * c.thick
        if closed:
            P, N = np.concatenate([P, P[:1]]), np.concatenate([N, N[:1]])
        on_cloth(o, c, furstrip(o, P, N, m, w, l, **k), c.label + "_fur")


def fringed(o, c, P, N, m, length=4.0, rows=1, r=.10, step_=.32, seed=0, label=None):
    """threads hanging from a line of points on c: frayed linen, hunting shirts"""
    rng = RNG(seed)
    n = max(3, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM / step_))
    i = np.linspace(0, len(P) - 1, n)
    p, q = (np.stack([np.interp(i, np.arange(len(P)), x[:, k]) for k in range(3)], 1) for x in (P, N))
    out = []
    for a, b in zip(p, q):
        l = length * CM * rng.uniform(.75, 1.1)
        d = b * .12 * l + rng.normal(0, .10, 3) * l
        out.append(tube([a, a + d * .6 - UP * l * .5, a + d - UP * l], [r * CM, r * CM, r * .6 * CM], 3, m))
    return on_cloth(o, c, join(out), label or c.label + "_trim")


# ================================================================ short jackets
def jacket(o, color="navy", facing=None, rows=1, buttons=12, hem=7.62, dip=1.2, collar=5.0, cuff="round", lining="natural", pipe=None, edge=None, ew=1.5, lace=None, button="brass", br=.75, spread_=8.5, shoulder=None, label="jacket", back=False, **k):
    """jackets to the waist, all round without tails (stable and shell jackets, light troops). rows: 1, 2 or 3 rows of buttons, the outer ones spread_ cm from the middle at the top; dip: cm the front hangs lower;
    edge: braid along front, hem and collar (US shell jacket: "yellow"); lace: loops across the breast as in coatee()"""
    P, F, lace = cl(pipe, o), cl(facing or color, o), laced(lace)
    c = _coat(o, label, color, hem - max(dip, 0) * CM - .02, lining=lining, bottom=hem + .1, cuts={"hem": lambda q: np.where(o.is_arm(q), -1, hem - dip * CM * bell(o.angle(q), 38) - q[:, 2])}, **{**dict(flare=0, zw=hem + .4), **k})
    m, zb = c.part.mats[0], hem - dip * CM + .02
    z = even_rows(10.46, zb + .14, buttons, bool(lace and lace.get("pairs")))
    if rows == 2:
        placket(o, c, zb, 10.56, y=-spread_ - .6, w=2 * spread_, pipe=P)
        for s in (1, -1):
            o.buttons(c, o.front(c, s * np.linspace(spread_, spread_ * .62, buttons) * CM, z), button, br, .30 if s < 0 else .12)
    else:
        placket(o, c, zb, 10.60, pipe=P, holes=z if not lace else ())
        if lace:
            loops(o, c, z, lift=.4, **{q: v for q, v in lace.items() if q not in ("n", "pairs")})
        o.buttons(c, o.front(c, 0 * z, z), button, br, .40)
        if rows == 3:
            for s in (1, -1):
                o.buttons(c, o.front(c, s * np.linspace(spread_, spread_ * .58, buttons) * CM, z), button, br, .1)
    E = lacecloth(edge, o)
    if edge:
        o.trim(c, "hem", E, ew, inset=.15)
        for s in (1, -1):
            o.lace(c, o.front(c, s * (ew * .5 + .75) * CM, np.linspace(zb + .02, 10.58, 26)), E, ew, .10, .26, label=label + "_lace")
    if back:
        o.buttons(c, o.front(c, np.array([-3.9, 3.9]) * CM, hem + .10 * np.ones(2), True), button, br * 1.1, .1)
    collar_(o, c, {**dict(pipe=pipe, lace=edge, lw=ew), **(dict(height=collar) if np.isscalar(collar) else collar or {})}, F)
    cuff_(o, c, {**dict(pipe=pipe, lace=edge, lw=ew, out=.18, flare=.2, height=7), **(dict(kind=cuff) if isinstance(cuff, str) else cuff or {})}, F, button)
    shoulder_(o, c, shoulder, m, button)
    o.proud = .45
    return c


def dolman(o, color="red", facing="blue", m="yellow", rows=14, columns=3, width=(14.0, 6.5), cuff=6.0, knot="austrian", ends="loop", button="brass", hem=7.65, dip=1.6, collar=5.2, back=True, label="dolman", r=.26, kind="knot", seams_braid=True, **k):
    """hussar jacket: tight, braided across the breast, pointed cuffs with a knot, seams of the back in cord. m: colour of the braid"""
    F, L = cl(facing, o), lacecloth(m, o)
    c = _coat(o, label, color, hem - max(dip, 0) * CM - .02, lining="natural", seams_=None if seams_braid else "1800", bottom=hem + .1, cuts={"hem": lambda q: np.where(o.is_arm(q), -1, hem - dip * CM * bell(o.angle(q), 38) - q[:, 2])},
              **{**dict(flare=0, zw=hem + .4, ease=dict(chest=1.0, waist=.5, hip=.9), arm=(1.1, 1.3, .7), full=(1.02, 1.05, 1.03)), **k})
    zb = hem - dip * CM
    placket(o, c, zb + .02, 10.60, y=-1.0, w=5)
    braid(o, c, rows, (10.44, zb + .20), width, m, columns, r, button=button, ends=ends, lift=.12, kind=kind, br=.62)
    cordline(o, c, c.edges("hem", n=.15, base=True)[0][0], L, r * 1.3, .05)
    stand(o, c, collar, F, gap=(.2, .7), pipe=L, pw=.45, corner=1.2)
    for s, sh in zip((1, -1), cuffs(o, c, "pointed", cuff, F, .10, .12, pipe=L, pw=.5, dip=6.0)):
        if knot:
            knotwork(o, c, knot, armplace(o, c, s, cuff - 1.0), m, r, .95)
    if seams_braid:
        w, z = .55, np.linspace(9.72, hem + .06, 16)
        u = np.linspace(0, 1, 16)
        for s in (1, -1):
            cordline(o, c, o.front(c, s * (1.20 - (1.20 - w) * np.sin(u * np.pi / 2) ** .8), z, True), L, r, 0)
            y = np.linspace(.62, 1.50, 9)
            cordline(o, c, ontop(o, c, -.12 - .22 * (y - .62), s * y), L, r, 0)
        cordline(o, c, o.front(c, 0 * z, np.linspace(10.7, hem + .06, 16), True), L, r, 0)
    o.proud = .75
    return c


def slung(o, color="blue", fur="#2a2320", m="yellow", side=1, hem=7.0, lining="red", rows=9, button="brass", cord=True, label="pelisse", r=.26, empty=True):
    """the hussar's fur-edged pelisse hanging from one shoulder (1 = left) with an empty sleeve, held by a cord across the breast"""
    s = side
    L = lacecloth(m, o)

    def half(P):                                                # only the part over one shoulder and half the back is left
        y, z = P[:, 1] * s, P[:, 2]
        f = np.where(P[:, 0] > .1, .62 - y + np.clip(9.8 - z, 0, 9) * .10, np.interp(z, [7, 9.5, 11], [-.35, .10, .35]) - y)
        return f
    c = o.cape(label, cl(color, o), hem=hem, side=78, front=36, ease=1.6, flare=5, full=(1.03, 1.12), neck=8.2, cuts={"open": half}, wear=False, frames=36)
    crumple(o, c, .8, 5, elbow=0, cuff=0, zw=8.4)
    c.part = c.part
    B = c.part.at["base"]
    o.wear(c, cover=False, trunk_only=True)
    lay = o.layers[-1]["part"]
    n = len(c.part.fs) - 1
    f = np.zeros(len(lay.fs) - 1, bool)
    f[n:2 * n] = True
    if lining and len(f) > 2 * n:
        inner = np.einsum("ij,ij->i", lay.normals()[lay.lv[lay.fs[:-1]]], lay.centers() - np.array([.2, 0, 0]) * 1.0) < 0
        o.layers[-1]["part"] = lay.mat(cl(lining, o), f & inner)
    for e in ("open", "front", "hem", "neck"):
        try:
            furred(o, c, e, fur, 4.2, 1.7)
        except (ValueError, KeyError):
            pass
    zz = np.linspace(9.9, hem + .5, rows)
    for z in zz:                                                # what shows of the braid on its front
        a = np.linspace(48, 84, 9) * s
        for d in (.45, -.45):
            cordline(o, c, around(o, c, a, z + d * CM), L, r, 0)
        o.buttons(c, around(o, c, [50 * s, 82 * s], [z, z]), button, .62, .3, "dome")
    if empty:
        A, W_ = np.array([-.62, 1.92 * s, 10.15]), []
        t = np.linspace(0, 1, 26)
        C = path([A, A + (-.18, .28 * s, -1.0), A + (-.22, .22 * s, -2.3), A + (-.10, .05 * s, -3.5)], 26)
        ph = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        w = np.interp(t, [0, .25, .7, 1], [6.8, 6.6, 5.4, 4.8]) * CM
        th = np.interp(t, [0, .5, 1], [3.2, 2.4, 2.6]) * CM
        wr = 1 + .13 * np.sin(t[:, None] * 21 + 1.2 * np.sin(ph) + 1) * step(t, .05, .3)[:, None] + .05 * np.sin(ph * 3 + t[:, None] * 9)
        e1, e2 = np.array([.90, .44 * s, 0]), np.array([-.44, .90 * s, 0])
        V = C[:, None] + (e1 * np.cos(ph)[None, :, None] * w[:, None, None] + e2 * np.sin(ph)[None, :, None] * th[:, None, None]) * wr[..., None]
        g = grid(V, wrap=True, mat=cl(color, o), caps=True)
        g = g if (g.normals()[:624] * (V - C[:, None]).reshape(-1, 3)).sum() > 0 else g.flip()
        q = furstrip(o, np.concatenate([V[-2], V[-2][:1]]), np.concatenate([V[-2] - C[-2], (V[-2] - C[-2])[:1]]), fur, 5.0, 1.7)
        e = [tube(V[:, k] + (V[:, k] - C) * .03, r * CM, 5, L) for k in (0, 12)]
        q = join([g, q] + e)
        z = step(q.v[:, 2], 8.6, 9.8)
        q.w = {"Ribcage": z * .85, "Spine1": (1 - z), ("L" if s > 0 else "R") + "Shoulder": z * .15}
        o.layer(q, label, None, False, False)
    if cord:
        y = np.array([.62, .1, -.7, -1.25]) * s
        o.cord([(.55, .72 * s, 10.55), (1.05, .25 * s, 9.75), (1.1, -.45 * s, 9.45), (.75, -1.15 * s, 9.75), (.0, -1.35 * s, 10.3), (-.6, -.7 * s, 10.75)], .33, L, label="cords")
        o.cord([(.55, .70 * s, 10.48), (1.05, .25 * s, 9.55), (1.1, -.45 * s, 9.25), (.75, -1.22 * s, 9.6), (.0, -1.42 * s, 10.2), (-.6, -.75 * s, 10.7)], .33, L, label="cords")
    return c


def pelisse(o, color="blue", fur="#2a2320", m="yellow", **k):
    """the pelisse worn as a coat (winter): a dolman with fur at collar, cuffs, front and hem"""
    c = dolman(o, color, color, m, knot=None, label="pelisse", hem=k.pop("hem", 7.4), collar=3.2, seams_braid=k.pop("seams_braid", True), **k)
    furred(o, c, "hem", fur, 4.5)
    furred(o, c, "cuff", fur, 7.0, 1.8)
    furred(o, c, "neck", fur, 6.0, 2.0, inset=2.5)
    return c


# ================================================================ tunics, frock coats, sack coats, greatcoats
def waistseam(o, c, z=7.98, gap=4):
    seam(o, c, around(o, c, np.linspace(gap, 360 - gap, 70), z))


def tunic(o, color="navy", facing=None, rows=1, buttons=9, hem=5.1, flare=6.0, collar=4.4, cuff="round", lining="natural", pipe=None, edge=None, button="brass", br=.95, spread_=8.0, shoulder=None, skirt=True, tails=None, gapf=2.5, z0=10.44, bands=None, label="tunic", **k):
    """tunics and frock coats 1835-1870: buttoned to the waist, full skirts all round. rows 1 or 2; hem: height of the skirts; tails = "waffenrock" | "slash": piped flaps with buttons at the back; edge: piping down the front;
    US frock coat: buttons=9, pipe="sky"; Prussian Waffenrock: buttons=8, pipe="red", cuff="brandenburg"; litewka: rows=2, hem=4.4; bands = dict(m, w, line): hooks between two bands of lace instead of buttons (white tunics of heavy cavalry)"""
    P, F = cl(pipe, o), cl(facing or color, o)
    c = _coat(o, label, color, hem, lining=lining, bottom=8.0, flare=flare, vents=[(0, 7.92, gapf), (180, 7.2, 1.5)], pleat=[(168, 22, 2, 1.3, 7.9), (120, 50, 2, .5, 7.6)] if skirt else None,
              **{**dict(ease=dict(chest=1.6, waist=1.0, hip=1.8), full=(1.03, 1.06, 1.16), arm=(1.2, 1.3, 1.1), follow=.75), **k})
    m, zb = c.part.mats[0], 7.94
    z = even_rows(z0, zb + .10, buttons)
    if rows == 2:
        placket(o, c, zb, 10.56, y=-spread_ - .8, w=2 * spread_ + 2, pipe=cl(edge, o))
        for s in (1, -1):
            o.buttons(c, o.front(c, s * np.linspace(spread_, spread_ * .62, buttons) * CM, z), button, br, .30 if s < 0 else .12)
    elif bands:
        placket(o, c, zb, 10.60, y=-.2, w=6)
        frontbands(o, c, 6.9, 10.58, **laced(bands))
    else:
        placket(o, c, zb, 10.60, pipe=cl(edge, o), holes=z)
        o.buttons(c, o.front(c, 0 * z, z), button, br, .40)
    if edge:
        o.trim(c, "vent0", cl(edge, o), .36, inset=-.05)
    if skirt:
        waistseam(o, c, 7.96)
    o.buttons(c, o.front(c, np.array([-3.9, 3.9]) * CM, 7.98 * np.ones(2), True), button, br, .1)
    if tails:
        for s in (1, -1):
            y = 5.2 + (np.array([0, .9, .1, .9, .1, .9, 0]) if tails == "slash" else np.array([0, .5, 0, .5, 0, .5, 0]))
            zz = np.linspace(7.85, 6.35, 7)
            o.lace(c, o.front(c, s * np.concatenate([[1.4], y, [1.4]]) * CM, np.concatenate([zz[:1], zz, zz[-1:]]), True), P or tone(m, .6), .36, .16, .05, label=label + "_trim")
            o.buttons(c, o.front(c, s * 3.6 * CM * np.ones(2), np.array([7.1, 6.5]), True), button, br, .1)
    collar_(o, c, {**dict(pipe=pipe, front=None), **(dict(height=collar) if np.isscalar(collar) else collar or {})}, F)
    cuff_(o, c, {**dict(pipe=pipe, out=.2, flare=.25, height=8), **(dict(kind=cuff) if isinstance(cuff, str) else cuff or {})}, F, button)
    shoulder_(o, c, shoulder, m, button)
    o.proud = .5
    return c


def sackcoat(o, color="navy", buttons=4, hem=6.05, collar=5.0, button="brass", br=.95, lining="natural", pocket=False, loose=1.0, label="coat", low=8.75, **k):
    """loose working and field coats without a waist seam: the Union fatigue blouse (4 buttons), farm and workmen's jackets; low: height of the lowest button"""
    c = _coat(o, label, color, hem, lining=lining, seams_="1720", bottom=hem + .5, crease=1.2, vents=[(0, low - .15, 7.0)], flare=2, **{**dict(ease=dict(chest=1.8 + loose, waist=1.8 + 1.6 * loose, hip=2.0 + loose), straight=.6, full=(1.06, 1.09, 1.08), arm=(2.0, 2.4, 2.2), neck=(7.8, 0), follow=.7), **k})
    m = c.part.mats[0]
    z = even_rows(10.42, low, buttons)
    placket(o, c, low - .12, 10.62, holes=z)
    o.buttons(c, o.front(c, 0 * z, z), button, br, .40)
    o.collar(c, 3.0, fall=collar, point=1.6, mat=m, open_=.4, spread=.9)
    o.trim(c, "hem", tone(m, .85), 1.6, inset=.2, thick=.05)
    cuffs(o, c, "turned", 6.5, pipe=tone(m, .6), buttons=2, button=button, br=.7)
    if pocket:
        for s in (1, -1):
            o.pocket(c, s * 11, 7.4, 13, .1, 5, m, button=None)
    o.proud = .3
    return c


def capelet(o, c, m=None, low=9.0, arm=.42, lift=.5, flare=1.6, lining=None, fringe=None, buttons=0, button="brass", back=None, label=None, thick=.3):
    """a shoulder cape sewn to a coat: greatcoats, hunting shirts, carricks. low: height of its edge on breast and back, arm: share of the arm it covers"""
    L = lengths(o.arm_axis())[2]
    lb = low if back is None else back

    def fn(P):
        w = step(o.b.arm(P), .2, .8)
        t = o.limb_place(P, "arm")[0]
        zz = np.where(P[:, 0] > .1, low, lb)
        return (zz - P[:, 2]) * (1 - w) + (t - arm) * L * w
    q = overlay(o, c, fn, m or c.part.mats[0], lift, thick, flare, label or c.label + "_cape", cover=True)
    n = q.normals()
    ed = [(l, q.v[l] + n[l] * thick * CM, n[l]) for l in rims(q) if len(l) > 40]
    ed = [(l, P, N) for l, P, N in ed if np.abs(fn(q.at["base"][l])).mean() < .25]
    if fringe:
        for l, P, N in ed:
            fringed(o, c, P, N, fringe[0], fringe[1], label=(label or c.label + "_cape"))
    if buttons:
        z = np.linspace(10.5, low + .12, buttons)
        P, N = c.at(o.front(c, 0 * z, z), c.thick + (lift + thick + .2) * CM)
        on_cloth(o, c, join(knobs(P, N, button, .8)), c.label + "_buttons")
    c.capelet = ed
    return q


def greatcoat(o, color="grey", hem=2.9, rows=2, buttons=6, collar=6.0, cape=None, cuff=12.0, facing=None, belt=True, button="brass", br=1.0, lining=None, spread_=8.0, label="greatcoat", **k):
    """marching greatcoats 1790-1865. cape = share of the arm a shoulder cape covers (.45 = to the elbow, US foot; .2 = small British cape); collar: length of the turned-down collar, or a dict for stand(); belt: half belt at the back"""
    c = _coat(o, label, color, hem, lining=lining or color, seams_="1720", bottom=7.95, crease=1.15, vents=[(0, 7.0, 9.0), (180, 6.2, 2.0)], flare=11, pleat=[(166, 26, 2, 1.6, 7.9)],
              **{**dict(ease=dict(chest=2.6, waist=2.8, hip=3.4), straight=.45, full=(1.06, 1.08, 1.18), arm=(2.3, 2.6, 2.6), neck=(8.0, 0), follow=.7), **k})
    m = c.part.mats[0]
    z = even_rows(10.3, 7.55, buttons)
    if rows == 2:
        placket(o, c, 7.0, 10.6, y=-spread_ - 1.2, w=2 * spread_ + 2)
        for s in (1, -1):
            o.buttons(c, o.front(c, s * np.linspace(spread_, spread_ * .75, buttons) * CM, z), button, br, .30 if s < 0 else .12)
    else:
        placket(o, c, 7.0, 10.6, holes=z)
        o.buttons(c, o.front(c, 0 * z, z), button, br, .40)
    if cape:
        capelet(o, c, low=9.95 - 2.6 * cape, arm=cape, back=9.9 - 2.8 * cape, buttons=6 if cape > .35 else 0, button=button)
    if np.isscalar(collar):
        o.collar(c, 4.0, fall=collar, point=1.8, mat=cl(facing, o) or m, open_=.3, spread=1.0, thick=.4)
    else:
        collar_(o, c, collar, cl(facing, o) or m)
    cuffs(o, c, "round", cuff, m, .5, .7)
    if belt:
        B = o.front(c, np.linspace(-9, 9, 14)[None] * CM, 7.95 + np.linspace(-2.2, 2.2, 4)[:, None] * CM, True)
        piece(o, c, B, m, .25, .3)
        o.buttons(c, o.front(c, np.array([-7.5, 7.5]) * CM, 7.95 * np.ones(2), True), button, br, .55)
    o.proud = .55 if cape else .4
    return c


# ================================================================ shirts and hunting shirts, zouaves
def shirt(o, color="linen #d8d0bc", rolled=False, open_=6.0, collar=5.0, hem=7.7, ruffle=False, loose=1.0, under=False, label="shirt", button="linen #cfc6b0", **k):
    """linen shirt with gathered sleeves; put it on before the breeches (hem 7.7 = tucked in, 6.4 = worn outside). rolled: sleeves turned up above the elbow; open_: cm it is open at the neck; ruffle: frill down the breast;
    under=True: the thin quick version for under a coat (breast, neck and wrists), so that the coat stays slim"""
    m = cl(color, o, "linen")
    if under:
        c = close(o, label, m, (7.7, 10.82), thick=.2, lift=.2, fabric="linen")
        o.tight(label + "_wrists", m, "arm", t=(.90, 1.0), thick=.25, lift=.25, fabric="linen")
        if ruffle:
            o.hang(0, 10.55, 15, 5, m, folds=4, depth=1.0, grow=1.2, lift=.5, label=label, wave=.5)
        return c
    c = o.top(label, m, fabric="linen", hem=hem, ease=dict(chest=2.2 + loose, waist=2.6 + loose, hip=2.4 + loose), neck=(7.4, open_), sleeve=.46 if rolled else .965, arm=(3.4, 3.4, 3.0 if rolled else 1.6), full=(1.13, 1.22, 1.15), slack=(1.02, 1.06), wear=False, **k)
    crumple(o, c, .9, 3, elbow=.6)
    o.wear(c)
    calm(c.part, .3), calm(o.layers[-1]["part"], .3)
    if collar:
        o.collar(c, 3.0, fall=collar, point=1.4, open_=.2, spread=1.2, thick=.2)
    if rolled:
        for h, a in ((5.5, .55), (3.4, 1.15)):
            cuffs(o, c, "round", h, m, a, .25, thick=.3, label=label + "_cuffs")
    else:
        cuffs(o, c, "round", 4.5, m, .05, .1, thick=.2, label=label + "_cuffs", slit=100, open_=12)
    if ruffle:
        o.hang(0, 10.6, 16, 5, m, folds=4, depth=1.0, grow=1.2, lift=.5, label=label, wave=.5)
    o.proud = .2
    return c


def huntingshirt(o, color="linen #a58f68", hem=5.2, fringe=4.5, cape=.34, collar=6.0, fr=None, open_=1.0, label="shirt", **k):
    """the American rifleman's hunting shirt: linen, open down the front and wrapped over, with a fringed shoulder cape. Wear a belt over it"""
    m = cl(color, o, "linen")
    f = cl(fr, o, "linen") if fr else tone(m, 1.12)
    c = o.top(label, m, fabric="canvas", hem=hem, ease=dict(chest=2.6, waist=2.6, hip=3.2), straight=.4, flare=5, neck=(8.0, 0), front=[("neck", 1.5), (10.2, .5), (9.4, .05), ("waist", .05), ("hip", .8 * open_), (hem, 4.0 * open_)], sleeve=.97, arm=(3.0, 3.0, 2.2),
              full=(1.10, 1.15, 1.16), slack=(1.02, 1.06), cinch=("waist",), wear=False, **k)
    crumple(o, c, 1.1, 9)
    put_on(o, c, follow=.75)
    placket(o, c, 8.2, 9.9, y=-3.2, w=9)
    for e in ("hem", "cuff"):
        for P, N, closed in c.edges(e, n=.1):
            fringed(o, c, P + N * c.thick * .5, N, f, fringe * (1 if e == "hem" else .6), seed=len(P))
    for s in (1, -1):
        for P, N, closed in c.edges("front", s, n=.1):
            i = P[:, 2] < 7.9
            if i.sum() > 6:
                fringed(o, c, P[i] + N[i] * c.thick, N[i] + (0, -s * .6, 0), f, fringe * .5, seed=3 + s)
    if cape:
        capelet(o, c, m, low=9.35, arm=cape, back=9.0, lift=.35, flare=1.0, fringe=(f, fringe))
    o.collar(c, 3.2, fall=collar, point=2.0, open_=.2, spread=1.2, thick=.25)
    o.proud = .35
    return c


def zouave(o, color="navy", trim="red", trousers_="red", vest="navy", sash_="red", figure=True, buttons=False, piping="yellow", length=.60, label="zouave", hem=8.05):
    """the zouave dress: baggy trousers tucked below the knee, closed vest, wide sash, short open jacket with braid figures. Returns the jacket. Add gaiters (limbs) and fez or turban (hats)"""
    t = cl(trousers_, o)
    p = o.legs("trousers", t, fabric="cotton", waist=8.3, length=length, crotch=3.5, ease={0: 3.0, .2: 4.5, .4: 6.5, .52: 6.5, .58: 3.5, .62: .8}, full=(1.14, 1.24), slack=1.10, wear=False)
    crumple_legs(o, p, .7, 4, knee=.3, crotch=.6, loose=.8)
    o.wear(p)
    if piping:
        for s in (1, -1):
            cordline(o, p, on_leg(o, p, np.linspace(.08, .30, 12), 74, s), lacecloth(piping, o), .22)
    v = close(o, "vest", cl(vest, o), (7.6, 10.78), thick=.3, lift=.3, fabric="broadcloth")
    L = lacecloth(trim, o)
    zz = np.linspace(10.6, 8.0, 14)
    o.lace(v, o.front(v, 0 * zz, zz), L, 1.6, .12, .06)
    o.trim(v, "neck", L, 1.2, inset=.1)
    o.buttons(v, o.front(v, 0 * zz[::1], zz), "brass", .5, .2)
    if sash_:
        sash(o, sash_, z=7.95, height=15, ends=True)
    c = _coat(o, label, color, hem - .02, lining="natural", bottom=hem + .1, front=[("neck", 1.0), (10.2, 3.2), (9.2, 6.8), (8.5, 9.0), (hem, 12.5)], neck=(8.0, 0), ease=dict(chest=1.9, waist=2.4, hip=2.6), straight=.5, flare=0, zw=8.7, arm=(1.8, 2.2, 2.4), sleeve=.95)
    for e in ("front", "hem", "neck"):
        o.trim(c, e, L, 1.5, inset=.2)
    if figure:
        for s in (1, -1):
            a = np.linspace(0, 2 * np.pi, 40)
            q = 3.0 * (1 + .32 * np.cos(3 * a))
            cordline(o, c, o.front(c, s * (9.8 + q * np.cos(a)) * CM, 9.35 + q * 1.25 * np.sin(a) * CM), L, .3, closed=False)
            cordline(o, c, o.front(c, s * (9.8 + 1.4 * np.cos(a)) * CM, 9.35 + 1.7 * np.sin(a) * CM), L, .3)
            e = np.linspace(0, 1, 14)
            cordline(o, c, o.front(c, s * (9.8 - 1.0 * np.sin(e * 6.3)) * CM, 9.05 - e * .75), L, .3)
    for s, sh in zip((1, -1), cuffs(o, c, "turned", 5, pipe=L, pw=.6, dip=5)):
        knotwork(o, c, "small", armplace(o, c, s, 4.0), trim, .28)
        for q in (-1.0,):
            pass
    o.proud = .4
    return c


# ================================================================ sashes, belts, plates
def sash(o, m="crimson", z="waist", height=11.0, ends=True, side=1, fringe=6.0, folds=6, length=34, stuff_="silk", tilt=1.0, seed=0, label="sash"):
    """cloth sash wound round the waist and knotted at one hip"""
    t = cl(m, o, stuff_)
    g = o.sash(z, height, t, folds=folds, tilt=tilt, seed=seed, label=label)
    if ends:
        a = 78 * side
        o.knot(a, Z(z) - .02, 5.5, t, label=label)
        o.hang(a + 5, Z(z) - .15, length, 6.5, t, folds=3, fringe=fringe, fringe_mat=t, seed=seed, label=label)
        o.hang(a - 9, Z(z) - .15, length * .82, 6.0, t, folds=3, fringe=fringe, fringe_mat=t, seed=seed + 5, label=label)
    return g


def barrelsash(o, m="crimson", barrels="yellow", z=8.0, height=11.0, cords=9, n=9, label="sash", tassels=True):
    """hussar sash: cords side by side, held by rows of little barrels in another colour"""
    a = np.linspace(-180, 180, 96, endpoint=False)
    K, B = lacecloth(m, o), lacecloth(barrels, o)
    P = o.spot(a, Z(z))[0]
    P[:, :2] = hull2(P[:, :2])
    R = P[:, :2] - (.35, 0)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    Nn = np.c_[R, 0 * a]
    hs = (np.arange(cords) - (cords - 1) / 2) * height / cords
    rr = height / cords / 2
    rows = []
    for h in hs:
        q = o.spot(a, Z(z) + h * CM)[0]
        q[:, :2] = q[:, :2] * .3 + hull2(q[:, :2]) * .7
        q = q + Nn * (rr * .8 + .15) * CM
        rows.append(q)
        o.layer(o.weights(tube(q, rr * 1.04 * CM, 6, K, closed=True, caps=False), smooth=3), label, None, False, False)
    out = []
    for i in range(n):
        j = int(96 * (i + .25) / n) % 96
        for q in rows:
            d = (q[(j + 1) % 96] - q[j - 1])
            d /= np.linalg.norm(d)
            c = q[j] + Nn[j] * .05 * CM
            out.append(tube([c - d * 1.5 * CM, c - d * .9 * CM, c, c + d * .9 * CM, c + d * 1.5 * CM], [rr * .95 * CM, rr * 1.35 * CM, rr * 1.5 * CM, rr * 1.35 * CM, rr * .95 * CM], 7, B))
    o.layer(o.weights(join(out), smooth=0), label, None, False, False)
    ring_ = grid(np.stack([np.stack([q for q in (rows[0] + Nn * rr * CM, rows[-1] + Nn * rr * CM)], 0)])[0], wrap=True, mat=K)
    ring_ = ring_ if (ring_.normals() * np.tile(Nn, (2, 1))).sum() > 0 else ring_.flip()
    o.env = o.env.plus(o.weights(ring_, smooth=2))
    o._core = None
    if tassels:
        tasselcord(o, [(24, Z(z) - .2), (34, Z(z) - .9), (52, Z(z) - 1.1), (66, Z(z) - .5)], m, tassel=barrels)
    return rows


def tassel(m, l=6.0, r=1.0, head=None, n=26):
    """hangs down from the origin (cm -> units)"""
    q = [ball(r * .95, head or m, 10, (1, 1, .95)).move(0, 0, -r * .8), lathe([(r * .55, -r * 1.75), (r * .8, -r * 1.6), (r * .55, -r * 1.42)], 10, head or m)]
    for i in range(n):
        a, k = i * 2.4, np.sqrt((i + .5) / n)
        d = np.array([np.cos(a), np.sin(a), 0]) * r
        q.append(tube([d * k * .5 - (0, 0, r * 1.6), d * k * .95 - (0, 0, r * 1.6 + l * .4), d * k * 1.05 - (0, 0, r * 1.6 + l)], [.12 * r, .15 * r, .09 * r], 4, m))
    return join(q).scale(CM)


def tasselcord(o, path_, m="white", tassel="", r=.32, label="cords", l=5.5):
    """a cord hanging on the clothes through (angle, height) points with a tassel at its end"""
    P = np.array([o.spot(a, h)[0] for a, h in path_])
    g = o.cord(P, r, lacecloth(m, o), label=label)
    e, n = o.spot(*path_[-1])
    t = globals()["tassel"](lacecloth(m, o), l, 1.0, lacecloth(tassel, o) if tassel else None).move(*(e + n * .10))
    o.layer(o.weights(t, at=np.array([e]), rigid=True), label, None, False, False)
    return g


def plate_(kind="oval", m="brass", w=5.0, h=6.5):
    """belt plates and clasps, back on x = 0 looking to +X: oval | rect | round | us (oval, letters US) | eagle (round US) | snake | lion"""
    t = .28
    if kind in ("rect", "square"):
        y, z = np.array([-1, 1, 1, -1]) * w / 2, np.array([-1, -1, 1, 1]) * h / 2
        q = plate(np.stack([y, z], 1), t, m, plane="yz").bevel(.12, 2)
        q = q + plate(np.stack([y, z], 1) * .80, t * .5, m, plane="yz").move(t * .6, 0, 0).bevel(.1, 2)
    elif kind == "snake":
        q = join([lathe([(1.5, 0), (1.7, .2), (1.3, .5), (0, .7)], 16, m, "x").move(0, s * 3.0, 0) for s in (1, -1)] + [tube(path([(.35, -2.2, 0), (.5, -.9, .75), (.5, 0, 0), (.5, .9, -.75), (.35, 2.2, 0)], 20), .32, 7, m)])
    else:
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        r = np.array([0, .5, .82, .90, 1.0, 1.0])
        x = np.array([.62, .55, .34, .42, .25, 0])
        if kind in ("round", "eagle"):
            w = h = w if kind == "round" else 6.2
        V = np.stack([x[:, None] + 0 * a, r[:, None] * w / 2 * np.cos(a), r[:, None] * h / 2 * np.sin(a)], -1)
        q = grid(V, wrap=True, mat=m)
        q = q if q.normals()[:, 0].mean() > 0 else q.flip()
    if kind in ("us", "eagle", "lion"):
        from . import hats
        try:
            b = hats.letters("US", 2.6, m) if kind == "us" else hats.badge("eagle us" if kind == "eagle" else "lion", 3.8, m)
            b = b[0] if isinstance(b, tuple) else b
            lo, hi = b.size()
            b = b.move(*(-(lo + hi) / 2)).move(.62, 0, 0)
            q = q + b
        except Exception as e:
            print("plate_: no relief for", kind, repr(e)[:90])
    return q.scale(CM)


def swordbelt(o, z=7.95, w=4.6, m="white", plate="rect", pm="brass", slings=False, side=1, tilt=.6, lift=None, label="belt"):
    """waist belt with a plate or clasp; slings: two straps for a sabre at the side"""
    t = beltcloth(o, m)
    a = np.linspace(-180, 180, 80, endpoint=False)
    P = o.spot(a, Z(z) - np.cos(np.radians(a)) * tilt * CM * .5)[0]
    P[:, :2] = hull2(P[:, :2])
    q, C, N = taut(o, P, w, t, lift=min(getattr(o, "proud", .2), .35) if lift is None else lift, label=label)
    edging(o, C, N, w, tone(t, .62) if "#" in t else t, label=label)
    if plate:
        i = np.argmax(C[:, 0])
        p = plate if isinstance(plate, Part) else plate_(plate, pm, w * 1.35 if plate in ("rect", "square") else w * 1.75, w * 1.12)
        o.put(p, at=C[i] + N[i] * .02, lift=.02, upright=.4, label=label)
    if slings:
        for a0, l in ((62, 20), (128, 30)):
            c, n = o.spot(a0 * side, Z(z) - .1)
            e = o.spot((a0 + 10) * side, Z(z) - l * CM)[0]
            s = path([c + n * .06, (c + e) / 2 + n * .10, e + n * .12], 14)
            p = ribbon(s, np.repeat(n[None], 14, 0), t, 2.0, .3)
            o.layer(o.weights(p + ribbon(s - n * .001, -np.repeat(n[None], 14, 0), t, 2.0, .05), smooth=3), label, None, False, False)
    return q, C, N


def aiguillette(o, m="gold", side=1, label="cords", r=.33):
    """plaited cords from the shoulder across the breast, with metal tags"""
    s, L = side, lacecloth(m, o)
    for k, (y1, z1) in enumerate(((.10, 9.55), (.30, 9.15), (.05, 9.85))):
        o.cord([(.10, 1.42 * s, 10.72), (.62, 1.25 * s, 10.2 - .15 * k), (1.0, .85 * s, z1 - .05), (1.08, (y1 + .3) * s, z1), (.95, y1 * s, z1 + .42), (.8, y1 * s - .05, z1 + .62)], r, L, label=label)
    for a, z in ((22, 9.0), (28, 8.85)):
        o.cord([(.95, .10 * s, 10.1), (1.05, .18 * s, 9.6), tuple(o.spot(a * s, z)[0])], r * .8, L, label=label)
        e, n = o.spot(a * s, z - .02)
        t = lathe([(0, -4.6), (.28, -4.3), (.42, -1.2), (.5, 0), (.3, .5), (0, .6)], 10, m if m in mat.M else "brass").scale(CM).move(*(e + n * .06))
        o.layer(o.weights(t, at=np.array([e]), rigid=True), label, None, False, False)


def chevrons(o, c, n=2, m="white", up=False, t=.30, w=1.5, gap=2.3, side=None, height=5.0, back=None, pipe=None):
    """stripes of rank on the upper sleeve: points down (British, US) or up (t: share of the arm; on the forearm t = .72)"""
    L = lengths(o.arm_axis())[2] / CM
    for s in (1, -1) if side is None else (side,):
        for i in range(n):
            u = np.linspace(-1, 1, 15)
            tt = t + (i * gap + (1 - np.abs(u)) * height * (-1 if up else 1)) / L
            a = 92 + u * 58
            B = o.on_arm(c, tt, a, s)
            if back:
                o.lace(c, B, cl(back, o), w + .9, .08, .03, label=c.label + "_trim")
            o.lace(c, B, lacecloth(m, o), w, .12, .10, label=c.label + "_trim")


def sabretache(o, face="red", lace="yellow", cypher=None, side=1, z=4.9, w=19.0, h=25.0, belt=7.8, m="white", label="sabretache"):
    """the hussar's flat pouch on three straps. cypher: a Part (back on x = 0, cm) or a word for hats.badge(). Rigid on the pelvis"""
    y = np.linspace(-1, 1, 25)
    top, low = h / 2 - 1.2 * (np.abs(y) ** 2) * .5, -h / 2 + 2.2 * np.abs(y) ** 2.6
    x = np.interp(np.linspace(0, 1, 15), [0, 1], [.42, .5])
    v = np.linspace(0, 1, 15)[:, None]
    Zs = low * (1 - v) + top * v
    Y = y[None] * w / 2 * (1 - .10 * v)
    X = .9 - .5 * (np.abs(y[None]) ** 3) - .3 * np.abs(v * 2 - 1) ** 3
    g = grid(np.stack([X, Y, Zs], -1), mat=cl(face, o))
    g = g if g.normals()[:, 0].mean() > 0 else g.flip()
    bk = grid(np.stack([0 * X, Y, Zs], -1), mat="leather #17130f")
    bk = bk if bk.normals()[:, 0].mean() < 0 else bk.flip()
    E = np.concatenate([np.stack([X[0], Y[0], Zs[0]], 1), np.stack([X[1:, -1], Y[1:, -1], Zs[1:, -1]], 1), np.stack([X[-1, -2::-1], Y[-1, -2::-1], Zs[-1, -2::-1]], 1), np.stack([X[-2:0:-1, 0], Y[-2:0:-1, 0], Zs[-2:0:-1, 0]], 1)])
    rim = tube(E - (.35, 0, 0), .55, 6, "leather #17130f", closed=True, caps=False)
    c0 = np.array([.5, 0, 0])
    q = [g, bk, rim]
    for k, ww in ((.90, 2.0), (.76, .5)):
        F = (E - c0) * (1, k, k) + c0 + (.12, 0, 0)
        F = np.concatenate([F, F[:1]])
        q.append(ribbon(F, np.repeat(np.array([[1.0, 0, 0]]), len(F), 0), lacecloth(lace, o), ww, .16))
    q = [q[0], q[1], q[2]] + [Part(p.v, lv=p.lv, fs=p.fs, uv=p.uv, mats=p.mats, mi=p.mi) for p in q[3:]]
    if cypher is not None:
        if isinstance(cypher, str):
            from . import hats
            b = hats.badge(cypher, 8.0, "brass")
            cypher = b[0] if isinstance(b, tuple) else b
        lo, hi = cypher.size()
        q.append(cypher.move(*(-(lo + hi) / 2)).move(1.1 + (hi - lo)[0] / 2, 0, 0))
    q = join(q).scale(CM)
    P, N = o.spot(100 * side, belt)
    a = np.radians(98 * side)
    out = np.array([np.cos(a), np.sin(a), 0])
    rmax = max(np.linalg.norm((o.spot(98 * side, zz)[0] - (.35, 0, 0)) * (1, 1, 0)) for zz in np.linspace(z - 1, belt, 7))
    c = np.array([.35, 0, z]) + out * (rmax + .18)
    R = np.stack([out, np.cross(UP, out), UP], 1)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, c
    q = q.xf(M)
    t = beltcloth(o, m)
    s_ = []
    for k in (-.8, 0, .8):
        e = c + R @ np.array([.03, k * w / 2 * CM, (h / 2 - .5) * CM])
        b = P + R @ np.array([.05, k * .35, 0])
        l = path([b, (b + e) / 2 + out * .06, e], 12)
        s_ += [ribbon(l, np.repeat(out[None], 12, 0), t, 1.6, .25), ribbon(l, -np.repeat(out[None], 12, 0), t, 1.6, .05)]
    o.layer(join([q] + s_).skin({"Pelvis": 1.0}), label, None, False, False)
    return c


# ================================================================ lancers, riding overalls, kaftans, cloaks, rags
def overalls(o, color="grey", stripe=None, leather="#241a13", buttons=18, button="brass", cuff=.80, length=.985, cut="straight", label="overalls", **k):
    """riding overalls 1800-1870, buttoned down the outer side. leather: colour of the strapping inside the legs and round the feet (None: cloth only); cuff: share where the leather boot-shaped cuff begins (None: none)"""
    ar = []
    if leather:
        def fn(P):
            t, a, r = o.limb_place(P, "leg")
            d = np.abs((a + 270) % 360 - 180)                     # degrees from the inner side of the leg
            z = P[:, 2]
            q = np.minimum(74 - 16 * np.clip((t - .35) / .3, 0, 1) - d, (7.0 - z) * 60)
            if cuff:
                q = np.maximum(q, (t - cuff - .035 * np.cos(np.radians(2 * a))) * 330)
            return np.where(o.is_arm(P) | (z > 7.4), 1, -q)
        ar = [(fn, "leather %s rough=.6 wear=%.2g" % (leather, .3 + .5 * worn(o)))]
    c = trousers(o, color, length, cut, stripe=stripe, areas=ar, label=label, **k)
    if buttons:
        t = np.linspace(.05, length - .03, buttons)
        if not stripe:
            for a in (84, 100):
                for s in (1, -1):
                    seam(o, c, on_leg(o, c, np.linspace(.03, length - .02, 34), a, s))
        for s in (1, -1):
            o.buttons(c, on_leg(o, c, t, 92, s), button, .72, .12, label=label + "_buttons")
    return c


def girdle(o, m="yellow", stripes="blue", z=7.98, w=6.0, n=2, sw=1.0, tilt=.4, label="belt"):
    """striped waist sash of lancers and dragoons, buckled behind"""
    q, C, N = swordbelt(o, z, w, lacecloth(m, o), plate=None, tilt=tilt, label=label)
    P, M = np.concatenate([C, C[:1]]), np.concatenate([N, N[:1]])
    if stripes:
        for h in (np.arange(n) - (n - 1) / 2) * w / n:
            o.layer(o.weights(ribbon(P + UP * h * CM + M * .03 * CM, M, lacecloth(stripes, o), sw, .10), smooth=2), label, None, False, False)
    return q, C, N


def kurtka(o, color="blue", facing="crimson", tails=(6.65, 64, 116), cuff=None, shoulder="fringe", pipe=None, seampipe=True, top=12.0, waist=4.4, buttons=7, **k):
    """the lancer's jacket 1800-1870: short, breast covered by a wide plastron in the facing colour, piped seams, pointed cuffs, small tails. Wear a girdle() over it"""
    pipe = pipe or facing
    c = coatee(o, color, facing, "plastron", tails, collar=k.pop("collar", dict(height=6.0, front=5.0)), cuff=cuff or dict(kind="pointed", height=5.5, dip=5.0), lining=k.pop("lining", facing), pipe=pipe, buttons=buttons, shoulder=shoulder,
               plast=dict(top=top, waist=waist, drop=1.6), **{**(dict(seams_=None) if seampipe else {}), **k})
    if seampipe:
        P, u = cl(pipe, o), np.linspace(0, 1, 16)
        z = np.linspace(9.75, 7.98, 16)
        for s in (1, -1):
            o.lace(c, o.front(c, s * (1.22 - .70 * np.sin(u * np.pi / 2) ** .8), z, True), P, .40, .16, 0, label=c.label + "_seams")
            t = np.linspace(.10, .84, 24)
            o.lace(c, o.on_arm(c, t, 158 + 14 * np.sin(t * 3), s), P, .40, .16, 0, label=c.label + "_seams")
        seam(o, c, o.front(c, 0 * z, np.linspace(10.75, 7.98, 16), True))
    return c


def kaftan(o, color="grey", hem=3.7, sash_="red", collar=4.0, lap=7.0, hooks=0, trim=None, cuff=0, flare=10, label="kaftan", **k):
    """the peasant's long coat of Russia and Ukraine, lapped over to one side and girt with a sash (militia of 1812, Cossack infantry). lap: cm the front crosses; hooks: loops of cord; trim: colour of an edging"""
    c = _coat(o, label, color, hem, seams_="1720", bottom=7.95, crease=1.2, vents=[(-9, 7.6, 3.0)], pleat=[(150, 50, 3, 1.5, 7.9)],
              **{**dict(ease=dict(chest=2.4, waist=1.8, hip=3.0), straight=.25, flare=flare, full=(1.06, 1.08, 1.2), arm=(2.2, 2.4, 1.8), neck=(7.8, 0), follow=.7), **k})
    m = c.part.mats[0]
    z = np.linspace(7.7, 10.62, 26)
    e = -lap + (lap - 1.5) * step(z, 9.3, 10.6)
    B = o.front(c, (e[:, None] + np.linspace(0, 1, 9)[None] ** 1.3 * 11) * CM, z[:, None])
    o.panel(c, B, m, np.tile(.16 - np.linspace(0, 1, 9) * .6, 26), .26, label + "_trim")
    if trim:
        o.lace(c, B[:, 0] * .8 + B[:, 1] * .2, lacecloth(trim, o), 1.2, .1, .42, label=label + "_trim")
        o.trim(c, "hem", lacecloth(trim, o), 1.2, inset=.2)
    for h in np.linspace(8.3, 10.2, hooks) if hooks else ():
        x = np.interp(h, z, e)
        cordline(o, c, o.front(c, (x + np.linspace(-3.5, 3.5, 9)) * CM, h + 0 * np.arange(9)), "black" if trim is None else trim, .22, .25)
        o.buttons(c, o.front(c, np.array([x - 3.5]) * CM, [h]), "leather #17130f", .7, .2, "toggle")
    if collar:
        stand(o, c, collar, m, front=collar * .8, gap=(.6, 1.4), corner=1.0)
    if cuff:
        cuffs(o, c, "turned", cuff, m)
    o.proud = .35
    if sash_:
        sash(o, sash_, z=7.95, height=8, side=-1, length=26)
    return c


def cloak(o, color="grey", hem=3.0, collar=8.0, lining=None, side=80, front=26, cape=0, clasp="brass", label="cloak", **k):
    """riding cloak or cape hanging from the shoulders. side: angle where its front edges fall (112: thrown back behind the arms); cape: height of the edge of a second small cape (e.g. 9.2)"""
    c = o.cape(label, cl(color, o), hem=hem, side=side, front=front, wear=False, **{**dict(fabric="wool", ease=3.0, flare=15, full=(1.05, 1.22), neck=8.4), **k})
    crumple(o, c, .9, 21, elbow=0, cuff=0, waist=0, pits=0)
    o.wear(c, trunk_only=True)
    m = c.part.mats[0]
    if lining:
        o.trim(c, "front", cl(lining, o), 5.0, inset=.1, fold=False)
    if cape:
        capelet(o, c, m, low=cape, arm=.3, back=cape, lift=.5)
    if collar:
        o.collar(c, 3.5, fall=collar, mat=m, point=1.0, open_=1.0, spread=1.2, thick=.45)
    if clasp:
        for a in (15, -15):
            p, n = o.spot(a, 10.35)
            o.layer(o.weights(join(knobs(p[None] + n * .25 * CM, n[None], clasp, 1.5)), rigid=True), label + "_clasp", None, False, False)
    return c


def patches(o, c, n=4, colors=("butternut", "grey", "snuff"), places=None, size=(5.5, 9), legs=False, seed=0):
    """sewn-on patches with coarse stitches. places: [("arm", share, angle, side) | ("leg", share, angle, side) | ("front", y cm, z) | ("back", y cm, z), ...]; by itself: elbows, back and skirts of a coat, knees and thighs of trousers (legs=True)"""
    G = RNG(seed + 5)
    P0 = places or ([("leg", .50, 8, 1), ("leg", .30, 40, -1), ("leg", .53, -5, -1), ("leg", .66, 150, 1), ("leg", .2, 160, 1)] if legs else [("arm", .50, 168, 1), ("back", -8, 9.0), ("arm", .47, 160, -1), ("front", -9, 8.55), ("back", 7, 6.9), ("arm", .75, 80, 1)])
    th = stuff("linen #b9ad90")
    for i, q in enumerate(P0[:n]):
        a, b = G.uniform(size[0], size[1], 2) / 2
        w = np.linspace(-1, 1, 7)
        j = G.uniform(-.22, .22, 4)

        def at(u, v, q=q, a=a, b=b, j=j):
            x, y = a * u * (1 + j[0] * v) + j[1] * a * v, b * v * (1 + j[2] * u) + j[3] * b * u
            if q[0] in ("arm", "leg"):
                L, r = lengths(o.arm_axis() if q[0] == "arm" else o.leg_axis())[2], np.interp(q[1], *(o.arm_r if q[0] == "arm" else o.leg_r)) + .1
                g = (q[1] - y * CM / L, q[2] + np.degrees(x * CM / r), q[3])
                return o.on_arm(c, *g) if q[0] == "arm" else on_leg(o, c, *g)
            return o.front(c, (q[1] + x) * CM, q[2] + y * CM, q[0] == "back")
        B = at(w[None] + 0 * w[:, None], w[:, None] + 0 * w[None])
        o.panel(c, B, cl(colors[i % len(colors)], o), .04, .16, c.label + "_trim")
        e = np.linspace(-.92, .92, int(max(a, b) * 2 / 1.1))
        S = []
        for u0, v0, u1, v1 in [(e, 0 * e + .84, e + .03, 0 * e + 1.10), (e, 0 * e - .84, e + .03, 0 * e - 1.10), (0 * e + .84, e, 0 * e + 1.10, e + .03), (0 * e - .84, e, 0 * e - 1.10, e + .03)]:
            P, N = c.at(at(u0, v0), c.thick + .24 * CM)
            Q, N = c.at(at(u1, v1), c.thick + .04 * CM)
            S += [tube([x, (x + y) / 2 + k * .06 * CM, y], .09 * CM, 4, th) for x, y, k in zip(P, Q, N)]
        on_cloth(o, c, join(S), c.label + "_trim")
    return c


def sidearm(o, name="sabre_1796", side=1, z=7.9, angle=88, sheathed=True, label="sidearm", **k):
    """a sword in its scabbard at the hip (names: GUIDE_blade.md); sheathed=False: the empty scabbard, when the man has the blade in his hand"""
    from . import blade
    return o.put(blade.worn(name, side="L" if side > 0 else "R", sheathed=sheathed, **k), angle * side, z, label=label)


# ================================================================ whole uniforms by name
UNIFORMS = {}
_R, _BOOT = dict, ("riding boot", None, {})
_GAITER = lambda kind="gaiters", **k: ("buckle shoe", None, dict(legs=dict(kind=kind, **k) if k else kind))


def uniform(name, years="", hat=None, shoes=("ankle boot", None, {}), gear=None, weapon=()):
    def dec(fn):
        UNIFORMS[name] = dict(fn=fn, years=years, hat=hat, shoes=shoes, gear=gear, weapon=weapon, about=(fn.__doc__ or "").strip())
        return fn
    return dec


def names(about=False):
    """the uniforms for wear(); about=True: with years and description"""
    return {n: "%s: %s" % (u["years"], u["about"]) for n, u in UNIFORMS.items()} if about else list(UNIFORMS)


def find(name):
    if name in UNIFORMS:
        return name
    w = [n for n in UNIFORMS if all(x in n for x in name.lower().split())]
    if not w:
        raise KeyError("no uniform '%s'; known: %s" % (name, ", ".join(UNIFORMS)))
    return min(w, key=len)


def wear(s, name, hat=True, shoes=True, gear=True, weapon=True, wear_=None, **over):
    """a whole uniform by name (names()). On a Soldier it also brings hat, shoes, equipment and weapon that belong to it; each can be switched off (hat=False) or replaced (hat="shako rifles", hat=("tricorne", dict(trim="silver")));
    on a plain Outfit only the clothes. over: colours and options of the uniform (facing=, lace=, legs=, button=, torn= ...). Returns the coat (Cloth)"""
    u = UNIFORMS[find(name)]
    o = s.__dict__.get("o") or s
    if wear_ is not None:
        s.worn = wear_
    if "worn" in s.__dict__:
        o.worn = s.worn
    c = u["fn"](o, **over)
    if o is s:
        return c

    def pick(v, d):
        v = d if v is True else v
        return None if not v else (v, {}) if isinstance(v, str) else v
    g = pick(gear, u["gear"])
    if g:
        from . import gear as gear_
        gear_.wear(s, g[0], wear=.15 + .6 * worn(o), **g[1])
    h = pick(hat, u["hat"])
    if h:
        s.hat(h[0], **{**dict(wear=.1 + .7 * worn(o)), **h[1]})
    f = (u["shoes"] if shoes is True else (shoes, None, {}) if isinstance(shoes, str) else shoes)
    if f:
        s.shoes(f[0], f[1], **{**(dict(wear=.2 + .6 * worn(o)) if f[0] not in (None, "bare") else {}), **f[2]})
    for w in (u["weapon"] if weapon is True else [weapon] if isinstance(weapon, (str, tuple)) else weapon or []):
        w = (w, {}) if isinstance(w, str) else w
        s.weapon(w[0], **w[1])
    return c


_BESS, _CHARLE = [("brown bess", _R(bayonet=True))], [("charleville", _R(bayonet=True))]
_TRI = lambda **k: ("tricorne", k)


# ---------------------------------------------------------------- Britain
@uniform("british line 1745", "1740-1767", _TRI(trim="white"), _GAITER("long gaiters"), ("line 18th century", {}), _BESS)
def _(o, coat_="madder", facing="blue", lace="white", legs="madder", waist="madder", **k):
    """red coat with wide laced lapels, red waistcoat and breeches, long white gaiters"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1750, lace=_R(m=lace, kind="bar", length=(5, 5)))
    return coat(o, coat_, facing, **{**_R(date=1748, lace=_R(m=lace, kind="square", length=6.5), edge=lace), **k})


@uniform("british line 1776", "1768-1797", _TRI(trim="white"), _GAITER("half gaiters"), ("line 18th century", _R(color="white")), _BESS)
def _(o, coat_="madder", facing="blue", lace="white", legs="white", waist="white", **k):
    """the redcoat of the American war: slim coat, lapels and round cuffs with regimental lace, white waistcoat and breeches"""
    breeches(o, legs), stock(o), waistcoat(o, waist, 1775)
    return coat(o, coat_, facing, **{**_R(date=1776, lining="white", lace=_R(m=lace, kind="square", length=6, h=2.6), collar=_R(height=3.0, front=2.6, gap=(1.6, 2.2)), shoulder="strap", cuff=_R(kind="round", height=8.5, bars=_R(m=lace, n=4))), **k})


@uniform("british line 1812", "1802-1829", ("shako belgic", {}), ("ankle boot", None, _R(legs=_R(kind="half gaiters", color="#5b5954"))), ("napoleonic british", {}), _BESS)
def _(o, coat_="madder", facing="blue", lace="white", legs="grey", flank=False, **k):
    """Wellington's infantry: single-breasted red coatee, paired lace loops, grey trousers. flank=True: wings of the grenadier and light companies"""
    trousers(o, legs), stock(o)
    return coatee(o, coat_, facing, **{**_R(lace=_R(m=lace, kind="square", length=(9, 6.5), pairs=True), cuff=_R(kind="round", bars=_R(m=lace, n=4)), shoulder=["strap", _R(kind="wings", lace=lace, stripes=6)] if flank else _R(kind="strap", lace=lace)), **k})


@uniform("95th rifles", "1800-1815", ("shako rifles", {}), ("ankle boot", None, _R(legs=_R(kind="half gaiters", color="#1c1b1a"))), ("rifleman 95th", {}), [("baker", _R(sling="leather #1d1916"))])
def _(o, coat_="rifle", facing="black", legs="rifle", pipe="white", **k):
    """dark green jacket with three rows of white metal buttons, black collar and pointed cuffs edged white, black belts"""
    trousers(o, legs, cut="tight"), stock(o)
    return jacket(o, coat_, facing, **{**_R(rows=3, buttons=12, hem=7.72, pipe=pipe, button="tin", collar=_R(height=6.5, front=5.4), cuff=_R(kind="pointed", height=5), shoulder=_R(kind="strap", pipe=pipe, m=facing)), **k})


@uniform("light dragoon 1796", "1796-1811", ("helmet light dragoon", {}), ("hussar boot", None, {}), ("cavalry", _R(color="white")), ["sabre_1796"])
def _(o, coat_="navy", facing="buff", lace="white", legs="white", **k):
    """dark blue jacket braided with white cord in three rows of buttons, white leather breeches, short boots"""
    breeches(o, legs, length=.62, knee=None, tight=True), stock(o)
    return dolman(o, coat_, facing, lace, **{**_R(rows=16, columns=3, width=(11.5, 6.0), knot="small", ends="none", button="tin", kind="dome", seams_braid=False), **k})


@uniform("scots greys 1815", "1812-1815", ("bearskin scots greys", {}), ("ankle boot", None, _R(spurs="steel")), ("cavalry", _R(color="white")), ["pallasch_an13"])
def _(o, coat_="scarlet", facing="blue", lace="yellow", line="blue", legs="grey", stripe="blue", **k):
    """heavy dragoon of Waterloo: short red jacket hooked down the front between two bands of yellow lace with a blue line, striped girdle, grey overalls"""
    overalls(o, legs, (stripe, 3.4), leather=None), stock(o)
    c = coatee(o, coat_, facing, **{**_R(breast="laced", lace=_R(m=lace, w=2.6, line=line), tails="short", lining=facing, cuff=_R(kind="pointed", height=6, dip=5, lace=lace, lw=1.8), collar=_R(height=6.5, front=5.5, lace=lace, lw=1.6), shoulder=_R(kind="strap", m=facing, lace=lace)), **k})
    girdle(o, lace, line)
    return c


@uniform("royal horse artillery 1815", "1800-1828", ("helmet royal horse artillery", {}), ("ankle boot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["sabre_1796"])
def _(o, coat_="navy", facing="scarlet", lace="yellow", legs="grey", stripe="red", **k):
    """dark blue jacket covered with yellow cord, red collar and cuffs, grey overalls with a red stripe"""
    overalls(o, legs, (stripe, 3.4)), stock(o)
    return dolman(o, coat_, facing, lace, **{**_R(rows=18, columns=3, width=(12.5, 6.0), knot="small", ends="none", kind="dome"), **k})


@uniform("royal artillery 1812", "1802-1828", ("shako belgic", {}), ("ankle boot", None, {}), ("napoleonic british", _R(pack=None)), ())
def _(o, coat_="navy", facing="red", lace="yellow", legs="grey", **k):
    """foot gunner: dark blue coatee, red facings, yellow loops"""
    trousers(o, legs), stock(o)
    return coatee(o, coat_, facing, **{**_R(lace=_R(m=lace, kind="bastion", length=(8, 6)), cuff=_R(kind="round", bars=_R(m=lace, n=4)), shoulder=_R(kind="strap", lace=lace)), **k})


@uniform("fencible 1795", "1793-1815", ("round hat", {}), _GAITER("gaiters"), ("napoleonic british", _R(pack=None)), _BESS)
def _(o, coat_="madder", facing="yellow", legs="white", lace=None, **k):
    """volunteer or fencible: plain red coatee without lace, white breeches, black gaiters"""
    breeches(o, legs, knee=None), stock(o)
    return coatee(o, coat_, facing, **{**_R(lace=lace, tails="mid", button="tin"), **k})


# ---------------------------------------------------------------- France
@uniform("garde nationale 1789", "1789-1795", ("bicorne", _R(cockade="blue,white,red")), _GAITER("gaiters"), ("line 18th century", _R(color="white")), _CHARLE)
def _(o, coat_="blue", facing="white", legs="white", collar="red", epaulettes_="red", **k):
    """blue coat, white lapels piped red, red collar and cuffs, white waistcoat and breeches; the coat of the Revolution's armies"""
    breeches(o, legs, knee=None), stock(o, "linen #dcd5c4"), waistcoat(o, "white", 1790)
    return coat(o, coat_, facing, **{**_R(date=1790, lining="white", pipe="red", collar=_R(height=4.5, front=4.0, m=collar, pipe="white", gap=(1.2, 1.8)), cuff=_R(kind="round", height=8, m="red", pipe="white"), shoulder=_R(kind="fringe", m=epaulettes_) if epaulettes_ else "strap"), **k})


@uniform("french line 1806", "1804-1812", ("shako french line", {}), _GAITER("gaiters"), ("napoleonic french", {}), _CHARLE)
def _(o, coat_="blue", facing="white", legs="white", collar="red", shoulder=None, **k):
    """long-tailed blue coat with white lapels cut away over the waistcoat, red collar and cuffs"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, "white", 1800)
    return coatee(o, coat_, facing, **{**_R(breast="cutaway", tails="long", pipe="red", collar=_R(m=collar, pipe="white", height=6.5, front=5.4), cuff=_R(kind="brandenburg", m="red", pipe="white"), shoulder=shoulder or _R(kind="strap", pipe="red")), **k})


@uniform("voltigeur 1812", "1812-1820", ("shako french voltigeur", {}), _GAITER("gaiters"), ("napoleonic french", {}), _CHARLE)
def _(o, coat_="blue", facing="white", legs="white", collar="yellow", shoulder=None, **k):
    """light company after 1812: short coat closed to the waist with white lapels, yellow collar, green and yellow epaulettes"""
    breeches(o, legs, knee=None), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="plastron", tails="short", pipe="red", collar=_R(m=collar, pipe="blue"), cuff=_R(kind="brandenburg", m="red", pipe="white"), shoulder=shoulder or _R(kind="fringe", m="green", crescent="yellow", board="green"), plast=_R(top=9.0, waist=5.8)), **k})


@uniform("chasseur garde 1805", "1800-1815", ("busby chasseur", {}), ("hussar boot", None, _R(spurs="steel")), ("hussar", _R(color="white", face="green", emblem="eagle")), ["sabre_hussar"])
def _(o, coat_="chasseur", facing="red", lace="aurora", legs="chasseur", pelisse_="red", fur="#1c1816", **k):
    """mounted chasseur of the Guard: green dolman, red fur-edged pelisse on the shoulder, orange braid, barrel sash"""
    breeches(o, legs, length=.93, knee=None, tight=True, fall=False, knots=lace, piping=lace)
    c = dolman(o, coat_, facing, lace, **k)
    barrelsash(o, "green", "red")
    if pelisse_:
        slung(o, pelisse_, fur, lace)
    return c


@uniform("french hussar 1807", "1792-1815", ("shako", {}), ("hussar boot", None, _R(spurs="steel")), ("hussar", _R(color="white", face="red", emblem="eagle")), ["sabre_hussar"])
def _(o, coat_="blue", facing="red", lace="yellow", legs="blue", pelisse_="blue", fur="#1c1816", **k):
    """hussar of the line: dolman, slung pelisse, barrel sash; colours by regiment"""
    return UNIFORMS["chasseur garde 1805"]["fn"](o, coat_, facing, lace, legs, pelisse_, fur, **k)


@uniform("french cuirassier 1812", "1803-1815", ("helmet cuirassier", {}), ("heavy jackboot", None, _R(spurs="steel")), ("cavalry", _R(color="buff", carbine=False)), ["pallasch_an13"])
def _(o, coat_="blue", facing="red", legs="white", shoulder="fringe", **k):
    """short blue coat with red epaulettes for under the cuirass (GUIDE_armour: cuirass(o, "french") after the coat)"""
    breeches(o, legs, length=.62, knee=None, tight=True), stock(o)
    return coatee(o, coat_, facing, **{**_R(tails="short", lining=facing, cuff="brandenburg", shoulder=shoulder), **k})


@uniform("french cuirassier 1870", "1854-1880", ("helmet cuirassier 1870", {}), ("riding boot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["pallasch_an13"])
def _(o, coat_="navy", facing="red", legs="red", stripe="navy", shoulder="fringe", **k):
    """dark blue tunic, red epaulettes, madder trousers with a dark stripe"""
    breeches(o, legs, length=.72, knee=None, stripe=(stripe, 4), fall=False)
    return tunic(o, coat_, facing, **{**_R(hem=6.2, flare=3, shoulder=shoulder, pipe="red", cuff="brandenburg"), **k})


# ---------------------------------------------------------------- Spain
@uniform("walloon guard 1704", "1704-1750", _TRI(trim="white", cockade="red"), ("buckle shoe", None, {}), ("line 18th century", _R(canteen=None)), _CHARLE)
def _(o, coat_="blue", facing="red", lace="white", legs="red", waist="red", stockings="red", **k):
    """long wide coat with great cuffs, every buttonhole laced, red waistcoat, breeches and stockings"""
    o.tight("stockings", cl(stockings, o, "wool"), t=(.5, 1.0)), breeches(o, legs), stock(o, "linen #dcd5c4"), waistcoat(o, waist, 1725, lace=lace)
    return coat(o, coat_, facing, **{**_R(date=1722, breast="plain", turn=False, lace=_R(m=lace, kind="pointed", length=8, h=2.4), cuff=_R(kind="boot", height=15, out=1.2, flare=1.6, buttons=3), button="tin"), **k})


@uniform("walloon guard 1750", "1750-1790", ("bearskin spanish", {}), _GAITER("long gaiters"), ("line 18th century", _R(color="white")), _CHARLE)
def _(o, coat_="blue", facing="red", lace="white", legs="red", waist="red", **k):
    """grenadier of the Walloon Guard: dark blue coat, red lapels, cuffs and turnbacks with white lace"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1755, edge=lace)
    return coat(o, coat_, facing, **{**_R(date=1758, lace=_R(m=lace, kind="pointed", length=6.5), edge=lace, button="tin"), **k})


@uniform("spanish dragoon 1770", "1735-1805", ("bicorne", _R(cockade="red")), ("riding boot", None, _R(spurs="steel")), ("cavalry", _R(color="buff")), ["pallasch"])
def _(o, coat_="yellow", facing="crimson", legs="yellow", waist="yellow", lace=None, **k):
    """yellow coat, waistcoat and breeches with coloured lapels and cuffs"""
    breeches(o, legs, length=.62, knee=None), stock(o), waistcoat(o, waist, 1775)
    return coat(o, coat_, facing, **{**_R(date=1775, lace=lace, button="tin", shoulder="contre"), **k})


@uniform("coracero 1810", "1810-1814", ("helmet cuirassier", {}), ("riding boot", None, _R(spurs="steel")), ("cavalry", _R(color="buff", carbine=False)), ["pallasch_an13"])
def _(o, coat_="scarlet", facing="sky", legs="blue", shoulder=None, **k):
    """Spanish cuirassier of the Peninsular War: red coat for under a captured French cuirass"""
    breeches(o, legs, length=.72, knee=None, tight=True), stock(o)
    return coatee(o, coat_, facing, **{**_R(tails="short", lining=facing, button="tin", shoulder=shoulder or _R(kind="fringe", m="red")), **k})


@uniform("spanish artillery 1780", "1760-1815", ("bicorne", _R(cockade="red", trim="gold")), _GAITER("gaiters"), ("line 18th century", _R(color="white")), ())
def _(o, coat_="blue", facing="red", lace="gold", legs="blue", waist="red", **k):
    """Royal Artillery: blue coat, red collar, cuffs, lining and waistcoat, gold loops"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1780)
    return coat(o, coat_, facing, **{**_R(date=1782, breast="plain", collar=_R(height=4, front=3.4, gap=(1.4, 2)), lace=_R(m=lace, kind="bar", length=6, w=1.0)), **k})


# ---------------------------------------------------------------- Prussia
@uniform("prussian line 1756", "1740-1786", _TRI(trim="white", plume=None), _GAITER("gaiters", height=58), ("line 18th century", _R(color="white", haversack=True)), [("potsdam", _R(bayonet=True))])
def _(o, coat_="prussian", facing="red", lace=None, legs="cream", waist="cream", **k):
    """Frederick's musketeer: tight short blue coat, narrow red lapels, red turnbacks, straw-white waistcoat and breeches, black gaiters over the knee"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1770)
    return coat(o, coat_, facing, **{**_R(date=1768, hem=4.9, lace=lace, cuff=_R(kind="swedish", height=8), collar=_R(height=2.4, front=2.2, gap=(1.6, 2.0)), ease=_R(chest=1.1, waist=.7, hip=1.8), shoulder="strap"), **k})


@uniform("garde du corps", "1843-1914", ("helmet garde du corps", {}), ("heavy jackboot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["pallasch"])
def _(o, coat_="white", facing="red", lace="silver", line="red", legs="white", **k):
    """white tunic with silver and red bands, red collar and cuffs, for under the steel cuirass"""
    breeches(o, legs, length=.62, knee=None, tight=True)
    return tunic(o, coat_, facing, **{**_R(hem=6.0, flare=3, bands=_R(m=lace, w=2.8, line=line), collar=_R(height=5, lace=lace, lw=1.6), cuff=_R(kind="swedish", lace=lace, lw=1.6), shoulder=_R(kind="strap", m=facing, lace=lace), button="silver"), **k})


@uniform("prussian landwehr 1813", "1813-1815", ("landwehr cap", {}), ("ankle boot", None, _R(legs=_R(kind="half gaiters", color="#23211f"))), ("napoleonic prussian", _R(pack=None, color="black")), [("potsdam", _R(bayonet=True))])
def _(o, coat_="prussian", facing="red", legs="linen #bdb296", **k):
    """militia against Napoleon: blue Litewka to the knee with two rows of buttons, coloured collar, linen trousers"""
    trousers(o, legs, stuff_="linen")
    return tunic(o, coat_, None, **{**_R(rows=2, buttons=6, hem=4.5, flare=8, button="tin", collar=_R(height=5.5, m=facing), cuff=_R(kind="round", pipe=facing), shoulder=_R(kind="strap", m=facing)), **k})


@uniform("prussian line 1813", "1808-1840", ("shako prussian", {}), ("ankle boot", None, _R(legs="half gaiters")), ("napoleonic prussian", {}), [("potsdam", _R(bayonet=True))])
def _(o, coat_="prussian", facing="red", legs="grey", **k):
    """dark blue double-breasted coatee, red collar and Brandenburg cuffs, grey trousers"""
    trousers(o, legs), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="double", buttons=8, lining="red", cuff=_R(kind="brandenburg", flap=_R(m=coat_)), shoulder=_R(kind="strap", m="white")), **k})


@uniform("garde jager 1860", "1843-1914", ("shako jager", {}), ("jackboot", None, {}), ("napoleonic prussian", _R(color="black")), [("dreyse", _R(bayonet=False))])
def _(o, coat_="chasseur", facing="red", lace="yellow", legs="#33343a", **k):
    """dark green tunic, red collar with yellow Litzen, red Swedish cuffs, dark trousers with red piping"""
    trousers(o, legs, stripe=("red", .5), tuck=.55)
    return tunic(o, coat_, facing, **{**_R(buttons=8, edge="red", tails="waffenrock", pipe="red", collar=_R(height=4.4, bars=(lace, 6, 2)), cuff=_R(kind="swedish", bars=_R(m=lace, n=2)), shoulder=_R(kind="strap", m=facing)), **k})


@uniform("prussian gunner 1870", "1843-1914", ("pickelhaube artillery", {}), ("jackboot", None, {}), None, ())
def _(o, coat_="prussian", facing="black", legs="#3a3b40", **k):
    """dark blue tunic, black collar and cuffs piped red, dark trousers in marching boots"""
    trousers(o, legs, stripe=("red", .5), tuck=.55)
    c = tunic(o, coat_, facing, **{**_R(buttons=8, edge="red", tails="waffenrock", pipe="red", cuff="swedish", shoulder=_R(kind="strap", m="red")), **k})
    swordbelt(o, m="white", plate="rect")
    return c


# ---------------------------------------------------------------- Austria-Hungary
@uniform("austrian line 1809", "1798-1835", ("shako austrian", {}), _GAITER("gaiters"), ("napoleonic austrian", {}), _CHARLE)
def _(o, coat_="white", facing="light", legs="white", hungarian=False, **k):
    """white short-tailed coat with coloured collar, cuffs and turnbacks; hungarian=True (or "hungarian line 1809"): tight blue breeches with yellow-black cord and pointed cuffs"""
    if hungarian:
        breeches(o, "royal", length=.94, knee=None, tight=True, fall=False, knots="yellow", piping="yellow")
    else:
        breeches(o, legs, knee=None)
    stock(o)
    return coatee(o, coat_, facing, **{**_R(buttons=9, lining=facing, button="tin", cuff=_R(kind="pointed", bars=_R(m="white", n=1)) if hungarian else "round", shoulder=_R(kind="strap", m=coat_, pipe=facing), back=True), **k})


@uniform("hungarian line 1809", "1798-1848", ("shako austrian", {}), ("ankle boot", None, {}), ("napoleonic austrian", {}), _CHARLE)
def _(o, **k):
    """Hungarian infantry: white coat, tight light blue breeches with knots, laced ankle boots"""
    return UNIFORMS["austrian line 1809"]["fn"](o, hungarian=True, **k)


@uniform("austrian cuirassier 1809", "1798-1850", ("helmet austrian", {}), ("heavy jackboot", None, _R(spurs="steel")), ("cavalry", _R(color="white")), ["pallasch"])
def _(o, coat_="white", facing="red", legs="white", **k):
    """white coat with coloured facings, for under the black breastplate (cuirass(o, "austrian"))"""
    breeches(o, legs, length=.62, knee=None, tight=True), stock(o)
    return coatee(o, coat_, facing, **{**_R(lining=facing, button="tin", shoulder=_R(kind="strap", m=coat_, pipe=facing)), **k})


@uniform("austrian gunner 1780", "1757-1809", ("felt hat", _R(color="black")), _GAITER("gaiters"), ("line 18th century", _R(color="white", haversack=False, canteen=None)), ())
def _(o, coat_="brown", facing="red", legs="brown", waist="brown", **k):
    """roe-brown coat with red collar, cuffs and turnbacks"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1780)
    return coat(o, coat_, facing, **{**_R(date=1785, breast="closed", collar=_R(height=4, front=3.4, gap=(.6, 1.2)), shoulder="strap", open_=.2), **k})


@uniform("grenzer 1809", "1798-1848", ("shako austrian", {}), ("ankle boot", None, {}), ("napoleonic austrian", _R(color="black")), _CHARLE)
def _(o, coat_="brown", facing="orange", legs="light", **k):
    """soldier of the military frontier: brown coat, tight light blue breeches, black belts"""
    breeches(o, legs, length=.94, knee=None, tight=True, fall=False, knots="yellow", piping="yellow"), stock(o)
    return coatee(o, coat_, facing, **{**_R(buttons=9, lining=facing, cuff=_R(kind="pointed", bars=_R(m="white", n=1)), shoulder=_R(kind="strap", m="black")), **k})


@uniform("uhlan 1809", "1790-1850", ("czapka austrian", {}), ("ankle boot", None, _R(spurs="steel")), ("cavalry", _R(color="white")), ["uhlan_lance"])
def _(o, coat_="green", facing="red", legs="green", girdle_=("yellow", "black"), **k):
    """lancer: green kurtka with red plastron, overalls with a red stripe, striped girdle; other nations: change the colours"""
    overalls(o, legs, ("red", 3.4)), stock(o)
    c = kurtka(o, coat_, facing, **k)
    girdle(o, *girdle_)
    return c


# ---------------------------------------------------------------- Russia
@uniform("preobrazhensky 1812", "1807-1825", ("shako russian grenadier", {}), ("ankle boot", None, _R(legs=_R(kind="half gaiters", color="#cfc7b3"))), ("napoleonic russian", {}), [("russian 1808", _R(bayonet=True))])
def _(o, coat_="chasseur", facing="red", lace="yellow", legs="white", **k):
    """Russian Guard infantry: dark green double-breasted coatee, red collar and cuff flaps with yellow lace bars, white trousers"""
    trousers(o, legs), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="double", buttons=6, lining="red", collar=_R(height=7, front=5.8, bars=(lace, 7, 2)), cuff=_R(kind="brandenburg", flap=_R(m=facing, bars=_R(m=lace, n=3))), shoulder=_R(kind="strap", m="red")), **k})


@uniform("russian jager 1812", "1802-1825", ("shako russian", {}), ("ankle boot", None, {}), ("napoleonic russian", _R(color="black")), [("russian 1808", _R(bayonet=True))])
def _(o, coat_="chasseur", facing="chasseur", pipe="red", legs="chasseur", **k):
    """Bagration's light infantry: all in dark green with red piping, black belts"""
    trousers(o, legs, stripe=(pipe, .6)), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="double", buttons=6, lining=coat_, pipe=pipe, cuff="brandenburg", shoulder=_R(kind="strap", m="yellow")), **k})


@uniform("chevalier guard 1812", "1799-1825", ("helmet chevalier guard", {}), ("heavy jackboot", None, _R(spurs="steel")), ("cavalry", _R(color="white")), ["pallasch"])
def _(o, coat_="white", facing="red", lace="silver", legs="white", **k):
    """white jacket hooked between two bands of silver lace, red collar and cuffs, for under the black cuirass (cuirass(o, "russian"))"""
    breeches(o, legs, length=.62, knee=None, tight=True), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="laced", lace=_R(m=lace, w=2.6, line=facing), lining=facing, collar=_R(height=6.5, bars=(lace, 6, 2)), cuff=_R(kind="swedish", bars=_R(m=lace, n=2)), shoulder=_R(kind="strap", m=facing), button="tin"), **k})


@uniform("russian gunner 1812", "1805-1825", ("shako russian", {}), ("ankle boot", None, {}), ("napoleonic russian", _R(pack=None)), ())
def _(o, coat_="chasseur", facing="black", pipe="red", legs="chasseur", **k):
    """dark green double-breasted coatee, black collar and cuffs piped red"""
    trousers(o, legs), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="double", buttons=6, lining="red", pipe=pipe, cuff="brandenburg", shoulder=_R(kind="strap", m="red")), **k})


@uniform("opolchenie 1812", "1812", ("opolchenie cap", {}), ("russian boot", None, {}), None, ["topor"])
def _(o, coat_="grey", legs="linen #b3a88c", sash_="red", **k):
    """peasant militia: grey kaftan crossed over and tied with a sash, wide trousers in boots"""
    trousers(o, legs, cut="wide", tuck=.55, stuff_="linen")
    return kaftan(o, coat_, sash_=sash_, **k)


# ---------------------------------------------------------------- United States
@uniform("provincial 1756", "1754-1763", _TRI(trim="silver"), _GAITER("gaiters"), ("line 18th century", {}), _BESS)
def _(o, coat_="blue", facing="red", legs="blue", waist="red", lace=None, edge="silver", **k):
    """Virginia Regiment of the French and Indian War (Washington's uniform in Peale's portrait): blue coat, red lapels, cuffs and lining, red waistcoat edged with silver"""
    breeches(o, legs, knee=None), stock(o, "linen #dcd5c4"), waistcoat(o, waist, 1758, edge=edge)
    return coat(o, coat_, facing, **{**_R(date=1758, lace=lace, button="brass"), **k})


@uniform("continental 1779", "1775-1783", _TRI(trim=None, cockade="black,white"), ("buckle shoe", None, {}), ("line 18th century", _R(color="white")), _CHARLE)
def _(o, coat_="blue", facing="red", legs="linen #cfc6ae", waist="white", lace=None, **k):
    """Continental Army: blue coat with facings by state (red: Pennsylvania to Virginia, white: New England, buff: New York), white lining, linen overalls"""
    trousers(o, legs, cut="tight", fall=True, stuff_="linen"), stock(o), waistcoat(o, waist, 1778)
    return coat(o, coat_, facing, **{**_R(date=1778, lining="white", lace=lace, button="tin", collar=_R(height=3.0, front=2.6, gap=(1.4, 2.0))), **k})


@uniform("morgan rifleman", "1775-1783", ("round hat rifleman", {}), ("woodland moccasin", None, {}), ("hunter", {}), ["kentucky"])
def _(o, coat_="linen #a08a62", legs="linen #8d7c5c", belt="brown", **k):
    """Morgan's Riflemen: fringed linen hunting shirt with cape, belted, linen overalls, long rifle"""
    trousers(o, legs, cut="tight", stuff_="linen")
    c = huntingshirt(o, coat_, **k)
    if belt:
        swordbelt(o, m=belt, plate=None, w=4.5)
    return c


@uniform("minuteman 1775", "1770-1783", _TRI(color="#2a2420", trim=None, cockade=None), ("buckle shoe", None, {}), ("hunter", {}), _BESS)
def _(o, shirt_="linen #d3cab4", legs="snuff", waist="brown", stockings="grey", rolled=True, coat_=None, **k):
    """farmer called from the field: linen shirt with rolled sleeves, waistcoat, breeches, grey stockings; coat_="butternut": with a plain coat"""
    shirt(o, shirt_, rolled=rolled and not coat_, under=bool(coat_))
    o.tight("stockings", cl(stockings, o, "wool"), t=(.5, 1.0)), breeches(o, legs, button="tin")
    c = waistcoat(o, waist, 1778, button="tin", vee=4.5, **({} if coat_ else k))
    return coat(o, coat_, coat_, **{**_R(date=1775, breast="plain", button="tin"), **k}) if coat_ else c


@uniform("union infantry", "1861-1865", ("forage cap union", {}), ("brogan", None, {}), ("union infantry", {}), [("springfield 1861", _R(bayonet=True))])
def _(o, coat_="navy", legs="kersey", **k):
    """the Union soldier on campaign: dark blue four-button sack coat, sky blue trousers"""
    trousers(o, legs)
    return sackcoat(o, coat_, **k)


@uniform("union frock", "1858-1872", ("hardee hat", {}), ("brogan", None, {}), ("union infantry", {}), [("springfield 1861", _R(bayonet=True))])
def _(o, coat_="navy", facing="sky", legs="kersey", chevrons_=0, **k):
    """regulation dress coat of the US infantry: nine buttons, light blue piping on collar and cuffs (Iron Brigade: hardee hat). chevrons_=2 corporal, 3 sergeant"""
    trousers(o, legs, stripe=("navy", 1.2) if chevrons_ == 2 else ("navy", 3.8) if chevrons_ else None)
    c = tunic(o, coat_, None, **{**_R(buttons=9, hem=4.7, pipe=facing, cuff=_R(kind="slash", height=7), collar=4.0), **k})
    if chevrons_:
        chevrons(o, c, chevrons_, facing)
    return c


@uniform("union cavalry", "1855-1872", ("forage cap cavalry", {}), ("riding boot", None, _R(spurs="brass", height=30)), ("union cavalry", {}), ["sabre_1860"])
def _(o, coat_="navy", facing="yellow", legs="kersey", stripe=None, chevrons_=0, **k):
    """shell jacket edged with yellow braid, sky blue trousers with doubled seat; facing="red": artillery"""
    trousers(o, legs, stripe=stripe or ((facing, 1.2) if chevrons_ == 2 else (facing, 3.8) if chevrons_ else None), tuck=.62)
    c = jacket(o, coat_, None, **{**_R(buttons=12, hem=7.66, dip=1.4, edge=facing, ew=1.3, collar=_R(height=5.2, front=4.6, bars=(facing, 5.5, 2)), cuff=_R(kind="turned", dip=6, height=7), back=True), **k})
    if chevrons_:
        chevrons(o, c, chevrons_, facing)
    return c


@uniform("union artillery", "1855-1872", ("forage cap artillery", {}), ("brogan", None, {}), None, ())
def _(o, coat_="navy", facing="red", legs="kersey", **k):
    """gunner: shell jacket edged with red braid, sky blue trousers, sabre belt"""
    trousers(o, legs)
    c = jacket(o, coat_, None, **{**_R(buttons=12, hem=7.66, dip=1.4, edge=facing, ew=1.3, collar=_R(height=5.2, front=4.6, bars=(facing, 5.5, 2)), cuff=_R(kind="turned", dip=6, height=7), back=True), **k})
    swordbelt(o, m="black", plate="eagle")
    return c


@uniform("confederate infantry", "1861-1865", ("slouch hat", _R(color="#6f6557")), ("brogan", None, {}), ("union infantry", _R(color="brown", belt="frame", plate="plain")), [("enfield 1853", _R(bayonet=True))])
def _(o, coat_="pike", facing=None, legs="butternut", **k):
    """grey shell jacket, butternut trousers"""
    trousers(o, legs)
    return jacket(o, coat_, facing, **{**_R(buttons=8, hem=7.55, dip=1.0, collar=4.6, lining="natural"), **k})


# ---------------------------------------------------------------- Latin America
@uniform("mexican permanente 1836", "1833-1848", ("shako mexican", {}), ("ankle boot", None, {}), ("line 1840", _R(color="white")), [("india pattern", _R(bayonet=True))])
def _(o, coat_="blue", facing="red", legs="white", shoulder=None, **k):
    """Santa Anna's line infantry: dark blue coatee with red plastron, collar, cuffs and turnbacks, white summer trousers"""
    trousers(o, legs, stuff_="linen"), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="plastron", lining=facing, pipe="white", buttons=8, plast=_R(top=9.5, waist=5.4), cuff="brandenburg", shoulder=shoulder or _R(kind="strap", pipe=facing)), **k})


@uniform("mexican cavalry 1840", "1833-1848", ("helmet dragoon", {}), ("ankle boot", None, _R(spurs="steel")), ("cavalry", _R(color="white")), ["uhlan_lance"])
def _(o, coat_="scarlet", facing="green", legs="grey", stripe="red", **k):
    """line cavalry: red coatee with green collar, cuffs and plastron, grey overalls strapped with leather"""
    overalls(o, legs, (stripe, 3)), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="plastron", lining=facing, buttons=8, shoulder=_R(kind="scale")), **k})


@uniform("tulancingo cuirassier", "1842-1848", ("helmet mexican", {}), ("riding boot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["pallasch_an13"])
def _(o, coat_="light", facing="crimson", legs="crimson", stripe="light", shoulder="bullion", **k):
    """light blue coatee with crimson facings and crimson trousers, for under the brass cuirass (cuirass(o, "brass"))"""
    breeches(o, legs, length=.72, knee=None, stripe=(stripe, 3), fall=False), stock(o)
    return coatee(o, coat_, facing, **{**_R(lining=facing, button="tin", shoulder=_R(kind=shoulder, m="silver")), **k})


@uniform("mexican artillery 1845", "1833-1848", ("shako mexican", {}), ("ankle boot", None, {}), ("line 1840", _R(color="white", pack=None)), ())
def _(o, coat_="navy", facing="crimson", legs="navy", stripe="crimson", **k):
    """dark blue coatee with crimson collar, cuffs and turnbacks, blue trousers with a crimson stripe"""
    trousers(o, legs, stripe=(stripe, 3)), stock(o)
    return coatee(o, coat_, facing, **{**_R(lining=facing, pipe=facing, edge=facing, cuff="brandenburg", shoulder=_R(kind="contre", m="red")), **k})


@uniform("vencedor boyaca", "1817-1824", ("straw hat torn", {}), ("bare", None, _R(dirt=.6)), ("napoleonic british", _R(pack=None)), _BESS)
def _(o, coat_="blue", facing="red", legs="linen #b9ae93", torn=.7, patched=4, **k):
    """Bolivar's infantry after the march over the Andes: torn and patched blue coatee, ragged linen trousers, bare feet"""
    p = trousers(o, legs, length=.86, stuff_="linen", torn=torn)
    if patched:
        patches(o, p, 3, legs=True)
    c = coatee(o, coat_, facing, **{**_R(lining="natural", torn=torn, collar=_R(height=6, front=4.8, gap=(1.5, 3.0)), pipe="yellow"), **k})
    if patched:
        patches(o, c, patched)
    return c


@uniform("pardo militia 1790", "1770-1815", ("bicorne", _R(cockade="red")), _GAITER("gaiters"), ("line 18th century", _R(color="white")), _CHARLE)
def _(o, coat_="blue", facing="red", legs="white", waist="white", **k):
    """colonial militia of free coloured men: blue coat, red facings, white waistcoat and breeches"""
    breeches(o, legs, knee=None), stock(o), waistcoat(o, waist, 1788)
    return coat(o, coat_, facing, **{**_R(date=1790, collar=_R(height=4, front=3.4, gap=(1.4, 2)), button="tin", shoulder="contre"), **k})


@uniform("husar de bolivar", "1815-1830", ("busby", {}), ("hussar boot", None, _R(spurs="steel")), ("hussar", _R(color="white", face="red")), ["sabre_hussar"])
def _(o, coat_="scarlet", facing="blue", lace="gold", legs="blue", sash_="crimson", **k):
    """red dolman with gold braid, blue collar, cuffs and breeches"""
    breeches(o, legs, length=.93, knee=None, tight=True, fall=False, piping=lace)
    c = dolman(o, coat_, facing, lace, **k)
    barrelsash(o, sash_, "yellow")
    return c


@uniform("peru confederation 1836", "1836-1839", ("shako peruvian", {}), ("ankle boot", None, {}), ("line 1840", _R(color="white")), [("india pattern", _R(bayonet=True))])
def _(o, coat_="scarlet", facing="green", legs="white", **k):
    """infantry of the Peru-Bolivian Confederation: red coatee with green facings (Bolivian battalions), white trousers"""
    trousers(o, legs, stuff_="linen"), stock(o)
    return coatee(o, coat_, facing, **{**_R(lining="white", pipe="yellow", cuff="brandenburg", shoulder=_R(kind="contre", m="green")), **k})


@uniform("peruvian lancer", "1821-1845", ("shako peruvian hussar", {}), ("ankle boot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["uhlan_lance"])
def _(o, coat_="blue", facing="red", legs="grey", girdle_=("red", "white"), **k):
    """blue kurtka with red plastron, grey overalls with a red stripe"""
    overalls(o, legs, ("red", 3)), stock(o)
    c = kurtka(o, coat_, facing, **k)
    girdle(o, *girdle_)
    return c


@uniform("voluntario da patria", "1865-1870", ("kepi brazilian", {}), ("brogan", None, _R(legs=_R(kind="half gaiters", color="#1f1d1b"))), ("union infantry", _R(plate="plain", belt="plain", box="plain", canteen="wood")), [("minie", _R(bayonet=True))])
def _(o, coat_="blue", facing="red", legs="white", **k):
    """Brazil in the Paraguayan War: dark blue blouse with nine buttons, white trousers in short gaiters, black belts"""
    trousers(o, legs, stuff_="linen")
    c = tunic(o, coat_, None, **{**_R(buttons=8, hem=5.7, flare=4, collar=_R(height=4.2, m=facing), cuff=_R(kind="round", pipe=facing), ease=_R(chest=2.0, waist=1.6, hip=2.2)), **k})
    swordbelt(o, m="black", plate="rect")
    return c


@uniform("dragao da independencia", "1822-1831", ("helmet brazilian", {}), ("riding boot", None, _R(spurs="steel")), ("cavalry", _R(color="white", carbine=False)), ["pallasch_an13"])
def _(o, coat_="white", facing="red", legs="white", shoulder=None, **k):
    """Dom Pedro's guard of honour: white coatee, red plastron, collar and cuffs, gold epaulettes, high boots"""
    breeches(o, legs, length=.62, knee=None, tight=True), stock(o)
    return coatee(o, coat_, facing, **{**_R(breast="plastron", lining=facing, buttons=8, plast=_R(top=9.8, waist=5.4), shoulder=shoulder or _R(kind="fringe", m="gold")), **k})


@uniform("zuavo baiano", "1865-1870", ("kepi zouave", {}), ("ankle boot", None, _R(legs=_R(kind="half gaiters", color="#cfc7b3"))), ("union infantry", _R(plate="plain", belt="plain", box="plain", canteen="wood")), [("minie", _R(bayonet=True))])
def _(o, coat_="navy", trim="yellow", legs="red", vest="green", sash_="red", **k):
    """black zouaves of Bahia: short dark blue jacket and green vest trimmed with yellow, wide red trousers"""
    return zouave(o, coat_, trim, legs, vest, sash_, **k)


@uniform("ordenancas 1780", "1762-1815", ("bicorne", _R(cockade="blue,red")), ("top boot", None, {}), None, ["smallsword"])
def _(o, coat_="navy", facing="red", legs="red", waist="red", **k):
    """colonial militia officer of Brazil: open dark blue coat with red facings, red waistcoat and breeches, top boots"""
    shirt(o, under=True, ruffle=True), breeches(o, legs, length=.62, knee=None), waistcoat(o, waist, 1782)
    c = coat(o, coat_, facing, **{**_R(date=1782, collar=_R(height=4, front=3.4, gap=(1.8, 2.4))), **k})
    swordbelt(o, m="black", plate="rect")
    return c


# ================================================================ every function takes a Soldier as well as an Outfit
def _open(fn):
    @functools.wraps(fn)
    def run(o, *a, **k):
        b = o.__dict__.get("o")
        if b is None:
            return fn(o, *a, **k)
        if "worn" in o.__dict__:
            b.worn = o.worn
        return fn(b, *a, **k)
    return run


for _n, _f in list(globals().items()):
    if inspect.isfunction(_f) and _f.__module__ == __name__ and _n not in ("_", "wear", "worn", "cl", "lacecloth", "beltcloth") and next(iter(inspect.signature(_f).parameters), "") == "o":
        globals()[_n] = _open(_f)
