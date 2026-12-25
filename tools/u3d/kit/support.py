"""Machine guns with their mounts and hand-held anti-tank weapons, 1890-1965.
w = make("vickers") gives an Arm: pieces in place (gun, mount, belt, box ...) and marks (grips, feed, muzzle ...). See GUNS, MOUNTS, LAUNCHERS.
crew(gunner, loader, "vickers") puts everything on the game's machine-gun rig and lays the hands on the grips; launcher(f, "piat") and bag(h, "piat") do it for the AT rig.
Inside this file everything is in CENTIMETRES in the gun's own space: bore along +X at y = z = 0, left +Y; x = 0 is the trunnion (guns on mounts) or the trigger hand (all others).
make() turns the result into units."""
import functools, math
import numpy as np
from .core import *
from .core import CM

STEEL, BLUED, PARK, BRASS = "steel #8d8c88 wear=.25 dirt=.3", "blued #26282c wear=.45 rough=.36", "park #2b2c2a wear=.45", "brass #937640 wear=.35 dirt=.6 rough=.42 tarnish=.5"
WIRE, DARK, WOOD, WEB = "gunmetal wear=.1", "plain #0b0b0b rough=.9", "walnut wear=.35 dirt=.3", "canvas #a39468 dirt=.5"


def units(p):
    """centimetres -> units, texture too"""
    q = p.scale(CM)
    q.uv = q.uv * CM
    return q


def V(*a):
    return np.array(a, float)


# ================================================================ tools for hard surfaces
def soft(pts, r=0.0):
    """outline with rounded corners: (a, b) takes the radius r, (a, b, own radius)"""
    P = np.array([p[:2] for p in pts], float)
    R = [p[2] if len(p) > 2 else r for p in pts]
    out, n = [], len(P)
    for i in range(n):
        b, u, v = P[i], P[i - 1] - P[i], P[(i + 1) % n] - P[i]
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if R[i] <= 0 or min(lu, lv) < 1e-6:
            out.append(b)
            continue
        u, v = u / lu, v / lv
        half = math.acos(np.clip(u @ v, -1, 1)) / 2
        if half > 1.55:
            out.append(b)
            continue
        t = min(R[i] / math.tan(half), .48 * lu, .48 * lv)
        q = t * math.tan(half)
        c = b + (u + v) / np.linalg.norm(u + v) * q / math.sin(half)
        a0, a1 = b + u * t - c, b + v * t - c
        w = math.atan2(a0[0] * a1[1] - a0[1] * a1[0], a0 @ a1)
        m = max(1 if q < .16 else 2, int(math.ceil(abs(w) / math.radians(44 if q < .45 else 30 if q < 1.5 else 20))))
        for k in range(m + 1):
            s, o = math.sin(w * k / m), math.cos(w * k / m)
            out.append(c + (a0[0] * o - a0[1] * s, a0[0] * s + a0[1] * o))
    return np.array(out)


def turn2(P):
    """signed area of an outline"""
    return .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


def inset(P, d):
    """moves an outline to its left side by d"""
    e = np.roll(P, -1, 0) - P
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    m = n + np.roll(n, 1, 0)
    l = np.maximum(np.linalg.norm(m, axis=1, keepdims=True), .5)
    m = m / l * np.minimum(2 / l, 1.6)
    for _ in range(6):
        Q = P + m * d
        if ((np.roll(Q, -1, 0) - Q) * e).sum(1).min() > 0:
            break
        d *= .6
    return Q


def slab(pts, t0, t1, mat=BLUED, b=.1, holes=(), axis="y", r=0.0):
    """piece cut from an outline, with rounded edges b. axis y: seen from the side (x, z), z: from above (x, y), x: from the front (y, z); it reaches from t0 to t1 along the axis"""
    o = soft(pts, r)
    loops = [o if turn2(o) > 0 else o[::-1]]
    for h in holes:
        h = soft(h, r)
        loops.append(h if turn2(h) < 0 else h[::-1])
    t0, t1 = min(t0, t1), max(t0, t1)
    if axis == "y":
        t0, t1 = -t1, -t0
    b = min(b, (t1 - t0) * .45)
    ed = [(b, 0), (.29 * b, .29 * b), (0, b)] if b > .16 else [(b, 0), (0, b)] if b else [(0, 0)]
    rows = [(i, t0 + h) for i, h in ed] + [(i, t1 - h) for i, h in ed[::-1]]
    A, F, T, S, k0, caps = [], [], [], [], 0, []
    for l in loops:
        n = len(l)
        R = {i: inset(l, i) if i else l for i, _ in rows}
        e = np.linalg.norm(np.roll(l, -1, 0) - l, axis=1)
        d = np.roll(l, -1, 0) - l
        a = np.arctan2(d[:, 1], d[:, 0])
        tu = np.abs((a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi)
        sm = (tu < .75) & (np.roll(tu, -1) < .75) & (e < 2.5 * np.minimum(np.roll(e, 1), np.roll(e, -1)))
        s = np.concatenate([[0], np.cumsum(e)])
        A += [np.c_[R[i], np.full(n, h)] for i, h in rows]
        j = np.arange(n)
        j2 = (j + 1) % n
        for q in range(len(rows) - 1):
            F.append(np.stack([q * n + j, q * n + j2, (q + 1) * n + j2, (q + 1) * n + j], 1) + k0)
            h0, h1 = rows[q][1], rows[q + 1][1]
            T.append(np.stack([np.c_[s[:-1], np.full(n, h0)], np.c_[s[1:], np.full(n, h0)], np.c_[s[1:], np.full(n, h1)], np.c_[s[:-1], np.full(n, h1)]], 1))
            S.append(sm if q == len(ed) - 1 else np.ones(n, bool))
        caps.append(R[ed[0][0]])
        k0 += n * len(rows)
    p = Part(np.concatenate(A), np.concatenate(F), uv=np.concatenate(T).reshape(-1, 2), mat=mat, smooth=np.concatenate(S))
    P, tri = tessellate(caps[0], caps[1:])
    f = []
    for t in tri:
        a = P[list(t)]
        f.append(t if (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (a[1, 1] - a[0, 1]) > 0 else t[::-1])
    f = np.array(f, int).reshape(-1, 3)
    for h, g in ((t0, f[:, ::-1]), (t1, f)):
        c = Part(np.c_[P, np.full(len(P), h)], g, mat=mat, smooth=False)
        c.uv = c.v[c.lv][:, :2]
        p = p + c
    M = dict(z=np.eye(3), x=V((0, 0, 1), (1, 0, 0), (0, 1, 0)), y=V((1, 0, 0), (0, 0, -1), (0, 1, 0)))[axis]
    return p.xf(M)


def blk(x0, x1, y0, y1, z0, z1, mat=BLUED, b=.12, r=0.0):
    """block between coordinates; r rounds its corners seen from the side"""
    return slab([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1, mat, b, r=r)


def ease(prof, b=.08, g=.3):
    """turned line [(position, radius)]: corners get a small round, long straight pieces keep crisp shading"""
    P = np.array(prof, float)
    out, cut = [], []
    for i in range(len(P)):
        t = 0
        if 0 < i < len(P) - 1:
            u, v = P[i - 1] - P[i], P[i + 1] - P[i]
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            if lu > 1e-6 and lv > 1e-6 and (u / lu) @ (v / lv) > -.975:
                t = min(b, .4 * lu, .4 * lv)
                u, v = u / lu, v / lv
                out.append([P[i] + u * t] + [P[i] + (u + v) * t * .29] * int(t > .13) + [P[i] + v * t])
        if not t:
            out.append([P[i]])
        cut.append(t)
    Q = []
    for i, s in enumerate(out):
        Q += s
        if i < len(P) - 1:
            a, c = s[-1], out[i + 1][0]
            L = np.linalg.norm(c - a)
            if L > 4 * g:
                Q += [a + (c - a) / L * g] * int(cut[i] > 0) + [c - (c - a) / L * g] * int(cut[i + 1] > 0)
    return np.array(Q)


def lathed(P, seg, mat, crisp=False):
    """turned body from (radius, height) rows; flat ends become one face, crisp keeps every corner sharp"""
    P = np.asarray(P, float)
    t = np.arange(seg) * 2 * np.pi / seg
    c = np.stack([np.cos(t), np.sin(t)], 1)
    V_, F, T, S, k, own = [], [], [], [], 0, {}

    def ring_(i, new):
        nonlocal k
        if new or i not in own:
            V_.append(np.c_[c * P[i, 0], np.full(seg, P[i, 1])] if P[i, 0] > 1e-6 else V(0, 0, P[i, 1])[None])
            own[i], k = k, k + len(V_[-1])
        return own[i]
    a, b = np.arange(seg), (np.arange(seg) + 1) % seg
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for i in range(len(P) - 1):
        (r0, h0), (r1, h1) = P[i], P[i + 1]
        if s[i + 1] - s[i] < 1e-9:
            continue
        if min(r0, r1) < 1e-6 and abs(h0 - h1) < 1e-9:          # flat end
            q, r = (i + 1, r1) if r0 < 1e-6 else (i, r0)
            o = ring_(q, True) + a
            F.append(tuple((o if r0 > 1e-6 else o[::-1]).tolist()))
            T.append((c if r0 > 1e-6 else c[::-1]) * r)
            S.append(False)
            if r0 < 1e-6:
                own.pop(i + 1, None)
            continue
        A, B = ring_(i, crisp or i not in own), ring_(i + 1, True)
        R = max(r0, r1)
        u = np.arange(seg + 1) * 2 * np.pi * R / seg
        for m in range(seg):
            if r0 < 1e-6:
                F.append((A, B + b[m], B + a[m]))
                T.append(V(((u[m] + u[m + 1]) / 2, s[i]), (u[m + 1], s[i + 1]), (u[m], s[i + 1])))
            elif r1 < 1e-6:
                F.append((A + a[m], A + b[m], B))
                T.append(V((u[m], s[i]), (u[m + 1], s[i]), ((u[m] + u[m + 1]) / 2, s[i + 1])))
            else:
                F.append((A + a[m], A + b[m], B + b[m], B + a[m]))
                T.append(V((u[m], s[i]), (u[m + 1], s[i]), (u[m + 1], s[i + 1]), (u[m], s[i + 1])))
            S.append(True)
    return Part(np.concatenate(V_), F, uv=np.concatenate(T), mat=mat, smooth=np.array(S))


FINE = 1.0                                                      # number of sides of round parts: .7 for a lighter model


def turn(prof, mat=BLUED, seg=99, b=.08, axis="x", y=0.0, z=0.0, g=.3):
    """turned piece from [(x, radius), ...] running to the front (a bore runs back again); seg: at most so many sides"""
    R = max(r for _, r in prof)
    seg = min(seg, max(5, int(round(FINE * np.interp(R, (.15, .3, .6, 1, 2, 3, 5, 8, 20), (5, 6, 8, 10, 16, 20, 30, 38, 56))))))
    fine = R < .95 and b <= .08
    p = lathed(np.array(prof, float)[:, ::-1] if fine else ease(prof, b, g)[:, ::-1], seg, mat, fine)
    if axis == "x":
        p = p.xf(V((0, 0, 1), (1, 0, 0), (0, 1, 0)))
    elif axis == "y":
        p = p.xf(V((0, 1, 0), (0, 0, 1), (1, 0, 0)))
    return p.move(0, y, z)


def bar(x0, x1, r, mat=BLUED, seg=99, b=.08, y=0.0, z=0.0):
    return turn([(x0, 0), (x0, r), (x1, r), (x1, 0)], mat, seg, b, y=y, z=z)


def rod(p, q, r, mat=BLUED, seg=99, b=.06, r2=None):
    """round bar between two points"""
    L = float(np.linalg.norm(np.subtract(q, p)))
    return turn([(0, 0), (0, r), (L, r if r2 is None else r2), (L, 0)], mat, seg, b).aim(p, q)


def stud(p, n, prof, mat=BLUED, seg=99, b=.05):
    """turned piece standing on the point p along the direction n: prof [(height, radius), ...]"""
    return turn(prof, mat, seg, b).aim(p, np.add(p, n))


def pipe(P, r, mat=WIRE, seg=6, n=None, closed=False):
    """round wire or tube along a smooth line"""
    return tube(path(P, n or max(6, 5 * len(P)), closed), r, seg, mat, closed=closed)


def strap(P, w, t, mat=BLUED, up=(0, 0, 1), n=None, closed=False):
    """flat bar along points: w wide, t thick (along up)"""
    P = np.asarray(P, float)
    P = path(P, n, closed) if n else P
    c = min(.35 * t, .12 * w)
    a, d = w / 2, t / 2
    o = [(a, -d + c), (a, d - c), (a - c, d), (-a + c, d), (-a, d - c), (-a, -d + c), (-a + c, -d), (a - c, -d)]
    return sweep(P, o, mat, up=up, closed=closed)


def swell(P, W, D, mat=WOOD, up=(1, 0, 0), k=2.4, seg=18, ends=.35):
    """rounded handle along a line: W, D = full width across and depth along up at every point; ends are domed"""
    P = np.asarray(P, float)
    m = max(8, 3 * len(P))
    s = np.linspace(0, 1, len(P))
    Q, t = path(P, m), np.linspace(0, 1, m)
    w, d = np.interp(t, s, np.ones(len(P)) * W), np.interp(t, s, np.ones(len(P)) * D)
    L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    T0, T1 = Q[0] - Q[1], Q[-1] - Q[-2]
    T0, T1 = T0 / np.linalg.norm(T0), T1 / np.linalg.norm(T1)
    e = ends
    A = [Q[0] + T0 * e, Q[0] + T0 * e * .8, Q[0] + T0 * e * .4]
    B = [Q[-1] + T1 * e * .4, Q[-1] + T1 * e * .8, Q[-1] + T1 * e]
    f = np.array([.45, .78, .95])
    return sweep(np.concatenate([A, Q, B]), ring(seg, 1.0, k=k), mat, up=up, scale=np.stack([np.concatenate([w[0] * f, w, w[-1] * f[::-1]]), np.concatenate([d[0] * f, d, d[-1] * f[::-1]])], 1) / 2)


def screw(p, n, d=.9, mat=BLUED, h=.22, turned=35):
    """screw head with a slot"""
    r, w = d / 2, d * .09
    a = np.linspace(-1.1, 1.1, 5)
    half = [(w, -r * .93)] + [(r * math.cos(t), r * math.sin(t)) for t in a] + [(w, r * .93)]
    p1 = slab(half, 0, h, mat, h * .35, axis="z")
    p1 = p1.keep(p1.centers()[:, 2] > .02)
    q = (p1 + p1.rot("z", 180) + slab([(-w * 1.2, -r * .9), (w * 1.2, -r * .9), (w * 1.2, r * .9), (-w * 1.2, r * .9)], 0, h * .45, mat, 0, axis="z")).rot("z", turned)
    f = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
    return q.xf(np.block([[np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), np.reshape(p, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))


def nut(p, n, d=1.4, mat=BLUED, h=None, washer=True, sides=6, stub=.25):
    """hexagon nut or bolt head (d over the flats) on the point p, looking along n; stub: end of the bolt"""
    h = h or d * .55
    r = d / math.sqrt(3) if sides == 6 else d / math.sqrt(2)
    q = slab([(r * math.cos(t), r * math.sin(t)) for t in np.arange(sides) * 2 * np.pi / sides + .2], 0, h, mat, d * .07, axis="z")
    if washer:
        q = q.move(0, 0, .12) + lathed([(0, 0), (d * .72, 0), (d * .72, .13), (0, .13)], 12, mat, True)
    if stub:
        q = q + lathed([(d * .3, h), (d * .3, h + .12 + stub), (0, h + .12 + stub)], 8, mat, True)
    f = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
    return q.xf(np.block([[np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), np.reshape(p, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))


def rivs(P, n, d=.6, mat=BLUED, h=.55):
    """row of rivet heads"""
    P = np.asarray(P, float).reshape(-1, 3)
    r = d / 2
    one = lathed([(r, 0), (r * .78, r * h * .75), (0, r * h)], 6 if d < 1 else 8, mat)
    f = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
    one = one.xf(np.stack([f[:, 1], f[:, 2], f[:, 0]], 1))
    return join([one.move(*q) for q in P])


def row(a, b, n):
    """n points from a to b"""
    return np.linspace(a, b, n)


def knob(p, n, d=2.0, h=1.0, mat=BLUED, teeth=20, neck=0.0):
    """ribbed knob on the point p along n; neck: length of its stem"""
    t = np.arange(teeth * 2) * np.pi / teeth
    r = np.where(np.arange(teeth * 2) % 2, d / 2, d / 2 * .92)
    q = slab(np.c_[r * np.cos(t), r * np.sin(t)], neck, neck + h, mat, d * .05, axis="z")
    if neck:
        q = q + cyl(d * .28, neck + .05, 12, mat)
    f = frame(n, (0, 0, 1) if abs(n[2]) < .9 * np.linalg.norm(n) else (1, 0, 0))
    return q.xf(np.block([[np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), np.reshape(p, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))


def coil(a, b, r, wire=.12, turns=10, mat=STEEL, seg=6):
    """spring between two points"""
    L = float(np.linalg.norm(np.subtract(b, a)))
    t = np.linspace(0, 1, int(turns * 12) + 1)
    w = t * turns * 2 * np.pi
    return tube(np.stack([t * L, r * np.cos(w), r * np.sin(w)], 1), wire, seg, mat).aim(a, b)


def chain(P, link=1.4, wire=.13, mat=WIRE):
    """links along a line"""
    P = path(P, 60)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(s[-1] / (link - 2.6 * wire)))
    t = np.linspace(0, 2 * np.pi, 9)[:-1]
    one = tube(np.stack([np.cos(t) * link / 2, np.sin(t) * link * .3, 0 * t], 1), wire, 4, mat, closed=True)
    at = [V(*[np.interp(x, s, P[:, k]) for k in range(3)]) for x in np.linspace(0, s[-1], n + 1)]
    return join([one.rot("x", 90 * (i % 2)).move(np.linalg.norm(at[i + 1] - at[i]) / 2, 0, 0).aim(at[i], at[i + 1], (.3, .2, 1)) for i in range(n)])


def holed(x0, x1, r, t, around, along, fill=(.62, .62), k=2.0, mat=PARK, stagger=False, band=(1.0, 1.0), seg=12, a0=0.0):
    """tube with real holes: around x along holes. fill: part of the cell that is open (along the tube, round it); k = 2 round, 6 square; band: plain ends"""
    L = (x1 - x0 - band[0] - band[1]) / along
    A = 2 * np.pi / around
    q = np.arange(seg) * 2 * np.pi / seg + np.pi / 4
    c, s = np.cos(q), np.sin(q)
    m = np.maximum(np.abs(c), np.abs(s))
    sq = np.stack([c / m, s / m], 1) / 2
    e = 2 / k
    ho = np.stack([np.sign(c) * np.abs(c) ** e * fill[0], np.sign(s) * np.abs(s) ** e * fill[1]], 1) / 2
    lv = [sq, ho * 1.07, ho]
    dp = [0, 0, .25 * t]
    P, F, U = [], [], []
    n = 0
    for i in range(along):
        for j in range(around):
            o = V(i + .5, j + .5 + (.5 * (i % 2) if stagger else 0))
            for w, d in zip(lv, dp):
                P.append(np.c_[(w + o) * (L, 1), np.full(seg, d)])
            P.append(np.c_[(ho + o) * (L, 1), np.full(seg, t)])
            for a in range(3):
                b = (np.arange(seg) + 1) % seg
                F.append(np.stack([a * seg + np.arange(seg), a * seg + b, (a + 1) * seg + b, (a + 1) * seg + np.arange(seg)], 1) + n)
            n += 4 * seg
    P = np.concatenate(P)
    a = P[:, 1] * A + a0
    R = r - P[:, 2]
    out = Part(np.stack([x0 + band[0] + P[:, 0], R * np.cos(a), R * np.sin(a)], 1), np.concatenate(F)[:, ::-1], mat=mat)
    out.uv = np.c_[P[:, 0], P[:, 1] * A * r][out.lv]
    for a, b in ((x0, x0 + band[0]), (x1 - band[1], x1)):
        out = out + lathe([(r - t, a), (r - .06, a), (r, a + .06), (r, b)] if a == x0 else [(r, a), (r, b - .06), (r - .06, b), (r - t, b)], around * 4, mat, "x")
    return out


def swept(outline, x0, x1, mat=BLUED, b=.1, r=.3):
    """piece with a constant cross-section (y, z) from x0 to x1"""
    return slab(outline, x0, x1, mat, b, axis="x", r=r)


# ================================================================ ammunition
ROUNDS = {  # case length, rim, base, shoulder (place, diameter), neck (place, diameter), bullet, whole length (cm)
    "303": (5.64, 1.35, 1.16, 4.55, 1.02, 4.95, .86, .79, 7.8), "7.92": (5.7, 1.19, 1.19, 4.65, 1.09, 4.95, .91, .82, 8.06), "7.62r": (5.37, 1.44, 1.24, 3.95, 1.16, 4.35, .85, .79, 7.7),
    "3006": (6.33, 1.2, 1.2, 4.95, 1.12, 5.35, .86, .78, 8.48), "8lebel": (5.05, 1.6, 1.38, 2.7, 1.16, 3.8, .9, .82, 7.5), "8mann": (5.02, 1.41, 1.25, 3.8, 1.2, 4.1, .9, .82, 7.6), "7.7jap": (5.75, 1.2, 1.19, 4.6, 1.08, 5.0, .86, .79, 8.0),
    "7x57": (5.7, 1.2, 1.2, 4.4, 1.09, 4.8, .82, .72, 7.8), "50": (9.9, 2.04, 2.04, 7.63, 1.82, 8.3, 1.42, 1.3, 13.8), "12.7": (10.8, 2.17, 2.17, 8.4, 1.9, 9.1, 1.39, 1.3, 14.7), "13.2": (9.2, 2.32, 2.1, 6.6, 1.95, 7.4, 1.48, 1.33, 13.3),
    "14.5": (11.4, 2.69, 2.69, 8.9, 2.55, 9.6, 1.64, 1.48, 15.5), "55": (9.9, 2.03, 2.0, 7.0, 1.85, 7.7, 1.52, 1.43, 13.4), "20": (11.0, 2.5, 2.5, 8.5, 2.45, 9.5, 2.1, 2.0, 18.2)}


def cartridge(kind="303", seg=10, case="brass #b08d4c wear=.15 rough=.3", bullet="copper #a4653f wear=.1 rough=.3", tip=None, light=False):
    """one round along +X, its base at x = 0. light: few rings, for belts"""
    L, rim, base, sp, sd, np_, nd, bd, full = ROUNDS[kind]
    if light:
        n = full - L
        c = lathe([(0, .03), (rim / 2, .03), (rim / 2, .16), (base * .45, .22), (sd / 2, sp), (nd / 2, np_), (nd / 2, L)], seg, case, "x")
        b = lathe([(bd / 2, L - .05), (bd * .46, L + n * .4), (bd * .24, L + n * .82), (0, full)], seg, bullet, "x")
        return c + (b.mat(tip, b.centers()[:, 0] > L + n * .55) if tip else b)
    c = lathe([(0, .03), (rim * .42, .03), (rim / 2, .05), (rim / 2, .14), (base * .44, .2), (base * .44, .26), (base / 2, .36), (sd / 2, sp), (nd / 2, np_), (nd / 2, L), (bd / 2, L)], seg, case, "x")
    n = full - L
    b = lathe([(bd / 2, L), (bd * .49, L + n * .25), (bd * .41, L + n * .52), (bd * .25, L + n * .8), (bd * .07, full - .02), (0, full)], seg, bullet, "x")
    if tip:
        b = b.mat(tip, b.centers()[:, 0] > L + n * .55)
    return c + b


def rows_along(P, step, start=0.0):
    """frames every step cm along a line: positions, tangents, distances"""
    P = np.asarray(P, float)
    P = path(P, 200) if len(P) < 60 else P
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = np.arange(start, s[-1], step)
    Q = np.stack([np.interp(at, s, P[:, k]) for k in range(3)], 1)
    return Q, s, P


def belt(P, cal="303", kind="cloth", face=(1, 0, 0), rounds=None, pitch=None, web=WEB, metal="brass #a98544 dirt=.4", tail=0, seg=10, long=3, tip=None):
    """ammunition belt along the points P. face: direction of the bullets (one vector, or one per point of P).
    kind: cloth (pockets with brass strips), link (steel clips, as for 7.62 mm Goryunov, DShK and MG 34), m2 (disintegrating links), metal (one-piece steel belt).
    rounds: which rounds are there (None all, 0 none = empty belt, a number, or a function of the number). at["s"] = distance along the belt"""
    L, rim, base, sp, sd, np_, nd, bd, full = ROUNDS[cal]
    pitch = pitch or dict(cloth=base + 1.15, link=base + .75, m2=base + .42, metal=base + .8)[kind]
    P = np.asarray(P, float)
    F = np.asarray(face, float)
    F = np.repeat(F[None], len(P), 0) if F.ndim == 1 else F
    X = path(np.c_[P, F], 400)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1))])
    n = int(s[-1] / pitch)

    def at(d):
        d = np.atleast_1d(d)
        Q = np.stack([np.interp(d, s, X[:, k]) for k in range(6)], 1)
        h = .15
        T = np.stack([np.interp(d + h, s, X[:, k]) - np.interp(d - h, s, X[:, k]) for k in range(3)], 1)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        A = Q[:, 3:] - T * (Q[:, 3:] * T).sum(1, keepdims=True)
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        return Q[:, :3], T, A, np.cross(A, T)
    mid = (np.arange(n) + .5) * pitch
    has = (lambda i: True) if rounds is None else (lambda i: i < rounds) if isinstance(rounds, (int, float)) else rounds
    O, T, A, N = at(mid)
    M = [np.block([[np.stack([A[i], T[i], np.cross(A[i], T[i])], 1), O[i].reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]]) for i in range(n)]
    c0 = .5 * (.36 + sp)                                        # the belt lies round the middle of the case
    out = []
    ca = cartridge(cal, seg, tip=tip, light=seg < 10).move(-c0, 0, 0)

    def put(p, i, d=None):
        q = p.xf(M[i])
        q.at["s"] = np.full(len(q.v), mid[i] if d is None else d)
        out.append(q)
    rc = base / 2 + .07
    for i in range(n):
        if has(i):
            put(ca, i)
    if kind == "cloth":
        w = sp * .47
        k = np.array([-.5, -.36, -.24, -.12, 0, .12, .24, .36])
        d = np.concatenate([(m + k * pitch) for m in mid] + [[mid[-1] + pitch / 2]])
        full_ = np.array([has(int(min(n - 1, x // pitch))) for x in d])
        off = np.abs((d % pitch) - pitch / 2)
        h = np.maximum(.16, np.where(full_, np.sqrt(np.maximum(0, (rc + .06) ** 2 - off ** 2)), .24 * np.cos(np.clip(off / pitch * 3.1, 0, 1.57)) + .06))
        O2, T2, A2, N2 = at(d)
        rng = np.random.default_rng(4)
        wob = 1 + .03 * rng.standard_normal(len(d))
        S = [O2 + A2 * (a * w * wob)[:, None] + N2 * (b * h)[:, None] for a, b in ((-1, -.75), (-1, .75), (-.93, 1), (.93, 1), (1, .75), (1, -.75), (.93, -1), (-.93, -1))]
        c = grid(np.stack(S, 1), wrap=True, mat=web, caps=True, flip=True)
        c.at["s"] = np.concatenate([np.repeat(d, 8)] + [np.full(8, d[0]), np.full(8, d[-1])])[:len(c.v)]
        out.append(c)
        ey = lathed([(0, -.3), (.32, -.3), (.36, 0), (.32, .3), (0, .3)], 6, metal)
        for i in range(n - 1):                                  # strips and eyelets between the pockets
            e = mid[i] + pitch / 2
            o, t, a, m_ = (x[0] for x in at(e))
            mm = np.block([[np.stack([a, t, np.cross(a, t)], 1), o.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
            lg = i % long == long - 1
            q = ey.move(-w * .55, 0, 0) + ey.move(w * .55, 0, 0) + (blk(-w - .15, w + 1.9, -.36, .36, -.27, .27, metal, .08) if lg else None)
            q = q.xf(mm)
            q.at["s"] = np.full(len(q.v), e)
            out.append(q)
    else:
        ar = lambda x, wd, a0, a1, r, t=.09, m=8: grid(np.stack([np.stack([np.full(m, u), q * np.sin(np.linspace(a0, a1, m)), q * np.cos(np.linspace(a0, a1, m))], 1) for u, q in ((x - wd / 2, r), (x - wd / 2, r + t), (x + wd / 2, r + t), (x + wd / 2, r))]), wrap_rows=True, mat=metal, flip=True)
        if kind == "m2":                                        # two loops in front, one behind that reaches to the next round
            one = join([ar(-c0 + sp * .80, 1.0, -.4, 5.2, rc), ar(-c0 + sp * .38, 1.0, -.4, 5.2, rc), ar(-c0 + sp * .59, 1.0, -.4, 5.2, rc).move(0, pitch, 0), blk(-c0 + sp * .28, -c0 + sp * .9, .25 * pitch, .75 * pitch, rc - .02, rc + .1, metal, .03)])
        else:                                                   # half-open claw and a joint of wire
            w = sp * (.62 if kind == "link" else .8)
            one = ar(-c0 + sp * .5, w, -2.3, 2.3, rc, .1, 11)
            one = one + ar(-c0 + sp * .5 + w * .3, .7, 2.2, 3.0, rc, .1, 4)
            hp = np.stack([np.linspace(-w * .42, w * .42, 40) - c0 + sp * .5, .5 * pitch + .22 * np.cos(np.linspace(0, 12 * np.pi, 40)), .22 * np.sin(np.linspace(0, 12 * np.pi, 40)) + .1], 1)
            one = one + tube(hp, .07, 4, metal) + join([blk(-c0 + sp * .5 - w * .42, -c0 + sp * .5 + w * .42, a, b, -.02, .1, metal, .03) for a, b in ((rc * .8, .5 * pitch - .12), (.5 * pitch + .12, pitch - rc * .8))])
        for i in range(n):
            put(one if i < n - 1 or kind != "m2" else ar(-c0 + sp * .80, 1.0, -.4, 5.2, rc) + ar(-c0 + sp * .38, 1.0, -.4, 5.2, rc), i)
    return join(out)


# ================================================================ parts of guns
class Arm:
    """a weapon in pieces: p {piece: Part} in cm, marks {name: point}. Pieces of the gun: gun, and moving ones; of the mount: see mount()"""

    def __init__(self, name, **o):
        self.name, self.o, self.p, self.marks, self.mp, self.height, self.kg = name, o, {}, {}, {}, 0.0, 0
        self.legs, self.pack = {}, {}                           # legs of the mount {piece: (hinge, foot)}; pack: how the folded mount lies on a back, see crew()

    def add(self, *parts, to="gun"):
        for q in (q for q in parts if q is not None):
            self.p[to] = self.p.get(to, []) + [q]
        return self

    def mark(self, **k):
        self.marks.update({a: V(*b) for a, b in k.items()})
        return self

    def gun(self):
        """the gun alone, in units, in its own space"""
        return units(join([q for v in self.p.values() for q in v]))

    def lift(self):
        """how far the gun stands above its own space when it lies on the mount (cm)"""
        return V(0, 0, self.height - self.marks["trunnion"][2]) if self.mp else V(0, 0, 0)

    def whole(self):
        """gun on its mount, standing on z = 0, in units"""
        g = join([q for v in self.p.values() for q in v]).move(self.lift())
        return units(join([g] + [q for v in self.mp.values() for q in v]))


def barrel(prof, bore=.4, mat=BLUED, seg=28, deep=6.0, b=.07):
    """barrel from [(x, radius), ...]; open at the muzzle"""
    x, r = prof[-1]
    return turn([(prof[0][0], 0)] + list(prof) + [(x, bore + .12), (x - .12, bore), (x - deep, bore), (x - deep, 0)], mat, seg, b)


def jacket(x0, x1, r, mat, flutes=0, depth=.45, plain=(3.5, 3.5), sharp=2.2, seg=6, rims=True):
    """water jacket; flutes: number of long ribs (0 smooth), sharp: how narrow they are"""
    if not flutes:
        p = turn([(x0, 0), (x0, r), (x1, r), (x1, 0)], mat, 44, .3)
    else:
        n = flutes * seg
        a = np.arange(n) * 2 * np.pi / n
        f = 1 - np.abs(np.cos(a * flutes / 2)) ** sharp
        A, B = x0 + plain[0], x1 - plain[1]
        X = [x0, x0 + .1, x0 + .4, A, A + .6, A + 1.3, A + 2.2, B - 2.2, B - 1.3, B - .6, B, x1 - .4, x1 - .1, x1]
        k = [0, 0, 0, 0, .2, .75, 1, 1, .75, .2, 0, 0, 0, 0]
        ri = [r - .3, r - .08] + [r] * (len(X) - 4) + [r - .08, r - .3]
        P = np.stack([np.stack([np.full(n, x), (q - depth * w * f) * np.cos(a), (q - depth * w * f) * np.sin(a)], 1) for x, w, q in zip(X, k, ri)])
        p = grid(P, wrap=True, mat=mat, caps=True)
    if rims:
        p = p + turn([(x0 - .02, r - .5), (x0 - .02, r + .14), (x0 + .9, r + .14), (x0 + .9, r - .2)], mat, 44) + turn([(x1 - .9, r - .2), (x1 - .9, r + .14), (x1 + .02, r + .14), (x1 + .02, r - .5)], mat, 44)
    return p


def rings(x0, x1, r0, r1, pitch=1.2, thick=.45, mat=BLUED, seg=99, taper=None):
    """cooling rings on a barrel; taper: radius of the rings at the front end"""
    n = max(1, int(round((x1 - x0) / pitch)))
    P = [(x0, r0)]
    for i in range(n):
        x = x0 + (i + .5) * (x1 - x0) / n
        r = r1 if taper is None else r1 + (taper - r1) * i / max(1, n - 1)
        P += [(x - thick / 2, r0), (x - thick / 2, r), (x + thick / 2, r), (x + thick / 2, r0)]
    seg = min(seg, max(10, int(FINE * np.interp(max(r1, taper or 0), (1.5, 3, 5), (12, 18, 26)))))
    return lathed(np.array(P + [(x1, r0)])[:, ::-1], seg, mat, True).xf(V((0, 0, 1), (1, 0, 0), (0, 1, 0)))


def spades(x, y, z0, z1, d=3.2, wood=WOOD, metal=BLUED, lean=0.0, back=None, caps=True):
    """two upright handles at x, y left and right, from z0 to z1. lean: how much further back the top is; back: x of the plate the arms come from"""
    out = []
    for s in (1, -1):
        a, b = V(x, s * y, z0), V(x - lean, s * y, z1)
        u = (b - a) / np.linalg.norm(b - a)
        L = np.linalg.norm(b - a)
        out.append(turn([(0, 0), (0, d * .36), (L * .12, d * .40), (L * .35, d * .48), (L * .55, d / 2), (L * .8, d * .46), (L * .93, d * .40), (L, d * .37), (L, 0)], wood, 22, .1).aim(a, b))
        if caps:
            out += [stud(a - u * .55, u, [(0, 0), (0, d * .42), (.55, d * .42), (.55, 0)], metal, 20, .08), stud(b, u, [(0, 0), (0, d * .42), (.5, d * .42), (.5, 0)], metal, 20, .08), stud(b + u * .5, u, [(0, 0), (0, .55), (.45, .5), (.45, 0)], metal, 12)]
            out.append(stud(a - u * .55, -u, [(0, 0), (0, .55), (.45, .5), (.45, 0)], metal, 12))
        if back is not None:
            for e, w in ((a - u * .28, .55), (b + u * .22, .5)):
                out.append(strap([e, (back - 1.2, s * y * .82, e[2]), (back + .3, s * y * .6, e[2])], 1.5, .5, metal, (0, 0, 1), 10))
    return join(out)


def crank(x, z, y, reach=8.0, drop=0.0, mat=BLUED, d=3.0, side=-1):
    """crank handle of the Maxim family on the side of the receiver: axle boss, curved arm, knob"""
    o = [(-1.6, .2), (-1.1, 1.5), (.4, 2.1), (3, 1.5), (reach - 1.2, drop + 1.5), (reach + .2, drop + 1.0), (reach + .5, drop - .3), (reach - .5, drop - 1.2), (reach - 2.2, drop - .8), (3, -.6), (.6, -1.6), (-1, -1.3)]
    a = slab(o, 0, .75, mat, .15, r=.7)
    p = a + stud((0, 0, 0), (0, 1, 0), [(0, 0), (0, d / 2), (1.05, d / 2), (1.05, d * .3), (1.5, d * .3), (1.5, 0)], mat, 22) + screw((0, 1.5, 0), (0, 1, 0), 1.0, mat)
    p = p + stud((reach - .7, 0, drop + .1), (0, 1, 0), [(0, 0), (0, .8), (2.6, .95), (2.6, 0)], mat, 18) + stud((reach - .7, 2.55, drop + .1), (0, 1, 0), [(0, 0), (0, .45), (.1, .45), (.1, 0)], DARK, 12)
    return (p if side > 0 else p.mirror("y")).move(x, y, z)


def tangent(x0, x1, z, w=2.4, mat=BLUED, up=0.0, n=8, leaf_t=.35, marks=True):
    """rear sight with a long leaf lying along the gun, its joint at x0; up: angle of the raised leaf"""
    L = x1 - x0
    bed = slab([(x0 - 1.2, z), (x1 + .4, z), (x1 + .4, z + .35), (x0 + 1.0, z + .35), (x0 + .7, z + 1.1), (x0 - .7, z + 1.1), (x0 - 1.2, z + .5)], -w / 2 - .25, w / 2 + .25, mat, .08, r=.15)
    leaf = slab([(0, -w / 2), (L, -w / 2), (L, w / 2), (0, w / 2)], 0, leaf_t, mat, .06, [[(L * .16, -w * .2), (L * .86, -w * .2), (L * .86, w * .2), (L * .16, w * .2)]], "z", r=.2)
    leaf = leaf + blk(L * .30, L * .30 + 1.3, -w / 2 - .3, w / 2 + .3, -.1, leaf_t + .25, mat, .08) + blk(L * .30 + .35, L * .30 + .95, -w * .12, w * .12, leaf_t + .2, leaf_t + .75, mat, .05)
    leaf = leaf + knob((L * .30 + .65, w / 2 + .3, leaf_t * .5), (0, 1, 0), .8, .45, mat, 12) + knob((L * .30 + .65, -w / 2 - .3, leaf_t * .5), (0, -1, 0), .8, .45, mat, 12)
    if marks:
        leaf = leaf + join([blk(L * (.42 + .055 * i), L * (.42 + .055 * i) + .07, -w * .48, -w * .24, leaf_t - .02, leaf_t + .02, "plain #b9b4a4", 0) for i in range(n)])
    return bed + leaf.rot("y", -up).move(x0, 0, z + .55) + rod((x0, -w / 2 - .5, z + .7), (x0, w / 2 + .5, z + .7), .3, mat, 10)


def blade(x, z, h=1.8, mat=BLUED, ears=0.0, base=(2.4, 1.4)):
    """front sight on a foot; ears: height of the protecting wings"""
    p = blk(x - base[0] / 2, x + base[0] / 2, -base[1] / 2, base[1] / 2, z, z + .5, mat, .1) + slab([(x - .7, z + .4), (x + .5, z + .4), (x + .25, z + h), (x - .25, z + h)], -.13, .13, mat, .04)
    if ears:
        for s in (1, -1):
            p = p + slab([(x - .9, z + .3), (x + .9, z + .3), (x + .7, z + ears), (x - .7, z + ears)], s * base[1] * .42, s * (base[1] * .42 + .25), mat, .07, r=.4)
    return p


def pistol(x, z, h=9.5, w=3.0, d=4.6, lean=12.0, mat=WOOD, metal=BLUED, cap=True, screws=True):
    """pistol grip under the point (x, z)"""
    t = math.tan(math.radians(lean))
    f = lambda u: (x - u * h * t - .25 * math.sin(u * 3.1), 0, z - u * h)
    p = swell([f(0), f(.22), f(.5), f(.8), f(1)], [w * .86, w * .92, w, w * 1.02, w * .98], [d * .98, d * .86, d * .9, d, d * 1.04], mat, (1, 0, 0), 2.8, 20, .3)
    if cap:
        p = p + swell([f(.985), f(1.03)], w * 1.02, d * 1.08, metal, (1, 0, 0), 2.8, 20, .12)
    if screws:
        p = p + join([screw((f(.5)[0], s * (w * .5 - .03), f(.5)[2]), (0, s, 0), 1.0, metal, .12) for s in (1, -1)])
    return p


def guard(x0, x1, z, deep, mat=BLUED, w=1.5, t=.32):
    """trigger guard below z from x0 back to x1"""
    m = (x0 + x1) / 2
    P = path([(x0 + .3, 0, z + .1), (x0, 0, z - deep * .35), (x0 - .7, 0, z - deep * .85), (m, 0, z - deep), (x1 + .9, 0, z - deep * .85), (x1 + .1, 0, z - deep * .35), (x1, 0, z + .1)], 24)
    return strap(P, w, t, mat, [(math.cos(a), 0, math.sin(a)) for a in np.linspace(0, np.pi, 24)])


def trigger(x, z, l=2.6, w=.7, mat=STEEL, curve=.8):
    """curled trigger hanging from (x, z)"""
    P = path([(x, 0, z), (x - .15 * curve, 0, z - l * .35), (x + .05, 0, z - l * .7), (x + .55 * curve, 0, z - l)], 9)
    return sweep(P, ring(8, 1, k=3), mat, up=(1, 0, 0), scale=np.stack([np.linspace(w / 2, w * .42, 9), np.linspace(.42, .22, 9)], 1))


def booster(x, r=2.7, l=6.0, mat=BLUED, windows=4, mouth=1.0, cone=0.0, fill=(.62, .55)):
    """muzzle attachment with windows; cone: length of a flash cone in front"""
    p = holed(x, x + l, r, .35, windows, 1, fill, 7, mat, band=(1.0, 1.1), seg=20) + turn([(x + .3, 0), (x + .3, r - .3), (x - .8, r - .3), (x - .8, 0)], mat, 28)
    p = p + turn([(x + l, mouth), (x + l, r - .3), (x + l + .45, r - .3), (x + l + .45, mouth), (x + l + .1, mouth)], mat, 28)
    if cone:
        p = p + turn([(x + l + .3, mouth), (x + l + .3, mouth + .5), (x + l + cone, mouth + cone * .38), (x + l + cone, mouth + cone * .38 - .25), (x + l + .5, mouth - .1)], mat, 30)
    return p


# ================================================================ machine guns
def vickers(a, paint_="paint #39442f wear=.6 dirt=.3 streak=.25 rough=.5", body=BLUED, brass=BRASS, fluted=True, booster_=True):
    """Vickers .303 Mark I, 116 cm with the muzzle attachment, 15 kg"""
    a.kg = 15
    J, W, w = paint_, body, 3.55
    side = [(-40.4, 3.0), (-2.0, 3.4), (-2.0, -7.1), (-36.4, -7.1), (-38.1, -5.4), (-40.4, .6)]
    a.add(join([slab(side, s * (w - .35), s * w, W, .08, r=.3) for s in (1, -1)]), slab([(-39.4, 2.8), (-2.4, 3.0), (-2.4, -6.7), (-36, -6.7), (-39.2, -1)], -w + .3, w - .3, W, .05))
    a.add(blk(-36.2, -2, -w - .02, w + .02, -7.35, -6.85, W, .1))
    for s in (1, -1):                                           # rivets, dovetails and the raised edges of the side plates
        a.add(rivs(row((-35, s * w, -6.45), (-3.4, s * w, -6.45), 17), (0, s, 0), .45, W), rivs(row((-3.0, s * w, -5.2), (-3.0, s * w, 2.5), 6), (0, s, 0), .5, W), rivs(row((-38.9, s * w, 0), (-38.3, s * w, 2.3), 2), (0, s, 0), .5, W))
        a.add(blk(-39.8, -17.2, s * (w - .1), s * (w + .22), 2.35, 3.1, W, .08))
    cov = [(-3.35, 0), (3.35, 0), (3.35, 1.2), (2.7, 2.65), (-2.7, 2.65), (-3.35, 1.2)]
    a.add(swept(cov, -38.0, -17.0, W, .12, .7).move(0, 0, 3.05), join([blk(-36.5, -18.2, s * 1.25 - .22, s * 1.25 + .22, 5.6, 5.95, W, .08) for s in (1, -1)]))      # rear cover with its two rails
    a.add(swept([(-3.3, 0), (3.3, 0), (3.3, .7), (2.8, 1.35), (-2.8, 1.35), (-3.3, .7)], -14.6, -2.2, W, .1, .4).move(0, 0, 3.0))
    a.add(join([slab([(-17.4, 2.9), (-14.2, 2.9), (-14.4, 4.4), (-15.2, 5.5), (-16.4, 5.5), (-17.2, 4.6)], y, y + .75, W, .1, r=.4) for y in (-3.3, -1.5, .75, 2.55)]), rod((-15.8, -3.75, 4.5), (-15.8, 3.75, 4.5), .5, W), nut((-15.8, -3.75, 4.5), (0, -1, 0), .9, W, washer=False, stub=0))
    a.add(blk(-13.4, -4.5, -1.2, 1.2, 4.2, 4.65, W, .1), screw((-12.4, 0, 4.65), (0, 0, 1), .8, W), screw((-5.6, 0, 4.65), (0, 0, 1), .8, W))
    a.add(tangent(-36.2, -24.5, 5.7, 2.7, W), knob((-37.6, 1.7, 6.6), (0, 1, 0), 2.1, .9, W, 22, .3), knob((-37.6, -1.7, 6.6), (0, -1, 0), 1.4, .6, W, 16, .2), blk(-38.8, -36.6, -1.7, 1.7, 5.6, 7.0, W, .2, .3))
    # feed block: brass casting through the receiver, mouth on the right, way out on the left
    for s, wide in ((-1, 2.3), (1, 1.2)):
        y0, y1 = s * (w - .5), s * (w + wide)
        a.add(slab([(-16.2, -4.0), (-5.1, -4.0), (-5.1, 2.6), (-13.9, 2.6), (-13.9, .8), (-16.2, .3)], s * (w - .6), s * (w + .5), brass, .12, [[(-14.6, -1.5), (-6.7, -1.5), (-6.7, 1.0), (-14.6, 1.0)]], r=.35))
        a.add(blk(-14.7, -6.6, s * (w - .8), s * (w + .02), -1.6, 1.1, DARK, 0))
        a.add(slab([(s * (w + .2), -1.35), (s * (w + .2), -4.0), (s * (w + wide - 1.0), -4.0), (s * (w + wide), -3.0), (s * (w + wide), -2.2), (s * (w + wide - .8), -1.35)], -16.2, -5.1, brass, .12, axis="x", r=.45))
        a.add(slab([(s * (w + .2), 1.0), (s * (w + wide * .7), 1.35), (s * (w + wide * .7), 2.1), (s * (w + .2), 2.6)], -13.9, -5.1, brass, .12, axis="x", r=.3))
        a.add(blk(-6.7, -5.1, s * (w + .2), s * (w + wide * .8), -2, 1.6, brass, .15, .2), blk(-16.2, -14.7, s * (w + .2), s * (w + wide * .7), -2, .3, brass, .15, .2))
        a.add(join([blk(x, x + .8, s * (w - .3), s * (w + wide * .5), -1.4, -.7, STEEL, .1) for x in (-13.6, -11.2, -8.9)]), rod((-14.4, s * (w + wide * .55), 1.0), (-6.6, s * (w + wide * .55), 1.0), .22, STEEL, 8))
        a.add(rivs([(-10.6, s * (w + wide), -2.6)], (0, s, 0), .8, brass), screw((-15.4, s * (w + .5), -3.2), (0, s, 0), .8, brass), screw((-5.9, s * (w + .5), 2.0), (0, s, 0), .8, brass))
    a.add(blk(-13, -7.6, -w - 1.2, -w + .1, -5.2, -4.4, W, .1), rod((-13.2, -w - .8, -4.8), (-7.4, -w - .8, -4.8), .28, W, 8))
    # right side: crank, check lever, buffer
    a.add(crank(-32.6, -3.9, -w, 7.2, -.35, W, 3.2), slab([(-23.4, .2), (-22.4, .9), (-20.9, .3), (-21.0, -1.4), (-22.4, -4.2), (-22.6, -5.6), (-21.0, -6.7), (-22.0, -7.6), (-24.2, -6.4), (-24.4, -4.6), (-23.2, -2.0)], -w - .8, -w, W, .15, r=.6), stud((-22, -w - .8, -.4), (0, -1, 0), [(0, 0), (0, .8), (.35, .8), (.35, 0)], W))
    a.add(slab([(-20.6, -4.2), (-19.6, -4.2), (-19.2, -7.6), (-20.2, -8.4), (-21, -7.4)], -w - .7, -w, W, .1, r=.3), slab([(-39.2, .4), (-36.8, .2), (-36.6, -1.1), (-38.4, -1.6), (-39.8, -.8)], -w - .5, -w, W, .12, r=.6), screw((-37.8, -w - .5, -.5), (0, -1, 0), 1.0, W))
    # left side: box of the fusee spring
    fb = [(w - .1, -4.6), (w + 1.7, -4.6), (w + 2.5, -3.6), (w + 2.5, -.9), (w + 1.7, .1), (w - .1, .1)]
    a.add(swept(fb, -34.5, -13.4 - 4.5, W, .25, .8), blk(-35.2, -34.4, w, w + 2.0, -4.0, -.5, W, .15, .2), rod((-18.1, w + 1.2, -2.2), (-16.9, w + 1.2, -2.2), .6, W), join([screw((x, w + 2.5, -2.2), (0, 1, 0), .7, W) for x in (-33, -26, -19.5)]), rivs([(x, w + 2.45, z) for x in row(-33.6, -19, 6) for z in (-3.7, -.8)], (0, 1, 0), .35, W))
    a.add(turn([(0, 0), (0, 1.5), (.6, 1.5), (.6, .9), (1.1, .9), (1.1, 0)], W, 18, axis="y").move(-32.6, w, -3.9 + 6.0))
    # rear end: crosspiece, trigger bar, safety, handles
    a.add(slab([(-3.3, -6.9), (3.3, -6.9), (3.3, 2.9), (-3.3, 2.9)], -41.0, -39.9, W, .15, axis="x", r=.4), blk(-42.4, -40.9, -4.6, 4.6, 1.0, 2.3, W, .2, .3), blk(-42.0, -38.6, -4.6, 4.6, -7.9, -6.7, W, .2, .3))
    a.add(spades(-43.3, 6.0, -7.0, 1.7, 3.2, WOOD, W, 1.6, -41.6), blk(-42.3, -41.0, -1.6, 1.6, -2.6, .9, W, .25, .4), stud((-42.3, .95, -.7), (-1, 0, 0), [(0, 0), (0, .5), (.8, .5), (.8, 1.0), (1.3, .9), (1.5, 0)], W, 16), stud((-42.3, -.95, -.7), (-1, 0, 0), [(0, 0), (0, .5), (.8, .5), (.8, 1.0), (1.3, .9), (1.5, 0)], W, 16))
    a.add(pipe([(-42.6, -.9, .9), (-43.4, -2.4, 1.8), (-43.5, -3.6, 1.3)], .28, W), ball(.75, W, 12).move(-43.5, -3.7, 1.1), nut((-41, 2.4, -1.2), (-1, 0, 0), 1.1, W), nut((-41, -2.4, -4.6), (-1, 0, 0), 1.1, W), nut((-41, 2.4, -4.6), (-1, 0, 0), 1.1, W))
    # below: joint for the elevating screw, sear pins, trunnion block
    a.add(join([slab([(-29.2, -7.2), (-25.4, -7.2), (-26.2, -9.0), (-27.4, -9.6), (-28.6, -9.0)], s * 1.1, s * 1.9, W, .12, r=.4) for s in (1, -1)]), rod((-27.4, -2.4, -8.3), (-27.4, 2.4, -8.3), .55, STEEL), stud((-27.4, -2.3, -8.3), (0, -1, 0), [(0, 0), (0, 1.1), (.6, 1.1), (1.1, .7), (1.1, 0)], W), chain([(-27.4, -3.0, -8.4), (-26.2, -3.1, -9.6), (-24.6, -2.8, -7.4)], 1.0, .1))
    a.add(rod((-12.8, 0, -7.2), (-12.8, 0, -8.0), .5, W), ball(.95, W, 14).move(-12.8, 0, -8.4))
    a.add(slab([(-2.4, -4.2), (3.0, -4.2), (2.4, -8.0), (1.4, -10.1), (-1.4, -10.1), (-2.4, -8.0)], -1.75, 1.75, W, .2, r=.7), rod((0, -2.0, -8.7), (0, 2.0, -8.7), .95, STEEL))
    # jacket with filler, steam pipe, drain and foresight; the barrel lies in its lower half
    a.add(turn([(-2.6, 0), (-2.6, 5.6), (1.8, 5.6), (1.8, 0)], J), jacket(1.2, 56.0, 5.55, J, 18 if fluted else 0, .5, (.9, 1.2), 2.4), turn([(55.6, 0), (55.6, 5.7), (59.4, 5.7), (59.4, 5.2), (59.9, 5.0), (59.9, 0)], J))
    a.add(rod((-.4, -1.7, 4.8), (-.4, -2.6, 6.8), 1.15, J), rod((-.4, -2.5, 6.6), (-.4, -3.2, 8.1), .95, "plain #8a2a1c rough=.7", 14, .2), chain([(-.4, -3.0, 7.2), (-1.6, -4.4, 5.8), (-1.6, -5.4, 2.8)], .9, .1, brass))
    a.add(stud((55.2, -.6, -4.9), (0, -.25, -1), [(0, 0), (0, 1.5), (1.7, 1.5), (1.7, 1.15), (2.8, 1.15), (2.8, .7), (2.6, .7), (2.6, 0)], brass), stud((51, 1.8, -4.9), (0, .35, -1), [(0, 0), (0, .9), (.9, .9), (.9, .5), (1.6, .5), (1.6, 0)], J))
    a.add(slab([(56.1, 5.4), (58.7, 5.4), (58.7, 7.2, .9), (56.1, 7.2, .9)], -.8, -.5, W, .06, r=.3), slab([(56.1, 5.4), (58.7, 5.4), (58.7, 7.2, .9), (56.1, 7.2, .9)], .5, .8, W, .06, r=.3), blk(56, 58.8, -1.0, 1.0, 5.2, 5.8, W, .1), slab([(57, 5.6), (57.9, 5.6), (57.6, 7.9), (57.3, 7.9)], -.12, .12, W, .04))
    # muzzle
    z = -3.2
    if booster_:
        a.add(holed(59.8, 67.4, 3.05, .4, 8, 1, (.62, .5), 6, W, band=(4.0, 1.0), seg=16).move(0, 0, z), turn([(59.9, 0), (59.9, 2.7), (64.4, 2.7), (64.6, 2.0), (64.6, 0)], W, z=z), turn([(67.4, 2.7), (67.4, 3.0), (67.9, 3.0), (67.9, 1.0), (66.6, 1.0), (66.6, 2.7)], W, z=z), barrel([(63, .95), (66.3, .95)], mat=STEEL).move(0, 0, z))
        a.add(screw((61.2, -3.0, z + .5), (0, -1, 0), .7, W), chain([(60.8, -2.6, z - 1.9), (62.8, -2.9, z - 4.6), (64.6, -1.8, z - 2.6)], 1.0, .11))
    else:
        a.add(turn([(59.8, 0), (59.8, 1.9), (61.0, 1.9), (61.0, 0)], W, z=z), barrel([(60, 1.25), (61.5, 1.25), (61.5, .95), (66.3, .95)], mat=STEEL).move(0, 0, z))
    a.mark(trunnion=(0, 0, -8.7), grip_r=(-44.1, -6.0, -2.6), grip_l=(-44.1, 6.0, -2.6), trigger=(-43.6, 0, -.7), feed_r=(-10.6, -w - 1.7, -.3), feed_l=(-10.6, w + 1.0, -.3), muzzle=(67.9, 0, -3.2), eject=(-20, 0, -7.4), hose=(55.2, -1.3, -7.6), lug=(-27.4, 0, -8.3), sight=(-34, 0, 9), carry=(-14, 0, 4.6), under=(24, 0, -5.4), top=(24, 0, 5.4), butt=(-41, 0, -2))
    a.o.update(cal="303", pitch=2.45, feed="right", eats="cloth", tw=1.75, width=w)



def prism(x, y, z, mat=BLUED, back=1, drum=2.3):
    """prism sight as on the MG 08 or the Type 92: block with a drum, short objective, eyepiece with a rubber cup"""
    p = blk(x - 1.6, x + 1.6, y - 1.5, y + 1.5, z, z + 2.4, mat, .15) + blk(x - 2.6, x + 2.8, y - 1.7, y + 1.7, z + 2.2, z + 7.4, mat, .3, .9)
    p = p + turn([(x + 2.6, 0), (x + 2.6, 1.7), (x + 6.0, 1.7), (x + 6.0, 1.35), (x + 5.2, 1.3), (x + 5.2, 0)], mat, y=y, z=z + 5.8) + bar(x + 5.0, x + 5.25, 1.3, "glass #6f87a0", y=y, z=z + 5.8)
    p = p + turn([(x - 2.4, 0), (x - 2.4, 1.5), (x - 5.0, 1.5), (x - 5.0, 1.25), (x - 6.2, 1.25), (x - 6.2, 0)][::-1], mat, y=y, z=z + 4.6) + turn([(x - 8.0, .9), (x - 8.0, 1.75), (x - 7.2, 1.5), (x - 6.0, 1.5), (x - 6.0, .9), (x - 7.6, .9)], "rubber", y=y, z=z + 4.6)
    s = 1 if y >= 0 else -1
    return p + knob((x, y + s * 1.7, z + 4.6), (0, s, 0), 2 * drum, 1.3, mat, 26) + screw((x, y + s * 3.0, z + 4.6), (0, s, 0), 1.2, mat) + knob((x - .4, y, z + 7.4), (0, 0, 1), 2.0, .9, mat, 16)


def medal(p, n, r, mat=BRASS):
    return stud(p, n, [(0, 0), (0, r), (.35, r), (.35, r * .82), (.2, r * .78), (.2, 0)], mat)


def optic_rail(x0, x1, y, z, mat=BLUED):
    return blk(x0, x1, y - 1.0, y + 1.0, z, z + .8, mat, .1)


def maxim(a, style="1910", paint_=None, body=None, wood=None, fluted=None, optic=None, filler=None, muzzle=None, feed=None, medal_=None):
    """Maxim family. style 1910 (Russia, 110.7 cm), 08 (Germany, 117.5 cm with cone and disc), 24 (China), 1905 (early, brass). fluted: number of ribs; optic: prism sight; filler: big snow lid; muzzle: booster, cone, disc"""
    D = {"1910": ("paint #414b28 wear=.5 dirt=.35 rough=.5", "blued #1d1e20 wear=.5 rough=.42", "ebony", 26, 0, 1, "booster", "gunmetal wear=.5", 0), "08": ("paint #4d5145 wear=.5 dirt=.35 rough=.55", BLUED, WOOD, 0, 1, 0, "disc", "gunmetal wear=.5", 0),
         "24": ("blued #2b2d2e wear=.5 rough=.42", BLUED, WOOD, 0, 0, 0, "cone", "gunmetal wear=.5", 1), "1905": (BRASS, BLUED, WOOD, 0, 0, 0, "booster", BRASS, 0)}[style]
    J, W, wd, fl, op, sn, mz, fd, md = [d if v is None else v for v, d in zip((paint_, body, wood, fluted, optic, filler, muzzle, feed, medal_), D)]
    w, end, Z = 3.8, 53.5 if style in ("1910", "1905") else 50.4, -3.0
    a.kg = 20
    low = -13.2 if style in ("1910", "1905") else -14.2
    side = [(-42, 1.4), (-3, 1.9), (-3, -10.8), (-8.5, low + .5), (-38.5, low), (-42, low + 2.6)]
    a.add(*[slab(side, s * (w - .4), s * w, W, .08, r=.5) for s in (1, -1)], slab([(-41, 1.2), (-3.4, 1.4), (-3.4, -10.4), (-8.8, low + .9), (-38, low + .4), (-41, low + 3)], -w + .3, w - .3, W, .05))
    a.add(slab([(-8.5, low + .5), (-38.5, low), (-38.5, low - .3), (-8.5, low + .2)], -w - .05, w + .05, W, .08))
    for s in (1, -1):
        a.add(rivs(row((-37, s * w, low + .8), (-10, s * w, low + 1.2), 12), (0, s, 0), .5, W), rivs(row((-4.2, s * w, -10), (-4.2, s * w, .9), 6), (0, s, 0), .55, W), rivs(row((-41, s * w, -9), (-41, s * w, .4), 5), (0, s, 0), .5, W))
        a.add(blk(-41.6, -15.6, s * (w - .1), s * (w + .25), .5, 1.6, W, .08))
    # covers
    a.add(swept([(-3.6, 0), (3.6, 0), (3.6, 1.0), (2.9, 2.0), (-2.9, 2.0), (-3.6, 1.0)], -41.8, -16.4, W, .12, .6).move(0, 0, 1.55), swept([(-3.5, 0), (3.5, 0), (3.5, .9), (2.9, 1.6), (-2.9, 1.6), (-3.5, .9)], -14.2, -3.2, W, .1, .5).move(0, 0, 1.6))
    a.add(*[slab([(-16.6, 1.4), (-13.9, 1.4), (-14.1, 3.0), (-14.8, 4.0), (-15.8, 4.0), (-16.4, 3.1)], y, y + .8, W, .1, r=.4) for y in (-3.5, -1.5, .7, 2.7)], rod((-15.2, -3.9, 3.0), (-15.2, 3.9, 3.0), .5, W), blk(-42.6, -40.6, -1.6, 1.6, 2.4, 4.0, W, .2, .4))
    a.add(tangent(-31, -19, 3.4, 2.6, W), blk(-39, -33, -.8, .8, 3.4, 3.8, W, .1), screw((-36, 0, 3.8), (0, 0, 1), .8, W), screw((-12.4, 1.4, 3.2), (0, 0, 1), .8, W), screw((-5.6, -1.4, 3.2), (0, 0, 1), .8, W))
    # feed block
    for s, wide in ((-1, 1.9), (1, 1.3)):
        a.add(slab([(-13.6, -4.6), (-4.6, -4.6), (-4.6, 1.2), (-13.6, 1.2)], s * (w - .5), s * (w + .4), fd, .12, [[(-12.5, -2.6), (-5.7, -2.6), (-5.7, -.2), (-12.5, -.2)]], r=.4), blk(-12.6, -5.6, s * (w - .8), s * (w + .03), -2.7, -.1, DARK, 0))
        a.add(slab([(s * (w + .2), -2.4), (s * (w + .2), -4.6), (s * (w + wide - .7), -4.6), (s * (w + wide), -3.8), (s * (w + wide), -3.0), (s * (w + wide - .6), -2.4)], -13.2, -5.0, fd, .1, axis="x", r=.4), slab([(s * (w + .2), -.4), (s * (w + wide * .7), 0), (s * (w + wide * .7), .8), (s * (w + .2), 1.2)], -13.2, -5.0, fd, .1, axis="x", r=.25))
        a.add(*[blk(x, x + .8, s * (w - .3), s * (w + wide * .5), -2.5, -1.9, STEEL, .1) for x in (-11.8, -9.6, -7.4)], *[screw((x, s * (w + .4), z), (0, s, 0), .8, W) for x in (-13.1 + .1, -5.1) for z in (-4.1, .7)])
    # crank with its roller on the right, spring box on the left
    a.add(crank(-33.5, -6.0, -w, 9.0, -1.2, W, 3.6), stud((-22.5, -w, -8.6), (0, -1, 0), [(0, 0), (0, 1.0), (1.4, 1.0), (1.4, .5), (1.8, .5), (1.8, 0)], STEEL), blk(-12, -6, -w - .5, -w, -7.4, -6.2, W, .12, .3))
    fb = [(-40.2, -4.2), (-36, -4.6), (-28, -5.9), (-20, -6.4), (-12.5, -6.3), (-10.8, -6.9), (-10.6, -9.0), (-12, -10.2), (-22, -10.6), (-34, -10.4), (-39.2, -9.4), (-41, -7.2)] if style in ("1910", "1905") else [(-39.5, -4.6), (-12.5, -5.4), (-11, -6.4), (-11, -9.2), (-12.5, -10.4), (-38.5, -11), (-40.8, -9.4), (-41, -6)]
    a.add(slab(fb, w - .05, w + 2.7, J if style == "1910" else W, .5, r=1.6), rod((-11, w + 1.2, -8.1), (-9.2, w + 1.2, -8.1), .7, W), *[screw((x, w + 2.7, -8.3), (0, 1, 0), .8, W) for x in (-37, -15)])
    if md:
        a.add(medal((-34.5, w + 2.7, -7.7), (0, 1, 0), 2.5, BRASS))
    # rear end
    a.add(slab([(-3.6, low + 1), (3.6, low + 1), (3.6, 1.6), (-3.6, 1.6)], -42.9, -41.9, W, .15, axis="x", r=.5), blk(-44.4, -42.6, -4.4, 4.4, -.6, .7, W, .2, .3), blk(-44.0, -42.6, -4.4, 4.4, low + 2.1, low + 3.4, W, .2, .3))
    a.add(spades(-46.3, 5.4, low + 2.9, -.2, 3.1, wd, W, 1.5, -43.6), blk(-44.6, -43.0, -1.9, 1.9, -5.8, -1.2, W, .25, .6), slab([(-44.4, -1.0), (-45.4, -1.2), (-45.6, -3.6), (-44.9, -3.9), (-44.4, -3.4)], -1.5, 1.5, STEEL, .12, r=.2), pipe([(-44.2, 1.0, -5.6), (-45.4, 1.2, -5.0), (-46.0, 0, -4.6), (-45.4, -1.2, -5.0), (-44.2, -1.0, -5.6)], .28, W), nut((-42.9, 2.4, -8.8), (-1, 0, 0), 1.1, W), nut((-42.9, -2.4, -8.8), (-1, 0, 0), 1.1, W))
    # trunnions, lug, jacket
    a.add(slab([(-3.6, -4.5), (3.2, -4.5), (2.6, -8.4), (1.2, -9.7), (-1.2, -9.7), (-3.2, -8.6)], -3.1, 3.1, J, .25, r=.8), rod((0, -4.3, -7.6), (0, 4.3, -7.6), 1.25, STEEL))
    a.add(*[slab([(-31, low + .1), (-25.5, low + .1), (-26.6, low - 2.0), (-28.2, low - 2.7), (-29.8, low - 2.0)], s * 1.2, s * 2.1, W, .12, r=.5) for s in (1, -1)], rod((-28.2, -2.6, low - 1.4), (-28.2, 2.6, low - 1.4), .6, STEEL))
    r = 5.7
    a.add(turn([(-3.2, 0), (-3.2, r - .1), (2.6, r - .1), (2.6, 0)], J), jacket(2.2, end - 3.4, r, J, fl, .42, (2.6, 2.4), 1.7), turn([(end - 3.8, 0), (end - 3.8, r + .1), (end - .5, r + .1), (end - .4, r - .4), (end, r - .5), (end, 0)], J))
    a.add(stud((end - 2.6, 1.2, -4.9), (0, .2, -1), [(0, 0), (0, 1.3), (1.9, 1.3), (1.9, .9), (3.0, .9), (3.0, 0)], fd if fd != BRASS else BRASS), stud((end - .2, 0, 3.4), (1, 0, 0), [(0, 0), (0, .7), (.7, .6), (.7, 0)], J), pipe([(end - 2.4, 1.6, -7.6), (end - 1.2, 1.9, -8.6), (end - 2.4, 2.1, -9.6), (end - 3.4, 1.8, -8.6), (end - 2.5, 1.6, -7.6)], .14), chain([(end - 2.4, 1.9, -9.5), (end - 2.8, 1.9, -13.0), (end - 2.4, 1.6, -16.0)], 1.1, .11) if style == "1910" else None)
    a.add(blade(end - 3.2 if style != "08" else 8.0, r - .2, 2.6 if style != "08" else 6.6, W, 1.7 if style != "08" else 0))
    if sn:
        fx = 25.0
        a.add(turn([(2.6, 0), (2.6, 3.4), (4.4, 3.6), (6.2, 4.7), (7.3, 4.8), (7.3, 0)], J, axis="z").move(fx, 0, 0), turn([(0, 0), (0, 5.2), (.5, 5.35), (1.0, 5.2), (1.5, 3.8), (1.7, 0)], J, axis="z").rot("y", -4).move(fx + .3, 0, 7.45))
        a.add(blk(fx - 6.6, fx - 4.6, -1.5, 1.5, 6.2, 8.6, J, .2, .5), rod((fx - 5.6, -2.0, 7.6), (fx - 5.6, 2.0, 7.6), .45, W), slab([(fx + 4.6, 7.9), (fx + 6.2, 7.6), (fx + 6.9, 9.6), (fx + 7.6, 14.2), (fx + 8.2, 15.0), (fx + 7.0, 15.3), (fx + 6.4, 14.4), (fx + 5.6, 10.0)], -.6, .6, J, .15, r=.5))
    else:
        a.add(stud((5.6, -1.4, 5.0), (0, -.25, 1), [(0, 0), (0, 1.6), (1.4, 1.6), (1.4, 1.15), (2.4, 1.1), (2.4, 0)], W))
    # muzzle
    if mz == "booster":
        a.add(turn([(end - .1, 0), (end - .1, 2.7), (end + 2.9, 2.7), (end + 3.1, 2.3), (end + 3.1, 0)], W, z=Z), holed(end + 3, end + 8, 2.05, .4, 6, 1, (.5, .5), 6, W, band=(2.6, .7), seg=16).move(0, 0, Z), knob((end + .4, 0, Z), (1, 0, 0), 5.7, 1.0, W, 28), turn([(end + 2, 0), (end + 2, 1.7), (end + 5.4, 1.6), (end + 5.6, 1.0), (end + 5.6, 0)], W, z=Z), turn([(end + 8, 1.7), (end + 8, 2.0), (end + 8.4, 1.9), (end + 8.4, .8), (end + 7.4, .8), (end + 7.4, 1.7)], W, z=Z))
        a.marks["muzzle"] = V(end + 8.4, 0, Z)
    else:
        L = end + (10.2 if mz == "cone" else 15.6)
        a.add(turn([(end - .1, 0), (end - .1, 2.5), (end + 1.6, 2.5), (end + 1.6, 1.9), (end + 5.6, 1.7), (end + 5.6, 1.2), (L - 5.4, 1.0), (L, 2.0), (L, 1.75), (L - 5.4, .6), (L - 8, .6), (L - 8, 0)], W, z=Z), nut((end + 1.4, 0, Z), (1, 0, 0), 3.4, W, .9, False, 6, 0))
        if mz == "disc":
            a.add(turn([(end + 6.4, 1.2), (end + 6.4, 5.6), (end + 6.9, 5.6), (end + 6.9, 1.2)], W, z=Z), knob((end + 6.9, 0, Z), (1, 0, 0), 3.4, .8, W, 18))
        a.marks["muzzle"] = V(L, 0, Z)
    if op:
        a.add(blk(-38, -30, w - .1, w + 1.3, -2.0, .4, W, .12, .2), prism(-34, w + .2, .2, W))
    a.mark(trunnion=(0, 0, -7.6), grip_r=(-47.0, -5.4, low / 2 + 1.0), grip_l=(-47.0, 5.4, low / 2 + 1.0), trigger=(-45.5, 0, -2.5), feed_r=(-9.1, -w - 1.3, -1.4), feed_l=(-9.1, w + .8, -1.4), eject=(-1, 0, -9), hose=(end - 2.6, 1.8, -7.8), lug=(-28.2, 0, low - 1.4), sight=(-31, 0, 6), carry=(-16, 0, 3.6), under=(22, 0, -5.8), top=(22, 0, 5.8), butt=(-43, 0, -5))
    a.o.update(cal="7.62r" if style == "1910" else "7.92" if style != "1905" else "303", pitch=2.4, feed="right", eats="cloth", tw=3.1, width=w)


def mouth(x0, x1, z0, z1, w, s, mat=BLUED, lip=1.4, dark=True, rail=.45):
    """feed opening in the side of a receiver (s = 1 left, -1 right): frame, dark inside, lip for the belt"""
    q = slab([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], s * (w - .3), s * (w + rail), mat, .1, [[(x0 + .7, z0 + .6), (x1 - .7, z0 + .6), (x1 - .7, z1 - .6), (x0 + .7, z1 - .6)]], r=.3)
    if dark:
        q = q + blk(x0 + .6, x1 - .6, s * (w - .7), s * (w + .02), z0 + .5, z1 - .5, DARK, 0)
    if lip:
        q = q + slab([(s * w, z0 + .7), (s * w, z0 - .1), (s * (w + lip * .7), z0 - .5), (s * (w + lip), z0 - .2), (s * (w + lip * .8), z0 + .5)], x0 + .3, x1 - .3, mat, .08, axis="x", r=.2)
        q = q + rod((x0 + .5, s * (w + lip * .55), z1 - .3), (x1 - .5, s * (w + lip * .55), z1 - .3), .25, STEEL) + blk(x0 + .6, x0 + 1.3, s * w, s * (w + lip * .7), z1 - .7, z1, mat, .08) + blk(x1 - 1.3, x1 - .6, s * w, s * (w + lip * .7), z1 - .7, z1, mat, .08)
    return q


def browning(a, kind="m1919a4", body=None, paint_=None, wood=None):
    """Browning .30: m1917 (water jacket, 98 cm) or m1919a4 (perforated jacket, 96 cm)"""
    W = body or ("park #2f3130 wear=.6" if kind == "m1919a4" else "park #35372f wear=.6")
    J, wd, w = paint_ or "paint #42452f wear=.5 dirt=.35", wood or "walnut #3a2416", 2.95
    a.kg = 14
    a.add(blk(-36, -1, -w + .15, w - .15, -8.4, 3.3, W, .1), *[slab([(-36.2, -8.6), (-.8, -8.6), (-.8, 3.4), (-36.2, 3.4)], s * (w - .3), s * w, W, .07, r=.25) for s in (1, -1)])
    for s in (1, -1):
        a.add(rivs(row((-35, s * w, -7.8), (-8, s * w, -7.8), 9), (0, s, 0), .55, W), rivs([(x, s * w, z) for x in (-35.2, -31) for z in (-5.5, -2.5, .5, 2.6)], (0, s, 0), .55, W), rivs([(x, s * w, z) for x in (-6.6, -4.4) for z in (-4.2, -1.4)], (0, s, 0), .8, W))
        a.add(mouth(-12.2, -3.2, .3, 3.5, w, s, W, 1.5), nut((-3, s * w, -6.4), (0, s, 0), 1.8, W, .8), blk(-30, -14.5, s * w, s * (w + .3), -4.6, -3.9, W, .08))
    cov = [(-2.9, 0), (2.9, 0), (2.9, .5), (2.3, 1.3), (-2.3, 1.3), (-2.9, .5)]
    a.add(swept(cov, -29.5, -2.4, W, .1, .4).move(0, 0, 3.35), blk(-21, -9, -1.0, 1.0, 4.5, 5.1, W, .12, .2), blk(-6.4, -3.4, -1.5, 1.5, 4.5, 5.0, W, .1, .2), blk(-36, -29.8, -2.8, 2.8, 3.3, 4.2, W, .15), rod((-29.6, -3.3, 3.9), (-29.6, 3.3, 3.9), .42, STEEL))
    a.add(blk(-34.8, -30.0, -1.5, 1.5, 4.1, 5.6, W, .15, .4), slab([(-1.3, 0), (1.3, 0), (1.3, 7.2), (.9, 7.8), (-.9, 7.8), (-1.3, 7.2)], -.18, .18, W, .05, [[(-.55, 1.6), (.55, 1.6), (.55, 6.8), (-.55, 6.8)]], "x").move(-32.0, 0, 5.2), blk(-32.4, -31.6, -1.6, 1.6, 8.4, 9.3, W, .08), knob((-33.4, 1.5, 4.9), (0, 1, 0), 1.6, .7, W, 16))
    # cocking handle, back plate with buffer, trigger and grip
    a.add(blk(-22, -12.6, -w - .12, -w + .05, -.9, .3, DARK, 0), stud((-13.6, -w, -.3), (0, -1, 0), [(0, 0), (0, .55), (1.0, .55), (1.4, .85), (4.4, .95), (4.7, .6), (4.7, 0)], STEEL))
    a.add(slab([(-3.1, -8.7), (3.1, -8.7), (3.1, 3.5), (-3.1, 3.5)], -37.4, -36.1, W, .15, axis="x", r=.4), turn([(-43.0, 0), (-43.0, 1.35), (-42.2, 1.65), (-37.2, 1.65), (-37.2, 0)], W, z=-.6), knob((-43.0, 0, -.6), (-1, 0, 0), 2.6, .5, W, 20), screw((-43.5, 0, -.6), (-1, 0, 0), 1.6, W))
    a.add(slab([(-37.3, -2.6), (-42.6, -2.4), (-43.2, -3.6), (-42.0, -4.2), (-41.8, -13.4), (-39.6, -13.4), (-39.2, -5.2), (-37.3, -4.6)], -.5, .5, W, .1, r=.4), pistol(-40.4, -4.2, 9.4, 2.7, 3.6, 4, wd, W), slab([(-37.4, -3.4), (-39.0, -4.4), (-38.6, -7.6), (-37.9, -9.0), (-37.4, -8.8), (-38.0, -7.2), (-37.9, -5.2), (-37.3, -4.6)], -.35, .35, STEEL, .08, r=.2))
    a.add(*[slab([(-32, -8.5), (-26.5, -8.5), (-27.8, -10.4), (-29.2, -11.0), (-30.8, -10.4)], s * 1.0, s * 1.8, W, .1, r=.4) for s in (1, -1)], rod((-29.2, -2.2, -9.8), (-29.2, 2.2, -9.8), .5, STEEL))
    a.add(slab([(-5.4, -8.5), (-.6, -8.5), (-1.2, -11.2), (-4.8, -11.2)], -1.7, 1.7, W, .15, r=.4), rod((-3, -2.4, -9.9), (-3, 2.4, -9.9), .6, STEEL))
    if kind == "m1917":
        z, r, e = .8, 4.65, 52.0
        a.add(turn([(-1.2, 0), (-1.2, r), (2.0, r + .15), (3.0, r + .15), (3.0, 0)], J, z=z), jacket(2.8, e, r, J).move(0, 0, z), turn([(e - .1, 0), (e - .1, r + .12), (e + 1.4, r + .05), (e + 1.7, r - .4), (e + 1.7, 0)], J, z=z), turn([(e + 1.6, 0), (e + 1.6, 2.1), (e + 3.4, 1.9), (e + 3.4, 1.35), (e + 4.6, 1.3), (e + 4.6, .4), (e + 2.5, .4), (e + 2.5, 0)], W))
        a.add(blade(e, z + r, 2.6, W, 2.0), stud((4.0, 1.6, z + 4.2), (0, .3, 1), [(0, 0), (0, 1.3), (1.0, 1.3), (1.0, 1.0), (1.9, 1.0), (1.9, 0)], W), stud((e - 2, 0, z - 4.2), (0, 0, -1), [(0, 0), (0, 1.2), (1.4, 1.2), (1.4, .85), (2.8, .85), (2.8, 0)], W), rivs([(1.4, (r + .1) * math.cos(t), z + (r + .1) * math.sin(t)) for t in np.arange(10) * math.pi / 5], (0, 0, 1), .01, J))
        a.mark(muzzle=(e + 4.6, 0, 0), hose=(e - 2, 0, z - 7), under=(24, 0, z - r), top=(24, 0, z + r))
    else:
        a.add(turn([(-1.2, 0), (-1.2, 2.9), (.4, 2.9), (.8, 2.45), (.8, 0)], W), holed(.4, 49.5, 2.35, .3, 6, 11, (.36, .62), 2, W, True, (1.2, .8), 12), bar(-1, 50, 1.35, W), turn([(49.2, 0), (49.2, 2.45), (51.8, 2.4), (52.2, 1.95), (55.2, 1.9), (55.2, 1.3), (54.8, 1.2), (54.6, .45), (50, .45), (50, 0)], W))
        a.add(slab([(-2.6, 3.3), (.2, 3.3), (.2, 4.4), (-.5, 6.4), (-1.2, 6.4), (-2.6, 4.4)], -1.4, -.95, W, .06, r=.2), slab([(-2.6, 3.3), (.2, 3.3), (.2, 4.4), (-.5, 6.4), (-1.2, 6.4), (-2.6, 4.4)], .95, 1.4, W, .06, r=.2), blk(-1.2, -.6, -.15, .15, 3.3, 7.2, W, .04))
        a.mark(muzzle=(55.2, 0, 0), hose=(0, 0, 0), under=(24, 0, -2.4), top=(24, 0, 2.4))
    a.mark(trunnion=(-3, 0, -9.9), grip_r=(-40.6, 0, -8.6), grip_l=(-29.2, 1.8, -12), trigger=(-38.4, 0, -6), feed_r=(-7.7, -w - 1.4, 1.9), feed_l=(-7.7, w + 1.4, 1.9), eject=(-16, 0, -8.7), lug=(-29.2, 0, -9.8), sight=(-32, 0, 9.5), carry=(-16, 0, 4.7), butt=(-37, 0, -3))
    a.o.update(cal="3006", pitch=2.3, feed="left", eats="cloth", tw=1.8, width=w)


def m2hb(a, body="park #2b2d2c wear=.65", hider=True, wood=None):
    """Browning M2 heavy barrel, cal .50, 165 cm, 38 kg"""
    W, w = body, 4.1
    a.kg = 38
    a.add(blk(-54, 1.6, -w + .2, w - .2, -8.0, 4.3, W, .1), *[slab([(-54.2, -8.3), (.4, -8.3), (1.8, -6.8), (1.8, 4.4), (-54.2, 4.4)], s * (w - .4), s * w, W, .1, r=.5) for s in (1, -1)])
    for s in (1, -1):
        a.add(rivs(row((-52, s * w, -7.4), (-12, s * w, -7.4), 12), (0, s, 0), .7, W), rivs(row((-52, s * w, 3.6), (-14, s * w, 3.6), 9), (0, s, 0), .7, W), rivs([(x, s * w, z) for x in (-6.5, -3) for z in (-5.6, -3.2, -.9)], (0, s, 0), 1.0, W), rivs([(-52.8, s * w, z) for z in (-5, -2, 1)], (0, s, 0), .7, W))
        a.add(mouth(-10.6, .2, .3, 4.7, w, s, W, 2.2, rail=.6), blk(-13.6, -11.2, s * w, s * (w + .8), 1.0, 4.0, W, .15, .4), nut((-20, s * w, -4.6), (0, s, 0), 1.6, W), screw((-30, s * w, 1.4), (0, s, 0), 1.2, W))
    a.add(swept([(-4.0, 0), (4.0, 0), (4.0, .8), (3.2, 1.9), (-3.2, 1.9), (-4.0, .8)], -37.5, .8, W, .15, .6).move(0, 0, 4.4), blk(-30, -13, -1.6, 1.6, 6.2, 6.9, W, .15, .3), blk(-54, -38.0, -3.9, 3.9, 4.3, 5.2, W, .15), rod((.2, -4.4, 5.0), (.2, 4.4, 5.0), .55, STEEL), stud((-36.0, -4.0, 5.2), (0, -1, 0), [(0, 0), (0, .8), (1.0, .8), (1.0, 0)], W), blk(-37.4, -34.2, -5.0, -3.9, 4.6, 5.8, W, .15, .4))
    # rear sight, front sight
    a.add(blk(-50.5, -42.5, -2.0, 2.0, 5.1, 6.6, W, .2, .4), *[slab([(-50, 6.4), (-43.2, 6.4), (-43.8, 9.0), (-49.4, 9.0)], s * 1.7, s * 2.1, W, .08, r=.6) for s in (1, -1)], slab([(-1.4, 0), (1.4, 0), (1.4, 7.6), (-1.4, 7.6)], -.2, .2, W, .06, [[(-.7, 1.6), (.7, 1.6), (.7, 6.9), (-.7, 6.9)]], "x", r=.2).move(-46.4, 0, 6.4), blk(-46.9, -45.9, -1.7, 1.7, 10.4, 11.5, W, .1), knob((-48.4, 2.1, 7.4), (0, 1, 0), 1.9, .8, W, 18), knob((-48.4, -2.1, 7.4), (0, -1, 0), 1.9, .8, W, 18))
    a.add(blk(-.8, 1.7, -1.1, 1.1, 6.0, 7.0, W, .12), blk(.2, .7, -.18, .18, 6.8, 10.0, W, .05), *[slab([(-.8, 6.8), (1.7, 6.8), (1.5, 9.6), (-.4, 9.6)], s * .85, s * 1.15, W, .07, r=.5) for s in (1, -1)])
    # retracting slide on the right, slot on the left
    a.add(blk(-37, -12.5, -w - 1.0, -w + .02, -1.4, .9, W, .15, .3), blk(-36, -14, -w - 1.35, -w - .9, -.8, .3, STEEL, .12), stud((-16.5, -w - 1.2, -.2), (0, -1, 0), [(0, 0), (0, .8), (1.0, .8), (1.2, 1.25), (5.4, 1.35), (5.8, .9), (5.8, 0)], W), blk(-18.6, -14.4, -w - 1.8, -w - 1.0, -1.5, 1.1, W, .2, .5), blk(-36, -20, w - .05, w + .05, -1.0, .3, DARK, 0), stud((-22.6, w, -.3), (0, 1, 0), [(0, 0), (0, .55), (.8, .55), (.8, 0)], STEEL))
    # back plate, buffer, spade grips, butterfly trigger
    a.add(slab([(-3.9, -7.9), (3.9, -7.9), (3.9, 4.6), (-3.9, 4.6)], -56.2, -54.1, W, .2, axis="x", r=.6), turn([(-59.6, 0), (-59.6, 1.7), (-59.0, 2.1), (-56.0, 2.1), (-56.0, 0)], W, z=-1.2), screw((-59.6, 0, -1.2), (-1, 0, 0), 2.2, W), *[blk(-61.2, -55.0, s * 4.4, s * 5.6, z - .6, z + .6, W, .2, .3) for s in (1, -1) for z in (4.1, -7.2)], blk(-56.3, -55, -5.4, 5.4, 3.4, 4.8, W, .2, .3), blk(-56.3, -55, -5.4, 5.4, -7.9, -6.5, W, .2, .3))
    wd = wood or "ebony #17130f"
    a.add(*[turn([(-6.6, 0), (-6.6, 1.35), (-5, 1.55), (-2, 1.75), (1, 1.7), (3.4, 1.45), (3.4, 0)], wd, axis="z").move(-60.4, s * 5.0, 0) for s in (1, -1)])
    a.add(slab([(-3.4, .6), (-3.4, 2.0), (-1.2, 2.2), (0, 1.5), (1.2, 2.2), (3.4, 2.0), (3.4, .6), (1.0, -.2), (-1.0, -.2)], -60.2, -59.5, W, .1, axis="x", r=.4).move(0, 0, 2.4), blk(-59.8, -56, -.8, .8, 2.2, 3.4, W, .15))
    # barrel support with its holes, barrel, carrying handle, flash hider
    a.add(turn([(1.6, 0), (1.6, 4.2), (3.4, 4.2), (3.8, 3.75), (3.8, 0)], W), holed(3.2, 26.5, 3.7, .55, 8, 4, (.36, .74), 2, W, True, (1.2, 2.0), 12), turn([(26, 0), (26, 3.9), (28.4, 3.9), (28.8, 3.3), (28.8, 0)], W), bar(2, 27, 2.0, W))
    a.add(turn([(28, 0), (28, 2.5), (32.6, 2.5), (33.0, 2.05), (36, 2.0), (92, 1.72), (92, 0)], W), turn([(34.0, 0), (34.0, 2.55), (37.6, 2.55), (37.6, 0)], W), blk(34.6, 37.2, -.8, .8, -4.6, -1.8, W, .2), nut((36, .8, -3.6), (0, 1, 0), 1.3, W), turn([(29.5, 0), (29.5, .5), (31, .55), (31.4, 1.35), (37, 1.5), (43.2, 1.35), (43.6, .7), (43.6, 0)], "walnut #2c1c12", z=-4.6))
    if hider:
        a.add(holed(94, 103.5, 2.05, .5, 5, 1, (.8, .45), 6, W, band=(.2, .8), seg=12), turn([(91.6, 0), (91.6, 2.05), (94.3, 2.05), (94.3, .9), (93, .65), (93, 0)], W))
    else:
        a.add(barrel([(91, 1.72), (99, 1.7)], .65, W))
    a.add(slab([(-3, -8.2), (3.2, -8.2), (2.8, -11.4), (-2.6, -11.4)], -2.0, 2.0, W, .2, r=.5), rod((0, -2.9, -10.0), (0, 2.9, -10.0), .75, STEEL), *[slab([(-36.4, -8.2), (-30.0, -8.2), (-31.6, -10.6), (-33.2, -11.4), (-34.8, -10.6)], s * 1.2, s * 2.1, W, .12, r=.5) for s in (1, -1)], rod((-33.2, -2.6, -10.0), (-33.2, 2.6, -10.0), .6, STEEL))
    a.mark(trunnion=(0, 0, -10.0), grip_r=(-60.4, -5.0, -1.4), grip_l=(-60.4, 5.0, -1.4), trigger=(-60, 0, 4), feed_r=(-5.2, -w - 2.4, 2.4), feed_l=(-5.2, w + 2.4, 2.4), muzzle=(103.5 if hider else 99, 0, 0), eject=(-16, 0, -8.4), lug=(-33.2, 0, -10.0), sight=(-46, 0, 11), carry=(37, 0, -4.6), under=(36, 0, -4.0), top=(14, 0, 3.8), butt=(-56, 0, -2))
    a.o.update(cal="50", pitch=2.55, feed="left", eats="m2", tw=2.1, width=w)


def strip_(n=24, cal="8lebel", mat="brass #a98a4a dirt=.3", pitch=1.55, seg=10):
    """rigid cartridge strip of the Hotchkiss guns; rounds lie on it along +X, the strip runs along Y from 0"""
    L, rim, base = ROUNDS[cal][:3]
    p = slab([(-.2, 0), (2.7, 0), (2.7, n * pitch), (-.2, n * pitch)], -.12, .0, mat, .03, axis="z", r=.3).move(.6, 0, 0)
    c = cartridge(cal, seg)
    cl = join([strap([(x, -.42 * base, .0), (x, -.5 * base, .3 * base), (x, -.34 * base, .62 * base)], .5, .08, mat, (0, -1, .3)) + strap([(x, .42 * base, .0), (x, .5 * base, .3 * base), (x, .34 * base, .62 * base)], .5, .08, mat, (0, 1, .3)) for x in (1.0, 3.0)])
    return join([p] + [(c.move(0, 0, base / 2 + .03) + cl).move(0, (i + .5) * pitch, 0) for i in range(n)])


def hotchkiss(a, body="gunmetal #3a3b3a wear=.5", brass="brass #8f7440 wear=.4 dirt=.5", wood=WOOD, rounds=18):
    """Hotchkiss 1914, 8 mm Lebel, 131 cm, 24 kg; five cooling rings, strips from the left"""
    W, w = body, 3.4
    a.kg = 24
    side = [(-43, -6.6), (3.2, -6.6), (3.2, 2.2), (1.5, 3.2), (-41.5, 3.2), (-43, 1.6)]
    a.add(slab(side, -w, w, W, .15, r=.5), swept([(-2.9, 0), (2.9, 0), (2.9, .5), (2.1, 1.4), (-2.1, 1.4), (-2.9, .5)], -40, -1, W, .12, .5).move(0, 0, 3.1), blk(-42, 2.6, -w - .25, w + .25, -3.6, -2.6, W, .12), *[rivs(row((-40, s * w, -5.6), (0, s * w, -5.6), 9), (0, s, 0), .6, W) for s in (1, -1)])
    a.add(*[mouth(-14.6, -3.2, -1.4, 2.6, w, s, W, 1.6) for s in (1, -1)], blk(-28, -20, -w - .06, -w + .1, -1.6, 1.4, DARK, 0), blk(-28.4, -19.6, -w - .3, -w, 1.3, 2.1, W, .1), stud((-6, -w, -5.0), (0, -1, 0), [(0, 0), (0, 1.1), (1.2, 1.1), (1.2, .8), (1.8, .8), (1.8, 0)], W))
    a.add(tangent(-33, -21, 4.5, 2.4, W, 0), bar(-36, -10, .42, STEEL, y=-w - .8, z=-4.6), knob((-36.5, -w - .8, -4.6), (-1, 0, 0), 2.0, 1.6, W, 18), blk(-12, -10, -w - 1.3, -w, -5.2, -4.0, W, .15))
    # barrel with rings, gas cylinder below
    a.add(rings(3.2, 18.6, 2.55, 4.1, 3.05, 1.15, W, 36), turn([(18.4, 0), (18.4, 2.55), (20.0, 2.5), (22.0, 2.1), (60, 1.85), (78, 1.6), (78, 0)], W), turn([(36.6, 0), (36.6, 2.85), (39.6, 2.85), (39.6, 0)], W), turn([(60.5, 0), (60.5, 2.35), (63.5, 2.35), (63.5, 0)], W), blade(62, 2.2, 3.2, W, 0, (2.6, 1.6)))
    a.add(turn([(76.5, 0), (76.5, 2.05), (85.8, 2.15), (86.4, 1.9), (86.4, 1.1), (80, .9), (80, 0)], W), *[blk(x, x + 2.4, -2.3, 2.3, -.3, .3, DARK, 0) for x in ()])
    z = -5.3
    a.add(turn([(-2, 0), (-2, 1.55), (26.4, 1.55), (28.0, 2.35), (36.6, 2.35), (37.4, 1.7), (38.6, 1.7), (39.0, 1.35), (42.4, 1.35), (42.4, 1.7), (44.6, 1.7), (45.2, 1.0), (47, .9), (47, 0)], W, z=z), slab([(36.8, -2), (39.4, -2), (38.8, -4.4), (37.4, -4.4)], -1.1, 1.1, W, .15), knob((44.6, 0, z), (1, 0, 0), 3.2, .8, W, 18), blk(3, 5.4, -1.2, 1.2, -4.4, -2, W, .2))
    # rear: brass guard and grip frame, wooden pistol grip
    a.add(slab([(-43.6, -6.9), (-28, -6.9), (-28, -8.0), (-35.5, -8.0), (-36.6, -8.6), (-43.6, -8.6)], -1.6, 1.6, brass, .15, r=.4), slab([(-3.2, -6.8), (3.2, -6.8), (3.2, 2.4), (2.2, 3.4), (-2.2, 3.4), (-3.2, 2.4)], -44.6, -42.9, brass, .2, axis="x", r=.5), guard(-29.5, -36.8, -7.9, 3.6, brass, 1.6), trigger(-33.4, -7.8, 2.8), pistol(-39.4, -8.4, 10.0, 3.1, 4.4, 10, wood, brass), knob((-44.6, 0, -1.6), (-1, 0, 0), 3.6, 1.2, W, 24))
    a.add(slab([(-3.4, -5.8), (3.4, -5.8), (2.6, -8.0), (1.2, -9.3), (-1.2, -9.3), (-2.6, -8.0)], -2.5, 2.5, W, .25, r=.7), rod((0, -4.0, -7.4), (0, 4.0, -7.4), 1.2, STEEL), *[slab([(-28.6, -7), (-23.4, -7), (-24.6, -9.0), (-26, -9.8), (-27.4, -9.0)], s * 1.0, s * 1.8, W, .12, r=.4) for s in (1, -1)], rod((-26, -2.2, -8.6), (-26, 2.2, -8.6), .55, STEEL))
    if rounds:
        a.add(strip_(rounds, "8lebel").move(-11.8, w - .4, .2), to="strip")
    a.mark(trunnion=(0, 0, -7.4), grip_r=(-40.4, 0, -13), grip_l=(-31, 3.4, -7), trigger=(-33, 0, -9.5), feed_l=(-9, w + 1, .4), feed_r=(-9, -w - 1, .4), muzzle=(86.4, 0, 0), eject=(-24, -w, 0), lug=(-26, 0, -8.6), sight=(-33, 0, 7), carry=(28, 0, 2), under=(30, 0, -7.6), top=(28, 0, 2.2), butt=(-44.6, 0, -2))
    a.o.update(cal="8lebel", pitch=1.55, feed="left", eats="strip", tw=2.5, width=w)


def type92(a, body="gunmetal #26272a wear=.5 rough=.5", wood="walnut #3a2517", rounds=18, optic=True, cone=True):
    """Type 92 (and Type 3), 7.7 mm, 115.6 cm, 27 kg; finned like a radiator, brass strips from the left, hanging grips"""
    W, w = body, 3.6
    a.kg = 27
    a.add(slab([(-33, -5.4), (7.4, -5.6), (7.4, 3.6), (4, 4.4), (-12, 4.4), (-13, 3.4), (-31, 3.4), (-33, 2.0)], -w, w, W, .2, r=.6), blk(-32, -13.5, -w - .5, w + .5, -1.8, .2, W, .2, .4), blk(-30, -14, -1.9, 1.9, 3.3, 4.4, W, .15, .3), blk(-25, -6, -w - .25, w + .25, -4.9, -3.4, W, .12), *[rivs(row((-30, s * (w + .5), -.8), (-16, s * (w + .5), -.8), 4), (0, s, 0), .8, W) for s in (1, -1)])
    # feed housing on the left with the oil box on top
    a.add(slab([(w - .2, 6.0), (w - .2, -5.4), (w + 1.6, -5.2), (w + 2.7, -3.6), (w + 2.9, 0), (w + 2.6, 4.2), (w + 1.4, 6.0)], -5.0, 5.0, W, .25, axis="x", r=.8), slab([(-3.4, 4.2), (w + 1.6, 4.2), (w + 1.6, 6.3), (-3.4, 6.3)], -5.0, 5.0, W, .2, axis="x", r=.4), blk(-4.4, 4.4, -2.4, 3.6, 6.1, 8.0, W, .25, .4), blk(-1.6, 1.6, -1.4, 2.4, 7.9, 9.6, W, .25, .5), blk(-4.2, 4.2, w + 2.0, w + 2.95, -.6, 1.4, DARK, 0), blk(-4.4, 4.4, w + 1.6, w + 3.6, -1.3, -.6, W, .12), stud((1.6, w + 2.8, 3.0), (0, 1, 0), [(0, 0), (0, 1.0), (.8, 1.0), (.8, 0)], W), blk(-4.6, 4.6, -w - .7, -w + .1, -1.2, 2.4, W, .15, .3), blk(-4.0, 4.0, -w - .74, -w - .3, -.6, 1.8, DARK, 0))
    # fins, gas system, slim barrel with fine rings, cone
    a.add(rings(9.0, 44.0, 2.7, 5.0, 1.8, .5, W, 30, 4.8), turn([(7.2, 0), (7.2, 4.4), (9.2, 4.4), (9.2, 0)], W), slab([(9, -6.4), (24, -6.4), (26, -5.0), (26, -1.5), (9, -1.5)], -3.0, 3.0, W, .25, r=.6), nut((19.5, 3.0, -3.8), (0, 1, 0), 2.0, W), turn([(22, 0), (22, 1.5), (43, 1.5), (43, 0)], W, z=-4.6))
    a.add(turn([(43.8, 0), (43.8, 3.3), (49.4, 3.3), (50.6, 2.4), (50.6, 0)], W), join([blk(44.6, 49.0, 3.2, 3.5, -.25, .25, W, .06).rot("x", 20 * i) for i in range(18)]), turn([(43.2, 0), (43.2, 1.7), (48.4, 1.7), (49.0, 1.3), (51.4, 1.2), (51.4, 0)], W, z=-4.6), slab([(44, -2), (49, -2), (48, -5), (44.6, -5)], -1.3, 1.3, W, .2))
    a.add(rings(50.4, 71.4, 1.2, 1.62, .95, .45, W, 14), turn([(71.2, 0), (71.2, 1.7), (74.4, 1.9), (74.4, 0)], W), knob((72, 0, 0), (1, 0, 0), 3.7, 1.8, W, 18))
    if cone:
        a.add(turn([(74.2, 0), (74.2, 1.15), (76, 1.1), (80, 2.45), (80, 2.2), (76.2, .75), (75, .5), (75, 0)], W))
    a.add(turn([(-.35, 1.5), (-.35, 1.85), (.35, 1.85), (.35, 1.5), (-.35, 1.5)], W, 22).move(42, 0, 6.8), blk(41, 43, -1.0, 1.0, 4.2, 5.4, W, .15), blk(41.8, 42.2, -.12, .12, 5.2, 7.6, W, .03))
    a.add(stud((-6, 0, -5.2), (0, 0, -1), [(0, 0), (0, 2.0), (1.6, 2.0), (1.6, 0)], W), rod((-.0, -4.4, -7.4), (0, 4.4, -7.4), 1.15, STEEL), slab([(-3.6, -5.2), (3.6, -5.2), (2.4, -8.8), (-2.4, -8.8)], -2.4, 2.4, W, .25, r=.6), tangent(-24, -15.5, 4.3, 2.2, W))
    if optic:
        a.add(prism(-26.5, 4.0, 2.0, W, drum=2.5), blk(-29, -24, w - .2, w + 1.2, .2, 2.4, W, .2))
    # hanging grips
    a.add(slab([(-3.4, -5.4), (3.4, -5.4), (3.4, 3.2), (-3.4, 3.2)], -34.4, -32.9, W, .2, axis="x", r=.6), stud((-34.4, 0, -.6), (-1, 0, 0), [(0, 0), (0, 1.9), (1.4, 1.7), (1.4, 0)], W), blk(-36.4, -34.2, -1.8, 1.8, -5.4, -3.0, W, .2, .4))
    for s in (1, -1):
        y = s * 5.4
        a.add(slab([(s * 1.2, -2.9), (s * 5.8, -2.6), (s * 6.4, -3.6), (s * 6.2, -5.2), (s * 1.2, -5.0)], -36.0, -34.6, W, .2, axis="x", r=.5), stud((-36.4, y, -4.0), (1, 0, 0), [(0, 0), (0, 1.35), (2.2, 1.35), (2.2, 0)], W), rod((-35.3, y, -4.4), (-35.6, y + s * .5, -8.6), .75, W), swell([(-35.6, y + s * .5, -8.4), (-35.3, y + s * .7, -12.6), (-34.9, y + s * .8, -17.6)], [2.8, 3.2, 3.0], [3.4, 3.9, 3.7], wood, (1, 0, 0), 2.6, 16, .3), stud((-34.9, y + s * .8, -17.7), (.05, 0, -1), [(0, 0), (0, 1.3), (.5, 1.2), (.5, 0)], W))
    a.add(slab([(-34.6, -4.8), (-35.8, -5.6), (-35.6, -8.4), (-34.8, -8.2)], -1.6, 1.6, STEEL, .1, r=.3))
    if rounds:
        a.add(strip_(rounds, "7.7jap").move(-2.9, w + 1.6, -.1), to="strip")
    a.mark(trunnion=(0, 0, -7.4), grip_r=(-35.3, -6.1, -13), grip_l=(-35.3, 6.1, -13), trigger=(-35.5, 0, -7), feed_l=(0, w + 3, .3), feed_r=(0, -w - .7, .6), muzzle=(80 if cone else 74.4, 0, 0), eject=(0, -w - 1, .6), lug=(-6, 0, -6.8), sight=(-26, 4, 9), carry=(-20, 0, 4.4), under=(28, 0, -6.2), top=(28, 0, 5), butt=(-34.4, 0, -1))
    a.o.update(cal="7.7jap", pitch=1.55, feed="left", eats="strip", tw=2.4, width=w)


def schwarzlose(a, body="blued #2c2f31 wear=.55 rough=.42", paint_=None, wood=WOOD, cone=True):
    """Schwarzlose M.7/12, 8 mm, 94.5 cm (107 with the cone), 20 kg; wooden handles lie across"""
    W, w = body, 4.0
    J = paint_ or W
    a.kg = 20
    side = [(1.2, 5.0), (-19, 5.3), (-29.5, 4.7), (-33, 3.2), (-35.4, .6), (-36.2, -.7), (-48.6, -.9), (-48.6, -6.4), (-25, -6.6), (-23.6, -7.6), (-22.6, -11.6), (-2.0, -11.2), (-2.0, -5.6), (1.2, -5.4)]
    a.add(slab(side, -w, w, W, .2, r=.6), slab([(-11.4, 3.0), (-25, 3.0), (-27.4, 1.8), (-27.4, -.6), (-11.4, -.6)], -w - .5, w + .5, W, .2, r=.8), blk(-47.8, -27.5, -w - .25, w + .25, -3.6, -2.6, W, .1), blk(-22, -2.4, -w - .35, w + .35, -10.6, -7.8, W, .15, .3))
    for s in (1, -1):
        a.add(rivs([(-3.4, s * w, z) for z in (-4, 0, 3.6)], (0, s, 0), .8, W), rivs(row((-21, s * (w + .35), -9.2), (-3.4, s * (w + .35), -9.2), 5), (0, s, 0), .7, W), screw((-30, s * w, 1.4), (0, s, 0), 1.6, W), screw((-46, s * w, -5.2), (0, s, 0), 1.0, W), blk(-47, -38.6, s * (w - .1), s * (w + .3), -5.6, -4.4, STEEL, .1))
    a.add(*[mouth(-18.4, -7.6, -4.4, -1.0, w + .1, s, W, 1.6) for s in (1, -1)])
    a.add(turn([(1.0, 0), (1.0, 5.25), (3.6, 5.25), (3.6, 0)], J), jacket(3.2, 38.4, 5.15, J), turn([(38, 0), (38, 5.3), (40.6, 5.3), (41.0, 4.8), (41.0, 0)], J), blade(37.4, 5.0, 2.6, W, 0), stud((4.8, 0, 4.9), (0, 0, 1), [(0, 0), (0, 1.5), (.6, 1.5), (.6, 1.0), (1.2, .9), (1.2, 0)], W))
    a.add(stud((36.4, 0, -4.8), (0, 0, -1), [(0, 0), (0, 1.0), (1.6, 1.0), (1.6, .7), (2.8, .7), (2.8, 0)], W), rod((36.4, 0, -6.6), (32.6, 0, -6.6), .5, W), turn([(40.9, 0), (40.9, 2.0), (42.0, 2.0), (42.0, 1.5), (43.8, 1.5), (43.8, 0)], W, z=-2.3), nut((41.8, 0, -2.3), (1, 0, 0), 2.8, W, .8, False, 6, 0))
    if cone:
        a.add(turn([(43.6, 0), (43.6, 1.35), (51.6, 2.3), (51.6, 2.05), (45, .8), (44.6, 0)], W, z=-2.3))
    else:
        a.add(barrel([(43.6, 1.0), (48, 1.0)], mat=W).move(0, 0, -2.3))
    a.add(crank(-24, -1.4, -w - .4, 9, -2.4, W, 3.4), tangent(-20, -8, 5.2, 2.6, W), knob((-24.6, w * .5, 6.4), (0, 1, 0), 3.8, 1.2, W, 28, .4), knob((-24.6, -w * .1, 6.4), (0, -1, 0), 2.4, .8, W, 18, .4), blk(-27, -22, -1.4, 1.8, 4.8, 6.8, W, .25, .6))
    a.add(slab([(-46.5, -5.6), (-49.4, -5.8), (-52.2, -10.2), (-51.4, -12.2), (-49.6, -12.2), (-47.8, -9.0), (-45.6, -7.2)], 2.6, 3.6, W, .2, r=.6), slab([(-46.5, -5.6), (-49.4, -5.8), (-52.2, -10.2), (-51.4, -12.2), (-49.6, -12.2), (-47.8, -9.0), (-45.6, -7.2)], -3.6, -2.6, W, .2, r=.6), rod((-50.9, -12.2, -11.2), (-50.9, 12.2, -11.2), .55, W), blk(-50.6, -48.5, -1.8, 1.8, -5.4, -1.8, W, .25, .5), stud((-50.6, 0, -3.6), (-1, 0, 0), [(0, 0), (0, 1.1), (1.0, 1.1), (1.0, 0)], STEEL))
    a.add(*[turn([(3.7, 0), (3.7, 1.2), (5, 1.45), (8, 1.65), (11, 1.4), (12, 1.2), (12, 0)], wood, axis="x").xf(rot("z", 90 * s)).move(-50.9, 0, -11.2) for s in (1, -1)], *[stud((-50.9, s * 12, -11.2), (0, s, 0), [(0, 0), (0, 1.3), (.5, 1.2), (.7, 0)], W) for s in (1, -1)])
    a.add(slab([(-2.6, -10.8), (-2.4, -5.0), (2.6, -5.0), (2.4, -8.8), (1.2, -10.2), (-1.0, -10.6)], -2.2, 2.2, W, .2, r=.6), rod((0, -3.6, -8.4), (0, 3.6, -8.4), 1.1, STEEL), *[slab([(-31.4, -6.4), (-25.8, -6.4), (-27.2, -8.6), (-28.6, -9.4), (-30, -8.6)], s * 1.3, s * 2.1, W, .12, r=.4) for s in (1, -1)], rod((-28.6, -2.6, -8.2), (-28.6, 2.6, -8.2), .55, STEEL))
    a.mark(trunnion=(0, 0, -8.4), grip_r=(-50.9, -8.0, -11.2), grip_l=(-50.9, 8.0, -11.2), trigger=(-51, 0, -3.6), feed_r=(-13, -w - 1.4, -2.7), feed_l=(-13, w + 1.2, -2.7), muzzle=(51.6 if cone else 48, 0, -2.3), eject=(-30, 5, 1), lug=(-28.6, 0, -8.2), hose=(36.4, 0, -7.6), sight=(-24, 0, 8), carry=(-10, 0, 5.2), under=(20, 0, -5.3), top=(20, 0, 5.3), butt=(-48.6, 0, -3), across=(1, 0, 0))
    a.o.update(cal="8mann", pitch=2.4, feed="right", eats="cloth", tw=2.2, width=w)


def colt95(a, body="blued #2a2d30 wear=.5", brass=BRASS, wood=WOOD):
    """Colt-Browning 1895 with its swinging lever, 104 cm, 16 kg"""
    W, w = body, 2.9
    a.kg = 16
    a.add(slab([(-37, -5.8), (-1, -5.8), (-1, 3.8), (-35.5, 3.8), (-37, 2.4)], -w, w, W, .15, r=.4), blk(-36, -2, -w - .25, w + .25, -.4, .5, W, .1), blk(-33, -4, -2.4, 2.4, 3.7, 4.5, W, .12, .3))
    for s in (1, -1):
        a.add(rivs([(x, s * w, z) for x in (-35, -25, -14, -3.4) for z in (-4.8, 2.8)], (0, s, 0), .7, W), screw((-30, s * w, -2.6), (0, s, 0), 1.3, W), slab([(-22, -5.4), (-8.6, -5.4), (-8.6, -.9), (-22, -.9)], s * (w - .1), s * (w + .5), brass, .12, r=.5))
    a.add(*[mouth(-20.6, -10.0, -4.8, -1.4, w + .4, s, brass, 1.6) for s in (1, -1)])
    a.add(turn([(-1.2, 0), (-1.2, 2.5), (2.0, 2.5), (2.4, 2.0), (6, 1.85), (59, 1.55), (62, 1.55), (62, 1.15), (64, 1.1), (64, .4), (56, .4), (56, 0)], W), blade(59.5, 1.5, 2.6, W, 0), tangent(-24, -13, 4.4, 2.2, W))
    # gas port, lever and link below the barrel
    a.add(slab([(44, -1), (49.6, -1), (49.0, -3.4), (47.4, -4.2), (45.6, -3.6)], -1.1, 1.1, W, .15, r=.4), slab([(4.6, -5.2), (7.4, -5.6), (8.2, -4.4), (30, -3.4), (44, -3.0), (46.4, -3.6), (46.6, -5.0), (44.6, -5.0), (30, -4.9), (9.6, -6.9), (6.4, -8.0), (4.4, -7.2)], -.7, .7, STEEL, .15, r=.4), stud((46, 0, -4.8), (0, 0, 1), [(0, 0), (0, 1.0), (1.6, 1.0), (1.6, 0)], STEEL), rod((6.2, -1.7, -6.4), (6.2, 1.7, -6.4), .7, W), *[slab([(-1.4, -5.6), (-1.4, -2.2), (3, -2.2), (7.4, -5.4), (7.6, -7.0), (6.2, -7.8), (4.6, -7.0)], s * .95, s * 1.55, W, .1, r=.5) for s in (1, -1)], rod((7.6, 0, -6.0), (-1.5, 0, -4.8), .55, STEEL))
    a.add(slab([(-3.0, -5.6), (3.0, -5.6), (3.0, 3.6), (-3.0, 3.6)], -38.2, -36.9, W, .15, axis="x", r=.5), guard(-29.6, -35.0, -5.7, 3.4, W, 1.4), trigger(-32.4, -5.7, 2.5), pistol(-37.0, -5.6, 10.2, 3.0, 4.4, 14, wood, W), slab([(-1.6, -5.6), (1.6, -5.6), (1.8, -8.4), (-1.8, -8.4)], -2.0, 2.0, W, .2, r=.4).move(-4, 0, 0), rod((-4, -3.2, -7.4), (-4, 3.2, -7.4), .9, STEEL), *[slab([(-26.2, -5.8), (-21.8, -5.8), (-22.8, -7.6), (-24, -8.2), (-25.2, -7.6)], s * 1.0, s * 1.8, W, .12, r=.4) for s in (1, -1)], rod((-24, -2.2, -7.2), (-24, 2.2, -7.2), .5, STEEL))
    a.mark(trunnion=(-4, 0, -7.4), grip_r=(-38.2, 0, -10.4), grip_l=(-24, 2.8, -9), trigger=(-32, 0, -7.4), feed_l=(-15.3, w + 2, -3.2), feed_r=(-15.3, -w - 2, -3.2), muzzle=(64, 0, 0), eject=(-24, -w, 1), lug=(-24, 0, -7.2), sight=(-24, 0, 7), carry=(-15, 0, 4.4), under=(20, 0, -5), top=(20, 0, 1.8), butt=(-38, 0, -1))
    a.o.update(cal="3006", pitch=2.35, feed="left", eats="cloth", tw=2.0, width=w)


def zb53(a, body="gunmetal #35332f wear=.65", grip="rubber #1c1a18"):
    """ZB-53 (vz. 37, Besa) 7.92 mm, 110 cm, 19 kg; finned barrel over a slotted trough"""
    W, w = body, 3.3
    a.kg = 19
    a.add(slab([(-35, -7.6), (4, -7.6), (4, 1.6), (0, 3.4), (-33, 3.4), (-35, 1.6)], -w, w, W, .15, r=.5), swept([(-3.0, 0), (3.0, 0), (3.0, .6), (2.3, 1.6), (-2.3, 1.6), (-3.0, .6)], -26, -3.6, W, .12, .5).move(0, 0, 3.3), blk(-34, 3.6, -w - .5, w + .5, -3.4, -2.2, W, .12), blk(-34, 3.6, -w - .4, w + .4, -6.6, -5.8, W, .1))
    for s in (1, -1):
        a.add(mouth(-13, -3, -.8, 2.8, w, s, W, 1.5), rivs(row((-33, s * w, -4.7), (2, s * w, -4.7), 9), (0, s, 0), .6, W), screw((-22, s * w, .6), (0, s, 0), 1.2, W))
    a.add(rings(5.0, 60.5, 1.7, 2.6, 1.7, .75, W, 20), turn([(3.4, 0), (3.4, 3.0), (5.4, 3.0), (5.4, 0)], W), turn([(60.2, 0), (60.2, 2.0), (63.2, 2.0), (63.2, 1.4), (65.5, 1.2), (70, 2.0), (70, 1.75), (65.8, .8), (64, 0)], W), blade(61.6, 1.9, 3.0, W, 2.6))
    t = holed(3.6, 44, 4.2, .25, 14, 7, (.72, .3), 6, W, True, (1.0, 1.0), 12)
    c = t.centers()
    a.add(t.keep(c[:, 2] < -.6).scale((1, .86, 1.15)), *[strap([(3.6, s * 3.62, -.6), (44, s * 3.62, -.6)], .6, .5, W, (0, s, 0)) for s in (1, -1)], turn([(3, 0), (3, 1.5), (46, 1.5), (47, 1.1), (49, 1.1), (49, 0)], W, z=-5.4), slab([(44, -1), (47, -1), (46.4, -5), (44.6, -5)], -1.0, 1.0, W, .15))
    a.add(tangent(-31, -22, 4.7, 2.4, W), blk(-1, 2, -1.2, 1.2, 3.3, 5.0, W, .2), rod((.5, 0, 5.0), (8.5, 0, 5.6), .6, STEEL), stud((8.5, 0, 5.6), (1, 0, .07), [(0, 0), (0, .95), (4.5, .95), (4.5, 0)], "ebony"), pistol(-32.0, -7.4, 7.5, 2.8, 3.8, 16, "ebony", W), guard(-25.8, -30.4, -7.5, 3.0, W, 1.4), trigger(-28.4, -7.5, 2.3))
    a.add(slab([(-3.2, -7.4), (3.2, -7.4), (3.2, 3.2), (-3.2, 3.2)], -36.4, -34.9, W, .2, axis="x", r=.5), *[blk(-41.0, -36.0, s * 4.4, s * 5.6, z - .5, z + .5, W, .15, .2) for s in (1, -1) for z in (2.6, -8.2)], blk(-37.0, -36, -5.4, 5.4, 2.0, 3.2, W, .15), blk(-37.0, -36, -5.4, 5.4, -8.8, -7.6, W, .15), *[(rings(-7.6, 2.0, 1.25, 1.75, 1.2, .8, grip, 18)).xf(rot("y", -90)).move(-40.4, s * 5.0, 0) for s in (1, -1)], stud((-36.4, 0, .6), (-1, 0, 0), [(0, 0), (0, 1.5), (1.6, 1.5), (1.6, .9), (2.4, .9), (2.4, 0)], W))
    a.add(slab([(-3, -7.4), (3, -7.4), (2.2, -10.4), (-2.2, -10.4)], -2.2, 2.2, W, .2, r=.5), rod((0, -3.4, -9.2), (0, 3.4, -9.2), 1.0, STEEL), *[slab([(-24.4, -7.4), (-19.6, -7.4), (-20.8, -9.4), (-22, -10.0), (-23.2, -9.4)], s * 1.0, s * 1.8, W, .12, r=.4) for s in (1, -1)], rod((-22, -2.2, -9.0), (-22, 2.2, -9.0), .5, STEEL))
    a.mark(trunnion=(0, 0, -9.2), grip_r=(-40.4, -5.0, -2.8), grip_l=(-40.4, 5.0, -2.8), trigger=(-38, 0, .6), feed_r=(-8, -w - 1.4, 1), feed_l=(-8, w + 1.4, 1), muzzle=(70, 0, 0), eject=(-14, 0, -7.6), lug=(-22, 0, -9.0), sight=(-31, 0, 7), carry=(-15, 0, 4.9), under=(24, 0, -7), top=(24, 0, 2.6), butt=(-36.4, 0, -2))
    a.o.update(cal="7.92", pitch=2.2, feed="right", eats="metal", tw=2.2, width=w)


def dshk(a, body="blued #1f2123 wear=.5 rough=.42", finned=True, pads=False, ring_sight=False, pad="canvas #4d5234"):
    """DShK 1938, 12.7 mm, 162.5 cm, 34 kg. finned: 1938 pattern with round feed drum, else DShKM; pads: shoulder rests; ring_sight: anti-aircraft sight"""
    W, w = body, 3.9
    a.kg = 34
    a.add(slab([(-46, -7.8), (8, -7.8), (9.5, -6), (9.5, 2.0), (7, 3.6), (-44, 3.6), (-46, 2)], -w, w, W, .2, r=.6), blk(-45, 6, -w - .5, w + .5, -4.0, -2.6, W, .15), *[rivs(row((-43, s * w, -6.4), (4, s * w, -6.4), 10), (0, s, 0), .8, W) for s in (1, -1)])
    if finned:
        a.add(turn([(-14.5, 0), (-14.5, 5.4), (-13.8, 6.1), (1.4, 6.1), (2.2, 5.4), (2.2, 0)], W, z=2.6), *[turn([(x, 6.0), (x, 6.4), (x + .8, 6.4), (x + .8, 6.0)], W, z=2.6) for x in (-13, -.6)], blk(-13, 1, -1.4, 1.4, 8.4, 9.4, W, .2, .4))
        a.add(rings(12, 62, 2.3, 3.0, 1.75, .8, W, 20))
    else:
        a.add(swept([(-4.2, 0), (4.2, 0), (4.2, 2.2), (2.8, 4.4), (-2.8, 4.4), (-4.2, 2.2)], -16, 4, W, .2, .8).move(0, 0, 3.4))
    a.add(*[mouth(-13.6, 1.0, -.2, 4.4, w + (.2 if not finned else 1.9), s, W, 2.4, rail=.6) for s in (1, -1)])
    a.add(turn([(9.2, 0), (9.2, 3.4), (12.2, 3.4), (12.6, 2.3), (62, 2.2), (98, 1.85), (98, 0)], W), turn([(97.5, 0), (97.5, 2.3), (99, 2.4), (100.4, 3.5), (101.4, 3.7), (102, 3.3), (102.2, 2.6), (103.6, 2.6), (104, 3.4), (105, 3.4), (105.6, 2.4), (105.6, .75), (101, .75), (101, 0)], W))
    a.add(turn([(8, 0), (8, 1.5), (66, 1.5), (68, 1.9), (74, 1.9), (75, 1.2), (78, 1.2), (78, 0)], W, z=-5.0), slab([(68, -1.4), (74, -1.4), (73, -5), (69, -5)], -1.3, 1.3, W, .2), slab([(38, -1.6), (40.4, -1.6), (40, -4.6), (38.4, -4.6)], -1.0, 1.0, W, .15), turn([(88, 0), (88, 2.4), (92, 2.4), (92, 0)], W), slab([(88.6, 2), (91.4, 2), (90.8, 8.6), (89.4, 8.6)], -.6, .6, W, .12, r=.3), turn([(-1.4, 1.0), (-1.4, 1.35), (1.4, 1.35), (1.4, 1.0), (-1.4, 1.0)], W).move(90.1, 0, 9.6), blk(89.9, 90.3, -.12, .12, 8.4, 10.0, W, .03))
    a.add(blk(-31, -25, -1.8, 1.8, 3.4, 5.4, W, .2, .5), slab([(-1.6, 0), (1.6, 0), (1.6, 13), (-1.6, 13)], -.25, .25, W, .08, [[(-.8, 1.6), (.8, 1.6), (.8, 12), (-.8, 12)]], "x", r=.2).move(-28, 0, 5), blk(-28.6, -27.4, -1.9, 1.9, 9.6, 10.9, W, .12), knob((-28, 1.9, 10.2), (0, 1, 0), 1.6, .8, W, 14))
    # rear: frame, spades, trigger
    a.add(slab([(-3.8, -7.6), (3.8, -7.6), (3.8, 3.4), (-3.8, 3.4)], -47.8, -45.9, W, .2, axis="x", r=.6), stud((-47.8, 0, -2), (-1, 0, 0), [(0, 0), (0, 2.1), (2.6, 2.1), (3.0, 1.6), (3.0, 0)], W), blk(-49, -47.6, -7, 7, 2.6, 4.0, W, .2, .3), blk(-49, -47.6, -7, 7, -8.6, -7.2, W, .2, .3), spades(-53.6, 6.6, -7.4, 2.8, 3.3, "ebony #241712", W, 0, -48.6), blk(-52, -48.8, -1.6, 1.6, .4, 1.8, W, .2, .3), slab([(-1.9, .2), (1.9, .2), (1.9, 2.2), (-1.9, 2.2)], -52.4, -51.8, STEEL, .1, axis="x", r=.4))
    if pads:
        a.add(*[pipe([(-49, s * 6.4, 3.4), (-58, s * 9, 4.4), (-68, s * 11, 5.5), (-73, s * 11.5, 3.5)], .85, W, 10) for s in (1, -1)], *[swell([(-74, s * 11.5, 9.5), (-77.5, s * 11.5, 5), (-78.5, s * 11.5, 0), (-76.5, s * 11.5, -5.5)], [6.5, 7.5, 7.5, 6], [3.6, 4.4, 4.4, 3.6], pad, (1, 0, 0), 2.2, 18, .8) for s in (1, -1)])
    if ring_sight:
        t = np.linspace(0, 2 * np.pi, 33)[:-1]
        c = V(10, 6.4, 17)
        a.add(rod((10, 5, 3), (10, 6.4, 9), .8, W), slab([(-1.2, 0), (1.2, 0), (1.2, 2), (-1.2, 2)], 9, 11, W, .2, axis="x").move(0, 5, 2), *[tube(np.stack([0 * t, r * np.cos(t), r * np.sin(t)], 1) + c, q, 6, W, closed=True) for r, q in ((8.5, .5), (4.4, .32), (1.4, .28))], rod(c - (0, 8.5, 0), c + (0, 8.5, 0), .26, W), rod(c - (0, 0, 8.5), c + (0, 0, 8.5), .26, W), rod((-26, 6.4, 5), (-26, 6.4, 17), .5, W), turn([(-.3, .8), (-.3, 1.2), (.3, 1.2), (.3, .8), (-.3, .8)], W).move(-26, 6.4, 18), blk(-27.5, -24.5, 3.4, 7, 3.4, 5, W, .2))
    a.add(slab([(-4, -7.6), (4, -7.6), (3, -11), (-3, -11)], -2.8, 2.8, W, .25, r=.6), rod((0, -4.4, -9.6), (0, 4.4, -9.6), 1.4, STEEL), *[slab([(-31, -7.6), (-25, -7.6), (-26.4, -10), (-28, -11), (-29.6, -10)], s * 1.2, s * 2.2, W, .15, r=.5) for s in (1, -1)], rod((-28, -2.7, -9.8), (-28, 2.7, -9.8), .6, STEEL))
    a.mark(trunnion=(0, 0, -9.6), grip_r=(-53.6, -6.6, -2.4), grip_l=(-53.6, 6.6, -2.4), trigger=(-52, 0, 1.2), feed_l=(-6.3, w + 4.2, 2), feed_r=(-6.3, -w - 4.2, 2), muzzle=(105.6, 0, 0), eject=(-20, 0, -8), lug=(-28, 0, -9.8), sight=(-28, 0, 12), carry=(36, 0, 2.6), under=(30, 0, -6.6), top=(30, 0, 3), butt=(-47.8, 0, -2))
    a.o.update(cal="12.7", pitch=3.0, feed="left", eats="link", tw=2.8, width=w)


def alfa44(a, body="gunmetal #35373a wear=.55", fin="alu #8d9092 rough=.5 dirt=.5", wood="ebony"):
    """Alfa 44, 7.92 mm, 145 cm, 13 kg; two aluminium radiators, round receiver, spade grips"""
    W, w = body, 3.6
    a.kg = 13
    a.add(turn([(-46, 0), (-46, 3.6), (-44.6, 4.0), (8, 4.0), (9, 3.5), (9, 0)], W, z=-1.4), slab([(-44, 0), (6, 0), (6, 3.0), (4.6, 4.0), (-42, 4.0), (-44, 2.6)], -2.9, 2.9, W, .2, r=.6), blk(-40, 4, -w - .55, w + .55, -3.2, -2.0, W, .15))
    a.add(*[mouth(-12, -2, .2, 3.6, w - .2, s, W, 1.6) for s in (1, -1)], blk(-18, 0, -1.6, 1.6, 3.9, 5.0, W, .15, .3), rings(10, 40, 2.4, 5.0, 2.3, .8, fin, 30, 4.6), rings(41, 62, 2.2, 4.2, 2.3, .8, fin, 28, 3.6), turn([(8.6, 0), (8.6, 3.0), (10.4, 3.0), (10.4, 0)], W), turn([(61.6, 0), (61.6, 2.0), (90, 1.4), (90, 1.75), (93, 1.75), (94.5, 1.3), (99, 2.3), (99, 2.05), (95, .8), (94, 0)], W), blade(91.6, 1.6, 3.4, W, 0), turn([(8, 0), (8, 1.35), (76, 1.35), (77, 1.8), (83, 1.8), (84, 1.2), (86, 1.2), (86, 0)], W, z=-5.2), slab([(77.6, -1.0), (82, -1.0), (81.4, -5), (78.2, -5)], -1.1, 1.1, W, .15), tangent(-34, -23, 4.0, 2.4, W))
    a.add(slab([(-3.6, -5.6), (3.6, -5.6), (3.6, 3.0), (-3.6, 3.0)], -47.6, -45.8, W, .2, axis="x", r=.9), blk(-48.8, -47.4, -6, 6, 2.0, 3.2, W, .2, .3), blk(-48.8, -47.4, -6, 6, -8.2, -7.0, W, .2, .3), blk(-48.6, -47.4, -1.2, 1.2, -8, -5, W, .2), spades(-52.4, 5.6, -7.2, 2.4, 3.1, wood, W, 0, -48.4), slab([(-1.8, -1.6), (1.8, -1.6), (1.8, .6), (-1.8, .6)], -51.2, -50.5, STEEL, .1, axis="x", r=.4), blk(-50.8, -47.5, -.7, .7, -1.0, 0, W, .15), stud((-24, -w - .3, -2.6), (0, -1, 0), [(0, 0), (0, .7), (.9, .7), (1.2, 1.0), (4.6, 1.05), (4.6, 0)], W))
    a.add(slab([(-3, -5), (3, -5), (2.2, -8.8), (-2.2, -8.8)], -2.2, 2.2, W, .2, r=.5), rod((0, -3.4, -7.4), (0, 3.4, -7.4), 1.0, STEEL), *[slab([(-28.4, -5), (-23.6, -5), (-24.8, -7.6), (-26, -8.4), (-27.2, -7.6)], s * 1.0, s * 1.8, W, .12, r=.4) for s in (1, -1)], rod((-26, -2.2, -7.4), (-26, 2.2, -7.4), .5, STEEL))
    a.mark(trunnion=(0, 0, -7.4), grip_r=(-52.4, -5.6, -2.4), grip_l=(-52.4, 5.6, -2.4), trigger=(-51, 0, -.5), feed_l=(-7, w + 1.3, 1.9), feed_r=(-7, -w - 1.3, 1.9), muzzle=(99, 0, 0), eject=(-18, 0, -5.4), lug=(-26, 0, -7.4), sight=(-34, 0, 7), carry=(-20, 0, 4.6), under=(26, 0, -6.6), top=(26, 0, 5), butt=(-47.6, 0, -2))
    a.o.update(cal="7.92", pitch=2.2, feed="left", eats="metal", tw=2.2, width=w)


# ================================================================ light machine guns and anti-tank rifles (x = 0: trigger hand)
def carved(rows, mat=WOOD, n=0, seg=24, y=0.0):
    """wooden stock or fore-end from cross-sections [(x, half width, bottom z, top z, boxiness), ...], x rising; smooth in between"""
    R = np.array([tuple(r) + (2.6,) * (5 - len(r)) for r in rows], float)
    n = n or int(max(10, (R[-1, 0] - R[0, 0]) / 1.4))
    T = spline_table(R, n)
    for i, j in ((0, 1), (-1, -2)):                             # round the ends a little
        e = T[i].copy()
        e[1] -= .12
        e[2] += .12
        e[3] -= .12
        T = np.concatenate([[e], T]) if i == 0 else np.concatenate([T, [e]])
        T[i, 0] -= 0
        T[1 if i == 0 else -2, 0] += .15 * (1 if i == 0 else -1)
    p = body([tuple(t) for t in T], seg, mat)
    return p.move(0, y, 0) if y else p


def buttplate(x, z0, z1, w, mat=BLUED, t=.45, hook=0.0, curve=.8):
    """steel plate on the end of a butt at x"""
    z = np.linspace(z0, z1, 9)
    u = (z - z0) / (z1 - z0) * 2 - 1
    f = x - .1 + curve * u ** 2 * 0 + curve * (1 - u ** 2) * .5
    o = np.concatenate([np.c_[f, z], np.c_[f - t, z][::-1]])
    p = slab(o, -w, w, mat, .15)
    return p + join([screw((x - t + curve * .1, 0, z0 + (z1 - z0) * k), (-1, 0, 0), .9, mat, .1) for k in (.18, .85)])


def magazine(x, z0, h, d0=8.6, d1=7.4, w=2.5, mat=BLUED, lean=0.0, bend_=0.0, ribs=2, floor=True, down=False, lips=True):
    """box magazine standing on (or hanging from) the point (x, z0): h high, d0/d1 deep at mouth and end; lean: how far its end lies in front, bend_: how strongly it curves"""
    u = np.linspace(0, 1, 9)
    c = np.stack([x + lean * u + bend_ * (u * u - u), z0 + h * u * (-1 if down else 1)], 1)
    T = np.gradient(c, axis=0)
    N = np.stack([T[:, 1], -T[:, 0]], 1) / np.linalg.norm(T, axis=1, keepdims=True) * (-1 if down else 1)
    D = np.interp(u, (0, 1), (d0, d1))[:, None] / 2
    o = np.concatenate([c + N * D, (c - N * D)[::-1]])
    out = [slab(o, -w / 2, w / 2, mat, .22)]
    k = slice(1, 8)
    for i in range(ribs):                                       # pressed ribs
        a, b = -.62 + 1.24 * i / ribs + .12, -.62 + 1.24 * (i + 1) / ribs - .12
        q = np.concatenate([(c + N * D * b)[k], (c + N * D * a)[k][::-1]])
        out.append(slab(q, -w / 2 - .10, w / 2 + .10, mat, .1))
    if floor:
        e, t, n = c[-1], T[-1] / np.linalg.norm(T[-1]), N[-1]
        dd = d1 / 2 + .25
        out.append(slab([e + n * dd - t * .35, e + n * dd + t * .3, e - n * dd + t * .3, e - n * dd - t * .35], -w / 2 - .2, w / 2 + .2, mat, .1, r=.15))
    if lips:
        out.append(slab([(x - d0 / 2 - .35, z0 - .2), (x + d0 / 2 + .35, z0 - .2), (x + d0 / 2 + .35, z0 + (-1.1 if down else 1.1)), (x - d0 / 2 - .35, z0 + (-1.1 if down else 1.1))], -w / 2 - .4, w / 2 + .4, mat, .15, r=.3))
    return join(out)


def handle_(p, q, d=3.2, mat=WOOD, metal=BLUED):
    """turned wooden carrying handle between two points, steel caps"""
    p, q = V(*p), V(*q)
    u = (q - p) / np.linalg.norm(q - p)
    L = np.linalg.norm(q - p)
    return join([stud(p, u, [(0, 0), (0, d * .38), (L * .2, d * .46), (L * .5, d * .5), (L * .8, d * .46), (L, d * .38), (L, 0)], mat, b=.12), stud(p - u * .5, u, [(0, 0), (0, d * .4), (.5, d * .4), (.5, 0)], metal), stud(q, u, [(0, 0), (0, d * .4), (.5, d * .4), (.5, 0)], metal), stud(q + u * .5, u, [(0, 0), (0, .5), (.35, .45), (.35, 0)], metal)])


def sling(P, w=3.2, mat="canvas #8a7c55 dirt=.5", metal=BRASS, up=(0, 1, 0), loops=True):
    """carrying sling hanging along points"""
    Q = path(P, 26)
    p = [strap(Q, w, .28, mat, up)]
    if loops:
        for a, b in ((Q[0], Q[1]), (Q[-1], Q[-2])):
            d = (b - a) / np.linalg.norm(b - a)
            f = np.stack([d, np.cross(up, d), np.cross(d, np.cross(up, d))], 1)
            c = np.array([(0, w * .62, 0), (0, -w * .62, 0), (-1.6, -w * .5, 0), (-1.6, w * .5, 0)])
            p.append(tube(path(c, 16, True) @ f.T + a, .2, 5, metal, closed=True))
    return join(p)


def _light(a, kg, muz, x, z, grip, fore, cal, bar_=None, butt=-34.0, sight=None, **o):
    """marks and data that every shoulder gun needs. x, z: joint of the bipod; grip: middle of the pistol grip; fore: where the left hand can hold it (x from, x to, underside)"""
    a.kg = kg
    a.mark(grip_r=grip, grip_l=(butt + 9, 0, -9) if "grip_l" not in o else o.pop("grip_l"), trigger=(0, 0, -4), muzzle=(muz, 0, 0), butt=(butt, 0, -4), carry=bar_ or (x * .5, 0, 4), under=(fore[0], 0, fore[2]), top=(x * .5, 0, 3), fore=fore, eject=(8, -3, -3), feed_l=(12, 0, 14), feed_r=(12, 0, 14))
    a.marks["bar"] = V(*(bar_ or (x * .45, 0, 6)))
    a.o.update(dict(grips="pistol", cal=cal, feed="top", eats="magazine", tw=1.5, width=2.2), **o)


def brno(a, kind="bren", body=None, front=None, wood=WOOD, fold=None, sling_=True, mag=True, handle=True, rear_grip=None):
    """the Brno family. kind "bren": Bren Mark I (.303, 115.6 cm, 10 kg, bright steel in front, curved magazine), "mk2": plain dark Bren Mark II, "zb26" / "zb30": finned barrel, straight magazine, long gas tube"""
    B = kind in ("bren", "mk2")
    W = body or ("gunmetal #2c2d2d wear=.55 rough=.45" if B else "blued #26282c wear=.6 rough=.42")
    F = front or ("steel #aaa9a4 wear=.3 dirt=.35 rough=.38" if kind == "bren" else W)
    w, end, bx = 2.2, 81.6 if B else 80.0, 57.5 if B else 50.0
    # receiver: long narrow body, raised round the magazine, rails for the sliding butt group
    a.add(slab([(-12, -3.4), (24.8, -3.4), (24.8, 1.4), (23, 2.4), (19, 2.5), (18.6, 3.1), (7.6, 3.1), (7.0, 2.2), (-6, 1.9), (-10.5, 1.5), (-12, .4)], -w, w, W, .15, r=.4), slab([(-13.5, -2.6), (13, -2.6), (13.5, -4.6), (10, -6.2), (5, -6.4), (-9, -6.4), (-14, -4.6)], -1.9, 1.9, W, .15, r=.6))
    a.add(*[blk(-11, 23, s * (w - .05), s * (w + .18), -2.9, -1.9, W, .06) for s in (1, -1)], *[screw((x, s * 1.9, -5.2), (0, s, 0), .9, W, .12) for s in (1, -1) for x in (-10, 9.5)], *[rivs([(x, s * w, z) for x, z in ((-9, -.6), (4, .9), (20.8, .6), (20.8, -1.2))], (0, s, 0), .6, W) for s in (1, -1)])
    a.add(blk(1.0, 18, -w - .06, -w + .1, -1.5, -.7, DARK, 0), rod((10.6, -w, -1.1), (10.6, -w - 3.4, -1.1), .5, W), stud((10.6, -w - 3.2, -1.1), (0, -1, 0), [(0, 0), (0, .75), (.5, .9), (1.6, .9), (2.0, .6), (2.0, 0)], W), blk(8.6, 12.4, -w - .5, -w, -1.9, -.3, W, .12, .3), slab([(-1.2, 1.4), (1.6, 1.4), (1.0, 2.9), (-.6, 2.9)], -1.0, 1.0, W, .1, r=.3))
    # barrel nut with its lever, carrying handle
    a.add(turn([(20.6, 0), (20.6, 2.35), (21.2, 2.7), (24.0, 2.7), (24.6, 2.3), (24.6, 0)], W), slab([(21.2, -.6), (23.8, -.6), (23.6, 3.6), (22.6, 5.0), (21.8, 4.6)], w, w + .8, W, .15, r=.5), rod((22.6, w + .4, 4.2), (22.6, w + 2.4, 4.6), .45, W))
    if B:
        a.add(turn([(24, 0), (24, 1.7), (31, 1.6), (34, 1.45), (55.4, 1.3), (55.4, 0)], W), turn([(55.2, 0), (55.2, 1.75), (60, 1.75), (60, 1.25), (73, 1.1), (73, 0)], F), turn([(72.6, 0), (72.6, 1.45), (74, 1.5), (end - .3, 2.35), (end, 2.35), (end, 2.05), (75, 1.0), (74, .45), (73, .45), (73, 0)], F))
        a.add(turn([(24.4, 0), (24.4, 1.35), (52, 1.35), (52, 0)], W, z=-3.6), turn([(51.6, 0), (51.6, 1.7), (59.6, 1.7), (60.6, 1.2), (60.6, 0)], F, z=-3.6), slab([(55.4, -4), (59.8, -4), (59.8, 0), (55.4, 0)], -1.0, 1.0, F, .15), turn([(58, 1.9), (58, 2.15), (59, 2.15), (59, 1.9), (58, 1.9)], W, z=-3.6), pipe([(52, 1.3, -3.6), (50.4, 2.0, -3.6), (49.6, 1.4, -3.6)], .22, W))
        a.add(blk(65.4, 68.2, -1.4, 1.4, -1.3, 1.5, W, .2, .5), slab([(65.8, .8), (67.8, .8), (67.4, 4.4), (66.2, 4.4)], 1.1, 1.6, W, .08, r=.3), slab([(66.1, 4.2), (67.5, 4.2), (67.3, 6.4), (66.3, 6.4)], 1.15, 1.42, W, .05), slab([(65.8, 3.8), (67.8, 3.8), (68.0, 6.2), (67.4, 6.8), (67.1, 5.0), (66.5, 5.0), (66.2, 6.8), (65.6, 6.2)], .75, 1.0, W, .05), slab([(65.8, 3.8), (67.8, 3.8), (68.0, 6.2), (67.4, 6.8), (67.1, 5.0), (66.5, 5.0), (66.2, 6.8), (65.6, 6.2)], 1.6, 1.85, W, .05))
    else:
        g1 = 70.0 if kind == "zb26" else 62.0
        a.add(rings(24.6, 53, 1.35, 1.95, .95, .42, W, 16, 1.7), turn([(52.8, 0), (52.8, 1.25), (70, 1.1), (70, 0)], W), holed(71, 78.4, 1.7, .25, 6, 3, (.55, .55), 2, W, band=(.8, .8), seg=8), turn([(70, 0), (70, 1.5), (72, 1.5), (72, 0)], W), turn([(78.2, 1.4), (78.2, 1.75), (end, 2.2), (end, 1.95), (78.6, .8), (78.2, .8), (78.2, 1.4)], W))
        a.add(turn([(24.4, 0), (24.4, 1.45), (38, 1.45), (38.4, 1.25), (g1 - 6, 1.25), (g1 - 6, 1.6), (g1, 1.6), (g1 + .8, 1.1), (g1 + .8, 0)], W, z=-3.4), slab([(g1 - 4.4, -3.6), (g1 - .4, -3.6), (g1 - .8, 1.6), (g1 - 4, 1.6)], -1.35, 1.35, W, .2, r=.5), turn([(41, 0), (41, 1.65), (44, 1.65), (44, 0)], W, z=-3.4), blade(g1 - 2.4, 1.5, 3.4, W, 3.8, (2.8, 1.8)))
    if handle:
        a.add(slab([(24.8, 1.2), (28.4, 1.2), (28.0, 4.2), (29.6, 6.4), (28.6, 7.4), (26.6, 5.6), (25.4, 4.6)], -2.9, -2.2, W, .15, r=.5), turn([(25.2, 1.5), (25.2, 2.1), (28.2, 2.1), (28.2, 1.5), (25.2, 1.5)], W), handle_((26.0, -3.0, 6.8), (37.5, -3.4, 9.0), 3.1, wood, W))
    # magazine and its catch
    if mag:
        a.add(magazine(13.2, 2.9, 18.5 if B else 14.5, 8.4, 7.4 if B else 8.0, 2.5, W, 6.6 if B else 1.0, 7.4 if B else 0, 2), to="magazine")
    a.add(slab([(6.8, 2.6), (8.8, 2.6), (8.2, 5.2), (6.6, 5.6), (6.0, 4.0)], -1.0, 1.0, W, .12, r=.4))
    # sight: drum on the left with an arm that carries the peep
    dx = -3.4
    a.add(stud((dx, w - .1, -.2), (0, 1, 0), [(0, 0), (0, 1.5), (.7, 1.5), (.7, 0)], W), knob((dx, w + .5, -.2), (0, 1, 0), 4.0 if B else 4.4, .9, W, 28), screw((dx, w + 1.4, -.2), (0, 1, 0), 1.0, W), slab([(dx - 1.0, 1.0), (dx + 1.0, 1.0), (dx - 3.6, 5.4), (dx - 5.0, 5.2)], w - .5, w + .1, W, .1, r=.4), slab([(w - 1.0, 4.6), (w + .6, 4.6), (w + .6, 6.6, .7), (w - 1.0, 6.6, .7)], dx - 4.9, dx - 4.4, W, .08, [[(w - .5 + .28 * math.cos(q), 5.7 + .28 * math.sin(q)) for q in np.arange(8) * np.pi / 4]], "x"))
    # trigger, guard, pistol grip, change lever
    a.add(guard(4.2, -3.2, -6.2, 3.7, W, 1.4), trigger(.6, -6.1, 2.6), pistol(-5.6, -5.4, 10.4 if B else 9.6, 3.1, 4.6, 14, wood, W, cap=False), stud((-3.6, 1.9, -4.6), (0, 1, 0), [(0, 0), (0, .9), (.6, .9), (.6, 0)], W), rod((-3.6, 2.4, -4.6), (-1.2, 2.6, -5.4), .32, W))
    # butt
    if B:
        a.add(carved([(-34, 1.75, -11.6, 1.0, 4), (-30, 1.8, -10.6, 1.1, 4), (-22, 1.8, -7.6, 1.2, 4), (-15, 1.8, -5.4, 1.2, 4), (-11.6, 1.75, -4.4, .9, 4)], wood), buttplate(-34, -12.0, 1.6, 1.95, W), slab([(-34.4, 1.1), (-24, 1.4), (-24, 1.85), (-34.4, 1.65)], -1.7, 1.7, W, .1, r=.2), stud((-28, 1.75, -3.6), (0, 1, 0), [(0, 0), (0, 1.6), (.16, 1.6), (.16, 0)], BRASS), stud((-28, -1.75, -3.6), (0, -1, 0), [(0, 0), (0, 1.0), (.16, 1.0), (.16, 0)], W), stud((-13.6, 0, .9), (0, 0, 1), [(0, 0), (0, 1.3), (.5, 1.2), (.5, 0)], W))
        if rear_grip if rear_grip is not None else kind == "bren":
            a.add(blk(-25.4, -21.4, -1.3, 1.3, -8.9, -7.6, W, .15, .4), handle_((-23.4, 0, -9.0), (-24.4, 0, -18.4), 3.0, wood, W))
    else:
        a.add(carved([(-36, 1.8, -12.4, -.4, 3.2), (-32, 1.95, -11.4, 1.0, 3), (-26, 2.0, -9.4, 1.6, 2.8), (-20, 1.95, -7.4, 1.0, 2.8), (-15, 1.9, -5.8, .4, 3), (-11.6, 1.85, -4.6, .5, 3.6)], wood), buttplate(-36, -12.6, -.2, 1.95, W, curve=1.6), slab([(-36, -.2), (-28, 1.2), (-28, 1.6), (-36.2, .4)], -1.5, 1.5, W, .1), pipe([(-26, 0, -9.2), (-26, 1.4, -11), (-28.6, 1.4, -11.4), (-28.6, 0, -10)], .28, W))
    bipod(a, bx, -4.4 if B else -4.2, 31.0 if B else 32.0, 17.0 if B else 15.0, .72 if B else .66, W, 4.0, "spade", 0, fold=fold, size=2.5, plate=1.5)
    if sling_:
        a.add(sling([(-22, 2.1, -6.4), (-8, 3.4, -13.5), (14, 3.8, -16.5), (36, 2.8, -11.0), (50, 1.6, -4.8)], 3.0), to="sling")
    _light(a, 10, end, bx, -4.4, (-7.2, 0, -10.4), (28, 48, -5.0), "303" if B else "7.92", (31.5, -3.2, 7.9) if handle else None, -34 if B else -36, trunnion=0)
    a.mark(trunnion=(bx, 0, -4.4 if B else -4.2))
    a.o.pop("trunnion")


def madsen(a, body="blued #2a2c2f wear=.6 rough=.42", wood=WOOD, fold=None, sling_=True, mag=True):
    """Madsen, 114.5 cm, 9 kg: flat receiver, long curved magazine beside the sights, slotted barrel jacket with a thick muzzle, rifle butt"""
    W = body
    a.add(slab([(-12.5, -2.4), (-11, -4.4), (17.4, -4.6), (19.4, -3.6), (19.4, 2.4), (17.6, 3.4), (-4, 3.4), (-9.5, 2.2), (-12.5, .8)], -2.1, 2.1, W, .18, r=.7), *[slab([(-8, -3.4), (15.5, -3.6), (17.2, -2.6), (17.2, 1.6), (15.8, 2.5), (-3.6, 2.5), (-8, 1.0)], s * 2.0, s * 2.3, W, .1, r=.8) for s in (1, -1)])
    a.add(*[screw((x, s * 2.3, z), (0, s, 0), 1.0, W, .15) for s in (1, -1) for x, z in ((-6.4, -2.2), (14.8, -2.4), (14.8, 1.2), (3, 1.4))], stud((-1.0, -2.2, -1.2), (0, -1, 0), [(0, 0), (0, 1.6), (.8, 1.6), (.8, 1.1), (1.4, 1.0), (1.4, 0)], W), slab([(-1.8, -.6), (-.2, -.6), (-1.2, -6.4), (-3.0, -8.6), (-4.2, -7.8), (-2.8, -5.6)], -3.6, -3.0, W, .15, r=.6), stud((-3.4, -3.4, -8.0), (0, -1, 0), [(0, 0), (0, .7), (2.6, .85), (2.6, 0)], W))
    a.add(blk(5.0, 15.6, .4, 3.0, 2.8, 4.6, W, .2, .4), slab([(4.0, 3.2), (6.0, 3.2), (5.4, 6.2), (4.2, 6.6)], .9, 2.5, W, .12, r=.4))
    if mag:
        a.add(magazine(10.6, 4.2, 25.5, 7.0, 6.2, 2.4, W, 10.5, 10.5, 1).move(0, 1.7, 0), to="magazine")
    a.add(turn([(19, 0), (19, 2.2), (22, 2.2), (22.4, 1.9), (24, 1.9), (24, 0)], W), holed(23.6, 60, 1.75, .22, 6, 9, (.72, .42), 5, W, band=(.8, .8), seg=12), turn([(23, 0), (23, 1.05), (64, .95), (64, 0)], W), turn([(59.6, 0), (59.6, 1.95), (62.4, 1.95), (62.6, 2.35), (76.4, 2.35), (76.4, 1.9), (70, 1.7), (70, .9), (66, .9), (66, 0)], W), turn([(66.6, 2.3), (66.6, 2.5), (67.6, 2.5), (67.6, 2.3), (66.6, 2.3)], W), blade(61, 1.8, 3.0, W, 0, (2.4, 1.4)))
    a.add(tangent(-1, 11, 3.4, 1.5, W).move(0, -1.2, 0))
    a.add(guard(1.6, -6.4, -4.3, 3.4, W, 1.5), trigger(-1.6, -4.2, 2.6), stud((-7.2, 2.1, -2.8), (0, 1, 0), [(0, 0), (0, .8), (.6, .8), (.6, 0)], W))
    a.add(carved([(-38, 1.9, -13.2, -.6, 2.8), (-33, 2.0, -12.0, .2, 2.6), (-26, 2.0, -9.8, .4, 2.5), (-20, 1.9, -7.4, -.2, 2.3), (-15.5, 1.8, -5.2, .2, 2.2), (-11, 1.95, -4.4, .8, 2.8)], wood), buttplate(-38, -13.4, -.4, 2.0, W, curve=1.4), slab([(-13.8, -4.7), (-6, -4.6), (-6, -4.0), (-13.8, -4.0)], -1.0, 1.0, W, .1), pipe([(-29, 0, -10.8), (-29, 1.4, -12.4), (-31.6, 1.4, -13), (-31.6, 0, -11.6)], .28, W))
    bipod(a, 55.5, -2.4, 33.0, 13.5, .6, W, 2.0, "spade", 2.3, fold=fold, size=2.4)
    if sling_:
        a.add(sling([(-30, 1.6, -12.8), (-14, 3.2, -16), (12, 3.6, -17.5), (38, 2.6, -11), (53, 1.8, -3.4)], 3.0, "leather #4a2f1c wear=.6"), to="sling")
    _light(a, 9, 76.4, 55.5, -2.4, (-13.6, 0, -3.2), (24, 46, -2.1), "7x57", None, -38, grips="wrist")
    a.mark(trunnion=(55.5, 0, -2.4), axis_r=(.75, 0, .66))


def mendoza(a, body="blued #2b2d31 wear=.6 rough=.42", wood="walnut #4a2f1e wear=.4", fold=None, sling_=True, mag=True):
    """Mendoza C-1934, 7 mm, 117 cm, 8.4 kg: tube receiver, straight magazine on top, gas tube below a slim barrel, slotted muzzle"""
    W = body
    a.add(turn([(-13, 0), (-13, 2.2), (-12.4, 2.45), (21, 2.45), (21.8, 2.1), (24, 2.1), (24, 0)], W), slab([(-13, -3.6), (22, -3.6), (22, .2), (-13, .2)], -2.0, 2.0, W, .15, r=.4), blk(3.4, 17.0, -1.7, 1.7, 1.4, 3.3, W, .2, .4), blk(-2, 14, -2.52, -2.2, -.6, .3, DARK, 0), rod((9.2, -2.3, -.2), (9.2, -5.4, -.2), .5, W), ball(.95, W, 12).move(9.2, -5.6, -.2))
    a.add(knob((-13, 0, 0), (-1, 0, 0), 4.0, 1.2, W, 24), *[screw((x, s * 2.0, -2.4), (0, s, 0), .9, W) for s in (1, -1) for x in (-10, 6, 19)], slab([(2.4, 3.0), (4.2, 3.0), (3.6, 5.6), (2.2, 6.0)], -.9, .9, W, .12, r=.4))
    if mag:
        a.add(magazine(10.2, 3.0, 16.5, 8.2, 7.8, 2.4, W, 1.0, 0, 2), to="magazine")
    a.add(turn([(23.6, 0), (23.6, 1.6), (30, 1.55), (48, 1.25), (66, 1.05), (66, 0)], W), turn([(20, 0), (20, 1.45), (50, 1.45), (51, 1.1), (53, 1.1), (53, 0)], W, z=-3.5), slab([(46.4, -3.6), (50, -3.6), (49.6, 1.4), (46.8, 1.4)], -1.3, 1.3, W, .2, r=.5), holed(66, 79, 1.5, .3, 6, 6, (.55, .6), 2, W, band=(.9, .9), seg=8), turn([(64.4, 0), (64.4, 1.7), (66.4, 1.7), (66.4, 0)], W), turn([(79, 1.2), (79, 1.6), (80, 1.6), (80, .55), (79, .5), (79, 1.2)], W), blade(62.6, .9, 3.4, W, 0, (2.6, 1.6)))
    a.add(carved([(21.6, 2.0, -5.6, -1.6, 2.8), (28, 2.2, -5.9, -1.4, 2.5), (38, 2.0, -5.4, -1.6, 2.5), (41, 1.7, -4.9, -1.9, 2.5)], wood), turn([(40.6, 0), (40.6, 1.85), (42.2, 1.85), (42.2, 0)], W, z=-3.4))
    a.add(tangent(-8, 2.5, 2.4, 2.0, W), guard(3.8, -3.6, -3.5, 3.5, W, 1.4), trigger(.2, -3.4, 2.5), pistol(-6.4, -3.4, 10.4, 3.0, 4.6, 14, wood, W, cap=False))
    a.add(carved([(-37, 1.9, -12.0, -.2, 3), (-31, 2.0, -11.0, .8, 2.8), (-24, 2.0, -9.0, 1.2, 2.7), (-17, 1.95, -6.6, 1.0, 2.7), (-12.4, 1.95, -4.6, 1.2, 3)], wood), buttplate(-37, -12.2, 0, 2.0, W, curve=1.4))
    bipod(a, 52, -4.6, 30.0, 14.0, .6, W, 3.0, "spade", 0, fold=fold, size=2.3)
    if sling_:
        a.add(sling([(-28, 1.8, -10.6), (-10, 3.4, -15), (14, 3.6, -16.4), (34, 2.6, -10), (44, 1.6, -5)], 2.8, "leather #6a4426 wear=.6"), to="sling")
    _light(a, 8, 80, 52, -4.6, (-7.8, 0, -8.4), (24, 40, -5.9), "7x57", None, -37)
    a.mark(trunnion=(52, 0, -4.6))


def muzzlebrake(x, kind="box", mat=BLUED, r=1.7, bore=.75):
    """kind box (PTRD: two chambers), cone (PTRS), round (Boys: rows of holes), flat (Boys Mark II)"""
    if kind == "box":
        o = [(0, -r), (1.6, -r), (2.6, -r * 1.5), (5.8, -r * 1.9), (6.4, -r * 1.2), (7.6, -r * 1.2), (8.6, -r * 1.7), (13, -r * 1.9), (13, r * 1.9), (8.6, r * 1.7), (7.6, r * 1.2), (6.4, r * 1.2), (5.8, r * 1.9), (2.6, r * 1.5), (1.6, r), (0, r)]
        p = slab(o, -2.1, 2.1, mat, .2, [[(3.2, -1.0), (5.2, -1.4), (5.2, 1.4), (3.2, 1.0)], [(9.2, -1.2), (12, -1.5), (12, 1.5), (9.2, 1.2)]], "z", r=.4)
        return (p + slab([(12.8, -3.0), (13.6, -3.0), (13.6, 3.0), (12.8, 3.0)], -2.1, 2.1, mat, .2, axis="z") + bar(13.4, 13.75, bore, DARK) + turn([(0, 0), (0, r + .25), (1.8, r + .25), (1.8, 0)], mat)).move(x, 0, 0)
    if kind == "cone":
        p = turn([(0, 0), (0, r + .1), (1, r + .4), (3, r + .4)] + [q for i in range(5) for q in ((3 + 2 * i, r + .45 + .18 * i), (3 + 2 * i, r + .95 + .22 * i), (4.1 + 2 * i, r + 1.0 + .22 * i), (4.1 + 2 * i, r + .5 + .18 * i))] + [(13.6, r + 1.4), (14.8, r + 1.4), (14.8, bore + .2), (13, bore), (10, bore), (10, 0)], mat, b=.05)
        return p.move(x, 0, 0)
    if kind == "round":
        return (holed(.8, 9.8, r + 1.1, .7, 10, 4, (.55, .55), 2, mat, band=(.6, .9), seg=10) + turn([(-.4, 0), (-.4, r + .3), (.6, r + .9), (1.4, r + .9), (1.4, 0)], mat) + turn([(9.8, r + .4), (9.8, r + 1.1), (10.6, r + .8), (10.6, bore + .15), (10.2, bore), (9, bore), (9, r + .4)], mat) + turn([(1, 0), (1, r - .2), (8.8, r - .2), (8.8, 0)], "gunmetal wear=.2")).move(x, 0, 0)
    return (blk(0, 8.5, -3.2, 3.2, -1.5, 1.5, mat, .25, .4) + join([blk(1.6 + 1.7 * i, 2.5 + 1.7 * i, s * 1.6, s * 3.26, -.8, .8, DARK, 0) for i in range(4) for s in (1, -1)]) + bar(8.2, 8.62, bore, DARK)).move(x, 0, 0)


def boys(a, paint_=None, body="gunmetal #2b2c2b wear=.55 rough=.45", brake="round", wood=WOOD, mag=True, sling_=False, stand=True, **k):
    """Boys .55 anti-tank rifle Mark I, 157.5 cm, 16 kg: rifle sliding in a cradle, one-legged stand with a T foot, magazine on top, padded butt with a grip for the left hand"""
    W = paint_ or body
    a.add(slab([(-17, -4.4), (33.5, -4.2), (36, -3.0), (36, -.4), (-17, -.4)], -2.35, 2.35, W, .18, r=.6), turn([(-14, 0), (-14, 2.0), (-13.4, 2.4), (10, 2.4), (10, 2.7), (23.4, 2.7), (23.4, 2.35), (35, 2.35), (35, 0)], W), *[rivs(row((-12, s * 2.35, -3.4), (31, s * 2.35, -3.3), 6), (0, s, 0), .8, W) for s in (1, -1)], blk(9.8, 24, -2.6, 2.6, 1.0, 3.3, W, .2, .5), blk(0, 9.6, -2.46, -2.2, -.6, 1.5, DARK, 0))
    a.add(turn([(-20.4, 0), (-20.4, 1.0), (-19.6, 1.3), (-16, 1.3), (-15.4, 1.55), (-13.6, 1.55), (-13.6, 0)], STEEL), rod((-11.4, -1.6, .3), (-11.4, -5.0, -.6), .7, STEEL), rod((-11.4, -4.8, -.5), (-11.2, -8.4, -3.2), .6, STEEL), ball(1.3, STEEL, 14).move(-11.2, -8.9, -3.6))
    if mag:
        a.add(magazine(16.8, 3.0, 13.6, 11.2, 10.4, 3.2, W, .8, 0, 2), to="magazine")
    a.add(turn([(34.6, 0), (34.6, 2.1), (40, 2.05), (46, 1.7), (80, 1.5), (112, 1.35), (112, 0)], W), muzzlebrake(112, brake, W, 1.45, .75), blk(101, 104, -1.5, 1.5, -1.3, 1.6, W, .2, .5), rod((102.5, .6, 1.0), (102.5, 3.2, 4.2), .55, W), slab([(101.6, 3.4), (103.4, 3.4), (103.2, 6.2), (101.8, 6.2)], 3.0, 3.4, W, .06), slab([(-6.4, 1.6), (-3.4, 1.6), (-3.8, 5.4), (-5.8, 5.4)], 2.4, 3.1, W, .12, r=.4), slab([(2.2, 4.8), (4.4, 4.8), (4.4, 7.6, .9), (2.2, 7.6, .9)], -5.2, -4.6, W, .08, [[(3.3 + .3 * math.cos(q), 6.4 + .3 * math.sin(q)) for q in np.arange(8) * np.pi / 4]], "x"))
    # butt: tube with a thick rubber pad, cheek rest, grip below
    a.add(rod((-17, 0, -2.4), (-28, 0, -3.4), 1.9, W), slab([(-30, -11.0), (-27.2, -10.4), (-27.0, 1.2), (-30, 1.6)], -2.6, 2.6, W, .3, r=.8), carved([(-35.4, 2.5, -11.0, 1.4, 3), (-34.4, 2.9, -11.6, 2.0, 3), (-31.4, 2.9, -11.5, 2.0, 3), (-30, 2.8, -11.2, 1.8, 3)], "leather #3d2a1c wear=.5 dirt=.4", 9), carved([(-26.6, 1.0, -.6, 2.2, 3), (-24, 1.3, -.9, 2.9, 3), (-15, 1.3, -.7, 2.7, 3), (-12.6, 1.0, -.2, 2.0, 3)], "leather #3d2a1c wear=.5 dirt=.4", 12, 16, y=1.6), rod((-21, 0, -3.4), (-21, 0, -6.4), 1.2, W), handle_((-21, 0, -6.2), (-21.6, 0, -15.4), 3.3, wood, W))
    a.add(guard(4.4, -3.0, -4.3, 3.7, W, 1.5), trigger(.4, -4.2, 2.6), pistol(-5.4, -4.0, 11.0, 3.2, 4.8, 12, wood, W, cap=False))
    x, z = 44.0, -3.4
    a.add(turn([(41.8, 0), (41.8, 2.3), (46.4, 2.3), (46.4, 0)], W), blk(42.2, 46, -1.6, 1.6, -4.2, -1.4, W, .2, .5))
    if stand:                                                   # one leg with a screw and a rocking T foot
        q = V(x + 3, 0, z - 25.0)
        a.add(rod((x, -2.2, z), (x, 2.2, z), .8, W), rod((x, 0, z), V(x, 0, z) * .35 + q * .65, 1.35, W), rod(V(x, 0, z) * .4 + q * .6, q + (0, 0, 1.6), .95, STEEL), knob(V(x, 0, z) * .4 + q * .6, q - V(x, 0, z), 3.6, 1.6, W, 20), slab([(-9.5, 0), (9.5, 0), (10.2, 1.2), (6, 2.2), (1.6, 3.4), (-1.6, 3.4), (-6, 2.2), (-10.2, 1.2)], -1.9, 1.9, W, .15, axis="x", r=.5).move(*q), rod(q + (-2.2, 0, 2.2), q + (2.2, 0, 2.2), .5, W), to="bipod")
        a.mark(foot=q)
    else:
        bipod(a, x, z, 30, 15, .8, W, 3, "spade", 0, size=2.6)
    _light(a, 16, 122.6, x, z, (-6.6, 0, -9.0), (28, 39, -4.4), "55", None, -35, grip_l=(-21.3, 0, -10.8))
    a.mark(trunnion=(x, 0, z), lug=(x - 20, 0, z))


def ptrs(a, body="blued #26282b wear=.55 rough=.42", wood="wood #6b4527 wear=.4 dirt=.4 rough=.4", pad="canvas #6a5f43 dirt=.5", fold=None, mag=True, sling_=False):
    """Simonov PTRS-41, 14.5 mm, 210 cm, 21 kg: self-loading, gas tube on the barrel, deep magazine below, wooden butt with a pistol grip"""
    W = body
    a.add(slab([(-14, -2.4), (-12, -3.6), (13, -3.8), (52, -3.6), (54.5, -2.4), (54.5, 1.8), (52, 2.9), (8, 2.9), (-10, 2.4), (-14, 1.0)], -2.5, 2.5, W, .2, r=.6), blk(6, 27, -2.58, -2.3, -.4, 2.3, DARK, 0), blk(5.2, 27.6, -2.75, -2.4, 2.1, 2.6, W, .08), rod((9.4, -2.4, .8), (9.4, -6.4, 1.6), .62, STEEL), ball(1.15, STEEL, 12).move(9.4, -6.8, 1.7), *[rivs(row((-9, s * 2.5, -2.9), (49, s * 2.5, -2.9), 8), (0, s, 0), .7, W) for s in (1, -1)], *[slab([(29, -2.2), (50, -2.2), (50, 1.4), (29, 1.4)], s * 2.45, s * 2.62, W, .06, r=.5) for s in (1, -1)])
    if mag:
        a.add(slab([(11.5, -3.4), (30.8, -3.4), (30.4, -7.0), (25.4, -13.6), (22.6, -14.4), (14.6, -12.2), (11.9, -8.0)], -2.1, 2.1, W, .2, r=.9), *[slab([(14.6, -4.6), (28.4, -4.6), (28.0, -6.8), (24.4, -11.6), (16.2, -10.4), (14.4, -7.4)], s * 2.0, s * 2.28, W, .1, r=.9) for s in (1, -1)], rod((30.4, -2.6, -4.2), (30.4, 2.6, -4.2), .6, W), slab([(9.4, -3.6), (11.4, -3.6), (11.6, -6.8), (10.2, -7.2)], -.8, .8, W, .1, r=.3), to="magazine")
    a.add(turn([(54, 0), (54, 2.5), (60, 2.4), (62, 2.05), (100, 1.75), (161, 1.4), (161, 0)], W), turn([(54, 0), (54, 1.45), (78, 1.45), (78.6, 1.2), (92, 1.2), (92, 0)], W, z=3.6), turn([(88, 0), (88, 1.75), (95, 1.75), (95.6, 1.3), (96.6, 1.3), (96.6, 0)], W, z=3.6), slab([(89, -1.9), (94.6, -1.9), (94.2, 3.8), (89.4, 3.8)], -1.9, 1.9, W, .25, r=.8), turn([(72, 0), (72, 2.35), (74.6, 2.35), (74.6, 0)], W), muzzlebrake(161, "cone", W, 1.5, .8), blade(154, 1.2, 4.4, W, 0, (3.4, 1.8)), tangent(30, 42, 3.0, 2.6, W))
    a.add(slab([(63.4, 1.6), (66.6, 1.6), (66.2, 7.6), (63.8, 7.6)], -2.6, -2.0, W, .12, r=.5), handle_((58, -2.4, 8.2), (71.4, -2.4, 8.2), 3.2, wood, W), turn([(63.4, 0), (63.4, 2.55), (66.6, 2.55), (66.6, 0)], W))
    a.add(guard(5.4, -3.0, -3.7, 3.9, W, 1.5), trigger(1.0, -3.6, 2.7), pistol(-5.4, -3.2, 11.0, 3.5, 5.0, 14, wood, W, cap=False))
    a.add(carved([(-33.4, 2.1, -11.6, .8, 2.8), (-28, 2.2, -10.8, 1.8, 2.7), (-22, 2.2, -8.6, 2.2, 2.7), (-15, 2.3, -5.6, 1.8, 2.7), (-9, 2.45, -4.4, 1.6, 3)], wood), carved([(-36.6, 2.0, -11.2, .4, 3), (-35.8, 2.4, -11.8, 1.0, 3), (-34.2, 2.4, -11.8, 1.1, 3), (-33.2, 2.2, -11.6, .8, 3)], pad, 8), slab([(-33.6, -11.8), (-33.0, -11.8), (-33.0, 1.0), (-33.6, 1.0)], -2.2, 2.2, W, .1))
    bipod(a, 58.5, -2.8, 34.0, 19.0, .85, W, 6.0, "spike", 2.5, fold=fold, size=3.0, plate=1.7)
    _light(a, 21, 175.8, 58.5, -2.8, (-6.8, 0, -8.0), (36, 52, -3.9), "14.5", (64.7, -2.4, 8.2), -36, grip_l=(-24, 0, -10.4))
    a.mark(trunnion=(58.5, 0, -2.8))


def ptrd(a, body="blued #2a2b2c wear=.6 rough=.45", wood="wood #6b4527 wear=.4 dirt=.4 rough=.4", pad="canvas #7a6d4c dirt=.5", fold=None, sling_=False):
    """Degtyarev PTRD-41, 14.5 mm, single shot, 202 cm, 17 kg: tube receiver that slides back into the butt, box muzzle brake, offset sights"""
    W = body
    a.add(turn([(-12.4, 0), (-12.4, 1.7), (-11.8, 2.3), (17, 2.3), (17.4, 2.75), (27.4, 2.75), (28, 2.3), (31, 2.3), (31, 0)], W), blk(1.4, 15, -2.42, -.6, .2, 2.0, DARK, .1), turn([(-17.8, 0), (-17.8, 1.0), (-17, 1.35), (-11.6, 1.35), (-11.6, 0)], STEEL), rod((-9.6, -1.4, .4), (-9.6, -5.2, .2), .7, STEEL), rod((-9.6, -5.0, .2), (-9.2, -8.6, -2.6), .62, STEEL), ball(1.35, STEEL, 14).move(-9.2, -9.1, -3.0))
    a.add(turn([(30.6, 0), (30.6, 2.1), (60, 1.9), (110, 1.65), (152, 1.4), (152, 0)], W), muzzlebrake(152, "box", W, 1.5, .8), blk(143, 146, -1.6, 1.6, -1.4, 1.7, W, .2, .5), rod((144.5, .6, 1.0), (144.5, 3.4, 3.4), .55, W), slab([(143.4, 2.8), (145.6, 2.8), (145.4, 6.4), (143.6, 6.4)], 3.2, 3.6, W, .06), slab([(2.8, 4.4), (4.2, 4.4), (4.2, 6.2), (2.8, 6.2)], 143.2, 143.7, W, .05, axis="x"), slab([(-2.6, .6), (1.4, .6), (.8, 5.6), (-2.2, 5.6)], 2.4, 3.1, W, .15, r=.5), slab([(2.6, 4.6), (4.6, 4.6), (4.6, 7.0), (2.6, 7.0)], -1.8, -1.3, W, .08, axis="x"))
    # butt: two tubes and a spring housing, padded shoulder plate, wooden cheek piece on the left
    a.add(rod((-11, 0, -3.4), (-31, 0, -3.8), 1.55, W), rod((5, 0, -3.4), (-12, 0, -3.4), 1.7, W), slab([(-13, -4.8), (-9.6, -5.0), (-9.6, 1.0), (-13, .4)], -1.6, 1.6, W, .2, r=.6), slab([(-31.6, -11.8), (-30.2, -11.4), (-30.2, 2.0), (-31.6, 2.4)], -2.6, 2.6, W, .2, r=.5), carved([(-36.4, 2.2, -11.4, 1.8, 3), (-35.4, 2.8, -12.2, 2.6, 3), (-32.6, 2.8, -12.2, 2.6, 3), (-31.4, 2.6, -11.8, 2.2, 3)], pad, 9), rod((-30.4, 0, -10.4), (-14, 0, -5.0), .7, W), carved([(-28, .9, -3.0, .8, 3), (-25, 1.3, -3.6, 1.6, 3), (-17, 1.3, -3.4, 1.6, 3), (-14.4, .9, -2.8, .8, 3)], wood, 12, 16, y=2.6))
    a.add(slab([(-9.6, -2.0), (7.4, -2.0), (7.4, -4.6), (4, -5.2), (-8, -5.2)], -1.6, 1.6, W, .2, r=.6), guard(4.6, -3.0, -5.0, 3.7, W, 1.5), trigger(.6, -4.9, 2.6), pistol(-5.4, -4.8, 10.4, 3.4, 4.8, 14, wood, W, cap=False))
    a.add(turn([(47.4, 0), (47.4, 2.35), (50.6, 2.35), (50.6, 0)], W), slab([(47.6, 1.4), (50.4, 1.4), (50.0, 6.8), (48, 6.8)], 2.0, 2.6, W, .12, r=.5), handle_((42.4, 2.4, 7.4), (55.4, 2.4, 7.4), 3.2, wood, W))
    bipod(a, 61, -2.4, 34.0, 19.0, .85, W, 6.0, "spike", 2.3, fold=fold, size=3.0, plate=1.7)
    _light(a, 17, 165.7, 61, -2.4, (-6.8, 0, -9.6), (32, 46, -2.3), "14.5", (48.9, 2.4, 7.4), -36, grip_l=(-22, 0, -8.0))
    a.mark(trunnion=(61, 0, -2.4))


def tankgewehr(a, body="blued #2c2e31 wear=.6 rough=.4", wood="walnut #5a3318 wear=.4 rough=.32", fold=None, sling_=False):
    """Mauser Tankgewehr M1918, 13.2 mm, 169 cm, 17 kg: a giant bolt-action rifle with a pistol grip, bipod of the MG 08/15"""
    W = body
    a.add(carved([(-35, 2.2, -13.0, -.8, 2.8), (-30, 2.4, -12.2, .3, 2.6), (-23, 2.4, -9.8, .6, 2.5), (-16.5, 2.3, -7.0, -.2, 2.3), (-12, 2.45, -5.4, -.4, 2.4), (-6, 2.75, -5.2, .2, 2.8), (4, 2.9, -5.6, .5, 3), (16, 2.9, -5.4, .6, 3), (30, 2.7, -4.6, .5, 2.8), (42, 2.4, -3.8, .3, 2.6), (47, 2.25, -3.5, .2, 2.6)], wood), buttplate(-35, -13.2, -.6, 2.3, W, curve=1.6))
    a.add(pistol(-6.6, -4.6, 9.4, 3.5, 5.0, 16, wood, W, cap=False))
    a.add(turn([(-9.6, 0), (-9.6, 2.0), (-8.8, 2.5), (-3, 2.5), (-3, 2.2), (8, 2.2), (8, 2.6), (16.4, 2.6), (17, 2.35), (17, 0)], W, z=.6), blk(-2.6, 7.6, -2.2, 2.2, .9, 2.9, DARK, .3), bar(-2.8, 8.2, 1.45, STEEL, z=.6), turn([(-18.4, 0), (-18.4, 1.0), (-17.8, 1.45), (-13, 1.55), (-12.6, 1.9), (-9.4, 1.9), (-9.4, 0)], STEEL, z=.6), slab([(-15.4, 1.8), (-13.2, 1.8), (-13.0, 4.0), (-15.6, 4.0)], -.35, .35, W, .1, r=.4))
    a.add(rod((-11.2, -1.4, .6), (-11.2, -7.6, .0), .75, STEEL), ball(1.5, STEEL, 16).move(-11.2, -8.4, -.1), stud((-11.2, -1.2, .6), (0, -1, 0), [(0, 0), (0, 1.1), (1.2, .9), (1.2, 0)], STEEL))
    a.add(turn([(16.6, 0), (16.6, 2.35), (24, 2.2), (25, 1.95), (52, 1.8), (53, 1.65), (90, 1.45), (134, 1.25), (134, 0)], W, z=.6), turn([(133.6, 0), (133.6, 1.25), (134.6, 1.2), (134.6, .75), (132, .66), (132, 0)], W, z=.6), turn([(28, 0), (28, 2.35), (42, 2.35), (42, 0)], W, z=.6), tangent(30.4, 41, 2.9, 2.5, W, 6), turn([(127.6, 0), (127.6, 1.7), (131.4, 1.7), (131.4, 0)], W, z=.6), blade(129.4, 2.2, 2.8, W, 0, (3.4, 1.7)))
    a.add(guard(4.0, -3.4, -5.4, 3.6, W, 1.7), trigger(.2, -5.3, 2.6), slab([(-4.6, -5.9), (14.6, -6.0), (14.6, -5.2), (-4.6, -5.0)], -1.3, 1.3, W, .12, r=.3), *[screw((x, 0, -5.95), (0, 0, -1), 1.1, W) for x in (13.2, -4.0)])
    sec = lambda x, g, m=.25: slab([(y * k, z) for y, z, k in ((-2.35, -3.6, 1), (2.35, -3.6, 1), (2.6, -1, 1), (2.1, 1.6, 1), (.9, 2.7, 1), (-.9, 2.7, 1), (-2.1, 1.6, 1), (-2.6, -1, 1))], x, x + g, W, .1, axis="x", r=.8)
    a.add(sec(44.6, 2.6), screw((45.9, 2.5, -1), (0, 1, 0), 1.0, W), turn([(47, 0), (47, 2.5), (52.4, 2.5), (52.4, 0)], W, z=.2), blk(47.6, 51.8, -1.5, 1.5, -4.6, -1.6, W, .2, .5))
    bipod(a, 49.6, -4.2, 32.0, 17.0, .95, W, 5.0, "spike", 0, fold=fold, size=3.4, plate=1.9, sleeves=False, kind="channel")
    if sling_:
        a.add(sling([(-27, 2.4, -11), (-8, 4.0, -17), (14, 4.2, -18), (34, 3.0, -11), (45, 1.6, -4)], 4.0, "leather #5a3a20 wear=.6"), to="sling")
    _light(a, 17, 134.6, 49.6, -4.2, (-8.2, 0, -9.4), (22, 42, -5.4), "13.2", None, -35, grip_l=(-24, 0, -11.0))
    a.mark(trunnion=(49.6, 0, -4.2))


# ================================================================ launchers (x = 0: trigger, bore along +X)
def hollow(x0, x1, ro, ri, mat=BLUED, b=.08, seg=99):
    """tube open at both ends"""
    return turn([(x0, ri), (x0, ro), (x1, ro), (x1, ri), (x0, ri)], mat, seg, b)


def trough(x0, x1, r, t=.35, open_=140.0, mat=BLUED, seg=26, lip=.45):
    """half pipe that is open at the top, with rolled edges"""
    a = np.radians(np.linspace(90 + open_ / 2, 450 - open_ / 2, seg))
    o = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a)], np.c_[(r - t) * np.cos(a), (r - t) * np.sin(a)][::-1]])
    X = [x0, x0 + .1, x1 - .1, x1]
    P = np.stack([np.c_[np.full(len(o), x), o] for x in X])
    p = grid(P, wrap=True, mat=mat, caps=True)
    return p + (join([rod((x0, (r - t / 2) * math.cos(q), (r - t / 2) * math.sin(q)), (x1, (r - t / 2) * math.cos(q), (r - t / 2) * math.sin(q)), lip, mat, 8) for q in (a[0], a[-1])]) if lip else Part(np.zeros((0, 3)), lv=[], fs=[0]))


def finned(x0, x1, r0, r1, n=6, t=.18, mat=BLUED, slant=.25):
    """flat fins round a tail tube"""
    return join([slab([(x0, r0 - .1), (x1, r0 - .1), (x1 - (x1 - x0) * slant, r1), (x0, r1)], -t / 2, t / 2, mat, .04, r=.1).rot("x", 360 * i / n) for i in range(n)])


def rocket(kind="m6a1", paint_=None, nose=None, seg=99):
    """rockets, bombs and shells, tail at x = 0, pointing to +X (cm): m6a1 (pointed, 55 cm), m6a3 (round nose, ring fin), piat, 57 and 75 (recoilless rounds with a drilled case), home (Viet Minh), 20 (Oerlikon)"""
    if kind in ("m6a1", "m6a3"):
        M = paint_ or "paint #59593a wear=.3 dirt=.25 rough=.5"
        N, Y = nose or M, "paint #c9a43a wear=.3 rough=.5"
        p = turn([(12, 0), (12, 1.6), (31, 1.6), (33, 2.0), (33.6, 0)], M) + turn([(0, .95), (0, 1.55), (12.4, 1.55), (12.4, .95), (0, .95)], "steel wear=.3")
        p = p + turn([(31, 0), (31, 1.7), (35.2, 2.95), (42.4, 2.95), (42.4, 0)], M) + turn([(38.0, 2.9), (38.0, 3.0), (39.2, 3.0), (39.2, 2.9), (38.0, 2.9)], Y)
        p = p + (turn([(42.2, 0), (42.2, 2.97), (44, 2.9), (53.6, .75), (54.6, .5), (54.6, 0)], N) if kind == "m6a1" else turn([(42.2, 0), (42.2, 2.97), (44.2, 2.95), (46.6, 2.5), (48.2, 1.6), (48.9, .6), (49, 0)], N))
        p = p + (finned(0, 13, 1.5, 2.95, 6, .16, M) if kind == "m6a1" else hollow(0, 7.5, 2.95, 2.75, M) + finned(.4, 7.2, 1.5, 2.85, 4, .16, M, 0))
        return p + pipe([(1, 1.7, 0), (6, 1.8, .4), (20, 1.75, .3), (30, 1.8, 0)], .1, "plain #7a2a1a rough=.5")
    if kind == "piat":
        M = paint_ or "paint #34402a wear=.3 dirt=.25 rough=.5"
        K = nose or "plain #17181a rough=.45"
        p = hollow(0, 7.6, 4.0, 3.75, M) + finned(.4, 7.2, 1.5, 3.9, 4, .18, M, 0) + turn([(0, 0), (0, 1.2), (.2, 1.65), (18, 1.65), (18, 0)], M)
        p = p + turn([(17.4, 0), (17.4, 1.9), (20, 2.4), (25.4, 4.0), (26.4, 4.15), (27, 4.15), (27, 0)], K) + turn([(26.8, 0), (26.8, 4.18), (28.8, 4.18), (28.8, 0)], "paint #d8a92c wear=.2 rough=.5") + turn([(28.6, 0), (28.6, 4.15), (29.4, 4.15), (29.6, 3.9), (30.2, 3.9), (30.4, 4.15), (31.2, 4.15), (31.4, 3.9), (32, 3.9), (32.2, 4.12), (33.2, 4.1), (34.4, 3.6), (35, 2.2), (35.2, 1.3), (35.2, 0)], K)
        return p + turn([(35, 0), (35, 1.15), (36.4, 1.15), (37, .85), (43, .62), (43.6, .3), (43.6, 0)], K)
    if kind in ("57", "75"):
        k = 1 if kind == "57" else 1.32
        M, C = paint_ or "paint #55583a wear=.3 rough=.5", "brass #a08347 wear=.3 dirt=.3"
        p = holed(1.2, 24 * k, 2.95 * k, .15, 12, 9, (.42, .5), 2, C, True, (1.0, 1.6), 6) + turn([(0, 0), (0, 3.15 * k), (.5, 3.15 * k), (.6, 2.9 * k), (1.4, 2.9 * k), (1.4, 0)], C) + bar(1, 24 * k, 2.6 * k, "canvas #b9a77c")
        return p + turn([(23.6 * k, 0), (23.6 * k, 2.8 * k), (36 * k, 2.8 * k), (39 * k, 2.6 * k), (45 * k, 1.5 * k), (46.4 * k, 1.0 * k), (48 * k, .5 * k), (48 * k, 0)], M) + turn([(25 * k, 2.8 * k), (25 * k, 2.92 * k), (26 * k, 2.92 * k), (26 * k, 2.8 * k), (25 * k, 2.8 * k)], "copper") + turn([(33 * k, 2.8 * k), (33 * k, 2.85 * k), (34 * k, 2.85 * k), (34 * k, 2.8 * k)], "paint #c9a43a")
    if kind == "home":
        M = paint_ or "gunmetal #4a4540 wear=.6 dirt=.6"
        p = turn([(0, 0), (0, 1.4), (22, 1.4), (22, 0)], M) + finned(0, 9, 1.3, 3.3, 4, .2, "steel #7a766c wear=.4 dirt=.6 rough=.6")
        return p + turn([(21, 0), (21, 1.6), (25, 3.4), (33, 3.4), (33, 0)], M) + turn([(32.8, 0), (32.8, 3.5), (33.6, 3.5), (33.8, 3.3), (41, .9), (42.2, .6), (42.2, 0)], nose or "steel #8d877a wear=.3 dirt=.5 rough=.5") + coil((22.4, 0, 0), (25.2, 0, 0), 1.9, .12, 3)
    if kind == "20":
        return cartridge("20", 14)
    raise ValueError(kind)


def piat(a, paint_="paint #3c5230 wear=.5 dirt=.3 streak=.2 rough=.42", dark="gunmetal #24251f wear=.4", cover="canvas #4d4030 dirt=.5", pad="canvas #9a8a66 dirt=.55", loaded=True, stand=True, sling_=True, web="canvas #6f6547 dirt=.5"):
    """PIAT, 99 cm, 14.5 kg: spring gun with an open trough in front, one-legged stand with a tray foot, padded shoulder plate, large guard for two fingers"""
    M, R, K = paint_, 4.35, dark
    a.add(turn([(-41, 0), (-41, 3.5), (-39.8, 4.0), (-38.4, 4.0), (-38, R), (24, R), (24, 0)], M), turn([(-36, R - .1), (-36, R + .22), (-22.4, R + .22), (-22.4, R - .1)], cover), *[tube(np.stack([np.full(24, x), (R + .2) * np.cos(q := np.linspace(0, 2 * np.pi, 25)[:-1]), (R + .2) * np.sin(q)], 1), .16, 5, cover, closed=True) for x in (-35.8, -22.6)], pipe([(-35.5, .8, R + .3), (-29, .9, R + .36), (-23, .8, R + .3)], .12, "rope #7a6c4c"))
    # shoulder plate with its canvas pad
    hollow_ = lambda v, c=1.6: v + np.c_[c * (1 - ((v[:, 2] + 1.4) / 10.5) ** 2) - c, 0 * v[:, :2]]
    a.add(carved([(-50.6, 3.6, -10.8, 8.0, 2.8), (-49.6, 4.5, -11.8, 9.0, 2.8), (-46.6, 4.6, -12.0, 9.2, 2.8), (-45.4, 4.3, -11.6, 8.8, 2.8)], pad, 9, 30).bend(hollow_), carved([(-45.6, 4.4, -11.7, 8.9, 2.8), (-44.8, 4.5, -11.8, 9.0, 2.8), (-43.8, 3.9, -11.0, 8.2, 2.8)], M, 5, 30).bend(hollow_), turn([(-45, 0), (-45, 3.1), (-41.6, 3.1), (-41, 3.8), (-40, 3.8), (-40, 0)], M))
    a.add(*[slab([(-44.6, 2.4), (-39.6, 2.4), (-39.6, 3.4), (-44.6, 7.4)], y - .2, y + .2, M, .06, r=.2) for y in (-1.6, 1.6)], slab([(-44.6, -2.4), (-39.6, -2.4), (-39.6, -3.6), (-44.8, -9.6)], -.25, .25, M, .08, r=.3), blk(-39.8, -37.2, -1.2, 1.2, 3.6, 5.4, M, .15, .3), rod((-38.5, -2.2, 4.8), (-38.5, 2.2, 4.8), .5, STEEL), *[nut((-38.5, s * 1.6, 4.8), (0, s, 0), 1.1, STEEL) for s in (1, -1)], pipe([(-38.5, 0, -R), (-38.5, 1.6, -R - 1.4), (-36.5, 1.6, -R - 1.4), (-36.5, 0, -R)], .28, STEEL))
    # trigger housing, square grip, wide guard of strap iron, long trigger
    a.add(slab([(-12.5, -3.2), (11.0, -3.2), (11.0, -5.6), (8.4, -7.4), (2.0, -8.2), (-10.6, -8.4), (-12.5, -6.6)], -1.9, 1.9, M, .18, r=.6), *[screw((x, s * 1.9, z), (0, s, 0), 1.0, M) for s in (1, -1) for x, z in ((-10.4, -5.4), (7.6, -5.2), (-1.4, -6.8))])
    a.add(carved([(-11.0, 1.5, -16.2, -8.0, 4), (-10.2, 1.75, -16.4, -8.0, 4), (-7.0, 1.75, -16.4, -8.0, 4), (-6.2, 1.5, -16.2, -8.0, 4)], K, 6, 24), *[screw((-8.6, s * 1.75, z), (0, s, 0), .9, STEEL) for s in (1, -1) for z in (-10, -14.6)], *[blk(-10.4, -6.8, s * 1.7, s * 1.86, -15.2, -9.4, "rubber #1d1d1b", .06, .3) for s in (1, -1)])
    G = path([(9.6, 0, -5.4), (11.2, 0, -8.4), (10.6, 0, -13.2), (6.0, 0, -16.8), (0, 0, -17.5), (-6.4, 0, -16.6)], 26)
    a.add(strap(G, 1.7, .34, M, np.c_[np.gradient(G, axis=0)[:, 2], 0 * G[:, 1], -np.gradient(G, axis=0)[:, 0]]), sweep(path([(1.6, 0, -7.8), (1.0, 0, -10.4), (.4, 0, -12.6), (1.0, 0, -14.2), (2.4, 0, -14.8)], 14), ring(10, 1, k=3), K, up=(1, 0, 0), scale=np.stack([np.linspace(.62, .5, 14), np.linspace(.6, .3, 14)], 1)), rod((-3.6, 1.8, -6.4), (-3.6, 3.0, -6.4), .4, K), slab([(-4.6, -5.8), (-2.8, -5.8), (-1.2, -7.6), (-2.0, -8.0)], 2.6, 3.0, K, .08, r=.3))
    # clamp for the sling, collar with the stand
    a.add(turn([(8.2, R - .1), (8.2, R + .3), (11, R + .3), (11, R - .1)], M), blk(8.0, 11.2, -5.9, -4.1, -1.2, 1.8, M, .15, .3), nut((9.6, -5.9, .9), (0, -1, 0), 1.3, STEEL), nut((9.6, -5.9, -.6), (0, -1, 0), 1.0, STEEL))
    a.add(turn([(20.2, R - .1), (20.2, R + .55), (21, R + .75), (25.4, R + .75), (26, R + .3), (26, R - .1)], M), blk(20.6, 25.6, -2.4, 2.4, 4.4, 6.0, M, .2, .4), *[stud((x, y, 5.9), (0, 0, 1), [(0, 0), (0, .55), (1.4, .55), (1.4, .8), (2.1, .7), (2.1, 0)], STEEL) for x, y in ((21.8, -1.3), (24.2, .8))], blk(20.8, 25.2, -5.9, -4.6, -2.6, 1.2, M, .2, .4), nut((23, -5.9, .3), (0, -1, 0), 1.2, STEEL), nut((23, -5.9, -1.6), (0, -1, 0), 1.2, STEEL), blk(21.0, 25.0, -2.0, 2.0, -7.4, -4.4, M, .2, .5))
    foot = V(20.6, 0, -25.4)
    if stand:
        p, q = V(23, 0, -6.4), foot + (0, 0, 2.2)
        u = (q - p) / np.linalg.norm(q - p)
        a.add(rod(p - (0, 2.6, 0), p + (0, 2.6, 0), .7, K), rod(p, p + (q - p) * .5, 1.35, M), rod(p + (q - p) * .4, q, .95, M), stud(p + (q - p) * .46, u, [(0, 0), (0, 1.7), (1.8, 1.7), (1.8, 0)], M), rod(p + (q - p) * .5, p + (q - p) * .5 + (0, -3.2, .6), .45, K), slab([(-2.4, 5.6), (2.4, 5.6), (2.8, -.2), (-2.8, -.2)], -.4, .4, M, .1, r=.6).rot("z", 90).move(*foot) if False else rod(foot + (0, 0, .6), foot + (0, 0, 3.0), 1.3, M))
        tray = slab([(-4.0, -5.8), (4.0, -5.8), (4.0, 5.8), (-4.0, 5.8)], 0, .35, M, .1, axis="z", r=1.0) + slab([(-4.0, -5.8), (4.0, -5.8), (4.0, 5.8), (-4.0, 5.8)], .1, 3.2, M, .1, [[(-3.65, -5.45), (3.65, -5.45), (3.65, 5.45), (-3.65, 5.45)]], "z", r=1.0)
        a.add(tray.move(*foot))
    # trough with the spigot, front ring, retaining plate and pin on a chain
    a.add(trough(24.5, 50.5, R - .02, .32, 128, M), turn([(25, 0), (25, R - .3), (25.6, R - .3), (25.6, 1.3), (33, 1.3), (33, .9), (33.6, .8), (33.6, 0)], K), hollow(49.6, 52.4, R + .75, R - .12, M), hollow(48.6, 50, R + .35, R - .3, M), slab([(26.4, 1.9), (32.0, 1.9), (32.0, 3.6), (26.4, 3.6)], -R + .2, -R + 1.4, "plain #1d1e20 rough=.5", .15, r=.4), stud((28.8, -R + .1, -1.0), (0, -1, 0), [(0, 0), (0, .9), (.8, .9), (.8, .5), (1.4, .5), (1.4, 0)], STEEL))
    a.add(chain([(28.8, -R - 1.2, -1.2), (28.0, -R - 1.4, -7), (27.6, -R - 1.2, -11.4)], 1.0, .1, STEEL), stud((27.6, -R - 1.2, -11.2), (0, 0, -1), [(0, 0), (0, .5), (.6, 1.0), (1.2, 1.25), (4.2, 1.25), (4.2, 0)], "gunmetal #6a6752 wear=.5 dirt=.5"))
    # sights hinged to the left side
    y = R - .3
    a.add(slab([(-21.4, 2.6), (-12.8, 2.6), (-12.8, 6.4), (-14.2, 7.6), (-19.4, 7.4), (-21.4, 6.2)], y - .15, y + .25, M, .08, r=.4), rod((-20.6, y - .6, 5.6), (-20.6, y + .8, 5.6), .5, K), slab([(-21.1, 5.4), (-20.1, 5.4), (-20.3, 11.6), (-20.9, 11.6)], y - .1, y + .2, K, .05), slab([(y - .9, 9.6), (y + 1.0, 9.6), (y + 1.0, 12.4, .9), (y - .9, 12.4, .9)], -20.9, -20.4, K, .06, [[(y + .05 + .25 * math.cos(q), 11.2 + .25 * math.sin(q)) for q in np.arange(8) * np.pi / 4]], "x"))
    a.add(slab([(4.6, 2.6), (13.0, 2.6), (13.0, 9.4), (11.8, 10.4), (5.4, 9.8), (4.6, 8.6)], y - .15, y + .25, M, .08, r=.4), rod((12.4, y - .3, 9.6), (12.4, y + 1.0, 9.6), .7, K), slab([(4.7, 9.0), (6.1, 9.0), (5.6, 13.6), (5.1, 13.6)], y - .1, y + .25, K, .04), *[blk(5.4, 12.4, y + .2, y + .34, z, z + .3, M, .03) for z in (4.6, 6.6)])
    if loaded:
        a.add(rocket("piat").move(29.6, 0, 0), to="round")
    if sling_:
        a.add(sling([(-37.5, -.9, -5.8), (-28, -2.2, -8.2), (-14, -3.4, -8.0), (-2, -4.6, -4.2), (9, -5.6, -1.0)], 2.6, web), sling([(-37.5, -.6, -5.9), (-26, -2.0, -9.4), (-12, -3.6, -9.6), (0, -4.8, -5.4), (9, -5.8, -1.8)], 2.6, web, loops=False), to="sling")
    a.kg = 14.5
    a.mark(trunnion=(23, 0, -6.4), foot=foot, grip_r=(-8.6, 0, -12.2), grip_l=(15.6, 0, -R), trigger=(0, 0, -12), muzzle=(52.4, 0, 0), breech=(-41, 0, 0), butt=(-50.6, 0, -1.4), shoulder=(-46, 0, -5), carry=(10, 0, 4.4), under=(14, 0, -R), top=(0, 0, R), fore=(13, 19, -R), lug=(0, 0, -5))
    a.o.update(cal="piat", feed="front", eats="rocket", grips="pistol", tw=2.5, width=R, reload=29.6, hold="under")


def bazooka(a, kind="m1", paint_=None, wood="walnut #5b3a22 wear=.45 dirt=.35", metal=None, loaded=False, sling_=True, web="canvas #857a56 dirt=.5"):
    """American 2.36 inch rocket launchers. m1: 137 cm, contact box on top, two wooden grips, wooden shoulder stock; m1a1: without box, wire wound round the tube; m9: 155 cm, two halves, metal stock and grip, optical sight, cone in front;
    viet: copy made in a jungle workshop"""
    V_, N = kind == "viet", kind == "m9"
    M = paint_ or ("paint #3f4130 wear=.95 dirt=.8 rough=.7" if V_ else "paint #474a34 wear=.5 dirt=.4 rough=.55")
    K = metal or (M if not V_ else "rust #54402e bare=.5")
    R, r = 3.35, 3.05
    x0, x1 = (-99, 56) if N else (-94.5, 42.5)
    a.add(hollow(x0, x1, R, r, M), hollow(x0 + 1, x1 - 1, r + .02, r - .02, "gunmetal #1c1c1b wear=.1 rough=.7"))
    if V_:                                                      # weld seams, clamps, patches
        rng = np.random.default_rng(5)
        a.add(*[tube(np.stack([np.full(28, x) + .15 * rng.standard_normal(28), (R + .05) * np.cos(q := np.linspace(0, 2 * np.pi, 29)[:-1]), (R + .05) * np.sin(q)], 1), .3, 6, "steel #6d6a62 wear=.5 dirt=.6 rough=.6", closed=True) for x in (-52, 6)], *[turn([(x, R - .1), (x, R + .25), (x + 2, R + .25), (x + 2, R - .1)], K) for x in (-60, -20, 24)], *[nut((x + 1, 0, R + .2), (0, 0, 1), 1.3, K) for x in (-60, -20, 24)])
    # rear: flared cage of wire, spring catch
    c = np.linspace(0, 2 * np.pi, 33)[:-1]
    e = lambda x, k, w=.22: tube(np.stack([np.full(32, x), k * np.cos(c), k * np.sin(c)], 1), w, 6, K, closed=True)
    a.add(turn([(x0 - .02, R - .2), (x0 - .02, R + .3), (x0 + 1.8, R + .3), (x0 + 1.8, R - .2)], K), e(x0 - 4.2, 5.0, .26), *[pipe([(x0 + 2.6, (R + .2) * math.cos(t), (R + .2) * math.sin(t)), (x0 - 1.4, 3.9 * math.cos(t), 3.9 * math.sin(t)), (x0 - 4.2, 5.0 * math.cos(t), 5.0 * math.sin(t))], .22, K) for t in np.radians(np.arange(6) * 60 + 30)])
    a.add(slab([(x0 - 1.5, R + .5), (x0 + 1.2, R + .1), (x0 + 6.6, R + .2), (x0 + 6.6, R + 1.0), (x0 + 1, R + 1.6), (x0 - 1.5, R + 1.3)], -.7, .7, K, .1, r=.3), rod((x0 + 5.4, -1.2, R + .5), (x0 + 5.4, 1.2, R + .5), .35, STEEL), coil((x0 + 1, 0, R + 1.7), (x0 + 5, 0, R + 1.0), .35, .09, 6))
    # sights and front frame
    if not N:
        fr = lambda x, m: slab([(-5.2, -7.6), (5.2, -7.6), (5.2, 4.8), (-5.2, 4.8)], x, x + .32, m, .06, [[(-4.3, -6.7), (4.3, -6.7), (4.3, 3.9), (-4.3, 3.9)]], "x", r=.8)
        a.add(fr(x1 - 3.4, K), fr(x1 + .6, K), *[blk(x1 - 3.3, x1 + .8, s * 5.2 - .16, s * 5.2 + .16, z - .8, z + .8, K, .05) for s in (1, -1) for z in (-6, 3)], *[slab([(s * R * .9, -1.3), (s * 5.0, -1.3), (s * 5.0, 1.3), (s * R * .9, 1.3)], x1 - 3.4, x1 - 3.1, K, .05, axis="x") for s in (1, -1)], turn([(x1 - 5, R - .1), (x1 - 5, R + .22), (x1 - 2.6, R + .22), (x1 - 2.6, R - .1)], K), *[rod((x1 + .8, 2.2 + i * 1.0, 4.6), (x1 + .8, 2.2 + i * 1.0, 6.6 - i * .5), .13, K, 6) for i in range(3)])
        a.add(blk(9, 12.6, 1.4, 4.0, 2.4, 3.6, K, .12, .3), slab([(1.7, 3.4), (3.9, 3.4), (3.9, 6.2, .7), (1.7, 6.2, .7)], 10.4, 10.8, K, .06, [[(2.8 + .22 * math.cos(q), 5.1 + .22 * math.sin(q)) for q in np.arange(8) * np.pi / 4]], "x"), screw((11.8, 2.7, 3.6), (0, 0, 1), .8, K))
    else:
        a.add(turn([(x1 - 3, R - .1), (x1 - 3, R + .3), (x1 - 1, R + .4), (x1 + 4.6, 5.6), (x1 + 4.6, 5.3), (x1 - .6, R - .05), (x1 - 3, R - .1)], M), turn([(-22, R - .1), (-22, R + .7), (-20.8, R + 1.0), (-15.6, R + 1.0), (-14.6, R + .5), (-11, R + .5), (-11, R - .1)], K), stud((-18, -R - .8, 0), (0, -1, 0), [(0, 0), (0, 1.0), (.7, 1.0), (.7, .5), (1.2, .5), (1.2, 0)], STEEL), slab([(-18.8, .4), (-17.4, .4), (-16.4, -4.2), (-17.6, -4.8)], -R - 2.0, -R - 1.5, K, .1, r=.4))
        a.add(slab([(12, 1.8), (22, 1.8), (21, 5.4), (13, 5.4)], R - .3, R + .1, K, .08, r=.4), blk(12, 20, R + .1, R + 2.2, 3.2, 6.0, K, .25, .5), bar(20, 20.4, 1.0, "glass #6f87a0", y=R + 1.2, z=4.6), turn([(11, .5), (11, 1.35), (12.2, 1.1), (12.2, .5), (11, .5)], "rubber", y=R + 1.2, z=4.6))
    # stock against the shoulder
    if N:
        o = [(-46, -2.8), (-22, -2.8), (-23, -5.0), (-31, -14.6), (-41, -15.6), (-45, -8)]
        a.add(slab(o, -.35, .35, K, .12, [[(-42.6, -5), (-27, -5), (-32, -12), (-40, -12.6)]], r=1.4), pipe([(-45, 0, -8), (-41, 0, -15.6), (-31, 0, -14.6), (-23, 0, -5)], .8, K, 8, 24), *[turn([(x, R - .1), (x, R + .3), (x + 2.2, R + .3), (x + 2.2, R - .1)], K) for x in (-45, -25.4)])
    else:
        o = [(-41.6, -2.6), (-19.4, -2.6), (-19.2, -5.2), (-28.6, -14.8), (-31.4, -16.4), (-34, -14.8), (-41.8, -7.0)]
        a.add(slab(o, -1.25, 1.25, wood, .35, r=1.2), stud((-25.6, -1.2, -7.6), (0, -1, 0), [(0, 0), (0, 2.5), (.35, 2.5), (.35, 0)], "gunmetal wear=.3"), stud((-25.6, 1.2, -7.6), (0, 1, 0), [(0, 0), (0, 2.5), (.35, 2.5), (.35, 0)], "gunmetal wear=.3"), *[screw((-25.6 + 1.5 * math.cos(t), s * 1.55, -7.6 + 1.5 * math.sin(t)), (0, s, 0), .6, K, .12) for s in (1, -1) for t in np.radians((45, 165, 285))])
        a.add(*[q for x in (-39.6, -22.6) for q in (turn([(x, R - .1), (x, R + .22), (x + 2, R + .22), (x + 2, R - .1)], K), blk(x, x + 2, -1.6, 1.6, -5.0, -3.0, K, .12, .2), screw((x + 1, -1.6, -4.2), (0, -1, 0), .9, K), screw((x + 1, 1.6, -4.2), (0, 1, 0), .9, K))])
    # grips
    g = lambda x, h, lean, m, w=2.6, d=4.6: slab([(x - d / 2, -3.0), (x + d / 2, -3.0), (x + d / 2 - lean * .5, -3.0 - h * .5), (x + d / 2 - lean, -3.0 - h), (x - d / 2 - lean - .2, -3.0 - h), (x - d / 2 - lean * .5 + .4, -3.0 - h * .5)], -w / 2, w / 2, m, .55, r=.7)
    if N:
        a.add(pistol(-5.2, -3.4, 10.6, 3.0, 4.8, 10, K, K, False), blk(-9.5, 5, -1.7, 1.7, -5.6, -2.8, K, .25, .5), guard(4.4, -2.8, -5.4, 3.8, K, 1.5), trigger(.6, -5.2, 2.7, mat=STEEL))
    else:
        a.add(g(-6.2, 10.6, 1.6, wood), blk(-9.4, 3.4, -.8, .8, -3.9, -2.8, K, .1), strap(path([(2.6, 0, -3.2), (3.0, 0, -5.4), (2.8, 0, -8.4), (.6, 0, -8.9), (-3.6, 0, -8.6)], 14), 1.5, .28, K, (0, 1, 0)).rot("x", 0), trigger(.2, -3.5, 3.0, .8, STEEL), *[screw((-6.8, s * 1.3, z), (0, s, 0), .9, K) for s in (1, -1) for z in (-5.4, -11.4)])
        a.add(g(20.6, 10.8, 4.2, wood), *[turn([(x, R - .1), (x, R + .22), (x + 2, R + .22), (x + 2, R - .1)], K) for x in (18.2, -7.2)], blk(18.0, 23.2, -1.5, 1.5, -4.4, -2.9, K, .15, .3), *[screw((s_, s * 1.5, -3.8), (0, s, 0), .7, K) for s in (1, -1) for s_ in (19, 22)])
    # electric parts
    if kind == "m1":
        a.add(blk(-62.4, -52.2, -2.5, 2.5, 2.6, 7.4, M, .3, .5), blk(-62.6, -52.0, -2.6, 2.6, 6.2, 6.6, M, .1), *[screw((x, y, 7.4), (0, 0, 1), .8, K) for x in (-61.3, -53.3) for y in (-1.6, 1.6)], rod((-62.4, 0, 5.6), (-64.2, 0, 6.2), .35, STEEL), *[turn([(x, R - .1), (x, R + .22), (x + 1.4, R + .22), (x + 1.4, R - .1)], K) for x in (-62, -54)])
        a.add(pipe([(-57.6, -2.5, 4.4), (-57.4, -3.6, 1.6), (-55, -3.9, -1.0), (-50, -3.4, -2.3), (-30, -2.6, -2.9), (-12, -2.4, -3.0), (-8.4, -1.4, -3.6)], .32, "rubber", 8, 44))
    else:
        n = 34 if not V_ else 12
        t = np.linspace(0, 2 * np.pi * n / 2, n * 9)
        a.add(tube(np.stack([np.linspace(-72, -56, len(t)), (R + .1) * np.cos(t), (R + .1) * np.sin(t)], 1), .12, 4, "copper #6a4a30 wear=.4" if not V_ else WIRE), pipe([(x0 + 3, -1.6, -3.6), (-74, -2.6, -2.6), (-56, -3.2, -1.6), (-30, -2.6, -2.9), (-12, -2.2, -3.1), (-8.4, -1.4, -3.6)], .2, "plain #2a231c rough=.6", 6, 40), *[turn([(x, R - .1), (x, R + .16), (x + 1.4, R + .16), (x + 1.4, R - .1)], "canvas #4a4232 dirt=.4") for x in (-78, -48, -14)])
    if loaded:
        a.add(rocket("home" if V_ else "m6a1" if kind == "m1" else "m6a3").move(x0 + 1, 0, 0), to="round")
    if sling_:
        a.add(sling([(-49, 1.0, -4.0), (-34, 3.4, -9.5), (-12, 4.2, -12.5), (6, 3.8, -9.5), (16, 1.2, -4.0)], 3.0, "rope #8c7b58" if V_ else web), to="sling")
    a.kg = 6
    a.mark(trunnion=(0, 0, 0), grip_r=(-7.2, 0, -8.6), grip_l=(18.4, 0, -8.8) if not N else (24, 0, -R), trigger=(0, 0, -5), muzzle=(x1, 0, 0), breech=(x0, 0, 0), butt=(-34, 0, -9), shoulder=(-37, 0, -R), carry=(4, 0, R), under=(8, 0, -R), top=(0, 0, R), fore=(8, 30, -R), axis_r=(.16, 0, 1), axis_l=(.36, 0, 1), lug=(-10, 0, -3))
    a.o.update(cal="m6", feed="rear", eats="rocket", grips="pistol", tw=2.0, width=R, reload=x0, hold="grip" if not N else "under")


def recoilless(a, kind="m18", paint_=None, dark=BLUED, wood=WOOD, optic=True, loaded=False, sling_=False, stand=None):
    """recoilless guns with a thick drilled breech. m18: 57 mm, 156 cm, 20 kg, from the shoulder or on a tripod; m20: 75 mm, 208 cm, 52 kg, on="m1917"; m40: 106 mm, 340 cm, on="m1917" with height=; skz: Viet Minh, 60 mm, made in a workshop"""
    H = kind == "skz"
    M = paint_ or ("gunmetal #4a463f wear=.7 dirt=.7 rough=.6" if H else "paint #434832 wear=.5 dirt=.4 rough=.55")
    k, L0, L1, R, C, n = dict(m18=(1, -52, 104, 3.5, 5.5, 34), m20=(1.32, -74, 134, 4.7, 7.6, 46), m40=(1.9, -118, 222, 6.4, 10.5, 82), skz=(1, -50, 82, 3.7, 5.8, 30))[kind]
    b = R - .55
    x2 = L0 + n                                                 # front end of the chamber
    a.add(turn([(x2 - 1, 0), (x2 - 1, C), (x2 + 1.5, C), (x2 + 6 * k, R + .5), (x2 + 9 * k, R + .1), (L1 - 4, R - .1), (L1 - 4, R + .35), (L1, R + .35), (L1, b + .15), (L1 - .2, b), (L1 - 14, b), (L1 - 14, 0)], M, b=.12), turn([(L0 + 5 * k, 0), (L0 + 5 * k, C + .2), (x2, C + .2), (x2, 0)], M, b=.2), *[turn([(x, C), (x, C + .7), (x + 2.2 * k, C + .7), (x + 2.2 * k, C)], M) for x in (L0 + 5 * k, x2 - 3 * k)], hollow(L0 + 1.8 * k, L0 + 5.2 * k, C + 1.0, C * .62, M), hollow(L0, L0 + 2 * k, C + .5, C * .72, M))
    a.add(*[slab([(C * .30, -C * .13), (C * .66, -C * .24), (C * .66, C * .24), (C * .30, C * .13)], L0 + 1.4 * k, L0 + 1.9 * k, DARK, .05, axis="x", r=.3).rot("x", 60 * i) for i in range(6)], turn([(L0 + .4, 0), (L0 + .4, C * .28), (L0 + 3 * k, C * .3), (L0 + 3 * k, 0)], dark), turn([(L0 + 2 * k, 0), (L0 + 2 * k, C * .64), (L0 + 5.4 * k, C * .64), (L0 + 5.4 * k, 0)], M))
    a.add(stud((L0 + 3.2 * k, -C - .6, 1), (0, -1, 0), [(0, 0), (0, 1.0), (1.2, 1.0), (1.2, 0)], dark), slab([(L0 + 2.4 * k, .2), (L0 + 4 * k, .2), (L0 + 12 * k, 2.6), (L0 + 12 * k, 4.0), (L0 + 10.6 * k, 4.2)], -C - 2.0, -C - 1.3, dark, .15, r=.5), ball(1.0, dark, 12).move(L0 + 11.6 * k, -C - 1.7, 3.6), blk(L0 + 2 * k, L0 + 5 * k, C + .4, C + 1.9, -2, 2, M, .2, .5), rod((L0 + 3.5 * k, C + 1.2, -2.6), (L0 + 3.5 * k, C + 1.2, 2.6), .6, dark))
    # bracket, grip with trigger, sight
    if kind in ("m18", "skz"):
        a.add(*[turn([(x, R - .1), (x, R + .3), (x + 2.2, R + .3), (x + 2.2, R - .1)], dark) for x in (-10, 9, 24)], blk(-11, 5, -1.6, 1.6, -5.4, -3.0, dark, .25, .5), guard(4.2, -2.8, -5.2, 3.8, dark, 1.5), trigger(.6, -5.0, 2.7), pistol(-5.4, -4.4, 10.4, 3.1, 4.7, 10, wood, dark, False))
        a.add(blk(23.4, 27, -1.4, 1.4, -5.0, -3.0, dark, .2, .4), handle_((25.2, 0, -5.2), (23.4, 0, -14.4), 3.3, wood, dark))
        a.add(slab([(-46, -C + .3), (-30, -C + .3), (-31, -C - 2.6), (-34, -C - 3.4), (-42, -C - 3.4), (-45, -C - 2.6)], -3.2, 3.2, "leather #3b2a1c wear=.5" if not H else "wood #6b4c2e", .5, r=1.2) if kind == "m18" else carved([(-44, 2.4, -C - 2.6, -C + .6, 3), (-37, 2.8, -C - 3.2, -C + .6, 3), (-28, 2.4, -C - 2.6, -C + .6, 3)], "wood #6b4c2e wear=.4 dirt=.5", 10))
    else:
        a.add(*[turn([(x * k, R - .1), (x * k, R + .5), (x * k + 3 * k, R + .5), (x * k + 3 * k, R - .1)], dark) for x in (-14, 6)], slab([(-14 * k, -R + .6), (9 * k, -R + .6), (6 * k, -R - 3.4), (2.6, -R - 5.4), (-2.6, -R - 5.4), (-11 * k, -R - 3.0)], -2.4, 2.4, M, .3, r=1.0), rod((0, -3.8, -R - 4.4), (0, 3.8, -R - 4.4), 1.2, STEEL), blk(-12 * k, -6 * k, R - .5, R + 4.6, -4.6, 1.2, M, .3, .6), pistol(-9.4 * k, -4.0, 10.4, 3.0, 4.6, 6, wood, dark, False).move(0, R + 2.8, 0), trigger(-7.0 * k, -4.4, 2.6).move(0, R + 2.8, 0), guard(-3.4 * k, -9.2 * k, -4.4, 3.6, dark, 1.4).move(0, R + 2.8, 0), wheel((-3 * k, R + 5.4, .2), (0, 1, 0), 9.0, .5, 4, dark, 1.4), rod((-3 * k, R - .6, .2), (-3 * k, R + 5.6, .2), .8, dark))
    if optic and not H:
        y = R + 2.6
        a.add(blk(-3, 2.4, R - .6, y - .4, 1.0, 4.6, dark, .2, .4), turn([(-13, 0), (-13, 1.7), (-10.4, 1.5), (-9.8, 1.2), (6, 1.2), (6.8, 1.7), (12, 1.7), (12, 0)], dark, y=y, z=4.4), bar(12, 12.2, 1.4, "glass #6f87a0", y=y, z=4.4), turn([(-15.4, 1.0), (-15.4, 2.0), (-13.4, 1.75), (-12.8, 1.75), (-12.8, 1.0), (-15.4, 1.0)], "rubber", y=y, z=4.4), *[turn([(x, 1.2), (x, 1.6), (x + 1.4, 1.6), (x + 1.4, 1.2)], dark, y=y, z=4.4) for x in (-3.4, 2)], knob((-.4, y, 5.6), (0, 0, 1), 1.8, 1.0, dark, 14))
    elif H:
        a.add(slab([(-4, 3.4), (-1, 3.4), (-1.6, 8.6), (-3.4, 8.6)], 2.2, 2.6, dark, .06, r=.3), rod((60, 0, R), (60, 0, R + 4), .3, dark))
    if H:                                                       # welds, wooden forestock tied with wire
        a.add(carved([(6, 2.6, -R - 2.6, -R + 1.4, 3), (18, 2.9, -R - 3.0, -R + 1.4, 3), (40, 2.6, -R - 2.6, -R + 1.4, 3)], "wood #6b4c2e wear=.4 dirt=.5", 14), *[tube(np.stack([np.linspace(x, x + 1.6, 70), (R + .5) * np.cos(q := np.linspace(0, 10 * np.pi, 70)), (R + 1.2) * np.sin(q) - .9], 1), .14, 5, WIRE) for x in (10, 34)])
    if stand if stand is not None else H:
        bipod(a, 62 if H else 44, -R, 34, 18, .8, dark, 4, "spade", R + .5, size=2.8)
    if loaded:
        a.add(rocket("57" if k == 1 else "75").move(L0 + 2, 0, 0), to="round")
    a.kg = dict(m18=20, m20=52, m40=115, skz=26)[kind]
    sh = kind in ("m18", "skz")
    a.mark(trunnion=(0, 0, 0) if sh else (0, 0, -R - 4.4), grip_r=(-7.2, 0, -9.4) if sh else (-10.4 * k, R + 2.8, -9.0), grip_l=(24.4, 0, -9.6) if sh else (-3 * k, R + 7.0, -4.0), trigger=(0, 0, -6), muzzle=(L1, 0, 0), breech=(L0, 0, 0), butt=(-38, 0, -C - 3), shoulder=(-38, 0, -C - 3.2), carry=(6, 0, R), under=(8, 0, -R), top=(0, 0, R), fore=(10, 36, -R), lug=(-24, 0, -C - 1.5) if not sh else (-20, 0, -5), axis_l=(.19, 0, 1) if sh else (0, 0, 1))
    if stand if stand is not None else H:
        a.marks["trunnion"] = V(62 if H else 44, 0, -R)
    a.o.update(cal="57", feed="rear", eats="rocket", grips="pistol", tw=2.6, width=R, reload=L0, hold="grip")
    if not sh:
        a.o["aside"] = (2.2, -C - R - 9)                        # the men kneel on the left of the tube, away from the blast


def oerlikon(a, body="gunmetal #2e3032 wear=.55 rough=.45", paint_=None, pads="leather #4a3322 wear=.5", drum_=True, sight=True, length=138.0):
    """Oerlikon 20 mm, 212 cm, 62 kg: big recoil spring round the barrel, drum of 60 rounds on top, two shoulder arms"""
    W, w = body, 5.6
    P = paint_ or W
    a.add(slab([(-46, -7.4), (9, -7.4), (9, 4.2), (6, 6.4), (-26, 6.4), (-30, 5.0), (-46, 4.2)], -w, w, P, .3, r=.9), blk(-40, 4, -w - .5, w + .5, -4.6, -2.2, W, .25), blk(-44, -30, -w - .3, w + .3, 1.6, 3.0, W, .15), *[rivs(row((-43, s * w, -6.2), (6, s * w, -6.2), 11), (0, s, 0), .9, P) for s in (1, -1)], *[nut((x, s * (w + .5), -3.4), (0, s, 0), 1.6, W) for s in (1, -1) for x in (-37, -18, 0)])
    a.add(slab([(-w, -7.2), (w, -7.2), (w, 4.0), (-w, 4.0)], -49.6, -45.8, W, .35, axis="x", r=1.2), turn([(-58, 0), (-58, 2.2), (-57, 2.9), (-49, 2.9), (-49, 0)], W, z=-1), stud((-20, -w, -.6), (0, -1, 0), [(0, 0), (0, 2.4), (1.2, 2.4), (1.2, 1.4), (4.4, 1.4), (4.4, 0)], W))
    # barrel in its spring
    e = length + 14
    a.add(turn([(8.6, 0), (8.6, 5.2), (13, 5.2), (13.4, 4.4), (15, 4.4), (15, 0)], W), turn([(14, 0), (14, 2.7), (76, 2.5), (77, 2.35), (e - 9, 1.7), (e - 9, 0)], W), coil((14.6, 0, 0), (72.6, 0, 0), 3.55, .52, 27, "steel #6f6e6a wear=.35 dirt=.4", 7), turn([(72, 0), (72, 4.3), (75.4, 4.3), (76.2, 3.2), (78.6, 2.9), (78.6, 0)], W), turn([(e - 10, 0), (e - 10, 1.95), (e - 8.6, 2.3), (e, 2.7), (e, 2.35), (e - 6, 1.2), (e - 6, 0)], W), turn([(e - 26, 0), (e - 26, 2.2), (e - 23, 2.2), (e - 23, 0)], W), slab([(e - 25.4, 1.6), (e - 23.6, 1.6), (e - 24.1, 7.2), (e - 24.9, 7.2)], -.2, .2, W, .05))
    if drum_:                                                   # drum: axis along the bore, spiral pressed into its face
        x0, x1, R, zc = -27, -7, 13.8, 19.6
        a.add(turn([(x0, 0), (x0, R - 1.2), (x0 + .6, R - .3), (x0 + 1.4, R), (x0 + 5, R), (x0 + 5.6, R - .45), (x0 + 6.8, R - .45), (x0 + 7.4, R), (x1 - 7.4, R), (x1 - 6.8, R - .45), (x1 - 5.6, R - .45), (x1 - 5, R), (x1 - 1.4, R), (x1 - .6, R - .3), (x1, R - 1.2), (x1, 0)], P, b=.2, z=zc), *[turn([(x, 0), (x, 4.4), (x + s * 1.4, 4.2), (x + s * 1.4, 2.0), (x + s * 2.6, 1.8), (x + s * 2.6, 0)][::1 if s > 0 else -1], W, z=zc) for x, s in ((x1, 1), (x0, -1))], blk(x0 + 3, x1 - 3, -4.2, 4.2, 5.6, 8.6, P, .3, .6))
        for x, s in ((x1, 1), (x0, -1)):
            q = np.linspace(.6, 5.4 * np.pi, 90)
            rr = np.interp(q, (q[0], q[-1]), (5.0, 11.6))
            a.add(tube(np.stack([np.full(90, x), rr * np.cos(q), rr * np.sin(q) + zc], 1), .42, 6, P))
        a.add(pipe([(-22, 0, zc + R - .2), (-21, 0, zc + R + 3.4), (-13, 0, zc + R + 3.4), (-12, 0, zc + R - .2)], .7, W, 8), to="drum")
    a.add(slab([(-w - .4, -7.0), (w + .4, -7.0), (3.2, -12.4), (-3.2, -12.4)], -6, 6, P, .35, axis="x", r=1.0), rod((0, -4.6, -10.6), (0, 4.6, -10.6), 1.7, STEEL))
    # grips and shoulder arms
    for s in (1, -1):
        a.add(rod((-47.6, 0, -2.4), (-49.4, s * 9.4, -3.4), 1.1, W), handle_((-49.6, s * 9.6, -2.8), (-50.4, s * 9.9, -13.2), 3.4, "rubber #1f1d1a", W))
        X = path([(-48, s * 3, 2.0), (-56, s * 9, 3.0), (-68, s * 13.4, 4.6), (-78, s * 14, 8.4), (-84, s * 14, 14.0), (-83, s * 14, 20), (-77, s * 14, 23)], 34)
        a.add(tube(X, 1.3, 10, W), swell([(-79.6, s * 14, 9.2), (-83.8, s * 14, 13.6), (-83.2, s * 14, 19.6), (-78, s * 14, 22.8)], 5.6, 4.8, pads, (0, 1, 0), 2.4, 16, .8))
    a.add(slab([(-51.4, -4.4), (-49.9, -4.4), (-50.4, -8.4), (-52.4, -8.8)], -9.9, -9.2, STEEL, .1, r=.3))
    if sight:
        a.add(ringsight(10, 4.4, 7.6, 7.0, W, w + 1.4, 3), blk(6, 13, w - .4, w + 2.4, 2.4, 4.6, W, .2), rod((-32, w + 1.4, 3), (-32, w + 1.4, 18.6), .5, W), turn([(-32.3, .5), (-32.3, 1.4), (-31.7, 1.4), (-31.7, .5), (-32.3, .5)], W, y=w + 1.4, z=19))
    a.kg = 62
    a.mark(trunnion=(0, 0, -10.6), grip_r=(-50, -9.8, -8.0), grip_l=(-50, 9.8, -8.0), trigger=(-51, -9.6, -6), feed_l=(-17, 6, 8), feed_r=(-17, -6, 8), muzzle=(e, 0, 0), eject=(-10, 0, -8), lug=(-24, 0, -8), sight=(-32, 7, 19), carry=(-20, 0, 34) if drum_ else (-20, 0, 6.6), under=(30, 0, -4.2), top=(30, 0, 4.2), butt=(-84, 14, 14), shoulder=(-84, 0, 16))
    a.o.update(cal="20", pitch=3.2, feed="top", eats="drum", tw=4.8, width=w)


# ================================================================ mounts
# In the mount's own space the pintle stands at x = y = 0 on the ground z = 0. Pieces: head (turns with the gun), base (stands still), leg0-leg3 (fold; a.legs gives hinge and foot).
def thread(p, q, r, pitch=.8, mat=STEEL, seg=10):
    """screw spindle between two points"""
    L = float(np.linalg.norm(np.subtract(q, p)))
    n = max(2, int(L / pitch))
    P = [(0, 0), (r * .8, 0)] + [(r * (1 if k % 2 else .8), (k + .5) * L / (2 * n)) for k in range(2 * n)] + [(r * .8, L), (0, L)]
    return lathed(P, seg, mat).xf(V((0, 0, 1), (1, 0, 0), (0, 1, 0))).aim(p, q)


def wheel(p, axis, d=11.0, rim=.6, spokes=3, mat=BRASS, hub=1.6, dish=0.0, handle=False):
    """small hand wheel round the point p"""
    t = np.linspace(0, 2 * np.pi, int(np.clip(d * 2, 14, 32)), endpoint=False)
    q = tube(np.stack([0 * t + dish, d / 2 * np.cos(t), d / 2 * np.sin(t)], 1), rim, 7, mat, closed=True) + turn([(-hub * .7, 0), (-hub * .7, hub), (hub * .7, hub), (hub * .7, 0)], mat)
    for i in range(spokes):
        a = 2 * np.pi * i / spokes + .5
        q = q + rod((0, 0, 0), (dish, (d / 2 - rim * .3) * math.cos(a), (d / 2 - rim * .3) * math.sin(a)), rim * .75, mat, 8)
    if handle:
        q = q + stud((dish, d / 2, 0), (1, 0, 0), [(0, 0), (0, .5), (.6, .9), (3.2, 1.05), (4.2, .7), (4.2, 0)], WOOD)
    return q.aim(p, np.add(p, axis))


def shoe(q, d, kind="disc", mat=BLUED, size=3.0):
    """foot of a leg at the ground point q; d: direction of the leg (outwards, down)"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    h = V(d[0], d[1], 0) / max(1e-6, math.hypot(d[0], d[1]))
    if kind == "disc":                                          # round foot with a lip and a spike
        n = d * .55 + V(0, 0, -.6)
        o = V(*q) + V(0, 0, size * .55) - h * .3
        return stud(o - n * .9 / np.linalg.norm(n), n, [(-.9, 0), (-.9, size * .55), (0, size * .7), (.3, size), (1.1, size), (1.1, size * .8), (.8, size * .7), (.8, .5), (1.9, .12), (1.95, 0)], mat, 24)
    f = np.stack([h, np.cross((0, 0, 1), h), (0, 0, 1)], 1)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = f, q
    if kind == "spade":                                         # broad plate that digs in behind a spur
        s = size
        p = slab([(-s * 1.1, -s * .55), (s * .5, -s * .8), (s * .9, -s * .5), (s * .9, s * .5), (s * .5, s * .8), (-s * 1.1, s * .55)], .1, .7, mat, .12, axis="z", r=s * .3)
        p = p + slab([(-s * .9, .6), (s * .4, .6), (-s * .3, s * .9), (-s * .9, s * .8)], -.35, .35, mat, .1, r=.3) + slab([(s * .5, .5), (s * .95, .5), (s * 1.15, -s * .7), (s * .85, -s * .6)], -s * .32, s * .32, mat, .1, r=.2)
        return p.xf(m)
    if kind == "claw":                                          # pointed shoe with a cross plate
        s = size
        p = slab([(-s * .8, s * .9), (s * .1, s * .5), (s * .9, -s * .5), (s * .3, -s * .35), (-s * .9, s * .25)], -.45, .45, mat, .12, r=.3) + slab([(-s * .7, .05), (s * .55, .05), (s * .55, .6), (-s * .7, .6)], -s * .75, s * .75, mat, .1, r=.2)
        return p.xf(m)
    raise ValueError(kind)


def leg(p, q, r=1.6, mat=BLUED, kind="tube", foot="disc", size=3.0, fork=12.0, gap=2.4, disc=2.7, lever=0, metal=None, r2=None, collar=True, turned=60.0, start=None):
    """tripod leg from the joint p to the ground point q. kind: tube, box, channel (open below), flat. fork: length of the two cheeks that hold the joint (gap: half their distance);
    lever: 1 or -1 puts a clamping lever on that end of the bolt"""
    p, q = V(*p), V(*q)
    metal = metal or mat
    d = q - p
    L = float(np.linalg.norm(d))
    u = d / L
    h = V(u[0], u[1], 0) / math.hypot(u[0], u[1])
    s = np.cross((0, 0, 1), h)
    e = q - u * size * .6 + V(0, 0, size * .5)
    a = p + u * (start if start is not None else fork * .82)
    r2 = r2 or r
    out = []
    if kind == "tube":
        out.append(rod(a, e, r, mat, 20, .1, r2))
    elif kind == "box":
        out.append(sweep([a, e], [(r * .8, -r + .15), (r * .8, r - .15), (r * .8 - .15, r), (-r * .8 + .15, r), (-r * .8, r - .15), (-r * .8, -r + .15), (-r * .8 + .15, -r), (r * .8 - .15, -r)], mat, up=np.cross(u, s) * -1, smooth=False, scale=[1, r2 / r]))
    elif kind == "channel":
        t = .28
        o = [(-r, -r), (-r + t, -r), (-r + t, r - t), (r - t, r - t), (r - t, -r), (r, -r), (r, r), (-r, r)]
        out.append(sweep([a, e], o, mat, up=np.cross(u, s) * -1, smooth=False, scale=[1, r2 / r]))
    else:
        out.append(sweep([a, e], [(r * .28, -r), (r * .28, r), (-r * .28, r), (-r * .28, -r)], mat, up=np.cross(u, s) * -1, smooth=False, scale=[1, r2 / r]))
    if collar and kind == "tube":
        out += [stud(a, u, [(0, 0), (0, r + .35), (fork * .22, r + .35), (fork * .22 + .4, r + .05), (fork * .22 + .4, 0)], mat), stud(e - u * size * .6, u, [(-1.4, r2 + .02), (-1, r2 + .3), (size * .9, r2 + .3), (size * .9, 0)], metal)]
    if fork:
        for g in (1, -1):
            c = p + s * g * (gap + .45)
            t = np.arange(28) * np.pi / 14
            k = np.where(np.arange(28) % 2, disc, disc * .95)
            f = np.stack([u, np.cross(s, u), s], 1)
            w = slab(np.c_[k * np.cos(t), k * np.sin(t)], -.45, .45, mat, .1, axis="z")
            out.append(w.bend(lambda v, f=f, c=c: v @ f.T + c))
            b = a + s * g * (r * .72)
            m = p + u * disc * .7 + s * g * (gap + .45)
            out.append(strap([m - u * disc * .5, m + u * fork * .28, b * .55 + m * .45 + s * g * .25, b + u * fork * .1], disc * .95, .75, mat, s, 9))
        b0, b1 = p - s * (gap + 1.0), p + s * (gap + 1.0)
        out.append(rod(b0, b1, .75, metal))
        for g, b in ((-1, b0), (1, b1)):
            if lever == g:
                z = V(0, 0, 1)
                v = rot(s, turned) @ h
                out += [stud(b, s * g, [(0, 0), (0, 1.3), (1.5, 1.3), (1.5, .8), (1.9, .7), (1.9, 0)], metal), rod(b + s * g * .8 + v * .8, b + s * g * 1.2 + v * 9.5, .5, metal), ball(.75, metal, 10).move(b + s * g * 1.2 + v * 9.5)]
            else:
                out.append(nut(b, s * g, 2.0, metal))
    return join(out + [shoe(q, u, foot, metal, size)])


def azim(r, deg, z=0.0):
    return V(r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), z)


def lobed(rows, at, n=48, wide=.42, mat=BLUED):
    """cast socket: rows [(z, radius, height of the lobes)], lobes towards the angles at (degrees)"""
    t = np.arange(n) * 2 * np.pi / n
    k = sum(np.exp(-(((t - math.radians(x) + np.pi) % (2 * np.pi) - np.pi) / wide) ** 2) for x in at)
    P = np.stack([np.stack([(r + l * k) * np.cos(t), (r + l * k) * np.sin(t), np.full(n, z)], 1) for z, r, l in rows])
    return grid(P, wrap=True, mat=mat, caps=True)


def drum(p, deg, r=2.5, half=2.2, mat=BLUED):
    s = azim(1, deg + 90)
    return stud(V(*p) - s * half, s, [(0, 0), (0, r), (2 * half, r), (2 * half, 0)], mat)


def crosshead(a, H, brass=BRASS, dark=BLUED, shank=2.35, foot=-14.4):
    """Vickers crosshead: fork with two curved arms, elevating screw and wheel; the socket reaches down to foot (below the trunnion)"""
    lug = a.marks["lug"] - a.marks["trunnion"]
    o = [(2.4, -5.0), (3.3, -2.2), (2.5, 1.4), (.2, 2.5), (-4, 2.3), (-8, 1.4), (-12, -.9), (-15.8, -4.4), (-19.8, -9.4), (-22.9, -13.2), (-22.8, -15.4), (-20.9, -16.6), (-19.0, -15.8), (-16.6, -12.8), (-13.3, -9.5), (-8.8, -6.8), (-2.8, -5.8)]
    g = a.o["tw"] + .3
    out = []
    top, low = V(*[(x, 0, z) for x, z in o[3:10]]), V(*[(x, 0, z) for x, z in o[12:]])
    for s in (1, -1):
        out.append(slab(o, s * g, s * (g + .8), brass, .12, r=.9))
        for P in (top, low):
            Q = path(P + (0, s * (g + .75), 0), 14)
            T = np.gradient(Q, axis=0)
            out.append(strap(Q, 1.5, .55, brass, np.cross(T, (0, 1, 0))))
        out += [stud((0, s * (g + .7), 0), (0, s, 0), [(0, 0), (0, 2.0), (.8, 2.0), (.8, 0)], brass), nut((0, s * (g + 1.4), 0), (0, s, 0), 1.7, dark), stud((-20.9, s * (g + .7), -14.4), (0, s, 0), [(0, 0), (0, 1.9), (.7, 1.9), (.7, 1.45), (1.0, 1.35), (1.0, 0)], brass)]
        out += [slab([(-3.6, -6.4), (3.4, -6.4), (2.6, -3.9), (-2.6, -3.9)], s * (g + .7), s * (g + 1.3), brass, .1, r=.3), screw((-1.6, s * (g + 1.3), -5.2), (0, s, 0), 1.0, dark), screw((1.4, s * (g + 1.3), -5.2), (0, s, 0), 1.0, dark)]
    out.append(turn([(foot + 5, 0), (foot + 5, shank + .1), (-7.6, shank), (-7.0, g + 1.1), (-5.2, g + .9), (-4.6, 0)], brass, axis="z"))
    d = V(10.8, 0, -19.4) / 22.2
    b = lug + d * 23.2
    out += [thread(lug + d * .6, lug + d * 13.5, .85), stud(lug + d * 9.2, d, [(0, 0), (0, 1.25), (2.2, 1.4), (2.2, 1.0), (4, 1.0), (4, 0)], dark), stud(lug + d * 12.6, d, [(0, 0), (0, 1.6), (1, 1.75), (9.0, 1.75), (9.6, 1.35), (11.4, 1.3), (11.4, 0)], brass), rod((-20.9, -g - .4, -14.4), (-20.9, g + .4, -14.4), 1.5, brass)]
    out += [wheel(b, d, 10.8, .55, 3, brass, 1.5), nut(b + d * 1.2, d, 1.5, dark), stud(lug - d * .2, d, [(0, 0), (0, 1.0), (1.6, 1.0), (1.6, 0)], STEEL)]
    a.marks["wheel"] = a.marks["trunnion"] + b
    return join(out).move(0, 0, H)


def mk4(a, height=54.0, paint_="paint #313d2c wear=.6 dirt=.5 rough=.5", brass=BRASS, dark=BLUED, front=64.0, rear=88.0, spread=48.0):
    """British tripod Mark IV for the Vickers: brass crosshead, socket with three joints, two legs in front, one behind"""
    a.height, H, zj = height, height, height - 23.6
    az = (spread, -spread, 180.0)
    top = H - 11.6
    base = [turn([(H - 9.4, 0), (H - 9.4, 4.15), (H - 8.6, 4.15), (H - 8.4, 5.7), (H - 7.3, 5.85), (H - 6.8, 5.4), (H - 7.4, 3.0), (H - 7.4, 0)], brass, axis="z"), turn([(top, 0), (top, 4.1), (H - 9.3, 4.1), (H - 9.3, 0)], "oldbronze wear=.3 dirt=.4", axis="z")]
    base += [q for t in (75, 200, 318) for q in (stud(azim(4.0, t, H - 10.4), azim(1, t), [(0, 0), (0, .5), (1.0, .5), (1.0, .85), (1.6, .8), (1.6, 0)], dark),)]
    base += [lobed([(top + .1, 3.7, .2), (top - 1.5, 3.8, .3), (zj + 7, 4.1, .8), (zj + 3, 4.3, 2.0), (zj + .5, 4.4, 2.6), (zj - 2, 4.1, 2.3), (zj - 3.6, 3.4, 1.0), (zj - 4.2, 2.6, .3)], az, 54, .36, paint_), stud((0, 0, zj - 4), (0, 0, -1), [(0, 0), (0, 1.8), (1.2, 1.8), (1.2, 0)], paint_)]
    legs = []
    for i, (t, L) in enumerate(((spread, front), (-spread, front), (180, rear))):
        p = azim(7.6, t, zj)
        base.append(drum(p, t, 2.5, 2.2, paint_))
        legs.append(leg(p, azim(L, t), 1.65 if i < 2 else 1.75, paint_, "tube", "disc", 3.0, 13, 2.2, 2.75, lever=(1, -1, 1)[i], metal=dark, turned=(70, 110, -30)[i]))
        a.legs["leg%d" % i] = (p, azim(L, t))
    a.mp = dict(head=[crosshead(a, H, brass, dark)], base=base, leg0=[legs[0]], leg1=[legs[1]], leg2=[legs[2]])
    a.pack = dict(down=(0, 0, -1), out=(-1, 0, 0), tilt=14)
    return a


def cartwheel(x, y, z, r, spokes=8, width=4.5, mat=BLUED, rim=1.4, hub=3.0, tyre=None, swell_=1.0, out=1):
    """cast wheel of a gun carriage: flat rim with an iron tyre, spokes that widen towards the hub"""
    w, tyre = width / 2, tyre or mat + " wear=.95 dirt=.7"
    p = turn([(-w, r - rim), (-w, r - .15), (w, r - .15), (w, r - rim), (w * .5, r - rim - .5), (-w * .5, r - rim - .5), (-w, r - rim)], mat, 40, .12) + turn([(-w * .96, r - .3), (-w * .96, r), (w * .96, r), (w * .96, r - .3)], tyre, 40, .1)
    p = p + turn([(-w * 1.1, 0), (-w * 1.1, hub * .8), (-w * .7, hub), (w * .7, hub), (w * 1.2, hub * .8), (w * 1.2, 0)], mat, 24, .12) + turn([(w * 1.1, 0), (w * 1.1, hub * .5), (w * 1.7, hub * .5), (w * 1.7, 0)], mat) + nut((w * 1.7, 0, 0), (1, 0, 0), hub * .6, mat, washer=False)
    s = join([sweep([(0, 0, hub * .7), (0, 0, r * .5), (0, 0, r - rim - .2)], ring(10, 1, k=2.6), mat, up=(1, 0, 0), scale=[(1.6 * swell_, w * .6), (1.0 * swell_, w * .5), (1.7 * swell_, w * .62)]).rot("x", 360 * i / spokes) for i in range(spokes)])
    return (p + s).rot("z", 90 * out).move(x, y, z)


def shield(w=50.5, h=40.0, t=.7, mat=None, gap=(5.2, 13.0), slot=(3.0, 7.0), slot_at=(0, 9.5), low=-10.0, bevel_=9.0, rivets_=True):
    """gun shield standing across the bore, z from the trunnion: round top, slanting lower corners, opening for the gun (gap: half width, height), sight slot"""
    a, top = w / 2, h + low
    n = np.linspace(0, np.pi, 19)
    e = top - (top - low) * .42
    arch = [(a * math.cos(q), e + (top - e) * math.sin(q)) for q in n]
    g, gh = gap
    o = [(g + 2, low), (a - bevel_ * .8, low), (a, low + bevel_)] + arch + [(-a, low + bevel_), (-a + bevel_ * .8, low), (-g - 2, low), (-g, low + 3), (-g, gh - 4, 3), (0, gh, 5) if g > 4 else (0, gh), (g, gh - 4, 3), (g, low + 3)]
    sx, sz = slot_at
    p = slab(o, -t / 2, t / 2, mat, .12, [[(sx - slot[0] / 2, sz + gh - 6), (sx + slot[0] / 2, sz + gh - 6), (sx + slot[0] / 2, sz + gh - 6 + slot[1]), (sx - slot[0] / 2, sz + gh - 6 + slot[1])]], "x", r=.4)
    if rivets_:
        p = p + join([rivs([(t / 2, s * (g + 2.4), z) for z in (low + 5, low + 9, gh - 3)], (1, 0, 0), 1.3, mat, .5) for s in (1, -1)])
    return p


def sokolov(a, height=45.0, paint_="paint #46502c wear=.6 dirt=.55 rough=.5", dark=BLUED, shield_=True, wheel_r=15.6, track=50.5, trail=78.0, spokes=8):
    """Russian wheeled mount of Sokolov for the Maxim: turntable on curved rails, two cast wheels, tubular trail, shield"""
    M, H, tz = paint_, height, height - 17.5
    a.height = H
    g = a.o["tw"] + .5
    head, base = [], []
    # turntable: turning plate with a rim, yoke of two arms, arm for the elevating screw
    head += [turn([(tz, 0), (tz, 15.4), (tz + 2.6, 15.4), (tz + 2.6, 14.0), (tz + 1.4, 13.7), (tz + 1.4, 0)], M, 48, .2, "z").move(-1, 0, 0)]
    for s in (1, -1):
        y = s * (g + .9)
        head.append(slab([(12.5, tz + 1.2), (13.2, tz + 3.4), (3.6, H + 1.6), (1.6, H + 2.7), (-1.6, H + 2.7), (-2.8, H + .8), (-2.6, H - 2.2), (4.6, tz + 1.2)], y - .9, y + .9, M, .3, r=1.2))
        head.append(slab([(10.2, tz + 3.4), (2.6, H - .8), (.8, H - 1.6), (6.6, tz + 3.4)], y + s * .8, y + s * 1.5, M, .25, r=.8))
        head += [stud((0, y + s * .8, H), (0, s, 0), [(0, 0), (0, 2.5), (1.1, 2.5), (1.1, 1.7), (1.9, 1.5), (1.9, 0)], M), nut((0, y + s * 2.6, H), (0, s, 0), 2.0, dark), blk(3.8, 13.8, y - 2.3, y + 2.3, tz + 1.2, tz + 2.6, M, .25, .4), *[nut((x, y + s * 1.7, tz + 2.6), (0, 0, 1), 1.2, dark) for x in (5.4, 12.2)]]
    head.append(rod((9.4, -g - .4, tz + 5.4), (9.4, g + .4, tz + 5.4), 1.0, M))
    lug = a.marks["lug"] - a.marks["trunnion"] + (0, 0, H)
    ez = tz + 1.4
    head += [slab([(-14, -4.6), (-14, 4.6), (lug[0] - 1.6, 2.6), (lug[0] - 3.2, 1.2), (lug[0] - 3.2, -1.2), (lug[0] - 1.6, -2.6)][::-1], ez - 1.2, ez + 1.0, M, .25, axis="z", r=.9), stud((lug[0], 0, ez - 3.4), (0, 0, 1), [(0, 0), (0, 2.2), (6.6, 2.0), (6.6, 0)], M), thread((lug[0], 0, ez - 7.4), lug - (0, 0, 2.4), 1.25, 1.0), stud(lug - (0, 0, 3.4), (0, 0, 1), [(0, 0), (0, 1.9), (2.6, 1.7), (3.4, 1.0), (3.4, 0)], dark), wheel((lug[0], 0, ez + 4.8), (0, 0, 1), 9.0, .55, 4, M, 1.7), nut((lug[0], 0, ez - 7.4), (0, 0, -1), 2.2, dark)]
    a.marks["wheel"] = V(lug[0], 0, ez + 4.8 - H) + a.marks["trunnion"]
    # clamping handle of the turntable
    head += [stud((-13.6, 8.2, tz + 2.0), (0, 0, 1), [(0, 0), (0, 1.2), (1.6, 1.2), (1.6, 0)], dark), rod((-13.6, 8.2, tz + 3.0), (-19.5, 11.5, tz + 5.2), .5, dark), ball(.9, dark, 10).move(-19.5, 11.5, tz + 5.2)]
    # frame: two curved rails lined with wood, cross plates, axle
    ax = V(5, 0, wheel_r)
    c, R = V(-1, 0, tz - 27), 25.6
    t = np.radians(np.linspace(28, 152, 22))
    for s in (1, -1):
        y = s * 11.2
        P = np.stack([c[0] + R * np.cos(t), np.full(22, y), c[2] + R * np.sin(t)], 1)
        up = np.stack([np.cos(t), 0 * t, np.sin(t)], 1)
        base += [strap(P, 3.0, 1.0, M, up), strap(P + up * .75, 2.4, .7, "ash #7a6a48 dirt=.8 wear=.5", up), strap(P - up * 1.8, .7, 3.2, M, up)]
        base += [slab([(c[0] + 22, c[2] + 9), (c[0] + 14, c[2] + 19), (ax[0] - 3, ax[2] + 4), (ax[0] - 3.4, ax[2] - 2.6), (ax[0] + 3, ax[2] - 2.6)], y - .5, y + .5, M, .15, r=1.0), slab([(c[0] - 21, c[2] + 9), (c[0] - 12, c[2] + 20), (ax[0] - 1, ax[2] + 2.4), (ax[0] - 1, ax[2] - 2.4)], y - .5, y + .5, M, .15, r=1.0)]
        base += [rivs([P[i] + (0, s * .55, 0) - up[i] * 2.2 for i in range(3, 20, 3)], (0, s, 0), 1.0, M), stud(ax + (0, y - s * .4, 0), (0, s, 0), [(0, 0), (0, 2.9), (2.6, 2.9), (2.6, 2.2), (4.2, 2.2), (4.2, 0)], M)]
        base.append(cartwheel(ax[0], s * track / 2, ax[2], wheel_r, spokes, 4.6, M, 2.3, 3.2, out=s, swell_=1.15))
    base += [rod(ax - (0, track / 2 + 1, 0), ax + (0, track / 2 + 1, 0), 1.7, M), turn([(tz - 1.4, 0), (tz - 1.4, 12.4), (tz, 13.2), (tz, 0)], M, 40, .15, "z").move(-1, 0, 0), *[rod((x, -11, z), (x, 11, z), 1.0, M) for x, z in ((c[0] + 21, c[2] + 11.5), (c[0] - 20.4, c[2] + 12.4))]]
    # trail: bow of tube that ends in a spade
    j = V(c[0] - 17.5, 11.2, c[2] + 14.5)
    P = [j + (5, 0, 1.0), j, j + (-9, .5, 3.4), j + (-18, 1.0, 1.6), (-trail * .62, 12.4, 11.5), (-trail * .84, 11.6, 5.0), (-trail * .96, 7.4, 2.8), (-trail, 0, 2.4)]
    P = np.array(P)
    base += [tube(path(np.concatenate([P, (P[:-1] * (1, -1, 1))[::-1]]), 46), 1.65, 10, M), rod((-trail * .62, -12.4, 11.5), (-trail * .62, 12.4, 11.5), 1.1, M), slab([(-trail + 3, .2), (-trail - 3.2, .4), (-trail - 5.0, 6.2), (-trail - 3.8, 6.6), (-trail - 1.0, 4.6), (-trail + 3, 4.8)], -4.2, 4.2, M, .25, r=.8)]
    base += [q for s in (1, -1) for q in (stud(j + (0, -s * 0 + (1.4 if s > 0 else 0), 0), (0, 1, 0), [(0, 0), (0, 2.4), (1.0, 2.4), (1.0, 0)], M) if s > 0 else stud(j * (1, -1, 1) - (0, 1.4, 0), (0, -1, 0), [(0, 0), (0, 2.4), (1.0, 2.4), (1.0, 0)], M), nut(j * (1, s, 1) + (0, s * 2.4, 0), (0, s, 0), 1.8, dark))]
    if shield_:
        k = dict(shield_) if isinstance(shield_, dict) else {}
        x = k.pop("x", -6.2)
        head.append(shield(mat=M, **k).move(x, 0, H))
        for s in (1, -1):                                       # brackets to the yoke and the hinged flaps below
            head += [slab([(x, H - 6.5), (x, H - 2.5), (-1, H + 1.6), (1.0, H - .5), (0, H - 3)], s * (g + 1.9), s * (g + 2.5), M, .12, r=.6), nut((x + .4, s * (g + 5), H - 5), (1, 0, 0), 1.3, dark), nut((x + .4, s * (g + 5), H + 1), (1, 0, 0), 1.3, dark)]
            f = slab([(s * 8.4, 0), (s * 21, 0), (s * 23.4, 2.4), (s * 23.4, 6.8), (s * 8.4, 6.8)], -.3, .3, M, .1, axis="x", r=.6).move(0, 0, -7.0)
            head += [f.rot("y", -38).move(x + .7, 0, H - 9.4), *[rod((x + .7, s * y, H - 9.6), (x + .7, s * (y + 2.4), H - 9.6), .55, M) for y in (9.5, 14.6, 19.0)]]
    a.mp = dict(head=head, base=base)
    a.pack = dict(down=(-1, 0, -.25), out=(0, 0, 1), tilt=10)
    return a


def yoke(a, H, z0, mat=BLUED, dark=None, wide=.8, plate=2.0, shank=1.9, k=None, stop=None):
    """fork (pintle) that carries the trunnion pin: two cheeks on a round plate, shank down to z0"""
    dark = dark or mat
    g = a.o["tw"] + .15
    d = H - z0
    n = k or min(3.0, d * .5)
    out = [slab([(-n, z0 + plate * .5), (n, z0 + plate * .5), (n * .62, H + .4), (n * .3, H + 1.5), (-n * .3, H + 1.5), (-n * .62, H + .4)], s * g, s * (g + wide), mat, .15, r=.5) for s in (1, -1)]
    out += [stud((0, 0, z0), (0, 0, 1), [(0, 0), (0, g + 1.6), (plate * .6, g + 1.6), (plate, g + .9), (plate, 0)], mat), nut((0, g + wide, H), (0, 1, 0), 1.7, dark), stud((0, -g - wide, H), (0, -1, 0), [(0, 0), (0, 1.1), (.7, 1.0), (.7, 0)], dark)]
    if stop is not None:
        out.append(rod((0, 0, z0 + .2), (0, 0, stop), shank, mat))
    return join(out)


def screwjack(top, low, mat=BLUED, r=1.0, d=6.5, wheel_=True, mat2=None, body_=1.9):
    """elevating screw between the gun's lug and the mount: eye, spindle, nut sleeve with a hand wheel"""
    top, low = V(*top), V(*low)
    u = (low - top) / np.linalg.norm(low - top)
    L = np.linalg.norm(low - top)
    out = [stud(top - u * .4, u, [(0, 0), (0, r * 1.2), (2.2, r * 1.2), (2.2, 0)], mat), thread(top + u * 1.2, top + u * L * .8, r * .8, 1.0), stud(top + u * L * .42, u, [(0, 0), (0, r * 1.3), (.4, body_), (L * .5, body_), (L * .58, r * 1.1), (L * .58, 0)], mat2 or mat)]
    if wheel_:
        out.append(knob(top + u * L * .30, u, d, 1.3, mat, 24) if wheel_ == "knob" else wheel(top + u * L * .36, u, d, .45, 4, mat, r * 1.5))
    return join(out)


def tripod3(a, height=47.0, paint_="paint #51492f wear=.65 dirt=.5 rough=.55", dark="park #2c2d2b wear=.6", front=38.0, rear=(92.0, 38.0), r=1.75, joint=8.0, table=None, te=True, foot="spade", head_=None, sleeve=True, size=3.4, clamp=.42):
    """American tripods: one leg in front, two behind with the traversing bar and the elevating mechanism between them (M2 for the M1919, M3 for the .50)"""
    M, H = paint_, height
    a.height = H
    zt = H - (table or 2.6)
    zj = zt - 2.6
    y0 = 5.2
    head = [yoke(a, H, zt, dark, stop=zt - 5.2, shank=1.6)]
    o = [(joint - 1, -2.4), (joint - 1, 2.4), (2, 4.0), (-4, 5.6), (-13, y0 + 3.6), (-14, y0 + 1.2), (-9.5, 2.6), (-7.0, 0), (-9.5, -2.6), (-14, -y0 - 1.2), (-13, -y0 - 3.6), (-4, -5.6), (2, -4.0)]
    base = [slab(o[::-1], zt - 3.0, zt, M, .35, axis="z", r=1.4), turn([(zt - 5.6, 0), (zt - 5.6, 2.9), (zt - 2.8, 3.4), (zt + .3, 3.4), (zt + .3, 0)], M, axis="z"), rod((-1, -4.6, zt - 4.0), (-1, 4.6, zt - 4.0), .5, dark), *[nut((x, y, zt), (0, 0, 1), 1.3, dark) for x, y in ((3.6, 0), (-8.6, 4.4), (-8.6, -4.4))]]
    f0, f1 = V(joint, 0, zj), V(front, 0, 0)
    a.mp = dict(head=head, base=base, leg0=[leg(f0, f1, r * .95, M, "tube", foot, size, 9.0, 1.7, 2.4, lever=-1, metal=dark, turned=100)])
    a.legs["leg0"] = (f0, f1)
    for s in (1, -1):
        p, q = V(-13, s * (y0 + 1.6), zj + .4), V(-rear[0], s * rear[1], 0)
        u = (q - p) / np.linalg.norm(q - p)
        L = np.linalg.norm(q - p)
        rl = a.mp["leg1" if s > 0 else "leg2"] = [leg(p, q, r, M, "tube", foot, size, 0, start=0, collar=False, metal=M)]
        a.legs["leg1" if s > 0 else "leg2"] = (p, q)
        rl += [stud(p - u * 1.0, u, [(0, 0), (0, r + .7), (5.5, r + .7), (6.4, r + .1), (6.4, 0)], M)]
        if sleeve:
            rl += [stud(p + u * L * clamp, u, [(0, 0), (0, r + .15), (.5, r + .55), (4.6, r + .55), (5.2, r + .1), (5.2, 0)], M), stud(p + u * (L * clamp + 2.6) + (0, 0, r), (0, 0, 1), [(0, 0), (0, .8), (1.6, .8), (1.6, 0)], dark), rod(p + u * (L * clamp + 2.6) + (0, 0, r + 1.2), p + u * (L * clamp + 6.5) + (0, s * 1.0, r + 2.6), .4, dark)]
        h = p + u * L * .86
        rl.append(pipe([h + (0, 0, r * .8), h + (1.0, 0, r + 2.6), h - (1.6, 0, -r - 3.0), h - (4.0, 0, -r - 1.6)], .4, dark))
    if te:
        lug = a.marks["lug"] - a.marks["trunnion"] + (0, 0, H)
        t = (lug[0] + 13) / (13 - rear[0])
        zb = (zj + .4) * (1 - t) + r + .5
        yb = (y0 + 1.6) + (rear[1] - y0 - 1.6) * t
        bar_ = slab([(lug[0] + 1.3, yb), (lug[0] - 1.3, yb), (lug[0] - 1.3, -yb), (lug[0] + 1.3, -yb)], zb, zb + .7, dark, .1, axis="z")
        a.legs["leg3"] = ((lug[0], -yb, zb + .4), (lug[0], yb, zb + .4))
        a.mp["leg3"] = [bar_, join([blk(lug[0] - 1.35, lug[0] - .6, y - .06, y + .06, zb + .68, zb + .74, "plain #b9b4a4", 0) for y in np.linspace(-yb + 2, yb - 2, 13)]), *[stud((lug[0], s * yb, zb - .8), (0, 0, 1), [(0, 0), (0, 1.5), (1.8, 1.5), (1.8, .7), (2.4, .6), (2.4, 0)], dark) for s in (1, -1)]]
        head += [screwjack(lug, (lug[0], 0, zb - 1.2), dark, 1.0, 6.4), blk(lug[0] - 1.9, lug[0] + 1.9, -1.6, 1.6, zb - 1.4, zb + 2.0, dark, .25, .5), knob((lug[0], -1.6, zb + .2), (0, -1, 0), 3.2, 1.6, dark, 20), stud((lug[0] - 1.9, 0, zb + .4), (-1, 0, 0), [(0, 0), (0, .6), (2.4, .6), (2.8, .4), (2.8, 0)], dark)]
        a.marks["wheel"] = lug + (0, 0, (zb - lug[2]) * .36 - H) + a.marks["trunnion"]
    a.pack = dict(down=(-1, 0, -.22), out=(0, 0, 1), tilt=14)
    return a


def toothed(c, ro, ri, a0, a1, y0, y1, mat=BLUED, teeth=0, holes=0, inner=False, b=.1):
    """curved bar round the centre c = (x, z) from angle a0 to a1 (degrees, 0 = forward, 90 = up); teeth cut into its outer (inner) edge, or a row of holes"""
    n = teeth * 2 if teeth else max(6, int(abs(a1 - a0) / 7))
    t = np.radians(np.linspace(a0, a1, n + 1))
    dent = np.where(np.arange(n + 1) % 2, .45 if teeth else 0, 0)
    p = lambda r: np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    o = np.concatenate([p(ro - (0 if inner else 1) * dent), p(ri + (1 if inner else 0) * dent)[::-1]])
    h = [[(c[0] + (ro + ri) / 2 * math.cos(q) + .28 * (ro - ri) * math.cos(k), c[1] + (ro + ri) / 2 * math.sin(q) + .28 * (ro - ri) * math.sin(k)) for k in np.arange(8) * np.pi / 4] for q in np.radians(np.linspace(a0, a1, holes + 2)[1:-1])] if holes else ()
    return slab(o, y0, y1, mat, b if not teeth else .05, h)


def saddle(x, z, lean=12, mat="leather #4a2f1c wear=.6", metal=BLUED, post=9.0):
    """seat like that of a bicycle on a post above the point (x, 0, z)"""
    n, S = 24, []
    for u in np.linspace(0, 1, 15):
        w = np.interp(u, (0, .12, .3, .55, 1), (5.0, 8.6, 9.4, 5.0, 2.0))
        h = np.interp(u, (0, .15, .5, 1), (1.0, 1.6, 1.0, .8)) + .9 * math.cos(u * 3.1) * .6
        t = np.arange(n) * 2 * np.pi / n - np.pi / 2
        y = w * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .8
        v = np.sin(t)
        S.append(np.stack([np.full(n, -11 + 24 * u), y, h + np.where(v > 0, v * 1.0, v * 2.4) - .10 * np.abs(y) ** 1.5 * .35], 1))
    p = loft(S, mat).rot("y", -lean)
    q = [rod((0, 0, -post), (0, 0, -1.4), .95, metal)] + [pipe([(-7, s * 5.0, -1.6), (-4, s * 3.0, -2.6), (4, s * 1.2, -2.2), (9, 0, -1.4)], .42, metal) for s in (1, -1)] + [coil((-7, s * 5.0, -3.6), (-7, s * 5.0, -.8), 1.3, .3, 3.5, metal) for s in (1, -1)]
    return join([p] + q).move(x, 0, z + post)


def carriage(a, H, z0, mat=BLUED, dark=BLUED, elev="arm", reach=None, sink=9.0, wheel_=8.0, web=True, wide=.9, shank=1.7, stop=None, k=None):
    """turning upper part of a tripod: yoke, beam to the rear and elevating gear between beam and gun. elev: arm (screw with a hand wheel), arc (toothed arc in a gearbox), none"""
    lug = a.marks["lug"] - a.marks["trunnion"] + V(0, 0, H)
    out = [yoke(a, H, z0, mat, dark, wide, k=k, stop=stop, shank=shank)]
    if elev == "none":
        return join(out)
    x, ze = lug[0], lug[2] - sink
    g = min(2.0, a.o["tw"])
    o = [(3.4, z0 + 2.4), (3.4, z0 + .1), (-2, z0 - 1.6), (x * .55, ze - 1.4), (x - 2.0, ze - 1.4), (x - 2.6, ze + .4), (x - 1.6, ze + 2.0), (x * .5, ze + 2.6), (-4.5, z0 + 2.6)]
    hole = [[(-6.0, z0 + .6), (x * .55, ze + 1.4), (x + 3.4, ze + .9), (x * .55, ze - .3)][::-1]] if web and abs(x) > 18 else ()
    out += [slab(o, s * g, s * (g + .8), mat, .14, hole, r=.8) for s in (1, -1)]
    out += [rod((x + .2, -g - .7, ze + .3), (x + .2, g + .7, ze + .3), 1.35, mat), *[nut((x + .2, s * (g + .75), ze + .3), (0, s, 0), 1.7, dark) for s in (1, -1)], blk(x * .45 - 1, x * .45 + 1, -g - .1, g + .1, ze + .1, ze + 1.5, mat, .1), blk(-3, 3, -g - .1, g + .1, z0 - .8, z0 + 1.4, mat, .15)]
    if elev == "arm":
        out += [thread((x, 0, ze - 3.6), lug - (0, 0, .4), .85, .8), stud((x, 0, ze - 1.6), (0, 0, 1), [(0, 0), (0, 1.5), (4.0, 1.7), (4.0, 0)], mat), stud(lug + (0, 0, 1.0), (0, 0, -1), [(0, 0), (0, 1.1), (2.6, 1.2), (2.6, 0)], dark), wheel((x, 0, ze + 3.6), (0, 0, 1), wheel_, .5, 4, dark, 1.5), nut((x, 0, ze - 3.6), (0, 0, -1), 1.8, dark)]
        a.marks["wheel"] = V(x, -wheel_ / 2, ze + 3.6 - H) + a.marks["trunnion"]
    else:
        c, R = (0, H), math.hypot(lug[0], lug[2] - H)
        f0 = 180 + math.degrees(math.atan2(H - lug[2], -lug[0]))
        out += [toothed(c, R + 1.3, R - 1.1, f0 - 3, f0 + 34, -.55, .55, dark, 22), slab([(x - 3.2, ze - 2.6), (x + 3.4, ze - 2.6), (x + 3.4, ze + 3.4), (x - 3.2, ze + 3.4)], -g - .6, g + .6, mat, .25, r=1.2), stud((x, g + .5, ze), (0, 1, 0), [(0, 0), (0, 2.2), (1.2, 2.2), (1.2, 1.2), (3.4, 1.2), (3.4, 0)], mat), wheel((x, g + 4.4, ze), (0, 1, 0), wheel_, .5, 4, dark, 1.4, handle=False), rod((x + 1, -g - .4, ze + 1.6), (x + 1, -g - 3.2, ze + 1.6), .7, dark), rod((x + 1, -g - 3.0, ze + 1.6), (x - 5, -g - 3.4, ze + 3.0), .45, dark), ball(.75, dark, 10).move(x - 5, -g - 3.4, ze + 3.0)]
        a.marks["wheel"] = V(x, g + 4.4, ze - H) + a.marks["trunnion"]
    return join(out)


def tripod2(a, height=66.0, front=(42.0, 32.0), rear=76.0, joint=(5.0, 5.6), back=7.0, drop=17.0, rdrop=None, r=(1.7, 2.0), kind=("tube", "tube"), foot=("disc", "spade"), size=(3.0, 3.6), paint_="paint #4a5134 wear=.6 dirt=.5 rough=.55",
            dark=BLUED, metal=None, socket=4.0, top=8.6, elev="arm", braces=False, seat=False, lever=(1, -1, 0), sink=9.0, wheel_=8.0, fork=12.0, disc=2.6, slide=11.0, web=True, belly=2.2, tilt=14, poles=False):
    """tripod with two legs in front and one long leg behind: front (x, +-y) of the feet, rear distance of the rear foot, joint (x, +-y) and drop of the front joints below the trunnion (back, rdrop: rear joint).
    elev: arm, arc (see carriage), leg (toothed arc down to a clamp on the rear leg), drum (screw spindle to a drum on the rear leg), none. braces: rods from the front feet to the rear leg; seat: saddle on the rear leg;
    poles: carrying handles of the Type 92"""
    M, H = paint_, height
    a.height = H
    jx, jy = joint
    rdrop = drop if rdrop is None else rdrop
    zt, zj, zr = H - top, H - drop, H - rdrop
    az = math.degrees(math.atan2(jy, jx))
    on_leg = elev in ("leg", "drum")
    head = [carriage(a, H, zt, M if elev in ("arm", "arc") else metal or M, dark, "none" if on_leg else elev, sink=sink, wheel_=wheel_, web=web, shank=1.8, stop=zt - 4)]
    base = [turn([(zt - 2.4, 0), (zt - 2.4, socket - .4), (zt - 1.6, socket + .2), (zt - .5, socket + .2), (zt - .05, socket - .3), (zt - .05, 0)], metal or dark, axis="z"),
            lobed([(zt - 1.8, socket - .6, .1), (zt - 3.2, socket - .4, .3), (zj + 3.2, socket, .8 * belly), (zj + .6, socket + .2, 1.1 * belly), (zj - 1.8, socket, belly), (zj - 3.4, socket * .8, .5 * belly), (zj - 4.2, socket * .55, .1)], (az, -az, 180), 54, .4, M),
            stud((0, 0, zj - 4), (0, 0, -1), [(0, 0), (0, socket * .42), (1.4, socket * .42), (1.4, socket * .25), (2.2, socket * .2), (2.2, 0)], dark), rod((0, -socket - 1.2, zt - 1.0), (0, -socket - 3.0, zt - 1.0), .6, dark), rod((0, -socket - 2.8, zt - 1.0), (-4.5, -socket - 3.6, zt - 2.8), .45, dark), ball(.7, dark, 10).move(-4.5, -socket - 3.6, zt - 2.8)]
    legs, feet = [], [V(front[0], front[1], 0), V(front[0], -front[1], 0), V(-rear, 0, 0)]
    for i, (p, q) in enumerate(zip((V(jx, jy, zj), V(jx, -jy, zj), V(-back, 0, zr)), feet)):
        k = i // 2
        base.append(drum(p, math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])), disc - .2, 1.9, M))
        legs.append([leg(p, q, r[k], M, kind[k], foot[k], size[k], fork, 1.9, disc, lever=lever[i], metal=dark, turned=(75, 105, -30)[i])])
        a.legs["leg%d" % i] = (p, q)
    a.mp = dict(head=head, base=base, leg0=legs[0], leg1=legs[1], leg2=legs[2])
    p, q = a.legs["leg2"]
    u = (q - p) / np.linalg.norm(q - p)
    n = V(-u[2], 0, u[0]) * (1 if u[0] > 0 else -1)             # up from the rear leg
    L = np.linalg.norm(q - p)
    if on_leg:
        lug = a.marks["lug"] - a.marks["trunnion"] + V(0, 0, H)
        R = math.hypot(lug[0], lug[2] - H)
        t = np.linspace(0, .95, 400)
        s = t[np.abs(np.linalg.norm((p + (q - p) * t[:, None]) * (1, 0, 1) - (0, 0, H), axis=1) - R - (2 if elev == "drum" else 0)).argmin()]
        c = p + (q - p) * s + n * (r[1] + 1.5)
        legs[2] += [stud(c - n * (r[1] + 1.5) - u * 3.4, u, [(0, 0), (0, r[1] + .3), (.6, r[1] + .75), (6.2, r[1] + .75), (6.8, r[1] + .3), (6.8, 0)], M), slab([(-2.4, slide), (-2.4, -slide), (-.4, -slide - .6), (2.4, -slide), (2.4, slide), (-.4, slide + .6)], -.5, .5, metal or M, .14, [[(-.7, slide * .86), (.7, slide * .86), (.7, -slide * .86), (-.7, -slide * .86)]], "z", r=.5).xf(np.stack([u, np.cross(n, u), n], 1)).move(c - n * .5)]
        f0 = 180 + math.degrees(math.atan2(H - lug[2], -lug[0]))
        f1 = 180 + math.degrees(math.atan2(H - c[2], -c[0]))
        if elev == "leg":
            head += [toothed((0, H), R + 1.5, R - 1.3, f0 - 3, f1 + 10, -.8, .8, metal or M, int(max(8, (f1 - f0 + 13) * .55)), b=.08), slab([(-3.0, -.2), (3.0, -.2), (2.6, 4.4), (-2.6, 4.4)], -2.6, 2.6, M, .3, r=.9).xf(np.stack([u, np.cross(n, u), n], 1)).move(c), wheel(c + n * 2.2 + (0, 5.4, 0), (0, 1, 0), wheel_, .5, 4, dark, 1.4), rod(c + n * 2.2 + (0, 2, 0), c + n * 2.2 + (0, 6, 0), .9, dark), rod(c + n * 2.2 - (0, 2, 0), c + n * 2.2 - (0, 4.6, 0), .9, dark), rod(c + n * 2.2 - (0, 4.2, 0), c + n * 5 - u * 4.5 - (0, 5.0, 0), .5, dark), ball(.85, dark, 10).move(c + n * 5 - u * 4.5 - (0, 5.0, 0))]
            a.marks["wheel"] = c + n * 2.2 + (0, 5.4, -H) + a.marks["trunnion"]
        else:
            b = c + n * 3.4
            d = (b - lug) / np.linalg.norm(b - lug)
            D = np.linalg.norm(b - lug)
            head += [slab([(-3.6, -.2), (3.6, -.2), (3.0, 2.4), (-3.0, 2.4)], -2.4, 2.4, M, .3, r=.7).xf(np.stack([u, np.cross(n, u), n], 1)).move(c), stud(b - (0, 5.2, 0), (0, 1, 0), [(0, 0), (0, 2.6), (.6, 3.5), (3.0, 3.5), (3.2, 4.3), (7.4, 4.3), (7.6, 3.5), (9.8, 3.5), (10.4, 2.6), (10.4, 0)], M), wheel(b + (0, 7.2, 0), (0, 1, 0), wheel_, .55, 4, dark, 1.4, handle=False), rod(b, b + (0, 7.6, 0), 1.0, dark),
                     stud(b + u * 3, u, [(0, 0), (0, 1.9), (9, 1.9), (9.6, 1.4), (12.5, 1.3), (12.5, 1.9), (14, 1.9), (14, 0)], metal or BRASS), thread(lug + d * .8, b - d * 3, .95, .8), stud(lug - d * .9, d, [(0, 0), (0, 1.3), (D * .28, 1.3), (D * .3, 1.0), (D * .3, 0)], dark), stud(lug + d * D * .42, d, [(0, 0), (0, 1.75), (D * .4, 1.75), (D * .4, 0)], M), rod(b - (0, 5.0, 0), b - (0, 7.4, 0), .8, dark), rod(b - (0, 7.0, 0), b - (0, 7.6, 0) + n * 5.5, .5, dark), ball(.85, dark, 10).move(b - (0, 7.6, 0) + n * 5.5)]
            a.marks["wheel"] = b + (0, 7.2, -H) + a.marks["trunnion"]
        a.kink = (float(np.linalg.norm((c - p) * (1, 0, 1))),)
    if braces:
        e = p + u * L * .66
        rods = [stud(e - u * 1.4, u, [(0, 0), (0, r[1] + .2), (.3, r[1] + .8), (2.6, r[1] + .8), (3, r[1] + .2), (3, 0)], dark)]
        for g, (h, f) in zip((1, -1), (a.legs["leg0"], a.legs["leg1"])):
            m = h + (f - h) * .87
            rods += [rod(e + (1, g * (r[1] + 1.0), 0), m, .5, M), stud(m - (0, g * .9, 0), (0, g, 0), [(0, 0), (0, 1.1), (1.8, 1.1), (1.8, 0)], dark), nut(e + (1, g * (r[1] + 1.1), 0), (0, g, 0), 1.3, dark)]
        a.mp["leg3"], a.legs["leg3"] = rods, None               # None: only seen while the mount stands
    if seat:
        c = p + u * L * (.6 if seat is True else seat)
        legs[2].append(saddle(c[0], c[2] + r[1] * .6, 8, metal=dark) + stud(c - u * 1.6, u, [(0, 0), (0, r[1] + .6), (3.2, r[1] + .6), (3.2, 0)], dark))
    if poles:                                                   # straight handles in the front feet, a fork behind
        for g, i in ((1, 0), (-1, 1)):
            f = feet[i] + V(.5, 0, size[0] * .9)
            legs[i] += [rod(f + (-3, 0, .4), f + (34, g * 2.0, 5.0), 1.5, M), swell([f + (22, g * 1.3, 3.4), f + (28, g * 1.65, 4.2), f + (35, g * 2.1, 5.1)], 4.0, 4.0, "walnut #3a2517", (0, 0, 1), 2, 14)]
        f = feet[2] + V(0, 0, size[1] * .9)
        legs[2] += [pipe([f + (2, 0, 0), f + (-9, 0, 1.5), f + (-13, 9, 2.4), f + (-17, 17, 3.2), f + (-30, 18, 5)], 1.3, M, 9, 24), pipe([f + (-9, 0, 1.5), f + (-13, -9, 2.4), f + (-17, -17, 3.2), f + (-30, -18, 5)], 1.3, M, 9, 20), *[swell([f + (-24, g * 17.5, 4.1), f + (-29, g * 18, 4.9), f + (-35, g * 18.4, 5.8)], 3.8, 3.8, "walnut #3a2517", (0, 0, 1), 2, 14) for g in (1, -1)]]
    a.pack = dict(down=(0, 0, -1), out=(-1, 0, 0), tilt=tilt)
    return a


def sledge(a, height=56.0, paint_="paint #565a49 wear=.6 dirt=.55 rough=.55", dark=BLUED, front=(58.0, 24.0), rear=92.0, half=13.0, pads="leather #4a3424 wear=.5 dirt=.5", straps=True):
    """German sledge mount 08: rails that end in curved runners, front legs held by drilled quadrants, cradle, elevating gear with two hand wheels, pads for the elbows"""
    M, H, h = paint_, height, half
    a.height = H
    P = V(5.0, 0, H - 13.0)                                     # joint of the front legs
    lug = a.marks["lug"] - a.marks["trunnion"] + V(0, 0, H)
    g = a.o["tw"] + .3
    head = [slab([(3.4, H + 1.6), (-3.4, H + 1.6), (-4.2, H - 1.6), (-3.0, H - 7.6), (3.0, H - 7.6), (4.4, H - 1.6)], s * g, s * (g + 1.1), M, .2, r=1.2) for s in (1, -1)]
    head += [stud((0, s * (g + 1.0), H), (0, s, 0), [(0, 0), (0, 2.5), (1.0, 2.5), (1.0, 1.5), (1.7, 1.4), (1.7, 0)], M) for s in (1, -1)] + [stud((0, 0, H - 11.0), (0, 0, 1), [(0, 0), (0, 5.8), (.8, 6.2), (2.6, 6.2), (3.4, 5.2), (3.8, 0)], M)]
    base = [stud((0, 0, H - 14.6), (0, 0, 1), [(0, 0), (0, 6.6), (3.5, 6.6), (3.5, 0)], M), blk(-3.4, 3.4, -h, h, H - 15.4, H - 11.8, M, .4, .8)]
    # elevating gear: post between the rails, double screw, wheel for the height and lever for the traverse
    zr = lambda x: np.interp(-x, (-8, 62, 78, rear), (H - 17.5, 13.0, 6.0, 2.2))
    gz = zr(lug[0])
    head += [thread((lug[0], 0, gz + 8), lug - (0, 0, .3), 1.05, .9), stud(lug + (0, 0, 1), (0, 0, -1), [(0, 0), (0, 1.2), (2.8, 1.3), (2.8, 0)], dark), stud((lug[0], 0, gz + 1.2), (0, 0, 1), [(0, 0), (0, 3.2), (5.6, 3.2), (6.2, 2.4), (9.6, 2.3), (9.6, 0)], M), wheel((lug[0], 0, gz + 11.4), (0, 0, 1), 9.0, .55, 4, dark, 1.6)]
    base += [slab([(lug[0] + 3.4, -h), (lug[0] + 3.4, h), (lug[0] - 3.4, h), (lug[0] - 3.4, -h)], gz - 1.0, gz + .9, M, .3, axis="z"), slab([(lug[0] + 1.3, -h + 2), (lug[0] + 1.3, h - 2), (lug[0] - 1.3, h - 2), (lug[0] - 1.3, -h + 2)], gz + .8, gz + 1.5, dark, .1, axis="z"), stud((lug[0], h + .4, gz + 1), (0, 1, 0), [(0, 0), (0, 2.6), (1.6, 2.6), (1.6, 1.2), (4.0, 1.1), (4.0, 0)], M), wheel((lug[0], h + 4.8, gz + 1), (0, 1, 0), 10.0, .6, 4, dark, 1.6, handle=False), stud((lug[0], h + 5.0, gz + 6), (0, 1, 0), [(0, 0), (0, .7), (1, 1.1), (3.6, 1.2), (4.4, .8), (4.4, 0)], WOOD)]
    a.marks["wheel"] = V(lug[0], h + 6, gz + 6 - H) + a.marks["trunnion"]
    legs = []
    for i, s in enumerate((1, -1)):
        y = s * h
        X = np.array([(8, y, H - 17.5), (-20, y, zr(-20)), (-45, y, zr(-45)), (-62, y, 13.0), (-73, y, 7.2), (-80, y, 3.8), (-rear + 5, y, 2.2), (-rear, y, 3.4), (-rear - 4, y, 6.8)])
        base += [tube(path(X, 40), 1.75, 12, M), strap(path(X[4:] - (0, 0, 1.6), 16), 4.6, .6, M + " wear=.95", (0, 0, 1))]      # rail and the sole of the runner
        quad = [toothed((P[0], P[2]), 15.0, 10.6, 128, 262, y - .55, y + .55, M, holes=11), slab([(P[0] - 13.6 * .62, P[2] + 13.6 * .74), (P[0] + 2.8, P[2] + 2.4), (P[0] + 2.8, P[2] - 2.4), (P[0] - 1.6, P[2] - 13.4), (P[0] - 3.8, P[2] - 12.2), (P[0] - 1.8, P[2]), (P[0] - 10.2, P[2] + 7.2)], y - .5, y + .5, M, .14, r=1.0)]
        base += quad + [stud((P[0], y - s * 1.4, P[2]), (0, s, 0), [(0, 0), (0, 3.4), (3.6, 3.4), (3.6, 0)], M), slab([(-19, zr(-19) - 1), (-14, zr(-14) - 1), (3.6, P[2] + 2), (-3, P[2] + 3.6)], y - .45, y + .45, M, .12, r=.8)]
        p, q = V(P[0], s * (h + 3.2), P[2]), V(front[0], s * front[1], 0)
        legs.append([leg(p, q, 1.75, M, "tube", "claw", 3.8, 12, 1.0, 3.0, lever=s, metal=dark, turned=70 if s > 0 else 110), rod(p + (q - p) * .22 + (0, s * 1.0, 0), p + (q - p) * .22 - (0, s * 3.6, 0), .8, dark)])
        a.legs["leg%d" % i] = (p, q)
        base += [swell([(-48, y, zr(-48) + 2.8), (-56, y, zr(-56) + 3.0), (-64, y, 12.4 + 3.2)], 6.4, 3.8, pads, (0, 0, 1), 3.0, 18, .6), *[stud((x, y, zr(x) - 2.0), V(-1, 0, -.4), [(0, 0), (0, 2.15), (1.4, 2.15), (1.4, 0)], dark) for x in (-46, -66)]]
        if straps:                                              # carrying straps
            base += [strap(path([(-30, y + s * 1.8, zr(-30)), (-33, y + s * 4.6, zr(-33) - 6), (-38, y + s * 4.2, zr(-38) - 8), (-43, y + s * 1.8, zr(-43))], 14), 2.6, .3, "leather #5a3b22 wear=.5 dirt=.4", (0, s, .3))]
    base += [rod((x, -h, zr(x)), (x, h, zr(x)), .95, M) for x in (-14, -45, -70)] + [rod((-rear - 3, -h - 1.2, 6.0), (-rear - 3, h + 1.2, 6.0), 1.0, M)]
    a.mp = dict(head=head, base=base, leg0=legs[0], leg1=legs[1])
    a.pack = dict(down=(-1, 0, -.28), out=(0, 0, 1), tilt=12)
    return a


def aamount(a, height=112.0, spread=58.0, r=1.9, paint_="paint #43492f wear=.6 dirt=.5 rough=.55", dark=BLUED, column=2.6, wheel_=10.0, cradle=True, low=.42, foot="disc", turn_=0.0):
    """high mount against aircraft: three long legs round a column, turning cradle with drilled quadrant. height: of the trunnion; low: where the legs meet the column (share of the height)"""
    M, H = paint_, height
    a.height = H
    zj = H - max(24.0, H * .24)
    lug = a.marks["lug"] - a.marks["trunnion"] + V(0, 0, H)
    g = a.o["tw"] + .2
    zt = H - 12.0
    head = [slab([(-8.5, zt + .3), (7.0, zt + .3), (8.0, zt + 3.4), (2.6, H + 1.0), (1.4, H + 2.4), (-1.4, H + 2.4), (-2.6, H + 1.0), (-12.5, zt + 6.5), (-12.5, zt + 3.0)], s * g, s * (g + .9), M, .16, [[(-3.4, zt + 3.2), (3.4, zt + 3.2), (0, H - 3.4)]], r=1.0) for s in (1, -1)]
    head += [stud((0, 0, zt - 2.6), (0, 0, 1), [(0, 0), (0, 5.4), (1.2, 5.8), (2.6, 5.8), (3.2, 4.6), (3.2, 0)], M), *[stud((0, s * (g + .8), H), (0, s, 0), [(0, 0), (0, 2.2), (.9, 2.2), (.9, 1.3), (1.6, 1.2), (1.6, 0)], M) for s in (1, -1)]]
    if cradle:
        R = 15.5
        head += [toothed((0, H), R, R - 3.0, 168, 268, -g + .3 + 2 * g - .35, g + .25, dark, 0, 9), wheel((-9.5, g + 5.0, zt + 4.6), (0, 1, 0), wheel_, .55, 4, dark, 1.6), rod((-9.5, -g - 1, zt + 4.6), (-9.5, g + 5.4, zt + 4.6), 1.0, dark), knob((-9.5, -g - .9, zt + 4.6), (0, -1, 0), 4.0, 2.0, dark, 16)]
        a.marks["wheel"] = V(-9.5, g + 5, zt + 4.6 - H) + a.marks["trunnion"]
    base = [turn([(zj - 10, 0), (zj - 10, column), (zt - 2.4, column), (zt - 2.4, 0)], M, axis="z"), lobed([(zj + 3.6, column + .4, .2), (zj + 1.6, column + .9, 1.6), (zj - .6, column + 1.0, 2.2), (zj - 2.8, column + .7, 1.2), (zj - 3.8, column + .3, .2)], [turn_ + t for t in (60, -60, 180)], 54, .36, M), stud((0, 0, zt - 6.5), (0, 0, 1), [(0, 0), (0, column + .8), (3.2, column + .8), (3.2, 0)], dark), rod((0, column, zt - 5), (0, column + 7.5, zt - 6.0), .5, dark), ball(.8, dark, 10).move(0, column + 7.5, zt - 6.0)]
    zs = zj - 9.0
    base += [stud((0, 0, zs - 1.6), (0, 0, 1), [(0, 0), (0, column + .9), (2.6, column + .9), (2.6, 0)], dark)]
    legs = []
    for i, t in enumerate((60, -60, 180)):
        t += turn_
        p, q = azim(column + 3.6, t, zj), azim(spread, t)
        base.append(drum(p, t, 2.2, 1.7, M))
        legs.append([leg(p, q, r, M, "tube", foot, 3.2, 11, 1.7, 2.4, metal=dark), stud(p + (q - p) * .5, q - p, [(0, 0), (0, r + .4), (4.4, r + .4), (5, r + .1), (5, 0)], dark)])
        c = p + (q - p) * .24
        base += [rod(azim(column + .6, t, zs - .4), c, .55, M)]
        a.legs["leg%d" % i] = (p, q)
    a.mp = dict(head=head, base=base, leg0=legs[0], leg1=legs[1], leg2=legs[2])
    a.pack = dict(down=(0, 0, -1), out=(-1, 0, 0), tilt=14)
    return a


def ringsight(x, z, r=9.0, stalk=8.0, mat=BLUED, y=0.0, rings_=2, foot=True):
    """round anti-aircraft sight with spokes, facing the gunner"""
    c = V(x, y, z + stalk + r)
    q = np.linspace(0, 2 * np.pi, 33)[:-1]
    p = [tube(np.stack([0 * q, k * np.cos(q), k * np.sin(q)], 1) + c, .22 if k < r else .3, 6, mat, closed=True) for k in [r * (i + 1) / rings_ for i in range(rings_)]]
    p += [rod(c + (0, r * .16 * math.cos(t), r * .16 * math.sin(t)), c + (0, r * math.cos(t), r * math.sin(t)), .17, mat, 6) for t in np.radians((45, 135, 225, 315))] + [tube(np.stack([0 * q, r * .16 * np.cos(q), r * .16 * np.sin(q)], 1) + c, .18, 5, mat, closed=True), rod((x, y, z), c - (0, 0, r), .5, mat)]
    return join(p + ([blk(x - 1.4, x + 1.4, y - 1.0, y + 1.0, z - .2, z + 1.4, mat, .12)] if foot else []))


def _bag(rng, L=46.0, W=24.0, T=12.0, cloth="canvas #8f8468 dirt=.6"):
    """one filled sandbag lying along Y round the origin, tied at one end"""
    n, m = 22, 20
    u = np.linspace(-1, 1, m)
    S, sd = [], rng.random(3) * 6
    for v in u:
        k = (1 - abs(v) ** 3.4) ** .42
        t = np.arange(n) * 2 * np.pi / n
        x, z = np.cos(t), np.sin(t)
        x, z = np.sign(x) * np.abs(x) ** .72 * W / 2 * (.35 + .65 * k), np.sign(z) * np.abs(z) ** .8 * T / 2 * k
        w = .5 * np.sin(3 * t + v * 5 + sd[0]) + .4 * np.sin(5 * t - v * 9 + sd[1])
        S.append(np.stack([x + w * .5, np.full(n, v * L / 2) + .5 * np.sin(2 * t + sd[2]), z + w * .35 * k], 1))
    p = loft(np.array(S), cloth)
    seam = tube(np.stack([np.full(24, W * .40) + 0 * u[0], np.linspace(-L * .42, L * .42, 24), .25 * np.sin(np.linspace(0, 60, 24))], 1), .22, 5, "rope #9a8c6c")
    ear = loft(np.stack([np.stack([np.cos(q := np.arange(12) * np.pi / 6) * a, np.full(12, L / 2 - 1.0 + d), np.sin(q) * b], 1) for a, b, d in ((3.2, 1.8, 0), (2.0, 1.4, 1.5), (3.6, 1.0, 3.6), (4.6, .5, 5.2))]), cloth)
    return p + seam + ear


def parapet(top=42.0, wide=96.0, deep=30.0, kind="sandbags", seed=3, x=0.0, cloth="canvas #8f8468 dirt=.6", mat=None):
    """low wall to rest a light gun on, standing across the bore at x: sandbags, stones, logs, earth, snow"""
    rng, out = np.random.default_rng(seed), []
    if kind == "sandbags":
        T = 11.5
        n = max(1, int(round(top / (T * .86))))
        h = top / n
        for i in range(n):
            f = 1 - .10 * i
            m = max(1, int(round(wide * f / 41)))
            for j in range(m):
                y = (j - (m - 1) / 2 + (.5 if i % 2 and m > 1 else 0) * (.5 if m > 2 else 0)) * 41
                for d in ((-.5, .5) if i < n - 1 and deep > 26 else (0,)):
                    b = _bag(rng, 45, 25, h * 1.24, cloth).rot("x", rng.uniform(-3, 3)).rot("z", rng.uniform(-5, 5) + (0 if rng.random() < .5 else 180))
                    out.append(b.bend(lambda v: v - np.c_[0 * v[:, 0], 0 * v[:, 0], np.clip(1 - np.abs(v[:, 1]) / 9, 0, 1) * .8 * np.sign(v[:, 2]) * -.3]).move(x + d * 21 + rng.uniform(-1, 1), y + rng.uniform(-1, 1), (i + .5) * h))
    elif kind == "logs":
        z, r = 0.0, 7.0
        while z < top - 3:
            q = min(r, (top - z) / 2)
            t = np.linspace(-1, 1, 14)
            s = sweep(np.stack([x + .8 * np.sin(t * 2 + z), t * wide / 2, z + q + .5 * np.sin(t * 3 + z)], 1), ring(18, 1.0) * (1 + .05 * np.sin(np.arange(18) * 2.7))[:, None], mat or "wood #5b4a34 wear=.2 dirt=.6 scale=1.5", scale=q * (1 + .04 * np.sin(t * 7 + z)))
            out += [s, *[cyl(q * .93, .5, 18, "wood #a88d62 wear=.2", "y").move(x + .8 * np.sin(e * 2 + z), e * wide / 2 - (.45 if e < 0 else .05), z + q + .5 * np.sin(e * 3 + z)) for e in (-1, 1)]]
            z += 2 * q * .97
        out += [rod((x + g * 9, e * wide * .32, -8), (x + g * 8.5, e * wide * .32, top + 5), 2.6, mat or "wood #5b4a34 wear=.2 dirt=.6 scale=1.5", 12) for g in (1, -1) for e in (-1, 1)]
    else:
        from .sdf import Sculpt
        if kind == "stones":
            z = 0.0
            while z < top - 1:
                h = min(rng.uniform(10, 15), top - z) if top - z > 6 else top - z
                y = -wide * (.5 - .12 * z / top)
                while y < wide * (.5 - .12 * z / top):
                    w = rng.uniform(14, 26)
                    n = 26
                    d = rng.standard_normal((n, 3))
                    d /= np.linalg.norm(d, axis=1, keepdims=True)
                    q = ball(1, mat or "stone #8a8478 dirt=.5", 14)
                    v = q.v
                    c = rng.uniform(.72, 1.0, n)
                    k = 1 / np.maximum((v @ d.T) / c, 1e-3).max(1)
                    q.v = v * np.minimum(k, 1.15)[:, None] * (deep * .5 * rng.uniform(.8, 1.0), w * .56, h * .62)
                    out.append(q.rot("z", rng.uniform(-12, 12)).move(x + rng.uniform(-2, 2), y + w / 2, z + h / 2))
                    y += w * .96
                z += h * .92
        else:                                                   # a bank of earth or snow
            n, m = 40, 22
            Y, U = np.linspace(-1, 1, n), np.linspace(-1, 1, m)
            P = np.zeros((n, m, 3))
            for i, y in enumerate(Y):
                k = (1 - abs(y) ** 3) ** .7
                w = 1.3 * np.sin(y * 7 + 1) + .9 * np.sin(y * 13 + 4)
                P[i] = np.stack([x + U * deep * (.55 + .75 * (1 - np.cos(U * 1.57)) ** .6) * (.8 + .2 * k) + w * .8, np.full(m, y * wide * .62), np.maximum(-1, (top + w * .7) * k * np.clip(np.cos(U * 1.57), 0, 1) ** .55 + .8 * np.sin(U * 9 + y * 11) * np.cos(U * 1.57)) - .3], 1)
            out.append(grid(P, mat=mat or ("plain #e9eef2 rough=.7 bumpy=.5" if kind == "snow" else "plain #6a5437 rough=.95 bumpy=1.2 var=.4"), flip=False))
    return join(out)


def rest(a, height=58.0, kind="sandbags", **k):
    """a light gun with its bipod on a low wall; height: of the bipod's joint above the ground"""
    a.height = height
    foot = a.marks["trunnion"][2] - a.marks["foot"][2]
    fx = a.marks["foot"][0] - a.marks["trunnion"][0]
    a.mp = dict(base=[parapet(height - foot + .6, kind=kind, x=fx, **k)])
    a.pack = None                                               # nobody carries it: it is only there while the gun stands on it
    return a


def bipod(a, x, z, length=30.0, spread=15.0, r=.75, mat=BLUED, lean=8.0, foot="spade", collar=2.2, swivel=True, fold=None, kind="tube", size=2.2, plate=1.3, sleeves=True, to="bipod"):
    """two legs hanging from the point (x, 0, z) of a light gun. lean: how far the feet stand in front of the joint (cm); fold: "back" or "front" lays them along the gun. Sets the marks foot and trunnion"""
    if collar:
        a.add(turn([(x - 1.6, 0), (x - 1.6, collar), (x + 1.6, collar), (x + 1.6, 0)], mat, z=z + collar * .9), blk(x - 1.3, x + 1.3, -1.5, 1.5, z - 1.4, z + .6, mat, .2, .4), to=to)
    d = V(lean, 0, -math.sqrt(max(1, length ** 2 - lean ** 2 - spread ** 2)))
    for s in (1, -1):
        p = V(x, s * 1.5, z - .6)
        q = V(x, 0, z) + d + V(0, s * spread, 0)
        if fold:
            q = V(x + (length if fold == "front" else -length), s * 2.6, z - 1.8)
        u = (q - p) / np.linalg.norm(q - p)
        L = np.linalg.norm(q - p)
        b = [stud(p - V(0, s * .5, 0), (0, s, 0), [(0, 0), (0, plate), (1.2, plate), (1.2, plate * .5), (1.6, plate * .5), (1.6, 0)], mat)]
        if kind == "tube":
            b += [rod(p + u * .8, p + u * (L * (.62 if sleeves else 1) - .4), r * (1.25 if sleeves else 1), mat)] + ([rod(p + u * L * .58, q - u * .8, r * .85, mat), stud(p + u * L * .55, u, [(0, 0), (0, r * 1.6), (2.4, r * 1.6), (2.4, 0)], mat), rod(p + u * (L * .55 + 1.2) + (0, s * r, 0), p + u * (L * .55 + 1.2) + (0, s * (r + 2.0), 0), .4, mat)] if sleeves else [])
        else:                                                   # pressed steel: open channel
            t = .16
            o = [(-r, -r), (-r + t, -r), (-r + t, r - t), (r - t, r - t), (r - t, -r), (r, -r), (r, r), (-r, r)]
            b.append(sweep([p + u * .4, p + u * L * .5, q - u * .6], o, mat, up=(1, 0, 0), smooth=False, scale=[1, .95, .8]))
        if foot == "spade":
            b += [slab([(-size, -size * .55), (size * .9, -size * .7), (size * .9, size * .7), (-size, size * .55)], -.1, .4, mat, .08, axis="z", r=.5).move(*q), slab([(-size * .2, .2), (size * .75, .2), (size * .2, size * 1.1), (-size * .2, size * .9)], -.25, .25, mat, .06, r=.3).move(*q), rod(q + (0, 0, .2), q - (-.3, 0, size * .55), .3, mat, r2=.08)]
        elif foot == "spike":
            b += [rod(q - u * 1.4, q + u * 2.6, r * .8, mat, r2=.1), slab([(-size * .6, -size * .6), (size * .6, -size * .6), (size * .6, size * .6), (-size * .6, size * .6)], .4, .8, mat, .08, axis="z", r=.4).move(*q)]
        else:
            b += [stud(q + (0, 0, .9), (0, 0, -1), [(0, 0), (0, r), (.5, size * .7), (1.0, size * .75), (1.1, 0)], mat)]
        a.add(*b, to=to)
    a.mark(foot=(x + d[0], 0, z + d[2]), trunnion=(x, 0, z), lug=(x - 20, 0, z))
    a.o.setdefault("tw", 1.5)
    return a


def _t2(**o):
    return lambda a, **k: tripod2(a, **{**o, **k})


GREEN, GREY = "paint #4b5230 wear=.6 dirt=.5 rough=.55", "paint #63675d wear=.6 dirt=.45 rough=.5"
MOUNTS = dict(mk4=mk4, sokolov=sokolov, sledge=sledge, aa=aamount, rest=rest, m3=tripod3, m2=lambda a, **k: tripod3(a, **{"height": 36.0, "front": 34.0, "rear": (78.0, 30.0), "r": 1.35, "joint": 6.5, "foot": "disc", "size": 2.4, "sleeve": False, **k}),
              m1917=_t2(height=60, front=(44, 32), rear=80, joint=(5.5, 6), drop=19, r=(1.75, 1.9), size=(3.0, 3.4), paint_="paint #4a4a30 wear=.6 dirt=.5 rough=.55", elev="arc", foot=("spade", "spade"), wheel_=7),
              hotchkiss=_t2(height=68, front=(40, 34), rear=62, joint=(5.5, 6.5), back=7.5, drop=24, r=(2.0, 2.2), size=(3.6, 4.2), paint_=GREEN, foot=("spade", "spade"), elev="arm", sink=13, wheel_=9, socket=4.6),
              schwarzlose=_t2(height=60, front=(30, 27), rear=84, joint=(3.5, 5.4), back=5.5, drop=15, r=(2.0, 2.1), size=(3.6, 4.0), paint_=GREY, elev="leg", braces=True, foot=("disc", "spade"), wheel_=7.5, socket=3.8),
              dreifuss=_t2(height=66, front=(36, 30), rear=82, joint=(3.5, 6), back=6.0, drop=14.5, r=(1.9, 2.3), kind=("box", "tube"), size=(3.6, 4.4), paint_="paint #2f3230 wear=.65 dirt=.4 rough=.45", elev="drum", foot=("claw", "claw"), wheel_=8, metal="oldbronze wear=.5"),
              colt=_t2(height=72, front=(42, 32), rear=84, joint=(5, 6), drop=20, r=(1.5, 1.8), size=(3.0, 3.4), paint_="paint #33352f wear=.55 dirt=.4 rough=.45", elev="arc", metal="oldbronze wear=.5", seat=.58, foot=("disc", "disc"), sink=11),
              type92=_t2(height=56, front=(44, 36), rear=66, joint=(6, 7), back=8, drop=19, r=(2.3, 2.6), kind=("box", "box"), size=(4.2, 4.6), paint_="paint #4a4a2c wear=.6 dirt=.5 rough=.5", foot=("spade", "spade"), elev="arm", sink=8, wheel_=9, socket=5.0, disc=3.1),
              zb53=_t2(height=52, front=(40, 34), rear=82, joint=(6, 7), back=9, drop=17, r=(1.8, 2.1), size=(3.4, 3.8), paint_="paint #6b6240 wear=.65 dirt=.45 rough=.45", foot=("spade", "spade"), elev="arc", sink=7, wheel_=7, socket=4.4),
              alfa=_t2(height=58, front=(42, 33), rear=80, joint=(5.5, 6.2), drop=18, r=(1.8, 2.0), size=(3.2, 3.8), paint_="paint #4a4f3a wear=.55 dirt=.45 rough=.5", foot=("spade", "spade"), elev="arm", sink=9),
              dshk=_t2(height=70, front=(56, 46), rear=88, joint=(7, 8), back=10, drop=24, r=(2.4, 2.6), size=(4.4, 5.0), paint_="paint #3c4630 wear=.6 dirt=.5 rough=.5", foot=("spade", "spade"), elev="arc", sink=9, wheel_=10, socket=6.0, disc=3.3, fork=14, belly=3.0))


def mount(a, kind, **k):
    """puts a gun on a mount (see MOUNTS)"""
    MOUNTS[kind](a, **k)
    return a


STANDARD = dict(vickers="mk4", maxim="sokolov", mg08="sledge", type24="dreifuss", m2="m3", m1919="m2", m1917="m1917", hotchkiss="hotchkiss", schwarzlose="schwarzlose", colt95="colt", type92="type92", zb53="zb53", alfa44="alfa", dshk="dshk")
GUNS = dict(vickers=vickers, maxim=maxim, mg08=lambda a, **k: maxim(a, **{"style": "08", **k}), type24=lambda a, **k: maxim(a, **{"style": "24", **k}),
            m1917=lambda a, **k: browning(a, "m1917", **k), m1919=browning, m2=m2hb, hotchkiss=hotchkiss, type92=type92, schwarzlose=schwarzlose, colt95=colt95, zb53=zb53, dshk=dshk, alfa44=alfa44, bren=brno, bren2=lambda a, **k: brno(a, **{"kind": "mk2", **k}), zb26=lambda a, **k: brno(a, **{"kind": "zb26", **k}), zb30=lambda a, **k: brno(a, **{"kind": "zb30", **k}), madsen=madsen, mendoza=mendoza,
            boys=boys, ptrs=ptrs, ptrd=ptrd, tankgewehr=tankgewehr, piat=piat, bazooka=bazooka, m1a1=lambda a, **k: bazooka(a, **{"kind": "m1a1", **k}), m9=lambda a, **k: bazooka(a, **{"kind": "m9", **k}), vietbazooka=lambda a, **k: bazooka(a, **{"kind": "viet", **k}),
            m18=recoilless, m20=lambda a, **k: recoilless(a, **{"kind": "m20", **k}), m40=lambda a, **k: recoilless(a, **{"kind": "m40", **k}), skz=lambda a, **k: recoilless(a, **{"kind": "skz", **k}), oerlikon=oerlikon)


def make(name, on=None, **k):
    """an Arm: make("vickers", on="mk4", fluted=False). on: the mount (a name, or a dict with kind= and its options); other options are those of the gun's own function"""
    a = Arm(name)
    GUNS[name](a, **k)
    a.marks = {n: V(*m) for n, m in a.marks.items()}
    a.marks.setdefault("bar", V(a.marks["carry"][0], 0, a.marks["top"][2] + 5.5))
    if "lug" not in a.marks:
        a.marks["lug"] = a.marks["trunnion"] - V(20, 0, 0)
    a.marks.setdefault("fore", V(4, a.marks["muzzle"][0] - 22, a.marks["under"][2]))       # where a left hand can support the gun: from x to x, height of its underside
    if on:
        on = dict(kind=on) if isinstance(on, str) else dict(on)
        mount(a, **on)
    return a


# ================================================================ the game's rigs
# Poses are numpy arrays (frames, 4, 4) of world matrices. The game's animation is read again, some bones get new places, and the keys of these bones are written anew.
@functools.lru_cache(48)
def _tracks(anim):
    """{bone: local matrices of every frame} of a game animation"""
    import civrig, gr2
    a = gr2.GR2(open(civrig.anim_file(anim), "rb").read()).root["Animations"][0]
    n = max(1, int(round(a["Duration"] * civrig.FPS)))
    times, ts, out = np.arange(n + 1) / civrig.FPS, a["TimeStep"], {}
    for t in a["TrackGroups"][0]["TransformTracks"]:
        q = gr2.sample(civrig.fix(t["OrientationCurve"], ts), times, 4, (0, 0, 0, 1), quat=True)
        s = gr2.sample(civrig.fix(t["ScaleShearCurve"], ts), times, 9, (1, 0, 0, 0, 1, 0, 0, 0, 1))
        m = np.zeros((n + 1, 4, 4))
        m[:, 3, 3] = 1
        m[:, :3, 3] = gr2.sample(civrig.fix(t["PositionCurve"], ts), times, 3, (0, 0, 0))
        m[:, :3, :3] = _qm(q) @ np.swapaxes(s.reshape(-1, 3, 3), 1, 2)
        out[t["Name"]] = m
    return out


def _qm(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _axes(x, hint):
    """rotation matrices whose x column is x and whose z column lies near hint"""
    x = _unit(x)
    y = _unit(np.cross(hint, x))
    return np.stack([x, y, np.cross(x, y)], -1)


def _mix(A, B, w):
    """between two sets of matrices (w = 1: B); rotations stay rotations"""
    w = np.asarray(w, float).reshape(-1, 1, 1)
    M = A * (1 - w) + B * w
    u, _, v = np.linalg.svd(M[..., :3, :3])
    R = u @ v
    R = np.where(np.linalg.det(R)[:, None, None] < 0, B[..., :3, :3] if np.ndim(B) == 3 else B[:3, :3], R)
    keep = np.linalg.norm(M[..., :3, 0], axis=-1)[:, None, None] < .3          # shrunken pieces stay small
    M[..., :3, :3] = np.where(keep, M[..., :3, :3], R)
    return M


def _step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def shift(x, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def turned(axis, deg, about=(0, 0, 0)):
    """4x4 rotation about a point; deg may be one number per frame"""
    a = np.radians(np.atleast_1d(np.asarray(deg, float)))
    x, y, z = _unit(np.asarray(dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1)).get(axis, axis) if isinstance(axis, str) else axis, float))
    q = np.stack([x * np.sin(a / 2), y * np.sin(a / 2), z * np.sin(a / 2), np.cos(a / 2)], -1)
    m = np.zeros((len(a), 4, 4))
    m[:, 3, 3] = 1
    m[:, :3, :3] = _qm(q)
    m[:, :3, 3] = np.asarray(about, float) - m[:, :3, :3] @ np.asarray(about, float)
    return m if np.ndim(deg) else m[0]


class Stage:
    """all bones of a figure during one game animation: s.get(bone) world matrices, s.put(bone, W) new ones (children follow), s.arm() lays a hand on a point"""
    GRASP = {"MachineGun": (.85, -.2, .3), "AT_Crew": (1.30, -.34, .2)}

    def __init__(s, f, anim):
        s.f, s.names, s.par = f, f.names, list(f.sk["parent"])
        T = _tracks(anim)
        old = np.array(f.sk["local"], float)
        W = np.array(f.sk["world"], float)
        new = np.stack([W[i] if p < 0 else np.linalg.inv(W[p]) @ W[i] for i, p in enumerate(s.par)])
        s.new, s.rest = new, W
        s.n = max(len(m) for m in T.values())
        s.L = np.stack([np.repeat(new[i][None], s.n, 0) if b not in T else new[i] @ np.linalg.inv(old[i]) @ T[b] for i, b in enumerate(s.names)], 0)
        s.raw = np.stack([np.repeat(old[i][None], s.n, 0) if b not in T else T[b] for i, b in enumerate(s.names)], 0)
        s.done, s.t = {}, np.arange(s.n)
        s._walk()
        s.raw = s._chain(s.raw)
        s.kind = "AT_Crew" if f.rig_name.startswith("AT") else "MachineGun"

    def _chain(s, L):
        W = np.zeros_like(L)
        for i, p in enumerate(s.par):
            W[i] = L[i] if p < 0 else W[p] @ L[i]
        return W

    def _walk(s):
        s.W = np.zeros_like(s.L)
        for i, p in enumerate(s.par):
            b = s.names[i]
            if b in s.done:
                s.W[i] = s.done[b]
                s.L[i] = s.W[i] if p < 0 else np.linalg.inv(s.W[p]) @ s.W[i]
            else:
                s.W[i] = s.L[i] if p < 0 else s.W[p] @ s.L[i]

    def get(s, bone):
        return s.W[s.names.index(bone)]

    def orig(s, bone):
        """where the game itself has the bone (before any new rest places)"""
        return s.raw[s.names.index(bone)]

    def put(s, bone, W, walk=True):
        s.done[bone] = np.broadcast_to(np.asarray(W, float), (s.n, 4, 4)).copy()
        if walk:
            s._walk()

    def move(s, bone, D, walk=True):
        """gives a bone the motion D (away from its rest place)"""
        s.put(bone, np.broadcast_to(np.asarray(D, float), (s.n, 4, 4)) @ s.rest[s.names.index(bone)], walk)

    def grasp(s, side):
        """centre of the closed fist in the space of the hand bone"""
        x, y, z = s.GRASP[s.kind]
        return V(x, y, -z if side == "R" else z)

    def fist(s, side, c, axis, fore, turn_=0.0):
        """hand matrices that hold a bar through c along axis (the way the thumb points); fore: direction of the forearm"""
        a = _unit(np.broadcast_to(np.asarray(axis, float), (s.n, 3)))
        z = -a if side == "R" else a
        x = _unit(fore - (fore * a).sum(-1, keepdims=True) * a)
        if turn_:
            t = math.radians(turn_) * (1 if side == "R" else -1)
            x = x * math.cos(t) + np.cross(a, x) * math.sin(t)
        M = np.zeros((s.n, 4, 4))
        M[:, 3, 3] = 1
        M[:, :3, :3] = np.stack([x, np.cross(z, x), z], -1)
        M[:, :3, 3] = np.asarray(c, float) - np.einsum("nij,j->ni", M[:, :3, :3], s.grasp(side))
        return M

    def arm(s, side, hand, w=1.0, fingers=None, fw=None):
        """bends an arm so that the hand bone gets the matrices hand (or a function of the forearm direction), blended by w. Returns how far the hand misses (units)"""
        w = np.broadcast_to(np.asarray(w, float), (s.n,)).copy()
        A, F, H = s.get(side + "Arm").copy(), s.get(side + "Forearm").copy(), s.get(side + "Hand").copy()
        S, E, P = A[:, :3, 3], F[:, :3, 3], H[:, :3, 3]
        a, b = np.linalg.norm(E - S, axis=1), np.linalg.norm(P - E, axis=1)
        e1 = E
        for _ in range(4 if callable(hand) else 1):
            G = hand(_unit(P - e1) if _ == 0 else _unit(T - e1)) if callable(hand) else np.broadcast_to(hand, (s.n, 4, 4))
            M = _mix(H, G, w)
            T = M[:, :3, 3]
            v = T - S
            d = np.linalg.norm(v, axis=1)
            u = v / d[:, None]
            dd = np.clip(d, np.abs(a - b) + 1e-3, (a + b) * .999)
            p = E - S
            p = p - (p * u).sum(1, keepdims=True) * u
            p = np.where(np.linalg.norm(p, axis=1, keepdims=True) < .15, p + V(0, 0, -.2), p)
            p = _unit(p - (p * u).sum(1, keepdims=True) * u)
            x = (a * a - b * b + dd * dd) / (2 * dd)
            e1 = S + u * x[:, None] + p * np.sqrt(np.maximum(a * a - x * x, 0))[:, None]
        T1 = S + u * dd[:, None]
        n0 = np.cross(E - S, P - E)
        n0 = np.where(np.linalg.norm(n0, axis=1, keepdims=True) < .05, np.cross(E - S, V(0, 0, 1)), n0)
        n1 = np.cross(e1 - S, T1 - e1)
        n1 = np.where(np.linalg.norm(n1, axis=1, keepdims=True) < .05, n0, n1)
        R1 = _axes(e1 - S, n1) @ np.swapaxes(_axes(E - S, n0), 1, 2)
        R2 = _axes(T1 - e1, n1) @ np.swapaxes(_axes(P - E, n0), 1, 2)
        A[:, :3, :3], F[:, :3, :3], F[:, :3, 3] = R1 @ A[:, :3, :3], R2 @ F[:, :3, :3], e1
        M[:, :3, 3] = T1
        s.put(side + "Arm", A, False), s.put(side + "Forearm", F, False), s.put(side + "Hand", M)
        if fingers is not None:
            s.fingers(side, fingers, w if fw is None else fw)
        return np.linalg.norm(T - T1, axis=1)

    def fingers(s, side, pose, w=1.0):
        """pose: name in HANDS, or {finger bone without its side: local rotation}"""
        w = np.broadcast_to(np.asarray(w, float), (s.n,))
        pose = hand_pose(pose, side) if isinstance(pose, str) else pose
        for k, R in pose.items():
            i = s.names.index(side + "Finger" + k)
            L = np.repeat(s.new[i][None], s.n, 0)
            L[:, :3, :3] = R
            s.L[i] = _mix(s.L[i], L, w)
            s.done.pop(side + "Finger" + k, None)
            s.touched = getattr(s, "touched", set()) | {side + "Finger" + k}
        s._walk()

    def bake(s, act):
        """writes the keys of all changed bones into the action"""
        import civrig
        from mathutils import Matrix
        ob, bag = s.f.arm, None
        for layer in act.layers:
            for st in layer.strips:
                bag = st.channelbag(ob.animation_data.action_slot)
        C, CI = np.array(civrig.C), np.array(civrig.CI)
        todo = list(s.done) + [b for b in getattr(s, "touched", ()) if b not in s.done]
        hands = any("Hand" in b for b in s.done)
        for fc in [fc for fc in bag.fcurves if fc.data_path.split('"')[1] in todo or (hands and "ForearmTwist" in fc.data_path)]:
            bag.fcurves.remove(fc)
        fr = np.arange(s.n, dtype=float)
        for b in todo:
            ob.pose.bones[b].rotation_mode = "QUATERNION"
            i = s.names.index(b)
            B = CI @ np.linalg.inv(s.new[i]) @ s.L[i] @ C
            loc = B[:, :3, 3]
            sc = np.linalg.norm(B[:, :3, :3], axis=1)
            Q = np.array([Matrix((m[:3, :3] / np.maximum(k, 1e-9)).tolist()).to_quaternion()[:] for m, k in zip(B, sc)])
            for k in range(1, len(Q)):
                if Q[k] @ Q[k - 1] < 0:
                    Q[k] = -Q[k]
            for prop, v in (("location", loc), ("rotation_quaternion", Q), ("scale", sc)):
                if prop == "scale" and np.allclose(v, 1, atol=1e-3):
                    continue
                still = np.ptp(v, axis=0).max() < 1e-5
                for c in range(v.shape[1]):
                    fc = bag.fcurves.new('pose.bones["%s"].%s' % (b, prop), index=c, group_name=b)
                    m = 1 if still else s.n
                    fc.keyframe_points.add(m)
                    co = np.empty(2 * m)
                    co[0::2], co[1::2] = fr[:m], v[:m, c]
                    fc.keyframe_points.foreach_set("co", co)
                    fc.keyframe_points.foreach_set("interpolation", [1] * m)
                    fc.update()
        if hands:
            civrig.twist(ob, bag, fr, list(ob["civ_names"]), np.array(ob["civ_local"]).reshape(-1, 4, 4))


HANDS = dict(fist=("MachineGun_Gunner_Armor", "MachineGun_Gunner_SetupTriKnee", 62, "R"), pistol=("MachineGun_Gunner_Armor", "MachineGun_Gunner_Combat", 0, "R"),
             palm=("MachineGun_Gunner_Armor", "MachineGun_Gunner_Combat", 0, "L"), flat=None)


@functools.lru_cache(16)
def hand_pose(name, side="R"):
    """local rotations of the fingers: fist (round a grip), pistol (first finger on the trigger), palm (supports from below), flat"""
    from .figure import rig
    sk = rig("MachineGun_Gunner_Armor")["skeletons"][0]
    src = HANDS[name]
    out = {}
    for k in ("11", "12", "13", "21", "22", "31", "32"):
        s0 = src[3] if src else side
        b = s0 + "Finger" + k
        m = _tracks(src[1])[b][src[2]][:3, :3] if src else np.array(sk["local"][sk["names"].index(b)])[:3, :3]
        if s0 != side:
            Z = np.diag((1, 1, -1))
            m = Z @ m @ Z
        out[k] = m
    return out


def refit(f, change):
    """the figure plays every animation as the game has it, then change(stage, name of the animation) may move bones"""
    old = f.play

    def play(anim, start=0, name=None):
        act, n = old(anim, start, name)
        st = Stage(f, anim)
        change(st, anim)
        if st.done or getattr(st, "touched", None):
            st.bake(act)
        return act, n
    f.play = play
    return f


def reseat(f, places):
    """new rest matrices for bones that carry only things of ours: {bone: 4x4 or (x, y, z)}"""
    sk = dict(f.sk)
    W = np.array(sk["world"], float)
    for b, m in places.items():
        i = f.names.index(b)
        if np.shape(m) == (4, 4):
            W[i] = m
        else:
            W[i, :3, 3], W[i, :3, :3] = m, np.eye(3)
    sk["world"] = W
    f.sk = sk
    return f


LEGBONES = ("FrontPivot", "LeftLeg", "RightLeg", "FrontLeg")
STAND = V(6.613, -1.186, 0)                                     # where the mount stands in SetupTriKnee, seen from the place of its rest pose
BACK = V((2.5, -1.35), (0, -1.55), (-.8, -1.55), (-1.6, -1.6), (-2.4, -2.0), (-3.2, -2.9), (-4.8, -3.0), (-7, -3.0))      # the loader's back in the space of BackConstraint: (x, z)


def _packed(a, pin, gap):
    """folded mount on the loader's back: matrix from the stand to BackConstraint, and the motion of every leg when folded"""
    P = a.pack
    if P is None:
        return np.eye(4), {}
    dn, out = _unit(V(*P.get("down", (0, 0, -1)))), V(*P.get("out", (-1, 0, 0)))
    out = _unit(out - (out @ dn) * dn)
    t = math.radians(P.get("tilt", 14))
    d, o = V(-math.cos(t), 0, -math.sin(t)), V(-math.sin(t), 0, math.cos(t))
    R = np.stack([d, np.cross(o, d), o], 1) @ np.stack([dn, np.cross(out, dn), out], 1).T
    folds, pts = {}, [np.concatenate([q.v for k in ("head", "base") for q in a.mp.get(k, [])]) * CM]
    for k, (h, f) in ((k, x) for k, x in a.legs.items() if x is not None):
        u = _unit(V(*f) - V(*h))
        ax = np.cross(u, dn)
        ang = math.degrees(math.atan2(np.linalg.norm(ax), u @ dn))
        folds[k] = (ax if np.linalg.norm(ax) > 1e-6 else V(0, 1, 0), ang, V(*h) * CM + pin)
        m = turned(folds[k][0], ang, V(*h) * CM)
        pts.append(np.concatenate([q.v for q in a.mp[k]]) * CM @ m[:3, :3].T + m[:3, 3])
    v = np.concatenate(pts) @ R.T
    tx = P.get("top", 2.0) - v[:, 0].max()
    near = np.abs(v[:, 1]) < 1.7
    tz = (np.interp(-(v[near, 0] + tx), -BACK[:, 0], BACK[:, 1]) - v[near, 2]).max() + gap + P.get("gap", 0)
    K = np.eye(4)
    K[:3, :3], K[:3, 3] = R, (tx, P.get("side", 0), tz)
    return K @ shift(*-pin), folds


def _scaled(c, k):
    """shrinks round the point c: k per frame"""
    k = np.maximum(np.atleast_1d(np.asarray(k, float)), .004)
    m = np.zeros((len(k), 4, 4))
    m[:, 3, 3] = 1
    for i in range(3):
        m[:, i, i] = k
    m[:, :3, 3] = np.asarray(c, float) * (1 - k)[:, None]
    return m


class Crew:
    """the numbers that place a gun, its mount, belts and boxes on the machine-gun rig (made by crew())"""

    def __init__(c, gunner, loader, a, gap=.12, hold=None):
        c.g, c.l, c.a = gunner, loader, a
        tr, gr = a.marks["trunnion"], a.marks["grip_r"]
        c.reach = (tr[0] - gr[0]) * CM
        c.pin = V(1.48 - max(0.0, 4.71 - c.reach), 0, 0)        # the pintle: so far back that the grips come into the gunner's fists
        c.H = V(0, 0, a.height * CM)
        c.at0 = shift(*(c.pin + c.H - tr * CM))                 # gun space (units) -> stand
        c.K, c.folds = _packed(a, c.pin, gap)
        c.belts, c.left, c.right, c.box = [], None, None, None
        c.boxdrop = 0.0

    def spot(c, p):
        """a point given in the gun's space (cm) in the stand's space (units)"""
        return (c.at0 @ np.append(V(*p) * CM, 1))[:3]

    def state(c, st, anim):
        """what the game does in every frame: gun G, pod B, weights, yaw and pitch"""
        q = lambda b: st.orig(b)
        G, B, C, F = q("MG42_jnt"), q("BackConstraint"), q("CompactPivot"), q("FrontPivot")
        rel = np.linalg.inv(B) @ F
        fold = np.degrees(np.arctan2(rel[:, 0, 2], rel[:, 0, 0]))
        c.up = 1 - _step(np.where(fold < 40, 160, fold), 56, 118)
        tip = np.einsum("nij,j->ni", G, V(4.36, 0, .05, 1))[:, :3]
        c.ug = 1 - _step(np.linalg.norm(tip - B[:, :3, 3], axis=1), .35, 3.0)
        D = shift(*STAND)
        if "Air" in anim:
            c.up, c.ug = c.up * 0 + 1.0, c.ug * 0 + 1.0
            D = shift(*(B[0, :3, 3] * (1, 1, 0) - V(1.49, 0, 0)))
        c.gone = (G[:, 2, 3] < -20).astype(float)
        c.D, c.G, c.B = D, G, B
        c.yaw = np.degrees(np.arctan2(G[:, 1, 0], G[:, 0, 0])) * _step(c.ug, .6, 1)
        c.pitch = np.degrees(np.arcsin(np.clip(G[:, 2, 0], -1, 1))) * _step(c.ug, .6, 1)
        x = np.einsum("ni,ni->n", G[:, :3, 0], G[:, :3, 3])
        c.kick = (x - np.convolve(np.pad(x, 4, "edge"), np.ones(9) / 9, "valid")) * .3 * _step(c.ug, .9, 1)
        a1 = np.linalg.norm(q("Ammo1")[:, :3, 3] - np.einsum("nij,j->ni", G, V(2, .5, 1.07, 1))[:, :3], axis=1)
        c.fed = (1 - _step(a1, .3, 2.6)) * _step(c.ug, .9, 1)
        c.boxed = _step(np.abs(q("BoxHandle")[:, 2, 2]), .5, .9) * (1 - _step(q("BoxHandle")[:, 2, 3], 3.05, 3.9))

    def turn(c, k=1.0):
        """motion of the stand when the gun traverses, a share k of it"""
        return c.D @ turned("z", c.yaw * k, c.pin)

    def gun(c, st):
        """gun space (units) -> world, in every frame"""
        a, G, tr = c.a, c.G, c.a.marks["trunnion"] * CM
        R = st.orig("RHand")
        c.p = _step(np.einsum("ni,ni->n", R[:, :3, 0], G[:, :3, 0]), .15, .8)              # 1: the fist holds the rear grip, 0: it holds the gun by its strap
        fist = np.einsum("nij,nj->ni", np.linalg.inv(G) @ R, np.repeat(np.append(st.grasp("R"), 1)[None], st.n, 0))[:, :3]
        flip = _step(-G[:, 2, 2], .2, .8)                       # upside down on the shoulder
        bar, top = a.marks["bar"] * CM, a.marks["top"][2] * CM
        z = fist[:, 2] * (1 - flip) + (1.42 + (bar[2] - top)) * flip
        oF = np.stack([fist[:, 0], fist[:, 1] * (1 - flip) - .12 * flip, z], 1) - bar
        oP = fist - a.marks["grip_r"] * CM
        O = np.repeat(np.eye(4)[None], st.n, 0)
        O[:, :3, 3] = oF * (1 - c.p[:, None]) + oP * c.p[:, None]
        carried = G @ O
        dep = c.turn() @ shift(*(c.pin + c.H)) @ turned("y", -c.pitch) @ np.stack([shift(k) for k in c.kick]) @ shift(*-tr)
        return _mix(carried, dep, c.ug)

    def gunner(c, st, anim):
        a = c.a
        c.state(st, anim)
        M = c.gun(st)
        c.M = M
        m = lambda p: np.einsum("nij,j->ni", M, np.append(V(*p) * CM, 1))[:, :3]
        way = lambda v: np.einsum("nij,j->ni", M[:, :3, :3], _unit(V(*v)))
        st.put("MG42_jnt", M @ shift(*(a.marks["trunnion"] * CM)), False)
        # mount
        S = _mix(c.B @ c.K, np.repeat(c.D[None], st.n, 0), c.up)
        still = np.repeat(c.D[None], st.n, 0) @ _scaled(c.pin, _step(c.up, .55, 1))
        st.move("CompactPivot", still if a.pack is None else S, False)
        st.move("BackConstraint", S @ turned("z", c.yaw, c.pin), False)
        for b, k in zip(LEGBONES, a.legs):
            if a.legs[k] is None:
                st.move(b, still, False)
                continue
            ax, ang, h = c.folds[k]
            st.move(b, S @ turned(ax, ang * (1 - c.up), h), False)
        # box and belts
        X = st.orig("BoxHandle") @ np.linalg.inv(st.rest[st.names.index("BoxHandle")])
        X = np.stack([shift(0, 0, -c.boxdrop * w) for w in c.boxed]) @ X
        st.move("BoxHandle", X, False)
        gm = M @ np.linalg.inv(c.at0)
        for b in c.belts:
            D = c.turn(b["k"]) if b["k"] is not None else gm
            home = gm if b["home"] == "gun" else X
            D = np.where(c.fed[:, None, None] > .02, D, home)
            v = c.fed if b["show"] == "fed" else 1 - _step(c.ug, .2, .8) if b["show"] == "carried" else _step(c.up, .7, 1)
            st.move(b["bone"], (gm if b["show"] != "fed" and b["home"] == "gun" and b["k"] is None else D) @ _scaled(b["at"], v), False)
        st._walk()
        if c.gone.any():
            return
        # hands
        onP = np.maximum(c.p, _step(c.ug, .3, .9))
        ax = a.marks.get("axis_r", V(0, 0, 1))
        raw = st.get("RHand").copy()
        rawfist = np.einsum("nij,j->ni", raw, np.append(st.grasp("R"), 1))[:, :3]
        strap_ = raw.copy()
        strap_[:, :3, 3] += m(a.marks["bar"]) - rawfist
        kind = "pistol" if a.o.get("grips", "spade") == "pistol" else "fist"
        c.miss = dict(R=st.arm("R", lambda fore: _mix(strap_, st.fist("R", m(a.marks["grip_r"]), way(ax), fore, 12), onP), 1.0, kind, onP))
        L = st.get("LHand").copy()
        pl = np.einsum("nij,nj->ni", np.linalg.inv(c.G) @ st.orig("LHand"), np.repeat(np.append(st.grasp("L"), 1)[None], st.n, 0))[:, :3]
        near = 1 - _step(np.hypot(pl[:, 1], pl[:, 2] - .4), 1.5, 2.6)
        # carried: the left palm supports the gun from below, as far in front of the right hand as the game has it
        x = np.clip((m((0, 0, 0)) * 0 + 1)[:, 0] * 0 + pl[:, 0] - np.einsum("nij,nj->ni", np.linalg.inv(c.G) @ st.orig("RHand"), np.repeat(np.append(st.grasp("R"), 1)[None], st.n, 0))[:, 0] + (a.marks["grip_r"][0] * c.p + a.marks["bar"][0] * (1 - c.p)) * CM, a.marks["fore"][0] * CM, a.marks["fore"][1] * CM)
        uz = np.full(st.n, a.marks["fore"][2] * CM)
        q = np.einsum("nij,nj->ni", M, np.stack([x, 0 * x, uz, 0 * x + 1], 1))[:, :3]
        sup = L.copy()
        sup[:, :3, 3] = q - np.einsum("nij,j->ni", L[:, :3, :3], V(.80, .02, .12))
        dep = _step(c.ug, .3, .95)
        al = a.marks.get("axis_l", V(0, 0, 1))
        c.miss["L"] = st.arm("L", lambda fore: _mix(_mix(L, sup, near), st.fist("L", m(a.marks["grip_l"]), way(al), fore, 12), dep), 1.0, "fist", dep)
        st.fingers("L", "palm", near * (1 - dep))
        for h, d in c.miss.items():
            if d.max() > .25:
                print("NOTE %s: the gunner's %s hand misses by up to %.1f cm (frame %d)" % (anim, h, d.max() / CM, d.argmax()))

    def loader(c, st, anim):
        """the loader's hands lie on the belt while the gun is fed"""
        if c.left is None:
            return
        g = Stage(c.g, anim.replace("AmmoHolder", "Gunner"))
        c.state(g, anim)
        n = min(len(c.fed), st.n)
        w = np.zeros(st.n)
        w[:n] = c.fed[:n]
        if w.max() < .05:
            return
        full = lambda t: np.concatenate([t[:n], np.repeat(t[min(n, len(t)) - 1:min(n, len(t))], st.n - n, 0)])
        for side, q, k in (("R", c.left[0], .75), ("L", c.left[1], .25)):
            P = full(c.turn(k))
            raw = st.get(side + "Hand").copy()
            H = raw.copy()
            H[:, :3, 3] += np.einsum("nij,j->ni", P, np.append(q, 1))[:, :3] - np.einsum("nij,j->ni", raw, np.append(st.grasp(side) + V(.15, 0, 0), 1))[:, :3]
            st.arm(side, H, w)
        if c.held is not None:
            T = full(c.turn(.75)) @ shift(*c.left[0])
            st.put("Inven_R_Hand", T @ _scaled((0, 0, 0), w))


SHARE = dict(Ammo1=1.0, Ammo2=2 / 3, Ammo3=1 / 3, Ammo4=0.0)    # how much of the gun's traverse each belt bone makes; Ammo1 follows the gun itself


def _shared(p, k):
    """weights on the belt bones: k = share of the gun's traverse for every vertex (1 at the gun, 0 on the ground)"""
    k = np.clip(np.broadcast_to(np.asarray(k, float), (len(p.v),)), 0, 1)
    p = p.copy()
    p.w = {b: np.maximum(0, 1 - np.abs(k - s) * 3) for b, s in SHARE.items()}
    return p


def _along(p, P):
    """for a part built along the points P: place of every vertex on the line, 0 to 1"""
    P = path(P, 120)
    s = np.linspace(0, 1, 120)
    return np.concatenate([s[np.linalg.norm(v[:, None] - P[None], axis=2).argmin(1)] for v in np.array_split(p.v, max(1, len(p.v) // 4000))])


def _belted(P, F, cal, kind, share, rounds=None, seg=7, **k):
    """belt along points given in units; share: of the traverse, one number per point"""
    P = np.asarray(P, float)
    p = belt(P / CM, cal, kind, F, rounds, seg=seg, **k)
    X = path(np.c_[P, np.asarray(share, float)], 400)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1))]) / CM
    return _shared(units(p), np.interp(p.at["s"], s, X[:, 3]))


def FEEDS(c, side=None, box=None, right_box=None, condenser=None, spare=True, web=WEB, tip=None, chest=None, belt_=True):
    """belts, boxes, hose and the things in the loader's hands; box, right_box, chest: own Parts in cm on z = 0. side: "left" or "right" (where the full belt goes in)"""
    a, o = c.a, c.a.o
    eats, cal = o["eats"], o["cal"]
    side = side or o["feed"]
    big = ROUNDS.get(cal, (0,) * 9)[8] > 11
    fl, fr = c.spot(a.marks["feed_l"]), c.spot(a.marks["feed_r"])
    q = lambda x, y, z: V(1.48 + x, y, z)                       # from the numbers of the game: seen from its own pintle
    top = min(5.6, fl[2] + .45)
    RH, LH = q(-2.0, 3.25, top), q(-2.75, 5.15, max(2.9, top - 1.5))
    size = dict(x=33, y=16, z=22) if big else dict(x=26, y=11, z=20)
    hd = c.g.pos("BoxHandle")
    boxed = lambda p, h: c.g.add(units(p).move(hd[0], hd[1] - .4, hd[2] - h * CM), "box", "BoxHandle")
    out, c.held = [], None
    belts = eats in ("cloth", "metal", "link", "m2")
    if belts:
        h = size["z"]
        boxed(box or ammobox(cal, lid=112 if belt_ else 0, **size), h + 3)
        c.boxdrop = hd[2] - (h + 3) * CM
        B = q(-2.04, 5.51, 0)                                   # the box on the ground
        end = [B + (-.1, .25, h * CM + .5), B + (.05, .1, h * CM - .25), B + (.1, 0, .45)]
        face = [(0, -.2, -.1), (0, -1, 0), (0, -1, 0)]
        if side == "left" and belt_:
            P = [fl + (0, -.35, 0), fl + (0, .25, .02), (fl * .5 + RH * .5) + (0, 0, -.35), RH, (RH + LH) / 2 + (0, .1, -.05), LH] + end
            F = [(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, .05), (1, -.2, .1), (.8, -.6, .1)] + [(.3, -1, 0)] + face[1:]
            out.append(_belted(P, F, cal, eats, [1, 1, .9, .75, .5, .25, 0, 0, 0], web=web, tip=tip))
        elif belt_:                                             # full belt from the right, empty belt to the left, the loader keeps the next belt ready
            rb = q(-1.0, -3.0, 0)
            P = [fr + (0, .3, 0), fr + (0, -.25, 0), fr + (0, -1.0, -.25), fr + (-.05, -1.75, -1.25), rb + (0, .25, h * CM + .9), rb + (0, .05, h * CM - .1), rb + (0, 0, .4)]
            out.append(_belted(P, (1, 0, 0), cal, eats, [1, 1, .75, .4, .1, 0, 0], web=web, tip=tip))
            out.append(_shared(units(right_box or ammobox(cal, lid=112, **size)).rot("z", 90).move(*rb), 0))
            P = [fl + (0, -.3, 0), fl + (0, .25, -.02), fl + (-.1, .75, -.5), fl + (-.2, .95, -1.9), V(fl[0] - .2, fl[1] + 1.0, .75), V(fl[0] - .1, fl[1] + 1.35, .14), V(fl[0] + .5, fl[1] + 1.7, .12), V(fl[0] + .2, fl[1] + 2.3, .22), V(fl[0] - .5, fl[1] + 2.1, .3), V(fl[0] - .1, fl[1] + 1.6, .42)]
            if eats == "cloth":
                out.append(_belted(P, (1, 0, 0), cal, eats, [1, 1, .85, .5, .1, 0, 0, 0, 0, 0], rounds=0, web=web))
            if spare:
                P = [RH + (.35, -1.05, -.75), RH + (.12, -.55, -.12), RH, (RH + LH) / 2 + (0, .1, -.1), LH] + end
                out.append(_belted(P, [(1, 0, 0)] * 3 + [(1, -.2, .1), (.8, -.6, .1), (.3, -1, 0)] + face[1:], cal, eats, [.75, .75, .75, .5, .25, 0, 0, 0], web=web, tip=tip))
        c.left = (RH, LH)
        if (condenser if condenser is not None else "hose" in a.marks):
            hs = c.spot(a.marks["hose"])
            cn = V(hs[0] + .55, -2.1, 0)
            P = [hs + (0, 0, .1), hs + (.1, -.1, -.45), hs + (.55, -.5, -1.9), V(hs[0] + 1.25, -.75, .5), V(hs[0] + 1.75, -1.15, .13), V(hs[0] + 1.65, -1.9, .14), cn + (.62, .15, 1.0), cn + (.44, .05, 2.35), cn + (.47, 0, 2.02)]
            p = units(hose(np.array(P) / CM))
            out.append(_shared(p, np.interp(_along(p, P), (0, .1, .55, 1), (1, 1, 0, 0))))
            out.append(_shared(units(can()).move(*cn), 0))
    else:                                                       # strips, magazines or single rounds: an open chest, and one piece in the loader's hand
        if eats == "strip":
            one = strip_(24 if cal != "7.7jap" else 30, cal)
            y0, y1 = one.size()[0][1], one.size()[1][1]
            one = one.move(0, -y1 + 4, 0)
            inside = join([strip_(20, cal).rot("x", 90).move(0, 0, 0) for _ in range(1)])
            v = inside.size()
            inside = join([inside.move(*(-(v[0] + v[1]) / 2)).move(-9 + 4.5 * i, 0, 14) for i in range(5)])
            RH, LH = fl + (0, 2.9, .12), q(-2.0, 5.2, 2.0)
        elif eats == "magazine":
            m = join(a.p["magazine"]) if "magazine" in a.p else magazine(0, 0, 15)
            v = m.size()
            m = m.move(*(-(v[0] + v[1]) / 2))
            one = m.rot("y", 20)
            hh = (v[1] - v[0])[2]
            inside = join([m.rot("z", 90).move(0, -10 + 4.2 * i, 20 - hh * .3) for i in range(5)])
            RH, LH = q(-1.7, 2.6, top - .3), q(-2.0, 5.2, 2.0)
        else:
            r = cartridge(cal, 12)
            one = r.move(-6, 0, 0)
            inside = join([r.rot("y", -90).move(-9 + 3.6 * i, -4 + 4 * j, 4) for i in range(6) for j in range(3)])
            RH, LH = q(-1.7, 2.6, top - .3), q(-2.0, 5.2, 2.0)
        cz = 21.0
        w = chest or slab([(-15, -13), (15, -13), (15, 13), (-15, 13)], 0, cz, "wood #6b5a3c planks=.45 wear=.4 dirt=.5", .3, [[(-13.6, -11.6), (13.6, -11.6), (13.6, 11.6), (-13.6, 11.6)]], "z") + blk(-14, 14, -12, 12, .2, 1.2, "wood #6b5a3c dirt=.6") + blk(-15.2, 15.2, 13.2, 14.6, .4, 24, "wood #6b5a3c planks=.45 wear=.4 dirt=.5", .3).rot("x", -18, (0, 13, 21)) + join([pipe([(s * 15, -5, 14), (s * 16.4, -4, 12), (s * 16.4, 4, 12), (s * 15, 5, 14)], .55, "rope", 7) for s in (1, -1)])
        boxed(box or w + inside.keep(inside.centers()[:, 2] > 1.4), 30)
        c.boxdrop = hd[2] - 30 * CM
        c.left = (RH, LH)
        if spare and c.l is not None:
            c.held = units(one)
    if out:
        mid = (fl + fr) / 2
        c.g.add(join(out), "belt")
        c.belts = [dict(bone=b, k=None if s == 1 else s, home="gun", show="fed", at=mid) for b, s in SHARE.items()]
    if c.held is not None:
        i = c.l.names.index("Inven_R_Hand")
        c.l.add(c.held.xf(np.array(c.l.sk["world"][i], float)), "spare", "Inven_R_Hand")


MOVES_MG = dict(idle="IdleA", run="Run", attack="SetupTriKnee", death="DeathA", stand="Combat", hip="RAMBO", shoulder="OverShoulderFire", air="AttackAir")


def crew(gunner, loader, weapon="vickers", on=None, still=46, gap=.12, pose="attack", moves=None, feed=True, **k):
    """puts a machine gun with everything on the rig "MachineGun_Gunner_Armor" (gunner: Figure) and fits the hands of both men. loader: Figure on "MachineGun_Ammo_Armor" or None.
    weapon: name in GUNS (then on= and the gun's options) or a finished Arm. feed: False, True or a dict with options for FEEDS (side, box, condenser, spare ...). still: frame of SetupTriKnee for the picture. gap: distance of the folded mount from the loader's back"""
    a = weapon if isinstance(weapon, Arm) else make(weapon, on or STANDARD.get(weapon), **k)
    c = Crew(gunner, loader, a, gap)
    pin, H = c.pin, c.H
    st = shift(*pin)
    seats = {"MG42_jnt": pin + H, "BackConstraint": pin + H, "CompactPivot": pin}
    for b, x in zip(LEGBONES, a.legs.values()):
        seats[b] = (V(*x[0]) * CM if x is not None else 0) + pin
    gunner.add(units(join(a.p["gun"])).xf(c.at0), "gun", "MG42_jnt")
    for n, v in a.p.items():
        if n not in ("gun", "strap"):
            gunner.add(units(join(v)).xf(c.at0), n, "MG42_jnt")
    for n, v in a.mp.items():
        b = dict(head="BackConstraint", base="CompactPivot").get(n) or LEGBONES[list(a.legs).index(n)]
        gunner.add(units(join(v)).xf(st), "mount", b)
    c.seats = seats
    if feed:
        FEEDS(c, **(feed if isinstance(feed, dict) else {}))
    reseat(gunner, c.seats)
    refit(gunner, c.gunner)
    for f, who in ((gunner, "Gunner"), (loader, "AmmoHolder")):
        if f is not None:
            f.moves = {k: "MachineGun_%s_%s" % (who, v) for k, v in dict(MOVES_MG, **(moves or {})).items()}
            f.show = dict(f.show, anim=f.moves[pose], frame=still)
    if loader is not None:
        refit(loader, c.loader)
    return c


# ================================================================ the anti-tank rig
MOVES_AT = dict(idle="IdleA", run="RunFwdA", attack="AttackA", death="DeathA", stand="AttackPoseA", kneel="BraceC")
AT_SHOULDER = V(-4.05, 1.0, .5)                                 # the right shoulder joint seen from the weapon hand, in all aiming animations


class Shooter:
    """places a launcher on the rig AT_Crew: seat on the shoulder, hands on the grips (made by launcher())"""

    def __init__(c, man, a, seat=None):
        c.f, c.a = man, a
        g = a.marks["grip_r"] * CM
        s = a.marks["shoulder"] * CM - g
        pad = a.o.get("cal") == "piat" or a.o.get("grips") == "wrist"
        t = AT_SHOULDER + (V(.85, -.10, .05) if pad else V(0, -.12, .72))       # butt plate in front of the joint, or tube lying on the shoulder
        d = t - s
        c.d = V(np.clip(d[0], -.7, .5) if pad else 0, d[1], d[2]) if seat is None else V(*seat)
        c.g = g

    def __call__(c, st, anim):
        a, G = c.a, st.orig("Inven_R_Hand")
        gi = np.linalg.inv(G)
        see = lambda b: (gi @ st.orig(b))[:, :3, 3]
        w = 1 - _step(np.linalg.norm(see("RArm") - AT_SHOULDER, axis=1), 1.3, 3.2)       # 1: the weapon lies at the shoulder
        held = 1 - _step(np.linalg.norm(np.linalg.inv(st.orig("RHand"))[:, :3, :3] @ (G[:, :3, 3] - st.orig("RHand")[:, :3, 3])[..., None], axis=1)[:, 0], 1.6, 3.0)
        M = G @ np.stack([shift(*(c.d * k - c.g)) for k in w])
        st.put("Inven_R_Hand", M @ shift(*c.g))
        c.M = M
        m = lambda p: np.einsum("nij,j->ni", M, np.append(V(*p) * CM, 1))[:, :3]
        way = lambda v: np.einsum("nij,j->ni", M[:, :3, :3], _unit(V(*v)))
        c.miss = dict(R=st.arm("R", lambda fore: st.fist("R", m(a.marks["grip_r"]), way(a.marks.get("axis_r", V(0, 0, 1))), fore, 10), held, "pistol", held) * held)
        L = st.get("LHand").copy()
        near = (1 - _step(np.linalg.norm(see("LHand") - V(1.8, 1.0, -.1), axis=1), .8, 2.4)) * held
        if a.o.get("hold") == "grip":
            c.miss["L"] = st.arm("L", lambda fore: st.fist("L", m(a.marks["grip_l"]), way(a.marks.get("axis_l", V(0, 0, 1))), fore, 10), near, "fist", near) * near
        else:                                                   # the left hand supports the weapon from below
            x0, x1, uz = a.marks["fore"]
            q = m((np.clip(a.marks["grip_l"][0], x0, x1), 0, uz))
            H = L.copy()
            up, fw = way((0, 0, 1)), way((1, 0, 0))
            side = np.cross(up, fw)                             # to the left of the weapon
            x = _unit(-side * .80 + fw * .60)                   # fingers wrap round from the left
            z = _unit(up - (up * x).sum(-1, keepdims=True) * x)
            H[:, :3, :3] = np.stack([x, np.cross(z, x), z], -1)
            H[:, :3, 3] = q - np.einsum("nij,j->ni", H[:, :3, :3], V(.80, .02, .16))
            c.miss["L"] = st.arm("L", H, near, "palm", near) * near
        for h, d in c.miss.items():
            if d.max() > .25:
                print("NOTE %s: the shooter's %s hand misses by up to %.1f cm (frame %d)" % (anim, h, d.max() / CM, d.argmax()))


def launcher(man, helper=None, weapon="piat", pose="attack", still=40, bag_=True, seat=None, moves=None, **k):
    """puts a hand-held anti-tank weapon on the rig "AT_Crew" (man: Figure) and lays both hands on it; helper: Figure on "AT_Crew_Thin_ArmorA" or None, he gets the rounds on his back.
    weapon: name in GUNS (options follow) or a finished Arm. seat: own shift of the weapon (units, in its own space). bag_: False, True (the usual one) or a name / dict for bag()"""
    a = weapon if isinstance(weapon, Arm) else make(weapon, None, **k)
    c = Shooter(man, a, seat)
    b = man.names.index("Inven_R_Hand")
    seat0 = np.array(man.sk["world"][b], float) @ shift(*-c.g)
    for n, v in a.p.items():
        man.add(units(join(v)).xf(seat0), n, "Inven_R_Hand")
    refit(man, c)
    if helper is not None and bag_:
        bag(helper, **(dict(kind=a.name) if bag_ is True else dict(kind=bag_) if isinstance(bag_, str) else bag_))
    for f, who in ((man, "AT_Crew_"), (helper, "AT_Crew_Support_")):
        if f is not None:
            f.moves = {n: who + v for n, v in dict(MOVES_AT, **(moves or {})).items()}
            f.show = dict(f.show, anim=f.moves[pose], frame=still)
    return c


def crate(x, y, z, mat="wood #6b5a3c planks=.45 wear=.4 dirt=.5", metal=BLUED, handles=True, battens=True, lid=True):
    """wooden ammunition box x long, y wide, z high, standing on z = 0"""
    p = blk(-x / 2, x / 2, -y / 2, y / 2, 0, z * .82 if lid else z, mat, .25)
    if lid:
        p = p + blk(-x / 2 - .3, x / 2 + .3, -y / 2 - .3, y / 2 + .3, z * .83, z, mat, .25)
    if battens:
        p = p + join([blk(s * x * .36 - 1.5, s * x * .36 + 1.5, -y / 2 - 1.0, -y / 2 + .1, .4, z * .8, mat, .15) + blk(s * x * .36 - 1.5, s * x * .36 + 1.5, y / 2 - .1, y / 2 + 1.0, .4, z * .8, mat, .15) for s in (1, -1)])
    p = p + join([blk(s * x * .22 - 1.2, s * x * .22 + 1.2, -y / 2 - .5, -y / 2 + .1, z * .62, z * .95, metal, .08) + stud((s * x * .22, -y / 2 - .4, z * .74), (0, -1, 0), [(0, 0), (0, .8), (.6, .7), (.6, 0)], metal) for s in (1, -1)])
    if handles:
        p = p + join([pipe([(s * x / 2, -5, z * .62), (s * (x / 2 + 1.2), -4.6, z * .55), (s * (x / 2 + 1.4), 0, z * .42), (s * (x / 2 + 1.2), 4.6, z * .55), (s * x / 2, 5, z * .62)], .55, "rope", 7) for s in (1, -1)])
    return p


def ammobox(cal="303", belt_=None, lid=60.0, mat=None, x=24.0, y=9.6, z=18.0, handle=True, fold=0.0):
    """steel box for a belt (x long, y wide, z high), open lid; belt_: points (cm, box space) along which its belt climbs out"""
    M = mat or "paint #4a4e30 wear=.6 dirt=.5 rough=.55"
    t = .3
    p = slab([(-x / 2, -y / 2), (x / 2, -y / 2), (x / 2, y / 2), (-x / 2, y / 2)], 0, z, M, .12, [[(-x / 2 + t, -y / 2 + t), (x / 2 - t, -y / 2 + t), (x / 2 - t, y / 2 - t), (-x / 2 + t, y / 2 - t)]], "z", r=.8) + blk(-x / 2 + .2, x / 2 - .2, -y / 2 + .2, y / 2 - .2, 0, .4, M, .05)
    p = p + join([blk(-x / 2 + 2.5, x / 2 - 2.5, s * (y / 2 - .05), s * (y / 2 + .2), h, h + .8, M, .08) for s in (1, -1) for h in (z * .25, z * .68)])
    l = slab([(-x / 2 - .2, -y / 2 - .2), (x / 2 + .2, -y / 2 - .2), (x / 2 + .2, y / 2 + .2), (-x / 2 - .2, y / 2 + .2)], 0, 1.6, M, .15, axis="z", r=.8)
    if handle:
        l = l + pipe([(-5, 0, 1.6), (-4.6, 0, 3.0), (0, 0, 3.4), (4.6, 0, 3.0), (5, 0, 1.6)], .45, BLUED, 8)
    p = p + (l.move(0, y / 2, 0).rot("x", lid).move(0, -y / 2, z) if lid else l.move(0, 0, z)) + rod((-x / 2 + 2, -y / 2 - .3, z), (x / 2 - 2, -y / 2 - .3, z), .35, BLUED)
    p = p + blk(-1.4, 1.4, y / 2, y / 2 + .6, z * .72, z * .95, BLUED, .1)
    if belt_ is not None:
        p = p + belt(belt_, cal)
    return p


def can(h=26.0, r=11.5, mat="paint #4a4e30 wear=.6 dirt=.5 rough=.55", square=True):
    """condenser or water can with a spout, a cap and a handle, on z = 0"""
    if square:
        p = slab([(-r, -r * .62), (r, -r * .62), (r, r * .62), (-r, r * .62)], 0, h, mat, .5, axis="z", r=2.0) + join([slab([(-r * .8, 3), (r * .8, 3), (r * .8, h - 3), (-r * .8, h - 3)], s * (r * .62 - .1), s * (r * .62 + .35), mat, .3, [[(-r * .6, 5), (r * .6, 5), (r * .6, h - 5), (-r * .6, h - 5)]], r=1.5) for s in (1, -1)])
    else:
        p = turn([(0, 0), (0, r), (h, r), (h, 0)], mat, 40, .6, "z")
    p = p + stud((r * .55, 0, h), (0, 0, 1), [(0, 0), (0, 2.2), (1.6, 2.2), (1.6, 2.6), (3.0, 2.6), (3.0, 0)], BLUED) + stud((-r * .55, 0, h), (0, 0, 1), [(0, 0), (0, 1.5), (3.6, 1.5), (3.6, 0)], BLUED)
    return p + pipe([(-r * .1, 0, h), (-r * .1, 0, h + 3.4), (r * .28, 0, h + 3.4), (r * .28, 0, h)], .6, BLUED, 8)


def hose(P, r=1.25, mat="canvas #57503c dirt=.5", rings_=True):
    """rubber and canvas hose along points, with its spiral ribs"""
    Q = path(P, 60)
    p = tube(Q, r, 12, mat)
    if rings_:
        T, S, N = frames(Q)
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        n = int(L / 1.5)
        t = np.linspace(0, 1, n * 10)
        k = t * (len(Q) - 1)
        I = lambda A: np.stack([np.interp(k, np.arange(len(Q)), A[:, i]) for i in range(3)], 1)
        a = t * n * 2 * np.pi
        p = p + tube(I(Q) + (I(S) * np.cos(a)[:, None] + I(N) * np.sin(a)[:, None]) * r, .16, 4, mat)
    return p


def bag(man, kind="piat", rounds=None, cloth=None, straps=True, back=None, lift=0.0, bone=None):
    """rounds on the helper's back, bound to RocketAmmo_01 (or Ribcage). kind: piat (carrier with three tubes), bazooka / m9 (canvas bag with three rockets), home (wooden box with rope), case (two shell tubes), pouch (canvas satchel for rifle rounds)"""
    kind = dict(m1a1="bazooka", m9="bazooka", vietbazooka="home", skz="case", m18="case", ptrs="pouch", ptrd="pouch", boys="pouch", tankgewehr="pouch").get(kind, kind)
    b = bone or ("RocketAmmo_01" if "RocketAmmo_01" in man.names else "Ribcage")
    rib, neck = man.pos("Ribcage"), man.pos("Neck")
    W = "canvas #6f6547 dirt=.5"
    out = []                                                    # built in cm: x forward (the back is at x = 0), z = 0 between the shoulder blades
    if kind == "piat":
        G = cloth or "paint #42502f wear=.45 dirt=.4 rough=.55"
        for y, x in ((-9.6, -6.2), (0, -6.2), (9.6, -6.2)):
            out += [turn([(-34, 0), (-34, 4.6), (12.6, 4.6), (12.6, 0)], G, 28, .3, "z").move(x, y, 0), turn([(12.0, 4.5), (12.0, 4.9), (17.0, 4.9), (17.6, 4.4), (17.6, 0)], G, 28, .2, "z").move(x, y, 0), turn([(-34.6, 0), (-34.6, 4.8), (-31.6, 4.8), (-31.6, 4.5)], G, 28, .15, "z").move(x, y, 0), pipe([(x, y - 2.4, 17.4), (x, y - 1.4, 19.4), (x, y + 1.4, 19.4), (x, y + 2.4, 17.4)], .35, W, 6), blk(x - 4.75, x - 4.5, y - 2.4, y + 2.4, -14, -6, "plain #c9b98a rough=.8", .05)]
        for z in (-26, 4):
            o = path([(-1.2, 14.2), (-6, 14.7), (-10.8, 11.6), (-11.2, 0), (-10.8, -11.6), (-6, -14.7), (-1.2, -14.2), (-.8, 0)], 40, True)
            out.append(strap(np.c_[o, np.full(len(o), z)], 3.2, .35, W, np.c_[np.gradient(o, axis=0)[:, 1], -np.gradient(o, axis=0)[:, 0], np.zeros(len(o))], closed=True))
    elif kind == "bazooka":
        C = cloth or "canvas #7c7350 dirt=.45"
        out.append(carved([(-13.6, 8.6, -30, 3.0, 3.6), (-12.6, 10.6, -31, 4, 3.6), (-6, 11.4, -31.6, 4.4, 3.6), (-1.6, 10.8, -31, 4, 3.6), (-.6, 9.4, -30, 3.0, 3.6)], C, 12, 34))
        for i, (y, x) in enumerate(((-6.4, -8.6), (.4, -5.2), (6.6, -8.8))[:3 if rounds is None else rounds]):
            r = rocket("m6a3" if i % 2 else "m6a1").rot("y", 90).move(0, 0, 27)
            out.append(r.rot("x", (-3, 1, 4)[i]).move(x, y, 0 + 1.5 * i))
        out += [slab([(-10.8, -9), (10.8, -9), (11, 2), (7, 6), (-7, 6), (-11, 2)], -14.6, -13.7, C, .2, axis="x", r=1.5), *[strap(path([(-14.7, y, -4), (-15.0, y, -12), (-14.4, y, -19)], 8), 2.4, .3, W, (-1, 0, 0)) for y in (-6, 6)], *[blk(-15.4, -14.6, y - 1.5, y + 1.5, -16.4, -14.4, BRASS, .1) for y in (-6, 6)]]
    elif kind == "home":
        out += [crate(26, 13, 34, handles=False).rot("z", 90).move(-7.6, 0, -30), *[rocket("home").rot("y", 90).move(-7.6, y, 22) for y in (-6.5, 1, 7.5)[:3 if rounds is None else rounds]], *[rope(path([(-.4, -14, z), (-14.8, -14, z), (-14.8, 14, z), (-.4, 14, z)], 60, True), .45) for z in (-24, -8)]]
    elif kind == "case":
        G = cloth or "paint #4a4c33 wear=.45 dirt=.5"
        for y in (-6.6, 6.6):
            out += [turn([(-40, 0), (-40, 6.0), (18, 6.0), (18, 0)], G, 30, .3, "z").move(-7, y, 0), turn([(16, 5.9), (16, 6.4), (22, 6.4), (22.6, 5.8), (22.6, 0)], BLUED, 30, .2, "z").move(-7, y, 0), turn([(-41, 0), (-41, 6.3), (-37, 6.3), (-37, 5.9)], BLUED, 30, .2, "z").move(-7, y, 0)]
        out += [blk(-8, -.6, -12, 12, z, z + 3.4, W, .3) for z in (-28, 4)]
    else:
        C = cloth or "canvas #7a7152 dirt=.5"
        out += [carved([(-11, 10, -20, 0, 3.6), (-9.6, 12.4, -21, 1.2, 3.6), (-5, 12.8, -21.4, 1.4, 3.6), (-.8, 12, -20.6, .8, 3.6)], C, 10, 34), slab([(-12.6, -9), (12.6, -9), (12.8, 1.6), (-12.8, 1.6)], -11.8, -10.6, C, .25, axis="x", r=1.6), *[strap(path([(-12, y, -5), (-12.4, y, -11), (-11.4, y, -16)], 8), 2.2, .3, "leather #5a3a20 wear=.5", (-1, 0, 0)) for y in (-6.5, 6.5)], *[blk(-12.8, -12, y - 1.4, y + 1.4, -13.4, -11.4, BRASS, .1) for y in (-6.5, 6.5)]]
    p = units(join(out))
    x = (back if back is not None else -1.05)
    top = V(neck[0] * 0 + rib[0] + x, 0, neck[2] - 1.3 + lift)
    man.add(p.rot("y", -6).move(top), "bag", b)
    if straps:                                                  # shoulder straps follow the chest
        for s in (1, -1):
            P = path([top + (.02, s * .62, .35), top + (.45, s * .92, 1.05), V(rib[0] + .55, s * 1.12, neck[2] - .02), V(rib[0] + 1.25, s * 1.15, neck[2] - .75), V(rib[0] + 1.30, s * 1.30, rib[2] + .5), V(rib[0] + .75, s * 1.62, rib[2] - .7), top + (.0, s * 1.1, -2.2)], 34)
            T = np.gradient(P, axis=0)
            c = V(rib[0] + .15, 0, 0)
            up = _unit((P - c) * (1, 1, 0) + V(0, 0, .6))
            man.add(strap(P, .26, .035, W, up), "straps", "Ribcage")
    return man


def dummy(rig_name, name=None, mats=("cotton #8b8a84", "leather #6d6a66", "cotton #77756f"), pick=None):
    """the game's own man as a grey stand-in, for test pictures: a Figure"""
    import extract
    from .figure import Figure
    f = Figure(name or rig_name, rig_name)
    u = extract.unit(rig_name)
    sk = u["skeletons"][0]["names"]
    for i, m in enumerate(u["meshes"]):
        b = u["bindings"][m["mesh"]]
        ids = u["boneids"][b["nFromStart"]:b["nFromStart"] + b["nFromCount"]]
        n, w = len(m["co"]), {}
        if "bi" in m:
            for c in range(4):
                for k in np.unique(m["bi"][:, c]):
                    x = np.where(m["bi"][:, c] == k, m["bw"][:, c], 0) if k < len(ids) else np.zeros(1)
                    if x.any():
                        w[sk[ids[k]]] = w.get(sk[ids[k]], np.zeros(n)) + x
        else:
            w[sk[ids[0]]] = np.ones(n)
        if pick is not None and i not in pick or "RocketAmmo_01" in w or not any(b.startswith(("Pelvis", "Ribcage", "Spine", "Head")) for b in w):
            continue
        f.add(Part(m["co"], m["tri"], mat=mats[i % len(mats)], w=w, smooth=False), "dummy%d" % i)
    return f
