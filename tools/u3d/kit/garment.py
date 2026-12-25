"""Dressing a body. o = Outfit(Body(...)); shirt = o.top(...); o.legs(...); o.skirt(...); o.belt(...); o.dress(figure).
Every garment is cut as a loose shell over what is already worn, draped by simulation (drape.py) and becomes the ground for the next one.
Heights are units above the floor or names (HEIGHTS); widths and looseness are in cm. Angles round the body: 0 front, 90 left side, 180 back, -90 right side."""
import numpy as np
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
from .core import Part, CM, join, path, grid, frame, rot, lathe, ball, tube
from .sdf import mesh_of, smin, smax, grad
from .skin import Body, neighbours, spread, step
from .drape import Shape, Cloth, simulate, clip, crisp, rims, FABRIC
from .drapery import Drapery
HEIGHTS = dict(neck=10.9, chest=9.5, rib=8.9, waist=8.05, navel=7.75, hip=7.0, seat=6.4, crotch=6.0, thigh=5.1, knee=3.85, calf=2.6, shin=1.9, ankle=1.05, foot=.45, floor=.12)


def Z(h):
    return HEIGHTS[h] if isinstance(h, str) else float(h)


def lin(x, table):
    t = sorted(table)
    return np.interp(x, [a for a, _ in t], [b for _, b in t])


def fitted(e):
    """cm a tailored garment stands off the skin for the wished looseness e: coats and trousers follow the body, wide robes (8 and more) stay as wide as asked"""
    e = np.asarray(e, float)
    return .3 + e * (.5 + .5 * step(e, 3, 8))


class Outfit(Drapery):
    def __init__(self, body=None, seed=0):
        self.b = body or Body()
        self.J, self.seed = self.b.J, seed
        self.layers = []                                        # dicts: label, part, cloth, cover
        self.env = Shape(self.b.part)
        self._measure()

    # ---- measuring what is worn
    def arm_axis(self):
        return [np.array([self.J[n][0], abs(self.J[n][1]), self.J[n][2]]) for n in ("LArm", "LForearm", "LHand")]

    def leg_axis(self):
        return [np.array([self.J[n][0], abs(self.J[n][1]), self.J[n][2]]) for n in ("LLeg", "LShin", "LFoot")]

    @staticmethod
    def along(P, axis):
        """share of the way along a limb (0 .. 1 at the last joint, beyond allowed), distance from it, nearest axis point, direction"""
        A, B, C = axis
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        d1, d2 = (B - A) / l1, (C - B) / l2
        a, b = (P - A) @ d1, (P - B) @ d2
        first = (P - B) @ (d1 + d2) < 0
        s = np.where(first, a, l1 + b)
        c = np.where(first[:, None], A + a[:, None] * d1, B + b[:, None] * d2)
        return s / (l1 + l2), np.linalg.norm(P - c, axis=1), c, np.where(first[:, None], d1, d2)

    @staticmethod
    def left(P):
        return np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1)

    def armside(self, P):
        """> 0 on the arm's side of the shoulder seam"""
        Q = self.left(P)
        return (Q[:, 1] - 1.12) * .957 - (Q[:, 2] - 9.70) * .291

    def is_arm(self, P):
        return self.b.arm(P) > .5

    def _measure(self):
        v = self.env.part.v
        arm = self.is_arm(v)
        self._core = None
        t = v[~arm]
        self.zz = np.arange(0, 11.6, .1)
        g = np.zeros((len(self.zz), 3))
        for i, z in enumerate(self.zz):
            s = t[np.abs(t[:, 2] - z) < .10]
            g[i] = (s[:, 0].max(), s[:, 0].min(), np.abs(s[:, 1]).max()) if len(s) else (np.nan,) * 3
        for k in range(3):
            ok = np.isfinite(g[:, k])
            g[:, k] = np.interp(self.zz, self.zz[ok], g[ok, k])
        self.g = g
        self.arm_r = self._radius(v[self.b.arm(v) > .9], self.arm_axis())
        s, r = self.arm_r
        self.arm_r = s, np.where(s < .24, np.minimum(r, np.interp(.24, s, r) * 1.12), r)
        leg = v[(v[:, 2] < 6.2) & ~arm]
        self.leg_r = self._radius(leg, self.leg_axis())

    def _radius(self, v, axis):
        t, r, _, _ = self.along(self.left(v), axis)
        s = np.linspace(0, 1.05, 22)
        out = [np.percentile(r[np.abs(t - x) < .035], 92) if (np.abs(t - x) < .035).sum() > 3 else np.nan for x in s]
        out = np.array(out)
        ok = np.isfinite(out)
        return s, np.interp(s, s[ok], out[ok])

    def girth(self, z):
        """front x, back x, half width of the trunk (with all it wears) at height z"""
        return [np.interp(z, self.zz, self.g[:, k]) for k in range(3)]

    # ---- shells
    def trunk(self, ease, hem, flare=0.0, straight=0.0, top=10.62, box=2.35, seat=True):
        """distance to a loose tube round the trunk. ease: {height: cm}; straight 0..1: ignores the waist; below the hips it falls straight, widened by flare cm at the hem"""
        z = self.zz
        xf, xb, yw = (self.g[:, k].copy() for k in range(3))
        hipz = 6.75
        for a, s in ((xf, 1), (xb, -1), (yw, 1)):               # hangs down from the widest place above
            i = np.nonzero(z < hipz)[0][::-1]
            m = a[i[0]] * s
            for j in i:
                m = max(m, a[j] * s if seat else m)
                a[j] = m * s
            if straight:
                c, h = np.interp(9.4, z, a), np.interp(hipz, z, a)
                line = np.interp(z, [hipz, 9.4], [h, c])
                w = (z > hipz) & (z < 9.4)
                a[w] = np.where(s * line[w] > s * a[w], a[w] * (1 - straight) + line[w] * straight, a[w])
        e = lin(z, [(Z(k), x) for k, x in ease.items()]) * CM
        f = np.clip((hipz - z) / max(hipz - hem, .3), 0, 1.3) * flare * CM
        k = np.ones(7) / 7
        xf, xb, yw = (np.convolve(np.pad(a, 3, "edge"), k, "valid") for a in (xf + e + f, xb - e - f, yw + e + f))
        self._shell = (xf, xb, yw)

        def fn(P):
            a, b, w = np.interp(P[:, 2], z, xf), np.interp(P[:, 2], z, xb), np.interp(P[:, 2], z, yw)
            c, h = (a + b) / 2, (a - b) / 2
            u, v = np.abs(P[:, 0] - c) / h, np.abs(P[:, 1]) / w
            r = np.maximum((u ** box + v ** box) ** (1 / box), 1e-3)
            R = np.sqrt((P[:, 0] - c) ** 2 + P[:, 1] ** 2)
            d = np.maximum(R * (r - 1) / r, -np.minimum(h, w))
            return smax(d, P[:, 2] - top, .25)
        return fn

    @staticmethod
    def snug(shell, near, lim, where=None):
        """a shell that also stays within lim(P) cm of the skin near(P): sleeves and trouser legs follow the limbs instead of being pipes"""
        def fn(P):
            d = np.array(shell(P), float)
            m = d < .3
            if where is not None:
                m &= where(P)
            if m.any():
                d[m] = smax(d[m], near(P[m]) - lim(P[m]) * CM, .10)
            return d
        return fn

    def limb(self, axis, radii, k=.2, flat=None):
        """distance to a sleeve or trouser leg (both sides): radii = [(share of the way, radius in units), ...]"""
        r_ = sorted(radii)
        A, B, C = axis

        def fn(P):
            Q = self.left(P)
            t, r, c, _ = self.along(Q, axis)
            r = np.where(t < 0, np.linalg.norm(Q - A, axis=1), r)
            return r - np.interp(t, [a for a, _ in r_], [b for _, b in r_])
        return fn

    # ---- garments
    def top(self, label="shirt", mat="linen #d8cfb8", fabric=None, ease=None, hem="hip", flare=0.0, straight=.3, sleeve=.97, arm=(3.5, 3, 2), neck=(8, 0), front=None, vents=(), full=(1.12, 1.18, 1.12), slack=(1.02, 1.07),
            cinch=(), pins=("neck", "cuff"), cuts=None, shoulder=1.0, h=.12, frames=36, thick=None, armhole=None, cover=True, stand=0.0, box=2.35, seat=True, smooth=0, **sim):
        """shirts, coats, robes. ease {height: cm} looseness of the trunk; sleeve 0..1 (1 = wrist, None = none); arm = looseness at shoulder, elbow, cuff (cm);
        neck = (radius cm, V depth cm); front = [(height, half gap cm), ...] open front; vents = [(angle, height, gap cm)] slits up from the hem;
        full = real width of the cloth compared with the shell (trunk, sleeves, hem): more makes more folds; slack = extra length (trunk, sleeves); cinch = heights of belts"""
        fabric = fabric or (mat.split()[0] if mat.split()[0] in FABRIC else "linen")
        ease = ease or dict(chest=2.2, waist=2.5, hip=2.5)
        zh = Z(hem)
        T = self.trunk(ease, zh, flare, straight, box=box, seat=seat)
        S, E, H = self.arm_axis()
        s, r = self.arm_r
        parts = [T]
        es = shoulder * CM
        near = self.b.throat                                    # without the jaw: a low chin must not leave a flap of cloth before the throat
        cut = {}
        under = .45 * sum(1 for l in self.layers if l.get("cloth") is not None and "arm" in (getattr(l["cloth"], "axes", None) or {}))       # what is worn below needs room
        if sleeve is not None:
            rad = [(x, min(y, .40 + 1.6 * x) + lin(x, [(0, arm[0] * .3), (.16, arm[0]), (.47, arm[1]), (max(sleeve, .5), arm[2])]) * CM) for x, y in zip(s, r)]
            ea = [(0, arm[0] * .3), (.16, arm[0]), (.47, arm[1]), (max(sleeve, .5), arm[2])]
            parts.append(self.snug(self.limb((S, E, H), rad), near, lambda P: fitted(lin(self.along(self.left(P), (S, E, H))[0], ea)) + under + 60 * np.clip(self.along(self.left(P), (S, E, H))[0] - .95, 0, 1)))
        zt_ = [(Z(k), x) for k, x in ease.items()]
        parts[0] = self.snug(T, near, lambda P: fitted(lin(P[:, 2], zt_)) + under + .9 + 6 * max(straight - .3, 0) + 40 * step(P[:, 2], 7.6, 6.8), lambda P: P[:, 2] > 6.8)

        def hull(P):
            d = parts[0](P)
            if len(parts) > 1:
                d = smin(d, parts[1](P), .22)
            m = P[:, 2] > 9.3
            if m.any():                                         # lies on the shoulders
                d[m] = smin(d[m], near(P[m]) - es - .02, .12)
            return d
        nr, nv = neck[0] * CM, neck[1] * CM
        nc = np.array([.17, 0, 11.02])

        def f_neck(P):
            q = (P - nc) * (1, 1, .55)
            q[:, 0] *= np.where(q[:, 0] > 0, 1 - .28 * step(P[:, 2], 10.70, 10.86), 1)          # nothing stands before the throat
            f = nr - np.linalg.norm(q, axis=1)
            if nv > 0:
                zb = 10.75 - nv
                w = np.clip((P[:, 2] - zb) / max(nv, .1), 0, 1.4) * nr * .92
                f = np.maximum(f, np.where(P[:, 0] > .15, np.minimum(w - np.abs(P[:, 1]), P[:, 2] - zb), -1))
            return np.maximum(f, np.where((np.abs(P[:, 1]) < nr) & (P[:, 2] > 11.05), P[:, 2] - 11.05, -1))
        cut["neck"] = f_neck
        cut["hem"] = lambda P: np.where(self.is_arm(P), -1, zh - P[:, 2])
        if sleeve is not None:
            L = np.linalg.norm(E - S) + np.linalg.norm(H - E)

            def f_cuff(P):
                t, _, _, _ = self.along(self.left(P), (S, E, H))
                return np.where(self.is_arm(P), (t - sleeve) * L, -1)
            cut["cuff"] = f_cuff
        else:
            ah = 0.0 if armhole is None else armhole * CM
            cut["armhole"] = lambda P: np.where((P[:, 2] > 8.6) & (self.b.arm(P) > .05), self.armside(P) - ah, -1)
        slits = {}
        xf, xb, yw = self._shell
        mid = lambda z: (np.interp(z, self.zz, xf) + np.interp(z, self.zz, xb)) / 2
        if front:
            zf = [a for a in front]
            slits["front"] = lambda P: np.where(P[:, 0] > mid(P[:, 2]), lin(P[:, 2], [(Z(a), g * CM) for a, g in zf]) - np.abs(P[:, 1]), -1)
        for i, v in enumerate(vents):
            a, zt, gap = np.radians(v[0]), Z(v[1]), (v[2] if len(v) > 2 else 1.0) * CM

            def f_vent(P, a=a, zt=zt, gap=gap):
                x, y = P[:, 0] - mid(P[:, 2]), P[:, 1]
                side, ahead = -x * np.sin(a) + y * np.cos(a), x * np.cos(a) + y * np.sin(a)
                w = np.minimum(zt - P[:, 2], .06 + gap * np.clip((zt - P[:, 2]) / max(zt - zh, .1), 0, 1))
                return np.where((ahead > 0) & ~self.is_arm(P), w - np.abs(side), -1)
            slits["vent%d" % i] = f_vent
        for k, fn in (cuts or {}).items():
            cut[k] = fn

        def grow(P):
            Q = self.left(P)
            w = step(self.b.arm(P), .15, .85)[:, None]
            z = Q[:, 2]
            f = np.where(z > 8, 1 + (full[0] - 1) * step(z, 10.3, 9.3), full[0] + (full[2] - full[0]) * np.clip((8 - z) / max(8 - zh, .2), 0, 1))
            c = mid(z)
            A = np.stack([c + (Q[:, 0] - c) * f, Q[:, 1] * f, np.where(z < 10.4, 10.4 + (z - 10.4) * slack[0], z)], 1)
            t, r_, ax, d = self.along(Q, (S, E, H))
            l1, l2 = np.linalg.norm(E - S), np.linalg.norm(H - E)
            d1, d2 = (E - S) / l1, (H - E) / l2
            go = np.clip(t, 0, None) * (l1 + l2)
            shift = (np.minimum(go, l1)[:, None] * d1 + np.clip(go - l1, 0, None)[:, None] * d2) * (slack[1] - 1)
            B = ax + (Q - ax) * (1 + (full[1] - 1) * step(t, .02, .5))[:, None] + shift * step(t, 0, .3)[:, None]
            R = A * (1 - w) + B * w
            R[:, 1] *= np.where(P[:, 1] < 0, -1, 1)
            return R
        band = {"neck": .13, "cuff": .13, "armhole": .1, "hem": .1, "front": .1}

        def pin(P):
            x = np.zeros(len(P))
            for n in pins:
                fn = {**cut, **slits}.get(n)
                if fn is not None:
                    x = np.maximum(x, (np.abs(fn(P)) < band.get(n, .1)) * 1.0)
            for z in cinch:
                x = np.maximum(x, (np.abs(P[:, 2] - Z(z)) < .16) & ~self.is_arm(P))
            return x
        lo, hi = (-3.2 - flare * CM, -5.4, zh - .4), (3.4 + flare * CM, 5.4, 11.7)
        ax = dict(mid=mid, arm=(S, E, H) if sleeve is not None else None, R=float(np.interp(9, self.zz, yw)))
        return self.make(label, mat, fabric, hull, lo, hi, cut, slits, grow, pin, ax, h, frames, thick, cover, smooth, **sim)

    def legs(self, label="trousers", mat="wool #54504a", fabric=None, waist=8.15, length=.97, ease=None, crotch=0.0, full=(1.06, 1.12), slack=1.05, pins=("waist", "ends"), h=.12, frames=34, thick=None, cover=True, seat=2.0, tuck=None, **sim):
        """breeches, trousers, shorts, wide shalwar. length 0..1 along the leg (knee .5, ankle 1); ease = {share of the leg: cm} (0 hip .. 1 ankle); crotch = cm it hangs lower; full = real width of the cloth (hips, legs); tuck = share of the leg from where they are tucked into boots, puttees or gaiters (.55)"""
        fabric = fabric or (mat.split()[0] if mat.split()[0] in FABRIC else "wool")
        ease = ease or {0: 2, .25: 2.5, .5: 2, .75: 2, 1: 2}
        if tuck:
            ease = {**{k: v for k, v in ease.items() if k < tuck - .04}, tuck - .04: lin(tuck - .04, list(ease.items())), tuck + .02: .5, 1: .4}
        A = self.leg_axis()
        zw, drop = Z(waist), crotch * CM
        T = self.trunk({"waist": .6, "hip": seat, "seat": seat, "knee": seat}, 5.0, 0, 0, top=zw + .4)
        s, r = self.leg_r
        rad = [(x, y + lin(x, list(ease.items())) * CM) for x, y in zip(s, r)]
        near, el = self.b.sculpt, list(ease.items())
        G = self.snug(self.limb(A, rad), near, lambda P: fitted(lin(self.along(self.left(P), A)[0], el)) + .2 + 60 * np.clip(self.along(self.left(P), A)[0] - .93, 0, 1) + 14 * drop)
        T = self.snug(T, near, lambda P: .8 + fitted(seat) * step(P[:, 2], 8.1, 7.2) + 14 * drop, lambda P: P[:, 2] > 5.6)
        zc = 6.05 - drop

        def hull(P):
            return smin(smax(T(P), zc - P[:, 2], .3), G(P) + np.maximum(P[:, 2] - 6.6, 0), .18)
        L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])
        cut = dict(waist=lambda P: P[:, 2] - zw, ends=lambda P: np.where(P[:, 2] < zc, (self.along(self.left(P), A)[0] - length) * L, -1))
        xf, xb, yw = self._shell
        mid = lambda z: (np.interp(z, self.zz, xf) + np.interp(z, self.zz, xb)) / 2

        def grow(P):
            Q = self.left(P)
            z = Q[:, 2]
            w = step(z, 6.7, 5.6)[:, None]
            c = mid(z)
            U = np.stack([c + (Q[:, 0] - c) * full[0], Q[:, 1] * full[0], z], 1)
            t, _, ax, d = self.along(Q, A)
            B = ax + (Q - ax) * full[1] + (np.clip(t, 0, None) * L * (slack - 1))[:, None] * d
            R = U * (1 - w) + B * w
            R[:, 1] *= np.where(P[:, 1] < 0, -1, 1)
            return R
        pin = lambda P: np.maximum((np.abs(cut["waist"](P)) < .15) * 1.0 * ("waist" in pins), (np.abs(cut["ends"](P)) < .13) * 1.0 * ("ends" in pins))
        m = max(ease.values()) * CM + .9
        lo, hi = (-1.6 - m, -1.6 - m, .1), (1.6 + m, 1.6 + m, zw + .5)
        return self.make(label, mat, fabric, hull, lo, hi, cut, {}, grow, pin, dict(mid=mid, leg=A, R=1.2, zc=zc), h, frames, thick, cover, 0, **sim)

    def skirt(self, label="skirt", mat="cotton #6a3a2a", fabric=None, waist=8.1, hem="knee", ease=1.0, flare=6.0, full=(1.0, 1.25), slack=1.0, vents=(), cuts=None, pins=("waist",), h=.12, frames=36, thick=None, cover=False, box=2.2, pleats=None, **sim):
        """skirts, kilts, wrappers, sarongs, coat skirts, loincloths: a tube from the waist down. vents as in top(); pleats = (number all round, depth cm, from angle, to angle)"""
        fabric = fabric or (mat.split()[0] if mat.split()[0] in FABRIC else "cotton")
        zw, zh = Z(waist), Z(hem)
        T = self.trunk({"waist": ease, "hip": ease + .6, "seat": ease + .8, "knee": ease + .8}, zh, flare, 0, top=zw + .4, box=box)
        xf, xb, yw = self._shell
        mid = lambda z: (np.interp(z, self.zz, xf) + np.interp(z, self.zz, xb)) / 2
        cut, slits = dict(waist=lambda P: P[:, 2] - zw, hem=lambda P: zh - P[:, 2]), {}
        for i, v in enumerate(vents):
            a, zt, gap = np.radians(v[0]), Z(v[1]), (v[2] if len(v) > 2 else 1.0) * CM

            def f_vent(P, a=a, zt=zt, gap=gap):
                x, y = P[:, 0] - mid(P[:, 2]), P[:, 1]
                side, ahead = -x * np.sin(a) + y * np.cos(a), x * np.cos(a) + y * np.sin(a)
                w = np.minimum(zt - P[:, 2], .06 + gap * np.clip((zt - P[:, 2]) / max(zt - zh, .1), 0, 1))
                return np.where(ahead > 0, w - np.abs(side), -1)
            slits["vent%d" % i] = f_vent
        cut.update(cuts or {})

        def grow(P):
            z = P[:, 2]
            f = full[0] + (full[1] - full[0]) * np.clip((zw - z) / max(zw - zh, .2), 0, 1)
            c = mid(z)
            return np.stack([c + (P[:, 0] - c) * f, P[:, 1] * f, zw + (z - zw) * slack], 1)
        pin = lambda P: (np.abs(P[:, 2] - zw) < .16) * 1.0 * ("waist" in pins)
        m = flare * CM + 2.6
        return self.make(label, mat, fabric, T, (-m, -m, zh - .4), (m, m, zw + .5), cut, slits, grow, pin, dict(mid=mid, R=1.3), h, frames, thick, cover, 0, pleats=pleats and (*pleats, zw), **sim)

    def make(self, label, mat, fabric, hull, lo, hi, cut, slits, grow, pin, axes, h, frames, thick, cover, smooth, wear=True, areas=(), trunk_only=False, pleats=None, **sim):
        """shell -> cloth. hull(P) distance, cut/slits {name: fn > 0 where nothing is}, grow(P) -> true size, pin(P) -> 0..1;
        areas = [(fn, mat), ...]: parts of the cloth (fn(base points) < 0) in another material, with clean borders"""
        p = mesh_of(hull, h, lo, hi, mat, 0)
        keep = np.ones(len(p.fs) - 1, bool)
        for fn in cut.values():
            keep &= np.maximum.reduceat(fn(p.v)[p.lv], p.fs[:-1]) < h * 2.2
        p = big_piece(p.keep(keep))
        p.v = even(p)
        for fn in slits.values():                               # rows of points move onto the line, then the faces between are taken out
            for _ in range(3):
                f = fn(p.v)
                m = np.abs(f) < h * .62
                if m.any():
                    p.v[m] -= grad(fn, p.v[m], 1e-3) * f[m][:, None]
            p = p.keep(fn(p.centers()) < 1e-3)
        p = big_piece(p)
        base = p.v.copy()
        gap = FABRIC[fabric][4] * .5 + .12
        nb = neighbours(p)
        p.v = self.env.out(base, gap * CM)
        for k in (6, 3):                                        # rests softly on what is worn below
            p.v = self.env.out(base + spread(nb, p.v - base, k), gap * CM)
        rest = grow(base)
        i = rest - base
        rest = p.v + i
        q = p.copy()
        q.v = simulate(p, rest, pin(base), self.env, fabric, frames, **{**dict(gap=gap + .1), **sim})
        q.at = dict(base=base)
        if smooth:
            q.v = spread(neighbours(q), q.v, smooth)
        q = q.subsurf(1)
        q.v = self.env.out(q.v, gap * .7 * CM)
        if pleats:                                              # knife pleats: a saw round the body, deeper towards the hem
            k, dp, a0, a1, zt = (*pleats[:2], *(pleats[2:-1] or (-180, 180)), pleats[-1])
            B = q.at["base"]
            a = self.angle(B)
            w = (a / 360 * k) % 1
            on = step(np.minimum((a - a0) % 360, (a1 - a) % 360) / 6, 0, 1) if a1 - a0 < 360 else 1
            down = .35 + .65 * np.clip((zt - B[:, 2]) / 3, 0, 1)
            q.v = q.v + q.normals() * (dp * CM * on * down * np.where(w < .82, w / .82, (1 - w) / .18))[:, None]
        for n, fn in cut.items():
            q = clip(q, fn(q.at["base"]))
        for n, fn in slits.items():
            q = clip(q, fn(q.at["base"]) + .02)
        slits = {n: (lambda P, fn=fn: fn(P) + .02) for n, fn in slits.items()}
        q = crisp(big_piece(q))
        for fn, m in areas:
            f = fn(q.at["base"])
            if (f < 0).any() and (f > 0).any():
                a, b = clip(q, f), clip(q, -f)
                q = weld_at(b + (a.mat(m) if len(a.mats) == 1 else a.mat(m, np.ones(len(a.mi), bool))))
            elif (f < 0).all():
                q = q.mat(m)
        q.uv = self.unroll(q, axes)
        c = Cloth(q, {**cut, **slits}, axes)
        c.fabric, c.thick, c.label = fabric, (FABRIC[fabric][4] if thick is None else thick) * CM, label
        if wear:
            self.wear(c, cover=cover, trunk_only=trunk_only)
        return c

    def unroll(self, p, axes):
        """uv in units: along and round trunk and limbs"""
        B = p.at["base"][p.lv]
        own = np.repeat(np.arange(len(p.fs) - 1), np.diff(p.fs))
        cen = np.add.reduceat(B, p.fs[:-1]) / np.diff(p.fs)[:, None]
        x, y, z = B.T
        ang = lambda a, b: np.arctan2(b, a)
        a, ca = ang(x - axes["mid"](z), y), ang(cen[:, 0] - axes["mid"](cen[:, 2]), cen[:, 1])
        near = lambda a, c: c + (a - c + np.pi) % (2 * np.pi) - np.pi
        uv = np.stack([near(a, ca[own]) * axes["R"], z], 1)
        for k, zone in (("arm", None), ("leg", None)):
            if axes.get(k) is None:
                continue
            m = self.is_arm(cen) if k == "arm" else cen[:, 2] < axes["zc"] - .1
            ax = axes[k]
            L = np.linalg.norm(ax[1] - ax[0]) + np.linalg.norm(ax[2] - ax[1])

            def around(P):
                Q = self.left(P)
                t, r, c, d = self.along(Q, ax)
                e1 = np.cross(d, (1, 0, 0))
                e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
                e2 = np.cross(d, e1)
                q = Q - c
                return np.arctan2((q * e1).sum(1), (q * e2).sum(1)), t * L
            a1, t1 = around(B)
            a2, _ = around(cen)
            w = m[own]
            uv[w] = np.stack([near(a1, a2[own]) * (.5 if k == "arm" else .75), 10 - t1], 1)[w]
        return uv

    # ---- places on the body for areas and patterns
    def angle(self, P):
        """degrees round the trunk: 0 front, 90 left, 180 back"""
        xf, xb, _ = self.girth(P[:, 2])
        return np.degrees(np.arctan2(P[:, 1], P[:, 0] - (xf + xb) / 2))

    def limb_place(self, P, limb="arm"):
        """share of the way along arm or leg, and degrees round it (0 front, 90 outer side, 180 back, -90 inner side)"""
        ax = self.arm_axis() if limb == "arm" else self.leg_axis()
        Q = self.left(P)
        t, r, c, d = self.along(Q, ax)
        o = np.cross(d, (1.0, 0, 0))
        o /= np.linalg.norm(o, axis=1, keepdims=True)
        o *= np.where(o[:, 1:2] < 0, -1, 1)
        f = np.cross(o, d)
        f *= np.where(f[:, :1] < 0, -1, 1)
        q = Q - c
        return t, np.degrees(np.arctan2((q * o).sum(1), (q * f).sum(1))), r

    def stripe(self, width=4, limb="leg", at=90):
        """area: a stripe down the outside of legs or arms, width in cm"""
        def fn(P):
            t, a, r = self.limb_place(P, limb)
            on = (self.b.arm(P) > .5) if limb == "arm" else (P[:, 2] < 8.6)
            y = P[:, 2] > 6.6                                   # over the hip the stripe runs straight up
            d = np.abs((a - at + 180) % 360 - 180) * np.pi / 180 * r
            if limb == "leg":
                b = np.abs((self.angle(P * (1, 0, 1) + np.abs(P) * (0, 1, 0)) - at + 180) % 360 - 180) * np.pi / 180 * 1.2
                k = step(P[:, 2], 6.0, 7.0)
                d = d * (1 - k) + b * k
            return np.where(on, d - width * CM / 2, 1)
        return fn

    def below(self, limb="arm", t=.8):
        """area: everything beyond share t of the arm or leg"""
        L = 4.5 if limb == "arm" else 6.0
        return lambda P: np.where((self.b.arm(P) > .5) if limb == "arm" else (P[:, 2] < 6.2), (t - self.limb_place(P, limb)[0]) * L, 1)

    # ---- tailoring on a draped garment (c = what top(), legs(), skirt() return)
    def front(self, c, y, z, back=False):
        """places on the shell of c at sideways distance y and height z (units), seen from the front (or back)"""
        tree = c._tree()[0]
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        s = -1.0 if back else 1.0
        out = []
        xf, xb, _ = self.girth(z.ravel())
        for a, b, m in zip(y.ravel(), z.ravel(), (xf + xb) / 2):
            for d in (0, .03, -.03, .06, -.06, .1, -.1, .16, -.16, .25, -.25):    # an open front: the nearest edge
                h = tree.ray_cast((6 * s, a + d, b), (-s, 0, 0))
                if h[0] is not None and (h[0][0] - m) * s > -.05:
                    break
            else:
                h = tree.find_nearest((m + 1.0 * s, a, b))
            out.append(h[0])
        return np.array(out, float).reshape(y.shape + (3,))

    def on_arm(self, c, t, a, side=1):
        """places on a sleeve's shell: share t of the way, degrees a round it (0 front, 90 outer side)"""
        A, B, C = self.arm_axis()
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
        s = t[..., None] * (l1 + l2)
        d = np.where(s < l1, (B - A) / l1, (C - B) / l2)
        k = np.where(s < l1, A + (B - A) / l1 * s, B + (C - B) / l2 * (s - l1))
        o = np.cross(d, (1.0, 0, 0))
        o /= np.linalg.norm(o, axis=-1, keepdims=True)
        o = o * np.where(o[..., 1:2] < 0, -1, 1)
        f = np.cross(o, d)
        f = f * np.where(f[..., :1] < 0, -1, 1)
        e = f * np.cos(a)[..., None] + o * np.sin(a)[..., None]
        tree = c._tree()[0]
        out = []
        far = np.interp(t, *self.arm_r).ravel() + .55
        for m, v, r in zip((k * (1, side, 1)).reshape(-1, 3), (e * (1, side, 1)).reshape(-1, 3), far):
            h = tree.ray_cast(m + v * .02, v, r)
            out.append(np.array(h[0]) if h[0] is not None else m * np.nan)
        out = np.array(out, float).reshape(t.shape + (3,))
        bad = np.isnan(out[..., 0])
        if bad.any():                                           # nothing there (rim): same distance as the neighbours
            r = np.linalg.norm(out - k * (1, side, 1), axis=-1)
            r = np.where(bad, np.nanmedian(r) if (~bad).any() else .4, r)
            out = np.where(bad[..., None], k * (1, side, 1) + e * (1, side, 1) * r[..., None], out)
        return out

    def panel(self, c, B, mat, lift=.15, thick=.25, label=None, round_=0.0, wear=True, swell=0.0):
        """a piece of cloth or leather sewn on c. B: places on the shell (rows, columns, 3), e.g. from front() or on_arm(); swell: cm it bulges in the middle"""
        r, k = B.shape[:2]
        up = np.sin(np.linspace(0, np.pi, r))[:, None] * np.sin(np.linspace(0, np.pi, k))[None] * swell
        P, N = c.at(B.reshape(-1, 3), (lift + up.ravel()) * CM + c.thick)
        g = grid(P.reshape(r, k, 3), mat=mat)
        if (g.normals() * N).sum() < 0:
            g = g.flip()
        g.at["base"] = B.reshape(-1, 3)
        g.w = self._from(c, P)
        s = thicken(g, thick * CM, 0)
        if wear:
            self.layer(s, label or c.label + "_trim", None, False, grow=False)
        return s

    def _from(self, c, P, rigid=False):
        if getattr(c, "kd", None) is None:
            c.kd = KDTree(len(c.part.v))
            for i, q in enumerate(c.part.v):
                c.kd.insert(q, i)
            c.kd.balance()
        i = np.array([c.kd.find(q)[1] for q in P])
        return {b: x[i] for b, x in c.part.w.items() if x[i].max() > .004}

    def flat(self, c, y0, y1, z0, z1, mat, back=False, rows=None, slant=0.0, **kw):
        """rectangular panel in cm sideways (y0..y1, + = left) and heights z0..z1 (units); y0, y1 may be (bottom, top) pairs for slanting sides"""
        n = rows or max(4, int(abs(z1 - z0) / .12))
        t = np.linspace(0, 1, n)
        a, b = (np.interp(t, [0, 1], np.broadcast_to(np.asarray(v, float), 2)) * CM for v in (y0, y1))
        k = max(4, int(np.abs(b - a).max() / .1))
        u = np.linspace(0, 1, k)
        Y = a[:, None] * (1 - u) + b[:, None] * u
        Zz = (z0 + (z1 - z0) * t)[:, None] + slant * CM * (u - .5)[None]
        return self.panel(c, self.front(c, Y, Zz, back), mat, **kw)

    def pocket(self, c, y, z, w=13, h=14, flap=5, mat=None, back=False, button="brass", swell=.8, point=0.0, **kw):
        """patch pocket with flap, centre top at sideways y (cm) and height z"""
        m = mat or c.part.mats[0]
        H = Z(z)
        self.flat(c, y - w / 2, y + w / 2, H - h * CM, H, m, back, swell=swell, **kw)
        if flap:
            n, k = max(4, int(flap / 1.2)), 9
            u = np.linspace(-1, 1, k)
            Y = np.repeat(((y + u * w * .52) * CM)[None], n, 0)
            d = np.linspace(-.6, flap, n)[:, None] + np.linspace(0, 1, n)[:, None] * (point * (1 - np.abs(u)))[None]
            self.panel(c, self.front(c, Y, H - d * CM, back), m, lift=.45 + swell * .5, thick=.3)
            if button:
                self.buttons(c, self.front(c, [y * CM], [H - (flap + point - 1.6) * CM], back), button, .75, lift=.8 + swell * .6)

    def buttons(self, c, B, mat="brass", r=.9, lift=.05, kind="dome", label="buttons"):
        """B: places on the shell (n, 3); r = radius in cm; kind dome, flat, knot, toggle"""
        P, N = c.at(B, c.thick + lift * CM)
        q = dict(dome=lambda: lathe([(r * .85, 0), (r, .12 * r), (r * .96, .3 * r), (r * .6, .5 * r), (0, .58 * r)], 14, mat),
                 flat=lambda: lathe([(r, 0), (r, .22 * r), (r * .9, .3 * r), (r * .72, .24 * r), (0, .22 * r)], 14, mat),
                 knot=lambda: ball(r, mat, 10).move(0, 0, r * .7), toggle=lambda: tube([(-1.9 * r, 0, r * .6), (0, 0, r * .75), (1.9 * r, 0, r * .6)], [.45 * r, .6 * r, .45 * r], 8, mat).rot("z", 90))[kind]().scale(CM)
        out = []
        W = self._from(c, P)
        for i, (p, n) in enumerate(zip(P, N)):
            f = frame(n, (0, 0, 1))
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p
            out.append(q.xf(m).skin({b: x[i] for b, x in W.items() if x[i] > .02}))
        s = join(out)
        self.layer(s, label, None, False, grow=False)
        return s

    def row(self, c, y, z0, z1, n, mat="brass", r=.9, back=False, **kw):
        """n buttons one below the other at sideways y (cm); y may be a pair (top, bottom)"""
        t = np.linspace(0, 1, n)
        a = np.broadcast_to(np.asarray(y, float), 2)
        return self.buttons(c, self.front(c, (a[0] + (a[1] - a[0]) * t) * CM, Z(z0) + (Z(z1) - Z(z0)) * t, back), mat, r, **kw)

    def lace(self, c, B, mat="gold", width=1.0, thick=.12, lift=.08, label=None):
        """braid or tape along places B (n, 3) on the shell"""
        B = path(B, max(6, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / .1)))
        P, N = c.at(B, c.thick + lift * CM)
        for _ in range(2):
            N[1:-1] = N[1:-1] * .5 + (N[:-2] + N[2:]) * .25
        T = np.gradient(P, axis=0)
        S = np.cross(N, T)
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        w, t = width * CM / 2, thick * CM
        rows = np.stack([P - S * w, P - S * w * .8 + N * t, P + S * w * .8 + N * t, P + S * w], 1)
        g = grid(rows, mat=mat)
        g = g if (g.normals() * np.repeat(N, 4, 0)).sum() > 0 else g.flip()
        g.w = self._from(c, g.v)
        self.layer(g, label or c.label + "_lace", None, False, grow=False)
        return g

    def trim(self, c, edge, mat="gold", width=1.2, side=None, inset=.3, thick=.15, lift=.06, fold=True):
        """binding or lace along a cut edge of c: neck, hem, cuff, front, vent0 ...; side +1 left / -1 right; inset: cm from the rim (0 with fold: wraps round the rim)"""
        for B, N, closed in c.edges(edge, side, n=.1, base=True):
            for _ in range(6):
                B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
            T = np.roll(B, -1, 0) - np.roll(B, 1, 0) if closed else np.gradient(B, axis=0)
            M = self._shell_normals(c, B)
            I = np.cross(M, T)
            I /= np.maximum(np.linalg.norm(I, axis=1, keepdims=True), 1e-9)
            t, k = c.thick + lift * CM, thick * CM
            a, b = inset * CM, (inset + width) * CM
            m = max(2, int(width / .9))
            out, at = [], np.linspace(0, 1, m + 3)
            for x in at:
                P, n = c.at(B + I * (a + (b - a) * x), 0)
                out.append(P + n * (t if x in (0, 1) else t + k))
            if inset <= 0 and fold:
                P, n = c.at(B, 0)
                J = out[1] - out[0]
                J /= np.maximum(np.linalg.norm(J, axis=1, keepdims=True), 1e-9)
                out = [P + J * width * .5 * CM - n * k, P - J * k * .8 - n * k * .5, P - J * k + n * c.thick * .6] + out[1:]
            g = grid(np.stack(out, 1), mat=mat, wrap_rows=closed)
            m = len(out)
            g = g if (g.normals() * np.repeat(N, m, 0)).reshape(-1, m, 3)[:, m - 2].sum() > 0 else g.flip()
            g.w = self._from(c, g.v)
            self.layer(g, c.label + "_trim", None, False, grow=False)

    def _shell_normals(self, c, B):
        """normals of the smooth shell (before draping)"""
        if getattr(c, "bn", None) is None:
            q = Part(c.part.at["base"], lv=c.part.lv, fs=c.part.fs)
            c.bn = q.normals()
        tree, tri, _ = c._tree()
        return c.bn[[tri[tree.find_nearest(q)[2], 0] for q in B]]

    def collar(self, c, height=4.5, fall=0.0, mat=None, thick=None, lean=.12, spread=.6, point=0.0, open_=0.0, label=None, edge="neck", roll=.35, reach=.9):
        """collar on the neck edge. height = stand (cm); fall = length of the turned-down part (0: standing collar); point = extra length of its front corners; lean: inwards tilt; open_: cm left free at the front, reach: cm its ends go beyond the neck edge"""
        m = mat or c.part.mats[0]
        P, N, closed = c.edge(edge)
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        n = max(24, int(L / .09))
        P, N, closed = c.edge(edge, n=n)
        front = P[:, 0].argmax()
        if closed:                                              # starts and ends at the front
            P, N = np.roll(P, -front, 0), np.roll(N, -front, 0)
            P = np.concatenate([P, P[:1]])
        for _ in range(6):
            P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
        if not closed and reach:
            a, b = P[0] - P[3], P[-1] - P[-4]
            P = np.concatenate([P[:1] + a / np.linalg.norm(a) * reach * CM * (1, 1, .5), P, P[-1:] + b / np.linalg.norm(b) * reach * CM * (1, 1, .5)])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        if open_:
            keep = np.linspace(open_ * CM, s[-1] - open_ * CM, len(P))
            P = np.stack([np.interp(keep, s, P[:, k]) for k in range(3)], 1)
            s = keep - keep[0]
        ax = np.array([.18, 0])
        o = np.concatenate([P[:, :2] - ax, np.zeros((len(P), 1))], 1)
        o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        up = np.array([.10, 0, 1.0])
        up = np.repeat((up / np.linalg.norm(up))[None], len(P), 0) - o * lean
        h, t = height * CM, (c.thick if thick is None else thick * CM)
        rows = [P + up * h * x - o * .01 for x in np.linspace(-.12, 1, 6)]
        if fall:
            f = fall * CM
            e = np.minimum(s, s[-1] - s) / max(s[-1] / 2, 1e-6)
            corner = np.clip(1 - e / .28, 0, 1) ** 1.5
            down = np.array([0, 0, -1.0])
            topc = rows[-1]
            for a in (30, 75, 120):
                a = np.radians(a)
                rows.append(topc + up * np.sin(a) * roll * CM + o * (1 - np.cos(a)) * roll * CM)
            q = rows[-1]
            for x in np.linspace(.2, 1, 6):
                l = f * x + point * CM * corner * x
                rows.append(q + down * l[:, None] + o * (spread * CM * x + t * .5 + .10 * x * f)[None if np.ndim(x) else ...])
        g = grid(np.stack(rows), mat=m)
        if fall:                                                # lies on the shoulders
            k = len(rows) - 6
            v = g.v.reshape(len(rows), -1, 3)
            for i in range(k, len(rows)):
                v[i] = self.env.out(v[i], .02 + t)
            g.v = v.reshape(-1, 3)
        mid = g.v.reshape(len(rows), -1, 3)[3]
        nn = g.normals().reshape(len(rows), -1, 3)[3]
        if (nn * o).sum() < 0:
            g = g.flip()
        g.w = self.weights(g, at=np.tile(P, (len(rows), 1)) * (1, 1, 1), smooth=2).w
        if g.w.get("Neck") is None:
            g.w["Neck"] = np.zeros(len(g.v))
        x = np.tile(np.repeat(np.linspace(0, 1, 6), len(P)), 1)
        x = np.concatenate([x, np.ones(len(g.v) - len(x))]) * .35                 # the top of the collar follows the neck a little
        for b in g.w:
            g.w[b] = g.w[b] * (1 - x)
        g.w["Neck"] = g.w["Neck"] + x
        p = thicken(g, t, 0)
        self.layer(p, label or c.label + "_collar", None, False, grow=False)
        return p

    def cuffs(self, c, height=9, mat=None, out=.8, flare=.6, thick=None, slit=None, buttons=0, button="brass", label=None, up=True, dip=0.0):
        """turned-back cuffs: height up the sleeve (cm), out = how far they stand off, flare = more at the open end; slit = degrees where they are open (None closed); dip = cm the upper edge rises to a point on the outside"""
        m = mat or c.part.mats[0]
        S, E, H = self.arm_axis()
        L = (np.linalg.norm(E - S) + np.linalg.norm(H - E)) / CM
        f = c.part.at["base"]
        a = self.b.arm(f) > .5
        end = np.percentile(self.limb_place(f[a])[0], 99) - .012
        for side in (1, -1):
            n = 40
            ang = np.linspace(-180, 180, n + 1) if slit is None else np.linspace(slit + 7, slit + 353, n + 1)
            r = max(5, int(height / 1.3))
            rows = []
            for i in range(r + 1):
                x = i / r
                d = np.maximum(0, 1 - np.abs((ang - 90 + 180) % 360 - 180) / 70) * dip
                t = end - (height + d) * x / L
                B = self.on_arm(c, t, ang, side)
                P, N = c.at(B, 0)
                rows.append((P, N, x))
            C = [p.mean(0) for p, _, _ in rows]
            V = []
            for (P, N, x) in rows:                              # even rings: cuffs are stiff
                cc = P[:-1].mean(0) if slit is None else P.mean(0)
                rr = np.linalg.norm(P - cc, axis=1)
                rm = np.maximum(rr, rr.mean() * .97)
                V.append(cc + (P - cc) / np.maximum(rr, 1e-6)[:, None] * (rm + c.thick + (out * .6 + (flare + out * .4) * x) * CM)[:, None])
            V = np.array(V)
            first = V[:1] * .55 + np.array([rows[0][0]]) * .45
            V = np.concatenate([first, V])
            if slit is None:
                g = grid(V[:, :-1], wrap=True, mat=m)
                k = n
            else:
                g = grid(V, mat=m)
                k = n + 1
            ce = V.mean(1)[np.repeat(np.arange(len(V)), k)]
            if (g.normals() * (g.v - ce)).sum() < 0:
                g = g.flip()
            g.w = self._from(c, g.v)
            p = thicken(g, (c.thick if thick is None else thick * CM), 0)
            self.layer(p, label or c.label + "_cuffs", None, False, grow=False)
            if buttons:
                for i in range(buttons):
                    x = (i + .7) / (buttons + .4)
                    B = self.on_arm(c, np.array([end - height * (x if dip else .75) / L]), np.array([(slit or 0) + (22 if dip or slit else (i - (buttons - 1) / 2) * 30 + 90)]), side)
                    self.buttons(c, B, button, .85, lift=(out + flare * x) + .35)

    # ---- things on top of the clothes
    @property
    def core(self):
        """the outside without the arms"""
        if self._core is None:
            cut = []
            for p in self.env.layers:
                m = np.maximum.reduceat(self.b.arm(p.v)[p.lv], p.fs[:-1]) < .55
                if m.any():
                    cut.append(p.keep(m))
            self._core = Shape(cut)
        return self._core

    def spot(self, angle, z):
        """points on the outside of the trunk (or skirts) at angles (degrees) and heights -> points, normals"""
        a, z = np.broadcast_arrays(np.radians(np.asarray(angle, float)), np.asarray(z, float))
        xf, xb, yw = self.girth(z.ravel())
        c = (xf + xb) / 2
        d = np.stack([np.cos(a.ravel()), np.sin(a.ravel()), 0 * c], 1)
        far = np.sqrt(((xf - xb) / 2 * d[:, 0]) ** 2 + (yw * d[:, 1]) ** 2) + .8
        P, N = [], []
        for o, e, r, h in zip(c, d, far, z.ravel()):
            m = np.array([o, 0, h])
            hit = self.core.tree.ray_cast(m + e * r, -e, r)
            if hit[0] is None:
                hit = self.core.tree.find_nearest(m + e * r * .7)
            P.append(hit[0]), N.append(hit[1])
        return np.array(P).reshape(a.shape + (3,)), np.array(N).reshape(a.shape + (3,))

    def lay(self, P, width, mat="leather #2a1a12", thick=.3, closed=False, lift=.15, shape=None, tight=30, crown=.0, rigid_row=True, edge=.35, wear=True, label="straps", taper=None):
        """a strap or ribbon along points near the body, pulled tight over everything worn. width, thick, lift in cm. Returns (part, points, normals)"""
        sh = shape or self.core
        w, t, g = width * CM, thick * CM, lift * CM
        L = np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1).sum()
        Q = path(P, max(8, int(L / .11)), closed)
        for i in range(tight):
            m = (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) / 2
            if not closed:
                m[0], m[-1] = Q[0], Q[-1]
            Q = sh.out(Q + (m - Q) * .5, g)
        T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0) if closed else np.gradient(Q, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = sh.near(Q)[1]
        for _ in range(4):
            a, b = (np.roll(N, 1, 0), np.roll(N, -1, 0)) if closed else (np.concatenate([N[:1], N[:-1]]), np.concatenate([N[1:], N[-1:]]))
            N = N * .4 + (a + b) * .3
        N -= T * (N * T).sum(1, keepdims=True)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        S = np.cross(N, T)
        tp = np.ones(len(Q)) if taper is None else np.interp(np.linspace(0, 1, len(Q)), *zip(*taper))
        l = np.maximum(g - sh.near(Q - S * (w / 2 * tp)[:, None])[2], 0)
        r = np.maximum(g - sh.near(Q + S * (w / 2 * tp)[:, None])[2], 0)
        mid = np.maximum(g - sh.near(Q)[2], 0)
        l, r = np.minimum(l, w), np.minimum(r, w)
        up = np.maximum(mid - (l + r) / 2, 0)
        l, r = l + up, r + up
        for _ in range(3):
            f = (lambda x: x * .5 + (np.roll(x, 1) + np.roll(x, -1)) * .25) if closed else (lambda x: np.convolve(np.pad(x, 1, "edge"), (.25, .5, .25), "valid"))
            l, r = np.maximum(f(l), l * .6), np.maximum(f(r), r * .6)
        e = min(edge * t, w * .2)
        prof = [(-w / 2, 0), (-w / 2, t * .55), (-w / 2 + e, t), (0, t + crown * CM), (w / 2 - e, t), (w / 2, t * .55), (w / 2, 0)]
        rows = np.stack([Q + S * (x * tp)[:, None] + N * (h + l * (.5 - x / w) + r * (.5 + x / w))[:, None] for x, h in prof], 1)
        p = grid(rows, wrap=True, mat=mat, wrap_rows=closed, caps=not closed)
        if volume(p) < 0:
            p = p.flip()
        c = np.linalg.norm(np.diff(np.concatenate([Q, Q[:1]]) if closed else Q, axis=0), axis=1)
        p = self.weights(p, smooth=2)
        if wear:
            top = grid(np.stack([Q + S * (x * tp)[:, None] + N * (t + l * (.5 - x / w) + r * (.5 + x / w))[:, None] for x in (-w / 2, 0, w / 2)], 1), wrap_rows=closed)
            top = top if (top.normals() * np.repeat(N, 3, 0)).sum() > 0 else top.flip()
            top.w = {k: x[np.repeat(np.arange(len(Q)), 3) * len(prof) + 3] for k, x in p.w.items()}
            self.layer(p, label, None, False, grow=top)
        return p, Q + N * (t + (l + r)[:, None] / 2), N

    def belt(self, z="waist", width=4.5, mat="leather #2a1a12", tilt=0.0, label="belt", **kw):
        """closed belt round the trunk; tilt: cm the front hangs lower"""
        a = np.linspace(-180, 180, 72, endpoint=False)
        h = Z(z) - np.cos(np.radians(a)) * tilt * CM * .5
        P = self.spot(a, h)[0]
        P[:, :2] = hull2(P[:, :2])
        return self.lay(P, width, mat, closed=True, label=label, **kw)

    def sling(self, side=1, low=-80, z=7.6, width=5.5, mat="leather #e8e0cc", over=.92, label="crossbelt", **kw):
        """cross-belt over one shoulder (side 1 = left) down to the other hip at angle low and height z; over = distance from the neck on the shoulder (units)"""
        lp, _ = self.spot(low, z)
        sp = self.core.near([[.05, over * side, 11.0]])[0][0]
        f, b = self.spot(low * .45 + 12 * side, z * .45 + 9.6 * .55)[0], self.spot(180 + (low - 180 * np.sign(low)) * .45 if low else 180, z * .45 + 9.6 * .55)[0]
        c = np.array([.2, 0, 0]) + (lp + sp) / 2 * (0, 1, 1)
        e1 = (sp - lp) / np.linalg.norm(sp - lp)
        e2 = np.array([1.0, 0, 0]) - e1 * e1[0]
        e2 /= np.linalg.norm(e2)
        c = (sp + lp) / 2
        c[0] = .2
        P = []
        for t in np.linspace(0, 2 * np.pi, 60, endpoint=False):
            d = e1 * np.cos(t) + e2 * np.sin(t)
            hit = self.core.tree.ray_cast(c + d * 5, -d, 5)
            q = [np.array(hit[0]) if hit[0] is not None else c + d]
            P.append(q[0])
        P = np.array(P)
        uv = np.stack([(P - c) @ e1, (P - c) @ e2], 1)
        uv = hull2(uv)
        P = c + uv[:, :1] * e1 + uv[:, 1:] * e2
        return self.lay(P, width, mat, closed=True, label=label, **kw)

    def band(self, bone="LArm", t=.5, width=3, mat="leather #2a1a12", slack=.0, label="bands", **kw):
        """ring round an arm or leg; bone LArm RArm LLeg RLeg, t share of the way to wrist / ankle"""
        side = 1 if bone[0] == "L" else -1
        ax = self.arm_axis() if "Arm" in bone else self.leg_axis()
        A, B, C = ax
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        s = t * (l1 + l2)
        c, d = (A + (B - A) / l1 * s, (B - A) / l1) if s < l1 else (B + (C - B) / l2 * (s - l1), (C - B) / l2)
        e1 = np.cross(d, (0, 0, 1.0)) if abs(d[2]) < .95 else np.array([1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        P = []
        for a in np.linspace(0, 2 * np.pi, 28, endpoint=False):
            e = e1 * np.cos(a) + e2 * np.sin(a)
            o = (c + e * 1.05) * (1, side, 1)
            hit = self.env.tree.ray_cast(o, -e * (1, side, 1), 1.05)
            P.append(hit[0] if hit[0] is not None else o - e * (1, side, 1) * .6)
        return self.lay(np.array(P), width, mat, closed=True, shape=self.env, label=label, **kw)

    def put(self, part, angle=None, z=None, at=None, turn=0.0, lift=0.0, upright=.5, label="gear", shape=None, grow=False, rigid=True):
        """hangs a rigid thing on the outside. The part is modelled with its back on the plane x = 0, looking to +X, top +Z, origin where it touches.
        Place: angle and height on the trunk, or at = a point nearby. turn: degrees round the outward axis; upright 0..1: follows the slope of the surface (0) or stays upright (1)"""
        sh = shape or (self.core if at is None else self.env)
        c, n = self.spot(angle, Z(z)) if at is None else [q[0] for q in sh.near([at])[:2]]
        n = np.array(n) * (1, 1, 1 - upright)
        n /= np.linalg.norm(n)
        up = np.array([0, 0, 1.0]) if abs(n[2]) < .95 else np.array([1.0, 0, 0])
        y = np.cross(up, n)
        y /= np.linalg.norm(y)
        R = np.stack([n, y, np.cross(n, y)], 1) @ rot("x", turn)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = R, np.array(c) + n * lift * CM
        q = part.xf(m)
        q = self.weights(q, at=np.repeat(np.array(c)[None], 4, 0) if rigid else None, rigid=rigid) if not rigid else self.weights(q, at=np.array(c)[None] + np.random.default_rng(1).normal(0, .15, (12, 3)), rigid=True)
        self.layer(q, label, None, False, grow=grow)
        return q, m

    # ---- wearing
    def weights(self, part, at=None, smooth=3, rigid=False):
        """weights of the clothes (or skin) below"""
        P = part.v if at is None else at
        t = self._wtree()
        p = part.copy()
        W = self.env.part.w
        if rigid:
            i = [t.find(q)[1] for q in P[:: max(1, len(P) // 40)]]
            w = {k: float(x[i].mean()) for k, x in W.items()}
            top = sorted(w, key=lambda k: -w[k])[:4]
            s = sum(w[k] for k in top)
            return p.skin({k: w[k] / s for k in top if w[k] / s > .02})
        i = np.array([t.find(q)[1] for q in P])
        n = list(W)
        M = np.stack([W[k][i] for k in n], 1)
        if smooth:
            nb = neighbours(p)
            M = spread(nb, M, smooth)
            low = step(P[:, 2], 6.6, 5.6)                       # skirts: the two legs blend softly
            if low.max() > 0 and part.at.get("skirt") is not None:
                M = M * (1 - low[:, None]) + spread(nb, M, 40) * low[:, None]
        M /= np.maximum(M.sum(1, keepdims=True), 1e-6)
        p.w = {k: M[:, j] for j, k in enumerate(n) if M[:, j].max() > .004}
        return p

    def _wtree(self):
        if getattr(self.env, "wt", None) is None:
            t = KDTree(len(self.env.part.v))
            for i, c in enumerate(self.env.part.v):
                t.insert(c, i)
            t.balance()
            self.env.wt = t
        return self.env.wt

    def wear(self, c, cover=True, trunk_only=False):
        """thickness, weights, and the garment becomes part of the outside. trunk_only: hangs from the trunk, the arms do not move it"""
        p = c.part.copy()
        p = self.weights(p, at=p.at["base"], smooth=5)
        if trunk_only:
            z = step(p.at["base"][:, 2], 8.6, 9.8)
            for b in [b for b in p.w if b[1:] in ("Arm", "Forearm", "Hand", "Shoulder") or "Twist" in b or "Finger" in b]:
                x = p.w.pop(b)
                p.w["Ribcage"] = p.w.get("Ribcage", 0) + x * z
                p.w["Spine1"] = p.w.get("Spine1", 0) + x * (1 - z)
            low = step(p.at["base"][:, 2], 8.4, 5.0) * .55      # a hanging cloak follows the legs only half
            for b in [b for b in p.w if b[1:] in ("Leg", "Shin", "Foot", "Toe1")]:
                x = p.w[b] * low
                p.w[b] = p.w[b] - x
                p.w["Pelvis"] = p.w.get("Pelvis", 0) + x
        c.part = p
        s = thicken(p, c.thick)
        face = p.copy()
        face.v = p.v + p.normals() * c.thick
        self.layer(s, c.label, c, cover, face)
        return s

    def layer(self, s, label, cloth=None, cover=True, grow=True):
        """adds a finished part; grow: later garments and straps lie over it (True, or the outer face as a Part)"""
        self.layers.append(dict(label=label, part=s, cloth=cloth, cover=cover))
        if grow is not False:
            g = s if grow is True else grow
            core = self._core
            self.env = self.env.plus(g)
            if len(g.v) > 1500:
                self._measure()
            elif core is not None:                              # small things: only the list of layers grows
                m = np.maximum.reduceat(self.b.arm(g.v)[g.lv], g.fs[:-1]) < .55
                self._core = core.plus(g.keep(m)) if m.any() else core

    def dress(self, f, skin=True, cull=.32):
        """hands everything to a Figure; hidden faces are left out"""
        parts = ([dict(label="skin", part=self.b.part, cover=False)] if skin else []) + self.layers
        trees = [BVHTree.FromPolygons(l["part"].v.tolist(), [q.tolist() for q in l["part"].faces()]) if l["cover"] else None for l in parts]
        for i, l in enumerate(parts):
            p, up = l["part"], [t for t in trees[i + 1:] if t is not None]
            if up and cull:
                N = p.normals()
                seen = np.array([not any(t.ray_cast(q + n * .012, n, cull)[0] is not None for t in up) for q, n in zip(p.v, N)], float)
                seen = spread(neighbours(p), seen, 4)
                m = np.maximum.reduceat(seen[p.lv], p.fs[:-1]) > .02
                if not m.any():
                    continue
                p = p.keep(m)
            f.add(p, l["label"])
        return f


def weld_at(p, d=1e-5):
    """joins points that lie in the same place"""
    k = np.round(p.v / d / 10).astype(np.int64)
    _, first, back = np.unique(k, axis=0, return_index=True, return_inverse=True)
    q = p.copy()
    q.v, q.lv = p.v[first], back.reshape(-1)[p.lv]
    q.w = {b: x[first] for b, x in p.w.items()}
    q.at = {b: x[first] for b, x in p.at.items()}
    return q


def volume(p):
    t, _ = p.tris()
    a, b, c = (p.v[p.lv[t[:, i]]] for i in range(3))
    return float((np.cross(a, b) * c).sum() / 6)


def hull2(P):
    """points round a closed outline, moved out to its convex hull (a taut belt)"""
    c = P.mean(0)
    Q = P - c
    a = np.arctan2(Q[:, 1], Q[:, 0])
    S = sorted(map(tuple, Q.tolist()))
    half = lambda pts: [h for h in _chain(pts)]
    H = np.array(half(S)[:-1] + half(S[::-1])[:-1])
    out = []
    for q, t in zip(Q, a):
        d = np.array([np.cos(t), np.sin(t)])
        best = np.linalg.norm(q)
        A, B = H, np.roll(H, -1, 0)
        e = B - A
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        k = np.where(np.abs(den) > 1e-9, (A[:, 0] * e[:, 1] - A[:, 1] * e[:, 0]) / np.where(np.abs(den) > 1e-9, den, 1), -1)
        s = np.where(np.abs(den) > 1e-9, (A[:, 0] * d[1] - A[:, 1] * d[0]) / np.where(np.abs(den) > 1e-9, den, 1), -1)
        ok = (k > 0) & (s >= -1e-6) & (s <= 1 + 1e-6)
        out.append(d * max(best, k[ok].max() if ok.any() else 0))
    return np.array(out) + c


def _chain(pts):
    h = []
    for p in pts:
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
            h.pop()
        h.append(p)
    return h


def thicken(p, t, back=9):
    """cloth of thickness t: outer face, rounded rim, and the inner face as far as one can look in (back = faces from the rim; 0 = everywhere)"""
    n = p.normals()
    nb = neighbours(p)
    n = spread(nb, n, 2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    rs = rims(p)
    k = len(p.v)
    out = p.copy()
    out.v = p.v + n * t
    if not rs:
        return out
    near = np.zeros(k)
    near[np.concatenate(rs)] = 1
    near = spread(nb, near, back) > 1e-5 if back else np.ones(k, bool)
    inner = p.keep(np.minimum.reduceat(near[p.lv], p.fs[:-1])).flip()
    parts = [out, inner]
    for r in rs:
        if len(r) < 3:
            continue
        m = p.v[r] + n[r] * t * .5
        d = np.roll(p.v[r], -1, 0) - np.roll(p.v[r], 1, 0)
        o = np.cross(d, n[r])
        o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        rows = np.stack([p.v[r] + n[r] * t, m + n[r] * t * .32 + o * t * .38, m + o * t * .55, m - n[r] * t * .32 + o * t * .38, p.v[r]])
        q = grid(rows, wrap=True, mat=p.mats[0], flip=True)
        ln = np.linalg.norm(np.diff(p.v[r], axis=0, append=p.v[r][:1]), axis=1)
        gapped = np.tile(ln < .5, 4)                            # a rim that is not a closed loop has one long jump
        q = q.keep(gapped) if not gapped.all() else q
        used = np.tile(r, 5)
        if not gapped.all():
            full = grid(rows, wrap=True)
            u = np.zeros(len(full.v), bool)
            u[full.lv[np.repeat(gapped, 4)]] = True
            used = used[u]
        q.w = {b: x[used] for b, x in p.w.items()}
        q.at = {b: x[used] for b, x in p.at.items()}
        parts.append(q)
    return join(parts)


def even(p, n=4):
    """evens out the mesh of a shell (rims stay)"""
    nb = neighbours(p)
    r = rims(p)
    fix = np.zeros(len(p.v), bool)
    if r:
        fix[np.concatenate(r)] = True
    v = p.v
    for i in range(n):
        v = np.where(fix[:, None], v, spread(nb, v, 1, .4))
        v = np.where(fix[:, None], v, v - (spread(nb, v, 1, 0) - v) * .28)       # keeps the volume
    return v.astype(float)


def big_piece(p, share=.08):
    """drops loose crumbs"""
    n = len(p.v)
    a = np.arange(n)
    ln = np.diff(p.fs)
    first = np.repeat(p.lv[p.fs[:-1]], ln)
    e0, e1 = p.lv, first
    for _ in range(200):
        m = np.minimum(a[e0], a[e1])
        b = a.copy()
        np.minimum.at(b, e0, m)
        np.minimum.at(b, e1, m)
        b = b[b]
        if (b == a).all():
            break
        a = b
    ids, c = np.unique(a, return_counts=True)
    ok = np.isin(a, ids[c > share * c.max()])
    return p if ok.all() else p.keep(ok[p.lv[p.fs[:-1]]])
