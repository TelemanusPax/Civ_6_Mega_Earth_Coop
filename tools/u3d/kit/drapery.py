"""More things an Outfit (garment.py) can wear: tight covers, sashes, hanging cloth, capes, ponchos, wraps, puttees, neckcloths, cords, fringes, beads.
All sizes in cm, heights as names or units (see garment.HEIGHTS), angles in degrees round the body: 0 front, 90 left, 180 back, -90 right."""
import numpy as np
from .core import Part, CM, join, path, grid, frame, rot, ball, tube, lathe
from .sdf import smin, smax
from .skin import neighbours, spread, step


def wob(x, seed=0, n=5):
    """soft random waves of x, about -1..1"""
    r = np.random.default_rng(seed)
    k, p, a = r.uniform(.4, 2.6, n), r.uniform(0, 6.28, n), r.uniform(.5, 1, n)
    return sum(a[i] * np.sin(k[i] * x + p[i]) for i in range(n)) / a.sum()


class Drapery:
    # ---- close to the skin
    def tight(self, label="stockings", mat="wool #d8d2c0", limb="leg", t=(.5, 1.3), z=None, thick=.22, lift=.05, fabric="wool", cover=True, areas=(), sag=0.0, slits=None):
        """close-fitting cover without simulation: stockings, leggings, tight sleeves, bodysuits, body armour linings. limb leg / arm / trunk; t = share of the limb (from, to; > 1 covers the foot);
        z = (low, high) heights for the trunk. sag: cm of small wrinkles round the limb. slits = {name: fn(P) > 0 where open}"""
        from .garment import Cloth, FABRIC, Z, clip, big_piece
        p = self.b.part
        if limb == "trunk":
            z = (Z(z[0]), Z(z[1]))
            cut = dict(hem=lambda P: z[0] - P[:, 2], neck=lambda P: P[:, 2] - z[1], armhole=lambda P: np.where(P[:, 2] > 8.6, self.armside(P), -1) if z[1] > 9 else P[:, 2] * 0 - 1)
        else:
            L = 4.5 if limb == "arm" else 6.0
            on = (lambda P: self.b.arm(P) > .5) if limb == "arm" else (lambda P: (P[:, 2] < 6.6) & ~self.is_arm(P))
            ft = np.array(self.J["LFoot"])

            def far(P):
                s = self.limb_place(P, limb)[0]
                if limb == "leg":                               # the foot counts beyond the ankle
                    s = np.where(P[:, 2] < ft[2] + .15, np.maximum(1 + (P[:, 0] - ft[0]) / 6 * .5, np.minimum(s, 1.02)), s)
                return s
            cut = dict(top=lambda P: np.where(on(P), (t[0] - far(P)) * L, 1), ends=lambda P: np.where(on(P), (far(P) - t[1]) * L, 1))
        q = p.copy().mat(mat)
        q.at = {**q.at, "base": q.v.copy()}
        for fn in cut.values():
            q = clip(q, fn(q.at["base"]))
        for fn in (slits or {}).values():
            q = clip(q, fn(q.at["base"]))
        if limb == "trunk":
            q = big_piece(q)
        q.v = self.env.out(q.v, lift * CM)
        if sag:
            s, a, r = self.limb_place(q.v, limb) if limb != "trunk" else (q.v[:, 2] / 6, self.angle(q.v), None)
            f = np.sin(s * 60 + wob(np.radians(a) * 1.5, 3) * 3) * .5 + np.sin(s * 95 + wob(np.radians(a) * 2, 5) * 4) * .3 + .5
            q.v = q.v + q.normals() * (f * sag * CM)[:, None]
        for fn, m in areas:
            f = fn(q.at["base"])
            if (f < 0).any() and (f > 0).any():
                from .garment import weld_at
                a, b = clip(q, f), clip(q, -f)
                q = weld_at(b + a.mat(m))
        ax = dict(mid=lambda z: z * 0 + .3, R=1.2, arm=self.arm_axis() if limb == "arm" else None, leg=self.leg_axis() if limb == "leg" else None, zc=6.6)
        q.uv = self.unroll(q, ax)
        c = Cloth(q, {**cut, **(slits or {})}, ax)
        c.fabric, c.thick, c.label = fabric, thick * CM, label
        self.wear(c, cover=cover)
        return c

    def puttees(self, mat="wool #6b6040", t=(.52, 1.0), turns=9, thick=.35, lift=.12, side="both", label="puttees", tie=True):
        """cloth wound round the lower legs, turn over turn"""
        A = self.leg_axis()
        n, k = turns * 14, 34
        s = np.linspace(t[0], t[1], n)
        a = np.linspace(0, 360, k, endpoint=False)
        out = []
        for sd in ((1, -1) if side == "both" else (1,) if side == "left" else (-1,)):
            P, D = self.ring_out(A, s, a, sd)
            u = (s[:, None] - t[0]) / (t[1] - t[0]) * turns - a[None] / 360 * sd
            f = u - np.floor(u)
            h = (lift + thick * (.25 + 1.0 * np.clip(f * 1.15, 0, 1) - 1.05 * step(f, .9, 1.0))) * CM
            env = np.minimum(step(s, t[0], t[0] + .02), 1)[:, None]
            V = P + D * (h * (.4 + .6 * env))[..., None]
            g = grid(V, wrap=True, mat=mat)
            g = g if (g.normals() * D.reshape(-1, 3)).sum() > 0 else g.flip()
            out.append(g)
            if tie:
                i = int(n * .03)
                r = np.roll(P[i] + D[i] * (thick + lift + .1) * CM, k // 4, 0)
                out.append(tube(r, thick * .55 * CM, 6, mat, caps=False, closed=True))
        q = self.weights(join(out), smooth=3)
        self.layer(q, label, None, True, grow=True)
        return q

    def ring_out(self, axis, s, a, side=1, shape=None):
        """outside points of a limb: shares s along it (n), degrees a round it (m) -> points (n, m, 3), directions"""
        A, B, C = axis
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        a = np.radians(np.asarray(a, float))
        tree = (shape or self.env).tree
        P, D = np.zeros((len(s), len(a), 3)), np.zeros((len(s), len(a), 3))
        R = np.zeros((len(s), len(a)))
        for i, x in enumerate(np.asarray(s, float) * (l1 + l2)):
            k = step(np.array(x), l1 - .35, l1 + .35)
            d = (B - A) / l1 * (1 - k) + (C - B) / l2 * k
            d /= np.linalg.norm(d)
            c = A + (B - A) / l1 * x if x < l1 else B + (C - B) / l2 * (x - l1)
            o = np.cross(d, (1.0, 0, 0))
            o /= np.linalg.norm(o)
            o = o if o[1] > 0 else -o
            f = np.cross(o, d)
            f = f if f[0] > 0 else -f
            e = (f * np.cos(a)[:, None] + o * np.sin(a)[:, None]) * (1, side, 1)
            c = c * (1, side, 1)
            for j, v in enumerate(e):
                h = tree.ray_cast(c + v * 1.15, -v, 1.15)
                R[i, j] = 1.15 - h[3] if h[0] is not None else np.nan
            P[i], D[i] = c, e
        for i in range(len(R)):                                 # nothing hit: like the neighbours
            bad = np.isnan(R[i])
            R[i, bad] = np.nanmedian(R[i]) if (~bad).any() else .5
        R = np.where(R > np.median(R, axis=1, keepdims=True) * 1.45, np.median(R, axis=1, keepdims=True), R)
        return P + D * R[..., None], D

    # ---- pleated bands and hanging cloth
    def sash(self, z="waist", height=11, mat="silk #7a1a1c", folds=7, depth=.8, tilt=0.0, lift=.1, slant=.7, seed=0, label="sash", taut=.8, n=110):
        """wide cloth wound round the waist, in folds. tilt: cm lower in front (negative: higher)"""
        from .garment import Z, hull2
        a = np.linspace(-180, 180, n, endpoint=False)
        u = np.linspace(-.5, .5, folds * 7 + 1)
        r = np.radians(a)
        h = height * (1 + .10 * wob(r * 1.0, seed))[:, None] * CM
        ZZ = Z(z) - (np.cos(r) * tilt * CM * .5)[:, None] + u[None] * h
        P, _ = self.spot(np.repeat(a[:, None], len(u), 1), ZZ)
        for j in range(len(u)):                                 # taut across the hollows
            H = hull2(P[:, j, :2])
            P[:, j, :2] = P[:, j, :2] * (1 - taut) + H * taut
        R = P[:, :, :2] - np.array([.35, 0])
        R /= np.linalg.norm(R, axis=2, keepdims=True)
        N = np.concatenate([R, np.zeros(R.shape[:2] + (1,))], 2)
        q = np.random.default_rng(seed + 9)
        edges = np.sort(np.concatenate([[-.02, 1.02], np.linspace(0, 1, folds + 1)[1:-1] + q.uniform(-.33, .33, folds - 1) / folds]))
        v = u[None] + .5 + slant * .16 * wob(r, seed + 1)[:, None] + .05 * wob(r[:, None] * 2.3 + u[None] * 7, seed + 2)
        i = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
        x = np.clip((v - edges[i]) / (edges[i + 1] - edges[i]), 0, 1)
        high = q.uniform(.45, 1, len(edges))[i]
        f = high * np.sin(np.pi * x ** .72) ** .75                 # each turn lies over the one below
        e = np.clip((.5 - np.abs(u)) * folds * 1.6, 0, 1) ** .6
        V = P + N * ((lift + depth * (.2 + .8 * f + .12 * wob(r[:, None] * 5 + u[None] * 11, seed + 4)) * e[None]) * CM)[..., None]
        g = grid(V.transpose(1, 0, 2), wrap=True, mat=mat)
        nn = N.transpose(1, 0, 2).reshape(-1, 3)
        g = g if (g.normals() * nn).sum() > 0 else g.flip()
        g = self.weights(g, smooth=4)
        self.layer(g, label, None, False, grow=True)
        return g

    def knot(self, angle, z, size=5, mat="silk #7a1a1c", label="sash", turn=0, seed=0):
        """a knot of cloth lying on the body"""
        from .garment import Z
        k = size / 2
        a = np.linspace(0, 2 * np.pi, 18, endpoint=False)
        q = []
        for i, (y0, z0, ry, rz, t) in enumerate(((0, 0, .95, 1.05, 0), (.35, .1, 1.2, .55, 25), (-.3, -.15, 1.1, .5, -30))):
            rows = []
            for s in np.linspace(-1, 1, 11):
                w = np.sqrt(max(1 - s * s, 0)) ** .7
                fold = 1 + .10 * np.sin(a * 5 + i + s * 2)
                rows.append(np.stack([k * (.45 + .42 * w * np.cos(a) * fold), k * s * ry + 0 * a, k * .62 * rz * w * np.sin(a) * fold], 1))
            q.append(grid(np.array(rows), wrap=True, mat=mat).rot("x", t).move(k * .12 * i, k * y0, k * z0))
        q = join(q)
        q = q if (q.normals() * (q.v - q.v.mean(0))).sum() > 0 else q.flip()
        return self.put(q.scale(CM), angle, z, turn=turn, label=label, rigid=True)[0]

    def hang(self, angle, z, length=30, width=8, mat="silk #7a1a1c", folds=3, depth=.7, grow=1.35, fringe=0.0, fringe_mat=None, sway=0.0, lift=.25, thick=.14, label="sash", seed=0, slant=0.0, wave=1.0):
        """a pleated strip of cloth hanging down from (angle, z): sash ends, loincloth flaps, dhoti fronts, tabards, scarves. sway: cm sideways at the end; fringe: cm"""
        from .garment import Z, thicken
        n, m = max(8, int(length / 1.6)), folds * 8 + 1
        t, u = np.linspace(0, 1, n), np.linspace(-.5, .5, m)
        zz = Z(z) - t * length * CM
        w = width * CM * (1 + (grow - 1) * t ** .8)
        c = np.array([.35, 0])
        ang = np.radians(angle)
        out, side = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        off = u[None] * w[:, None] + (sway * CM * t ** 1.5)[:, None] + .25 * CM * wave * wob(t * 7, seed)[:, None]
        R = np.zeros((n, m))
        tree = self.core.tree
        for i in range(n):
            for j in range(m):
                o = np.array([*(c + side * off[i, j]), zz[i]])
                h = tree.ray_cast(o + np.array([*(out * 5), 0]), (-out[0], -out[1], 0), 5)
                R[i, j] = 5 - h[3] if h[0] is not None else -9
        r = np.maximum(R, R.max(1, keepdims=True) - .55)        # stays nearly flat across, falls straight down
        for i in range(1, n):
            r[i] = np.maximum(r[i], r[i - 1] - .035)
        for _ in range(3):
            r[1:-1] = r[1:-1] * .5 + (r[:-2] + r[2:]) * .25
            r = np.maximum(r, np.where(R > -5, R, r))
        ph = folds * (u[None] + .5) + .25 * wob(t * 4 + 1, seed + 1)[:, None] + .12 * wob(t[:, None] * 6 + u[None] * 4, seed + 2)
        f = np.sin(np.pi * ph) ** 2
        r = r + (lift + depth * (.5 + .7 * t[:, None]) * f + wave * .5 * t[:, None] * (1 + wob(t[:, None] * 5 + u[None] * 3, seed + 3))) * CM
        V = np.concatenate([c[None, None] + out[None, None] * r[..., None] + side[None, None] * off[..., None], np.repeat((zz[:, None] - slant * CM * u[None] * 2)[..., None], 1, 2)], 2)
        g = grid(V, mat=mat)
        N = np.array([*out, 0])
        g = g if (g.normals() @ N).sum() > 0 else g.flip()
        q = [thicken(g, thick * CM, 0)]
        if fringe:
            q.append(self.fringe(V[-1], fringe, fringe_mat or mat, N, seed=seed))
        q = self.weights(join(q), at=None, smooth=6)
        self.layer(q, label, None, False, grow=False)
        return q

    @staticmethod
    def fringe(P, length=4, mat="silk #c9a13a", out=(1, 0, 0), step_=.45, r=.11, seed=0, knots=False):
        """threads hanging from a line of points (free part, no weights)"""
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM
        Q = path(P, max(3, int(L / step_)))
        rng = np.random.default_rng(seed)
        o = np.array(out, float)
        q = []
        for p in Q:
            l = length * CM * rng.uniform(.88, 1.05)
            d = np.array([rng.normal(0, .06), rng.normal(0, .06), 0]) * l
            q.append(tube([p, p + d * .4 + (0, 0, -l * .5), p + d + (0, 0, -l)], [r * CM, r * 1.1 * CM, r * .6 * CM], 4, mat))
            if knots:
                q.append(ball(r * 2.2 * CM, mat, 6).move(*(p + (0, 0, -l * .12))))
        return join(q)

    # ---- large draped pieces
    def cape(self, label="cape", mat="wool #6a1a1a", hem="calf", side=112, front=38, ease=2.5, flare=16, full=(1.05, 1.35), slack=1.02, neck=8.5, h=.13, frames=40, thick=None, cuts=None, **sim):
        """cloak hanging behind from the shoulders. side: angle where its front edges fall (112 = behind the arms), front: angle where it is clasped at the neck"""
        from .garment import Z, lin, FABRIC
        zh = Z(hem)
        T = self.trunk(dict(neck=.6, chest=ease, waist=ease + 1, hip=ease + 1.5, knee=ease + 2), zh, flare, 1, top=10.75, box=2.1)
        near = self.b.throat

        def hull(P):
            d = T(P)
            m = P[:, 2] > 9.3
            if m.any():
                d[m] = smin(d[m], smax(near(P[m]) - 1.0 * CM, np.abs(P[m, 1]) - 1.86, .25), .16)
            return d
        nc = np.array([.16, 0, 11.02])
        mid = lambda z: (np.interp(z, self.zz, self._shell[0]) + np.interp(z, self.zz, self._shell[1])) / 2

        def f_front(P):
            a = np.degrees(np.abs(np.arctan2(P[:, 1], P[:, 0] - np.where(P[:, 2] > 9.5, .1, mid(P[:, 2])))))
            lim = lin(P[:, 2], [(9.3, side), (10.0, side - 8), (10.35, side - 30), (10.65, front + 14), (10.9, front)])
            return np.radians(lim - a) * np.hypot(P[:, 0] - .1, P[:, 1])
        cut = dict(neck=lambda P: np.maximum(neck * CM - np.linalg.norm((P - nc) * (1, 1, .55), axis=1), P[:, 2] - 11.0), hem=lambda P: zh - P[:, 2], front=f_front)
        cut.update(cuts or {})

        def grow(P):
            z = P[:, 2]
            f = full[0] + (full[1] - full[0]) * np.clip((10 - z) / max(10 - zh, .2), 0, 1)
            c = mid(z)
            return np.stack([c + (P[:, 0] - c) * f, P[:, 1] * f, np.where(z < 10.4, 10.4 + (z - 10.4) * slack, z)], 1)
        pin = lambda P: np.maximum((np.abs(cut["neck"](P)) < .16) * 1.0, ((P[:, 2] > 10.2) & (np.abs(f_front(P)) < .12)) * 1.0)
        m = flare * CM + 3.4
        c = self.make(label, mat, self._fabric(mat, "wool"), hull, (-m, -m, zh - .4), (m, m, 11.6), cut, {}, grow, pin, dict(mid=mid, R=1.8), h, frames, thick, False, 0, trunk_only=True, **sim)
        return c

    def poncho(self, label="poncho", mat="wool #7a3a2a", hem="hip", arm=.55, ease=2.0, full=(1.08, 1.2), neck=8, slit=6, drop=26, h=.13, frames=44, thick=None, corner=0.0, cuts=None, areas=(), **sim):
        """ponchos, tilmas, mantles over both arms: hem = height of the front and back edge, arm = share of the arm it covers; corner: cm the middle hangs lower (pointed); drop: cm its sides hang below the arms"""
        from .garment import Z, lin
        zh = Z(hem)
        T = self.trunk(dict(chest=ease, waist=ease + 1.5, hip=ease + 2.5), zh, 6, 1, box=2.2)
        A = self.arm_axis()
        near = self.b.throat
        xf, xb, yw = self._shell
        zs = np.linspace(A[2][2], A[0][2], 12)
        L1 = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])
        l1 = np.linalg.norm(A[1] - A[0])
        E = A[0] + (A[1] - A[0]) / l1 * arm * L1 if arm * L1 < l1 else A[1] + (A[2] - A[1]) / (L1 - l1) * (arm * L1 - l1)
        line = [(A[0][2], A[0][1])] + ([(A[1][2], A[1][1])] if arm * L1 > l1 else []) + [(E[2], E[1])]

        def hull(P):                                            # a tent: as wide as the arms reach at each height, straight down below them
            z, y = P[:, 2], np.abs(P[:, 1])
            w = lin(z, [(E[2] - 3, E[1] + .55), (E[2] - .4, E[1] + .55)] + [(h, q + .46) for h, q in line[::-1]] + [(10.95, 1.0), (11.4, .5)])
            a, b = np.interp(z, self.zz, xf), np.interp(z, self.zz, xb)
            c, h = (a + b) / 2, (a - b) / 2
            t = step(y, 1.0, np.maximum(w, 1.6))
            top = lin(y, [(q, h_) for h_, q in line] + [(0, 10.9)])
            thin = .46 + .22 * np.clip(top - z, 0, 3)
            h = h * (1 - t) + np.minimum(thin, h) * t
            c = c * (1 - t) + (-.12) * t
            u, v = np.abs(P[:, 0] - c) / h, y / w
            r = np.maximum((u ** 2.4 + v ** 5) ** (1 / 2.6), 1e-3)
            d = np.maximum(np.hypot(P[:, 0] - c, y) * (r - 1) / r, -np.minimum(h, w)) * .8
            d = smax(d, z - 10.75, .2)
            m = z > 8.6
            if m.any():
                d[m] = smin(d[m], smax(near(P[m]) - .9 * CM, y[m] - E[1] - .5, .2), .22)
            return d
        nc = np.array([.16, 0, 11.02])
        L = np.linalg.norm(A[1] - A[0]) + np.linalg.norm(A[2] - A[1])
        k = max(E[2] - drop * CM - zh, 0) / max(E[1] - .6, .3)       # the lower edge rises from the hem to the arm

        def f_hem(P):
            y = np.abs(P[:, 1])
            return zh - corner * CM * np.clip(1 - y / 1.4, 0, 1) + k * np.maximum(y - .6, 0) - P[:, 2]

        def f_neck(P):
            q = (P - nc) * (1, 1, .55)
            f = neck * CM - np.linalg.norm(q, axis=1)
            if slit:
                f = np.maximum(f, np.where(P[:, 0] > .15, np.minimum(.05 - np.abs(P[:, 1]), P[:, 2] - (10.6 - slit * CM)), -1))
            return np.maximum(f, np.where((np.abs(P[:, 1]) < neck * CM) & (P[:, 2] > 11.05), P[:, 2] - 11.05, -1))
        cut = dict(neck=f_neck, hem=f_hem, cuff=lambda P: np.abs(P[:, 1]) - E[1] - .34)
        cut.update(cuts or {})
        mid = lambda z: (np.interp(z, self.zz, self._shell[0]) + np.interp(z, self.zz, self._shell[1])) / 2

        def grow(P):
            z = P[:, 2]
            f = full[0] + (full[1] - full[0]) * np.clip((10.2 - z) / max(10.2 - zh, .2), 0, 1)
            c = mid(z)
            return np.stack([c + (P[:, 0] - c) * f, P[:, 1] * (1 + (f - 1) * .8), 10.8 + (z - 10.8) * 1.02], 1)
        pin = lambda P: np.maximum((np.abs(f_neck(P)) < .14) * 1.0, ((np.abs(P[:, 1]) > E[1] + .1) & (P[:, 2] > E[2])) * 1.0)
        return self.make(label, mat, self._fabric(mat, "wool"), hull, (-3.4, -5.2, zh - .6), (3.6, 5.2, 11.7), cut, {}, grow, pin, dict(mid=mid, R=1.8, arm=None), h, frames, thick, True, 0, areas=areas, **sim)

    def mantle(self, label="wrap", mat="cotton #b8863a", shoulder=1, hem="calf", ease=2.0, flare=5, full=(1.05, 1.15, 1.25), low=2.0, roll=True, straight=.8, h=.12, frames=40, thick=None, cuts=None, bundle=3.0, **sim):
        """large cloth over one shoulder (1 = left), the other shoulder and arm free: kente, toga, sari-like wraps, kesa, blankets. low: cm below the free armpit; roll: a bundle of folds along the upper edge"""
        from .garment import Z
        s = shoulder

        def f_open(P):                                          # above the slanting line everything on the free side is gone
            y = P[:, 1] * s
            line = 8.95 - low * CM + (y + 1.45) * .82
            return np.where(P[:, 2] > 8.0, P[:, 2] - line, -1)
        c = self.top(label, mat, hem=hem, ease=dict(chest=ease, waist=ease + 1, hip=ease + 1.5), flare=flare, straight=straight, sleeve=None, full=full, pins=("open",), cuts={**dict(open=f_open), **(cuts or {})}, h=h, frames=frames, thick=thick, armhole=7, **sim)
        if roll:
            try:
                P, N, closed = c.edge("open")
                self.bundle(P, mat, bundle, label=label)
            except ValueError:
                pass
        return c

    def bundle(self, P, mat, r=3.0, folds=5, lift=.2, label="wrap", closed=False, seed=0, flat=.55):
        """a loose roll of folds along points near the body (edge of a wrap, rolled blanket, thick scarf); r = radius in cm"""
        Q, N, T, S = self.lineup(P, lift + r * flat * .8, closed)
        n, m = len(Q), 40
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        s = np.arange(n) * .1
        env = np.ones(n) if closed else np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 8, .25, 1)
        f = 1 + .16 * np.sin(a[None] * folds + s[:, None] * .9 + 1.3 * wob(s, seed)[:, None]) + .07 * wob(s[:, None] * 1.6 + a[None] * 2, seed + 1)
        R = r * CM * f * env[:, None] * (1 + .12 * wob(s * .8, seed + 2))[:, None]
        V = Q[:, None] + S[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * np.sin(a) * flat)[..., None]
        g = grid(V, wrap=True, mat=mat, wrap_rows=closed, caps=not closed)
        g = g if (g.normals() * (g.v - np.repeat(Q, m, 0)[:len(g.v)] if len(g.v) == n * m else g.normals() * 0 + 1)).sum() > 0 else g.flip()
        g = self.weights(g, smooth=4)
        self.layer(g, label, None, False, grow=True)
        return g

    def lineup(self, P, lift, closed=False, tight=12, gap=.11, shape=None):
        """a line pulled onto the outside: points, normals, directions, sideways"""
        sh = shape or self.env
        L = np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1).sum()
        Q = path(P, max(6, int(L / gap)), closed)
        for _ in range(tight):
            m = (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) / 2
            if not closed:
                m[0], m[-1] = Q[0], Q[-1]
            Q = sh.out(Q + (m - Q) * .5, lift * CM)
        T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0) if closed else np.gradient(Q, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = sh.near(Q)[1]
        for _ in range(4):
            a, b = (np.roll(N, 1, 0), np.roll(N, -1, 0)) if closed else (np.concatenate([N[:1], N[:-1]]), np.concatenate([N[1:], N[-1:]]))
            N = N * .4 + (a + b) * .3
        N -= T * (N * T).sum(1, keepdims=True)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        return Q, N, T, np.cross(N, T)

    def cord(self, P, r=.35, mat="silk #d8c070", twist=True, closed=False, lift=.05, label="cords", tight=12, shape=None):
        """a cord lying on the clothes along points near them"""
        Q, N, T, S = self.lineup(P, lift + r, closed, tight, max(.05, r * CM * .8), shape)
        m = 12 if twist else 8
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        s = np.arange(len(Q))
        R = r * CM * (1 + (.16 * np.cos(3 * a[None] - s[:, None] * .8) if twist else 0 * a[None]))
        V = Q[:, None] + S[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * np.sin(a))[..., None]
        g = grid(V, wrap=True, mat=mat, wrap_rows=closed, caps=not closed)
        g = g if (g.normals()[:len(Q) * m] * (V.reshape(-1, 3) - np.repeat(Q, m, 0))).sum() > 0 else g.flip()
        g = self.weights(g, smooth=2)
        self.layer(g, label, None, False, grow=False)
        return g

    def beads(self, P, r=.6, mat="coral", gap=1.05, closed=True, label="beads", shape=None, squash=(1, 1, 1), mats=None, tight=20):
        """a string of beads lying on the body along points near it; mats: several materials in turn"""
        Q, N, T, S = self.lineup(P, r, closed, tight, r * 2 * gap * CM, shape)
        q = []
        for i, (p, n, t) in enumerate(zip(Q, N, T)):
            b = ball(r * CM, (mats or [mat])[i % len(mats or [mat])], 10, squash)
            q.append(b.xf(frame(t, n) if False else np.block([[np.stack([t, np.cross(n, t), n], 1), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])))
        g = self.weights(join(q), smooth=0)
        self.layer(g, label, None, False, grow=False)
        return g

    def string(self, part, P, N, n, start=0.0, end=1.0, label="gear", turn=0.0):
        """copies of a small part (back on x = 0, looking +X) along a strap: P, N as returned by lay(), belt(), sling()"""
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        T = np.gradient(P, axis=0)
        q = []
        for s in np.linspace(start, end, n) * d[-1]:
            i = min(np.searchsorted(d, s), len(P) - 1)
            x, t = N[i] / np.linalg.norm(N[i]), T[i] / np.linalg.norm(T[i])
            z = np.cross(x, t) if np.cross(x, t)[2] > 0 or abs(np.cross(x, t)[2]) < .2 else -np.cross(x, t)
            y = np.cross(z, x)
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = np.stack([x, y, z], 1) @ rot("x", turn), P[i]
            q.append(part.xf(m))
        g = self.weights(join(q), smooth=0)
        self.layer(g, label, None, False, grow=False)
        return g

    # ---- neck
    def neckcloth(self, z=(10.95, 11.62), mat="linen #e6e0d0", folds=4, depth=.55, lift=.35, label="neckcloth", seed=0, n=72, lean=.10):
        """stock, cravat, scarf wound round the neck: from z low to high"""
        a = np.radians(np.linspace(-180, 180, n, endpoint=False))
        m = folds * 6 + 1
        u = np.linspace(0, 1, m)
        r = np.zeros((m, n))
        c = np.stack([.20 + (np.linspace(z[0], z[1], m) - 11) * .28, np.zeros(m), np.linspace(z[0], z[1], m)], 1)
        tree = self.env.tree
        for i in range(m):
            for j in range(n):
                d = np.array([np.cos(a[j]), np.sin(a[j]), 0])
                h = tree.ray_cast(c[i] + d * 1.0, -d, 1.0)
                r[i, j] = 1.0 - h[3] if h[0] is not None else np.nan
        for i in range(m):
            ok = np.isfinite(r[i]) & (r[i] < .9)
            r[i] = np.where(ok, r[i], np.median(r[i][ok]) if ok.sum() > n / 2 else np.nan)
        for i in range(m):                                      # above the cut of the body: like the highest row found
            if np.isnan(r[i]).any():
                g = [k for k in range(m) if np.isfinite(r[k]).all()]
                r[i] = r[min(g, key=lambda k: abs(k - i))] if g else .52
        r = np.minimum(r, np.median(r, 1, keepdims=True) * 1.3)
        f = np.abs(np.sin(np.pi * (u[:, None] * folds + .3 * wob(a * 1.0, seed)[None])))
        e = np.clip(np.minimum(u, 1 - u) * folds * 2, 0, 1)[:, None] ** .5
        r = r + (lift + depth * f * e) * CM
        V = np.stack([c[:, :1] + r * np.cos(a), r * np.sin(a), c[:, 2:] - r * np.cos(a) * lean * 1.4], 2)
        first = V[:1] * (1, 1, 1) + 0
        last = V[-1:].copy()
        last[..., :2] = c[-1, :2] + (last[..., :2] - c[-1, :2]) * .8
        g = grid(np.concatenate([first, V, last]), wrap=True, mat=mat)
        g = g if (g.normals() * (g.v - np.array([.2, 0, 0])) * (1, 1, 0)).sum() > 0 else g.flip()
        k = step(g.v[:, 2], 11.0, 11.6)
        g.w = dict(Ribcage=(1 - k) * .45, Neck=.55 + .45 * k)
        self.layer(g, label, None, False, grow=False)
        return g

    def frogs(self, c, rows=9, z=("neck", "waist"), width=(9, 6), r=.3, mat="silk #d8c070", button="brass", loops=True, br=.8, double=True):
        """hussar braid across the chest: cords with loops and buttons at the middle and ends; width: half width in cm at top and bottom"""
        from .garment import Z
        z0, z1 = Z(z[0]), Z(z[1])
        for i, t in enumerate(np.linspace(.04, .97, rows)):
            h, w = z0 + (z1 - z0) * t, width[0] + (width[1] - width[0]) * t
            for d in ((.45, -.45) if double else (0,)):
                y = np.linspace(-w, w, 18)
                self.lace(c, self.front(c, y * CM, h + d * CM + 0 * y), mat, r * 1.7, r * 1.1, label=c.label + "_frogs")
            if loops:
                for s in (1, -1):
                    a = np.linspace(0, 2 * np.pi, 14)
                    B = self.front(c, (s * (w + 1.0) + 1.0 * np.cos(a)) * CM, h + 1.0 * np.sin(a) * CM)
                    self.lace(c, B, mat, r * 1.4, r, label=c.label + "_frogs")
            self.buttons(c, self.front(c, np.array([-w * .98, 0, w * .98]) * CM, np.array([h, h, h])), button, br, lift=.25, label=c.label + "_buttons")

    def _fabric(self, mat, other):
        from .garment import FABRIC
        k = mat.split()[0]
        return k if k in FABRIC else other
