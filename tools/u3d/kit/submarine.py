"""Submarines from 1888 to the 1980s, on top of kit/flattop.py (Ship, guns, rails, flags, paint come from there). See GUIDE_flattop.md.
METRES of the real boat: x forward from its middle, +y to port, z up from the waterline when surfaced."""
from .flattop import *
from .flattop import _cap, _box
from . import mat


def skin(P, mat, uv=None, **at_):
    """closed skin over rings P (rows, ring, 3) with flat ends; uv (rows, ring, 2) in metres; at_: more values per point (rows, ring)"""
    p = grid(P, wrap=True, mat=mat, caps=True)
    n = len(p.v)
    full = lambda a, k: np.concatenate([np.asarray(a, float).reshape(-1, k), np.asarray(a[0], float).reshape(-1, k), np.asarray(a[-1], float).reshape(-1, k)])[:n]
    if uv is not None:
        p.uv = full(uv, 2)[p.lv]
    for k, a in at_.items():
        p.at[k] = full(a, 1)[:, 0]
    return outward(p)


# ---------------------------------------------------------------- hull
class Shell(Hull):
    """Outer hull of a submarine from stations, stern to bow: (x, keel z, top z, half width, z of the widest place[, fullness below, fullness above]).
    fullness: 1 straight, 2 ellipse, 3..5 boxy. stem, stern: profile of the ends, points (z, shift of x) that reach over the last `reach` metres"""

    def __init__(self, rows, stem=None, stern=None, reach=(6, 6)):
        self.R = spline_table([tuple(r) + (2.0,) * (7 - len(r)) for r in rows], 500)
        self.x0, self.x1 = self.R[0, 0], self.R[-1, 0]
        self.stem, self.stern, self.reach = stem, stern, reach

    def col(self, x, i):
        return np.interp(x, self.R[:, 0], self.R[:, i])

    def keelz(self, x):
        return self.col(x, 1)

    def deck(self, x):
        return self.col(x, 2)

    def shift(self, x, z):
        s = np.zeros(np.broadcast(x, z).shape)
        if self.stem:
            s = s + np.interp(z, *np.asarray(self.stem, float).T) * np.clip((x - self.x1 + self.reach[1]) / self.reach[1], 0, 1) ** 2
        if self.stern:
            s = s + np.interp(z, *np.asarray(self.stern, float).T) * np.clip((self.x0 + self.reach[0] - x) / self.reach[0], 0, 1) ** 2
        return s

    def y(self, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        u = x
        for _ in range(4 if self.stem or self.stern else 0):
            u = x - self.shift(u, z)
        k, t, w, c, p, q = (self.col(u, i) for i in range(1, 7))
        lo = z < c
        s = np.clip(np.where(lo, (c - z) / np.maximum(c - k, 1e-6), (z - c) / np.maximum(t - c, 1e-6)), 0, 1)
        e = np.where(lo, p, q)
        return w * (1 - s ** e) ** (1 / e)

    def girth(self, n=96, seg=36, a=0.0, b=1.0):
        """points (n, seg, 3) of the skin, from the top round by port; a, b: part of the length"""
        t = np.linspace(a, b, n)
        t = .5 * t + .5 * (1 - np.cos(np.pi * t)) / 2 if (a, b) == (0.0, 1.0) else t
        x = self.x0 + t * (self.x1 - self.x0)
        k, tp, w, c, p, q = (self.col(x, i)[:, None] for i in range(1, 7))
        an = np.linspace(0, 2 * np.pi, seg, endpoint=False)[None]
        co, si = np.cos(an), np.sin(an)
        e = np.where(co >= 0, q, p)
        y = np.sign(si) * np.abs(si) ** (2 / e) * w
        z = np.where(co >= 0, c + np.abs(co) ** (2 / e) * (tp - c), c - np.abs(co) ** (2 / e) * (c - k))
        X = np.broadcast_to(x[:, None], y.shape)
        return np.stack([X + self.shift(X, z), y, z], -1)

    def part(self, mat="ship", n=96, seg=36, rust=(), deck=None, a=0.0, b=1.0):
        """the closed skin. uv = (x, girth) in metres for the plates; deck: material of the faces that look up between the shoulders"""
        P = self.girth(n, seg, a, b)
        d = np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1), axis=1), axis=2)
        g = np.concatenate([np.zeros((len(P), 1)), np.cumsum(d, 1)], 1)
        g = np.minimum(g[:, :seg], g[:, -1:] - g[:, :seg])      # counted from the top on both sides
        p = skin(P, mat, np.stack([P[..., 0], g], -1))
        if deck:
            up = np.cross(p.v[p.lv[p.fs[:-1] + 1]] - p.v[p.lv[p.fs[:-1]]], p.v[p.lv[p.fs[:-1] + 2]] - p.v[p.lv[p.fs[:-1]]])
            up = np.abs(up[:, 2]) / np.maximum(np.linalg.norm(up, axis=1), 1e-9)
            z = p.centers()
            p = p.mat(deck, (up > .8) & (z[:, 2] > self.deck(z[:, 0]) - .5))
        r = np.zeros(len(p.v))
        for x, z, dn, wd in rust:
            q = z - p.v[:, 2]
            r = np.maximum(r, np.exp(-((p.v[:, 0] - x) / wd) ** 2) * np.clip(1 - q / dn, 0, 1) * (q > -.3))
        p.at["rust"] = r
        return p


class Casing(Hull):
    """Free-flooding deck on top of a Shell. rows stern to bow: (x, deck z, half width of the deck, foot z[, half width at the foot]); without the last one the side stands on the shell.
    edge: radius of the deck edge; camber: rise of the deck in the middle; bulge: how far the side swells. The ends follow the shell's stem and stern"""

    def __init__(self, shell, rows, edge=.12, camber=.03, bulge=0.0):
        q = []
        for r in rows:
            q.append(tuple(r[:4]) + (r[4] if len(r) > 4 and r[4] is not None else float(shell.y(r[0], r[3])) + .03,))
        self.R = spline_table(q, 400)
        self.sh, self.edge_, self.camber, self.bulge = shell, edge, camber, bulge
        self.x0, self.x1 = self.R[0, 0], self.R[-1, 0]
        self.follow = [len(r) < 5 or r[4] is None for r in rows]

    def col(self, x, i):
        return np.interp(x, self.R[:, 0], self.R[:, i])

    def deck(self, x):
        return self.col(x, 1)

    def half(self, x):
        """half width of the walking deck"""
        return self.col(x, 2) - self.edge_

    def y(self, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        u = x - self.sh.shift(x, z)
        d, w, f, b = (self.col(u, i) for i in range(1, 5))
        t = np.clip((z - f) / np.maximum(d - f, 1e-6), 0, 1)
        return b + (w - b) * t + self.bulge * 4 * t * (1 - t)

    def part(self, mat="ship", deck=None, n=90, sunk=.35):
        x = np.linspace(self.x0, self.x1, n)
        t = (x - self.x0) / (self.x1 - self.x0)
        x = self.x0 + (self.x1 - self.x0) * (.6 * t + .4 * (1 - np.cos(np.pi * t)) / 2)
        d, w, f, b = (self.col(x, i) for i in range(1, 5))
        if all(self.follow):
            b = self.sh.y(x, f) + .03
        e = np.minimum(self.edge_, w * .45)
        side = lambda k: b + (w - b) * k + self.bulge * 4 * k * (1 - k)
        ze = np.maximum((d - e - f) / np.maximum(d - f, 1e-6), .1)
        H = [(b, f - sunk), (b, f), (side(ze * .5), f + (d - f) * ze * .5), (side(ze), f + (d - f) * ze), (side(ze) - e * .29, d - e * .29), (w - e, d), (w * .45, d + self.camber * .8), (w * 0, d + self.camber)]
        L = [np.stack([x, a, z], 1) for a, z in H]
        L = L + [q * (1, -1, 1) for q in L[-2::-1]]
        P = np.stack(L, 1)
        P[..., 0] += self.sh.shift(P[..., 0], P[..., 2])
        p = skin(P, mat, P[..., [0, 2]], drop=d[:, None] - P[..., 2])
        m = P.shape[1]
        if deck:
            i = np.arange((n - 1) * m) % m
            k = np.zeros(len(p.mi), bool)
            k[:len(i)] = (i >= 5) & (i <= 8)
            p = p.mat(deck, k)
        return p


# proportions of whole classes of boats: x / length, keel / draught, top / height of the hull above water, half width / half beam, widest place / draught, fullness below, above
FORMS = dict(
    ship=dict(rows=[(-.5, -.05, .45, .03, .05, 1.6, 2), (-.47, -.22, .55, .22, .04, 1.6, 2), (-.43, -.43, .65, .48, -.02, 1.6, 2), (-.38, -.69, .8, .72, -.11, 1.8, 2.1), (-.295, -.92, .95, .90, -.21, 2, 2.2), (-.16, -1, 1, .99, -.28, 2.2, 2.2), (0, -1, 1, 1, -.28, 2.3, 2.2),
                    (.16, -1, 1, .99, -.28, 2.2, 2.2), (.285, -.99, 1.05, .84, -.23, 2, 2.2), (.38, -.95, 1.2, .58, -.15, 1.8, 2.2), (.44, -.86, 1.35, .35, -.04, 1.6, 2.2), (.48, -.69, 1.5, .18, .07, 1.5, 2.2), (.495, -.43, 1.6, .045, .17, 1.5, 2)]),
    single=dict(rows=[(-.5, -.40, .2, .04, -.05), (-.46, -.55, .45, .20, -.05), (-.38, -.72, .7, .45, -.08), (-.25, -.9, .92, .72, -.12), (-.08, -1, 1, .78, -.15), (.15, -1, 1, .78, -.15), (.30, -.95, 1.0, .70, -.12), (.40, -.85, 1.1, .50, -.06), (.46, -.72, 1.25, .30, .02), (.49, -.5, 1.35, .14, .1), (.5, -.25, 1.3, .04, .15)]),
    spindle=dict(rows=[(-.5, -.30, -.10, .02, -.20)] + [(k, -.2 - .8 * (1 - abs(2 * k) ** 2.1) ** .8, -.2 + 1.2 * (1 - abs(2 * k) ** 2.1) ** .8, max((1 - abs(2 * k) ** 2.1) ** .8, .02), -.2 + .1 * (1 - abs(2 * k) ** 2.1)) for k in (-.47, -.42, -.34, -.22, -.08, .08, .22, .34, .42, .47)] + [(.5, -.30, -.10, .02, -.20)]),
    drop=dict(rows=[(-.5, -.52, -.36, .03, -.44), (-.44, -.68, -.05, .22, -.40), (-.36, -.83, .35, .50, -.33), (-.25, -.96, .75, .82, -.27), (-.1, -1, 1, 1, -.25), (.2, -1, 1, 1, -.25), (.34, -.98, .95, .97, -.25), (.42, -.93, .8, .86, -.26), (.465, -.84, .5, .66, -.28), (.49, -.68, .1, .40, -.32), (.5, -.45, -.25, .08, -.36)]))


def shape(kind, loa, beam, draft, free, stem=None, stern=None, **change):
    """Shell of a typical form at given size. kind: "ship" (fleet boats, double hulls), "single" (round pressure hull, for saddle tanks and a casing), "spindle" (1880-1905), "drop" (smooth hulls after 1955). free: height of the round hull above water amidships"""
    R = []
    for x, k, t, w, c, *f in FORMS[kind]["rows"]:
        R.append((x * loa, k * draft, t * free if t > 0 else t * draft, w * beam / 2, c * draft, *f))
    return Shell(R, stem, stern, **change)


# ---------------------------------------------------------------- towers
def foil(x0, x1, w, nose=1.6, tail=2.6, te=.12, n=9, y=0.0):
    """streamlined outline in plan from x0 (aft) to x1 (front), w wide; nose, tail: lengths of the round front and of the taper; te: width of the trailing edge as a share"""
    a = np.linspace(0, np.pi / 2, n)
    f = np.stack([x1 - nose * (1 - np.sin(a)), w / 2 * np.cos(a) ** .85], 1)[::-1]            # tip -> shoulder
    f[0, 1] = 0
    t = np.linspace(0, 1, n)
    r = np.stack([x0 + tail * (1 - t), w / 2 * (te + (1 - te) * (1 - t ** 1.8))], 1)
    h = np.concatenate([f, r])
    o = np.concatenate([h, h[:0:-1] * (1, -1)])
    return ccw(o + (0, y))


def tower(rings, floor=None, t=.05, mat="ship", deck=None, wells=(), roof=None, steps=1):
    """conning tower or sail. rings: [(z, outline), ...] from the casing up, all outlines with the same number of points. floor: height of the bridge floor inside an open top (None: closed top).
    wells: (outline, depth) cut into a closed top; roof: material of a closed top; steps: rings put in between for a smooth sweep"""
    Z = [r[0] for r in rings]
    O = [np.asarray(r[1], float) for r in rings]
    at_ = lambda z: O[0] + sum((O[i + 1] - O[i]) * np.clip((z - Z[i]) / (Z[i + 1] - Z[i]), 0, 1) for i in range(len(Z) - 1))
    zs = np.unique(np.concatenate([np.linspace(a, b, steps + 1) for a, b in zip(Z[:-1], Z[1:])]))
    W = [xyz(at_(z), z) for z in zs]
    if floor is None:
        e = .05
        W = W[:-1] + [xyz(at_(Z[-1]), Z[-1] - e), xyz(offset(at_(Z[-1]), -e), Z[-1])]
        p = join([grid(np.array(W), wrap=True, mat=mat), _cap(W[-1][:, :2], Z[-1], roof or mat), _cap(O[0], Z[0], mat, False)])
        for o, d in wells:
            p = p.weld(1e-4).cut(prism(o, Z[-1] - d, Z[-1] + 1, 0, mat))
        return p
    zi = np.linspace(Z[-1], floor, 4)
    I = [xyz(offset(at_(z), -t), z) for z in zi]
    return join([grid(np.array(W), wrap=True, mat=mat), grid(np.array([W[-1], I[0]]), wrap=True, mat=mat), grid(np.array(I), wrap=True, mat=mat), _cap(I[-1][:, :2], floor, deck or mat)])


# ---------------------------------------------------------------- masts and fittings; all stand on z = 0 unless said otherwise
def periscope(h=6.0, r=.10, r2=None, head="search", mat="gunsteel", guide=None):
    """raised periscope or mast. head: search (thick, big window), attack (thin tip), none; guide: height of the thick support tube it slides in"""
    r2 = r2 or r * .75
    top = {"search": [(r2, h - .75), (r2 * 1.35, h - .65), (r2 * 1.35, h - .1), (r2 * .9, h), (0, h)], "attack": [(r2, h - 1.3), (r2 * .5, h - .7), (r2 * .5, h - .32), (r2 * .72, h - .28), (r2 * .72, h - .03), (r2 * .5, h), (0, h)], "none": [(r2, h), (0, h)]}[head]
    out = [lathe([(r, 0), (r, h * .55)] + top, 12, mat)]
    if head != "none":
        z = h - .38 if head == "search" else h - .16
        w = r2 * (1.0 if head == "search" else .55)
        out.append(block((r2 * .5, -w * .7, z - w * .9), (r2 * (1.42 if head == "search" else .82), w * .7, z + w * .9), .01, GLASS))
    if guide:
        out.append(lathe([(r * 2.2, 0), (r * 1.7, guide * .9), (r * 1.7, guide), (r * 1.1, guide + .05)], 14, "ship"))
    return join(out)


def shears(h=3.6, gap=1.1, r0=.42, r1=.27, plates=(.25, .6, .9), mat="ship", platform=None, pr=.95):
    """periscope standards: two tapered tubes one behind the other, joined by webs. plates: heights of the webs (0..1); platform: height of a lookout stand with rail rings on both sides"""
    out = [lathe([(r0, 0), (r1, h * .94), (r1 * 1.15, h * .95), (r1 * 1.15, h), (r1 * .6, h)], 14, mat).move(x, 0, 0) for x in (gap / 2, -gap / 2)]
    for k in plates:
        r = r0 + (r1 - r0) * k
        out.append(block((-gap / 2, -r * .5, h * k - .16), (gap / 2, r * .5, h * k + .16), .03, mat))
    out.append(block((-gap / 2, -.03, h * plates[0]), (gap / 2, .03, h * plates[-1]), 0, mat))
    if platform:
        z = platform
        for s in (1, -1):
            c = circle(0, s * (r0 + pr * .62), pr * .62, 14)
            out += [prism(c, z - .05, z, .01, mat), rail(xyz(c, z), 1.0, .9, 2, .022, mat, True), bars([(gap / 2, s * r0 * .6, z - .7), (-gap / 2, s * r0 * .6, z - .7)], [(gap / 3, s * (r0 + pr), z - .04), (-gap / 3, s * (r0 + pr), z - .04)], .04, 4, mat)]
    return join(out)


def whip(h=4.0, r=.035, base=.12, mat="gunsteel"):
    return join([bars([(0, 0, 0)], [(0, 0, h)], r, 5, mat, r * .35), lathe([(base, 0), (base, .12), (base * .55, .2), (base * .5, .42), (r, .5)], 8, "fit")])


def loopant(r=.35, h=.5, mat="fit"):
    """direction finder loop on a post"""
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    return join([bars([(0, 0, 0)], [(0, 0, h)], .05, 8, mat), tube(np.stack([0 * a, r * np.cos(a), h + r + r * np.sin(a)], 1), .035, 5, mat, closed=True), cyl(.09, .14, 8, mat).move(0, 0, h - .07)])


def radar(kind="sj", mat="fit"):
    """head of a submarine radar, axis at the origin: sj (cut dish), sd (T of rods), bar (long curved box, 1950 on), drum (ESM), box"""
    if kind == "sj":
        t = np.linspace(-1, 1, 9)
        P = np.array([[(.16 * (a * a + b * b * .3) - .08, a * .52, b * .28 * math.sqrt(max(1 - a * a * .5, .1))) for a in t] for b in (-1, -.4, .4, 1)])
        return join([outward(grid(P, mat=mat).solid(.025, 0)), bars([(-.05, 0, -.2)], [(.42, 0, -.02)], .025, 5, mat), block((.36, -.06, -.07), (.48, .06, .06), .015, mat), cyl(.10, .5, 10, mat).move(-.08, 0, -.55)])
    if kind == "sd":
        return join([bars([(0, -.75, 0), (0, -.55, .35), (0, 0, -.5)], [(0, .75, 0), (0, .55, .35), (0, 0, .45)], .03, 5, mat), lathe([(.06, -.5), (.05, .5)], 8, mat)])
    if kind == "bar":
        t = np.linspace(-1, 1, 7)
        P = np.array([[(.12 * a * a - .1 * (1 - b * b), a * .75, b * .22) for a in t] for b in (-1, -.5, 0, .5, 1)])
        return join([outward(grid(P, mat=mat).solid(.03, 0)), block((-.2, -.12, -.3), (0, .12, .1), .03, mat), bars([(-.08, 0, -.2)], [(.35, 0, -.1)], .025, 4, mat), block((.3, -.1, -.14), (.4, .1, -.04), .01, mat)])
    if kind == "drum":
        return lathe([(.12, 0), (.26, .05), (.26, .55), (.2, .68), (0, .72)], 14, mat)
    return join([block((-.25, -.6, -.2), (.2, .6, .25), .08, mat), cyl(.09, .4, 8, mat).move(0, 0, -.6)])


def snort(h=3.6, r=.22, mat="ship"):
    """snorkel head: intake with float valve and exhaust hood"""
    return join([lathe([(r, 0), (r, h - .8), (r * 1.5, h - .7), (r * 1.55, h - .15), (r * 1.2, h), (0, h + .02)], 14, mat), block((-r * 3.2, -r * .8, h - 1.15), (-r * .8, r * .8, h - .55), .08, mat), bars([(-r * 2, 0, 0)], [(-r * 2, 0, h - 1.1)], r * .55, 8, mat)])


def hatch(r=.42, h=.16, open_=False, mat="fit"):
    """deck hatch with coaming, domed lid, hand wheel and hinge"""
    lid = join([lathe([(r * 1.02, 0), (r * 1.05, .05), (r * .9, .10), (r * .45, .15), (0, .165)], 18, mat), tube(circle3(r * .32, .24), .018, 5, mat, closed=True), bars([(-r * .32, 0, .24), (0, -r * .32, .24)], [(r * .32, 0, .24), (0, r * .32, .24)], .014, 4, mat), block((-r * 1.3, -.09, -.02), (-r * .7, .09, .08), .015, mat)])
    out = [lathe([(r * 1.12, 0), (r * 1.1, h), (r * .92, h), (r * .92, .02)], 18, mat)]
    if open_:
        out += [lid.move(r * 1.15, 0, 0).rot("y", -105).move(-r * 1.15, 0, h), cyl(r * .92, .01, 18, "dark").move(0, 0, .02)]
    else:
        out.append(lid.move(0, 0, h))
    return join(out)


def circle3(r, z, n=14):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], 1)


def cleat(l=.6, mat="fit"):
    """horn cleat along x"""
    return join([tube(np.array([(-l / 2, 0, .16), (-l * .25, 0, .14), (l * .25, 0, .14), (l / 2, 0, .16)]), .045, 6, mat), bars([(-l * .18, 0, 0), (l * .18, 0, 0)], [(-l * .18, 0, .14), (l * .18, 0, .14)], .05, 6, mat)])


def liftring(r=.14, t=.028, mat="fit"):
    """eye for the crane hook, standing across x"""
    a = np.linspace(-.35, np.pi + .35, 11)
    return join([tube(np.stack([0 * a, r * np.cos(a), r * .55 + r * np.sin(a)], 1), t, 6, mat), block((-.05, -r * 1.25, -.02), (.05, r * 1.25, .03), .01, mat)])


def buoy(r=.45, mat=None, cage="fit"):
    """marker buoy in its cage, flush with the deck"""
    return join([lathe([(r, 0), (r, .06), (r * .8, .16), (0, .22)], 16, mat or coat("#b5512c", .5)), tube(circle3(r * 1.1, .03), .03, 5, cage, closed=True), bars([(-r * 1.1, 0, .03), (0, -r * 1.1, .03)], [(r * 1.1, 0, .25), (0, r * 1.1, .25)], .02, 4, cage)])


def netcutter(l=1.6, h=1.1, teeth=6, t=.05, mat="fit"):
    """saw on the bow deck that cuts nets: rises along x from the origin aft to its tip forward"""
    x = np.linspace(0, l, teeth * 2 + 1)
    up = h * (x / l) ** .8
    P = [(a, b + (.13 if i % 2 else 0)) for i, (a, b) in enumerate(zip(x, up))]
    return join([plate(P + [(l + .06, h * .9), (l * .92, 0), (0, -.06)], t, mat, bevel=.008), bars([(l * .5, -.35, 0), (l * .5, .35, 0)], [(l * .7, 0, h * .6)] * 2, .03, 5, mat)])


def jumpwire(points, eggs=(1.2, 1.5, 1.8), r=.018, mat="wire", sag=.01):
    """jumping wire or aerial through points; eggs: distances of the insulators from both ends"""
    P = np.asarray(points, float)
    out = []
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b - a)
        t = np.linspace(0, 1, 7)[:, None]
        q = a + (b - a) * t - np.array([0, 0, 1]) * sag * L * 4 * t * (1 - t)
        out.append(wire(q, r, mat, 4))
        d = (b - a) / L
        for e in eggs:
            for k in (e, L - e) if L > 3 * max(eggs) else ():
                c = a + d * k - np.array([0, 0, 1]) * sag * L * 4 * (k / L) * (1 - k / L)
                out.append(lathe([(0, -.11), (.05, -.07), (.065, 0), (.05, .07), (0, .11)], 8, coat("#5a3a2a", .25), "x").xf(at(c, d)))
    return join(out)


def saddle(rows, side=0, mat="ship", n=34, seg=20, rust=()):
    """ballast tank on the outside of a round hull. rows stern to bow: (x, y, z of its centre, half width, half height)"""
    T = spline_table(rows, n)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = np.stack([np.broadcast_to(T[:, :1], (n, seg)), T[:, 1:2] + T[:, 3:4] * np.sin(a), T[:, 2:3] + T[:, 4:5] * np.cos(a)], -1)
    p = skin(P, mat, np.stack([P[..., 0], np.broadcast_to(a * T[:, 4:5], (n, seg))], -1))
    return pair(p) if not side else p if side > 0 else mirror(p)


def hydroplane(span=2.2, chord=1.8, t=.12, taper=.75, sweep=.25, mat="ship", tip=True, stock=.14):
    """bow or stern plane to port: root at the origin, leading edge forward"""
    st = [(0, chord * .4, chord, 0, t), (span * .9, chord * .4 - sweep, chord * taper, 0, t), (span, chord * .4 - sweep - (.12 if tip else 0) * chord, chord * taper * (.78 if tip else 1), 0, t * .8)]
    return join([panel(st, mat), bars([(0, -.3, 0)], [(0, span * .25, 0)], stock, 8, mat)])


def guard(P, r=.05, mat="ship"):
    """bent tube that keeps wires off planes and propellers"""
    return tube(path(P, 14), r, 6, mat)


def shutter(l=1.7, h=.75, mat="ship", line=.03):
    """door of a torpedo tube or hull opening, flat, to be laid on with Hull.sign"""
    o = plan(-l / 2, l / 2, h / 2, aft=h * .48, fwd=h * .48, n=5)
    return grid(np.stack([xyz(offset(o, -line), 0), xyz(o, 0)], 1), mat="dark", wrap_rows=True) + bars(xyz([(-l * .5, 0)], 0), xyz([(-l * .5 - .12, 0)], 0), .02, 3, "dark")


def tubemouth(r=.33, l=1.2, mat="ship", cap=False):
    """mouth of a torpedo tube looking along +X, its rim at the origin. cap: closed by a domed cap"""
    out = [lathe([(r * 1.35, -l), (r * 1.3, -.12), (r * 1.18, 0), (r, 0), (r, -.55)], 18, mat, "x")]
    out.append(lathe([(r * 1.02, -.02), (r * .8, .10), (r * .3, .17), (0, .18)], 18, "fit", "x") if cap else cyl(r, .02, 18, "dark", "x").move(-.5, 0, 0))
    return join(out)


# ---------------------------------------------------------------- guns of submarines, for Ship.guns like those of flattop
GUNS.update(us4in50=(mount, dict(L=4.7, r=.17, r1=.09, h=1.35, foot=(.8, .5), breech=(1.5, .46, .5), seg=10)), us5in25wet=(mount, dict(L=3.1, r=.20, r1=.125, h=1.4, foot=(.95, .45), breech=(1.9, .62, .62), seg=10)),
            us3in50=(mount, dict(L=3.5, r=.12, r1=.065, h=1.3, foot=(.65, .5), breech=(1.2, .4, .42), seg=8)), uk4in=(mount, dict(L=3.9, r=.15, r1=.085, h=1.35, foot=(.75, .5), breech=(1.3, .44, .5), seg=10)),
            uk3in=(mount, dict(L=3.2, r=.11, r1=.065, h=1.25, foot=(.6, .5), breech=(1.1, .38, .4), seg=8)), de88=(mount, dict(L=3.7, r=.12, r1=.07, h=1.35, foot=(.7, .45), breech=(1.3, .4, .44), seg=10)),
            de2cm=(mount, dict(L=1.3, r=.045, r1=.025, h=1.35, foot=(.3, .9), breech=(.7, .16, .2), feed="box", seats=0, seg=6, lite=True)), jp14cm=(mount, dict(L=5.2, r=.21, r1=.115, h=1.5, foot=(.95, .5), breech=(1.8, .6, .6), seg=10)),
            su100=(mount, dict(L=4.7, r=.17, r1=.09, h=1.4, foot=(.8, .5), breech=(1.5, .5, .52), seg=10)), su45=(mount, dict(L=1.9, r=.065, r1=.04, h=1.25, foot=(.5, .6), breech=(.9, .26, .28), seg=8)),
            it100=(mount, dict(L=4.3, r=.16, r1=.09, h=1.35, foot=(.8, .5), breech=(1.4, .48, .5), seg=10)), it13=(mount, dict(tubes=((-.1, 0), (.1, 0)), L=1.0, r=.04, r1=.022, h=1.3, foot=(.3, .9), breech=(.7, .14, .18), feed="box", seats=0, seg=5, lite=True)),
            fr203x2=(turret, dict(tubes=((-.75, 0), (.75, 0)), L=8.6, r=.30, h=1.5, size=(8.0, 4.6, 2.5), front=.12, back=.05, round=1.4, seg=12)), mg=(mount, dict(L=.75, r=.03, r1=.018, h=1.15, foot=(.12, .95), breech=(.5, .09, .13), seats=0, feed="drum", seg=5, lite=True)))
