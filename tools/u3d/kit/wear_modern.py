"""Uniforms, work and town clothes 1865-1960. See GUIDE_modern.md.
o = Outfit(Body()); r = wear(o, "tommy 1916"); o.dress(f)            # a whole man from SETS; r = {"top": Cloth, "legs": Cloth, ...}
or piece by piece, from the inside to the outside: legs(o, "breeches"); c = top(o, "us tunic 1917", "#6b6040", mud=.4); belt(o, "us").
Lengths in cm, heights as names or units (garment.HEIGHTS), angles in degrees (0 front, 90 the man's left, 180 back): as in garment.py."""
import copy, math, os
import numpy as np
import bpy
from . import mat
from .core import Part, CM, join, path, grid, frame, rot, lathe, ball, tube, box, cyl, plate
from .garment import Z, lin, thicken, volume, hull2
from .drape import FABRIC, Cloth, clip
from .skin import neighbours, spread, step
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")

# ================================================================ cloths: "serge #6f6546 mud=.4 sweat=.3"
# kind: roughness, sheen, lines of the weave per unit, its depth, fuzz, mixed fibres, pattern, (kg/m2, stretch, bending, damping, thickness cm)
WEAVE = dict(
    serge=(.95, .5, 62, .30, .55, .32, "twill", (.40, 22, .8, .6, .28)), melton=(.97, .6, 40, .10, .95, .40, "plain", (.60, 30, 2.6, 1.6, .42)),
    flannel=(.95, .5, 56, .12, .7, .28, "plain", (.26, 14, .3, .4, .20)), drill=(.86, .12, 66, .40, .2, .12, "twill", (.28, 24, .5, .5, .18)),
    hbt=(.86, .12, 58, .80, .2, .20, "hbt", (.30, 26, .7, .6, .20)), denim=(.88, .12, 56, .55, .25, .45, "twill", (.36, 32, 1.4, 1, .22)),
    cord=(.92, .7, 34, 1.0, .4, .20, "wale", (.40, 24, 1.2, .8, .30)), tweed=(.97, .5, 40, .7, .9, .80, "hbt", (.42, 22, 1.4, .9, .32)),
    duck=(.88, .08, 50, .55, .25, .15, "plain", (.45, 42, 4.5, 2, .25)), poplin=(.78, .12, 80, .15, .15, .08, "plain", (.20, 18, .22, .3, .15)),
    padded=(.88, .1, 66, .3, .25, .14, "plain", (.60, 26, 7, 3, .9)), blanket=(.98, .7, 30, .5, 1.0, .5, "plain", (.60, 24, 3.0, 2, .45)),
    pelt=(.95, .25, 30, .0, .5, .10, "none", (.90, 50, 9, 4, .8)), oilskin=(.42, .0, 60, .1, .05, .05, "plain", (.35, 40, 3.0, 2, .2)))
FABRIC.update({k: v[-1] for k, v in WEAVE.items()})


def weave(name, c="#6f6546", kind="serge", wear=.25, dirt=.2, mud=0.0, sweat=0.0, dust=0.0, fade=.35, seed=0, rough=None, heather=None, fleck=None, stitch=None, crease=1.0, mudc="#57462f", dustc="#a8946f", check=None, cs=.35, quilt=0.0, **kw):
    """cloth with mixed fibres, its own weave, stitched edges (attribute sew), creases (attribute crease), mud from below, sweat under the arms, dust.
    check: second colour of a window check of cs units; quilt: cm between the seams of padding"""
    n = mat.Net(name)
    r, sheen, dens, wb, fz, he, pat, _ = WEAVE[kind]
    he, c, S, T = he if heather is None else heather, mat.rgb(c), mat.shade, mat.toward
    m, ramp, mix = n.math, n.ramp, n.mix
    mul = lambda a, b: m("MULTIPLY", a, b)
    add = lambda a, b: m("ADD", a, b)
    big, mid, fib = n.noise(.55, 4, .6, seed=seed), n.noise(3.2, 5, .62, seed=seed + 7), n.noise(62, 2, .75, seed=seed + 1)
    col = mix(ramp(big, .3, .7), S(c, .85), S(c, 1.13))
    col = mix(mul(ramp(mid, .42, .72), .55 * fade), col, T(S(c, 1.35), (.42, .38, .30), .22))
    col = mix(mul(ramp(mid, .5, .28), .28), col, S(c, .70))
    col = mix(mul(ramp(fib, .54, .72), he), col, mat.rgb(fleck) if fleck else T(S(c, 1.8), (.5, .45, .33), .3))
    col = mix(mul(ramp(fib, .46, .28), he), col, S(c, .45))
    uv = n.uv(1.0)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=uv) for k in (0, 1))
    sin = lambda x: m("SINE", mul(x, 6.2832))
    if check:
        ln = lambda x: ramp(m("PINGPONG", x, cs / 2), .016, .010)
        col = mix(mul(m("MAXIMUM", ln(u), ln(v)), .75), col, mat.rgb(check))
    if pat == "twill":
        w = sin(mul(add(u, v), dens))
    elif pat == "hbt":
        w = sin(mul(add(v, m("PINGPONG", u, .062)), dens))
        col = mix(mul(ramp(w, -.6, .8), .16 if kind == "hbt" else .4), col, T(S(c, 1.7), (.5, .47, .4), .3))
    elif pat == "wale":
        w = m("ABSOLUTE", sin(mul(u, dens / 2)))
        col = mix(mul(ramp(w, .5, 0), .55), col, S(c, .4))
    else:
        w = mul(sin(mul(u, dens)), sin(mul(v, dens)))
    if kind == "denim":
        col = mix(mul(ramp(w, .1, .9), .30), col, T(S(c, 2.0), (.6, .6, .6), .4))
    edge, cav, soft = n.attr("edge", "Fac"), n.attr("cav", "Fac"), n.attr("crease", "Fac")
    if wear:
        col = mix(mul(ramp(edge, .03, .55), wear), col, T(S(c, 1.5), (.46, .42, .35), .3))
    col = mix(mul(ramp(cav, .04, .55), .5), col, S(c, .42))
    # ---- stitching: sew = (cm from the edge, cm along it, second row)
    sew = n.attr("sew")
    d, s, d2 = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=sew) for k in (0, 1, 2))
    off = m("ABSOLUTE", m("SUBTRACT", d, .55))
    off = m("MINIMUM", off, m("ABSOLUTE", m("SUBTRACT", d, add(d2, mul(m("LESS_THAN", d2, .1), -9)))))
    dash = ramp(m("ABSOLUTE", m("SUBTRACT", m("FRACT", m("DIVIDE", s, .42)), .5)), .40, .33)
    thread = mul(ramp(off, .085, .05), dash)
    groove = ramp(off, .30, .0)
    col = mix(mul(groove, .45), col, S(c, .5))
    col = mix(mul(thread, .8), col, mat.rgb(stitch) if stitch else T(S(c, 1.5), (.45, .4, .3), .25))
    if quilt:
        x = m("FRACT", m("DIVIDE", u, quilt * CM))
        x = mul(m("MINIMUM", x, m("SUBTRACT", 1.0, x)), quilt)
        q = mul(ramp(x, .10, .05), ramp(m("ABSOLUTE", m("SUBTRACT", m("FRACT", mul(v, 28.0)), .5)), .40, .33))
        g = ramp(x, .75, .0)
        col = mix(mul(g, .5), col, S(c, .45))
        col = mix(mul(q, .7), col, T(S(c, 1.5), (.45, .4, .3), .25))
        thread, groove = m("MAXIMUM", thread, q), m("MAXIMUM", groove, g)
    # ---- wear and tear
    rest = n.attr("rest")
    z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=rest)
    ro = r if rough is None else rough
    if sweat:
        A = n.put("ShaderNodeVectorMath", {"operation": "ABSOLUTE"}, Vector=rest)
        A = n.put("ShaderNodeVectorMath", {"operation": "MULTIPLY"}, Vector=n.put("ShaderNodeVectorMath", {"operation": "SUBTRACT"}, Vector=A, i1=(.0, 1.25, 9.05)), i1=(.9, 1.2, .72))
        B = n.put("ShaderNodeVectorMath", {"operation": "MULTIPLY"}, Vector=n.put("ShaderNodeVectorMath", {"operation": "SUBTRACT"}, Vector=rest, i1=(-1.0, 0, 9.55)), i1=(.8, 1.15, .6))
        L = lambda x: n.put("ShaderNodeVectorMath", {"operation": "LENGTH"}, 1, Vector=x)
        q = add(m("MINIMUM", m("DIVIDE", L(A), .45 + .5 * sweat), m("DIVIDE", L(B), .3 + .7 * sweat)), mul(m("SUBTRACT", n.noise(2.6, 5, .6, seed=seed + 21), .5), .9))
        col = mix(mul(ramp(q, 1.02, .86), .45 + .2 * min(sweat, 1)), col, S(c, .38))
        col = mix(mul(ramp(m("ABSOLUTE", m("SUBTRACT", q, 1.04)), .07, .0), .22), col, (.55, .52, .45))
    col = mat.grime(n, col, dirt, seed)
    if dust:
        k = mul(add(.35, mul(ramp(z, 5.5, .3), .65)), ramp(n.noise(1.4, 6, .65, seed=seed + 31), .25, .75, .35, 1))
        col = mix(mul(k, dust), col, mat.rgb(dustc))
    h = add(mul(w, .30 * wb), mul(n.noise(46, 3, .75, seed=seed), .55 * fz))
    nm = n.bump(h, .32, .011)
    nm = n.bump(m("SUBTRACT", thread, mul(groove, .8)), .7, .022, nm)
    if crease:
        ridge = lambda sc, sd: m("SUBTRACT", 1.0, m("ABSOLUTE", mul(m("SUBTRACT", n.noise(1.5, 3, .5, vec=n.uv(sc), dist=.7, seed=sd), .5), 7.0)), clamp=True)
        k = add(.16, mul(soft, .9))
        nm = n.bump(add(mul(ridge((.9, 3.6), 0), k), mul(ridge((3.4, 1.1), 1), mul(k, .6))), min(1, .38 * crease), .05, nm)
        nm = n.bump(n.noise(2.4, 4, .55, dist=.5, seed=seed + 5), .22 * crease, .09, nm)
    if mud:
        bl, dr = n.noise(1.9, 8, .7, seed=seed + 11), n.voronoi(6.5, vec=n.rest(1, seed + 2))
        low = ramp(z, 5.2, .5, 0, .62, smooth=False)
        k = ramp(add(bl, low), 1.02 - .52 * mud, 1.16 - .45 * mud)
        k = m("MAXIMUM", k, mul(mul(ramp(dr, .13, .08), ramp(n.noise(3, 2, .5, seed=seed + 13), .5, .56)), ramp(z, 7.5, 2.0, 0, 1)))
        dry = mix(ramp(n.noise(4.5, 5, .7, seed=seed + 12), .35, .65), S(mat.rgb(mudc), .62), S(mat.rgb(mudc), 1.35))
        col = mix(mul(k, .88), col, dry)
        nm = n.bump(k, .35, .03, nm)
        ro = mix_(m, k, ro, .97)
    return n.finish(col, ro, 0, nm, Sheen_Weight=sheen * .45, Sheen_Roughness=.5, Sheen_Tint=T(S(c, 1.4), (.8, .8, .8), .3), Specular_IOR_Level=.22 if kind != "oilskin" else .5)


def mix_(m, k, a, b):
    return m("ADD", a, m("MULTIPLY", k, m("SUBTRACT", b, a)))


def fab(text, color=None, **opt):
    """a cloth by description. Kinds of this module (WEAVE) and all of mat.py; a bare colour is serge. color: another colour (or another cloth); opt: added or changed options such as mud=.5 sweat=.3 wear=.4"""
    if color:
        text = color if color[0] != "#" else " ".join([color if x[0] == "#" else x for x in text.split()])
        if color[0] == "#" and color not in text:
            text += " " + color
    w = text.split()
    w = ["serge"] + w if w[0][0] == "#" else w
    c = [x for x in w[1:] if x[0] == "#"][:1]
    d = dict(x.split("=", 1) for x in w[1:] if "=" in x)
    d.update({k: "%g" % v if not isinstance(v, str) else v for k, v in opt.items() if v is not None})
    text = " ".join([w[0]] + c + ["%s=%s" % i for i in d.items()])
    if w[0] in WEAVE and text not in mat.DEFINED:
        num = lambda v: float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
        kw = {k: num(v) for k, v in d.items()}
        mat.define(text, lambda nm: fresh(nm, lambda: weave(nm, *(c or ["#6f6546"]), w[0], **kw)))
    return text


def fresh(name, make):
    """builds a defined material although Part.subsurf() and others left an empty one of the same name behind"""
    old = bpy.data.materials.get(name)
    if old:
        old.name = "old"
    m = make()
    if old:
        old.user_remap(m)
        bpy.data.materials.remove(old)
    return m


def tone(text, f):
    """the same cloth, lighter or darker"""
    c = [x for x in text.split() if x[0] == "#"][0].lstrip("#")
    return fab(text, "#" + "".join("%02x" % max(0, min(255, int(int(c[i:i + 2], 16) * f))) for i in (0, 2, 4)))


# ================================================================ small tools
def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def noise(P, seed=0):
    """smooth random hills, -1..1; blobs of size 1"""
    P = np.asarray(P, float) + 37.3 + seed * 11.7
    i = np.floor(P).astype(np.int64)
    f = P - i
    f = f * f * (3 - 2 * f)
    k = P.shape[-1]
    M = np.array([374761393, 668265263, 1440662683], np.int64)[:k]
    out = 0
    for c in range(1 << k):
        b = np.array([(c >> j) & 1 for j in range(k)])
        h = ((i + b) * M).sum(-1)
        h = (h ^ (h >> 13)) * 1274126177
        out = out + (((h ^ (h >> 16)) & 0xffff) / 32767.5 - 1) * np.prod(np.where(b, f, 1 - f), -1)
    return out


def ridge(x, sharp=1.6):
    """noise -> folds: narrow crests, wide valleys"""
    return np.clip(1 - np.abs(x) * 1.9, 0, 1) ** sharp


def soft(G, n=1, rim=True):
    """evens out a grid of values (rows, columns, ...); the rim moves only along itself"""
    for _ in range(n):
        A = np.pad(G, ((1, 1), (1, 1)) + ((0, 0),) * (G.ndim - 2), "edge")
        G = (A[1:-1, 1:-1] * 4 + A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:]) / 8
    return G


def plan(w, h, corner=1.2, low="straight", dip=0.0, cut="round", at=(), step_=.85, top=0.0):
    """flat pattern of a pocket, flap, strap or patch -> X, D (cm sideways from the middle, cm down from the top edge), (rows, columns).
    corner: radius of the lower corners (cut: round, clip); low: lower edge straight, point, scallop, wave, arc with dip cm; at: extra columns (cm); top: radius of the upper corners"""
    x = np.unique(np.round(np.concatenate([np.linspace(-w / 2, w / 2, max(5, int(w / step_) + 1)), np.asarray(at, float)]), 3))
    f = np.abs(x) / (w / 2)
    e = dict(straight=0 * f, point=1 - f, scallop=np.maximum(np.clip(1 - f * 2.2, 0, 1), np.clip((f - .62) / .38, 0, 1) * .55), wave=.5 + .5 * np.cos(f * 2 * np.pi), arc=np.sqrt(np.clip(1 - f * f, 0, 1)))[low] * dip
    b = h + e - (dip if low == "arc" else 0)
    n = max(4, int(h / step_) + 1)
    v = np.linspace(0, 1, n)
    if corner:
        k = min(corner / h, .5)
        v = np.unique(np.round(np.concatenate([v[v < 1 - k], 1 - k * (1 - np.sin(np.linspace(0, np.pi / 2, 5)))]), 4))
    if top:
        k = min(top / h, .5)
        v = np.unique(np.round(np.concatenate([k * (1 - np.sin(np.linspace(np.pi / 2, 0, 5))), v[v > k]]), 4))
    D = v[:, None] * b[None]
    X = np.repeat(x[None], len(v), 0)
    for r, q in ((corner, b[None] - D), (top, D)):
        if r:
            t = np.clip(r - q, 0, r)
            s = r - np.sqrt(np.maximum(r * r - t * t, 0)) if cut == "round" else t
            X = X * (1 - np.minimum(s, w / 2 - .05) / (w / 2))
    return X, D


# ---- places on the shell of a garment
def cast(c, Q, n):
    """points Q near the shell of c, moved onto it along n"""
    t = c._tree()[0]
    S = np.asarray(Q, float)
    n = np.broadcast_to(np.asarray(n, float), S.shape).reshape(-1, 3)
    out = []
    for q, d in zip(S.reshape(-1, 3), n):
        a, b = t.ray_cast(q, d, 1.2), t.ray_cast(q, -d, 1.2)
        h = [x for x in (a, b) if x[0] is not None]
        out.append(min(h, key=lambda x: x[3])[0] if h else t.find_nearest(q)[0])
    return np.array(out, float).reshape(S.shape)


def around(o, c, a, z):
    """places on the trunk of c at angles a (degrees) and heights z"""
    a, z = np.broadcast_arrays(np.radians(np.asarray(a, float)), np.asarray(z, float))
    m, t = c.axes["mid"](z.ravel()), c._tree()[0]
    out = []
    for x, h, e in zip(m, z.ravel(), np.stack([np.cos(a.ravel()), np.sin(a.ravel()), 0 * m], 1)):
        r = t.ray_cast((x, 0, h), e, 4)
        out.append(r[0] if r[0] is not None else t.find_nearest(np.array([x, 0, h]) + e * 1.3)[0])
    return np.array(out, float).reshape(a.shape + (3,))


def on_leg(o, c, t, a, side=1):
    """places on a trouser leg: share of the way, degrees round it (0 front, 90 outer side)"""
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.radians(np.asarray(a, float)))
    s = t.ravel() * (l1 + l2)
    k = np.where((s < l1)[:, None], A + (B - A) / l1 * s[:, None], B + (C - B) / l2 * (s - l1)[:, None])
    e = np.stack([np.cos(a.ravel()), np.sin(a.ravel()), 0 * s], 1)
    tr, out = c._tree()[0], []
    for q, d in zip(k * (1, side, 1), e * (1, side, 1)):
        h = tr.ray_cast(q, d, 2.2)
        out.append(h[0] if h[0] is not None else tr.find_nearest(q + d * .7)[0])
    return np.array(out, float).reshape(t.shape + (3,))


def over(c, x, y):
    """places on the shoulders, seen from above"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    t = c._tree()[0]
    out = [(t.ray_cast((a, b, 13), (0, 0, -1), 6)[0] or t.find_nearest((a, b, 10.5))[0]) for a, b in zip(x.ravel(), y.ravel())]
    return np.array(out, float).reshape(x.shape + (3,))


def crest(c):
    """x of the shoulder line at sideways place y (units)"""
    if getattr(c, "crest", None) is None:
        ys, xs = np.linspace(.75, 1.4, 6), np.linspace(-.7, .7, 29)
        top = [xs[np.argsort(-over(c, xs, y)[:, 2])[:3]].mean() for y in ys]
        c.crest = np.polyfit(ys, top, 1)
    return lambda y: np.polyval(c.crest, np.clip(np.abs(y), .7, 1.5))


def on(o, c, *at):
    """a place on c -> (point, outwards, downwards). at: (y cm, height) at the front, ("back", y, z), ("round", angle, z), ("arm", share, angle, side), ("leg", share, angle, side)"""
    k, a = (at[0], at[1:]) if isinstance(at[0], str) else ("front", at)
    down = np.array([0, 0, -1.0])
    if k in ("front", "back"):
        p = o.front(c, [a[0] * CM], [Z(a[1])], k == "back")[0]
    elif k == "round":
        p = around(o, c, [a[0]], [Z(a[1])])[0]
    elif k == "arm":
        p, q = o.on_arm(c, np.array([a[0], a[0] + .03]), np.array([a[1]] * 2), a[2])
        down = q - p
    else:
        p = on_leg(o, c, [a[0]], [a[1]], a[2])[0]
    n = unit(o._shell_normals(c, p[None])[0])
    m = c.axes["mid"](np.array([p[2]]))[0]
    if k != "arm" and n @ (p - [m, p[1] * (k == "leg") * .5, p[2]]) < 0:
        n = -n
    return p, n, unit(down - n * (down @ n))


def flat(c, spot, X, D, turn=0.0):
    """a flat pattern (cm) laid on the shell round a spot from on(): X to the right as the onlooker sees it, D downwards"""
    p, n, d = spot
    s = np.cross(n, d)
    if turn:
        a = math.radians(turn)
        s, d = s * math.cos(a) + d * math.sin(a), d * math.cos(a) - s * math.sin(a)
    return cast(c, p + (np.asarray(X)[..., None] * s + np.asarray(D)[..., None] * d) * CM, n)


# ---- pieces of cloth sewn on
def sewing(P, sides="tblr", second=0.0):
    """for every place of a grid: cm to the nearest of the sewn edges (top row, bottom row, left and right column), cm along it, second row of stitches"""
    V = P.reshape(-1, 3)
    best, along = np.full(len(V), 99.0), np.zeros(len(V))
    for e in sides:
        Q = dict(t=P[0], b=P[-1], l=P[:, 0], r=P[:, -1])[e]
        a, d = Q[:-1], np.diff(Q, axis=0)
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        t = np.clip(((V[:, None] - a) * d).sum(-1) / L ** 2, 0, 1)
        g = np.linalg.norm(V[:, None] - a - t[..., None] * d, axis=2)
        i = g.argmin(1)
        r = np.arange(len(V))
        s, q = np.concatenate([[0], np.cumsum(L)])[i] + t[r, i] * L[i], g[r, i]
        m = q < best
        best[m], along[m] = q[m], s[m]
    return np.stack([best / CM, along / CM + 1, 0 * best + second], 1)


def sheet(o, P, N, W, mt, h=0.0, thick=.2, sew="tblr", second=0.0, uv01=False, back=2, label="trim", lift=0.0, grow=False, cover=False, wrap=False):
    """cloth or leather lying h cm off the places P (rows, columns, 3) with directions N; W: weights of the places. sew: stitched edges"""
    r, k = P.shape[:2]
    for _ in range(2):
        N = unit(soft(N))
    Q = P + N * ((np.asarray(h, float) + lift) * np.ones((r, k)) * CM)[..., None]
    g = grid(Q, mat=mt, wrap=wrap)
    if uv01:
        u, v = np.meshgrid(np.linspace(0, 1, k + wrap), np.linspace(1, 0, r))
        g.uv = grid(Q, uv=np.stack([u, v], -1), wrap=wrap).uv
    if (g.normals() * N.reshape(-1, 3)).sum() < 0:
        g = g.flip()
    if sew:
        g.at["sew"] = sewing(Q, sew, second)
    g.w = {b: x.ravel() if np.ndim(x) else np.full(r * k, float(x)) for b, x in W.items()}
    s = thicken(g, thick * CM, back)
    o.layer(s, label, None, cover, grow=grow)
    return s


def piece(o, c, B, mt=None, h=0.0, stiff=3, lift=.02, label=None, **kw):
    """sheet() on a garment. B: places on its shell (rows, columns, 3); stiff: rounds of ironing, it bridges the folds below"""
    r, k = B.shape[:2]
    P, N = c.at(B.reshape(-1, 3), 0)
    P, N = P.reshape(r, k, 3), N.reshape(r, k, 3)
    if stiff:
        S = soft(P, stiff)
        P = P + N * np.maximum(((S - P) * N).sum(-1), 0)[..., None]
        N = unit(soft(N, min(stiff, 6)))
    return sheet(o, P, N, o._from(c, P.reshape(-1, 3)), fab(mt) if mt else c.part.mats[0], np.asarray(h, float) + c.thick / CM + lift, label=label or c.label + "_trim", **kw)


def strip(o, c, B, prof, mt=None, sew=None, label=None, gap=.1, ends=True):
    """a narrow band with the cross-section prof = [(cm sideways, cm high), ...] along places B on the shell; sew: (first, second) row of stitches, cm from the first point of prof"""
    B = path(B, max(4, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / gap)))
    P, N = c.at(B, c.thick)
    for _ in range(3):
        N[1:-1] = N[1:-1] * .5 + (N[:-2] + N[2:]) * .25
    T = np.gradient(P, axis=0)
    S = unit(np.cross(N, T))
    x, h = np.array(prof, float).T
    H = np.repeat(h[None], len(P), 0)
    if ends:
        H[[0, -1]] = np.minimum(H[[0, -1]], -.05)
    V = P[:, None] + S[:, None] * (x * CM)[None, :, None] + N[:, None] * (H * CM)[..., None]
    g = grid(V, mat=fab(mt) if mt else c.part.mats[0])
    g = g if (g.normals() * np.repeat(N, len(x), 0)).sum() > 0 else g.flip()
    if sew is not None:
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) / CM + 1
        g.at["sew"] = np.stack([np.tile(x - x[0] + .55 - sew[0], len(P)), np.repeat(s, len(x)), np.full(len(g.v), sew[1] - sew[0] + .55 if len(sew) > 1 else 0)], 1)
    W = o._from(c, P)
    g.w = {b: np.repeat(w, len(x)) for b, w in W.items()}
    o.layer(g, label or c.label + "_seams", None, False, grow=False)
    return g


SEAM = dict(plain=([(-.6, -.12), (-.17, .05), (0, -.09), (.17, .05), (.6, -.12)], None), lap=([(-.8, -.12), (-.62, .07), (.30, .10), (.42, .06), (.5, -.12)], (.75,)),
            twin=([(-.9, -.12), (-.7, .08), (.7, .08), (.9, -.12)], (.55, 1.25)), pipe=([(-.22, -.08), (-.17, .16), (0, .24), (.17, .16), (.22, -.08)], None))


def seam(o, c, B, kind="plain", mt=None):
    """seam along places B: plain, lap (one row of stitches), twin (two rows), pipe (coloured piping, mt)"""
    p, s = SEAM[kind]
    return strip(o, c, B, p, mt, s)


# ================================================================ buttons and metal
def button(kind="gs", r=1.2, mt=None):
    """one button, back on z = 0, in cm. gs: brass with raised rim and badge; pebble; hole4 (horn, plastic, bone); star; leather; cloth; snap; flat"""
    if kind in ("gs", "star", "eagle"):
        m = mt or "brass wear=.3 dirt=.4 rough=.36"
        p = lathe([(r * .6, 0), (r * .97, .03 * r), (r, .13 * r), (r * .93, .22 * r), (r * .84, .20 * r), (r * .78, .27 * r), (r * .45, .43 * r), (0, .48 * r)], 16, m)
        if kind == "star":
            a = np.arange(10) * np.pi / 5
            s = np.stack([np.sin(a), np.cos(a)], 1) * np.where(np.arange(10) % 2, .26, .62)[:, None] * r
            return p + plate(s, .12 * r, m, plane="xy").move(0, 0, .44 * r)
        return p + join([ball(q * r, m, 6, (1, 1, .45)).move(x * r, y * r, z * r) for q, x, y, z in ((.18, 0, .42, .36), (.24, 0, .05, .43), (.13, .28, .1, .38), (.13, -.28, .1, .38), (.17, 0, -.36, .37))])
    if kind == "pebble":
        return lathe([(r * .7, 0), (r, .05 * r), (r, .16 * r), (r * .9, .24 * r), (r * .8, .24 * r), (r * .4, .40 * r), (0, .44 * r)], 14, mt or "paint #6d7062 wear=.35 rough=.7")
    if kind == "snap":
        return lathe([(r, 0), (r, .2 * r), (r * .8, .35 * r), (r * .55, .3 * r), (0, .34 * r)], 12, mt or "blued")
    if kind in ("leather", "cloth"):
        p = lathe([(r * .85, 0), (r, .18 * r), (r * .85, .42 * r), (r * .4, .58 * r), (0, .6 * r)], 12, mt or "leather #4a2e18")
        return p + (join([tube([(math.cos(a) * r * .8, math.sin(a) * r * .8, .47 * r), (0, 0, .62 * r), (-math.cos(a) * r * .8, -math.sin(a) * r * .8, .47 * r)], .05 * r, 4, p.mats[0]) for a in (.5, 2.07)]) if kind == "leather" else 0)
    m = mt or "horn #3a2f24 rough=.4"
    p = lathe([(r * .75, 0), (r * .98, .08 * r), (r, .24 * r), (r * .9, .34 * r), (r * .72, .26 * r), (r * .55, .22 * r), (0, .22 * r)], 14, m)
    if kind == "flat":
        return p
    q = [(.2, .2), (-.2, .2), (-.2, -.2), (.2, -.2)] if kind == "hole4" else [(.2, 0), (-.2, 0)]
    dots = [cyl(.085 * r, .02 * r, 6, "plain #0c0a08").move(x * r, y * r, .23 * r) for x, y in q]
    return p + join(dots + [tube([(x * r, y * r, .22 * r), (0, 0, .30 * r), (-x * r, -y * r, .22 * r)], .05 * r, 4, "linen #a89a7c") for x, y in q[:len(q) // 2]])


def fasten(o, P, N, W, kind="gs", r=1.2, mt=None, lift=0.0, up=(0, 0, 1), label="buttons", part=None):
    """buttons (or any small part modelled in cm on z = 0) at points P with directions N"""
    q, out = (part or button(kind, r, mt)).scale(CM), []
    for i, (p, n) in enumerate(zip(np.reshape(P, (-1, 3)), np.reshape(N, (-1, 3)))):
        f = frame(n, up)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p + unit(n) * lift * CM
        w = {b: float(np.reshape(x, -1)[i]) for b, x in W.items()}
        out.append(q.xf(m).skin({b: x for b, x in w.items() if x > .02}))
    s = join(out)
    o.layer(s, label, None, False, grow=False)
    return s


def buttons(o, c, B, kind="gs", r=1.2, mt=None, lift=.3, hole=0.0, turn=0.0, mat=None):
    """buttons at places B on the shell; hole: cm length of a sewn buttonhole running to one side, turn: its direction in degrees (0 sideways, 90 down)"""
    B, mt = np.reshape(np.asarray(B, float), (-1, 3)), mt or mat
    P, N = c.at(B, c.thick)
    W = o._from(c, P)
    if hole:
        a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        L = np.stack([np.cos(a) * hole / 2 + hole * .28, np.sin(a) * .16 + .04 * np.sign(np.sin(a)), 0 * a + .02], 1)
        q = tube(L, .085, 4, tone(c.part.mats[0], .62) if "#" in c.part.mats[0] else c.part.mats[0], closed=True, caps=False).rot("z", turn)
        fasten(o, P, N, W, lift=lift, part=q, label=c.label + "_trim")
    return fasten(o, P, N, W, kind, r, mt, lift)


# ================================================================ parts of a jacket
def lap(o, c, y=(-2.2, -2.2), z=(None, "hem"), mt=None, inner=5.0, sew="l", second=0.0, thick=.24, side=1):
    """the edge of the left front lying over the right front: a line down the front at y cm (top, bottom). side -1: the right one lies on top"""
    if z[0] is None:
        top = c.edge("neck")[0]
        z0 = top[top[:, 0].argmax(), 2] - .02
    else:
        z0 = Z(z[0])
    z1 = c.hem if z[1] == "hem" else Z(z[1])
    n = max(6, int((z0 - z1) / .085))
    X = np.array([0, .4, 1.3, 2.6, 3.8, inner])
    h = np.array([0, .03, 0, -.03, -.16, -thick - .16])
    t = np.linspace(0, 1, n)
    Y = (y[0] + (y[1] - y[0]) * t)[:, None] + X[None] * side
    B = o.front(c, Y * CM, np.repeat((z0 + (z1 - z0) * t)[:, None], 6, 1))
    return piece(o, c, B, mt, h[None], 1, sew=sew if side > 0 else sew, thick=thick, second=second)


def pocket(o, c, at, w=14.0, h=16.0, flap=5.5, pleat=None, corner=1.4, cut="round", low="straight", dip=0.0, fcorner=.5, button="gs", r=.95, mt=None, bmat=None, turn=0.0, swell=.7, pouch=0.0, over_=.35, hole=2.0, buttons_=1, second=0.0, label=None):
    """patch pocket. at: a place as for on(), the middle of its top edge; flap: cm it hangs down (0 none); pleat: box, inverted, bellows; low, dip: shape of the flap's lower edge (straight, point, scallop, wave);
    pouch: cm a bellows pocket stands off; h = 0: only a flap (inside pocket). button: kind or None"""
    s, m = on(o, c, *at), mt
    top = 0.0
    if h:
        b = 2.0 if w > 11 else 1.5
        X, D = plan(w, h, corner, cut=cut, at=[-b - .12, -b + .05, b - .05, b + .12] if pleat in ("box", "inverted") else ())
        u, v = np.abs(X) / (w / 2), D / h
        bulge = swell * np.sin(np.clip(v * 1.05, 0, 1) * np.pi) ** .7 * np.clip(1 - u ** 3, 0, 1)
        if pleat == "box":
            bulge = bulge + .22 * (np.abs(X) < b)
        elif pleat == "inverted":
            bulge = bulge - .20 * (np.abs(X) < .3) + .12 * (np.abs(X) < b)
        if pouch:
            bulge = bulge + pouch * step(np.minimum((1 - u) * w / 2, (1 - v) * h), 0, .9)
        piece(o, c, flat(c, s, X, D, turn), m, bulge, 4, sew="tblr", second=second, label=label)
        top = float(np.median(bulge[:max(2, len(X) // 3)])) + .15
    if flap:
        X, D = plan(w + 2 * over_, flap, fcorner, low, dip, cut=cut)
        v = np.clip(D / flap, 0, 1)
        k = .05 + top * step(v, 0, .25) + .28 * v * v
        piece(o, c, flat(c, s, X, D - .5, turn), m, k, 5, sew="blr", back=0, label=label)
        if button:
            e = 1 if low in ("point", "scallop", "wave") else 0
            xs = [0] if buttons_ == 1 else np.linspace(-w * .3, w * .3, buttons_)
            B = flat(c, s, np.array(xs, float), np.array([flap + dip * e - 2.2] * len(xs)), turn)
            buttons(o, c, B, button, r, bmat, lift=top + .36, hole=hole, turn=90)
    return s


def slash(o, c, at, w=15.0, turn=20.0, welt=1.4, mt=None):
    """slanting pocket opening with a welt"""
    X, D = np.meshgrid(np.linspace(-w / 2, w / 2, int(w)), np.linspace(-welt / 2, welt / 2, 4))
    return piece(o, c, flat(c, on(o, c, *at), X, D, turn), mt, np.array([[-.12], [.10], [.12], [0]]), 3, sew="tb", thick=.2)


def patch(o, c, at, w=12.0, h=14.0, mt=None, corner=3.0, turn=0.0, thick=.16, second=0.0, rag=0.0, seed=0, lift=.03):
    """a piece sewn on: elbow and knee patches, mended holes (rag: uneven outline and coarse stitches)"""
    X, D = plan(w, h, corner, top=corner)
    if rag:
        q = noise(np.stack([X / 4, D / 4], -1), seed), noise(np.stack([X / 4, D / 4], -1), seed + 5)
        X, D = X + q[0] * rag, D + q[1] * rag
    B = flat(c, on(o, c, *at), X, D - h / 2, turn)
    p = piece(o, c, B, mt, .02, 3, thick=thick, second=second, lift=lift)
    if rag:
        O = np.concatenate([B[0], B[1:, -1], B[-1, ::-1][1:], B[::-1, 0][1:]])
        O = path(O, max(8, int(np.linalg.norm(np.diff(O, axis=0), axis=1).sum() / CM / 1.3)))
        P, N = c.at(O, c.thick + (thick + .08) * CM)
        I = unit(B.reshape(-1, 3).mean(0) - O)
        q = [tube([a - i * .45 * CM - n * .12 * CM, a + n * .02 * CM, a + i * .45 * CM], .055 * CM, 4, "linen #c9bfa6") for a, n, i in zip(P, N, I)]
        W = o._from(c, P)
        o.layer(join([x.skin({b: float(w_[j]) for b, w_ in W.items() if w_[j] > .02}) for j, x in enumerate(q)]), c.label + "_trim", None, False, grow=False)
    return p


def shoulder(o, c, side=1, width=5.0, length=12.0, mt=None, end="point", board=False, piping=None, button="gs", r=.9, bmat=None, out=0.0, sew="blr", edge=None, thick=None, taper=.0, slide=None):
    """shoulder strap from the sleeve seam to the collar. end: point, round, square, slant; board: stiff; piping: colour of its edge; edge: (width, material) braid round it; slide: (cm from the sleeve, cm wide, material) cloth loop.
    Returns the function spot(cm from the sleeve, cm across) for letters and stars: tag()"""
    f = crest(c)
    y0 = 1.375 + out * CM
    X, D = plan(width, length, dict(point=.01, round=width * .48, square=.4, slant=.01)[end], "point" if end == "point" else "straight", 1.6 if end == "point" else 0)
    X = X * (1 - taper * D / D.max())
    if end == "slant":
        D = D * (1 - .10 * (X / width + .5))
    dx = side

    def base(X, D):
        y = y0 - np.asarray(D) * CM * .97
        return over(c, f(y) + np.asarray(X) * CM * dx, y * side)
    st = 24 if board else 7
    t = thick or (.30 if board else .2)
    h = .10 + .12 * np.clip(1 - np.abs(D - .4) / 1.2, 0, 1)
    if piping:
        X2, D2 = plan(width + .7, length + .35, dict(point=.01, round=width * .48, square=.5, slant=.01)[end], "point" if end == "point" else "straight", 1.6 if end == "point" else 0)
        piece(o, c, base(X2 * (1 - taper * D2 / D2.max()), D2), piping, .02, st, sew="", thick=t * .75, label=c.label + "_straps")
        h = h + .12
    P = piece(o, c, base(X, D), mt, h, st, sew=sew, thick=t, back=0, label=c.label + "_straps")
    top = t + .12 + (.12 if piping else 0)

    def spot(d, x=0.0):
        return base(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(d, float)))
    if button:
        buttons(o, c, spot(length + (0 if end == "point" else -1.6)), button, r, bmat, lift=top + .1)
    if slide:
        d0, w, m = slide
        x, d = np.meshgrid(np.linspace(-width / 2 - .25, width / 2 + .25, 7), np.linspace(d0, d0 + w, 4))
        piece(o, c, base(x, d), m, top + .02, st, sew="", thick=.14, label=c.label + "_straps")
    spot.top, spot.side, spot.width, spot.length = top, side, width, length
    return spot


class Collar:
    """the finished collar: P, N (rows, columns), W weights; fold = first row of the turned-down part"""

    def __init__(self, P, N, W, fold, standing):
        self.P, self.N, self.W, self.fold, self.standing = P, N, W, fold, standing
        self.left = 0 if P[-1, P.shape[1] // 5, 1] > 0 else 1   # which end is the man's left

    def place(self, side, X, Q):
        """points X cm from the front edge and Q cm below the upper edge (rows, columns) -> P, N, W"""
        P, N = self.P, self.N
        flip = (side > 0) == (self.left == 1)
        if flip:
            P, N = P[:, ::-1], N[:, ::-1]
        a = (0, self.fold) if self.standing else (self.fold, len(P) - 1)
        k = 6
        col = P[a[0]:a[1] + 1, k]
        q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(col, axis=0), axis=1))]) / CM
        X, Q = np.broadcast_arrays(np.asarray(X, float), np.asarray(Q, float))
        r = np.interp(q[-1] - Q if self.standing else Q, q, np.arange(a[0], a[1] + 1))
        i = np.clip(np.floor(r).astype(int), 0, len(P) - 2)
        f = (r - i)[..., None]
        s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1) / CM
        get = lambda A, row, x: np.stack([np.interp(x, s[row], A[row, :, j]) for j in range(A.shape[2])], -1)
        W = np.stack([w.reshape(self.P.shape[:2])[:, ::-1] if flip else w.reshape(self.P.shape[:2]) for w in self.W.values()], -1)
        o1 = [np.zeros(X.shape + (A.shape[2],)) for A in (P, N, W)]
        for ix in np.ndindex(X.shape):
            for A, out in zip((P, N, W), o1):
                out[ix] = get(A, i[ix], X[ix]) * (1 - f[ix]) + get(A, i[ix] + 1, X[ix]) * f[ix]
        return o1[0], unit(o1[1]), {b: o1[2][..., j] for j, b in enumerate(self.W)}


def droop(o, q, D, ln, n, clear):
    """strands of n steps and length ln (units) that hang from the points q over everything worn; D: their direction -> rows"""
    rows, d = [q], D
    ds = (np.asarray(ln, float) / n * np.ones(len(q)))[:, None]
    for k in range(n):
        p = q + unit(d * .45 + D * .55) * ds
        for _ in range(3):
            _, nn, h = o.env.near(p)
            p = q + unit(p + nn * np.maximum(clear - h, 0)[:, None] - q) * ds
        e = p.copy()
        p[1:-1] = p[1:-1] * .5 + (e[2:] + e[:-2]) * .25
        d = unit(p - q)
        rows.append(p)
        q = p
    return rows


def collar(o, c, kind="fall", stand=3.8, fall=5.4, point=1.3, spread=.7, gap=.25, lean=.12, mt=None, thick=None, roll=.38, slope=0.0, sew="blr", second=0.0, hook=False, reach=0.0, away=.9, edge="neck", low=0.0, label=None, piping=None, back=0.0, clear=0.0):
    """collar on the neck edge. kind fall: stand and fall; stand: standing collar (stand cm high). point: extra length of the front corners; away: cm the corners stand sideways from the front; spread: how far the fall stands out; gap: cm open at the front;
    slope: cm a standing collar is lower at the front; open collars: reach = cm it runs down the open fronts; back: extra cm of fall behind (sailor, fur). Keeps c.collar for tabs"""
    m = fab(mt) if mt else c.part.mats[0]
    P, N, closed = c.edge(edge)
    if closed:
        k = P[:, 0].argmax()
        P = np.roll(P, -k, 0)
        P = np.concatenate([P, P[:1]])
    elif reach:
        for end in (0, -1):
            sd = 1 if P[end, 1] > 0 else -1
            E = [e[0] for e in c.edges("front", sd) if e[0][:, 0].max() > .3]
            if E:
                q = E[0][np.argsort(-E[0][:, 2])]
                q = q[np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]) < reach * CM]
                P = np.concatenate([P, q] if end else [q[::-1], P])
    n = max(30, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .085))
    P = path(P, n)
    for _ in range(8):
        P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = np.linspace(gap * CM, s[-1] - gap * CM, len(P))
    P = np.stack([np.interp(at, s, P[:, k]) for k in range(3)], 1)
    s = at - at[0]
    e = np.minimum(s, s[-1] - s) / (s[-1] / 2)                  # 0 at the front ends .. 1 behind
    P[:, 2] -= low * CM * np.clip(1 - e / .5, 0, 1) ** 1.5
    O = np.concatenate([P[:, :2] - [.18, 0], np.zeros((len(P), 1))], 1)
    O = unit(O)
    flat_ = step(e, .5, .12) if not closed else 0 * e           # an open collar lies down at its ends
    side = np.where(P[:, 1:2] > 0, 1.0, -1.0) * (0, 1, 0)
    O = unit(O + side * flat_[:, None] * 1.1)
    up = unit(np.array([.10, 0, 1.0]))[None] - O * lean
    h = (stand * CM - (slope * CM * np.clip(1 - e / .45, 0, 1) ** 1.3 if slope else 0)) * (1 - .82 * flat_)
    t = c.thick if thick is None else thick * CM
    rows = [P + up * (h * x)[:, None] - O * .01 for x in np.linspace(-.12, 1, 6)]
    if kind == "fall":
        rl = roll * CM * (1 - .45 * flat_)[:, None]
        for a in (30, 75, 120):
            a = math.radians(a)
            rows.append(rows[5] + up * math.sin(a) * rl + O * (1 - math.cos(a)) * rl)
        tip = np.clip(1 - e / .24, 0, 1) ** 1.6
        ln = fall * CM + back * CM * step(e, .35, .8) + point * CM * tip
        D = unit(np.array([0, 0, -1.0]) + O * (.10 + .16 * spread + .5 * flat_)[:, None] + side * (away / fall * tip * (1 - .5 * flat_))[:, None])
        rows += droop(o, rows[-1], D, ln, 8, .02 + t * 1.05 + clear * CM)[1:]
    V = np.stack(rows)
    if kind == "fall":
        V[9:] = np.concatenate([soft(V[8:], 1)[1:-1], V[-1:]])
    g = grid(V, mat=m)
    nn = g.normals().reshape(len(rows), -1, 3)
    if (nn[3] * O).sum() < 0:
        g, nn = g.flip(), -nn
    g.at["sew"] = sewing(V[9:] if kind == "fall" else V, sew, second) if kind != "fall" else np.concatenate([np.zeros((9 * len(P), 3)) + (9, 1, 0), sewing(V[9:], sew, second)])
    W = o.weights(Part(np.tile(P, (len(rows), 1)), lv=g.lv, fs=g.fs), smooth=2).w
    x = np.concatenate([np.repeat(np.linspace(0, 1, 6), len(P)), np.ones(len(g.v) - 6 * len(P))]) * .35 * np.tile(1 - .8 * flat_, len(rows))
    W = {b: w * (1 - x) for b, w in W.items()}
    W["Neck"] = W.get("Neck", 0) + x
    g.w = W
    p = thicken(g, t, 0)
    o.layer(p, label or c.label + "_collar", None, False, grow=False)
    nn = unit(nn)
    c.collar = Collar(V + nn * t, nn, W, 9 if kind == "fall" else 5, kind != "fall")
    if piping:
        k = len(rows) - 1
        L = np.concatenate([V[9 if kind == "fall" else 0:, 0], V[k, 1:-1], V[9 if kind == "fall" else 0:, -1][::-1]])
        q = tube(path(L, len(L) * 2), .14 * CM, 6, fab(piping))
        q.w = o.weights(q).w
        o.layer(q, c.label + "_collar", None, False, grow=False)
    if hook:
        a, b = (V[2, 0], V[2, -1])
        q = tube([a, (a + b) / 2 + (.02, 0, 0), b], .08 * CM, 6, "blued")
        q.w = {"Neck": np.full(len(q.v), .4), "Ribcage": np.full(len(q.v), .6)}
        o.layer(q, c.label + "_collar", None, False, grow=False)
    return c.collar


def tab(o, c, w=4.0, h=3.0, mt="serge #7a1f22", x=.7, q=.7, shape="rect", side=0, edge=None, thick=.12, art=None, pins=()):
    """collar patches on both sides (side 0) or one. x, q: cm from the front edge and from the upper edge; shape: rect, slant (parallelogram), point (inner end), swallow; edge: piping colour; art: picture from badge();
    pins: [(cm from the front, cm from the top, part in cm)] stars, bars, discs"""
    K = c.collar
    for sd in ((1, -1) if not side else (side,)):
        def grid_(g):
            X, Q = np.meshgrid(np.linspace(-g, w + g, max(4, int(w / .8))), np.linspace(-g, h + g, max(3, int(h / .8))))
            f = (X + g) / (w + 2 * g)
            if shape == "slant":
                X = X + (Q - h / 2) * .35
            elif shape in ("point", "swallow"):
                k = np.abs(Q - h / 2) / (h / 2)
                X = X + f * (1 - k if shape == "point" else k) * h * .3 - f * h * (.15 if shape == "point" else 0)
            return X + x, Q + q
        if edge:
            P, N, W = K.place(sd, *grid_(.18))
            sheet(o, P, N, W, fab(edge), .02, thick * .7, sew="", label=c.label + "_tabs")
        P, N, W = K.place(sd, *grid_(0))
        if sd != 1:                                             # pictures read from left to right on both sides
            P, N, W = P[:, ::-1], N[:, ::-1], {b: a[:, ::-1] for b, a in W.items()}
        sheet(o, P, N, W, fab(mt) if not art else badge(art), .04 + (.04 if edge else 0), thick, sew="", uv01=bool(art), label=c.label + "_tabs")
        for a, b, p in pins:
            P, N, W = K.place(sd, [x + a], [q + b])
            fasten(o, P, N, W, lift=thick + .1, part=p if not callable(p) else p(), label="buttons")


def tag(o, c, spot, part, d, x=0.0):
    """small metal things (in cm on z = 0) on a shoulder strap: numbers, titles, stars; d cm from the sleeve"""
    P, N = c.at(spot(d, x), c.thick)
    return fasten(o, P, N, o._from(c, P), part=part, lift=spot.top + .05, up=(0, spot.side, 0))


def title(txt, h=1.3, mt="brass wear=.4 dirt=.3", thick=.16, stroke=.2, curve=0.0):
    """metal letters in cm for shoulder straps and collars"""
    from .textile_canvas import word
    out = []
    for l in word(txt, h, stroke):
        l = np.asarray(l, float).reshape(-1, 2)
        if curve:
            l = np.stack([l[:, 0], l[:, 1] - l[:, 0] ** 2 * curve], 1)
        out.append(plate(l, thick, mt, plane="xy").move(0, 0, thick / 2))
    return join(out)


def star(r=.8, n=5, mt="brass", thick=.14, inner=.42):
    a = np.arange(2 * n) * np.pi / n
    return plate(np.stack([np.sin(a), np.cos(a)], 1) * np.where(np.arange(2 * n) % 2, inner, 1)[:, None] * r, thick, mt, plane="xy").move(0, 0, thick / 2)


def chevrons(o, c, n=2, side=0, t=.30, mt="linen #cfc4a0", ground=None, up=False, w=11.0, v=4.5, band=1.0, gap=.35, angle=90):
    """n chevrons on the sleeves (side 0 both). t: share of the arm of their point; up: point upwards; w width, v height of one, band its width; ground: cloth below"""
    S, E, H = o.arm_axis()
    L = (np.linalg.norm(E - S) + np.linalg.norm(H - E)) / CM
    R = 6.6
    for sd in ((1, -1) if not side else (side,)):
        x = np.linspace(-w / 2, w / 2, 13)
        for i in range(n):
            y = (np.abs(x) / (w / 2)) * v * (1 if up else -1) + i * (band + gap)
            B = o.on_arm(c, t + y / L, angle + np.degrees(x / R), sd)
            if ground:
                strip(o, c, B, [(-band / 2 - gap, -.05), (-band / 2 - gap + .05, .08), (band / 2 + gap - .05, .08), (band / 2 + gap, -.05)], ground, label=c.label + "_badges")
            strip(o, c, B, [(-band / 2, -.05), (-band / 2 + .08, .16), (0, .19), (band / 2 - .08, .16), (band / 2, -.05)], mt, label=c.label + "_badges")


def sleeve(o, c, t0, t1, a0=-180, a1=180, side=1, n=(None, None)):
    """grid of places on a sleeve from share t0 to t1 and angle a0 to a1"""
    r, k = n[0] or max(4, int(abs(t1 - t0) * 62)), n[1] or max(6, int(abs(a1 - a0) / 9))
    T, A = np.meshgrid(np.linspace(t0, t1, r), np.linspace(a0, a1, k), indexing="ij")
    return o.on_arm(c, T, A, side)


def armband(o, c, mt="linen #d8d0bc", art=None, t=.24, h=9.0, side=1, tight=2, loose=.25):
    """band round the upper arm; art: name of a drawn band (badge()) or None"""
    L = 60.0
    n = 46
    for sd in ((1, -1) if not side else (side,)):
        T, A = np.meshgrid(np.linspace(t - h / L / 2, t + h / L / 2, 8), np.linspace(-90, 270, n, endpoint=False), indexing="ij")
        B = o.on_arm(c, T, A, sd)
        P, N = c.at(B.reshape(-1, 3), 0)
        P, N = P.reshape(B.shape), unit(N.reshape(B.shape))
        C = P.mean(1, keepdims=True)
        R = np.linalg.norm(P - C, axis=2)
        for _ in range(tight * 6):                              # pulled tight over the folds
            R = np.maximum(R, (np.roll(R, 1, 1) + np.roll(R, -1, 1)) / 2)
        R = R.max(0, keepdims=True) * .5 + R * .5
        D = unit(P - C)
        if sd < 0:
            pass
        W = o._from(c, P.reshape(-1, 3))
        q = C + D * R[..., None]
        if sd < 0:
            q, D, W = q[:, ::-1], D[:, ::-1], {b: w.reshape(q.shape[:2])[:, ::-1].ravel() for b, w in W.items()}
        sheet(o, q, D, W, badge(art) if art else fab(mt), c.thick / CM + loose, .16, sew="tb" if not art else "", uv01=bool(art), wrap=True, back=0, label=c.label + "_badges")


def emblem(o, c, art, t=.14, side=1, w=6.0, h=6.0, angle=90, at=None, thick=.14, shape="square"):
    """a cloth badge: on the upper sleeve (side 0 both) or at any place on() knows"""
    for sd in ((1, -1) if not side else (side,)):
        X, D = plan(w, h, dict(square=.3, round=min(w, h) * .499)[shape], top=dict(square=.3, round=min(w, h) * .499)[shape], step_=.7)
        s = on(o, c, *(at or ("arm", t, angle, sd)))
        B = flat(c, s, X, D - h / 2)
        P, N = c.at(B.reshape(-1, 3), 0)
        p = piece(o, c, B, None, .02, 3, sew="", thick=thick, label=c.label + "_badges", uv01=True)
        r, k = X.shape
        p.mats = [badge(art)]
        uv = np.stack([X / w + .5, 1 - D / h], -1).reshape(-1, 2)
        full = np.concatenate([uv, np.zeros((len(p.v) - len(uv), 2)) + .5])
        near = p.v[len(uv):]
        if len(near):
            from mathutils.kdtree import KDTree
            kd = KDTree(len(uv))
            for i, q in enumerate(p.v[:len(uv)]):
                kd.insert(q, i)
            kd.balance()
            full[len(uv):] = uv[[kd.find(q)[1] for q in near]]
        p.uv = full[p.lv]


# ================================================================ the cloth itself: folds, belt line, torn edges
def press(o, c, z="waist", width=5.0, gather=.8, blouse=1.0, seed=0, room=.35):
    """the cloth is held by a belt: tight at height z, gathered into small folds above and below, slightly bloused above"""
    p, zb, half = c.part, Z(z), width / 2 * CM
    B, V = p.at["base"], p.v
    u = o.env.part.v
    under = u[(np.abs(u[:, 2] - zb) < .16) & ~o.is_arm(u)]
    m = float(c.axes["mid"](np.array([zb]))[0])
    a = np.degrees(np.arctan2(under[:, 1], under[:, 0] - m))
    r = np.hypot(under[:, 1], under[:, 0] - m)
    g = np.arange(-180, 180, 5.0)
    R = np.array([np.percentile(r[np.abs((a - x + 180) % 360 - 180) < 6], 96) if (np.abs((a - x + 180) % 360 - 180) < 6).any() else np.nan for x in g])
    R = np.where(np.isfinite(R), R, np.nanmean(R))
    H = hull2(np.stack([np.cos(np.radians(g)), np.sin(np.radians(g))], 1) * R[:, None])
    H = np.hypot(H[:, 0], H[:, 1])
    for _ in range(3):
        H = H * .5 + (np.roll(H, 1) + np.roll(H, -1)) * .25
    q = V[:, :2] - [m, 0]
    r, a = np.hypot(q[:, 0], q[:, 1]), np.degrees(np.arctan2(q[:, 1], q[:, 0]))
    T = np.interp(a, np.append(g, 180), np.append(H, H[0])) + (room * CM + c.thick * .3)
    dz = V[:, 2] - zb
    off = np.maximum(np.abs(dz) - half, 0)
    on_ = 1 - o.b.arm(B)
    w = np.where(dz > 0, 1 - step(off, 0, 5.5 * CM), 1 - step(off, 0, 5 * CM)) * step(on_, .5, .9)
    ex = np.clip((r - T) / CM, 0, 3)
    r1 = r * (1 - w) + np.minimum(T, r + .02) * w
    k = ridge(noise(np.stack([a / 9.5 + noise(np.stack([dz * 1.3, a / 40], 1), seed) * .5, dz * .35 + 3], 1), seed + 1), 1.2)
    far = off / CM
    amp = gather * (.35 + .65 * np.clip(ex / 1.4, 0, 1)) * step(far, 0, 1.6) * (1 - step(far, 3.5, 10.0)) * step(on_, .5, .9)
    puff = blouse * np.where(dz > 0, np.exp(-((far - 3.0) / 2.4) ** 2), .35 * np.exp(-((far - 2.5) / 2.0) ** 2)) * np.clip(.3 + ex / 1.5, 0, 1) * (off > 0) * step(far, 0, 1.2)
    r1 = r1 + ((k - .25) * amp + puff) * CM
    d = q / np.maximum(r, 1e-6)[:, None]
    p.v = np.column_stack([d * r1[:, None] + [m, 0], V[:, 2] - np.where(dz > 0, puff * .35 * CM, 0)])
    p.at["crease"] = np.maximum(p.at.get("crease", 0), np.exp(-(far / 5) ** 2) * step(on_, .5, .9) * (.4 + .6 * np.clip(ex, 0, 1)))


def folds(o, c, arms=1.0, trunk=1.0, legs=1.0, end=None, seed=0):
    """natural creases where cloth is squeezed or pulled: elbows, wrists, armpits, crotch, knees, above boots"""
    p = c.part
    B, N = p.at["base"], p.normals()
    d, cr = np.zeros(len(B)), np.zeros(len(B))
    bell = lambda x, w: np.exp(-(x / w) ** 2)
    if c.axes.get("arm") is not None and arms:
        t, a, r = o.limb_place(B, "arm")
        w = step(o.b.arm(B), .35, .8) * step(t, .02, .14)
        e = end or np.percentile(t[w > .5], 99.5) if (w > .5).any() else 1
        L, A = t * 60 + np.where(B[:, 1] < 0, 31, 0), np.radians(a) * 6.0
        q = lambda x, y, s: ridge(noise(np.stack([x, y], 1), seed + s))
        inner = .30 + .70 * np.clip(np.cos(np.radians(a + 25)), 0, 1)
        el, wr, up = bell(t - .50, .105) * inner, step(t, e - .26, e - .08) * (1 - step(t, e - .035, e - .005)), bell(t - .13, .11) * (.3 + .7 * np.clip(np.cos(np.radians(a + 100)), 0, 1))
        d += w * arms * (.95 * el * (q(L / 3.0 + A / 14, A / 9, 1) - .22) + .62 * wr * (q(L / 2.8 + A / 9, A / 8, 2) - .22) + .60 * up * (q((L + A * .8) / 4.2, (L - A) / 13, 3) - .2)
                         + .30 * (q((L - A * .9) / 5.5, (L + A) / 17, 4) - .25) * (1 - el))
        cr = np.maximum(cr, w * np.clip(el + .7 * wr + .5 * up, 0, 1))
    if trunk and c.axes.get("leg") is None:
        s = 1 - step(o.b.arm(B), .2, .6)
        y, z = np.abs(B[:, 1]) - 1.18, B[:, 2] - 9.15
        rho, phi = np.hypot(y, z) / CM, np.arctan2(z, -y)
        sd = np.where(B[:, 1] > 0, 5, 0) + np.where(B[:, 0] > c.axes["mid"](B[:, 2]), 11, 0)
        w = s * step(rho, 1.0, 4.0) * np.exp(-np.maximum(rho - 5, 0) / 7.0)
        d += trunk * w * .75 * (ridge(noise(np.stack([phi * 2.6 + rho * .03, rho / 11, sd + 0.0], 1), seed + 6)) - .22)
        d += trunk * s * .28 * noise(B / (7 * CM), seed + 7)
        cr = np.maximum(cr, w * .8)
    if legs and c.axes.get("leg") is not None:
        t, a, r = o.limb_place(B, "leg")
        low = step(B[:, 2], 6.7, 6.0)
        e = end or np.percentile(t[low > .5], 99)
        L, A = t * 80 + np.where(B[:, 1] < 0, 37, 0), np.radians(a) * 8.0
        q = lambda x, y, s: ridge(noise(np.stack([x, y], 1), seed + s))
        kn = bell(t - .50, .085) * (.35 + .65 * np.clip(np.cos(np.radians(a - 180)), 0, 1)) * step(e, .5, .62)
        en = step(t, e - .16, e - .05) * (1 - step(t, e - .02, e))
        cx, cz = B[:, 0] - .25, B[:, 2] - 6.05
        rho = np.sqrt((np.abs(B[:, 1]) - .12) ** 2 + cz ** 2) / CM
        cw = np.exp(-(rho / 11) ** 2) * step(rho, .5, 3) * np.where(B[:, 0] > 0, 1, .7)
        ph = np.arctan2(cz, np.abs(B[:, 1]) - .12)
        d += legs * (.95 * low * kn * (q(L / 3.2 + A / 16, A / 10, 1) - .22) + .85 * low * en * (q(L / 3.4 + A / 14, A / 9, 2) - .22) + .70 * cw * (ridge(noise(np.stack([ph * 2.4, rho / 14, np.where(B[:, 1] > 0, 4.0, 0)], 1), seed + 8)) - .22)
                     + .26 * low * (q((L * .6 - A) / 7, (L + A) / 20, 4) - .25))
        cr = np.maximum(cr, np.clip(low * (kn + .8 * en) + .6 * cw, 0, 1))
    nb = neighbours(p)
    d = spread(nb, d, 1)
    p.v = p.v + N * (d * CM)[:, None]
    p.at["crease"] = np.maximum(p.at.get("crease", 0), cr)


def torn(o, c, edge="hem", depth=3.0, holes=0, size=2.2, seed=0):
    """frays an edge (hem, cuff, ends) and tears holes"""
    B = c.part.at["base"]
    f = c.cuts[edge]
    n = np.maximum(noise(B / (4.5 * CM), seed), 0) * depth + np.maximum(noise(B / (1.4 * CM), seed + 1), -.2) * depth * .35
    g = lambda P, f=f: f(P) + (np.maximum(noise(P / (4.5 * CM), seed), 0) * depth + np.maximum(noise(P / (1.4 * CM), seed + 1), -.2) * depth * .35) * CM
    c.part = clip(c.part, g(B))
    c.cuts[edge] = g
    rng = np.random.default_rng(seed)
    for i in range(holes):
        B = c.part.at["base"]
        q = B[rng.integers(len(B))]
        s = size * rng.uniform(.5, 1.2) * CM
        c.part = clip(c.part, s * (1 + .5 * noise(B / (1.2 * CM), seed + i)) - np.linalg.norm(B - q, axis=1))
    c._t = c.kd = c.bn = c._rims = None


def quilt(c, width=4.6, depth=.8):
    """runs of padding sewn between two cloths: channels down the trunk and along the sleeves or legs (use the cloth option quilt=, set by top() and legs())"""
    p = c.part
    u = np.zeros(len(p.v))
    u[p.lv] = p.uv[:, 0]
    q = u / (width * CM)
    x = 2 * (q - np.floor(q)) - 1
    p.v = p.v + p.normals() * ((np.sqrt(np.maximum(1 - x * x, 0)) - .45) * depth * CM)[:, None]


def fleece(o, P, N, W, n=1500, length=1.5, color="#d9cdb2", r=.26, seed=0, label="fleece", curl=1.0):
    """tufts of sheepskin or fur growing on a grid of places (e.g. c.collar.P, .N, .W)"""
    rng = np.random.default_rng(seed)
    k0, k1 = P.shape[:2]
    a = np.linalg.norm(np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1]), axis=2).ravel()
    f = rng.choice(len(a), n, p=a / a.sum())
    i, j = np.divmod(f, k1 - 1)
    s, t = rng.random((2, n, 1))
    mix = lambda A: (A[i, j] * (1 - s) + A[i + 1, j] * s) * (1 - t) + (A[i, j + 1] * (1 - s) + A[i + 1, j + 1] * s) * t
    B, D = mix(P), unit(mix(N))
    w = {b: mix(x.reshape(k0, k1, 1))[:, 0] for b, x in W.items()}
    R = unit(rng.normal(size=(n, 3)))
    side = unit(np.cross(D, R))
    up2 = np.cross(D, side)
    L = (length * rng.uniform(.6, 1.2, n) * CM)[:, None]
    lean = side * rng.uniform(.3, 1.0, (n, 1)) * curl
    C = [B - D * .05 * L, B + (D * .55 + lean * .25) * L, B + (D * .80 + lean * .75) * L, B + (D * .62 + lean * 1.15) * L]
    rad = [r, r * 1.05, r * .75, .02]
    V = np.stack([C[g] + (side * math.cos(q) + up2 * math.sin(q)) * rad[g] * CM for g in range(4) for q in (0, 2.09, 4.19)], 1)
    F = np.array([(g * 3 + q, g * 3 + (q + 1) % 3, g * 3 + 3 + (q + 1) % 3, g * 3 + 3 + q) for g in range(3) for q in range(3)])
    F = (F[None] + (np.arange(n) * 12)[:, None, None]).reshape(-1, 4)
    p = Part(V.reshape(-1, 3), F, mat="pelt %s dirt=.35 wear=.1" % color if color[0] == "#" else color)
    p.mats = [fab(p.mats[0])]
    if volume(p) < 0:
        p = p.flip()
    p.w = {b: np.repeat(x, 12) for b, x in w.items() if x.max() > .01}
    p.at["tint"] = np.repeat(np.repeat(rng.uniform(-.25, .12, (n, 1)), 3, 1), 12, 0) - np.tile(np.repeat([.35, .1, 0, 0], 3), n)[:, None]
    o.layer(p, label, None, False, grow=False)
    return p


def furry(o, c, edge, r=1.3, n=26, color="#d9cdb2", length=1.3, side=None, seed=0):
    """a roll of fleece along a cut edge (front, hem, cuff, vent0); n tufts per 10 cm"""
    for P, N, closed in c.edges(edge, side, n=.14):
        P = P + N * (c.thick * .5)
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
        S = unit(np.cross(N, T))
        a = np.linspace(-1.9, 1.9, 6)
        G = np.stack([P + (N * math.cos(x) - S * math.sin(x)) * r * CM * .8 for x in a], 1)
        D = np.stack([N * math.cos(x) - S * math.sin(x) for x in a], 1)
        if closed:
            G, D = np.concatenate([G, G[:1]]), np.concatenate([D, D[:1]])
        W = {b: x.reshape(-1) for b, x in o._from(c, G.reshape(-1, 3)).items()}
        g = grid(G, mat=fab("pelt " + color))
        g = g if (g.normals() * D.reshape(-1, 3)).sum() > 0 else g.flip()
        g.w = W
        o.layer(g, "fleece", None, False, grow=False)
        cm_ = np.linalg.norm(np.diff(G[:, 2], axis=0), axis=1).sum() / CM
        fleece(o, G, D, W, int(cm_ / 10 * n * 4), length, color, seed=seed)


# ================================================================ badges and armbands drawn here
BADGES = {}


def drawing(w, h, ground="#6f6546", px=26):
    """decorator: BADGES[name] = fn(canvas) on a sheet of w x h cm"""
    def put(fn):
        BADGES[fn.__name__.strip("_")] = (w, h, ground, px, fn)
        return fn
    return put


def badge(name):
    """material of a drawn badge; the picture is made at its first use in art/wm_<name>.png"""
    if " " in name or name.endswith(".png"):
        return name if " " in name else "picture file=%s rough=.9 dirt=.3 bumpy=.4" % name
    if name not in BADGES:
        raise KeyError("no badge '%s'; known: %s" % (name, " ".join(sorted(BADGES))))
    f = os.path.join(ART, "wm_%s.png" % name)
    if not os.path.exists(f):
        from . import textile_canvas as tc
        w, h, g, px, fn = BADGES[name]
        c = tc.Canvas(w, h, px, g, tile=False)
        fn(c, tc)
        x = c.image()
        rng = np.random.default_rng(3)
        x = x * (1 + .06 * np.sin(np.arange(x.shape[1]) * 2.2)[None, :, None] + rng.normal(0, .03, x.shape[:2] + (1,)))
        tc.save_png(f, np.clip(x, 0, 1))
    return "picture file=wm_%s.png rough=.9 dirt=.3 bumpy=.4" % name


@drawing(6.4, 6.4, "#6b6140")
def us45(c, t):
    c.fill(t.diamond((3.2, 3.2), 6.2), "#9e2a20")
    y = "#d8a62c"
    c.fill([t.ccw(np.array([(3.2, 1.0), (4.0, 1.7), (3.7, 2.4), (3.75, 3.3), (4.5, 3.3), (4.5, 2.7), (5.0, 2.7), (5.0, 3.9), (3.75, 4.0), (3.6, 4.6), (3.2, 4.6), (2.8, 4.6), (2.65, 4.0), (1.4, 3.9), (1.4, 2.7), (1.9, 2.7), (1.9, 3.3), (2.65, 3.3), (2.7, 2.4), (2.4, 1.7)]))], y)
    c.fill(t.circle((3.2, 4.75), .42), y)
    c.fill(t.ccw(np.array([(3.5, 5.0), (4.1, 4.75), (3.5, 4.6)])), y)


@drawing(6.0, 7.4, "#6b6140")
def us36(c, t):
    c.fill(t.ccw(np.array([(3, .3), (5.6, 3.6), (5.2, 6.6), (3, 7.1), (.8, 6.6), (.4, 3.6)])), "#6f8fb0")
    c.fill(t.rect(1.6, 4.7, 4.4, 5.6), "#6a5a34"), c.fill(t.rect(2.55, 1.9, 3.45, 5.6), "#6a5a34")


@drawing(6.0, 6.0, "#8a7d52")
def us4(c, t):
    for a in range(4):
        q = [t.turn2(np.array([(0, .3), (.7, .9), (1.3, .8), (1.1, 1.5), (1.5, 2.1), (.7, 2.1), (0, 2.8), (-.7, 2.1), (-1.5, 2.1), (-1.1, 1.5), (-1.3, .8), (-.7, .9)]), a * 90) + (3, 3)]
        c.fill([t.ccw(x) for x in q], "#3d6b34")


@drawing(6.4, 6.4, "#6b6140")
def us34(c, t):
    c.fill(t.ccw(np.array([(1.6, 6.2), (2.0, 5.0), (.6, 3.4), (.9, 1.2), (2.4, .2), (4.0, .2), (5.5, 1.2), (5.8, 3.4), (4.4, 5.0), (4.8, 6.2)])), "#17161a")
    c.fill(t.ccw(np.array([(3.2, .9), (3.8, 1.5), (4.0, 2.7), (4.7, 3.2), (4.5, 3.6), (3.9, 3.5), (4.7, 4.6), (4.3, 4.7), (3.5, 4.0), (2.9, 4.0), (2.1, 4.7), (1.7, 4.6), (2.5, 3.5), (1.9, 3.6), (1.7, 3.2), (2.4, 2.7), (2.6, 1.5)])), "#a32a20")


@drawing(6.6, 6.6, "#2b3f6e")
def alaska(c, t):
    c.fill(t.ring((3.3, 3.3), 3.15, 2.9), "#d8a62c")
    c.fill(t.word("ALASKA", .85, .2, at=(3.3, 1.35)), "#e6dfc8")
    c.fill(t.word("T G", .85, .2, at=(3.3, 5.2)), "#e6dfc8")
    for x, y, r in ((1.3, 3.0, .24), (1.9, 3.3, .24), (2.4, 3.1, .24), (3.0, 3.0, .24), (3.2, 2.4, .24), (4.0, 2.3, .24), (4.1, 3.0, .24), (5.2, 4.1, .42)):
        c.fill(t.star(5, r, c=(x, y)), "#d8a62c")


@drawing(5.4, 7.0, "#6a6b47")
def cobra(c, t):
    c.fill(t.ccw(np.array([(.2, 6.8), (5.2, 6.8), (5.2, 3.0), (2.7, .2), (.2, 3.0)])), "#a32a20")
    c.fill(t.ccw(np.array([(.5, 6.5), (4.9, 6.5), (4.9, 3.1), (2.7, .65), (.5, 3.1)])), "#c9a53a")
    c.fill(t.ccw(np.array([(1.2, 5.2), (1.7, 6.0), (2.6, 6.1), (3.2, 5.5), (3.0, 4.7), (3.7, 3.8), (3.5, 2.9), (2.6, 2.4), (1.7, 2.8), (2.4, 3.1), (2.9, 3.3), (2.8, 3.8), (2.0, 4.6)])), "#4d6b2e")
    c.line([(3.1, 5.3), (4.0, 5.5)], .22, "#e6dfc8"), c.dots([(2.3, 5.55)], .14, "#1a1a18"), c.dots([(4.2, 5.8), (4.4, 6.15)], .17, "#e6dfc8")


def title_(txt, w=9.0, h=2.2, ground="#7a1f22", ink="#e0d8c0", rim=None):
    """a cloth shoulder title; gives its name as a badge"""
    k = "t_" + "".join(x for x in txt.lower() if x.isalnum()) + ground.lstrip("#")

    def fn(c, t):
        if rim:
            c.fill(t.rect(0, 0, w, h), rim), c.fill(t.rect(.15, .15, w - .15, h - .15), ground)
        s = min(h * .56, w / max(len(txt), 1) / .72)
        c.fill(t.word(txt, s, .2, at=(w / 2, h / 2)), ink)
    BADGES[k] = (w, h, ground, 26, fn)
    return k


def band_(txt="HOME GUARD", ground="#8a7b52", ink="#1c1a16", h=9.0, stripes=(), size=None, rim=None):
    """an armband with letters on its outer side (and behind); gives its name for armband(art=...). stripes: [(from, to, colour)] shares of the height, from below"""
    k = "a_" + "".join(x for x in txt.lower() if x.isalnum()) + ground.lstrip("#") + "%d" % (len(stripes) + 10 * bool(rim))

    def fn(c, t):
        for a, b, col in stripes:
            c.fill(t.rect(0, a * h, 40, b * h), col)
        if rim:
            c.fill(t.rect(0, 0, 40, .5), rim), c.fill(t.rect(0, h - .5, 40, h), rim)
        if txt:
            L = txt.split("|")
            for x in (20,):
                for i, l in enumerate(L):
                    s = size or min(h * .5 / len(L), 17 / max(len(l), 1) / .72)
                    c.fill(t.word(l, s, .2, at=(x, h / 2 + ((len(L) - 1) / 2 - i) * s * 1.4)), ink)
    BADGES[k] = (40, h, ground, 16, fn)
    return k


@drawing(40, 9, "#8f2320", 16)
def _redcross_(c, t):
    c.fill(t.rect(0, 0, 40, 9), "#e4ddcb")
    c.fill(t.rect(18.7, 1.5, 21.3, 7.5), "#a3231d"), c.fill(t.rect(17, 3.2, 23, 5.8), "#a3231d")


@drawing(40, 9, "#e4ddcb", 16)
def ffi(c, t):
    c.fill(t.rect(0, 0, 16.5, 9), "#2b3f7a"), c.fill(t.rect(23.5, 0, 40, 9), "#a3231d")
    c.fill(t.rect(19.6, 1.0, 20.4, 8.0), "#1c1a18"), c.fill(t.rect(18.2, 5.9, 21.8, 6.6), "#1c1a18"), c.fill(t.rect(17.6, 4.2, 22.4, 4.9), "#1c1a18")
    c.fill(t.word("FFI", 1.6, .2, at=(12, 4.5)), "#e4ddcb"), c.fill(t.word("FFI", 1.6, .2, at=(28, 4.5)), "#e4ddcb")


@drawing(40, 9, "#a3231d", 16)
def cnt(c, t):
    c.fill(t.ccw(np.array([(0, 0), (40, 0), (22, 9), (0, 9)])), "#17161a"), c.fill(t.word("CNT", 3.4, .2, at=(20, 4.5)), "#e4ddcb")


@drawing(8.6, 5.2, "#e2dcc8", 30)
def chinatag(c, t):
    b = "#27407c"
    for a in ((0, 0, 8.6, .35), (0, 4.85, 8.6, 5.2), (0, 0, .35, 5.2), (8.25, 0, 8.6, 5.2), (0, 3.6, 8.6, 3.75), (2.2, 0, 2.35, 3.6)):
        c.fill(t.rect(*a), b)
    for i, ch in enumerate("國民兵" if False else "團民兵"):
        c.fill(t.brush(ch, 1.0, (2.2 + i * 2.1, 4.3)), "#1c1a18")
    for i, ch in enumerate("勇令平"):
        c.fill(t.brush(ch, 1.2, (3.6 + i * 1.7, 2.4)), "#1c1a18"), c.fill(t.brush("大", .8, (3.6 + i * 1.7, .95)), "#1c1a18")


# ================================================================ garments from descriptions
LOOK = ("wear", "dirt", "mud", "sweat", "dust", "fade", "seed", "heather", "stitch", "crease", "mudc", "dustc", "check", "cs", "rough", "fleck")
SEAM["hem"] = ([(-.7, -.08), (-.45, .035), (.45, .035), (.7, -.08)], (.7,))
SEAM["tape"] = ([(-.8, -.05), (-.7, .10), (.7, .10), (.8, -.05)], (.32, 1.28))


def merge(a, b):
    """b over a; dicts are merged, everything else is replaced"""
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def spec(table, name, over=None):
    if name not in table:
        raise KeyError("no '%s'; known: %s" % (name, ", ".join(table)))
    s = copy.deepcopy(table[name])
    if "like" in s:
        s = merge(spec(table, s.pop("like")), s)
    return merge(s, copy.deepcopy(over or {}))


def hoop(o, c, t0, t1, side=1, mt=None, h=(.1, .1), thick=.25, bulge=0.0, sew="tb", second=0.0, a0=None, gap=0.0, label=None, even_=.985, trunk=False, back=0):
    """a ring of cloth round a sleeve (shares t0 .. t1, t1 = the open end), a trouser leg (side 2, -2) or the trunk (trunk=True: heights t0, t1): cuffs, waistbands, rolled sleeves, turn-ups. h: cm off the cloth at t0 and t1;
    bulge: cm more in the middle; a0, gap: degrees where it is open"""
    k = 64 if trunk else 40
    r = max(4, int(abs(t1 - t0) * (15 if trunk else 62)))
    a = np.linspace(-180, 180, k, endpoint=False) if a0 is None else np.linspace(a0 + gap / 2, a0 + 360 - gap / 2, k)
    T, A = np.meshgrid(np.linspace(t0, t1, r), a, indexing="ij")
    B = around(o, c, A, T) if trunk else o.on_arm(c, T, A, side) if abs(side) == 1 else on_leg(o, c, T, A, side // 2)
    P, N = c.at(B.reshape(-1, 3), 0)
    P = P.reshape(B.shape)
    C = P.mean(1, keepdims=True)
    D = unit((P - C) * ((1, 1, 0) if trunk or abs(side) == 2 else (1, 1, 1)))
    R = np.linalg.norm(P - C, axis=2)
    if a0 is None:
        for _ in range(10):
            R = np.maximum(R * (1 if trunk else .0) + (1 - (1 if trunk else .0)) * np.maximum(R, even_ * R.mean(1, keepdims=True)), (np.roll(R, 1, 1) + np.roll(R, -1, 1)) / 2)
    x = np.linspace(0, 1, r)[:, None]
    H = h[0] + (h[1] - h[0]) * x + bulge * np.sin(np.pi * x) ** .6
    return sheet(o, C + D * R[..., None], D, o._from(c, P.reshape(-1, 3)), fab(mt) if mt else c.part.mats[0], H, thick, sew=sew, second=second, wrap=a0 is None, back=back, label=label or c.label + "_cuffs", lift=c.thick / CM)


def cuff(o, c, kind="hem", h=4.0, mt=None, dip=0.0, out=.45, flare=.35, n=0, button="gs", r=.9, bmat=None, at=125, tape=1.0, side=0, piping=None):
    """sleeve ends: hem (a row of stitches), point (a pointed one), turn (turned-back cuff), band (shirt cuff), tab (strap with a button), slit (n buttons at the hind seam), lace (tape or braid mt)"""
    e, L = c.spec["sleeve"], 60.0
    for sd in ((1, -1) if not side else (side,)):
        a = np.linspace(-90, 270, 44)
        rise = np.maximum(0, 1 - np.abs(a - 90) / 75) * dip
        if kind in ("hem", "point", "lace"):
            B = o.on_arm(c, e - (h + rise) / L, a, sd)
            if kind == "lace":
                strip(o, c, B, [(-tape / 2, -.05), (-tape / 2 + .06, .12), (tape / 2 - .06, .12), (tape / 2, -.05)], mt)
            else:
                strip(o, c, B, *[SEAM["hem"][0], None, SEAM["hem"][1]])
        elif kind == "turn":
            hoop(o, c, e - h / L, e + .003, sd, mt, (out * .5, out + flare), .28, sew="t")
            if piping:
                strip(o, c, o.on_arm(c, e - h / L, a, sd), [(-.2, 0), (-.2, out * .5 + .3), (0, out * .5 + .42), (.2, out * .5 + .3), (.2, 0)], piping)
            for i in range(n):
                buttons(o, c, o.on_arm(c, np.array([e - (h - 2.2) / L if n < 3 else e - h * (i + .6) / (n + .2) / L]), np.array([at + (i - (n - 1) / 2) * 34 if n < 3 else at]), sd), button, r, bmat, lift=out + .5)
        elif kind == "band":
            hoop(o, c, e - h / L, e, sd, mt, (.12, .16), .22)
            for i in range(n or 1):
                buttons(o, c, o.on_arm(c, np.array([e - h * (.5 if n < 2 else (i + .5) / n) / L]), np.array([at]), sd), button, r, bmat, lift=.45, hole=1.8)
        elif kind == "tab":
            X, D = plan(9.5, 3.4, .1, top=.1)
            f = X / 9.5 + .5
            D = (D - 1.7) * np.where(f > .86, np.clip((1.02 - f) / .16, .15, 1), 1)
            piece(o, c, flat(c, on(o, c, "arm", e - 3.6 / L, at - 30, sd), X * sd, D), mt, .06, 4, back=0)
            buttons(o, c, flat(c, on(o, c, "arm", e - 3.6 / L, at - 30, sd), np.array([3.0 * sd]), np.array([0.0])), button, r, bmat, lift=.4, hole=1.8)
        elif kind == "slit":
            strip(o, c, o.on_arm(c, np.linspace(e - 9 / L, e - .004, 8), 150, sd), [(-.5, -.1), (-.1, .16), (.05, .16), (.12, -.1)])
            for i in range(n or 2):
                buttons(o, c, o.on_arm(c, np.array([e - (2.2 + 3.2 * i) / L]), np.array([140]), sd), button, r, bmat, lift=.12, hole=1.6)


def rolled(o, c, t, h=5.0, mt=None):
    """sleeves rolled up to share t of the arm"""
    for sd in (1, -1):
        hoop(o, c, t - h / 60, t + .004, sd, mt, (.25, .3), .3, bulge=.45, sew="")
        hoop(o, c, t - h * .72 / 60, t + .002, sd, mt, (.55, .6), .3, bulge=.35, sew="")


def armhole(o, c, side=1):
    """places round the sleeve seam"""
    n, p = np.array([0, .957, -.291]), np.array([0, 1.17, 9.70])
    S = o.arm_axis()[0]
    m = S - n * ((S - p) @ n)
    e2 = np.cross(n, (1.0, 0, 0))
    t, out = c._tree()[0], []
    for a in np.linspace(0, 2 * np.pi, 46):
        d = np.array([math.cos(a), 0, 0]) + e2 * math.sin(a)
        h = t.ray_cast(m * (1, side, 1), d * (1, side, 1), 1.7)
        if h[0] is not None:
            out.append(h[0])
    return np.array(out, float)


def seams(o, c, which=("side", "shoulder", "armhole", "sleeve", "back"), kind="plain", mt=None):
    """the usual seams of a jacket or shirt: side, shoulder, armhole, sleeve, back (middle), back2 (two curved ones), yoke, front2 (curved, for women and fitted coats), waist"""
    zh = c.hem + .05
    zs = lambda a, b: np.linspace(a, b, 14)
    neck = 10.45
    for w in which:
        for sd in (1, -1):
            k = kind
            if w == "side":
                B = around(o, c, 97 * sd, zs(8.9, zh))
            elif w == "shoulder":
                y = np.linspace(1.36, .62, 9)
                B = over(c, crest(c)(y) - .14, y * sd)
            elif w == "armhole":
                B = armhole(o, c, sd)
            elif w == "sleeve":
                if c.axes.get("arm") is None:
                    continue
                B = o.on_arm(c, np.linspace(.17, c.spec["sleeve"] - .004, 16), 165, sd)
            elif w == "back" and sd == 1:
                B = around(o, c, 180, zs(neck, zh))
            elif w in ("back2", "front2"):
                z = zs(9.45, zh)
                a = np.interp(z, [zh, 6.8, 8.05, 9.0, 9.45], [147, 148, 155, 143, 128])
                B = around(o, c, (a if w == "back2" else 180 - a) * sd, z)
            elif w == "yoke":
                y = np.linspace(-1.22, 1.22, 18)
                if sd == 1:
                    B = o.front(c, y, 9.75 + 0 * y, True)
                else:
                    continue
                k = "lap"
            elif w == "waist" and sd == 1:
                B = around(o, c, np.linspace(-180, 180, 60), np.full(60, 8.0))
                k = "lap"
            else:
                continue
            strip(o, c, B, SEAM[k][0], mt, SEAM[k][1])


def rifle(o, c, mt=None):
    """British rifle patches: cloth over the front of both shoulders"""
    t = c._tree()[0]
    for sd in (1, -1):
        X, D = plan(9.4, 14.5, 3.2, step_=.95)
        r, k = X.shape
        P = np.zeros((r, k, 3))
        for i in range(r):
            for j in range(k):
                y = (13.0 + X[i, j]) * CM                       # sideways place; the angle runs from behind the shoulder line to the chest
                a = math.radians(108 - D[i, j] * 7.6)
                h = t.ray_cast((-.02, y * sd, 9.72), (math.cos(a), 0, math.sin(a)), 3)
                P[i, j] = h[0] if h[0] is not None else over(c, 0, y * sd)
        piece(o, c, P, mt, .02, 4, thick=.18)


TOP0 = dict(mat="serge #6f6546", label="tunic", hem=6.2, ease=dict(chest=2.0, waist=1.7, hip=2.2), straight=.3, flare=2.0, arm=(1.4, 1.5, 1.7), sleeve=.95, full=(1.03, 1.02, 1.04), slack=(1.015, 1.06), neck=(7.8, 0), shoulder=.9,
            vents=(), split=(6.95, 1.6), open=None, vee=6.5, apart=None, belted="waist", press={}, folds={}, smooth=0, h=.12, sim={}, quilt=None, torn=None, seams=("side", "shoulder", "armhole", "sleeve", "back"), lap=(-2.2, -2.4), lapkw={}, placket=None, zip=False,
            collar=dict(kind="fall"), tabs=(), pockets=(), straps=None, title=None, cuffs=dict(kind="hem"), buttons=dict(kind="gs", r=1.2, n=5, z=(10.25, 6.95), y=0.0, hole=2.4), rifle=False, elbows=None, hemline=True, piping=None, badges=(), chevrons=None, armband=None, lapels=None, trunk_only=False)
TOPS, LEGS, BELTS, SETS = {}, {}, {}, {}


THROAT = .9


def throat(neck, slope=None):
    """cut of the neck hole for o.top(): the usual one, and nothing is left below the chin or beside the jaw (that cloth fell on the collar)"""
    nr, nv = neck[0] * CM, neck[1] * CM

    def f(P):
        x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
        d = nr - np.linalg.norm((P - (.16, 0, 11.02)) * (1, 1, .55), axis=1)
        if nv > 0:
            zb = 10.75 - nv
            d = np.maximum(d, np.where(x > .15, np.minimum(np.clip((z - zb) / nv, 0, 1.4) * nr * .92 - y, z - zb), -1))
        d = np.maximum(d, np.where((y < nr) & (z > 11.05), z - 11.05, -1))
        d = np.maximum(d, np.where(z > 11.0, z - 11.24, -1))
        return np.maximum(d, np.where((x > .5) & (y < .95), z - 11.05 + (slope or THROAT) * np.maximum(x - .78, 0), -1))
    return f


def top(o, name="sd 1902", color=None, **over_):
    """a jacket, coat or shirt from TOPS, finished with all its parts. color: a colour or a cloth ("drill #b39a6a"); every value of TOP0 can be given: top(o, "sd 1902", mud=.5, pockets=[...], collar=dict(mt="..."), hem=6).
    Returns the Cloth; c.collar, c.straps for insignia: tab(), tag(), emblem(), chevrons(), armband()"""
    s = merge(copy.deepcopy(TOP0), spec(TOPS, name, over_))
    m = fab(s["mat"], color, **{k: s[k] for k in LOOK if k in s})
    if s["quilt"]:
        m = fab(m, quilt="%g" % s["quilt"].get("width", 4.6))
    zh, front, cuts = Z(s["hem"]), None, {}
    lp = s["lap"]
    if s["apart"]:
        front = [("neck", s["vee"]), ("chest", s["vee"] * .8 if s["vee"] > 2 else s["apart"][0]), ("waist", s["apart"][0]), (zh, s["apart"][1])]
    elif s["open"]:
        front = [("neck", s["vee"]), (s["open"], 0), (s["open"] - .3, -1), (0, -1)]
    if s["split"] and not s["apart"]:
        zs, g = s["split"]

        def f(P):
            k = np.clip((zs - P[:, 2]) / max(zs - zh, .1), 0, 1)
            half = (.12 + g * k) / 2 * CM
            return np.where((P[:, 0] > .2) & ~o.is_arm(P), np.minimum(half - np.abs(P[:, 1] - (lp or (0, 0))[1] * CM + half), zs - P[:, 2]), -1)
        cuts["split"] = f
    cuts["neck"] = throat(s["neck"])
    kind, zb = m.split()[0], s["belted"]
    c = o.top(s["label"], m, fabric=kind if kind in FABRIC else None, ease=s["ease"], hem=zh, flare=s["flare"], straight=s["straight"], sleeve=s["sleeve"], arm=s["arm"], neck=s["neck"], front=front, vents=s["vents"], full=s["full"], slack=s["slack"],
              cinch=(zb,) if zb else (), cuts=cuts, shoulder=s["shoulder"], wear=False, smooth=s["smooth"], h=s["h"], **s["sim"])
    c.hem, c.spec, c.straps, c.collar = zh, s, {}, None
    if s["quilt"]:
        quilt(c, **s["quilt"])
    if s["folds"] is not None:
        folds(o, c, **{**dict(end=s["sleeve"]), **s["folds"]})
    if zb and s["press"] is not None:
        press(o, c, zb, **s["press"])
    if s["torn"]:
        torn(o, c, **s["torn"])
    o.wear(c, trunk_only=s["trunk_only"])
    # ---- tailoring
    seams(o, c, s["seams"])
    if s["hemline"]:
        for B, N, closed in c.edges("hem", base=True, n=.1):
            I = unit(np.cross(o._shell_normals(c, B), np.gradient(B, axis=0)))
            up = I if I[:, 2].mean() > 0 else -I
            strip(o, c, np.concatenate([B, B[:2]]) + (up * 2.6 * CM)[list(range(len(B))) + [0, 1]] if closed else B + up * 2.6 * CM, SEAM["hem"][0], None, SEAM["hem"][1])
    if s["rifle"]:
        rifle(o, c)
    if s["placket"]:
        placket(o, c, **s["placket"])
    elif lp and not s["apart"]:
        lap(o, c, lp, (s["open"], "hem"), **s["lapkw"])
    if s["zip"]:
        zipper(o, c, s["open"])
    if s["lapels"]:
        lapels(o, c, **s["lapels"])
    if s["collar"]:
        collar(o, c, **{**dict(piping=s["piping"]), **s["collar"]})
    for t in s["tabs"]:
        tab(o, c, **t)
    for q in s["pockets"]:
        q = dict(q)
        at, both, fn = q.pop("at"), q.pop("both", True), pocket if not q.pop("slash", False) else slash
        for sd in ((1, -1) if both else (1,)):
            a = (at[0] * sd, *at[1:]) if not isinstance(at[0], str) else (at[0], at[1] * sd, *at[2:])
            fn(o, c, a, **{**q, **(dict(turn=q["turn"] * sd) if "turn" in q else {})})
    if s["straps"]:
        c.straps = {sd: shoulder(o, c, sd, **{**dict(piping=s["piping"]), **s["straps"]}) for sd in (1, -1)}
        if s["title"]:
            for sd in (1, -1):
                tag(o, c, c.straps[sd], title(**s["title"]) if isinstance(s["title"], dict) else title(s["title"], curve=.03), 1.7)
    if s["cuffs"]:
        for q in (s["cuffs"] if isinstance(s["cuffs"], (list, tuple)) else [s["cuffs"]]):
            if q.get("kind") == "roll":
                rolled(o, c, s["sleeve"], q.get("h", 5))
            else:
                cuff(o, c, **q)
    if s["elbows"]:
        for sd in (1, -1):
            patch(o, c, ("arm", .52, 165, sd), **{**dict(w=12, h=17, corner=5), **s["elbows"]})
    b = s["buttons"]
    if b and b.get("n") != 0:
        b = dict(b)
        z, y, n = b.pop("z"), b.pop("y", 0.0), b.pop("n", 5)
        ne = c.edge("neck")[0]
        zt = ne[ne[:, 0].argmax(), 2] - .16                     # None: just below the collar
        z = np.linspace(zt if z[0] is None else Z(z[0]), Z(z[1]), n) if len(z) == 2 else np.array([Z(x) for x in z])
        b["lift"] = b.pop("lift", .3)
        for y_ in np.atleast_1d(np.asarray(y, float)) if not isinstance(y, tuple) else [np.linspace(y[0], y[1], len(z)), -np.linspace(y[0], y[1], len(z))]:
            buttons(o, c, o.front(c, y_ * CM * np.ones(len(z)), z), **b)
    for q in s["badges"]:
        emblem(o, c, **q)
    if s["chevrons"]:
        chevrons(o, c, **s["chevrons"])
    if s["armband"]:
        armband(o, c, **s["armband"])
    return c


def placket(o, c, z=(None, 8.7), w=4.2, y=0.0, n=3, kind="hole4", r=.75, mt=None, bmat=None, point=0.0, thick=.2, hole=1.6, first=1.2):
    """short buttoned opening of a pullover shirt"""
    top = c.edge("neck")[0]
    z0 = top[top[:, 0].argmax(), 2] - .01 if z[0] is None else Z(z[0])
    X, D = plan(w, (z0 - Z(z[1])) / CM, .3, "point" if point else "straight", point)
    piece(o, c, o.front(c, (X + y) * CM, z0 - D * CM), mt, .04, 2, thick=thick, sew="blr", back=0)
    if n:
        b = np.linspace(first, (z0 - Z(z[1])) / CM - 3.0, n)
        buttons(o, c, o.front(c, np.full(n, y * CM), z0 - b * CM), kind, r, bmat, lift=thick + .06, hole=hole, turn=90)


def zipper(o, c, top_=None, mt="steel #8a8880 wear=.4 rough=.4", y=0.0, z=None):
    """a metal zip down the front"""
    q = c.edge("neck")[0]
    z0, z1 = (z or (top_ or q[q[:, 0].argmax(), 2] - .02, c.hem + .03))
    zz = np.linspace(Z(z0), Z(z1), 20)
    B = o.front(c, np.full(20, y * CM), zz)
    strip(o, c, B, [(-1.4, -.08), (-1.2, .06), (1.2, .06), (1.4, -.08)], tone(c.part.mats[0], .7) if "#" in c.part.mats[0] else None)
    L = np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / CM
    P, N = c.at(path(B, int(L / .42)), c.thick + .12 * CM)
    W = o._from(c, P)
    fasten(o, P, N, W, part=box(.62, .22, .14, mt, .03), label="buttons")
    fasten(o, P[:1], N[:1], {b: x[:1] for b, x in W.items()}, part=box(.8, 1.0, .35, mt, .08) + box(.42, 2.6, .1, mt, .04).move(0, -1.6, .2), label="buttons")


def lapels(o, c, w=8.0, z=None, notch=.16, mt=None, belly=.35, thick=.26, peak=0.0, hole=True, sew="r"):
    """turned-back fronts of an open collar: w cm wide at the notch; peak: cm the points rise"""
    zb = Z(z or c.spec["open"])
    for sd in (1, -1):
        E = c.edges("front", sd, n=.09, base=True)
        if not E:
            continue
        P = E[0][0]
        P = P[np.argsort(-P[:, 2])]
        P = P[(P[:, 2] > zb + .02) & (P[:, 0] > .3)]
        P = path(P[:: max(1, len(P) // 24)], 26)
        t = np.linspace(0, 1, len(P))                           # 0 at the neck, 1 at the button
        wd = w * np.interp(t, [0, notch, 1], [.62, 1, .04]) + belly * w * .25 * np.sin(np.clip((t - notch) / (1 - notch), 0, 1) * np.pi)
        x = np.array([-.25, 0, .35, .9] + list(np.linspace(1.8, w, 7)))
        X = np.minimum(x[None], np.maximum(wd, .3)[:, None])
        rise = np.interp(t, [0, notch, notch + .05, 1], [0, 1, .3, 0])[:, None] * peak * (X / w)
        B = o.front(c, P[:, 1:2] + sd * X * CM, P[:, 2:3] + rise * CM)
        h = .10 + .55 * np.exp(-((X - .2) / .8) ** 2) * (1 - .5 * t[:, None])
        piece(o, c, B, mt, h, 2, sew=sew, thick=thick, back=0, grow=True)
        if hole and sd > 0:
            i = int(len(P) * (notch + .08))
            q = tube(np.stack([np.linspace(-1.1, 1.1, 5), 0 * np.arange(5.0), 0 * np.arange(5.0)], 1), .1, 4, tone(c.part.mats[0], .6) if "#" in c.part.mats[0] else c.part.mats[0])
            A, N = c.at(B[i, -3][None], c.thick)
            fasten(o, A, N, o._from(c, A), part=q.rot("z", 20 * sd), lift=thick + .25)


def shirtfront(o, mt="poplin #d9d4c6", tie=None, z=("waist", 10.86), collar_=dict(stand=3.2, fall=4.6, point=1.8, spread=.3), knot=1.0, bow=False, pattern=None):
    """what one sees of shirt and tie below an open jacket (no simulation); wear it before the waistcoat and jacket"""
    c = o.tight("shirt", fab(mt), "trunk", z=z, thick=.16, lift=.35, cover=True)
    c.hem, c.spec, c.straps = Z(z[0]), dict(sleeve=None, open=None), {}
    if collar_:
        collar(o, c, **collar_)
    if tie:
        tie = fab(tie)
        ze = c.edge("neck")[0]
        z0 = ze[ze[:, 0].argmax(), 2]
        if bow:
            for sd in (1, -1):
                X, D = plan(5.2, 4.6, .6, top=.6)
                f = np.abs(X / 5.2 + .5 * sd) if False else np.clip((X * sd + 2.6) / 5.2, 0, 1)
                piece(o, c, o.front(c, (X + 2.9 * sd) * CM, z0 - .16 - ((D - 2.3) * (.45 + .55 * f)) * CM), tie, .9 * np.sin(f * np.pi) ** .5 + .25, 2, sew="", thick=.2)
        else:
            X, D = plan(8.0, 38, .1, "point", 4)
            piece(o, c, o.front(c, X * np.interp(D, [0, 3, 38], [.36, .42, 1]) * CM, z0 - (D + 2.5) * CM), tie, .35 + .35 * (1 - (X / 4) ** 2), 6, sew="", thick=.2)
        X, D = plan(3.6 * knot, 3.8, .3, step_=.5)
        piece(o, c, o.front(c, X * np.interp(D, [0, 3.8], [1.15, .72]) * CM, z0 + (.6 - D) * CM), tie, .7 + .7 * np.sqrt(np.clip(1 - (X / 1.9) ** 2, 0, 1)), 1, sew="", thick=.2, back=0)
    return c


# ---- legs
LEGS0 = dict(mat="serge #6f6546", label="trousers", waist=8.15, length=.965, ease={0: 1.8, .25: 2.2, .5: 2.0, .75: 2.2, 1: 2.4}, crotch=1.0, full=(1.03, 1.02), slack=1.03, seat=2.0, into=None, blouse=.9, wings=0.0, folds={}, torn=None, quilt=None, h=.12, seams=("out", "in"),
             seen=False, fly=True, pockets=(), knees=None, turnup=0, crease=False, band=True, loops=True, stripe=None, buttons=None, sim={})


def share(o, cm):
    """share of the leg at a height of cm above the ground"""
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    z = cm * CM
    return float((l1 * (A[2] - z) / (A[2] - B[2]) if z > B[2] else l1 + l2 * (B[2] - z) / (B[2] - C[2])) / (l1 + l2))


def legs(o, name="sd trousers", color=None, **over_):
    """trousers, breeches, shorts from LEGS. into: cm height of the boots, puttees or leggings they go into; wings: cm breeches stand out at the thighs; seen=True: waistband, fly and pockets are made (worn without a long jacket); knees: dict for patch()"""
    s = merge(copy.deepcopy(LEGS0), spec(LEGS, name, over_))
    m = fab(s["mat"], color, **{k: s[k] for k in LOOK if k in s})
    if s["quilt"]:
        m = fab(m, quilt="%g" % s["quilt"].get("width", 4.6))
    ln, tuck = s["length"], None
    if s["into"]:
        ti = share(o, s["into"])
        ln, tuck = ti + .05, ti - .01
    areas = [(o.stripe(s["stripe"][0]), fab(s["stripe"][1]))] if s["stripe"] else ()
    kind = m.split()[0]
    c = o.legs(s["label"], m, fabric=kind if kind in FABRIC else None, waist=s["waist"], length=ln, ease=s["ease"], crotch=s["crotch"], full=s["full"], slack=s["slack"], seat=s["seat"], tuck=tuck, h=s["h"], wear=False, areas=areas, **s["sim"])
    c.hem, c.spec = 0, {**s, "sleeve": ln}
    p = c.part
    if s["quilt"]:
        quilt(c, **s["quilt"])
    B = p.at["base"]
    t, a, r = o.limb_place(B, "leg")
    low = step(B[:, 2], 6.9, 6.2)
    sd = np.sign(B[:, 1])
    if s["wings"]:                                              # riding breeches: wide outside the thigh, tight at the knee
        k = np.exp(-((t - .25) / .15) ** 2) * np.clip(np.cos(np.radians(a - 90)), 0, 1) ** 1.3 * step(B[:, 2], 7.6, 6.4)
        p.v = p.v + np.stack([-.25 * k, sd * k, 0 * k], 1) * s["wings"] * CM
    if tuck and s["blouse"]:                                    # hangs a little over the top of the boots
        k = np.exp(-((t - tuck + .055) / .05) ** 2) * low
        e = np.stack([np.cos(np.radians(a)), sd * np.sin(np.radians(a)), 0 * a - .7], 1)
        p.v = p.v + e * (k * s["blouse"] * CM * (1 + .5 * noise(np.stack([np.radians(a) * 2.5, sd], 1), 3)))[:, None]
    if s["folds"] is not None:
        folds(o, c, **{**dict(end=tuck or ln), **s["folds"]})
    if s["torn"]:
        torn(o, c, **{**dict(edge="ends"), **s["torn"]})
    if s["seen"]:
        press(o, c, Z(s["waist"]) - .16, width=4, gather=.5, blouse=0, room=.2)
    o.wear(c)
    e = (tuck or ln) - .004
    for sd in (1, -1):
        for w in s["seams"]:
            T = np.linspace(.06 if w == "out" else .16, e, 22)
            strip(o, c, on_leg(o, c, T, 92 if w == "out" else -90, sd), *(SEAM["lap" if kind in ("denim", "drill", "hbt", "duck") else "plain"][0], None, SEAM["lap"][1] if kind in ("denim", "drill", "hbt", "duck") else None))
        if s["crease"]:
            strip(o, c, on_leg(o, c, np.linspace(.2, e, 24), 8, sd), [(-.7, -.05), (0, .22), (.7, -.05)])
        if s["turnup"]:
            hoop(o, c, ln - s["turnup"] / 80, ln + .002, 2 * sd, None, (.35, .45), .28, sew="")
        elif not tuck:
            strip(o, c, on_leg(o, c, np.full(40, ln - 2.4 / 80), np.linspace(-90, 270, 40), sd), *(SEAM["hem"][0], None, SEAM["hem"][1]))
        if s["knees"]:
            k = {**dict(w=17, h=22, corner=5), **s["knees"]}
            patch(o, c, ("leg", k.pop("t", .485), 5, sd), **k)
    for q in s["pockets"]:
        q = dict(q)
        at, both, fn = q.pop("at"), q.pop("both", True), pocket if not q.pop("slash", False) else slash
        for sd in (both,) if both in (-1,) else (1, -1) if both else (1,):
            b = (at[0], at[1], at[2], sd) if at[0] == "leg" else (at[0], at[1] * sd, *at[2:]) if isinstance(at[0], str) else (at[0] * sd, *at[1:])
            fn(o, c, b, **{**q, **(dict(turn=q["turn"] * sd) if "turn" in q else {})})
    if s["seen"]:
        zw = Z(s["waist"])
        if s["fly"]:
            lap(o, c, (-.3, -.3), (zw - .1, 6.45), inner=4.4, second=3.6, thick=.16)
        if s["band"]:
            hoop(o, c, zw - .02, zw - .32, 1, None, (.05, .05), .2, trunk=True, label=c.label + "_trim")
        if s["loops"]:
            for a in (28, 75, 130, 180, -130, -75, -28):
                strip(o, c, around(o, c, a, np.linspace(zw - .01, zw - .44, 6)), [(-.6, .1), (-.55, .55), (.55, .55), (.6, .1)])
    if s["buttons"]:
        for sd in (1, -1):
            b = dict(s["buttons"])
            T = np.linspace(*b.pop("t"), b.pop("n", 3))
            buttons(o, c, on_leg(o, c, T, b.pop("angle", 100), sd), **b)
    return c


def braces(o, mt="canvas #8a7d62", w=3.2, front=9.5, back=5.0, z=8.1, cross=True, clip_="brass", buckle=True, label="braces"):
    """braces over a shirt, crossed behind"""
    out = []
    for sd in (1, -1):
        P = [o.spot(math.degrees(math.atan2(front * CM, 1.0)) * sd, z)[0]]
        P += [o.front_env(front * CM * sd * k, h) for k, h in ((.98, 8.9), (.95, 9.8))] if hasattr(o, "front_env") else [o.spot(x * sd, h)[0] for x, h in ((34, 8.8), (36, 9.6), (40, 10.2))]
        P += [np.array([-.02, sd * .80, 10.75])]
        P += [o.spot((180 - x) * (sd if not cross or h > 9.3 else -sd if h < 9.0 else sd) if x else 180, h)[0] for x, h in (((38, 10.2), (0, 9.25), (17, 8.6), (22, z)) if cross else ((38, 10.2), (30, 9.2), (24, 8.6), (22, z)))]
        q = o.lay(np.array(P), w, fab(mt), .22, label=label, tight=24)
        out.append(q)
        if buckle:
            i = int(len(q[1]) * .16)
            T = q[1][i + 1] - q[1][i - 1]
            fasten(o, q[1][i:i + 1], q[2][i:i + 1], {b: x[i * 7 + 3:i * 7 + 4] for b, x in q[0].w.items()}, part=frame_buckle(w + 1.2, 2.6, clip_, prong=False), lift=.05, up=T, label="buttons")
    return out


def bib(o, c, w=27.0, top_=9.72, mt=None, pocket_=True, button="flat", strap=3.6):
    """bib and shoulder straps of dungarees on a pair of trousers c (made with waist=8.4); needs the shirt below"""
    shirt = next(l["cloth"] for l in reversed(o.layers) if l["cloth"] is not None and l["cloth"] is not c)
    h = (Z(top_) - 8.25) / CM
    X, D = plan(w, h, .1, top=1.0, step_=1.0)
    X = X * np.interp(D, [0, h * .75, h], [.74, 1, 1.12])
    P, N = shirt.at(o.front(shirt, X * CM, Z(top_) - D * CM).reshape(-1, 3), 0)
    P, N = P.reshape(X.shape + (3,)), N.reshape(X.shape + (3,))
    S = soft(P, 6)
    P = P + N * np.maximum(((S - P) * N).sum(-1), 0)[..., None]
    W = o._from(shirt, P.reshape(-1, 3))
    p = sheet(o, P, N, W, fab(mt) if mt else c.part.mats[0], shirt.thick / CM + .3, .22, sew="tlr", second=1.3, label=c.label, grow=True, cover=True, back=0)
    if pocket_:
        i, j = P.shape[0] // 5, P.shape[1] // 5
        G, M = P[i:-i - 1, j:-j], N[i:-i - 1, j:-j]
        sheet(o, G, M, o._from(shirt, G.reshape(-1, 3)), fab(mt) if mt else c.part.mats[0], shirt.thick / CM + .62, .18, sew="tblr", label=c.label + "_trim")
    braces(o, mt or c.part.mats[0], strap, front=w * .74 / 2 - 2.2, z=9.55 if False else 8.15, clip_="brass", label=c.label)
    return p


# ================================================================ belts and buckles
def frame_buckle(w=5.0, l=4.2, mt="brass wear=.4 dirt=.4", prong=True, r=.24, bars=1, double=False):
    """open buckle for a strap w cm wide, lying on z = 0 (x along the strap)"""
    h = w / 2 + .35
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    k = lambda x: np.sign(x) * np.abs(x) ** .38
    P = np.stack([k(np.cos(a)) * l / 2, k(np.sin(a)) * h, 0 * a + r * .9], 1)
    out = [tube(P, r, 7, mt, closed=True, caps=False, ry=r * .72)]
    if bars:
        out.append(tube([(-l * .08, -h, r), (-l * .08, h, r)], r * .7, 6, mt))
    if prong:
        for y in ((-w * .22, w * .22) if double else (0,)):
            out.append(tube([(-l * .08, y, r * 1.2), (l * .2, y, r * 2.1), (l / 2 + .12, y, r * 1.9)], r * .62, 6, mt))
    return join(out)


def crown_shape(r=1.0):
    return np.array([(-.75, -.5), (.75, -.5), (.95, .35), (.5, .05), (.35, .6), (0, .2), (-.35, .6), (-.5, .05), (-.95, .35)]) * r


def moon_shape(r=1.0):
    a, b = np.linspace(.75, 2 * np.pi - .75, 22), np.linspace(2 * np.pi - .98, .98, 18)
    return np.concatenate([np.stack([np.cos(a), np.sin(a)], 1), np.stack([.32 + .76 * np.cos(b), .76 * np.sin(b)], 1)]) * r


def eagle_shape(r=1.0):
    h = np.array([(0, 1.0), (.22, .85), (.15, .55), (.45, .75), (1.05, .8), (.95, .2), (.7, -.15), (.4, -.2), (.3, -.55), (.42, -.95), (0, -.75)])
    return np.concatenate([h, (h[1:-1] * (-1, 1))[::-1]]) * r


def plate_buckle(w=4.7, l=6.2, mt="brass wear=.4 dirt=.4", sign="crown", mt2=None, disc=True):
    """box buckle with a raised badge: crown, star, moon, eagle, sun, letters"""
    m2 = mt2 or mt
    out = [box(l, w + .5, .32, mt, .09).move(0, 0, .22)]
    if disc:
        out.append(lathe([(w * .46, 0), (w * .46, .10), (w * .42, .15), (w * .38, .07), (0, .07)], 26, m2).move(0, 0, .37))
    z = .47
    r = w * .27
    if sign == "star":
        out.append(star(w * .36, 5, m2, .14).move(0, 0, z - .05))
    elif sign == "sun":
        out.append(star(w * .30, 12, m2, .10, .62).move(0, 0, z - .03))
    elif sign == "moon":
        out += [plate(moon_shape(r), .12, m2, plane="xy").rot("z", 0).move(-.1, 0, z), star(r * .42, 5, m2, .1).move(r * .55, 0, z - .04)]
    elif sign in ("crown", "eagle"):
        out.append(plate((crown_shape if sign == "crown" else eagle_shape)(r), .14, m2, plane="xy").move(0, 0, z))
    elif sign:
        out.append(title(sign, w * .42, m2, .12).move(0, 0, z - .05))
    return join(out)


def web_buckle(w=7.0, mt="brass #a98a4a wear=.4 dirt=.4"):
    """brass slide of British and other web belts: two loops hooked into each other"""
    out = []
    for s in (1, -1):
        out += [box(.5, w + .5, .18, mt, .05).move(s * 2.6, 0, .3), box(.5, w + .5, .18, mt, .05).move(s * .55, 0, .34)]
        out += [box(2.6, .32, .18, mt, .05).move(s * 1.55, y * (w / 2 + .1), .32) for y in (1, -1)]
    out += [box(1.4, .8, .16, mt, .05).move(0, y * w * .2, .5) for y in (1, -1)]
    return join(out)


def us_buckle(w=5.7, mt="oldbronze #5f5a42 wear=.4"):
    """the clasp of American web belts"""
    out = [box(1.2, w + .3, .2, mt, .05).move(s * 1.4, 0, .25) for s in (1, -1)] + [box(2.9, w * .52, .16, mt, .05).move(0, 0, .42), box(.7, w * .74, .2, mt, .05).move(.75, 0, .52)]
    return join(out)


BELTS.update({
    "gb 1908": dict(width=7.4, mat="canvas #8c8160 dirt=.4", buckle="web", thick=.3), "gb 1937": dict(width=5.6, mat="canvas #8f8562 dirt=.4", buckle="web", thick=.28),
    "sam browne": dict(width=5.0, mat="leather #6b3f20 rough=.42", buckle="double", cross=2.4), "german 1895": dict(width=4.6, mat="leather #4a2f1c", buckle="crown", metal="brass wear=.4 dirt=.4", metal2="silver dirt=.4"),
    "german": dict(width=4.6, mat="leather #221812", buckle="crown", metal="paint #6b6e60 wear=.6 rough=.6"), "french 1903": dict(width=5.4, mat="leather #6a4527", buckle="frame"), "french 1845": dict(width=5.6, mat="leather #1d1612", buckle="plain"),
    "austrian": dict(width=4.6, mat="leather #6d4526", buckle="eagle"), "russian 1914": dict(width=4.4, mat="leather #6b4427", buckle="eagle"), "soviet": dict(width=4.4, mat="leather #5e3c22", buckle="frame", metal="iron #77736c wear=.5"),
    "soviet web": dict(width=4.4, mat="canvas #8a8058 dirt=.4", buckle="frame", metal="iron #77736c wear=.5"), "soviet star": dict(width=5.0, mat="leather #5b371e", buckle="star"), "ottoman": dict(width=5.0, mat="leather #5e3a20", buckle="moon"),
    "japanese": dict(width=4.4, mat="leather #6e4828", buckle="frame", metal="alu #a8a69c wear=.5"), "chinese": dict(width=4.2, mat="leather #5a3a22", buckle="sun"), "chinese plain": dict(width=4.0, mat="leather #6b4a2c", buckle="frame", metal="iron #77736c wear=.5"),
    "us 1910": dict(width=5.7, mat="canvas #938860 dirt=.4", buckle="us", eyelets=True), "us 1936": dict(width=5.6, mat="canvas #7c7a55 dirt=.35", buckle="us", eyelets=True), "us garrison": dict(width=4.4, mat="leather #6a3a1e rough=.4", buckle="frame"),
    "spanish": dict(width=4.8, mat="leather #5a3420", buckle="plain"), "latin": dict(width=4.8, mat="leather #5b3820", buckle="frame"), "chilean": dict(width=4.6, mat="leather #3a2416", buckle="star"), "portuguese": dict(width=4.8, mat="leather #4a2d1a", buckle="plain"),
    "police": dict(width=5.0, mat="leather #1c1512 rough=.4", buckle="plate"), "trouser": dict(width=3.4, mat="leather #4a2d1b", buckle="frame", z=8.0), "cloth": dict(width=5.0, mat=None, buckle="frame", metal="horn #2a2018", thick=.35), "rope": dict(width=1.6, mat="rope", buckle=None, thick=1.2),
})


class Belt:
    """a worn belt: part, P (middle line of its outer face), N; fit(part, angle) fastens a thing in cm that lies on z = 0 (x along the belt, y up)"""

    def __init__(self, o, part, P, N, z):
        self.o, self.part, self.P, self.N, self.z = o, part, P, N, z

    def fit(self, part, angle=0.0, lift=.02, label="buckles"):
        c = self.P[:, :2].mean(0)
        a = np.degrees(np.arctan2(self.P[:, 1], self.P[:, 0] - c[0]))
        i = int(np.abs((a - angle + 180) % 360 - 180).argmin())
        W = {b: x[i * 7 + 3:i * 7 + 4] for b, x in self.part.w.items()}
        return fasten(self.o, self.P[i:i + 1], self.N[i:i + 1], W, part=part, lift=lift, label=label)


def belt(o, name="german", color=None, z="waist", tilt=0.0, sign=None, **over_):
    """a belt with its buckle from BELTS over everything worn; sign: crown, eagle, star, moon, sun or letters on a plate; color: another colour or material. Returns a Belt; hang pouches with o.string(b.part, b.P, b.N, ...) or b.fit(part, angle)"""
    s = spec(BELTS, name, over_)
    m = s["mat"] or next(l["part"].mats[0] for l in reversed(o.layers) if l["cloth"] is not None)
    m = fab(m, color) if color else fab(m)
    w = s["width"]
    p, P, N = o.belt(s.get("z", z), w, m, tilt, "belt", thick=s.get("thick", .32), lift=.12)
    b = Belt(o, p, P, N, z)
    mt, k = s.get("metal", "brass wear=.4 dirt=.45 rough=.38"), s["buckle"]
    if k == "frame":
        b.fit(frame_buckle(w, 3.8 if w > 4 else 3.0, mt))
    elif k == "double":
        b.fit(frame_buckle(w, 4.4, mt, double=True))
    elif k == "web":
        b.fit(web_buckle(w, mt))
    elif k == "us":
        b.fit(us_buckle(w))
    elif k:
        b.fit(plate_buckle(w, w * 1.35, mt, sign or (None if k in ("plain", "plate") else k), s.get("metal2"), disc=k != "plain"))
    if k in ("frame", "double"):                                # the loose end behind the buckle, held by a loop
        c = P[:, :2].mean(0)
        a = np.degrees(np.arctan2(P[:, 1], P[:, 0] - c[0]))
        ix = np.argsort(a)
        q = [np.array([np.interp(x, a[ix], P[ix, j]) for j in range(3)]) for x in np.linspace(-3, -24, 8)]
        o.lay(np.array(q), w - .1, m, .25, lift=.02, label="belt", taper=[(0, 1), (.85, 1), (1, .55)], tight=0, wear=False) if False else None
        b.fit(box(1.1, w + .55, .28, m, .06).move(0, 0, .12), -15)
        b.fit(join([cyl(.16, .05, 8, "plain #14100c").move(x, 0, .0) for x in (0, 2.4)]), 14 if P[0, 1] < 0 else 14)
    if s.get("eyelets"):
        for x in (18, 30, 42, 54, -18, -30, -42, -54):
            b.fit(join([lathe([(.34, 0), (.34, .07), (.2, .07), (.18, .0)], 10, "oldbronze #6a6448").move(0, y * w * .33, 0) for y in (1, 0, -1)]), x)
    if s.get("cross"):
        o.sling(-1, 80, Z(s.get("z", z)) + .1, s["cross"], m, thick=.28)
    return b


def cummerbund(o, mat_="cotton #8e2420", z="waist", height=11.0, folds=6, **kw):
    """the red waist sash of African and Indian regiments"""
    return o.sash(Z(z) + .1, height, mat_, folds=folds, depth=.45, **kw)


# ================================================================ the wardrobe
def B_(y=9.3, z=9.66, **k):
    """breast pocket"""
    return {**dict(at=(y, z), w=13.2, h=15.0, flap=5.4), **k}


def S_(a=47, z=7.45, **k):
    """skirt pocket"""
    return {**dict(at=("round", a, z), w=16.5, h=16.0, flap=6.2, swell=.9), **k}


HORN, STEEL_B, BLACK_B = dict(kind="hole4", r=1.0, mat="horn #3a2f24 rough=.4"), dict(kind="pebble", r=1.0), dict(kind="hole4", r=.85, mat="horn #1a1714 rough=.4")
SHORT = dict(split=None, hemline=True)                          # shirts and blouses
SHIRT = dict(label="shirt", mat="flannel #7d7350", hem=7.45, ease=dict(chest=2.6, waist=2.4, hip=1.6), arm=(1.7, 1.9, 1.5), full=(1.06, 1.06, 1.05), slack=(1.02, 1.07), belted=8.0, press=dict(blouse=1.6, width=4), split=None, hemline=False, lap=(-1.6, -1.6), seams=("side", "shoulder", "armhole", "sleeve", "yoke"),
             collar=dict(kind="fall", stand=3.0, fall=5.0, point=1.8, spread=.35, thick=.16, second=0), buttons=dict(kind="hole4", r=.62, mat="horn #7a6a4c rough=.4", n=6, z=(None, 8.3), y=0, hole=1.6), cuffs=dict(kind="band", h=6, button="hole4", r=.6), lapkw=dict(inner=3.6, thick=.14, second=2.4))
LONG = dict(label="greatcoat", mat="melton #6f6a58", hem=3.5, ease=dict(chest=3.2, waist=3.0, hip=3.4), straight=.55, flare=10, arm=(2.3, 2.4, 2.8), sleeve=.985, full=(1.04, 1.03, 1.12), slack=(1.01, 1.05), shoulder=1.3, neck=(8.4, 0), split=None,
            vents=[(-6, 6.9, 2.5), (180, 6.6, 1.5)], collar=dict(kind="fall", stand=4.4, fall=8.0, point=1.6, spread=1.4), cuffs=dict(kind="turn", h=13, out=.5, flare=.7), buttons=dict(kind="gs", r=1.35, n=5, z=(None, 7.1), y=0, hole=2.8), pockets=[S_(52, 7.35, w=18, h=0, flap=7, button=None)], press=dict(blouse=.5, gather=1.0))

TOPS.update({
    # ---- Britain and the empire
    "sd 1902": dict(mat="serge #6e6242", rifle=True, collar=dict(stand=3.7, fall=5.0, point=.9, hook=True), pockets=[B_(pleat="box", corner=.5, fcorner=.4), S_(h=0, flap=6.5, w=17, button=None)], straps=dict(width=5.0, length=11.5, end="point"), cuffs=None, buttons=dict(kind="gs", r=1.25, n=5, z=(None, 7.35))),
    "sd 1915": dict(like="sd 1902", rifle=False, pockets=[B_(corner=.5, fcorner=.4), S_(h=0, flap=6.5, w=17, button=None)]),
    "sd officer": dict(like="sd 1902", rifle=False, open=9.45, vee=5.5, lapels=dict(w=8.0), collar=dict(stand=3.0, fall=5.5, hook=False, reach=2.0, gap=0, away=2.5), buttons=dict(z=(9.35, 7.0), n=4), pockets=[B_(pleat="box", low="scallop", dip=1.0), S_(pouch=1.1, w=18, flap=7)], cuffs=dict(kind="turn", h=13, n=3), title=None),
    "bd 1937": dict(label="blouse", mat="serge #6a5b3c", hem=7.52, ease=dict(chest=3.0, waist=2.4, hip=1.7), arm=(2.0, 2.1, 1.5), full=(1.06, 1.05, 1.05), slack=(1.03, 1.08), belted=7.75, press=dict(width=6.4, blouse=2.4, gather=1.0, room=.2), split=None, hemline=False, waistband=True, lap=(-2.0, -2.0), lapkw=dict(second=4.0),
                    collar=dict(stand=3.4, fall=5.8, point=1.0, hook=True), pockets=[B_(8.9, 9.62, w=14, h=15.5, flap=5.6, pleat="box", corner=.6, fcorner=1.2, button=None)], straps=dict(width=5.2, length=12, end="point", button="hole4", bmat="horn #3b3020"), cuffs=dict(kind="band", h=6.5, button="hole4", bmat="horn #3b3020"), buttons=None, seams=("side", "shoulder", "armhole", "sleeve", "yoke")),
    "bd 1940": dict(like="bd 1937", pockets=[B_(8.9, 9.62, w=14, h=15.5, flap=5.6, corner=.6, fcorner=1.2, button="hole4", bmat="horn #3b3020 rough=.4")], buttons=dict(kind="hole4", r=.95, mat="horn #3b3020 rough=.4", n=5, z=(None, 8.2)), lapkw=dict(second=0)),
    "bd open": dict(like="bd 1940", open=9.75, vee=5.0, collar=dict(stand=2.8, fall=6.0, reach=1.5, gap=0, away=3.5, hook=False), lapels=dict(w=6.5, notch=.2), buttons=dict(z=(9.55, 8.2), n=4)),
    "denim gb": dict(like="bd 1940", mat="denim #8c8159", ease=dict(chest=3.8, waist=3.2, hip=2.0), stitch="#b8ad86"),
    "greatcoat gb 1902": dict(like0=LONG, mat="melton #6c6248", straps=dict(width=5.4, length=12), collar=dict(stand=4, fall=7)),
    "greatcoat gb 1939": dict(like0=LONG, mat="melton #675a3e", straps=dict(width=5.4, length=12), lap=(-9.0, -7.0), vents=[(-15, 6.9, 2.5), (180, 6.6, 1.5)], buttons=dict(y=(7.5, 5.8), n=4, z=(9.7, 7.1), hole=2.8)),
    "kd shirt": dict(like0=SHIRT, mat="drill #b59d6e", sleeve=.44, arm=(1.9, 2.4, 2.8), cuffs=dict(kind="roll", h=5), open=9.85, vee=4.2, collar=dict(stand=2.6, fall=6.0, reach=1.0, gap=0, away=4), pockets=[B_(9.0, 9.55, w=12.5, h=14, flap=5, pleat="box", low="point", dip=1.2, button="hole4", r=.6)], straps=dict(width=4.6, length=11.5, button="hole4", r=.65, end="point"), buttons=dict(z=(9.7, 8.3), n=4)),
    "jungle shirt": dict(like="kd shirt", mat="drill #56603f", sleeve=.94, arm=(1.8, 2.0, 1.6), cuffs=dict(kind="band", h=6, button="hole4", r=.6), collar=dict(stand=2.8, fall=5.6)),
    "kd tunic": dict(like="sd 1902", mat="drill #b0986a", rifle=False, pockets=[B_(pleat="box", low="point", dip=1.0)], cuffs=dict(kind="point", h=11, dip=5)),
    "indian shirt": dict(like0=SHIRT, label="tunic", mat="drill #a8915f", hem=5.35, flare=6, ease=dict(chest=2.6, waist=2.2, hip=2.6), belted="waist", press=dict(blouse=.8), vents=[(92, 6.3, 1.2), (-92, 6.3, 1.2)], hemline=True, placket=dict(z=(None, 8.5), n=3, kind="gs", r=.7), buttons=None, collar=dict(stand=3.2, fall=4.6, point=1.2),
                         pockets=[B_(9.2, 9.5, w=12.8, h=14, flap=5, pleat="box", low="point", dip=1.0, button="gs", r=.75)], straps=dict(width=4.8, length=11.5, r=.75)),
    "kar blouse": dict(like="indian shirt", hem=5.8, pockets=[], collar=dict(kind="stand", stand=1.6, thick=.16), mat="drill #ab9361"),
    "jersey": dict(label="shirt", mat="knit #26304a", hem=6.7, ease=dict(chest=1.6, waist=1.2, hip=1.2), split=None, lap=None, collar=dict(kind="stand", stand=1.4), buttons=None, belted=None, seams=("armhole",), hemline=False, cuffs=dict(kind="band", h=5, n=0)),
    # ---- France
    "capote 1915": dict(like0=LONG, mat="melton #89939d", hem=3.3, flare=12, turnback=dict(z=6.9, a=62), vents=[(180, 6.6, 1.5)], collar=dict(stand=4.0, fall=6.0, point=.8), buttons=dict(kind="flat", r=1.2, mat="paint #6f7a86 wear=.6", n=6, z=(None, 7.0)), pockets=[S_(50, 7.45, w=19, h=0, flap=8, button=None)], cuffs=dict(kind="turn", h=12)),
    "capote 1914": dict(like="capote 1915", mat="melton #3b435a", lap=(-9, -7), buttons=dict(kind="gs", mat="brass wear=.3 dirt=.4", y=(7.8, 5.8), n=6, z=(9.8, 7.0)), collar=dict(kind="stand", stand=5.5, slope=1.0)),
    "vareuse 1915": dict(mat="serge #8a949e", collar=dict(stand=4.2, fall=4.6, point=.5), pockets=[S_(48, 7.45, h=0, flap=6.5, w=16, button=None)], cuffs=dict(kind="hem"), buttons=dict(kind="flat", mat="paint #6f7a86 wear=.6", r=1.1, n=6, z=(None, 7.2))),
    "capote 1938": dict(like0=LONG, mat="melton #766c50", lap=(-9, -7), vents=[(-15, 6.9, 3), (180, 6.6, 1.5)], buttons=dict(y=(7.8, 6.0), n=3, z=(9.3, 7.2)), collar=dict(stand=4, fall=9, point=2.2)),
    "vareuse 1938": dict(mat="serge #7a6f50", collar=dict(stand=3.6, fall=5.4), pockets=[B_(h=0, w=12.5, flap=5.2, low="point", dip=1.0), S_(h=0, w=16, flap=6, low="point", dip=1.0)], buttons=dict(kind="gs", r=1.05, n=6, z=(None, 7.0)), straps=dict(width=4.6, length=11)),
    # ---- Germany, Austria-Hungary
    "german 1910": dict(mat="serge #757a6b", piping="broadcloth #8a2420", collar=dict(stand=4.0, fall=4.6, point=.4), pockets=[S_(46, 7.42, h=0, w=17.5, flap=6.5, turn=10, low="wave", dip=.8, button="gs", r=1.0)], straps=dict(width=4.6, length=11.5, end="point"), buttons=dict(kind="gs", r=1.05, n=8, z=(None, 6.85), mat="brass #a87a48 wear=.4 dirt=.4"),
                        cuffs=dict(kind="turn", h=11, out=.35, n=2), vents=[(180, 7.4, .8)], seams=("side", "shoulder", "armhole", "sleeve", "back", "back2")),
    "german 1915": dict(mat="serge #6c7265", collar=dict(stand=3.9, fall=5.6, point=.7), pockets=[S_(46, 7.45, w=17.5, h=0, flap=7, turn=9, button="pebble", r=1.0)], straps=dict(width=4.6, length=11.5, end="point", button="pebble", piping="broadcloth #d8d2c0"), lapkw=dict(second=4.2), buttons=None, cuffs=dict(kind="turn", h=12, out=.35)),
    "german 1936": dict(mat="serge #5d6656", collar=dict(stand=3.7, fall=5.8, point=1.3, mt="broadcloth #2f3f34"), pockets=[B_(pleat="box", low="scallop", dip=1.0, corner=1.8, button="pebble"), S_(47, 7.42, w=17, h=17, pleat="box", low="scallop", dip=1.0, corner=2.0, button="pebble")], straps=dict(width=4.6, length=11.8, end="round", button="pebble", mt="broadcloth #2f3f34"),
                        buttons=dict(kind="pebble", r=1.0, n=5, z=(None, 7.1)), cuffs=dict(kind="slit", n=2, button="pebble"), vents=[(180, 7.0, .6)]),
    "german 1943": dict(like="german 1936", mat="serge #666556", collar=dict(mt=None), pockets=[B_(corner=1.4, button="pebble"), S_(47, 7.42, w=17, h=16.5, corner=1.6, button="pebble")], straps=dict(mt="broadcloth #3d4a3a"), buttons=dict(n=6)),
    "greatcoat german 1915": dict(like0=LONG, mat="melton #7a7a72", collar=dict(stand=4.4, fall=8.5, point=1.5), buttons=dict(kind="pebble", r=1.2, n=6, z=(None, 7.0)), straps=dict(width=4.8, length=12, button="pebble")),
    "greatcoat german 1936": dict(like0=LONG, mat="melton #5f675a", lap=(-9, -7), vents=[(-15, 6.9, 2.5), (180, 6.9, 1.5)], collar=dict(stand=4.4, fall=9, point=2, mt="broadcloth #2f3f34"), buttons=dict(kind="pebble", r=1.2, y=(7.8, 5.8), n=6, z=(9.8, 6.9)), straps=dict(width=4.8, length=12, button="pebble", mt="broadcloth #2f3f34"), cuffs=dict(h=16)),
    "austrian 1908": dict(mat="serge #8995a1", collar=dict(kind="stand", stand=4.4, slope=.6), lapkw=dict(second=4.0), buttons=None, pockets=[B_(9.2, 9.6, h=14.5, low="scallop", dip=1.4, button=None, corner=1.8), S_(48, 7.45, w=17, h=16, low="scallop", dip=1.6, button=None, corner=1.8)], cuffs=dict(kind="hem", h=6)),
    "austrian 1915": dict(like="austrian 1908", mat="serge #7b8078", collar=dict(kind="fall", stand=3.8, fall=5.8, point=.8, slope=0)),
    "greatcoat austrian": dict(like0=LONG, mat="melton #87929d", lap=(-9, -7), vents=[(-15, 6.9, 2.5), (180, 6.6, 1.5)], buttons=dict(kind="gs", r=1.1, y=(7.6, 6), n=5, z=(9.7, 7.0), mat="oldbronze #7a6a4a")),
    # ---- Russia and the Soviet Union
    "gymnastyorka 1912": dict(like0=SHIRT, label="tunic", mat="drill #8f875b", hem=5.75, flare=5, ease=dict(chest=3.0, waist=2.6, hip=2.6), arm=(2.0, 2.0, 1.0), belted="waist", press=dict(blouse=1.0, gather=1.2), hemline=True, placket=dict(z=(None, 8.75), w=3.8, y=1.6, n=2), buttons=None, collar=dict(kind="stand", stand=4.0, gap=.1, thick=.2, second=0), straps=dict(width=5.4, length=12.5, button="gs", r=.7, end="point"),
                              seams=("side", "shoulder", "armhole", "sleeve"), cuffs=dict(kind="band", h=6, n=2, button="hole4", r=.55)),
    "gymnastyorka 1935": dict(like="gymnastyorka 1912", mat="drill #8c8458", collar=dict(kind="fall", stand=3.2, fall=4.8, point=1.0, spread=.3), straps=None, pockets=[B_(9.0, 9.45, w=12.8, h=14, flap=5, low="point", dip=1.0, button="star", r=.75, corner=1.5)], elbows=dict(w=13, h=20, corner=6.4), tabs=[dict(w=8.5, h=3.2, mt="broadcloth #8f2a24", shape="slant", x=.8, q=.9, edge="broadcloth #1c1a1a")]),
    "gymnastyorka 1943": dict(like="gymnastyorka 1912", mat="drill #8a8257", placket=dict(y=0, n=3, kind="star", r=.72, w=4.2), straps=dict(width=5.6, length=13.5, board=True, mt="broadcloth #8a8055", piping="broadcloth #8f2a24", button="star", r=.8, end="slant", sew="")),
    "shinel": dict(like0=LONG, mat="melton #827969", hem=2.75, flare=12, lap=(-11, -7), vents=[(-14, 6.6, 3), (180, 6.4, 1.5)], collar=dict(stand=4.2, fall=9.0, point=2.0, gap=.1), buttons=None, cuffs=dict(kind="turn", h=14, dip=5, out=.4), pockets=[S_(56, 7.2, w=18, h=0, flap=6.5, button=None, turn=20)], halfbelt=True, straps=dict(width=5.6, length=13.5, board=True, button="gs", end="slant", sew="")),
    "telogreika": dict(label="jacket", mat="padded #77734f", quilt=dict(width=4.6, depth=.85), hem=6.15, ease=dict(chest=2.8, waist=2.6, hip=2.8), arm=(2.0, 2.1, 1.6), straight=.7, flare=3, split=(6.6, 1.0), collar=dict(kind="stand", stand=4.2, thick=.6, gap=.3, sew=""), lap=(-2.6, -2.8), seams=("shoulder", "armhole"), buttons=dict(kind="hole4", r=1.05, mat="horn #26201a rough=.45", n=5, z=(None, 6.9), lift=.5),
                       pockets=[S_(48, 7.35, w=16, h=0, flap=0)], cuffs=dict(kind="band", h=4.5, n=1, button="hole4", r=.8), hemline=False, press=dict(blouse=.7, gather=.5), folds=dict(arms=.6, trunk=.5), belted="waist"),
    "polushubok": dict(label="jacket", mat="pelt #cfc3a6 dirt=.45", hem=5.0, ease=dict(chest=3.6, waist=3.2, hip=3.4), arm=(2.6, 2.6, 2.6), straight=.7, flare=7, sleeve=.97, shoulder=1.6, lap=(-9, -7.5), split=(6.8, 2), belted="waist", collar=dict(stand=4, fall=9.5, thick=1.0, spread=2, sew=""), buttons=dict(kind="toggle", r=1.0, n=0, z=(9.5, 7)), fur=dict(color="#cdbf9f", edges=("hem", "cuff"), collar=True, front=True), cuffs=None, seams=("side", "shoulder", "armhole", "sleeve", "back"),
                       straps=None, hemline=False, folds=dict(arms=.7, trunk=.7), hooks=4),
    "tulup": dict(like="polushubok", label="greatcoat", hem=1.9, flare=16, mat="pelt #a98d66 dirt=.5", ease=dict(chest=5, waist=5, hip=5), vents=[(-12, 6.6, 3)], split=None, collar=dict(fall=15, spread=3, back=3)),
    # ---- the Ottoman Empire and Turkey, Persia, Afghanistan
    "ottoman 1909": dict(mat="serge #7d7550", collar=dict(stand=3.8, fall=5.0, point=.8), pockets=[B_(h=0, w=12.8, flap=5.4, low="point", dip=1.1), S_(47, 7.42, h=0, w=16, flap=6.2, low="point", dip=1.1)], straps=dict(width=4.8, length=11.5, end="round"), buttons=dict(kind="gs", r=1.05, n=6, z=(None, 7.1)), cuffs=dict(kind="turn", h=11, out=.35)),
    "persian 1925": dict(like="ottoman 1909", mat="drill #8f8158", pockets=[B_(pleat="box", low="point", dip=1.0), S_(47, 7.42, low="point", dip=1.0)], cuffs=dict(kind="hem")),
    "afghan 1930": dict(like="german 1936", mat="serge #6d6b58", collar=dict(mt=None), straps=dict(mt=None, end="point", button="gs"), buttons=dict(kind="gs"), pockets=[B_(pleat="box", low="scallop", dip=1.0, button="gs"), S_(47, 7.42, w=17, h=17, low="scallop", dip=1.0, button="gs")]),
    # ---- Japan, China
    "type 45": dict(mat="serge #8c7a48", collar=dict(kind="stand", stand=4.4, slope=.4), pockets=[B_(9.0, 9.6, h=0, w=11.5, flap=5, button=None, fcorner=1.2)], straps=dict(width=4.2, length=11, end="square", board=True, mt="broadcloth #8f2420", button=None, sew=""), tabs=[dict(w=5.0, h=3.0, mt="broadcloth #8f2420", shape="swallow", x=.6, q=.7)], buttons=dict(kind="flat", r=1.0, mat="brass wear=.4 dirt=.4", n=5, z=(None, 7.35)), cuffs=dict(kind="hem", h=9), hem=6.35),
    "type 98": dict(mat="serge #7c7748", collar=dict(stand=3.6, fall=5.4, point=.7), pockets=[B_(9.1, 9.6, h=0, w=12, flap=5, fcorner=1.2, button="flat", bmat="brass #8a7a4a wear=.4"), S_(47, 7.4, h=0, w=15.5, flap=6, fcorner=1.4, button=None)], tabs=[dict(w=4.0, h=1.8, mt="broadcloth #8f2420", x=.8, q=1.0)], buttons=dict(kind="flat", r=1.0, mat="brass #8a7a4a wear=.4 dirt=.4", n=5, z=(None, 7.3)), cuffs=dict(kind="hem", h=5)),
    "kokumin": dict(like="type 98", mat="cotton #6d6a48", tabs=(), collar=dict(stand=3.0, fall=5.6), pockets=[B_(9.1, 9.6, w=12, h=14, button="hole4"), S_(47, 7.4, w=15.5, h=15, button="hole4")]),
    "new army 1905": dict(mat="serge #2f3850", collar=dict(kind="stand", stand=4.4), pockets=[], straps=dict(width=5, length=11.5, end="point"), buttons=dict(kind="gs", r=1.05, n=5, z=(None, 7.2)), piping="broadcloth #a3231d", cuffs=dict(kind="point", h=10, dip=5)),
    "nationalist": dict(mat="cotton #747b62", fabric="drill", collar=dict(stand=3.4, fall=5.0, thick=.2), pockets=[B_(9.1, 9.58, w=12.5, h=14, pleat="box", low="point", dip=1.0, button="hole4", r=.7), S_(47, 7.42, w=16, h=16, low="point", dip=1.0, button="hole4", r=.7)], tabs=[dict(w=5.0, h=2.8, mt="broadcloth #a3231d", shape="slant", x=.7, q=.9)], buttons=dict(kind="hole4", r=.85, mat="horn #4a4030", n=5, z=(None, 7.2)), cuffs=dict(kind="band", h=5)),
    "eighth route": dict(like="nationalist", mat="cotton #7a8489", tabs=(), badges=[dict(art="t_82747b62", w=7, h=4.4, t=.15, side=1)], pockets=[B_(9.1, 9.55, w=12.5, h=14, button="hole4", r=.7)], hem=6.0),
    "chinese padded": dict(like="telogreika", mat="padded #7b8286", quilt=dict(width=7.0, depth=.55), hem=5.6, lap=(-2.2, -2.4), collar=dict(kind="fall", stand=3.2, fall=5.0, thick=.4), buttons=dict(n=6, z=(None, 6.6), kind="hole4", r=.9), pockets=[B_(9.1, 9.5, w=13, h=0, flap=5, button=None)]),
    # ---- the United States
    "us tunic 1917": dict(mat="serge #6b5f3d", collar=dict(kind="stand", stand=4.4, slope=.5, hook=True), pockets=[B_(9.2, 9.6, w=13, h=15, low="point", dip=1.6, corner=1.2, r=.9), S_(47, 7.45, w=17.5, h=17.5, low="point", dip=1.8, corner=1.6, r=.9)], straps=dict(width=4.4, length=11.5, end="point", r=.8), buttons=dict(kind="gs", r=1.1, n=5, z=(None, 7.1), mat="oldbronze #54462a wear=.3"), cuffs=dict(kind="point", h=9, dip=5), hem=6.05, bmat="oldbronze #54462a wear=.3"),
    "us shirt 1916": dict(like0=SHIRT, mat="flannel #7a6e49", placket=dict(z=(None, 8.6), n=3, w=4.0), pockets=[B_(8.8, 9.5, w=12, h=14, flap=4.8, low="point", dip=1.2, button="hole4", r=.6)], buttons=None, elbows=dict(w=12, h=18, corner=5.9), collar=dict(stand=3.2, fall=5.8, point=1.6)),
    "us shirt 1883": dict(like0=SHIRT, mat="flannel #33405e", placket=dict(z=(None, 8.6), n=3, w=4.0), pockets=[B_(8.8, 9.45, w=12, h=14, flap=0)], buttons=None, collar=dict(stand=2.8, fall=6.0, point=1.6, gap=1.0)),
    "us canvas 1898": dict(label="jacket", mat="duck #9c7f54", hem=6.25, ease=dict(chest=2.8, waist=2.6, hip=2.6), straight=.6, collar=dict(stand=3.0, fall=6.0, point=1.2, gap=.8), pockets=[B_(9.2, 9.55, w=13, h=14.5, flap=5, corner=1.2, r=.8)], buttons=dict(kind="gs", r=.95, n=5, z=(None, 7.0), mat="brass wear=.4 dirt=.5"), belted=None, cuffs=dict(kind="hem", h=4), straps=None),
    "us tunic 1898 blue": dict(mat="flannel #252b3f", belted=None, straight=.6, collar=dict(stand=2.8, fall=5.6, gap=.6), pockets=[], buttons=dict(kind="gs", r=1.0, n=5, z=(None, 7.2)), cuffs=None),
    "m41": dict(label="jacket", mat="poplin #a0966c", fabric="drill", hem=6.75, ease=dict(chest=3.0, waist=2.8, hip=2.4), straight=.6, flare=1, belted=None, split=(7.0, .8), arm=(1.9, 2.0, 1.7), collar=dict(stand=2.8, fall=6.6, point=1.8, gap=.4, spread=.8), lap=(-2.6, -2.6), pockets=[dict(slash=True, at=("round", 44, 7.75), w=16, turn=62)], straps=dict(width=4.6, length=12, button="hole4", r=.8, bmat="horn #6a5a3a", end="point"),
                buttons=dict(kind="hole4", r=.85, mat="horn #6a5a3a rough=.4", n=7, z=(None, 6.98)), cuffs=dict(kind="tab", button="hole4", bmat="horn #6a5a3a"), seams=("side", "shoulder", "armhole", "sleeve", "back2"), action=True),
    "m41 open": dict(like="m41", open=9.3, vee=5.0, lapels=dict(w=7.5, notch=.2, mt="flannel #8a8160"), collar=dict(reach=1.5, gap=0, away=4), buttons=dict(z=(9.15, 6.98), n=6)),
    "m43": dict(label="jacket", mat="poplin #585d3f", fabric="drill", hem=5.75, ease=dict(chest=3.4, waist=3.0, hip=3.2), straight=.5, flare=3, belted="waist", press=dict(width=2, blouse=.8, gather=.7, room=1.2), split=(6.6, 1.2), arm=(2.1, 2.2, 1.9), collar=dict(stand=3.0, fall=7.0, point=1.6), lapkw=dict(second=4.2), buttons=None, pockets=[B_(9.4, 9.5, w=15.5, h=17, flap=6, button=None, corner=1.0, pouch=.4), S_(48, 7.5, w=18.5, h=19, flap=6.5, button=None, corner=1.0, pouch=.5)],
                straps=dict(width=4.8, length=12, button="hole4", bmat="horn #3c3a28"), cuffs=dict(kind="band", h=5, button="hole4", bmat="horn #3c3a28")),
    "m37 shirt": dict(like0=SHIRT, mat="flannel #7b6e4a", pockets=[B_(8.8, 9.5, w=12.2, h=14, flap=5, cut="clip", corner=1.6, fcorner=1.6, button="hole4", r=.6)]),
    "m37 shirt open": dict(like="m37 shirt", open=9.8, vee=4.0, collar=dict(reach=1.0, gap=0, fall=5.6, away=4), buttons=dict(z=(9.65, 8.3), n=4)),
    "hbt": dict(label="jacket", mat="hbt #76805c", hem=6.35, ease=dict(chest=3.4, waist=3.2, hip=3.0), arm=(2.0, 2.1, 1.9), belted=None, straight=.6, collar=dict(stand=2.8, fall=6.6, point=1.8, gap=.6), pockets=[B_(9.4, 9.4, w=16, h=18, flap=6, button="snap", corner=.8, pleat="inverted")], buttons=dict(kind="snap", r=.85, n=5, z=(None, 7.0)), cuffs=dict(kind="band", h=5.5, button="snap")),
    "mackinaw": dict(label="coat", mat="duck #93885c", hem=5.6, ease=dict(chest=4.0, waist=3.6, hip=3.6), arm=(2.6, 2.6, 2.6), straight=.6, flare=4, shoulder=1.4, lap=(-9, -8), split=(6.8, 2), belted="waist", collar=dict(stand=4.0, fall=10.0, point=1.0, spread=1.6, mt="melton #75683f", back=1), buttons=dict(kind="hole4", r=1.25, mat="horn #4a3a22 rough=.4", y=(7.8, 6.4), n=3, z=(9.6, 7.0)), pockets=[S_(48, 7.45, w=18, h=18, flap=7, button=None)], clothbelt=True, cuffs=dict(kind="tab", button="hole4")),
    "parka": dict(label="coat", mat="poplin #6e6f4e", fabric="drill", hem=4.9, ease=dict(chest=5.0, waist=4.6, hip=4.6), arm=(3.0, 3.0, 2.8), straight=.8, flare=6, shoulder=2.0, belted=None, split=(6.2, 2), lap=(-3, -3), lapkw=dict(second=4.2), buttons=dict(kind="snap", r=.9, n=6, z=(None, 6.4)), pockets=[S_(46, 7.6, w=19, h=20, flap=7, button="snap")], collar=dict(stand=4, fall=11, back=9, thick=.5, spread=3.0, point=0), fur=dict(collar="edge", color="#b09a7a"), cuffs=dict(kind="band", h=5)),
    "greatcoat us 1939": dict(like0=LONG, mat="melton #66583a", lap=(-9, -7), vents=[(-15, 6.9, 2.5), (180, 6.6, 1.5)], buttons=dict(y=(7.6, 6.0), n=3, z=(9.6, 7.3)), collar=dict(stand=4, fall=9, point=2.5), straps=dict(width=4.8, length=12), belted=None),
    # ---- Spain and Latin America
    "mono": dict(label="overall", mat="cotton #3a4963", fabric="drill", hem=7.7, ease=dict(chest=3.4, waist=3.0, hip=2.4), arm=(2.0, 2.2, 2.0), full=(1.06, 1.05, 1.05), belted=7.95, press=dict(width=4, blouse=1.8), split=None, hemline=False, lap=(-2, -2), collar=dict(stand=2.6, fall=6.4, point=1.8, gap=.8), pockets=[B_(9.0, 9.45, w=13, h=14.5, flap=5, button="hole4", r=.8)], buttons=dict(kind="hole4", r=.85, mat="horn #1d2026", n=5, z=(None, 8.2)), cuffs=dict(kind="band", h=5), seams=("side", "shoulder", "armhole", "sleeve", "back")),
    "guerrera": dict(mat="serge #84784d", collar=dict(stand=3.6, fall=5.6), pockets=[B_(low="point", dip=1.2, pleat="box", button="gs"), S_(low="point", dip=1.2, button="gs")], buttons=dict(kind="gs", r=1.05, n=6, z=(None, 7.0)), straps=dict(width=4.4, length=11.5, end="round"), cuffs=dict(kind="turn", h=10, out=.3)),
    "mexican 1910": dict(mat="drill #a3916a", collar=dict(kind="stand", stand=4.2), pockets=[B_(h=0, w=12.5, flap=5, low="point", dip=1.0)], straps=dict(width=4.6, length=11.5), buttons=dict(kind="gs", r=1.0, n=6, z=(None, 7.0)), piping=None, cuffs=dict(kind="point", h=9, dip=5)),
    "peru 1941": dict(like="guerrera", mat="serge #8a7c55"), "colombia 1930": dict(like="guerrera", mat="drill #9a8a60"),
    "chile 1930": dict(like="german 1910", mat="serge #767c6c", piping=None, collar=dict(kind="stand", stand=4.6, slope=.4), straps=dict(piping="broadcloth #a3231d"), pockets=[B_(low="point", dip=1.0, h=0, w=12.8), S_(47, 7.42, h=0, w=17, flap=6.5, low="point", dip=1.0)], buttons=dict(n=6)),
    "brazil 1932": dict(like="guerrera", mat="drill #96895f", collar=dict(stand=3.4, fall=5.6)),
    "feb 1944": dict(like="bd 1940", mat="serge #67684a", pockets=[B_(8.9, 9.62, w=14, h=15.5, flap=5.6, pleat="box", low="point", dip=1.0, button="hole4")], badges=[dict(art="cobra", w=5.4, h=7, t=.13, side=1)]),
    # ---- Africa
    "force publique": dict(mat="drill #a8915f", collar=dict(stand=3.4, fall=5.0), pockets=[B_(low="point", dip=1.0)], straps=dict(width=4.6, length=11.5), buttons=dict(kind="gs", r=1.0, n=6, z=(None, 7.0)), cuffs=dict(kind="hem")),
    "force publique blue": dict(mat="serge #2c3552", hem=6.1, collar=dict(kind="stand", stand=3.2), piping="broadcloth #a3231d", pockets=[], buttons=dict(kind="gs", r=.95, n=6, z=(None, 7.2)), cuffs=dict(kind="point", h=9, dip=5), straps=None),
    "zabagna": dict(like="guerrera", mat="serge #8a7b52", collar=dict(stand=4.0, fall=5.0), tabs=[dict(w=5.4, h=3.2, mt="broadcloth #2f6a3c", x=.7, q=.8)]),
    # ---- police, workers, townspeople
    "tribal police": dict(label="coat", mat="broadcloth #252b3e", belted=None, straight=.5, ease=dict(chest=2.2, waist=2.4, hip=2.6), collar=dict(stand=2.8, fall=5.4, gap=.4), pockets=[], buttons=dict(kind="gs", r=1.05, n=5, z=(None, 7.4)), cuffs=dict(kind="hem", h=9), hem=6.15),
    "suit jacket": dict(label="jacket", mat="tweed #5c5348", hem=6.05, ease=dict(chest=2.4, waist=2.4, hip=2.4), straight=.4, flare=2, belted=None, open=8.55, vee=7.0, shoulder=1.2, split=(7.4, 5), lap=(-2.0, -2.0), collar=dict(stand=2.6, fall=4.8, reach=3.0, gap=0, point=.2, away=1.5, spread=.4, sew=""), lapels=dict(w=7.6, sew=""), buttons=dict(kind="hole4", r=.95, mat="horn #2c241c rough=.4", n=3, z=(8.45, 7.45)), pockets=[S_(48, 7.3, h=0, w=15, flap=5.2, button=None), dict(slash=True, at=(9, 9.35), w=10, turn=-8, both=False, welt=2.2)], cuffs=dict(kind="slit", n=2, button="hole4", r=.6), hemline=False),
    "suit jacket apart": dict(like="suit jacket", open=None, apart=(6, 13), vee=7.0, split=None, lapels=None, collar=dict(reach=0, fall=5.5), buttons=dict(n=0)),
    "work jacket": dict(label="jacket", mat="drill #34486a", hem=6.3, belted=None, straight=.7, ease=dict(chest=3.0, waist=3.0, hip=3.0), collar=dict(stand=2.8, fall=6.0, gap=.5, point=1.4), pockets=[B_(-9.0, 9.5, w=12, h=13.5, flap=0, both=False), S_(47, 7.5, w=17, h=17, flap=0)], buttons=dict(kind="hole4", r=.9, mat="horn #22242a rough=.4", n=5, z=(None, 7.0)), cuffs=dict(kind="hem", h=4)),
    "railway jacket": dict(like="work jacket", mat="broadcloth #262c3a", buttons=dict(kind="gs", r=1.0), pockets=[B_(9.2, 9.6, h=0, w=12, flap=5, button="gs"), S_(47, 7.42, h=0, w=16, flap=6)]),
    "leather jacket": dict(label="jacket", mat="leather #3d2617 wear=.6 rough=.5", fabric="leather", hem=6.9, belted=None, straight=.6, ease=dict(chest=3.0, waist=2.6, hip=2.2), arm=(2.0, 2.0, 1.9), open=9.4, vee=5.5, collar=dict(stand=3.0, fall=7.5, reach=2.0, gap=0, point=1.5, away=4), lapels=dict(w=8), buttons=dict(kind="leather", r=1.2, n=4, z=(9.25, 7.3), mat="leather #2c1a10"), pockets=[dict(slash=True, at=("round", 45, 7.6), w=15, turn=60)], split=(7.2, 1.5), cuffs=dict(kind="hem"), hemline=True, folds=dict(arms=1.2, trunk=1.1)),
    "trench coat": dict(like0=LONG, mat="poplin #a08c63", fabric="drill", lap=(-10, -8), vents=[(-16, 6.9, 3), (180, 6.2, 1.5)], open=9.7, vee=5, collar=dict(stand=3.6, fall=8.5, reach=2, gap=0, point=2, away=4), lapels=dict(w=9), buttons=dict(kind="leather", y=(8, 7), n=3, z=(9.2, 7.3)), straps=dict(width=4.6, length=12, button="leather"), clothbelt=True, cuffs=dict(kind="tab", button="leather")),
    "overcoat": dict(like0=LONG, mat="melton #3f3b36", belted=None, hem=3.9, open=9.0, vee=6.5, collar=dict(stand=3.4, fall=7, reach=2.6, gap=0, away=2), lapels=dict(w=9), buttons=dict(kind="hole4", r=1.3, mat="horn #1c1814 rough=.4", n=3, z=(8.9, 7.3)), cuffs=dict(kind="slit", n=2, button="hole4", r=.8)),
    "shirt": dict(like0=SHIRT, mat="cotton #cfc6b2", fabric="poplin"), "shirt open": dict(like="shirt", open=9.75, vee=4.5, collar=dict(reach=1.0, gap=0, fall=5.6, away=4), buttons=dict(z=(9.6, 8.3), n=4)), "shirt rolled": dict(like="shirt open", sleeve=.52, arm=(1.9, 2.2, 1.8), cuffs=dict(kind="roll", h=5)),
    "collarless shirt": dict(like="shirt", collar=dict(kind="stand", stand=1.7, gap=.6, thick=.16), placket=dict(z=(None, 8.6), n=3, w=3.6), buttons=None),
    "peasant shirt": dict(like="shirt", mat="cotton #d9d2c0", hem=6.0, belted=None, press=None, straight=.8, flare=4, collar=dict(kind="stand", stand=2.0, gap=.8, thick=.16), placket=dict(z=(None, 8.9), n=2, w=3.4), buttons=None, hemline=True, cuffs=dict(kind="band", h=4)),
    "sweater": dict(label="shirt", mat="knit #5d5648", hem=6.75, ease=dict(chest=1.8, waist=1.6, hip=1.2), neck=(8.2, 0), belted=None, split=None, lap=None, collar=dict(kind="stand", stand=2.0, thick=.45, sew=""), buttons=None, cuffs=dict(kind="band", h=6, n=0), hemline=False, seams=("armhole",)),
    "waistcoat": dict(label="waistcoat", mat="tweed #3f3a34", hem=7.35, sleeve=None, ease=dict(chest=1.4, waist=1.0, hip=1.4), open=9.0, vee=5.5, split=(7.6, 5), belted=None, collar=None, lap=(-1.6, -1.6), seams=("side", "shoulder", "back"), buttons=dict(kind="hole4", r=.7, mat="horn #1d1915 rough=.4", n=5, z=(8.9, 7.65)), cuffs=None, pockets=[dict(slash=True, at=(8.5, 8.05), w=9, turn=6, welt=1.8)], hemline=False),
})


def flatten(T):
    """like0 (a dict) becomes part of the entry itself"""
    for k, v in T.items():
        if "like0" in v:
            T[k] = merge(copy.deepcopy(v.pop("like0")), v)


flatten(TOPS)
LEGS.update({
    "sd trousers": dict(mat="serge #6e6242"), "sd puttees": dict(mat="serge #6e6242", into=44),
    "bd trousers": dict(mat="serge #6a5b3c", ease={0: 2.4, .25: 3.0, .5: 2.8, .75: 2.6, 1: 2.0}, into=21, blouse=1.2, seen=False, pockets=[dict(at=("leg", .33, 28), w=17, h=22, flap=6, button="hole4", bmat="horn #3b3020 rough=.4", both=False, corner=.6)]),
    "kd shorts": dict(mat="drill #b59d6e", length=.42, ease={0: 2.2, .2: 3.2, .42: 4.8}, full=(1.03, 1.06), slack=.985, seen=True, seams=("out",), folds=dict(legs=.5, end=1.2), sim=dict(pins=("waist",))), "bombay bloomers": dict(like="kd shorts", length=.47, ease={0: 2.6, .2: 4.4, .47: 7.0}, turnup=5),
    "kd trousers": dict(mat="drill #b0986a", seen=True, into=21), "jungle trousers": dict(mat="drill #56603f", seen=True, into=21, ease={0: 2.4, .25: 3.0, .5: 2.8, 1: 2.4}, pockets=[dict(at=("leg", .33, 28), w=17, h=21, flap=6, button="hole4", both=False)]),
    "breeches": dict(mat="serge #6e6242", into=44, wings=5.0, ease={0: 2.0, .25: 2.6, .45: 1.2, .5: .9}), "breeches us": dict(mat="serge #6b5f3d", into=34, wings=3.4, ease={0: 2.0, .25: 2.6, .45: 1.3, .5: 1.0}, seen=False), "jodhpurs": dict(mat="drill #a8915f", wings=6, ease={0: 2, .25: 3, .45: 1, .6: .7, 1: .8}),
    "pantalons": dict(mat="drill #a8915f", into=42, ease={0: 2.6, .25: 3.4, .5: 2.6}, blouse=1.6), "french 1914": dict(mat="serge #8a949e", into=43, wings=2.4, ease={0: 2.2, .25: 2.8, .48: 1.8}, stripe=(.7, "broadcloth #c9a53a")), "golf 1938": dict(mat="serge #7a6f50", into=42, ease={0: 2.6, .25: 4.0, .5: 5.0}, blouse=2.6),
    "german 1910": dict(mat="serge #72766c", into=34, stripe=(.4, "broadcloth #8a2420")), "german 1915": dict(mat="serge #686c64", into=34), "stormtrooper": dict(mat="serge #6c7265", into=43, wings=1.6, knees=dict(mt="leather #5a3c24 wear=.6", w=18, h=25)), "german 1936": dict(mat="serge #5f655c", into=34),
    "austrian 1908": dict(mat="serge #8995a1", into=21, ease={0: 2.0, .25: 2.6, .5: 2.4, .8: 1.6}), "austrian mountain": dict(mat="serge #8995a1", into=43, ease={0: 2.4, .25: 3.6, .5: 3.4}, blouse=2.2),
    "sharovary": dict(mat="drill #8b8359", into=35, wings=4.0, ease={0: 2.4, .25: 3.4, .45: 1.8, .5: 1.4}), "soviet 1935": dict(like="sharovary", mat="drill #857d54", knees=dict(w=18, h=26, corner=8.8)), "vatnye": dict(mat="padded #77734f", quilt=dict(width=5.0, depth=.8), into=33, ease={0: 2.6, .25: 2.8, .5: 2.2}, folds=dict(legs=.6)),
    "ottoman 1909": dict(mat="serge #7d7550", into=43, wings=2.5, ease={0: 2.6, .25: 3.2, .48: 1.8}), "japanese 1912": dict(mat="serge #8c7a48", into=43, wings=2.2, ease={0: 2.2, .25: 2.6, .48: 1.4}), "japanese 1938": dict(like="japanese 1912", mat="serge #7c7748"),
    "chinese": dict(mat="cotton #747b62", fabric="drill", into=42, ease={0: 2.6, .25: 3.0, .5: 2.4}), "chinese padded": dict(mat="padded #7b8286", quilt=dict(width=7.0, depth=.5), into=40, ease={0: 2.6, .25: 2.8, .5: 2.6}, folds=dict(legs=.7)),
    "us canvas 1898": dict(mat="duck #9c7f54", into=36, ease={0: 2.0, .25: 2.6, .5: 2.0}, seen=True), "us sky blue": dict(mat="serge #7486a0", ease={0: 1.8, .25: 2.2, .5: 2.0, 1: 2.2}, seen=True), "us wool": dict(mat="serge #6d6040", seen=True, into=27, ease={0: 2.0, .25: 2.6, .5: 2.4, .75: 2.2}), "m43 trousers": dict(mat="poplin #585d3f", fabric="drill", seen=False, into=26, ease={0: 2.6, .25: 3.2, .5: 3.0}, blouse=1.6),
    "cargo": dict(like="m43 trousers", pockets=[dict(at=("leg", .30, 80), w=19, h=22, flap=6.5, button="snap", pouch=1.4, corner=.8)]), "hbt": dict(mat="hbt #76805c", seen=True, into=27, ease={0: 2.4, .25: 3.0, .5: 2.8}, pockets=[dict(at=("leg", .30, 80), w=18, h=20, flap=6, button="snap", pouch=.8)]),
    "mono": dict(label="overall", mat="cotton #3a4963", fabric="drill", ease={0: 2.6, .25: 3.0, .5: 2.8, 1: 3.0}, seen=False), "suit trousers": dict(mat="flannel #55504a", fabric="serge", seen=True, turnup=4.0, crease=True, length=.985), "work trousers": dict(mat="drill #3b4454", seen=True, knees=None), "corduroys": dict(mat="cord #6b5236", seen=True, length=.98),
    "dungarees": dict(label="overall", mat="denim #36486a", waist=8.35, seen=True, stitch="#c79a4a", ease={0: 3.0, .25: 3.2, .5: 3.0, 1: 3.4}, turnup=4), "jeans": dict(mat="denim #35466a", seen=True, stitch="#c79a4a", ease={0: 1.6, .25: 1.8, .5: 1.8, 1: 2.4}), "peasant": dict(mat="cotton #d6cfbd", fabric="cotton", ease={0: 2.8, .25: 3.4, .5: 3.4, 1: 3.6}, seen=True, length=.93), "cords into boots": dict(like="corduroys", into=34),
})


# ================================================================ whole men
def blanket(o, mt="blanket #7a6a4c dirt=.4", side=1, r=4.6, low=-70, z=7.3, ties=5, tie="leather #4a2f1c"):
    """rolled blanket over one shoulder (side 1 left), its ends tied together at the other hip"""
    q, P, N = o.sling(side, low, z, 3.0, "leather", over=1.0, label="_roll")
    o.layers = [l for l in o.layers if l["label"] != "_roll"]
    k = np.abs(P[:, 2] - z).argmin()
    P = np.roll(P, -k, 0)
    a = max(3, len(P) // 40)
    g = o.bundle(P[a:-a], fab(mt), r=r, folds=4, lift=.1, label="blanket", flat=.86, seed=3)
    L = P[a:-a]
    for i in np.linspace(.03, .97, ties):                       # straps round the roll
        j = int(i * (len(L) - 1))
        c = g.v[np.linalg.norm(g.v - L[j], axis=1).argsort()[:60]].mean(0)
        t = unit(L[min(j + 2, len(L) - 1)] - L[max(j - 2, 0)])
        u = unit(np.cross(t, (.3, .2, 1.0)))
        w = np.cross(t, u)
        an = np.linspace(0, 2 * np.pi, 22, endpoint=False)
        b = tube(c + (np.cos(an)[:, None] * u + np.sin(an)[:, None] * w) * r * 1.0 * CM, .55 * CM, 6, tie, closed=True, caps=False, ry=.2 * CM)
        b.w = o.weights(b, np.tile(c, (len(b.v), 1))).w
        o.layer(b, "blanket", None, False, grow=False)
    return g


def vest(o, mt="tweed #3f3a34", z=("waist", 9.95), v=9.35, n=5, button_=dict(kind="hole4", r=.7, mt="horn #1d1915 rough=.4"), hem=2.5):
    """a waistcoat below an open jacket (no simulation)"""
    m = fab(mt)
    c = o.tight("waistcoat", m, "trunk", z=(Z(z[0]) - hem * CM, z[1]), thick=.24, lift=.3, cover=True)
    c.hem, c.spec, c.straps = Z(z[0]) - hem * CM, dict(sleeve=None, open=None), {}
    zz = np.linspace(v, c.hem + .12, n)
    lap(o, c, (-1.5, -1.5), (z[1] - .05, c.hem + .03), inner=3.6)
    buttons(o, c, o.front(c, 0 * zz, zz), **button_)
    return c


def _step(o, fn, table, x, look, pre=None):
    if x is None:
        return None
    n, kw = (x, {}) if isinstance(x, str) else (x[0], dict(x[1])) if isinstance(x, tuple) else (x["name"], {k: v for k, v in x.items() if k != "name"})
    return fn(o, n, **{**(look if table is not BELTS else {}), **kw})


def wear(o, name="tommy", look=None, **over):
    """a whole outfit from SETS (or for a unit: "BRITAIN_IN"). look=dict(mud=.5, wear=.6, dirt=.4, sweat=.3, dust=.3, fade=.6) for all its cloth;
    parts: under (shirt front and tie), shirt (tucked in), legs, vest, top, belt, extras. Each may be replaced or changed: wear(o, "tommy", top=dict(chevrons=dict(n=2)), belt=None).
    Returns a dict with the Cloth objects under these names, "feet" (for limbs.shoe / Soldier.shoes) and "hat" (name, options)"""
    o = o.o if hasattr(o, "o") else o
    s = copy.deepcopy(spec(SETS, UNITS.get(name, name)))
    for k, v in over.items():
        a = s.get(k)
        if isinstance(v, dict) and k not in ("feet",) and a is not None and "name" not in v:
            a = dict(name=a) if isinstance(a, str) else dict(a[1], name=a[0]) if isinstance(a, tuple) else a
            s[k] = merge(a, v)
        else:
            s[k] = v
    look = {**s.get("look", {}), **(look or {})}
    r = dict(feet=s.get("feet"), hat=s.get("hat"), name=name)
    if s.get("under"):
        r["under"] = shirtfront(o, **s["under"])
    r["shirt"] = _step(o, top, TOPS, s.get("shirt"), look)
    if s.get("vest"):
        r["vest"] = vest(o, **s["vest"])
    r["legs"] = _step(o, legs, LEGS, s.get("legs"), look)
    r["top"] = _step(o, top, TOPS, s.get("top"), look)
    r["main"] = r["top"] or r["shirt"]
    r["belt"] = _step(o, belt, BELTS, s.get("belt"), look)
    for x in s.get("extras", ()):
        fn, kw = (x, {}) if isinstance(x, str) else x
        f = globals().get(fn)
        r[fn] = f(o, **kw) if f else getattr(o, fn)(**kw)
    return r


def soldier(s, name, look=None, shoes=True, hat=True, **over):
    """wear() for a Soldier of soldier.py: also puts on the shoes and the hat of the set"""
    r = wear(s.o, name, look, **over)
    if shoes:
        k = dict(r["feet"] or dict(kind="bare", dirt=.4))
        s.shoes(k.pop("kind"), k.pop("color", None), **k)
    if hat and r["hat"]:
        n, k = (r["hat"], {}) if isinstance(r["hat"], str) else (r["hat"][0], dict(r["hat"][1]))
        if n.startswith("headgear "):                           # the name also exists in hats.py
            from . import headgear
            f = s.P.face
            s.hat(headgear.make(n[9:], fit=(f.get("width", 1), f.get("depth", 1)), **k))
        else:
            s.hat(n, **k)
    return r


def _feet(kind="ammunition boot", over_=None, color=None, **k):
    f = dict(kind=kind, **({"color": color} if color else {}), **k)
    if over_:
        f["legs"] = dict(kind=over_[0], **({"color": over_[1]} if len(over_) > 1 else {}))
    return f


F_ = _feet
KD_HOSE = F_("ammunition boot", ("anklets", "#a3946a"))
SETS.update({
    # Britain and the empire
    "tommy": dict(legs="sd puttees", top="sd 1902", belt="gb 1908", feet=F_(over_=("puttees", "#766a47")), hat="brodie ww1"), "tommy 1915": dict(like="tommy", top="sd 1915"), "tommy winter": dict(like="tommy", top="greatcoat gb 1902"),
    "vickers crew": dict(like="tommy", top=("sd 1902", dict(chevrons=dict(n=1)))), "bd infantry": dict(legs="bd trousers", top="bd 1940", belt="gb 1937", feet=F_(over_=("anklets", "#8c8160")), hat="brodie net"),
    "home guard": dict(legs=("bd trousers", dict(mat="denim #8c8159")), top=("denim gb", dict(armband=dict(art="HOME GUARD", mt="linen #8f8562"))), belt="gb 1937", feet=F_(over_=("anklets", "#4a2f1c")), hat="field service cap"), "piat team": dict(like="bd infantry", top="bd 1937"),
    "kd infantry": dict(shirt="kd shirt", legs="kd shorts", belt="gb 1937", feet=F_(over_=("puttees", "#a3946a")), hat="brodie desert"), "jungle green": dict(shirt="jungle shirt", legs="jungle trousers", belt=("gb 1937", dict(color="#6f7450")), feet=F_(over_=("anklets", "#6f7450")), hat="slouch hat"),
    "waff": dict(top=("kar blouse", dict(belted="waist")), legs="kd shorts", belt="gb 1908", feet=None, hat=("headgear pillbox", dict(color="wool #8e2420")), extras=[("cummerbund", dict(mat_="wool #8e2420"))]), "gold coast": dict(like="waff"), "kar": dict(like="waff", feet=F_(over_=("puttees", "#3a4258")), hat="fez_askari", extras=[]),
    "indian rifleman": dict(top="indian shirt", legs="pantalons", belt="gb 1908", feet=F_(over_=("puttees", "#8d7c52")), hat=("pathan", dict(color="cotton #a8935f"))), "sikh gunner": dict(like="indian rifleman", legs="kd shorts", hat="sikh_army"), "maratha": dict(like="kd infantry", hat="slouch hat"),
    "native military corps": dict(shirt="kd shirt", legs=("kd trousers", dict(into=None)), belt="gb 1908", feet=F_(), hat="wolseley helmet"), "south africa": dict(like="kd infantry", hat="wolseley helmet"), "maori battalion": dict(like="kd infantry", hat="brodie desert"),
    "maori pioneer": dict(like="tommy", hat="campaign hat"), "bengalee": dict(like="indian rifleman", top="kd tunic", hat="field service cap"), "khaksar": dict(shirt=("kd shirt", dict(sleeve=.94, cuffs=dict(kind="band"), armband=dict(mt="cotton #a3231d", h=8))), legs=("kd trousers", dict(into=None)), belt="gb 1908", feet=F_("ankle boot"), hat=None),
    # France
    "poilu": dict(legs="french 1914", top="capote 1915", belt="french 1903", feet=F_(over_=("puttees", "#7f8ea0")), hat="adrian"), "poilu 1914": dict(legs=("french 1914", dict(mat="serge #a02c26", stripe=None, wings=0, into=20)), top="capote 1914", belt="french 1845", feet=F_(), hat="kepi french 1914"),
    "hotchkiss crew": dict(like="poilu", top="vareuse 1915"), "canon de 25": dict(legs="golf 1938", top="vareuse 1938", belt="french 1903", feet=F_(over_=("puttees", "#7a6f50")), hat="adrian khaki"), "capote 1938": dict(like="canon de 25", top="capote 1938"),
    "maquis": dict(shirt="sweater", legs="corduroys", top=("suit jacket apart", dict(armband=dict(art="ffi"))), belt="trouser", feet=F_("ankle boot"), hat="beret basque"), "maquis shirt": dict(shirt="shirt rolled", legs="work trousers", belt="latin", feet=F_("ankle boot"), hat="beret basque", extras=["braces"]),
    # Spain
    "spanish infantry": dict(legs=("pantalons", dict(mat="serge #84784d")), top="guerrera", belt="spanish", feet=F_(over_=("puttees", "#84784d")), hat="gorrillo", extras=[("blanket", dict(mt="blanket #6b5640"))]), "spanish gunner": dict(like="spanish infantry", extras=[], hat="stahlhelm m35"),
    "miliciano": dict(shirt="mono", legs="mono", belt="spanish", feet=F_("espadrille"), hat="gorrillo", extras=[("neckcloth", dict(mat="cotton #9a1f1c"))]), "miliciano leather": dict(shirt="shirt open", legs="corduroys", top="leather jacket", belt="spanish", feet=F_("ankle boot"), hat="beret basque"),
    # Germany, Austria-Hungary
    "stormtrooper": dict(legs="stormtrooper", top=("german 1915", dict(elbows=dict(w=14, h=20, mt="leather #5a3c24 wear=.6"))), belt="german 1895", feet=F_(over_=("puttees", "#6c6a5a")), hat="stahlhelm m16 camo", look=dict(mud=.5, wear=.45)), "german 1910": dict(legs="german 1910", top="german 1910", belt="german 1895", feet=F_("jackboot"), hat="pickelhaube cover"),
    "german 1915": dict(legs="german 1915", top="german 1915", belt="german 1895", feet=F_("jackboot"), hat="stahlhelm m16"), "landsturm": dict(like="german 1910", hat="oilcloth cap"), "german winter 1915": dict(like="german 1915", top="greatcoat german 1915"),
    "landser": dict(legs="german 1936", top="german 1936", belt="german", feet=F_("jackboot"), hat="stahlhelm m35"), "landser 1943": dict(like="landser", top="german 1943", hat="field cap m43"), "landser winter": dict(like="landser", top="greatcoat german 1936"),
    "kaiserjager": dict(legs="austrian mountain", top="austrian 1908", belt="austrian", feet=F_(over_=("puttees", "#7f8a94")), hat="field cap kaiserjager"), "austrian 1915": dict(legs=("austrian mountain", dict(mat="serge #7b8078")), top="austrian 1915", belt="austrian", feet=F_(over_=("puttees", "#7b7a6a")), hat="stahlhelm austrian"),
    "standschutze": dict(like="kaiserjager", top=("austrian 1908", dict(mat="melton #6f7571", pockets=[S_(47, 7.45, h=0)])), hat="tyrolean hat"), "austrian winter": dict(like="kaiserjager", top="greatcoat austrian"),
    # Russia and the Soviet Union
    "russian 1914": dict(legs="sharovary", top="gymnastyorka 1912", belt="russian 1914", feet=F_("russian boot"), hat="furazhka russian"), "soviet 1941": dict(legs="soviet 1935", top="gymnastyorka 1935", belt="soviet", feet=F_("russian boot"), hat="ssh-36"), "soviet 1943": dict(legs="soviet 1935", top="gymnastyorka 1943", belt="soviet", feet=F_("russian boot"), hat="ssh-40"),
    "soviet winter": dict(legs="vatnye", top="telogreika", belt="soviet web", feet=F_("valenki"), hat="ushanka"), "soviet shinel": dict(legs="soviet 1935", top="shinel", belt="soviet", feet=F_("russian boot"), hat="ushanka"), "polushubok": dict(legs="vatnye", top="polushubok", belt="soviet", feet=F_("valenki"), hat="ushanka"),
    "partisan": dict(legs=("cords into boots", dict(mat="serge #4a4438")), top=("polushubok", dict(mat="pelt #a98d66 dirt=.6")), belt="rope", feet=F_("russian boot"), hat="ushanka brown"), "partisan jacket": dict(shirt="peasant shirt", legs="cords into boots", top="suit jacket apart", belt=None, feet=F_("russian boot"), hat="flat cap"),
    "turksib worker": dict(legs=("cords into boots", dict(mat="drill #3f4650")), top=("telogreika", dict(armband=dict(mt="cotton #a3231d", h=8))), belt="trouser", feet=F_("russian boot"), hat="workers cap"),
    # Turkey, Persia, Afghanistan
    "mehmetcik": dict(legs="ottoman 1909", top="ottoman 1909", belt="ottoman", feet=F_(over_=("puttees", "#7d7550")), hat="kabalak"), "turkish 1940": dict(like="mehmetcik", hat="adrian khaki"), "ottoman desert": dict(like="mehmetcik", top=("ottoman 1909", dict(mat="drill #a08e62")), legs=("ottoman 1909", dict(mat="drill #a08e62"))),
    "kuvayi milliye": dict(shirt="collarless shirt", legs=("ottoman 1909", dict(mat="serge #4a4236")), top=("waistcoat", dict(mat="serge #35312c")), belt=None, feet=F_(over_=("puttees", "#6b6350")), hat="kuvayi", extras=[("sash", dict(z="waist", height=16, mat="wool #7a2420", folds=9))]),
    "persian infantry": dict(legs=("ottoman 1909", dict(mat="drill #8f8158")), top="persian 1925", belt="chinese plain", feet=F_(over_=("puttees", "#8f8158")), hat="adrian khaki"), "afghan infantry": dict(legs=("breeches", dict(mat="serge #6d6b58")), top="afghan 1930", belt="chinese plain", feet=F_(over_=("puttees", "#6d6b58")), hat="karakul_round"),
    # China, Japan, Vietnam, Java
    "nationalist": dict(legs="chinese", top="nationalist", belt="chinese", feet=F_("cloth shoe", ("puttees", "#747b62")), hat="nationalist"), "88th division": dict(like="nationalist", top=("nationalist", dict(mat="cotton #6c6f50")), legs=("chinese", dict(mat="cotton #6c6f50")), feet=F_("ankle boot", ("puttees", "#6c6f50")), hat="stahlhelm m35"),
    "big sword": dict(like="nationalist", top=("nationalist", dict(mat="cotton #7d868c")), legs=("chinese", dict(mat="cotton #7d868c")), feet=F_("cloth shoe", ("puttees", "#7d868c"))), "eighth route": dict(like="nationalist", top="eighth route", legs=("chinese", dict(mat="cotton #7a8489")), feet=F_("cloth shoe", ("puttees", "#7a8489")), hat="eighth_route", belt="chinese plain"),
    "eighth route padded": dict(like="eighth route", top="chinese padded", legs="chinese padded"), "eighth route militia": dict(like="eighth route", top=("chinese padded", dict(mat="padded #6f7a80", badges=())), hat="towel", belt="rope"), "new army": dict(legs=("chinese", dict(mat="serge #2f3850")), top="new army 1905", belt="chinese plain", feet=F_("cloth shoe", ("puttees", "#2f3850")), hat="new_army_cap"),
    "japanese 1912": dict(legs="japanese 1912", top="type 45", belt="japanese", feet=F_(over_=("puttees", "#8c7a48")), hat="ija_cap"), "japanese 1938": dict(legs="japanese 1938", top="type 98", belt="japanese", feet=F_(over_=("puttees", "#7a7448")), hat="ija_field_cap"),
    "bokudan": dict(legs=("japanese 1938", dict(mat="cotton #54564a", into=30, wings=0)), top="kokumin", belt="cloth", feet=F_("jikatabi"), hat="bokuzukin"),
    "viet minh": dict(legs=("chinese", dict(mat="cotton #6b7048", into=None, length=.95)), top=("nationalist", dict(mat="cotton #6b7048", tabs=(), straps=None, collar=dict(fall=5.4))), belt="chinese plain", feet=F_("tyre sandal"), hat="mu_nan"), "du kich": dict(shirt=("peasant shirt", dict(mat="cotton #26241f")), legs=("peasant", dict(mat="cotton #26241f")), feet=F_("tyre sandal"), hat="non_la"),
    "peta": dict(legs=("japanese 1938", dict(mat="drill #75784f")), top=("type 98", dict(mat="drill #75784f")), belt="japanese", feet=F_(over_=("puttees", "#75784f")), hat="peta_cap"), "tni": dict(shirt=("kd shirt", dict(mat="drill #8b8358", sleeve=.94, cuffs=dict(kind="band"))), legs=("jungle trousers", dict(mat="drill #7d7a52")), belt="japanese", feet=F_("ankle boot", ("anklets",)), hat="peci"),
    "pemuda": dict(shirt="shirt rolled", legs="kd shorts", belt="trouser", feet=None, hat="pemuda_band"),
    # Ethiopia, Congo
    "zabagna": dict(legs=("breeches", dict(mat="serge #8a7b52")), top="zabagna", belt="latin", feet=F_(over_=("puttees", "#8a7b52")), hat="zabagna"), "force publique": dict(legs="pantalons", top="force publique", belt="latin", feet=F_(over_=("puttees", "#8d7c52")), hat="force_publique"),
    "force publique blue": dict(legs=("pantalons", dict(mat="serge #2c3552", into=None, length=.62)), top="force publique blue", belt="french 1845", feet=None, hat="force_publique", extras=[("cummerbund", dict(mat_="wool #9a2420"))]),
    # the United States
    "doughboy": dict(legs="breeches us", top="us tunic 1917", belt="us 1910", feet=F_("service shoe", ("puttees", "#6e6242")), hat="m1917"), "doughboy leggings": dict(like="doughboy", feet=F_("service shoe", ("canvas leggings", "#7e7450")), hat="campaign hat"), "national guard": dict(shirt="us shirt 1916", legs=("breeches us", dict(seen=True)), belt="us 1910", feet=F_("service shoe", ("canvas leggings", "#7e7450")), hat="campaign hat"),
    "rough rider": dict(shirt="us shirt 1883", legs="us canvas 1898", belt="us 1910", feet=F_("service shoe", ("canvas leggings", "#8a7a55")), hat="campaign hat", extras=[("neckcloth", dict(mat="cotton #2f4a86"))]), "gi": dict(under=dict(mt="flannel #7b6e4a"), legs="us wool", top="m41", belt="us 1936", feet=F_("service shoe", ("canvas leggings", "#8c875c")), hat="m1"),
    "gi 1944": dict(under=dict(mt="flannel #7b6e4a"), legs="m43 trousers", top="m43", belt="us 1936", feet=F_("combat boot"), hat="m1 net"), "gi hbt": dict(shirt=None, legs="hbt", top="hbt", belt="us 1936", feet=F_("service shoe", ("canvas leggings", "#8c875c")), hat="m1"), "gi mackinaw": dict(like="gi", top="mackinaw"), "gi parka": dict(like="gi 1944", top="parka", belt=None, hat="pile cap"),
    "gi wool": dict(shirt="m37 shirt open", legs="us wool", belt="us 1936", feet=F_("service shoe", ("canvas leggings", "#8c875c")), hat="m1"), "tribal police": dict(under=dict(mt="poplin #d9d4c6", tie="silk #1c1a1a"), legs=("suit trousers", dict(mat="serge #2a3044", seen=False)), top="tribal police", feet=F_("ankle boot"), hat="felt hat"), "town militia": dict(shirt="shirt", vest=None, legs="cords into boots", top="waistcoat", belt="latin", feet=F_("riding boot"), hat="felt hat"),
    "native brotherhood": dict(under=dict(mt="poplin #e0dccf", tie="silk #2a2a34"), vest=dict(mt="tweed #33302c"), legs="suit trousers", top="suit jacket apart", feet=F_("ankle boot"), hat="fedora"),
    # Latin America
    "mexican federal": dict(legs=("sd trousers", dict(mat="drill #a3916a")), top="mexican 1910", belt="latin", feet=F_("ankle boot"), hat="kepi mexican khaki"), "cristero": dict(shirt="peasant shirt", legs="peasant", belt=None, feet=F_("leather sandal"), hat="sombrero straw", extras=[("sash", dict(z="waist", height=10, mat="cotton #8a2420", folds=6))]),
    "peruvian 1941": dict(legs=("breeches", dict(mat="serge #8a7c55")), top="peru 1941", belt="latin", feet=F_(over_=("puttees", "#8a7c55")), hat="czech vz34"), "colombian 1930": dict(legs=("breeches", dict(mat="drill #9a8a60")), top="colombia 1930", belt="latin", feet=F_(over_=("puttees", "#9a8a60")), hat="service cap"),
    "batallon colombia": dict(like="gi 1944", hat="pile cap"), "chilean": dict(legs=("breeches", dict(mat="serge #767c6c", wings=3, into=34)), top="chile 1930", belt="chilean", feet=F_("jackboot"), hat="pickelhaube latin"), "pracinha": dict(legs=("bd trousers", dict(mat="serge #67684a")), top="feb 1944", belt="us 1936", feet=F_("ankle boot", ("canvas leggings", "#7c7a55")), hat="m1 latin"),
    "paulista": dict(legs=("breeches", dict(mat="drill #96895f")), top="brazil 1932", belt="latin", feet=F_("ankle boot", ("leather leggings",)), hat="adrian khaki"), "ranquil rebel": dict(shirt="shirt", legs="work trousers", top="waistcoat", belt="trouser", feet=F_("ankle boot"), hat="chupalla"),
    # townspeople
    "suit": dict(under=dict(mt="poplin #e0dccf", tie="silk #3a2a34"), legs="suit trousers", top="suit jacket", feet=F_("ankle boot"), hat="fedora"), "worker": dict(shirt="shirt rolled", legs="work trousers", feet=F_("ankle boot"), hat="flat cap", extras=["braces"]), "railway worker": dict(under=dict(mt="flannel #8a8574"), legs=("work trousers", dict(mat="broadcloth #262c3a", seen=False)), top="railway jacket", feet=F_("ankle boot"), hat="service cap"),
    "te arawa guard": dict(like="home guard", hat="felt hat"), "workers brigade": dict(shirt="kd shirt", legs="kd shorts", belt="trouser", feet=F_("ankle boot"), hat="beret green"),
    "llanero 1953": dict(shirt="shirt rolled", legs="peasant", belt="latin", feet=F_("leather sandal"), hat="llanero hat", extras=[("blanket", dict(mt="blanket #7a3a30 dirt=.4"))]),
    "factory worker": dict(shirt="shirt rolled", legs="dungarees", feet=F_("ankle boot"), hat="newsboy cap"),
})
UNITS = {
    "BRITAIN_IN": "tommy", "BRITAIN_AT": "piat team", "BRITAIN_M3": "home guard", "BRITAIN_MG": "vickers crew", "FRANCE_IN": "poilu", "FRANCE_AT": "canon de 25", "FRANCE_M3": "maquis", "FRANCE_MG": "hotchkiss crew", "SPAIN_IN": "spanish infantry", "SPAIN_AT": "spanish gunner", "SPAIN_M3": "miliciano", "SPAIN_MG": "spanish gunner",
    "PRUSSIA_IN": "stormtrooper", "PRUSSIA_AT": "german 1915", "PRUSSIA_M3": "landsturm", "PRUSSIA_MG": "german 1910", "AUSTRIA_HUNGARY_IN": "kaiserjager", "AUSTRIA_HUNGARY_AT": "austrian 1915", "AUSTRIA_HUNGARY_M3": "standschutze", "AUSTRIA_HUNGARY_MG": "austrian 1915", "RUSSIA_IN": "soviet winter", "RUSSIA_AT": "soviet 1943", "RUSSIA_M3": "partisan", "RUSSIA_MG": "soviet 1941",
    "OTTOMANS_IN": "mehmetcik", "OTTOMANS_AT": "turkish 1940", "OTTOMANS_M3": "kuvayi milliye", "OTTOMANS_MG": "ottoman desert", "SOKOTO_IN": "waff", "SOKOTO_AT": "jungle green", "SOKOTO_MG": "jungle green", "ASHANTI_M3": "workers brigade", "ASHANTI_IN": "gold coast", "ASHANTI_AT": "jungle green", "ASHANTI_MG": "gold coast", "ETHIOPIA_IN": "zabagna", "ETHIOPIA_AT": "zabagna", "ETHIOPIA_MG": "zabagna",
    "ZANZIBAR_IN": "kar", "ZANZIBAR_AT": "jungle green", "ZANZIBAR_MG": "kar", "LUNDA_IN": "force publique blue", "LUNDA_AT": "force publique", "LUNDA_MG": "force publique", "ZULU_IN": "native military corps", "ZULU_AT": "kd infantry", "ZULU_MG": "south africa", "PERSIA_IN": "persian infantry", "PERSIA_AT": "persian infantry", "PERSIA_MG": "persian infantry",
    "DURRANI_IN": "afghan infantry", "DURRANI_AT": "afghan infantry", "DURRANI_MG": "afghan infantry", "MUGHAL_IN": "indian rifleman", "MUGHAL_AT": "kd infantry", "MUGHAL_M3": "khaksar", "MUGHAL_MG": "sikh gunner", "MARATHAS_IN": "maratha", "MARATHAS_AT": "bd infantry", "MARATHAS_MG": "bd infantry", "BENGAL_IN": "bengalee", "BENGAL_AT": "jungle green", "BENGAL_MG": "jungle green",
    "KAZAKHS_IN": "soviet shinel", "KAZAKHS_AT": "soviet winter", "KAZAKHS_M3": "turksib worker", "KAZAKHS_MG": "polushubok", "QING_IN": "big sword", "QING_AT": "88th division", "QING_M3": "eighth route militia", "QING_MG": "88th division", "JAPAN_IN": "japanese 1938", "JAPAN_AT": "japanese 1938", "JAPAN_M3": "bokudan", "JAPAN_MG": "japanese 1938",
    "VIETNAM_IN": "viet minh", "VIETNAM_AT": "viet minh", "VIETNAM_M3": "du kich", "VIETNAM_MG": "viet minh", "JAVA_IN": "peta", "JAVA_AT": "tni", "JAVA_M3": "pemuda", "JAVA_MG": "tni", "MAORI_IN": "maori battalion", "MAORI_AT": "maori battalion", "MAORI_M3": "te arawa guard", "MAORI_MG": "maori pioneer", "TLINGIT_IN": "gi mackinaw", "TLINGIT_AT": "gi parka", "TLINGIT_M3": "native brotherhood", "TLINGIT_MG": "gi mackinaw",
    "LAKOTA_IN": "doughboy leggings", "LAKOTA_AT": "gi", "LAKOTA_M3": "tribal police", "LAKOTA_MG": "gi hbt", "COMANCHE_IN": "doughboy", "COMANCHE_AT": "gi", "COMANCHE_M3": "town militia", "COMANCHE_MG": "gi 1944", "UNITED_STATES_IN": "gi", "UNITED_STATES_AT": "gi 1944", "UNITED_STATES_M3": "national guard", "UNITED_STATES_MG": "gi hbt",
    "MEXICO_IN": "mexican federal", "MEXICO_AT": "mexican federal", "MEXICO_M3": "cristero", "MEXICO_MG": "mexican federal", "GRAN_COLOMBIA_IN": "batallon colombia", "GRAN_COLOMBIA_AT": "gi mackinaw", "GRAN_COLOMBIA_M3": "llanero 1953", "GRAN_COLOMBIA_MG": "colombian 1930", "PERU_IN": "peruvian 1941", "PERU_AT": "peruvian 1941", "PERU_MG": "peruvian 1941",
    "BRAZIL_IN": "pracinha", "BRAZIL_AT": "gi", "BRAZIL_M3": "paulista", "BRAZIL_MG": "pracinha", "MAPUCHE_IN": "chilean", "MAPUCHE_AT": "chilean", "MAPUCHE_M3": "ranquil rebel", "MAPUCHE_MG": "chilean",
    # gun crews
    "BRITAIN_AR": "bd infantry", "FRANCE_AR": "hotchkiss crew", "SPAIN_AR": "spanish gunner", "PRUSSIA_AR": "german 1910", "AUSTRIA_HUNGARY_AR": "austrian 1915", "RUSSIA_AR": "soviet 1943", "OTTOMANS_AR": "mehmetcik", "SOKOTO_AR": "jungle green", "ASHANTI_AR": "gold coast", "ETHIOPIA_AR": "gi 1944", "ZANZIBAR_AR": "kd infantry", "LUNDA_AR": "force publique", "ZULU_AR": "south africa", "PERSIA_AR": "persian infantry", "DURRANI_AR": "afghan infantry", "MUGHAL_AR": "indian rifleman", "MARATHAS_AR": "jungle green",
    "BENGAL_AR": "jungle green", "KAZAKHS_AR": "soviet winter", "QING_AR": "88th division", "JAPAN_AR": "japanese 1938", "VIETNAM_AR": "viet minh", "JAVA_AR": "tni", "MAORI_AR": "maori battalion", "TLINGIT_AR": "gi", "LAKOTA_AR": "gi", "COMANCHE_AR": "gi hbt", "UNITED_STATES_AR": "gi 1944", "MEXICO_AR": "mexican federal", "GRAN_COLOMBIA_AR": "colombian 1930", "PERU_AR": "peruvian 1941", "BRAZIL_AR": "pracinha", "MAPUCHE_AR": "chilean",
}
