"""Runs inside Blender: portraits of people. job: people = [person], views = "az:el:height", size, samples, out"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import numpy as np
import bpy
from mathutils import Quaternion, Vector
from kit import studio
import mh, geo, face, paint, groom, eyes, stuff, studio2

LINES = dict(forehead=.09, frown=.22, crow=.13, bag=.25, lidlines=.07, naso=.28, upperlid=.55, marion=.15, corner=.25, chinfold=.25, neck=.16, liplines=.30, liprim=.08, dimples=.09, lumps=.24)


def bent(V, body):
    """hair is grown on the upright head; where the neck bends with the body the skin moves: -> function that takes strands along"""
    if body is None:
        return lambda h: h
    ids = np.unique(face.head(0)[0].F)
    A, D = V[ids], (body - V)[ids]
    lo, step_ = A.min(0) - 6, 1.0
    n = np.ceil((A.max(0) + 6 - lo) / step_).astype(int) + 1
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * step_ + lo
    out = np.zeros_like(g)
    for c in np.array_split(np.arange(len(g)), 1 + len(g) // 5000):
        d2 = ((g[c][:, None] - A[None]) ** 2).sum(2)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / 1.6)
        out[c] = w @ D / w.sum(1, keepdims=True)
    out = out.reshape(*n, 3)

    def f(h):
        P = np.array(h["P"], float)
        q = (P.reshape(-1, 3) - lo) / step_
        i = np.clip(q.astype(int), 0, n - 2)
        t = np.clip(q - i, 0, 1)
        s = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    s = s + out[i[:, 0] + a, i[:, 1] + b, i[:, 2] + c] * (np.abs(1 - a - t[:, 0]) * np.abs(1 - b - t[:, 1]) * np.abs(1 - c - t[:, 2]))[:, None]
        return dict(h, P=P + s.reshape(P.shape))
    return f


def person(p, level=3, press=None):
    """puts a head into the scene; returns the places of its landmarks. press: fn(strands, Head) -> strands, e.g. what a hat does to the hair"""
    t = time.time()
    k = {**dict(tone="#c08f72", blood=.5, brown=.5, shave=.4, eye="brown", hair=dict(melanin=.7, red=.4), cut="side", seed=1, lines={}, look=None), **p.get("look", {})}
    V = mh.shape(**p["shape"])
    S, ids = face.head(level)
    X = S.up(V if p.get("body") is None else p["body"])           # body: the same points bent into another pose
    N = geo.normals(X, S.quads)
    R, Z = paint.relief(level), paint.zones(level)
    w = {**LINES, **k["lines"]}
    H = sum(R[a] * b for a, b in w.items())
    Y = X + N * (H / 10)[:, None]
    f = p.get("folds", 1.0)
    crease = np.clip(-(H - .45 * w["lumps"] * R["lumps"]) * 1.1, 0, 1)
    z = lambda a, b, c: np.stack([Z[a], Z[b], Z[c]], 1)
    at = dict(rest=paint._X(level), z1=z("red", "dark", "lip"), z2=z("beard", "pore", "oil"), z3=np.stack([Z["tan"], paint.step(Z["hair"], -.2, .8), Z["brow"]], 1), z4=np.stack([crease, 0 * crease, 0 * crease], 1))
    hr = {**dict(melanin=.7, red=.4), **k["hair"]}
    ht = tuple(np.array([.30, .17, .09]) * (1 - hr["melanin"]) + np.array([.012, .009, .007]))
    skin = stuff.skin(k["tone"], k["blood"], k["brown"], k["shave"], hair_tone=ht, **k.get("skin", {}))
    studio2.mesh("head", Y, S.quads, skin, at)
    rng = np.random.default_rng(k["seed"])
    P = face.points(V)
    # eyes: both look at one place
    c = {s: eyes.ball(V, s)[0] for s in "lr"}
    goal = np.array(k["look"]) if k["look"] else (c["l"] + c["r"]) / 2 + np.array([260, 18, 4.0])
    M = dict(white=stuff.eye_white(red=k.get("eyered", .4), yellow=k.get("eyeyellow", .2)), iris=stuff.eye_iris(k["eye"]), cornea=stuff.eye_cornea(), pupil=stuff.eye_pupil())
    for s in "lr":
        for n, q in eyes.make(V, s, goal - c[s], size=k.get("eyesize", .925)).items():
            o = studio2.mesh(n + s, q["P"], q["Q"], M[n], dict(eye=q["eye"], rest=q["rest"]))
            o["eye"], o["mid"], o["dir"] = 1, [float(x) for x in c[s]], [float(x) for x in goal - c[s]]
    hm = stuff.hair(**hr)
    dark = stuff.hair(**{**hr, "melanin": min(1, hr["melanin"] + .1), "name": "lash"})
    G = groom.Head(V)
    go = bent(V, p.get("body"))
    src = ""
    def lay(h):
        h = dict(h, P=np.asarray(h["P"])[np.asarray(h["P"])[:, 0, 2] > P["gn"][2] - 4.5])                      # nothing grows on the shoulders
        return go(press(h, G) if press else h)
    if k["cut"] and k["cut"] not in groom.CUTS:                 # curls or another function of groom.py
        studio2.strands("hair", lay(getattr(groom, k["cut"])(G, rng, **k.get("cutting", {}))), hm)
    elif k["cut"]:
        src = open(groom.__file__, encoding="utf8").read() + open(paint.__file__, encoding="utf8").read()
        studio2.strands("hair", lay(mh.keep("hair_" + mh.key(src, p["shape"], k["cut"], k.get("cutting"), k["seed"]), lambda: groom.cut(G, k["cut"], np.random.default_rng(k["seed"]), **{a: b for a, b in k.get("cutting", {}).items()}))), hm)
    studio2.strands("brows", groom.brows(G, rng, **k.get("brows", {})), dark)
    for s in "lr":
        for i, h in enumerate(groom.lashes(V, rng, s)):
            studio2.strands("lash%s%d" % (s, i), h, dark)
    bm = stuff.hair(**{**hr, **k.get("beard_hair", {}), "name": "beard"})
    if k.get("tash"):
        studio2.strands("tash", groom.tash(G, rng, **k["tash"]), bm)
    if k.get("beard"):
        b = dict(k["beard"])
        if b.pop("goatee", None):
            b["only"] = lambda r: paint.step(np.abs(r[:, 1]), 1.75, .9) * (r[:, 0] > 11.8) * paint.step(r[:, 2], 150.9, 151.9)
        studio2.strands("beard", go(groom.beard(G, rng, **b)), bm)
    if k["shave"]:
        studio2.strands("stubble", go(groom.stubble(G, rng, **k.get("stubble", {}))), dark)
    print("PERSON built in %.1f s" % (time.time() - t), flush=True)
    return P


def contact(cam, turn=24, shift=(0, 0, 0), delta=None):
    """the eyes look into the lens, but do not turn further than people do. delta: how the head bone moved from its rest (4x4)"""
    from mathutils import Matrix
    D = Matrix.Identity(4) if delta is None else delta
    aim = np.array(D.inverted() @ cam.location) / stuff.UNIT - np.array(shift)
    for o in [o for o in bpy.data.objects if o.get("eye")]:
        s = np.array(o["mid"])
        d0, d1 = geo.unit(np.array(o["dir"])), geo.unit(aim - s)
        q = Vector(d0).rotation_difference(Vector(d1))
        q = Quaternion().slerp(q, min(1, math.radians(turn) / max(q.angle, 1e-6)))
        o.matrix_basis = Matrix.Translation(Vector(s + np.array(shift)) * stuff.UNIT) @ q.to_matrix().to_4x4() @ Matrix.Translation(-Vector(s) * stuff.UNIT)


def main():
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    k = 0
    for p in job["people"]:
        studio.clean()
        size = job.get("size", [640, 800])
        studio.engine("CYCLES", job.get("samples", 64), size)
        sc = bpy.context.scene
        sc.view_settings.look = job.get("tone", "AgX - Medium High Contrast")
        sc.view_settings.exposure = job.get("exposure", 0)
        sc.cycles.use_denoising = job.get("denoise", True)
        sc.cycles.max_bounces, sc.cycles.transmission_bounces, sc.cycles.transparent_max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 10, 6, 32, 4, 4
        P = person(p, job.get("level", 3))
        mid = np.array([P["t"][0] + 3.5, 0, (P["v"][2] + P["gn"][2]) / 2 - 1.5])
        for v in job["views"]:
            a, e, h = [float(x) for x in v.split(":")[:3]]
            c = mid.copy()
            if v.count(":") == 3:                               # aim at a landmark
                c = P[v.split(":")[3]] * 1.0
            cam = studio2.camera(c, a, e, h, size)
            if job.get("contact", 1):
                contact(cam, job.get("turn", 24))
            studio2.lights(mid, a if job.get("follow", 1) else 0, **job.get("light", {}))
            studio.render(job["out"] % k)
            k += 1
        if job.get("blend"):
            bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(3)
