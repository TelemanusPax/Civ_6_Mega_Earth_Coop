"""Runs inside Blender: puts dressed people into the studio. job: file = pickle with dict(pieces=[...], person=..., shift=...), views "az:el:height:x,y,z", size, samples, out, clay, ground"""
import json, math, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import numpy as np
import bpy
from mathutils import Vector
from kit import studio
import geo, stuff, studio2, fabric, portrait


def build(p, clay=False):
    """a Piece (as a dict) becomes an object"""
    m = bpy.data.meshes.new(p["name"] or "piece")
    P = np.asarray(p["P"], np.float32) * stuff.UNIT
    F4, F3 = np.asarray(p["F4"], np.int32).reshape(-1, 4), np.asarray(p["F3"], np.int32).reshape(-1, 3)
    m.vertices.add(len(P))
    m.vertices.foreach_set("co", P.ravel())
    L = np.concatenate([F4.ravel(), F3.ravel()])
    m.loops.add(len(L))
    m.loops.foreach_set("vertex_index", L)
    m.polygons.add(len(F4) + len(F3))
    m.polygons.foreach_set("loop_start", np.concatenate([np.arange(len(F4)) * 4, len(F4) * 4 + np.arange(len(F3)) * 3]).astype(np.int32))
    m.polygons.foreach_set("use_smooth", np.ones(len(F4) + len(F3), bool))
    mats = p["mat"] if isinstance(p["mat"], list) else [p["mat"]]
    for x in mats:
        m.materials.append(fabric.clay() if clay else fabric.make(x))
    if p.get("slot") is not None:
        m.polygons.foreach_set("material_index", np.asarray(p["slot"], np.int32))
    m.update(calc_edges=True)
    A = dict(p["A"])
    A.setdefault("x0", p["P"])
    A.setdefault("uvw", A["x0"])
    for k, v in A.items():
        v = np.asarray(v, np.float32)
        a = m.attributes.new(k, "FLOAT_VECTOR" if v.ndim > 1 else "FLOAT", "POINT")
        a.data.foreach_set("vector" if v.ndim > 1 else "value", v.ravel())
    m.normals_split_custom_set_from_vertices(sound(P, F4, F3, np.asarray(p["N"], np.float32)))
    o = bpy.data.objects.new(p["name"] or "piece", m)
    bpy.context.scene.collection.objects.link(o)
    return o


def sound(P, F4, F3, N):
    """normals for Blender. It keeps them relative to the unposed surface: where that is crushed or folded over they would point anywhere once the man moves (dark specks), so there it shall use its own (0)"""
    n, S, L = len(P), np.zeros((len(P), 3)), np.zeros(len(P))
    for F in (F4, F3):
        if len(F):
            c = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, -1]] - P[F[:, 1]]) if F.shape[1] == 4 else np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
            for i in range(3):
                S[:, i] += np.bincount(F.ravel(), np.repeat(c[:, i] / np.maximum(np.linalg.norm(c, axis=1), 1e-20), F.shape[1]), n)
            L += np.bincount(F.ravel(), minlength=n)
    s = np.linalg.norm(S, axis=1)
    even = s / np.maximum(L, 1)                                 # 1: all faces of a point look the same way
    bad = (even < .7) | ((S * N).sum(1) < .5 * s)
    for F in (F4, F3):                                          # and their neighbours
        if len(F):
            q = F[bad[F].any(1)]
            bad = bad.copy()
            bad[q.ravel()] = True
    return np.where(bad[:, None], 0, N).astype(np.float32)


CM = 1 / 13.46                                                  # the game's unit is 13.46 cm


def _thing(q):
    from kit import firearm, blade
    o = dict(q.get("opts", {}))
    for k, v in o.items():
        if isinstance(v, str) and v.startswith("shagreen "):
            o[k] = blade.shagreen(v.split()[1])
    if q.get("worn"):
        return blade.worn(q["name"], **o)
    return {"gun": firearm, "blade": blade}[q["kind"]].make(q["name"], **o)


def prop(q):
    """a thing of the older kits (guns, blades ...): dict(kind="gun", name="mosin 1891", opts={}, at=4x4 in cm)"""
    from kit import figure
    M = np.array(q.get("at", np.eye(4)), float)
    M[:3, 3] *= CM
    p = _thing(q)
    return figure.make_object(type(p).copy(p).xf(M), q.get("label", q["name"]))


def ground(kind="#4a4238"):
    n = stuff.Net("ground")
    P = n.node("NewGeometry").outputs["Position"]
    k = n.add(.7, n.mul(n.noise(P, 30, 5, .6), .6))
    c = n.node("VectorMath", {0: stuff.lin(kind), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    m = n.done(n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .9, "Normal": n.bump(n.mul(n.noise(P, 1.5, 5, .7), .15), .6)}))
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    R = np.concatenate([[(0, 0, 0)], np.stack([np.cos(a) * 900, np.sin(a) * 900, 0 * a], 1)])
    F = [(0, 1 + i, 1 + (i + 1) % 64) for i in range(64)]
    me = bpy.data.meshes.new("ground")
    me.from_pydata([tuple(x) for x in R], [], F)
    me.materials.append(m)
    o = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(o)


def bind(o, W, bones, f):
    """weights of a piece and the skeleton that moves it"""
    from kit import figure
    figure.set_weights(o, {n: W[:, k] for k, n in enumerate(bones) if W[:, k].max() > .004}, list(f.names) + getattr(f, "extra", []), 1500)
    m = o.modifiers.new("Armature", "ARMATURE")
    m.object = f.arm
    o.parent = f.arm


def details(f, V, hands, shift, thing=None, holder="RHand"):
    """bones the game's skeleton does not have: every finger joint, both eyes, and one for the weapon (thing: its place in the rest pose, cm) that hangs on the hand which carries it"""
    import fit, eyes
    U, up = stuff.UNIT, lambda p: Vector([float(x) for x in p])
    J = fit.finger_bones(V, hands)
    bpy.ops.object.select_all(action="DESELECT")
    f.arm.hide_set(False)
    f.arm.select_set(True)
    bpy.context.view_layer.objects.active = f.arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb, new = f.arm.data.edit_bones, []
    for (s, n, k), (a, b, back) in J.items():
        q = eb.new(s + n + str(k))
        q.head, q.tail = up(a * U), up(b * U)
        q.align_roll(up(back))
        q.parent = eb[s + "Hand"] if k == 1 else eb[s + n + str(k - 1)]
        new.append(q.name)
    for s in "LR":
        c = eyes.ball(V, s.lower())[0] + np.asarray(shift, float)
        q = eb.new(s + "Eye")
        q.head, q.tail = up(c * U), up((c + [3.0, 0, 0]) * U)
        q.parent = eb["Head"]
        new.append(q.name)
    if thing is not None:
        q = eb.new("Weapon")
        q.head, q.tail = up(thing[:3, 3] * U), up((thing[:3, 3] + thing[:3, 0] * 30) * U)
        q.align_roll(up(thing[:3, 2]))
        q.parent = eb[holder]
        new.append(q.name)
    bpy.ops.object.mode_set(mode="OBJECT")
    f.extra = new


def tie(o, f, bone="Head"):
    """a thing that hangs on one bone"""
    from mathutils import Matrix
    b = f.arm.data.bones[bone]
    o.parent, o.parent_type, o.parent_bone = f.arm, "BONE", bone
    o.matrix_parent_inverse = (f.arm.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()


def hide(o, covers, shift, deep=.12, rim=.8):
    """takes away the skin that lies under clothes. covers: open surfaces (points, faces) of the garments, looking outwards"""
    import bmesh, craft
    m = o.data
    P = np.empty(len(m.vertices) * 3, np.float32)
    m.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3) / stuff.UNIT + shift
    bad = np.zeros(len(P), bool)
    for X, F, *_ in covers:
        F = craft.tris(F)
        k = (P > X.min(0) - 3).all(1) & (P < X.max(0) + 3).all(1)
        i = np.nonzero(k)[0]
        if not len(i):
            continue
        D = craft.Dist(X, F, .3, 5.0, box=(P[i].min(0) - 1, P[i].max(0) + 1))
        s = D.d(P[i])
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        u, c = np.unique(e[:, 0].astype(np.int64) * len(X) + e[:, 1], return_counts=True)
        R = X[np.unique(np.concatenate([u[c == 1] // len(X), u[c == 1] % len(X)]))]
        for a in range(0, len(i), 2000):
            q, t = P[i[a:a + 2000]], s[a:a + 2000]
            e = ((q[:, None] - R[None]) ** 2).sum(2)
            n = e.argmin(1)
            e = np.sqrt(e[np.arange(len(q)), n])                                        # distance to the garment's edge: skin in a neck opening is nearer to that than to any cloth
            bad[i[a:a + 2000]] |= (t < -deep) & (e > rim) & (e > -t * 1.12 + .25)
            bad[i[a:a + 2000]] |= (e > 8) & (q[:, 2] < R[n, 2] - 1)                     # far below the opening it is always covered: here, in the rest pose, a fold of the cloth may lie behind the skin, but not when he stands
    E = np.empty(len(m.edges) * 2, np.int32)
    m.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)

    def grow(x, times):                                         # neighbours of marked points become marked
        for _ in range(times):
            y = x.copy()
            y[E[x[E[:, 0]], 1]] = True
            y[E[x[E[:, 1]], 0]] = True
            x = y
        return x
    bad &= grow(~grow(~bad, 3), 3)                               # no lonely holes: small spots of hidden skin stay
    b = bmesh.new()
    b.from_mesh(m)
    b.verts.ensure_lookup_table()
    f = [x for x in b.faces if all(bad[v.index] for v in x.verts)]
    bmesh.ops.delete(b, geom=f, context="FACES_ONLY")
    bmesh.ops.delete(b, geom=[e for e in b.edges if not e.link_faces], context="EDGES_FACES")
    bmesh.ops.delete(b, geom=[v for v in b.verts if not v.link_faces], context="VERTS")
    b.to_mesh(m)
    b.free()
    return len(f)


def figure_of(d, job, clay):
    """one person with everything he wears and holds; returns the Figure when he has a skeleton"""
    import mh, fit, face, stand
    f, V, hands = None, None, dict(l=fit.REST, r=fit.REST)      # in the rest pose the hands are relaxed; poses close them with the finger bones
    if d.get("person"):
        V = mh.shape(**d["person"]["shape"])
    if job.get("shots") or d.get("gun") or d.get("held"):
        from kit import figure, firearm
        import civrig
        who = d.get("name", "man")
        fit.civ()                                               # makes sure that our skeleton lies ready
        f = figure.Figure(who, fit.RIG)
        f.arm = civrig.armature(f.name, f.sk)
        f.arm.hide_render = True
        z = stand.load(d["who"])
        if V is not None:
            details(f, V, hands, d["shift"], z.get("thing"), str(z.get("holder", "RHand")))
        L = []
        if d.get("gun"):
            g = {k: v for k, v in d["gun"].items() if k not in ("name", "right", "left")}
            L.append((firearm.make(d["gun"]["name"], **g), "gun"))
        for q in d.get("held", []):
            L.append((_thing(q), q.get("label", q["name"])))
        for p, label in L:
            M = z["thing"].copy()
            M[:3, 3] *= CM
            o = figure.make_object(type(p).copy(p).xf(M).skin("Weapon"), label, f.arm, f.names + f.extra)
            if clay:
                o.data.materials.clear()
                o.data.materials.append(fabric.clay())
    if d.get("bare") and V is not None:
        import bare
        m = type("M", (), dict(V0=V))()
        m.V = fit.pose(V, hands)
        for s, k in d["bare"].items():
            p = bare.foot(m, s[4:], **k) if s.startswith("foot") else bare.hand(m, s, **k)
            o = build(dict(name=p.name + s, P=p.P, F4=p.F4, F3=p.F3, N=p.N, A=p.A, mat=p.mat), clay)
            if f:
                n, W = getattr(p, "more", ([], p.W[:, :0]))
                bind(o, np.concatenate([p.W, W], 1), list(fit.BONES) + n, f)
    if d.get("person") and not job.get("nohead"):
        before = set(bpy.data.objects)
        who = dict(d["person"], body=fit.pose(V) - np.array(d["shift"]))
        press = None
        if d.get("hats") and not job.get("bareheaded"):
            import hatter
            h = hatter.Hatter(V)
            for q in d["hats"]:
                o = h.wear(q["kit"], q["name"], **q.get("opts", {}))
                if clay:
                    o.data.materials.clear()
                    o.data.materials.append(fabric.clay())
            press = h.press
        level = job.get("level", 3)
        portrait.person(who, level, press)
        for o in set(bpy.data.objects) - before:
            o.location = [x * stuff.UNIT for x in d["shift"]]
            if f and o.name.startswith("head"):
                S = face.head(level)[0]
                U, by = fit.with_cloth(fit.pose(V), fit.weights(fingers=False), d.get("covers"), share=True)
                k = np.nonzero(U[np.unique(S.F)].max(0) > .01)[0]
                Wh = S.up(U[:, k])
                if fit.BONES.index("Head") in k:                # skin under the hair goes with the skull like the hair itself, otherwise it comes through at the nape when the head moves
                    import paint
                    q = (paint.step(paint.zones(level)["hair"], -2.2, .2) * (1 - paint.step(S.up(by[:, None])[:, 0], .02, .5)))[:, None]     # but next to a collar it stays with the collar
                    Wh = Wh * (1 - q)
                    Wh[:, list(k).index(fit.BONES.index("Head"))] += q[:, 0]
                bind(o, Wh, [fit.BONES[i] for i in k], f)
            if o.name.startswith("head"):
                if d.get("covers"):
                    hide(o, d["covers"], np.array(d["shift"]))
            elif f:
                tie(o, f, o.name[-1].upper() + "Eye" if o.get("eye") else "Head")
    for p in d["pieces"]:
        if job.get("only") and p["name"] not in job["only"]:
            continue
        o = build(p, clay and p["mat"][0] != "skin")
        if f and p.get("W") is not None:
            bind(o, p["W"], d["bones"], f)
    for q in d.get("props", []):
        o = prop(q)
        if clay:
            o.data.materials.clear()
            o.data.materials.append(fabric.clay())
        if f and q.get("share"):                                # hangs loosely: {bone: part}, a raised thigh pushes the scabbard aside
            bpy.context.view_layer.update()
            o.data.transform(o.matrix_world)
            o.matrix_world = o.matrix_world.Identity(4)
            bind(o, np.tile(np.array(list(q["share"].values()), np.float32), (len(o.data.vertices), 1)), list(q["share"]), f)
        elif f:
            tie(o, f, q.get("bone", "Pelvis"))
    return f


def stood(f, who, pose="stand"):
    """puts the skeleton into a pose written by stand.py (fingers and weapon too) and keys it as an action of that name"""
    from mathutils import Matrix
    import stand
    z = stand.load(who)
    f.arm.animation_data_clear()
    f.arm.location.z = 0
    for b in f.arm.pose.bones:
        b.matrix_basis = Matrix()
    if pose == "rest":
        bpy.context.view_layer.update()
        return
    S = np.diag([stuff.UNIT] * 3 + [1.0])
    B = {b.name: np.array(b.matrix_local) for b in f.arm.data.bones}
    W = {n: S @ D @ np.linalg.inv(S) @ B[n] for n, D in stand.moves(z, pose).items() if n in B}
    act = bpy.data.actions.new(pose)
    act.use_fake_user = True
    f.arm.animation_data_create().action = act
    for b in f.arm.data.bones:
        if b.name not in W:                                     # the eyes stay as they are
            continue
        p = b.parent
        rel = np.linalg.inv(B[p.name]) @ B[b.name] if p else B[b.name]
        L = np.linalg.inv(rel) @ (np.linalg.inv(W[p.name]) @ W[b.name] if p else W[b.name])
        q = f.arm.pose.bones[b.name]
        q.rotation_mode = "QUATERNION"
        q.matrix_basis = Matrix(L.tolist())
        for c in ("location", "rotation_quaternion", "scale"):
            q.keyframe_insert(c, frame=0)
    bpy.context.view_layer.update()


def main():
    import fit, stand
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    stuff.UNIT = CM                                             # the scene is in the units of the game
    k = 0
    for name in job["files"]:
        t = time.time()
        studio.clean()
        fabric.CACHE.clear()
        d = pickle.load(open(name, "rb"))
        d["who"] = os.path.splitext(os.path.basename(name))[0]
        size = job.get("size", [700, 1000])
        studio.engine("CYCLES", job.get("samples", 48), size)
        sc = bpy.context.scene
        sc.view_settings.look = job.get("tone", "AgX - Medium High Contrast")
        sc.view_settings.exposure = job.get("exposure", 0)
        sc.cycles.use_denoising = job.get("denoise", True)
        sc.cycles.max_bounces, sc.cycles.transmission_bounces, sc.cycles.transparent_max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 8, 6, 24, 3, 3
        f = figure_of(d, job, job.get("clay", False))
        if f is not None and job.get("plant", False):           # only for the game's animations
            import plant
            plant.Planted(f, d["bones"], [p for p in d["pieces"] if p.get("W") is not None], d.get("floor", -.75))
        print("DRESSED %d pieces, %d points in %.1f s" % (len(d["pieces"]), sum(len(p["P"]) for p in d["pieces"]), time.time() - t), flush=True)
        if job.get("check"):
            import rigtest
            rigtest.report(f.arm)
        last = None
        for s in job.get("shots") or [None]:                    # "animation:frame" or nothing: the rest pose
            delta, at = None, np.zeros(3)
            if s:
                a, n = s.rsplit(":", 1)
                if a == "test" or a in stand.MEN[d["who"]] or a == "rest":
                    stood(f, d["who"], "stand" if a == "test" else a)
                    length = 2
                elif a != last:
                    length = f.play(a)[1]
                last = a
                sc.frame_set(0 if a == "test" else int(round(float(n[:-1]) / 100 * (length - 1))) if n.endswith("%") else int(n))          # "Run:50%": half way through
                if a == "test":                                 # "test:step": joints moved by hand, see rigtest.py
                    import rigtest
                    f.arm.animation_data.action = None
                    rigtest.put(f.arm, n)
                bpy.context.view_layer.update()
                b = f.arm.pose.bones["Head"]
                delta = b.matrix @ f.arm.data.bones["Head"].matrix_local.inverted()
                at = np.array(f.arm.pose.bones["Pelvis"].head) / stuff.UNIT * (1, 1, 0) - (fit.at("Pelvis")[0], 0, 0)
            for v in job["views"]:
                v = v.split(":")
                a, e, h = [float(x) for x in v[:3]]
                c = (np.array([float(x) for x in v[3].split(",")]) if len(v) > 3 else np.array([2.0, 0, 90])) + at
                px = [int(x) for x in v[4].split("x")] if len(v) > 4 else size          # a view may bring its own size
                sc.render.resolution_x, sc.render.resolution_y = px
                cam = studio2.camera(c, a, e, h, px, dist=job.get("dist", max(160.0, h * 3.4)))
                if d.get("person") and not job.get("nohead"):
                    bpy.context.view_layer.update()
                    portrait.contact(cam, job.get("gaze", 12), d["shift"], delta)
                studio2.stage(a, z=d.get("floor", -.75), power=job.get("power", .64), at=at)
                if job.get("alpha"):                            # the man alone with his shadow, for lineup.py
                    bpy.data.objects["backdrop"].is_shadow_catcher = True
                    sc.render.film_transparent = True
                studio.render(job["out"] % k, alpha=bool(job.get("alpha")))
                k += 1
                if job.get("bones"):                            # the skeleton alone on a clear ground; skeleton.py lays it over the picture
                    import rigtest
                    B = rigtest.skeleton(f.arm)
                    hidden = [o for o in bpy.data.objects if o not in B and o.type in ("MESH", "CURVES", "CURVE") and not o.hide_render]
                    for o in hidden:
                        o.hide_render = True
                    sc.render.film_transparent = True
                    studio.render(job["out"] % k, alpha=True)
                    k += 1
                    sc.render.film_transparent = False
                    for o in hidden:
                        o.hide_render = False
                    for o in B:
                        bpy.data.objects.remove(o)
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
