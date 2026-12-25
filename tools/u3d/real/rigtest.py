"""Runs inside Blender (through show.py --shots "test:<name>"): moves single joints of a finished figure far from the default pose, to see whether skin and cloth follow.
Every pose is a list of (bone, axis in the space of the scene, degrees), turned in order about the joint."""
import math
import numpy as np
try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:                                             # relief.py uses the poses without Blender
    bpy = None

X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)                       # he looks along +X, left is +Y
POSES = dict(
    arms=[("LShoulder", X, 10), ("LArm", X, 62), ("RShoulder", X, -8), ("RArm", X, -46), ("Neck", Z, 10), ("Head", Z, 14)],
    step=[("LLeg", Y, -36), ("LShin", Y, 38), ("LFoot", Y, -2), ("RLeg", Y, 24), ("RShin", Y, 20), ("RFoot", Y, 3), ("RToe1", Y, -44), ("Spine1", Y, 6), ("Ribcage", Z, 10)],
    kneel=[("LLeg", Y, -92), ("LShin", Y, 92), ("RLeg", Y, 8), ("RShin", Y, 98), ("RFoot", Y, -8), ("RToe1", Y, -75)],
    turn=[("Spine1", Z, 14), ("Ribcage", Z, 20), ("Neck", Z, 14), ("Head", Z, 20), ("Head", Y, 12)],
    open=[(s + n + str(k), "bend", -a) for s in "LR" for n in ("Index", "Middle", "Ring", "Little") for k, a in ((1, 26), (2, 34), (3, 18))])


def moved(who, pose, bones):
    """outside Blender: one 4x4 matrix per name of `bones` that takes a point (cm) of the unposed man to its place in the pose; None = the default pose alone"""
    import os, mh
    z = np.load(os.path.join(mh.POSES, who + ".npz"))
    n = [str(x) for x in z["names"]]
    par, T = [int(x) for x in z["parent"]], {}
    H = {b: z["stand"][i][:3, 3].astype(float).copy() for i, b in enumerate(n)}
    T = {b: z["stand"][i] @ np.linalg.inv(z["rest"][i]) for i, b in enumerate(n)}
    kids = {b: [n[j] for j in range(len(n)) if par[j] == i] for i, b in enumerate(n)}

    def turn(b, M):
        T[b], H[b] = M @ T[b], (M @ np.append(H[b], 1))[:3]
        for c in kids[b]:
            turn(c, M)
    for bone, axis, deg in POSES[pose] if pose else []:
        if bone not in T or axis == "bend":
            continue
        a, c, s = np.asarray(axis, float), math.cos(math.radians(deg)), math.sin(math.radians(deg))
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        M = np.eye(4)
        M[:3, :3] = np.eye(3) + s * K + (1 - c) * K @ K
        M[:3, 3] = H[bone] - M[:3, :3] @ H[bone]
        turn(bone, M)
    return [T.get(b, np.eye(4)) for b in bones]


LEVEL = dict(step=[("RLeg", 1)], kneel=[("LLeg", 1), ("LShin", -1)])                  # joints that are turned on until both legs touch the ground


def soles():
    """the points of shins and shoes, once for every leg: [(object, points of the left one, points of the right one)]; long skirts do not count, they would lie on the ground"""
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not any(m.type == "ARMATURE" for m in o.modifiers) or any(k in o.name.lower() for k in ("robe", "chaps", "coat", "skirt", "shirt", "cloth", "ribbon", "fringe", "scabbard", "stitches")):
            continue
        g = [{v.index for v in o.vertex_groups if v.name[0] == s and any(k in v.name for k in ("Shin", "Foot", "Toe"))} for s in "LR"]
        if g[0] or g[1]:
            w = np.array([[sum(q.weight for q in v.groups if q.group in k) for k in g] for v in o.data.vertices]) > .5
            if w.any():
                out.append((o, w[:, 0], w[:, 1]))
    return out


def lowest(S):
    """height of the lowest point of both legs as they stand now"""
    dg, low = bpy.context.evaluated_depsgraph_get(), [1e9, 1e9]
    for o, *n in S:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        if len(me.vertices) == len(n[0]):
            X = np.empty(len(n[0]) * 3)
            me.vertices.foreach_get("co", X)
            M = np.array(e.matrix_world)
            z = X.reshape(-1, 3) @ M[2, :3] + M[2, 3]
            low = [min(a, float(z[k].min())) if k.any() else a for a, k in zip(low, n)]
        e.to_mesh_clear()
    return low


def turn(arm, bone, axis, deg):
    b = arm.pose.bones.get(bone)
    if b is None:
        return
    b.rotation_mode = "QUATERNION"
    if axis == "bend":                                          # a finger bends about its own X
        b.matrix_basis = b.matrix_basis @ Matrix.Rotation(math.radians(deg), 4, "X")
    else:
        m = b.matrix.copy()
        h = Matrix.Translation(m.to_translation())
        b.matrix = h @ Matrix.Rotation(math.radians(deg), 4, Vector(axis)) @ h.inverted() @ m
    bpy.context.view_layer.update()


def put(arm, pose):
    """turns the joints on top of the pose the figure stands in and sets it down on the ground, on both legs"""
    import stuff
    arm.location.z = 0
    bpy.context.view_layer.update()
    S = soles()
    z0 = min(lowest(S))
    for bone, axis, deg in POSES[pose]:
        turn(arm, bone, axis, deg)
    for _ in range(3 if pose in LEVEL else 0):
        l, r = lowest(S)
        for bone, k in LEVEL[pose]:
            turn(arm, bone, Y, k * max(-9, min(9, (l - r) / stuff.UNIT / .8)))
    l, r = lowest(S)
    print("TEST %s: left leg %.1f cm above the right one" % (pose, (l - r) / stuff.UNIT), flush=True)
    arm.location.z = z0 - min(l, r)
    bpy.context.view_layer.update()


def skeleton(arm, only=None):
    """the bones as they stand now, as slim eight-sided pointers with a ball at every joint: one mesh per colour (game bones, our finger and eye bones)"""
    import stuff
    U = stuff.UNIT
    out = []
    own = lambda n: n[1:-1] in ("Thumb", "Index", "Middle", "Ring", "Little") or n[1:] == "Eye"
    for kind, colour in ((False, (1.0, .42, .05)), (True, (.10, .75, 1.0))):
        V, F = [], []
        for b in arm.pose.bones:
            if own(b.name) != kind or (only and b.name not in only):
                continue
            a, e = np.array(b.head), np.array(b.tail)
            kids = [c for c in b.children if own(c.name) == kind and (not only or c.name in only)]
            if not kind and len(kids):                          # the pointer runs to the next joint, not along the length that Blender gives a bone
                e = np.array(max(kids, key=lambda c: (np.array(c.head) - a) @ (e - a)).head)
            L = np.linalg.norm(e - a)
            r = min(.10 * L, 1.5 * U) if L > 1.2 * U else .22 * U
            d = (e - a) / max(L, 1e-6)
            u = np.cross(d, (0, 0, 1.0) if abs(d[2]) < .9 else (0, 1.0, 0)); u /= np.linalg.norm(u); w = np.cross(d, u)
            n = len(V)
            V += [a, e] + [a + d * L * .16 + (u * math.cos(k * math.pi / 2) + w * math.sin(k * math.pi / 2)) * r for k in range(4)]
            F += [(n, n + 2 + k, n + 2 + (k + 1) % 4) for k in range(4)] + [(n + 1, n + 2 + (k + 1) % 4, n + 2 + k) for k in range(4)]
            R = (.9 if not kind else .32) * U                   # the joint
            m, k0 = 8, len(V)
            for i in range(m // 2 + 1):
                for j in range(m):
                    t, p = math.pi * i / (m // 2), 2 * math.pi * j / m
                    V.append(a + R * np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)]))
            F += [(k0 + i * m + j, k0 + (i + 1) * m + j, k0 + (i + 1) * m + (j + 1) % m, k0 + i * m + (j + 1) % m) for i in range(m // 2) for j in range(m)]
        me = bpy.data.meshes.new("bones")
        me.from_pydata([tuple(float(x) for x in v) for v in V], [], F)
        mt = bpy.data.materials.new("bones")
        mt.use_nodes = True
        t = mt.node_tree
        t.nodes.clear()
        s, g = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeNewGeometry")
        s.inputs["Color"].default_value = (*colour, 1)
        x = t.nodes.new("ShaderNodeVectorMath"); x.operation = "DOT_PRODUCT"; x.inputs[1].default_value = (.35, -.35, .85)
        y = t.nodes.new("ShaderNodeMapRange"); y.inputs["From Min"].default_value, y.inputs["From Max"].default_value, y.inputs["To Min"].default_value, y.inputs["To Max"].default_value = -1, 1, .25, 1.6
        t.links.new(g.outputs["Normal"], x.inputs[0]); t.links.new(x.outputs["Value"], y.inputs["Value"]); t.links.new(y.outputs["Result"], s.inputs["Strength"])
        t.links.new(s.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        me.materials.append(mt)
        o = bpy.data.objects.new("bones", me)
        bpy.context.scene.collection.objects.link(o)
        out.append(o)
    return out


def report(arm):
    """weights of everything that hangs on the skeleton"""
    bones = {b.name for b in arm.data.bones}
    for o in bpy.data.objects:
        if o.type != "MESH" or not any(m.type == "ARMATURE" for m in o.modifiers):
            continue
        g = {v.index: v.name for v in o.vertex_groups}
        n, s = np.zeros(len(o.data.vertices), int), np.zeros(len(o.data.vertices))
        for i, v in enumerate(o.data.vertices):
            w = [q.weight for q in v.groups if g.get(q.group) in bones and q.weight > 0]
            n[i], s[i] = len(w), sum(w)
        bad = int((n == 0).sum()), int((n > 4).sum()), int((np.abs(s - 1) > .01).sum())
        print("RIG %-22s %7d points, %2d bones, without weight %d, more than four %d, sum not 1: %d" % (o.name[:22], len(n), len(g), *bad), flush=True)
