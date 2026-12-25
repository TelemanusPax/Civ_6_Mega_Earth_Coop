"""Game rigs and animations inside Blender. One Blender unit = one game unit; people face +X (horses face -Y), up is +Z.
Bones keep the game's names and rest pose, so a model skinned here fits the game's own animations."""
import glob, os, sys
import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import extract, gr2
from civ6_blp import GAME
# game bones run along their X axis, Blender bones along Y
C = Matrix(((0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
CI = C.inverted()
FPS = 30


def anim_file(name):
    for d in [GAME + r"\Base\Platforms\Windows\BLPs\SHARED_DATA"] + glob.glob(GAME + r"\DLC\*\Platforms\Windows\BLPs\SHARED_DATA"):
        p = os.path.join(d, "ANIMATION_" + name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def armature(name, sk, keep=None):
    """sk: extract.skeleton dict -> armature object. keep: bone names to keep (parents stay too)."""
    ar = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, ar)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    names, par = sk["names"], sk["parent"]
    kids = {i: [j for j in range(len(names)) if par[j] == i] for i in range(len(names))}
    eb = []
    for i, n in enumerate(names):
        b = ar.edit_bones.new(n)
        w = Matrix(sk["world"][i].tolist())
        length = 0.6
        for j in kids[i]:                       # as long as the way to the child that lies ahead
            v = Vector(sk["local"][j][:3, 3])
            if abs(v.x) > 0.2 and abs(v.x) > 1.5 * (abs(v.y) + abs(v.z)):
                length = max(length, abs(v.x))
        b.head, b.tail = (0, 0, 0), (0, length, 0)
        b.matrix = w @ C
        b.length = length
        eb.append(b)
        if par[i] >= 0:
            b.parent = eb[par[i]]
        b.use_connect = False
        b.inherit_scale = "FULL"
    bpy.ops.object.mode_set(mode="OBJECT")
    ob["civ_local"] = [float(x) for m in sk["local"] for r in m for x in r]
    ob["civ_names"] = list(names)
    ar.display_type = "STICK"
    return ob


def action(ob, anim, name=None, start=0, root_motion=True):
    """bakes one game animation onto the armature as an action; returns (action, frames). root_motion=False: on the spot"""
    clear(ob)                                   # bones this animation does not move must not keep the last pose
    g = gr2.GR2(open(anim_file(anim), "rb").read())
    a = g.root["Animations"][0]
    n = max(1, int(round(a["Duration"] * FPS)))
    times = np.arange(n + 1) / FPS
    act = bpy.data.actions.new(name or anim)
    act.use_fake_user = True
    ob.animation_data_create()
    ob.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=ob.name)
    ob.animation_data.action_slot = slot
    bag = act.layers.new("Layer").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    names = list(ob["civ_names"])
    loc = np.array(ob["civ_local"]).reshape(-1, 4, 4)
    ts = a["TimeStep"]
    frames = np.arange(n + 1, dtype=float) + start
    for t in a["TrackGroups"][0]["TransformTracks"]:
        bn = t["Name"]
        if bn not in ob.pose.bones:
            continue
        rest = Matrix(loc[names.index(bn)].tolist())
        ri = rest.inverted()
        p = gr2.sample(fix(t["PositionCurve"], ts), times, 3, (0, 0, 0))
        q = gr2.sample(fix(t["OrientationCurve"], ts), times, 4, (0, 0, 0, 1), quat=True)
        s = gr2.sample(fix(t["ScaleShearCurve"], ts), times, 9, (1, 0, 0, 0, 1, 0, 0, 0, 1))
        if not root_motion and ob.data.bones[bn].parent is None:
            p, q = np.repeat(p[:1], n + 1, 0), np.repeat(q[:1], n + 1, 0)
        L, Q, S, last = [], [], [], None
        for i in range(n + 1):
            m = Quaternion((q[i][3], q[i][0], q[i][1], q[i][2])).to_matrix() @ Matrix(s[i].reshape(3, 3).T.tolist())
            m = m.to_4x4()
            m.translation = p[i]
            b = CI @ ri @ m @ C
            l, r, sc = b.decompose()
            if last is not None and r.dot(last) < 0:
                r = -r
            last = r
            L.append(l), Q.append(r), S.append(sc)
        pb = ob.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        path = 'pose.bones["%s"].' % bn
        for prop, dat, k in (("location", L, 3), ("rotation_quaternion", Q, 4), ("scale", S, 3)):
            v = np.array([list(x) for x in dat])
            flat = np.ptp(v, axis=0).max() < 1e-5
            if flat and np.allclose(v[0], (0, 0, 0) if k == 3 and prop == "location" else ((1, 0, 0, 0) if k == 4 else (1, 1, 1)), atol=1e-5):
                continue
            for c in range(k):
                fc = bag.fcurves.new(path + prop, index=c, group_name=bn)
                m = 1 if flat else n + 1
                fc.keyframe_points.add(m)
                co = np.empty(2 * m)
                co[0::2], co[1::2] = frames[:m], v[:m, c]
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", [1] * m)
                fc.update()
    twist(ob, bag, frames, names, loc)
    act["frames"] = n
    return act, n


def twist(ob, bag, frames, names, loc):
    """the game leaves the twist bones of the forearms still; here they take over part of the hand's turn, so wrists and sleeves do not wring"""
    par = {b.name: b.parent.name if b.parent else None for b in ob.data.bones}
    L = {n: Matrix(loc[i].tolist()).to_3x3().normalized() for i, n in enumerate(names)}
    c3, ci3 = C.to_3x3(), CI.to_3x3()

    def key(bone, i):
        q = [bag.fcurves.find('pose.bones["%s"].rotation_quaternion' % bone, index=k) for k in range(4)]
        return Quaternion([f.evaluate(frames[i]) if f else d for f, d in zip(q, (1, 0, 0, 0))]).to_matrix()
    for s in "LR":
        fore, hand = s + "Forearm", s + "Hand"
        if hand not in par or fore not in par:
            continue
        way, b = [], hand
        while b and b != fore:
            way.append(b)
            b = par[b]
        if b is None:
            continue
        rest = Matrix.Identity(3)
        for b in reversed(way):
            rest = rest @ L[b]
        ang = []
        for i in range(len(frames)):
            m = Matrix.Identity(3)
            for b in reversed(way):
                m = m @ L[b] @ c3 @ key(b, i) @ ci3
            q = (m @ rest.inverted()).to_quaternion()
            a = 2 * np.arctan2(q.x, q.w)
            ang.append((a + np.pi) % (2 * np.pi) - np.pi)
        ang = np.unwrap(ang)
        for t, part in (("ForearmTwist01", .40), ("ForearmTwist02", .80)):
            t = s + t
            if t not in par or t in way or bag.fcurves.find('pose.bones["%s"].rotation_quaternion' % t, index=0):
                continue
            ri = L[t].inverted()
            v = np.array([list((ci3 @ ri @ Matrix.Rotation(a * part, 3, "X") @ L[t] @ c3).to_quaternion()) for a in ang])
            v *= np.where((v[:, :1] < 0), -1, 1)
            ob.pose.bones[t].rotation_mode = "QUATERNION"
            for k in range(4):
                fc = bag.fcurves.new('pose.bones["%s"].rotation_quaternion' % t, index=k, group_name=t)
                fc.keyframe_points.add(len(frames))
                co = np.empty(2 * len(frames))
                co[0::2], co[1::2] = frames, v[:, k]
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))
                fc.update()


def fix(c, ts):
    """keyframe curves count frames, all others count seconds"""
    cd = c["CurveData"]
    if cd is not None and "Dimension" in cd and "Controls" in cd and len(cd["Controls"]):
        k = len(cd["Controls"]) // max(1, cd["Dimension"])
        head = next(v for n, v in cd.items() if n.startswith("CurveDataHeader"))
        if head["Format"] == 0:
            return {"CurveData": {"CurveDataHeader_x": {"Format": 1, "Degree": 1}, "Knots": np.arange(k) * ts, "Controls": cd["Controls"]}}
    return c


def clear(ob):
    for pb in ob.pose.bones:
        pb.matrix_basis = Matrix()


def game_mesh(u, i, arm=None, mat=None):
    """a mesh of a game unit as an object, skinned to arm by bone names"""
    m = u["meshes"][i]
    me = bpy.data.meshes.new("%s_%d" % (u["name"], i))
    me.from_pydata(m["co"].tolist(), [], m["tri"].tolist())
    uv = me.uv_layers.new(name="UVMap")
    li = np.empty(len(me.loops), int)
    me.loops.foreach_get("vertex_index", li)
    w = m["uv"][li].copy()
    w[:, 1] = 1 - w[:, 1]
    uv.data.foreach_set("uv", w.ravel())
    me.normals_split_custom_set_from_vertices(m["no"].tolist())
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    if arm is not None:
        sk, par = u["skeletons"][0]["names"], u["skeletons"][0]["parent"]
        bound = {q["mesh"]: q["bound"] for q in u["meshes"]}
        first = sum(n for k, n in bound.items() if k < m["mesh"])       # every part of the model has its own list of bones
        ids = u["boneids"][first:first + m["bound"]]

        def group(slot):
            b = ids[slot]
            while sk[b] not in arm.data.bones and par[b] >= 0:          # a bone that this skeleton lacks: its parent takes over
                b = par[b]
            return ob.vertex_groups.get(sk[b]) or ob.vertex_groups.new(name=sk[b])
        if "bi" not in m:
            group(0).add(list(range(len(m["co"]))), 1, "REPLACE")
        for slot in range(m["bi"].max() + 1) if "bi" in m else ():
            vg = group(slot)
            for c in range(4):
                sel = np.nonzero((m["bi"][:, c] == slot) & (m["bw"][:, c] > 0))[0]
                for v in sel:
                    vg.add([int(v)], float(m["bw"][v, c]), "ADD")
        md = ob.modifiers.new("Armature", "ARMATURE")
        md.object = arm
        ob.parent = arm
    return ob


def game_material(name, md, tint=None):
    """the game's own textures on a principled material (only for the units reused from the game). tint: colour (0..1) of the painted part"""
    T = os.path.join(extract.OUT, "tex")
    mt = bpy.data.materials.new(name)
    mt.use_nodes = True
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]

    def img(k, colour=False):
        n = md.get(k)
        f = n and os.path.join(T, n.replace("TEXTURE_", "") + ".png")
        if not f or not os.path.exists(f):
            return None
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(f, check_existing=True)
        t.image.alpha_mode = "CHANNEL_PACKED"
        if not colour:
            t.image.colorspace_settings.name = "Non-Color"
        return t

    def split(x):
        n = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(x.outputs["Color"], n.inputs[0])
        return n.outputs

    def mix(kind, a, c, fac):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", kind
        for i, v in ((0, fac), (6, a), (7, c)):
            if hasattr(v, "node"):
                nt.links.new(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[2]
    d = img("DiffuseTint", True)
    if d:
        c = d.outputs["Color"]
        if tint is not None:
            c = mix("MULTIPLY", c, tuple(tint) + (1,), d.outputs["Alpha"])
        ao = img("AOMap")
        if ao:
            c = mix("MULTIPLY", c, ao.outputs["Color"], .6)
        nt.links.new(c, b.inputs["Base Color"])
    g = img("Roughness")
    m = img("Metalness")
    if g:
        r = split(g)[1]
        if not m:                                               # skin, hair and hide: less of a wet shine
            q = nt.nodes.new("ShaderNodeMath")
            q.operation = "MULTIPLY_ADD"
            q.inputs[1].default_value, q.inputs[2].default_value = .68, .32
            nt.links.new(r, q.inputs[0])
            r = q.outputs[0]
        nt.links.new(r, b.inputs["Roughness"])
    if m:
        nt.links.new(m.outputs["Color"], b.inputs["Metallic"])
    o = img("Opacity")
    if o:
        nt.links.new(o.outputs["Color"], b.inputs["Alpha"])
    nm = img("LeanMap0")
    if nm:
        x = split(nm)
        com = nt.nodes.new("ShaderNodeCombineColor")
        nt.links.new(x[0], com.inputs[0])
        iv = nt.nodes.new("ShaderNodeMath")
        iv.operation = "SUBTRACT"
        iv.inputs[0].default_value = 1
        nt.links.new(x[1], iv.inputs[1])
        nt.links.new(iv.outputs[0], com.inputs[1])
        com.inputs[2].default_value = 1
        n = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(com.outputs[0], n.inputs["Color"])
        nt.links.new(n.outputs[0], b.inputs["Normal"])
    return mt


def ride(child, parent, bone, offset=None, scale=1.0):
    """fixes an armature to a bone of another one (rider on horse, crew at the gun), as the game's attachment points do"""
    child.parent, child.parent_type, child.parent_bone = parent, "BONE", bone
    off = Matrix(np.asarray(offset if offset is not None else np.eye(4)).tolist())
    child.matrix_parent_inverse = Matrix.Translation((0, -parent.data.bones[bone].length, 0)) @ CI @ off
    child.location, child.rotation_euler, child.scale = (0, 0, 0), (0, 0, 0), (scale,) * 3
