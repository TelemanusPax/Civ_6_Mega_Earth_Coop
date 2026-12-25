"""The photo studio for people: lights as a portrait photographer sets them, lens, and helpers that put numpy meshes and hair into the scene. Lengths in cm times stuff.UNIT."""
import math, os
import bpy
import numpy as np
from mathutils import Vector
from kit import studio
import stuff


def mesh(name, P, Q, mats, attrs=None, uv=None, normals=None, slot=None):
    m = bpy.data.meshes.new(name)
    P, Q = np.asarray(P, np.float32) * stuff.UNIT, np.asarray(Q, np.int32)
    m.vertices.add(len(P))
    m.vertices.foreach_set("co", P.ravel())
    m.loops.add(Q.size)
    m.loops.foreach_set("vertex_index", Q.ravel())
    m.polygons.add(len(Q))
    m.polygons.foreach_set("loop_start", np.arange(0, Q.size, Q.shape[1], dtype=np.int32))
    m.polygons.foreach_set("use_smooth", np.ones(len(Q), bool))
    for x in mats if isinstance(mats, (list, tuple)) else [mats]:
        m.materials.append(x)
    if slot is not None:
        m.polygons.foreach_set("material_index", np.asarray(slot, np.int32))
    m.update(calc_edges=True)
    for k, v in (attrs or {}).items():
        a = m.attributes.new(k, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.asarray(v, np.float32).ravel())
    if uv is not None:
        l = m.uv_layers.new(name="UVMap")
        l.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if normals is not None:
        m.normals_split_custom_set_from_vertices(np.asarray(normals, np.float32))
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    return o


def strands(name, h, mat, rest=None):
    """hair curves from dict(P=(n, points, 3), r=(root, tip) in cm)"""
    P = np.asarray(h["P"], np.float32) * stuff.UNIT
    n, k = P.shape[:2]
    c = bpy.data.hair_curves.new(name)
    c.add_curves([k] * n)
    c.attributes["position"].data.foreach_set("vector", P.ravel())
    r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT")
    a, b = h["r"]
    t = np.linspace(0, 1, k)
    w = a + (b - a) * t ** 2.2
    r.data.foreach_set("value", (np.tile(w, n) * stuff.UNIT).astype(np.float32))
    c.materials.append(mat)
    o = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(o)
    return o


def lights(center, az, r=1.0, key=1.0, fill=.10, rim=.9, warm=(1, .965, .92), side=1, catch=.10, amb=.10, tint=(.80, .89, 1)):
    """center: what is lit (cm); az: direction of the camera in degrees; r: size of the scene (1 = a head)"""
    for x in [x for x in bpy.data.objects if x.type == "LIGHT"]:
        bpy.data.objects.remove(x)
    U = stuff.UNIT
    c = np.array(center, float)

    def at(a, h, d):
        a, h = math.radians(az + a), math.radians(h)
        return (c + d * np.array([math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)])) * U
    k = (100 * r * U / 100) ** 2 * 1.0
    studio.area("key", at(-42 * side, 34, 105 * r), c * U, (62 * r * U, 78 * r * U), 9.5e4 * key * k / 1e0, warm)
    studio.area("fill", at(48 * side, 6, 150 * r), c * U, (150 * r * U, 150 * r * U), 9.5e4 * fill * 1.9 * k, tint)
    studio.area("rim", at(148 * side, 38, 110 * r), c * U, (34 * r * U, 90 * r * U), 9.5e4 * rim * .55 * k, (1, .95, .9))
    studio.area("catch", at(-16 * side, 20, 140 * r), c * U, (26 * r * U, 32 * r * U), 9.5e4 * catch * k, warm)        # seen in the eyes
    for x in bpy.data.objects:
        if x.type == "LIGHT":
            x.visible_camera = False
    w = bpy.context.scene.world or bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    o, m, lp = t.nodes.new("ShaderNodeOutputWorld"), t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeLightPath")
    a, b = t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeBackground")
    a.inputs[0].default_value, a.inputs[1].default_value = (*tint, 1), amb
    # the wall behind: darker to the edges
    tc, mp, g, cr = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeMapping"), t.nodes.new("ShaderNodeTexGradient"), t.nodes.new("ShaderNodeValToRGB")
    g.gradient_type = "SPHERICAL"
    mp.vector_type = "POINT"
    mp.inputs["Location"].default_value, mp.inputs["Scale"].default_value = (-.60, -.62, 0), (1.15, 1.05, 0)
    t.links.new(tc.outputs["Window"], mp.inputs[0])
    t.links.new(mp.outputs[0], g.inputs[0])
    t.links.new(g.outputs[1], cr.inputs[0])
    e = cr.color_ramp.elements
    e[0].position, e[0].color = 0, (.012, .011, .010, 1)
    e[1].position, e[1].color = 1, (.105, .095, .083, 1)
    t.links.new(cr.outputs[0], b.inputs[0])
    t.links.new(lp.outputs["Is Camera Ray"], m.inputs[0])
    t.links.new(a.outputs[0], m.inputs[1])
    t.links.new(b.outputs[0], m.inputs[2])
    t.links.new(m.outputs[0], o.inputs[0])


def stage(az, tone=(.17, .16, .15), back=230.0, z=0.0, power=1.0, at=(0, 0, 0)):
    """seamless backdrop behind a standing figure, seen from az, with its own soft lights: key from the left, fill, two rims"""
    for x in [x for x in bpy.data.objects if x.type == "LIGHT" or x.name.startswith("backdrop")]:
        bpy.data.objects.remove(x)
    U = stuff.UNIT
    n = stuff.Net("backdrop")
    P = n.node("NewGeometry").outputs["Position"]
    k = n.add(.93, n.mul(n.noise(P, 60, 4, .6), .14))
    c = n.node("VectorMath", {0: tuple(tone), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    m = n.done(n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .85, "Specular IOR Level": .25}))
    a = math.radians(az)
    f, l = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
    r = 170.0
    q = [(500, 0)] + [(-back + 0, 0)] + [(-back - r * math.sin(t), r - r * math.cos(t)) for t in np.linspace(0, np.pi / 2, 16)[1:]] + [(-back - r, 900)]
    y = np.linspace(-900, 900, 9)
    V = np.array([[f * d + l * w + np.array([0, 0, h + z]) + np.asarray(at, float) for w in y] for d, h in q])
    i, j = np.meshgrid(np.arange(len(q) - 1), np.arange(len(y) - 1), indexing="ij")
    w = len(y)
    mesh("backdrop", V.reshape(-1, 3), np.stack([i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j], -1).reshape(-1, 4), m)
    mid = np.array([0, 0, 95.0]) + np.asarray(at, float)
    at = lambda dg, h, d: (mid + d * np.array([math.cos(math.radians(h)) * math.cos(a + math.radians(dg)), math.cos(math.radians(h)) * math.sin(a + math.radians(dg)), math.sin(math.radians(h))])) * U
    c = mid * U
    e = 1.0e6 * U * U * power
    studio.area("key", at(-44, 34, 330), c, (200 * U, 230 * U), 3.0 * e, (1, .97, .93))
    studio.area("fill", at(52, 8, 420), c, (300 * U, 300 * U), .55 * e, (.84, .91, 1))
    studio.area("rim", at(146, 34, 320), c, (120 * U, 230 * U), .95 * e, (1, .97, .94))
    studio.area("rim2", at(-152, 36, 340), c, (120 * U, 230 * U), .55 * e, (.88, .94, 1))
    for x in bpy.data.objects:
        if x.type == "LIGHT":
            x.visible_camera = False
    w = bpy.context.scene.world or bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    o, b = t.nodes.new("ShaderNodeOutputWorld"), t.nodes.new("ShaderNodeBackground")
    b.inputs[0].default_value, b.inputs[1].default_value = (.85, .92, 1, 1), .10
    t.links.new(b.outputs[0], o.inputs[0])


def camera(center, az, el, height, size, dist=160.0, dof=None):
    """height: cm of the subject that fill the picture from top to bottom"""
    for x in [x for x in bpy.data.objects if x.type == "CAMERA"]:
        bpy.data.objects.remove(x)
    U = stuff.UNIT
    c = np.array(center, float)
    a, e = math.radians(az), math.radians(el)
    p = c + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_height, cam.sensor_width = "VERTICAL", 24, 24
    cam.lens = 24 * dist / height
    cam.clip_start, cam.clip_end = 5 * U, 1e5 * U
    if dof:
        cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, dof[0] * U, dof[1]
    o = bpy.data.objects.new("cam", cam)
    bpy.context.scene.collection.objects.link(o)
    o.location = p * U
    o.rotation_euler = (Vector(c) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = o
    return o
