"""Runs inside Blender: grey clay pictures of people. job: people = list of dicts for mh.shape, views = az:el, crop = head or body, out"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import numpy as np
import bpy
from mathutils import Vector
from kit import studio
import mh


def mesh(name, V, F, mat=None, sub=2):
    m = bpy.data.meshes.new(name)
    m.from_pydata(V.tolist(), [], F.tolist())
    m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), bool))
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    if sub:
        s = o.modifiers.new("sub", "SUBSURF")
        s.levels = s.render_levels = sub
    if mat:
        m.materials.append(mat)
    return o


def clay(color=(.42, .40, .38), rough=.55):
    m = bpy.data.materials.new("clay")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = .35
    return m


def main():
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    studio.clean()
    size = job.get("size", [520, 640])
    studio.engine("CYCLES", job.get("samples", 32), size)
    mat, eye = clay(), clay((.7, .7, .7), .15)
    head = job.get("crop", "head") == "head"
    step = 60 if head else 110
    P = []
    for i, p in enumerate(job["people"]):
        V = mh.shape(**p)
        J = mh.joints(V)
        o = np.array([0, i * 400.0, 0])
        for g, m, s in (("body", mat, 2), ("helper-l-eye", eye, 2), ("helper-r-eye", eye, 2)):
            v, f, _ = mh.part(V, g)
            mesh(g, v + o, f, m, s)
        top = mh.part(V)[0][:, 2].max()
        P.append((o, J, top))
        print("PERSON %d height %.1f cm, head joint z %.1f" % (i, top, J["head"][2]))
    w = studio.world(.35, 40)
    t = w.node_tree
    lp, mx, bg = t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (.055, .055, .06, 1)
    o = next(n for n in t.nodes if n.type == "OUTPUT_WORLD")
    a = o.inputs[0].links[0].from_socket
    t.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
    t.links.new(a, mx.inputs[1])
    t.links.new(bg.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], o.inputs[0])
    k = 0
    for i, (o, J, top) in enumerate(P):
        c = o + (np.array([J["head"][0] + 2, 0, top - 12.5]) if head else np.array([0, 0, top * .5]))
        d = (150, 24) if head else (900, 200)
        for v in job["views"]:
            az, el = [math.radians(float(x)) for x in v.split(":")]
            e = c + d[0] * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            for x in [x for x in bpy.data.objects if x.type in ("LIGHT", "CAMERA")]:
                bpy.data.objects.remove(x)
            cam = studio.camera(e, c, 85, size)
            cam.data.clip_end = 1e5
            cam.data.lens = 36 * d[0] / (d[1] * 1.32) if size[1] > size[0] else 85
            r = 1 if head else 6
            R = lambda a, b, l: c + l * r * np.array([math.cos(b) * math.cos(az + a), math.cos(b) * math.sin(az + a), math.sin(b)])
            studio.area("key", R(-.75, .75, 90), c, (50 * r, 50 * r), 42000 * r * r)
            studio.area("fill", R(1.1, .15, 110), c, (90 * r, 90 * r), 9000 * r * r, (.85, .92, 1))
            studio.area("rim", R(2.7, .6, 90), c, (30 * r, 60 * r), 40000 * r * r)
            studio.render(job["out"] % k)
            k += 1


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(3)
