"""opens the finished Blender files and counts points without bones, with more than four bones, or whose weights do not add up to 1: blender -b --factory-startup -P rigcheck.py -- files"""
import bpy, sys, os
import numpy as np
for f in sys.argv[sys.argv.index("--") + 1:]:
    bpy.ops.wm.open_mainfile(filepath=f)
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    n = p = none = many = off = loose = 0
    names = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        arm = [m for m in o.modifiers if m.type == "ARMATURE" and m.object]
        if not arm:
            q = o.parent_type == "BONE" and bool(o.parent_bone)
            if not q:
                loose += 1
                names.append(o.name)
            continue
        bones = {b.name for b in arm[0].object.data.bones}
        ok = np.array([g.name in bones for g in o.vertex_groups] or [False])
        n += 1
        c = np.zeros(len(o.data.vertices)); s = np.zeros(len(o.data.vertices))
        for i, v in enumerate(o.data.vertices):
            w = [g.weight for g in v.groups if ok[g.group] and g.weight > 1e-6]
            c[i], s[i] = len(w), sum(w)
        p += len(c)
        a, b, d = int((c == 0).sum()), int((c > 4).sum()), int((np.abs(s - 1) > .01).sum())
        none, many, off = none + a, many + b, off + d
        if a or b or d:
            names.append("%s (%d/%d/%d)" % (o.name, a, b, d))
    print("RIGCHECK %s: %d skeleton with %d bones, %d meshes, %d points | without bone %d, more than four %d, sum not one %d | meshes without skeleton %d %s" % (os.path.basename(f), len(rigs), sum(len(r.data.bones) for r in rigs), n, p, none, many, off, loose, names[:8]), flush=True)
