"""Runs inside Blender for look.py: builds a model file, puts it on the stage and takes the pictures."""
import json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import bpy
from kit import studio
from inside_fn import animate, family, figures, load, meshes


def main():
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    sc = studio.clean()
    t = time.time()
    m = load(job["file"])
    x = m.build(**job["args"])
    figs, loose = figures(x)
    obs = meshes(figs, loose)
    show = {**getattr(m, "SHOW", {}), **(figs[0].show if figs else {})}
    tri = sum(len(p.lv) - 2 * (len(p.fs) - 1) for f in figs for p in f.parts.values())
    print("BUILT in %.1f s, %d triangles, %d objects" % (time.time() - t, tri, len(obs)))
    n = animate(figs, job["anim"] or getattr(m, "SHOW", {}).get("anim") or {}) if figs else 0
    if n:
        print("ANIMATION has %d frames" % n)
        sc.frame_start, sc.frame_end = 0, n
    frames = job["frames"] or [show.get("frame", 0)]
    size = job["size"]
    studio.engine("CYCLES", job["samples"], size)
    sc.frame_set(frames[0])
    bpy.context.view_layer.update()
    lo, hi = studio.bounds(obs, frames[:4])
    print("SIZE x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f" % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
    target = None
    if job["target"]:
        if job["target"][0] in "-0123456789":
            target = [float(v) for v in job["target"].split(",")]
        else:
            b = next(f.arm for f in figs if job["target"] in f.arm.pose.bones)
            target = list(b.matrix_world @ b.pose.bones[job["target"]].matrix.translation)
    zoom = job["zoom"]
    ground = job["ground"] or show.get("ground") or ("grass" if figs else "none")
    front = show.get("front", 0)
    first = True
    for i, v in enumerate(job["views"]):
        v = v.replace("m", "-") if ":" in v else v
        v = tuple(float(k) for k in v.split(":")) if ":" in v else v
        old = sc.camera
        cam = studio.frame_camera(lo, hi, v, size, show.get("lens", 85), show.get("margin", 1.08), front, target, zoom)
        if first:
            r = max(float(np.hypot(hi[0] - lo[0], hi[1] - lo[1])) / 2 * 1.15, (hi[2] - lo[2]) * .55)
            studio.stage(ground, ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), r, min(0, lo[2]) if ground not in ("sea", "river", "air", "none") and not figs else show.get("z", 0), light=job["light"])
            first = False
        elif old:
            keep = bpy.data.objects
        for j, f in enumerate(frames):
            sc.frame_set(f)
            p = job["tiles"] % (i, j)
            studio.render(p)
            print("TILE " + p)
    if job["blend"]:
        os.makedirs(os.path.dirname(job["blend"]), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
        print("BLEND " + job["blend"])


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(3)
