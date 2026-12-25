"""Clips of a finished man. Outside Blender: python film.py usa [turn turn-aim idle run shoot] [--size 640x960 --samples 24 --turn 72 --step 1 --queue lead]
-> build/u3d/shots/men/<name>_<clip>.mp4 ; "turn" is a slow turn of the man in his default pose (stand.py), "turn-<pose>" in another one, with every picture kept as a JPEG too; the frame fits itself round him and his weapon.
idle, run, shoot and so on are clips of the game's own figures (they still have to be carried over to our skeleton). Inside Blender: the job of main()"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]

CLIPS = dict(idle=("Musketman_IdleA", 0, 1), run=("Conquistador_RunFwdA", 0, 1), shoot=("Musketman_Shoot", 0, 1), load=("Musketman_ShootAndReload", 0, 1), death=("Redcoat_DeathA", 0, 1))
OWN = dict(qing=dict(idle=("Archer_StandingIdleA", 0, 1), run=("UnitMedium_RunCombat_BowAndArrowA", 0, 1), shoot=("Archer_FireArrowStraightA", 0, 1), load=("Archer_DuckAndStepBackA", 0, 1)))
VIEW = dict(idle="-14:4:212:3,0,95", run="-52:5:215:3,0,92", shoot="-52:5:215:8,0,92", load="-40:5:215:6,0,92", death="-60:14:270:-20,0,70", turn="-10:4:216:0,0,92")
HIGH = dict(lakota=18, qing=6, russia=14, usa=8, ottoman=8)                        # headdresses need room above


def outside():
    import argparse
    from look import blender, OUT
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("clips", nargs="*", default=["idle", "run", "shoot"])
    for k, d in dict(size="640x960", samples="24", step="1", queue="lead", frames="", turn="72", view="").items():
        a.add_argument("--" + k, default=d)
    a = a.parse_args()
    J = []
    for c in a.clips:
        turn, _, pose = c.partition("-")
        anim, x, y = ("", 0, 1) if turn == "turn" else OWN.get(a.name, {}).get(c) or CLIPS[c]
        v = (a.view or VIEW[turn if turn == "turn" else c]).split(":")
        h = 0 if a.view else HIGH.get(a.name, 0)
        w = v[3].split(",")
        J.append(dict(name=c, anim=anim, span=[x, y], view=[float(v[0]), float(v[1]), float(v[2]) + h], center=[float(w[0]), float(w[1]), float(w[2]) + h * .45], turn=int(a.turn) if turn == "turn" else 0, pose=pose or "stand", auto=turn == "turn" and not a.view))
    d = os.path.join(OUT, "shots", "men")
    os.makedirs(d, exist_ok=True)
    job = dict(file=os.path.join(OUT, "wardrobe", a.name + ".pkl"), out=os.path.join(d, a.name), clips=J, size=[int(q) for q in a.size.split("x")], samples=int(a.samples), step=int(a.step), frames=a.frames)
    code, lines = blender(os.path.join("real", "film.py"), job, queue=a.queue)
    print("\n".join(l for l in lines if not l.startswith("RENDER ")))
    return code


def encode(shots, size, path, fps, gop=0):
    """pictures -> MP4 (H.264); gop=1: every picture a key picture, so that a page can jump to any of them at once"""
    import bpy
    old = bpy.context.window.scene if bpy.context.window else None
    sc = bpy.data.scenes.new("film")
    if old:
        bpy.context.window.scene = sc
    s = sc.sequence_editor_create().strips.new_image("film", shots[0], 1, 1)
    for p in shots[1:]:
        s.elements.append(os.path.basename(p))
    s.frame_final_duration = len(shots)
    sc.frame_start, sc.frame_end = 1, len(shots)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = size[0], size[1], 100, fps
    r.use_sequencer, r.use_compositing = True, False
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    f = r.image_settings
    if hasattr(f, "media_type"):
        f.media_type = "VIDEO"
    f.file_format = "FFMPEG"
    q = r.ffmpeg
    q.format, q.codec, q.constant_rate_factor, q.ffmpeg_preset, q.gopsize, q.audio_codec = "MPEG4", "H264", "HIGH", "BEST", gop or fps, "NONE"
    r.use_file_extension = False
    r.filepath = path
    bpy.ops.render.render(animation=True, scene=sc.name)
    if old:
        bpy.context.window.scene = old
    bpy.data.scenes.remove(sc)


def frame(size):
    """(centre, height) of a picture in which everything stays that a figure turns round itself: man, weapon and trimmings as they stand now"""
    import bpy
    import numpy as np
    import stuff
    dg, V = bpy.context.evaluated_depsgraph_get(), []
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.hide_render or o.name.startswith("backdrop"):
            continue
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        X = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", X)
        M = np.array(e.matrix_world)
        X = X.reshape(-1, 3)[::3] @ M[:3, :3].T + M[:3, 3]
        e.to_mesh_clear()
        if len(X):
            V.append(X / stuff.UNIT)
    V = np.concatenate(V)
    lo, hi = V.min(0), V.max(0)
    c = (lo + hi) / 2
    r = np.hypot(*(V[:, :2] - c[:2]).T).max()
    h = max(2.1 * r * size[1] / size[0], (hi[2] - lo[2]) * 1.12)
    print("FRAME from %s to %s, radius %.0f, height %.0f" % (lo.round(), hi.round(), r, h), flush=True)
    return np.array([c[0], c[1], c[2] + .012 * h]), h


def inside():
    import pickle, shutil
    import bpy
    import numpy as np
    from kit import studio
    import dress, fabric, plant, portrait, studio2, stuff
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    stuff.UNIT = dress.CM
    t0 = time.time()
    studio.clean()
    fabric.CACHE.clear()
    d = pickle.load(open(job["file"], "rb"))
    d["who"] = os.path.splitext(os.path.basename(job["file"]))[0]
    size, floor = job["size"], d.get("floor", -.75)
    studio.engine("CYCLES", job["samples"], size)
    sc = bpy.context.scene
    sc.view_settings.look = "AgX - Medium High Contrast"
    c = sc.cycles
    c.use_denoising, c.max_bounces, c.transmission_bounces, c.transparent_max_bounces, c.diffuse_bounces, c.glossy_bounces = True, 6, 4, 16, 2, 2
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 95
    f = dress.figure_of(d, dict(job, shots=["x"], level=job.get("level", 3)), False)
    if any(not q["turn"] for q in job["clips"]):
        plant.Planted(f, d["bones"], [p for p in d["pieces"] if p.get("W") is not None], floor)
    print("READY %.0f s" % (time.time() - t0), flush=True)
    for q in job["clips"]:
        if q["turn"]:
            n = 1
            dress.stood(f, d["who"], q["pose"])
            sc.frame_set(1)
            P = f.arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones
            P = {b.name: b.matrix_basis.copy() for b in P}
            f.arm.animation_data_clear()                        # nothing moves from here on: Blender need not work him out again for every picture
            for b in f.arm.pose.bones:
                b.matrix_basis = P[b.name]
            bpy.context.view_layer.update()
        else:
            n = f.play(q["anim"])[1]
        F = [q["span"][0]] * q["turn"] if q["turn"] else list(range(q["span"][0], (n if q["span"][1] == 1 else q["span"][1]), job["step"]))
        if job["frames"]:
            F = F[:int(job["frames"])]
        way = []
        for t in F:                                             # where he goes: the camera follows in a straight line
            sc.frame_set(int(t))
            way.append(np.array(f.arm.pose.bones["Pelvis"].head) / stuff.UNIT)
        way = np.array(way) * (1, 1, 0) * (0 if q["turn"] else 1)
        if q["auto"]:
            mid, q["view"][2] = frame(size)
            q["center"], way = [0, 0, float(mid[2])], way + mid * (1, 1, 0)
        u = np.linspace(-1, 1, len(F)) if len(F) > 1 else np.zeros(1)
        k = [np.polyfit(u, way[:, i], 1) if len(F) > 3 and not q["turn"] else (0, way[:, i].mean()) for i in range(3)]
        tmp = os.path.join(job["out"] + "_" + q["name"])
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        shots, t1, hub = [], time.time(), None
        for j, t in enumerate(F):
            shots.append(os.path.join(tmp, "%03d.jpg" % j))
            sc.render.filepath = shots[-1]
            if hub:                                             # only camera, lights and backdrop go round him: that is seven times as fast
                hub.rotation_euler.z = np.radians(360 * j / len(F))
                bpy.ops.render.render(write_still=True)
                continue
            at = np.array([a * u[j] + b for a, b in k])
            sc.frame_set(int(t))
            bpy.context.view_layer.update()
            az = q["view"][0] + (360 * j / len(F) if q["turn"] else 0)
            cam = studio2.camera(np.array(q["center"]) + at, az, q["view"][1], q["view"][2], size, dist=max(160.0, q["view"][2] * 3.4))
            if j == 0:
                bpy.context.view_layer.update()
                b = f.arm.pose.bones["Head"]
                portrait.contact(cam, 6 if q["name"] in ("idle", "turn") else 0, d["shift"], b.matrix @ f.arm.data.bones["Head"].matrix_local.inverted())
            studio2.stage(az, z=floor, power=.64, at=at)
            if q["turn"]:
                hub = bpy.data.objects.new("hub", None)
                sc.collection.objects.link(hub)
                hub.location = np.array([at[0], at[1], 0]) * stuff.UNIT
                bpy.context.view_layer.update()
                for o in sc.objects:
                    if o.type in ("LIGHT", "CAMERA") or o.name.startswith("backdrop"):
                        o.parent, o.matrix_parent_inverse = hub, hub.matrix_world.inverted()
            bpy.ops.render.render(write_still=True)
        if hub:
            bpy.data.objects.remove(hub)
        print("CLIP %s %s %d pictures, %.2f s each, game length %.1f s" % (q["name"], q["anim"], len(F), (time.time() - t1) / len(F), n / 30), flush=True)
        encode(shots, size, tmp + ".mp4", 12 if q["turn"] else 30 // job["step"], int(bool(q["turn"])))
        print("FILM", tmp + ".mp4", os.path.getsize(tmp + ".mp4") // 1024, "KB", flush=True)
        if not q["turn"]:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if "--" in sys.argv:
        try:
            inside()
        except Exception:
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            os._exit(3)
    else:
        sys.exit(outside())
