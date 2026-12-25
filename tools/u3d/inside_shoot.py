"""Runs inside Blender for shoot.py: one finished unit -> tiles for a review sheet, or the gallery's still, film and .blend file."""
import json, math, os, shutil, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import bpy
from kit import moves, studio
from inside_fn import animate, figures, load, meshes
FPS = 15                                        # the game's animations have 30 frames per second; every second one is shown


def times(kind, figs, n):
    """the moments of an animation that are pictured, and how often each picture is shown"""
    k = [f.moves.get(kind, "").lstrip("!") for f in figs]
    a, b = next((moves.SPAN[x] for x in k if x in moves.SPAN), (0, n))
    if kind in ("run", "idle"):
        m = max(4, round(n / 2))
        t = np.linspace(0, n, m, endpoint=False)
        return list(t) * max(1, round(2.0 * FPS / m))
    t = list(np.arange(a, b + .01, 2))[:75]
    return t + t[-1:] * (10 if kind == "death" else 4)


def moment(t):
    bpy.context.scene.frame_set(int(t), subframe=float(t - int(t)))


def scene(figs, obs, show, view, size, frames, light=1.0, target=None, zoom=1.0, round_=False):
    """camera, lamps and ground for the figures as they move"""
    lo, hi = studio.bounds(obs, [int(f) for f in frames])
    if round_:                                  # room for a full turn
        c, r = (lo + hi) / 2, float(np.hypot(hi[0] - lo[0], hi[1] - lo[1])) / 2 * .94
        lo2, hi2 = np.array([c[0] - r, c[1] - r, lo[2]]), np.array([c[0] + r, c[1] + r, hi[2]])
    else:
        lo2, hi2 = lo, hi
    for o in [o for o in bpy.data.objects if o.get("stage")]:
        bpy.data.objects.remove(o)
    old = set(bpy.data.objects)
    cam = studio.frame_camera(lo2, hi2, view, size, show.get("lens", 85), show.get("margin", 1.08), show.get("front", 0), target, zoom)
    if round_:
        v = [math.radians(x) for x in view]
        cc = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
    r = max(float(np.hypot(hi[0] - lo[0], hi[1] - lo[1])) / 2 * 1.15, (hi[2] - lo[2]) * .55)
    studio.stage(show.get("ground") or "grass", ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), r, show.get("z", 0), light=light)
    for o in set(bpy.data.objects) - old:
        o["stage"] = 1
    return cam, (lo + hi) / 2


def spin(centre, n):
    """camera and lamps go once round the figure"""
    e = bpy.data.objects.new("spin", None)
    bpy.context.scene.collection.objects.link(e)
    e["stage"] = 1
    e.location = centre
    bpy.context.view_layer.update()
    for o in bpy.data.objects:
        if o.get("stage") and o.type in ("CAMERA", "LIGHT"):
            o.parent = e
            o.matrix_parent_inverse = e.matrix_world.inverted()
    return e


def views(show, kind="hero"):
    v = show.get("view", kind)
    if isinstance(v, str) and ":" in v:
        v = [float(x) for x in v.split(":")]
    return studio.VIEWS[v] if isinstance(v, str) else tuple(v)


def tiles(job, figs, obs, show):
    """hero, back, face, run, attack: small pictures for the reviewers"""
    size, out = job["size"], []
    studio.engine("CYCLES", 20, size)
    man = "Head" in figs[-1].names and show.get("face", True)

    def take(name, **kw):
        p = os.path.join(job["tmp"], name + ".png")
        studio.render(p)
        out.append(p)
    az, el = views(show)
    n = animate(figs, show.get("anim") or "idle")
    f0 = show.get("frame", 0)
    moment(f0)
    scene(figs, obs, show, (az, el), size, [f0])
    take("hero")
    scene(figs, obs, show, (az + 150, max(el, 12)), size, [f0])
    take("back")
    if man:
        b = figs[-1].arm
        at = b.matrix_world @ b.pose.bones["Head"].matrix.translation
        scene(figs, obs, show, (az * .8, 4), size, [f0], target=[at[0], at[1], at[2] + .2], zoom=3.4 if len(figs) == 1 else 5.5)
        take("face")
    else:
        scene(figs, obs, show, (90, 6), size, [f0])
        take("side")
    for kind, part in (("run", .35), ("attack", .33)):
        n = animate(figs, kind)
        t = times(kind, figs, n)
        t = t[int(len(t) * part)] if kind == "attack" else n * part
        moment(t)
        scene(figs, obs, show, (az, el), size, [int(t)])
        moment(t)
        take(kind)
    return out


def film(job, figs, obs, show):
    size, shots, parts = job["film"], [], []
    studio.engine("CYCLES", job.get("film_samples", 14), size)
    az, el = views(show)
    d = job["tmp"]
    k = 0
    for kind in job.get("kinds") or ("turn", "run", "attack", "death"):
        own = "idle" if kind == "turn" else kind
        if not any(own in f.moves for f in figs):
            continue
        n = animate(figs, own)
        if not n:
            continue
        if kind == "turn":
            m = 44
            ts = [i * 2 % max(n, 1) for i in range(m)]
            cam, c = scene(figs, obs, show, (az, el), size, [0, n // 2], round_=True)
            e = spin(c, m)
            first = math.radians(az + 38)
        else:
            ts = times(kind, figs, n)
            u = sorted(set(ts))
            scene(figs, obs, show, (az, el), size, [u[int(i)] for i in np.linspace(0, len(u) - 1, min(5, len(u)))])
        start, done = len(shots), {}
        for i, t in enumerate(ts):
            if kind == "turn":
                e.rotation_euler[2] = 2 * math.pi * i / m
                studio.turn_world(first + 2 * math.pi * i / m)
            elif t in done:
                shots.append(done[t])
                continue
            moment(t)
            p = os.path.join(d, "f%04d.jpg" % k)
            k += 1
            studio.render(p)
            done[t] = p
            shots.append(p)
        parts.append((kind, start / FPS, len(shots) / FPS))
    encode(shots, size, job["out"] + ".mp4")
    return parts


def encode(shots, size, path):
    """pictures -> MP4 (H.264)"""
    sc = bpy.data.scenes.new("film")
    bpy.context.window.scene = sc if bpy.context.window else bpy.context.scene
    ed = sc.sequence_editor_create()
    s = ed.strips.new_image("film", shots[0], 1, 1)
    for p in shots[1:]:
        s.elements.append(os.path.basename(p))
    s.frame_final_duration = len(shots)
    sc.frame_start, sc.frame_end = 1, len(shots)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = size[0], size[1], 100, FPS
    r.use_sequencer, r.use_compositing = True, False
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    f = r.image_settings
    if hasattr(f, "media_type"):
        f.media_type = "VIDEO"
    f.file_format = "FFMPEG"
    q = r.ffmpeg
    q.format, q.codec, q.constant_rate_factor, q.ffmpeg_preset, q.gopsize, q.audio_codec = "MPEG4", "H264", "LOW", "BEST", FPS, "NONE"
    r.use_file_extension = False
    r.filepath = path
    bpy.ops.render.render(animation=True, scene=sc.name)
    bpy.data.scenes.remove(sc)


def main():
    job = json.loads(sys.argv[sys.argv.index("--") + 1])
    os.makedirs(job["tmp"], exist_ok=True)
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    t0 = time.time()
    studio.clean()
    m = load(job["file"])
    figs, loose = figures(m.build())
    obs = meshes(figs, loose)
    slot = job.get("key", "").rsplit("_", 1)[-1]
    if not figs[0].moves and slot in moves.MACHINE:             # a machine whose builder named no animations
        figs[0].moves = {k: v for k, v in moves.MACHINE[slot].items() if k != "rig"}
    show = {**getattr(m, "SHOW", {}), **figs[0].show}
    info = dict(tri=int(sum(len(p.lv) - 2 * (len(p.fs) - 1) for f in figs for p in f.parts.values())), rigs=[f.rig_name for f in figs], moves=[f.moves for f in figs], built=round(time.time() - t0, 1))
    miss = [k for k in ("idle", "run", "attack", "death") if not any(k in f.moves for f in figs)]
    if miss:
        print("MISSING MOVES " + " ".join(miss))
    if "sheet" in job["what"]:
        for p in tiles(job, figs, obs, show):
            print("TILE " + p)
    if "blend" in job["what"]:
        for k in ("death", "attack", "run", "idle"):                # all actions stay in the file, idle is the active one
            animate(figs, k)
        os.makedirs(os.path.dirname(job["blend"]), exist_ok=True)
        try:
            bpy.ops.file.pack_all()
        except RuntimeError as x:
            print("PACK", x)
        bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
    if "still" in job["what"]:
        studio.engine("CYCLES", job["samples"], job["size"])
        animate(figs, show.get("anim") or "idle")
        moment(show.get("frame", 0))
        scene(figs, obs, show, views(show), job["size"], [show.get("frame", 0)])
        studio.render(job["out"] + ".png")
    if "film" in job["what"]:
        info["film"] = film(job, figs, obs, show)
    info["seconds"] = round(time.time() - t0, 1)
    print("INFO " + json.dumps(info))


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(3)
