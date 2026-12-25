"""Light, backdrop, camera and pictures. Only a few renders run at once on the PC (see slot)."""
import contextlib, math, os, sys, time
import numpy as np
import bpy
from mathutils import Matrix, Vector
from . import mat
from .core import Part, grid, lathe, ring
from .figure import OUT, make_object
LOCKS = os.path.join(OUT, "locks")


@contextlib.contextmanager
def slot(kind="gpu", n=3):
    """waits for one of n places, so that many builders share the PC"""
    import msvcrt
    os.makedirs(LOCKS, exist_ok=True)
    fs = [open(os.path.join(LOCKS, "%s%d" % (kind, i)), "a+b") for i in range(n)]
    got = None
    while got is None:
        for f in fs:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                got = f
                break
            except OSError:
                pass
        else:
            time.sleep(.25)
    try:
        yield
    finally:
        got.seek(0)
        msvcrt.locking(got.fileno(), msvcrt.LK_UNLCK, 1)
        for f in fs:
            f.close()


def clean():
    """an empty scene"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 30
    sc.unit_settings.system = "NONE"
    return sc


def device():
    """what this PC renders with: an RTX card if there is one, else another graphics card, else the processor (slow, same picture). The environment variable RENDER (CPU, OPTIX, CUDA, HIP, ONEAPI) chooses by hand"""
    p, want = bpy.context.preferences.addons["cycles"].preferences, os.environ.get("RENDER", "").upper()
    for k in [want] if want else ["OPTIX", "HIP", "ONEAPI", "CUDA", "METAL"]:
        try:
            p.compute_device_type = k
        except TypeError:                                       # not in this Blender, or CPU
            continue
        p.get_devices()
        for d in p.devices:
            d.use = d.type == k
        if any(d.use for d in p.devices):
            return k
    p.compute_device_type = "NONE"
    return "CPU"


def engine(kind="CYCLES", samples=48, size=(720, 900)):
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES" if kind == "CYCLES" else "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = size[0], size[1], 100
    r.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    if kind == "CYCLES":
        k, c = device(), sc.cycles
        c.device, c.samples, c.use_denoising, c.denoiser = "CPU" if k == "CPU" else "GPU", samples, True, "OPTIX" if k == "OPTIX" else "OPENIMAGEDENOISE"
        c.use_adaptive_sampling, c.adaptive_threshold = True, .02
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 6, 3, 3, 6, 12
        c.caustics_reflective = c.caustics_refractive = False
        c.debug_use_hair_bvh = True
        r.use_persistent_data = True
        sc.cycles_curves.shape = "RIBBONS"
    else:
        e = sc.eevee
        e.taa_render_samples = samples
        for k, v in dict(use_raytracing=True, use_shadows=True).items():
            if hasattr(e, k):
                setattr(e, k, v)


def world(strength=.55, turn=0, hdri="studio.exr", tone=(1, 1, 1)):
    w = bpy.data.worlds.new("light")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    o, b, e = t.nodes.new("ShaderNodeOutputWorld"), t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeTexEnvironment")
    m, c = t.nodes.new("ShaderNodeMapping"), t.nodes.new("ShaderNodeTexCoord")
    e.image = bpy.data.images.load(os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "studiolights", "world", hdri), check_existing=True)
    m.inputs["Rotation"].default_value = (0, 0, math.radians(turn))
    t.links.new(c.outputs["Generated"], m.inputs[0])
    t.links.new(m.outputs[0], e.inputs[0])
    t.links.new(e.outputs[0], b.inputs[0])
    b.inputs[1].default_value = strength
    t.links.new(b.outputs[0], o.inputs[0])
    return w


def turn_world(angle):
    """turns the surroundings by an angle (radians) against the way they were set up, so that reflections stay the same for the camera"""
    w = bpy.context.scene.world
    m = next(n for n in w.node_tree.nodes if n.type == "MAPPING")
    w["turn"] = w.get("turn", m.inputs["Rotation"].default_value[2])
    m.inputs["Rotation"].default_value[2] = w["turn"] - angle


def area(name, pos, target, size, power, color=(1, 1, 1), spread=180):
    l = bpy.data.lights.new(name, "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", size[0], size[1], power, color
    l.spread = math.radians(spread)
    o = bpy.data.objects.new(name, l)
    bpy.context.scene.collection.objects.link(o)
    o.location = pos
    d = Vector(target) - Vector(pos)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return o


def camera(eye, target, lens=85, size=(720, 900), dof=None):
    c = bpy.data.cameras.new("cam")
    c.lens, c.sensor_width, c.clip_end, c.clip_start = lens, 36, 5000, .05
    c.sensor_fit = "VERTICAL" if size[1] > size[0] else "HORIZONTAL"
    if size[1] > size[0]:
        c.sensor_height = 36
    o = bpy.data.objects.new("cam", c)
    bpy.context.scene.collection.objects.link(o)
    o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = o
    if dof:
        c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop = True, (Vector(target) - Vector(eye)).length, dof
    return o


def bounds(objs, frames=None):
    """lowest and highest corner of what will be seen"""
    sc = bpy.context.scene
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for f in frames or [sc.frame_current]:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for o in objs:
            if o.type != "MESH":
                continue
            e = o.evaluated_get(dg)
            me = e.to_mesh()
            v = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", v)
            e.to_mesh_clear()
            if not len(v):
                continue
            v = v.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
            lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    return lo, hi


def render(path, alpha=False):
    sc = bpy.context.scene
    r = sc.render
    f = r.image_settings
    ext = os.path.splitext(path)[1].lower()
    f.file_format = {".png": "PNG", ".jpg": "JPEG", ".webp": "WEBP"}[ext]
    f.color_mode = "RGBA" if alpha else "RGB"
    f.quality = 92
    r.filepath = path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with slot("gpu", 3):
        t = time.time()
        bpy.ops.render.render(write_still=True)
    print("RENDER %s %.1fs" % (path, time.time() - t), flush=True)
    return path


# ---------------------------------------------------------------- the stage every picture is taken on
SKY = dict(                                                     # backdrop: centre, edge (screen colours), light strength, sun colour, fill colour
    studio=("#6f6759", "#1d1a17", .55, (1, .93, .84), (.78, .87, 1)), sky=("#a9bccb", "#46607a", 1.45, (1, .96, .9), (.75, .86, 1)), dusk=("#b48a63", "#2a2f3c", .6, (1, .84, .66), (.66, .78, 1)),
    sea=("#9fb0b8", "#33454f", 1.3, (1, .95, .88), (.74, .86, 1)), snow=("#c3ccd4", "#5a6976", .9, (1, .97, .93), (.8, .88, 1)), jungle=("#6d7a5c", "#161c14", .55, (1, .95, .82), (.8, .95, .85)))
FEEL = dict(grass="studio", dry="studio", sand="studio", mud="studio", red="studio", stone="studio", beach="studio", snow="snow", ice="snow", jungle="jungle", deck="sea", sea="sea", river="studio", air="sky", none="studio")


def backdrop(kind="studio", strength=1.0):
    """light from an indoor sky; the camera itself sees a soft painted ground"""
    mid, edge, st, _, _ = SKY[kind]
    w = world(st * strength, 40, "forest.exr" if kind in ("sky", "sea", "snow", "jungle") else "studio.exr")
    t = w.node_tree
    N = t.nodes
    light = next(n for n in N if n.type == "BACKGROUND")
    if kind in ("sky", "sea"):                                  # an open sky: no trees or windows mirrored in water and paint
        co, se, mr, ra = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeSeparateXYZ"), N.new("ShaderNodeMapRange"), N.new("ShaderNodeValToRGB")
        mr.inputs[1].default_value, mr.inputs[2].default_value = -.2, 1
        t.links.new(co.outputs["Generated"], se.inputs[0])
        t.links.new(se.outputs[2], mr.inputs[0])
        t.links.new(mr.outputs[0], ra.inputs[0])
        e = ra.color_ramp.elements
        e[0].position, e[0].color = 0, (.09, .12, .14, 1)
        e[1].position, e[1].color = 1, (.24, .36, .52, 1)
        for x, c in ((.15, (.30, .36, .40, 1)), (.19, (.80, .85, .88, 1)), (.45, (.50, .62, .74, 1))):
            k = e.new(x)
            k.color = c
        t.links.new(ra.outputs[0], light.inputs[0])
    if kind in ("snow", "jungle"):
        hs = N.new("ShaderNodeHueSaturation")
        hs.inputs["Saturation"].default_value = .35
        src = light.inputs[0].links[0].from_socket
        t.links.new(src, hs.inputs["Color"])
        t.links.new(hs.outputs[0], light.inputs[0])
    out = next(n for n in N if n.type == "OUTPUT_WORLD")
    lp, mx, bg, tc = N.new("ShaderNodeLightPath"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeBackground"), N.new("ShaderNodeTexCoord")
    mp, gr, rp, no = N.new("ShaderNodeMapping"), N.new("ShaderNodeTexGradient"), N.new("ShaderNodeValToRGB"), N.new("ShaderNodeTexNoise")
    mp.vector_type = "POINT"
    r = bpy.context.scene.render
    asp = r.resolution_x / r.resolution_y
    sx, sy = (1.25 * asp, 1.25) if asp < 1 else (1.0, 1.0 / asp * 1.3)
    mp.inputs["Location"].default_value = (-.5 * sx, -.56 * sy, 0)
    mp.inputs["Scale"].default_value = (sx, sy, 0)
    gr.gradient_type = "SPHERICAL"
    t.links.new(tc.outputs["Window"], mp.inputs[0])
    t.links.new(mp.outputs[0], gr.inputs[0])
    no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = 2.6, 5
    t.links.new(tc.outputs["Window"], no.inputs[0])
    ad = N.new("ShaderNodeMath")
    ad.operation = "MULTIPLY_ADD"
    ad.inputs[1].default_value = .22 if kind != "sky" else .5
    t.links.new(no.outputs[0], ad.inputs[0])
    sb = N.new("ShaderNodeMath")
    sb.operation = "SUBTRACT"
    sb.inputs[1].default_value = .11 if kind != "sky" else .25
    t.links.new(gr.outputs[1], sb.inputs[0])
    t.links.new(sb.outputs[0], ad.inputs[2])
    t.links.new(ad.outputs[0], rp.inputs[0])
    e = rp.color_ramp.elements
    e[0].position, e[0].color = .12, mat.rgb(edge) + (1,)
    e[1].position, e[1].color = .85, mat.rgb(mid) + (1,)
    t.links.new(rp.outputs[0], bg.inputs[0])
    t.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
    t.links.new(light.outputs[0], mx.inputs[1])
    t.links.new(bg.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], out.inputs[0])


def faded(m, r0, r1, c=(0, 0)):
    """makes a ground material fade out between two distances from c"""
    t = m.node_tree
    N = t.nodes
    out = next(n for n in N if n.type == "OUTPUT_MATERIAL")
    src = out.inputs[0].links[0].from_socket
    ge, su, ln, mr, tr, mx, no, ad = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeVectorMath"), N.new("ShaderNodeVectorMath"), N.new("ShaderNodeMapRange"), N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeTexNoise"), N.new("ShaderNodeMath")
    su.operation = "SUBTRACT"
    su.inputs[1].default_value = (c[0], c[1], 0)
    ln.operation = "LENGTH"
    t.links.new(ge.outputs["Position"], su.inputs[0])
    t.links.new(su.outputs[0], ln.inputs[0])
    no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = 3 / r1, 4
    t.links.new(ge.outputs["Position"], no.inputs[0])
    ad.operation = "MULTIPLY_ADD"
    ad.inputs[1].default_value = (r1 - r0) * .9
    t.links.new(no.outputs[0], ad.inputs[0])
    sb = N.new("ShaderNodeMath")
    sb.operation = "SUBTRACT"
    sb.inputs[1].default_value = (r1 - r0) * .45
    t.links.new(ln.outputs["Value"], sb.inputs[0])
    t.links.new(sb.outputs[0], ad.inputs[2])
    mr.interpolation_type = "SMOOTHERSTEP"
    mr.inputs[1].default_value, mr.inputs[2].default_value, mr.inputs[3].default_value, mr.inputs[4].default_value = r0, r1, 1, 0
    t.links.new(ad.outputs[0], mr.inputs[0])
    t.links.new(mr.outputs[0], mx.inputs[0])
    t.links.new(tr.outputs[0], mx.inputs[1])
    t.links.new(src, mx.inputs[2])
    t.links.new(mx.outputs[0], out.inputs[0])


def water(name, color="#16333c", river=False, scale=1.0, seed=0):
    n = mat.Net(name)
    g = n.put("ShaderNodeNewGeometry")
    k = 1 / scale
    a = n.noise(.07 * k, 4, .55, vec=n.put("ShaderNodeMapping", Vector=g, Scale=(1, .45, 1), Rotation=(0, 0, .5)), dist=.6)
    b = n.noise(.32 * k, 6, .62, vec=g, dist=.8)
    c = n.noise(1.7 * k, 5, .6, vec=g)
    h = n.math("ADD", n.math("MULTIPLY", a, 1.6 if not river else .3), n.math("ADD", n.math("MULTIPLY", b, .55 if not river else .3), n.math("MULTIPLY", c, .1)))
    nm = n.bump(h, .75 if not river else .4, 2.4 * scale)
    deep = mat.rgb(color)
    foam = n.math("MULTIPLY", n.ramp(h, 1.33, 1.5), .5 if not river else 0)
    col = n.mix(foam, n.mix(n.ramp(a, .3, .7), mat.shade(deep, .7), mat.shade(deep, 1.6)), (.7, .75, .78))
    return n.finish(col, n.math("ADD", .06, n.math("MULTIPLY", foam, .6)), 0, nm, tint=False, Specular_IOR_Level=.6, Coat_Weight=.3, Coat_Roughness=.03)


def stage(ground="grass", center=(0, 0), radius=8.0, z=0.0, seed=1, light=1.0):
    """ground (grass dry sand mud red stone beach snow ice jungle deck sea river air none), backdrop and lamps for a figure of the given radius"""
    feel = FEEL[ground]
    backdrop(feel)
    sun, fill = SKY[feel][3], SKY[feel][4]
    c = np.array([center[0], center[1], z])
    k = radius ** 2 * light
    cam = bpy.context.scene.camera
    if cam:                                                     # lamps keep their place relative to the camera
        d = np.array(cam.location) - c
        a = math.atan2(d[1], d[0])
        turn_world(a - math.radians(-38))
    else:
        a = 0
    at = lambda az, r, h: c + (math.cos(a + math.radians(az)) * r * radius, math.sin(a + math.radians(az)) * r * radius, h * radius)
    aim = c + (0, 0, radius * .75)
    area("key", at(-52, 3.0, 3.3), aim, (radius * 1.1, radius * 1.1), 95 * k, sun)
    area("fill", at(60, 3.6, 1.6), aim, (radius * 3, radius * 3), 26 * k, fill)
    area("rim", at(158, 3.0, 2.8), aim, (radius * 1.4, radius * 2), 95 * k, fill)
    area("rim2", at(-140, 3.4, 1.8), aim, (radius * 1.0, radius * 2), 40 * k, sun)
    if ground in ("sea", "river", "deck", "ice"):               # no square lamps mirrored in the water
        for o in bpy.data.objects:
            if o.type == "LIGHT":
                o.visible_glossy = False
    if ground in ("none", "air"):
        return
    n = 90
    R = radius * (2.5 if ground not in ("sea", "river") else 3.6)
    x = np.linspace(-R, R, n)
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(x, x)
    Z = np.zeros_like(X)
    if ground not in ("deck", "sea", "river", "ice"):
        for f in (.35, .8, 1.7, 3.6):
            p = rng.random(6) * 6.3
            Z += (np.sin(X * f + p[0]) * np.cos(Y * f * 1.1 + p[1]) + np.sin((X + Y) * f * .7 + p[2]) * np.cos((X - Y) * f * .6 + p[3])) * .055 / f ** .8
        Z -= Z.max() * .55
    P = np.stack([X + c[0], Y + c[1], Z + z], -1)
    g = grid(P, mat="floor")
    if ground in ("sea", "river"):
        mat.define("floor", lambda nm: water(nm, "#17343d" if ground == "sea" else "#4a4630", ground == "river", radius / 30))
    elif ground == "deck":
        mat.define("floor", lambda nm: mat.wood(nm, mat.rgb("#8d7452"), planks=1.3, rough=.75, wear=.2))
    else:
        mat.define("floor", lambda nm: mat.ground(nm, ground, seed=seed))
    old = bpy.data.materials.get("floor")
    if old:
        bpy.data.materials.remove(old)
    ob = make_object(g, "floor")
    faded(ob.data.materials[0], radius * (.95 if ground not in ("sea", "river") else 1.35), radius * (1.9 if ground not in ("sea", "river") else 3.0), center)
    if ground in ("grass", "dry", "jungle", "snow", "mud", "sand", "beach"):
        tufts(ground, c, radius, Z, x, rng)
    if ground not in ("deck", "sea", "river", "ice"):
        pebbles(ground, c, radius, rng)


def height(Z, x, px, py):
    i, j = np.clip(np.searchsorted(x, py), 1, len(x) - 1), np.clip(np.searchsorted(x, px), 1, len(x) - 1)
    return Z[i, j]


def tufts(kind, c, radius, Z, x, rng):
    """grass blades as thin leaves"""
    cols = dict(grass=("#5f6a2c", "#8a8446", 5200), dry=("#a08a4c", "#c2ab6b", 3000), jungle=("#3f5a22", "#6a7d35", 4200), snow=("#8d7b50", "#b5a67a", 380), mud=("#5c5a30", "#7a7044", 700), sand=("#a89a5e", "#c4b57c", 260), beach=("#7d8a48", "#a8a968", 300))[kind]
    n = int(cols[2])
    a, r = rng.random(n) * 2 * np.pi, np.sqrt(rng.random(n)) * radius * 1.8
    cl = rng.random((max(8, n // 26), 2)) * 2 - 1
    pick = cl[rng.integers(0, len(cl), n)] * radius * 1.5 + rng.normal(0, .35, (n, 2)) * min(1.6, radius / 8)
    use = rng.random(n) < .75
    px, py = np.where(use, pick[:, 0], np.cos(a) * r), np.where(use, pick[:, 1], np.sin(a) * r)
    px, py = px[np.hypot(px, py) < radius * 1.85], py[np.hypot(px, py) < radius * 1.85]
    n = len(px)
    pz = height(Z, x, px, py)
    s = min(1.0, radius / 7) if radius < 7 else 1.0
    h = rng.uniform(.25, .85, n) * s * (.75 if kind != "jungle" else 1.3)
    d = rng.random(n) * 2 * np.pi
    lean = rng.uniform(.1, .6, n) * h
    w = rng.uniform(.018, .034, n) * s
    base = np.stack([px + c[0], py + c[1], pz + c[2] - .03], 1)
    D = np.stack([np.cos(d), np.sin(d), 0 * d], 1)
    S = np.stack([-np.sin(d), np.cos(d), 0 * d], 1)
    V = []
    for t, q in ((0, 1.0), (.45, .8), (.8, .45), (1, .05)):
        m = base + D * (lean * t * t)[:, None] + np.stack([0 * h, 0 * h, h * (t - .15 * t * t)], 1)
        V += [m - S * (w * q)[:, None], m + S * (w * q)[:, None]]
    V = np.stack(V, 1).reshape(-1, 3)
    o = np.arange(n)[:, None] * 8
    F = np.concatenate([o + np.array([[k, k + 1, k + 3, k + 2]]) for k in (0, 2, 4)])
    p = Part(V, F, mat="blade")
    mat.define("blade", "plain %s rough=.7 var=.35 scale=.5" % cols[0])
    mat.define("blade2", "plain %s rough=.7 var=.35 scale=.5" % cols[1])
    p.mats.append("blade2")
    p.mi = np.tile((rng.random(n) < .45).astype(int), 3)
    make_object(p, "tufts")


def pebbles(kind, c, radius, rng):
    from .core import join, ball
    m = dict(red="stone #8a5a40", snow="stone #8d9096", sand="stone #a8916c", dry="stone #94826a", beach="stone #9a9184").get(kind, "stone")
    b = ball(1, m, 10)
    out = []
    for _ in range(46):
        a, r, s = rng.random() * 6.3, math.sqrt(rng.random()) * radius * 1.6, rng.uniform(.03, .15) * min(1, radius / 7)
        q = b.scale((s * rng.uniform(.8, 1.5), s, s * rng.uniform(.45, .8))).rot("z", rng.random() * 360)
        q.v += rng.normal(0, s * .06, q.v.shape)
        out.append(q.move(c[0] + math.cos(a) * r, c[1] + math.sin(a) * r, c[2] - s * .1))
    make_object(join(out), "pebbles")


VIEWS = dict(hero=(-32, 7), front=(0, 5), left=(90, 5), right=(-90, 5), back=(180, 7), quarter=(35, 8), rear=(140, 12), rear2=(-140, 12), top=(-60, 60), high=(-35, 28), high2=(35, 28), low=(-30, -4))


def frame_camera(lo, hi, view="hero", size=(720, 900), lens=85, margin=1.08, front=0.0, target=None, zoom=1.0):
    """camera that shows the whole box from a named view or (azimuth, elevation). Azimuth 0 looks at the front, + moves to the model's left. front: heading of the model in degrees"""
    az, el = VIEWS[view] if isinstance(view, str) else view
    a, e = math.radians(az + front), math.radians(el)
    c = (np.asarray(lo, float) + hi) / 2 if target is None else np.asarray(target, float)
    d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    side = np.array([-math.sin(a), math.cos(a), 0])
    up = np.cross(d, side)
    P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - c
    big = max(size)
    tx, ty = 18.0 / lens * size[0] / big, 18.0 / lens * size[1] / big
    u, v, w = P @ side, P @ up, P @ d
    dist = max((np.abs(u) / tx + w).max(), (np.abs(v) / ty + w).max()) * margin / zoom
    # centre the picture on what is seen
    for _ in range(3):
        su, sv = u / (dist - w), v / (dist - w)
        mu, mv = (su.max() + su.min()) / 2 * dist, (sv.max() + sv.min()) / 2 * dist
        if target is not None:
            mu = mv = 0
        c = c + side * mu + up * mv
        u, v = u - mu, v - mv
        dist = max((np.abs(u) / tx + w).max(), (np.abs(v) / ty + w).max()) * margin / zoom
    return camera(tuple(c + d * dist), tuple(c), lens, size)
