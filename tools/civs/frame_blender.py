"""Renders the gilt picture frames of the paintings: a carved profile, leaf ornaments and corner pieces.

  blender -b -P tools/civs/frame_blender.py -- build/art/frame.png                  the opening is 0.8 x 1.0
  blender -b -P tools/civs/frame_blender.py -- build/art/frame_tall.png 1.2 1.5     slimmer ones for the diplomacy
  blender -b -P tools/civs/frame_blender.py -- build/art/frame_wide.png 2.16 1.5    screen: the opening is larger

The carving always has the same size, so a larger opening makes a slimmer frame. 1000 pixels are 1.0, or fewer if
the opening is higher than 1.0.
"""
import math
import os
import random
import sys

import bpy

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(ARGS[0])
W, H = (float(ARGS[1]), float(ARGS[2])) if len(ARGS) > 2 else (0.80, 1.00)      # the opening for the picture
SCALE = 1000 / max(1, H) ** .8
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
random.seed(4)


def mesh(name, verts, faces, smooth=True):
    m = bpy.data.meshes.new(name); m.from_pydata(verts, [], faces); m.update()
    for p in m.polygons:
        p.use_smooth = smooth
    o = bpy.data.objects.new(name, m); scene.collection.objects.link(o)
    return o


gold = bpy.data.materials.new("gold"); gold.use_nodes = True
nt = gold.node_tree; b = nt.nodes["Principled BSDF"]
b.inputs["Metallic"].default_value = 1.0
noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 26; noise.inputs["Detail"].default_value = 6
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = .3; ramp.color_ramp.elements[0].color = (0.42, 0.19, 0.05, 1)
ramp.color_ramp.elements[1].position = .62; ramp.color_ramp.elements[1].color = (0.95, 0.60, 0.20, 1)
ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.03
dark = nt.nodes.new("ShaderNodeMix"); dark.data_type = "RGBA"; dark.blend_type = "MULTIPLY"; dark.inputs[0].default_value = 0.85
geo = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(geo.outputs["Object"], noise.inputs["Vector"]); nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
nt.links.new(ramp.outputs["Color"], dark.inputs[6]); nt.links.new(ao.outputs["Color"], dark.inputs[7]); nt.links.new(dark.outputs[2], b.inputs["Base Color"])
rough = nt.nodes.new("ShaderNodeMapRange"); rough.inputs["To Min"].default_value = .22; rough.inputs["To Max"].default_value = .5
nt.links.new(noise.outputs["Fac"], rough.inputs["Value"]); nt.links.new(rough.outputs["Result"], b.inputs["Roughness"])
bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = .12; bump.inputs["Distance"].default_value = .004
nt.links.new(noise.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])

# the profile, from the picture outwards: (distance, height)
P = [(0, 0), (0, .012), (.006, .020), (.013, .020), (.018, .012), (.024, .010), (.034, .014), (.050, .026), (.066, .045), (.080, .060), (.090, .064),
     (.098, .060), (.102, .050), (.108, .048), (.114, .054), (.120, .058), (.127, .054), (.132, .040), (.134, 0)]
verts, faces = [], []
corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
for d, z in P:
    for sx, sy in corners:
        verts.append((sx * (W / 2 + d), sy * (H / 2 + d), z))
for i in range(len(P) - 1):
    for c in range(4):
        n = (c + 1) % 4
        faces.append((i * 4 + c, i * 4 + n, i * 4 + 4 + n, i * 4 + 4 + c))
f = mesh("frame", verts, faces, False); f.data.materials.append(gold)


def leaf(x, y, z, turn, length, width, rise=.012):
    """an acanthus leaf: a ribbed, curled blade"""
    n, m = 14, 9; v, q = [], []
    for i in range(n + 1):
        t = i / n
        half = width * (math.sin(math.pi * min(t * 1.05, 1)) ** .7) * (1 - .35 * t) * (1 + .16 * math.sin(t * 26))
        for j in range(m):
            s = j / (m - 1) * 2 - 1
            px, py = length * t, half * s
            pz = rise * (math.sin(math.pi * t) * .8 + .5 * t * t) * (1 - .55 * s * s) + .0032 * math.cos(s * 9) + (.004 if abs(s) < .1 else 0)
            c, k = math.cos(turn), math.sin(turn)
            v.append((x + px * c - py * k, y + px * k + py * c, z + pz))
    for i in range(n):
        for j in range(m - 1):
            q.append((i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j))
    o = mesh("leaf", v, q); o.data.materials.append(gold)
    o.modifiers.new("s", "SOLIDIFY").thickness = .003


def bead(x, y, z, r):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, y, z), segments=16, ring_count=10)
    o = bpy.context.object; o.data.materials.append(gold)
    for p in o.data.polygons:
        p.use_smooth = True


# beads along the inner edge, leaves along the hollow
for sx in (-1, 1):
    n = round(40 * H)
    for i in range(n + 1):
        bead(sx * (W / 2 + .0095), -H / 2 + H * i / n, .021, .0062)
for sy in (-1, 1):
    n = round(40 * W)
    for i in range(n + 1):
        bead(-W / 2 + W * i / n, sy * (H / 2 + .0095), .021, .0062)
for sx in (-1, 1):
    n = round(9 * H)
    for i in range(1, n):
        for up in (-1, 1):
            y = up * H / 2 * i / n
            leaf(sx * (W / 2 + .052), y - up * .02, .026, math.pi / 2 * up - sx * up * .22, .062, .017)
for sy in (-1, 1):
    n = round(8.75 * W)
    for i in range(1, n):
        for up in (-1, 1):
            x = up * W / 2 * i / n
            leaf(x - up * .02, sy * (H / 2 + .052), .026, (0 if up > 0 else math.pi) + sy * up * .22, .062, .017)
# corners: a fan of leaves with scrolls, and shells in the middle of each side
for sx, sy in corners:
    cx, cy = sx * (W / 2 + .062), sy * (H / 2 + .062); out = math.atan2(sy, sx)
    for a, l, w in ((0, .115, .034), (.52, .105, .026), (-.52, .105, .026), (1.05, .10, .022), (-1.05, .10, .022), (1.62, .125, .024), (-1.62, .125, .024), (2.05, .10, .018), (-2.05, .10, .018)):
        leaf(cx - math.cos(out) * .015, cy - math.sin(out) * .015, .058, out + a, l, w, .022)
    bead(cx, cy, .072, .019)
    for k in range(6):
        bead(cx + .027 * math.cos(k * math.pi / 3), cy + .027 * math.sin(k * math.pi / 3), .070, .008)
for x, y, out in ((0, H / 2 + .066, math.pi / 2), (0, -H / 2 - .066, -math.pi / 2), (W / 2 + .066, 0, 0), (-W / 2 - .066, 0, math.pi)):
    for a in (-1.35, -.9, -.45, 0, .45, .9, 1.35):
        leaf(x - math.cos(out) * .02, y - math.sin(out) * .02, .058, out + a, .085 - abs(a) * .012, .019, .02)
    for a in (-1.75, 1.75):
        leaf(x, y, .054, out + a, .15, .022, .016)
    bead(x, y, .068, .015)

cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = max(W, H) + .44; co = bpy.data.objects.new("c", cam); co.location = (0, 0, 3); scene.collection.objects.link(co); scene.camera = co
GROW = max(W, H)
for name, loc, size, power in (("key", (-1.3 * GROW, 1.6 * GROW, 1.7 * GROW), .9 * GROW, 42 * GROW ** 2), ("fill", (1.8 * GROW, -.4 * GROW, 1.6 * GROW), 1.6 * GROW, 10 * GROW ** 2), ("top", (.2 * GROW, 2.2 * GROW, .7 * GROW), .5 * GROW, 16 * GROW ** 2)):
    l = bpy.data.lights.new(name, "AREA"); l.energy = power; l.size = size; o = bpy.data.objects.new(name, l); o.location = loc
    o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler() if hasattr(o.location, "to_track_quat") else (0, 0, 0); scene.collection.objects.link(o)
w = bpy.data.worlds.new("w"); scene.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.32, .28, .24, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .55
scene.render.engine = "CYCLES"; scene.cycles.samples = 96; scene.cycles.use_denoising = True
try:
    pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
    for d in pr.devices:
        d.use = True
    scene.cycles.device = "GPU"
except Exception as e:
    print("no graphics card:", e)
scene.render.film_transparent = True; scene.render.resolution_x, scene.render.resolution_y = round((W + .44) * SCALE), round((H + .44) * SCALE)
scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.filepath = OUT
bpy.ops.render.render(write_still=True)
