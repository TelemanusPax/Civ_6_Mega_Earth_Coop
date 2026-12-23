"""Renders the plain picture frames of the diplomacy and loading screens: a dark walnut moulding with a thin, dull gilt lip.

  blender -b -P tools/civs/frame_plain_blender.py -- build/art/frame_tall.png 1.2 1.5
  blender -b -P tools/civs/frame_plain_blender.py -- build/art/frame_wide.png 2.16 1.5

The numbers are the opening; the sizes in pixels fit treat.SHAPES. (The carved gilt frame of the showcase is frame_blender.py.)
"""
import os
import sys

import bpy

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(ARGS[0])
W, H = float(ARGS[1]), float(ARGS[2])
SCALE = 1000 / H ** .8
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, dark, light, metallic, rough, stretch):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Metallic"].default_value = metallic; b.inputs["Roughness"].default_value = rough
    place = nt.nodes.new("ShaderNodeTexCoord"); map_ = nt.nodes.new("ShaderNodeMapping"); map_.inputs["Scale"].default_value = stretch
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 9; noise.inputs["Detail"].default_value = 9; noise.inputs["Distortion"].default_value = .5
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = .32; ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].position = .68; ramp.color_ramp.elements[1].color = (*light, 1)
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = .10; bump.inputs["Distance"].default_value = .003
    nt.links.new(place.outputs["Object"], map_.inputs["Vector"]); nt.links.new(map_.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


DARK, LIGHT = (.030, .013, .006), (.105, .047, .020)
materials = [material("lip", (.30, .17, .06), (.52, .33, .13), .85, .5, (4, 4, 4)),
             material("walnut across", DARK, LIGHT, 0, .42, (.55, 9, 4)), material("walnut up", DARK, LIGHT, 0, .42, (9, .55, 4))]
# the profile, from the picture outwards: (distance, height); the first four pieces are the lip
P = [(0, 0), (0, .010), (.003, .014), (.008, .014), (.011, .010), (.016, .012), (.030, .020), (.046, .031), (.054, .034), (.064, .034), (.070, .030), (.073, .018), (.074, 0)]
corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
verts = [(sx * (W / 2 + d), sy * (H / 2 + d), z) for d, z in P for sx, sy in corners]
faces = [(i * 4 + c, i * 4 + (c + 1) % 4, i * 4 + 4 + (c + 1) % 4, i * 4 + 4 + c) for i in range(len(P) - 1) for c in range(4)]
m = bpy.data.meshes.new("frame"); m.from_pydata(verts, [], faces); m.update()
for a in materials:
    m.materials.append(a)
for n, p in enumerate(m.polygons):
    p.material_index = 0 if n < 16 else 1 + n % 2
o = bpy.data.objects.new("frame", m); scene.collection.objects.link(o)

cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = max(W, H) + .44
co = bpy.data.objects.new("c", cam); co.location = (0, 0, 3); scene.collection.objects.link(co); scene.camera = co
G = max(W, H)
for name, loc, size, power in (("key", (-1.3 * G, 1.6 * G, 1.7 * G), .9 * G, 60 * G ** 2), ("fill", (1.8 * G, -.4 * G, 1.6 * G), 1.6 * G, 16 * G ** 2), ("top", (.2 * G, 2.2 * G, .7 * G), .5 * G, 20 * G ** 2)):
    l = bpy.data.lights.new(name, "AREA"); l.energy = power; l.size = size
    o = bpy.data.objects.new(name, l); o.location = loc; o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler(); scene.collection.objects.link(o)
w = bpy.data.worlds.new("w"); scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.32, .29, .26, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .6
scene.render.engine = "CYCLES"; scene.cycles.samples = 96; scene.cycles.use_denoising = True
try:
    pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
    for d in pr.devices:
        d.use = True
    scene.cycles.device = "GPU"
except Exception as e:
    print("no graphics card:", e)
scene.render.film_transparent = True; scene.render.resolution_x, scene.render.resolution_y = round((W + .44) * SCALE), round((H + .44) * SCALE)
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.filepath = OUT
bpy.ops.render.render(write_still=True)
