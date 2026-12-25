"""People: a different, believable person for every people of the project and every variant.
P = face("Akan", 3, age=30, beard="goatee")   -> Person: P.face (proportions, for skin.Body), P.skin (material text for body, hands, feet)
P.put(f, cover=cover)                         -> skin of the head, eyes, lashes, brows, hair and beard on the Figure f
put(f, "Akan", variant=3, cover=cover)        -> both in one call; returns the Person. See GUIDE_faces.md"""
import hashlib, json, os, re
import numpy as np
from . import head, hair as hairs, mat
from .core import CM

# usual spread of the proportions inside every people (standard deviations)
SPREAD = dict(width=.014, depth=.014, length=.028, fore=.10, top=.10, brow=.16, brow_z=.08, arch=.10, glab=.05, eye_y=.06, eye_z=.05, eye_s=.018, eye_w=.03, eye_open=.06, eye_tilt=1.4, crease=.12, puff=.16, hood=.14, bags=.16,
              nose_l=.16, nose_w=.055, nose_h=.06, nose_r=.09, nose_b=.06, nose_tip=.15, nose_hump=.08, nose_ball=.20, flare=.16, lip_u=.11, lip_l=.11, mouth_w=.04, mouth_z=.10, mouth_out=.08, smile=.25,
              cheek=.24, cheek_fat=.30, jaw_w=.028, jaw_sq=.32, chin=.18, chin_w=.07, chin_out=.13, ear=.05, ear_out=.30, neck=.035, adam=.30)
BLUE, GREY, GREEN, HAZEL, BROWN, DARK, BLACK = "#6d8294", "#7c8688", "#6b7350", "#7a5c34", "#5a3a20", "#3a2415", "#26170e"
HAIR = dict(black="#120e0c", raven="#0d0b0c", darkbrown="#2a1b12", brown="#42291a", chestnut="#4f2c1a", midbrown="#5d3f28", lightbrown="#7a583a", darkblond="#8f7048", blond="#b08d5c", red="#7d3a1c", auburn="#5e2c1a", softblack="#1a1310", grey="#8a8580", white="#c9c4ba")

_AF = dict(nose_h=.86, nose_r=-.22, nose_b=1.10, lip_u=1.38, lip_l=1.32, mouth_out=.32, mouth_w=1.03, brow=.40, crease=.9, eye_open=1.02, nose_ball=.5, flare=.45, chin_out=-.05, fore=.12, ear=.95, adam=.8)
_EA = dict(fold=.8, crease=.40, puff=.60, eye_tilt=3.6, nose_r=-.34, nose_h=.88, nose_w=1.06, nose_b=1.06, brow=.22, cheek=.45, cheek_fat=.12, eye_open=.88, eye_x=7.92, nose_hump=-.06, lip_u=1.05, lip_l=1.06, glab=-.03, adam=.8)
_EU = dict(nose_h=1.05, brow=.55, nose_w=.97, lip_u=.92, lip_l=.96)

W = lambda **k: list(k.items())
STR, WAV, CUR, COI = "straight", "wavy", "curly", "coiled"
# skin tones, eye colours with weights, hair colours with weights, kind of hair, proportions, usual hair and beards of men, hair of women
PEOPLE = {
    "northwest european": dict(skin=["#d8ab90", "#cf9f82", "#dcb299", "#c99579", "#d3a289"], eyes=[(BLUE, 3), (GREY, 2), (GREEN, 1.5), (HAZEL, 1.5), (BROWN, 2)], hair=W(darkbrown=3, brown=3, midbrown=2.5, lightbrown=1.5, darkblond=1, red=.7, auburn=.8), kind=[STR, WAV, WAV],
                               face={**_EU}, men=["short", "tousled", "parted", "wavy"], beards=W(none=5, stubble=3, moustache=1), freckles=.35, flush=.75),
    "german": dict(like="northwest european", skin=["#d9ad92", "#d2a388", "#ddb49c", "#cc997d"], hair=W(brown=2.5, midbrown=2.5, darkblond=2, lightbrown=2, blond=1, darkbrown=2), face=dict(jaw_sq=.25, width=1.01, length=.99, chin=.1)),
    "iberian": dict(skin=["#c79775", "#bd8a69", "#cfa183", "#b9855f"], eyes=[(BROWN, 5), (DARK, 3), (HAZEL, 2), (GREEN, .7)], hair=W(softblack=3, darkbrown=4, brown=1.5), kind=[WAV, WAV, STR, CUR],
                    face={**_EU, "nose_hump": .08, "brow": .6, "lip_u": 1.0, "lip_l": 1.03, "nose_h": 1.07, "nose_w": 1.0}, men=["short", "wavy", "swept back", "tousled"], beards=W(stubble=4, none=3, moustache=1.5, goatee=.7), brows=1.18, flush=.5),
    "italian-austrian": dict(skin=["#cc9d7f", "#c39273", "#d5a88d", "#bf8c69"], eyes=[(BROWN, 5), (HAZEL, 2), (GREY, 1), (BLUE, 1), (DARK, 1.5)], hair=W(darkbrown=4, softblack=1.6, brown=3, midbrown=1), kind=[WAV, STR, CUR], face={**_EU, "nose_h": 1.09, "nose_hump": .07, "lip_u": .98, "lip_l": 1.0},
                             men=["short", "wavy", "parted", "swept back"], beards=W(none=4, stubble=3, moustache=1.5), brows=1.1, flush=.55),
    "hungarian": dict(skin=["#cf9f81", "#c6946f", "#d6aa8e"], eyes=[(BROWN, 4), (HAZEL, 2), (GREY, 2), (BLUE, 1.5), (GREEN, 1)], hair=W(darkbrown=4, brown=3, softblack=1.4, midbrown=1.2), kind=[STR, WAV], face={**_EU, "cheek": .28, "width": 1.01, "nose_h": 1.02}, men=["short", "swept back", "wavy"],
                      beards=[("hungarian", 4), ("handlebar", 1.5), ("moustache", 2), ("stubble", 1)], brows=1.1, flush=.6),
    "russian-slavic": dict(skin=["#d9ae95", "#d1a186", "#dfb8a0", "#c8967a"], eyes=[(GREY, 3), (BLUE, 3), (HAZEL, 1.5), (BROWN, 2)], hair=W(midbrown=3, lightbrown=2.5, darkblond=2, brown=2, blond=.6), kind=[STR, STR, WAV],
                           face={**_EU, "cheek": .32, "nose_l": -.08, "nose_ball": .35, "nose_h": .98, "nose_tip": .12, "width": 1.02, "puff": .15, "cheek_fat": .1}, men=["short", "cropped", "bowl"], beards=[("none", 3), ("stubble", 3), ("moustache", 2), ("full", 1)], freckles=.2, flush=.8),
    "turkish-anatolian": dict(skin=["#c4946f", "#b98560", "#cb9d7b", "#ae7a55"], eyes=[(BROWN, 5), (DARK, 3), (HAZEL, 2), (GREEN, 1)], hair=W(softblack=4, darkbrown=4, brown=1), kind=[STR, WAV], face={**_EU, "nose_h": 1.13, "nose_hump": .15, "brow": .65, "nose_l": .1, "lip_l": 1.02, "bags": .15},
                              men=["short", "cropped", "swept back"], beards=[("moustache", 4), ("ottoman", 2), ("chevron", 2), ("stubble", 2), ("short", 1)], brows=1.25, flush=.45),
    "north african": dict(skin=["#b6835c", "#a6734d", "#c1916c", "#946241"], eyes=[(DARK, 5), (BROWN, 4), (HAZEL, 1)], hair=W(black=4, softblack=4, darkbrown=1.5), kind=[CUR, WAV, CUR], face={**_EU, "nose_h": 1.09, "nose_hump": .10, "nose_w": 1.02, "lip_u": 1.06, "lip_l": 1.08, "brow": .6, "width": .985, "cheek": .15, "cheek_fat": -.2},
                          men=["cropped", "curly", "short"], beards=[("arab", 3), ("short boxed", 2.5), ("stubble", 2), ("goatee", 1.5), ("short", 1)], brows=1.15, flush=.35),
    "omani-swahili": dict(skin=["#956444", "#835437", "#a5744f", "#6f4730"], eyes=[(DARK, 5), (BROWN, 4)], hair=W(black=5, softblack=2), kind=[CUR, COI, CUR], face={**_EU, "nose_h": 1.02, "nose_w": 1.08, "lip_u": 1.14, "lip_l": 1.14, "brow": .5, "width": .98, "cheek_fat": -.1, "nose_hump": .05},
                          men=["cropped", "curly"], beards=[("arab", 5), ("short", 2), ("goatee", 2), ("full", 1)], brows=1.1, flush=.25),
    "persian": dict(skin=["#c39470", "#b88660", "#cc9e7d", "#ad7b56"], eyes=[(DARK, 4), (BROWN, 5), (HAZEL, 1.5), (GREEN, .5)], hair=W(black=4, softblack=5, darkbrown=1), kind=[WAV, STR], face={**_EU, "nose_h": 1.13, "nose_hump": .17, "nose_l": .12, "brow": .6, "eye_s": 1.01, "lip_u": 1.0, "lip_l": 1.06, "bags": .15},
                    men=["short", "shoulder", "swept back"], beards=[("square", 3), ("full", 3), ("handlebar", 1.5), ("short", 1.5), ("moustache", 1)], brows=1.35, flush=.4),
    "ethiopian-oromo": dict(skin=["#77492f", "#653c27", "#875538", "#583421"], eyes=[(DARK, 6), (BROWN, 3)], hair=W(black=5, softblack=2), kind=[COI], face=dict(nose_h=1.03, nose_w=1.02, nose_b=.98, nose_r=.0, lip_u=1.20, lip_l=1.18, mouth_out=.14, width=.965, jaw_w=.93, chin_w=.9, eye_open=1.07, eye_s=1.015, brow=.32, fore=.15, cheek=.25, cheek_fat=-.3, length=1.02, nose_l=.05),
                            men=["coils", "gofere", "coils short", "afro"], beards=[("none", 3), ("tuft", 2), ("coiled", 2), ("goatee", 1)], women=["oromo", "cornrows", "coils"], line=.35, flush=.2),
    "hausa-fulani": dict(skin=["#5d3b28", "#4c2e1f", "#6d4731", "#7d5438"], eyes=[(DARK, 6), (BROWN, 2)], hair=W(black=6), kind=[COI], face={**_AF, "nose_h": .95, "nose_w": 1.12, "lip_u": 1.22, "lip_l": 1.2, "mouth_out": .2, "width": .97, "jaw_w": .95, "cheek_fat": -.2, "nose_r": -.1, "flare": .2},
                         men=["shaved", "coils short"], beards=[("goatee", 3), ("tuft", 2), ("none", 2), ("coiled", 1.5)], women=["cornrows", "cornrow tails"], flush=.15),
    "nupe-niger": dict(skin=["#4e3021", "#42271a", "#5d3b29", "#38211a"], eyes=[(DARK, 6), (BLACK, 3)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.24, "cheek": .1}, men=["coils short", "shaved", "cropped coils"], beards=[("none", 4), ("goatee", 2), ("tuft", 2), ("coiled", 1)], women=["cornrows", "twists"], flush=.1),
    "akan": dict(skin=["#563524", "#48291c", "#66412d", "#3c241a"], eyes=[(DARK, 6), (BLACK, 3)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.26, "cheek_fat": .15, "width": 1.0, "length": .985}, men=["coils short", "coils", "shaved"], beards=[("none", 5), ("goatee", 2), ("coiled", 2)], women=["coils", "cornrows", "twists"], flush=.12),
    "lunda-kongo": dict(skin=["#4c2e20", "#573627", "#402519", "#64402d"], eyes=[(DARK, 5), (BLACK, 4)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.29, "lip_u": 1.42, "brow": .45, "jaw_sq": .1}, men=["coils short", "twists", "shaved", "coils"], beards=[("none", 4), ("tuft", 2), ("coiled", 2), ("goatee", 1)], women=["cornrows", "twists"], flush=.1),
    "zulu": dict(skin=["#5a3826", "#68432d", "#4b2d1f", "#75502f"], eyes=[(DARK, 6), (BROWN, 2)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.22, "cheek": .28, "lip_u": 1.32, "eye_tilt": 1.5}, men=["coils short", "coils", "isicoco"], beards=[("none", 6), ("tuft", 2), ("coiled", 1)], women=["coils short", "twists"], flush=.12),
    "swahili coast": dict(skin=["#53331f", "#634029", "#442819", "#734d34"], eyes=[(DARK, 6), (BROWN, 2)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.17, "lip_u": 1.28, "nose_h": .92, "width": .98}, men=["coils short", "shaved", "coils"], beards=[("goatee", 2), ("none", 3), ("coiled", 2), ("arab", 1)], women=["cornrows", "cornrow tails"], flush=.12),
    "ovimbundu": dict(skin=["#5a3a29", "#4a2c1e", "#694531", "#3f251a"], eyes=[(DARK, 6), (BLACK, 2)], hair=W(black=6), kind=[COI], face={**_AF, "nose_w": 1.23, "width": .99, "cheek": .15, "cheek_fat": -.1}, men=["coils short", "coils", "twists"], beards=[("none", 5), ("tuft", 2), ("coiled", 1.5)], women=["cornrow tails", "twists", "cornrows"], flush=.12),
    "kazakh": dict(skin=["#c39570", "#b78761", "#cfa27f", "#a8764f"], eyes=[(DARK, 6), (BROWN, 3), (HAZEL, .5)], hair=W(black=6, softblack=3), kind=[STR], face={**_EA, "fold": .62, "cheek": .78, "width": 1.035, "nose_r": -.18, "nose_h": .97, "jaw_sq": .2, "brow": .3, "puff": .55}, men=["shaved", "cropped"], beards=[("wispy", 2), ("thin", 2), ("tuft", 2), ("none", 2), ("drooping", 1)], women=["plaits", "plait"], beard_dense=.55, flush=.65),
    "han chinese": dict(skin=["#cfa381", "#c69773", "#d8b092", "#b98863"], eyes=[(DARK, 6), (BLACK, 2)], hair=W(raven=6, black=3), kind=[STR], face={**_EA}, men=["cropped", "short", "qing"], beards=[("none", 6), ("thin", 1.5), ("tuft", 1), ("wispy", .5)], women=["low bun", "plait", "bob fringe"], beard_dense=.6, flush=.4),
    "manchu": dict(like="han chinese", skin=["#cda07d", "#d5ab8b", "#c0906b"], face=dict(cheek=.62, length=1.03, nose_h=.93, width=1.01), men=["qing"], beards=[("none", 3), ("thin", 3), ("wispy", 1.5)]),
    "japanese": dict(like="han chinese", skin=["#cfa282", "#c69876", "#d7ae91", "#bb8a65"], face=dict(nose_h=.94, nose_r=-.28, puff=.5, length=1.01, eye_tilt=2.8, brow=.3, cheek=.38), men=["cropped", "short", "chonmage"], beards=[("none", 6), ("thin", 1), ("moustache", 1), ("tuft", 1)], women=["low bun", "bob fringe"]),
    "korean": dict(like="han chinese", skin=["#d3a886", "#caa07d", "#dab396", "#be8e6a"], face=dict(cheek=.62, fold=.88, puff=.68, width=1.015, nose_h=.90, jaw_sq=.15), men=["topknot", "cropped", "short"], beards=[("wispy", 3), ("thin", 2), ("tuft", 2), ("none", 3)], women=["low bun", "plait"]),
    "vietnamese": dict(like="han chinese", skin=["#bf9069", "#b3835c", "#ca9d78", "#a6754f"], face=dict(nose_w=1.14, lip_u=1.16, lip_l=1.16, fold=.66, puff=.45, width=.985, length=.985, cheek=.45, cheek_fat=-.1), men=["cropped", "viet bun", "short"], beards=[("none", 6), ("thin", 1.5), ("tuft", 1)], women=["low bun", "ponytail", "plait"]),
    "javanese-malay": dict(skin=["#a5734b", "#956440", "#b38259", "#845535"], eyes=[(DARK, 6), (BLACK, 2)], hair=W(raven=3, black=6), kind=[STR, WAV, WAV], face={**_EA, "fold": .38, "puff": .30, "crease": .7, "eye_tilt": 2.2, "nose_w": 1.18, "nose_r": -.26, "lip_u": 1.24, "lip_l": 1.24, "eye_open": .98, "cheek": .32, "flare": .25, "mouth_out": .12, "brow": .3},
                           men=["short", "shoulder", "cropped"], beards=[("none", 5), ("thin", 1.5), ("moustache", 2), ("tuft", 1)], women=["low bun", "long tied"], beard_dense=.65, flush=.3),
    "bengali": dict(skin=["#8d5f40", "#7d5236", "#9f7050", "#6b442c"], eyes=[(DARK, 6), (BROWN, 3)], hair=W(raven=3, black=6), kind=[STR, WAV], face=dict(nose_h=1.02, nose_w=1.07, nose_r=-.02, lip_u=1.12, lip_l=1.14, eye_open=1.07, eye_s=1.015, brow=.42, cheek_fat=.05, width=.98, nose_ball=.2, bags=.2, mouth_out=.06),
                    men=["short", "parted", "wavy"], beards=[("moustache", 4), ("none", 2), ("stubble", 2), ("chevron", 1.5), ("short", 1)], women=["low bun", "plait"], brows=1.2, flush=.25),
    "north indian": dict(skin=["#b07f59", "#a0704b", "#bd8d67", "#8f6040"], eyes=[(DARK, 5), (BROWN, 5), (HAZEL, .7)], hair=W(raven=2, black=6, softblack=2), kind=[WAV, STR], face={**_EU, "nose_h": 1.12, "nose_hump": .12, "nose_l": .08, "brow": .52, "eye_open": 1.03, "lip_u": 1.04, "lip_l": 1.08, "bags": .2, "nose_w": 1.02},
                         men=["short", "shoulder", "swept back"], beards=[("handlebar", 3), ("hungarian", 1.5), ("moustache", 2), ("full", 1.5), ("friendly chops", 1)], women=["plait", "low bun"], brows=1.25, flush=.3),
    "rajput": dict(like="north indian", beards=[("friendly chops", 3), ("hungarian", 3), ("kaiser", 1.5), ("handlebar", 2)]),
    "sikh": dict(like="north indian", men=["joora"], beards=[("sikh", 5), ("long", 1), ("full", 1)]),
    "pathan": dict(like="north indian", skin=["#bd8d67", "#b07f58", "#c99b78", "#a4744e"], eyes=[(BROWN, 5), (HAZEL, 2), (GREEN, 1.2), (DARK, 2), (GREY, .5)], hair=W(softblack=5, darkbrown=2, black=3), face=dict(nose_h=1.16, nose_hump=.18, jaw_sq=.2, cheek_fat=-.2), men=["shoulder", "short", "swept back"], beards=[("pathan", 5), ("full", 2), ("short", 1)]),
    "baluch": dict(like="pathan", skin=["#aa7a53", "#9a6a46", "#b98a64"], men=["shoulder"], beards=[("pathan", 3), ("long", 2), ("full", 2)]),
    "gurkha": dict(like="kazakh", skin=["#b07e58", "#a2714c", "#bc8b66"], face=dict(width=1.0, cheek=.55, fold=.5, puff=.4), men=["cropped", "army 1914"], beards=[("none", 5), ("thin", 1)]),
    "maori": dict(skin=["#a0704b", "#916141", "#b07f59", "#80523a"], eyes=[(DARK, 6), (BROWN, 3)], hair=W(black=6, softblack=3), kind=[WAV, CUR], face=dict(nose_w=1.22, nose_h=.96, nose_r=-.10, nose_b=1.1, lip_u=1.16, lip_l=1.2, brow=.68, jaw_sq=.45, jaw_w=1.03, width=1.02, cheek=.3, flare=.3, nose_ball=.4, mouth_out=.1, chin=.1), men=["putiki", "wavy", "shoulder"],
                  beards=[("none", 5), ("tuft", 1.5), ("short", 1)], women=["long", "wavy"], brows=1.1, flush=.3),
    "plains native american": dict(skin=["#a5704b", "#98633f", "#b37d57", "#8a5839"], eyes=[(DARK, 7), (BROWN, 2)], hair=W(raven=6, black=4), kind=[STR], face=dict(fold=.22, crease=.75, puff=.22, eye_tilt=1.6, nose_h=1.11, nose_hump=.20, nose_w=1.08, nose_l=.10, cheek=.72, cheek_fat=-.15, brow=.48, eye_open=.92, jaw_sq=.3, width=1.015, lip_u=.95, lip_l=1.02, mouth_w=1.05),
                                   men=["braids", "long", "braids plain"], beards=[("none", 1)], women=["plaits", "long"], beard_dense=.2, flush=.45, clean=True),
    "pacific northwest native": dict(like="plains native american", skin=["#b07e59", "#a3714d", "#bd8c68"], face=dict(nose_h=1.0, nose_hump=.08, width=1.03, cheek=.6, cheek_fat=.2, fold=.35, length=.98, lip_u=1.04), men=["long", "topknot", "shoulder"], beards=[("none", 4), ("thin", 1.5), ("tuft", 1)], women=["long", "plaits"], beard_dense=.5, clean=False),
    "andean": dict(skin=["#a06d48", "#91603d", "#ad7a55", "#825234"], eyes=[(DARK, 7), (BLACK, 2)], hair=W(raven=6, black=4), kind=[STR], face=dict(fold=.38, crease=.7, puff=.28, eye_tilt=2.0, nose_h=1.09, nose_hump=.20, nose_w=1.10, cheek=.68, brow=.38, eye_open=.90, width=1.02, length=.975, lip_u=1.05, lip_l=1.08, nose_r=.05),
                   men=["bowl", "shoulder", "andean plait"], beards=[("none", 8), ("thin", 1)], women=["plaits", "andean plait"], beard_dense=.35, flush=.8),
    "mapuche": dict(like="andean", skin=["#ac7a55", "#9f6e49", "#ba8963"], face=dict(nose_h=1.0, nose_hump=.08, width=1.03, cheek=.55, cheek_fat=.3, jaw_w=1.03), men=["mapuche"], beards=[("none", 8), ("thin", 1)], women=["plaits"], flush=.5),
    "llanero": dict(skin=["#b5835d", "#a06f4a", "#8a5b3d", "#c69673", "#744a32"], eyes=[(DARK, 5), (BROWN, 4), (HAZEL, 1)], hair=W(black=5, softblack=4, darkbrown=1), kind=[WAV, CUR, STR], face=dict(nose_w=1.09, nose_h=1.0, lip_u=1.10, lip_l=1.12, brow=.48, cheek=.28, fold=.06, eye_open=.97, flare=.15), wide=1.5,
                    men=["wavy", "curly", "short"], beards=[("moustache", 3), ("stubble", 3), ("none", 2), ("goatee", 1), ("drooping", .8)], women=["plait", "low bun"], brows=1.1, flush=.35),
    "african american": dict(like="akan", skin=["#6b452f", "#7e543a", "#573624", "#8d6146"], face=dict(nose_w=1.18, lip_u=1.28, lip_l=1.24, nose_h=.93, mouth_out=.2, cheek_fat=.05), men=["coils short", "coils", "cropped coils"], beards=[("none", 4), ("pencil", 2), ("goatee", 1), ("coiled", 1), ("moustache", 1.5)], women=["victory rolls", "coils", "low bun"], wide=1.2),
    "anglo-american": dict(like="northwest european", skin=["#d3a58a", "#cb9a7d", "#d9ae95", "#bf8c6d"], hair=W(brown=3, darkbrown=2.5, midbrown=2.5, lightbrown=1.5, darkblond=1.2, blond=.6, red=.6), face=dict(jaw_sq=.2, chin=.08)),
    "brazilian african": dict(like="akan", skin=["#5f3c29", "#6f4932", "#4f3021"], face=dict(nose_w=1.21, lip_u=1.32)),
    "brazilian european": dict(like="iberian"),
    "brazilian mixed": dict(like="llanero"),
}
# (people, changes) for the names used in design sheets
ALIAS = {}
for g, names in {"northwest european": "european english british briton welsh cornish french norman flemish dutch belgian norwegian danish swedish scandinavian swiss", "german": "prussian bavarian saxon hessian swabian landsknecht austrian-german east-frisian", "iberian": "spanish castilian catalan basque portuguese galician andalusian spaniard",
                 "italian-austrian": "italian austrian venetian tyrolean sardinian piedmontese corsican greek croat croatian istrian dalmatian albanian provencal roman lombard sicilian", "hungarian": "magyar szekler hajdu serb serbian romanian bosnian bosniak", "russian-slavic": "russian slavic ukrainian cossack polish belarusian czech slovak soviet siberian finnish estonian",
                 "turkish-anatolian": "turkish turk ottoman anatolian armenian circassian georgian caucasian kurdish azeri janissary tatar-crimean chechen", "north african": "arab berber moroccan algerian tunisian egyptian libyan amazigh kabyle tuareg moor syrian iraqi bedouin yemeni saharan rif lebanese palestinian mauritanian",
                 "omani-swahili": "omani afro-arab zanzibari hadrami muscat", "persian": "iranian qajar safavid lur bakhtiari qashqai afghan-persian tajik uzbek", "ethiopian-oromo": "ethiopian oromo amhara tigrayan eritrean somali afar abyssinian habesha gurage nubian", "hausa-fulani": "hausa fulani sokoto kanuri fula fulbe tukulor wolof mandinka senegalese songhai malian bambara",
                 "nupe-niger": "nupe niger yoruba igbo benin edo gwari nigerian ijaw tiv", "akan": "ashanti asante fante ghanaian ewe ga dahomean gurunsi mossi ivorian west-african", "lunda-kongo": "lunda kongo luba congolese chokwe teke african central-african bakongo mbundu imbangala", "zulu": "xhosa ndebele swazi sotho nguni tswana south-african boer-african mthethwa",
                 "swahili coast": "swahili makonde yao tanzanian kenyan zaramo nyamwezi mrima maasai ruga-ruga askari", "ovimbundu": "angolan umbundu bailundu herero ovambo cuanhama nyaneka", "kazakh": "kyrgyz mongol mongolian buryat turkmen kalmyk tatar bashkir uyghur nogai yakut", "han chinese": "chinese han cantonese hakka sichuanese taiwanese ming miao zhuang hui",
                 "manchu": "qing bannerman daur solon evenk", "japanese": "samurai ainu okinawan", "korean": "joseon", "vietnamese": "viet kinh annamese cham thai lao khmer burmese montagnard hmong tonkinese", "javanese-malay": "javanese malay indonesian sundanese balinese bugis madurese filipino moluccan ambonese acehnese makassarese dayak",
                 "bengali": "bihari odia tamil madrasi sinhalese south-indian assamese telugu bangladeshi mukti", "north indian": "indian mughal punjabi purbiya hindustani rohilla jat maratha dogra gujarati sepoy", "pathan": "pashtun afghan afridi", "baluch": "baluchi balochi", "gurkha": "nepali nepalese garhwali naga tibetan", "maori": "polynesian samoan tongan hawaiian moriori",
                 "plains native american": "native-american sioux lakota cheyenne comanche apache navajo pawnee osage choctaw cherokee iroquois mohawk creek seminole crow lenape huron wampanoag delaware plains algonquin abenaki shawnee cree", "pacific northwest native": "chinook haida tlingit nez-perce salish cayuse makah kwakwaka'wakw umatilla modoc yakama",
                 "andean": "quechua aymara inca bolivian peruvian andean-aymara altoplano guarani-chiriguano chiquitano ecuadorian", "mapuche": "araucanian chilean-mapuche pehuenche huilliche tehuelche tupi guarani tupinamba amazonian tupiniquim botocudo brazilian-native", "llanero": "colombian venezuelan mestizo pardo mixed mulatto chilean cuban mexican latin-american bolivian-mestizo peruvian-mestizo caboclo criollo gaucho panamanian zambo",
                 "african american": "black-american buffalo-soldier afro-american cimarron afro-colombian haitian caribbean", "anglo-american": "american white-american texan canadian australian boer afrikaner new-zealander pakeha californian minuteman colonial irish-american", "brazilian mixed": "brazilian bandeirante sertanejo", "brazilian african": "afro-brazilian"}.items():
    for n in names.split():
        ALIAS[n.replace("-", " ") if n not in PEOPLE else n] = (g, {})
ALIAS.update({"highlander": ("northwest european", {}), "scottish": ("northwest european", dict(red=3)), "scot": ("northwest european", dict(red=3)), "scots": ("northwest european", dict(red=3)), "irish": ("northwest european", dict(red=2.5)), "scandinavian": ("german", {}), "swedish": ("german", {}), "norwegian": ("german", {}), "danish": ("german", {}), "finnish": ("german", {}), "polish": ("russian-slavic", {}),
              "llanero mixed": ("llanero", {}), "european": ("northwest european", {}), "berber": ("north african", {}), "tuareg": ("north african", {}), "native american": ("plains native american", {}), "slavic": ("russian-slavic", {}), "greek": ("italian-austrian", {})})


def find(name):
    """key in PEOPLE for a people's name; understands many names of nations and regiments"""
    k = str(name).lower().replace("_", " ").strip()
    if k in PEOPLE:
        return k, {}
    k = k.replace("-", " ")
    for q in PEOPLE:
        if q.replace("-", " ") == k:
            return q, {}
    if k in ALIAS:
        return ALIAS[k]
    w = [x for x in re.split(r"[^a-z']+", k) if x]
    for n in range(len(w), 0, -1):                              # longest run of words that means something
        for i in range(len(w) - n + 1):
            s = " ".join(w[i:i + n])
            if s in ALIAS:
                return ALIAS[s]
            for q in PEOPLE:
                if s in q.replace("-", " ").split() or s == q.replace("-", " "):
                    return q, {}
    raise KeyError("unknown people '%s'; there are: %s" % (name, ", ".join(PEOPLE)))


def group(name):
    k, extra = find(name)
    g = dict(PEOPLE[k])
    while "like" in g:
        b = PEOPLE[g.pop("like")]
        g = {**b, **g, "face": {**b.get("face", {}), **g.get("face", {})}}
    if "red" in extra:
        g["hair"] = [(a, (w * extra["red"] if a in ("red", "auburn") else w)) for a, w in g["hair"]]
    return k, g


def _pick(items, u):
    """item from [(value, weight)] by a number 0..1"""
    items = [(x, 1.0) if isinstance(x, str) else x for x in items]
    w = np.cumsum([b for _, b in items])
    return items[min(int(np.searchsorted(w / w[-1], u)), len(items) - 1)][0]


class Dice:
    """numbers for a variant: every number is spread evenly over ten variants, so ten soldiers of a people look different"""

    def __init__(self, key, variant):
        self.key, self.i, self.k = key, int(variant) % 10, int(variant) // 10

    def u(self, what):
        s = int(hashlib.md5(("%s|%s|%d" % (self.key, what, self.k)).encode()).hexdigest()[:8], 16)
        r = np.random.default_rng(s)
        return (r.permutation(10)[self.i] + r.random(10)[self.i]) / 10

    def n(self, what):
        """normal number, never extreme"""
        u = np.clip(self.u(what), .02, .98)
        t = np.sqrt(-2 * np.log(min(u, 1 - u)))
        z = t - (2.30753 + .27061 * t) / (1 + .99229 * t + .04481 * t * t)
        return float(z if u > .5 else -z)


GREY_WORDS = {"greying": .35, "graying": .35, "grizzled": .45, "salt and pepper": .45, "grey streaks": .3, "grey": .85, "gray": .85, "white": 1.0, "silver": .95}
COLOUR_WORDS = [("blue black", "raven"), ("jet black", "raven"), ("raven", "raven"), ("dark brown", "darkbrown"), ("light brown", "lightbrown"), ("mid brown", "midbrown"), ("chestnut", "chestnut"), ("dark blond", "darkblond"), ("dark fair", "darkblond"), ("sandy", "darkblond"), ("straw", "blond"), ("blond", "blond"), ("fair", "darkblond"),
                ("auburn", "auburn"), ("ginger", "red"), ("red", "red"), ("black", "black"), ("brown", "brown"), ("dark", "darkbrown")]
HAIR_WORDS = [("chonmage", "chonmage"), ("qing", "qing"), ("shaved front", "qing"), ("manchu", "qing"), ("headring", "isicoco"), ("head ring", "isicoco"), ("isicoco", "isicoco"), ("putiki", "putiki"), ("tikitiki", "putiki"), ("scalplock", "roach"), ("scalp lock", "roach"), ("roach", "roach"), ("mohawk", "mohawk"), ("powdered", "wig"), ("wig", "wig"), ("side curl", "queue"),
              ("queue", "queue"), ("otter", "braids"), ("cornrow", "cornrows"), ("dreadlock", "dreadlocks"), ("gofer", "gofere"), ("afro", "afro"), ("ringlet", "ringlets"), ("twists", "twists"), ("oromo", "oromo"), ("many plaits", "oromo"), ("small braids", "oromo"), ("two braids", "braids plain"), ("two plaits", "plaits"), ("braids", "braids plain"), ("plaits", "plaits"), ("braid", "plait"), ("plait", "plait"),
              ("topknot", "topknot"), ("top knot", "topknot"), ("sangtu", "topknot"), ("joora", "joora"), ("knot at the nape", "low bun"), ("bun", "low bun"), ("chignon", "low bun"), ("knot", "topknot"), ("tied back", "long tied"), ("ponytail", "long tied"), ("victory", "victory rolls"), ("bob", "bob"), ("shaved crown", "chonmage"), ("shaved", "shaved"), ("shaven", "shaved"), ("bald", "bald"),
              ("waist", "long"), ("to the chest", "long"), ("long loose", "long"), ("shoulder", "shoulder"), ("to the collar", "shoulder"), ("collar length", "shoulder"), ("long curl", "cavalier"), ("long", "shoulder"), ("crew", "crew cut"), ("army", "army 1945"), ("regulation", "army 1914"), ("cropped", "cropped"), ("crop", "cropped"), ("close cut", "cropped"), ("very short", "cropped"), ("bowl", "bowl"),
              ("coil", "coils"), ("curly", "curly"), ("wavy", "wavy"), ("part", "parted"), ("swept back", "swept back"), ("combed back", "swept back"), ("slick", "slick"), ("oiled", "slick"), ("tousled", "tousled"), ("unkempt", "tousled"), ("short", "short")]
BEARD_WORDS = [("clean", "none"), ("none", "none"), ("no beard", "none"), ("beardless", "none"), ("heavy stubble", "heavy stubble"), ("stubble", "stubble"), ("unshaven", "stubble"), ("days", "stubble"), ("mutton", "mutton chops"), ("chops", "friendly chops"), ("side whisker", "side whiskers"), ("sideburn", "side whiskers"), ("whiskers", "side whiskers"), ("waxed", "hungarian"), ("hungarian", "hungarian"), ("handlebar", "handlebar"),
               ("upturned", "kaiser"), ("upswept", "kaiser"), ("walrus", "walrus"), ("pencil", "pencil"), ("droop", "drooping"), ("horseshoe", "horseshoe"), ("van dyke", "vandyke"), ("vandyke", "vandyke"), ("pointed beard", "vandyke"), ("goatee", "goatee"), ("chin beard", "chin beard"), ("chin tuft", "tuft"), ("wisp", "wispy"), ("thin", "thin"), ("sparse", "tuft"), ("tuft", "tuft"), ("imperial", "imperial"),
               ("bushy moustache", "chevron"), ("heavy moustache", "chevron"), ("thick moustache", "chevron"), ("big moustache", "ottoman"), ("large moustache", "ottoman"), ("curled moustache", "handlebar"), ("moustache", "moustache"), ("mustache", "moustache"), ("very long", "patriarch"), ("long", "long"), ("square", "square"), ("trimmed", "short boxed"), ("neat", "short boxed"), ("short", "short"), ("close", "short boxed"), ("full", "full"), ("bushy", "full"), ("beard", "full")]


def read(text, words, table, alias, default=None):
    """a style and a colour from free text such as 'brown, greying, to the collar'"""
    t = " " + str(text).lower().replace("-", " ").replace("_", " ") + " "
    k = t.strip()
    k = dict(alias).get(k, k)
    grey = next((v for w, v in GREY_WORDS.items() if " " + w in t), None)
    col = next((v for w, v in COLOUR_WORDS if " " + w in t), None)
    hx = re.search(r"#[0-9a-f]{6}", t)
    if k in table:
        return k, None if k in table and len(k.split()) == 1 else col, grey if k not in table else None
    st = next((v for w, v in words if " " + w in t), default)
    return st, hx.group(0) if hx else col, grey


class Person:
    """who somebody is; made by face(). face: proportions (dict, see head.FACE), skin: material text for body, hands and feet"""

    def __init__(self, **k):
        self.__dict__.update(k)

    def put(self, f, cover=None, hair=None, beard=None, look=None):
        """adds head skin, eyes, lashes, brows, hair and beard to the Figure f"""
        look = look if look is not None else self.look
        k = self.key + hashlib.md5(repr((cover, hair, beard)).encode()).hexdigest()[:4]
        style, bd = hair or self.hair, beard or self.beard
        p, hc = self.face, self.hair_color
        old = max(0.0, p["age"] - .35)
        h = hairs.style(style, seed=self.seed, cover=cover, line=self.line, recede=self.recede, **self.hair_opts)
        b = hairs.beard(bd, seed=self.seed, dense=self.beard_dense, **self.beard_opts)
        q = head.template(1.0)["v"]
        tone = b.tone(q) if getattr(b, "tone", None) else 0
        shade = 0.0 if self.sex == "f" else self.shadow
        shave = shade * (1 - tone) + np.maximum(b.shave, shade) * tone
        lin, hl = mat.rgb(self.tone), mat.rgb(hairs.blend(hc, self.white, self.grey))
        name = "skin of " + k
        m = head.skin_part(p, mat=name, tone=lin, shave=shave, hair=hl, scalp=h.scalp if h.scalp is not None else 0, brow=.55, lips=self.lips, flush=self.flush, tired=.35 + .4 * old, lash=.75 if self.sex == "f" else .6)
        paint = marks(self.paint, self.seed) if self.paint else None
        mat.define(name, lambda n: head.skin_material(n, self.tone, seed=self.seed % 97, age=p["age"], freckles=self.freckles, stubble=0 if self.sex == "f" else min(1, shade * 1.6), stubble_c=hc, paint=paint, dark=True))
        eye = "eye of " + k
        mat.define(eye, lambda n: head.eye_material(n, self.eyes, yellow=self.eye_yellow, red=.25 + .5 * old))
        m.v = head.place(m.v)
        f.add(m, "face", "Head")
        for part, n in ((head.eyes(p, mat=eye, look=look), "eyes"), (head.tear(p), "tear line")):
            part.v = head.place(part.v)
            f.add(part, n, "Head")
        h.put(f, p, hc, self.grey, self.white, seed=self.seed)
        b.put(f, p, self.beard_color, min(1, self.grey * 1.25), self.white, label="beard", seed=self.seed + 1)
        hairs.brows(self.brows, int(620 * self.brows), seed=self.seed).put(f, p, self.brow_color, self.grey * .5, self.white, label="brows")
        hairs.lashes(1.15 if self.sex == "f" else .9, seed=self.seed).put(f, p, label="lashes")
        return self


# ---------------------------------------------------------------- the cast: five people, made once with great care, who play all parts
ROLES = {"european": ("northwest european", ["northwest european", "german", "iberian", "italian-austrian", "hungarian", "russian-slavic", "anglo-american", "brazilian european"]),
         "african": ("akan", ["ethiopian-oromo", "hausa-fulani", "nupe-niger", "akan", "lunda-kongo", "zulu", "swahili coast", "ovimbundu", "african american", "brazilian african"]),
         "west asian": ("north indian", ["turkish-anatolian", "north african", "omani-swahili", "persian", "bengali", "north indian", "rajput", "sikh", "pathan", "baluch"]),
         "east asian": ("han chinese", ["kazakh", "han chinese", "manchu", "japanese", "korean", "vietnamese", "javanese-malay", "gurkha"]),
         "american": ("plains native american", ["maori", "plains native american", "pacific northwest native", "andean", "mapuche", "llanero", "brazilian mixed"])}
FEMALE = dict(brow=-.42, jaw_w=-.055, chin_w=-.10, chin=-.18, lip_u=.12, lip_l=.12, nose_w=-.05, nose_h=-.05, nose_l=-.12, nose_hump=-.05, eye_open=.05, eye_s=.022, length=-.03, jaw_sq=-.45, width=-.015, arch=.10, cheek_fat=.16, mouth_w=-.03, brow_z=.08, ear=-.04, neck=-.02, nose_ball=-.1, glab=-.05)            # softer and finer, not a doll
ROLE = {k: r for r, (_, ks) in ROLES.items() for k in ks}
_CAST = {}


def cast(role):
    """the fixed face of one of the five: the numbers of kit/cast/<role>.json over the mean of his people"""
    if role not in _CAST:
        P = {**head.FACE, **group(ROLES[role][0])[1]["face"]}
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast", role.replace(" ", "_") + ".json")
        if os.path.exists(f):
            P.update(json.load(open(f, encoding="utf8"))["face"])
        P["seed"] = 11 + 7 * list(ROLES).index(role)
        _CAST[role] = P
    return dict(_CAST[role])


def face(people="northwest european", variant=0, age=None, female=False, hair=None, beard=None, eyes=None, paint=None, scar=None, skin=None, hair_color=None, grey=None, look=None, sex=None, period=None, own=False, **over):
    """a person. The face is always one of the five of the cast (see ROLES; own=True: a new face from the numbers of the people and variant). people: see PEOPLE and ALIAS; variant 0..9 (more give other people); age in years; hair, beard: a style or free text ('brown, greying, to the collar'); eyes, skin: colours;
    paint: see MARKS; scar: brow, cheek, lip, chin; look: (degrees left, up); every number of head.FACE can be given too, e.g. nose_h=1.2"""
    key, g = group(people)
    fem = bool(female) or str(sex).lower()[:1] in ("f", "w")
    d = Dice(key + ("f" if fem else ""), variant)
    years = float(age) if age is not None else float(np.interp(d.u("age"), (0, .25, .7, 1), (20, 24, 34, 47)))
    a = float(np.clip((years - 16) / 54, .02, 1.1))
    old = max(0.0, a - .35)
    P = dict(head.FACE)
    m = g["face"]
    wide = g.get("wide", 1.0)
    for k, sd in SPREAD.items():
        P[k] = m.get(k, P[k]) + sd * wide * d.n(k)
    for k, v in m.items():
        if k not in SPREAD:
            P[k] = v
    if P["fold"]:
        P["fold"] = float(np.clip(P["fold"] + .18 * d.n("fold"), 0, 1.1))
    P["age"] = a
    P["cheek_fat"] += .25 * max(0, .15 - a) / .15 - .2 * old
    P["seed"] = int(hashlib.md5(("%s %d %s" % (key, int(variant), fem)).encode()).hexdigest()[:6], 16) % 9973
    if fem:                                                     # softer and finer, not a doll
        P["female"] = 1.0
        for k, v in FEMALE.items():
            P[k] += v
        P["brow"] = max(0, P["brow"])
    if own:
        P.update({k: v for k, v in over.items() if k in head.FACE})
    else:                                                       # one of the five; only skin, hair, beard, eyes, paint and a second, older age differ
        P = cast(ROLE.get(key, "european"))
        P["age"] = .78 if age is not None and years >= 45 else .26
        if fem:
            P["female"] = 1.0
            for k, v in FEMALE.items():
                P[k] += v
            P["brow"] = max(0, P["brow"])
    unknown = [k for k in over if k not in head.FACE and k not in ("line", "recede", "bald", "length", "beard_length", "brows", "freckles", "flush", "shadow", "white")]
    if unknown:
        raise TypeError("people.face: unknown " + ", ".join(unknown))
    # ---- colours
    tones = g["skin"]
    tone = skin or tones[int(d.u("skin") * len(tones)) % len(tones)]
    tone = re.search(r"#[0-9a-fA-F]{6}", tone).group(0) if "#" in tone else tone
    kind = _pick(g["kind"], d.u("kind"))
    # ---- hair
    st = col = gr = None
    if hair is not None:
        st, col, gr = read(hair, HAIR_WORDS, hairs.STYLES, hairs.ALIAS)
    if st is None:
        st = _pick(g.get("women") or ["low bun", "bob", "plait", "wavy"], d.u("hair")) if fem else _pick(g["men"], d.u("hair"))
    if kind == COI:                                             # the same names mean something else on coiled hair
        st = {"short": "coils", "cropped": "coils short", "wavy": "coils", "curly": "coils", "tousled": "coils", "parted": "coils short", "army 1914": "coils short", "army 1945": "coils short", "crew cut": "coils short", "swept back": "coils", "slick": "coils short", "cropped coils": "coils short"}.get(st, st)
    elif hair is None and not fem:
        st = {CUR: {"short": "curly", "tousled": "curly", "wavy": "curly", "parted": "wavy"}, WAV: {"short": "tousled"}}.get(kind, {}).get(st, st)
    st = hairs.find(st, hairs.STYLES, hairs.ALIAS) if st != "cropped coils" else "coils short"
    hc = hair_color or col or _pick(g["hair"], d.u("hairc"))
    hc = HAIR.get(hc, hc)
    if grey is None:
        grey = gr if gr is not None else float(np.clip((years - 38 - 8 * d.u("grey")) / 34, 0, 1))
    # ---- beard
    bst = bcol = bgr = None
    if fem:
        bst = "none"
    elif beard is not None:
        bst, bcol, bgr = read(beard, BEARD_WORDS, hairs.BEARDS, hairs.BEARD_ALIAS)
    if bst is None:
        bst = _pick(g["beards"], d.u("beard")) if years > 21 or key == "sikh" else "none"
    bst = hairs.find(bst, hairs.BEARDS, hairs.BEARD_ALIAS)
    bc = hairs.blend(hc, "#6a3018", .22) if hc in (HAIR["midbrown"], HAIR["lightbrown"], HAIR["darkblond"], HAIR["blond"], HAIR["brown"]) else hc
    shadow = 0.0 if g.get("clean") else (.30 + .16 * d.u("shadow")) * g.get("beard_dense", 1.0) * float(np.interp(years, (16, 20, 28), (.1, .5, 1)))
    return Person(key="%s %d %s" % (key, int(variant), hashlib.md5(repr((sorted(P.items()), tone, hc, paint, scar, eyes)).encode()).hexdigest()[:8]), people=key, variant=int(variant), face=P, seed=P["seed"], sex="f" if fem else "m", years=years, tone=tone, skin="skin " + tone,
                  eyes=HAIR.get(eyes, eyes) or _pick(g["eyes"], d.u("eyes")), eye_yellow=.8 if head.lum(mat.rgb(tone)) < .12 else .25, hair=st, hair_kind=kind, hair_color=hc, grey=float(grey), white=over.get("white", "#b5b0a6"), line=over.get("line", g.get("line", 0) + .5 * d.n("line") * .6),
                  recede=over.get("recede", float(np.clip((years - 30) / 45 + .35 * d.n("recede"), 0, 1)) * (0 if fem else .8)), hair_opts={k: over[k] for k in ("bald", "length") if k in over}, beard=bst, beard_color=HAIR.get(bcol, bcol) or bc, beard_dense=g.get("beard_dense", 1.0),
                  beard_opts={"length": over["beard_length"]} if "beard_length" in over else {}, brow_color=hairs.blend(hc, "#1a120d", .35), brows=over.get("brows", g.get("brows", 1.0) * (.78 if fem else 1.0) * (1 + .08 * d.n("brows"))), freckles=over.get("freckles", max(0, g.get("freckles", 0) * (1 + 1.2 * d.n("freckles")))),
                  flush=over.get("flush", g.get("flush", .5)), shadow=over.get("shadow", shadow), lips=None, paint=paint, scar=scar, look=look or (1.5 * d.n("look"), -1.0))


def put(f, people="northwest european", variant=0, cover=None, **kw):
    """face(...) and Person.put(f) in one call"""
    p = people if isinstance(people, Person) else face(people, variant, **kw)
    return p.put(f, cover=cover)


def marks(name, seed=0):
    return None
