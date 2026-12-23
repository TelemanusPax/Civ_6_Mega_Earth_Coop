"""Makes the pictures of mods/MegaEarthCivs from the choices in tools/civs/picks.json.

  python tools/build_civ_art.py [CIVILIZATION ...]      then run tools/build_civs.py

It needs the paintings in build/art/src (tools/civs/fetch_pictures.py) and the frames (tools/civs/frame_plain_blender.py).
With names, only the large pictures of those civilizations are made again; the icons are always made.

  MegaEarthPortrait_*    the main painting in its frame on nothing, for the loading screen
  MegaEarthWall_*        the wall behind it, also for the diplomacy screen
  MegaEarthPainting_*    all paintings of a leader without frame, tall or wide, for the diplomacy screen
  MegaEarthFrame_*       the two frames for them
  MegaEarthCivIcons_*    the symbols of civilizations and city-states, white: the game colors them
  MegaEarthLeaderIcons_* the faces, round
"""
import glob
import os
import struct
import sys

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_showcase import portrait  # noqa: E402
from civs import art, city_states, emblems, pictures, roster, treat  # noqa: E402
from civs.faces import FACES  # noqa: E402

OUT = os.path.join(ROOT, "mods", "MegaEarthCivs", "Images")
MARGIN = 0.07       # around the symbols
PLAIN_UP_TO = 80    # icons up to this size are not compressed: they would look dirty


def write_dds(path, image, compress=True):
    """With transparency if the image has it. Compressed as DXT1 or DXT5, else 32 bits."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if compress:
        image.save(path, pixel_format="DXT5" if image.mode == "RGBA" else "DXT1")
        return
    w, h = image.size
    header = struct.pack("<4sIIIIIII44xII4sIIIII5I", b"DDS ", 124, 0x100F, h, w, w * 4, 0, 1,
                         32, 0x41, b"\0\0\0\0", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000, 0x1000, 0, 0, 0, 0)
    r, g, b, a = image.convert("RGBA").split()
    with open(path, "wb") as f:
        f.write(header + Image.merge("RGBA", (b, g, r, a)).tobytes())


def painting(c, n, large=False):
    return portrait(c.key, next(row for row in pictures.P[c.key] if row[0] == n), large)


def loading(c, n):
    """The main painting in the tall frame, 820 high, with air above it: the game puts the picture's top at the top of the screen."""
    f = treat.slim(portrait(c.key, next(row for row in pictures.P[c.key] if row[0] == n), "tall"), "tall")
    f = f.crop(f.getbbox())
    f = f.resize((round(f.width * 820 / f.height), 820), Image.LANCZOS)
    out = Image.new("RGBA", (840, 1000), (0, 0, 0, 0))
    at = ((840 - f.width) // 2, 86)
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 0))
    shadow.paste((0, 0, 0, 180), (at[0] + 6, at[1] + 12), f.getchannel("A"))
    out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(8)))
    out.alpha_composite(f, at)
    return out


def face(picture, place, size=256):
    x, y, r = place
    r *= treat.W
    x, y = x * treat.W, y * treat.H
    x, y = min(max(x, r), treat.W - r), min(max(y, r), treat.H - r)
    im = picture.resize((size, size), Image.LANCZOS, box=(x - r, y - r, x + r, y + r)).convert("RGBA")
    mask = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(mask).ellipse((4, 4, size * 4 - 5, size * 4 - 5), fill=255)
    im.putalpha(mask.resize((size, size), Image.LANCZOS))
    return im


def atlas(cells, size):
    out = Image.new("RGBA", (art.PER_ROW * size, art.PER_ROW * size), (0, 0, 0, 0))
    for i, cell in enumerate(cells):
        out.paste(cell(size), (i % art.PER_ROW * size, i // art.PER_ROW * size))
    return out


def symbol(mask):
    def at(size):
        im = Image.new("RGBA", (size, size), (255, 255, 255, 0))
        im.putalpha(mask.resize((size, size), Image.LANCZOS))
        return im
    return at


def main():
    picks, only, faces = art.picks(), sys.argv[1:], []
    for c in roster.CIVS:
        numbers = picks[c.key]["portraits"]
        with_face = next(n for n in numbers if (c.key, n) in FACES)
        round_face = face(painting(c, with_face), FACES[c.key, with_face])
        faces.append(lambda size, im=round_face: im.resize((size, size), Image.LANCZOS))
        if only and c.key not in only:
            continue
        color = art.scheme(c)[0]
        write_dds(os.path.join(OUT, art.portrait_name(c)), loading(c, numbers[0]))
        write_dds(os.path.join(OUT, art.background_name(c)), treat.wall(color, 1920, 1080))
        for old in glob.glob(os.path.join(OUT, "MegaEarthPainting_%s_*.dds" % c.leader_key)):
            os.remove(old)
        for n in numbers:
            write_dds(os.path.join(OUT, art.painting_name(c, n)), painting(c, n, True))
        print(c.key, flush=True)
    for shape in treat.SHAPES if not only or "FRAMES" in only else ():
        write_dds(os.path.join(OUT, art.frame_name(shape)), treat.hanging(shape)[0])
    symbols = [symbol(emblems.draw(c.key, picks[c.key]["emblem"], 512, MARGIN)) for c in roster.CIVS]
    symbols += [symbol(city_states.draw(s[0], 512, MARGIN)) for s in roster.CITY_STATES]
    for size in art.SYMBOL_SIZES:
        write_dds(os.path.join(OUT, art.symbol_file(size)), atlas(symbols, size), size > PLAIN_UP_TO)
    for size in art.LEADER_SIZES:
        write_dds(os.path.join(OUT, art.leader_file(size)), atlas(faces, size), size > PLAIN_UP_TO)


if __name__ == "__main__":
    main()
