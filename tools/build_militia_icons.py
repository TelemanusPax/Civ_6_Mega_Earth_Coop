"""Draws the icons of the militia units (mods/MegaEarthRules/Data/Militia.sql) and writes them as DDS atlases.

  python tools/build_militia_icons.py            writes mods/MegaEarthRules/Icons/Militia*.dds and MegaEarthMilitiaIcons.xml
  python tools/build_militia_icons.py --preview  also writes build/militia_icons.png to look at

Each era's militia has its own emblem: two crossed militia weapons in front of a helmet of that era
(the player's choice, see WEAPONS and helmet()). The unit icon and the
flag symbol are white figures like the game's own; the portrait puts the emblem on a dark red disc.
The game reads plain 32-bit DDS files from a mod (ImportFiles), no texture tools needed.
"""
import math
import os
import struct
import sys

from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "mods", "MegaEarthRules", "Icons")
ERAS = ["CLASSICAL", "MEDIEVAL", "RENAISSANCE", "INDUSTRIAL", "MODERN", "INFORMATION"]
PER_ROW, PER_COLUMN = 4, 2
BIG = 512  # drawing size, scaled down for each icon size

# (atlas, sizes, style)
ATLASES = [
    ("UNITS", [256, 80, 50, 38, 32, 22], "symbol"),
    ("UNITS_FOW", [32], "fow"),
    ("UNIT_FLAG_WHITE", [80, 32, 22], "white"),
    ("UNIT_FLAG_BLACK", [32], "black"),
    ("UNIT_PORTRAITS", [256, 200, 95, 70, 50, 38], "portrait"),
]
SUFFIX = {"UNITS": "", "UNITS_FOW": "_FOW", "UNIT_FLAG_WHITE": "_WHITE", "UNIT_FLAG_BLACK": "_BLACK", "UNIT_PORTRAITS": "_PORTRAIT"}


def rotate(points, angle, cx=BIG / 2, cy=BIG / 2):
    a = math.radians(angle)
    return [(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a), cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a)) for x, y in points]


def bar(d, x0, y0, x1, y1, width, angle, fill):
    """A straight piece from (x0, y0) to (x1, y1) of the given width, in the frame turned by angle."""
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    ox, oy = -dy / n * width / 2, dx / n * width / 2
    d.polygon(rotate([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy), (x1 - ox, y1 - oy), (x0 - ox, y0 - oy)], angle), fill=fill)


def poly(d, points, angle, fill):
    d.polygon(rotate(points, angle), fill=fill)


# The two crossed weapons of each era's militia, left then right (the player's own list, Classical to the last era).
WEAPONS = {
    "CLASSICAL": ("falx", "spear"),
    "MEDIEVAL": ("pitchfork", "axe"),
    "RENAISSANCE": ("musket", "pike"),
    "INDUSTRIAL": ("musket", "lever_rifle"),
    "MODERN": ("bolt_rifle", "hammer"),
    "INFORMATION": ("assault_rifle", "scythe"),
}


def draw_weapon(d, kind, angle, fill):
    """One weapon standing upright (grip at the bottom, head at the top), turned by angle."""
    c = BIG / 2
    if kind == "pitchfork":
        bar(d, c, 470, c, 150, 22, angle, fill)
        bar(d, c - 62, 150, c + 62, 150, 22, angle, fill)
        for x in (c - 56, c, c + 56):
            bar(d, x, 160, x, 52, 16, angle, fill)
            poly(d, [(x - 8, 56), (x + 8, 56), (x, 34)], angle, fill)
    elif kind == "falx":            # a Dacian falx: long grip, wide blade curving forward like a hook
        bar(d, c, 470, c, 260, 26, angle, fill)
        bar(d, c - 30, 262, c + 30, 262, 16, angle, fill)
        blade = []
        for i in range(17):                       # back edge, up
            t = i / 16
            blade.append((c - 20 + 100 * t * t, 262 - 200 * t))
        blade.append((c + 96, 50))                # point
        for i in range(17):                       # cutting edge, down
            t = 1 - i / 16
            blade.append((c + 22 + 80 * t * t, 262 - 170 * t))
        poly(d, blade, angle, fill)
    elif kind == "spear":
        bar(d, c, 480, c, 120, 16, angle, fill)
        poly(d, [(c, 28), (c + 26, 100), (c + 10, 140), (c - 10, 140), (c - 26, 100)], angle, fill)
    elif kind == "axe":
        bar(d, c, 470, c, 60, 22, angle, fill)
        poly(d, [(c + 8, 80), (c + 100, 50), (c + 118, 130), (c + 100, 200), (c + 8, 165)], angle, fill)
    elif kind == "musket":          # a smoothbore musket, no bayonet
        bar(d, c, 300, c, 50, 22, angle, fill)
        poly(d, [(c - 18, 290), (c + 18, 290), (c + 36, 470), (c - 26, 470)], angle, fill)
        bar(d, c + 10, 262, c + 30, 256, 10, angle, fill)
    elif kind == "pike":            # much longer than everything else, with a small narrow head
        bar(d, c, 500, c, 70, 14, angle, fill)
        poly(d, [(c, 12), (c + 14, 60), (c + 8, 84), (c - 8, 84), (c - 14, 60)], angle, fill)
    elif kind == "lever_rifle":     # a lever-action rifle: tube magazine under the barrel, lever loop at the wrist
        bar(d, c, 320, c, 50, 14, angle, fill)
        bar(d, c - 13, 300, c - 13, 90, 8, angle, fill)
        poly(d, [(c - 14, 310), (c + 14, 310), (c + 28, 470), (c - 20, 470)], angle, fill)
        loop = []
        for i in range(19):
            a = math.pi * i / 18
            loop.append((c - 14 - 34 * math.sin(a), 300 + 30 * (1 - math.cos(a))))
        for i in range(19):
            a = math.pi * (18 - i) / 18
            loop.append((c - 14 - 22 * math.sin(a), 308 + 18 * (1 - math.cos(a))))
        poly(d, loop, angle, fill)
    elif kind == "bolt_rifle":      # a bolt-action rifle with its bolt handle
        bar(d, c, 330, c, 50, 16, angle, fill)
        poly(d, [(c - 14, 320), (c + 14, 320), (c + 24, 470), (c - 22, 470)], angle, fill)
        bar(d, c + 8, 280, c + 40, 268, 10, angle, fill)
        d.ellipse([p for xy in rotate([(c + 40, 268)], angle) for p in (xy[0] - 11, xy[1] - 11, xy[0] + 11, xy[1] + 11)], fill=fill)
    elif kind == "hammer":          # a sledgehammer
        bar(d, c, 470, c, 130, 22, angle, fill)
        poly(d, [(c - 70, 70), (c + 70, 70), (c + 70, 150), (c - 70, 150)], angle, fill)
    elif kind == "assault_rifle":   # an AK-47: curved magazine, gas tube over the barrel
        bar(d, c, 300, c, 50, 16, angle, fill)
        bar(d, c + 13, 250, c + 13, 120, 9, angle, fill)
        poly(d, [(c - 14, 290), (c + 14, 290), (c + 22, 450), (c - 16, 440)], angle, fill)
        poly(d, [(c + 8, 205), (c + 62, 218), (c + 76, 272), (c + 8, 245)], angle, fill)
        bar(d, c - 8, 240, c - 34, 252, 14, angle, fill)
    elif kind == "scythe":          # long snath, grip on the side, wide curved blade across the top
        bar(d, c, 480, c, 90, 18, angle, fill)
        bar(d, c, 300, c + 44, 300, 16, angle, fill)
        blade = []
        for i in range(17):                       # top edge, out to the point
            t = i / 16
            blade.append((c + 10 - 170 * t, 80 - 30 * math.sin(math.pi * t) + 50 * t * t))
        for i in range(17):                       # bottom edge, back
            t = 1 - i / 16
            blade.append((c + 10 - 150 * t, 125 - 20 * math.sin(math.pi * t) + 10 * t * t))
        poly(d, blade, angle, fill)


def helmet(d, era, fill, cut):
    """The era's helmet behind the weapons, as a filled shape; cut draws its inner lines (eye slits, bands)."""
    c = BIG / 2
    if era == "CLASSICAL":          # a bronze-age conical helmet with a rim
        d.polygon([(c, c - 190), (c + 60, c - 100), (c + 120, c + 40), (c + 140, c + 110), (c - 140, c + 110),
                   (c - 120, c + 40), (c - 60, c - 100)], fill=fill)
        d.rectangle((c - 165, c + 95, c + 165, c + 140), fill=fill)
        d.rectangle((c - 130, c + 82, c + 130, c + 92), fill=cut)
    elif era == "MEDIEVAL":         # a Corinthian helmet: dome, long cheek guards, horsehair crest
        d.chord((c - 120, c - 130, c + 120, c + 110), 180, 360, fill=fill)
        d.rectangle((c - 120, c - 12, c + 120, c + 60), fill=fill)
        d.polygon([(c - 120, c + 50), (c - 40, c + 50), (c - 30, c + 190), (c - 90, c + 170)], fill=fill)
        d.polygon([(c + 120, c + 50), (c + 40, c + 50), (c + 30, c + 190), (c + 90, c + 170)], fill=fill)
        d.chord((c - 150, c - 200, c + 150, c + 40), 200, 340, fill=fill)
        d.polygon([(c - 95, c + 10), (c - 15, c + 10), (c - 15, c + 34), (c - 60, c + 40)], fill=cut)
        d.polygon([(c + 95, c + 10), (c + 15, c + 10), (c + 15, c + 34), (c + 60, c + 40)], fill=cut)
        d.rectangle((c - 9, c + 34, c + 9, c + 190), fill=cut)
    elif era == "RENAISSANCE":      # a plain medieval skullcap with a riveted band
        d.chord((c - 140, c - 150, c + 140, c + 150), 180, 360, fill=fill)
        d.polygon([(c - 18, c - 150), (c + 18, c - 150), (c, c - 178)], fill=fill)
        d.rectangle((c - 155, c - 5, c + 155, c + 40), fill=fill)
        d.rectangle((c - 150, c - 14, c + 150, c - 6), fill=cut)
    elif era == "INDUSTRIAL":       # a Napoleonic shako: tall, wider at the top, peak in front, plume on top
        d.polygon([(c - 105, c + 110), (c + 105, c + 110), (c + 130, c - 130), (c - 130, c - 130)], fill=fill)
        d.ellipse((c - 130, c - 150, c + 130, c - 110), fill=fill)
        d.chord((c - 150, c + 80, c + 150, c + 160), 0, 180, fill=fill)
        d.ellipse((c - 26, c - 225, c + 26, c - 130), fill=fill)
        d.rectangle((c - 125, c - 100, c + 125, c - 90), fill=cut)
        d.rectangle((c - 110, c + 88, c + 110, c + 96), fill=cut)
    elif era == "MODERN":           # a British Brodie helmet: shallow bowl, very wide flat brim
        d.chord((c - 120, c - 100, c + 120, c + 140), 180, 360, fill=fill)
        d.ellipse((c - 190, c + 0, c + 190, c + 60), fill=fill)
        d.rectangle((c - 112, c + 2, c + 112, c + 10), fill=cut)
    else:                           # an American M1 helmet: deep round dome, small flared brim
        d.chord((c - 140, c - 150, c + 140, c + 190), 180, 360, fill=fill)
        d.polygon([(c - 140, c + 20), (c + 140, c + 20), (c + 165, c + 85), (c + 70, c + 62), (c - 70, c + 62),
                   (c - 165, c + 85)], fill=fill)
        d.line([(c - 138, c + 22), (c + 138, c + 22)], fill=cut, width=8)


def emblem(era):
    """White figure on transparent, BIG x BIG: the era's helmet with the two weapons crossed in front of it,
    each set apart by a thin gap."""
    mask = Image.new("L", (BIG, BIG), 0)
    helmet(ImageDraw.Draw(mask), era, 255, 0)
    left, right = WEAPONS[era]
    for kind, angle in ((left, -30), (right, 30)):
        shape = Image.new("L", (BIG, BIG), 0)
        draw_weapon(ImageDraw.Draw(shape), kind, angle, 255)
        mask.paste(0, mask=shape.filter(ImageFilter.MaxFilter(21)))
        mask.paste(255, mask=shape)
    # a little smaller, so that long weapons stay inside the round portrait
    small = mask.resize((int(BIG * 0.86), int(BIG * 0.86)), Image.LANCZOS)
    mask = Image.new("L", (BIG, BIG), 0)
    mask.paste(small, ((BIG - small.width) // 2, (BIG - small.height) // 2))
    return mask


def make(era, style, size):
    mask = emblem(era)
    if style == "portrait":
        img = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((8, 8, BIG - 8, BIG - 8), fill=(40, 20, 18, 255))
        d.ellipse((24, 24, BIG - 24, BIG - 24), fill=(122, 30, 26, 255))
        glow = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
        ImageDraw.Draw(glow).ellipse((60, 40, BIG - 60, BIG - 150), fill=(255, 140, 90, 60))
        img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(40)))
        shadow = Image.new("RGBA", (BIG, BIG), (20, 8, 6, 0))
        shadow.putalpha(mask.filter(ImageFilter.GaussianBlur(8)).point(lambda v: int(v * 0.8)))
        img = Image.alpha_composite(img, shadow.transform(img.size, Image.AFFINE, (1, 0, -8, 0, 1, -10)))
        figure = Image.new("RGBA", (BIG, BIG), (236, 222, 196, 255))
        figure.putalpha(mask)
        img = Image.alpha_composite(img, figure)
        circle = Image.new("L", (BIG, BIG), 0)
        ImageDraw.Draw(circle).ellipse((8, 8, BIG - 8, BIG - 8), fill=255)
        img = Image.composite(img, Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0)), circle)
    else:
        color = {"symbol": (255, 255, 255), "white": (255, 255, 255), "fow": (150, 150, 150), "black": (0, 0, 0)}[style]
        img = Image.new("RGBA", (BIG, BIG), color + (0,))
        if style == "symbol":
            outline = mask.filter(ImageFilter.MaxFilter(17)).filter(ImageFilter.GaussianBlur(3))
            back = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
            back.putalpha(outline.point(lambda v: int(v * 0.55)))
            img = back
        figure = Image.new("RGBA", (BIG, BIG), color + (255,))
        figure.putalpha(mask)
        img = Image.alpha_composite(img, figure)
    return img.resize((size, size), Image.LANCZOS)


def write_dds(path, img):
    w, h = img.size
    header = struct.pack("<4sIIIIIII44xII4sIIIII5I", b"DDS ", 124, 0x100F, h, w, w * 4, 0, 1,
                         32, 0x41, b"\0\0\0\0", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000, 0x1000, 0, 0, 0, 0)
    r, g, b, a = img.split()
    with open(path, "wb") as f:
        f.write(header)
        f.write(Image.merge("RGBA", (b, g, r, a)).tobytes())


def main():
    rows = []
    preview = []
    for atlas, sizes, style in ATLASES:
        name = "ICON_ATLAS_MEGAEARTH_MILITIA_" + atlas
        for size in sizes:
            sheet = Image.new("RGBA", (size * PER_ROW, size * PER_COLUMN), (0, 0, 0, 0))
            for i, era in enumerate(ERAS):
                icon = make(era, style, size)
                sheet.paste(icon, ((i % PER_ROW) * size, (i // PER_ROW) * size))
            filename = "MegaEarthMilitia_%s_%d.dds" % (atlas, size)
            write_dds(os.path.join(OUT, filename), sheet)
            rows.append('\t\t<Row Name="%s" IconSize="%d" IconsPerRow="%d" IconsPerColumn="%d" Filename="%s"/>'
                        % (name, size, PER_ROW, PER_COLUMN, filename))
            if size in (256, 80):
                preview.append(sheet)
    defs = []
    for atlas, sizes, style in ATLASES:
        for i, era in enumerate(ERAS):
            defs.append('\t\t<Row Name="ICON_UNIT_MEGAEARTH_MILITIA_%s%s" Atlas="ICON_ATLAS_MEGAEARTH_MILITIA_%s" Index="%d"/>'
                        % (era, SUFFIX[atlas], atlas, i))
    xml = ('<?xml version="1.0" encoding="utf-8"?>\n<!-- Made by tools/build_militia_icons.py. -->\n<GameInfo>\n'
           '\t<IconTextureAtlases>\n' + "\n".join(rows) + '\n\t</IconTextureAtlases>\n'
           '\t<IconDefinitions>\n' + "\n".join(defs) + '\n\t</IconDefinitions>\n</GameInfo>\n')
    with open(os.path.join(OUT, "MegaEarthMilitiaIcons.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(xml)
    if "--preview" in sys.argv:
        width = max(s.width for s in preview)
        board = Image.new("RGBA", (width, sum(s.height for s in preview)), (60, 70, 80, 255))
        y = 0
        for s in preview:
            board.alpha_composite(s, (0, y))
            y += s.height
        os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
        board.save(os.path.join(ROOT, "build", "militia_icons.png"))
    print("%d atlases, %d icons" % (len(rows), len(defs)))


if __name__ == "__main__":
    main()
