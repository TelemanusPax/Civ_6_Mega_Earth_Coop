"""The symbols of the 29 city-states, drawn here from scratch like those of the civilizations (emblems.py): one each.

  python tools/civs/city_states.py out.png     a sheet with all of them
"""
import math
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from civs.emblems import SIZE, Pen, curve  # noqa: E402

DESIGNS = {}


def emblem(key, about):
    def keep(f):
        DESIGNS[key] = (about, f)
        return f
    return keep


def circle(n, r, start=-90):
    return [(r * math.cos(math.radians(start + 360 * i / n)), r * math.sin(math.radians(start + 360 * i / n))) for i in range(n)]


@emblem("STOCKHOLM", "Three crowns")
def _(e):
    for x, y in ((-46, -36), (46, -36), (0, 48)):
        p = e.at(x, y, scale=.5)
        p.poly([(-70, 60), (-86, -40), (-40, 0), (0, -66), (40, 0), (86, -40), (70, 60)]); p.dot(0, -74, 14); p.dot(-86, -50, 13); p.dot(86, -50, 13); p.rect(-70, 34, 70, 42, 0)


@emblem("ROMA", "Temple front")
def _(e):
    e.poly([(0, -86), (92, -34), (-92, -34)]); e.dot(0, -54, 10, 0); e.rect(-88, -26, 88, -14)
    for x in (-72, -36, 0, 36, 72):
        e.rect(x - 10, -8, x + 10, 60)
    e.rect(-84, 64, 84, 74); e.rect(-96, 78, 96, 90)


@emblem("MARRAKESH", "Horseshoe arch")
def _(e):
    e.rect(-82, -90, 82, 90); e.dot(0, -8, 52, 0); e.rect(-38, 20, 38, 92, 0); e.star(0, -6, 30, 8, .62)
    for x in (-62, 62):
        e.poly([(x, -80), (x + 12, -66), (x, -52), (x - 12, -66)], 0)


@emblem("OMDURMAN", "Domed tomb")
def _(e):
    e.path("M -56 40 C -66 -30 -20 -46 0 -70 C 20 -46 66 -30 56 40 Z"); e.rect(-4, -96, 4, -66); e.dot(0, -82, 8)
    e.rect(-76, 46, 76, 90); e.path("M -16 92 L -16 66 C -16 50 16 50 16 66 L 16 92 Z", 0)
    for x in (-88, 88):
        e.path("M %d 90 L %d 20 C %d 4 %d 4 %d 20 L %d 90 Z" % (x - 9, x - 9, x - 9, x + 9, x + 9, x + 9))


@emblem("BISSANDUGU", "Elephant")
def _(e):
    e.path("M -92 20 C -96 -40 -60 -62 -10 -60 C 10 -78 56 -74 66 -40 C 84 -30 88 0 84 30 C 82 52 96 56 98 46 L 98 60 C 90 78 66 70 66 40 C 66 26 60 16 50 14 L 44 14 L 44 78 L 18 78 L 18 30 L -44 30 L -44 78 L -70 78 L -74 36 C -84 36 -90 30 -92 20 Z")
    e.path("M 8 -50 C 34 -56 40 -10 22 4 C 6 0 -4 -30 8 -50 Z", 0); e.path("M 13 -42 C 28 -44 32 -14 21 -6 C 12 -12 6 -30 13 -42 Z"); e.dot(52, -30, 5, 0); e.stroke("M 54 20 C 60 34 72 40 84 32", 7)


@emblem("MENGO", "Royal drum")
def _(e):
    e.oval(0, -58, 72, 22); e.path("M -72 -50 C -64 0 -40 50 -26 84 L 26 84 C 40 50 64 0 72 -50 C 40 -24 -40 -24 -72 -50 Z")
    for x in (-44, -15, 15, 44):
        e.line([(x, -30 + abs(x) * -.12), (x * .42, 78)], 6, 0)
    e.oval(0, -58, 56, 13, 0, 0)


@emblem("PRETORIA", "Ox-wagon wheel")
def _(e):
    e.ring(0, 0, 78, 20)
    for p in e.around(12):
        p.rect(-5, -72, 5, -10)
    e.dot(0, 0, 24); e.dot(0, 0, 10, 0)


@emblem("MASQAT", "Khanjar")
def _(e):
    e.path("M -30 -92 L 30 -92 L 22 -72 L 14 -36 L 28 -26 L 28 -12 L -28 -12 L -28 -26 L -14 -36 L -22 -72 Z")
    e.path("M -26 -4 L 26 -4 C 24 30 34 56 82 60 C 84 72 80 82 70 90 C 14 92 -22 54 -26 -4 Z"); e.stroke("M 0 8 C 4 40 24 66 60 74", 6, 0); e.rect(-20, -62, 20, -56, 0)


@emblem("KATHMANDU", "Two peaks, moon and sun")
def _(e):
    e.poly([(-96, 80), (-38, -20), (-8, 28), (30, -50), (96, 80)]); e.poly([(30, -50), (48, -14), (34, -22), (24, -8), (12, -14)], 0); e.poly([(-38, -20), (-24, 2), (-36, -2), (-48, 0)], 0)
    e.crescent(-52, -62, 24, -90, .86, .42); e.dot(74, -66, 15)
    for p in e.at(74, -66).around(8):
        p.poly([(-4, -18), (4, -18), (0, -28)])


@emblem("LHASA", "Endless knot")
def _(e):
    w = 13
    k = e.at(turn=45, scale=.92)
    for c in (-44, 0, 44):
        k.line([(c, -62), (c, 62)], w); k.line([(-62, c), (62, c)], w)
    for i, x in enumerate((-44, 0, 44)):
        for j, y in enumerate((-44, 0, 44)):
            if (i + j) % 2 == 0:
                k.rect(x - 13, y - w / 2 - 5, x + 13, y - w / 2, 0); k.rect(x - 13, y + w / 2, x + 13, y + w / 2 + 5, 0)
            else:
                k.rect(x - w / 2 - 5, y - 13, x - w / 2, y + 13, 0); k.rect(x + w / 2, y - 13, x + w / 2 + 5, y + 13, 0)
    k.line([(-44, -62), (0, -62)], w); k.line([(0, 62), (44, 62)], w); k.line([(62, -44), (62, 0)], w); k.line([(-62, 0), (-62, 44)], w)
    k.line([(44, -62), (44, -78), (78, -78), (78, 44), (62, 44)], w); k.line([(-44, 62), (-44, 78), (-78, 78), (-78, -44), (-62, -44)], w)


@emblem("SRIRANGAPATNA", "War rockets")
def _(e):
    for x, y, t in ((-34, 10, -22), (0, -6, 0), (34, 10, 22)):
        p = e.at(x, y, t)
        p.path("M -13 0 L -13 -56 C -10 -74 -4 -84 0 -90 C 4 -84 10 -74 13 -56 L 13 0 Z"); p.rect(-4, 0, 4, 88); p.poly([(-13, 6), (-5, 6), (-12, 30)]); p.poly([(13, 6), (5, 6), (12, 30)]); p.rect(-14, -48, 14, -42, 0)


@emblem("AVA", "Pagoda")
def _(e):
    e.rect(-3, -98, 3, -60); e.dot(0, -84, 7)
    e.path("M 0 -78 C 6 -40 14 -14 40 14 C 50 26 54 34 56 46 L -56 46 C -54 34 -50 26 -40 14 C -14 -14 -6 -40 0 -78 Z")
    e.rect(-72, 50, 72, 64); e.rect(-88, 68, 88, 88); e.rect(-34, 8, 34, 13, 0); e.rect(-24, -8, 24, -4, 0)


@emblem("KUTARAJA", "Ship under the crescent")
def _(e):
    e.path("M -92 40 L 92 34 C 80 66 60 78 40 80 L -46 80 C -70 78 -84 62 -92 40 Z"); e.rect(-4, -60, 4, 40); e.path("M 10 -52 C 60 -30 74 0 76 26 L 10 28 Z"); e.path("M -10 -36 L -10 30 L -66 32 C -58 6 -40 -20 -10 -36 Z")
    e.crescent(-54, -62, 27, 0, .82, .4)


@emblem("MAYNILA", "Sun of eight rays")
def _(e):
    e.dot(0, 0, 34)
    for p in e.around(8):
        p.poly([(-10, -40), (-6, -92), (6, -92), (10, -40)]); p.poly([(-17, -40), (-13, -40), (-14, -76)]); p.poly([(17, -40), (13, -40), (14, -76)])


@emblem("SYDNEY", "Southern Cross")
def _(e):
    for x, y, r in ((0, 72, 24), (-56, -6, 23), (6, -70, 24), (58, -26, 21)):
        e.star(x, y, r, 7, .5)
    e.star(26, 18, 13, 5)


@emblem("BYTOWN", "Maple leaf")
def _(e):
    for p in e.both():
        p.poly([(0, -94), (18, -56), (38, -66), (30, -14), (56, -42), (62, -26), (92, -30), (80, 2), (94, 12), (44, 48), (50, 64), (4, 58), (4, 60), (0, 60)])
    e.rect(-4, 50, 4, 96)


@emblem("NEW_ECHOTA", "Seven-pointed star")
def _(e):
    e.star(0, 0, 94, 7, .56); e.dot(0, 0, 30, 0); e.star(0, 0, 24, 7, .5)


@emblem("CAP_HAITIEN", "Royal palm")
def _(e):
    e.path("M -9 90 C -4 40 -12 0 -5 -24 L 5 -24 C 12 0 4 40 9 90 Z")
    for p in e.at(0, -30).both():
        p.path("M 0 0 C 20 -40 60 -40 84 -6 C 60 -18 30 -14 0 0 Z"); p.path("M 0 0 C 24 -14 62 2 70 44 C 50 20 26 8 0 0 Z"); p.path("M 0 0 C 0 -40 24 -62 54 -58 C 34 -46 16 -30 0 0 Z")
    e.path("M -5 -30 L 0 -86 L 5 -30 Z"); e.rect(-56, 84, 56, 94)


@emblem("ASUNCION", "Star in a wreath")
def _(e):
    e.star(0, -10, 40)
    for p in e.both():
        p.arc(0, 0, 74, -62, 86, 6)
        for a in range(-56, 88, 18):
            q = p.at(74 * math.cos(math.radians(a)), 74 * math.sin(math.radians(a)), a)
            q.oval(10, -6, 14, 6, -50); q.oval(-10, -6, 13, 6, 50)


@emblem("CAIRO", "Pyramids and sun")
def _(e):
    e.dot(34, -48, 26); e.poly([(-34, -52), (54, 72), (-96, 72)]); e.poly([(-34, -52), (-20, 72), (-28, 72)], 0)
    e.poly([(46, 0), (98, 72), (6, 72)], 1); e.line([(46, 0), (4, 62)], 5, 0); e.rect(-96, 78, 98, 88)


@emblem("LISBOA", "Caravel")
def _(e):
    e.path("M -90 30 C -70 40 60 42 92 14 C 88 50 70 72 50 80 L -50 80 C -72 72 -86 54 -90 30 Z"); e.rect(-30, -78, -24, 40); e.rect(30, -60, 36, 40)
    e.path("M -34 -72 C -84 -40 -88 0 -78 20 C -60 14 -44 14 -34 18 Z"); e.path("M -18 -74 C 14 -50 20 -10 16 20 C 4 16 -8 16 -18 20 Z"); e.path("M 42 -56 C 70 -36 78 -8 74 12 C 62 12 52 14 42 18 Z")
    e.rect(8 - 14, -36, 8 - 8, -8, 0); e.rect(-13, -25, 7, -19, 0)


@emblem("GHARDAIA", "Sign of the free people")
def _(e):
    for y, f in ((-1, 1), (1, -1)):
        e.line([(70 * math.cos(math.radians(a)), y * 78 - y * 70 * math.sin(math.radians(a)) * .9) for a in range(8, 173, 5)], 20)
    e.rect(-10, -92, 10, 92)


@emblem("GEORGETOWN", "Giant water lily")
def _(e):
    e.oval(0, 46, 92, 38); e.oval(0, 44, 78, 28, 0, 0); e.oval(0, 48, 72, 24); e.poly([(0, 48), (64, 92), (30, 98)], 0)
    for a, r in ((-64, 62), (64, 62), (-34, 82), (34, 82), (0, 92)):
        p = e.at(0, 34, a); p.path("M 0 0 C -24 -%d -10 -%d 0 -%d C 10 -%d 24 -%d 0 0 Z" % (r * .4, r * .8, r, r * .8, r * .4))
    for a in (-49, -17, 17, 49):
        e.at(0, 34, a).line([(0, -14), (0, -58)], 4, 0)


@emblem("HANSEONG", "Taegeuk")
def _(e):
    e.dot(0, 0, 50); e.line(curve("M -47 -16 C -30 -52 6 -38 0 0 C -6 38 30 52 47 16"), 8, 0)
    for a, bars in ((-45, (1, 1, 1)), (45, (0, 1, 0)), (135, (0, 0, 0)), (225, (1, 0, 1))):
        p = e.at(turn=a + 90)
        for i, whole in enumerate(bars):
            y = -70 - i * 11
            p.rect(-24, y - 4, 24, y + 4)
            if not whole:
                p.rect(-4, y - 6, 4, y + 6, 0)


@emblem("LAHORE", "Lion with a sword")
def _(e):
    e.path("M -84 84 L -84 66 L -66 60 C -74 20 -56 -2 -26 -8 C -34 -40 -16 -66 14 -64 L 26 -76 L 34 -60 C 48 -54 54 -44 58 -34 L 70 -26 L 64 -12 L 44 -8 C 46 6 40 22 34 34 L 42 66 L 58 70 L 58 84 L 22 84 L 8 40 L -14 44 L -10 66 L 4 72 L 4 84 L -36 84 L -40 62 L -52 70 L -52 84 Z")
    e.dot(36, -44, 5, 0); e.stroke("M 2 -44 C 14 -26 12 -8 -4 6", 6, 0); e.stroke("M -72 48 C -100 30 -96 -6 -78 -20", 9); e.dot(-76, -24, 11)
    e.path("M 60 40 L 72 34 C 90 -10 92 -60 72 -94 C 76 -50 72 0 56 30 Z"); e.line([(48, 26), (80, 42)], 8)


@emblem("ANTANANARIVO", "Zebu")
def _(e):
    e.path("M -26 -20 C -30 10 -20 60 -14 80 C -6 92 6 92 14 80 C 20 60 30 10 26 -20 C 14 -30 -14 -30 -26 -20 Z")
    for p in e.both():
        p.path("M 20 -14 C 60 -14 74 -48 58 -94 C 88 -60 88 0 26 6 Z"); p.path("M 26 8 C 46 4 66 10 74 20 C 58 30 38 28 26 18 Z"); p.dot(12, 14, 5, 0); p.oval(6, 76, 3, 5, 0, 0)


@emblem("DIRIYAH", "Desert fort")
def _(e):
    for x in (-66, 66):
        e.poly([(x - 28, 84), (x - 20, -40), (x + 20, -40), (x + 28, 84)])
        for d in (-20, -4, 12):
            e.rect(x + d, -54, x + d + 8, -38)
        e.poly([(x, -26), (x + 8, -10), (x - 8, -10)], 0)
    e.rect(-44, 0, 44, 84)
    for x in range(-40, 40, 16):
        e.poly([(x, 0), (x + 8, -16), (x + 16, 0)])
    e.path("M -14 86 L -14 52 C -14 36 14 36 14 52 L 14 86 Z", 0)
    for x in (-28, 0, 28):
        e.poly([(x, 12), (x + 7, 26), (x - 7, 26)], 0)


@emblem("HONOLULU", "Sea turtle")
def _(e):
    for p in e.both():
        p.path("M 34 -40 C 60 -70 92 -66 96 -28 C 98 -12 92 -2 88 4 C 82 -20 66 -26 42 -16 Z")
        p.path("M 26 44 C 48 48 62 66 60 88 C 42 86 26 74 16 58 Z")
    e.oval(0, 8, 46, 58); e.oval(0, -70, 17, 23)
    e.poly([(-13, 60), (13, 60), (0, 84)])
    e.poly([(14 * math.cos(math.radians(60 * i)) * 1.25, 6 + 16 * math.sin(math.radians(60 * i)) * 1.25) for i in range(6)], 0)
    for i in range(6):
        c, s = math.cos(math.radians(60 * i)), math.sin(math.radians(60 * i))
        e.line([(17.5 * c, 6 + 20 * s), (39 * c, 7 + 49 * s)], 6, 0, False)


@emblem("REYKJAVIK", "Volcano over the sea")
def _(e):
    e.poly([(-82, 50), (-24, -22), (24, -22), (82, 50)]); e.poly([(-24, -22), (24, -22), (14, 0), (4, -8), (-6, 16), (-14, -4)], 0)
    e.stroke("M 0 -34 C -10 -52 14 -58 2 -82", 12); e.stroke("M -24 -40 C -38 -54 -20 -64 -34 -80", 10); e.stroke("M 24 -40 C 14 -54 38 -62 30 -80", 10)
    for y in (64, 84):
        e.line([(x, y + 6 * math.sin(x / 11)) for x in range(-90, 91, 4)], 9)


def draw(key, size=512, margin=0.02):
    """The symbol as an L image, white shape on black."""
    pen = Pen()
    DESIGNS[key][1](pen.at(scale=1 - 2 * margin))
    return pen.image.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    n, cols = 150, 7
    sheet = Image.new("RGB", (cols * n, (len(DESIGNS) + cols - 1) // cols * (n + 16)), (28, 34, 46))
    d = ImageDraw.Draw(sheet)
    for i, (key, (about, _f)) in enumerate(DESIGNS.items()):
        x, y = i % cols * n, i // cols * (n + 16)
        sheet.paste((235, 235, 235), (x + 6, y + 4), draw(key, n - 44)); sheet.paste((235, 235, 235), (x + n - 34, y + n - 40), draw(key, 28)); d.text((x + 4, y + n - 14), about, fill=(255, 220, 120))
    sheet.save(sys.argv[1])
