"""The symbols of the civilizations, drawn here from scratch: two or three ideas for each, white on nothing.

Every symbol is a function that draws on a square from -100 to 100, y down. The game tints the white shape with the
civilization's second color, so a symbol is one flat shape that must still be clear at 22 pixels.

  python tools/civs/emblems.py out.png     a sheet with all of them
"""
import math
import re
import sys

from PIL import Image, ImageDraw

SIZE = 1536


class Pen:
    def __init__(self):
        self.image = Image.new("L", (SIZE, SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.m = (1, 0, 0, 1, 0, 0)

    # --- where to draw
    def at(self, x=0, y=0, turn=0, scale=1, flip=False):
        """A copy of this pen that draws moved, turned (degrees, clockwise) and scaled."""
        p = Pen.__new__(Pen)
        p.image, p.draw = self.image, self.draw
        c, s = math.cos(math.radians(turn)) * scale, math.sin(math.radians(turn)) * scale
        a, b, d, e, tx, ty = self.m
        n = (-c if flip else c, s if not flip else -s, -s, c)
        # columns: x axis (n0, n1), y axis (n2, n3)
        p.m = (a * n[0] + d * n[1], b * n[0] + e * n[1], a * n[2] + d * n[3], b * n[2] + e * n[3], a * x + d * y + tx, b * x + e * y + ty)
        return p

    def around(self, n, start=0):
        return [self.at(turn=start + 360 * i / n) for i in range(n)]

    def both(self):
        return [self, self.at(flip=True)]

    def _map(self, points):
        a, b, d, e, tx, ty = self.m
        k = SIZE / 200
        return [((a * x + d * y + tx + 100) * k, (b * x + e * y + ty + 100) * k) for x, y in points]

    def _w(self, w):
        return w * math.hypot(self.m[0], self.m[1]) * SIZE / 200

    # --- shapes: ink 1 draws, ink 0 cuts
    def poly(self, points, ink=1):
        self.draw.polygon(self._map(points), fill=255 * ink)

    def dot(self, x, y, r, ink=1):
        (cx, cy), = self._map([(x, y)])
        r = self._w(r)
        self.draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255 * ink)

    def oval(self, x, y, rx, ry, turn=0, ink=1):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        self.poly([(x + rx * math.cos(t) * c - ry * math.sin(t) * s, y + rx * math.cos(t) * s + ry * math.sin(t) * c)
                   for t in (i * math.pi / 60 for i in range(120))], ink)

    def ring(self, x, y, r, w, ink=1):
        self.line([(x + r * math.cos(i * math.pi / 90), y + r * math.sin(i * math.pi / 90)) for i in range(181)], w, ink)

    def arc(self, x, y, r, a, b, w, ink=1):
        n = max(int(abs(b - a) / 2), 2)
        self.line([(x + r * math.cos(math.radians(a + (b - a) * i / n)), y + r * math.sin(math.radians(a + (b - a) * i / n))) for i in range(n + 1)], w, ink)

    def line(self, points, w, ink=1, ends=True):
        q = self._map(points)
        w = self._w(w)
        for (x0, y0), (x1, y1) in zip(q, q[1:]):
            d = math.hypot(x1 - x0, y1 - y0) or 1
            nx, ny = (y0 - y1) / d * w / 2, (x1 - x0) / d * w / 2
            self.draw.polygon([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], fill=255 * ink)
        for x, y in (q if ends else q[1:-1]):
            self.draw.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255 * ink)

    def rect(self, x0, y0, x1, y1, ink=1):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], ink)

    def path(self, text, ink=1):
        self.poly(curve(text), ink)

    def stroke(self, text, w, ink=1):
        self.line(curve(text), w, ink)

    def star(self, x, y, r, n=5, inner=0.42, turn=-90, ink=1):
        self.poly([(x + (r if i % 2 == 0 else r * inner) * math.cos(math.radians(turn + 180 * i / n)),
                    y + (r if i % 2 == 0 else r * inner) * math.sin(math.radians(turn + 180 * i / n))) for i in range(2 * n)], ink)

    def crescent(self, x, y, r, open_to=0, thin=0.8, shift=0.36, ink=1):
        c, s = math.cos(math.radians(open_to)), math.sin(math.radians(open_to))
        self.dot(x, y, r, ink)
        self.dot(x + c * r * shift, y + s * r * shift, r * thin, 1 - ink)


def curve(text):
    """The points of a path: M L C Q Z with absolute coordinates."""
    out, at = [], (0, 0)
    for op, rest in re.findall(r"([MLCQZ])([^MLCQZ]*)", text):
        v = [float(x) for x in re.findall(r"-?\d+\.?\d*", rest)]
        p = list(zip(v[::2], v[1::2]))
        if op in "ML":
            out += p
        elif op == "C":
            for a, b, c in zip(p[::3], p[1::3], p[2::3]):
                s = out[-1]
                out += [tuple((1 - t) ** 3 * s[k] + 3 * (1 - t) ** 2 * t * a[k] + 3 * (1 - t) * t * t * b[k] + t ** 3 * c[k] for k in (0, 1)) for t in (i / 24 for i in range(1, 25))]
        elif op == "Q":
            for a, c in zip(p[::2], p[1::2]):
                s = out[-1]
                out += [tuple((1 - t) ** 2 * s[k] + 2 * (1 - t) * t * a[k] + t * t * c[k] for k in (0, 1)) for t in (i / 20 for i in range(1, 21))]
        elif op == "Z":
            out.append(out[0])
    return out


DESIGNS = {}


def emblem(civ, about):
    def keep(f):
        DESIGNS.setdefault(civ, []).append((about, f))
        return f
    return keep


# ------------------------------------------------------------------ Europe
@emblem("BRITAIN", "Royal crown")
def _(e):
    e.path("M -66 62 L 66 62 L 66 82 L -66 82 Z")
    for p in e.both():
        p.path("M 0 50 L 0 -8 C 4 -44 40 -58 62 -40 C 84 -20 78 18 62 50 Z")
    for p in e.both():
        p.path("M 12 40 C 12 0 26 -30 44 -26 C 62 -20 60 14 48 40 Z", 0)
    e.rect(-6, -40, 6, 50)
    e.dot(0, -50, 13)
    e.rect(-5, -94, 5, -58); e.rect(-16, -83, 16, -73)
    for x in (-42, 0, 42):
        e.dot(x, 72, 6, 0)


@emblem("BRITAIN", "Union cross")
def _(e):
    e.dot(0, 0, 90)
    for t in (45, 135):
        p = e.at(turn=t); p.rect(-100, -20, 100, 20, 0); p.rect(-90, -9, 90, 9)
    for w, ink in ((28, 0), (17, 1)):
        e.rect(-100, -w, 100, w, ink); e.rect(-w, -100, w, 100, ink)
    e.ring(0, 0, 97, 13, 0); e.ring(0, 0, 87, 7)


@emblem("BRITAIN", "Anchor")
def _(e):
    e.ring(0, -70, 16, 10); e.rect(-8, -56, 8, 74); e.rect(-40, -42, 40, -28)
    for p in e.both():
        p.stroke("M 0 76 C 36 72 62 50 68 16", 15)
        p.poly([(44, 22), (88, 28), (72, -12)])


@emblem("FRANCE", "Imperial bee")
def _(e):
    e.oval(0, 34, 25, 54); e.dot(0, -34, 23); e.dot(0, -62, 15)
    for y in (18, 40, 62):
        e.rect(-40, y - 4, 40, y + 4, 0)
    for p in e.both():
        p.path("M 12 -30 C 40 -70 92 -50 88 -12 C 84 24 56 54 34 60 C 40 24 30 0 12 -30 Z")
        p.stroke("M 26 -22 C 50 -20 64 0 56 36", 5, 0)
        p.stroke("M 6 -72 C 10 -86 20 -92 30 -90", 5)


@emblem("FRANCE", "Fleur-de-lis")
def _(e):
    e.path("M 0 -94 C 30 -54 30 -20 12 26 L -12 26 C -30 -20 -30 -54 0 -94 Z")
    for p in e.both():
        p.path("M 14 26 C 20 -14 34 -48 62 -48 C 90 -48 96 -10 74 6 C 68 10 58 8 56 0 C 72 -8 66 -26 54 -22 C 42 -16 36 2 34 26 Z")
        p.path("M 10 42 C 14 60 26 74 46 76 C 34 88 10 86 6 60 Z")
    e.rect(-44, 24, 44, 40); e.path("M 0 40 L 12 70 L 0 92 L -12 70 Z")


@emblem("SPAIN", "Castle of Castile")
def _(e):
    e.rect(-74, 0, 74, 84); e.rect(-24, -56, 24, 10)
    for x0, y in ((-74, 0), (34, 0), (-24, -56)):
        w = 40 if x0 != -24 else 48
        e.rect(x0 - 4, y - 14, x0 + w + 4, y + 2)
        for i in range(3):
            s = (w + 8) / 5
            e.rect(x0 - 4 + 2 * i * s, y - 28, x0 - 4 + (2 * i + 1) * s, y - 12)
    e.path("M -18 84 L -18 48 C -18 22 18 22 18 48 L 18 84 Z", 0)
    e.path("M -8 -8 L -8 -28 C -8 -40 8 -40 8 -28 L 8 -8 Z", 0)
    for x in (-52, 52):
        e.path("M %d 50 L %d 30 C %d 18 %d 18 %d 30 L %d 50 Z" % (x - 7, x - 7, x - 7, x + 7, x + 7, x + 7), 0)


@emblem("SPAIN", "Cross of Burgundy")
def _(e):
    for t in (45, 135):
        p = e.at(turn=t)
        p.rect(-96, -11, 96, 11)
        for x in (-72, -36, 26, 60):
            p.poly([(x, -11), (x + 6, -30), (x + 20, -30), (x + 18, -11)]); p.poly([(x + 6, 11), (x + 4, 30), (x + 18, 30), (x + 24, 11)])


@emblem("PRUSSIA", "Iron cross")
def _(e):
    def arms(k, ink):
        for p in e.around(4):
            p.path("M %f 0 C 14 -30 24 -60 %f %f L %f %f C -24 -60 -14 -30 %f 0 Z" % (12 * k, 44 * k, -90 * k, -44 * k, -90 * k, -12 * k), ink)
        e.dot(0, 0, 17 * k, ink)
    arms(1, 1)
    for p in e.around(4):
        p.stroke("M 11 -34 C 16 -52 22 -66 32 -80 L -32 -80 C -22 -66 -16 -52 -11 -34", 5, 0)


@emblem("PRUSSIA", "Guard star")
def _(e):
    for i, p in enumerate(e.around(8)):
        r = 96 if i % 2 == 0 else 84
        p.poly([(-24, -30), (0, -r), (24, -30)]); p.poly([(-26, -32), (-13, -r + 20), (0, -32)]); p.poly([(26, -32), (13, -r + 20), (0, -32)])
    e.dot(0, 0, 42); e.ring(0, 0, 36, 6, 0)
    e.poly([(-6, -26), (6, -26), (4, -4), (24, -8), (24, 6), (4, 4), (6, 26), (-6, 26), (-4, 4), (-24, 6), (-24, -8), (-4, -4)], 0)


@emblem("AUSTRIA_HUNGARY", "Double eagle")
def _(e):
    for p in e.both():
        p.path("M 0 -40 C 6 -58 14 -76 28 -80 C 42 -82 48 -72 46 -64 L 60 -58 L 42 -54 C 32 -46 26 -34 22 -22 L 0 -14 Z")
        p.path("M 16 -22 C 34 -36 56 -46 92 -44 L 78 -30 L 94 -22 L 78 -10 L 90 2 L 72 8 L 80 24 L 60 24 L 62 42 L 44 34 L 40 50 L 18 40 Z")
        p.path("M 14 46 C 24 56 38 62 52 62 L 42 72 L 50 82 L 34 80 L 26 66 Z")
    e.path("M -24 -26 L 24 -26 L 26 36 L 0 58 L -26 36 Z"); e.path("M 0 44 L 20 92 L 0 82 L -20 92 Z")
    e.path("M -14 -6 L 14 -6 L 14 16 C 14 28 6 34 0 38 C -6 34 -14 28 -14 16 Z", 0); e.rect(-14, 6, 14, 14)


@emblem("AUSTRIA_HUNGARY", "Edelweiss")
def _(e):
    for i, p in enumerate(e.around(8)):
        r = 94 if i % 2 == 0 else 76
        p.path("M 0 -14 C 22 -34 22 -58 0 %d C -22 -58 -22 -34 0 -14 Z" % -r); p.stroke("M 0 -34 L 0 %d" % (-r + 24), 4, 0)
    e.dot(0, 0, 34, 0)
    for p in e.around(6):
        p.dot(0, -18, 9)
    e.dot(0, 0, 9)


@emblem("RUSSIA", "Onion dome")
def _(e):
    e.path("M 0 -62 C 6 -40 58 -18 54 24 C 52 44 38 54 30 62 L -30 62 C -38 54 -52 44 -54 24 C -58 -18 -6 -40 0 -62 Z")
    e.rect(-38, 68, 38, 94); e.rect(-4, -98, 4, -58); e.rect(-14, -88, 14, -81); e.poly([(-12, -76), (12, -68), (12, -62), (-12, -70)])
    for p in e.both():
        p.stroke("M 2 -40 C 14 -16 30 6 22 58", 5, 0)
    e.rect(-8, 74, 8, 94, 0)


@emblem("RUSSIA", "Orthodox cross in rays")
def _(e):
    for p in e.around(16, 11.25):
        p.poly([(-5, -56), (0, -94), (5, -56)])
    e.dot(0, 0, 54); e.dot(0, 0, 46, 0)
    e.rect(-6, -42, 6, 42); e.rect(-15, -34, 15, -25); e.rect(-30, -16, 30, -5); e.poly([(-18, 12), (18, 24), (18, 33), (-18, 21)])


# ------------------------------------------------------------------ Middle East and Africa
@emblem("OTTOMANS", "Crescent and star")
def _(e):
    e.crescent(-14, 0, 78, 0, 0.8, 0.30); e.star(50, 0, 34, turn=180)


@emblem("OTTOMANS", "Crossed kilij under a star")
def _(e):
    for p in e.both():
        p.path("M -62 66 C -14 40 30 -8 52 -78 C 64 -76 74 -70 80 -60 C 60 0 10 58 -50 80 Z")
        p.line([(-74, 60), (-52, 90)], 9); p.line([(-60, 76), (-84, 92)], 13)
    e.star(0, -62, 24)


def _(e):
    e.dot(34, -48, 26); e.poly([(-34, -52), (54, 72), (-96, 72)]); e.poly([(-34, -52), (-20, 72), (-28, 72)], 0)
    e.poly([(46, 0), (98, 72), (6, 72)], 1); e.line([(46, 0), (4, 62)], 5, 0); e.rect(-96, 78, 98, 88)


def _(e):
    e.crescent(-8, 0, 86, 0, 0.82, 0.28)
    e.star(34, -36, 19); e.star(34, 36, 19); e.star(62, 0, 19)


def _(e):
    e.path("M 0 -84 C 24 -50 24 -10 0 36 C -24 -10 -24 -50 0 -84 Z")
    for p in e.both():
        p.path("M 22 -40 C 48 -58 60 -62 64 -64 C 70 -30 48 10 8 36 C 24 6 28 -20 22 -40 Z"); p.path("M 64 -22 C 80 -26 90 -26 98 -24 C 86 14 48 38 12 42 C 40 24 58 2 64 -22 Z")
    e.rect(-7, 44, 7, 92)
    for p in e.both():
        p.stroke("M 0 84 C 20 80 34 70 42 58", 7)


@emblem("SOKOTO", "Hausa knot")
def _(e):
    def loop(p, w, ink):
        p.stroke("M -26 -86 L 26 -86 L 26 -30 L -26 -30 Z", w, ink)
    for p in e.around(4):
        loop(p, 13, 1)
    e.at(turn=45).stroke("M -40 -40 L 40 -40 L 40 40 L -40 40 Z", 13)
    e.dot(0, 0, 12)


@emblem("SOKOTO", "Open book")
def _(e):
    for p in e.both():
        p.path("M 4 -38 C 24 -58 58 -60 92 -48 L 92 48 C 58 36 24 40 4 60 Z")
        for y in (-32, -14, 4, 22):
            p.stroke("M 18 %d C 36 %d 56 %d 78 %d" % (y + 6, y - 5, y - 6, y), 5, 0)
        p.path("M 4 68 C 24 48 58 46 92 58 L 92 68 C 58 58 24 60 4 80 Z")
    e.star(0, -72, 20, 8, 0.6)


@emblem("ASHANTI", "Golden Stool")
def _(e):
    e.path("M -90 -52 C -60 -20 60 -20 90 -52 L 84 -28 C 60 0 -60 0 -84 -28 Z"); e.rect(-70, 60, 70, 78)
    e.rect(-11, -14, 11, 62)
    for p in e.both():
        p.stroke("M 52 -12 C 22 10 22 40 52 60", 11); p.dot(84, -64, 9)
    e.dot(0, 24, 20); e.dot(0, 24, 8, 0)


@emblem("ASHANTI", "Adinkra of the chief")
def _(e):
    for r, w in ((82, 17), (49, 15)):
        e.ring(0, 0, r, w)
    e.dot(0, 0, 21)


@emblem("ASHANTI", "Heart of Sankofa")
def _(e):
    for p in e.both():
        p.stroke("M 0 74 C 60 34 88 -4 78 -40 C 70 -72 28 -78 16 -46 C 8 -22 30 -6 44 -18 C 54 -28 46 -42 36 -38", 14)
        p.stroke("M 0 74 C 10 90 24 92 34 82", 11)


@emblem("ETHIOPIA", "Lalibela cross")
def _(e):
    for p in e.around(4):
        p.path("M -10 -20 L -10 -44 C -34 -52 -34 -84 0 -94 C 34 -84 34 -52 10 -44 L 10 -20 Z"); p.dot(0, -68, 11, 0)
    for p in e.around(4, 45):
        p.path("M 0 -16 C 20 -34 18 -56 0 -70 C -18 -56 -20 -34 0 -16 Z"); p.dot(0, -46, 7, 0)
    e.dot(0, 0, 26); e.dot(0, 0, 9, 0)


@emblem("ETHIOPIA", "Shield and spears")
def _(e):
    for t in (38, -38):
        p = e.at(turn=t); p.rect(-4, -70, 4, 94); p.path("M 0 -100 C 12 -84 10 -70 4 -60 L -4 -60 C -10 -70 -12 -84 0 -100 Z")
    e.dot(0, 6, 58, 0); e.dot(0, 6, 52); e.ring(0, 6, 40, 5, 0); e.dot(0, 6, 15, 0); e.dot(0, 6, 8)
    for p in e.at(0, 6).around(8):
        p.dot(0, -27, 5, 0)


@emblem("ZANZIBAR", "Dhow")
def _(e):
    e.path("M -92 40 C -70 48 60 46 94 24 C 84 60 62 76 34 78 L -46 78 C -70 76 -86 62 -92 40 Z")
    e.path("M -26 -92 C 40 -70 78 -20 84 14 L -34 26 C -14 -14 -14 -56 -26 -92 Z"); e.line([(-40, -96), (-14, 40)], 6)
    e.path("M -44 -40 C -46 -10 -56 12 -78 30 L -48 28 Z"); e.stroke("M -96 90 C -60 80 -40 98 0 90 C 40 82 60 98 96 90", 6)


@emblem("ZANZIBAR", "Ivory and stars")
def _(e):
    for p in e.both():
        p.path("M 8 90 C 70 80 92 10 58 -84 C 66 0 44 50 8 66 Z")
        p.rect(4, 62, 14, 94)
    e.star(0, 2, 34); e.star(0, -56, 17); e.rect(-6, 62, 6, 94)


@emblem("LUNDA", "Sona sand drawing")
def _(e):
    e.stroke("M 0 -86 C 40 -86 40 -40 0 0 C -40 40 -40 86 0 86 C 40 86 40 40 0 0 C -40 -40 -40 -86 0 -86 Z", 9)
    e.stroke("M -86 0 C -86 40 -40 40 0 0 C 40 -40 86 -40 86 0 C 86 40 40 40 0 0 C -40 -40 -86 -40 -86 0 Z", 9)
    for x, y in ((0, -56), (0, 56), (-56, 0), (56, 0), (-56, -56), (56, 56), (-56, 56), (56, -56)):
        e.dot(x, y, 8)


@emblem("LUNDA", "Royal axe and bracelet")
def _(e):
    e.ring(-14, 24, 54, 14)
    for p in e.at(-14, 24).around(12):
        p.dot(0, -54, 4, 0)
    p = e.at(6, 0, 28)
    p.rect(-12, -100, 12, 100, 0); p.path("M 0 -84 C 40 -100 74 -92 98 -64 C 78 -40 44 -28 0 -30 Z", 0)
    p.rect(-6, -96, 6, 98); p.path("M 6 -74 C 40 -88 66 -82 90 -62 C 70 -42 40 -36 6 -42 Z"); p.dot(48, -62, 7, 0)


@emblem("ZULU", "War shield")
def _(e):
    e.rect(-4, -98, 4, 98); e.path("M 0 -100 C 10 -90 9 -80 4 -72 L -4 -72 C -9 -80 -10 -90 0 -100 Z")
    e.oval(0, 6, 44, 74, ink=0); e.oval(0, 6, 40, 70)
    for y in (-40, -22, -4, 14, 32, 50):
        for x in (-16, 16):
            e.rect(x - 7, y - 3, x + 7, y + 3, 0)
    e.rect(-3, -56, 3, 68, 0)


@emblem("ZULU", "Shield and iklwa")
def _(e):
    for t in (40, -40):
        p = e.at(turn=t); p.rect(-5, -30, 5, 94); p.path("M 0 -100 C 20 -74 16 -50 6 -28 L -6 -28 C -16 -50 -20 -74 0 -100 Z"); p.line([(0, -84), (0, -40)], 3, 0)
    e.oval(0, 8, 36, 56, ink=0); e.oval(0, 8, 31, 51)
    e.dot(-10, -10, 9, 0); e.oval(12, 14, 8, 13, 20, 0); e.dot(-9, 34, 7, 0)


def _(e):
    e.path("M -26 -20 C -30 10 -20 60 -14 80 C -6 92 6 92 14 80 C 20 60 30 10 26 -20 C 14 -30 -14 -30 -26 -20 Z")
    for p in e.both():
        p.path("M 20 -14 C 60 -14 74 -48 58 -94 C 88 -60 88 0 26 6 Z"); p.path("M 26 8 C 46 4 66 10 74 20 C 58 30 38 28 26 18 Z"); p.dot(12, 14, 5, 0); p.oval(6, 76, 3, 5, 0, 0)


def _(e):
    e.path("M -9 96 L -7 20 L 7 20 L 9 96 Z")
    for t in (-78, -52, -26, 0, 26, 52, 78):
        p = e.at(0, 26, t); p.rect(-3, -50, 3, 0); p.path("M 0 -120 C 17 -98 15 -66 0 -44 C -15 -66 -17 -98 0 -120 Z"); p.line([(0, -106), (0, -52)], 3, 0)


@emblem("PERSIA", "Sun and sword")
def _(e):
    for p in e.at(0, -10).around(16):
        p.poly([(-7, -44), (0, -84), (7, -44)])
    e.dot(0, -10, 40); e.rect(-100, 26, 100, 100, 0)
    e.path("M -92 44 C -40 70 30 70 78 34 L 88 46 C 40 88 -40 86 -96 56 Z"); e.line([(-70, 34), (-86, 78)], 9)


@emblem("PERSIA", "Boteh")
def _(e):
    e.path("M 40 -92 C 4 -88 0 -56 24 -44 C 62 -24 72 10 60 44 C 46 84 -6 98 -40 70 C -76 40 -64 -14 -30 -46 C -6 -68 -6 -88 40 -92 Z")
    e.path("M 4 -42 C 40 -14 52 14 42 38 C 30 66 -4 74 -26 54 C -50 32 -42 -6 4 -42 Z", 0)
    e.path("M 4 -18 C 24 2 30 18 24 34 C 16 50 -4 54 -16 42 C -30 28 -22 4 4 -18 Z"); e.dot(3, 26, 9, 0)


@emblem("PERSIA", "Aigrette")
def _(e):
    for t, h in ((-32, 78), (-16, 96), (0, 104), (16, 96), (32, 78)):
        p = e.at(0, 34, t); p.path("M 0 0 C 12 -30 14 -70 0 %d C -14 -70 -12 -30 0 0 Z" % -h); p.line([(0, -h + 20), (0, -20)], 3, 0)
    e.dot(0, 48, 30, 0); e.dot(0, 48, 25); e.dot(0, 48, 12, 0); e.path("M -20 72 L 20 72 L 8 94 L -8 94 Z")


# ------------------------------------------------------------------ India and the steppe
@emblem("DURRANI", "Pearl of pearls")
def _(e):
    for p in e.around(8):
        p.path("M 0 -96 C 14 -74 14 -60 0 -44 C -14 -60 -14 -74 0 -96 Z"); p.at(turn=22.5).dot(0, -66, 8)
    e.dot(0, 0, 40); e.arc(-3, -3, 25, 180, 268, 7, 0)


@emblem("DURRANI", "Wheat crown and star")
def _(e):
    for p in e.both():
        p.stroke("M 4 84 C 52 74 80 36 74 -30", 6)
        for x, y, t in ((36, 72, 60), (58, 50, 40), (71, 24, 20), (76, -6, 5), (74, -36, -8)):
            p.oval(x + 8, y - 6, 9, 19, t + 25); p.oval(x - 13, y - 8, 9, 18, t - 40)
    e.star(0, -22, 40, 8, 0.45)


@emblem("MUGHAL", "Marble dome")
def _(e):
    e.path("M 0 -76 C 6 -60 58 -44 54 0 C 52 12 46 20 42 24 L -42 24 C -46 20 -52 12 -54 0 C -58 -44 -6 -60 0 -76 Z"); e.rect(-3, -98, 3, -68); e.dot(0, -84, 6)
    e.rect(-58, 30, 58, 90); e.path("M -22 90 L -22 58 C -22 44 -6 42 0 34 C 6 42 22 44 22 58 L 22 90 Z", 0)
    for p in e.both():
        p.rect(74, -30, 88, 90); p.path("M 81 -62 C 84 -52 94 -48 92 -36 L 70 -36 C 68 -48 78 -52 81 -62 Z"); p.rect(68, 16, 94, 23)


@emblem("MUGHAL", "Turban jewel")
def _(e):
    e.path("M 6 -96 C 40 -80 46 -40 22 -8 C 60 4 62 56 24 76 L 0 94 L -24 76 C -62 56 -60 4 -20 -8 C 8 -26 20 -56 6 -96 Z")
    e.path("M 0 6 C 18 12 26 28 20 44 C 14 56 6 62 0 68 C -6 62 -14 56 -20 44 C -26 28 -18 12 0 6 Z", 0); e.path("M 0 22 C 10 26 12 36 0 52 C -12 36 -10 26 0 22 Z")
    for p in e.both():
        p.dot(60, 6, 7); p.dot(66, 34, 7); p.dot(56, 60, 7)


@emblem("MARATHAS", "Swallowtail banner")
def _(e):
    e.rect(-66, -84, -56, 96); e.dot(-61, -88, 10); e.path("M -54 -78 C -10 -92 30 -66 92 -78 L 40 -30 L 92 24 C 30 34 -10 8 -54 22 Z")


@emblem("MARATHAS", "Cobras of the Shindes")
def _(e):
    e.dot(0, -44, 20)
    for p in e.around(12):
        pass
    for p in e.at(0, -44).around(12):
        p.poly([(-4, -25), (0, -42), (4, -25)])
    for p in e.both():
        p.stroke("M 8 92 C 60 88 64 58 34 48 C 10 38 20 14 48 10", 13)
        p.path("M 34 12 C 30 -20 44 -50 64 -54 C 84 -52 92 -20 76 8 C 66 22 44 24 34 12 Z"); p.dot(58, -30, 4, 0); p.dot(70, -30, 4, 0)


@emblem("BENGAL", "Water lily")
def _(e):
    e.path("M 0 -70 C 22 -40 22 -6 0 26 C -22 -6 -22 -40 0 -70 Z")
    for p in e.both():
        p.path("M 20 -36 C 34 -54 44 -58 50 -60 C 60 -28 40 10 6 28 C 20 6 26 -16 20 -36 Z"); p.path("M 56 -34 C 72 -40 80 -40 88 -38 C 82 4 48 26 14 32 C 40 14 54 -10 56 -34 Z")
    for y, w in ((46, 86), (64, 66), (82, 44)):
        e.stroke("M %d %d C %d %d %d %d 0 %d C %d %d %d %d %d %d" % (-w, y, -w * .7, y - 10, -w * .3, y - 10, y, w * .3, y + 10, w * .7, y + 10, w, y), 8)


@emblem("BENGAL", "Tiger")
def _(e):
    e.path("M 0 -62 C 24 -66 40 -60 50 -52 C 60 -74 84 -72 84 -52 C 84 -38 74 -30 68 -28 C 80 10 64 50 32 72 C 18 82 -18 82 -32 72 C -64 50 -80 10 -68 -28 C -74 -30 -84 -38 -84 -52 C -84 -72 -60 -74 -50 -52 C -40 -60 -24 -66 0 -62 Z")
    for p in e.both():
        p.path("M 18 -8 C 30 -20 44 -18 50 -8 C 42 2 28 4 18 -8 Z", 0); p.path("M 72 6 L 42 16 L 70 22 Z", 0); p.path("M 64 34 L 38 34 L 54 50 Z", 0); p.path("M 8 -62 L 6 -34 L 22 -60 Z", 0); p.path("M 34 -58 L 20 -34 L 44 -50 Z", 0)
        p.stroke("M 0 44 C 6 58 20 58 26 48", 5, 0)
    e.path("M -13 22 L 13 22 C 12 34 4 38 0 44 C -4 38 -12 34 -13 22 Z", 0)


@emblem("KAZAKHS", "Shanyrak")
def _(e):
    e.ring(0, 0, 82, 14)
    for t in (0, 90):
        p = e.at(turn=t)
        for d in (-22, 0, 22):
            p.stroke("M %d -80 C %f -30 %f 30 %d 80" % (d, d * .55, d * .55, d), 7)


@emblem("KAZAKHS", "Steppe eagle and sun")
def _(e):
    e.dot(0, -36, 34)
    for p in e.at(0, -36).around(16):
        p.poly([(-5, -39), (0, -58), (5, -39)])
    for p in e.both():
        p.path("M 0 30 C 24 10 60 8 98 -30 C 98 6 84 34 60 48 C 40 60 20 58 0 74 Z"); p.stroke("M 26 44 C 50 38 72 24 88 0", 4, 0)
    e.path("M -12 26 C -10 10 10 10 12 26 L 10 78 L 22 94 L -22 94 L -10 78 Z")


@emblem("KAZAKHS", "Ram's horn ornament")
def _(e):
    for q in (e, e.at(turn=180)):
        for p in q.both():
            p.stroke("M 0 -8 C 6 -50 26 -80 56 -76 C 82 -70 80 -34 56 -34 C 40 -36 40 -54 52 -56", 14)
    e.poly([(0, -30), (26, 0), (0, 30), (-26, 0)]); e.line([(-84, 0), (-44, 0)], 13); e.line([(84, 0), (44, 0)], 13)


# ------------------------------------------------------------------ East Asia and the Pacific
@emblem("QING", "Temple of Heaven")
def _(e):
    e.dot(0, -88, 8); e.path("M 0 -84 C 6 -62 30 -48 54 -44 L 54 -36 L -54 -36 L -54 -44 C -30 -48 -6 -62 0 -84 Z"); e.rect(-34, -36, 34, -24)
    e.path("M -34 -24 L 34 -24 C 44 -12 62 -4 74 -2 L 74 6 L -74 6 L -74 -2 C -62 -4 -44 -12 -34 -24 Z"); e.rect(-48, 6, 48, 18)
    e.path("M -48 18 L 48 18 C 58 30 76 38 90 40 L 90 48 L -90 48 L -90 40 C -76 38 -58 30 -48 18 Z")
    for x in (-54, -30, -8, 16, 40):
        e.rect(x, 48, x + 14, 76)
    e.rect(-78, 76, 78, 84); e.rect(-94, 86, 94, 94)


@emblem("QING", "Flaming pearl")
def _(e):
    e.dot(0, 26, 38); e.arc(0, 26, 24, 190, 280, 6, 0)
    e.path("M -50 60 C -92 28 -70 -20 -44 -34 C -46 -20 -40 -12 -32 -10 C -40 -46 -10 -62 -6 -96 C 26 -74 34 -44 22 -16 C 34 -20 40 -34 38 -46 C 70 -24 92 28 50 60 C 66 20 44 -12 0 -20 C -44 -12 -66 20 -50 60 Z")
    e.stroke("M -80 88 C -50 70 -30 100 0 86 C 30 72 50 100 80 86", 9)


def _(e):
    e.dot(0, 0, 50)
    pts = curve("M -47 -16 C -30 -52 6 -38 0 0 C -6 38 30 52 47 16")
    e.line(pts, 8, 0)
    for a, bars in ((-45, (1, 1, 1)), (45, (0, 1, 0)), (135, (0, 0, 0)), (225, (1, 0, 1))):
        p = e.at(turn=a + 90)
        for i, whole in enumerate(bars):
            y = -70 - i * 11
            p.rect(-24, y - 4, 24, y + 4)
            if not whole:
                p.rect(-4, y - 6, 4, y + 6, 0)


def _(e):
    for p in e.around(5):
        p.dot(0, -52, 39)
    for p in e.around(5):
        p.line([(0, -18), (0, -52)], 4, 0); p.dot(0, -56, 6, 0); p.line([(8, -20), (16, -42)], 3, 0); p.line([(-8, -20), (-16, -42)], 3, 0)
    e.dot(0, 0, 17, 0); e.dot(0, 0, 10)


@emblem("JAPAN", "Chrysanthemum")
def _(e):
    for p in e.around(16):
        p.path("M 0 -20 L 15 -78 C 15 -96 -15 -96 -15 -78 Z")
    for p in e.around(16, 11.25):
        p.line([(0, -22), (0, -98)], 5, 0)
    e.dot(0, 0, 23, 0); e.dot(0, 0, 17)


@emblem("JAPAN", "Torii before the sun")
def _(e):
    e.dot(0, -18, 62)
    for w, ink in ((7, 0), (0, 1)):
        e.path("M %d -44 C -50 -30 50 -30 %d -44 L %d %d C 50 -8 -50 -8 %d %d Z" % (-96 - w, 96 + w, 88 + w, -20 + w, -88 - w, -20 + w), ink); e.rect(-72 - w, 8 - w, 72 + w, 20 + w, ink)
        for p in e.both():
            p.poly([(42 - w, -14), (56 + w, -14), (64 + w, 94), (48 - w, 94)], ink)
    e.rect(-6, -14, 6, 12)


def _(e):
    e.path("M -70 -14 C -60 -50 -10 -56 24 -44 C 34 -66 66 -70 80 -48 C 92 -26 86 0 88 24 C 90 44 98 50 100 44 C 104 62 82 70 74 46 C 70 30 70 16 62 8 C 58 20 52 26 46 30 L 46 84 L 20 84 L 18 44 L -26 44 L -28 84 L -54 84 L -56 34 C -66 24 -74 6 -70 -14 Z")
    e.path("M 34 -34 C 14 -34 12 0 32 12 C 42 4 48 -16 34 -34 Z", 0); e.path("M 33 -26 C 20 -24 20 -2 32 4 C 38 -4 41 -16 33 -26 Z"); e.dot(66, -30, 4, 0); e.stroke("M -70 -12 C -82 4 -80 20 -84 34", 6)
    e.path("M 56 12 C 60 24 76 28 86 12", 1)


def _(e):
    e.ring(0, 6, 48, 12)
    for p in e.at(0, 6).around(12):
        p.poly([(-10, -52), (14, -72), (8, -50)])
    e.rect(-5, -60, 5, 96); e.path("M 0 -100 L 11 -72 L 5 -56 L -5 -56 L -11 -72 Z")
    for p in e.both():
        p.stroke("M 0 -48 C 24 -48 28 -62 26 -82", 8)
        p.poly([(16, -78), (27, -98), (36, -78)])


@emblem("VIETNAM", "Lotus")
def _(e):
    e.path("M 0 -86 C 28 -52 28 -12 0 30 C -28 -12 -28 -52 0 -86 Z")
    for p in e.both():
        p.path("M 26 -54 C 42 -66 52 -68 60 -68 C 72 -30 48 14 8 34 C 28 6 32 -26 26 -54 Z"); p.path("M 66 -36 C 82 -40 90 -38 98 -34 C 92 10 54 38 14 40 C 46 20 64 -8 66 -36 Z"); p.path("M 4 48 C 30 52 58 46 78 34 C 68 64 34 74 4 66 Z")
    e.stroke("M 0 60 C 2 74 -4 84 -10 94", 9)


@emblem("VIETNAM", "Bronze drum star")
def _(e):
    e.ring(0, 0, 88, 10); e.ring(0, 0, 70, 6)
    e.star(0, 0, 58, 14, 0.4); e.dot(0, 0, 25)
    for p in e.around(28):
        p.dot(0, -79, 3.4)


@emblem("JAVA", "Kris")
def _(e):
    p = e.at(turn=35)
    p.path("M -3 -100 C 22 -86 -4 -70 14 -54 C 28 -40 0 -28 16 -10 C 28 6 4 12 18 34 L 42 40 L -18 44 C -10 20 -22 16 -14 -4 C -8 -22 -24 -30 -12 -48 C -4 -62 -20 -76 -3 -100 Z"); p.path("M -4 44 L 12 42 C 14 62 6 72 24 90 C 10 100 -8 92 -8 74 C -6 64 -2 58 -4 44 Z"); p.stroke("M -2 -84 C 8 -64 -6 -54 2 -40 C 8 -24 -6 -14 2 4 L 2 30", 3, 0)
    for x, y in ((62, -56), (-62, 34)):
        e.star(x, y, 17, 4, 0.35)


@emblem("JAVA", "Gunungan of the shadow play")
def _(e):
    e.path("M 0 -100 C 14 -60 62 -22 66 26 C 66 44 54 52 40 56 L 46 78 L -46 78 L -40 56 C -54 52 -66 44 -66 26 C -62 -22 -14 -60 0 -100 Z"); e.rect(-4, 78, 4, 98)
    e.rect(-4, -56, 4, 20, 0)
    for y, w in ((-34, 14), (-14, 26), (6, 36)):
        for p in e.both():
            p.stroke("M 0 %d C %d %d %d %d %d %d" % (y + 8, w * .4, y + 6, w * .8, y, w, y - 12), 6, 0)
    e.path("M -18 70 L -18 42 L 0 26 L 18 42 L 18 70 Z", 0); e.rect(-6, 48, 6, 70)


@emblem("MAORI", "Koru")
def _(e):
    pts = [((8 + 74 * t) * math.cos(4.6 * math.pi * (1 - t) - 2.2), (8 + 74 * t) * math.sin(4.6 * math.pi * (1 - t) - 2.2)) for t in (i / 160 for i in range(161))]
    for (x, y), t in zip(pts, (i / 160 for i in range(161))):
        e.dot(x - 4, y, 7 + 9 * t)
    e.dot(pts[0][0] - 4, pts[0][1], 15)


@emblem("MAORI", "Fish hook")
def _(e):
    e.stroke("M 26 -76 C 34 -40 40 -4 34 26 C 26 64 -34 70 -50 30 C -58 4 -44 -14 -30 -20", 21); e.poly([(-46, -8), (-16, -44), (-10, -6)]); e.dot(24, -80, 17); e.dot(24, -80, 7, 0)
    e.stroke("M 28 -46 C 32 -10 30 20 18 34 C 2 50 -26 44 -34 22", 4, 0)


@emblem("TLINGIT", "Raven")
def _(e):
    e.path("M -84 60 C -92 0 -60 -66 4 -66 C 34 -66 48 -52 56 -36 C 76 -34 96 -20 98 6 C 84 -4 72 0 60 6 C 50 14 40 22 20 24 C 0 30 -8 46 -10 70 Z")
    e.path("M -14 -34 C 4 -46 30 -42 36 -26 C 30 -8 2 -6 -14 -14 C -20 -20 -20 -28 -14 -34 Z", 0); e.oval(12, -25, 13, 9); e.dot(12, -25, 4, 0)
    e.stroke("M 40 -8 C 60 -14 76 -12 92 -2", 4, 0); e.path("M -66 44 C -66 10 -50 -18 -30 -24 C -36 0 -34 22 -28 48 Z", 0); e.path("M -56 40 C -54 18 -48 4 -42 -4 C -42 14 -40 26 -36 42 Z"); e.rect(-88, 76, -2, 86)


@emblem("TLINGIT", "Copper shield")
def _(e):
    e.path("M -58 -84 C -20 -96 20 -96 58 -84 C 50 -50 34 -26 30 -4 L 40 88 C 14 94 -14 94 -40 88 L -30 -4 C -34 -26 -50 -50 -58 -84 Z"); e.rect(-34, -6, 34, 3, 0); e.rect(-4.5, 3, 4.5, 94, 0)
    for p in e.both():
        p.path("M 8 -54 C 14 -68 34 -68 38 -56 C 34 -42 14 -42 8 -54 Z", 0); p.dot(23, -55, 5)
    e.path("M -20 -26 C -8 -18 8 -18 20 -26 C 14 -12 -14 -12 -20 -26 Z", 0)


# ------------------------------------------------------------------ The Americas
@emblem("LAKOTA", "Morning star")
def _(e):
    for p in e.around(8):
        p.poly([(0, 0), (24, -58), (0, -98), (-24, -58)])
    for p in e.around(8):
        p.line([(0, -14), (24, -58)], 4, 0); p.line([(0, -14), (-24, -58)], 4, 0); p.line([(-15, -36), (0, -62)], 3.5, 0); p.line([(15, -36), (0, -62)], 3.5, 0)
    e.star(0, 0, 14, 8, .6)


@emblem("LAKOTA", "Eagle feathers")
def _(e):
    e.dot(0, -56, 26); e.dot(0, -56, 17, 0); e.dot(0, -56, 9)
    for t in (28, 0, -28):
        p = e.at(0, -40, t); p.path("M 0 12 C 20 40 20 92 0 130 C -20 92 -20 40 0 12 Z"); p.line([(0, 14), (0, 118)], 4, 0); p.poly([(18, 74), (4, 84), (18, 90)], 0); p.poly([(-18, 90), (-4, 100), (-15, 106)], 0)


@emblem("LAKOTA", "Tipi")
def _(e):
    e.path("M 0 -56 L 74 88 L -74 88 Z"); e.line([(-3, -52), (22, -96)], 6); e.line([(3, -52), (-22, -96)], 6); e.line([(0, -50), (0, -98)], 6)
    e.path("M 0 28 L 22 88 L -22 88 Z", 0); e.line([(-34, 26), (-12, 26)], 6, 0); e.line([(34, 26), (12, 26)], 6, 0); e.line([(0, -40), (0, 8)], 5, 0)


@emblem("COMANCHE", "Lance and moon")
def _(e):
    e.crescent(-10, 0, 74, 0, 0.8, 0.34)
    p = e.at(8, 0, 22); p.rect(-4, -70, 4, 100); p.path("M 0 -104 L 12 -76 L 0 -62 L -12 -76 Z")
    for y in (-40, -14, 12):
        p.path("M 4 %d C 24 %d 34 %d 40 %d C 24 %d 14 %d 4 %d Z" % (y, y - 2, y + 10, y + 30, y + 26, y + 18, y + 10))


@emblem("COMANCHE", "Buffalo skull")
def _(e):
    e.path("M -30 -36 C -10 -46 10 -46 30 -36 C 34 -10 24 10 20 34 L 14 78 C 6 90 -6 90 -14 78 L -20 34 C -24 10 -34 -10 -30 -36 Z")
    for p in e.both():
        p.path("M 26 -40 C 60 -34 76 -52 72 -86 C 100 -50 84 0 30 -14 Z"); p.path("M 10 -8 C 22 -14 28 -6 22 6 C 14 8 10 2 10 -8 Z", 0); p.oval(6, 62, 3.5, 11, 6, 0)
    e.line([(0, -34), (0, 34)], 3, 0)


@emblem("UNITED_STATES", "Thirteen stars")
def _(e):
    for i in range(13):
        a = math.radians(-90 + i * 360 / 13); e.star(78 * math.cos(a), 78 * math.sin(a), 17)
    e.star(0, 0, 46)


@emblem("UNITED_STATES", "Stars and stripes shield")
def _(e):
    e.path("M -72 -86 C -40 -74 -20 -80 0 -94 C 20 -80 40 -74 72 -86 C 88 -40 82 44 0 96 C -82 44 -88 -40 -72 -86 Z"); e.rect(-90, -26, 90, -19, 0)
    for x in (-48, -24, 0, 24, 48):
        e.rect(x - 6, -19, x + 6, 100, 0)
    for x in (-44, 0, 44):
        e.star(x, -48, 15, ink=0)


@emblem("UNITED_STATES", "Liberty Bell")
def _(e):
    e.rect(-60, -92, 60, -72); e.rect(-14, -72, 14, -56); e.path("M -36 -56 L 36 -56 C 40 -10 48 24 78 58 L 78 70 L -78 70 L -78 58 C -48 24 -40 -10 -36 -56 Z"); e.dot(0, 80, 14); e.rect(-90, 40, 90, 46, 0); e.stroke("M 8 70 L 16 44 L 6 20 L 12 -4", 4, 0); e.rect(-60, -38, 60, -32, 0)


@emblem("MEXICO", "Liberty cap in rays")
def _(e):
    for i, p in enumerate(e.around(24)):
        r = 98 if i % 2 == 0 else 82
        p.poly([(-5.5, -48), (0, -r), (5.5, -48)])
    e.dot(0, 0, 47, 0); e.path("M -34 26 C -38 -8 -14 -38 14 -36 C 32 -34 40 -18 30 -10 C 24 -6 18 -10 18 -16 C 26 -2 34 12 34 26 Z"); e.rect(-38, 30, 38, 40)


@emblem("MEXICO", "Prickly pear")
def _(e):
    e.oval(0, 34, 27, 40); e.oval(-40, -4, 21, 33, -24); e.oval(38, 0, 20, 31, 26); e.oval(2, -36, 21, 32, 4)
    for x, y in ((-52, -44), (-34, -46), (54, -38), (-8, -76), (10, -78), (36, -40)):
        e.dot(x, y, 9)
    for x, y in ((-8, 20), (8, 34), (-8, 48), (-44, -12), (-36, 4), (40, -10), (34, 6), (0, -48), (6, -30), (-6, -28)):
        e.dot(x, y, 3.6, 0)
    e.path("M -84 82 C -40 68 40 68 84 82 L 84 94 L -84 94 Z")


@emblem("GRAN_COLOMBIA", "Andean condor")
def _(e):
    for p in e.both():
        p.path("M 0 -26 C 26 -44 56 -52 96 -84 L 90 -58 L 100 -54 L 86 -38 L 94 -30 L 78 -20 L 84 -10 L 66 -4 L 68 8 L 50 8 C 34 16 18 22 0 20 Z"); p.path("M 0 40 L 22 84 L 8 78 L 0 94 Z")
    e.oval(0, 8, 17, 42); e.dot(0, -46, 13); e.path("M 6 -56 L 24 -44 L 8 -40 Z"); e.rect(-20, -34, 20, -28, 0)


@emblem("GRAN_COLOMBIA", "Sword and three stars")
def _(e):
    e.path("M -6 34 L -6 -72 L 0 -96 L 6 -72 L 6 34 Z"); e.path("M -34 34 C -10 26 10 26 34 34 L 34 45 C 10 38 -10 38 -34 45 Z"); e.rect(-5, 42, 5, 80); e.dot(0, 86, 9)
    for x, y in ((-56, -16), (56, -16)):
        e.star(x, y, 25)
    for p in e.both():
        p.stroke("M 14 92 C 54 88 82 58 84 22", 6)
        for x, y, t in ((40, 84, 60), (62, 66, 45), (78, 40, 22)):
            p.oval(x + 7, y - 6, 7, 15, t + 34); p.oval(x - 9, y - 10, 7, 15, t - 34)


@emblem("PERU", "Sun of the Inca")
def _(e):
    for i, p in enumerate(e.around(16)):
        if i % 2 == 0:
            p.poly([(-13, -44), (0, -98), (13, -44)])
        else:
            p.stroke("M 0 -48 C 9 -58 -9 -68 0 -84", 7)
    e.dot(0, 0, 45); e.dot(-15, -9, 5.5, 0); e.dot(15, -9, 5.5, 0); e.line([(0, -8), (0, 10)], 4, 0); e.stroke("M -16 20 C -6 27 6 27 16 20", 5, 0)


@emblem("PERU", "Vicuña")
def _(e):
    e.path("M 36 -96 L 44 -78 C 58 -76 66 -68 64 -60 C 56 -56 48 -56 42 -56 C 42 -36 44 -16 38 6 C 36 24 34 30 32 34 L 34 92 L 22 92 L 16 44 C -4 50 -20 48 -34 44 L -36 92 L -48 92 L -52 40 C -62 28 -64 10 -56 -4 C -40 -20 -4 -16 10 -14 C 18 -34 18 -60 22 -78 L 24 -96 L 30 -82 Z"); e.dot(43, -68, 3.5, 0); e.stroke("M -56 0 C -66 0 -70 10 -68 22", 8)


@emblem("BRAZIL", "Armillary sphere")
def _(e):
    e.ring(0, 0, 80, 9)
    for f in (0.33,):
        e.stroke("M 0 -80 C 40 -50 40 50 0 80 C -40 50 -40 -50 0 -80 Z", 7)
    p = e.at(turn=-24); p.path("M -84 -11 L 84 -11 L 84 11 L -84 11 Z", 0); p.path("M -86 -8 L 86 -8 L 86 8 L -86 8 Z")
    for y in (-42, 42):
        w = math.sqrt(80 ** 2 - y ** 2); e.line([(-w, y), (w, y)], 5)
    e.rect(-4, -98, 4, 98)


@emblem("BRAZIL", "Southern Cross")
def _(e):
    e.ring(0, 0, 90, 8); e.star(0, -54, 22); e.star(0, 58, 26); e.star(-50, -8, 21); e.star(44, -18, 18); e.star(22, 18, 11)


@emblem("BRAZIL", "Coffee branch")
def _(e):
    e.stroke("M -66 84 C -30 40 10 -10 40 -84", 8)
    for x, y, t in ((-26, 34, -78), (8, -16, -74), (30, -60, -70)):
        p = e.at(x, y, t); p.path("M 0 0 C 20 -20 20 -48 0 -70 C -20 -48 -20 -20 0 0 Z"); p.line([(0, -8), (0, -54)], 4, 0)
    for x, y, t in ((-18, 26, 58), (16, -30, 52)):
        p = e.at(x, y, t); p.path("M 0 0 C 20 -20 20 -48 0 -70 C -20 -48 -20 -20 0 0 Z"); p.line([(0, -8), (0, -54)], 4, 0)
    for x, y in ((-44, 40), (-6, 46), (24, 8), (0, 70)):
        e.dot(x + 8, y + 6, 14); e.stroke("M %d %d C %d %d %d %d %d %d" % (x + 4, y - 4, x + 12, y + 2, x + 4, y + 10, x + 12, y + 17), 3, 0)


@emblem("MAPUCHE", "Kultrun drum")
def _(e):
    e.ring(0, 0, 84, 12); e.rect(-84, -4.5, 84, 4.5); e.rect(-4.5, -84, 4.5, 84)
    for p in e.around(4):
        for d in (-9, 9):
            p.stroke("M 0 -52 C %d -62 %d -72 %d -78" % (d, d, d * 2), 6)
    e.star(-38, -38, 19, 8, .45); e.dot(38, -38, 15); e.star(38, 38, 19, 8, .45); e.crescent(-38, 38, 18, 0, .78, .4)


@emblem("MAPUCHE", "Star of Arauco")
def _(e):
    for p in e.around(8):
        p.poly([(0, 0), (22, -53), (0, -96)]); p.poly([(0, -22), (-18, -46), (0, -86)], 0); p.line([(0, 0), (-22, -53)], 6); p.line([(-22, -53), (0, -96)], 6)


def draw(civ, index, size=512, margin=0.02):
    """The symbol as an L image, white shape on black."""
    pen = Pen()
    k = 1 - 2 * margin
    DESIGNS[civ][index][1](pen.at(scale=k))
    return pen.image.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    all_ = [(c, i) for c, d in DESIGNS.items() for i in range(len(d))]
    n, cols = 150, 12
    sheet = Image.new("RGB", (cols * n, (len(all_) + cols - 1) // cols * (n + 16)), (40, 60, 90))
    d = ImageDraw.Draw(sheet)
    for k, (c, i) in enumerate(all_):
        m = draw(c, i, n - 20)
        x, y = k % cols * n, k // cols * (n + 16)
        sheet.paste((245, 240, 225), (x + 10, y + 16), m)
        small = draw(c, i, 22)
        sheet.paste((245, 240, 225), (x + n - 24, y + 1), small)
        d.text((x + 4, y + 2), "%s %d" % (c[:14], i + 1), fill=(200, 210, 220))
    sheet.save(sys.argv[1])
    print(len(all_), "symbols for", len(DESIGNS), "civilizations")
