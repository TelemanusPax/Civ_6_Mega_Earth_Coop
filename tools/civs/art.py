"""Which picture, symbol and colors each civilization has, and what the files are called.

The choices are in picks.json: {"BRITAIN": {"portraits": [1, 12], "emblem": 0, "scheme": 0}, ...}, made in the showcase;
"portraits" are the numbers in pictures.py, up to four. The first is the main one: it is the round icon and the loading
screen, and the person on it is the leader. On the diplomacy screen all of them take turns.
What is not in it takes the first option. The pictures are made by tools/build_civ_art.py.
"""
import json
import os

from PIL import Image

from . import colors, pictures, roster, treat

HERE = os.path.dirname(os.path.abspath(__file__))
PICKS = os.path.join(HERE, "picks.json")
SYMBOL_SIZES = (22, 30, 32, 36, 44, 45, 48, 50, 64, 80, 128, 200, 256)
LEADER_SIZES = (32, 45, 48, 50, 55, 64, 80, 256)
PER_ROW = 8                 # icons in a row and in a column of each icon file
SYMBOLS = "ICON_ATLAS_MEGAEARTH_CIVS"
LEADERS = "ICON_ATLAS_MEGAEARTH_LEADERS"


def picks():
    chosen = {}
    if os.path.exists(PICKS):
        with open(PICKS, encoding="utf-8") as f:
            chosen = json.load(f)
    return {c.key: {"portraits": [pictures.P[c.key][0][0]], "emblem": 0, "scheme": 0, **chosen.get(c.key, {})} for c in roster.CIVS}


def portrait_name(c):
    return "MegaEarthPortrait_%s.dds" % c.leader_key


def background_name(c):
    return "MegaEarthWall_%s.dds" % c.leader_key


def painting_name(c, n):
    return "MegaEarthPainting_%s_%d.dds" % (c.leader_key, n)


def frame_name(shape):
    return "MegaEarthFrame_%s.dds" % shape


def shape(c, n):
    """The frame of a painting on the diplomacy screen."""
    if (c.key, n) in pictures.TALL:
        return "tall"
    with Image.open(os.path.join(HERE, "..", "..", "build", "art", "src", "%s_%d.img" % (c.key, n))) as im:
        return treat.shape(im.size)


def paintings_lua():
    """What UI/LeaderPainting.lua needs to know: the sizes of the two frames, and the paintings of each leader."""
    out = ["-- Written by tools/build_civs.py. The sizes are pixels of the pictures; only their proportions matter.", "MegaEarthPaintings = {", "\tFrames = {"]
    out += ['\t\t%s = { Texture = "%s", %s },' % (s, frame_name(s), ", ".join("%s = %d" % kv for kv in treat.hanging(s)[1].items())) for s in treat.SHAPES]
    out += ["\t},", "\tLeaders = {"]
    for c in roster.CIVS:
        rows = ['{ Texture = "%s", Frame = "%s" }' % (painting_name(c, n), shape(c, n)) for n in picks()[c.key]["portraits"]]
        out.append("\t\tLEADER_ME_%s = {\n\t\t\t%s,\n\t\t}," % (c.leader_key, ",\n\t\t\t".join(rows)))
    return "\n".join(out + ["\t},", "};", ""])


def scheme(c):
    """(main, second) as RGB, the picked one."""
    _name, main, second = colors.SCHEMES[c.key][picks()[c.key]["scheme"]]
    return colors.rgb(main), colors.rgb(second)


def jerseys(c):
    """The picked colors, the other scheme, and both the other way round: the game changes to them if two look alike."""
    pairs = [(colors.rgb(m), colors.rgb(s)) for _n, m, s in colors.SCHEMES[c.key]]
    first = pairs.pop(picks()[c.key]["scheme"])
    return [first, pairs[0], first[::-1], pairs[0][::-1]]


def symbol_file(size):
    return "MegaEarthCivIcons_%d.dds" % size


def leader_file(size):
    return "MegaEarthLeaderIcons_%d.dds" % size


def icons_xml():
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<!-- Written by tools/build_civs.py. -->", "<GameInfo>", "\t<IconTextureAtlases>"]
    for name, sizes, file in ((SYMBOLS, SYMBOL_SIZES, symbol_file), (LEADERS, LEADER_SIZES, leader_file)):
        out += ['\t\t<Row Name="%s" IconSize="%d" IconsPerRow="%d" IconsPerColumn="%d" Filename="%s"/>' % (name, s, PER_ROW, PER_ROW, file(s)) for s in sizes]
    out += ["\t</IconTextureAtlases>", "\t<IconDefinitions>"]
    for i, c in enumerate(roster.CIVS):
        out.append('\t\t<Row Name="ICON_CIVILIZATION_ME_%s" Atlas="%s" Index="%d"/>' % (c.key, SYMBOLS, i))
        out.append('\t\t<Row Name="ICON_LEADER_ME_%s" Atlas="%s" Index="%d"/>' % (c.leader_key, LEADERS, i))
    for i, s in enumerate(roster.CITY_STATES):
        out.append('\t\t<Row Name="ICON_CIVILIZATION_ME_%s" Atlas="%s" Index="%d"/>' % (s[0], SYMBOLS, len(roster.CIVS) + i))
    return "\n".join(out + ["\t</IconDefinitions>", "</GameInfo>", ""])
