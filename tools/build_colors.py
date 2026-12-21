"""Writes mods/MegaEarthMap/Colors/MegaEarthColors.xml: a color of its own for every leader.

  python tools/build_colors.py [--check]

At the start of a game each player gets the first of its leader's four colors whose main color no other
player has. With 30 civilizations some leaders find all four taken (Peter of Russia: yellow, white and two
blues) and the game gives them no color at all: city banners and unit icons are invisible. This gives the
fourth color of every leader a main color that no other leader or standard color has, so a free one is always
left. The new color is chosen far from the colors that exist, with the leader's own second color, or white or
black where that reads better.
"""
import colorsys
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "mods", "MegaEarthMap", "Colors", "MegaEarthColors.xml")


def game_files():
    game = civenv.game_dir()
    return sorted(glob.glob(os.path.join(game, "Base", "Assets", "UI", "Colors", "*.xml")) +
                  glob.glob(os.path.join(game, "DLC", "*", "Data", "*Color*.xml")))


def read():
    colors, leaders = {}, {}
    for path in game_files():
        if "Scenario" in path:
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        for name, value in re.findall(r"<Type>(\w+)</Type>\s*<Color>\s*([\d.,\s]+)</Color>", text):
            colors[name] = tuple(int(float(v)) for v in value.split(","))[:3]
        for row in re.findall(r"<Row>(.*?)</Row>", text, re.S):
            fields = dict(re.findall(r"<(\w+)>([^<]*)</\1>", row))
            if fields.get("Usage") == "Unique" and fields.get("Type", "").startswith("LEADER_"):
                leaders[fields["Type"]] = fields
    return colors, leaders


def distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def build():
    colors, leaders = read()
    taken = [colors[f[k]] for f in leaders.values() for k in ("PrimaryColor", "Alt1PrimaryColor", "Alt2PrimaryColor", "Alt3PrimaryColor") if f.get(k) in colors]
    candidates = []
    for h in range(0, 360, 5):
        for s, v in ((0.85, 0.95), (0.7, 0.6), (0.9, 0.4), (0.45, 0.85), (0.6, 0.25)):
            r, g, b = colorsys.hsv_to_rgb(h / 360, s, v)
            candidates.append((round(r * 255), round(g * 255), round(b * 255)))
    with open(os.path.join(ROOT, "mods", "MegaEarthLobby", "UI", "MegaEarthSetup.lua"), encoding="utf-8") as f:
        lineup = set(re.findall(r"LEADER_\w+", f.read()))
    rows, new_colors = [], []
    for leader in sorted(leaders, key=lambda l: (l not in lineup, l)):  # the line-up first: they get the clearest colors
        best = max(candidates, key=lambda c: min(distance(c, t) for t in taken))
        candidates.remove(best)
        taken.append(best)
        secondary = colors.get(leaders[leader].get("SecondaryColor"))
        light = 0.299 * best[0] + 0.587 * best[1] + 0.114 * best[2]
        if secondary is None or abs(0.299 * secondary[0] + 0.587 * secondary[1] + 0.114 * secondary[2] - light) < 90:
            second = "COLOR_STANDARD_WHITE_LT" if light < 128 else "COLOR_STANDARD_WHITE_DK"
        else:
            second = leaders[leader]["SecondaryColor"]
        name = "COLOR_MEGAEARTH_" + leader[7:]
        new_colors.append((name, best))
        rows.append((leader, name, second))
    if "COLOR_STANDARD_WHITE_DK" not in colors:
        raise SystemExit("COLOR_STANDARD_WHITE_DK is not a game color")
    out = ['<?xml version="1.0" encoding="utf-8"?>',
           "<!-- Written by tools/build_colors.py: every leader's fourth color gets a main color no one else has. -->",
           "<GameInfo>", "\t<Colors>"]
    out += ["\t\t<Row Type=\"%s\" Color=\"%d,%d,%d,255\"/>" % (n, *c) for n, c in sorted(new_colors)]
    out += ["\t</Colors>", "\t<PlayerColors>"]
    out += ["\t\t<Update><Where Type=\"%s\"/><Set Alt3PrimaryColor=\"%s\" Alt3SecondaryColor=\"%s\"/></Update>" % r for r in sorted(rows)]
    out += ["\t</PlayerColors>", "</GameInfo>", ""]
    return "\n".join(out), len(rows)


def main():
    text, count = build()
    if "--check" in sys.argv:
        with open(OUT, encoding="utf-8") as f:
            same = f.read() == text
        print("MegaEarthColors.xml is up to date" if same else "MegaEarthColors.xml is out of date")
        return 0 if same else 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OUT, "for", count, "leaders")
    return 0


if __name__ == "__main__":
    sys.exit(main())
