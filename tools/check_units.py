"""Checks the unit art the launcher writes, against the installed game's own art files.

  python tools/check_units.py [art file]

The art file defaults to mods/MegaEarthUnits/ArtDefs/Units.artdef, which the launcher writes when it installs the mods
(`MegaEarthCoop.exe --install mods <folder>`). A unit with more than 16 figures crashes the game later
(docs/engine-limits.md), so for every unit this checks:

* its own figures stay within 16
* its figure list replaces the game's list instead of being added to it
* and even if the game added the lists together, they would still stay within 16
"""
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = 16


def read(path):
    text = open(path, encoding="utf-8-sig").read().replace("AssetObjects::", "AssetObjects..")
    return ET.fromstring(text.split("?>", 1)[1])


def field(element, name):
    for value in element.findall("m_Fields/m_Values/Element"):
        if value.find("m_ParamName").get("text") == name:
            return value
    return None


def units(root):
    """{unit name: (replace flag, {figure entry name: count})}"""
    out = {}
    for collection in root.find("m_RootCollections"):
        if collection.find("m_CollectionName").get("text") != "Units":
            continue
        for unit in collection.findall("Element"):
            for child in unit.findall("m_ChildCollections/Element"):
                if child.find("m_CollectionName").get("text") == "Members":
                    figures = {m.find("m_Name").get("text"): int(field(m, "Count").findtext("m_nValue"))
                               for m in child.findall("Element")}
                    out[unit.find("m_Name").get("text")] = (child.findtext("m_ReplaceMergedCollectionElements"), figures)
    return out


def main():
    art = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "mods", "MegaEarthUnits", "ArtDefs", "Units.artdef")
    game_dir = civenv.game_dir()
    files = [os.path.join(game_dir, "Base", "ArtDefs", "Units.artdef")] + sorted(
        f for f in glob.glob(os.path.join(game_dir, "DLC", "*", "ArtDefs", "Units.artdef")) if "Scenario" not in f)
    game = {}
    for f in files:
        for name, (_, figures) in units(read(f)).items():
            game.setdefault(name, {}).update(figures)  # the game merges later files into earlier ones by entry name
    ours = units(read(art))
    problems = []
    for name, (replace, figures) in sorted(ours.items()):
        own = sum(figures.values())
        added = own + sum(c for n, c in game.get(name, {}).items() if n not in figures)
        if own > LIMIT:
            problems.append("%s has %d figures" % (name, own))
        if replace != "true":
            problems.append("%s does not replace the game's figure list" % name)
        if added > LIMIT:
            problems.append("%s would have %d figures if the game added its own" % (name, added))
    print("%d units checked against %d game files" % (len(ours), len(files)))
    for p in problems:
        print("  PROBLEM:", p)
    print("FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


main()
