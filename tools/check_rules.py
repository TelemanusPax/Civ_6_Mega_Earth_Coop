"""Checks the rules mods without the game, on copies of a real match's rule database.

  python tools/check_rules.py

* the rebuilt rules give the same numbers as the Workshop mods they replace (for those installed)
* every "last era" leaves a consistent game: nothing refers to removed content, nothing became
  available from the first turn, and the final technology and civic can be reached

Needs build/match_gameplay.sqlite, a copy of Cache/DebugGameplay.sqlite made during a match.
"""
import glob
import os
import shutil
import sqlite3
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv
from gamedb import statements

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCH = os.path.join(ROOT, "build", "match_gameplay.sqlite")
RULES = os.path.join(ROOT, "mods", "MegaEarthRules", "Data")
problems = []


def problem(*text):
    problems.append(" ".join(str(t) for t in text))
    print("  PROBLEM:", *text)


def open_copy(name):
    path = os.path.join(ROOT, "build", "check_%s.sqlite" % name)
    shutil.copyfile(MATCH, path)
    db = sqlite3.connect(path)
    db.isolation_level = None
    db.create_function("Make_Hash", 1, lambda v: zlib.crc32(str(v).encode()) - 2 ** 31)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA synchronous = OFF")
    return db


def run(db, *files):
    for path in files:
        with open(path, encoding="utf-8-sig") as f:
            for statement in statements(f.read()):
                try:
                    db.execute(statement)
                except sqlite3.Error as error:
                    problem(os.path.basename(path), error, statement.strip()[:160])


def rule(name):
    return os.path.join(RULES, name + ".sql")


def column(db, query, *args):
    return [r[0] for r in db.execute(query, args)]


def tables(db):
    return column(db, "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")


def content(db):
    return {t: sorted(map(repr, db.execute('SELECT * FROM "%s"' % t))) for t in tables(db)}


def broken_links(db):
    return {(r[0], r[2], r[3]) for r in db.execute("PRAGMA foreign_key_check")}


def compare(title, ours, item, *originals):
    """Runs our files and the original's (all of its SQL files if none are named) and compares every table."""
    folder = civenv.workshop_item(item)
    files = [os.path.join(folder, f) for f in originals] if folder else []
    if folder and not files:
        files = sorted(glob.glob(os.path.join(folder, "**", "*.sql"), recursive=True))
    if not files or not all(map(os.path.exists, files)):
        print(title, "- the Workshop mod is not installed, not compared")
        return
    a, b = open_copy("ours"), open_copy("original")
    run(a, *ours)
    run(b, *files)
    a.execute("DELETE FROM GameSpeed_Turns WHERE GameSpeedType LIKE '%TEST%'")  # our own test speed
    b.execute("DELETE FROM GameSpeed_Turns WHERE GameSpeedType LIKE '%TEST%'")
    left, right = content(a), content(b)
    different = [t for t in left if t in right and left[t] != right[t]]
    print(title, "- same result as the original" if not different else "")
    for t in different:
        only = sorted(set(left[t]) - set(right[t])), sorted(set(right[t]) - set(left[t]))
        if title == "Remove Maintenance Costs" and len(only[0]) == 1 and "GIANT_DEATH_ROBOT" in only[0][0]:
            print("    except the Giant Death Robot, whose 90 uranium no civilization could store")
            continue
        problem(title, t, "ours", only[0][:4], "original", only[1][:4])


PREREQUISITES = {"Buildings": "BuildingType", "Units": "UnitType", "Districts": "DistrictType", "Improvements": "ImprovementType",
                 "Policies": "PolicyType", "Governments": "GovernmentType", "Projects": "ProjectType", "Resources": "ResourceType"}


def needs(db):
    """What each thing needs before it can be had."""
    out = {}
    for table, key in PREREQUISITES.items():
        names = [r[1] for r in db.execute('PRAGMA table_info("%s")' % table)]
        wanted = [c for c in ("PrereqTech", "PrereqCivic", "PrereqDistrict", "RequiredBuilding", "PrereqResource") if c in names]
        for row in db.execute('SELECT "%s", %s FROM "%s"' % (key, ", ".join(wanted), table)):
            out[table, row[0]] = {c for c, v in zip(wanted, row[1:]) if v}
    for table, key, other in (("TechnologyPrereqs", "Technology", "PrereqTech"), ("CivicPrereqs", "Civic", "PrereqCivic"),
                              ("BuildingPrereqs", "Building", "PrereqBuilding"), ("Unit_BuildingPrereqs", "Unit", "PrereqBuilding")):
        for a, b in db.execute("SELECT %s, %s FROM %s" % (key, other, table)):
            out.setdefault((table, a), set()).add("any")
    for a, b in db.execute("SELECT RouteType, PrereqTech FROM Routes_XP2"):
        out["Routes", a] = {"PrereqTech"} if b else set()
    for a, b in db.execute("SELECT ID, COALESCE(PrereqTech, PrereqCivic) FROM Adjacency_YieldChanges"):
        out["Adjacency_YieldChanges", a] = {"any"} if b else set()
    return out


def check_last_era(name, with_rules):
    db = open_copy("last_era")
    before_needs, before_types, before_links = needs(db), set(column(db, "SELECT Type FROM Types")), broken_links(db)
    if with_rules:
        run(db, *map(rule, ("Movement", "Upkeep", "Loyalty", "Eras", "Districts")))
    run(db, rule("LastEra/" + name), rule("LastEra/Stop"))
    types = set(column(db, "SELECT Type FROM Types"))
    gone = before_types - types
    print("%-12s %s  %d things removed" % (name, "with the other rules" if with_rules else "alone               ", len(gone)))

    for link in broken_links(db) - before_links:
        problem(name, "broken link", link)
    for table in tables(db):
        for info in db.execute('PRAGMA table_info("%s")' % table).fetchall():
            values = column(db, 'SELECT DISTINCT "%s" FROM "%s" WHERE typeof("%s") = \'text\'' % (info[1], table, info[1]))
            left = {v for v in values if any(part.strip() in gone for part in v.split(","))}
            if table == "TreeData":  # AI plans for units that will never exist do nothing
                continue
            if left:
                problem(name, "still mentions removed content:", table, info[1], sorted(left)[:5])

    after = needs(db)
    for key, wanted in after.items():
        if before_needs.get(key) and not wanted:
            problem(name, "became available from the start:", key)
    for key, wanted in before_needs.items():
        if wanted and key not in after and key[0].endswith("Prereqs") and key[1] in types and key[1] not in ("TECH_FUTURE_TECH", "CIVIC_FUTURE_CIVIC"):
            problem(name, "lost its prerequisites:", key)

    for table, key, prereqs, a, b, final in (("Technologies", "TechnologyType", "TechnologyPrereqs", "Technology", "PrereqTech", "TECH_FUTURE_TECH"),
                                             ("Civics", "CivicType", "CivicPrereqs", "Civic", "PrereqCivic", "CIVIC_FUTURE_CIVIC")):
        links = {}
        for x, y in db.execute("SELECT %s, %s FROM %s" % (a, b, prereqs)):
            links.setdefault(x, set()).add(y)
        known, everything = set(), set(column(db, "SELECT %s FROM %s" % (key, table)))
        while True:
            new = {t for t in everything - known if links.get(t, set()) <= known}
            if not new:
                break
            known |= new
        if known != everything:
            problem(name, "cannot be reached:", sorted(everything - known))
        if not links.get(final):
            problem(name, final, "has no prerequisites")
        eras = set(column(db, "SELECT DISTINCT e.ChronologyIndex FROM %s t JOIN Eras e USING (EraType)" % table))
        last = int(column(db, "SELECT Value FROM GlobalParameters WHERE Name = 'MEGAEARTH_LAST_ERA'")[0])
        if max(eras) != last:
            problem(name, table, "end in era", max(eras), "instead of", last)

    if db.execute("SELECT 1 FROM sqlite_master WHERE name LIKE 'MegaEarth%' AND name <> 'MegaEarthRemovableDistricts'").fetchone():
        problem(name, "left helper tables behind")
    for speed, months in db.execute("SELECT GameSpeedType, SUM(MonthIncrement * TurnsPerIncrement) FROM GameSpeed_Turns GROUP BY 1"):
        if speed == "GAMESPEED_STANDARD":
            print("             calendar ends in", round(months / 12 - 4000), "on Standard speed")


def main():
    shared = ["Calendar.sql", "GlobalParameters.sql", "Projects.sql", "Routes.sql", "Climate.sql"]
    compare("More Movement", [rule("Movement")], "1093506745")
    compare("Remove Maintenance Costs", [rule("Upkeep")], "2409225495")
    compare("Extended Eras", [rule("Eras")], "2123444827", *shared, "Eras_NoShuffleMode.sql")
    compare("Extended Eras, shuffle mode", [rule("Eras")], "2123444827", *shared, "Eras_ShuffleMode.sql")

    db = open_copy("all")
    before = broken_links(db)
    run(db, *map(rule, ("Movement", "Upkeep", "Loyalty", "Eras", "Districts")))
    for link in broken_links(db) - before:
        problem("broken link", link)
    print("Removable districts:", ", ".join(d[9:] for d in column(db, "SELECT DistrictType FROM MegaEarthRemovableDistricts")))

    for path in sorted(glob.glob(os.path.join(RULES, "LastEra", "*.sql"))):
        name = os.path.basename(path)[:-4]
        if name != "Stop":
            check_last_era(name, False)
            check_last_era(name, True)
    print("\n%d problems" % len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
