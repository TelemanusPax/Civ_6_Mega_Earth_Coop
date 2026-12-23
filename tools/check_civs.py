"""Applies mods/MegaEarthCivs to copies of the game's databases and looks for broken references.

  python tools/check_civs.py [gameplay.sqlite] [configuration.sqlite] [text.sqlite]

Without names it takes the databases that the game wrote last (Cache/Debug*.sqlite). Those must be of a game without
MegaEarthCivs.
"""
import os
import re
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(os.environ["LOCALAPPDATA"], "Firaxis Games", "Sid Meier's Civilization VI", "Cache")
MOD = os.path.join(ROOT, "mods", "MegaEarthCivs")


def copy(path):
    db = sqlite3.connect(":memory:")
    source = sqlite3.connect("file:%s?mode=ro" % path.replace("\\", "/"), uri=True)
    source.backup(db)
    source.close()
    # the game's own functions, for triggers
    db.create_function("Make_Hash", 1, lambda s: hash(s) & 0x7FFFFFFF)
    return db


def broken(db):
    return set(db.execute("PRAGMA foreign_key_check").fetchall())


def apply(db, *names):
    before = broken(db)
    for name in names:
        with open(os.path.join(MOD, *name.split("/")), encoding="utf-8") as f:
            db.executescript(f.read())
    return [(t, r, p, dict(zip([d[0] for d in db.execute("SELECT * FROM %s LIMIT 0" % t).description],
                               db.execute("SELECT * FROM %s WHERE rowid=?" % t, (r,)).fetchone() or ()))) for t, r, p, _i in broken(db) - before]


def main():
    names = sys.argv[1:] + [None] * 3
    gameplay = copy(names[0] or os.path.join(CACHE, "DebugGameplay.sqlite"))
    config = copy(names[1] or os.path.join(CACHE, "DebugConfiguration.sqlite"))
    text = copy(names[2] or os.path.join(CACHE, "DebugLocalization.sqlite"))
    problems = []
    for name, db, files in (("gameplay", gameplay, ["Data/Civilizations.sql"]), ("configuration", config, ["Config/Config.sql"]), ("text", text, ["Text/Text.sql"])):
        try:
            problems += ["%s: %s row %s has no parent in %s: %s" % (name, t, r, p, row) for t, r, p, row in apply(db, *files)]
        except sqlite3.Error as e:
            problems.append("%s: %s" % (name, e))
    known = {r[0] for r in text.execute("SELECT Tag FROM LocalizedText WHERE Language='en_US'")}
    used = set()
    for file in ("Data/Civilizations.sql", "Config/Config.sql"):
        with open(os.path.join(MOD, *file.split("/")), encoding="utf-8") as f:
            used |= set(re.findall(r"'(LOC_\w+)'", f.read()))
    problems += ["no text for " + t for t in sorted(used - known)]
    one = lambda db, sql: db.execute(sql).fetchall()
    print("traits of the new civilizations:", one(gameplay, "SELECT count(*) FROM CivilizationTraits WHERE CivilizationType LIKE 'CIVILIZATION_ME_%'"),
          "of their leaders:", one(gameplay, "SELECT count(*) FROM LeaderTraits WHERE LeaderType LIKE 'LEADER\\_ME\\_%' ESCAPE '\\'"))
    print("city-state bonuses:", one(gameplay, "SELECT count(*), count(DISTINCT TraitType) FROM LeaderTraits WHERE LeaderType LIKE 'LEADER_MINOR_CIV_ME\\_%' ESCAPE '\\'"))
    for p in problems[:60]:
        print("PROBLEM", p)
    print(len(problems), "problems")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
