"""Builds an offline copy of the gameplay database: Gathering Storm rules with all official content.

The game only creates this database when a match starts. Having it offline lets the map builder
check terrains and resources, and lets every mod's SQL be tested without launching the game.

  python tools/gamedb.py [output.sqlite] [mod folder ...]

Needs build/base_gameplay.sqlite: the copy of Cache/DebugGameplay.sqlite the game writes when it
reaches the main menu (the base game's rules, including data compiled into the game itself).
"""
import os
import shutil
import sqlite3
import sys
import xml.etree.ElementTree as ET
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "build", "base_gameplay.sqlite")
RULESET = "RULESET_EXPANSION_2"
GAME_CORE = "Expansion2"
FIRST = ["1b28771a-c749-434b-9053-d1380c553de9", "4873eb62-8ccc-4574-b784-dda455e74e68"]


BOOLEANS = {"true": 1, "false": 0}


def values(element):
    """Columns of a row may be written as attributes or as child elements."""
    out = dict(element.attrib)
    for child in element:
        out[child.tag] = child.text
    return {k: BOOLEANS.get(v.strip().lower(), v) if v is not None else None for k, v in out.items()}


def statements(text):
    """Splits a script, because sqlite3's own executescript would end the transaction."""
    buffer = ""
    for part in text.split(";"):
        buffer += part + ";"
        if sqlite3.complete_statement(buffer):
            yield buffer
            buffer = ""


class Builder:
    def __init__(self, path, game_modes=()):
        if os.path.abspath(path) != os.path.abspath(BASE):
            shutil.copyfile(BASE, path)
        self.db = sqlite3.connect(path)
        self.db.isolation_level = None  # transactions are handled below
        self.db.create_function("Make_Hash", 1, lambda v: zlib.crc32(str(v).encode()) - 2 ** 31)
        # On, so that deletes and renames cascade as they do in the game.
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA synchronous = OFF")
        self.errors = []
        self.modes = set(game_modes)
        self.mods = set()

    # --- conditions -------------------------------------------------------
    def condition(self, element):
        text = (element.text or "").strip()
        tag = element.tag
        items = [t.strip() for t in text.split(",")]
        if tag == "GameCoreInUse":
            result = GAME_CORE in items
        elif tag == "RuleSetInUse":
            result = RULESET in items
        elif tag == "LeaderPlayable":
            result = any("Expansion2_Players" in t for t in text.replace(",", " ").split())
        elif tag == "ModInUse":
            result = any(t.lower() in self.mods for t in items)
        elif tag == "ConfigurationValueMatches":
            result = element.findtext("ConfigurationId") in self.modes
        else:
            result = False
            self.errors.append("unknown condition " + tag)
        return result != (element.get("inverse") == "1")

    def allowed(self, action, criteria):
        names = [c.strip() for c in action.get("criteria", "").split(",") if c.strip()]
        names += [c.text.strip() for c in action.findall("Criteria") if c.text]
        for name in names:
            element = criteria.get(name)
            if element is None:
                self.errors.append("missing criteria " + name)
                return False
            results = [self.condition(c) for c in element]
            if not (any(results) if element.get("any") == "1" else all(results)):
                return False
        return True

    # --- data files -------------------------------------------------------
    def run_file(self, path):
        if not os.path.exists(path):
            self.errors.append("missing file " + path)
            return
        if path.lower().endswith(".sql"):
            with open(path, encoding="utf-8-sig") as f:
                try:
                    for statement in statements(f.read()):
                        self.db.execute(statement)
                except sqlite3.Error as e:
                    self.errors.append("%s: %s" % (path, e))
            return
        for table in ET.parse(path).getroot():
            if table.tag == "Table":
                continue
            for op in table:
                try:
                    self.apply(table.tag, op)
                except sqlite3.Error as e:
                    self.errors.append("%s: <%s> %s: %s" % (path, table.tag, op.tag, e))

    def apply(self, table, op):
        verbs = {"Row": "INSERT", "Replace": "INSERT OR REPLACE", "InsertOrIgnore": "INSERT OR IGNORE"}
        if op.tag in verbs:
            v = values(op)
            self.db.execute("%s INTO [%s] (%s) VALUES (%s)" % (
                verbs[op.tag], table, ", ".join("[%s]" % k for k in v), ", ".join("?" * len(v))), list(v.values()))
        elif op.tag == "Delete":
            v = values(op)
            where = " AND ".join("[%s] = ?" % k for k in v) or "1"
            self.db.execute("DELETE FROM [%s] WHERE %s" % (table, where), list(v.values()))
        elif op.tag == "Update":
            change, where = values(op.find("Set")), values(op.find("Where")) if op.find("Where") is not None else {}
            self.db.execute("UPDATE [%s] SET %s WHERE %s" % (
                table, ", ".join("[%s] = ?" % k for k in change),
                " AND ".join("[%s] = ?" % k for k in where) or "1"), list(change.values()) + list(where.values()))

    # --- mods -------------------------------------------------------------
    def apply_mods(self, modinfos):
        parsed = []
        for path in modinfos:
            root = ET.parse(path).getroot()
            parsed.append((path, root))
            self.mods.add(root.get("id").strip("{}").lower())
        actions = []
        for order, (path, root) in enumerate(parsed):
            criteria = {c.get("id"): c for c in root.findall("ActionCriteria/Criteria")}
            group = root.find("InGameActions")
            for index, action in enumerate(group if group is not None else []):
                if action.tag != "UpdateDatabase" or not self.allowed(action, criteria):
                    continue
                load = action.get("LoadOrder") or action.findtext("Properties/LoadOrder") or action.findtext("LoadOrder") or "0"
                files = sorted(action.findall("File"), key=lambda f: -int(f.get("Priority") or f.get("priority") or 0))
                actions.append((int(load), order, index, os.path.dirname(path), [f.text.strip() for f in files]))
        # Like the game: everything in one go, with references checked at the end. Cascades still happen at once.
        self.db.execute("BEGIN")
        self.db.execute("PRAGMA defer_foreign_keys = ON")
        for _load, _order, _index, folder, files in sorted(actions, key=lambda a: a[:3]):
            for name in files:
                self.run_file(os.path.join(folder, name))

    def finish(self):
        """Saves the database and returns the broken references. The rows that have them are dropped."""
        problems = []
        for table, row, parent, index in self.db.execute("PRAGMA foreign_key_check").fetchall():
            column = [k[3] for k in self.db.execute("PRAGMA foreign_key_list([%s])" % table) if k[0] == index][0]
            record = self.db.execute("SELECT [%s], * FROM [%s] WHERE rowid = ?" % (column, table), (row,)).fetchone()
            if record:  # a row with two problems is already gone the second time
                problems.append("%s.%s = %s is not in %s: %s" % (table, column, record[0], parent, record[1:]))
                self.db.execute("DELETE FROM [%s] WHERE rowid = ?" % table, (row,))
        self.db.execute("COMMIT")
        return problems


def official_modinfos():
    folder = os.path.join(civenv.game_dir(), "DLC")
    found = []
    for name in sorted(os.listdir(folder)):
        if "Scenario" in name:
            continue
        for file in sorted(os.listdir(os.path.join(folder, name))):
            if file.endswith(".modinfo"):
                path = os.path.join(folder, name, file)
                found.append((ET.parse(path).getroot().get("id").strip("{}").lower(), path))
    rank = {mod: i for i, mod in enumerate(FIRST)}
    return [path for mod, path in sorted(found, key=lambda m: (rank.get(m[0], 99), m[1]))]


def find_modinfo(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".modinfo")][0]


def build(path, extra=(), game_modes=()):
    builder = Builder(path, game_modes)
    builder.apply_mods(official_modinfos() + [find_modinfo(folder) for folder in extra])
    return builder


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "gameplay.sqlite")
    result = build(target, sys.argv[2:])
    for line in result.errors[:40]:
        print("ERROR", line)
    broken = result.finish()
    print("%d errors, %d broken references" % (len(result.errors), len(broken)))
    for row in broken[:20]:
        print("  ", row)
