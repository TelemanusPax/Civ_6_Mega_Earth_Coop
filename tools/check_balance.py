"""Checks the balance rules without the game, on copies of a real match's rule database.

  python tools/check_balance.py

* every military unit costs a strategic resource (except the few that are meant to stay free), at 3/4 or 1/4
  of its counterpart, and the resource can be seen by the time the unit can be built
* amenities from luxuries and from Entertainment Complexes and Water Parks are tripled
* Builders and Military Engineers have three times their charges
* siege units shoot one tile further; ranged units, ships and aircraft as before; every unit sees one tile further
* each era's militia: unlocked by a civic of its era, between two melee units in strength, no resource, no gold purchase
* every rule has its switch in the game setup, its text, its file in the mod and its option in the launcher

Needs build/match_gameplay.sqlite, a copy of Cache/DebugGameplay.sqlite made during a match.
"""
import os
import re
import sqlite3
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gamedb import statements

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCH = os.path.join(ROOT, "build", "match_gameplay.sqlite")
MOD = os.path.join(ROOT, "mods", "MegaEarthRules")
problems = []
checks = 0

MILITARY = ("FORMATION_CLASS_LAND_COMBAT", "FORMATION_CLASS_NAVAL", "FORMATION_CLASS_AIR")
# Available from the first turn, before any strategic resource can be seen.
FREE = {"UNIT_WARRIOR", "UNIT_SLINGER", "UNIT_SCOUT", "UNIT_AZTEC_EAGLE_WARRIOR", "UNIT_GAUL_GAESATAE",
        "UNIT_CREE_OKIHTCITAW", "UNIT_SUMERIAN_WAR_CART", "UNIT_BABYLONIAN_SABUM_KIBITTUM"}
# Examples from the request, with the upkeep rule on: (resource, cost)
EXPECTED = {"UNIT_MACHINE_GUN": ("RESOURCE_OIL", 23), "UNIT_AT_CREW": ("RESOURCE_OIL", 23),
            "UNIT_CROSSBOWMAN": ("RESOURCE_IRON", 15), "UNIT_SPEARMAN": ("RESOURCE_IRON", 15),
            "UNIT_GREEK_HOPLITE": ("RESOURCE_IRON", 15), "UNIT_NUCLEAR_SUBMARINE": ("RESOURCE_URANIUM", 23),
            "UNIT_DIGGER": ("RESOURCE_OIL", 8), "UNIT_AMERICAN_ROUGH_RIDER": ("RESOURCE_IRON", 5),
            "UNIT_GERMAN_UBOAT": ("RESOURCE_OIL", 8), "UNIT_INDONESIAN_JONG": ("RESOURCE_NITER", 5),
            "UNIT_INFANTRY": ("RESOURCE_OIL", 30), "UNIT_KNIGHT": ("RESOURCE_IRON", 20),
            "UNIT_ARABIAN_MAMLUK": ("RESOURCE_IRON", 10)}


def check(ok, *text):
    global checks
    checks += 1
    if not ok:
        problems.append(" ".join(map(str, text)))
        print("  PROBLEM:", *text)


def database(*rules):
    db = sqlite3.connect(":memory:")
    source = sqlite3.connect(MATCH)
    source.backup(db)
    source.close()
    db.create_function("Make_Hash", 1, lambda v: zlib.crc32(str(v).encode()) - 2 ** 31)
    db.execute("PRAGMA foreign_keys = ON")
    for name in rules:
        with open(os.path.join(MOD, "Data", name + ".sql"), encoding="utf-8-sig") as f:
            for statement in statements(f.read()):
                try:
                    db.execute(statement)
                except sqlite3.Error as error:
                    check(False, name, error, statement.strip()[:120])
    return db


def rows(db, query, *args):
    return db.execute(query, args).fetchall()


def units(db):
    return {r[0]: r[1:] for r in rows(db, """SELECT u.UnitType, u.StrategicResource, IFNULL(x.ResourceCost, 0),
        IFNULL(x.ResourceMaintenanceAmount, 0), x.ResourceMaintenanceType, u.FormationClass, IFNULL(u.TraitType, ''),
        u.Range, u.RangedCombat, u.Bombard, u.Domain, u.BaseSightRange, u.BuildCharges, u.PrereqTech, u.PrereqCivic
        FROM Units u LEFT JOIN Units_XP2 x USING (UnitType)""")}


def ancestors(db):
    """Every technology with all the technologies it needs, directly or not."""
    links = {}
    for a, b in rows(db, "SELECT Technology, PrereqTech FROM TechnologyPrereqs"):
        links.setdefault(a, set()).add(b)
    out = {}

    def walk(t):
        if t not in out:
            out[t] = set()
            for p in links.get(t, ()):
                out[t] |= {p} | walk(p)
        return out[t]
    for t, in rows(db, "SELECT TechnologyType FROM Technologies"):
        walk(t)
    return out


def check_unit_costs():
    print("Every military unit costs resources")
    plain = database()
    before = units(plain)
    for upkeep in (True, False):
        db = database(*(["Upkeep"] if upkeep else []), "UnitCosts")
        after, reference = units(db), units(database(*(["Upkeep"] if upkeep else [])))
        military = [u for u, v in after.items() if v[4] in MILITARY and "BARBARIAN" not in v[5]]
        for u in military:
            resource, cost, upkeep_amount = after[u][0], after[u][1], after[u][2]
            if u in FREE:
                check(resource is None and cost == 0, u, "should stay free, costs", resource, cost)
                continue
            check(resource is not None and cost >= 1, u, "costs no strategic resource")
            if before[u][0] is not None:
                check(after[u][:4] == reference[u][:4], u, "already cost a resource and was changed:", reference[u][:4], "->", after[u][:4])
            if upkeep_amount:
                check(after[u][3] == resource, u, "pays upkeep in", after[u][3], "but is built with", resource)
            if upkeep:
                check(upkeep_amount == 0, u, "has upkeep although the upkeep rule is on")
        support = [u for u, v in after.items() if v[4] == "FORMATION_CLASS_SUPPORT"]
        for u in support:
            check(after[u][:4] == reference[u][:4], u, "is a support unit and must keep its default cost:", reference[u][:4], "->", after[u][:4])
        print("  %d support units keep their default cost" % len(support))
        if upkeep:
            for u, (resource, cost) in EXPECTED.items():
                check(after[u][:2] == (resource, cost), u, "costs", after[u][:2], "instead of", (resource, cost))
            print("  upkeep rule on: Machine Gun %s %d, Crossbowman %s %d, Digger %s %d" % (
                after["UNIT_MACHINE_GUN"][0][9:], after["UNIT_MACHINE_GUN"][1], after["UNIT_CROSSBOWMAN"][0][9:],
                after["UNIT_CROSSBOWMAN"][1], after["UNIT_DIGGER"][0][9:], after["UNIT_DIGGER"][1]))
        else:
            check(after["UNIT_MACHINE_GUN"][1:4] == (1, 1, "RESOURCE_OIL"), "upkeep rule off: Machine Gun", after["UNIT_MACHINE_GUN"][1:4])
        print("  %s: %d military units, %d of them cost a resource now, %d stay free" % (
            "upkeep rule on " if upkeep else "upkeep rule off", len(military),
            sum(1 for u in military if after[u][0]), sum(1 for u in military if not after[u][0])))
        check(not rows(db, "PRAGMA foreign_key_check"), "broken links after UnitCosts")
        check(not rows(db, "SELECT name FROM sqlite_master WHERE name = 'MegaEarthUnitCosts'"), "helper table left behind")

    # The resource has to be visible no later than the era of the unit's technology, as in the normal game.
    db = database("Upkeep", "UnitCosts")
    after = units(db)
    era = dict(rows(db, "SELECT t.TechnologyType, e.ChronologyIndex FROM Technologies t JOIN Eras e USING (EraType)"))
    era.update(rows(db, "SELECT c.CivicType, e.ChronologyIndex FROM Civics c JOIN Eras e USING (EraType)"))
    reveal = dict(rows(db, "SELECT ResourceType, PrereqTech FROM Resources WHERE ResourceClassType = 'RESOURCECLASS_STRATEGIC'"))
    for u, v in after.items():
        if v[0] and before[u][0] is None:
            own = v[12] or v[13]
            check(own is None or era[reveal[v[0]]] <= era[own], u, "needs", v[0], "which is seen only in a later era")
    print("  every resource can be seen in the era of its unit or earlier")


def check_amenities():
    print("Triple amenities")
    a, b = database(), database("Amenities")
    for (r, h0), (_, h1) in zip(rows(a, "SELECT ResourceType, Happiness FROM Resources WHERE ResourceClassType = 'RESOURCECLASS_LUXURY' ORDER BY 1"),
                                rows(b, "SELECT ResourceType, Happiness FROM Resources WHERE ResourceClassType = 'RESOURCECLASS_LUXURY' ORDER BY 1")):
        check(h1 == 3 * h0, r, h0, "->", h1)
    print("  luxuries: %s amenities instead of %s" % (rows(b, "SELECT Happiness FROM Resources WHERE ResourceType = 'RESOURCE_SILK'")[0][0],
                                                    rows(a, "SELECT Happiness FROM Resources WHERE ResourceType = 'RESOURCE_SILK'")[0][0]))
    ec = ("DISTRICT_ENTERTAINMENT_COMPLEX", "DISTRICT_WATER_ENTERTAINMENT_COMPLEX", "DISTRICT_STREET_CARNIVAL",
          "DISTRICT_WATER_STREET_CARNIVAL", "DISTRICT_HIPPODROME")
    for d0, d1 in zip(rows(a, "SELECT DistrictType, Entertainment FROM Districts ORDER BY 1"), rows(b, "SELECT DistrictType, Entertainment FROM Districts ORDER BY 1")):
        check(d1[1] == (3 * d0[1] if d0[0] in ec else d0[1]), d0[0], d0[1], "->", d1[1])
    for b0, b1 in zip(rows(a, "SELECT BuildingType, Entertainment, PrereqDistrict FROM Buildings ORDER BY 1"),
                      rows(b, "SELECT BuildingType, Entertainment, PrereqDistrict FROM Buildings ORDER BY 1")):
        check(b1[1] == (3 * b0[1] if b0[2] in ec else b0[1]), b0[0], b0[1], "->", b1[1])
    print("  Arena %d, Zoo %d, Stadium %d, Ferris Wheel %d, Entertainment Complex %d" % (tuple(
        rows(b, "SELECT Entertainment FROM Buildings WHERE BuildingType = ?", x)[0][0] for x in ("BUILDING_ARENA", "BUILDING_ZOO", "BUILDING_STADIUM", "BUILDING_FERRIS_WHEEL")) +
        (rows(b, "SELECT Entertainment FROM Districts WHERE DistrictType = 'DISTRICT_ENTERTAINMENT_COMPLEX'")[0][0],)))
    changed = rows(b, "SELECT ModifierId, Value FROM ModifierArguments WHERE Name = 'Amount'")
    old = dict(rows(a, "SELECT ModifierId, Value FROM ModifierArguments WHERE Name = 'Amount'"))
    diff = {m: (old[m], v) for m, v in changed if str(old[m]) != str(v)}
    check(len(diff) == 5 and all(int(v) == 3 * int(o) for o, v in diff.values()), "amenity bonuses", diff)
    check(not rows(b, "PRAGMA foreign_key_check"), "broken links after Amenities")


def check_charges():
    print("Triple builder and engineer charges")
    a, b = units(database()), units(database("Builders"))
    check(b["UNIT_BUILDER"][11] == 9 and b["UNIT_MILITARY_ENGINEER"][11] == 6, "Builder", b["UNIT_BUILDER"][11], "Engineer", b["UNIT_MILITARY_ENGINEER"][11])
    for u in a:
        if u not in ("UNIT_BUILDER", "UNIT_MILITARY_ENGINEER"):
            check(a[u][11] == b[u][11], u, "charges changed", a[u][11], "->", b[u][11])
    db = database("Builders")
    m = rows(db, "SELECT Value FROM ModifierArguments WHERE ModifierId = 'TRAIT_ADJUST_MILITARY_ENGINEER_BUILDCHARGES' AND Name = 'Amount'")[0][0]
    check(int(m) == 6, "engineer bonus", m)
    print("  Builder %d, Military Engineer %d, engineer bonus +%s" % (b["UNIT_BUILDER"][11], b["UNIT_MILITARY_ENGINEER"][11], m))


def check_range_and_sight():
    print("Longer range and wider sight")
    base = database()
    a, b = units(base), units(database("Range", "Sight"))
    sieges = {r[0] for r in rows(base, "SELECT UnitType FROM Units WHERE PromotionClass = 'PROMOTION_CLASS_SIEGE'")}
    siege = sieges.__contains__
    longer = 0
    for u in a:
        ranged = a[u][6] > 0 and a[u][8] > 0 and siege(u)
        check(b[u][6] == a[u][6] + (1 if ranged else 0), u, "range", a[u][6], "->", b[u][6])
        check(b[u][10] == a[u][10] + 1, u, "sight", a[u][10], "->", b[u][10])
        longer += ranged
    check(b["UNIT_ARCHER"][6] == 2 and b["UNIT_CROSSBOWMAN"][6] == 2 and b["UNIT_ARTILLERY"][6] == 3 and b["UNIT_CATAPULT"][6] == 3
          and b["UNIT_BATTLESHIP"][6] == 3 and b["UNIT_BOMBER"][6] == 10,
          "examples", b["UNIT_ARCHER"][6], b["UNIT_ARTILLERY"][6], b["UNIT_BATTLESHIP"][6], b["UNIT_BOMBER"][6])
    print("  %d siege units shoot one tile further, ranged units, ships and aircraft unchanged (Bomber %d); %d units see one tile further" % (longer, b["UNIT_BOMBER"][6], len(b)))


def check_militia():
    print("Militia")
    db = database("UnitCosts", "Militia")
    civics = dict(rows(db, "SELECT CivicType, EraType FROM Civics"))
    techs = dict(rows(db, "SELECT TechnologyType, EraType FROM Technologies"))
    combat = dict(rows(db, "SELECT UnitType, Combat FROM Units"))
    chain = [("CLASSICAL", "UNIT_WARRIOR", "UNIT_SWORDSMAN"), ("MEDIEVAL", "UNIT_SWORDSMAN", "UNIT_MAN_AT_ARMS"),
             ("RENAISSANCE", "UNIT_MAN_AT_ARMS", "UNIT_MUSKETMAN"), ("INDUSTRIAL", "UNIT_MUSKETMAN", "UNIT_LINE_INFANTRY"),
             ("MODERN", "UNIT_LINE_INFANTRY", "UNIT_INFANTRY"), ("INFORMATION", "UNIT_INFANTRY", "UNIT_MECHANIZED_INFANTRY")]
    for era, previous, model in chain:
        unit = "UNIT_MEGAEARTH_MILITIA_" + era
        r = rows(db, "SELECT PrereqTech, PrereqCivic, Cost, Maintenance, PurchaseYield, StrategicResource FROM Units WHERE UnitType = ?", unit)
        check(bool(r), unit, "missing")
        if not r:
            continue
        tech, civic, cost, upkeep, purchase, resource = r[0]
        m = rows(db, "SELECT PrereqTech, Cost, Maintenance FROM Units WHERE UnitType = ?", model)[0]
        check(tech is None and civic in civics, unit, "unlocked by a civic only", tech, civic)
        check(civics.get(civic) == techs.get(m[0]), unit, "civic of the era of", model, civics.get(civic), techs.get(m[0]))
        check(combat[previous] < combat[unit] < combat[model], unit, "strength between", previous, model, combat[unit])
        check(cost == m[1] and upkeep == (m[2] + 1) // 2, unit, "cost and upkeep", cost, upkeep)
        check(purchase is None and resource is None, unit, "no purchase yield, no resource")
        check(not rows(db, "SELECT 1 FROM Units_XP2 WHERE UnitType = ? AND ResourceCost > 0", unit), unit, "no resource cost")
        nobuy = rows(db, "SELECT a.Value FROM ModifierArguments a JOIN GameModifiers g ON 'MEGAEARTH_NOBUY_ALL_' || ? = g.ModifierId "
                         "WHERE a.ModifierId = 'MEGAEARTH_NOBUY_' || ? AND a.Name = 'Amount'", unit, unit)
        check(nobuy and int(nobuy[0][0]) <= -99900, unit, "gold price made 1000 times higher for every player", nobuy)
        print("  %-36s %-26s strength %d, cost %d, upkeep %d" % (unit, civic, combat[unit], cost, upkeep))


def check_all_together():
    print("All rules together")
    db = database("Movement", "Upkeep", "Loyalty", "Eras", "Districts", "Builders", "ResourceDistricts", "UnitCosts", "Militia", "Amenities", "Range", "Sight")
    check(not rows(db, "PRAGMA foreign_key_check"), "broken links with all rules")
    for era in ("Classical", "Medieval", "Industrial", "Information"):
        db = database("Upkeep", "UnitCosts", "Militia", "Amenities", "Range", "Sight", "LastEra/" + era, "LastEra/Stop")
        check(not rows(db, "PRAGMA foreign_key_check"), "broken links with last era", era)
    print("  no broken links, also with a last era")


def check_switches():
    print("Switches")
    with open(os.path.join(MOD, "MegaEarthRules.modinfo"), encoding="utf-8") as f:
        info = f.read()
    with open(os.path.join(MOD, "Config", "Options.sql"), encoding="utf-8") as f:
        options = f.read()
    with open(os.path.join(MOD, "Text", "Options.sql"), encoding="utf-8") as f:
        texts = f.read()
    with open(os.path.join(ROOT, "launcher", "Ticket.cs"), encoding="utf-8") as f:
        ticket = f.read()
    for name, config, parameter in (("UnitCosts", "MEGAEARTH_UNIT_COSTS", "MegaEarthUnitCosts"), ("Amenities", "MEGAEARTH_AMENITIES", "MegaEarthAmenities"),
                                    ("Range", "MEGAEARTH_RANGE", "MegaEarthRange"), ("Sight", "MEGAEARTH_SIGHT", "MegaEarthSight"),
                                    ("Builders", "MEGAEARTH_BUILDERS", "MegaEarthBuilders"), ("Militia", "MEGAEARTH_MILITIA", "MegaEarthMilitia")):
        check('<Criteria id="%s">' % name in info and "<ConfigurationId>%s</ConfigurationId>" % config in info, name, "criteria missing")
        check('criteria="%s"' % name in info and "<File>Data/%s.sql</File>" % name in info, name, "action or file missing")
        check(info.count("<File>Data/%s.sql</File>" % name) == 2, name, "file not listed in Files")
        check("'%s'" % config in options and "'%s'" % parameter in options, name, "switch missing")
        for tag in re.findall(r"'(LOC_MEGAEARTH_\w+)'", [l for l in options.splitlines() if "'%s'" % config in l][0]):
            check("'%s'" % tag in texts, name, "text missing", tag)
        check('"%s"' % parameter in ticket, name, "not set by the launcher")
    unit_costs = re.search(r'id="MegaEarthRules_UnitCosts".*?<LoadOrder>(\d+)', info, re.S)
    upkeep = re.search(r'id="MegaEarthRules_Upkeep".*?<LoadOrder>(\d+)', info, re.S)
    check(int(unit_costs.group(1)) > int(upkeep.group(1)), "UnitCosts must load after Upkeep")


def main():
    for part in (check_unit_costs, check_amenities, check_charges, check_range_and_sight, check_militia, check_all_together, check_switches):
        part()
    print("\n%d checks, %d problems" % (checks, len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
