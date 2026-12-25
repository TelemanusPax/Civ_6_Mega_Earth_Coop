"""Reads roster_1..3.txt: every civilization's version of the 23 Renaissance to Modern units, and its two special ones.
The lists also hold seven Atomic units (MG SO HE DD CR FI BM). They are left out: from the Atomic era on every civilization uses the game's own units."""
import collections, functools, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "ref")                                 # the reference pictures, CIV_SLOT.jpg; authors and licences in ref/CREDITS.md
# key: (standard unit's name, era, the game's unit)
SLOTS = collections.OrderedDict([
    ("SC", ("Scout", "All eras", "UNIT_SCOUT")),
    ("MM", ("Musketman", "Renaissance", "UNIT_MUSKETMAN")), ("PS", ("Pike and Shot", "Renaissance", "UNIT_PIKE_AND_SHOT")),
    ("BO", ("Bombard", "Renaissance", "UNIT_BOMBARD")), ("CA", ("Caravel", "Renaissance", "UNIT_CARAVEL")),
    ("FR", ("Frigate", "Renaissance", "UNIT_FRIGATE")), ("PR", ("Privateer", "Renaissance", "UNIT_PRIVATEER")),
    ("M1", ("Militia", "Renaissance", "UNIT_MEGAEARTH_MILITIA_RENAISSANCE")),
    ("LI", ("Line Infantry", "Industrial", "UNIT_LINE_INFANTRY")), ("CV", ("Cavalry", "Industrial", "UNIT_CAVALRY")),
    ("CU", ("Cuirassier", "Industrial", "UNIT_CUIRASSIER")), ("FC", ("Field Cannon", "Industrial", "UNIT_FIELD_CANNON")),
    ("RA", ("Ranger", "Industrial", "UNIT_RANGER")), ("IR", ("Ironclad", "Industrial", "UNIT_IRONCLAD")),
    ("M2", ("Militia", "Industrial", "UNIT_MEGAEARTH_MILITIA_INDUSTRIAL")),
    ("IN", ("Infantry", "Modern", "UNIT_INFANTRY")), ("AT", ("AT Crew", "Modern", "UNIT_AT_CREW")),
    ("TK", ("Tank", "Modern", "UNIT_TANK")), ("AR", ("Artillery", "Modern", "UNIT_ARTILLERY")),
    ("BB", ("Battleship", "Modern", "UNIT_BATTLESHIP")), ("SU", ("Submarine", "Modern", "UNIT_SUBMARINE")),
    ("BI", ("Biplane", "Modern", "UNIT_BIPLANE")), ("M3", ("Militia", "Modern", "UNIT_MEGAEARTH_MILITIA_MODERN"))])
Unit = collections.namedtuple("Unit", "civ slot special name kind searches build years why buff")


def units():
    out, civ = [], None
    for f in ("roster_1.txt", "roster_2.txt", "roster_3.txt"):
        for n, line in enumerate(open(os.path.join(HERE, f), encoding="utf-8"), 1):
            line = line.strip()
            if not line or line.startswith("# "):
                continue
            if line[0] == "#":
                civ = line[1:]
                continue
            p = line.split(";")
            if p[0].strip("*") not in SLOTS:
                continue
            special = p[0][0] == "*"
            assert len(p) == (8 if special else 5), "%s:%d has %d parts: %s" % (f, n, len(p), line[:80])
            p += [""] * (8 - len(p))
            out.append(Unit(civ, p[0].strip("*"), special, p[1], p[2], [s.strip() for s in p[3].split(" / ")], *p[4:]))
    return out


@functools.lru_cache(None)
def facts():
    """{CIV_SLOT: all that is known about the unit}: name, years, what to build, whether it is real (kind) or special, its reference picture and what that shows instead (stand_in)"""
    load = lambda f: json.load(open(os.path.join(HERE, f), encoding="utf-8"))
    picks, credits, out = load("picks.json"), load("credits.json"), {}
    for u in units():
        k, s = u.civ + "_" + u.slot, SLOTS[u.slot]
        d = out[k] = dict(civ=u.civ, slot=u.slot, standard=s[0], era=s[1], game=s[2], special=u.special, name=u.name, kind=dict(r="real", h="later heir", w="what-if", g="already in the game").get(u.kind, u.kind),
                          build=u.build, years=u.years, why=u.why, buff=u.buff, picture=k + ".jpg" if os.path.exists(os.path.join(REF, k + ".jpg")) else None)
        if k in picks:
            c = credits.get(picks[k]["title"]) or {}
            d.update(title=picks[k]["title"], by=c.get("by", ""), date=c.get("date", ""), stand_in=picks[k].get("stand", ""))
    return out


if __name__ == "__main__":
    us = units()
    by = collections.OrderedDict()
    for u in us:
        by.setdefault(u.civ, []).append(u)
    for c, r in by.items():
        if [u.slot for u in r] != list(SLOTS) or sum(u.special for u in r) != 2:
            print("PROBLEM", c, set(SLOTS) - {u.slot for u in r}, len(r), sum(u.special for u in r))
    print(len(by), "civs,", len(us), "units,", collections.Counter(u.kind for u in us), sum(u.special for u in us), "specials")
