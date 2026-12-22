"""Sums up an AI experiment (test/MegaEarthTest/Scripts/MegaEarthExperiment.lua) from a Lua.log.

  python tools/exp_report.py [Lua.log]

For starved and rich AI players: the units they got (built, bought or upgraded), and how often each kind
of thing was in their cities' production on a turn ("city-turns").
"""
import collections
import os
import re
import sys

log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["LOCALAPPDATA"], "Firaxis Games",
                                                         "Sid Meier's Civilization VI", "Logs", "Lua.log")
text = open(log, encoding="utf-8", errors="replace").read()
starved = set()
m = re.search(r"\[EXP\] starved ([\d ]*)", text)
if m:
    starved = {int(x) for x in m.group(1).split()}
start = text.find("[EXP] starved")
body = text[start:]
side = lambda p: "starved" if p in starved else "rich"

new = {"starved": collections.Counter(), "rich": collections.Counter()}
for t, p, unit, formation in re.findall(r"\[EXP\] new turn (\d+) p(\d+) (\S+) (\S+)", body):
    if formation in ("FORMATION_CLASS_LAND_COMBAT", "FORMATION_CLASS_NAVAL", "FORMATION_CLASS_AIR", "FORMATION_CLASS_SUPPORT"):
        new[side(int(p))][unit] += 1

queue = {"starved": collections.Counter(), "rich": collections.Counter()}
turns = set()
for t, p, items in re.findall(r"\[EXP\] queue turn (\d+) p(\d+): (.*)", body):
    turns.add(int(t))
    for name, n in re.findall(r"(\S+)=(\d+)", items):
        queue[side(int(p))][name] += int(n)

print("starved players:", sorted(starved), " turns logged:", (min(turns), max(turns)) if turns else None)
for s in ("starved", "rich"):
    print("\n== %s: military units gained ==" % s)
    for unit, n in new[s].most_common():
        print("  %4d %s" % (n, unit))
    total = sum(queue[s].values())
    units = sum(n for k, n in queue[s].items() if k.startswith("UNIT_"))
    print("== %s: city-turns %d, of them on units %d (%.0f%%) ==" % (s, total, units, 100.0 * units / max(total, 1)))
    for name, n in queue[s].most_common():
        if name.startswith("UNIT_"):
            print("  %4d %s" % (n, name))
armies = re.findall(r"\[EXP\] army turn (\d+) p(\d+) (\w+) cities (\d+): (.*)", body)
if armies:
    last = max(int(a[0]) for a in armies)
    print("\n== armies at turn %d ==" % last)
    for t, p, s, c, army in armies:
        if int(t) == last:
            print("  p%-3s %-7s cities %-3s %s" % (p, s, c, army))

# Fights ("Fights": true): every combat between two land units.
FIGHT = re.compile(r"\[EXP\] fight turn (\d+) (\w+) p(\d+) (\S+) (\d+)>(\d+) vs (\w+) p(\d+) (\S+) (\d+)>(\d+) (\w+) (\S+)")
fights = FIGHT.findall(body)
if fights:
    short = lambda u: u.replace("UNIT_MEGAEARTH_MILITIA_", "MILITIA_").replace("UNIT_", "")
    stats = collections.defaultdict(lambda: collections.Counter())
    for (t, sa, pa, ua, a0, a1, sd, pd, ud, d0, d1, kind, tile) in fights:
        a0, a1, d0, d1 = int(a0), int(a1), int(d0), int(d1)
        for unit, role, dealt, taken, died, killed in ((ua, "attack", d1 - d0, a1 - a0, a1 >= 100, d1 >= 100),
                                                       (ud, "defend", a1 - a0, d1 - d0, d1 >= 100, a1 >= 100)):
            c = stats[(short(unit), role)]
            c["fights"] += 1
            c["dealt"] += dealt
            c["taken"] += taken
            c["died"] += died
            c["killed"] += killed
    print("\n== fights between land units: %d ==" % len(fights))
    print("  %-26s %-7s %6s %7s %7s %6s %6s" % ("unit", "role", "fights", "dealt", "taken", "kills", "died"))
    for (unit, role), c in sorted(stats.items(), key=lambda kv: (-kv[1]["fights"])):
        if c["fights"] >= 8 or "MILITIA" in unit:
            print("  %-26s %-7s %6d %7.1f %7.1f %6d %6d" % (unit, role, c["fights"], c["dealt"] / c["fights"],
                                                          c["taken"] / c["fights"], c["killed"], c["died"]))
    print("\n== every fight with a militia ==")
    for (t, sa, pa, ua, a0, a1, sd, pd, ud, d0, d1, kind, tile) in fights:
        if "MILITIA" in ua or "MILITIA" in ud:
            print("  t%s %-7s %-22s %3s>%-3s vs %-7s %-22s %3s>%-3s %-6s %s" % (t, sa, short(ua), a0, a1, sd, short(ud), d0, d1, kind, tile))
