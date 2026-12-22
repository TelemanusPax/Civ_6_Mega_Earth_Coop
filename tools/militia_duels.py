"""Militia duels: what each militia does against the units of its era, measured with the game's own combat preview.

  python tools/militia_duels.py <attacker player> <defender player>

Needs a game started by tools/dev_run.py with the test mod, with a human player on their turn (the units are placed
by the gameplay side). Puts each pair of units side by side on open flat land with no other unit near (no flanking or
support), full health, no promotions, asks CombatManager.SimulateAttackVersus for both directions (the numbers the
game shows before an attack), then removes the units. The two players should be at war and have no leader or
civilization bonus in combat, so that only the units count.
"""
import json
import re
import sys

import dev_cmd

# era: (militia, [opponents]); the militia meets the melee unit before it, the melee unit of its era, and the
# era's other land units
ERAS = [
    ("CLASSICAL", ["UNIT_WARRIOR", "UNIT_SWORDSMAN", "UNIT_SPEARMAN", "UNIT_HORSEMAN", "UNIT_ARCHER"]),
    ("MEDIEVAL", ["UNIT_SWORDSMAN", "UNIT_MAN_AT_ARMS", "UNIT_PIKEMAN", "UNIT_KNIGHT", "UNIT_CROSSBOWMAN"]),
    ("RENAISSANCE", ["UNIT_MAN_AT_ARMS", "UNIT_MUSKETMAN", "UNIT_PIKE_AND_SHOT", "UNIT_KNIGHT", "UNIT_CROSSBOWMAN"]),
    ("INDUSTRIAL", ["UNIT_MUSKETMAN", "UNIT_LINE_INFANTRY", "UNIT_PIKE_AND_SHOT", "UNIT_CUIRASSIER", "UNIT_CAVALRY", "UNIT_FIELD_CANNON"]),
    ("MODERN", ["UNIT_LINE_INFANTRY", "UNIT_INFANTRY", "UNIT_AT_CREW", "UNIT_CAVALRY", "UNIT_MACHINE_GUN", "UNIT_TANK"]),
    ("INFORMATION", ["UNIT_INFANTRY", "UNIT_MECHANIZED_INFANTRY", "UNIT_MODERN_AT", "UNIT_MODERN_ARMOR", "UNIT_MACHINE_GUN"]),
]

SPAWN = r"""
local A, B = %d, %d
local list = %s
local function free(p)
  return p ~= nil and not p:IsWater() and not p:IsMountain() and not p:IsImpassable() and not p:IsHills()
    and p:GetFeatureType() == -1 and not p:IsRiver() and not p:IsCity() and p:GetDistrictType() == -1
    and p:GetUnitCount() == 0 and p:GetResourceType() == -1
end
local function quiet(p)
  for d = 0, DirectionTypes.NUM_DIRECTION_TYPES - 1 do
    local q = Map.GetAdjacentPlot(p:GetX(), p:GetY(), d)
    if q == nil or q:GetUnitCount() > 0 or q:IsCity() then return false end
  end
  return true
end
local chosen, out = {}, {}
local function far(p)
  for _, c in ipairs(chosen) do
    if Map.GetPlotDistance(p:GetX(), p:GetY(), c:GetX(), c:GetY()) < 4 then return false end
  end
  return true
end
local w, h = Map.GetGridSize()
local i = 1
for y = 10, h - 10 do
  for x = 0, w - 1 do
    if i > #list then break end
    local a = Map.GetPlot(x, y)
    local b = Map.GetAdjacentPlot(x, y, DirectionTypes.DIRECTION_EAST)
    if free(a) and free(b) and quiet(a) and quiet(b) and far(a) and far(b) then
      table.insert(chosen, a); table.insert(chosen, b)
      local ua = UnitManager.InitUnit(A, list[i][1], a:GetX(), a:GetY())
      local ub = UnitManager.InitUnit(B, list[i][2], b:GetX(), b:GetY())
      local okA = ua ~= nil and ua:GetX() == a:GetX() and ua:GetY() == a:GetY()
      local okB = ub ~= nil and ub:GetX() == b:GetX() and ub:GetY() == b:GetY()
      if okA and okB then
        table.insert(out, ua:GetID() .. ":" .. ub:GetID() .. ":true")
        i = i + 1
      else  -- the game put a unit elsewhere (or nowhere): take it away and try the next tiles
        if ua ~= nil then UnitManager.Kill(ua, false) end
        if ub ~= nil then UnitManager.Kill(ub, false) end
      end
    end
  end
end
return table.concat(out, ",")
"""

SIMULATE = r"""
local A, B = %d, %d
local ids = %s
local P = CombatResultParameters
local function sim(att, def, kind)
  local r = CombatManager.SimulateAttackVersus(att:GetComponentID(), def:GetComponentID(), kind)
  if r == nil then return "nil" end
  local a, d = r[P.ATTACKER], r[P.DEFENDER]
  return string.format("%%d+%%d/%%d/%%d+%%d/%%d", a[P.COMBAT_STRENGTH], a[P.STRENGTH_MODIFIER], a[P.DAMAGE_TO],
    d[P.COMBAT_STRENGTH], d[P.STRENGTH_MODIFIER], d[P.DAMAGE_TO])
end
local out = {}
for _, pair in ipairs(ids) do
  local ua = Players[A]:GetUnits():FindID(pair[1])
  local ub = Players[B]:GetUnits():FindID(pair[2])
  if ua == nil or ub == nil then table.insert(out, "missing") else
    local rb = GameInfo.Units[ub:GetType()]
    local kindB = (rb.RangedCombat or 0) > 0 and CombatTypes.RANGED or CombatTypes.MELEE
    table.insert(out, sim(ua, ub, CombatTypes.MELEE) .. " " .. sim(ub, ua, kindB) .. " " .. (kindB == CombatTypes.RANGED and "R" or "M"))
  end
end
return table.concat(out, ",")
"""

REMOVE = r"""
local A, B = %d, %d
local ids = %s
local n = 0
for _, pair in ipairs(ids) do
  for k, owner in ipairs({A, B}) do
    local u = Players[owner]:GetUnits():FindID(pair[k])
    if u ~= nil then UnitManager.Kill(u, false); n = n + 1 end
  end
end
return n
"""


def lua_list(rows):
    return "{" + ",".join("{%s}" % ",".join(json.dumps(v) for v in row) for row in rows) + "}"


def result(output):
    m = re.search(r"\] = (.*)", output)
    if not m:
        raise SystemExit("no result:\n" + output)
    return m.group(1).strip()


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    matchups = [("UNIT_MEGAEARTH_MILITIA_" + era, other) for era, others in ERAS for other in others]
    spawned = result(dev_cmd.run("Gameplay", SPAWN % (a, b, lua_list(matchups)), 60)).split(",")
    ids = []
    for (militia, other), item in zip(matchups, spawned):
        ua, ub, ok = item.split(":")
        if ok != "true":
            print("could not place", militia, other, item)
        ids.append((int(ua), int(ub)))
    sims = result(dev_cmd.run("InGame", SIMULATE % (a, b, lua_list(ids)), 60)).split(",")
    removed = result(dev_cmd.run("Gameplay", REMOVE % (a, b, lua_list(ids)), 60))
    rows = []
    for (militia, other), sim in zip(matchups, sims):
        attack, defend, kind = sim.split(" ")
        # strength+modifier/damage to attacker/defender strength+modifier/damage to defender
        am = [int(v) for v in re.findall(r"-?\d+", attack)]
        dm = [int(v) for v in re.findall(r"-?\d+", defend)]
        rows.append({"militia": militia, "other": other, "attack": am, "defend": dm, "ranged": kind == "R"})
    json.dump(rows, open(sys.argv[3] if len(sys.argv) > 3 else "build/v3/duels.json", "w"), indent=1)
    print("removed", removed, "units")
    print("%-14s %-26s %-28s %-28s" % ("militia", "against", "militia attacks: deals/takes", "militia defends: deals/takes"))
    for r in rows:
        am, dm = r["attack"], r["defend"]
        # attack: [att str, att mod, dmg to att, def str, def mod, dmg to def]
        print("%-14s %-26s %3d+%-3d vs %3d+%-3d  %3d / %3d     %3d+%-3d vs %3d+%-3d  %3d / %3d%s" % (
            r["militia"].replace("UNIT_MEGAEARTH_MILITIA_", ""), r["other"].replace("UNIT_", ""),
            am[0], am[1], am[3], am[4], am[5], am[2],
            dm[3], dm[4], dm[0], dm[1], dm[2], dm[5], "  (ranged attack)" if r["ranged"] else ""))


if __name__ == "__main__":
    main()
