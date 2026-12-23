"""Brainstorm: score the MegaEarth map for 35 custom civ start locations."""
import os, sqlite3, sys, json, heapq, math
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from mapbuilder import geo

MAP = os.path.join(ROOT, "mods", "MegaEarthMap", "Maps", "MegaEarth.Civ6Map")
W, H = 230, 116
db = sqlite3.connect(MAP)
terrain = {}; cont = {}
for i, t, c, imp in db.execute("select ID,TerrainType,ContinentType,IsImpassable from Plots"):
    terrain[(i % W, i // W)] = t; cont[(i % W, i // W)] = c
feature = {(i % W, i // W): f for i, f in db.execute("select ID,FeatureType from PlotFeatures")}
res = {(i % W, i // W): r for i, r, n in db.execute("select ID,ResourceType,ResourceCount from PlotResources")}
riv = {}
for i, ne, w, nw, *_ in db.execute("select * from PlotRivers"):
    riv[(i % W, i // W)] = (ne, w, nw)


def nbrs(x, y):
    o = y & 1
    out = [(x + 1, y), (x - 1, y), (x + o, y + 1), (x - 1 + o, y + 1), (x + o, y - 1), (x - 1 + o, y - 1)]
    return [(a % W, b) for a, b in out if 0 <= b < H]


def cube(x, y):
    q = x - (y - (y & 1)) // 2
    return q, y


def dist(a, b):
    best = 99999
    for dx in (-W, 0, W):
        q1, r1 = cube(a[0] + dx, a[1]); q2, r2 = cube(*b)
        dq, dr = q1 - q2, r1 - r2
        best = min(best, (abs(dq) + abs(dr) + abs(dq + dr)) // 2)
    return best


def water(p): return terrain[p] in ("TERRAIN_COAST", "TERRAIN_OCEAN")
def mountain(p): return terrain[p].endswith("MOUNTAIN")


# river on any edge of a tile
has_river = set()
for (x, y), (ne, w, nw) in riv.items():
    if ne or w or nw:
        has_river.add((x, y))
    o = y & 1
    if w: has_river.add(((x - 1) % W, y))
    if nw and y + 1 < H: has_river.add(((x - 1 + o) % W, y + 1))
    if ne and y + 1 < H: has_river.add(((x + o) % W, y + 1))

STRATEGIC = ["RESOURCE_HORSES", "RESOURCE_IRON", "RESOURCE_NITER", "RESOURCE_COAL", "RESOURCE_OIL",
             "RESOURCE_ALUMINUM", "RESOURCE_URANIUM"]
LUX = {"RESOURCE_" + s for s in "WINE SILK SPICES INCENSE COTTON SUGAR TEA COFFEE COCOA TOBACCO CITRUS DYES IVORY FURS SILVER DIAMONDS JADE MARBLE PEARLS TRUFFLES OLIVES HONEY AMBER GYPSUM MERCURY SALT TURTLES WHALES".split()}
BASE = {"GRASS": (2, 0), "PLAINS": (1, 1), "DESERT": (0, 0), "TUNDRA": (1, 0), "SNOW": (0, 0)}


def yields(p):
    t = terrain[p]
    if water(p):
        f, pr = (1, 0)
        if res.get(p): f += 1
        return f + 0.3, pr  # gold/harbor value
    if mountain(p): return 0, 0
    base = t.split("_")[1]
    f, pr = BASE[base]
    if t.endswith("HILLS"): pr += 1
    ft = feature.get(p, "")
    if ft == "FEATURE_FOREST": pr += 1
    elif ft in ("FEATURE_JUNGLE", "FEATURE_MARSH"): f += 1
    elif "FLOODPLAINS" in ft: f += 1 if base != "DESERT" else 3
    elif ft == "FEATURE_OASIS": f += 3
    r = res.get(p)
    if r:
        f += 0.7; pr += 0.7
        if r in LUX: f += 0.5; pr += 0.5
    if p in has_river: f += 0.4
    return f, pr


def land_ok(p):
    return not water(p) and not mountain(p) and terrain[p] not in ("TERRAIN_SNOW", "TERRAIN_SNOW_HILLS")


def site_score(p):
    """value of a capital site: workable ring 3 + fresh water + coast"""
    if not land_ok(p): return -99
    seen = {p}; ring = [p]; tot = 0
    for _ in range(3):
        nxt = []
        for q in ring:
            for n in nbrs(*q):
                if n not in seen: seen.add(n); nxt.append(n)
        ring = nxt
    for q in seen:
        f, pr = yields(q)
        tot += f + pr * 1.2
    if p in has_river: tot += 6
    if any(water(n) for n in nbrs(*p)): tot += 4
    if terrain[p].endswith("HILLS"): tot += 2
    if terrain[p].startswith("TERRAIN_DESERT") or terrain[p].startswith("TERRAIN_TUNDRA"): tot -= 6
    return tot


def best_near(p, r):
    cands = [q for q in terrain if dist(p, q) <= r]
    return max(cands, key=lambda q: site_score(q) - 5 * dist(p, q))


proj = geo.Projection()


class G: width, height = W, H


def latlon(lat, lon):
    return proj.tile(G, lat, lon)


def territories(starts):
    """land tiles go to the start that reaches them cheapest; crossing water is expensive"""
    owner = {}; costs = {}
    pq = []
    for k, s in enumerate(starts):
        heapq.heappush(pq, (0, k, s))
    while pq:
        c, k, p = heapq.heappop(pq)
        if p in owner: continue
        owner[p] = k; costs[p] = c
        for n in nbrs(*p):
            if n in owner: continue
            if water(n): step = 2.5 if terrain[n] == "TERRAIN_COAST" else 5
            elif mountain(n): step = 3
            else: step = 1
            if c + step <= 40:
                heapq.heappush(pq, (c + step, k, n))
    return owner, costs


def report(civs):
    starts = [c["tile"] for c in civs]
    owner, costs = territories(starts)
    rows = []
    for k, c in enumerate(civs):
        mine = [p for p, o in owner.items() if o == k and not water(p)]
        near = [p for p in mine if costs[p] <= 14]
        good = sum(1 for p in near if land_ok(p) and sum(yields(p)) >= 2)
        strat = {s[9:]: sum(1 for p in near if res.get(p) == s) for s in STRATEGIC}
        lux = len({res[p] for p in near if res.get(p) in LUX})
        others = sorted((dist(c["tile"], o["tile"]), o["name"]) for o in civs if o is not c)
        rows.append(dict(name=c["name"], tile=c["tile"], site=round(site_score(c["tile"])), land=len(mine),
                         near=len(near), good=good, lux=lux, strat=strat, nearest=others[0]))
    return rows, owner


def load(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"): continue
        parts = [s.strip() for s in line.split("|")]
        name, region, where = parts[0], parts[1], parts[2]
        r = int(parts[3]) if len(parts) > 3 and parts[3] else 2
        if where.startswith("@"):
            x, y = map(int, where[1:].split(","))
            target = (x, y)
        else:
            lat, lon = map(float, where.split(","))
            target = latlon(lat, lon)
        out.append(dict(name=name, region=region, target=target, tile=best_near(target, r)))
    return out


if __name__ == "__main__":
    civs = load(sys.argv[1])
    rows, owner = report(civs)
    for r in sorted(rows, key=lambda r: r["near"]):
        s = r["strat"]
        print(f"{r['name']:<22} {str(r['tile']):<11} site {r['site']:>3} land {r['land']:>4} near {r['near']:>3} good {r['good']:>3} lux {r['lux']:>2} "
              f"H{s['HORSES']} I{s['IRON']} N{s['NITER']} C{s['COAL']} O{s['OIL']} A{s['ALUMINUM']} U{s['URANIUM']}  nearest {r['nearest'][0]} {r['nearest'][1]}")
    json.dump([dict(name=c["name"], region=c["region"], tile=c["tile"]) for c in civs],
              open(sys.argv[2] if len(sys.argv) > 2 else "starts.json", "w"), indent=1)
