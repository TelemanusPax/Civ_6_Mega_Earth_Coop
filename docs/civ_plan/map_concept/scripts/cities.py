"""Simulated settling: capitals first, then one city per civ and round; borders grow a ring per round up to 3."""
import heapq, functools
import civplan as C

MAX_CITIES = 8
TRAVEL = 12          # how far a settler goes from the nearest own city
HOME = 5             # preference for sites near the capital
MIN_VALUE = 60       # yields in the free tiles of a site, below this nobody settles
OCEAN_FROM_START = {"Maori"}


@functools.lru_cache(None)
def rings(p):
    """[centre], ring 1, ring 2, ring 3"""
    out = [(p,)]; seen = {p}
    for _ in range(3):
        nxt = []
        for q in out[-1]:
            for n in C.nbrs(*q):
                if n not in seen: seen.add(n); nxt.append(n)
        out.append(tuple(nxt))
    return out


@functools.lru_cache(None)
def disc(p): return tuple(q for r in rings(p) for q in r)


VAL = {p: C.yields(p)[0] + 1.2 * C.yields(p)[1] for p in C.terrain}
LAND = [p for p in C.terrain if C.land_ok(p)]
BONUS = {p: (6 if p in C.has_river else 0) + (4 if any(C.water(n) for n in C.nbrs(*p)) else 0) for p in LAND}


@functools.lru_cache(None)
def travel(p, ocean):
    cost = {p: 0}; pq = [(0, p)]; done = {}
    while pq:
        c, q = heapq.heappop(pq)
        if q in done: continue
        done[q] = c
        for n in C.nbrs(*q):
            t = C.terrain[n]
            if n in done or C.mountain(n) or C.feature.get(n) == "FEATURE_ICE": continue
            if t == "TERRAIN_OCEAN" and not ocean: continue
            k = c + (1 if not C.water(n) else 1.2)
            if k <= TRAVEL and k < cost.get(n, 99): cost[n] = k; heapq.heappush(pq, (k, n))
    return {q: c for q, c in done.items() if C.land_ok(q)}


def simulate(starts, max_cities=MAX_CITIES):
    """starts: {name: tile}. Returns {name: [cities in order]}, {tile: name}"""
    names = list(starts); owner = {}; cities = {n: [] for n in names}; blocked = set(); ages = []

    def grow():
        # every city adds one ring (up to 3); older cities first
        for r in (1, 2, 3):
            for e in ages:
                if e[2] == r - 1:
                    pass
        for e in list(ages):
            if e[2] < 3:
                e[2] += 1
                for q in rings(e[1])[e[2]]: owner.setdefault(q, e[0])

    def found(n, p):
        cities[n].append(p); owner[p] = n; blocked.update(disc(p)); ages.append([n, p, 0])

    for n in names: found(n, starts[n])
    grow()
    for rnd in range(1, max_cities):
        order = names if rnd % 2 else names[::-1]
        for n in order:
            reach = {}
            for c in cities[n]:
                for q, k in travel(c, n in OCEAN_FROM_START).items():
                    if k < reach.get(q, 99): reach[q] = k
            best = None
            cap = cities[n][0]
            for q, k in reach.items():
                if q in blocked or owner.get(q, n) != n: continue
                v = sum(VAL[t] for t in disc(q) if t not in owner)
                if v < MIN_VALUE: continue
                s = v + BONUS[q] - 2 * k - HOME * C.dist(q, cap)
                if best is None or s > best[0]: best = (s, q)
            if best:
                found(n, best[1])
                for q in rings(best[1])[1]: owner.setdefault(q, n)
                ages[-1][2] = 1
        grow()
    grow(); grow()
    return cities, owner


def table(starts, cities, owner):
    out = {}
    for n in starts:
        mine = [p for p, o in owner.items() if o == n]
        land = [p for p in mine if not C.water(p)]
        out[n] = dict(cities=len(cities[n]), tiles=len(mine), land=len(land), value=round(sum(VAL[p] for p in mine)),
                      capital=round(sum(VAL[p] for p in disc(starts[n]) if owner.get(p) == n)),
                      strat={s[9:]: sum(C.res.get(p) == s for p in mine) for s in C.STRATEGIC},
                      lux=len({C.res[p] for p in mine if C.res.get(p) in C.LUX}))
    return out


if __name__ == "__main__":
    import json, sys, time
    st = {c["name"]: tuple(c["tile"]) for c in json.load(open(sys.argv[1]))}
    t = time.time(); ci, ow = simulate(st); print("seconds", round(time.time() - t, 1))
    for n, r in sorted(table(st, ci, ow).items(), key=lambda kv: kv[1]["value"]):
        print(f"{n:<20}{str(st[n]):<11} cities {r['cities']} tiles {r['tiles']:>3} land {r['land']:>3} value {r['value']:>4} capital {r['capital']:>3} lux {r['lux']:>2} " + " ".join(k[0] + str(v) for k, v in r["strat"].items()))
