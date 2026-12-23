"""The larger map: 256x128 tiles, made from the same original map through warp.py.

Ground comes from the old tile under each new one. What would tear or thicken when it is stretched is drawn again:
mountain ranges as lines from peak to peak, rivers along the new tile edges, cliffs from the nearest old coast.
Natural wonders, volcanoes, springs, reefs and resources are then placed at their real places like on the first map.
"""
import collections
import heapq
import math
import random

import numpy as np

from . import continents, geo, nature, rivers, source, starts_larger, warp
from .hexgrid import E, NE, NW, SE, SW, W, Grid

WATER = ("TERRAIN_OCEAN", "TERRAIN_COAST")
CLIFFS = {E: "cliff_e", SE: "cliff_se", SW: "cliff_sw"}


class Projection:
    """Latitude and longitude to a tile of the larger map."""

    def __init__(self):
        self.first = geo.Projection()

    def tile(self, grid, lat, lon):
        return warp.tile_at_clamped(warp.forward([self.first.exact(lat, lon)])[0])


def start_tiles():
    return {(x, y) for table in (starts_larger.MAJORS, starts_larger.CITY_STATES) for x, y, _ in table.values()}


def ground(old, seed=3):
    """Terrain, feature and continent of every tile, without mountains, rivers and cliffs."""
    rng = random.Random(seed)
    under, plots = warp.old_tiles(), {}
    for (x, y), at in under.items():
        p = source.Plot(x, y)
        q = old[at] if at else None
        if q is None or q.is_water or q.continent == continents.ANTARCTICA:
            p.terrain = q.terrain if q is not None and q.is_water else "TERRAIN_OCEAN"
            p.feature = q.feature if q is not None and q.is_water else None
            if y < 4:
                p.feature = None       # open water all the way around the south
        else:
            # Inside land the ground comes from a slightly different place, so stretched rows do not repeat.
            other = old.get(((at[0] + rng.choice((-1, 0, 0, 1))) % warp.W0, at[1] + rng.choice((-1, 0, 0, 1))))
            if other is not None and not other.is_water and other.continent == q.continent:
                q = other
            p.terrain, p.feature = q.terrain, q.feature
            p.continent = old[at].continent
        if y == 0:
            p.terrain, p.feature, p.continent = "TERRAIN_OCEAN", "FEATURE_ICE", None
        plots[(x, y)] = p
    return plots, under


def coast(plots, grid, width=4):
    """Shallow water next to land; the old map's shallows stay up to `width` tiles out."""
    near = {t for t, p in plots.items() if not p.is_water}
    ring = set(near)
    for step in range(width):
        ring = {n for t in ring for _, n in grid.neighbors(*t)} - near
        near |= ring
        if step == 0:
            for t in ring:
                plots[t].terrain = "TERRAIN_COAST"
    for t, p in plots.items():
        if p.terrain == "TERRAIN_COAST" and t not in near:
            p.terrain = "TERRAIN_OCEAN"


def line(grid, a, b):
    """The tiles from a to b, both included."""
    out = [a]
    while out[-1] != b:
        out.append(min((n for _, n in grid.neighbors(*out[-1])), key=lambda n: (grid.distance(n, b), n)))
    return out


def mountains(old, old_grid, plots, grid):
    """Peaks at their new places, joined where they were neighbours, so ranges stay whole and passes stay open."""
    peaks = [t for t, p in old.items() if p.is_mountain and p.continent != continents.ANTARCTICA]
    at = {t: warp.new_tile(*t) for t in peaks}
    chosen = {}
    for t in peaks:
        chosen.setdefault(at[t], old[t].base_terrain)
        for d, n in old_grid.neighbors(*t):
            if d < 3 and n in at:
                for tile in line(grid, at[t], at[n]):
                    chosen.setdefault(tile, old[t].base_terrain)
    taken = start_tiles()
    around_starts = {n for t in taken for _, n in grid.neighbors(*t)}
    for t, p in plots.items():
        if p.is_water:
            continue
        if t in chosen and t not in taken and not (t in around_starts and not p.is_mountain):
            p.terrain, p.feature = chosen[t] + "_MOUNTAIN", None
        elif p.is_mountain:
            p.terrain = p.base_terrain + "_HILLS"
    for t in taken:                    # a capital stands on open ground
        p = plots[t]
        if p.is_mountain:
            p.terrain = p.base_terrain + "_HILLS"
        if p.feature:
            p.feature = None
    return len(chosen)


# ------------------------------------------------------------------------------------------------ rivers
ROW = math.sqrt(3) / 2                 # the height of a row in tile widths


def _plane(corner):
    return corner[0] / 2.0, corner[1] / 3.0 * ROW


def _edges(plots, grid):
    """All tile edges between two land tiles: corner -> [(other corner, tile, edge)]."""
    links = collections.defaultdict(list)
    for (x, y), p in plots.items():
        if p.is_water:
            continue
        for edge, (a, b, _ab, _ba) in rivers._EDGE.items():
            n = grid.neighbor(x, y, edge)
            if n is None or plots[n].is_water:
                continue
            ca, cb = rivers._corner(grid, x, y, a), rivers._corner(grid, x, y, b)
            links[ca].append((cb, (x, y), edge))
            links[cb].append((ca, (x, y), edge))
    return links


def _gap(grid, a, b):
    (ax, ay), (bx, by) = _plane(a), _plane(b)
    dx = abs(ax - bx) % grid.width
    return math.hypot(min(dx, grid.width - dx), ay - by)


def _new_corner(corner):
    """The plane position on the new map of a corner of the old one."""
    x, y = warp.forward([(corner[0] / 2.0, corner[1] / 3.0)])[0]
    return x, y


def _snap(position, grid, allowed):
    x, y = position
    row = int(round(y))
    best = None
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            tx, ty = int(round(x - .5 * ((row + dy) & 1))) + dx, row + dy
            if not 0 <= ty < grid.height:
                continue
            for offset in (rivers._N, rivers._NE, rivers._SE, rivers._S, rivers._SW, rivers._NW):
                c = rivers._corner(grid, tx, ty, offset)
                if c not in allowed:
                    continue
                gx, gy = _plane(c)
                ddx = abs(gx - x) % grid.width
                d = math.hypot(min(ddx, grid.width - ddx), gy - y * ROW)
                if best is None or (d, c) < best:
                    best = (d, c)
    return best[1] if best else None


def _route(grid, links, a, b, used, blocked):
    """The shortest way along tile edges; edges that already carry water of this river are cheap, blocked corners closed."""
    if a == b:
        return []
    best, back, queue = {a: 0.0}, {}, [(0.0, a)]
    limit = 6 * _gap(grid, a, b) + 8
    while queue:
        d, c = heapq.heappop(queue)
        if c == b:
            path = []
            while c != a:
                previous, tile, edge = back[c]
                path.append((previous, c, tile, edge))
                c = previous
            return path[::-1]
        if d > best[c] or d > limit:
            continue
        for other, tile, edge in links[c]:
            if other in blocked and other != b:
                continue
            cost = d + (0.25 if (tile, edge) in used else 1.0) + 0.02 * _gap(grid, other, b)
            if cost < best.get(other, 1e9):
                best[other], back[other] = cost, (c, tile, edge)
                heapq.heappush(queue, (cost, other))
    return None


def move_rivers(old, old_grid, plots, grid):
    links = _edges(plots, grid)
    wet_old, wet_new = rivers.water_corners(old, old_grid), rivers.water_corners(plots, grid)
    shore = {c for c in wet_new if links.get(c)}
    inland = {c for c in links if c not in wet_new}
    report = collections.Counter()
    owner = {}                                      # corner -> river system that already flows there
    for number, group in enumerate(sorted(rivers.systems(old, old_grid), key=len, reverse=True)):
        corners = sorted({c for e in group for c in e[2:4]})
        spots = dict(zip(corners, [tuple(p) for p in warp.forward([(c[0] / 2.0, c[1] / 3.0) for c in corners])]))
        at = {c: _snap(spots[c], grid, shore if c in wet_old else inland) for c in corners}
        blocked = {c for c, n in owner.items() if n != number} | wet_new
        used, tree = {}, collections.defaultdict(list)
        downstream = collections.Counter(e[2] for e in group)
        upstream = collections.Counter(e[3] for e in group)
        for _tile, _edge, up, down in group:
            a, b = at[up], at[down]
            if a is None or b is None or a == b:
                continue
            path = _route(grid, links, a, b, used, blocked)
            if path is None:
                report["breaks"] += 1
                continue
            for c0, c1, tile, edge in path:
                used[(tile, edge)] = (c0, c1)
        for (c0, c1) in used.values():
            tree[c0].append(c1)
            tree[c1].append(c0)
        # Where stretched courses run side by side they would close a ring: keep the shortest way to each mouth.
        mouths = [at[c] for c in corners if c in wet_old and at[c] in tree]
        if not mouths:
            ends = [at[c] for c in corners if not downstream[c] and at[c] in tree] or sorted(tree)[:1]
            mouths = ends[:1]
        parent, queue = {m: None for m in mouths}, collections.deque(sorted(set(mouths)))
        while queue:
            c = queue.popleft()
            for other in sorted(tree[c]):
                if other not in parent:
                    parent[other] = c
                    queue.append(other)
        keep = {at[c] for c in corners if not upstream[c]} | set(mouths)
        children = collections.Counter(v for v in parent.values() if v is not None)
        loose = [c for c in parent if not children[c] and c not in keep]
        while loose:                                # side arms that end nowhere
            c = loose.pop()
            up = parent.pop(c)
            if up is not None:
                children[up] -= 1
                if not children[up] and up not in keep:
                    loose.append(up)
        for (tile, edge), (c0, c1) in used.items():
            for up, down in ((c0, c1), (c1, c0)):
                if parent.get(up) == down:
                    a, b, ab, ba = rivers._EDGE[edge]
                    setattr(plots[tile], rivers._ATTR[edge], ab if rivers._corner(grid, *tile, a) == up else ba)
                    owner[up] = owner[down] = number
                    report["edges"] += 1
        report["systems"] += 1
    return dict(report)


def cliffs(old, old_grid, plots, grid):
    """A coast edge is a cliff where the nearest coast edge of the old map is one."""
    def coast_edges(some, g):
        for (x, y), p in some.items():
            for edge in CLIFFS:
                n = g.neighbor(x, y, edge)
                if n is not None and p.is_water != some[n].is_water:
                    step = {E: (.5, 0), SE: (.25, -.5), SW: (-.25, -.5)}[edge]
                    yield (x, y), edge, (x + .5 * (y & 1) + step[0], y + step[1])

    was = list(coast_edges(old, old_grid))
    spots = np.array([s for _, _, s in was])
    is_cliff = np.array([getattr(old[t], CLIFFS[e]) for t, e, _ in was])
    new = list(coast_edges(plots, grid))
    count = 0
    for (tile, edge, _), position in zip(new, warp.backward([s for _, _, s in new])):
        dx = np.abs(spots[:, 0] - position[0] % warp.W0)
        nearest = int(np.argmin(np.minimum(dx, warp.W0 - dx) ** 2 + (spots[:, 1] - position[1]) ** 2))
        if is_cliff[nearest]:
            setattr(plots[tile], CLIFFS[edge], True)
            count += 1
    return count


# ------------------------------------------------------------------------------------------------ wonders
def wonders(old, old_grid, plots, grid, rules):
    """Each wonder at its new place; it may move up to three tiles to keep the same land, water and distance to starts."""
    taken, out, occupied = start_tiles(), {}, set()
    near_start = {n for t in taken for n in grid.within(*t, 1)}
    for feature, (x, y, d, terrain, place) in nature.WONDERS.items():
        count = rules.wonders[feature]
        was = [old[t] for t in nature.wonder_tiles(old_grid, feature, (x, y), d, count)]
        shores = [sum(old[n].is_water for _, n in old_grid.neighbors(p.x, p.y)) for p in was]
        target, best = warp.new_tile(x, y), None
        for tile in grid.within(*target, 4):
            for turn in range(6):
                tiles = nature.wonder_tiles(grid, feature, tile, turn, count)
                if any(t is None or t in occupied or t in near_start for t in tiles):
                    continue
                if any(n in occupied for t in tiles for _, n in grid.neighbors(*t)):
                    continue
                score = grid.distance(target, tile) + (0 if turn == d else .4)
                for t, p, wet in zip(tiles, was, shores):
                    now = plots[t]
                    score += 6 * (now.is_water != p.is_water) + .5 * abs(wet - sum(plots[n].is_water for _, n in grid.neighbors(*t)))
                    score += 3 * bool(nature.on_river(plots, grid, *t))
                    if not terrain and now.terrain not in rules.feature_terrains[feature]:
                        score += 5
                if best is None or score < best[0]:
                    best = (score, tile, turn, tiles)
        if best is None:
            raise RuntimeError("no room for %s" % feature)
        _score, tile, turn, tiles = best
        occupied.update(tiles)
        out[feature] = (*tile, turn, terrain, place)
    return out


def make(rules):
    """The finished ground of the larger map, before resources: plots, grid, projection, report."""
    import civenv
    old_grid, grid = Grid(warp.W0, warp.H0), Grid(warp.W1, warp.H1)
    old = source.load(civenv.workshop_item(civenv.LARGEST_EARTH_WORKSHOP_ID))
    rivers.drop_water_edges(old, old_grid)
    rivers.orient(old, old_grid)
    continents.assign(old)
    plots, under = ground(old)
    coast(plots, grid)
    report = {"peaks": mountains(old, old_grid, plots, grid)}
    report["rivers"] = move_rivers(old, old_grid, plots, grid)
    report["river_edges_reversed"] = rivers.orient(plots, grid)
    for name, some, g in (("before", old, old_grid), ("after", plots, grid)):
        c = rivers.check(some, g)
        report["river_faults_" + name] = {k: len(v) for k, v in c.items()}
        report["river_edges_" + name] = sum(1 for _ in rivers.edges(some, g))
    projection = Projection()
    placed = wonders(old, old_grid, plots, grid, rules)
    report["nature"] = nature.apply(plots, grid, rules, projection, wonders=placed, taken=start_tiles())
    coast(plots, grid)
    report["cliffs"] = cliffs(old, old_grid, plots, grid)
    return plots, grid, projection, report, (old, old_grid, under)
