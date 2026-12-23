"""Puts resources at their real places, within the game's own terrain rules.

1. Every cluster of the places_*.py tables is placed around its real location. A tile that already
   suits the resource is always preferred; only when none is left is one tile changed slightly
   (a wood added, a hill flattened), and every such change is reported.
2. Then each leader's True Start Location is checked: two kinds of luxuries, horses, iron and a few
   bonus resources within reach, taken from whatever is really produced nearest to it.
"""
import collections
import random

from . import geo, nature, places_bonus, places_luxury, places_strategic, starts

PLACES = {**places_strategic.PLACES, **places_luxury.PLACES, **places_bonus.PLACES}

# Not in lakes (the game's LakeEligible column), and only right at the shore (AdjacentToLand).
SEA_ONLY = {"RESOURCE_WHALES"}
SHORE_ONLY = {"RESOURCE_AMBER"}
LAKE_SIZE = 9
TROPICS = 26

# What each start must have: resource or class, how many, within how many tiles
START_STRATEGICS = (("RESOURCE_HORSES", 6), ("RESOURCE_IRON", 6))
START_LUXURIES, LUXURY_RANGE = 2, 4
START_BONUSES, BONUS_RANGE = 4, 3


def water_bodies(plots, grid):
    """For each water tile: the size of its water body and the distance to the nearest land."""
    size, seen = {}, set()
    for start, p in plots.items():
        if not p.is_water or start in seen:
            continue
        body, stack = [start], [start]
        seen.add(start)
        while stack:
            for _, n in grid.neighbors(*stack.pop()):
                if n not in seen and plots[n].is_water:
                    seen.add(n)
                    body.append(n)
                    stack.append(n)
        for tile in body:
            size[tile] = len(body)
    distance = {t: 0 for t, p in plots.items() if not p.is_water}
    queue = collections.deque(sorted(distance))
    while queue:
        tile = queue.popleft()
        for _, n in grid.neighbors(*tile):
            if n not in distance:
                distance[n] = distance[tile] + 1
                queue.append(n)
    return size, distance


class Placer:
    def __init__(self, plots, grid, rules, projection=None, seed=20261216):
        self.plots, self.grid, self.rules = plots, grid, rules
        self.projection = projection or geo.Projection()
        self.rng = random.Random(seed)
        self.water_size, self.land_distance = water_bodies(plots, grid)
        self.starts = nature.start_tiles()
        self.centers = [(r, name, self.projection.tile(grid, lat, lon), lat, count, radius)
                        for r, rows in PLACES.items() for name, lat, lon, count, radius in rows]
        self.adapted, self.short = [], []

    # --- where a resource may go -------------------------------------------------------------
    def free(self, tile):
        p = self.plots[tile]
        return not (p.resource or p.wonder or p.is_mountain or tile in self.starts
                    or p.feature in ("FEATURE_VOLCANO", "FEATURE_GEOTHERMAL_FISSURE", "FEATURE_ICE", "FEATURE_OASIS"))

    def natural(self, resource, tile):
        p = self.plots[tile]
        if not self.free(tile) or not self.rules.allows(resource, p.terrain, p.feature):
            return False
        if p.is_water:
            if self.land_distance[tile] > (1 if resource in SHORE_ONLY else 3):
                return False
            if resource in SEA_ONLY and self.water_size[tile] <= LAKE_SIZE:
                return False
        return True

    def change(self, resource, tile, lat):
        """The smallest change that would let a resource exist on a land tile: (cost, terrain, feature)."""
        p = self.plots[tile]
        if not self.free(tile) or p.is_water:
            return None
        fixed = bool(p.feature) and p.feature.startswith("FEATURE_FLOODPLAINS")
        base, hills = p.base_terrain, p.is_hills
        terrains = [(0, p.terrain)]
        if not fixed:
            terrains.append((2.0, base if hills else base + "_HILLS"))
            for other, cost in {"TERRAIN_GRASS": (("TERRAIN_PLAINS", 2.0), ("TERRAIN_TUNDRA", 4.0)),
                                "TERRAIN_PLAINS": (("TERRAIN_GRASS", 2.0), ("TERRAIN_DESERT", 2.5), ("TERRAIN_TUNDRA", 3.5)),
                                "TERRAIN_DESERT": (("TERRAIN_PLAINS", 2.5),),
                                "TERRAIN_TUNDRA": (("TERRAIN_PLAINS", 3.0), ("TERRAIN_GRASS", 3.5)),
                                "TERRAIN_SNOW": (("TERRAIN_TUNDRA", 2.5),)}[base]:
                terrains.append((cost, other + ("_HILLS" if hills else "")))
                terrains.append((cost + 2.0, other + ("" if hills else "_HILLS")))
        features = [(0, p.feature)]
        if not fixed:
            if p.feature:
                features.append((1.0, None))
            for other, cost in (("FEATURE_FOREST", 1.2), ("FEATURE_JUNGLE", 1.2), ("FEATURE_MARSH", 1.5)):
                if other != p.feature and (other != "FEATURE_JUNGLE" or abs(lat) <= TROPICS):
                    features.append((cost + (0.4 if p.feature else 0), other))
        best = None
        for terrain_cost, terrain in terrains:
            for feature_cost, feature in features:
                if feature and terrain not in self.rules.feature_terrains[feature]:
                    continue
                if not self.rules.allows(resource, terrain, feature):
                    continue
                option = (terrain_cost + feature_cost, terrain, feature)
                if best is None or option[0] < best[0]:
                    best = option
        return best

    def crowding(self, resource, tile):
        score = 0
        for _, n in self.grid.neighbors(*tile):
            other = self.plots[n].resource
            if other:
                score += 3 if other == resource else 0.7
        if self.plots[tile].is_water:
            score += 0.8 * (self.land_distance[tile] - 1)
        return score

    def put(self, resource, tile, why, change=None):
        p = self.plots[tile]
        if change:
            self.adapted.append((why, resource, tile, (p.terrain, p.feature), change[1:]))
            p.terrain, p.feature = change[1], change[2]
        p.resource = resource
        p.resource_count = 1

    def place(self, resource, center, count, radius, lat, why, inner=0, spread=1.5):
        """Puts `count` copies near a tile and returns how many found room."""
        grid, placed = self.grid, 0
        sea = self.sea_resource(resource)
        for reach, adapt in ((radius, False), (radius + 2, False), (radius, True), (radius + 2, True)):
            if placed >= count:
                break
            if adapt and sea:
                break
            options = []
            for tile in grid.within(*center, reach):
                distance = grid.distance(center, tile)
                if distance < inner:
                    continue
                if not adapt:
                    if self.natural(resource, tile):
                        options.append([distance + self.rng.random() * spread, tile, None])
                else:
                    change = self.change(resource, tile, lat)
                    if change:
                        options.append([distance + 2 * change[0] + self.rng.random(), tile, change])
            while options and placed < count:
                best = min(options, key=lambda o: (o[0] + self.crowding(resource, o[1]), o[1]))
                options.remove(best)
                self.put(resource, best[1], why, best[2])
                placed += 1
        return placed

    def sea_resource(self, resource):
        return (self.rules.resource_terrains[resource] <= {"TERRAIN_COAST"}
                and not self.rules.resource_features[resource] - {"FEATURE_REEF"})

    # --- the two passes ----------------------------------------------------------------------
    def place_all(self):
        """Clusters with the least room go first, so that a common resource cannot crowd them out."""
        def room(item):
            resource, _name, center, _lat, count, radius = item
            return sum(self.natural(resource, t) for t in self.grid.within(*center, radius)) / count

        for resource, name, center, lat, count, radius in sorted(self.centers, key=lambda c: (room(c), c[0], c[1])):
            placed = self.place(resource, center, count, radius, lat, name)
            if placed < count:
                self.short.append((resource, name, center, placed, count))

    def nearest(self, tile, resource_class, exclude):
        """Resources of a class, the one really produced closest to a tile first."""
        best = {}
        for resource, _name, center, lat, _count, _radius in self.centers:
            if self.rules.resource_class[resource] == resource_class and resource not in exclude:
                distance = self.grid.distance(tile, center)
                if resource not in best or distance < best[resource][0]:
                    best[resource] = (distance, lat)
        return sorted((d, r, lat) for r, (d, lat) in best.items())

    def around(self, tile, radius, resource_class=None):
        found = collections.Counter()
        for t in self.grid.within(*tile, radius):
            r = self.plots[t].resource
            if r and (resource_class is None or self.rules.resource_class[r] == resource_class):
                found[r] += 1
        return found

    def fit_starts(self, majors=None, strategics=START_STRATEGICS):
        report = {}
        for leader, (x, y, place) in sorted((majors or starts.MAJORS).items()):
            tile = (x, y)
            if self.plots[tile].is_water:
                continue  # Kupe settles wherever he lands
            added = []
            have = self.around(tile, LUXURY_RANGE, "RESOURCECLASS_LUXURY")
            for _d, resource, lat in self.nearest(tile, "RESOURCECLASS_LUXURY", have):
                if len(have) >= START_LUXURIES:
                    break
                if self.place(resource, tile, 1, LUXURY_RANGE - 2, lat, place, inner=1):
                    have[resource] += 1
                    added.append(resource)
            for resource, reach in strategics:
                if not self.around(tile, reach)[resource] and self.place(resource, tile, 1, reach - 2, 0, place, inner=2):
                    added.append(resource)
            have = self.around(tile, BONUS_RANGE, "RESOURCECLASS_BONUS")
            for _d, resource, lat in self.nearest(tile, "RESOURCECLASS_BONUS", {r for r, n in have.items() if n > 1}):
                if sum(have.values()) >= START_BONUSES:
                    break
                if self.place(resource, tile, 1, BONUS_RANGE - 2, lat, place, inner=1):
                    have[resource] += 1
                    added.append(resource)
            report[leader] = added
        return report


def check(plots, rules):
    """Every resource that breaks the game's rules (there must be none)."""
    wrong = []
    for tile, p in sorted(plots.items()):
        if p.resource and (p.wonder or p.is_mountain or not rules.allows(p.resource, p.terrain, p.feature)):
            wrong.append((tile, p.resource, p.terrain, p.feature, p.wonder))
    return wrong


def apply(plots, grid, rules, projection=None):
    for p in plots.values():
        p.resource = None
    placer = Placer(plots, grid, rules, projection)
    unknown = [r for r in PLACES if r not in rules.resource_class]
    if unknown:
        raise RuntimeError("Not in the game: %s" % unknown)
    placer.place_all()
    added = placer.fit_starts()
    wrong = check(plots, rules)
    if wrong:
        raise RuntimeError("%d resources break the terrain rules, for example %s" % (len(wrong), wrong[:3]))
    return {"short": placer.short, "adapted": placer.adapted, "starts": added, "placer": placer}
