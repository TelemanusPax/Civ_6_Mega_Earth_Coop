"""Resources of the larger map: the same real places as on the first map, with more deposits for the larger land.

Rules for strategic resources:
  * every deposit lies at most three tiles from a coastline (a coast is a body of 10 or more water tiles, what the game
    calls a sea); a deposit whose real place is further inland moves to the nearest coast of the same land;
  * Europe gets a quarter more, because its civilizations stand so close together;
  * a deposit that moved more than FAR tiles counts half, so that the coasts around Central Asia are not paved with them;
  * every civilization finds two deposits of each of the seven kinds (one of aluminum and uranium) within reach of its
    capital (REACH), or, when its capital lies far inland, on the coast nearest to it.
"""
import collections

from . import continents, larger, starts_larger
from .resources import LAKE_SIZE, Placer, check, PLACES

STRATEGIC = "RESOURCECLASS_STRATEGIC"
COAST = 3
LAND_GROWTH = 13750 / 10956
EUROPE = 1.25
FAR = 8
ONE_IS_ENOUGH = ("RESOURCE_ALUMINUM", "RESOURCE_URANIUM")
# kind of resource: how far from the capital one must be
REACH = {"RESOURCE_HORSES": 7, "RESOURCE_IRON": 7, "RESOURCE_NITER": 8, "RESOURCE_COAL": 8, "RESOURCE_OIL": 10,
         "RESOURCE_ALUMINUM": 10, "RESOURCE_URANIUM": 11}


def distance_from_coast(plots, grid, water_size):
    """Steps from the nearest sea tile, or for water from the nearest land."""
    out = {t: 0 for t, p in plots.items() if p.is_water and water_size[t] > LAKE_SIZE}
    sea, queue = set(out), collections.deque(sorted(out))
    while queue:
        t = queue.popleft()
        for _, n in grid.neighbors(*t):
            if n not in out:
                out[n] = out[t] + 1
                queue.append(n)
    return out, sea


class LargerPlacer(Placer):
    def __init__(self, plots, grid, rules, projection, seed=20261222):
        super().__init__(plots, grid, rules, projection, seed)
        self.starts = larger.start_tiles()
        self.coast, self.sea = distance_from_coast(plots, grid, self.water_size)
        self.moved = []
        self.centers = []
        for resource, rows in PLACES.items():
            strategic, left = rules.resource_class[resource] == STRATEGIC, 0.5
            for name, lat, lon, count, radius in sorted(rows, key=lambda r: (r[2], r[1])):
                center = projection.tile(grid, lat, lon)
                want = count * LAND_GROWTH
                if strategic and self.continent(center) == continents.EUROPE:
                    want *= EUROPE
                if strategic:
                    real = center
                    center, radius = self.towards_coast(resource, name, center, radius)
                    if grid.distance(real, center) > FAR:
                        want /= 2
                left += want
                number, left = int(left), left - int(left)
                if number:
                    self.centers.append((resource, name, center, lat, number, radius))

    def continent(self, tile):
        for t in self.grid.within(*tile, 6):
            if self.plots[t].continent:
                return self.plots[t].continent

    def towards_coast(self, resource, name, center, radius):
        if self.coast.get(center, 99) <= COAST:
            return center, radius
        home = self.continent(center)
        for t in self.grid.within(*center, 60):
            p = self.plots[t]
            if self.coast.get(t, 99) <= COAST - 1 and not p.is_water and not p.is_mountain and p.continent == home:
                distance = self.grid.distance(center, t)
                if distance > radius:
                    self.moved.append((resource, name, center, t, distance))
                return t, max(radius, 4)
        raise RuntimeError("no coast for %s" % name)

    def ok(self, resource, tile):
        """The three-tile rule, for strategic resources only."""
        if self.rules.resource_class[resource] != STRATEGIC:
            return True
        return self.land_distance[tile] <= COAST if tile in self.sea else self.coast.get(tile, 99) <= COAST

    def natural(self, resource, tile):
        return self.ok(resource, tile) and super().natural(resource, tile)

    def change(self, resource, tile, lat):
        return super().change(resource, tile, lat) if self.ok(resource, tile) else None

    def fit_strategics(self):
        added = collections.defaultdict(list)
        for leader, (x, y, _place) in sorted(starts_larger.MAJORS.items()):
            tile = (x, y)
            shore = min((self.grid.distance(tile, t) for t in self.grid.within(x, y, 30)
                         if self.coast.get(t, 99) <= COAST and not self.plots[t].is_water), default=0)
            for resource, reach in REACH.items():
                needs = [max(reach, shore + 3)]
                if resource not in ONE_IS_ENOUGH:
                    needs.append(max(reach, shore) + 4)
                for number, limit in enumerate(needs, 1):
                    have = sum(self.plots[t].resource == resource for t in self.grid.within(x, y, limit))
                    if have >= number:
                        continue
                    for spot in self.grid.within(x, y, limit):
                        if (self.grid.distance(tile, spot) < 2 or self.plots[spot].is_water or not self.ok(resource, spot)
                                or self.continent(spot) != self.continent(tile)
                                or any(self.plots[t].resource == resource for t in self.grid.within(*spot, 2))):
                            continue
                        if self.place(resource, spot, 1, 0, 0, "start of " + leader):
                            added[leader].append(resource)
                            break
        return dict(added)


def apply(plots, grid, rules, projection):
    placer = LargerPlacer(plots, grid, rules, projection)
    placer.place_all()
    added = placer.fit_strategics()
    helped = placer.fit_starts(starts_larger.MAJORS, strategics=())
    wrong = check(plots, rules)
    if wrong:
        raise RuntimeError("%d resources break the terrain rules, for example %s" % (len(wrong), wrong[:3]))
    return {"short": placer.short, "adapted": placer.adapted, "moved": placer.moved, "starts": added, "helped": helped, "placer": placer}


def far_from_coast(plots, grid, rules):
    """Strategic deposits that break the three-tile rule (there must be none), counted afresh from the finished map."""
    size, land = {}, None
    from .resources import water_bodies
    size, land = water_bodies(plots, grid)
    coast, sea = distance_from_coast(plots, grid, size)
    return [(t, p.resource) for t, p in plots.items() if p.resource and rules.resource_class[p.resource] == STRATEGIC
            and (land[t] if t in sea else coast.get(t, 99)) > COAST]
