"""Natural wonders, volcanoes, hot springs, reefs and floodplains at their real places.

The original map has none of the things that Rise and Fall and Gathering Storm added. Wonders that
the original mod placed keep its position unless the current game needs another shape there.
"""
import collections
import random

from . import geo, rivers, starts
from .hexgrid import E, NE, NW, SE, SW, W

LAND, WATER, MOUNTAIN, KEEP = "land", "water", "mountain", None

# feature: (x, y, direction, terrain of the covered tiles, place)
# Covered tiles follow from the direction d and the shape the game uses for that wonder:
#   2 tiles: the tile itself and its neighbour d          3 tiles: also neighbour d+1 (a triangle)
#   4 tiles: also the tile beyond both (a diamond)        other shapes: see SHAPES
WONDERS = {
    # --- Europe ---
    "FEATURE_CLIFFS_DOVER": (15, 89, E, "TERRAIN_GRASS_HILLS", "Dover (original)"),
    "FEATURE_GIANTS_CAUSEWAY": (8, 98, E, KEEP, "Antrim (original, one tile north-east)"),
    "FEATURE_LYSEFJORDEN": (23, 100, SW, "TERRAIN_PLAINS", "Rogaland (original)"),
    "FEATURE_EYJAFJALLAJOKULL": (3, 104, E, "TERRAIN_TUNDRA", "Iceland (original)"),
    "FEATURE_MATTERHORN": (22, 80, NE, KEEP, "Zermatt"),
    "FEATURE_VESUVIUS": (29, 70, NE, "TERRAIN_PLAINS_MOUNTAIN", "Bay of Naples"),
    # --- Asia ---
    "FEATURE_PAMUKKALE": (41, 69, E, "TERRAIN_GRASS", "Denizli"),
    "FEATURE_DEAD_SEA": (47, 62, NE, KEEP, "Jordan valley (original)"),
    "FEATURE_GOBUSTAN": (57, 73, NE, "TERRAIN_PLAINS", "Azerbaijan"),
    "FEATURE_EVEREST": (85, 67, NE, "TERRAIN_TUNDRA_MOUNTAIN", "Himalaya (original, one tile west)"),
    "FEATURE_ZHANGYE_DANXIA": (95, 77, E, "TERRAIN_DESERT_MOUNTAIN", "Qilian mountains"),
    "FEATURE_UBSUNUR_HOLLOW": (91, 92, NE, "TERRAIN_TUNDRA", "Uvs Lake"),
    "FEATURE_HA_LONG_BAY": (104, 59, E, KEEP, "Gulf of Tonkin"),
    "FEATURE_CHOCOLATEHILLS": (118, 47, NW, "TERRAIN_GRASS", "Visayas"),
    # --- Africa ---
    "FEATURE_WHITEDESERT": (37, 57, E, "TERRAIN_DESERT", "Farafra"),
    "FEATURE_EYE_OF_THE_SAHARA": (11, 55, NE, "TERRAIN_DESERT", "Adrar plateau"),
    "FEATURE_LAKE_RETBA": (6, 49, E, "TERRAIN_PLAINS", "Cap-Vert"),
    "FEATURE_KILIMANJARO": (43, 33, NE, "TERRAIN_PLAINS_MOUNTAIN", "Kilimanjaro"),
    "FEATURE_TSINGY": (47, 22, NE, KEEP, "Bemaraha (original)"),
    # --- Oceania ---
    "FEATURE_ULURU": (124, 20, NE, KEEP, "Red Centre (original)"),
    "FEATURE_BARRIER_REEF": (133, 28, SE, KEEP, "Queensland (original, one tile west)"),
    "FEATURE_PIOPIOTAHI": (144, 4, W, "TERRAIN_GRASS", "Milford Sound (original)"),
    # --- Americas ---
    "FEATURE_CRATER_LAKE": (176, 80, NE, KEEP, "Oregon (original)"),
    "FEATURE_YOSEMITE": (176, 76, E, "TERRAIN_PLAINS", "Sierra Nevada (original)"),
    "FEATURE_DELICATE_ARCH": (180, 78, NE, KEEP, "Utah"),
    "FEATURE_DEVILSTOWER": (183, 85, NE, "TERRAIN_PLAINS", "Wyoming"),
    "FEATURE_FOUNTAIN_OF_YOUTH": (200, 71, NE, KEEP, "Florida"),
    "FEATURE_BERMUDA_TRIANGLE": (211, 67, NE, KEEP, "Sargasso Sea"),
    "FEATURE_IKKIL": (194, 62, NE, KEEP, "Yucatan"),
    "FEATURE_GALAPAGOS": (192, 44, E, KEEP, "Galapagos (original)"),
    "FEATURE_RORAIMA": (210, 47, W, KEEP, "Guiana highlands"),
    "FEATURE_PAITITI": (209, 34, SE, "TERRAIN_PLAINS", "Madre de Dios"),
    "FEATURE_PANTANAL": (215, 26, NE, "TERRAIN_GRASS", "Upper Paraguay"),
    "FEATURE_TORRES_DEL_PAINE": (205, 8, E, "TERRAIN_PLAINS", "Patagonia (original)"),
}


def _line(grid, tile, d):
    second = grid.neighbor(*tile, d)
    return [tile, second, grid.neighbor(*second, d)]


SHAPES = {
    "FEATURE_ZHANGYE_DANXIA": _line,
    "FEATURE_RORAIMA": lambda grid, tile, d: _line(grid, tile, d) + [grid.neighbor(*tile, (d + 5) % 6)],
}

# name, latitude, longitude: volcanoes that were active in historical times
VOLCANOES = [
    ("Mount St. Helens", 46.2, -122.2), ("Shasta", 41.4, -122.2), ("Redoubt", 60.5, -152.7), ("Katmai", 58.3, -155.0),
    ("Wrangell", 62.0, -144.0), ("Popocatepetl", 19.0, -98.6), ("Colima", 19.5, -103.6), ("Fuego", 14.5, -90.9),
    ("Arenal", 10.5, -84.7),
    ("Nevado del Ruiz", 4.9, -75.3), ("Cotopaxi", -0.7, -78.4), ("El Misti", -16.3, -71.4), ("Lascar", -23.4, -67.7),
    ("Ojos del Salado", -27.1, -68.5), ("Villarrica", -39.4, -71.9), ("Hudson", -45.9, -73.0),
    ("Etna", 37.8, 15.0), ("Hekla", 64.0, -19.7), ("Elbrus", 43.3, 42.4), ("Ararat", 39.7, 44.3), ("Damavand", 35.9, 52.1),
    ("Nyiragongo", -1.5, 29.2), ("Mount Cameroon", 4.2, 9.2), ("Erta Ale", 13.6, 40.7), ("Ol Doinyo Lengai", -2.8, 35.9),
    ("Klyuchevskaya", 56.1, 160.6), ("Avachinsky", 53.3, 158.8), ("Tokachi", 43.4, 142.7), ("Fuji", 35.4, 138.7),
    ("Bandai", 37.6, 140.1), ("Aso", 32.9, 131.1), ("Paektu", 42.0, 128.1),
    ("Pinatubo", 15.1, 120.4), ("Mayon", 13.3, 123.7), ("Sinabung", 3.2, 98.4), ("Kerinci", -1.7, 101.3),
    ("Krakatoa", -6.1, 105.4), ("Merapi", -7.5, 110.4), ("Colo", -1.0, 121.6),
    ("Bosavi", -6.6, 142.8), ("Ruapehu", -39.3, 175.6), ("Mauna Loa", 19.5, -155.6),
]

# name, latitude, longitude, number of fissures
HOT_SPRINGS = [
    ("Yellowstone", 44.5, -110.6, 2), ("The Geysers", 38.8, -122.8, 1), ("Cerro Prieto", 32.4, -115.2, 1),
    ("Valles Caldera", 35.9, -106.5, 1), ("Steamboat Springs", 39.4, -119.0, 1), ("Chena", 65.0, -146.0, 1),
    ("Banff", 51.2, -115.6, 1), ("Los Azufres", 19.8, -101.5, 1), ("Miravalles", 11.5, -86.0, 1),
    ("El Tatio", -22.3, -68.0, 1), ("Copahue", -37.8, -71.0, 1), ("Banos", -1.4, -78.0, 1), ("Aguas Calientes", -13.2, -72.5, 1),
    ("Geysir", 64.5, -19.5, 2), ("Larderello", 43.2, 10.9, 1), ("Budapest", 47.3, 19.0, 1), ("Bath", 51.4, -2.4, 1),
    ("Vichy", 46.1, 3.4, 1), ("Mineralnye Vody", 44.2, 43.1, 1), ("Danakil", 14.2, 40.3, 2), ("Olkaria", -0.9, 36.3, 2),
    ("Sarein", 38.2, 48.0, 1), ("Manikaran", 32.0, 77.3, 1), ("Yangbajain", 30.1, 90.5, 2), ("Tengchong", 25.0, 98.5, 1),
    ("Baikal", 54.5, 110.0, 1), ("Valley of Geysers", 54.6, 159.8, 2), ("Noboribetsu", 42.6, 141.5, 1),
    ("Kusatsu", 36.6, 138.6, 1), ("Beppu", 33.3, 131.5, 1), ("Dieng", -7.2, 109.9, 1), ("Kamojang", -6.8, 107.8, 1),
    ("Leyte", 8.0, 125.0, 1), ("Lahendong", 0.5, 123.5, 1), ("Rotorua", -38.1, 176.3, 2), ("Kilauea", 20.0, -156.5, 1),
    ("Hammam Meskoutine", 36.5, 7.3, 1), ("Bela-Bela", -24.9, 28.3, 1), ("Chimanimani", -19.5, 32.5, 1),
]

# name, latitude, longitude, number of reef tiles, radius in tiles
REEFS = [
    ("Great Barrier Reef north", -14.0, 145.0, 7, 4), ("Great Barrier Reef centre", -18.5, 148.0, 8, 4),
    ("Great Barrier Reef south", -22.5, 152.0, 6, 4), ("Ningaloo", -22.5, 113.5, 3, 3), ("Kimberley", -15.0, 123.0, 3, 4),
    ("Gulf of Carpentaria", -12.0, 136.0, 3, 4), ("Torres Strait", -10.0, 142.0, 3, 3),
    ("Milne Bay", -10.0, 151.0, 4, 4), ("Bismarck Sea", -3.5, 147.0, 5, 5), ("Cenderawasih", -2.0, 135.0, 4, 4),
    ("Raja Ampat", -1.0, 130.0, 4, 3), ("Banda Sea", -5.0, 128.0, 6, 5), ("Flores Sea", -7.5, 120.5, 5, 4),
    ("Makassar Strait", -1.5, 118.0, 4, 3), ("Sipadan", 4.0, 118.5, 4, 3), ("Java Sea", -5.5, 110.0, 3, 4),
    ("Mentawai", -2.0, 99.5, 3, 3), ("Sulu Sea", 8.5, 120.0, 5, 3), ("Palawan", 10.5, 119.0, 4, 3),
    ("Visayas", 11.0, 124.0, 3, 3), ("Luzon", 16.0, 122.0, 3, 4), ("Spratly Islands", 9.0, 113.0, 3, 4),
    ("Nha Trang", 12.0, 110.0, 3, 3), ("Gulf of Thailand", 9.0, 101.5, 3, 3), ("Andaman Islands", 11.5, 93.0, 4, 3),
    ("Mergui", 11.5, 97.0, 2, 3), ("Hainan", 18.0, 110.5, 3, 3), ("Taiwan", 22.0, 121.0, 2, 2), ("Okinawa", 26.5, 128.0, 4, 4),
    ("Sri Lanka", 7.5, 82.0, 2, 2), ("Gulf of Mannar", 9.0, 78.8, 2, 2), ("Maldives", 4.0, 73.0, 5, 3),
    ("Lakshadweep", 11.0, 73.5, 2, 3), ("Gulf of Kutch", 22.0, 69.0, 1, 2),
    ("Persian Gulf", 25.5, 52.5, 3, 3), ("Oman", 22.0, 60.5, 2, 3), ("Red Sea north", 25.0, 36.0, 4, 3),
    ("Red Sea south", 18.0, 40.0, 5, 4), ("Gulf of Aden", 12.0, 46.0, 2, 3), ("Socotra", 12.5, 53.5, 1, 2),
    ("Kenya", -3.0, 41.0, 3, 3), ("Zanzibar", -7.0, 40.0, 3, 3), ("Quirimbas", -12.0, 41.5, 3, 3),
    ("Bazaruto", -21.5, 36.5, 2, 3), ("Madagascar east", -18.0, 50.5, 3, 4), ("Madagascar west", -20.0, 43.5, 3, 4),
    ("Seychelles", -4.7, 55.5, 3, 2), ("Mauritius", -20.2, 57.5, 3, 2),
    ("Florida Keys", 24.8, -80.5, 3, 2), ("Bahamas", 24.5, -77.0, 5, 3), ("Cuba", 20.8, -79.0, 5, 4),
    ("Hispaniola", 19.5, -70.0, 3, 3), ("Jamaica", 18.0, -77.5, 2, 2), ("Belize", 17.5, -87.5, 5, 3),
    ("Bocas del Toro", 10.0, -81.5, 2, 3), ("Lesser Antilles", 14.5, -61.0, 5, 4), ("Bonaire", 12.0, -69.0, 2, 3),
    ("Abrolhos", -17.5, -38.5, 3, 3), ("Baja California", 24.0, -110.0, 2, 3), ("Galapagos", -0.5, -89.5, 2, 3),
    ("Hawaii", 21.0, -157.0, 5, 3), ("Midway", 28.0, -177.0, 2, 2), ("Guam", 13.4, 144.8, 2, 2), ("Pohnpei", 6.9, 158.2, 3, 2),
    ("Kiritimati", 1.9, -157.4, 3, 2), ("Marquesas", -9.0, -140.0, 2, 2), ("Tahiti", -17.6, -149.4, 4, 3),
    ("Fiji", -17.8, 178.0, 4, 3), ("Vanuatu", -16.0, 167.0, 3, 3), ("New Caledonia", -21.3, 165.5, 4, 3),
    ("Cape Verde", 15.0, -24.0, 1, 2),
]

FLOODPLAINS = {"TERRAIN_DESERT": "FEATURE_FLOODPLAINS", "TERRAIN_GRASS": "FEATURE_FLOODPLAINS_GRASSLAND",
               "TERRAIN_PLAINS": "FEATURE_FLOODPLAINS_PLAINS"}


def start_tiles():
    return {(x, y) for table in (starts.MAJORS, starts.CITY_STATES) for x, y, _ in table.values()}


def on_river(plots, grid, x, y):
    """The river edges of a tile, whichever of the two tiles stores them."""
    p = plots[(x, y)]
    found = [a for a in ("river_e", "river_se", "river_sw") if getattr(p, a) is not None]
    for direction, attr in ((W, "river_e"), (NW, "river_se"), (NE, "river_sw")):
        n = grid.neighbor(x, y, direction)
        if n and getattr(plots[n], attr) is not None:
            found.append(attr)
    return len(found)


def fix_coasts(plots, grid):
    """Deep ocean may not touch land: ships could not land there in the early game."""
    changed = 0
    for (x, y), p in plots.items():
        if p.terrain == "TERRAIN_OCEAN" and any(not plots[n].is_water for _, n in grid.neighbors(x, y)):
            p.terrain = "TERRAIN_COAST"
            changed += 1
    return changed


def fix_features(plots, grid, rules):
    """Removes or replaces features that the current rules do not allow on their terrain."""
    changed = []
    for (x, y), p in sorted(plots.items()):
        if not p.feature:
            continue
        if p.feature == "FEATURE_FLOODPLAINS":
            fitting = FLOODPLAINS.get(p.terrain) if on_river(plots, grid, x, y) else None
        else:
            fitting = p.feature if p.terrain in rules.feature_terrains[p.feature] else None
        if fitting != p.feature:
            changed.append(((x, y), p.terrain, p.feature, fitting))
            p.feature = fitting
    return changed


def wonder_tiles(grid, feature, tile, d, count):
    if feature in SHAPES:
        return SHAPES[feature](grid, tile, d)
    tiles = [tile]
    if count >= 2:
        tiles.append(grid.neighbor(*tile, d))
    if count >= 3:
        tiles.append(grid.neighbor(*tile, (d + 1) % 6))
    if count >= 4:
        tiles.append(grid.neighbor(*tiles[1], (d + 1) % 6))
    return tiles


def place_wonders(plots, grid, rules, wonders=None, taken=None):
    taken, occupied, notes = start_tiles() if taken is None else taken, {}, []
    for feature, (x, y, d, terrain, _place) in (wonders or WONDERS).items():
        if feature not in rules.wonders:
            raise RuntimeError("%s is not in the game" % feature)
        tiles = wonder_tiles(grid, feature, (x, y), d, rules.wonders[feature])
        for tile in tiles:
            if tile in taken or tile in occupied:
                raise RuntimeError("%s overlaps %s at %s" % (feature, occupied.get(tile, "a start"), tile))
            occupied[tile] = feature
            p = plots[tile]
            was_water = p.is_water
            if terrain:
                p.terrain = terrain
            if was_water and not p.is_water:
                notes.append("%s turned %s into land" % (feature, tile))
                p.continent = next(plots[n].continent for _, n in grid.neighbors(*tile) if plots[n].continent)
            p.feature = None
            # An Antrim-style wonder is half land, half sea; lakes keep the water the map already has.
            if p.terrain not in rules.feature_terrains[feature] and feature not in ("FEATURE_DEAD_SEA", "FEATURE_CRATER_LAKE"):
                notes.append("%s: %s does not fit %s" % (feature, p.terrain, tile))
            if on_river(plots, grid, *tile):
                notes.append("%s has a river beside %s" % (feature, tile))
            if len(tiles) > 1:
                p.feature_direction = d
            p.wonder = feature
        plots[(x, y)].feature = feature
    return notes


def place_volcanoes(plots, grid, rules, projection, taken=None):
    taken, placed = start_tiles() if taken is None else taken, []
    for name, lat, lon in VOLCANOES:
        x, y = projection.tile(grid, lat, lon)
        near = [t for t in grid.within(x, y, 4)
                if t not in taken and plots[t].wonder is None and plots[t].feature != "FEATURE_VOLCANO" and not plots[t].is_water]
        choice = next((t for t in near if plots[t].is_mountain and grid.distance((x, y), t) <= 3), None)
        if choice is None:
            # Raise a hill (or a plain tile) into a mountain, but never block a narrow piece of land.
            def free_land(t):
                return sum(not plots[n].is_water and not plots[n].is_mountain for _, n in grid.neighbors(*t))

            options = [t for t in near if free_land(t) >= 3 and not any(n in taken for _, n in grid.neighbors(*t))
                       and plots[t].base_terrain != "TERRAIN_SNOW"]
            options.sort(key=lambda t: (grid.distance((x, y), t) - (1 if plots[t].is_hills else 0), t))
            if not options:
                placed.append((name, None))
                continue
            choice = options[0]
            plots[choice].terrain = plots[choice].base_terrain + "_MOUNTAIN"
        plots[choice].feature = "FEATURE_VOLCANO"
        placed.append((name, choice))
    return placed


def place_hot_springs(plots, grid, rules, projection, taken=None):
    taken, placed = start_tiles() if taken is None else taken, []
    for name, lat, lon, count in HOT_SPRINGS:
        x, y = projection.tile(grid, lat, lon)
        options = [t for t in grid.within(x, y, 4)
                   if t not in taken and plots[t].wonder is None and not plots[t].is_water and not plots[t].is_mountain
                   and plots[t].feature in (None, "FEATURE_FOREST", "FEATURE_JUNGLE")]
        options.sort(key=lambda t: (grid.distance((x, y), t) + (2 if plots[t].feature else 0), t))
        for choice in options[:count]:
            plots[choice].feature = "FEATURE_GEOTHERMAL_FISSURE"
            placed.append((name, choice))
        if len(options) < count:
            placed.append((name, None))
    return placed


def place_reefs(plots, grid, projection, rng):
    placed = []
    for name, lat, lon, count, radius in REEFS:
        x, y = projection.tile(grid, lat, lon)
        options = [t for t in grid.within(x, y, radius + 1)
                   if plots[t].terrain == "TERRAIN_COAST" and not plots[t].feature and plots[t].wonder is None
                   and sum(not plots[n].is_water for _, n in grid.neighbors(*t)) <= 4]

        def rank(t):
            touching = sum(plots[n].feature == "FEATURE_REEF" for _, n in grid.neighbors(*t))
            beside_land = any(not plots[n].is_water for _, n in grid.neighbors(*t))
            return (grid.distance((x, y), t) - 0.7 * min(touching, 2) - (0.8 if beside_land else 0) + rng.random() * 1.2, t)

        done = 0
        while options and done < count:
            options.sort(key=rank)
            plots[options.pop(0)].feature = "FEATURE_REEF"
            done += 1
        placed.append((name, done, count))
    return placed


def place_floodplains(plots, grid, rng, shortest=7, smallest=3, largest=10, taken=None):
    """Puts floodplains along the lower course of every longer river, as the game's own maps do."""
    taken = start_tiles() if taken is None else taken
    report = []
    for group in rivers.systems(plots, grid):
        if len(group) < shortest:
            continue
        length = _distance_to_mouth(group)
        around = {}
        for (x, y), edge, up, down in group:
            for tile in ((x, y), grid.neighbor(x, y, edge)):
                around[tile] = min(around.get(tile, 10 ** 6), length[down])
        have = [t for t in around if (plots[t].feature or "").startswith("FEATURE_FLOODPLAINS")]
        limit = min(largest, max(smallest, len(group) // 4))
        options = [t for t in around if plots[t].terrain in FLOODPLAINS and not plots[t].is_hills
                   and plots[t].wonder is None and t not in taken
                   and plots[t].feature in (None, "FEATURE_FOREST", "FEATURE_JUNGLE")]
        options.sort(key=lambda t: (around[t] + (4 if plots[t].feature else 0) + rng.random() * 2, t))
        added = 0
        while options and len(have) + added < limit:
            tile = options.pop(0)
            plots[tile].feature = FLOODPLAINS[plots[tile].terrain]
            added += 1
        report.append((len(group), len(have), added))
    return report


def _distance_to_mouth(group):
    downstream = collections.defaultdict(set)
    corners = set()
    for _tile, _edge, up, down in group:
        downstream[up].add(down)
        corners.update((up, down))
    upstream = collections.defaultdict(set)
    for up, downs in downstream.items():
        for down in downs:
            upstream[down].add(up)
    mouths = [c for c in corners if not downstream[c]] or sorted(corners)[:1]
    length = {c: 0 for c in mouths}
    queue = collections.deque(sorted(mouths))
    while queue:
        c = queue.popleft()
        for other in sorted(upstream[c]):
            if other not in length:
                length[other] = length[c] + 1
                queue.append(other)
    for c in corners:
        length.setdefault(c, 99)
    return length


def apply(plots, grid, rules, projection=None, seed=20261216, wonders=None, taken=None):
    """`wonders` and `taken` (the start tiles) are those of the first map unless another map passes its own."""
    projection = projection or geo.Projection()
    rng = random.Random(seed)
    report = {"ocean_to_coast": fix_coasts(plots, grid), "features_fixed": fix_features(plots, grid, rules)}
    report["wonder_notes"] = place_wonders(plots, grid, rules, wonders, taken)
    report["volcanoes"] = place_volcanoes(plots, grid, rules, projection, taken)
    report["hot_springs"] = place_hot_springs(plots, grid, rules, projection, taken)
    report["reefs"] = place_reefs(plots, grid, projection, rng)
    report["floodplains"] = place_floodplains(plots, grid, rng, taken=taken)
    report["ocean_to_coast"] += fix_coasts(plots, grid)
    return report
