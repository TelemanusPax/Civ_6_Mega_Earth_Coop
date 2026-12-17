"""Reads the original "YnAMP - Largest Earth" map (Gedemon, from Genghis Kai's GEM).

The original stores each tile with numeric type ids from the 2016 game database.
Terrain and feature ids still match the current database; continent ids do not, so
continents are rebuilt from geography in continents.py instead.
"""
import os
import re

WIDTH, HEIGHT = 230, 116

TERRAINS = [
    "TERRAIN_GRASS", "TERRAIN_GRASS_HILLS", "TERRAIN_GRASS_MOUNTAIN",
    "TERRAIN_PLAINS", "TERRAIN_PLAINS_HILLS", "TERRAIN_PLAINS_MOUNTAIN",
    "TERRAIN_DESERT", "TERRAIN_DESERT_HILLS", "TERRAIN_DESERT_MOUNTAIN",
    "TERRAIN_TUNDRA", "TERRAIN_TUNDRA_HILLS", "TERRAIN_TUNDRA_MOUNTAIN",
    "TERRAIN_SNOW", "TERRAIN_SNOW_HILLS", "TERRAIN_SNOW_MOUNTAIN",
    "TERRAIN_COAST", "TERRAIN_OCEAN",
]
FEATURES = {
    0: "FEATURE_FLOODPLAINS", 1: "FEATURE_ICE", 2: "FEATURE_JUNGLE",
    3: "FEATURE_FOREST", 4: "FEATURE_OASIS", 5: "FEATURE_MARSH",
}

_ROW = re.compile(
    r"MapToConvert\[(\d+)\]\[(\d+)\]=\{(-?\d+),(-?\d+),(-?\d+),"
    r"\{\{(-?\d+),(-?\d+)\},\{(-?\d+),(-?\d+)\},\{(-?\d+),(-?\d+)\}\},"
    r"\{(-?\d+),(-?\d+)\},\{(-?\d+),(-?\d+),(-?\d+)\}\}")


class Plot:
    __slots__ = ("x", "y", "terrain", "feature", "continent", "resource", "resource_count",
                 "river_e", "river_se", "river_sw",
                 "cliff_e", "cliff_se", "cliff_sw", "feature_direction", "wonder")

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.terrain = None
        self.feature = None
        self.continent = None
        self.resource = None
        self.resource_count = 1
        # Flow direction (0-5) of the river on that edge, or None when there is no river.
        self.river_e = self.river_se = self.river_sw = None
        self.cliff_e = self.cliff_se = self.cliff_sw = False
        self.feature_direction = None
        self.wonder = None  # set on every tile a natural wonder covers; `feature` only on its first

    @property
    def is_water(self):
        return self.terrain in ("TERRAIN_COAST", "TERRAIN_OCEAN")

    @property
    def is_mountain(self):
        return self.terrain.endswith("_MOUNTAIN")

    @property
    def is_hills(self):
        return self.terrain.endswith("_HILLS")

    @property
    def is_flat(self):
        return not (self.is_water or self.is_mountain or self.is_hills)

    @property
    def base_terrain(self):
        return self.terrain.replace("_HILLS", "").replace("_MOUNTAIN", "")


def load(workshop_dir):
    path = os.path.join(workshop_dir, "LargestEarth.lua")
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    plots = {}
    for m in _ROW.finditer(text):
        v = [int(g) for g in m.groups()]
        p = Plot(v[0], v[1])
        p.terrain = TERRAINS[v[2]]
        p.feature = FEATURES[v[3]] if v[3] >= 0 else None
        # The source lists the edges as {NE-of-river, W-of-river, NW-of-river}; a tile that is
        # NE of a river has that river on its SW edge, and so on.
        p.river_sw = v[6] if v[5] else None
        p.river_e = v[8] if v[7] else None
        p.river_se = v[10] if v[9] else None
        p.cliff_sw, p.cliff_e, p.cliff_se = bool(v[13]), bool(v[14]), bool(v[15])
        plots[(p.x, p.y)] = p
    if len(plots) != WIDTH * HEIGHT:
        raise RuntimeError("Expected %d tiles, read %d" % (WIDTH * HEIGHT, len(plots)))
    return plots
