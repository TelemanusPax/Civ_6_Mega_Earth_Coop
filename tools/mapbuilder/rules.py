"""The terrain rules of the game, read from a gameplay database built by tools/gamedb.py."""
import collections
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATABASES = [os.path.join(ROOT, "build", name) for name in ("match_gameplay.sqlite", "gameplay.sqlite")]


class Rules:
    def __init__(self, path=None):
        path = path or next((p for p in DATABASES if os.path.exists(p)), None)
        if path is None:
            raise RuntimeError("Run tools/gamedb.py first: the map builder needs the game's terrain rules")
        db = sqlite3.connect("file:%s?mode=ro" % path.replace("\\", "/"), uri=True)

        def table(sql):
            found = collections.defaultdict(set)
            for key, value in db.execute(sql):
                found[key].add(value)
            return found

        self.resource_terrains = table("SELECT ResourceType, TerrainType FROM Resource_ValidTerrains")
        self.resource_features = table("SELECT ResourceType, FeatureType FROM Resource_ValidFeatures")
        self.feature_terrains = table("SELECT FeatureType, TerrainType FROM Feature_ValidTerrains")
        self.resource_class = dict(db.execute("SELECT ResourceType, ResourceClassType FROM Resources"))
        self.impassable = {f for f, in db.execute("SELECT FeatureType FROM Features WHERE Impassable = 1")}
        self.wonders = dict(db.execute("SELECT FeatureType, Tiles FROM Features WHERE NaturalWonder = 1"))
        db.close()

    def allows(self, resource, terrain, feature):
        """Whether the game itself would put this resource on such a tile."""
        if feature:
            return feature in self.resource_features[resource]
        return terrain in self.resource_terrains[resource]
