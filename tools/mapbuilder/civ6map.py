"""Writes a .Civ6Map file (an SQLite database) that the game and WorldBuilder can load."""
import os
import sqlite3


def write(path, plots, grid, rules, schema_sql, map_id, map_size_type, title, updated):
    if os.path.exists(path):
        os.remove(path)
    db = sqlite3.connect(path)
    db.executescript(schema_sql)
    db.execute(
        "INSERT INTO Map (ID, Width, Height, TopLatitude, BottomLatitude, WrapX, WrapY, MapSizeType)"
        " VALUES ('Default', ?, ?, 90, -90, ?, 0, ?)",
        (grid.width, grid.height, 1 if grid.wrap_x else 0, map_size_type))
    db.executemany("INSERT INTO MapAttributes VALUES (?, ?)",
                   [("MapScript", "Continents.lua"), ("Ruleset", "RULESET_EXPANSION_2")])
    db.executemany("INSERT INTO MetaData VALUES (?, ?)", [
        ("MetaDataVersion", "1"), ("AppVersion", "1.0.0.0 (0)"), ("DisplayName", title),
        ("ID", map_id), ("IsMod", "0"), ("IsBasic", "1"), ("LastUpdated", str(updated))])

    rows, features, directions, resources, rivers, cliffs = [], [], [], [], [], []
    for (x, y), p in sorted(plots.items(), key=lambda kv: grid.index(*kv[0])):
        i = grid.index(x, y)
        impassable = p.is_mountain or (p.wonder or p.feature) in rules.impassable
        rows.append((i, p.terrain, p.continent or "", int(impassable)))
        if p.feature:
            features.append((i, p.feature))
        if p.feature_direction is not None:
            directions.append((i, "Feature", "Direction", str(p.feature_direction)))
        if p.resource:
            resources.append((i, p.resource, p.resource_count))
        if (p.river_e, p.river_se, p.river_sw) != (None, None, None):
            flow = [-1 if f is None else f for f in (p.river_e, p.river_se, p.river_sw)]
            rivers.append((i, int(p.river_sw is not None), int(p.river_e is not None),
                           int(p.river_se is not None), *flow))
        if p.cliff_e or p.cliff_se or p.cliff_sw:
            cliffs.append((i, int(p.cliff_sw), int(p.cliff_e), int(p.cliff_se)))
    db.executemany("INSERT INTO Plots VALUES (?, ?, ?, ?)", rows)
    db.executemany("INSERT INTO PlotFeatures VALUES (?, ?)", features)
    db.executemany("INSERT INTO PlotAttributes VALUES (?, ?, ?, ?)", directions)
    db.executemany("INSERT INTO PlotResources VALUES (?, ?, ?)", resources)
    db.executemany("INSERT INTO PlotRivers VALUES (?, ?, ?, ?, ?, ?, ?)", rivers)
    db.executemany("INSERT INTO PlotCliffs VALUES (?, ?, ?, ?)", cliffs)
    db.commit()
    db.execute("VACUUM")
    db.close()
    return {"plots": len(rows), "features": len(features), "resources": len(resources),
            "rivers": len(rivers), "cliffs": len(cliffs)}
