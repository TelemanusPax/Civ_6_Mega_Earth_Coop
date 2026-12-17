"""Assigns every land tile to one of the seven real continents.

The original map used continent ids from the 2016 database, which today point at the wrong
continents (and lumped Australia with Asia). Continents matter for luxury resources, the
Ta Prohm-style bonuses, casus belli and governments, so they are redrawn along real borders.
"""

AFRICA = "CONTINENT_AFRICA"
EUROPE = "CONTINENT_EUROPE"
ASIA = "CONTINENT_ASIA"
NORTH_AMERICA = "CONTINENT_NORTH_AMERICA"
SOUTH_AMERICA = "CONTINENT_SOUTH_AMERICA"
OCEANIA = "CONTINENT_OCEANIA"
ANTARCTICA = "CONTINENT_ANTARCTICA"


def continent_of(x, y):
    # Antarctica: the southern ice edge, away from the tips of the other continents.
    if y <= 7 and not (130 <= x <= 152 or 203 <= x <= 217):
        return ANTARCTICA
    if 70 <= x <= 80 and y <= 14:
        return ANTARCTICA  # Kerguelen
    # The Americas (and Greenland, which wraps around the map edge).
    if x >= 155 and y >= 70:
        return NORTH_AMERICA
    if y == 64 and x <= 10:
        return EUROPE  # Gibraltar
    if y >= 111 and x <= 4:
        return NORTH_AMERICA
    if x >= 170 and y >= 53:
        return NORTH_AMERICA
    if x >= 190 and y <= 52:
        # Panama narrows to its thinnest point at about x=199.
        return NORTH_AMERICA if y >= 51 and x <= 199 else SOUTH_AMERICA
    # Oceania: Australia, New Guinea, New Zealand and the Pacific islands.
    if 110 <= x < 190:
        if y <= 29:
            return ASIA if x <= 116 and y >= 29 else OCEANIA
        if y <= 32 and x >= 120:
            return OCEANIA
        if y <= 41 and x >= 122:
            return OCEANIA
        if x >= 135 and y <= 69:
            return OCEANIA
        if 131 <= x <= 134 and y <= 58:
            return OCEANIA  # Marianas
    # Africa and its islands.
    if y <= 44 and x <= 70:
        return AFRICA
    if x <= 49:
        if y <= 45:
            return AFRICA
        if y <= 57 and x <= 43 + (57 - y) * 0.42:
            return AFRICA
        if 57 < y <= 62 and x <= 42:
            return AFRICA
        if y <= 64 and x <= 25:
            return AFRICA
        if y == 65 and 14 <= x <= 25:
            return AFRICA
    # Europe: west of the Urals, north of the Caucasus and of the Turkish straits.
    if y >= 88 and x <= 67:
        return EUROPE
    if 78 <= y < 88 and x <= 61:
        return EUROPE
    if 72 <= y < 78 and x <= 40:
        return EUROPE
    if 63 <= y < 72 and x <= 40:
        return EUROPE
    return ASIA


def assign(plots):
    for (x, y), p in plots.items():
        p.continent = None if p.is_water else continent_of(x, y)
