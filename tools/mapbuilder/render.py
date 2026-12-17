"""Draws the map to a PNG so that a change can be checked by eye."""
from PIL import Image, ImageDraw, ImageFont

TERRAIN_COLORS = {
    "TERRAIN_GRASS": (108, 148, 60), "TERRAIN_PLAINS": (176, 168, 84), "TERRAIN_DESERT": (232, 206, 138),
    "TERRAIN_TUNDRA": (150, 150, 128), "TERRAIN_SNOW": (238, 242, 246),
    "TERRAIN_COAST": (74, 140, 176), "TERRAIN_OCEAN": (34, 74, 118),
}
FEATURE_COLORS = {
    "FEATURE_FOREST": (44, 96, 40), "FEATURE_JUNGLE": (20, 112, 60), "FEATURE_MARSH": (90, 130, 110),
    "FEATURE_ICE": (206, 232, 244), "FEATURE_OASIS": (60, 200, 170), "FEATURE_REEF": (120, 210, 200),
    "FEATURE_VOLCANO": (214, 60, 30), "FEATURE_GEOTHERMAL_FISSURE": (240, 140, 60),
}
CONTINENT_COLORS = {
    "CONTINENT_AFRICA": (226, 170, 60), "CONTINENT_EUROPE": (70, 120, 200), "CONTINENT_ASIA": (200, 70, 70),
    "CONTINENT_NORTH_AMERICA": (90, 170, 90), "CONTINENT_SOUTH_AMERICA": (170, 90, 190),
    "CONTINENT_OCEANIA": (60, 190, 190), "CONTINENT_ANTARCTICA": (220, 220, 230),
}


def shade(color, factor):
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def tile_color(p, mode):
    if mode == "continent" and not p.is_water:
        color = CONTINENT_COLORS.get(p.continent, (255, 0, 255))
        return shade(color, 0.6 if p.is_mountain else 0.85 if p.is_hills else 1.0)
    if p.wonder:
        return 255, 90, 220
    if p.feature and "FLOODPLAINS" in p.feature:
        return 120, 176, 70
    if p.feature in FEATURE_COLORS:
        return shade(FEATURE_COLORS[p.feature], 0.85 if p.is_hills else 1.0)
    if p.is_mountain:
        return 96, 84, 76
    color = TERRAIN_COLORS[p.base_terrain]
    return shade(color, 0.82) if p.is_hills else color


def draw(plots, grid, path, scale=12, mode="terrain", box=None, labels=(), step=10, rivers=True):
    x0, y0, x1, y1 = box or (0, 0, grid.width - 1, grid.height - 1)
    margin = 26
    row_h = scale * 0.866
    width = int((x1 - x0 + 1.5) * scale) + margin
    height = int((y1 - y0 + 1.4) * row_h) + margin
    img = Image.new("RGB", (width, height), (16, 18, 22))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(10, int(scale * 0.95)))
        small = ImageFont.truetype("arialbd.ttf", max(10, int(scale * 0.85)))
        tiny = ImageFont.truetype("arial.ttf", max(9, int(scale * 0.42)))
    except OSError:
        font = small = tiny = ImageFont.load_default()

    def center(x, y):
        return margin + (x - x0 + 0.5 + 0.5 * (y & 1)) * scale, (y1 - y + 0.7) * row_h

    half, up = scale / 2, scale * 0.577
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            p = plots[(x % grid.width, y)]
            cx, cy = center(x, y)
            hexagon = [(cx, cy - up), (cx + half, cy - up / 2), (cx + half, cy + up / 2),
                       (cx, cy + up), (cx - half, cy + up / 2), (cx - half, cy - up / 2)]
            d.polygon(hexagon, fill=tile_color(p, mode))
            if rivers:
                w = max(1, scale // 7)
                for flow, a, b in ((p.river_e, 1, 2), (p.river_se, 2, 3), (p.river_sw, 3, 4)):
                    if flow is not None:
                        d.line([hexagon[a], hexagon[b]], fill=(40, 120, 255), width=w)
            if p.resource and scale >= 24:
                d.text((cx, cy), p.resource[9:13].title(), fill=(255, 255, 255), font=tiny, anchor="mm",
                       stroke_width=2, stroke_fill=(0, 0, 0))
            elif p.resource and scale >= 10:
                d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255), outline=(0, 0, 0))
    if step:
        for x in range(x0 - x0 % step, x1 + 1, step):
            if x >= x0:
                cx = margin + (x - x0 + 0.5) * scale
                d.line([(cx, 0), (cx, height - margin)], fill=(255, 255, 255, 60), width=1)
                d.text((cx - 8, height - margin + 6), str(x), fill=(255, 255, 255), font=font)
        for y in range(y0 - y0 % step, y1 + 1, step):
            if y >= y0:
                cy = (y1 - y + 0.7) * row_h
                d.line([(margin, cy), (width, cy)], fill=(255, 255, 255, 60), width=1)
                d.text((2, cy - 6), str(y), fill=(255, 255, 255), font=font)
    for x, y, text, color in labels:
        if x0 <= x <= x1 and y0 <= y <= y1:
            cx, cy = center(x, y)
            r = scale * 0.45
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(0, 0, 0), width=2)
            d.text((cx + r + 1, cy - r - 2), text, fill=(255, 255, 255), font=small,
                   stroke_width=2, stroke_fill=(0, 0, 0))
    img.save(path)
    return img.size
