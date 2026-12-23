"""Draw the map with start locations and their territories."""
import sys, json, colorsys
from PIL import Image, ImageDraw, ImageFont
import civplan as C

TC = {"GRASS": (96, 140, 58), "PLAINS": (168, 160, 82), "DESERT": (222, 198, 136), "TUNDRA": (140, 140, 122),
      "SNOW": (232, 236, 240)}


def base_color(p):
    t = C.terrain[p]
    if t == "TERRAIN_OCEAN": return (28, 52, 86)
    if t == "TERRAIN_COAST": return (52, 92, 130)
    if C.mountain(p): return (92, 82, 74)
    col = TC[t.split("_")[1]]
    f = C.feature.get(p, "")
    if f == "FEATURE_FOREST": col = (52, 98, 46)
    elif f == "FEATURE_JUNGLE": col = (30, 108, 62)
    elif f == "FEATURE_MARSH": col = (84, 124, 104)
    if t.endswith("HILLS"): col = tuple(int(c * 0.85) for c in col)
    return col


def palette(n):
    out = []
    for i in range(n):
        h = (i * 0.618034) % 1
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


def draw(starts, path, scale=10, box=None, territory=True, labels=True, title=None):
    x0, y0, x1, y1 = box or (0, 0, C.W - 1, C.H - 1)
    row_h = scale * 0.866
    top = 40 if title else 0
    wpx = int((x1 - x0 + 1.5) * scale); hpx = int((y1 - y0 + 1.5) * row_h) + top
    img = Image.new("RGB", (wpx, hpx), (12, 14, 18))
    d = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype("arialbd.ttf", max(11, int(scale * 1.15)))
    tfont = ImageFont.truetype("arialbd.ttf", 24)
    owner = C.territories([tuple(s["tile"]) for s in starts])[0] if territory else {}
    cols = palette(len(starts))

    def center(x, y):
        return (x - x0 + 0.5 + 0.5 * (y & 1)) * scale, top + (y1 - y + 0.7) * row_h

    half, up = scale / 2 + 0.6, scale * 0.577 + 0.6
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            p = (x % C.W, y)
            cx, cy = center(x, y)
            hexa = [(cx, cy - up), (cx + half, cy - up / 2), (cx + half, cy + up / 2),
                    (cx, cy + up), (cx - half, cy + up / 2), (cx - half, cy - up / 2)]
            col = base_color(p)
            k = owner.get(p)
            if k is not None and not C.water(p):
                tc = cols[k]
                col = tuple(int(a * 0.55 + b * 0.45) for a, b in zip(col, tc))
            d.polygon(hexa, fill=col)
    # borders between territories (land only)
    if territory:
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                p = (x % C.W, y)
                if C.water(p) or p not in owner: continue
                cx, cy = center(x, y)
                for n in C.nbrs(*p):
                    if n in owner and owner[n] != owner[p] and not C.water(n):
                        nx, ny = n
                        if abs(nx - p[0]) > 2: continue
                        ncx, ncy = center(nx, ny)
                        mx, my = (cx + ncx) / 2, (cy + ncy) / 2
                        dx, dy = ncx - cx, ncy - cy
                        L = (dx * dx + dy * dy) ** 0.5 or 1
                        px, py = -dy / L * scale * 0.29, dx / L * scale * 0.29
                        d.line([(mx - px, my - py), (mx + px, my + py)], fill=(255, 255, 255, 200), width=max(1, scale // 6))
    for k, s in enumerate(starts):
        x, y = s["tile"]
        if not (x0 <= x <= x1 and y0 <= y <= y1): continue
        cx, cy = center(x, y)
        r = scale * 0.7
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=cols[k], outline=(0, 0, 0), width=2)
        if labels:
            lab = s.get("label", s["name"])
            d.text((cx + r + 2, cy), lab, fill=(255, 255, 255), font=font, anchor="lm", stroke_width=3, stroke_fill=(0, 0, 0))
    if title:
        d.text((10, 8), title, fill=(255, 255, 255), font=tfont)
    img.save(path)
    return img.size


if __name__ == "__main__":
    starts = json.load(open(sys.argv[1]))
    box = tuple(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 else None
    scale = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    print(draw(starts, sys.argv[2], scale=scale, box=box))
