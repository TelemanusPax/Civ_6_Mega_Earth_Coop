"""Builds the page on which the art of the civilizations is chosen: build/showcase/ (index.html is in tools/showcase).

  python tools/build_showcase.py

Every picture gets the same treatment as in the game (tools/civs/treat.py). The choices end up in the page's own
database, one document per civilization, and go from there to tools/civs/picks.json.
"""
import base64
import concurrent.futures
import io
import json
import os
import shutil
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from civs import art, colors, emblems, pictures, roster, treat  # noqa: E402

OUT = os.path.join(ROOT, "build", "showcase")
SRC = os.path.join(ROOT, "build", "art", "src")
Image.MAX_IMAGE_PIXELS = None


def portrait(key, row, large=False):
    """The treated picture: 4:5 as everywhere, or with large=True in the shape it has on the diplomacy screen, or in the one named."""
    im = Image.open(os.path.join(SRC, "%s_%d.img" % (key, row[0])))
    size, crop = (treat.W, treat.H), row[1:4]
    if large:
        shape = large if large in treat.SHAPES else "tall" if (key, row[0]) in pictures.TALL else treat.shape(im.size)
        size = treat.SHAPES[shape]
        crop = pictures.WIDE.get((key, row[0]), crop) if shape == "wide" else crop
    im.draft("RGB", (2400, 3000))
    return treat.treat(im.convert("RGB"), crop, grey=False if (key, row[0]) in pictures.IN_COLOR else None, size=size)


def hang(job):
    """Saves one picture for the page; returns it only when the first picture of the page needs it."""
    key, row, keep = job
    im = portrait(key, row)
    im.resize((640, 800), Image.LANCZOS).save(os.path.join(OUT, "art", "%s_%d.jpg" % (key.lower(), row[0])), quality=84, optimize=True, progressive=True)
    return im if keep else None


def emblem(key, i):
    m = emblems.draw(key, i, 160)
    im = Image.new("LA", m.size, 255)
    im.putalpha(m)
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def salon(done):
    """The first picture of the page: a wall full of frames."""
    w, h = 2000, 1000
    out = treat.wall((112, 22, 30), w, h).convert("RGB")
    # leader, middle x and y, height of the frame
    top = [("RUSSIA", .38), ("FRANCE", .52), ("BRITAIN", .44), ("QING", .52), ("JAPAN", .38)]
    low = [("OTTOMANS", .34), ("MAORI", .26), ("DURRANI", .34), ("PERSIA", .26), ("ASHANTI", .34), ("TLINGIT", .26), ("ETHIOPIA", .34)]
    places = []
    for row, y in ((top, .30), (low, .785)):
        wide = [size * h * 1112 / 1312 for _k, size in row]
        gap = (w - sum(wide)) / (len(row) + 1)
        for i, (key, size) in enumerate(row):
            places.append((key, (gap * (i + 1) + sum(wide[:i]) + wide[i] / 2) / w, y, size))
    for key, x, y, size in places:
        f = treat.framed(done[key])
        f = f.crop(f.getbbox())
        s = size * h / f.height
        f = f.resize((round(f.width * s), round(f.height * s)), Image.LANCZOS)
        px, py = round(x * w - f.width / 2), round(y * h - f.height / 2)
        shade = Image.new("L", out.size, 0)
        shade.paste(f.getchannel("A").point(lambda a: a * 2 // 3), (px + 8, py + 16))
        out.paste((0, 0, 0), (0, 0), shade.filter(treat.ImageFilter.GaussianBlur(10)))
        out.paste(f, (px, py), f)
    return out


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "art"))
    data, first, picks = [], {}, art.picks()
    jobs = [(c.key, row, row[0] == picks[c.key]["portraits"][0]) for c in roster.CIVS for row in pictures.P[c.key]]
    with concurrent.futures.ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        for job, im in zip(jobs, pool.map(hang, jobs, chunksize=4)):
            if im:
                first[job[0]] = im
    for c in roster.CIVS:
        rows = []
        for row in pictures.P[c.key]:
            name = "art/%s_%d.jpg" % (c.key.lower(), row[0])
            rows.append({"n": row[0], "src": name, "by": row[4], "date": row[5], "what": row[6], "note": row[7]})
        data.append({"key": c.key, "name": c.name, "leader": c.leader, "about": c.about, "city": c.cities[0], "city2": c.cities[1], "was": picks[c.key]["portraits"][0], "round3": pictures.ROUND_3.get(c.key, 0), "pictures": rows,
                     "emblems": [{"name": d[0], "src": emblem(c.key, i)} for i, d in enumerate(emblems.DESIGNS[c.key])],
                     "schemes": [{"name": n, "main": "#" + a, "second": "#" + b} for n, a, b in colors.SCHEMES[c.key]]})
        print(c.key, len(rows), flush=True)
    f = treat.frame()
    f.resize((f.width * 3 // 5, f.height * 3 // 5), Image.LANCZOS).save(os.path.join(OUT, "art", "frame.webp"), quality=88)
    salon(first).save(os.path.join(OUT, "art", "salon.jpg"), quality=84, optimize=True, progressive=True)
    with open(os.path.join(OUT, "civs.js"), "w", encoding="utf-8") as out:
        out.write("const CIVS = [\n" + ",\n".join(json.dumps(d, ensure_ascii=False) for d in data) + "\n];\n")
    shutil.copy(os.path.join(HERE, "showcase", "index.html"), OUT)
    files = [os.path.join(d, n) for d, _s, names in os.walk(OUT) for n in names]
    print(len(files), "files,", round(sum(map(os.path.getsize, files)) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
