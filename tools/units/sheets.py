"""Contact sheets of the candidates: build/units/sheets/<CIV>.jpg, one row per unit, candidates numbered from 0.
  sheets.py [CIV...] [--open]    --open: only the units that have no choice in picks.json yet"""
import json, os, re, sys, time, zlib, urllib.request
import concurrent.futures as cf
from PIL import Image, ImageDraw, ImageFont
from read_units import units, SLOTS
from find import ROOT, THUMBS, FOUND, fetch
from lead import titles
SHEETS = os.path.join(ROOT, "build", "units", "sheets")
PICKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks.json")


def candidates(u, lead):
    out, seen = [], set()
    exact = [t for t in titles(u) if t in u.searches or t == u.name]
    for t in exact + [t for t in titles(u) if t not in exact]:
        v = lead.get(t)
        if v and v["file"] not in seen:
            seen.add(v["file"])
            out.append(dict(title=v["file"].replace("_", " "), thumb=v["thumb"], via=t, file="L_%08x.jpg" % zlib.crc32(v["file"].encode("utf-8"))))
    path = os.path.join(FOUND, "%s_%s.json" % (u.civ, u.slot))
    if os.path.exists(path):
        for c in json.load(open(path, encoding="utf-8")):
            if c["title"].replace(" ", "_") not in {s.replace(" ", "_") for s in seen}:
                seen.add(c["title"])
                out.append(dict(title=c["title"], thumb=c["thumb"], via="search", file=c["file"]))
    return out[:9]


def get(c):
    p = os.path.join(THUMBS, c["file"])
    if not os.path.exists(p):
        raw = fetch(c["thumb"])
        if raw:
            open(p, "wb").write(raw)
    return os.path.exists(p)


def main():
    os.makedirs(SHEETS, exist_ok=True)
    os.makedirs(THUMBS, exist_ok=True)
    lead = json.load(open(os.path.join(ROOT, "build", "units", "lead.json"), encoding="utf-8"))
    picks = json.load(open(PICKS, encoding="utf-8")) if os.path.exists(PICKS) else {}
    only = [a for a in sys.argv[1:] if a[0] != "-"]
    us = [u for u in units() if u.kind != "g" and (not only or u.civ in only)]
    if "--open" in sys.argv:
        us = [u for u in us if "%s_%s" % (u.civ, u.slot) not in picks]
    cand = {(u.civ, u.slot): candidates(u, lead) for u in us}
    with cf.ThreadPoolExecutor(3) as pool:
        list(pool.map(get, [c for l in cand.values() for c in l]))
    json.dump({"%s_%s" % k: v for k, v in cand.items()}, open(os.path.join(SHEETS, "candidates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0) if not only else None
    f, small = ImageFont.truetype("arial.ttf", 15), ImageFont.truetype("arial.ttf", 11)
    none, W, H = [], 118, 112
    for civ in dict.fromkeys(u.civ for u in us):
        cells = []
        for u in us:
            if u.civ == civ:
                l = [c for c in cand[(u.civ, u.slot)]]
                if not l:
                    none.append(u)
                    continue
                w = max(W * len(l), 230)
                im = Image.new("RGB", (w, H + 34), "#222")
                d = ImageDraw.Draw(im)
                d.text((3, 1), "%s %s" % (u.slot, u.name), "#ffd76a", f)
                for i, c in enumerate(l):
                    p = os.path.join(THUMBS, c["file"])
                    if os.path.exists(p):
                        try:
                            t = Image.open(p).convert("RGB")
                            t.thumbnail((W - 4, H))
                            im.paste(t, (i * W + 2, 19))
                        except OSError:
                            pass
                    d.text((i * W + 3, H + 20), "%d %s" % (i, c["title"][:17]), "white", small)
                cells.append(im)
        rows, x, y = [], 0, 0
        for c in cells:
            if x + c.width > 1500 and x:
                x, y = 0, y + H + 38
            rows.append((c, x, y))
            x += c.width + 8
        if rows:
            out = Image.new("RGB", (1500, y + H + 38), "#000")
            for c, x, y in rows:
                out.paste(c, (x, y))
            out.save(os.path.join(SHEETS, civ + ".jpg"), quality=82)
    print(len(us), "units,", len(none), "without a candidate")
    json.dump(["%s_%s" % (u.civ, u.slot) for u in none], open(os.path.join(SHEETS, "none.json"), "w"))


if __name__ == "__main__":
    main()
