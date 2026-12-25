"""Builds the page that shows the historical picture and the Blender model of every unit side by side: build/unit-showcase/ (index.html is in tools/units).

  python tools/build_unit_showcase.py credits    author, licence and address of every chosen picture (Wikimedia Commons)
  python tools/build_unit_showcase.py fetch      downloads them in a good size
  python tools/build_unit_showcase.py            builds the page

The choices are in tools/units/picks.json, the names and texts in tools/units/roster_*.txt.
The models come from tools/u3d/shoot.py (build/u3d/shots). Only freely licensed pictures get in. The pictures of a civilization go into one file, which the page loads when needed.
"""
import base64, html, io, json, os, re, shutil, sys, zlib
from PIL import Image, ImageOps
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, "units")]
from civs import colors, roster, treat  # noqa: E402
from read_units import SLOTS, units  # noqa: E402
OUT = os.path.join(ROOT, "build", "unit-showcase")
REF = os.path.join(ROOT, "build", "units", "ref")
SHOTS = os.path.join(ROOT, "build", "u3d", "shots")
CREDITS = os.path.join(HERE, "units", "credits.json")
FREE = re.compile(r"^(public domain|pd|cc0|cc by|cc-by|no restrictions|attribution|fal|free art|gfdl|gpl|ogl|copyrighted free use|gnu|godl|kogl|bsd|lgpl|mit|open government|see file|dl-de|etalab|licence ouverte)", re.I)
ERA = {"Renaissance": 1, "Industrial": 2, "Modern": 3}
PACKS = {"INDONESIAN_JONG": "Indonesia pack", "VIETNAMESE_VOI_CHIEN": "Vietnam pack", "COLOMBIAN_LLANERO": "Gran Colombia pack", "ETHIOPIAN_OROMO_CAVALRY": "Ethiopia pack"}
Image.MAX_IMAGE_PIXELS = None


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def clean(s, n):
    s = html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))
    s = re.sub(r"\s+", " ", s).strip(" .,;")
    s = re.sub(r"^(Unknown author ?)+", "Unknown author", s)
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def date(s):
    s = clean(s, 60)
    s = re.sub(r"\s?(date )?QS:.*|\s+date…?\W*$|,? ?date$", "", s)
    m = re.match(r"(\d{4})-\d\d(-\d\d)?", s)
    return m[1] if m else re.sub(r"^Taken on .*?(\d{4}).*", r"\1", s)[:40]


def credits():
    from look import api
    picks, have = load(os.path.join(HERE, "units", "picks.json")), load(CREDITS)
    todo = sorted({p["title"] for p in picks.values()} - set(have))
    print(len(todo), "to look up", flush=True)
    for i in range(0, len(todo), 50):
        q = api("commons.wikimedia.org", titles="|".join("File:" + t for t in todo[i:i + 50]), redirects=1, prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=960,
                iiextmetadatafilter="LicenseShortName|Artist|DateTimeOriginal|LicenseUrl|Restrictions")
        to = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
        pages = {p["title"]: p for p in q.get("pages", [])}
        for t in todo[i:i + 50]:
            n = "File:" + t
            for _ in range(3):
                n = to.get(n, n)
            ii = (pages.get(n, {}).get("imageinfo") or [None])[0]
            if q:
                m = {k: v.get("value", "") for k, v in ii.get("extmetadata", {}).items()} if ii else {}
                have[t] = dict(by=clean(m.get("Artist"), 70), date=date(m.get("DateTimeOriginal")), lic=clean(m.get("LicenseShortName"), 40), page=ii["descriptionurl"], w=ii["width"], h=ii["height"],
                               thumb=ii.get("thumburl", ""), url=ii["url"]) if ii else None
        json.dump(have, open(CREDITS, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(min(i + 50, len(todo)), flush=True)
    for t, c in have.items():
        if not c or not FREE.match(c["lic"]):
            print("NOT FREE", t, c and c["lic"], [k for k, p in picks.items() if p["title"] == t])


def ref(t, big):
    return os.path.join(REF, "%08x_%d.img" % (zlib.crc32(t.encode("utf-8")), 960 if big else 500))


def picture(key, title, big):
    """the chosen picture: as it was fetched, or the copy in tools/units/ref"""
    return next((f for f in (ref(title, big), os.path.join(HERE, "units", "ref", key + ".jpg")) if os.path.exists(f)), None)


def fetch():
    """One after the other: the server answers bursts with long waits. Pictures it refuses are named at the end; run again for them."""
    import time
    import urllib.error
    import urllib.request
    os.makedirs(REF, exist_ok=True)
    picks, have = load(os.path.join(HERE, "units", "picks.json")), load(CREDITS)
    stars = {u.civ + "_" + u.slot for u in units() if u.special}
    jobs = {}
    for k, p in picks.items():
        c = have.get(p["title"])
        if c:
            big = k in stars
            url = c["thumb"].split("?")[0]
            if "/960px-" not in url and "/thumb/" not in url:      # a small file: the server gives scaled pictures only
                m = re.match(r".*/commons/(./../)(.+)$", url)
                size = max(x for x in (120, 250, 330, 500) if x < c["w"] or x == 120)
                url = "https://thumb.wikimedia.org/wikipedia/commons/thumb/%s%s/%dpx-%s" % (m[1], m[2], size, m[2])
            jobs[ref(p["title"], big)] = url if big else url.replace("/960px-", "/500px-")
    todo, bad, row = {p: u for p, u in jobs.items() if not os.path.exists(p)}, [], 0
    print(len(todo), "to fetch", flush=True)
    for i, (path, url) in enumerate(todo.items()):
        for _ in range(4):
            try:
                raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-finder/1.0"}), timeout=60).read()
                open(path, "wb").write(raw)
                row = 0
                time.sleep(.2)
                break
            except urllib.error.HTTPError as e:
                w = int(e.headers.get("retry-after") or 5) if e.code == 429 else 999
                if w > 60:
                    row += 1
                    break
                time.sleep(w + 1)
            except Exception:
                time.sleep(2)
        if not os.path.exists(path):
            bad.append(url)
        if row >= 4:
            print("the server wants a pause", flush=True)
            break
        if i % 100 == 99:
            print(i + 1, flush=True)
    print("missing", len(bad), *bad, sep="\n", flush=True)


def shrink(im, big):
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        back = Image.new("RGBA", im.size, "#f4efe4")
        back.alpha_composite(im)
        im = back
    im = im.convert("RGB")
    im.thumbnail((900, 900) if big else (480, 480), Image.LANCZOS)
    return im


def model(key, special):
    """still, film and facts of a finished model -> fields for the page, still as a data address"""
    f = os.path.join(SHOTS, key)
    if not all(os.path.exists(f + e) for e in (".webp", ".mp4", ".json")):
        return {}, None
    info = load(f + ".json")
    im = Image.open(f + ".webp").convert("RGB")
    im.thumbnail((900, 900) if special else (680, 680), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "WEBP", quality=84 if special else 80, method=6)
    shutil.copyfile(f + ".mp4", os.path.join(OUT, "mov", key + ".mp4"))
    film = [[k, round(a, 2), round(n, 2)] for k, a, n in info.get("film", [])]
    return dict(model=1, mw=im.width, mh=im.height, tri=info.get("tri", 0), film=film), "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "mod"))
    os.makedirs(os.path.join(OUT, "mov"))
    os.makedirs(os.path.join(OUT, "art"))
    os.makedirs(os.path.join(OUT, "pix"))
    picks, have = load(os.path.join(HERE, "units", "picks.json")), load(CREDITS)
    all_units = {}
    for u in units():
        all_units.setdefault(u.civ, []).append(u)
    data, shown, n = [], {}, dict(all=0, pic=0, stand=0, w=0, h=0, g=0, model=0)
    for c in roster.CIVS:
        pix, mod, rows = {}, {}, []
        for u in all_units[c.key]:
            std, era, _t = SLOTS[u.slot]
            r = dict(slot=u.slot, name=u.name, std="Scout, every age" if u.slot == "SC" else std, era=ERA.get(era, 1), kind=u.kind, build=re.sub(r"^What if:? ?(.?)", lambda m: m[1].upper(), u.build))
            if u.special:
                r.update(star=1, years=u.years, why=u.why, buff=u.buff)
            im = None
            if u.kind == "g":
                unit = u.searches[0].lstrip("@").replace("UNIT_", "", 1)
                f = os.path.join(HERE, "units", "game", "UNIT_%s.jpg" % unit)
                if not os.path.exists(f):
                    raise SystemExit("%s is missing. Pictures of the game's own units are not in the repository: take them out of the gallery page (pix/<civ>.js of the artifact) or from the game" % f)
                im = Image.open(f).convert("RGB")
                im = im.point([round(255 * (i / 255) ** 1.25 * .93) for i in range(256)] * 3)     # the game's daylight is very bright
                if unit in PACKS:
                    r["pack"] = "Needs the " + PACKS[unit]
            else:
                p = picks.get(c.key + "_" + u.slot)
                cr = p and have.get(p["title"])
                f = p and picture(c.key + "_" + u.slot, p["title"], u.special)
                if cr and FREE.match(cr["lic"]) and f:
                    im = shrink(Image.open(f), u.special)
                    r.update(by=cr["by"], date=date(cr["date"]), lic=cr["lic"], page=cr["page"])
                    if p.get("stand"):
                        r["stand"] = p["stand"]
                        n["stand"] += 1
            n["all"] += 1
            n[u.kind] = n.get(u.kind, 0) + 1
            if im:
                n["pic"] += 1
                b = io.BytesIO()
                im.save(b, "JPEG", quality=80 if u.special else 76, optimize=True, progressive=True)
                pix[u.slot] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
                r.update(src=1, w=im.width, h=im.height)
                if u.special:
                    shown[c.key + "_" + u.slot] = im
            facts, still = model(c.key + "_" + u.slot, u.special)
            if still:
                r.update(facts)
                mod[u.slot] = still
                n["model"] += 1
            rows.append(r)
        order = ["SC", "M1", "M2", "M3"]
        rows.sort(key=lambda r: (r["era"], (order.index(r["slot"]) or -1) if r["slot"] in order else 0))
        s = colors.SCHEMES[c.key][picks_scheme().get(c.key, 0)]
        data.append(dict(key=c.key, name=c.name, leader=c.leader, main="#" + s[1], units=rows))
        with open(os.path.join(OUT, "pix", c.key.lower() + ".js"), "w", encoding="utf-8") as f:
            f.write("PIX(%s,%s)" % (json.dumps(c.key), json.dumps(pix)))
        if mod:
            with open(os.path.join(OUT, "mod", c.key.lower() + ".js"), "w", encoding="utf-8") as f:
                f.write("MOD(%s,%s)" % (json.dumps(c.key), json.dumps(mod)))
    facts = "%s of %d models are finished. %d units are real ones of the civilization, %d come from later countries on the same land, %d are “what if” ideas, and %d use the model the game already has. %d have no picture at all; those I built from written sources and from their neighbors." % (
        "All" if n["model"] == n["all"] else n["model"], n["all"], n["r"], n["h"], n["w"], n["g"], n["all"] - n["pic"])
    facts = facts.replace("All of", "All")
    with open(os.path.join(OUT, "units.js"), "w", encoding="utf-8") as f:
        f.write("const FACTS=%s;\nconst CIVS=[\n%s\n];\n" % (json.dumps(facts, ensure_ascii=False), ",\n".join(json.dumps(d, ensure_ascii=False) for d in data)))
    f = treat.frame()
    f = f.resize((f.width * 3 // 5, f.height * 3 // 5), Image.LANCZOS)
    f.save(os.path.join(OUT, "art", "frame.webp"), quality=88)
    f.rotate(90, expand=True).save(os.path.join(OUT, "art", "frame-wide.webp"), quality=88)
    salon(shown).save(os.path.join(OUT, "art", "salon.jpg"), quality=84, optimize=True, progressive=True)
    shutil.copy(os.path.join(HERE, "units", "index.html"), OUT)
    files = [os.path.join(d, x) for d, _s, names in os.walk(OUT) for x in names]
    print(facts)
    print(len(files), "files,", round(sum(map(os.path.getsize, files)) / 1e6, 1), "MB, largest", round(max(map(os.path.getsize, files)) / 1e6, 1))


def picks_scheme():
    from civs import art
    return {k: v.get("scheme", 0) for k, v in art.picks().items()}


HERO = json.load(open(os.path.join(HERE, "units", "hero.json"))) if os.path.exists(os.path.join(HERE, "units", "hero.json")) else []


def salon(shown):
    """The first picture of the page: special units in gilt frames on a red wall. hero.json: rows of [unit, height, crop middle x, y]"""
    w, h = 2000, 1000
    out = treat.wall((112, 22, 30), w, h).convert("RGB")
    for row, y in zip(HERO, (.29, .775)):
        done = []
        for key, size, cx, cy in row:
            im = shown.get(key)
            if im is None:
                continue
            wide = im.width > im.height
            f = treat.frame()
            aw, ah = treat.W + 4, treat.H + 4
            f = f.rotate(90, expand=True) if wide else f
            aw, ah = (ah, aw) if wide else (aw, ah)
            p = ImageOps.fit(im, (aw, ah), Image.LANCZOS, centering=(cx, cy))
            x0, y0 = (treat.AT[1] - 2, f.height - treat.AT[0] - treat.W - 2) if wide else (treat.AT[0] - 2, treat.AT[1] - 2)
            c = Image.new("RGBA", f.size, (0, 0, 0, 0))
            c.paste(p, (x0, y0))
            c.alpha_composite(f)
            c = c.crop(c.getbbox())
            s = size * h / c.height
            done.append(c.resize((round(c.width * s), round(c.height * s)), Image.LANCZOS))
        gap = (w - sum(f.width for f in done)) / (len(done) + 1)
        x = gap
        for f in done:
            px, py = round(x), round(y * h - f.height / 2)
            shade = Image.new("L", out.size, 0)
            shade.paste(f.getchannel("A").point(lambda a: a * 2 // 3), (px + 8, py + 16))
            out.paste((0, 0, 0), (0, 0), shade.filter(treat.ImageFilter.GaussianBlur(10)))
            out.paste(f, (px, py), f)
            x += f.width + gap
    return out


if __name__ == "__main__":
    {"credits": credits, "fetch": fetch}.get((sys.argv[1:] or [""])[0], main)()
