"""Looks up the categories and articles of places_*.txt.
look.py check   which exist (50 per request) -> build/units/places.json
look.py files   lists the files of the categories that exist -> build/units/cat/<name>.json
Commons allows 10 API requests a minute without contact details, so 6.3 s between two."""
import json, os, re, sys, time, glob, hashlib
import urllib.parse, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "..", "build", "units")
PLACES, CAT = os.path.join(B, "places.json"), os.path.join(B, "cat")
last = [0.0, 0.0]

def api(host, **q):
    n = not host.startswith("commons")
    for _ in range(6):
        time.sleep(max(0, last[n] + 6.3 - time.time())); last[n] = time.time()
        url = "https://%s/w/api.php?%s" % (host, urllib.parse.urlencode(dict(q, action="query", format="json", formatversion=2)))
        try:
            d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-finder/1.0"}), timeout=60).read())
            if "error" in d: print("  error", d["error"].get("code"), flush=True); continue
            return d.get("query", {})
        except urllib.error.HTTPError as e:
            w = int(e.headers.get("retry-after") or 30); print("  wait", e.code, w, flush=True); time.sleep(w + 1)
        except Exception as e: print("  again", e, flush=True)
    return {}

def places():
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "places_*.txt"))):
        for line in open(f, encoding="utf-8"):
            m = re.match(r"([A-Z_]+) ([A-Z0-9,]+) = (.*)", line)
            if m: out.append((m[1], m[2].split(","), [p.strip() for p in m[3].split("|")]))
            else: assert line.startswith("#") or not line.strip(), line
    return out

STARS, WEAK = set(), set()

def wanted(civ, slot, picks):
    """Still looking: no picture yet, a stand-in, one of the special units, or a choice I want to improve."""
    if not STARS:
        from read_units import units
        STARS.update(u.civ + "_" + u.slot for u in units() if u.special and u.kind != "g")
        WEAK.update("BRITAIN_CV BRITAIN_IN FRANCE_PS FRANCE_M1 SPAIN_FC PRUSSIA_SO RUSSIA_IN SOKOTO_AT ASHANTI_MG ETHIOPIA_M1 ETHIOPIA_M2 ETHIOPIA_MM LUNDA_MM MUGHAL_MM MUGHAL_M1 MARATHAS_CU MARATHAS_AR BENGAL_LI BENGAL_RA KAZAKHS_LI QING_LI JAVA_PS JAVA_CV MAORI_M1 TLINGIT_SC TLINGIT_CU LAKOTA_MM LAKOTA_M1 LAKOTA_CU COMANCHE_SC COMANCHE_MM COMANCHE_M1 UNITED_STATES_RA MEXICO_LI MEXICO_CU MEXICO_M1 GRAN_COLOMBIA_LI GRAN_COLOMBIA_CU PERU_LI PERU_CU MAPUCHE_LI MAPUCHE_M1 MAPUCHE_IN".split())
    k = civ + "_" + slot
    return k not in picks or "stand" in picks[k] or k in STARS or k in WEAK

def fname(cat): return os.path.join(CAT, hashlib.md5(cat.encode()).hexdigest()[:16] + ".json")

if __name__ == "__main__":
    os.makedirs(CAT, exist_ok=True)
    known = {}
    for k in "acw":
        if os.path.exists(PLACES + "." + k): known.update(json.load(open(PLACES + "." + k, encoding="utf-8")))
    picks = json.load(open(os.path.join(HERE, "picks.json"), encoding="utf-8"))
    names = list(dict.fromkeys(p for _, _, l in places() for p in l))
    if sys.argv[1] == "check":
        kind = sys.argv[2]
        todo = [n for n in names if n.startswith(kind) and n not in known]
        print(len(todo), "to check", flush=True); got = {n: v for n, v in known.items() if n.startswith(kind)}
        parts = [todo[i:i + 50] for i in range(0, len(todo), 50)]
        if kind == "w:":
            by = {}
            for n in todo: by.setdefault(n.split(":")[1], []).append(n)
            parts = [l[i:i + 50] for l in by.values() for i in range(0, len(l), 50)]
        done = 0
        for part in parts:
            done += len(part)
            if kind == "c:":
                q = api("commons.wikimedia.org", titles="|".join("Category:" + n[2:] for n in part), prop="categoryinfo")
                back = {x["to"]: x["from"] for x in q.get("normalized", [])}
                for p in q.get("pages", []):
                    ci = p.get("categoryinfo", {})
                    got["c:" + back.get(p["title"], p["title"])[9:]] = [ci.get("files", 0), ci.get("subcats", 0)]
            else:
                lang, cut = (part[0].split(":")[1], len(part[0].split(":")[1]) + 3) if kind == "w:" else ("en", 2)
                q = api(lang + ".wikipedia.org", titles="|".join(n[cut:] for n in part), prop="pageimages", piprop="name|thumbnail", pithumbsize=330, pilimit=50, redirects=1)
                to = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
                pages = {p["title"]: p for p in q.get("pages", [])}
                for n in part:
                    t = n[cut:]
                    for _ in range(3): t = to.get(t, t)
                    p = pages.get(t, {})
                    if q: got[n] = {"file": p["pageimage"], "thumb": p["thumbnail"]["source"]} if "pageimage" in p and "/commons/" in p.get("thumbnail", {}).get("source", "") else None
            json.dump(got, open(PLACES + "." + kind[0], "w", encoding="utf-8"), ensure_ascii=False)
            print(done, "of", len(todo), sum(bool(v and (kind != "c:" or sum(v))) for v in got.values()), flush=True)
        print("CHECKED", flush=True)
    else:
        want, seen = [], set()
        picks = json.load(open(os.path.join(HERE, "picks.json"), encoding="utf-8"))
        for rank in range(3):                      # the first category of every line, then the second, then the third
            for civ, slots, l in places():
                slots = [s for s in slots if wanted(civ, s, picks)]
                if not slots: continue
                have = [n for n in l if n.startswith("c:") and (known.get(n) or [0, 0])[0] >= 3]
                room = 1 + 2 * len(slots)              # lines for many units get more categories
                for n in have[rank * room // 3:(rank + 1) * room // 3 or None][:room]:
                    if n not in seen: seen.add(n); want.append(n)
        todo = [n for n in want if not os.path.exists(fname(n))]
        print(len(want), "categories,", len(todo), "to list", flush=True)
        for i, n in enumerate(todo):
            q = api("commons.wikimedia.org", generator="categorymembers", gcmtitle="Category:" + n[2:], gcmtype="file", gcmlimit=60,
                    prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=330, iiextmetadatafilter="LicenseShortName|Artist|DateTimeOriginal|ImageDescription")
            out = []
            for p in q.get("pages", []):
                ii = p.get("imageinfo", [{}])[0]
                if ii.get("mime") not in ("image/jpeg", "image/png", "image/tiff", "image/webp", "image/gif") or min(ii.get("width", 0), ii.get("height", 0)) < 250: continue
                m = {k: re.sub(r"<[^>]+>|\s+", " ", str(v.get("value", ""))).strip()[:200] for k, v in ii.get("extmetadata", {}).items()}
                out.append(dict(title=p["title"][5:], w=ii["width"], h=ii["height"], licence=m.get("LicenseShortName", ""), artist=m.get("Artist", ""), date=m.get("DateTimeOriginal", ""),
                                about=m.get("ImageDescription", ""), page=ii.get("descriptionurl", ""), thumb=ii.get("thumburl", ""), url=ii.get("url", "")))
            if q: json.dump(out, open(fname(n), "w", encoding="utf-8"), ensure_ascii=False)
            print(i + 1, len(out), n, flush=True)
        print("LISTED", flush=True)
