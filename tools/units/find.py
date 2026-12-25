"""Looks for reference pictures of the units on Wikimedia Commons (freely licensed files only).

  find.py              every unit without candidates yet     -> build/units/found/<CIV>_<SLOT>.json and thumbs
  find.py CIV_SLOT "search" ["search"...]   another search for one unit, added in front of its candidates
"""
import concurrent.futures as cf, html, json, os, re, sys, threading, time, urllib.error, urllib.parse, urllib.request
from read_units import units
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FOUND, THUMBS = os.path.join(ROOT, "build", "units", "found"), os.path.join(ROOT, "build", "units", "thumbs")
AGENT = {"User-Agent": "reference-finder/1.0"}
KEEP = 8
GAP = {"commons.wikimedia.org": 6.2, "upload.wikimedia.org": 0.15, "thumb.wikimedia.org": 0.15}     # seconds between two requests: the servers ask for a calm pace
lanes = {k: threading.Lock() for k in GAP}
waits = []


def fetch(url):
    host = url.split("/")[2]
    for turn in range(8):
        with lanes[host]:
            time.sleep(GAP[host])
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                return None
            with lanes[host]:                                 # everybody waits as long as the server asks for
                w = min(int(e.headers.get("retry-after") or 10), 120) + 1
                waits.append(w)
                time.sleep(w)
        except Exception:
            time.sleep(3)
    return None


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", s or ""))).strip()


def search(text, limit=14):
    q = dict(action="query", format="json", prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=330,
             iiextmetadatafilter="LicenseShortName|Artist|DateTimeOriginal", generator="search", gsrsearch=text + " filetype:bitmap",
             gsrnamespace=6, gsrlimit=limit)
    for turn in range(12):
        raw = fetch("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q))
        d = json.loads(raw) if raw else {}
        if "error" not in d:
            break
        time.sleep(3 + 2 * turn)
    out = []
    for p in sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99)):
        if "imageinfo" not in p:
            continue
        i, m = p["imageinfo"][0], p["imageinfo"][0].get("extmetadata", {})
        if i["mime"] not in ("image/jpeg", "image/png", "image/tiff") or min(i["width"], i["height"]) < 280 or max(i["width"], i["height"]) < 480:
            continue
        out.append(dict(title=p["title"][5:], w=i["width"], h=i["height"], licence=plain(m.get("LicenseShortName", {}).get("value")),
                        artist=plain(m.get("Artist", {}).get("value"))[:90], date=plain(m.get("DateTimeOriginal", {}).get("value"))[:40],
                        page=i["descriptionurl"], thumb=i.get("thumburl"), url=i["url"], search=text))
    return out


def find(key, searches, old=()):
    lists = []
    for s in searches:                                        # the next search only if there is too little so far
        if sum(map(len, lists)) < 5 or old:
            lists.append(search(s))
    seen, got = set(), []
    # the first search first, but two of every other one
    for c in lists[0][:5] + [c for l in lists[1:] for c in l[:5]] + lists[0][5:] + list(old):
        if c["title"] not in seen:
            seen.add(c["title"])
            got.append(c)
    got = got[:KEEP + len(old)]
    for c in got:
        name = re.sub(r"[^A-Za-z0-9]+", "_", c["title"])[:60] + "_%08x" % (hash_(c["title"]))
        c["file"] = name + ".jpg"
        path = os.path.join(THUMBS, c["file"])
        if not os.path.exists(path):
            raw = fetch(c["thumb"])
            if raw:
                open(path, "wb").write(raw)
    json.dump(got, open(os.path.join(FOUND, key + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return len(got)


def hash_(s):
    import zlib
    return zlib.crc32(s.encode("utf-8"))


if __name__ == "__main__":
    os.makedirs(FOUND, exist_ok=True)
    os.makedirs(THUMBS, exist_ok=True)
    if len(sys.argv) > 2:
        key, path = sys.argv[1], os.path.join(FOUND, sys.argv[1] + ".json")
        old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
        print(key, find(key, sys.argv[2:], old))
        sys.exit()
    PEOPLE = "SC MM PS M1 LI CV CU RA M2 IN M3 SO MG FC PR CA FR BO AT".split()
    picks = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks.json")
    todo = [u for u in units() if u.kind != "g" and not os.path.exists(os.path.join(FOUND, "%s_%s.json" % (u.civ, u.slot)))]
    todo.sort(key=lambda u: (not u.special, PEOPLE.index(u.slot) if u.slot in PEOPLE else 99))
    print(len(todo), "to find", flush=True)

    def one(u):
        key = "%s_%s" % (u.civ, u.slot)
        if os.path.exists(picks) and key in json.load(open(picks, encoding="utf-8")):
            return 9                                          # already has a good picture
        return find(key, u.searches)
    done = 0
    with cf.ThreadPoolExecutor(3) as pool:
        for u, n in zip(todo, pool.map(one, todo)):
            done += 1
            if n < 2:
                print("few:", n, u.civ, u.slot, u.name, flush=True)
            if done % 25 == 0:
                print(done, time.strftime("%H:%M:%S"), "waited", len(waits), "times,", sum(waits), "s", flush=True)
    print("ALL DONE", flush=True)
