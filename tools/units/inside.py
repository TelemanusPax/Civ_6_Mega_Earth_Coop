"""Names of the pictures inside the Wikipedia articles named i:lang:Article in places_*.txt (50 articles per request) -> build/units/inside.json"""
import json, os, re, time, urllib.error, urllib.parse, urllib.request
from look import places, B
AGENT = {"User-Agent": "reference-finder/1.0"}
by = {}
for c, s, l in places():
    for n in l:
        if n[0] == "i": by.setdefault(n.split(":")[1], []).append(n.split(":", 2)[2])
IN = os.path.join(B, "inside.json")
out = json.load(open(IN, encoding="utf-8")) if os.path.exists(IN) else {}
new = {}
parts = [(k, l[i:i + 20]) for k, v in by.items() for l in [[t for t in dict.fromkeys(v) if "i:%s:%s" % (k, t) not in out]] for i in range(0, len(l), 20)]
for lang, l in parts:
    more = {}
    for _ in range(12):
        q = dict(action="query", format="json", formatversion=2, prop="images", titles="|".join(l), redirects=1, imlimit=500, **more)
        for k in range(4):
            try: d = json.loads(urllib.request.urlopen(urllib.request.Request("https://%s.wikipedia.org/w/api.php?%s" % (lang, urllib.parse.urlencode(q)), headers=AGENT), timeout=40).read()); break
            except urllib.error.HTTPError as e: w = int(e.headers.get("retry-after") or 10); print("wait", w, flush=True); time.sleep(w + 1)
        to = {x["to"]: x["from"] for x in d.get("query", {}).get("redirects", [])}
        for p in d.get("query", {}).get("pages", []):
            t = to.get(p["title"], p["title"])
            new.setdefault("i:%s:%s" % (lang, t), []).extend(i["title"].split(":", 1)[1] for i in p.get("images", []) if re.search(r"\.(jpe?g|png|tiff?)$", i["title"], re.I))
        time.sleep(6.3)
        more = d.get("continue")
        if not more: break
    print(lang, len(l), flush=True)
out.update(new); json.dump(out, open(IN, "w", encoding="utf-8"), ensure_ascii=False)
skip = re.compile(r"flag|coat of arms|emblem|logo|map|icon|insignia|locator|patch|badge|seal of|wappen|svg|stamp|grave|cemetery|president|portrait of king|location|roundel", re.I)
used = set()
for c, s, l in places():
    for n in l:
        if n in new and n not in used:
            used.add(n); print("\n[%s %s] %s:" % (c, ",".join(s), n[2:]), "; ".join(x.rsplit(".", 1)[0][:60] for x in dict.fromkeys(out[n]) if not skip.search(x))[:1700])
