"""Lead pictures of the Wikipedia articles that match the units' search words, 50 articles in one request.
Writes build/units/lead.json: {title asked for: {"article":, "file":, "thumb":}} and can be stopped and started again."""
import json, os, re, time, urllib.parse, urllib.request, urllib.error
from read_units import units
from find import ROOT
OUT = os.path.join(ROOT, "build", "units", "lead.json")


def ask(host, q):
    while True:
        time.sleep(6.1)                                       # 10 requests a minute is the limit without contact details
        try:
            url = "https://%s/w/api.php?" % host + urllib.parse.urlencode(dict(q, action="query", format="json"))
            d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-finder/1.0"}), timeout=40).read())
            if "error" not in d:
                return d
            print(d["error"].get("code"), flush=True)
            time.sleep(5)
        except urllib.error.HTTPError as e:
            print("wait", e.code, e.headers.get("retry-after"), flush=True)
            time.sleep(int(e.headers.get("retry-after") or 10) + 1)
        except OSError:
            time.sleep(5)


def titles(u):
    out = []
    for s in u.searches + [u.name]:
        w = s.split()
        for n in range(len(w), max(0, len(w) - 4), -1):
            t = " ".join(w[:n])
            if len(t) > 4 and (n > 1 or len(w) == 1 or w[0][0].isupper()) and t not in out:
                out.append(t)
    return out


if __name__ == "__main__":
    got = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    want = []
    for u in units():
        if u.kind != "g":
            want += [t for t in titles(u) if t not in got and t not in want]
    # exact words first: they are the likely ones
    exact = {s for u in units() for s in u.searches}
    want.sort(key=lambda t: t not in exact)
    print(len(want), "titles", flush=True)
    for i in range(0, len(want), 50):
        part = want[i:i + 50]
        d = ask("en.wikipedia.org", dict(prop="pageimages", piprop="thumbnail|name", pithumbsize=330, pilimit=50, redirects=1, titles="|".join(part)))["query"]
        to = {}
        for k in ("normalized", "redirects"):
            for r in d.get(k, []):
                to[r["from"]] = r["to"]
        pages = {p["title"]: p for p in d.get("pages", {}).values()}
        for t in part:
            x = t
            while x in to:
                x = to.pop(x) if x == to[x] else to[x]
            p = pages.get(x, {})
            got[t] = {"article": x, "file": p["pageimage"], "thumb": p["thumbnail"]["source"]} if "pageimage" in p and "thumbnail" in p else None
        json.dump(got, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(i + len(part), sum(1 for v in got.values() if v), "with a picture", flush=True)
    print("ALL DONE")
