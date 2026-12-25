"""Board of a shortlist only: short.py NAME "CIV 1 2 x232" ... -> build/units/boards/s_<NAME>_<n>.jpg; stops by itself after 55 s (run again to go on)."""
import json, os, sys, time, urllib.error, urllib.request
from find import THUMBS, AGENT
from board import BOARDS, sheets
idx = lambda k: json.load(open(os.path.join(BOARDS, "idx_%s.json" % k), encoding="utf-8"))
name, t0, items, late, long = sys.argv[1], time.time(), [], 0, 0
for a in sys.argv[2:]:
    civ, *nums = a.split(); own = idx(civ)
    for n in nums:
        c = idx(n[0])[int(n[1:])] if n[0] in "awxyz" else own[int(n)]
        p = os.path.join(THUMBS, c["file"])
        while not os.path.exists(p):
            if time.time() - t0 > 55: late += 1; break
            try:
                raw = urllib.request.urlopen(urllib.request.Request(c["thumb"], headers=AGENT), timeout=30).read(); open(p, "wb").write(raw); long = 0; time.sleep(0.25)
            except urllib.error.HTTPError as e:
                w = int(e.headers.get("retry-after") or 5) if e.code == 429 else 0
                print("HTTP", e.code, w, c["title"][:40])
                if e.code != 429: break
                if w > 60:                       # that one picture; two in a row mean all of them
                    long += 1; t0 = 0 if long > 1 else t0; break
                else: time.sleep(w + 1)
            except Exception as e: print(e); break
        items.append(("%s %s" % (civ[:6], n), c["title"], c["file"]))
print(len(items), "pictures,", late, "still to load")
if not late: sheets("s_" + name, items)
