"""Boards of the pictures found by look.py.
  board.py a [CIV...]      the articles' lead pictures: build/units/boards/a_<n>.jpg, all civs together, numbered a0, a1, ...
  board.py c CIV...        the files of the categories: build/units/boards/<CIV>_<n>.jpg, numbered per civ
  board.py pick "CIV SC=12 MM=a40 M1=33~reenactors of another army"   ~ marks a stand-in and says why
Numbers are kept in build/units/boards/idx_*.json."""
import json, os, re, sys, time, zlib, urllib.error, urllib.request
import concurrent.futures as cf
from PIL import Image, ImageDraw, ImageFont
from look import places, fname, wanted, PLACES, B
from find import THUMBS, AGENT
BOARDS = os.path.join(B, "boards")
PICKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks.json")
BAD = re.compile(r"flag|coat of arms|\bmap\b|logo|insignia|emblem|badge|locat|\.svg|signature|stamp|medal|plaque|grave|tomb|roundel|patch|ribbon|banknote|poster of film|book cover|title page|diagram|icon", re.I)

GOOD = re.compile(r"soldier|warrior|uniform|guard|rifle|musket|horse|cavalry|lancer|spear|sword|armou?r|painting|drawing|lithograph|engraving|photograph|gun|cannon|canoe|boat|ship|crew|troop|regiment|infantry|officer|officier|soldat|guerr|reenact|costume|hunter|chief|battle|dress|portrait|helmet|shield|scout|army|militia|paratroop|commando|special forces", re.I)
POOR = re.compile(r"memorial|cemetery|building|church|house|street|museum exterior|landscape|station|view of|panorama|letter|document|page|newspaper|president|minister|meeting|ceremony|coin|conference", re.I)

def tfile(name): return "K_%08x.jpg" % zlib.crc32(name.replace(" ", "_").encode("utf-8"))

def get(c):
    p = os.path.join(THUMBS, c["file"])
    if not os.path.exists(p) and c["thumb"]:
        for _ in range(4):                    # one after the other: bursts are answered with long waits
            try:
                raw = urllib.request.urlopen(urllib.request.Request(c["thumb"], headers=AGENT), timeout=30).read()
                open(p, "wb").write(raw); time.sleep(0.2); break
            except urllib.error.HTTPError as e:
                if e.code != 429: break
                w = int(e.headers.get("retry-after") or 5); print("  wait", w, flush=True); time.sleep(w + 1)
            except Exception: time.sleep(1)
    return os.path.exists(p)

def sheets(name, cells, cols=11, rows=8, W=135, H=118):
    f, s = ImageFont.truetype("arialbd.ttf", 15), ImageFont.truetype("arial.ttf", 11)
    for n in range(0, len(cells), cols * rows):
        part = cells[n:n + cols * rows]
        im = Image.new("RGB", (cols * W, -(-len(part) // cols) * (H + 30)), "#1c1c1c"); d = ImageDraw.Draw(im)
        for i, (label, sub, file) in enumerate(part):
            x, y = i % cols * W, i // cols * (H + 30)
            try:
                t = Image.open(os.path.join(THUMBS, file)).convert("RGB"); t.thumbnail((W - 4, H)); im.paste(t, (x + 2, y + 16))
            except Exception: pass
            d.text((x + 3, y), label, "#ffd76a", f); d.text((x + 3, y + H + 16), sub[:24], "#ddd", s)
        im.save(os.path.join(BOARDS, "%s_%d.jpg" % (name, n // (cols * rows))), quality=82)
    print(name, len(cells), "pictures,", -(-len(cells) // (cols * rows)), "boards")

def main():
    os.makedirs(BOARDS, exist_ok=True)
    index = {f[4:-5]: json.load(open(os.path.join(BOARDS, f), encoding="utf-8")) for f in os.listdir(BOARDS) if f.startswith("idx_")}
    picks = json.load(open(PICKS, encoding="utf-8"))
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "pick":
        n = 0
        for text in args:
            civ, rest = text.split(" ", 1)
            for m in re.finditer(r"([A-Z0-9]{2})=([awxyz]?\d+)(?:~([^=]+?)(?= [A-Z0-9]{2}=|$))?", rest):
                c = index[m[2][0]][int(m[2][1:])] if m[2][0] in "awxyz" else index[civ][int(m[2])]
                picks[civ + "_" + m[1]] = {k: v for k, v in dict(title=c["title"].replace("_", " "), file=c["file"], stand=(m[3] or "").strip()).items() if v}
                n += 1
        json.dump(dict(sorted(picks.items())), open(PICKS, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        return print(n, "chosen,", len(picks), "in all")
    jobs = {}
    if mode in ("a", "w", "x"):               # x: the articles that were not on the boards a and w
        known = json.load(open(PLACES + "." + mode.replace("x", "w"), encoding="utf-8")); seen = {}
        old = {c["title"] for k in "aw" for c in index.get(k, [])} if mode == "x" else set()
        for civ, slots, l in places():
            if not any(wanted(civ, s, picks) for s in slots): continue
            for n in l:
                v = known.get(n)
                if v and not BAD.search(v["file"]) and v["file"] not in seen and v["file"] not in old:
                    seen[v["file"]] = dict(title=v["file"], thumb=v["thumb"], file=tfile(v["file"]), label=civ[:7] + " " + next(s for s in slots if wanted(civ, s, picks)), sub=n.split(":", 2)[-1] if n[0] == "w" else n[2:])
        index[mode] = list(seen.values()); jobs[mode] = index[mode]
    else:
        for want in args:
            seen = {}
            for civ, slots, l in places():
                if civ != want or not any(wanted(civ, s, picks) for s in slots): continue
                pool, twins, used = [], {}, 0
                for n in l:
                    if n[0] == "c" and os.path.exists(fname(n)):
                        for i, v in enumerate(json.load(open(fname(n), encoding="utf-8"))):
                            if v["title"] not in seen and not BAD.search(v["title"]):
                                t = v["title"] + " " + v.get("about", "")
                                pool.append((len(set(m.lower() for m in GOOD.findall(t))) * 2 - 2 * len(POOR.findall(t)) - i / 60, n, v))
                room = 10 + 5 * sum(wanted(civ, s, picks) for s in slots)
                for score, n, v in sorted(pool, key=lambda x: -x[0]):
                    k = re.sub(r"[^a-z]", "", v["title"].lower())[:14]
                    twins[k] = twins.get(k, 0) + 1
                    if twins[k] > 2 or v["title"] in seen: continue
                    seen[v["title"]] = dict(title=v["title"], thumb=v["thumb"], file=tfile(v["title"]), label=n[2:14], sub=v["title"])
                    used += 1
                    if used >= room: break
            index[want] = list(seen.values()); jobs[want] = index[want]
    with cf.ThreadPoolExecutor(1) as pool: list(pool.map(get, [c for l in jobs.values() for c in l]))
    for k, l in jobs.items(): sheets(k, [("%s%d %s" % (k if k in ("a", "w", "x") else "", i, c["label"]), c["sub"], c["file"]) for i, c in enumerate(l)])
    for k in jobs: json.dump(index[k], open(os.path.join(BOARDS, "idx_%s.json" % k), "w", encoding="utf-8"), ensure_ascii=False)

if __name__ == "__main__":
    main()
