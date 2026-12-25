"""Lists the files of the categories by title, best guesses first: titles.py CIV... (numbers go into build/units/boards/idx_<CIV>.json)"""
import json, os, re, sys
from look import places, wanted, fname
from board import BAD, GOOD, POOR, tfile, BOARDS
picks = json.load(open('picks.json', encoding='utf-8'))
for want in sys.argv[1:]:
    seen, out = set(), []
    print("\n## " + want)
    for civ, slots, l in places():
        need = [s for s in slots if wanted(civ, s, picks)]
        if civ != want or not need: continue
        pool, twins, k = [], {}, 0
        for n in l:
            if n[0] in "ci" and os.path.exists(fname(n)):
                for i, v in enumerate(json.load(open(fname(n), encoding="utf-8"))):
                    if v["title"] not in seen and not BAD.search(v["title"]):
                        t = v["title"] + " " + v.get("about", "")
                        pool.append((len(set(m.lower() for m in GOOD.findall(t))) * 2 - 2 * len(POOR.findall(t)) - i / 60, n, v))
        if not pool: continue
        print("[%s]" % " ".join(need), end=" ")
        for s, n, v in sorted(pool, key=lambda x: -x[0]):
            key = re.sub(r"[^a-z]", "", v["title"].lower())[:14]
            twins[key] = twins.get(key, 0) + 1
            if twins[key] > 2 or v["title"] in seen: continue
            seen.add(v["title"]); k += 1
            print("%d %s;" % (len(out), re.sub(r"^(Bundesarchiv Bild \S+|COLLECTIE TROPENMUSEUM|The National Archives UK -) ?", "", v["title"].rsplit(".", 1)[0])[:62]), end=" ")
            out.append(dict(title=v["title"], thumb=v["thumb"], file=tfile(v["title"]), label=n[2:14], sub=v["title"]))
            if k >= 8 + 4 * len(need): break
        print()
    json.dump(out, open(os.path.join(BOARDS, "idx_%s.json" % want), "w", encoding="utf-8"), ensure_ascii=False)
