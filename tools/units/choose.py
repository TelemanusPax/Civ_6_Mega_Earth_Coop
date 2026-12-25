"""Locks in pictures: choose.py "CIV SC0 MM6 LI=MM0 ..."   (slot and number on the contact sheet; LI=MM0 takes another slot's picture)
Writes tools/units/picks.json. A slot with - takes the choice back (SC-)."""
import json, os, re, sys
from sheets import PICKS, SHEETS

if __name__ == "__main__":
    cand = json.load(open(os.path.join(SHEETS, "candidates.json"), encoding="utf-8"))
    picks = json.load(open(PICKS, encoding="utf-8")) if os.path.exists(PICKS) else {}
    n = 0
    for text in sys.argv[1:]:
        civ, *words = text.split()
        for w in words:
            m = re.fullmatch(r"([A-Z0-9]{2})(?:=([A-Z0-9]{2}))?(\d|-)", w)
            assert m, (civ, w)
            key = civ + "_" + m[1]
            if m[3] == "-":
                picks.pop(key, None)
                continue
            c = cand[civ + "_" + (m[2] or m[1])][int(m[3])]
            picks[key] = {"title": c["title"].replace("_", " "), "file": c["file"]}
            n += 1
    json.dump(dict(sorted(picks.items())), open(PICKS, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(n, "chosen,", len(picks), "in all")
