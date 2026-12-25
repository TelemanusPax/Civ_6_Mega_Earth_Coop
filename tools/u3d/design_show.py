"""Prints the design sheets of units, short:  python design_show.py BENGAL_MM BENGAL_PS ...   or BENGAL (its style only)"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "units"))
from read_units import facts
U = facts()


def show(x, pad=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if v in ("", [], {}, None):
                continue
            if isinstance(v, (dict, list)) and any(isinstance(i, (dict, list)) for i in (v.values() if isinstance(v, dict) else v)):
                print(pad + k + ":")
                show(v, pad + "  ")
            else:
                print(pad + "%s: %s" % (k, " | ".join(map(str, v)) if isinstance(v, list) else "; ".join("%s=%s" % i for i in v.items()) if isinstance(v, dict) else v))
    else:
        for i, v in enumerate(x):
            print(pad + "- %d" % (i + 1))
            show(v, pad + "  ") if isinstance(v, (dict, list)) else print(pad + "  " + str(v))


seen = {}
for key in sys.argv[1:]:
    civ = key if os.path.exists(os.path.join(HERE, "design", key + ".json")) else key.rsplit("_", 1)[0]
    f = os.path.join(HERE, "design", civ + ".json")
    if not os.path.exists(f):
        print("%s: no design sheet yet; facts: %s" % (key, json.dumps({k: v for k, v in U.get(key, {}).items() if k in ("name", "standard", "kind", "build", "years", "why", "stand_in")}, ensure_ascii=False)))
        continue
    d = json.load(open(f, encoding="utf8"))
    if civ not in seen:
        seen[civ] = 1
        print("==== STYLE OF %s" % civ)
        show(d["style"])
    if key != civ:
        s = d["units"].get(key.rsplit("_", 1)[1])
        print("\n==== %s (replaces %s, %s%s)" % (key, U[key]["standard"], U[key]["kind"], ", SPECIAL UNIT" if U[key].get("special") else ""))
        show({k: v for k, v in s.items() if k not in ("sources", "picture")} if s else dict(note="already in the game, nothing to build"))
