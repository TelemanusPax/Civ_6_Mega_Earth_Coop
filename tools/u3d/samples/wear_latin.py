"""samples for kit/wear_latin.py: python look.py samples/wear_latin.py --arg what=zapatista   (several: "what=zapatista,chasqui:1"; the number is the seed)
view: --views hero; motion: --anim run; without head, hands, hat and weapon: --arg bare=1"""
import time, traceback
from kit.soldier import *
from kit import wear_latin as wl


def build(what="zapatista,chinaco,inca halberdier,gaucho lancer,jagunco,longko", gap=9.4, bare=0):
    out, W = [], [w.strip() for w in what.split(",")]
    for i, w in enumerate(W):
        n, seed = (w.split(":") + ["0"])[:2]
        t = time.time()
        try:
            s = wl.soldier(n, seed=int(seed), fights="staff" if wl.SETS[wl.find(n)]["fights"] in ("lancer", "rider") else None, hat=not int(bare), weapon=not int(bare))
            s.done("dry")
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            print("FAIL", w, repr(e)[:260], " <- ".join("%s:%d" % (q.name, q.lineno) for q in tb[::-1][:5]))
            continue
        s.at = (0, ((len(W) - 1) / 2 - i) * float(gap), 0)
        k = {l: (len(p.lv) - 2 * (len(p.fs) - 1)) / 1000 for l, p in s.parts.items()}
        print("OK  ", w, "%.0f s" % (time.time() - t), "%.0fk:" % sum(k.values()), " ".join("%s %.0f" % q for q in sorted(k.items(), key=lambda q: -q[1])[:9]))
        out.append(s)
    return out


SHOW = dict(ground="dry", anim="ready", view=(-24, 7))
