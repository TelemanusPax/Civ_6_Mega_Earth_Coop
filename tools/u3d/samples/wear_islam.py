"""Clothes of the Islamic world: look.py samples/wear_islam.py --arg who="janissary,solak" --views front --size 1600x700. who: names of wear_islam.names(), comma separated"""
import time
import traceback
from kit import blade, wear_islam as W
SHOW = dict(ground="dry", anim="")


def build(who="janissary,bashi bazouk,persian cossack,ghilzai,eagle hunter", gap=7.6, weapon=1, variant=3, count=0, anim="idle", foot=0):
    out, n = [], [w.strip() for w in who.split(",")]
    for i, w in enumerate(n):
        t = time.time()
        try:
            k = dict(fights="crew_left") if int(foot) else {}
            s = W.man(w, weapon=int(weapon), **k, variant=int(variant) + i, at=(0, (len(n) - 1) / 2 * float(gap) - i * float(gap), 0))
            s.done("dry", anim=anim)
        except Exception:
            print("BROKEN", w)
            traceback.print_exc(limit=-4)
            continue
        tri = {k: len(p.lv) - 2 * (len(p.fs) - 1) for k, p in s.parts.items()}
        print("%s: %.0f s, %d triangles" % (w, time.time() - t, sum(tri.values())), "" if not int(count) else " ".join("%s=%dk" % (k, v / 1000) for k, v in sorted(tri.items(), key=lambda x: -x[1])[:9]))
        out.append(s)
    return out
