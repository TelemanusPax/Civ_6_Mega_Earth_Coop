"""whole men of kit/wear_africa.py side by side
python look.py samples/wear_africa.py --views=-15:5 --size 1600x700 --arg "what=impi,dogarai,asafo musketeer,gondar spearman"
what=sokoto | ashanti | ethiopia | lunda | zulu: all men of a people in two rows; seed=1: other cloths; opt="style='shawl'": options of the set"""
import time, traceback
from kit.soldier import *
from kit import mat, wear_africa as wa

N = list(wa.LOOKS)
GROUPS = dict(sokoto=N[:10], ashanti=N[10:20], ethiopia=N[20:32], lunda=N[32:43], zulu=N[43:])


def one(name, y=0.0, z=0.0, seed=0, turn=0, **dress):
    t = time.time()
    s = wa.man(name, at=(0, y, z), turn=turn, dress=dict(seed=seed, **dress))
    s.done("dry", frame=0)
    n = {l: (len(p.lv) - 2 * (len(p.fs) - 1)) / 1000 for l, p in s.parts.items()}
    bad = []
    for p in s.parts.values():
        for m in p.mats:
            try:
                mat.make(m)
            except Exception as x:
                bad.append("%s (%s)" % (m, str(x)[:60]))
    print("%s %s:%s %.0f s %dk" % ("BAD " + "; ".join(sorted(set(bad))) if bad else "ok", name, seed, time.time() - t, sum(n.values())), " ".join("%s %d" % (l, x) for l, x in n.items() if x > 9), flush=True)
    return s


def build(what="impi,dogarai,asafo musketeer,gondar spearman", seed=0, gap=5.4, rows=0, high=17.0, turn=0, opt=""):
    k = GROUPS.get(what) or [x.strip() for x in what.split(",")]
    rows = int(rows) or (2 if len(k) > 6 else 1)
    c = -(-len(k) // rows)
    out = []
    for i, x in enumerate(k):
        x, _, sd = x.partition(":")                             # "impi:2" = seed 2
        try:
            out.append(one(x, ((c - 1) / 2 - i % c) * float(gap), (rows - 1 - i // c) * float(high), int(sd or seed), float(turn), **eval("dict(%s)" % opt)))
        except Exception as e:
            print("FAIL", x, repr(e)[:200], "|", " < ".join("%s:%d" % (q.name, q.lineno) for q in traceback.extract_tb(e.__traceback__)[::-1][:6]), flush=True)
    return out


SHOW = dict(ground="dry")
