"""Clothes of Europe and its colonies 1450-1715 on whole men: --arg what="musketeer of the guard+strelets" (names of wear_early.SETS, a part is enough), --arg weapons=1"""
from kit.soldier import *
from kit.wear_early import *
import time, traceback
ALL = "new model+musketeer of the guard+strelets+landsknecht+tercio+hajduk"
WHO = {"strelets": "Russian", "opolchenie": "Russian", "tercio": "Spanish", "adalid": "Spanish", "hermandad": "Spanish", "conquistador": "Spanish", "guararapes": "Portuguese", "bandeirante": "Portuguese", "hajduk": "Hungarian", "musketeer of the guard": "French",
       "coureur": "French", "landsknecht": "German", "landwehr": "German", "imperial": "Austrian", "karoliner": "German", "cuera": "Mexican", "civic": "French"}


def man(name, i, n, gap=8.0, anim="idle"):
    t = time.time()
    who = next((w for k, w in WHO.items() if k in name or name in k), "English")
    try:
        s = Soldier(name, "musket", who, variant=i % 10, age=26 + i * 5 % 24, at=(0, (n - 1) / 2 * gap - i * gap, 0))
    except Exception as e:
        print("WHO", who, e); s = Soldier(name, "musket", "English", variant=i % 10, at=(0, (n - 1) / 2 * gap - i * gap, 0))
    try:
        attire(s, name)
    except Exception:
        print("FAIL", name, *traceback.format_exc().splitlines()[-6:], sep="\n   ")
    s.done("none", anim=anim)
    print("MAN %-24s %5.1f s %7d faces" % (name, time.time() - t, sum(len(p.fs) - 1 for p in s.parts.values())), {k: len(p.fs) - 1 for k, p in s.parts.items() if len(p.fs) > 22000})
    return s


def build(what=ALL, gap=8.0, anim="idle"):
    w = what.split("+")
    return [man(x.strip(), i, len(w), float(gap), anim) for i, x in enumerate(w)]
