"""The dresses of kit/wear_east.py on men: python look.py samples/wear_east.py --arg "what=shinsengumi,satsuma,ikki" --views hero,back --size 1300x800"""
import time, traceback
from kit.soldier import *
from kit import wear_east as E


def build(what="shinsengumi,ikki,boxer"):
    w, men = [k.strip() for k in what.split(",")], []
    for i, k in enumerate(w):
        t = time.time()
        jp = k in E.JAPAN
        late = k in ("denshutai", "boshin", "meiji cavalry", "bokudan", "big sword", "eighth route")
        s = Soldier(k, "musket", "Japanese" if jp else "Han Chinese", variant=1 + i % 9, age=24 + 5 * i, hair="cropped" if late else "chonmage" if jp else "qing")
        try:
            E.wear(s, k)
        except Exception:
            print("FAILED", k, traceback.format_exc()[-700:], flush=True)
        s.done()
        s.at = (0, ((len(w) - 1) / 2 - i) * 8, 0)
        men.append(s)
        print("MAN", k, "%.0f s" % (time.time() - t), flush=True)
    return men


SHOW = dict(ground="dry", anim="idle")
