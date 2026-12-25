"""Finished men in the uniforms of kit/wear_line.py: python look.py samples/wear_line.py --arg "what=95th rifles,union infantry" (names: wear_line.names(); or a group: britain france spain prussia austria russia usa latin)"""
import os, sys, time, traceback
from kit.soldier import *
from kit import wear_line as W
GROUPS = dict(britain="british line 1776,british line 1812,95th rifles,scots greys 1815,royal horse artillery 1815", france="garde nationale 1789,voltigeur 1812,chasseur garde 1805,french cuirassier 1812,french cuirassier 1870",
              spain="walloon guard 1704,walloon guard 1750,spanish dragoon 1770,coracero 1810,spanish artillery 1780", prussia="prussian line 1756,garde du corps,prussian landwehr 1813,garde jager 1860,prussian gunner 1870",
              austria="austrian line 1809,hungarian line 1809,austrian gunner 1780,grenzer 1809,uhlan 1809", russia="preobrazhensky 1812,russian jager 1812,chevalier guard 1812,russian gunner 1812,opolchenie 1812",
              usa="provincial 1756,continental 1779,morgan rifleman,minuteman 1775,union infantry,union frock,union cavalry", latin="mexican permanente 1836,tulancingo cuirassier,vencedor boyaca,husar de bolivar,peruvian lancer,voluntario da patria,zuavo baiano")
WHO = dict(britain="English", france="French", spain="Spanish", prussia="German", austria="Austrian", russia="Russian", usa="American")
FOOT = "brown bess,charleville,potsdam,russian 1808,springfield 1861,enfield 1853,minie,baker,kentucky,dreyse,india pattern".split(",")


def man(name, i=0, at=None, fights="line", worn=.35, **kw):
    g = next((k for k, v in GROUPS.items() if name in v), "britain")
    s = Soldier(name, fights, WHO.get(g, "Mexican"), variant=i % 10, age=24 + 3 * i % 14, at=at)
    s.worn = worn
    w = W.UNIFORMS[W.find(name)]["weapon"]
    W.wear(s, name, weapon=bool(w) and not isinstance(w[0], str) and w[0][0] in FOOT, **kw)
    return s.done("none")


def build(what="britain", gap=5.2, fights="line", worn=.35):
    out = []
    n = [x.strip() for x in GROUPS.get(what, what).split(",")]
    for i, x in enumerate(n):
        t = time.time()
        try:
            out.append(man(x, i, (0, -len(out) * float(gap), 0) if len(n) > 1 else None, fights, float(worn)))
            print("%-24s %.0f s  %d triangles" % (x, time.time() - t, sum(len(p.lv) - 2 * (len(p.fs) - 1) for p in out[-1].parts.values())))
        except Exception as e:
            print("FAIL", x, type(e).__name__, str(e)[:200], " <- ".join("%s:%d" % (os.path.basename(q.filename), q.lineno) for q in traceback.extract_tb(e.__traceback__)[-1:-6:-1]))
    return out if len(out) > 1 else out[0]
