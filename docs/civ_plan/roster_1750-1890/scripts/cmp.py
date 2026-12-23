import json, collections
L=lambda k:{(a,b):n for a,b,n in json.load(open(f"pol_{k}.json",encoding="utf-8"))}
g,h=L("game"),L("history"); gc,hc=collections.Counter(g.values()),collections.Counter(h.values()); out=[]
from ind2 import MAJ
for n in MAJ:
    home=[p for p in h if h[p]==n]; o=collections.Counter(g.get(p,"unclaimed") for p in home); keep=o.pop(n,0)
    out.append((round(100*keep/len(home)),n,gc[n],hc[n],[(a,b) for a,b in o.most_common(3)]))
for r in sorted(out): print(*r)
print("game land",sum(gc.values()),"hist",sum(hc.values()), "homeland kept overall",round(100*sum(g.get(p)==n for p,n in h.items() if n in MAJ)/sum(n in MAJ for n in h.values())))
