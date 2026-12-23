import json, collections, numpy as np, civplan as C, newmap, draw
REAL={"AFRICA":30.4,"ASIA":44.6,"EUROPE":10.2,"NORTH_AMERICA":24.7,"SOUTH_AMERICA":17.8,"OCEANIA":8.5}
def cnt():
    land=collections.Counter(); use=collections.Counter()
    for p,t in C.terrain.items():
        if t in("TERRAIN_COAST","TERRAIN_OCEAN"): continue
        k=(C.cont[p] or "").replace("CONTINENT_",""); land[k]+=1
        if not t.endswith("MOUNTAIN") and not t.startswith("TERRAIN_SNOW"): use[k]+=1
    return land,use
a,ua=cnt(); newmap.install(); b,ub=cnt()
print(f"{'':15}{'before':>7}{'after':>7}{'x':>6} | usable {'before':>7}{'after':>7}{'x':>6} | tiles per M km2 before/after")
for k in list(REAL)+["ANTARCTICA"]: print(f"{k:15}{a[k]:7}{b[k]:7}{b[k]/a[k]:6.2f} | {ua[k]:14}{ub[k]:7}{ub[k]/max(1,ua[k]):6.2f} |",*( [round(a[k]/REAL[k]),round(b[k]/REAL[k])] if k in REAL else []))
print("total land",sum(a.values()),sum(b.values()),round(sum(b.values())/sum(a.values()),2),"usable",sum(ua.values()),sum(ub.values()),round(sum(ub.values())/sum(ua.values()),2))
low=min(p[1] for p,t in C.terrain.items() if t not in("TERRAIN_COAST","TERRAIN_OCEAN")); print("southernmost land row",low)
draw.draw([],"concept.png",scale=10,territory=False)

def comp(start,ok,lim=None):
    seen={start};st=[start]
    while st:
        p=st.pop()
        for n in C.nbrs(*p):
            if n not in seen and ok(n): seen.add(n);st.append(n)
    return seen
import warp
F=warp.forward; L=lambda p: not C.water(p); 
def snap(p,ok): return min((q for q in C.terrain if ok(q)),key=lambda q:C.dist(p,q))
pt=lambda x,y,ok:snap(F((x,y)),ok)
af=comp(pt(24,43,L),L); eu=comp(pt(18,83,L),L); na=comp(pt(192,80,L),L); sea=comp((0,2),lambda p:C.water(p) and C.feature.get(p)!="FEATURE_ICE")
W=C.water
print("Africa-Asia joined",pt(80,65,L) in af,"| Europe-Africa land",pt(18,83,L) in af,"| N-S America joined",pt(212,40,L) in na)
print("Islands apart: Britain",pt(14,91,L) not in eu,"Japan",pt(131,73,L) not in eu,"Australia",pt(124,20,L) not in eu,"NZ",pt(149,13,L) not in eu,"Ireland",pt(7,92,L) not in comp(pt(14,91,L),L))
for n,q in dict(Mediterranean=(30,69),BlackSea=(43,78),Baltic=(31,95),RedSea=(45,55),PersianGulf=(56,62),HudsonBay=(197,95),Caribbean=(204,56),SeaOfJapan=(124,80),NorthSea=(20,95)).items(): print(n,"open to ocean",pt(*q,W) in sea,end="; ")
print("\nsouthern ring open rows",[y for y in range(1,8) if all(C.water((x,y)) for x in range(C.W))],"Pacific/Atlantic gap at Brazil-Africa")
wt=collections.Counter(C.terrain[p] for p in C.terrain if C.water(p)); print(wt)
