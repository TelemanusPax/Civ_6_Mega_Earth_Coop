"""Swaps civplan's map for the concept map. Import before cities.py."""
import json, copy, civplan as C, warp
OLD=dict(terrain=dict(C.terrain),cont=dict(C.cont),feature=dict(C.feature),res=dict(C.res),river=set(C.has_river))
def install():
    m=warp.build(); import random; rnd=random.Random(3); T,K,F,R,V={}, {}, {}, {}, set()
    m={(int(a),int(b)):s for (a,b),s in m.items()}
    for p,s in m.items():
        t=OLD["terrain"].get(s,"TERRAIN_OCEAN") if s else "TERRAIN_OCEAN"; k=OLD["cont"].get(s) if s else None; f=OLD["feature"].get(s) if s else None
        if k=="CONTINENT_ANTARCTICA": t,k,f="TERRAIN_OCEAN",None,None
        if p[1]<4 and f=="FEATURE_ICE": f=None
        sea=("TERRAIN_OCEAN","TERRAIN_COAST")
        # inside land, take the ground from a slightly different place, so stretched rows do not repeat
        if s and t not in sea:
            q=(s[0]+rnd.choice((-1,0,0,1)))%warp.W0,s[1]+rnd.choice((-1,0,0,1))
            if OLD["terrain"].get(q,"TERRAIN_OCEAN") not in sea and OLD["cont"].get(q)==k: t=OLD["terrain"][q]; f=OLD["feature"].get(q)
        T[p]=t;K[p]=k
        if f: F[p]=f
        if s in OLD["res"] and t!="x": R[p]=OLD["res"][s]
        if s in OLD["river"]: V.add(p)
    for x in range(warp.W1): 
        if T[(x,0)] in("TERRAIN_OCEAN","TERRAIN_COAST"): F[(x,0)]="FEATURE_ICE"
    C.W,C.H=warp.W1,warp.H1
    # coast: every water tile next to land, plus what was coast before
    for p in list(T):
        if T[p]=="TERRAIN_OCEAN" and any(T[n] not in("TERRAIN_OCEAN","TERRAIN_COAST") for n in C.nbrs(*p)): T[p]="TERRAIN_COAST"
    import collections
    near=set(p for p in T if T[p] not in("TERRAIN_OCEAN","TERRAIN_COAST")); fr=set(near)
    for _ in range(4): fr={q for p in fr for q in C.nbrs(*p)}-near; near|=fr
    for p in T:
        if T[p]=="TERRAIN_COAST" and p not in near: T[p]="TERRAIN_OCEAN"
    C.terrain,C.cont,C.feature,C.res,C.has_river=T,K,F,R,V
    return m
