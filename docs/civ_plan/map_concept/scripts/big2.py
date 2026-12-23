import json, math, random, time
import big, warp
from big import C,S,X
from multiprocessing import Pool
NEW={"Uyghurs":(44.0,89.2),"Mapuche":(-38.7,-72.6)}
s9={k:tuple(v) for k,v in json.load(open("s9.json")).items()}
A=dict(big.A); cand=dict(big.cand); base={}
for n,ll in NEW.items():
    p=min(S.LAND,key=lambda q:C.dist(warp.forward(C.latlon(*ll)),q)); A[n]=p
    cand[n]=[q for q in S.LAND if C.dist(p,q)<=3]
for n,p in s9.items():
    base[n]=p
    if n=="Timurids": base["Uyghurs"]=A["Uyghurs"]
    if n=="Inca": base["Mapuche"]=A["Mapuche"]
FOCUS=["Uyghurs","Mapuche","Timurids","Golden Horde","Mongols","Delhi","Dai Viet","Inca","Tupi","Mali","France","England"]
def score(s):
    ci,ow=S.simulate(s); t=S.table(s,ci,ow)
    return sum(math.log(max(1,r["value"]))+.25*math.log(max(1,r["capital"]))-.02*C.dist(s[n],A[n]) for n,r in t.items())-.3*X.gap(s),t
def work(seed):
    random.seed(seed); b=dict(base); v,t=score(b); k=0; t0=time.time()
    while time.time()-t0<38:
        c=random.choice(FOCUS); s=dict(b); s[c]=random.choice(cand[c]); w,u=score(s); k+=1
        if w>v+1e-6: v,t,b=w,u,s
    return v,k,b
if __name__=="__main__":
    print("anchors",{n:A[n] for n in NEW}, "without moves:"); X.stats("before",base)
    with Pool(6) as p: r=p.map(work,range(6))
    b=max(r,key=lambda x:x[0])[2]; json.dump({k:[int(v[0]),int(v[1])] for k,v in b.items()},open("s10.json","w")); X.stats("37 civs",b); t=score(b)[1]
    print({n:(b[n],C.dist(b[n],A[n]),t[n]["cities"],t[n]["value"],t[n]["strat"]) for n in NEW}); print({n:(t[n]["cities"],t[n]["value"]) for n in FOCUS})
    print("under 8",[(n,x["cities"]) for n,x in t.items() if x["cities"]<8]); print("nearest",{n:sorted((C.dist(b[n],b[m]),m) for m in b if m!=n)[:3] for n in NEW})
    c,o=S.simulate(b,14); print("room at 14:",sum(map(len,c.values())),{n:len(c[n]) for n in NEW})
