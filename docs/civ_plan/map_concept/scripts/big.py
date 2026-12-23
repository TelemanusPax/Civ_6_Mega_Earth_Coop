import json, math, random, time
import civplan as C, newmap, warp
newmap.install()
import cities as S, eras as X
from multiprocessing import Pool
b0={k:tuple(v) for k,v in json.load(open("s8.json")).items()}
A={n:min((q for q in S.LAND),key=lambda q:C.dist(warp.forward(p),q)) for n,p in b0.items()}
COAST={"Kalmar Union","Majapahit","Maori","United States"}
cand={}
for n,p in A.items():
    r=1 if n=="Kalmar Union" else 3
    seen={p}; f=[p]
    for _ in range(5): f=[q for a in f for q in C.nbrs(*a) if q not in seen and not C.water(q) and not seen.add(q)]
    cand[n]=[q for q in seen if C.land_ok(q) and C.dist(p,q)<=r and (n not in COAST or any(C.water(w) for w in C.nbrs(*q)))] or [p]
def score(s):
    ci,ow=S.simulate(s); t=S.table(s,ci,ow)
    return sum(math.log(max(1,r["value"]))+.25*math.log(max(1,r["capital"]))-.02*C.dist(s[n],A[n]) for n,r in t.items())-.3*X.gap(s),t
def work(seed):
    random.seed(seed); b={n:(p if p in cand[n] else cand[n][0]) for n,p in A.items()}; v,t=score(b); k=0; t0=time.time()
    while time.time()-t0<42:
        c=random.choices(list(b),[1/t[x]["value"]**2 for x in b])[0]; s=dict(b); s[c]=random.choice(cand[c]); w,u=score(s); k+=1
        if w>v+1e-6: v,t,b=w,u,s
    return v,k,b
if __name__=="__main__":
    with Pool(6) as p: r=p.map(work,range(6))
    b=max(r,key=lambda x:x[0])[2]; json.dump({k:[int(v[0]),int(v[1])] for k,v in b.items()},open("s9.json","w")); print([(round(x[0],2),x[1]) for x in r]); X.stats("256x128",b)
    t=score(b)[1]; print({n:(t[n]["cities"],t[n]["value"]) for n in b})
