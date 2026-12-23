import json, math, random, time, inspect, itertools, sys, os
import ind
from ind import ALL, C, S, coast, warp
MAJ="Britain France Spain Prussia Austria-Hungary Russia Ottomans Egypt Sokoto Ashanti Ethiopia Zanzibar Lunda Zulu Merina Persia Durrani_Afghans Sikhs Marathas Kazakhs Qing Taiping Joseon Japan Burma Siam Vietnam Java Tlingit Lakota Comanche United_States Mexico Gran_Colombia Peru Brazil Argentina Maori".replace("_"," ").split(" ")
MAJ=[]; 
for x in "Britain,France,Spain,Prussia,Austria-Hungary,Russia,Ottomans,Egypt,Sokoto,Ashanti,Ethiopia,Zanzibar,Lunda,Zulu,Merina,Persia,Durrani Empire,Mughal Empire,Marathas,Bengal,Kazakhs,Qing,Joseon,Japan,Siam,Vietnam,Java,Maori,Tlingit,Lakota,Comanche,United States,Mexico,Gran Colombia,Peru,Brazil,Mapuche".split(","): MAJ.append(x)
# city-states: city, culture, lat, lon, coastal
CS={"Stockholm":("Sweden",59.3,18.1,1),"Rome":("Italy",41.9,12.5,0),"Gunib":("Caucasian Imamate",42.4,46.9,0),"Marrakesh":("Morocco",31.6,-8,0),"Omdurman":("Mahdist Sudan",15.6,32.5,0),"Bissandugu":("Wassoulou",9.9,-9,0),"Mengo":("Buganda",.3,32.5,0),"Pretoria":("Boer republics",-25.7,28.2,0),
"Muscat":("Oman",23.6,58.5,1),"Kathmandu":("Gorkha Nepal",27.7,85.3,0),"Lhasa":("Tibet",29.6,91.1,0),"Srirangapatna":("Mysore",12.4,76.7,0),"Ava":("Burma",21.9,96,0),"Kutaraja":("Aceh",5.5,95.3,1),"Manila":("Philippines",14.6,121,1),"Shuri":("Ryukyu",26.2,127.7,1),"Anadyr":("Chukchi",64.7,177.5,0),
"Honolulu":("Hawaii",21.3,-157.9,1),"Sydney":("New South Wales",-33.9,151.2,1),"Ottawa":("Canada",45.4,-75.7,0),"Red River":("Métis",49.9,-97.1,0),"New Echota":("Cherokee",34.5,-84.9,0),"Cap-Haïtien":("Haiti",19.7,-72.2,1),"Asunción":("Paraguay",-25.3,-57.6,0)}
def snap(la,lo,c):
    f=warp.forward(ind.OLDLL(la,lo)); return min((q for q in S.LAND if not c or coast(q)),key=lambda q:C.dist(f,q))
src=inspect.getsource(S.simulate).replace("for n in order:","for n in order:\n            if n in SINGLE: continue")
# extra starting settlers: {civ: [tiles]}; that civ still stops at 8 cities
src=src.replace("    grow()\n    for rnd","    for n in names:\n        for q in EXTRA.get(n,[]): found(n,q)\n    grow()\n    for rnd",1).replace("if n in SINGLE: continue","if n in SINGLE or len(cities[n])>=max_cities: continue")
S.SINGLE=set(CS); S.EXTRA={}; exec(src,S.__dict__)
A={n:ind.anchor(n) for n in MAJ}; CA={n:snap(*v[1:]) for n,v in CS.items()}
s10={k:tuple(v) for k,v in json.load(open("s10.json")).items()}
def near(p,r,c):
    seen={p}; f=[p]
    for _ in range(5): f=[q for a in f for q in C.nbrs(*a) if q not in seen and not C.water(q) and not seen.add(q)]
    return [q for q in seen if C.land_ok(q) and C.dist(p,q)<=r and (not c or coast(q))]
cand={n:near(p,3,ALL[n][2]) for n,p in A.items()}; cand["Maori"]=near(s10["Maori"],2,1)
ccand={n:near(p,3,CS[n][3]) for n,p in CA.items()}
def place_cs(m):
    """each city-state goes to the site near its real place that keeps the most distance to the capitals"""
    out={}
    for n in CS:
        used=list(m.values())+list(out.values())
        gap=lambda q:min(C.dist(q,u) for u in used)
        out[n]=max(ccand[n],key=lambda q:(min(gap(q),6)*3-C.dist(q,CA[n])*1.0+sum(S.VAL[t] for t in S.disc(q))/60))
    return out
def score(m):
    if len(set(m.values()))<len(m): return -1e9,None,None
    cs=place_cs(m); s={**m,**cs}; ci,ow=S.simulate(s); t=S.table(s,ci,ow)
    g=sum(max(0,8-C.dist(m[a],m[b])) for a,b in itertools.combinations(m,2))+sum(max(0,5-C.dist(m[a],cs[b])) for a in m for b in cs)
    return sum(math.log(max(1,t[n]["value"]))+.25*math.log(max(1,t[n]["capital"]))-.02*C.dist(m[n],A[n] if n!="Maori" else s10["Maori"])+.05*(t[n]["cities"]-8) for n in m)-.3*g,t,s
def work(a):
    seed,b,T=a; random.seed(seed); v,t,s=score(b); k=0; t0=time.time()
    while time.time()-t0<T:
        c=random.choices(list(b),[1/t[x]["value"]**2 for x in b])[0]; q=dict(b); q[c]=random.choice(cand[c]); w,u,z=score(q); k+=1
        if w>v+1e-6: v,t,b,s=w,u,q,z
    return v,k,b,t,s
def rep(t,s):
    print("; ".join(f"{n} {t[n]['cities']}/{t[n]['value']}" for n in MAJ)); v=[t[n]["value"] for n in MAJ]; import statistics as st
    print("spread",round(st.pstdev(v)/st.mean(v),3),"avg",round(st.mean(v)),"all8",sum(t[n]["cities"]==8 for n in MAJ))
    print("capitals closest",sorted((C.dist(s[a],s[b]),a,b) for a,b in itertools.combinations(MAJ,2))[:6]); print("CS closest",sorted((min((C.dist(s[c],s[m]),m) for m in s if m!=c),c) for c in CS)[:12])
if __name__=="__main__":
    from multiprocessing import Pool
    b=dict(json.load(open("i2.json"))) if os.path.exists("i2.json") else {n:(A[n] if A[n] in cand[n] else cand[n][0]) for n in MAJ}
    b={n:tuple(b[n]) if n in b else (A[n] if A[n] in cand[n] else cand[n][0]) for n in MAJ}
    with Pool(6) as p: r=p.map(work,[(i,b,40) for i in range(6)])
    x=max(r,key=lambda q:q[0]); print([(round(q[0],2),q[1]) for q in r]); json.dump({k:[int(v[0]),int(v[1])] for k,v in x[4].items()},open("i2.json","w")); rep(x[3],x[4])
