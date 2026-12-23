import json, math, random, time, statistics as st
from multiprocessing import Pool
import civplan as C, cities as S
E={}
E["Classical 500 BC-300"]="""Rome 41.9 12.5;Carthage 36.85 10.3;Athens 38 23.7;Macedon 40.8 22.5;Gaul 46.9 4;Germania 51.5 10;Celtiberia 41.8 -2.5;Britons 51.9 -.9;Dacia 45.6 23.3;Scythia 47.5 34.5;Sarmatia 50 48;Ptolemies 31.2 29.9;Saba 15.4 45.3;Pontus 40.6 35.8;Parthia 35 53;Bactria 36.7 66.9;Maurya 25.6 85.1;Tamils 9.9 78.1;Han 34.3 108.9;Xiongnu 47.5 103;Gojoseon 39 125.7;Yamatai 33.5 130.5;Funan 11 105;Nanyue 23.1 113.3;Kush 17 33.7;Aksum 14.1 38.7;Nok 9.5 8;Garamantes 26.5 12.9;Teotihuacan 19.7 -98.8;Maya 17.2 -89.6;Hopewell 39.4 -83;Moche -8.1 -79;Basketmakers 36.5 -109.5;Assyria 36.3 43.1;Magadha 21 79;Seleucia 33.1 44.5"""
E["Medieval 800-1600"]="""Angevins 51.5 -.13;Holy Roman Empire 50.1 8.7;Cordoba 37.9 -4.8;Norse 59.9 17.6;Venice 45.44 12.33;Kievan Rus 50.45 30.5;Byzantium 41 28.9;Almohads 31.6 -8;Fatimids 30 31.2;Abbasids 33.3 44.4;Seljuks 36.2 58.8;Mali 11.4 -8.4;Benin 6.3 5.6;Ethiopia 12 39;Kilwa -8.9 39.5;Great Zimbabwe -20.3 30.9;Kongo -6.3 14.2;Khwarazm 42.3 59.2;Tibet 29.65 91.1;Chola 10.8 79.1;Delhi 28.6 77.2;Song 34.8 114.3;Khitan 44 119.4;Mongols 47.2 102.8;Goryeo 38 126.6;Japan @131,73;Khmer 13.4 103.9;Srivijaya -3 104.8;Mississippians 38.7 -90.1;Puebloans 36.1 -108;Haudenosaunee 43 -76.2;Aztecs @184,61;Muisca 4.6 -74.1;Inca -13.5 -72;Tupi -13 -38.5;Maori -36.9 174.8"""
E["Modern 1500-1950"]="""Britain 51.5 -.13;France 48.86 2.35;Spain 40.4 -3.7;Prussia 52.5 13.4;Austria 48.2 16.4;Sweden 59.3 18.1;Russia 55.75 37.6;Ottomans 41 28.9;Morocco 31.6 -8;Egypt 30 31.2;Safavids 32.65 51.7;Kazakhs 43.3 68.3;Mughals 28.6 77.2;Marathas 18.5 73.9;Qing 39.9 116.4;Joseon 37.6 127;Japan @132,76;Siam 13.75 100.5;Nguyen 16.5 107.6;Mataram -7.6 110.8;Ashanti 6.7 -1.6;Sokoto 13 5.2;Ethiopia 12.6 37.5;Kongo -6.3 14.2;Zulu -28.3 31.4;Zanzibar -6.2 39.2;United States 38.9 -77;Canada 45.4 -75.7;Mexico @184,61;Comanche 34 -101;Gran Colombia 4.6 -74.1;Peru -12 -77;Brazil -22.9 -43.2;Argentina -34.6 -58.4;Australia -33.9 151.2;Maori -36.9 174.8"""
def parse(s):
    o={}
    for l in s.split(";"):
        a=l.strip().split(" ")
        if a[-1][0]=="@": o[" ".join(a[:-1])]=tuple(map(int,a[-1][1:].split(",")))
        else: o[" ".join(a[:-2])]=C.latlon(float(a[-2]),float(a[-1]))
    return o
def gap(s):
    v=list(s.values()); g=0
    for i in range(len(v)):
        for j in range(i):
            if abs(v[i][1]-v[j][1])<8: g+=max(0,8-C.dist(v[i],v[j]))
    return g
def score(s,T):
    if len(set(s.values()))<len(s): return -1e9,None
    ci,ow=S.simulate(s); t=S.table(s,ci,ow)
    return sum(math.log(max(1,r["value"]))+.25*math.log(max(1,r["capital"]))-.015*C.dist(s[n],T[n]) for n,r in t.items())-.3*gap(s),t
def work(a):
    e,seed=a; T=parse(E[e]); random.seed(seed); cand={}
    for n,p in T.items():
        c=[q for q in S.disc(p) if C.land_ok(q)]
        if n in("Maori","Srivijaya","Mataram","Venice"): c=[q for q in c if any(C.water(w) for w in C.nbrs(*q))] or c
        cand[n]=c
    b={n:max(c,key=lambda q:C.site_score(q)-8*C.dist(q,T[n])) for n,c in cand.items()}
    v,t=score(b,T); k=0; t0=time.time()
    while time.time()-t0<48:
        c=random.choices(list(b),[1/(t[x]["value"]+1)**1.5 for x in b])[0] if t else random.choice(list(b))
        s=dict(b); s[c]=random.choice(cand[c]); w,u=score(s,T); k+=1
        if w>v+1e-6: v,t,b=w,u,s
    return e,v,k,b
def stats(tag,s):
    ci,ow=S.simulate(s); t=S.table(s,ci,ow); v=[r["value"] for r in t.values()]
    print(f"{tag:<22} civs {len(s)} all8 {sum(r['cities']==8 for r in t.values())} fewest {min(r['cities'] for r in t.values())} poorest {min(v)} richest {max(v)} ratio {max(v)/min(v):.1f} avg {st.mean(v):.0f} spread {st.pstdev(v)/st.mean(v):.2f} gap<8 {gap(s)}")
    print("    tightest",[(n,r['cities'],r['value']) for n,r in sorted(t.items(),key=lambda x:x[1]['value'])[:7]])
    free=sum(1 for p in S.LAND if p not in ow and S.VAL[p]>=2); print("    unclaimed good land",free)
if __name__=="__main__":
    with Pool(6) as p: r=p.map(work,[(e,i) for e in E for i in (0,1)],chunksize=1)
    stats("Current 1200-1500",{k:tuple(v) for k,v in json.load(open("s7.json")).items()})
    out={}
    for e in E:
        x=max((q for q in r if q[0]==e),key=lambda q:q[1]); out[e]=x[3]; stats(e+f" ({x[2]} tries)",x[3])
    json.dump(out,open("eras.json","w"))
