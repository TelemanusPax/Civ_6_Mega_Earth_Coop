import json, itertools, warp, civplan as C, newmap
newmap.install()
import cities as S
S.OCEAN_FROM_START.update({"Hawaii"})
# name: lat, lon, coastal
ALL={"Britain":(51.5,-.1,0),"France":(48.9,2.35,0),"Spain":(40.4,-3.7,0),"Prussia":(52.5,13.4,0),"Austria-Hungary":(48.2,16.4,0),"Italy":(41.9,12.5,0),"Sweden":(59.3,18.1,1),"Russia":(55.75,37.6,0),"Ottomans":(41,29,1),
"Morocco":(31.6,-8,0),"Egypt":(30,31.2,0),"Sokoto":(13,5.2,0),"Ashanti":(6.7,-1.6,0),"Ethiopia":(9,38.7,0),"Mahdists":(15.6,32.5,0),"Zanzibar":(-6.2,39.2,1),"Lunda":(-8.5,22.5,0),"Zulu":(-28.3,31.4,0),"Merina":(-18.9,47.5,0),
"Persia":(35.7,51.4,0),"Durrani Empire":(31.6,65.7,0),"Mughal Empire":(28.65,77.2,0),"Bengal":(24.2,88.3,0),"Marathas":(18.5,73.9,0),"Mysore":(12.4,76.7,0),"Kazakhs":(48.6,67,0),"Qing":(39.9,116.4,0),"Taiping":(32,118.8,0),"Joseon":(37.5,127,0),"Japan":(35.7,139.7,1),
"Burma":(22,96,0),"Siam":(13.7,100.5,0),"Vietnam":(16.5,107.6,1),"Aceh":(5.5,95.3,1),"Java":(-7.8,110.4,0),"Philippines":(14.6,121,1),"Yakuts":(62,129.7,0),
"Tlingit":(57,-135,1),"Lakota":(44,-103,0),"Comanche":(34,-101,0),"Haudenosaunee":(43,-76,0),"Canada":(45.4,-75.7,0),"United States":(38.9,-77,1),"Mexico":(19.4,-99,0),"Haiti":(18.5,-72.3,1),"Gran Colombia":(4.6,-74,0),"Peru":(-12,-77,1),"Brazil":(-22.9,-43.2,1),"Argentina":(-34.6,-58.4,1),"Mapuche":(-38.7,-72.6,0),
"Maori":(-38,176,1),"Hawaii":(21.3,-157.9,1),"Australia":(-33.9,151.2,1)}
coast=lambda q:any(C.water(n) for n in C.nbrs(*q))
import functools
@functools.lru_cache(None)
def anchor(n):
    la,lo,c=ALL[n]; f=warp.forward(OLDLL(la,lo)); return min((q for q in S.LAND if not c or coast(q)),key=lambda q:C.dist(f,q))
OLDLL=C.latlon
def lineup(drop): return {n:anchor(n) for n in ALL if n not in drop}
def run(a):
    tag,drop=a; s=lineup(drop); ci,ow=S.simulate(s); return tag,s,S.table(s,ci,ow)
V={"everyone":set(),
"A":{"Mahdists","Mysore","Aceh","Haiti","Mapuche","Canada","Yakuts","Australia","Morocco","Italy","Tlingit","Philippines","Lunda","Hawaii"},
"B":{"Mahdists","Mysore","Aceh","Haiti","Argentina","Haudenosaunee","Yakuts","Australia","Italy","Sweden","Lunda","Philippines","Burma","Taiping"},
"C":{"Mahdists","Mysore","Aceh","Haiti","Argentina","Haudenosaunee","Australia","Morocco","Prussia","Tlingit","Zanzibar","Durrani Empire","Yakuts","Hawaii"}}
if __name__=="__main__":
    from multiprocessing import Pool
    with Pool(4) as p:
        for tag,s,t in p.map(run,V.items(),chunksize=1):
            print("\n==",tag,len(s)); print("; ".join(f"{n} {r['cities']}/{r['value']}" for n,r in t.items()))
            print("close:",sorted((C.dist(s[a],s[b]),a,b) for a,b in itertools.combinations(s,2))[:9])
