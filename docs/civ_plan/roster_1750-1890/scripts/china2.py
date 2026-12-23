import json, collections, sys
import ind2
from ind2 import C,S,ind
b={k:tuple(v) for k,v in json.load(open("i2.json",encoding="utf-8")).items() if k in ind2.MAJ}
f=lambda la,lo:ind2.snap(la,lo,0)
CITY={"Beijing":(39.9,116.4),"Jinan":(36.7,117),"Kaifeng":(34.8,114.3),"Xian":(34.3,108.9),"Nanjing":(32,118.8),"Wuhan":(30.6,114.3),"Hangzhou":(30.3,120.2),"Changsha":(28.2,113),"Guangzhou":(23.1,113.3),"Chengdu":(30.7,104)}
T={n:f(*v) for n,v in CITY.items()}
# China proper: land within 5 tiles of these cities
PROPER={p for p in S.LAND if min(C.dist(p,q) for q in T.values())<=5 and C.dist(p,f(37.5,127))>5}
def run(a):
    n,q,x=a; S.EXTRA=({'Qing':[T[x]]} if x else {}); m=dict(b); m["Qing"]=q; v,t,s=ind2.score(m); ci,ow=S.simulate(s); own=collections.Counter(ow.get(p) for p in PROPER)
    return n,x,q,round(v,2),t["Qing"]["cities"],t["Qing"]["value"],round(own["Qing"]/len(PROPER),2),own.most_common(6),{x:(t[x]["cities"],t[x]["value"]) for x in("Joseon","Vietnam","Bengal","Japan")},min(C.dist(q,s[x]) for x in s if x!="Qing")
if __name__=="__main__":
    from multiprocessing import Pool
    with Pool(6) as p:
        for r in p.imap(run,[("Kaifeng",T["Kaifeng"],None),("Kaifeng",T["Kaifeng"],"Nanjing"),("Kaifeng",T["Kaifeng"],"Changsha"),("Beijing",T["Beijing"],"Nanjing"),("Beijing",T["Beijing"],"Wuhan"),("Kaifeng",T["Kaifeng"],"Hangzhou")]): print(*r)
