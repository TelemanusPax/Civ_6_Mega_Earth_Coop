import json, newmap, civplan as C
newmap.install()
import cities as S
src=open('drawcities.py',encoding='utf-8').read()
a=src.index('b={k:'); e=src.index('names=list(b)'); a2=src.index('S.OCEAN_FROM_START.clear()'); a3=src.index('PAL=['); r=src.index('render("city_map.png"')
b={k:tuple(v) for k,v in json.load(open("s10.json")).items()}
body=src[a3:r].replace("ci[n][:8:2]","ci[n]").replace("ci[m][:8:2]","ci[m]")
ns={}; exec(src[:a]+f'b={b!r}\n'+src[e:a2]+body,ns); t=ns['t']; full=sum(x['cities']==8 for x in t.values())
land=sum(not C.water(p) for p in C.terrain)
ns['render']("civs_after.png",11,(0,0,C.W-1,C.H-1),f"256 x 128 concept: {len(b)} civs, {full} fit all 8 cities, {land:,} land tiles")
ns['render']("zoom_central_asia.png",20,(60,82,150,127),"Central Asia: the Uyghurs of Qocho")
ns['render']("zoom_south_america.png",20,(205,0,255,72),"South America: the Mapuche")
print(ns['clash'],full,[f"{i} {n}" for i,n in enumerate(b,1) if n in("Uyghurs","Mapuche")])
